from __future__ import annotations

"""Shared OR-Tools CP-SAT model and deterministic reference solver."""

from dataclasses import dataclass
from typing import Any

from ortools.sat.python import cp_model

from .schema import EnvironmentView, Schedule, ScheduleOperation

REFERENCE_LIMIT_SECONDS = 600.0
CANDIDATE_LIMIT_SECONDS = 60.0
SOLVER_WORKERS = 1
SOLVER_SEED = 42


@dataclass
class ModelObjects:
    model: cp_model.CpModel
    starts: dict[str, cp_model.IntVar]
    ends: dict[str, cp_model.IntVar]
    job_ends: dict[str, cp_model.IntVar]
    makespan: cp_model.IntVar


def _horizon(view: EnvironmentView) -> int:
    total = sum(op.duration for job in view.jobs for op in job.operations)
    unavailable = sum(int(item.get("duration", 0)) for item in view.machine_unavailability)
    return max(1, total + unavailable + 10)


def build_cp_sat(
    view: EnvironmentView,
    *,
    fixed_makespan: int | None = None,
    target_job_id: str | None = None,
    maximize_target: bool = False,
) -> ModelObjects:
    """Build one model for references and candidates; no data outside ``view`` is used."""
    model = cp_model.CpModel()
    horizon = _horizon(view)
    starts: dict[str, cp_model.IntVar] = {}
    ends: dict[str, cp_model.IntVar] = {}
    job_ends: dict[str, cp_model.IntVar] = {}
    machine_intervals: dict[str, list[Any]] = {machine: [] for machine in view.machines}

    for job in view.jobs:
        previous_end = None
        for operation in job.operations:
            start = model.NewIntVar(0, horizon, f"start_{operation.operation_id}")
            end = model.NewIntVar(0, horizon, f"end_{operation.operation_id}")
            interval = model.NewIntervalVar(
                start, operation.duration, end, f"interval_{operation.operation_id}"
            )
            starts[operation.operation_id] = start
            ends[operation.operation_id] = end
            machine_intervals.setdefault(operation.machine_id, []).append(interval)
            if previous_end is None and view.job_release_times.get(job.job_id) is not None:
                model.Add(start >= int(view.job_release_times[job.job_id]))
            if previous_end is not None:
                model.Add(start >= previous_end)
            previous_end = end
        if previous_end is None:
            raise ValueError(f"job {job.job_id} has no operations")
        job_end = model.NewIntVar(0, horizon, f"job_end_{job.job_id}")
        model.Add(job_end == previous_end)
        job_ends[job.job_id] = job_end

    for machine, intervals in machine_intervals.items():
        for index, unavailable in enumerate(view.machine_unavailability):
            if str(unavailable.get("machine_id")) != machine:
                continue
            start = int(unavailable["start"])
            duration = int(unavailable["duration"])
            if duration <= 0 or start < 0:
                raise ValueError(f"invalid unavailable interval: {unavailable}")
            fixed_start = model.NewConstant(start)
            fixed_end = model.NewConstant(start + duration)
            intervals.append(
                model.NewIntervalVar(
                    fixed_start,
                    duration,
                    fixed_end,
                    f"unavailable_{machine}_{index}",
                )
            )
        if intervals:
            model.AddNoOverlap(intervals)

    makespan = model.NewIntVar(0, horizon, "makespan")
    model.AddMaxEquality(makespan, list(job_ends.values()))
    if fixed_makespan is not None:
        model.Add(makespan == int(fixed_makespan))
    # The late-job deadline is a hard event constraint; objective-change due dates are soft.
    if view.scenario == "late_added_job":
        for job_id, deadline in view.job_deadlines.items():
            if job_id in job_ends:
                model.Add(job_ends[job_id] <= int(deadline))
    if target_job_id is not None:
        if target_job_id not in job_ends:
            raise KeyError(target_job_id)
        if maximize_target:
            model.Maximize(job_ends[target_job_id])
        else:
            model.Minimize(job_ends[target_job_id])
    elif view.objective_type == "weighted_tardiness":
        tardiness = []
        for job_id, job_end in job_ends.items():
            due = int(view.job_deadlines.get(job_id, horizon))
            weight = int(view.weights.get(job_id, 1))
            tardy = model.NewIntVar(0, horizon, f"tardiness_{job_id}")
            model.AddMaxEquality(tardy, [job_end - due, 0])
            tardiness.append(weight * tardy)
        model.Minimize(sum(tardiness))
    else:
        model.Minimize(makespan)

    return ModelObjects(model, starts, ends, job_ends, makespan)


def _solver(limit_s: float, workers: int, seed: int) -> cp_model.CpSolver:
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(limit_s)
    solver.parameters.num_search_workers = int(workers)
    solver.parameters.random_seed = int(seed)
    return solver


def schedule_from_solution(view: EnvironmentView, objects: ModelObjects, solver: cp_model.CpSolver) -> Schedule:
    operations: list[ScheduleOperation] = []
    jobs = {job.job_id: job for job in view.jobs}
    for job in view.jobs:
        for operation in job.operations:
            start = int(solver.Value(objects.starts[operation.operation_id]))
            end = int(solver.Value(objects.ends[operation.operation_id]))
            operations.append(
                ScheduleOperation(
                    job_id=job.job_id,
                    operation_id=operation.operation_id,
                    machine_id=operation.machine_id,
                    start=start,
                    duration=operation.duration,
                    end=end,
                )
            )
    assert len(operations) == sum(len(job.operations) for job in jobs.values())
    return Schedule(view.view_id, view.environment_version, view.objective_type, operations)


def recompute_objectives(view: EnvironmentView, schedule: Schedule) -> dict[str, int]:
    """Recompute objective values without trusting candidate metadata."""
    job_ends: dict[str, int] = {}
    for operation in schedule.operations:
        job_ends[operation.job_id] = max(job_ends.get(operation.job_id, 0), int(operation.end))
    makespan = max(job_ends.values(), default=0)
    weighted_tardiness = 0
    for job_id, end in job_ends.items():
        due = int(view.job_deadlines.get(job_id, 0))
        weight = int(view.weights.get(job_id, 1))
        weighted_tardiness += weight * max(0, end - due)
    objective_value = weighted_tardiness if view.objective_type == "weighted_tardiness" else makespan
    return {
        "makespan": makespan,
        "weighted_tardiness": weighted_tardiness,
        "objective_value": objective_value,
    }


def solve_view(
    view: EnvironmentView,
    *,
    limit_s: float = REFERENCE_LIMIT_SECONDS,
    workers: int = SOLVER_WORKERS,
    seed: int = SOLVER_SEED,
    fixed_makespan: int | None = None,
    target_job_id: str | None = None,
    maximize_target: bool = False,
) -> dict[str, Any]:
    objects = build_cp_sat(
        view,
        fixed_makespan=fixed_makespan,
        target_job_id=target_job_id,
        maximize_target=maximize_target,
    )
    solver = _solver(limit_s, workers, seed)
    status = solver.Solve(objects.model)
    status_name = solver.StatusName(status)
    result: dict[str, Any] = {
        "status": status_name,
        "limit_seconds": float(limit_s),
        "workers": int(workers),
        "seed": int(seed),
        "view_id": view.view_id,
        "environment_version": view.environment_version,
        "objective_type": view.objective_type,
    }
    if status_name == "OPTIMAL":
        schedule = schedule_from_solution(view, objects, solver)
        result["schedule"] = schedule.to_dict()
        result.update(recompute_objectives(view, schedule))
        result["solver_objective"] = float(solver.ObjectiveValue())
    else:
        result["schedule"] = None
        result["makespan"] = None
        result["weighted_tardiness"] = None
        result["objective_value"] = None
    return result


def schedule_conflicts_interval(
    schedule: Schedule, machine_id: str, start: int, duration: int
) -> bool:
    end = start + duration
    return any(
        op.machine_id == machine_id and max(op.start, start) < min(op.end, end)
        for op in schedule.operations
    )
