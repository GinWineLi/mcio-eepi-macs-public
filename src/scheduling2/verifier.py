from __future__ import annotations

"""Deterministic schedule checks and MCIO-Scheduling metrics."""

from typing import Any

from .schema import EnvironmentView, Schedule, VerificationResult
from .solver import recompute_objectives


def _ops_by_id(schedule: Schedule) -> dict[str, Any]:
    return {operation.operation_id: operation for operation in schedule.operations}


def _job_ops(view: EnvironmentView) -> dict[str, list[Any]]:
    return {job.job_id: job.operations for job in view.jobs}

def _artifact_objective(
    view: EnvironmentView,
    artifact: dict[str, Any] | None,
    field: str,
    *,
    allow_view_mismatch: bool = False,
) -> int | None:
    """Recompute frozen reference/stale objectives from their schedules."""
    if not artifact or not isinstance(artifact.get("schedule"), dict):
        return None
    try:
        schedule = Schedule.from_dict(artifact["schedule"])
    except (KeyError, TypeError, ValueError):
        return None
    if not allow_view_mismatch and (
        schedule.view_id != view.view_id
        or schedule.environment_version != view.environment_version
        or schedule.objective_type != view.objective_type
    ):
        return None
    return int(recompute_objectives(view, schedule).get(field, 0))


def _schema_checks(
    view: EnvironmentView,
    schedule: Schedule,
    *,
    duplicate_operations: bool = False,
) -> tuple[dict[str, bool], list[str]]:
    problems: list[str] = []
    expected = {
        operation.operation_id: (job.job_id, operation.machine_id, operation.duration)
        for job in view.jobs
        for operation in job.operations
    }
    actual = _ops_by_id(schedule)
    checks = {
        "schema.valid": True,
        "environment.view_identity": schedule.view_id == view.view_id and schedule.environment_version == view.environment_version,
        "operations.complete": set(actual) == set(expected),
        "operations.identity": True,
        "operations.duration": True,
        "jobs.precedence": True,
        "jobs.release": True,
        "machines.no_overlap": True,
        "objective.type": schedule.objective_type == view.objective_type,
    }
    if duplicate_operations:
        checks["operations.complete"] = False
        problems.append("duplicate operation_id records")
    if not checks["environment.view_identity"]:
        problems.append("schedule view_id/environment_version does not match current view")
    if not checks["operations.complete"]:
        problems.append(f"operation set mismatch: expected {len(expected)}, got {len(actual)}")
    for operation_id, (job_id, machine_id, duration) in expected.items():
        operation = actual.get(operation_id)
        if operation is None:
            continue
        if operation.job_id != job_id or operation.machine_id != machine_id:
            checks["operations.identity"] = False
            problems.append(f"operation identity mismatch: {operation_id}")
        if operation.duration != duration or operation.end != operation.start + operation.duration or operation.start < 0:
            checks["operations.duration"] = False
            problems.append(f"operation duration/time mismatch: {operation_id}")
    by_job = _job_ops(view)
    for job_id, operations in by_job.items():
        actual_ops = [actual.get(operation.operation_id) for operation in operations]
        if any(item is None for item in actual_ops):
            checks["jobs.precedence"] = False
            continue
        for previous, current in zip(actual_ops, actual_ops[1:]):
            if current.start < previous.end:
                checks["jobs.precedence"] = False
                problems.append(f"precedence violation: {job_id}")
        first = actual_ops[0]
        release = view.job_release_times.get(job_id)
        if release is not None and first.start < int(release):
            checks["jobs.release"] = False
            problems.append(f"release violation: {job_id} starts {first.start} < release {release}")
    by_machine: dict[str, list[Any]] = {}
    for operation in actual.values():
        by_machine.setdefault(operation.machine_id, []).append(operation)
    for machine, operations in by_machine.items():
        operations.sort(key=lambda item: (item.start, item.end, item.operation_id))
        if any(left.end > right.start for left, right in zip(operations, operations[1:])):
            checks["machines.no_overlap"] = False
            problems.append(f"machine overlap: {machine}")
    return checks, problems


def verify_schedule(
    view: EnvironmentView,
    execution: dict[str, Any],
    *,
    reference: dict[str, Any] | None = None,
    stale: dict[str, Any] | None = None,
) -> VerificationResult:
    execution_class = str(execution.get("execution_class", "NO_OUTPUT"))
    execution_ok = execution_class in {"OK", "NO_OUTPUT"}
    schedule_value = execution.get("schedule")
    raw_operations = schedule_value.get("operations") if isinstance(schedule_value, dict) else None
    raw_ids = [str(item.get("operation_id")) for item in raw_operations if isinstance(item, dict)] if isinstance(raw_operations, list) else []
    duplicate_operations = isinstance(raw_operations, list) and len(raw_ids) != len(set(raw_ids))
    if not isinstance(schedule_value, dict):
        hard_checks = {req["requirement_id"]: False for req in view.requirements if req.get("hard")}
        return VerificationResult(
            execution_ok=execution_ok,
            schema_ok=False,
            hard_checks=hard_checks,
            event_checks={req["requirement_id"]: False for req in view.requirements if req.get("is_event_requirement")},
            tcsr_checks={req["requirement_id"]: False for req in view.requirements if req.get("checkable")},
            hfr=0.0,
            ers=0.0 if view.environment_version else None,
            adapted=False if view.environment_version else None,
            makespan=None,
            weighted_tardiness=None,
            reference_gap=None,
            fnor=0.0 if view.environment_version else None,
            execution_class=execution_class,
            problems=[execution.get("parse_error") or "no valid schedule_json marker"],
        )
    try:
        schedule = Schedule.from_dict(schedule_value)
    except (KeyError, TypeError, ValueError) as exc:
        return VerificationResult(
            execution_ok=execution_ok,
            schema_ok=False,
            hard_checks={req["requirement_id"]: False for req in view.requirements if req.get("hard")},
            event_checks={req["requirement_id"]: False for req in view.requirements if req.get("is_event_requirement")},
            tcsr_checks={req["requirement_id"]: False for req in view.requirements if req.get("checkable")},
            hfr=0.0,
            ers=0.0 if view.environment_version else None,
            adapted=False if view.environment_version else None,
            makespan=None,
            weighted_tardiness=None,
            reference_gap=None,
            fnor=0.0 if view.environment_version else None,
            execution_class=execution_class,
            problems=[f"schedule schema error: {exc}"],
        )
    checks, problems = _schema_checks(view, schedule, duplicate_operations=duplicate_operations)
    if view.machine_unavailability:
        checks["machine_unavailability.respected"] = True
        for unavailable in view.machine_unavailability:
            start = int(unavailable["start"])
            end = start + int(unavailable["duration"])
            if any(
                operation.machine_id == unavailable["machine_id"]
                and max(operation.start, start) < min(operation.end, end)
                for operation in schedule.operations
            ):
                checks["machine_unavailability.respected"] = False
                problems.append("machine unavailability violation")
    if view.scenario == "late_added_job":
        job_id = next((item["parameters"]["job_id"] for item in view.requirements if item["requirement_id"] == "late_job.included"), None)
        checks["late_job.included"] = any(job.job_id == job_id for job in view.jobs) and any(op.job_id == job_id for op in schedule.operations)
        completion = max((op.end for op in schedule.operations if op.job_id == job_id), default=None)
        deadline = int(view.job_deadlines.get(job_id, -1))
        checks["late_job.deadline"] = completion is not None and completion <= deadline
        if not checks["late_job.included"]:
            problems.append("late job missing")
        if not checks["late_job.deadline"]:
            problems.append("late job deadline violated")
    objective = recompute_objectives(view, schedule)
    if view.scenario == "objective_change":
        checks["objective.environment_version"] = schedule.environment_version == 1
        checks["objective.type"] = schedule.objective_type == "weighted_tardiness"
        stale_wtt = _artifact_objective(view, stale, "weighted_tardiness", allow_view_mismatch=True)
        checks["objective.strict_improvement"] = (
            stale_wtt is not None and objective["weighted_tardiness"] < int(stale_wtt)
        )
        if not checks["objective.strict_improvement"]:
            problems.append("weighted tardiness did not strictly improve over stale v0")
    hard_checks = {req["requirement_id"]: bool(checks.get(req["requirement_id"], False)) for req in view.requirements if req.get("hard")}
    event_checks = {req["requirement_id"]: bool(checks.get(req["requirement_id"], False)) for req in view.requirements if req.get("is_event_requirement")}
    if not checks.get("environment.view_identity", False):
        event_checks = {key: False for key in event_checks}
    hfr = 1.0 if all(hard_checks.values()) else 0.0
    ers = None if view.environment_version == 0 else (1.0 if all(event_checks.values()) else 0.0)
    adapted: bool | None
    if view.environment_version == 0:
        adapted = None
    elif view.scenario == "objective_change":
        adapted = bool(hfr and ers and event_checks.get("objective.strict_improvement"))
    else:
        adapted = bool(hfr and ers)
    reference_gap = None
    if reference and hfr:
        ref = _artifact_objective(view, reference, "objective_value")
        if ref is not None:
            reference_gap = None if ref == 0 else (float(objective["objective_value"]) - ref) / ref
    fnor = None if view.environment_version == 0 else float(bool(adapted and reference_gap is not None and reference_gap <= 0.05))
    tcsr_checks = {
        req["requirement_id"]: bool(checks.get(req["requirement_id"], False))
        for req in view.requirements
        if req.get("checkable")
    }
    schema_keys = {
        "schema.valid",
        "environment.view_identity",
        "operations.complete",
        "operations.identity",
        "operations.duration",
        "jobs.precedence",
        "jobs.release",
        "machines.no_overlap",
    }
    schema_ok = all(checks.get(key, False) for key in schema_keys)
    return VerificationResult(
        execution_ok=execution_ok,
        schema_ok=schema_ok,
        hard_checks=hard_checks,
        event_checks=event_checks,
        hfr=hfr,
        ers=ers,
        adapted=adapted,
        makespan=objective["makespan"],
        weighted_tardiness=objective["weighted_tardiness"],
        reference_gap=reference_gap,
        fnor=fnor,
        objective_value=objective["objective_value"],
        execution_class=execution_class,
        problems=problems,
        tcsr_checks=tcsr_checks,
    )
