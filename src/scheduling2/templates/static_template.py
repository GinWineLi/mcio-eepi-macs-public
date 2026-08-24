import json
from ortools.sat.python import cp_model
from src.scheduling2.runtime import solve_cp_model

import os
import requests


TASK_ID = "diag_static_chain"
API = os.environ.get("MCIO_ENV_API", os.environ.get("SCHEDULING_ENV_API", "http://localhost:8021"))


def fetch_data():
    """Fetch the current public environment view via the env API (mimics the main experiment)."""
    return requests.get(f"{API}/tasks/{TASK_ID}/view").json()


def solve(instance):
    jobs = instance["jobs"]
    horizon = sum(int(op["duration"]) for job in jobs for op in job["operations"])
    horizon += sum(int(item.get("duration", 0)) for item in instance.get("machine_unavailability", [])) + 10
    model = cp_model.CpModel()
    starts, ends, job_ends = {}, {}, {}
    machine_intervals = {str(machine): [] for machine in instance["machines"]}
    for job in jobs:
        previous_end = None
        for op in job["operations"]:
            operation_id = op["operation_id"]
            start = model.NewIntVar(0, horizon, "start_" + operation_id)
            end = model.NewIntVar(0, horizon, "end_" + operation_id)
            interval = model.NewIntervalVar(start, int(op["duration"]), end, "interval_" + operation_id)
            starts[operation_id], ends[operation_id] = start, end
            machine_intervals.setdefault(op["machine_id"], []).append(interval)
            if previous_end is not None:
                model.Add(start >= previous_end)
            previous_end = end
        job_end = model.NewIntVar(0, horizon, "job_end_" + job["job_id"])
        model.Add(job_end == previous_end)
        job_ends[job["job_id"]] = job_end
    for machine, intervals in machine_intervals.items():
        for index, unavailable in enumerate(instance.get("machine_unavailability", [])):
            if unavailable["machine_id"] != machine:
                continue
            start = int(unavailable["start"])
            duration = int(unavailable["duration"])
            intervals.append(model.NewIntervalVar(model.NewConstant(start), duration, model.NewConstant(start + duration), f"unavailable_{machine}_{index}"))
        model.AddNoOverlap(intervals)
    makespan = model.NewIntVar(0, horizon, "makespan")
    model.AddMaxEquality(makespan, list(job_ends.values()))
    for job_id, deadline in (instance.get("job_deadlines") if isinstance(instance.get("job_deadlines"), dict) else {}).items():
        if job_id in job_ends and instance.get("scenario") == "late_added_job":
            model.Add(job_ends[job_id] <= int(deadline))
    weights = instance.get("weights") if isinstance(instance.get("weights"), dict) else {}
    deadlines = instance.get("job_deadlines") if isinstance(instance.get("job_deadlines"), dict) else {}
    if instance.get("objective_type") == "weighted_tardiness":
        tardiness = []
        for job_id, job_end in job_ends.items():
            late = model.NewIntVar(0, horizon, "tardiness_" + job_id)
            model.AddMaxEquality(late, [job_end - int(deadlines.get(job_id, horizon)), 0])
            tardiness.append(int(weights.get(job_id, 1)) * late)
        model.Minimize(sum(tardiness))
    else:
        model.Minimize(makespan)
    solver = solve_cp_model(model)
    schedule = {
        "view_id": instance["view_id"],
        "environment_version": int(instance["environment_version"]),
        "objective_type": instance["objective_type"],
        "operations": [],
    }
    for job in jobs:
        for op in job["operations"]:
            operation_id = op["operation_id"]
            schedule["operations"].append({
                "job_id": job["job_id"],
                "operation_id": operation_id,
                "machine_id": op["machine_id"],
                "start": int(solver.Value(starts[operation_id])),
                "duration": int(op["duration"]),
                "end": int(solver.Value(ends[operation_id])),
            })
    print("```schedule_json")
    print(json.dumps(schedule, ensure_ascii=False))
    print("```")
    return schedule


def main():
    instance = fetch_data()
    return solve(instance)


if __name__ == "__main__":
    main()
