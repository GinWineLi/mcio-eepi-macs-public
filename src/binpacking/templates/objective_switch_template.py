import json
import os
import requests
from ortools.sat.python import cp_model
from src.mcio_runtime.runtime import solve_cp_model


def fetch_data():
    return requests.get(f"{os.environ.get('MCIO_ENV_API', os.environ.get('BINPACKING_ENV_API', 'http://localhost:8022'))}/tasks/{TASK_ID}/view").json()


TASK_ID = "objective_switch_template"


def solve(instance):
    bins = instance["bins"]
    items = instance["items"]
    model = cp_model.CpModel()
    assign = {}
    for i in items:
        for b in bins:
            assign[(i["item_id"], b["bin_id"])] = model.NewBoolVar(f"assign_{i['item_id']}_{b['bin_id']}")
    bin_used = {b["bin_id"]: model.NewBoolVar(f"bin_used_{b['bin_id']}") for b in bins}

    # each item in exactly one bin
    for i in items:
        model.AddExactlyOne(assign[(i["item_id"], b["bin_id"])] for b in bins)

    # capacity + used semantics
    for b in bins:
        cap_w = int(instance.get("capacity_changes", {}).get(b["bin_id"], b["weight_cap"]))
        cap_v = b["volume_cap"]
        if any(u.get("bin_id") == b["bin_id"] for u in instance.get("bin_unavailability", [])):
            model.Add(bin_used[b["bin_id"]] == 0)
            for i in items:
                model.Add(assign[(i["item_id"], b["bin_id"])] == 0)
            continue
        model.Add(sum(i["weight"] * assign[(i["item_id"], b["bin_id"])] for i in items) <= cap_w * bin_used[b["bin_id"]])
        model.Add(sum(i["volume"] * assign[(i["item_id"], b["bin_id"])] for i in items) <= cap_v * bin_used[b["bin_id"]])

    # glass separate
    glass = [i["item_id"] for i in items if i["category"] == "glass"]
    non_glass = [i["item_id"] for i in items if i["category"] != "glass"]
    for b in bins:
        for g in glass:
            for n in non_glass:
                model.Add(assign[(g, b["bin_id"])] + assign[(n, b["bin_id"])] <= 1)

    # food/electronics separate
    food = [i["item_id"] for i in items if i["category"] == "food"]
    elec = [i["item_id"] for i in items if i["category"] == "electronics"]
    for b in bins:
        for f in food:
            for e in elec:
                model.Add(assign[(f, b["bin_id"])] + assign[(e, b["bin_id"])] <= 1)

    # zone C only general
    for b in bins:
        if b["zone"] == "C":
            for i in items:
                if i["category"] != "general":
                    model.Add(assign[(i["item_id"], b["bin_id"])] == 0)

    big_m = 10000
    model.Maximize(sum(i["weight"] * assign[(i["item_id"], b["bin_id"])] for i in items for b in bins) - big_m * sum(bin_used[b["bin_id"]] for b in bins))
    solver = solve_cp_model(model)
    schedule = {
        "view_id": instance["view_id"],
        "environment_version": int(instance["environment_version"]),
        "objective_type": instance["objective_type"],
        "assignments": [
            {"item_id": i["item_id"], "bin_id": b["bin_id"]}
            for i in items
            for b in bins
            if solver.Value(assign[(i["item_id"], b["bin_id"])]) == 1
        ],
    }
    print("```schedule_json")
    print(json.dumps(schedule, ensure_ascii=False))
    print("```")
    return schedule


def main():
    return solve(fetch_data())


if __name__ == "__main__":
    main()
