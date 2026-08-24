"""Bin Packing CP-SAT 求解器：reference/gold 生成 + 候选执行共用。"""

from __future__ import annotations

from typing import Any

from ortools.sat.python import cp_model

from .schema import BinPackingView, PackingSchedule

REFERENCE_LIMIT_SECONDS = 600.0
CANDIDATE_LIMIT_SECONDS = 60.0
SOLVER_WORKERS = 1
SOLVER_SEED = 42

GLASS = "glass"
FOOD = "food"
ELECTRONICS = "electronics"
GENERAL = "general"
ZONE_C = "C"


def _unavailable_bin_ids(view: BinPackingView) -> set[str]:
    return {str(item["bin_id"]) for item in view.bin_unavailability}


def _used_bins_constraint(
    model: cp_model.CpModel,
    assign: dict[tuple[str, str], cp_model.IntVar],
    bin_used: dict[str, cp_model.IntVar],
    items: list[Any],
    bins: list[Any],
    view: BinPackingView,
) -> None:
    """bin_used[b] == 1 iff any item is assigned to b; also enforce capacity."""
    item_weight = {i.item_id: i.weight for i in items}
    item_volume = {i.item_id: i.volume for i in items}
    item_cat = {i.item_id: i.category for i in items}
    capacity_override = {k: v for k, v in view.capacity_changes.items()}

    for b in bins:
        cap_w = int(capacity_override.get(b.bin_id, b.weight_cap))
        cap_v = b.volume_cap  # capacity_change 只影响承重，容积不变
        if b.bin_id in _unavailable_bin_ids(view):
            # bin unavailable: cannot be used
            model.Add(bin_used[b.bin_id] == 0)
            for i in items:
                model.Add(assign[(i.item_id, b.bin_id)] == 0)
            continue
        # if bin used -> sum weight <= cap_w and sum volume <= cap_v
        model.Add(
            sum(item_weight[i.item_id] * assign[(i.item_id, b.bin_id)] for i in items)
            <= cap_w * bin_used[b.bin_id]
        )
        model.Add(
            sum(item_volume[i.item_id] * assign[(i.item_id, b.bin_id)] for i in items)
            <= cap_v * bin_used[b.bin_id]
        )


def build_cp_sat(view: BinPackingView) -> tuple[cp_model.CpModel, dict[str, Any]]:
    """Build the CP-SAT model; returns (model, objects)."""
    items = view.items
    bins = view.bins
    model = cp_model.CpModel()

    assign: dict[tuple[str, str], cp_model.IntVar] = {}
    for i in items:
        for b in bins:
            assign[(i.item_id, b.bin_id)] = model.NewBoolVar(f"assign_{i.item_id}_{b.bin_id}")
    bin_used: dict[str, cp_model.IntVar] = {
        b.bin_id: model.NewBoolVar(f"bin_used_{b.bin_id}") for b in bins
    }

    # 1. each item in exactly one bin
    for i in items:
        model.AddExactlyOne(assign[(i.item_id, b.bin_id)] for b in bins)

    # 2. capacity + used semantics
    _used_bins_constraint(model, assign, bin_used, items, bins, view)

    # 3. glass items: each glass bin can contain only glass items
    glass_ids = {i.item_id for i in items if i.category == GLASS}
    non_glass_ids = {i.item_id for i in items if i.category != GLASS}
    for b in bins:
        for g in glass_ids:
            for n in non_glass_ids:
                model.Add(assign[(g, b.bin_id)] + assign[(n, b.bin_id)] <= 1)

    # 4. food and electronics cannot share a bin
    food_ids = {i.item_id for i in items if i.category == FOOD}
    elec_ids = {i.item_id for i in items if i.category == ELECTRONICS}
    for b in bins:
        for f in food_ids:
            for e in elec_ids:
                model.Add(assign[(f, b.bin_id)] + assign[(e, b.bin_id)] <= 1)

    # 5. zone C bins only general items
    for b in bins:
        if b.zone == ZONE_C:
            for i in items:
                if i.category != GENERAL:
                    model.Add(assign[(i.item_id, b.bin_id)] == 0)

    # 6. priority=1 items must be packed (they are in items; assign exactly one already enforces)
    #    (all items in the view must be packed; priority only affects soft preference below)

    objects = {"assign": assign, "bin_used": bin_used}
    return model, objects


def solve_view(view: BinPackingView, *, limit_seconds: float = REFERENCE_LIMIT_SECONDS) -> dict[str, Any]:
    """Deterministic reference solve: OPTIMAL packing for the view."""
    model, objects = build_cp_sat(view)
    assign = objects["assign"]
    bin_used = objects["bin_used"]

    if view.objective_type == "max_utilization":
        # maximize total packed weight with strong penalty on used bins (lexicographic approx)
        big_m = 10_000
        model.Maximize(
            sum(i.weight * assign[(i.item_id, b.bin_id)] for i in view.items for b in view.bins)
            - big_m * sum(bin_used[b.bin_id] for b in view.bins)
        )
    else:
        model.Minimize(sum(bin_used[b.bin_id] for b in view.bins))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = limit_seconds
    solver.parameters.num_search_workers = SOLVER_WORKERS
    solver.parameters.random_seed = SOLVER_SEED
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"status": "INFEASIBLE", "schedule": None, "objective_value": None}

    schedule = PackingSchedule(
        view_id=view.view_id,
        environment_version=view.environment_version,
        objective_type=view.objective_type,
        assignments=[
            {"item_id": i.item_id, "bin_id": b.bin_id}
            for i in view.items
            for b in view.bins
            if solver.Value(assign[(i.item_id, b.bin_id)]) == 1
        ],
    )
    used_bins = [b.bin_id for b in view.bins if solver.Value(bin_used[b.bin_id]) == 1]
    total_weight = sum(i.weight for i in view.items)
    used_cap = sum(b.weight_cap for b in view.bins if b.bin_id in used_bins)
    utilization = (total_weight / used_cap) if used_cap > 0 else 0.0
    return {
        "status": "OPTIMAL" if status == cp_model.OPTIMAL else "FEASIBLE",
        "schedule": schedule.to_dict(),
        "objective_value": int(solver.ObjectiveValue()),
        "num_bins": len(used_bins),
        "used_bins": used_bins,
        "utilization": round(utilization, 4),
        "limit_seconds": limit_seconds,
        "solver_objective": float(solver.ObjectiveValue()),
        "seed": SOLVER_SEED,
        "workers": SOLVER_WORKERS,
    }
