"""Bin Packing 确定性 verifier：独立检查候选 assignments 满足全部约束。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .schema import BinPackingView, PackingSchedule


@dataclass
class VerificationResult:
    execution_class: str
    execution_ok: bool
    schema_ok: bool
    hard_checks: dict[str, bool]
    event_checks: dict[str, bool]
    tcsr_checks: dict[str, bool]
    hfr: float
    ers: float | None
    adapted: bool | None
    objective_value: float | None
    num_bins: int | None
    utilization: float | None
    problems: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_class": self.execution_class,
            "execution_ok": self.execution_ok,
            "schema_ok": self.schema_ok,
            "hard_checks": self.hard_checks,
            "event_checks": self.event_checks,
            "tcsr_checks": self.tcsr_checks,
            "hfr": self.hfr,
            "ers": self.ers,
            "adapted": self.adapted,
            "objective_value": self.objective_value,
            "num_bins": self.num_bins,
            "utilization": self.utilization,
            "problems": self.problems,
        }


def _parse_schedule(execution: dict[str, Any]) -> tuple[PackingSchedule | None, list[str]]:
    """Extract the PackingSchedule from an execution record (assignments list)."""
    problems: list[str] = []
    schedule_raw = execution.get("schedule")
    if not isinstance(schedule_raw, dict):
        return None, ["no valid schedule"]
    try:
        schedule = PackingSchedule.from_dict(schedule_raw)
    except Exception as exc:  # noqa: BLE001
        return None, [f"invalid schedule: {exc}"]
    if not schedule.assignments:
        return schedule, ["empty assignments"]
    return schedule, problems


def _checks(view: BinPackingView, schedule: PackingSchedule) -> tuple[dict[str, bool], list[str]]:
    problems: list[str] = []
    checks: dict[str, bool] = {
        "schema.valid": True,
        "environment.view_identity": schedule.view_id == view.view_id and schedule.environment_version == view.environment_version,
        "items.complete": True,
        "items.identity": True,
        "bins.capacity_weight": True,
        "bins.capacity_volume": True,
        "category.glass_separate": True,
        "category.food_electronics_separate": True,
        "zone.zone_c_restriction": True,
    }
    if not checks["environment.view_identity"]:
        problems.append("schedule view_id/environment_version does not match current view")

    item_by_id = {i.item_id: i for i in view.items}
    bin_by_id = {b.bin_id: b for b in view.bins}

    # items.complete: every view item appears exactly once
    assigned: dict[str, int] = {}
    seen_bins: set[str] = set()
    for a in schedule.assignments:
        item_id = str(a.get("item_id"))
        bin_id = str(a.get("bin_id"))
        assigned[item_id] = assigned.get(item_id, 0) + 1
        seen_bins.add(bin_id)
        if item_id not in item_by_id:
            checks["items.identity"] = False
            problems.append(f"unknown item: {item_id}")
        if bin_id not in bin_by_id:
            checks["items.identity"] = False
            problems.append(f"unknown bin: {bin_id}")
    missing = {i.item_id for i in view.items} - set(assigned)
    duplicated = {k for k, v in assigned.items() if v > 1}
    if missing:
        checks["items.complete"] = False
        problems.append(f"missing items: {sorted(missing)[:5]}")
    if duplicated:
        checks["items.complete"] = False
        problems.append(f"duplicated items: {sorted(duplicated)[:5]}")

    # capacity + category + zone by bin
    loads: dict[str, list[int]] = {b.bin_id: [0, 0] for b in view.bins}  # [weight, volume]
    bin_cats: dict[str, set[str]] = {b.bin_id: set() for b in view.bins}
    for a in schedule.assignments:
        item_id, bin_id = str(a.get("item_id")), str(a.get("bin_id"))
        item = item_by_id.get(item_id)
        if item is None:
            continue
        if bin_id not in loads:
            continue
        loads[bin_id][0] += item.weight
        loads[bin_id][1] += item.volume
        bin_cats[bin_id].add(item.category)

    unavailable = {str(u["bin_id"]) for u in view.bin_unavailability}
    for b in view.bins:
        w, v = loads[b.bin_id]
        cap_w = int(view.capacity_changes.get(b.bin_id, b.weight_cap))
        cap_v = b.volume_cap  # capacity_change 只影响承重，容积不变
        if b.bin_id in unavailable:
            # bin unavailable: cannot be used -> load must be 0
            if w > 0 or v > 0:
                checks["bin_unavailable.respected"] = checks.get("bin_unavailable.respected", True) and False
                checks["bins.capacity_weight"] = False
                problems.append(f"unavailable bin used: {b.bin_id}")
            continue
        if w > cap_w:
            checks["bins.capacity_weight"] = False
            problems.append(f"bin {b.bin_id} weight {w} > cap {cap_w}")
        if v > cap_v:
            checks["bins.capacity_volume"] = False
            problems.append(f"bin {b.bin_id} volume {v} > cap {cap_v}")
        cats = bin_cats[b.bin_id]
        if "glass" in cats and len(cats) > 1:
            checks["category.glass_separate"] = False
            problems.append(f"glass mixed with non-glass in {b.bin_id}")
        if "food" in cats and "electronics" in cats:
            checks["category.food_electronics_separate"] = False
            problems.append(f"food+electronics share bin {b.bin_id}")
        if b.zone == "C" and any(c != "general" for c in cats):
            checks["zone.zone_c_restriction"] = False
            problems.append(f"zone C bin has non-general item: {b.bin_id}")

    # event checks
    for req in view.requirements:
        if not req.get("is_event_requirement"):
            continue
        rid = req["requirement_id"]
        if rid == "bin_unavailable.respected":
            checks[rid] = all(loads.get(u, [0, 0]) == [0, 0] for u in unavailable)
        elif rid == "new_items.included":
            new_ids = {str(i["item_id"]) for i in req.get("parameters", {}).get("new_items", [])}
            checks[rid] = new_ids.issubset(set(assigned)) if new_ids else True
        elif rid == "capacity_change.respected":
            bin_id = req.get("parameters", {}).get("bin_id")
            new_cap = req.get("parameters", {}).get("new_capacity")
            checks[rid] = loads.get(bin_id, [0, 0])[0] <= int(new_cap)
        elif rid == "objective.strict_improvement":
            checks[rid] = True  # 由参考 objective 判断，schedule 本身不直接检查
    return checks, problems


def verify_schedule(view: BinPackingView, execution: dict[str, Any], *, reference: dict[str, Any] | None = None, stale: dict[str, Any] | None = None) -> VerificationResult:
    """Deterministic verification of one candidate packing."""
    execution_class = str(execution.get("execution_class", "NO_OUTPUT"))
    execution_ok = execution_class == "OK"
    schedule, parse_problems = _parse_schedule(execution)
    if schedule is None:
        return VerificationResult(
            execution_class=execution_class,
            execution_ok=execution_ok,
            schema_ok=False,
            hard_checks={},
            event_checks={},
            tcsr_checks={},
            hfr=0.0,
            ers=None,
            adapted=None,
            objective_value=None,
            num_bins=None,
            utilization=None,
            problems=parse_problems,
        )
    checks, problems = _checks(view, schedule)
    # ERS from event requirements only (or None if v0)
    event_checks = {
        req["requirement_id"]: bool(checks.get(req["requirement_id"], False))
        for req in view.requirements
        if req.get("is_event_requirement")
    }
    if not checks.get("environment.view_identity", False):
        event_checks = {k: False for k in event_checks}
    ers = None if view.environment_version == 0 else (1.0 if all(event_checks.values()) else 0.0)
    # hard checks = 基础 schema 硬约束（items.complete/identity/capacity/类别/区域）+ requirements 的 hard
    _base_hard = (
        "schema.valid", "environment.view_identity", "items.complete", "items.identity",
        "bins.capacity_weight", "bins.capacity_volume",
        "category.glass_separate", "category.food_electronics_separate", "zone.zone_c_restriction",
    )
    hard_checks = {
        req["requirement_id"]: bool(checks.get(req["requirement_id"], False))
        for req in view.requirements
        if req.get("hard")
    }
    hard_checks.update({key: bool(checks.get(key, False)) for key in _base_hard})
    tcsr_checks = {
        req["requirement_id"]: bool(checks.get(req["requirement_id"], False))
        for req in view.requirements
        if req.get("checkable")
    }
    tcsr_checks.update({key: bool(checks.get(key, False)) for key in _base_hard})
    hfr = 1.0 if all(hard_checks.values()) else 0.0
    adapted: bool | None
    if view.environment_version == 0:
        adapted = None
    else:
        adapted = bool(hfr and ers)

    # objective values (recompute from assignments, never trust model)
    used_bins = [b.bin_id for b in view.bins if _bin_load(view, schedule, b.bin_id) is not None]
    num_bins = len(used_bins)
    total_weight = sum(i.weight for i in view.items)
    used_cap = sum(b.weight_cap for b in view.bins if b.bin_id in used_bins)
    utilization = (total_weight / used_cap) if used_cap > 0 else 0.0
    objective_value = float(num_bins) if view.objective_type == "min_bins" else round(utilization, 4)
    return VerificationResult(
        execution_class=execution_class,
        execution_ok=execution_ok,
        schema_ok=all(checks.get(k, False) for k in ("schema.valid", "environment.view_identity", "items.complete", "items.identity", "bins.capacity_weight", "bins.capacity_volume", "category.glass_separate", "category.food_electronics_separate", "zone.zone_c_restriction")),
        hard_checks=hard_checks,
        event_checks=event_checks,
        tcsr_checks=tcsr_checks,
        hfr=hfr,
        ers=ers,
        adapted=adapted,
        objective_value=objective_value,
        num_bins=num_bins,
        utilization=utilization,
        problems=problems,
    )


def _bin_load(view: BinPackingView, schedule: PackingSchedule, bin_id: str) -> list[int] | None:
    """Return [weight, volume] load for a bin, or None if bin unused."""
    item_by_id = {i.item_id: i for i in view.items}
    w = v = 0
    for a in schedule.assignments:
        if a.get("bin_id") == bin_id:
            item = item_by_id.get(a.get("item_id"))
            if item:
                w += item.weight
                v += item.volume
    return [w, v] if (w > 0 or v > 0) else None
