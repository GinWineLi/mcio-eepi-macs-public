"""Bin Packing 数据集构建：3 base × 5 scenario = 15 episodes + references + stales。"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from .schema import Bin, BinPackingView, Item, canonical_json
from .solver import solve_view

BASE_NAMES = ("bp01", "bp02", "bp03")
SCENARIOS = ("static", "bin_unavailable", "new_items", "capacity_change", "objective_switch")
GENERATOR_SEED = 42
GENERATOR_VERSION = "binpacking-dataset-v1"

CATEGORIES = ("food", "electronics", "glass", "general")


def _seed(base_id: str, kind: str) -> int:
    digest = hashlib.sha256(f"bp.v1|{GENERATOR_SEED}|{base_id}|{kind}".encode()).hexdigest()
    return int(digest[:8], 16)


def _item_id(index: int) -> str:
    return f"I{index:03d}"


def _bin_id(index: int) -> str:
    return f"B{index:02d}"


def _gen_items(rng: random.Random, count: int, weight_range: tuple[int, int], volume_range: tuple[int, int]) -> list[dict[str, Any]]:
    items = []
    for idx in range(count):
        category = rng.choice(CATEGORIES)
        priority = rng.choices([1, 2, 3], weights=[0.25, 0.45, 0.30])[0]
        items.append({
            "item_id": _item_id(idx),
            "weight": rng.randint(*weight_range),
            "volume": rng.randint(*volume_range),
            "category": category,
            "priority": priority,
        })
    return items


def _gen_bins(rng: random.Random, count: int, wcap_range: tuple[int, int], vcap_range: tuple[int, int]) -> list[dict[str, Any]]:
    bins = []
    for idx in range(count):
        zone = rng.choices(["A", "B", "C"], weights=[0.4, 0.4, 0.2])[0]
        bins.append({
            "bin_id": _bin_id(idx),
            "weight_cap": rng.randint(*wcap_range),
            "volume_cap": rng.randint(*vcap_range),
            "zone": zone,
        })
    return bins


BASE_SPECS = {
    "bp01": {"items": 20, "bins": 8, "w_range": (3, 12), "v_range": (4, 16), "bw_range": (20, 45), "bv_range": (25, 55)},
    "bp02": {"items": 30, "bins": 10, "w_range": (3, 15), "v_range": (5, 20), "bw_range": (30, 60), "bv_range": (40, 75)},
    "bp03": {"items": 40, "bins": 12, "w_range": (3, 20), "v_range": (6, 25), "bw_range": (35, 70), "bv_range": (50, 90)},
}


def _base_view(base_id: str) -> BinPackingView:
    spec = BASE_SPECS[base_id]
    for attempt in range(50):
        rng = random.Random(_seed(base_id, "base") + attempt)
        bins = _gen_bins(rng, spec["bins"], spec["bw_range"], spec["bv_range"])
        items = _gen_items(rng, spec["items"], spec["w_range"], spec["v_range"])
        total_w = sum(i["weight"] for i in items)
        total_v = sum(i["volume"] for i in items)
        cap_w = sum(b["weight_cap"] for b in bins)
        cap_v = sum(b["volume_cap"] for b in bins)
        ratio_limit = 0.75 if base_id == "bp03" else 0.65
        # 可行性预检：总重/总体积不超过总容量比例（避免 infeasible 与超时）
        if total_w <= ratio_limit * cap_w and total_v <= ratio_limit * cap_v:
            return BinPackingView(
                base_id=base_id.upper(),
                scenario="static",
                view_id=f"{base_id.upper()}__v0",
                environment_version=0,
                objective_type="min_bins",
                bins=[Bin(bin_id=b["bin_id"], weight_cap=b["weight_cap"], volume_cap=b["volume_cap"], zone=b["zone"]) for b in bins],
                items=[Item(item_id=i["item_id"], weight=i["weight"], volume=i["volume"], category=i["category"], priority=i["priority"]) for i in items],
            )
    raise RuntimeError(f"cannot build feasible base: {base_id}")


def _view_dict(base_id: str, scenario: str, view_id: str, version: int, objective: str,
               bins: list[dict[str, Any]], items: list[dict[str, Any]],
               unavailability: list[dict[str, Any]] | None = None,
               capacity_changes: dict[str, int] | None = None,
               event_id: str | None = None, requirements: list[dict[str, Any]] | None = None) -> BinPackingView:
    return BinPackingView(
        base_id=base_id.upper(),
        scenario=scenario,
        view_id=view_id,
        environment_version=version,
        objective_type=objective,
        bins=[Bin(bin_id=b["bin_id"], weight_cap=b["weight_cap"], volume_cap=b["volume_cap"], zone=b["zone"]) for b in bins],
        items=[Item(item_id=i["item_id"], weight=i["weight"], volume=i["volume"], category=i["category"], priority=i["priority"]) for i in items],
        bin_unavailability=unavailability or [],
        capacity_changes=capacity_changes or {},
        event_id=event_id,
        requirements=requirements or [],
    )


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _event(event_type: str, base: BinPackingView, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "event_id": f"{base.base_id}__{event_type}__v1",
        "event_type": event_type,
        "base_id": base.base_id,
        "from_view_id": base.view_id,
        "to_view_id": f"{base.base_id}__{event_type}__v1",
        "payload": payload,
        "payload_sha256": _sha256_json(payload),
    }


def _public_event(event: dict[str, Any]) -> dict[str, Any]:
    payload = event["payload"]
    if event["event_type"] == "bin_unavailable":
        public_payload = {key: payload[key] for key in ("bin_id",)}
    elif event["event_type"] == "new_items":
        public_payload = {"new_items": payload["new_items"]}
    elif event["event_type"] == "capacity_change":
        public_payload = {key: payload[key] for key in ("bin_id", "new_capacity")}
    elif event["event_type"] == "objective_switch":
        public_payload = {key: payload[key] for key in ("objective_type",)}
    else:
        raise ValueError(f"unsupported event: {event['event_type']}")
    return {**{k: v for k, v in event.items() if k != "payload"}, "payload": public_payload, "payload_sha256": _sha256_json(public_payload)}


def _requirements(scenario: str, event: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    reqs = []
    for requirement_id in ("schema.valid", "environment.view_identity", "items.complete", "items.identity", "bins.capacity_weight", "bins.capacity_volume", "category.glass_separate", "category.food_electronics_separate", "zone.zone_c_restriction"):
        reqs.append({
            "requirement_id": requirement_id,
            "kind": requirement_id.split(".", 1)[0],
            "checkable": True,
            "hard": True,
            "is_event_requirement": False,
            "source": "protocol.v1",
            "parameters": {},
        })
    if scenario == "bin_unavailable" and event:
        reqs.append({"requirement_id": "bin_unavailable.respected", "kind": "bin_unavailable", "checkable": True, "hard": True, "is_event_requirement": True, "source": "event", "parameters": {"bin_id": event["payload"]["bin_id"]}})
    elif scenario == "new_items" and event:
        reqs.append({"requirement_id": "new_items.included", "kind": "new_items", "checkable": True, "hard": True, "is_event_requirement": True, "source": "event", "parameters": {"count": len(event["payload"]["new_items"])}})
    elif scenario == "capacity_change" and event:
        reqs.append({"requirement_id": "capacity_change.respected", "kind": "capacity_change", "checkable": True, "hard": True, "is_event_requirement": True, "source": "event", "parameters": {"bin_id": event["payload"]["bin_id"], "new_capacity": event["payload"]["new_capacity"]}})
    elif scenario == "objective_switch" and event:
        reqs.append({"requirement_id": "objective.strict_improvement", "kind": "objective", "checkable": True, "hard": False, "is_event_requirement": True, "source": "event", "parameters": {"objective_type": event["payload"]["objective_type"]}})
    return reqs


def _dict_view(view: BinPackingView) -> dict[str, Any]:
    return view.to_dict()


def _solve_static(base_id: str) -> tuple[BinPackingView, dict[str, Any]]:
    base = _base_view(base_id)
    ref = solve_view(base)
    return base, ref


def _bin_unavailable_event(base: BinPackingView, v0: dict[str, Any]) -> tuple[dict[str, Any], BinPackingView, dict[str, Any]]:
    used = v0.get("used_bins", [])
    # 选使用率最低的已用箱子移除（影响最大）
    chosen = used[-1] if used else base.bins[0].bin_id
    payload = {"bin_id": chosen, "v0_num_bins": v0.get("num_bins")}
    event = _event("bin_unavailable", base, payload)
    view = _view_dict(base.base_id, "bin_unavailable", event["to_view_id"], 1, base.objective_type,
                      [b.to_dict() for b in base.bins], [i.to_dict() for i in base.items], unavailability=[{"bin_id": chosen}],
                      event_id=event["event_id"], requirements=_requirements("bin_unavailable", event))
    ref = solve_view(view)
    return event, view, ref


def _new_items_event(base: BinPackingView, v0: dict[str, Any]) -> tuple[dict[str, Any], BinPackingView, dict[str, Any]]:
    rng = random.Random(_seed(base.base_id.lower(), "new_items"))
    spec = BASE_SPECS[base.base_id.lower()]
    existing_ids = {i.item_id for i in base.items}
    new_items = []
    idx = 0
    while len(new_items) < 3:
        candidate_id = _item_id(len(base.items) + idx)
        idx += 1
        if candidate_id in existing_ids:
            continue
        new_items.append({
            "item_id": candidate_id,
            "weight": rng.randint(*spec["w_range"]),
            "volume": rng.randint(*spec["v_range"]),
            "category": rng.choice(CATEGORIES),
            "priority": rng.choice([1, 2, 3]),
        })
    payload = {"new_items": new_items, "v0_num_bins": v0.get("num_bins")}
    event = _event("new_items", base, payload)
    items = [i.to_dict() for i in base.items] + new_items
    view = _view_dict(base.base_id, "new_items", event["to_view_id"], 1, base.objective_type,
                      [b.to_dict() for b in base.bins], items, event_id=event["event_id"],
                      requirements=_requirements("new_items", event))
    ref = solve_view(view)
    return event, view, ref


def _capacity_change_event(base: BinPackingView, v0: dict[str, Any]) -> tuple[dict[str, Any], BinPackingView, dict[str, Any]]:
    used = v0.get("used_bins", [])
    rng = random.Random(_seed(base.base_id.lower(), "capacity"))
    for candidate in used or [b.bin_id for b in base.bins]:
        b_obj = next((b for b in base.bins if b.bin_id == candidate), None)
        if b_obj is None:
            continue
        new_cap = max(1, int(b_obj.weight_cap * rng.uniform(0.7, 0.95)))
        payload = {"bin_id": candidate, "new_capacity": new_cap, "v0_num_bins": v0.get("num_bins")}
        event = _event("capacity_change", base, payload)
        view = _view_dict(base.base_id, "capacity_change", event["to_view_id"], 1, base.objective_type,
                          [b.to_dict() for b in base.bins], [i.to_dict() for i in base.items],
                          capacity_changes={candidate: new_cap}, event_id=event["event_id"],
                          requirements=_requirements("capacity_change", event))
        ref = solve_view(view)
        if ref["status"] in ("OPTIMAL", "FEASIBLE") and ref.get("schedule") is not None:
            return event, view, ref
    raise RuntimeError(f"no valid capacity event for {base.base_id}")


def _objective_switch_event(base: BinPackingView, v0: dict[str, Any]) -> tuple[dict[str, Any], BinPackingView, dict[str, Any]]:
    payload = {"objective_type": "max_utilization", "v0_num_bins": v0.get("num_bins")}
    event = _event("objective_switch", base, payload)
    view = _view_dict(base.base_id, "objective_switch", event["to_view_id"], 1, "max_utilization",
                      [b.to_dict() for b in base.bins], [i.to_dict() for i in base.items],
                      event_id=event["event_id"], requirements=_requirements("objective_switch", event))
    ref = solve_view(view)
    return event, view, ref


def make_episode(base: BinPackingView, scenario: str, v0: dict[str, Any], *, v1: BinPackingView | None = None,
                 event: dict[str, Any] | None = None, reference: dict[str, Any] | None = None) -> dict[str, Any]:
    episode_id = f"{base.base_id}__{scenario}"
    value: dict[str, Any] = {
        "episode_id": episode_id,
        "base_id": base.base_id,
        "scenario": scenario,
        "v0": base.to_dict(),
        "v0_reference": {"path": f"references/{base.base_id}__static.json"},
        "requirements": (v1.requirements if v1 else _requirements("static")),
    }
    if event is not None and v1 is not None:
        value.update({
            "event": event,
            "public_event": _public_event(event),
            "v1": v1.to_dict(),
            "reference": {"path": f"references/{episode_id}.json"},
            "stale": {"path": f"stale/{episode_id}.json"},
        })
    else:
        value["reference"] = {"path": f"references/{episode_id}.json"}
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def build_dataset(output_root: Path) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "episodes").mkdir(exist_ok=True)
    (output_root / "events").mkdir(exist_ok=True)
    (output_root / "references").mkdir(exist_ok=True)
    (output_root / "stale").mkdir(exist_ok=True)
    manifest: dict[str, Any] = {
        "schema_version": "binpacking.v1",
        "generator_version": GENERATOR_VERSION,
        "seed": GENERATOR_SEED,
        "bases": list(BASE_NAMES),
        "scenarios": list(SCENARIOS),
        "references": {},
        "episodes": [],
    }
    for name in BASE_NAMES:
        base, v0_ref = _solve_static(name)
        if v0_ref["status"] not in ("OPTIMAL", "FEASIBLE") or v0_ref.get("schedule") is None:
            raise RuntimeError(f"v0 reference infeasible: {name}: {v0_ref['status']}")
        _write_json(output_root / "episodes" / f"{name.upper()}__static.json", make_episode(base, "static", v0_ref))
        _write_json(output_root / "references" / f"{name.upper()}__static.json", v0_ref)
        manifest["references"][f"{name.upper()}__static"] = {"status": v0_ref["status"], "objective": v0_ref.get("objective_value")}
        manifest["episodes"].append(f"{name.upper()}__static")
        v0_schedule = v0_ref["schedule"]
        for scenario in SCENARIOS[1:]:
            if scenario == "bin_unavailable":
                event, view, ref = _bin_unavailable_event(base, v0_ref)
            elif scenario == "new_items":
                event, view, ref = _new_items_event(base, v0_ref)
            elif scenario == "capacity_change":
                event, view, ref = _capacity_change_event(base, v0_ref)
            else:
                event, view, ref = _objective_switch_event(base, v0_ref)
            from .verifier import verify_schedule
            stale = {
                "episode_id": f"{name.upper()}__{scenario}",
                "view_id": view.view_id,
                "source_view_id": base.view_id,
                "schedule": v0_schedule,
            }
            stale_verification = verify_schedule(
                view,
                {"execution_class": "OK", "schedule": v0_schedule},
                reference=ref,
            )
            stale["verification"] = stale_verification.to_dict()
            _write_json(output_root / "episodes" / f"{name.upper()}__{scenario}.json", make_episode(base, scenario, v0_ref, v1=view, event=event, reference=ref))
            _write_json(output_root / "events" / f"{name.upper()}__{scenario}.json", event)
            _write_json(output_root / "references" / f"{name.upper()}__{scenario}.json", ref)
            _write_json(output_root / "stale" / f"{name.upper()}__{scenario}.json", stale)
            manifest["references"][f"{name.upper()}__{scenario}"] = {"status": ref["status"], "objective": ref.get("objective_value")}
            manifest["episodes"].append(f"{name.upper()}__{scenario}")
    manifest["episode_count"] = len(manifest["episodes"])
    manifest["reference_count"] = len(manifest["references"])
    manifest["manifest_sha256"] = _sha256_json({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    _write_json(output_root / "dataset_manifest.json", manifest)
    return manifest


def load_episode(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
