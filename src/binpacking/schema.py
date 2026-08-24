"""Bin Packing 领域 schema（对齐 scheduling EnvironmentView/Delta 模式）。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Item:
    item_id: str
    weight: int
    volume: int
    category: str  # food | electronics | glass | general
    priority: int  # 1=must-pack (hard), 2/3=preferred

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "weight": self.weight,
            "volume": self.volume,
            "category": self.category,
            "priority": self.priority,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Item":
        return cls(
            item_id=str(value["item_id"]),
            weight=int(value["weight"]),
            volume=int(value["volume"]),
            category=str(value["category"]),
            priority=int(value["priority"]),
        )


@dataclass
class Bin:
    bin_id: str
    weight_cap: int
    volume_cap: int
    zone: str  # A | B | C

    def to_dict(self) -> dict[str, Any]:
        return {"bin_id": self.bin_id, "weight_cap": self.weight_cap, "volume_cap": self.volume_cap, "zone": self.zone}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Bin":
        return cls(
            bin_id=str(value["bin_id"]),
            weight_cap=int(value["weight_cap"]),
            volume_cap=int(value["volume_cap"]),
            zone=str(value["zone"]),
        )


@dataclass
class BinPackingView:
    base_id: str
    scenario: str
    view_id: str
    environment_version: int
    objective_type: str  # min_bins | max_utilization
    bins: list[Bin] = field(default_factory=list)
    items: list[Item] = field(default_factory=list)
    bin_unavailability: list[dict[str, Any]] = field(default_factory=list)
    capacity_changes: dict[str, int] = field(default_factory=dict)
    event_id: str | None = None
    requirements: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "base_id": self.base_id,
            "scenario": self.scenario,
            "view_id": self.view_id,
            "environment_version": self.environment_version,
            "objective_type": self.objective_type,
            "bins": [b.to_dict() for b in self.bins],
            "items": [i.to_dict() for i in self.items],
            "bin_unavailability": self.bin_unavailability,
            "capacity_changes": self.capacity_changes,
        }
        if self.event_id is not None:
            value["event_id"] = self.event_id
        if self.requirements:
            value["requirements"] = self.requirements
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "BinPackingView":
        return cls(
            base_id=str(value["base_id"]),
            scenario=str(value["scenario"]),
            view_id=str(value["view_id"]),
            environment_version=int(value["environment_version"]),
            objective_type=str(value["objective_type"]),
            bins=[Bin.from_dict(b) for b in value.get("bins", [])],
            items=[Item.from_dict(i) for i in value.get("items", [])],
            bin_unavailability=list(value.get("bin_unavailability", [])),
            capacity_changes={str(k): int(v) for k, v in value.get("capacity_changes", {}).items()},
            event_id=value.get("event_id"),
            requirements=list(value.get("requirements", [])),
        )


@dataclass
class BinPackingDelta:
    event_id: str
    event_type: str
    from_view_id: str
    to_view_id: str
    payload: dict[str, Any]
    payload_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "from_view_id": self.from_view_id,
            "to_view_id": self.to_view_id,
            "payload": self.payload,
            "payload_sha256": self.payload_sha256,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "BinPackingDelta":
        return cls(
            event_id=str(value["event_id"]),
            event_type=str(value["event_type"]),
            from_view_id=str(value["from_view_id"]),
            to_view_id=str(value["to_view_id"]),
            payload=dict(value.get("payload", {})),
            payload_sha256=str(value.get("payload_sha256", "")),
        )


@dataclass
class PackingSchedule:
    view_id: str
    environment_version: int
    objective_type: str
    assignments: list[dict[str, Any]]  # [{item_id, bin_id}]

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "environment_version": self.environment_version,
            "objective_type": self.objective_type,
            "assignments": self.assignments,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PackingSchedule":
        return cls(
            view_id=str(value["view_id"]),
            environment_version=int(value["environment_version"]),
            objective_type=str(value["objective_type"]),
            assignments=list(value.get("assignments", [])),
        )


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
