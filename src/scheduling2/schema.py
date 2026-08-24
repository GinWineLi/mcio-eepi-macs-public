from __future__ import annotations

"""Small JSON-friendly domain records for Scheduling-24."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Operation:
    operation_id: str
    machine_id: str
    duration: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "machine_id": self.machine_id,
            "duration": int(self.duration),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Operation":
        return cls(str(value["operation_id"]), str(value["machine_id"]), int(value["duration"]))


@dataclass
class Job:
    job_id: str
    operations: list[Operation]

    def to_dict(self) -> dict[str, Any]:
        return {"job_id": self.job_id, "operations": [op.to_dict() for op in self.operations]}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Job":
        return cls(str(value["job_id"]), [Operation.from_dict(op) for op in value["operations"]])


@dataclass
class EnvironmentView:
    base_id: str
    scenario: str
    view_id: str
    environment_version: int
    objective_type: str
    jobs: list[Job]
    machines: list[str]
    machine_unavailability: list[dict[str, Any]] = field(default_factory=list)
    job_deadlines: dict[str, int] = field(default_factory=dict)
    weights: dict[str, int] = field(default_factory=dict)
    job_release_times: dict[str, int] = field(default_factory=dict)
    event_id: str | None = None
    requirements: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "base_id": self.base_id,
            "scenario": self.scenario,
            "view_id": self.view_id,
            "environment_version": self.environment_version,
            "objective_type": self.objective_type,
            "jobs": [job.to_dict() for job in self.jobs],
            "machines": list(self.machines),
            "machine_unavailability": self.machine_unavailability,
            "job_deadlines": self.job_deadlines,
            "weights": self.weights,
        }
        if self.job_release_times:
            value["job_release_times"] = self.job_release_times
        if self.event_id is not None:
            value["event_id"] = self.event_id
        if self.requirements:
            value["requirements"] = self.requirements
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EnvironmentView":
        return cls(
            base_id=str(value["base_id"]),
            scenario=str(value["scenario"]),
            view_id=str(value["view_id"]),
            environment_version=int(value["environment_version"]),
            objective_type=str(value["objective_type"]),
            jobs=[Job.from_dict(job) for job in value["jobs"]],
            machines=[str(machine) for machine in value["machines"]],
            machine_unavailability=list(value.get("machine_unavailability", [])),
            job_deadlines={str(k): int(v) for k, v in value.get("job_deadlines", {}).items()},
            weights={str(k): int(v) for k, v in value.get("weights", {}).items()},
            job_release_times={str(k): int(v) for k, v in value.get("job_release_times", {}).items()},
            event_id=value.get("event_id"),
            requirements=list(value.get("requirements", [])),
        )


@dataclass
class EnvironmentDelta:
    event_id: str
    event_type: str
    from_view_id: str
    to_view_id: str
    payload: dict[str, Any]
    payload_sha256: str = ""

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
    def from_dict(cls, value: dict[str, Any]) -> "EnvironmentDelta":
        return cls(
            event_id=str(value["event_id"]),
            event_type=str(value["event_type"]),
            from_view_id=str(value["from_view_id"]),
            to_view_id=str(value["to_view_id"]),
            payload=dict(value["payload"]),
            payload_sha256=str(value.get("payload_sha256", "")),
        )


@dataclass
class ScheduleOperation:
    job_id: str
    operation_id: str
    machine_id: str
    start: int
    duration: int
    end: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "operation_id": self.operation_id,
            "machine_id": self.machine_id,
            "start": int(self.start),
            "duration": int(self.duration),
            "end": int(self.end),
        }


@dataclass
class Schedule:
    view_id: str
    environment_version: int
    objective_type: str
    operations: list[ScheduleOperation]

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "environment_version": self.environment_version,
            "objective_type": self.objective_type,
            "operations": [op.to_dict() for op in self.operations],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Schedule":
        operations = []
        for op in value.get("operations", []):
            operations.append(
                ScheduleOperation(
                    job_id=str(op["job_id"]),
                    operation_id=str(op["operation_id"]),
                    machine_id=str(op["machine_id"]),
                    start=int(op["start"]),
                    duration=int(op["duration"]),
                    end=int(op["end"]),
                )
            )
        return cls(
            view_id=str(value.get("view_id", "")),
            environment_version=int(value.get("environment_version", -1)),
            objective_type=str(value.get("objective_type", "")),
            operations=operations,
        )


@dataclass
class VerificationResult:
    execution_ok: bool
    schema_ok: bool
    hard_checks: dict[str, bool | None]
    event_checks: dict[str, bool | None]
    hfr: float
    ers: float | None
    adapted: bool | None
    makespan: int | None
    weighted_tardiness: int | None
    reference_gap: float | None
    fnor: float | None
    objective_value: int | None = None
    execution_class: str = "NO_OUTPUT"
    problems: list[str] = field(default_factory=list)
    tcsr_checks: dict[str, bool | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_ok": self.execution_ok,
            "schema_ok": self.schema_ok,
            "hard_checks": self.hard_checks,
            "event_checks": self.event_checks,
            "hfr": self.hfr,
            "ers": self.ers,
            "adapted": self.adapted,
            "makespan": self.makespan,
            "weighted_tardiness": self.weighted_tardiness,
            "reference_gap": self.reference_gap,
            "fnor": self.fnor,
            "objective_value": self.objective_value,
            "execution_class": self.execution_class,
            "problems": self.problems,
            "tcsr_checks": self.tcsr_checks,
        }


def operation_index(view: EnvironmentView) -> dict[str, tuple[str, Operation]]:
    return {
        op.operation_id: (job.job_id, op)
        for job in view.jobs
        for op in job.operations
    }
