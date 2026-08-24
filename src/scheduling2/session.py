from __future__ import annotations

"""In-process environment session and simple parent/child snapshot records."""

import copy
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.scheduling2.executor import execute_candidate
from src.scheduling2.schema import EnvironmentDelta, EnvironmentView
from src.scheduling2.verifier import verify_schedule


@dataclass
class ExecutionRecord:
    execution_index: int
    code: str
    raw: dict[str, Any]
    verification: dict[str, Any]
    session_id: str = ""
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_index": self.execution_index,
            "code": self.code,
            "raw": self.raw,
            "session_id": self.session_id,
            "verification": self.verification,
            "created_at": self.created_at,
        }


@dataclass
class SchedulingSession:
    session_id: str
    episode_id: str
    view: EnvironmentView
    delta: EnvironmentDelta | None = None
    reference: dict[str, Any] | None = None
    stale: dict[str, Any] | None = None
    completions: int = 0
    executes: int = 0
    executions: list[ExecutionRecord] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)

    def get_view(self) -> dict[str, Any]:
        return copy.deepcopy(self.view.to_dict())

    def get_delta(self) -> dict[str, Any] | None:
        return copy.deepcopy(self.delta.to_dict()) if self.delta else None

    def observe(self) -> dict[str, Any]:
        return {
            "view": self.get_view(),
            "delta": self.get_delta(),
            "view_hash": self.view_hash(),
        }

    def view_hash(self) -> str:
        payload = json.dumps(self.view.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def execute(self, code: str, *, timeout_seconds: float = 300.0, output_dir: Path | None = None) -> ExecutionRecord:
        self.executes += 1
        raw = execute_candidate(
            code,
            self.view,
            timeout_seconds=timeout_seconds,
            output_dir=output_dir,
            env_api=os.getenv("MCIO_ENV_API"),
        )
        verification = verify_schedule(
            self.view, raw, reference=self.reference, stale=self.stale
        )
        self.completions += 1
        record = ExecutionRecord(
            self.completions,
            code,
            raw,
            verification.to_dict(),
            session_id=self.session_id,
        )
        self.executions.append(record)
        self.trace.append(
            {
                "type": "execute",
                "execution_index": self.completions,
                "view_id": self.view.view_id,
                "execution_class": raw.get("execution_class"),
                "hfr": verification.hfr,
                "ers": verification.ers,
                "adapted": verification.adapted,
            }
        )
        return record

    def snapshot(self, checkpoint: dict[str, Any] | None = None) -> dict[str, Any]:
        """JSON snapshot used for simple four-way cloning; no shared mutable object is retained."""
        return copy.deepcopy(
            {
                "session_id": self.session_id,
                "episode_id": self.episode_id,
                "view": self.view.to_dict(),
                "delta": self.get_delta(),
                "completions": self.completions,
                "executes": self.executes,
                "executions": [execution.to_dict() for execution in self.executions],
                "checkpoint": checkpoint or {},
            }
        )

    def fork(
        self,
        *,
        session_id: str,
        episode_id: str,
        view: EnvironmentView,
        delta: EnvironmentDelta | None,
        reference: dict[str, Any] | None = None,
        stale: dict[str, Any] | None = None,
    ) -> "SchedulingSession":
        return SchedulingSession(
            session_id=session_id,
            episode_id=episode_id,
            view=copy.deepcopy(view),
            delta=copy.deepcopy(delta),
            reference=copy.deepcopy(self.reference if reference is None else reference),
            stale=copy.deepcopy(self.stale if stale is None else stale),
        )
