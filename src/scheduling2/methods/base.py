from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.scheduling2.schema import EnvironmentView

REFERENCE_DERIVED_FIELDS = {"reference_gap", "fnor", "adapted", "objective.strict_improvement"}
_HIDDEN_PROBLEM_MARKERS = ("reference", "stale", "strict improvement")


def public_feedback(verification: dict[str, Any] | None) -> dict[str, Any]:
    """Keep method-visible feedback independent of frozen reference/stale scores."""
    verification = verification or {}
    feedback: dict[str, Any] = {}
    for key in ("execution_ok", "schema_ok", "hfr", "makespan", "weighted_tardiness", "objective_value", "execution_class"):
        if key in verification:
            feedback[key] = verification[key]
    if "problems" in verification:
        feedback["problems"] = [
            problem
            for problem in verification.get("problems", [])
            if not any(marker in str(problem).lower() for marker in _HIDDEN_PROBLEM_MARKERS)
        ]
    for key in ("hard_checks", "event_checks", "tcsr_checks"):
        if key in verification:
            feedback[key] = {
                name: value
                for name, value in verification[key].items()
                if name not in REFERENCE_DERIVED_FIELDS
            }
    return feedback


def public_history(history: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in history or []:
        clean = dict(item)
        if clean.get("type") == "execute":
            clean["verification"] = public_feedback(clean.get("verification"))
        result.append(clean)
    return result


@dataclass
class MethodAction:
    kind: str
    code: str = ""
    finish: bool = False
    observation: str = ""


@dataclass
class MethodState:
    view: EnvironmentView
    delta: dict[str, Any] | None
    question: str = ""
    seed_code: str = ""
    seed_feedback: dict[str, Any] | None = None
    current_code: str = ""
    feedback: dict[str, Any] | None = None
    completion_count: int = 0
    execute_count: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    stop_reason: str = ""


class SchedulingMethod:
    name = "method"
    completion_cap = 10

    def __init__(self, client: Any):
        self.client = client
        self.state: MethodState | None = None

    def start(
        self,
        view: EnvironmentView,
        delta: dict[str, Any] | None = None,
        *,
        seed_code: str = "",
        seed_feedback: dict[str, Any] | None = None,
        seed_history: list[dict[str, Any]] | None = None,
        question: str = "",
    ) -> None:
        clean_feedback = public_feedback(seed_feedback) if seed_feedback else None
        self.state = MethodState(
            view=view,
            delta=delta,
            question=question,
            seed_code=seed_code,
            seed_feedback=clean_feedback,
            current_code=seed_code,
            feedback=clean_feedback,
            history=public_history(seed_history),
        )

    def _require_state(self) -> MethodState:
        if self.state is None:
            raise RuntimeError("method.start() must be called first")
        return self.state

    def _complete(self, messages: list[dict[str, str]], *, agent: str, step: str) -> str:
        state = self._require_state()
        if state.completion_count >= self.completion_cap:
            state.done = True
            state.stop_reason = "completion_cap"
            return ""
        raw = self.client.complete(messages, agent=agent, step=step)
        state.completion_count += 1
        state.history.append({"type": "completion", "agent": agent, "step": step, "raw": raw})
        return raw

    def on_execution(self, record: dict[str, Any], *, finish: bool = False) -> None:
        state = self._require_state()
        state.execute_count += 1
        feedback = public_feedback(record.get("verification"))
        state.feedback = feedback
        state.current_code = record.get("code", state.current_code)
        state.history.append(
            {
                "type": "execute",
                "completion_count": state.completion_count,
                "execution_class": record.get("raw", {}).get("execution_class"),
                "verification": feedback,
            }
        )
        if finish:
            state.done = True
            state.stop_reason = "finish"

    def observe(self, observation: str) -> None:
        state = self._require_state()
        state.history.append({"type": "observation", "observation": observation})

    def next_action(self) -> MethodAction:
        raise NotImplementedError

    def summary(self) -> dict[str, Any]:
        state = self._require_state()
        return {
            "method": self.name,
            "completion_count": state.completion_count,
            "execute_count": state.execute_count,
            "stop_reason": state.stop_reason,
            "done": state.done,
            "phase": getattr(state, "phase", None),
            "quota": {
                "completion_cap": self.completion_cap,
                "eepi_cap": getattr(self, "eepi_cap", None),
                "macs_cap": getattr(self, "macs_cap", None),
                "eepi_count": getattr(state, "eepi_count", None),
                "macs_count": getattr(state, "macs_count", None),
                "macs_role": getattr(state, "macs_role", None),
            },
            "history": state.history,
        }
