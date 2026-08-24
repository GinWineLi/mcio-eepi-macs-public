from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMMON_CORE_PATH = Path(__file__).with_name("common_core.md")
DEFAULT_RULES_PATH = PROJECT_ROOT / "domains" / "travel" / "rules.md"


def load_common_core() -> str:
    return COMMON_CORE_PATH.read_text(encoding="utf-8")


def prompt_sha256() -> str:
    return hashlib.sha256(COMMON_CORE_PATH.read_bytes()).hexdigest()


def resolve_rules_path(rules_path: str | Path | None = None) -> Path:
    value = rules_path or os.getenv("MCIO_RULES_PATH")
    return Path(value) if value else DEFAULT_RULES_PATH


def load_rules(rules_path: str | Path | None = None) -> str:
    path = resolve_rules_path(rules_path)
    return path.read_text(encoding="utf-8")


def build_system_prompt(method: str, *, rules_path: str | Path | None = None) -> str:
    rules = load_rules(rules_path)
    return (
        load_common_core()
        + f"\n\nThe current method role is: {method}. Return only the role's requested format.\n"
        + "\n## Runtime domain rules\n"
        + rules
    )


def build_user_prompt(
    *,
    question: str = "",
    view: Any = None,
    delta: Any = None,
    feedback: str = "",
) -> str:
    parts: list[str] = []
    if question:
        parts.append(
            "TASK (natural-language description; extract every constraint, objective, and event):\n"
            + question
        )
    if view is not None:
        payload = view.to_dict() if hasattr(view, "to_dict") else view
        parts.append(
            "PUBLIC INSTANCE DATA (runtime data only; do not infer hidden gold):\n"
            + json.dumps(payload, ensure_ascii=False, sort_keys=True)
        )
    if delta:
        payload = delta.to_dict() if hasattr(delta, "to_dict") else delta
        parts.append("ENVIRONMENT EVENT:\n" + json.dumps(payload, ensure_ascii=False, sort_keys=True))
    if feedback:
        parts.append("PREVIOUS EXECUTION FEEDBACK:\n" + str(feedback)[:6000])
    return "\n\n".join(parts)
