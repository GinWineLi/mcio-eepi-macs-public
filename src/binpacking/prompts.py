"""Bin Packing adapter for the shared MCIO Prompt core."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from src.prompts.common import build_system_prompt, build_user_prompt


DEFAULT_RULES_PATH = Path(__file__).resolve().parents[2] / "domains" / "binpacking" / "rules.md"


def _rules_path() -> Path:
    return Path(os.getenv("MCIO_RULES_PATH", str(DEFAULT_RULES_PATH)))


def load_rules() -> str:
    return _rules_path().read_text(encoding="utf-8")


def base_system(method: str) -> str:
    return build_system_prompt(method, rules_path=_rules_path())


def view_prompt(
    view: Any,
    delta: dict[str, Any] | None = None,
    feedback: str = "",
    question: str = "",
) -> str:
    return build_user_prompt(question=question, view=view, delta=delta, feedback=feedback)
