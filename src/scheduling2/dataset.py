"""Read-only loader for the public Job-Shop SQL/API seed data."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any


def load_episode(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
