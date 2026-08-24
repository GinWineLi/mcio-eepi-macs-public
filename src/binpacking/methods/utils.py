from __future__ import annotations

import json
import re
from typing import Any

from ...llm.client import parse_json_response


def extract_code(raw: str) -> str:
    """Extract complete candidate source without treating nested marker text as a fence."""
    if not isinstance(raw, str):
        return ""
    match = re.search(
        r"```(?:python|py)\s*\n(.*?)(?m:^```\s*$)",
        raw,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
    if "def solve(" in raw:
        solve_index = raw.find("def solve(")
        prefix = raw[:solve_index]
        import_positions = [
            index
            for index, line in enumerate(prefix.splitlines(keepends=True))
            if line.lstrip().startswith(("import ", "from "))
        ]
        if import_positions:
            start = sum(len(line) for line in prefix.splitlines(keepends=True)[: import_positions[0]])
            return raw[start:].strip()
        return raw[solve_index:].strip()
    return ""

def parse_json(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw.strip())
    except (TypeError, json.JSONDecodeError):
        value = parse_json_response(raw)
    return value if isinstance(value, dict) else {}
