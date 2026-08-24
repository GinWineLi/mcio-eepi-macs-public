"""Execution-environment helpers for reproducible solver-boundary experiments.

The generation diagnostic deliberately hides the SCIP executable only from the
child environment.  The coordinator and the final evaluator are launched in
the normal environment, so a candidate's solver failure is not confused with a
harness failure during scoring.
"""
from __future__ import annotations

import json
import os
import shutil
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit, urlunsplit

SOLVER_MODE_ENV = "TRAVEL_SOLVER_MODE"
SCIP_HIDDEN_ENV = "TRAVEL_SCIP_HIDDEN"
SCIP_REMOVED_PATHS_ENV = "TRAVEL_SCIP_REMOVED_PATHS"
GENERATE_DIR_ENV = "TRAVEL_GENERATE_DIR"


def _path_entries_without_scip(path_value: str) -> tuple[str, list[str]]:
    kept: list[str] = []
    removed: list[str] = []
    for raw_entry in path_value.split(os.pathsep):
        entry = raw_entry or "."
        candidate = Path(entry) / "scip"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            removed.append(raw_entry)
        else:
            kept.append(raw_entry)
    return os.pathsep.join(kept), removed


def build_execution_env(
    *,
    hide_scip: bool = False,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a child environment with an auditable SCIP visibility mode."""
    env: dict[str, str] = dict(base_env or os.environ)
    removed: list[str] = []
    if hide_scip:
        env["PATH"], removed = _path_entries_without_scip(env.get("PATH", ""))
        for key in list(env):
            if key.startswith("SCIP") or key.startswith("PYSCIPOPT"):
                del env[key]
        env[SOLVER_MODE_ENV] = "no_scip_generation"
        env[SCIP_HIDDEN_ENV] = "1"
    else:
        env[SOLVER_MODE_ENV] = env.get(SOLVER_MODE_ENV, "normal")
        env[SCIP_HIDDEN_ENV] = "0"
    env[SCIP_REMOVED_PATHS_ENV] = os.pathsep.join(removed)
    return env


def solver_provenance(env: Mapping[str, str] | None = None) -> dict[str, object]:
    """Describe solver visibility without recording credentials."""
    current = env or os.environ
    path = current.get("PATH", "")
    return {
        "mode": current.get(SOLVER_MODE_ENV, "normal"),
        "scip_hidden": current.get(SCIP_HIDDEN_ENV, "0") == "1",
        "scip_visible": shutil.which("scip", path=path) is not None,
        "removed_path_entries": [
            item for item in current.get(SCIP_REMOVED_PATHS_ENV, "").split(os.pathsep) if item
        ],
        "scip_env_keys_present": sorted(
            key for key in current if key.startswith("SCIP") or key.startswith("PYSCIPOPT")
        ),
    }


def llm_provenance(env: Mapping[str, str] | None = None) -> dict[str, object]:
    """Record model settings without persisting API credentials."""
    current = env or os.environ
    raw_url = current.get("BASE_URL") or current.get("LLM_BASE_URL", "")
    parsed = urlsplit(raw_url)
    safe_url = urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
    try:
        max_tokens: object = int(current.get("LLM_MAX_TOKENS", "65536"))
    except ValueError:
        max_tokens = current.get("LLM_MAX_TOKENS")
    return {
        "model": current.get("MODEL_NAME") or current.get("LLM_MODEL", ""),
        "base_url": safe_url,
        "temperature": float(current.get("LLM_TEMPERATURE", "0.1")),
        "max_tokens": max_tokens,
    }

def probe_scip(env: Mapping[str, str] | None = None) -> dict[str, object]:
    """Probe executable and Pyomo visibility in a child-like environment."""
    current = dict(env or os.environ)
    visible = shutil.which("scip", path=current.get("PATH", "")) is not None
    code = (
        "import json, shutil\n"
        "result = {'scip_visible': shutil.which('scip') is not None}\n"
        "try:\n"
        "    import pyomo.environ\n"
        "    from pyomo.opt import SolverFactory\n"
        "    result['pyomo_scip_available'] = bool(SolverFactory('scip').available(exception_flag=False))\n"
        "except Exception as exc:\n"
        "    result['pyomo_scip_available'] = False\n"
        "    result['probe_error'] = type(exc).__name__ + ': ' + str(exc)[:200]\n"
        "print(json.dumps(result))\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", code], env=current,
                              capture_output=True, text=True, timeout=30)
        payload = json.loads((proc.stdout or "{}").strip().splitlines()[-1])
        payload["scip_visible"] = visible and bool(payload.get("scip_visible", False))
        payload["returncode"] = proc.returncode
        return payload
    except Exception as exc:
        return {"scip_visible": visible, "pyomo_scip_available": None,
                "probe_error": repr(exc), "returncode": None}
def generate_root_from_env(default: Path) -> Path:
    """Resolve the per-run raw generation root from the child environment."""
    return Path(os.environ.get(GENERATE_DIR_ENV, str(default))).expanduser()
