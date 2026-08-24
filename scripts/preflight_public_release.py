#!/usr/bin/env python3
"""Fail-closed static audit for the public-review release tree.

This command does not call an LLM, execute candidate code, or contact an API.
It checks the fixed public denominators, prompt boundary, SQL manifest hash,
and obvious release leakage before a clone/publish audit.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_BASELINE_TOKENS = (
    "react_mcio",
    "coe_mcio",
    "optimus",
    "run_react",
    "run_coe",
    "one_shot",
    "scheduling24",
)
SECRET_RE = re.compile(r"(?:sk-[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9_]{20,})")
PRIVATE_IP_RE = re.compile(r"\b(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b")


def fail(message: str) -> None:
    raise AssertionError(message)


def read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - exercised by a corrupt release
        fail(f"invalid JSON: {path}: {exc}")


def source_files() -> list[Path]:
    files: list[Path] = []
    for base in (ROOT / "src", ROOT / "scripts"):
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".sh"}:
                files.append(path)
    launcher = ROOT / "run_experiments.sh"
    if launcher.exists():
        files.append(launcher)
    return files


def audit() -> None:
    required = (
        ROOT / "README.md",
        ROOT / "LICENSE",
        ROOT / "LICENSE-DATA.md",
        ROOT / "THIRD_PARTY_NOTICES.md",
        ROOT / "docker-compose.yml",
        ROOT / "data/poi_base.sql",
        ROOT / "data/mcio_extensions.sql",
        ROOT / "data/travel_public_60/tasks.json",
        ROOT / "data/travel_public_60/public_sample_manifest.json",
        ROOT / "domains/travel/rules.md",
        ROOT / "domains/scheduling/rules.md",
        ROOT / "domains/binpacking/rules.md",
    )
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    fail(f"missing required release files: {missing}") if missing else None

    travel_manifest = read_json(ROOT / "data/travel_public_60/public_sample_manifest.json")
    if not isinstance(travel_manifest, dict):
        fail("travel manifest is not an object")
    task_ids = [str(value) for value in travel_manifest.get("task_ids", [])]
    if travel_manifest.get("task_count") != 60 or len(task_ids) != 60 or len(set(task_ids)) != 60:
        fail("travel manifest must contain exactly 60 unique task IDs")
    tasks = read_json(ROOT / "data/travel_public_60/tasks.json")
    if not isinstance(tasks, list) or {str(row.get("question_id")) for row in tasks} != set(task_ids):
        fail("travel task table does not match the fixed 60-task manifest")
    for directory_name in ("gold_reference", "evaluation_specs"):
        directory = ROOT / "data/travel_public_60" / directory_name
        actual = {path.stem.removeprefix("id_") for path in directory.glob("id_*.json")}
        if actual != set(task_ids):
            fail(f"{directory_name} does not match the fixed 60-task manifest")

    cross_manifest = read_json(ROOT / "data/cross_domain_30/dataset_manifest.json")
    if not isinstance(cross_manifest, dict) or cross_manifest.get("task_count") != 30:
        fail("cross-domain manifest must contain 30 tasks")
    sql_path = ROOT / "data/mcio_extensions.sql"
    sql_hash = hashlib.sha256(sql_path.read_bytes()).hexdigest()
    if cross_manifest.get("sql_sha256") != sql_hash:
        fail("cross-domain SQL hash does not match dataset manifest")
    if cross_manifest.get("domains") != {"scheduling": 15, "binpacking": 15}:
        fail("cross-domain denominator mismatch")

    core_path = ROOT / "src/prompts/common_core.md"
    recorded_hash = (ROOT / "src/prompts/common_core.sha256").read_text(encoding="utf-8").strip()
    if hashlib.sha256(core_path.read_bytes()).hexdigest() != recorded_hash:
        fail("common prompt core hash mismatch")
    if (ROOT / "src/prompts/predict.json").exists():
        fail("task-specific travel prompt seed must not ship")
    if list((ROOT / "src/prompts/code").glob("id_*.py")):
        fail("task-specific travel solution templates must not ship")

    forbidden_gold_dirs = (
        ROOT / "benchmark/evaluate/gold_poi",
        ROOT / "benchmark/evaluate/gold_poi_enhanced",
        ROOT / "benchmark/evaluate/gold_poi_original",
        ROOT / "benchmark/evaluate/annotations",
    )
    leaked_dirs = [str(path.relative_to(ROOT)) for path in forbidden_gold_dirs if path.exists()]
    if leaked_dirs:
        fail(f"non-public travel gold directories remain: {leaked_dirs}")

    for path in source_files():
        if path.resolve() == Path(__file__).resolve():
            continue
        relative = str(path.relative_to(ROOT)).lower()
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(token in relative for token in FORBIDDEN_BASELINE_TOKENS):
            fail(f"forbidden baseline path: {relative}")
        if any(token in text.lower() for token in FORBIDDEN_BASELINE_TOKENS):
            fail(f"forbidden baseline token in source: {relative}")
        if SECRET_RE.search(text):
            fail(f"possible credential in source: {relative}")
        if PRIVATE_IP_RE.search(text):
            fail(f"private IP in source: {relative}")

    print("public release static preflight: PASS")
    print(f"travel tasks: {len(task_ids)}")
    print("expanded MCIO tasks: 30 (Job-Shop 15 + Bin Packing 15)")
    print(f"common_core sha256: {recorded_hash}")
    print(f"mcio_extensions.sql sha256: {sql_hash}")


if __name__ == "__main__":
    try:
        audit()
    except AssertionError as exc:
        print(f"public release static preflight: FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
