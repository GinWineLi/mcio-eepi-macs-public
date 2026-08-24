from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.config import PathConfig


ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: str) -> object:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def test_release_tree_contains_only_the_review_surface() -> None:
    required = (
        "README.md",
        "LICENSE",
        "LICENSE-DATA.md",
        "THIRD_PARTY_NOTICES.md",
        "Dockerfile",
        "docker-compose.yml",
        "pyproject.toml",
        "uv.lock",
        "exp_config.example.sh",
        "run_experiments.sh",
        "src/prompts/common_core.md",
        "src/prompts/common.py",
        "domains/travel/rules.md",
        "domains/scheduling/rules.md",
        "domains/binpacking/rules.md",
        "data/poi_base.sql",
        "data/mcio_extensions.sql",
        "data/travel_public_60/public_sample_manifest.json",
        "data/cross_domain_30/dataset_manifest.json",
    )
    missing = [path for path in required if not (ROOT / path).is_file()]
    assert not missing, f"missing release files: {missing}"
    assert not (ROOT / "docs").exists()
    assert not (ROOT / "CHANGELOG.md").exists()


def test_public_sample_and_cross_domain_denominators_are_fixed() -> None:
    travel = _read_json("data/travel_public_60/public_sample_manifest.json")
    cross = _read_json("data/cross_domain_30/dataset_manifest.json")
    assert travel["task_count"] == 60
    assert len(travel["task_ids"]) == 60
    assert len(set(travel["task_ids"])) == 60
    assert cross["task_count"] == 30
    assert cross["domains"] == {"scheduling": 15, "binpacking": 15}
    assert cross["domain_details"]["jobshop"]["task_ids"] == [
        f"{base}__{scenario}"
        for base in ("FT06", "LA01", "LA02")
        for scenario in (
            "late_added_job",
            "machine_unavailability",
            "objective_change",
            "release_time",
            "static",
        )
    ]
    assert cross["domain_details"]["binpacking"]["task_ids"] == [
        f"{base}__{scenario}"
        for base in ("BP01", "BP02", "BP03")
        for scenario in (
            "bin_unavailable",
            "capacity_change",
            "new_items",
            "objective_switch",
            "static",
        )
    ]
    sql_hash = hashlib.sha256((ROOT / "data/mcio_extensions.sql").read_bytes()).hexdigest()
    assert cross["sql_sha256"] == sql_hash

def test_every_public_travel_gold_reference_is_present() -> None:
    manifest = _read_json("data/travel_public_60/public_sample_manifest.json")
    reference_dir = ROOT / "data/travel_public_60/gold_reference"
    for task_id in manifest["task_ids"]:
        assert (reference_dir / f"id_{task_id}.json").is_file()


def test_common_prompt_is_single_source_and_hashable() -> None:
    core = (ROOT / "src/prompts/common_core.md").read_bytes()
    digest = hashlib.sha256(core).hexdigest()
    recorded = (ROOT / "src/prompts/common_core.sha256").read_text(encoding="utf-8").strip()
    assert recorded == digest
    common = (ROOT / "src/prompts/common.py").read_text(encoding="utf-8")
    assert "common_core.md" in common
    assert "rules_path" in common


def test_public_travel_prompt_has_no_task_specific_solution_seed() -> None:
    assert not (ROOT / "src/prompts/predict.json").exists()
    assert not list((ROOT / "src/prompts/code").glob("id_*.py"))


def test_default_travel_rules_path_is_shipped() -> None:
    paths = PathConfig()
    assert paths.rule_file == ROOT / "domains/travel/rules.md"
    assert paths.rule_file.is_file()


def test_source_and_launcher_do_not_include_other_baseline_entrypoints() -> None:
    forbidden = ("react_mcio", "coe_mcio", "optimus", "scheduling24", "run_react", "run_coe")
    scanned = [ROOT / "src", ROOT / "scripts", ROOT / "run_experiments.sh"]
    offenders: list[str] = []
    for root in scanned:
        paths = [root] if root.is_file() else root.rglob("*")
        for path in paths:
            if not path.is_file() or path.suffix not in {".py", ".sh"}:
                continue
            lowered = str(path.relative_to(ROOT)).lower()
            if any(token in lowered for token in forbidden):
                offenders.append(lowered)
    assert not offenders, f"forbidden baseline entrypoints remain: {offenders}"


def test_extension_sql_declares_both_domains() -> None:
    sql = (ROOT / "data/mcio_extensions.sql").read_text(encoding="utf-8").lower()
    assert "mcio_scheduling_tasks" in sql
    assert "mcio_binpacking_tasks" in sql
    assert "create table" in sql
