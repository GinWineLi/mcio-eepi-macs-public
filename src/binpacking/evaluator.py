from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from src.mcio_runtime.artifacts import write_json

BASES = ("BP01", "BP02", "BP03")
SCENARIOS = ("static", "bin_unavailable", "new_items", "capacity_change", "objective_switch")
METHODS = ("eepi_macs",)


def _numeric(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [float(row[field]) for row in rows if row.get(field) is not None]
    return mean(values) if values else None


def _scope(run_root: Path) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, Any]]:
    manifest_path = run_root / "run_manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"run_manifest is required for evaluation: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    requested_methods = manifest.get("methods", METHODS)
    requested_bases = manifest.get("bases", BASES)
    if not isinstance(requested_methods, (list, tuple)) or not isinstance(requested_bases, (list, tuple)):
        raise ValueError("run_manifest methods/bases must be arrays")
    if not all(isinstance(item, str) for item in tuple(requested_methods) + tuple(requested_bases)):
        raise ValueError("run_manifest methods/bases must contain strings")
    unknown_methods = sorted(set(requested_methods) - set(METHODS))
    unknown_bases = sorted({item.upper() for item in requested_bases} - set(BASES))
    if unknown_methods or unknown_bases:
        raise ValueError(f"run_manifest contains unknown scope items: methods={unknown_methods}, bases={unknown_bases}")
    methods = tuple(requested_methods)
    bases = tuple(item.upper() for item in requested_bases)
    if not methods or not bases:
        raise ValueError("run_manifest must request at least one known method and base")
    if "scope" not in manifest:
        raise ValueError("run_manifest.scope is required")
    scope = manifest["scope"]
    if not isinstance(scope, dict):
        raise ValueError("run_manifest.scope must be an object")
    if (
        "requested_rows" not in scope
        or not isinstance(scope.get("requested_rows"), int)
        or isinstance(scope.get("requested_rows"), bool)
        or not isinstance(scope.get("main_table_allowed"), bool)
    ):
        raise ValueError("run_manifest.scope must declare integer requested_rows and boolean main_table_allowed")
    full_scope = set(methods) == set(METHODS) and set(bases) == set(BASES)
    if scope:
        kind = scope.get("kind")
        if kind not in {"fixed_subset", "requested_subset", "full_cartesian"}:
            raise ValueError("run_manifest.scope.kind is invalid")
        if (full_scope and kind != "full_cartesian") or (not full_scope and kind == "full_cartesian"):
            raise ValueError("run_manifest.scope.kind does not match requested methods/bases")
        expected_denominator = "full_cartesian" if full_scope else "subset_only"
        if scope.get("denominator") != expected_denominator:
            raise ValueError("run_manifest.scope.denominator does not match requested methods/bases")
        if not full_scope and scope.get("main_table_allowed") is not False:
            raise ValueError("subset run_manifest must set main_table_allowed=false")
        expected_rows = len(methods) * len(bases) * len(SCENARIOS)
        if scope["requested_rows"] != expected_rows:
            raise ValueError("run_manifest.scope.requested_rows does not match requested methods/bases")
    return methods, bases, {
        "source": "run_manifest",
        "requested_methods": list(methods),
        "requested_bases": list(bases),
        "declared_scope": scope,
    }




def _trajectory(episode_dir: Path, scenario: str) -> dict[str, Any]:
    if scenario == "static":
        return {
            "Adaptation@1": None,
            "Adaptation@5": None,
            "Adaptation@10": None,
            "FNOR@1": None,
            "FNOR@5": None,
            "FNOR@10": None,
            "Iterations-to-Adaptation": None,
            "AnytimeGap": None,
        }
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((episode_dir / "executions").glob("step_*.json"))
    ]
    trajectory: list[tuple[int, bool, bool, Any]] = []
    for position, record in enumerate(records, start=1):
        completion_index = int(record.get("local_completion_index") or position)
        verification = record.get("verification", {})
        adapted = bool(verification.get("adapted", False))
        gap = verification.get("reference_gap")
        fnor = adapted and gap is not None and float(gap) <= 0.05
        trajectory.append((completion_index, adapted, fnor, gap))
    first = next((index for index, adapted, _fnor, _gap in trajectory if adapted), None)
    result: dict[str, Any] = {
        "Iterations-to-Adaptation": first,
        "AnytimeGap": next((gap for _index, adapted, _fnor, gap in trajectory if adapted), None),
    }
    for limit in (1, 5, 10):
        result[f"Adaptation@{limit}"] = float(any(index <= limit and adapted for index, adapted, _fnor, _gap in trajectory))
        result[f"FNOR@{limit}"] = float(any(index <= limit and fnor for index, _adapted, fnor, _gap in trajectory))
    return result


def _budget(episode_dir: Path, status: dict[str, Any]) -> dict[str, Any]:
    value = status.get("budget")
    path = episode_dir / "budget.json"
    if value is None and path.exists():
        value = json.loads(path.read_text(encoding="utf-8"))
    value = value or {}
    prefix_tokens = int(value.get("prefix_prompt_tokens", 0)) + int(value.get("prefix_completion_tokens", 0))
    local_tokens = int(value.get("prompt_tokens", 0)) + int(value.get("completion_tokens", 0))
    return {
        "prefix_completions": int(value.get("prefix_completions", 0)),
        "prefix_provider_attempts": int(value.get("prefix_provider_attempts", 0)),
        "provider_attempts": int(value.get("provider_attempts", 0)),
        "local_completions": int(value.get("local_completions", value.get("successful_completions", 0))),
        "total_provider_attempts": int(value.get("total_provider_attempts", value.get("provider_attempts", 0))),
        "failed_attempts": int(value.get("failed_attempts", 0)),
        "total_failed_attempts": int(value.get("total_failed_attempts", value.get("failed_attempts", 0))),
        "usage_missing": bool(value.get("usage_missing", False) or value.get("total_usage_missing_calls", 0)),
        "usage_missing_calls": int(value.get("total_usage_missing_calls", value.get("usage_missing_calls", 0))),
        "attributed_completions": int(value.get("total_completions", 0)),
        "prefix_tokens": prefix_tokens,
        "local_tokens": local_tokens,
        "attributed_tokens": int(value.get("total_tokens", prefix_tokens + local_tokens)),
        "execute_count": int(value.get("total_execute_count", value.get("execute_count", 0))),
    }



def _final_verification(episode_dir: Path, status: dict[str, Any]) -> dict[str, Any] | None:
    final_execution = status.get("final_execution")
    if not isinstance(final_execution, dict) or not final_execution.get("path"):
        return None
    record_path = episode_dir / str(final_execution["path"])
    if not record_path.exists():
        raise AssertionError(f"final execution artifact missing: {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    verification = record.get("verification", {})
    return verification if isinstance(verification, dict) else {}


def _row(run_dir: Path, method: str, base: str, scenario: str) -> dict[str, Any]:
    episode_dir = run_dir / method / base / "episodes" / scenario
    path = episode_dir / "status.json"
    episode_id = f"{base}__{scenario}"
    if not path.exists():
        return {
            "method": method,
            "base_id": base,
            "scenario": scenario,
            "episode_id": episode_id,
            "status": "missing_artifact",
            "ER": 0.0,
            "HFR": 0.0,
            "ERS": None,
            "Adapted": 0.0 if scenario != "static" else None,
            "ReferenceGap": None,
            "FNOR@5%": 0.0 if scenario != "static" else None,
            "Macro-TCSR": 0.0,
            **_trajectory(episode_dir, scenario),
            **_budget(episode_dir, {}),
        }
    status = json.loads(path.read_text(encoding="utf-8"))
    verification = status.get("method_summary", {}).get("last_verification", status.get("verification", {}))
    final_verification = _final_verification(episode_dir, status)
    if final_verification is not None:
        verification = final_verification
    else:
        verification_path = episode_dir / "verification.json"
        if verification_path.exists():
            verification = json.loads(verification_path.read_text(encoding="utf-8"))
    tcsr_checks = verification.get("tcsr_checks") or {
        **verification.get("hard_checks", {}),
        **verification.get("event_checks", {}),
    }
    macro_tcsr = mean([float(bool(value)) for value in tcsr_checks.values()]) if tcsr_checks else 0.0
    trajectory = _trajectory(episode_dir, scenario)
    budget = _budget(episode_dir, status)
    return {
        "method": method,
        "base_id": base,
        "scenario": scenario,
        "episode_id": status.get("episode_id", episode_id),
        "status": status.get("status", "unknown"),
        "ER": float(bool(verification.get("execution_ok", False))),
        "HFR": float(verification.get("hfr", 0.0)),
        "ERS": verification.get("ers"),
        "Adapted": None if scenario == "static" else float(bool(verification.get("adapted", False))),
        "ReferenceGap": verification.get("reference_gap"),
        "FNOR@5%": None if scenario == "static" else verification.get("fnor"),
        "Macro-TCSR": macro_tcsr,
        "makespan": verification.get("makespan"),
        "weighted_tardiness": verification.get("weighted_tardiness"),
        "execution_class": verification.get("execution_class"),
        "num_bins": verification.get("num_bins"),
        "utilization": verification.get("utilization"),
        "objective_value": verification.get("objective_value"),
        **trajectory,
        **budget,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def _cost_summary(rows: list[dict[str, Any]], methods: tuple[str, ...], bases: tuple[str, ...]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["base_id"])].append(row)
    result = []
    for method in methods:
        for base in bases:
            subset = grouped[(method, base)]
            prefix = max((int(row.get("prefix_completions", 0)) for row in subset), default=0)
            prefix_tokens = max((int(row.get("prefix_tokens", 0)) for row in subset), default=0)
            prefix_attempts = max((int(row.get("prefix_provider_attempts", 0)) for row in subset), default=0)
            result.append(
                {
                    "method": method,
                    "base_id": base,
                    "run_physical_completions": prefix + sum(int(row.get("local_completions", 0)) for row in subset),
                    "run_physical_provider_attempts": prefix_attempts + sum(int(row.get("provider_attempts", 0)) for row in subset),
                    "run_physical_tokens": prefix_tokens + sum(int(row.get("local_tokens", 0)) for row in subset),
                }
            )
    return result


def evaluate_run(run_root: Path, *, replicate: str = "replicate-1") -> dict[str, Any]:
    run_dir = run_root / replicate
    methods, bases, coverage = _scope(run_root)
    rows = [_row(run_dir, method, base, scenario) for method in methods for base in bases for scenario in SCENARIOS]
    # ReferenceGap：candidate num_bins vs gold num_bins（同量纲；gold 从 frozen references 读取，object-type 无关）
    _frozen = Path(__file__).resolve().parents[2] / "data" / "binpacking" / "frozen"
    _gold_bins = {}
    if (_frozen / "references").exists():
        for _gp in (_frozen / "references").glob("*.json"):
            _g = json.loads(_gp.read_text(encoding="utf-8"))
            _gold_bins[_gp.stem] = _g.get("num_bins")
    for row_item in rows:
        _cand = row_item.get("num_bins")
        _gold = _gold_bins.get(row_item["episode_id"])
        # 仅对有效解（HFR=1）算 gap；约束不满足的解 gap 无意义（记 None）
        if _cand is not None and _gold and float(row_item.get("HFR", 0.0)) == 1.0:
            row_item["ReferenceGap"] = float(_cand - _gold) / float(_gold)
    expected = len(methods) * len(bases) * len(SCENARIOS)
    if len(rows) != expected:
        raise AssertionError(f"fixed denominator broken: {len(rows)} != {expected}")
    missing_rows = [row for row in rows if row.get("status") == "missing_artifact"]
    if missing_rows:
        raise AssertionError(f"evaluation artifacts missing: {missing_rows[:3]}")
    keys = {(row["method"], row["base_id"], row["scenario"]) for row in rows}
    if len(keys) != expected:
        raise AssertionError("duplicate evaluation rows")
    full_scope = set(methods) == set(METHODS) and set(bases) == set(BASES)
    declared_scope = coverage.get("declared_scope", {})
    main_table_allowed = full_scope and declared_scope.get("main_table_allowed", True) is not False
    coverage = {
        **coverage,
        "expected_rows": expected,
        "complete_replicate": full_scope,
        "main_table_allowed": main_table_allowed,
    }
    evaluation_dir = run_root / "evaluation"
    write_json(evaluation_dir / "sample_results.json", {"coverage": coverage, "rows": rows})

    scenario_rows: list[dict[str, Any]] = []
    for method in methods:
        for scenario in SCENARIOS:
            subset = [row for row in rows if row["method"] == method and row["scenario"] == scenario]
            scenario_rows.append(
                {
                    "method": method,
                    "scenario": scenario,
                    "n": len(subset),
                    "ER": _numeric(subset, "ER"),
                    "HFR": _numeric(subset, "HFR"),
                    "ERS": _numeric(subset, "ERS"),
                    "Adapted": _numeric(subset, "Adapted"),
                    "ReferenceGap": _numeric(subset, "ReferenceGap"),
                    "FNOR@5%": _numeric(subset, "FNOR@5%"),
                    "Adaptation@1": _numeric(subset, "Adaptation@1"),
                    "Adaptation@5": _numeric(subset, "Adaptation@5"),
                    "Adaptation@10": _numeric(subset, "Adaptation@10"),
                    "FNOR@1": _numeric(subset, "FNOR@1"),
                    "FNOR@5": _numeric(subset, "FNOR@5"),
                    "FNOR@10": _numeric(subset, "FNOR@10"),
                    "Iterations-to-Adaptation": _numeric(subset, "Iterations-to-Adaptation"),
                    "Macro-TCSR": _numeric(subset, "Macro-TCSR"),
                }
            )
    write_json(evaluation_dir / "scenario_summary.json", {"coverage": coverage, "rows": scenario_rows})

    cluster_rows: list[dict[str, Any]] = []
    for method in methods:
        for base in bases:
            subset = [row for row in rows if row["method"] == method and row["base_id"] == base]
            cluster_rows.append(
                {
                    "method": method,
                    "base_id": base,
                    "ER": _numeric(subset, "ER"),
                    "HFR": _numeric(subset, "HFR"),
                    "ERS_dynamic": _numeric([r for r in subset if r["scenario"] != "static"], "ERS"),
                    "Adapted_dynamic": _numeric([r for r in subset if r["scenario"] != "static"], "Adapted"),
                    "ReferenceGap": _numeric(subset, "ReferenceGap"),
                    "FNOR@5%_dynamic": _numeric([r for r in subset if r["scenario"] != "static"], "FNOR@5%"),
                }
            )
    write_json(evaluation_dir / "cluster_summary.json", {"independent_clusters": len(bases), "rows": cluster_rows})

    table_rows: list[dict[str, Any]] = []
    dynamic = [row for row in rows if row["scenario"] != "static"]
    for method in methods:
        subset = [row for row in rows if row["method"] == method]
        dyn = [row for row in dynamic if row["method"] == method]
        table_rows.append(
            {
                "method": method,
                "n_episodes": len(subset),
                "ER": _numeric(subset, "ER"),
                "HFR": _numeric(subset, "HFR"),
                "Macro-TCSR": _numeric(subset, "Macro-TCSR"),
                "ReferenceGap": _numeric(subset, "ReferenceGap"),
                "FNOR@5%": _numeric(dyn, "FNOR@5%"),
                "ERS": _numeric(dyn, "ERS"),
                "Adapted": _numeric(dyn, "Adapted"),
                "Adaptation@1": _numeric(dyn, "Adaptation@1"),
                "Adaptation@5": _numeric(dyn, "Adaptation@5"),
                "Adaptation@10": _numeric(dyn, "Adaptation@10"),
                "FNOR@1": _numeric(dyn, "FNOR@1"),
                "FNOR@5": _numeric(dyn, "FNOR@5"),
                "FNOR@10": _numeric(dyn, "FNOR@10"),
            }
        )
    fields = [
        "method", "n_episodes", "ER", "HFR", "Macro-TCSR", "ReferenceGap", "FNOR@5%", "ERS", "Adapted",
        "Adaptation@1", "Adaptation@5", "Adaptation@10", "FNOR@1", "FNOR@5", "FNOR@10",
    ]
    if coverage["main_table_allowed"]:
        _write_csv(evaluation_dir / "table_cross_domain.csv", table_rows, fields)
        _write_csv(evaluation_dir / "table_adaptation.csv", table_rows, fields)
    else:
        write_json(
            evaluation_dir / "subset_scope_notice.json",
            {
                "main_table_allowed": False,
                "reason": "Only the complete 6-base Cartesian scope may produce paper tables.",
                "requested_bases": coverage.get("requested_bases", []),
                "requested_methods": coverage.get("requested_methods", []),
                "declared_scope": coverage.get("declared_scope", {}),
            },
        )
    costs = _cost_summary(rows, methods, bases)
    write_json(evaluation_dir / "cost_summary.json", {"coverage": coverage, "rows": costs})
    return {"expected_rows": expected, "rows": rows, "table": table_rows, "coverage": coverage, "costs": costs}
