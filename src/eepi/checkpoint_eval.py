"""EEPI checkpoint 的离线提取、固定分母指标和 preflight 契约。"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set

from .ablation import CHECKPOINT_ROUNDS, dedupe_key

METRIC_KEYS = ("er_new", "hfr", "tcsr", "f1a", "rer", "ine", "gar")


def _json_file(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def fixed_rer_task_ids(gold_dir: Path) -> Set[str]:
    """返回固定 RER 分母：有点名 attraction/restaurant 的 89 题。"""
    ids: Set[str] = set()
    for path in gold_dir.glob("id_*.json"):
        gold = _json_file(path, {}) or {}
        named = gold.get("named_entities", {}) or {}
        required = (named.get("want_attractions", []) or []) + (
            named.get("recommended_restaurants", []) or []
        )
        if required:
            ids.add(path.stem[3:])
    return ids


def validate_gold_contract(
    gold_dir: Path,
    task_ids: Sequence[str],
    *,
    expected_rer_count: int | None = None,
    require_exact_dir: bool = False,
    expected_questions: Mapping[str, str] | None = None,
) -> List[str]:
    """Fail-closed validation of the fixed enhanced-gold input contract."""
    errors: List[str] = []
    ids = [str(qid) for qid in task_ids]
    expected = set(ids)
    if len(ids) != len(expected):
        errors.append("task_ids 含重复 question_id")
    files = {path.stem[3:]: path for path in gold_dir.glob("id_*.json")}
    if require_exact_dir and set(files) != expected:
        missing = sorted(expected - set(files), key=lambda x: int(x) if x.isdigit() else x)
        extra = sorted(set(files) - expected, key=lambda x: int(x) if x.isdigit() else x)
        errors.append(f"gold 文件集合不匹配 missing={missing[:5]} extra={extra[:5]}")
    rer_count = 0
    for qid in ids:
        path = gold_dir / f"id_{qid}.json"
        if not path.exists():
            errors.append(f"gold id_{qid}: 文件缺失")
            continue
        try:
            gold = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            errors.append(f"gold id_{qid}: JSON 非法")
            continue
        if not isinstance(gold, dict):
            errors.append(f"gold id_{qid}: 顶层不是对象")
            continue
        if str(gold.get("query_id")) != qid:
            errors.append(f"gold id_{qid}: query_id 不匹配 {gold.get('query_id')!r}")
        if expected_questions is not None and qid in expected_questions:
            if gold.get("query") != expected_questions[qid]:
                errors.append(f"gold id_{qid}: query 与权威任务文本不一致")
        named = gold.get("named_entities")
        if not isinstance(named, dict):
            errors.append(f"gold id_{qid}: named_entities 非法")
            continue
        for key in ("want_attractions", "recommended_restaurants", "accommodations", "unmatched"):
            if key in named and not isinstance(named[key], list):
                errors.append(f"gold id_{qid}: named_entities.{key} 不是数组")
        if (named.get("want_attractions") or []) or (named.get("recommended_restaurants") or []):
            rer_count += 1
    if expected_rer_count is not None and rer_count != expected_rer_count:
        errors.append(f"RER gold 分母={rer_count}，预期={expected_rer_count}")
    return errors


def _zero_metrics(*, missing_plan: bool = True) -> Dict[str, Any]:
    return {
        "er_new": 0.0,
        "hfr": 0.0,
        "tcsr": 0.0,
        "f1a": 0.0,
        "rer": 0.0,
        "ine": 0.0,
        "gar": 0.0,
        "missing_plan": missing_plan,
        "execution_failed": False
    }


def aggregate_metrics(
    rows: Mapping[str, Mapping[str, Any]],
    *,
    task_ids: Iterable[str],
    rer_ids: Set[str],
) -> Dict[str, Any]:
    """按 120 固定分母聚合；RER 独立固定使用 89 题分母。"""
    ids = [str(qid) for qid in task_ids]
    n = len(ids)
    sums = {key: 0.0 for key in METRIC_KEYS if key != "rer"}
    rer_sum = 0.0
    rer_n = 0
    missing_n = 0
    for qid in ids:
        row = rows.get(qid) or _zero_metrics()
        if row.get("missing_plan"):
            missing_n += 1
        for key in sums:
            sums[key] += float(row.get(key, 0.0) or 0.0)
        if qid in rer_ids:
            rer_sum += float(row.get("rer", 0.0) or 0.0)
            rer_n += 1
    result: Dict[str, Any] = {"n": n, "rer_n": rer_n, "missing_n": missing_n}
    for key, value in sums.items():
        result[key] = round(value / n, 4) if n else 0.0
    result["rer"] = round(rer_sum / rer_n, 4) if rer_n else 0.0
    return result


def _code_sha256(code: str) -> str:
    return hashlib.sha256((code or "").encode("utf-8")).hexdigest()


def _trace_rows(method_dir: Path, qid: str) -> List[Dict[str, Any]]:
    path = method_dir / "trace" / f"id_{qid}.jsonl"
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("round"), int):
            rows.append(row)
    return sorted(rows, key=lambda row: row["round"])



def _validate_trace_contract(
    method_dir: Path,
    qid: str,
    *,
    variant: str,
    termination_policy: str,
    required_rounds: Sequence[int],
) -> List[str]:
    """Validate every trace line instead of silently dropping malformed rows."""
    path = method_dir / "trace" / f"id_{qid}.jsonl"
    errors: List[str] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        return [f"id_{qid}: trace 无法读取: {exc}"]
    rounds: Set[int] = set()
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f"id_{qid}: trace 第{line_no}行 JSON 非法")
            continue
        if not isinstance(row, dict):
            errors.append(f"id_{qid}: trace 第{line_no}行不是对象")
            continue
        round_no = row.get("round")
        if not isinstance(round_no, int) or round_no < 1 or round_no in rounds:
            errors.append(f"id_{qid}: trace 第{line_no}行 round 非法/重复")
        else:
            rounds.add(round_no)
        if row.get("variant") != variant:
            errors.append(f"id_{qid}: trace 第{line_no}行 variant 不匹配")
        if row.get("termination_policy") != termination_policy:
            errors.append(f"id_{qid}: trace 第{line_no}行 termination 不匹配")
        if not isinstance(row.get("code"), str):
            errors.append(f"id_{qid}: trace 第{line_no}行 code 缺失/非法")
        if not isinstance(row.get("best_so_far_code"), str):
            errors.append(f"id_{qid}: trace 第{line_no}行 best_so_far_code 缺失/非法")
        if not isinstance(row.get("exec_log"), dict):
            errors.append(f"id_{qid}: trace 第{line_no}行 exec_log 缺失/非法")
        if "plan" not in row:
            errors.append(f"id_{qid}: trace 第{line_no}行 plan 字段缺失")
    if not rounds:
        errors.append(f"id_{qid}: trace 无有效 round")
    missing = [r for r in required_rounds if r not in rounds]
    if missing and termination_policy in {"force_to_max", "exact_n"}:
        errors.append(f"id_{qid}: checkpoint rounds missing {missing}")
    return errors

def checkpoint_rounds_for_method(method_dir: Path) -> tuple[int, ...]:
    """根据 `eepi_rN` 最大轮数只要求实际可生成的 checkpoint。"""
    name = method_dir.name
    if name.startswith("eepi_r") and name[6:].isdigit():
        max_round = int(name[6:])
        if 1 <= max_round < CHECKPOINT_ROUNDS[-1]:
            return tuple(r for r in CHECKPOINT_ROUNDS if r <= max_round)
    return CHECKPOINT_ROUNDS



def _spec_summary(method_dir: Path, qid: str) -> Dict[str, Any]:
    return _json_file(method_dir / "spec" / f"id_{qid}_spec.json", {}) or {}


def _checkpoint_type(round_no: int, adaptive_round: int | None) -> str:
    if adaptive_round is not None and round_no == adaptive_round:
        return "adaptive"
    if adaptive_round is not None and round_no > adaptive_round:
        return "forced_continuation"
    return "exact_n"


def extract_checkpoint_records(
    method_dir: Path,
    *,
    task_ids: Sequence[str] | None = None,
    checkpoint_rounds: Sequence[int] = CHECKPOINT_ROUNDS,
) -> List[Dict[str, Any]]:
    """从逐题 trace 提取 adaptive + exact-N raw/best checkpoint 元数据。

    不按 gold 选择候选；best_so_far 必须来自在线 trace 中记录的 objective/结构有效性选择。
    """
    if task_ids is None:
        task_ids = tuple(path.stem[3:] for path in (method_dir / "trace").glob("id_*.jsonl"))
    records: List[Dict[str, Any]] = []
    for qid in sorted({str(x) for x in task_ids}, key=lambda x: int(x) if x.isdigit() else x):
        rows = _trace_rows(method_dir, qid)
        if not rows:
            continue
        by_round = {row["round"]: row for row in rows}
        spec = _spec_summary(method_dir, qid)
        adaptive_raw = spec.get("adaptive_stop_round")
        adaptive_round = int(adaptive_raw) if adaptive_raw is not None else None

        code_plan: Dict[str, Any] = {}
        code_exec_ok: Dict[str, bool] = {}
        for row in rows:
            code = row.get("code") or ""
            digest = _code_sha256(code)
            if digest not in code_plan or code_plan[digest] is None:
                code_plan[digest] = row.get("plan")
            # ER_new 口径（参考 scripts/recompute_er.py）：rc==0 即可执行
            # （infeasible/无 plan 输出/plan 格式无效均视为已执行；超时 rc=-1 不算）
            _el = row.get("exec_log") or {}
            _rc = _el.get("returncode")
            _exec_ok = _rc == 0 if _rc is not None else bool(_el.get("ok"))
            code_exec_ok[digest] = code_exec_ok.get(digest, False) or _exec_ok
        # Adaptive checkpoint first, then exact-N checkpoints. This makes the
        # shared-prefix boundary explicit while retaining raw/best pairs.
        selected_rounds: List[tuple[str, int]] = []
        if adaptive_round is not None and adaptive_round in by_round:
            selected_rounds.append(("adaptive", adaptive_round))
        selected_rounds.extend((f"r{r}", r) for r in checkpoint_rounds if r in by_round)
        for label, round_no in selected_rounds:
            row = by_round[round_no]
            raw_code = row.get("code") or ""
            best_code = row.get("best_so_far_code") or raw_code
            for selection, code in (("raw_last", raw_code), ("best_so_far", best_code)):
                digest = _code_sha256(code)
                if selection == "raw_last":
                    plan = row.get("plan")
                    if plan is None:
                        plan = code_plan.get(digest)
                else:
                    plan = row.get("best_so_far_plan")
                    if plan is None:
                        plan = code_plan.get(digest)
                _el0 = row.get("exec_log") or {}
                _rc0 = _el0.get("returncode")
                _ok0 = _rc0 == 0 if _rc0 is not None else bool(_el0.get("ok"))
                exec_ok = code_exec_ok.get(digest, _ok0)
                records.append({
                    "question_id": qid,
                    "checkpoint": label,
                    "round": round_no,
                    "selection": selection,
                    "checkpoint_type": _checkpoint_type(round_no, adaptive_round),
                    "forced_continuation": _checkpoint_type(round_no, adaptive_round) == "forced_continuation",
                    "code": code,
                    "code_sha256": digest,
                    "dedupe_key": dedupe_key(qid, code),
                    "plan": plan,
                    "exec_ok": exec_ok,
                    "adaptive_stop_round": adaptive_round,
                    "adaptive_stop_reason": spec.get("adaptive_stop_reason", ""),
                })
    return records


def deduplicate_records(records: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """按 (question_id, code_sha256) 保留一个执行/评估实体。"""
    unique: Dict[str, Dict[str, Any]] = {}
    for record in records:
        key = str(record["dedupe_key"])
        unique.setdefault(key, dict(record))
    return unique


def compute_plan_metrics(
    plan: Any,
    *,
    gold: Mapping[str, Any],
    question: str,
    spec: Mapping[str, Any] | None,
    exec_ok: bool,
    rer_applicable: bool,
) -> Dict[str, Any]:
    """将 enhanced_metrics 输出映射到固定的七指标口径。"""
    if not exec_ok:
        metrics = _zero_metrics(missing_plan=not isinstance(plan, dict) or not plan)
        metrics["execution_failed"] = True
        return metrics
    # ER_new 口径（scripts/recompute_er.py）：代码层面无错误即可执行（OK/NO_OUTPUT 均计），
    # 忽略求解器约束/目标/求解失败与 plan 是否产出——缺 plan 只影响其余增强指标。
    if not isinstance(plan, dict):
        metrics = _zero_metrics(missing_plan=True)
        metrics["er_new"] = 1.0
        return metrics
    try:
        from ..pipelines.common import validate_plan_format
        plan_ok, _ = validate_plan_format(plan, strict=True, relaxed=False)
    except Exception:
        plan_ok = False
    if not plan_ok:
        metrics = _zero_metrics(missing_plan=True)
        metrics["er_new"] = 1.0
        return metrics
    eval_dir = Path(__file__).resolve().parents[2] / "benchmark" / "evaluate"
    import sys
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    from enhanced_metrics import compute_all  # type: ignore

    try:
        raw = compute_all(plan, dict(gold), question, spec=dict(spec or {}))
    except Exception:
        metrics = _zero_metrics(missing_plan=False)
        metrics["metric_error"] = True
        return metrics
    rer = raw.get("rer") if rer_applicable else 0.0
    if rer_applicable and rer is None:
        rer = 0.0
    return {
        "er_new": 1.0 if exec_ok else 0.0,
        "hfr": float(raw.get("hfr", 0.0) or 0.0),
        "tcsr": float(raw.get("tcsr", 0.0) or 0.0),
        "f1a": float(raw.get("entity_f1_a", 0.0) or 0.0),
        "rer": float(rer or 0.0),
        "ine": float(raw.get("ine", 0.0) or 0.0),
        "gar": float(raw.get("goal_achievement", 0.0) or 0.0),
        "missing_plan": False,
    }


def paired_bootstrap_delta(
    left: Mapping[str, Mapping[str, Any]],
    right: Mapping[str, Mapping[str, Any]],
    *,
    metric: str,
    task_ids: Sequence[str],
    samples: int = 2000,
    seed: int = 45,
) -> Dict[str, Any]:
    """任务级 paired bootstrap；只表示固定 seed 条件下的任务重采样不确定性。"""
    ids = [str(qid) for qid in task_ids if str(qid) in left and str(qid) in right]
    if not ids:
        return {"n": 0, "mean": None, "ci95": [None, None], "seed": seed}
    values = [float(left[qid].get(metric, 0.0) or 0.0) - float(right[qid].get(metric, 0.0) or 0.0) for qid in ids]
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        draw = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(draw) / len(draw))
    means.sort()
    lo = means[int(0.025 * (len(means) - 1))]
    hi = means[int(0.975 * (len(means) - 1))]
    return {"n": len(ids), "mean": round(sum(values) / len(values), 4),
            "ci95": [round(lo, 4), round(hi, 4)], "seed": seed}


def validate_run_contract(
    run_dir: Path,
    method_dir: Path,
    *,
    task_ids: Sequence[str],
    variant: str,
    termination_policy: str,
    required_rounds: Sequence[int] | None = None,
) -> List[str]:
    """验证正式全量评估前的 trace/status/manifest 完整性。"""
    errors: List[str] = []
    required_rounds = tuple(required_rounds or checkpoint_rounds_for_method(method_dir))
    manifest = _json_file(run_dir / "run_manifest.json")
    if not isinstance(manifest, dict):
        errors.append("run_manifest.json 缺失或非法")
    else:
        if manifest.get("eepi_variant") != variant:
            errors.append(f"manifest variant={manifest.get('eepi_variant')!r} != {variant!r}")
        if manifest.get("eepi_termination") != termination_policy:
            errors.append(f"manifest termination={manifest.get('eepi_termination')!r} != {termination_policy!r}")
        if "macs" in manifest:
            errors.append("manifest 包含 MACS，EEPI-only preflight 拒绝")
        for key in ("model", "temperature", "max_tokens", "solver", "seed", "template_bundle"):
            if key not in manifest:
                errors.append(f"manifest 缺少 {key}")
        if manifest.get("template_bundle") not in (None, []):
            errors.append("public-review manifest 不允许包含 task-specific template_bundle")
    allowed_states = {"finished_with_code", "no_final_code", "worker_exception", "timeout", "budget_exceeded", "usage_missing"}
    for qid in task_ids:
        qid = str(qid)
        status_path = method_dir / "status" / f"id_{qid}.json"
        if not status_path.exists():
            errors.append(f"id_{qid}: status 缺失")
        else:
            status = _json_file(status_path, None)
            if not isinstance(status, dict):
                errors.append(f"id_{qid}: status JSON 非法")
            else:
                if str(status.get("question_id")) != qid:
                    errors.append(f"id_{qid}: status question_id 不匹配")
                if status.get("method") != method_dir.name:
                    errors.append(f"id_{qid}: status method 不匹配")
                if status.get("state") not in allowed_states:
                    errors.append(f"id_{qid}: status state 非法")
                if status.get("state") == "finished_with_code" and not (method_dir / "code" / f"id_{qid}.py").exists():
                    errors.append(f"id_{qid}: finished_with_code 但最终代码缺失")
        errors.extend(_validate_trace_contract(
            method_dir, qid, variant=variant, termination_policy=termination_policy,
            required_rounds=required_rounds,
        ))
        spec_path = method_dir / "spec" / f"id_{qid}_spec.json"
        if not spec_path.exists():
            errors.append(f"id_{qid}: spec summary 缺失")
        else:
            spec = _json_file(spec_path, None)
            if not isinstance(spec, dict):
                errors.append(f"id_{qid}: spec summary JSON 非法")
            else:
                if spec.get("variant") != variant:
                    errors.append(f"id_{qid}: spec variant 不匹配")
                if spec.get("termination_policy") != termination_policy:
                    errors.append(f"id_{qid}: spec termination 不匹配")
    return errors
