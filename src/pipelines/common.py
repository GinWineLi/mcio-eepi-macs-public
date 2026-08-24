"""生成流水线共享辅助（非抽象层，纯函数工具）。

审核允许共享：LLMClient、文件保存函数、执行工具。流水线间不共享角色语义。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..budget import TERMINAL_STATES, CodeProcessBudgetExceeded


# ---------------------------------------------------------------------------
# 任务终态 / code-process 预算（P2 诊断协议）
# ---------------------------------------------------------------------------
_CODE_PROCESS_STATE = threading.local()
_DEFAULT_CODE_PROCESS_LIMIT = 20

def _code_process_state():
    if not hasattr(_CODE_PROCESS_STATE, "count"):
        _CODE_PROCESS_STATE.count = 0
    if not hasattr(_CODE_PROCESS_STATE, "limit"):
        _CODE_PROCESS_STATE.limit = _DEFAULT_CODE_PROCESS_LIMIT
    return _CODE_PROCESS_STATE


def reset_code_process_count() -> None:
    _code_process_state().count = 0


def set_code_process_limit(limit: int) -> None:
    _code_process_state().limit = int(limit)


def code_process_limit() -> int:
    return int(_code_process_state().limit)


def code_process_count() -> int:
    return int(_code_process_state().count)

def client_metrics(client) -> tuple:
    """从 LLMClient（或测试 stub）安全读取 P2 计数。返回 (requests, total_tokens, usage_missing)。"""
    consumption = getattr(client, "consumption", None) or {}
    return (
        getattr(client, "requests", 0),
        int(consumption.get("total_tokens", 0) or 0),
        getattr(client, "usage_missing_calls", 0),
    )



def seed_process(seed: Optional[int]) -> None:
    """在任务子进程开始时设置 Python/NumPy seed（LLM 采样端到端确定性不做承诺）。"""
    if not seed:
        return
    import random
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    random.seed(seed)


def diag_seed_from_env() -> Optional[int]:
    """读取 run_diagnostic 注入的 DIAG_SEED。"""
    raw = os.getenv("DIAG_SEED", "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def write_status(method_dir: Path, q_id: str, *, method: str, state: str,
                 code_path: Optional[str] = None, stop_reason: str = "",
                 error: Optional[str] = None, requests: int = 0,
                 total_tokens: int = 0, code_processes: int = 0,
                 wall_seconds: float = 0.0, seed: Optional[int] = None,
                 extra: Optional[Dict[str, Any]] = None) -> None:
    """worker 写入 <method_dir>/status/id_<qid>.json（正常终态由 worker 写）。

    不做覆盖保护：worker 拥有自己的终态；外层 runner 只补缺失状态。
    extra：额外迭代统计字段（如 eepi_rounds_used / macs_rounds_used / react_steps_used /
    react_convergence_step），合并进 status 记录，保证迭代轮次/收敛轮次可完整统计。
    """
    if state not in TERMINAL_STATES:
        raise ValueError(f"invalid terminal state: {state}")
    rec = {
        "question_id": str(q_id),
        "method": method,
        "state": state,
        "code_path": code_path,
        "stop_reason": stop_reason,
        "error": error,
        "requests": requests,
        "total_tokens": total_tokens,
        "code_processes": code_processes,
        "wall_seconds": round(wall_seconds, 3),
        "seed": seed,
    }
    if extra:
        rec.update({k: v for k, v in extra.items() if v is not None})
    status_dir = method_dir / "status"
    status_dir.mkdir(parents=True, exist_ok=True)
    save_json(status_dir / f"id_{q_id}.json", rec)


def ensure_status(method_dir: Path, q_id: str, *, state: str, error: Optional[str] = None,
                  wall_seconds: float = 0.0, method: str = "") -> bool:
    """外层 runner 补写终态：仅当 status 缺失时写入，绝不覆盖已有终态。

    返回 True 表示本次补写了状态。
    """
    status_file = method_dir / "status" / f"id_{q_id}.json"
    if status_file.exists():
        return False
    existing = _read_status_if_any(method_dir, q_id)
    if existing:
        return False
    write_status(method_dir, q_id, method=method, state=state, error=error,
                 wall_seconds=wall_seconds)
    return True


def read_status(method_dir: Path, q_id: str) -> Optional[Dict[str, Any]]:
    p = method_dir / "status" / f"id_{q_id}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_status_if_any(method_dir: Path, q_id: str) -> Optional[Dict[str, Any]]:
    return read_status(method_dir, q_id)




def append_log(method_dir: Path, q_id: str, message: str) -> None:
    """追加一行带时间戳的日志到 <method_dir>/logs/id_<qid>.log。"""
    log_dir = method_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%H:%M:%S")
    with open(log_dir / f"id_{q_id}.log", "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {message}\n")


def save_intermediate(method_dir: Path, q_id: str, tag: str, code: str) -> None:
    """保存运行过程中间代码到 <method_dir>/intermediate/id_<qid>_<tag>.py。"""
    if not code:
        return
    im_dir = method_dir / "intermediate"
    im_dir.mkdir(parents=True, exist_ok=True)
    (im_dir / f"id_{q_id}_{tag}.py").write_text(code, encoding="utf-8")



# ---------------------------------------------------------------------------
# run_id / manifest
# ---------------------------------------------------------------------------
def git_short_hash() -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        )
        return r.stdout.strip() or "nogit"
    except Exception:
        return "nogit"


def make_run_id() -> str:
    """run_id = 时间戳(微秒)-git短hash（并行进程不撞车）。"""
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}-{git_short_hash()}"


def file_sha256(path) -> str:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return "MISSING"


def build_manifest(args, run_id: str, extra: Optional[Dict] = None) -> Dict[str, Any]:
    """生成侧运行清单（复用评估器 manifest 模式）。"""
    import platform
    from ..runtime_env import llm_provenance, solver_provenance

    m = {
        "run_id": run_id,
        "run_time": datetime.now().isoformat(timespec="seconds"),
        "pipeline": getattr(args, "pipeline", None),
        "ids": getattr(args, "ids", None),
        "rounds": getattr(args, "rounds", None),
        "eepi_rounds": getattr(args, "eepi_rounds", None),
        "early_stop": getattr(args, "early_stop", None),
        "solver": "scip",
        "solver_provenance": solver_provenance(),
        "llm_provenance": llm_provenance(),
        "tasks_path": getattr(args, "tasks_path", None),
        "inputs": {
            "tasks_sha256": file_sha256(getattr(args, "tasks_path", "")) if getattr(args, "tasks_path", None) else None,
        },
        "git_revision": git_short_hash(),
        "python_version": platform.python_version(),
        "scip_version": _scip_version(),
    }
    if extra:
        m.update(extra)
    return m


def _scip_version() -> str:
    try:
        import shutil
        if shutil.which("scip"):
            r = subprocess.run(["scip", "--version"], capture_output=True, text=True, timeout=5)
            return r.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return "N/A"


# ---------------------------------------------------------------------------
# 标准输出结构（fast/EEPI/MACS 提示词必须强调，评估依赖 generated_plan 关键词）
# ---------------------------------------------------------------------------
STANDARD_FOOTER = """def solve_travel_plan(data):
    cross_city_train_departure, cross_city_train_back, poi_data, intra_city_trans = data
    model = build_model(cross_city_train_departure, cross_city_train_back, poi_data, intra_city_trans)
    solver = configure_solver()
    results = solver.solve(model, tee=True)
    plan = generate_daily_plan(model, intra_city_trans)
    print(f"```generated_plan\n{plan}\n```")


if __name__ == "__main__":
    data = fetch_data()
    solve_travel_plan(data)"""


# ---------------------------------------------------------------------------
# predict.json 契约（与 evaluate.py 输入一致）
# ---------------------------------------------------------------------------
def save_predict(method_dir: Path, records: List[Dict[str, Any]]) -> None:
    """写 <method_dir>/predict.json：{question_id, question, code_path}，code_path 相对 method_dir。"""
    (method_dir / "predict.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# 通用执行工具（EA 与 EEPI 共享；无角色语义）
# ---------------------------------------------------------------------------

PLAN_REQUIRED_TOP = ("budget", "peoples", "travel_days", "start_date", "end_date",
                       "daily_plans", "departure_trains", "back_trains")
PLAN_DAY_KEYS = ("hotel", "attractions", "restaurants")


def validate_plan_format(plan, strict: bool = True, relaxed: bool = False) -> tuple:
    """小格式验证：generated_plan 是否具备可评分的基本结构（不读 gold、不执行）。

    strict=True：主方法口径（2026-08-06 起，与评估器方案 A 对齐）：
    - 餐厅每天数量检查（常规==3；relaxed=True 放宽轮接受 >=2；允许跨天重复，不查唯一性）；
    - attractions 必须是含 'id' 的单层 dict（禁止 {'attractions': {...}} 多包一层）。
    strict=False：ReAct 基线冻结的旧口径（宽容，仅结构检查）。
    返回 (ok, problems)。
    """
    problems = []
    if not isinstance(plan, dict):
        return False, ["plan 不是对象"]
    missing_top = [k for k in PLAN_REQUIRED_TOP if k not in plan]
    if missing_top:
        problems.append(f"顶层缺字段 {missing_top}")
        return False, problems
    try:
        travel_days = int(plan.get("travel_days"))
    except (TypeError, ValueError):
        problems.append(f"travel_days 非法: {plan.get('travel_days')!r}")
        return False, problems
    dps = plan.get("daily_plans")
    if not isinstance(dps, list):
        problems.append("daily_plans 不是数组")
        return False, problems
    if len(dps) != travel_days:
        problems.append(f"daily_plans 长度 {len(dps)} != travel_days {travel_days}")
        return False, problems
    for i, day in enumerate(dps):
        if not isinstance(day, dict):
            problems.append(f"第{i + 1}天不是对象")
            continue
        miss_day = [k for k in PLAN_DAY_KEYS if k not in day]
        if miss_day:
            problems.append(f"第{i + 1}天缺字段 {miss_day}")
        hotel = day.get("hotel")
        is_last = (i == len(dps) - 1)
        if is_last and hotel != "null":
            problems.append(f"最后一天 hotel 应为字符串 \"null\"，实际 {hotel!r}")
        elif not is_last and not isinstance(hotel, dict):
            problems.append(f"第{i + 1}天 hotel 应为 dict，实际 {type(hotel).__name__}")
        attr = day.get("attractions")
        # strict：attractions 必须是含 id 的单层 dict（禁止 {'attractions': {...}} 多包一层）
        if strict:
            if not isinstance(attr, dict) or "id" not in attr:
                if isinstance(attr, dict) and set(attr.keys()) == {"attractions"}:
                    problems.append(f"第{i + 1}天 attractions 被多包了一层（应为含 id 的单层 dict，不是 {{'attractions': {{...}}}}）")
                else:
                    problems.append(f"第{i + 1}天 attractions 应为含 id 的单层 dict，实际 {type(attr).__name__}")
        rests = day.get("restaurants")
        if not isinstance(rests, list):
            problems.append(f"第{i + 1}天 restaurants 应为数组，实际 {type(rests).__name__}")
        elif strict:
            # G1（2026-08-06 用户修订）：允许跨天重复餐厅，不查唯一性；数量==3（放宽轮 >=2）
            n_rest = len(rests)
            if relaxed:
                if n_rest < 2:
                    problems.append(f"第{i + 1}天餐厅数量 {n_rest}（放宽轮应 >=2）")
            elif n_rest != 3:
                problems.append(f"第{i + 1}天餐厅数量 {n_rest}，应恰好 3 家（允许跨天重复；提取时不要跨天去重）")
        trans = day.get("transport")
        if not isinstance(trans, dict) or not trans.get("mode"):
            problems.append(f"第{i + 1}天 transport 为空或缺 mode（最后一天也必须输出 transport）")
        elif trans.get("mode") not in ("bus", "taxi"):
            problems.append(f"第{i + 1}天 transport.mode 非法: {trans.get('mode')!r}")
    # 火车必须是单对象 dict（评估器按 dict 读取 train_number/origin_id/destination_id；list 会直接异常）
    for _key in ("departure_trains", "back_trains"):
        _tr = plan.get(_key)
        if not isinstance(_tr, dict):
            problems.append(f"{_key} 应为单对象 dict（含 train_number/origin_id/destination_id），实际 {type(_tr).__name__}")
        else:
            _miss = [k for k in ("train_number", "origin_id", "destination_id") if k not in _tr]
            if _miss:
                problems.append(f"{_key} 缺字段 {_miss}")
    return (not problems), problems


# ---------------------------------------------------------------------------
# P2: infeasible 确定性自动放宽链（逐步文本编辑，日志可追溯）
# ---------------------------------------------------------------------------
RELAX_STEPS = [
    ("restaurant_count_3_to_2", [("restaurants) == 3", "restaurants) >= 2")]),
    ("time_cap_840_to_960", [("<= 840", "<= 960")]),
    ("hotel_rating_floor_4_8_to_4_5", [("4.8", "4.5")]),
    ("time_cap_960_to_1080", [("<= 960", "<= 1080")]),
]


def relax_infeasible(code: str, step: int) -> tuple:
    """对 infeasible 代码做第 step 步确定性放宽。

    返回 (new_code, applied, name)：applied=True 表示该步产生了修改。
    每轮最多放宽一步，逐步离开不可行域；不依赖 LLM。
    """
    if step < 0 or step >= len(RELAX_STEPS) or not code:
        return code, False, ""
    name, replaces = RELAX_STEPS[step]
    new = code
    n = 0
    for old, repl in replaces:
        c = new.count(old)
        if c:
            new = new.replace(old, repl)
            n += c
    return new, n > 0, name


def run_code(code_path: str, timeout: int = 300, strict: bool = True,
              relaxed: bool = False) -> Dict[str, Any]:
    """运行生成代码，返回结构化结果。

    D1（2026-08-06 用户确认）：ok = rc==0 + 非 infeasible + plan 可提取 + validate(strict/relaxed)。
    phrase（'problem is solved'/'optimal solution found'）不再作为 ok 门控（评估器只要求 rc==0）。
    strict=False：ReAct 基线冻结口径；relaxed=True：放宽轮（餐厅 >=2）。
    返回字段：ok/returncode/stdout/stderr/feedback/cost_time/objective/plan_json

    预算：超过共同 code-process 紧急阈值（默认 20 次/进程）时抛 CodeProcessBudgetExceeded，
    由调用方把任务置为 budget_exceeded 终态。
    """
    if code_process_count() >= code_process_limit():
        raise CodeProcessBudgetExceeded(
            f"code-process launch 超过紧急阈值 {code_process_limit()}"
        )
    _code_process_state().count += 1
    t0 = __import__("time").time()
    # 2026-08-08：执行前确定性修复生成代码（S1 平凡布尔 / C4 optimal 守卫 / SCIP time limit）。
    # 幂等、不改变合法代码语义；修复后写回同一路径（保存=执行=修复后代码）。
    try:
        from .code_fix import fix_generated_code as _fix
        _cp = Path(code_path)
        _fixed = _fix(_cp.read_text(encoding="utf-8", errors="replace"))
        if _fixed != _cp.read_text(encoding="utf-8", errors="replace"):
            _cp.write_text(_fixed, encoding="utf-8")
    except Exception:  # noqa: BLE001 —— 修复失败不阻断执行
        pass
    try:
        result = subprocess.run(
            [sys.executable, code_path], capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": -1, "stdout": "", "stderr": "",
                "feedback": "执行超时", "cost_time": float("nan"), "objective": None, "plan_json": None}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "returncode": -1, "stdout": "", "stderr": str(e),
                "feedback": f"系统执行异常: {e}", "cost_time": float("nan"), "objective": None, "plan_json": None}

    cost = __import__("time").time() - t0
    stdout = result.stdout or ""
    stderr = result.stderr or ""
    stdout_low = stdout.lower()

    plan_json = extract_plan(stdout)
    objective = extract_objective(stdout)

    # D1（2026-08-06 用户确认）：ok = rc==0 + 非 infeasible + plan 可提取 + validate(strict/relaxed)。
    # phrase（'problem is solved'/'optimal solution found'）不再作为 ok 门控（评估器 calculate_er 只要求 rc==0）。
    # infeasible 判定收紧：仅当求解器最终 termination 为 infeasible（SCIP 探测消息 "all ... are infeasible" 不算失败，
    # 因为此时往往已输出可行 plan）。
    _inf_final = bool(re.search(r"termination condition:\s*infeasible|problem is solved\s*\[infeasible\]", stdout_low))
    if result.returncode == 0 and not _inf_final:
        if plan_json is None:
            return {"ok": False, "returncode": result.returncode, "stdout": stdout, "stderr": stderr,
                    "feedback": "【输出格式】: 未找到 ```generated_plan ... ``` 输出块。\n",
                    "cost_time": cost, "objective": objective, "plan_json": None}
        plan_ok, plan_problems = validate_plan_format(plan_json, strict=strict, relaxed=relaxed)
        if not plan_ok:
            return {"ok": False, "returncode": result.returncode, "stdout": stdout, "stderr": stderr,
                    "feedback": "【格式验证】: plan 结构不完整 - " + "; ".join(plan_problems) + "\n",
                    "cost_time": cost, "objective": objective, "plan_json": plan_json}
        return {"ok": True, "returncode": result.returncode, "stdout": stdout, "stderr": stderr,
                "feedback": "", "cost_time": cost, "objective": objective, "plan_json": plan_json,
                "_validator_strict": strict, "_validator_relaxed": relaxed}

    feedback = f"【执行状态】: 退出码 {result.returncode}\n"
    if stderr:
        feedback += f"【错误堆栈Stderr】:\n{stderr}\n"
    if _inf_final:
        feedback += "【求解状态】: Infeasible (无解)。请检查约束是否冲突或过于苛刻。\n"
    if plan_json is None:
        feedback += "【输出格式】: 未找到 ```generated_plan ... ``` 输出块。\n"
    else:
        plan_ok, plan_problems = validate_plan_format(plan_json, strict=strict, relaxed=relaxed)
        if not plan_ok:
            feedback += "【格式验证】: plan 结构不完整 - " + "; ".join(plan_problems) + "\n"
        elif result.returncode == 0:
            # rc==0、非 infeasible、有 plan 但 validate 通过——理论上已在上方返回 ok；此处防御
            feedback += "【求解状态】: 已输出 plan（评估按 plan 打分）。\n"
    return {"ok": False, "returncode": result.returncode, "stdout": stdout, "stderr": stderr,
            "feedback": feedback, "cost_time": cost, "objective": objective, "plan_json": plan_json}


def extract_plan(stdout: str) -> Optional[Any]:
    """从 stdout 提取 ```generated_plan ... ``` 块并解析 JSON。

    2026-08-06 健壮性增强：容忍 nan/Infinity 与 numpy 标量（如 numpy.float64(1.5)）——
    此前这些值会让 json.loads/ast.literal_eval 全部失败 → has_plan=False → 方法永不成功。
    """
    import ast
    import math
    m = re.search(r"```generated_plan\s*(.*?)\s*```", stdout, flags=re.DOTALL)
    if not m:
        return None
    text = m.group(1).strip()

    def _json_safe(obj):
        """递归把 nan/Infinity/numpy 标量转成可 JSON 的值（nan → None）。"""
        if isinstance(obj, dict):
            return {k: _json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_safe(v) for v in obj]
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                return None
            return obj
        try:
            import numpy as _np
            if isinstance(obj, _np.generic):
                return _json_safe(obj.item())
        except Exception:
            pass
        return obj

    # 去掉 numpy 标量包装（如 numpy.float64(1.5) → 1.5）；并修正小写 nan/inf 为 JSON 常量
    _nu = re.compile(r"numpy\.(?:float64|float32|int64|int32|int16|bool_)\s*\(([^()]*)\)")
    _fix_c = lambda s: re.sub(r"-\s?inf\b", "-Infinity", re.sub(r"\binf\b", "Infinity",
        re.sub(r"(?<![\w\"'])\bnan\b", "NaN", s)))
    variants = [text, text.replace("'", "\"")]
    for v in list(variants):
        variants.append(_nu.sub(r"\1", v))
    for v in list(variants):
        variants.append(_fix_c(_nu.sub(r"\1", v)))
    for v in variants:
        try:
            # parse_constant：容忍 NaN / Infinity / -Infinity 字面量（→ None）
            return json.loads(v, parse_constant=lambda _c: None)
        except Exception:
            continue
    try:
        return _json_safe(ast.literal_eval(text))
    except Exception:

        return None
def extract_objective(stdout: str) -> Optional[float]:
    """从求解器输出提取目标值（轻量在线信号，Q4）。"""
    patterns = [
        r"objective value:\s*([-+]?\d*\.?\d+)",
        r"optimal objective:\s*([-+]?\d*\.?\d+)",
        r"objective\s+=\s*([-+]?\d*\.?\d+)",
        r"Objective Value:\s*([-+]?\d*\.?\d+)",
        r"Objective:\s*([-+]?\d*\.?\d+)",
        r"solution value:\s*([-+]?\d*\.?\d+)",
    ]
    for p in patterns:
        m = re.search(p, stdout, flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return None


def parse_exec_log(result: Dict[str, Any]) -> Dict[str, Any]:
    """把 run_code 结果转成结构化执行日志（EA 的 Log；阶段 3 扩展约束违反诊断）。"""

    plan = result.get("plan_json")
    plan_ok = plan is not None
    plan_problems: list = []
    if isinstance(plan, dict):
        _strict = result.get("_validator_strict", True)
        _relaxed = result.get("_validator_relaxed", False)
        plan_ok, plan_problems = validate_plan_format(plan, strict=_strict, relaxed=_relaxed)
    log = {
        "ok": result.get("ok"),
        "returncode": result.get("returncode"),
        "cost_time": round(result.get("cost_time", 0), 2) if result.get("cost_time") else None,
        "objective": result.get("objective"),
        "has_plan": plan is not None,
        "plan_ok": plan_ok,
        "plan_problems": plan_problems[:5],
        "stderr_excerpt": (result.get("stderr") or "")[-500:],
    }
    # 轻量质量信号（Q4）：plan 结构完整性
    if isinstance(plan, dict):
        log["plan_keys"] = sorted(plan.keys())
        dps = plan.get("daily_plans")
        log["daily_plan_count"] = len(dps) if isinstance(dps, list) else 0
    return log


# ---------------------------------------------------------------------------
# trace 记录
# ---------------------------------------------------------------------------
def append_trace(method_dir: Path, q_id: str, entry: Dict[str, Any]) -> None:
    """把一轮的 trace 条目追加到 <method_dir>/trace/id_{q_id}.jsonl。"""
    trace_dir = method_dir / "trace"
    trace_dir.mkdir(parents=True, exist_ok=True)
    with open(trace_dir / f"id_{q_id}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")




def save_json(path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")