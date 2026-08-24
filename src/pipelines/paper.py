"""论文版生成流水线（EEPI + MACS）。

阶段 2：EEPI——环境状态构建 → 增量指令 F_ins → 规格更新 ApplyDel/Add/Mod →
        模型更新（LLMClient 直接调用，无 MA 角色）→ 执行反馈 → 回溯。
        EEPI 严格不调用 CPA/MA/EA/OA 角色类（用户强化要求）。
阶段 3：MACS——CPA → MA → EA → OA 四角色协作（在 run_macs 中实现）。

产物：
  output/generate/<run_id>/eepi_r{N}/{predict.json, code/, trace/, spec/}
  output/generate/<run_id>/macs/{predict.json, code/, trace/}
"""
from __future__ import annotations

import json
from dataclasses import dataclass
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from ..agents.env_tools import build_env_state, fetch_poi_data, _name_match
from ..config import PathConfig, RunConfig
from ..eepi.ablation import (
    CHECKPOINT_ROUNDS,
    classify_feedback,
    dedupe_key,
    normalize_termination_policy,
    normalize_variant,
    should_break_after_round,
    visible_prompt_inputs,
)
from ..eepi.strategy import EEPIStrategy
from ..llm.client import LLMClient, clean_model_output_to_code
from ..budget import CodeProcessBudgetExceeded, EmergencyBudgetExceeded
from . import common
# 公开旅行领域建模结构规则，注入 EEPI/MACS 代码生成 prompt
_MODELING_RULES = ""
try:
    _mr_path = Path(__file__).resolve().parents[1] / "prompts" / "modeling_rules.md"
    _MODELING_RULES = _mr_path.read_text(encoding="utf-8")
except OSError:
    _MODELING_RULES = ""


def _objective_sense(code: str) -> str:
    """Extract the generated model's objective direction for best-so-far selection."""
    if re.search(r"sense\s*=\s*(?:pyo\.)?minimize\b", code or "", re.IGNORECASE):
        return "minimize"
    return "maximize"


def _objective_is_better(candidate: Optional[float], best: Optional[float], sense: str) -> bool:
    if candidate is None:
        return False
    if best is None:
        return True
    return candidate < best if sense == "minimize" else candidate > best


# ---------------------------------------------------------------------------
# EEPI 主循环（阶段 2）
# ---------------------------------------------------------------------------
def _eepi_process_one_inner(task: Dict[str, Any], client: LLMClient, run: RunConfig,
                     rule: str, method_dir: Path, base_url: str,
                     eepi_rounds: int, early_stop: bool,
                     variant: str = "full",
                     termination_policy: str = "adaptive") -> Dict[str, Any]:
    """单任务 EEPI 流程（内层）。返回 predict 条目。"""
    variant = normalize_variant(variant)
    termination_policy = normalize_termination_policy(termination_policy)
    q_id = str(task["question_id"])
    question = task["question"]
    code_dir = method_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)

    eepi = EEPIStrategy(client, run, rules_text=rule)
    # S_o：初始一次性检索（Q10，不做 LLM 实体抽取）
    env_state = build_env_state(base_url, question)
    common.save_json(method_dir / "spec" / f"id_{q_id}_env.json", env_state)

    # ES_0：初始化（无历史、无 delta）
    eepi.init_state(observations=env_state, requirements={"question": question})

    # 初始规格：粗粒度目标 + 初步约束草案（论文 F_init）
    spec: Dict[str, Any] = {
        "question": question,
        "objective": "",
        "constraints": [],
        "entities": [],
        "weights": {},
    }

    prev_code = ""
    feedback_text = ""
    prev_feedback: Dict[str, Any] = {}
    ok = False
    stop_reason = ""
    backtracked = False
    best_code = ""      # P1: 历史最优 plan 代码（结构有效）
    best_plan: Optional[Dict[str, Any]] = None
    best_round = 0
    best_obj: Optional[float] = None
    objective_sense: Optional[str] = None
    last_exec_ok = False
    last_llm_stop = False
    relax_step = 0      # P2: infeasible 放宽步数
    last_sig = None   # E3 提前转 MACS：上一轮失败签名（结构+目标）
    last_inf = False  # 2026-08-09：上一轮是否 infeasible（连续两轮转 MACS）
    adaptive_stop_round: Optional[int] = None
    adaptive_stop_reason = ""
    round_records: List[Dict[str, Any]] = []

    def _note_adaptive_stop(reason: str) -> None:
        nonlocal adaptive_stop_round, adaptive_stop_reason
        if adaptive_stop_round is None:
            adaptive_stop_round = t
            adaptive_stop_reason = reason

    for t in range(1, eepi_rounds + 1):
        _m0 = common.client_metrics(client)  # 2026-08-07：每轮开始快照请求计数
        # 1) 构造 ES_t（含 ΔS_t 与 S_h 反馈）
        state = eepi.update_state(
            observations=env_state,
            requirements={"question": question},
            feedback=prev_feedback,
        )

        # 2) 一轮合并调用：增量指令 + 代码 + 收敛判断（论文 F_ins + 模型更新）
        prompt_inputs = visible_prompt_inputs(variant, state, feedback_text, backtracked)
        prop = eepi.propose_update(
            prompt_inputs.state, spec, prev_code, prompt_inputs.feedback_text,
            backtracked=prompt_inputs.backtracked,
        )

        # 3) ApplyDel → ApplyAdd → ApplyMod 更新结构化规格
        inst = prop["instruction"]
        new_spec = eepi.apply_instruction(spec, inst)
        spec = new_spec

        # 4) 代码：合并响应里的 code，缺失则用 MA 契约生成（P4；解析失败时回退 _full_rewrite）
        fallback_route = "direct_eepi"
        new_code = (prop.get("code") or "").strip()
        if not new_code:
            fallback_route = "ma_fallback"
        if not new_code:
            from ..agents.ma import ModelingAgent  # fallback uses the public output contract
            _constr = {"objective": spec.get("objective", ""),
                        "constraints": spec.get("constraints", []),
                        "entities": spec.get("entities", [])}
            _rule_full = rule + (f"\n\n# 建模结构固定规则\n{_MODELING_RULES}" if _MODELING_RULES else "")
            try:
                new_code = ModelingAgent(client, run).generate(
                    question, _rule_full, _constr,
                    current_code=prev_code, oa_summary="EEPI 规格重写",
                )
            except Exception:
                fallback_route = "full_rewrite_fallback"
                new_code = _full_rewrite(client, run, state, spec, prev_code, rule)
        if not new_code:
            fallback_route = "reuse_previous_code"
            new_code = prev_code  # 保底：沿用上轮
        prev_code = new_code
        # E3（2026-08-06）：幂等重放已施加的放宽步（防 LLM 重写丢弃放宽编辑）
        if relax_step:
            for _ri in range(relax_step):
                new_code = common.relax_infeasible(new_code, _ri)[0]
            prev_code = new_code

        # 5) 保存 + 执行反馈
        code_path = code_dir / f"id_{q_id}.py"
        code_path.write_text(new_code, encoding="utf-8")
        common.save_intermediate(method_dir, q_id, f"eepi_r{t}", new_code)
        common.append_log(method_dir, q_id, f"[eepi] round {t}: 代码生成并保存")
        result = common.run_code(str(code_path), timeout=run.ea_timeout)
        try:
            # run_code may apply deterministic code_fix and overwrite code_path; trace the
            # exact bytes that were executed rather than the pre-fix proposal.
            new_code = code_path.read_text(encoding="utf-8")
            prev_code = new_code
            common.save_intermediate(method_dir, q_id, f"eepi_r{t}", new_code)
        except (OSError, UnicodeError):
            pass
        _out_all = ((result.get("stdout") or "") + (result.get("stderr") or "")).lower()  # E1
        exec_log = common.parse_exec_log(result)
        last_exec_ok = bool(exec_log.get("ok"))
        # P1: 记录历史最优 plan；目标方向从首次结构有效代码的 Objective sense 读取，
        # 避免把 minimize 任务误用 maximize 比较。
        _candidate_plan = result.get("plan_json")
        if exec_log.get("plan_ok"):
            _o = exec_log.get("objective")
            if objective_sense is None:
                objective_sense = _objective_sense(new_code)
            _better = False
            if not best_code:
                _better = True
            elif _objective_is_better(_o, best_obj, objective_sense):
                _better = True
            if _better:
                best_code = new_code
                best_plan = _candidate_plan if isinstance(_candidate_plan, dict) else None
                best_obj = _o
                best_round = t
        # P2: infeasible → 确定性放宽一步（作用于下一轮 prev_code）
        relax_applied_this_round = False  # E2（2026-08-06）：本轮是否实际应用了放宽
        if prev_feedback.get("infeasible"):
            new_code, applied, rname = common.relax_infeasible(new_code, relax_step)
            relax_applied_this_round = applied
            if applied:
                relax_step += 1
                common.append_log(method_dir, q_id, f"[eepi] P2: infeasible 放宽[{rname}]")
                prev_code = new_code   # 放宽结果作为下一轮起点
        prev_feedback = {
            "round": t,
            "ok": exec_log.get("ok"),
            "objective": exec_log.get("objective"),
            "has_plan": exec_log.get("has_plan"),
            "daily_plan_count": exec_log.get("daily_plan_count"),
            # E1（2026-08-06）：infeasible 检测用 stdout+stderr 全文，并含 value-error 崩溃路径
            "infeasible": ("infeasible" in _out_all) or ("no value for uninitialized" in _out_all),
        }
        feedback_text = (result.get("feedback") or "")[-2000:]
        # F3-④（2026-08-07）：代码常量与题目一致性校验注入 EEPI feedback
        _env_chk = _load_p3_env(method_dir, q_id)
        _cprobs = _check_code_constants(new_code, _env_chk)
        if _cprobs:
            feedback_text += "\n【常量校验】" + "; ".join(_cprobs)
        # E4（2026-08-06）：infeasible/value-error 时 feedback 追加终止保护提示
        if prev_feedback.get("infeasible"):
            feedback_text += (
                "\n【修复提示】提取解前必须检查 results.solver.termination_condition："
                "仅当非 infeasible（optimal/feasible/带可行解的 interrupted）时才调用 extract/generate_daily_plan；"
                "变量无解时调用 pyo.value 会崩溃。求解成功须打印求解状态与 objective value。"
            )

        # E2 回溯：执行失败/质量下降 → 下一轮带回溯信号重写
        backtracked = eepi.should_backtrack(prev_feedback)

        _m1 = common.client_metrics(client)  # 2026-08-07：每轮结束快照
        common.append_trace(method_dir, q_id, {
            "round": t,
            "instruction": inst.to_dict(),
            "spec": spec,
            "code": new_code,
            "exec_log": exec_log,
            "stop": prop.get("stop", False),
            "reason": prop.get("reason", ""),
            "backtracked": backtracked,
            "round_requests": _m1[0] - _m0[0],
            "round_total_tokens": _m1[1] - _m0[1],
            "cum_requests": _m1[0],
            "cum_total_tokens": _m1[1],
            "variant": variant,
            "termination_policy": termination_policy,
            "feedback_class": classify_feedback(prev_feedback),
            "prompt_feedback_visible": variant != "no_feedback_to_llm",
            "prompt_history_length": len(prompt_inputs.state.history),
            "raw_history_length": len(state.history),
            "state": state.to_dict(),
            "prompt_state": prompt_inputs.state.to_dict(),
            "prev_feedback": prev_feedback,
            "feedback_text": feedback_text,
            "prompt_feedback_chars": len(prompt_inputs.feedback_text),
            "backtracked_raw": backtracked,
            "backtracked_visible": prompt_inputs.backtracked,
            "fallback_route": fallback_route,
            "checkpoint": t in CHECKPOINT_ROUNDS,
            "dedupe_key": dedupe_key(q_id, new_code),
            "plan": result.get("plan_json"),
            "best_so_far_code": best_code or new_code,
            "best_so_far_plan": best_plan,
            "best_so_far_round": best_round or t,
            "objective_sense": objective_sense
        })
        common.append_log(method_dir, q_id,
                          f"[eepi] round {t}: requests=+{_m1[0]-_m0[0]} tokens=+{_m1[1]-_m0[1]} "
                          f"(cum {_m1[0]}/{_m1[1]})")
        round_records.append({
            "round": t,
            "checkpoint": t in CHECKPOINT_ROUNDS,
            "feedback_class": classify_feedback(prev_feedback),
            "exec_ok": bool(exec_log.get("ok")),
            "objective": exec_log.get("objective"),
            "code_path": f"code/id_{q_id}.py",
        })
        print(f"  [EEPI-{q_id}] round {t}/{eepi_rounds} ok={exec_log.get('ok')} "
              f"obj={exec_log.get('objective')} stop={prop.get('stop')}")

        # E3 提前转 MACS（2026-08-09 用户改进 1）：连续两次 infeasible 即转 MACS，
        # 不依赖完整失败签名（infeasible 是明确可判的建模失败信号）
        # E3 提前转 MACS：adaptive 模式记录并执行停止；force/exact 只记录，继续共享轨迹。
        _llm_stop = bool(early_stop and prop.get("stop"))
        last_llm_stop = _llm_stop
        _repeated_stop_reason = ""
        if not exec_log.get("ok") and (termination_policy != "adaptive" or not _llm_stop):
            _inf_now = prev_feedback.get("infeasible", False)
            if _inf_now and last_inf:
                _repeated_stop_reason = f"early_to_macs@repeated_infeasible@round{t}"
            last_inf = _inf_now
            if not _inf_now:
                import hashlib as _hash
                _code_md5 = _hash.md5((prev_code or "").encode()).hexdigest()[:8]
                sig = (prev_feedback.get("has_plan"), prev_feedback.get("daily_plan_count"),
                       round(prev_feedback.get("objective") or 0, 2), prev_feedback.get("infeasible"),
                       _code_md5)
                if t >= 2 and last_sig is not None and sig == last_sig and not relax_applied_this_round:
                    _repeated_stop_reason = f"early_to_macs@repeated_stall@round{t}"
                last_sig = sig
        if _repeated_stop_reason:
            _note_adaptive_stop(_repeated_stop_reason)
            common.append_log(method_dir, q_id,
                              f"[eepi] round {t}: {_repeated_stop_reason}")
            if should_break_after_round(
                termination_policy, execution_ok=False, llm_stop=False, repeated_failure=True
            ):
                stop_reason = _repeated_stop_reason
                break
        # 6) 成功 / 收敛 / 轮满
        if exec_log.get("ok"):
            ok = True
            # repeated_* means consecutive failures; a success resets that state.
            last_sig = None
            last_inf = False
            _note_adaptive_stop(f"execution_ok@round{t}")
            if should_break_after_round(
                termination_policy, execution_ok=True, llm_stop=False, repeated_failure=False
            ):
                stop_reason = f"execution_ok@round{t}"
                break
        if _llm_stop:
            ok = True
            _note_adaptive_stop(f"llm_judged_stable@round{t}: {prop.get('reason', '')[:80]}")
            if should_break_after_round(
                termination_policy, execution_ok=False, llm_stop=True, repeated_failure=False
            ):
                stop_reason = f"llm_judged_stable@round{t}: {prop.get('reason', '')[:80]}"
                break
        if t == eepi_rounds:
            stop_reason = f"rounds_exhausted@{t}"

    # force/exact 继续到末轮后，最终状态必须反映末轮；若末轮失败则显式保留
    # 在线 objective/结构有效性选出的 best-so-far，避免“早轮成功=最终成功”的误报。
    final_selection = "raw_last"
    ok = bool(last_exec_ok or last_llm_stop)
    if not ok and best_code:
        code_path = code_dir / f"id_{q_id}.py"
        code_path.write_text(best_code, encoding="utf-8")
        common.append_log(method_dir, q_id, f"[eepi] P1: 未成功，保留 best@r{best_round} 为最终候选")
        stop_reason = f"{stop_reason}_best_retained@r{best_round}" if stop_reason else f"best_retained@r{best_round}"
        ok = True
        final_selection = "best_so_far"
    # EEPI 阶段结束：保存最终规格 + predict 条目（Q5：最终轮代码）
    common.save_json(method_dir / "spec" / f"id_{q_id}_spec.json", {
        "question": question,
        "final_spec": spec,
        "ok": ok,
        "stop_reason": stop_reason,
        "final_round": t,  # 实际结束轮（含 early_to_macs 提前转）
        "variant": variant,
        "termination_policy": termination_policy,
        "adaptive_stop_round": adaptive_stop_round,
        "adaptive_stop_reason": adaptive_stop_reason,
        "rounds": round_records,
        "objective_sense": objective_sense,
        "final_selection": final_selection
    })
    return {
        "question_id": q_id,
        "question": question,
        "code_path": f"code/id_{q_id}.py",
        "ok": ok,
        "stop_reason": stop_reason,
        "final_round": t,  # 迭代统计：EEPI 实际使用轮次（含提前终止）
        "final_spec": spec,
        "variant": variant,
        "termination_policy": termination_policy,
        "adaptive_stop_round": adaptive_stop_round,
        "adaptive_stop_reason": adaptive_stop_reason,
        "rounds": round_records,
        "objective_sense": objective_sense,
        "final_selection": final_selection
    }


def eepi_process_one(task: Dict[str, Any], client: LLMClient, run: RunConfig,
                rule: str, method_dir: Path, base_url: str,
                eepi_rounds: int, early_stop: bool,
                variant: str = "full",
                termination_policy: str = "adaptive") -> Dict[str, Any]:
    """单任务 EEPI 流程（外层）。写唯一终态并返回 predict 条目。"""
    import time as _t
    q_id = str(task["question_id"])
    t0 = _t.time()
    method = f"eepi_r{eepi_rounds}"
    state = "finished_with_code"
    error: Optional[str] = None
    stop_reason = ""
    result: Dict[str, Any] = {}
    try:
        result = _eepi_process_one_inner(
            task, client, run, rule, method_dir, base_url, eepi_rounds, early_stop,
            variant=variant, termination_policy=termination_policy,
        ) or {}
        stop_reason = result.get("stop_reason", "") or ""
        if not (method_dir / "code" / f"id_{q_id}.py").exists():
            state = "no_final_code"
    except CodeProcessBudgetExceeded as e:
        state = "budget_exceeded"
        error = str(e)
        result = {"question_id": q_id, "ok": False, "error": str(e)}
    except EmergencyBudgetExceeded as e:
        state = "budget_exceeded"
        error = str(e)
        result = {"question_id": q_id, "ok": False, "error": str(e)}
    except Exception as e:  # noqa: BLE001
        state = "worker_exception"
        error = repr(e)
        result = {"question_id": q_id, "ok": False, "error": repr(e)}
    finally:
        # 任务结束后读取实时计数（一题一进程模式下等价单任务口径）
        requests, total_tokens, usage_missing = common.client_metrics(client)
        _extra = {
            "eepi_rounds_used": (result or {}).get("final_round"),
            "eepi_variant": normalize_variant(variant),
            "eepi_termination": normalize_termination_policy(termination_policy),
            "adaptive_stop_round": (result or {}).get("adaptive_stop_round"),
            "adaptive_stop_reason": (result or {}).get("adaptive_stop_reason", ""),
            "objective_sense": (result or {}).get("objective_sense"),
            "final_selection": (result or {}).get("final_selection", "raw_last"),
        }
        common.write_status(
            method_dir, q_id, method=method, state=state,
            code_path=f"code/id_{q_id}.py" if state == "finished_with_code" else None,
            stop_reason=stop_reason, error=error,
            requests=requests, total_tokens=total_tokens,
            code_processes=common.code_process_count(),
            wall_seconds=_t.time() - t0, seed=common.diag_seed_from_env(),
            extra=_extra,
        )
    if state in ("finished_with_code", "no_final_code") and usage_missing > 0:
        common.write_status(
            method_dir, q_id, method=method, state="usage_missing",
            code_path=None, stop_reason=stop_reason, error="provider usage missing",
            requests=requests, total_tokens=total_tokens,
            code_processes=common.code_process_count(),
            wall_seconds=_t.time() - t0, seed=common.diag_seed_from_env(),
            extra=_extra,
        )
    return result


def _full_rewrite(client: LLMClient, run: RunConfig, state, spec: Dict[str, Any],
                  prev_code: str, rule: str) -> str:
    """EEPI fallback：解析失败/无代码时，基于规格全量重写（LLMClient 直接调用，无 MA 角色）。"""
    system_prompt = (
        "你是环境感知建模器（EEPI 单智能体）。根据结构化规格生成完整可执行代码。"
        "使用 Python + Pyomo + SCIP，保持 generated_plan 输出格式。代码用 ```python ... ``` 包裹。"
    )
    user_content = (
        f"规则:\n{rule}\n\n"
        + (f"建模结构固定规则（必须遵守）:\n{_MODELING_RULES}\n\n" if _MODELING_RULES else "")
        + f"结构化规格:\n{json.dumps(spec, ensure_ascii=False)}\n\n"
        + f"上一轮代码（参考结构）:\n{prev_code[:3000]}\n\n"
        + "请生成完整代码。"
    )
    try:
        raw = client.complete(
            [{"role": "system", "content": system_prompt},
             {"role": "user", "content": user_content}],
            agent="EEPI", step="REWRITE",
        )
        return clean_model_output_to_code(raw)
    except Exception:
        return prev_code


# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# P-3（2026-08-07）：题目点名实体 → 建模约束（ECR 提升；复用 env_state，无新增 LLM 调用）
# ---------------------------------------------------------------------------
def _extract_p3_constraints(env_state: Dict[str, Any]) -> Dict[str, Any]:
    """从 env_state 提取题目点名实体约束：
    - required_attractions：目的地城市已匹配 id 的点名景点（mentioned_entities[dest].attractions）
    - required_restaurants：目的地城市已匹配 id 的点名餐厅（mentioned_entities[dest].restaurants）
    - min_rating：requirements.min_rating（酒店/景点评分下限，若有）
    2026-08-09（用户）：点名餐厅也须提取（id_12 闽南大院此前被丢弃）。
    """
    out: Dict[str, Any] = {}
    me = (env_state or {}).get("mentioned_entities") or {}
    req = (env_state or {}).get("requirements") or {}
    dest = (env_state or {}).get("destination_city") or ""
    dest_ents = me.get(dest) or {}
    attrs = [a for a in (dest_ents.get("attractions") or []) if isinstance(a, dict) and a.get("id")]
    rests = [r for r in (dest_ents.get("restaurants") or []) if isinstance(r, dict) and r.get("id")]
    if attrs:
        out["required_attractions"] = [{"id": a["id"], "name": a.get("name", "")} for a in attrs]
    if rests:
        out["required_restaurants"] = [{"id": r["id"], "name": r.get("name", "")} for r in rests]
    if req.get("min_rating") is not None:
        out["min_rating"] = req["min_rating"]
    return out


def _build_p3_prompt_text(p3: Dict[str, Any]) -> str:
    """通用实体完整性规则，避免把某个题目的实体写入 Prompt。"""
    return (
        "\n【题目要求落实（通用规则，适用于所有题目）】\n"
        "1) 题目点名要求安排的景点/餐厅等实体，必须体现在行程中（硬约束，不得省略）；\n"
        "2) 优先使用环境数据中已解析的实体 ID 建立约束；若只有名称，先在公开 POI 数据中确定 ID，再建立约束。\n"
        "3) 禁止使用可能产生空生成器的关键词过滤约束（如 sum(x for x in items if name in ... )）。\n"
        "   对 ID 集合使用全索引和 0/1 系数，避免空集导致 Python 布尔值或错误 infeasible：\n"
        "```python\n"
        "required_ids = set(required_entity_ids)\n"
        "model.required_entity = pyo.Constraint(rule=lambda m: sum(\n"
        "    m.select_attr[d, a] * (1 if a in required_ids else 0)\n"
        "    for d in m.days for a in m.attractions\n"
        ") >= 1)\n"
        "```\n"
        "4) 餐厅实体使用同样的 ID 约束；评分下限、预算、天数、人数和交通偏好等明确要求必须满足。\n"
        "5) 不得臆造题目未提到的实体或约束，也不得为了迎合某个题目做特判。\n"
    )

def _load_p3_env(method_dir: Path, q_id: str) -> Dict[str, Any]:
    """从同 run 的 eepi_r*/spec/id_{qid}_env.json 加载 env_state（无则返回空）。"""
    try:
        import glob as _g
        cands = _g.glob(str(method_dir.parent / f"eepi_r*/spec/id_{q_id}_env.json"))
        if cands:
            import json as _json
            return _json.load(open(sorted(cands)[-1], encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    return {}


def _inject_missing_entity_constraints(code: str, constraints_dict: Dict[str, Any]) -> str:
    """Deterministic safeguard for explicit entities required by the current task.

    After generation, check whether the candidate contains the required entity
    conditions and add a minimal fallback before ``return model`` when needed.
    This uses only parsed task/API data and does not read external examples.
    """
    if not code or not constraints_dict:
        return code
    attrs = constraints_dict.get("_p3_required_attractions") or []
    rests = constraints_dict.get("_p3_required_restaurants") or []
    missing_attrs = [e for e in attrs if e.get("name") and e["name"] not in code]
    missing_rests = [e for e in rests if e.get("name") and e["name"] not in code]
    if not missing_attrs and not missing_rests:
        return code  # 已含全部点名实体（代码或已有约束）
    # 定位 build_model 的 return model
    bm_start = code.find("def build_model")
    if bm_start < 0:
        return code
    import re as _re
    _rm = _re.search(r"^[ \t]*return model[ \t]*$", code[bm_start:], _re.MULTILINE)
    ret_idx = (bm_start + _rm.start()) if _rm else -1
    if ret_idx < 0:
        _rm2 = _re.search(r"^[ \t]*return m[ \t]*$", code[bm_start:], _re.MULTILINE)
        ret_idx = (bm_start + _rm2.start()) if _rm2 else -1
    if ret_idx < 0:
        return code
    # 插入约束（在 return 前，缩进与 return 所在行一致）
    # 把 ret_idx 移到 return 行行首（含缩进），注入块插在行首之前
    line_start = code.rfind("\n", 0, ret_idx) + 1
    indent = code[line_start:ret_idx]  # 如 "    "
    if not indent.strip():
        indent = "    "
    inject_lines: List[str] = []
    n_attr = 1
    for e in missing_attrs:
        nm = e["name"]
        inject_lines.append(f"{indent}model.req_attr_inj_{n_attr} = pyo.Constraint(")
        inject_lines.append(f"{indent}    rule=lambda m: sum(")
        inject_lines.append(f"{indent}        m.select_attr[d, a] for a in m.attractions for d in m.days")
        inject_lines.append(f"{indent}        if {nm!r} in m.attr_data[a]['name']")
        inject_lines.append(f"{indent}    ) >= 1")
        inject_lines.append(f"{indent})")
        n_attr += 1
    n_rest = 1
    for e in missing_rests:
        nm = e["name"]
        inject_lines.append(f"{indent}model.req_rest_inj_{n_rest} = pyo.Constraint(")
        inject_lines.append(f"{indent}    rule=lambda m: sum(")
        inject_lines.append(f"{indent}        m.select_rest[d, r] for r in m.restaurants for d in m.days")
        inject_lines.append(f"{indent}        if {nm!r} in m.rest_data[r].get('name', '') or {nm!r} in m.rest_data[r].get('recommended_food', '')")
        inject_lines.append(f"{indent}    ) >= 1")
        inject_lines.append(f"{indent})")
        n_rest += 1
    inject_block = "\n".join(inject_lines) + "\n"
    # 插入位置 = return 行行首（line_start），保留 return 行的缩进
    new_code = code[:line_start] + inject_block + code[line_start:]
    return new_code


def _inject_missing_entity_constraints_with_trace(code: str, constraints_dict: Dict[str, Any],
                                                   _code_injected: Dict[str, List[str]]) -> str:
    """包装 _inject_missing_entity_constraints：审查#3 记录实际注入的实体名到 _code_injected。

    通过注入前后代码 diff 判定哪些点名实体名被安全网实际写进 build_model()，
    供 _p3_source.code_injection 溯源（env_state / cpa_name_match / code_injection 三通道之一）。
    """
    before = code
    after = _inject_missing_entity_constraints(code, constraints_dict)
    if after != before:
        for kind in ("attractions", "restaurants"):
            for e in (constraints_dict.get(f"_p3_required_{kind}") or []):
                nm = e.get("name", "")
                marker = f"if {nm!r} in "
                if nm and marker in after and marker not in before and nm not in _code_injected[kind]:
                    _code_injected[kind].append(nm)
    return after


def _check_plan_named_entities(plan_json, method_dir: Path, q_id: str,
                               env_state: Optional[Dict[str, Any]] = None) -> List[str]:
    """检查 plan 是否包含题目点名实体（P-3 约束满足检查）。

    从 env_state（mentioned_entities）取点名景点+点名餐厅 id，与 plan 的 daily_plans 景点/餐厅 id 比对。
    返回缺失的点名实体名列表（空 = 全部满足）。
    审查#1（2026-08）：env_state 显式传入时直接使用（MACS-only 冻结 env），
    否则回退到同 run 的 eepi_r*/spec 搜索（旧路径）。
    """
    if not plan_json or not isinstance(plan_json, dict):
        return []
    env = env_state if env_state is not None else _load_p3_env(method_dir, q_id)
    me = (env or {}).get("mentioned_entities") or {}
    dest = (env or {}).get("destination_city") or ""
    dest_ents = me.get(dest) or {}
    named_attrs = [a for a in (dest_ents.get("attractions") or []) if isinstance(a, dict) and a.get("id")]
    named_rests = [r for r in (dest_ents.get("restaurants") or []) if isinstance(r, dict) and r.get("id")]
    named = [("attr", a) for a in named_attrs] + [("rest", r) for r in named_rests]
    if not named:
        return []
    # plan 选中景点 id / 餐厅 id
    plan_attr_ids = set()
    plan_rest_ids = set()
    for d in plan_json.get("daily_plans", []) or []:
        a = d.get("attractions")
        if isinstance(a, dict) and a.get("id"):
            plan_attr_ids.add(a["id"])
        elif isinstance(a, list):
            for x in a:
                if isinstance(x, dict) and x.get("id"):
                    plan_attr_ids.add(x["id"])
        for r in d.get("restaurants", []) or []:
            rid = None
            if isinstance(r, dict):
                if isinstance(r.get("restaurant"), dict):
                    rid = r["restaurant"].get("id")
                else:
                    rid = r.get("id")
            if rid:
                plan_rest_ids.add(rid)
    missing = []
    for kind, e in named:
        if kind == "attr" and e["id"] not in plan_attr_ids:
            missing.append(e.get("name", e["id"]))
        elif kind == "rest" and e["id"] not in plan_rest_ids:
            missing.append(e.get("name", e["id"]))
    return missing


def _match_cpa_entities(base_url: str, env_state: Dict[str, Any],
                        attr_names: List[str], rest_names: List[str]) -> Dict[str, Any]:
    """CPA 点名实体名 → POI ID 匹配（本地，不额外调 LLM）。

    env_state 的 mentioned_entities 只覆盖 parse_requirements 正则提取到的实体；
    CPA（LLM）能识别"行程安排鼓浪屿、南普陀寺"这类无关键词的句子。
    这里把 CPA 的实体名对目的地 POI 做按名匹配，回填 P-3 的 required 列表。
    去重：与已有 required 列表按 id 去重。
    """
    out: Dict[str, Any] = {"attractions": [], "restaurants": []}
    dest = (env_state or {}).get("destination_city") or ""
    if not dest or not base_url:
        return out
    try:
        poi = fetch_poi_data(base_url, dest, timeout=10)
        if poi.get("error"):
            return out
    except Exception:  # noqa: BLE001
        return out
    existing = {(e.get("id"), k) for k in ("attractions", "restaurants")
                for e in ((env_state or {}).get("mentioned_entities", {}).get(dest, {}).get(k, []) or [])
                if isinstance(e, dict) and e.get("id")}
    names = [(n, "attractions") for n in attr_names] + [(n, "restaurants") for n in rest_names]
    for name, cat in names:
        if not name or len(name) < 2:
            continue
        found = False
        for ent in poi.get(cat, []) or []:
            ename = ent.get("name", "")
            if _name_match(name, ename):
                eid = ent.get("id")
                if eid and (eid, cat) not in existing:
                    out[cat].append({"id": eid, "name": ename})
                    existing.add((eid, cat))
                found = True
                break
    return out


# ---------------------------------------------------------------------------
# MACS 细粒度消融变体配置（research/macs-ablation/design.md §3，已冻结）
# ---------------------------------------------------------------------------
# 新 variant 名称（--ablation / --variant 共用）
NEW_MACS_VARIANTS = (
    "cpa_no_implicit", "cpa_entity_only", "no_structured_messages",
    "oa_no_advice", "shared_system_prompt", "p3_off",
    # 2026-08-14 二次消融：堆叠（复合）消融 + 更强变体定义
    "minimal_macs", "no_cpa_no_entities", "unstructured_shared_prompt", "shared_full",
    "no_p3_no_oa", "no_execution_feedback",
    "shared_full_k1", "shared_full_k3",
    "minimal_macs_no_execution_feedback",
)


@dataclass
class _MacsVariantConfig:
    """MACS 单因素消融配置。

    parse_mode: full | no_implicit | entity_only
    message_mode: structured | unstructured
    advice_mode: full | no_advice
    prompt_mode: role | shared
    p3_off: 关闭 env_state P3/实体安全网、_inject_missing_entity_constraints、named entity check
    no_cpa / no_ea / no_oa: 旧 ablation（第二层更强对照）
    """

    variant: str = "none"
    parse_mode: str = "full"
    message_mode: str = "structured"
    advice_mode: str = "full"
    prompt_mode: str = "role"
    p3_off: bool = False
    no_cpa: bool = False
    no_ea: bool = False
    no_oa: bool = False
    strip_contracts: bool = False  # shared_full：连 user 侧角色输出协议也去掉（完全同 Prompt）
    no_execution_feedback: bool = False  # 隐藏详细 EA 反馈；保留系统级成功停止
    disable_p2: bool = False  # 禁止基于 EA 结果的确定性放宽与候选重建
    disable_best_code: bool = False  # shared_full 固定调用次数，不回退历史最优代码
    shared_iterations: int = 0  # 统一通用 Agent 的固定调用次数
    generic_agent: bool = False  # 不使用 CPA/MA/OA 角色，使用统一 Agent
    def modes(self) -> Dict[str, Any]:
        return {
            "parse_mode": self.parse_mode,
            "message_mode": self.message_mode,
            "advice_mode": self.advice_mode,
            "prompt_mode": self.prompt_mode,
            "p3_off": self.p3_off,
            "no_cpa": self.no_cpa,
            "no_ea": self.no_ea,
            "no_oa": self.no_oa,
            "strip_contracts": self.strip_contracts,
            "no_execution_feedback": self.no_execution_feedback,
            "disable_p2": self.disable_p2,
            "disable_best_code": self.disable_best_code,
            "final_candidate_policy": (
                "last_current_code" if self.disable_best_code
                else "best_code_fallback_or_current"
            ),
            "shared_iterations": self.shared_iterations,
            "generic_agent": self.generic_agent,
        }


def _resolve_macs_variant(ablation: str, variant: str = "none") -> _MacsVariantConfig:
    """把旧 ablation / 新 variant 解析为单因素配置。

    旧 ablation（none/no_cpa/no_ea/no_oa）保持兼容；
    新变体名可经 --ablation 或 --variant 传入（默认 none=完整 MACS）。
    """
    v = (variant or "none").strip()
    # 审查#10（2026-08）：variant 名如实记录——旧 no_cpa/no_ea/no_oa 与新变体名均写进
    # final.json 的 variant 字段，不再统一记成 none；full_macs 是 none 的显式别名（语义不变）。
    if v == "none" and ablation and ablation != "none":
        v = ablation
    cfg = _MacsVariantConfig(variant=v)
    if ablation == "no_cpa" or v == "no_cpa":
        cfg.no_cpa = True
    elif ablation == "no_ea" or v == "no_ea":
        cfg.no_ea = True
    elif ablation == "no_oa" or v == "no_oa":
        cfg.no_oa = True
    if v == "cpa_no_implicit":
        cfg.parse_mode = "no_implicit"
    elif v == "cpa_entity_only":
        cfg.parse_mode = "entity_only"
    elif v == "no_structured_messages":
        cfg.message_mode = "unstructured"
    elif v == "oa_no_advice":
        cfg.advice_mode = "no_advice"
    elif v == "shared_system_prompt":
        cfg.prompt_mode = "shared"
    elif v == "p3_off":
        cfg.p3_off = True
    elif v == "minimal_macs":
        # 复合消融：移除全部核心机制（CPA + 实体安全网 + OA），只留 MA+EA
        cfg.no_cpa = True
        cfg.p3_off = True
        cfg.no_oa = True
    elif v == "no_cpa_no_entities":
        # 复合消融：移除 CPA + 实体安全网，保留 OA
        cfg.no_cpa = True
        cfg.p3_off = True
    elif v == "unstructured_shared_prompt":
        # 复合消融：无结构化消息 + 共享角色 Prompt
        cfg.message_mode = "unstructured"
        cfg.prompt_mode = "shared"
    elif v in ("shared_full", "shared_full_k1", "shared_full_k3"):
        # 新 shared_full：统一通用 Agent、P3/P2/best-code 均关闭；旧结果不复用。
        cfg.prompt_mode = "shared"
        cfg.strip_contracts = True
        cfg.p3_off = True
        cfg.no_cpa = True
        cfg.no_oa = True
        cfg.shared_iterations = 1 if v == "shared_full_k1" else 3
        cfg.disable_p2 = True
        cfg.disable_best_code = True
        cfg.generic_agent = True
    elif v == "no_p3_no_oa":
        # 复合消融：同时移除 P3 实体安全网与 OA，保留 CPA/MA/EA/P2。
        cfg.p3_off = True
        cfg.no_oa = True
    elif v == "no_execution_feedback":
        # EA 仍执行；详细结果不进入 LLM，且关闭结果驱动的 P2 适配。
        cfg.no_execution_feedback = True
        cfg.disable_p2 = True
    elif v == "minimal_macs_no_execution_feedback":
        # 复合消融：minimal_macs 再隐藏 EA 详细反馈；仅保留 MA 修复与 EA 成功停止。
        cfg.no_cpa = True
        cfg.p3_off = True
        cfg.no_oa = True
        cfg.no_execution_feedback = True
        cfg.disable_p2 = True
        # 禁止基于 EA objective/plan 的历史候选回退，避免执行反馈隐式影响最终候选。
        cfg.disable_best_code = True
    elif v not in ("none", "full_macs", "no_cpa", "no_ea", "no_oa"):
        raise ValueError(
            f"未知 MACS 消融/variant: {v!r}（可选 none/no_cpa/no_ea/no_oa/"
            + "/".join(NEW_MACS_VARIANTS) + "）")
    return cfg

_EXECUTION_FEEDBACK_WITHHELD = (
    "执行反馈已隐藏：LLM 不可见本轮 EA 的 stdout、stderr、solver 状态、objective 或 plan 问题。"
)

# Keep one module-level marker so tests and manifests can identify the boundary.

def _execution_feedback_for_agent(result: Dict[str, Any], exec_log: Dict[str, Any], *, hidden: bool = False) -> str:
    """Build the EA feedback visible to an LLM agent, optionally hiding details."""
    if hidden:
        return _EXECUTION_FEEDBACK_WITHHELD
    parts = [
        result.get("stdout") or "",
        result.get("stderr") or "",
        result.get("feedback") or "",
        json.dumps(exec_log, ensure_ascii=False),
    ]
    return "\n".join(part for part in parts if part)


def _resolve_p3_min_rating(parse_mode: str, cpa_rating: Optional[float], env_rating: Optional[float]) -> Optional[float]:
    """选择 P-3 评分来源；no_implicit 禁止 CPA 推断值进入硬约束。"""
    if parse_mode == "no_implicit":
        return env_rating
    return cpa_rating if cpa_rating is not None else env_rating


def _build_unstructured_constraints_text(constraints_obj, constraints_dict: Dict[str, Any]) -> str:
    """no_structured_messages：把 CPA 约束内容组装为自由文本（env_state 实体信息并入）。
    结构化字段仍照常用于 P-3/EA；仅注入 MA 的消息内容改为自由文本。
    """
    parts: List[str] = []
    msg = getattr(constraints_obj, "message_text", "") or ""
    if msg.strip():
        parts.append(msg.strip())
    req_attrs = constraints_dict.get("_p3_required_attractions") or []
    req_rests = constraints_dict.get("_p3_required_restaurants") or []
    if req_attrs:
        parts.append("题目点名景点（必须包含）：" + "、".join(e.get("name", "") for e in req_attrs))
    if req_rests:
        parts.append("题目点名餐厅（必须包含）：" + "、".join(e.get("name", "") for e in req_rests))
    min_rating = constraints_dict.get("_p3_min_rating")
    if min_rating is not None:
        parts.append(f"评分下限：{min_rating}")
    return "\n".join(parts)



def _run_shared_full_iterations(task: Dict[str, Any], client: LLMClient, run: RunConfig,
                                rule: str, method_dir: Path, eepi_result: Dict[str, Any],
                                initial_code: str, cfg: _MacsVariantConfig) -> Dict[str, Any]:
    """Run the role-free shared Agent for exactly K Agent→EA iterations."""
    from ..agents.shared import SharedIterationAgent

    q_id = str(task["question_id"])
    code_dir = method_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    total = cfg.shared_iterations
    current_code = initial_code or _read_final_code(eepi_result, method_dir, q_id)
    rule_full = rule + (f"\n\n# 建模结构固定规则\n{_MODELING_RULES}" if _MODELING_RULES else "")
    agent = SharedIterationAgent(client, run)
    feedback = "这是第一次迭代，尚无前一轮执行反馈。"
    last_result: Dict[str, Any] = {}
    last_exec_log: Dict[str, Any] = {}

    for iteration in range(1, total + 1):
        # K=1/K=3 都必须先调用通用 Agent，再执行其输出。
        input_feedback = feedback
        current_code = agent.generate(
            question=task["question"],
            rule_text=rule_full,
            current_code=current_code,
            execution_feedback=input_feedback,
            iteration=iteration,
            total_iterations=total,
        )
        code_path = code_dir / f"id_{q_id}.py"
        code_path.write_text(current_code, encoding="utf-8")
        common.save_intermediate(method_dir, q_id, f"macs_q{iteration}", current_code)
        common.append_log(method_dir, q_id, f"[shared_full] iteration {iteration}/{total}: code written")
        result = common.run_code(str(code_path), timeout=run.ea_timeout)
        exec_log = common.parse_exec_log(result)
        last_result = result
        last_exec_log = exec_log
        feedback = _execution_feedback_for_agent(result, exec_log)
        common.append_trace(method_dir, q_id, {
            "round": iteration,
            "code": current_code,
            "exec_log": exec_log,
            "input_feedback": input_feedback,
            "stop": iteration == total,
        })

    common.save_json(method_dir / "spec" / f"id_{q_id}_constraints.json", {
        "variant": cfg.variant,
        "source": "shared_full",
        "p3_off": True,
        "constraints": [],
    })
    ok = bool(last_result.get("ok"))
    state = "execution_ok" if ok else "rounds_exhausted"
    stop_reason = f"shared_full_k{total}_{state}@q{total}"
    common.save_json(method_dir / "spec" / f"id_{q_id}_final.json", {
        "eepi_spec": (eepi_result or {}).get("final_spec") or {},
        "constraints": [],
        "ok": ok,
        "stop_reason": stop_reason,
        "variant": cfg.variant,
        **cfg.modes(),
        "termination": {"state": "ok" if ok else "failed", "stop_reason": stop_reason},
        "p3_source": {"disabled": "variant"},
        "last_exec_log": last_exec_log,
    })
    return {
        "question_id": q_id,
        "question": task["question"],
        "code_path": f"code/id_{q_id}.py",
        "ok": ok,
        "stop_reason": stop_reason,
        "final_round": total,
        "variant": cfg.variant,
    }


def _macs_process_one_inner(task: Dict[str, Any], client: LLMClient, run: RunConfig,
                     rule: str, method_dir: Path, base_url: str,
                     eepi_result: Dict[str, Any],
                     ablation: str, initial_code: str = "",
                     variant: str = "none",
                     frozen_env: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """单任务 MACS 流程（内层）：CPA → MA → EA → OA 迭代（输入 EEPI 的 I_T 与最终代码）。

    ablation: no_cpa=跳过 CPA；no_ea=不执行验证（无反馈迭代）；no_oa=无调整信号（旧消融）。
    variant: 细粒度消融变体（cpa_no_implicit/cpa_entity_only/no_structured_messages/
             oa_no_advice/shared_system_prompt/p3_off；none/full_macs=完整 MACS）。
    initial_code: 显式传入 EEPI 最终代码（macs-only 复用旧 EEPI 结果时用）；
                 为空时从 method_dir.parent 的 eepi_r*/code 读取。
    frozen_env: 审查#1（2026-08）——MACS-only 复用的冻结 EEPI env_state；
               非 None 时直接使用（不依赖新 macs 目录下的 eepi_r* 搜索）；
               旧调用（非 macs-only）不传时保持原 _load_p3_env 搜索行为。
    """
    cfg = _resolve_macs_variant(ablation, variant)
    if cfg.generic_agent:
        return _run_shared_full_iterations(
            task, client, run, rule, method_dir, eepi_result, initial_code, cfg
        )
    from ..agents.cpa import ConstraintParsingAgent
    from ..agents.ma import ModelingAgent
    from ..agents.oa import OptimizationAgent, OptimizationGuidance

    q_id = str(task["question_id"])
    question = task["question"]
    code_dir = method_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)

    # 只在 mode 非默认时才传 kwargs：旧 Stub（仅接受 client, run）保持兼容
    cpa_kwargs: Dict[str, str] = {}
    if cfg.parse_mode != "full":
        cpa_kwargs["parse_mode"] = cfg.parse_mode
    if cfg.message_mode != "structured":
        cpa_kwargs["message_mode"] = cfg.message_mode
    if cfg.prompt_mode != "role":
        cpa_kwargs["prompt_mode"] = cfg.prompt_mode
    if cfg.strip_contracts:
        cpa_kwargs["strip_contracts"] = True
    cpa = None if cfg.no_cpa else ConstraintParsingAgent(client, run, **cpa_kwargs)

    ma_kwargs: Dict[str, str] = {}
    if cfg.prompt_mode != "role":
        ma_kwargs["prompt_mode"] = cfg.prompt_mode
    if cfg.strip_contracts:
        ma_kwargs["strip_contracts"] = True
    ma = ModelingAgent(client, run, **ma_kwargs)

    oa = None
    if not cfg.no_oa:
        oa_kwargs: Dict[str, str] = {}
        if cfg.advice_mode != "full":
            oa_kwargs["advice_mode"] = cfg.advice_mode
        if cfg.message_mode != "structured":
            oa_kwargs["message_mode"] = cfg.message_mode
        if cfg.prompt_mode != "role":
            oa_kwargs["prompt_mode"] = cfg.prompt_mode
        if cfg.strip_contracts:
            oa_kwargs["strip_contracts"] = True
        oa = OptimizationAgent(client, run, rules_text=rule, **oa_kwargs)

    eepi_spec = (eepi_result or {}).get("final_spec") or {}  # EEPI 输出的稳定规格 I_T
    if not initial_code:
        initial_code = _read_final_code(eepi_result, method_dir, q_id)
    rule_full = rule + (f"\n\n# 建模结构固定规则\n{_MODELING_RULES}" if _MODELING_RULES else "")

    # 1) CPA：读 I_T，隐式约束 → 数学边界（hard/soft 分层）
    if cfg.no_cpa:
        constraints_obj = _fallback_constraints(eepi_spec, question)
        print(f"  [MACS-{q_id}] no_cpa：跳过 CPA，直接使用 EEPI 规格约束")
    else:
        constraints_obj = cpa.parse(question, rule)

    _raw_constraints_dict = dict(constraints_obj.__dict__)
    # 默认/旧消融保持 HEAD 的 MA 约束 payload：新增的消融元数据字段不得改变基线 prompt。
    if cfg.variant in ("none", "full_macs", "no_cpa", "no_ea", "no_oa"):
        _legacy_keys = ("constraints", "objective", "entities", "hard_constraints",
                        "soft_preferences", "assumptions", "raw_response",
                        "restaurant_cuisine", "attraction_preferences",
                        "hotel_rating", "budget_mode")
        constraints_dict = {k: _raw_constraints_dict.get(k) for k in _legacy_keys}
    else:
        constraints_dict = _raw_constraints_dict
    # 审查#1（2026-08）：frozen_env 非 None（MACS-only）时直接使用冻结 env_state；
    # 旧调用（完整 EEPI+MACS）不传时保持原 _load_p3_env 搜索行为（method_dir.parent 的 eepi_r*）
    _env = frozen_env if frozen_env is not None else _load_p3_env(method_dir, q_id)
    _p3_source: Dict[str, Any] = {}  # 审查#3：P3 字段来源（env_state / cpa / code_injection）
    _code_injected: Dict[str, List[str]] = {"attractions": [], "restaurants": []}
    if not cfg.p3_off:
        # P-3（2026-08-07）：题目点名实体 → 建模约束
        # 数据源：优先 CPA 抽取（食物类型/菜系/推荐菜、评分——覆盖广），env_state（点名景点 id）兜底
        _p3_env = _extract_p3_constraints(_env)   # 仅 env_state 通道（确定性实体/评分）
        _p3 = dict(_p3_env)
        _cpa_rating = getattr(constraints_obj, "hotel_rating", None)
        _effective_rating = _resolve_p3_min_rating(
            cfg.parse_mode, _cpa_rating, _p3_env.get("min_rating")
        )
        if _effective_rating is not None:
            _p3["min_rating"] = _effective_rating
        # 2026-08-09：CPA 点名实体名称并入 p3（供 constraints JSON 记录；prompt 文本保持通用）
        _cpa_attr_names = [str(x) for x in getattr(constraints_obj, "attraction_preferences", []) or []]
        _cpa_rest_names = [str(x) for x in getattr(constraints_obj, "restaurant_preferences", []) or []]
        _p3["attraction_names"] = _cpa_attr_names
        # 1b（2026-08-09）：CPA 点名实体名 → POI ID 匹配，回填 required_attractions/required_restaurants
        # （解决 env_state 正则漏解析（如"行程安排"无关键词）导致的 P-3 实体为空）
        _matched = _match_cpa_entities(base_url, _env, _cpa_attr_names, _cpa_rest_names)
        if _matched:
            _p3["required_attractions"] = _p3.get("required_attractions", []) + _matched.get("attractions", [])
            _p3["required_restaurants"] = _p3.get("required_restaurants", []) + _matched.get("restaurants", [])
        # 审查#3（2026-08）：P3 字段来源标注（env_state / cpa_name_match / cpa），随 constraints.json 落盘
        _env_attr_ids = {e["id"] for e in (_p3_env.get("required_attractions") or []) if e.get("id")}
        _env_rest_ids = {e["id"] for e in (_p3_env.get("required_restaurants") or []) if e.get("id")}
        _p3_source = {
            "required_attractions": [
                {"id": e.get("id"), "name": e.get("name", ""),
                 "source": "env_state" if e.get("id") in _env_attr_ids else "cpa_name_match"}
                for e in (_p3.get("required_attractions") or [])
            ],
            "required_restaurants": [
                {"id": e.get("id"), "name": e.get("name", ""),
                 "source": "env_state" if e.get("id") in _env_rest_ids else "cpa_name_match"}
                for e in (_p3.get("required_restaurants") or [])
            ],
            "min_rating": ("cpa" if _cpa_rating is not None
                            and _effective_rating == _cpa_rating
                            and cfg.parse_mode != "no_implicit"
                            else ("env_state" if _effective_rating is not None else None)),
            "code_injection": _code_injected,
        }
        _p3_text = _build_p3_prompt_text(_p3)
        if _p3_text:
            rule_full = rule_full + _p3_text
            constraints_dict["_p3_required_attractions"] = _p3.get("required_attractions", [])
            constraints_dict["_p3_required_restaurants"] = _p3.get("required_restaurants", [])
            constraints_dict["_p3_min_rating"] = _p3.get("min_rating")

            common.append_log(method_dir, q_id, f"[macs] P-3: 注入题目点名实体约束 {_p3_text[:120]}")
    # provenance 仅用于 constraints/final 落盘；不注入 MA/OA prompt，避免改变默认路径消息。
    _prompt_constraints_dict = dict(constraints_dict)
    constraints_dict["_p3_source"] = _p3_source
    common.save_json(method_dir / "spec" / f"id_{q_id}_constraints.json", constraints_dict)

    # no_structured_messages：CPA→MA 的约束内容改自由文本（内部结构化字段照常用于 P-3/EA）
    _constraints_text = _build_unstructured_constraints_text(constraints_obj, constraints_dict) \
        if cfg.message_mode == "unstructured" else ""

    # 2) MA 首次建模（以 EEPI 最终代码为起点 + CPA 约束）
    if initial_code:
        current_code = initial_code  # 从 EEPI 代码继续优化
        # 第三层（2026-08-09）：EEPI 起点代码也注入点名约束（EEPI 生成的代码通常不含）
        if not cfg.p3_off:
            current_code = _inject_missing_entity_constraints_with_trace(
                current_code, constraints_dict, _code_injected)
            print(f"  [MACS-{q_id}] 以 EEPI 最终代码为起点优化（已注入点名实体约束）")
        else:
            print(f"  [MACS-{q_id}] 以 EEPI 最终代码为起点优化（p3_off：不注入点名实体约束）")
    else:
        current_code = ma.generate(question, rule_full, _prompt_constraints_dict,
                                   current_code="", constraints_text=_constraints_text)
    # 第三层（2026-08-09）：代码后处理安全网——MA 忽略 P-3 时自动注入点名约束
    if current_code and not cfg.p3_off:
        current_code = _inject_missing_entity_constraints_with_trace(
            current_code, constraints_dict, _code_injected)

    ok = False
    stop_reason = ""
    last_guidance = None
    best_code = ""      # P1: 历史最优 plan 代码（结构有效）
    best_round = 0
    best_obj: Optional[float] = None
    relax_step = 0      # P2: infeasible 放宽步数
    infeasible_seen = False   # P6: infeasible 自适应轮次
    stall_count = 0     # A2': 连续失败签名计数
    last_sig = None
    # M4（2026-08-06）：while + 局部 max_rounds（不再 mutate 共享 RunConfig；range 快照曾使 P6 失效）
    q = 0
    max_rounds = run.max_rounds
    while q < max_rounds:
        q += 1
        _m0 = common.client_metrics(client)  # 2026-08-07：每轮开始快照请求计数
        code_path = code_dir / f"id_{q_id}.py"
        code_path.write_text(current_code, encoding="utf-8")
        common.save_intermediate(method_dir, q_id, f"macs_q{q}", current_code)
        common.append_log(method_dir, q_id, f"[macs] round {q}: 代码写入")

        # 3) EA 执行得 Log（no_ea：不执行，模拟无反馈）
        if cfg.no_ea:
            result = {"ok": False, "stdout": "", "stderr": "(no_ea: 未执行)",
                     "feedback": "no_ea 消融：不执行验证", "objective": None, "plan_json": None}
            exec_log = {"ok": False, "returncode": -1, "objective": None, "has_plan": False,
                        "stderr_excerpt": "(no_ea)"}
        else:
            result = common.run_code(str(code_path), timeout=run.ea_timeout)
            exec_log = common.parse_exec_log(result)
        # P1: 记录历史最优 plan（结构有效即候选；objective 更优则升级）
        if exec_log.get("plan_ok") and not cfg.disable_best_code:
            _o = exec_log.get("objective")
            if not best_code or (_o is not None and best_obj is not None and _o > best_obj):
                best_code = current_code
                best_obj = _o
                best_round = q
        # P2/P6: infeasible 检测（放宽施加移到 MA 修复之后，确保进入下一轮运行代码）
        _out_all = ((result.get("stdout") or "") + (result.get("stderr") or "")).lower()
        _inf = "infeasible" in _out_all
        _val_err = "no value for uninitialized" in _out_all
        if (_inf or _val_err) and not cfg.disable_p2:
            infeasible_seen = True
            new_c, applied, rname = common.relax_infeasible(current_code, relax_step)
            if applied:
                relax_step += 1
                current_code = new_c
                common.append_log(method_dir, q_id, f"[macs] P2: {'infeasible' if _inf else 'value-error'} 放宽[{rname}] 后进入修复")
        # A2': 连续失败签名（infeasible/value-error/rc!=0 与 plan_ok）
        # A2': 连续失败签名（no_execution_feedback 不允许执行结果驱动自适应）
        if cfg.no_execution_feedback:
            _sig = None
            stall_count = 0
        else:
            _sig = (exec_log.get("returncode") != 0, _inf, _val_err, exec_log.get("plan_ok"))
            if _sig == last_sig:
                stall_count += 1
            else:
                stall_count = 0
            last_sig = _sig
        # 4) 成功即停（2026-08-09 用户改进 3：即便求解成功，也要检查点名实体约束是否满足）
        if result.get("ok") and not cfg.no_ea:
            # 检查 plan 是否覆盖题目点名实体（P-3 约束满足检查；p3_off 关闭该安全网）
            plan_json = result.get("plan_json")
            miss_entities = [] if cfg.p3_off else _check_plan_named_entities(
                plan_json, method_dir, q_id, env_state=_env)
            _m1 = common.client_metrics(client)
            if miss_entities:
                # 求解成功但点名实体缺失 → 不停止，把缺失反馈给 MA 继续修复
                missing_str = "、".join(miss_entities[:6])
                common.append_log(method_dir, q_id,
                                  f"[macs] round {q}: 求解成功但点名实体缺失 [{missing_str}]，继续修复")
                # 构造点名实体缺失的调整信号（覆盖 last_guidance，供 7) MA 使用）
                from ..agents.oa import OptimizationGuidance
                last_guidance = OptimizationGuidance(
                    summary="",
                    tools=[],
                    adjustments=[{"constraint": "named_entity_missing",
                                  "value": missing_str,
                                  "reason": "题目点名实体未包含"}],
                    stop=False,
                    reason=(f"执行成功，但行程中缺少题目点名的实体：{missing_str}。"
                            f"必须在 build_model() 中按名称筛选（if NAME in attr_data[a]['name']）"
                            f"强制包含这些点名实体，再重新求解。"),
                )
                common.append_trace(method_dir, q_id, {
                    "round": q, "code": current_code, "exec_log": exec_log,
                    "guidance": last_guidance.__dict__, "stop": False,
                    "missing_named_entities": miss_entities,
                    "round_requests": _m1[0] - _m0[0],
                    "round_total_tokens": _m1[1] - _m0[1],
                    "cum_requests": _m1[0], "cum_total_tokens": _m1[1],
                })
                if q == max_rounds:
                    # 细粒度消融要求：达到 max_rounds 仍缺点名实体时保持失败。
                    # 默认 none/full_macs 与旧 no_* 保留 HEAD 的成功语义，避免基线漂移。
                    if cfg.variant in NEW_MACS_VARIANTS:
                        ok = False
                        stop_reason = f"rounds_exhausted_missing_entities@q{q}"
                    else:
                        ok = True
                        stop_reason = f"execution_ok_missing_entities@q{q}"
                continue  # 继续下一轮修复
            ok = True
            stop_reason = f"execution_ok@q{q}"
            common.append_trace(method_dir, q_id, {
                "round": q, "code": current_code, "exec_log": exec_log,
                "guidance": (last_guidance.__dict__ if last_guidance else None), "stop": True,
                "round_requests": _m1[0] - _m0[0],
                "round_total_tokens": _m1[1] - _m0[1],
                "cum_requests": _m1[0], "cum_total_tokens": _m1[1],
            })
            common.append_log(method_dir, q_id,
                              f"[macs] round {q}: requests=+{_m1[0]-_m0[0]} tokens=+{_m1[1]-_m0[1]} "
                              f"(cum {_m1[0]}/{_m1[1]})")
            print(f"  [MACS-{q_id}] round {q} 成功 (obj={exec_log.get('objective')})")
            break

        # 5) OA 生成调整信号 θ（no_oa：跳过）
        if cfg.no_oa:
            guidance = OptimizationGuidance()
            print(f"  [MACS-{q_id}] no_oa：无调整信号，MA 无指导重生成")
        else:
            if cfg.no_execution_feedback:
                _oa_input = _execution_feedback_for_agent(result, exec_log, hidden=True)
            else:
                _sig = (f"\n\n【执行结构信号】ok={exec_log.get('ok')} "
                        f"plan_ok={exec_log.get('plan_ok')} "
                        f"plan_problems={exec_log.get('plan_problems')}")
                # F3-④（2026-08-07）：代码常量与题目一致性校验注入（_env 已在 P-3 段加载）
                if _env and not cfg.p3_off:
                    _cprobs = _check_code_constants(current_code, _env)
                    if _cprobs:
                        _sig += "\n【常量校验】" + "; ".join(_cprobs)
                _oa_input = (result.get("stdout") or "") + (result.get("stderr") or "") + _sig
            guidance = oa.analyze(
                _oa_input, current_code, _prompt_constraints_dict, question=question,
            )
        last_guidance = guidance

        _m1 = common.client_metrics(client)
        common.append_trace(method_dir, q_id, {
            "round": q, "code": current_code, "exec_log": exec_log,
            "guidance": guidance.__dict__, "stop": guidance.stop,
            "round_requests": _m1[0] - _m0[0],
            "round_total_tokens": _m1[1] - _m0[1],
            "cum_requests": _m1[0], "cum_total_tokens": _m1[1],
        })
        common.append_log(method_dir, q_id,
                          f"[macs] round {q}: requests=+{_m1[0]-_m0[0]} tokens=+{_m1[1]-_m0[1]} "
                          f"(cum {_m1[0]}/{_m1[1]})")

        # 6) OA 判定最优即停（合并调用里已含 stop）——输出当前代码为最终结果
        if guidance.stop and not cfg.no_oa:
            # 2026-08-14：所有新细粒度变体的 OA-stop 也必须检查点名实体。
            if exec_log.get("plan_ok"):
                _oa_missing = [] if cfg.p3_off else _check_plan_named_entities(
                    result.get("plan_json"), method_dir, q_id, env_state=_env
                )
                if _oa_missing and cfg.variant in NEW_MACS_VARIANTS:
                    ok = False
                    stop_reason = (
                        f"oa_stop_missing_entities@q{q}: "
                        + "、".join(_oa_missing[:6])
                    )
                    common.append_log(
                        method_dir, q_id,
                        f"[macs] OA stop 被实体检查拒绝: {_oa_missing[:6]}"
                    )
                    break
                ok = True
                stop_reason = f"oa_judged_stable@q{q}: {guidance.reason[:80]}"
                print(f"  [MACS-{q_id}] OA 判定稳定停止，输出当前代码为最终结果 (round {q})")
            else:
                stop_reason = f"oa_judged_stable_no_plan@q{q}: {guidance.reason[:80]}"
                print(f"  [MACS-{q_id}] OA 判定无需再优化但无有效 plan，停止且不产出候选 (round {q})")
            break

        # 7) MA 按 θ 更新模型（θ 作为调整指导传给 MA）
        if q == max_rounds:
            # P6: infeasible 自适应轮次（上限 10；局部 max_rounds，M4 修复）
            if infeasible_seen and max_rounds < 10:
                max_rounds += 3
                print(f"  [MACS-{q_id}] infeasible：轮次上限 +3 → {max_rounds}")
                common.append_log(method_dir, q_id, f"[macs] P6: infeasible，轮次上限+3 → {max_rounds}")
            else:
                stop_reason = f"rounds_exhausted@q{q}"
                break
        if cfg.no_oa:
            oa_prompt = "（无优化建议，请重新生成）"
        elif cfg.advice_mode == "no_advice":
            # 审查#6（2026-08）：oa_no_advice——OA 仍可判 stop 并把 reason 作为停止原因
            # （见 step 6 的 stop_reason 记录），但**不得**把 OA 的 advice/reason 传给 MA；
            # MA 的 oa_summary 用固定文案，避免真实 reason 泄漏进修复指令
            oa_prompt = "（无优化建议）"
        else:
            # oa_no_advice 之外：adjustments 结构化信号优先，否则 summary/reason 自由文本
            oa_prompt = json.dumps(guidance.adjustments, ensure_ascii=False) if guidance.adjustments \
                else (guidance.summary or guidance.reason)
        if stall_count >= 2 and not cfg.no_oa:
            # Rebuild a fresh candidate after repeated failed executions.
            print(f"  [MACS-{q_id}] 连续失败 {stall_count} 轮：重新生成独立候选")
            common.append_log(method_dir, q_id, "[macs] repeated failures; rebuilt a fresh candidate")
            current_code = ma.generate(
                question, rule_full, _prompt_constraints_dict, current_code="",
                constraints_text=_constraints_text,
            )
            stall_count = 0
        else:
            current_code = ma.generate(
                question, rule_full, _prompt_constraints_dict,
                current_code=current_code, oa_summary=oa_prompt,
                constraints_text=_constraints_text,
            )
        # 第三层（2026-08-09）：代码后处理安全网
        if current_code and not cfg.p3_off:
            current_code = _inject_missing_entity_constraints_with_trace(
                current_code, constraints_dict, _code_injected)
        if not cfg.disable_p2 and infeasible_seen and relax_step < len(common.RELAX_STEPS):
            new_c, applied, rname = common.relax_infeasible(current_code, relax_step)
            if applied:
                relax_step += 1
                current_code = new_c
                common.append_log(method_dir, q_id, f"[macs] A2'': 修复后施加放宽[{rname}]")

    # P1: 若未成功但有历史最优 plan → 写回为最终代码（防回归，转成可用候选）
    if not ok and best_code:
        code_path = code_dir / f"id_{q_id}.py"
        code_path.write_text(best_code, encoding="utf-8")
        common.append_log(method_dir, q_id, f"[macs] P1: 未成功，保留 best@q{best_round} 为最终候选")
        stop_reason = f"{stop_reason}_best_retained@q{best_round}" if stop_reason else f"best_retained@q{best_round}"

    common.save_json(method_dir / "spec" / f"id_{q_id}_final.json", {
        "eepi_spec": eepi_spec, "constraints": constraints_dict,
        "ok": ok, "stop_reason": stop_reason,
        # 审查#3（2026-08）：provenance——variant 名称 + 各 mode + 终止信息 + P3 字段来源
        "variant": cfg.variant, **cfg.modes(),
        "termination": {"state": "ok" if ok else "failed", "stop_reason": stop_reason},
        "p3_source": _p3_source,
    })
    return {
        "question_id": q_id, "question": question,
        "code_path": f"code/id_{q_id}.py",
        "ok": ok, "stop_reason": stop_reason,
        "final_round": q,  # 迭代统计：MACS 实际使用轮次（含提前终止）
        "variant": cfg.variant,
    }


def macs_process_one(task: Dict[str, Any], client: LLMClient, run: RunConfig,
                rule: str, method_dir: Path, base_url: str,
                eepi_result: Dict[str, Any],
                ablation: str, initial_code: str = "",
                variant: str = "none",
                frozen_env: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """单任务 MACS 流程（外层）。写唯一终态并返回 predict 条目。

    frozen_env: 审查#1（2026-08）——MACS-only 复用的冻结 EEPI env_state；
               非 None 时传给内层（P-3 实体/评分/常量校验均以它为准，不依赖新 macs 目录搜索）；
               旧调用（非 macs-only）不传时保持原行为。

    2026-08-06：MACS 阶段开始时重置 code-process 计数——预算按阶段独立（每阶段 20），
    防止 EEPI 空转烧光共享预算导致 MACS budget_exceeded。"""
    common.reset_code_process_count()  # 预算按阶段独立（每阶段 20）
    import time as _t
    q_id = str(task["question_id"])
    t0 = _t.time()
    state = "finished_with_code"
    error: Optional[str] = None
    stop_reason = ""
    result: Dict[str, Any] = {}
    try:
        result = _macs_process_one_inner(task, client, run, rule, method_dir, base_url,
                                        eepi_result, ablation, initial_code,
                                        variant=variant, frozen_env=frozen_env) or {}
        stop_reason = result.get("stop_reason", "") or ""
        if not (method_dir / "code" / f"id_{q_id}.py").exists():
            state = "no_final_code"
    except CodeProcessBudgetExceeded as e:
        state = "budget_exceeded"
        error = str(e)
        result = {"question_id": q_id, "ok": False, "error": str(e)}
    except EmergencyBudgetExceeded as e:
        state = "budget_exceeded"
        error = str(e)
        result = {"question_id": q_id, "ok": False, "error": str(e)}
    except Exception as e:  # noqa: BLE001
        state = "worker_exception"
        error = repr(e)
        result = {"question_id": q_id, "ok": False, "error": repr(e)}
    finally:
        # 任务结束后读取实时计数（一题一进程模式下等价单任务口径）
        requests, total_tokens, usage_missing = common.client_metrics(client)
        _extra = {"macs_rounds_used": (result or {}).get("final_round")}
        common.write_status(
            method_dir, q_id, method="macs", state=state,
            code_path=f"code/id_{q_id}.py" if state == "finished_with_code" else None,
            stop_reason=stop_reason, error=error,
            requests=requests, total_tokens=total_tokens,
            code_processes=common.code_process_count(),
            wall_seconds=_t.time() - t0, seed=common.diag_seed_from_env(),
            extra=_extra,
        )
    if state in ("finished_with_code", "no_final_code") and usage_missing > 0:
        common.write_status(
            method_dir, q_id, method="macs", state="usage_missing",
            code_path=None, stop_reason=stop_reason, error="provider usage missing",
            requests=requests, total_tokens=total_tokens,
            code_processes=common.code_process_count(),
            wall_seconds=_t.time() - t0, seed=common.diag_seed_from_env(),
            extra=_extra,
        )
    return result




def _check_code_constants(code: str, env_state: Dict[str, Any]) -> list:
    """F3（2026-08-07）：校验生成代码的 travel_days/peoples/budget 常量是否与题目解析一致。
    返回问题列表（供 feedback 注入）；无 gold、无 LLM，纯确定性文本检查。
    """
    import re as _re
    req = (env_state or {}).get("requirements", {}) or {}
    probs = []
    for name, expected in (("travel_days", req.get("travel_days")),
                           ("peoples", req.get("peoples"))):
        if expected is None:
            continue
        m = _re.search(rf'^{name}\s*=\s*([0-9.]+)', code, _re.M)
        if m and int(float(m.group(1))) != int(expected):
            probs.append(f"{name} 常量={m.group(1)}，与题目（{expected}）不一致，请修正")
    return probs

def _read_final_code(eepi_result: Dict[str, Any], method_dir: Path, q_id: str) -> str:
    """读取 EEPI 阶段的最终代码（同 run_id 的 eepi_r{N}/code/）。"""
    # eepi_result 里没有 code 内容时，尝试从 eepi_r{N} 目录读取
    import glob as _glob
    eepi_code_dir = method_dir.parent  # macs/ 的上级是 run 目录
    for pat in (f"eepi_r*/code/id_{q_id}.py",):
        hits = _glob.glob(str(eepi_code_dir / pat))
        if hits:
            try:
                return Path(hits[-1]).read_text(encoding="utf-8")
            except OSError:
                pass
    return ""


def _fallback_constraints(eepi_spec: Dict[str, Any], question: str):
    """no_cpa 消融：直接用 EEPI 规格里的约束（不解析隐式约束）。"""
    from ..agents.cpa import ParsedConstraints
    return ParsedConstraints(
        constraints=eepi_spec.get("constraints", []),
        objective=eepi_spec.get("objective", ""),
        entities=eepi_spec.get("entities", []),
        raw_response="",
    )


# ---------------------------------------------------------------------------
# 流水线入口
# ---------------------------------------------------------------------------
def run(args, conf: Dict[str, Any], tasks: List[dict], rule: str) -> Dict[str, Any]:
    """论文版流水线入口：EEPI（阶段 2）→ MACS（阶段 3，--with-macs 时）。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from threading import Lock
    run_cfg: RunConfig = conf["run"]
    if getattr(args, "macs_rounds", None):
        run_cfg.max_rounds = int(args.macs_rounds)  # 2026-08-06: --macs-rounds 覆盖 MACS 轮次上限
    paths: PathConfig = conf["paths"]
    # P2：进程级 seed（run_diagnostic 经 DIAG_SEED 注入）与 code-process 紧急阈值
    common.reset_code_process_count()
    common.set_code_process_limit(run_cfg.emergency_code_processes)
    common.seed_process(common.diag_seed_from_env())

    run_id = common.make_run_id()
    base_dir = paths.generate_dir / run_id
    eepi_rounds = args.eepi_rounds or 10
    eepi_variant = normalize_variant(getattr(args, "eepi_variant", "full"))
    eepi_termination = normalize_termination_policy(getattr(args, "eepi_termination", "adaptive"))
    method_dir = base_dir / f"eepi_r{eepi_rounds}"
    method_dir.mkdir(parents=True, exist_ok=True)
    consumption_dir = base_dir / "llm_consumption"
    consumption_dir.mkdir(parents=True, exist_ok=True)

    ids = set(args.ids.split(",")) if args.ids else None
    selected = [t for t in tasks if str(t["question_id"]) in ids] if ids else tasks
    print(f"[Paper-EEPI] run_id={run_id} rounds={eepi_rounds} variant={eepi_variant} "
          f"termination={eepi_termination} early_stop={args.early_stop} 任务数={len(selected)}")

    # 环境 API 地址（默认 http://localhost:8012，可被 --api-url 覆盖）
    env_url = getattr(args, "api_url", None) or "http://localhost:8012"

    # 2026-08-09（用户改进 1+2）：每题一个 worker，线程内 EEPI→MACS 串行——
    # 每个并发进程完成自己的 EEPI 后立即进入自己的 MACS，不等待其他题 EEPI。
    results: List[Dict[str, Any]] = []
    task_consumption: Dict[str, Dict[str, Any]] = {}
    task_consumption_lock = Lock()
    macs_summary = None
    macs_dir = None
    ablation = getattr(args, "ablation", "none") or "none"
    use_macs = getattr(args, "with_macs", False) or (ablation != "none")
    if use_macs:
        macs_dir = base_dir / "macs"
        macs_dir.mkdir(parents=True, exist_ok=True)

    def _task_worker(t: Dict[str, Any]) -> Dict[str, Any]:
        """单题 worker：每题独立 LLM/code-process 预算，EEPI 后可接 MACS。"""
        q_id = str(t["question_id"])
        task_client = LLMClient(conf["llm"], run_cfg)
        task_client.set_consumption_log(str(consumption_dir / f"id_{q_id}.jsonl"))
        common.reset_code_process_count()
        common.set_code_process_limit(run_cfg.emergency_code_processes)
        common.seed_process(common.diag_seed_from_env())
        try:
            eepi_r = eepi_process_one(
                t, task_client, run_cfg, rule, method_dir, env_url,
                variant=eepi_variant, termination_policy=eepi_termination,
            )
            if use_macs:
                macs_r = macs_process_one(t, task_client, run_cfg, rule, macs_dir, env_url,
                                          eepi_r, ablation)
                return {"eepi": eepi_r, "macs": macs_r, "question_id": q_id}
            return {"eepi": eepi_r, "macs": None, "question_id": q_id}
        except Exception as e:  # noqa: BLE001
            print(f"  [Paper-{q_id}] 线程异常: {e}")
            return {"eepi": {"question_id": q_id, "ok": False, "error": repr(e)},
                    "macs": None, "question_id": q_id}
        finally:
            requests, total_tokens, usage_missing = common.client_metrics(task_client)
            with task_consumption_lock:
                task_consumption[q_id] = {
                    "requests": requests,
                    "total_tokens": total_tokens,
                    "usage_missing_calls": usage_missing,
                }
    workers = min(args.workers or 3, len(selected)) or 1
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_task_worker, t): t for t in selected}
        for f in as_completed(futs):
            try:
                results.append(f.result())
            except Exception as e:  # noqa: BLE001
                print(f"  [Paper] 线程异常: {e}")

    eepi_results = [r["eepi"] for r in results]
    macs_results = [r["macs"] for r in results if r.get("macs")] if use_macs else []
    eepi_ok_count = sum(1 for r in eepi_results if r.get("ok"))
    eepi_fail_ids = [r["question_id"] for r in eepi_results if not r.get("ok")]
    eepi_stop_reasons = [r.get("stop_reason", "") for r in eepi_results]
    eepi_predict = [
        {"question_id": r["question_id"], "question": r["question"], "code_path": r["code_path"]}
        for r in eepi_results if r.get("ok")
    ]
    common.save_predict(method_dir, eepi_predict)

    if use_macs:
        macs_predict = [
            {"question_id": r["question_id"], "question": r["question"], "code_path": r["code_path"]}
            for r in macs_results if r.get("ok")
        ]
        common.save_predict(macs_dir, macs_predict)
        macs_summary = {
            "pipeline": f"paper_macs(ablation={ablation})",
            # 审查#10（2026-08）：variant 如实记录（旧 no_cpa/no_ea/no_oa 不再归为 none）
            "variant": ablation or "none",
            "ok_count": sum(1 for r in macs_results if r.get("ok")),
            "fail_ids": [r["question_id"] for r in macs_results if not r.get("ok")],
            "stop_reasons": [r.get("stop_reason", "") for r in macs_results],
        }
        okm = sum(1 for r in macs_results if r.get("ok"))
        print(f"[Paper-MACS] 完成: {okm}/{len(macs_results)} 通过；predict={len(macs_predict)} 条；目录={macs_dir}")

    # 保留历史 run 根目录的聚合 consumption 文件，同时按题保存独立日志。
    aggregate_consumption = base_dir / "llm_consumption.jsonl"
    with aggregate_consumption.open("w", encoding="utf-8") as out_f:
        for task_log in sorted(consumption_dir.glob("id_*.jsonl")):
            for line in task_log.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out_f.write(line + "\n")
    llm_consumption_total = {
        "requests": sum(v.get("requests", 0) for v in task_consumption.values()),
        "total_tokens": sum(v.get("total_tokens", 0) for v in task_consumption.values()),
        "usage_missing_calls": sum(v.get("usage_missing_calls", 0) for v in task_consumption.values()),
    }
    manifest_extra = {
        "pipeline": "paper_eepi",
        "model": conf["llm"].model,
        "temperature": conf["llm"].temperature,
        "max_tokens": conf["llm"].max_tokens,
        "eepi_rounds": eepi_rounds,
        "eepi_variant": eepi_variant,
        "eepi_termination": eepi_termination,
        "budget_scope": "per_task",
        "early_stop": args.early_stop,
        "ok_count": eepi_ok_count,
        "fail_ids": eepi_fail_ids,
        "stop_reasons": eepi_stop_reasons,
        "seed": common.diag_seed_from_env(),
        "llm_consumption": task_consumption,
        "llm_consumption_total": llm_consumption_total,
    }
    if macs_summary:
        manifest_extra["macs"] = macs_summary
    common.save_json(base_dir / "run_manifest.json", common.build_manifest(args, run_id, extra=manifest_extra))

    ok = eepi_ok_count
    print(f"[Paper-EEPI] 完成: {ok}/{len(results)} 通过；predict={len(eepi_predict)} 条；目录={method_dir}")
    return {"run_id": run_id, "method_dir": str(method_dir), "ok_count": ok,
            "macs_dir": str(base_dir / "macs") if macs_summary else None}
