"""EEPI 消融实验协议的最小纯函数。"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Dict

from .state import EnvironmentState

CHECKPOINT_ROUNDS = (1, 3, 5, 10)
VARIANT_CHOICES = ("full", "no-feedback-to-llm", "no-history")
TERMINATION_CHOICES = ("adaptive", "force-to-max", "exact-n")


@dataclass(frozen=True)
class PromptInputs:
    """传给 EEPI LLM 的可见输入；外层 raw feedback 不在此结构中丢失。"""

    state: EnvironmentState
    feedback_text: str
    backtracked: bool


def normalize_variant(value: str | None) -> str:
    """把 CLI/历史别名归一化为内部 variant 名。"""
    aliases = {
        None: "full",
        "": "full",
        "none": "full",
        "full": "full",
        "no-feedback": "no_feedback_to_llm",
        "no-feedback-to-llm": "no_feedback_to_llm",
        "no_feedback_to_llm": "no_feedback_to_llm",
        "no-history": "no_history",
        "no_history": "no_history",
    }
    try:
        return aliases[value]
    except KeyError as exc:
        raise ValueError(f"unsupported EEPI variant: {value!r}") from exc


def normalize_termination_policy(value: str | None) -> str:
    """把 CLI/历史别名归一化为 adaptive/force_to_max/exact_n。"""
    aliases = {
        None: "adaptive",
        "": "adaptive",
        "adaptive": "adaptive",
        "force-to-max": "force_to_max",
        "force_to_max": "force_to_max",
        "exact-n": "exact_n",
        "exact_n": "exact_n",
    }
    try:
        return aliases[value]
    except KeyError as exc:
        raise ValueError(f"unsupported EEPI termination policy: {value!r}") from exc


def visible_prompt_inputs(
    variant: str | None,
    state: EnvironmentState,
    feedback_text: str,
    backtracked: bool,
) -> PromptInputs:
    """按 variant 构造 LLM 可见输入，不修改外层执行状态。"""
    normalized = normalize_variant(variant)
    if normalized in ("no_feedback_to_llm", "no_history"):
        prompt_state = replace(state, history=[])
    else:
        prompt_state = state

    if normalized == "no_feedback_to_llm":
        return PromptInputs(prompt_state, "", False)
    return PromptInputs(prompt_state, feedback_text, backtracked)


def should_break_after_round(
    termination_policy: str | None,
    *,
    execution_ok: bool,
    llm_stop: bool,
    repeated_failure: bool,
) -> bool:
    """判断普通 EEPI 停止条件是否应结束循环。"""
    policy = normalize_termination_policy(termination_policy)
    if policy != "adaptive":
        return False
    return bool(execution_ok or llm_stop or repeated_failure)


def classify_feedback(feedback: Dict[str, object] | None) -> str:
    """把一轮外层执行结果归为可审计的粗粒度类别。"""
    feedback = feedback or {}
    if feedback.get("infeasible"):
        return "infeasible"
    if feedback.get("quality_degraded"):
        return "quality_degraded"
    if feedback.get("ok"):
        return "execution_ok"
    if "ok" in feedback:
        return "execution_failed"
    return "unknown"


def code_sha256(code: str) -> str:
    return hashlib.sha256((code or "").encode("utf-8")).hexdigest()


def dedupe_key(question_id: str | int, code: str) -> str:
    """按任务和代码 SHA-256 生成离线 checkpoint 去重键。"""
    return f"{question_id}:{code_sha256(code)}"
