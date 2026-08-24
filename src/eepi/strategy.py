"""EEPI 策略核心：把动态环境状态转为增量建模指令并执行规格细化。

对应论文：
- I_t = F_ins(ES_t, I_{t-1})            （生成增量指令）
- ApplyDel → ApplyAdd → ApplyMod        （更新规格）
- 执行反馈若不可行/执行失败/质量下降 → 回溯重生成指令
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from ..config import RunConfig
from ..pipelines.common import STANDARD_FOOTER
from ..llm.client import LLMClient, parse_json_response
from ..prompts.common import load_common_core
from .instruction import IncrementalInstruction
from .state import EnvironmentState
# 公开旅行领域建模结构规则，注入 EEPI 代码生成 prompt
MODELING_RULES = ""
_mr_path = Path(__file__).resolve().parents[1] / "prompts" / "modeling_rules.md"
try:
    MODELING_RULES = _mr_path.read_text(encoding="utf-8")
except OSError:
    MODELING_RULES = ""


class EEPIStrategy:
    """EEPI 策略：跟踪环境状态并生成增量建模指令。"""

    def __init__(self, client: LLMClient, run: RunConfig, rules_text: str = ""):
        self.client = client
        self.run = run
        self.rules_text = rules_text
        self._states: List[EnvironmentState] = []
    # ------------------------------------------------------------------
    # 状态构建
    # ------------------------------------------------------------------
    def init_state(self, observations: Dict[str, Any], requirements: Dict[str, Any]) -> EnvironmentState:
        """初始化 ES_0（无历史、无 delta）。"""
        st = EnvironmentState(round=0, observations=observations, requirements=requirements)
        self._states = [st]
        return st

    def update_state(self, observations: Dict[str, Any], requirements: Dict[str, Any],
                     feedback: Dict[str, Any]) -> EnvironmentState:
        """构造 ES_t（t≥1），计算 ΔS_t。"""
        prev = self._states[-1] if self._states else None
        delta: Dict[str, Any] = {}
        if prev is not None:
            # ΔS_t：比较观测（S_o）与需求（S_r）的逐字段变化
            for key in set(prev.observations) | set(observations):
                a, b = prev.observations.get(key), observations.get(key)
                if a != b:
                    delta[f"o.{key}"] = (a, b)
            for key in set(prev.requirements) | set(requirements):
                a, b = prev.requirements.get(key), requirements.get(key)
                if a != b:
                    delta[f"r.{key}"] = (a, b)
        st = EnvironmentState(
            round=len(self._states),
            observations=observations,
            requirements=requirements,
            history=prev.history + [feedback] if prev else [feedback],
            delta=delta,
        )
        self._states.append(st)
        return st

    # ------------------------------------------------------------------
    # 增量指令生成
    # ------------------------------------------------------------------
    def generate_instruction(self, state: EnvironmentState, prev_spec: Dict[str, Any]) -> IncrementalInstruction:
        """F_ins(ES_t, I_{t-1}) → I_t = ⟨I_add, I_mod, I_del⟩。"""
        system_prompt = (
            load_common_core()
            + "\n\n你是环境感知增量建模助手。仅输出 JSON。"
            "根据环境状态变化与历史反馈，输出增量建模指令。"
        )
        user_content = (
            f"环境状态 ES_{state.round}: {json.dumps(state.to_dict(), ensure_ascii=False)}\n\n"
            f"上一轮规格: {json.dumps(prev_spec, ensure_ascii=False)}\n\n"
            "输出 JSON 字段: add(数组), mod(数组), delete(数组)"
        )
        raw = self.client.complete(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            agent="EEPI",
            step=f"INSTR_{state.round}",
        )
        try:
            data = json.loads(raw.strip())
            return IncrementalInstruction(
                add=data.get("add", []),
                mod=data.get("mod", []),
                delete=data.get("delete", []),
                raw=raw,
            )
        except Exception:
            return IncrementalInstruction(raw=raw)

    def propose_update(self, state: EnvironmentState, prev_spec: Dict[str, Any],
                       prev_code: str, feedback_text: str, backtracked: bool = False) -> Dict[str, Any]:
        """EEPI 一轮合并调用（论文 F_ins + 模型更新 + 收敛判断）。

        一次 LLM 调用返回：{instruction:{add,mod,delete}, code, stop, reason}。
        解析失败 → 返回 {instruction:空, code:None, stop:False, raw}，调用方降级为全量重写。
        使用 LLMClient 直接调用（无 MA 角色语义，符合 EEPI 能力边界）。
        """
        system_prompt = "".join([
            "你是 EEPI 环境感知增量建模器（单智能体）。仅输出 JSON，不要输出代码块标记。",
            "根据环境状态、当前结构化规格、上一轮代码与执行反馈：",
            "1) 生成增量建模指令 add/mod/delete（作用于规格字段）；",
            "2) 输出基于上一轮代码增量修改后的完整代码（Python/Pyomo/SCIP，保持 generated_plan 输出格式）；",
            "3) 判断是否已达到稳定（stop: true/false）并给出 reason。",
            "代码必须以 JSON 字符串形式放在 code 字段（保留换行与缩进）。",
        ])
        _footer_note = (
            f"\n\n【最终代码必须包含以下标准结构（评估依赖 generated_plan 输出关键词，请按此格式组织代码尾部）】：\n{STANDARD_FOOTER}"
        )
        _backtrack_note = (
            "\n\n【回溯】上一轮代码执行失败/质量下降，请**基于上一轮执行反馈重写代码**（修复错误、补全缺失），不要只做微调。\n"
            if backtracked else ""
        )
        user_content = (
            f"环境状态 ES_{state.round}: {json.dumps(state.to_dict(), ensure_ascii=False)}\n\n"
            f"当前规格: {json.dumps(prev_spec, ensure_ascii=False)}\n\n"
            f"上一轮代码:\n{prev_code}\n\n"
            f"上一轮执行反馈（必须据此修复代码）:\n{feedback_text[:3000]}\n\n"
            + _backtrack_note + _footer_note +
            (f"\n\n【运行时 rules.md（必须遵守）】：\n{self.rules_text}\n" if self.rules_text else "") +
            (f"\n\n【建模结构固定规则（必须遵守）】：\n{MODELING_RULES}\n" if MODELING_RULES else "") +
            "\n输出 JSON 字段: {\"instruction\": {\"add\": [], \"mod\": [], \"delete\": []}, \"code\": \"...\", \"stop\": false, \"reason\": \"...\"}"
        )
        raw = self.client.complete(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            agent="EEPI",
            step=f"PROPOSE_{state.round}",
        )
        try:
            data = parse_json_response(raw) or {}
            inst_raw = data.get("instruction") or {}
            return {
                "instruction": IncrementalInstruction(
                    add=inst_raw.get("add", []),
                    mod=inst_raw.get("mod", []),
                    delete=inst_raw.get("delete", []),
                    raw=json.dumps(inst_raw, ensure_ascii=False),
                ),
                "code": data.get("code") or None,
                "stop": bool(data.get("stop", False)),
                "reason": data.get("reason", ""),
                "raw": raw,
            }
        except Exception:
            return {"instruction": IncrementalInstruction(raw=raw), "code": None,
                    "stop": False, "reason": "parse_failed", "raw": raw}


    # ------------------------------------------------------------------
    # 规格细化
    # ------------------------------------------------------------------
    def apply_instruction(self, spec: Dict[str, Any], inst: IncrementalInstruction) -> Dict[str, Any]:
        """ApplyDel → ApplyAdd → ApplyMod 更新规格。"""
        new_spec = dict(spec)
        # del
        for key in inst.delete:
            if key in new_spec:
                del new_spec[key]
        # add
        for item in inst.add:
            if isinstance(item, dict):
                fld = item.get("key") or item.get("field")
                if fld:
                    new_spec[fld] = item.get("value")
        # mod
        for item in inst.mod:
            if isinstance(item, dict):
                fld = item.get("key") or item.get("field")
                if fld:
                    new_spec[fld] = item.get("value")
        return new_spec

    def should_backtrack(self, feedback: Dict[str, Any]) -> bool:
        """执行反馈表明不可行/失败/质量下降时触发回溯。"""
        return bool(
            feedback.get("infeasible")
            or feedback.get("execution_failed")
            or feedback.get("quality_degraded")
        )