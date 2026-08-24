"""OA：优化智能体。

论文对应：θ_{q+1} = F_opt(Log^(q), M^(q))，基于执行反馈生成调整信号：
（i）目标权重重平衡（ii）约束放宽/收紧（iii）变量定义域修正。
（求解策略切换已按审核收敛为固定 SCIP，不生成求解器切换信号。）
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..config import RunConfig
from ..llm.client import LLMClient, parse_json_response


from .macs_shared import SHARED_SYSTEM_PROMPT
import re as _re




# ---------------------------------------------------------------------------
# 通用代码诊断原则。OA 只依据题目、rules.md、执行日志和当前代码分析，

# 只使用当前输入，不读取外部诊断文件、gold、reference 或题目样本。
_GENERIC_DIAGNOSTIC_RULES = (
    "诊断执行失败时先定位根因，再提出最小修复：保持优化变量为符号表达式， "
    "约束规则返回表达式或明确的 Skip/Feasible；求解结束后确认 termination 与可用解再提取； "
    "输出必须满足 rules.md schema；访问外部数据使用缺省值并检查字段；对长时间求解设置领域允许的时间上限。"
)
@dataclass
class OptimizationGuidance:
    """OA 输出：给 MA 的优化建议。"""

    summary: str = ""               # 待优化点总结
    tools: List[str] = field(default_factory=list)  # 建议使用/已应用的工具
    adjustments: List[Dict[str, Any]] = field(default_factory=list)  # 结构化调整信号 θ
    stop: bool = False              # 是否判定已足够好，提前停止
    reason: str = ""


class OptimizationAgent:
    """优化智能体：分析执行日志，产出结构化调整信号 θ / 判断是否停止。"""

    def __init__(self, client: LLMClient, run: RunConfig, *,
                 advice_mode: str = "full", message_mode: str = "structured",
                 prompt_mode: str = "role", strip_contracts: bool = False,
                 rules_text: str = ""):
        """MACS 细粒度消融 mode（research/macs-ablation/design.md §3.5/§3.4）。

        advice_mode: full=OA 给建议+判 stop；no_advice=仍判 stop 但强制 adjustments=[]。
        message_mode: structured=输出 JSON；unstructured=JSON stop 控制信号行 + ADVICE 自由文本。
        prompt_mode: role=角色专用 system prompt；shared=共用 SHARED_SYSTEM_PROMPT。
        strip_contracts: shared_full 消融——去掉 user 侧角色输出协议。
        默认参数保持旧行为兼容。
        """
        self.client = client
        self.run = run
        self.advice_mode = advice_mode
        self.message_mode = message_mode
        self.prompt_mode = prompt_mode
        self.strip_contracts = strip_contracts
        self.rules_text = rules_text
        if prompt_mode == "shared":
            self.system_prompt = SHARED_SYSTEM_PROMPT
        else:
            self.system_prompt = "".join([
                ("你是优化智能体 OA。" if message_mode == "unstructured" else "你是优化智能体 OA。仅输出 JSON。"),
                "- weight：调整目标函数权重（field=目标分量名，value=新权重）；",
                "- constraint：放宽或收紧约束（field=约束名，value=新阈值）；",
                "- variable：修正变量定义域（field=变量名，value=新边界）；",
                "同时判断代码是否已足够好可停止（stop: true/false）。",
                "stop 判据（任一成立即 stop:true，输出当前代码为最终结果）：",
                "  (a) 执行结果显示 plan 结构完整（plan_ok=true）且无致命错误，代码可评估；",
                "  (b) 最近两轮执行结构信号完全一致且无改进，继续优化无效；",
                "  (c) 执行日志显示不存在可修复的错误（无报错、无结构问题）。",
                "否则 stop:false 并给出调整信号。",
                "",
                "【约束合法性规则】（必须遵守）：",
                "1) 从题目原文提取『题目要求的约束』（点名景点/餐厅/酒店、评分下限、预算金额、天数、人数、交通偏好等）——",
                "   这些约束禁止建议删除或放宽；",
                "2) 遵守 rule.md 预定义规则（隐性默认约束，见下方清单）——禁止建议删除/放宽；",
                "   唯一例外：规则11『若未提及预算，默认不限制预算，抛弃 budget_rule 预算约束』——无预算题目删除预算约束是被要求的；",
                "3) 题目与规则均未要求的约束（如幻觉的 budget 数值/总成本约束、额外成本惩罚、未要求的阈值）→ 可建议删除/放宽；",
                "4) 禁止新增题目没说的冗余约束（只能加 rule.md 隐性默认约束或题目明确要求的约束）。",
                _GENERIC_DIAGNOSTIC_RULES,
            ])
            if advice_mode == "no_advice":
                self.system_prompt += "".join((
                    "【消融模式 oa_no_advice】本轮不给出优化建议：",
                    "adjustments 必须为空，只判断 stop 并给出 reason。",
                ))
            if message_mode == "unstructured":
                self.system_prompt += "".join((
                    "【消融模式 no_structured_messages】输出两段：",
                    "第一段是单行 JSON 控制信号 {stop, reason}；第二段以 ADVICE: 开头的自由文本建议。",
                ))

    def analyze(self, exec_log: str, code: str, constraints: dict,
               question: str = "", structured_stop: Optional[bool] = None) -> OptimizationGuidance:
        """MACS 用：基于执行反馈生成结构化调整信号 θ（合并 stop 判断）。

        调整或补充约束前必须对照题目要求与 rules.md 隐性默认约束，
        禁止删除题目要求的约束、禁止新增题目没说的冗余约束；隐性默认约束必须遵守。

        输出 JSON：{adjustments: [{type: weight|constraint|variable, field, value, reason}], stop, reason}。

        structured_stop 为可选显式结构化 stop 信号：非 None 时优先于自由文本 regex；
        None 时兼容 fake 自由文本，回退到 STOP: true/false regex 解析。
        """
        _rules_summary = self.rules_text or "Use the runtime rules.md as the authoritative domain constraint source."
        if self.message_mode == "unstructured":
            _output_instruction = (
                "输出两段且不得输出其他格式：首段 JSON 控制信号 "
                "{\"stop\": true/false, \"reason\": \"...\"}；"
                "第二段以 ADVICE: 开头，内容为自由文本建议。"
            )
        else:
            _output_instruction = (
                "输出 JSON 字段: {\"adjustments\": [], \"stop\": false, \"reason\": \"\"}"
                "（reason 里注明每个调整对应的约束属于『题目要求/rule 隐性默认/非要求』哪一类）"
            )
        if self.prompt_mode == "shared" and not self.strip_contracts:
            _shared_contract = (
                "\n\n【本角色输出协议】我是 OA：必须判断 stop；stop 判据为："
                "plan_ok 且无致命错误、连续两轮无改进、或不存在可修复错误。"
                "若不停止，给出调整建议；不得输出思考过程。"
                "题目明确约束和 rule.md 预定义规则不得删除/放宽；不得新增题面未要求的约束。"
            )
        else:
            _shared_contract = ""
        user_content = (
            f"题目原文:\n{(question or '(未提供)')[:1500]}\n\n"
            + f"rule.md 预定义规则（隐性默认约束，必须遵守）:\n{_rules_summary}\n\n"
            + f"执行日志:\n{exec_log[-2500:]}\n\n"
            + f"解析约束: {json.dumps(constraints, ensure_ascii=False)[:1500]}\n\n"
            + f"当前代码:\n{code[-3500:]}\n\n"
            + _output_instruction
            + _shared_contract
        )
        raw = self.client.complete(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_content},
            ],
            agent="OA",
            step="ANALYZE",
        )
        if self.message_mode == "unstructured":
            # no_structured_messages：解析简单 STOP:/ADVICE: 自由文本，stop 仍是结构化布尔控制信号
            return self._parse_unstructured(raw, structured_stop=structured_stop)
        try:
            data = parse_json_response(raw)
            if data is None:
                raise ValueError("OA response is not valid JSON")
            adjustments = data.get("adjustments", []) if self.advice_mode != "no_advice" else []
            return OptimizationGuidance(
                adjustments=adjustments,
                stop=bool(data.get("stop", False)),
                reason=data.get("reason", ""),
            )
        except Exception:
            return OptimizationGuidance(reason="parse_failed")

    @staticmethod
    def _parse_unstructured(raw: str, structured_stop: Optional[bool] = None) -> OptimizationGuidance:
        """解析 JSON stop 控制信号 + ADVICE 自由文本。"""
        text = raw or ""
        stop = False
        reason = ""
        # 首个非空行必须是 JSON 控制信号；解析失败时保留旧 STOP regex 兼容 fake 输出。
        first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
        if first_line:
            try:
                control = json.loads(first_line)
                if isinstance(control, dict):
                    stop = bool(control.get("stop", False))
                    reason = str(control.get("reason", "") or "")
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
        if not reason:
            m = _re.search(r"\bSTOP\s*:\s*(true|false)\b", text, _re.IGNORECASE)
            if m:
                stop = m.group(1).strip().lower() == "true"
        advice = _re.search(r"ADVICE\s*:", text, _re.IGNORECASE)
        summary = text[advice.end():].strip() if advice else ""
        if structured_stop is not None:
            stop = bool(structured_stop)
        return OptimizationGuidance(summary=summary, adjustments=[], stop=stop, reason=reason)
    def summarize(self, exec_log: str, code: str, constraints: dict) -> str:
        """总结当前代码待优化点（快速版用，文本版）。"""
        system_prompt = (
            "你是代码审查与优化助手。输出中文要点列表。"
            "关注 build_model() 内部问题、改进建议以及缺少依赖包导入导致的问题。"
            "**输出长度禁止超过 1000 字符**，使用列表指明需要优化的地方和改进思路。"
            "**单独以结构化形式输出需要导入的包**"
        )
        user_content = (
            f"执行日志:\n{exec_log}\n\n"
            + f"解析约束: {constraints}\n\n"
            + f"当前代码:\n{code}\n\n"
            + "请总结需要优化的地方和改进思路，声明并列出需要导入的包"
        )
        return self.client.complete(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            agent="OA",
            step="SUMMARIZE",
        )

    def should_stop(self, exec_log: str, code: str, constraints: dict) -> bool:
        """判断当前代码是否已足够好，可提前停止迭代。"""
        system_prompt = "你是质量评估助手。仅输出 JSON。判断当前代码是否已足够好可停止迭代。"
        user_content = (
            f"执行日志:\n{exec_log}\n\n"
            f"解析约束: {constraints}\n\n当前代码:\n{code}\n\n"
            "输出 JSON 字段: stop(布尔), reason(字符串)"
        )
        import json

        raw = self.client.complete(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            agent="OA",
            step="STOP_CHECK",
        )
        try:
            return bool(json.loads(raw.strip()).get("stop", False))
        except Exception:
            return False