"""CPA：约束解析智能体。

论文对应：C_imp = F_parse(T_imp, I_T)，把隐式语义约束转为数学上明确
的约束（c_i(x) ~ b_i, ~ ∈ {=, ≤, ≥}），并补充 EEPI 遗漏的实体与约束。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..config import RunConfig
from ..llm.client import LLMClient, parse_json_response
from .macs_shared import SHARED_SYSTEM_PROMPT


@dataclass
class ParsedConstraints:
    """CPA 输出：结构化约束解析结果。"""

    constraints: List[Dict[str, Any]] = field(default_factory=list)
    objective: str = ""
    entities: List[str] = field(default_factory=list)   # 需要从环境检索的实体
    hard_constraints: List[str] = field(default_factory=list)  # 硬约束（不可放宽）
    soft_preferences: List[str] = field(default_factory=list)  # 软偏好
    assumptions: List[str] = field(default_factory=list)
    raw_response: str = ""
    # no_structured_messages 消融：CPA 输出自由文本摘要时保留原文，不做结构化误读
    message_text: str = ""
    # 审查#7（2026-08）：餐厅点名实体名（restaurant_preferences），与 attraction_preferences 对称；
    # 兼容 dict（{"names": [...]}/{"restaurants": [...]}）与 list 两种 LLM 返回
    restaurant_preferences: List[str] = field(default_factory=list)
    # 审查#2（2026-08）：mode 过滤说明（cpa_no_implicit 丢弃 assumptions、未注入 rule_text 等），
    # 随 constraints.json 落盘作为 trace，供来源可追溯
    filter_note: str = ""
    # P-3（2026-08-07）：从 LLM JSON 抽取的丰富字段（此前只留 raw_response，结构化字段丢失）
    restaurant_cuisine: List[str] = field(default_factory=list)   # 食物类型/菜系/推荐菜
    attraction_preferences: List[str] = field(default_factory=list)  # 点名景点（名称）
    hotel_rating: Optional[float] = None                            # 酒店评分下限
    budget_mode: str = ""                                         # limited/unlimited

class ConstraintParsingAgent:
    """约束解析智能体：把任务描述 + 规则解析为结构化约束。"""

    def __init__(self, client: LLMClient, run: RunConfig, *,
                 parse_mode: str = "full", message_mode: str = "structured",
                 prompt_mode: str = "role", strip_contracts: bool = False):
        """MACS 细粒度消融 mode（research/macs-ablation/design.md §3）。

        parse_mode: full=完整解析；no_implicit=只输出题面明确约束+实体，禁止语义推断；
                    entity_only=只保留 entities 与 attraction_preferences，其余字段清空。
        message_mode: structured=输出 JSON；unstructured=保留自由文本为 message_text，不做结构化误读。
        prompt_mode: role=角色专用 system prompt；shared=三角色共用 SHARED_SYSTEM_PROMPT。
        strip_contracts: shared_full 消融——连 user 侧角色输出协议也去掉（完全同 Prompt）。
        默认参数保持旧行为兼容。
        """
        self.client = client
        self.run = run
        self.parse_mode = parse_mode
        self.message_mode = message_mode
        self.prompt_mode = prompt_mode
        self.strip_contracts = strip_contracts
        if prompt_mode == "shared":
            self.system_prompt = SHARED_SYSTEM_PROMPT
        else:
            self.system_prompt = (
                "你是精准的约束解析智能体（CPA）。根据用户问题输出 JSON 参数。"
                "思考无需输出，中间过程不超过 500 字，JSON 内容不计入。"
            )
            if parse_mode == "no_implicit":
                self.system_prompt += (
                    "【消融模式 cpa_no_implicit】只输出题目明确出现的约束与实体，禁止语义推断："
                    "不得补充题面未出现的预算/天数/人数/评分/每日次数等隐含约束。"
                )
            elif parse_mode == "entity_only":
                self.system_prompt += (
                    "【消融模式 cpa_entity_only】只输出 entities 与 attraction_preferences 字段，"
                    "其余字段一律输出空值（约束/目标/评分/预算由确定性通道兜底）。"
                )
            if message_mode == "unstructured":
                self.system_prompt += (
                    "【消融模式 no_structured_messages】直接输出自由文本摘要，不要输出 JSON。"
                )

    def parse(self, question: str, rule_text: str = "") -> ParsedConstraints:
        """解析任务约束。

        输入：
        - question: 任务自然语言描述
        - rule_text: 建模/编码规则
        输出：ParsedConstraints

        审查#2（2026-08）：cpa_no_implicit / cpa_entity_only 下**不注入 rule_text**——
        rule.md 预定义规则是独立通道（设计决策 1，直接进 MA 的 rule_full），不归 CPA；
        CPA 的 user prompt 在该 mode 只含系统固定的格式说明 + 题面解析指令。
        """
        _inject_rule = self.parse_mode not in ("no_implicit", "entity_only")
        user_content = (
            (f"规则：{rule_text}\n" if _inject_rule else "")
            + f"任务：{question}"
        )
        if self.prompt_mode == "shared" and not self.strip_contracts:
            user_content += (
                "\n\n【本角色输出协议】当前角色是 CPA：根据任务输出 JSON 参数；"
                "字段必须可被程序解析，不输出思考过程。"
            )
        raw = self.client.complete(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_content},
            ],
            agent="CPA",
            step="PARSE",
        )
        if self.message_mode == "unstructured":
            # no_structured_messages：保留自由文本原文，不得把文本误当结构化实体/约束
            return ParsedConstraints(message_text=raw, raw_response=raw)
        try:
            data = parse_json_response(raw) or {}
            # P-3（2026-08-07）：从 LLM JSON 抽取丰富字段（键名多版本兼容，覆盖广）
            _rp = data.get("restaurant_preferences")
            if isinstance(_rp, list):
                # 审查#7：list 形式（LLM 直接返回餐厅名数组）
                _rest_names = [str(x) for x in _rp]
                _cuisine = (data.get("cuisine") or data.get("recommended_food")
                            or data.get("food_preferences") or [])
            elif isinstance(_rp, dict):
                # dict 形式：{"names"/"restaurants": [...]} 或旧格式 {"cuisine": [...]}
                _rest_names = (_rp.get("names") or _rp.get("restaurants")
                               or _rp.get("name") or [])
                _cuisine = (_rp.get("cuisine") or _rp.get("food") or data.get("cuisine")
                            or data.get("recommended_food") or data.get("food_preferences") or [])
            else:
                _rest_names = []
                _cuisine = (data.get("cuisine") or data.get("recommended_food")
                            or data.get("food_preferences") or [])
            if isinstance(_rest_names, str):
                _rest_names = [_rest_names]
            _hp = data.get("hotel_preferences") or {}
            _attrs = (data.get("attraction_preferences") or data.get("want_attractions")
                      or data.get("attractions") or [])
            if isinstance(_attrs, str):
                _attrs = [_attrs]
            _rating = _hp.get("rating") or data.get("min_rating")
            _budge = (data.get("budget_rule") or data.get("budget_mode") or "")
            parsed = ParsedConstraints(
                constraints=data.get("constraints", []),
                objective=data.get("objective", ""),
                entities=data.get("entities", []),
                hard_constraints=data.get("hard_constraints", []),
                soft_preferences=data.get("soft_preferences", []),
                assumptions=data.get("assumptions", []),
                raw_response=raw,
                restaurant_preferences=[str(x) for x in _rest_names],
                restaurant_cuisine=[str(x) for x in _cuisine],
                attraction_preferences=[str(x) for x in _attrs],
                hotel_rating=float(_rating) if _rating is not None else None,
                budget_mode=str(_budge),
            )
        except Exception:
            return ParsedConstraints(raw_response=raw)
        if self.parse_mode == "entity_only":
            # cpa_entity_only：只保留实体字段（含餐厅点名实体名），其余非实体结构化字段清空
            parsed.constraints = []
            parsed.objective = ""
            parsed.hard_constraints = []
            parsed.soft_preferences = []
            parsed.assumptions = []
            parsed.restaurant_cuisine = []
            parsed.hotel_rating = None
            parsed.budget_mode = ""
            parsed.filter_note = (
                "cpa_entity_only: 仅保留 entities/attraction_preferences/restaurant_preferences；"
                "约束/目标/评分/预算由 env_state + EEPI 初始代码兜底（设计决策 2）"
            )
        elif self.parse_mode == "no_implicit":
            # cpa_no_implicit（审查#2/#7）：对返回 JSON 做最小显式过滤——
            # 自然语言的『语义推断』无法可靠分类，因此采用最小明确规则：
            # 1) 丢弃 assumptions（该字段即语义推断的容器）；
            # 2) 其余字段保留结构（题面明确字段/实体），不静默回填隐式字段；
            # 3) 深层约束字符串分类留待 trace 人工核对（OA 题目原文 + EEPI 初始代码仍会携带约束）。
            parsed.assumptions = []
            parsed.filter_note = (
                "cpa_no_implicit: 未注入 rule_text；assumptions 已过滤；"
                "其余字段保留结构（语义推断无法可靠分类，采用最小显式规则）"
            )
        return parsed
