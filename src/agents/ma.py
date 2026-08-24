"""MA：建模智能体。
论文对应：Y^(q) = F_code(M^(q))，把结构化规格 + 约束集 C 转为可执行的
Pyomo/SCIP 求解器代码，并可按 OA 指导调整目标权重与结构系数。
"""
from __future__ import annotations

from ..config import RunConfig
from ..llm.client import LLMClient, clean_model_output_to_code, compact_json_string
from ..prompts.common import load_common_core
from .macs_shared import SHARED_SYSTEM_PROMPT

class ModelingAgent:
    """建模智能体：生成/修复完整优化代码。"""

    def __init__(self, client: LLMClient, run: RunConfig, *,
                 prompt_mode: str = "role", strip_contracts: bool = False):
        """prompt_mode: role=角色专用 system prompt；shared=共用 SHARED_SYSTEM_PROMPT。
        strip_contracts: shared_full 消融——去掉 user 侧角色输出协议。
        默认参数保持旧行为兼容。
        """
        self.client = client
        self.run = run
        self.prompt_mode = prompt_mode
        self.strip_contracts = strip_contracts
        if prompt_mode == "shared":
            self.system_prompt = SHARED_SYSTEM_PROMPT
        else:
            self.system_prompt = (
                load_common_core()
                + "\n\n"
                + (
                    "你是一个建模智能体（MA）。使用 Pyomo 建立数学模型，必须包含"
                    "'optimal solution found' 打印。代码必须以 ```python ``` 包裹，"
                    "中间不允许有不符合代码规范的字符。"
                    "**输出必须高度精简**：禁止输出任何注释（# 注释与 docstring 一律删除），"
                    "删除所有空行，保留数据获取/建模/求解/生成计划的核心结构，"
                    "目标控制在 300 行以内，确保完整输出不被截断。"
                )
            )
    @staticmethod
    def _build_entities_section(constraints: dict) -> str:
        """将当前任务解析出的明确实体要求作为数据约束传给建模器。"""
        attrs = constraints.get("_p3_required_attractions") or []
        rests = constraints.get("_p3_required_restaurants") or []
        if not attrs and not rests:
            return ""
        lines = ["\n【当前任务明确要求的实体（必须满足）】"]
        if attrs:
            lines.append("景点：使用下面给出的公开数据 ID 建立包含约束，不要把可能为空的名称关键词集合直接用于硬约束：")
            for e in attrs:
                lines.append(f"  - {e.get('name', '')} ({e.get('id', '')})")
        if rests:
            lines.append("餐厅：使用下面给出的公开数据 ID 建立包含约束，不要把可能为空的名称关键词集合直接用于硬约束：")
            for e in rests:
                lines.append(f"  - {e.get('name', '')} ({e.get('id', '')})")
        lines.append("其余约束见下方 JSON，并以当前任务和 rules.md 为准。")
        return "\n".join(lines)

    def generate(
        self,
        question: str,
        rule_text: str,
        constraints: dict,
        current_code: str = "",
        oa_summary: str = "",
        constraints_text: str = "",
    ) -> str:
        """生成或修复建模代码。

        constraints_text: no_structured_messages 消融时传入自由文本约束内容，
        代替结构化 constraints JSON 注入 prompt；为空时保持原行为（compact_json_string）。
        attempt==0 时首次建模；否则根据 OA 反馈修复。
        返回清洗后的纯 Python 代码字符串。
        """
        # Output contract shared by initial generation and repair.
        out_contract = (
            "【输出结构契约】（必须遵守）：",
            "生成的旅行计划必须遵守 rules.md 和以下字段契约；不得随意改名、删字段或改变嵌套。",
            "1) 顶层包含 budget/peoples/travel_days/origin_city/destination_city/start_date/end_date/daily_plans/departure_trains/back_trains；",
            "2) 日期使用 YYYY年MM月DD日，并保持零填充；",
            "3) daily_plans 长度等于 travel_days，每天包含 date/cost/cost_time/hotel/attractions/restaurants/transport；",
            "4) 最后一天 hotel 为字符串 \"null\"，其余住宿日为对象；attractions 为单个对象；restaurants 为 [{\"restaurant\": {...}}]；",
            "5) transport 为包含 mode/cost/duration 的对象，且最后一天也必须输出非空交通对象；",
            "6) departure_trains/back_trains 为包含车次及起终点标识的单个对象，并从求解结果写入计划；",
            "7) 预算字段只复制当前任务的预算要求：无预算时为 0 并且不得凭空添加总成本预算约束；有预算时必须加入相应总成本约束；",
            "8) 目标函数应包含当前任务要求的目标分量，不得添加题目未要求的固定目标、阈值或惩罚；",
            "9) 点名实体和偏好必须依据当前任务与公开 API 建模，优先使用实体 ID，避免可能为空的关键词过滤硬约束；",
            "10) 修复代码时保留当前任务与 rules.md 要求的约束，不因重写静默删除约束；只修改建模/求解逻辑，输出仍遵守本契约。",
        )
        out_text = "\n".join(out_contract)
        if self.prompt_mode == "shared" and not self.strip_contracts:
            out_text += (
                "\n【本角色输出协议】当前角色是 MA：输出可执行 Python 代码，"
                "必须保留并打印 'optimal solution found'，代码用 ```python``` 包裹。"
            )
        entities_section = self._build_entities_section(constraints)
        # no_structured_messages：自由文本约束内容优先；否则保持原结构化 JSON 注入
        constraints_repr = constraints_text or compact_json_string(constraints, 1000)
        if current_code:
            user_content = (
                f"【上一轮执行日志】：\n{oa_summary}\n\n"
                f"{out_text}\n\n"
                f"{entities_section}\n\n"
                f"【规则】：\n{rule_text}\n\n【约束】：\n{constraints_repr}\n\n"
                f"【报错反馈】：\n{oa_summary}\n\n【原始代码】：\n{current_code}"
            )
            step = "REPAIR"
        else:
            user_content = (
                "请根据当前任务、公开 API 数据和 rules.md 生成完整可执行代码，不要使用外部样例或隐藏信息：\n"
                f"{out_text}\n\n"
                f"{entities_section}\n\n"
                f"【规则】：\n{rule_text}\n\n【约束】：\n{constraints_repr}"
            )
            step = "INITIAL_GEN"
        raw = self.client.complete(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_content},
            ],
            agent="MA",
            step=step,
        )
        return clean_model_output_to_code(raw)