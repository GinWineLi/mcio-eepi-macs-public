"""Role-free shared Agent used by the shared_full K=1/K=3 ablations."""
from __future__ import annotations

from ..config import RunConfig
from ..llm.client import LLMClient, clean_model_output_to_code


SHARED_FULL_SYSTEM_PROMPT = (
    "你是旅行规划优化系统中的通用代码改进智能体。"
    "严格按照用户消息中的任务、规则、当前代码和执行反馈生成下一版可执行 Python 代码。"
    "不要识别或扮演任何子角色，不输出分析过程或额外说明。"
)


class SharedIterationAgent:
    """Use one identical prompt template for every fixed iteration."""

    def __init__(self, client: LLMClient, run: RunConfig):
        self.client = client
        self.run = run
        self.system_prompt = SHARED_FULL_SYSTEM_PROMPT

    def generate(
        self,
        question: str,
        rule_text: str,
        current_code: str,
        execution_feedback: str,
        iteration: int,
        total_iterations: int,
    ) -> str:
        user_content = (
            f"【任务】\n{question}\n\n"
            f"【建模规则】\n{rule_text}\n\n"
            f"【当前候选代码】\n{current_code}\n\n"
            f"【最近一次执行反馈】\n{execution_feedback}\n\n"
            f"【迭代信息】\n当前是第 {iteration} 次改进，共 {total_iterations} 次。\n\n"
            "【输出要求】\n"
            "只输出完整、可执行的 Python 代码，并使用 ```python``` 包裹；"
            "必须保留当前代码的数据获取、建模、求解和 generated_plan 输出接口。"
        )
        raw = self.client.complete(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_content},
            ],
            agent="SHARED_FULL",
            step=f"ITERATION_{iteration}",
        )
        return clean_model_output_to_code(raw)
