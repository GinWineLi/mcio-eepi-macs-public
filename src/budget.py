"""诊断协议共享常量与预算异常（无依赖，供 pipelines/llm/runner 复用，避免循环导入）。

语义：
- TERMINAL_STATES：每个 selected task 只允许一个终态。
  finished_with_code 只表示方法正式输出了候选代码，不表示执行/评分成功。
- 两个异常用于"防失控"紧急阈值；捕获方负责把任务置为对应终态。
"""
from __future__ import annotations

TERMINAL_STATES = (
    "finished_with_code",
    "no_final_code",
    "worker_exception",
    "timeout",
    "budget_exceeded",
    "usage_missing",
)


class CodeProcessBudgetExceeded(Exception):
    """单任务/单进程 algorithm code-process launch 次数超过共同紧急阈值。"""


class EmergencyBudgetExceeded(Exception):
    """provider-reported token 累计超过共同紧急阈值（500k）。"""
