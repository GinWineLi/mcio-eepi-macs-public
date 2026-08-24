"""MACS 多智能体协同求解器。

论文对应：Multi-Agent Collaborative Solver (MACS)
流程：CPA 约束解析 → MA 建模 → EA 执行验证 → OA 优化反馈 → 循环。
"""
from .cpa import ConstraintParsingAgent
from .ma import ModelingAgent
from .ea import ExecutionAgent
from .oa import OptimizationAgent

__all__ = [
    "ConstraintParsingAgent",
    "ModelingAgent",
    "ExecutionAgent",
    "OptimizationAgent",
]