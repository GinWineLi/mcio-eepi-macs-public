"""EEPI 环境状态数据类。

论文对应：
- ES_0 = ⟨S_o^0, S_r^0, S_h^0⟩（初始化，无历史）
- ES_t = ⟨S_o, S_r, S_h, ΔS_t⟩（t≥1，含状态差异）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class StateComponent:
    """环境状态分量（S_o / S_r / S_h / ΔS）。"""

    observations: Dict[str, Any] = field(default_factory=dict)   # S_o：可观测环境属性
    requirements: Dict[str, Any] = field(default_factory=dict)   # S_r：需求相关信号
    history: List[Dict[str, Any]] = field(default_factory=list)  # S_h：历史建模草案与求解反馈
    delta: Dict[str, Any] = field(default_factory=dict)          # ΔS：相邻轮状态变化


@dataclass
class EnvironmentState:
    """环境状态 ES_t。"""

    round: int = 0
    observations: Dict[str, Any] = field(default_factory=dict)
    requirements: Dict[str, Any] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)
    delta: Dict[str, Any] = field(default_factory=dict)

    @property
    def delta_norm(self) -> float:
        """状态变化量范数 ||ΔS||（用于决定建模指令粒度）。"""
        if not self.delta:
            return 0.0
        # 简单实现：数值变化量绝对值之和；后续可扩展为向量范数
        s = 0.0
        for v in self.delta.values():
            if isinstance(v, (int, float)):
                s += abs(float(v))
        return s

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round": self.round,
            "observations": self.observations,
            "requirements": self.requirements,
            "history": self.history,
            "delta": self.delta,
        }