"""EEPI 策略：环境感知增强规划迭代。

论文对应：Environment-aware Enhanced Planning Iteration (EEPI)
- 环境状态 ES_t = ⟨S_o, S_r, S_h, ΔS_t⟩
- 增量建模指令 I_t = ⟨I_add, I_mod, I_del⟩
- 通过 ApplyDel/ApplyAdd/ApplyMod 更新规格，执行反馈触发回溯。
"""
from .state import EnvironmentState, StateComponent
from .instruction import IncrementalInstruction
from .strategy import EEPIStrategy

__all__ = [
    "EnvironmentState",
    "StateComponent",
    "IncrementalInstruction",
    "EEPIStrategy",
]