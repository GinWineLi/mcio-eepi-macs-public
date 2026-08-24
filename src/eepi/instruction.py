"""EEPI 增量建模指令。

论文对应：I_t = F_ins(ES_t, I_{t-1}) = ⟨I_add, I_mod, I_del⟩
- add：添加新检索到的实体/参数
- mod：修改目标权重、约束阈值、变量定义域
- del：删除冗余或冲突部分
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class IncrementalInstruction:
    """增量建模指令。"""

    add: List[Dict[str, Any]] = field(default_factory=list)   # 新增元素
    mod: List[Dict[str, Any]] = field(default_factory=list)   # 修改现有组件
    delete: List[str] = field(default_factory=list)           # 删除冗余/冲突部分
    raw: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"add": self.add, "mod": self.mod, "delete": self.delete}

    def is_empty(self) -> bool:
        return not (self.add or self.mod or self.delete)