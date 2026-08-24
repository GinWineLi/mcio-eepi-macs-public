"""MACS 共享常量：角色中性 system prompt。
公共评审包只保留 EEPI+MACS；共享 Prompt core 从一个文件加载，
领域差异通过运行时 rules.md 注入，而不是复制第二套方法提示。
"""
from __future__ import annotations

from ..prompts.common import load_common_core


SHARED_SYSTEM_PROMPT = load_common_core() + (
    "\n\n你是旅行规划任务多智能体协作系统（MACS）中的一个通用智能体。"
    "请基于用户提供的输入完成当前阶段任务，输出准确、清晰、可直接使用的结果。"
    "不要输出思考过程；严格按用户消息中的输出要求执行。"
 )
