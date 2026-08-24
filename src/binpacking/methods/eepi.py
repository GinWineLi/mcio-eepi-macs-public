from __future__ import annotations

import json

from .base import MethodAction, SchedulingMethod
from .utils import extract_code, parse_json
from ..prompts import base_system, view_prompt


class EEPIScheduling(SchedulingMethod):
    name = "eepi_r10"
    completion_cap = 10

    def next_action(self) -> MethodAction:
        state = self._require_state()
        if state.done:
            return MethodAction("done")
        previous = state.current_code[-10000:] if state.current_code else "(none)"
        raw = self._complete(
            [
                {"role": "system", "content": base_system("EEPI-R10") + "\nDo not call CPA, MA, EA, or OA roles. Return JSON only."},
                {
                    "role": "user",
                    "content": (
                        view_prompt(state.view, state.delta, json.dumps(state.feedback or {}, ensure_ascii=False), question=state.question)
                        + f"\n\nPrevious candidate code:\n{previous}\n"
                        + "Return {\"instruction\": {\"add\": [], \"mod\": [], \"delete\": []}, "
                        + "\"code\": \"complete Python code\", \"stop\": false, \"reason\": \"...\"}."
                        + " The code field must contain the complete single-file candidate."
                        + " The generated code MUST be fully runnable (all imports, no syntax errors) and print EXACTLY ONE ```schedule_json block. If the task mentions an event, the candidate MUST enforce it."
                    ),
                },
            ],
            agent="EEPI",
            step=f"PROPOSE_{state.completion_count + 1}",
        )
        data = parse_json(raw)
        code = extract_code(str(data.get("code", "")))
        if not code:
            # 模型常直接返回裸 python 块而非 JSON——回退直接提取（对齐 EEPI+MACS 的 EEPI 阶段）。
            code = extract_code(raw)
        if not code:
            return MethodAction("none", observation="json_or_code_parse_failed")
        state.stop_requested = bool(data.get("stop", False))
        state.last_instruction = data.get("instruction", {})
        return MethodAction("execute", code=code, finish=bool(data.get("stop", False)))
