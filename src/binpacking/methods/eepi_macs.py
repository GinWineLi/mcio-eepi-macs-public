from __future__ import annotations

import json

from .base import MethodAction
from .eepi import EEPIScheduling
from .utils import extract_code, parse_json
from ..prompts import base_system, view_prompt


class EEPIMACSScheduling(EEPIScheduling):
    name = "eepi_macs"
    completion_cap = 10
    eepi_cap = 5
    macs_cap = 5

    def start(self, *args, **kwargs) -> None:
        super().start(*args, **kwargs)
        state = self._require_state()
        state.phase = "eepi"
        state.eepi_count = 0
        state.macs_count = 0
        state.macs_role = "CPA"
        state.adjustment = ""
        state.stop_requested = False

    def _eepi_action(self) -> MethodAction:
        state = self._require_state()
        previous = state.current_code[-10000:] if state.current_code else "(none)"
        raw = self._complete(
            [
                {"role": "system", "content": base_system("EEPI phase of EEPI+MACS") + "\nEEPI itself must not call downstream agent roles. Return JSON only."},
                {
                    "role": "user",
                    "content": (
                        view_prompt(state.view, state.delta, json.dumps(state.feedback or {}, ensure_ascii=False), question=state.question)
                        + f"\n\nPrevious candidate code:\n{previous}\n"
                        + "Return JSON with instruction, complete code, stop, and reason."
                        + " Return {\"instruction\": {\"add\": [], \"mod\": [], \"delete\": []}, "
                        + "\"code\": \"complete Python code\", \"stop\": false, \"reason\": \"...\"}."
                        + " The code field must contain the complete single-file candidate."
                        + " The generated code MUST be fully runnable (all imports, no syntax errors) and print EXACTLY ONE ```schedule_json block. If the task mentions an event, the candidate MUST enforce it. EVERY item must be assigned to a bin; do not drop items."
                    ),
                },
            ],
            agent="EEPI",
            step=f"EEPI_{state.eepi_count + 1}",
        )
        state.eepi_count += 1
        data = parse_json(raw)
        code = extract_code(str(data.get("code", "")))
        if not code:
            # 模型有时直接返回裸 python 块而非 JSON——回退提取。
            code = extract_code(raw)
        if code:
            state.stop_requested = bool(data.get("stop", False))
            state.last_instruction = data.get("instruction", {})
            return MethodAction("execute", code=code, finish=False)
        return MethodAction("none", observation="eepi_parse_failed")
    def _macs_action(self) -> MethodAction:
        state = self._require_state()
        if state.macs_count >= self.macs_cap:
            state.done = True
            state.stop_reason = "macs_cap"
            return MethodAction("done")
        role = state.macs_role
        feedback = json.dumps(state.feedback or {}, ensure_ascii=False)
        if role == "CPA":
            prompt = "Analyze the current scheduling constraint failure and return a short adjustment JSON; do not write code."
        elif role == "MA":
            prompt = "Return JSON {\"code\": \"complete Python code\"} repairing the candidate according to the CPA adjustment and feedback. Return code that repairs the candidate to satisfy ALL constraints in the NL task, including any event, with EXACTLY ONE ```schedule_json marker. Keep every item assigned; never drop items."
        else:
            prompt = "Return JSON {\"stop\": true/false, \"reason\": \"...\"} judging whether the executed candidate is stable."
        raw = self._complete(
            [
                {"role": "system", "content": base_system(f"MACS {role}") + "\nThis is the MACS role call; keep the output JSON only."},
                {
                    "role": "user",
                    "content": view_prompt(state.view, state.delta, feedback, question=state.question)
                    + f"\n\nCurrent role: {role}\nCPA adjustment: {state.adjustment}\n"
                    + prompt
                },
            ],
            agent=role,
            step=f"MACS_{state.macs_count + 1}_{role}",
        )
        state.macs_count += 1
        data = parse_json(raw)
        if role == "CPA":
            state.adjustment = str(data.get("adjustment", data.get("reason", raw)))[:3000]
            state.macs_role = "MA"
            return MethodAction("none", observation="CPA adjustment received")
        if role == "MA":
            code = extract_code(str(data.get("code", "")))
            if not code:
                # 模型有时直接返回裸 python 块而非 JSON——回退提取。
                code = extract_code(raw)
            if code:
                return MethodAction("execute", code=code, finish=False)
            state.macs_role = "OA"
            return MethodAction("none", observation="MA code parse failed")
        stop = bool(data.get("stop", False))
        state.stop_reason = str(data.get("reason", "OA stop"))
        if stop or state.macs_count >= self.macs_cap:
            state.done = True
            return MethodAction("done")
        state.macs_role = "CPA"
        return MethodAction("none", observation="OA requests another MACS round")

    def next_action(self) -> MethodAction:
        state = self._require_state()
        if state.done:
            return MethodAction("done")
        if state.phase == "eepi":
            if state.eepi_count >= self.eepi_cap:
                state.phase = "macs"
                state.macs_role = "CPA"
                return self._macs_action()
            return self._eepi_action()
        return self._macs_action()

    def on_execution(self, record: dict, *, finish: bool = False) -> None:
        # EEPI stop transitions to MACS instead of terminating the combined method.
        super().on_execution(record, finish=False)
        state = self._require_state()
        if state.phase == "eepi":
            if state.stop_requested or state.eepi_count >= self.eepi_cap:
                state.phase = "macs"
                state.macs_role = "CPA"
        elif state.phase == "macs" and state.macs_role == "MA":
            if state.macs_count >= self.macs_cap:
                state.done = True
                state.stop_reason = "macs_last_ma"
            else:
                state.macs_role = "OA"
