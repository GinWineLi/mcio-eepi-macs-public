"""LLM 客户端封装：统一流式调用、上下文超限降载、消息压缩。

对应旧版 `src/main_generate_*.py` 中的 `call_macs_agent` 与
`iteration/version_three` 中的 `call_llm_optimizer_streaming`。
"""
from __future__ import annotations

import json
import time
from typing import Callable, Iterable, Optional

from openai import OpenAI

from ..config import LLMConfig, RunConfig

from ..budget import EmergencyBudgetExceeded


def estimate_tokens(text) -> int:
    """粗略 token 估算（约 4 字符/token）。"""
    if isinstance(text, (int, float)):
        return max(1, int(text) // 4)
    return max(1, len(str(text)) // 4)


def truncate_text(text, max_chars: int, from_tail: bool = False) -> str:
    """按字符数截断，保留前/后段并插入标记。"""
    if not isinstance(text, str):
        text = str(text)
    if len(text) <= max_chars:
        return text
    if max_chars <= 40:
        return text[:max_chars]
    marker = "\n\n...[TRUNCATED]...\n\n"
    keep = max_chars - len(marker)
    if keep <= 0:
        return text[:max_chars]
    return (marker + text[-keep:]) if from_tail else (text[:keep] + marker)


def compress_messages_for_retry(messages, target_chars: int) -> list:
    """上下文超限时，从最大 user 消息开始截断以降载。"""
    copied = [
        {"role": m.get("role", "user"), "content": str(m.get("content", ""))}
        for m in messages
    ]
    total = sum(len(m["content"]) for m in copied)
    if total <= target_chars:
        return copied
    user_idx = [i for i, m in enumerate(copied) if m["role"] == "user"] or list(range(len(copied)))
    while total > target_chars:
        idx = max(user_idx, key=lambda i: len(copied[i]["content"]))
        old = copied[idx]["content"]
        if len(old) <= 800:
            break
        copied[idx]["content"] = truncate_text(old, max(800, int(len(old) * 0.6)), from_tail=True)
        total = sum(len(m["content"]) for m in copied)
    return copied


def clean_model_output_to_code(raw_text: str) -> str:
    """从模型输出中提取最后一个 ```python ... ``` 代码块（去掉 thinking）。

    修复：代码块截止符 ``` 必须**独占一行**（后面是换行/行尾），
    避免把代码内部的 print(f"```generated_plan...") 里的 ``` 误当结束符。
    """
    import re

    if not isinstance(raw_text, str):
        raw_text = str(raw_text)
    text = re.sub(r" thinking[\s\S]*? response", "", raw_text, flags=re.IGNORECASE)
    # 截止符：\n``` 后必须是换行/行尾（独占一行），print(f"...```...") 不匹配
    blocks = re.findall(r"```python\b(.*?)\n```\s*\n", text, flags=re.DOTALL | re.IGNORECASE)
    if not blocks:
        blocks = re.findall(r"```python\b(.*?)\n```\s*$", text,
                           flags=re.DOTALL | re.IGNORECASE | re.MULTILINE)
    if blocks:
        return blocks[-1].strip()
    fallback = re.findall(r"```[\w-]*\s*([\s\S]*?)\n```\s*\n", text)
    if not fallback:
        fallback = re.findall(r"```[\w-]*\s*([\s\S]*?)\n```\s*$", text, flags=re.MULTILINE)
    if fallback:
        return fallback[-1].strip()
    text = re.sub(r"```python", "", text, flags=re.IGNORECASE).replace("```", "")
    return text.strip()


class LLMClient:
    """LLM 客户端，带上下文超限重试；记录每次调用的 usage（token 消耗）。"""

    def __init__(self, llm: LLMConfig, run: RunConfig, stream: Optional[Callable] = None):
        self.llm = llm
        self.run = run
        # SDK 隐式重试关闭；重试策略只由 complete() 的显式循环控制（1 次初始 + 最多 3 次显式重试）
        self._client = OpenAI(api_key=llm.api_key, base_url=llm.base_url, max_retries=0)
        # stream(text, *, agent, step) 可选，用于实时落盘日志
        self.stream = stream
        # usage 累计（用于消耗统计）
        self.consumption: dict = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self._consumption_log_path: Optional[str] = None  # 实时 token 日志（jsonl，每次调用一行）
        # P2 诊断计数：物理请求（初始+重试）与 usage 缺失次数
        self.requests = 0
        self.usage_missing_calls = 0
    def set_consumption_log(self, path: str) -> None:
        """启用实时 token 日志：每次调用追加一行 JSON 到 path（jsonl）。"""
        self._consumption_log_path = path

    def _log_consumption(self, agent: str, step: str, pt: int, ct: int) -> None:
        if not self._consumption_log_path:
            return
        import time as _t
        try:
            with open(self._consumption_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "ts": _t.time(), "agent": agent, "step": step,
                    "prompt_tokens": pt, "completion_tokens": ct,
                }, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def consumption_summary(self) -> dict:
        """返回累计 LLM 消耗（调用次数/输入输出 token）。"""
        return dict(self.consumption)

    def _emit(self, text: str, agent: str = "", step: str = ""):
        if self.stream:
            self.stream(text, agent=agent, step=step)

    def complete(self, messages: list, *, agent: str = "", step: str = "") -> str:
        """调用模型并返回完整输出（非流式）。

        说明：deepseek-v3.2 流式（stream=True）在长输出时提前断流且不报错，
        导致代码截断；改用非流式保证完整输出（实测 17k 字符完整返回）。

        重试策略（独立计数）：
        - 上下文超限（overflow）→ 降载压缩消息重试，最多 max_retry_on_overflow 次；
        - 429/5xx/超时等瞬时错误 → 指数退避重试，最多 max_llm_retries 次。
        """
        current = messages
        overflow_used = 0
        transient_used = 0
        while True:
            # 每次物理尝试前：计数 + 紧急 token 阈值检查
            self.requests += 1
            if self.consumption["total_tokens"] >= self.run.emergency_max_tokens:
                raise EmergencyBudgetExceeded(
                    f"provider token 累计 {self.consumption['total_tokens']} 超过紧急阈值 {self.run.emergency_max_tokens}")
            over_cap = False
            try:
                resp = self._client.chat.completions.create(
                    model=self.llm.model,
                    messages=current,
                    stream=False,
                    timeout=self.llm.timeout,
                    temperature=self.llm.temperature,
                    max_tokens=self.llm.max_tokens,
                )
                content = resp.choices[0].message.content or ""
                self._emit(content, agent=agent, step=step)
                # 记录 usage（OpenAI 兼容接口返回 usage 字段）
                u = getattr(resp, "usage", None)
                if u is not None:
                    pt = getattr(u, "prompt_tokens", 0) or 0
                    ct = getattr(u, "completion_tokens", 0) or 0
                    self.consumption["calls"] += 1
                    self.consumption["prompt_tokens"] += pt
                    self.consumption["completion_tokens"] += ct
                    self.consumption["total_tokens"] += pt + ct
                    self._log_consumption(agent, step, pt, ct)
                    over_cap = self.consumption["total_tokens"] > self.run.emergency_max_tokens
                else:
                    # 缺 provider usage：如实记录，不用估算 token 冒充实测
                    self.usage_missing_calls += 1
                    self._emit(f"\n[WARN] 本次调用缺少 provider usage（usage_missing #{self.usage_missing_calls}）\n",
                               agent=agent, step=step)
            except Exception as e:  # noqa: BLE001
                msg = str(e).lower()
                is_overflow = (
                    "maximum context length" in msg
                    or ("requested" in msg and "tokens" in msg)
                    or "code': 40" in msg
                )
                if is_overflow and overflow_used < self.run.max_retry_on_overflow:
                    overflow_used += 1
                    total = sum(len(str(m.get("content", ""))) for m in current)
                    target = max(6000, int(total * 0.65))
                    self._emit(f"\n[WARN] 上下文超限，降载重试 {overflow_used}: {total} -> {target}\n",
                               agent=agent, step=step)
                    current = compress_messages_for_retry(current, target)
                    continue
                if self._transient_error(msg) and transient_used < self.run.max_llm_retries:
                    transient_used += 1
                    wait = self.run.llm_retry_base ** transient_used
                    self._emit(f"\n[WARN] LLM 调用失败({str(e)[:80]})，{wait}s 后重试 {transient_used}\n",
                               agent=agent, step=step)
                    time.sleep(wait)
                    continue
                raise
            else:
                if over_cap:
                    raise EmergencyBudgetExceeded(
                        f"provider token 累计 {self.consumption['total_tokens']} 超过紧急阈值 {self.run.emergency_max_tokens}"
                    )
                return content

    @staticmethod
    def _transient_error(msg: str) -> bool:
        """判断是否为可重试的瞬时错误（429/5xx/超时/连接）。"""
        return any(k in msg for k in (
            "429", "rate limit", "too many requests",
            "5", "internal server", "service unavailable", "bad gateway",
            "timeout", "timed out", "connection", "temporarily", "try again",
        ))



        




def compact_json_string(data, max_chars: int) -> str:
    try:
        return truncate_text(json.dumps(data, ensure_ascii=False), max_chars)
    except Exception:
        return truncate_text(str(data), max_chars)

def parse_json_response(raw: str):
    """从 LLM 输出解析 JSON（兼容 ```json ... ``` 代码块包裹与前后杂讯）。"""
    import re as _re

    if not isinstance(raw, str):
        return None
    text = raw.strip()
    # 1) 提取 ```json ... ``` / ``` ... ``` 块；闭合 fence 必须行首独立，
    #    避免 code 字段内嵌的 ```schedule_json 提前截断匹配。
    m = _re.search(r"```(?:json)?\s*\n(.*?)(?m:^```\s*$)", text)
    if m:
        text = m.group(1).strip()
    # 2) 找第一个 { 到最后一个 }
    s, e = text.find("{"), text.rfind("}")
    if s >= 0 and e > s:
        text = text[s : e + 1]
    try:
        return json.loads(text)
    except Exception:
        return None
