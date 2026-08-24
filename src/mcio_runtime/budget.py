from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CompletionLedger:
    """Per-branch completion ledger with attributed prefix and emergency guards."""

    max_local_completions: int
    max_total_completions: int | None = None
    prefix_completions: int = 0
    prefix_provider_attempts: int = 0
    prefix_failed_attempts: int = 0
    prefix_usage_missing_calls: int = 0
    prefix_prompt_tokens: int = 0
    prefix_completion_tokens: int = 0
    prefix_elapsed_s: float = 0.0
    prefix_execute_count: int = 0
    provider_attempts: int = 0
    successful_completions: int = 0
    failed_attempts: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    execute_count: int = 0
    token_cap: int = 500_000
    wall_cap_s: float = 3600.0
    max_executes: int = 20
    started_at: float = field(default_factory=time.monotonic)
    usage_missing: bool = False
    usage_missing_calls: int = 0

    @property
    def total_completions(self) -> int:
        return self.prefix_completions + self.successful_completions

    @property
    def total_provider_attempts(self) -> int:
        return self.prefix_provider_attempts + self.provider_attempts

    @property
    def total_failed_attempts(self) -> int:
        return self.prefix_failed_attempts + self.failed_attempts

    @property
    def total_usage_missing_calls(self) -> int:
        return self.prefix_usage_missing_calls + self.usage_missing_calls

    @property
    def total_tokens(self) -> int:
        return (
            self.prefix_prompt_tokens
            + self.prefix_completion_tokens
            + self.prompt_tokens
            + self.completion_tokens
        )

    @property
    def elapsed_s(self) -> float:
        return self.prefix_elapsed_s + (time.monotonic() - self.started_at)

    def can_complete(self) -> bool:
        completion_ok = (
            self.total_completions < self.max_total_completions
            if self.max_total_completions is not None
            else self.successful_completions < self.max_local_completions
        )
        return (
            completion_ok
            and self.total_tokens < self.token_cap
            and self.elapsed_s < self.wall_cap_s
        )

    @property
    def total_execute_count(self) -> int:
        return self.prefix_execute_count + self.execute_count

    def can_execute(self) -> bool:
        return self.total_execute_count < self.max_executes and self.elapsed_s < self.wall_cap_s

    def record_attempt(self) -> None:
        self.provider_attempts += 1

    def record_success(self, *, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        self.successful_completions += 1
        self.prompt_tokens += int(prompt_tokens or 0)
        self.completion_tokens += int(completion_tokens or 0)

    def record_failure(self) -> None:
        self.failed_attempts += 1

    def record_usage_missing(self, count: int = 1) -> None:
        self.usage_missing = True
        self.usage_missing_calls += int(count)

    def record_execute(self) -> None:
        self.execute_count += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_local_completions": self.max_local_completions,
            "max_total_completions": self.max_total_completions,
            "prefix_completions": self.prefix_completions,
            "prefix_provider_attempts": self.prefix_provider_attempts,
            "prefix_failed_attempts": self.prefix_failed_attempts,
            "prefix_usage_missing_calls": self.prefix_usage_missing_calls,
            "local_completions": self.successful_completions,
            "total_completions": self.total_completions,
            "provider_attempts": self.provider_attempts,
            "total_provider_attempts": self.total_provider_attempts,
            "failed_attempts": self.failed_attempts,
            "total_failed_attempts": self.total_failed_attempts,
            "usage_missing": self.usage_missing,
            "usage_missing_calls": self.usage_missing_calls,
            "total_usage_missing_calls": self.total_usage_missing_calls,
            "prefix_prompt_tokens": self.prefix_prompt_tokens,
            "prefix_completion_tokens": self.prefix_completion_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "attributed_tokens": self.total_tokens,
            "token_cap": self.token_cap,
            "prefix_execute_count": self.prefix_execute_count,
            "execute_count": self.execute_count,
            "total_execute_count": self.total_execute_count,
            "max_executes": self.max_executes,
            "wall_cap_s": self.wall_cap_s,
            "elapsed_s": self.elapsed_s,
        }


class BudgetedClient:
    def __init__(self, client: Any, ledger: CompletionLedger):
        self.client = client
        self.ledger = ledger
        self._last_underlying_tokens = self._underlying_tokens()

    def _underlying_tokens(self) -> tuple[int, int]:
        summary = getattr(self.client, "consumption_summary", None)
        if not callable(summary):
            return 0, 0
        value = summary() or {}
        return int(value.get("prompt_tokens", 0)), int(value.get("completion_tokens", 0))

    def complete(self, messages, *, agent="", step="") -> str:
        if not self.ledger.can_complete():
            raise BudgetExceeded("completion, token, or wall budget exhausted")
        self.ledger.record_attempt()
        requests_before = getattr(self.client, "requests", None)
        missing_before = int(getattr(self.client, "usage_missing_calls", 0) or 0)
        try:
            raw = self.client.complete(messages, agent=agent, step=step)
        except Exception:
            requests_after = getattr(self.client, "requests", None)
            if isinstance(requests_before, int) and isinstance(requests_after, int):
                self.ledger.provider_attempts += max(0, requests_after - requests_before - 1)
            self.ledger.record_failure()
            raise
        requests_after = getattr(self.client, "requests", None)
        if isinstance(requests_before, int) and isinstance(requests_after, int):
            self.ledger.provider_attempts += max(0, requests_after - requests_before - 1)
        prompt_before, completion_before = self._last_underlying_tokens
        prompt_after, completion_after = self._underlying_tokens()
        self._last_underlying_tokens = (prompt_after, completion_after)
        self.ledger.record_success(
            prompt_tokens=max(0, prompt_after - prompt_before),
            completion_tokens=max(0, completion_after - completion_before),
        )
        missing_after = int(getattr(self.client, "usage_missing_calls", 0) or 0)
        if missing_after > missing_before:
            self.ledger.record_usage_missing(missing_after - missing_before)
            raise UsageMissing("provider usage missing; sample is invalid")
        if self.ledger.total_tokens > self.ledger.token_cap:
            raise BudgetExceeded("token budget exhausted after provider response")
        return raw


class BudgetExceeded(RuntimeError):
    pass



class UsageMissing(BudgetExceeded):
    pass
