from __future__ import annotations

import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from src.scheduling2.artifacts import write_json, write_jsonl
from .budget import BudgetExceeded, BudgetedClient, CompletionLedger, UsageMissing
from src.budget import EmergencyBudgetExceeded
from src.mcio_runtime.mysql_dataset import load_domain_record
from .methods import EEPIMACSScheduling
from .methods.base import public_feedback
from src.scheduling2.schema import EnvironmentDelta, EnvironmentView
from .session import SchedulingSession
from src.scheduling2.verifier import verify_schedule

DOMAIN = "scheduling"
SCENARIOS = ("static", "machine_unavailability", "late_added_job", "objective_change", "release_time")

METHODS = {
    "eepi_macs": EEPIMACSScheduling,
}


def _completion_cap(method_name: str) -> int:
    return 10


def _method_instance(name: str, client: Any):
    try:
        return METHODS[name](client)
    except KeyError as exc:
        raise ValueError(f"unknown scheduling method: {name}") from exc


def _feedback(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    return public_feedback(record.get("verification"))


def _step_method(
    method: Any,
    session: SchedulingSession,
    *,
    max_steps: int,
    stop_after_first_execute: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    ledger = getattr(method.client, "ledger", None)
    for _ in range(max_steps):
        if ledger is not None and (ledger.elapsed_s >= ledger.wall_cap_s or not ledger.can_execute()):
            state = method._require_state()
            state.done = True
            state.stop_reason = "budget_exceeded"
            break
        try:
            action = method.next_action()
        except UsageMissing:
            state = method._require_state()
            state.done = True
            state.stop_reason = "usage_missing"
            break
        except BudgetExceeded:
            state = method._require_state()
            state.done = True
            state.stop_reason = "budget_exceeded"
            break
        except EmergencyBudgetExceeded:
            state = method._require_state()
            state.done = True
            state.stop_reason = "budget_exceeded"
            break
        if action.kind == "done":
            break
        if action.kind == "environment":
            observation = json.dumps(session.observe(), ensure_ascii=False, sort_keys=True)
            method.observe(observation)
            continue
        if action.kind == "none":
            method.observe(action.observation)
            continue
        if action.kind == "execute":
            if ledger is not None and not ledger.can_execute():
                state = method._require_state()
                state.done = True
                state.stop_reason = "budget_exceeded"
                break
            record = session.execute(action.code).to_dict()
            record["local_completion_index"] = method._require_state().completion_count
            ledger = getattr(method.client, "ledger", None)
            if ledger is not None:
                ledger.record_execute()
            records.append(record)
            method.on_execution(record, finish=action.finish)
            if stop_after_first_execute or action.finish:
                break
            continue
        raise ValueError(f"unsupported method action: {action.kind}")
    summary = method.summary()
    return (records[-1] if records else None), records


def _status(method: Any, record: dict[str, Any] | None) -> str:
    summary = method.summary()
    if summary.get("stop_reason") == "usage_missing":
        return "usage_missing"
    if summary.get("stop_reason") in {"completion_cap", "budget_exceeded", "macs_cap"}:
        return "budget_exceeded"
    if record and record.get("code"):
        return "finished_with_code"
    return "no_final_code"


def _write_episode_artifacts(
    episode_dir: Path,
    episode: dict[str, Any],
    records: list[dict[str, Any]],
    final_record: dict[str, Any] | None,
    method: Any,
    *,
    inherited_records: list[dict[str, Any]] | None = None,
    budget: CompletionLedger | None = None,
    session_id: str | None = None,
    final_execution: dict[str, Any] | None = None,
    parent_session_id: str | None = None,
) -> None:
    episode_dir.mkdir(parents=True, exist_ok=True)
    inherited_records = inherited_records or []
    write_json(episode_dir / "public_instance.json", episode["v1"] if episode.get("v1") else episode["v0"])
    if episode.get("public_event"):
        write_json(episode_dir / "environment_delta.json", episode["public_event"])
    if episode.get("stale"):
        write_json(episode_dir / "stale.json", episode["stale"])
    if inherited_records:
        write_json(episode_dir / "inherited_executions.json", inherited_records)
    for index, record in enumerate(records, start=1):
        write_json(episode_dir / "executions" / f"step_{index:02d}.json", record)
    if final_record and final_record.get("code"):
        (episode_dir / "code").mkdir(parents=True, exist_ok=True)
        (episode_dir / "code" / "final.py").write_text(final_record["code"], encoding="utf-8")
    write_json(episode_dir / "verification.json", (final_record or {}).get("verification", {}))
    ledger = budget or getattr(method.client, "ledger", None)
    if ledger is not None:
        write_json(episode_dir / "budget.json", ledger.to_dict())
    write_json(
        episode_dir / "status.json",
        {
            "status": _status(method, final_record),
            "episode_id": episode["episode_id"],
            "method": method.name,
            "session_id": session_id,
            "final_execution": final_execution or ({
                "source": "local",
                "execution_index": final_record.get("execution_index") if final_record else None,
            } if final_record else None),
            "parent_session_id": parent_session_id,
            "method_summary": method.summary(),
            "execution_count": len(inherited_records) + len(records),
            "inherited_execution_count": len(inherited_records),
            "local_execution_count": len(records),
            "budget": ledger.to_dict() if ledger is not None else {},
        },
    )
    write_jsonl(episode_dir / "trace.jsonl", method.summary().get("history", []))



def _write_no_parent_artifacts(
    episode_dir: Path,
    episode: dict[str, Any],
    verification: dict[str, Any],
    budget: dict[str, Any],
    method_name: str,
    reason: str,
) -> None:
    episode_dir.mkdir(parents=True, exist_ok=True)
    write_json(episode_dir / "public_instance.json", episode["v1"] if episode.get("v1") else episode["v0"])
    if episode.get("public_event"):
        write_json(episode_dir / "environment_delta.json", episode["public_event"])
    if episode.get("stale"):
        write_json(episode_dir / "stale.json", episode["stale"])
    write_json(episode_dir / "verification.json", verification)
    write_json(episode_dir / "budget.json", budget)
    write_json(
        episode_dir / "status.json",
        {
            "status": reason,
            "episode_id": episode["episode_id"],
            "method": method_name,
            "method_summary": {},
            "execution_count": 0,
            "inherited_execution_count": 0,
            "local_execution_count": 0,
            "budget": budget,
        },
    )
    write_jsonl(episode_dir / "trace.jsonl", [{"type": "fork_skipped", "reason": reason}])


def _branch_method(
    method_name: str,
    client: Any,
    view: EnvironmentView,
    delta: dict[str, Any] | None,
    *,
    seed_code: str,
    seed_feedback: dict[str, Any] | None,
    seed_history: list[dict[str, Any]],
    prefix_completions: int,
    local_cap: int,
    prefix_provider_attempts: int = 0,
    prefix_failed_attempts: int = 0,
    prefix_usage_missing_calls: int = 0,
    prefix_prompt_tokens: int = 0,
    prefix_completion_tokens: int = 0,
    prefix_elapsed_s: float = 0.0,
    prefix_execute_count: int = 0,
    question: str = "",
) -> tuple[Any, CompletionLedger]:
    ledger = CompletionLedger(
        max_local_completions=local_cap,
        prefix_completions=prefix_completions,
        prefix_provider_attempts=prefix_provider_attempts,
        prefix_failed_attempts=prefix_failed_attempts,
        prefix_usage_missing_calls=prefix_usage_missing_calls,
        prefix_prompt_tokens=prefix_prompt_tokens,
        prefix_completion_tokens=prefix_completion_tokens,
        prefix_elapsed_s=prefix_elapsed_s,
        prefix_execute_count=prefix_execute_count,
    )
    method = _method_instance(method_name, BudgetedClient(client, ledger))
    method.start(
        view,
        delta,
        seed_code=seed_code,
        seed_feedback=seed_feedback,
        seed_history=seed_history,
        question=question,
    )
    return method, ledger


def run_method_base(
    method_name: str,
    base_id: str,
    client: Any,
    *,
    frozen_root: Path,
    output_root: Path,
    timeout_s: float = 3600.0,
    max_rounds: int | None = None,
) -> dict[str, Any]:
    """Run one method on one base; fork immediately after the first parent execution."""
    started = time.time()
    cap = max_rounds if max_rounds is not None else _completion_cap(method_name)
    records_by_scenario = {
        scenario: load_domain_record(
            frozen_root, DOMAIN, f"{base_id.upper()}__{scenario}"
        )
        for scenario in SCENARIOS
    }
    static_record = records_by_scenario["static"]
    static_episode = static_record["episode"]
    static_reference = static_record["reference"]
    _tasks = [record["task"] for record in records_by_scenario.values()]
    _questions = {str(t["question_id"]): t["question"] for t in _tasks}
    parent_view = EnvironmentView.from_dict(static_episode["v0"])
    parent_session = SchedulingSession(
        session_id=f"{base_id.upper()}__{method_name}__parent",
        episode_id=static_episode["episode_id"],
        view=parent_view,
        reference=static_reference,
    )
    parent_ledger = CompletionLedger(max_local_completions=cap)
    parent_method = _method_instance(method_name, BudgetedClient(client, parent_ledger))
    parent_method.start(parent_view, question=_questions.get(static_episode["episode_id"], ""))
    parent_record, parent_records = _step_method(parent_method, parent_session, max_steps=32, stop_after_first_execute=True)
    parent_summary = parent_method.summary()

    base_dir = output_root / method_name / base_id.upper()
    parent_dir = base_dir / "parent"
    write_json(
        parent_dir / "checkpoint.json",
        {
            "method": method_name,
            "base_id": base_id.upper(),
            "first_record": parent_record,
            "method_summary": parent_summary,
            "budget": parent_ledger.to_dict(),
        },
    )
    write_json(parent_dir / "snapshot.json", {"view": static_episode["v0"], "first_record": parent_record})
    write_json(parent_dir / "budget.json", parent_ledger.to_dict())
    write_jsonl(parent_dir / "trace.jsonl", parent_summary.get("history", []))
    if parent_record and parent_record.get("code"):
        (parent_dir / "code").mkdir(parents=True, exist_ok=True)
        (parent_dir / "code" / "first.py").write_text(parent_record["code"], encoding="utf-8")
    write_json(parent_dir / "execution.json", parent_record or {"status": "no_final_code"})
    write_json(parent_dir / "verification.json", (parent_record or {}).get("verification", {}))

    results: dict[str, Any] = {"base_id": base_id.upper(), "method": method_name, "episodes": {}}
    for scenario in SCENARIOS:
        if scenario == "static":
            episode = static_episode
            reference = static_reference
            stale = static_record["stale"]
            view = EnvironmentView.from_dict(episode["v0"])
        else:
            record = records_by_scenario[scenario]
            episode = record["episode"]
            reference = record["reference"]
            stale = record["stale"]
            view = EnvironmentView.from_dict(episode["v1"])
        episode_dir = base_dir / "episodes" / scenario
        if not parent_record:
            child_ledger = CompletionLedger(
                max_local_completions=cap,
                prefix_completions=parent_ledger.successful_completions,
                prefix_provider_attempts=parent_ledger.provider_attempts,
                prefix_failed_attempts=parent_ledger.failed_attempts,
                prefix_usage_missing_calls=parent_ledger.usage_missing_calls,
                prefix_prompt_tokens=parent_ledger.prompt_tokens,
                prefix_completion_tokens=parent_ledger.completion_tokens,
                prefix_elapsed_s=parent_ledger.elapsed_s,
                prefix_execute_count=parent_ledger.execute_count,
            )
            parent_stop_reason = parent_summary.get("stop_reason")
            failure_reason = (
                parent_stop_reason
                if parent_stop_reason in {"usage_missing", "budget_exceeded"}
                else "no_parent_execute"
            )
            failure_class = {
                "usage_missing": "USAGE_MISSING",
                "budget_exceeded": "BUDGET_EXCEEDED",
            }.get(failure_reason, "NO_PARENT_EXECUTE")
            failed_verification = verify_schedule(
                view,
                {"execution_class": failure_class},
                reference=reference,
                stale=stale,
            ).to_dict()
            _write_no_parent_artifacts(
                episode_dir,
                episode,
                failed_verification,
                child_ledger.to_dict(),
                method_name,
                failure_reason,
            )
            results["episodes"][scenario] = {
                "episode_id": episode["episode_id"],
                "status": failure_reason,
                "verification": failed_verification,
                "execution_count": 0,
                "budget": child_ledger.to_dict(),
            }
            continue
        if scenario == "static":
            static_session = parent_session.fork(
                session_id=f"{base_id.upper()}__{method_name}__static",
                episode_id=episode["episode_id"],
                view=view,
                delta=None,
                reference=reference,
                stale=stale,
            )
            ledger = CompletionLedger(
                max_local_completions=cap,
                max_total_completions=cap,
                prefix_completions=parent_ledger.successful_completions,
                prefix_provider_attempts=parent_ledger.provider_attempts,
                prefix_failed_attempts=parent_ledger.failed_attempts,
                prefix_usage_missing_calls=parent_ledger.usage_missing_calls,
                prefix_prompt_tokens=parent_ledger.prompt_tokens,
                prefix_completion_tokens=parent_ledger.completion_tokens,
                prefix_elapsed_s=parent_ledger.elapsed_s,
                prefix_execute_count=parent_ledger.execute_count,
            )
            method = _method_instance(method_name, BudgetedClient(client, ledger))
            if parent_method.state is None:
                raise RuntimeError("parent method state missing after Execute")
            method.state = copy.deepcopy(parent_method.state)
            method.state.view = view
            method.state.delta = None
            method.state.question = _questions.get(episode["episode_id"], "")
            method.state.done = True
            method.state.stop_reason = "forked_static_terminal"
            method.observe("forked_static_after_first_execute")
            final_record, records = parent_record, []
            inherited_records = [parent_record]
        else:
            session = parent_session.fork(
                session_id=f"{base_id.upper()}__{method_name}__{scenario}",
                episode_id=episode["episode_id"],
                view=view,
                delta=EnvironmentDelta.from_dict(episode["public_event"]),
                reference=reference,
                stale=stale,
            )
            method, ledger = _branch_method(
                method_name,
                client,
                view,
                episode["public_event"],
                seed_code=parent_record.get("code", ""),
                seed_feedback=_feedback(parent_record),
                seed_history=parent_summary.get("history", []),
                prefix_completions=parent_ledger.successful_completions,
                prefix_provider_attempts=parent_ledger.provider_attempts,
                prefix_failed_attempts=parent_ledger.failed_attempts,
                prefix_usage_missing_calls=parent_ledger.usage_missing_calls,
                prefix_prompt_tokens=parent_ledger.prompt_tokens,
                prefix_completion_tokens=parent_ledger.completion_tokens,
                prefix_elapsed_s=parent_ledger.elapsed_s,
                prefix_execute_count=parent_ledger.execute_count,
                local_cap=cap,
                question=_questions.get(episode["episode_id"], ""),
            )
            method.observe("forked_dynamic_after_first_execute")
            final_record, records = _step_method(method, session, max_steps=40)
            inherited_records = []
        _write_episode_artifacts(
            episode_dir,
            episode,
            records,
            final_record,
            method,
            inherited_records=inherited_records,
            budget=ledger,
            session_id=static_session.session_id if scenario == "static" else session.session_id,
            final_execution=({
                "source": "parent",
                "path": "../../parent/execution.json",
                "execution_index": parent_record.get("execution_index"),
                "session_id": parent_record.get("session_id"),
            } if scenario == "static" else ({
                "source": "local",
                "path": f"executions/step_{len(records):02d}.json",
                "execution_index": final_record.get("execution_index"),
                "session_id": final_record.get("session_id"),
            } if final_record else None)),
            parent_session_id=parent_session.session_id,
        )
        results["episodes"][scenario] = {
            "episode_id": episode["episode_id"],
            "status": _status(method, final_record),
            "verification": (final_record or {}).get("verification", {}),
            "execution_count": len(inherited_records) + len(records),
            "inherited_execution_count": len(inherited_records),
            "local_execution_count": len(records),
            "budget": ledger.to_dict(),
        }
        if time.time() - started > timeout_s:
            break
    results["elapsed_s"] = time.time() - started
    return results


def run_all(
    client_factory: Callable[[str, str], Any],
    *,
    frozen_root: Path,
    output_root: Path,
    bases: tuple[str, ...] = ("FT06", "LA01", "LA02"),
    methods: tuple[str, ...] = tuple(METHODS),
    max_workers: int = 1,
    max_rounds: int | None = None,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    tasks = [(method_name, base_id) for method_name in methods for base_id in bases]

    def _run_one(pair: tuple[str, str]) -> dict[str, Any]:
        method_name, base_id = pair
        client = client_factory(method_name, base_id)
        return run_method_base(
            method_name,
            base_id,
            client,
            frozen_root=frozen_root,
            output_root=output_root,
            max_rounds=max_rounds,
        )

    if max_workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            summary = list(pool.map(_run_one, tasks))
    else:
        summary = [_run_one(pair) for pair in tasks]
    write_json(output_root / "run_summary.json", {"rows": summary})
    return {"rows": summary}
