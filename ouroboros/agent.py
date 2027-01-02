"""Thin agent orchestrator around context, LLM loop, tools, memory, and review."""

from __future__ import annotations

from ouroboros.task_carrier import admitted_opening, conversation_origin, execution_kind, inline_execution

from ouroboros.config import runtime_setting

import logging
import os
import pathlib
import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

log = logging.getLogger(__name__)
_PROGRESS_ID_UNSET = object()

from ouroboros.utils import (
    append_jsonl,
    atomic_write_json,
    count_routing_lists,
    emit_log_event,
    error_fields,
    get_git_info,
    read_json_dict,
    safe_relpath,
    sanitize_task_for_event,
    utc_now_iso,
)
from ouroboros.budget_pause import BudgetPauseRequested
from ouroboros.usage_accounting import BudgetExceeded
from ouroboros.llm import LLMClient
from ouroboros.llm_attempt import PhysicalDispatchInterrupted, require_physical_dispatch_window
from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait, settle_execution_carry
from ouroboros.tools import ToolRegistry
from ouroboros.tools.registry import ToolContext
from ouroboros.memory import Memory
from ouroboros.context import build_llm_messages
from ouroboros.loop import _resolve_task_cost_ceiling, carried_inline_round_cap, load_saved_wake, run_llm_loop
from ouroboros.observability import task_timing_scope
from ouroboros.process_custody import current_custody_session_id
from ouroboros.agent_startup_checks import (
    validate_task_authority_sources,
    verify_restart,
    verify_system_state,
)
from ouroboros.agent_task_pipeline import apply_post_task_skip, build_review_context, emit_task_results
from ouroboros.task_finalization import (
    TERMINAL_ORIGIN_HOST_NOTICE, exception_notice, schedule_report_run, terminal_result_fields, unregistered_exception_answer,
)
from ouroboros.host_notice import fields as host_notice_fields, fixed_source, phrase
from ouroboros.history_retention import prepare_resume_drive
from ouroboros.terminal_time import (captured_task_attempt, displaced_handoff, executor_fields,
                                     mark_start_refusal, source_task_attempt)
from ouroboros.task_results import STATUS_RUNNING, write_task_result
from ouroboros.contracts.task_constraint import normalize_task_constraint
from ouroboros.consciousness_authority import apply_consciousness_authority, is_own_clock_wake
from ouroboros.contracts.task_contract import attach_task_contract
from ouroboros.outcomes import infra_failed_axes
from ouroboros import body_candidate, extension_late_result, mcp_task_session, route_choice, route_rules
from ouroboros import subagent_bootstrap, subagent_runtime
from ouroboros.subagents import (
    SubagentDispatch,
    effort_result_fields,
    envelope_from_task,  # noqa: F401 -- the agent module keeps its historical import surface for the dispatch leaf
)
from ouroboros.settings_setup_contract import resolve_total_budget_usd
from ouroboros.usage_origin import payer_root
from ouroboros.presence_message_facts import with_told_objective
from ouroboros.project_placement import live_card_origin_meta
from ouroboros.subagent_messages import TaskProgress, subagent_message_meta
from ouroboros.realtime_turn import prepare_turn_step, recovery_refusal, refuse_call_authority


_worker_boot_logged = False
_worker_boot_lock = threading.Lock()

# Re-exports under the historical names (B1/F7): the pair moved WHOLE to
# `subagent_dispatch_notes` at this module's size ceiling; the byte-pinned
# transport suite (and every other caller) keeps importing them from here.
from ouroboros.subagent_dispatch_notes import (  # noqa: E402
    dispatch_executor_note,
    executor_blocked_outcome,  # noqa: F401 -- the agent module keeps its historical import surface for the dispatch leaf
    _fill_executor_blocked_caps,
    _nanny_route_dispatched_for,
)


def _authority_source_terminal(refusal: Dict[str, Any], *, prepared: bool = False):
    # ``prepared``: its own context capture refused it, after any saved work was restored. A same-ID resume's tally is
    # cumulative and stays in that frozen source, so this attempt states none, never a zero (as ``context_capacity``).
    text = ("AUTHORITY_SOURCE_UNAVAILABLE: cannot begin substantive work for "
            f"{refusal.get('human_label') or 'this task'}. {refusal.get('detail') or ''}").strip()
    unknown = {"loop_evidence_unavailable": True} if prepared else {}
    reason = str(refusal.get("reason_code") or "authority_source_unavailable")  # the producer's own typed cause
    usage = {
        "execution_status": "infra_failed", "reason_code": reason,
        "authority_source_unavailable": refusal, "terminal_origin": TERMINAL_ORIGIN_HOST_NOTICE, **unknown,
    }
    mark_start_refusal(usage)
    return text, usage, {"reasoning_notes": [reason], "tool_calls": [], **unknown}


def _worker_immediate_stop(error: BaseException, waiter: Any) -> bool:
    """An owner's immediate Stop that ended a worker task: no worker-authored terminal before its
    confirmed death; the supervisor's cancellation kills and settles the task (``_handle_task_scoped``)."""
    from ouroboros.cancel_intents import STOP_POLICY_IMMEDIATE, active_intent, stop_policy

    if getattr(error, "control_reason", None) != "cancelled" or waiter is None or not waiter.worker_slot_held:
        return False
    intent = active_intent(waiter.canonical_root, waiter.task_id)
    return isinstance(intent, dict) and stop_policy(intent) == STOP_POLICY_IMMEDIATE


def _task_exception_terminal(env: Any, task: Dict[str, Any], exc: Exception, drive_logs: pathlib.Path,
                             *, keep_terminal: bool = False, answer_delivery: dict | None = None, winner: dict | None = None):
    """Project captured loop evidence, or its explicit absence, without recovery.

    Never recover usage from unverified checkpoint bytes. The loop tally stays
    in loop_outcome and the ledger owns top-level money and counters. At the
    worker boundary (``keep_terminal``) the carrier needs the same write decision
    for delivery, but no result pipeline or synthesis follows.
    """
    captured_usage = getattr(exc, "_ouroboros_loop_usage", None)
    captured_trace = getattr(exc, "_ouroboros_loop_trace", None)
    usage = dict(captured_usage) if isinstance(captured_usage, dict) else {"loop_evidence_unavailable": True}
    llm_trace = captured_trace if isinstance(captured_trace, dict) else {
        "reasoning_notes": [], "tool_calls": [], "loop_evidence_unavailable": True,
    }
    usage.update(execution_status="infra_failed", reason_code="task_exception",
                 terminal_origin=TERMINAL_ORIGIN_HOST_NOTICE, host_notice_row=exception_notice(exc))
    usage.update(answer_delivery or {})
    text = usage["host_notice_row"]["record"]  # its row says the phrase with the error behind Details
    log.error("Task %s failed with an unexpected exception", task.get("id"), exc_info=exc)
    append_jsonl(drive_logs / "events.jsonl", {
        "ts": utc_now_iso(), "type": "task_error", "task_id": task.get("id"),
        **error_fields(exc, traceback.format_exc()),
    })
    try:
        from ouroboros.outcomes import collect_trace_refs, derive_loop_outcome
        from ouroboros.agent_task_pipeline import _is_result_root, _result_claim, build_trace_summary, project_executor_result
        from ouroboros.post_task_checkpoint import result_placement, split_result_authority
        from ouroboros.task_results import STATUS_FAILED, write_task_result

        # The first write owns the end even if the worker dies before choosing its delivery.
        root = _is_result_root(task)
        handoff = keep_terminal or root or bool(task.get("_phase_generation"))
        if handoff:
            usage["_exception_end"] = None  # if this write raises, the final write must claim the end itself
        parent = split_result_authority(env, task)
        if parent is not None and _result_claim(env, task, parent, text, {}, initial=True) is None:
            if handoff:
                usage["_exception_end"] = False
                if winner is not None:
                    winner.update(parent)
            return text, usage, llm_trace
        loop_outcome = derive_loop_outcome(text, usage, llm_trace)
        place = result_placement(env, task) if root and not keep_terminal and not task.get("_skip_post_task_synthesis") else None
        accepted = False

        def project(row, new):
            if is_own_clock_wake(task.get("metadata")):
                from ouroboros.consciousness_wake import unconfirmed_return
                new.update(unconfirmed_return(task, row))  # Keep sources without advancing past an unverified opening.
            return project_executor_result(env, task, usage, row, new, initial=True)

        def first(txn, current, document):
            nonlocal accepted
            if displaced_handoff(task, current, txn.root, txn=txn):
                return None
            if place:
                document = place(txn, current, document)
            accepted = document is not None
            return document

        stored = write_task_result(
            env.drive_root, str(task.get("id") or ""), STATUS_FAILED,
            _field_projector=project, _last_word=first,
            **({"ts": utc_now_iso(), "_is_direct_chat": bool(task.get("_is_direct_chat"))} if place else {}),
            _terminal_observed=True, result=text, reason_code="task_exception", loop_outcome={k: v for k, v in loop_outcome.items() if k != "trace_refs"},
            outcome_axes=loop_outcome.get("outcome_axes") or infra_failed_axes(
                "task_exception", review_trigger="agent_exception"),
            trace_summary=build_trace_summary(llm_trace),
            trace_refs=loop_outcome.get("trace_refs") or collect_trace_refs(usage, llm_trace),  # the one stored copy: the saved ``loop_outcome`` carries none
            **effort_result_fields(task), **({"admission_author": task["admission_author"]} if task.get("admission_author") else {}), **terminal_result_fields(usage, title=task.get("title"), metadata=task.get("metadata"), task_contract=task.get("task_contract")),
        )
        if handoff:
            usage["_exception_end"] = (stored["task_id"], stored["terminal_time"]) if accepted else False
            if winner is not None and (keep_terminal or not accepted):
                winner.update(stored)  # the same transaction's winner, never put the row in usage
    except Exception:
        log.debug("Failed to persist task exception projection", exc_info=True)
    return text, usage, llm_trace


def _settle_start_origin(task: Dict[str, Any]) -> float:
    """Keep a continuation's original origin, else the pool's dispatch wall sample (direct starts use now).
    The pre-origin offset follows the same decision assignment made (#939)."""
    continuation = task.get("_owner_wait_resume") or task.get("_budget_pause_resume") or task.get("_working_recovery") or {}
    settle_execution_carry(task, origin_preserved=bool(continuation.get("started_at")))
    dispatched_at = task.pop("_execution_dispatched_at", None)
    return float(continuation.get("started_at") or dispatched_at or time.time())


def _load_start_continuation(ctx: Any, task: Dict[str, Any], saved: Optional[dict] = None) -> dict:
    """Bind the same carriers before dispatch and at loop setup, reusing the first validated read."""
    from ouroboros import budget_pause, owner_wait, working_checkpoint
    from ouroboros.owner_wait_store import wait_for_store

    ctx.owner_wait_resume = task.get("_owner_wait_resume")
    ctx.budget_pause_resume = task.get("_budget_pause_resume")
    ctx.working_recovery = (task.get("_working_recovery") or {}) if "_working_recovery" in task else None
    if saved is not None or not (carrier := owner_wait.governing_continuation(task)):
        return saved or {}
    load = {"owner_wait": owner_wait.load_owner_wait, "exact_pause": budget_pause.load_budget_pause,
            "working": working_checkpoint.load_recovery}[carrier]
    if is_own_clock_wake(task.get("metadata")):
        return load_saved_wake(ctx, load, task=task)
    try:
        return wait_for_store(ctx, lambda: load(ctx)) if carrier == "exact_pause" else load(ctx)
    except Exception as exc:
        if carrier != "working" or isinstance(exc, ModelWaitInterrupted):
            raise
        return {}  # The loop discloses the selected source's gap, without fallback.


def _restore_saved_clocks(ctx: Any, task: Dict[str, Any], saved_wait: Optional[dict] = None) -> None:
    """Restore clocks from the same start capture; the loop later revalidates its grant."""
    saved_wait = _load_start_continuation(ctx, task, saved_wait)
    if saved_wait:
        from ouroboros.held_notes import restored_capture
        from ouroboros.settings_integrity import restore_cognition
        from ouroboros.task_pacing import restore_cost_ceiling

        ctx._held_note_capture, ctx._start_recovery = restored_capture(saved_wait), saved_wait if "_working_handoff" in saved_wait else None
        restore_cognition(saved_wait.get("cognition"))
        ctx._cost_ceiling = restore_cost_ceiling(ctx, saved_wait.get("cost_ceiling"))
    if saved_wait and ctx.model_wait_context is not None:
        from ouroboros.model_wait import adopt_handoff_clock, native_sleep_started_at

        model_state = saved_wait.get("model_wait") or {}
        # Both native waits and working recovery carry confirmed post-checkpoint clocks.
        model_state = adopt_handoff_clock(model_state, ctx.working_recovery if saved_wait.get("_working_handoff") else ctx.owner_wait_resume)
        if (saved_wait.get("_working_handoff") or {}).get("source_task_id", ctx.task_id) != ctx.task_id:
            # A new execution keeps the cumulative clock, without importing
            # the old task owner's model-choice/control overrides.
            model_state = {key: model_state[key] for key in ("quota_clock", "budget_paused_sec")
                           if key in model_state}
        # Preserve the original origin; budget grants supply their own current total.
        ctx.model_wait_context.restore_continuation(
            model_state, started_at=ctx.task_started_at,
            budget_paused_sec=(ctx.budget_pause_resume or {}).get("paused_duration_sec"))
        if (sleep_started := native_sleep_started_at(ctx.owner_wait_resume)) is not None:
            from ouroboros.model_sleep import begin
            begin(ctx, started_at=sleep_started)  # controls see the open sleep before the loop rejoins it


def _retire_working_checkpoint(ctx: Any, task: Dict[str, Any]) -> None:
    """This attempt's working checkpoint after its result/pause became durable (#1563)."""
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result
    from ouroboros.working_checkpoint import discard, live_park
    from supervisor.terminal_delivery import terminal_answer_receipts

    root = getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)
    task_id = str(task.get("id") or "")
    if not task_id or not root:
        return
    # Result and outbox writers have fail-soft paths: their return is not proof
    # of persistence. Keep the only saved cognition until a durable owner holds it.
    try:
        attempt = int(getattr(ctx, "task_attempt", None) or task.get("_attempt") or 1)
        for source_root in {pathlib.Path(root), pathlib.Path(getattr(ctx, "drive_root", None) or root)}:
            row = load_task_result(source_root, task_id, strict=True) or {}
            if (row.get("status") in _TRULY_TERMINAL_STATUSES
                    and int(row.get("task_attempt") or 0) == attempt) or live_park(
                        source_root, task_id, attempt, verify_source=True):
                discard(root, task_id, attempt)
                return
        if terminal_answer_receipts(root, task_id).get("state") in {"owed", "delivered"}:
            discard(root, task_id, attempt)
    except Exception:
        log.warning("Working checkpoint retained for %s: terminal persistence unconfirmed", task_id, exc_info=True)


def _sync_task_project_scope(task: Dict[str, Any], ctx: Any) -> None:
    project_id = str(getattr(ctx, "project_id", "") or "").strip()
    if project_id and not str(task.get("project_id") or "").strip():
        task["project_id"] = project_id


@dataclass(frozen=True)
class Env:
    repo_dir: pathlib.Path
    drive_root: pathlib.Path
    branch_dev: str = "ouroboros"
    budget_drive_root: pathlib.Path | None = None

    def repo_path(self, rel: str) -> pathlib.Path:
        return (self.repo_dir / safe_relpath(rel)).resolve()

    def drive_path(self, rel: str) -> pathlib.Path:
        return (self.drive_root / safe_relpath(rel)).resolve()


def _emit_budget_pause_checkpoint(
    event_queue: Any,
    drive_logs: pathlib.Path | None,
    task_id: str,
    resource_limit: Dict[str, Any],
) -> None:
    """Publish the owner-visible budget-pause checkpoint on the registered path.

    The enveloped log_event route is the ONE registered checkpoint channel: the
    producer appends the durable events.jsonl row itself and then emits the one
    live frame (``loop_messages._emit_checkpoint_event``); a bare task_checkpoint
    on _pending_events has no handler and died as unknown_worker_event, silently
    losing the owner-visible toast.
    """
    from ouroboros.loop_messages import _emit_checkpoint_event

    _emit_checkpoint_event(event_queue, task_id, drive_logs, {
        "checkpoint_kind": "budget_scope_paused",
        **resource_limit,
    })


class OuroborosAgent:
    """Per-worker agent instance; long-term state lives on Drive."""

    def __init__(self, env: Env, event_queue: Any = None):
        self.env = env
        self._pending_events: List[Dict[str, Any]] = []
        self._event_queue: Any = event_queue
        self._current_chat_id: Optional[int] = None
        self._current_task_type: Optional[str] = None
        self._current_task_id: Optional[str] = None
        self._current_task_metadata: Dict[str, Any] = {}
        self._current_task_text: str = ""
        # Tiny host fence for direct-turn mailbox admission.  The loop closes it
        # under this lock immediately before its final drain; routing holds the
        # same lock while appending, so a follow-up is either consumed by this
        # turn or receives a typed stale-target outcome, never silently stranded.
        self._owner_message_admission_lock = threading.Lock()
        self._accepting_owner_messages = False
        self._owner_message_generation = 0

        self._incoming_messages: queue.Queue = queue.Queue()
        self._busy = False
        # WS3 (v6.34.0): MONOTONIC stamp of the last liveness tick for the CURRENT turn
        # (set at turn start, refreshed by the heartbeat loop, cleared when idle) — the
        # watchdog compares it as an elapsed gap, so a wall-clock jump must not touch it. The
        # supervisor liveness watchdog reads it directly to spot a wedged chat turn —
        # the direct turn is in-process, not a worker RUNNING entry, so its heartbeat
        # is invisible to the worker queue.
        self._last_activity_ts: Optional[float] = None
        self._last_progress_ts: float = 0.0
        self._task_started_ts: float = 0.0

        self.llm = LLMClient()
        self.tools = ToolRegistry(repo_dir=env.repo_dir, drive_root=env.drive_root)
        self.memory = Memory(drive_root=env.drive_root, repo_dir=env.repo_dir)
        self.memory.ensure_files()

        self._log_worker_boot_once()

    def inject_message(
        self,
        text: str,
        image_data: Optional[Union[Tuple[str, str], Tuple[str, str, str]]] = None,
    ) -> None:
        """Thread-safe: inject a user message into the active conversation."""
        if image_data:
            payload: Dict[str, Any] = {
                "text": text,
                "image_base64": image_data[0],
                "image_mime": image_data[1],
            }
            if len(image_data) > 2 and image_data[2]:
                payload["image_caption"] = image_data[2]
            self._incoming_messages.put(payload)
            return
        self._incoming_messages.put(text)

    def _emit_live_log(self, event_type: str, **fields: Any) -> None:
        """Send a session-only live log event to supervisor/UI.

        The active thread (``_current_chat_id``) rides along so the browser's
        per-thread fan-out can route the live card: a project panel builds /
        animates / finalizes ITS OWN card, and the main chat excludes project
        threads. A missing/None chat_id stays main-routed downstream.
        """
        payload: Dict[str, Any] = {"type": event_type, "ts": utc_now_iso(), **fields}
        if event_type == "task_started":
            self._activity_emitted_at = payload["activity_emitted_at"] = payload["ts"]
        if self._current_chat_id is not None and "chat_id" not in payload:
            payload["chat_id"] = self._current_chat_id
        emit_log_event(
            self._event_queue,
            payload,
            blocking=True,
            log_label="agent live",
        )

    def _fence_request(self, accept: Tuple[str, ...], **request: Any) -> Dict[str, Any]:
        """The ONE transport seam of the queue-owned root admission seal (``delivery_seal``),
        whose stored names keep the ``acceptance_fence`` of its origin.

        An agent in the process that holds the queue (a process fact, whoever built it:
        a direct turn, a Presence turn) applies the fence in-process — no event, no ack
        file, no wait (lock order: admission lock, then ``_queue_lock``). A pooled
        worker cannot share ``_queue_lock``: it sends the event, polls its own one-shot
        ack and re-sends the SAME transition once — a read (``inspect``, asked many times a
        turn) is never re-sent, its loss is harmless; no answer raises ``TimeoutError`` (a
        gap), a refusal raises ``RuntimeError``. The ack is transport, not an authority.
        """
        request.setdefault("task_id", str(self._current_task_id or ""))
        if self._fence_in_process():
            from supervisor import queue as task_queue  # the queue's public surface, resolved per call

            ack = task_queue.transition_acceptance_fence(**request)
        elif self._event_queue is None:
            raise RuntimeError("acceptance fence requires a supervisor event queue")
        else:
            if request["action"] == "begin":  # #1183: only the current RUNNING attempt may open a fence
                ctx = getattr(getattr(self, "tools", None), "_ctx", None)
                request["pooled_owner"] = {"task_attempt": int(getattr(ctx, "task_attempt", None) or 1),
                                           "pid": os.getpid()}
            event = {"type": "acceptance_fence", "req": uuid.uuid4().hex, **request}
            ack = self._send_fence_event(event) or (request["action"] != "inspect" and self._send_fence_event(event)) or {}
            if not ack:
                if request["action"] == "begin":
                    # An unanswered begin may still apply late. FIFO puts this release of its
                    # own token after both sends; it never seals.
                    try:
                        self._event_queue.put({**event, "action": "end", "outcome": "revision",
                                               "req": uuid.uuid4().hex, "ts": utc_now_iso()})
                    except Exception:
                        log.warning("Could not release an unconfirmed acceptance fence", exc_info=True)
                raise TimeoutError(f"supervisor did not acknowledge acceptance fence {request['action']}")
        status = str(ack.get("status") or "")
        if not ack.get("ok", True) or status not in accept:  # the row's typed state is the reason; only a malformed request keeps its error text
            raise RuntimeError(status if status not in ("", "error") else str(ack.get("error") or f"acceptance fence {request['action']} failed"))
        return ack

    def _fence_in_process(self) -> bool:
        """Whether this process holds the queue that owns this agent's data root (a process fact)."""
        from supervisor.queue import owns_live_queue

        return owns_live_queue(self.env.budget_drive_root or self.env.drive_root)

    def _send_fence_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        """Send one pooled fence event and poll ITS OWN ``<token>.<req>.json`` ack; ``{}`` = unanswered."""
        from ouroboros.runtime_limits import get_acceptance_fence_ack_wait_sec

        self._event_queue.put({**event, "ts": utc_now_iso()})
        metadata = self._current_task_metadata if isinstance(self._current_task_metadata, dict) else {}
        ack_root = pathlib.Path(str(metadata.get("budget_drive_root") or self.env.drive_root)).resolve(strict=False)
        ack_path = ack_root / "state" / "acceptance_fence_acks" / f"{event['token']}.{event['req']}.json"
        deadline = time.monotonic() + get_acceptance_fence_ack_wait_sec()
        while time.monotonic() < deadline:
            payload = read_json_dict(ack_path)
            if payload:
                try:
                    ack_path.unlink(missing_ok=True)
                except OSError:
                    log.debug("Unable to remove acceptance-fence ack %s", ack_path, exc_info=True)
                return payload
            time.sleep(0.02)
        return {}

    def _begin_acceptance_fence(self, *, root_task_id: str, task_id: str) -> Dict[str, Any]:
        return self._fence_request(
            ("active",), action="begin", token=uuid.uuid4().hex,
            root_task_id=str(root_task_id or task_id), task_id=str(task_id))

    def _inspect_acceptance_fence(self, *, token: str) -> Dict[str, Any]:
        """Refresh queue-level quiescence while keeping the same admission fence."""
        return self._fence_request(("active", "sealed"), action="inspect", token=str(token))

    def _end_acceptance_fence(
        self, *, token: str, outcome: str, expected_generation: Optional[int] = None,
    ) -> Dict[str, Any]:
        generation = {} if expected_generation is None else {"expected_generation": int(expected_generation)}
        return self._fence_request(
            ("released", "sealed"), action="end", token=str(token), outcome=str(outcome), **generation)

    def _log_worker_boot_once(self) -> None:
        """A ``worker_boot`` row per process; the startup verification once per server generation (P1).

        Workers inherit the server's custody session id: the first process of a generation (and of
        each checked-out code version) runs ``verify_restart`` and ``verify_system_state`` and stamps
        ``state/startup_verification.json``; later ones, a pool re-grow, honour that stamp. A missing,
        unreadable or different stamp runs both again; a failed run stamps nothing.
        """
        global _worker_boot_logged
        try:
            with _worker_boot_lock:
                if _worker_boot_logged:
                    return
                _worker_boot_logged = True
            git_branch, git_sha = get_git_info(self.env.repo_dir)
            append_jsonl(self.env.drive_path('logs') / 'events.jsonl', {
                'ts': utc_now_iso(), 'type': 'worker_boot',
                'pid': os.getpid(), 'git_branch': git_branch, 'git_sha': git_sha,
            })
            env, stamp = self.env, {'generation': current_custody_session_id(), 'git_sha': git_sha}
            receipt = pathlib.Path(env.drive_root) / "state" / "startup_verification.json"
            seen = read_json_dict(receipt) or {}
            if stamp['generation'] and all(seen.get(key) == value for key, value in stamp.items()):
                return
            verify_restart(env, git_sha)
            verify_system_state(env, git_sha)
            atomic_write_json(receipt, {**stamp, 'pid': os.getpid(), 'verified_at': utc_now_iso()})
        except Exception:
            log.warning("Worker boot logging failed", exc_info=True)
            return

    def _persist_running_record(self, task: Dict[str, Any]) -> bool:
        """Record actual start on the execution drive and bind split tasks canonically; True once it is stored.

        For a delegated child every derived field here was stamped onto ``task`` by
        `resolve_dispatch_axes` moments earlier, so model, effort, route, tool
        profile, effective executor and `capability_delta` all land in a single
        atomic record instead of being minted by whichever surface writes next.
        A failed mirror leaves the event whole. If a displaced refusal cannot be
        retained, unwind before consumption so recovery keeps the exact pause.
        """
        prepare_resume_drive(self.env, task)  # retain any displaced refusal before the loop can spend this grant
        try:
            from ouroboros.project_admission import carried_basis
            from ouroboros.task_results import _is_status_regression, load_task_result
            from ouroboros.task_status import execution_owner_record

            tid = str(task.get("id") or "")
            canonical = pathlib.Path(task.get("budget_drive_root") or getattr(self.env, "budget_drive_root", None) or self.env.drive_root)
            execution_kind = (task.get("_execution_owner") or {}).get("kind") or (
                "presence" if task.get("_presence_turn") else "direct" if task.get("_is_direct_chat") else "pooled")
            execution_owner = execution_owner_record(canonical, task, execution_kind)
            if captured_task_attempt(task) == 0:
                execution_owner["task_attempt"] = 0  # the first conversation handoff can carry queue ordinal 1
            task["_execution_owner"] = execution_owner
            if canonical.resolve() != self.env.drive_root.resolve() and (displaced_handoff(task, {}, canonical) or (
                    (parent := load_task_result(canonical, tid, strict=True, body_only=True) or {})
                    and (executor_fields(parent, {"task_attempt": execution_owner["task_attempt"]}) is None
                         or _is_status_regression(str(parent.get("status") or ""), STATUS_RUNNING)))):
                return False

            def start(drive, **fields):
                # A refused write returns CURRENT, possibly the same owner's earlier RUNNING.
                accepted = False

                def assigned(txn, current, document):
                    nonlocal accepted
                    accepted = not displaced_handoff(task, current, txn.root, txn=txn)
                    return document if accepted else None

                row = write_task_result(drive, tid, STATUS_RUNNING, execution_owner=execution_owner, _last_word=assigned, **fields)
                return row if accepted and row.get("status") == STATUS_RUNNING and row.get("execution_owner") == execution_owner else None

            started, focus_kw = getattr(self, "_task_started_ts", None), {}
            # Replayed queue focus/name may be stale: accept only newer focus and never overwrite a durable name.
            if task.get("focus"):
                from ouroboros.focus import compact_focus

                incoming = compact_focus(task.get("focus"))
                current = load_task_result(self.env.drive_root, tid)
                durable = compact_focus(current.get("focus")) if isinstance(current, dict) else None
                if incoming and (durable is None or str(durable.get("authored_at") or "") < str(incoming.get("authored_at") or "")):
                    focus_kw = {"focus": incoming}
            running = start(
                self.env.drive_root,
                task_attempt=execution_owner["task_attempt"],
                **({"started_at": datetime.fromtimestamp(started, timezone.utc).isoformat()}
                   if isinstance(started, (int, float)) and started > 0 else {}),
                **({"queued_at": task["queued_at"]} if task.get("queued_at") is not None else {}),
                **{key: task[key] for key in ("suggested_name",) if task.get(key)},  # the name its queue row carries
                _field_projector=lambda current, fields: executor_fields(current, {
                    k: v for k, v in fields.items() if k != "suggested_name" or not current.get(k)}),
                _is_direct_chat=bool(task.get("_is_direct_chat")),
                # The producer's raw origin marker (promote_chat_to_task, presence_promote,
                # api, ...): ``dialogue_provenance.run_origin`` reads it from this record.
                source=task.get("source"),
                project_id=str(task.get("project_id") or ""),
                # A direct turn has no queue row: this record is its only durable basis carrier (#2547).
                **carried_basis(task),
                objective=task.get("objective") or task.get("description"),
                child_drive_root=task.get("child_drive_root") or task.get("drive_root"),
                **{key: task.get(key) for key in (
                    "chat_id", "parent_task_id", "root_task_id", "session_id", "actor_id", "delegation_role",
                    "role", "description", "expected_output", "constraints", "context", "memory_mode", "drive_root",
                    "budget_drive_root", "workspace_root", "workspace_mode", "task_constraint", "task_contract",
                    "model_lane", "requested_model_lane", "parent_model_lane", "requested_executor",
                    "effective_model_lane", "model", "use_local_model", "effective_executor", "executor_route",
                    "tool_profile", "capability_delta", "reasoning_effort", "task_group_id", "task_group",
                    "subagent_envelope", "configured_subagent", "parent_cognitive_route", "subagent_availability",
                )},
                **effort_result_fields(task),
                metadata=task.get("metadata") if isinstance(task.get("metadata"), dict) else {},
                # A queue row without a focus (a retry clone, a fresh task) must not
                # erase the durable focus the same task id already authored, and a
                # replayed older focus must not replace a newer durable one.
                **focus_kw,
                # Ingress-captured owner-message identity (v6.73.0): persisted on the
                # durable record so a post-hoc "Turn into project" binds the start
                # message by value, never by content lookup.
                origin_message_ref=task.get("origin_message_ref"),
                origin_message_text=task.get("origin_message_text"),
                **({"admission_author": task["admission_author"]} if task.get("admission_author") else {}),
                result="Task is running.",
            )
            if running is None:
                return False
            if canonical.resolve() != self.env.drive_root.resolve():
                # Queue snapshots are transient. A split root or subagent must
                # retain its real start, attempt and child location after the
                # worker/OS disappears: copyback accepts the child's end time
                # only for the attempt the canonical row already names. The
                # existing writer refuses a late start over a terminal row.
                running = start(
                    canonical, _field_projector=executor_fields,
                    child_drive_root=str(self.env.drive_root), budget_drive_root=str(canonical),
                    _is_direct_chat=bool(task.get("_is_direct_chat")),
                    **{key: running[key] for key in ("started_at", "ts", "task_attempt") if key in running},
                )
            return running is not None
        except Exception:
            log.warning("Failed to persist running task status", exc_info=True)
            return False

    def _run_delegate_preflight(
        self, drive_logs: Any, task: Dict[str, Any], dispatch: Optional[SubagentDispatch],
    ) -> Tuple[Optional[SubagentDispatch], bool]:
        """Q1A capability preflight (2026-08-10 amendments): the REAL toolset now
        exists — verify a harness dispatch can actually see its delegate verbs
        before any paid LLM round. An amendment re-records the same durable and
        live surfaces the original resolution wrote (events row, RUNNING record,
        supervisor mirror), so all of them keep telling one story; a blocked pin
        flows into the existing cap_info blocked terminal and spends nothing.
        Returns the (possibly amended) dispatch and whether it amended — the
        caller re-syncs its already-built metadata projection and ToolContext
        overrides off the amended record (F10)."""
        dispatch, amended = preflight_delegate_visibility(self.tools, task, dispatch)
        if amended:
            _record_executor_resolution(drive_logs, task, dispatch)
            self._persist_running_record(task)
            emit_dispatch_resolution(self._event_queue, task, dispatch)
        return dispatch, amended

    def _capture_mutation_baseline(self, task: Dict[str, Any], task_metadata: Dict[str, Any],
                                   ctx: Optional[ToolContext] = None) -> None:
        """Mutation-attribution baseline of a root's admitted resources before its first operation
        (``mutation_attribution.capture_root_baseline``): the system repo for a queued root, the admitted Git
        folder for any root. Evidence only — a capture failure never blocks the task; commit staging and the
        result review then name the missing baseline."""
        if str(task.get("id") or "").strip() and str(task_metadata.get("delegation_role") or "").lower() != "subagent":
            try:
                from ouroboros.mutation_attribution import capture_root_baseline

                capture_root_baseline(
                    pathlib.Path(str(task.get("budget_drive_root") or "") or self.env.budget_drive_root or self.env.drive_root),
                    task, system_repo=self.env.repo_dir,
                    workspace=ctx.active_repo_dir() if ctx is not None else task.get("workspace_root"),
                    conversation=conversation_origin(task))  # an owner's or correspondent's turn: its folder only
            except Exception:
                log.warning("mutation baseline capture failed for %s", task.get("id"), exc_info=True)

    def _emit_subagent_started(self, task: Dict[str, Any]) -> None:
        if str(task.get("delegation_role") or "") != "subagent" or self._event_queue is None or self._current_chat_id is None:
            return
        try:
            role, tid = str(task.get("role") or "").strip(), str(task.get("id") or "")
            text, said = phrase("subagent_started", "Subagent running ({role})." if role else "Subagent running.",
                                details=f"task {tid}", **({"role": role} if role else {}))  # its id: a detail
            progress_meta = subagent_message_meta(task, task_id=tid, event="running")
            progress_meta.update(said)
            if (attempt := source_task_attempt(task)) is not None:
                progress_meta["task_attempt"] = attempt
            self._event_queue.put({
                "type": "send_message", "chat_id": self._current_chat_id,
                "role": "system", "system_type": "subagent_started",
                "text": text, "format": "markdown", "is_progress": True,
                "task_id": tid, "progress_meta": progress_meta, "ts": utc_now_iso(),
            })
        except Exception:
            log.debug("Failed to emit subagent running progress", exc_info=True)

    def _prepare_task_context(
        self, task: Dict[str, Any], authority_refusal: Optional[Dict[str, Any]] = None,
    ) -> Tuple[ToolContext, List[Dict[str, Any]], Dict[str, Any]]:
        """Set up ToolContext, build messages, return (ctx, messages, cap_info)."""
        if authority_refusal is None:
            authority_refusal = validate_task_authority_sources(self.env, task)
        if authority_refusal:
            return None, [], {"authority_source_unavailable": authority_refusal}
        if realtime_refusal := recovery_refusal(task, getattr(self, "_realtime_turn", None)):
            return None, [], {"realtime_refusal": realtime_refusal}
        drive_logs = self.env.drive_path("logs")
        task = with_told_objective(attach_task_contract(apply_consciousness_authority(task)))
        from types import SimpleNamespace
        from ouroboros.settings_integrity import restore_cognition
        saved_start = _load_start_continuation(SimpleNamespace(
            task_id=str(task.get("id") or ""), task_attempt=task.get("_attempt"), drive_root=self.env.drive_root,
            budget_drive_root=payer_root(task, getattr(self.env, "budget_drive_root", None)),  # as the ToolContext below
            task_metadata=task.get("metadata") or {}, task_contract=task.get("task_contract") or {},
        ), task)
        restore_cognition(saved_start.get("cognition"))
        # Resolve once, before the atomic RUNNING record stores all axes and capability_delta.
        dispatch = resolve_dispatch_axes(task)
        from ouroboros.tool_access_roots import freeze_tool_profile
        freeze_tool_profile(task)
        _record_executor_resolution(drive_logs, task, dispatch)
        sanitized_task = sanitize_task_for_event(task, drive_logs)
        if persisted := self._persist_running_record(task):  # its source stored first (DEVELOPMENT 03): the event counts the lists
            sanitized_task = count_routing_lists(sanitized_task)
        elif is_own_clock_wake(task.get("metadata")):
            require_physical_dispatch_window(raise_busy=False)  # A Stop during the write owns the ending.
            raise OSError("Could not confirm the wake's opening and attempt")
        if late_refusal := extension_late_result.claim_running_return_execution(self.env.drive_root, task, persisted=persisted):
            return None, [], {"authority_source_unavailable": late_refusal}
        append_jsonl(drive_logs / "events.jsonl", {"ts": utc_now_iso(), "type": "task_received", "task": sanitized_task,
                     # #1578: the task's own ids at top level beside its (content) task body.
                     "task_id": str(task.get("id") or ""),
                     **{key: str(task[key]) for key in ("root_task_id", "parent_task_id") if task.get(key)},
                     "activity_emitted_at": getattr(self, "_activity_emitted_at", None)})
        # After persistence, mirror the same resolution to the supervisor/queue.
        emit_dispatch_resolution(self._event_queue, task, dispatch)
        self._emit_live_log("context_building_started", task_id=str(task.get("id") or ""), task_type=str(task.get("type") or ""))
        self._emit_subagent_started(task)
        task_metadata = dict(task.get("metadata") or {}) if isinstance(task.get("metadata"), dict) else {}
        for key in (
            "parent_task_id", "root_task_id", "session_id", "actor_id", "delegation_role", "role",
            "workspace_root", "workspace_mode", "memory_mode", "parent_workspace", "workspace_copy",
            "drive_root", "child_drive_root", "budget_drive_root", "root_cost_ceiling_usd",
            "model_lane", "requested_model_lane", "effective_model_lane",
            "model", "use_local_model", "requested_executor",
            # `effective_executor`/`capability_delta` are deliberately NOT here: this
            # projection is only READ for `effective_model_lane` (grandchild
            # inheritance), the child learns its own reduction from the prompt and the
            # parent from the durable record. A third copy nobody reads only goes stale.
            "reasoning_effort",
            "task_group_id",
            "task_group",
            "subagent_envelope", "configured_subagent", "parent_cognitive_route", "subagent_availability",
            "executor_ref",
            "original_task_id",
            "timeout_retry_from",
            "timeout_retry_at", "execution_timeout_sec", "_execution_consumed_sec",
            # v6.73.0: the ingress-captured origin rides BY VALUE into the tool
            # context, so a pooled promoted task that itself promotes/routes still
            # passes the start-message identity to the next binding.
            "origin_message_ref",
            "origin_message_text",
            "objective_author", "owner_corpus",
            # The complete work-order source reader needs the original typed
            # constraint mapping, not the normalized dataclass repr, to rebuild
            # the exact canonical serializer bytes during a source-range answer.
            "task_constraint", "tool_profile", "_execution_owner", "detached_at", "detached_by",
        ):
            if task.get(key) not in (None, ""):
                task_metadata[key] = task.get(key)
        # Surface the time budget for the LLM-visible pacing milestones + graceful self-finalize,
        # which read task_metadata["deadline_at"] (loop.py / deadline_utils.py). Root tasks set it
        # via /api/tasks, but subagents inherit the parent deadline only in task_contract — so when
        # the top-level metadata lacks it, populate it from the contract. Without this, spawned
        # subagents run deadline-blind (no pacing, no partial-result finalize before a hard cut).
        if not str(task_metadata.get("deadline_at") or "").strip():
            _contract = task.get("task_contract") if isinstance(task.get("task_contract"), dict) else {}
            _inherited_deadline = str(_contract.get("deadline_at") or "").strip()
            if _inherited_deadline:
                task_metadata["deadline_at"] = _inherited_deadline
        _tc_meta = task.get("task_constraint")
        if isinstance(_tc_meta, dict) and _tc_meta.get("surface"):
            task_metadata["write_surface"] = str(_tc_meta["surface"])
        with self._owner_message_admission_lock:
            self._current_task_metadata = dict(task_metadata)
        from ouroboros.project_facts import resolve_project_id

        # Project scope flows to tools via ctx.project_id and to context build via
        # resolve_project_id(task) in build_llm_messages (Env is frozen — never mutate it).
        _resolved_project_id = resolve_project_id(task)

        # Both dispatch and Runtime read the admitted room lens. A refusal keeps
        # its note so it cannot look like a folderless turn or select the body.
        from ouroboros.workspace_admission import room_chat_lens_dir, room_lens_applies
        from ouroboros.work_domain import settle as bind_workspace_path

        if _resolved_project_id and room_lens_applies(task):
            _room_dir, _room_note = room_chat_lens_dir(self.env.drive_root, _resolved_project_id,
                basis=task.get("_project_admission"), system_repo_dir=self.env.repo_dir,
                protected_drive_root=self.env.budget_drive_root)
            for key, value in (("_project_room_dir", _room_dir), ("_project_room_note", _room_note)):
                if value:
                    task_metadata[key] = value
                else:
                    task_metadata.pop(key, None)

        ctx = ToolContext(
            repo_dir=self.env.repo_dir,
            drive_root=self.env.drive_root,
            branch_dev=self.env.branch_dev,
            system_repo_dir=self.env.repo_dir,
            workspace_root=bind_workspace_path(task["workspace_root"])
            if str(task.get("workspace_root") or "").strip() else None,
            workspace_mode=str(task.get("workspace_mode") or ""),
            memory_mode=str(task.get("memory_mode") or ""),
            # The payer bound at start: the task's, else this runner's own budget root (empty: the drive is the payer).
            budget_drive_root=str(payer_root(task, getattr(self.env, "budget_drive_root", None)) or ""),
            project_id=_resolved_project_id,
            task_metadata=task_metadata,
            executor_ref=task_metadata.get("executor_ref") if isinstance(task_metadata.get("executor_ref"), dict) else {},
            pending_events=self._pending_events,
            current_chat_id=self._current_chat_id,
            current_task_type=self._current_task_type,
            emit_progress_fn=self._bind_task_progress_for_task(task),
            event_queue=self._event_queue,
            task_id=str(task.get("id") or ""),
            task_lifecycle_bound=True,
            task_depth=int(task.get("depth", 0)),
            is_direct_chat=bool(task.get("_is_direct_chat")),
            task_constraint=normalize_task_constraint(task.get("task_constraint")),
            task_contract=task.get("task_contract") if isinstance(task.get("task_contract"), dict) else {},
        )
        self._capture_mutation_baseline(task, task_metadata, ctx)  # before the rebind records the candidate in it
        body_candidate.restore(ctx)  # a retry, Resume or new worker authors the candidate this lineage owns
        from ouroboros.sleep_custody import remember_execution_project
        remember_execution_project(ctx, task)
        # The loop's ToolContext keeps these process-local references, never serialized state or routing authority.
        ctx.owner_message_admission_lock = self._owner_message_admission_lock
        ctx.owner_message_admission_agent = self
        # Attempt-scoped owner controls (hurry) use the carrier's identity, not timeout_retry_from.
        ctx.task_attempt = task.get("_attempt")
        ctx.model_wait_context = waiter = current_model_wait()
        ctx.task_started_at = self._task_started_ts
        if waiter is not None:
            waiter.started_wall = ctx.task_started_at
            waiter.tool_context, waiter.reply_wait.emit_progress = ctx, ctx.emit_progress_fn
        ctx.owner_wait_callback = getattr(self, "owner_wait_callback", None)
        ctx.review_wait_callback = getattr(self, "review_wait_callback", None)  # Presence review park (#1536)
        _restore_saved_clocks(ctx, task, saved_start)

        if self._event_queue is not None:
            # Optional runtime seam consumed by ``delivery_seal``.  Unit/direct contexts
            # remain compatible, while production queued tasks seal root admission
            # in the supervisor process before delivering an author stop.
            ctx.begin_acceptance_fence = self._begin_acceptance_fence
            ctx.inspect_acceptance_fence = self._inspect_acceptance_fence
            ctx.end_acceptance_fence = self._end_acceptance_fence
        if halt := route_rules.decide(ctx, task, task_metadata):  # its routing rules choose the lead before it binds
            return None, [], {"model_routing_halt": halt}
        # The model a task carries binds its route; a role-named task (a consciousness wake) and a
        # nanny of a following parent carry none and follow that role's current slot (route_choice).
        route_choice.bind_task_route(ctx, task_metadata, presence=bool(task.get("_presence_turn")), admission_author=task.get("admission_author"))
        if bool(task.get("_presence_turn")):
            ctx.inline_max_rounds = carried_inline_round_cap(task_metadata)
        self.tools.set_context(ctx)

        canonical_drive = pathlib.Path(ctx.budget_drive_root or self.env.drive_root)
        budget_remaining = None
        budget_accounting_status = "available"
        try:
            from ouroboros.usage_accounting import usage_projection

            total_budget = resolve_total_budget_usd()
            projection = usage_projection(canonical_drive, global_limit_usd=total_budget)
            if total_budget is not None:  # known spend alone binds the reservation
                budget_remaining = float(projection.get("remaining_known_usd") or 0.0)
            _resolve_task_cost_ceiling(ctx, budget_remaining)  # shared by fit and the loop, before a configured leaf can start
        except Exception:
            budget_accounting_status = "unavailable"
            log.error("Budget authority unavailable while building task context", exc_info=True)

        dispatch, _preflight_amended = self._run_delegate_preflight(drive_logs, task, dispatch)
        if _preflight_amended:
            # F10 sync: the metadata projection + ToolContext model override
            # above were built from the resolution the preflight just falsified;
            # re-sync them off the re-stamped record so the loop runs the
            # re-resolved model/lane, not the harness policy's cheap one.
            for _key in ("effective_model_lane", "model", "use_local_model",
                         "reasoning_effort", "subagent_envelope"):
                if task.get(_key) is not None:
                    task_metadata[_key] = task.get(_key)
            with self._owner_message_admission_lock:
                self._current_task_metadata = dict(task_metadata)
            route_choice.bind_task_route(ctx, task_metadata, presence=bool(task.get("_presence_turn")))
        startup_wake = subagent_bootstrap.bootstrap_before_context(ctx, task, dispatch)
        self._emit_typing_start()
        from ouroboros.config import get_context_mode
        from ouroboros.tool_policy import initial_tool_schemas  # the schemas count in the memory view's floor
        from ouroboros.context_timing import collector_rests, measured_sections
        from ouroboros.owner_wait import context_start_route

        # A live call answers the route question (attribute read for the executor inventory).
        turn = self._realtime_turn if getattr(self, "_realtime_turn", None) is not None else None
        # A call sends its own Nano base, the selectors and its feature's tools (``live_conversation``): its start is
        # fitted on that set, never on the standing work set an ordinary turn carries.
        nano_base = tuple(turn.feature.get("initial_tools", ())) if turn is not None else None
        # Fit and dispatch share the chosen lead's opening effort unless a checkpoint restores its own route and effort.
        context_task = dict(task, metadata=task_metadata)
        with collector_rests(), measured_sections():  # each section's wall and CPU time rides on the build's context_memory_view receipt
            opening_effort = _initial_effort_for(context_task, str(task.get("type") or "").lower())
            route_resolver, fit_effort = context_start_route(
                ctx, context_task, saved_start, opening_effort, resolver=getattr(turn, "resolve_route", None))
            messages, cap_info = build_llm_messages(
                env=self.env,
                memory=self.memory,
                task=context_task,
                review_context_builder=lambda: build_review_context(self.env, canonical_root=canonical_drive),
                ctx=ctx,
                tool_schemas=initial_tool_schemas(self.tools, context_mode=get_context_mode(),
                                                  standing=nano_base is None, schema_names=nano_base),
                tool_registry=self.tools, nano_base=nano_base,
                reasoning_effort=fit_effort,
                route_resolver=route_resolver,  # the fit's own route question, asked beside the build
            )
        # A reduction reaches the durable record, this dispatch's context, then [SUBTASK_OUTCOME].
        # Append after building: the composed child text was frozen at enqueue time.
        _delta_block = capability_delta_prompt_block(dispatch)
        if _delta_block:
            messages.append({"role": "user", "content": _delta_block})
        # The executor note tells a configured session child it is a NANNY
        # (delegate_start/delegate_wait, not metered thinking); a child without a
        # configured row runs natively and gets no note.
        _exec_note = dispatch_executor_note(
            dispatch.executor_resolution if dispatch is not None else None,
            lane=dispatch.lane if dispatch is not None else None,
            cognitive_route=task.get("parent_cognitive_route"),
        )
        if _exec_note:
            messages.append({"role": "user", "content": _exec_note})
        # The loop delivers after restoring cognition, then saves before external ACK.
        ctx._configured_startup_wake = startup_wake
        # The nanny postcondition's input fact for the loop's finalization seam:
        # THIS task was dispatched onto the delegated substrate. ALL economics
        # marks reset together per dispatch (F4) — defensive, since the
        # ToolContext above is freshly built per task; see the helpers.
        reset_nanny_economics_marks(
            self.tools._ctx,
            route_dispatched=_nanny_route_dispatched_for(task, dispatch),
            delegate_activity_seed=bool(
                isinstance(getattr(ctx, "_configured_actor_bootstrap", None), dict)
                and getattr(ctx, "_configured_actor_bootstrap", {}).get("physical_started")
                or getattr(ctx, "_nanny_physical_activity_seed", False)
            ),
        )

        cap_info.update(opening_effort=opening_effort, budget_remaining=budget_remaining,
                        budget_accounting_status=budget_accounting_status)
        # An explicit executor pin that no route can honor ends the task UNRUN: the
        # caller reads this instead of the loop (D28 — the pin exists to keep the work
        # off metered API tokens, so re-routing it to paid native execution spends the
        # money the parent refused). Carried on the existing cap_info projection
        # rather than a new return value or module-level helper, so synthesis can
        # adopt p34's `SubagentExecutorResolution`/`executor_blocked_outcome` without
        # a same-named twin to dedup here.
        if not startup_wake:
            _fill_executor_blocked_caps(ctx, cap_info, dispatch, task)
        self._emit_live_log(
            "context_building_finished",
            task_id=str(task.get("id") or ""),
            task_type=str(task.get("type") or ""),
            message_count=len(messages),
            budget_remaining_usd=budget_remaining,
            budget_accounting_status=budget_accounting_status,
        )
        return ctx, messages, cap_info

    def _bind_task_progress_for_task(self, task: Dict[str, Any]) -> Callable[[str], Any]:
        from supervisor.event_observation import PROGRESS_ANCESTORS_FIELD, progress_ancestors

        task_id = str(task.get("id") or "")
        task_meta = subagent_message_meta(self._current_task_metadata, task_id=task_id, event="progress")
        task_meta.update(live_card_origin_meta(task, self._current_task_metadata))
        if ancestors := progress_ancestors(task):
            task_meta[PROGRESS_ANCESTORS_FIELD] = ancestors  # this callback can speak on a reused worker
        return self._bind_task_progress(task_id, self._current_chat_id, task_meta, source_task_attempt(task),
                                        record_only=schedule_report_run(task))

    def _bind_task_progress(
        self, task_id: str, chat_id: Optional[int], progress_meta: Optional[Dict[str, Any]] = None,
        task_attempt: Any = None, record_only: bool = False,
    ) -> Callable[[str], Any]:
        """Keep a task's progress address stable after its worker turn ends. ``record_only`` is the originating
        task's own fact (``schedule_report_run``): an older schedule's held report is its record, never narration."""
        return TaskProgress(self._event_queue, task_id, chat_id, dict(progress_meta or {}), task_attempt, record_only)

    @task_timing_scope()
    def handle_task(self, task: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Run one task under the root/subtree monetary attribution scope."""
        # A reused worker agent still carries the PREVIOUS task's chat binding;
        # events emitted before _handle_task_scoped rebinds it would be
        # addressed to the old thread. No binding lets the supervisor stamp
        # the right chat from the RUNNING row by task_id (log_addressing).
        self._current_chat_id = None
        # Hot-reload settings so UI changes affect the next task without
        # restart; a failed reload is disclosed loudly, not swallowed (#285).
        start_settings = subagent_runtime.apply_task_start_settings_or_disclose(
            str(task.get("id") or ""), self._emit_live_log)
        from ouroboros.usage_accounting import usage_scope
        from ouroboros.model_wait import task_model_wait_scope
        from ouroboros.utils import in_worker_process
        from ouroboros.config import task_settings_scope

        with task_model_wait_scope(task=task, drive_root=self.env.drive_root, event_queue=self._event_queue,
                                   worker_slot_held=in_worker_process()) as waiter:
            self._bind_turn(task)  # a turn that waits for storage stays the live target of its own controls
            try:
                prepared = self._prepare_task_start(task, start_settings)  # None: the spent budget refuses it
                # A read can wait inside SQLite and succeed without unwinding through retry_presend: observe
                # controls accepted during that read before starting the body or concluding the spent budget's
                # refusal (an accepted Stop, Pause or deadline decides first); only this bounded probe may repeat.
                from ouroboros._usage_wait import retry_presend
                from ouroboros.model_wait import dispatch_control_reason
                from ouroboros.deployment_extensions import hold_reason  # a required extension not running HERE
                reason = retry_presend(lambda: dispatch_control_reason(waiter, before_task_start=True),
                                       check=False, before_task_start=True) or (
                    "budget_exhausted" if prepared is None else hold_reason())
                if reason:
                    raise PhysicalDispatchInterrupted(reason)
                settings_snapshot, scope = prepared
            except Exception as exc:
                exc.before_task_start = True  # this attempt's body never ran; a continuation it resumes still governs
                exc.control_cause = getattr(waiter, "control_cause", "")  # a selected finalization's typed cause
                exc.control_origin = getattr(waiter, "control_origin", {})  # a selected immediate Stop's own origin
                from ouroboros.budget_pause import prestart_pause_event
                if event := prestart_pause_event(task, exc, waiter):
                    if not task.get("_is_direct_chat"):
                        self._release_turn()
                    return [event]
                self._release_turn()
                if _worker_immediate_stop(exc, waiter):
                    return []  # as in the body: the supervisor's cancellation kills and settles this task
                if task.get("_presence_turn"):
                    from ouroboros.presence_call import raise_call_preparation_failure
                    raise_call_preparation_failure(getattr(self, "_realtime_turn", None), task, exc)
                raise
            with task_settings_scope(settings_snapshot), usage_scope(scope):
                return self._handle_task_scoped(task)

    def _prepare_task_start(self, task: Dict[str, Any], start_settings: Any) -> Optional[tuple]:
        """The task's room and billing binding: its unsent preparation, inside its own wait owner.

        Positive storage contention keeps the unstarted input waiting visibly under its controls and
        clocks (owner 2026-10-21, A); only these reads repeat and the
        body runs once afterwards. The direct lane's money gate shares this owner and the payer root below; it
        judges a fresh input only, since a continuation's loop or reservation parks it with its saved work. None:
        the spent budget refuses this input before anything else is prepared; ``handle_task`` concludes it."""
        from ouroboros._usage_wait import retry_presend
        from ouroboros.config import task_settings_scope
        from ouroboros.owner_wait import fresh_input
        from ouroboros.place_intake import budget_asked_at_door
        from ouroboros.settings_integrity import actor_settings_snapshot
        from ouroboros.usage_origin import task_usage_scope

        metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
        budget_root = payer_root(task, getattr(self.env, "budget_drive_root", None) or self.env.drive_root)
        if task.get("_is_direct_chat") and fresh_input(task) and not budget_asked_at_door(task):
            from ouroboros.usage_admission import start_gate_refuses
            if start_gate_refuses(task, budget_root, start_settings):  # a $0 route still answers at the limit
                return None
        settings_snapshot = retry_presend(lambda: actor_settings_snapshot(
            start_settings, task, getattr(self.env, "budget_drive_root", None) or self.env.drive_root),
            check=False, before_task_start=True)
        with task_settings_scope(settings_snapshot):
            task_id = str(task.get("id") or metadata.get("task_id") or "")
            root_task_id = str(task.get("root_task_id") or metadata.get("root_task_id") or task_id)
            parent_task_id = str(task.get("parent_task_id") or metadata.get("parent_task_id") or "")
            try:
                root_limit = float(runtime_setting("OUROBOROS_PER_TASK_COST_USD", "0") or 0)
            except (TypeError, ValueError):
                root_limit = 0.0
            from ouroboros.usage_admission import task_billing_fields
            from ouroboros.usage_ledger import BillingAuthorityUnavailable
            if task.get("_fresh_identity") and task_id == root_task_id and fresh_input(task):
                # An id the host minted for this input starts with the proven-empty fan-out base, so
                # finalization reads no unrelated history; an absent row alone proves nothing (#1528).
                from ouroboros.task_results import STATUS_REQUESTED, write_task_result
                try:
                    retry_presend(lambda: write_task_result(budget_root, task_id, STATUS_REQUESTED, create_only=True,
                                                            _field_projector=lambda *row: admitted_opening(task, *row)),
                                  check=False, before_task_start=True)
                except ValueError:  # a quarantined identity: the pin below refuses it as before
                    log.warning("Fresh fan-out base not written for %s", task_id, exc_info=True)
            try:
                # The whole-work group and its cap (a Continue's successor spends the ORIGINAL cap).
                billing = retry_presend(lambda: task_billing_fields(
                    task, root_task_id, root_limit if root_limit > 0 else None, budget_root, pin_initial=True),
                    check=False, before_task_start=True)
            except BillingAuthorityUnavailable as exc:
                # Never bound as a stand-in: the group stays unbound, each send rereads it, and a
                # failure that persists meets the loop's own technical rail before any paid call.
                log.warning("Billing authority unavailable at start of %s: %s", task_id, exc)
                billing = {"root_limit_usd": root_limit if root_limit > 0 else None}
            scope = task_usage_scope(task, drive_root=budget_root, root_task_id=root_task_id,
                                     parent_task_id=parent_task_id, billing=billing)
        return settings_snapshot, scope

    def _bind_turn(self, task: Dict[str, Any]) -> None:
        """This agent owns TASK's live turn from here: Stop, Pause, steering and the census address a
        turn through these facts (``supervisor.workers.direct_chat_turn``), from its preparation on."""
        self._busy = True
        # Preserve chat_id=0; it is a real session, not missing.
        _raw_chat = task.get("chat_id")
        try:
            self._current_chat_id = None if _raw_chat in (None, "") else int(_raw_chat)
        except (TypeError, ValueError):
            self._current_chat_id = None
        self._current_task_type = str(task.get("type") or "")
        with self._owner_message_admission_lock:
            self._current_task_id = str(task.get("id") or "") or None
            self._current_task_text = str(task.get("text") or "")
            self._current_task_metadata = (
                dict(task.get("metadata") or {})
                if isinstance(task.get("metadata"), dict)
                else {}
            )
            self._accepting_owner_messages = conversation_origin(task)  # the turn's own intake, in whichever process

    def _release_turn(self) -> None:
        """The turn's end (its body's, or a preparation that ended before the body): nothing reads it as live."""
        with self._owner_message_admission_lock:
            self._accepting_owner_messages = False
            self._busy = False
            self._current_task_id = None
            self._current_task_metadata = {}
            self._current_task_text = ""
        while not self._incoming_messages.empty():
            try:
                self._incoming_messages.get_nowait()
            except queue.Empty:
                break

    def _handle_task_scoped(self, task: Dict[str, Any]) -> List[Dict[str, Any]]:
        from ouroboros.context_fit import MinimumViewUnfit
        from ouroboros.delegate_resume import finish_selected_answer
        from ouroboros.evidence_packs import evidence_read_contended
        from ouroboros.llm_ollama import OllamaUpgradeRequired

        def finished(text: Any, usage: Dict[str, Any], llm_trace: Dict[str, Any], ctx: Any) -> List[Dict[str, Any]]:
            return finish_selected_answer(ctx, lambda *answer: emit_task_results(  # a forced replacement emits the same way
                self.env, self.memory, self.llm, self._pending_events, task, *answer, start_time, drive_logs,
                ctx=ctx, event_queue=self._event_queue), (text, usage, llm_trace), self._pending_events, _worker_immediate_stop)

        self._bind_turn(task)
        start_time = self._task_started_ts = _settle_start_origin(task)
        self._last_progress_ts = time.time()  # this worker is newly active; lifetime keeps its original start
        self._pending_events = []
        authority_refusal = validate_task_authority_sources(self.env, task)
        if not authority_refusal:
            prepare_turn_step(self, task, _persist_early_origin_stub, self.env.drive_root, task)
        self._emit_live_log(
            "task_started",
            task_id=self._current_task_id or "",
            **({"task_attempt": n} if (n := source_task_attempt(task)) is not None else {}),
            task_type=self._current_task_type,
            task_text=str(task.get("text") or "")[:200],
            direct_chat=bool(task.get("_is_direct_chat")),
        )
        drive_logs = self.env.drive_path("logs")
        heartbeat_stop = self._start_task_heartbeat_loop(str(task.get("id") or ""))
        try:
            ctx, messages, cap_info = prepare_turn_step(self, task, self._prepare_task_context, task, authority_refusal)
            llm_trace: Dict[str, Any] = {"reasoning_notes": [], "tool_calls": []}
            task_type_str = str(task.get("type") or "").lower()
            initial_effort = cap_info.get("opening_effort") or (
                _initial_effort_for(dict(task, metadata=ctx.task_metadata), task_type_str) if ctx is not None else "")
            # The executor chip on each bubble reads the dispatch resolution through live task metadata.
            self._record_executor_facts(task, cap_info)
            # Executor facts are part of the same by-value identity snapshot
            # used by late custody callbacks and by the wait of this work's reply.
            if ctx is not None:
                ctx.emit_progress_fn = self._bind_task_progress_for_task(task)
                if (waiter := getattr(ctx, "model_wait_context", None)) is not None:
                    waiter.reply_wait.emit_progress = ctx.emit_progress_fn

            authority_refusal = cap_info.get("authority_source_unavailable")
            if isinstance(authority_refusal, dict) and authority_refusal:
                task["_skip_post_task_synthesis"] = True
                refuse_call_authority(self, task, authority_refusal)
                text, usage, llm_trace = _authority_source_terminal(authority_refusal, prepared=ctx is not None)
            elif str(cap_info.get("executor_blocked_reason") or ""):
                text, usage, llm_trace = _blocked_executor_terminal(cap_info, task)
                mark_start_refusal(usage)
            elif routing_halt := cap_info.get("model_routing_halt"):
                task["_skip_post_task_synthesis"] = True
                text, usage = route_rules.halt_terminal(routing_halt)
                mark_start_refusal(usage)
                return finished(text, usage, llm_trace, None)
            elif realtime_refusal := cap_info.get("realtime_refusal"):
                text = fixed_source("realtime_restart_required")
                usage = {"terminal_origin": TERMINAL_ORIGIN_HOST_NOTICE, "execution_status": "infra_failed", "reason_code": realtime_refusal,
                         "host_notice_row": {"text": text, "record": text, **host_notice_fields("realtime_restart_required")}}
                mark_start_refusal(usage)
            elif getattr(self, "_realtime_turn", None) is not None:
                text, usage, llm_trace = self._realtime_turn.run(
                    ctx, messages, self.tools, task=task, initial_effort=initial_effort,
                    incoming_messages=self._incoming_messages, event_queue=self._event_queue)
            elif task_type_str == "deep_self_review":
                # Deep self-review bypasses the tool loop: review_change(subject=system,
                # surface=system) on the row the request named, else Main (decision 3A).
                # It writes memory/deep_review.md itself and keeps the last report on failure.
                try:
                    from ouroboros.deep_self_review import deep_review_unavailable, with_review_record
                    from ouroboros.tools.review_change import ReviewChangeArgumentError, run_system_review
                    self._emit_progress("Starting deep self-review... This may take several minutes.")
                    try:
                        outcome = run_system_review(
                            ctx, reviewer=str(task.get("reviewer") or ""), llm=self.llm,
                            emit_progress=self._emit_progress,
                            deadline_at=str((self._current_task_metadata or {}).get("deadline_at") or ""),
                        )
                        text, usage = str(outcome.get("report") or ""), dict(outcome.get("usage") or {})
                        if outcome.get("record_id"):  # a failed review's notice row names the record too
                            text = with_review_record(text, usage, str(outcome["record_id"]))
                    except ReviewChangeArgumentError as exc:  # its row says a phrase, the cause behind Details
                        text, usage = deep_review_unavailable(str(exc))
                    if usage:
                        self._pending_events.append({
                            "type": "llm_usage",
                            "ts": utc_now_iso(),
                            "task_id": str(task.get("id") or ""),
                            "model": str(usage.get("resolved_model") or ""),
                            "usage": usage,
                            "category": "deep_self_review",
                        })
                    if str(usage.get("execution_status") or "") == "infra_failed":
                        # The last report stays: an error is the task result plus a
                        # typed event, never the durable memory of the review.
                        append_jsonl(drive_logs / "events.jsonl", {
                            "ts": utc_now_iso(), "type": "task_error",
                            "task_id": task.get("id"), "error": text,
                            "reason_code": str(usage.get("reason_code") or ""),
                        })
                    llm_trace = {"reasoning_notes": ["deep_self_review"], "tool_calls": []}
                except BudgetExceeded:
                    raise
                except Exception as e:
                    tb = traceback.format_exc()
                    log.error("Deep self-review failed for task %s", task.get("id"), exc_info=e)
                    append_jsonl(drive_logs / "events.jsonl", {
                        "ts": utc_now_iso(), "type": "task_error",
                        "task_id": task.get("id"), **error_fields(e, tb),
                    })
                    from ouroboros.deep_self_review import deep_review_error

                    text, usage = deep_review_error(e)  # the record keeps the error; its row says a phrase
                    llm_trace = {"reasoning_notes": ["deep_self_review_error"], "tool_calls": []}
            else:
                with self._owner_message_admission_lock:
                    if opened := conversation_origin(task):
                        self._accepting_owner_messages = True
                if opened and callable(getattr(self, "intake_opened_callback", None)):
                    # Only this prepared loop reads what intake accepts: a version-2 Presence author answers
                    # its event here, after every start check and before its first model send.
                    self.intake_opened_callback(task)
                from ouroboros.conversation_lease import root_intake
                try:
                    with root_intake(self.env.drive_root, task):  # a promoted root reads its conversation (``place_intake``)
                        text, usage, llm_trace = run_llm_loop(
                            messages=messages,
                            tools=self.tools,
                            llm=self.llm,
                            drive_logs=drive_logs,
                            emit_progress=self._emit_progress,
                            incoming_messages=self._incoming_messages,
                            task_type=task_type_str,
                            task_id=str(task.get("id") or ""),
                            budget_remaining_usd=cap_info.get("budget_remaining"),
                            event_queue=self._event_queue,
                            initial_effort=initial_effort,
                            drive_root=self.env.drive_root,
                        )
                except (BudgetExceeded, BudgetPauseRequested):
                    raise
                except Exception as e:
                    # The loop rechecks the grant before its first round. The handler below applies Stop,
                    # and the worker's live-pause check leaves an unconsumed grant to the reaper.
                    if getattr(e, "_wake_pause_read_failed", False) or (isinstance(e, ModelWaitInterrupted)
                            and not getattr(e, "control_rails_seen", False) and evidence_read_contended(e.__cause__)):
                        raise
                    if _worker_immediate_stop(e, current_model_wait()):
                        # Empty events leave its queue slot/project owned until
                        # supervisor cancellation kills and settles this task.
                        return []
                    _sync_task_project_scope(task, ctx)
                    apply_post_task_skip(task, ctx)
                    winner = {}
                    text, usage, llm_trace = _task_exception_terminal(self.env, task, e, drive_logs, winner=winner,
                        answer_delivery=unregistered_exception_answer(task, None, will_enqueue=self._event_queue is not None))
                    if usage.get("_exception_end") is False:
                        from ouroboros.agent_task_pipeline import retained_end_events

                        return retained_end_events(self.env, task, winner)
                    try:
                        from ouroboros.task_continuation import capture_review_continuation_from_state
                        capture_review_continuation_from_state(
                            self.env.drive_root,
                            task,
                            source="task_exception",
                            warning=f"{type(e).__name__}: {e}",
                            repo_dir=self.env.repo_dir,
                        )
                    except Exception:
                        log.debug("Failed to persist review continuation after task exception", exc_info=True)

            replaced, _, text = _resolve_intentional_empty(ctx, usage, text)
            if replaced:
                usage["terminal_origin"] = TERMINAL_ORIGIN_HOST_NOTICE
                usage.pop("presence_completion_outcome", None)

            # Fill any Project scope acquired mid-run for storage and finalization. Never replace one.
            _sync_task_project_scope(task, ctx)

            events = finished(text, usage, llm_trace, ctx)
            _retire_working_checkpoint(self.tools._ctx, task)  # retire only after durable persistence readback
            return events

        except (MinimumViewUnfit, OllamaUpgradeRequired, ModelWaitInterrupted, PhysicalDispatchInterrupted) as refusal:
            if isinstance(refusal, (ModelWaitInterrupted, PhysicalDispatchInterrupted)):
                from ouroboros.working_checkpoint import SOURCE_OWNER_WAIT
                from supervisor.owner_stop import runner_reads_stop

                waiter, gate = current_model_wait(), isinstance(refusal, PhysicalDispatchInterrupted)
                if not gate and not evidence_read_contended(refusal.__cause__):
                    raise
                if not runner_reads_stop(waiter) and _worker_immediate_stop(refusal, waiter):
                    return []  # Stop owns the slot and the ending, also while reading a saved wake.
                if gate or not task.get("_owner_wait_resume") and (task.get("_budget_pause_resume")
                        or (task.get("_working_recovery") or {}).get("source_kind") != SOURCE_OWNER_WAIT):
                    raise  # an unconsumed exact grant belongs to worker recovery
            elif inline_execution(task) and (getattr(self, "_realtime_turn", None) is not None or execution_kind(task) == "presence"):
                raise  # an inline call or Presence body reports its own refusal (``inline_carrier``, ``presence_runner``)
            # No model ran. The first restore read precedes binding this task's tool context.
            task["_skip_post_task_synthesis"] = True
            text, usage, llm_trace = _start_refusal_terminal(refusal)
            mark_start_refusal(usage)
            return finished(text, usage, llm_trace, None if isinstance(refusal, ModelWaitInterrupted) else self.tools._ctx)

        except BudgetPauseRequested as exc:
            # The durable pause row already exists (the loop raised only after
            # writing it). Supervisor owns the queue transition; no task_done,
            # no result text, no Main final: the SAME task id stays pending
            # under its exact continuation until an explicit owner Resume.
            from ouroboros.budget_pause import pause_event

            self._pending_events.append(pause_event(task, exc.pause))
            _retire_working_checkpoint(self.tools._ctx, task)  # its exact pause source supersedes it
            return list(self._pending_events)

        except BudgetExceeded as exc:
            task_id = str(task.get("id") or "")
            physical_calls = _physical_calls_after_budget_rail(
                task.get("budget_drive_root") or self.env.drive_root, task_id)
            direct = conversation_origin(task)
            # Direct chats cannot honestly advertise the queued-task resume contract.
            replay_safe = physical_calls == 0 and not direct
            resource_limit = {
                "status": "paused_before_dispatch" if replay_safe else "resource_limited",
                "scope": str(getattr(exc, "limit_scope", "global") or "global"),
                "root_task_id": str(getattr(exc, "root_task_id", "") or task.get("root_task_id") or task_id),
                "physical_calls": physical_calls,
                "replay_safe": replay_safe,
                "auto_resume": False,
                "resume_policy": _budget_resume_policy(
                    replay_safe=replay_safe,
                    direct_chat=direct,
                ),
            }
            from ouroboros.budget_pause import RAIL_DISPATCH_REFUSED
            from ouroboros.consciousness_hold import own_clock_spending_stop
            own_stop = own_clock_spending_stop(self.tools._ctx, RAIL_DISPATCH_REFUSED, resource_limit["scope"])
            if not direct and not own_stop and (replay_safe or resource_limit["scope"] == "root"):
                fields = {
                    "task_id": task_id,
                    "task_type": str(task.get("type") or "task"),
                    "worker_id": task.get("worker_id"),
                    "chat_id": task.get("chat_id"),
                    "root_task_id": resource_limit["root_task_id"],
                    "resource_limit": resource_limit,
                    "ts": utc_now_iso(),
                }
                if replay_safe:
                    self._pending_events.append({"type": "budget_pause", **fields})
                    return list(self._pending_events)
                self._pending_events.append({"type": "budget_root_fence", **fields})
            message_fn = _budget_exhausted_message if direct else _queued_budget_exhausted_message
            text = message_fn()
            usage = {
                "execution_status": "cancelled" if own_stop else "failed",
                "reason_code": "budget_exhausted",
                "terminal_origin": TERMINAL_ORIGIN_HOST_NOTICE,
                "resource_limit": resource_limit,
            }
            llm_trace = {
                "reasoning_notes": ["budget_scope_paused"],
                "tool_calls": [],
                "resource_limit": resource_limit,
            }
            _emit_budget_pause_checkpoint(
                self._event_queue, drive_logs, task_id, resource_limit
            )
            events = finished(text, usage, llm_trace, self.tools._ctx)
            _retire_working_checkpoint(self.tools._ctx, task)
            return events

        finally:
            self._release_turn()
            self._last_activity_ts = None  # WS3: turn finished — no longer a wedge candidate
            try:
                from ouroboros.tools.browser import cleanup_browser
                cleanup_browser(self.tools._ctx)
            except Exception:
                log.debug("Failed to cleanup browser", exc_info=True)
            mcp_task_session.close_context_sessions(self.tools._ctx, reason="its task turn ended")  # never raises
            if heartbeat_stop is not None:
                heartbeat_stop.set()
            self._current_task_type = None

    def _emit_progress(self, text: str, *, incident: Optional[Dict[str, str]] = None,
                       executor_observation: Optional[Dict[str, Any]] = None,
                       delegated_activity: Optional[Dict[str, Any]] = None,
                       narration: bool = False, reasoning: bool = False, card_row: str = "", card_row_id: str = "",
                       _task_id_override: Any = _PROGRESS_ID_UNSET,
                       _chat_id_override: Any = _PROGRESS_ID_UNSET,
                       _progress_meta_override: Any = _PROGRESS_ID_UNSET,
                       _task_attempt_override: Any = _PROGRESS_ID_UNSET) -> bool:
        """Owner-visible note; ``incident`` is the typed ``task_incident``/``toast_once`` pair
        the browser toasts once. Answers whether the event was enqueued: a line that must
        reach the chat before it counts re-queues on ``False`` (``emit_route_notice``).
        ``card_row`` is the note's PLACEMENT fact: a host fact about this task belongs to
        a row of its card, stated here rather than left to land beside it; ``card_row_id``
        keeps that row the same row across a reload.
        ``narration`` is the VOICE, not the text: only the model's own round narration
        (``loop_messages._emit_round_progress``) is the turn's speech; every other caller —
        checkpoints, fallback and plan notes, the review, nudge and transport lines, and the
        whole ToolContext ABI (``emit_progress_fn``) — is the HOST talking about the turn, so
        it keeps the default. Both voices stay visible rows; only narration that is not the
        model's display ``reasoning`` (stamped only when true) may claim the card title and
        collapsed line."""
        self._last_progress_ts = time.time()
        chat_id = self._current_chat_id if _chat_id_override is _PROGRESS_ID_UNSET else _chat_id_override
        task_id = self._current_task_id if _task_id_override is _PROGRESS_ID_UNSET else _task_id_override
        if self._event_queue is None or chat_id is None:
            return False
        meta = self._subagent_progress_meta("progress") if _progress_meta_override is _PROGRESS_ID_UNSET else _progress_meta_override
        attempt = None if _task_attempt_override is _PROGRESS_ID_UNSET else _task_attempt_override
        observation_attempt = (getattr(getattr(self.tools, "_ctx", None), "task_attempt", None)
                               if executor_observation is not None and _task_attempt_override is _PROGRESS_ID_UNSET else attempt)
        emit_progress = TaskProgress(self._event_queue, task_id, chat_id, meta or {}, attempt)
        return emit_progress(
            text, incident=incident, executor_observation=executor_observation, delegated_activity=delegated_activity,
            narration=narration, reasoning=reasoning, card_row=card_row, card_row_id=card_row_id,
            observation_attempt=observation_attempt)

    def _emit_typing_start(self) -> None:
        if self._event_queue is None or self._current_chat_id is None:
            return
        try:
            self._event_queue.put({
                "type": "typing_start",
                "chat_id": self._current_chat_id,
                "task_id": str(self._current_task_id or ""),
                "phase": "thinking",
                "ts": utc_now_iso(),
            })
        except Exception:
            log.warning("Failed to emit typing start event", exc_info=True)

    def _emit_task_heartbeat(self, task_id: str, phase: str) -> None:
        if self._event_queue is None:
            return
        try:
            self._event_queue.put({
                "type": "task_heartbeat", "task_id": task_id,
                "phase": phase, "ts": time.time(),  # the start's own clock: ISO of the same tick can precede it
                **self._subagent_progress_meta(phase),
            })
        except Exception:
            log.warning("Failed to emit task heartbeat event", exc_info=True)

    def _record_executor_facts(
        self, task: Dict[str, Any], cap_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Stamp the RESOLVED executor/route onto the live task metadata.

        The resolution has exactly one owner (`resolve_subagent_dispatch`, which
        stamped `effective_executor`/`executor_route` onto the task record at
        dispatch); this projects that record where the frame assembler below
        already reads its execution facts, so the UI chip is a projection of the
        decision rather than a second derivation of it. An unresolved dispatch
        records nothing — no fact, no chip. A BLOCKED harness pin (#363) records
        the route the pin named and the resolution refused, from the cap_info
        projection `_fill_executor_blocked_caps` wrote, so the child's card can
        say `{harness} · blocked` beside its typed unstarted terminal (a refused route,
        an unprepared folder or input files, hidden or uncheckable tools); a pin blocked at
        dispatch keeps an empty durable route, a refused start keeps its route with
        ``blocked`` (only ``harness`` is audited). A blocked API-model actor names no route and stays chip-less.
        """
        if not isinstance(self._current_task_metadata, dict):
            return
        effective = str(task.get("effective_executor") or "")
        if not effective:
            return
        route = str(task.get("executor_route") or "")
        if effective == "blocked":
            route = str((cap_info or {}).get("executor_blocked_route") or "")
            if not route:
                return
        self._current_task_metadata["effective_executor"] = effective
        # The OPAQUE harness id, verbatim from the route Claudexor was asked for
        # — Ouroboros never interprets it, and the UI only prints it.
        self._current_task_metadata["executor_route"] = route

    def _subagent_progress_meta(self, event: str) -> Dict[str, Any]:
        metadata = self._current_task_metadata if isinstance(self._current_task_metadata, dict) else {}
        task_id = str(self._current_task_id or metadata.get("subagent_task_id") or metadata.get("task_id") or "")
        meta = subagent_message_meta(metadata, task_id=task_id, event=event or "progress")
        # The origin label rides every progress/heartbeat frame of the turn.
        meta.update(live_card_origin_meta(None, metadata))
        return meta

    def _start_task_heartbeat_loop(self, task_id: str) -> Optional[threading.Event]:
        if not task_id.strip():
            return None
        interval = 30
        stop = threading.Event()
        # WS3: stamp liveness at turn start and on every tick, INDEPENDENT of the event
        # queue, so the watchdog can spot a wedged in-process chat turn even when this
        # agent has no event queue (the direct chat lane).
        self._last_activity_ts = time.monotonic()
        emit = self._event_queue is not None
        if emit:
            self._emit_task_heartbeat(task_id, "start")

        def _loop() -> None:
            while not stop.wait(interval):
                self._last_activity_ts = time.monotonic()
                if emit:
                    self._emit_task_heartbeat(task_id, "running")

        threading.Thread(target=_loop, daemon=True).start()
        return stop


def _resolve_intentional_empty(ctx: Any, usage: Dict[str, Any], text: Any) -> tuple[bool, bool, Any]:
    """Resolve empty finals before outcome derivation; ``(replaced, intentional, text)``.

    The loop's accepting exit stamps ``usage["wake_silent"]`` (loop_delivery): the wake's
    words, even empty, are internal, and the pipeline decides what its outcome publishes.
    """
    ok_status = str(usage.get("execution_status") or usage.get("result_status") or "") not in {"failed", "infra_failed"}
    presence = (getattr(ctx, "_presence_completion_accepted", False)
                and (getattr(ctx, "_presence_completion", None) or {}).get("outcome") in {"silent", "tool_delivered"}
                and ok_status)
    intentional_empty = presence or usage.get("wake_silent") is True
    if not isinstance(text, str) or (not text.strip() and not intentional_empty):
        if ctx is not None:
            ctx._presence_completion_accepted = False
        usage.pop("wake_silent", None)
        return True, False, "⚠️ The model returned an empty response, and why is not known. What this work did before that stays recorded."
    return False, intentional_empty, text


def make_agent(
    repo_dir: str,
    drive_root: str,
    event_queue: Any = None,
    *,
    budget_drive_root: str = "",
) -> OuroborosAgent:
    env = Env(
        repo_dir=pathlib.Path(repo_dir),
        drive_root=pathlib.Path(drive_root),
        budget_drive_root=(pathlib.Path(budget_drive_root) if budget_drive_root else None),
    )
    return OuroborosAgent(env, event_queue=event_queue)

# Keep historical agent bindings for callers and agent_dispatch._agent().
from ouroboros.agent_dispatch import (  # noqa: E402, F401 -- intentional public re-exports
    _record_executor_resolution,
    _blocked_executor_terminal,
    _start_refusal_terminal,
    _persist_early_origin_stub,
    _budget_exhausted_message,
    _budget_resume_policy,
    _queued_budget_exhausted_message,
    _physical_calls_after_budget_rail,
    _initial_effort_for,
    resolve_dispatch_axes,
    _DELEGATE_VERBS,
    preflight_delegate_visibility,
    reset_nanny_economics_marks,
    emit_dispatch_resolution,
    capability_delta_prompt_block,
)
