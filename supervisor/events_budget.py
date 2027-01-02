"""Usage accounting and budget-pause events reported by workers.

One owner for folding a worker's reported usage into the ledger and for the two
budget fences a paused root raises: the pause itself and the admission fence
that keeps its descendants out of the queue — including the per-row HOLD that
survives lifting that fence, and the explicit selection that releases one row
(#1196, owner Q9).
"""

from __future__ import annotations

import json
import logging
import copy
from contextlib import contextmanager
import pathlib
import time
import uuid
from typing import Any, Callable, Dict, Optional
from ouroboros._usage_rows import REVIEW_ATTRIBUTION_KEYS
from ouroboros.contracts.record_contract import RECORD_CONTRACT_VERSION
from ouroboros.event_usage import event_token_counts
from ouroboros._usage_response import provider_cost_value
from ouroboros.delegate_custody_usage import disclosed_input_split
# Re-export the shared queue/money predicate and the historical hold key.
from ouroboros.budget_pause import BUDGET_HOLD_KEY, budget_fence_selected  # noqa: F401
from ouroboros.delegate_recovery import owner_restart_in_progress
from ouroboros.owner_quiz import project_wait_end
from ouroboros.utils import append_jsonl, utc_now_iso
from ouroboros.task_results import STATUS_SCHEDULED, write_task_result
from ouroboros.work_stop import (
    SELECTION_KEY, app_stop_child_hold, clear_refusal, continuation_refusal, declare_stop, direct_selection,
    hold_fact as budget_hold_fact, is_saved_work_hold, pause_marker, record_policy, release_refusal, resume_selection,
    same_selection, saved_warm_sleep, selection_record, stop_record, writer_wait,
)

log = logging.getLogger(__name__)


from supervisor.log_addressing import TASK_LINEAGE_FIELDS, address_ctx_event as _address_ctx
from supervisor.log_addressing import address_task_event as _address_task_event
from supervisor.program_turn import carry_note_binding


def _handle_llm_usage(evt: Dict[str, Any], ctx: Any) -> None:
    usage_raw = evt.get("usage")
    usage: Dict[str, Any] = usage_raw if isinstance(usage_raw, dict) else {}
    # Earlier search emitters kept the raw BYOK fee in usage, beside the normalized total (possibly null).
    if (evt.get("source") == "web_search" and evt.get("provider") == "openrouter"
            and "cost_final" in evt and "cost" in evt):
        usage = {**usage, "cost": evt["cost"], "cost_final": evt["cost_final"], "cost_estimated": False}

    # Real-progress signal (activity model): a completed LLM round is genuine work,
    # not just process liveness. Stamp last_progress_at so the timeout enforcer keeps
    # an actively-working task alive (distinct from the 30s liveness heartbeat).
    # The telemetry lane may serve this row long after the round. Main's control close and usage share the
    # receipt time; other emitters still use their source event time. The spend record keeps its own date.
    _tid = str(evt.get("task_id") or "")
    _running = getattr(ctx, "RUNNING", None)
    if _tid and isinstance(_running, dict):
        _m = _running.get(_tid)
        # Mutate IN PLACE — _m is the same object RUNNING already holds. A write-back
        # (`_running[_tid] = _m`) would resurrect a task a cross-thread cancel popped
        # between the get and the write; mutating a popped dict is simply harmless.
        if isinstance(_m, dict):
            if type(attempt := evt.get("task_attempt")) is int and attempt >= 0:
                from supervisor.events_worker_reports import note_progress

                note_progress({"ts": evt.get("response_received_at", evt.get("ts")), "task_attempt": attempt},
                              _m, clock=time.time)
            # Task-tree attribution: the durable llm_usage row declares
            # root/parent/delegation/lane fields. The worker's per-task endpoint
            # (``log_addressing.task_event_queue``) stamps them by value at the
            # producer, so usage keeps its attribution whether this thread
            # handles it before or after the task leaves RUNNING;
            # the RUNNING record only fills a gap an older or partial emitter
            # left (emitter-supplied values win).
            _task = _m.get("task") if isinstance(_m.get("task"), dict) else {}
            for _field in TASK_LINEAGE_FIELDS:
                if not evt.get(_field) and _task.get(_field):
                    evt[_field] = str(_task.get(_field))

    # Normalize usage across loop.py, web_search, review and delegated-run producers.
    # Each counter keeps its own knowledge state (#1578): a missing or malformed field
    # neither drops the event (dispatch_event would swallow it, losing the round) nor
    # claims the provider measured zero tokens.
    token_counts = event_token_counts(usage, evt)
    input_split = disclosed_input_split(usage.get("input_token_usage"))
    prompt_cache_ttl = str(usage.get("prompt_cache_ttl") or evt.get("prompt_cache_ttl") or "")
    ledger_attempt_ids = [
        str(value)
        for value in (usage.get("ledger_attempt_ids") or evt.get("ledger_attempt_ids") or [])
        if value
    ]

    raw_cost = usage.get("cost")
    if raw_cost is None and not usage.get("cost_invalid"):
        raw_cost = evt.get("cost")
    resolved_cost = provider_cost_value(raw_cost)
    cost_known = resolved_cost is not None
    cost_invalid = not cost_known and bool(raw_cost is not None or usage.get("cost_invalid") or evt.get("cost_invalid"))

    # One compatibility-projection write per marked turn, off the loop: the event only
    # marks the context dirty and the display-projection duty writes it
    # (``display_projections``), so N events in one drain cost one ledger render
    # and one STATE_LOCK acquisition, never N. The event row (and its live frame)
    # therefore says ``deferred``, not the outcome of that write.
    from ouroboros.display_projections import mark_budget_dirty

    mark_budget_dirty(ctx)  # thread-safe: the telemetry thread and the loop both arrive here
    # The same pass re-reads this root's live heartbeat figure (``LIVE_ROOT_COSTS``).
    from ouroboros.cost_projection import LIVE_ROOT_COSTS
    LIVE_ROOT_COSTS.mark(getattr(ctx, "DRIVE_ROOT", None), evt.get("root_task_id") or _tid)

    # Server-side web-search citations ({url,title,content}, capped at 20 in
    # llm.py). Persisted so post-hoc audits (e.g. the GAIA leakage audit) can see
    # what the native web-search tool actually fetched — the search happens on the
    # provider side and never appears in tools.jsonl.
    web_search_sources = usage.get("web_search_sources")
    # Host-owned sealed-reasoning pin fact (issue #468): why same-model provider
    # failover was withheld on this call. Bounded {"sealed", "artifact"} dict.
    reasoning_pin = usage.get("reasoning_pin")
    # Provider wire projection / clamp of the requested reasoning effort
    # ({requested, applied, reason, model}); persisted so the owner can audit
    # what tier the provider actually received.
    effort_clamped = usage.get("reasoning_effort_clamped")

    usage_event = {
        "ts": evt.get("ts", utc_now_iso()),
        "type": "llm_usage",
        "record_contract_version": RECORD_CONTRACT_VERSION,
        "task_id": evt.get("task_id", ""),
        "root_task_id": evt.get("root_task_id", ""),
        "parent_task_id": evt.get("parent_task_id", ""),
        "delegation_role": evt.get("delegation_role", ""),
        "task_group_id": evt.get("task_group_id", ""),
        "requested_model_lane": evt.get("requested_model_lane", evt.get("model_lane", "")),
        "effective_model_lane": evt.get("effective_model_lane", ""),
        "category": evt.get("category", "other"),
        "model": evt.get("model", ""),
        "api_key_type": evt.get("api_key_type", ""),
        "model_category": evt.get("model_category", "other"),
        "provider": evt.get("provider") or usage.get("provider", ""),
        "source": evt.get("source", ""),
        **{key: evt[key] for key in ("llm_call_id", "execution_id", "round_id", "round", "session_id",
                                    "task_attempt", "execution_owner", "_is_direct_chat") if key in evt},
        **({"session_id": usage["session_id"]} if "session_id" not in evt and usage.get("session_id") else {}),
        **{key: str(evt[key]) for key in REVIEW_ATTRIBUTION_KEYS if evt.get(key)},  # #807: the review wave/slot
        "cost_estimated": bool(evt.get("cost_estimated") or usage.get("cost_estimated")),
        "cost": resolved_cost,
        "cost_known": cost_known,
        "cost_invalid": cost_invalid,
        "cost_final": cost_known and not bool(evt.get("cost_estimated") or usage.get("cost_estimated"))
                      and usage.get("cost_final", evt.get("cost_final", True)) is not False,
        **token_counts,
        **({"input_token_usage": input_split} if input_split is not None else {}),
        "prompt_cache_ttl": prompt_cache_ttl,
        "accounting_authority": "physical_attempt_ledger",
        "projection_update_status": "deferred",
        "ledger_attempt_ids": ledger_attempt_ids,
        **({"chat_id": evt["chat_id"]} if evt.get("chat_id") is not None else {}),
        **({"web_search_sources": web_search_sources} if isinstance(web_search_sources, list) and web_search_sources else {}),
        **({"reasoning_pin": reasoning_pin} if isinstance(reasoning_pin, dict) and reasoning_pin else {}),
        **({"reasoning_effort_clamped": effort_clamped} if isinstance(effort_clamped, dict) and effort_clamped else {}),
        **{key: usage[key] for key in ("effort", "request_wire", "effort_resolution", "claudexor")
           if isinstance(usage.get(key), dict)},
    }
    _address_ctx(ctx, usage_event)
    try:
        append_jsonl(ctx.DRIVE_ROOT / "logs" / "events.jsonl", usage_event)
    except Exception:
        log.warning("Failed to log llm_usage event to events.jsonl", exc_info=True)
    # ONE live frame (sink copy suppressed).
    try:
        ctx.bridge.push_log(usage_event)
    except Exception:
        log.debug("Failed to forward llm_usage to live logs", exc_info=True)


def _handle_processing_standard_retry(evt: Dict[str, Any], ctx: Any) -> None:
    """The provider answered this work's own Standard retry (``llm_observability.standard_retry_marker``), whose
    worker stored it first (``terminal_projection.mark_standard_retry``), an ended attempt's too. The store takes it
    here when that worker could not, and an ending's card is repainted here once, the repaint its worker owed or this
    write's own. The live card reads that stored fact (``gateway.state``): the write moves the store's revision, so no
    queue row copies it. Another attempt's frame and a repeated one change nothing."""
    task_id, attempt = str(evt.get("task_id") or ""), evt.get("task_attempt")
    if not task_id or type(attempt) is not int or attempt < 0:  # a direct or Presence turn's first stored attempt is 0
        return
    from ouroboros.terminal_projection import mark_standard_retry
    from supervisor.queue import _queue_lock

    with _queue_lock:  # a forked child's canonical store
        meta = (getattr(ctx, "RUNNING", None) or {}).get(task_id)
        task = meta.get("task") if isinstance(meta, dict) and isinstance(meta.get("task"), dict) else next(
            (row for row in getattr(ctx, "PENDING", None) or () if isinstance(row, dict) and row.get("id") == task_id), {})
        root = task.get("budget_drive_root") or getattr(ctx, "DRIVE_ROOT", None)
    if root:
        mark_standard_retry(root, task_id, attempt)


@contextmanager
def _parking_lock():
    """Fence children under Q. Revoke their exact durable grants once outside it."""
    from supervisor import queue as q
    from supervisor.budget_resume import revoke_exact_budget_resume
    revoked = []
    try:
        with q._queue_lock:
            yield revoked
    finally:
        for member, copy_row, marker in revoked:
            seen = {key: copy_row.get(key) for key in (BUDGET_HOLD_KEY, SELECTION_KEY)}
            revoke_exact_budget_resume(copy_row, "new_root_budget_fence")
            with q._queue_lock:
                if member.get("_budget_pause") is marker and "_budget_pause_resume" not in member:
                    for key in ("_budget_pause_resume", "_budget_pause", BUDGET_HOLD_KEY, SELECTION_KEY):
                        if key in seen and member.get(key) is not seen[key]:
                            continue  # set after the copy (a stop's hold): the newer decision stays
                        if key in copy_row:
                            member[key] = copy_row[key]
                        else:
                            member.pop(key, None)


def root_budget_latch(root_task_id, pause, existing, *, resumed):
    """Only a selection of the standing latch starts a new generation on another park."""
    previous_id = existing.get("fence_id")
    standing_id = None if resumed else previous_id
    fence_id = str(pause.get("fence_id") or standing_id or uuid.uuid4().hex)
    row = {"status": "paused", "scope": "root", "root_task_id": root_task_id,
           "fence_id": fence_id, "auto_resume": False,
           "paused_at": str(pause.get("paused_at") or existing.get("paused_at") or utc_now_iso())}
    inherits_owner = existing.get("cause") == "owner_pause" and (not resumed or fence_id == previous_id)
    if pause.get("reason") == "owner" or pause.get("cause") == "owner_pause" or inherits_owner:
        row["cause"] = "owner_pause"
    return row


def _set_root_budget_pause_locked(root_task_id: str, pause: Dict[str, Any], *,
                                  prior_root: Optional[Dict[str, Any]] = None, revoked=None) -> Dict[str, Any]:
    """Install the sole root-budget latch under Q. Restore supplies the root before parking
    changed its carriers. Its selection must match the current latch to start a new generation."""
    from supervisor import queue as queue_mod

    root_task_id = str(root_task_id or "").strip()
    if not root_task_id:
        raise ValueError("root budget pause requires root_task_id")
    existing = queue_mod.BUDGET_ROOT_FENCES.get(root_task_id) or {}
    root_rows = ([prior_root] if prior_root is not None else
                 list(queue_mod.PENDING) + [m.get("task", {}) for m in queue_mod.RUNNING.values()])
    resumed = any(str(t.get("id") or "") == root_task_id and budget_fence_selected(t, existing)
                  for t in root_rows)
    row = root_budget_latch(root_task_id, pause, existing, resumed=resumed)
    queue_mod.BUDGET_ROOT_FENCES[root_task_id] = row
    if existing.get("fence_id") != row["fence_id"]:
        from supervisor.budget_resume import revoke_exact_budget_resume

        for member in queue_mod.PENDING:
            if str(member.get("root_task_id") or "") != root_task_id or member.get("id") == root_task_id:
                continue
            if isinstance(handoff := member.get("_budget_pause_resume"), dict):
                if revoked is None:
                    revoke_exact_budget_resume(member, "new_root_budget_fence")
                else:
                    marker = dict(handoff.get("pause") or {})
                    revoked.append((member, dict(member), marker))
                    del member["_budget_pause_resume"]
                    member["_budget_pause"] = marker
            if isinstance(member.get(SELECTION_KEY), dict) and budget_hold_fact(member) is None:
                hold_budget_row(member, reason=HOLD_ROOT_FENCE_LIFTED,
                                extra={"root_task_id": root_task_id, "fence_id": row["fence_id"]})
    return row


def finish_resume_clock(meta: dict, paused_sec: float) -> None:
    """Apply a confirmed total to the matched interval, preserving Resume selection."""
    task = meta["task"]
    resume = task.get("_budget_pause_resume") or {}
    meta["budget_paused_sec"] = paused_sec
    meta.pop("sleep_parked_at", None)
    if resume.get("authority") == "explicit_resume":
        task["_budget_pause_resume"] = {key: value for key, value in resume.items()
                                       if key != "sleep_exclusion_since"}
    else:
        task.pop("_budget_pause_resume", None)


def _resume_observation(meta: dict, drive_root: Any) -> dict:
    from ouroboros.budget_pause import budget_pause_row

    task = meta["task"]
    if not (task.get("_budget_pause_resume") or {}).get("sleep_exclusion_since"):
        return {}  # No pending clock observation: ordinary recovery needs no storage read.
    return budget_pause_row(pathlib.Path(task.get("budget_drive_root") or drive_root), task["id"])


def _apply_consumed_resume(meta: Any, row: dict, evt: Optional[Dict[str, Any]] = None) -> bool:
    """Project the matching consumption; lineage permission belongs to Resume admission."""
    from ouroboros.budget_pause import STATE_RESUMED

    task = meta.get("task") if isinstance(meta, dict) else None
    resume = (task.get("_budget_pause_resume") if isinstance(task, dict) else None) or {}
    evt = evt or {"task_attempt": meta.get("attempt") if isinstance(meta, dict) else None,
                  **{key: resume.get(key) for key in ("pause_id", "grant_id")}}
    if (not isinstance(task, dict) or meta.get("attempt") != evt.get("task_attempt")
            or resume.get("pause_id") != evt.get("pause_id")
            or resume.get("grant_id") != evt.get("grant_id")
            or not resume.get("sleep_exclusion_since")
            or meta.get("sleep_parked_at") != resume["sleep_exclusion_since"]):
        return False
    grant = row.get("grant") or {}
    if (row.get("state") != STATE_RESUMED
            or row.get("pause_id") != evt.get("pause_id")
            or grant.get("grant_id") != evt.get("grant_id") or not grant.get("consumed_at")
            or grant.get("revoked_at")
            or row.get("source_ref") != resume.get("source_ref")
            or row.get("pause_generation") != resume.get("pause_generation")
            or grant.get("generation") != resume.get("grant_generation")
            or grant.get("granted_at_ts") != resume["sleep_exclusion_since"]
            or row.get("task_attempt") != evt.get("task_attempt")):
        return False
    finish_resume_clock(meta, float(row["paused_duration_sec"]))
    return True


def fold_consumed_resume(meta: Any, drive_root: Any, evt: Optional[Dict[str, Any]] = None) -> bool:
    """Recover a captured clock from storage; an unavailable observation changes nothing."""
    try:
        row = _resume_observation(meta, drive_root)
    except Exception:
        return False
    return _apply_consumed_resume(meta, row, evt)


def _handle_budget_pause(evt: Dict[str, Any], ctx: Any) -> None:
    """An unstarted task can replay. An exact pause has already run and its worker saved
    the continuation before unwinding. The durable row supplies its identity and source."""
    if evt.get("phase") == "consumed":
        from ouroboros.store import acquisition_budget, StoreBusy
        from supervisor.queue import _queue_lock

        task_id = str(evt.get("task_id") or "")
        with _queue_lock:
            meta = ctx.RUNNING.get(task_id)
            if not isinstance(meta, dict):
                return
            captured = {"task": dict(meta.get("task") or {})}
        try:
            with acquisition_budget(0):
                observed = _resume_observation(captured, ctx.DRIVE_ROOT)
        except StoreBusy as exc:
            if exc.reason != "contention":
                log.warning("Resume clock store unavailable for %s: %s", task_id, exc)
            return  # The existing assignment tick reobserves the same consumption.
        except Exception:
            log.warning("Resume clock observation unavailable for %s", task_id, exc_info=True)
            return
        with _queue_lock:
            if ctx.RUNNING.get(task_id) is meta:
                _apply_consumed_resume(meta, observed, evt)
        return
    task_id = str(evt.get("task_id") or "")
    pause = evt.get("resource_limit") if isinstance(evt.get("resource_limit"), dict) else {}
    if pause.get("exact_continuation") and isinstance(pause.get("checkpoint"), dict):
        from ouroboros.budget_pause import BudgetPauseSuperseded
        try:
            install_exact_budget_pause(ctx, task_id, pause["checkpoint"], evt=evt)
        except BudgetPauseSuperseded:
            log.debug("A newer queue transition owns %s", task_id)
        return
    if not task_id or not pause.get("replay_safe") or pause.get("physical_calls") != 0:
        raise ValueError("budget pause requires a replay-safe zero-dispatch task")
    prestart = bool(pause.get("before_task_start"))
    with _parking_lock() as revoked:
        meta = ctx.RUNNING.get(task_id)
        task = meta.get("task") if isinstance(meta, dict) and isinstance(meta.get("task"), dict) else None
        direct = task is None and prestart and evt.get("_is_direct_chat")
        if direct and isinstance(evt.get("task"), dict) and evt["task"].get("id") == task_id:
            task = evt["task"]
        if task is None:
            raise RuntimeError(f"budget-paused task is not running: {task_id}")
        if prestart:
            from ouroboros.cancel_intents import active_intent
            if active_intent(task.get("budget_drive_root") or ctx.DRIVE_ROOT, task_id):
                return  # the accepted Stop owns settlement, never a later Pause event
            import math
            from ouroboros.owner_wait import governing_continuation
            spent = pause.get("execution_consumed_sec")
            attempt = int((meta or {}).get("attempt") or task.get("_attempt") or 1)
            if (attempt != 1 or pause.get("task_attempt") != attempt or evt.get("task_attempt") != attempt
                    or not pause.get("fence_id") or pause.get("cause") != "owner_pause"
                    or type(spent) not in (int, float) or not math.isfinite(spent) or spent < 0
                    or governing_continuation(task) or task.get("original_task_id") or task.get("timeout_retry_from")):
                raise ValueError("pre-start Pause requires this fresh attempt's no-body evidence")
        if str(pause.get("scope") or "") == "root":
            root_row = _set_root_budget_pause_locked(
                str(pause.get("root_task_id") or evt.get("root_task_id") or ""), pause, revoked=revoked)
            pause = {**pause, **root_row, "status": "paused_before_dispatch",
                     "replay_safe": True, "physical_calls": 0}
        pause = {"paused_at": evt.get("ts") or utc_now_iso(), **pause}  # when it was refused, not when the word came
        resumed_task = dict(task)
        if task.get("_presence_turn"):  # a Presence turn parks as its own built record, never the lane seed (#2566)
            from ouroboros.presence_carrier import park_record
            resumed_task = park_record(task, ctx.DRIVE_ROOT, evt.get("task"))
        resumed_task["_budget_pause"] = dict(pause)
        if prestart:
            carry_note_binding(meta, attempt, resumed_task, evt.get("task"))
            resumed_task.update(_attempt=attempt, _execution_handoff_sec=pause["execution_consumed_sec"])
        ctx.RUNNING.pop(task_id, None)
        if direct:
            resumed_task.setdefault("priority", 1)
            resumed_task.setdefault("queued_at", utc_now_iso())
        if not any(str(item.get("id") or "") == task_id for item in ctx.PENDING):
            ctx.PENDING.append(resumed_task)
            ctx.sort_pending()
        slot = ctx.WORKERS.get(evt.get("worker_id"))  # a dead worker's is its reaper's to let go
        if slot is not None and slot.busy_task_id == task_id and not getattr(slot, "reaping", False):
            slot.busy_task_id = None
    from ouroboros.pause_notices import notice_fields
    episode_id = uuid.uuid4().hex
    try:
        write_task_result(
            ctx.DRIVE_ROOT,
            task_id,
            STATUS_SCHEDULED,
            _field_projector=lambda current, incoming: {
                **incoming, **notice_fields(current, ctx.DRIVE_ROOT, task_id, episode_id, "owner" if prestart else "budget")},
            reason_code="owner_pause" if prestart else "budget_exhausted",
            resource_limit=pause,
            result=("Task paused before its body started; explicit resume or cancel required." if prestart else
                    "Task paused before its first model dispatch; explicit resume or cancel required."),
        )
    except Exception:
        log.warning("Failed to persist budget pause for %s", task_id, exc_info=True)
    event = {
        "ts": evt.get("ts", utc_now_iso()),
        "type": "budget_scope_paused",
        "task_id": task_id,
        "task_type": evt.get("task_type") or task.get("type"),
        **pause,
    }
    _address_task_event({task_id: meta} if isinstance(meta, dict) else None, ctx.DRIVE_ROOT, event)
    append_jsonl(ctx.DRIVE_ROOT / "logs" / "events.jsonl", event)
    ctx.persist_queue_snapshot(reason="budget_pause_before_dispatch")
    try:
        ctx.bridge.push_log(event)
    except Exception:
        log.warning("Failed to forward budget pause to Activity", exc_info=True)


def _owner_park_fence_id(result_root: pathlib.Path, root_task_id: str) -> Optional[str]:
    """Read the current owner fence before Q. A superseded pause carries an old id.
    A released fence returns the empty id for the generation rule. An unreadable fence
    returns None so parking can preserve the current latch or the reaper can retry."""
    from ouroboros.owner_pause import fence_closed, read_fence
    from ouroboros.store import acquisition_budget

    try:
        with acquisition_budget(0):
            current = read_fence(result_root, root_task_id)
    except Exception:
        log.warning("Owner fence of %s is unreadable at its park", root_task_id, exc_info=True)
        return None
    return str(current.get("fence_id") or "") if fence_closed(current) else ""


class OwnerFenceUnknown(RuntimeError):
    """A deferring park met an unreadable current owner fence; nothing was changed."""


def acceptance_park_owner(fence: Dict[str, Any], worker: Any, task_id: str, attempt: int, *,
                          direct_turn: bool = False) -> Optional[Dict[str, Any]]:
    """Q held: whom an exact park binds its attempt's acceptance fence to, or None. Only the physical owner of
    this attempt can carry its paused continuation. The inline conversation executor owns its fence in this
    process, like a direct chat turn."""
    from ouroboros.task_carrier import INLINE_EXECUTORS

    owner = fence.get("pooled_owner")
    inline = worker is not None and getattr(worker, "executor", "worker") in INLINE_EXECUTORS
    parked = ({"direct_owner": {"task_attempt": attempt}}
              if (direct_turn or inline) and "pooled_owner" not in fence else None)
    if (not direct_turn and worker is not None and isinstance(owner, dict) and worker.busy_task_id == task_id
            and type(owner.get("pid")) is int and owner["pid"] == worker.proc.pid
            and type(owner.get("task_attempt")) is int and owner["task_attempt"] == attempt):
        parked = {"pooled_owner": dict(owner)}
    return parked


def bind_paused_continuation(fence: Dict[str, Any], task_id: str, parked: Optional[Dict[str, Any]],
                             pause: Dict[str, Any]) -> None:
    """Q held: the still-active acceptance fence of ``task_id`` keeps ``parked`` with the exact pause it parked
    under; only that pause's consumed Resume rebinds it (``queue_transitions._consumed_acceptance_handoff``)."""
    if parked and fence.get("status") == "active" and fence.get("task_id") == task_id:
        fence["paused_continuation"] = {**parked,
            **{key: pause[key] for key in ("pause_id", "pause_generation", "source_ref")}}


def latch_root_park_locked(marker: Dict[str, Any], owner_fence: Optional[str], *, revoked=None) -> None:
    """Q held: a root-scope park raises its tree's latch under the generation rule, an owner's under the owner
    fence read before Q (``_owner_park_fence_id``: its id, ``""`` released); ``None`` (unread) keeps the
    current latch. The marker names the latch it parks under."""
    from supervisor import queue as queue_mod

    if marker["scope"] != "root":
        return
    latch = queue_mod.BUDGET_ROOT_FENCES.get(marker["root_task_id"])
    if owner_fence is not None:
        if owner_fence:
            marker["fence_id"] = owner_fence
        latch = _set_root_budget_pause_locked(marker["root_task_id"], marker, revoked=revoked)
    if latch:
        marker["fence_id"] = latch["fence_id"]


def install_exact_budget_pause(ctx: Any, task_id: str, checkpoint: Dict[str, Any], *,
                               evt: Dict[str, Any] | None = None,
                               source: str = "worker_event",
                               defer_unknown_owner_fence: bool = False) -> Dict[str, Any]:
    """Park the saved attempt under Q, including direct turns. Publish after releasing Q.
    Only a published capture of this exact transition confirms the park; failures leave it pausing for retry.
    An unreadable owner fence defers reaping. A live park preserves the existing root latch."""
    from ouroboros.budget_pause import (
        BudgetPauseSuperseded, STATE_PAUSED, STATE_PAUSING, budget_pause_row, exact_pause_marker,
    )
    from ouroboros.model_detach import detached_fields, is_detach
    from supervisor import queue as queue_mod

    evt = evt or {}
    sort_pending = getattr(ctx, "sort_pending", None) or queue_mod.sort_pending
    from supervisor.queue_publication import barrier_of, mark_dirty_locked, writer_alive

    persist_snapshot = barrier_of(ctx) or queue_mod.publish_queue_snapshot
    pause_id = str(checkpoint.get("pause_id") or "")
    if not task_id or not pause_id:
        raise ValueError("exact budget pause requires task_id and pause_id")
    with queue_mod._queue_lock:
        meta = ctx.RUNNING.get(task_id)
        task = meta.get("task") if isinstance(meta, dict) and isinstance(meta.get("task"), dict) else None
        direct_turn = False
        if task is None and evt.get("_is_direct_chat") and isinstance(evt.get("task"), dict) \
                and str(evt["task"].get("id") or "") == task_id:
            task = dict(evt["task"])
            meta = {"task": task, "attempt": int(task.get("_attempt") or 1), "worker_id": None}
            direct_turn = True
        if task is None:
            raise RuntimeError(f"budget-paused task is not running: {task_id}")
    result_root = pathlib.Path(task.get("budget_drive_root") or ctx.DRIVE_ROOT)
    row = budget_pause_row(result_root, task_id)
    attempt = int(meta.get("attempt") or task.get("_attempt") or 1)
    if (row.get("pause_id") != pause_id or row.get("state") not in {STATE_PAUSING, STATE_PAUSED}
            or int(row.get("task_attempt") or 0) != attempt or not row.get("source_ref")):
        raise ValueError(f"exact budget pause {pause_id} has no live durable row for attempt {attempt}")
    if row.get("external_custody"):
        from ouroboros.sleep_custody import accepted_receipt
        if not accepted_receipt(task_id, row):
            raise ValueError("cold external custody has no exact body acceptance")
    marker = exact_pause_marker(row, default_root=str(task.get("root_task_id") or task_id))
    paused_task = dict(task)
    if task.get("_presence_turn"):
        from ouroboros.presence_carrier import park_record
        paused_task = park_record(task, result_root, evt.get("task"))
    owner_fence = (_owner_park_fence_id(result_root, marker["root_task_id"])
                   if marker["scope"] == "root" and row.get("reason") == "owner" else "")
    if owner_fence is None and defer_unknown_owner_fence:
        raise OwnerFenceUnknown(f"current owner fence of {marker['root_task_id']} is unreadable")
    from supervisor.park_confirmation import ParkTicket, finish_exact_park, synchronous_park

    # The following carrier frame can retire the transport's waiter. For a
    # moved Presence turn, publish its queue custody and envelope first.
    deferred = source == "worker_event" and not task.get("_presence_turn") and writer_alive()
    ticket = ParkTicket(source=source, grant_id=str((row.get("grant") or {}).get("grant_id") or ""),
                        ts=evt.get("ts") or utc_now_iso())
    with synchronous_park(ticket, enabled=not deferred):
        with _parking_lock() as revoked:
            if ctx.RUNNING.get(task_id) is not (None if direct_turn else meta):
                raise BudgetPauseSuperseded(f"parking attempt changed: {task_id}")
            pending = next((item for item in ctx.PENDING if item.get("id") == task_id), None)
            if pending is not None:
                current = (pending.get("_budget_pause") or {}).get("checkpoint") or {}
                if current.get("pause_id") != pause_id or pending.get("_budget_pause_resume"):
                    raise BudgetPauseSuperseded(f"queued pause changed: {task_id}")
                paused_task = pending
            fence = queue_mod.ACCEPTANCE_FENCES.get(marker["root_task_id"]) or {}
            parked = acceptance_park_owner(fence, ctx.WORKERS.get(meta.get("worker_id")), task_id, attempt,
                                           direct_turn=direct_turn)
            bind_paused_continuation(fence, task_id, parked, row)
            latch_root_park_locked(marker, owner_fence, revoked=revoked)
            if not direct_turn and isinstance(meta, dict) and isinstance(meta.get("task"), dict):
                from ouroboros.owner_model import preserve_carrier
                paused_task.update(preserve_carrier(meta["task"], paused_task))
                carry_note_binding(meta, attempt, paused_task, meta["task"], evt.get("task"))
            ctx.RUNNING.pop(task_id, None)
            paused_task["_budget_pause"] = marker
            paused_task["_park_confirmation"] = ticket
            # The worker recorded detachment on the durable pause, after it received its task.
            paused_task.update(detached_fields(paused_task, row))
            if task.get("_is_direct_chat") or evt.get("_is_direct_chat"):
                counter = getattr(queue_mod, "QUEUE_SEQ_COUNTER_REF", None)
                if isinstance(counter, dict) and "_queue_seq" not in paused_task:
                    counter["value"] = int(counter.get("value") or 0) + 1
                    paused_task["_queue_seq"] = counter["value"]
                if "priority" not in paused_task:
                    paused_task["priority"] = queue_mod._task_priority(str(paused_task.get("type") or "task"))
                paused_task.setdefault("queued_at", utc_now_iso())
                paused_task["_attempt"] = attempt  # the attempt this pause row was just checked against
                paused_task["_is_direct_chat"] = True
            if pending is None:
                if (not direct_turn and row.get("reason") == "sleep" and not is_detach(row.get("sleep"))
                        and (paused_task.get("_budget_pause_resume") or {}).get("pause_id") != pause_id):
                    paused_task.pop("_budget_pause_resume", None)
                ctx.PENDING.append(paused_task)
                sort_pending()
            slot = ctx.WORKERS.get(evt.get("worker_id") if evt else meta.get("worker_id"))  # a dead worker's is its reaper's to let go
            if slot is not None and slot.busy_task_id == task_id and not getattr(slot, "reaping", False):
                slot.busy_task_id = None
            mark_dirty_locked("budget_pause_exact_continuation")
        if not deferred:
            finish_exact_park(ctx, paused_task, marker, ticket,
                              persisted=persist_snapshot(reason="budget_pause_exact_continuation"), row=row)
    return marker


def _handle_budget_resume_child(evt: Dict[str, Any], ctx: Any) -> None:
    """A root (or its verified retry) selects a descendant, an intermediate parent its direct child.
    Resume checks the root's current grant or, for an app-stop hold, the root's current dispatch."""
    from ouroboros.owner_mailbox import write_task_message
    from ouroboros.work_stop import keep_child_resume_outcome
    from supervisor.queue_timeouts import _task_drive_for_task
    from supervisor.queue import _queue_lock
    from supervisor.queue_transitions import resume_budget_paused_task

    task_id = str(evt.get("task_id") or "").strip()
    requester = str(evt.get("requested_by") or "").strip()
    request_id = str(evt.get("request_id") or "")
    phase = str(evt.get("requester_phase_generation") or "")
    with _queue_lock:
        target = next((row for row in ctx.PENDING if str(row.get("id") or "") == task_id), None)
        target = target or (getattr(ctx, "RUNNING", {}).get(task_id) or {}).get("task")
        parent = (getattr(ctx, "RUNNING", {}).get(requester) or {}).get("task") or {}
        root_id = str((target or {}).get("root_task_id") or "")
        lineage_ok = bool(
            target is not None and requester
            and requester in (str(target.get("parent_task_id") or ""), root_id)
        )
        retry = not lineage_ok and phase and parent.get("root_task_id") == root_id and app_stop_child_hold(
            target, root_id)
    root = pathlib.Path(parent.get("budget_drive_root") or ctx.DRIVE_ROOT)
    if retry:  # a retry acts for its root only as the verified current attempt, rechecked under Q
        from ouroboros.cancel_intents import _validated_single_cancel_target

        try:
            lineage_ok = requester == _validated_single_cancel_target(root, root_id)
        except Exception:
            log.debug("Child Resume requester %s has unreadable retry lineage", requester, exc_info=True)
    answer_offered = False

    def record_answer(outcome: dict) -> None:
        nonlocal answer_offered
        keep_child_resume_outcome(root, requester, task_id, request_id, outcome)
        answer_offered = True

    if not lineage_ok:
        outcome: Dict[str, Any] = {"ok": False, "error": "not_a_budget_paused_descendant"}
        record_answer(outcome)
    else:
        # Lineage alone grants no Resume; the selected child's door rechecks authority.
        from ouroboros.control_actor import accepting_unknown, mind_control
        reason = str(evt.get("reason") or "")
        named = evt.get("accept_unknown")
        try:
            with mind_control(requester, reason, child_request=(task_id, phase)), accepting_unknown(
                    named if isinstance(named, list) else (), reason):
                outcome = resume_budget_paused_task(task_id, selected_by=requester, request_id=request_id,
                                                    record_child_answer=record_answer)
        except Exception:
            if not answer_offered:
                record_answer({"error": "resume_outcome_unknown"})
            raise
    event = {
        "ts": evt.get("ts", utc_now_iso()),
        "type": "budget_resume_child_outcome",
        "task_id": task_id,
        "requested_by": requester,
        **({"request_id": request_id} if request_id else {}),
        "reason": str(evt.get("reason") or "")[:500],
        **{key: value for key, value in outcome.items() if key != "task_id"},
    }
    _address_ctx(ctx, event)
    append_jsonl(ctx.DRIVE_ROOT / "logs" / "events.jsonl", event)
    if outcome.get("acceptable_unknown"):
        drive = _task_drive_for_task(parent, requester, canonical=ctx.DRIVE_ROOT)
        if not write_task_message(drive, json.dumps(event, ensure_ascii=False), requester,
                                  source_task_id="", provenance="system"):
            log.warning("Could not deliver the Resume choice for %s to requester %s", task_id, requester)
    try:
        ctx.bridge.push_log(event)
    except Exception:
        log.debug("Failed to forward child resume outcome to Activity", exc_info=True)


def _handle_budget_root_fence(evt: Dict[str, Any], ctx: Any) -> None:
    """Latch one root after a refused dispatch; never reconcile its subtree."""
    task_id = str(evt.get("task_id") or "").strip()
    supplied = evt.get("resource_limit") if isinstance(evt.get("resource_limit"), dict) else {}
    root_task_id = str(supplied.get("root_task_id") or evt.get("root_task_id") or "").strip()
    if not task_id or not root_task_id or str(supplied.get("scope") or "") != "root":
        raise ValueError("root budget fence requires task_id, root_task_id, and root scope")

    with _parking_lock() as revoked:
        fence = _set_root_budget_pause_locked(root_task_id, supplied, revoked=revoked)
    ctx.persist_queue_snapshot(reason="budget_root_fenced")
    event = {
        "ts": evt.get("ts", utc_now_iso()),
        "type": "budget_scope_paused",
        "task_id": task_id,
        "task_type": evt.get("task_type"),
        **fence,
    }
    _address_ctx(ctx, event)
    append_jsonl(ctx.DRIVE_ROOT / "logs" / "events.jsonl", event)
    try:
        ctx.bridge.push_log(event)
    except Exception:
        log.warning("Failed to forward root budget pause to Activity", exc_info=True)


# Holds (#1196) use the same reasons in queue, result and log. Lifting the root fence
# still leaves each unstarted sibling held for selection (owner Q9). A failed restore
# or revocation also stays visible. A retained _budget_pause needs a revalidated exact
# grant. The writer wait below can clear itself.
HOLD_ROOT_FENCE_LIFTED = "root_fence_lifted_pending_selection"
# A selection names the fence it passes for this member, leaving the latch up for its siblings.
HOLD_ROOT_FENCE_MEMBER_SELECTION = "root_fence_member_pending_selection"
HOLD_RESTORE_REFUSED_PREFIX = "restore_refused:"
HOLD_ROOT_ACCEPTANCE_FENCED = "root_acceptance_fenced_at_restore"
HOLD_REVOCATION_UNWRITTEN = "resume_grant_revocation_unwritten"
HOLD_RECORD_UNREADABLE_AT_REVOKE = "pause_record_unreadable_at_revoke"
HOLD_STALE_GRANT_SUPERSEDED = "stale_resume_grant_superseded"
HOLD_MALFORMED_RESUME_IDENTITY = "malformed_resume_identity"
HOLD_RESTART_REVOCATION_UNWRITTEN = "restart_revocation_unwritten"
# A queue row still carrying a grant handoff whose grant the durable row says
# was CONSUMED: the task ran on. The row is stale, never re-armed as a pause
# and never dispatched; a restart fences it as the running work it names.
HOLD_GRANT_CONSUMED_STALE_ROW = "stale_queue_row_grant_consumed"
# Manual Restart keeps unstarted work under its id (Batch4 7A, restart_retention).
# As for a sibling above, release needs owner Resume or model selection under a live root grant.
HOLD_OWNER_RESTART = "owner_restart_hold"
# The owner's Continue admitted while the interrupted task's own writers were
# not proven settled (``supervisor/continuation_admission.py``).
HOLD_CONTINUATION_WRITER = "continuation_writer_unsettled"
# A model's cold sleep caught by a Panic: its readiness never wakes it; only an
# explicit Resume after the owner's next launch does (a Restart holds it the
# same way under ``owner_restart_hold``).
HOLD_PANIC = "panic_hold"
# Quit, crash, Panic or an unacknowledged restart: explicit same-ID Resume (restart_retention).
HOLD_SAVED_WORK = "saved_work_hold"
# An owner Pause seed whose attempt ended with no usable saved state (an inline actor that ended
# while pausing, or the retained timeout-retry consumer): pause intent, never an exact pause; the
# same id waits for explicit Resume (worker_health, #1729).
HOLD_UNSAVED_PAUSE = "unsaved_pause_intent"
# Malformed acceptance-fence evidence in the snapshot fails the restore closed
# for ordinary rows; a saved exact pause is retained under this hold instead.
HOLD_INVALID_ACCEPTANCE_FENCE_SNAPSHOT = HOLD_RESTORE_REFUSED_PREFIX + "invalid_acceptance_fence_snapshot"
HOLD_INVALID_BUDGET_FENCE_SNAPSHOT = HOLD_RESTORE_REFUSED_PREFIX + "invalid_budget_fence_snapshot"


def native_continuation_repair(task: Dict[str, Any]) -> bool:
    """Revalidate native wait custody by source kind, independent of its refusal text."""
    from supervisor.task_admission import governing_continuation

    return bool(continuation_refusal(task) and governing_continuation(task) == "owner_wait"
                and isinstance(task.get("_owner_wait_resume"), dict))


def budget_resume_dispatch_allowed(q: Any, task: Dict[str, Any], *, actor_id: Optional[str] = None) -> Optional[bool]:
    """A child selection belongs to the CURRENT root grant and fence only.

    Both carriers are revalidated at dispatch: an exact grant handoff and a
    zero-dispatch selection alike name the root grant they were selected
    under, so a root that is pausing or paused again (with or without a new
    fence) admits neither on its old selection (#1196, owner Q9).
    ``None`` holds this dispatch on unreadable retry/root-grant authority;
    ``False`` retains stale-selection handling. Resolve the physical root once (or pass the one read ahead).
    """
    if continuation_refusal(task):
        return False
    handoff = task.get("_budget_pause_resume")
    selection = task.get(SELECTION_KEY)
    exact = isinstance(handoff, dict)
    carrier = handoff if exact else (selection if isinstance(selection, dict) else None)
    if carrier is None:
        return True
    root_id = str(task.get("root_task_id") or task.get("id") or "")
    fence_id = str((q.BUDGET_ROOT_FENCES.get(root_id) or {}).get("fence_id") or "")
    if fence_id != str(carrier.get("root_fence_id" if exact else "fence_id") or ""):
        return False
    if carrier.get("authority") in {"sleep_readiness", "authority_readable"}:
        from ouroboros.budget_pause import budget_pause_row
        from supervisor.sleep_wake import _vetoed

        result_root = pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT)
        try:
            row = budget_pause_row(result_root, str(task.get("id") or ""))
            grant = row.get("grant") or {}
            ready = (row.get("reason") == "authority" and row.get("cause") if carrier["authority"] == "authority_readable"
                     else row.get("reason") == "sleep" and row.get("sleep_ready"))
            return bool(ready and row.get("state") == "resume_granted" and grant.get("authority") == carrier["authority"]
                        and grant.get("grant_id") == carrier.get("grant_id")
                        and grant.get("sleep_id") == carrier.get("sleep_id")
                        and not grant.get("revoked_at") and not grant.get("consumed_at")
                        and not _vetoed(q, task)
                        and not any(str(t.get("id") or "") == root_id and t.get("_budget_pause")  # a sleep: a wait
                                    and t["_budget_pause"].get("reason") != "sleep" for t in q.PENDING))
        except Exception:
            return False
    if carrier.get("selected_by") in {"sleep_wake", "authority_readable"}:
        return False
    if root_id == str(task.get("id") or ""):
        return True
    from ouroboros.cancel_intents import _validated_single_cancel_target

    result_root = pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT)
    try:
        actor_id = actor_id if actor_id is not None else _validated_single_cancel_target(result_root, root_id)
        owner_unbound = direct_selection(carrier) and not carrier.get('root_grant_id')
        if owner_unbound and actor_id == str(task.get('id') or ''):
            return True
        state = _root_resume_state(q, root_id, result_root, actor_id=actor_id)
        live, durable = _root_resume_grants(state)
    except Exception:
        log.debug('Resume dispatch authority unreadable for %s', root_id, exc_info=True)
        return None

    def matches(grant):
        return bool(grant and carrier.get('root_grant_id') == grant['grant_id']
                    and int(carrier.get('root_resume_generation') or 0) == int(grant['generation']))

    # A root's own sleep (its row's reason, in any state) is its wait: it pauses no member and
    # replaces no money authority or owner choice a member was selected under (``owner_unbound`` above).
    asleep = state["pause"].get("reason") == "sleep"
    if not owner_unbound and _root_control_holds(state, sleeping=asleep):
        return False

    if 'root_resume_basis' in carrier:
        basis = carrier['root_resume_basis']
        if (owner_unbound and fence_id or asleep) and isinstance(basis, dict):
            # This owner choice borrowed no root grant, or the root only sleeps. Its parking on
            # the same monetary latch or in a sleep does not supersede it; actor and owner
            # fence identities (and the latch check above) still bind it.
            basis = {**basis, 'budget': state['basis']['budget']}
        # A selection made under the SAME stop survives the root's own Resume
        # grant: the grant fields (and the actor) move when the root resumes,
        # but the pause identity -- its pause and owner-fence generations --
        # does not. A newer stop mints a new pause_id or fence generation and
        # still defeats the older choice here.
        if isinstance(basis, dict) and isinstance(state['basis'], dict) and 'budget' in basis and 'owner' in basis:
            def _pause_identity_of(b):
                return ((b.get('budget') or {}).get('pause_id'), (b.get('budget') or {}).get('pause_generation'),
                        (b.get('owner') or {}).get('fence_id'), (b.get('owner') or {}).get('generation'))
            if _pause_identity_of(basis) != _pause_identity_of(state['basis']):
                return False
        elif basis != state['basis']:
            return False
        # A current queue selection still supersedes an older choice, except an owner choice on the latch that still
        # stands: the root was chosen on it too, and its next park mints a new one. With no lender, unchanged durable
        # identities preserve the choice already made.
        return asleep or not live or matches(live) or bool(owner_unbound and fence_id)

    # Legacy rows: accept matching evidence and the no-history case. Conflicting
    # history takes the existing selectable-hold path, never a timestamp guess.
    if live and not asleep:
        return matches(live)
    if durable and not asleep:
        return matches(durable)
    if owner_unbound or asleep:
        return True
    return not state['pause'] and not state['owner_fence'] and budget_hold_fact(state['task']) is None


def hold_budget_row(task: Dict[str, Any], *, reason: str, detail: str = "",
                    extra: Optional[Dict[str, Any]] = None,
                    result_root: Optional[pathlib.Path] = None, existing_result_only: bool = False) -> Dict[str, Any]:
    """Keep the same PENDING row under a typed hold, removing stale resume grants.
    Project the reason to its result. Restore may require an existing card."""
    from ouroboros.control_actor import control_actor

    hold = stop_record(str(reason), held_at=utc_now_iso(), detail=detail, by=control_actor(), binding=extra)
    # declare_stop removes a grant handoff. Its removal cannot prove a first attempt.
    prepared = task if task.get("_continuation_prepared") and not task.get("_budget_pause_resume") else None
    if (declared := declare_stop(task, hold)) is hold and result_root is not None:
        project_hold_result(result_root, str(task.get("id") or ""), hold, existing_result_only=existing_result_only,
                            prepared=prepared)
    return declared


def hold_result_fields(record: dict, code: str) -> dict:
    """The card and a Continue receipt project the queue's decision. Only a writer wait can clear itself."""
    limit = {"status": "budget_hold", "auto_resume": False, "exact_continuation": False}
    if not writer_wait({BUDGET_HOLD_KEY: record}):
        limit["resume_policy"] = "explicit_selection_same_seam"
    return {"reason_code": code, "resource_limit": {**limit, **record}}


def project_hold_result(result_root: Any, task_id: str, record: Dict[str, Any], *, existing_result_only: bool = False,
                        prepared: Optional[dict] = None,
                        still: Optional[Callable[[Dict[str, Any]], bool]] = None,
                        publication: Optional[Callable[..., Any]] = None) -> Optional[BaseException]:
    """Write hold and proof together. Check still off Q. Only new cards take queue fields.
    existing_result_only skips absent cards. Stop and terminal results win. Return the failure for retry, else None."""
    def project(current: Dict[str, Any], incoming: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if (existing_result_only and not current) or (still is not None and not still(current)):
            return None
        # A saved wait can predate a Panic on the card, even after the receipt landed.
        if prepared and policy["cause"] == "app_stop" and record_policy(current.get("resource_limit"))["cause"] == "panic":
            return None
        if prepared and policy["cause"] in {"app_stop", "panic"} and "continuation_admission" not in current:
            from supervisor.continuation_admission import PREPARED_STOP_FIELDS, card_stop, stopped_seed

            if not prepared.get("_continuation_prepared"):
                return None
            metadata = current.get("metadata") or {}
            link = metadata.get("continuation") or {}
            if not current:
                incoming.update(stopped_seed(prepared, record))
            elif "prepared_stop" in link or "resource_limit" in current:
                card_stop(current, task_id, prepared=prepared)
                if "prepared_stop" in link:
                    proof = {**link["prepared_stop"], **{k: record[k] for k in PREPARED_STOP_FIELDS}}
                    incoming["metadata"] = {**metadata, "continuation": {**link, "prepared_stop": proof}}
        # A second boot can keep this hold without reopening the verified source that supplied the receipt.
        if (saved_work and isinstance(wait := current.get("owner_wait"), dict) and wait.get("resume_grant_id")
                and isinstance(quizzes := current.get("owner_quiz"), dict)):
            project_wait_end(quizzes, wait)
        return incoming

    try:
        policy = record_policy(record)
        saved_work = is_saved_work_hold(record)
        projector = project if existing_result_only or still is not None or prepared or saved_work else None
        write_task_result(result_root, task_id, STATUS_SCHEDULED, **hold_result_fields(record, policy["ui_code"]),
                          _field_projector=projector, strict_existing_dict=existing_result_only, _publication=publication)
    except Exception as exc:
        log.debug("Budget hold projection failed for %s", task_id, exc_info=True)
        return exc
    return None


def hold_continuation_writers(task: Dict[str, Any], predecessor: str, blockers: Any, *,
                              result_root: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    """Admission and explicit Resume (owner, 1 Nov) wait for running writers until
    release_settled_continuations sees them settle or a stop replaces the wait (door_can_replace)."""
    return hold_budget_row(task, reason=HOLD_CONTINUATION_WRITER,
                           detail="the interrupted task's own work is not proven settled; this Continue waits",
                           extra={"predecessor_task_id": predecessor, "blockers": list(blockers or ()),
                                  "root_task_id": str(task.get("id") or "")}, result_root=result_root)


def project_writer_wait(result_root: pathlib.Path, task_id: str, wait: Dict[str, Any]) -> None:
    """Resume has already published the wait. A missed card write cannot withdraw it."""
    project_hold_result(result_root, task_id, wait)


def resume_into_writer_wait(q: Any, task: Dict[str, Any], writers: Any, *, predecessor: str,
                            result_root: pathlib.Path, root_task_id: str) -> Dict[str, Any]:
    """Under Q, explicit Resume trades a stop for a wait on proven running writers. No child is selected.
    A moved Presence turn decides first (#2566), so a crash cannot restore a refused wait. Restore the row
    if publication fails. Once the writers settle, the ordinary checks still apply."""
    from ouroboros.presence_carrier import owner_resume_lift
    from supervisor.budget_resume import take_back_owner_resume_lift

    task_id, before = str(task.get("id") or ""), copy.deepcopy(task)
    if refusal := owner_resume_lift(task, result_root):
        return refusal
    task.pop("_budget_pause", None)
    task.pop(BUDGET_HOLD_KEY, None)
    clear_refusal(task)
    wait = hold_continuation_writers(task, predecessor, writers)
    if not q.publish_queue_snapshot(reason="continuation_resume_waits"):  # durable before the wait stands
        take_back_owner_resume_lift(task, before, result_root)
        task.clear()
        task.update(before)
        # A failed write can land part of its bundle: its stop goes back over it now, else with the tick's rewrite.
        q.publish_queue_snapshot(reason="continuation_resume_wait_withdrawn")
        return {"ok": False, "error": "snapshot_not_persisted"}
    project_writer_wait(result_root, task_id, wait)
    q.append_jsonl(q.DRIVE_ROOT / "logs" / "events.jsonl",
                   {"ts": utc_now_iso(), "type": "continuation_resume_waits", "task_id": task_id,
                    "root_task_id": root_task_id, "predecessor_task_id": predecessor, "blockers": wait["blockers"]})
    return {"ok": True, "task_id": task_id, "root_task_id": root_task_id, "same_generation": True, "held": True,
            "blockers": wait["blockers"]}


def hold_restored_budget_pause(task: Dict[str, Any], drive_root: Any, *, reason: str,
                               detail: str = "", wait_look=None) -> Dict[str, Any]:
    """Restore-time hold for a paused row the restart could not clear for dispatch.

    A corrupt, missing or refused checkpoint source, or an acceptance fence over
    the root, does not drop or cancel the task: the row stays PENDING and
    un-dispatchable with a typed reason, and it KEEPS its ``_budget_pause``
    marker — the marker is the locator the owner's Resume validates against the
    durable authority. A later Resume re-reads that authority: a source that is
    readable again is granted (releasing this hold), one that is not refuses
    typed and leaves the saved pause where it is.
    """
    from ouroboros.owner_wait_restart import retained_native_wait_choice

    prior = task.get("_budget_pause") if isinstance(task.get("_budget_pause"), dict) else {}
    choice = retained_native_wait_choice(task, wait_look)
    hold_budget_row(
        task, reason=reason,
        detail=detail or "the exact budget-pause continuation could not be cleared for dispatch after a restart",
        extra={"pause_id": str((prior.get("checkpoint") or {}).get("pause_id") or ""),
               "root_task_id": str(prior.get("root_task_id") or task.get("root_task_id") or ""),
               **({"restart_choice": choice} if choice else {})},
        result_root=pathlib.Path(task.get("budget_drive_root") or drive_root),
    )
    return task


def hold_root_resume_descendants(q: Any, root_id: str, fence: dict, grant: dict, *, actor_id: str = "") -> tuple:
    """Replace lifted-fence eligibility with per-child holds; retain exact pauses.

    A fence-derived marker is not a checkpoint: convert it to a selection hold
    before removing its fence, or it would be stranded. Older exact child grants
    are revoked and selected again under this root grant. A sibling still held
    from an EARLIER Resume of this root (pauseA -> Resume -> pauseB -> Resume) is
    re-bound to the live grant in the same pass, so it stays selectable instead
    of refused forever as stale. Return ``(held, markers, rebound)``: the hold and
    marker changes and the prior re-bound holds, for the Resume transaction's
    snapshot rollback; revocations stay safe. ``actor_id``: the retry attempt
    resuming as the root (``owner_pause.root_actor``) is that root, never a member.
    """
    from supervisor.budget_resume import revoke_exact_budget_resume

    held, markers, rebound = [], {}, {}
    for member in q.PENDING:
        member_id = str(member.get("id") or "")
        if (not member_id or member_id in {root_id, actor_id}
                or str(member.get("root_task_id") or "") != root_id):
            continue
        preserved = False
        if isinstance(member.get("_budget_pause_resume"), dict):
            handoff = member["_budget_pause_resume"]
            if str(fence.get("fence_id") or "") and str(handoff.get("root_fence_id") or "") == str(fence.get("fence_id")):
                # Granted under the very fence being lifted: this Resume was
                # accepted after the stop it answers for, so the root's Resume
                # does not cancel it. Rebind it to the new grant and drop the
                # lifted fence id (the latch is gone; dispatch compares it).
                handoff["root_fence_id"] = ""
                handoff["root_grant_id"] = grant["grant_id"]
                handoff["root_resume_generation"] = int(grant["generation"])
                if isinstance(grant.get("root_resume_basis"), dict):
                    handoff["root_resume_basis"] = grant["root_resume_basis"]
                preserved = True
            else:
                revoke_exact_budget_resume(member, "root_resume_generation_changed")
        if preserved:
            continue
        pause = member.get("_budget_pause")
        fence_derived = bool(isinstance(pause, dict) and not pause.get("exact_continuation")
                             and pause.get("scope") == "root" and pause.get("root_task_id") == root_id
                             and pause.get("fence_id") == fence.get("fence_id"))
        hold = member.get(BUDGET_HOLD_KEY) if isinstance(member.get(BUDGET_HOLD_KEY), dict) else None
        if (hold is not None and record_policy(hold)["cause"] == "awaiting_selection"
                and str(hold.get("root_grant_id") or "") != grant["grant_id"]):
            rebound[member_id] = dict(hold)
            member[BUDGET_HOLD_KEY] = {**hold, "root_grant_id": grant["grant_id"],
                                       "root_resume_generation": int(grant["generation"])}
            # The latch was lifted; carrying its old id would make the newly
            # selected child fail the dispatch fence comparison. Rollback above
            # retains the original hold, including that id.
            member[BUDGET_HOLD_KEY].pop("fence_id", None)
        # A selection borrowed from the fence being lifted keeps its place
        # under the new grant, exactly as a preserved handoff above.
        selection = member.get(SELECTION_KEY)
        if (isinstance(selection, dict) and selection.get("root_grant_id")
                and str(selection.get("fence_id") or "") == str(fence.get("fence_id") or "")
                and str(fence.get("fence_id") or "")):
            selection["root_grant_id"] = grant["grant_id"]
            selection["root_resume_generation"] = int(grant["generation"])
            if isinstance(grant.get("root_resume_basis"), dict):
                selection["root_resume_basis"] = grant["root_resume_basis"]
            selection.pop("fence_id", None)
        # Existing choices survive this transaction; dispatch revalidates their old fence.
        if ((pause is not None and not fence_derived) or hold is not None
                or isinstance(member.get(SELECTION_KEY), dict)):
            continue
        if fence_derived:
            markers[member_id] = member.pop("_budget_pause")
        hold_budget_row(
            member, reason=HOLD_ROOT_FENCE_LIFTED,
            detail="root resumed; this zero-dispatch sibling awaits explicit selection",
            extra={"root_task_id": root_id, "root_grant_id": grant["grant_id"],
                   "root_resume_generation": grant["generation"],
                   **({"replaced_fence_pause": markers[member_id]}
                      if fence_derived else {})},
            result_root=pathlib.Path(member.get("budget_drive_root") or q.DRIVE_ROOT))
        held.append(member_id)
    return held, markers, rebound


def _held_selection_authority(q: Any, task: Dict[str, Any]) -> Dict[str, Any]:
    """Local selection identity under the queue lock; no transport or ledger I/O."""
    from types import SimpleNamespace
    from ouroboros.cancel_intents import cancel_pending
    from ouroboros.control_actor import child_request_dispatch
    from ouroboros.owner_pause import consumed_member_resume, member_fence, root_actor
    from supervisor.queue_snapshot import without_app_stop_resume_notice
    from supervisor.queue_transitions import queued_admitted_dispatch
    from supervisor.worker_owner_wait import child_resume_dispatch_matches

    task_id = str(task.get("id") or "")
    root_id = str(task.get("root_task_id") or task_id)
    result_root = pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT)
    predecessor = str(((task.get("metadata") or {}).get("continuation") or {}).get("predecessor_task_id") or "")
    actor = root_actor(result_root, root_id, task_id, strict=True)
    root_state = _root_resume_state(q, root_id, result_root,
                                    actor_id=task_id if actor else None)
    requester, phase = child_request_dispatch(task_id)
    app_stop_child = bool(requester and app_stop_child_hold(task, root_id))
    stale = app_stop_child and bool(phase) and not child_resume_dispatch_matches(q.RUNNING.get(requester) or {}, phase)
    grant = _root_resume_grants(root_state)[0] if not actor else {}
    request_from_root = bool(app_stop_child and phase and not stale and not actor
                             and not (grant and requester in (root_id, task.get("parent_task_id")))
                             and _current_app_stop_requester(q, root_state, requester, root_id))
    retry = requester if request_from_root and requester != root_id else ""
    owner_fence = member_fence(SimpleNamespace(task_id=task_id, root_task_id=root_id, drive_root=result_root))
    own_tree = bool(actor and owner_fence.get("fence_id") and queued_admitted_dispatch(task))
    # Other works' rows count only where the Resume censuses their writers off Q; another member's stop is its own.
    censused = {predecessor, root_id if own_tree else ""} - {""}
    return copy.deepcopy({
        "task": without_app_stop_resume_notice(task), "root_actor": actor, "predecessor": predecessor,
        "fences": {root: q.BUDGET_ROOT_FENCES[root] for root in (root_id, predecessor) if root in q.BUDGET_ROOT_FENCES},
        "rows": [] if not censused else [[without_app_stop_resume_notice(row) for row in rows
                  if str(row.get("root_task_id") or row.get("id") or "") in censused]
                 for rows in (q.PENDING, [{"id": tid, **(meta.get("task") or {})} for tid, meta in q.RUNNING.items()])],
        'root_grant': grant,
        'root_resume_basis': root_state['basis'],
        'app_stop_root_request': request_from_root, 'app_stop_child': app_stop_child,
        'app_stop_request_stale': stale, "owner_fence": owner_fence, "own_tree_censused": own_tree,
        "consumed_resume": consumed_member_resume(result_root, root_id, task_id, attempt=int(
            task["_working_recovery"].get("from_attempt") or 0)) if task.get("_working_recovery") else {},
        "cancel_pending": (cancel_pending(result_root, task_id, strict=True, also_intent_for=retry)
                           or task_id != root_id and cancel_pending(result_root, root_id, strict=True)),
        "owner_restart": owner_restart_in_progress(q.DRIVE_ROOT),
    })


def observe_held_budget_selection(q: Any, task_id: str, picked: Optional[tuple] = None) -> Dict[str, Any]:
    """Read writer custody and money off Q; selection revalidates the exact row and control snapshot."""
    from contextlib import nullcontext
    from ouroboros.control_actor import accepting_unknown
    from supervisor.queue_transitions import pending_member_replay_safe, queued_admitted_dispatch
    from supervisor.continuation_admission import CONTINUE_PURPOSE, action_writers

    try:
        task, authority = picked or (None, None)  # a Resume's row and its reading, from the hold that picked it
        if task is None:
            with q._queue_lock:
                task = next((row for row in q.PENDING if str(row.get("id") or "") == task_id), None)
                if task is None:
                    return {"error": "task_not_pending"}
                authority = _held_selection_authority(q, task)
        candidate, predecessor = authority["task"], authority["predecessor"]
        # A saved row can lose its writer address even after Continue published the receipt.
        link = (candidate.get("metadata") or {}).get("continuation") or {}
        binding = (link.get("admission") or {}).get("binding") or {}
        if "predecessor_task_id" in binding and binding["predecessor_task_id"] != link.get("predecessor_task_id"):
            return {"error": "selection_authority_changed"}
        own_saved_pause = (authority["owner_fence"] and authority["root_actor"]
                           and queued_admitted_dispatch(candidate) and "_working_recovery" in candidate)
        # Only the earlier writer-held selection answers for the predecessor.
        # A paused, already-dispatched episode's choices belong to its own census.
        with accepting_unknown(()) if own_saved_pause else nullcontext():
            blockers = action_writers(q, predecessor, purpose=CONTINUE_PURPOSE) if predecessor else []
        native_choice = None
        if native_continuation_repair(candidate):
            from ouroboros.owner_wait import restore_owner_wait_allowed

            safe, error, basis = False, "dispatch_outcome_unknown", "saved_work_unverified"
            if candidate.get("_owner_hold"):
                error, basis = "owner_held", ""
            elif not candidate.get("_prior_terminal_unchecked"):  # else a start would replace what its last worker ended with
                root = pathlib.Path(candidate.get("budget_drive_root") or q.DRIVE_ROOT)
                safe = restore_owner_wait_allowed(root, candidate, strict=True)
                if not safe and (basis := continuation_refusal(candidate).get("restart_choice")):
                    safe = restore_owner_wait_allowed(root, candidate, strict=True, reselect=True)
                    native_choice = basis if safe else None
                error, basis = ("", "") if safe else ("dispatch_outcome_unknown", "saved_wait_unverified")
        else:
            safe, error, basis = pending_member_replay_safe(q, candidate)
        try:  # read here, off Q: the selection that records it holds the queue lock
            from supervisor.task_admission import prestart_returned_unsent

            prestart = {"prestart_proof": prestart_returned_unsent(candidate)}
        except Exception:
            prestart = {"prestart_proof_unreadable": True}  # the selection then keeps its hold's result as it is
        from supervisor.budget_resume_unstarted import observe_app_stop_resume, observe_predecessor_starts

        carried = observe_predecessor_starts(q, candidate, predecessor, blockers) if safe and blockers else {}
        if safe and authority["app_stop_child"]:
            carried["app_stop_refusal"] = observe_app_stop_resume(q, candidate, candidate["root_task_id"])
        return {"candidate": task, "authority": authority, "blockers": blockers, **carried,
                **({"native_choice": native_choice} if native_choice else {}),
                "safe": safe, "unsafe_error": error, **({"refusal_basis": basis} if basis else {}), **prestart}
    except Exception:
        log.warning("Held selection observation unavailable for %s", task_id, exc_info=True)
        return {"error": "selection_observation_unavailable"}


def select_held_budget_row(q: Any, task: Dict[str, Any], hold: Dict[str, Any], *, selected_by: str,
                           observation: Dict[str, Any], current: Optional[Dict[str, Any]] = None,
                           locked_tree: Optional[tuple[pathlib.Path, str]] = None, locks: Any = None) -> Dict[str, Any]:
    """Record an explicit selection on a held or globally paused row (queue lock held).

    Release requires current saved-continuation or never-dispatched evidence. A model-issued
    selection also needs its root's live owner Resume grant (fence lift grants eligibility only)
    or, for an app-stop hold, the request of the root's current dispatch (it lends no grant).
    ``locks``: the door's exit stack, which keeps what a release relies on locked until the door ends.
    """
    task_id = str(task.get("id") or "")
    result_root = pathlib.Path(task.get("budget_drive_root") or q.DRIVE_ROOT)
    root_task_id = str(hold.get("root_task_id") or task.get("root_task_id") or task_id)
    if observation.get("error"):
        return {"ok": False, "error": observation["error"]}
    try:
        current = _held_selection_authority(q, task) if current is None else current
    except Exception:
        return {"ok": False, "error": "selection_authority_unavailable"}
    if (task is not observation.get("candidate") or not any(row is task for row in q.PENDING)
            or not same_selection(observation.get("authority"), current, selected_by)
            or selection_record(task) != hold):
        return {"ok": False, "error": "selection_authority_changed"}
    from ouroboros.control_actor import observed_control_stop, resume_author
    from ouroboros.work_stop import unsafe_replay_response
    from supervisor.budget_resume_unstarted import confirm_app_stop_resume
    if refusal := release_refusal(observed_control_stop(
            result_root, task, budget=q.BUDGET_ROOT_FENCES, owner=current["owner_fence"]), resume_author()):
        return refusal
    native_read_gap = native_continuation_repair(task)
    if selected_by and observation.get("native_choice"):
        return unsafe_replay_response({"unsafe_error": "dispatch_outcome_unknown", "refusal_basis": "saved_wait_unverified"})
    # This native repair cannot complete a shadow working carrier's root Resume.
    completing = {} if selected_by or native_read_gap else current["consumed_resume"]
    if locked_tree is not None and completing:
        from ouroboros.work_stop import interrupted_owner_resume

        interrupted = interrupted_owner_resume(result_root, task, task_id)
        if interrupted is not True:
            return {"ok": False, "error": "selection_authority_unavailable" if interrupted is None
                    else "selection_owner_held"}
    if current["cancel_pending"] or current["owner_restart"]:
        return {"ok": False, "error": "selection_owner_held"}
    if current["owner_fence"] and not completing:
        # An answered root's own Pause holds this member: Resume the main
        # task first, never a generic "separate stop" refusal.
        from ouroboros.work_stop import root_is_terminal
        if root_is_terminal(result_root, root_task_id):
            return {"ok": False, "error": "root_still_paused", "root_task_id": root_task_id,
                    "action": "resume_root_first"}
        return {"ok": False, "error": "selection_owner_held"}
    # Even after Restart, only explicit Resume can return to a wait for proven running writers (owner, 1 Nov).
    # Unknown starts still need the work's named choice now or one already used.
    writers = list(observation["blockers"] or ()) if current["predecessor"] else []
    carried = writers and not selected_by and observation.get("predecessor_starts")
    chosen = writers and not selected_by and observation.get("chosen_starts")  # money is its grant's fresh check
    if carried or chosen:  # its choice, named now or kept, over proven read-only starts; no fence is closed here
        from supervisor.budget_resume_unstarted import accept_predecessor_starts

        if refusal := accept_predecessor_starts(task, observation, writers, result_root, fence_id="", locks=locks):
            return refusal
        writers = []
    elif writers:
        from supervisor.continuation_admission import only_running_writers, writers_unsettled_refusal

        if (not selected_by and hold.get("door") == "app_stop" and not observation["safe"]
                and observation.get("refusal_basis") in {"saved_work_unverified", "resume_evidence_unavailable"}):
            # The saved step itself did not verify. Report that before mentioning earlier work.
            return unsafe_replay_response(observation)
        if selected_by == "reconciliation" or writer_wait(task) or not only_running_writers(writers):
            return writers_unsettled_refusal(writers)
    from ouroboros.delegate_resume import names_start
    if names_start() and not carried:
        return {"ok": False, "error": "selection_authority_changed"}
    actor, root_grant = current["root_actor"], current["root_grant"]
    if selected_by and not actor:
        grant_allows = bool(root_grant) and selected_by in (task.get("root_task_id"), task.get("parent_task_id"))
        if current["app_stop_request_stale"] and not grant_allows:
            return {"ok": False, "error": "child_resume_request_stale"}
        if not (grant_allows or current["app_stop_root_request"]):
            return missing_root_resume_grant(q, task, root_task_id, current['root_resume_basis']['actor_id'])
        if (hold.get("root_grant_id") and str(hold["root_grant_id"]) != root_grant.get("grant_id")):
            return {"ok": False, "error": "root_resume_generation_stale",
                    "root_task_id": root_task_id, "action": "resume_root_first"}
    safe = observation["safe"]
    if not safe and record_policy(hold).get("needs_source") and "_working_recovery" not in task:
        # Its attempt saved nothing: the fact is a missing continuation, not an unknown dispatch (#1729).
        from ouroboros.budget_pause import RESTORE_REFUSAL_SOURCE_MISSING

        return {"ok": False, "error": RESTORE_REFUSAL_SOURCE_MISSING, "action": "cancel_or_new_run",
                "detail": "stopped while pausing, before anything was saved: there is nothing to continue"}
    if not safe:
        return unsafe_replay_response(observation)
    if current["app_stop_child"] and (refusal := confirm_app_stop_resume(task, observation)):
        return refusal
    if writers:
        return resume_into_writer_wait(q, task, writers, predecessor=current["predecessor"],
                                       result_root=result_root, root_task_id=root_task_id)
    selection = resume_selection(hold, by=resume_author(), selected_at=utc_now_iso(),
                                 selected_by=str(selected_by or "owner"))
    if not native_read_gap:
        selection['root_resume_basis'] = current['root_resume_basis']
        # A new owner choice does not inherit an obsolete upstream grant.
        selection.pop('root_grant_id', None)
        selection.pop('root_resume_generation', None)
        latch = q.BUDGET_ROOT_FENCES.get(root_task_id)
        selection["fence_id"] = str((latch or {}).get("fence_id") or "")
        if actor:
            selection.update(root_grant_id=uuid.uuid4().hex, root_resume_generation=1)
        elif root_grant:
            selection.update(root_grant_id=root_grant["grant_id"],
                             root_resume_generation=int(root_grant["generation"]))
    points = ("_budget_pause", "_owner_wait_resume", "_working_recovery", SELECTION_KEY, BUDGET_HOLD_KEY,
              "metadata", "root_cost_ceiling_usd")
    prior_points = {key: copy.deepcopy(task[key]) for key in points if key in task}
    from ouroboros.presence_carrier import owner_resume_lift
    from supervisor.budget_resume import take_back_owner_resume_lift
    from supervisor.budget_resume_unstarted import end_queue_pause
    # Every other refusal has passed and only the stop is on disk: the owner's own Resume of a moved Presence turn
    # (#2566) decides now, or there was no Resume, so a refusal has nothing to withdraw whatever a crash restores.
    if refusal := owner_resume_lift(task, result_root):
        return refusal
    end_queue_pause(task)
    rebound, invalidated = [], []
    if not native_read_gap and actor and not q.BUDGET_ROOT_FENCES.get(root_task_id):
        from supervisor.budget_resume import revoke_exact_budget_resume

        for member in q.PENDING:
            if (member is task or member.get('id') == root_task_id
                    or member.get('root_task_id') != root_task_id):
                continue
            handoff = member.get('_budget_pause_resume')
            if isinstance(handoff, dict):
                if (handoff.get('authority') == 'explicit_resume'
                        and direct_selection(handoff)
                        and not handoff.get('root_grant_id')
                        and not handoff.get('root_fence_id')
                        and not member.get('_budget_pause')
                        and budget_hold_fact(member) is None
                        and ('root_resume_basis' not in handoff
                             or handoff['root_resume_basis'] == current['root_resume_basis'])):
                    # Preserve the owner's existing choice, as for an unbound
                    # selection below. Only its queue dispatch binding
                    # changes; the exact single-use grant is not reissued.
                    rebound.append((member, '_budget_pause_resume', handoff))
                    continue
                # As at fenced root Resume, revocation remains safe even if
                # publication fails: an unused continuation is never replayed.
                revoke_exact_budget_resume(member, 'root_resume_generation_changed')
            if member.get('_budget_pause_resume'):
                continue
            held = budget_hold_fact(member)
            if held is not None:
                if record_policy(held)["cause"] == "awaiting_selection" and held.get('root_grant_id'):
                    rebound.append((member, BUDGET_HOLD_KEY, held))
                continue
            prior = member.get(SELECTION_KEY)
            if isinstance(prior, dict):
                if direct_selection(prior) and not prior.get('root_grant_id') and not prior.get('fence_id'):
                    rebound.append((member, SELECTION_KEY, prior))
                else:
                    invalidated.append((member, prior))

    def withdraw() -> None:
        take_back_owner_resume_lift(task, prior_points, result_root)
        for key in points:
            task.pop(key, None)
        task.update(copy.deepcopy(prior_points))
        for member, key, prior in rebound:
            member[key] = prior
        for member, prior in invalidated:
            member.pop(BUDGET_HOLD_KEY, None)
            member[SELECTION_KEY] = prior
        # A failed write can land part of its bundle: this goes back over it now, else with the tick's rewrite.
        q.publish_queue_snapshot(reason='budget_hold_selection_withdrawn')

    def publish() -> bool:
        clear_refusal(task)
        task.pop(BUDGET_HOLD_KEY, None)
        if native_read_gap and (choice := observation.get("native_choice")):
            from ouroboros.delegate_recovery import _receiver

            task["_owner_wait_resume"] = {**task["_owner_wait_resume"], "resume_only_from": choice,
                                          "resume_receiver": list(_receiver()), "without_delegates": True}
        elif not native_read_gap:  # A native repair rejoins its wait without creating a money or child grant.
            task[SELECTION_KEY] = selection if not current['app_stop_child'] else {
                **selection, 'prior_app_stop': hold}  # queue only: an unused selection can return to this exact hold
        for member, key, prior in rebound:
            member[key] = {**prior, 'root_grant_id': selection['root_grant_id'],
                           'root_resume_generation': selection['root_resume_generation'],
                           'root_resume_basis': current['root_resume_basis']}
            if key != '_budget_pause_resume':
                member[key].pop('fence_id', None)
        for member, _prior in invalidated:
            hold_budget_row(
                member, reason=HOLD_ROOT_FENCE_LIFTED,
                detail='root_resume_generation_changed',
                extra={'root_task_id': root_task_id, 'root_grant_id': selection['root_grant_id'],
                       'root_resume_generation': selection['root_resume_generation']})
        return bool(q.publish_queue_snapshot(reason='budget_hold_selected'))  # durable before the selection stands

    from ouroboros.owner_pause import complete_consumed_member_resume
    refused = (complete_consumed_member_resume(result_root, root_task_id, task_id, completing, publish, withdraw,
                                               fence=current["owner_fence"], locked_tree=locked_tree)
               if completing else "" if publish() else "snapshot_not_persisted")
    if refused:
        withdraw()
        return {"ok": False, "error": refused if refused in {"snapshot_not_persisted", "owner_pause_custody_unreadable"}
                else "selection_owner_held", **({"detail": refused} if completing else {})}
    try:
        from supervisor.task_admission import PRESTART_PROOF

        if observation.get("prestart_proof_unreadable"):
            raise RuntimeError("the pre-body proof was unreadable when this selection was observed")
        prior_pause = ({**prior, "resumed_at": selection["selected_at"]}  # keep dated global stop for post-cancel
                       if (prior := pause_marker(prior_points)).get("scope") == "global" else {})
        proof = observation.get("prestart_proof") or {}  # a read gap at restore left it in its original result
        write_task_result(result_root, task_id, STATUS_SCHEDULED, reason_code="",
                          resource_limit={**prior_pause, **selection, "status": "resumed", "auto_resume": False,
                                          "exact_continuation": False,
                                          # a held pre-body return keeps its proof for a later stop (#2555)
                                          **({PRESTART_PROOF: proof} if proof else {})})
    except Exception:
        log.debug("Failed to project held-row selection for %s", task_id, exc_info=True)
    q.append_jsonl(
        q.DRIVE_ROOT / "logs" / "events.jsonl",
        {"ts": utc_now_iso(), "type": "budget_hold_selected", "task_id": task_id,
         "root_task_id": root_task_id, "selected_by": selection["selected_by"],
         "hold_reason": str(hold.get("reason") or ""), **({"chosen_starts": sorted(chosen)} if chosen else {})},
    )
    return {"ok": True, "task_id": task_id, "root_task_id": root_task_id,
            "selection": "budget_hold_released", "same_generation": True}


def app_stop_sleep_selector(task: dict, handoff: dict) -> str:
    """An exact retained-sleep choice under the #4554 door, with or without a grant loan to a retry."""
    selector = handoff.get("selected_by")
    return selector if (isinstance(selector, str) and selector and handoff.get("authority") == "explicit_resume"
                        and (not handoff.get("root_grant_id") or selector not in (
                            task.get("root_task_id"), task.get("parent_task_id")))
                        and (handoff.get("by") or {}).get("task_id") == selector
                        and (handoff.get("root_resume_basis") or {}).get("actor_id") == selector
                        and saved_warm_sleep(handoff.get("pause") or {})) else ""


def _current_app_stop_requester(q, state, requester: str, root_id: str) -> bool:
    """The sender runs now as its root's physical actor (a verified retry included) and nothing stops that root.
    The proof is that known dispatch, whose generation the caller compares; never an absent record."""
    from ouroboros.budget_pause import STATE_RESUME_GRANTED
    from ouroboros.task_results import resolve_task_lineage

    meta = q.RUNNING.get(requester) or {}
    task, slot = meta.get("task") or {}, getattr(q, "WORKERS", {}).get(meta.get("worker_id"))
    if (not requester or requester != state['basis']['actor_id'] or task.get("id") != requester
            or state['latch'] or _root_control_holds(state) or state['pause'].get('state') == STATE_RESUME_GRANTED
            or continuation_refusal(task) or getattr(slot, "reaping", False)):
        return False
    lineage = resolve_task_lineage(requester, **{key: task.get(key) for key in (
        "metadata", "root_task_id", "parent_task_id", "delegation_role", "original_task_id", "timeout_retry_from")})
    return lineage["is_root_task"] and lineage["root_task_id"] == root_id


def _root_control_holds(state: dict, *, sleeping: bool = False) -> bool:
    from ouroboros.budget_pause import STATE_PAUSED, STATE_PAUSING
    from ouroboros.owner_pause import fence_closed

    task = state['task']
    return bool((isinstance(task.get('_budget_pause'), dict)
                 or state['pause'].get('state') in {STATE_PAUSED, STATE_PAUSING}) and not sleeping
                or budget_hold_fact(task) is not None or task.get('_owner_hold') or fence_closed(state['owner_fence']))


def missing_root_resume_grant(q, task: dict, root_id: str, actor_id: str) -> dict:
    from supervisor.workers import direct_chat_turn

    running = actor_id and (actor_id in q.RUNNING or direct_chat_turn(actor_id) is not None)
    return {"ok": False, "error": "root_resume_grant_missing", "root_task_id": root_id,
            "action": "resume_child_directly" if running and task.get("id") != actor_id else "resume_root_first"}


def _root_resume_state(q: Any, root_task_id: str, result_root: pathlib.Path, *,
                       actor_id: Optional[str] = None) -> Dict[str, Any]:
    """Read the current physical actor and the two existing durable authorities.

    The basis contains control identities, not lifecycle progress or clocks.
    Read failures propagate; callers must not turn unknown into absent authority.
    """
    from ouroboros.budget_pause import budget_pause_row
    from ouroboros.cancel_intents import _validated_single_cancel_target
    from ouroboros.owner_pause import read_fence

    actor = (actor_id if actor_id is not None else
             _validated_single_cancel_target(result_root, root_task_id))
    rows = [meta['task'] for meta in q.RUNNING.copy().values()
            if isinstance(meta, dict) and isinstance(meta.get('task'), dict)
            and str(meta['task'].get('id') or '') == actor]
    rows += [row for row in q.PENDING
             if isinstance(row, dict) and str(row.get('id') or '') == actor]
    from supervisor.workers import direct_chat_turn

    direct = direct_chat_turn(actor) if not rows else None
    current = next(iter(rows), direct or {})
    root_drive = next((row.get('budget_drive_root') for row in rows
                       if row.get('budget_drive_root')), result_root)
    pause = budget_pause_row(pathlib.Path(root_drive), actor)
    owner = read_fence(pathlib.Path(root_drive), root_task_id)
    return {'task': current, 'pause': pause, 'owner_fence': owner,
            'latch': q.BUDGET_ROOT_FENCES.get(root_task_id), 'basis': resume_basis(actor, pause, owner)}


def resume_basis(actor: str, pause: Dict[str, Any], owner: Dict[str, Any]) -> Dict[str, Any]:
    """The root's control identities a child selection binds to: its actor, money pause and owner fence
    generations and grants. ``work_stop`` reads the same basis into each held child's stop identity."""
    grant = pause.get('grant') or {}
    warm = owner.get('resume_grant') or {}
    return {
        'actor_id': actor,
        'budget': {
            'pause_id': str(pause.get('pause_id') or ''),
            'pause_generation': int(pause.get('pause_generation') or 0),
            'resume_generation': int(pause.get('resume_generation') or 0),
            'grant_id': str(grant.get('grant_id') or ''),
            'grant_generation': int(grant.get('generation') or 0),
            'revoked': bool(grant.get('revoked_at')),
        },
        'owner': {
            'fence_id': str(owner.get('fence_id') or ''),
            'generation': int(owner.get('generation') or 0),
            'grant_id': str(warm.get('grant_id') or ''),
            'grant_generation': int(warm.get('generation') or 0),
            'revoked': bool(warm.get('revoked_at')),
        },
    }


def _explicit_resume_grant(grant: Dict[str, Any]) -> bool:
    """Positive durable provenance for lending a new child selection."""
    return (grant.get('authority') == 'explicit_resume' if 'authority' in grant
            else direct_selection(grant))


def _root_resume_grants(state: Dict[str, Any]) -> tuple:
    """Return (lendable grant, comparable durable grant).

    Consumed history can validate a prior selection, not lend on its own.
    Current direct or pooled actors retain warm lending; unconsumed exact
    grants are durable issuance authority. Cross-authority observations
    resolve exact/warm order without wall clocks.
    """
    from ouroboros.budget_pause import (
        STATE_PAUSED, STATE_PAUSING, STATE_RESUME_GRANTED, STATE_RESUMED,
    )
    from ouroboros.owner_pause import fence_closed

    current, row = state['task'], state['pause']
    owner, basis = state['owner_fence'], state['basis']
    selection = current.get(SELECTION_KEY) or {}
    grant = row.get('grant') or {}
    warm = owner.get('resume_grant') or {}
    if (budget_hold_fact(current) is not None or continuation_refusal(current) or current.get('_owner_hold')
            or fence_closed(owner) or row.get('state') in {STATE_PAUSED, STATE_PAUSING}):
        return {}, {}
    latch = state['latch']
    if latch:
        if budget_fence_selected(current, latch) and selection.get('root_grant_id'):
            return {'grant_id': str(selection['root_grant_id']),
                    'generation': int(selection['root_resume_generation']), 'pause_id': ''}, {}
        return {}, {}
    if any(current.get(key) for key in (
            '_budget_pause', '_continuation_prepared')):
        return {}, {}

    exact_basis = grant.get('root_resume_basis') or {}
    warm_basis = warm.get('root_resume_basis') or {}
    exact_ordered = bool(
        not owner
        or exact_basis.get('actor_id') == basis['actor_id']
        and exact_basis.get('owner') == basis['owner']
        or grant.get('owner_pause_fence_id')
        and grant.get('owner_pause_fence_id') == owner.get('fence_id')
        and not warm)
    warm_ordered = bool(
        not row
        or warm_basis.get('actor_id') == basis['actor_id']
        and warm_basis.get('budget') == basis['budget'])
    exact = ({'grant_id': str(grant['grant_id']),
              'generation': int(row.get('resume_generation') or 0),
              'pause_id': str(row['pause_id'])}
             if row.get('state') in {STATE_RESUME_GRANTED, STATE_RESUMED}
             and row.get('pause_id') and grant.get('grant_id')
             and not grant.get('revoked_at') and exact_ordered else {})
    warmed = ({'grant_id': str(warm['grant_id']),
               'generation': int(warm.get('generation') or 0), 'pause_id': ''}
              if warm.get('grant_id') and not warm.get('revoked_at')
              and warm_ordered else {})
    durable = {} if exact and warmed else exact or warmed
    exact_lendable = exact if exact and _explicit_resume_grant(grant) else {}
    warm_lendable = warmed if warmed and _explicit_resume_grant(warm) else {}
    handoff = current.get('_budget_pause_resume') or {}
    if exact_lendable and handoff.get('grant_id') == exact_lendable['grant_id']:
        return exact_lendable, durable
    if (selection and direct_selection(selection) and not selection.get('fence_id')
            and not handoff):
        if selection.get('grant_id'):
            if (exact_lendable and row.get('state') == STATE_RESUMED and grant.get('consumed_at')
                    and selection['grant_id'] == exact_lendable['grant_id']
                    and selection.get('grant_generation') == grant.get('generation')):
                return exact_lendable, durable
        elif (selection.get('root_grant_id') and int(selection.get('root_resume_generation') or 0) > 0
              and (selection.get('root_resume_basis') == basis
                   or 'root_resume_basis' not in selection and not row and not owner)):
            return {'grant_id': str(selection['root_grant_id']),
                    'generation': int(selection['root_resume_generation']), 'pause_id': ''}, durable

    if warm_lendable and (current or warm.get('tree_only')):
        # A terminal tree's explicit Resume lends only to individually selected children.
        return warm_lendable, durable
    if exact_lendable and row.get('state') == STATE_RESUME_GRANTED and not grant.get('consumed_at'):
        return exact_lendable, durable
    return {}, durable


def live_root_resume_grant(q: Any, root_task_id: str, result_root: pathlib.Path, *,
                           actor_id: Optional[str] = None, strict: bool = False) -> Dict[str, Any]:
    """Current root authority for a NEW selection, not a carrier-survival test."""
    root_task_id = str(root_task_id or '').strip()
    if not root_task_id:
        return {}
    try:
        state = _root_resume_state(q, root_task_id, result_root, actor_id=actor_id)
        return _root_resume_grants(state)[0]
    except Exception:
        if strict:
            raise
        log.debug('Root resume grant unreadable for %s', root_task_id, exc_info=True)
        return {}
