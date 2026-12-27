"""Events that change the runtime's posture rather than a single task's state.

Stable-branch promotion, the evolution and consciousness toggles, the owner's
injected message, the deep self-review request, and task cancellation - each
one an instruction about the runtime, not a report from a worker.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict

from ouroboros.host_notice import PROMOTION_CLAIM_INVALID, PROMOTION_FAILED, PROMOTION_SUCCESS, fields, fixed_source, phrase
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)
_cancel_event_lock = threading.Lock()
_cancel_events_in_flight: set[tuple[str, str]] = set()


def _handle_deep_self_review_request(evt: Dict[str, Any], ctx: Any) -> None:
    from ouroboros.consciousness_authority import consciousness_origin_metadata

    ctx.queue_deep_self_review_task(
        reason=str(evt.get("reason") or "agent_self_review"),
        model=str(evt.get("model") or ""),
        origin=consciousness_origin_metadata(evt),
        reviewer=str(evt.get("reviewer") or ""),
    )


def _handle_promote_to_stable(evt: Dict[str, Any], ctx: Any) -> None:
    from ouroboros.deployment_policy import BODY_REFUSALS, body_replacement_refusal
    from supervisor.git_ops import promote_branch_exact

    if refusal := body_replacement_refusal():  # the recovery branch a failed restart serves is the body owner's
        st = ctx.load_state()
        if st.get("owner_chat_id"):
            text, said = phrase("promotion_policy_refused", "Promotion to stable refused: {reason}",
                                reason=refusal, terms={"reason": {"text": refusal}} if refusal in BODY_REFUSALS.values() else None)
            ctx.send_with_budget(int(st["owner_chat_id"]), f"❌ {text}", progress_meta=said,
                                 role="system", system_type="promotion_notice")
        return
    from supervisor.update_merge import (
        acquire_update_lock,
        active_update_tx,
        release_update_lock,
    )

    commit_sha = ""
    evolution_claim = evt.get("evolution_claim")
    if isinstance(evolution_claim, dict):
        commit_sha = str(evolution_claim.get("commit_sha") or "").strip()
        if not commit_sha:
            authority = {"ok": False, "reason": "commit_receipt_missing"}
        else:
            from supervisor.evolution_lifecycle import check_evolution_authority

            authority = check_evolution_authority(
                campaign_id=str(evolution_claim.get("campaign_id") or ""),
                transaction_id=str(evolution_claim.get("transaction_id") or ""),
                task_id=str(evolution_claim.get("task_id") or ""),
                commit_sha=commit_sha,
            )
        if not authority.get("ok"):
            st = ctx.load_state()
            if st.get("owner_chat_id"):
                ctx.send_with_budget(
                    int(st["owner_chat_id"]),
                    PROMOTION_CLAIM_INVALID,
                    progress_meta=fields("promotion_claim_invalid", details=authority.get("reason") or "unknown"),
                    role="system", system_type="promotion_notice")
            return
    lock_fh = None
    try:
        lock_fh = acquire_update_lock()
        if active_update_tx():
            ok, result = False, {"error": "a managed update transaction is still active"}
        else:
            ok, result = promote_branch_exact(
                ctx.BRANCH_DEV, ctx.BRANCH_STABLE, push_remote=True,
                repo_dir=str(ctx.REPO_DIR), expected_source_sha=commit_sha,
            )
    except RuntimeError as exc:
        ok, result = False, {"error": str(exc)}
    finally:
        if lock_fh is not None:
            release_update_lock(lock_fh)
    if not ok:
        st = ctx.load_state()
        if st.get("owner_chat_id"):
            ctx.send_with_budget(
                int(st["owner_chat_id"]), PROMOTION_FAILED,
                progress_meta=fields("promotion_failed", details=result.get("error") or "unknown error"),
                role="system", system_type="promotion_notice")
        return

    st = ctx.load_state()
    if st.get("owner_chat_id"):
        new_sha = str(result["sha"])
        outcome = "pushed" if result.get("remote_pushed") else "push_failed" if result.get("remote_error") else "local"
        push_error = "".join(f"; push: {result[key]}" for key in ("remote_error", "remote_skipped") if result.get(key))
        ctx.send_with_budget(  # the branches and the commit are its details (DESIGN principle 7)
            int(st["owner_chat_id"]), PROMOTION_SUCCESS[outcome],
            progress_meta=fields("promoted", details=f"{ctx.BRANCH_DEV} → {ctx.BRANCH_STABLE} at {new_sha[:12]}{push_error}"),
            role="system", system_type="promotion_notice")


def _handle_free_storage(evt: Dict[str, Any], ctx: Any) -> None:
    """Two disjoint wire forms. An older supervisor drops the plan event instead of running the whole pool."""
    from ouroboros import storage_free
    from ouroboros.config import REPO_DIR
    from ouroboros.storage_free_receipts import INVALID_REQUEST, queue_receipt, valid_request_id
    from ouroboros.storage_free_view import REQUEST_PAGE_SIZE, plan_request_refusal
    from supervisor.log_addressing import TASK_LINEAGE_FIELDS

    task_id = str(evt.get("task_id") or "").strip()
    request_id = evt.get("request_id")
    if not valid_request_id(request_id):
        return
    actor = f"mind:{task_id}" if task_id else "mind"
    # dispatch_event strips whitespace for routing only. An ambiguous type cannot select the whole pool.
    raw_type = evt.get("type")
    addressed = raw_type == "free_storage_plan"
    plan = evt.get("request") if addressed else None
    paging = isinstance(plan, dict) and plan.get("action") == "page"
    allowed = {"type", "task_id", "request_id", "ts", "chat_id", "_is_direct_chat", "initiator", "worker_id",
               "request" if addressed else "dry_run",
               *TASK_LINEAGE_FIELDS}
    valid = type(raw_type) is str and not evt.keys() - allowed and (
        not plan_request_refusal(plan) if addressed else raw_type == "free_storage" and type(evt.get("dry_run")) is bool
    )
    invalid = "" if valid else INVALID_REQUEST
    if invalid or paging:
        # Only the immutable pool slice is read here; receipt writes stay off the supervisor tick.
        page = {} if invalid else storage_free.free.items(ctx.DRIVE_ROOT, plan["plan_id"], "pool", plan.get("cursor", 0),
                                                          plan.get("limit", REQUEST_PAGE_SIZE), plan.get("version"))
        refusal = invalid or page.get("error")
        facts = {"state": "failed", "refusal": refusal} if refusal else {"state": "done", "page": page}
        queue_receipt(ctx.DRIVE_ROOT, {"request_id": request_id, "actor": actor, **facts}, page_only=paging)
        return

    def notify(text: str) -> None:
        st = ctx.load_state()
        if st.get("owner_chat_id"):
            ctx.send_with_budget(int(st["owner_chat_id"]), text, role="system", system_type="storage_free_notice")

    selection = {"exact": plan} if addressed else {"dry_run": evt["dry_run"]}
    storage_free.free.request(ctx.DRIVE_ROOT, REPO_DIR, actor=actor, request_id=request_id,
                              notify=notify, refusal_writer=queue_receipt, **selection)


def _handle_cancel_task(evt: Dict[str, Any], ctx: Any) -> None:
    """Dispatch the existing custody driver without holding supervisor intake."""
    task_id = str(evt.get("task_id") or "").strip()
    if not task_id:
        return
    key = (str(ctx.DRIVE_ROOT), task_id)
    with _cancel_event_lock:
        if key in _cancel_events_in_flight:
            return  # The durable intent also carries any stronger repeat request.
        _cancel_events_in_flight.add(key)

    def drive() -> None:
        try:
            _drive_cancel_task_event(evt, ctx)
        except Exception:
            log.warning("Cancel event remains with the durable watchdog for %s", task_id, exc_info=True)
        finally:
            with _cancel_event_lock:
                _cancel_events_in_flight.discard(key)

    try:
        threading.Thread(target=drive, name=f"cancel-task-{task_id}", daemon=True).start()
    except Exception:
        with _cancel_event_lock:
            _cancel_events_in_flight.discard(key)
        log.warning("Could not dispatch cancel event for %s; durable watchdog retains it", task_id, exc_info=True)


def _drive_cancel_task_event(evt: Dict[str, Any], ctx: Any) -> None:
    """Wake the durable intent's own driver; the event itself says nothing.

    A ``cancel_task`` event is only the fast trigger for an intent the tool
    already minted. Every outcome is published where it belongs: a cancelled
    child's ``task_summary``/salvage row lands in the task's own thread through
    the terminal-delivery seam, an already-settled child keeps the result it
    published, a closed or claimed intent is a silent no-op, and a FAILED
    attempt leaves the intent open for ``sweep_cancel_intents`` with its typed
    trail in logs/supervisor.jsonl. The host sentence this used to send on
    FAILED (#624) named a child with no lineage in the owner's chat and, for an
    event drained long after the watchdog had settled the intent, stated a
    failure that never happened: the card and the journal are the record."""
    task_id = str(evt.get("task_id") or "").strip()
    if not task_id:
        return
    from supervisor.queue import drive_cancel_intent_scope

    drive_cancel_intent_scope(task_id)


EVOLUTION_CONTROL_KEYS = ("evolution_mode_enabled", "evolution_owner_stopped",
                          "evolution_stop_source", "post_task_autostop")


def owner_evolution_stop_controls(reason: str) -> str:
    """The Stop's persistence disclosure for callers that still consume English words."""
    template, values = _owner_evolution_stop_controls(reason)
    return template.format(**values)


def _owner_evolution_stop_controls(reason: str) -> tuple[str, dict]:
    """The owner Stop's control half (#1307): the live latch and the durable campaign
    ``stop_intent`` first, then the state flags — each attempted whatever the other
    did, none waiting on cancellation. The disclosure names what could not be saved."""
    from supervisor.evolution_lifecycle import record_evolution_stop_intent
    from supervisor.state import StateUnavailable, update_state

    # A failed campaign filesystem/lock operation cannot skip the independent state
    # decision or the caller's cancellation. The latch is set before either write.
    from supervisor.evolution_lifecycle import _STOP_LATCH

    _STOP_LATCH["stopped"] = True
    missing = []
    values = {}
    try:
        if not record_evolution_stop_intent("owner", reason):
            missing.append("campaign stop intent")
    except Exception as exc:
        missing.append("campaign stop intent ({campaign_error})")
        values["campaign_error"] = type(exc).__name__

    def _owner_stop(live: Dict[str, Any]) -> None:
        live["evolution_mode_enabled"] = False
        live["evolution_owner_stopped"] = True
        live.pop("evolution_stop_source", None)  # an owner stop: no agent source may un-stick it
        live["post_task_autostop"] = False

    try:
        update_state(_owner_stop, confirm=EVOLUTION_CONTROL_KEYS)
    except (StateUnavailable, OSError) as exc:
        missing.append("runtime state ({reason})")
        values["reason"] = getattr(exc, "reason", type(exc).__name__)
    return (f" The Stop holds in this process, but {' and '.join(missing)} did not persist." if missing else ""), values


def _enable_evolution_controls(live: Dict[str, Any]) -> None:
    """The common state projection after either authorized campaign start."""
    live.update(evolution_mode_enabled=True, evolution_consecutive_failures=0,
                evolution_owner_stopped=False, post_task_autostop=False)
    live.pop("evolution_stop_source", None)


def _start_unsaved(exc: Any) -> Dict[str, Any]:
    """Either authorized start whose activation the runtime state could not save: its phrase, with the state lock's
    reason as the notice's detail (DESIGN principle 7), never "ON" and the raw reason."""
    return {"text": fixed_source("evolution_start_unsaved"),
            **fields("evolution_start_unsaved", details=exc.reason)}


def owner_evolution_start(objective: str, *, source: str = "owner_chat", origin: Any = None) -> Dict[str, Any]:
    """The owner's authorized start: clears the owner stop (GR4-6: BEFORE the campaign
    is minted), starts the campaign (which alone clears a recorded stop intent), then
    enables the projection. Returns ``{}`` on success, else the refusal: its ``text`` and, when it has raw facts
    (a state lock's reason), its host ``notice`` (DESIGN principle 7), which the command and the switch both send."""
    from supervisor.evolution_lifecycle import evolution_block_reason, evolution_block_notice, start_evolution_campaign
    from supervisor.state import StateUnavailable, control_value, mark_unconfirmed, update_state

    block = evolution_block_reason()
    if block:
        return {"text": block, **evolution_block_notice()}
    prior: Dict[str, Any] = {}

    def _clear_owner_stop(live: Dict[str, Any]) -> None:
        prior["known"], prior["value"] = control_value(live, "evolution_owner_stopped")
        live["evolution_owner_stopped"] = False
        live.pop("evolution_stop_source", None)

    def _restore(live: Dict[str, Any]) -> None:
        # GR5-1: a failed start restores exactly what it cleared — an unknown stays unknown.
        live["evolution_owner_stopped"] = prior.get("value")
        if not prior.get("known"):
            mark_unconfirmed(live, "evolution_owner_stopped")

    try:
        update_state(_clear_owner_stop, confirm=("evolution_owner_stopped", "evolution_stop_source"))
    except StateUnavailable as exc:
        return {"text": fixed_source("evolution_start_refused"),
                **fields("evolution_start_refused", details=exc.reason)}
    try:
        started = start_evolution_campaign(objective, source=source, **({"origin": origin} if origin else {}))
    except Exception:
        log.warning("Failed to start evolution campaign", exc_info=True)
        started = {}
    try:
        if not started:
            update_state(_restore)
            text, said = phrase("evolution_campaign_not_created", "Evolution stayed OFF: campaign state could not be created.")
            return {"text": f"🧬 {text}", **said}
        update_state(_enable_evolution_controls, confirm=EVOLUTION_CONTROL_KEYS)
    except StateUnavailable as exc:
        owner_evolution_stop_controls("owner Start could not persist activation")
        return _start_unsaved(exc)
    return {}


def _handle_toggle_evolution(evt: Dict[str, Any], ctx: Any) -> None:
    """Toggle evolution mode from an LLM tool call (or an owner-sourced event).

    Owner decision В12: ``/evolve off`` is STICKY against the agent tool. Only an
    event with owner provenance (``source == "owner_chat"``) may clear a stop the
    OWNER placed (``/evolve off``, panic, an owner-sourced toggle — every stop without
    an ``evolution_stop_source`` of ``agent_tool``); an ``agent_tool`` enable against
    such a stop is refused with the same typed shape as the light-mode block. A stop
    the agent placed itself stays undoable by the agent, as it always was. An UNKNOWN
    stop (state unavailable or recovered) is never read as the agent's own (#1307).
    """
    from supervisor.state import StateUnavailable, control_value, update_state

    enabled = bool(evt.get("enabled"))
    owner_sourced = str(evt.get("source") or "") == "owner_chat"
    st = ctx.load_state()
    owner_chat = int(st.get("owner_chat_id") or 0)  # a notice route (display), not an authority

    def _notify(text: str, said: Dict[str, Any]) -> None:
        if owner_chat:
            ctx.send_with_budget(owner_chat, text, progress_meta=said, role="system",
                                 system_type="evolution_notice")

    if enabled:
        from supervisor.evolution_lifecycle import (
            evolution_block_reason, evolution_block_notice, evolution_stop_reason, start_evolution_campaign,
        )
        from ouroboros.consciousness_authority import consciousness_origin_metadata

        origin = consciousness_origin_metadata(evt)
        if owner_sourced:
            refusal = owner_evolution_start(str(evt.get("objective") or ""), origin=origin)
            if refusal:
                _notify(refusal["text"], {"notice": refusal["notice"]})
                return
        else:
            stopped_known, stopped = control_value(st, "evolution_owner_stopped")
            source_known, stop_source = control_value(st, "evolution_stop_source")
            agent_may_clear = stopped_known and source_known and stop_source == "agent_tool"
            block = evolution_block_reason()
            if block:
                _notify(block, evolution_block_notice())
                return
            if not stopped_known or (stopped and not agent_may_clear) or evolution_stop_reason():
                text, said = phrase(
                    "evolution_start_blocked", "Evolution stayed OFF: the owner stopped evolution (/evolve off), and that stop "
                    "is sticky against toggle_evolution. Only the owner's /evolve start re-arms it; "
                    "no campaign was started." if stopped_known else
                    "Evolution stayed OFF: whether the owner stopped evolution is unknown right now "
                    "(runtime state unavailable); only the owner's /evolve start re-arms it."
                )
                _notify(f"🧬 {text}", said)
                return
            try:
                if not start_evolution_campaign(str(evt.get("objective") or ""), source="agent_tool",
                                                **({"origin": origin} if origin else {})):
                    raise RuntimeError("campaign write was refused")
            except Exception:
                log.warning("Failed to start evolution campaign from agent tool", exc_info=True)
                text, said = phrase("evolution_campaign_not_created", "Evolution stayed OFF: campaign state could not be created.")
                _notify(f"🧬 {text}", said)
                return
    persisted = ""
    persistence_values = {}
    if enabled and not owner_sourced:
        try:
            update_state(_enable_evolution_controls, confirm=EVOLUTION_CONTROL_KEYS)
        except StateUnavailable as exc:
            refusal = _start_unsaved(exc)
            _notify(refusal["text"], {"notice": refusal["notice"]})
            return
    elif not enabled and owner_sourced:
        persisted, persistence_values = _owner_evolution_stop_controls("disabled via owner toggle")
    elif not enabled:
        def _agent_stop(live: Dict[str, Any]) -> None:
            # The stop remembers who placed it, and the key never outlives the stop it
            # describes: an owner stop already standing keeps the owner's (absent) source.
            owner_stop_stands = bool(live.get("evolution_owner_stopped")) and live.get("evolution_stop_source") != "agent_tool"
            live.update(evolution_mode_enabled=False, evolution_owner_stopped=True, post_task_autostop=False)
            if owner_stop_stands:
                live.pop("evolution_stop_source", None)
            else:
                live["evolution_stop_source"] = "agent_tool"

        try:
            update_state(_agent_stop, confirm=("evolution_mode_enabled", "post_task_autostop"))
        except StateUnavailable as exc:
            persisted, persistence_values = " — not persisted: runtime state unavailable ({reason})", {"reason": exc.reason}
    stop_lines: list = []
    stop_incomplete = False
    if not enabled:
        # Cancel live evolution work BEFORE the terminal campaign close below:
        # complete_evolution_campaign runs the per-cycle worktree cleanup, which skips
        # while a task still holds the shared worktree — so the running cycle must be gone
        # first. PENDING evolution tasks go through the SAME durable intent + typed
        # custody (GR2-13) — the old in-place prune left them with no intent, no
        # terminal result and no task_done, and intent-write failures vanished from
        # the caller's view while Evolution was still declared stopped.
        from ouroboros.post_task_evolution import drop_pending_request
        from supervisor import state as _evo_state
        from supervisor.evolution_lifecycle import evolution_stop_notices
        from supervisor.queue import stop_evolution_tasks

        drop_pending_request(_evo_state.DRIVE_ROOT)
        stopped = stop_evolution_tasks("disabled via agent tool")
        ctx.sort_pending()
        ctx.persist_queue_snapshot(reason="evolve_off_via_tool")
        stop_lines, stop_incomplete = evolution_stop_notices(stopped)
    try:
        from supervisor.evolution_lifecycle import complete_evolution_campaign

        if not enabled:
            if stop_incomplete:
                # GR3-3: an INCOMPLETE stop leaves the campaign OPEN — the durable
                # stop (state flag and/or campaign stop_intent) already blocks new
                # cycles, and the settle-time owner-stop backstop
                # (_close_campaign_after_owner_stop) closes the campaign once
                # the live task settles. Closing it now would declare a clean
                # terminal over still-live evolution work.
                log.warning(
                    "Evolution stop is incomplete; campaign left open for the "
                    "settle-time owner-stop backstop",
                )
            else:
                # Terminal close (not a resumable pause), so a later /evolve start mints fresh.
                complete_evolution_campaign("disabled via agent tool", status="stopped")
    except Exception:
        log.debug("Failed to update evolution campaign toggle state", exc_info=True)
    for line, said in stop_lines:
        _notify(line, said)
    if enabled:
        state_str = "ON (via agent tool)"
    elif stop_incomplete:
        state_str = ("OFF (via agent tool), but the stop is INCOMPLETE. The tasks named above were not stopped, and the "
                     "campaign closes when they end. None starts after a task until one is started again")
    else:
        state_str = ("OFF (via agent tool). The campaign is stopped, and none starts after a task until one is "
                     "started again")
    text, said = phrase("evolution_toggled", f"Evolution: {state_str}{persisted}", **persistence_values)
    _notify(f"🧬 {text}", said)


def _handle_toggle_consciousness(evt: Dict[str, Any], ctx: Any) -> None:
    """Toggle background consciousness from the mind's tool: an agent-provenance switch, so a start never lifts
    the owner's, Panic's or an unknown stop (the clock decides; owner 11.11, 5A), queued or not."""
    from ouroboros.consciousness import AGENT_STOP

    action = str(evt.get("action") or "status")
    if action in ("start", "on", "stop", "off"):
        on = action in ("start", "on")
        result = ctx.consciousness.start(source=AGENT_STOP) if on else ctx.consciousness.stop(source=AGENT_STOP)
    else:
        # Status is answered to its caller by the tool itself; reading it is not
        # an event the owner is told about (#1324). Only start/stop publish.
        return
    st = ctx.load_state()
    if st.get("owner_chat_id"):
        ctx.send_with_budget(int(st["owner_chat_id"]), f"🧠 {result}", role="system", system_type="consciousness_notice")


def _handle_consciousness_wake_sooner(evt: Dict[str, Any], ctx: Any) -> None:
    """The mind chose a next wake sooner than its sleep under way: the clock brings that one nearer, or keeps it."""
    ctx.consciousness.bring_nearer(evt["at"], evt["after"])


def _handle_owner_message_injected(evt: Dict[str, Any], ctx: Any) -> None:
    """The quiz, relay and card acknowledgements publish their live state; any other row is a record of owner
    text reaching a task, appended to ``logs/events.jsonl``. One owner message may lawfully reach several tasks,
    and no health check reads this record."""
    if evt.get("quiz_ack"):
        from ouroboros.owner_quiz import quiz_states, question_delivery_projection
        from ouroboros.gateway.task_decision import _answer_fields, _send_quiz_state
        ack = evt["quiz_ack"]
        block = quiz_states(ctx.DRIVE_ROOT, ack["task_id"]).get(ack["quiz_id"]) or {}
        # The whole recorded winner (option, words, a Reply's files) rides with the delivery: a card rebuilt from
        # this fact keeps its answer.
        _send_quiz_state(ack["quiz_id"], ack["task_id"], str(block.get("state") or "answered"), **_answer_fields(block),
                         question_delivery=question_delivery_projection(block))
        return
    if evt.get("relay_ack"):
        from ouroboros.owner_relay import publish_relay_ack
        publish_relay_ack(ctx.DRIVE_ROOT, str(evt["task_id"]), evt["relay_ack"], getattr(ctx, "bridge", None))
        return
    if isinstance(evt.get("card_ack"), dict):
        # The author read a press that waited for it: the card stops saying so, live.
        from ouroboros.card_store import load_card
        from supervisor.card_delivery import send_card_state
        try:
            if record := load_card(ctx.DRIVE_ROOT, evt["card_ack"].get("card_id")):
                send_card_state(ctx.bridge, record)
        except Exception:
            log.debug("card_state after a press read failed", exc_info=True)
        return
    try:
        ctx.append_jsonl(ctx.DRIVE_ROOT / "logs" / "events.jsonl", {
            "ts": evt.get("ts", utc_now_iso()),
            "type": "owner_message_injected",
            "task_id": evt.get("task_id", ""),
            "text": evt.get("text", ""),
        })
    except Exception:
        log.warning("Failed to log owner_message_injected event", exc_info=True)


def _handle_rollback_request(evt: Dict[str, Any], ctx: Any) -> None:
    """The agent's ``vcs_rollback`` (P4-S): the UI Rollback button's own procedure, off the event
    loop, on the commit the tool resolved (``target_sha``; a request without one names its ref), named
    by the ref the mind asked for. Every writer is stopped first (the requesting task included), so the
    outcome reaches the owner's chat, not the tool's answer; a fence refusal names its blockers there."""
    target = str(evt.get("target_sha") or evt.get("target") or "").strip()
    label = str(evt.get("target") or "").strip() or target
    if not target:
        return

    def _restart() -> bool:
        ctx.request_restart()
        return True

    def _run() -> None:
        from ouroboros.gateway.control import rollback_through_door

        try:
            status, payload = rollback_through_door(target, door="vcs_rollback", request_restart=_restart,
                                                    label=label)
        except Exception as exc:  # the door raised past its own typed answers
            status, payload = 500, {"error": str(exc)}
        if status == 200:  # the target commit and the door's own message are the notice's details
            # The door's facts say what happened: a deferred switch only recorded the intent, and a restart that could
            # not be requested leaves the rollback (or its switch) waiting for the owner's Restart.
            deferred, restarting = bool(payload.get("switch_deferred")), payload.get("restarting") is True
            code = "rollback_recorded" if deferred else "rollback_done"
            text = fixed_source(code, restarting)
            notice = fields(code, step="" if restarting else "restart",
                            details=f"to {label}: {payload.get('message') or 'done'}")
        else:
            blockers = payload.get("blockers")
            text = fixed_source("rollback_refused")
            notice = fields("rollback_refused", details=f"to {label}: {payload.get('error') or payload.get('message') or status}"
                            + (f"; blockers: {blockers}" if blockers else ""))
        try:
            st = ctx.load_state()
            if st.get("owner_chat_id"):
                ctx.send_with_budget(int(st["owner_chat_id"]), text, progress_meta=notice, role="system",
                                     system_type="rollback_notice")
        except Exception:
            log.warning("rollback_request outcome not delivered: %s", text, exc_info=True)

    threading.Thread(target=_run, name="agent-rollback-door", daemon=True).start()
