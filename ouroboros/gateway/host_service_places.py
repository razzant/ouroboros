"""Connector-facing place intake, receipts and correlated work reads.

``presence_intake`` is the one intake after capture for every ingress of a place event: a connector's
``/presence/turn`` and a linked Ouroboros's message (``gateway/peer_letters_api.py``), on the Host context of the
data root (``host_context``): one turn registry and one reservation for both.
"""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import pathlib
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any, Callable, Dict, TYPE_CHECKING

from starlette.requests import Request
from starlette.responses import JSONResponse
from ouroboros import store
from ouroboros.gateway._helpers import run_sync_to_completion, settle_to_completion
from ouroboros.presence_delivery import PresenceDeliveryConflict, delivery_reporting_version

if TYPE_CHECKING:
    from ouroboros.gateway import host_service as host

log = logging.getLogger(__name__)
_CONTEXTS: dict[str, Any] = {}  # data root -> its Host context, one per root of this process
_EARLY: set[str] = set()  # roots whose context a message made before their Host Service started
_CONTEXTS_LOCK = threading.Lock()


def host_service_context(data_dir: Any, **dependencies: Any) -> Any:
    """The context a starting Host Service serves ``data_dir`` with (``create_host_service_app``): the one a linked
    Ouroboros's message already made while the boot still ran (``host_context``), now with this service's
    ``dependencies``, else a new one. The root never holds two turn registries or two reservations at once."""
    from ouroboros.gateway.host_service import HostServiceContext

    key = str(pathlib.Path(data_dir).resolve())
    with _CONTEXTS_LOCK:
        if key not in _EARLY:
            ctx = _CONTEXTS[key] = HostServiceContext(pathlib.Path(data_dir), **dependencies)
            return ctx
        _EARLY.discard(key)
        ctx = _CONTEXTS[key]
        for name, value in dependencies.items():
            if value is not None:
                setattr(ctx, name, value)
        return ctx


def host_context(data_dir: Any) -> Any:
    """The Host context of ``data_dir``: its Host Service's, else one made now and kept for that root until that
    service starts and takes it over (``host_service_context``): a boot still running, or a process that starts
    none, as in a test. Never a second one beside it."""
    from ouroboros.gateway.host_service import HostServiceContext

    key = str(pathlib.Path(data_dir).resolve())
    with _CONTEXTS_LOCK:
        if key not in _CONTEXTS:
            # The peer door shares the embedded service even before its HTTP routes mount.
            _CONTEXTS[key] = HostServiceContext(pathlib.Path(data_dir), managed_queue=True)
            _EARLY.add(key)
        return _CONTEXTS[key]


async def on_own_thread(operation: Callable[[], Any]) -> Any:
    """Run one admitted wake on a thread that starts and ends with it: the loop's shared executor keeps its workers
    for short work, and no idle thread outlives the wake. ``host_service._bounded`` bounds these threads by its
    permits and shields this task from a leaving caller; only a closing loop cancels it, and then it still waits
    for the started operation, as the loop does for its shared executor's work (#5597)."""
    own = ThreadPoolExecutor(1, thread_name_prefix="presence-wake")
    try:
        work = asyncio.get_running_loop().run_in_executor(own, operation)
    finally:
        own.shutdown(wait=False)  # takes nothing more: its thread ends after this operation
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        await settle_to_completion(work)
        raise


class PresenceIntakeRefused(Exception):
    """A typed answer instead of a turn: the Host's own words, status, code and recovery facts."""

    def __init__(self, message: str, status: int, code: str, **facts: Any) -> None:
        super().__init__(message)
        self.status, self.code, self.facts = status, code, facts


def presence_intake(ctx: Any, skill_name: str, admission: Any, event: Any, event_payload: Any, captured: dict, *,
                    staged_files: Any = (), continuing: int = 0, on_dispatch: Any = None) -> tuple[Any, Any]:
    """After admission and capture, in one order for every ingress: a settled turn's replay, the queue's custody,
    an admitted retry, captured wakes, attention, then the rate, the reservation and the dispatch. ``(result,
    execution)``: a settled answer, else the started or joined turn whose futures its carrier resolves. Hearing
    precedes allowance, wake and capacity; a typed retry raises (``PresenceIntakeRefused``, ``WakeImportPending``).
    ``on_dispatch(execution)`` runs only when a new ``PresenceTurnExecution`` is reserved and about to dispatch.
    Its two parts in this order: ``presence_hearing``, then for a wake ``presence_wake``; the Host's door runs the
    second under permits and threads of its own (``host_service._bounded_wake``): a slow ledger holds no hearing."""
    result, execution, admission, routed = presence_hearing(ctx, skill_name, admission, event, captured,
                                                            continuing=continuing)
    if result is not None or execution is not None:
        return result, execution
    return presence_wake(ctx, skill_name, admission, event, event_payload, captured, staged_files=staged_files,
                         continuing=continuing, on_dispatch=on_dispatch, routed=routed)


def presence_hearing(ctx: Any, skill_name: str, admission: Any, event: Any, captured: dict, *,
                     continuing: int = 0) -> tuple[Any, Any, Any, bool]:
    """The intake an arrival needs before any money: replay, custody, captured wakes, a live turn's join (no new
    reservation, so no wake bound) and, for a place's new event, its one attention decision without the money
    (``decide_attention(money=False)``), its live author's or sole reader's offer and a settled heard or handed
    answer. ``(result, execution, admission, routed)``; both None leave the money and the dispatch to
    ``presence_wake``: ``routed`` when the offer chose the mind for a follow-up no wake matched."""
    from ouroboros.place_intake import (
        ROUTE_TO_MIND,
        WAKE_IMPORT_PENDING,
        author_hears,
        decide_attention,
        offer_arrival,
        settle_heard,
    )
    from ouroboros.presence_admission import WakeImportPending, admit_captured_wakes

    root = ctx.data_dir
    _, _, result, execution, started = _intake_facts(ctx, admission, event, continuing)
    if execution is not None:  # a retry joins its live turn here: it reserves nothing, so it never waits on money
        if admission.stop_after:
            return None, None, admission, False  # recorded: its ordinary request is the one that joins
        _rate(ctx, skill_name)
        return None, execution, admission, False
    # A captured resend may finish an owed legacy import even when its answer is already settled.
    # Keep the admitted binding of any execution that already owns the turn.
    if not started:
        admission = admit_captured_wakes(root, admission, event)
    if result is not None or admission.place is None or started:
        return result, None, admission, False
    decision, details = decide_attention(root, admission, event, money=False)
    wake = author_hears(decision, details, event)
    handed, recipient = "", ""
    if wake is not None or details.get("reason") == WAKE_IMPORT_PENDING:
        handed, recipient = offer_arrival(root, captured, event, wake=wake)
    if handed and handed != ROUTE_TO_MIND:
        return settle_heard(root, captured, event, handed, recipient=recipient), None, admission, False
    if decision == "retry":  # the only retry before money: the wake list's import is still pending
        raise WakeImportPending()
    if decision == "silent" and handed != ROUTE_TO_MIND:
        return settle_heard(root, captured, event, details["reason"]), None, admission, False
    return None, None, admission, decision == "silent"


def _intake_facts(ctx: Any, admission: Any, event: Any, continuing: int) -> tuple[str, str, Any, Any, bool]:
    """``(turn_id, identity, replayed result, live execution, started)`` read now, the same for both intake parts.
    A turn seen live at either look is joined: its own futures answer even when it ends during these reads.
    ``started`` is custody that outlives the registry: it alone lets a retry reserve again without an admission
    of its own."""
    from ouroboros.conversation_lease import live_author
    from ouroboros.place_arrivals import heard_replay
    from ouroboros.presence_runner import (
        _stored_turn,
        presence_event_identity,
        presence_turn_replay,
        presence_turn_task_id,
    )

    root = ctx.data_dir
    turn_id = presence_turn_task_id(admission.binding_id, event.source_event_id)
    identity = presence_event_identity(admission.binding_id, event)
    # Looked for before the row: a turn that writes it and ends during that read would otherwise be found nowhere.
    execution = ctx.presence_turns.join(turn_id, identity)
    # A settled turn answers from its durable row without queueing behind its conversation.
    result = heard_replay(root, turn_id, identity, continuing)
    # One strict read of the event's own row: a new event has none, so no replay, retry link or custody to walk.
    stored = result is None and _stored_turn(root, turn_id, identity)
    if stored:
        result = presence_turn_replay(root, turn_id, event.conversation_key, identity, continuing)
    if result is not None:
        return turn_id, identity, result, None, False
    # And again after it: an execution reserved meanwhile has no row yet.
    execution = execution or ctx.presence_turns.join(turn_id, identity)
    if stored and execution is None:
        # Saved work the queue keeps (a moved turn's park, Resume or restart return), or that no read yet
        # confirms: answered from that custody before any intake, reservation, admission or author.
        _queue_custody_refusal(root, turn_id, identity)
    # A retry of work already admitted belongs to its frozen custody, even if the
    # owner has since switched Off. Never certify a running/unknown attempt silent.
    started = execution is None and (bool(stored) or live_author(event.conversation_key, drive_root=root) == turn_id)
    return turn_id, identity, None, execution, started


def _rate(ctx: Any, skill_name: str) -> None:
    if not ctx.rate_limiter.allow(f"{skill_name}:presence"):
        raise PresenceIntakeRefused("rate limit exceeded", 429, "presence_rate_limited")


def _after_money(root, admission, event, captured, decision, allowance, routed):
    """Re-read current attention before a late offer or dispatch, independently of the money verdict."""
    from ouroboros.place_intake import (
        COST_ACCOUNTING_UNAVAILABLE,
        ROUTE_TO_MIND,
        WAKE_IMPORT_PENDING,
        author_hears,
        decide_attention,
        offer_arrival,
        settle_heard,
    )
    from ouroboros.presence_admission import WakeImportPending

    if routed:  # Hearing already chose the mind; that route survives a no-match, not Paused, Off or disconnect.
        admission = replace(admission, allowance={ROUTE_TO_MIND: True})
    current, details = decide_attention(root, admission, event, money=False)
    handed, recipient = offer_arrival(root, captured, event, wake=author_hears(current, details, event))
    if handed and handed != ROUTE_TO_MIND:
        return settle_heard(root, captured, event, handed, recipient=recipient), admission
    if details.get("reason") == WAKE_IMPORT_PENDING:
        raise WakeImportPending()
    if current == "silent" and (details["reason"] != "no_wake_match" or handed != ROUTE_TO_MIND):
        return settle_heard(root, captured, event, details["reason"]), admission
    if decision == "silent":
        return settle_heard(root, captured, event, allowance["reason"]), admission
    if decision == "retry":
        if allowance.get("reason") == COST_ACCOUNTING_UNAVAILABLE:
            raise PresenceIntakeRefused("Cost accounting cannot be read now; retry this event.", 503,
                                        COST_ACCOUNTING_UNAVAILABLE, retry_after=allowance["retry_after"])
        # One wire code for a spent allowance and for one no read could tell: only this line says which.
        log.info("Presence wake %s (%s) waits: allowance %s", captured.get("id"), event.provider, allowance.get("status"))
        raise PresenceIntakeRefused("Consciousness allowance is unavailable; retry this event.", 429,
                                    "consciousness_allowance_exhausted", retry_after=allowance["retry_after"])
    route = {ROUTE_TO_MIND: True} if handed == ROUTE_TO_MIND else {}
    return None, replace(admission, allowance={**allowance, **route})


def presence_wake(ctx: Any, skill_name: str, admission: Any, event: Any, event_payload: Any, captured: dict, *,
                  staged_files: Any = (), continuing: int = 0, on_dispatch: Any = None,
                  routed: bool = False) -> tuple[Any, Any]:
    """After hearing: replay or join admitted work, else ask money, recheck attention, reserve and dispatch."""
    from ouroboros.place_intake import allowance_attention
    from ouroboros.presence_carrier import CAPACITY_RETRY_SEC, dispatch_presence_turn
    from ouroboros.presence_runner import presence_max_active

    root = ctx.data_dir
    turn_id, identity, result, execution, started = _intake_facts(ctx, admission, event, continuing)
    if result is None and execution is None and admission.place is not None and not started:
        # ``captured`` is the focus a wake would start: the total budget is asked for its route.
        decision, allowance = allowance_attention(root, task=captured)
        # Another retry may have delivered, or the owner may have changed the place during the ledger read.
        _, _, result, execution, started = _intake_facts(ctx, admission, event, continuing)
        if result is None and execution is None and not started:
            result, admission = _after_money(root, admission, event, captured, decision, allowance, routed)
    if result is not None:
        return result, None
    _rate(ctx, skill_name)
    if execution is not None:  # joined at that look: one that ended since still answers, and starts nothing new
        return None, execution
    budget = f"{skill_name}:presence"
    # The body runs in a conversation-lane carrier (owner decision 1A): the Host keeps
    # authentication, capture, dedup and this reservation; the carrier takes the gate
    # (version 2 never waits in it: a busy resource is a typed retry) and reports its
    # initial envelope and terminal as frames that resolve the execution's futures. A process
    # with no started pool generation is a physical fact the lane degrades on (2A): the same
    # body on a thread of this process, disclosed in the chat and the vitals, never undisclosed.
    def dispatch(execution: Any) -> None:
        if on_dispatch is not None:
            on_dispatch(execution)
        dispatch_presence_turn(execution, drive_root=root, skill_name=skill_name, admission=admission,
                               event=event, event_payload=event_payload, staged_files=staged_files,
                               gate_wait=continuing < 2, managed_queue=ctx.managed_queue)

    # As many as the owner lets run at once, and never fewer than five: the turns themselves take the owner's number of
    # slots in the gate, and versions 0 and 1 wait there.
    execution, _started = ctx.presence_turns.start_or_dispatch(
        turn_id, identity=identity,
        reserve=functools.partial(ctx._enter_inflight, budget, limit=max(5, presence_max_active())),
        release=functools.partial(ctx._leave_inflight, budget),
        dispatch=dispatch,
    )
    if execution is None:
        raise PresenceIntakeRefused("too many in-flight presence requests", 429, "presence_capacity_full",
                                    field="capacity", retry_after=CAPACITY_RETRY_SEC, attachment_manifest=[])
    return None, execution


async def _api_presence_delivery(request: Request) -> JSONResponse:
    """Record exact provider receipts without sending or starting model work."""
    from ouroboros.gateway import host_service as host
    ctx: host.HostServiceContext = request.app.state.host_service_context
    try:
        skill_name, _token_payload = await host._authenticated(ctx, request.headers.get("x-skill-token", ""), "presence")
    except host.HostServiceAuthError as exc:
        return _presence_error(str(exc), 403, "presence_auth_blocked", "blocked")
    except OSError:
        return _presence_error("presence authentication unavailable", 500, "presence_auth_unavailable", "retry")
    if not ctx.rate_limiter.allow(f"{skill_name}:presence_delivery"):
        return _presence_error("rate limit exceeded", 429, "presence_rate_limited", "retry")
    # Receipts, turns and inject have separate in-flight budgets: five long turns must
    # not starve the receipts those turns' own sends produce.
    if not ctx._enter_inflight(f"{skill_name}:delivery"):
        return _presence_error("too many in-flight presence requests", 429, "presence_capacity_full", "retry")
    try:
        payload = await request.json()
        result = await run_sync_to_completion(ctx.presence_deliveries.record, skill_name, payload)
        return JSONResponse(result)
    except PresenceDeliveryConflict as exc:
        return _presence_error(str(exc), 409, "presence_receipt_conflict", "rejected")
    except (ValueError, TypeError) as exc:
        return _presence_error(str(exc), 400, "presence_receipt_invalid", "rejected")
    except store.StoreMigrating:  # the receipt's earlier rows are in saved history that is still being upgraded
        return _presence_error("presence delivery history is still importing; retry the same receipt", 503,
                               "presence_history_importing", "retry")
    except Exception:
        log.warning("Presence delivery history write failed for skill %s", skill_name, exc_info=True)
        return _presence_error("presence delivery history write failed; retry the same receipt", 503,
                               "presence_receipt_unwritable", "retry")
    finally:
        ctx._leave_inflight(f"{skill_name}:delivery")


def _presence_error(message: str, status: int, code: str, disposition: str, **facts: Any) -> JSONResponse:
    """Add transport recovery facts without changing the legacy HTTP/error contract.

    The producer chooses semantics, not the status class: a stale token is blocked,
    an origin mismatch rejected, and a failed history write retryable.
    """
    # The sender asks again later: the only trace of why, with no word of the event. Its own busy conversation asks
    # again every second until that turn ends: no silence to explain.
    if disposition == "retry" and facts.get("field") != "conversation":
        log.info("Presence door: %s (%s), retry_after=%s", code, status, facts.get("retry_after"))
    return JSONResponse({"ok": False, "error": message, "code": code,
                         "disposition": disposition, **facts}, status_code=status)


def _store_held(exc: BaseException | None) -> JSONResponse | None:
    """The answer while another writer holds a store: no room this moment, not a failure of the event. It says nothing
    about the turn; the same event sent again finds whatever was saved or started. None for any other cause."""
    from ouroboros.presence_carrier import CAPACITY_RETRY_SEC, held_store

    held = held_store(exc)
    return held and _presence_error(str(held), 429, "presence_capacity_full", "retry", field="capacity",
                                    retry_after=CAPACITY_RETRY_SEC, attachment_manifest=[])


async def _unofficial_owner_bot(ctx: "host.HostServiceContext", admission: Any, token_payload: Any, *,
                                intake: bool = False) -> bool:
    """Whether an event or history meant for an ``owner_bot`` place (the owner's own bot A) comes from anything but an
    Official ``telegram-bot`` release's exact bytes, the ones its token was issued for: the check A's feed doors make
    (``telegram_owner_bot.official_connector``), here before capture. Other places, B's included, read nothing."""
    from ouroboros.gateway import host_service as host_module
    from ouroboros.telegram_owner_bot import is_owner_bot_place, official_connector

    if not is_owner_bot_place(getattr(admission, "place", None)):
        return False
    issued_for = str((token_payload if isinstance(token_payload, dict) else {}).get("content_hash") or "")
    offloop = host_module._bounded_intake if intake else host_module._bounded_host_read
    return not await offloop(
        ctx, functools.partial(official_connector, ctx.data_dir, content_hash=issued_for))


_UNOFFICIAL = "Only an Official telegram-bot release, unchanged, brings your own bot's groups."


def _capture_connector_arrival(ctx, admission, event, staged_files, turn_id, identity, continuing):
    """An A event waiting in the connector's inbox still needs the current bridge before its first capture."""
    from ouroboros.places import place_records
    from ouroboros.presence_admission import PresenceAdmissionError
    from ouroboros.presence_events import settled_resend
    from ouroboros.presence_runner import capture_presence_event
    from ouroboros.telegram_owner_bot import current_bridge, exact_owner_bot_identity, is_owner_bot_place

    place = admission.place
    if is_owner_bot_place(place):
        bridge = current_bridge()
        period = bridge.intake(event.account_id) if bridge is not None else None
        if period is not None and bridge.connect_allowed(event.account_id, event.conversation_id):
            # The group read can wait on the feed store. Read the exact connection again before capture.
            current = place_records(ctx.data_dir, persist_import=False).places.get(place.place_id)
            if (current is None or current.connected_revision != place.connected_revision
                    or current.provider != event.provider or not exact_owner_bot_identity(
                        current, event.account_id, event.conversation_id, event.thread_id)):
                raise PresenceAdmissionError("presence_origin_mismatch", "connected_revision")
            if current_bridge() is bridge and bridge.intake(event.account_id) == period:
                return capture_presence_event(admission, event, drive_root=ctx.data_dir, staged_files=staged_files), None
        saved = settled_resend(ctx.data_dir, turn_id, event, identity, continuing)
        if saved is not None:
            return None, saved
        raise PresenceIntakeRefused("The owner's Telegram group feed is unavailable; retry this event.", 503,
                                    "telegram_group_feed_unavailable", retry_after=5)
    return capture_presence_event(admission, event, drive_root=ctx.data_dir, staged_files=staged_files), None


async def _capture_with_group_membership(ctx, admission, event, staged_files, turn_id, identity, continuing):
    from ouroboros.gateway import host_service as host
    from ouroboros.telegram_owner_bot import current_bridge

    capture = functools.partial(_capture_connector_arrival, ctx, admission, event, staged_files, turn_id,
                                identity, continuing)
    try:
        return await host._bounded_intake(ctx, capture)
    except PresenceIntakeRefused as exc:
        if exc.code != "telegram_group_feed_unavailable" or (bridge := current_bridge()) is None:
            raise
        place = admission.place
        binding = {"account_id": event.account_id, "place_id": place.place_id,
                   "connected_revision": place.connected_revision, "thread_id": event.thread_id}
        if not await bridge.refresh_membership(binding, event.conversation_id) or current_bridge() is not bridge:
            raise
        return await host._bounded_intake(ctx, capture)


def _legacy_outbox_place(root, connector, target):
    from ouroboros.places import outbox_place
    from ouroboros.telegram_owner_bot import owner_bot_of

    return outbox_place(root, connector=connector, owner_bot=owner_bot_of(root, connector), **target)


def presence_disposition(exc: Exception) -> str:
    """What the sender of an event a typed error answered does next: ``retry`` (the same event again), ``rejected``,
    ``blocked`` or ``retained`` (the runner holds the durable attempt: nothing to resend)."""
    code = str(getattr(exc, "code", "presence_admission_failed"))
    disposition = "blocked"
    if code in {"places_unreadable", "chat_log_unwritable", "presence_result_missing", "presence_bindings_unreadable",
                "presence_resources_unavailable", "presence_attempt_outcome_unknown",
                "presence_result_unreadable", "presence_start_unwritable", "cost_accounting_unavailable"}:
        disposition = "retry"
    elif code in {"presence_attachment_admission_rejected", "presence_binding_wrong_transport",
                  "presence_conversation_key_required", "presence_admission_conversation_mismatch",
                  "presence_event_identity_conflict", "presence_event_identity_unproven", "presence_origin_mismatch"}:
        disposition = "rejected"
    if getattr(exc, "disposition", "") in {"retained", "retry"}:
        disposition = exc.disposition  # the runner holds the durable attempt authority
    return disposition


def _presence_exception(exc: Exception, status: int) -> JSONResponse:
    code = str(getattr(exc, "code", "presence_admission_failed"))
    disposition = presence_disposition(exc)
    if code in {"places_unreadable", "cost_accounting_unavailable"}:  # the door's own status for the same retry
        status = 503
    facts = {"field": getattr(exc, "field", "presence")}
    if getattr(exc, "turn_ref", ""):
        facts["turn_ref"] = exc.turn_ref
        facts["delivery_reporting_version"] = getattr(exc, "delivery_reporting_version", 0)
    if getattr(exc, "retry_after", None) is not None:
        facts["retry_after"] = exc.retry_after
    if getattr(exc, "work_ref", ""):
        facts["work_ref"] = exc.work_ref
    if getattr(exc, "custody", ""):
        facts["custody"] = exc.custody  # ``queued`` or ``unknown``: the queue's custody, never a liveness claim
    manifest = getattr(exc, "attachment_manifest", None)
    if isinstance(manifest, list):
        facts["attachment_manifest"] = [dict(row) for row in manifest if isinstance(row, dict)]
    return _presence_error(str(exc), status, code, disposition, **facts)


def _queue_custody_refusal(data_dir: Any, turn_id: str, identity: str) -> None:
    """Raise the typed retained answer of a turn whose saved work the queue keeps (``presence_recovery.queue_custody``),
    before any intake, reservation, admission or author; a canonical terminal is the replay's, not this answer."""
    from pathlib import Path

    from ouroboros.presence_recovery import CUSTODY_HOLDS, custody_refusal, queue_custody
    from ouroboros.presence_runner import _retry_target, _stored_turn

    physical = _retry_target(Path(data_dir), turn_id, identity) if identity else turn_id
    stored = _stored_turn(Path(data_dir), physical, identity)
    if stored and (custody := queue_custody(Path(data_dir), physical, stored)) in CUSTODY_HOLDS:
        raise custody_refusal(stored, physical, custody)


def _admit_event(ctx: Any, skill_name: str, binding_id: str, event: Any, revision: int) -> tuple[Any, Any]:
    """``(admission, answer)``: the place that serves ``event``, and the answer another place already gave it, else None.
    An event keeps the place it was recorded under while that one hears new events, also when a closer one was connected
    meanwhile: its holder and its followers are known by the id that place gave it."""
    from ouroboros.gateway import host_service as host
    from ouroboros.place_intake import recorded_elsewhere
    from ouroboros.places import STATE_PAUSED
    from ouroboros.presence_admission import PresenceAdmissionError

    admit = functools.partial(
        host._admit_presence, ctx, skill_name, persist_import=False, provider=event.provider, account_id=event.account_id,
        conversation_id=event.conversation_id, thread_id=event.thread_id, connected_revision=revision)
    admission = admit(binding_id=binding_id)
    if binding_id or admission.place is None:
        return admission, None
    first, answer = recorded_elsewhere(ctx.data_dir, event, admission.place.place_id)
    if not first or answer is not None:
        return admission, answer
    try:
        kept = admit(binding_id=first)
    except PresenceAdmissionError:  # that place is gone
        return admission, None
    return (admission if kept.place.state == STATE_PAUSED else kept), None


def _admit_presence(ctx: host.HostServiceContext, skill_name: str, binding_id: str, *, live_event: bool = True,
                    persist_import: bool = True, **origin: str) -> Any:
    from ouroboros.presence_admission import admit_presence_turn

    return admit_presence_turn(
        drive_root=ctx.data_dir,
        authenticated_transport_skill=skill_name,
        binding_id=binding_id,
        live_event=live_event,
        persist_import=persist_import,
        **origin,
    )


async def _turn_body(ctx: Any, result: Any, continuing: int, attending: int) -> dict:
    """A turn's success body, its row read off the loop (``turn_response``). That read cannot change a version-2
    author's strictly empty early envelope (no words, work or output; its own continuation reference):
    ``place_reply.reply_hold`` holds no empty text. It answers without the read, or, when the request negotiated
    attention, takes that one fresh fact as a short Host read: ready, it never waits behind a capture (#5597)."""
    from ouroboros.gateway import host_service as host
    from ouroboros.presence_continuation import EARLY_CONTINUATION_VERSION, turn_response

    ready = (continuing == EARLY_CONTINUATION_VERSION and result.outcome == "deferred"
             and getattr(result, "status", "") == "continuing" and result.task_id
             and getattr(result, "continuation_ref", "") == result.task_id
             and not (result.text or result.work_ref or getattr(result, "output_ref", "")))
    if ready and not attending:
        return turn_response(result, continuing)
    offloop = host._bounded_host_read if ready else host._bounded_intake
    return await offloop(ctx, functools.partial(turn_response, result, continuing, ctx.data_dir, attending))


async def _api_presence_turn(request: Request) -> JSONResponse:
    """Capture a connector event and run its matched focus under consciousness authority.

    Authentication, admission and file confinement run off the event loop. The turn is
    host work this request only waits on (``presence_runner.PresenceTurnExecutions``): it
    queues on the gate as a coroutine and runs on its own thread. Every version releases
    the request reservation at a qualified park (or terminal settlement); version 1
    returns the initial envelope while version 0's HTTP waiter stays open until the
    terminal result, or the typed retained answer of a moved turn the queue parks. Version 2 takes
    that envelope as soon as its author accepts intake,
    and never queues: a busy conversation or slot is a typed retry. A retry of the same
    event joins the retained execution.
    """

    from ouroboros.gateway import host_service as host
    ctx: host.HostServiceContext = request.app.state.host_service_context
    try:
        skill_name, _token_payload = await host._authenticated(
            ctx, request.headers.get("x-skill-token", ""), "presence", intake=True)
    except host.HostServiceAuthError as exc:
        return _presence_error(str(exc), 403, "presence_auth_blocked", "blocked")
    except OSError:
        return _presence_error("presence authentication unavailable", 500, "presence_auth_unavailable", "retry")
    if await host._bounded_intake(ctx, functools.partial(store.migrating, ctx.data_dir)):  # P1: the turn writes its result
        return _presence_error("the task store is importing; retry shortly", 503, "migrating", "retry")
    from ouroboros.places import PlaceError
    from ouroboros.presence_admission import PresenceAdmissionError, WakeImportPending
    from ouroboros.presence_continuation import continuation_version
    from ouroboros.presence_events import (
        PresenceEventInvalid,
        connector_fact_labels,
        outside_origin,
        parse_event_wire,
        parse_handover,
        settled_resend,
    )
    from ouroboros.presence_executions import PresenceTurnInterrupted
    from ouroboros.presence_runner import (
        PresenceTurnError,
        PresenceTurnNotStarted,
        presence_turn_task_id,
        presence_event_identity,
    )

    try:
        payload = await request.json()
        if not isinstance(payload, dict) or set(payload) - {
            "binding_id", "event", "staged_files", "delivery_reporting_version", "continuation_version",
            "attention_version", "connected_revision", "stop_after", "followers",
        }:
            return _presence_error("invalid presence payload", 400, "presence_payload_invalid", "rejected")
        # The connection an owner_bot event arrived under (telegram_owner_bot); -1 when the sender named none.
        revision = payload.get("connected_revision", -1)
        revision = revision if type(revision) is int and revision >= 0 else -1
        reporting_version = delivery_reporting_version(payload.get("delivery_reporting_version", 0))
        continuing = continuation_version(payload.get("continuation_version", 0))
        from ouroboros.place_intake import attention_version
        attending = attention_version(payload.get("attention_version", 0))  # negotiation, never event identity
        event_payload = payload.get("event")
        # Check the wire and resolve its origin without writing a legacy place.
        binding_id = str(payload.get("binding_id") or "")
        event = await host._bounded_intake(ctx, functools.partial(
            parse_event_wire, event_payload,
            staged_files=payload.get("staged_files"), reporting_version=reporting_version, continuing=continuing))
        handover = parse_handover(payload, event)
        admission, answer = await host._bounded_intake(ctx, functools.partial(
            _admit_event, ctx, skill_name, binding_id, event, revision))
        if outside_origin(admission, event):
            return _presence_error("presence event does not match its owner-created binding", 403,
                                   "presence_origin_mismatch", "rejected")
        if await _unofficial_owner_bot(ctx, admission, _token_payload, intake=True):  # before capture, as at A's feed doors
            return _presence_error(_UNOFFICIAL, 403, "connector_mismatch", "blocked")
        if answer is not None:
            return JSONResponse(await _turn_body(ctx, answer, continuing, attending))
        staged_files = await host._bounded_intake(
            ctx, functools.partial(host._presence_staged_files, ctx, skill_name, payload.get("staged_files")))
        turn_id = presence_turn_task_id(admission.binding_id, event.source_event_id)
        identity = presence_event_identity(admission.binding_id, event)
        try:
            declared = await host._bounded_intake(ctx, functools.partial(
                connector_fact_labels, ctx.data_dir, admission, event))
        except (PresenceEventInvalid, WakeImportPending):
            # A resend matching a settled arrival's retained input keeps its saved answer (with negotiated attention)
            # after retiring a signal; other events meet ``settled_resend``'s publication check.
            settled = await host._bounded_intake(ctx, functools.partial(
                settled_resend, ctx.data_dir, turn_id, event, identity, continuing))
            if settled is None:
                raise
            return JSONResponse(await _turn_body(ctx, settled, continuing, attending))
        admission = replace(admission, fact_labels=declared, **handover)
        # Hearing precedes allowance, wake and capacity; cached custody remains the replay authority.
        captured, saved = await _capture_with_group_membership(ctx, admission, event, staged_files, turn_id,
                                                               identity, continuing)
        if saved is not None:
            return JSONResponse(await _turn_body(ctx, saved, continuing, attending))
        recorded = {"ok": True, "status": "recorded", "turn_ref": turn_id}  # its ordinary request is still to come
        if admission.stop_after == "record":
            return JSONResponse(recorded)
        result, execution, admission, routed = await host._bounded_intake(ctx, functools.partial(
            presence_hearing, ctx, skill_name, admission, event, captured, continuing=continuing))
        if admission.stop_after and result is None and execution is None:
            return JSONResponse(recorded)
        if result is None and execution is None:  # a wake: its money, late holder and dispatch (#5597)
            result, execution = await host._bounded_wake(ctx, functools.partial(
                presence_wake, ctx, skill_name, admission, event, event_payload, captured,
                staged_files=staged_files, continuing=continuing, routed=routed))
        if execution is not None:
            # Versions 1 and 2 take a continuing author's initial envelope; v0 waits for its terminal.
            result = await asyncio.wrap_future(execution.initial if continuing else execution.result)
        return JSONResponse(await _turn_body(ctx, result, continuing, attending))
    except PresenceIntakeRefused as exc:
        return _presence_error(str(exc), exc.status, exc.code, "retry", **exc.facts)
    except json.JSONDecodeError:
        return _presence_error("invalid json", 400, "presence_payload_invalid", "rejected")
    except PresenceEventInvalid as exc:
        return _presence_error(exc.message, 400, exc.code, "rejected")
    except WakeImportPending as exc:
        return _presence_error(str(exc), 429, exc.code, "retry", retry_after=exc.retry_after)
    except (PresenceAdmissionError, PresenceTurnError) as exc:
        return _store_held(exc) or _presence_exception(
            exc, 403 if exc.code == "presence_origin_mismatch"
            else 429 if exc.code in {"presence_capacity_full", WakeImportPending.code} else 409)
    except PresenceTurnNotStarted as exc:
        return _presence_error(str(exc), 503, "presence_turn_not_started", "retry")
    except PresenceTurnInterrupted as exc:  # its carrier ended unreported: the resend reads the durable row
        return _presence_error(str(exc), 503, "presence_turn_interrupted", "retry")
    except OSError as exc:
        return _presence_error(str(exc), 400, "presence_io_unavailable", "retry")
    except PlaceError as exc:  # a place read after capture (attention's current choices) answers as admission's does
        return _presence_exception(exc, 409)
    except store.StoreBusy as exc:
        return _store_held(exc) or _presence_error(str(exc), 500, "presence_turn_unavailable", "retry")
    except ValueError as exc:
        return _presence_error(str(exc), 400, "presence_payload_invalid", "rejected")
    except Exception as exc:
        log.debug("Host service presence turn failed", exc_info=True)
        return _presence_error(str(exc), 500, "presence_turn_unavailable", "retry")


async def _api_presence_history(request: Request) -> JSONResponse:
    """Record a connector's earlier messages as room history (``presence_history``).

    Same token, grant and place admission as a turn, with its own window and in-flight
    budget. No attention, task, wake, mailbox or outbox follows; there is no fallback to
    ``/presence/turn``.
    """
    from ouroboros.gateway import host_service as host
    from ouroboros.presence_admission import PresenceAdmissionError
    from ouroboros.presence_events import outside_origin
    from ouroboros.presence_history import PresenceHistoryInvalid, parse_history_request, record_history
    ctx: host.HostServiceContext = request.app.state.host_service_context
    try:
        skill_name, _token_payload = await host._authenticated(ctx, request.headers.get("x-skill-token", ""), "presence")
    except host.HostServiceAuthError as exc:
        return _presence_error(str(exc), 403, "presence_auth_blocked", "blocked")
    except OSError:
        return _presence_error("presence authentication unavailable", 500, "presence_auth_unavailable", "retry")
    if not ctx.rate_limiter.allow(f"{skill_name}:presence_history"):
        return _presence_error("rate limit exceeded", 429, "presence_rate_limited", "retry")
    if not ctx._enter_inflight(f"{skill_name}:history"):
        return _presence_error("too many in-flight presence requests", 429, "presence_capacity_full", "retry")
    try:
        try:
            payload = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):  # never a retryable outage
            raise PresenceHistoryInvalid("payload", "the body must be JSON text in UTF-8") from None
        parsed = parse_history_request(payload)
        first = parsed.records[0].event
        admission = await host._bounded_host_read(ctx, functools.partial(
            host._admit_presence, ctx, skill_name, parsed.binding_id, live_event=False, persist_import=False,
            provider=first.provider, account_id=first.account_id, conversation_id=first.conversation_id,
            thread_id=first.thread_id))
        if outside_origin(admission, first):
            return _presence_error("presence history does not match its owner-created binding", 403,
                                   "presence_origin_mismatch", "rejected")
        if await _unofficial_owner_bot(ctx, admission, _token_payload):
            return _presence_error(_UNOFFICIAL, 403, "connector_mismatch", "blocked")
        status, body = await run_sync_to_completion(record_history, ctx.data_dir, admission, parsed)
        return JSONResponse(body, status_code=status)
    except PresenceHistoryInvalid as exc:
        return _presence_error(str(exc), 400, exc.code, "rejected", field=exc.field)
    except PresenceAdmissionError as exc:
        return _presence_exception(exc, 403 if exc.code == "presence_origin_mismatch" else 409)
    except store.StoreMigrating:  # an older row may be this event's live capture: duplicates are undecided
        return _presence_error("saved dialogue history is still importing; retry the same request", 503,
                               "presence_history_importing", "retry")
    except Exception:
        log.warning("Presence history import failed for skill %s", skill_name, exc_info=True)
        return _presence_error("presence history import unavailable; retry the same request", 503,
                               "presence_history_unavailable", "retry")
    finally:
        ctx._leave_inflight(f"{skill_name}:history")


def _presence_work_view(
    ctx: host.HostServiceContext, skill_name: str, work_ref: str, binding_id: str, attention: int = 0,
) -> tuple[int, Dict[str, Any]]:
    from ouroboros.task_results import load_task_result

    stored = load_task_result(ctx.data_dir, work_ref) or {}
    metadata = stored.get("metadata") if isinstance(stored.get("metadata"), dict) else {}
    presence = metadata.get("presence") if isinstance(metadata.get("presence"), dict) else {}
    transport = str(presence.get("transport_skill") or "")
    if not transport and presence.get("binding_id"):
        # Older durable children omitted the connector. Its retained legacy binding is
        # still authentication evidence even when paused or disconnected from Places.
        from ouroboros.presence_bindings import list_presence_bindings
        transport = next((b.transport_skill for b in list_presence_bindings(ctx.data_dir)
                          if b.binding_id == presence["binding_id"]), "")
    if (transport != skill_name or
            (binding_id and binding_id not in {str(presence.get("binding_id") or ""), str(presence.get("place_id") or "")})):
        return 404, {"ok": False, "error": "presence work reference not found",
                     "code": "presence_work_not_found", "disposition": "rejected"}
    from ouroboros.place_intake import attention_view
    from ouroboros.presence_recovery import retained_work_view

    status, body = retained_work_view(stored, work_ref, ctx.data_dir)  # a negotiated read adds what the row proves
    return status, ({**body, "attention": attention_view(None, stored)} if attention else body)


async def _api_presence_work(request: Request) -> JSONResponse:
    """Read a correlated late result, or retain an attributed inbox observation."""
    from ouroboros.gateway import host_service as host
    ctx: host.HostServiceContext = request.app.state.host_service_context
    try:
        skill_name, _token_payload = await host._authenticated(ctx, request.headers.get("x-skill-token", ""), "presence")
    except host.HostServiceAuthError as exc:
        return _presence_error(str(exc), 403, "presence_auth_blocked", "blocked")
    except OSError:
        return _presence_error("presence authentication unavailable", 500, "presence_auth_unavailable", "retry")
    work_ref = str(request.path_params.get("work_ref") or "").strip()
    binding_id = str(request.query_params.get("binding_id") or "").strip()
    try:
        if request.method == "POST":
            from ouroboros.presence_observations import record_transport_queue

            payload = await request.json()
            if not isinstance(payload, dict) or set(payload) not in ({"transport_queue"}, {"binding_id", "transport_queue"}):
                raise ValueError("expected transport_queue and optional binding_id")
            binding_id = str(payload.get("binding_id") or "").strip()
            status, body = await host._bounded_host_read(ctx, functools.partial(_presence_work_view, ctx, skill_name, work_ref, binding_id))
            if status >= 400:
                return JSONResponse(body, status_code=status)
            # Ownership was checked against the authenticated connector, including
            # old retained children. The writer binds the actual stored binding.
            body = await asyncio.to_thread(record_transport_queue, ctx.data_dir, work_ref, binding_id,
                                            payload["transport_queue"])
            return JSONResponse(body)
        from ouroboros.place_intake import attention_version
        try:
            attending = attention_version(int(request.query_params.get("attention_version") or 0))
        except ValueError as exc:
            return _presence_error(str(exc), 400, "presence_payload_invalid", "rejected")
        status, body = await asyncio.to_thread(_presence_work_view, ctx, skill_name, work_ref, binding_id, attending)
    except (ValueError, json.JSONDecodeError) as exc:
        if getattr(exc, "code", ""):
            return _presence_exception(exc, 404)
        return _presence_error(str(exc), 400, "presence_observation_invalid", "rejected")
    except store.StoreMigrating:
        return _presence_error("the task store is importing; retry shortly", 503, "migrating", "retry")
    except Exception as exc:
        code = str(getattr(exc, "code", ""))
        if code:
            return _presence_exception(exc, 404)
        log.debug("Host service presence work lookup failed", exc_info=True)
        return _presence_error("presence work lookup failed", 500, "presence_work_unavailable", "retry")
    return JSONResponse(body, status_code=status)


async def _api_presence_place(request: Request) -> JSONResponse:
    """An authenticated connector's outbox rechecks current state without model work."""
    if request.method == "POST":
        return await _api_presence_owner_dm(request)
    from ouroboros.gateway import host_service as host
    ctx = request.app.state.host_service_context
    try:
        skill, _token = await host._authenticated(ctx, request.headers.get("x-skill-token", ""), "presence")
        operation = request.query_params.get("operation", "")
        if operation:
            from ouroboros.place_guard import outbox_binding_facts
            from ouroboros.places import MATCH_SCOPE, MATCHES
            match = request.query_params.get("match", MATCH_SCOPE)  # absent: the previous scope lookup
            if (operation not in {"bind", "check"} or match not in MATCHES
                    or request.query_params.get("require_place", "false") not in {"true", "false"}):
                return _presence_error("Invalid place binding operation.", 400, "place_binding_invalid", "rejected")
            try:
                binding = json.loads(request.query_params.get("binding", "null")) if operation == "check" else None
                if operation == "check" and not isinstance(binding, dict):
                    raise ValueError("A retained binding object is required for delivery checks.")
                target = {key: request.query_params.get(key, "") for key in
                          ("provider", "account_id", "conversation_id", "thread_id")}
                result = await host._bounded_host_read(ctx, functools.partial(
                    outbox_binding_facts, ctx.data_dir, skill, target, binding=binding,
                    require_place=request.query_params.get("require_place") == "true", match=match,
                    contribution_id=request.query_params.get("contribution_id", "")))
                return JSONResponse({"ok": True, **result})
            except ValueError as exc:
                from ouroboros.places import PlaceError
                if isinstance(exc, PlaceError):
                    raise
                return _presence_error(str(exc), 400, "place_binding_invalid", "rejected")
        target = {key: str(request.query_params.get(key) or "")
                  for key in ("provider", "account_id", "conversation_id", "thread_id")}
        place = await host._bounded_host_read(ctx, functools.partial(
            _legacy_outbox_place, ctx.data_dir, skill, target))
        if place is None:
            return _presence_error("Add this place in Circles.", 404, "place_not_connected", "blocked")
        return JSONResponse({"place_id": place.place_id, "label": place.label, "state": place.state})
    except host.HostServiceAuthError as exc:
        return _presence_error(str(exc), 403, "presence_auth_blocked", "blocked")
    except (ValueError, OSError) as exc:
        # The words a connector's Held row repeats; the exception stays a diagnostic beside them.
        return _presence_error("Ouroboros could not read whether this place allows sending right now.", 503,
                               "places_unavailable", "retry", detail=str(exc))


def _owner_dm_read_error(status: int, code: str) -> JSONResponse:
    return JSONResponse({"ok": False, "allowed": False, "owner_dm_checked": False,
                         "state": "unknown", "code": code}, status_code=status)


async def _api_presence_owner_dm(request: Request) -> JSONResponse:
    """Read the current decision for this retained condition without reflecting it into a reply."""
    from ouroboros.gateway import host_service as host
    from ouroboros.place_guard import check_owner_dm
    from ouroboros.places import PlaceError

    ctx = request.app.state.host_service_context
    try:
        skill, _token = await host._authenticated(ctx, request.headers.get("x-skill-token", ""), "presence")
        if request.scope.get("query_string"):
            return _owner_dm_read_error(400, "place_binding_invalid")
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > 16 * 1024:
                return _owner_dm_read_error(413, "place_binding_invalid")
            raw.extend(chunk)
        body = json.loads(raw)
        if (not isinstance(body, dict) or body.keys() != {"operation", "binding"}
                or body["operation"] != "check_owner_dm"):
            return _owner_dm_read_error(400, "place_binding_invalid")
        binding = body["binding"]
        if not isinstance(binding, dict):
            return _owner_dm_read_error(400, "place_binding_invalid")
        target = {key: binding.get(key) for key in
                  ("provider", "account_id", "conversation_id", "thread_id")}
        result = await host._bounded_host_read(ctx, functools.partial(
            check_owner_dm, ctx.data_dir, skill, target, binding))
    except host.HostServiceAuthError:
        return _owner_dm_read_error(403, "presence_auth_blocked")
    except (PlaceError, OSError, store.StoreError):
        return _owner_dm_read_error(503, "places_unavailable")
    except (ValueError, RecursionError):
        return _owner_dm_read_error(400, "place_binding_invalid")
    allowed = result["allowed"] is True
    return JSONResponse({"ok": True, "allowed": allowed, "owner_dm_checked": allowed,
                         "state": result["state"], "code": result["code"]})
