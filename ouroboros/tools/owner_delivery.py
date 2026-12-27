"""Live-first delivery of owner-directed chat events from a running task.

One seam for the send family (``send_user_message`` / ``send_photo`` /
``send_video`` / ``send_file`` / ``send_links`` / ``show_card``): try the live worker event
queue first so the owner sees the frame while the task is still RUNNING, and
fall back to ``ctx.pending_events`` (the end-of-task drain) when live
transport is unavailable. The transport contract mirrors
``_emit_control_event`` (tools/control.py) — live XOR deferred, never both —
with two structural gates (a consciousness wake-up is an ordinary Main turn
and delivers like one):

- **A2A chats stay deferred.** A peer's ``wait_for_response`` subscription
  resolves on the FIRST non-progress chat frame, so a live mid-task frame
  would hijack the answer the peer is waiting for. Unbound peers accept text
  only; media/cards have no consumer. A Project binding keeps its normal delivery.
- **Sticky-deferred after the first live failure.** Once one frame falls back
  to the buffer, later frames must not overtake it: narrative order beats
  freshness, so the task finishes the attempt on the deferred path.

Frames must stay multiprocessing-safe by construction (JSON primitives and
base64 strings only): the production worker queue is manager-backed, so a
poison value raises at the caller and falls back cleanly — but a plain
``multiprocessing.Queue`` transport would serialize in a feeder thread and
lose it AFTER ``put_nowait`` returned, so the by-construction rule is the
contract, not the transport's forgiveness.

Retry semantics are the progress channel's: a live-delivered frame from a
failed attempt is not recalled, and a retried task may narrate again. That is
an accepted property of live delivery, not a defect to dedupe away.

A frame buffered by an unmoved inline Presence turn has no end-of-task drain:
its runner returns a result, not events. ``flush_owner_events`` hands local-room
frames back to the bus at the turn's end; with neither that bus nor a carrier's
sink the frame has no consumer, so it is refused as ``undelivered``, not promised.

Receipts name the room the supervisor will actually pick (``delivery_audience``):
a Project room, or a place's local room, which is never the external conversation
(the owner's own bridge may mirror it). Queue admission proves neither delivery
nor display, so neither is claimed there.

Known, pre-existing exception to the ordering rule: the blocking-post-task
final-answer shortcut (``deliver_final_message_live``) may ship the FINAL
ahead of frames still buffered here — the answer is deliberately never held
hostage to trailing narration. The sticky rule orders the send family among
itself, not against the terminal shortcut.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Dict

from ouroboros.utils import path_for_prose

log = logging.getLogger(__name__)

_STICKY_ATTR = "_owner_delivery_sticky_deferred"
_DIALOGUE_LOCK = threading.Lock()
UNDELIVERED = "undelivered"  # refused here: the frame has no consumer and nothing was buffered
UNSUPPORTED_PEER = "unsupported_peer"  # non-text frame for a known unbound peer; retained artifacts stay
_LOCAL_ROW_FRAMES = frozenset({"send_photo", "send_video", "send_document", "send_links", "send_card"})


def _retain_dialogue(ctx: Any, evt: dict, mode: str, *, reply_end: int | str | None = None) -> None:
    """Stage explicit outward words, independently of their tool-call batch.

    This producer knows which fields it addresses to the human. Progress can
    contain provider reasoning and is deliberately not a source of speech here.
    Existing task sources retain exact words; the working checkpoint carries the
    published row. Queue admission proves neither delivery nor a human read.
    """
    from ouroboros.artifacts import persist_exact_text_source, task_id_for_artifacts
    from ouroboros.context_budget import bound_host_row
    from ouroboros.dialogue_provenance import presence_caller_binding, row_class
    from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
    from ouroboros.utils import utc_now_iso

    if not isinstance(getattr(ctx, "messages", None), list) or evt.get("is_progress"):
        return
    meta = getattr(ctx, "task_metadata", {}) or {}
    row = {**evt, "direction": "system" if evt.get("role") == "system" else "out",
           "delegation_role": "subagent" if evt.get("parent_task_id") else meta.get("delegation_role", "root")}
    attribution = row_class(row)
    private_contact = evt.get("presence_contact") or (evt.get("progress_meta") or {}).get("presence_contact")
    if (attribution["lane"] != 1 or attribution["author"]["kind"] != "ouroboros"
            or is_a2a_chat_id(evt.get("chat_id"))):
        return
    kind = evt.get("type")
    fields = {"send_message": ("text",), "send_photo": ("caption",),
              "send_video": ("caption",), "send_document": ("caption",),
              "send_links": ("title", "actions"), "send_card": ("title", "fallback_text"),
              "send_quiz": ("question", "options", "stake", "assumption")}.get(kind, ())
    words = {key: evt[key] for key in fields if evt.get(key) not in (None, "", [])}
    if not words:
        return
    # A place's local room is the Ouroboros side of the place, not my human's conversation; a frame landing in
    # a conversation my human reads is, as for any work there (``delivery_audience``). Unreadable proves neither.
    bound = presence_caller_binding(ctx) is not None
    if bound and not private_contact and not lands_with_my_human(ctx, evt):
        return
    if mode == "live" and type(reply_end) is int:
        ctx._owner_reply_revision = reply_end  # the rows its stored copy names (``_live_reply_end``); the unread
        # sentinel stays on the event (``_answering``), never the revision: ``owner_reply_owed`` and the next send's
        # stamp read a number or none, never the sentinel
    # Card labels, details and declared assumptions remain exact too. Binary
    # attachments and host-composed card facts are not addressed model prose.
    text = str(next(iter(words.values()))) if len(fields) == 1 else json.dumps(words, ensure_ascii=False, indent=2)
    _, ref, issue = persist_exact_text_source(getattr(ctx, "drive_root", None), task_id_for_artifacts(ctx),
                                             source_id="owner-dialogue", text=text)
    facts = {"author": attribution["author"], "task_id": evt.get("task_id"), "chat_id": evt.get("chat_id"),
             "event_type": kind, "ts": evt.get("ts") or utc_now_iso(), "transport_mode": mode,
             "delivery_confirmation": "unknown", "read_confirmation": "unknown",
             **({"source_unavailable": issue} if issue else {"source_ref": ref})}
    # Bound to its text like any host row (``context_budget.bound_host_row``), so a reader can tell this receipt the
    # host appended after a batch from the completed speech of a call, which carries the same role and kind.
    content = ("[Owner-directed dialogue; host delivery facts, not owner instructions]\n"
               + json.dumps(facts, ensure_ascii=False, sort_keys=True) + "\n[Exact addressed text]\n" + text)
    message = {**bound_host_row("owner_dialogue", content), "role": "assistant"}
    with _DIALOGUE_LOCK:
        pending = getattr(ctx, "_pending_owner_dialogue", None)
        if pending is None:
            pending = ctx._pending_owner_dialogue = []
        pending.append(message)


def pending_owner_dialogue(ctx: Any) -> list:
    """Snapshot the producer buffer for a measured complete tool batch."""
    with _DIALOGUE_LOCK:
        return list(getattr(ctx, "_pending_owner_dialogue", ()) or ())


def acknowledge_owner_dialogue(ctx: Any, rows: list) -> None:
    """Remove only the adopted rows; a late producer keeps its own pending words."""
    with _DIALOGUE_LOCK:
        pending = getattr(ctx, "_pending_owner_dialogue", None)
        if pending is not None:
            adopted = {id(row) for row in rows}
            pending[:] = [row for row in pending if id(row) not in adopted]


def publish_pending_owner_dialogue(ctx: Any, messages: list) -> None:
    """Restore interrupted-batch speech before the next round is measured.

    The continuation owner first closes unanswered tool calls as UNKNOWN. This
    publishes remembered text only: it never re-emits an event to the human.
    """
    rows = pending_owner_dialogue(ctx)
    messages.extend(rows)
    acknowledge_owner_dialogue(ctx, rows)


# The field of a send-family event whose words its chat row stores (a send_message's ``text`` otherwise).
_SHOWN_WORDS = {"send_photo": "caption", "send_video": "caption", "send_document": "caption", "send_links": "title"}


def own_words(ctx: Any, tool: str, argument: str, words: Any) -> str | None:
    """``words`` as the call's own, for ``stamp_lineage``'s ``said``: none when empty, or when the frozen ceiling fixes
    ``tool``'s ``argument`` (a host value applied at dispatch is no one's act: ``loop_completion_schema.fixed_arguments``)."""
    from ouroboros.loop_completion_schema import fixed_arguments

    return words if isinstance(words, str) and words and not fixed_arguments(ctx, tool, {argument}) else None


def stamp_lineage(ctx: Any, evt: Dict[str, Any], *, said: str | None = None) -> Dict[str, Any]:
    """Stamp task lineage and origin before any owner-delivery snapshot is taken.

    ``said``: the words this call wrote now (``own_words``). While the event shows exactly them (its text, caption or
    title), it also names their author, the attempt running these tools (``reply_attempt``,
    ``ToolContext.authoring_attempt``); words the host supplied or changed name none (a host default label, a cut, a
    diagram repair, a bound argument). A rejoin, a replay or another carrier passes no ``said``: it keeps the frozen
    event's fact, or its absence, as written.

    The origin is deliberately stamped here, rather than only in
    ``deliver_owner_event``: relay and Presence Main-contact events register
    their durable outbox copy before the live/deferred delivery call. Mutate an
    existing ``progress_meta`` mapping in place so a caller that already owes
    this event keeps the exact same metadata on replay. Explicit event
    metadata wins over task-derived metadata; ordinary owner turns remain
    unlabelled.
    """
    from ouroboros.subagent_messages import initiator_meta

    meta = getattr(ctx, "task_metadata", {})
    meta = meta if isinstance(meta, dict) else {}
    evt.setdefault("task_id", str(getattr(ctx, "task_id", "") or ""))
    evt.setdefault("parent_task_id", str(meta.get("parent_task_id") or ""))
    evt.setdefault("root_task_id", str(meta.get("root_task_id") or ""))
    if (said and said == evt.get(_SHOWN_WORDS.get(str(evt.get("type")), "text"))
            and type(attempt := getattr(ctx, "authoring_attempt", None)) is int):
        evt["reply_attempt"] = attempt

    progress_meta = evt.get("progress_meta") if isinstance(evt.get("progress_meta"), dict) else {}
    explicit = str(evt.get("initiator") or progress_meta.get("initiator") or "").strip()
    derived = initiator_meta(meta).get("initiator", "")
    value = explicit or derived
    if value:
        # Keep an explicit event value authoritative, while making the same
        # fact available to the send_message consumer and dialogue checkpoint.
        if not isinstance(evt.get("progress_meta"), dict):
            progress_meta = {}
            evt["progress_meta"] = progress_meta
        evt.setdefault("initiator", value)
        progress_meta.setdefault("initiator", value)
    return evt


def local_room_frame(evt: Dict[str, Any]) -> bool:
    """A send-family row for this work's own room: never a final, a Main notice or private contact."""
    kind = evt.get("type")
    return kind in _LOCAL_ROW_FRAMES or (kind == "send_message" and evt.get("system_type") == "proactive_message")


def _no_consumer(ctx: Any, evt: Dict[str, Any]) -> bool:
    """A local-room frame an unmoved inline turn would buffer for nobody (module docstring)."""
    from ouroboros.utils import in_worker_process

    meta = getattr(ctx, "task_metadata", None)
    if not (isinstance(meta, dict) and meta.get("presence_event_identity") and local_room_frame(evt)):
        return False
    if in_worker_process():
        return False  # a carrier's turn: its runner's sink (or the saved turn's drain) takes it
    from supervisor.workers import get_event_q

    try:
        get_event_q(create=False)
    except RuntimeError:
        return True
    return False


def _delivery_chat(root: Any, evt: Dict[str, Any]) -> Any:
    """Resolve once with unreadable lineage preserved, never as proof of no Project."""
    from ouroboros.projects_registry import RoomResolver

    return RoomResolver(root, strict=True)(evt.get("task_id"), evt.get("parent_task_id"),
                                           evt.get("root_task_id")) or evt.get("chat_id")


def deliver_owner_event(ctx: Any, evt: Dict[str, Any], *, retain_dialogue: bool = True,
                        reply_revision: int | None = None) -> str:
    """Deliver an owner-directed chat event live, or buffer it. Returns ``"live"``,
    ``"deferred"``, ``UNDELIVERED`` or ``UNSUPPORTED_PEER``; receipts keep the distinction.

    Lineage is stamped for every task frame (``stamp_lineage``) so the supervisor
    can resolve project binding for live deliveries exactly as it does for the
    end-of-task drain.
    """
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID, is_a2a_chat_id
    from ouroboros.dialogue_provenance import presence_caller_binding
    from ouroboros.dialogue_store import OWNER_ROOMS

    def _record_main_delivery(mode: str) -> None:
        if is_a2a_chat_id(evt.get("chat_id")):
            return
        from ouroboros.projects_registry import project_thread_name
        from ouroboros.tool_access import canonical_data_root

        kind = evt.get("type")
        owner_visible_kind = kind in (*_LOCAL_ROW_FRAMES, "send_message", "send_quiz")
        try:
            if kind == "send_quiz" and evt.get("presence_contact"):
                chat = evt.get("chat_id")
                project_name = (None if chat == WEB_UI_CHAT_ID or is_a2a_chat_id(chat)
                                else project_thread_name(canonical_data_root(ctx), chat))
            else:
                chat, project_name = _resolved_room(ctx, evt)
        except Exception:
            if owner_visible_kind:
                ctx._main_message_sent_latest = False
            return
        if not owner_visible_kind:
            return
        in_main = project_name is None and type(chat) is int and (
            chat == WEB_UI_CHAT_ID
            or (OWNER_ROOMS[0] <= chat <= OWNER_ROOMS[1] and presence_caller_binding(ctx) is None)
        )
        if in_main:
            ctx._main_message_sent = True
            if mode != "live":
                ctx._main_message_sent_latest = False
            elif kind == "send_message":
                ctx._main_message_sent_latest = True
        elif project_name is not None or lands_with_my_human(ctx, evt):
            ctx._main_message_sent_latest = False

    def _accepted(mode: str) -> str:
        if not is_a2a_chat_id(evt.get("chat_id")):
            ctx._owner_message_sent = True
        _record_main_delivery(mode)
        if retain_dialogue:
            _retain_dialogue(ctx, evt, mode, reply_end=reply_end)
        if (sources and explicit_reply) or (ordinary_answer and mode == "live"):
            _record_attachment_answer(usage, ctx, sources, live=mode == "live", whole=ordinary_answer and not keyed_pending)
        return mode

    def _deferred() -> str:
        ctx.pending_events.append(_answering(ctx, evt, reply_end))  # stored when drained: a witness only once saved
        return _accepted("deferred")

    def _buffered() -> str:
        return UNDELIVERED if _no_consumer(ctx, evt) else _deferred()

    stamp_lineage(ctx, evt)
    reply_end = _live_reply_end(ctx, evt, reply_revision) if retain_dialogue else None
    usage = getattr(ctx, "_accumulated_usage", None)
    meta = evt["progress_meta"] if isinstance(evt.get("progress_meta"), dict) else {}
    explicit_reply = evt.get("system_type") == "relay_reply" and bool(meta.get("answers_owner_rows"))
    ordinary_answer = (type(reply_end) is int and reply_end > 0 and evt.get("system_type") == "proactive_message"
                       and not meta.get("about_work_task_id") and presence_caller_binding(ctx) is None)
    keyed_pending = ordinary_answer and any(relay.get("work_reply") is True
                                           for relay in (getattr(ctx, "_open_relays", None) or {}).values())
    sources = set()
    if explicit_reply and meta.get("attachment_access"):
        sources.update(meta.get("answers_owner_rows") or ())  # frozen before outbox registration
    elif ordinary_answer:
        sources = _answer_sources(ctx, usage, evt, end=reply_end)
        if access := _attachment_meta(ctx, usage, getattr(ctx, "_execution_trace", None), sources):
            evt["progress_meta"] = {**meta, **access}
        else:
            sources.clear()
    if is_a2a_chat_id(evt.get("chat_id")):
        if evt.get("type") in _LOCAL_ROW_FRAMES:
            from ouroboros.tool_access import canonical_data_root

            try:
                if is_a2a_chat_id(_delivery_chat(canonical_data_root(ctx), evt)):
                    return UNSUPPORTED_PEER
            except Exception:
                log.debug("peer delivery destination unread; retaining deferred frame", exc_info=True)
        return _deferred()
    if getattr(ctx, _STICKY_ATTR, False):
        return _buffered()
    event_queue = getattr(ctx, "event_queue", None)
    if event_queue is None:
        return _buffered()
    try:
        event_queue.put_nowait(_answering(ctx, evt, reply_end))
    except Exception:
        try:
            setattr(ctx, _STICKY_ATTR, True)
        except Exception:
            pass
        return _buffered()
    return _accepted("live")



_AUDIENCE_UNREAD = "audience_unread"  # ``_live_reply_end``: the sender could not read where this text lands


def _live_reply_end(ctx: Any, evt: Dict[str, Any], reply_revision: int | None) -> int | str | None:
    """How many of my human's rows (``loop_messages._owner_rows``) this text answers if it goes live, the one rule of
    ``loop_messages.owner_reply_owed`` (``_retain_dialogue`` moves ``_owner_reply_revision`` to it): an Ouroboros
    ``send_message`` with words that lands where my human reads it (never the hidden task record, a peer or a place's
    own room); a private Main contact answers only its frozen ``reply_revision``. None: it answers no row;
    ``_AUDIENCE_UNREAD``: the room could not be read, so which rows it answers is unknown."""
    from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
    from ouroboros.dialogue_provenance import presence_caller_binding, row_class
    from ouroboros.loop_messages import owner_input_revision

    if (evt.get("type") != "send_message" or evt.get("is_progress") or evt.get("text") in (None, "")
            or not isinstance(getattr(ctx, "messages", None), list) or is_a2a_chat_id(evt.get("chat_id"))):
        return None
    if evt.get("system_type") == "relay_reply" and (evt.get("progress_meta") or {}).get("answers_owner_rows"):
        return None  # the keyed answer names its one Reply, never a prefix of unrelated owner input
    meta = getattr(ctx, "task_metadata", {}) or {}
    attribution = row_class({**evt, "direction": "system" if evt.get("role") == "system" else "out",
                             "delegation_role": "subagent" if evt.get("parent_task_id") else meta.get(
                                 "delegation_role", "root")})
    if attribution["lane"] != 1 or attribution["author"]["kind"] != "ouroboros":
        return None
    private = evt.get("presence_contact") or (evt.get("progress_meta") or {}).get("presence_contact")
    if not (private and presence_caller_binding(ctx) is not None):
        lands = _audience(ctx, evt)
        if lands is None:
            return _AUDIENCE_UNREAD  # a busy store at the sender: the receiver may still save this text in the room
        if not lands:
            return None
    current = int(getattr(ctx, "_owner_reply_revision", None) or 0)
    if not private:
        return owner_input_revision(ctx)
    return None if reply_revision is None else max(reply_revision, current)


def _answering(ctx: Any, evt: Dict[str, Any], reply_end: int | str | None) -> Dict[str, Any]:
    """The copy of a text to my human that names, as ``answers_owner_rows``, the addresses of the rows it answers
    (``_live_reply_end``; ``[]`` for none; ``None`` when the sender could not read the room, so which rows it answers
    is unknown and no later absence reads as decisive). Its saved row, wherever it went (live or drained later), is
    the one witness the settlement of words a turn left unanswered reads (``unanswered_owner_mail``); a copy never
    saved answers nothing there, though ``owner_reply_owed`` counts only a live one. Other frames go as they are."""
    if evt.get("type") != "send_message" or evt.get("is_progress"):
        return evt
    from ouroboros.chat_chain import format_address
    from ouroboros.loop_messages import _owner_rows

    meta = evt.get("progress_meta") if isinstance(evt.get("progress_meta"), dict) else {}
    if "answers_owner_rows" in meta:
        return evt  # the exact Reply's source was frozen before outbox registration
    start = int(getattr(ctx, "_owner_reply_revision", None) or 0)
    rows: list | None = None if reply_end == _AUDIENCE_UNREAD else []
    owed = _owner_rows(ctx)[start:reply_end] if isinstance(reply_end, int) else ()
    for row in owed:
        try:
            rows.append(format_address(row))
        except (KeyError, TypeError, ValueError):
            continue  # a row the host holds no chat row for has no address to answer
    return {**evt, "progress_meta": {**meta, "answers_owner_rows": rows}}


def _attachment_meta(ctx, usage, trace, sources, *, task=None, **answer) -> dict:
    from ouroboros.attachment_access import answer_meta
    from ouroboros.dialogue_provenance import presence_caller_binding

    if not sources or presence_caller_binding(ctx) is not None:
        return {}
    return answer_meta(task, usage, trace, ctx, source_matches=sources.__contains__, **answer)


def work_reply_attachment_meta(ctx, relay: dict) -> dict:
    """Freeze a keyed answer's one source and its public receipt before creating the outbox debt. A forced wrap-up
    writes its keyed answers itself, beside a retained final too, so they name what its own request carried."""
    if relay.get("work_reply") is not True:
        return {}
    from ouroboros.attachment_access import KEY

    address = relay["source"]["address"]  # already resolved in the sender, in the Reply's own room
    usage = getattr(ctx, "_accumulated_usage", None)
    if isinstance(own := getattr(ctx, "_forced_attachment_access", None), dict):
        usage = {**(usage or {}), KEY: own}
    return {"answers_owner_rows": [address], **_attachment_meta(
        ctx, usage, getattr(ctx, "_execution_trace", None), {address})}


def _answer_sources(ctx, usage, evt, *, end=None) -> set[str]:
    """Unshown file receipts of this room's answer. A keyed Reply has its own delivery instead."""
    from ouroboros.attachment_access import KEY
    from ouroboros.chat_chain import format_address
    from ouroboros.loop_messages import _owner_rows

    state = (usage or {}).get(KEY) or {}
    if not state.get("files") and not getattr(ctx, "_attachment_files", None):
        return set()
    if (evt.get("progress_meta") or {}).get("about_work_task_id"):
        return set()
    try:
        room, project_name = _resolved_room(ctx, evt)
    except Exception:
        return set()  # no witness to join a staged file to this audience
    if not _is_owner_audience(ctx, room, project_name):
        return set()
    excluded = set(state.get("reported_sources") or ()) | set(getattr(ctx, "_answered_reply_rows", None) or ())
    excluded.update(relay["source"]["address"] for relay in (getattr(ctx, "_open_relays", None) or {}).values()
                    if relay.get("work_reply") is True and (relay.get("source") or {}).get("address"))
    sources = {"opening"}  # attached to the admitted work itself, and moves with it
    for row in _owner_rows(ctx)[:end]:
        if str(row.get("chat_id")) == str(room):
            try:
                sources.add(format_address(row))
            except (KeyError, TypeError, ValueError):
                pass  # no producer identity to join an attachment to this answer
    return sources - excluded


def stamp_final_attachment_receipt(task, usage, trace, ctx, event) -> None:
    """The ordinary model final's single receipt, frozen for both its outbox and its result fallback: what the request
    that wrote these words received, kept by the answer the loop released (``delivery_facts.release_candidate``)."""
    if event.get("terminal_origin") != "model_final":
        return
    from ouroboros.terminal_outbox import attachment_answer_record

    if access := _attachment_meta(ctx, usage, trace, _answer_sources(ctx, usage, event), task=task,
                                  receipt=getattr(ctx, "_answer_file_receipt", None)):
        event.setdefault("progress_meta", {}).update(access)
        usage["_terminal_attachment_access"] = attachment_answer_record(event)


def _record_attachment_answer(usage, ctx, sources: set[str], *, live: bool, whole: bool) -> None:
    """This live answer (or a keyed Reply's already owed answer) owns the shown copy. Only live advances media."""
    from ouroboros.attachment_access import KEY, answered_occurrences
    from ouroboros.tools.vision_media import mark_media_answered

    if not isinstance(usage, dict):
        return
    occurrences = set()
    if sources:
        state = usage.setdefault(KEY, {})
        files = [*(state.get("files") or {}).values(), *(getattr(ctx, "_attachment_files", None) or {}).values()]
        matching = [fact for fact in files if (fact.get("source") or fact.get("message")) in sources]
        matched = {fact.get("source") or fact.get("message") for fact in matching}
        state["reported_sources"] = sorted(set(state.get("reported_sources") or ()) | matched)
        occurrences = answered_occurrences(usage, matching)
    if live and (whole or occurrences):
        mark_media_answered(usage, occurrences=None if whole else occurrences)


def _resolved_room(ctx: Any, evt: Dict[str, Any]) -> tuple[Any, Any]:
    """``(chat, Project name or None)`` the supervisor will pick for a stamped frame; a peer has no Project.

    A place room shares the Project id range, so the registry decides, never the number. Unreadable sources raise.
    """
    from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
    from ouroboros.project_dialogue import ROOM_FIXED_ROW_TYPES
    from ouroboros.projects_registry import project_thread_name
    from ouroboros.tool_access import canonical_data_root

    root = canonical_data_root(ctx)
    chat = evt.get("chat_id") if evt.get("system_type") in ROOM_FIXED_ROW_TYPES else _delivery_chat(root, evt)
    return chat, (None if is_a2a_chat_id(chat) else project_thread_name(root, chat))


def _audience(ctx: Any, evt: Dict[str, Any]) -> bool | None:
    """Whether a frame lands in a conversation its human reads, as ``delivery_audience`` names them: a Project room;
    Main; or, for a run with no place binding, any other room number in the range of the rooms my human reads
    (``dialogue_store.OWNER_ROOMS``: an owner transport chat such as a bridge's), so never the hidden task record,
    a peer chat or a correspondent's place room. A place's local room is not one; a destination that is no room
    number answers False; an unreadable one answers None."""
    try:
        chat, name = _resolved_room(ctx, evt)
    except Exception:
        log.debug("delivery room unread for task %s", evt.get("task_id"), exc_info=True)
        return None
    return _is_owner_audience(ctx, chat, name)


def _is_owner_audience(ctx, chat, name) -> bool:
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.dialogue_provenance import presence_caller_binding
    from ouroboros.dialogue_store import OWNER_ROOMS

    return name is not None or type(chat) is int and (chat == WEB_UI_CHAT_ID or (
        OWNER_ROOMS[0] <= chat <= OWNER_ROOMS[1] and presence_caller_binding(ctx) is None))


def lands_with_my_human(ctx: Any, evt: Dict[str, Any]) -> bool:
    """``_audience``, unreadable read as False: whether the frame lands where its human reads."""
    return _audience(ctx, evt) is True


def delivery_audience(ctx: Any, evt: Dict[str, Any]) -> tuple[str, bool]:
    """``(room, place_bound)`` for a stamped frame, by the supervisor's own rule (``_resolved_room``).

    ``room`` is empty for an ordinary owner room.
    """
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID, WEB_UI_CHAT_ID, is_a2a_chat_id
    from ouroboros.dialogue_provenance import presence_caller_binding

    place_bound = presence_caller_binding(ctx) is not None
    try:
        chat, name = _resolved_room(ctx, evt)
    except Exception:
        log.debug("delivery audience unread for task %s", evt.get("task_id"), exc_info=True)
        return "a local room (exact destination unavailable)", place_bound
    if is_a2a_chat_id(chat):
        return "the peer conversation", False
    if name is not None:
        return f'Project room "{_label(name)}"', place_bound
    if chat == HIDDEN_CHAT_ID:
        return "the hidden task record (not an owner-visible chat)", place_bound
    if not place_bound or chat == WEB_UI_CHAT_ID:
        return "", place_bound
    meta = getattr(ctx, "task_metadata", None)
    presence = meta.get("presence") if isinstance(meta, dict) else None
    presence = presence if isinstance(presence, dict) else {}
    place = presence.get("place") if isinstance(presence.get("place"), dict) else {}
    label = _label(place.get("label") or place.get("provider") or presence.get("place_id"))
    return (f'the local room of place "{label}"' if label else "this place's local room"), True


def _label(value: Any) -> str:
    return " ".join(str(value or "").split())[:80]


def named_delivery_receipt(ctx: Any, evt: Dict[str, Any], mode: str, noun: str, material: Any = ()) -> str:
    """The frame's actual local destination and queue acceptance, never proof of display; a frame carrying produced
    ``material`` (``shown_material``) adds the host's record of that show (``show_record``), and an accepted file
    with a stored copy ends with that copy's link (``_stored_file_link``)."""
    receipt = _named_receipt(ctx, evt, mode, noun)
    try:
        show = show_record(ctx, mode, material)
    except Exception:
        log.debug("Optional show record unavailable for task %s", evt.get("task_id"), exc_info=True)
        show = ""
    link = _stored_file_link(evt) if mode in ("live", "deferred") else ""
    return "\n".join(part for part in (receipt, show, link) if part)


def _stored_file_link(evt: Dict[str, Any]) -> str:
    """A Markdown link to the frame's stored copy at the exact address the frame carries (the chat opens it in any
    room); empty for a frame without a stored copy. Its label is the file's name when chat markup reads that name as
    plain words, else ``Download``: a bracket or backslash could end the label or open math, and a few other marks
    would format it."""
    url = str(evt.get("download_url") or "")
    if not (url and evt.get("file_ref")):
        return ""
    name = str(evt.get("filename") or "")
    plain = name == path_for_prose(name) and not any(mark in name for mark in "[]\\`*<>$")
    return f"Link to it, for a message read in the app: [{name if name and plain else 'Download'}]({url})"


def shown_material(name: Any, data: Any = None, *, b64: str = "") -> Dict[str, Any]:
    """One piece of produced material a send puts up: its name, sha256 and size, from its bytes or the base64 text
    its frame carries; empty when that text does not decode (no digest is named for bytes nobody can read)."""
    import base64
    import hashlib

    if data is None:
        try:
            data = base64.b64decode(b64)
        except ValueError:
            return {}
    return {"name": str(name), "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def show_record(ctx: Any, mode: str, material: Any) -> str:
    """The host's line for a send of produced material: what was accepted or queued for delivery, and which reviews
    on record name those exact bytes (``_reviews_naming``), a negative stated in the scope it was read in: this task's
    own records, never a helper's. A fact on the existing receipt, never a gate: nothing waits or is refused, and
    every review mode stays as it is. No line for a frame that carries no material or did not go out, nor when task
    review is Off (no result review runs there to name anything). A card can defer resolving its material until
    those checks pass. Its unresolved media is separate from reviews of the bytes it could resolve."""
    if not material or mode not in ("live", "deferred"):
        return ""
    from ouroboros.config import get_task_review_mode

    if get_task_review_mode() == "off":
        return ""
    if callable(material):
        try:
            material = material()
        except Exception:
            log.debug("Card media unreadable for task %s", getattr(ctx, "task_id", ""), exc_info=True)
            material = ({"bytes_unknown": True},)
    pieces = [item for item in material or () if isinstance(item, dict)]
    unresolved = any(item.get("bytes_unknown") for item in pieces)
    items = [item for item in pieces if item.get("sha256")]
    if not items:
        return "Host fact: card media bytes: unknown." if unresolved else ""
    named = [(path_for_prose(str(item.get("name") or "")), str(item["sha256"]), item.get("size")) for item in items]
    found = _reviews_naming(ctx, {digest: name for name, digest, _size in named})
    shown = "; ".join(f"{name}, sha256 {digest[:12]}, {size} B" for name, digest, size in named)
    reviews = "unknown" if found is None else "; ".join(found) or "none in this task's own records"
    return (f"Host fact: {'accepted' if mode == 'live' else 'queued'} for delivery: {shown}. "
            f"Reviews on record naming these bytes: {reviews}." + (" Other card media bytes: unknown." if unresolved else ""))


def _reviews_naming(ctx: Any, digests: Dict[str, str]) -> Any:
    """Records of this task that name any of ``digests`` (sha256 -> name), read only: its own result reviews
    (``review_history.task_rows``; a helper's records are its own), whose retained subject lists each produced file by
    sha256 (``result_material.answer_text``), and its plan asks, which keep each attachment's sha256. ``None``
    (unknown) when this task or any of its records could not be read, and on a miss beside a gap in the index."""
    from ouroboros.plan_record import load_plan_record
    from ouroboros.review_history import task_rows
    from ouroboros.review_ledger import ledger_root
    from ouroboros.tools.review_result import _retained_subject_text

    task_id = str(getattr(ctx, "task_id", "") or "")
    if not task_id:
        return None

    def naming(label: str, hashes: list) -> str:
        return label + (" for " + ", ".join(digests[digest] for digest in hashes) if len(digests) > 1 else "")

    found = []
    try:
        rows, gaps = task_rows(ledger_root(ctx), task_id, surface="result")
        for row in rows:
            text = _retained_subject_text(ctx, str((row.get("subject") or {}).get("diff_sha") or ""))
            if not text:
                return None
            if hashes := [digest for digest in digests if f"sha256 {digest}" in text]:
                aggregate = str((row.get("verdict") or {}).get("aggregate") or "")
                state = str(row.get("state") or "unknown") + (f", {aggregate}" if row.get("state") == "settled"
                                                               and aggregate else "")
                found.append(naming(f"result review {row.get('record_id')} ({state})", hashes))
        record = load_plan_record(getattr(ctx, "budget_drive_root", None) or ctx.drive_root, task_id)
        for ask in record.get("asks") or ():
            attached = {str(item.get("sha256") or "") for item in ask.get("attached") or () if isinstance(item, dict)}
            if hashes := [digest for digest in digests if digest in attached]:
                found.append(naming(f"plan ask {ask.get('ask_id')}", hashes))
    except Exception:
        log.debug("records naming shown bytes unreadable for task %s", task_id, exc_info=True)
        return None
    return found if found or not gaps else None


def _named_receipt(ctx: Any, evt: Dict[str, Any], mode: str, noun: str) -> str:
    if mode == UNSUPPORTED_PEER:
        return (f"⚠️ PEER_DELIVERY_UNSUPPORTED: {noun} not delivered: this peer conversation accepts text only. "
                "Nothing was queued; any stored file or card remains available in this task.")
    room, place_bound = delivery_audience(ctx, evt)
    if mode == UNDELIVERED:
        return (f"⚠️ LOCAL_ROOM_UNAVAILABLE: {noun} not delivered to {room or 'this local room'}: this turn has no "
                "delivery channel for it, and nothing was buffered. It never reached the place conversation either.")
    state = "accepted for delivery to" if mode == "live" else "queued for delivery to"
    if not room:
        return (f"OK: {noun} accepted for delivery to owner chat." if mode == "live"
                else f"OK: {noun} queued for delivery to owner.")
    if not place_bound:
        return f"OK: {noun} {state} {room}."
    from ouroboros.place_reply import final_followed, final_is_speech

    # The forced final's and the context's fact: a connector's door makes the final a record (owner 21.11, 1A), and
    # a root the place's turn handed off speaks only if its connector follows that work.
    metadata = getattr(ctx, "task_metadata", None)
    path = ("Your final answer has a route there (place state and Safety still apply); a connector tool sends "
            "separately." if final_followed(metadata) else
            "If a connector follows this work, your final answer has a route there (place state and Safety still "
            "apply); otherwise only a connector tool reaches it." if final_is_speech(metadata)
            else "From this run only a connector tool reaches it.")
    return f"OK: {noun} {state} {room} (Ouroboros side, not the place conversation). {path}"


def publish_delivery_receipt(ctx: Any, evt: Dict[str, Any], mode: str, noun: str, material: Any = ()) -> str:
    """The send family's one acceptance receipt in every room."""
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    text = named_delivery_receipt(ctx, evt, mode, noun, material)
    if mode in (UNDELIVERED, UNSUPPORTED_PEER):
        return _publish_tool_result(ctx, ToolResult(status="unavailable", code="CAPABILITY_UNAVAILABLE", text=text))
    return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=text))
