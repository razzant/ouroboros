"""Named ingress acceptance: one canonical inbound row per message id, its dispatch an obligation.

The owner of a named owner/skill message's acceptance (ARCHITECTURE §4.1 "WebSocket chat", §12
"Operation correlation"). The accepted row, its receipt and the dispatch it owes are ONE
transaction in ``state/dialog.sqlite`` (``dialogue_store.append``): the row lands with the
obligation ``pending``, ``claim_dispatch`` is the durable "entered" mark taken by exactly one
caller -- the acceptor, a same-id retry, or ``recover_pending_dispatches`` after a crash -- and
``complete_dispatch`` records the handoff's return. A same-id redelivery rejoins the accepted row
when its words and ordered attachment content match and is refused otherwise; it dispatches only
by taking a dispatch still owed (a crash between the commit and the handoff), never by guessing.
``_INGRESS_LOCK`` serializes check -> row -> dispatch inside one process; the store's UNIQUE index
settles the race between processes. Which row an id names is the store's answer
(``dialogue_store.accepted_row``): while the chat archive is still importing, a miss is checked
in the segments not yet imported, so unknown is never "new". ``supervisor.message_bus``
re-exports the public names; its ``DATA_DIR`` and ``accept_chat`` are read at call time.

Dispatch facts are durable now, so an ended process's row keeps its state: ``pending`` means
the handoff never happened (the recovery or a retry performs it once), ``dispatched`` means it
began and its outcome is ambiguous (never replayed), ``completed`` that it returned. The old
"undispatched" proof (a write that raised after landing) cannot exist: the write is atomic.
"""

from __future__ import annotations

import functools
import logging
import threading
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros import dialogue_retry, dialogue_store, host_notice
from ouroboros.chat_uploads import attachment_placeholder, attachment_views, local_message_words, same_message, stored_refs
from ouroboros.dialogue_provenance import agent_note_text, author_words, declared_author
from ouroboros.owner_commands import read_command
from ouroboros.store import StoreBusy, StoreError, StoreMigrating, acquisition_budget
from ouroboros.subagent_messages import CARD_ROW_PLACEMENTS, SUBAGENT_MESSAGE_FIELDS
from ouroboros.utils import read_json_dict, utc_now_iso

log = logging.getLogger(__name__)

_INGRESS_LOCK = threading.Lock()
LATE_RESULT_DISPATCHER = "late_result"
AGENT_NOTE_DISPATCHER = "agent_note"
_PROGRAM_DISPATCHERS = frozenset({AGENT_NOTE_DISPATCHER, LATE_RESULT_DISPATCHER})
# What a note's row keeps beside its words and recorded author. Its sender's own declarations, which a same-id retry
# must repeat exactly: the return address, and the digest of a label supplied in another spelling than the recorded one
# (a row without it says the label was supplied as recorded). Then the host's routing, never compared.
_NOTE_DECLARED = ("agent_note_origin", "agent_note_label_sha256")
_NOTE_FIELDS = (*_NOTE_DECLARED, "agent_note_routing")
# The dispatchers an obligation can name: replayable from the recorded input and the stored row.
_DISPATCHERS: Dict[str, Callable[..., Any]] = {}


class NotAccepted(RuntimeError):
    """This attempt was refused before it wrote anything: tried again, the same delivery is decided afresh.
    Raised only where this attempt's acceptance is known not to have begun (it says nothing of earlier
    attempts under the same id); its cause says why."""


class AcceptedIngressRow(dict):
    """A canonical row lent to the local bridge after the host takes its dispatch, never a wire field."""

    def __init__(self, root, row):
        super().__init__(row)
        self.root = Path(root).resolve()


def _bus_dispatch(bridge: Any, text: str, **message: Any) -> None:
    bridge.enqueue_local_message(text, **message)


def _dispatchers() -> Dict[str, Callable[..., Any]]:
    if not _DISPATCHERS:
        from ouroboros.server_control import dispatch_accepted_restart

        _DISPATCHERS.update({"bus": _bus_dispatch, "accepted_restart": dispatch_accepted_restart,
                             **dict.fromkeys(_PROGRAM_DISPATCHERS, _bus_dispatch)})
    return _DISPATCHERS


def dispatcher_name(dispatch: Any) -> Optional[str]:
    """The name an obligation records for ``dispatch``: the bus (``None``), the host's accepted
    Restart dispatcher, or ``None`` for a caller's own callback (dispatched now, never replayed)."""
    if dispatch is None:
        return "bus"
    target = dispatch.func if isinstance(dispatch, functools.partial) else dispatch
    return next((name for name, known in _dispatchers().items()
                 if known is target and name != "bus" and name not in _PROGRAM_DISPATCHERS), None)


def obligation(name: Optional[str], text: str, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The recorded input of a replayable dispatch (bytes ride as the base64 text they already are)."""
    if name is None:
        return None
    return {"dispatcher": name, "text": text,
            "message": {key: value for key, value in message.items() if key not in ("accepted_source_ref", "accepted_source_row")}}


def _root(drive_root: Any = None) -> Optional[Path]:
    from supervisor import message_bus

    root = drive_root if drive_root is not None else message_bus.DATA_DIR
    return None if root is None else Path(root)


def _named(row: Dict[str, Any]) -> Tuple[Optional[int], str]:
    try:
        chat_id = int(row.get("chat_id")) if row.get("chat_id") not in (None, "") else None
    except (TypeError, ValueError):
        chat_id = None
    return chat_id, str(row.get("client_message_id") or "")


def _process() -> str:
    from ouroboros.process_custody import current_custody_session_id

    return current_custody_session_id()


def dispatch_facts(row: Dict[str, Any], drive_root: Any = None) -> Optional[Dict[str, Any]]:
    """The row's durable dispatch facts (``dialogue_store.dispatch_facts``): ``state``, the
    ``process`` that took it, its ``dispatcher``; ``None`` for a row that never owed one."""
    root = _root(drive_root)
    if root is None or not isinstance(row, dict):
        return None
    chat_id, client_message_id = _named(row)
    return dialogue_store.dispatch_facts(root, chat_id, client_message_id)


def _entered_here(facts: Optional[Dict[str, Any]]) -> bool:
    return bool(facts) and facts["state"] in ("dispatched", "completed") and facts["process"] == _process()


def dispatch_entered(row: dict, drive_root: Any = None) -> bool:
    """The handoff began in THIS process (whose queue holds it); another process's entry is
    unknown here, as it was before the store."""
    return _entered_here(dispatch_facts(row, drive_root))


def dispatch_completed(row: dict, drive_root: Any = None) -> bool:
    facts = dispatch_facts(row, drive_root)
    return _entered_here(facts) and facts["state"] == "completed"


def dispatch_taken_over_here(row: dict, drive_root: Any = None) -> bool:
    """THIS process took the row's dispatch after another process accepted it (a retry of an owed
    dispatch, or the recovery): the work is live here whatever session accepted the row."""
    facts = dispatch_facts(row, drive_root)
    return _entered_here(facts) and facts["process"] != str((row or {}).get("ingress_process") or "")


def dispatch_lost(row: dict, drive_root: Any = None) -> bool:
    """The row's dispatch began in a process that ended: its queue died with it. A row still
    ``pending`` is not lost (the recovery or a retry performs it); a legacy row without a dispatch
    fact is lost when the process that accepted it ended."""
    facts = dispatch_facts(row, drive_root)
    if facts is None:
        return bool((row or {}).get("ingress_process")) and not accepted_here(row)
    return facts["state"] in ("dispatched", "completed") and facts["process"] != _process()


def accepted_here(row: dict) -> bool:
    """True when THIS host process wrote that named acceptance row (``accept_chat`` stamps the process
    generation as ``ingress_process``). This proves acceptance only; the dispatch fact is the row's."""
    stamp = str((row or {}).get("ingress_process") or "")
    return bool(stamp) and stamp == _process()


def delivery_facts(row: dict, chat_id: int, *, drive_root=None) -> dict:
    """What the store knows of an accepted row's dispatch, as its echo and history row say it.

    History reads its admitted dialogue store, even before the message bus opens on that drive.

    ``ingress_pending``: the dispatch is still owed (the acceptor is between the commit and the
    handoff, or a crash left it: the recovery or a same-id retry performs it once), or this
    process accepted a row for its own dispatcher and has not entered it yet;
    ``ingress_dispatched``: the handoff began in THIS process. Nothing: a row that owes no bus
    dispatch, an imported one, an abandoned obligation, or a dispatch an ended process took
    (its outcome is unknown here, as before the store)."""
    facts = dispatch_facts({**(row or {}), "chat_id": chat_id}, drive_root)
    if facts is not None and (facts["state"] == "pending" or (facts["state"] == "none" and accepted_here(row))):
        return {"ingress_pending": True}
    if _entered_here(facts):
        return {"ingress_dispatched": True}
    return {}


def call_engine_fact(role: Any, system_type: Any, host_fact: Any) -> dict:
    """A call's opening row (system, ``call_open``, its own typed host fact) as its echo and history row name the
    engine and model: ``{"call_engine": {engine, model, vision}}``, so the call card says them in the reader's
    language. Nothing for any other row, an opening written before the fact carried them, or a malformed value."""
    if not (role == "system" and system_type == "call_open" and isinstance(host_fact, dict) and host_fact.get("kind") == "call_open"):
        return {}
    engine, model, vision = host_fact.get("engine"), host_fact.get("model"), host_fact.get("vision")
    if not isinstance(vision, bool) or not all(isinstance(name, str) and name.strip() for name in (engine, model)):
        return {}
    return {"call_engine": {"engine": engine, "model": model, "vision": vision}}


# --- a pressed control: the press is my human's, the command it composed is not -----------------

def ui_control_fact(raw: Any, *, pressed_at: str = "", command: str = "", owner_text: bool = True) -> Optional[Dict[str, str]]:
    """The producer's mark that a host-drawn control composed this command (``ui_control``), or None.

    Stamped only by the producer that composed the text (a Web button, a Telegram inline button), so typed
    chat and CLI commands keep being my human's words. ``name`` says which control; ``owner_text`` is what
    my human typed into it, exactly (an Evolution objective): the press and those words are theirs, the
    command around them is the host's, so they ride only a ``command`` the host executes, and only through a
    door that allows them (``owner_text=False``: a skill's control speaks for no one). A malformed mark raises
    ``ValueError``: a producer's bug is refused, never logged as typed words.
    """
    if raw is None:
        return None
    name = raw.get("name") if isinstance(raw, dict) else None
    text = raw.get("owner_text", "") if isinstance(raw, dict) else ""
    if not isinstance(name, str) or not name.strip() or len(name) > 64 or not isinstance(text, str):
        raise ValueError("ui_control must be {name: <control, at most 64 characters>, owner_text?: <string>}")
    if text.strip() and not owner_text:
        raise ValueError("ui_control.owner_text is not accepted here: a control's press carries no owner words")
    if text.strip() and not read_command(command).name:
        raise ValueError("ui_control.owner_text rides only a command the host executes")
    return {"name": name.strip(), **({"owner_text": text} if text.strip() else {}),
            **({"pressed_at": pressed_at} if pressed_at else {})}


# --- the canonical chat writers ----------------------------------------------------------------

def _chat_record(
    direction: str,
    chat_id: int,
    user_id: int,
    text: str,
    ts: Optional[str] = None,
    fmt: str = "",
    source: str = "",
    sender_label: str = "",
    sender_session_id: str = "",
    client_message_id: str = "",
    transport: Optional[Dict[str, Any]] = None,
    task_id: str = "",
    record_type: str = "",
    filename: str = "",
    mime: str = "",
    download_url: str = "",
    download_url_compat: str = "",
    caption: str = "",
    actions: Optional[List[Dict[str, str]]] = None,
    title: str = "",
    quiz: Optional[Dict[str, Any]] = None,
    card: Optional[Dict[str, Any]] = None,
    size_bytes: Optional[int] = None,
    client_surface: Optional[Dict[str, Any]] = None,
    message_meta: Optional[Dict[str, Any]] = None,
    drive_root=None,
    require_write: bool = False,
    room_echo: bool = False,
    reply_attempt: Optional[int] = None,  # the attempt that wrote an outgoing row's words, as its producer stamped it
    task_attempt: Optional[int] = None,  # the attempt whose answer an outgoing row is, as its producer stamped the frame
) -> Tuple[Any, Optional[dict]]:
    """``(root, the chat row as every reader expects it)``; ``(None, None)`` without a data root."""
    from supervisor import message_bus

    root = drive_root if drive_root is not None else message_bus.DATA_DIR
    if root:
        root = Path(root)
        meta = dict(message_meta or {})
        record = {
            "ts": ts or utc_now_iso(),
            "session_id": ((read_json_dict(root / "state" / "state.json") or {})
                           if drive_root is not None else message_bus.load_state()).get("session_id"),
            "direction": direction,
            "chat_id": chat_id,
            "user_id": user_id,
            "text": text,
            "format": fmt,
            "source": source,
            "sender_label": sender_label,
            "sender_session_id": sender_session_id,
            "client_message_id": client_message_id,
            "transport": dict(transport or {}),
            "task_id": str(task_id or ""),
            **({"dequeued_inject": True} if direction == "in" and meta.get("dequeued_inject") is True else {}),
        }
        author = declared_author(meta) if direction == "in" else {}
        if direction == "in":
            record["message_accepted_at"] = utc_now_iso()
        if direction == "in" and not author:  # a program's note does not express the owner's Swarm request
            from ouroboros.settings_integrity import effective_subagents_mode
            sent = meta.get("reply_to") if source == "skill:telegram" else None
            room = sent.get("telegram_room_chat_id") if isinstance(sent, dict) else None  # the turn's room, not this chat
            try:
                if effective_subagents_mode(task={"chat_id": room if type(room) is int and room > 0 else chat_id},
                                            drive_root=root) == "swarm":
                    record["subagents_mode"] = "swarm"
            except Exception:
                log.debug("Subagents label unavailable for the inbound row", exc_info=True)
        if direction == "in" and source == "web" and client_message_id and require_write:
            # The canonical append is the proof used by the live echo. Keep it
            # on that SAME row so history can replay the fact after a reload.
            record["ingress_accepted"] = True
            if room_echo:
                record["kind"] = "room_echo"
        if direction == "in" and client_message_id and require_write:  # a named acceptance: which process took it
            record["ingress_process"] = _process()  # message_ingress.accepted_here
        # Media rows (e.g. delivered documents) carry a variable ``type`` plus
        # lightweight metadata so /api/chat/history can rebuild the bubble on
        # reload WITHOUT persisting base64. ``type`` is set from a variable (not a
        # literal) so the frozen-contract AST parity scan does not treat this
        # persisted row as a DocumentOutbound WS envelope.
        if record_type:
            record["type"] = record_type
        if client_surface:
            # Per-message sending-surface provenance (Owner Surface Fact);
            # optional column, never a "type":"chat" literal (AST-scan hygiene).
            record["client_surface"] = dict(client_surface)
        # Speech rows persist only the compact identity required to route a
        # child final after progress retention/rotation has removed its cards.
        if direction != "in" and not client_message_id and meta.get("row_client_message_id"):
            record["client_message_id"] = str(meta["row_client_message_id"])  # an outgoing row saved under its own name
        if meta.get("role") == "system":
            record.update(role="system", system_type=str(meta.get("system_type") or ""))
        if notice := host_notice.stored(meta):  # a host notice's step and details (DESIGN principle 7)
            record["notice"] = notice
        if isinstance(meta.get("host_fact"), dict) and meta["host_fact"].get("kind") == "call_open":
            record["host_fact"] = dict(meta["host_fact"])
        if isinstance(meta.get("ui_control"), dict) and meta["ui_control"].get("name"):
            # The control my human typed these words into (``ui_control_fact``): a fact about the message.
            record["ui_control"] = {"name": str(meta["ui_control"]["name"])}
        if author:  # the host's own record (``recorded_author``)
            # Older bodies must see a host receipt, never these data as their owner's or system instructions.
            record.update(role="system", system_type="agent_note_received", text="Program message received.",
                          agent_note_text=text, **{key: meta[key] for key in _NOTE_FIELDS if meta.get(key)})
            record["declared_author"], record["sender_label"] = author, author_words(author)
            if meta.get("late_report_sha256"):
                record["late_report_sha256"] = meta["late_report_sha256"]
            if letter_id := meta.get("late_report_id"):
                record["late_report_id"] = letter_id
                record["sender_label"] += f" · Letter {letter_id}"
        if isinstance(meta.get("execution_transport"), dict):
            record["execution_transport"] = dict(meta["execution_transport"])
        if direction == "in":  # the acceptance's choices, not the dispatcher’s current settings
            for key in ("new_work", "_attachment_route"):
                if isinstance(meta.get(key), dict):
                    record[key] = dict(meta[key])
        if direction == "out" and meta.get("logical_room_chat_id") == 1:
            record["logical_room_chat_id"] = 1
        if direction == "out" and record_type != "relay_entry" and record.get("role") != "system":  # host words: neither
            if type(reply_attempt) is int and reply_attempt >= 0:
                record["reply_attempt"] = reply_attempt  # a first attempt's is 0 (``ToolContext.authoring_attempt``)
            if type(task_attempt) is int and task_attempt >= 0:  # its own ending's attempt (``recorded_attempt``)
                record["task_attempt"] = task_attempt
            if meta.get("terminal_origin"):  # a child's own final (``events_chat_delivery``), whatever ends it later
                record["terminal_origin"] = str(meta["terminal_origin"])
        if direction == "out" and task_id and record_type != "relay_entry" and "reply_to" not in meta:
            from ouroboros.chat_references import origin_reply
            meta["reply_to"] = origin_reply(root, task_id, meta, chat_id=chat_id, display_row={**meta, **record, "quiz": quiz})
            meta["origin_reply"] = True
        if meta.get("origin_reply") and meta.get("reply_to"):
            record["origin_reply"] = True
        from ouroboros.chat_references import stored_reply
        for key in ("reply_to", "relay"):
            if isinstance(meta.get(key), dict) and meta[key]:
                record[key] = stored_reply(meta[key]) if key == "reply_to" else dict(meta[key])  # no captured source
        if meta.get("reply_to_relay"):
            record["reply_to_relay"] = str(meta["reply_to_relay"])
        if direction == "out" and isinstance(meta.get("answers_owner_rows"), list):
            record["answers_owner_rows"] = [str(address) for address in meta["answers_owner_rows"]]
        from ouroboros.attachment_access_rows import stored as stored_access
        authored_answer = (direction == "out" and record.get("role") != "system") or (
            direction == "system" and record_type == "project_completion_summary" and bool(meta.get("completion_answer")))
        if authored_answer and (access := stored_access(meta.get("attachment_access"))):
            record["attachment_access"] = access  # what the answering model received of each owner file
        if (direction == "out" or direction == "system" and record_type in ("restart_notice", "model_capability_notice")) and isinstance(
                meta.get("about_work_task_id"), str) and meta["about_work_task_id"]:
            record["about_work_task_id"] = meta["about_work_task_id"]
        if isinstance(meta.get("presence_contact"), dict):
            record["presence_contact"] = dict(meta["presence_contact"])
        if meta.get("card_press"):
            from ouroboros.card_store import late_press_ref
            if press := late_press_ref(meta["card_press"]):
                record["card_press"] = press
        if meta.get("late_answer"):
            from ouroboros.owner_quiz import late_answer_ref
            accepted_answer = late_answer_ref(meta["late_answer"])
            if accepted_answer:
                record["late_answer"] = accepted_answer
        if meta.get("attachments"):  # owner attachments: server-measured refs, never paths or bytes
            record["attachments"] = stored_refs(meta["attachments"])
        if meta.get("text_placeholder") is True and text:  # the host wrote TEXT; the sender sent no words
            record["text_placeholder"] = True
        for key in SUBAGENT_MESSAGE_FIELDS:
            if key in meta:
                record[key] = meta[key]
        if "narration" in meta:
            record["narration"] = bool(meta["narration"])
        if record_type in ("project_started", "project_handoff", "project_completion_summary"):
            for key in ("project_id", "project_name", "task_name", "target_label", "status", "completion_answer", "completion_reason", "completion_notice", "handoff_id", "terminal_time", "outcome_axes", "wake_summary", "named_by_summary", "place_origin", "project_row_address"):
                if key in meta:
                    record[key] = meta[key]
        if meta.get("delivery_id"):
            record["delivery_id"] = str(meta["delivery_id"])
        if "task_terminal_status" in meta:
            record["task_terminal_status"] = str(meta.get("task_terminal_status") or "")
        # The turn's origin label (a consciousness wake-up) survives the row
        # like the terminal status: a final bubble is labelled on reload too.
        if meta.get("initiator"):
            record["initiator"] = str(meta.get("initiator") or "")
        if isinstance(meta.get("origin_message_ref"), dict):
            record["origin_message_ref"] = dict(meta["origin_message_ref"])
        # The host's placement fact for a task-keyed System row: the row belongs
        # to the task's card, not beside it. Only the two named placements are
        # persisted, and the row's stable identity rides with one of them or not
        # at all — a bare id without a placement names nothing on reload.
        if meta.get("card_row") in CARD_ROW_PLACEMENTS:
            record["card_row"] = str(meta["card_row"])
            card_row_id = str(meta.get("card_row_id") or "")
            if card_row_id and len(card_row_id) <= 200:
                record["card_row_id"] = card_row_id
                revision = meta.get("card_row_revision")
                if type(revision) is int and revision >= 0:
                    record["card_row_revision"] = revision
        if filename:
            record["filename"] = filename
        if mime:
            record["mime"] = mime
        if download_url:
            record["download_url"] = download_url
        if download_url_compat:
            # Second address for the same bytes, for desktop launchers whose
            # file bridge predates the task-artifact route.
            record["download_url_compat"] = download_url_compat
        if caption:
            record["caption"] = caption
        if actions:
            record["actions"] = [dict(action) for action in actions]
            record["title"] = str(title or "")
        if quiz:
            # Quiz rows persist the full card (no base64 anywhere) so history
            # replay rebuilds it with its lifecycle state.
            record["quiz"] = dict(quiz)
        if card:  # the identity only; the body stays in the card store (supervisor/card_delivery.py)
            record["card"] = dict(card)
        if size_bytes is not None:
            record["size_bytes"] = int(size_bytes)
        return root, record
    elif require_write:
        raise RuntimeError("canonical message acceptance requires a data root")
    return None, None


def reopen_for_owner_message(drive_root, row: dict) -> None:
    """A fresh local owner's row reopens its room; replay never undoes a later closure.

    The web door fixes user_id=1. The numeric guard excludes non-project addresses cheaply;
    registry membership remains authority. Failure preserves the already accepted message.
    """
    from ouroboros.contracts.chat_id_policy import is_project_chat_id

    if (row.get("direction") != "in" or row.get("source") != "web" or row.get("user_id") != 1 or declared_author(row)
            or not is_project_chat_id(row.get("chat_id"))):
        return
    from ouroboros.projects_registry import PROJECT_ACTIVE, list_reserved_projects, update_project

    try:
        address = row.get("chat_id")
        project = next((p for p in list_reserved_projects(drive_root, strict=True)
                        if p.get("lifecycle") == PROJECT_ACTIVE and p.get("chat_id") == address), None)
        if project and "closed" in project:
            update_project(drive_root, project["id"], closed=None)
    except Exception:
        log.warning("Accepted owner message could not reopen project room %s", row.get("chat_id"), exc_info=True)


def log_chat(direction: str, chat_id: int, user_id: int, text: str, *, feed: bool = False,
             require_write: bool = False, ensure_record_boundary: bool = False,
             before_append: Optional[Callable[[dict], None]] = None,
             on_stored: Optional[Callable[[dialogue_store.Receipt], None]] = None,
             on_held_rooms: Optional[Callable[[dict, list[int]], None]] = None, **fields: Any) -> Optional[dict]:
    """Store one chat row (``dialogue_store.append``): the stored row, or None on a best-effort
    failure; ``require_write`` raises instead. ``feed`` moves the room's revision in the same
    transaction (a standalone message the owner has not read). A named inbound row is a named
    acceptance. Outgoing cards deduplicate against a press's on-demand repair. ``before_append``
    sees the built row outside the transaction; ``on_held_rooms`` sees confirmed placement only.
    ``ensure_record_boundary`` belongs to the retired chain writer."""
    root, record = _chat_record(direction, chat_id, user_id, text, require_write=require_write, **fields)
    if record is None:
        return None
    if before_append:
        before_append(record)
    try:
        shown = _shown_elsewhere(root, record, feed)
        receipt = (dialogue_store.append(root, "chat", record, feed=feed, idempotent=direction != "in", **shown)
                   if require_write else dialogue_store.append_quietly(root, "chat", record, feed=feed,
                       idempotent=direction == "out" and record.get("type") == "card", **shown))
    except (StoreError, OSError, ValueError) as exc:
        if require_write:
            raise RuntimeError("canonical message acceptance could not be persisted") from exc
        log.warning("chat row not stored in %s", root, exc_info=True)
        return None
    if receipt is None:
        if on_held_rooms and shown.get("shown_in"):
            on_held_rooms(record, shown["shown_in"])
        return None
    from ouroboros.notice_receipts import record as record_notice_receipt
    record_notice_receipt(root, record)  # idempotent: a duplicate also repairs a receipt its first write lost
    if not receipt.duplicate:
        reopen_for_owner_message(root, receipt.row)
    if on_stored:
        on_stored(receipt)
    return receipt.row


def _shown_elsewhere(root: Any, record: dict, feed: bool) -> Dict[str, Any]:
    """The append facts of a row some Project also shows (``room_appearances.write_facts``): its
    derived index keys, those rooms (a message dates them too) and, for work speech and private
    Presence contact (a question too), the revision stamp and the other rooms it feeds, so one
    message is unread where it is shown."""
    from ouroboros.presence_owner_contact import private_main_row
    from ouroboros.project_dialogue import WORK_SPEECH_ELSEWHERE_TYPES
    from ouroboros.room_appearances import write_facts

    keys, shown = write_facts(root, record)
    speech = record.get("type") in WORK_SPEECH_ELSEWHERE_TYPES or private_main_row(record)
    return {"appearances": keys, **({"shown_in": shown} if shown else {}),
            **({"room_revisions": True, "also_feed": shown} if speech and feed else {})}


def accept_chat(chat_id: int, user_id: int, text: str, *, dispatch: Optional[Dict[str, Any]] = None,
                **fields: Any) -> "dialogue_store.Receipt":
    """A named acceptance's canonical write: the inbound row, its dedup, the room and the dispatch
    obligation in ONE transaction, answered with the store's receipt (``duplicate`` when an
    earlier delivery's row answered). A busy store that proves nothing landed is ``NotAccepted``:
    the same delivery can come again. Any other store failure is a plain ``RuntimeError``."""
    root, record = _chat_record("in", chat_id, user_id, text, require_write=True, **fields)
    try:
        receipt = dialogue_store.append(root, "chat", record, dispatch=dispatch, **_shown_elsewhere(root, record, False))
    except (StoreError, OSError, ValueError) as exc:
        if isinstance(exc, (StoreBusy, StoreMigrating)) and getattr(exc, "rollback_confirmed", False) is True:
            raise NotAccepted("the store was busy before this attempt was accepted") from exc
        raise RuntimeError("canonical message acceptance could not be persisted") from exc
    if not receipt.duplicate:
        from ouroboros.notice_receipts import record as record_notice_receipt
        record_notice_receipt(root, record)
        reopen_for_owner_message(root, receipt.row)
    return receipt


# --- which accepted row an id already names --------------------------------------------------

def accepted_chat_message(drive_root, chat_id: int, client_message_id: str) -> Optional[dict]:
    """The named inbound row ``(chat_id, client_message_id)`` already names (the newest; the answer
    a full scan of the retained chain gave). A store that cannot answer raises typed
    (``store.StoreError``), never None."""
    found = dialogue_store.accepted_row(Path(drive_root), chat_id, client_message_id)
    return None if found is None else dict(found.row)


class ClientMessageIdConflict(ValueError):
    """A submission id already belongs to different accepted input."""


from ouroboros.composer_cognition import ModelChoiceChanged, new_work_choice, accepted_web_choices  # noqa: E402,F401


def rejoin_or_refuse(root, row: dict, source: str, logged: str, refs: Any, reply: Optional[dict] = None,
                    *, execution_transport: Optional[dict] = None, author: Optional[dict] = None,
                    report_digest: str = "", note: Optional[dict] = None) -> None:
    """A redelivered frame may rejoin the accepted row only as the same message of the same source
    (text, ordered attachment content and the Reply it points at). A program's words are data: they compare
    character for character, and an agent's note also by what it declared (``note``, its ``_NOTE_FIELDS``)."""
    if row.get("source") != source:
        raise ClientMessageIdConflict("client_message_id is already bound to another source")
    if declared_author(row) != (author or {}):
        raise ClientMessageIdConflict("client_message_id already names another author")
    if note is not None and any(row.get(key) != note.get(key) for key in _NOTE_DECLARED):
        raise ClientMessageIdConflict("client_message_id already names a note with another label or return address")
    if (row.get("late_report_sha256") or "") != report_digest:
        raise ClientMessageIdConflict("another result is already recorded")
    if row.get("execution_transport") != execution_transport:
        from ouroboros.contracts.realtime import RealtimeSetupError

        raise RealtimeSetupError("transport_identity", "client_message_id already names another execution transport")
    if execution_transport is not None and not accepted_here(row):
        from ouroboros.contracts.realtime import RealtimeSetupError

        raise RealtimeSetupError("realtime_restart_required", "this call's accepting process ended; start a new call")
    from ouroboros.chat_references import same_reply
    same_words = agent_note_text(row) == logged if author else same_message(row, logged, refs)
    if not same_words or not same_reply(root, row.get("reply_to") or {}, reply or {}):
        raise ClientMessageIdConflict("client_message_id was already used for a different message")


def hand_over(root: Path, chat_id: int, message_id: str, name: Optional[str], *, claim: str = "") -> bool:
    """The durable "entered" mark before the handoff, stamped with this process: the owed
    dispatch (one winner) or the caller's own dispatcher's entry."""
    if name is None:
        return dialogue_store.note_dispatched(root, chat_id, message_id, process=_process())
    return dialogue_store.claim_dispatch(root, chat_id, message_id, process=_process(), claim=claim)


def accept_local_message(bridge, drive_root, text: str, *, retain_inputs=None, dispatch=None, author=None,
                         label_digest: str = "", report_digest: str = "", letter_id: str = "", before_accept=None,
                         room_echo: bool = False, recipient=None, **message) -> tuple[dict, bool]:
    """Accept a named skill delivery once, then schedule/queue its exact source: ``(row, rejoined)``.
    The ingress lock serializes receipt-before-dispatch. A same-id retry rejoins without dispatch
    unless the row's dispatch is still owed (``pending``: the acceptor died before the handoff):
    then it dispatches, not ``rejoined``. ``retain_inputs`` takes custody of the request's copies
    once a write is attempted or a row is handed over; a refusal before that adopts nothing.
    ``author``: the host's ``recorded_author`` for an agent's note, written on its row; never request data
    (``label_digest``: of the label its sender supplied, when recording it changed the spelling).
    """
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.owner_quiz import late_answer_ref
    from supervisor import message_bus

    root = Path(drive_root)
    chat_id = int(message["chat_id"])
    message_id = str(message["client_message_id"])
    source, transport = str(message["source"]), message.get("transport")
    from ouroboros.card_store import late_press_ref
    task_metadata = message.get("task_metadata") or {}
    press = late_press_ref(task_metadata.get("card_press"))
    late_answer = late_answer_ref(task_metadata.get("late_answer"))
    words = (text if (author or press or late_answer) and text else
             local_message_words(source, text, str(message.get("image_caption") or "")))
    logged = words or attachment_placeholder(message.get("image_base64"), task_metadata)
    if not logged:
        raise ValueError("message is empty")
    from ouroboros.chat_references import delivery_reply, exact_reply_ingress, ingress_reply, telegram_reply_room, with_turn_address

    exact = bool(task_metadata.get("reply_to")) and exact_reply_ingress(root, source, chat_id, message_id, transport)
    refs = stored_refs((message.get("task_metadata") or {}).get("chat_attachments"))
    placeholder = not words.strip()
    # A late result's obligation is the actual local routing, not the in-memory put.
    name = LATE_RESULT_DISPATCHER if report_digest else AGENT_NOTE_DISPATCHER if author else dispatcher_name(dispatch)
    claim = uuid.uuid4().hex if name == LATE_RESULT_DISPATCHER else ""
    note = None
    if name == AGENT_NOTE_DISPATCHER:
        note = {**{key: task_metadata[key] for key in _NOTE_FIELDS if task_metadata.get(key)},
                **({"agent_note_label_sha256": label_digest} if label_digest else {})}
    with _INGRESS_LOCK:
        try:
            row = accepted_chat_message(root, chat_id, message_id)
        except (StoreBusy, StoreMigrating) as exc:
            raise NotAccepted("the store was busy before this attempt was accepted") from exc
        try:
            reply = ingress_reply(root, task_metadata, accepted=row, strict_transient=exact)
        except (StoreBusy, StoreMigrating) as exc:
            raise NotAccepted("the store was busy before this attempt was accepted") from exc
        if row is None:
            if reply and exact:
                try:
                    room, decided = telegram_reply_room(root, reply, chat_id)
                except (StoreBusy, StoreMigrating) as exc:
                    raise NotAccepted("the store was busy before this attempt was accepted") from exc
                except (OSError, ValueError, StoreError):
                    room, decided = None, True
                if "reply_project_chat_id" in transport:  # the shown Project narrows a fresh exact reply; never supplies its room
                    expected = transport["reply_project_chat_id"]
                    if not (decided and type(expected) is int and expected > 1 and room == expected):
                        room, decided = None, True
                if decided:
                    reply = {**reply, "telegram_room_chat_id": room}
            carried = with_turn_address(task_metadata, {
                "source": source, "direction": "in", "transport": transport,
                "client_message_id": message_id, "chat_id": chat_id, "reply_to": reply})
            if reply:
                carried["reply_reference"] = reply
            if carried != task_metadata:
                message["task_metadata"] = carried
        fresh = attempted = False
        if row is None:
            if before_accept is not None:
                before_accept()
            attachment_route = None
            if late_answer:  # its winner's own recipient, never the room's choice at this delivery
                winner = (late_answer.get("answer_snapshot") or {}).get("quiz") or {}
                pin = winner.get("_attachment_route")
                if refs and isinstance(pin, dict) and "task_id" not in pin:  # an old work's pin is not a room pin
                    attachment_route = pin
            elif recipient is not None and not (author or report_digest or press):
                attachment_route = recipient(reply)
            attempted = True
            try:
                receipt = message_bus.accept_chat(
                    chat_id, int(message.get("user_id") or 0), logged, ts=utc_now_iso(), source=source,
                    client_message_id=message_id, sender_label=str(message.get("sender_label") or ""),
                    transport=transport, drive_root=root, room_echo=room_echo,
                    message_meta={"attachments": refs, "text_placeholder": placeholder, "reply_to": reply,
                                  **({"late_answer": late_answer} if late_answer else {}), **({"card_press": press} if press else {}),
                                  "execution_transport": task_metadata.get("execution_transport"), "_attachment_route": attachment_route,
                                  **({"declared_author": author, **(note or {})} if author else {}),
                                  **({"late_report_sha256": report_digest, "late_report_id": letter_id} if report_digest else {})},
                    dispatch=obligation(name, "" if author else text, message))  # canonical receipt holds program data
            except NotAccepted:
                retain_inputs = None  # proven unwritten: the copies stay the request's, and the next delivery brings its own
                raise
            finally:
                # Once the write is attempted, any other failure may have left the canonical row: transfer input
                # custody without claiming acceptance or queue success.
                if retain_inputs is not None:
                    retain_inputs()
            row, fresh = receipt.row, not receipt.duplicate
        row = dialogue_store.whole_row(root, row)  # an owed connector row may keep its thread by reference
        if fresh:
            if not hand_over(root, chat_id, message_id, name, claim=claim):
                return row, True  # another process took the persisted obligation
        else:
            # The row an earlier delivery landed (or the race lost by a hair): rejoin it, or take its owed dispatch.
            rejoin_or_refuse(root, row, source, logged, refs, reply,
                            execution_transport=(message.get("task_metadata") or {}).get("execution_transport"),
                            author=author, report_digest=report_digest, note=note)
            if saved_press := late_press_ref(row.get("card_press")):
                message["task_metadata"] = {**(message.get("task_metadata") or {}), "card_press": saved_press}
            saved_answer = late_answer_ref(row.get("late_answer"))
            if saved_answer:
                message["task_metadata"] = {**(message.get("task_metadata") or {}), "late_answer": saved_answer}
            claimed, reply = dialogue_store.claim_dispatch_with_reply(root, chat_id, message_id, process=_process(), claim=claim)
            if not claimed:
                return row, True
            # Its dispatch was still owed: this retry's identical copies feed it; the echo shows the row's refs.
            if retain_inputs is not None and not attempted:
                retain_inputs()
            if (message.get("task_metadata") or {}).get("chat_attachments"):
                message["task_metadata"] = {**message["task_metadata"], "chat_attachments": row.get("attachments")}
        ts = str(row.get("ts") or "")
        if row.get("reply_to"):
            message["task_metadata"] = with_turn_address({**(message.get("task_metadata") or {}),
                "reply_reference": delivery_reply(row["reply_to"], reply)}, row)
        if claim:
            message["task_metadata"] = {**(message.get("task_metadata") or {}), "_late_dispatch_claim": claim}
        ref, _ = owner_row_source(row)
        # The retry can supply identical input bytes, but it cannot replace the sender
        # or return transport the accepted row stamped (including an unknown sender, 0).
        message.update(user_id=row["user_id"], sender_label=row["sender_label"], transport=row["transport"])
        # Dispatch only schedules/queues; slow work must not hold the ingress lock.
        (dispatch or bridge.enqueue_local_message)(text, **message, accepted_source_ref=ref,
                                                   accepted_source_row=AcceptedIngressRow(root, row), received_at=ts)
        if name != LATE_RESULT_DISPATCHER:
            dialogue_store.complete_dispatch(root, chat_id, message_id)
        return row, False


def recover_pending_dispatches(bridge, drive_root) -> int:
    """Perform every dispatch the store still owes (a crash between the commit and the handoff),
    exactly once each: the partial index names them, no chain is read. An obligation naming a
    dispatcher this body lacks is abandoned with that reason. Returns the number dispatched."""
    from ouroboros.owner_relay import owner_row_source

    root = Path(drive_root)
    dispatched = 0
    for stored, payload in dialogue_store.pending_dispatches(root):
        row = stored.row
        chat_id, message_id = _named(row)
        name = str(payload.get("dispatcher") or "")
        dispatcher = _dispatchers().get(name)
        if dispatcher is None or chat_id is None:
            dialogue_store.abandon_dispatch(root, chat_id, message_id, f"dispatcher_unknown:{name or 'none'}")
            log.warning("Owed dispatch of %s:%s abandoned: dispatcher %r unknown", chat_id, message_id, name)
            continue
        row = dialogue_store.whole_row(root, row)  # expand before taking custody, not while dequeuing it
        with _INGRESS_LOCK:
            claim = uuid.uuid4().hex if name == LATE_RESULT_DISPATCHER else ""
            if not dialogue_store.claim_dispatch(root, chat_id, message_id, process=_process(), claim=claim):
                continue  # a retry took it meanwhile
            ts = str(row.get("ts") or "")
            text = agent_note_text(row) if name in _PROGRAM_DISPATCHERS else str(payload.get("text") or "")
            message = dict(payload.get("message") or {})
            if claim:
                message["task_metadata"] = {**(message.get("task_metadata") or {}), "_late_dispatch_claim": claim}
            ref, _ = owner_row_source(row)
            try:
                dispatcher(bridge, text, **message, accepted_source_ref=ref,
                           accepted_source_row=AcceptedIngressRow(root, row), received_at=ts)
            except Exception:
                log.error("Owed dispatch of %s:%s raised after entry; its outcome is unknown", chat_id, message_id, exc_info=True)
                continue
            if name != LATE_RESULT_DISPATCHER:
                dialogue_store.complete_dispatch(root, chat_id, message_id)
            dispatched += 1
    return dispatched


def record_inbound_message(bridge, message: dict, *, chat_id: int, user_id: int,
                           client_message_id: str, text: str, ts: str) -> Optional[dict]:
    """Keep one canonical ingress writer for dequeued and preaccepted messages."""
    from ouroboros.project_dialogue import (
        _text_sha256, build_owner_message_ref, entry_matches_source_ref, owner_message_ref_is_valid,
        resolve_owner_message_source,
    )
    from ouroboros.owner_relay import origin_snapshot, owner_row_source
    from supervisor import message_bus

    message.pop("_origin_snapshot", None)
    message.pop("_origin_unkept", None)
    source = str(message.get("source") or "web")
    ref, held = message.get("accepted_source_ref"), {}
    accepted = message.get("accepted_source_row")
    if isinstance(accepted, AcceptedIngressRow) and not ref:
        raise ValueError("accepted source does not match the queued message")
    if ref:
        root = message_bus.DATA_DIR
        row = None
        if owner_message_ref_is_valid(ref):
            if isinstance(accepted, AcceptedIngressRow):
                if (root is not None and accepted.root == Path(root).resolve() and ref.get("row_sha256")
                        and accepted.get("direction") == "in" and accepted.get("user_id") == user_id):
                    row = accepted
            else:
                row = resolve_owner_message_source(root, ref)  # a dict or a partial ref proves no acceptance
        if (not row or row.get("source") != source or row.get("chat_id") != chat_id
                or row.get("client_message_id") != client_message_id or not entry_matches_source_ref(row, [ref])
                or (agent_note_text(row) != text if declared_author(row) else ref["text_sha256"] != _text_sha256(text))):
            raise ValueError("accepted source does not match the queued message")
        message["accepted_source_row"] = row  # only a validated canonical row reaches the router
        ref, _ = owner_row_source(row)
        ts = ref["ts"]
        placeholder = row.get("text_placeholder") is True
        if isinstance(row.get("reply_to"), dict) and row["reply_to"]:
            from ouroboros.chat_references import delivery_reply
            sent = (message.get("task_metadata") or {}).get("reply_reference")
            message["task_metadata"] = {**(message.get("task_metadata") or {}),
                                        "reply_reference": delivery_reply(row["reply_to"], sent)}
    elif message.get("suppress_chat_log"):
        return None
    else:
        metadata = message.get("task_metadata") or {}
        control = metadata.get("ui_control") if isinstance(metadata, dict) and isinstance(metadata.get("ui_control"), dict) else None
        if control is not None and not str(control.get("owner_text") or "").strip():
            # A press composed every word here: no row speaks as my human; the command's own System reply
            # (``command_reply``) or the work it starts is the one receipt.
            return None
        if control is not None:
            text = str(control["owner_text"])  # exactly what my human typed into the control, not its command
        # no words or caption from the sender: TEXT is the host's placeholder
        placeholder = not str(message.get("text") or "").strip() and not str(message.get("image_caption") or "").strip()
        from ouroboros.chat_references import _project_notice_preview, ingress_reply, stored_reply
        reply = message.get("accepted_reply") or ingress_reply(message_bus.DATA_DIR, metadata)
        if reply:
            metadata["reply_reference"] = reply
            message["task_metadata"] = metadata
        inject = message.get("_authenticated_inject") is True
        placement = {}

        def held_rooms(_record, rooms):
            placement["also_rooms"] = rooms  # the writer's proof; a later room read can give a different answer

        row, held = dialogue_retry.held_write(
            message_bus.log_chat, "in", chat_id, user_id, text, ts=ts, source=source,
            sender_label=str(message.get("sender_label") or ""),
            sender_session_id=str(message.get("sender_session_id") or ""),
            client_message_id=client_message_id, transport=message.get("transport"),
            client_surface=(metadata.get("client_surface") if isinstance(metadata, dict)
                            and isinstance(metadata.get("client_surface"), dict) else None),
            message_meta={"attachments": metadata.get("chat_attachments") if isinstance(metadata, dict) else None,
                          "text_placeholder": placeholder, "reply_to": reply,
                          "dequeued_inject": inject,  # not an owed dispatch
                          **({"ui_control": control} if control is not None else {})},
            on_held_rooms=held_rooms if inject else None,
        )
        if held and inject:
            held.update(placement)
            if reply and not reply.get("unresolved"):
                public = stored_reply(reply)  # the captured passage source is only for the recipient
                if public.get("project_notice") is True:
                    # Same exact read as history; an unreadable original leaves the author and locator, not a quote.
                    with acquisition_budget(0):
                        public = _project_notice_preview(message_bus.DATA_DIR, public)
                held["reply_to"] = public
        # A best-effort write that kept no row leaves my human's accepted words their identity by value, as every
        # earlier ingress gave it: the four older fields, never a row digest or a visibility no row attests. This door
        # states that fact for its router (``_origin_unkept``, process-local like ``_origin_snapshot``): only then
        # may its receipt answer the bubble just sent by client id (``server_owner_routing._record_routing_receipt``).
        ref = owner_row_source(row)[0] if row else build_owner_message_ref(
            chat_id=chat_id, client_message_id=client_message_id, ts=ts, text=text)
        if not row:
            message["_origin_unkept"] = True
    # The canonical acceptance alone confers the original's recipient. An exact work Reply uses its own relay.
    pin, metadata = (row or {}).get("_attachment_route"), message.get("task_metadata") or {}
    kept = {"_attachment_route": dict(pin)} if isinstance(pin, dict) and not pin.get("task_id") else {}
    if uploads := metadata.get("chat_attachment_uploads"):  # each copy staged from them keeps this row's word
        from ouroboros.tools.vision_media_recipient import row_admitted_to

        if word := row_admitted_to(row):
            kept["chat_attachment_uploads"] = [{**spec, **word} for spec in uploads]
    if kept or "_attachment_route" in metadata:
        message["task_metadata"] = {**{k: v for k, v in metadata.items() if k != "_attachment_route"}, **kept}
    from ouroboros.chat_references import owner_frame_fields
    author = declared_author(row)
    if author or source != "web":
        entered = isinstance(row, AcceptedIngressRow)
        # This dequeue has a verified local handoff, not a claim that the worker has read it. Optional display
        # enrichment must not make it wait for the progress writer. Historical receipts still use delivery_facts.
        try:
            with acquisition_budget(0) if entered else nullcontext():
                shown = owner_frame_fields(message_bus.DATA_DIR, chat_id, row) if row else {}
        except (StoreBusy, StoreMigrating):
            if not entered:
                raise
            from ouroboros.chat_chain import format_address

            shown = {"row_address": format_address(ref)}  # the canonical row's address, no guessed projection
        # A parked inline photo is one of the views: one bubble, never a second photo frame;
        # its text is the row's, placeholder mark included, as history replays it.
        views = attachment_views((message.get("task_metadata") or {}).get("chat_attachments"))
        frame = {
            "type": "photo" if message.get("image_base64") and not views else "chat", "role": "user",
            "content": text if views else str(message.get("text") or ""),
            "caption": str(message.get("image_caption") or ""), **({"text_placeholder": True} if views and placeholder else {}),
            "image_base64": "" if views else str(message.get("image_base64") or ""), **({"attachments": views} if views else {}),
            "mime": str(message.get("image_mime") or "image/jpeg"), "ts": ts, "source": source,
            "sender_label": str(row.get("sender_label") if author else message.get("sender_label") or ""),
            "sender_session_id": str(message.get("sender_session_id") or ""),
            "client_message_id": client_message_id, "transport": message.get("transport") or {},
            "chat_id": chat_id, **(shown if row else held),
            **({"declared_author": author, "system_type": str(row.get("system_type") or row.get("type") or ""), "ingress_accepted": True,
                **({"ingress_dispatched": True} if entered else delivery_facts(row, chat_id))} if author else {}),
            **({"kind": "room_echo"} if author and row.get("kind") == "room_echo" else {}),
            **({"late_report_id": row["late_report_id"]} if author and row.get("late_report_id") else {}),
            **({"subagents_mode": "swarm"} if row and not author and row.get("subagents_mode") == "swarm" else {}),
        }
        message_bus.stamp_project_thread(message_bus.DATA_DIR, frame)
        bridge.broadcast(frame)
    if row:
        message["_origin_snapshot"] = origin_snapshot(row, message_bus.DATA_DIR)
    return ref


def handle_web_message(
    self,
    text: str,
    *,
    sender_session_id: str = "",
    client_message_id: str = "",
    image_base64: str = "",
    image_mime: str = "",
    image_caption: str = "",
    task_metadata: Optional[Dict[str, Any]] = None,
    chat_id: int = 1,
    project_id: str = "",
    dispatch=None,
) -> None:
    from supervisor import message_bus as bus
    from ouroboros.chat_uploads import claim_refs
    from ouroboros.chat_references import delivery_reply, ingress_reply, projection_fields
    from ouroboros.projects_registry import project_thread_chat_ids
    from ouroboros.room_appearances import frame_rooms

    # Web ownership stays user_id=1; positive chat_id selects Main/Project.
    # Negative A2A ids are not web destinations and fall back to Main.
    try:
        thread_id = int(chat_id or 1)
    except (TypeError, ValueError):
        thread_id = 1
    if thread_id < 1:
        thread_id = 1
    clean_text = str(text or "").strip()
    if self.panic.request(clean_text):
        return
    if not clean_text and not image_base64 and not (task_metadata or {}).get("chat_attachment_uploads"):
        return
    from ouroboros.owner_relay import owner_row_source

    ts = utc_now_iso()
    message_id = client_message_id or f"web-{uuid.uuid4().hex}"
    metadata = dict(task_metadata or {})
    new_work_token = metadata.pop("new_work_token", None)
    shown_recipient = metadata.pop("attachment_recipient_shown", None)  # compared at acceptance, never stored
    metadata.pop("new_work", None)  # host-only: the accepted row's own answer below, never a caller's
    metadata.pop("_attachment_route", None)
    host_fact = metadata.get("host_fact") or {}  # host call admission; browser ingress constructs its own metadata
    call_open = isinstance(host_fact, dict) and host_fact.get("kind") == "call_open"
    project_id = str(project_id or "").strip()
    if project_id:
        metadata.setdefault("project_id", project_id)

    log_text = clean_text or str(image_caption or "").strip() or attachment_placeholder(image_base64, metadata)
    # Web words arrive only as TEXT; a web caption is the gateway's own attachment label, like a host
    # fact never owner words. A sender's caption is words on the named-source writers above.
    placeholder = call_open or not clean_text
    # The canonical row precedes echo/dispatch: neither WS nor Queue survives restart.
    # The row, its receipt and the dispatch obligation are ONE store transaction;
    # the returned witness lets dequeue validation avoid any chat read.
    name = dispatcher_name(dispatch)
    message = dict(
        chat_id=thread_id, user_id=1, source="web",
        sender_session_id=sender_session_id, client_message_id=message_id,
        image_base64=image_base64, image_mime=image_mime,
        image_caption=image_caption, task_metadata=metadata,
    )
    with _INGRESS_LOCK:
        row = accepted_chat_message(bus.DATA_DIR, thread_id, client_message_id) if client_message_id else None
        reply = ingress_reply(bus.DATA_DIR, metadata, accepted=row, route_work=True,
                              web_chat_id=chat_id if dispatch is None and not call_open and not (
                                  metadata.get("ui_control") or read_command(clean_text).name) else None)
        if reply:  # the obligation of a fresh acceptance replays the same reference
            metadata["reply_reference"] = reply
        fresh = False
        if row is None:
            # Before anything is claimed or saved: a choice that changed refuses the whole message.
            new_work, attachment_route = accepted_web_choices(
                bus.DATA_DIR, thread_id, clean_text, reply, new_work_token, stored_refs(metadata.get("chat_attachments")),
                shown=shown_recipient)
            if new_work:
                metadata["new_work"] = new_work  # the obligation replays this same answer
            attachments = claim_refs(metadata.get("chat_attachments"), bus.DATA_DIR)  # DELETE refuses them now
            receipt = bus.accept_chat(
                thread_id, 1, log_text, ts=ts, source="web",
                sender_session_id=sender_session_id, client_message_id=message_id,
                # The Project form pairs its chosen chat with a project_id. That request can narrow
                # its own echo. An id-only sender needs a registry witness for the same restriction.
                room_echo=not call_open and thread_id != 1 and (
                    bool(project_id) or thread_id in project_thread_chat_ids(bus.DATA_DIR)),
                client_surface=(metadata.get("client_surface") if isinstance(metadata.get("client_surface"), dict) else None),
                message_meta={"attachments": attachments, "text_placeholder": placeholder, "reply_to": reply,
                              "execution_transport": metadata.get("execution_transport"), "new_work": new_work,
                              "_attachment_route": attachment_route,
                              **({"role": "system", "system_type": "call_open", "host_fact": dict(host_fact)}
                                 if call_open else {})},
                dispatch=obligation(name, clean_text, message))
            row, fresh = receipt.row, not receipt.duplicate
        if fresh:
            handed = True
        else:
            # A redelivered frame names the accepted message: the same words, the same ordered
            # attachment content and the same Reply rejoin it (no second row); anything else under
            # that id is refused, claiming none of its uploads. A rejoin dispatches only by taking
            # the row's still-owed dispatch (once); a dispatch that began is never replayed.
            rejoin_or_refuse(bus.DATA_DIR, row, "web", log_text, stored_refs(metadata.get("chat_attachments")), reply,
                            execution_transport=metadata.get("execution_transport"))
            ts, attachments = str(row.get("ts") or ts), row.get("attachments")
            log_text, placeholder = str(row.get("text") or log_text), row.get("text_placeholder") is True
            handed, reply = dialogue_store.claim_dispatch_with_reply(bus.DATA_DIR, thread_id, message_id,
                                                                    process=_process())
            if handed:
                claim_refs(metadata.get("chat_attachments"), bus.DATA_DIR)  # the copies it stages are kept
        if handed:
            if row.get("reply_to"):  # an owed dispatch carries the first acceptance's capture, not the retry's identity
                metadata["reply_reference"] = delivery_reply(row["reply_to"], reply)
            for key in ("new_work", "_attachment_route"):  # only the winning row speaks, also after a duplicate insert
                value = row.get(key)
                if isinstance(value, dict) and not value.get("task_id"):
                    metadata[key] = dict(value)
                else:
                    metadata.pop(key, None)
            ref, _ = owner_row_source(row)
            message["accepted_source_ref"] = ref
            if dispatch is None and (not fresh or hand_over(bus.DATA_DIR, thread_id, message_id, name)):
                self.enqueue_local_message(clean_text, **message, accepted_source_row=AcceptedIngressRow(bus.DATA_DIR, row))
                dialogue_store.complete_dispatch(bus.DATA_DIR, thread_id, message_id)
    try:
        if self._broadcast_fn:
            # The echo is the accepted row as history replays it (text, time, views, placeholder
            # mark); a rejoin re-echoes it, so every tab keys it as the same saved bubble.
            echo = {
                "type": "chat", "role": row.get("role") or "user", "content": log_text,
                "ts": ts, "source": "web", "chat_id": thread_id, "attachments": attachment_views(attachments),
                "sender_session_id": sender_session_id, "client_message_id": message_id,
                "ingress_accepted": True,  # Canonical row exists; execution is not promised.
            }
            if row.get("kind") == "room_echo":
                echo["kind"] = row["kind"]
            if row.get("subagents_mode") == "swarm":
                echo["subagents_mode"] = "swarm"
            if isinstance(row.get("new_work"), dict):
                echo["new_work"] = True  # accepted as new work of its own: its sender's choice is spent
            if placeholder:
                echo["text_placeholder"] = True
            if row.get("system_type"):
                echo["system_type"] = row["system_type"]
                echo.update(call_engine_fact(echo["role"], row["system_type"], row.get("host_fact")))
            # Positive call-entry evidence, never the acceptance stamp alone; a deferred dispatch is still pending.
            echo.update(delivery_facts(row, thread_id))
            echo.update(projection_fields(row, bus.DATA_DIR), **frame_rooms(bus.DATA_DIR, row))  # a Reply a Project also shows
            bus.stamp_project_thread(bus.DATA_DIR, echo)
            self._broadcast_fn(echo)
    finally:
        if dispatch is not None and handed and (not fresh or hand_over(bus.DATA_DIR, thread_id, message_id, name)):
            # Accepted work survives an echo/disconnect failure.
            dispatch(clean_text, **message, accepted_source_row=AcceptedIngressRow(bus.DATA_DIR, row))
            dialogue_store.complete_dispatch(bus.DATA_DIR, thread_id, message_id)
