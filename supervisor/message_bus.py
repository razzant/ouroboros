"""Queue-based bridge between UI/skill transports and the supervisor.

Chat, media, typing and log frames never carry A2A synthetic chats to the browser; ``project_thread`` is stamped from Project registry membership (not a numeric range), so external transport ids stay unstamped.
"""

from __future__ import annotations

import base64
import contextlib
from copy import deepcopy
import logging
import os
import queue
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote
from uuid import uuid4

from ouroboros.artifacts import store_chat_media_bytes
from ouroboros.card_store import is_card_press
from ouroboros.config import SUPERVISOR_BRIDGE_STOP_CHECK_SEC
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID, is_a2a_chat_id
from ouroboros.event_bus import CHAT_DOCUMENT, CHAT_LINKS, CHAT_OUTBOUND, CHAT_PHOTO, CHAT_QUIZ, CHAT_QUIZ_STATE, CHAT_TYPING, CHAT_VIDEO, publish_event
from ouroboros import dialogue_retry, dialogue_store as dialogue_store
from ouroboros.dialogue_provenance import declared_author
from ouroboros.store import StoreError, acquisition_budget, published_transactions
from ouroboros.terminal_outbox import TERMINAL_MESSAGE_ID
from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
from supervisor.event_observation import direct_activity_follows_placement
from supervisor.state import load_state
from supervisor.message_origin import message_origin, stamp_message_origin
from supervisor.message_ingress import (  # noqa: F401 - the named ingress's public names stay importable here
    AcceptedIngressRow, _INGRESS_LOCK, accept_chat, accept_local_message, accepted_chat_message, log_chat,
    record_inbound_message, recover_pending_dispatches)
from ouroboros.project_dialogue import ROOM_FIXED_ROW_TYPES
from ouroboros.projects_registry import RoomResolver, project_chat_for_task, stamp_project_thread
from ouroboros.tools.core import (
    LinkActionsValidationError,
    QuizValidationError,
    validate_link_actions,
    validate_quiz_payload,
)
from ouroboros.utils import path_for_prose, utc_now_iso
from ouroboros.subagent_messages import is_conversation_card_content
from supervisor.progress_writer import progress_projection, stream_progress_log, write_progress_projection

log = logging.getLogger(__name__)


DATA_DIR = None  # pathlib.Path
_DIALOGUE_ROOT: tuple[str, dialogue_retry.DialogueRoot] | None = None  # this bridge generation's binding
_BRIDGE: Optional["LocalChatBridge"] = None


class MessageTransportError(RuntimeError):
    """The physical send failed after its durable dialogue append."""


def _with_durable_addresses(msg: Dict[str, Any], canonical: str, compat: str) -> Dict[str, Any]:
    """The durable addresses ride the LIVE frame too: without them a packaged desktop shell can only save
    this media after a history reload (the bridge cannot be handed a data: URI)."""
    return {**msg, **{key: url for key, url in (("download_url", canonical), ("download_url_compat", compat)) if url}}


def _chat_media_download_url(task_id: str, data: bytes, mime: str) -> Tuple[str, str]:
    """Return ``(canonical_url, compat_url)`` for stored outbound chat media.

    The canonical form is the durable task-artifact route. The compat form is
    the long-shipped ``/api/files/download`` route, emitted only when the stored
    file actually resolves inside the current file-browser root. Packaged
    desktop launchers gate their file bridge to a fixed URL allowlist that
    predates the artifact route, so on an older launcher the canonical URL is
    refused while the compat URL still opens; it is a second address for the
    same bytes, never a replacement.
    """
    if not DATA_DIR:
        return "", ""
    try:
        stored = store_chat_media_bytes(DATA_DIR, task_id, data, mime)
    except Exception:
        log.warning("Could not persist outbound chat media", exc_info=True)
        return "", ""
    if not stored:
        return "", ""
    canonical = f"/api/tasks/{quote(task_id, safe='')}/artifacts/{quote(str(stored['name']), safe='')}"
    compat = ""
    stored_path = str(stored.get("path") or "") if isinstance(stored, dict) else ""
    if stored_path:
        try:
            from ouroboros.gateway.files import download_url_for_local_file

            compat = download_url_for_local_file(stored_path)
        except Exception:  # non-fatal: the canonical URL still works everywhere
            compat = ""
    return canonical, compat


def coerce_chat_identity(value: Any, default: int = 1) -> int:
    """Preserve explicit 0 sentinels while defaulting missing IDs for web chat."""
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def row_chat_identity(*candidates: Any, default: int = 0) -> int:
    """The row's OWN address: the FIRST PRESENT candidate, coerced.

    Sibling of ``notification_chat_route`` for the other question. Routing asks
    "where does this notice go" and therefore suppresses synthetic A2A ids;
    a RECORD must not, or a synthetic row would be filed under an audience it
    never had. Addressing is honest — the broadcast choke is what keeps A2A
    traffic out of a human stream, not a rewritten record.
    """
    for candidate in candidates:
        if candidate is None or (isinstance(candidate, str) and not candidate.strip()):
            continue
        return coerce_chat_identity(candidate, default)
    return default


def notification_chat_route(*candidates: Any) -> Optional[int]:
    """The first DELIVERABLE chat among ``candidates``, or None when there is none.

    ONE normalizer for every "where does this notice go" decision (C4), because
    the numeric id is not a boolean: **0 is the Skill Review panel** — a real
    destination — while **1 is Main** and a NEGATIVE id is synthetic A2A traffic
    that must never enter a human stream (`chat_id_policy`). Every producer that
    tested `if chat_id:` therefore did two wrong things at once: it dropped a
    panel-bound notice entirely, and it re-routed panel work to the owner chat.

    Membership decides: an ABSENT candidate (None / "" / unparseable) and a
    SUPPRESSED one (negative) both fall through to the next candidate, so a
    caller can express "the task's own chat, else the owner chat" as the argument
    order. None comes back only when no candidate is deliverable.
    """
    for candidate in candidates:
        if candidate is None or (isinstance(candidate, str) and not candidate.strip()):
            continue
        try:
            value = int(candidate)
        except (TypeError, ValueError):
            continue
        if is_a2a_chat_id(value):
            continue
        return value
    return None


def _owner_id() -> int:
    """The owner's id a media row records; 0 when the state cannot say."""
    try:
        return int(load_state().get("owner_id") or 0)
    except Exception:
        return 0


def init(drive_root, chat_bridge: "LocalChatBridge") -> None:
    global DATA_DIR, _BRIDGE, _DIALOGUE_ROOT
    _DIALOGUE_ROOT = (os.fspath(drive_root), dialogue_retry.dialogue_root(drive_root)) if drive_root is not None else None
    DATA_DIR = drive_root
    _BRIDGE = chat_bridge
    if drive_root is not None:
        try:  # the dispatches a crash left owed: handed over once, through the bus that opens now
            recover_pending_dispatches(chat_bridge, drive_root)
        except StoreError:
            log.warning("Owed dispatches could not be recovered at bus init", exc_info=True)


def bound_dialogue_root(root) -> dialogue_retry.DialogueRoot:
    """Use the generation's known spelling without a filesystem lookup in the sender."""
    bound = _DIALOGUE_ROOT
    if bound is not None and not isinstance(root, dialogue_retry.DialogueRoot) and os.fspath(root) == bound[0]:
        return bound[1]
    return dialogue_retry.dialogue_root(root)


def get_bridge() -> "LocalChatBridge":
    assert _BRIDGE is not None, "message_bus.init() not called"
    return _BRIDGE


def try_get_bridge() -> "Optional[LocalChatBridge]":
    """Return initialized bridge, if any."""
    return _BRIDGE


def preserve_unprocessed_updates(bridge, updates, consumed: int) -> int:
    """Return the untouched tail of this intake to its bridge, keeping its ids. Memory only."""
    tail, requeue, kept = list(updates[consumed:]), getattr(bridge, "requeue_updates", None), 0
    try:
        if tail and callable(requeue):
            kept = int(requeue(tail) or 0)
    except Exception as exc:
        log.error("Bridge %s hand-back raised: %s", type(bridge).__name__, exc, exc_info=True)
    if kept < len(tail):
        log.error("Bridge %s cannot take back %d unprocessed update(s); they are lost", type(bridge).__name__, len(tail) - kept)
    return kept


class LocalChatBridge:
    """Local Queue-backed message bus."""

    def __init__(self, settings: Optional[Dict[str, Any]] = None):
        from ouroboros.server_control import PanicIngress

        self.panic = PanicIngress()  # server binds the existing emergency owner
        self._inbox = queue.Queue()   # user -> agent
        # Updates the consumer handed back unprocessed (``requeue_updates``); memory only.
        self._replay: List[Dict[str, Any]] = []
        self._updates_ready = threading.Condition()
        self._update_counter = 0
        self._bridge_generation = uuid4().hex
        self._broadcast_fn = None  # set by server.py for WebSocket streaming
        # A2A response subscriptions: {subscription_id: (chat_id, callback)}
        self._response_subs: Dict[str, tuple] = {}
        self._response_subs_lock = threading.Lock()
        self._chat_transports: Dict[int, Dict[str, Any]] = {}
        if settings:
            self.configure_from_settings(settings)

    def broadcast(self, payload: dict) -> bool:
        """Broadcast to WebSocket clients, excluding A2A virtual chat_ids. True only when the bound
        sender says a running server loop took the frame; never a window's read."""
        chat_id = payload.get("chat_id")
        if is_a2a_chat_id(chat_id):
            return False
        if self._broadcast_fn:
            return self._broadcast_fn(payload) is True
        return False

    def get_updates(self, offset: int, timeout: float = 10) -> List[Dict[str, Any]]:
        """Return the waiting message and a bounded snapshot of its queued peers.

        Only the first read may block; the fixed qsize snapshot keeps a busy
        producer from holding the supervisor here, and each update keeps its own
        monotonic id and transport. Updates handed back through ``requeue_updates``
        come first, in order with their original ids. An item that cannot become
        an update is logged by source identity (an accepted source as lost) and
        skipped alone, never discarding its dequeued or still-queued peers.
        """
        with self._updates_ready:
            if self._replay:
                replay, self._replay = self._replay, []
                return replay
        try:
            first = self._inbox.get(timeout=timeout)
        except queue.Empty:
            return []
        updates: List[Dict[str, Any]] = []
        for index in range(1 + self._inbox.qsize()):
            try:
                raw_msg = first if index == 0 else self._inbox.get_nowait()
            except queue.Empty:
                break
            try:
                updates.append(self._build_update(raw_msg, offset))
            except Exception:
                # Do not log private text or attachment bytes. An accepted
                # delivery can still be located by its ingress coordinates.
                identity = raw_msg if isinstance(raw_msg, dict) else {}
                log.exception(
                    "Dropping one undecodable queued chat message; lost source=%s chat_id=%s client_message_id=%s; "
                    "%d earlier update(s) in this batch are kept",
                    str(identity.get("source") or "unknown")[:80],
                    str(identity.get("chat_id") or "unknown")[:80],
                    str(identity.get("client_message_id") or "unknown")[:120], len(updates),
                )
        return updates

    def _build_update(self, raw_msg: Any, offset: int) -> Dict[str, Any]:
        """Turn one dequeued item into an update with its own monotonic id."""
        msg = ({"chat_id": 1, "user_id": 1, "text": raw_msg, "source": "web", "sender_label": ""}
               if isinstance(raw_msg, str) else dict(raw_msg or {}))

        msg_chat_id = coerce_chat_identity(msg.get("chat_id"), 1)
        msg_user_id = coerce_chat_identity(msg.get("user_id"), 1)
        message = {
            "chat": {"id": msg_chat_id},
            "from": {"id": msg_user_id},
            "text": str(msg.get("text") or ""),
            "source": str(msg.get("source") or "web"),
        }
        self.activate_update_transport(msg)
        for key in (
            "sender_label", "sender_session_id", "client_message_id", "transport",
            "image_base64", "image_mime", "image_caption", "suppress_chat_log",
            "task_constraint", "task_metadata", "accepted_reply", "accepted_source_ref", "accepted_source_row", "received_at",
            "_authenticated_inject",
        ):
            value = msg.get(key)
            if value not in (None, "", 0):
                message[key] = value

        self._update_counter = max(offset, self._update_counter + 1)
        return {
            "update_id": self._update_counter,
            "bridge_generation": self._bridge_generation,
            "message": message,
        }

    def requeue_updates(self, updates: List[Dict[str, Any]]) -> int:
        """Hand back dequeued updates the consumer did not process; returns how many were kept.

        This process's next ``get_updates`` serves them ahead of newer arrivals,
        order and ids intact, so a survived handler crash or a cut-short batch
        does not erase the messages behind it. Memory only: nothing outlives the
        hard exit of /panic or a completed /restart.
        """
        tail = [u for u in list(updates or []) if isinstance(u, dict) and u.get("message")]
        if not tail:
            return 0
        with self._updates_ready:
            self._replay.extend(tail)  # an earlier hand-back is older: it is served first
            self._updates_ready.notify_all()
        return len(tail)

    @property
    def inbox_signal(self) -> threading.Condition:
        """The progress writer publishes readiness to the same condition as inbound updates."""
        return self._updates_ready

    def has_pending_inbox(self) -> bool:
        with self._updates_ready:
            return bool(self._replay) or not self._inbox.empty()

    def wake_updates(self) -> None:
        with self._updates_ready:
            self._updates_ready.notify_all()

    def wait_inbox_or(self, ready, *, timeout=None) -> None:
        """Intake and writer readiness notify; a plain stop flag in ``ready`` is sampled between waits."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._updates_ready:
            while not (ready() or self.has_pending_inbox()):
                delay = SUPERVISOR_BRIDGE_STOP_CHECK_SEC
                if deadline is not None:
                    delay = min(delay, deadline - time.monotonic())
                    if delay <= 0:
                        return
                self._updates_ready.wait(delay)

    def activate_update_transport(self, msg: Dict[str, Any]) -> None:
        """Bind this message's reply route (also at build time, for single-update readers).

        The supervisor rebinds per message: a later same-chat message in one
        drained batch must not steal an earlier one's reply transport.
        """
        from ouroboros.chat_references import keeps_binding

        chat_id = coerce_chat_identity(msg.get("chat_id", (msg.get("chat") or {}).get("id")), 1)
        transport = msg.get("transport")
        if keeps_binding(msg):  # the host delivered the owner's Telegram act here: its binding stays
            return
        if isinstance(transport, dict) and transport and chat_id != 1:  # never the host's marks (chat_references)
            self._chat_transports[chat_id] = {key: value for key, value in transport.items()  # nor this message's own facts
                                              if key not in ("exact_reply", "host_address", "telegram_root", "message")}
        else:
            self._chat_transports.pop(chat_id, None)

    def chat_transport(self, chat_id: Any) -> Dict[str, Any]:
        """A copy of the reply transport bound to ``chat_id`` (``{}`` when none), as its events carry it."""
        return dict(self._chat_transports.get(int(chat_id or 0), {}) or {})

    def configure_from_settings(self, settings: Dict[str, Any]) -> None:
        """Compatibility no-op; chat bridges are skills now."""
        return None

    def subscribe_response(self, chat_id: int, callback) -> str:
        """Subscribe to responses for a chat_id."""
        sub_id = uuid4().hex
        with self._response_subs_lock:
            self._response_subs[sub_id] = (chat_id, callback)
        return sub_id

    def unsubscribe_response(self, subscription_id: str) -> None:
        """Remove a response subscription."""
        with self._response_subs_lock:
            self._response_subs.pop(subscription_id, None)

    def shutdown(self) -> None:
        self.panic.invalidate_owner()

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
        from supervisor.message_ingress import handle_web_message
        return handle_web_message(self, text, sender_session_id=sender_session_id,
            client_message_id=client_message_id, image_base64=image_base64, image_mime=image_mime,
            image_caption=image_caption, task_metadata=task_metadata, chat_id=chat_id,
            project_id=project_id, dispatch=dispatch)

    def enqueue_local_message(
        self,
        text: str,
        *,
        chat_id: int = 1,
        user_id: int = 1,
        source: str = "web",
        sender_label: str = "",
        sender_session_id: str = "",
        client_message_id: str = "",
        transport: Optional[Dict[str, Any]] = None,
        image_base64: str = "",
        image_mime: str = "",
        image_caption: str = "",
        suppress_chat_log: bool = False,
        task_constraint: Optional[Dict[str, Any]] = None,
        task_metadata: Optional[Dict[str, Any]] = None,
        accepted_reply: Optional[Dict[str, Any]] = None,
        accepted_source_ref: Optional[Dict[str, Any]] = None,
        accepted_source_row: Optional[Dict[str, Any]] = None,
        received_at: str = "",
        _authenticated_inject: bool = False,
    ) -> None:
        """The ONE ingress every transport enqueues through, so it stamps the host receipt time
        ``received_at`` for all of them: an earlier host stamp of this message (its accepted row's
        time, the WS acceptance's ``client_surface.received_at``) is kept, else now. The update
        carries it; a surface fact without one (a host channel stamp) gets it too, so every
        record that copies the fact carries it. Panic uses the server's independent
        emergency owner; ordinary ingress is a dict put, no lock or I/O."""
        clean_text = str(text or "").strip()
        author = declared_author(accepted_source_row)
        if author:
            from ouroboros.dialogue_provenance import agent_note_text

            clean_text = agent_note_text(accepted_source_row)  # the canonical host receipt itself is not the payload
        elif isinstance(accepted_source_row, dict) and (accepted_source_row.get("late_answer") or accepted_source_row.get("card_press")):
            clean_text = accepted_source_row["text"]  # these accepted words retain their edges
        caption_text = str(image_caption or "").strip()
        if (source == "skill:telegram" and caption_text and isinstance(accepted_source_row, dict)
                and accepted_source_row.get("text") == str(image_caption) and not accepted_source_row.get("text_placeholder")):
            clean_text = caption_text = accepted_source_row["text"]  # preserve the accepted caption, not a reconstructed string
        image_b64 = str(image_base64 or "").strip()
        if not clean_text and caption_text:
            clean_text = caption_text
        # Only the owner's own words stop everything: never an agent's note, nor a card's label its author wrote.
        if not (author or is_card_press(client_message_id)) and self.panic.request(clean_text, source=source, user_id=user_id, chat_id=chat_id):
            return
        if not clean_text and not image_b64 and not (task_metadata or {}).get("chat_attachment_uploads"):
            return  # nothing to say and nothing attached (a file-only message carries uploads)
        surface = (task_metadata or {}).get("client_surface")
        surface = surface if isinstance(surface, dict) and surface else None
        received_at = str(received_at or (surface or {}).get("received_at") or "") or utc_now_iso()
        if surface is not None and not surface.get("received_at"):
            task_metadata = {**(task_metadata or {}), "client_surface": {**surface, "received_at": received_at}}
        if source != "web" and "new_work" in (task_metadata or {}):  # only the web acceptance's own answer rides on
            task_metadata = {key: value for key, value in task_metadata.items() if key != "new_work"}
        # Invariant: the default chat/user id is the web owner (1). External
        # transports (source != "web") MUST pass explicit ids — the Host Service
        # injects 0 for unidentified senders so they can never bind/own the web
        # owner. coerce_chat_identity preserves an explicit 0 sentinel.
        self._inbox.put({
            "chat_id": coerce_chat_identity(chat_id, 1),
            "user_id": coerce_chat_identity(user_id, 1),
            "text": clean_text,
            "source": str(source or "web"),
            "sender_label": str(sender_label or ""),
            "sender_session_id": str(sender_session_id or ""),
            "client_message_id": str(client_message_id or ""),
            "transport": dict(transport or {}),
            "image_base64": image_b64,
            "image_mime": str(image_mime or ""),
            "image_caption": caption_text,
            "suppress_chat_log": bool(suppress_chat_log),
            "task_constraint": dict(task_constraint or {}),
            "task_metadata": dict(task_metadata or {}),
            **({"accepted_reply": accepted_reply} if accepted_reply else {}),
            "accepted_source_ref": dict(accepted_source_ref or {}),
            "accepted_source_row": (accepted_source_row if isinstance(accepted_source_row, AcceptedIngressRow)
                                    else dict(accepted_source_row or {})),
            "received_at": received_at,
            **({"_authenticated_inject": True} if _authenticated_inject is True else {}),
        })
        self.wake_updates()

    def _message_transport(self, chat_id, task_id, meta, role, system_type, *, local_only, is_progress):
        transport = {} if local_only else self.chat_transport(chat_id)
        if is_progress and meta.get("delegated_activity") and not local_only and not is_a2a_chat_id(chat_id):
            from ouroboros.chat_references import delegated_activity_transport

            routed = delegated_activity_transport(DATA_DIR, str(task_id or ""), transport, meta,
                                                  role=role, system_type=system_type)
            return routed is None, routed or {}
        return local_only, transport

    def snapshot_progress_route(self, chat_id, task_id, meta, role, system_type, *, local_only):
        """Capture the bridge's route and presentation before another inbound message changes them."""
        local, transport = self._message_transport(chat_id, task_id, meta, role, system_type,
                                                  local_only=local_only, is_progress=True)
        addressed = {"chat_id": meta.get("chat_id", chat_id)}
        stamp_project_thread(DATA_DIR, addressed)
        origin = message_origin(DATA_DIR, chat_id, task_id, event=meta) if not local and not is_a2a_chat_id(chat_id) else {}
        return local, deepcopy(transport), bool(addressed.get("project_thread")), origin

    def send_message(
        self,
        chat_id: int,
        text: str,
        parse_mode: str = "",
        ts: Optional[str] = None,
        is_progress: bool = False,
        task_id: str = "",
        progress_meta: Optional[Dict[str, Any]] = None,
        role: str = "",
        system_type: str = "",
        *,
        local_only: bool = False,
        committed_project_chat_id: Optional[int] = None, task_attempt: Optional[int] = None, progress_route=None,
        progress_log: Optional[dict] = None,
    ) -> Tuple[bool, str]:
        """Send text to UI, A2A subscribers, and host event stream.

        ``role``/``system_type`` (S3, additive): a host-authored SYSTEM receipt
        carries its typed role end to end — live WebSocket frame, CHAT_OUTBOUND
        skill event — so it can never be rendered as Ouroboros's own speech
        (Q4 non-mimicry). Absent = the historical assistant framing.
        A local-only publisher may pass its Project admission bound to the committed chat id;
        a live frame for that same room need not read the registry again. Only its socket frame carries ``task_attempt``.
        Mark the caller's log companion only on socket admission for this display audience.
        """
        # Text rides VERBATIM end to end: the live frame carries the same
        # bytes as the durable chat.jsonl row, and plain-vs-rich presentation
        # is the client's decision via the ``markdown`` flag (system rows
        # without it render escaped). The old best-effort strip here predated
        # that client contract and only made live diverge from history replay.
        message_ts = ts or utc_now_iso()
        meta = dict(progress_meta or {})
        if progress_route is None:
            local_only, transport = self._message_transport(chat_id, task_id, meta, role, system_type,
                                                            local_only=local_only, is_progress=is_progress)
        else:
            local_only, transport, project_thread, origin = progress_route  # empty transport is a captured route too
        if local_only:
            meta.pop("transport", None)
        if not local_only:
            with self._response_subs_lock:
                subs = [(sid, cb) for sid, (cid, cb) in self._response_subs.items()
                        if cid == chat_id and not is_progress]
            for sid, cb in subs:
                try:
                    cb(text)
                except Exception:
                    log.debug("A2A response callback error for sub %s", sid, exc_info=True)
        if self._broadcast_fn and not is_a2a_chat_id(chat_id):
            payload = {
                "type": "chat",
                "role": str(role or "") or "assistant",
                "content": text,
                "markdown": bool(parse_mode),
                "is_progress": bool(is_progress),
                "ts": message_ts,
                "task_id": str(task_id or ""),
                "chat_id": int(chat_id or 0),
                "transport": transport,
            }
            if system_type:
                payload["system_type"] = str(system_type)
            if meta:
                payload.update(meta)
            payload.update({"task_attempt": task_attempt} if type(task_attempt) is int and task_attempt >= 0 else {})
            # Last writer on the FINAL chat_id: meta cannot spoof/erase the stamp.
            payload.pop("project_thread", None)
            if progress_route is not None:
                if project_thread:
                    payload["project_thread"] = True
            elif local_only and committed_project_chat_id == chat_id == payload["chat_id"]:
                payload["project_thread"] = True
            else:
                stamp_project_thread(DATA_DIR, payload)
            if self.broadcast(payload) and progress_log is not None:
                progress_log["chat_row_companion"] = (payload["chat_id"], payload.get("project_thread") is True)
        if not local_only and not is_a2a_chat_id(chat_id):
            event = {
                "chat_id": int(chat_id or 0),
                "text": text,
                "markdown": bool(parse_mode),
                "is_progress": bool(is_progress),
                "ts": message_ts,
                "task_id": str(task_id or ""),
                "transport": transport,
            }
            if role:
                event["role"] = str(role)
            if system_type:
                event["system_type"] = str(system_type)
            if meta:
                event.update(meta)
                if "model_execution" in event:  # the owner's processing facts stay in the owner's own history
                    from ouroboros.lead_fact import owner_only_execution
                    event["model_execution"] = owner_only_execution(event["model_execution"])
            if progress_route is not None:
                event["message_origin"] = origin
            else:
                stamp_message_origin(DATA_DIR, event, chat_id=chat_id, task_id=task_id)
            publish_event(CHAT_OUTBOUND, event)
        return True, "ok"

    def send_routing_ack(
        self,
        chat_id: int,
        *,
        client_message_id: str,
        action: str,
        target: str = "",
        target_label: str = "",
        project_id: str = "",
        project_chat_id: int = 0,
        status: str = "accepted",
        options: Optional[List[Dict[str, Any]]] = None,
        attachment_manifest: Optional[List[Dict[str, Any]]] = None,
        routing_token: str = "",
        cause: str = "", reasoning_effort: str = "",
        project_name: str = "", target_task_ids=None, target_titles=None,
        source_row_address: Optional[str] = None, routing_notice_carrier: str = "", reply_to: Optional[Dict[str, Any]] = None, transport: Optional[dict] = None,
        local_only: bool = False,
    ) -> None:
        """Emit a typed routing receipt without creating an assistant bubble.

        Web consumes the WS annotation; non-Web skills receive the same additive typed envelope on
        their existing outbound subscription.  ``text`` stays empty and ``suppress_bubble`` is
        explicit, so legacy transports do not invent a human-visible mirror message.
        ``routing_notice_carrier`` names the selected carrier of the act's owner notice, this ACK or
        the System row (never delivery proof); ``reply_to`` is the owner message this ACK's notice answers, and
        ``transport`` where it answers him when not this chat's binding (``chat_references.decided_reply_address``).
        ``local_only`` as in ``send_message``: an agent's note came from no connector, so none hears its receipt.
        """
        payload = {
            "type": "message_annotation",
            "annotation_type": "routing_ack",
            "chat_id": int(chat_id or 0),
            "client_message_id": str(client_message_id or ""),
            "action": str(action or ""),
            "target": str(target or ""),
            "status": str(status or "accepted"),
            "suppress_bubble": True,
            "ts": utc_now_iso(),
        }
        if isinstance(source_row_address, str):  # "" is the host's stated "no row wears this" (chat_annotations)
            payload["source_row_address"] = source_row_address
        if target_task_ids is not None:
            payload.update(project_name=project_name, target_task_ids=list(target_task_ids), target_titles=list(target_titles or []))
        if str(target_label or ""):
            payload["target_label"] = str(target_label)
        if project_id and int(project_chat_id) > 0:
            payload.update(project_id=str(project_id), project_chat_id=int(project_chat_id))
        if str(routing_token or ""):
            # #198: the picker card's click identity; presentation-only frames without it stay text lines.
            payload["routing_token"] = str(routing_token)
        if str(cause or ""):
            # Q3=A: the host-owned owner-facing sentence for a refused act.
            payload["cause"] = str(cause)
        if str(reasoning_effort or ""):  # #1539: the start a New task picked from this card requests
            payload["reasoning_effort"] = str(reasoning_effort)
        if routing_notice_carrier in {"routing_ack", "system"}:
            payload["routing_notice_carrier"] = routing_notice_carrier
        if isinstance(reply_to, dict) and reply_to:
            payload["reply_to"] = dict(reply_to)
        if options is not None:
            payload["options"] = [dict(row) for row in options if isinstance(row, dict)]
        if attachment_manifest is not None:
            payload["attachment_manifest"] = [
                dict(row) for row in attachment_manifest if isinstance(row, dict)
            ]
        stored, held = None, {}
        if (
            str(status or "") == "needs_manual_target"
            and isinstance(options, list) and options
            and not is_a2a_chat_id(chat_id)
        ):
            # Owner decision 4=A (#198): the routing LLM must later ground a
            # plain "2" reply against EXACTLY the list the owner was shown, so
            # the rendered numbered list becomes a durable outbound history row
            # (type="routing_options"; web history skips it — the picker card
            # is its richer rendering there; Telegram renders its own copy).
            from ouroboros.project_dialogue import routing_option_label

            labels = [routing_option_label(row) for row in options]
            labels = [label for label in labels if label]
            if labels:
                # Mirror the push-transport rendering exactly (top 8 + tail):
                # a numbered Telegram reply grounds against THESE numbers.
                shown = labels[:8]
                lines = ["I couldn't pick a destination for the last message. Options:"]
                lines.extend(f"{index}. {label}" for index, label in enumerate(shown, 1))
                if len(labels) > len(shown):
                    lines.append(f"…and {len(labels) - len(shown)} more in the web chat.")
                # Written first: a skill's copy of the picker names this row, and a Reply to it quotes this list.
                stored, held = dialogue_retry.held_write(
                    log_chat, "out", int(chat_id or 0), 0, "\n".join(lines),
                    source="routing_picker", record_type="routing_options",
                )
        if self._broadcast_fn and not is_a2a_chat_id(chat_id):
            self._broadcast_fn(payload)
        if not local_only and not is_a2a_chat_id(chat_id):
            from ouroboros.chat_references import projection_fields
            publish_event(CHAT_OUTBOUND, {
                **(projection_fields(stored) if stored else held),
                **payload,
                "text": "",
                "transport": transport or self.chat_transport(chat_id),
            })

    def _publish_turn(self, topic: str, event: Dict[str, Any]) -> None:
        """Hand connectors one live row of the turn ``event["task_id"]``, with the address its answer takes
        (``chat_references.delivery_transport``); a ``program_turn``'s row is the app's alone, as ``local_only``."""
        from ouroboros.chat_references import delivery_transport, program_turn

        if not program_turn(DATA_DIR, event["task_id"]):
            transport = delivery_transport(DATA_DIR, self.chat_transport(event["chat_id"]), event["task_id"])
            publish_event(topic, {**event, "transport": transport})

    def _publish_media(self, chat_id, topic, frame, stored, held, carrier_fields):
        """Publish one row identity to the window and to the connector, with only its named carrier fields."""
        from ouroboros.chat_references import projection_fields

        shown = projection_fields(stored) if stored else held
        event = {**shown, **{key: frame[key] for key in (*carrier_fields, "chat_id", "task_id", "ts")}}
        if "caption" in event:  # the connector's caption and MIME have always been strings
            event.update(caption=str(event["caption"] or ""), mime=str(event["mime"] or ""))
        if "file_ref" in event:
            event["file_ref"] = dict(event["file_ref"])
        frame.update(shown)
        stamp_project_thread(DATA_DIR, frame)
        if self._broadcast_fn:
            self._broadcast_fn(frame)
        event["message_origin"] = message_origin(DATA_DIR, chat_id, event["task_id"])
        self._publish_turn(topic, event)

    def send_chat_action(
        self,
        chat_id: int,
        action: str = "typing",
        *,
        activity_id: str = "",
        client_message_id: str = "",
        phase: str = "thinking",
        kind: str = "",
    ) -> bool:
        """Send typing indicator to UI/event subscribers.

        ``kind`` is stamped only for registry-tracked direct turns
        (``direct_chat``); RUNNING queue roots are stamped ``managed_task`` at
        the event handler, and children and untracked tasks stay empty. The
        stamp is kept for wire compatibility only (no in-repo client reads it)
        and grants nothing: the web header never admits a typing frame into its
        live-activity set, into which only the /api/state census inserts. Telegram's
        native typing consumer ignores ``kind`` entirely.
        """
        if is_a2a_chat_id(chat_id):
            return True
        payload: Dict[str, Any] = {
            "type": "typing",
            "action": action,
            "chat_id": int(chat_id or 0),
        }
        stamp_project_thread(DATA_DIR, payload)
        if activity_id:
            payload["activity_id"] = str(activity_id)
        if client_message_id:
            payload["client_message_id"] = str(client_message_id)
        if phase:
            payload["phase"] = str(phase)
        if kind:
            payload["kind"] = str(kind)

        if self._broadcast_fn:
            self._broadcast_fn(payload)
        from ouroboros.chat_references import program_turn

        if program_turn(DATA_DIR, str(activity_id or ""), live_only=True):
            return True  # the app alone: no connector's people wait for this turn
        publish_event(CHAT_TYPING, {
            "chat_id": int(chat_id or 0),
            "action": str(action or ""),
            "activity_id": str(activity_id or ""),
            "client_message_id": str(client_message_id or ""),
            "phase": str(phase or "thinking"),
            "kind": str(kind or ""),
            "transport": self.chat_transport(chat_id),
        })
        return True

    def send_photo(
        self,
        chat_id: int,
        photo_bytes: bytes,
        caption: str = "",
        mime: str = "image/png",
        task_id: str = "",
        reply_attempt: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """Send photo to UI and host event subscribers."""
        if is_a2a_chat_id(chat_id):
            return True, "ok"
        download_url, download_url_compat = _chat_media_download_url(task_id, photo_bytes, mime)
        b64_str = base64.b64encode(photo_bytes).decode("ascii")
        msg = _with_durable_addresses({
            "type": "photo",
            "role": "assistant",
            "image_base64": b64_str,
            "mime": mime,
            "caption": caption,
            "ts": utc_now_iso(),
            "chat_id": int(chat_id or 0),
            "task_id": str(task_id or ""),
        }, download_url, download_url_compat)
        stored, held = dialogue_retry.held_write(
            log_chat, "out",
            int(chat_id or 0),
            _owner_id(),
            caption or "Photo attachment",  # uncaptioned, the host's label: no one's words name a writer
            ts=msg["ts"],
            task_id=str(task_id or ""), reply_attempt=reply_attempt if caption else None,
            record_type="photo", feed=True,
            on_stored=lambda receipt: msg.update(stored_history_id=f"chat:{receipt.seq}"),
            mime=str(mime or ""),
            download_url=download_url,
            download_url_compat=download_url_compat,
            caption=str(caption or ""),
        )
        self._publish_media(chat_id, CHAT_PHOTO, msg, stored, held, ("caption", "image_base64", "mime"))
        return True, "ok"

    def send_video(
        self,
        chat_id: int,
        video_bytes: bytes,
        caption: str = "",
        mime: str = "video/mp4",
        task_id: str = "",
        reply_attempt: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """Send video to UI and host event subscribers."""
        if is_a2a_chat_id(chat_id):
            return True, "ok"
        download_url, download_url_compat = _chat_media_download_url(task_id, video_bytes, mime)
        b64_str = base64.b64encode(video_bytes).decode("ascii")
        msg = _with_durable_addresses({
            "type": "video",
            "role": "assistant",
            "video_base64": b64_str,
            "mime": mime,
            "caption": caption,
            "ts": utc_now_iso(),
            "chat_id": int(chat_id or 0),
            "task_id": str(task_id or ""),
        }, download_url, download_url_compat)
        stored, held = dialogue_retry.held_write(
            log_chat, "out",
            int(chat_id or 0),
            _owner_id(),
            caption or "Video attachment",  # uncaptioned, the host's label: no one's words name a writer
            ts=msg["ts"],
            task_id=str(task_id or ""), reply_attempt=reply_attempt if caption else None,
            record_type="video", feed=True,
            on_stored=lambda receipt: msg.update(stored_history_id=f"chat:{receipt.seq}"),
            mime=str(mime or ""),
            download_url=download_url,
            download_url_compat=download_url_compat,
            caption=str(caption or ""),
        )
        self._publish_media(chat_id, CHAT_VIDEO, msg, stored, held, ("caption", "video_base64", "mime"))
        return True, "ok"

    def send_document(
        self,
        chat_id: int,
        file_bytes: bytes,
        filename: str = "file",
        caption: str = "",
        mime: str = "application/octet-stream",
        download_url: str = "",
        task_id: str = "",
        file_ref: Optional[Dict[str, Any]] = None,
        download_url_compat: str = "",
        reply_attempt: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """Send an arbitrary document/file to UI and host event subscribers."""
        if is_a2a_chat_id(chat_id):
            return True, "ok"
        if file_ref is not None:
            from ouroboros.gateway.files import resolve_task_file_reference
            try:
                resolve_task_file_reference(DATA_DIR, task_id or "interactive", file_ref)
                if file_bytes:
                    from hashlib import sha256
                    if len(file_bytes) != file_ref["size"] or sha256(file_bytes).hexdigest() != file_ref["sha256"]:
                        raise ValueError("inline document bytes disagree with the captured file")
            except (OSError, ValueError, TypeError) as exc:
                return False, f"Document source unavailable: {exc}"
            download_url = f"/api/tasks/{quote(task_id or 'interactive', safe='')}/artifacts/{quote(str(file_ref['path']), safe='')}"
        size_bytes = file_ref["size"] if file_ref is not None else len(file_bytes)
        b64_str = base64.b64encode(file_bytes).decode("ascii")
        safe_name = str(filename or "file")
        ts = utc_now_iso()
        msg = {
            "type": "document",
            "role": "assistant",
            "file_base64": b64_str,
            "mime": mime,
            "filename": safe_name,
            "caption": caption,
            "download_url": str(download_url or ""),
            "download_url_compat": str(download_url_compat or ""),
            "file_ref": dict(file_ref or {}),
            "size_bytes": size_bytes,
            "ts": ts,
            "chat_id": int(chat_id or 0),
            "task_id": str(task_id or ""),
        }
        stored, held = dialogue_retry.held_write(
            log_chat, "out",
            int(chat_id or 0),
            _owner_id(),
            # The default text is UTF-8 prose: a POSIX byte name is spelled by path_for_prose, while the
            # structured filename below and every wire frame keep the exact name as received.
            caption or f"📎 {path_for_prose(safe_name)}",  # uncaptioned, the host's label: no writer named
            ts=ts,
            task_id=str(task_id or ""), reply_attempt=reply_attempt if caption else None,
            record_type="document", feed=True,
            on_stored=lambda receipt: msg.update(stored_history_id=f"chat:{receipt.seq}"),
            filename=safe_name,
            mime=str(mime or ""),
            download_url=str(download_url or ""),
            caption=str(caption or ""),
            size_bytes=size_bytes,
            download_url_compat=download_url_compat,
        )
        self._publish_media(chat_id, CHAT_DOCUMENT, msg, stored, held, (
            "caption", "file_base64", "mime", "filename", "download_url", "download_url_compat", "file_ref",
        ))
        # Persist a compact chat row (NO base64) so the delivered document is
        # rebuilt on reload; the durable artifact download_url carries the bytes.
        return True, "ok"

    def send_links(
        self,
        chat_id: int,
        actions: List[Dict[str, str]],
        title: str = "",
        task_id: str = "",
        reply_attempt: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """Send validated HTTP(S) and place actions to UI and host event subscribers."""
        safe_title = str(title or "")[:240]
        if is_a2a_chat_id(chat_id):
            return True, "ok"
        try:
            validated = validate_link_actions(actions)
        except LinkActionsValidationError as exc:
            return False, str(exc)
        ts = utc_now_iso()
        msg = {
            "type": "links",
            "role": "assistant",
            "title": safe_title,
            "actions": validated,
            "ts": ts,
            "chat_id": int(chat_id or 0),
            "task_id": str(task_id or ""),
        }
        stored, held = dialogue_retry.held_write(  # only the sender's whole title names its writer: none for no title or a cut one
            log_chat, "out", int(chat_id or 0), _owner_id(), safe_title, ts=ts,
            task_id=str(task_id or ""), reply_attempt=reply_attempt if title and safe_title == title else None,
            record_type="links", feed=True, actions=validated, title=safe_title,
        )
        from ouroboros.sign_in_offers import note as note_sign_in_offers
        # Noted at the row's own time before anyone sees it: a sign-in begun from its button always begins after it.
        note_sign_in_offers(DATA_DIR, int(chat_id or 0), validated, at=ts)
        self._publish_media(chat_id, CHAT_LINKS, msg, stored, held, ("title", "actions"))
        return True, "ok"

    def send_quiz(
        self,
        chat_id: int,
        quiz_id: str,
        question: str,
        options: List[Dict[str, str]],
        stake: str = "",
        assumption: str = "",
        state: str = "open",
        task_id: str = "",
        wait_for_answer: bool = False,
        host_facts: str = "",
    ) -> Tuple[bool, str]:
        """Send an owner quiz card to the UI and host event subscribers.

        ``host_facts`` (the host's sentence under the question) rides the frame, the
        event and the chat row when non-empty; ``project_name`` rides the EVENT only."""
        if is_a2a_chat_id(chat_id):
            return True, "ok"
        qid = str(quiz_id or "").strip()
        if not qid:
            return False, "quiz_id is required"
        if not str(task_id or "").strip():
            # The card's answer path is task-addressed (decision_id
            # "quiz:{task_id}:{quiz_id}"): an anonymous quiz would render
            # buttons that cannot deliver anywhere.
            return False, "task_id is required"
        from ouroboros.owner_quiz import CLOSURE_FIELDS, question_delivery_projection, quiz_states, record_publication
        from supervisor.log_addressing import resolve_quiz_publication

        prior = quiz_states(DATA_DIR, str(task_id)).get(qid) or {}
        # Validation concerns the original ask, not its still-active wait. Both
        # timeout and terminal reconciliation retain wait_ended_at as evidence
        # that this required question was valid without an optional assumption.
        required_ask = bool(prior.get("wait_for_answer") or prior.get("wait_ended_at")) if prior else wait_for_answer
        try:
            payload = validate_quiz_payload(question, options, stake, assumption, wait_for_answer=required_ask)
        except QuizValidationError as exc:
            return False, str(exc)
        chat_id = resolve_quiz_publication(DATA_DIR, str(task_id), prior, chat_id)
        block = record_publication(DATA_DIR, str(task_id), qid, chat_id)
        if not block or "publication_chat_id" not in block:
            return False, "canonical quiz publication could not be persisted"
        chat_id = int(block["publication_chat_id"])
        state = str(block.get("state") or state)
        # A queued ask may arrive after answer, close or resumed waiting. Render
        # the same canonical card the decision ingress now validates.
        details = block.get("option_details") or []
        payload = {
            "question": str(block.get("question") or ""),
            "options": [{"label": str(label),
                         **({"detail": str(details[index])} if index < len(details) and details[index] else {}),
                         **({"recommended": True} if block.get("recommended_index") == index else {})}
                        for index, label in enumerate(block.get("options") or [])],
            "stake": str(block.get("stake") or ""), "assumption": str(block.get("assumption") or ""),
        }
        wait_for_answer = bool(block.get("wait_for_answer"))
        host_facts = str(block.get("host_facts") or host_facts or "")
        lifecycle = {key: block[key] for key in ("answered_index", "comment", "wait_ended_at", *CLOSURE_FIELDS) if key in block}
        if block.get("attachments"):  # a Telegram Reply's files as the card states them (no stored id, path or link)
            from ouroboros.chat_uploads import answer_files

            lifecycle["attachments"] = answer_files(block["attachments"])
        if delivery := question_delivery_projection(block):
            lifecycle["question_delivery"] = delivery
        materials = list(block.get("materials") or [])
        if block.get("presence_contact"):
            lifecycle["presence_contact"] = block["presence_contact"]
        if isinstance(block.get("secret_request"), dict):  # metadata only: its form is the app's own
            lifecycle["secret_request"] = dict(block["secret_request"])
        ts = utc_now_iso()
        msg = {
            "type": "quiz",
            "role": "assistant",
            "quiz_id": qid,
            "question": payload["question"],
            "wait_for_answer": bool(wait_for_answer),
            "options": payload["options"],
            "stake": payload["stake"],
            "assumption": payload["assumption"],
            "state": str(state or "open"),
            "ts": ts,
            "chat_id": int(chat_id or 0),
            "task_id": str(task_id or ""),
        }
        msg.update(lifecycle)
        if materials:
            msg["materials"] = materials
        if host_facts:
            msg["host_facts"] = str(host_facts)  # the envelope literal keeps constant keys (contract scan)
        stamp_project_thread(DATA_DIR, msg)
        project = None
        if msg.get("project_thread"):
            try:
                from ouroboros.projects_registry import list_reserved_projects

                project = next((row for row in list_reserved_projects(DATA_DIR)
                                if row.get("chat_id") == int(chat_id)), None)
            except Exception:
                log.debug("Quiz project lookup failed", exc_info=True)
        stored = log_chat(
            "out", int(chat_id or 0), _owner_id(), payload["question"], ts=ts,
            task_id=str(task_id or ""), record_type="quiz", feed=True,
            client_message_id=f"quiz_publication:{task_id}:{qid}", require_write=True,
            quiz={
                "quiz_id": qid,
                **lifecycle,
                **({"materials": materials} if materials else {}),
                "wait_for_answer": bool(wait_for_answer),
                **{key: payload[key] for key in ("options", "stake", "assumption")},
                "state": str(state or "open"),
                **({"host_facts": str(host_facts)} if host_facts else {}),
                "computer_offer": bool(block.get("computer_offer")),  # row-only provenance; no fingerprint
            },
        )
        from ouroboros.chat_references import projection_fields
        if stored:
            from ouroboros.room_appearances import frame_rooms  # a private contact's question: its Project's too
            msg.update(projection_fields(stored), **frame_rooms(DATA_DIR, stored))
            from ouroboros.owner_quiz import mark_published
            mark_published(DATA_DIR, str(task_id), qid)
            # The durable ask now exists. Expose its settled delivery fact, not
            # the pre-append snapshot carried by the history write above.
            if delivery := question_delivery_projection(quiz_states(DATA_DIR, str(task_id)).get(qid)):
                lifecycle["question_delivery"] = delivery
                msg["question_delivery"] = delivery
        if self._broadcast_fn:
            self._broadcast_fn(msg)
        from ouroboros.secret_requests import transport_hint

        self._publish_turn(CHAT_QUIZ, {
            **(projection_fields(stored) if stored else {}),  # its parts name its row: a Reply to one quotes it
            "message_origin": message_origin(DATA_DIR, chat_id, task_id),
            "chat_id": int(chat_id or 0),
            "wait_for_answer": bool(wait_for_answer),
            "quiz_id": qid,
            "task_id": str(task_id or ""),
            # A secret request reaches a transport as where to enter it, never as a card it could answer.
            "question": transport_hint(lifecycle["secret_request"]) if "secret_request" in lifecycle else payload["question"],
            "options": payload["options"],
            "stake": payload["stake"],
            "assumption": payload["assumption"],
            "state": str(state or "open"),
            "ts": ts,
            **lifecycle,
            **({"materials": materials} if materials else {}),
            **({"host_facts": str(host_facts)} if host_facts else {}),
            **({"project_name": str(project["name"])} if project and project.get("name") else {}),
        })
        if self._broadcast_fn and msg.get("project_thread"):
            try:
                from ouroboros.owner_quiz import quiz_states
                from ouroboros.project_dialogue import project_question_pointer

                pointer = project_question_pointer(msg, quiz_states(DATA_DIR, task_id).get(qid), project)
                if pointer:
                    frame = {
                        "type": "chat", "role": pointer["role"], "content": pointer["text"],
                        "ts": pointer["ts"], "system_type": pointer["system_type"],
                        "task_id": pointer["task_id"], "quiz_id": pointer["quiz_id"],
                        "quiz_state": pointer["quiz_state"], "project_id": pointer["project_id"],
                        "project_name": pointer["project_name"], "project_chat_id": pointer["project_chat_id"],
                        "chat_id": pointer["chat_id"], "is_progress": False, "markdown": False,
                        "owner_wait_state": pointer.get("owner_wait_state", ""),
                        "source_status": pointer.get("source_status", ""),
                    }
                    # The complete pointer row (ChatOutbound mirrors): present only when known.
                    for key in ("question", "options", "option_details", "stake", "assumption", "recommended_index",
                                "answered_index", "comment", "attachments", "wait_for_answer", "wait_ended_at",
                                "owner_wait_resume_reason", "host_facts", "materials", "closed_reason", "question_delivery",
                                "secret_request", "secret_outcome", "secret_save"):
                        if key in pointer:
                            frame[key] = pointer[key]
                    from ouroboros.chat_references import projected_reply_fields
                    frame.update(projected_reply_fields(DATA_DIR, 1, stored, projection_fields(stored)))
                    self._broadcast_fn(frame)
            except Exception:
                # The question is already delivered. History/activity reads heal
                # this derived view without another quiz or paid execution.
                log.debug("Project question pointer broadcast failed", exc_info=True)
        return True, "ok"

    def send_quiz_state(
        self,
        quiz_id: str,
        task_id: str,
        state: str,
        answered_index: Optional[int] = None,
        chat_id: int = 0,
        comment: Optional[str] = None,
        wait_for_answer: Optional[bool] = None,
        closed_reason: Optional[str] = None,
        closed_at: Optional[str] = None,
        closed_actor: Optional[str] = None,
        closed_request_id: Optional[str] = None,
        closed_by_task_id: Optional[str] = None,
        question_delivery: Optional[Dict[str, str]] = None,
        secret_outcome: Optional[Dict[str, Any]] = None,
        attachments: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Broadcast a quiz lifecycle update to already-rendered cards.

        A SEPARATE WS discriminator ("quiz_state", contracts mirror): the
        display path dedupes "quiz" frames by quiz_id+ts, so a state change
        must never masquerade as a new card. Durability lives in the
        owner_quiz task-result projection (history replay merges it) — this
        frame is the live half only, so a lost broadcast heals on reload.
        ``comment`` is the owner's recorded free-text answer (#471) and ``attachments``
        its Reply's files (``chat_uploads.answer_files``): the live card renders them
        exactly as the replayed one does; each absent when empty.
        """
        msg: Dict[str, Any] = {
            "type": "quiz_state",
            "quiz_id": str(quiz_id or ""),
            "task_id": str(task_id or ""),
            "state": str(state or ""),
            "ts": utc_now_iso(),
        }
        if closed_reason:
            msg["closed_reason"] = str(closed_reason)
        if closed_at:
            msg["closed_at"] = str(closed_at)
        if closed_actor:
            msg["closed_actor"] = str(closed_actor)
        if closed_request_id:
            msg["closed_request_id"] = str(closed_request_id)
        if closed_by_task_id:
            msg["closed_by_task_id"] = str(closed_by_task_id)
        if question_delivery:
            msg["question_delivery"] = dict(question_delivery)
        if isinstance(secret_outcome, dict) and secret_outcome:
            msg["secret_outcome"] = dict(secret_outcome)  # metadata only: no value exists here
        if answered_index is not None:
            msg["answered_index"] = int(answered_index)
        if str(comment or ""):
            msg["comment"] = str(comment)
        if attachments:
            msg["attachments"] = [dict(item) for item in attachments]
        if wait_for_answer is not None:
            # Additive: ``False`` after a bounded wait closed — the card stops saying
            # "waiting" while it stays answerable.
            msg["wait_for_answer"] = bool(wait_for_answer)
        if int(chat_id or 0):
            msg["chat_id"] = int(chat_id or 0)
        if self._broadcast_fn:
            try:
                self._broadcast_fn(msg)
            except Exception:
                log.debug("quiz_state broadcast failed", exc_info=True)
        # The WebSocket reaches only the SPA. Transport skills need the same
        # lifecycle fact to edit an already delivered card without a reload.
        from ouroboros.chat_references import program_turn

        if not program_turn(DATA_DIR, str(task_id or "")):  # no connector was shown that turn's card
            publish_event(CHAT_QUIZ_STATE, {**msg, "transport": self.chat_transport(chat_id)})

    def push_log(self, event: dict):
        """Stream append_jsonl events to UI."""
        if self._broadcast_fn and not is_a2a_chat_id(event.get("chat_id")):
            from supervisor.log_addressing import stamp_log_frame_audience

            # Task events arrive addressed. Main admits still-unaddressed logs under the legacy chat-0 default.
            frame = {"type": "log", "data": event, "chat_id": int(event.get("chat_id") or 0)}
            stamp_log_frame_audience(DATA_DIR, frame)
            self._broadcast_fn(frame)

    def ui_send(
        self,
        text: str,
        *,
        broadcast: bool = True,
        sender_session_id: str = "",
        client_message_id: str = "",
        suppress_chat_log: bool = False,
        image_base64: str = "",
        image_mime: str = "",
        image_caption: str = "",
        task_constraint: Optional[Dict[str, Any]] = None,
        task_metadata: Optional[Dict[str, Any]] = None,
        accepted_reply: Optional[Dict[str, Any]] = None,
        chat_id: int = 1,
        project_id: str = "",
        dispatch=None,
    ):
        """Accept a web UI message for the agent."""
        if broadcast:
            self.handle_web_message(text, sender_session_id=sender_session_id, client_message_id=client_message_id,
                                    image_base64=image_base64, image_mime=image_mime, image_caption=image_caption,
                                    task_metadata=task_metadata, chat_id=chat_id, project_id=project_id,
                                    dispatch=dispatch)
            return
        self.enqueue_local_message(
            text,
            suppress_chat_log=suppress_chat_log,
            accepted_reply=accepted_reply,
            task_constraint=task_constraint,
            task_metadata=task_metadata,
        )


def _send_markdown(chat_id, text, *, role="", system_type="", **transport):
    """Send rich text through the existing transport seam."""
    return get_bridge().send_message(chat_id, text, parse_mode="markdown", role=role, system_type=system_type,
                                     **transport) if text else (False, "empty")


def _live_message_meta(bridge_of, chat_id, task_id, meta, *, role, system_type, local_only, is_progress):
    from ouroboros.chat_references import live_transport, program_turn

    if not meta.get("reply_to"):
        meta.pop("reply_to", None)
    meta.pop("origin_reply", None)  # only the stored row needs this provenance for future room moves
    if meta.get("project_id") and meta.get("convertible_to_project"):
        meta["convertible_to_project"] = False
    if not local_only and not (is_progress and meta.get("delegated_activity")):
        local_only = not meta.get("reply_to_relay") and program_turn(
            DATA_DIR, task_id, live_only=is_progress and role == "system",
            root_task_id=meta.get("root_task_id") if meta.get("delegation_role") == "subagent" else "")
        if not local_only and "transport" not in meta and (carried := live_transport(
                DATA_DIR, meta, lambda: bridge_of().chat_transport(chat_id), task_id,
                role=role, system_type=system_type, is_progress=is_progress)):
            meta["transport"] = carried  # live only: a room's binding stays its own
    return local_only


def _live_notice(meta, text, role, system_type):
    if raw_notice := meta.pop("notice", None):  # authored/signed rows must not inherit a reader's line
        from ouroboros.host_notice import view  # only the live send offers a phrase the translation memory lacks

        meta.update(view({**meta, "text": text, "role": role or "assistant", "system_type": system_type,
                          "notice": raw_notice}, drive_root=DATA_DIR, record_misses=True))


def _offer_progress(offer, withdraw, row, text, meta, *, local_only, role, lineage):
    bridge = get_bridge()
    chat_id, task_id = row["chat_id"], row["task_id"]
    kind, fmt, ts = row["system_type"], row["format"], row["ts"]
    live = text.strip() not in ("", "\u200b")
    row, meta = deepcopy((row, meta))
    if live:
        # Equal, separately offered words must still name different physical progress rows.
        row["progress_offer_id"] = uuid4().hex
        local_only = _live_message_meta(lambda: bridge, chat_id, task_id, meta, role=role, system_type=kind,
                                        local_only=local_only, is_progress=True)
    route = bridge.snapshot_progress_route(chat_id, task_id, meta, role, kind, local_only=local_only)
    if live:
        row["progress_offer_project_thread"] = route[2]  # saved-row receipt uses the frozen display room

    def publish(receipt, *, pending=""):
        shown, frame = progress_projection(row, receipt, pending)
        try:
            if live:
                _live_notice(meta, text, role, kind)
                meta.update(shown)
                bridge.send_message(chat_id, text, parse_mode="markdown" if fmt == "markdown" else "", ts=ts,
                                    is_progress=True, task_id=task_id, progress_meta=meta,
                                    role=role, system_type=kind, progress_route=route, progress_log=frame)
        finally:
            # The progress writer still owns this one publication. The log is a companion only after
            # the socket accepted Chat; if it did not, the log remains the visible fallback.
            stream_progress_log(frame, project_thread=route[2])

    offer(row, publish, withdraw, lineage=lineage)


def terminal_project_room(root, row, facts=None) -> tuple[int, dict]:
    """One strict placement for a named send or Stop comparison. Only the sender needs the card's lineage."""
    meta = row.get("progress_meta") if isinstance(row.get("progress_meta"), dict) else {}
    task = row.get("task_id")
    parent = meta.get("parent_task_id") or row.get("parent_task_id") or (facts or {}).get("parent_task_id")
    root_id = meta.get("root_task_id") or row.get("root_task_id") or (facts or {}).get("root_task_id")
    try:
        with acquisition_budget(ACQUISITION_SLICE_SEC), published_transactions():
            rooms = RoomResolver(root, strict=True)
            bound = rooms(task, parent, root_id)
            return bound, dict(rooms.lineage(task)) if facts is not None and not parent else {}
    except StoreError:
        raise
    except Exception as exc:  # an unreadable reservation must never take the sender's display fallback
        raise StoreError(f"the Project room of task {task} is unavailable") from exc


def _wait_card_in_room(room: int, about: str) -> bool:
    """Whether the work a model refusal names (``about_work_task_id``) has its card in ``room``: there the page says
    the refusal inside that work's card (web/modules/chat_row_placement.js ``placedCardRow``), so the notice is a
    line of the card and never a message that makes the room unread (DESIGN "Unread"). The room is the sender's own
    rule — the nearest binding, then parents, then the root — and an unbound task's card is Main's. An unreadable
    read proves nothing: the line counts, as every reader shows it wherever it stands."""
    try:
        with acquisition_budget(ACQUISITION_SLICE_SEC):
            bound = RoomResolver(DATA_DIR, current=True)(about)
    except Exception:
        return False
    return (bound or WEB_UI_CHAT_ID) == room


def send_with_budget(chat_id: int, text: str, log_text: Optional[str] = None,
                     fmt: str = "",
                     is_progress: bool = False, task_id: str = "",
                     progress_meta: Optional[Dict[str, Any]] = None,
                     ts: Optional[str] = None,
                     role: str = "", system_type: str = "",
                     narration: Optional[bool] = None,
                     require_write: bool = False,
                     ensure_record_boundary: bool = False,
                     replay_delivery_id: str = "",
                     *, local_only: bool = False, reply_attempt: Optional[int] = None, task_attempt: Optional[int] = None,
                     offer_progress=None, withdraw_progress=None, progress_lineage=(), may_send=None,
                     resolve_terminal=None) -> Dict[str, Any] | bool:
    """Send an owner-visible row with one voice and timestamp for history and live.

    Narration True means model speech, False host speech; absent legacy rows keep
    their old reading. Normalize new host sends once so startup/restart/evolution,
    command replies and provider incidents do not become model card titles (#1011).
    Explicit narration (argument or progress_meta) wins. A named delivery is owed
    in the existing outbox and also requires a positive transport receipt. A
    required notice without one has one owner, its producer, which retries or
    records a failed write: it keeps the caller's wait and raises when unwritten.
    Return the selected destination so delivery receipts and mailbox handoffs
    retain this send's room even if task placement changes around the send.
    Replay records dispatch only after those writes, before transport; False
    means its outbox debt or the serving generation no longer permits transport. A generation that closes
    during the required append leaves its idempotent history row for the next serving generation.
    ``local_only``: the app alone hears it, as it hears every row of a ``program_turn`` except an answer to relayed
    words (``reply_to_relay``), which goes where they were said.
    ``reply_attempt``: the attempt that wrote these words, as their producer stamped the frame; the chat row alone.
    ``task_attempt``: the attempt whose answer this is (``source_task_attempt``): an answer's row and its owner's frame.
    ``progress_lineage``: extra ordering identities supplied by the bus, or None when its lineage is unknown.
    ``resolve_terminal``: read the current room and card lineage, or return None if Stop bars this send.
    """
    answer_attempt = task_attempt if type(task_attempt) is int and task_attempt >= 0 and not is_progress and role != "system" else None
    producer_owned = require_write and not (progress_meta or {}).get("delivery_id")
    with (contextlib.nullcontext() if producer_owned
          else acquisition_budget(0 if is_progress and not require_write else ACQUISITION_SLICE_SEC)), contextlib.ExitStack() as logs:
        st = load_state()
        owner_id = int(st.get("owner_id") or 0)
        _text = str(text or "")
        msg_ts = ts or utc_now_iso()
        meta = dict(progress_meta or {})
        for field in ("stored_history_id", "pending_row", "progress_offer_id", "progress_offer_project_thread", "chat_row_companion"):
            meta.pop(field, None)
        if is_progress:
            meta.pop("row_address", None)  # only this append's receipt may name the progress row
        progress_log = None
        if narration is not None:
            meta["narration"] = bool(narration)
        meta.setdefault("narration", False)
        from ouroboros.chat_references import answer_reference, projection_fields, visible_source_reply
        route_known = bool(task_id and DATA_DIR)
        direct = meta.get("_is_direct_chat") is True
        follows_placement = direct_activity_follows_placement(chat_id, meta, is_progress)
        final = TERMINAL_MESSAGE_ID.fullmatch(str(meta["delivery_id"])) if not is_progress and meta.get("delivery_id") else None
        named = final is not None and final["task"] == task_id
        if named:
            for field in ("chat_id", "task_id", "user_id", "role", "type", "direction", "system_type", "is_progress",
                          "project_thread", "logical_room_chat_id", "also_rooms", "room_revisions", "message_origin"):
                meta.pop(field, None)  # the frame must not replace the selected address when it merges metadata
        if route_known and system_type not in ROOM_FIXED_ROW_TYPES and (named or not direct or follows_placement):
            # Resolve once here for history, transport and the child's card. The handler checks Stop
            # against that same strict choice, even for a direct final.
            from ouroboros.store import StoreBusy

            try:
                with acquisition_budget(ACQUISITION_SLICE_SEC):  # bounded: a busy store never holds a send its full wait
                    if named and resolve_terminal is not None:
                        if (room := resolve_terminal()) is None:
                            return False
                        chat_id, lineage = room
                    elif named:
                        bound, lineage = terminal_project_room(DATA_DIR, {"task_id": task_id}, meta)
                        chat_id = bound or chat_id
                    elif follows_placement:  # direct is the carrier, not the room after a move; no lineage walk
                        chat_id = project_chat_for_task(DATA_DIR, task_id, strict=True) or chat_id
                        lineage = {}
                    else:
                        rooms = RoomResolver(DATA_DIR, current=True)
                        chat_id = rooms(task_id, meta.get("parent_task_id"), meta.get("root_task_id")) or chat_id
                        lineage = {} if meta.get("parent_task_id") else rooms.lineage(task_id)
                for key in ("parent_task_id", "root_task_id", "delegation_role"):
                    if lineage.get(key) and not meta.get(key):
                        meta[key] = lineage[key]
            except Exception as exc:
                # A named lookup runs entirely before effects. No failure here can authorize a fallback.
                unavailable = named or isinstance(exc, (StoreError, ValueError))
                busy = isinstance(exc, StoreBusy)
                if unavailable and (require_write or not is_progress):
                    detail = f"the room of task {task_id} cannot be read now"
                    refused = (StoreBusy(f"{detail}: {exc}", reason="contention") if busy
                               else StoreError(f"{detail} ({type(exc).__name__}: {exc})"))
                    refused.before_room_send = True  # no row, retry buffer or transport was touched
                    raise refused from exc
                if unavailable or (is_progress and (meta.get("delegated_activity") or offer_progress is not None)):
                    log.debug("progress frame of %s withheld: its room cannot be read now", task_id, exc_info=True)
                    return {"chat_id": 0, "withheld": "task_room_unreadable", **({"room_busy": True} if busy else {})}
                route_known = False
                log.debug("room rule failed for %s; the producer's address stands", task_id, exc_info=True)

        if not is_progress and task_id:
            display = {**meta, "chat_id": chat_id, "type": system_type, "direction": "system" if role == "system" else "out", "task_id": task_id}
            try:  # reads only: an answer whose source cannot be read now keeps its room and origin owed, unsent
                with acquisition_budget(ACQUISITION_SLICE_SEC):
                    answer_reference(DATA_DIR, meta, task_id, is_progress=is_progress, chat_id=chat_id,
                                     display_row=display, strict_transport=require_write and not local_only)
                if system_type == "project_completion_summary" and meta.get("reply_to"):
                    meta["reply_to"] = visible_source_reply(DATA_DIR, None, chat_id, reply=meta["reply_to"], display_row=display)
            except (OSError, StoreError, TypeError, ValueError) as exc:
                from ouroboros.store import StoreBusy

                detail = f"the answer source of task {task_id} cannot be read now"
                refused = (StoreBusy(f"{detail}: {exc}", reason="contention") if isinstance(exc, StoreBusy)
                           else StoreError(f"{detail} ({type(exc).__name__}: {exc})"))
                refused.before_room_send = True  # no row, retry buffer or transport was touched
                raise refused from exc
        if may_send is not None and not may_send():
            return False
        if is_progress and DATA_DIR:
            progress_record = {
                "ts": msg_ts,
                "type": "send_message",
                "task_id": task_id,
                "is_progress": True,
                "direction": "out", "chat_id": chat_id, "user_id": owner_id,
                "text": text if log_text is None else log_text,
                "content": _text,
                "format": fmt,
                "role": str(role or "") or "assistant",
                "system_type": str(system_type or ""),
            }
            progress_record.update({k: v for k, v in meta.items()  # an address is the live frame's alone
                                    if k not in ("convertible_to_project", "transport")})
            if progress_record.get("notice"):
                from ouroboros.host_notice import stored as stored_notice

                progress_record["notice"] = stored_notice(progress_record)
            if offer_progress is not None and not require_write and not meta.get("delivery_id"):
                _offer_progress(offer_progress, withdraw_progress, progress_record, _text, meta,
                                local_only=local_only, role=role, lineage=progress_lineage)
                return {"chat_id": chat_id}
            shown, progress_log = write_progress_projection(DATA_DIR, bound_dialogue_root(DATA_DIR), progress_record,
                                                            require_write=require_write)
            meta.update(shown)
        else:
            # A started or handed-over Project's row in Main is drawn as that work's portal (work_portal.js ``row``), a
            # card and no message: it never makes Main unread (DESIGN "Unread": where a row is shown decides).
            portal = chat_id == 1 and system_type in ("project_started", "project_handoff") and bool(
                task_id and meta.get("project_id"))
            # A refusal a work waits on names that work (``about_work_task_id``); where this room holds its card the
            # page says the refusal inside the card, so the line is card content and never makes the room unread.
            # Elsewhere — a Project work's portal in Main shows no lines — it stays the System line it is.
            about = str(meta.get("about_work_task_id") or "").strip()
            refusal = (system_type == "model_capability_notice" and bool(about)
                       and _wait_card_in_room(chat_id, about))
            feed = (_text.strip() not in ("", "\u200b") and not portal and not refusal
                    and not is_conversation_card_content(meta, system_type))  # a Stop's receipt counts

            from ouroboros.room_appearances import frame_project, frame_rooms

            def held_rooms(record, rooms):
                meta.update(also_rooms=rooms, **frame_project(DATA_DIR, record, rooms))

            stored, held = dialogue_retry.held_write(
                log_chat,
                # S3 (Q4): a typed SYSTEM row persists as direction="system", the
                # role history replay already maps to a system rendering — so the
                # receipt survives reload as system, never as Ouroboros's speech.
                "system" if role == "system" else "out",
                chat_id,
                owner_id,
                text if log_text is None else log_text,
                ts=msg_ts,
                fmt=fmt,
                source=str(meta.get("source") or ""),
                task_id=task_id, reply_attempt=reply_attempt, task_attempt=answer_attempt,
                record_type=system_type,
                message_meta={k: v for k, v in meta.items() if k != "convertible_to_project"} if meta else meta,
                require_write=require_write,
                ensure_record_boundary=ensure_record_boundary,
                feed=feed,
                on_stored=lambda receipt: meta.update(stored_history_id=f"chat:{receipt.seq}"),
                on_held_rooms=held_rooms,
            )
            meta.update(held)  # its name instead of an address while its write waits (dialogue_retry.held_write)

        if not is_progress and stored:
            answer_attempt = answer_attempt if stored.get("task_attempt") == answer_attempt else None  # what its row keeps
            if meta.get("terminal_origin") != stored.get("terminal_origin"):
                # A child's final saved before its row named its author answers a replay as stored: name none, as its reload.
                meta.pop("terminal_origin", None)
            rooms = frame_rooms(DATA_DIR, stored)
            meta.update(projection_fields(stored), **rooms, **frame_project(DATA_DIR, stored, rooms.get("also_rooms", [])))
        if _text.strip() in ("", "\u200b"):
            if progress_log is not None and (may_send is None or may_send()):
                stream_progress_log(progress_log)
            return {"chat_id": chat_id}
        # Read the bridge where the transport reads it: a missing one is that transport's refusal, after the row.
        local_only = _live_message_meta(get_bridge, chat_id, task_id, meta, role=role, system_type=system_type,
                                        local_only=local_only, is_progress=is_progress)
        _live_notice(meta, _text, role, system_type)
        if named:
            meta.pop("chat_id", None)  # a projection of an earlier stored row cannot redirect this transport

        transport = dict(ts=msg_ts, is_progress=is_progress, task_id=task_id, progress_meta=meta)
        if may_send is not None and not may_send():
            return False
        if replay_delivery_id:
            from supervisor.terminal_delivery import record_replay_dispatch

            if not record_replay_dispatch(DATA_DIR, replay_delivery_id, **({"may_send": may_send} if may_send else {})):
                return False
            if may_send is not None and not may_send():
                return False  # an already-recorded entry can outlive the generation; never start its transport
        if progress_log is not None:
            logs.callback(stream_progress_log, progress_log)  # no fallback may cross a pre-transport withdrawal
        try:
            local = {**({"local_only": True} if local_only else {}), **({"task_attempt": answer_attempt} if answer_attempt is not None else {})}
            if progress_log is not None:
                local["progress_log"] = progress_log
            if fmt == "markdown":
                receipt = _send_markdown(chat_id, _text, **transport, role=role, system_type=system_type, **local)
            else:
                receipt = get_bridge().send_message(chat_id, _text, **transport, role=role, system_type=system_type, **local)
            if meta.get("delivery_id"):
                ok, err = receipt
                if not ok:
                    raise MessageTransportError(f"message transport refused: {err}")
        except Exception as exc:
            raise MessageTransportError(str(exc)) from exc
        # log_chat returns the canonical row, including on duplicate. It can disagree with this transport call.
        recorded_room = (stored or {}).get("chat_id") if not is_progress and route_known else None
        return {"chat_id": chat_id, **({"resolved_chat_id": recorded_room}
                if type(recorded_room) is int and require_write and meta.get("delivery_id") else {})}
