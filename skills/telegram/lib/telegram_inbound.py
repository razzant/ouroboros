"""Inbound Telegram messages: accepted and pending Reply identity, and chat attachments (#668).

A photo rides inline (``image_base64``). A document, video, audio, voice or
video-note message is downloaded (within this integration's 10 MiB download
cap), parked in this skill's own state directory and relayed through
``/chat/inject`` ``attachments``. The host copies it into the same
``data/uploads`` store the browser paperclip uses and stages it for the task
like any other chat attachment; the parked copy is removed once the host has
answered. Media the bridge could not receive (over the cap, or a failed
download) travels as a pathless fact beside the sender's own caption:
``{name, mime, size?, unavailable: "too_large"|"download_failed", limit_bytes?}``
(``chat_uploads.delivery_ref``). The host records it on the same accepted row
with no bytes and no words, and the task reads its reason. Nothing here
transcribes or interprets the file.
"""

from __future__ import annotations

import base64
import contextlib
import mimetypes
import pathlib
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from .telegram_api import TelegramBindingChanged, TelegramDownloadTooLarge, _MAX_TELEGRAM_DOWNLOAD_BYTES
from .telegram_i18n import Index
from .telegram_poll_binding import InjectNotAccepted

_FILE_KINDS = ("document", "video", "audio", "voice", "video_note")
_DEFAULT_MIME = {"voice": "audio/ogg", "video_note": "video/mp4", "video": "video/mp4",
                 "audio": "audio/mpeg", "document": "application/octet-stream"}
# Telegram's own container per kind; ``mimetypes`` differs per OS (.oga/.ogg).
_DEFAULT_EXT = {"voice": ".ogg", "video_note": ".mp4", "video": ".mp4", "audio": ".mp3", "document": ""}
_UNSUPPORTED_KINDS = ("sticker", "animation", "location", "contact", "poll", "venue", "dice", "game",
                      "rich_message")  # a table the owner forwards back arrives so, without text

_TEXTS_EN = {
    "unsupported": "This kind of message isn't supported — send text, a photo, or a file (document, video, audio, voice).",
}
_TEXTS = Index("inbound", _TEXTS_EN, "refusals of files and message kinds the bridge cannot relay")


def _texts(lang: str) -> Mapping[str, str]:
    return _TEXTS[lang]


def _rich_words(rich: Any) -> str:
    """The words of one of Telegram's rich texts: a string, a list of them, or a node that styles its own ``text``."""
    if isinstance(rich, (list, tuple)):
        return "".join(map(_rich_words, rich))
    return _rich_words(rich.get("text")) if isinstance(rich, Mapping) else rich if isinstance(rich, str) else ""


def _passage(message: Mapping[str, Any]) -> tuple[str, bool]:
    """The part of the replied message that stands in his Reply, and whether he selected it himself."""
    quote = message.get("quote") if isinstance(message.get("quote"), Mapping) else {}
    words = str(quote.get("text") or "") or "\n".join(filter(None, map(_rich_words, quote.get("rich_texts") or ())))
    return words if words.strip() else "", bool(quote.get("is_manual"))


def selected_excerpt(message: Mapping[str, Any]) -> Dict[str, Any]:
    """The passage he selected of what he answers, as the host takes a Reply's excerpt (``reply_excerpt``): without a
    position, since Telegram counts its bubble, not the stored text. {} for none and for one Telegram added itself: that
    is no choice of his, and the host has the whole message."""
    words, chosen = _passage(message)
    return {"reply_excerpt": {"text": words, "start_utf16": None}} if words and chosen else {}


def told_with(message: Mapping[str, Any], address: str) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """What the owner's message says besides his words: ``(reply_excerpt field, transport.message)``, each empty when it
    says nothing. The passage he selected of a message the host holds (``address`` names its row) goes as his Reply's
    excerpt (``selected_excerpt``). The rest travels in Telegram's own fields for the host's one reader of them
    (``presence_message_facts``): who wrote a forwarded text, the message of another chat he answers, a passage no row
    stands for, and the addresses behind linked words."""
    facts: Dict[str, Any] = {}
    if origin := message.get("forward_origin"):
        facts["forward_origin"] = origin
    if isinstance(elsewhere := message.get("external_reply"), Mapping):
        facts["external_reply"] = {key: elsewhere[key] for key in ("origin", "chat", "message_id") if elsewhere.get(key)}
    held = address.startswith("row:")
    if not held and (passage := _passage(message)[0]):
        facts["quote"] = {"text": passage}
    typed = str(message.get("text") or "")
    lead = len(typed) - len(typed.lstrip())  # the bridge hands typed words on without their outer blanks
    for key, skipped in (("entities", lead), ("caption_entities", 0)):
        links = [{"type": "text_link", "offset": start, "length": end - start, "url": entity.get("url")}
                 for entity in message.get(key) or () if isinstance(entity, Mapping) and entity.get("type") == "text_link"
                 and type(entity.get("offset")) is int and type(entity.get("length")) is int
                 and (start := max(0, entity["offset"] - skipped)) < (end := entity["offset"] + entity["length"] - skipped)]
        if links:
            facts[key] = links
    return selected_excerpt(message) if held else {}, facts


def owner_client_id(bot: str, chat_id: int, message_id: int) -> str:
    return f"tg:{f'{bot}:' if bot else ''}{chat_id}:{message_id}"


def accepted_reply_target(root, bot: str, chat_id: int, message_id: int) -> dict | None:
    """Only this owner's accepted delivery can fix its earlier quote and anchor, including no quote."""
    from ouroboros.chat_references import TELEGRAM_SOURCE, proven_address
    from ouroboros.store import StoreError, acquisition_budget
    from supervisor.message_bus import accepted_chat_message

    if not message_id:
        return None
    client_id = owner_client_id(bot, chat_id, message_id)
    try:
        with acquisition_budget(0):
            accepted = accepted_chat_message(root, chat_id, client_id)
    except (OSError, StoreError) as exc:
        # This lookup did not answer; a newly chosen quote could conflict with an earlier acceptance.
        raise InjectNotAccepted("Previous Telegram acceptance could not be read") from exc
    if accepted is None:
        return None
    if (accepted.get("source") != TELEGRAM_SOURCE or accepted.get("client_message_id") != client_id
            or (bot and proven_address(accepted).get("bot_id") != bot)):
        return {"address": "", "unavailable": True}
    reply = accepted.get("reply_to")
    address = str(reply.get("address") or "") if isinstance(reply, dict) else ""
    if address.startswith("row:") and isinstance(digest := reply.get("row_sha256"), str) and digest:
        address = address.rsplit("#", 1)[0] + "#" + digest
    target = {"address": address}
    transport = accepted.get("transport")
    if isinstance(transport, dict) and transport.get("owner_message_id") == message_id:
        target.update(child=transport.get("reply_child_task_id"), card_message_id=transport.get("reply_card_message_id"))
    return target


def pending_reply_address(root, record: dict, log) -> tuple[str, int]:
    """Read one delayed original. A physical chat 0 progress row needs a proven visible Project."""
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID, WEB_UI_CHAT_ID
    from ouroboros.dialogue_retry import resolve_pending
    from ouroboros.store import StoreBusy, StoreError, StoreMigrating, acquisition_budget

    try:
        with acquisition_budget(0):
            original = resolve_pending(root, record["pending_row"])
            if original is None:
                return "", 0
            room = original.row.get("chat_id")
            if type(room) is not int or room < HIDDEN_CHAT_ID or room != record.get("chat_id"):
                return "", 0  # a row outside the published room is not the one this bot showed
            project_room = 0
            if room == HIDDEN_CHAT_ID:
                if getattr(original, "stream", None) != "progress":
                    return "", 0
                from ouroboros.chat_references import history_row_destination
                from ouroboros.project_admission import reserved_rooms
                from ouroboros.projects_registry import RoomResolver

                reservations = reserved_rooms(root)
                rooms = RoomResolver(root, strict=True, reserved={row["id"]: row for row in reservations})
                project_ids = {row["chat_id"] for row in reservations}
                destination = history_row_destination(root, original.row, WEB_UI_CHAT_ID, project_ids, [], rooms)
                if destination["state"] != "moved":
                    return "", 0  # no owner-visible Project, including a retired one
                project_room = destination["chat_id"]
    except (StoreBusy, StoreMigrating) as exc:
        raise InjectNotAccepted("Telegram reply source could not be read yet") from exc
    except (OSError, StoreError, ValueError):
        log("warning", "Telegram reply source could not be read; its exact quote is unavailable.")
        return "", 0
    address = row_address(original.row)
    # Ingress accepts the full digest. Keep the pending key's exactness across the second read.
    return format_address(address).rsplit("#", 1)[0] + "#" + address["row_sha256"], project_room


def pending_work_reference(root, bot: str, chat_id: int, record: dict) -> tuple[str, int | None]:
    """The fallback address and expected room: 0 stays ordinary, None refuses, a Project can only narrow ingress."""
    from ouroboros.chat_references import resolve_reply, telegram_reply_room
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID, is_project_chat_id
    from ouroboros.dialogue_retry import parse_pending
    from ouroboros.project_admission import reserved_project_for_chat
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.room_membership import TARGET_NONE, reply_target_home
    from ouroboros.store import StoreBusy, StoreError, StoreMigrating, acquisition_budget

    ordinary, unavailable = ("", 0), ("", None)
    room = record.get("chat_id")
    if type(room) is not int:
        return unavailable
    if room < HIDDEN_CHAT_ID:
        return ordinary
    hidden = room == HIDDEN_CHAT_ID
    if hidden:
        try:
            if parse_pending(record["pending_row"])[:2] != ("progress", HIDDEN_CHAT_ID):
                return ordinary
        except ValueError:
            return ordinary
    # A pinned host receipt's task is its subject, not the work the owner is replying to.
    if reply_target_home({**record, "type": record.get("kind")}) == TARGET_NONE:
        return ordinary
    task = str(record.get("task_id") or record.get("child_task_id") or "")
    address = f"task:{task}" if task else ""
    shown = record.get("also_rooms") or ()
    try:
        with acquisition_budget(0):
            if is_project_chat_id(room) and room != chat_id:
                project = reserved_project_for_chat(root, room)
                if project or record.get("connector_conversation") is not True:
                    return (address, room) if bot and address and project.get("lifecycle") == "active" else unavailable
                # A proved connector conversation can share the numeric range, not a Project reservation.
            if not task:
                collision = room == chat_id and is_project_chat_id(room) and reserved_project_for_chat(root, room)
                return unavailable if shown or collision else ordinary
            ref = resolve_reply(root, address, strict_transient=True)
            if ref.get("unresolved"):
                # A known binding or appearance cannot be silently dropped when its producer cannot be read.
                return unavailable if shown or RoomResolver(root, strict=True)(task) else ordinary
            target, decided = telegram_reply_room(root, ref, chat_id)
            # The host decides the work's room, including its collision proof. An appearance can only narrow it.
            if not decided or target is None or (target and not bot) or (shown and target not in shown):
                return unavailable
            return ordinary if hidden and not target else (address, target)
    except (StoreBusy, StoreMigrating) as exc:
        raise InjectNotAccepted("Telegram reply routing could not be read yet") from exc
    except (OSError, ValueError, StoreError):
        return unavailable


def _size(media: Dict[str, Any]) -> Optional[int]:
    """Telegram's announced ``file_size``; ``None`` when it announced none (0 is a true empty file)."""
    size = media.get("file_size")
    return size if type(size) is int and size >= 0 else None


def photo_media(photo: Any) -> Optional[Dict[str, Any]]:
    """The largest PhotoSize as one media item, or ``None`` without a file id."""
    file_id = str((photo or {}).get("file_id") or "").strip() if isinstance(photo, dict) else ""
    return {"kind": "photo", "file_id": file_id, "name": "photo.jpg", "mime": "image/jpeg",
            "size": _size(photo)} if file_id else None


def inbound_file(message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Describe the ONE downloadable file of a message, or ``None``: ``{"kind", "file_id", "name", "mime", "size"}``."""
    for kind in _FILE_KINDS:
        media = message.get(kind)
        if not isinstance(media, dict):
            continue
        file_id = str(media.get("file_id") or "").strip()
        if not file_id:
            return None
        mime = str(media.get("mime_type") or "").strip() or _DEFAULT_MIME[kind]
        name = pathlib.PurePosixPath(str(media.get("file_name") or "").strip()).name
        if not name or name in {".", ".."}:
            ext = _DEFAULT_EXT[kind] if mime == _DEFAULT_MIME[kind] else (
                mimetypes.guess_extension(mime) or _DEFAULT_EXT[kind])
            name = f"{kind}_{file_id[-8:]}{ext}"
        return {"kind": kind, "file_id": file_id, "name": name, "mime": mime, "size": _size(media)}
    return None


def unsupported_kind(message: Dict[str, Any]) -> bool:
    return any(message.get(kind) for kind in _UNSUPPORTED_KINDS)


def unsupported_text(lang: str) -> str:
    return _texts(lang)["unsupported"]


@dataclass
class Received:
    """One media item in hand: its ``/chat/inject`` fields and, for a file, the copy parked in this skill's state dir for
    the host to copy; an inline photo has none."""

    file_id: str
    fields: Dict[str, Any]
    path: Optional[pathlib.Path] = None

    def cleanup(self) -> None:
        if self.path is not None:
            with contextlib.suppress(OSError):
                self.path.unlink()


_waiting: Dict[str, Received] = {}  # the media of the message the host has not taken yet


@contextlib.contextmanager
def handed_over(received: Optional[Received]):
    """While the host is given a message and its media: it copies a file as it takes them. What it has not taken yet
    (``InjectNotAccepted``) waits for the next delivery: received again each time, it would cost its size, or fail."""
    waits = False
    try:
        yield
    except InjectNotAccepted:
        waits = True
        raise
    finally:
        if received is not None and waits:
            _waiting[received.file_id] = received
        elif received is not None:
            received.cleanup()


def _unavailable(info: Dict[str, Any], reason: str) -> Dict[str, Any]:
    """The pathless fact of media that did not arrive: its name, type, announced size and why."""
    return {"name": info["name"], "mime": info["mime"], "unavailable": reason,
            **({"size": info["size"]} if info["size"] is not None else {}),
            **({"limit_bytes": _MAX_TELEGRAM_DOWNLOAD_BYTES} if reason == "too_large" else {})}


async def receive_media(api, client, info: Dict[str, Any], *, park_photo: bool = False,
                        ) -> tuple[Dict[str, Any], Optional[Received]]:
    """``/chat/inject`` fields for one media item: the inline photo, the parked file's spec, or the fact of why
    nothing was received. Only a failed fetch is such a fact: a changed token still ends the update, and a
    failure to park or hand over the received bytes stays a delivery error. Bytes count only when complete:
    a body shorter or longer than Telegram's announced size is a failed download; an announced 0 is a true
    empty file. ``park_photo``: a photo is parked as a file too, for ``/chat/decision``, which takes no inline image."""
    for kept in [_waiting.pop(key) for key in list(_waiting)]:
        if kept.file_id == info["file_id"] and (kept.path.exists() if kept.path else not park_photo):
            return kept.fields, kept
        kept.cleanup()  # its message was given up meanwhile
    size = info["size"]
    fetch = client.download_photo if info["kind"] == "photo" else client.download_file
    try:
        if size is not None and size > _MAX_TELEGRAM_DOWNLOAD_BYTES:
            return {"attachments": [_unavailable(info, "too_large")]}, None
        received = await fetch(info["file_id"])
    except TelegramBindingChanged:
        raise
    except TelegramDownloadTooLarge:
        return {"attachments": [_unavailable(info, "too_large")]}, None
    except (RuntimeError, OSError):
        return {"attachments": [_unavailable(info, "download_failed")]}, None
    content = base64.b64decode(received[0]) if info["kind"] == "photo" else received
    if size is not None and len(content) != size:
        return {"attachments": [_unavailable(info, "download_failed")]}, None
    if info["kind"] == "photo" and not park_photo:
        photo = Received(info["file_id"], {"image_base64": received[0], "image_mime": received[1]})
        return photo.fields, photo
    inbox = pathlib.Path(api.get_state_dir()) / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    # Display names are transport metadata, never native filesystem paths.
    path = inbox / uuid.uuid4().hex
    path.write_bytes(content)
    spec = {"path": str(path), "name": str(info["name"]), "mime": str(info.get("mime") or "")}
    parked = Received(info["file_id"], {"attachments": [spec]}, path)
    return parked.fields, parked
