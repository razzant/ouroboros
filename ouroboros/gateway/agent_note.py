"""``POST /api/command``'s agent-note variant (#3873): a program's words for a room, under the author it declares.

A note is ``text`` and ``author: {kind: "agent", label}``, optionally with the Reply citation, the boot precondition,
one room target (``project_id``, ``chat_id`` or ``workspace_path``; none means Main), an ``idempotency_key`` and an
``origin`` return address. Other fields (including ordinary commands and owner controls) are refused before any note
effect. The existing Panic command retains priority in ``api_command``, outside the note parser. An older host reads
only ``cmd`` and cannot record a note as its owner's words. A ``workspace_path`` lands in the open Project whose
folder is that path or its closest ancestor (``project_facts.open_project_for_folder``), else in Main (an ambiguous
tie also goes to Main, naming the candidates); an explicit Project that is unknown is a 404, a closed one a 409 and
Projects that cannot be read a 503, never a silent Main fallback. A keyed note already accepted rejoins its first row
wherever the Projects have moved since (``_accept_routed``).
The host builds the author through its one constructor (``dialogue_provenance.recorded_author``, basis
``self_declared``), accepts the row durably (``message_ingress.accept_local_message``, its owed dispatch recovered
after a crash) and queues it as a message of that room. The same ``idempotency_key`` with the same note, character
for character, rejoins that row without a second dispatch; other words, another label spelling, Reply or ``origin``
are a 409 ``idempotency_conflict``. The note body is literal text and my human's words nowhere: never parsed as a
command, never owner activity, delivered to a running reader as an agent's note or opening an ordinary turn without
the owner door's stamp (``server_owner_routing``). ``origin`` is the note's own claim, kept on the row as data, never
authority. The answer names the recorded author, the row's address, the room, the routing, ``deduped`` and
``delivery``: ``queued`` once the saved row was handed to the queue, ``unconfirmed`` when a crash cut that handoff,
which nothing repeats (CLIENT_CONTRACT §15).
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import re
import uuid
from typing import Any, Optional

from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros.gateway._helpers import boot_precondition, json_error, request_drive_root, unopened_error

TARGET_FIELDS = ("project_id", "chat_id", "workspace_path")
NOTE_FIELDS = frozenset({"text", "author", "reply_to", "reply_excerpt", "if_boot", "idempotency_key", "origin",
                         *TARGET_FIELDS})
ORIGIN_FIELDS = {"program": 64, "session_id": 256, "session_title": 160, "workspace_path": 1024,
                 "correlation_id": 128, "hop": 2}
_KEY = re.compile(r"[A-Za-z0-9_.:@+-]{1,128}")


class NoteTargetError(ValueError):
    """Refused before writing: unusable folder, unknown room, conflict or unreadable Projects."""

    def __init__(self, message: str, status: int, reason_code: str, chat_id: Optional[int] = None) -> None:
        super().__init__(message)
        self.status, self.reason_code, self.chat_id = status, reason_code, chat_id


def note_request(body: Any) -> tuple[str, dict]:
    """``(text, recorded author)`` of a well-formed note, else ValueError saying what is wrong."""
    from ouroboros.dialogue_provenance import AGENT_AUTHOR, recorded_author
    from ouroboros.owner_mailbox import TASK_MESSAGE_MAX_CHARS

    extra = sorted(set(body) - NOTE_FIELDS) if isinstance(body, dict) else ["(not an object)"]
    if extra:
        raise ValueError(f"an agent note has no field {', '.join(extra)}")
    author, text = body.get("author"), body.get("text")
    if not isinstance(author, dict) or set(author) != {"kind", "label"} or author["kind"] != AGENT_AUTHOR:
        raise ValueError('author must be exactly {"kind": "agent", "label": "..."}')
    if not isinstance(text, str) or len(text) > TASK_MESSAGE_MAX_CHARS or not text.strip():
        raise ValueError(f"an agent note needs 1 to {TASK_MESSAGE_MAX_CHARS} characters of text")
    if not isinstance(body.get("reply_to", ""), str):
        raise ValueError("reply_to must be an address string")
    if sum(key in body for key in TARGET_FIELDS) > 1:
        raise ValueError("give at most one of project_id, chat_id and workspace_path")
    if "project_id" in body and (not isinstance(body["project_id"], str) or not body["project_id"].strip()):
        raise ValueError("project_id must be a non-empty string")
    if "chat_id" in body and (type(body["chat_id"]) is not int or body["chat_id"] < 1):
        raise ValueError("chat_id must be a positive integer")
    if "workspace_path" in body and (not isinstance(body["workspace_path"], str)
                                     or not os.path.isabs(body["workspace_path"])
                                     or b"\0" in os.fsencode(body["workspace_path"])):
        raise ValueError("workspace_path must be an absolute path")
    if "idempotency_key" in body and not (isinstance(body["idempotency_key"], str)
                                          and _KEY.fullmatch(body["idempotency_key"])):
        raise ValueError("idempotency_key must be 1-128 of A-Z a-z 0-9 _ . : @ + -")
    origin = body.get("origin", {})
    if not isinstance(origin, dict) or set(origin) - set(ORIGIN_FIELDS) or any(
            not isinstance(value, str) or len(value) > ORIGIN_FIELDS[key] for key, value in origin.items()):
        raise ValueError(f"origin holds only strings within their limits: {', '.join(ORIGIN_FIELDS)}")
    if "hop" in origin and not re.fullmatch(r"[0-9]{1,2}", origin["hop"]):
        raise ValueError("origin.hop must be one or two digits")
    return text, recorded_author(author["label"])


def _resolve_target(root: Any, body: dict) -> tuple[int, Optional[str], dict]:
    """``(chat_id, project_id, routing)`` of the room a note lands in."""
    from ouroboros import project_folders, work_domain
    from ouroboros.project_facts import explicit_project_id_ok, open_project_for_folder
    from ouroboros.projects_registry import get_reserved_project, project_of_room

    project = None
    try:
        if "project_id" in body:
            # Only the id itself names a Project: the registry's lookup would clean ``team/a`` into ``team-a``'s room.
            if explicit_project_id_ok(body["project_id"]):
                project = get_reserved_project(root, body["project_id"], strict=True)
            resolved = "explicit_project"
        elif "chat_id" in body:
            if body["chat_id"] == 1:
                return 1, None, {"resolved": "explicit_chat"}
            project = project_of_room(root, body["chat_id"])
            resolved = "explicit_chat"
        elif "workspace_path" in body:
            found = open_project_for_folder(root, body["workspace_path"])
            if not found["project"]:
                return 1, None, ({"resolved": "main_ambiguous", "candidates": found["candidates"]}
                                 if found["status"] == "ambiguous" else {"resolved": "main_no_match"})
            project, resolved = found["project"], f"workspace_{found['status']}"
        else:
            return 1, None, {"resolved": "main_default"}
    except (project_folders.NotAFolder, work_domain.WorkDomainRefused) as exc:
        raise NoteTargetError("Give a directory without forbidden links or name the Project. The note was not saved.",
                              400, "workspace_unusable") from exc
    except (OSError, ValueError, RuntimeError, OverflowError) as exc:
        raise NoteTargetError("The Projects cannot be read now; the note was not saved.", 503,
                              "projects_unreadable") from exc
    if not project:
        raise NoteTargetError("No such Project room.", 404, "project_not_found")
    if project.get("lifecycle", "active") != "active" or "closed" in project:
        raise NoteTargetError("That Project is closed; the note was not saved.", 409, "project_closed",
                              project.get("chat_id") if type(project.get("chat_id")) is int else None)
    return int(project["chat_id"]), str(project["id"]), {"resolved": resolved}


def _accept(bridge: Any, root: Any, text: str, author: dict, body: dict) -> dict:
    """The durable row, written before it is queued; a malformed Reply citation raises ValueError before any write."""
    return _accept_routed(bridge, root, text, author, body)[0]


def _accept_routed(bridge: Any, root: Any, text: str, author: dict,
                   body: dict) -> tuple[dict, bool, int, Optional[str], dict]:
    """``_accept`` with its landing: ``(row, deduped, chat_id, project_id, routing)``. A keyed note goes back to the
    room where the store's index of client message ids already holds its key, whatever the Projects did since, and
    lands there through the ingress itself, which compares it under its lock: the same words, label, Reply and
    ``origin`` rejoin (taking a dispatch still owed), anything else is a 409 ``idempotency_conflict``. A first landing
    re-reads that index under the ingress lock, so a retry routed elsewhere meanwhile rejoins the room that won
    instead of saving the key twice."""
    from supervisor.message_ingress import ClientMessageIdConflict, accept_local_message

    key = body.get("idempotency_key")
    message_id = f"agent-note:{key}" if key else f"agent-note-{uuid.uuid4().hex}"
    landed = _landing(root, message_id) if key else None
    for _ in range(2):
        # This door has no owner client: only the supplied citation and the note's own return data ride the metadata.
        metadata = {name: body[name] for name in ("reply_to", "reply_excerpt") if name in body}
        if body.get("origin"):
            metadata["agent_note_origin"] = dict(body["origin"])
        if landed is not None:
            chat_id, prior = landed
            project = _project_of(root, chat_id)
            project_id, routing = (str(project["id"]) if project else None), {"resolved": "rejoined"}
            if isinstance(prior.get("agent_note_routing"), dict) and prior["agent_note_routing"]:
                metadata["agent_note_routing"] = dict(prior["agent_note_routing"])  # the host's first routing
        else:
            chat_id, project_id, routing = _resolve_target(root, body)
            if routing["resolved"] == "main_ambiguous":
                metadata["agent_note_routing"] = routing

        written: list = []

        def first_landing(room: int = chat_id, written: list = written) -> None:  # under the ingress lock
            raced = _landing(root, message_id)
            if raced is not None and raced[0] != room:
                raise _Landed(raced)
            written.append(room)  # no row yet: this request writes the first one
        try:
            row, rejoined = accept_local_message(
                bridge, root, text, author=author, label_digest=_label_digest(body, author), chat_id=chat_id,
                user_id=0, source="web", client_message_id=message_id, task_metadata=metadata,
                before_accept=first_landing if key else None, room_echo=chat_id != 1)
        except _Landed as raced:
            landed = raced.landing
            continue
        except ClientMessageIdConflict as exc:
            raise NoteTargetError(f"idempotency_key already names another note: {exc}.", 409,
                                  "idempotency_conflict", chat_id) from None
        return row, bool(rejoined) or bool(key and not written), chat_id, project_id, routing
    raise RuntimeError("the note's key kept landing in another room")  # a second landing always rejoins


class _Landed(Exception):
    """The key's first row appeared in another room while this note was routed (raised under the ingress lock)."""

    def __init__(self, landing: tuple[int, dict]) -> None:
        super().__init__("landed elsewhere")
        self.landing = landing


def _project_of(root: Any, chat_id: int) -> Optional[dict]:
    from ouroboros.projects_registry import project_of_room

    try:
        return None if chat_id == 1 else project_of_room(root, chat_id)
    except (OSError, ValueError) as exc:  # the note is already saved: its retry is unconfirmed, never refused
        raise RuntimeError("the note's Project cannot be read") from exc


def _landing(root: Any, message_id: str) -> Optional[tuple[int, dict]]:
    """``(chat_id, row)`` of the room whose inbound row already carries this note's id, by the store's index of client
    message ids in every room (no registry state can hide it); two rooms holding the key is a conflict."""
    from ouroboros import dialogue_store

    rooms: dict = {}
    for found in dialogue_store.rows_by_client_id(root, message_id):
        if found.row.get("direction") == "in" and type(found.row.get("chat_id")) is int:
            rooms.setdefault(found.row["chat_id"], dict(found.row))
    if len(rooms) > 1:
        raise NoteTargetError("idempotency_key already names notes in more than one room.", 409,
                              "idempotency_conflict")
    return next(iter(rooms.items()), None)


def _label_digest(body: dict, author: dict) -> str:
    """The digest of a label ``recorded_author`` had to clean, so a retry is compared with the label as supplied while
    only the clean one is ever shown; ``""`` when the two are one string."""
    supplied = body.get("author", author)["label"]
    return "" if supplied == author["label"] else hashlib.sha256(
        supplied.encode("utf-8", "surrogatepass")).hexdigest()


def _receipt(bridge: Any, root: Any, text: str, author: dict, body: dict) -> dict:
    """The accepted note's answer. A retry that rejoined its row reads that row's dispatch fact: a handoff that a
    crash cut short is ``unconfirmed``, never ``queued`` (the store keeps that state and nothing replays it)."""
    from ouroboros.chat_chain import format_address, row_address
    from supervisor.message_ingress import dispatch_facts

    row, deduped, chat_id, project_id, routing = _accept_routed(bridge, root, text, author, body)
    handed = not deduped or (dispatch_facts(row, root) or {}).get("state") == "completed"
    return {"status": "ok", "accepted": True, "author": author, "row_address": format_address(row_address(row)),
            "delivery": "queued" if handed else "unconfirmed", "chat_id": chat_id, "project_id": project_id,
            "routing": routing, "deduped": deduped}


async def api_agent_note(request: Request, body: Any) -> JSONResponse:
    try:
        text, author = note_request(body)
    except ValueError as exc:
        return json_error(str(exc), 400, accepted=False)
    if (refused := boot_precondition(body)) is not None:
        return refused
    from supervisor.message_bus import try_get_bridge

    bridge = try_get_bridge()
    if bridge is None:
        return unopened_error(request.app.state, "Complete provider setup before leaving a note.")
    from ouroboros.store import StoreError

    try:
        receipt = await asyncio.to_thread(_receipt, bridge, request_drive_root(request), text, author, body)
    except NoteTargetError as exc:
        return json_error(str(exc), exc.status, accepted=False, reason_code=exc.reason_code)
    except ValueError as exc:  # the Reply it cites cannot be read or quoted
        return json_error(str(exc), 400, accepted=False)
    except (OSError, RuntimeError, StoreError):  # storage or queue custody may already have changed
        return json_error("Agent note acceptance is unconfirmed.", 503)
    return JSONResponse(receipt)
