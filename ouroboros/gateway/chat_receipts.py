"""Receipts of held rows: the address a message shown before its row was saved takes once it is.

While the dialogue store is busy a row waits in ``dialogue_retry``, and its live frame and ``CHAT_*`` event name it
``pending_row`` (``dialogue_retry.pending_key``), never an address. When a retry saves it, ``announce`` gives the
windows one ``chat_row_saved`` frame (``ChatRowSavedOutbound``), via the supervisor for a worker's save. It carries
the identity history gives that row, without its words, and no ``CHAT_*`` event, A2A reply or notification.
A window that missed the frame asks ``GET /api/chat/receipts`` (``ChatReceiptsResponse``):
at most ``MAX_KEYS`` exact names, each looked up at its own slot and answered only where the room's history shows
that row. The read writes nothing and marks nothing read.
"""
from __future__ import annotations

import asyncio
import pathlib
import re
from functools import cache
from typing import Any, Dict, List, Optional

from starlette.requests import Request
from starlette.responses import JSONResponse, Response

MAX_KEYS = 32  # a window's held rows in one read: a longer list is refused, never cut
_ROOM = re.compile(r"[1-9][0-9]{0,15}")  # a room history reads (``chat_id`` 1 .. 2**53 - 1)
# What history says of a row's identity (``chat_references.projection_fields``); a reference carries words: not here.
_IDENTITY = ("row_address", "row_client_message_id", "reply_author_label", "reply_author_default",
             "reply_excerpt_disabled", "room_revisions")


def receipt(root: Any, saved: Any, pending: str) -> Optional[Dict[str, Any]]:
    """The ``chat_row_saved`` facts of ``saved`` (the store's ``Receipt`` or ``Row``), the row ``pending`` names, as
    the room's history identifies it. None for a row history shows as no message of its own: a merge receipt's
    carrier, whose shown words history may rewrite and then leaves unaddressed (CLIENT_CONTRACT §5 Identity), so no
    address stands for words its row did not record, and a routing picker's list (its card is the window's)."""
    from ouroboros.chat_chain import row_address
    from ouroboros.chat_references import projection_fields
    from ouroboros.projects_registry import stamp_project_thread
    from ouroboros.room_appearances import frame_rooms

    row = saved.row
    if row.get("type") == "routing_options" or (
            row.get("card_row") == "reviews" and str(row.get("card_row_id") or "").startswith("merge-receipt:")):
        return None
    fields = projection_fields(row, progress=saved.stream == "progress")
    frame = {"type": "chat_row_saved", "pending_row": pending, "chat_id": row_address(row)["chat_id"],
             "ts": str(row.get("ts") or ""), "task_id": str(row.get("task_id") or ""),
             "stored_history_id": f"{saved.stream}:{saved.seq}",
             **{key: fields[key] for key in _IDENTITY if key in fields}, **frame_rooms(root, row, stamped_only=True)}
    project = row.get("progress_offer_project_thread") if saved.stream == "progress" and row.get("progress_offer_id") else None
    if type(project) is bool:
        if project:
            frame["project_thread"] = True
    else:
        stamp_project_thread(root, frame)
    return frame


def announce(root: Any, saved: Any, pending: str) -> None:
    """A confirmed drain has one offer: local bridge or the worker's already-bound bus."""
    from ouroboros.dialogue_retry import dialogue_root
    from ouroboros.utils import in_worker_process

    frame = receipt(root, saved, pending)
    if frame is None:
        return
    event = {"type": "chat_row_saved", "root_key": dialogue_root(root).key, "receipt": frame}
    if saved.stream == "progress" and saved.row.get("checkpoint_kind") == "service_stop":
        # Its live log follows task placement; the physical address in Reply cannot move with it.
        event["checkpoint_lineage"] = tuple(str(saved.row.get(key) or "") for key in ("parent_task_id", "root_task_id"))
    if in_worker_process():
        from supervisor.worker_chat_lane import forward_worker_event

        forward_worker_event(event)
        return
    from supervisor import message_bus as bus

    bridge = bus.try_get_bridge()
    if bridge is not None:
        broadcast_saved(bus.DATA_DIR, event, bridge.broadcast)


def broadcast_saved(root: Any, event: dict, broadcast) -> None:
    """Check this generation's store, then publish only the existing public receipt shape."""
    from ouroboros.gateway.history_contracts import ChatRowSavedOutbound
    from ouroboros.projects_registry import project_thread_chat_ids
    from ouroboros.store import acquisition_budget
    from supervisor.log_addressing import resolve_project_chat
    from supervisor.message_bus import bound_dialogue_root

    if root is None or event.get("root_key") != bound_dialogue_root(root).key:
        return
    data = event.get("receipt")
    if not isinstance(data, dict) or data.get("type") != "chat_row_saved":
        return
    frame = {key: data[key] for key in ChatRowSavedOutbound.__annotations__ if key in data}
    lineage = event.get("checkpoint_lineage")
    if isinstance(lineage, (tuple, list)) and len(lineage) == 2:
        with acquisition_budget(0):
            shown = resolve_project_chat(root, frame.get("task_id"), *lineage)
            if shown and shown in project_thread_chat_ids(root):
                frame["project_thread"] = True
                if shown != frame["chat_id"]:
                    frame["also_rooms"] = [shown]
    broadcast(frame)


def saved_receipts(data_dir: Any, chat_id: int, keys: List[str]) -> List[Dict[str, Any]]:
    """The receipts of ``keys`` (checked names) whose rows are saved and shown in room ``chat_id`` by its history's own
    rule (``history._make_thread_filter``, read strictly as an exact row's landing reads it): an unsaved, unknown or
    elsewhere row has no answer. The rule is read only once some name has a saved row; an unreadable store, registry
    or binding raises StoreError, never "not saved"."""
    from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
    from ouroboros.dialogue_retry import resolve_pending
    from ouroboros.gateway.history import _make_thread_filter, _stored_chat_id
    from ouroboros.project_dialogue import source_refs_for_project
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.room_archive import registry_reservations
    from ouroboros.store import StoreError

    found = [(key, entry) for key in keys if (entry := resolve_pending(data_dir, key)) is not None]
    if not found:
        return []
    projects = registry_reservations(data_dir)
    if projects is None:
        raise StoreError("Project registry unavailable")
    rooms = RoomResolver(data_dir, strict=True)

    @cache
    def origins():
        return source_refs_for_project(data_dir, chat_id, bindings=rooms.bindings)

    # The filter seeks origins only for possible owner rows otherwise outside this room.
    shows = _make_thread_filter(chat_id, projects, origins, rooms)
    answers = []
    for key, entry in found:
        row = {"is_progress": True, **entry.row} if entry.stream == "progress" else entry.row
        if is_a2a_chat_id(row.get("chat_id", 1)) or not shows(_stored_chat_id(row.get("chat_id"), 1), row):
            continue
        if (answer := receipt(data_dir, entry, key)) is not None:
            answers.append(answer)
    return answers


def make_chat_receipts_endpoint(data_dir: pathlib.Path):
    async def api_chat_receipts(request: Request) -> Response:
        """``ChatReceiptsResponse`` for ``chat_id`` and 1..``MAX_KEYS`` repeated ``pending`` names, read off the loop."""
        from ouroboros.dialogue_retry import parse_pending
        from ouroboros.gateway._helpers import request_profile_scope
        from ouroboros.store import StoreError, StoreMigrating

        params = request.query_params
        room, keys = params.get("chat_id") or "", list(dict.fromkeys(params.getlist("pending")))
        try:
            if not (_ROOM.fullmatch(room) and int(room) <= 2**53 - 1 and 0 < len(keys) <= MAX_KEYS):
                raise ValueError(f"receipts read one room (chat_id) and 1..{MAX_KEYS} pending names")
            for key in keys:
                parse_pending(key)
        except ValueError as exc:
            return JSONResponse({"error": str(exc), "reason_code": "invalid_receipts_request"}, status_code=400)
        try:
            answers = await asyncio.to_thread(saved_receipts, data_dir, int(room), keys)
        except (OSError, StoreError, ValueError) as exc:
            reason = "migrating" if isinstance(exc, StoreMigrating) else "history_source_unavailable"
            return JSONResponse({"error": reason, "reason_code": reason}, status_code=503)
        scope = request_profile_scope(request)
        return JSONResponse({"receipts": answers, **({"profile_scope": scope} if scope else {})})

    return api_chat_receipts


__all__ = ["MAX_KEYS", "announce", "broadcast_saved", "make_chat_receipts_endpoint", "receipt", "saved_receipts"]
