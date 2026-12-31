"""``memory_mark``: a bookmark in my own words on a chronicle record, a chat row, a task or a retained source.

An optional quote must be an exact substring of that target. Marks are placed, change their visible detail and are
released with a reason; nothing here decides whether one still holds. How a view draws them: ``memory_view_marks``;
the action a mark is tied to and the changes a running work is told: ``mark_anchors``.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ouroboros import chat_chain
from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES, ChronicleStore, ChronicleWriteUnconfirmed, is_late_review_mark
from ouroboros.dialogue_provenance import quote_parts, quote_words, render_row_text, wordless_reaction
from ouroboros.knowledge import focus_signature
from ouroboros.mark_anchors import anchor_problem
from ouroboros.memory_view_marks import mark_sources, named_marks
from ouroboros.tools.chronicle_coverage import (_NotActivated, _arg_error, _failure, _not_activated, _published, _refused,
                                                _reply, _room, _root, _source_bytes, _unconfirmed_write, _writing_store)
from ouroboros.tools.registry import ToolEntry
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

ALSO = "marks on the same target or act, or naming the same note; unchanged, each stands until I release it"
NONE_BESIDE = "no other mark shares its target, its act or a note it names; the same matter in other words is not compared"


def _source_texts(ctx: Any, root: Path, ref: Dict[str, Any]) -> List[str]:
    """A retained source as text, plus every string inside it when it is JSON."""
    text = _source_bytes(ctx, root, ref)[0].decode("utf-8", errors="replace")
    texts = [text]
    try:
        stack = [json.loads(text)]
    except ValueError:
        return texts
    while stack:
        value = stack.pop()
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
    return texts


def _task_final_quote_parts(root: Path, task_id: str) -> tuple[str, ...]:
    """The task's last own words, a quiz's fields apart; skip known host cards, not quizzes of unknown authorship."""
    from ouroboros.answer_facts import question_parts  # D15->D09 is lazy-only

    final = ()
    for _address, row, _pos in chat_chain.iter_rows(root):
        if (str(row.get("task_id") or "") == task_id and str(row.get("direction") or "") in ("out", "outgoing")
                and not wordless_reaction(row)):
            if row.get("type") != "quiz":
                final = (quote_words(row, root),)
            elif (parts := question_parts(row, root)) != ():
                final = parts or ()
    return final


def _mark_target(ctx: Any, root: Path, store: ChronicleStore, a: Dict[str, Any]) -> Tuple[Any, Optional[str], str]:
    """``(target_ref, default room or None, refusal reason or "")``; the quote is checked here or by the store."""
    quote = a["quote"]
    if a["node_id"]:
        record = store.get(str(a["node_id"]))
        if record is None:
            return None, None, "target_missing"
        return {"kind": "chronicle", "id": record["id"]}, record["room_id"], ""
    if a["address"]:
        row, found = chat_chain.resolve_row(root, a["address"])
        if row is None:
            return None, None, str(found.get("status") or "row_missing")
        if quote and not any(quote in part for part in quote_parts(row, root)):
            return None, None, "quote_mismatch"
        return found["address"], None, ""
    if a["task_id"]:
        if quote and not any(quote in part for part in _task_final_quote_parts(root, str(a["task_id"]))):
            return None, None, "quote_mismatch"
        return {"kind": "task", "task_id": str(a["task_id"])}, None, ""
    ref = a["source_ref"]
    if not isinstance(ref, dict):
        raise ValueError("source_ref is a retained source reference object")
    if quote and not any(quote in text for text in _source_texts(ctx, root, ref)):
        return None, None, "quote_mismatch"
    return ref, None, ""


def _release_marks(ctx: Any, store: ChronicleStore, author: Dict[str, Any], ids: Any, reason: str) -> str:
    if (not isinstance(ids, list) or not ids or any(not isinstance(item, str) or not item.strip() for item in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("release_ids is a non-empty array of distinct mark ids")
    released, refused, unconfirmed = [], [], []
    for mark in ids:
        try:
            result = store.release_mark(mark, author, reason)
        except ChronicleWriteUnconfirmed as exc:
            unconfirmed.append({"id": mark, "record_ids": exc.record_ids, "detail": str(exc)})
            continue
        except (OSError, sqlite3.Error) as exc:
            refused.append({"id": mark, "reason": "unavailable", "detail": str(exc)})
            continue
        if result.ok:
            released.append(mark)
        else:
            refused.append({"id": mark, "reason": result.reason, "detail": result.detail})
    issue = "write_unconfirmed" if unconfirmed else refused[0]["reason"] if refused else ""
    return _reply(ctx, {"ok": not issue, "operation": "mark_release", "released_ids": released, "refused": refused,
                        "unconfirmed": unconfirmed, "reason": ("partial" if released else issue) if issue else "saved",
                        "resident_marks": _resident_marks(ctx)},
                  code="TOOL_REPORTED_FAILURE" if issue else "OK",
                  meta={"memory_mark_ids": released, "memory_mark_operation": "mark_release",
                        **({"operation_outcome": "unknown"} if unconfirmed else {})})


def _memory_mark(ctx: Any, text: str = "", node_id: str = "", address: str = "", task_id: str = "",
                 source_ref: Any = None, quote: Optional[str] = None, room_id: Any = None, scope: str = "room",
                 mark_id: str = "", visibility: str = "", release_ids: Any = None, reason: str = "",
                 anchor: Any = None) -> str:
    from ouroboros.tools.recent_tasks import RetainedFocusForbidden  # D15->D05 is lazy-only

    try:
        root = _root(ctx)
        store, author = _writing_store(ctx, root), focus_signature(ctx)
        if release_ids is not None:
            if any((mark_id, visibility, node_id, address, task_id, source_ref, text, quote, anchor)):
                return _arg_error(ctx, "release_ids takes only one reason, without a mark target or view change")
            return _release_marks(ctx, store, author, release_ids, str(reason or ""))
        if mark_id:
            result = store.set_mark_view(str(mark_id), str(visibility or ""), author, str(reason or ""))
        else:
            if sum(bool(target) for target in (node_id, address, task_id, source_ref)) != 1:
                return _arg_error(ctx, "a mark names exactly one target: node_id, address, task_id or source_ref")
            if quote is not None and (not isinstance(quote, str) or not quote):
                return _arg_error(ctx, "quote is an exact non-empty substring of the target")
            if anchor is not None and (problem := anchor_problem(anchor)):
                return _arg_error(ctx, problem)
            target, room, refusal = _mark_target(ctx, root, store, {
                "node_id": node_id, "address": address, "task_id": task_id, "source_ref": source_ref, "quote": quote})
            if refusal:
                return _refused(ctx, refusal, "the target does not resolve" if refusal != "quote_mismatch"
                                else "the quote is not an exact substring of the target")
            if room_id is not None and str(room_id).strip() != "":
                room = str(room_id).strip()
            result = store.mark(target, str(text or ""), author, room_id=room or _room(ctx, root, None),
                                scope=str(scope or "room"), quote=quote, anchor=anchor, quote_verified=True)
    except _NotActivated as exc:
        return _not_activated(ctx, exc)
    except RetainedFocusForbidden as exc:
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=str(exc)))
    except ChronicleWriteUnconfirmed as exc:
        return (_unconfirmed_write(ctx, "mark_view", exc, mark_id=str(mark_id)) if mark_id
                else _unconfirmed_write(ctx, "mark", exc))
    except ValueError as exc:
        return _arg_error(ctx, str(exc))
    except (OSError, sqlite3.Error) as exc:
        return _failure(ctx, exc)
    if not result.ok:
        return _published(ctx, result)
    record = result.record or {}
    mark = str(record.get("target_id") or record.get("id") or "")
    return _reply(ctx, {"ok": True, "reason": result.reason, "operation": record.get("kind"), "mark_id": mark,
                        "room_id": record.get("room_id"), "scope": record.get("scope"),
                        "visibility": record.get("visibility"), "sequence": record.get("sequence"),
                        "resident_marks": _resident_marks(ctx),
                        **(_beside(root, ChronicleStore(root), record) if record.get("kind") == "mark" else {})},
                  meta={"memory_mark_id": mark, "memory_mark_operation": str(record.get("kind") or "")})


def _beside(root: Path, store: ChronicleStore, record: Dict[str, Any]) -> Dict[str, Any]:
    """What the mind should have before its eyes the moment it has placed a mark: my human's message whole where the
    mark quotes only a part of it or nothing, and the marks that already stand on the same thing. The mark is saved:
    what cannot be read here is named, never an error."""
    try:
        focus, target = record["author"].get("focus") or {}, record["target_ref"]
        others = _also_standing(root, record, store.active_marks(  # a helper names those of its own room and the global ones
            focus.get("room_id") if focus.get("role") in DELEGATED_FOCUS_ROLES else None))
        source = mark_sources(root, [record]).get(str(target.get("row_sha256") or ""), {}) if target.get("kind") == "chat_row" else {}
        whole = ""
        if source.get("human") and (row := chat_chain.resolve_row(root, target)[0]) is not None:
            squeezed = ["".join(part.split()) for part in source["parts"]]
            if not row.get("text_placeholder") and (source["pressed"] or squeezed and ["".join(str(record.get("quote") or "").split())] != squeezed):
                whole = render_row_text(row, root=root, addressed=True)
        return {**({"my_human_said_there": whole} if whole else {}),
                "also_standing": {"what": ALSO, "marks": named_marks(root, others, "memory_mark")} if others else NONE_BESIDE}
    except Exception as exc:
        return {"also_standing": f"the marks beside it could not be read ({type(exc).__name__})"}


def _addresses(text: Any) -> set:
    """The words of a mark's text that are written as a note's address is, with a folder or a hyphen in it: a note named
    by one plain word ("overview") is no address in prose. A full stop or a comma after one is not its part."""
    words = {word.strip(".,;:!?()[]{}«»\"'`").removeprefix("global/") for word in str(text or "").split()}
    return {word for word in words if "/" in word or "-" in word}


def _also_standing(root: Path, placed: Dict[str, Any], marks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The other acting marks that share something literal with the one just placed: its target (the row, record, task or
    source), its whole anchor, or the address of a note of mine that both texts name. The host compares addresses, never
    meaning, and releases nothing."""
    from ouroboros.knowledge import resolve_knowledge_address
    from ouroboros.projects_registry import project_of_room

    room = str(placed.get("room_id") or "")
    project = project_of_room(root, int(room)) if room.isdecimal() and placed.get("scope") != "global" else None
    shelves = ["global", *([f"project:{project['id']}"] if project else [])]

    def key(mark: Dict[str, Any]) -> Any:
        target = mark.get("target_ref") if isinstance(mark.get("target_ref"), dict) else {}
        name = {"chat_row": "row_sha256", "chronicle": "id", "task": "task_id"}.get(str(target.get("kind")), "sha256")
        return (target.get("kind"), target.get(name), target.get("path")) if target.get(name) else None

    def is_note(word: str) -> bool:
        try:
            return any(resolve_knowledge_address(root, word, shelf).path.is_file() for shelf in shelves)
        except (ValueError, OSError):
            return False

    mine, spoken, notes = key(placed), _addresses(placed.get("text")), {}
    found = []
    for mark in marks:
        if mark.get("id") == placed.get("id") or is_late_review_mark(mark):
            continue
        shared = spoken & _addresses(mark.get("text"))
        for word in shared - notes.keys():
            notes[word] = is_note(word)
        if ((mine and key(mark) == mine) or (placed.get("anchor") and mark.get("anchor") == placed["anchor"])
                or any(notes[word] for word in shared)):
            found.append(mark)
    return found


def _resident_marks(ctx: Any) -> Dict[str, Any]:
    from ouroboros.context_view_facts import resident_marks  # what this focus's marks cost after the change

    return resident_marks(_root(ctx), getattr(ctx, "context_fit_plan", None))


def mark_tool(room: Dict[str, Any], address: Dict[str, Any], source: Dict[str, Any]) -> ToolEntry:
    """The tool with its schema; the three address forms are the ones its sibling tools describe."""
    string = {"type": "string"}
    mark = {
        "text": {"type": "string", "description": "What matters, in my own words, and what ends it or why it stands."},
        "node_id": {"type": "string", "description": "Target: a chronicle record."},
        "address": address,
        "task_id": {"type": "string", "description": "Target: a task (a quote is checked against its final words in chat)."},
        "source_ref": source,
        "quote": {"type": "string", "description": "Optional exact substring of the target. From a person's row: the whole part that permits, orders or limits, with its condition."},
        "room_id": {**room, "description": "Room address: its chat id as text (1 is Main). Default: the record's room for a node_id target, else this task's own room."},
        "scope": {"type": "string", "enum": ["room", "global"]},
        "mark_id": {"type": "string", "description": "Change an active mark's visible detail with visibility and reason."},
        "visibility": {"type": "string", "enum": ["full", "meaning"]},
        "release_ids": {"type": "array", "items": string, "minItems": 1, "uniqueItems": True,
                        "description": "Release active marks with one reason. Returns confirmed releases, refusals and unconfirmed writes separately. History stays."},
        "reason": string,
        "anchor": {"type": "object", "additionalProperties": False,
                   "description": "Optional action this mark is tied to: {tool, text?} is a tool name, optionally with text its call's arguments must contain; {path} is a file or directory path a call names. Once per task the host shows its words with the schema enable_tools opens ({tool} alone), else after the first matching call (a room mark: that room's work only); it compares literally and refuses nothing.",
                   "properties": {"tool": string, "text": string, "path": string}},
    }
    return ToolEntry("memory_mark", {
        "name": "memory_mark",
        "description": "Mark one target in my own words: chronicle node_id, chat address, task_id or retained source_ref. A quote must match an exact target substring. An optional anchor ties the mark to an action (see anchor). A room mark (the default scope) is in view of every integrating focus and of that room's helpers and session starts, a global one of every focus, helper and session start: each view shows who spoke in the marked row, the words I quoted, then my text; a mark adds nothing to my human's chat. A mark on a chat row of my human's own words also carries that row, verbatim and dated, among my human's words for the work to every helper, session, plan council and reviewer (never to a Safety check) of each work in the mark's room (a Main mark: each work outside the Projects; a global mark: every work). A mark, a change of its visible detail and its release also reach the works already running in its room (a global one: in every room) at their next round of the loop: roots, Main turns, wakes, Presence turns, helpers and nannies; the work that made one has it in its own result. A parked work reads it when it resumes; a mark wakes nobody. An external session a nanny supervises and the realtime live conversation do not receive them. Change a mark's visible detail (mark_id, visibility full/meaning, reason) or release marks (release_ids, one reason) when they no longer hold. If I release a mark on my human's row, it stops bringing the row when the host next gathers their words for a work; other sources may still carry it, and I can read the row and the mark by address. Only a chat-row target carries one of my human's rows, a source addressed by a row included; a mark on a task or a record carries none. A later word of my human's changes an earlier one only where it actually does; what still holds, where and why, is my judgment.",
        "parameters": {"type": "object", "properties": mark, "required": [], "additionalProperties": False}}, _memory_mark)
