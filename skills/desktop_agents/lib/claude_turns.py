"""Claude Code's transcript links and message boundaries, shared by the watcher and the history reader.
Only the caller knows where a read starts and ends or which input is its own letter.
"""
from __future__ import annotations

from typing import Any, Iterator, Optional

from . import common as c


def _message(row: dict) -> dict:
    value = row.get("message")
    return value if isinstance(value, dict) else {}


def _parts(row: dict) -> list:
    content = _message(row).get("content")
    return [part for part in content if isinstance(part, dict)] if isinstance(content, list) else []


def _answers(row: dict) -> Optional[dict]:
    """The recorded result of an answered question card on its user row (``toolUseResult``), else None."""
    result = row.get("toolUseResult") if row.get("type") == "user" else None
    return result if isinstance(result, dict) and isinstance(result.get("questions"), list) else None


def _engine_error(row: dict) -> bool:
    """A row Claude Code itself wrote in the model's place."""
    return bool(row.get("isApiErrorMessage")) or _message(row).get("model") == "<synthetic>"


def _fragment(row: dict, *, kinds: tuple[str, ...] = ("text",)) -> str:
    content = _message(row).get("content")
    return content if isinstance(content, str) else "".join(
        p["text"] for p in _parts(row) if p.get("type") in kinds and isinstance(p.get("text"), str))


def _compact_summary(row: dict, sid: Optional[str]) -> bool:
    """The transcript-only user row Claude writes during compaction, not a prompt or a turn boundary."""
    message = _message(row)
    content = message.get("content")
    return bool(sid and row.get("sessionId") == sid and row.get("type") == "user"
                and row.get("isSidechain") is False and row.get("isCompactSummary") is True
                and row.get("isVisibleInTranscriptOnly") is True and "origin" not in row and "isMeta" not in row
                and "toolUseResult" not in row and message.get("role") == "user"
                and isinstance(content, str) and content.strip())


def _input(row: dict) -> str:
    """Only a standalone prompt can start a turn. A card answer or queued input joins it. A task notification
    reports the chat's own work, and media inside a tool result is still tool output."""
    if row.get("type") == "attachment":
        item = row.get("attachment")
        if (isinstance(item, dict) and item.get("type") == "queued_command"
                and item.get("commandMode") != "task-notification"):
            return "queued"
    if row.get("type") != "user":
        return ""
    if row.get("isCompactSummary"):
        return "" if _compact_summary(row, row.get("sessionId")) else "uncertain"
    if _answers(row):
        return "card"
    origin = row.get("origin")
    authored = isinstance(origin, dict) and origin.get("kind") in ("human", "peer")
    parts = _parts(row)
    if authored or not row.get("isMeta") and (c.text_of(_message(row).get("content")).strip() or any(
            part.get("type") in ("image", "document") for part in parts)):
        return "uncertain" if any(p.get("type") == "tool_result" for p in parts) else "prompt"
    return ""


# Claude Code hangs each record of a chat on the one written before it (``parentUuid``); only a tool result hangs on the
# block of its own call, and a compaction starts a new root that merely names the old end. The rules below are the one
# meaning of these links for our letter's answer, the chat's history and an input before our letter: ids, never text.


def _node(row: dict, sid: Optional[str]) -> Optional[str]:
    """The record's own id, if it is a link of this chat's main chain."""
    uuid = row.get("uuid")
    return uuid if (sid and row.get("sessionId") == sid and row.get("isSidechain") is False
                    and isinstance(uuid, str) and uuid != row.get("parentUuid")) else None


def _note(row: dict, sid: Optional[str], tip: Optional[str]) -> Optional[str]:
    """Follow a non-queued attachment, a technical system row or the program's own meta text from ``tip``.
    Compaction has a rule of its own in ``_advance``."""
    kind, attachment, subtype = row.get("type"), row.get("attachment"), row.get("subtype")
    if kind == "attachment":
        silent = isinstance(attachment, dict) and isinstance(attachment.get("type"), str) and not _input(row)
    elif kind == "user":
        silent = (row.get("isMeta") is True and row.get("origin") is None and row.get("toolUseResult") is None
                  and not row.get("isCompactSummary") and all(p.get("type") != "tool_result" for p in _parts(row)))
    else:
        silent = kind == "system" and isinstance(subtype, str) and subtype != "compact_boundary"
    return _node(row, sid) if silent and tip and row.get("parentUuid") == tip else None


def _advance(chain: list, row: dict, sid: Optional[str], prompt: Optional[str], terminal: bool) -> list:
    """Follow notes from [tip, compaction root]. Only a matching summary can join a new root to the old tip."""
    tip, root = chain
    node, parent = _node(row, sid), row.get("parentUuid")
    same = bool(prompt) and row.get("promptId") == prompt
    if not (tip and node):
        return chain
    if row.get("type") == "system" and row.get("subtype") == "compact_boundary":
        if parent is None and row.get("logicalParentUuid") == tip:
            return [tip, node]
    elif _compact_summary(row, sid):
        if root and parent == root and same and row.get("turnPromptId") == prompt:
            return [node, None]
    elif _note(row, sid, root or tip) and (same or row.get("promptId") is None or terminal):
        return [tip, node] if root else [node, None]
    return chain


def _id(value: Any) -> str:
    return value if isinstance(value, str) and value.strip() else ""


def _prompt_id(row: dict, prior: Optional[str] = None) -> Optional[str]:
    """Missing evidence keeps what was known. An empty string records a conflict across reads."""
    value = row.get("promptId")
    if value is None:
        return prior
    return _id(value) if prior in (None, value) else ""


def _block(row: dict, last: dict) -> Optional[dict]:
    """Check one message's sequence for every reader. A numbered row without an id cannot be a legacy answer
    or prove the previous message ended. Only a complete sequence under one request proves a quiet Stop;
    missing fields or a mark from before 1.1.7 need another boundary."""
    message = _message(row)
    mid, ref, index = message.get("id"), row.get("requestRef"), row.get("apiBlockIndex")
    if not _id(mid) and (mid is not None or last.get("id") or "apiBlockIndex" in row or "requestRef" in row):
        return None
    before = last if mid and last.get("id") == mid else {}
    previous = before.get("index", -1)
    if "apiBlockIndex" in row and (type(index) is not int or type(previous) is not int or index != previous + 1):
        return None
    if "requestRef" in row and (not _id(ref) or before.get("request") not in (None, ref)):
        return None
    return {"id": mid, "request": ref or before.get("request"), "index": index, "leaf": row.get("uuid"),
            "terminal": message.get("stop_reason") in ("end_turn", "stop_sequence") and not _engine_error(row),
            "full": bool(ref and index is not None and (not before or before.get("full")))}


def _after_note(row: dict, sid: Optional[str], final: dict, prompt: Optional[str], tip: Optional[str]) -> dict:
    """A quiet Stop is provisional. Every summary on this same leaf must agree, in either order.
    A continuation gets a fresh block and a linked next input can prove the boundary independently."""
    leaf = final.get("leaf")
    if not (_id(leaf) and final.get("terminal") and final.get("full")) or prompt == "":
        return final
    if (row.get("type") == "system" and row.get("subtype") == "stop_hook_summary"
            and row.get("parentUuid") == leaf and _node(row, sid)):
        hooks = row.get("hookCount")
        quiet = (row.get("stopReason") == "" and row.get("preventedContinuation") is False
                 and row.get("hasOutput") is False and type(hooks) is int and hooks > 0
                 and all(row.get(key) == [] for key in (
                     "hookErrors", "failedHookErrorIndexes", "hookAdditionalContext")))
        return {**final, "stopped": final.get("stopped", tip == leaf) and quiet}
    if final.get("stopped") and prompt and (node := _note(row, sid, tip)):
        if row.get("type") == "user" and (incoming := _prompt_id(row)) and incoming != prompt:
            # The next message can point to the note itself or to the last linked record after it.
            return {**final, "program": [incoming, node, node]}
        note = final.get("program")
        if note and tip == note[2] and _prompt_id(row, note[0]):
            return {**final, "program": [note[0], note[1], node]}
    return final


def _program_source(row: dict, sid: Optional[str], final: dict) -> Optional[tuple[str, list]]:
    """A child may name the program note itself or the last linked record after it.
    Return the pending prompt and its chain so readers can check that neither has been superseded."""
    note = final.get("program")
    if (note and final.get("stopped") and row.get("parentUuid") in note[1:] and _node(row, sid)
            and not _engine_error(row)):
        return note[0], [note[2], None]
    return None


def _program_prompt(row: dict, sid: Optional[str], final: dict) -> Optional[str]:
    """Only a distinct message descending from the program's note proves it began another turn."""
    source = _program_source(row, sid, final)
    if source and (block := _block(row, final)) and block["id"] != final["id"]:
        return _prompt_id(row, source[0]) or None
    return None


def _closes(row: dict, sid: Optional[str], final: dict, prompt_id: Optional[str], new_input: bool,
            tip: Optional[str], *, gap: bool = False) -> bool:
    """A last-prompt can name any block. Only the old, self-contained form can end there. After a rival_gap
    or a clipped history read, a new id could still name the missing input. Even a direct parent needs two
    known, different prompt ids unless a clean Stop already proved the end."""
    leaf, parent = final.get("leaf"), row.get("parentUuid")
    if not (_id(leaf) and final.get("terminal")) or (prompt_id is not None and not _id(prompt_id)):
        return False
    if row.get("type") == "last-prompt":
        return ("id" in final and final["id"] is None and row.get("leafUuid") == leaf
                and (not sid or row.get("sessionId") == sid))
    if not new_input or (sid and row.get("sessionId") != sid):
        return False
    incoming = _prompt_id(row)
    if final.get("stopped") and final["id"] is None and incoming is None:
        return True  # older self-contained turns need no prompt ids
    # A Stop can end a gap alone. An observed input with a lost id (including a pre-1.1.7 card) may still be this one.
    if prompt_id is None:
        return bool(incoming and gap and final.get("stopped"))
    return bool(incoming and incoming != prompt_id and (final.get("stopped") or parent == leaf or tip and parent == tip))


def _result_of(row: dict) -> Optional[str]:
    """The call whose result is all this user row holds: no words, media or author of its own."""
    content = _message(row).get("content")
    part = content[0] if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict) else {}
    clean = row.get("type") == "user" and not row.get("isMeta") and row.get("origin") is None
    call = part.get("tool_use_id") if clean and part.get("type") == "tool_result" else None
    return call if isinstance(call, str) else None


def _calls(row: dict, name: Optional[str] = None) -> dict:
    return {part["id"]: row["uuid"] for part in _parts(row)
            if part.get("type") == "tool_use" and isinstance(part.get("id"), str)
            and (name is None or part.get("name") == name)}


def _matched_result(row: dict, sid: Optional[str], calls: dict) -> Optional[str]:
    """A tool result hangs on its own block even when other calls or queued inputs came in between."""
    call = _result_of(row)
    if _node(row, sid) and call in calls and row.get("parentUuid") == calls[call] == row.get("sourceToolAssistantUUID"):
        return call
    return None


def _assistant_groups(rows: list[dict], left_whole: bool, caught_up: bool) -> Iterator[tuple[list[dict], bool]]:
    """Group blocks across results and notes. A missing block prevents masking. The last group needs a boundary
    even after end_turn. A Stop at a window edge can still have a continuation just outside the window."""
    group, final, prompt, pending = [], {}, None, None
    notes = final
    calls, chain = {}, [None, None]
    whole = closed = False
    for row in rows:
        gap = c.is_gap(row)
        assistant = row.get("type") == "assistant"
        block = _block(row, final) if assistant else None
        if group and (gap or assistant and (not block or block["id"] != final["id"])):
            mid = _id(_message(row).get("id"))
            ended = closed or final.get("stopped")
            yield group, whole and bool(block or ended and (gap or mid and mid != final["id"]))
            if final["terminal"]:
                # A different message cannot inherit this terminal's prompt through a superseded note.
                # Only the still-pending input (or the new block itself) can name its prompt.
                prompt = None
                if pending and not pending[1][0]:
                    pending = None
                elif (whole and block and block["full"] and pending and pending[1] == chain
                      and pending == _program_source(row, group[-1].get("sessionId"), notes)):
                    pending = pending[0], [row["parentUuid"], None]
            group, final, calls = [], {}, {}
        if gap or (assistant and not block):
            if not gap:
                yield [row], False  # withhold text, but a complete question card can stand on its own
            left_whole, prompt, pending, chain = False, None, None, [None, None]
        elif assistant:
            if block["id"] is None:
                left_whole = True
                continue  # an older, self-contained row without a message id
            if not group:
                whole = block["index"] == 0 or left_whole
                # A call's result and a queued input can both have children. Follow the parent that was named.
                parent, source = row.get("parentUuid"), chain[0]
                if pending and (not source or source != parent or pending[1][0] == parent):
                    prompt, source = pending[0], pending[1][0]
                    if source and parent != source:
                        prompt = None  # a missing result id cannot make this a child of the queue
                pending = None
                if row.get("promptId") is not None and not (source and parent == source):
                    prompt = None
            prompt = _prompt_id(row, prompt)
            whole = whole and prompt != ""
            group.append(row)
            final, closed, left_whole = block, False, True
            notes = block
            chain = [block["leaf"], None]
            if _node(row, row.get("sessionId")):
                calls.update(_calls(row))
        else:
            incoming = _input(row)
            if group:
                sid = group[-1].get("sessionId")
                # Follow links even on an earlier page. Stop alone needs a complete forward read.
                notes = _after_note(row, sid, notes, prompt, chain[0])
                if caught_up:
                    final = notes
                closed = closed or _closes(row, sid, final, prompt, incoming == "prompt", chain[0])
                chain = _advance(chain, row, sid, prompt, final["terminal"])
            meta = not incoming and row.get("type") == "user" and row.get("isMeta") is True and _prompt_id(row)
            if incoming in ("prompt", "queued") or meta:  # may name the next message, never rename this one
                pending = _prompt_id(row), [row.get("uuid"), None]
            elif incoming or _result_of(row):
                if group and (call := _matched_result(row, sid, calls)):
                    del calls[call]
                    prompt = _prompt_id(row, prompt)
                    chain = [row["uuid"], None]
                elif pending:
                    # An unmatched result, even a card mixed with text, cannot borrow the queue's
                    # prompt. Keep the queue available for its own direct child.
                    parent = row.get("parentUuid")
                    sources = (row.get("sourceToolAssistantUUID"), calls.get(_result_of(row)))
                    prompt = _prompt_id(row) if all(s in (None, parent) for s in sources) else ""
                    chain = [row.get("uuid"), None]
                    if not pending[1][0]:
                        pending = None  # no direct child can prove it belongs to an unidentified queue
                else:
                    prompt = _prompt_id(row, prompt)
                    pending = prompt, [row.get("uuid"), None]
            elif pending:
                # The first block can hang off a summary, before the group has a chain of its own.
                pid, links = pending
                pending = pid, _advance(links, row, row.get("sessionId"), pid, False)
    if group:
        yield group, whole and bool(closed or final.get("stopped"))
