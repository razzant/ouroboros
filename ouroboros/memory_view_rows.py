"""How a chat row is named in my memory view: its time once, who wrote it, its short id.

A start shows thousands of rows, and a full ``row:`` address costs more than most of the words beside it. So the view
prints the short id (``chat_chain.short_address``), and a tool turns it back into the full address before anything is
compared or stored (``tools.arg_feedback``). A captured item keeps its full address, the identity every form, reader,
receipt and proof compares, and beside it the row's number (``row_facts``), which only the print reads. A row without a
number prints its full address, which holds its time and its chat: one imported from the old files, or in a view saved
before this.

A row's time is UTC ``month-day hour:minute``: the latest such date up to the block's newest row, whose day its opening
names (``rows_legend``). A row a year older, or whose stamp names no zone, prints its whole minute. So a line changes once,
when its row turns a year old, and never for the turn of a year. A short id does not say which chat its row was written in:
the room's line above it does. Where the row was written in another chat than the room that shows it, the chat is named
beside the id.
"""
from __future__ import annotations

import re

from ouroboros.chat_chain import format_address, short_address
from ouroboros.dialogue_provenance import AGENT_AUTHOR
from ouroboros.memory_inventory import minute

_DATED = re.compile(r"\d{4}-(\d\d-\d\d \d\d:\d\d)Z")  # a zoned stamp's ``minute``


def row_facts(address, room=None):
    """What a captured item keeps of a stored address for the id it prints: the row's number, and ``away`` where it was
    written in another chat than ``room``, which shows it; {} for a row without a number."""
    seq = (address.get("hint") or {}).get("seq")
    if type(seq) is not int:
        return {}
    return {"seq": seq, **({"away": True} if room is not None and str(address["chat_id"]) != str(room) else {})}


def bound_numbers(*ends):
    """The numbers of a run's two stored ends, None for one without; {} where neither has one."""
    seqs = [row_facts(address).get("seq") for address in ends]
    return {"stored_seqs": seqs} if any(seq is not None for seq in seqs) else {}


def rows_upto(entries):
    """The day of a block's newest dated row, which its times without a year count back from, "" where none is dated. None
    where no row of it has a number: it prints full addresses and whole times, and needs no word on how they read."""
    numbered, day = False, ""
    for address, meta, _pos in entries:
        numbered = numbered or bool(row_facts(address))
        if _DATED.fullmatch(shown := minute(meta.get("ts"))):
            day = max(day, shown[:10])
    return day if numbered else None


def row_time(ts, upto=""):
    """A row's time as a block whose newest row is of the day ``upto`` prints it."""
    shown = minute(ts or "time not recorded")
    dated = _DATED.fullmatch(shown) if upto else None
    return dated[1] if dated and f"{int(upto[:4]) - 1:04}{upto[4:]}" < shown[:10] <= upto else shown


def row_name(entry, author, room=None, upto=""):
    """The time and short id a row's head names it by (``dialogue_provenance.memory_row_header``); () for a row without a
    number, whose head keeps the full address. A program's row always names its chat: a send carries it as data, away
    from its room (``memory_view_work.model_room``)."""
    facts = row_facts(entry[0], room)
    chat = _in_chat(format_address(entry[0])) if "away" in facts or author.get("kind") == AGENT_AUTHOR else ""
    return (row_time(entry[1].get("ts"), upto), short_address(entry[0]) + chat) if facts else ()


def _in_chat(address):
    return f" in chat {address.partition('@')[0].removeprefix('row:')}"


def row_range(first, last):
    """Two ends of a run as one text; a single row needs one."""
    return first if first == last else f"{first} → {last}"


def printed(items, *addresses):
    """Full addresses of ``items``' rows as a line prints them."""
    held = {}
    for item in items:
        held[item.get("address")] = item.get("seq")
        held.update(zip(item.get("stored_bounds") or (item.get("first"), item.get("last")), item.get("stored_seqs") or ()))
    return tuple(short_address(address, held.get(address)) for address in addresses)


def run_ids(items, start, end, *, chat=False):
    """A run's two ends as ids. Where they were written in two chats, each names its own; else their one chat is named
    where ``chat`` asks for it or the first was written away from the room that shows it. A full address says it itself."""
    ids = printed(items, start, end)
    where = ["" if shown == address else _in_chat(address) for shown, address in zip(ids, (start, end))]
    if _in_chat(start) != _in_chat(end):
        return row_range(ids[0] + where[0], ids[1] + where[1])
    chat = chat or any(item.get("away") for item in items if item.get("address") == start)
    return row_range(*ids) + (where[1] if chat else "")


def run_mark(items, first, last, *, chat=False):
    """The rows of ``items`` from ``first`` to ``last``, each ``(time, full address)``, as a line names them: their
    times, then their ids (``run_ids``); full addresses alone, which hold their times."""
    (first_ts, start), (last_ts, end) = first, last
    ids = run_ids(items, start, end, chat=chat)
    return ids if ids == row_range(start, end) else f"{row_range(row_time(first_ts), row_time(last_ts))}; {ids}"


def row_mark(first, last=None, *, chat=False):
    """One captured row, or the run from it to another, as a line names it (``run_mark``)."""
    last = last or first
    return run_mark((first, last), (first.get("ts"), first["address"]), (last.get("ts"), last["address"]), chat=chat)


def room_name(room):
    """``<label> [chat_id=<id>]``, the id once: every label but Main's ends with it (``RoomLabelResolver``)."""
    own = f"[chat_id={room['room_id']}]"
    return room["label"] if own in room["label"] else f"{room['label']} {own}"


def rows_legend(block):
    """The line a block of rows opens with, once for all of them: how their times and short ids read, where one of them has
    a number (``rows_upto``), and what reads a task's result; none for a view saved before its lines left that to it."""
    if "rows_upto" not in block:
        return []
    upto = block["rows_upto"]
    return [("" if upto is None else
             f"Row times are UTC{f'; one without a year is the latest such date up to {upto}' if upto else ''}. r<number>#<hex> is "
             "a row's short address: every built-in tool takes it, and the host writes the full one in its place in what I write. ")
            + "get_task_result(task_id=<task>) reads a task's result."]
