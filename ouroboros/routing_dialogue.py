"""Exact readers for Main's last twenty spoken rows, independent of its active Project window.

The address always names the original row. Only the room where memory_read should
look for it follows a move. A failed proof leaves a gap and any other proven rooms.
"""
from __future__ import annotations

from pathlib import Path

from ouroboros import chat_chain, dialogue_store as ds, project_routing_reads, store_bindings

_WINDOW = 20


def _spoken_window(root, gaps):
    """Page backwards to the last spoken row needed, then return the window in storage order."""
    upper = before = ds.stream_end(root, "chat")
    # An import fills allocated coordinates without moving the end. A segment
    # still pending now can be complete by the time we check the range below.
    with ds.transaction(root, write=False) as conn:
        pending = conn.execute(
            "SELECT base + size FROM import_ledger INDEXED BY ledger_state "
            "WHERE stream='chat' AND state='pending' AND base<? ORDER BY base DESC LIMIT 1", (upper,)
        ).fetchone()
    rows = []
    while before and len(rows) < _WINDOW:
        page = ds.newest(root, "chat", before=before, limit=_WINDOW)
        if not page:
            break
        for entry in reversed(page):
            if chars := len(str(entry.row.get("text") or "").strip()):
                rows.append((entry, chars))
                if len(rows) == _WINDOW:
                    break
        before = page[0].seq
    lower = rows[-1][0].seq if len(rows) == _WINDOW else 0
    coverage = ds.range_coverage(root, "chat", lower=lower, upper=upper)
    if not coverage["imported"] or (pending and lower < pending[0]):
        gaps.add(chat_chain.ROOM_RULE_GAPS["rooms_import_failed" if coverage["mismatch"] else "rooms_importing"])
    if coverage["gaps"]:
        gaps.add("recorded invalid intervals")
    return reversed(rows)


def _recent_routing_dialogue(root: Path, dialogue_rows: list, gaps: set) -> None:
    store_bindings.require_independent_read()
    window = [(entry.row, chars, chat_chain.row_address(entry.row)) for entry, chars in _spoken_window(root, gaps)]
    if not window:
        return
    missing = set()
    _, memberships = project_routing_reads.dialogue_rooms(
        root, ((source["chat_id"], row) for row, _, source in window), missing)
    gaps.update(chat_chain.ROOM_RULE_GAPS[kind] for kind in missing)
    for (row, chars, source), shown in zip(window, memberships, strict=True):
        written = source["chat_id"]
        # A2A has no display room. Its reader reports that it did not return the row.
        room = written if written in shown or not shown else min(shown)
        address = chat_chain.format_address(source)
        dialogue_rows.append({
            "ts": str(row.get("ts") or ""),
            "direction": str(row.get("direction") or ""),
            "chat_id": row.get("chat_id", 1),
            "chars": chars,
            "reader": {"tool": "memory_read", "arguments": {"room_id": str(room), "rows": True,
                                                            "from": address, "to": address}},
            "task_id": str(row.get("task_id") or ""),
            "client_message_id": str(row.get("client_message_id") or ""),
        })
