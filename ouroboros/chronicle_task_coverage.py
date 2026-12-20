"""The task selector of an authored page (``chronicle_write(kind='page', covers.task_ids)``): the tasks' lineage rows and
the owner words bound to them, each read through its own index below one capture bound.

Three facts bind owner words to a task: an ``origin_message_ref`` on a task row, the Project binding's ``source_ref`` and
the latest routing receipt naming the task (a promote). Every row taken is one the room's own read yields
(``chat_chain.room_holds``). Which members are still open, what a helper read and whether the page publishes stay the
chronicle's (``tools/chronicle._expand``)."""
from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any, Iterable, Optional

from ouroboros import chat_chain


def selected_tasks(task_ids: Iterable[Any]) -> tuple[str, ...]:
    """Interpret a task selector without changing its recorded request."""
    return tuple(dict.fromkeys(str(task).strip() for task in task_ids if str(task or "").strip()))


def task_rows(root: Path, room: str, task_ids: Iterable[Any]) -> list:
    """``(address, row, pos)`` of the tasks' rows (own, parent or root lineage) and the owner words bound to them, in
    stream order. An empty selection never comes from unreadable history: the task read refuses an unimported range."""
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_annotations import addressed_task_receipts
    from ouroboros.project_dialogue import owner_message_ref_is_valid
    from ouroboros.projects_registry import project_task_bindings  # D15->D17 is lazy-only

    wanted = set(selected_tasks(task_ids))
    if not wanted:
        raise ValueError("covers.task_ids names at least one task")
    upper = ds.stream_end(root, "chat")  # one bound for the task rows and their owner words
    # Read now: a selected-task page must not silently omit a founding message.
    refs = [row["source_ref"] for task, row in project_task_bindings(root, strict=True).items()
            if task in wanted and isinstance(row.get("source_ref"), dict)]
    messages = {address for _room, _message, address in addressed_task_receipts(root, wanted)}
    selected = list(chat_chain.iter_room_rows(root, room, task_ids=wanted, upper=upper))
    refs.extend(row["origin_message_ref"] for _address, row, _pos in selected
                if isinstance(row.get("origin_message_ref"), dict))
    exact = [ref for ref in refs if "row_sha256" in ref and owner_message_ref_is_valid(ref)]
    partial = [ref for ref in refs if "row_sha256" not in ref]
    try:
        owner = _bound_owner_rows(root, room, wanted, exact, partial, messages, upper=upper)
    except _OwnerRowsUnpinned:
        owner = _owner_rows_scan(root, room, wanted, exact, partial, messages, upper=upper)
    return sorted(selected + owner, key=lambda entry: entry[2])


class _OwnerRowsUnpinned(Exception):
    """A binding whose owner rows no index enumerates: the room walk decides them."""


def _owner_candidate(row: dict, wanted: set) -> bool:
    """An owner message (``direction == "in"``) that no lineage fact of the tasks names (those are task rows)."""
    return (str(row.get("direction") or "") == "in"
            and not wanted.intersection(str(row.get(field) or "") for field in chat_chain._LINEAGE_FIELDS))


def _owner_rows_scan(root: Path, room: str, wanted: set, exact: list, partial: list, messages: set, *,
                     upper: Optional[int] = None) -> list:
    """The owner rows the bindings name, matched by the room walk the page used before #3742, below ``upper``."""
    from ouroboros.project_dialogue import entry_matches_source_ref, owner_message_entries

    found = owner_message_entries(root, partial) if partial else {}
    legacy_rows = {chat_chain.source_row_id(hit.row) for hit in found.values() if hit is not None}
    return [(address, row, pos) for address, row, pos in chat_chain.iter_room_rows(root, room, upper=upper)
            if _owner_candidate(row, wanted) and (
                address.get("row_sha256") in legacy_rows or entry_matches_source_ref(row, exact)
                or chat_chain.format_address(address) in messages)]


def _bound_owner_rows(root: Path, room: str, wanted: set, exact: list, partial: list, messages: set, *,
                      upper: Optional[int] = None) -> list:
    """The same owner rows read at the key the store files each under (``dialogue_store.rows_by_identity``), with the
    walk's identity checks and the rows the room's own read yields (``chat_chain.room_holds``: of an opening only a binding
    names, its first stored occurrence), below ``upper``, one read per key. A complete ref or a receipt address names
    its row's chat and written time, the stored stamp only where ``chat_chain.indexed_stamps`` gives one key; a
    partial ref keeps the canonical resolver (``owner_message_entries``), whose row is read at its own key
    (``chat_chain.row_slot``). An unproven time, a resolved row stored by reference (``ROW_SHA_KEY``), whose identity
    other slots may wear, and an unparseable receipt address raise ``_OwnerRowsUnpinned``."""
    from ouroboros import dialogue_store as ds
    from ouroboros.project_dialogue import entry_matches_source_ref, owner_message_entries

    if not (exact or partial or messages):
        return []
    rows = {}
    upper = ds.stream_end(root, "chat") if upper is None else upper

    @cache
    def slot(chat: Optional[int], stamp: str) -> list:
        return ds.rows_by_identity(root, chat, stamp)

    def at(chat: int, stamp: str) -> list:  # a written address: chat 1 is also a row stored without a chat id
        if len(chat_chain.indexed_stamps(stamp)) != 1:
            raise _OwnerRowsUnpinned  # its stored stamp may differ (a falsy, dict or list time): the room walk decides
        return slot(chat, stamp) + (slot(None, stamp) if chat == 1 else [])

    def take(entry: Any) -> None:
        if entry.seq < upper and entry.seq not in rows and _owner_candidate(entry.row, wanted):
            rows[entry.seq] = entry

    for hit in (owner_message_entries(root, partial) if partial else {}).values():
        if hit is None:
            continue
        if isinstance(hit.row.get(ds.ROW_SHA_KEY), str):
            raise _OwnerRowsUnpinned
        identity = chat_chain.source_row_id(hit.row)
        for entry in slot(*chat_chain.row_slot(hit.row)):
            if chat_chain.source_row_id(entry.row) == identity:
                take(entry)
    for ref in exact:
        for entry in at(ref["chat_id"], ref["ts"]):
            if entry_matches_source_ref(entry.row, (ref,)):
                take(entry)
    for text in sorted(messages):
        try:
            address = chat_chain.parse_address(text)
        except ValueError:
            raise _OwnerRowsUnpinned from None
        for entry in at(address["chat_id"], address["ts"]):
            if chat_chain.format_address(chat_chain.row_address(entry.row)) == text:
                take(entry)
    held = chat_chain.room_holds(root, room)(rows[seq] for seq in sorted(rows))
    return list(chat_chain.addressed_rows(root, held))
