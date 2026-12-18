"""Shared synthetic chronicle page publication."""
import datetime
import itertools
import uuid
from types import SimpleNamespace

from ouroboros import chat_chain
from ouroboros.chronicle_store import ChronicleStore
from tests import _memory_inventory_shared as shared


def _page(root, room, first, last, *, author=shared.MIND, text=None):
    from ouroboros.tools.chronicle import page_covers

    addresses = {pos: address for address, _row, pos in chat_chain.iter_rows(root)}
    covers = page_covers(root, room, from_addr=addresses[first], to_addr=addresses[last])["covers"]
    result = ChronicleStore(root).publish_page(room_id=room, text=text or f"Page {room} {first}-{last}.", covers=covers,
                                               author=author)
    assert result.ok, result
    return result.record["id"]


def fixed_ids_and_clock(monkeypatch, *modules):
    """Publication ids and times that repeat run to run, so a journal built under them is the same bytes each time:
    the store's own, and the clock of each further module named (a host stamp's ``computed_at``)."""
    from ouroboros import chronicle_store

    ticks, ids = itertools.count(), itertools.count(1)
    start = datetime.datetime(2026, 10, 1, tzinfo=datetime.timezone.utc)
    now = lambda: (start + datetime.timedelta(seconds=next(ticks))).isoformat()
    for module in (chronicle_store, *modules):
        monkeypatch.setattr(module, "utc_now_iso", now)
    monkeypatch.setattr(chronicle_store, "uuid", SimpleNamespace(uuid4=lambda: uuid.UUID(int=next(ids))))


class _EveryRoom(dict):
    """A reading record's rooms in which every position was read."""

    def __bool__(self):
        return True

    def get(self, _room, _default=None):
        return {"read": [[0, 2 ** 62]], "spans": [], "shas": [], "exact": {"read": [[0, 2 ** 62]]}}


class _EveryRecord(list):
    """A reading record's nodes that hold every record id."""

    def __bool__(self):
        return True

    def __contains__(self, _ident):
        return True


def read_everything(ctx):
    """``ctx``, as a work that was shown whole or read every row and every record it will name.

    The read floor binds every chronicle writer: a page, part, account or selection takes only what its author
    read. A test whose subject is something else (coverage arithmetic, selections, the view) says so by this one
    call instead of reading each row first; the floor's own tests (``tests/test_chronicle_telling.py``) never use
    it. The record is the real one's shape (``memory_reading.record_of``), kept on the context as a work's is."""
    from ouroboros import memory_reading

    record = {"rooms": _EveryRoom(), "nodes": _EveryRecord(), "events": [], "messages": [], "windows": {},
              "pending": [], "revisions": {}, "gists": {}}
    holder = getattr(ctx, "_accumulated_usage", None)
    if isinstance(holder, dict):
        holder[memory_reading.RECORD] = record
    else:
        ctx._reading_holder = {memory_reading.RECORD: record}
    return ctx
