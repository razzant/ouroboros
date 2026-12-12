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
