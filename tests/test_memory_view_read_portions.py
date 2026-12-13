"""How a capture pages its reads never shows in what it read.

A memory view is captured from the dialogue store's addressed reads (``dialogue_store.rows_at`` and
``legacy_candidates_of``, through ``chat_chain.rows_by_address``). Those reads take their rows a page at a
time, and how the pages are held and parsed is the reader's own business: it may change with the memory a
capture can spend, never with what the mind sees. This module holds what every such change keeps:

- a read of many coordinates answers what a read of each coordinate alone answers, in coordinate order;
- every coordinate of one read is read in one state of the store: a row another writer changes while the read
  is between two of its pages is answered as it stood when the read began, or the writer waits;
- a capture whose reads go one coordinate at a time yields, for each role, the view its ordinary reads yield
  (``memory_view_job.view_sha256``: the canonical view the short job sends and the request is built from).

The history is this repository's own small installation (``tests/_memory_inventory_shared``) with what a real
one carries and a synthetic one lacks: rows several times a page, rows whose body is heavy beside its words,
wide characters, a provider thread held by reference, and rows only an old address still names.
"""
from __future__ import annotations

import dataclasses
import datetime
import threading

import pytest

from ouroboros import dialogue_store as ds, memory_inventory as mi, memory_view as mv, memory_view_job as job
from ouroboros.store import StoreBusy
from tests import _memory_inventory_shared as shared
from tests._turn_shapes import append_rows

_ROWS = 1_100  # more than two pages of a read's 500 coordinates, with a last page that is not whole
_START = datetime.datetime(2026, 9, 9, tzinfo=datetime.timezone.utc)


def _history(root):
    """The installation with ``_ROWS`` open rows in Beta, a few in Main and Alpha, and a thread held by reference."""
    rooms = shared.world(root)

    def at(index):
        return (_START + datetime.timedelta(seconds=index)).isoformat()

    def row(index, chat_id):
        words = f"слово {index:05d} " + ("\U0001f642 " if index % 97 == 0 else "") + "and its sentence"
        heavy = {"provider_payload": [{"author": f"u{n}", "ts": at(index), "text": "провод " * 40} for n in range(12)]
                 } if index % 5 == 0 else {}
        return shared.msg(at(index), words, chat_id=chat_id, direction="out" if index % 2 else "in",
                          **({"task_id": f"w{chat_id}"} if index % 2 else {"client_message_id": f"c{chat_id}-{index}"}),
                          **heavy)

    append_rows(root, [row(index, rooms["beta"]) for index in range(_ROWS)]
                + [row(_ROWS + index, 1 if index % 2 else rooms["alpha"]) for index in range(40)])
    thread = [{"user": f"U{n}", "ts": f"1700000{n:03d}.000100", "text": f"thread message {n} \U0001f9f5"} for n in range(30)]
    for index in range(3):  # ``append`` keeps the thread's messages once and the row by reference
        ds.append(root, "chat", shared.msg(at(_ROWS + 100 + index), f"in a thread {index}", chat_id=rooms["beta"],
                                           client_message_id=f"thread-{index}", transport={"conversation": {
                                               "thread_history": {"data": {"messages": thread[:10 * (index + 1)]}}}}))
    assert mi.fill_tail(root, lambda: False)["state"] == "done" and not mi.tail_owed(root)
    return rooms


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    root = tmp_path_factory.mktemp("portions")
    return root, _history(root)


def _one_at_a_time(read):
    """``rows_at`` as its law states it: each coordinate read alone, answered in coordinate order."""
    def rows_at(root, stream, seqs):
        return {seq: found[seq] for seq in sorted({int(seq) for seq in seqs})
                for found in [read(root, stream, [seq])] if seq in found}
    return rows_at


def test_a_read_of_many_coordinates_answers_what_each_coordinate_alone_answers(history):
    root, _rooms = history
    seqs = [entry.seq for entry in ds.iter_rows(root, "chat")]
    assert len(seqs) > _ROWS + 40
    alone = _one_at_a_time(ds.rows_at)
    for count in (0, 1, 499, 500, 501, 1_001, len(seqs)):
        asked = seqs[:count]
        together = ds.rows_at(root, "chat", asked)
        assert list(together) == sorted(asked) and together == alone(root, "chat", asked), count
    scattered = [*reversed(seqs[::3]), seqs[3], seqs[3], seqs[-1] + 1, 10 ** 15]  # any order, twice, and none there
    together = ds.rows_at(root, "chat", scattered)
    assert list(together) == sorted(set(seqs[::3]) | {seqs[3]}) and together == alone(root, "chat", scattered)
    held = [entry for entry in together.values() if ds.ROW_SHA_KEY in entry.row]
    assert not held or all(ds.whole_rows(root, [entry])[0].row["transport"] for entry in held)
    assert any(ds.ROW_SHA_KEY in entry.row for entry in ds.rows_at(root, "chat", seqs).values()), "a row by reference"


def test_old_addresses_read_together_answer_what_each_answers_alone(history):
    root, _rooms = history
    with ds.transaction(root, write=False) as conn:
        pairs = [(gen, line) for gen, line in conn.execute("SELECT gen, line FROM legacy_addresses ORDER BY gen, line")]
    assert len(pairs) >= 10, "the installation's archived rows keep their old addresses"
    together = ds.legacy_candidates_of(root, [*pairs, pairs[0], ("no such generation", 1)])
    assert list(together) == sorted({*pairs, ("no such generation", 1)})
    assert together == {**{pair: ds.legacy_candidates(root, *pair) for pair in pairs}, ("no such generation", 1): []}
    assert all(together[pair] for pair in pairs)


def test_every_coordinate_of_one_read_is_read_in_one_state_of_the_store(history, monkeypatch):
    """A writer that changes a row of a later page while the read holds its first page: the read answers that row
    as it stood (a store whose readers do not block writers), or the writer is refused and nothing changed (one whose
    readers do). Either way the answer is the one a read before the writer gives."""
    root, _rooms = history
    seqs = [entry.seq for entry in ds.iter_rows(root, "chat")][:1_001]
    before = ds.rows_at(root, "chat", seqs)
    page, written = ds._page, []

    def write_later_row():
        try:
            with ds.transaction(root, write=True, wait_sec=0.2) as conn:
                conn.execute("UPDATE dialogue SET dispatch='written while the read held its first page' "
                             "WHERE stream='chat' AND seq=?", (seqs[-1],))
            written.append("written")
        except StoreBusy:
            written.append("refused")

    def paged(conn, where, params):
        text = page(conn, where, params)
        if not written:  # after the first page of this read, before its later ones
            writer = threading.Thread(target=write_later_row)
            writer.start()
            writer.join()
        return text

    monkeypatch.setattr(ds, "_page", paged)
    during = ds.rows_at(root, "chat", seqs)
    monkeypatch.undo()
    assert written in (["written"], ["refused"]) and during == before, written
    after = ds.rows_at(root, "chat", seqs)
    assert (after[seqs[-1]].dispatch == "written while the read held its first page") == (written == ["written"])
    with ds.transaction(root, write=True) as conn:  # the module's history as every other test reads it
        conn.execute("UPDATE dialogue SET dispatch=? WHERE stream='chat' AND seq=?", (before[seqs[-1]].dispatch, seqs[-1]))
    assert ds.rows_at(root, "chat", seqs) == before


_VIEWS = {
    "integrator in Main": ("integrator", lambda rooms: 1),
    "integrator in a Project": ("integrator", lambda rooms: rooms["beta"]),
    "consciousness": ("consciousness", lambda rooms: 1),
    "child": ("child", lambda rooms: rooms["beta"]),
    "nanny": ("nanny", lambda rooms: rooms["beta"]),
}


@pytest.mark.parametrize("view", sorted(_VIEWS))
def test_a_capture_reading_one_coordinate_at_a_time_yields_the_same_view(history, monkeypatch, view):
    root, rooms = history
    role, room_of = _VIEWS[view]
    room = room_of(rooms)
    task = {"id": "turn0001", "chat_id": room}
    spec = dataclasses.replace(mv.ROLE_DEFAULTS[role], room_id=str(room))

    def captured():
        mv._STORIES.clear()
        snapshot = mv.capture_memory_view(root, dict(task), spec)
        assert snapshot.active, snapshot.store_status
        return job.view_sha256(snapshot), mv.snapshot_json(snapshot)

    ordinary = captured()
    asked = []
    alone = _one_at_a_time(ds.rows_at)
    monkeypatch.setattr(ds, "rows_at", lambda root, stream, seqs: asked.append(len(seqs := list(seqs))) or alone(
        root, stream, seqs))
    one_at_a_time = captured()
    monkeypatch.undo()
    assert one_at_a_time == ordinary, view
    assert captured() == ordinary, "a second capture in this process reads the same view"
    if role in ("integrator", "consciousness"):
        assert max(asked) > 1_000, "the capture read more rows at once than two pages hold"
