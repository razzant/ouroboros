"""Chronicle reads: lock-free while the index is current, the publisher's locked catch-up otherwise."""
import contextlib
import errno
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace

import pytest

from ouroboros import chat_chain, chronicle_import, chronicle_store, memory_inventory
from ouroboros import memory_view as mv, store as sqlite, store_timing
from ouroboros.chronicle_import import legacy_frontier
from ouroboros.chronicle_store import ChronicleStore, ChronicleViewReader, capture, source_time_span
from ouroboros.context_timing import measured_sections, section_spans
from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
from ouroboros.tools import chronicle_coverage as coverage
from ouroboros.tools.chronicle import _memory_mark, page_covers
from tests._chronicle_busy import _Pauses, _can_begin, _leave_index_behind, _work
from tests import _memory_inventory_shared as shared

MIND = {"kind": "mind", "task_id": "t1", "focus": {"role": "root", "task_id": "t1"}}


def _note(store, text, room="r"):
    result = store.write_note(room_id=room, task_id="t1", text=text, author=MIND)
    assert result.ok, result
    return result.record


def _counted_locks(monkeypatch):
    taken, real = [], chronicle_store.acquire_exclusive_file_lock
    monkeypatch.setattr(chronicle_store, "acquire_exclusive_file_lock",
                        lambda *args, **kwargs: taken.append(1) or real(*args, **kwargs))
    return taken


@pytest.mark.skipif(os.name == "nt", reason="native inode checks are POSIX only")
def test_chronicle_publisher_keeps_index_on_native_stat_refusal(tmp_path, monkeypatch):
    from ouroboros import store

    chronicle = ChronicleStore(tmp_path)
    kept = _note(chronicle, "already published")
    index = chronicle.index_path.stat()
    stat, refused = os.stat, []

    def fail_at_open(path, *args, **kwargs):
        caller = sys._getframe(1)
        if path in (chronicle.index_path, str(chronicle.index_path)) and (
                caller.f_code.co_name == "counted_connect"
                or (caller.f_back and caller.f_back.f_code.co_name == "_opening_identity")):
            refused.append(1)
            raise PermissionError(errno.EACCES, "refused native probe", str(path))
        return stat(path, *args, **kwargs)

    with monkeypatch.context() as changes:
        changes.setattr(os, "stat", fail_at_open)
        with pytest.raises(store.StoreOpenUnavailable, match="EACCES"):
            with chronicle._publishing():
                pytest.fail("the index was opened")
    assert refused == [1] and os.path.samestat(index, chronicle.index_path.stat())
    assert chronicle.get(kept["id"])["text"] == "already published"


def _reads(store, record_id):
    """Every reader, once: what a capture asks the chronicle."""
    return (store.get(record_id)["text"], [r["id"] for r in store.room_records("r")], [r["id"] for r in store.records()],
            store.scan_state(), store.active_marks("r"), store.room_head("r"), store.sealed_row_refs("r"),
            store.pages_of_room("r"), store.observation_snapshot(None)[1]["record_id"])


def test_reads_take_no_lock_and_write_nothing_while_the_index_is_current(tmp_path, monkeypatch):
    store = ChronicleStore(tmp_path)
    kept = _note(store, "kept")
    index = store.index_path.stat()
    taken = _counted_locks(monkeypatch)
    assert _reads(store, kept["id"]) == ("kept", [kept["id"]], [kept["id"]], {}, [], kept["sequence"], set(), [],
                                         kept["id"])
    assert taken == [] and not store.lock_path.exists()
    assert store.index_path.stat().st_mtime_ns == index.st_mtime_ns
    _note(store, "published")  # a publication keeps its lock
    assert taken == [1]


def test_a_read_after_an_unprojected_append_catches_up_under_the_lock(tmp_path, monkeypatch):
    store = ChronicleStore(tmp_path)
    _note(store, "first")
    tx = {"kind": "transaction", "schema": 1, "scan_state": None,
          "records": [{"id": "late", "kind": "note", "room_id": "r", "task_id": "t1", "text": "appended",
                       "author": MIND, "ts": "2026-10-25T00:00:00Z"}]}
    with store.log_path.open("a", encoding="utf-8") as stream:  # a publisher stopped between append and projection
        stream.write(json.dumps(tx) + "\n")
    taken = _counted_locks(monkeypatch)
    assert store.get("late")["text"] == "appended" and taken == [1]
    assert store.get("late")["text"] == "appended" and taken == [1]  # caught up: the next read is lock-free again


def test_without_enforced_kernel_locks_every_read_keeps_the_lock(tmp_path, monkeypatch):
    store = ChronicleStore(tmp_path)
    kept = _note(store, "kept")
    monkeypatch.setattr(chronicle_store, "kernel_file_locks_enforced", lambda *_a, **_k: False)  # the name tier
    taken = _counted_locks(monkeypatch)
    assert store.get(kept["id"])["text"] == "kept" and store.room_records("r") and taken == [1, 1]


@pytest.mark.skipif(os.name == "nt", reason="POSIX advisory locks: any close of a descriptor drops them")
def test_a_raw_read_of_the_index_inside_a_lock_free_read_keeps_its_snapshot_locked(tmp_path):
    """A Files preview of ``index.sqlite3`` (``store.read_file_bytes``) during a lock-free read: the reader's
    connection is counted on the inode like every store connection, so the preview's descriptor stays open until it
    closes and another process cannot take the write lock under the snapshot (``store._borrow``)."""
    from ouroboros import store

    chronicle = ChronicleStore(tmp_path)
    _note(chronicle, "kept")
    probe = ("import sqlite3, sys\ndb = sqlite3.connect(sys.argv[1], timeout=0, isolation_level=None)\n"
             "try:\n    db.execute('BEGIN EXCLUSIVE')\n    print('taken')\nexcept sqlite3.OperationalError:\n"
             "    print('locked')")

    def another_process_writes() -> str:
        return subprocess.run([sys.executable, "-I", "-c", probe, str(chronicle.index_path)], capture_output=True,
                              text=True, timeout=60).stdout.strip()

    with chronicle._index() as db:  # current: the read-only connection's transaction holds SQLite's shared lock
        assert db.execute("SELECT COUNT(*) FROM records").fetchone()[0] == 1
        assert store.read_file_bytes(chronicle.index_path, limit=16) == b"SQLite format 3\x00"
        assert another_process_writes() == "locked"
    assert another_process_writes() == "taken"


def test_a_writer_meeting_a_lock_free_reader_waits_its_own_bound_and_is_told_busy(tmp_path):
    """Lock-free readers hold SQLite's read lock, not the publication lock: the tail facts' zero-wait writer gives up
    at once (its rows wait for the next writer) and a publication past its wait is a typed ``TimeoutError``, never
    SQLite's own five seconds nor an untyped error; once the reader is gone both write."""
    chronicle = ChronicleStore(tmp_path)
    _note(chronicle, "kept")
    expected = chronicle.tail_state()
    with chronicle._index() as db:
        assert db.execute("SELECT COUNT(*) FROM records").fetchone()[0] == 1
        started = time.monotonic()
        assert chronicle.extend_tail(expected, [], {"complete": False}, wait_sec=0) is False
        with pytest.raises(TimeoutError, match="busy"):
            with chronicle._publishing(wait_sec=0.2) as writer:
                writer.execute("INSERT INTO state VALUES ('probe', '1')")
                writer.commit()
        assert time.monotonic() - started < 3
    assert chronicle.extend_tail(expected, [], {"complete": False}, wait_sec=0) is True


def test_a_busy_index_is_contention_never_a_corrupt_file_to_delete(tmp_path):
    """Another connection holding the index's write lock makes the publisher's schema step busy: a typed
    ``TimeoutError``, and the index file stays; only a file that does not decode is deleted and rebuilt."""
    import sqlite3

    chronicle = ChronicleStore(tmp_path)
    kept = _note(chronicle, "kept")
    inode = chronicle.index_path.stat().st_ino
    holder = sqlite3.connect(chronicle.index_path, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(TimeoutError, match="busy"):
            with chronicle._publishing(wait_sec=0):
                pass
        assert chronicle.index_path.stat().st_ino == inode
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert chronicle.get(kept["id"])["text"] == "kept"


def test_the_index_is_locked_before_the_authority_append_so_a_durable_write_never_reports_busy(tmp_path, monkeypatch):
    """A lock-free reader that began between the trial and the journal append could hold the index past the
    publisher's wait, and a write already durable in ``records.jsonl`` was reported busy (a retry wrote it twice). The
    publisher takes the index's write lock before it appends: a reader begun then waits for the commit, and a busy
    index refuses before anything is appended."""
    import sqlite3

    chronicle = ChronicleStore(tmp_path)
    _note(chronicle, "first")
    seen, real_append = [], chronicle_store.append_jsonl

    def append_while_a_reader_begins(path, *args, **kwargs):
        reader = sqlite3.connect(f"{chronicle.index_path.absolute().as_uri()}?mode=ro", uri=True, timeout=0)
        try:
            reader.execute("BEGIN")
            reader.execute("SELECT COUNT(*) FROM records").fetchone()
            seen.append("read")
        except sqlite3.OperationalError as exc:
            seen.append("locked" if "locked" in str(exc) else str(exc))
        finally:
            reader.close()
        return real_append(path, *args, **kwargs)

    monkeypatch.setattr(chronicle_store, "append_jsonl", append_while_a_reader_begins)
    result = chronicle.write_note(room_id="r", task_id="t1", text="second", author=MIND)
    assert result.ok and result.reason == "saved" and seen == ["locked"]
    assert [record["text"] for record in chronicle.room_records("r")] == ["first", "second"]


_JSON_ARROW = re.compile(r"->>?\s*'\$")  # SQLite's JSON operators: 3.38+, above the 3.24 floor (store.py)


def test_no_sql_uses_the_json_arrow_operators_the_sqlite_floor_lacks():
    """``->`` and ``->>`` need SQLite 3.38: on an install whose Python links an older SQLite (Ubuntu 22.04's
    3.37.2) the statement does not prepare, and a capture that reads it fails whole. ``json_extract`` is at the floor."""
    root = pathlib.Path(chronicle_store.__file__).resolve().parents[1]
    sources = [*(root / "ouroboros").rglob("*.py"), *(root / "supervisor").rglob("*.py"), root / "server.py"]
    assert [str(path.relative_to(root)) for path in sources if _JSON_ARROW.search(path.read_text(encoding="utf-8"))] == []
    assert _JSON_ARROW.search("body->'$.metadata.candidate'") and _JSON_ARROW.search("body ->> '$.a'")
    assert not _JSON_ARROW.search("json_extract(body,'$.metadata.candidate')")


def test_a_publication_between_two_reads_is_visible_to_the_second(tmp_path):
    store = ChronicleStore(tmp_path)
    first = _note(store, "first")
    assert [r["id"] for r in store.room_records("r")] == [first["id"]]
    second = _note(ChronicleStore(tmp_path), "second")  # another writer instance, same authority
    assert [r["id"] for r in store.room_records("r")] == [first["id"], second["id"]]


# --- one capture: one state of the index for every reader --------------------------------------------

LIGHT = {"kind": "helper", "route": "configured-light"}
LEGACY = {"kind": "legacy_helper", "writer": "old_consolidator"}
SOURCE = {"store": [7, 7], "frontier": 0}  # what the stored tail facts below were projected from


def _page(store, *refs, at, author=MIND, **kwargs):
    result = store.publish_page(room_id="r", text=f"page over {refs}", author=author,
                                covers={"rows": list(refs), "stream_span": [at, at + len(refs) - 1]}, **kwargs)
    assert result.ok, result
    return result.record["id"]


def _part(store, *members):
    result = store.publish_part(room_id="r", text=f"part over {members}", member_ids=list(members), author=MIND,
                                expected_sequence=store.room_head("r"))
    assert result.ok, result
    return result.record["id"]


def _every_kind(store):
    """A chronicle with every record kind and every derived fact the readers interpret."""
    assert store.ensure_activated()["kind"] == "activation"
    legacy = store.publish([{"id": "legacy-b01-rr", "kind": "legacy", "room_id": "r", "text": "retelling",
                             "author": LEGACY, "metadata": {"legacy_type": "era", "legacy_block": 1}},
                            {"id": "gap-s", "kind": "gap", "room_id": "s", "author": {"kind": "host"},
                             "metadata": {"source_gap": "test"}}]).record["id"]
    pages = [_page(store, f"a{n}", at=n) for n in range(4)]
    nested = _part(store, _part(store, *pages[:2]), _part(store, *pages[2:]))
    for at, accepted in ((10, True), (11, False)):
        assert store.decide(_page(store, f"b{at}", at=at, author=LIGHT), accepted, MIND, "judged").ok
    _page(store, "c1", at=20, author=LIGHT, metadata={"candidate": True})  # pending
    assert store.decide(_page(store, "c2", at=21, author=LIGHT, metadata={"candidate": True}), True, MIND, "adopt").ok
    kept = _note(store, "sealed note")
    sealing = _page(store, "note:" + kept["id"], "a9", at=30)
    assert store.correct(sealing, "said better", MIND).ok
    account = store.publish_account(room_id="r", text="across", sources=[sealing, {"id": legacy}], author=MIND)
    assert store.select_account(account.record["id"], replaces=[sealing], author=MIND, reason="told").ok
    seen = store.mark({"kind": "chronicle", "id": sealing}, "keep", MIND, room_id="r").record["id"]
    store.mark({"kind": "task", "task_id": "t1"}, "for all", MIND, room_id="s", scope="global")
    gone = store.mark({"kind": "task", "task_id": "t1"}, "later", MIND, room_id="r").record["id"]
    assert store.set_mark_view(seen, "meaning", MIND, "enough").ok and store.release_mark(gone, MIND, "done").ok
    with store.log_path.open("a", encoding="utf-8") as stream:
        stream.write('{"kind": "transaction", "records": [\n')  # a torn transaction: an addressed journal gap
    assert store.publish([], scan_state={"probe": {"k": 1}}).ok
    store.mark({"kind": "task", "task_id": "t1"}, "the room's newest record", MIND, room_id="r")  # not a head kind
    _helper_parts(store)
    rows = [[0, 0, "a" * 64, None, {"type": "x"}, None], [1, 5, "b" * 64, [3, 4], {"type": "task_summary"}, "done"],
            [2, 9, "c" * 64, None, {"direction": "out"}, ""]]
    assert store.extend_tail(None, rows, {"source": SOURCE, "upper": 10, "anchor": [9, "c" * 64], "complete": True})
    return nested


def _helper_parts(store):
    """Room s: dated pages, and a helper's part that acts, one the mind rejected and a candidate (``_status``)."""
    pages = []
    for n in range(3):
        covers = {"rows": [f"s{n}"], "stream_span": [n, n], "ts_span": {"start": f"2026-09-0{n + 1}T00:00:00+00:00",
                                                                       "end": f"2026-09-0{n + 1}T01:00:00+00:00"}}
        page = store.publish_page(room_id="s", text=f"page of s over s{n}", author=LIGHT if n else MIND, covers=covers)
        assert page.ok, page
        pages.append(page.record["id"])
    for n, metadata in ((0, {}), (1, {}), (2, {"candidate": True})):
        part = store.publish_part(room_id="s", text=f"part over s{n}", member_ids=[pages[n]], author=LIGHT,
                                  expected_sequence=store.room_head("s"), metadata=metadata)
        assert part.ok, part
        if n == 1:
            assert store.decide(part.record["id"], False, MIND, "not this one").ok


def _readers(store, nested):
    ids = [record["id"] for record in store.records()] + ["missing"]
    return ([store.get(record_id) for record_id in ids], store.records(), store.records("r"),
            store.records(kinds=("page", "part")), store.records("r", kinds=("note", "mark"), after_seq=3),
            store.room_records("r"), store.room_records("r", after_seq=8), store.room_records("s"),
            store.pages_of_room("r"), store.interpreted(kinds=("page",), author_kind="helper"), store.interpreted("r", kinds=("page",), author_kind="helper"), store.accounts(),
            store.folded_members(nested), store.sealed_row_refs("r"), store.sealed_row_refs("x"),
            memory_inventory.legacy_pointer_rows(store), store.active_marks(None), store.active_marks("r"),
            store.active_marks("r", include_global=False), store.active_marks("x"), store.scan_state(),
            store.activation(), store.room_head("r"), store.room_head("s"), store.room_head("x"), store.journal_size(),
            store.room_records(None), store.room_records(None, kinds=("note",)),
            store.room_records("r", kinds=("legacy",)), store.acting_pages(), store.acting_pages("s"),
            store.acting_pages("x"), store.acting_parts(), store.tail_state(), store.tail_facts(SOURCE),
            store.tail_facts(SOURCE, terminal_only=True), store.tail_facts({"store": [0], "frontier": 0}))


def _pinned_facts(store):
    return [row for page in store._pinned().tail_pages for row in page.rows()]


def test_every_reader_inside_a_capture_answers_as_the_index_and_enters_it_once(tmp_path, monkeypatch):
    store = ChronicleStore(tmp_path)
    nested = _every_kind(store)
    outside = _readers(store, nested)
    assert outside[13] and outside[9] and outside[11] and outside[12] and any(r["kind"] == "gap" for r in outside[1])
    entered, real = [], ChronicleStore._index
    monkeypatch.setattr(ChronicleStore, "_index", lambda self: entered.append(1) or real(self))
    with chronicle_store.capture(tmp_path):
        inside = _readers(store, nested)
    assert entered == [1]  # the capture's own read; its readers ask the snapshot
    assert inside == outside


@pytest.mark.parametrize("scope, held, entered", [("terminal", [1, 2], 2), ("none", [], 3)])
def test_a_capture_holds_the_tail_rows_its_view_reads_and_answers_every_reader_as_the_index(
        tmp_path, monkeypatch, scope, held, entered):
    store = ChronicleStore(tmp_path)
    nested = _every_kind(store)
    outside = _readers(store, nested)
    assert outside[-3][1] and outside[-2][1] and outside[-1] is None  # the readers ask the stored tail facts
    count, real = [], ChronicleStore._index
    monkeypatch.setattr(ChronicleStore, "_index", lambda self: count.append(1) or real(self))
    with chronicle_store.capture(tmp_path, tail=scope):
        assert [row[0] for row in _pinned_facts(store)] == held  # the rows its view reads, no more
        assert store.tail_facts({"store": [0], "frontier": 0}) is None
        assert count == [1]  # a source mismatch is known from the pinned state, without another index read
        inside = _readers(store, nested)
    assert inside == outside and len(count) == entered  # only matching, unheld tail reads reopen the index


def _counts_from_bodies(store):
    """The reference: every room's acting pages and parts read whole, as the counts were read before."""
    counts = {"pages_by_me": 0, "latest_by_me": "", "helper_pages": 0, "parts": 0}
    for room in sorted({str(record["room_id"]) for record in store.records(kinds=("page", "part"))}):
        for record in store.pages_of_room(room):
            if record["kind"] == "part":
                counts["parts"] += 1
            elif (record.get("author") or {}).get("kind") == "mind":
                counts["pages_by_me"] += 1
                counts["latest_by_me"] = max(counts["latest_by_me"], str(record.get("ts") or "")[:10])
            else:
                counts["helper_pages"] += 1
    return counts


def test_the_story_counts_and_a_room_s_pages_are_counted_in_the_index_without_reading_a_body(tmp_path, monkeypatch):
    store = ChronicleStore(tmp_path)
    _every_kind(store)
    expected, rooms = _counts_from_bodies(store), {}
    for room in ("r", "s", "x"):
        pages = [record for record in store.pages_of_room(room) if record["kind"] == "page"]
        ends = [end for record in pages if (end := (record["covers"].get("ts_span") or {}).get("end"))]
        rooms[room] = (len(pages), str(source_time_span(ends).get("end") or "") if ends else "")
    assert expected["helper_pages"] and expected["parts"] == 4 and rooms["s"] == (3, "2026-09-03T01:00:00+00:00")
    parsed, real = [], json.loads
    monkeypatch.setattr(chronicle_store, "json", SimpleNamespace(dumps=json.dumps,
                                                                 loads=lambda text: parsed.append(text) or real(text)))
    for held in (contextlib.nullcontext, lambda: chronicle_store.capture(tmp_path)):
        with held():
            parsed.clear()
            assert memory_inventory.story_counts(store) == expected
            assert {room: (facts["pages"], facts["last_covered"]) for room in rooms
                    for facts in [memory_inventory.room_facts(store, room, [], {}, 0)]} == rooms
        assert not [text for text in parsed if " over " in text]  # no page or part read whole


def test_a_capture_reads_one_state_and_holds_no_read_transaction_while_its_readers_run(tmp_path):
    store = ChronicleStore(tmp_path)
    first = _note(store, "first")
    with chronicle_store.capture(tmp_path):
        second = _note(ChronicleStore(tmp_path), "second")  # a publisher commits while the capture is pinned
        assert [r["id"] for r in store.room_records("r")] == [first["id"]] and store.get(second["id"]) is None
        assert store.room_head("r") == first["sequence"]  # every reader of the capture: the one state it read
    assert [r["id"] for r in store.room_records("r")] == [first["id"], second["id"]]


# --- the stored tail facts in pages: one state of the index, no answer the size of the tail --------------------

_ONE_SHOT = "SELECT json_group_array(json_array(pos,seq,row_sha256,json(legacy),json(meta),terminal)) FROM tail_rows"


def _tail_store(root, rows=10):
    """A chronicle whose stored tail holds ``rows`` rows, every third with a terminal status, one with an astral
    character (a whole-tail answer string would be four bytes a character for it)."""
    store = ChronicleStore(root)
    assert store.publish([], scan_state={"probe": 1}).ok
    facts = [[n, 100 + n, f"{n:064x}", ["gen", n] if n % 2 else None,
              {"chat_id": 1, "text_chars": n, **({"sender_label": 'Ann \U0001F600\x1e"line"'} if n == 4 else {})},
              "completed" if n % 3 == 0 else None] for n in range(rows)]
    state = {"source": SOURCE, "upper": 100 + rows, "anchor": [99 + rows, facts[-1][2]], "complete": True}
    assert store.extend_tail(None, facts, state, replace=True)
    return store


def _one_shot(store, terminal_only=False):
    """The rows the whole-tail read gave: one statement, one string."""
    import sqlite3

    with contextlib.closing(sqlite3.connect(f"{store.index_path.as_uri()}?mode=ro", uri=True)) as db:
        sql = _ONE_SHOT + (" WHERE terminal IS NOT NULL" if terminal_only else "")
        return sorted(json.loads(db.execute(sql).fetchone()[0]))


class _Answers(list):
    """The rows each page answered; ``markers``: a weak reference to the marker of each page answered as bytes,
    ``open``: whether a read transaction is."""


class _Marker:
    """Hangs on a page's buffer, which no weak reference reaches, and lives as long as the buffer does."""

    def __init__(self, n):
        self.n = n  # the page's place among the pages answered as bytes


class _Buffer(bytes):
    """A page's bytes as the reader is given them, with its marker."""


def _pages(monkeypatch, between=None, statement="max(pos)", *, count_rows=None):
    """The rows of each tail page (or each page of another ``statement``: the records'), as the index connection a
    reader is given answers it; ``between`` runs before every page after the first, inside the reader's open read
    transaction."""
    answers, real = _Answers(), ChronicleStore._index
    answers.markers, answers.open = [], False

    class Connection:
        def __init__(self, db):
            self.db = db

        def execute(self, sql, *args):
            if statement not in sql:
                return self.db.execute(sql, *args)
            if answers and between is not None:
                between()
            row = self.db.execute(sql, *args).fetchone()
            if count_rows is not None:
                answers.append(count_rows(row[0]))
            else:  # Tail page: count the actual ordinary and terminal frames, independently of SQL count(*).
                count = sum(blob.count(b"\x1e") + 1 for blob in row[:2] if blob)
                assert count == row[-1]
                answers.append(count)
            if isinstance(row[0], bytes):  # kept by nothing here but its marker's weak reference
                buffer = _Buffer(row[0])
                buffer.marker = _Marker(len(answers.markers))
                answers.markers.append(weakref.ref(buffer.marker))
                row = (buffer, *row[1:])
            return SimpleNamespace(fetchone=lambda: row)

    @contextlib.contextmanager
    def index(self, **kwargs):
        with real(self, **kwargs) as db:
            answers.open = True
            try:
                yield Connection(db)
            finally:
                answers.open = False

    monkeypatch.setattr(ChronicleStore, "_index", index)
    return answers


@pytest.mark.parametrize("page", [1, 3, 2_000])
def test_the_stored_tail_is_read_in_pages_into_the_rows_one_whole_read_gave(tmp_path, monkeypatch, page):
    from ouroboros import chronicle_pages

    store = _tail_store(tmp_path)
    whole, terminal = _one_shot(store), _one_shot(store, terminal_only=True)
    assert [row[0] for row in whole] == list(range(10)) and [row[0] for row in terminal] == [0, 3, 6, 9]
    monkeypatch.setattr(chronicle_store, "_TAIL_PAGE", page)
    answers = _pages(monkeypatch)
    parsed = []

    def parse(text, **kwargs):
        parsed.append(answers.open)
        return json.loads(text, **kwargs)

    monkeypatch.setattr(chronicle_pages, "json", SimpleNamespace(dumps=json.dumps, loads=parse))
    for scope, rows in (("all", whole), ("terminal", terminal)):
        answers.clear()
        parsed.clear()
        with chronicle_store.capture(tmp_path, tail=scope):
            assert not parsed  # a pure capture hands the same bytes to its eventual readers
            assert _pinned_facts(store) == rows and store.tail_facts(SOURCE, terminal_only=True)[1] == terminal
        assert parsed and not any(parsed)
        # A statement a page, never more rows than a page in one answer, and the empty page that ends the read.
        assert answers == [min(page, len(rows) - done) for done in range(0, len(rows), page)] + [0]
    answers.clear()
    assert store.tail_facts(SOURCE) == (store.tail_state(), whole)  # outside a capture the index reads pages too
    assert answers == [min(page, 10 - done) for done in range(0, 10, page)] + [0]


def test_the_terminal_index_is_created_on_tail_replacement_only(tmp_path, monkeypatch):
    import sqlite3

    store = _tail_store(tmp_path)
    with contextlib.closing(sqlite3.connect(store.index_path)) as db:
        db.execute("DROP INDEX tail_terminal")
        db.commit()
        version = db.execute("PRAGMA user_version").fetchone()
        before = store.tail_state(), _one_shot(store)
        with chronicle_store.capture(tmp_path, tail="terminal", read_only=True):
            assert store.tail_facts(SOURCE, terminal_only=True) == (before[0], _one_shot(store, terminal_only=True))
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='tail_terminal'").fetchone() is None
        assert store.publish([], scan_state={"another_fact": 1}).ok
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='tail_terminal'").fetchone() is None
        assert (store.tail_state(), _one_shot(store)) == before

        traced, connect = [], sqlite3.connect

        def observe(*args, **kwargs):
            connection = connect(*args, **kwargs)
            connection.set_trace_callback(traced.append)
            return connection

        clears, execute = [], chronicle_store.store._StoreConnection.execute

        def observe_clear(connection, sql, *args):
            if sql == "DELETE FROM tail_rows":
                clears.append({op[1] for op in execute(connection, "EXPLAIN " + sql)})
            return execute(connection, sql, *args)

        monkeypatch.setattr(sqlite3, "connect", observe)
        monkeypatch.setattr(chronicle_store.store._StoreConnection, "execute", observe_clear)
        row = before[1][0]
        state = {**before[0], "source": {**SOURCE, "meta": 16}, "upper": row[1] + 1, "anchor": row[1:3]}
        assert store.extend_tail(before[0], [row], state, replace=True)
        phases = [sql for sql in traced if sql.startswith(("DELETE FROM tail_rows", "CREATE INDEX IF NOT EXISTS tail_terminal"))]
        assert len(phases) == 2 and phases[0] == "DELETE FROM tail_rows"
        assert len(clears) == 1 and "Clear" in clears[0] and "Delete" not in clears[0]
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='tail_terminal'").fetchone() == (1,)
        assert db.execute("PRAGMA user_version").fetchone() == version
        assert store.tail_facts(state["source"]) == (state, [row])


def test_tail_pages_join_coordinate_ranges_without_changing_ordinal_selection(tmp_path, monkeypatch):
    store = ChronicleStore(tmp_path)
    assert store.publish([], scan_state={"probe": 1}).ok
    rows = [[pos, seq, f"{pos:064x}", ["gen", pos], {"task_id": f"t{pos}", "read_spans": {"task_id": "nested\x1eignored"}},
             "" if pos != 2 else None] for pos, seq in enumerate((10, 40, 20, 30, 50))]
    state = {"source": SOURCE, "upper": 51, "anchor": rows[-1][1:3], "complete": True}
    assert store.extend_tail(None, rows, state, replace=True)
    monkeypatch.setattr(chronicle_store, "_TAIL_PAGE", 2)  # the first two ranges overlap in coordinate order
    with chronicle_store.capture(tmp_path):
        _, pages = store.tail_fact_pages(SOURCE)
        assert [row for page in pages for row in page.rows()] == sorted(rows, key=lambda row: row[1])
        assert [fact for page in pages for fact in page.at_positions({2})] == [rows[2]]
        assert set().union(*(page.tasks() - {""} for page in pages)) == {f"t{pos}" for pos in range(5)}
    _, pages = store.tail_fact_pages(SOURCE, terminal_only=True, after_pos=0)
    assert [row for page in pages for row in page.terminals()] == [rows[3], rows[1], rows[4]]
    assert store.tail_facts(SOURCE) == (state, rows)  # explicit stored facts keep their position order


def test_stored_lineage_warm_decodes_only_candidate_frames_and_leaves_exact_rows_for_retries(tmp_path, monkeypatch):
    from ouroboros import chronicle_pages as pages

    store = ChronicleStore(tmp_path)
    assert store.publish([], scan_state={"probe": 1}).ok
    metas = [{}, {"task_id": 'Задача \\" 🌱', "parent_task_id": False}, {"unrelated": "é"},
             {"parent_task_id": {"values": [1, None]}, "root_task_id": -3}, {},
             {"reply_to": {"task_id": "nested-only"}}, {"root_task_id": ["é", True]}, {},
             {"task_id": "terminal"}, {}]
    rows = [[pos, pos + 3, f"{pos:064x}", None, meta, "" if pos == 8 else None]
            for pos, meta in enumerate(metas)]
    assert store.extend_tail(None, rows, {"source": SOURCE}, replace=True)
    _, (page,) = store.tail_fact_pages(SOURCE)
    calls, load = [], pages._load
    expected_tasks = {str(row[4].get(key) or "") for blob in (page.blob, page.terminal_blob)
                      for row in load(blob) for key in pages.TASK_KEYS}  # the former complete warm pass

    def observed(blob):
        facts = load(blob)
        calls.append(tuple(row[0] for row in facts))
        return facts

    monkeypatch.setattr(pages, "_load", observed)
    assert page.tasks() == expected_tasks
    assert calls == [(1, 3, 6), (8,)]  # the scanner proves the nested lookalike is not a task field
    assert list(page.rows()) == list(page.rows()) == rows and page.tasks() == expected_tasks
    all_ordinary = (0, 1, 2, 3, 4, 5, 6, 7, 9)
    assert calls[2:] == [all_ordinary, all_ordinary, (1, 3, 6)] and page.terminal_blob is None  # decoded once, let go
    assert list(page.at_positions({2})) == [rows[2]]


def test_stored_lineage_warm_keeps_an_escaped_key_even_when_the_literal_marker_is_absent():
    from ouroboros.chronicle_pages import FactPage

    page = FactPage(rb'[0,4,"row",null,{"ta\u0073k_id":"id \u00e9"},null]', None, 1, (4, 4))
    assert page.tasks() == {"id é", ""}


def test_stored_lineage_warm_preserves_the_old_sqlite_decode_error_without_task_keys(monkeypatch):
    import sqlite3

    from ouroboros import chronicle_pages as pages

    monkeypatch.setattr(pages, "sqlite3", SimpleNamespace(sqlite_version_info=(3, 37, 2),
                                                         OperationalError=sqlite3.OperationalError))
    page = pages.FactPage(b'[0,4,"row",null,{"number":NaN},null]', None, 1, (4, 4))
    with pytest.raises(sqlite3.OperationalError, match="malformed JSON"):
        page.tasks()


def test_repacking_a_tail_wide_overlap_keeps_exact_frames_without_copying_source_payloads():
    from ouroboros.chronicle_pages import FactPage, coordinate_pages

    slices = []

    class Source(bytes):
        def __getitem__(self, key):
            value = super().__getitem__(key)
            if isinstance(key, slice):
                slices.append(len(value))
            return value

        def split(self, *args, **kwargs):
            frames = super().split(*args, **kwargs)
            slices.extend(map(len, frames))
            return frames

    # The first coordinate in the last page joins all earlier ordinal pages into one band.
    keys = (10, 20, 20, 40, 50, 60, 70, 80, 90, 1, 20, 100)
    rows = [[pos, seq, f"{pos:064x}", ["gen", pos], {"body": 'é 🌱 \\" \x1e' * 64},
             "done" if pos % 3 == 2 and pos != 11 else None] for pos, seq in enumerate(keys)]
    packed = [(row[1], row[5] is not None, json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode())
              for row in rows]

    def make_page(part):
        blobs = [Source(b"\x1e".join(frame for _, lane, frame in part if lane == terminal)) for terminal in (False, True)]
        bounds = min(row[0] for row in part), max(row[0] for row in part)
        return FactPage(*blobs, len(part), bounds)

    result = coordinate_pages([make_page(packed[n:n + 3]) for n in range(0, len(rows), 3)], 3)
    # The prior implementation sorted complete frame bytes by (seq, terminal, frame).
    control = sorted(packed)
    expected = [make_page(control[n:n + 3]) for n in range(0, len(rows), 3)]
    assert [(page.blob, page.terminal_blob, page.count, page.bounds) for page in result] == [
        (page.blob, page.terminal_blob, page.count, page.bounds) for page in expected]
    assert max(slices, default=0) <= 3  # frame-sized copies from split/slice would cross the source-buffer boundary
    assert [fact for page in result for fact in page.rows()] == [json.loads(row[2]) for row in control]


@pytest.mark.parametrize("locks", ["kernel", "name"])
def test_a_writer_between_two_pages_waits_for_the_read_and_the_next_capture_holds_its_rows(tmp_path, monkeypatch, locks):
    """A capture's pages share its one read transaction (on the name tier, the publication lock): a commit between
    two of them would change what the later pages read, so a zero-wait writer is told busy and stores nothing.
    Once the capture closed it stores, and the next capture holds its row."""
    store = _tail_store(tmp_path)
    whole, state = _one_shot(store), store.tail_state()
    extra, later = [[10, 110, "e" * 64, None, {"chat_id": 1}, None]], {**state, "upper": 111, "anchor": [110, "e" * 64]}
    if locks == "name":
        monkeypatch.setattr(chronicle_store, "kernel_file_locks_enforced", lambda *_a, **_k: False)
    monkeypatch.setattr(chronicle_store, "_TAIL_PAGE", 3)
    tried = []
    answers = _pages(monkeypatch, lambda: tried.append(ChronicleStore(tmp_path).extend_tail(state, extra, later)))
    with chronicle_store.capture(tmp_path):
        assert _pinned_facts(store) == whole
    assert answers == [3, 3, 3, 1, 0] and tried == [False] * 4  # refused before each page after the first
    assert ChronicleStore(tmp_path).extend_tail(state, extra, later)
    with chronicle_store.capture(tmp_path):
        assert _pinned_facts(store) == whole + extra


# --- the records in pages too: no answer the size of the chronicle, none parsed while the read is open ------------

def _record_page_count(page):
    # Count frames actually delivered, independently of both SQL count(*) and the production decoder.
    count = 0
    with io.BytesIO(page) as frames:
        while header := frames.readline():
            assert header.endswith(b"\n")
            size = max(0, json.loads(header)[-1])
            assert frames.seek(size, io.SEEK_CUR) <= len(page)
            count += 1
    return count


def _record_count(store):
    import sqlite3

    with contextlib.closing(sqlite3.connect(f"{store.index_path.as_uri()}?mode=ro", uri=True)) as db:
        return db.execute("SELECT count(*) FROM records").fetchone()[0]


@pytest.mark.parametrize("page", ["standard", "the count", "one less"])
def test_a_capture_reads_the_records_in_pages_of_bytes_and_parses_them_after_its_read(tmp_path, monkeypatch, page):
    """The records a page at a time by sequence, 2 000 a page as the store reads them, one statement a page answering
    bytes (a whole answer as a string is four bytes a character for one astral character). A short page is the last:
    ``count // size + 1`` statements, the empty one after an exact multiple's full last page included. Once the read
    transaction closed the pages parse in turn, no buffer of a page before one alive when it does, and every reader
    answers as the index does."""
    store = ChronicleStore(tmp_path)
    nested = _every_kind(store)
    _note(store, "Ann \U0001F600")
    outside, count = _readers(store, nested), _record_count(store)
    assert chronicle_store._RECORD_PAGE == 2_000 and 2 < count < 2_000
    size = {"standard": 2_000, "the count": count, "one less": count - 1}[page]
    monkeypatch.setattr(chronicle_store, "_RECORD_PAGE", size)
    answers = _pages(monkeypatch, statement=chronicle_store._RECORD_PAGE_SQL, count_rows=_record_page_count)
    parsed, decode = [], chronicle_store._decode_record_page

    def parse(page):
        n = page.marker.n  # also proves each page was returned as bytes, including an empty final page
        parsed.append((n, answers.open, sum(ref() is not None for ref in answers.markers[:n])))
        return decode(page)

    monkeypatch.setattr(chronicle_store, "_decode_record_page", parse)
    with chronicle_store.capture(tmp_path):
        inside = _readers(store, nested)
    assert inside == outside and answers == [size] * (count // size) + [count % size], answers
    assert parsed == [(n, False, 0) for n in range(count // size + 1)], parsed
    assert all(ref() is None for ref in answers.markers)


@pytest.mark.parametrize("count, pages", [(1_999, [1_999]), (2_000, [2_000, 0]), (2_001, [2_000, 1])])
def test_record_pages_keep_headers_paired_with_exact_bodies_at_the_real_page_boundary(tmp_path, monkeypatch, count, pages):
    store = ChronicleStore(tmp_path)
    assert store.publish([], scan_state={"fixture": True}).ok
    # Sparse keys and distinct headers and bodies make skipping, repeating or mispairing any row observable.
    expected = [(2 * n + 1, f"record-{n}", "note" if n % 2 else "gap", f"room-{n % 3}", f"target-{n}",
                 json.dumps({"text": f"body-{n}"})) for n in range(count)]
    with store._publishing() as db:
        db.executemany("INSERT INTO records VALUES (?,?,?,?,?,?)", expected)
        db.commit()

    answers = _pages(monkeypatch, statement=chronicle_store._RECORD_PAGE_SQL, count_rows=_record_page_count)
    with capture(tmp_path, tail="none"):
        assert [tuple(row) for row in store._pinned().records] == expected
    assert answers == pages


def test_record_page_carries_a_wide_text_body_without_json_reencoding(tmp_path):
    store = ChronicleStore(tmp_path)
    kept = _note(store, 'wide "quote" \\ and \r\n\U0001f600\x00\n' * 512)
    with store._index() as db:
        stored = db.execute("SELECT body FROM records WHERE id=?", (kept["id"],)).fetchone()[0].encode()
        page, last, count = db.execute(chronicle_store._RECORD_PAGE_SQL, (0, chronicle_store._RECORD_PAGE)).fetchone()
    assert (last, count) == (kept["sequence"], 1)
    assert isinstance(page, bytes) and stored in page and len(page) < len(stored) + 512


def test_record_frames_preserve_unusual_headers_and_leave_malformed_body_text_lazy(tmp_path):
    store = ChronicleStore(tmp_path)
    room = 'room[,"\\\r\n\x00\U0001f680'
    first, bad, last = [_note(store, text, room=room) for text in ('first \\n\x00\U0001f680\r\n', 'bad', 'last')]
    # TEXT from an older projection need not use today's compact serialization. The unread malformed row also
    # has a physical LF, a header-like prefix and NUL; capture must leave its failure until an addressed read.
    pretty = "\r\n" + json.dumps({k: v for k, v in first.items() if k != "sequence"},
                                ensure_ascii=False, indent=2).replace("\n", "\r\n") + "\r\n"
    malformed = '\r\n[7,"header-like",0]\n\x00\U0001f680'
    with store._publishing() as db:
        db.executemany("UPDATE records SET body=? WHERE id=?", [(pretty, first["id"]), (malformed, bad["id"])])
        db.commit()
        expected = db.execute("SELECT sequence,id,kind,room,target,body FROM records ORDER BY sequence").fetchall()

    with measured_sections(), capture(tmp_path, tail="none"):
        rows = store._pinned().records
        assert [tuple(row) for row in rows] == expected
        assert store.get(first["id"]) == first and store.get(last["id"]) == last
        assert rows[1][5] == malformed and section_spans()["work"]["records_parsed"] == 2
        with pytest.raises(json.JSONDecodeError):
            store.get(bad["id"])


def test_a_blob_in_the_text_column_still_refuses_capture_before_any_reader(tmp_path):
    import sqlite3

    store = ChronicleStore(tmp_path)
    kept = _note(store, "the index had TEXT")
    with store._publishing() as db:
        db.execute("UPDATE records SET body=? WHERE id=?", (b"{}", kept["id"]))
        db.commit()
    with pytest.raises(sqlite3.OperationalError, match="JSON cannot hold BLOB"):
        with capture(tmp_path, tail="none"):
            pytest.fail("the BLOB reached the capture as text")


def test_automatic_view_omits_only_the_page_row_array_on_the_pinned_cut(tmp_path, monkeypatch):
    import sqlite3
    from dataclasses import replace

    rooms = shared.world(tmp_path)
    store, alpha, beta = ChronicleStore(tmp_path), str(rooms["alpha"]), str(rooms["beta"])
    alpha_row = next(address["row_sha256"] for address, _row, pos in chat_chain.iter_rows(tmp_path) if pos == 13)
    refs = [f"{n:064x}" for n in range(400, 0, -1)]  # exact reader keeps the original nonascending order
    covers = {"rows": [*refs, alpha_row], "rooms": {alpha: [alpha_row], beta: refs}, "stream_span": [13, 14],
              "ts_span": source_time_span(["2026-09-03T00:03:00+00:00", "2026-09-03T00:04:00+00:00"])}
    page = store.publish_page(room_id=beta, text="From both rooms: café 🚀.", covers=covers, author=MIND)
    assert page.ok
    ident = page.record["id"]
    part = store.publish_part(room_id=beta, text="A wider history.", member_ids=[ident], author=MIND,
                              expected_sequence=store.room_head(beta))
    assert part.ok
    account = store.publish_account(room_id="1", text="Both Projects.", sources=[part.record["id"]], author=MIND)
    assert account.ok and store.select_account(account.record["id"], replaces=[part.record["id"]],
                                              author=MIND, reason="One account").ok
    assert store.correct(ident, "An attributed correction.", MIND).ok
    # Finish the requisite tail before comparing captures; the independent full reader sees the same cut.
    assert memory_inventory.fill_tail(tmp_path, lambda: False)["state"] == "done"

    exact, acting = store.get(ident), store.acting_pages()
    interpreted = store.interpret([exact])[0]
    decode, bytes_seen = chronicle_store._decode_record_page, {}
    connect, statements = sqlite3.connect, []

    def trace(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    def observe(blob):
        rows = decode(blob)
        for _sequence, node, _kind, _room, _target, body in rows:
            if node == ident:
                bytes_seen["page"] = len(body.encode())
        return rows

    monkeypatch.setattr(chronicle_store, "_decode_record_page", observe)
    monkeypatch.setattr(sqlite3, "connect", trace)
    for role in ("integrator", "child", "nanny"):
        spec = replace(mv.ROLE_DEFAULTS[role], room_id=alpha)
        task = {"id": "turn0001", "chat_id": int(alpha)}
        capture_args = {key: value for key, value in memory_inventory.view_capture_args(spec).items()
                        if key != "compact_pages"}
        mv._STORIES.clear()
        with capture(tmp_path, **capture_args):  # an ordinary view_plan changes tail/seals, not the record contract
            assert store.get(ident) == exact and store.acting_pages() == acting
            full_size, full = bytes_seen["page"], mv.capture_memory_view(tmp_path, task, spec)
            # The page took the row; what stands in view over it now is the account that tells its part.
            assert full.active and [seal["id"] for seal in full.room["sealed_by"]] == [account.record["id"]]

        mv._STORIES.clear()
        statements.clear()
        compact = mv.capture_memory_view(tmp_path, task, spec)
        assert compact.active and mv.snapshot_json(compact) == mv.snapshot_json(full), role
        assert bytes_seen["page"] < full_size - 400 * 64, role  # removed before copying through the frame
        assert not any(sql.startswith("SELECT sequence,body FROM records WHERE") for sql in statements), role

    with capture(tmp_path, tail="none", compact_pages=True) as memo:
        view = ChronicleViewReader(tmp_path).get(ident)
        assert "rows" not in view["covers"] and view["covers"]["count"] == len(covers["rows"])
        assert view["covers"]["rooms"] == covers["rooms"] and alpha_row in store.sealed_row_refs(alpha)
        found = store.get(ident)
        assert found == exact and chronicle_store.body_sha256(found) == chronicle_store.body_sha256(exact)
        assert store.interpret([found]) == [interpreted]
        with capture(tmp_path, tail="none", compact_pages=False) as nested:
            assert nested is memo
            assert store.records(beta, kinds=("page",), after_seq=exact["sequence"] - 1, limit=1) == [exact]
            assert store.interpreted(beta, kinds=("page",)) == [interpreted]
            assert store.room_records(beta, kinds=("page",)) == [interpreted]
            assert next(r for r in store.pages_of_room(beta) if r["id"] == ident) == interpreted


@pytest.mark.parametrize("tier", ["passive", "name"])
def test_compact_widening_checks_offset_with_the_body_in_one_transaction(tmp_path, monkeypatch, tier):
    import sqlite3

    store = ChronicleStore(tmp_path)
    ident, note = _page(store, "a2", "a1", at=0), _note(store, "kept")
    exact, view = store.get(ident), ChronicleViewReader(tmp_path)
    if tier == "name":
        monkeypatch.setattr(chronicle_store, "kernel_file_locks_enforced", lambda *_a, **_k: False)
    connect, transactions = sqlite3.connect, []

    def trace(*args, **kwargs):
        db, statements = connect(*args, **kwargs), []
        transactions.append(statements)
        db.set_trace_callback(lambda sql: statements.append((sql, db.in_transaction)))
        return db

    monkeypatch.setattr(sqlite3, "connect", trace)
    with capture(tmp_path, tail="none", compact_pages=True, read_only=tier == "passive") as memo:
        transactions.clear()
        with capture(tmp_path, tail="none") as nested:
            assert nested is memo and store.get(note["id"]) == note and not transactions
            assert store.get(ident) == exact
        statements, = transactions  # the body needs one index connection, not another record-frame scan
        # Name-tier catch-up checks the journal before the widening transaction. Its offset is not the pin.
        body = (f"SELECT sequence,body FROM records WHERE id='{ident}'", True)
        assert statements.count(body) == 1
        position = statements.index(body)
        assert position > 0 and statements[position - 1] == ("SELECT value FROM state WHERE key='offset'", True)

        late = store.publish_account(room_id="r", text="Frozen source", sources=[ident], author=MIND)
        assert late.ok and late.record["sources"][0]["sha256"] == chronicle_store.body_sha256(exact)
        transactions.clear()
        with capture(tmp_path, tail="none"):
            assert store.get(late.record["id"]) is None and "rows" not in view.get(ident)["covers"]
            supplied = {**exact, "covers": {"count": 2}}
            assert store.interpret([supplied])[0]["covers"] == supplied["covers"]
            assert not transactions  # metadata, absence and explicit compact bodies are still pinned
            with pytest.raises(OSError, match="changed before the wider page read"):
                store.get(ident)
        statements, = transactions
        assert not any(sql.startswith("SELECT sequence,body FROM records WHERE id=") for sql, _ in statements)


def test_passive_compact_capture_never_catches_up_a_nested_exact_reader(tmp_path, monkeypatch):
    store = ChronicleStore(tmp_path)
    ident = _page(store, "ref", at=0)
    taken, mtime = _counted_locks(monkeypatch), store.index_path.stat().st_mtime_ns
    with capture(tmp_path, tail="none", read_only=True, compact_pages=True):
        # Simulate an interrupted publication: the authority advances without its projection.
        with store.log_path.open("ab") as authority:
            authority.write(b'\n{"kind":"transaction","schema":1,"records":[]}\n')
        with capture(tmp_path, tail="none"):
            with pytest.raises(OSError, match="index is not current"):
                store.records(kinds=("page",))
        assert "rows" not in ChronicleViewReader(tmp_path).get(ident)["covers"]
    assert taken == [] and store.index_path.stat().st_mtime_ns == mtime


def test_old_index_projection_upgrade_preserves_the_journal_and_passive_capture(tmp_path, monkeypatch):
    import sqlite3

    store = ChronicleStore(tmp_path)
    page = store.publish_page(room_id="r", text="Historical page.", author=LIGHT,
                              covers={"rows": ["a2", "a1"], "count": None, "stream_span": [1, 2]})
    assert page.ok
    ident, exact, acting = page.record["id"], store.get(page.record["id"]), store.acting_pages()
    journal = store.log_path.read_bytes()
    with contextlib.closing(sqlite3.connect(store.index_path)) as db:
        old_version = db.execute("PRAGMA user_version").fetchone()
        db.executescript("DROP TRIGGER page_view_insert; DROP TRIGGER page_view_delete; DROP TRIGGER page_view_update; "
                         "DROP TABLE page_view; DELETE FROM state WHERE key='page_view_backfill';")

    taken, mtime = _counted_locks(monkeypatch), store.index_path.stat().st_mtime_ns
    with capture(tmp_path, tail="none", read_only=True, compact_pages=True):
        assert store.get(ident) == exact and store.acting_pages() == acting
    assert store.acting_pages("r") == acting
    assert taken == [] and store.index_path.stat().st_mtime_ns == mtime

    # The existing refill is a writer. It installs the missing projection without resetting the SQLite version,
    # rewriting history or changing what the exact reader and its sealed refs see.
    assert store.extend_tail(None, [], {"source": SOURCE, "upper": 0, "anchor": None, "complete": True}, replace=True)
    assert len(taken) == 1 and store.log_path.read_bytes() == journal
    with store._index() as db:
        assert db.execute("PRAGMA user_version").fetchone() == old_version
    with capture(tmp_path, tail="none", read_only=True, compact_pages=True):
        compact = ChronicleViewReader(tmp_path).get(ident)
        kept = {key: value for key, value in exact["covers"].items() if key != "rows"}
        assert compact == {**exact, "covers": kept} and compact["covers"]["count"] is None
        assert store.get(ident) == exact
        assert store.acting_pages() == acting and store.sealed_row_refs("r") == {"a1", "a2"}
    assert store.get(ident) == exact and len(taken) == 1


@pytest.mark.parametrize(("index_state", "page_commits"), [("fresh", 2), ("current", 1), ("reset", 3)])
def test_native_page_then_note_needs_no_backfill_transaction(tmp_path, monkeypatch, index_state, page_commits):
    import sqlite3

    store = ChronicleStore(tmp_path)
    if index_state != "fresh":
        first = _page(store, "ref-first", at=0)
    if index_state == "reset":
        with contextlib.closing(sqlite3.connect(store.index_path)) as db:
            db.execute("PRAGMA user_version=4")
            db.execute("INSERT INTO page_view VALUES (999999,'{}','[]')")  # no old page deletion will reach it
            db.commit()

    statements, connect = [], sqlite3.connect

    def observe(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    def commits():
        return sum(sql.strip().rstrip(";").upper() == "COMMIT" for sql in statements)

    monkeypatch.setattr(sqlite3, "connect", observe)
    page = _page(store, "ref-page", at=1)
    assert commits() == page_commits  # explicit COMMIT statements for publication, reset and replay as applicable
    assert not any(sql.startswith("SELECT max(sequence),count(*) FROM (SELECT sequence FROM records")
                   for sql in statements)  # a reset must not leave a replay suffix to backfill
    statements.clear()
    _note(store, "after the native page")
    assert commits() == 1  # only the note, not a second transaction to recheck the previous page
    with store._index() as db:
        projected = {row[0] for row in db.execute("SELECT id FROM page_view LEFT JOIN records USING(sequence)")}
        assert projected == ({page} if index_state == "fresh" else {first, page})
    assert store.get(page)["covers"]["rows"] == ["ref-page"]


def test_native_page_does_not_retire_a_partial_legacy_backfill(tmp_path, monkeypatch):
    import sqlite3

    from ouroboros import chronicle_records

    store = ChronicleStore(tmp_path)
    anchor = _note(store, "seed")
    with monkeypatch.context() as old:
        old.setattr(chronicle_store, "store_page_view", lambda *_a: None)
        old.setattr(chronicle_store, "backfill_page_views", lambda *_a: None)
        first = _page(store, "legacy-first", at=0)
        second = _page(store, "legacy-second", at=1)

    monkeypatch.setattr(chronicle_records, "_FILL_BATCH", 1)
    native = _page(store, "native", at=2)
    with contextlib.closing(sqlite3.connect(store.index_path)) as db:
        projected = "SELECT id FROM records JOIN page_view USING(sequence)"
        assert {row[0] for row in db.execute(projected)} == {first, native}
        cursor = db.execute("SELECT value FROM state WHERE key='page_view_backfill'").fetchone()
        assert cursor == (str(anchor["sequence"] + 1),)
        _note(store, "advance the legacy fill")
        assert {row[0] for row in db.execute(projected)} == {first, second, native}


def test_older_writer_and_reset_cannot_reuse_a_page_projection(tmp_path, monkeypatch):
    import sqlite3

    from ouroboros.chronicle_heads import HEADS_SCHEMA
    from ouroboros.chronicle_records import PAGE_VIEW_SCHEMA, store_page_view

    store, view = ChronicleStore(tmp_path), ChronicleViewReader(tmp_path)
    first = _page(store, "ref-first", at=0)
    with monkeypatch.context() as old:
        # Keep the installed projection and heads in the DB, but let the writer from before either write, replay
        # and reset with its own statements: its schema carried neither suffix, and its reset cleared the tail
        # rows without managing heads or the projection.
        older_schema = chronicle_store._SCHEMA.removesuffix(PAGE_VIEW_SCHEMA + HEADS_SCHEMA)
        older_reset = ("DELETE FROM records; DELETE FROM state; DELETE FROM active_marks; DELETE FROM page_rows; DELETE FROM folded; "
                       "DELETE FROM tail_rows; DELETE FROM told; DELETE FROM held_by; DELETE FROM sqlite_sequence WHERE name='records'; "
                       "PRAGMA user_version=5;")
        assert older_schema != chronicle_store._SCHEMA  # the probe simulates the older writer, not the current one
        assert "page_view" not in older_schema and "tail_heads" not in older_schema + older_reset
        old.setattr(chronicle_store, "_SCHEMA", older_schema)
        old.setattr(chronicle_store, "_RESET", older_reset)
        old.setattr(chronicle_store, "PAGE_VIEW_RESET", "")
        old.setattr(chronicle_store, "store_page_view", lambda *_a: None)
        old.setattr(chronicle_store, "backfill_page_views", lambda *_a: None)
        second = _page(store, "ref-second", at=1, author=LIGHT)
        second_exact = store.get(second)
        with contextlib.closing(sqlite3.connect(store.index_path)) as db:
            # The preexisting projection and heads outlive the older writer, which adds no projection of its own.
            assert db.execute("SELECT count(*) FROM page_view").fetchone()[0] == 1
            assert db.execute("SELECT count(*) FROM sqlite_master WHERE name='tail_heads'").fetchone()[0] == 1
        with capture(tmp_path, tail="none", compact_pages=True):
            assert "rows" not in view.get(first)["covers"] and view.get(second) == second_exact
            assert store.get(first)["covers"]["rows"] == ["ref-first"]
        with contextlib.closing(sqlite3.connect(store.index_path)) as db:
            db.execute("PRAGMA user_version=4")  # exercise the older reset statement on the same physical index
        assert store.get(second) == second_exact  # replays the unchanged journal
        with store._index() as db:
            assert db.execute("SELECT count(*) FROM page_view").fetchone()[0] == 0

    # Current writer recovers its projection; a legacy UPDATE must then use its new body and header, never the cache.
    assert store.extend_tail(None, [], {"source": SOURCE, "upper": 0}, replace=True)
    with capture(tmp_path, tail="none", compact_pages=True):
        assert "rows" not in view.get(second)["covers"]
    date = "2026-09-15T12:00:00+00:00"
    old_sequence, new_sequence = second_exact["sequence"], second_exact["sequence"] + 100
    with contextlib.closing(sqlite3.connect(store.index_path)) as db:
        db.execute("INSERT INTO page_view SELECT ?,view_body,acting_header FROM page_view WHERE sequence=?",
                   (new_sequence, old_sequence))  # orphaned projection for the new key
        original = db.execute("SELECT body FROM records WHERE id=?", (second,)).fetchone()[0]
        updated = {**json.loads(original), "ts": date}
        db.execute("UPDATE records SET body=?,sequence=? WHERE id=?", (json.dumps(updated), new_sequence, second))
        db.commit()
        assert not db.execute("SELECT sequence FROM page_view WHERE sequence IN (?,?)", (old_sequence, new_sequence)).fetchall()
    expected = {**second_exact, "ts": date, "sequence": new_sequence}
    with capture(tmp_path, tail="none", read_only=True, compact_pages=True):
        assert view.get(second) == store.get(second) == expected
        assert next(page for page in store.acting_pages() if page["id"] == second)["ts"] == date
    with contextlib.closing(sqlite3.connect(store.index_path)) as db:
        db.execute("INSERT INTO page_view VALUES (?,?,?)", (new_sequence, "{}", "[]"))
        store_page_view(db, new_sequence)
        db.commit()
    with capture(tmp_path, tail="none", read_only=True, compact_pages=True):
        rebuilt = view.get(second)
        assert rebuilt["ts"] == date and rebuilt["covers"]["count"] == 1 and "rows" not in rebuilt["covers"]
        assert store.get(second) == expected


@pytest.mark.parametrize("locks", ["kernel", "name"])
def test_a_writer_between_two_record_pages_waits_for_the_read(tmp_path, monkeypatch, locks):
    """The record pages share the capture's one read transaction with its tables and tail pages: a zero-wait writer
    between two of them is told busy, so all of them are one state of the index. Once the capture closed it stores."""
    store = _tail_store(tmp_path)
    notes = [_note(store, f"note {n}")["id"] for n in range(5)]
    whole, state = _one_shot(store), store.tail_state()
    extra, later = [[10, 110, "e" * 64, None, {"chat_id": 1}, None]], {**state, "upper": 111, "anchor": [110, "e" * 64]}
    if locks == "name":
        monkeypatch.setattr(chronicle_store, "kernel_file_locks_enforced", lambda *_a, **_k: False)
    monkeypatch.setattr(chronicle_store, "_RECORD_PAGE", 2)
    tried = []
    answers = _pages(monkeypatch, lambda: tried.append(ChronicleStore(tmp_path).extend_tail(state, extra, later)),
                     statement=chronicle_store._RECORD_PAGE_SQL, count_rows=_record_page_count)
    with chronicle_store.capture(tmp_path):
        assert [record["id"] for record in store.room_records("r")] == notes and _pinned_facts(store) == whole
    assert len(answers) > 2 and tried == [False] * (len(answers) - 1)  # refused before each page after the first
    assert ChronicleStore(tmp_path).extend_tail(state, extra, later)
    with chronicle_store.capture(tmp_path):
        assert _pinned_facts(store) == whole + extra


# ---- one capture parses each record once; every reader takes its top level by copy, and nothing inside changes -------


MAIN = {"id": "turn0001", "chat_id": 1}


@pytest.fixture
def root(tmp_path):
    """The shared small world: rooms with open rows and two published pages."""
    rooms = shared.world(tmp_path)
    addresses = {pos: address for address, _row, pos in chat_chain.iter_rows(tmp_path)}
    store = ChronicleStore(tmp_path)
    for room, first, last in ((str(rooms["alpha"]), 13, 13), ("1", 10, 11)):
        covers = page_covers(tmp_path, room, from_addr=addresses[first], to_addr=addresses[last])["covers"]
        assert store.publish_page(room_id=room, text=f"Page {room} {first}-{last}.", covers=covers, author=shared.MIND).ok
    return tmp_path


def _ids(store):
    return [record["id"] for record in store.records(kinds=("page",))]


def test_a_capture_parses_each_record_once(root):
    """Inside one capture, however many readers ask, each stored text is parsed once; the counter says so."""
    store = ChronicleStore(root)
    with measured_sections(), capture(root):
        ids = _ids(store)
        for ident in ids * 3:
            store.get(ident)
        store.records(kinds=("page",))
        store.interpreted(kinds=("page",))
        work = section_spans()["work"]
    assert work["records_parsed"] and not work.get("records_parsed_again")


def test_a_record_is_parsed_when_a_reader_first_asks_and_takes_the_place_of_its_stored_text(root):
    """A capture parses no record before a reader asks for it and holds one form of each: the parsed record takes
    the place of its stored text in the row, and the next reader parses nothing again."""
    store = ChronicleStore(root)
    with measured_sections(), capture(root):
        rows = store._pinned().records
        assert len(rows) > 1 and all(isinstance(row[5], str) for row in rows)
        first, second = store.get(rows[-1][1]), store.get(rows[-1][1])
        assert first == second == {**rows[-1][5], "sequence": rows[-1][0]} and first is not second
        assert all(isinstance(row[5], str) for row in rows[:-1])  # the others wait for their readers
        work = section_spans()["work"]
    assert work["records_parsed"] == 1 and not work.get("records_parsed_again")


def test_legacy_frontier_reuses_only_its_own_capture(tmp_path, monkeypatch):
    store, other = ChronicleStore(tmp_path / "first"), ChronicleStore(tmp_path / "other")
    initial = {"pos": 5, "last_covered": {"ref": ["old", 4]}, "chat_log_signature": {"generation": "old"}}
    later = {**initial, "pos": 7}
    assert store.publish([], scan_state={"legacy_frontier": initial, "unrelated_scan": ["keep"]}).ok
    assert other.publish([], scan_state={"legacy_frontier": {"pos": 12}}).ok
    reads, read_scan = [], ChronicleStore.scan_state

    def observed(reader):
        reads.append(reader.data_root)
        return read_scan(reader)

    monkeypatch.setattr(ChronicleStore, "scan_state", observed)
    with capture(store.data_root, tail="none"):
        first = legacy_frontier(store)
        assert first == initial
        first["last_covered"]["ref"].append("changed by this reader")
        first["chat_log_signature"]["generation"] = "changed"
        assert store.publish([], scan_state={"legacy_frontier": later}).ok
        assert legacy_frontier(other) == {"pos": 12}
        with capture(store.data_root, tail="none"):
            assert legacy_frontier(ChronicleStore(store.data_root)) == initial
        assert reads == [store.data_root, other.data_root]

    assert legacy_frontier(store) == later
    with capture(store.data_root, tail="none"):
        assert legacy_frontier(store) == later
    assert reads == [store.data_root, other.data_root, store.data_root, store.data_root]


def test_legacy_frontier_reparses_pinned_scan_when_copy_recurses(tmp_path, monkeypatch):
    store = ChronicleStore(tmp_path)
    initial = {"pos": 5, "chat_log_signature": {"nested": ["original"]}}
    later = {**initial, "pos": 7}
    assert store.publish([], scan_state={"legacy_frontier": initial}).ok

    def copy_recursion(_frontier):
        raise RecursionError("frontier copy exceeded the recursion limit")

    # Inject the new copy failure without relying on the interpreter's stack depth.
    monkeypatch.setattr(chronicle_import, "deepcopy", copy_recursion, raising=False)
    with capture(tmp_path, tail="none"):
        first = legacy_frontier(store)
        assert first == initial
        first["chat_log_signature"]["nested"].append("changed by this reader")
        assert store.publish([], scan_state={"legacy_frontier": later}).ok
        assert legacy_frontier(store) == initial

    assert legacy_frontier(store) == later


def test_legacy_frontier_does_not_hide_malformed_scan(tmp_path, monkeypatch):
    store = ChronicleStore(tmp_path)
    assert store.publish([], scan_state={"legacy_frontier": {"pos": 5}}).ok
    with capture(tmp_path, tail="none"):
        monkeypatch.setitem(store._pinned().values, "scan", "{")
        for _ in range(2):
            with pytest.raises(json.JSONDecodeError):
                legacy_frontier(store)


def test_a_folded_part_is_parsed_once_in_a_real_capture(root, monkeypatch):
    """Reading what a part folds goes through the same memo: a real capture's json parser sees the part's text once."""
    store = ChronicleStore(root)
    page = store.records(kinds=("page",))[0]
    part = store.publish_part(room_id=page["room_id"], text="One folded page.", member_ids=[page["id"]],
                              author=shared.MIND, expected_sequence=store.room_head(page["room_id"]))
    assert part.ok
    mv._STORIES.clear()
    parsed, loads = [], json.loads

    def observed(text, *args, **kwargs):
        value = loads(text, *args, **kwargs)
        if isinstance(value, dict) and value.get("id") == part.record["id"] and value.get("kind") == "part":
            parsed.append(value["id"])
        return value

    monkeypatch.setattr(json, "loads", observed)
    task = {"id": "turn0001", "chat_id": 1}
    assert mv.capture_memory_view(root, task, mv.view_spec_for_task(task, root)).active
    assert parsed == [part.record["id"]]


def test_without_a_capture_each_read_parses_again(root):
    """Outside a capture the index parses per read, as before: the memo belongs to one state of the chronicle."""
    store = ChronicleStore(root)
    ident = _ids(store)[0]
    first, second = store.get(ident), store.get(ident)
    assert first == second and first is not second


def test_a_reader_takes_a_copy_of_the_top_level(root):
    """A reader that changes the top level of what it read does not change the record of the next reader."""
    store = ChronicleStore(root)
    with capture(root):
        ident = _ids(store)[0]
        got = store.get(ident)
        got["text"] = "changed by a reader"
        assert store.get(ident)["text"] != "changed by a reader"
        for record in store.records(kinds=("page",)):
            record["text"] = "changed by a reader"
        assert all(record["text"] != "changed by a reader" for record in store.records(kinds=("page",)))


class _Frozen(dict):
    def _refuse(self, *_a, **_k):
        raise AssertionError("a reader changed what a parsed record holds inside")

    __setitem__ = __delitem__ = pop = popitem = clear = update = setdefault = _refuse


def _freeze(value):
    if isinstance(value, dict):
        return _Frozen({key: _freeze(item) for key, item in value.items()})
    return value


def test_a_capture_s_readers_never_change_what_a_record_holds_inside(root, monkeypatch):
    """The readers of one capture see a record whose nested parts refuse any change: the whole view of a real capture
    is drawn and nothing raises. Parsed records may be shared because nothing writes into them."""
    plain = chronicle_store._Snapshot.body

    def frozen(self, row):
        known = not isinstance(row[5], str)  # a parsed record has taken the place of the row's stored text
        parsed = plain(self, row)
        if not known:
            parsed = row[5] = _freeze(parsed)
        return parsed

    monkeypatch.setattr(chronicle_store._Snapshot, "body", frozen)
    snapshot = mv.capture_memory_view(root, MAIN, mv.view_spec_for_task(MAIN, root))
    assert mv.render_story(snapshot) and mv.render_room(snapshot)


class _FrozenList(list):
    __setitem__ = __delitem__ = __iadd__ = __imul__ = append = extend = insert = pop = remove = clear = sort = \
        reverse = _Frozen._refuse


def _frozen_facts(value):
    """Stored tail facts whose every list and dict refuses change: the rows and all their metas hold."""
    if isinstance(value, list):
        return _FrozenList(_frozen_facts(item) for item in value)
    return _Frozen({key: _frozen_facts(item) for key, item in value.items()}) if isinstance(value, dict) else value


@pytest.mark.parametrize("heads", [False, True], ids=["full", "heads"])
def test_a_capture_s_tail_facts_are_its_readers_own_and_no_reader_changes_them(root, monkeypatch, heads):
    """A capture holds the stored tail facts once; a read copies each row (``tail_facts`` hands it out) and shares
    what it holds: with every list and dict in them refusing change, a real view is drawn as the plain facts draw it,
    and a stored ``source_keys`` becomes tuples on a copy."""
    from ouroboros import memory_sealing
    from ouroboros.chronicle_heads import HeadPage
    from ouroboros.chronicle_pages import FactPage
    from ouroboros.platform_layer import kernel_file_locks_enforced

    assert memory_inventory.fill_tail(root, lambda: False)["state"] == "done"
    store = ChronicleStore(root)
    if heads and not kernel_file_locks_enforced(store.lock_path):
        pytest.skip("two-pass capture requires enforced kernel locks")
    assert any("source_keys" in fact[4] for fact in store.tail_facts(store.tail_state()["source"])[1])

    spec = mv.view_spec_for_task(MAIN, root)
    mv._STORIES.clear()
    plain = mv.snapshot_json(mv.capture_memory_view(root, MAIN, spec, heads=False))
    scanned, hydrated, snapshots = [], [], []
    rows, facts, terminals = FactPage.rows, HeadPage.facts, FactPage.terminals
    read_whole, read_snapshot = memory_sealing.read_whole, chronicle_store._read_snapshot

    def freeze_rows(reader):
        def observe(page):
            for row in reader(page):
                scanned.append(len(row))
                yield _frozen_facts(row)
        return observe

    def freeze_whole(*args):
        found = read_whole(*args)
        hydrated.extend(found.values())
        return _frozen_facts(found)

    def observe_capture(*args, **kwargs):
        snapshots.append(1)
        return read_snapshot(*args, **kwargs)

    monkeypatch.setattr(chronicle_store, "_read_snapshot", observe_capture)
    monkeypatch.setattr(FactPage, "rows", freeze_rows(rows))
    monkeypatch.setattr(FactPage, "terminals", lambda page: _frozen_facts(terminals(page)))
    monkeypatch.setattr(HeadPage, "facts", freeze_rows(facts))
    monkeypatch.setattr(memory_sealing, "read_whole", freeze_whole)
    mv._STORIES.clear()
    snapshot = mv.capture_memory_view(root, MAIN, spec, heads=heads)
    assert snapshots == [1] and scanned and (5 in scanned) == heads
    assert any("source_keys" in row[4] for row in hydrated) == heads
    assert mv.render_story(snapshot) and mv.render_room(snapshot) and mv.snapshot_json(snapshot) == plain


@contextlib.contextmanager
def _publisher(store):
    """Another live publisher, at work under the lock file."""
    fd = acquire_exclusive_file_lock(store.lock_path, timeout_sec=0, stale_sec=90, owner_aware_stale=True)
    assert fd is not None
    try:
        yield
    finally:
        release_exclusive_file_lock(store.lock_path, fd)


def test_a_reader_begins_between_two_tries_without_the_lock_and_the_mark_is_saved_once(tmp_path, monkeypatch):
    """The real waits. While a try waits for a reader no other can begin (SQLite's PENDING), so a try is shorter than a
    lock-free read waits: the read asked for here during one is answered after it, never through the publication lock."""
    ctx, store, ids = _work(tmp_path)
    ready = threading.Barrier(2, timeout=10)
    execute, waits = sqlite._StoreConnection.execute, []

    def together(db, sql, *args):
        if sql == "BEGIN EXCLUSIVE":
            waits.append(execute(db, "PRAGMA busy_timeout").fetchone()[0])
            if len(waits) == 1:
                ready.wait()  # the observer is already waiting before SQLite enters PENDING
        return execute(db, sql, *args)

    monkeypatch.setattr(sqlite._StoreConnection, "execute", together)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with store._index():
            writer = pool.submit(_memory_mark, ctx, task_id="task0001", text="kept")
            ready.wait()
            limit = time.monotonic() + 10
            while _can_begin(store):  # a later attempt also enters PENDING if we missed the first one
                assert time.monotonic() < limit and not writer.done(), "the writer never waited on SQLite"
                time.sleep(0.001)
            with store_timing.metered() as opened:
                assert store.get(ids[0])["text"] == "mark 0"
            assert not writer.done() and opened["chronicle.read"] == 1 and "chronicle.locked" not in opened, opened
        assert json.loads(writer.result(timeout=15))["ok"]
    assert len(waits) >= 2 and 0 < max(waits[:3]) <= 250 and max(waits) <= 10000
    assert [record.get("text") for record in store.records()].count("kept") == 1


def test_a_pending_write_keeps_current_reads_off_the_publication_lock(tmp_path, monkeypatch):
    ctx, store, ids = _work(tmp_path)
    mine = coverage._writing_store(ctx, tmp_path)
    with store._index() as db:
        assert 10000 < db.execute("PRAGMA busy_timeout").fetchone()[0] <= 11000
    with sqlite.acquisition_budget(0), store._index() as db:
        assert db.execute("PRAGMA busy_timeout").fetchone()[0] == 0
    with store._index(read_only=True) as db:
        assert db.execute("PRAGMA busy_timeout").fetchone()[0] <= 5000

    with contextlib.ExitStack() as other:
        other.enter_context(store._publishing()).execute("BEGIN EXCLUSIVE")
        taken = _counted_locks(monkeypatch)
        pauses = _Pauses(monkeypatch, lambda n: other.close())
        assert mine.get(ids[0])["text"] == "mark 0"
    assert pauses.slept == [0.5] and not taken
    _leave_index_behind(store)
    assert mine.get("left-behind")["text"] == "left behind" and taken == [1]


@pytest.mark.parametrize("held_by", ["a reader", "a reader of an index left behind", "another publisher"])
def test_each_pause_frees_both_locks_and_the_write_is_saved_once(tmp_path, monkeypatch, held_by):
    ctx, store, _ids = _work(tmp_path)
    mine, publisher = coverage._writing_store(ctx, tmp_path), held_by == "another publisher"
    with contextlib.ExitStack() as holder:
        holder.enter_context(_publisher(store) if publisher else store._index())
        if held_by == "a reader of an index left behind":
            _leave_index_behind(store)

        def meanwhile(n):
            assert _can_begin(store) and store.lock_path.exists() == publisher
            if n == 3:
                holder.close()

        pauses = _Pauses(monkeypatch, meanwhile)
        assert mine.write_note(room_id="1", task_id="t1", text="kept", author=MIND).ok
    behind = ["left behind"] if held_by == "a reader of an index left behind" else []
    assert len(pauses.slept) == 3 and [record.get("text") for record in store.records()][-1 - len(behind):] == [*behind, "kept"]


def test_after_a_file_lock_miss_the_writer_still_gives_overlapping_readers_time_to_drain(tmp_path, monkeypatch):
    """Another publisher wins first and just as each longer SQLite wait falls due. Keep the earned wait."""
    ctx, store, _ids = _work(tmp_path)
    mine = coverage._writing_store(ctx, tmp_path)
    tries, waits, competing = [], [], {0, 3, 7}
    open_projection, execute = ChronicleStore._open_projection, sqlite._StoreConnection.execute

    def observe(self, seconds):
        waits.append(seconds)  # the allowance before connection setup can consume it
        db = open_projection(self, seconds)
        pauses.now += 0.125
        return db

    def begin(db, sql, *args):
        if sql == "BEGIN EXCLUSIVE":
            granted = execute(db, "PRAGMA busy_timeout").fetchone()[0] / 1000
            assert 0 < granted <= waits[-1] - 0.125  # setup consumed part of this attempt
            pauses.now += granted
            execute(db, "PRAGMA busy_timeout = 0")
        return execute(db, sql, *args)

    with contextlib.ExitStack() as reader:
        reader.enter_context(store._index())

        def queue(*args, **options):
            tries.append(options["timeout_sec"])
            if len(waits) in competing:
                competing.remove(len(waits))
                with _publisher(store):
                    return acquire_exclusive_file_lock(*args, **options)
            return acquire_exclusive_file_lock(*args, **options)

        def meanwhile(n):
            assert _can_begin(store) and not store.lock_path.exists()
            if len(waits) == 8:
                reader.close()

        monkeypatch.setattr(chronicle_store, "acquire_exclusive_file_lock", queue)
        monkeypatch.setattr(ChronicleStore, "_open_projection", observe)
        monkeypatch.setattr(sqlite._StoreConnection, "execute", begin)
        pauses = _Pauses(monkeypatch, meanwhile, TRY_SEC=coverage.TRY_SEC)
        assert mine.write_note(room_id="1", task_id="t1", text="kept", author=MIND).ok
    assert waits == [0.25] * 3 + [3.25] + [0.25] * 3 + [10, 0.25]
    assert tries == [0] * 12 and pauses.slept == [0.5] * 11


@pytest.mark.parametrize("hold, deadline", [(3, False), (3, True), (6, False), (9.9, False), (9.9, True)])
def test_snapshots_every_two_seconds_drain_within_the_task_window(tmp_path, monkeypatch, hold, deadline):
    """Real read locks, virtual elapsed time. PENDING holds off the *next* reader while earlier snapshots drain."""
    from ouroboros import deadline_utils

    ctx, store, _ = _work(tmp_path)
    writer = coverage._writing_store(ctx, tmp_path)
    before, start = store.log_path.read_bytes(), deadline_utils.utc_now()
    execute, windows, arrivals = sqlite._StoreConnection.execute, [], []
    attempts = 4 if hold == 3 else 8

    with contextlib.ExitStack() as readers:
        def arrive(_n):
            assert not store.lock_path.exists() and _can_begin(store)
            while clock.now >= 2 * len(arrivals):
                readers.enter_context(store._index())
                arrivals.append(clock.now)  # readers queued behind PENDING start their full read here
            if deadline and len(windows) == attempts - 1:
                ctx.task_metadata["deadline_at"] = (start + timedelta(seconds=clock.now + 0.125)).isoformat()

        def advance(db, sql, *args):
            if sql == "BEGIN EXCLUSIVE":
                seconds = execute(db, "PRAGMA busy_timeout").fetchone()[0] / 1000
                windows.append(seconds)
                remaining = arrivals[-1] + hold - clock.now
                clock.now += min(remaining, seconds)
                if seconds >= remaining:
                    readers.close()
                else:
                    execute(db, "PRAGMA busy_timeout = 0")  # the virtual wait elapsed, take the real refusal
            return execute(db, sql, *args)

        clock = _Pauses(monkeypatch, arrive, TRY_SEC=coverage.TRY_SEC)
        monkeypatch.setattr(deadline_utils, "utc_now", lambda: start + timedelta(seconds=clock.now))
        monkeypatch.setattr(sqlite._StoreConnection, "execute", advance)
        arrive(0)
        if deadline:
            with pytest.raises(TimeoutError, match="deadline"):
                _note(writer, "late")
            assert 0 < windows[-1] <= 0.125
            assert deadline_utils.utc_now().isoformat() == ctx.task_metadata["deadline_at"]
            assert store.log_path.read_bytes() == before
        elif hold == 6:
            assert json.loads(_memory_mark(ctx, task_id="task0001", text="kept"))["ok"]
            assert [mark["text"] for mark in store.active_marks()].count("kept") == 1
        else:
            saved = _note(writer, "kept")
            assert store.records(kinds=["note"]) == [saved]
            assert hold <= windows[-1] <= (3.25 if attempts == 4 else 10)
        assert len(windows) == attempts and len(arrivals) >= attempts // 2
        assert all(0 < sec <= coverage.TRY_SEC for n, sec in enumerate(windows, 1) if n % 4)
        if attempts == 8:
            assert 3 <= windows[3] <= 3.25


def test_several_writers_let_a_reader_through_while_the_old_reader_is_still_open(tmp_path, monkeypatch):
    ctx, store, ids = _work(tmp_path)
    writers = [coverage._writing_store(ctx, tmp_path) for _ in range(3)]
    ready, resume = threading.Barrier(len(writers) + 1, timeout=15), threading.Event()
    replies = []

    def pause(_seconds):
        if not resume.is_set():
            ready.wait()
            assert resume.wait(15)
        else:
            time.sleep(0.01)

    monkeypatch.setattr(coverage, "time", SimpleNamespace(monotonic=time.monotonic, sleep=pause))
    threads = [threading.Thread(target=lambda mine=mine, n=n: replies.append(
        mine.write_note(room_id="1", task_id="t1", text=f"writer {n}", author=MIND))) for n, mine in enumerate(writers)]
    try:
        with store._index():
            for writer in threads:
                writer.start()
            ready.wait()
            assert _can_begin(store) and not store.lock_path.exists()
            with store_timing.metered() as opened:
                assert store.get(ids[0])["text"] == "mark 0"
            assert opened["chronicle.read"] == 1 and "chronicle.locked" not in opened
    finally:
        resume.set()
        for writer in threads:
            if writer.ident is not None:
                writer.join(15)
                assert not writer.is_alive()
    assert len(replies) == 3 and all(result.ok for result in replies)
    assert sorted(record["text"] for record in store.records(kinds=["note"])) == ["writer 0", "writer 1", "writer 2"]
