"""The memory's reads over the shapes of the owner's install on 24.10 (tests/_memory_capture_shape.py).

Main's view held 241 live rooms and its readers looked rows, row positions, task lineages and
legacy authors up one at a time: 2,615 dialogue transactions for one view of 1,300 open rows, a
server core busy for the first quarter hour after an update. Each reader now reads a page of rows
together; each test holds both the answer (the one-at-a-time reader's) and the number of reads.
A helper whose view draws nothing of its room reads none of it: its answer is the whole read's.
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import itertools
import json
import re
import sys
import threading
import types

import pytest

from ouroboros import (chat_chain as cc, chronicle_store as cs, dialogue_store as ds, memory_inventory, memory_sealing,
                       memory_view as mv)
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.context_view_facts import memory_facts
from tests import _memory_capture_shape as shape, _memory_inventory_shared as shared, test_memory_view_read_portions as portions
from tests._dialogue import healthy_main_fixture  # noqa: F401 -- the "healthy_main" fixture
from tests._store_journal_shared import use_journal


def _counted(monkeypatch, module, name):
    """Each call of ``module.name`` from now on, by its caller's name."""
    calls, real = [], getattr(module, name)

    def counted(*args, **kwargs):
        calls.append(sys._getframe(1).f_code.co_name)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    return calls


def _one_at_a_time(root, addresses, **_kwargs):
    """The row reader before 24.10: ``resolve_row`` for each address."""
    found = {}
    for address in addresses:
        row, _status = cc.resolve_row(root, address)
        if row is not None:
            found.setdefault(address["row_sha256"], row)
    return found


def test_main_view_reads_its_open_rows_a_page_at_a_time_and_reads_as_before(tmp_path, monkeypatch, healthy_main):
    made = shape.open_rows(tmp_path, 1_300)
    opened = _counted(monkeypatch, ds, "transaction")
    batched = mv.capture_memory_view(tmp_path, made["task"], made["spec"])
    assert batched.active and sum(len(group["rooms"]) for group in batched.conversations) == shape.ROOMS - 1
    pages = -(-1_300 // cc._ADDRESS_PAGE)
    # The stream's pages, two lookups a page, the selected rows' one read, and the readers' bounds.
    assert len(opened) <= 3 * pages + 8, collections.Counter(opened)
    alone = []
    monkeypatch.setattr(cc, "read_by_address", lambda root, addresses, **_kwargs: alone.append(len(addresses)) or
                        _one_at_a_time(root, addresses).items())
    assert mv.capture_memory_view(tmp_path, made["task"], made["spec"]) == batched and alone


def test_a_view_enters_the_chronicle_index_for_its_activation_and_its_one_capture_only(tmp_path, monkeypatch):
    from ouroboros.chronicle_store import ChronicleStore

    made = shape.open_rows(tmp_path, 240, rooms=24)
    store, mind = ChronicleStore(tmp_path), {"kind": "mind", "task_id": "t1", "focus": {"role": "root", "task_id": "t1"}}
    for chat in (shape.MAIN, *range(1000, 1011)):  # a page and a note in twelve rooms: every reader has rooms to visit
        assert store.write_note(room_id=str(chat), task_id="t1", text=f"note {chat}", author=mind).ok
        assert store.publish_page(room_id=str(chat), text=f"page {chat}", author=mind,
                                  covers={"rows": [f"sealed-{chat}"], "stream_span": [chat, chat]}).ok
    entered = _counted(monkeypatch, ChronicleStore, "_index")
    view = mv.capture_memory_view(tmp_path, made["task"], made["spec"])
    assert view.active and sum(len(group["rooms"]) for group in view.conversations) == 23 and view.room["facts"]["pages"] == 1
    assert entered == ["_reading", "_read_snapshot"]  # the activation receipt, then one read for every reader of the view


def test_rows_by_address_answers_as_resolve_row_and_a_wrong_hint_still_finds_its_row(tmp_path):
    shape.open_rows(tmp_path, 60, rooms=3)
    addresses = [address for address, _row, _pos in cc.iter_rows(tmp_path)]
    assert cc.rows_by_address(tmp_path, addresses) == _one_at_a_time(tmp_path, addresses)
    moved = {**addresses[5], "hint": {"seq": addresses[9]["hint"]["seq"]}}  # a hint naming another row
    absent = cc.row_address({"chat_id": 1, "ts": "2026-01-01T00:00:00+00:00", "text": "never written"})
    for odd in (moved, absent):  # alone: an address keyed like another one would join it
        assert cc.rows_by_address(tmp_path, [odd]) == _one_at_a_time(tmp_path, [odd])
    assert moved["row_sha256"] in cc.rows_by_address(tmp_path, [moved])
    assert cc.rows_by_address(tmp_path, [absent]) == {}


def test_a_filtered_room_reader_that_stops_early_reads_at_most_a_page_beyond_what_it_used(tmp_path, monkeypatch):
    from tests._dialogue import import_all, seed

    seed(tmp_path, live={"chat": [{"chat_id": 1, "direction": "out", "ts": f"2026-09-01T{i // 3600:02d}:{i // 60 % 60:02d}:{i % 60:02d}+00:00",
                                   **({"task_id": "wanted", "text": f"wanted {i}"} if i < 2 else
                                      {"task_id": f"other{i % 50}", "text": f"other {i}"})} for i in range(5_002)]})
    import_all(tmp_path)  # one import, not 5,002 write transactions
    probes = _counted(monkeypatch, ds, "probe_rows")
    first = list(itertools.islice(cc.iter_room_rows(tmp_path, "1", task_ids=["wanted"]), 2))
    assert [row["text"] for _address, row, _pos in first] == ["wanted 0", "wanted 1"]
    assert len(probes) <= 3  # one page of examined rows, not pages of kept rows over the room's 5,000 others


def test_story_terminal_links_are_addressed_together(tmp_path, monkeypatch):
    store = shape.terminal_links(tmp_path, 40)
    reference = mv._story_pages(store, lambda room, *_args: str(room), {})
    opened = _counted(monkeypatch, ds, "transaction")
    story = mv._story_pages(store, lambda room, *_args: str(room), {})
    assert story == reference and sum(len(page["terminal_links"]) for page in story) == 40  # one line per page
    assert len(opened) <= 10, collections.Counter(opened)  # 160 when each terminal row was addressed alone


def test_room_membership_reads_the_rows_task_lineages_together(tmp_path, monkeypatch):
    from ouroboros import memory_inventory, projects_registry

    shape.open_rows(tmp_path, 1_300)
    reads = _counted(monkeypatch, projects_registry, "_read_lineage")
    assert len(memory_inventory.open_rows_by_room(tmp_path)) == shape.ROOMS
    assert len(reads) <= 2, reads  # one read a generation of lineage; 300 tasks read one by one before


def test_legacy_authors_are_read_together_and_answer_as_one_lookup_a_task(tmp_path, monkeypatch):
    from ouroboros import task_results, task_store

    made = shape.legacy_authorship(tmp_path, 240)
    alone = _counted(monkeypatch, task_results, "load_task_result")
    together = _counted(monkeypatch, task_store, "documents_by_ids")
    warmed = mv.capture_memory_view(tmp_path, made["task"], made["spec"])
    assert alone == [] and together == ["admitted_results"]
    monkeypatch.setattr(mv, "warm_lineage", lambda *_args: None)
    assert mv.capture_memory_view(tmp_path, made["task"], made["spec"]) == warmed
    assert len(alone) == 240  # the same authors, one task result at a time


def test_earlier_roots_working_notes_add_one_batch_read_and_no_source_reads(tmp_path, monkeypatch):
    import json
    from ouroboros import artifacts, task_results, task_store
    from ouroboros.context_timing import measured_sections, section_spans
    from ouroboros.main_context_authority import WORKING_NOTES_FIELD
    from tests._store_shared import seed_result

    made = shape.open_rows(tmp_path, 0, rooms=1)
    result_bytes, source_bytes = 0, 0
    result = ("Completed the implementation; evidence and decisions follow.\n" * 5000)[:256 * 1024]
    note = ("SOURCE NOTE BODY: the decision and its retained evidence.\n" * 160)[:8 * 1024]
    for index in range(40):
        task = f"earlier{index:02d}"
        raw = json.dumps({"task_id": task, "notes": [note] * 6}).encode("utf-8")
        ref = artifacts.store_actor_source_bytes(tmp_path, task, category="context_checkpoints",
                                                 source_id="working-notes", data=raw, extension="json")
        saved = seed_result(tmp_path, task, {"status": "completed", "chat_id": shape.MAIN,
                                           "root_task_id": task, "is_root_task": True, "result": result,
                                           WORKING_NOTES_FIELD: ref})
        result_bytes += len(json.dumps(saved).encode("utf-8"))
        source_bytes += len(raw)
        ds.append(tmp_path, "chat", {"chat_id": shape.MAIN, "direction": "system", "task_id": task,
                                     "root_task_id": task, "type": "task_summary", "status": "completed",
                                     "summary_kind": "terminal_result_projection", "text": "Completed prior work."})
    batched = _counted(monkeypatch, task_results, "load_working_note_results")
    opened = _counted(monkeypatch, task_store, "open_store")
    sources = _counted(monkeypatch, artifacts, "read_actor_source_bytes")
    samples = []
    for _ in range(3):
        with measured_sections():
            view = mv.capture_memory_view(tmp_path, made["task"], made["spec"])
            samples.append(section_spans())
    section = "memory_view.working_notes"
    print(json.dumps({"section": section, "roots": 40, "result_bytes": result_bytes,
                      "source_bytes": source_bytes, "wall_ms": [s["sections_ms"][section] for s in samples],
                      "cpu_ms": [s["sections_cpu_ms"][section] for s in samples],
                      "batch_transactions": opened.count("working_note_documents"), "source_reads": len(sources)}))
    assert batched == ["_working_notes"] * 3 and opened.count("working_note_documents") == 3
    assert sources == []  # the fact and exact reader come from the field; capture never opens the notes
    assert len(view.room["lane2"]) == 40
    assert all("working notes" in row["line"] and "read_file(" in row["line"] for row in view.room["lane2"])
    assert "SOURCE NOTE BODY" not in json.dumps(view.room) and result not in json.dumps(view.room)
    transactions = len(opened)
    assert mv._working_notes(tmp_path, []) == {} and len(opened) == transactions  # no roots, no added read
    # The former full-result consumer is an equal-input oracle, not a substitute renderer.
    with monkeypatch.context() as old:
        old.setattr(task_results, "load_working_note_results", task_results.load_task_results)
        with measured_sections():
            reference = mv.capture_memory_view(tmp_path, made["task"], made["spec"])
            print(json.dumps({"full_result_oracle": section_spans()}))
    assert mv.snapshot_json(reference) == mv.snapshot_json(view)
    captured, original = [], task_store.capture
    def narrow(*args, **kwargs):
        answer = original(*args, **kwargs)
        captured.append(answer.text)
        return answer
    monkeypatch.setattr(task_store, "capture", narrow)
    for name in ("_fetch", "_handoff_capture", "_documents"):
        monkeypatch.setattr(task_store, name, lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("full body read")))
    pointers = task_results.load_working_note_results(tmp_path, [f"earlier{i:02d}" for i in range(40)])
    assert len(pointers) == 40 and len(captured) == 1
    wire_bytes = len(captured[0].encode())
    assert wire_bytes < 40 * 1024 and "Completed the implementation" not in captured[0]
    print(json.dumps({"working_note_capture_bytes": wire_bytes, "full_result_bytes": result_bytes}))


def test_working_notes_projection_follows_real_fold_publication_and_exact_reader(tmp_path):
    import json
    import hashlib
    from types import SimpleNamespace
    from ouroboros.main_context_authority import publish_working_notes, retained_reader
    from ouroboros.task_results import write_task_result, load_working_note_results
    from tests._noted_transcript_fixture import NOTE, _noted

    made = shape.open_rows(tmp_path, 0, rooms=1)
    task = "folded-root"
    write_task_result(tmp_path, task, "running", result="large result " * 20000)
    ds.append(tmp_path, "chat", {"chat_id": shape.MAIN, "direction": "system", "task_id": task,
              "root_task_id": task, "type": "task_summary", "status": "running",
              "summary_kind": "host_task_facts", "text": "Working."})
    env = SimpleNamespace(task_id=task, drive_root=tmp_path)
    folded = _noted(tmp_path)
    ref = publish_working_notes(env, folded)
    view = mv.capture_memory_view(tmp_path, made["task"], made["spec"])
    assert ref["sha256"] in view.room["lane2"][0]["line"] and NOTE not in json.dumps(view.room)
    from tests._source_store_helpers import read_retained_source_bytes

    reader = retained_reader(tmp_path, task, ref)
    assert reader["arguments"]["path"]
    raw = read_retained_source_bytes(tmp_path, task, ref)
    assert hashlib.sha256(raw).hexdigest() == ref["sha256"]
    assert NOTE in json.loads(raw)["notes"][0]
    write_task_result(tmp_path, task, "completed", result="new terminal result")
    assert load_working_note_results(tmp_path, [task])[task]["status"] == "completed"
    assert publish_working_notes(env, []) is None
    assert mv._working_notes(tmp_path, [task]) == {}


def test_working_notes_projection_keeps_missing_refused_and_unavailable_distinct(tmp_path, monkeypatch):
    import json
    from ouroboros import task_store, task_results
    from tests._store_shared import seed_result, unavailable_store

    for task in ("wrong", "status", "broken", "array", "missingbody", "good"):
        seed_result(tmp_path, task, {"status": "running"})
    with task_store.open_store(tmp_path, write=True) as txn:
        for task, raw in (("wrong", json.dumps({"task_id": "other", "status": "running"})),
                          ("status", json.dumps({"task_id": "status", "status": 7})),
                          ("broken", "{"), ("array", "[]")):
            txn.conn.execute("UPDATE task_bodies SET body=? WHERE task_id=?", (raw, task))
        txn.conn.execute("DELETE FROM task_bodies WHERE task_id='missingbody'")
    result = task_results.load_working_note_results(tmp_path, ["wrong", "status", "broken", "array", "missingbody", "good", "absent", "../bad"])
    assert "absent" not in result and "../bad" not in result
    assert result["good"] == {"task_id": "good", "status": "running", "working_notes": None}
    assert all(isinstance(result[task]["_refused"], ValueError) for task in ("wrong", "status", "broken", "array", "missingbody"))
    seed_result(tmp_path, "nonfinite", {"status": "completed", "working_notes": {"path": "context/notes.json"}})
    with task_store.open_store(tmp_path, write=True) as txn:  # machine_json writes NaN/Infinity (allow_nan)
        txn.conn.execute("UPDATE task_bodies SET body=replace(body, '\"status\"', '\"cost\":NaN,\"rate\":-Infinity,"
                         "\"status\"') WHERE task_id='nonfinite'")
    full = task_results.load_task_results(tmp_path, ["nonfinite"])["nonfinite"]
    assert task_results.load_working_note_results(tmp_path, ["nonfinite"])["nonfinite"] == {
        key: full[key] for key in ("task_id", "status", "working_notes")} and full["rate"] == float("-inf")
    # The projection reads its keys from the raw body; the full reader lays the handoff rows and the card row over
    # it (task_store._documents). They agree only while no projected key is row- or card-backed.
    from ouroboros import store, store_task_cards
    backed = set(task_store._NOTE_KEYS) & {*store.ROW_BACKED_FIELDS, *store_task_cards.FIELDS}
    assert not backed, f"projected keys the full reader overlays: {sorted(backed)}"
    # An undecodable neighbour refuses only its own entry, where the full reader's whole batch is unavailable.
    assert set(task_results.load_task_results(tmp_path, ["nonfinite", "broken"])) == {"_unavailable"}
    assert set(mv._working_notes(tmp_path, ["nonfinite", "broken"])) == {"nonfinite"}
    unavailable_store(monkeypatch)
    assert set(task_results.load_working_note_results(tmp_path, ["good"])) == {"_unavailable"}


def _legacy_units_fresh(root):
    """``legacy_units`` computed from nothing this process remembers."""
    from ouroboros import memory_inventory as mi
    from ouroboros.chronicle_store import ChronicleStore

    for name in ("_UNITS", "_SPAN_ROWS", "_ROW_SETS", "_RETELLING_CHARS"):
        getattr(mi, name, {}).pop(str(root.resolve()), None)
    return mi.legacy_units(ChronicleStore(root), root)


def test_legacy_units_read_their_spans_once_and_count_rooms_with_current_lineage(tmp_path, monkeypatch):
    from ouroboros import memory_inventory as mi
    from ouroboros.chronicle_store import ChronicleStore
    from tests import _memory_inventory_shared as shared
    from tests._store_shared import seed_result

    shared.world(tmp_path)
    store = ChronicleStore(tmp_path)
    before = mi.legacy_units(store, tmp_path)
    assert any(unit.rows for unit in before)
    read = _counted(monkeypatch, cc, "iter_rows")
    read_rooms = _counted(monkeypatch, cc, "iter_room_rows")
    counted = _counted(monkeypatch, mi, "_legacy_row_sets")
    ds.append(tmp_path, "chat", {"chat_id": 1, "direction": "in", "text": "a row of this turn"})
    assert mi.legacy_units(store, tmp_path) == before and counted == []  # a new row changes no unit: the answer stands
    # A task the old memory saw without a result is admitted under the bound root, and no row is written: its
    # row leaves Main for Alpha.
    seed_result(tmp_path, "t1", {"status": "completed", "chat_id": 1, "root_task_id": "bound", "parent_task_id": "bound"})
    after = mi.legacy_units(store, tmp_path)
    assert read == [] and read_rooms == [] and len(counted) == 1  # the spans' rows are not read again, only recounted
    assert after == _legacy_units_fresh(tmp_path) and [unit.rows for unit in after] != [unit.rows for unit in before]


def test_legacy_units_counted_while_the_lineage_store_was_busy_are_recounted_once_it_answers(tmp_path, monkeypatch):
    from ouroboros import memory_inventory as mi, projects_registry as pr
    from ouroboros.chronicle_store import ChronicleStore
    from tests import _memory_inventory_shared as shared
    from tests._store_shared import seed_result

    shared.world(tmp_path)
    seed_result(tmp_path, "t1", {"status": "completed", "chat_id": 1, "root_task_id": "bound", "parent_task_id": "bound"})
    store, fresh = ChronicleStore(tmp_path), _legacy_units_fresh(tmp_path)
    for key in [key for key in pr._TASK_LINEAGE if key[0] == str(tmp_path)]:
        del pr._TASK_LINEAGE[key]  # t1's lineage is not remembered yet, so the busy store decides its room
    pr._ROOM_ANSWERS.pop(str(tmp_path), None)  # the room rule's remembered answers for this data root
    with monkeypatch.context() as busy:
        attempts = []
        busy.setattr(pr, "_read_lineage", lambda *_args, **_kwargs: attempts.append(1))  # None: the store cannot answer now
        during, reused = mi.legacy_units(store, tmp_path), len(attempts)
        attempts.clear()
        mi._UNITS.pop(str(tmp_path.resolve()))
        assert mi.legacy_units(store, tmp_path) == during and len(attempts) == reused - 1  # the reuse check spent one attempt
    assert during != fresh  # t1's row counted in Main while its lineage could not be read
    assert mi.legacy_units(store, tmp_path) == fresh  # the store answers again, no row written: counted with it


def test_legacy_rows_are_the_rooms_rows_the_room_reader_returns(tmp_path):
    """The span rows filtered by the room rule are each unit's rows as the room reader returned them."""
    from ouroboros import memory_inventory as mi
    from ouroboros.chronicle_store import ChronicleStore
    from tests import _memory_inventory_shared as shared, _memory_production_shape as production

    for root, build in ((tmp_path / "shared", shared.world), (tmp_path / "production", production.production)):
        root.mkdir()
        build(root)
        store, facts = ChronicleStore(root), mi.membership_facts(root)
        ranges = {pointer["node_id"]: (str(pointer["room_id"]), span) for pointer in mi.legacy_pointer_rows(store)
                  if (span := mi._exact_range(pointer)) is not None}
        assert ranges
        by_room = {}
        for record_id, (room, bounds) in ranges.items():
            entries = mi._room_entries(root, store, room, bounds)
            stamps = [row.get("ts") for _address, row, _pos in entries]
            by_room[record_id] = (frozenset(address["row_sha256"] for address, _row, _pos in entries),
                                  mi.source_time_span(stamps) if stamps else None,
                                  (entries[0][2], entries[-1][2]) if entries else ())
        assert mi._legacy_row_sets(root, ranges, facts) == by_room


def test_terminal_link_rooms_read_the_writers_lineages_together(tmp_path, monkeypatch):
    from ouroboros import projects_registry

    store = shape.terminal_links(tmp_path, 40)
    reads = _counted(monkeypatch, projects_registry, "_read_lineage")
    mv._story_pages(store, lambda room, *_args: str(room), {})
    assert len(reads) <= 2, reads  # 40 writers' lineages, one read each before


def _many_rows(root, monkeypatch, count, journal="WAL"):
    """``count`` rows in pages of three, the last one's source pointer beside it: their addresses, coordinates and
    one-at-a-time answers. Threads start past ``_AHEAD`` pages."""
    use_journal(monkeypatch, journal)
    monkeypatch.setattr(cc, "_ADDRESS_PAGE", 3)
    for n in range(count - 1):
        ds.append(root, "chat", {"ts": f"2026-09-09T00:00:{n:02d}+00:00", "chat_id": 1, "direction": "out", "text": f"row {n}"})
    portions._arrival(root, "2026-09-09T01:00:00+00:00")
    rows = list(ds.iter_rows(root, "chat"))
    addresses = [cc.stored_address(root, entry) for entry in rows]
    return addresses, [entry.seq for entry in rows], _one_at_a_time(root, addresses)


def _beside(monkeypatch, expected, before=lambda: None):
    """What the threads beside ``read_by_address``' read do: ``ended``, the coordinates of each page they read whole
    (None: it failed), ``waits``, how long each read may wait for the store, and ``own``, the length of each page of the
    caller's read, which waits for ``expected`` of theirs. ``before`` runs in a thread ahead of each of its pages."""
    real, answering, page, turn = ds.transaction, ds._pages_at, ds._page, threading.Condition()
    seen = types.SimpleNamespace(ended=[], waits=[], own=[])

    @contextlib.contextmanager
    def opened(root, *, write, **kwargs):
        if threading.current_thread().name != "chat-ahead":
            with real(root, write=write, **kwargs) as conn:
                yield conn
            return
        asked, said = None, []
        try:
            before()
            assert kwargs.pop("existing_only"), "it makes or imports no store"
            seen.waits.append(kwargs["wait_sec"])
            with real(root, write=write, existing_only=True, **kwargs) as conn:
                conn.set_trace_callback(said.append)
                try:
                    yield conn
                finally:
                    conn.set_trace_callback(None)
            [bodies] = [line for line in said if "CAST(body AS BLOB)" in line]  # not their keys alone
            asked = json.loads(re.search(r"json_each\('(.*?)'\)", bodies)[1])
        finally:
            with turn:
                seen.ended.append(asked)
                turn.notify_all()

    def after_them(*args):
        with turn:
            assert turn.wait_for(lambda: len(seen.ended) >= expected, timeout=60), seen.ended
        return answering(*args)

    monkeypatch.setattr(ds, "transaction", opened)
    monkeypatch.setattr(ds, "_pages_at", after_them)
    monkeypatch.setattr(ds, "_page", lambda conn, where, params: seen.own.append(len(params) - 1) or page(conn, where, params))
    return seen


def _no_thread_left():
    return not any(thread.name == "chat-ahead" for thread in threading.enumerate())


def test_threads_fetch_the_pages_of_many_rows_past_the_first_beside_the_one_read_that_answers(tmp_path, monkeypatch):
    addresses, seqs, alone = _many_rows(tmp_path, monkeypatch, 3 * cc._AHEAD + 4)
    seen = _beside(monkeypatch, cc._AHEAD + 1)
    assert list(cc.read_by_address(tmp_path, reversed(addresses))) == list(alone.items())
    assert sorted(seen.ended) == [seqs[start:start + 3] for start in range(3, len(seqs), 3)]
    assert seen.waits == [0] * (cc._AHEAD + 1), "a thread never waits for the store, so its caller does not for it"
    assert seen.own == [3] * (cc._AHEAD + 1) + [1] and _no_thread_left()


def test_a_pointer_the_threads_already_see_rewritten_reads_as_it_stood_when_the_read_they_run_beside_began(tmp_path, monkeypatch):
    addresses, seqs, alone = _many_rows(tmp_path, monkeypatch, 3 * cc._AHEAD + 1)
    later = {**portions._SOURCE, "id": "c2"}
    intake, begin = threading.Thread(target=portions._point, args=(tmp_path, seqs[-1], later)), threading.Lock()

    def rewrite():
        with begin:
            if intake.ident is None:
                intake.start()
        intake.join()

    seen = _beside(monkeypatch, cc._AHEAD, rewrite)
    assert cc.rows_by_address(tmp_path, addresses) == alone and None not in seen.ended and _no_thread_left()
    assert alone[addresses[-1]["row_sha256"]]["context_source_ref"] == portions._SOURCE
    assert ds.row_at(tmp_path, "chat", seqs[-1]).row["context_source_ref"] == later


@pytest.mark.parametrize("failure", [ds.StoreBusy("busy"), OSError("gone"), MemoryError()], ids=["busy", "disk", "memory"])
def test_rows_answer_whatever_the_threads_beside_their_read_fail_at(tmp_path, monkeypatch, failure):
    """A thread that fails at a page goes on to the next one: here there is one more of them than threads."""
    addresses, _seqs, alone = _many_rows(tmp_path, monkeypatch, 3 * cc._AHEAD + 4)

    def fail():
        raise failure

    seen = _beside(monkeypatch, cc._AHEAD + 1, fail)
    assert cc.rows_by_address(tmp_path, addresses) == alone and seen.ended == [None] * (cc._AHEAD + 1) and _no_thread_left()


def test_a_read_that_fails_ends_the_threads_beside_it_after_the_page_each_is_at(tmp_path, monkeypatch):
    addresses, _seqs, _alone = _many_rows(tmp_path, monkeypatch, 9 * cc._AHEAD)
    at_a_page, refused = threading.Semaphore(0), threading.Event()

    def held():
        at_a_page.release()
        assert refused.wait(60)

    def refuse(*_args):
        for _ in range(cc._AHEAD):
            assert at_a_page.acquire(timeout=60)
        threading.Timer(0.3, refused.set).start()  # past the caller's way out, which now waits for the threads
        raise ds.StoreBusy("busy")

    seen = _beside(monkeypatch, 0, held)
    monkeypatch.setattr(ds, "_pages_at", refuse)
    with pytest.raises(ds.StoreBusy):
        cc.read_by_address(tmp_path, addresses)
    assert len(seen.ended) == cc._AHEAD and _no_thread_left()


@pytest.mark.parametrize("why", ["few rows", "no WAL"])
def test_no_thread_starts_for_a_few_pages_or_a_store_whose_commits_wait_for_its_readers(tmp_path, monkeypatch, why):
    addresses, _seqs, alone = _many_rows(tmp_path, monkeypatch, 3 * cc._AHEAD + (why == "no WAL"),
                                         "PERSIST" if why == "no WAL" else "WAL")
    start, names = threading.Thread.start, []
    monkeypatch.setattr(threading.Thread, "start", lambda thread: names.append(thread.name) or start(thread))
    assert cc.rows_by_address(tmp_path, addresses) == alone and "chat-ahead" not in names


def test_where_the_system_refuses_a_thread_the_started_ones_end_after_the_page_each_is_at(tmp_path, monkeypatch):
    addresses, _seqs, alone = _many_rows(tmp_path, monkeypatch, 9 * cc._AHEAD)
    start, answering, tried = threading.Thread.start, ds._pages_at, []
    at_a_page, answered = threading.Semaphore(0), threading.Event()

    def limited(thread):
        if thread.name == "chat-ahead":
            tried.append(thread)
            if len(tried) == cc._AHEAD:
                for _ in range(cc._AHEAD - 1):
                    assert at_a_page.acquire(timeout=60)
                raise RuntimeError("can't start new thread")
        start(thread)

    def held():
        at_a_page.release()
        assert answered.wait(60)

    def after_the_started(*args):  # the caller's read, under way
        answered.set()
        for thread in tried[:-1]:
            thread.join(60)
        return answering(*args)

    monkeypatch.setattr(threading.Thread, "start", limited)
    seen = _beside(monkeypatch, 0, held)
    monkeypatch.setattr(ds, "_pages_at", after_the_started)
    assert cc.rows_by_address(tmp_path, addresses) == alone and _no_thread_left()
    assert len(tried) == cc._AHEAD and len(seen.ended) == cc._AHEAD - 1 and None not in seen.ended


def test_rows_by_address_takes_the_text_form_and_the_first_address_of_a_key_that_resolves(tmp_path):
    shape.open_rows(tmp_path, 12, rooms=2)
    address, row, _pos = next(cc.iter_rows(tmp_path))
    text = cc.format_address(address)  # the text form carries a 12-hex digest, its key
    assert cc.rows_by_address(tmp_path, [text]) == {cc._normalized(text)["row_sha256"]: row}
    wrong = {**address, "ts": "2026-01-01T00:00:00+00:00", "hint": {}}  # same digest, a time no row has
    assert cc.rows_by_address(tmp_path, [wrong, address]) == {address["row_sha256"]: row}


def test_warm_lineage_reads_every_task_the_author_rule_asks_about():
    from ouroboros.dialogue_provenance import row_author, warm_lineage

    asked, warmed = [], []

    def lookup(task_id):
        asked.append(task_id)
        return None

    lookup.warm = lambda ids: warmed.extend(sorted(ids))
    lineage = {"lineage_epoch": {"pos": 10}, "lineage_lookup": lookup}
    rows = [({"direction": "out", "task_id": "out"}, 1), ({"task_id": "no-direction"}, 2),
            ({"direction": "in", "task_id": "owner"}, 3), ({"direction": "system", "task_id": "host"}, 4),
            ({"direction": "out", "task_id": "later"}, 12), ({"direction": "out", "task_id": "kid", "parent_task_id": "p"}, 5)]
    warm_lineage(lineage, rows)
    for row, pos in rows:
        row_author(row, pos=pos, **lineage)
    assert sorted(set(asked)) == warmed == ["no-direction", "out"]


def test_documents_by_ids_keys_each_document_by_its_stored_row(tmp_path):
    from ouroboros import task_results, task_store
    from ouroboros.store import store_path
    from tests._store_shared import independent_writer, seed_result

    seed_result(tmp_path, "good", {"status": "completed", "root_task_id": "good", "is_root_task": True})
    seed_result(tmp_path, "zbad", {"status": "completed", "root_task_id": "elsewhere"})
    with independent_writer(store_path(tmp_path)) as conn:  # a damaged body that names another task
        conn.execute("UPDATE task_bodies SET body=json_set(body, '$.task_id', 'good') WHERE task_id='zbad'")
    documents = task_store.documents_by_ids(tmp_path, ["good", "zbad"])
    assert documents["good"]["root_task_id"] == "good" and documents["zbad"]["root_task_id"] == "elsewhere"
    admitted = task_results.admitted_results(tmp_path, ["good", "zbad"])
    assert admitted["good"]["root_task_id"] == "good" and admitted["zbad"] is None  # a body naming another task is refused


# --- a helper whose view draws nothing of its room (``memory_view_marks.marks_alone``) ------------------------
# A declared request's view, and one asked for without the room page, prints no ``## This room`` and none of my other
# conversations. The reference of each test is the whole read such a capture made before: the same story, marks with the
# people they quote, late reviews, words of my human, position and gaps, byte for byte.

DECLARED = {"story": False, "room_page": False}
UNPAGED = {"room_page": False}  # an explicit ``memory_view``: the child keeps its story
SESSION = {"configured_subagent": {"route": {"kind": "agent_session"}}}  # its nanny
ROOM_READERS = ((memory_inventory, "open_room_rows"), (memory_sealing, "room_seals"), (mv, "_notes_by_room"),
                (mv, "_capture_room"))
READS = {name for _owner, name in ROOM_READERS}


def _helper(room, parent="turn0001"):
    """A helper of ``room``; ``parent`` "bound" is a work of Project Alpha, whose room holds words of my human."""
    return {"id": "kid00001", "chat_id": int(room), "delegation_role": "subagent", "parent_task_id": parent,
            "root_task_id": parent, "metadata": {"governing_owner_words": [
                {"text": "Count the shelf", "source": "initial_user", "task_id": parent}]}}


def _spec(root, task, fields):
    return dataclasses.replace(mv.view_spec_for_task(task, root), **{"room_id": str(task["chat_id"]), **fields})


def _capture(root, task, spec, *, whole=False):
    """``(view, reads)``: one capture, the room's readers it called, the dialogue rows it decoded, its entries into the
    chronicle index and the closed rows it held of any room; ``whole`` reads the room as every capture did before."""
    held, snapshot = [], cs._read_snapshot
    with pytest.MonkeyPatch.context() as patch:
        calls = {name: _counted(patch, owner, name) for owner, name in (
            *ROOM_READERS, (ds, "decode"), (ChronicleStore, "_index"))}
        patch.setattr(cs, "_read_snapshot", lambda *args, **options: held.append(snapshot(*args, **options)) or held[-1])
        if whole:
            patch.setattr(mv, "name_alone", lambda *_args: "")
            patch.setattr(mv, "marks_alone", lambda *_args: None)
        view = mv.capture_memory_view(root, task, spec)
    calls["closed"] = [ref for each in held for refs in each.page_rows.values() for ref in refs]
    return view, collections.Counter({name: len(made) for name, made in calls.items() if made})


def _shown(view):
    """What a helper's start prints of a view, with the memory facts its delegated role is told."""
    return (mv.render_story(view), mv.render_room(view), mv.working_sources_line(view.spec, view),
            memory_facts(None, "max", reference=(view, None, {})), view.store_status)


def _same_start(view, whole):
    """The two captures print, keep and lease one start: the same words, the same snapshot (marks, sources of my human's
    words, gaps, status) but for the room, which ``view`` holds by its name alone, and the same journal position.
    Returns what the lease holds of my human's words: ``None`` where a gap leaves them unproven."""
    import json
    from types import SimpleNamespace

    from ouroboros.start_lease import _words

    held, reference = (json.loads(mv.snapshot_json(each)) for each in (view, whole))
    entry, full = held.pop("room"), reference.pop("room")
    assert held == reference and view.chronicle_sequence == whole.chronicle_sequence
    assert entry == {"room_id": view.spec.room_id, "label": full["label"], "lane1": []} and full["facts"]["rows"]
    # A start kept through a cold sleep reads the same, saved before this rule or after it, and so does its lease.
    for each in (whole, *(mv.snapshot_from_json(mv.snapshot_json(saved)) for saved in (view, whole))):
        assert _shown(each) == _shown(view)
    leased = [_words(SimpleNamespace(memory_view=each)) for each in (view, whole)]
    assert leased[0] == leased[1]
    return leased[0]


def _marked_rooms(root):
    """The shared installation, Main and Project Alpha each with a mark on my human's words, a late review and a note:
    ``[(a helper of the room, the quoted words, the reviewed work)]``."""
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.late_review_marks import publish_late_review

    rooms, store = shared.world(root), ChronicleStore(root)
    rows = {row["text"]: row for _address, row, _pos in cc.iter_rows(root)}
    store.mark({"kind": "task", "task_id": "x"}, "For everyone", shared.MIND, room_id=str(rooms["beta"]), scope="global")
    made = [(_helper(1), "next please", "main1"), (_helper(rooms["alpha"], "bound"), "alpha again", "ta")]
    for task, words, work in made:
        room = str(task["chat_id"])
        assert store.mark({"kind": "chat_row", **cc.row_address(rows[words])}, f"Mine about {work}", shared.MIND,
                          room_id=room, quote=words).ok
        ref = store_actor_source_bytes(root, work, category="context_checkpoints", source_id=f"late-{work}", data=b"{}",
                                       extension="json")
        assert publish_late_review(root, {
            "surface": "task_acceptance", "task_id": work, "chat_id": int(room), "publication_id": f"late:{work}",
            "lines": [f"- model/x: rejected it, LATE-{work}"], "source_ref": ref}).status == "saved"
        store.write_note(room_id=room, task_id=work, text=f"Note of {work}", author=shared.MIND)
    return made


def _grow(root, task, start, *, seal=False):
    """Forty more rows of mine in the helper's room; ``seal``: a page over them and a note beside it."""
    from ouroboros.tools.chronicle_coverage import page_covers

    room = str(task["chat_id"])
    held = [shared.msg(f"2026-09-{4 + start:02d}T00:{n:02d}:00+00:00", f"hidden {start}-{n}", chat_id=int(room),
                       direction="out", task_id=f"w{start}") for n in range(40)]
    shared.append(root / "logs" / "chat.jsonl", *held)
    if seal:
        first, last = (cc.format_address(cc.row_address(row)) for row in (held[0], held[-1]))
        store = ChronicleStore(root)
        assert store.publish_page(room_id=room, text=f"Page {start}", author=shared.MIND,
                                  covers=page_covers(root, room, from_addr=first, to_addr=last)["covers"]).ok
        store.write_note(room_id=room, task_id="w", text=f"Note {start}", author=shared.MIND)


@pytest.mark.parametrize("session,fields", [({}, DECLARED), (SESSION, DECLARED), ({}, UNPAGED)],
                         ids=["declared child", "declared nanny", "child without the page"])
def test_a_helper_not_shown_its_room_holds_what_the_whole_read_held_and_never_reads_it(tmp_path, session, fields):
    for task, words, work in _marked_rooms(tmp_path):
        task = {**task, **session}
        spec = _spec(tmp_path, task, fields)
        assert spec.role == ("nanny" if session else "child")
        _capture(tmp_path, task, spec)  # what the story remembers of its own rows is no cost of the room
        view, reads = _capture(tmp_path, task, spec)
        whole, before = _capture(tmp_path, task, spec, whole=True)
        assert _same_start(view, whole)
        text = mv.render_room(view)
        assert view.active and "## This room" not in text and "Count the shelf" in text and "For everyone" in text
        assert "### On my human's words" in text and f'"{words}"' in text and f"LATE-{work}" in text
        assert (mv.render_story(view) != "") is spec.story
        assert not READS & set(reads) and READS <= set(before) and before["decode"] > reads["decode"], (reads, before)


def test_a_helpers_start_costs_the_same_however_long_the_room_it_is_not_shown_grows(tmp_path):
    task = _marked_rooms(tmp_path)[0][0]
    spec = _spec(tmp_path, task, DECLARED)
    view, reads = _capture(tmp_path, task, spec)
    short, before = _capture(tmp_path, task, spec, whole=True)
    for start in (1, 2):
        _grow(tmp_path, task, start, seal=start == 1)
        longer, now = _capture(tmp_path, task, spec)
        assert mv.snapshot_json(longer) == mv.snapshot_json(view) and now == reads, (now, reads)
    whole, after = _capture(tmp_path, task, spec, whole=True)
    assert _shown(whole) == _shown(view) and mv.snapshot_json(whole) != mv.snapshot_json(short)
    assert after["decode"] >= before["decode"] + 80  # the room the reference reads did grow
    assert (reads["closed"], after["closed"]) == (0, 40)
    with pytest.MonkeyPatch.context() as patch:  # its closed rows were not read, never proved none: who asks reads them
        patch.setattr(mv, "marks_alone", lambda *_args: None)
        asked, wider = _capture(tmp_path, task, spec)
    assert asked == whole and not wider["closed"] and wider["_index"] > after["_index"]


def test_in_a_project_only_my_humans_words_read_the_room_a_helper_is_not_shown(tmp_path):
    task = _marked_rooms(tmp_path)[1][0]
    spec = _spec(tmp_path, task, DECLARED)
    view, reads = _capture(tmp_path, task, spec)
    assert "alpha question" in mv.render_room(view)
    _grow(tmp_path, task, 1, seal=True)
    longer, now = _capture(tmp_path, task, spec)
    assert _shown(longer) == _shown(view) and now == reads + collections.Counter(decode=40)  # each new row once
    shared.append(tmp_path / "logs" / "chat.jsonl", shared.msg(
        "2026-09-06T00:00:00+00:00", "And the lower shelf", chat_id=task["chat_id"], client_message_id="later"))
    told, _reads = _capture(tmp_path, task, spec)
    whole, _reads = _capture(tmp_path, task, spec, whole=True)
    assert "And the lower shelf" in mv.render_room(told) and _shown(told) == _shown(whole)


def test_a_view_that_draws_its_room_and_an_integrating_focus_still_read_it(tmp_path):
    task = _marked_rooms(tmp_path)[1][0]
    undrawn = {"room_page": False, "room_lanes": False, "origin_words": False, "other_conversations": False}
    for reader, fields in ((task, {}), ({**task, **SESSION}, {}), (task, {**DECLARED, "room_lanes": True}),
                           (task, {**DECLARED, "origin_words": True}), (task, {**DECLARED, "other_conversations": True}),
                           ({"id": "turn0001", "chat_id": task["chat_id"]}, undrawn)):
        view, reads = _capture(tmp_path, reader, _spec(tmp_path, reader, fields))
        assert view.active and "_capture_room" in reads and view.room["facts"]["rows"], (view.spec, reads)


def test_a_room_that_only_its_own_rows_name_is_read_until_an_inbound_row_names_it(tmp_path):
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import presence_chat_id

    shared.world(tmp_path)
    room = presence_chat_id(conversation_key("telegram", "900", "-100", ""))
    route = {"provider": "telegram", "account_id": "900", "conversation_id": "-100", "thread_id": "",
             "conversation": {"title": "Shelf talk"}}
    chat, task = tmp_path / "logs" / "chat.jsonl", _helper(room)
    shared.append(chat, shared.msg("2026-09-04T00:00:00+00:00", "I wrote first", chat_id=room, direction="out",
                                   type="presence_delivery", task_id="p1", transport=route))
    ChronicleStore(tmp_path).mark({"kind": "task", "task_id": "p1"}, "Watch this place", shared.MIND, room_id=str(room))
    _grow(tmp_path, task, 1, seal=True)
    for inbound, fields in itertools.product((False, True), (DECLARED, UNPAGED)):
        if inbound:
            shared.append(chat, shared.msg("2026-09-04T00:01:00+00:00", "hello", chat_id=room, transport=route))
        spec = _spec(tmp_path, task, fields)
        view, reads = _capture(tmp_path, task, spec)
        whole, before = _capture(tmp_path, task, spec, whole=True)
        assert f"[room; Place telegram Shelf talk [chat_id={room}]] Watch this place" in mv.render_room(view)
        assert _shown(view) == _shown(whole) and bool(READS & set(reads)) is not inbound
        assert (reads["closed"], before["closed"], reads["_index"]) == (0 if inbound else 40, 40, before["_index"])


# Two histories still importing: a segment an older body left waits behind the cutover, as the importer plans it; and
# no archive is read yet, so no position is settled.
IMPORTING = (["INSERT INTO import_ledger (stream, name, base, size, mtime_ns, state) SELECT stream, 'chat_late.jsonl', "
              "next_seq, 10, 0, 'pending' FROM streams WHERE stream='chat'",
              "UPDATE streams SET next_seq=next_seq+10 WHERE stream='chat'"],
             ["UPDATE import_ledger SET state='pending' WHERE stream='chat' AND state='done'",
              "UPDATE import_ledger SET pos_base=NULL, ordinal_base=NULL WHERE stream='chat'"])


def test_a_dialogue_that_cannot_be_read_is_told_of_a_room_that_can_have_rows_in_it(tmp_path):
    from ouroboros.store import StoreBusy

    rooms = _marked_rooms(tmp_path)
    helpers = [(task, _spec(tmp_path, task, fields)) for task, _words, _work in rooms for fields in (DECLARED, UNPAGED)]
    # A room that names no chat has no rows (``memory_inventory._room_entries``): nothing said there is unknown.
    task = rooms[0][0]
    helpers += [(task, _spec(tmp_path, task, {**DECLARED, "room_id": room})) for room in ("legacy", "cellar")]

    def told(reason):
        for task, spec in helpers:
            view, reads = _capture(tmp_path, task, spec)
            whole, _reads = _capture(tmp_path, task, spec, whole=True)
            assert _shown(view) == _shown(whole), spec.room_id
            assert "For everyone" in mv.render_room(view) and "_capture_room" not in reads
            if not spec.room_id.isdigit():
                assert view.active, view.store_status
                continue
            assert view.store_status["state"] == "dialogue_unreadable" and view.store_status["reason"] == reason
            assert f"my conversations could not be read at this start ({reason})" in _shown(view)[3]
            assert mv.snapshot_json(view) == mv.snapshot_json(whole)

    def busy(*_args, **_kwargs):
        raise StoreBusy("another writer holds it")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ds, "transaction", busy)
        told("StoreBusy: another writer holds it")
    for statements in IMPORTING:
        with ds.transaction(tmp_path, write=True) as conn:
            for statement in statements:
                conn.execute(statement)
        told("StoreMigrating: Dialogue history is still importing")


def test_old_rows_under_marks_are_named_from_one_read_and_an_unreadable_part_costs_only_its_own(tmp_path, monkeypatch):
    """Rows of the helper's room from before the lineage epoch, which only their tasks' results name. The whole read
    asks for those results together with the room; where no room is read, marks on such rows ask for them together."""
    from ouroboros import task_results, task_store
    from ouroboros.chronicle_import import LEGACY_AUTHOR, LEGACY_ROOM_ID
    from ouroboros.memory_view_marks import mark_sources
    from ouroboros.store import StoreBusy, store_path
    from tests._store_shared import delete_result, independent_writer, seed_result

    shape.legacy_authorship(tmp_path, 5, room=shape.MAIN)
    seed_result(tmp_path, "oldtask0001", {"status": "completed", "chat_id": shape.MAIN, "root_task_id": "oldtask0000",
                                          "parent_task_id": "oldtask0000", "delegation_role": "subagent"})
    delete_result(tmp_path, "oldtask0002")
    store, rows = ChronicleStore(tmp_path), [(address, row["text"]) for address, row, _pos in cc.iter_rows(tmp_path)]
    absent = cc.row_address({"chat_id": shape.MAIN, "ts": "2026-01-01T00:00:00+00:00", "text": "never written"})
    for address, text in (*rows, (absent, "never written")):
        assert store.mark({"kind": "chat_row", **address}, text, shared.MIND, room_id=str(shape.MAIN)).ok
    assert store.mark({"kind": "task_source", "path": "memory/dialogue_meta.json", "location": "nominations/0"},
                      "nominated", LEGACY_AUTHOR, room_id=LEGACY_ROOM_ID, scope="global").ok
    task = _helper(shape.MAIN)
    spec = _spec(tmp_path, task, DECLARED)

    def speakers(view):
        return {mark["text"]: mark["on"].split(";")[0] for mark in view.marks}

    alone = _counted(monkeypatch, task_results, "load_task_result")
    together = _counted(monkeypatch, task_store, "documents_by_ids")
    view, reads = _capture(tmp_path, task, spec)
    mark_sources(tmp_path, store.active_marks(None))  # as a review, a placed mark and a mark change ask, with no view
    assert alone == [] and together == ["admitted_results"] * 2 and not READS & set(reads), (alone, together, reads)
    named = {"covered prompt": "[My human", "never written": "[speaker not read",
             "old answer 0": "[Ouroboros (task oldtask0000)", "old answer 1": "[child oldtask0001 of oldtask0000",
             "old answer 2": "[outgoing, author not recorded", "old answer 3": "[Ouroboros (task oldtask0003)",
             "old answer 4": "[Ouroboros (task oldtask0004)",
             "nominated": "source memory/dialogue_meta.json at nominations/0"}
    assert speakers(view) == named
    whole, _reads = _capture(tmp_path, task, spec, whole=True)
    assert _same_start(view, whole) is None and alone == []
    assert f"({cc.address_text(absent)}) could not be read here" in view.owner_words  # the gap both tell

    with independent_writer(store_path(tmp_path)) as conn:  # no reader decodes this body, so the read together fails
        conn.execute("UPDATE task_bodies SET body='{' WHERE task_id='oldtask0003'")
    place, unplaced = cc.stream_position_of, rows[1][0]["row_sha256"]

    def places(root, address):
        if address["row_sha256"] == unplaced:
            raise StoreBusy("another writer holds it")
        return place(root, address)

    monkeypatch.setattr(cc, "stream_position_of", places)
    view, _reads = _capture(tmp_path, task, spec)
    assert view.active and speakers(view) == {**named, "old answer 0": "[speaker not read",
                                              "old answer 3": "[outgoing, author not recorded"}
    assert alone == ["lookup"] * 4  # each task of a placed row by itself


# --- choosing the room a focus reads ---------------------------------------------------------------------------
# Four doors choose it before any view is read. The choice needs the reserved chats and the lineage's binding, never
# where another Project's opening message lies in the dialogue.


def _room_by(door, root, room):
    """What ``door`` chooses now for a root work written in ``room``, with nothing kept of an earlier answer."""
    from ouroboros import held_note_relay as relay
    from ouroboros.memory_view_events import helper_names
    from ouroboros.subagent_work_order import session_memory_references
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="tb", current_chat_id=room)
    return {"view": lambda: mv.view_spec_for_task({"id": "tb", "chat_id": room}, root).room_id,
            "helper": lambda: helper_names(ctx, root),
            "held notes": lambda: relay._names(ctx, root, relay._read(ctx)),
            "session": lambda: session_memory_references(ctx)}[door]()


@pytest.mark.parametrize("door", ["view", "helper", "held notes", "session"])
def test_a_focus_finds_its_room_without_another_projects_opening_message(tmp_path, monkeypatch, door):
    from ouroboros import project_dialogue
    from ouroboros.project_registry_recovery import registry_path
    from ouroboros.store import StoreBusy

    rooms = shared.world(tmp_path)
    beta = rooms["beta"]
    ChronicleStore(tmp_path).mark({"kind": "task", "task_id": "tb"}, "Watch beta", shared.MIND, room_id=str(beta))
    healthy, asked = _room_by(door, tmp_path, beta), []
    assert str(beta) in str(healthy)
    if door == "session":
        assert "Watch beta" in healthy

    def busy(_root, refs):
        asked.extend(refs)
        raise StoreBusy("another writer holds the row")

    monkeypatch.setattr(project_dialogue, "owner_message_entries", busy)
    assert _room_by(door, tmp_path, beta) == healthy and asked == []  # Alpha's binding kept only a partial address
    with pytest.raises(StoreBusy):  # who shows Alpha still looks for its opening
        project_dialogue.source_refs_for_project(tmp_path, rooms["alpha"])
    path = registry_path(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["projects"].append({"id": "broken", "chat_id": "no room"})
    path.write_text(json.dumps(document), encoding="utf-8")
    assert _room_by(door, tmp_path, beta) == healthy  # a malformed neighbour takes no healthy room away
    path.write_text("{torn", encoding="utf-8")  # no room can be vouched for: said, never answered as Main
    if door == "session":
        gap = _room_by(door, tmp_path, beta)
        assert "JSONDecodeError" in gap and "Watch beta" not in gap
    else:
        with pytest.raises(json.JSONDecodeError):
            _room_by(door, tmp_path, beta)


def test_a_ready_empty_set_of_projects_is_an_answer_and_a_carried_room_hides_no_unreadable_registry(tmp_path, monkeypatch):
    from ouroboros import store_bindings
    from ouroboros.memory_view_events import CARRIED_NAMES
    from ouroboros.project_registry_recovery import registry_path
    from ouroboros.projects_registry import create_project
    from tests._bindings import save_bindings

    beta = shared.world(tmp_path)["beta"]
    own = {"id": "tb", "chat_id": beta}
    place = {"id": "p1", "chat_id": 777, "metadata": {"focus": {"room_chat_id": 777}}}
    assert mv.view_room_id(own, None, tmp_path, project_chat_ids=(beta,)) == str(beta)
    assert mv.view_room_id(own, None, tmp_path, project_chat_ids=()) == "1"  # taken as given, not read again
    assert [mv.view_room_id(place, None, tmp_path, project_chat_ids=(), presence=presence)
            for presence in (True, False)] == ["777", "1"]
    helper = {"id": "h1", "chat_id": 1, "delegation_role": "subagent", "parent_task_id": "tb", "root_task_id": "tb",
              "metadata": {CARRIED_NAMES: [f"room:{beta}"]}}
    save_bindings(tmp_path, {"bindings": {}})
    reads = _counted(monkeypatch, store_bindings, "_current")
    assert mv.view_spec_for_task(helper, tmp_path).room_id == str(beta)
    assert len(reads) == 1  # the store answered with an empty map
    with cs.capture(tmp_path):
        held = memory_inventory.membership_facts(tmp_path)
        gamma = create_project(tmp_path, "gamma")["chat_id"]
        task = {"id": "tg", "chat_id": gamma}
        assert gamma not in held.project_chat_ids and mv.view_spec_for_task(task, tmp_path).room_id == "1"
    with cs.capture(tmp_path):
        assert mv.view_spec_for_task(task, tmp_path).room_id == str(gamma)
    registry_path(tmp_path).write_text("{torn", encoding="utf-8")
    assert mv.view_room_id(own, None, tmp_path, project_chat_ids=None) == "1"
    for task in (helper, {"id": "t1", "chat_id": 1}):  # neither a carried room nor Main answers for it
        with pytest.raises(json.JSONDecodeError):
            mv.view_spec_for_task(task, tmp_path)


def test_an_integrating_view_lists_its_projects_without_the_dialogues_room_facts(tmp_path, monkeypatch):
    from ouroboros.projects_registry import list_projects

    rooms, read = shared.world(tmp_path), _counted(monkeypatch, ds, "rooms")
    view = mv.capture_memory_view(tmp_path, {"id": "turn", "chat_id": 1}, mv.ViewSpec("integrator", room_id="1"))
    assert view.active and "project_registry" not in view.store_status and read == []
    assert {str(chat) for chat in rooms.values()} <= {item["room_id"] for group in view.conversations
                                                      for item in group["rooms"]}
    assert list_projects(tmp_path) and read  # a list that states dialogue facts still reads them


def test_naming_many_rooms_builds_the_projects_once_and_never_asks_for_an_ambiguous_one(tmp_path, monkeypatch):
    from ouroboros.dialogue_provenance import RoomLabelResolver

    built, asked = [], []

    class Watched(RoomLabelResolver):
        def __getattribute__(self, name):
            value = super().__getattribute__(name)
            if name == "project_chat_ids":
                built.append(value)  # held, so a set built again is another object
            return value

    monkeypatch.setattr(ds, "latest_inbound_transport", lambda _root, chats: asked.append(set(chats)) or {})
    projects = [{"id": name, "chat_id": chat, "name": name} for name, chat in (("a", 7), ("b", 7), ("c", 8))]
    builds = []
    for outside in (range(100, 102), range(100, 300)):
        built.clear()
        Watched(tmp_path, projects=projects, places={}).warm([7, 8, *outside])  # 7 is two Projects' chat
        builds.append(len({id(chats) for chats in built}))
        assert asked.pop() == set(outside) and not asked
    assert builds[0] == builds[1], builds
