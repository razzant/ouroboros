"""The memory's reads over the shapes of the owner's install on 24.10 (tests/_memory_capture_shape.py).

Main's view held 241 live rooms and its readers looked rows, row positions, task lineages and
legacy authors up one at a time: 2,615 dialogue transactions for one view of 1,300 open rows, a
server core busy for the first quarter hour after an update. Each reader now reads a page of rows
together; each test holds both the answer (the one-at-a-time reader's) and the number of reads.
"""
from __future__ import annotations

import collections
import itertools
import re
import sys

import pytest

from ouroboros import chat_chain as cc, dialogue_store as ds, memory_view as mv
from tests import _memory_capture_shape as shape
from tests._dialogue import healthy_main_fixture  # noqa: F401 -- the "healthy_main" fixture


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
    monkeypatch.setattr(cc, "rows_by_address", _one_at_a_time)
    assert mv.capture_memory_view(tmp_path, made["task"], made["spec"]) == batched


def test_behind_a_later_frontier_the_view_asks_once_which_copies_its_rows_are_and_reads_no_body_a_row(tmp_path, monkeypatch):
    """The owner's shape with its first row behind the frontier, its rows at one empty time and each at its own
    second. Which copy each address reads back is one batched ask for the whole capture (``Readers``): a key
    holding only open rows answers from the index; only Main's key, also holding the row behind the frontier,
    reads its positions and that one body. Beyond the start's ceiling: the projection's position window and
    that ask's end and keys; the shared time adds the contested key's positions and body."""
    from ouroboros import memory_inventory
    from tests._dialogue import confirm_first_use

    opened, probes, bodies, views = {}, {}, {}, {}
    for stamped in (False, True):
        root = tmp_path / ("stamped" if stamped else "shared")
        confirm_first_use(root)
        made = shape.open_rows(root, 1_301, stamped=stamped)
        with monkeypatch.context() as patch:
            patch.setattr(memory_inventory, "_active_frontier", lambda store: {"pos": 1})
            opened[stamped], probes[stamped] = _counted(patch, ds, "transaction"), _counted(patch, cc, "first_copies")
            bodies[stamped], rows_at = collections.Counter(), ds.rows_at

            def counted_rows_at(root, stream, seqs, read=bodies[stamped]):
                seqs = list(seqs)
                read[sys._getframe(1).f_code.co_name] += len(seqs)
                return rows_at(root, stream, seqs)

            patch.setattr(ds, "rows_at", counted_rows_at)
            views[stamped] = mv.capture_memory_view(root, made["task"], made["spec"])
    for stamped, view in views.items():
        assert view.active and sum(len(group["rooms"]) for group in view.conversations) == shape.ROOMS - 1
        assert len(probes[stamped]) == 1 and bodies[stamped]["rows_by_address"] == 1_300  # the open rows, once each
    assert (bodies[False]["first_copies"], bodies[True]["first_copies"]) == (1, 0)
    pages = -(-1_300 // cc._ADDRESS_PAGE)
    assert len(opened[True]) <= 3 * pages + 8 + 3, collections.Counter(opened[True])
    assert len(opened[False]) <= len(opened[True]) + 2, collections.Counter(opened[False])


def test_the_views_cutoffs_name_first_and_later_copies_from_the_open_rows_alone(tmp_path, monkeypatch, healthy_main):
    """With the frontier at the start every stored copy is an open row of the rooms that hold it. A room's newest is
    its row address, or its ``copy:`` when an earlier copy is open there (the row address reads that one back); no
    cutoff reads stored copies to say so, and a page up to the copy takes both copies and the rows between them."""
    from ouroboros.tools import chronicle

    made = shape.open_rows(tmp_path, 40, rooms=4)
    ds.append(tmp_path, "chat", {"chat_id": 1000, "direction": "in", "text": "message 1"})  # row 1 delivered again
    stored = list(cc.iter_room_rows(tmp_path, "1000"))
    assert stored[-1][0]["row_sha256"] == stored[0][0]["row_sha256"] and stored[-1][2] > stored[0][2]
    probes = _counted(monkeypatch, cc, "first_copies")
    view = mv.capture_memory_view(tmp_path, made["task"], made["spec"])
    rooms = {room["room_id"]: room for group in view.conversations for room in group["rooms"]}
    assert rooms["1000"]["newest"] == f"copy:{stored[-1][2]}#{stored[-1][0]['row_sha256']}"
    assert rooms["1001"]["newest"] == cc.format_address(list(cc.iter_room_rows(tmp_path, "1001"))[-1][0])
    main = list(cc.iter_room_rows(tmp_path, str(shape.MAIN)))  # Main holds every row, both copies of row 1 too
    assert [pos for address, _row, pos in main if address["row_sha256"] == stored[0][0]["row_sha256"]] == [stored[0][2], main[-1][2]]
    assert view.room["newest"] == f"copy:{main[-1][2]}#{main[-1][0]['row_sha256']}"
    assert probes == []
    covered = chronicle._expand(tmp_path, "1000", {}, to_addr=rooms["1000"]["newest"])[0]["rows"]
    assert set(covered) == {address["row_sha256"] for address, _row, _pos in stored}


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
                                  mi.source_time_span(stamps) if stamps else None, entries[0][2] if entries else -1)
        assert mi._legacy_row_sets(root, ranges, facts) == by_room


def test_terminal_link_rooms_read_the_writers_lineages_together(tmp_path, monkeypatch):
    from ouroboros import projects_registry

    store = shape.terminal_links(tmp_path, 40)
    reads = _counted(monkeypatch, projects_registry, "_read_lineage")
    mv._story_pages(store, lambda room, *_args: str(room), {})
    assert len(reads) <= 2, reads  # 40 writers' lineages, one read each before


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


def _bridge_in_main(root, *, indexed_first, again="bridge", at="2026-11-01T11:00:00Z", between=(), speaker=None):
    """Main's own message O0 and two bridge rows written in a Project's chat and shown in Main: B1, indexed as Main's
    appearance only where ``indexed_first``, then B2, always indexed (by default the same row delivered twice; ``again``
    and ``at``: its text and time). Returns ``(B1, B2)`` as ``iter_rows`` entries."""
    from ouroboros.projects_registry import create_project

    room = int(create_project(root, "alpha")["chat_id"])
    ds.append(root, "chat", {"ts": "2026-11-01T10:00:00Z", "direction": "in", "chat_id": 1, "text": "O0"})
    bridge = {"ts": "2026-11-01T11:00:00Z", "direction": "out", "chat_id": room, "logical_room_chat_id": 1,
              "source": "skill:telegram", "transport": {"kind": "telegram", "conversation_id": str(room), "bot_id": "1"},
              "text": "bridge"}
    if speaker:
        bridge.update(task_id=speaker, root_task_id=speaker, delegation_role="root")
    ds.append(root, "chat", dict(bridge), appearances=["room:1"] if indexed_first else None)
    for row in between:
        ds.append(root, "chat", row)
    ds.append(root, "chat", {**bridge, "text": again, "ts": at}, appearances=["room:1"])
    return tuple(entry for entry in cc.iter_rows(root) if entry[0]["chat_id"] == room)


def _capture_room_view(root, room, **fields):
    import dataclasses

    spec = dataclasses.replace(mv.ROLE_DEFAULTS["integrator"], room_id=str(room), **fields)
    return mv.capture_memory_view(root, {"id": "t1", "chat_id": int(room)}, spec)


def _positions(entries):
    return [pos for _address, _row, pos in entries]


def _read_back(root, room, address):
    """What the room's row reader returns for one address a view names."""
    return _positions(cc.iter_room_rows(root, str(room), from_addr=address, to_addr=address))


def _lane_item(snap, pos):
    (item,) = [item for item in (*snap.room["lane1"], *snap.room["lane2"]) if item["pos"] == pos]
    return item


def _projected_reader(item):
    """The reader the projection carries for this row: its ``reader``/``reader_bounds``, else its row address."""
    return item.get("reader") or item.get("reader_bounds", [item.get("first") or item["address"]])[0]


def _printed_reader(snap, item):
    """The address a mind takes from the row's printed header: the last one it names."""
    assert item["line"] in mv.render_room(snap)
    return re.findall(r"copy:\d+#[0-9a-f]{64}|row:-?\d+@[^;\s\]]+#[0-9a-f]+", item["line"].split("]", 1)[0])[-1]


def _first_copy_asks(monkeypatch):
    """Each ``first_copies`` call from now on: (rows asked, store transactions, row bodies decoded)."""
    asks, opened, decoded = [], _counted(monkeypatch, ds, "transaction"), []
    rows_at, first_copies = ds.rows_at, cc.first_copies

    def counted_rows_at(root, stream, seqs):
        seqs = list(seqs)
        decoded.extend(seqs)
        return rows_at(root, stream, seqs)

    def counted_first_copies(root, entries, memo=None):
        entries, transactions, bodies = list(entries), len(opened), len(decoded)
        first = first_copies(root, entries, memo)
        asks.append((len(entries), len(opened) - transactions, len(decoded) - bodies))
        return first

    monkeypatch.setattr(ds, "rows_at", counted_rows_at)
    monkeypatch.setattr(cc, "first_copies", counted_first_copies)
    return asks


@pytest.mark.parametrize("others", [False, True], ids=["narrow", "full"])
def test_a_copy_shown_while_an_earlier_one_is_unindexed_reads_from_what_the_view_names(tmp_path, monkeypatch, others):
    """B2 is shown in Main while B1, the same row stored earlier, is not yet its appearance. The names the capture
    itself prints for B2 read back B2: its ``newest`` (a page up to it takes B2), its projected reader and its line.
    The narrow view asks once, over B2 alone; the whole view holds both copies and asks nothing, and names B2's copy
    on its line because Main's read does not hold B1."""
    from ouroboros import room_appearances
    from ouroboros.tools import chronicle
    from tests._dialogue import confirm_first_use

    confirm_first_use(tmp_path)
    b1, b2 = _bridge_in_main(tmp_path, indexed_first=False)
    assert room_appearances.pending_below(tmp_path, ds.stream_end(tmp_path, "chat"))
    assert _positions(cc.iter_room_rows(tmp_path, "1")) == [0, b2[2]] and b1[2] < b2[2]  # Main holds B2, not B1
    asks = _first_copy_asks(monkeypatch)
    snap = _capture_room_view(tmp_path, 1, other_conversations=others)
    item = _lane_item(snap, b2[2])
    got = {"newest to": _positions(chronicle._expand(tmp_path, "1", {}, to_addr=snap.room["newest"])[2]),
           "projection": _read_back(tmp_path, 1, _projected_reader(item)),
           "print": _read_back(tmp_path, 1, _printed_reader(snap, item))}
    assert got == {"newest to": [0, b2[2]], "projection": [b2[2]], "print": [b2[2]]}
    assert asks == ([] if others else [(1, 2, 1)])  # one row asked: two transactions, B1's body alone


def test_earlier_folds_combine_only_their_held_reader_extents(tmp_path):
    """The first advertised fold's reachable row precedes the second's only reachable copy, though its rank does not."""
    from ouroboros.memory_view_conversation_forms import _fold_line
    from tests._dialogue import confirm_first_use

    confirm_first_use(tmp_path)
    middle = {"ts": "2026-11-01T12:00:00Z", "direction": "out", "chat_id": 1, "text": "Middle.",
              "task_id": "speaker01", "root_task_id": "speaker01", "delegation_role": "root"}
    b1, b3 = _bridge_in_main(tmp_path, indexed_first=False, between=(middle,), speaker="speaker01")
    ds.append(tmp_path, "chat", {**middle, "ts": "2026-11-01T13:00:00Z", "text": "Newest."})
    for n, (lo, hi) in enumerate(((2, 2), (1, 3), (4, 4)), 1):
        ds.append(tmp_path, "chat", {"ts": f"2026-11-02T10:0{n}:00Z", "chat_id": 1, "direction": "system",
                  "type": "task_summary", "task_id": f"fold0{n}", "status": "completed", "wake_summary": f"Fold {n}.",
                  "fold_read": True, "summary_kind": "terminal_root_projection", "wake_summary_own": True,
                  "read_spans": {"room": "1", "spans": [[lo, hi]], "events": [], "messages": []}})
    assert b1[2] == 1 and b3[2] == 3
    assert _positions(cc.iter_room_rows(tmp_path, "1"))[:4] == [0, 2, 3, 4]
    snap = _capture_room_view(tmp_path, 999, other_conversations=True)
    room = next(room for group in snap.conversations for room in group["rooms"] if room["room_id"] == "1")
    assert [fold["count"] for fold in room["folds"]] == [1, 2, 1], room["folds"]
    line = next(line for line in _fold_line(room).splitlines() if "earlier folds" in line)
    match = re.search(r"from='([^']+)', to='([^']+)'", line)
    assert match and _positions(cc.iter_room_rows(tmp_path, "1", from_addr=match[1], to_addr=match[2])) == [2, 3], line


@pytest.mark.parametrize("others", [False, True], ids=["narrow", "full"])
def test_a_pending_copy_behind_a_later_frontier_prints_the_address_that_reads_it(tmp_path, monkeypatch, others):
    """The same with B1 behind a later frontier: no capture holds it, and B2's line names B2's copy."""
    from ouroboros import memory_inventory
    from tests._dialogue import confirm_first_use

    confirm_first_use(tmp_path)
    _b1, b2 = _bridge_in_main(tmp_path, indexed_first=False)
    monkeypatch.setattr(memory_inventory, "_active_frontier", lambda store: {"pos": b2[2]})
    snap = _capture_room_view(tmp_path, 1, other_conversations=others)
    assert _read_back(tmp_path, 1, _printed_reader(snap, _lane_item(snap, b2[2]))) == [b2[2]]


@pytest.mark.parametrize("others", [False, True], ids=["narrow", "full"])
def test_a_project_rooms_pending_reply_copy_reads_from_what_its_view_names(tmp_path, monkeypatch, others):
    """The same for a Project: my human's Reply written in Main (a word, lane 1) delivered twice, the first not yet
    indexed, so the Project's room read holds the second alone."""
    from ouroboros import room_appearances
    from ouroboros.tools import chronicle
    from tests._dialogue import confirm_first_use
    from ouroboros.projects_registry import create_project
    from ouroboros.task_results import write_task_result

    confirm_first_use(tmp_path)
    room = int(create_project(tmp_path, "nova", name="Nova")["chat_id"])
    write_task_result(tmp_path, "nova-root", "running", chat_id=room, title="nova-root")
    ds.append(tmp_path, "chat", {"ts": "2026-11-01T10:00:00Z", "direction": "out", "chat_id": room,
                                 "task_id": "nova-root", "text": "question"})
    reply = {"ts": "2026-11-01T11:00:00Z", "direction": "in", "chat_id": 1, "text": "yes",
             "reply_to": {"work_task_id": "nova-root"}}
    keys, _shown = room_appearances.write_facts(tmp_path, reply)
    assert keys == [f"room:{room}", "task:nova-root"]
    ds.append(tmp_path, "chat", dict(reply), appearances=None)
    ds.append(tmp_path, "chat", dict(reply), appearances=keys)
    b1, b2 = (entry for entry in cc.iter_rows(tmp_path) if entry[1].get("direction") == "in")
    assert room_appearances.pending_below(tmp_path, ds.stream_end(tmp_path, "chat"))
    assert _positions(cc.iter_room_rows(tmp_path, str(room))) == [0, b2[2]] and b1[2] < b2[2]
    asks = _first_copy_asks(monkeypatch)
    snap = _capture_room_view(tmp_path, room, other_conversations=others)
    item = _lane_item(snap, b2[2])
    assert item in snap.room["lane1"]
    got = {"newest to": _positions(chronicle._expand(tmp_path, str(room), {}, to_addr=snap.room["newest"])[2]),
           "projection": _read_back(tmp_path, room, _projected_reader(item)),
           "print": _read_back(tmp_path, room, _printed_reader(snap, item))}
    assert got == {"newest to": [0, b2[2]], "projection": [b2[2]], "print": [b2[2]]}
    assert asks == ([] if others else [(1, 2, 1)])


@pytest.mark.parametrize("others", [False, True], ids=["narrow", "full"])
def test_a_single_pending_copy_shown_elsewhere_keeps_its_row_address(tmp_path, monkeypatch, others):
    """Derivation is pending (an unrelated row is unindexed): the one asked row is first stored, so its address, line
    and ``newest`` stay the row address; with a time of its own the ask is one transaction and no body."""
    from ouroboros import room_appearances
    from tests._dialogue import confirm_first_use

    confirm_first_use(tmp_path)
    _other, single = _bridge_in_main(tmp_path, indexed_first=False, again="single", at="2026-11-01T12:00:00Z")
    assert room_appearances.pending_below(tmp_path, ds.stream_end(tmp_path, "chat"))
    asks = _first_copy_asks(monkeypatch)
    snap = _capture_room_view(tmp_path, 1, other_conversations=others)
    item = _lane_item(snap, single[2])
    assert snap.room["newest"] == cc.format_address(single[0]) == _projected_reader(item)
    assert _read_back(tmp_path, 1, _printed_reader(snap, item)) == [single[2]]
    assert asks in ([[]] if others else [[], [(1, 1, 0)]])  # at most one row asked: one transaction, no body
    assert "reads as" not in mv.render_room(snap)


@pytest.mark.parametrize("others", [False, True], ids=["narrow", "full"])
def test_rows_the_room_read_proves_ask_nothing(tmp_path, monkeypatch, others):
    """An indexed pair (its open rows hold both copies) and a single indexed copy: no read about first copies and no
    line changes."""
    from tests._dialogue import confirm_first_use

    for name, again in (("pair", "bridge"), ("single", "single")):
        root = tmp_path / name
        confirm_first_use(root)
        b1, b2 = _bridge_in_main(root, indexed_first=True, again=again)
        asks = _first_copy_asks(monkeypatch)
        snap = _capture_room_view(root, 1, other_conversations=others)
        assert _positions(cc.iter_room_rows(root, "1")) == [0, b1[2], b2[2]]
        assert _read_back(root, 1, snap.room["newest"]) == [b2[2]]
        assert asks == [] and "reads as" not in mv.render_room(snap)


@pytest.mark.parametrize("failure", ["store", "file"])
def test_an_unreadable_proof_of_the_first_copy_names_the_copy_not_the_row_address(tmp_path, monkeypatch, failure):
    from ouroboros.store import StoreError
    from tests._dialogue import confirm_first_use

    confirm_first_use(tmp_path)
    _b1, b2 = _bridge_in_main(tmp_path, indexed_first=False)

    def unreadable(*_args, **_kwargs):
        raise StoreError("current store unavailable") if failure == "store" else OSError("disk read failed")

    monkeypatch.setattr(cc, "first_copies", unreadable)
    snap = _capture_room_view(tmp_path, 1, other_conversations=False)
    item = _lane_item(snap, b2[2])
    for name in (snap.room["newest"], _projected_reader(item), _printed_reader(snap, item)):
        assert _read_back(tmp_path, 1, name) == [b2[2]]


def test_a_folded_range_no_read_of_the_room_holds_names_the_gap(tmp_path):
    """My reply written in a Project's chat for Main and not yet its appearance stands in Main's whole view, whose read
    does not hold it (``reader`` ""). Folded alone to the earlier-rows line it names that gap instead of printing a read
    that returns nothing; folded with a reply written in Main, the range reads that one, as before."""
    from ouroboros import memory_floor as mf
    from ouroboros.projects_registry import create_project
    from tests._dialogue import confirm_first_use
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext

    confirm_first_use(tmp_path)
    room = int(create_project(tmp_path, "alpha")["chat_id"])
    said = {"direction": "out", "task_id": "speaker01", "root_task_id": "speaker01", "delegation_role": "root"}
    ds.append(tmp_path, "chat", {**said, "ts": "2026-11-01T11:00:00Z", "chat_id": room, "logical_room_chat_id": 1,
                                 "text": "Said elsewhere."}, appearances=None)
    for hour, text in (12, "Said in Main."), (13, "Said last."):  # my last reply stays whole: never folded
        ds.append(tmp_path, "chat", {**said, "ts": f"2026-11-01T{hour}:00:00Z", "chat_id": 1, "text": text})
    snap = _capture_room_view(tmp_path, 1)
    words = {word["text"]: word for word in snap.room["lane1"]}
    elsewhere, main = words["Said elsewhere."], words["Said in Main."]
    assert snap.active and elsewhere["reader"] == "" and _read_back(tmp_path, 1, elsewhere["address"]) == []

    def folded(*rows):
        level = mf.level_with(snap, mv.FULL_VIEW, [*("F2:bare:" + row["address"] for row in rows), "F7a:1"])
        return next(line for line in mv.render_room(snap, level).splitlines() if "earlier rows, oldest first" in line)

    line = folded(elsewhere)
    assert "memory_read(" not in line, line
    assert line.startswith("1 earlier rows, oldest first (1 my replies, ") and "holds none of them" in line
    line = folded(elsewhere, main)
    args = dict(re.findall(r"(\w+)='([^']*)'", line.partition("memory_read(")[2].partition(")")[0]))
    assert args == {"room_id": "1", "from": main["address"], "to": main["address"]}
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="reader01", current_chat_id=1)
    observed = _memory_read(ctx, rows=True, **args)
    assert "Said in Main." in observed and "Said elsewhere." not in observed


def test_an_early_task_line_with_no_room_reader_names_the_gap(tmp_path):
    from ouroboros import memory_floor as mf
    from ouroboros.projects_registry import create_project
    from tests._dialogue import confirm_first_use

    confirm_first_use(tmp_path)
    room = int(create_project(tmp_path, "alpha")["chat_id"])
    ds.append(tmp_path, "chat", {"ts": "2026-11-01T11:30:00Z", "direction": "out", "chat_id": room,
                                 "logical_room_chat_id": 1, "source": "skill:telegram", "text": "loose"},
              appearances=None)
    ds.append(tmp_path, "chat", {"ts": "2026-11-01T12:00:00Z", "direction": "in", "chat_id": 1, "text": "Main"})
    snap = _capture_room_view(tmp_path, 1)
    (early,) = snap.room["lane2"]
    assert not early["task"] and _read_back(tmp_path, 1, early["first"]) == []
    level = mf.level_with(snap, mv.FULL_VIEW, ["F1:" + early["first"]])
    line = next(line for line in mv.render_room(snap, level).splitlines() if "1 earlier task," in line)
    assert "memory_read(" not in line and "holds none of these task rows" in line
