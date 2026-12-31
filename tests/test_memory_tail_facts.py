"""The chat rows after the legacy frontier keep their facts beside the chronicle (``memory_inventory._tail``).

Every reader decoded, hashed and projected every row after the frontier on every call (about 22,000 rows
for each Main view on the owner's install). The chronicle index keeps row addresses, metadata and
positions (``tail_rows``), invalidating them on a text revision; a reader otherwise reads only new rows and stores
them, and the maintenance job fills the history once, so no turn pays it. Membership and seals stay
applied at read. Each test holds the stored answer equal to the rows read live.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import pathlib
import re
import shutil
import sqlite3

import pytest

from ouroboros import chat_chain as cc, dialogue_store as ds, maintenance, memory_inventory as mi, store
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
from tests import _memory_inventory_shared as shared
from tests._store_shared import independent_writer

ROW_META = mi.row_meta
LIGHT = {"kind": "helper", "route": "configured-light"}


def _live(root):
    """The reference: every row after the frontier read and projected now, as every call did before."""
    start = mi._active_frontier(ChronicleStore(root))["pos"]
    return [(address, ROW_META(row), pos) for address, row, pos in cc.iter_rows(root) if pos >= start]


def _projected(monkeypatch):
    """Rows projected (decoded into their facts) from now on."""
    counted = []
    monkeypatch.setattr(mi, "row_meta", lambda row: counted.append(1) or ROW_META(row))
    return counted


def _fill(root):
    return mi.fill_tail(root, lambda: False)


def _stored(root):
    """The stored state and rows, read straight from the index file."""
    with sqlite3.connect(ChronicleStore(root).index_path) as db:
        return ChronicleStore(root).tail_state(), db.execute("SELECT * FROM tail_rows ORDER BY pos").fetchall()


GOLDEN = pathlib.Path(__file__).with_name("fixtures") / "tail_facts_golden.json"


def _facts_of(row):
    return {"meta": json.loads(json.dumps(mi.row_meta(row))), "terminal": mi.terminal_status(row)}


def test_what_is_stored_of_a_row_changes_only_with_its_version():
    """A changed answer under the old number leaves every install its old facts for good: on 25 December the terminal rule
    changed three hours after version 17, and nothing noticed (#6340). ``OURO_TAIL_FACTS_GOLDEN=write`` records new
    answers and new kinds of row; a recorded row's answer it takes only with a raised ``_META_VERSION``."""
    kept = json.loads(GOLDEN.read_text(encoding="utf-8"))
    now = {"version": mi._META_VERSION, "rows": [{**item, **_facts_of(item["row"])} for item in kept["rows"]]}
    changed = [item["name"] for item, was in zip(now["rows"], kept["rows"]) if "meta" in was and item != was]
    assert not changed or now["version"] != kept["version"], f"raise memory_inventory._META_VERSION: {changed}"
    if os.environ.get("OURO_TAIL_FACTS_GOLDEN") == "write":
        GOLDEN.write_text(json.dumps(now, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return
    assert now == kept, "record the new version: OURO_TAIL_FACTS_GOLDEN=write"
    stored = {key for item in kept["rows"] for key in item["meta"]}
    assert set(mi._META_FIELDS) <= stored, "a new field needs a row that has it"


def test_rows_are_projected_once_and_a_reader_projects_only_the_rows_appended_since(tmp_path, monkeypatch):
    shared.world(tmp_path)
    reference = _live(tmp_path)
    projected = _projected(monkeypatch)
    assert mi.rows_after_frontier(tmp_path) == reference and len(projected) == 10  # nothing stored yet: read live
    assert _stored(tmp_path) == (None, []) and mi.tail_owed(tmp_path)  # a reader never fills the history
    assert _fill(tmp_path) == {"state": "done", "items": 10} and not mi.tail_owed(tmp_path)
    projected.clear()
    assert mi.rows_after_frontier(tmp_path) == reference and projected == []
    ds.append(tmp_path, "chat", shared.msg("2026-09-04T00:00:00+00:00", "new", client_message_id="n1"))
    assert mi.rows_after_frontier(tmp_path) == _live(tmp_path) and len(projected) == 1  # the row appended since
    projected.clear()
    assert mi.rows_after_frontier(tmp_path) == _live(tmp_path) and projected == []  # stored by that reader


def test_a_fill_stopped_midway_resumes_at_its_stored_prefix_and_readers_leave_the_rest_to_it(tmp_path, monkeypatch):
    shared.world(tmp_path)
    monkeypatch.setattr(mi, "_FILL_ROWS", 4)
    assert mi.fill_tail(tmp_path, lambda: True) == {"state": "pending", "items": 4}  # stopped after one transaction
    state, rows = _stored(tmp_path)
    assert not state["complete"] and [row[0] for row in rows] == [10, 11, 12, 13] and mi.tail_owed(tmp_path)
    projected = _projected(monkeypatch)
    assert mi.rows_after_frontier(tmp_path) == _live(tmp_path) and len(projected) == 6  # the prefix, then live
    assert _stored(tmp_path) == (state, rows)  # an unfinished fill is the job's: a reader stores nothing
    assert _fill(tmp_path) == {"state": "done", "items": 6} and not mi.tail_owed(tmp_path)
    projected.clear()
    assert mi.rows_after_frontier(tmp_path) == _live(tmp_path) and projected == []


def test_rows_appended_while_the_lock_is_held_appear_and_the_next_reader_stores_them(tmp_path, monkeypatch):
    shared.world(tmp_path)
    _fill(tmp_path)
    ds.append(tmp_path, "chat", shared.msg("2026-09-04T00:00:00+00:00", "new", client_message_id="n1"))
    lock, projected = ChronicleStore(tmp_path).lock_path, _projected(monkeypatch)
    fd = acquire_exclusive_file_lock(lock, timeout_sec=0)  # a publisher holds the publication lock
    try:
        assert mi.rows_after_frontier(tmp_path) == _live(tmp_path) and len(projected) == 1  # one zero-wait try
    finally:
        release_exclusive_file_lock(lock, fd)
    assert mi.rows_after_frontier(tmp_path) == _live(tmp_path) and len(projected) == 2
    assert mi.rows_after_frontier(tmp_path) == _live(tmp_path) and len(projected) == 2


def test_a_replaced_dialogue_store_or_a_moved_frontier_is_never_answered_from_the_stored_facts(tmp_path, monkeypatch):
    shared.world(tmp_path)
    _fill(tmp_path)
    path = ds.path(tmp_path)
    store.close_connections_under(tmp_path)
    shutil.copy2(path, tmp_path / "copy.sqlite")
    os.replace(tmp_path / "copy.sqlite", path)  # a restore: the same rows in a new file
    projected = _projected(monkeypatch)
    assert mi.rows_after_frontier(tmp_path) == _live(tmp_path) and len(projected) == 10 and mi.tail_owed(tmp_path)
    assert _fill(tmp_path)["items"] == 10
    frontier = mi._active_frontier(ChronicleStore(tmp_path))
    assert ChronicleStore(tmp_path).publish([], scan_state={"legacy_frontier": {**frontier, "pos": 15}}).ok
    projected.clear()
    assert [pos for _a, _m, pos in mi.rows_after_frontier(tmp_path)] == list(range(15, 20)) and len(projected) == 5
    assert mi.tail_owed(tmp_path) and _fill(tmp_path)["items"] == 5
    projected.clear()
    assert mi.rows_after_frontier(tmp_path) == _live(tmp_path) and projected == []


def test_a_tail_stored_without_the_door_and_first_row_facts_is_read_live_and_both_are_said(tmp_path, monkeypatch):
    """A command through the API door and a call's later recognition: the compact facts keep what their headings say, no
    more of either, and the recognition stands in the room beside what it corrects, not inside its call's task line. A
    tail an older version stored without them is another source: its rows are read live until the job refills it, so a
    stored silence never reads as "nothing to say"."""
    from ouroboros.dialogue_provenance import memory_row_header, row_author
    from tests._memory_view_context import room_text

    shared.world(tmp_path)
    first = "row:1@2026-09-04T00:01:00+00:00#abcdef012345"
    ds.append(tmp_path, "chat", shared.msg("2026-09-04T00:00:00+00:00", "Run it now.", source="web", client_message_id="door",
                                           client_surface={"channel": "api_command", "ua": "a script"}))
    ds.append(tmp_path, "chat", shared.msg("2026-09-04T00:02:00+00:00", "Send it before Friday.", source="live_call",
                                           client_message_id="call:c1:i1:v2", host_fact={"kind": "call_transcript_revision"},
                                           task_id="live-call", sender_label="voice",
                                           version_of={"address": first, "version": 2}))
    with monkeypatch.context() as old:  # what the version before these facts stored and showed
        old.setattr(mi, "_META_VERSION", 16)
        old.setattr(mi, "row_meta", lambda row: {key: value for key, value in ROW_META(row).items()
                                                 if key not in ("client_surface", "version_of")})
        assert _fill(tmp_path)["state"] == "done"
        assert "Run it now." in room_text(tmp_path) and "API door" not in room_text(tmp_path)
    assert mi.tail_owed(tmp_path)
    for _read in ("live", "refilled"):
        facts = {meta.get("client_message_id"): (address, meta) for address, meta, _pos in mi.rows_after_frontier(tmp_path)}
        assert facts["door"][1]["client_surface"] == {"channel": "api_command"}
        address, meta = facts["call:c1:i1:v2"]
        assert meta["version_of"] == {"address": first}
        assert memory_row_header(address, meta, author=row_author(meta)).endswith(f"; later version of {first}]")
        line = next(line for line in room_text(tmp_path).splitlines() if "Run it now." in line)
        head = re.match(r"\[09-04 00:00; User \[source=web; sent through the API door, sender not recorded\]; (r\d+#\w{4})\] ", line)
        assert head and cc.full_address(tmp_path, head[1]) == cc.format_address(facts["door"][0]), line
        said = next(line for line in room_text(tmp_path).splitlines() if "Send it before Friday." in line)
        assert f"later version of {first}] Send it before Friday." in said, said
        assert _fill(tmp_path)["state"] == "done"
    assert not mi.tail_owed(tmp_path)


def test_a_tail_refilled_without_reply_room_proof_cannot_hide_the_reply_after_return(tmp_path, monkeypatch):
    from ouroboros.chat_references import reference_from_row

    chat = shared.world(tmp_path)["beta"]
    original = ds.append(tmp_path, "chat", shared.msg("2026-09-04T00:00:01Z", "Plant", chat_id=chat, source="web"))
    ref = reference_from_row(original.row, tmp_path)
    assert ref["room_verified"] is True
    ds.append(tmp_path, "chat", shared.msg("2026-09-04T00:00:02Z", "Tomorrow", source="web", reply_to=ref))
    ds.revise_text(tmp_path, "chat", original.seq, "Plant the seeds")
    with monkeypatch.context() as old:  # an older projector revisited the corrected prefix
        old.setattr(mi, "_META_VERSION", 17)
        old.setattr(mi, "_REPLY_FIELDS", tuple(k for k in mi._REPLY_FIELDS if k != "room_verified"))
        assert _fill(tmp_path)["state"] == "done"
        assert "room_verified" not in mi.rows_after_frontier(tmp_path)[-1][1]["reply_to"]
    assert mi.tail_owed(tmp_path)
    for _ in range(2):  # first live read, then the new prefix
        assert mi.open_rows_by_room(tmp_path)[str(chat)][-1][1]["reply_to"]["room_verified"] is True
        assert _fill(tmp_path)["state"] == "done"
    assert not mi.tail_owed(tmp_path)


def test_a_binding_made_after_the_facts_were_stored_moves_their_rows_and_writes_none(tmp_path, monkeypatch):
    from ouroboros.projects_registry import bind_task_to_project

    beta = str(shared.world(tmp_path)["beta"])
    _fill(tmp_path)
    before, projected = _stored(tmp_path), _projected(monkeypatch)
    rooms = mi.open_rows_by_room(tmp_path)
    assert [pos for _a, _m, pos in rooms[beta]] == [14] and {12, 16} <= {pos for _a, _m, pos in rooms["1"]}
    bind_task_to_project(tmp_path, "t2", "beta", origin={"absent": "post_hoc_unresolved"})
    rooms = mi.open_rows_by_room(tmp_path)
    assert [pos for _a, _m, pos in rooms[beta]] == [12, 14, 16] and not {12, 16} & {pos for _a, _m, pos in rooms["1"]}
    assert projected == [] and _stored(tmp_path) == before


def test_outside_a_capture_the_terminal_links_read_only_the_stored_terminal_rows(tmp_path, monkeypatch):
    from ouroboros.chronicle_store import capture

    shared.world(tmp_path)
    _fill(tmp_path)
    with capture(tmp_path):
        whole = mi.terminal_rows(tmp_path)  # a capture's whole tail, read once for every reader
    built, real = [], mi._entry
    monkeypatch.setattr(mi, "_entry", lambda fact: built.append(fact[0]) or real(fact))
    assert mi.terminal_rows(tmp_path) == whole and [pos for _a, _m, pos, _s in whole] == [16]
    assert built == [16]  # the one stored terminal row, not the ten rows after the frontier


def test_a_writer_s_terminal_fallback_checks_the_original_range_without_decoding_unrelated_bodies(tmp_path, monkeypatch):
    from ouroboros.chronicle_store import capture
    from ouroboros.memory_sealing import writer_terminal_rows

    shared.world(tmp_path)
    with monkeypatch.context() as old:
        old.setattr(mi, "_META_VERSION", 15)
        assert _fill(tmp_path)["state"] == "done"
    chronicle = ChronicleStore(tmp_path)
    stale = _stored(tmp_path)
    starts = {("1", "t2"): 12}
    assert [pos for _address, _meta, pos, _status in mi.terminal_rows(tmp_path)] == [16]
    body_reads, row = [], ds._row

    def observed(record):
        found = row(record)
        body_reads.append(found.row.get("task_id"))
        return found

    monkeypatch.setattr(ds, "_row", observed)
    cold = writer_terminal_rows(tmp_path, starts)
    assert list(cold) == list(starts) and [pos for _address, _facts, pos in cold[("1", "t2")]] == [16]
    assert body_reads.count("t2") == 2 and not {"t3", "bound"} & set(body_reads)
    assert _stored(tmp_path) == stale

    def unavailable(*_args, **_kwargs):
        raise ds.StoreMigrating("The original dialogue range is still importing")

    with monkeypatch.context() as failed:
        failed.setattr(ds, "require_imported", unavailable)
        with pytest.raises(ds.StoreMigrating, match="original dialogue range"):
            writer_terminal_rows(tmp_path, starts)
    assert _fill(tmp_path)["state"] == "done"
    with capture(tmp_path, tail="terminal", read_only=True, view_plan=mi.ViewReadPlan(mi._META_VERSION)):
        assert writer_terminal_rows(tmp_path, starts) == cold
        assert writer_terminal_rows(tmp_path, {("1", "t2"): 16}) == {}
    assert chronicle.tail_state()["source"]["meta"] == mi._META_VERSION


@pytest.mark.parametrize("writers", ["dense", "legacy_ids"])
def test_a_cold_writer_lookup_scans_live_rows_when_probes_cannot_cover_its_writers(tmp_path, monkeypatch, writers):
    from ouroboros.chronicle_store import capture
    from ouroboros.memory_sealing import writer_terminal_rows

    shared.world(tmp_path)
    with monkeypatch.context() as old:
        old.setattr(mi, "_META_VERSION", 15)
        assert _fill(tmp_path)["state"] == "done"
    starts = {("1", "t2"): 12}
    if writers == "dense":  # 201 ordinary writers: the set is too large for a sparse probe, even with no legacy IDs
        starts.update({("1", f"other-{index}"): 12 for index in range(200)})
    else:
        for task in (["legacy"], {"legacy": 1}):
            assert ds.facts({"task_id": task})["task_id"] is None
            ds.append(tmp_path, "chat", shared.msg("2026-09-04T00:00:00+00:00", "Legacy finish", direction="system",
                                                   type="task_summary", task_id=task, status="completed"))
            starts["1", str(task)] = 12
    expected = {("1", str(row["task_id"])): [(address, {"type": "task_summary", "status": "completed"}, pos)]
                for address, row, pos in cc.iter_rows(tmp_path) if row.get("type") == "task_summary"
                and ("1", str(row["task_id"])) in starts and pos > 12}
    assert len(expected) == (1 if writers == "dense" else 3) and expected["1", "t2"][0][2] == 16
    stale = _stored(tmp_path)
    with capture(tmp_path, tail="terminal", read_only=True, view_plan=mi.tail_read_plan()):
        mi.membership_facts(tmp_path)  # the room's independent source lookup may legitimately use other probes
        monkeypatch.setattr(ds, "iter_probes", lambda *_a, **_k: pytest.fail("writer fallback must not use the sparse probe"))
        assert writer_terminal_rows(tmp_path, starts) == expected
    assert _stored(tmp_path) == stale


def test_a_view_skips_incompatible_tail_sql_without_narrowing_an_outer_explicit_capture(tmp_path, monkeypatch):
    from ouroboros import chronicle_store as cs, memory_view as mv

    shared.world(tmp_path)
    with monkeypatch.context() as old:
        old.setattr(mi, "_META_VERSION", 15)
        assert _fill(tmp_path)["state"] == "done"
    chronicle = ChronicleStore(tmp_path)
    source = chronicle.tail_state()["source"]
    calls, read = [], cs._tail_rows

    def recorded(*args, **kwargs):
        calls.append(1)
        return read(*args, **kwargs)

    monkeypatch.setattr(cs, "_tail_rows", recorded)
    task = {"id": "reader", "chat_id": 1}
    spec = mv.view_spec_for_task(task, tmp_path)
    view = mv.capture_memory_view(tmp_path, task, spec)
    assert view.active and view.store_status.get("tail_facts") == "filling" and not calls
    with cs.capture(tmp_path, read_only=True):
        v15 = chronicle.tail_facts(source)
        assert v15[0]["source"] == source and len(v15[1]) == 10
        assert mv.capture_memory_view(tmp_path, task, spec) == view
        assert chronicle.tail_facts(source) == v15 and calls == [1]


def test_a_chunk_of_tail_facts_is_stored_in_one_statement(tmp_path, monkeypatch):
    chronicle = ChronicleStore(tmp_path)
    assert chronicle.publish([], scan_state={"probe": 1}).ok
    rows = [[n, 100 + n, f"{n:064x}", ["gen", n] if n % 2 else None,
             {"chat_id": 1, "text_chars": n, "source_keys": [[1, "", "t", "h"]]}, "" if n % 3 == 0 else None]
            for n in range(500)]
    traced, real = [], sqlite3.connect

    def connect(*args, **kwargs):
        db = real(*args, **kwargs)
        db.set_trace_callback(traced.append)
        return db

    monkeypatch.setattr(sqlite3, "connect", connect)
    state = {"source": {"store": [1, 2], "frontier": 0}, "upper": 700, "anchor": [599, rows[-1][2]], "complete": True}
    assert chronicle.extend_tail(None, rows, state, replace=True)
    assert len([sql for sql in traced if "INTO tail_rows" in sql]) == 1  # 500 rows, one execution (one step)
    monkeypatch.undo()
    assert chronicle.tail_facts(state["source"]) == (state, rows)


def test_a_tail_writer_holding_a_stale_state_stores_nothing(tmp_path):
    chronicle = ChronicleStore(tmp_path)
    assert chronicle.publish([], scan_state={"probe": 1}).ok
    source = {"store": [1, 2], "frontier": 0}
    first, rows = {"source": source, "upper": 10, "anchor": [5, "a"], "complete": True}, [[0, 5, "a", None, {"chat_id": 1}, None]]
    assert chronicle.extend_tail(None, rows, first, replace=True)
    assert not chronicle.extend_tail(None, rows, first, replace=True)  # another writer stored first
    second, more = {**first, "upper": 20, "anchor": [15, "b"]}, [[1, 15, "b", ["g", 3], {"chat_id": 2}, ""]]
    assert chronicle.extend_tail(first, more, second)
    assert not chronicle.extend_tail(first, more, second)  # the same gap twice: stored once
    assert chronicle.tail_facts(source) == (second, rows + more) and chronicle.tail_facts({**source, "frontier": 1}) is None


def test_seals_rejections_and_a_row_in_two_rooms_change_the_open_rows_and_never_the_stored_facts(tmp_path):
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.projects_registry import bind_task_to_project

    beta = str(shared.world(tmp_path)["beta"])
    words, ts = "Start beta's second piece", "2026-09-04T00:00:00+00:00"
    ds.append(tmp_path, "chat", shared.msg(ts, words, client_message_id="origin-b"))  # the owner's words, in Main
    ref = build_owner_message_ref(chat_id=1, client_message_id="origin-b", ts=ts, text=words)
    bind_task_to_project(tmp_path, "tb2", "beta", origin={"ref": ref, "text": words})  # ...that started work in beta
    _fill(tmp_path)
    before, chronicle = _stored(tmp_path), ChronicleStore(tmp_path)
    origin = next(entry for entry in mi.open_rows_by_room(tmp_path)[beta] if entry[1].get("client_message_id") == "origin-b")

    def open_in(room):
        return {entry[0]["row_sha256"] for entry in mi.open_rows_by_room(tmp_path).get(room, ())}

    sha = origin[0]["row_sha256"]
    assert sha in open_in(beta) and sha in open_in("1")  # one row, two rooms
    draft = chronicle.publish_page(room_id=beta, text="sealed in beta", author=LIGHT,
                                   covers={"rows": [sha], "stream_span": [origin[2], origin[2]]}).record["id"]
    assert sha not in open_in(beta) and sha in open_in("1")  # a seal acts in its own room only
    assert chronicle.decide(draft, False, shared.MIND, "not this").ok
    assert sha in open_in(beta)  # a rejected draft stops acting
    candidate = chronicle.publish_page(room_id=beta, text="for the mind", author=LIGHT, metadata={"candidate": True},
                                       covers={"rows": [sha], "stream_span": [origin[2], origin[2]]}).record["id"]
    assert sha in open_in(beta) and chronicle.decide(candidate, True, shared.MIND, "adopted").ok and sha not in open_in(beta)
    assert _stored(tmp_path) == before


def test_a_stored_prefix_whose_last_row_no_longer_answers_is_read_live(tmp_path, monkeypatch):
    shared.world(tmp_path)
    _fill(tmp_path)
    anchor = ChronicleStore(tmp_path).tail_state()["anchor"]
    with independent_writer(ds.path(tmp_path)) as db:  # the file keeps its identity, its last stored row does not
        body = json.loads(db.execute("SELECT body FROM dialogue WHERE stream='chat' AND seq=?", (anchor[0],)).fetchone()[0])
        db.execute("UPDATE dialogue SET body=? WHERE stream='chat' AND seq=?",
                   (json.dumps({**body, "text": "another history"}), anchor[0]))
    projected = _projected(monkeypatch)
    assert mi.rows_after_frontier(tmp_path) == _live(tmp_path) and len(projected) == 10 and mi.tail_owed(tmp_path)


def test_a_stored_prefix_whose_last_row_is_gone_is_read_live(tmp_path, monkeypatch):
    shared.world(tmp_path)
    _fill(tmp_path)
    store = ChronicleStore(tmp_path)
    state = store.tail_state()
    assert store.extend_tail(state, [], {**state, "anchor": [state["upper"] + 5, "f" * 64]})  # no row is there
    projected = _projected(monkeypatch)
    assert mi.rows_after_frontier(tmp_path) == _live(tmp_path) and len(projected) == 10


def test_the_rows_after_a_stored_prefix_are_projected_as_they_are_read(tmp_path, monkeypatch):
    """A reader holds no list of the rows it reads live: after the stored prefix's last row read again and the stored
    facts, each is read, projected and entered before the next is read. Reading them all first held every row's whole
    body at once. A passive capture that finds rows past a complete prefix reads them the same way, whether it keeps
    every row or the terminal ones alone, and never tries to store them."""
    from ouroboros.chronicle_store import capture

    shared.world(tmp_path)
    monkeypatch.setattr(mi, "_FILL_ROWS", 4)
    assert mi.fill_tail(tmp_path, lambda: True) == {"state": "pending", "items": 4}
    steps, stream, entry = [], cc.iter_stream, mi._entry

    def reading(*args, **kwargs):
        for read in stream(*args, **kwargs):
            steps.append("read")
            yield read

    monkeypatch.setattr(cc, "iter_stream", reading)
    monkeypatch.setattr(mi, "row_meta", lambda row: steps.append("projected") or ROW_META(row))
    monkeypatch.setattr(mi, "_entry", lambda fact: steps.append(fact[0]) or entry(fact))
    assert mi.rows_after_frontier(tmp_path) == _live(tmp_path)
    assert steps == ["read", *range(10, 14), *(step for pos in range(14, 20) for step in ("read", "projected", pos))]
    assert _fill(tmp_path) == {"state": "done", "items": 6}
    finish = {"direction": "system", "type": "task_summary", "task_id": "t9", "status": "completed"}
    for n, extra in enumerate(({}, finish, {})):  # positions 20, 21 (terminal) and 22, past the complete prefix
        ds.append(tmp_path, "chat", shared.msg(f"2026-09-04T00:0{n}:00+00:00", f"late {n}", **extra))
    monkeypatch.setattr(ChronicleStore, "extend_tail", lambda *_args, **_kwargs: steps.append("stored"))
    steps.clear()
    with capture(tmp_path, read_only=True):
        assert mi.rows_after_frontier(tmp_path) == _live(tmp_path)
    assert steps == ["read", *range(10, 20), *(step for pos in (20, 21, 22) for step in ("read", "projected", pos))]
    steps.clear()
    with capture(tmp_path, tail="terminal", read_only=True):
        assert [pos for _address, _meta, pos, _status in mi.terminal_rows(tmp_path)] == [16, 21]
    assert steps == ["read", 16, "read", "projected", "read", "projected", 21, "read", "projected"]


def test_after_the_index_is_lost_a_view_reads_live_until_the_job_refills_it(tmp_path, monkeypatch):
    from ouroboros import memory_view as mv

    shared.world(tmp_path)
    task = {"id": "turn0001", "chat_id": 1, "_is_direct_chat": True}
    spec = mv.view_spec_for_task(task, tmp_path)
    assert maintenance.run_job(tmp_path, "memory_tail")["state"] == "done"
    stored = mv.capture_memory_view(tmp_path, task, spec)
    ChronicleStore(tmp_path).index_path.unlink()
    projected = _projected(monkeypatch)
    live = mv.capture_memory_view(tmp_path, task, spec)
    assert live.store_status == {"state": "active", "tail_facts": "filling"} and len(projected) == 10
    assert dataclasses.replace(live, store_status=stored.store_status) == stored and _stored(tmp_path)[1] == []
    assert "memory_tail" in maintenance.due(tmp_path) and maintenance.run_job(tmp_path, "memory_tail")["state"] == "done"
    projected.clear()
    assert mv.capture_memory_view(tmp_path, task, spec) == stored and projected == []
    assert "memory_tail" not in maintenance.due(tmp_path)


@pytest.mark.parametrize("heads", [False, True], ids=["full", "heads"])
def test_each_focus_holds_in_its_one_capture_the_stored_rows_its_view_shows(tmp_path, monkeypatch, heads):
    """A view with live rooms holds every stored row (their open rows); one without them, the terminal rows its
    pages link (presence, a child, a nanny's own room): the view it would read holding every row, with the
    index entered twice (activation and the capture), never again to widen the snapshot. On the two-pass path,
    a head counts at its original position; whole facts needed later have their own proof read."""
    from ouroboros import chronicle_store, memory_view as mv
    from ouroboros.chronicle_heads import HeadPage
    from ouroboros.platform_layer import kernel_file_locks_enforced

    rooms = shared.world(tmp_path)
    if heads and not kernel_file_locks_enforced(ChronicleStore(tmp_path).lock_path):
        pytest.skip("two-pass capture requires enforced kernel locks")
    assert _fill(tmp_path)["state"] == "done"
    writer = {"kind": "mind", "task_id": "t2", "focus": {"role": "root", "task_id": "t2"}}
    sealed = next(address for address, _meta, pos in mi.open_room_rows(tmp_path, "1") if pos == 11)
    page = ChronicleStore(tmp_path).publish_page(room_id="1", text="t2's page", author=writer,
                                                 covers={"rows": [sealed["row_sha256"]], "stream_span": [11, 11]})
    assert page.ok, page  # its writer's later terminal row (16) stands under it
    held, init = [], chronicle_store._Snapshot.__init__

    def observe(self, texts, scope, *memo, **kwargs):
        init(self, texts, scope, *memo, **kwargs)
        held.append((scope, self.tail_pages))

    monkeypatch.setattr(chronicle_store._Snapshot, "__init__", observe)
    entered, index = [], ChronicleStore._index
    monkeypatch.setattr(ChronicleStore, "_index", lambda self: entered.append(1) or index(self))
    task, scoped = {"id": "turn0001", "chat_id": 1}, mv.capture
    for role, room, scope in (("integrator", "1", "all"), ("presence", "1", "all"),  # every integrating focus: all
                              ("child", str(rooms["alpha"]), "terminal"), ("nanny", "1", "terminal")):
        spec = dataclasses.replace(mv.ROLE_DEFAULTS[role], room_id=room)
        monkeypatch.setattr(mv, "capture", scoped)
        held.clear()
        entered.clear()
        view = mv.capture_memory_view(tmp_path, task, spec, heads=heads)
        assert len(held) == 1 and len(entered) == 2, role
        [(held_scope, pages)] = held
        assert held_scope == scope and pages, role
        assert all(isinstance(page, HeadPage) == (heads and scope == "all") for page in pages), role
        positions = [row[0] for page in pages for row in page.facts()]
        assert positions == (list(range(10, 20)) if scope == "all" else [16]), role
        monkeypatch.setattr(mv, "capture", lambda root, **_kwargs: chronicle_store.capture(root, tail="all"))
        assert mv.capture_memory_view(tmp_path, task, spec) == view, role
        assert any(entry.get("terminal_links") for entry in [*view.story, *(view.room or {}).get("under_parts", ())]
                   ) or not spec.story, role


def test_a_child_needs_another_rooms_legacy_seals_but_not_all_seals(tmp_path, monkeypatch):
    from ouroboros import chronicle_store as cs, memory_view as mv

    rooms = shared.world(tmp_path)
    alpha, beta = str(rooms["alpha"]), str(rooms["beta"])
    store = ChronicleStore(tmp_path)
    tail = {pos: address["row_sha256"] for address, _row, pos in cc.iter_rows(tmp_path)}
    assert store.publish_page(room_id=beta, text="Beta's prior words", author=shared.MIND,
                              covers={"rows": [tail[8], tail[9]], "stream_span": [8, 9]}).ok
    assert store.publish_page(room_id="456", text="Another room's page", author=shared.MIND,
                              covers={"rows": ["f" * 64], "stream_span": [11, 11]}).ok
    assert _fill(tmp_path)["state"] == "done"
    task = {"id": "child", "chat_id": int(alpha)}
    spec = dataclasses.replace(mv.ROLE_DEFAULTS["child"], room_id=alpha)
    with cs.capture(tmp_path, **mi.view_capture_args(spec)):
        assert store._pinned().page_rows.get(beta) == {tail[8], tail[9]}
        assert "456" not in store._pinned().page_rows
        units = mi.legacy_units(store, tmp_path)
        assert any(unit.room_id == beta and unit.rows == 2 and unit.folded for unit in units)
        scoped = mv.capture_memory_view(tmp_path, task, spec)
    monkeypatch.setattr(mi, "_UNITS", {})
    monkeypatch.setattr(mv, "_STORIES", copy.copy(mv._STORIES))
    mv._STORIES.clear()
    with cs.capture(tmp_path):
        assert store._pinned().page_rows.get("456") == {"f" * 64}
        assert mv.capture_memory_view(tmp_path, task, spec) == scoped


def test_a_writer_s_terminal_lookup_after_a_complete_fill_stores_the_whole_suffix(tmp_path, monkeypatch):
    """Publishing only a page writer's terminal row would hide the preceding owner message from later views."""
    from ouroboros import chronicle_store as cs, memory_view as mv
    from ouroboros.memory_sealing import writer_terminal_rows

    rooms = shared.world(tmp_path)
    assert _fill(tmp_path)["state"] == "done"
    ds.append(tmp_path, "chat", shared.msg("2026-09-04T00:00:00+00:00", "Written after the fill", client_message_id="owner-late"))
    ds.append(tmp_path, "chat", shared.msg("2026-09-04T00:00:01+00:00", "", direction="system", type="task_summary",
                                          task_id="t2", status="completed"))
    task, starts = {"id": "turn0001", "chat_id": 1}, {("1", "t2"): 12}
    specs = (mv.view_spec_for_task(task, tmp_path), dataclasses.replace(mv.ROLE_DEFAULTS["child"], room_id=str(rooms["alpha"])))
    read, open_rows = [], mi.open_rows_by_room

    def noticing(root, *args, **kwargs):  # Main's own read of the open rows, as each integrating view makes it
        read.append(open_rows(root, *args, **kwargs))
        return read[-1]

    monkeypatch.setattr(mi, "open_rows_by_room", noticing)

    def views():
        return [(mv.snapshot_json(view), mv.render_story(view), mv.render_room(view)) for spec in specs
                for view in (mv.capture_memory_view(tmp_path, task, spec),)]

    with monkeypatch.context() as live:  # the same rows read live, by a reader that stores nothing
        live.setattr(ChronicleStore, "extend_tail", lambda *_args, **_kwargs: False)
        expected = views()

    assert [pos for _address, _facts, pos in writer_terminal_rows(tmp_path, starts)[("1", "t2")]] == [16, 21]
    state, rows = _stored(tmp_path)
    assert state["complete"] and state["upper"] == ds.stream_end(tmp_path, "chat")
    assert [row[0] for row in rows][-2:] == [20, 21] and json.loads(rows[-2][4])["client_message_id"] == "owner-late"
    projected = _projected(monkeypatch)
    assert mv.capture_memory_view(tmp_path, task, specs[0]).active and projected == []  # read from the stored facts
    assert views() == expected and mi.rows_after_frontier(tmp_path) == _live(tmp_path)

    def held(by_room):
        return [(address["row_sha256"], pos) for entries in by_room.values() for address, _meta, pos in entries]

    assert held(read[-1]) == held(read[0])  # Main's open rows read from the stored facts and read live
    assert (20, "owner-late") in [(pos, meta.get("client_message_id")) for _a, meta, pos in read[-1]["1"]]
    stored = _stored(tmp_path)
    assert writer_terminal_rows(tmp_path, {("1", '["a"]'): 0, ("1", "{}"): 0}) == {} and _stored(tmp_path) == stored
    steady = writer_terminal_rows(tmp_path, starts)
    with pytest.raises(ds.StoreMigrating), monkeypatch.context() as unimported:
        unimported.setattr(ds, "require_imported", lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ds.StoreMigrating("The original dialogue range is still importing")))
        writer_terminal_rows(tmp_path, starts)
    with cs.capture(tmp_path, tail="terminal", read_only=True, view_plan=mi.ViewReadPlan(mi._META_VERSION)):
        # Isolate this check from the writer's independent room-membership probes.
        with monkeypatch.context() as no_probe:
            no_probe.setattr(ds, "iter_probes", lambda *_a, **_k: pytest.fail("probe past a complete tail"))
            assert [row[2] for row in mi.terminal_rows(tmp_path, tasks={"t2"}, after_pos=12)] == [16, 21]
        assert writer_terminal_rows(tmp_path, starts) == steady
        assert _stored(tmp_path) == stored


def test_a_planned_capture_reads_from_the_index_what_its_plan_did_not_hold(tmp_path, monkeypatch):
    """A role's own capture holds its room's seals, the exact legacy rooms' seals and the tail facts of one metadata
    version. Asked for more, it reads the index as a reader outside a capture does: the facts of another version and
    the seals of a room its plan left out. An empty held answer there would read a stored prefix as no rows, show a
    room's sealed words as open and unfold its legacy section in the verdicts every later caller reuses."""
    from ouroboros import chronicle_store as cs, memory_view as mv

    rooms = shared.world(tmp_path)
    alpha, beta = str(rooms["alpha"]), str(rooms["beta"])
    store = ChronicleStore(tmp_path)
    tail = {pos: address["row_sha256"] for address, _row, pos in cc.iter_rows(tmp_path)}
    for room_id, rows, span in ((beta, [tail[8], tail[9]], [8, 9]), (beta, [tail[14]], [14, 14]),
                                ("456", ["f" * 64], [11, 11])):
        assert store.publish_page(room_id=room_id, text="Sealed words", author=shared.MIND,
                                  covers={"rows": rows, "stream_span": span}).ok
    ds.append(tmp_path, "chat", shared.msg("2026-09-04T00:00:00+00:00", "beta's open word", chat_id=rooms["beta"],
                                          client_message_id="b-late"))
    in_beta = {pos: address["row_sha256"] for address, _row, pos in cc.iter_room_rows(tmp_path, beta)}
    assert sorted(in_beta) == [8, 9, 14, 20]
    with monkeypatch.context() as old:
        old.setattr(mi, "_META_VERSION", 15)
        assert _fill(tmp_path)["state"] == "done"
    earlier = store.tail_state()["source"]  # the facts as an earlier body stored them

    def unit_facts():
        return [(unit.room_id, unit.rows, unit.folded) for unit in mi.legacy_units(store, tmp_path)]

    with cs.capture(tmp_path, read_only=True):
        whole, sealed, units = store.tail_facts(earlier), store.sealed_row_refs(beta), unit_facts()
    assert len(whole[1]) == 11 and sealed == {tail[8], tail[9], tail[14]} and (beta, 2, True) in units
    for scope in ("all", "terminal"):
        with cs.capture(tmp_path, tail=scope, view_plan=mi.ViewReadPlan(mi._META_VERSION), read_only=True):
            assert store.tail_facts(earlier) == whole
            assert store.tail_facts(earlier, terminal_only=True) == (whole[0], [row for row in whole[1] if row[5] is not None])
    bare = dataclasses.replace(mv.ROLE_DEFAULTS["child"], room_id=alpha, story=False, room_page=False)
    plan = mi.view_capture_args(bare)["view_plan"]
    assert (plan.tail_version, plan.seal_room, plan.legacy_seals) == (mi._META_VERSION, alpha, False)
    assert mi.view_capture_args(mv.ROLE_DEFAULTS["child"])["view_plan"].seal_room != "None"  # a room-less plan
    monkeypatch.setattr(mi, "_UNITS", {})  # the verdicts are derived inside the capture, not remembered from outside it
    with cs.capture(tmp_path, **mi.view_capture_args(bare)):
        held = store._pinned()
        assert held.memo["view_tail"] and not {beta, "456"} & set(held.page_rows)
        assert store.sealed_row_refs(beta) == sealed and store.sealed_row_refs("456") == {"f" * 64}
        assert store.tail_facts(earlier) == whole and store.tail_fact_pages(earlier) is not None
        assert [(address["row_sha256"], pos) for address, _meta, pos in mi.open_room_rows(tmp_path, beta)] == [(in_beta[20], 20)]
        assert unit_facts() == units
    assert unit_facts() == units
    assert maintenance.run_job(tmp_path, "memory_tail")["state"] == "done" and not mi.tail_owed(tmp_path)
    current = store.tail_state()["source"]
    with cs.capture(tmp_path):
        refilled = (store.tail_facts(current), store.tail_facts(current, terminal_only=True))
    for spec in (bare, dataclasses.replace(mv.ROLE_DEFAULTS["child"], room_id=alpha)):
        with cs.capture(tmp_path, **mi.view_capture_args(spec)):
            assert (store.tail_facts(current), store.tail_facts(current, terminal_only=True)) == refilled
            assert store.sealed_row_refs("456") == {"f" * 64}


def test_a_late_import_keeps_terminal_links_in_dialogue_order_across_refill(tmp_path, monkeypatch):
    """A resumed import inverts ordinals. Terminal links follow dialogue order; eligibility follows ordinals."""
    import re

    from ouroboros import chronicle_store as cs, dialogue_import as di, memory_sealing
    from ouroboros.memory_sealing import writer_terminal_rows
    from tests import _dialogue

    def finish(minute, text):
        return shared.msg(f"2026-11-29T00:0{minute}:00Z", text, direction="system", type="task_summary",
                          task_id="w1", status="completed")

    def interrupted(*_args):
        raise SystemExit("interrupted")

    _dialogue.confirm_first_use(tmp_path)
    di.cutover(tmp_path)
    ds.append(tmp_path, "chat", shared.msg("2026-11-29T00:01:00Z", "stored before the downgrade", direction="out"))
    di.export_for_older_body(tmp_path)
    _dialogue.seed(tmp_path, live={"chat": [finish(2, "taken by the older body")]})
    with monkeypatch.context() as stopped:
        stopped.setattr(di, "import_segment", interrupted)
        with pytest.raises(SystemExit):
            di.cutover(tmp_path)
    store.close_connections()
    ds.append(tmp_path, "chat", shared.msg("2026-11-29T00:03:00Z", "stored before the import resumed", direction="out"))
    ds.append(tmp_path, "chat", finish(4, "a terminal row stored before the import resumed"))
    ds.append(tmp_path, "chat", {"chat_id": 1, "direction": "in", "text": "a row without a time"})
    di.cutover(tmp_path)
    chronicle = ChronicleStore(tmp_path)
    assert chronicle.ensure_activated()["kind"] == "activation"  # no legacy memory: every row lies after the frontier
    assert chronicle.publish([], scan_state={"legacy_frontier": {"status": "exact", "pos": 0}}).ok
    writer = {**shared.MIND, "task_id": "w1", "focus": {**shared.MIND["focus"], "task_id": "w1"}}
    page = chronicle.publish_page(room_id="1", text="w1's page", author=writer,
                                  covers={"rows": [cc.source_row_id(next(cc.iter_rows(tmp_path))[1])], "stream_span": [0, 0]})
    assert page.ok, page

    def later(after):
        return [pos for _address, _facts, pos in writer_terminal_rows(tmp_path, {("1", "w1"): after}).get(("1", "w1"), ())]

    def check():
        rows = list(cc.iter_rows(tmp_path))  # the reader's answer: by coordinate, positions out of order
        positions = [pos for _address, _row, pos in rows]
        wanted = [pos for _address, row, pos in rows if row.get("task_id") == "w1"]
        assert positions != sorted(positions) and wanted != sorted(wanted)
        assert [pos for _address, meta, pos, _status in mi.terminal_rows(tmp_path) if meta.get("task_id") == "w1"] == wanted
        assert later(0) == wanted and later(wanted[0]) == [pos for pos in wanted if pos > wanted[0]]
        assert [pos for _address, _meta, pos in mi.rows_after_frontier(tmp_path)] == positions  # the untimed row too
        line, = memory_sealing.terminal_links(tmp_path, chronicle.get(page.record["id"]))
        match = re.search(r"memory_read\(room_id='1', rows=true, from='([^']+)', to='([^']+)'\)", line)
        assert match is not None, line
        first, last = match.groups()
        delivered = list(cc.iter_room_rows(tmp_path, "1", from_addr=first, to_addr=last))
        assert [pos for _address, row, pos in delivered if row.get("task_id") == "w1"] == wanted
        assert [cc.format_address(delivered[i][0]) for i in (0, -1)] == [first, last]

    assert mi.tail_owed(tmp_path)
    check()  # read live
    monkeypatch.setattr(mi, "_FILL_ROWS", 2)
    monkeypatch.setattr(cs, "_TAIL_PAGE", 2)
    assert mi.fill_tail(tmp_path, lambda: True) == {"state": "pending", "items": 2}
    check()  # a stored prefix, the rows past it read live
    assert _fill(tmp_path)["state"] == "done"
    check()  # from the filled index
    ds.append(tmp_path, "chat", finish(6, "a terminal row written after the fill"))
    ds.append(tmp_path, "chat", shared.msg("2026-11-29T00:07:00Z", "written after the fill"))
    check()  # the first reader fills the index again
    assert _stored(tmp_path)[0]["upper"] == ds.stream_end(tmp_path, "chat")


def test_a_refill_at_a_covered_eof_keeps_imports_on_both_sides_of_ordinal_bounds(tmp_path, monkeypatch):
    from ouroboros import chronicle_store as cs, dialogue_import as di, memory_sealing
    from tests import _dialogue
    from tests.test_chronicle_import import _world

    def finish(second, text):
        return shared.msg(f"2026-11-29T00:00:{second:02d}Z", text, direction="system", type="task_summary",
                          task_id="w1", status="completed")

    def interrupted(*_args):
        raise SystemExit("interrupted")

    _dialogue.confirm_first_use(tmp_path)
    _world(tmp_path, live=1)  # the real legacy cursor covers all five existing positions
    chronicle = ChronicleStore(tmp_path)
    assert chronicle.ensure_activated()["kind"] == "activation"
    frontier = mi._active_frontier(chronicle)
    last = list(cc.iter_rows(tmp_path))[-1]
    assert frontier["pos"] == last[2] + 1 == 5 and cc.stream_position_of(tmp_path, frontier["last_covered"]) == 4
    writer = {**shared.MIND, "task_id": "w1", "focus": {**shared.MIND["focus"], "task_id": "w1"}}
    page = chronicle.publish_page(room_id="1", text="The old last word", author=writer,
                                  covers={"rows": [last[0]["row_sha256"]], "stream_span": [4, 4]})
    assert page.ok, page
    with monkeypatch.context() as old:
        old.setattr(mi, "_META_VERSION", 15)
        assert _fill(tmp_path) == {"state": "done", "items": 0}
    old_index = _stored(tmp_path)
    assert old_index[0]["complete"] and old_index[0]["anchor"] is None and not old_index[1]

    di.export_for_older_body(tmp_path)
    _dialogue.seed(tmp_path, live={"chat": [finish(1, "written by the older body"),
                                           shared.msg("2026-11-29T00:00:02Z", "another old-body row")]})
    with monkeypatch.context() as stopped:
        stopped.setattr(di, "import_segment", interrupted)
        with pytest.raises(SystemExit):
            di.cutover(tmp_path)
    store.close_connections()
    ds.append(tmp_path, "chat", finish(3, "later coordinate, earlier ordinal"))
    ds.append(tmp_path, "chat", shared.msg("2026-11-29T00:00:04Z", "a newer live row"))
    assert _fill(tmp_path)["state"] == "pending" and _stored(tmp_path) == old_index
    di.cutover(tmp_path)

    def check():
        whole = list(cc.iter_room_rows(tmp_path, "1"))
        # The unbounded reader is the oracle; reading the same coordinate window would repeat a boundary bug.
        want = [(address, ROW_META(row), pos) for address, row, pos in whole if pos >= 5]
        assert [pos for _address, _row, pos in whole][:9] == [0, 1, 2, 3, 4, 7, 8, 5, 6]
        assert mi.rows_after_frontier(tmp_path) == want
        assert mi.open_candidate_rows(tmp_path, "1", whole) == [entry for entry in whole if entry[2] >= 5]
        assert [cc.stream_position_of(tmp_path, a) for a, _meta, _pos in want] == [pos for _a, _meta, pos in want]
        scoped = mi.open_room_rows(tmp_path, "1")
        assert mi.open_rows_by_room(tmp_path)["1"] == scoped
        assert [meta.get("_reader_rank", pos) for _a, meta, pos in scoped] == sorted(e[2] for e in want)
        assert [(a, {key: value for key, value in meta.items() if key != "_reader_rank"}, pos)
                for a, meta, pos in scoped] == want
        for span in ((0, 7), (5, 7), (6, 8), (7, 9), (5, 5)):
            expected = [entry for entry in whole if span[0] <= entry[2] < span[1]]
            assert mi._span_rows(tmp_path, (span,))[span] == [(a, ROW_META(row), pos) for a, row, pos in expected]
            segments = list(mi.open_segments(tmp_path, chronicle, "1", pos_range=span))
            opened = [entry for segment in segments for entry in segment.rows]
            assert opened == [(a, ROW_META(row), pos) for a, row, pos in expected if pos != last[2]]
            if span == (6, 8):
                assert [[pos for _a, _meta, pos in segment.rows] for segment in segments] == [[7], [6]]
        for after in (4, 5, 7):
            terminal = memory_sealing.writer_terminal_rows(tmp_path, {("1", "w1"): after}).get(("1", "w1"), ())
            assert [(address, pos) for address, _facts, pos in terminal] == [
                (address, pos) for address, row, pos in whole if pos >= 5 and pos > after and row.get("task_id") == "w1"]

    check()  # the incompatible v15 projection cannot hide the earlier-coordinate import
    assert _stored(tmp_path) == old_index
    monkeypatch.setattr(mi, "_FILL_ROWS", 2)
    monkeypatch.setattr(cs, "_TAIL_PAGE", 2)
    assert mi.fill_tail(tmp_path, lambda: True) == {"state": "pending", "items": 2}
    check()  # a coordinate prefix whose greatest ordinal is beyond the next live row
    assert _fill(tmp_path) == {"state": "done", "items": 2}
    check()
    assert [row[0] for row in _stored(tmp_path)[1]] == [5, 6, 7, 8]
    ds.append(tmp_path, "chat", finish(5, "appended beyond the refilled prefix"))
    check()


def test_the_last_row_decides_whether_mixed_sealed_history_is_needed(tmp_path, monkeypatch):
    shared.world(tmp_path)
    chronicle, chat = ChronicleStore(tmp_path), 456

    def add(n, **extra):
        row = shared.msg(f"2026-09-04T00:00:0{n}+00:00", f"copied {n}", chat_id=chat, **extra)
        ds.append(tmp_path, "chat", row)
        return cc.source_row_id(row)

    ordinary = add(0, direction="system", type="project_notice")  # stays only in chat 456
    place = add(1, source="presence:fixture")
    sealed_shas = [ordinary, place]
    assert chronicle.publish_page(room_id=str(chat), text="Both rows", author=shared.MIND,
                                  covers={"rows": sealed_shas, "stream_span": [20, 21]}).ok
    assert _fill(tmp_path)["state"] == "done"
    chosen, entered = {}, mi._entry
    built = []
    monkeypatch.setattr(mi, "_entry", lambda fact: built.append(fact[2]) or entered(fact))

    def check(expected):
        chosen.clear()
        built.clear()
        mi.open_rows_by_room(tmp_path, sealed=chosen)
        assert [address["row_sha256"] for address, _meta, _pos in chosen.get(str(chat), ())] == expected
        assert [sha for sha in built if sha in sealed_shas] == expected

    check(sealed_shas)  # a place's history includes the earlier ordinary row, in append order
    add(2, direction="system", type="project_notice")
    check([])  # a non-place's sealed rows get no addresses, even the earlier place row
    add(3, source="presence:fixture")
    check(sealed_shas)


def test_a_place_arrival_whose_source_pointer_lands_after_it_was_stored_reads_as_live(tmp_path):
    from ouroboros.place_arrivals import SourceProjection

    shared.world(tmp_path)
    arrival = ds.append(tmp_path, "chat", shared.msg("2026-09-04T00:00:00+00:00", "a guest wrote", chat_id=4242,
                                                     type="place_arrival", place_id="p1"))
    _fill(tmp_path)
    with independent_writer(ds.path(tmp_path)) as db:  # the intake points at the place's context after the append
        db.execute("UPDATE dialogue SET dispatch_input=? WHERE stream='chat' AND seq=?",
                   (json.dumps({"place_context_source_ref": {"kind": "place_context", "id": "c1"}}), arrival.seq))
    assert isinstance(ds.row_at(tmp_path, "chat", arrival.seq).row, SourceProjection)
    assert mi.rows_after_frontier(tmp_path) == _live(tmp_path)


def test_a_view_captured_inside_a_capture_of_the_whole_tail_leaves_the_tail_it_read_through_an_append(tmp_path,
                                                                                                     monkeypatch):
    """A capture holding every stored tail fact (``tail="all"``) stays one state for its readers when a view is
    captured inside it and a row is appended after: the tail is read once, for the capture and the view inside it, and
    its reader reading again gets the stored facts, the rows and the terminal rows it read before, neither narrowed nor
    changed by the view (the readers of a capture share the facts it holds); the next capture reads the appended row."""
    from ouroboros import chronicle_store, memory_view as mv

    shared.world(tmp_path)
    assert _fill(tmp_path)["state"] == "done"
    chronicle, task = ChronicleStore(tmp_path), {"id": "turn0001", "chat_id": 1}
    source, reads, read = chronicle.tail_state()["source"], [], mi._read_tail
    monkeypatch.setattr(mi, "_read_tail", lambda *args, **kwargs: reads.append(kwargs) or read(*args, **kwargs))
    with chronicle_store.capture(tmp_path, tail="all"):
        held = copy.deepcopy((chronicle.tail_facts(source), mi.rows_after_frontier(tmp_path), mi.terminal_rows(tmp_path)))
        view = mv.capture_memory_view(tmp_path, task, mv.view_spec_for_task(task, tmp_path))
        ds.append(tmp_path, "chat", shared.msg("2026-09-10T00:00:00+00:00", "after the view", chat_id=1))
        assert (chronicle.tail_facts(source), mi.rows_after_frontier(tmp_path), mi.terminal_rows(tmp_path)) == held
    assert view.active and reads == [{}] and all(held)  # one read of the tail, for the capture and its view
    assert len(mi.rows_after_frontier(tmp_path)) == len(held[1]) + 1


def test_an_unreadable_tail_fact_never_holds_back_the_other_maintenance_jobs(tmp_path, monkeypatch):
    shared.world(tmp_path)

    def unreadable(_root):
        raise ValueError("chronicle authority shortened")

    monkeypatch.setattr(mi, "tail_owed", unreadable)
    assert "memory_tail" not in maintenance.due(tmp_path)  # deferred to the next look; the other jobs still answer
    monkeypatch.undo()
    assert "memory_tail" in maintenance.due(tmp_path)


def test_byte_pages_frame_seals_and_facts_in_coordinate_order_with_the_index_s_numbers():
    """Keep seal frame boundaries, coordinate order and the live and stored number semantics."""
    from ouroboros.chronicle_pages import FactPage, coordinate_pages, seal_pairs

    wanted = [["1", "a\x1eb"], ["456", None], ["2", "c"], ["3", "d"]]
    framed = b"\x1e".join(json.dumps(pair).encode() for pair in wanted)
    for size in (1, 2, 7):
        assert list(seal_pairs(framed, size)) == wanted
    assert list(seal_pairs(b"", 2)) == []

    numbers = {"task_id": "t1", "nan": float("nan"), "inf": float("inf")}

    def fact(pos, seq, task="t1", terminal=None):
        return [pos, seq, f"{pos:064x}", None, {**numbers, "task_id": task}, terminal]

    def frame(fact_):
        return json.dumps(fact_, separators=(",", ":")).encode()

    first = FactPage(b"\x1e".join(map(frame, (fact(1, 10), fact(3, 8)))),
                     b"\x1e".join(map(frame, (fact(2, 11, "", ""), fact(9, 9, "t9", "completed")))),
                     4, (8, 11))
    second = FactPage(frame(fact(4, 1)), b"", 1, (1, 1))
    pages = coordinate_pages([first, second], 3)
    assert [(page.count, page.bounds) for page in pages] == [(1, (1, 1)), (4, (8, 11))]
    if sqlite3.sqlite_version_info < (3, 42, 0):
        with pytest.raises(sqlite3.OperationalError, match="malformed JSON"):
            first.terminals()
    else:
        assert [row[:2] for page in pages for row in page.rows()] == [[4, 1], [3, 8], [9, 9], [1, 10], [2, 11]]
        assert first.terminals()[0][4] == {"task_id": "t9", "nan": None, "inf": float("inf")}
        assert [row[:2] for row in first.at_positions({1, 9})] == [[1, 10], [9, 9]]
        assert {"t1", "t9", ""} <= first.tasks()
    read = [fact(3, 30, "t1", "completed"), fact(1, 31), fact(2, 32, "t9", "")]
    live = FactPage.from_facts(read)
    assert json.dumps(list(live.rows())) == json.dumps(read)  # compare NaN by its JSON token, not float equality
    assert json.dumps(live.terminals()) == json.dumps([read[0], read[2]])


def test_stored_task_warm_projects_only_exact_top_level_ids(monkeypatch):
    from ouroboros import chronicle_pages as cp

    def frame(pos, meta):
        legacy = '["chat_20260101T000000.jsonl",11]' if pos == 0 else "null"
        return f'[{pos},{pos + 10},"row",{legacy},{meta},null]'.encode()

    objects = (
        '{"parent_task_id":"p","root_task_id":"r","task_id":"задача"}',
        r'{"note":"literal \"task_id\":\"decoy\"","\"task_id":"key decoy","subagent_task_id":"child","task_id":"t"}',
        '{"task_id":null,"root_task_id":""}',
        '{"reply_to":{"task_id":"nested"},"task_id":"actual","transport":{"origin":{"root_task_id":"nested too"}}}',
        r'{"ta\u0073k_id":"escape\u001e\"","root_task_id":false,"parent_task_id":[1,null]}',
        '{"task_id":"first","task_id":"last","parent_task_id":-3,"root_task_id":{"some":true}}',
        '{"task_id":"last wins 1","task_id":"last wins 2","parent_task_id":"p2","root_task_id":"r2"}',
        json.dumps({"author": {"name": 'quote "} { and backslash \\'}, "parent_task_id": "p3",
                    "presence_provenance": {"task_id": "nested-p", "origin": [{"root_task_id": False}]},
                    "quiz": {"closed_actor": "owner"}, "reply_to": {"task_id": "nested-reply"},
                    "root_task_id": "r3", "source_order": {"order": 5}, "task_id": "t3",
                    "transport": {"origin": {"task_id": "nested-transport"}}},
                   ensure_ascii=False, separators=(",", ":"), sort_keys=True),
        '{"reply_to":{"task_id":"nested only"},"array":["x","task_id",{"root_task_id":false}]}',
        '{"task_id":"old","reply_to":{"task_id":"decoy"},"task_id":"new"}',
    )
    frames = [frame(i, meta) for i, meta in enumerate(objects)]
    blob = b"\x1e".join(frames)
    load, decoded = cp._load, []
    expected = {str(fact[4].get(key) or "") for fact in load(blob) for key in cp.TASK_KEYS}

    def observe(payload):
        facts = load(payload)
        decoded.extend(fact[0] for fact in facts)
        return facts

    monkeypatch.setattr(cp, "_load", observe)
    assert cp.FactPage(frames[0], None, 1, (10, 10)).tasks() == {"p", "r", "задача"}
    assert cp.FactPage(blob, None, len(frames), (10, 10 + len(frames) - 1)).tasks() == expected
    assert decoded == [4, 5]  # only ambiguous selected keys need the ordinary parser


@pytest.mark.parametrize("bad_value", [b"nullish", b'"valid prefix"false'])
@pytest.mark.parametrize("before", [b"", b'"reply_to":{"task_id":"nested"},'])
def test_stored_task_warm_does_not_accept_a_malformed_id_scalar(bad_value, before):
    from ouroboros.chronicle_pages import FactPage

    frame = b'[0,4,"row",null,{' + before + b'"task_id":' + bad_value + b'},null]'
    with pytest.raises(json.JSONDecodeError):
        FactPage(frame, None, 1, (4, 4)).tasks()


def test_tail_page_sql_keeps_scalar_quoting_raw_fragments_and_lane_bounds(tmp_path, monkeypatch):
    from ouroboros import chronicle_store as cs

    monkeypatch.setattr(cs, "_TAIL_PAGE", 2)
    chronicle = ChronicleStore(tmp_path)
    assert chronicle.publish([], scan_state={"probe": 1}).ok
    rows = [[0, 101, "a" * 64, None, {"chat_id": 1}, None],
            [1, 103, 'sha \\"\x1e 🌱', ["g{é}", 4], {"note": '"\\\x1e é'}, 'done \\"\x1e 🌱'],
            [2, 105, "short", None, {"task_id": "t"}, ""],
            [3, 110, 'sha "\x1e', ["legacy", 6], {"reply_to": {"task_id": "t"}}, None],
            [4, 115, "b" * 64, None, {}, None]]
    source = {"meta": mi._META_VERSION}
    assert chronicle.extend_tail(None, rows, {"source": source}, replace=True)
    _, pages = chronicle.tail_fact_pages(source)
    assert [(page.count, page.bounds) for page in pages] == [(2, (101, 103)), (2, (105, 110)), (1, (115, 115))]
    assert [row for page in pages for row in page.rows()] == rows
    assert [row for page in pages for row in page.terminals()] == rows[1:3]
    _, terminal = chronicle.tail_fact_pages(source, terminal_only=True, after_pos=1)
    assert [(page.count, page.bounds) for page in terminal] == [(1, (105, 105))]
    assert not terminal[0].blob and terminal[0].terminals() == rows[2:3]

    # An unparseable scalar still fails in SQLite; noncanonical raw fragments never truncate at NUL.
    with sqlite3.connect(chronicle.index_path) as db:
        db.execute("UPDATE tail_rows SET meta=? WHERE pos=0", ('{}\x00extra',))
        db.commit()
        _, damaged = chronicle.tail_fact_pages(source)
        with pytest.raises(json.JSONDecodeError):
            list(damaged[0].rows())
        db.execute("UPDATE tail_rows SET row_sha256=? WHERE pos=0", (sqlite3.Binary(b"\xff"),))
        db.commit()
        with pytest.raises(sqlite3.OperationalError):
            chronicle.tail_fact_pages(source)


# --- a transport's facts: what its readers read, never the provider's thread copy ---------------------

PLACE = ("slack", "T1", "C42", "1700000000.0001")  # provider, account, conversation, thread


def place_rows(root):
    """One Slack thread's rows after the frontier, shaped as the place connectors write them: every transport
    carries the provider's thread copy (200 messages), the delivered message's details, the event identity and
    the actor's profile. An arrival, a wordless reaction, words beside a reaction, my reply and its receipts
    (delivered with an older receipt's place facts, a failed one, a reaction receipt) and an imported earlier
    message (the room reads by time). Returns the room's chat id."""
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import presence_chat_id

    key = conversation_key(*PLACE)
    chat = presence_chat_id(key)
    thread = {"data": {"messages": [{"ts": f"1700000{n:03d}.0001", "user": f"U{n}", "text": f"thread line {n} " * 8}
                                    for n in range(200)]}}
    actor = {"platform": "slack", "platform_actor_id": "U7", "username": "ann", "display_name": "Ann", "kind": "human",
             "is_bot": False, "profile": {"title": "Engineer", "image_512": "https://example.invalid/a.png"},
             "tz": "Europe/Berlin"}
    base = {**dict(zip(("provider", "account_id", "conversation_id", "thread_id"), PLACE)), "conversation_key": key,
            "actor": actor, "conversation": {"title": "general", "thread_history": thread},
            "identity": {"sends_as": {"id": "B1", "kind": "bot"}}}
    provenance = {"binding_id": "p1", "place_id": "p1", "conversation_key": key, "source_event_id": "ev1",
                  "provider": "slack"}
    reaction = {"schema_version": 1, "change": "add", "new": [{"value": "thumbsup"}],
                "target": {"message_id": "M1", "author": {"display_name": "Bob", "is_self": True}}}
    action = {"schema_version": 1, "operation": "add", "new": [{"value": "eyes"}], "effect": "applied",
              "target": {"message_id": "M1"}}
    details = {"message_id": "M1", "raw": {"blocks": [{"text": "hi there"}] * 20}, "attachments": [{"name": "a.txt"}]}

    def row(minute, text, direction="in", **extra):
        return shared.msg(f"2026-09-05T00:{minute:02d}:00+00:00", text, chat_id=chat, direction=direction,
                          source="presence:slack", **extra)

    arrival = {"type": "place_arrival", "place_id": "p1"}
    for item in (
        row(0, "hi there", **arrival, client_message_id="ev1", transport={**base, "message": details},
            presence_provenance=provenance),
        row(1, "", **arrival, client_message_id="ev2", transport={**base, "message": {**details, "reaction": reaction}}),
        row(2, "nice one", **arrival, client_message_id="ev3", transport={**base, "message": {"reaction": reaction}}),
        row(3, "Hello Ann", "out", task_id="pturn1", transport={**base, "message": details,
                                                                "delivery": {"state": "authored"}}),
        row(4, "Hello Ann", "out", type="presence_delivery", task_id="pturn1", transport={
            **base, "message": {"provider_message_id": "M9", "raw": details["raw"]},
            "delivery": {"state": "delivered", "delivery_id": "d1", "part_id": "1", "presence_provenance": provenance}}),
        row(5, "Hello again", "system", type="presence_delivery", task_id="pturn1",
            transport={**base, "delivery": {"state": "failed", "delivery_id": "d2"}}),
        row(6, "", "out", type="presence_delivery", task_id="pturn1",
            transport={**base, "message": {"reaction": action}, "delivery": {"state": "delivered"}}),
        row(7, "an earlier message", **arrival, client_message_id="ev0", transport={**base, "message": details},
            historical_import={"authorship": "platform_account"},
            source_order={"time": "2026-09-04T23:00:00+00:00", "order": 1}),
    ):
        ds.append(root, "chat", item)
    return chat


def test_dense_stored_place_facts_warm_once_before_the_only_ordinary_decode(tmp_path, monkeypatch):
    from ouroboros import chronicle_pages as cp, chronicle_store as cs
    from ouroboros.dialogue_provenance import presence_provenance_from_task
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_history import source_order_block
    from ouroboros.presence_runner import presence_chat_id
    from ouroboros.projects_registry import RoomResolver

    shared.world(tmp_path)
    monkeypatch.setattr(cs, "_TAIL_PAGE", 10)
    provider, account, conversation, thread = PLACE
    key = conversation_key(*PLACE)
    chat = presence_chat_id(key)
    transport = {"provider": provider, "account_id": account, "conversation_id": conversation, "thread_id": thread,
                 "conversation_key": key, "actor": {"kind": "user", "platform_actor_id": "U7"}}
    for i in range(30):  # three dense pages with the real80 lineage, inbound source keys, and nested Place facts
        stamp = f"2026-09-06T00:00:{i:02d}+00:00"
        if i % 3 == 0:
            provenance = presence_provenance_from_task({"metadata": {"presence": {"binding_id": "p1", "place_id": "p1",
                "transport_skill": "slack-bridge", "event": {**transport, "source_event_id": f"ev-{i}"}}}})
            extra = {"source": "presence:slack", "transport": transport, "chat_id": chat,
                     "presence_provenance": provenance,
                     "source_order": source_order_block({"sent_at": stamp, "source_order": i}, received=stamp)}
        elif i % 3 == 1:
            extra = {"direction": "system", "type": "quiz_closed", "quiz": {"closed_actor": "owner"}}
        else:
            extra = {"reply_to": {"target_home": "room", "chat_id": 1, "task_id": "reply-only-id", "role": "assistant"}}
        ds.append(tmp_path, "chat", shared.msg(stamp, "Синтетика", **extra,
                  client_message_id=f"dense-{i}", task_id=f"task-{i}", root_task_id="root",
                  **({"parent_task_id": f"parent-{i // 2}"} if i % 2 else {})))
    live = mi.open_rows_by_room(tmp_path)
    assert len(live[str(chat)]) == 10 and _fill(tmp_path)["state"] == "done"
    chronicle = ChronicleStore(tmp_path)
    _, facts = chronicle.tail_facts(chronicle.tail_state()["source"])
    metas = [fact[4] for fact in facts if str(fact[4].get("client_message_id", "")).startswith("dense-")]
    assert len(metas) == 30 and all(sum(key in m for m in metas) == 10
                                   for key in ("presence_provenance", "source_order", "quiz", "reply_to"))
    expected_ids = {str(fact[4].get(key) or "") for fact in facts for key in cp.TASK_KEYS} - {""}
    expected_ordinary = [fact[0] for fact in facts if fact[5] is None]
    load, warm, decoded, warms = cp._load, RoomResolver.warm, [], []

    def observe(blob):
        found = load(blob)
        decoded.extend(fact[0] for fact in found if fact[5] is None)
        return found

    def warming(self, ids):
        warms.append((set(ids), decoded.copy()))
        return warm(self, ids)

    monkeypatch.setattr(cp, "_load", observe)
    monkeypatch.setattr(RoomResolver, "warm", warming)
    assert mi.open_rows_by_room(tmp_path) == live
    assert warms == [(expected_ids, [])] and decoded == expected_ordinary


def _place_facts(row):
    from ouroboros.dialogue_provenance import place_row_facts

    facts = place_row_facts(row)
    return {key: facts.get(key) for key in ("source_event_id", "place_id", "conversation_key")}


def _tail_meta(root):
    with sqlite3.connect(ChronicleStore(root).index_path) as db:
        return [meta for (meta,) in db.execute("SELECT meta FROM tail_rows ORDER BY pos")]


def test_a_transport_keeps_the_facts_its_readers_read_and_never_the_thread_copy(tmp_path):
    from ouroboros import memory_view as mv
    from ouroboros.dialogue_provenance import (RoomLabelResolver, dialogue_provenance, reaction_note, row_class,
                                               wordless_reaction)

    shared.world(tmp_path)
    chat = place_rows(tmp_path)
    labels = RoomLabelResolver(tmp_path)
    readers = (row_class, dialogue_provenance, reaction_note, wordless_reaction, labels.label, mv._typed_fact, _place_facts)
    rows = [row for _address, row, _pos in cc.iter_rows(tmp_path) if row.get("chat_id") == chat]
    assert len(rows) == 8 and labels.label(rows[0]).startswith("Place slack general · thread ")
    for row in rows:
        meta = ROW_META(row)
        assert [read(meta) for read in readers] == [read(row) for read in readers], row["ts"]
        held = json.dumps(meta["transport"])
        assert "thread line" not in held and "blocks" not in held and "profile" not in held
        assert len(held) * 20 < len(json.dumps(row["transport"]))  # a row's facts stay small whatever its thread
    assert ROW_META(rows[0])["transport"]["conversation"] == {"title": "general"}  # its name, never its thread copy
    sent = {"origin": {"kind": "tool", "task_id": "t1", "source_event_id": "ev9"},
            "conversation": {"name": "ml", "is_private": False, "thread_history": {"m": 1}, "purpose": {"value": "x"}}}
    assert ROW_META({"transport": sent})["transport"] == {"origin": {"kind": "tool", "task_id": "t1"},
                                                         "conversation": {"name": "ml", "is_private": False}}
    assert ROW_META({"transport": {}})["transport"] == {}  # an owner's own row stays without transport facts
    flat = {"kind": "telegram", "conversation_id": "5", "sender_label": "Ann"}  # a bridge's flat transport: all scalars
    assert ROW_META({"transport": flat})["transport"] == flat and "transport" not in ROW_META({"text": "x"})


def test_a_view_reads_the_same_from_whole_transports_and_from_their_facts_stored_or_live(tmp_path, monkeypatch):
    """Byte for byte: the views of an integrating focus (Main and the place room), a wake, Presence and a child,
    from the facts stored in the old form (whole transports, metadata version 4), read live once the version
    names another source, and from the facts the existing ``memory_tail`` job refills, which hold no thread copy."""
    from ouroboros import memory_view as mv

    rooms = shared.world(tmp_path)
    with monkeypatch.context() as earlier:  # rows an earlier body wrote: each holds its thread whole, and stays so
        earlier.setattr(ds, "_by_reference", lambda row, body: (body, {}))
        place = str(place_rows(tmp_path))
    task = {"id": "turn0001", "chat_id": 1}
    specs = {"main": ("integrator", "1"), "place": ("integrator", place), "wake": ("consciousness", "1"),
             "presence": ("presence", place), "child": ("child", str(rooms["alpha"]))}

    def views():
        captured = {}
        for name, (role, room) in specs.items():
            view = mv.capture_memory_view(tmp_path, task, dataclasses.replace(mv.ROLE_DEFAULTS[role], room_id=room))
            assert view.active, name
            captured[name] = (mv.snapshot_json(dataclasses.replace(view, store_status={})),
                              mv.render_story(view), mv.render_room(view))
        return captured

    with monkeypatch.context() as old:
        old.setattr(mi, "_transport_facts", dict)  # the form before: every transport whole
        old.setattr(mi, "_META_VERSION", 4)
        assert _fill(tmp_path)["state"] == "done" and not mi.tail_owed(tmp_path)
        before, whole = views(), _tail_meta(tmp_path)
    assert "Place slack general · thread " in before["main"][0] and "thumbsup" in before["place"][2] and "delivery failed" in before["place"][2]
    assert mi.tail_owed(tmp_path) and "memory_tail" in maintenance.due(tmp_path)  # the old form is another source
    assert views() == before  # read live meanwhile
    assert maintenance.run_job(tmp_path, "memory_tail")["state"] == "done" and not mi.tail_owed(tmp_path)
    assert views() == before  # from the refilled facts
    facts = _tail_meta(tmp_path)
    assert len(facts) == len(whole) and sum(map(len, facts)) * 5 < sum(map(len, whole))
    assert any("thread line" in meta for meta in whole) and not any("thread line" in meta for meta in facts)


def _forget_lineage(root):
    """A fresh process's lineage: nothing remembered for this root (``projects_registry``'s per-process memos)."""
    from ouroboros import projects_registry as registry

    for key in [key for key in registry._TASK_LINEAGE if key[0] == str(root)]:
        del registry._TASK_LINEAGE[key]
    registry._ROOM_ANSWERS.clear()


def test_a_focus_start_sees_the_same_reading_no_thread_copy_no_task_body_and_no_whole_tail(tmp_path, monkeypatch):
    """The three read repairs against the reads before them (whole transports, every admitted chat from its task's
    body, the whole tail in one answer), over Presence-shaped rows, an imported earlier message, a room converted
    after its rows were written, a task admitted in a Project's chat whose rows were written in Main, and rows whose
    task the store does not know: byte-identical integrator, wake, Presence and child views. The cost contract: no
    stored row holds a thread copy, the tail arrives in pages, and the room rule parses no derived task's body (each
    is malformed then, failing any parse of it; a wake's directory reads each shown room's latest focus from its
    tasks' documents by design, so that read is left out of the damaged pass)."""
    from ouroboros import chronicle_store, memory_view as mv, store_hot_facts as hot
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.task_results import write_task_result

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    rooms = shared.world(tmp_path)
    place, beta = str(place_rows(tmp_path)), str(rooms["beta"])
    ds.append(tmp_path, "chat", shared.msg("2026-09-06T00:00:00+00:00", "beta's work, said in Main", direction="out",
                                           task_id="conv1"))
    for task_id, chat in (("t2", 1), ("pturn1", int(place)), ("conv1", rooms["beta"])):
        write_task_result(tmp_path, task_id, "completed", result="done", chat_id=chat)
    bind_task_to_project(tmp_path, "t2", "alpha", origin={"absent": "post_hoc_unresolved"})  # converted after its rows
    task = {"id": "turn0001", "chat_id": 1}
    specs = {"main": ("integrator", "1"), "beta": ("integrator", beta), "place": ("integrator", place),
             "wake": ("consciousness", "1"), "presence": ("presence", place), "child": ("child", beta)}

    def views():
        _forget_lineage(tmp_path)
        captured = {}
        for name, (role, room) in specs.items():
            view = mv.capture_memory_view(tmp_path, task, dataclasses.replace(mv.ROLE_DEFAULTS[role], room_id=room))
            assert view.active and "tail_facts" not in view.store_status, name
            captured[name] = (mv.snapshot_json(view), mv.render_story(view), mv.render_room(view))
        return captured

    with monkeypatch.context() as before:
        before.setattr(mi, "_transport_facts", dict)
        before.setattr(mi, "_META_VERSION", 4)
        before.setattr(chronicle_store, "_TAIL_PAGE", 1 << 30)
        with store.open_store(tmp_path, write=True) as txn:
            txn.conn.execute("UPDATE tasks SET chat_id=NULL")  # each admitted chat read from its task's body
        assert _fill(tmp_path)["state"] == "done"
        reference = views()
    assert "beta's work, said in Main" in reference["beta"][2] and "Place slack general · thread " in reference["main"][0]
    assert hot.run_hot_facts(tmp_path)["state"] == "done" and _fill(tmp_path)["state"] == "done"
    monkeypatch.setattr(chronicle_store, "_TAIL_PAGE", 4)  # the stored tail in many pages
    assert views() == reference
    assert not any("thread line" in meta for meta in _tail_meta(tmp_path))
    # A reply whose finish row is not in hand reads its work's stored reading stamp, one indexed read of those
    # works' documents by design (``memory_reading.reply_marks``), as the wake's directory reads its focus: that read
    # answers as it did before the damage, and nothing else may parse the damaged bodies.
    from ouroboros import memory_reading as reading

    damaged, real_marks = {"t2", "pturn1", "conv1"}, reading.reply_marks
    stamps = real_marks(tmp_path, damaged)
    monkeypatch.setattr(reading, "reply_marks", lambda root, tasks: {
        **real_marks(root, set(tasks) - damaged), **{task: stamps[task] for task in tasks if task in damaged}})
    with store.open_store(tmp_path, write=True) as txn:
        assert txn.row("conv1", "chat_id") == beta
        txn.conn.execute("UPDATE task_bodies SET body='{' WHERE task_id IN ('t2', 'pturn1', 'conv1')")
    del specs["wake"]
    assert views() == {name: reference[name] for name in specs}


def test_a_finished_roots_sentence_and_its_fold_are_tail_facts_and_its_body_is_not():
    """Task lines and silent lines read a root's closing sentence, and the block its fold, from the stored facts."""
    finish = {"ts": "2026-09-05T10:00:00+00:00", "direction": "system", "type": "task_summary", "task_id": "r1",
              "status": "completed", "text": "A long host summary body " * 20, "wake_summary": "Closed the issue.",
              "fold_read": True}
    meta = ROW_META(finish)
    assert (meta["wake_summary"], meta["fold_read"]) == ("Closed the issue.", True)
    assert "text" not in meta and "A long host summary body" not in json.dumps(meta)
    plain = ROW_META({key: value for key, value in finish.items() if key not in ("wake_summary", "fold_read")})
    assert "wake_summary" not in plain and "fold_read" not in plain
    # What marks a reply's gist established is read from a gist row's facts too: the attempt its finish ended (the
    # ``terminal_time`` witness, never the clock itself; a first direct turn's 0 is an attempt) and whether that
    # attempt staged the sentence (``wake_summary_own``: True or absent). A reply's author is no tail fact: without
    # its words it proves nothing, so it is read only from the row read by address.
    ended = {"v": 1, "occurred_at": "2026-09-05T10:00:00+00:00", "source": "executor_terminal",
             "attempt": {"task_attempt": 0, "_attempt": None, "started_at": "2026-09-05T09:00:00+00:00",
                         "metadata_attempt": None, "metadata_task_attempt": None}}
    gist = ROW_META({**finish, "terminal_time": ended, "wake_summary_own": True})
    assert (gist["finish_attempt"], gist["wake_summary_own"]) == (0, True) and "terminal_time" not in gist
    assert "finish_attempt" not in meta and "wake_summary_own" not in meta  # no witness, no proof: neither is a fact
    reply = {"ts": "2026-09-05T09:30:00+00:00", "direction": "out", "task_id": "r1", "text": "said", "reply_attempt": 0}
    bare = ROW_META({**reply, "terminal_time": ended})
    assert not {"reply_attempt", "finish_attempt", "terminal_time"} & set(bare)  # no gist: no finish to name either


def test_quiz_close_preserves_its_actor_in_live_and_stored_facts_without_carrying_the_form(tmp_path):
    from ouroboros.dialogue_provenance import row_class

    shared.world(tmp_path)
    for quiz in ({"closed_actor": "owner"}, {"closed_actor": "model"},
                 {"closed_actor": "owner", "secret_request": {"plugin_name": "fixture"},
                  "secret_outcome": {"event": "closed", "fields": ["fixture"]}}):
        ds.append(tmp_path, "chat", shared.msg("2026-09-04T00:00:00+00:00", "Closed a question", direction="system",
                                               type="quiz_closed", quiz={**quiz, "question": "A bulky form"}))
    full = [row_class(row) for _address, row, _pos in cc.iter_rows(tmp_path) if row.get("type") == "quiz_closed"]
    assert [entry["lane"] for entry in full] == [1, 2, 2] and full[-1]["author"]["via"] == "secret_request"
    for filled in (False, True):
        if filled:
            assert _fill(tmp_path)["state"] == "done"
        rows = [meta for _address, meta, _pos in mi.rows_after_frontier(tmp_path) if meta.get("type") == "quiz_closed"]
        assert [row_class(row) for row in rows] == full
        assert [row["quiz"].get("closed_actor") for row in rows] == ["owner", "model", None]
        assert all("question" not in row["quiz"] for row in rows)
