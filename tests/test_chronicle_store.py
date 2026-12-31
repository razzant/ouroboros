"""Chronicle store: append-only authority, set-based page coverage, folds, heads and typed refusals."""
import ast
import hashlib
import json
import os
import pathlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from ouroboros import chronicle_store, store as sqlite
from ouroboros.chronicle_rules import ChronicleBusy
from ouroboros.chronicle_store import ChronicleStore, PublishResult, correction_line
from ouroboros.platform_layer import release_exclusive_file_lock
from ouroboros.tools import chronicle_coverage as coverage
from ouroboros.tools.chronicle import _chronicle_write, _memory_mark, _memory_read
from tests._chronicle_busy import _Pauses, _can_begin, _work
from tests._chronicle_pages import fixed_ids_and_clock

REPO = pathlib.Path(__file__).resolve().parent.parent
MIND = {"kind": "mind", "task_id": "t1", "focus": {"role": "root", "task_id": "t1"}}
LIGHT = {"kind": "helper", "route": "configured-light"}
LEGACY = {"kind": "legacy_helper", "writer": "old_consolidator"}
CHILD = {"kind": "helper", "task_id": "kid1", "focus": {"role": "child", "task_id": "kid1"}}  # a delegated focus
WAKE = {"kind": "mind", "task_id": "w1", "focus": {"role": "consciousness", "task_id": "w1"}}


def covers(*refs, at=0):
    return {"mode": "range", "rows": list(refs), "stream_span": [at, at + max(len(refs) - 1, 0)]}


def note(store, text="kept", room="r", task="t1"):
    result = store.write_note(room_id=room, task_id=task, text=text, author=MIND)
    assert result.ok, result
    return result.record


def page(store, *refs, room="r", at=0, author=MIND, text=None, **kwargs):
    return store.publish_page(room_id=room, text=text or f"page over {refs}", covers=covers(*refs, at=at),
                              author=author, **kwargs)


def body(record):
    return {k: v for k, v in record.items() if k != "sequence"}


def telling(store, *, rooms=None, over=(), author=MIND, room="1", text="told once", **kwargs):
    return store.publish_telling(room_id=room, text=text, author=author, rooms=rooms, tellings=list(over), **kwargs)


def legacy(store, block, room="r"):
    result = store.publish([{"id": f"legacy-b{block:02d}-r{room}", "kind": "legacy", "room_id": room,
                             "text": f"retelling {block}", "author": LEGACY,
                             "metadata": {"legacy_type": "era", "legacy_block": block}}])
    assert result.ok, result
    return result.record


# --- the journal is the authority (carried over from the candidate store) ---------------------------

def test_records_and_scan_publish_atomically_and_replay_after_index_loss(tmp_path):
    store = ChronicleStore(tmp_path)
    original = note(store, "first")
    saved = store.publish([{"id": "next", "kind": "legacy", "room_id": "r", "text": "next", "author": LEGACY}],
                          scan_state={"last_offset": 8})
    assert saved.ok and saved.reason == "saved" and saved.record["sequence"] == original["sequence"] + 1
    refused = store.publish([{**body(original), "text": "collision"}], scan_state={"last_offset": 999})
    assert (refused.ok, refused.reason, refused.conflict_ids) == (False, "invalid", (original["id"],))
    assert "identity collision" in refused.detail and refused.record is None
    store.index_path.unlink()
    assert store.get(original["id"])["text"] == "first"
    assert store.get("next")["text"] == "next"
    assert store.scan_state() == {"last_offset": 8}


def test_failed_index_commit_replays_logged_transaction(tmp_path, monkeypatch):
    store = ChronicleStore(tmp_path)
    store.records()
    original = store._project

    def fail(db, tx):
        raise OSError("simulated interruption after durable append")

    monkeypatch.setattr(store, "_project", fail)
    with pytest.raises(OSError):
        store.publish([{"id": "durable", "kind": "note", "room_id": "r", "task_id": "t1", "text": "kept",
                        "author": MIND}], scan_state={"offset": 7})
    monkeypatch.setattr(store, "_project", original)
    assert store.get("durable")["text"] == "kept"
    assert store.scan_state() == {"offset": 7}


def test_duplicate_publication_replays_and_collision_is_refused(tmp_path):
    store = ChronicleStore(tmp_path)
    record = {"id": "stable", "kind": "note", "room_id": "r", "task_id": "t1", "text": "once", "author": MIND}
    first = store.publish([record])
    before = store.log_path.read_bytes()
    again = store.publish([record])
    assert (first.reason, again.reason) == ("saved", "unchanged") and again.record == first.record
    assert store.log_path.read_bytes() == before
    refused = store.publish([{**record, "text": "not once"}])
    assert refused.reason == "invalid" and "collision" in refused.detail
    assert store.get("stable")["text"] == "once"
    assert store.log_path.read_bytes() == before


def test_concurrent_writers_and_index_corruption_preserve_records(tmp_path):
    def write(n):
        return note(ChronicleStore(tmp_path), str(n))
    with ThreadPoolExecutor(max_workers=4) as executor:
        records = list(executor.map(write, range(16)))
    store = ChronicleStore(tmp_path)
    assert len(store.room_records("r")) == 16
    store.index_path.write_bytes(b"not a sqlite database")
    assert {r["id"] for r in store.room_records("r")} == {r["id"] for r in records}


@pytest.mark.parametrize("damage", ["unsupported format", "missing column"])
def test_a_damaged_schema_is_rebuilt_from_the_journal_on_the_next_write(tmp_path, damage):
    store = ChronicleStore(tmp_path)
    first = note(store)
    if damage == "unsupported format":
        with store.index_path.open("r+b") as index:
            index.seek(44)  # SQLite's schema format number
            index.write((5).to_bytes(4, "big"))
    else:
        with closing(sqlite3.connect(store.index_path)) as index:
            index.executescript("DROP TABLE records; CREATE TABLE records(id TEXT PRIMARY KEY);")
    second = note(store, "next")
    assert store.records("r") == [first, second]


@pytest.mark.parametrize("fault", [sqlite3.DatabaseError("file is not a database"),
                                   sqlite.StoreOpenUnavailable("cannot inspect SQLite file (EACCES)")])
def test_only_proven_damage_at_connect_rebuilds_the_projection_once(tmp_path, monkeypatch, fault):
    ctx, store, _ = _work(tmp_path)
    writer, original = coverage._writing_store(ctx, tmp_path), store.records()
    connect, opens, pauses = sqlite.counted_connect, [], _Pauses(monkeypatch)
    before, index = store.log_path.read_bytes(), store.index_path.stat()

    def fail_first(target, path, **kwargs):
        if path == store.index_path:
            opens.append(path.exists())
            if len(opens) == 1:
                raise fault
        return connect(target, path, **kwargs)

    with monkeypatch.context() as opening:
        opening.setattr(sqlite, "counted_connect", fail_first)
        if isinstance(fault, sqlite.StoreOpenUnavailable):
            with pytest.raises(sqlite.StoreOpenUnavailable):
                note(writer)
            assert opens == [True] and os.path.samestat(index, store.index_path.stat())
            assert store.log_path.read_bytes() == before
        else:
            original.append(note(writer))
            assert opens == [True, False]
    assert not pauses.slept and store.records() == original


@pytest.mark.parametrize("fault", ["disk I/O error", "attempt to write a readonly database",
                                   "database or disk is full", "not authorized", "no such table: locked"])
def test_schema_open_failure_preserves_the_index_and_reports_the_error(tmp_path, monkeypatch, fault):
    ctx, store, ids = _work(tmp_path)
    before, index = store.log_path.read_bytes(), store.index_path.stat()
    execute, calls = sqlite._StoreConnection.executescript, []
    pauses = _Pauses(monkeypatch)

    def fail(db, script):
        if script == chronicle_store._SCHEMA:
            calls.append(fault)
            raise sqlite3.OperationalError(fault)
        return execute(db, script)

    monkeypatch.setattr(sqlite._StoreConnection, "executescript", fail)
    monkeypatch.setattr(ChronicleStore, "_current", lambda self, **kwargs: None)
    for call in (lambda: _chronicle_write(ctx, kind="note", text="lost"),
                 lambda: _memory_mark(ctx, task_id="task0001", text="lost"),
                 lambda: _memory_read(ctx, node_id=ids[0])):
        calls.clear()
        assert f"chronicle unavailable: OperationalError: {fault}" in call()
        assert calls == [fault] and not pauses.slept
        assert os.path.samestat(index, store.index_path.stat()) and store.log_path.read_bytes() == before


def test_marks_release_is_explicit_and_room_projection_does_not_change_sources(tmp_path):
    store = ChronicleStore(tmp_path)
    source = {"kind": "raw_chat", "id": "original-main-row", "chat_id": 1}
    mark = store.mark(source, "Keep this decision", MIND, room_id="r", scope="global", quote="exact").record
    assert store.active_marks("other")[0]["target_ref"] == source
    refused = store.release_mark(mark["id"], MIND, "")
    assert refused.reason == "invalid" and store.active_marks("r")
    assert store.release_mark(mark["id"], MIND, "Superseded by owner's later choice").ok
    assert store.active_marks("r") == []
    again = store.release_mark(mark["id"], MIND, "Released twice")
    assert (again.reason, again.conflict_ids) == ("target_missing", (mark["id"],))
    assert store.get(mark["id"])["target_ref"] == source


def test_active_marks_without_a_room_are_every_rooms_and_with_one_its_own_and_the_global_ones(tmp_path):
    store = ChronicleStore(tmp_path)
    source = {"kind": "task", "task_id": "t1"}
    room_a = store.mark(source, "in room a", MIND, room_id="a").record["id"]
    room_b = store.mark(source, "in room b", MIND, room_id="b").record["id"]
    shared = store.mark(source, "for all", MIND, room_id="a", scope="global").record["id"]
    assert [mark["id"] for mark in store.active_marks()] == [room_a, room_b, shared]
    assert [mark["id"] for mark in store.active_marks(None)] == [room_a, room_b, shared]
    assert [mark["id"] for mark in store.active_marks("b")] == [room_b, shared]  # a room: its own and the global
    assert [mark["id"] for mark in store.active_marks("b", include_global=False)] == [room_b]
    assert store.release_mark(room_b, MIND, "done").ok
    assert [mark["id"] for mark in store.active_marks()] == [room_a, shared]


def test_hot_lookup_reads_only_unindexed_log_suffix(tmp_path, monkeypatch):
    store = ChronicleStore(tmp_path)
    store.publish([{"id": "x", "kind": "note", "room_id": "r", "task_id": "t1", "text": "hello", "author": MIND}])
    original = store._project

    def fail_on_replay(db, tx):
        pytest.fail("hot lookup replayed an already indexed transaction")

    monkeypatch.setattr(store, "_project", fail_on_replay)
    assert store.get("x")["text"] == "hello"
    monkeypatch.setattr(store, "_project", original)


def test_batch_identity_collision_cannot_poison_log(tmp_path):
    store = ChronicleStore(tmp_path)
    refused = store.publish([{"id": "same", "kind": "legacy", "room_id": "r", "text": "a", "author": LEGACY},
                             {"id": "same", "kind": "legacy", "room_id": "r", "text": "b", "author": LEGACY}])
    assert refused.reason == "invalid" and "collision" in refused.detail
    assert not store.log_path.exists()
    assert store.records() == []


def test_page_rows_use_the_canonical_source_identity_of_the_raw_row(tmp_path):
    from ouroboros.chat_chain import source_row_id
    store = ChronicleStore(tmp_path)
    row = {"text": "Привет", "chat_id": 1, "task_id": "t"}
    assert page(store, source_row_id(row)).ok
    reordered = page(store, source_row_id(dict(reversed(list(row.items())))), at=5)
    assert reordered.reason == "already_sealed"
    assert page(store, source_row_id({**row, "text": "Привет!"}), at=6).ok


def test_two_processes_publish_without_losing_frontiers(tmp_path):
    import subprocess
    import sys
    script = """
import sys
from ouroboros.chronicle_store import ChronicleStore
store = ChronicleStore(sys.argv[1])
room = sys.argv[2]
author = {'kind': 'mind', 'task_id': 't-' + room, 'focus': {'role': 'root'}}
for i in range(8):
    assert store.write_note(room_id=room, task_id='t-' + room, text=str(i), author=author).ok
"""
    children = [subprocess.Popen([sys.executable, "-c", script, str(tmp_path), room], cwd=str(REPO),
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for room in ("a", "b")]
    try:
        for child in children:
            stdout, stderr = child.communicate(timeout=30)
            assert child.returncode == 0, (stdout, stderr)
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()
    store = ChronicleStore(tmp_path)
    assert len(store.room_records("a")) == len(store.room_records("b")) == 8
    assert all([row["text"] for row in store.room_records(room)] == [str(i) for i in range(8)]
               for room in ("a", "b"))


def test_torn_transaction_keeps_prior_memory_gap_and_allows_new_publication(tmp_path):
    store = ChronicleStore(tmp_path)
    first = store.publish([{"kind": "note", "room_id": "1", "task_id": "t1", "text": "Completed memory",
                            "author": MIND}], scan_state={"offset": 3}).record
    original_prefix = store.log_path.read_bytes()
    torn = b'{"kind":"transaction","records":[{"id":"lost","kind":"note"'
    with store.log_path.open("ab") as stream:
        stream.write(torn)
    assert store.get(first["id"])["text"] == "Completed memory"
    gap = store.room_records("legacy")[0]
    assert gap["kind"] == "gap" and gap["author"]["kind"] == "host"
    source = gap["source_refs"][0]
    assert store.log_path.read_bytes()[source["start_byte"]:source["end_byte"]] == torn
    assert store.scan_state() == {"offset": 3}
    assert store.get("lost") is None
    second = store.publish([{"kind": "note", "room_id": "1", "task_id": "t1", "text": "New memory after interruption",
                             "author": MIND}], scan_state={"offset": 4}).record
    assert store.log_path.read_bytes().startswith(original_prefix + torn)
    assert b"\n" in store.log_path.read_bytes()[source["end_byte"]:]
    before = store.room_records("legacy")
    store.index_path.unlink()
    assert store.get(first["id"])["text"] == "Completed memory"
    assert store.get(second["id"])["text"] == "New memory after interruption"
    assert store.room_records("legacy") == before
    assert store.scan_state() == {"offset": 4}
    assert store.log_path.read_bytes().startswith(original_prefix + torn)


def test_invalid_complete_transaction_cannot_publish_its_first_record_or_scan(tmp_path):
    store = ChronicleStore(tmp_path)
    assert store.publish([{"kind": "note", "room_id": "1", "task_id": "t1", "text": "Committed", "author": MIND}],
                         scan_state={"offset": 5}).ok
    invalid = {"kind": "transaction", "records": [
        {"id": "phantom", "kind": "note", "room_id": "1", "task_id": "t1", "text": "never committed",
         "author": MIND}, {}], "scan_state": {"offset": 999}}
    with store.log_path.open("ab") as stream:
        stream.write((json.dumps(invalid) + "\n").encode())
    assert store.get("phantom") is None
    assert store.scan_state() == {"offset": 5}
    assert store.room_records("legacy")[0]["kind"] == "gap"


def test_room_records_are_story_records_paged_by_sequence(tmp_path):
    store = ChronicleStore(tmp_path)
    notes = [note(store, f"Meaning {n}", room="1") for n in range(3)]
    store.mark({"kind": "chronicle", "id": notes[0]["id"]}, "Matters", MIND, room_id="1")
    assert store.correct(notes[0]["id"], "Meaning 0, corrected", MIND).ok
    draft = page(store, "row-x", room="1", author=LIGHT).record
    assert store.decide(draft["id"], False, MIND, "Not what happened").ok
    first = store.room_records("1")
    assert [r["id"] for r in first] == [r["id"] for r in notes]
    assert first[0]["text"] == "Meaning 0" and first[0]["current_text"].startswith("Meaning 0\n\n[correction ")
    assert first[0]["current_text"].endswith("]\nMeaning 0, corrected")
    second = store.room_records("1", after_seq=first[1]["sequence"])
    assert [r["id"] for r in second] == [notes[2]["id"]]


# --- rewritten: only the mind corrects; a rejected draft stops acting ------------------------------

def test_correction_is_the_minds_and_keeps_the_original(tmp_path):
    store = ChronicleStore(tmp_path)
    original = note(store, "I chose X")
    before = store.log_path.read_bytes()
    for author in (LIGHT, {"kind": "host", "operation": "x"}):
        refused = store.correct(original["id"], "The mind chose Y", author)
        assert (refused.ok, refused.reason) == (False, "invalid")
    assert store.log_path.read_bytes() == before
    fixed = store.correct(original["id"], "The mind chose Y", MIND)
    assert fixed.ok and fixed.current_revision == fixed.record["id"]
    row = store.room_records("r")[0]
    # The acting text is the original with the signed correction under it; the author stays the record's.
    line = correction_line(fixed.record)
    assert line == f"[correction {fixed.record['id']} by mind (root, task t1), {fixed.record['ts'][:10]}]"
    assert (row["text"], row["current_text"], row["author"]) == ("I chose X", f"I chose X\n\n{line}\nThe mind chose Y", MIND)
    assert row["revision"] == fixed.record["id"] and "current_author" not in row
    assert row["corrections"] == [{"id": fixed.record["id"], "author": MIND, "ts": fixed.record["ts"]}]
    assert store.get(original["id"])["text"] == "I chose X"
    # A helper is refused as such, not asked for a revision; the raw publish path keeps the same rule.
    assert store.correct(original["id"], "Light's view", LIGHT).reason == "invalid"
    raw = store.publish([{"kind": "correction", "room_id": "r", "target_id": original["id"], "text": "Light's view",
                          "author": LIGHT}])
    assert raw.reason == "invalid" and store.room_records("r")[0]["current_text"] == row["current_text"]
    # A record nobody corrected acts as its own words alone, nothing added.
    plain = note(store, "untouched")
    acting = next(r for r in store.room_records("r") if r["id"] == plain["id"])
    assert acting["current_text"] == "untouched" and acting["revision"] == plain["id"] and acting["corrections"] == []


def test_rejected_light_draft_stops_acting_and_reopens_its_rows(tmp_path):
    store = ChronicleStore(tmp_path)
    draft = page(store, "a", "b", author=LIGHT, text="Light's retelling").record
    assert store.room_records("r")[0]["status"] == "draft"
    assert store.sealed_row_refs("r") == {"a", "b"}
    blocked = page(store, "b", "c", at=1)
    assert (blocked.reason, blocked.conflict_ids) == ("already_sealed", (draft["id"],))
    assert store.decide(draft["id"], False, LIGHT, "helpers do not decide").reason == "invalid"
    assert store.decide(draft["id"], False, MIND, " ").reason == "invalid"
    assert store.decide(draft["id"], False, MIND, "Not source-grounded").ok
    assert store.room_records("r") == [] and store.sealed_row_refs("r") == set()
    assert store.get(draft["id"])["text"] == "Light's retelling"
    assert store.decide(draft["id"], True, MIND, "changed my mind").reason == "invalid"
    mine = page(store, "a", "b", text="My page").record
    assert store.decide(mine["id"], True, MIND, "mine").reason == "invalid"
    accepted = page(store, "d", author=LIGHT, at=3).record
    assert store.decide(accepted["id"], True, MIND, "Matches the rows").ok
    statuses = {r["id"]: r["status"] for r in store.room_records("r")}
    assert statuses == {mine["id"]: "final", accepted["id"]: "accepted"}
    assert store.sealed_row_refs("r") == {"a", "b", "d"}


# --- new: coverage, folds, heads, quotes, marks, rebuild -------------------------------------------

@pytest.mark.parametrize("origin", ["mind", "accepted", "candidate"])
def test_withdrawal_reopens_only_its_rows_and_replays_without_changing_sources(tmp_path, origin):
    store = ChronicleStore(tmp_path)
    target = page(store, "owner-request", "my-answer", author=MIND if origin == "mind" else LIGHT,
                  text="I recorded the wrong outcome.", metadata={"candidate": True} if origin == "candidate" else {}).record
    if origin != "mind":
        assert store.decide(target["id"], True, MIND, "I accept this telling").ok
    other = page(store, "other-owner-request", at=2, metadata={"lead_rule": 1}).record
    account = store.publish_account(text="My account keeps the earlier source.", sources=[target["id"]],
                                    author=MIND, room_id="r").record
    assert store.select_account(account["id"], replaces=[target["id"]], author=MIND, reason="my account").ok
    originals = store.records()
    before = store.log_path.read_bytes()
    assert store.sealed_row_refs("r") == {"owner-request", "my-answer", "other-owner-request"}
    assert store.decide(target["id"], True, MIND, "accept again").reason == "invalid"
    assert store.log_path.read_bytes() == before

    # Another integrating focus is still the installation's one mind.
    author = {"kind": "mind", "task_id": "later", "focus": {"role": "consciousness"}}
    withdrawn = store.decide(target["id"], False, author, "The source is withdrawn: I missed the owner's condition.")
    assert withdrawn.ok and withdrawn.record["author"] == author
    assert store.room_head("r") == withdrawn.record["sequence"]
    assert store.log_path.read_bytes().startswith(before)
    assert store.sealed_row_refs("r") == {"other-owner-request"}
    assert [r["id"] for r in store.pages_of_room("r")] == [other["id"]]
    assert store.interpret([target])[0]["status"] == "rejected"
    source = store.accounts()[0]["sources"][0]
    assert source["status"] == ("final" if origin == "mind" else "accepted")
    assert source["status_now"] == "rejected" and source["sha256"]
    assert store.accounts()[0]["selection"]["shown"] is True
    assert [store.get(r["id"]) for r in originals] == originals

    interpreted = store.interpreted()
    store.index_path.unlink()
    assert store.interpreted() == interpreted
    assert store.sealed_row_refs("r") == {"other-owner-request"}
    assert [store.get(r["id"]) for r in originals] == originals  # bytes, sequences and lead metadata
    after = store.log_path.read_bytes()
    for accepted in (False, True):
        refused = store.decide(target["id"], accepted, MIND, "try the same record again")
        assert refused.reason == "invalid" and refused.conflict_ids == (withdrawn.record["id"],)
    assert store.log_path.read_bytes() == after
    assert page(store, "owner-request", "my-answer", text="A new telling of the same sources.").ok


@pytest.mark.parametrize("origin", ["mind", "accepted"])
@pytest.mark.parametrize("kind", ["page", "part"])
def test_withdrawal_requires_the_acting_part_first_and_unfolds_exact_members(tmp_path, origin, kind):
    store = ChronicleStore(tmp_path)
    first = page(store, "first-row").record
    if kind == "page":
        target = page(store, "target-row", at=1, author=MIND if origin == "mind" else LIGHT).record
    else:
        target = store.publish_part(room_id="r", text="The inner part.", member_ids=[first["id"]],
                                    author=MIND if origin == "mind" else LIGHT,
                                    expected_sequence=store.room_head("r")).record
    if origin == "accepted":
        assert store.decide(target["id"], True, MIND, "I adopt it").ok
    outer = store.publish_part(room_id="r", text="The outer part.", member_ids=[target["id"]],
                               author=MIND, expected_sequence=store.room_head("r")).record
    sealed = store.sealed_row_refs("r")
    before = store.log_path.read_bytes()
    blocked = store.decide(target["id"], False, MIND, "Withdraw the inner telling")
    assert (blocked.reason, blocked.conflict_ids) == ("already_folded", (outer["id"],))
    assert "withdraw that part first" in blocked.detail
    assert store.log_path.read_bytes() == before and store.sealed_row_refs("r") == sealed
    assert target["id"] in store.folded_members(outer["id"])
    assert store.decide(outer["id"], False, MIND, "Withdraw the outer part first").ok
    assert store.folded_members(outer["id"]) == []
    assert store.sealed_row_refs("r") == sealed  # Unfolding never unseals a member page.
    assert store.decide(target["id"], False, MIND, "Now withdraw the inner telling").ok
    assert store.folded_members(target["id"]) == []
    assert store.sealed_row_refs("r") == {"first-row"}
    assert store.interpret([first])[0]["folded_into"] is None
    refused = store.publish_part(room_id="r", text="Cannot fold a withdrawn record.", member_ids=[target["id"]],
                                 author=MIND, expected_sequence=store.room_head("r"))
    assert refused.reason == "invalid"
    view = store.interpreted()
    store.index_path.unlink()
    assert store.interpreted() == view
    assert store.folded_members(outer["id"]) == [] and store.acting_parts() == 0
    assert store.sealed_row_refs("r") == {"first-row"}
    assert store.publish_part(room_id="r", text="A new part can fold the surviving page.", member_ids=[first["id"]],
                              author=MIND, expected_sequence=store.room_head("r")).ok


@pytest.mark.parametrize("role", ["child", "nanny"])
@pytest.mark.parametrize("author_kind", ["mind", "helper"])
def test_delegated_focus_cannot_withdraw_through_either_store_entry(tmp_path, role, author_kind):
    store = ChronicleStore(tmp_path)
    target = page(store, "kept").record
    author = {"kind": author_kind, "task_id": "delegated", "focus": {"role": role}}
    before = store.log_path.read_bytes()
    assert store.decide(target["id"], False, author, "withdraw").reason == "not_integrator"
    assert store.publish([{"kind": "decision", "target_id": target["id"], "room_id": "r", "accepted": False,
                           "author": author, "reason": "withdraw"}]).reason == "not_integrator"
    assert store.log_path.read_bytes() == before and store.sealed_row_refs("r") == {"kept"}
    assert store.decide(target["id"], False, MIND, "The integrating mind withdraws").ok


def test_withdrawal_does_not_extend_to_other_record_kinds_or_rooms(tmp_path):
    store = ChronicleStore(tmp_path)
    target = page(store, "kept").record
    old = legacy(store, 0)
    saved_note = note(store)
    account = store.publish_account(text="My account.", sources=[target["id"]], author=MIND, room_id="r").record
    before = store.log_path.read_bytes()
    for record in (old, saved_note, account):
        assert store.decide(record["id"], False, MIND, "wrong kind").reason == "invalid"
    assert store.decide("absent", False, MIND, "not here").reason == "target_missing"
    assert store.publish([{"kind": "decision", "target_id": target["id"], "room_id": "elsewhere", "accepted": False,
                           "author": MIND, "reason": "wrong room"}]).reason == "invalid"
    assert store.log_path.read_bytes() == before
    assert store.decide(target["id"], False, MIND, "the right page").ok


def test_corrections_need_the_current_revision_and_refusals_carry_no_text(tmp_path):
    store = ChronicleStore(tmp_path)
    base = note(store, "original")
    first = store.correct(base["id"], "correction 1", MIND)
    assert first.ok
    required = store.correct(base["id"], "correction 2", MIND)
    assert (required.reason, required.current_revision, required.record) == (
        "revision_required", first.record["id"], None)
    assert "correction 1" not in repr(required)
    stale = store.correct(base["id"], "correction 2", MIND, expected_revision=base["id"])
    assert (stale.reason, stale.current_revision) == ("revision_conflict", first.record["id"])
    assert "correction 1" not in repr(stale)
    second = store.correct(base["id"], "correction 2", MIND, expected_revision=first.record["id"])
    assert second.ok
    acting = store.room_records("r")[0]
    # The second correction does not hide the first: both stand under the original, in order, each signed.
    assert acting["current_text"] == (f"original\n\n{correction_line(first.record)}\ncorrection 1\n\n"
                                      f"{correction_line(second.record)}\ncorrection 2")
    assert acting["revision"] == second.record["id"]
    assert [fix["id"] for fix in acting["corrections"]] == [first.record["id"], second.record["id"]]
    assert store.correct("no-such-record", "x", MIND).reason == "target_missing"


def test_a_page_seals_a_set_so_interleaved_task_rows_stay_open(tmp_path):
    store = ChronicleStore(tmp_path)
    t1 = store.publish_page(room_id="r", text="Task T1", covers={"mode": "tasks", "rows": ["r1", "r3", "r5"],
                                                                  "stream_span": [0, 4]}, author=MIND)
    assert t1.ok and store.sealed_row_refs("r") == {"r1", "r3", "r5"}
    t2 = store.publish_page(room_id="r", text="Task T2", covers={"mode": "tasks", "rows": ["r2", "r4"],
                                                                  "stream_span": [1, 3]}, author=MIND)
    assert t2.ok and store.sealed_row_refs("r") == {"r1", "r2", "r3", "r4", "r5"}
    overlap = page(store, "r4", "r6", at=3)
    assert (overlap.reason, overlap.conflict_ids, overlap.record) == ("already_sealed", (t2.record["id"],), None)
    both = page(store, "r3", "r2", at=1)
    assert both.conflict_ids == (t1.record["id"], t2.record["id"])
    assert page(store, "r1", room="other").ok


def test_a_note_is_covered_by_reference_once(tmp_path):
    store = ChronicleStore(tmp_path)
    kept = note(store, "Open question for later")
    ref = "note:" + kept["id"]
    assert page(store, "row-1", ref).ok
    assert ref in store.sealed_row_refs("r")
    again = page(store, ref, at=9)
    assert again.reason == "already_sealed"
    assert store.write_note(room_id="r", task_id="t1", text="x", author=LIGHT).reason == "invalid"
    assert store.write_note(room_id="r", task_id="", text="x", author=MIND).reason == "invalid"


def test_a_candidate_page_sees_a_note_correction_earlier_in_the_same_transaction(tmp_path):
    store = ChronicleStore(tmp_path)
    ident = note(store)["id"]
    offer = page(store, f"note:{ident}", author=LIGHT, metadata={"candidate": True}).record
    before = store.log_path.read_bytes()
    result = store.publish([
        {"kind": "correction", "room_id": "r", "target_id": ident, "text": "Updated.", "author": MIND},
        {"kind": "decision", "room_id": "r", "target_id": offer["id"], "accepted": True, "reason": "read", "author": MIND}])
    assert (result.reason, result.conflict_ids) == ("revision_conflict", (ident,))
    assert store.log_path.read_bytes() == before and not store.sealed_row_refs("r")


def test_parts_fold_adjacent_records_of_one_level_once(tmp_path):
    store = ChronicleStore(tmp_path)
    p10 = page(store, "a10", at=10).record
    p20 = page(store, "a20", at=20).record
    p0 = page(store, "a0", at=0).record
    head = store.room_head("r")
    gap_in_order = store.publish_part(room_id="r", text="0 and 20", member_ids=[p0["id"], p20["id"]], author=MIND,
                                      expected_sequence=head)
    assert (gap_in_order.reason, gap_in_order.detail) == ("invalid", "members are adjacent in their room's order of "
                                                          f"unfolded records; records of that kind between them: 1, "
                                                          f"from {p10['id']} to {p10['id']}")
    part = store.publish_part(room_id="r", text="0 and 10", member_ids=[p10["id"], p0["id"]], author=MIND,
                              expected_sequence=head)
    assert part.ok and part.record["covers"]["member_ids"] == [p0["id"], p10["id"]]
    assert part.record["covers"]["stream_span"] == [0, 10]
    refold = store.publish_part(room_id="r", text="10 and 20", member_ids=[p10["id"], p20["id"]], author=MIND,
                                expected_sequence=store.room_head("r"))
    assert (refold.reason, refold.conflict_ids) == ("already_folded", (part.record["id"],))
    kinds = store.publish_part(room_id="r", text="mixed", member_ids=[p20["id"], note(store)["id"]], author=MIND,
                               expected_sequence=store.room_head("r"))
    assert kinds.reason == "invalid"
    assert {r["id"]: r["folded_into"] for r in store.pages_of_room("r") if r["kind"] == "page"} == {
        p0["id"]: part.record["id"], p10["id"]: part.record["id"], p20["id"]: None}
    old = [legacy(store, block) for block in (2, 0, 1)]
    from_legacy = store.publish_part(room_id="r", text="blocks 0-1", member_ids=[old[1]["id"], old[2]["id"]],
                                     author=MIND, expected_sequence=store.room_head("r"))
    assert from_legacy.ok
    second = store.publish_part(room_id="r", text="20 alone", member_ids=[p20["id"]], author=MIND,
                                expected_sequence=store.room_head("r"))
    assert second.ok
    # A wide gap names its count and its two ends, never the records between them.
    wide = [page(store, f"w{at}", room="w", at=at).record["id"] for at in range(30)]
    refused = store.publish_part(room_id="w", text="ends", member_ids=[wide[0], wide[-1]], author=MIND,
                                 expected_sequence=store.room_head("w")).detail
    assert refused.endswith(f"records of that kind between them: 28, from {wide[1]} to {wide[-2]}")
    assert not any(ident in refused for ident in wide[2:-2]) and wide[0] not in refused
    # Members named out of order, and two gaps: the count is of the records that are not members, the ends the first
    # and last of those (a member between them is no gap).
    def refusal(*members):
        return store.publish_part(room_id="w", text="gaps", member_ids=[wide[n] for n in members], author=MIND,
                                  expected_sequence=store.room_head("w")).detail
    assert refusal(3, 1).endswith(f"records of that kind between them: 1, from {wide[2]} to {wide[2]}")
    assert refusal(5, 0, 2).endswith(f"records of that kind between them: 3, from {wide[1]} to {wide[4]}")
    of_parts = store.publish_part(room_id="r", text="story so far", member_ids=[part.record["id"], second.record["id"]],
                                  author=MIND, expected_sequence=store.room_head("r"))
    assert of_parts.ok
    assert store.publish_part(room_id="r", text="again", member_ids=[second.record["id"]], author=MIND,
                              expected_sequence=store.room_head("r")).reason == "already_folded"


def test_rejected_drafts_cannot_be_members_and_a_rejected_part_unfolds(tmp_path):
    store = ChronicleStore(tmp_path)
    mine = page(store, "a", at=0).record
    draft = page(store, "b", at=1, author=LIGHT).record
    assert store.decide(draft["id"], False, MIND, "wrong").ok
    with_rejected = store.publish_part(room_id="r", text="x", member_ids=[mine["id"], draft["id"]], author=MIND,
                                       expected_sequence=store.room_head("r"))
    assert with_rejected.reason == "invalid" and "rejected" in with_rejected.detail
    other = page(store, "c", at=2).record
    helper_part = store.publish_part(room_id="r", text="Light's fold", member_ids=[mine["id"], other["id"]],
                                     author=LIGHT, expected_sequence=store.room_head("r"))
    assert helper_part.ok and store.room_records("r")[-1]["status"] == "draft"
    assert {r["folded_into"] for r in store.pages_of_room("r") if r["kind"] == "page"} == {helper_part.record["id"]}
    assert store.decide(helper_part.record["id"], False, MIND, "loses the owner's words").ok
    refolded = store.publish_part(room_id="r", text="My fold", member_ids=[mine["id"], other["id"]], author=MIND,
                                  expected_sequence=store.room_head("r"))
    assert refolded.ok


def test_a_folded_draft_is_rejected_only_after_its_part_and_an_unfolded_one_at_once(tmp_path):
    store = ChronicleStore(tmp_path)
    first = page(store, "r1", "r2", at=0, author=LIGHT).record
    second = page(store, "r3", at=2, author=LIGHT).record
    loose = page(store, "r9", at=9, author=LIGHT).record
    # An unfolded draft is rejected at once and its rows are open again.
    assert store.decide(loose["id"], False, MIND, "wrong arc").ok
    assert store.sealed_row_refs("r") == {"r1", "r2", "r3"}
    fold = store.publish_part(room_id="r", text="Light's fold", member_ids=[first["id"], second["id"]], author=LIGHT,
                              expected_sequence=store.room_head("r"))
    assert fold.ok
    # A folded draft would stop acting inside an acting part: refused with the part's id, rows still sealed.
    folded = store.decide(first["id"], False, MIND, "loses the owner's words")
    assert (folded.ok, folded.reason, folded.conflict_ids) == (False, "already_folded", (fold.record["id"],))
    assert store.sealed_row_refs("r") == {"r1", "r2", "r3"}
    assert store.publish_page(room_id="r", text="mine", covers=covers("r1", "r2"), author=MIND).reason == "already_sealed"
    # Rejecting the part first unfolds it; then the draft is rejected and its rows reopen.
    assert store.decide(fold.record["id"], False, MIND, "folds a wrong draft").ok
    assert store.decide(first["id"], False, MIND, "loses the owner's words").ok
    assert store.sealed_row_refs("r") == {"r3"}
    assert store.publish_page(room_id="r", text="mine", covers=covers("r1", "r2"), author=MIND).ok
    # Accepting a folded draft unfolds nothing and passes.
    mine = store.publish_part(room_id="r", text="my fold", member_ids=[second["id"]], author=MIND,
                              expected_sequence=store.room_head("r"))
    assert mine.ok and store.decide(second["id"], True, MIND, "faithful").ok


def test_a_part_carries_its_members_period_from_pages_and_from_legacy_raw_ranges(tmp_path):
    store = ChronicleStore(tmp_path)

    def span(start, end):
        return {"start": f"2026-09-{start:02d}T00:00:00+00:00", "end": f"2026-09-{end:02d}T00:00:00+00:00",
                "incomplete": False}

    def section(block, raw_span, status="exact"):
        raw = {"status": status, "pos": [block * 10, block * 10 + 10] if raw_span else None, "first": None,
               "last": None, "ts_span": raw_span}
        result = store.publish([{"id": f"legacy-b{block:02d}-rr", "kind": "legacy", "room_id": "r",
                                 "text": f"retelling {block}", "author": LEGACY, "covers": {"room_id": "r", "raw_range": raw},
                                 "metadata": {"legacy_type": "summary", "legacy_block": block}}])
        assert result.ok, result
        return result.record["id"]

    # Legacy sections keep their period inside raw_range; the part reads it there.
    blocks = [section(0, span(1, 2)), section(1, span(3, 4))]
    of_legacy = store.publish_part(room_id="r", text="blocks 0-1", member_ids=blocks, author=MIND,
                                   expected_sequence=store.room_head("r"))
    assert of_legacy.ok and of_legacy.record["covers"]["stream_span"] == [0, 20]
    assert of_legacy.record["covers"]["ts_span"] == {"start": "2026-09-01T00:00:00+00:00",
                                                     "end": "2026-09-04T00:00:00+00:00", "incomplete": False}
    # A section whose range is unknown leaves the part's period incomplete, never invented.
    unknown = [section(2, span(5, 6)), section(3, None, status="unknown")]
    partial = store.publish_part(room_id="r", text="blocks 2-3", member_ids=unknown, author=MIND,
                                 expected_sequence=store.room_head("r"))
    assert partial.ok and partial.record["covers"]["ts_span"] == {
        "start": "2026-09-05T00:00:00+00:00", "end": "2026-09-06T00:00:00+00:00", "incomplete": True}
    # Pages keep their period in covers, as before.
    pages = [store.publish_page(room_id="r", text=f"p{n}", covers={**covers(f"a{n}", at=40 + n), "ts_span": span(n, n)},
                                author=MIND).record["id"] for n in (7, 8)]
    of_pages = store.publish_part(room_id="r", text="pages", member_ids=pages, author=MIND,
                                  expected_sequence=store.room_head("r"))
    assert of_pages.ok and of_pages.record["covers"]["ts_span"] == {
        "start": "2026-09-07T00:00:00+00:00", "end": "2026-09-08T00:00:00+00:00", "incomplete": False}


def test_room_head_guards_publication_without_a_lock_across_reasoning(tmp_path):
    store = ChronicleStore(tmp_path)
    seen = store.room_head("r")
    assert seen == 0
    b = page(store, "b1", text="Writer B's page")
    assert b.ok and b.current_head == b.record["sequence"] == store.room_head("r")
    stale = page(store, "a1", at=5, expected_sequence=seen)
    assert (stale.reason, stale.current_head, stale.conflict_ids, stale.record) == (
        "revision_conflict", b.record["sequence"], (b.record["id"],), None)
    assert "Writer B" not in repr(stale)
    fresh = page(store, "a1", at=5, expected_sequence=stale.current_head)
    assert fresh.ok and fresh.current_head == fresh.record["sequence"]
    assert page(store, "c1", at=7).ok
    head = store.room_head("r")
    no_base = store.publish_part(room_id="r", text="fold", member_ids=[b.record["id"]], author=MIND,
                                 expected_sequence=None)
    assert (no_base.reason, no_base.current_head) == ("revision_required", head)
    old_base = store.publish_part(room_id="r", text="fold", member_ids=[b.record["id"]], author=MIND,
                                  expected_sequence=seen)
    assert old_base.reason == "revision_conflict" and old_base.current_head == head
    stale_fix = store.correct(b.record["id"], "B, corrected", MIND, expected_sequence=seen)
    assert stale_fix.reason == "revision_conflict" and stale_fix.current_head == head
    assert store.correct(b.record["id"], "B, corrected", MIND, expected_sequence=head).ok
    assert store.publish_part(room_id="r", text="fold", member_ids=[b.record["id"]], author=MIND,
                              expected_sequence=store.room_head("r")).ok


def test_marks_do_not_move_the_head_but_member_corrections_and_decisions_do(tmp_path):
    store = ChronicleStore(tmp_path)
    member = page(store, "m1").record
    head = store.room_head("r")
    mark = store.mark({"kind": "chronicle", "id": member["id"]}, "Remember", MIND, room_id="r").record
    assert store.set_mark_view(mark["id"], "meaning", MIND, "Keep only the meaning").ok
    assert store.release_mark(mark["id"], MIND, "Done").ok
    assert store.room_head("r") == head
    assert page(store, "m2", at=1, expected_sequence=head).ok
    head = store.room_head("r")
    fix = store.correct(member["id"], "Member, corrected", MIND)
    assert fix.ok and fix.current_head == store.room_head("r") > head
    moved = page(store, "m3", at=2, expected_sequence=head)
    assert moved.conflict_ids == (fix.record["id"],)
    head = store.room_head("r")
    draft = page(store, "m4", at=3, author=LIGHT).record
    head_after_draft = store.room_head("r")
    decision = store.decide(draft["id"], True, MIND, "Right")
    assert decision.ok and store.room_head("r") > head_after_draft > head
    assert page(store, "m5", at=4, expected_sequence=head_after_draft).conflict_ids == (decision.record["id"],)


def test_quotes_are_verified_through_the_injected_resolver_before_the_lock(tmp_path):
    store = ChronicleStore(tmp_path)
    rows = {"row:1@t1#aaaaaaaaaaaa": ("The owner said: ship it on Friday", "human"),
            "row:1@t2#bbbbbbbbbbbb": ("I will ship it on Friday", "ouroboros")}

    def resolver(address):
        assert not store.lock_path.exists(), "the resolver read chat rows under the publication lock"
        return rows.get(address)

    owner = {"address": "row:1@t1#aaaaaaaaaaaa", "text": "ship it on Friday", "speaker": "human"}
    good = page(store, "q1", quotes=[owner], quote_resolver=resolver)
    assert good.ok and good.record["quotes"] == [owner]
    for bad in ({**owner, "text": "ship it on Monday"},
                {"address": "row:1@t2#bbbbbbbbbbbb", "text": "ship it", "speaker": "human"},
                {**owner, "address": "row:1@t9#cccccccccccc"}):
        refused = page(store, "q2", at=1, quotes=[owner, bad], quote_resolver=resolver)
        assert refused.reason == "quote_mismatch" and refused.detail.startswith("quotes[1]")
    assert page(store, "q2", at=1, quotes=[owner]).reason == "quote_mismatch"
    smuggled = store.publish([{"kind": "page", "room_id": "r", "text": "x", "author": MIND, "quotes": [owner],
                               "covers": covers("q3", at=3)}])
    assert smuggled.reason == "quote_mismatch"
    assert page(store, "q2", at=1).ok
    assert store.log_path.read_bytes().count(b"\n") == 2


def test_a_quote_is_exact_up_to_emphasis_markers_and_a_changed_word_is_refused(tmp_path):
    """A helper that copied a row's words without its bold is not refused; any other change still is,
    with the same refusal. The markers are set aside on both sides; underscores inside a word are no marker."""
    store = ChronicleStore(tmp_path)
    rows = {"row:1@t1#aaaaaaaaaaaa": ("This removes the product fork, **but not** the red checks; call memory_read.",
                                      "ouroboros"),
            "row:1@t2#bbbbbbbbbbbb": ("This removes the product fork, but not the red checks.", "ouroboros")}
    resolver = rows.get

    def quote(address, text):
        return {"address": address, "text": text, "speaker": "ouroboros"}

    bold, plain = "row:1@t1#aaaaaaaaaaaa", "row:1@t2#bbbbbbbbbbbb"
    for kept in (quote(bold, "the product fork, **but not** the red"), quote(bold, "the product fork, but not the red"),
                 quote(bold, "fork, *but not* the"), quote(plain, "the product fork, **but not** the red"),
                 quote(bold, "call memory_read.")):
        assert store_verify(kept, resolver) is None, kept
    for changed in (quote(bold, "the product fork, but now the red"), quote(bold, "the product fork but not the red"),
                    quote(bold, "the red checks, but not"), quote(bold, "call memoryread."),
                    quote(plain, "the product fork, **but not** the green")):
        refused = store_verify(changed, resolver)
        assert (refused.reason, refused.detail) == ("quote_mismatch",
                                                    "quotes[0]: the text is not an exact substring of that row"), changed
    published = page(store, "q1", quotes=[quote(bold, "the product fork, but not the red")], quote_resolver=resolver)
    assert published.ok and published.record["quotes"][0]["text"] == "the product fork, but not the red"


def test_an_agent_notes_words_are_quotable_under_the_agent_speaker():
    from ouroboros.chronicle_quotes import SPEAKERS, quote_refusal

    assert "agent" in SPEAKERS  # the tool's speaker enum derives from this set
    body = "The example comparison is ready."
    resolver = lambda _address: (body, "agent")
    assert quote_refusal([{"address": "a", "text": "comparison is ready", "speaker": "agent"}], resolver) is None
    for speaker in ("human", "ouroboros", "host"):
        reason = quote_refusal([{"address": "a", "text": body, "speaker": speaker}], resolver)
        assert reason and reason[0] == "quote_mismatch" and "spoken by agent" in reason[1]


def store_verify(quote, resolver):
    from ouroboros.chronicle_store import verify_quotes

    return verify_quotes([quote], resolver)


def test_mark_targets_are_checked_inside_the_publication(tmp_path):
    store = ChronicleStore(tmp_path)
    kept = note(store, "The owner chose the narrow fix")
    missing = store.mark({"kind": "chronicle", "id": "gone"}, "x", MIND, room_id="r")
    assert (missing.reason, missing.conflict_ids) == ("target_missing", ("gone",))
    wrong = store.mark({"kind": "chronicle", "id": kept["id"]}, "x", MIND, room_id="r", quote="wide fix")
    assert wrong.reason == "quote_mismatch"
    right = store.mark({"kind": "chronicle", "id": kept["id"]}, "Why", MIND, room_id="r", quote="narrow fix")
    assert right.ok
    assert store.mark({"kind": "chronicle", "id": kept["id"]}, "Why", MIND, room_id="r", scope="world").reason == "invalid"
    assert store.set_mark_view("unknown", "meaning", MIND, "x").reason == "target_missing"
    assert store.set_mark_view(right.record["id"], "loud", MIND, "x").reason == "invalid"
    assert store.set_mark_view(right.record["id"], "meaning", MIND, "Meaning is enough").ok
    assert store.active_marks("r")[0]["visibility"] == "meaning"


def test_rebuilt_index_has_the_same_rows_folds_sequences_and_page_order(tmp_path):
    store = ChronicleStore(tmp_path)
    late = page(store, "x5", "x6", at=5).record
    early = page(store, "x0", at=0).record
    kept = note(store, "note")
    page(store, "x9", "note:" + kept["id"], at=9)
    draft = page(store, "x3", at=3, author=LIGHT).record
    store.decide(draft["id"], False, MIND, "no")
    store.publish_part(room_id="r", text="fold", member_ids=[early["id"], late["id"]], author=MIND,
                       expected_sequence=store.room_head("r"))
    store.correct(late["id"], "late, corrected", MIND)

    def snapshot():
        derived = ([(r["id"], r["sequence"]) for r in store.records()],
                   [r["id"] for r in store.pages_of_room("r")], store.sealed_row_refs("r"), store.room_head("r"))
        # closed here: from CPython 3.12 a dropped connection stays open until garbage collection,
        # and Windows cannot unlink a file that is still open
        with closing(sqlite3.connect(store.index_path)) as db:
            tables = {name: sorted(db.execute(f"SELECT * FROM {name}"))
                      for name in ("page_rows", "folded", "active_marks")}
        return tables, derived

    before = snapshot()
    assert [r["id"] for r in store.pages_of_room("r") if r["kind"] == "page"][:2] == [early["id"], late["id"]]
    store.index_path.unlink()
    assert snapshot() == before


def test_index_schema_is_version_five_and_an_index_of_either_four_or_a_foreign_one_replays_the_journal(tmp_path):
    """Two bodies numbered their index 4: one that knew a telling's claims (``held_by``) and no placed late review,
    one the reverse. This body's index is 5, and it trusts neither of them, nor one from before both (3), nor a
    foreign number: each replays the journal once and ends with both projections, the claims and the mark's room."""
    import hashlib

    store = ChronicleStore(tmp_path)
    kept = page(store, "a1", room="a").record
    told = telling(store, rooms={"a": ["a2"]}, over=[kept["id"]]).record
    host = {"kind": "host", "operation": "late_review"}
    words = "The reviewer's late words, placed where its work lives."
    late = store.publish([{"kind": "mark", "room_id": "", "target_ref": {"kind": "task", "id": "t9"}, "text": "a late review waits",
                           "author": host, "scope": "room", "visibility": "full",
                           "review": {"placement_text": {"sha256": hashlib.sha256(words.encode()).hexdigest()}}}]).record
    assert store.publish([{"kind": "mark_place", "target_id": late["id"], "room_id": "7", "author": host, "text": words}]).ok
    claims = _index_tables(store, "page_rows", "held_by")
    assert claims["held_by"] == [[kept["id"], told["id"]]] and ["a", told["id"], "a2"] in claims["page_rows"]

    def placed():
        return [(mark["id"], mark["room_id"], mark["text"]) for mark in store.active_marks("7", include_global=False)]

    assert placed() == [(late["id"], "7", words)] and store.active_marks("", include_global=False) == []
    with closing(sqlite3.connect(store.index_path)) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 5
        names = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"records", "state", "active_marks", "page_rows", "folded", "tail_rows", "told", "held_by"} <= names

    def leave(version, *statements):
        with closing(sqlite3.connect(store.index_path)) as db:
            for sql, args in statements:
                db.execute(sql, args)
            db.execute(f"PRAGMA user_version={version}")
            db.commit()

    no_claims = (("DELETE FROM held_by", ()), ("DELETE FROM page_rows WHERE page_id=?", (told["id"],)))
    unplaced = (("UPDATE active_marks SET room='', body=? WHERE id=?",
                 (json.dumps({**late, "sequence": late.get("sequence")}), late["id"])),)
    for version, left in ((4, no_claims),  # the four that placed late reviews and knew no telling
                          (4, unplaced),  # the four that knew a telling and left a late review roomless
                          (3, (*no_claims, *unplaced)), (7, ())):
        leave(version, *left)
        assert store.holder_of(kept["id"]) == told["id"] and store.sealed_row_refs("a") == {"a1", "a2"}, version
        assert _index_tables(store, "page_rows", "held_by") == claims and placed() == [(late["id"], "7", words)], version
        assert store.get(kept["id"])["sequence"] == kept["sequence"]
        with closing(sqlite3.connect(store.index_path)) as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == 5
    # The other direction: this body's own number is read as it stands, without a replay.
    leave(5, *no_claims)
    assert store.holder_of(kept["id"]) is None and store.sealed_row_refs("a") == {"a1"}


def test_scan_state_merges_by_top_level_key(tmp_path):
    store = ChronicleStore(tmp_path)
    assert store.publish([], scan_state={"legacy_frontier": {"pos": 12400, "status": "exact"}}).ok
    assert store.publish([], scan_state={"fallback_refusals": [{"room_id": "1"}]}).ok
    merged = {"legacy_frontier": {"pos": 12400, "status": "exact"}, "fallback_refusals": [{"room_id": "1"}]}
    assert store.scan_state() == merged
    before = store.log_path.read_bytes()
    assert store.publish([], scan_state={"legacy_frontier": {"pos": 12400, "status": "exact"}}).reason == "unchanged"
    assert store.log_path.read_bytes() == before
    store.index_path.unlink()
    assert store.scan_state() == merged


def test_refusals_are_typed_results_and_append_nothing(tmp_path):
    store = ChronicleStore(tmp_path)
    good = note(store, "valid")
    before = store.log_path.read_bytes()
    cases = [
        [{"kind": "episode", "room_id": "r", "text": "x", "author": MIND}],
        [{"kind": "note", "room_id": "r", "task_id": "t1", "text": "x", "author": {"kind": "mind", "task_id": "t1"}}],
        [{"kind": "note", "room_id": "r", "task_id": "t1", "text": "x", "author": {"kind": "stranger"}}],
        [{"kind": "page", "room_id": "r", "text": "x", "author": MIND, "covers": {"rows": ["z"]}}],
        [{"kind": "page", "room_id": "r", "text": "x", "author": MIND, "covers": {"rows": ["z", "z"],
                                                                                    "stream_span": [0, 1]}}],
        [{"kind": "page", "room_id": "r", "text": " ", "author": MIND, "covers": covers("z")}],
        [{"kind": "page", "room_id": "r", "text": "x", "author": LEGACY, "covers": covers("z")}],
    ]
    for records in cases:
        result = store.publish(records)
        assert isinstance(result, PublishResult) and not result.ok and result.reason == "invalid", records
    assert page(store, "z", expected_sequence="7").reason == "invalid"
    assert store.log_path.read_bytes() == before
    assert store.publish([{"kind": "page", "room_id": "r", "text": "x", "author": MIND,
                           "covers": covers("z")}]).ok
    assert store.get(good["id"])["text"] == "valid"


def test_repeated_activation_returns_the_existing_receipt(tmp_path):
    store = ChronicleStore(tmp_path)
    receipt = {"id": "legacy-import-1", "kind": "activation", "room_id": "", "author": {"kind": "host"}}
    first = store.publish([receipt], scan_state={"legacy_frontier": {"pos": 1}})
    again = store.publish([{**receipt, "id": "legacy-import-2"}], scan_state={"legacy_frontier": {"pos": 9}})
    assert first.reason == "saved" and again.reason == "unchanged" and again.record["id"] == "legacy-import-1"
    assert store.activation()["id"] == "legacy-import-1"
    assert store.scan_state() == {"legacy_frontier": {"pos": 1}}
    assert store.room_head("") == 0


def test_an_account_freezes_source_versions_folds_nothing_and_a_selection_chooses_the_view(tmp_path):
    """An account over records of two rooms names the revision it read; that basis never changes while the
    sources go on being corrected, folded and decided locally; a later selection chooses the common view and
    the latest one per account acts. All of it replays from the journal alone."""
    from ouroboros.chronicle_store import body_sha256

    store = ChronicleStore(tmp_path)
    a1 = page(store, "a1", room="a", at=0).record
    a2 = page(store, "a2", room="a", at=1).record
    b1 = page(store, "b1", room="b", at=5).record
    fix = store.correct(a1["id"], "a1, corrected once", MIND)
    assert fix.ok
    # The revision read: the correction's; unnamed, the current one; a foreign one is refused with the current.
    g = store.publish_account(room_id="1", text="Across a and b.", sources=[{"id": a1["id"], "revision": fix.record["id"]},
                                                                         b1["id"]], author=MIND)
    assert g.ok and g.current_head is None and store.room_head("a") == fix.record["sequence"]
    assert g.record["sources"] == [
        {"id": a1["id"], "kind": "page", "room_id": "a", "revision": fix.record["id"], "sha256": body_sha256(store.get(a1["id"])),
         "status": "final"},
        {"id": b1["id"], "kind": "page", "room_id": "b", "revision": b1["id"], "sha256": body_sha256(store.get(b1["id"])),
         "status": "final"}]
    stale = store.publish_account(room_id="1", text="x", sources=[{"id": a1["id"], "revision": b1["id"]}], author=MIND)
    assert (stale.reason, stale.current_revision, stale.conflict_ids) == ("revision_conflict", fix.record["id"], (a1["id"],))
    # Provenance, not ownership: a1 is still unfolded, a local fold over a1+a2 passes, and a second account cites a1.
    assert store.get(a1["id"]) and all(r["folded_into"] is None for r in store.pages_of_room("a"))
    local = store.publish_part(room_id="a", text="a, told once", member_ids=[a1["id"], a2["id"]], author=MIND,
                               expected_sequence=store.room_head("a"))
    assert local.ok, local
    g2 = store.publish_account(room_id="1", text="a again.", sources=[a1["id"]], author=MIND)
    assert g2.ok and g2.record["sources"][0]["revision"] == fix.record["id"]
    again = store.correct(a1["id"], "a1, corrected twice", MIND, expected_revision=fix.record["id"])
    assert again.ok
    interpreted = {record["id"]: record for record in store.accounts()}
    first = interpreted[g.record["id"]]["sources"][0]
    assert (first["revision"], first["current_revision"], first["later_corrections"], first["folded_into"]) == (
        fix.record["id"], again.record["id"], [again.record["id"]], local.record["id"])
    assert first["revision_known"] is True and first["missing"] is False and first["status_now"] == "final"
    assert store.get(g.record["id"])["sources"][0]["revision"] == fix.record["id"]  # the journal's basis, unchanged
    assert interpreted[g.record["id"]]["selection"] is None
    # Selection: the latest acts; replaces names records of this chronicle; a withdrawal is one too.
    assert store.select_account(g.record["id"], replaces=[a1["id"]], author=MIND, reason="through it").ok
    later = store.select_account(g.record["id"], replaces=[local.record["id"], b1["id"]], author=MIND, reason="told once")
    assert later.ok and later.current_head is None
    chosen = {record["id"]: record["selection"] for record in store.accounts()}
    assert chosen[g.record["id"]]["id"] == later.record["id"] and chosen[g.record["id"]]["shown"] is True
    assert chosen[g.record["id"]]["replaces"] == [local.record["id"], b1["id"]] and chosen[g2.record["id"]] is None
    assert store.select_account(g.record["id"], replaces=[], author=MIND, reason="not now", shown=False).ok
    assert {r["id"]: r["selection"]["shown"] for r in store.accounts() if r["selection"]} == {g.record["id"]: False}
    # The journal alone rebuilds it all; the account lists in its room's records and corrects like any record.
    before = (store.accounts(), store.room_records("1"), store.room_head("a"), store.sealed_row_refs("a"))
    store.index_path.unlink()
    assert (store.accounts(), store.room_records("1"), store.room_head("a"), store.sealed_row_refs("a")) == before
    assert [r["kind"] for r in store.room_records("1")] == ["account", "account"]
    assert store.correct(g.record["id"], "Across a and b, said better.", MIND).ok
    assert store.accounts()[0]["current_text"].startswith("Across a and b.\n\n[correction ")


# --- a journal of the kinds that existed before ``telling`` reads exactly as it did -----------------------

# sha256 of ``_old_readings`` over ``_old_kinds``, taken on the store as it stood before the ``telling`` kind (the
# commit that added this pin changed no line of the store). A reader's answer for an old record moves it: that is the
# claim "existing readers keep their exact results on a journal that holds no telling", for the index and a capture.
OLD_KINDS_SHA256 = "7ea8513e793d173da554c611573828a3174796832e6cd2039d8fb3571a70d807"


def _fold(store, room, *members, author=MIND):
    result = store.publish_part(room_id=room, text=f"part over {len(members)} of {room}", member_ids=list(members),
                                author=author, expected_sequence=store.room_head(room))
    assert result.ok, result
    return result.record


def _account(store, text, sources, replaces=None, reason="told once"):
    result = store.publish_account(room_id="1", text=text, sources=sources, author=MIND)
    assert result.ok, result
    if replaces is not None:
        assert store.select_account(result.record["id"], replaces=replaces, author=MIND, reason=reason).ok
    return result.record


def _old_kinds(store):
    """Every kind and derived fact a journal could hold before ``telling``: legacy sections and a part over them,
    pages, nested parts, a conversation page, helper drafts accepted, rejected, pending, adopted and later withdrawn,
    a withdrawn page of the mind, a helper's part acting and one rejected, a sealed note, two corrections of one
    page, accounts shown, re-selected, withdrawn and never selected, one telling another, a page both folded into a
    part and replaced by an account (``p[0]``), marks seen, viewed and released, and a gap."""
    old = [legacy(store, block, room="a") for block in (0, 1)]
    era = _fold(store, "a", old[0]["id"], old[1]["id"])
    p = [page(store, f"a{n}", room="a", at=n).record for n in range(6)]
    inner = _fold(store, "a", p[0]["id"], p[1]["id"])
    outer = _fold(store, "a", inner["id"])
    accepted = page(store, "a10", room="a", at=10, author=LIGHT).record
    assert store.decide(accepted["id"], True, MIND, "matches the rows").ok
    rejected = page(store, "a11", room="a", at=11, author=LIGHT).record
    assert store.decide(rejected["id"], False, MIND, "not what happened").ok
    assert page(store, "a12", room="a", at=12, author=LIGHT, metadata={"candidate": True}).ok  # pending
    adopted = page(store, "a13", room="a", at=13, author=LIGHT, metadata={"candidate": True}).record
    assert store.decide(adopted["id"], True, MIND, "adopt").ok
    sealing = page(store, "note:" + note(store, "an open question", room="a")["id"], "a20", room="a", at=20).record
    first = store.correct(sealing["id"], "said better", MIND)
    assert first.ok and store.correct(sealing["id"], "said better still", MIND, expected_revision=first.record["id"]).ok
    withdrawn = page(store, "a30", room="a", at=30).record
    assert store.decide(withdrawn["id"], False, MIND, "the wrong outcome").ok
    assert _fold(store, "a", p[2]["id"], author=LIGHT)  # a helper's part, acting and undecided
    assert store.decide(_fold(store, "a", p[3]["id"], author=LIGHT)["id"], False, MIND, "loses the owner's words").ok
    b = [page(store, f"b{n}", room="b", at=n).record for n in range(2)]
    wide = store.publish_page(room_id="b", text="the conversation's page", author=MIND, covers={
        "mode": "conversation", "rows": ["b9", "c9"], "stream_span": [9, 9], "rooms": {"b": ["b9"], "c": ["c9"]}})
    assert wide.ok, wide
    one = _account(store, "Across a and b.", [inner["id"], b[0]["id"], accepted["id"],
                                              {"id": sealing["id"], "revision": first.record["id"]}],
                   replaces=[p[0]["id"], b[0]["id"]])
    two = _account(store, "b alone.", [b[1]["id"]], replaces=[b[1]["id"]])
    assert store.select_account(two["id"], replaces=[], author=MIND, reason="not now", shown=False).ok
    _account(store, "Never chosen.", [p[4]["id"]])
    _account(store, "Told once more.", [one["id"], p[5]["id"]], replaces=[one["id"], p[5]["id"]])
    assert store.correct(one["id"], "Across a and b, said better.", MIND).ok
    assert store.correct(b[0]["id"], "b0, corrected after the account", MIND).ok
    assert store.decide(accepted["id"], False, MIND, "withdrawn after the account").ok
    assert store.select_account(one["id"], replaces=[p[0]["id"], b[0]["id"], wide.record["id"]], author=MIND,
                                reason="it stands itself again").ok
    assert store.publish([{"id": "gap-b", "kind": "gap", "room_id": "b", "author": {"kind": "host"},
                           "metadata": {"source_gap": "test"}}]).ok
    seen = store.mark({"kind": "chronicle", "id": sealing["id"]}, "keep", MIND, room_id="a", quote="better").record
    assert store.set_mark_view(seen["id"], "meaning", MIND, "enough").ok
    assert store.mark({"kind": "task", "task_id": "t1"}, "for all", MIND, room_id="b", scope="global").ok
    gone = store.mark({"kind": "task", "task_id": "t1"}, "later", MIND, room_id="a").record
    assert store.release_mark(gone["id"], MIND, "done").ok
    return {"era": era["id"], "inner": inner["id"], "outer": outer["id"], "sealing": sealing["id"],
            "first_fix": first.record["id"], "dual": p[0]["id"], "one": one["id"]}


def _index_tables(store, *names):
    # closed here: a dropped connection stays open until garbage collection, and Windows cannot unlink an open file
    with closing(sqlite3.connect(store.index_path)) as db:
        return {name: sorted(map(list, db.execute(f"SELECT * FROM {name}"))) for name in names}


def _old_readings(store, named):
    """What every reader of the old kinds answers, and the three projections they read."""
    records, rooms = store.records(), ("a", "b", "c", "1")
    return {"interpret": store.interpret(records), "frozen": store.interpret(records, sources=False),
            "as_of": store.interpret([store.get(named["sealing"])], revision=named["first_fix"]),
            "room_records": {room: store.room_records(room) for room in rooms}, "story": store.room_records(None),
            "pages": {room: store.pages_of_room(room) for room in rooms}, "accounts": store.accounts(),
            "folded_members": {key: store.folded_members(named[key]) for key in ("era", "inner", "outer")},
            "sealed": {room: sorted(store.sealed_row_refs(room)) for room in rooms},
            "heads": {room: store.room_head(room) for room in rooms},
            "acting": [store.acting_pages(), store.acting_parts(), [row[:2] for row in store.waiting_drafts()]],
            "told": store.telling_selections([record["id"] for record in records]),
            "marks": store.active_marks(), "tables": _index_tables(store, "page_rows", "folded", "told")}


def test_a_journal_of_old_kinds_reads_exactly_as_before_the_telling(tmp_path, monkeypatch):
    fixed_ids_and_clock(monkeypatch)
    store = ChronicleStore(tmp_path)
    named = _old_kinds(store)
    outside = _old_readings(store, named)
    # The fixture holds what it claims to: a page folded and replaced, and each draft state.
    assert outside["tables"]["folded"] and [named["dual"], named["one"]] in [row[:2] for row in outside["tables"]["told"]]
    assert {r.get("status") for r in outside["interpret"]} >= {"final", "draft", "accepted", "rejected", "candidate"}
    with chronicle_store.capture(tmp_path):
        assert _old_readings(store, named) == outside
    store.index_path.unlink()
    assert _old_readings(store, named) == outside
    canonical = json.dumps(outside, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == OLD_KINDS_SHA256, len(canonical)


# --- a telling that stands over rows and records: one holder at a time ---------------------------------------

def _frozen(store, record, **changed):
    """A record's frozen source version as ``publish_telling`` and ``publish_account`` write it."""
    status = store.interpret([record])[0].get("status")
    return {"id": record["id"], "kind": record["kind"], "room_id": record["room_id"], "revision": record["id"],
            "sha256": chronicle_store.body_sha256(store.get(record["id"])), **({"status": status} if status else {}),
            **changed}


def _lines(store):
    return store.log_path.read_bytes().count(b"\n")


def test_a_telling_takes_free_rows_of_two_rooms_and_a_free_page_in_one_transaction(tmp_path):
    store = ChronicleStore(tmp_path)
    kept, free = page(store, "a1", room="a").record, page(store, "a9", room="a", at=9).record
    lines = _lines(store)
    told = telling(store, rooms={"a": ["a2", "a3"], "b": ["b1", "note:n1"]}, over=[kept["id"]])
    assert told.ok and told.reason == "saved" and _lines(store) == lines + 1
    record = told.record
    # The record as the journal holds it: rows each in their room, the page frozen as an account's source is.
    assert record == store.get(record["id"]) and body(record) == {
        "id": record["id"], "kind": "telling", "room_id": "1", "text": "told once", "author": MIND, "ts": record["ts"],
        "over": {"rooms": {"a": ["a2", "a3"], "b": ["b1", "note:n1"]}, "tellings": [_frozen(store, kept)]},
        "metadata": {}}
    assert store.sealed_row_refs("a") == {"a1", "a2", "a3", "a9"} and store.sealed_row_refs("b") == {"b1", "note:n1"}
    assert _index_tables(store, "held_by")["held_by"] == [[kept["id"], record["id"]]]
    assert (store.holder_of(kept["id"]), store.holder_of(free["id"]), store.holder_of(record["id"])) == (record["id"], None, None)
    # It moves its home room's head and gives its revision, as a page does; the rooms it took rows in keep theirs.
    assert (told.current_head, told.current_revision) == (record["sequence"], record["id"])
    assert store.room_head("1") == record["sequence"] and store.room_head("a") == free["sequence"]
    acting, held, standing = store.interpret([record, kept, free])
    assert acting["status"] == "final" and acting["folded_into"] is None and "held_by" not in acting
    source = acting["over"]["tellings"][0]
    assert (source["id"], source["held_by"], source["status"], source["status_now"]) == (kept["id"], record["id"], "final", "final")
    assert held["held_by"] == record["id"] and "held_by" not in standing  # only what a telling holds says so
    # The default story list is the view's and stays as it was; a telling is read where it is asked for by kind.
    assert store.room_records("1") == [] and [r["id"] for r in store.room_records("1", kinds=("telling",))] == [record["id"]]


def test_a_telling_stands_over_something_or_cites_what_it_stands_beside(tmp_path):
    store = ChronicleStore(tmp_path)
    read, taken = page(store, "a1", room="a").record, page(store, "a2", room="a", at=1).record
    rows = {"row:1@t1#aaaaaaaaaaaa": ("The owner said: ship it on Friday", "human")}
    owner = {"address": "row:1@t1#aaaaaaaaaaaa", "text": "ship it on Friday", "speaker": "human"}
    before = store.log_path.read_bytes()
    assert telling(store).reason == "invalid"  # over nothing, beside nothing
    assert telling(store, rooms={"a": []}).reason == "invalid" and telling(store, rooms={"a": ["a5", "a5"]}).reason == "invalid"
    assert telling(store, over=[read["id"]], cite=[read["id"]]).reason == "invalid"  # stood over or cited, not both
    assert telling(store, over=["absent"]).conflict_ids == ("absent",) and telling(store, cite=["absent"]).reason == "target_missing"
    assert telling(store, over=[note(store)["id"]]).reason == "invalid"  # a note is taken by ref, as a page takes it
    assert telling(store, rooms={"a": ["a5"]}, author={"kind": "host", "operation": "x"}).reason == "invalid"
    assert telling(store, rooms={"a": ["a5"]}, text=" ").reason == "invalid"
    assert telling(store, rooms={"a": ["a5"]}, quotes=[owner]).reason == "quote_mismatch"  # no resolver, no quote
    assert store.log_path.read_bytes().startswith(before) and _lines(store) == before.count(b"\n") + 1  # the note alone
    beside = telling(store, cite=[read["id"]])
    assert beside.ok and beside.record["cite"] == [_frozen(store, read)] and beside.record["over"] == {"rooms": {}, "tellings": []}
    assert store.holder_of(read["id"]) is None and store.sealed_row_refs("a") == {"a1", "a2"}  # a cited record keeps its place
    whole = telling(store, rooms={"a": ["a5"]}, over=[taken["id"]], cite=[read["id"]], quotes=[owner], quote_resolver=rows.get,
                    host_stamp={"t1": "completed"}, left={"unread": 2}, request=[{"to": "row:a5"}], metadata={"lead_rule": 1},
                    scope={"conversations": ["room:a"], "stream_span": [5, 5]})
    assert whole.ok and body(whole.record) == {
        "id": whole.record["id"], "kind": "telling", "room_id": "1", "text": "told once", "author": MIND,
        "ts": whole.record["ts"], "quotes": [owner], "host_stamp": {"t1": "completed"}, "metadata": {"lead_rule": 1},
        "over": {"rooms": {"a": ["a5"]}, "tellings": [_frozen(store, taken)], "left": {"unread": 2},
                 "request": [{"to": "row:a5"}], "scope": {"conversations": ["room:a"], "stream_span": [5, 5]}},
        "cite": [_frozen(store, read)]}  # what the writer says of what it left, was asked and stands over, verbatim
    assert telling(store, rooms={"a": ["a6"]}, scope=["room:a"]).reason == "invalid"  # the scope is an object or absent
    smuggled = store.publish([{**body(whole.record), "id": "by-hand", "over": {"rooms": {"a": ["a6"]}, "tellings": []}}])
    assert smuggled.reason == "quote_mismatch"  # the raw path verifies no quote, so it carries none
    forged = store.publish([{"kind": "telling", "room_id": "1", "text": "x", "author": MIND, "metadata": {},
                             "over": {"rooms": {}, "tellings": [_frozen(store, read, sha256="0" * 64)]}}])
    assert forged.reason == "invalid" and "the record's own" in forged.detail  # a hand-made reference is checked
    shown = store.interpret([whole.record])[0]
    assert shown["cite"][0]["current_revision"] == read["id"] and "held_by" not in shown["cite"][0]
    assert store.interpret([whole.record], sources=False)[0]["cite"] == whole.record["cite"]


def test_a_held_row_and_a_held_record_are_refused_with_their_holders_named(tmp_path):
    store = ChronicleStore(tmp_path)
    p = [page(store, f"a{n}", room="a", at=n).record for n in range(5)]
    first = telling(store, rooms={"a": ["a7"]}, over=[p[0]["id"]]).record
    fold = store.publish_part(room_id="a", text="a1 and a2", member_ids=[p[1]["id"], p[2]["id"]], author=MIND,
                              expected_sequence=store.room_head("a")).record
    account = store.publish_account(room_id="1", text="Across.", sources=[p[3]["id"]], author=MIND).record
    assert store.select_account(account["id"], replaces=[p[3]["id"], p[1]["id"]], author=MIND, reason="told").ok
    before = store.log_path.read_bytes()
    row = telling(store, rooms={"a": ["a7", "a8"]})
    assert (row.ok, row.reason, row.conflict_ids, row.record) == (False, "already_sealed", (first["id"],), None)
    for member, holders in ((p[0], (first["id"],)), (p[2], (fold["id"],)), (p[3], (account["id"],)),
                            (p[1], (fold["id"], account["id"]))):  # the last: folded and told, both holders named
        held = telling(store, rooms={"a": ["a9"]}, over=[member["id"]])
        assert (held.reason, held.conflict_ids, held.record) == ("already_held", holders, None), member
        assert "told" not in repr(held) and "page over" not in repr(held)  # ids, never text
    # The writers of old kinds meet the same holders: a page over a row a telling sealed, a part over a page it holds.
    assert page(store, "a7", room="a", at=7).conflict_ids == (first["id"],)
    part = store.publish_part(room_id="a", text="x", member_ids=[p[0]["id"]], author=MIND, expected_sequence=store.room_head("a"))
    assert (part.reason, part.conflict_ids) == ("already_held", (first["id"],))
    assert store.log_path.read_bytes() == before and store.sealed_row_refs("a") == {"a0", "a1", "a2", "a3", "a4", "a7"}
    # To take what is held one stands over its holder; what is free beside it is taken in the same telling.
    over = telling(store, rooms={"a": ["a8", "a9"]}, over=[first["id"], fold["id"], account["id"], p[4]["id"]])
    assert over.ok and [store.holder_of(i) for i in (first["id"], fold["id"], account["id"], p[4]["id"], p[0]["id"])] == [
        over.record["id"]] * 4 + [first["id"]]
    # A record that does not act cannot be stood over; nor can the same holder be taken twice.
    gone = page(store, "a20", room="a", at=20).record
    assert store.decide(gone["id"], False, MIND, "wrong").ok and telling(store, over=[gone["id"]]).reason == "invalid"
    assert telling(store, over=[first["id"]]).conflict_ids == (over.record["id"],)


def test_a_selection_replaces_free_records_and_never_one_a_telling_holds(tmp_path):
    store = ChronicleStore(tmp_path)
    free, held = page(store, "a1", room="a").record, page(store, "a2", room="a", at=1).record
    told = telling(store, rooms={"a": ["a7"]}, over=[held["id"]], through_gist={"count": 0, "task_ids": []}).record
    assert told["over"]["through_gist"] == {"count": 0, "task_ids": []}  # the caller's account, kept verbatim
    assert store.row_holders({"a": ["a7", "a1", "a9"], "b": ["a7"]}) == {("a", "a7"): told["id"], ("a", "a1"): free["id"]}
    account = store.publish_account(room_id="1", text="Across.", sources=[free["id"], held["id"]], author=MIND).record
    before = store.log_path.read_bytes()
    refused = store.select_account(account["id"], replaces=[free["id"], held["id"]], author=MIND, reason="told")
    assert (refused.ok, refused.reason, refused.conflict_ids) == (False, "already_held", (told["id"],))
    assert store.log_path.read_bytes() == before and store.holder_of(free["id"]) is None
    # Over free records it works as it always did; standing over the holder is how the held one is taken; hiding
    # the account needs no free record at all.
    assert store.select_account(account["id"], replaces=[free["id"]], author=MIND, reason="told").ok
    assert store.holder_of(free["id"]) == account["id"] and store.holder_of(held["id"]) == told["id"]
    assert store.select_account(account["id"], replaces=[free["id"], told["id"]], author=MIND, reason="over the holder").ok
    assert store.select_account(account["id"], replaces=[held["id"]], author=MIND, reason="not now", shown=False).ok


def test_a_telling_over_a_telling_nests_and_the_walk_finds_the_leaves(tmp_path):
    store = ChronicleStore(tmp_path)
    named = _nested_tellings(store)
    lower, upper, fold, account = (named[key] for key in ("lower", "upper", "fold", "account"))
    p, b = named["pages"], named["b"]
    assert store.held_members(upper) == [lower, account, fold, p[2], b, p[0], p[1]]
    assert store.held_members(lower) == [fold, p[2], p[0], p[1]] and store.held_members(p[0]) == []
    assert {i: store.holder_of(i) for i in (upper, lower, account, fold, p[2], b, p[0], p[3])} == {
        upper: None, lower: upper, account: upper, fold: lower, p[2]: lower, b: account, p[0]: fold, p[3]: None}
    # A part's own walk is what it was: its folded members, and nothing for a telling, which folds nothing.
    assert store.folded_members(fold) == [p[0], p[1]] and store.folded_members(lower) == []
    nested = store.interpret([store.get(upper)])[0]["over"]["tellings"]
    assert [(src["id"], src["kind"], src["held_by"]) for src in nested] == [(lower, "telling", upper), (account, "account", upper)]


def _nested_tellings(store):
    """Pages of room a (two under a part), a page of room b told by a shown account, a telling over the part, a page
    and rows, and a telling over that telling and the account."""
    p = [page(store, f"a{n}", room="a", at=n).record["id"] for n in range(4)]
    fold = store.publish_part(room_id="a", text="a0 and a1", member_ids=p[:2], author=MIND,
                              expected_sequence=store.room_head("a")).record["id"]
    b = page(store, "b1", room="b").record["id"]
    account = store.publish_account(room_id="1", text="Across.", sources=[b], author=MIND).record["id"]
    assert store.select_account(account, replaces=[b], author=MIND, reason="told").ok
    lower = telling(store, rooms={"a": ["a7"], "b": ["b7"]}, over=[fold, p[2]], text="the lower telling")
    upper = telling(store, over=[lower.record["id"], account], cite=[p[3]], text="the upper telling")
    assert lower.ok and upper.ok, (lower, upper)
    return {"pages": p, "fold": fold, "b": b, "account": account, "lower": lower.record["id"], "upper": upper.record["id"]}


def test_withdrawing_a_telling_releases_its_rows_and_members_and_they_act_again(tmp_path):
    store = ChronicleStore(tmp_path)
    one, two = (page(store, f"a{n}", room="a", at=n).record for n in (1, 2))
    target = telling(store, rooms={"a": ["a5"], "b": ["b5"]}, over=[one["id"]], text="I told it wrongly.").record
    other = telling(store, rooms={"a": ["a6"]}, over=[two["id"]]).record
    child = {"kind": "mind", "task_id": "kid", "focus": {"role": "child"}}
    assert store.decide(target["id"], False, child, "withdraw").reason == "not_integrator"
    assert store.decide(target["id"], True, MIND, "it is mine already").reason == "invalid"
    before = store.log_path.read_bytes()
    withdrawn = store.decide(target["id"], False, WAKE, "It missed the owner's condition.")
    assert withdrawn.ok and store.log_path.read_bytes().startswith(before) and store.room_head("1") == withdrawn.record["sequence"]
    # Both tables let go of the withdrawn telling and of nothing else.
    assert _index_tables(store, "held_by")["held_by"] == [[two["id"], other["id"]]]
    assert store.sealed_row_refs("a") == {"a1", "a2", "a6"} and store.sealed_row_refs("b") == set()
    assert (store.holder_of(one["id"]), store.holder_of(two["id"])) == (None, other["id"])
    shown = store.interpret([target, one])
    assert shown[0]["status"] == "rejected" and "held_by" not in shown[1] and store.get(target["id"])["text"] == "I told it wrongly."
    assert store.room_records("1", kinds=("telling",)) == [store.interpret([other])[0]]
    for accepted in (False, True):  # a withdrawn telling stays withdrawn
        again = store.decide(target["id"], accepted, MIND, "again")
        assert (again.reason, again.conflict_ids) == ("invalid", (withdrawn.record["id"],))
    assert telling(store, over=[target["id"]]).reason == "invalid"
    # What it held acts at the top again: a new telling, or a part of the room, takes it.
    assert telling(store, rooms={"a": ["a5"], "b": ["b5"]}, over=[one["id"]], text="Told anew.").ok


def test_a_record_under_a_telling_is_corrected_or_withdrawn_and_the_telling_stays_acting(tmp_path):
    store = ChronicleStore(tmp_path)
    draft, mine = page(store, "a1", room="a", author=LIGHT).record, page(store, "a2", room="a", at=1).record
    inner = telling(store, rooms={"a": ["a5"]}, over=[draft["id"]], text="the inner telling").record
    outer = telling(store, over=[inner["id"], mine["id"]], text="the outer telling").record
    fixed = store.correct(mine["id"], "a2, said better", MIND)
    assert fixed.ok and store.decide(draft["id"], False, MIND, "not what happened").ok  # no "withdraw the holder first"
    assert store.sealed_row_refs("a") == {"a2", "a5"} and store.holder_of(draft["id"]) == inner["id"]
    below = store.interpret([inner])[0]
    assert below["status"] == "final" and below["held_by"] == outer["id"] and below["current_text"] == "the inner telling"
    assert (below["over"]["tellings"][0]["status"], below["over"]["tellings"][0]["status_now"]) == ("draft", "rejected")
    # The telling above is withdrawn from under its holder too, and that holder reads the change beside itself.
    assert store.decide(inner["id"], False, MIND, "it rested on a wrong draft").ok
    above = store.interpret([outer])[0]
    assert above["status"] == "final" and store.sealed_row_refs("a") == {"a2"} and store.holder_of(mine["id"]) == outer["id"]
    states = {src["id"]: src for src in above["over"]["tellings"]}
    assert (states[inner["id"]]["status"], states[inner["id"]]["status_now"]) == ("final", "rejected")
    assert states[mine["id"]]["later_corrections"] == [fixed.record["id"]] and states[mine["id"]]["revision"] == mine["id"]
    changed = {(change["source_id"], change["event"]["kind"]) for change in states[inner["id"]]["nested_changes"]}
    assert changed == {(draft["id"], "decision")}
    # A telling is corrected like any record: the correction stands under its words and never replaces them.
    fix = store.correct(outer["id"], "The outer telling, said better.", MIND)
    assert fix.ok and store.interpret([outer])[0]["current_text"] == (
        f"the outer telling\n\n{correction_line(fix.record)}\nThe outer telling, said better.")
    assert store.correct(outer["id"], "again", MIND).reason == "revision_required" and store.get(outer["id"])["text"] == "the outer telling"
    # A fold is still the other contract: a page inside an acting part is withdrawn only after that part.
    fold = store.publish_part(room_id="a", text="a part", member_ids=[page(store, "a9", room="a", at=9).record["id"]],
                              author=MIND, expected_sequence=store.room_head("a")).record
    assert store.decide(fold["covers"]["member_ids"][0], False, MIND, "x").conflict_ids == (fold["id"],)


def test_a_helpers_telling_over_another_helpers_record_is_an_offer_accepted_or_not(tmp_path):
    """A delegated helper's telling acts at once only over rows, notes, legacy sections and the drafts it signed
    itself. Another helper's record is the integrating mind's to place, whether the mind has decided on it or not:
    a telling over one is an offer and takes nothing. The Light writer, a helper without a delegated focus, keeps
    its reach."""
    store = ChronicleStore(tmp_path)
    other = {**CHILD, "task_id": "kid2", "focus": {"role": "child", "task_id": "kid2"}}
    mine = page(store, "a0", room="a", at=0).record
    accepted = store.publish_part(room_id="a", text="Light's part, accepted", member_ids=[mine["id"]], author=LIGHT,
                                  expected_sequence=store.room_head("a")).record
    assert store.decide(accepted["id"], True, MIND, "it reads well").ok
    undecided = page(store, "a3", room="a", at=3, author=other).record
    theirs = telling(store, rooms={"a": ["a4"]}, author=other, room="a").record
    assert store.decide(theirs["id"], True, MIND, "I take it").ok and store.interpret([theirs])[0]["status"] == "accepted"
    for target in (accepted, undecided, theirs):
        offer = telling(store, rooms={"a": [f"x-{target['id']}"]}, over=[target["id"]], author=CHILD, room="a",
                        text=f"over {target['id']}")
        assert offer.ok and offer.record["metadata"] == {"candidate": True}, target
        assert store.interpret([offer.record])[0]["status"] == "candidate"
        assert store.holder_of(target["id"]) is None and f"x-{target['id']}" not in store.sealed_row_refs("a")
        by_hand = store.publish([{**body(offer.record), "id": f"by-hand-{target['id']}", "metadata": {}}])
        assert by_hand.reason == "not_integrator" and store.get(f"by-hand-{target['id']}") is None
    assert store.holder_of(mine["id"]) == accepted["id"]  # the accepted part still holds the mind's page
    # The other direction: its own draft, an own draft the mind accepted, a legacy section and rows act at once.
    own = page(store, "a5", room="a", at=5, author=CHILD).record
    kept = page(store, "a6", room="a", at=6, author=CHILD).record
    assert store.decide(kept["id"], True, MIND, "kept").ok
    section = legacy(store, 1, room="a")
    acts = telling(store, rooms={"a": ["a7"]}, over=[own["id"], kept["id"], section["id"]], author=CHILD, room="a",
                   text="over my own")
    assert acts.ok and "candidate" not in (acts.record.get("metadata") or {})
    assert {store.holder_of(r["id"]) for r in (own, kept, section)} == {acts.record["id"]} and "a7" in store.sealed_row_refs("a")
    # Light has no delegated focus: over another helper's record and over the mind's it drafts at once, as its parts do.
    light = telling(store, over=[undecided["id"]], author=LIGHT, room="a", text="Light over a child's page")
    assert light.ok and store.interpret([light.record])[0]["status"] == "draft"
    assert store.holder_of(undecided["id"]) == light.record["id"]
    # One accepting decision of the mind makes an offer over the accepted part act.
    first = store.records(kinds=["telling"])
    offer = next(r for r in first if r["text"] == f"over {accepted['id']}")
    assert store.decide(offer["id"], True, MIND, "I take it").ok and store.holder_of(accepted["id"]) == offer["id"]


def test_a_helpers_telling_drafts_at_once_over_rows_and_offers_over_the_minds_record(tmp_path):
    store = ChronicleStore(tmp_path)
    mine = [page(store, f"a{n}", room="a", at=n).record for n in range(3)]
    own = page(store, "a5", room="a", at=5, author=CHILD).record
    draft = telling(store, rooms={"a": ["a7"]}, over=[own["id"]], author=CHILD, room="a").record
    # Over rows and its own draft it acts at once, a signed draft the mind has not met.
    assert store.interpret([draft])[0]["status"] == "draft" and store.holder_of(own["id"]) == draft["id"]
    assert "a7" in store.sealed_row_refs("a") and ("a", draft["ts"], draft["id"]) in store.waiting_drafts()
    # Over a record the mind wrote it is an offer: stored, signed, readable by id, and it takes nothing.
    offer = telling(store, rooms={"a": ["a8"]}, over=[mine[0]["id"]], author=CHILD, room="a")
    rival = telling(store, over=[mine[0]["id"]], author={**CHILD, "task_id": "kid2"}, room="a")  # two offers never collide
    assert offer.ok and rival.ok and offer.record["metadata"] == {"candidate": True}
    assert store.interpret([offer.record])[0]["status"] == "candidate" and store.get(offer.record["id"])["author"] == CHILD
    assert store.holder_of(mine[0]["id"]) is None and "a8" not in store.sealed_row_refs("a")
    assert [r["id"] for r in store.room_records("a", kinds=("telling",))] == [draft["id"]]
    assert [(room, ident) for room, _ts, ident in store.waiting_drafts()] == [("a", own["id"]), ("a", draft["id"])]  # no offer waits
    assert telling(store, over=[offer.record["id"]]).reason == "invalid"  # a pending offer does not act
    by_hand = store.publish([{**body(offer.record), "id": "by-hand", "metadata": {}}])
    assert by_hand.reason == "not_integrator" and store.get("by-hand") is None
    assert telling(store, rooms={"a": ["a9"]}, metadata={"candidate": True}).reason == "invalid"  # the mind offers nothing
    # The Light writer has no delegated focus: over the mind's page it drafts at once, as its parts do today.
    light = telling(store, over=[mine[1]["id"]], author=LIGHT, room="a")
    assert light.ok and store.interpret([light.record])[0]["status"] == "draft" and store.holder_of(mine[1]["id"]) == light.record["id"]
    # One accepting decision of the integrating mind projects the offer's claims, re-checking each holder then.
    assert store.decide(offer.record["id"], True, {"kind": "mind", "task_id": "kid", "focus": {"role": "child"}},
                        "mine").reason == "not_integrator"
    taken = page(store, "a8", room="a", at=8)  # the offer's row is sealed by another before the mind decides
    late = store.decide(offer.record["id"], True, MIND, "I take it")
    assert taken.ok and (late.reason, late.conflict_ids) == ("already_sealed", (taken.record["id"],))
    assert store.decide(taken.record["id"], False, MIND, "let the offer have the row").ok
    assert store.decide(offer.record["id"], True, MIND, "I take it").ok
    assert store.interpret([offer.record])[0]["status"] == "accepted" and store.holder_of(mine[0]["id"]) == offer.record["id"]
    assert "a8" in store.sealed_row_refs("a")
    second = store.decide(rival.record["id"], True, MIND, "this one too")
    assert (second.reason, second.conflict_ids) == ("already_held", (offer.record["id"],))
    assert store.interpret([rival.record])[0]["status"] == "candidate" and store.holder_of(mine[0]["id"]) == offer.record["id"]


def test_offers_are_taken_with_the_telling_over_them_in_one_transaction_or_not_at_all(tmp_path):
    store = ChronicleStore(tmp_path)
    mine = [page(store, f"a{n}", room="a", at=n).record for n in range(3)]
    offers = [telling(store, over=[mine[n]["id"]], author=CHILD, room="a", text=f"offer {n}").record for n in range(3)]
    before = store.log_path.read_bytes()
    assert telling(store, over=[offers[0]["id"]], accept=[offers[0]["id"]]).reason == "invalid"  # a decision has a reason
    assert telling(store, over=[mine[2]["id"]], accept=[offers[0]["id"]], accept_reason="taken").conflict_ids == (offers[0]["id"],)
    assert telling(store, over=[offers[0]["id"]], accept=["absent"], accept_reason="taken").reason == "target_missing"
    # Nothing at all when the telling itself is refused: the offer named with it stays an offer.
    held = telling(store, rooms={"a": ["a0"]}, over=[offers[0]["id"]], accept=[offers[0]["id"]], accept_reason="taken")
    assert (held.reason, held.conflict_ids) == ("already_sealed", (mine[0]["id"],))
    assert store.log_path.read_bytes() == before and store.interpret([offers[0]])[0]["status"] == "candidate"
    assert store.holder_of(mine[0]["id"]) is None
    took = dict(over=[offers[0]["id"], offers[1]["id"]], accept=[offers[0]["id"], offers[1]["id"]],
                accept_reason="taken into my telling", record_id="my-telling", text="what the children saw")
    first = telling(store, **took)
    assert first.ok and first.reason == "saved" and _lines(store) == before.count(b"\n") + 1
    written = json.loads(store.log_path.read_text(encoding="utf-8").splitlines()[-1])["records"]
    assert [(r["kind"], r["id"]) for r in written] == [
        ("decision", f"my-telling-takes-{offers[0]['id']}"), ("decision", f"my-telling-takes-{offers[1]['id']}"),
        ("telling", "my-telling")]
    assert [src["status"] for src in first.record["over"]["tellings"]] == ["accepted", "accepted"]  # as they stand under it
    assert store.held_members("my-telling") == [offers[0]["id"], offers[1]["id"], mine[0]["id"], mine[1]["id"]]
    assert store.interpret([offers[2]])[0]["status"] == "candidate" and store.holder_of(mine[2]["id"]) is None
    # The same record again is the first result, and the journal is not touched.
    after = store.log_path.read_bytes()
    again = telling(store, **took)
    assert (again.ok, again.reason, again.record) == (True, "unchanged", first.record) and store.log_path.read_bytes() == after
    assert telling(store, **{**took, "text": "other words"}).reason == "invalid"  # the id holds another record


def _telling_readings(store, named, ids):
    return {"interpreted": store.interpreted(), "tellings": store.interpreted(kinds=("telling",), sources=False),
            "story": {room: store.room_records(room, kinds=("page", "part", "telling", "account")) for room in ("a", "b", "1")},
            "holders": {ident: store.holder_of(ident) for ident in ids},
            "members": {ident: store.held_members(ident) for ident in ids},
            "folded": store.folded_members(named["fold"]), "drafts": store.waiting_drafts(),
            "sealed": {room: sorted(store.sealed_row_refs(room)) for room in ("a", "b")},
            "heads": {room: store.room_head(room) for room in ("a", "b", "1")},
            "acting": [store.acting_pages(), store.acting_parts()], "accounts": store.accounts()}


def test_a_journal_with_tellings_reads_the_same_from_the_index_a_capture_and_a_rebuild(tmp_path):
    store = ChronicleStore(tmp_path)
    named = _nested_tellings(store)
    draft = telling(store, rooms={"b": ["b8"]}, author=CHILD, room="b")
    offer = telling(store, over=[named["pages"][3]], author=CHILD, room="a")
    gone = telling(store, rooms={"a": ["a9"]}, text="withdrawn")
    assert draft.ok and offer.ok and store.decide(gone.record["id"], False, MIND, "wrong").ok
    assert store.correct(named["lower"], "the lower telling, corrected", MIND).ok
    ids = [record["id"] for record in store.records()] + ["absent"]
    tables = _index_tables(store, "page_rows", "held_by", "folded", "told")
    outside = _telling_readings(store, named, ids)
    assert all(tables.values()) and outside["drafts"] == [("b", draft.record["ts"], draft.record["id"])]
    entered, real = [], ChronicleStore._index
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ChronicleStore, "_index", lambda self: entered.append(1) or real(self))
        with chronicle_store.capture(tmp_path):
            assert _telling_readings(store, named, ids) == outside
    assert entered == [1]  # the capture's own read: every answer about a telling came from its one state
    store.index_path.unlink()  # the journal alone: the next read replays it into the same claims
    assert _telling_readings(store, named, ids) == outside
    assert _index_tables(store, "page_rows", "held_by", "folded", "told") == tables


def test_holder_of_keeps_todays_answers_for_the_records_of_old_kinds(tmp_path, monkeypatch):
    """Before a telling exists nothing is in ``held_by``: a folded record's holder is its part, also where an account
    replaces it too (the story drops what is folded before it looks at accounts), and every other record's is the
    account the story's own precedence names (``memory_view_account.told_by``), or nobody."""
    from ouroboros.memory_view_account import told_by

    fixed_ids_and_clock(monkeypatch)
    store = ChronicleStore(tmp_path)
    named = _old_kinds(store)
    ids = [record["id"] for record in store.records()]
    view, folds = told_by(store, ids), {member: part for member, part in _index_tables(store, "folded")["folded"]}
    assert folds[named["dual"]] == named["inner"] and view[named["dual"]] == named["one"]  # both stand in the journal
    assert store.holder_of(named["dual"]) == named["inner"]
    assert {ident: store.holder_of(ident) for ident in ids} == {ident: folds.get(ident) or view[ident] for ident in ids}
    assert view[named["one"]] is None and sum(1 for holder in view.values() if holder) >= 3  # a re-selected account stands
    with chronicle_store.capture(tmp_path):
        assert {ident: store.holder_of(ident) for ident in ids} == {ident: folds.get(ident) or view[ident] for ident in ids}
    assert store.held_members(named["one"]) == [ident for ident in ids if view[ident] == named["one"] and ident not in folds]


def _imports(module):
    imported = set()
    for node in ast.walk(ast.parse((REPO / "ouroboros" / module).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
    return imported


def test_store_imports_no_writer_view_or_model_code():
    store, rules = _imports("chronicle_store.py"), _imports("chronicle_rules.py")
    forbidden = ("ouroboros.consolidator", "ouroboros.room_consolidation", "ouroboros.chronicle_view", "ouroboros.llm")
    assert not [name for name in store | rules if name.startswith(forbidden)]
    assert {"ouroboros.platform_layer", "ouroboros.utils", "ouroboros.chronicle_rules"} <= store
    # The rules read the projection only through the store that inherits them: they never import it.
    assert not [name for name in rules if name.startswith("ouroboros.chronicle_store")]


@pytest.mark.parametrize("fault", ["permission", "disk I/O error", "no such table: locked"])
def test_only_a_lock_known_to_be_held_is_waited_for(tmp_path, monkeypatch, fault):
    ctx, store, _ids = _work(tmp_path)
    mine, pauses, tries, before = coverage._writing_store(ctx, tmp_path), _Pauses(monkeypatch), [], store.log_path.read_bytes()

    def no_lock(_path, *, outcome, **_options):
        tries.append(fault)
        outcome.update(reason=fault)

    def no_index(_db):
        tries.append(fault)
        raise sqlite3.OperationalError(fault)

    if fault == "permission":
        monkeypatch.setattr(chronicle_store, "acquire_exclusive_file_lock", no_lock)
    else:
        monkeypatch.setattr(chronicle_store, "backfill_page_views", no_index)
    with pytest.raises((TimeoutError, sqlite3.OperationalError)) as refused:
        mine.write_note(room_id="1", task_id="t1", text="lost", author=MIND)
    assert not isinstance(refused.value, ChronicleBusy) and tries == [fault] and not pauses.slept
    assert store.log_path.read_bytes() == before


@pytest.mark.parametrize("fault", [sqlite3.OperationalError("database is locked"),
                                   sqlite3.DatabaseError("database disk image is malformed")])
def test_a_write_that_reached_the_journal_is_never_repeated(tmp_path, monkeypatch, fault):
    ctx, store, _ids = _work(tmp_path)
    pauses, before = _Pauses(monkeypatch), len(store.log_path.read_bytes().splitlines())
    index = store.index_path.stat()

    def fail_after_the_append(_db, _key, _value):
        raise fault

    with monkeypatch.context() as patched:
        patched.setattr(ChronicleStore, "_set_state", staticmethod(fail_after_the_append))
        answer = json.loads(_memory_mark(ctx, task_id="task0001", text="appended"))
    assert answer["reason"] == "write_unconfirmed" and not pauses.slept
    assert os.path.samestat(index, store.index_path.stat())
    assert len(store.log_path.read_bytes().splitlines()) == before + 1
    assert [record["id"] for record in store.records() if record.get("text") == "appended"] == answer["record_ids"]


@pytest.mark.parametrize("after", ["index close", "publication unlock"])
def test_busy_during_cleanup_keeps_the_unconfirmed_id_and_never_replays(tmp_path, monkeypatch, after):
    ctx, store, _ids = _work(tmp_path)
    before, pauses = store.log_path.stat().st_size, _Pauses(monkeypatch)
    close = sqlite._StoreConnection.close

    def close_index(db):
        close(db)
        if store.log_path.stat().st_size > before:
            raise sqlite3.OperationalError("database is locked")

    def unlock(path, fd):
        release_exclusive_file_lock(path, fd)
        raise ChronicleBusy("publication lock busy")

    with monkeypatch.context() as fault:
        if after == "index close":
            fault.setattr(sqlite._StoreConnection, "close", close_index)
        else:
            fault.setattr(chronicle_store, "release_exclusive_file_lock", unlock)
        answer = json.loads(_chronicle_write(ctx, kind="note", text="once"))
    assert answer["reason"] == "write_unconfirmed" and not pauses.slept
    assert not store.lock_path.exists() and _can_begin(store)
    assert [record["id"] for record in store.records(kinds=["note"])] == answer["record_ids"]
