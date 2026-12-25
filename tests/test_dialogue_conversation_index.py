"""The disposable index of conversation ids (``ouroboros/dialogue_conversation_index.py``) and its reader path."""
from __future__ import annotations

import ast
import pathlib
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ouroboros import chat_chain, dialogue_conversation_index as dci, dialogue_import as di, dialogue_recall
from ouroboros import dialogue_store as ds, dialogue_word_index as dwi, maintenance, store
from ouroboros.tools.control_runtime import _chat_history
from tests import _source_scan
from tests._cost_meter import BOUNDARY, CostMeter
from tests._dialogue import import_all, resume_chat_import, rows, seed


def _row(minute, named, text="ordinary words", **transport):
    return {"ts": f"2026-11-01T{minute // 60:02d}:{minute % 60:02d}:00Z", "direction": "in", "chat_id": 1, "text": text,
            "transport": {"provider": "slack", "conversation_id": named, **transport}}


def _fill(root, *named):
    for minute, conversation in enumerate(named):
        ds.append(root, "chat", _row(minute, conversation, f"words {minute}"))


def _read(root, **query) -> str:
    return str(_chat_history(SimpleNamespace(drive_root=root, task_metadata={}, pending_events=[], task_id="t"), **query))


def _total(answer) -> int:
    found = re.match(r"Showing \d+ of (\d+) messages", answer)
    assert found or answer.startswith("(no messages matching query)"), answer
    return int(found.group(1)) if found else 0


def _table(root, name):
    with ds.transaction(root, write=False) as conn:
        return [tuple(record) for record in conn.execute(f"SELECT * FROM {name}")]


@pytest.fixture
def total(monkeypatch):
    """How many rows a query keeps, once the index alone has given the very answer of a pass over every row."""
    def both(root, **query) -> int:
        with monkeypatch.context() as patched:
            patched.setattr(chat_chain, "whole_stream", lambda *_args, **_kwargs: pytest.fail("every row was read"))
            indexed = _read(root, **query)
        with monkeypatch.context() as patched:
            patched.setattr(dci, "rows", lambda root, _conversation, *, upper: chat_chain.whole_stream(root, upper=upper))
            assert indexed == _read(root, **query), query
        return _total(indexed)

    return both


@pytest.fixture
def passes(monkeypatch):
    """The passes over every row, as they start."""
    seen, real = [], chat_chain.whole_stream
    monkeypatch.setattr(chat_chain, "whole_stream", lambda root, *, upper: seen.append(upper) or real(root, upper=upper))
    return seen


def test_every_stored_spelling_of_an_id_answers_as_the_whole_history_does(tmp_path, total):
    spelled = ["C7", " C7 ", "c7", "Г-7", "\udcff", 7, "7", 7.0, -1001240000000, 10**30, True, "True", 0, False, None, "",
               " ", ["C7"], {"id": "C7"}, 'q"\\\n7']
    line = '{"ts":"2026-10-01T00:00:00Z","direction":"in","chat_id":1,"text":"words","transport":%s}\n'
    seed(tmp_path, archives={"chat_20261001T000000.jsonl": [line % transport for transport in (
        '{"conversation_id":"A","conversation_id":"B"}', '{"conversation_id":1e400}', '{"conversation_id":"C\\u0037"}',
        '"C7"', '["C7"]', "null", "{}")]}, live={"chat": [{"ts": "2026-10-02T00:00:00Z", "text": "no transport"}]})
    import_all(tmp_path)
    _fill(tmp_path, *spelled)
    assert dci.run(tmp_path, lambda: False) == {"state": "done", "items": len(spelled) + 8}
    kept = {asked: total(tmp_path, conversation_id=asked) for asked in {*map(str, spelled), "A", "B", "inf", "absent"} if asked.strip()}
    assert kept == {"C7": 2, " C7 ": 2, "c7": 1, "Г-7": 1, "\udcff": 1, "7": 2, "7.0": 1, "-1001240000000": 1, str(10**30): 1,
                    "True": 2, "0": 0, "False": 0, "None": 0, "['C7']": 1, "{'id': 'C7'}": 1, 'q"\\\n7': 1,
                    "A": 0, "B": 1, "inf": 1, "absent": 0}
    # The other conditions, a part of a word among them, stay the predicate's.
    assert total(tmp_path, conversation_id="7", search="ORDS 5") == 1
    assert total(tmp_path, conversation_id="7", provider="telegram") == 0


@pytest.mark.parametrize("stored, asked, covered", [
    (["é"], "['é']", "['\\xe9']"),  # covered before an update to a Python whose Unicode tables print the letter
    ({"id": "\ue000"}, "{'id': '\\ue000'}", "{'id': '\ue000'}"),  # and before a return to one whose tables do not
], ids=("update", "rollback"))
def test_a_list_or_an_object_answers_whatever_python_covered_it(tmp_path, monkeypatch, total, stored, asked, covered):
    """``asked`` is its ``str`` in the Python that reads, ``covered`` in the one that ran the pass."""
    _fill(tmp_path, *["C1"] * 7, stored)
    with monkeypatch.context() as other:
        other.setattr(dci, "str", lambda value: str(value).replace(asked, covered), raising=False)
        dci.run(tmp_path, lambda: False)
    assert total(tmp_path, conversation_id=asked, search="ORDS") == 1


def test_the_index_answers_for_a_small_share_and_the_whole_pass_for_a_larger_one(tmp_path, monkeypatch, passes):
    _fill(tmp_path, *["C1"] * 3, *["C2"] * 9)
    assert _total(_read(tmp_path, conversation_id="C1")) == 3 and len(passes) == 1  # nothing covered yet
    dci.run(tmp_path, lambda: False)
    assert _total(_read(tmp_path, conversation_id="C1")) == 3 and len(passes) == 1
    assert _total(_read(tmp_path, conversation_id="C2")) == 9 and len(passes) == 2
    ds.append(tmp_path, "chat", _row(20, "C3"))  # an uncovered row is a candidate of every id
    assert _total(_read(tmp_path, conversation_id="C1")) == 3 and len(passes) == 3
    assert _total(_read(tmp_path, conversation_id="C3")) == 1 and len(passes) == 3
    _read(tmp_path, conversation_id="C3", date_from="2026-11-01")  # a date bound keeps its own reader
    assert len(passes) == 3
    for bound, whole in ((1, 3), (0, 4)):  # and never more candidates (one here) than the words reader takes by coordinate
        monkeypatch.setattr(dialogue_recall, "RECHECK_BOUND", bound)
        assert _total(_read(tmp_path, conversation_id="C3")) == 1 and len(passes) == whole


def _uncovered(root):
    covered = {seq for _conversation, seq in _table(root, "dc_row")}
    below = [entry.row["transport"]["conversation_id"] for entry in ds.iter_rows(root, "chat", upper=max(covered))
             if entry.row.get("transport") and entry.seq not in covered]
    return below


def test_a_row_of_an_older_body_imported_below_the_covered_ones_is_read(tmp_path, monkeypatch, total):
    """Its coordinate is reserved before newer rows are stored, its ordinal is given by the import after them."""
    def fresh():
        yield from (_row(minute, "C2") for minute in range(8))
        dci.run(tmp_path, lambda: False)

    resume_chat_import(tmp_path, monkeypatch, [_row(30, "delayed")], fresh())
    assert _uncovered(tmp_path) == ["delayed"]
    assert total(tmp_path, conversation_id="delayed") == 1
    dci.run(tmp_path, lambda: False)
    assert _uncovered(tmp_path) == [] and total(tmp_path, conversation_id="delayed") == 1


def test_an_archive_completed_after_a_later_one_is_read(tmp_path, total):
    seed(tmp_path, archives={f"chat_2026100{day}T000000.jsonl": [_row(day, f"archived {day}")] for day in (1, 2)},
         live={"chat": [_row(minute, "C2") for minute in range(8)]})
    di.cutover(tmp_path)
    di.import_segment(tmp_path, "chat", "chat_20261002T000000.jsonl")
    dci.run(tmp_path, lambda: False)
    di.import_segment(tmp_path, "chat", "chat_20261001T000000.jsonl")
    import_all(tmp_path)
    assert _uncovered(tmp_path) == ["archived 1"]
    assert total(tmp_path, conversation_id="archived 1") == total(tmp_path, conversation_id="archived 2") == 1
    dci.run(tmp_path, lambda: False)
    assert _uncovered(tmp_path) == [] and total(tmp_path, conversation_id="archived 1") == 1


def test_a_stopped_pass_resumes_and_an_overtaken_one_covers_nothing(tmp_path, monkeypatch, passes):
    monkeypatch.setattr(dci, "CHUNK_ROWS", 5)
    _fill(tmp_path, *(f"C{minute % 10}" for minute in range(20)))
    stops = iter((False, True))
    assert dci.run(tmp_path, lambda: next(stops)) == {"state": "pending", "items": 10}
    assert [mark for _segment, mark in _table(tmp_path, "dc_mark")] == [10] and dci.due(tmp_path, {}, {}, False)
    assert _total(_read(tmp_path, conversation_id="C3")) == 2 and len(passes) == 1  # half the rows are still candidates
    rows_at = ds.rows_at

    def rebuilt(*asked):  # between this pass's read and its write
        monkeypatch.setattr(ds, "rows_at", rows_at)
        dci.retire(tmp_path)
        with ds.transaction(tmp_path, write=True) as conn:
            for statement in dci._DDL:
                conn.execute(statement)
        return rows_at(*asked)

    monkeypatch.setattr(ds, "rows_at", rebuilt)
    assert dci.run(tmp_path, lambda: False) == {"state": "pending", "items": 0}
    assert _table(tmp_path, "dc_mark") == [] and _table(tmp_path, "dc_row") == []
    assert dci.run(tmp_path, lambda: False) == {"state": "done", "items": 20}
    assert _total(_read(tmp_path, conversation_id="C3")) == 2 and len(passes) == 1


def test_writers_go_on_while_the_index_is_built_and_no_row_is_lost(tmp_path, monkeypatch, total):
    """Another connection writes between a chunk's read and its write: a message arrives, an archive below the covered
    rows completes, a covered row and one of this very chunk are edited, and a message lands behind the last chunk. The
    pass holds none of them up. It covers each row it found and the message that came in time; the next pass covers the
    others alone, and until then every read proposes them."""
    monkeypatch.setattr(dci, "CHUNK_ROWS", 4)
    seed(tmp_path, archives={"chat_20261001T000000.jsonl": [_row(minute, "early") for minute in range(5)],
                             "chat_20261002T000000.jsonl": [_row(minute, f"archived {minute}") for minute in range(16)]},
         live={"chat": [_row(minute, f"live {minute}") for minute in range(16)]})
    di.cutover(tmp_path)
    di.import_segment(tmp_path, "chat", "chat_20261002T000000.jsonl")
    at, rows_at = {entry.row["transport"]["conversation_id"]: entry.seq for entry in ds.iter_rows(tmp_path, "chat")}, ds.rows_at
    acts = {1: lambda: ds.append(tmp_path, "chat", _row(40, "in time")),
            2: lambda: di.import_segment(tmp_path, "chat", "chat_20261001T000000.jsonl"),
            3: lambda: ds.revise_text(tmp_path, "chat", at["archived 0"], "edited words"),
            6: lambda: ds.revise_text(tmp_path, "chat", at["live 5"], "edited words"),
            9: lambda: ds.append(tmp_path, "chat", _row(41, "too late"))}
    chunks = []

    def beside(root, stream, seqs):
        chunks.append(len(seqs))
        stored = rows_at(root, stream, seqs)
        if act := acts.pop(len(chunks), None):
            writer.submit(act).result(60)
        return stored

    with ThreadPoolExecutor(1) as writer, monkeypatch.context() as patched:
        patched.setattr(ds, "rows_at", beside)
        assert dci.run(tmp_path, lambda: False) == {"state": "pending", "items": 33}
    assert chunks == [4] * 8 + [1] and not acts

    def answers():
        assert total(tmp_path, conversation_id="early") == 5 and total(tmp_path, conversation_id="archived 15") == 1
        assert [total(tmp_path, conversation_id=name) for name in ("in time", "too late")] == [1, 1]
        assert [total(tmp_path, conversation_id=name, search="edited") for name in ("archived 0", "live 5", "live 6")] == [1, 1, 0]

    assert _uncovered(tmp_path) == ["early"] * 5
    answers()
    assert dci.run(tmp_path, lambda: False) == {"state": "done", "items": 6}
    assert _uncovered(tmp_path) == [] and len(_table(tmp_path, "dc_row")) == 39
    answers()


def test_a_broken_index_costs_the_whole_pass_and_a_retired_one_leaves_the_pages(tmp_path, passes):
    _fill(tmp_path, *["C1"] * 3, *["C2"] * 9)
    dci.run(tmp_path, lambda: False)
    first = _read(tmp_path, conversation_id="C1", count=2)
    offset, snapshot = re.search(r"offset=(\d+), snapshot=(\w+)", first).groups()
    stored = rows(tmp_path)
    with ds.transaction(tmp_path, write=True) as conn:
        conn.execute("DROP TABLE dc_row")
        conn.execute("CREATE TABLE dc_row (conversation TEXT)")
    assert _total(_read(tmp_path, conversation_id="C1")) == 3 and len(passes) == 1
    dci.retire(tmp_path)
    with ds.transaction(tmp_path, write=False) as conn:
        assert not conn.execute("SELECT count(*) FROM sqlite_master WHERE name GLOB 'dc_*'").fetchone()[0]
    assert rows(tmp_path) == stored
    page = _read(tmp_path, conversation_id="C1", count=2, offset=int(offset), snapshot=snapshot)
    assert page.startswith("Showing 1 of 3 messages; 0 older remain.") and "words 0" in page and len(passes) == 2
    dci.run(tmp_path, lambda: False)
    with ds.transaction(tmp_path, write=True) as conn:
        conn.execute("DROP TABLE dc_mark")  # the rows alone vouch for nothing: the next pass starts over
    assert _total(_read(tmp_path, conversation_id="C1")) == 3 and len(passes) == 3
    assert dci.run(tmp_path, lambda: False) == {"state": "done", "items": 12}


@pytest.mark.parametrize("damage", ["body='{'", "body=CAST(body AS BLOB)", "dispatch_input='{'"])
def test_an_unreadable_row_is_never_covered_and_one_damaged_later_fails_its_own_reads(tmp_path, passes, damage):
    _fill(tmp_path, *["C1"] * 3, *["C2"] * 8)
    ds.append(tmp_path, "chat", {**_row(20, "C3"), "type": "place_arrival"})
    dci.run(tmp_path, lambda: False)
    with ds.transaction(tmp_path, write=True) as conn:
        conn.execute(f"UPDATE dialogue SET {damage} WHERE stream='chat' AND seq=(SELECT max(seq) FROM dc_row)")
    refused = "⚠️ TOOL_ERROR (chat_history): "
    # The limit of covering a row: a read of another conversation no longer meets its later damage.
    assert _total(_read(tmp_path, conversation_id="C1")) == 3 and passes == []
    assert _read(tmp_path, conversation_id="C3").startswith(refused)
    dci.retire(tmp_path)
    assert _read(tmp_path, conversation_id="C1").startswith(refused) and len(passes) == 1
    with pytest.raises((ValueError, ds.StoreError)):
        dci.run(tmp_path, lambda: False)
    assert _table(tmp_path, "dc_mark") == [] and _table(tmp_path, "dc_row") == []
    assert _read(tmp_path, conversation_id="C1").startswith(refused) and len(passes) == 2
    assert not dci.due(tmp_path, {"state": "failed"}, {}, False)  # and no child starts for that again


@pytest.mark.skipif(not hasattr(sqlite3.Connection, "setlimit"), reason="Connection.setlimit needs Python 3.11+")
def test_a_chunk_past_sqlites_length_limit_is_read_in_parts(tmp_path, total):
    _fill(tmp_path, *["C1"] * 3, *["C2"] * 9)
    ds.append(tmp_path, "chat", _row(20, "C3", "x" * 9000))
    with ds.transaction(tmp_path, write=False) as conn:
        default = conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 10_000)
    try:
        assert dci.run(tmp_path, lambda: False) == {"state": "done", "items": 13}
        assert total(tmp_path, conversation_id="C3") == 1
    finally:
        with ds.transaction(tmp_path, write=False) as conn:
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, default)


def test_the_store_and_the_word_postings_do_not_notice_it(tmp_path, total):
    """An older body reads the same schema version and exports the same bytes, edited words and a thread held by
    reference included; the postings keep their generation."""
    plain, indexed = tmp_path / "plain", tmp_path / "indexed"
    facts = []
    for root in (plain, indexed):
        _fill(root, *["C1"] * 11, "C2")
        ds.append(root, "chat", _row(30, "C3", conversation={"history": {"rows": [{"id": 1, "body": "first"}]}}))
        if dwi.fts5_available():
            dwi.run(root, lambda: False)
        for _look in range(2):
            with ds.transaction(root, write=False) as conn:
                facts.append((conn.execute("PRAGMA user_version").fetchone()[0], dwi.generation(conn), [
                    tuple(record) for record in conn.execute("SELECT type, name, sql FROM sqlite_master WHERE name NOT GLOB 'dc_*'")]))
            if root is indexed:
                dci.run(root, lambda: False)
        edited = next(entry.seq for entry in ds.iter_rows(root, "chat") if entry.row["transport"]["conversation_id"] == "C2")
        ds.revise_text(root, "chat", edited, "corrected")
        ds.append(root, "chat", _row(40, "C4"))
        di.export_for_older_body(root)
    assert facts[0] == facts[1] and facts[2] == facts[3]
    assert (plain / "logs" / "chat.jsonl").read_bytes() == (indexed / "logs" / "chat.jsonl").read_bytes()
    assert {name: total(indexed, conversation_id=name) for name in ("C2", "C3", "C4")} == {"C2": 1, "C3": 1, "C4": 1}
    assert total(indexed, conversation_id="C2", search="correct") == 1


def test_the_maintenance_duty_works_a_chunk_then_rests(tmp_path, monkeypatch):
    assert maintenance.JOB_NAMES.index("dialogue_conversations") > maintenance.JOB_NAMES.index("dialogue_import")
    monkeypatch.setattr(dci, "CHUNK_ROWS", 4)
    _fill(tmp_path, *["C1"] * 6)
    assert maintenance.run_job(tmp_path, "dialogue_conversations")["state"] == "done"
    _fill(tmp_path, *["C2"] * 3)
    assert maintenance.run_job(tmp_path, "dialogue_conversations") is None  # the reader re-reads less than a chunk
    _fill(tmp_path, "C3")
    assert maintenance.run_job(tmp_path, "dialogue_conversations")["state"] == "done"
    assert len(_table(tmp_path, "dc_row")) == 10


def _archive(tmp_path, name, *named):
    seed(tmp_path, archives={f"chat_{name}T000000.jsonl": [_row(minute, conversation) for minute, conversation in enumerate(named)]})
    di.cutover(tmp_path)


def test_a_quiet_installation_covers_its_imported_history_and_an_archive_restored_later(tmp_path, monkeypatch, total):
    """No chat row is written after the import: the archives' own count, known once it is complete, starts the pass."""
    monkeypatch.setattr(dci, "CHUNK_ROWS", 4)

    def duty():
        return (maintenance.run_job(tmp_path, "dialogue_conversations") or {}).get("state")

    seed(tmp_path, archives={f"chat_2026100{day}T000000.jsonl": [_row(minute, f"day {day}" if minute < 3 else "C2")
                                                                for minute in range(16)] for day in (1, 2)})
    di.cutover(tmp_path)
    di.import_segment(tmp_path, "chat", "chat_20261002T000000.jsonl")
    assert duty() is None  # the reader takes every row until the import is complete
    di.import_segment(tmp_path, "chat", "chat_20261001T000000.jsonl")
    assert duty() == "done" and duty() is None
    _archive(tmp_path, "20260901", *["restored"] * 4)  # its name sorts first, its rows count in the live unit
    import_all(tmp_path)
    assert total(tmp_path, conversation_id="day 1") == 3 and duty() == "done" and duty() is None
    assert _uncovered(tmp_path) == [] and [total(tmp_path, conversation_id=name) for name in ("day 1", "day 2", "restored")] == [3, 3, 4]


def _cost(root, act):
    """What ``act`` answers and what it takes, on a connection the meter saw open."""
    store.close_connections()
    with CostMeter(root) as meter:
        token = BOUNDARY.set("act")
        try:
            answer = act()
        finally:
            BOUNDARY.reset(token)
    counts = meter.snapshot("act")["counts"]
    return answer, {name: counts.get(name, 0) for name in ("statements", "vm_steps", "json_loads", "open")}


def test_a_look_and_each_chunk_cost_the_same_whatever_the_archives_hold(tmp_path, monkeypatch):
    """A look reads its own few keys. A pass looks at each archive once, whether it builds the index or adds to it: every
    archive more costs a build the same, and a chunk of new rows costs the same behind however many covered archives."""
    monkeypatch.setattr(dci, "CHUNK_ROWS", 4)
    looks, builds, chunks = [], [], []
    for archives in (2, 21, 40):
        root = tmp_path / str(archives)
        seed(root, archives={f"chat_{20260101 + n}T000000.jsonl": [_row(n, "C1")] * 6 for n in range(archives)})
        import_all(root)
        owed, before = _cost(root, lambda: dci.due(root, {}, {}, False))
        built, build = _cost(root, lambda: dci.run(root, lambda: False))
        rests, after = _cost(root, lambda: dci.due(root, {}, {}, False))
        assert (owed, built, rests) == (True, {"state": "done", "items": 6 * archives}, False)
        _fill(root, *["C2"] * 4)
        _items, one = _cost(root, lambda: dci.run(root, lambda: False))
        _fill(root, *["C2"] * 12)
        added, three = _cost(root, lambda: dci.run(root, lambda: False))
        assert added == {"state": "done", "items": 12}
        looks.append((before, after))
        builds.append(build["vm_steps"])
        chunks.append(three["vm_steps"] - one["vm_steps"])
    assert looks[0] == looks[1] == looks[2] and looks[0][0]["vm_steps"], looks
    assert builds[2] - builds[1] == builds[1] - builds[0] > 0, builds
    assert chunks[0] == chunks[1] == chunks[2] > 0, chunks


def test_every_writer_of_a_stored_row_keeps_its_conversation():
    """The index hears of no edit. A new writer keeps ``transport.conversation_id``, or drops the mark that covers its row."""
    package = pathlib.Path(ds.__file__).parent
    changes = r"UPDATE dialogue\b(?!.* SET dispatch)|(REPLACE INTO|DELETE FROM) dialogue\b"
    found = {f"{path.name}::{node.name}" for path in package.rglob("*.py") if re.search(changes, text := path.read_text(encoding="utf-8"))
             for node in ast.walk(_source_scan.parse(text)) if isinstance(node, ast.FunctionDef) and any(
                 isinstance(part, ast.Constant) and isinstance(part.value, str) and re.search(changes, part.value)
                 for part in ast.walk(node))}
    assert found == {"dialogue_store.py::revise_text",  # the row's text and the identity over it
                     "dialogue_store.py::_dispatch_update",  # its callers' dispatch columns
                     "dialogue_import.py::_expand_stream",  # the thread it holds by reference, written out
                     "dialogue_unpack.py::_unpack_drive"}  # progress rows only
