"""Reverse binding seeks agree with the room, source and activity readers on the original facts."""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from collections.abc import Mapping
from contextlib import closing

import pytest

from ouroboros import maintenance, project_dialogue as dialogue, projects_registry as registry, store
from ouroboros import store_binding_index as index, store_bindings as sb
from ouroboros.utils import machine_json
from tests._bindings import _traced, save_bindings


@pytest.fixture
def root(tmp_path):
    sb.prepare(tmp_path)
    yield tmp_path
    sb.forget(tmp_path)
    store.close_connections(store.store_path(tmp_path))


def _ref(**extra):
    return {"chat_id": 1, "client_message_id": "client", "ts": "stamp", "text_sha256": "a" * 64, **extra}


def _row(tid, project="alpha", chat=101, **more):
    return {"task_id": tid, "project_id": project, "project_chat_id": chat, **more}


def _old_put(txn, tid, row, *, update=False, replace=False):
    """Schema-15 insert or update. REPLACE and DELETE are raw SQL tests of the reverse triggers only."""
    seq = (txn.meta(sb.SEQ) or 0) + 1
    chat = row.get("project_chat_id") if isinstance(row, dict) else None
    address = chat if type(chat) is int and 0 < chat < 2**63 else None
    digest = None
    if isinstance(row, dict) and "source_text" in row:
        row = dict(row)
        text = row.pop("source_text")
        digest = sb.text_digest(text)
        txn.conn.execute("INSERT OR IGNORE INTO binding_texts (digest, text) VALUES (?, ?)", (digest, text))
    if update:
        assert txn.conn.execute("UPDATE task_bindings SET seq=?,project_chat_id=?,text_digest=?,facts=? "
                                "WHERE task_id=?", (seq, address, digest, machine_json(row), tid)).rowcount == 1
    else:
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        txn.conn.execute(f"{verb} INTO task_bindings (task_id, first_seq, seq, project_chat_id, text_digest, facts) "
                         "VALUES (?, ?, ?, ?, ?, ?)", (tid, seq, seq, address, digest, machine_json(row)))
    txn.set_meta(sb.SEQ, seq)


def _check(root, *, task_ids=(), source_keys=(), project_chats=(), project_ids=(), placement_chats=()):
    selection = sb.select_bindings(root, task_ids=iter(task_ids), source_keys=iter(source_keys),
                                   project_chats=iter(project_chats), project_ids=iter(project_ids),
                                   placement_chats=iter(placement_chats))
    sb.forget(root)
    full = sb.projection(root)
    lens = {id(row) for chat in project_chats for row in dialogue.lens_bindings(full, chat)}
    wanted = {}
    for tid, row in full.items():
        ref = dialogue.projectable_ref(row) if isinstance(row, dict) else None
        if (tid in task_ids or id(row) in lens or
                (isinstance(row, dict) and str(row.get("project_id") or "") in project_ids) or
                (ref is not None and dialogue._source_ref_identity(ref) in source_keys)):
            wanted[tid] = row
    assert list(selection.rows.items()) == list(wanted.items())
    assert selection.placed_chats == frozenset(registry.all_task_bindings(root, full).values()) & set(placement_chats)
    assert selection.stamp.root == str(root)
    assert selection.stamp.file == store.file_identity(store.store_path(root))
    assert (selection.stamp.epoch, selection.stamp.seq) == sb.revision(root)
    assert all("source_text" not in v for v in selection.rows.values() if isinstance(v, dict))
    return selection


def test_distinct_union_and_the_two_room_rules(root):
    full = _ref(row_sha256="b" * 64)
    partial = _ref(chat_id="+٠_١", ts=3, client_message_id=["a", "b"], text_sha256="x\x00\udcff")
    save_bindings(root, {"bindings": {
        "last-name": _row("last-name", source_ref=full, source_text="kept only in the content table"),
        "same-prefix": _row("same-prefix", "beta", 202, source_ref=_ref(row_sha256="c" * 64)),
        "damaged": _row("damaged", " Bad ", 303, source_ref=_ref(row_sha256="broken")),
        "hidden": _row("hidden", "gamma", 404, source_ref=full, source_projectable=1),
        "partial": _row("partial", 7, "1_01", source_ref=partial),
        "other": _row("other", "gamma", "١٠١", source_ref=full),
        "z": _row("different-id", "delta", 2**90, source_ref=_ref()),
        "only-string": _row("only-string", "epsilon", "505"),
        "none": None,
        "a": _row("a", "gamma", 101.9, source_ref=full),
        "boolean": _row("boolean", "gamma", True),
        "malformed": {"project_chat_id": ["101"], "source_ref": {"chat_id": []}},
    }})
    physical_key = dialogue._source_ref_identity(full)
    legacy_key = (1, "['a', 'b']", "3", "x\x00\udcff")
    assert not _check(root).rows
    assert list(_check(root, source_keys=(physical_key,)).rows) == ["last-name", "other", "a"]
    assert list(_check(root, source_keys=(physical_key[:4],)).rows) == ["z"]
    assert list(_check(root, source_keys=(legacy_key,)).rows) == ["partial"]
    assert list(_check(root, project_chats=(101, "1_01", "bad")).rows) == ["last-name", "partial", "other", "a"]
    assert list(_check(root, project_chats=(2**90,)).rows) == ["z"]
    result = _check(root, task_ids=("none", "z", "missing"), source_keys=(physical_key, legacy_key),
                    project_chats=(101, 505), project_ids=("beta",), placement_chats=(1, 101, 202, 303, 404, 505))
    assert result.placed_chats == {101, 202, 404}
    assert result.requested.task_ids == {"none", "z", "missing"}
    assert result.task("z") == (True, result.rows["z"])
    assert result.task("none") == (True, None) and result.task("missing") == (False, None)
    with pytest.raises(KeyError):
        result.task("other")
    ids = ["7", "alpha", " Bad ", "missing"]
    assert list(_check(root, project_ids=ids).rows) == ["last-name", "damaged", "partial"]


@pytest.mark.parametrize("bad", ["not a row", {}, {"project_id": ""}, {"project_id": None},
                                 {"project_id": 7}, {"project_id": ["legacy"]}, {"project_id": " target "}])
def test_activity_keeps_string_evidence_when_other_ids_are_unknown(root, bad):
    ids = ("p-001", "p-002", "7", "['legacy']", "", " target ", "target")
    save_bindings(root, {"bindings": {
        "bad": bad, "task": _row("task", "p-002", "1002"),
        "outside": _row("outside", "p-003"),
    }})
    with pytest.raises(ValueError):
        registry._checked(bad)
    expected = frozenset({"p-002"}), False
    assert sb.project_activity(root, iter(ids)) == expected
    assert sb.project_activity(root, ()) == (frozenset(), False)
    with sb.read_before(root):
        assert sb.project_activity(root, ids) == expected
    if isinstance(bad, dict):
        legacy = str(bad.get("project_id") or "")
        assert list(sb.select_bindings(root, project_ids=[legacy]).rows) == ["bad"]


def test_activity_follows_dirty_replacements_and_deletes_before_repair(root):
    ids = ("7", "beta", "gone")
    save_bindings(root, {"bindings": {"a": {"project_id": 7}, "b": {"project_id": "gone"}}})
    assert sb.project_activity(root, ids) == ({"gone"}, False)
    with store.open_store(root, write=True) as txn:
        _old_put(txn, "a", {"project_id": "7"}, update=True)
        _old_put(txn, "b", _row("b", "beta", "101"), replace=True)
    assert sb.project_activity(root, ids) == ({"7", "beta"}, True)
    with store.open_store(root, write=True) as txn:
        _old_put(txn, "c", {"project_id": 7})
    assert sb.project_activity(root, ids) == ({"7", "beta"}, False)
    assert maintenance.run_job(root, "binding_keys")["state"] == "done"
    assert sb.project_activity(root, ids) == ({"7", "beta"}, False)
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("DELETE FROM task_bindings WHERE task_id IN ('a','c')")
        txn.set_meta(sb.SEQ, txn.meta(sb.SEQ) + 1)
    assert sb.project_activity(root, ids) == ({"beta"}, True)


def test_matches_cannot_answer_for_unrequested_tasks(root):
    found = _row("found")
    save_bindings(root, {"bindings": {"found": found, "outside": _row("outside", "beta"), "null": None}})
    selection = sb.select_bindings(root, task_ids=("null", "missing"), project_ids=("alpha",))
    rows = selection.rows
    assert not isinstance(rows, Mapping) and not hasattr(rows, "get")
    assert list(rows) == ["found", "null"] and len(rows) == 2
    assert list(rows.items()) == [("found", found), ("null", None)]
    assert list(rows.values()) == [found, None]
    assert "found" in rows and rows["found"] == found
    assert "null" in rows and selection.task("null") == (True, None)
    assert "missing" not in rows and selection.task("missing") == (False, None)
    with pytest.raises(KeyError):
        "outside" in rows
    with pytest.raises(KeyError):
        selection.task("found")  # matched only by project


def test_old_sql_enrich_replace_delete_and_rollback(root):
    sb.bind(root, _row("z", origin_absent="system"), {})
    sb.bind(root, _row("a", source_ref=_ref()), {})
    sb.bind(root, _row("prior", "gone", 707), {})
    key = dialogue._source_ref_identity(_ref())
    with store.open_store(root, write=True) as txn:
        _old_put(txn, "z", _row("z", source_ref=_ref(), source_text="the original"), update=True)
        _old_put(txn, "m", _row("m", "beta", 202, source_ref=_ref()))
    assert list(_check(root, source_keys=(key,)).rows) == ["z", "a", "m"]
    assert sb.task_row(root, "z")[1]["source_text"] == "the original"
    with pytest.raises(RuntimeError, match="rollback"):
        with store.open_store(root, write=True) as txn:
            _old_put(txn, "m", _row("m", "wrong"), replace=True)
            txn.conn.execute("DELETE FROM task_bindings WHERE task_id='a'")
            raise RuntimeError("rollback")
    assert sb.project_activity(root, ["alpha", "beta", "wrong"]) == ({"alpha", "beta"}, True)
    with store.open_store(root, write=True) as txn:
        _old_put(txn, "m", _row("m", "replacement", "303"), replace=True)
        _old_put(txn, "prior", _row("prior", "updated", 808), replace=True)
        txn.conn.execute("DELETE FROM task_bindings WHERE task_id='a'")
        txn.set_meta(sb.SEQ, txn.meta(sb.SEQ) + 1)
    for stage in ("pending", "repaired"):
        if stage == "repaired":
            before = sb.revision(root)
            assert maintenance.run_job(root, "binding_keys")["state"] == "done"
            assert sb.revision(root) == before
            assert maintenance.run_job(root, "binding_keys") is None
        selected = _check(root, source_keys=(key,), placement_chats=(101, 202, 303, 707, 808))
        assert list(selected.rows) == ["z"] and selected.placed_chats == {101, 808}
        ids = ("alpha", "beta", "replacement", "gone", "updated")
        assert sb.project_activity(root, ids) == ({"alpha", "replacement", "updated"}, True)
        assert list(_check(root, project_chats=(303,)).rows) == ["m"]


def test_current_write_and_its_keys_share_the_rollback(root, monkeypatch):
    sb.bind(root, _row("first"), {})
    revision, write = sb.revision(root), index.wrote

    def fail(*args):
        write(*args)
        raise store.StoreError("simulated failure")

    monkeypatch.setattr(index, "wrote", fail)
    with pytest.raises(store.StoreError, match="simulated failure"):
        sb.bind(root, _row("second", "lost", 202), {})
    assert sb.revision(root) == revision
    assert not sb.select_bindings(root, task_ids=["second"], project_chats=[202]).rows
    assert sb.project_activity(root, ["lost"]) == (set(), True)
    assert maintenance.run_job(root, "binding_keys") is None


@pytest.mark.parametrize("key, value", [
    ("phase", store.EXPORTING), ("phase", store.RETIRED), (sb.EXPORT, {"status": "completed"}),
    (sb.IMPORT, {"state": "owed"}), (sb.IMPORT, []), (sb.IMPORT, ["bad"]), (sb.IMPORT, {"unexpected": True}),
])
def test_index_waits_for_writable_bindings(root, key, value, monkeypatch):
    with store.open_store(root, write=True) as txn:
        _old_put(txn, "waiting", _row("waiting"))
        txn.set_meta(key, value)
    monkeypatch.setattr(store, "prepare_handoff", lambda *_a, **_kw: pytest.fail("passive check handed off the store"))
    for child in (False, True):
        assert not sb.index_due(root, {"state": "pending"}, {}, child)


def test_index_due_waits_for_publication_and_propagates_other_errors(root, monkeypatch):
    with store.importing(root):
        assert not sb.index_due(root, {"state": "pending"}, {}, False)

    def broken(*args):
        raise ValueError("index failure")

    monkeypatch.setattr(index, "due", broken)
    with pytest.raises(ValueError, match="index failure"):
        sb.index_due(root, {}, {}, True)


@pytest.mark.parametrize("field, raw", [(sb.IMPORT, "{"), (sb.EPOCH, "[]"), (sb.SEQ, "true")])
def test_unreadable_revision_is_neither_empty_nor_an_unexpected_open_failure(root, field, raw):
    sb.bind(root, _row("seed"), {})
    sb.projection(root)
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("UPDATE meta SET value=? WHERE key=?", (raw, field))
    with pytest.raises(store.StoreMigrating):
        sb.select_bindings(root, project_ids=["alpha"])
    with sb.read_before(root):
        assert sb.display_activity(root, {"alpha"}) == (frozenset(), False)
    assert not sb.index_due(root, {"state": "pending"}, {}, False)


def test_pending_job_settles_after_foreground_repair(root):
    sb.bind(root, _row("seed"), {})
    with store.open_store(root, write=True) as txn:
        _old_put(txn, "late", _row("late"))
    assert maintenance.run_job(root, "binding_keys", should_stop=lambda: True) == {"state": "pending", "items": 0}
    assert sb.bind(root, _row("late"), {"source_ref": _ref()})[1] == "enriched"
    assert "binding_keys" in maintenance.due(root)
    assert maintenance.run_job(root, "binding_keys") == {"state": "done", "items": 0}
    assert maintenance.run_job(root, "binding_keys") is None


@pytest.mark.parametrize("prior", [None, "done"])
def test_interrupted_job_reports_committed_binding_damage_once(root, prior):
    from ouroboros.server_liveness import job_facts

    if prior == "done":
        with store.open_store(root, write=True) as txn:
            _old_put(txn, "t", _row("t"))
        assert maintenance.run_job(root, "binding_keys")["state"] == "done"
    else:
        sb.bind(root, _row("t"), {})
    assert "binding_keys" not in maintenance.due(root, lane="ordinary")
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("UPDATE task_bindings SET facts='{' WHERE task_id='t'")

    # Leave the last page committed without letting maintenance._resumable record its result.
    assert sb.fill_index(root, lambda: False) == {"state": "failed", "items": 1}
    store.close_connections(store.store_path(root))
    assert job_facts(root).get("binding_keys", {}).get("state") == prior
    assert "binding_keys" in maintenance.due(root, lane="ordinary")
    with pytest.raises(index.UnreadableBinding):
        sb.select_bindings(root, project_ids=["missing"])

    assert maintenance.run_job(root, "binding_keys") == {"state": "failed", "items": 0}
    assert job_facts(root)["binding_keys"]["state"] == "failed"
    assert "binding_keys" not in maintenance.due(root, lane="ordinary")
    assert maintenance.run_job(root, "binding_keys") is None

    with store.open_store(root, write=True) as txn:
        _old_put(txn, "t", _row("t"), update=True)
    assert sb.fill_index(root, lambda: False) == {"state": "done", "items": 1}
    assert list(sb.select_bindings(root, project_ids=["alpha"]).rows) == ["t"]
    assert job_facts(root)["binding_keys"]["state"] == "failed"
    assert "binding_keys" in maintenance.due(root, lane="ordinary")
    assert maintenance.run_job(root, "binding_keys") == {"state": "done", "items": 0}
    assert job_facts(root)["binding_keys"]["state"] == "done"
    assert "binding_keys" not in maintenance.due(root, lane="ordinary")


def _fill_first_page(root, monkeypatch, before):
    monkeypatch.setattr(index, "_PAGE", 1)

    def after_one():
        with store.open_store(root, write=False) as txn:
            return index.progress(txn, txn.meta(sb.EPOCH)) == index.Progress("building", before)

    assert maintenance.run_job(root, "binding_keys", should_stop=after_one) == {"state": "pending", "items": 1}


def test_partial_install_restarts_and_a_changed_page_cannot_publish(root, monkeypatch):
    with store.open_store(root, write=True) as txn:
        for tid in ("aa", "bb", "cc"):
            _old_put(txn, tid, _row(tid))
    assert list(_check(root, project_ids=("alpha",)).rows) == ["aa", "bb", "cc"]
    with store.open_store(root, write=False) as txn:
        assert index.progress(txn, txn.meta(sb.EPOCH)).state == "missing", "a passive read installed schema"

    _fill_first_page(root, monkeypatch, (2, "bb"))
    store.close_connections(store.store_path(root))
    with store.open_store(root, write=False) as txn:
        page = index.page(txn, txn.meta(sb.EPOCH))
    with store.open_store(root, write=True) as txn:
        _old_put(txn, "bb", _row("bb", source_ref=_ref()), update=True)
        assert txn.meta("binding_dirty:bb") == 1, "the not-yet-indexed task still needs its own invalidation"
    derived = page.derive()
    with store.open_store(root, write=True) as txn:
        assert not index.publish(txn, txn.meta(sb.EPOCH), page, derived)
    sb.bind(root, _row("dd"), {})
    key = dialogue._source_ref_identity(_ref())
    assert list(_check(root, project_ids=("alpha",)).rows) == ["aa", "bb", "cc", "dd"]
    assert list(_check(root, source_keys=(key,)).rows) == ["bb"]
    assert maintenance.run_job(root, "binding_keys") == {"state": "done", "items": 2}
    assert list(_check(root, source_keys=(key,)).rows) == ["bb"]


def test_sequence_ties_and_a_deleted_cursor_preserve_the_remaining_rows(root, monkeypatch):
    with store.open_store(root, write=True) as txn:
        for tid in ("b", "a", "d", "c"):
            _old_put(txn, tid, _row(tid))
        # Raw SQL: the schema permits equal sequences even though writers advance them.
        txn.conn.execute("UPDATE task_bindings SET seq=4")

    _fill_first_page(root, monkeypatch, (4, "c"))
    assert list(_check(root, project_ids=["alpha"]).rows) == ["b", "a", "d", "c"]
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("DELETE FROM task_bindings WHERE task_id='c'")
    assert list(_check(root, project_ids=["alpha"]).rows) == ["b", "a", "d"]
    assert maintenance.run_job(root, "binding_keys") == {"state": "done", "items": 3}
    assert list(_check(root, project_ids=["alpha"]).rows) == ["b", "a", "d"]


def test_activity_across_unclassified_range_dirty_overlap_and_indexed_hits(root, monkeypatch):
    ids = ("7", "early", "late", "missing")
    with store.open_store(root, write=True) as txn:
        _old_put(txn, "a", {"project_id": 7})
        _old_put(txn, "b", _row("b", "early"))
        _old_put(txn, "c", _row("c", "late"))
    assert sb.project_activity(root, ids) == ({"early", "late"}, False)

    _fill_first_page(root, monkeypatch, (2, "b"))
    with store.open_store(root, write=True) as txn:
        _old_put(txn, "b", _row("b", "early"), update=True)
    assert sb.project_activity(root, ids) == ({"early", "late"}, False)
    assert list(sb.select_bindings(root, task_ids=["b"], project_ids=ids).rows) == ["a", "b", "c"]
    assert maintenance.run_job(root, "binding_keys")["state"] == "done"
    assert sb.project_activity(root, ids) == ({"early", "late"}, False)


@pytest.mark.parametrize("lost", ["TABLE task_binding_keys", "TRIGGER task_binding_keys_insert",
                                  "INDEX task_binding_keys_project"])
def test_loss_of_optional_objects_cannot_break_an_old_bind(root, lost):
    sb.bind(root, _row("before"), {})
    with store.open_store(root, write=True) as txn:
        txn.conn.execute(f"DROP {lost}")
        _old_put(txn, "after", _row("after", "beta"))
    assert sb.project_activity(root, ("beta", "alpha")) == ({"alpha", "beta"}, True)
    assert maintenance.run_job(root, "binding_keys")["state"] == "done"
    with store.open_store(root, write=False) as txn:
        assert index.progress(txn, txn.meta(sb.EPOCH)).state == "ready"
    assert list(_check(root, project_ids=("beta",)).rows) == ["after"]


@pytest.mark.parametrize("reset", ["receipt", "epoch", "unicode", "unversioned", "old_cursor"])
def test_lost_coverage_cannot_authorize_old_keys_and_rebuild_is_atomic(root, reset, monkeypatch):
    sb.bind(root, _row("t"), {})
    with store.open_store(root, write=True) as txn:
        _old_put(txn, "t", _row("t", "changed", 202), update=True)
        txn.conn.execute("DELETE FROM meta WHERE key='binding_dirty:t'")  # lost together with coverage
        if reset == "epoch":
            txn.set_meta(sb.EPOCH, "another-epoch")
        elif reset == "unicode":
            monkeypatch.setattr(index.unicodedata, "unidata_version", "0.0.0")
        elif reset == "unversioned":
            txn.set_meta(index._PROGRESS, {"epoch": txn.meta(sb.EPOCH), "before": None})
        elif reset == "old_cursor":
            receipt = txn.meta(index._PROGRESS)
            receipt["rules"][0] = 2
            txn.set_meta(index._PROGRESS, {**receipt, "before": "a"})
        else:
            txn.conn.execute("DELETE FROM meta WHERE key=?", (index._PROGRESS,))
    assert sb.project_activity(root, ["alpha", "changed"]) == ({"changed"}, True)
    install = index._install

    def interrupted(*args):
        install(*args)
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(index, "_install", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            maintenance.run_job(root, "binding_keys")
    with store.open_store(root, write=False) as txn:
        assert index.progress(txn, txn.meta(sb.EPOCH)).state == "missing"
        assert txn.conn.execute("SELECT 1 FROM task_binding_keys WHERE task_id='t'").fetchone()
    assert maintenance.run_job(root, "binding_keys")["state"] == "done"
    assert list(_check(root, project_chats=(202,)).rows) == ["t"]


@pytest.mark.skipif(not hasattr(sys, "set_int_max_str_digits"), reason="no configurable integer digit limit")
def test_digit_limit_rebuild_replaces_the_receipt_even_for_a_returning_runtime(root):
    def snapshot():
        with store.open_store(root, write=False) as txn:
            return txn.revision(), txn.meta(index._PROGRESS)

    original = sys.get_int_max_str_digits()
    limit = sys.int_info.str_digits_check_threshold
    try:
        sys.set_int_max_str_digits(limit + 1)
        sb.bind(root, _row("t", chat="0" * limit + "1"), {})
        assert list(sb.select_bindings(root, project_chats=(1,)).rows) == ["t"]
        first = snapshot()
        sys.set_int_max_str_digits(limit)
        assert not sb.select_bindings(root, project_chats=(1,)).rows
        assert snapshot() == first
        assert maintenance.run_job(root, "binding_keys") == {"state": "done", "items": 1}
        second = snapshot()
        assert second[1] != first[1]
        sys.set_int_max_str_digits(limit + 1)
        assert list(sb.select_bindings(root, project_chats=(1,)).rows) == ["t"]
        assert snapshot() == second
        assert maintenance.run_job(root, "binding_keys") == {"state": "done", "items": 1}
        assert list(sb.select_bindings(root, project_chats=(1,)).rows) == ["t"]
    finally:
        sys.set_int_max_str_digits(original)


def test_large_pk_request_and_old_nul_ids(root):
    tid = "first\x00not-a-prefix"
    sb.bind(root, _row("first"), {})
    with store.open_store(root, write=True) as txn:
        _old_put(txn, tid, _row(tid, "pi\x00d", "١_٢٣"))
        for n in range(1200):
            txn.set_meta(f"unrelated/{n}", True)
        txn.conn.execute("ANALYZE")
        plan = txn.conn.execute(f"EXPLAIN QUERY PLAN SELECT 1 FROM meta m WHERE {index._DIRTY} LIMIT 1")
        assert any("SEARCH" in r[3] and "key>?" in r[3] and "key<?" in r[3] for r in plan)
    assert list(_check(root, project_chats=(123,)).rows) == [tid]
    ids = [tid, *(f"not-held-{n}" for n in range(1200))]
    assert list(_check(root, task_ids=ids).rows) == [tid]
    assert maintenance.run_job(root, "binding_keys")["state"] == "done"
    assert list(_check(root, project_ids=["pi\x00d"]).rows) == [tid]
    assert sb.project_activity(root, ["pi\x00d", "pi"]) == (set(), False)


def test_legacy_json_round_trip_and_new_enrichment(root):
    sb.bind(root, _row("old", origin_absent="system"), {})
    sb.export_for_older_body(root)
    path = sb.legacy_path(root)
    legacy = json.loads(path.read_text(encoding="utf-8"))
    legacy["bindings"]["old"].update(source_ref=_ref(), source_text="retained")
    legacy["bindings"]["later"] = _row("later", "beta", "٢_٠٢")
    path.write_text(json.dumps(legacy), encoding="utf-8")
    assert sb.import_legacy(root)["state"] == "done"
    ref = _ref(row_sha256="7" * 64)
    assert sb.bind(root, _row("later", "beta"), {"source_ref": ref})[1] == "enriched"
    selection = _check(root, source_keys=(dialogue._source_ref_identity(_ref()), dialogue._source_ref_identity(ref)))
    assert list(selection.rows) == ["old", "later"]
    assert sb.task_row(root, "old")[1]["source_text"] == "retained"
    assert list(_check(root, project_chats=(202,), placement_chats=(202,)).rows) == ["later"]


def test_supplied_snapshot_finishes_off_lock_and_never_joins_openings(root, monkeypatch):
    sb.bind(root, _row("z", source_ref=_ref(), source_text="retained"), {})
    first = sb.revision(root)
    with store.open_store(root, write=False) as txn:
        def authorize(action, table, *_args):
            if action == sqlite3.SQLITE_READ and table == "binding_texts":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        txn.conn.set_authorizer(authorize)
        with monkeypatch.context() as patch:
            patch.setattr(index, "decode_facts", lambda _: pytest.fail("decoded binding facts under the read lock"))
            patch.setattr(store, "open_store", lambda *_a, **_kw: pytest.fail("opened another transaction"))
            captured = sb.select_in(txn, task_ids=("z", "later"), project_chats=(101,), placement_chats=(101,))
    store.close_connections(store.store_path(root))
    sb.bind(root, _row("later"), {})
    selection = captured.finish()
    assert (selection.stamp.epoch, selection.stamp.seq) == first
    assert list(selection.rows) == ["z"] and selection.placed_chats == {101}
    assert "source_text" not in selection.rows["z"]
    assert selection.task("later") == (False, None)
    assert not sb.last_known(root)
    assert sb.select_bindings(root, project_chats=(101,)).stamp != selection.stamp


def test_a_prepared_store_without_bindings_is_the_public_empty_point(root, monkeypatch):
    """Its epoch is minted with the tables. Until the first binding every public revision is still ("", 0), while the
    keys are judged by that epoch: ready ones are used, never a read of every original."""
    asked = {"task_ids": ("t",), "project_ids": ("alpha",)}
    empty = _check(root, **asked)
    assert empty.stamp[2:] == ("", 0)
    with sb.read_before(root):
        assert sb.select_bindings(root, **asked) == empty
    with store.open_store(root, write=True) as txn:
        assert txn.meta(sb.EPOCH) and index.prepare_write(txn)  # the keys, installed before any row
    progress, seen = index.progress, []
    monkeypatch.setattr(index, "progress", lambda *args: seen.append(progress(*args)) or seen[-1])
    assert _check(root, **asked) == empty and seen == [index.Progress("ready")]
    start, end = sb.bind(root, _row("t"), {})[2:]
    assert start == ["", 0] and end[0] and list(_check(root, **asked).stamp[2:]) == end


@pytest.mark.parametrize("bound", [False, True])
def test_warm_projection_reads_only_one_meta_query(root, monkeypatch, bound):
    if bound:
        sb.bind(root, _row("first"), {})
    held = sb.projection(root)
    statements = _traced(monkeypatch)
    assert sb.projection(root) is held
    assert len(statements) == 1 and "FROM meta WHERE key IN" in statements[0]


def test_pinned_single_task_skips_the_map_scan_and_keeps_legacy_null(root, monkeypatch):
    save_bindings(root, {"bindings": {"z": _row("z"), "a": None}})
    with sb.read_before(root):
        assert list(sb.select_bindings(root, task_ids=["a", "z"]).rows) == ["z", "a"]
        monkeypatch.setattr(type(sb.projection(root)), "items", lambda _: pytest.fail("scanned the map"))
        for tid, expected in (("z", (True, _row("z"))), ("a", (True, None)), ("gone", (False, None))):
            assert sb.select_bindings(root, task_ids=[tid]).task(tid) == expected


@pytest.mark.parametrize("context", ["one_read", "read_before"])
def test_scoped_snapshot_owns_its_stamp_even_if_the_process_map_moves(root, monkeypatch, context):
    sb.bind(root, _row("first"), {})
    with sb.read_before(root) if context == "read_before" else sb.one_read():
        current = sb.projection(root)
        held = sb.select_bindings(root, project_ids=("alpha", "beta"))
        with store.open_store(root, write=True) as txn:  # another writer
            _old_put(txn, "later", _row("later", "beta", 202))
        sb.forget(root)
        with monkeypatch.context() as patch:
            patch.setattr(store, "open_store", lambda *_a, **_kw: pytest.fail("store wait under the lock"))
            patch.setattr(sb, "_identity", lambda *_a: pytest.fail("stat under the lock"))
            assert sb.projection(root) is current
            assert sb.select_bindings(root, project_ids=("alpha", "beta")) == held
            assert sb.project_activity(root, ("alpha", "beta")) == ({"alpha"}, True)
            if context == "read_before":
                with pytest.raises(store.StoreError):
                    sb.select_bindings(root / "other", task_ids=["unknown"])
    assert sb.project_activity(root, ["alpha", "beta"]) == ({"alpha", "beta"}, True)


def test_read_failures_never_use_a_display_map_or_prove_absence(root, monkeypatch):
    sb.bind(root, _row("t"), {})
    held = sb.projection(root)
    refused, attempts = store.StoreBusy("locked", reason="contention"), []

    def busy(*a, **kw):
        attempts.append(True)
        raise refused

    with monkeypatch.context() as patch:
        patch.setattr(store, "open_store", busy)
        with sb.read_before(root, 0):
            assert sb.display(root) is held
            with pytest.raises(store.StoreBusy) as caught:
                sb.select_bindings(root, project_chats=(101,))
            assert caught.value is refused
            with pytest.raises(store.StoreBusy):
                sb.project_activity(root, ("alpha",))
        assert len(attempts) == 1
        with pytest.raises(store.StoreBusy):
            sb.index_due(root, {}, {}, False)
    for state in ("failed", "owed"):
        with store.open_store(root, write=True) as txn:
            txn.set_meta(sb.IMPORT, {"state": state})
        with pytest.raises(store.StoreMigrating):
            sb.select_bindings(root, task_ids=["t"])
        with pytest.raises(store.StoreMigrating):
            sb.project_activity(root, ("unknown",))
    with store.open_store(root, write=True) as txn:
        txn.set_meta(sb.IMPORT, {"state": "done"})
        txn.conn.execute("UPDATE task_bindings SET facts='damaged' WHERE task_id='t'")
    with pytest.raises(store.StoreError):
        sb.project_activity(root, ("alpha",))
    with pytest.raises(store.StoreError):
        sb.select_bindings(root, project_chats=(101,))
    assert maintenance.run_job(root, "binding_keys") == {"state": "failed", "items": 1}
    assert maintenance.run_job(root, "binding_keys") is None
    assert "binding_keys" not in maintenance.due(root)
    with pytest.raises(index.UnreadableBinding):
        sb.select_bindings(root, project_ids=("missing",))
    with pytest.raises(index.UnreadableBinding):
        sb.project_activity(root, ("missing",))
    assert not sb.select_bindings(root, task_ids=["another"]).rows
    with store.open_store(root, write=True) as txn:
        _old_put(txn, "t", _row("t", "repaired"), update=True)
    assert sb.project_activity(root, ("repaired", "alpha")) == ({"repaired"}, True)
    assert "binding_keys" in maintenance.due(root)
    assert maintenance.run_job(root, "binding_keys") == {"state": "done", "items": 1}
    assert maintenance.run_job(root, "binding_keys") is None


def test_unreadable_binding_facts_leave_the_rooms_own_words_visible(root):
    from ouroboros import dialogue_store
    from ouroboros.dialogue_evidence import read_room_source

    project = registry.create_project(root, "alpha")
    chat = project["chat_id"]
    dialogue_store.append(root, "chat", {"ts": "2026-10-17T00:00:03Z", "direction": "in", "chat_id": chat,
                                         "client_message_id": "own", "text": "Own words"})
    ref = dialogue.build_owner_message_ref(chat_id=1, client_message_id="m", ts="2026-10-17T00:00:01Z", text="Opening")
    sb.bind(root, _row("t", project["id"], chat, source_ref=ref, source_text="Opening", source_projectable=True), {})
    assert dialogue.project_origin_rows(root, chat)[0]["text"] == "Opening"
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("UPDATE task_bindings SET facts='{' WHERE task_id='t'")
    source = read_room_source(root, chat)
    assert [row["text"] for row in source["rows"] if row["stream"] == "chat"] == ["Own words"]
    assert any(gap["kind"] == "rooms_unreadable_bindings" for gap in source["coverage"]["chat"]["gaps"])
    with pytest.raises(index.UnreadableBinding):
        sb.task_row(root, "t")


def _without_binding_tables(root, raw_version):
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("DROP TABLE task_bindings")
        txn.conn.execute("DROP TABLE binding_texts")
        txn.conn.execute("DELETE FROM meta WHERE key IN (?, ?, 'schema_version')", (sb.EPOCH, sb.IMPORT))
        if raw_version is not None:
            txn.conn.execute("INSERT INTO meta (key, value) VALUES ('schema_version', ?)", (raw_version,))


@pytest.mark.parametrize("raw", [None, "14"])
def test_pre_binding_schema_proves_an_empty_selection(root, raw):
    _without_binding_tables(root, raw)
    assert sb.task_row(root, "a") == (False, None)
    assert sb.rooms_since(root, None) == (set(), ["", 0])
    with store.open_store(root, write=False) as txn:
        captured = sb.select_in(txn, task_ids=["a"], project_ids=["alpha"])
    selection = captured.finish()
    assert selection.task("a") == (False, None) and not selection.rows
    assert sb.select_bindings(root, task_ids=["a"], project_ids=["alpha"]) == selection
    with sb.read_before(root):
        assert sb.select_bindings(root, task_ids=["a"], project_ids=["alpha"]) == selection
        assert sb.project_activity(root, ["alpha"]) == (set(), True)


def test_absent_store_reads_empty_without_creating_a_file(tmp_path):
    assert sb.task_row(tmp_path, "t") == (False, None)
    assert sb.rooms_since(tmp_path, None) == (set(), ["", 0])
    assert not sb.select_bindings(tmp_path, task_ids=["t"]).rows
    assert not sb.index_due(tmp_path, {"state": "pending"}, {}, True)
    assert not store.store_path(tmp_path).exists()
    with store.open_store(tmp_path, write=False) as empty:
        sb.prepare(tmp_path)  # first write after the reader opened its in-memory store
        capture = sb.select_in(empty, task_ids=("t",))
    before = capture.finish().stamp
    after = sb.select_bindings(tmp_path, task_ids=("t",)).stamp
    assert before[2:] == after[2:] == ("", 0)
    assert before.file is None and after.file == store.file_identity(store.store_path(tmp_path))


def test_late_absent_reader_keeps_the_new_map_and_recent_address(tmp_path, monkeypatch):
    read, whole = sb._readable_state, None

    def publish_after_open(txn):
        nonlocal whole
        monkeypatch.setattr(sb, "_readable_state", read)
        assert not store.store_path(tmp_path).exists()
        sb.prepare(tmp_path)
        sb.bind(tmp_path, _row("first"), {})
        whole = sb.projection(tmp_path)
        sb.bind(tmp_path, _row("later", "beta", 202), {})
        assert registry.project_chat_for_task(tmp_path, "later", strict=True) == 202
        return read(txn)

    def busy(*args, **kwargs):
        raise store.StoreBusy("busy", reason="contention")

    try:
        monkeypatch.setattr(sb, "_readable_state", publish_after_open)
        before = sb.projection(tmp_path)
        assert not before and before.stamp.file is None
        monkeypatch.setattr(store, "open_store", busy)
        assert sb.display(tmp_path) is whole and list(whole) == ["first"]
        assert registry.project_chat_for_task(tmp_path, "later") == 202
    finally:
        sb.forget(tmp_path)
        store.close_connections(store.store_path(tmp_path))


@pytest.mark.parametrize("raw", ["15", "{", "null"])
def test_missing_table_needs_proof_of_an_older_schema(root, raw):
    _without_binding_tables(root, raw)
    with pytest.raises(store.StoreMigrating):
        sb.select_bindings(root, task_ids=["t"])
    with pytest.raises(store.StoreMigrating):
        sb.task_row(root, "t")
    with pytest.raises(store.StoreMigrating):
        sb.rooms_since(root, 0)


@pytest.mark.parametrize("damage", ["table", "epoch", "empty_without_epoch", "both", "row"])
def test_pinning_does_not_turn_missing_evidence_into_absence(root, damage):
    if damage != "empty_without_epoch":
        sb.bind(root, _row("t"), {})
    sb.projection(root)
    with store.open_store(root, write=True) as txn:
        if damage in ("table", "both"):
            txn.conn.execute("DROP TABLE task_bindings")
        if damage in ("epoch", "empty_without_epoch", "both"):
            txn.conn.execute("DELETE FROM meta WHERE key=?", (sb.EPOCH,))
        if damage == "both":
            txn.conn.execute("DELETE FROM meta WHERE key=?", (sb.SEQ,))
        if damage == "row":
            txn.conn.execute("UPDATE task_bindings SET facts='{' WHERE task_id='t'")
    with pytest.raises(store.StoreError):
        sb.select_bindings(root, project_ids=["alpha"])  # independent of the warm map
    if damage != "row":
        with pytest.raises(store.StoreMigrating):
            sb.room_rows(root, 101)
        with pytest.raises(store.StoreMigrating):
            sb.rooms_since(root, None)
    sb.forget(root)
    with pytest.raises(store.StoreError):
        sb.projection(root)
    for scope in (sb.one_read(), sb.read_before(root)):
        with scope, pytest.raises(store.StoreError):
            sb.project_activity(root, ["alpha"])


def test_file_replacement_with_the_same_epoch_and_sequence_changes_the_stamp(root):
    sb.bind(root, _row("original"), {})
    path, backup = store.store_path(root), root / "snapshot.sqlite"
    store.close_connections(path)
    with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(backup)) as target:
        source.backup(target)
    sb.bind(root, _row("before", "old"), {})
    before = sb.select_bindings(root, project_chats=(101,))
    store.close_connections(path)
    for suffix in ("-wal", "-shm"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)
    backup.replace(path)
    sb.bind(root, _row("after", "new"), {})
    after = sb.select_bindings(root, project_chats=(101,))
    assert (before.stamp.epoch, before.stamp.seq) == (after.stamp.epoch, after.stamp.seq)
    assert before.stamp.file != after.stamp.file and list(after.rows) == ["original", "after"]


def test_only_a_connection_without_its_own_file_key_is_statted(root, monkeypatch):
    """POSIX counts the open connection on its inode. Windows and a stand-in reader name none and stat the file."""
    sb.bind(root, _row("t"), {})
    identity, calls = sb._identity, []
    monkeypatch.setattr(sb, "_identity", lambda path: calls.append(path) or identity(path))
    _check(root, task_ids=("t",))  # a selection and a whole map
    assert bool(calls) is (os.name == "nt")
    with store.open_store(root, write=False) as txn, monkeypatch.context() as patch:
        patch.setattr(txn.conn, "_store_key", None)
        assert sb.select_in(txn, task_ids=("t",)).stamp.file == store.file_identity(store.store_path(root))
        patch.setattr(sb, "_identity", lambda _: None)
        with pytest.raises(store.StoreBusy) as caught:
            sb.select_in(txn, task_ids=("t",))
        assert caught.value.reason == "uninspectable"


@pytest.mark.parametrize("hole", ["dirty", "unclassified"])
def test_one_legacy_hole_never_expands_to_newer_history(root, monkeypatch, hole):
    """Hold the number of matches fixed while four-part prefixes and legacy integer spellings grow."""
    shared = _ref(row_sha256="f" * 64)
    key = dialogue._source_ref_identity(shared)
    if hole == "dirty":
        sb.bind(root, _row("original"), {})
    with store.open_store(root, write=True) as txn:
        _old_put(txn, "original", _row("original", source_ref=shared), update=hole == "dirty")
    if hole == "unclassified":
        sb.bind(root, _row("seed", "foreign", 303), {})  # install over one old row before the new, smaller ids
    real, decodes = index.decode_facts, []

    def decoded(raw):
        row = real(raw)
        decodes.append(row["task_id"])
        return row

    def measure():
        ticks = []
        with store.open_store(root, write=False) as txn:
            txn.conn.set_progress_handler(lambda: ticks.append(True) or 0, 10)
            try:
                page = sb.select_in(txn, source_keys=(key,), project_chats=(101,), project_ids=("missing",),
                                    placement_chats=(101, 202))
            finally:
                txn.conn.set_progress_handler(None, 0)
        decodes.clear()
        assert list(page.finish().rows) == ["original"] and decodes == ["original"]
        decodes.clear()
        assert sb.project_activity(root, ("alpha", "absent")) == ({"alpha"}, True)
        assert set(decodes) <= {"original"}
        return len(ticks)

    monkeypatch.setattr(index, "decode_facts", decoded)
    baseline = measure()
    with store.open_store(root, write=True) as txn:
        seq = txn.meta(sb.SEQ)
        for n in range(1000):
            tid = f"later-{n}"
            row = _row(tid, "foreign", f"٢_{n:04}", source_ref=_ref(row_sha256=f"{n:064x}"))
            seq += 1
            sb._put(txn, tid, row, seq, False)
        txn.set_meta(sb.SEQ, seq)
    assert measure() <= baseline + 100
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("ANALYZE")
    assert measure() <= baseline + 100
    assert maintenance.run_job(root, "binding_keys") == {"state": "done", "items": 1}
    assert measure() <= baseline + 100
