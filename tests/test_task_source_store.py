"""Tests for per-task chunked SQLite container (``sources.sqlite``), CDC dedup and streaming search."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sqlite3
from pathlib import Path

import pytest

from ouroboros import artifacts, evidence_packs, saved_state_retirement as ssr
from ouroboros import task_source_store as tss
from ouroboros.tools import compact_context, core
from ouroboros.tools.registry import ToolContext
from tests import _legacy_packs as legacy
from tests._source_store_helpers import delete_source


def _export_task(root, task_id):
    """One task's container written back as loose files through the rollback export's per-task step."""
    from ouroboros import task_source_export as tse

    report = {"packs": 0, "handles": 0, "bytes": 0}
    tse._materialize_container_rows(Path(root), task_id, tss.container_path_for_task(root, task_id), report)
    return report["handles"]


def test_lazy_creation_and_roundtrip_integrity(tmp_path):
    data = tmp_path / "data"
    tid = "task-lazy"
    db_path = tss.container_path_for_task(data, tid)

    assert tss.get_source_info(data, tid, "source_handles/context_checkpoints/a.json") is None
    assert tss.get_source_bytes(data, tid, "source_handles/context_checkpoints/a.json") is None
    assert tss.list_sources(data, tid) == []
    assert not db_path.exists()

    # Empty, small text, and large binary payloads round-trip cleanly.
    for name, payload in (
        ("empty.bin", b""),
        ("small.json", b'{"k":"v"}'),
        ("large.bin", bytes(range(256)) * 1200),
    ):
        rel = f"source_handles/context_checkpoints/{name}"
        tss.put_source(data, tid, rel, payload, category="context_checkpoints", source_id=name)
        assert tss.get_source_bytes(data, tid, rel) == payload
        assert b"".join(tss.iter_source_chunks(data, tid, rel)) == payload

    assert db_path.is_file()

    # Piece corruption fails closed on readback.
    with sqlite3.connect(str(db_path)) as conn:
        sha = conn.execute("SELECT sha256 FROM piece LIMIT 1").fetchone()[0]
        conn.execute("UPDATE piece SET payload = X'000102' WHERE sha256 = ?", (sha,))
        conn.commit()
    with pytest.raises(ValueError, match="piece|decompress|error"):
        tss.get_source_bytes(data, tid, "source_handles/context_checkpoints/large.bin")


@pytest.mark.skipif(os.name == "nt", reason="POSIX shares raw descriptors per inode")
@pytest.mark.parametrize(("tier", "first_put", "zero"), [
    pytest.param("enforced", False, False, id="enforced-read"),
    pytest.param("name", False, False, id="name-read"),
    pytest.param("enforced", True, False, id="first-put"),
    pytest.param("enforced", True, True, id="first-put-zero"),
])
def test_source_read_waits_for_raw_descriptor_close(tmp_path, monkeypatch, tier, first_put, zero):
    import threading

    from ouroboros import store, store_connections

    monkeypatch.setattr(evidence_packs, "index_tier", lambda _: tier)
    tid, rel, payload = "task-review", "source_handles/review/request.json", b'{"request":"retained"}'

    def put():
        return tss.put_source(tmp_path, tid, rel, payload, category="review", source_id="request")

    if not first_put:
        put()
    path = tss.container_path_for_task(tmp_path, tid)
    closing, release, first_step, file_created = (threading.Event() for _ in range(4))
    waits, opens, result, close_errors, handles, sql = [], [], [], [], [], []

    class PausedClose:
        def __init__(self, handle):
            self.handle = handle

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def close(self):
            closing.set()
            if not release.wait(20):
                close_errors.append("physical close was not released")
            self.handle.close()

    def close_raw():
        try:
            if first_put:
                assert file_created.wait(10)
            with store.open_for_read(path) as raw:
                entry = store._INODES[raw._key]
                handles.append(entry.files[0])
                entry.files[0] = PausedClose(handles[0])
        except BaseException as exc:
            close_errors.append(exc)

    # This is the actual per-inode condition, on either side of the change. A completion
    # before waiting also signals first_step so the negative control fails on its real error.
    guard = getattr(store, "_INODE_GUARD", None) or store_connections._INODE_GUARD
    wait, connect = guard.wait, sqlite3.connect

    def observe_wait(timeout=None):
        if threading.current_thread() is reader:
            waits.append(timeout)
            first_step.set()
        return wait(timeout)

    def observe_open(target, *args, **kwargs):
        if not str(target).startswith(path.as_uri() + "?"):
            return connect(target, *args, **kwargs)
        opens.append((bool(handles and handles[0].closed), kwargs.get("timeout")))
        conn = connect(target, *args, **kwargs)
        conn.set_trace_callback(sql.append)
        if first_put:
            file_created.set()
            assert closing.wait(10), close_errors
        return conn

    def read():
        try:
            with store.acquisition_budget(0) if zero else contextlib.nullcontext():
                result.append(put() if first_put else tss.get_source_bytes(tmp_path, tid, rel, lock_timeout_sec=20))
        except BaseException as exc:
            result.append(exc)
        finally:
            first_step.set()

    closer, reader = threading.Thread(target=close_raw, daemon=True), threading.Thread(target=read, daemon=True)
    monkeypatch.setattr(guard, "wait", observe_wait)
    monkeypatch.setattr(sqlite3, "connect", observe_open)
    closer.start()
    try:
        if not first_put:
            assert closing.wait(10)
        reader.start()
        assert first_step.wait(10)
        if zero:
            assert not waits
        else:
            assert waits and 0 < waits[0] <= (30 if first_put else 20), result
        assert not handles[0].closed and not sql
        assert len(opens) == int(first_put)
    finally:
        release.set()
        closer.join(10)
        if reader.ident is not None:
            reader.join(10)
    assert not (closer.is_alive() or reader.is_alive()) and not close_errors
    assert len(opens) == 1 and opens[0][0] is (not first_put)
    if zero:
        [error] = result
        assert isinstance(error, sqlite3.OperationalError) and store.busy(error)
        assert error.rollback_confirmed is True and not sql
    elif first_put:
        assert result and isinstance(result[0], dict), result
        monkeypatch.setattr(sqlite3, "connect", connect)
        assert tss.get_source_bytes(tmp_path, tid, rel) == payload
    else:
        assert result == [payload]
        if tier == "name":
            assert opens[0][1] == 0  # time for the application fence, none for SQLite's busy handler


def test_readonly_immutable_fallback_does_not_refill_the_open_allowance(tmp_path, monkeypatch):
    import types

    from ouroboros import store, store_connections

    tid, rel = "task-unwritable", "source_handles/review/request.json"
    tss.put_source(tmp_path, tid, rel, b"retained", category="review", source_id="request")
    path = tss.container_path_for_task(tmp_path, tid)
    with contextlib.closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
    now, grants = [100.0], []
    clock = types.SimpleNamespace(monotonic=lambda: now[0])
    for module in (tss, store, store_connections):
        monkeypatch.setattr(module, "time", clock)
    verify, connect = tss._verify_container_identity, sqlite3.connect

    def observe_open(target, *args, **kwargs):
        grants.append((target, kwargs["timeout"]))
        return connect(target, *args, **kwargs)

    def verify_identity(conn, path, *args):
        if len(grants) == 1:
            now[0] += 1.25
            raise sqlite3.OperationalError("attempt to write a readonly database")
        verify(conn, path, *args)
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 0

    monkeypatch.setattr(sqlite3, "connect", observe_open)
    monkeypatch.setattr(tss, "_verify_container_identity", verify_identity)
    with contextlib.closing(tss._open_read_only(path, tier=store.TIER_ENFORCED, deadline=101.0)) as conn:
        assert conn.execute("SELECT size FROM source").fetchone()[0] == len(b"retained")
    assert grants == [(tss._file_uri(path, "ro"), 1.0), (tss._file_uri(path, "ro&immutable=1"), 0.0)]


@pytest.mark.parametrize("with_wal_header", [False, True])
def test_readonly_container_identity_contention_does_not_open_immutable(tmp_path, monkeypatch, with_wal_header):
    from ouroboros import store, task_source_views

    tid, rel = "task-busy-identity", "source_handles/review/request.json"
    tss.put_source(tmp_path, tid, rel, b"retained", category="review", source_id="request")
    path = tss.container_path_for_task(tmp_path, tid)
    if with_wal_header:
        with contextlib.closing(sqlite3.connect(path)) as conn:
            assert conn.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
    original, access, opens = sqlite3.connect, os.access, []
    contended = []

    class Contended(store._StoreConnection):
        def execute(self, sql, *args):
            if sql == "PRAGMA application_id" and "immutable=1" not in opens[-1]:
                contended.append(opens[-1])
                raise sqlite3.OperationalError("database is locked")
            return super().execute(sql, *args)

    def connect(target, /, *, uri, factory, **kwargs):
        assert uri is True
        assert factory is store._StoreConnection
        opens.append(target)
        return original(target, uri=uri, factory=Contended, **kwargs)

    monkeypatch.setattr(os, "access", lambda candidate, *args: False if candidate == path.parent else access(candidate, *args))
    monkeypatch.setattr(sqlite3, "connect", connect)
    monkeypatch.setattr(tss, "_storage_tier", lambda *_: store.TIER_ENFORCED)
    with pytest.raises(evidence_packs.EvidenceUnavailable) as caught:
        task_source_views.container_handle_bytes(tmp_path, tid, rel)
    assert caught.value.reason == "busy"
    assert opens == [tss._file_uri(path, "ro")]
    assert contended == opens


@pytest.mark.parametrize("tier", ["enforced", "name"])
def test_identity_reads_share_acquisition_but_source_commit_keeps_its_allowance(tmp_path, monkeypatch, tier):
    from types import SimpleNamespace

    from ouroboros import store, store_connections

    tid, rel = "task-commit-budget", "source_handles/review/request.json"
    monkeypatch.setattr(tss, "_storage_tier", lambda *_: tier)
    tss.put_source(tmp_path, tid, rel, b"before", category="review", source_id="request")
    now, grants = [100.0], {}
    clock = SimpleNamespace(monotonic=lambda: now[0])
    for module in (store, store_connections, tss):
        monkeypatch.setattr(module, "time", clock)
    original = sqlite3.connect

    class Observed(store._StoreConnection):
        def execute(self, sql, *args):
            if sql in ("PRAGMA application_id", "SELECT value FROM meta WHERE key = 'schema_version'",
                       "BEGIN IMMEDIATE", "COMMIT"):
                grants[sql] = super().execute("PRAGMA busy_timeout").fetchone()[0]
            result = super().execute(sql, *args)
            if sql == "PRAGMA application_id":
                now[0] += 29.5  # first statement waited, then got the lock; inspect the grant of the second
            return result

    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: original(*args, **{**kwargs, "factory": Observed}))
    tss.put_source(tmp_path, tid, rel, b"after", category="review", source_id="request")
    expected = [30000, 500, 500, 30000] if tier == "enforced" else [0, 0, 0, 0]
    assert list(grants.values()) == expected
    assert tss.get_source_bytes(tmp_path, tid, rel) == b"after"


@pytest.mark.parametrize(("op", "tier", "spent"), [
    pytest.param("put", "enforced", 24.0, id="put"),
    pytest.param("batch", "enforced", 24.0, id="child-batch"),
    pytest.param("reuse", "enforced", 24.0, id="reuse"),
    pytest.param("retire", "enforced", 24.0, id="retire"),
    pytest.param("put", "name", 24.0, id="name"),
    pytest.param("put", "enforced", 30.0, id="expired-probe"),
])
def test_source_writer_shares_sidecar_wait_with_open_and_begin(tmp_path, monkeypatch, op, tier, spent):
    from types import SimpleNamespace

    from ouroboros import platform_layer, store, store_connections, task_custody

    data = tmp_path / "task_drives" / "child" if op == "batch" else tmp_path
    tid, rel, other = "task-shared-wait", "review/a.json", "review/b.json"
    monkeypatch.setattr(tss, "_storage_tier", lambda *_: tier)
    stored = tss.put_source(data, tid, rel, b"before", category="review", source_id="a")
    sidecar = tss.container_path_for_task(data, tid).with_suffix(".sqlite.lock")
    now, lock_grants, open_grants, txn_grants = [100.0], [], [], []
    clock = SimpleNamespace(monotonic=lambda: now[0])
    for module in (store, tss, store_connections):
        monkeypatch.setattr(module, "time", clock)
    real_lock, real_connect = platform_layer.acquire_exclusive_file_lock, store.counted_connect
    native = sqlite3.connect

    def spend_lock_time(path, **kwargs):
        fd = real_lock(path, **kwargs)
        if path == sidecar:
            assert fd is not None
            assert op != "batch" or task_custody.holds_task_custody_lock(tmp_path, tid)
            lock_grants.append(kwargs["timeout_sec"])
            now[0] += spent
        return fd

    def spend_open_time(target, path, **kwargs):
        open_grants.append((store_connections.remaining_wait(kwargs["_deadline"]), kwargs["timeout"]))
        now[0] += 1.0
        return real_connect(target, path, **kwargs)

    class Observed(store._StoreConnection):
        def execute(self, sql, *args):
            if sql in ("BEGIN IMMEDIATE", "COMMIT"):
                txn_grants.append((sql, super().execute("PRAGMA busy_timeout").fetchone()[0]))
            return super().execute(sql, *args)

    with monkeypatch.context() as mp:
        mp.setattr(platform_layer, "acquire_exclusive_file_lock", spend_lock_time)
        mp.setattr(store, "counted_connect", spend_open_time)
        mp.setattr(sqlite3, "connect", lambda *a, **k: native(*a, **{**k, "factory": Observed}))
        if op == "batch":
            assert len(tss.put_sources(data, tid, [{"path": other, "data": b"after", "category": "review", "source_id": "b"}])) == 1
        elif op == "reuse":
            assert tss.reuse_source_by_sha(data, tid, other, stored["sha256"], stored["size"],
                                           category="review", source_id="b")["reused_from"] == rel
        elif op == "retire":
            assert tss.retire_source(data, tid, rel, reason="test")
        else:
            tss.put_source(data, tid, rel, b"after", category="review", source_id="a")

    opens_left = 30.0 - spent
    assert lock_grants == [30.0]
    assert open_grants == [(opens_left, opens_left if tier == "enforced" else 0.0)]
    assert txn_grants == [("BEGIN IMMEDIATE", int(max(0.0, opens_left - 1) * 1000) if tier == "enforced" else 0),
                          ("COMMIT", 30000 if tier == "enforced" else 0)]
    assert tss.get_source_bytes(data, tid, other if op in {"batch", "reuse"} else rel) == {
        "put": b"after", "batch": b"after", "reuse": b"before", "retire": None,
    }[op]


_JOURNAL_SIDECARS = ("-wal", "-shm", "-journal")


def _sidecars(db_path):
    return [suffix for suffix in _JOURNAL_SIDECARS if Path(f"{db_path}{suffix}").exists()]


def test_a_new_container_uses_the_rollback_journal_and_a_read_leaves_no_wal_files(tmp_path):
    data = tmp_path / "data"
    rel = "source_handles/context_checkpoints/a.json"
    tss.put_source(data, "task-journal", rel, b'{"a":1}', category="context_checkpoints", source_id="a")
    db_path = tss.container_path_for_task(data, "task-journal")
    assert db_path.read_bytes()[18:20] == b"\x01\x01"  # the header's rollback-journal (DELETE) mode
    assert tss.get_source_bytes(data, "task-journal", rel) == b'{"a":1}'
    assert [row["path"] for row in tss.list_sources(data, "task-journal")] == [rel]
    assert _sidecars(db_path) == []


def _wal_container(data, task_id):
    """A container as a step 1 body left it: rows written, then the file switched to WAL by plain sqlite3."""
    rows = {f"source_handles/context_checkpoints/c{i}.json": (b'{"c":%d,"pad":"' % i) + b"x," * (3000 * (i + 1)) + b'"}'
            for i in range(3)}
    for rel, raw in rows.items():
        tss.put_source(data, task_id, rel, raw, category="context_checkpoints", source_id=rel)
    db_path = tss.container_path_for_task(data, task_id)
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        assert conn.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
    assert db_path.read_bytes()[18:20] == b"\x02\x02"
    return db_path, rows


def test_a_container_left_in_wal_mode_is_converted_by_its_first_open_and_reads_byte_exact(tmp_path):
    data = tmp_path / "data"
    db_path, rows = _wal_container(data, "task-wal")
    assert sorted(row["path"] for row in tss.list_sources(data, "task-wal")) == sorted(rows)  # a read converts it
    assert db_path.read_bytes()[18:20] == b"\x01\x01" and _sidecars(db_path) == []
    for rel, raw in rows.items():
        assert tss.get_source_bytes(data, "task-wal", rel) == raw

    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:  # a write converts it as well
        conn.execute("PRAGMA journal_mode = WAL")
    tss.put_source(data, "task-wal", "source_handles/context_checkpoints/new.json", b'{"new":1}',
                   category="context_checkpoints", source_id="new")
    assert db_path.read_bytes()[18:20] == b"\x01\x01" and _sidecars(db_path) == []
    assert tss.get_source_bytes(data, "task-wal", "source_handles/context_checkpoints/new.json") == b'{"new":1}'
    for rel, raw in rows.items():
        assert tss.get_source_bytes(data, "task-wal", rel) == raw


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="the platform or uid cannot make a directory read-only")
def test_a_container_in_a_read_only_directory_reads_without_writing(tmp_path):
    data = tmp_path / "data"
    rel = "source_handles/context_checkpoints/ro.json"
    tss.put_source(data, "task-ro", rel, b'{"ro":1}', category="context_checkpoints", source_id="ro")
    db_path = tss.container_path_for_task(data, "task-ro")
    wal_path, wal_rows = _wal_container(data, "task-ro-wal")
    try:
        db_path.parent.chmod(0o555)
        wal_path.parent.chmod(0o555)
        assert tss.get_source_bytes(data, "task-ro", rel) == b'{"ro":1}'
        for wal_rel, raw in wal_rows.items():  # a WAL header with no log reads as it is, unconverted
            assert tss.get_source_bytes(data, "task-ro-wal", wal_rel) == raw
        assert _sidecars(db_path) == [] and _sidecars(wal_path) == []
        assert wal_path.read_bytes()[18:20] == b"\x02\x02"
    finally:
        db_path.parent.chmod(0o755)
        wal_path.parent.chmod(0o755)

    latest_rel, latest = "source_handles/context_checkpoints/latest.json", b'{"latest":1}'
    sidecar_files = [Path(f"{wal_path}{suffix}") for suffix in ("-wal", "-shm")]
    with contextlib.closing(sqlite3.connect(str(wal_path), isolation_level=None)) as holder:
        holder.execute("PRAGMA journal_mode = WAL")
        holder.execute("SELECT COUNT(*) FROM meta").fetchone()  # held open: the conversion is refused, the log stays
        tss.put_source(data, "task-ro-wal", latest_rel, latest, category="context_checkpoints", source_id="latest")
        assert wal_path.read_bytes()[18:20] == b"\x02\x02" and sidecar_files[0].stat().st_size > 0
        try:
            for path in (wal_path, *sidecar_files):
                path.chmod(0o444)
            wal_path.parent.chmod(0o555)
            assert tss.get_source_bytes(data, "task-ro-wal", latest_rel) == latest  # a row only in the log reads
            for wal_rel, raw in wal_rows.items():
                assert tss.get_source_bytes(data, "task-ro-wal", wal_rel) == raw
        finally:
            wal_path.parent.chmod(0o755)
            for path in (wal_path, *sidecar_files):
                path.chmod(0o644)


def _put_rows_in_turn(root, task_id, prefix, count):
    for index in range(count):
        tss.put_source(root, task_id, f"source_handles/context_checkpoints/{prefix}-{index}.json",
                       _row_bytes(prefix, index), category="context_checkpoints", source_id=f"{prefix}-{index}")


def _row_bytes(prefix, index):
    return (f'{{"{prefix}":{index},"pad":"' + "p," * (400 * (index + 1)) + '"}').encode("utf-8")


def _read_rows_until(root, task_id, stop, problems):
    import hashlib

    while not stop.is_set():
        try:
            for row in tss.list_sources(root, task_id):
                raw = tss.get_source_bytes(root, task_id, row["path"])
                if raw is None or hashlib.sha256(raw).hexdigest() != row["sha256"]:
                    problems.put(f"read {row['path']}")
        except Exception as exc:  # every failure is the test's finding
            problems.put(repr(exc))


def test_two_processes_writing_one_container_while_a_third_reads_lose_nothing(tmp_path):
    import multiprocessing
    import queue

    data = tmp_path / "data"
    tid = "task-concurrent"
    tss.put_source(data, tid, "source_handles/context_checkpoints/seed.json", b"{}", category="context_checkpoints",
                   source_id="seed")
    ctx = multiprocessing.get_context("spawn")
    stop, problems = ctx.Event(), ctx.Queue()
    writers = [ctx.Process(target=_put_rows_in_turn, args=(data, tid, prefix, 10)) for prefix in ("a", "b")]
    reader = ctx.Process(target=_read_rows_until, args=(data, tid, stop, problems))
    try:
        reader.start()
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join(180)
            assert writer.exitcode == 0
    finally:
        stop.set()
        reader.join(60)
        for process in (*writers, reader):
            if process.is_alive():
                process.terminate()
                process.join(10)
    found = []
    with contextlib.suppress(queue.Empty):
        while True:
            found.append(problems.get(timeout=0.5))
    assert found == []
    for prefix in ("a", "b"):
        for index in range(10):
            rel = f"source_handles/context_checkpoints/{prefix}-{index}.json"
            assert tss.get_source_bytes(data, tid, rel) == _row_bytes(prefix, index)
    assert len(tss.list_sources(data, tid)) == 21


def test_a_checkpoint_write_opens_its_container_once_and_a_damaged_loose_copy_does_not_stop_it(tmp_path, monkeypatch):
    from ouroboros import store

    data, tid = tmp_path / "data", "task-one-open"
    payload = b'{"turn":1,"text":"' + b"t," * 2000 + b'"}'
    ref = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="cp", data=payload,
                                             extension="json")
    opens: list = []
    real_connect = store.counted_connect
    monkeypatch.setattr(store, "counted_connect", lambda *a, **k: (opens.append(a[1]), real_connect(*a, **k))[1])
    assert artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="cp", data=payload,
                                              extension="json") == ref  # an identical re-save: the write's own reuse
    assert len(opens) == 1
    opens.clear()
    newer = payload.replace(b'"turn":1', b'"turn":2')
    artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="cp", data=newer,
                                       extension="json")
    assert len(opens) == 1

    damaged = b'{"turn":3,"text":"' + b"d," * 2000 + b'"}'
    damaged_ref = artifacts.actor_source_reference(category="context_checkpoints", source_id="dm", data=damaged,
                                                   extension="json")
    damaged_path = artifacts.task_artifact_dir_path(data, tid, create=False) / damaged_ref["path"]
    damaged_path.parent.mkdir(parents=True, exist_ok=True)
    damaged_path.write_bytes(b"x" * len(damaged))  # the digest name, the same size, other bytes
    artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="dm", data=damaged,
                                       extension="json")
    assert artifacts.read_actor_source_bytes(data, tid, damaged_ref) == damaged

    loose = b'{"loose":true}'
    loose_ref = artifacts.actor_source_reference(category="context_checkpoints", source_id="lo", data=loose,
                                                 extension="json")
    loose_path = artifacts.task_artifact_dir_path(data, tid, create=False) / loose_ref["path"]
    loose_path.parent.mkdir(parents=True, exist_ok=True)
    loose_path.write_bytes(loose)
    opens.clear()
    artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="lo", data=loose,
                                       extension="json")
    assert len(opens) == 1 and tss.get_source_bytes(data, tid, loose_ref["path"]) == loose
    assert artifacts.read_actor_source_bytes(data, tid, loose_ref) == loose


def test_a_refused_checkpoint_write_is_satisfied_only_when_its_exact_bytes_are_already_held(tmp_path):
    from ouroboros import task_source_views as tsv

    data, tid = tmp_path / "data", "task-refused-save"
    held = b'{"held":true}'
    held_ref = artifacts.actor_source_reference(category="context_checkpoints", source_id="h", data=held,
                                                extension="json")
    held_path = artifacts.task_artifact_dir_path(data, tid, create=True) / held_ref["path"]
    held_path.parent.mkdir(parents=True)
    held_path.write_bytes(held)
    absent = b'{"held":false}'
    absent_ref = artifacts.actor_source_reference(category="context_checkpoints", source_id="a", data=absent,
                                                  extension="json")
    source_handles = held_path.parent.parent
    os.chmod(source_handles, 0o500)
    try:
        try:
            (source_handles / ".probe").write_bytes(b"")
        except OSError:
            pass
        else:
            pytest.skip("this platform or user writes into a 0500 directory")
        tsv.store_checkpoint_if_absent(data, tid, held_ref["path"], held, source_id="h", fence=lambda: None)
        with pytest.raises(OSError):
            tsv.store_checkpoint_if_absent(data, tid, absent_ref["path"], absent, source_id="a", fence=lambda: None)
    finally:
        os.chmod(source_handles, 0o700)
    assert artifacts.read_actor_source_bytes(data, tid, held_ref) == held


def test_immediate_checkpoint_readback_keeps_the_hard_pack_refusal(tmp_path, monkeypatch):
    from ouroboros import store

    tid, fields = "task-refused-pack", dict(category="context_checkpoints", source_id="r", data=b"{}",
                                           extension="json")
    ref = artifacts.store_actor_source_bytes(tmp_path, tid, **fields)
    lock = tss.ContainerLockBusy("synthetic write lock")
    hard = store.StoreBusy("synthetic pack index cannot be inspected", reason="uninspectable")

    def refuse_write(*args, **kwargs):
        raise lock

    def refuse_read(*args, **kwargs):
        raise tss.ContainerLockBusy("synthetic read lock")

    def refuse_pack(*args, **kwargs):
        assert kwargs["rel_path"] == ref["path"] and store.bounded_wait(10) == 0
        raise hard

    monkeypatch.setattr(tss, "put_source", refuse_write)
    monkeypatch.setattr(tss, "_ro_conn", refuse_read)
    monkeypatch.setattr(evidence_packs, "_locate", refuse_pack)
    with pytest.raises(tss.ContainerLockBusy) as caught:
        artifacts.store_actor_source_bytes(tmp_path, tid, **fields)
    assert caught.value is lock and isinstance(caught.value.__cause__, evidence_packs.EvidenceUnavailable)
    assert caught.value.__cause__.__cause__ is hard


@pytest.mark.parametrize(("kind", "exact", "waits"), [
    ("container", False, [0]), ("sqlite", False, [0]), ("sqlite", True, [0]), ("race", True, [10, 10]),
])
def test_checkpoint_promotion_confirms_only_its_exact_parent_without_another_lock_wait(
        tmp_path, monkeypatch, kind, exact, waits):
    from ouroboros import source_retention, store

    parent, child, tid = tmp_path / "parent", tmp_path / "child", "task-promote-source"
    fields = dict(category="context_checkpoints", source_id="short", data=b"{}", extension="json")
    ref = artifacts.store_actor_source_bytes(child, tid, **fields)
    if exact and kind != "race":
        artifacts.store_actor_source_bytes(parent, tid, loose=True, **fields)
    before = {"promoted_source_handle_count": 0}
    walk = source_retention.RetentionWalk(parent, child, before)
    node = {"ref": ref, "task_id": tid}
    blocked = {"container": tss.ContainerLockBusy("source lock refused"),
               "sqlite": sqlite3.OperationalError("database is locked"),
               "race": PermissionError("Windows sharing violation")}[kind]
    observed, real_handle = [], evidence_packs.handle_bytes

    def refuse_write(*args, **kwargs):
        raise blocked

    def readback(root, task, path, **kwargs):
        assert (Path(root), task, path) == (parent, tid, ref["path"]), "a child copy proves nothing about the parent"
        observed.append(store.bounded_wait(10))
        try:
            return real_handle(root, task, path, **kwargs)
        except FileNotFoundError:
            if kind == "race" and len(observed) == 1:
                artifacts.store_actor_source_bytes(parent, task, loose=True, **fields)  # another publisher won
            raise

    monkeypatch.setattr(tss, "put_source", refuse_write)
    monkeypatch.setattr(evidence_packs, "handle_bytes", readback)
    if exact:
        assert walk._source(node, fields["data"]) == ref and before["promoted_source_handle_count"] == 1
    else:
        with pytest.raises(tss.ContainerLockBusy if kind == "container" else evidence_packs.EvidenceUnavailable):
            walk._source(node, fields["data"])
        assert before["promoted_source_handle_count"] == 0
    assert observed == waits


@pytest.mark.skipif(os.name == "nt", reason="the native open's inode stat is POSIX-only")
@pytest.mark.parametrize("existing", ["loose", "packed", "wrong", "missing"])
def test_checkpoint_save_can_reuse_only_exact_bytes_after_open_stat_refusal(tmp_path, monkeypatch, existing):
    import errno
    import sys

    from ouroboros import store

    tid = "task-stat-refused"
    category, source_id, data = "context_checkpoints", "checkpoint", b'{"step":1}'
    ref = artifacts.actor_source_reference(category=category, source_id=source_id, data=data, extension="json")
    loose = artifacts.task_artifact_dir_path(tmp_path, tid, create=False) / ref["path"]
    saved = None
    if existing == "packed":
        saved, _sidecar = legacy.write_pack(tmp_path, tid, 1, [legacy.member(data, path=ref["path"])])
    elif existing != "missing":
        loose.parent.mkdir(parents=True)
        saved = loose
        saved.write_bytes(data if existing == "loose" else b'{"step":2}')  # same size, wrong digest
    original = (saved.read_bytes(), saved.stat().st_mtime_ns) if saved is not None else None
    db = tss.container_path_for_task(tmp_path, tid)
    real_stat, refused = os.stat, []

    def stat_at_open(path, *args, **kwargs):
        if path in (db, str(db)) and sys._getframe(1).f_code is store.file_identity.__code__:
            refused.append(path)
            raise PermissionError(errno.EACCES, "cannot stat the container at native open", str(db))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat_at_open)
    with pytest.raises(store.StoreOpenUnavailable, match="EACCES") as typed:
        tss.put_source(tmp_path, tid, ref["path"], data, category=category, source_id=source_id)
    assert isinstance(typed.value.__cause__, PermissionError)

    def save():
        return artifacts.store_actor_source_bytes(tmp_path, tid, category=category, source_id=source_id,
                                                  data=data, extension="json")

    if existing in {"loose", "packed"}:
        assert save() == ref and artifacts.read_actor_source_bytes(tmp_path, tid, ref) == data
    else:
        with pytest.raises(OSError, match="EACCES") as unavailable:
            save()
        assert unavailable.value.errno == errno.EIO
        assert isinstance(unavailable.value.__cause__, store.StoreOpenUnavailable)
    assert len(refused) == 2 and not db.exists()
    assert loose.exists() is (existing in {"loose", "wrong"})
    if saved is not None:
        assert (saved.read_bytes(), saved.stat().st_mtime_ns) == original


def test_the_rollback_export_writes_absent_and_damaged_checkpoints_keeps_intact_ones_and_skips_a_damaged_container(
    tmp_path,
):
    from ouroboros import task_source_export as tse

    data = tmp_path / "data"
    child = data / "task_drives" / "child-export"
    written = {}
    for root, tid in ((data, "task-exp-a"), (data, "task-exp-b"), (child, "task-exp-c")):
        for index in range(2):
            payload = (f'{{"task":"{tid}","turn":{index},"pad":"' + "e," * 900 + '"}').encode("utf-8")
            ref = artifacts.store_actor_source_bytes(root, tid, category="context_checkpoints", source_id=f"s{index}",
                                                     data=payload, extension="json")
            written[(root, tid, ref["path"])] = payload
    tss.put_source(data, "task-exp-a", "workspace_residual/r/x.txt", b"residual", category="workspace_residual",
                   source_id="r")
    damaged_copy, intact_copy = [key for key in written if key[1] == "task-exp-b"]
    damaged_file = artifacts.task_artifact_dir_path(data, "task-exp-b", create=False) / damaged_copy[2]
    damaged_file.parent.mkdir(parents=True, exist_ok=True)
    damaged_file.write_bytes(b"x" * len(written[damaged_copy]))
    intact_file = artifacts.task_artifact_dir_path(data, "task-exp-b", create=False) / intact_copy[2]
    intact_file.write_bytes(written[intact_copy])
    intact_before = intact_file.stat()
    damaged = tss.container_path_for_task(data, "task-exp-damaged")
    damaged.parent.mkdir(parents=True)
    damaged.write_bytes(b"not a database at all" * 64)
    damaged_before = damaged.read_bytes()

    report = {"packs": 0, "handles": 0, "bytes": 0}
    for drive in (data, child):
        tse.export_for_older_body(drive, tse.BEFORE_CONTAINERS, report)
    assert [item["task_id"] for item in report["skipped_containers"]] == ["task-exp-damaged"]
    assert damaged.read_bytes() == damaged_before
    for (root, tid, rel), payload in written.items():
        assert (artifacts.task_artifact_dir_path(root, tid, create=False) / rel).read_bytes() == payload
        assert tss.get_source_bytes(root, tid, rel) == payload  # the export never deletes a row
    intact_after = intact_file.stat()
    assert (intact_after.st_ino, intact_after.st_mtime_ns) == (intact_before.st_ino, intact_before.st_mtime_ns)
    assert report["handles"] == len(written) - 1
    assert not (artifacts.task_artifact_dir_path(data, "task-exp-a", create=False) / "workspace_residual").exists()


def test_growing_checkpoints_store_about_the_new_bytes_each_time(tmp_path):
    """P2 invariant: 10 growing checkpoint writes stay linearly bounded via Anchor-CDC dedup."""
    data = tmp_path / "data"
    tid = "task-cdc"
    entries = []
    logical_total = 0
    stored_delta_total = 0
    for turn in range(1, 11):
        # Each turn appends new messages to a persistent growing ordinary-memory snapshot (~35 KB/turn -> ~350 KB).
        for step in range(40):
            entries.append({"turn": turn, "step": step, "text": f"entry-{turn}-{step}-" + ("abc123," * 120)})
        payload = json.dumps({"turn": turn, "messages": entries}, separators=(",", ":")).encode("utf-8")
        logical_total += len(payload)
        ref = tss.put_source(
            data, tid, f"source_handles/context_checkpoints/ordinary-memory-t{turn}.json",
            payload, category="context_checkpoints", source_id=f"ordinary-memory-t{turn}",
        )
        stored_delta_total += ref["stored_delta"]

    final_logical = len(payload)
    db_size = tss.container_path_for_task(data, tid).stat().st_size
    assert stored_delta_total < 2.0 * final_logical
    assert db_size < 2.5 * final_logical
    assert logical_total > 4 * final_logical


def test_artifacts_store_routes_checkpoints_into_container(tmp_path):
    data = tmp_path / "data"
    tid = "task-art"
    payload = b'{"checkpoint":1,"items":[1,2,3]}'
    ref = artifacts.store_actor_source_bytes(
        data, tid, category="context_checkpoints", source_id="ordinary-memory", data=payload, extension="json",
    )
    loose_dir = artifacts.task_artifacts_dir(data, tid, create=False) / "source_handles" / "context_checkpoints"
    assert not loose_dir.exists()
    assert tss.container_path_for_task(data, tid).is_file()
    assert artifacts.read_actor_source_bytes(data, tid, ref) == payload
    assert evidence_packs.handle_info(data, tid, ref["path"]) == {"size": len(payload), "sha256": ref["sha256"], "loose": False}
    assert tss.get_source_info(data, tid, ref["path"]) is not None
    assert artifacts.collect_task_artifact_records(data, tid) == []


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("expiry", ["containers", "packs", "pack-members", None])
def test_search_reports_an_empty_virtual_scan_cut_by_its_deadline(tmp_path, monkeypatch, fallback, expiry):
    from types import SimpleNamespace

    from ouroboros import code_search_rg, task_source_views as tsv

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    ctx = ToolContext(repo_dir=tmp_path, drive_root=data)
    clock, phases = {"now": 0}, []
    monkeypatch.setattr(tsv, "time", SimpleNamespace(monotonic=lambda: clock["now"]))

    def loose_files(*args, **kwargs):
        if fallback:
            raise FileNotFoundError("simulated missing rg")
        return code_search_rg.RgSearchResult([], False, False, False, 0)

    def discover(phase, deadline):
        phases.append(phase)
        if phase == expiry:
            clock["now"] = deadline + 1
        return []

    def drives(root, unread, *, deadline):
        found = discover("packs", deadline)
        return [data] if expiry == "pack-members" else found

    monkeypatch.setattr(code_search_rg, "search_with_rg", loose_files)
    monkeypatch.setattr(tsv, "_container_targets", lambda root, unread, *, deadline: discover("containers", deadline))
    monkeypatch.setattr(tsv, "_admitted_artifact_roots", drives)
    monkeypatch.setattr(evidence_packs, "packed_checkpoints",
                        lambda *_a, deadline, **_k: discover("pack-members", deadline))
    result = core._code_search(ctx, root="runtime_data", query="absent fixture text")
    assert result.startswith("No matches found"), result
    assert ("results may be incomplete" in result) == (expiry is not None), result
    assert phases == (["containers"] if expiry == "containers" else ["containers", "packs", "pack-members"]
                      if expiry == "pack-members" else ["containers", "packs"])


@pytest.mark.parametrize("fallback", [False, True])
def test_search_reports_the_file_cap_between_source_containers(tmp_path, monkeypatch, fallback):
    from ouroboros import code_search_rg

    data = tmp_path / "data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    ctx = ToolContext(repo_dir=tmp_path, drive_root=data)
    rel, needle = "source_handles/context_checkpoints/member.txt", "hit only in the second container"
    for task, text in (("a", "ordinary text"), ("b", needle)):
        tss.put_source(data, task, rel, text.encode(), category="context_checkpoints", source_id="member")
    (data / "loose.txt").write_text("one loose file", encoding="utf-8")

    def loose_files(root, *_args, **_kwargs):
        if fallback:
            raise FileNotFoundError("simulated missing rg")
        return code_search_rg.RgSearchResult([], False, False, False, int((root / "loose.txt").is_file()))

    monkeypatch.setattr(code_search_rg, "search_with_rg", loose_files)
    options = {"root": "runtime_data", "include": "*.txt"}
    with monkeypatch.context() as patch:
        patch.setattr(code_search_rg, "MAX_SEARCH_FILES_SCANNED", 1)
        patch.setattr(core, "_MAX_SEARCH_FILES_SCANNED", 1)
        capped = core._code_search(ctx, needle, **options)
        assert capped.startswith("No matches found") and "1-file cap in the container/packed scan" in capped
        found = core._code_search(ctx, "ordinary text", **options)
        assert found.startswith("Found 1 match") and "1-file cap in the container/packed scan" in found
        count = "2 files searched" if fallback else "2 file(s) selected"
        assert count in capped and count in found
        complete = core._code_search(ctx, needle, path="task_results/artifacts/a", **options)
        assert complete.startswith("No matches found") and "Scan stopped" not in complete
    assert f"b/{rel}:1: {needle}" in core._code_search(ctx, needle, **options)


@pytest.mark.parametrize("fallback", [False, True])
def test_search_keeps_every_other_match_beside_an_unreadable_pack_index(tmp_path, monkeypatch, fallback):
    """A damaged index hides only its own handles: loose hits and other tasks' packed hits still come back."""
    from ouroboros import code_search_rg

    data, needle = tmp_path / "data", "HELD_BESIDE_DAMAGE"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    ref = artifacts.store_actor_source_bytes(
        data, "task-z", category="context_checkpoints", source_id="cp",
        data=json.dumps({"note": needle}).encode("utf-8"), extension="json",
    )
    assert legacy.pack_task(data, "task-z") is not None
    (evidence_packs.packs_dir(data) / "task-a.members.json").write_text("{ cut", encoding="utf-8")
    loose = artifacts.task_artifacts_dir(data, "task-a", create=True) / "loose.txt"
    loose.write_text(needle, encoding="utf-8")

    def loose_files(*_args, **_kwargs):
        if fallback:
            raise FileNotFoundError("simulated missing rg")
        return code_search_rg.RgSearchResult([code_search_rg.RgMatch(loose, 1, needle)], False, False, False, 1)

    monkeypatch.setattr(code_search_rg, "search_with_rg", loose_files)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=data)
    for path, packed in ((".", True), ("task_results/artifacts/task-a", False)):  # every index, then only the damaged one
        result = core._code_search(ctx, needle, path=path, root="runtime_data")
        assert "task-a/loose.txt:1:" in result and (f"task-z/{ref['path']}:1:" in result) == packed, result
        assert " 1 checkpoint archive(s) could not be listed" in result and "read_error" not in result, result
    note = code_search_rg.format_dropped_files_note({"oversized": 2, "unlisted_archives": 1})
    assert "2 file(s)" in note and "oversized=2" in note and "1 checkpoint archive(s)" in note, note  # told apart


def _two_generations_first_damaged(drive, needle, *, index):
    """One task packed twice, a checkpoint each time; then its first sidecar is cut and the shared index kept or lost."""
    refs = []
    for turn in (1, 2):
        refs.append(artifacts.store_actor_source_bytes(
            drive, "two", category="context_checkpoints", source_id=f"cp{turn}",
            data=json.dumps({"turn": turn, "note": needle}).encode("utf-8"), extension="json"))
        assert legacy.pack_task(drive, "two")["generation"] == turn
    (evidence_packs.packs_dir(drive) / "two.members.json").write_text("{ cut", encoding="utf-8")
    if index == "absent":
        (evidence_packs.packs_dir(drive) / evidence_packs.INDEX_NAME).unlink()
    return refs


@pytest.mark.parametrize("index", ["valid", "absent"])
def test_a_search_reports_the_generation_it_could_not_read(tmp_path, monkeypatch, index):
    """A task's damaged generation never passes for an absence: the index still places its handles, or the search
    returns the readable generation's match and counts the loss, without naming the file. A handle that was found
    has no gap of its own, and a limit gives the first by name, whichever way each was found."""
    from ouroboros import code_search_rg

    data, needle = tmp_path / "data", "HELD_IN_TWO_GENERATIONS"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setattr(code_search_rg, "search_with_rg",
                        lambda *_a, **_k: code_search_rg.RgSearchResult([], False, False, False, 0))
    lost, kept = _two_generations_first_damaged(data, needle, index=index)
    ctx, folder = ToolContext(repo_dir=tmp_path, drive_root=data), "task_results/artifacts/two"
    for path, held in ((".", [lost, kept]), (folder, [lost, kept]), (f"{folder}/{lost['path']}", [lost]),
                       (f"{folder}/{kept['path']}", [kept])):
        result = core._code_search(ctx, needle, path=path, root="runtime_data")
        found = [ref for ref in held if f"{folder}/{ref['path']}:1:" in result]
        assert found == (held if index == "valid" else [ref for ref in held if ref is kept]), result
        assert result.count(" 1 checkpoint archive(s) could not be listed") == int(found != held), result
        assert "read_error" not in result and "members.json" not in result and "NOT_FOUND" not in result, result
    first = lost if index == "valid" else kept
    result = core._code_search(ctx, needle, path=folder, root="runtime_data", max_results=1)
    assert [ref for ref in (lost, kept) if f"{folder}/{ref['path']}:1:" in result] == [first], result
    assert result.count(" 1 checkpoint archive(s) could not be listed") == int(first is kept), result


def _as_it_lies(tree):
    """Every name under ``tree`` with its time and bytes: what a read leaves alone."""
    return {path.relative_to(tree).as_posix(): (path.stat().st_mtime_ns, path.is_file() and path.read_bytes())
            for path in (tree, *tree.rglob("*"))}


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("index", ["valid", "absent"])
def test_a_search_only_reads_archives_that_lie_in_a_project(tmp_path, monkeypatch, index, fallback):
    """Archives copied into an ordinary project are searched as its files are: whatever address the search is given, no
    ``state`` folder, lock or repair mark appears there. The readable generation answers from its own sidecar and the
    damaged one is told; the index lying beside them is not this installation's, so it is not asked."""
    from ouroboros import code_search_rg

    data, exported, project = tmp_path / "data", tmp_path / "exported", tmp_path / "project"
    needle, folder = "HELD_IN_A_PROJECT", "task_results/artifacts/two"
    lost, kept = _two_generations_first_damaged(exported, needle, index=index)
    for part in ("task_results", "observability"):
        shutil.copytree(exported / part, project / part)
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))

    def loose_files(*_args, **_kwargs):
        if fallback:
            raise FileNotFoundError("simulated missing rg")
        return code_search_rg.RgSearchResult([], False, False, False, 0)

    monkeypatch.setattr(code_search_rg, "search_with_rg", loose_files)
    ctx, before = ToolContext(repo_dir=project, drive_root=data), _as_it_lies(project)
    for path, found, told in ((".", [kept], 1), (folder, [kept], 1), (f"{folder}/{kept['path']}", [kept], 0),
                              (f"{folder}/{lost['path']}", [], 1)):
        result = core._code_search(ctx, needle, path=path)
        assert _as_it_lies(project) == before, path
        assert [ref for ref in (lost, kept) if f"{folder}/{ref['path']}:1:" in result] == found, result
        assert result.count(" 1 checkpoint archive(s) could not be listed") == told, result
        assert "NOT_FOUND" not in result and "folder(s)" not in result, result


def test_a_child_drive_met_by_its_folder_name_is_only_read(tmp_path, monkeypatch):
    """The data root a search was admitted to asks its own index about a damaged generation. A child drive beneath it,
    found by the layout's folder names, is another tree: its damaged generation is told and nothing is written there,
    whether the search starts at the root, at the child's task folder or at the lost address itself."""
    from ouroboros import code_search_rg

    data, needle, folder = tmp_path / "data", "HELD_ON_TWO_DRIVES", "task_results/artifacts/two"
    child, below = data / "task_drives" / "child", f"task_drives/child/{folder}"
    lost, kept = _two_generations_first_damaged(data, needle, index="valid")
    for part in ("task_results", "observability"):  # the same archives and index again, under the child's folder
        shutil.copytree(data / part, child / part)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setattr(code_search_rg, "search_with_rg",
                        lambda *_a, **_k: code_search_rg.RgSearchResult([], False, False, False, 0))
    ctx, before = ToolContext(repo_dir=tmp_path, drive_root=data), _as_it_lies(child)
    for path, found in ((".", [(folder, lost), (folder, kept), (below, kept)]), (below, [(below, kept)]),
                        (f"{below}/{lost['path']}", [])):
        result = core._code_search(ctx, needle, path=path, root="runtime_data")
        assert _as_it_lies(child) == before, path
        assert [(base, ref) for base in (folder, below) for ref in (lost, kept)
                if f"runtime_data:{base}/{ref['path']}:1:" in result] == found, result
        assert result.count(" 1 checkpoint archive(s) could not be listed") == 1 and "NOT_FOUND" not in result, result


def test_a_generation_indexed_a_moment_after_the_listing_is_still_told(tmp_path, monkeypatch):
    """One read of the index lists a task's handles and says whose pack its unreadable sidecar is: a generation the
    repair writes right after that read stays a gap this search tells, and the next search finds it."""
    from ouroboros import task_source_views as tsv

    data, needle, opened = tmp_path / "data", "INDEXED_A_MOMENT_LATER", evidence_packs.open_index
    lost, kept = _two_generations_first_damaged(data, needle, index="valid")
    folder = data / "task_results" / "artifacts" / "two"
    with opened(data, write=True) as conn:
        late = [tuple(conn.execute("SELECT * FROM packs WHERE path='two.xz'").fetchone())]
        conn.execute("DELETE FROM packs WHERE path='two.xz'")

    @contextlib.contextmanager
    def repaired_after(*args, **kwargs):
        with opened(*args, **kwargs) as conn:
            yield conn
        if late:
            with opened(data, write=True) as conn:
                conn.execute("INSERT INTO packs VALUES (?,?,?,?,?,?,?)", late.pop())

    monkeypatch.setattr(evidence_packs, "open_index", repaired_after)
    for found, told in (([kept], {"unlisted_archives": 1}), ([lost, kept], {})):
        dropped: dict = {}
        matches, *_rest = tsv.search_virtual_sources(folder, needle, regex=False, dropped=dropped,
                                                     index_drives={data.resolve()})
        assert {match.path for match in matches} == {folder / ref["path"] for ref in found} and dropped == told


def test_a_saved_state_stays_while_the_index_lacks_one_damaged_generation(tmp_path, monkeypatch):
    """The index answers for a sidecar that does not read only by holding that very generation. With the other one's
    rows alone, and no fault recorded, the listing is not whole: the finished work keeps its saved state, for a line
    "its bytes are kept nowhere" would be false. Once the index holds the generation, the state goes and its line
    names the archive."""
    import hashlib

    from ouroboros.startup_migrations import prepare_startup_state
    from tests.test_worked_copy_retirement import DAYS, _file, _ledger, _prune, _queue, _task

    data, states = tmp_path / "data", []
    prepare_startup_state(data)
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", str(DAYS))
    monkeypatch.setattr("ouroboros.task_status._SNAPSHOT_OWNERSHIP_FRESH_SEC", 600.0)  # as that module's fixture
    _queue(data)
    handles = _task(data, "partial")
    with monkeypatch.context() as older_body:  # it packed saved states too, one generation a pass
        older_body.setattr(ssr, "worked_copy", lambda folder, name: None)
        for wait, text in (("8", "first generation"), ("9", "second generation")):
            sha = hashlib.sha256(text.encode()).hexdigest()
            states.append(_file(handles / "context_checkpoints" / f"owner-wait-{wait * 32}-{sha}.json", text))
            legacy.pack_task(data, "partial")
    first = states[0]
    assert evidence_packs.materialize_handle(data, "partial", f"source_handles/context_checkpoints/{first.name}")
    (evidence_packs.packs_dir(data) / "partial.members.json").write_text("{ cut", encoding="utf-8")
    with evidence_packs.open_index(data, write=True) as conn:
        row = tuple(conn.execute("SELECT * FROM packs WHERE path='partial.xz'").fetchone())
        conn.execute("DELETE FROM packs WHERE path='partial.xz'")
    report = _prune(data)
    assert report["held"] == {"packs_unknown": 1} and first.exists() and not _ledger(handles), report
    with evidence_packs.open_index(data, write=True) as conn:
        conn.execute("INSERT INTO packs VALUES (?,?,?,?,?,?,?)", row)
    report = _prune(data)
    assert report["removed"] == 1 and not first.exists(), report
    assert [line["packed"] for line in _ledger(handles)] == [["observability/packs/partial.xz"]]


def test_a_packed_checkpoint_the_policy_refuses_is_never_decoded(tmp_path, monkeypatch):
    """The read policy judges a packed checkpoint by its address and size before its archive is opened, and what it
    refuses is no gap of the search."""
    from ouroboros import task_source_views as tsv

    data, asked, dropped = tmp_path / "data", [], {}
    ref = artifacts.store_actor_source_bytes(data, "two", category="context_checkpoints", source_id="cp",
                                             data=b'{"note": "HELD_BUT_REFUSED"}', extension="json")
    assert legacy.pack_task(data, "two") is not None
    monkeypatch.setattr(evidence_packs, "member_bytes", lambda *_a, **_k: pytest.fail("decoded a refused checkpoint"))
    matches, *_rest = tsv.search_virtual_sources(data, "HELD_BUT_REFUSED", regex=False, dropped=dropped,
                                                 path_allowed=lambda path, **facts: asked.append((path, facts)))
    held = data / "task_results" / "artifacts" / "two" / ref["path"]
    assert asked == [(held, {"virtual": True, "size": ref["size"]})] and matches == [] and dropped == {}


def test_a_limit_cuts_packed_matches_in_one_fixed_order(tmp_path, monkeypatch):
    """Tasks come as their first sidecars are listed, also when that one holds no checkpoint (``c.2``), and a task's
    names are sorted over all its generations: here each pack holds its names in the opposite order, and the second
    pack of ``a`` and then another task's (``a.b``) are listed before the first. A search cut at one match has read the
    sidecars up to its first task's last, once each, and one archive: the earlier copy of a name packed twice. A search
    of one task keeps that order, also when its first sidecar is damaged and the index alone places those names, and an
    address finds itself alone."""
    import hashlib

    from ouroboros import task_source_views as tsv

    data, needle, held = tmp_path / "data", "HELD_IN_ONE_ORDER", {}
    folder = data / "task_results" / "artifacts"
    folder.mkdir(parents=True)
    for task, generation, names in (("a", 1, "ca"), ("a", 2, "dba"), ("a.b", 1, "a"),
                                    ("c", 1, "a"), ("c", 2, ""), ("c.b", 1, "a")):
        members = []
        for name in names:
            raw = json.dumps({"name": name, "note": needle}).encode("utf-8")
            path = f"source_handles/context_checkpoints/{name}-{hashlib.sha256(raw).hexdigest()}.json"
            members.append(legacy.member(raw, path=path))
            held[task, name] = folder / task / path
        legacy.write_pack(data, task, generation, members or [legacy.member(b'"a blob, no checkpoint"')])
    order = [held[task, name] for task, names in (("a", "abcd"), ("a.b", "a"), ("c", "a"), ("c.b", "a"))
             for name in names]

    def search(root, **limit):
        dropped: dict = {}
        found, truncated, *cut, _files = tsv.search_virtual_sources(root, needle, regex=False, dropped=dropped, **limit)
        assert cut == [False, False] and dropped == {}  # neither the file cap nor the deadline, and no gap
        return [match.path for match in found], truncated

    for limit in range(1, len(order) + 2):
        assert search(data, max_results=limit) == (order[:limit], limit <= len(order)), limit
    opened, read, decode = [], evidence_packs.read_sidecar, evidence_packs.member_bytes
    with monkeypatch.context() as seen:
        seen.setattr(evidence_packs, "read_sidecar", lambda path, **kw: opened.append(path.name) or read(path, **kw))
        seen.setattr(evidence_packs, "member_bytes", lambda pack, ref: opened.append(pack.name) or decode(pack, ref))
        assert search(data, max_results=1) == (order[:1], True)
    assert opened == ["a.2.members.json", "a.b.members.json", "a.members.json", "a.xz"]
    for place in ("a", "a/source_handles", "a/source_handles/context_checkpoints"):
        assert search(folder / place) == (order[:4], False), place
        assert search(folder / place, max_results=1) == (order[:1], True), place
    for address in order:
        assert search(address) == ([address], False), address
    evidence_packs.ensure_index(data)
    (evidence_packs.packs_dir(data) / "a.members.json").write_text("{ cut", encoding="utf-8")
    decoded, asked = [], {"index_drives": {data.resolve()}}
    with monkeypatch.context() as seen:
        seen.setattr(evidence_packs, "member_bytes", lambda pack, ref: decoded.append(pack.name) or decode(pack, ref))
        assert search(folder / "a", **asked) == (order[:4], False)
    assert decoded == ["a.xz", "a.2.xz", "a.xz", "a.2.xz"]  # by name; the later copy of ``a`` is not read
    for limit in range(1, 6):
        assert search(folder / "a", max_results=limit, **asked) == (order[:4][:limit], limit <= 4), limit


@pytest.mark.parametrize("fallback", [False, True])
def test_a_refused_archive_folder_is_unknown_and_costs_no_held_match(tmp_path, monkeypatch, fallback):
    """A folder of archives that refuses its listing, or the look for one task's names, is never an absence: the loose
    match and another drive's packed one stay, and no second walk of the tree starts. The folder is told once, without
    its name, also when the walk of the files on disk could list it just before: only a refusal that walk has counted,
    of this folder or of one above it, is not counted again."""
    from ouroboros import code_search_rg, task_source_views as tsv

    data, needle, folder, refs = tmp_path / "data", "HELD_BESIDE_A_REFUSAL", "task_results/artifacts/two", {}
    child, packs, walk, walked = data / "task_drives" / "child", evidence_packs.packs_dir(data), os.walk, []
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    for drive in (data, child):
        refs[drive] = artifacts.store_actor_source_bytes(
            drive, "two", category="context_checkpoints", source_id="cp",
            data=json.dumps({"note": needle}).encode("utf-8"), extension="json")["path"]
        assert legacy.pack_task(drive, "two") is not None
    loose = artifacts.task_artifacts_dir(data, "two", create=True) / "loose.txt"
    loose.write_text(needle, encoding="utf-8")

    def refusing(names):
        def look(root, *task):
            if Path(root).name == "data":
                raise PermissionError(13, "fixture: the folder refuses")
            return names(root, *task)
        return look

    def loose_files(*_args, **_kwargs):  # rg's walk, as Python's own below, can list every folder
        if fallback:
            raise FileNotFoundError("simulated missing rg")
        return code_search_rg.RgSearchResult([code_search_rg.RgMatch(loose, 1, needle)], False, False, False, 1)

    for reader in ("_sidecar_names", "_task_sidecar_names"):
        monkeypatch.setattr(evidence_packs, reader, refusing(getattr(evidence_packs, reader)))
    monkeypatch.setattr(code_search_rg, "search_with_rg", loose_files)
    monkeypatch.setattr(os, "walk", lambda top, **kwargs: walked.append(top) or walk(top, **kwargs))
    for unlisted, told in (([], {"unlisted_directories": 1}), ([packs], {}), ([packs.parent], {}),
                           ([child, loose.parent, f"{packs}-old"], {"unlisted_directories": 1})):
        dropped: dict = {}
        matches, *_rest = tsv.search_virtual_sources(data, needle, regex=False, dropped=dropped,
                                                     unlisted=[str(refused) for refused in unlisted])
        assert [match.path for match in matches] == [child / folder / refs[child]] and dropped == told, unlisted
    assert walked == []
    ctx = ToolContext(repo_dir=tmp_path, drive_root=data)
    for path, held, walks in ((".", True, 1), (folder, True, 1), (f"{folder}/{refs[data]}", False, 0)):
        walked.clear()
        result = core._code_search(ctx, needle, path=path, root="runtime_data")
        assert ("two/loose.txt:1:" in result) == held and "NOT_FOUND" not in result, result
        assert result.count(" 1 folder(s) could not be listed") == 1 and "archive(s)" not in result, result
        assert "observability" not in result.split("\n\n")[0] and len(walked) == (walks if fallback else 0), result


def test_a_failed_artifact_listing_preserves_the_other_drives(tmp_path, monkeypatch):
    from ouroboros import task_source_views as tsv

    data = tmp_path / "data"
    child = data / "task_drives" / "child"
    rel = "source_handles/context_checkpoints/cp.txt"
    for drive in (data, child):
        tss.put_source(drive, "two", rel, b"match", category="context_checkpoints", source_id="cp")
    folder = child / "task_results" / "artifacts"
    scan = os.scandir

    def listing(path):
        if path == folder:
            raise PermissionError(13, "unavailable", str(folder))
        return scan(path)

    monkeypatch.setattr(os, "scandir", listing)
    for unlisted in ([], [str(folder)]):
        dropped = {}
        matches, *_ = tsv.search_virtual_sources(data, "match", regex=False, dropped=dropped, unlisted=unlisted)
        assert [hit.path for hit in matches] == [data / "task_results" / "artifacts" / "two" / rel]
        assert dropped == ({} if unlisted else {"unlisted_directories": 1})


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("refused_look", ["containers", "packs", "both"])
@pytest.mark.parametrize(("layout", "tail"), [("task_drives", ""), ("state/headless_tasks", "data")])
def test_a_refused_folder_of_child_drives_is_unknown_and_costs_no_held_match(
        tmp_path, monkeypatch, layout, tail, refused_look, fallback):
    """The walk of the files on disk can list a folder of child drives a moment before the look for ``sources.sqlite``,
    the look for archives, or both, are refused it. The matches beside it stay and the folder is told once, unless that
    walk counted it or one above it; a limit reached among the containers does not hide it. Without a refusal nothing
    is told, and a folder that is gone by then held nothing."""
    from ouroboros import code_search_rg, task_source_views as tsv

    data, needle, rel = tmp_path / "data", "HELD_BESIDE_THE_DRIVES", "source_handles/context_checkpoints/cp.txt"
    base, folder = data / layout, "task_results/artifacts/two"
    child = base / "child" / tail
    for drive in (data, child):
        tss.put_source(drive, "two", rel, needle.encode("utf-8"), category="context_checkpoints", source_id="cp")
    held, below = data / folder / rel, child / folder / rel
    admitted, scandir, looks, refusal = tsv._admitted_artifact_roots, os.scandir, [], [PermissionError]

    def look(*args, **kwargs):  # refused inside this look alone: every other listing of the folder goes through
        looks.append("packs" if looks else "containers")

        def listing(path):
            if refusal and os.path.realpath(path) == os.path.realpath(base) and refused_look in (looks[-1], "both"):
                raise refusal[0](13, "fixture: the folder refuses", str(path))
            return scandir(path)

        with monkeypatch.context() as patch:
            patch.setattr(os, "scandir", listing)
            return admitted(*args, **kwargs)

    monkeypatch.setattr(tsv, "_admitted_artifact_roots", look)

    def search(**options):
        looks.clear()
        dropped: dict = {}
        matches, *_rest = tsv.search_virtual_sources(data, needle, regex=False, dropped=dropped, **options)
        return {match.path for match in matches}, dropped

    found = {held, below} if refused_look == "packs" else {held}
    for unlisted, told in (([], {"unlisted_directories": 1}), ([base], {}), ([base.parent], {}),
                           ([base / "child"], {"unlisted_directories": 1})):
        assert search(unlisted=[str(path) for path in unlisted]) == (found, told), unlisted
    cut, told = search(max_results=1)  # the archives are not asked any more
    assert len(cut) == 1 and told == ({} if refused_look == "packs" else {"unlisted_directories": 1})
    refusal[:] = [FileNotFoundError]
    assert search() == (found, {})

    def loose_files(*_args, **_kwargs):  # rg's walk, as Python's own, lists every folder
        if fallback:
            raise FileNotFoundError("simulated missing rg")
        return code_search_rg.RgSearchResult([], False, False, False, 0)

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setattr(code_search_rg, "search_with_rg", loose_files)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=data)
    for refuses, told in ((True, 1), (False, 0)):
        refusal[:] = [PermissionError] if refuses else []
        looks.clear()
        result = core._code_search(ctx, needle, root="runtime_data")
        assert f"runtime_data:{folder}/{rel}:1:" in result, result
        assert (f"{layout}/child" in result) == (not refuses or refused_look == "packs"), result
        assert result.count(" 1 folder(s) could not be listed") == told and "archive(s)" not in result, result


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="mode 0 denies a folder only to a POSIX non-root")
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("denied", ["observability", "observability/packs"])
def test_a_denied_archive_folder_is_told_once(tmp_path, monkeypatch, denied, fallback):
    """The walk of the files on disk and the look for archives can meet one denied folder. A search of the whole root,
    of the task's folder and of a packed address each count it once, keep the loose match and call nothing absent; the
    whole listing retirement asks for is unknown."""
    from ouroboros import code_search_rg

    data, needle, folder = tmp_path / "data", "HELD_BESIDE_A_DENIAL", "task_results/artifacts/two"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    ref = artifacts.store_actor_source_bytes(data, "two", category="context_checkpoints", source_id="cp",
                                             data=json.dumps({"note": needle}).encode("utf-8"), extension="json")
    assert legacy.pack_task(data, "two") is not None
    (artifacts.task_artifacts_dir(data, "two", create=True) / "loose.txt").write_text(needle, encoding="utf-8")

    def no_rg(*_args, **_kwargs):
        raise FileNotFoundError("simulated missing rg")

    if fallback:
        monkeypatch.setattr(code_search_rg, "search_with_rg", no_rg)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=data)
    (data / denied).chmod(0)
    try:
        for path, held in ((".", True), (folder, True), (f"{folder}/{ref['path']}", False)):
            result = core._code_search(ctx, needle, path=path, root="runtime_data")
            assert ("two/loose.txt:1:" in result) == held and "NOT_FOUND" not in result, result
            assert result.count(" 1 folder(s) could not be listed") == 1 and "archive(s)" not in result, result
        assert evidence_packs.packed_handle_packs(data, "two", complete=True) is None
    finally:
        (data / denied).chmod(0o755)


def test_unreadable_pack_sidecars_are_counted_one_by_one(tmp_path):
    """The gap count is of the sidecars: two that fail with one text (the same name on two drives) are two, and one
    met by the walk and again by its task's listing is one; a task with no readable generation left counts each.
    A handle its container still answers has no gap: its search asks no archive."""
    from ouroboros import task_source_views as tsv

    data, needle = tmp_path / "data", "COUNTED_ONE_BY_ONE"
    drives = {drive: _two_generations_first_damaged(drive, needle, index="absent")
              for drive in (data, data / "task_drives" / "child")}
    folders = {drive: drive / "task_results" / "artifacts" / "two" for drive in drives}
    dropped: dict = {}
    matches, *_rest = tsv.search_virtual_sources(data, needle, regex=False, dropped=dropped)
    assert {m.path for m in matches} == {folders[drive] / kept["path"] for drive, (_lost, kept) in drives.items()}
    assert dropped == {"unlisted_archives": 2}
    (evidence_packs.packs_dir(data) / "two.2.members.json").write_text("{ cut", encoding="utf-8")
    for folder in (folders[data], folders[data] / "source_handles" / "context_checkpoints"):
        dropped = {}
        assert tsv.has_virtual_source(folder)  # nothing calls it absent, whatever is left of it on disk
        assert tsv.search_virtual_sources(folder, needle, regex=False, dropped=dropped)[0] == []
        assert dropped == {"unlisted_archives": 2}
    held, dropped = drives[data][0]["path"], {}
    tss.put_source(data, "two", held, needle.encode("utf-8"), category=tss.CHECKPOINT_CATEGORY, source_id="cp1")
    matches, *_rest = tsv.search_virtual_sources(folders[data] / held, needle, regex=False, dropped=dropped)
    assert [m.path for m in matches] == [folders[data] / held] and dropped == {}


@pytest.mark.parametrize("index", ["valid", "absent"])
def test_a_wide_search_keeps_a_task_whose_only_sidecar_is_damaged(tmp_path, monkeypatch, index):
    """A search of many tasks learns them from their sidecars, and the task of one that does not read from the index,
    whose row alone says whose a dotted name is (``a.2``: the second pack of ``a``; ``b.2``: that task's own first).
    No match is lost then and no gap is told. Without the index only the readable archive answers and each other one
    is told. While every sidecar reads, the folder is listed once, each is read once and the index stays closed, to a
    search of one task as well."""
    from ouroboros import task_source_views as tsv

    data, needle, held = tmp_path / "data", "HELD_BY_THE_INDEX", {"a": set(), "b": set(), "b.2": set()}
    for task, source in (("a", "first"), ("a", "second"), ("b", "only"), ("b.2", "only")):
        ref = artifacts.store_actor_source_bytes(
            data, task, category="context_checkpoints", source_id=source,
            data=json.dumps({"task": task, "source": source, "note": needle}).encode("utf-8"), extension="json")
        assert legacy.pack_task(data, task) is not None
        held[task].add(data / "task_results" / "artifacts" / task / ref["path"])
    legacy.index(data, *legacy.write_pack(data, "c", 1, [legacy.member(b'"a blob, no checkpoint"')]))
    names, listings, every = evidence_packs._sidecar_names, [], set().union(*held.values())
    read, reads = evidence_packs.read_sidecar, []
    assert names(data) == {f"{stem}.members.json" for stem in ("a", "a.2", "b", "b.2", "c")}

    def search(root):
        dropped: dict = {}
        matches, *_rest = tsv.search_virtual_sources(root, needle, regex=False, dropped=dropped,
                                                     index_drives={data.resolve()})
        return {match.path for match in matches}, dropped

    directory, folder = evidence_packs.packs_dir(data), data / "task_results" / "artifacts" / "b"
    with monkeypatch.context() as healthy:
        healthy.setattr(evidence_packs, "open_index", lambda *_a, **_k: pytest.fail("the index was opened"))
        healthy.setattr(evidence_packs, "_sidecar_names", lambda root: listings.append(root) or names(root))
        healthy.setattr(evidence_packs, "read_sidecar", lambda path, **kw: reads.append(path.name) or read(path, **kw))
        assert search(data) == (every, {}) and listings == [data] and sorted(reads) == sorted(names(data))
        assert search(folder) == (held["b"], {})
    for stem in ("a", "a.2", "b.2", "c"):
        (directory / f"{stem}.members.json").write_text("{ cut", encoding="utf-8")
    if index == "valid":
        assert search(data) == (every, {}) and search(folder) == (held["b"], {})
    else:
        (directory / evidence_packs.INDEX_NAME).unlink()
        assert search(data) == (held["b"], {"unlisted_archives": 4})
        assert search(folder) == (held["b"], {"unlisted_archives": 1})  # ``b.2`` may be its second pack


def test_a_run_of_damaged_sidecars_ends_by_the_deadline_and_keeps_no_document(tmp_path, monkeypatch):
    """Damaged sidecars in a row yield nothing between their reads: a wide search and one task's listing alike read the
    deadline before each one, and it bounds the wait for the index asked about them. A fault's traceback holds the
    whole document, so none outlives its own read (the collector is off: a cycle would stay)."""
    import gc
    import weakref
    from types import SimpleNamespace

    from ouroboros import store, store_access, task_source_views as tsv

    data, clock, faults, kept, waits, runs = tmp_path / "data", {"now": 0.0}, [], [], [], []
    directory, folder = evidence_packs.packs_dir(data), data / "task_results" / "artifacts" / "a"
    for path in (directory, folder):
        path.mkdir(parents=True)
    for stem in ("a", "a.2", "a.3", "b"):  # three may be the task ``a``'s own
        (directory / f"{stem}.members.json").write_text("{ cut", encoding="utf-8")
    read, lock = evidence_packs.read_sidecar, store.name_lock

    def alive():
        return sum(fault() is not None for fault in faults)

    def slow_read(path, **kwargs):
        clock["now"] += 1.0
        kept.append(alive())
        try:
            return read(path, **kwargs)
        except evidence_packs.SidecarCorrupt as exc:
            faults.append(weakref.ref(exc))
            raise

    def seen_lock(root, name, *, timeout_sec, **kwargs):
        waits.append(timeout_sec)
        return lock(root, name, timeout_sec=timeout_sec, **kwargs)

    monkeypatch.setattr(evidence_packs, "read_sidecar", slow_read)
    monkeypatch.setattr(store, "name_lock", seen_lock)
    for module in (evidence_packs, store_access, tsv):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    enabled = gc.isenabled()
    gc.disable()
    try:
        for root, deadline in ((data, 1.5), (data, 4.5), (folder, 1.5), (folder, None)):
            clock["now"], dropped = 0.0, {}
            *_rest, hit, _files = tsv.search_virtual_sources(
                root, "x", regex=False, deadline=deadline, dropped=dropped, index_drives={data.resolve()})
            runs.append((len(faults), max([*kept, alive()]), hit, dropped, waits[:]))
            for seen in (faults, kept, waits):
                seen.clear()
        clock["now"] = 2.0  # no time left for the look before a search: unknown, never an absence, and nothing is read
        assert tsv.has_virtual_source(folder, deadline=1.5) and not faults
    finally:
        if enabled:
            gc.enable()
    assert runs == [(2, 0, True, {"unlisted_archives": 2}, []), (4, 0, False, {"unlisted_archives": 4}, [0.5]),
                    (2, 0, True, {"unlisted_archives": 2}, []),
                    (3, 0, False, {"unlisted_archives": 3}, [evidence_packs.INDEX_WAIT_SEC])]


def test_the_search_budget_counts_the_archive_probe_which_a_path_on_disk_skips(tmp_path, monkeypatch):
    """A path not on disk is looked for in the archives within the search's own time; one that is needs no look."""
    import time

    from ouroboros import code_search_rg, task_source_views as tsv

    data, folder, probes, deadlines = tmp_path / "data", "task_results/artifacts/two", [], []
    (data / folder).mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))

    def probe(path, *, index_drives, deadline):
        probes.append((path.name, index_drives, deadline, time.monotonic()))
        while time.monotonic() == probes[-1][-1]:  # until a coarse clock ticks
            pass
        return True

    def merged(result, *_args, deadline, **_kwargs):
        deadlines.append(deadline)
        return result

    monkeypatch.setattr(code_search_rg, "search_with_rg",
                        lambda *_a, **_k: code_search_rg.RgSearchResult([], False, False, False, 0))
    monkeypatch.setattr(tsv, "has_virtual_source", probe)
    monkeypatch.setattr(tsv, "merge_virtual_search", merged)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=data)
    for path in (folder, f"{folder}/source_handles/context_checkpoints/gone.json"):
        core._code_search(ctx, "needle", path=path, root="runtime_data")
    ((name, drives, deadline, started),) = probes
    assert name == "gone.json" and drives == {data.resolve()}
    assert max(deadline, deadlines[1]) <= started + code_search_rg._search_wall_clock_sec()


@pytest.mark.parametrize("linked", ["task_results", "task_folder"])
def test_symlinked_layout_writes_reads_lists_and_searches_container(tmp_path, monkeypatch, linked):
    from ouroboros import task_source_views as tsv
    from tests.test_task_download_confinement import _junction_or_link

    data, elsewhere, tid = tmp_path / "data", tmp_path / "elsewhere", "task-linked"
    elsewhere.mkdir()
    if linked == "task_results":
        data.mkdir()
        _junction_or_link(data / "task_results", elsewhere)
    else:
        (data / "task_results" / "artifacts").mkdir(parents=True)
        _junction_or_link(data / "task_results" / "artifacts" / tid, elsewhere)
    payload = b'{"turn":1,"text":"linked needle"}\n'
    ref = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="cp-linked", data=payload, extension="json")
    assert artifacts.read_actor_source_bytes(data, tid, ref) == payload
    assert tss.get_source_bytes(data, tid, ref["path"]) == payload
    assert [row["path"] for row in tss.list_sources(data, tid)] == [ref["path"]]
    task_dir = data / "task_results" / "artifacts" / tid
    matches, *_rest = tsv.search_virtual_sources(task_dir, "linked needle", regex=False)
    assert [m.path for m in matches] == [task_dir / ref["path"]]
    # The mind's own file tools, through their public dispatch, find the checkpoint that exists only in the container.
    from ouroboros.tools.registry import ToolRegistry

    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    registry.set_context(ToolContext(repo_dir=repo, drive_root=data, task_id=tid))
    assert not (task_dir / ref["path"]).exists()
    read = registry.execute("read_file", {"root": "artifact_store", "path": ref["path"]})
    assert "linked needle" in read, read
    listed = registry.execute("list_files", {"root": "artifact_store", "path": str(Path(ref["path"]).parent)})
    assert Path(ref["path"]).name in listed, listed
    tree = registry.execute("list_files", {"root": "artifact_store", "path": ".", "depth": 5})
    assert ref["path"] in tree, tree
    found = registry.execute("search_code", {"root": "artifact_store", "path": ".", "query": "linked needle"})
    assert f"{ref['path']}:1:" in found, found
    in_container = registry.execute("search_code", {"root": "artifact_store", "path": "source_handles/sources.sqlite", "query": "linked needle"})
    assert f"{ref['path']}:1:" in in_container, in_container
    assert not (task_dir / ref["path"]).exists()
    streamed = artifacts.stream_actor_source(data, tid, category="tool_results", source_id="tool-linked", extension="txt",
                                             fill=lambda sink: sink.write(b"tool output"))
    assert (task_dir / streamed["path"]).read_bytes() == b"tool output"
    assert artifacts.read_actor_source_bytes(data, tid, streamed) == b"tool output"
    # The rollback export for an older body, through the switch's own entry, follows the same link.
    from ouroboros import store_switch, task_source_export as tse

    exported = store_switch.export_sources_for_older_body(data, tse.BEFORE_CONTAINERS)
    assert exported["status"] == "restored" and not exported.get("skipped_containers"), exported
    assert (task_dir / ref["path"]).read_bytes() == payload
    assert (elsewhere / ("" if linked == "task_folder" else f"artifacts/{tid}/") / ref["path"]).read_bytes() == payload


def test_a_child_reads_its_lineage_container_only_checkpoints_through_a_linked_task_results(tmp_path, monkeypatch):
    """``task_results`` is a directory link: a child task reads its parent's and its root's checkpoints that exist
    only in their containers, addressed at their logical paths, as the file tools read its own."""
    from ouroboros.tools.registry import ToolRegistry
    from tests.test_task_download_confinement import _junction_or_link

    data, elsewhere, repo = tmp_path / "data", tmp_path / "elsewhere", tmp_path / "repo"
    for folder in (data, elsewhere, repo):
        folder.mkdir()
    _junction_or_link(data / "task_results", elsewhere)
    paths = {}
    for tid in ("task-root", "task-parent"):
        ref = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="cp",
                                                 data=f'{{"text":"{tid} needle"}}\n'.encode(), extension="json")
        paths[tid] = data / "task_results" / "artifacts" / tid / ref["path"]
        assert not paths[tid].exists()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    registry.set_context(ToolContext(repo_dir=repo, drive_root=data, task_id="task-child", task_metadata={
        "parent_task_id": "task-parent", "root_task_id": "task-root"}))
    for tid, path in paths.items():
        read = registry.execute("read_file", {"root": "artifact_store", "path": str(path)})
        assert f"{tid} needle" in read, read
        assert not path.exists()


def test_malformed_ledger_lines_are_skipped_and_a_retirement_line_still_hides_its_row(tmp_path):
    import hashlib

    from ouroboros import task_source_views as tsv

    data, tid = tmp_path / "data", "task-ledger"
    kept, gone = b'{"kept":1}\n', b'{"gone":2}\n'
    kept_rel, gone_rel = (f"source_handles/context_checkpoints/{hashlib.sha256(b).hexdigest()}.json" for b in (kept, gone))
    for rel, payload in ((kept_rel, kept), (gone_rel, gone)):
        tss.put_source(data, tid, rel, payload, category=tss.CHECKPOINT_CATEGORY, source_id=rel)
    gone_name, gone_sha = gone_rel.rsplit("/", 1)[1], hashlib.sha256(gone).hexdigest()
    ledger = ssr._ledger(data, tid)
    ledger.write_bytes(b"\xe2\x82 torn\n" + b'["not-an-object"]\n{"folder": "context_checkpoints"}\n{not json\n'
                       + json.dumps({"folder": "context_checkpoints", "name": gone_name, "sha256": gone_sha}).encode("utf-8") + b"\n")
    assert [line["name"] for line in ssr.retired_lines(data, tid)] == [gone_name]
    assert tsv.retired_keys(data, tid) == {("context_checkpoints", gone_name, gone_sha)}
    assert tsv.container_handle_bytes(data, tid, kept_rel) == kept
    assert tsv.container_handle_info(data, tid, kept_rel)["sha256"] == hashlib.sha256(kept).hexdigest()
    assert tsv.container_handle_bytes(data, tid, gone_rel) is None
    assert [name for name, _d in tsv.virtual_entries_at(data / "task_results" / "artifacts" / tid / "source_handles" / "context_checkpoints")] == [kept_rel.rsplit("/", 1)[1]]


def test_handle_name_listing_answers_a_damaged_container_with_the_readers_errors(tmp_path):
    import hashlib

    data = tmp_path / "data"
    payload = b'{"packable":1}\n'
    rel = f"source_handles/context_checkpoints/{hashlib.sha256(payload).hexdigest()}.json"
    for tid in ("task-readable", "task-broken"):
        tss.put_source(data, tid, rel, payload, category=tss.CHECKPOINT_CATEGORY, source_id=tid)
    tss.container_path_for_task(data, "task-broken").write_bytes(b"not a sqlite database" * 64)
    # The handle-name listing answers a damaged container with the readers' own (OSError, ValueError) classes.
    assert evidence_packs.packed_handle_names(data, "task-readable") == [rel.rsplit("/", 1)[1]]
    with pytest.raises((OSError, ValueError)) as unread:
        evidence_packs.packed_handle_names(data, "task-broken")
    assert not isinstance(unread.value, sqlite3.Error)


def test_a_container_search_reads_every_row_on_one_connection(tmp_path, monkeypatch):
    from ouroboros import store, task_source_views as tsv

    data, tid = tmp_path / "data", "task-one-search"
    for index in range(6):
        body = (f'{{"turn":{index},"text":"' + "w," * 500 + ("needle-six" if index == 5 else "") + '"}').encode("utf-8")
        tss.put_source(data, tid, f"source_handles/context_checkpoints/c{index}.json", body,
                       category="context_checkpoints", source_id=f"c{index}")
    opens: list = []
    real_connect = store.counted_connect
    monkeypatch.setattr(store, "counted_connect", lambda *a, **k: (opens.append(a[1]), real_connect(*a, **k))[1])
    matches, truncated, capped, deadline_hit, searched = tsv.search_container_sources(data, "needle-six", regex=False)
    assert [m.path.name for m in matches] == ["c5.json"] and searched == 6
    assert (truncated, capped, deadline_hit) == (False, False, False)
    assert len(opens) == 1


def test_regex_search_discloses_python_regex_on_container_sources(tmp_path, monkeypatch):
    from ouroboros import code_search_rg, task_source_views

    data, repo, tid = tmp_path / "data", tmp_path / "repo", "task-dialect"
    repo.mkdir()
    art_root = artifacts.task_artifacts_dir(data, tid, create=True)
    (art_root / "loose_note.txt").write_text("sample 47\n", encoding="utf-8")
    tss.put_source(data, tid, "workspace_residual/w/row.txt", b"sample 47\n", category="workspace_residual", source_id="w")
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id=tid)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    with monkeypatch.context() as fallback:
        fallback.setattr(code_search_rg, "_rg_binary", lambda: "")
        python_out = core._code_search(ctx, "[0-9]+", root="artifact_store", regex=True)
        assert "loose_note.txt:1:" in python_out and "workspace_residual/w/row.txt:1:" in python_out
        assert "ripgrep" not in python_out

    # A source checkout need not have rg. Still exercise the mixed-engine
    # disclosure there. Only real rg understands the POSIX digit class.
    query = "[[:digit:]]+"
    if not code_search_rg._rg_binary():
        from tests.test_code_search_rg import _install_fake_rg

        _install_fake_rg(tmp_path, monkeypatch)
        query = "sample 47"
    regex_out = core._code_search(ctx, query, root="artifact_store", regex=True)
    assert "loose_note.txt:1:" in regex_out
    assert "1 container/packed source(s) searched with Python regex" in regex_out
    literal_out = core._code_search(ctx, "sample 47", root="artifact_store")
    assert "loose_note.txt:1:" in literal_out and "workspace_residual/w/row.txt:1:" in literal_out
    assert "Python regex" not in literal_out and "(ripgrep)" in literal_out

    def unexpected_virtual_search(*_args, **_kwargs):
        pytest.fail("an exhausted result budget should not scan virtual sources")

    monkeypatch.setattr(task_source_views, "search_virtual_sources", unexpected_virtual_search)
    capped = core._code_search(ctx, "sample 47", root="artifact_store", max_results=1)
    assert "(ripgrep)" in capped and "truncated at 1 result" in capped
    assert "loose_note.txt:1:" in capped and "workspace_residual/w/row.txt:1:" not in capped


def test_streaming_code_search_finds_virtual_checkpoint_without_materializing(tmp_path, monkeypatch):
    data = tmp_path / "data"
    repo = tmp_path / "repo"
    repo.mkdir()
    tid = "task-search"
    needle = "UNIQUE_STREAM_SEARCH_TOKEN_PR1"
    ref = artifacts.store_actor_source_bytes(
        data, tid, category="context_checkpoints", source_id="cp-search",
        data=json.dumps({"note": needle}).encode("utf-8"), extension="json",
    )
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id=tid)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))

    out_root = core._code_search(ctx, needle, root="artifact_store")
    assert f"{ref['path']}:1:" in out_root
    assert "stat_error" not in out_root
    out_dir = core._code_search(ctx, needle, path="source_handles/context_checkpoints", root="artifact_store")
    assert f"{Path(ref['path']).name}:1:" in out_dir or f"{ref['path']}:1:" in out_dir
    assert not (artifacts.task_artifacts_dir(data, tid, create=False) / ref["path"]).exists()

    # Virtual listing/reading covers both workspace_residual and packed archives without materializing,
    # emits truncation markers over max_entries, and ignores unrelated project sources.sqlite files.
    from ouroboros.tools import core_file_tools
    (repo / "sources.sqlite").write_bytes(b"SQLite format 3\0unrelated project db")
    assert f"{ref['path']}:1:" in core._code_search(ctx, needle, path=".", root="runtime_data")
    tss.put_source(data, tid, "workspace_residual/copy-1/manifest.json",
                   json.dumps({"token": "RESIDUAL_SEARCH_TOK"}).encode("utf-8"),
                   category="workspace_residual", source_id="res-1")
    art_root = artifacts.task_artifacts_dir(data, tid, create=False)
    listed_root = core_file_tools._list_dir(art_root, ".")
    assert "source_handles/" in listed_root and "workspace_residual/" in listed_root
    tree_out = core_file_tools._list_files(ctx, path=".", root="artifact_store", depth=3, include="*.json")
    assert "workspace_residual/copy-1/manifest.json" in tree_out and ref["path"] in tree_out
    res_bytes = core_file_tools._read_source_text(art_root / "workspace_residual/copy-1/manifest.json", {})
    assert "RESIDUAL_SEARCH_TOK" in res_bytes
    assert "workspace_residual/copy-1/manifest.json:1:" in core._code_search(ctx, "RESIDUAL_SEARCH_TOK", root="artifact_store")
    assert not (art_root / "workspace_residual").exists()

    # Exact-file search_code works even when a loose copy also sits on disk.
    loose_cp = art_root / ref["path"]
    loose_cp.parent.mkdir(parents=True, exist_ok=True)
    loose_cp.write_text(json.dumps({"note": needle}), encoding="utf-8")
    exact_out = core._code_search(ctx, needle, path=ref["path"], root="artifact_store")
    assert ":1:" in exact_out and needle in exact_out
    loose_cp.unlink()

    # Truncation marker over max_entries on virtual directory.
    for idx in range(4):
        tss.put_source(data, tid, f"source_handles/context_checkpoints/m-{idx}.json", b"{}",
                       category="context_checkpoints", source_id=f"m-{idx}")
    truncated_list = core_file_tools._list_dir(art_root, "source_handles/context_checkpoints", max_entries=2)
    assert truncated_list[-1] == "...(truncated at 2)"


@pytest.mark.parametrize("layout", ["task_drives", "headless_tasks"])
def test_search_from_a_child_drive_layout_folder_finds_its_container_checkpoint(tmp_path, monkeypatch, layout):
    data, repo = tmp_path / "data", tmp_path / "repo"
    repo.mkdir()
    if layout == "task_drives":
        drive, folders = data / "task_drives" / "child-1", ("task_drives", "task_drives/child-1", ".")
    else:
        drive = data / "state" / "headless_tasks" / "h-1" / "data"
        folders = ("state", "state/headless_tasks", "state/headless_tasks/h-1", ".")
    needle = f"CHILD_DRIVE_NEEDLE_{layout.upper()}"
    ref = artifacts.store_actor_source_bytes(drive, "task-child", category="context_checkpoints", source_id="cp-child",
                                             data=json.dumps({"note": needle}).encode("utf-8"), extension="json")
    assert not (drive / "task_results" / "artifacts" / "task-child" / ref["path"]).exists()
    ctx = ToolContext(repo_dir=repo, drive_root=data)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    for folder in folders:
        out = core._code_search(ctx, needle, path=folder, root="runtime_data")
        assert f"{ref['path']}:1:" in out, (folder, out)
    if os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() == 0:
        return  # the rest needs a folder this process cannot enter
    # A child whose result storage cannot be entered still answers with its loose files.
    (drive / "logs").mkdir()
    (drive / "logs" / "build.log").write_text(f"{needle} in a loose log\n", encoding="utf-8")
    (drive / "task_results").chmod(0)
    try:
        for folder in folders[:-1]:
            out = core._code_search(ctx, needle, path=folder, root="runtime_data")
            assert "logs/build.log:1:" in out and "TOOL_ERROR" not in out, (folder, out)
    finally:
        (drive / "task_results").chmod(0o755)


def test_retirement_vacuum_and_rollback_export(tmp_path):
    from ouroboros import task_source_views as tsv

    data = tmp_path / "data"
    tid = "task-retire"
    big_chunk = json.dumps({"pad": [("item", i) for i in range(6000)]}, separators=(",", ":")).encode("utf-8")
    ref = artifacts.store_actor_source_bytes(
        data, tid, category="context_checkpoints", source_id=f"owner-wait-{'a' * 32}", data=big_chunk, extension="json",
    )
    db_path = tss.container_path_for_task(data, tid)
    size_before = db_path.stat().st_size

    # Verify worked copy discovery inside sources.sqlite + _wait_attempt head reader.
    folder = artifacts.task_artifacts_dir(data, tid, create=False)
    assert ssr.holds_worked_copy(folder)
    assert len(ssr.worked_copies_in(folder)) == 1
    assert tsv.read_source_head(folder, ref["path"], 16) == big_chunk[:16]

    # The rollback export materializes the container's checkpoint cleanly.
    assert _export_task(data, tid) == 1
    loose = folder / ref["path"]
    assert loose.read_bytes() == big_chunk
    loose.unlink()

    # Logical retirement drops spans & orphan pieces and shrinks/retains retired_note_for.
    assert tss.retire_source(data, tid, ref["path"], reason="completed", note="archived_ok")
    assert tss.get_source_bytes(data, tid, ref["path"]) is None
    assert db_path.stat().st_size <= size_before

    # Retiring an 8 MiB incompressible final source reclaims pages (< 10% of pre-retire size).
    import os as _os
    incomp = _os.urandom(8 * 1024 * 1024)
    tid_v = "task-vacuum"
    ref_v = tss.put_source(data, tid_v, "source_handles/context_checkpoints/big.bin", incomp, category="context_checkpoints", source_id="big")
    db_v = tss.container_path_for_task(data, tid_v)
    size_v_before = db_v.stat().st_size
    assert size_v_before > 8 * 1024 * 1024
    assert tss.retire_source(data, tid_v, ref_v["path"], reason="completed", note="reclaim")
    assert db_v.stat().st_size < size_v_before // 10, f"expected shrinkage from {size_v_before}, got {db_v.stat().st_size}"


def test_retire_source_gives_every_freed_page_back_at_once(tmp_path):
    """One retire returns every page its pieces freed (no 4096-page cap, no ``vacuum_pending`` follow-up)."""
    data, tid = tmp_path / "data", "task-retire-all-pages"
    small = b'{"kept":1}\n'
    kept = tss.put_source(data, tid, "source_handles/context_checkpoints/kept.json", small,
                          category="context_checkpoints", source_id="kept")
    db = tss.container_path_for_task(data, tid)
    with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
        page_size = int(conn.execute("PRAGMA page_size").fetchone()[0])
    big = os.urandom(6144 * page_size)  # 24 MiB at 4 KiB pages: half again over the old 4096-page cap
    ref = tss.put_source(data, tid, "workspace_residual/big.bin", big, category="workspace_residual", source_id="big")
    size_before = db.stat().st_size
    assert size_before > len(big)
    assert tss.retire_source(data, tid, ref["path"], reason="completed", note="reclaim") is True
    with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
        assert int(conn.execute("PRAGMA freelist_count").fetchone()[0]) == 0
        assert conn.execute("SELECT 1 FROM meta WHERE key = 'vacuum_pending'").fetchone() is None
    assert db.stat().st_size < size_before - len(big) * 9 // 10, (size_before, db.stat().st_size)
    assert tss.get_source_bytes(data, tid, kept["path"]) == small
    assert tss.get_source_bytes(data, tid, ref["path"]) is None


def test_a_container_an_earlier_body_drained_or_half_drained_stays_readable(tmp_path):
    """An older body's drain moved container rows into packs and left the container behind: half-drained (rows
    still beside packed copies, ``vacuum_pending`` set) or emptied (every row drained, ``unlink_pending`` set). Every
    checkpoint still reads byte-exact through the readers' order (loose, container, packs) and lists once."""
    from ouroboros import task_source_views as tsv

    data = tmp_path / "data"

    def _store(tid, source_id):
        body = json.dumps({"checkpoint": source_id, "pad": "p," * 200}).encode("utf-8")
        ref = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id=source_id,
                                                 data=body, extension="json")
        return ref, body

    def _flag(tid, key):
        with contextlib.closing(sqlite3.connect(str(tss.container_path_for_task(data, tid)))) as conn:
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, '1')", (key,))
            conn.commit()

    # Half-drained: one checkpoint only packed, one packed and still a row, one only a row, one only loose.
    tid = "task-half-drained"
    only_pack, both = _store(tid, "only-pack"), _store(tid, "both")
    sidecar = legacy.pack_task(data, tid)
    assert sidecar is not None
    assert {m.get("path") for m in sidecar["members"]} == {only_pack[0]["path"], both[0]["path"]}
    assert tss.list_sources(data, tid) == [] and tss.container_path_for_task(data, tid).is_file()
    tss.put_source(data, tid, both[0]["path"], both[1], category=tss.CHECKPOINT_CATEGORY, source_id="both")
    only_row = _store(tid, "only-row")
    loose_body = b'{"checkpoint":"only-loose"}\n'
    loose_ref = artifacts.actor_source_reference(category="context_checkpoints", source_id="only-loose",
                                                 data=loose_body, extension="json")
    only_loose = (loose_ref, loose_body)
    loose_path = artifacts.task_artifacts_dir(data, tid, create=False) / only_loose[0]["path"]
    loose_path.parent.mkdir(parents=True, exist_ok=True)
    loose_path.write_bytes(loose_body)
    _flag(tid, "vacuum_pending")
    assert sorted(row["path"] for row in tss.list_sources(data, tid)) == sorted([both[0]["path"], only_row[0]["path"]])
    for ref, body in (only_pack, both, only_row, only_loose):
        assert evidence_packs.handle_bytes(data, tid, ref["path"]) == body, ref["path"]
        assert evidence_packs.handle_bytes(data, tid, ref["path"], anchor=data) == body, ref["path"]
        assert artifacts.read_actor_source_bytes(data, tid, ref) == body, ref["path"]
    virtual = sorted(Path(ref["path"]).name for ref, _b in (only_pack, both, only_row))
    assert evidence_packs.packed_handle_names(data, tid) == virtual
    folder = artifacts.task_artifacts_dir(data, tid, create=False) / "source_handles" / "context_checkpoints"
    assert tsv.virtual_entries_at(folder) == [(name, False) for name in virtual]

    # Emptied: every row drained into a pack, the empty container left behind with its unlink flag.
    tid_e = "task-drained-empty"
    drained = _store(tid_e, "drained")
    assert legacy.pack_task(data, tid_e) is not None
    db_e = tss.container_path_for_task(data, tid_e)
    _flag(tid_e, "unlink_pending")
    assert db_e.is_file() and tss.list_sources(data, tid_e) == []
    assert evidence_packs.handle_bytes(data, tid_e, drained[0]["path"]) == drained[1]
    assert evidence_packs.handle_bytes(data, tid_e, drained[0]["path"], anchor=data) == drained[1]
    assert artifacts.read_actor_source_bytes(data, tid_e, drained[0]) == drained[1]
    name_e = Path(drained[0]["path"]).name
    assert evidence_packs.packed_handle_names(data, tid_e) == [name_e]
    folder_e = artifacts.task_artifacts_dir(data, tid_e, create=False) / "source_handles" / "context_checkpoints"
    assert tsv.virtual_entries_at(folder_e) == [(name_e, False)]
    # A new write into the emptied container lands beside the packed copy and lists once with it.
    later = _store(tid_e, "later")
    assert tss.get_source_bytes(data, tid_e, later[0]["path"]) == later[1]
    assert evidence_packs.packed_handle_names(data, tid_e) == sorted([name_e, Path(later[0]["path"]).name])


def test_compact_context_writes_ordinary_memory_as_compact_json():
    # Verify compact_context uses compact JSON separators (no indent spaces around ordinary-memory output).
    src_line = Path(compact_context.__file__).read_text(encoding="utf-8")
    assert 'separators=(",", ":")' in src_line


def test_read_file_virtual_zero_extraction_on_container_and_xz(tmp_path, monkeypatch):
    from ouroboros.tools import core_file_tools

    data, repo = tmp_path / "data", tmp_path / "repo"
    repo.mkdir()
    tid = "task-read-virtual"
    payload = b'{"virtual_token": "NO_DISK_EXTRACT"}\n'
    ref = artifacts.store_actor_source_bytes(
        data, tid, category="context_checkpoints", source_id="cp-v", data=payload, extension="json",
    )
    art_dir = artifacts.task_artifacts_dir(data, tid, create=False)
    loose = art_dir / ref["path"]
    assert not loose.exists()
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id=tid)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))

    out_art = core_file_tools._read_file(ctx, path=ref["path"], root="artifact_store")
    assert "NO_DISK_EXTRACT" in out_art and not loose.exists()
    rel_runtime = f"task_results/artifacts/{tid}/{ref['path']}"
    out_rt = core_file_tools._read_file(ctx, path=rel_runtime, root="runtime_data")
    assert "NO_DISK_EXTRACT" in out_rt and not loose.exists()

    # Now the handle packed into .xz with its container row removed (as an earlier body's pass left it); _read_file
    # still avoids loose extraction.
    assert legacy.pack_task(data, tid) is not None
    assert evidence_packs.has_packed_handle(data, tid, ref["path"])
    assert tss.get_source_info(data, tid, ref["path"]) is None
    assert not loose.exists()
    assert "NO_DISK_EXTRACT" in core_file_tools._read_file(ctx, path=ref["path"], root="artifact_store")
    assert not loose.exists()


def test_packed_copy_answers_every_reader_while_the_container_is_contended(tmp_path, monkeypatch):
    from ouroboros import task_source_views as tsv
    from ouroboros.tools import core_file_tools

    data, repo, tid = tmp_path / "data", tmp_path / "repo", "task-contended"
    repo.mkdir()
    payload = b'{"packed_token": "XZ_ANSWERS"}\n'
    ref = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="cp-c", data=payload, extension="json")
    assert legacy.pack_task(data, tid) is not None
    assert tss.get_source_info(data, tid, ref["path"]) is None
    assert evidence_packs._locate(data, task_id=tid, rel_path=ref["path"]) is not None
    tss.put_source(data, tid, ref["path"], payload, category=tss.CHECKPOINT_CATEGORY, source_id="cp-c")
    art_dir = artifacts.task_artifacts_dir(data, tid, create=False)
    vpath = art_dir / ref["path"]

    with monkeypatch.context() as mp:  # only the payload read is contended: search still finds the packed copy
        mp.setattr(tss, "_read_snapshot_chunks", lambda *_a, **_k: (_ for _ in ()).throw(tss.ContainerLockBusy("busy")))
        matches, *_rest = tsv.search_virtual_sources(art_dir, "XZ_ANSWERS", regex=False)
        assert [m.path for m in matches] == [vpath]

    # The same coarse tick can be sampled after 110 or 120 ms. Only the latter used the full
    # search allowance. Early contention still lets the real packed copy answer.
    from types import SimpleNamespace

    for failure in ("open", "row"):
        for spent, expired in ((0.110, False), (0.012, False), (0.120, True)):
            elapsed, grants = 0.0, []

            def busy_read(*_a, **_kw):
                nonlocal elapsed
                elapsed = spent
                raise sqlite3.OperationalError("database is locked")

            def opening(*args, **kwargs):
                nonlocal elapsed
                if not grants:
                    grants.append(kwargs["timeout_sec"])
                    if failure == "row":
                        elapsed = 0.040 if spent > 0.040 else 0.0
                        return read(*args, **kwargs)
                    elapsed = spent
                raise tss.ContainerLockBusy("container held by a writer")

            with monkeypatch.context() as mp:
                read = tss._ro_conn
                mp.setattr(tss, "_ro_conn", opening)
                mp.setattr(tss, "_read_snapshot_chunks", busy_read)
                for module in (tsv, evidence_packs):
                    mp.setattr(module, "time", SimpleNamespace(monotonic=lambda: 10 + int(elapsed * 64) / 64,
                                                               perf_counter=lambda: 25 + elapsed))
                dropped = {}
                matches, _, _, hit, count = tsv.search_virtual_sources(
                    art_dir, "XZ_ANSWERS", regex=False, deadline=10.120, dropped=dropped)
                assert grants == [pytest.approx(0.120)] and elapsed == spent
                assert hit is expired and [m.path for m in matches] == ([] if expired else [vpath])
                assert count == dropped.get("read_error", 0) == (0 if expired else 1)

    def _busy(*_a, **_k):
        raise tss.ContainerLockBusy("container held by a writer")

    for name in ("get_source_info", "get_source_bytes", "list_sources", "_ro_conn"):
        monkeypatch.setattr(tss, name, _busy)
    assert evidence_packs.handle_bytes(data, tid, ref["path"]) == payload
    assert tsv.read_virtual_handle_bytes(vpath) == payload
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id=tid)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    assert "XZ_ANSWERS" in core_file_tools._read_file(ctx, path=ref["path"], root="artifact_store")
    assert evidence_packs.has_packed_handle(data, tid, ref["path"]) is True
    assert tsv.has_virtual_source(vpath) is True
    restored = evidence_packs.materialize_handle(data, tid, ref["path"])
    assert restored == vpath and restored.read_bytes() == payload
    restored.unlink()

    absent = "source_handles/context_checkpoints/absent-" + "0" * 64 + ".json"
    with pytest.raises(evidence_packs.EvidenceUnavailable):
        evidence_packs.has_packed_handle(data, tid, absent)
    with pytest.raises(evidence_packs.EvidenceUnavailable):
        evidence_packs.materialize_handle(data, tid, absent)
    with pytest.raises(evidence_packs.EvidenceUnavailable):
        tsv.read_virtual_handle_bytes(art_dir / absent)
    with pytest.raises(evidence_packs.EvidenceUnavailable):
        tsv.virtual_entries_at(art_dir / "source_handles" / "context_checkpoints")
    with contextlib.suppress(FileNotFoundError):
        (art_dir / "source_handles" / "context_checkpoints").rmdir()  # an emptied loose folder the packer may leave
    with pytest.raises(core_file_tools._ListingFailure, match="unavailable"):
        core_file_tools._list_dir(art_dir, "source_handles/context_checkpoints")
    (art_dir / "loose_note.txt").write_text("loose", encoding="utf-8")
    listed = core_file_tools._list_dir(art_dir, ".")
    assert "loose_note.txt" in listed and listed[-1].startswith("...(source container entries unavailable")


def test_anchored_read_reads_the_container_in_place(tmp_path, monkeypatch):
    import errno
    import os
    import tempfile

    from ouroboros import store, task_source_views as tsv

    data, tid = tmp_path / "data", "task-anchored"
    small = b'{"row":"three"}\n'
    ref = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="cp-a", data=small, extension="json")
    tss.put_source(data, tid, "workspace_residual/big.bin", os.urandom(3 << 20), category="workspace_residual", source_id="big")

    def _enospc(*_a, **_k):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as mp:  # a full temp volume does not matter: nothing is copied
        for name in ("TemporaryDirectory", "mkstemp", "mkdtemp", "NamedTemporaryFile"):
            mp.setattr(tempfile, name, _enospc)
        assert evidence_packs.handle_bytes(data, tid, ref["path"], anchor=data) == small
        assert evidence_packs.handle_info(data, tid, ref["path"], anchor=data)["sha256"] == ref["sha256"]
    writer = sqlite3.connect(str(tss.container_path_for_task(data, tid)), isolation_level=None)
    try:  # a writer holding its transaction (and the rollback journal) does not turn the read into "busy"
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('probe', '1')")
        assert evidence_packs.handle_bytes(data, tid, ref["path"], anchor=data) == small
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    outside = tmp_path / "other_anchor"
    outside.mkdir()
    with pytest.raises(PermissionError, match="escapes"):
        tsv.confined_container_handle(outside, data, tid, ref["path"])

    if os.name != "nt" and os.geteuid() != 0:  # a read-only directory on a lock-less volume is read in place too
        sh_dir = tss.container_path_for_task(data, tid).parent
        monkeypatch.setattr(evidence_packs, "index_tier", lambda _r: store.TIER_NAME)
        sh_dir.chmod(0o555)
        try:
            assert tsv.confined_container_handle(data, data, tid, ref["path"]) == small
            assert _sidecars(tss.container_path_for_task(data, tid)) == []
        finally:
            sh_dir.chmod(0o755)


def test_corrupt_shared_chunk_repair_and_streaming_memory(tmp_path):
    import hashlib
    import tracemalloc

    data, tid = tmp_path / "data", "task-repair"
    shared = b"SHARED_HEADER," * 12000  # > MAX_CHUNK_BYTES so seq=0 is pure shared chunk
    body_a = shared + b"TAIL_A," * 200
    body_b = shared + b"TAIL_B," * 200
    tss.put_source(data, tid, "source_handles/context_checkpoints/a.bin", body_a, category="context_checkpoints", source_id="a")
    tss.put_source(data, tid, "source_handles/context_checkpoints/b.bin", body_b, category="context_checkpoints", source_id="b")

    db_path = tss.container_path_for_task(data, tid)
    with sqlite3.connect(str(db_path)) as conn:
        sha_a = conn.execute("SELECT piece_sha FROM span WHERE rel_path = 'source_handles/context_checkpoints/a.bin' AND seq = 0").fetchone()[0]
        sha_b = conn.execute("SELECT piece_sha FROM span WHERE rel_path = 'source_handles/context_checkpoints/b.bin' AND seq = 0").fetchone()[0]
        assert sha_a == sha_b
        conn.execute("UPDATE piece SET payload = X'DEADBEEF' WHERE sha256 = ?", (sha_a,))
        conn.commit()
    with pytest.raises(ValueError):
        tss.get_source_bytes(data, tid, "source_handles/context_checkpoints/a.bin")

    # A duplicate write reuses the row without reading any piece back; reads still catch the damaged shared piece.
    decompressed: list = []
    real_decompress = tss._decompress_piece
    tss._decompress_piece, saved = (lambda *a, **k: (decompressed.append(1), real_decompress(*a, **k))[1]), tss._decompress_piece
    try:
        tss.put_source(data, tid, "source_handles/context_checkpoints/a.bin", body_a, category="context_checkpoints", source_id="a")
        tss.put_source(data, tid, "source_handles/context_checkpoints/c.bin", shared + b"TAIL_C," * 200, category="context_checkpoints", source_id="c")
    finally:
        tss._decompress_piece = saved
    assert decompressed == []
    for name in ("a.bin", "b.bin", "c.bin"):
        with pytest.raises(ValueError, match="piece failed sha256"):
            tss.get_source_bytes(data, tid, f"source_handles/context_checkpoints/{name}")

    # Streaming first chunk of ~2.5 MiB incompressible source allocates far below whole payload size.
    rng_bytes = b"".join(hashlib.sha256(i.to_bytes(4, "big")).digest() for i in range(80000))  # ~2.56 MB
    tss.put_source(data, tid, "workspace_residual/big.bin", rng_bytes, category="workspace_residual", source_id="big")
    tracemalloc.start()
    try:
        it = tss.iter_source_chunks(data, tid, "workspace_residual/big.bin")
        first_chunk = next(it)
        _cur, peak = tracemalloc.get_traced_memory()
        it.close()
    finally:
        tracemalloc.stop()
    assert len(first_chunk) > 0 and peak < 1_000_000


def test_partial_containers_concurrent_confined_reads_and_reserved_copy(tmp_path, monkeypatch):
    import threading
    from ouroboros import store_switch

    data, repo = tmp_path / "data", tmp_path / "repo"
    repo.mkdir()
    z_db = tss.container_path_for_task(data, "t-zero")
    z_db.parent.mkdir(parents=True)
    z_db.write_bytes(b"")
    a_db = tss.container_path_for_task(data, "t-app")
    a_db.parent.mkdir(parents=True)
    with contextlib.closing(sqlite3.connect(str(a_db))) as c:
        c.execute(f"PRAGMA application_id = {tss._CONTAINER_APP_ID}")
        c.commit()

    # Global retirement hold & rollback must never crash on 0-byte or app-id-only containers.
    assert ssr.holds_worked_copy(data / "task_results" / "artifacts" / "t-zero") is False
    assert ssr.holds_worked_copy(data / "task_results" / "artifacts" / "t-app") is True
    # 0-byte container reads as absent, repairs cleanly on checkpoint write, and never blocks store_switch or custody.
    assert tss.get_source_info(data, "t-zero", "source_handles/context_checkpoints/c.json") is None
    assert tss.list_sources(data, "t-zero") == []
    from ouroboros import task_custody
    z_drive = data / "task_drives" / "t-zdrv"
    (tss.container_path_for_task(z_drive, "t-zdrv").parent).mkdir(parents=True)
    tss.container_path_for_task(z_drive, "t-zdrv").write_bytes(b"")
    (z_drive / "task_results").mkdir(parents=True, exist_ok=True)
    (data / "task_results").mkdir(parents=True, exist_ok=True)
    from ouroboros.task_results import write_task_result
    write_task_result(data, "t-zdrv", "cancelled", result="done", child_drive_root=str(z_drive))
    write_task_result(z_drive, "t-zdrv", "cancelled", result="done")
    assert task_custody.settle_child_drive(data, "t-zdrv", z_drive, live=lambda _t: False)["status"] == "removed"
    monkeypatch.setattr(store_switch, "switch_needs", lambda *_a: {"facts": False, "money": False, "handles": False, "threads": False, "dialogue": False})
    monkeypatch.setattr(store_switch, "lacks_wake_chain_reader", lambda *_a: False)
    monkeypatch.setattr(store_switch, "lacks_bindings_reader", lambda *_a: False)
    monkeypatch.setattr(store_switch, "target_file_bytes", lambda *_a: None)  # a target without containers
    # An app-id-only corrupt container is skipped and recorded (left on disk), the switch proceeds; a 0-byte container
    # alone succeeds and later accepts writes.
    res_sw = store_switch.switch_or_reset(data, repo, target_sha="0" * 40, target_ref="HEAD", reason="t", door="ui_rollback", reset=lambda: (True, "ok"))
    assert res_sw[0] is True and a_db.exists()
    a_db.unlink()
    res_zero_sw = store_switch.switch_or_reset(data, repo, target_sha="0" * 40, target_ref="HEAD", reason="t", door="ui_rollback", reset=lambda: (True, "ok"))
    assert res_zero_sw[0] is True
    z_ref = artifacts.store_actor_source_bytes(data, "t-zero", category="context_checkpoints", source_id="z1", data=b'{"zero":1}', extension="json")
    assert tss.get_source_bytes(data, "t-zero", z_ref["path"]) == b'{"zero":1}'

    # Pre-upgrade user-named sources.sqlite stays listed/readable alongside source_handles/sources.sqlite & rollback.
    src_user = tmp_path / "sources.sqlite"
    src_user.write_bytes(b"SQLite format 3\0user")
    ctx_user = ToolContext(repo_dir=repo, drive_root=data, task_id="t-copy")
    rec = artifacts.copy_file_to_task_artifacts(ctx_user, src_user)
    assert rec is not None and Path(rec["path"]).name == "sources.sqlite"
    assert artifacts.artifact_store_path_block_reason(Path("source_handles/sources.sqlite")) != ""
    legacy_user = artifacts.task_artifacts_dir(data, "t-legacy-u") / "sources.sqlite"
    legacy_user.write_bytes(b"SQLite format 3\0legacy_user_db")
    listed_u = artifacts.collect_task_artifact_records(data, "t-legacy-u")
    assert any(r["name"] == "sources.sqlite" for r in listed_u)
    ctx_u = ToolContext(repo_dir=repo, drive_root=data, task_id="t-legacy-u")
    from ouroboros.tools.registry import ToolRegistry
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    reg_u = ToolRegistry(repo_dir=repo, drive_root=data)
    reg_u._ctx = ctx_u
    assert "legacy_user_db" in reg_u.execute("read_file", {"root": "artifact_store", "path": "sources.sqlite"})
    u_ref = artifacts.store_actor_source_bytes(data, "t-legacy-u", category="context_checkpoints", source_id="u1", data=b'{"u":1}', extension="json")
    assert tss.get_source_bytes(data, "t-legacy-u", u_ref["path"]) == b'{"u":1}'
    assert legacy_user.read_bytes() == b"SQLite format 3\0legacy_user_db"

    # Concurrent confined reads vs writer loop never leak raw sqlite3.Error.
    tid_r = "t-race"
    rel = "source_handles/context_checkpoints/race.json"
    tss.put_source(data, tid_r, rel, b'{"r":0}', category="context_checkpoints", source_id="r0")
    errors = []

    def writer():
        try:
            for i in range(15):
                tss.put_source(data, tid_r, rel, f'{{"r":{i}}}'.encode("utf-8"), category="context_checkpoints", source_id="r0")
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=writer)
    t.start()
    try:
        for _ in range(25):
            try:
                val = evidence_packs.handle_bytes(data, tid_r, rel, anchor=data)
                assert val is None or val.startswith(b'{"r":')
            except (evidence_packs.EvidenceUnavailable, evidence_packs.EvidenceCorrupt):
                pass
    finally:
        t.join(timeout=10)
    assert not errors


def test_registry_virtual_read_search_and_corrupt_xz_repair(tmp_path, monkeypatch):
    import os
    from ouroboros import store, task_source_export as tse, task_source_views as tsv
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.utils import utc_now_iso

    data, repo = tmp_path / "data", tmp_path / "repo"
    repo.mkdir()
    tid = "task-reg-v"
    payload = b'{"registry_token": "REG_ZERO_EXTRACT"}\n'
    ref = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="reg1", data=payload, extension="json")
    with store.open_store(data, write=True) as txn:
        txn.store_task({"task_id": tid, "status": "completed", "_schema_version": 1, "updated_at": utc_now_iso()})
    loose = artifacts.task_artifacts_dir(data, tid, create=False) / ref["path"]
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id=tid)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    reg = ToolRegistry(repo_dir=repo, drive_root=data)
    reg._ctx = ctx

    # 1. Registry-dispatched read_file + search_code on container-only and xz-only handles NEVER extract loose files.
    out_r = reg.execute("read_file", {"root": "artifact_store", "path": ref["path"]})
    out_s = reg.execute("search_code", {"root": "artifact_store", "path": ref["path"], "query": "REG_ZERO_EXTRACT"})
    assert "REG_ZERO_EXTRACT" in out_r and "REG_ZERO_EXTRACT" in out_s and not loose.exists()

    assert legacy.pack_task(data, tid) is not None
    assert tss.list_sources(data, tid) == []  # the container row went into the pack
    out_r_xz = reg.execute("read_file", {"root": "artifact_store", "path": ref["path"]})
    out_s_xz = reg.execute("search_code", {"root": "artifact_store", "path": ref["path"], "query": "REG_ZERO_EXTRACT"})
    assert "REG_ZERO_EXTRACT" in out_r_xz and "REG_ZERO_EXTRACT" in out_s_xz and not loose.exists()

    # 2. store_checkpoint_if_absent repairs corrupt .xz member when .members.json exists without container row.
    xz_file = evidence_packs.packs_dir(data) / evidence_packs.pack_name(tid, 1)
    assert xz_file.is_file()
    orig_xz = xz_file.read_bytes()
    xz_file.write_bytes(b"corrupt_xz")
    tsv.store_checkpoint_if_absent(data, tid, ref["path"], payload, source_id="reg1", fence=lambda: None)
    assert tss.get_source_bytes(data, tid, ref["path"]) == payload
    xz_file.write_bytes(orig_xz)

    # 4. strict _iter_task_containers yields a task folder it cannot enter (its caller skips and records it);
    #    the non-strict walk passes over it.
    if os.name != "nt" and os.geteuid() != 0:
        sh_p = artifacts.task_artifacts_dir(data, "t-perm") / "source_handles"
        sh_p.mkdir(parents=True)
        sh_p.chmod(0o000)
        try:
            assert "t-perm" in [tid for _r, tid, _p in tse._iter_task_containers((data,), strict=True)]
            assert "t-perm" not in [tid for _r, tid, _p in tse._iter_task_containers((data,))]
        finally:
            sh_p.chmod(0o755)


def test_fences_locks_repairs_and_piece_classification(tmp_path, monkeypatch):
    import sqlite3, threading, time
    from ouroboros import delegate_output, observability, task_custody, task_finalization, task_source_export as tse, task_source_views as tsv
    from ouroboros.utils import write_bytes_atomic

    data = tmp_path / "data"

    # 1. Fence closing after lock wait or after row 1 of merge raises PublicationClosed and stores nothing.
    child = data / "task_drives" / "child-fence"
    tid_f = "task-fence"
    r1 = artifacts.store_actor_source_bytes(child, tid_f, category="context_checkpoints", source_id="f1", data=b"one", extension="txt")
    r2 = artifacts.store_actor_source_bytes(child, tid_f, category="context_checkpoints", source_id="f2", data=b"two", extension="txt")
    wait_closed = [False]
    real_cl = tss._container_lock

    @contextlib.contextmanager
    def close_during_lock(db_path, **kwargs):
        with real_cl(db_path, **kwargs):
            wait_closed[0] = True
            yield

    with monkeypatch.context() as mp, task_custody.publication_fence(lambda: wait_closed[0]):
        mp.setattr(tss, "_container_lock", close_during_lock)
        with pytest.raises(task_custody.PublicationClosed):
            tss.put_source(data, "task-wait-fence", "source_handles/context_checkpoints/w.txt", b"w", category="context_checkpoints", source_id="w")
    assert tss.get_source_bytes(data, "task-wait-fence", "source_handles/context_checkpoints/w.txt") is None

    with task_custody.publication_fence(lambda: tss.get_source_bytes(data, tid_f, r1["path"]) is not None):
        with pytest.raises(task_custody.PublicationClosed):
            tse.merge_child_container(data, child, tid_f)
    assert tss.get_source_bytes(data, tid_f, r1["path"]) == b"one"
    assert tss.get_source_bytes(data, tid_f, r2["path"]) is None

    # 2. Child writer vs settlement holding task_custody_lock never deadlocks on lock order.
    child_l = data / "task_drives" / "child-lock"
    tid_l = "task-lock-order"
    artifacts.store_actor_source_bytes(child_l, tid_l, category="context_checkpoints", source_id="init", data=b"seed", extension="txt")
    entered, w_err = threading.Event(), []

    def child_writer():
        try:
            assert entered.wait(5)
            artifacts.store_actor_source_bytes(child_l, tid_l, category="context_checkpoints", source_id="w2", data=b"from-writer", extension="txt")
        except BaseException as exc:
            w_err.append(exc)

    th = threading.Thread(target=child_writer)
    with task_custody.task_custody_lock(data, tid_l):
        th.start()
        entered.set()
        time.sleep(0.05)  # writer waits on task_custody_lock first, NOT _db_lock
        assert tse.merge_child_container(data, child_l, tid_l) == 1
    th.join(timeout=5)
    assert not th.is_alive()
    assert not w_err

    # 3. loose=True writes physical loose file even when bytes already exist in container.
    existing = b"already-in-sqlite"
    r_ex = artifacts.store_actor_source_bytes(data, "task-loose", category="context_checkpoints", source_id="pe", data=existing, extension="txt")
    loose_p = artifacts.task_artifacts_dir(data, "task-loose") / r_ex["path"]
    assert not loose_p.exists()
    r_loose = artifacts.store_actor_source_bytes(data, "task-loose", category="context_checkpoints", source_id="pe", data=existing, extension="txt", loose=True)
    assert loose_p.is_file() and loose_p.read_bytes() == existing and r_loose == r_ex

    # 4. Damaged legacy loose checkpoint is repaired into container from incoming bytes; a container SQLite calls
    #    damaged takes no row, and the write lands as the loose file at its address instead.
    tid_rep = "task-rep-loose"
    good = b"known-good-repair-bytes"
    ref_rep = artifacts.actor_source_reference(category="context_checkpoints", source_id="rep", data=good, extension="json")
    bad_loose = artifacts.task_artifacts_dir(data, tid_rep) / ref_rep["path"]
    write_bytes_atomic(bad_loose, b"corrupt-legacy-loose")
    tsv.store_checkpoint_if_absent(data, tid_rep, ref_rep["path"], good, source_id="rep", fence=lambda: None)
    assert tss.get_source_bytes(data, tid_rep, ref_rep["path"]) == good
    bad_db = tss.container_path_for_task(data, "task-corrupt-db")
    bad_db.parent.mkdir(parents=True, exist_ok=True)
    bad_db.write_bytes(b"not a valid sqlite database at all")
    tsv.store_checkpoint_if_absent(data, "task-corrupt-db", ref_rep["path"], good, source_id="rep", fence=lambda: None)
    assert (artifacts.task_artifacts_dir(data, "task-corrupt-db") / ref_rep["path"]).read_bytes() == good
    assert bad_db.read_bytes() == b"not a valid sqlite database at all"

    # 5. Real piece damage (bit flip, bad codec, missing piece) -> source_identity_mismatch / digest_mismatch.
    for idx_p, sql_stmt in enumerate((
        "UPDATE piece SET payload = X'DEADBEEF'",
        "UPDATE piece SET codec = 'bogus'",
        "DELETE FROM piece",
    )):
        tid_p = f"task-piece-dmg-{idx_p}"
        r_p = artifacts.store_actor_source_bytes(data, tid_p, category="context_checkpoints", source_id="dmg", data=b"piece-integrity-body", extension="txt")
        conn = sqlite3.connect(tss.container_path_for_task(data, tid_p), isolation_level=None)
        conn.execute(sql_stmt)
        conn.close()
        res_obs = {"task_id": tid_p, "completion_observations": {"source_ref": r_p}}
        assert task_finalization.completion_source_projection(data, tid_p, res_obs)["reason"] == "source_identity_mismatch"
        del_res = {"delegate_terminal_reconciliation": {"terminal_runs": [{"run_id": "r1", "staged_output": {**r_p, "task_id": tid_p, "complete": True}}]}}
        assert delegate_output.delegated_output_source_projection(data, del_res, r_p["sha256"])["reason"] == "source_identity_mismatch"
        with pytest.raises(ValueError) as exc_info:
            artifacts.read_actor_source_bytes(data, tid_p, r_p)
        assert observability._task_source_failure_reason(exc_info.value) == "digest_mismatch"


def test_fencing_loose_repair_and_confinement(tmp_path, monkeypatch):
    """Pre-mkdir fence, loose repair, zero-decomp verify, and confined export."""
    import hashlib, os as _os
    from ouroboros import evidence_packs, task_custody, task_source_export as tse, task_source_views as tsv

    data = tmp_path / "data"

    # 1. Closed publication fence before _connect(create=True) prevents mkdir / container creation.
    tid_mk = "task-fence-mkdir"
    db_mk = tss.container_path_for_task(data, tid_mk)
    with task_custody.publication_fence(lambda: True):
        with pytest.raises(task_custody.PublicationClosed):
            tss.put_source(data, tid_mk, "source_handles/context_checkpoints/m.txt", b"m", category="context_checkpoints", source_id="m")
    assert not db_mk.parent.exists()

    # 3. store_checkpoint_if_absent writes the good bytes to the container beside a corrupt legacy loose file.
    tid_lr = "task-loose-repair"
    rel_lr = "source_handles/context_checkpoints/owner-wait-lr.json"
    loose_lr = evidence_packs._handle_path(data, tid_lr, rel_lr)
    loose_lr.parent.mkdir(parents=True, exist_ok=True)
    loose_lr.write_bytes(b'{"corrupt": ')
    good_lr = b'{"repaired": true}\n'
    tsv.store_checkpoint_if_absent(data, tid_lr, rel_lr, good_lr, source_id="lr", fence=lambda: None)
    assert tss.get_source_bytes(data, tid_lr, rel_lr) == good_lr

    # 4. verify_virtual_retained_handle validates sha256 without decompressing piece payloads.
    digest_lr = hashlib.sha256(good_lr).hexdigest()
    target_lr = artifacts.task_artifacts_dir(data, tid_lr, create=False) / rel_lr
    decomp = []
    real_decomp = tss._decompress_piece
    with monkeypatch.context() as mp:
        mp.setattr(tss, "_decompress_piece", lambda *a, **kw: decomp.append(1) or real_decomp(*a, **kw))
        assert tsv.verify_virtual_retained_handle(data, tid_lr, rel_lr, digest_lr, target_lr) == target_lr
    assert decomp == []
    with pytest.raises(ValueError, match="sha256"):
        tsv.verify_virtual_retained_handle(data, tid_lr, rel_lr, "0" * 64, target_lr)

    # A damaged loose copy is not removed on write.
    assert loose_lr.read_bytes() == b'{"corrupt": '
    loose_lr.unlink()

    # 5. Residual rows are outside the rollback export: a linked residual folder receives nothing.
    if hasattr(_os, "symlink"):
        tid_sym = "task-export-sym"
        tss.put_source(data, tid_sym, "workspace_residual/sub/file.txt", b"safe", category="workspace_residual", source_id="s")
        outside = tmp_path / "outside"
        outside.mkdir()
        task_dir = artifacts.task_artifacts_dir(data, tid_sym, create=True)
        (task_dir / "workspace_residual").mkdir(parents=True, exist_ok=True)
        (task_dir / "workspace_residual" / "sub").symlink_to(outside)
        report = {"packs": 0, "handles": 0, "bytes": 0}
        tse.export_for_older_body(data, tse.BEFORE_CONTAINERS, report)
        assert tid_sym not in [item["task_id"] for item in report.get("skipped_containers", [])]
        assert list(outside.iterdir()) == []

    # 6. A corrupt loose copy beside a verified container row: the write reuses the row and reads answer from it.
    tid_retry = "task-repair-retry"
    good_retry = b'{"ok": "repaired"}\n'
    sha_retry = hashlib.sha256(good_retry).hexdigest()
    rel_retry = f"source_handles/context_checkpoints/owner-wait-{sha_retry}.json"
    tss.put_source(data, tid_retry, rel_retry, good_retry, category="context_checkpoints", source_id="retry")
    corrupt_loose = evidence_packs._handle_path(data, tid_retry, rel_retry)
    corrupt_loose.parent.mkdir(parents=True, exist_ok=True)
    corrupt_loose.write_bytes(b'{"corrupt_interrupted": ')
    stored_at = tss.get_source_info(data, tid_retry, rel_retry)["stored_at"]
    tsv.store_checkpoint_if_absent(data, tid_retry, rel_retry, good_retry, source_id="retry", fence=lambda: None)
    assert tss.get_source_info(data, tid_retry, rel_retry)["stored_at"] == stored_at  # reused, not rewritten
    assert evidence_packs.handle_bytes(data, tid_retry, rel_retry) == good_retry


def test_container_export_merge_and_views_edge_cases(tmp_path: Path, monkeypatch):
    import os as _os, sqlite3, threading
    from ouroboros import evidence_packs, task_source_export as tse, task_source_store as tss, task_source_views as tsv

    data = tmp_path / "data"

    # 1. Dual-corrupt (corrupt container row + corrupt loose checkpoint): the write replaces the container row.
    tid_dual = "task-dual-corrupt"
    rel_dual = "source_handles/context_checkpoints/owner-wait-dual.json"
    good_dual = b'{"dual": "healed"}\n'
    tss.put_source(data, tid_dual, rel_dual, b"stale", category="context_checkpoints", source_id="dual-bad")
    db_dual = tss.container_path_for_task(data, tid_dual)
    with sqlite3.connect(db_dual) as conn:
        conn.execute("UPDATE piece SET payload = X'DEADBEEF'")
        conn.commit()
    loose_dual = evidence_packs._handle_path(data, tid_dual, rel_dual)
    loose_dual.parent.mkdir(parents=True, exist_ok=True)
    loose_dual.write_bytes(b'{"corrupt_loose": ')
    tsv.store_checkpoint_if_absent(data, tid_dual, rel_dual, good_dual, source_id="dual-fix", fence=lambda: None)
    assert tss.get_source_bytes(data, tid_dual, rel_dual) == good_dual

    # 3. A symlinked task_results is followed and refuses nothing (its target here holds no container).
    if hasattr(_os, "symlink"):
        sym_root = tmp_path / "sym_tr_root"
        sym_root.mkdir()
        target_tr = tmp_path / "outside_tr"
        target_tr.mkdir()
        (sym_root / "task_results").symlink_to(target_tr)
        assert list(tse._iter_task_containers([sym_root], strict=True)) == []
        sym_report = {"packs": 0, "handles": 0, "bytes": 0}
        tse.export_for_older_body(sym_root, tse.BEFORE_CONTAINERS, sym_report)
        assert sym_report == {"packs": 0, "handles": 0, "bytes": 0}

    # 4. _container_lock enforces bounded timeout across competing threads via ContainerLockBusy.
    tid_lock = "task-lock-busy"
    tss.put_source(data, tid_lock, "workspace_residual/x.txt", b"x", category="workspace_residual", source_id="lk")
    db_lock = tss.container_path_for_task(data, tid_lock)
    entered, release = threading.Event(), threading.Event()
    errors: list[Exception] = []

    def _holder():
        with tss._container_lock(db_lock, timeout_sec=5.0):
            entered.set()
            release.wait(timeout=5.0)

    def _contender():
        entered.wait(timeout=5.0)
        try:
            with tss._container_lock(db_lock, timeout_sec=0.05):
                pass
        except Exception as exc:
            errors.append(exc)

    t1, t2 = threading.Thread(target=_holder), threading.Thread(target=_contender)
    t1.start()
    t2.start()
    t2.join(timeout=2.0)
    release.set()
    t1.join(timeout=2.0)
    assert len(errors) == 1 and isinstance(errors[0], tss.ContainerLockBusy)


def test_several_sources_land_in_one_transaction_and_an_identical_row_is_reused(tmp_path, monkeypatch):
    import hashlib

    from ouroboros import store

    data, tid = tmp_path / "data", "task-batch"
    tss.put_source(data, tid, "delegated_runs/r1/after-0", b"one", category="delegated_capture", source_id="r1")
    rows = [{"path": f"delegated_runs/r2/after-{index}", "data": f"two-{index}".encode(),
             "category": "delegated_capture", "source_id": "r2"} for index in range(3)]
    rows.append({"path": "delegated_runs/r1/after-0", "data": b"one", "category": "delegated_capture",
                 "source_id": "r1"})
    opens: list = []
    real_connect = store.counted_connect
    with monkeypatch.context() as mp:
        mp.setattr(store, "counted_connect", lambda *a, **k: (opens.append(a[1]), real_connect(*a, **k))[1])
        out = tss.put_sources(data, tid, rows)
    assert len(opens) == 1
    assert [row["stored_delta"] > 0 for row in out] == [True, True, True, False]  # the identical row is reused
    assert [tss.get_source_bytes(data, tid, row["path"]) for row in rows] == [row["data"] for row in rows]

    calls: list = []
    real_store = tss._store_chunk_iter

    def second_fails(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("the second source fails")
        return real_store(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(tss, "_store_chunk_iter", second_fails)
        with pytest.raises(ValueError, match="second source"):
            tss.put_sources(data, tid, [{**rows[0], "path": f"delegated_runs/r3/after-{index}"} for index in range(2)])
    assert tss.get_source_info(data, tid, "delegated_runs/r3/after-0") is None  # one transaction: none of them landed

    count = len(tss.list_sources(data, tid))
    held = tss.reuse_source_by_sha(data, tid, "delegated_runs/r4/before-0", hashlib.sha256(b"one").hexdigest(), 3,
                                   category="delegated_capture", source_id="r4")
    assert held["reused_from"] == "delegated_runs/r1/after-0" and held["stored_delta"] == 0, held
    assert tss.get_source_bytes(data, tid, "delegated_runs/r4/before-0") == b"one"
    assert len(tss.list_sources(data, tid)) == count + 1
    assert tss.reuse_source_by_sha(data, tid, "delegated_runs/r4/before-1", hashlib.sha256(b"new").hexdigest(), 3,
                                   category="delegated_capture", source_id="r4") is None
    assert tss.get_source_info(data, tid, "delegated_runs/r4/before-1") is None
    assert tss.reuse_source_by_sha(data, "task-none", "delegated_runs/r/after-0", hashlib.sha256(b"one").hexdigest(),
                                   3, category="delegated_capture", source_id="r") is None
    assert not tss.container_path_for_task(data, "task-none").parent.exists()


def test_a_tasks_private_call_container_stores_and_reads_outside_every_public_view(tmp_path):
    import hashlib

    from ouroboros import task_source_views as tsv

    data, tid = tmp_path / "data", "task-calls"
    calls_dir = data / "observability" / "calls" / tid
    calls_dir.mkdir(parents=True)
    (calls_dir / "c1.json").write_text("{}", encoding="utf-8")
    calls_before = (sorted(path.name for path in calls_dir.iterdir()), calls_dir.stat().st_mtime_ns)
    call_db = tss.call_container_path(data, tid)
    assert call_db.is_relative_to(data / "observability") and not call_db.is_relative_to(calls_dir)
    assert not call_db.is_relative_to(data / "task_results")
    body = b'{"response":"private needle"}'
    rel = "calls/c1/response.json"
    tss.put_source(data, tid, rel, body, category=tss.OBSERVABILITY_BLOB_CATEGORY, source_id="c1",
                   container_path=call_db)
    request = {"path": "calls/c1/request.json", "data": b'{"request":1}', "category": tss.OBSERVABILITY_BLOB_CATEGORY,
               "source_id": "c1"}
    tss.put_sources(data, tid, [request], container_path=call_db)
    assert tss.get_source_bytes(data, tid, rel, container_path=call_db) == body
    assert [row["path"] for row in tss.list_sources(data, tid, container_path=call_db)] == [
        "calls/c1/request.json", rel]
    assert tss.verify_source_sha256(data, tid, rel, hashlib.sha256(body).hexdigest(), len(body), container_path=call_db)
    assert (sorted(path.name for path in calls_dir.iterdir()), calls_dir.stat().st_mtime_ns) == calls_before

    task_dir = data / "task_results" / "artifacts" / tid
    tss.put_source(data, tid, "source_handles/context_checkpoints/a.json", b'{"public":1}',
                   category=tss.CHECKPOINT_CATEGORY, source_id="a")
    assert tsv.read_virtual_handle_bytes(task_dir / rel) is None
    assert tsv.virtual_entries_at(task_dir) == [("source_handles", True)]
    for root in (data, task_dir):
        matches, *_rest = tsv.search_container_sources(root, "private needle", regex=False)
        assert matches == [], matches


def _damage_span_index(db_path):
    """Garbage over the root page of the span index: rows still read by their keys; a new span cannot be inserted."""
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        root_page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name = 'idx_span_piece'").fetchone()[0]
    with open(db_path, "r+b") as handle:
        handle.seek((root_page - 1) * page_size)
        handle.write(b"\xa5" * page_size)


def test_a_damaged_container_does_not_block_new_checkpoints_and_its_readable_rows_keep_reading(tmp_path, monkeypatch,
                                                                                             caplog):
    import hashlib
    import logging

    data, tid = tmp_path / "data", "task-damaged"
    old = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id="old",
                                             data=b'{"fully readable before":1}', extension="json")
    db_path = tss.container_path_for_task(data, tid)
    _damage_span_index(db_path)
    damaged = db_path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError, match="malformed"):  # the damage SQLite reports on a new span
        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            conn.execute("INSERT INTO span(rel_path, seq, piece_sha) VALUES ('x', 0, 'y')")
    caplog.set_level(logging.WARNING, logger="ouroboros.task_source_store")
    news = [b'{"new value":%d}' % index for index in range(2)]
    refs = [artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints", source_id=f"new{index}",
                                               data=raw, extension="json") for index, raw in enumerate(news)]
    assert [artifacts.read_actor_source_bytes(data, tid, ref) for ref in refs] == news
    assert (artifacts.task_artifact_dir_path(data, tid, create=False) / refs[0]["path"]).read_bytes() == news[0]
    assert tss.verify_source_sha256(data, tid, refs[0]["path"], hashlib.sha256(news[0]).hexdigest(), len(news[0]))
    assert tss.get_source_bytes(data, tid, old["path"]) == b'{"fully readable before":1}'
    assert db_path.read_bytes() == damaged
    assert len([r for r in caplog.records if "damaged" in r.getMessage()]) == 1  # once per container per process

    def full(*_args, **_kwargs):
        raise sqlite3.OperationalError("database or disk is full")

    with monkeypatch.context() as mp:  # a full disk is not damage: it raises as before
        mp.setattr(tss, "_store_chunk_iter", full)
        with pytest.raises(sqlite3.OperationalError, match="full"):
            tss.put_source(data, tid, "source_handles/context_checkpoints/full.json", b"{}",
                           category="context_checkpoints", source_id="full")
    task_dir = artifacts.task_artifact_dir_path(data, tid, create=False)
    assert not (task_dir / "source_handles/context_checkpoints/full.json").exists()

    child, child_tid = data / "task_drives" / "child-damaged", "child-damaged"  # in a child drive the write fails
    tss.put_source(child, child_tid, "source_handles/context_checkpoints/a.json", b'{"a":1}',
                   category="context_checkpoints", source_id="a")
    _damage_span_index(tss.container_path_for_task(child, child_tid))
    with pytest.raises(sqlite3.DatabaseError, match="malformed"):
        tss.put_source(child, child_tid, "source_handles/context_checkpoints/b.json", b'{"b":1}',
                       category="context_checkpoints", source_id="b")


def test_the_container_family_is_reserved_under_source_handles_and_nowhere_else():
    """One predicate, whatever the runtime mode: the container's own files (the container, its journal, legacy WAL
    sidecars and lock) at a task-relative ``source_handles/`` address; nothing longer, no other name beginning with
    the container's, and never an ordinary file of that name elsewhere."""
    reserved = ("source_handles/sources.sqlite", "source_handles/sources.sqlite-journal",
                "source_handles/sources.sqlite.lock", "SOURCE_HANDLES/Sources.SQLite-wal",
                "source_handles/sources.sqlite-shm", Path("source_handles") / "sources.sqlite")
    ordinary = ("sources.sqlite", "export/sources.sqlite", "source_handles/context_checkpoints/sources.sqlite.json",
                "source_handles/context_checkpoints/a.json", "source_handles", "source_handles/sources.sqlite_notes.txt",
                "project/source_handles/sources.sqlite", "source_handles/sources.sqlite/nested.txt",
                "task_results/artifacts/t-1/source_handles/sources.sqlite")
    assert [tss.is_reserved_container_rel_path(rel) for rel in reserved] == [True] * len(reserved)
    assert [tss.is_reserved_container_rel_path(rel) for rel in ordinary] == [False] * len(ordinary)


def test_merge_conflict_retired_preservation_and_namespace(tmp_path, monkeypatch):
    from ouroboros import artifacts, task_source_export as tse

    canonical = tmp_path / "canonical"
    child = tmp_path / "child"
    canonical.mkdir()
    child.mkdir()
    tid = "t-merge"

    # 1. Retired checkpoint on canonical stays retired when merged from child with matching payload.
    cp_bytes = b'{"checkpoint": "retired"}\n'
    cp_rel = "source_handles/context_checkpoints/cp-1.json"
    tss.put_source(canonical, tid, cp_rel, cp_bytes, category=tss.CHECKPOINT_CATEGORY, source_id="cp1")
    assert tss.retire_source(canonical, tid, cp_rel, reason="packed") is True
    tss.put_source(child, tid, cp_rel, cp_bytes, category=tss.CHECKPOINT_CATEGORY, source_id="cp1-child")

    # 2. Differing residual content at same rel_path redirects deterministically instead of clobbering canonical.
    res_rel = "workspace_residual/copy-1/manifest.json"
    tss.put_source(canonical, tid, res_rel, b'{"owner": "canonical"}\n', category="workspace_residual", source_id="c-res")
    child_res = b'{"owner": "child-newer"}\n'
    tss.put_source(child, tid, res_rel, child_res, category="workspace_residual", source_id="ch-res")

    merged = tse.merge_child_container(canonical, child, tid)
    assert merged == 1
    cp_info = tss.get_source_info(canonical, tid, cp_rel, include_retired=True)
    assert cp_info is not None and cp_info["retired_at"] is not None
    assert tss.get_source_bytes(canonical, tid, res_rel) == b'{"owner": "canonical"}\n'
    conflicts = [r for r in tss.list_sources(canonical, tid) if r["path"].startswith("workspace_residual/conflicts/")]
    assert len(conflicts) == 1 and tss.get_source_bytes(canonical, tid, conflicts[0]["path"]) == child_res
    assert tse.merge_child_container(canonical, child, tid) == 0

    # 3. Invalid container namespaces / reserved names are rejected on merge and export.
    bad_child = tmp_path / "bad_child"
    bad_child.mkdir()
    tss.put_source(bad_child, tid, "source_handles/sources.sqlite", b"bad", category="workspace_residual", source_id="bad")
    with pytest.raises(ValueError, match="reserved source container path"):
        tse.merge_child_container(canonical, bad_child, tid)
    with pytest.raises(ValueError, match="reserved source container path"):
        tse._materialize_container_rows(bad_child, tid, tss.container_path_for_task(bad_child, tid),
                                        {"packs": 0, "handles": 0, "bytes": 0})
    with pytest.raises(ValueError, match="checkpoint path outside"):
        tse.validate_container_namespace("workspace_residual/cp.json", tss.CHECKPOINT_CATEGORY)
    with pytest.raises(ValueError, match="unsupported container category"):
        tse.validate_container_namespace("workspace_residual/x.json", "other_cat")
    # A delegated run's capture lives in the public container at its run's address; call bodies never enter it.
    assert tse.validate_container_namespace("delegated_runs/run-1/after-0", "delegated_capture") == [
        "delegated_runs", "run-1", "after-0"]
    for outside in ("workspace_residual/run-1/after-0", "delegated_runs/after-0"):
        with pytest.raises(ValueError, match="capture path outside"):
            tse.validate_container_namespace(outside, "delegated_capture")
    with pytest.raises(ValueError, match="unsupported container category"):
        tse.validate_container_namespace("observability/calls/t/c.json", "observability_blob")

    # 4. Mixed-case source_handles/sources.sqlite is refused by artifact_store_path_block_reason.
    from ouroboros import config

    with monkeypatch.context() as mp:
        mp.setattr(config, "get_runtime_mode", lambda: "restricted")
        base_art = artifacts.task_artifacts_dir(canonical, tid, create=False)
        reason = artifacts.artifact_store_path_block_reason(base_art / "SOURCE_HANDLES" / "Sources.SQLite", base_path=base_art)
        assert "reserved" in reason


def test_store_export_and_confined_regressions(tmp_path, monkeypatch):
    import errno
    import os
    from ouroboros import artifacts, config, saved_state_retirement as ssr, task_source_export as tse

    canonical = tmp_path / "canonical"
    child = tmp_path / "child"
    canonical.mkdir()
    child.mkdir()

    # 1. Residual conflict manifest remaps both blobs and receipt consistently.
    tid_c = "t-conflict"
    tss.put_source(canonical, tid_c, "workspace_residual/copy-a/manifest.json", b'{"schema":1,"files":{}}\n', category="workspace_residual", source_id="c-man")
    tss.put_source(child, tid_c, "workspace_residual/copy-a/blobs/h1-app.py", b"print('hi')\n", category="workspace_residual", source_id="ch-blob")
    tss.put_source(child, tid_c, "workspace_residual/copy-a/residual_receipt.json", b'{"schema":1,"released_ignored":[]}\n', category="workspace_residual", source_id="ch-rec")
    ch_man = {"schema": 1, "source_tag": "copy-a", "files": {"app.py": {"type": "file", "blob": "workspace_residual/copy-a/blobs/h1-app.py"}}}
    tss.put_source(child, tid_c, "workspace_residual/copy-a/manifest.json", json.dumps(ch_man).encode("utf-8"), category="workspace_residual", source_id="ch-man")
    assert tse.merge_child_container(canonical, child, tid_c) == 3
    c_rows = [r for r in tss.list_sources(canonical, tid_c) if r["path"].startswith("workspace_residual/conflicts/")]
    c_manifests = [r for r in c_rows if r["path"].endswith("/manifest.json")]
    c_blobs = [r for r in c_rows if r["path"].endswith("/blobs/h1-app.py")]
    c_receipts = [r for r in c_rows if r["path"].endswith("/residual_receipt.json")]
    assert len(c_manifests) == 1 and len(c_blobs) == 1 and len(c_receipts) == 1
    remapped_man = json.loads(tss.get_source_bytes(canonical, tid_c, c_manifests[0]["path"]).decode("utf-8"))
    assert remapped_man["files"]["app.py"]["blob"] == c_blobs[0]["path"]
    assert tss.get_source_bytes(canonical, tid_c, c_blobs[0]["path"]) == b"print('hi')\n"

    # Checkpoint conflict remaps child checkpoint without mutating lookup key in child_db.
    cp_conf_rel = "source_handles/context_checkpoints/cp-conflict.json"
    tss.put_source(canonical, tid_c, cp_conf_rel, b'{"canonical":true}\n', category=tss.CHECKPOINT_CATEGORY, source_id="c-cp")
    tss.put_source(child, tid_c, cp_conf_rel, b'{"child":true}\n', category=tss.CHECKPOINT_CATEGORY, source_id="ch-cp")
    assert tse.merge_child_container(canonical, child, tid_c) == 1
    assert tss.get_source_bytes(canonical, tid_c, cp_conf_rel) == b'{"canonical":true}\n'
    cp_conflicts = [r for r in tss.list_sources(canonical, tid_c) if r["path"].startswith("source_handles/context_checkpoints/conflicts/")]
    assert len(cp_conflicts) == 1 and tss.get_source_bytes(canonical, tid_c, cp_conflicts[0]["path"]) == b'{"child":true}\n'

    # 2. Deleting a row (as an earlier body's drain did) preserves retired tombstones; retirement ledger blocks
    #    post-unlink resurrection.
    tid_ret = "t-retire"
    cp1 = "source_handles/context_checkpoints/cp-keep-tombstone.json"
    res1 = "workspace_residual/tmp/one.txt"
    tss.put_source(canonical, tid_ret, cp1, b'{"retired":1}\n', category=tss.CHECKPOINT_CATEGORY, source_id="cp1")
    tss.put_source(canonical, tid_ret, res1, b"res", category="workspace_residual", source_id="r1")
    assert tss.retire_source(canonical, tid_ret, cp1, reason="packed") is True
    assert delete_source(canonical, tid_ret, res1) is True
    db_ret = tss.container_path_for_task(canonical, tid_ret)
    assert db_ret.exists()
    assert tss.get_source_info(canonical, tid_ret, cp1, include_retired=True)["retired_at"] is not None
    cp2 = "source_handles/context_checkpoints/cp-ledger-only.json"
    tss.put_source(canonical, tid_ret, cp2, b'{"retired":2}\n', category=tss.CHECKPOINT_CATEGORY, source_id="cp2")
    ssr._append_line(ssr._ledger(canonical, tid_ret), {"folder": "context_checkpoints", "name": "cp-ledger-only.json"})
    db_ret.unlink()
    tss.put_source(child, tid_ret, cp2, b'{"retired":2}\n', category=tss.CHECKPOINT_CATEGORY, source_id="cp2-child")
    assert tse.merge_child_container(canonical, child, tid_ret) == 0
    assert tss.get_source_bytes(canonical, tid_ret, cp2) is None

    # 3. A new task folder's entry is synced when it is created (SQLite syncs the journal's directory itself on the
    #    first commit), and an fsync EIO propagates.
    synced: list[Path] = []
    real_fsync = tss.fsync_folder
    with monkeypatch.context() as mp:
        mp.setattr(tss, "fsync_folder", lambda p: (synced.append(Path(p)), real_fsync(p)))
        tss.put_source(canonical, "t-ancestors", "workspace_residual/a/b.txt", b"ok", category="workspace_residual", source_id="anc")
    assert any(p.name == "t-ancestors" for p in synced)
    with monkeypatch.context() as mp:
        def _fail_eio(p):
            raise OSError(errno.EIO, "simulated disk error", str(p))
        mp.setattr(tss, "fsync_folder", _fail_eio)
        with pytest.raises(OSError) as exc_eio:
            tss.put_source(canonical, "t-eio", "workspace_residual/a/b.txt", b"fail", category="workspace_residual", source_id="eio")
        assert exc_eio.value.errno == errno.EIO

    # 4. A symlinked task artifact dir is followed by discovery (its target holds no container); broken child DB symlink refused.
    if hasattr(os, "symlink"):
        sym_root = tmp_path / "sym_root"
        (sym_root / "task_results" / "artifacts").mkdir(parents=True)
        outside = tmp_path / "outside_target"
        outside.mkdir()
        (sym_root / "task_results" / "artifacts" / "t-sym").symlink_to(outside)
        assert list(tse._iter_task_containers([sym_root], strict=True)) == []

        bad_child_sym = tmp_path / "bad_child_sym"
        c_db_dir = bad_child_sym / "task_results" / "artifacts" / "t-broken-db" / "source_handles"
        c_db_dir.mkdir(parents=True)
        (c_db_dir / "sources.sqlite").symlink_to(tmp_path / "nonexistent_target.sqlite")
        with pytest.raises((OSError, PermissionError, ValueError), match="unsafe child source container|symlink"):
            tse.merge_child_container(canonical, bad_child_sym, "t-broken-db")


    # 5. Reserved manifest/ledger names and nested sources.sqlite/<file>.
    tid_long = "t-longname"
    for bad_rel, cat, art_rel in (
        ("workspace_residual/.artifact_manifest.json", "workspace_residual", "workspace_residual/.artifact_manifest.json"),
        ("workspace_residual/.artifact_manifest.json.lock", "workspace_residual", "workspace_residual/.artifact_manifest.json.lock"),
        ("workspace_residual/.scratch_manifest.json", "workspace_residual", "workspace_residual/.scratch_manifest.json"),
        ("workspace_residual/verification_receipts.jsonl", "workspace_residual", "verification_receipts.jsonl"),
        ("source_handles/sources.sqlite/nested.txt", tss.CHECKPOINT_CATEGORY, "source_handles/sources.sqlite/nested.txt"),
    ):
        with pytest.raises(ValueError, match="reserved"):
            tse.validate_container_namespace(bad_rel, cat)
        base_art = artifacts.task_artifacts_dir(canonical, tid_long, create=False)
        with monkeypatch.context() as mp:
            mp.setattr(config, "get_runtime_mode", lambda: "restricted")
            assert artifacts.artifact_store_path_block_reason(base_art / art_rel, base_path=base_art)


def test_checkpoint_repair_symlinks_export_guards_schema_and_retired_views(tmp_path: Path, monkeypatch):
    import hashlib
    import os
    from ouroboros import store, task_source_export as tse, task_source_views as tsv

    # 1. Pre-existing mismatching container row is repaired by store_checkpoint_if_absent / store_actor_source_bytes;
    #    filename-digest mismatches are rejected both locally and during child merge.
    data = tmp_path / "data"
    tid = "t-repair-digest"
    good_bytes = b'{"msg":"good-checkpoint-payload"}\n'
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    ckpt_rel = f"source_handles/context_checkpoints/ck-{good_sha}.json"
    tss.put_source(data, tid, ckpt_rel, b'{"msg":"stale-mismatch"}\n', category=tss.CHECKPOINT_CATEGORY, source_id="bad")
    tsv.store_checkpoint_if_absent(data, tid, ckpt_rel, good_bytes, source_id="ck-repair", fence=lambda: None)
    assert tsv.container_handle_bytes(data, tid, ckpt_rel) == good_bytes

    good_bytes2 = b'{"msg":"actor-repair"}\n'
    good_sha2 = hashlib.sha256(good_bytes2).hexdigest()
    ckpt_rel2 = f"source_handles/context_checkpoints/ck-{good_sha2}.json"
    tss.put_source(data, tid, ckpt_rel2, b'{"msg":"corrupt-row"}\n', category=tss.CHECKPOINT_CATEGORY, source_id="bad2")
    ref2 = artifacts.store_actor_source_bytes(
        data, tid, category=tss.CHECKPOINT_CATEGORY, source_id="ck-actor", data=good_bytes2, extension=".json",
    )
    assert artifacts.read_actor_source_bytes(data, tid, ref2, retained=False) == good_bytes2
    assert tsv.container_handle_bytes(data, tid, ref2["path"]) == good_bytes2

    with pytest.raises(ValueError, match="digest"):
        tsv.store_checkpoint_if_absent(data, tid, ckpt_rel, b'{"wrong":"bytes"}\n', source_id="bad-digest", fence=lambda: None)

    child_drv = tmp_path / "task_drives" / "child-bad-digest"
    tss.put_source(child_drv, tid, ckpt_rel, b'{"tampered":"child"}\n', category=tss.CHECKPOINT_CATEGORY, source_id="c-bad")
    with pytest.raises(ValueError, match="digest"):
        tse.merge_child_container(data, child_drv, tid)

    # 2. A symlinked task artifact dir is followed for read and write; a container file that is a broken symlink is refused.
    if hasattr(os, "symlink"):
        outside_task = tmp_path / "outside_task_art"
        outside_sh = outside_task / "source_handles"
        outside_sh.mkdir(parents=True)
        outside_db = outside_sh / tss.SOURCE_CONTAINER_NAME
        tss.put_source(tmp_path / "seed_out", "t-out", "workspace_residual/o/a.txt", b"out", category="workspace_residual", source_id="o", container_path=outside_db)
        sym_tid = "t-sym-art"
        sym_art = data / "task_results" / "artifacts" / sym_tid
        sym_art.parent.mkdir(parents=True, exist_ok=True)
        sym_art.symlink_to(outside_task)
        assert tss.get_source_info(data, sym_tid, "workspace_residual/o/a.txt")["size"] == 3
        assert tss.get_source_bytes(data, sym_tid, "workspace_residual/o/a.txt") == b"out"
        tss.put_source(data, sym_tid, "workspace_residual/o/b.txt", b"new", category="workspace_residual", source_id="n")
        assert [r["path"] for r in tss.list_sources(data, sym_tid)] == ["workspace_residual/o/a.txt", "workspace_residual/o/b.txt"]
        assert tss.get_source_bytes(None, "t-out", "workspace_residual/o/b.txt", container_path=outside_db) == b"new"

        broken_db = data / "task_results" / "artifacts" / "t-broken-link" / "source_handles" / tss.SOURCE_CONTAINER_NAME
        broken_db.parent.mkdir(parents=True, exist_ok=True)
        broken_db.symlink_to(tmp_path / "missing_target.sqlite")
        with pytest.raises(ValueError, match="symlink"):
            tss.get_source_info(data, "t-broken-link", "workspace_residual/o/a.txt")

    # 3. POSIX-symlinked DATA_DIR succeeds on writes, reads, a WAL container's conversion, and rollback materialization.
    if hasattr(os, "symlink"):
        real_root = tmp_path / "real_sym_root"
        real_root.mkdir()
        sym_root = tmp_path / "sym_data_root"
        sym_root.symlink_to(real_root)
        sym_export_tid = "t-sym-root"
        tss.put_source(sym_root, sym_export_tid, "workspace_residual/t/note.txt", b"sym-root-body\n", category="workspace_residual", source_id="sr")
        assert tss.get_source_bytes(sym_root, sym_export_tid, "workspace_residual/t/note.txt") == b"sym-root-body\n"
        sym_db = tss.container_path_for_task(sym_root, sym_export_tid)
        with contextlib.closing(sqlite3.connect(str(sym_db))) as wal_conn:
            wal_conn.execute("PRAGMA journal_mode = WAL")
            wal_conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('wal_test', '1')")
            wal_conn.commit()
        assert store.wal_file(sym_db)
        assert tss.get_source_info(str(sym_root), sym_export_tid, "workspace_residual/t/note.txt") is not None
        assert not store.wal_file(sym_db)
        assert _export_task(sym_root, sym_export_tid) == 1
        loose_note = sym_root / "task_results" / "artifacts" / sym_export_tid / "workspace_residual" / "t" / "note.txt"
        assert loose_note.read_bytes() == b"sym-root-body\n"
        loose_note.unlink()
        report_sym = {"packs": 0, "handles": 0, "bytes": 0}
        tse.export_for_older_body(sym_root, tse.BEFORE_CONTAINERS, report_sym)
        assert report_sym["handles"] == 0 and not loose_note.exists()  # residual rows stay in the container

    # 4. A present residual loose file is left alone by the export; a damaged digest-named checkpoint is
    #    replaced by the verified bytes.
    res_root = tmp_path / "loose_conflict_root"
    res_tid = "t-loose-conflict"
    tss.put_source(res_root, res_tid, "workspace_residual/tag1/manifest.json", b'{"v":1}\n', category="workspace_residual", source_id="m1")
    loose_m = res_root / "task_results" / "artifacts" / res_tid / "workspace_residual" / "tag1" / "manifest.json"
    loose_m.parent.mkdir(parents=True, exist_ok=True)
    loose_m.write_bytes(b'{"v":2}\n')
    res_db = tss.container_path_for_task(res_root, res_tid)
    assert tse._rows_to_write(res_root, res_tid, res_db, None) == []
    tse._materialize_container_rows(res_root, res_tid, res_db, {"packs": 0, "handles": 0, "bytes": 0})
    assert loose_m.read_bytes() == b'{"v":2}\n'

    loose_m.write_bytes(b'{"v":1}\n')
    ck_bytes = b'{"ck":"repair-loose"}\n'
    ck_sha = hashlib.sha256(ck_bytes).hexdigest()
    ck_rel = f"source_handles/context_checkpoints/ck-{ck_sha}.json"
    tss.put_source(res_root, res_tid, ck_rel, ck_bytes, category=tss.CHECKPOINT_CATEGORY, source_id="ckr")
    loose_ck = res_root / "task_results" / "artifacts" / res_tid / ck_rel
    loose_ck.parent.mkdir(parents=True, exist_ok=True)
    loose_ck.write_bytes(b"corrupt-checkpoint")
    rep_loose = {"packs": 0, "handles": 0, "bytes": 0}
    tse.export_for_older_body(res_root, tse.BEFORE_CONTAINERS, rep_loose)
    assert rep_loose["handles"] == 1 and loose_ck.read_bytes() == ck_bytes

    # 7. A newer schema version and a foreign application id are refused; a WAL container another connection holds reads and writes as it is.
    bad_ver_db = tss.container_path_for_task(data, "t-bad-schema")
    tss.put_source(data, "t-bad-schema", "workspace_residual/v/a.txt", b"v1", category="workspace_residual", source_id="v")
    valid_before = bad_ver_db.read_bytes()
    valid_opens: list = []
    real_counted = store.counted_connect
    with monkeypatch.context() as mp:  # a valid container: identity read on the one connection, nothing stamped
        mp.setattr(store, "counted_connect", lambda *a, **k: (valid_opens.append(a[1]), real_counted(*a, **k))[1])
        assert tss.get_source_bytes(data, "t-bad-schema", "workspace_residual/v/a.txt") == b"v1"
    assert len(valid_opens) == 1 and bad_ver_db.read_bytes() == valid_before
    with contextlib.closing(sqlite3.connect(str(bad_ver_db))) as conn:
        conn.execute("UPDATE meta SET value = '2' WHERE key = 'schema_version'")
        conn.commit()
    with pytest.raises(tss.SourceContainerError, match="schema_version"):
        tss.get_source_info(data, "t-bad-schema", "workspace_residual/v/a.txt")
    with pytest.raises(tss.SourceContainerError, match="schema_version"):
        tss.put_source(data, "t-bad-schema", "workspace_residual/v/b.txt", b"v2", category="workspace_residual", source_id="v2")
    with contextlib.closing(sqlite3.connect(str(bad_ver_db))) as conn:  # another program's file at the reserved path
        conn.execute("PRAGMA application_id = 1")
    for refused_open in (lambda: tss.get_source_info(data, "t-bad-schema", "workspace_residual/v/a.txt"),
                         lambda: tss.put_source(data, "t-bad-schema", "workspace_residual/v/c.txt", b"v3",
                                                category="workspace_residual", source_id="v3")):
        with pytest.raises(tss.SourceContainerError, match="not an Ouroboros source container"):
            refused_open()

    wal_root = tmp_path / "wal_root"
    tss.put_source(wal_root, "t-wal", "workspace_residual/w/a.txt", b"wal", category="workspace_residual", source_id="w")
    wal_db = tss.container_path_for_task(wal_root, "t-wal")
    reader = sqlite3.connect(str(wal_db), isolation_level=None)
    try:
        reader.execute("PRAGMA journal_mode = WAL")
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM source").fetchone()
        assert tss.get_source_info(wal_root, "t-wal", "workspace_residual/w/a.txt")["size"] == 3
        tss.put_source(wal_root, "t-wal", "workspace_residual/w/b.txt", b"wal2", category="workspace_residual", source_id="w2")
        assert store.wal_file(wal_db)  # the conversion was refused while the reader held the file
    finally:
        with contextlib.suppress(sqlite3.Error):
            reader.execute("ROLLBACK")
        reader.close()
    assert tss.get_source_bytes(wal_root, "t-wal", "workspace_residual/w/b.txt") == b"wal2"
    assert not store.wal_file(wal_db)

    # 8. A torn retired_copies.jsonl line is skipped by child merge; post-downgrade retired checkpoint hidden across all views.
    ret_root = tmp_path / "retired_views_root"
    ret_tid = "t-retired-views"
    ret_bytes = b'{"needle":"unique-retired-needle-xyz"}\n'
    ret_sha = hashlib.sha256(ret_bytes).hexdigest()
    ret_rel = f"source_handles/context_checkpoints/{ret_sha}.json"
    tss.put_source(ret_root, ret_tid, ret_rel, ret_bytes, category=tss.CHECKPOINT_CATEGORY, source_id="rv")
    ledger = ret_root / "task_results" / "artifacts" / ret_tid / "source_handles" / "retired_copies.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text("{torn-json\n", encoding="utf-8")

    child_merge_src = tmp_path / "task_drives" / "child-torn"
    tss.put_source(child_merge_src, ret_tid, "workspace_residual/m/ok.txt", b"ok", category="workspace_residual", source_id="ok")
    assert tse.merge_child_container(ret_root, child_merge_src, ret_tid) == 1

    ledger.write_text(json.dumps({"folder": "context_checkpoints", "name": f"{ret_sha}.json", "sha256": ret_sha}) + "\n", encoding="utf-8")
    vpath = ret_root / "task_results" / "artifacts" / ret_tid / ret_rel
    assert tsv.container_handle_info(ret_root, ret_tid, ret_rel) is None
    assert tsv.container_handle_bytes(ret_root, ret_tid, ret_rel) is None
    assert tsv.read_virtual_handle_bytes(vpath) is None
    assert tsv.confined_container_handle(ret_root, ret_root, ret_tid, ret_rel) is None
    assert tsv.search_container_sources(ret_root, "unique-retired-needle-xyz", regex=False)[0] == []


def test_tier_name_vfs_wal_lifecycle_confined_export_and_ledger_recovery(tmp_path: Path, monkeypatch):
    import hashlib
    import os
    import sqlite3
    import time
    from ouroboros import (
        evidence_packs,
        saved_state_retirement as ssr,
        store,
        task_source_export as tse,
        task_source_views as tsv,
    )

    # 1. task_source_views no longer re-exports task_source_export symbols.
    for sym in ("merge_child_container", "export_for_older_body"):
        assert not hasattr(tsv, sym)

    # 2. TIER_NAME opens through unix-none/win32-none with timeout=0.0 across write and read.
    name_root = tmp_path / "name_root"
    seen_opens: list[tuple[str, bool, float]] = []
    real_counted = store.counted_connect

    def _spy_counted(target, db_path, *, uri=False, timeout=0.0, **kw):
        seen_opens.append((str(target), bool(uri), float(timeout)))
        return real_counted(target, db_path, uri=uri, timeout=timeout, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(evidence_packs, "index_tier", lambda _root: store.TIER_NAME)
        mp.setattr(store, "counted_connect", _spy_counted)
        tss.put_source(name_root, "t-name", "workspace_residual/a.txt", b"tier-name-payload", category="workspace_residual", source_id="n1")
        assert tss.get_source_bytes(name_root, "t-name", "workspace_residual/a.txt") == b"tier-name-payload"
    vfs_tok = "vfs=win32-none" if os.name == "nt" else "vfs=unix-none"
    assert seen_opens and all(u and t == 0.0 and vfs_tok in tgt for tgt, u, t in seen_opens)

    # 3. A conversion another connection refuses returns at once: the read answers from the WAL file as it is.
    busy_root = tmp_path / "busy_wal_fast"
    tss.put_source(busy_root, "t-bwal", "workspace_residual/b.txt", b"busy", category="workspace_residual", source_id="b1")
    b_db = tss.container_path_for_task(busy_root, "t-bwal")
    b_reader = sqlite3.connect(str(b_db), isolation_level=None)
    try:
        b_reader.execute("PRAGMA journal_mode = WAL")
        b_reader.execute("BEGIN")
        b_reader.execute("SELECT COUNT(*) FROM source").fetchone()
        t0 = time.monotonic()
        assert tss.get_source_bytes(busy_root, "t-bwal", "workspace_residual/b.txt") == b"busy"
        assert (time.monotonic() - t0) < 5.0 and store.wal_file(b_db)
    finally:
        with contextlib.suppress(sqlite3.Error):
            b_reader.execute("ROLLBACK")
        b_reader.close()

    # 4. An export finds the loose file already present and writes nothing over it.
    exp_root = tmp_path / "exp_collide"
    tss.put_source(exp_root, "t-col", "workspace_residual/sub/f.txt", b"expected-bytes", category="workspace_residual", source_id="c1")
    exp_file = exp_root / "task_results" / "artifacts" / "t-col" / "workspace_residual" / "sub" / "f.txt"
    exp_file.parent.mkdir(parents=True)
    exp_file.write_bytes(b"expected-bytes")
    assert _export_task(exp_root, "t-col") == 0
    assert exp_file.read_bytes() == b"expected-bytes"

    # 6. Torn ledger tail is skipped and a non-object line is skipped without raising;
    #    interrupted retirement remains visible in container_worked_copies; child ledger blocks merge resurrection.
    leg_root = tmp_path / "ledger_rec"
    leg_tid = "t-leg"
    leg_cp = b'{"v":1}\n'
    leg_sha = hashlib.sha256(leg_cp).hexdigest()
    leg_rel = f"source_handles/context_checkpoints/{leg_sha}.json"
    tss.put_source(leg_root, leg_tid, leg_rel, leg_cp, category=tss.CHECKPOINT_CATEGORY, source_id="l1")
    leg_path = leg_root / "task_results" / "artifacts" / leg_tid / "source_handles" / "retired_copies.jsonl"
    leg_path.parent.mkdir(parents=True, exist_ok=True)
    leg_path.write_text(json.dumps({"folder": "context_checkpoints", "name": f"{leg_sha}.json", "sha256": leg_sha}) + "\n{torn\n", encoding="utf-8")
    assert len(ssr.retired_lines(leg_root, leg_tid)) == 1
    wc = tsv.container_worked_copies(leg_root / "task_results" / "artifacts" / leg_tid, lambda _f, _n: "owner-wait", set())
    assert len(wc) == 1
    leg_path.write_text('["not-a-dict"]\n', encoding="utf-8")
    assert ssr.retired_lines(leg_root, leg_tid) == []

    c_drv = leg_root / "task_drives" / "child-retired"
    tss.put_source(c_drv, leg_tid, leg_rel, leg_cp, category=tss.CHECKPOINT_CATEGORY, source_id="c1")
    c_leg = c_drv / "task_results" / "artifacts" / leg_tid / "source_handles" / "retired_copies.jsonl"
    c_leg.parent.mkdir(parents=True, exist_ok=True)
    c_leg.write_text(json.dumps({"folder": "context_checkpoints", "name": f"{leg_sha}.json", "sha256": leg_sha}) + "\n", encoding="utf-8")
    leg_path.unlink()
    leg_root_clean = tmp_path / "canon_clean"
    leg_root_clean.mkdir()
    assert tse.merge_child_container(leg_root_clean, c_drv, leg_tid) == 0


def test_container_hardening_locks_races_and_bounds(tmp_path, monkeypatch):
    import contextlib, errno, hashlib, json, os, threading, time, zlib
    from ouroboros import artifacts, evidence_packs, saved_state_retirement as ssr, store, task_source_views as tsv

    # 3. On TIER_NAME an unwritable dir reads without the lock.
    tier_root = tmp_path / "tier_name_packable"
    tss.put_source(tier_root, "t-tnp", "workspace_residual/r.txt", b"x", category="workspace_residual", source_id="s1")
    with monkeypatch.context() as mp:
        mp.setattr(evidence_packs, "index_tier", lambda _r: store.TIER_NAME)
        if os.name != "nt" and os.geteuid() != 0:
            pdir = tss.container_path_for_task(tier_root, "t-tnp").parent
            pdir.chmod(0o555)
            try:
                assert tsv.container_handle_info(tier_root, "t-tnp", "workspace_residual/r.txt")["size"] == 1
            finally:
                pdir.chmod(0o755)

    # 4. A loose write failure during the export on TIER_NAME leaves the container's .lock released.
    lock_root = tmp_path / "lock_leak"
    tss.put_source(lock_root, "t-leak", "workspace_residual/big.txt", b"chunk,row," * 5000, category="workspace_residual", source_id="lk")
    db_ll = tss.container_path_for_task(lock_root, "t-leak")
    with monkeypatch.context() as mp:
        mp.setattr(evidence_packs, "index_tier", lambda _r: store.TIER_NAME)

        def _fail_write(*_a, **_k):
            raise OSError(errno.EIO, "simulated loose write failure")

        mp.setattr("ouroboros.utils.write_bytes_atomic", _fail_write)
        with pytest.raises(OSError, match="simulated"):
            _export_task(lock_root, "t-leak")
        with tss._container_lock(db_ll, create_parent=False, timeout_sec=0.5):
            assert tss._lock_box(db_ll).depth == 1

    # 5. _connect(create=False) never creates a 0-byte DB when missing/unlinked; busy classes translate to busy.
    race_db = tmp_path / "race_missing" / "sources.sqlite"
    race_db.parent.mkdir()
    assert tss._connect(race_db, create=False, readonly=False) is None
    assert not race_db.exists()
    tr_l = tsv._translate_container_error(tss.ContainerLockBusy(errno.EAGAIN, "busy"), "x")
    assert isinstance(tr_l, evidence_packs.EvidenceUnavailable) and tr_l.reason == "busy"

    # 6. search_container_sources respects deadline under contended TIER_NAME lock.
    s_root = tmp_path / "search_deadline"
    tss.put_source(s_root, "t-sd", "workspace_residual/f.txt", b"needle", category="workspace_residual", source_id="sd")
    s_db = tss.container_path_for_task(s_root, "t-sd")
    entered, release = threading.Event(), threading.Event()

    def _hold_lock():
        with tss._container_lock(s_db, create_parent=False):
            entered.set()
            release.wait(timeout=5.0)

    holder = threading.Thread(target=_hold_lock, daemon=True)
    holder.start()
    try:
        assert entered.wait(timeout=5.0)
        with monkeypatch.context() as mp:
            mp.setattr(evidence_packs, "index_tier", lambda _r: store.TIER_NAME)
            t0 = time.monotonic()
            matches, _t, _c, deadline_hit, _f = tsv.search_container_sources(s_root, "needle", regex=False, deadline=t0 + 0.12)
            assert deadline_hit is True and matches == [] and (time.monotonic() - t0) < 2.0
    finally:
        release.set()
        holder.join(timeout=5.0)

    # 7. Bounded zlib decompression, assert_test_data_path guard before mutation, torn UTF-8.
    bomb_raw = b"A" * (tss.MAX_CHUNK_BYTES + 1024)
    with pytest.raises(ValueError, match="exceeds"):
        tss._decompress_piece("zlib", zlib.compress(bomb_raw), hashlib.sha256(bomb_raw).hexdigest())

    guarded_root = tmp_path / "guarded"
    checked: list[Path] = []
    with monkeypatch.context() as mp:
        mp.setattr(tss, "assert_test_data_path", lambda p: (checked.append(Path(p)), (_ for _ in ()).throw(RuntimeError("guard_aborted"))))
        with pytest.raises(RuntimeError, match="guard_aborted"):
            tss.put_source(guarded_root, "t-guard", "workspace_residual/g.txt", b"hi", category="workspace_residual", source_id="g")
    assert checked and not guarded_root.exists()
    read_root = tmp_path / "guard_free_read"
    tss.put_source(read_root, "t-read", "workspace_residual/r.txt", b"read me", category="workspace_residual", source_id="r")
    with monkeypatch.context() as mp:
        mp.setattr(tss, "assert_test_data_path", lambda _p: (_ for _ in ()).throw(RuntimeError("read_guarded")))
        assert tss.get_source_bytes(read_root, "t-read", "workspace_residual/r.txt") == b"read me"
        assert [r["path"] for r in tss.list_sources(read_root, "t-read")] == ["workspace_residual/r.txt"]

    utf_root = tmp_path / "torn_utf8"
    utf_leg = ssr._ledger(utf_root, "t-utf8")
    utf_leg.parent.mkdir(parents=True)
    valid_entry = json.dumps({"folder": "context_checkpoints", "name": "ok.json", "sha256": "a" * 64}).encode("utf-8")
    utf_leg.write_bytes(b"\xe2\x82\n" + valid_entry + b"\n")
    assert [row["name"] for row in ssr.retired_lines(utf_root, "t-utf8")] == ["ok.json"]

    # 8. Overlapping TIER_NAME readers retain lock, mutator lock/guard safety, unreadable WAL, setup leak, tight deadline & size cap, XZ fallback.
    import sqlite3
    from ouroboros import code_search_rg, utils

    tnp_db = tss.container_path_for_task(tier_root, "t-tnp")
    with monkeypatch.context() as mp:
        mp.setattr(evidence_packs, "index_tier", lambda _r: store.TIER_NAME)
        it1 = tss.iter_source_chunks(tier_root, "t-tnp", "workspace_residual/r.txt")
        it2 = tss.iter_source_chunks(tier_root, "t-tnp", "workspace_residual/r.txt")
        assert next(it1) == b"x" and next(it2) == b"x"
        it1.close()
        box = tss._lock_box(tnp_db)
        assert box.depth == 1 and box.fd is not None
        it2.close()
        assert box.depth == 0 and box.fd is None

    @contextlib.contextmanager
    def _unlocked(*_a, **_k):
        yield False

    with monkeypatch.context() as mp:
        mp.setattr(tss, "_container_lock", _unlocked)
        assert tss.retire_source(tier_root, "t-tnp", "workspace_residual/r.txt", reason="test") is False

    with monkeypatch.context() as mp:
        mp.setattr(tss, "assert_test_data_path", lambda _p: (_ for _ in ()).throw(RuntimeError("guard_hit")))
        with pytest.raises(RuntimeError, match="guard_hit"):
            tss.retire_source(tier_root, "t-tnp", "workspace_residual/r.txt", reason="test")

    wal_ro_root = tmp_path / "wal_ro_unreadable"
    tss.put_source(wal_ro_root, "t-wro", "workspace_residual/w.txt", b"hello", category="workspace_residual", source_id="w1")
    wro_db = tss.container_path_for_task(wal_ro_root, "t-wro")
    wro_conn = sqlite3.connect(str(wro_db), isolation_level=None)
    wro_conn.execute("PRAGMA journal_mode = WAL")
    wro_conn.execute("CREATE TABLE IF NOT EXISTS _keep(x)")
    wro_conn.close()
    Path(f"{wro_db}-wal").write_bytes(Path(f"{wro_db}-wal").read_bytes() if Path(f"{wro_db}-wal").exists() else b"wal")
    if os.name != "nt" and os.geteuid() != 0:
        wro_db.chmod(0o444)
        wro_db.parent.chmod(0o555)
        try:
            with pytest.raises(tss.SourceContainerUnreadable):
                tss.get_source_bytes(wal_ro_root, "t-wro", "workspace_residual/w.txt")
            tr_ro = tsv._translate_container_error(tss.SourceContainerUnreadable("ro wal"), "x")
            assert isinstance(tr_ro, evidence_packs.EvidenceUnavailable) and tr_ro.reason == "unreadable"
        finally:
            wro_db.parent.chmod(0o755)
            wro_db.chmod(0o644)

    if os.name != "nt":
        key = store._identity_key(os.stat(tnp_db))
        before_conns = store._INODES[key].conns if key in store._INODES else 0
        with monkeypatch.context() as mp:
            mp.setattr(tss, "_configure_conn", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("cfg_fail")))
            with pytest.raises(RuntimeError, match="cfg_fail"):
                tss._open_configured(tss._file_uri(tnp_db, "ro"), tnp_db, uri=True, readonly=True)
        assert (store._INODES[key].conns if key in store._INODES else 0) == before_conns

    excl_root = tmp_path / "excl_search"
    tss.put_source(excl_root, "t-ex", "workspace_residual/ex.txt", b"needle-row", category="workspace_residual", source_id="ex")
    excl_db = tss.container_path_for_task(excl_root, "t-ex")
    tss.put_source(excl_root, "t-ex-big", "workspace_residual/big.txt", b"Z" * (code_search_rg.MAX_FILE_SIZE_BYTES + 16), category="workspace_residual", source_id="bg")
    ex_conn = sqlite3.connect(str(excl_db), isolation_level=None)
    try:
        ex_conn.execute("BEGIN EXCLUSIVE")
        t0_ex = time.monotonic()
        ex_matches, _t2, _c2, ex_dl, _f2 = tsv.search_container_sources(excl_root, "needle-row", regex=False, deadline=t0_ex + 0.05)
        assert ex_dl is True and ex_matches == [] and (time.monotonic() - t0_ex) < 2.0
    finally:
        with contextlib.suppress(sqlite3.Error):
            ex_conn.execute("ROLLBACK")
        ex_conn.close()

    oversized_dropped: dict = {}
    real_list_rows = tss._list_rows
    with monkeypatch.context() as mp:
        def _small_reported(conn, db_path, **kwargs):
            rows = real_list_rows(conn, db_path, **kwargs)
            return [{**r, "size": 5} if "t-ex-big" in Path(db_path).parts else r for r in rows]

        mp.setattr(tss, "_list_rows", _small_reported)
        big_matches, _t3, _c3, _dl3, _f3 = tsv.search_container_sources(excl_root, "ZZZZ", regex=False, dropped=oversized_dropped)
        assert big_matches == [] and oversized_dropped.get("oversized", 0) >= 1

    xz_root = tmp_path / "xz_fallback"
    xz_ref = artifacts.store_actor_source_bytes(xz_root, "t-xz", category="context_checkpoints", source_id="xz1", data=b'{"xz": true}', extension="json")
    with store.open_store(xz_root, write=True) as txn:
        txn.store_task({"task_id": "t-xz", "status": "completed", "_schema_version": 1, "updated_at": utils.utc_now_iso()})
    assert legacy.pack_task(xz_root, "t-xz") is not None
    assert tss.list_sources(xz_root, "t-xz") == []  # the container row went into the pack
    busy_exc = evidence_packs.EvidenceUnavailable("container busy", reason="busy")
    with monkeypatch.context() as mp:
        mp.setattr(tsv, "container_handle_bytes", lambda *_a, **_k: (_ for _ in ()).throw(busy_exc))
        mp.setattr(tsv, "container_handle_info", lambda *_a, **_k: (_ for _ in ()).throw(busy_exc))
        mp.setattr(tsv, "confined_container_handle", lambda *_a, **_k: (_ for _ in ()).throw(busy_exc))
        assert evidence_packs.handle_bytes(xz_root, "t-xz", xz_ref["path"]) == b'{"xz": true}'
        assert evidence_packs.handle_bytes(xz_root, "t-xz", xz_ref["path"], anchor=xz_root) == b'{"xz": true}'
        assert (evidence_packs.handle_info(xz_root, "t-xz", xz_ref["path"]) or {}).get("sha256") == xz_ref["sha256"]
        with pytest.raises(evidence_packs.EvidenceUnavailable, match="busy"):
            evidence_packs.handle_bytes(xz_root, "t-missing", xz_ref["path"])
        with pytest.raises(evidence_packs.EvidenceUnavailable, match="busy"):
            evidence_packs.handle_info(xz_root, "t-missing", xz_ref["path"])
        with pytest.raises(evidence_packs.EvidenceUnavailable, match="busy"):
            evidence_packs.handle_bytes(xz_root, "t-missing", xz_ref["path"], anchor=xz_root)
