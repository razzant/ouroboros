"""The evidence index's one builder never holds the index lock while it parses and keeps a competing usable
index; every access checks the cache's O(1) facts and writes it by its keys. An idle install recovers it through
startup, a switch and maintenance, on the main root and a retained child."""
import contextlib
import errno
import hashlib
import json
import os
import pathlib
import shutil
import sqlite3
import threading
import time
from contextlib import ExitStack, closing

import pytest

from ouroboros import (evidence_index_retry, evidence_packer, evidence_packs as packs, maintenance, maintenance_jobs,
                       obligations, store, store_import, store_journal, store_switch)
from tests._store_journal_shared import use_journal


@pytest.fixture(params=[(store.TIER_ENFORCED, "PERSIST"), (store.TIER_ENFORCED, "WAL"),
                        (store.TIER_NAME, "PERSIST")], ids=["persist", "wal", "name"])
def root(tmp_path, monkeypatch, request):
    tier, journal = request.param
    use_journal(monkeypatch, journal)
    monkeypatch.setattr(packs, "index_tier", lambda _root: tier)
    return tmp_path


def _publish(root, task, generation=1):
    raw = f"retained checkpoint for {task}".encode()
    sha = hashlib.sha256(raw).hexdigest()
    source = root / f"{task}.source"
    source.write_bytes(raw)
    return packs.write_pack(root, task, generation, [{
        "sha256": sha, "kind": packs.CHECKPOINT, "size": len(raw), "source": source,
        "path": (packs.CHECKPOINTS_REL / f"{task}-{sha}.md").as_posix(),
    }])


def _tasks(root):
    with packs.open_index(root) as conn:
        return {row[0] for row in conn.execute("SELECT task_id FROM packs")}


@contextlib.contextmanager
def _paused_listing(monkeypatch):
    """Freeze one completed parse; the caller may mutate authority before publication."""
    entered, resume = threading.Event(), threading.Event()
    original = packs.list_sidecars
    readings, failures, result = [], [], []

    def listing(*args, **kwargs):
        rows = list(original(*args, **kwargs))
        readings.append({path.name for path, _sidecar in rows})
        if len(readings) == 1:
            entered.set()
            assert resume.wait(10), "test did not release sidecar parsing"
        return iter(rows)

    def read(root):
        try:
            packs.ensure_index(root)
            result.append(_tasks(root))
        except BaseException as exc:
            failures.append(exc)

    monkeypatch.setattr(packs, "list_sidecars", listing)
    thread = None

    def start(root):
        nonlocal thread
        thread = threading.Thread(target=read, args=(root,))
        thread.start()
        assert entered.wait(5), "rebuild did not read its sidecars"

    try:
        yield start, resume, readings, result
    finally:
        resume.set()
        if thread is not None:
            thread.join(10)
            assert not thread.is_alive(), "rebuild did not finish"
        assert not failures


def test_a_rebuild_parses_outside_the_index_lock(root, monkeypatch):
    """Reading every sidecar is the builder's own work: while it parses, the index lock stays free for
    readers and publishers; it is taken only to publish the file the builder checked."""
    _publish(root, "first")
    _publish(root, "kept")
    with _paused_listing(monkeypatch) as (start, resume, readings, result):
        start(root)
        with store.name_lock(root, packs.INDEX_LOCK_NAME, timeout_sec=0):
            pass  # a second caller acquires at once while the builder's parse is stalled
        resume.set()
    assert result == [{"first", "kept"}] and readings == [{"first.members.json", "kept.members.json"}]
    with packs.open_index(root) as conn:
        for table in ("members", "handles"):
            assert {row[0] for row in conn.execute(f"SELECT task_id FROM {table}")} == {"first", "kept"}


def test_failed_rebuild_preserves_old_usable_index(root, monkeypatch):
    _publish(root, "old")
    packs.ensure_index(root)
    assert _tasks(root) == {"old"}
    path = packs.packs_dir(root) / packs.INDEX_NAME
    before = path.read_bytes(), store.file_identity(path)
    valid, listing = packs._index_valid, packs.list_sidecars
    checks = []

    def rebuild_once(*args, **kwargs):
        checks.append(True)
        return False if len(checks) == 1 else valid(*args, **kwargs)

    def crash(*args, **kwargs):
        listing(*args, **kwargs)
        raise KeyboardInterrupt("rebuild stopped before publication")

    with monkeypatch.context() as patch:
        patch.setattr(packs, "_index_valid", rebuild_once)
        patch.setattr(packs, "list_sidecars", crash)
        with pytest.raises(KeyboardInterrupt, match="stopped before publication"):
            packs.ensure_index(root)
    assert (path.read_bytes(), store.file_identity(path)) == before
    assert _tasks(root) == {"old"}
    assert not list(path.parent.glob(".index.sqlite.tmp.*"))


def test_concurrent_winner_and_its_later_write_survive(root, monkeypatch):
    _publish(root, "first")
    with _paused_listing(monkeypatch) as (start, resume, _readings, result):
        start(root)
        _publish(root, "late")
        packs.ensure_index(root)  # a competing builder publishes first
        with packs.open_index(root, write=True) as conn:
            conn.execute("INSERT INTO meta VALUES ('concurrent_receipt', 'kept')")
        winner = store.file_identity(packs.packs_dir(root) / packs.INDEX_NAME)
        resume.set()
    assert result == [{"first", "late"}]
    assert store.file_identity(packs.packs_dir(root) / packs.INDEX_NAME) == winner
    with packs.open_index(root) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key='concurrent_receipt'").fetchone()[0] == "kept"


@pytest.mark.parametrize("tier", [store.TIER_ENFORCED, store.TIER_NAME], ids=["enforced", "name"])
def test_a_rebuild_never_publishes_beside_the_replaced_file_s_journal(tmp_path, monkeypatch, tier):
    """A writer stopped between a generation's rows and COMMIT leaves the index's hot journal; the main file then
    gone, the pass rebuilds from the sidecars, and the replaced file's journal must never roll back into the new
    one: it goes under the index lock before the new file takes the name, so both generations stay indexed and the
    blob reads by its sha alone. The ordinary rebuild and the competing winner keep their own tests above."""
    import pathlib

    from tests.test_evidence_packs import _blob

    use_journal(monkeypatch, "PERSIST")
    monkeypatch.setattr(packs, "index_tier", lambda _root: tier)
    _publish(tmp_path, "a")
    packs.ensure_index(tmp_path)
    raw = b'"the second generation"'
    ref = _blob(tmp_path, raw)
    pack, sidecar = packs.write_pack(tmp_path, "b", 1, [{key: ref[key] for key in ("sha256", "kind", "size")}])
    pathlib.Path(ref["path"]).unlink()  # only its pack holds it now
    index = packs.packs_dir(tmp_path) / packs.INDEX_NAME
    journal, hot, rows = index.with_name(index.name + "-journal"), tmp_path / "hot-journal", packs._index_rows

    def stopped(conn, *args):  # its pages reach the file (a small cache), then it stops before COMMIT
        conn.execute("PRAGMA cache_size = 1")
        rows(conn, *args)
        conn.execute("INSERT INTO meta VALUES ('padding', ?)", ("x" * 400_000,))
        hot.write_bytes(journal.read_bytes())  # the journal a crash right here leaves
        raise RuntimeError("stopped before COMMIT")

    monkeypatch.setattr(packs, "_index_rows", stopped)
    with pytest.raises(RuntimeError):
        packs.index_upsert(tmp_path, pack, sidecar)
    monkeypatch.setattr(packs, "_index_rows", rows)
    assert hot.read_bytes()[:8] == bytes.fromhex("d9d505f920a163d7")  # a hot journal: its pages reached the file
    index.unlink()
    journal.write_bytes(hot.read_bytes())
    assert packs.index_owed(tmp_path) and packs.ensure_index(tmp_path)["sidecars"] == 2
    assert _tasks(tmp_path) == {"a", "b"} and packs.blob_bytes(tmp_path, ref) == raw


def _wal_index_with_b(tmp_path, monkeypatch):
    """A WAL index of tasks a and b (b's blob packed only), and that blob's ref and bytes."""
    import pathlib

    from tests.test_evidence_packs import _blob

    use_journal(monkeypatch, "WAL")
    monkeypatch.setattr(packs, "index_tier", lambda _root: store.TIER_ENFORCED)
    _publish(tmp_path, "a")
    packs.ensure_index(tmp_path)
    raw = b'"the second generation"'
    ref = _blob(tmp_path, raw)
    pack, sidecar = packs.write_pack(tmp_path, "b", 1, [{key: ref[key] for key in ("sha256", "kind", "size")}])
    pathlib.Path(ref["path"]).unlink()  # only its pack holds it now
    index = packs.packs_dir(tmp_path) / packs.INDEX_NAME
    return index, index.with_name(index.name + "-wal"), ref, raw, (pack, sidecar)


def _killed_before_checkpoint(index, wal, write):
    """Run ``write`` in one transaction of a WAL writer that never checkpoints, then leave the main file and its
    WAL as the writer killed right after COMMIT leaves them (closing would checkpoint them together)."""
    with contextlib.closing(store.connect(index, store.TIER_ENFORCED)) as conn:
        conn.execute("PRAGMA wal_autocheckpoint = 0")
        with store.transaction(conn, write=True):
            write(conn)
        main, log = index.read_bytes(), wal.read_bytes()
    store.close_connections()
    index.write_bytes(main)
    wal.write_bytes(log)


@pytest.mark.parametrize("cut", ["rename", "shared-memory"])
def test_an_interrupted_publication_leaves_the_index_missing_never_the_old_file_without_its_wal(tmp_path, monkeypatch, cut):
    """A generation committed only in the old file's WAL (its writer killed before the checkpoint), and a rebuild the
    pass ordered on its own failure to open the file (no mark): an interrupted publication must never leave the old
    file without its WAL, which looks usable and answers that generation absent. The old file goes first, then its
    journals, then the rename: interrupted at the rename, or earlier where the old file's shared memory cannot be
    removed once its WAL is gone (another program holds it), the index is missing and owed, a read by sha is unknown
    now (never absent), and the next pass publishes every generation."""
    import pathlib

    index, wal, ref, raw, (pack, sidecar) = _wal_index_with_b(tmp_path, monkeypatch)
    _killed_before_checkpoint(index, wal, lambda conn: packs._index_rows(conn, pack, sidecar))
    valid, replace, unlink = packs._index_valid, packs.replace_atomic, pathlib.Path.unlink

    def stop(src, dst, *args, **kwargs):
        if pathlib.Path(dst) == index:
            raise KeyboardInterrupt("publication interrupted")
        return replace(src, dst, *args, **kwargs)

    def held(self, *args, **kwargs):
        if self.name == index.name + "-shm":
            raise KeyboardInterrupt("publication interrupted")
        return unlink(self, *args, **kwargs)

    with monkeypatch.context() as patch:  # only the pass's own checks fail: no reader marked anything
        patch.setattr(packs, "_index_valid", lambda *args, reader=False, **kwargs: reader and valid(*args, reader=True, **kwargs))
        if cut == "rename":
            patch.setattr(packs, "replace_atomic", stop)
        else:
            patch.setattr(pathlib.Path, "unlink", held)
        with pytest.raises(KeyboardInterrupt, match="publication interrupted"):
            packs.ensure_index(tmp_path)
    with pytest.raises(packs.EvidenceUnavailable):  # unknown now, never absent
        packs.blob_bytes(tmp_path, ref)
    assert packs.index_owed(tmp_path) and packs.ensure_index(tmp_path)["sidecars"] == 2
    assert _tasks(tmp_path) == {"a", "b"} and packs.blob_bytes(tmp_path, ref) == raw


def test_a_stale_wal_beside_a_missing_index_never_rolls_into_the_rebuilt_one(tmp_path, monkeypatch):
    """The WAL of a writer killed before its checkpoint, its main file then gone: the pass rebuilds from the
    sidecars, and that WAL never rolls into the new file: every pack and member stays, the blob reads by its sha."""
    index, wal, ref, raw, (pack, sidecar) = _wal_index_with_b(tmp_path, monkeypatch)
    packs.index_upsert(tmp_path, pack, sidecar)
    _killed_before_checkpoint(index, wal, lambda conn: [conn.execute(f"DELETE FROM {table}") for table in ("members", "packs")])
    index.unlink()
    assert packs.index_owed(tmp_path) and packs.ensure_index(tmp_path)["sidecars"] == 2
    with packs.open_index(tmp_path) as conn:
        counts = [conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in ("packs", "members")]
    assert counts == [2, 2] and packs.blob_bytes(tmp_path, ref) == raw


@pytest.mark.parametrize("budget", [0.25, None, 10.0], ids=["slice", "ordinary", "larger-budget"])
def test_name_lock_wait_respects_budget_and_ordinary_wait_still_succeeds(root, monkeypatch, budget):
    _publish(root, "first")
    packs.ensure_index(root)
    assert _tasks(root) == {"first"}
    held, release = threading.Event(), threading.Event()
    original = store.name_lock
    waits, failures = [], []

    def hold():
        try:
            with original(root, packs.INDEX_LOCK_NAME, timeout_sec=0):
                held.set()
                assert release.wait(10)
        except BaseException as exc:
            failures.append(exc)

    @contextlib.contextmanager
    def observed(*args, **kwargs):
        waits.append(kwargs["timeout_sec"])
        with original(*args, **kwargs):
            yield

    thread = threading.Thread(target=hold)
    thread.start()
    timer = None
    try:
        assert held.wait(5)
        monkeypatch.setattr(store, "name_lock", observed)
        if budget != 0.25:
            timer = threading.Timer(0.4, release.set)
            timer.start()
        begun = time.monotonic()
        with store.acquisition_budget(budget) if budget is not None else contextlib.nullcontext():
            if budget == 0.25:
                with pytest.raises(store.StoreBusy):
                    _tasks(root)
                assert time.monotonic() - begun < 1.0
            else:
                assert _tasks(root) == {"first"}
                assert time.monotonic() - begun >= 0.3
        assert waits == [0.25 if budget == 0.25 else packs.INDEX_WAIT_SEC]
    finally:
        release.set()
        thread.join(5)
        if timer is not None:
            timer.cancel()
            timer.join(5)
    assert not thread.is_alive() and not failures


def test_busy_upsert_keeps_existing_index_and_retries_successfully(root):
    _publish(root, "first")
    packs.ensure_index(root)
    assert _tasks(root) == {"first"}
    late_path, late = _publish(root, "late")
    path = packs.packs_dir(root) / packs.INDEX_NAME
    before = path.read_bytes(), store.file_identity(path)
    with store.name_lock(root, packs.INDEX_LOCK_NAME, timeout_sec=0), store.acquisition_budget(0):
        with pytest.raises(store.StoreBusy):
            packs.index_upsert(root, late_path, late)
    assert (path.read_bytes(), store.file_identity(path)) == before
    packs.index_upsert(root, late_path, late)
    assert _tasks(root) == {"first", "late"}


def test_pack_publication_obeys_index_lock_and_leaves_its_generation_free(root):
    """A pack and its sidecar publish under one hold of the index lock: a lock held past the wait
    publishes neither (never a pack without its sidecar, no scratch left), so the retry takes the same
    generation; a free lock publishes the pair as before."""
    directory = packs.packs_dir(root)
    with store.name_lock(root, packs.INDEX_LOCK_NAME, timeout_sec=0), store.acquisition_budget(0):
        with pytest.raises(store.StoreBusy):
            _publish(root, "first")
    assert list(directory.iterdir()) == [] and list(packs._task_sidecar_names(root, "first")) == []
    path, sidecar = _publish(root, "first")
    assert sidecar["generation"] == 1 and sorted(p.name for p in directory.iterdir()) == ["first.members.json", "first.xz"]
    packs.verify_pack(path, sidecar)
    packs.ensure_index(root)
    assert _tasks(root) == {"first"}


def test_index_access_checks_o1_facts_never_the_whole_file(root, monkeypatch):
    """Writing the cache and reading it after another writer's commit run no whole-file check (each
    ran one ``PRAGMA quick_check`` before: the bytes this process had validated changed) and build
    nothing: the header names the tier, the meta row the schema, a damaged page its own SQLite error."""
    _publish(root, "first")
    packs.ensure_index(root)  # the packing pass's builder leaves a cache
    index = packs.packs_dir(root) / packs.INDEX_NAME
    built, statements, connect = store.file_identity(index), [], store.connect

    def traced(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(store, "connect", traced)
    late_path, late = _publish(root, "late")
    packs.index_upsert(root, late_path, late)
    with contextlib.closing(store.connect(index, packs.index_tier(root))) as other:  # another process's commit
        with store.transaction(other, write=True):
            other.execute("INSERT OR REPLACE INTO swept VALUES ('elsewhere', '[]')")
    assert _tasks(root) == {"first", "late"}
    checks = [sql for sql in statements if sql.upper().startswith(("PRAGMA QUICK_CHECK", "PRAGMA INTEGRITY_CHECK"))]
    assert statements and not checks, checks
    assert store.file_identity(index) == built


def test_indexing_a_recorded_generation_again_is_keyed_and_restores_a_lost_member(root, monkeypatch):
    """A generation is immutable, so its rows go in by their keys: indexing it again scans no table (a
    delete by task and generation scanned every member, whose key leads with the sha), refreshes the
    ``verified_at`` of its ``packs`` row, brings back a member row the cache lost and adds none twice."""
    path, sidecar = _publish(root, "first")
    packs.ensure_index(root)  # the pass's one rebuild, before its writer (``index_upsert``)
    packs.index_upsert(root, path, {**sidecar, "verified_at": "v1"})
    index = packs.packs_dir(root) / packs.INDEX_NAME
    with contextlib.closing(store.connect(index, packs.index_tier(root))) as conn:
        with store.transaction(conn, write=True):
            conn.execute("DELETE FROM members")
    statements, connect = [], store.connect

    def traced(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(store, "connect", traced)
    packs.index_upsert(root, path, {**sidecar, "verified_at": "v2"})
    packs.index_upsert(root, path, {**sidecar, "verified_at": "v2"})
    packs.index_upsert(root, path, sidecar)  # receipt recovery only, no new verification
    monkeypatch.setattr(store, "connect", connect)
    writes = [sql for sql in statements if sql.split()[0].upper() in {"INSERT", "DELETE", "UPDATE", "REPLACE"}]
    with contextlib.closing(store.connect(index, packs.index_tier(root))) as conn:
        plans = [row[-1] for sql in writes for row in conn.execute("EXPLAIN QUERY PLAN " + sql)]
        assert writes and not [plan for plan in plans if plan.startswith("SCAN")], plans
        assert [row[0] for row in conn.execute("SELECT verified_at FROM packs")] == ["v2"]
        assert conn.execute("SELECT count(*) FROM members").fetchone()[0] == len(sidecar["members"]) == 1


def test_valid_cache_avoids_sidecar_reads_and_an_open_never_rebuilds(root, monkeypatch):
    _publish(root, "first")
    packs.ensure_index(root)
    assert _tasks(root) == {"first"}
    monkeypatch.setattr(packs, "list_sidecars", lambda *a, **kw: pytest.fail("unexpected sidecar scan"))
    assert _tasks(root) == {"first"} and packs.ensure_index(root) is None
    with packs.open_index(root, wait_sec=0) as conn:
        assert conn.execute("SELECT count(*) FROM packs").fetchone()[0] == 1
    (packs.packs_dir(root) / packs.INDEX_NAME).unlink()
    with pytest.raises(packs.EvidenceUnavailable, match="awaits the packing pass"):
        with packs.open_index(root, wait_sec=0):
            pytest.fail("missing index was opened")
    assert not (packs.packs_dir(root) / packs.INDEX_NAME).exists() and packs.index_owed(root)


@pytest.mark.parametrize("failure", ["disk", "lock"])
def test_maintenance_rebuild_defers_until_the_publication_blocker_moves(root, monkeypatch, failure):
    _publish(root, "archived")
    index = packs.packs_dir(root) / packs.INDEX_NAME
    original = b"not an index; packs are still authoritative"
    index.write_bytes(original)
    (index.parent / packs.DAMAGED_MARK).touch()
    terminal = evidence_packer.terminal_revision(root)
    maintenance_jobs.record(root, "evidence_packing", terminal=terminal, census=terminal, quiet=True, pending=[])
    monkeypatch.setattr(packs, "_index_wait", lambda *_: 0)
    free, builds = [4 * 1024 * 1024], []
    original_usage, listing, replace = shutil.disk_usage, packs.list_sidecars, packs.replace_atomic
    monkeypatch.setattr(shutil, "disk_usage", lambda path: original_usage(path)._replace(free=free[0]))

    with ExitStack() as lock:
        def counted(*args, **kwargs):
            builds.append(1)
            yield from listing(*args, **kwargs)
            if failure == "lock" and len(builds) == 1:
                lock.enter_context(store.name_lock(root, packs.INDEX_LOCK_NAME, timeout_sec=0))

        def publish(src, dst, *args, **kwargs):
            if failure == "disk" and dst == index and free[0] < 5 * 1024 * 1024:
                raise OSError(errno.ENOSPC, "injected publication failure")
            return replace(src, dst, *args, **kwargs)

        monkeypatch.setattr(packs, "list_sidecars", counted)
        monkeypatch.setattr(packs, "replace_atomic", publish)
        result = maintenance.run(root)
        assert result["jobs"]["evidence_packing"]["state"] == "pending"
        assert index.read_bytes() == original and builds == [1]
        # Another real maintenance pass can complete without unblocking packing.
        maintenance_jobs.record(root, "sqlite_analyze", state="pending")
        assert maintenance.run_job(root, "sqlite_analyze")["state"] == "done"
        assert "evidence_packing" not in maintenance.due(root)
        assert maintenance.run_job(root, "evidence_packing") is None
        assert builds == [1] and packs.index_owed(root)
        row = maintenance_jobs.job(root, "evidence_packing")
        assert row["census"] == terminal
        if failure == "disk":
            assert row["index_retry"]["retry_free"] > free[0] + 31
            for jitter in (1, 11, -8, 27):
                free[0] += jitter
                for _ in range(3):
                    assert "evidence_packing" not in maintenance.due(root, lane="packing")
                    assert maintenance.run_job(root, "evidence_packing") is None
                assert builds == [1]

    free[0] += 1024 * 1024
    assert "evidence_packing" in maintenance.due(root)
    assert maintenance.run_job(root, "evidence_packing")["state"] == "done"
    assert builds == [1, 1] and _tasks(root) == {"archived"}
    assert evidence_packer.terminal_revision(root) == terminal
    assert "evidence_packing" not in maintenance.due(root)


@pytest.mark.parametrize("lifecycle", ["boot", "switch"])
def test_lifecycle_demotes_an_index_on_main_and_retained_child_without_rebuilding(tmp_path, monkeypatch, lifecycle):
    child = tmp_path / "state/headless_tasks/child/data"
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "WAL")
    for drive in (tmp_path, child):
        store_import.ensure_current_store(drive, with_children=False)
        _publish(drive, "kept")
        packs.ensure_index(drive)  # setup: the previous runtime published this index
    paths = [packs.packs_dir(drive) / packs.INDEX_NAME for drive in (tmp_path, child)]
    assert all(store.wal_file(path) for path in paths)
    inodes = [path.stat().st_ino for path in paths]
    store.close_connections()
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    monkeypatch.setattr(packs, "list_sidecars", lambda *_a, **_kw: pytest.fail("startup rebuilt the index"))
    if lifecycle == "boot":
        store_import.ensure_current_store(tmp_path, initialize_journal=True)
    else:
        assert store_switch._hand_off_stores(tmp_path) == ""
    assert [path.stat().st_ino for path in paths] == inodes
    for drive, path in zip((tmp_path, child), paths):
        assert not store.wal_file(path) and _tasks(drive) == {"kept"}
        assert not packs.index_owed(drive)
        with closing(store.connect(store.store_path(drive), store.TIER_ENFORCED)) as conn:
            assert conn.execute("SELECT count(*) FROM tasks").fetchone()[0] == 0


def _two_wal_drives(tmp_path, monkeypatch):
    child = tmp_path / "state/headless_tasks/child/data"
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "WAL")
    for drive in (tmp_path, child):
        store_import.ensure_current_store(drive, with_children=False)
        _publish(drive, "kept")
        packs.ensure_index(drive)
    store.close_connections()
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    return child


@pytest.mark.parametrize("failure", ["damaged", "lock"])
def test_a_switch_hands_off_past_an_index_it_cannot_demote_and_owes_its_rebuild(tmp_path, monkeypatch, failure):
    """A rebuildable cache never refuses Restore, Update or a rollback: an index it cannot hand off (damaged, or its
    lock held) is only marked owed, its file kept, on the main root and the retained child alike."""
    child = _two_wal_drives(tmp_path, monkeypatch)
    handoff = store.prepare_handoff

    def malformed(path, *args, **kwargs):
        if pathlib.Path(path).name == packs.INDEX_NAME:
            raise sqlite3.DatabaseError("database disk image is malformed")
        return handoff(path, *args, **kwargs)

    if failure == "damaged":
        monkeypatch.setattr(store, "prepare_handoff", malformed)
    else:
        monkeypatch.setattr(packs, "INDEX_WAIT_SEC", 0)
    with ExitStack() as held:
        if failure == "lock":
            for drive in (tmp_path, child):
                held.enter_context(store.name_lock(drive, packs.INDEX_LOCK_NAME, timeout_sec=0))
        assert store_switch._hand_off_stores(tmp_path) == ""
    for drive in (tmp_path, child):
        assert packs.index_owed(drive) and (packs.packs_dir(drive) / packs.INDEX_NAME).exists()
        with closing(store.connect(store.store_path(drive), store.TIER_ENFORCED)) as conn:
            assert conn.execute("SELECT count(*) FROM tasks").fetchone()[0] == 0


def test_a_space_witness_measures_the_failure_and_holds_only_beside_the_index_it_left(root, monkeypatch):
    _publish(root, "kept")
    packs.ensure_index(root)
    index = packs.packs_dir(root) / packs.INDEX_NAME
    with closing(store.connect(index, packs.index_tier(root))) as conn, store.transaction(conn, write=True):
        conn.execute("UPDATE meta SET value='1' WHERE key='schema_version'")  # an older body's cache, unmarked
    store.close_connections()
    assert not packs.index_owed(root)
    free, usage, replace = [10 * 1024**3], shutil.disk_usage, packs.replace_atomic
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(path)._replace(free=free[0]))

    def full(src, dst, *args, **kwargs):
        if dst == index:
            free[0] = 4096  # another writer holds the disk at this moment
            raise OSError(errno.ENOSPC, "injected")
        return replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(packs, "replace_atomic", full)
    with pytest.raises(packs.IndexRebuildBlocked) as blocked:
        packs.ensure_index(root)
    retry = blocked.value.retry
    assert retry["free"] == 4096 and 4096 < retry["retry_free"] < 4096 + 1024**2
    assert packs.index_owed(root)  # the debt outlives the process that failed
    free[0] = retry["retry_free"] - 1
    assert packs.index_retry_blocked(root, retry)
    free[0] = 10 * 1024**3 - 1024**2  # less than before the build, more than it needs
    assert not packs.index_retry_blocked(root, retry)

    monkeypatch.setattr(packs, "replace_atomic", replace)
    assert packs.ensure_index(root)["sidecars"] == 1 and not packs.index_owed(root)
    free[0] = 4096  # full again; the pass that rebuilt was killed before its row cleared the witness
    assert not packs.index_retry_blocked(root, retry)  # the index it measured beside is gone
    (root / "observability/calls/waiting").mkdir(parents=True)
    row = {"index_retry": retry, "quiet": False, "packet_reader_backfill": True}
    assert maintenance._packing_due(root, row, {"revision": None}, child=False)


def test_the_pass_owes_a_refused_write_once_and_never_rebuilds_per_pack(root, monkeypatch):
    _publish(root, "first")
    packs.ensure_index(root)
    (packs.packs_dir(root) / packs.DAMAGED_MARK).touch()
    with monkeypatch.context() as patch:
        patch.setattr(packs, "list_sidecars", lambda *_a, **_kw: pytest.fail("the pass rebuilt per pack"))
        path, sidecar = _publish(root, "second")
        packs.index_upsert(root, path, sidecar)  # owed: no rows, no rebuild, no error
    assert packs.index_owed(root)
    assert packs.ensure_index(root)["sidecars"] == 2 and _tasks(root) == {"first", "second"}


def test_only_a_confirmed_debt_counts_as_written_and_the_cache_is_never_removed_for_it(root, monkeypatch):
    """The pass's writer owes a rebuild only for SQLite's damage verdict, and only once its mark is confirmed; a full
    cache is no debt: the write raises (the caller keeps its receipt), unmarked, every earlier row still answering."""
    _publish(root, "first")
    packs.ensure_index(root)
    index = packs.packs_dir(root) / packs.INDEX_NAME
    path, sidecar = _publish(root, "second")

    def refused(error):
        def write(*_args):
            raise error
        return write

    for error in (sqlite3.IntegrityError("UNIQUE constraint failed"), sqlite3.OperationalError("database or disk is full")):
        with monkeypatch.context() as patch:  # any other failure, a full cache among them, is raised and owes nothing
            patch.setattr(packs, "_index_rows", refused(error))
            before = index.read_bytes()
            with pytest.raises(type(error)):
                packs.index_upsert(root, path, sidecar)
        assert index.read_bytes() == before and not packs.index_owed(root) and _tasks(root) == {"first"}
    touch = pathlib.Path.touch

    def read_only(self, *args, **kwargs):
        if self.name == packs.DAMAGED_MARK:
            raise PermissionError(13, "read-only volume")
        return touch(self, *args, **kwargs)

    damaged = sqlite3.DatabaseError("database disk image is malformed")
    with monkeypatch.context() as patch:  # damaged, but the debt cannot be confirmed: raised, the cache kept
        patch.setattr(packs, "_index_rows", refused(damaged))
        patch.setattr(pathlib.Path, "touch", read_only)
        before = index.read_bytes()
        with pytest.raises(sqlite3.DatabaseError):
            packs.index_upsert(root, path, sidecar)
        assert index.read_bytes() == before and not packs.index_owed(root)
    with monkeypatch.context() as patch:
        patch.setattr(packs, "_index_rows", refused(damaged))
        packs.index_upsert(root, path, sidecar)
    assert packs.index_owed(root) and index.exists()


def test_a_marked_index_answers_no_read_by_sha_alone_while_the_task_s_own_sidecars_do(root):
    from tests.test_evidence_packs import _blob

    raw = b'"marked"'
    ref = _blob(root, raw)
    packs.write_pack(root, "t", 1, [{key: ref[key] for key in ("sha256", "kind", "size")}])
    packs.ensure_index(root)
    pathlib.Path(ref["path"]).unlink()
    assert packs.blob_bytes(root, ref) == raw
    (packs.packs_dir(root) / packs.DAMAGED_MARK).touch()
    with pytest.raises(packs.EvidenceUnavailable):
        packs.blob_bytes(root, ref)
    assert packs.blob_bytes(root, ref, task_id="t") == raw
    assert packs.ensure_index(root)["sidecars"] == 1 and packs.blob_bytes(root, ref) == raw


def _owed_child(tmp_path):
    child = tmp_path / "state/headless_tasks/child/data"
    for drive in (tmp_path, child):
        store_import.ensure_current_store(drive, with_children=False)
        _publish(drive, "kept")
        packs.ensure_index(drive)
    (packs.packs_dir(child) / packs.DAMAGED_MARK).touch()  # boot could not demote it in time
    store_journal.prepare_children(tmp_path)
    return child


def test_boot_records_an_owed_child_index_and_the_parent_lane_rebuilds_it_at_that_address(tmp_path, monkeypatch):
    child = _owed_child(tmp_path)
    assert set(obligations.members(tmp_path, evidence_packer.CHILD_INDEX)) == {"state/headless_tasks/child/data"}
    assert evidence_packer.child_index_due(tmp_path) and not packs.index_owed(tmp_path)
    assert maintenance.due(tmp_path, lane="packing") == ["evidence_packing"]
    with pytest.raises(packs.EvidenceUnavailable):
        _tasks(child)
    claimed, lock = [], store.name_lock

    def name_lock(drive, name, **kwargs):
        if name == "packs_sweep.lock":
            claimed.append(pathlib.Path(drive).resolve())
        return lock(drive, name, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(store, "name_lock", name_lock)
        assert maintenance.run(tmp_path, lane="packing")["jobs"]["evidence_packing"]["state"] == "done"
    assert claimed == [tmp_path.resolve(), child.resolve()]  # the parent gets its turn before the child backlog
    assert _tasks(child) == {"kept"} and not packs.index_owed(child)
    assert not evidence_packer.child_index_due(tmp_path)
    assert not obligations.members(tmp_path, evidence_packer.CHILD_INDEX)


def test_a_child_s_own_packer_holds_its_record_and_an_unrecognized_address_owes_nothing(tmp_path, monkeypatch):
    child = _owed_child(tmp_path)
    outside = tmp_path / "elsewhere"
    (outside / "data" / packs.PACKS_REL).mkdir(parents=True)
    foreign = ["task_drives/../elsewhere", "/etc", "state/headless_tasks/child"]
    with contextlib.suppress(OSError, NotImplementedError):  # a Windows account may not make links
        (tmp_path / "state/headless_tasks/linked").mkdir()
        (tmp_path / "state/headless_tasks/linked/data").symlink_to(outside / "data", target_is_directory=True)
        foreign.append("state/headless_tasks/linked/data")
    witness = {"retry": {"kind": "space", "device": 1, "free": 1, "retry_free": 2, "index": None}}
    for address in foreign:
        obligations.add(tmp_path, evidence_packer.CHILD_INDEX, address, witness)
    folder = evidence_index_retry.file_identity(packs.packs_dir(child))
    address = "state/headless_tasks/child/data"
    obligations.add(tmp_path, evidence_packer.CHILD_INDEX, address, {"retry": {"kind": "fault", "folder": folder}})
    with monkeypatch.context() as patch:  # an address is accepted before anything is read there, its witness included
        patch.setattr(packs, "index_retry_blocked", lambda drive, _retry: pytest.fail(f"read an unaccepted address: {drive}"))
        assert evidence_packer.child_index_due(tmp_path)  # the proven child is held: the others are due, to be retired
    obligations.add(tmp_path, evidence_packer.CHILD_INDEX, address, {})
    with store.name_lock(child, "packs_sweep.lock", timeout_sec=0):
        assert evidence_packer.repair_children(tmp_path) == 0
        assert set(obligations.members(tmp_path, evidence_packer.CHILD_INDEX)) == {"state/headless_tasks/child/data"}
        assert not evidence_packer.child_index_due(tmp_path)  # held by the child's own packer
        assert packs.index_owed(child) and not list((outside / "data" / packs.PACKS_REL).iterdir())
    assert evidence_packer.child_index_due(tmp_path)
    assert evidence_packer.repair_children(tmp_path) == 1 and _tasks(child) == {"kept"}


def test_a_child_that_cannot_be_opened_now_keeps_its_record_and_starts_nothing(tmp_path, monkeypatch):
    """A refusal is unknown, never absence: the debt stays as it was, no pass is spawned for it, and the first look
    that can open the layout returns it. A layout proven gone owes nothing."""
    from ouroboros import confined_files

    child = _owed_child(tmp_path)
    owed = obligations.members(tmp_path, evidence_packer.CHILD_INDEX)
    with monkeypatch.context() as patch:
        def refused(*_args, **_kwargs):
            raise PermissionError(13, "not now")

        patch.setattr(confined_files, "confined_directory", refused)
        assert not evidence_packer.child_index_due(tmp_path)
        assert evidence_packer.repair_children(tmp_path) == 0
    assert obligations.members(tmp_path, evidence_packer.CHILD_INDEX) == owed and packs.index_owed(child)
    assert evidence_packer.child_index_due(tmp_path)
    child.rename(tmp_path / "gone")
    assert evidence_packer.child_index_due(tmp_path) and evidence_packer.repair_children(tmp_path) == 0
    assert not obligations.members(tmp_path, evidence_packer.CHILD_INDEX)


def test_boot_records_a_child_through_any_spelling_of_the_root(tmp_path):
    root = tmp_path / "real"
    child = root / "state/headless_tasks/child/data"
    for drive in (root, child):
        store_import.ensure_current_store(drive, with_children=False)
        _publish(drive, "kept")
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(root, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("links are unavailable here")
    store_journal.prepare_children(alias)
    assert set(obligations.members(root, evidence_packer.CHILD_INDEX)) == {"state/headless_tasks/child/data"}


def test_first_sha_lookup_enrolls_child_old_schema_without_reboot(tmp_path, monkeypatch):
    from ouroboros.install_identity import acting_as
    from tests.test_evidence_packs import _blob

    child = tmp_path / "state/headless_tasks/child/data"
    with acting_as(tmp_path):
        use_journal(monkeypatch, "PERSIST")
        for drive in (tmp_path, child):
            store_import.ensure_current_store(drive, with_children=False)
        raw = b"sha-only predecessor read"
        ref = _blob(child, raw, kind="txt")
        packs.write_pack(child, "entry", 1, [{key: ref[key] for key in ("sha256", "kind", "size")}])
        packs.ensure_index(child)
        pathlib.Path(ref["path"]).unlink()
        with packs.open_index(child, write=True) as conn:
            conn.execute("UPDATE meta SET value='0' WHERE key='schema_version'")
        store_journal.prepare_children(tmp_path)
        assert not obligations.members(tmp_path, evidence_packer.CHILD_INDEX)
        with monkeypatch.context() as patch:
            patch.setattr(packs, "ensure_index", lambda *_a: pytest.fail("reader rebuilt the index"))
            for _ in range(2):
                with pytest.raises(packs.EvidenceUnavailable):
                    packs.blob_bytes(tmp_path, ref)
                assert set(obligations.members(tmp_path, evidence_packer.CHILD_INDEX)) == {"state/headless_tasks/child/data"}
        assert evidence_packer.repair_children(tmp_path) == 1 and packs.blob_bytes(tmp_path, ref) == raw
        assert not obligations.members(tmp_path, evidence_packer.CHILD_INDEX)


def test_transient_child_rebuild_fault_returns_on_reconcile_with_no_directory_change(tmp_path, monkeypatch):
    child = _owed_child(tmp_path)
    before = evidence_index_retry.file_identity(packs.packs_dir(child))
    with monkeypatch.context() as patch:
        def failed(drive):
            assert drive == child
            raise PermissionError("the file is open")
        patch.setattr(packs, "ensure_index", failed)
        assert evidence_packer.repair_children(tmp_path) == 0
    assert before == evidence_index_retry.file_identity(packs.packs_dir(child))
    assert not evidence_packer.child_index_due(tmp_path)
    assert maintenance.due(tmp_path, lane="packing", retry_child_fault=True) == ["evidence_packing"]
    assert maintenance.run_job(tmp_path, "evidence_packing")["state"] == "done" and _tasks(child) == {"kept"}


def test_a_record_of_unread_sidecars_that_cannot_be_read_now_is_a_fault_never_none(tmp_path, monkeypatch):
    """After a child's rebuild the repair reads what the new index records unread (``sidecar_retry``). An index that
    cannot answer now is a fault witness, never "none": the child's record stays, held from the ordinary look and
    asked again at the retry look, which retires it once the index answers. An index owed its rebuild (the mark) is
    that debt, never this witness."""
    child, address = _owed_child(tmp_path), "state/headless_tasks/child/data"
    fault, real = {"kind": "fault", "class": "OperationalError"}, packs.open_index

    @contextlib.contextmanager
    def refused(drive, **kwargs):
        if pathlib.Path(drive).resolve() == child.resolve():
            raise sqlite3.OperationalError("disk I/O error")
        with real(drive, **kwargs) as conn:
            yield conn

    with monkeypatch.context() as patch:
        patch.setattr(packs, "open_index", refused)
        assert maintenance.run_job(tmp_path, "evidence_packing")["state"] == "pending"  # the child's record waits
        assert evidence_packer.sidecar_retry(child) == fault
        (packs.packs_dir(child) / packs.DAMAGED_MARK).touch()
        assert evidence_packer.sidecar_retry(child) is None
        (packs.packs_dir(child) / packs.DAMAGED_MARK).unlink()
    assert obligations.members(tmp_path, evidence_packer.CHILD_INDEX)[address] == {"retry": fault}
    assert _tasks(child) == {"kept"} and not packs.index_owed(child)
    assert evidence_index_retry.sidecars_read(packs.packs_dir(child), fault, packs.read_sidecar)
    assert not evidence_packer.child_index_due(tmp_path) and evidence_packer.child_index_due(tmp_path, retry_fault=True)
    assert maintenance.due(tmp_path, lane="packing", retry_child_fault=True) == ["evidence_packing"]
    assert maintenance.run_job(tmp_path, "evidence_packing", retry=True)["state"] == "done"
    assert not obligations.members(tmp_path, evidence_packer.CHILD_INDEX)


@pytest.mark.parametrize("stopped", [False, True], ids=["repaired", "stopped"])
def test_a_failed_parent_pass_still_repairs_its_children_and_keeps_its_error_and_owner(tmp_path, monkeypatch, stopped):
    """The parent's pass fails before its census: its retained children's indexes are repaired all the same, after
    the parent's claim, while the row still says ``running``, unless Stop came (the record then waits as it was); the
    row then ends ``pending`` with the parent's error, which is the one raised. Only the runner that owns a
    ``running`` row publishes its end."""
    child, stop, seen = _owed_child(tmp_path), [False], []
    repair = evidence_packer.repair_children

    def failed(*_args, **_kwargs):
        stop[0] = stopped
        raise OSError(5, "parent pass failed")

    def repairing(root, should_stop=None):
        seen.append(maintenance_jobs.job(root, "evidence_packing")["state"])
        return repair(root, should_stop)

    monkeypatch.setattr(evidence_packer, "prepare_sweep", failed)
    monkeypatch.setattr(evidence_packer, "repair_children", repairing)
    with pytest.raises(OSError, match="parent pass failed"):
        maintenance.run_job(tmp_path, "evidence_packing", should_stop=lambda: stop[0])
    row = maintenance_jobs.job(tmp_path, "evidence_packing")
    assert (row["state"], row["last_error"]["class"]) == ("pending", "OSError")
    assert seen == ([] if stopped else ["running"]) and packs.index_owed(child) is stopped
    assert bool(obligations.members(tmp_path, evidence_packer.CHILD_INDEX)) is stopped
    maintenance_jobs.record(tmp_path, "evidence_packing", state="running", runner={"pid": 1, "birth": "another"})
    assert not maintenance_jobs.finish_runner(tmp_path, "evidence_packing", {"pid": os.getpid(), "birth": "mine"}, "done")
    assert maintenance_jobs.job(tmp_path, "evidence_packing")["state"] == "running"


@pytest.mark.parametrize("stop_at", ["between", "during", "after"])
def test_stop_does_not_mark_archives_done_before_the_child_index(tmp_path, monkeypatch, stop_at):
    from ouroboros.storage_removers import place_removers

    child, stopped = _owed_child(tmp_path), False
    name = "evidence_packing"
    packing_pass, repair = maintenance._packing_pass, evidence_packer.repair_children

    def parent_finished(*args):
        nonlocal stopped
        result = packing_pass(*args)
        assert result["state"] == "done"
        stopped = stop_at == "between"
        return result

    def repairing(root, stop):
        nonlocal stopped
        stopped = stop_at == "during"
        rebuilt = repair(root, stop)
        stopped = True
        return rebuilt

    def archives_state():
        return next(item["state"] for item in place_removers(tmp_path, engine=False)["archives"] if item["id"] == name)

    expected = "done" if stop_at == "after" else "pending"
    with monkeypatch.context() as patch:
        patch.setattr(maintenance, "_packing_pass", parent_finished)
        patch.setattr(evidence_packer, "repair_children", repairing)
        assert maintenance.run_job(tmp_path, name, should_stop=lambda: stopped)["state"] == expected
    assert archives_state() == expected
    row = maintenance_jobs.job(tmp_path, name)
    assert row["census"] == row["terminal"] and row["cursor"] is None
    if expected == "pending":
        assert packs.index_owed(child) and maintenance.due(tmp_path, lane="packing") == [name]
        assert maintenance.run_job(tmp_path, name)["state"] == "done"
    assert archives_state() == "done" and _tasks(child) == {"kept"}
    assert not obligations.members(tmp_path, evidence_packer.CHILD_INDEX)


def test_held_child_keeps_the_completed_parent_pass_pending_without_stop(tmp_path):
    from ouroboros.server_liveness import job_facts
    from ouroboros.storage_removers import place_removers

    child, name = _owed_child(tmp_path), "evidence_packing"
    with store.name_lock(child, "packs_sweep.lock", timeout_sec=0):
        assert maintenance.run_job(tmp_path, name)["state"] == "pending"
        row = maintenance_jobs.job(tmp_path, name)
        assert row["census"] == row["terminal"] and row["cursor"] is None
        assert job_facts(tmp_path)[name]["state"] == "pending"
        assert next(item["state"] for item in place_removers(tmp_path, engine=False)["archives"]
                    if item["id"] == name) == "pending"
        assert maintenance.due(tmp_path, lane="packing") == []
    assert maintenance.due(tmp_path, lane="packing") == [name]
    assert maintenance.run_job(tmp_path, name)["state"] == "done" and _tasks(child) == {"kept"}


def test_a_runner_that_lost_its_row_while_repairing_leaves_the_later_runner_s_row_as_that_runner_wrote_it(tmp_path,
                                                                                                         monkeypatch):
    """The parent's error is written while its own claim holds, never after: a later runner that takes the claim and
    the row while this one repairs its children (its pass forgets the row's ``last_error`` and says ``running`` as its
    own) keeps that row as it wrote it, neither given this runner's error nor ended by it; the error is still raised."""
    _owed_child(tmp_path)
    later, claims, write = {"pid": 1, "birth": "later"}, [], maintenance._last_error

    def failed(*_args, **_kwargs):
        raise OSError(5, "parent pass failed")

    def recorded(root, name, exc):
        claims.append((pathlib.Path(root) / "state" / "packs_sweep.lock").exists())
        write(root, name, exc)

    def taken(root, should_stop=None):
        with evidence_packer.claim_sweep(root), store.open_store(root, write=True) as txn:
            maintenance_jobs.forget_in(txn, "evidence_packing", "last_error")
            maintenance_jobs.record_in(txn, "evidence_packing", state="running", runner=later)

    monkeypatch.setattr(evidence_packer, "prepare_sweep", failed)
    monkeypatch.setattr(maintenance, "_last_error", recorded)
    monkeypatch.setattr(evidence_packer, "repair_children", taken)
    with pytest.raises(OSError, match="parent pass failed"):
        maintenance.run_job(tmp_path, "evidence_packing")
    row = maintenance_jobs.job(tmp_path, "evidence_packing")
    assert claims == [True] and (row["state"], row["runner"]) == ("running", later) and "last_error" not in row


@pytest.mark.parametrize("unusable", ["format", "meta"])
def test_an_index_whose_own_header_or_meta_refuses_the_read_is_rebuilt_with_no_mark_before_it(tmp_path, monkeypatch,
                                                                                               unusable):
    """A file whose own header or meta refuses the O(1) read (a schema format number no SQLite reads, a meta table
    without its key and value) is not this schema: the pass's builder rebuilds it from the sidecars with no mark left
    before it, while a reader marks it and answers unavailable and the pass's writer owes it, neither rebuilding. An
    I/O error or a refused open at that read proves nothing of the file: a read by sha alone is ``unreadable``, never
    ``damaged``, and marks nothing, yet a builder that cannot open it finds its way back to a working index: it
    rebuilds from the sidecars and replaces the file, marking nothing for that unknown."""
    from tests.test_evidence_packs import _blob

    use_journal(monkeypatch, "PERSIST")
    monkeypatch.setattr(packs, "index_tier", lambda _root: store.TIER_ENFORCED)
    raw = b'"kept bytes"'
    ref = _blob(tmp_path, raw)
    pack, sidecar = packs.write_pack(tmp_path, "kept", 1, [{key: ref[key] for key in ("sha256", "kind", "size")}])
    pathlib.Path(ref["path"]).unlink()  # only its pack holds it now
    packs.ensure_index(tmp_path)
    index, mark = packs.packs_dir(tmp_path) / packs.INDEX_NAME, packs.packs_dir(tmp_path) / packs.DAMAGED_MARK

    def spoil():
        if unusable == "format":  # the header's schema format number (offset 44): no SQLite reads one above 4
            with index.open("r+b") as handle:
                handle.seek(44)
                handle.write((5).to_bytes(4, "big"))
        else:
            with closing(store.connect(index, store.TIER_ENFORCED)) as conn:
                conn.executescript("DROP TABLE meta; CREATE TABLE meta (key TEXT PRIMARY KEY, val TEXT)")
        return index.read_bytes()

    connect = store.connect
    for refusal in ("disk I/O error", "unable to open database file"):
        spoiled = spoil()

        def refused(path, *args, refusal=refusal, **kwargs):
            if pathlib.Path(path) == index:
                raise sqlite3.OperationalError(refusal)
            return connect(path, *args, **kwargs)

        with monkeypatch.context() as patch:  # only the old file refuses its opens; the private build does not
            patch.setattr(store, "connect", refused)
            with pytest.raises(packs.EvidenceUnavailable) as unknown:
                packs.blob_bytes(tmp_path, ref)
            assert unknown.value.reason == "unreadable" and not mark.exists() and index.read_bytes() == spoiled
            assert packs.ensure_index(tmp_path)["sidecars"] == 1
        assert index.read_bytes() != spoiled and not mark.exists()
        assert packs.ensure_index(tmp_path) is None and packs.blob_bytes(tmp_path, ref) == raw
    spoiled = spoil()
    with pytest.raises(packs.EvidenceUnavailable) as owed:  # a reader: unavailable and owed, never its own rebuild
        packs.blob_bytes(tmp_path, ref)
    assert owed.value.reason == "damaged" and mark.exists() and index.read_bytes() == spoiled
    mark.unlink()
    packs.index_upsert(tmp_path, pack, sidecar)  # the pass's writer: owed durably, nothing raised
    assert mark.exists() and index.read_bytes() == spoiled


def test_a_sidecar_a_rebuild_could_not_read_is_repaired_by_its_keys_once_it_reads(root, monkeypatch):
    """A usable index missing one sidecar its build recorded unreadable gets that sidecar's rows by their keys once it
    reads again, in place (no second index, no listing), and forgets the name; a recorded fault that names no sidecar
    (an earlier body's index) is the one case a whole rebuild settles."""
    _publish(root, "a")
    _publish(root, "b")
    directory = packs.packs_dir(root)
    sidecar, index = directory / "b.members.json", directory / packs.INDEX_NAME
    good = sidecar.read_bytes()
    sidecar.write_bytes(b"{not json")
    index.unlink(missing_ok=True)
    assert packs.ensure_index(root)["sidecars"] == 1 and _tasks(root) == {"a"}
    assert packs.ensure_index(root) is None  # still unreadable: no rebuild on every pass
    sidecar.write_bytes(good)
    built = evidence_index_retry.file_identity(index)[:2]
    with monkeypatch.context() as patch:
        patch.setattr(packs, "list_sidecars", lambda *_a, **_kw: pytest.fail("a second index was built"))
        assert packs.ensure_index(root) == {"repaired": 1} and _tasks(root) == {"a", "b"}
        assert packs.ensure_index(root) is None
    with closing(store.connect(index, packs.index_tier(root))) as conn:
        recorded = dict(conn.execute(evidence_index_retry.FAULT_SQL).fetchall())
    assert evidence_index_retry.file_identity(index)[:2] == built and evidence_index_retry.recorded_names(recorded) == []
    with closing(store.connect(index, packs.index_tier(root))) as conn:  # an index built before names were recorded
        conn.execute("DELETE FROM meta WHERE key=?", (evidence_index_retry.FAULT_NAMES_KEY,))
        conn.execute("UPDATE meta SET value=? WHERE key='sidecar_errors'", ('["evidence_corrupt: old"]',))
        conn.commit()
    assert packs.ensure_index(root)["sidecars"] == 2 and packs.ensure_index(root) is None


def test_a_child_settled_to_the_trash_before_its_custody_is_taken_is_never_recreated(tmp_path, monkeypatch):
    """Settlement moves a drive only under its owner's custody lock: the repair takes it without waiting (a held
    one defers the child to the reconcile look) and accepts the address again under it, so a drive moved in
    between is retired with its record and nothing, ``state/`` included, appears where it was."""
    from ouroboros import task_custody

    child = _owed_child(tmp_path)
    address = "state/headless_tasks/child/data"
    with task_custody.task_custody_lock(tmp_path, "child", timeout_sec=0) as held:
        assert held
        assert evidence_packer.repair_children(tmp_path) == 0
    assert obligations.members(tmp_path, evidence_packer.CHILD_INDEX)[address]["retry"]["class"] == "CustodyBusy"
    assert packs.index_owed(child) and not evidence_packer.child_index_due(tmp_path)
    assert maintenance.due(tmp_path, lane="packing", retry_child_fault=True) == ["evidence_packing"]
    trash, real = tmp_path / ".trash" / "child-settled", task_custody.task_custody_lock

    def settled_first(parent, owner, **kwargs):
        trash.parent.mkdir(exist_ok=True)
        if child.parent.exists():
            child.parent.rename(trash)  # the settlement that held this lock a moment ago
        return real(parent, owner, **kwargs)

    monkeypatch.setattr(task_custody, "task_custody_lock", settled_first)
    assert evidence_packer.repair_children(tmp_path) == 0
    assert not child.parent.exists() and not obligations.members(tmp_path, evidence_packer.CHILD_INDEX)
    assert not [path.name for path in (trash / "data" / "state").iterdir() if path.name.startswith("packs_")]
    assert packs.index_owed(trash / "data")  # the moved drive was not rebuilt either: nothing was opened there


def test_boot_owes_an_index_of_another_lock_tier_whatever_its_journal_and_readers_say_so(tmp_path, monkeypatch):
    """After a move to another filesystem the index's header names the old tier: readers refuse it as
    ``tier_mismatch`` through every public read, never mark it, never call it damaged; the boot, its canonical
    writer, owes the rebuild on the main root and a retained child alike, rollback journal or WAL, and an
    existing record keeps the cause it waits for."""
    from ouroboros.install_identity import acting_as
    from tests.test_evidence_packs import _blob

    child = tmp_path / "state/headless_tasks/child/data"
    with acting_as(tmp_path):
        for journal in ("PERSIST", "WAL"):
            use_journal(monkeypatch, journal)
            refs = {}
            for drive in (tmp_path, child):
                monkeypatch.setattr(packs, "index_tier", lambda _root: store.TIER_ENFORCED)
                store_import.ensure_current_store(drive, with_children=False)
                (packs.packs_dir(drive) / packs.INDEX_NAME).unlink(missing_ok=True)
                raw = f"{journal} bytes of {drive.name}".encode()
                refs[drive] = (_blob(drive, raw, kind="txt"), raw)
                packs.write_pack(drive, f"t-{journal}", 1, [{k: refs[drive][0][k] for k in ("sha256", "kind", "size")}])
                packs.ensure_index(drive)
                pathlib.Path(refs[drive][0]["path"]).unlink()
            if journal == "WAL":
                assert store.wal_file(packs.packs_dir(tmp_path) / packs.INDEX_NAME)
            monkeypatch.setattr(packs, "index_tier", lambda _root: store.TIER_NAME)  # the new filesystem's
            use_journal(monkeypatch, "PERSIST")  # the name tier keeps a rollback journal
            for drive in (tmp_path, child):
                with pytest.raises(packs.EvidenceUnavailable) as raised:
                    packs.blob_bytes(drive, refs[drive][0])
                assert raised.value.reason == "tier_mismatch"
                with pytest.raises(packs.EvidenceUnavailable) as raised:
                    packs._indexed_placements(drive, "SELECT 1", ())
                assert raised.value.reason == "tier_mismatch" and not packs.index_owed(drive)
            obligations.add(tmp_path, evidence_packer.CHILD_INDEX, "state/headless_tasks/child/data",
                            {"retry": {"kind": "fault", "class": "Kept"}})
            store_journal.prepare_archive(tmp_path)
            store_journal.prepare_children(tmp_path)
            assert packs.index_owed(tmp_path) and packs.index_owed(child)
            assert obligations.members(tmp_path, evidence_packer.CHILD_INDEX)["state/headless_tasks/child/data"] == {
                "retry": {"kind": "fault", "class": "Kept"}}  # boot's enrollment keeps the recorded cause
            obligations.add(tmp_path, evidence_packer.CHILD_INDEX, "state/headless_tasks/child/data", {})
            assert maintenance.run_job(tmp_path, "evidence_packing")["state"] == "done"
            for drive in (tmp_path, child):
                assert packs.blob_bytes(drive, refs[drive][0]) == refs[drive][1] and not packs.index_owed(drive)
                assert store.header_tier(packs.packs_dir(drive) / packs.INDEX_NAME, packs._APPLICATION_ID) == store.TIER_NAME


def _tree(path):
    return sorted(str(entry.relative_to(path)) for entry in path.rglob("*"))


def test_a_link_settled_before_the_first_custody_is_taken_is_never_recreated_at_any_depth(tmp_path, monkeypatch):
    """A recorded address several links deep is accepted link by link, each under its owner's custody (the lock its
    settlement moves it under, which lives one link further out): a held link defers the child; an outer link moved
    to the trash between the observation and the first lock is proven absent under that first lock, so no later lock
    or write recreates it and nothing in the trash changes."""
    from ouroboros import task_custody

    a = tmp_path / "task_drives" / "A"
    b, address = a / "task_drives" / "B", "task_drives/A/task_drives/B/task_drives/C"
    c = b / "task_drives" / "C"
    for drive in (tmp_path, a, b, c):
        store_import.ensure_current_store(drive, with_children=False)
    _publish(c, "kept")

    def owe():
        packs.ensure_index(c)
        (packs.packs_dir(c) / packs.DAMAGED_MARK).touch()
        obligations.add(tmp_path, evidence_packer.CHILD_INDEX, address, {})

    owe()
    with task_custody.task_custody_lock(a, "B", timeout_sec=0) as held:  # B's settlement holds it
        assert held and evidence_packer.repair_children(tmp_path) == 0
    assert obligations.members(tmp_path, evidence_packer.CHILD_INDEX)[address]["retry"]["class"] == "CustodyBusy"
    assert packs.index_owed(c)
    real, calls, moved = task_custody.task_custody_lock, [], []
    monkeypatch.setattr(task_custody, "task_custody_lock",
                        lambda parent, owner, **kwargs: calls.append(owner) or real(parent, owner, **kwargs))
    assert evidence_packer.repair_children(tmp_path) == 1 and calls == ["A", "B", "C"]
    assert _tasks(c) == {"kept"} and not obligations.members(tmp_path, evidence_packer.CHILD_INDEX)
    owe()
    trash, calls[:] = tmp_path / ".trash" / "A-settled", []

    def settled_first(parent, owner, **kwargs):
        if not calls:  # A's settlement moved it after the record was looked at, before the first lock
            trash.parent.mkdir()
            a.rename(trash)
            moved.append(_tree(trash))
        calls.append(owner)
        return real(parent, owner, **kwargs)

    monkeypatch.setattr(task_custody, "task_custody_lock", settled_first)
    assert evidence_packer.repair_children(tmp_path) == 0
    assert calls == ["A"] and not a.exists() and _tree(trash) == moved[0]
    assert not obligations.members(tmp_path, evidence_packer.CHILD_INDEX)
    assert packs.index_owed(trash / "task_drives" / "B" / "task_drives" / "C")  # nothing was opened there


def _unreadable_sidecar(drive, how):
    from tests.test_evidence_packs import _blob

    refs = {}
    for task in ("a", "b"):
        raw = f"{task} bytes kept in {drive.name}".encode()
        ref = _blob(drive, raw, kind="txt")
        packs.write_pack(drive, task, 1, [{key: ref[key] for key in ("sha256", "kind", "size")}])
        pathlib.Path(ref["path"]).unlink()  # only the pack holds them now
        refs[task] = (ref, raw)
    sidecar = packs.packs_dir(drive) / "b.members.json"
    good = sidecar.read_bytes()
    if how == "rewritten":
        sidecar.write_bytes(b"{not json")
    elif how == "chmod":
        sidecar.chmod(0)
    (packs.packs_dir(drive) / packs.INDEX_NAME).unlink(missing_ok=True)
    return sidecar, good, refs


def _waits(read):
    """A read by sha that meets the index's record of an unread sidecar before any copy: the address waits
    (``evidence_unavailable``, ``damaged``), never an absence or that sidecar's corruption, and no copy has a verdict."""
    with pytest.raises(packs.EvidenceUnavailable) as raised:
        read()
    assert (raised.value.reason, raised.value.copy) == ("damaged", ""), raised.value


@pytest.mark.parametrize("how", ["rewritten", "chmod", "changed_in_the_pass", "released"])
@pytest.mark.parametrize("where", ["main", "child"])
def test_a_sidecar_unreadable_at_the_build_returns_by_the_dispatcher_once_it_reads(tmp_path, monkeypatch, where, how):
    """An idle install. The build that met an unreadable sidecar records, in the index, that file's stamp from before
    the read that failed; the job row or the child's record carries it, and while the file stays as it was the
    ordinary look dispatches nothing (no loop). A rewrite or a ``chmod`` changes the stamp, and so does a change made
    while the pass still ran: the ordinary ``maintenance.due`` -> ``run_job`` rebuilds. A refusal is read again, by its
    name alone, at the reconcile cadence's retry look: while it holds that look spawns nothing and a pass that other
    work starts repeats nothing; once released with the file's bytes and stat as they were, the look's child
    (``--retry``, the real dispatch pair) rebuilds the same way. Each time the read by sha returns the exact bytes:
    no task write, restart, deleted index or direct builder call."""
    from ouroboros.install_identity import acting_as
    from tests.test_evidence_packing_mandatory_census import _dispatch

    if how == "chmod" and (os.name == "nt" or os.geteuid() == 0):
        pytest.skip("mode 000 refuses a read only to a POSIX non-root; the simulated refusals run everywhere")
    use_journal(monkeypatch, "PERSIST")
    child_address = "state/headless_tasks/child/data"
    with acting_as(tmp_path):
        store_import.ensure_current_store(tmp_path, with_children=False)
        drive = tmp_path if where == "main" else tmp_path / child_address
        store_import.ensure_current_store(drive, with_children=False)
        sidecar, good, refs = _unreadable_sidecar(drive, how)
        real_read, refusing = packs.read_sidecar, [how in ("released", "changed_in_the_pass")]

        def read_sidecar(path, **kwargs):
            if refusing[0] and path.name == sidecar.name and kwargs.get("raw") is None:
                if how == "changed_in_the_pass":  # the file is replaced by a readable copy while the pass runs
                    refusing[0] = False
                    tmp = path.with_name(".replacing")
                    tmp.write_bytes(good)
                    os.replace(tmp, path)
                raise packs.SidecarCorrupt("evidence_corrupt: refused")
            return real_read(path, **kwargs)

        monkeypatch.setattr(packs, "read_sidecar", read_sidecar)
        if where == "child":
            store_journal.prepare_children(tmp_path)
        for _ in range(1 if how == "changed_in_the_pass" else 2):  # a second pass of an unchanged file: no rebuild
            maintenance.run_job(tmp_path, "evidence_packing")
        assert _tasks(drive) == {"a"}
        with pytest.raises(OSError):  # the index does not have it yet
            packs.blob_bytes(drive, refs["b"][0])
        if where == "main":
            witness = maintenance_jobs.job(tmp_path, "evidence_packing")["sidecar_retry"]
        else:
            witness = obligations.members(tmp_path, evidence_packer.CHILD_INDEX)[child_address]["retry"]
            store_journal.prepare_children(tmp_path)  # a later boot's enrollment keeps the observation
            assert obligations.members(tmp_path, evidence_packer.CHILD_INDEX)[child_address]["retry"] == witness
        assert witness["kind"] == "sidecar" and witness["names"].keys() == {"b.members.json"}
        if how != "changed_in_the_pass":
            assert maintenance.due(tmp_path, lane="packing") == []
        if where == "child" and how == "rewritten":  # damage met since is never held by the sidecar's witness
            (packs.packs_dir(drive) / packs.DAMAGED_MARK).touch()
            assert maintenance.due(tmp_path, lane="packing") == ["evidence_packing"]
            assert maintenance.run_job(tmp_path, "evidence_packing")["state"] == "pending"  # rebuilt, b still waits
            assert not packs.index_owed(drive) and maintenance.due(tmp_path, lane="packing") == []
        retry = how == "released"
        if retry:  # still refused: the retry look reads the name and spawns no child; a pass other work starts repeats nothing
            assert maintenance.due(tmp_path, lane="packing", retry_child_fault=True) == []
            assert _dispatch(tmp_path, monkeypatch, retry=True) == []
            index, repairs, real_repair = packs.packs_dir(drive) / packs.INDEX_NAME, [], evidence_packer._repair_child
            built = index.stat().st_ino
            monkeypatch.setattr(evidence_packer, "_repair_child", lambda *a: repairs.append(a[1]) or real_repair(*a))
            waits = "pending" if where == "child" else "done"  # a child's held record is that run's unfinished part
            assert maintenance._packing_run(tmp_path, lambda: False)["state"] == waits  # the job's own run, unasked
            monkeypatch.setattr(evidence_packer, "_repair_child", real_repair)
            assert repairs == [] and index.stat().st_ino == built and _tasks(drive) == {"a"}
            assert maintenance.due(tmp_path, lane="packing", retry_child_fault=True) == []
            stat = sidecar.stat()
            refusing[0] = False  # released: same bytes, same stat
            assert sidecar.read_bytes() == good and sidecar.stat() == stat
            assert maintenance.due(tmp_path, lane="packing") == []  # the ordinary look stays a stat
            if where == "main":  # a child's run retries its children's records whatever started it
                assert maintenance.run_job(tmp_path, "evidence_packing") is None
        elif how == "rewritten":
            sidecar.write_bytes(good)
        elif how == "chmod":
            sidecar.chmod(0o644)
        assert maintenance.due(tmp_path, lane="packing", retry_child_fault=retry) == ["evidence_packing"]
        assert _dispatch(tmp_path, monkeypatch, retry=retry) == [("--lane", "packing", *(("--retry",) if retry else ()))]
        assert _tasks(drive) == {"a", "b"} and maintenance.due(tmp_path, lane="packing") == []
        for task in ("a", "b"):
            assert packs.blob_bytes(drive, refs[task][0]) == refs[task][1]
        assert not obligations.members(tmp_path, evidence_packer.CHILD_INDEX)
        assert not maintenance_jobs.job(tmp_path, "evidence_packing").get("sidecar_retry")


@pytest.mark.parametrize("where", ["main", "child"])
def test_an_earlier_body_s_index_without_a_sidecar_is_enrolled_by_the_read_by_sha_that_misses_it(tmp_path, monkeypatch,
                                                                                                where):
    """An index an earlier body built records an unread sidecar only in its fault words (``sidecar_errors``: no names,
    no stamps), the job row holds no witness and a retained child's record may be gone. The cache stays usable for all
    else, so a boot owes nothing and no look dispatches. The public read by sha that misses beside that record waits
    (``evidence_unavailable``: the address stays good) and, past the index lock, enrolls the witness of the name those
    words carry: while the file stays refused the reconcile cadence's retry look spawns nothing; once it reads with its
    bytes and stat as they were, the next retry look's child (``--retry``) rebuilds it and the same read returns the
    exact bytes."""
    from ouroboros.install_identity import acting_as
    from tests.test_evidence_packing_mandatory_census import _dispatch

    use_journal(monkeypatch, "PERSIST")
    child_address = "state/headless_tasks/child/data"
    with acting_as(tmp_path):
        store_import.ensure_current_store(tmp_path, with_children=False)
        drive = tmp_path if where == "main" else tmp_path / child_address
        store_import.ensure_current_store(drive, with_children=False)
        sidecar, good, refs = _unreadable_sidecar(drive, "released")
        real_read, refusing = packs.read_sidecar, [True]

        def read_sidecar(path, **kwargs):
            if refusing[0] and path.name == sidecar.name and kwargs.get("raw") is None:
                raise packs.SidecarCorrupt(f"evidence_corrupt: unreadable sidecar {path.name}")  # read_sidecar's words
            return real_read(path, **kwargs)

        monkeypatch.setattr(packs, "read_sidecar", read_sidecar)
        packs.ensure_index(drive)
        with closing(store.connect(packs.packs_dir(drive) / packs.INDEX_NAME, packs.index_tier(drive))) as conn:
            conn.execute("DELETE FROM meta WHERE key IN (?, ?)",
                         (evidence_index_retry.FAULT_NAMES_KEY, evidence_index_retry.STAMPS_KEY))
            conn.commit()  # the meta rows of 06e99c41816a's build
            assert {row[0] for row in conn.execute("SELECT key FROM meta")} == {"schema_version", "built_at",
                                                                                  "sidecar_errors"}
        store_journal.prepare_archive(tmp_path)
        store_journal.prepare_children(tmp_path)  # the boot after the update
        assert not packs.index_owed(drive) and not obligations.members(tmp_path, evidence_packer.CHILD_INDEX)
        assert not (maintenance_jobs.job(tmp_path, "evidence_packing") or {}).get("sidecar_retry")
        assert maintenance.due(tmp_path, lane="packing") == [] == maintenance.due(tmp_path, lane="packing",
                                                                                  retry_child_fault=True)
        assert packs.blob_bytes(drive, refs["a"][0]) == refs["a"][1]  # what it indexed answers as before
        _waits(lambda: packs.blob_bytes(drive, refs["b"][0]))
        if where == "main":
            witness = maintenance_jobs.job(tmp_path, "evidence_packing")["sidecar_retry"]
        else:
            witness = obligations.members(tmp_path, evidence_packer.CHILD_INDEX)[child_address]["retry"]
        assert witness["kind"] == "sidecar" and witness["names"].keys() == {"b.members.json"}
        assert maintenance.due(tmp_path, lane="packing") == [] == maintenance.due(tmp_path, lane="packing",
                                                                                  retry_child_fault=True)
        assert _dispatch(tmp_path, monkeypatch, retry=True) == []  # still refused: no child for it
        index = packs.packs_dir(drive) / packs.INDEX_NAME
        built = index.stat().st_ino
        waits = "pending" if where == "child" else "done"  # a child's held record is that run's unfinished part
        assert maintenance._packing_run(tmp_path, lambda: False)["state"] == waits  # a pass other work starts
        assert index.stat().st_ino == built and _tasks(drive) == {"a"}  # no rebuild that could not add the file
        stat = sidecar.stat()
        refusing[0] = False  # released: same bytes, same stat
        assert sidecar.read_bytes() == good and sidecar.stat() == stat
        assert maintenance.due(tmp_path, lane="packing") == []  # the ordinary look stays a stat
        assert _dispatch(tmp_path, monkeypatch, retry=True) == [("--lane", "packing", "--retry")]
        assert _tasks(drive) == {"a", "b"}
        for task in ("a", "b"):
            assert packs.blob_bytes(drive, refs[task][0]) == refs[task][1]
        assert maintenance.due(tmp_path, lane="packing") == [] and not obligations.members(tmp_path,
                                                                                            evidence_packer.CHILD_INDEX)
        assert not maintenance_jobs.job(tmp_path, "evidence_packing").get("sidecar_retry")


@pytest.mark.parametrize("where", ["main", "child"])
def test_a_sidecar_changed_but_still_unreadable_is_witnessed_again_and_starts_one_pass(tmp_path, monkeypatch, where):
    """A sidecar the build could not read is rewritten, still unreadable: its changed stamp is due once, and that
    pass, finding it still unreadable, records the file as it is now (in the index, so in the job row's witness or
    the child's record): the lane rests instead of passing again and again. Its good bytes then rebuild it."""
    from ouroboros.install_identity import acting_as

    use_journal(monkeypatch, "PERSIST")
    child_address = "state/headless_tasks/child/data"
    with acting_as(tmp_path):
        store_import.ensure_current_store(tmp_path, with_children=False)
        drive = tmp_path if where == "main" else tmp_path / child_address
        store_import.ensure_current_store(drive, with_children=False)
        sidecar, good, refs = _unreadable_sidecar(drive, "rewritten")
        if where == "child":
            store_journal.prepare_children(tmp_path)

        def witness():
            if where == "main":
                return maintenance_jobs.job(tmp_path, "evidence_packing")["sidecar_retry"]
            return obligations.members(tmp_path, evidence_packer.CHILD_INDEX)[child_address]["retry"]

        for _ in range(2):
            maintenance.run_job(tmp_path, "evidence_packing")
        first = witness()
        assert _tasks(drive) == {"a"} and maintenance.due(tmp_path, lane="packing") == []
        sidecar.write_bytes(b"{still not json, and longer than before")
        assert maintenance.due(tmp_path, lane="packing") == ["evidence_packing"]
        assert maintenance.run_job(tmp_path, "evidence_packing")["state"] == ("pending" if where == "child" else "done")
        assert witness() != first
        assert witness()["names"]["b.members.json"] == evidence_index_retry.sidecar_stamp(sidecar)
        assert maintenance.due(tmp_path, lane="packing") == [] and maintenance.run_job(tmp_path, "evidence_packing") is None
        assert _tasks(drive) == {"a"}
        sidecar.write_bytes(good)
        assert maintenance.due(tmp_path, lane="packing") == ["evidence_packing"]
        assert maintenance.run_job(tmp_path, "evidence_packing")["state"] == "done"
        assert _tasks(drive) == {"a", "b"} and packs.blob_bytes(drive, refs["b"][0]) == refs["b"][1]
        assert maintenance.due(tmp_path, lane="packing") == []


def test_each_child_on_the_root_s_device_gets_the_root_s_tier_whatever_a_store_before_it_read(tmp_path, monkeypatch):
    """Boot prepares each retained child's archive with the root's lock tier when the child is on the root's
    filesystem. The header tier a store of an earlier child was read with is that store's, never the next child's."""
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    prepared = []
    monkeypatch.setattr(store_import, "descendant_drives", lambda _root, scan_results=False: [first, second])
    monkeypatch.setattr(packs, "index_tier", lambda _root: store.TIER_ENFORCED)
    monkeypatch.setattr(packs, "index_owed", lambda _drive: False)
    monkeypatch.setattr(store_journal, "prepare_archive", lambda drive, tier=None: prepared.append((drive, tier)))
    monkeypatch.setattr(store_journal, "root_stores", lambda drive: (
        ((drive / "store.sqlite", lambda: store.TIER_NAME, "store.lock"),) if drive == first else ()))
    monkeypatch.setattr(store, "wal_file", lambda _path: True)
    monkeypatch.setattr(store, "_journal_mode", lambda _path, _tier: "WAL")
    store_journal.prepare_children(tmp_path)
    assert prepared == [(first, store.TIER_ENFORCED), (second, store.TIER_ENFORCED)]


@contextlib.contextmanager
def _no_room(monkeypatch, chosen, pages=None):
    """SQLITE_FULL from SQLite itself: each later connection to a file ``chosen`` accepts may not grow it past
    ``pages`` (default: its size when opened; ``PRAGMA max_page_count``), below every writer under test."""
    connect, capped = store.connect, []

    def limited(path, *args, **kwargs):
        conn = connect(path, *args, **kwargs)
        if chosen(pathlib.Path(path)):
            size = pages or conn.execute("PRAGMA page_count").fetchone()[0]
            capped.append(conn.execute("PRAGMA freelist_count").fetchone()[0])
            conn.execute(f"PRAGMA max_page_count = {size}")
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(store, "connect", limited)
        yield capped
    assert capped and not any(capped), capped  # no free page let a write past the limit


def _blobs(root, task, count):
    """A task's pack of COUNT distinct blobs (enough rows to need new index pages), their refs and exact bytes."""
    from tests.test_evidence_packs import _blob

    raws = [json.dumps({"task": task, "n": n}).encode() for n in range(count)]
    refs = [_blob(root, raw) for raw in raws]
    pack, sidecar = packs.write_pack(root, task, 1, [{key: ref[key] for key in ("sha256", "kind", "size")} for ref in refs])
    for ref in refs:
        pathlib.Path(ref["path"]).unlink()  # only the pack holds them now
    return refs, raws, (pack, sidecar)


def test_a_recovered_sidecar_waits_for_room_with_the_index_still_answering_then_lands_by_its_keys(root, monkeypatch):
    """The keyed repair of a sidecar that reads again needs pages the disk refuses: the pass gets the space witness,
    the usable index is neither marked nor replaced and still answers every earlier placement by sha, exact bytes;
    once room returns the same index takes that generation's rows and every one of its blobs reads by sha alone."""
    old_refs, old_raws, _ = _blobs(root, "old", 1)
    new_refs, new_raws, _ = _blobs(root, "new", 80)
    directory = packs.packs_dir(root)
    sidecar, index = directory / "new.members.json", directory / packs.INDEX_NAME
    good = sidecar.read_bytes()
    sidecar.write_bytes(b"{not json")
    assert packs.ensure_index(root)["sidecars"] == 1 and _tasks(root) == {"old"}
    sidecar.write_bytes(good)
    built = evidence_index_retry.file_identity(index)[:2]
    with _no_room(monkeypatch, lambda path: path == index):
        with pytest.raises(packs.IndexRebuildBlocked) as blocked:
            packs.ensure_index(root)
    assert blocked.value.retry["kind"] == "space" and blocked.value.retry["index"][:2] == built
    assert not packs.index_owed(root) and evidence_index_retry.file_identity(index)[:2] == built
    assert [packs.blob_bytes(root, ref) for ref in old_refs] == old_raws and _tasks(root) == {"old"}
    _waits(lambda: packs.blob_bytes(root, new_refs[0]))  # still recorded unread: never answered as absent
    assert packs.ensure_index(root) == {"repaired": 1} and evidence_index_retry.file_identity(index)[:2] == built
    assert [packs.blob_bytes(root, ref) for ref in new_refs] == new_raws
    assert [packs.blob_bytes(root, ref) for ref in old_refs] == old_raws and packs.ensure_index(root) is None


def test_a_usable_index_whose_whole_rebuild_meets_a_full_disk_is_never_marked_for_it(root, monkeypatch):
    """Only a whole rebuild settles a recorded fault that names no sidecar; when its private build has no room the
    pass gets the space witness, but the usable index is not owed for it: every read by sha still answers."""
    refs, raws, _ = _blobs(root, "kept", 1)
    packs.ensure_index(root)
    index = packs.packs_dir(root) / packs.INDEX_NAME
    with closing(store.connect(index, packs.index_tier(root))) as conn:  # an earlier body's fault naming no sidecar
        conn.execute("DELETE FROM meta WHERE key=?", (evidence_index_retry.FAULT_NAMES_KEY,))
        conn.execute("UPDATE meta SET value=? WHERE key='sidecar_errors'", ('["evidence_corrupt: old"]',))
        conn.commit()
    with _no_room(monkeypatch, lambda path: path.name.startswith(f".{packs.INDEX_NAME}.tmp."), pages=1):
        with pytest.raises(packs.IndexRebuildBlocked) as blocked:
            packs.ensure_index(root)
    assert blocked.value.retry["kind"] == "space" and not packs.index_owed(root)
    assert [packs.blob_bytes(root, ref) for ref in refs] == raws
    assert not [path for path in index.parent.iterdir() if ".tmp." in path.name]
    assert packs.ensure_index(root)["sidecars"] == 1 and packs.ensure_index(root) is None


@pytest.mark.parametrize("verdict", ["damaged_read", "damaged_write", "full", "refused"])
def test_the_in_place_repair_rebuilds_only_for_sqlite_s_verdict_of_damage(root, monkeypatch, verdict):
    """A usable index's keyed repair of a sidecar that reads again meets SQLite's verdict that the file itself is
    damaged, at its read or its write: the cache is owed and the same call rebuilds it whole from the sidecars, so every
    placement reads by sha. A full disk or another refusal of that write rolls back: no mark, the same file, every
    committed placement still answering, the recovered sidecar still recorded unread until a later repair lands it."""
    old_refs, old_raws, _ = _blobs(root, "old", 1)
    new_refs, new_raws, _ = _blobs(root, "new", 2)
    directory = packs.packs_dir(root)
    sidecar, index = directory / "new.members.json", directory / packs.INDEX_NAME
    good = sidecar.read_bytes()
    sidecar.write_bytes(b"{not json")
    assert packs.ensure_index(root)["sidecars"] == 1 and _tasks(root) == {"old"}
    sidecar.write_bytes(good)
    built = evidence_index_retry.file_identity(index)[:2]
    errors = {"damaged_read": sqlite3.DatabaseError("database disk image is malformed"),
              "damaged_write": sqlite3.DatabaseError("database disk image is malformed"),
              "full": sqlite3.OperationalError("database or disk is full"),
              "refused": sqlite3.OperationalError("disk I/O error")}
    error, met = errors[verdict], []

    def once(real):
        def failing(*args, **kwargs):
            if not met:
                met.append(verdict)
                raise error
            return real(*args, **kwargs)
        return failing

    with monkeypatch.context() as patch:
        if verdict == "damaged_read":  # SQLite's verdict at the repair's read of the fault rows
            patch.setattr(evidence_index_retry, "recorded_names", once(evidence_index_retry.recorded_names))
        else:  # at its keyed write
            patch.setattr(packs, "_index_rows", once(packs._index_rows))
        if verdict.startswith("damaged"):
            assert packs.ensure_index(root)["sidecars"] == 2
        else:
            with pytest.raises(packs.IndexRebuildBlocked if verdict == "full" else sqlite3.OperationalError):
                packs.ensure_index(root)
    assert met == [verdict] and not packs.index_owed(root)
    assert [packs.blob_bytes(root, ref) for ref in old_refs] == old_raws
    if verdict.startswith("damaged"):  # rebuilt whole, the mark gone
        assert evidence_index_retry.file_identity(index)[:2] != built and _tasks(root) == {"old", "new"}
    else:
        assert evidence_index_retry.file_identity(index)[:2] == built and _tasks(root) == {"old"}
        _waits(lambda: packs.blob_bytes(root, new_refs[0]))  # still recorded unread: never answered as absent
        assert packs.ensure_index(root) == {"repaired": 1} and evidence_index_retry.file_identity(index)[:2] == built
    assert [packs.blob_bytes(root, ref) for ref in new_refs] == new_raws and packs.ensure_index(root) is None


def test_a_usage_folder_that_refuses_its_listing_is_never_read_as_having_no_segments(tmp_path):
    """A usage folder whose listing is refused is no proof of no segments: the pass that meets it is a fault and ends
    pending, the segment stays as it was, the ordinary look spawns nothing for it alone and the retry look asks again;
    other debt (an owed index) is still due. Once the folder lists again the segment is archived and the run is done."""
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("a folder without its read bit refuses a listing only to a POSIX non-root")
    store_import.ensure_current_store(tmp_path, with_children=False)
    folder = tmp_path / packs.USAGE_ARCHIVE_REL
    folder.mkdir(parents=True)
    segment = folder / "segment_ep1.jsonl"
    segment.write_text('{"attempt_id": "a"}\n', encoding="utf-8")
    folder.chmod(0o300)  # entries still open by name; the folder lists nothing to this user
    try:
        assert evidence_packer.archive_pending(tmp_path) is None
        assert maintenance.due(tmp_path, lane="packing") == []
        assert maintenance.due(tmp_path, lane="packing", retry_child_fault=True) == ["evidence_packing"]
        assert maintenance.run_job(tmp_path, "evidence_packing", retry=True)["state"] == "pending"
        rows = [json.loads(line) for line in (tmp_path / "logs" / "supervisor.jsonl").read_text().splitlines()]
        assert any(row.get("phase") == "fault" and row.get("exception_class") == "PermissionError" for row in rows)
        assert segment.read_text(encoding="utf-8") == '{"attempt_id": "a"}\n'
        (packs.packs_dir(tmp_path) / packs.DAMAGED_MARK).parent.mkdir(parents=True, exist_ok=True)
        (packs.packs_dir(tmp_path) / packs.DAMAGED_MARK).touch()  # unrelated debt is never hidden by the refusal
        assert maintenance.due(tmp_path, lane="packing") == ["evidence_packing"]
    finally:
        folder.chmod(0o755)
    assert evidence_packer.archive_pending(tmp_path) is True
    assert maintenance.run_job(tmp_path, "evidence_packing")["state"] == "done"
    assert not segment.exists() and (folder / "segment_ep1.jsonl.xz").exists()
    assert evidence_packer.archive_pending(tmp_path) is False and maintenance.due(tmp_path, lane="packing") == []


@pytest.fixture
def local_archive_install(tmp_path):
    """These archive tests open current.sqlite as the same temporary install throughout."""
    from ouroboros.install_identity import acting_as

    with acting_as(tmp_path):
        yield tmp_path


@pytest.mark.parametrize(("copy", "main_held"), [
    pytest.param("absent", False, id="absent"),
    pytest.param("broken", False, id="broken"),
    pytest.param("absent", True, id="absent-main-held"),
    pytest.param("refused", False, id="refused"),
])
def test_the_last_indexed_copy_failing_enrolls_the_unread_sidecars_and_keeps_its_own_answer(
        local_archive_install, monkeypatch, copy, main_held):
    """The last indexed copy fails while the index records b's sidecar, which holds the same bytes, as unread. The read
    waits (``evidence_unavailable``, ``damaged``: the address stays good) and keeps that copy's own verdict, ``absent``
    or ``corrupt``, in fixed words naming neither a path nor the unread sidecar, while the missing sidecar is enrolled;
    an open that fails with no verdict on the file, like the loose miss before it, leaves no verdict to keep.
    If the main current store is held, the witness waits on disk until that install's packing lane records it."""
    from tests._store_journal_shared import exclusive_hold
    from tests.test_evidence_packs import _blob

    root = local_archive_install
    use_journal(monkeypatch, "PERSIST")
    monkeypatch.setattr(packs, "index_tier", lambda _root: store.TIER_ENFORCED)
    store_import.ensure_current_store(root, with_children=False)
    raw = b'"the same bytes twice"'
    ref = _blob(root, raw)
    member = [{key: ref[key] for key in ("sha256", "kind", "size")}]
    first, _ = packs.write_pack(root, "a", 1, member)
    packs.write_pack(root, "b", 1, member)
    pathlib.Path(ref["path"]).unlink()
    unread = packs.packs_dir(root) / "b.members.json"
    good = unread.read_bytes()
    unread.write_bytes(b"{not json")
    packs.ensure_index(root)
    if copy == "absent":  # the one indexed copy is gone, or its XZ no longer decodes behind a sound stream header
        first.unlink()
    elif copy == "broken":
        first.write_bytes(first.read_bytes()[:12].ljust(first.stat().st_size, b"\0"))
    else:  # or its open is refused: no verdict on the file
        opened = packs.member_bytes

        def refused(pack, *args, **kwargs):
            if pack.name == first.name:
                raise PermissionError(13, "refused")
            return opened(pack, *args, **kwargs)

        monkeypatch.setattr(packs, "member_bytes", refused)
    with ExitStack() as held:
        if main_held:
            holder = held.enter_context(closing(exclusive_hold(store.store_path(root))))
            held.callback(holder.execute, "ROLLBACK")
            with pytest.raises(store.StoreBusy), store.open_store(root, write=False, wait_sec=0):
                pytest.fail("the main current store is not held")
        with pytest.raises(packs.EvidenceUnavailable) as raised:  # b's copy may still answer: never absent or corrupt
            packs.blob_bytes(root, ref)
    verdict, words = {"absent": "absent", "broken": "corrupt"}.get(copy, ""), str(raised.value)
    assert (raised.value.reason, raised.value.copy) == ("damaged", verdict), raised.value
    assert str(root) not in words and (not verdict or (verdict in words and unread.name not in words)), words
    job = "evidence_packing"
    waiting = root / evidence_packer.ENROLLMENTS
    if main_held:
        assert not (maintenance_jobs.job(root, job) or {}).get("sidecar_retry")
        (entry,) = waiting.glob("*.json")
        witness = {"kind": "sidecar", "names": {unread.name: evidence_index_retry.sidecar_stamp(unread)}}
        assert json.loads(entry.read_text(encoding="utf-8")) == {"address": "", "retry": witness}
        assert maintenance.due(root, lane="packing") == [job]
        assert maintenance.run_job(root, job)["state"] == "done"
        assert not list(waiting.glob("*.json"))
        assert maintenance_jobs.job(root, job)["sidecar_retry"] == witness
        assert not obligations.members(root, evidence_packer.CHILD_INDEX)
    retry = maintenance_jobs.job(root, job)["sidecar_retry"]
    assert retry["kind"] == "sidecar" and list(retry["names"]) == [unread.name]
    unread.write_bytes(good)
    assert evidence_index_retry.sidecars_changed(packs.packs_dir(root), retry)  # the lane is due by stats alone
    if main_held:
        assert maintenance.due(root, lane="packing") == [job]
        assert maintenance.run_job(root, job)["state"] == "done"
        assert not maintenance_jobs.job(root, job).get("sidecar_retry")
    else:
        assert packs.ensure_index(root) == {"repaired": 1}
    assert packs.blob_bytes(root, ref) == raw  # first SHA read after repair; still no loose copy


def test_a_read_s_enrollment_the_held_parent_store_refused_waits_on_disk_until_the_lane_records_it(tmp_path, monkeypatch):
    """A read meets a retained child's owed index while another writer holds the parent's store: the enrollment never
    waits, yet is not lost. The address waits in the parent's ``state/evidence_enrollments/``, which makes the packing
    lane due with no further read; the lane's next look records it, repairs the child and removes the file."""
    from ouroboros.install_identity import acting_as
    from tests._store_journal_shared import exclusive_hold

    child = _owed_child(tmp_path)
    address = "state/headless_tasks/child/data"
    obligations.remove(tmp_path, evidence_packer.CHILD_INDEX, address)  # as if boot's own record had been refused
    assert not evidence_packer.child_index_due(tmp_path)
    holder = exclusive_hold(store.store_path(tmp_path))
    try:
        with acting_as(tmp_path):
            evidence_packer.enroll_observed_child(child)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    waiting = list((tmp_path / evidence_packer.ENROLLMENTS).glob("*.json"))
    assert len(waiting) == 1 and json.loads(waiting[0].read_text(encoding="utf-8"))["address"] == address
    assert not obligations.members(tmp_path, evidence_packer.CHILD_INDEX)
    assert evidence_packer.child_index_due(tmp_path) and evidence_packer.child_index_pending(tmp_path)
    assert maintenance.due(tmp_path, lane="packing") == ["evidence_packing"]
    assert maintenance.run(tmp_path, lane="packing")["jobs"]["evidence_packing"]["state"] == "done"
    assert not list((tmp_path / evidence_packer.ENROLLMENTS).glob("*.json"))
    assert _tasks(child) == {"kept"} and not packs.index_owed(child)
    assert not evidence_packer.child_index_due(tmp_path) and not obligations.members(tmp_path, evidence_packer.CHILD_INDEX)


def test_an_unreadable_enrollment_listing_keeps_the_pass_pending_until_the_files_can_be_read(local_archive_install, monkeypatch):
    from ouroboros.storage_removers import place_removers
    from tests.test_evidence_packs import _task

    root, job = local_archive_install, "evidence_packing"
    child, spool = _owed_child(root), root / evidence_packer.ENROLLMENTS
    assert not spool.exists() and maintenance.run_job(root, job)["state"] == "done"
    (packs.packs_dir(child) / packs.DAMAGED_MARK).touch()
    spool.mkdir()
    waiting = spool / "enrollment.json"  # the record a reader already left when the store was held
    words = json.dumps({"address": child.relative_to(root).as_posix(), "retry": None})
    waiting.write_text(words, encoding="utf-8")
    real_iterdir = pathlib.Path.iterdir

    def iterdir(path):
        if path == spool:
            raise PermissionError(errno.EACCES, "enrollment listing refused")
        yield from real_iterdir(path)

    with monkeypatch.context() as patch:
        patch.setattr(pathlib.Path, "iterdir", iterdir)
        assert maintenance.due(root, lane="packing") == []
        assert maintenance.due(root, lane="packing", retry_child_fault=True) == [job]
        assert maintenance.run_job(root, job, retry=True)["state"] == "pending"
        assert next(row["state"] for row in place_removers(root, engine=False)["archives"] if row["id"] == job) == "pending"
        assert maintenance.due(root, lane="packing") == []

        other = child.parent.with_name("other") / "data"
        store_import.ensure_current_store(other, with_children=False)
        _publish(other, "other")
        (packs.packs_dir(other) / packs.DAMAGED_MARK).touch()
        evidence_packer.owe_child_index(root, other.resolve())
        _task(root, "healthy", blobs=1, payloads=[b'{"ok":true}'], handle=b"ordinary checkpoint")
        assert maintenance.due(root, lane="packing") == [job]
        assert maintenance.run_job(root, job)["state"] == "pending"
        assert _tasks(other) == {"other"} and "healthy" in _tasks(root)
        assert not obligations.members(root, evidence_packer.CHILD_INDEX)
        assert waiting.read_text(encoding="utf-8") == words and packs.index_owed(child)

    assert maintenance.due(root, lane="packing") == [job]  # no new archive read or enrollment
    assert maintenance.run_job(root, job)["state"] == "done"
    assert not waiting.exists() and not packs.index_owed(child) and _tasks(child) == {"kept"}


def test_a_different_enrollment_of_one_child_is_never_lost_to_the_one_before_it(local_archive_install):
    """Two reads of one child meet different unread sidecars while the parent's store is held: each witness has its own
    file, and the record the lane makes of them, like one a later read joins directly, names every sidecar they saw."""
    from tests._store_journal_shared import exclusive_hold

    root = local_archive_install
    child, address = _owed_child(root), "state/headless_tasks/child/data"
    packs.ensure_index(child)  # usable again: its records are witnesses, no owed rebuild
    obligations.remove(root, evidence_packer.CHILD_INDEX, address)

    def enroll(*names):
        evidence_packer.enroll_observed_child(
            child, recorded={evidence_index_retry.FAULT_NAMES_KEY: json.dumps([f"{name}.members.json" for name in names])})

    holder = exclusive_hold(store.store_path(root))
    try:
        for names in ("b", "c", "c"):  # the same witness again is the same file
            enroll(names)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert len(list((root / evidence_packer.ENROLLMENTS).glob("*.json"))) == 2
    evidence_packer.drain_enrollments(root)
    assert not list((root / evidence_packer.ENROLLMENTS).glob("*.json"))
    enroll("c", "d")
    retry = obligations.members(root, evidence_packer.CHILD_INDEX)[address]["retry"]
    assert retry["kind"] == "sidecar" and set(retry["names"]) == {f"{name}.members.json" for name in "bcd"}


@pytest.mark.parametrize("observed", [True, False], ids=["observed", "quiet"])
@pytest.mark.parametrize("outcome", ["retired", "waits"])
def test_a_child_observed_again_while_its_repair_runs_stays_recorded_for_the_next_look(local_archive_install, monkeypatch,
                                                                                    outcome, observed):
    """A read observes a retained child's owed index after the repair has looked at the child and before the parent's
    record takes the repair's outcome, with the same address and the same words the record already holds. That
    observation outlives the outcome, whether it retires the record (rebuilt) or records what it waits for (a fault):
    the record stays as the observation left it, the next ordinary look is due and repairs the child, no further read
    by sha needed. Without the observation the outcome is written as before, the debt retired or held."""
    tmp_path = local_archive_install
    child, address = _owed_child(tmp_path), "state/headless_tasks/child/data"
    real_repair, real_ensure, fault = evidence_packer._repair_child, packs.ensure_index, {"kind": "fault",
                                                                                         "class": "PermissionError"}

    def ensure(drive):
        if outcome == "waits" and pathlib.Path(drive).resolve() == child.resolve():
            raise PermissionError("the file is open")
        return real_ensure(drive)

    def repair(root, at, drive):
        result = real_repair(root, at, drive)
        if observed:  # a read meets the damage again: the same mark, the same enrollment words
            (packs.packs_dir(child) / packs.DAMAGED_MARK).touch()
            evidence_packer.enroll_observed_child(child)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(evidence_packer, "_repair_child", repair)
        patch.setattr(packs, "ensure_index", ensure)
        assert evidence_packer.repair_children(tmp_path) == (outcome == "retired")
    records = obligations.members(tmp_path, evidence_packer.CHILD_INDEX)
    if not observed:
        assert records == ({} if outcome == "retired" else {address: {"retry": fault}})
        assert not evidence_packer.child_index_due(tmp_path) and maintenance.due(tmp_path, lane="packing") == []
        return
    assert records == {address: {}} and packs.index_owed(child) and not list(
        (tmp_path / evidence_packer.ENROLLMENTS).glob("*"))
    assert evidence_packer.child_index_due(tmp_path) and maintenance.due(tmp_path, lane="packing") == ["evidence_packing"]
    assert maintenance.run_job(tmp_path, "evidence_packing")["state"] == "done"
    assert not obligations.members(tmp_path, evidence_packer.CHILD_INDEX) and not packs.index_owed(child)
    assert _tasks(child) == {"kept"} and maintenance.due(tmp_path, lane="packing") == []


def test_a_read_s_enrollment_written_again_while_the_lane_records_it_stays_for_the_next_look(tmp_path, monkeypatch):
    """The lane takes a waiting enrollment before recording it: the same words a read leaves again meanwhile, its store
    still held, make a new file under the same name, which that drain never removes. It stays, the lane stays due, and
    the next look records it. A drain stopped after taking its file leaves that copy, which the next look reads."""
    from ouroboros.install_identity import acting_as
    from tests._store_journal_shared import exclusive_hold

    child, address = _owed_child(tmp_path), "state/headless_tasks/child/data"
    obligations.remove(tmp_path, evidence_packer.CHILD_INDEX, address)
    holder = exclusive_hold(store.store_path(tmp_path))
    try:
        with acting_as(tmp_path):
            evidence_packer.enroll_observed_child(child)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    (waiting,) = (tmp_path / evidence_packer.ENROLLMENTS).glob("*.json")
    words, real_enroll = waiting.read_bytes(), evidence_packer._enroll

    def enroll(parent, at, witness):
        assert not waiting.exists()  # taken before it is read
        waiting.write_bytes(words)  # the same read's words again, while this drain records the first copy
        return real_enroll(parent, at, witness)

    with monkeypatch.context() as patch:
        patch.setattr(evidence_packer, "_enroll", enroll)
        evidence_packer.drain_enrollments(tmp_path)
    assert waiting.read_bytes() == words and list(waiting.parent.iterdir()) == [waiting]
    assert obligations.members(tmp_path, evidence_packer.CHILD_INDEX) == {address: {}}
    assert evidence_packer.child_index_pending(tmp_path)
    os.replace(waiting, waiting.with_name(f"{evidence_packer.TAKEN}0123456789abcdef-{waiting.name}"))  # a stopped drain's
    assert evidence_packer.child_index_due(tmp_path) and maintenance.due(tmp_path, lane="packing") == ["evidence_packing"]
    assert maintenance.run_job(tmp_path, "evidence_packing")["state"] == "done"
    assert not list(waiting.parent.iterdir()) and not obligations.members(tmp_path, evidence_packer.CHILD_INDEX)
    assert not packs.index_owed(child) and _tasks(child) == {"kept"}


def test_a_drain_overlapping_another_never_removes_the_copy_that_one_took(local_archive_install, monkeypatch):
    """The lane runs a child repair, and so a drain, after releasing its sweep lock: two drains can overlap. One has
    recorded its taken copy and not yet removed it when a read leaves the same words again and the other drain takes
    them, its store then refused. Each drain's copy has a name of its own: the first removes only its own, the copy
    the second took stays and the next look records it, though the record the first made is gone meanwhile."""
    from tests._store_journal_shared import exclusive_hold

    root = local_archive_install
    child, address = _owed_child(root), "state/headless_tasks/child/data"
    obligations.remove(root, evidence_packer.CHILD_INDEX, address)
    holder = exclusive_hold(store.store_path(root))
    try:
        evidence_packer.enroll_observed_child(child)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    (waiting,) = (root / evidence_packer.ENROLLMENTS).glob("*.json")
    words, real_enroll, second, seen = waiting.read_bytes(), evidence_packer._enroll, [], {}

    def enroll(parent, at, witness):
        if second:
            raise store.StoreBusy("the second drain finds the store held")
        real_enroll(parent, at, witness)
        if "first" not in seen:  # recorded, its copy not yet removed: the overlap
            (seen["first"],) = waiting.parent.iterdir()
            obligations.remove(parent, evidence_packer.CHILD_INDEX, at)  # as if retired meanwhile
            waiting.write_bytes(words)  # a read's same words again
            second.append(True)
            evidence_packer.drain_enrollments(parent)
            second.clear()
            seen["second"] = set(waiting.parent.iterdir()) - {seen["first"]}

    with monkeypatch.context() as patch:
        patch.setattr(evidence_packer, "_enroll", enroll)
        evidence_packer.drain_enrollments(root)
    (other,) = seen["second"]
    assert other.name.startswith(evidence_packer.TAKEN) and other != seen["first"]
    assert list(waiting.parent.iterdir()) == [other] and other.read_bytes() == words
    assert not obligations.members(root, evidence_packer.CHILD_INDEX) and evidence_packer.child_index_due(root)
    assert maintenance.run_job(root, "evidence_packing")["state"] == "done"
    assert not list(waiting.parent.iterdir()) and not obligations.members(root, evidence_packer.CHILD_INDEX)
    assert not packs.index_owed(child) and _tasks(child) == {"kept"}


def test_a_usage_journal_path_that_is_a_file_is_never_read_as_having_no_segments(tmp_path):
    """The usage folder replaced by an ordinary file is no folder of no segments: the pass meets a fault and ends
    pending, the retry look asks again, the ordinary look starts nothing for it alone. A missing folder is still none,
    and a receipts folder that is a file is still no receipt, as before."""
    from ouroboros import evidence_pack_publication

    store_import.ensure_current_store(tmp_path, with_children=False)
    folder = tmp_path / packs.USAGE_ARCHIVE_REL
    assert evidence_packer.archive_pending(tmp_path) is False  # missing: none
    folder.parent.mkdir(parents=True)
    folder.write_text("not a folder", encoding="utf-8")
    assert evidence_packer.archive_pending(tmp_path) is None
    assert maintenance.due(tmp_path, lane="packing") == []
    assert maintenance.due(tmp_path, lane="packing", retry_child_fault=True) == ["evidence_packing"]
    assert maintenance.run_job(tmp_path, "evidence_packing", retry=True)["state"] == "pending"
    rows = [json.loads(line) for line in (tmp_path / "logs" / "supervisor.jsonl").read_text().splitlines()]
    assert any(row.get("phase") == "fault" and row.get("exception_class") == "NotADirectoryError" for row in rows)
    receipts_at = tmp_path / "receipts-holder"
    receipts_at.mkdir()
    (receipts_at / evidence_pack_publication.RECEIPTS).write_text("", encoding="utf-8")
    assert evidence_pack_publication.receipts(receipts_at) == []
    folder.unlink()
    folder.mkdir()
    (folder / "segment_ep1.jsonl").write_text('{"attempt_id": "a"}\n', encoding="utf-8")
    assert maintenance.run_job(tmp_path, "evidence_packing")["state"] == "done"
    assert (folder / "segment_ep1.jsonl.xz").exists() and evidence_packer.archive_pending(tmp_path) is False


@pytest.mark.parametrize("observed", [True, False], ids=["observed", "quiet"])
def test_an_absent_child_accepted_again_while_its_record_retires_stays_recorded(local_archive_install, monkeypatch,
                                                                                observed):
    """The repair finds a recorded child with no packs folder: nothing owed there, the record retires. If the folder is
    back and a read records the child's owed index after that look and before the record retires, the record stays as
    that read left it, due to the next look, which repairs the child. Without the read it retires as before."""
    root = local_archive_install
    child, address = _owed_child(root), "state/headless_tasks/child/data"
    folder = packs.packs_dir(child)
    aside = folder.with_name(folder.name + "-aside")
    os.replace(folder, aside)
    real_record = packs.record_storage_pack

    def record(drive, **row):
        if row.get("phase") == "child_absent" and observed:
            os.replace(aside, folder)
            evidence_packer.enroll_observed_child(child)
        return real_record(drive, **row)

    with monkeypatch.context() as patch:
        patch.setattr(packs, "record_storage_pack", record)
        assert evidence_packer.repair_children(root) == 0
    records = obligations.members(root, evidence_packer.CHILD_INDEX)
    if not observed:
        assert records == {} and not evidence_packer.child_index_due(root)
        return
    assert records == {address: {}} and packs.index_owed(child) and evidence_packer.child_index_due(root)
    assert maintenance.run_job(root, "evidence_packing")["state"] == "done"
    assert not obligations.members(root, evidence_packer.CHILD_INDEX) and not packs.index_owed(child)


def test_a_pass_s_sidecar_witness_is_a_fault_from_its_claim_until_it_reads_its_own(tmp_path, monkeypatch):
    """The job row's ``sidecar_retry`` is a ``fault`` witness from the pass's claim, so a pass that ends before it reads
    its index's own record (a failure once the sweep is prepared, a kill) leaves the reconcile look a reason to ask
    again; a pass that finishes replaces it with what it read."""
    store_import.ensure_current_store(tmp_path, with_children=False)
    _publish(tmp_path, "kept")  # no index yet: the pass's preparation builds it, so only the witness is left due
    seen, prepare = [], evidence_packer.prepare_sweep

    def stopped(root, sweep, **kwargs):
        prepare(root, sweep, **kwargs)
        seen.append(maintenance_jobs.job(root, "evidence_packing")["sidecar_retry"])
        raise OSError("the pass stopped after its preparation")

    with monkeypatch.context() as patch:
        patch.setattr(evidence_packer, "prepare_sweep", stopped)
        with pytest.raises(OSError, match="stopped after its preparation"):
            maintenance.run_job(tmp_path, "evidence_packing")
    row = maintenance_jobs.job(tmp_path, "evidence_packing")
    assert seen == [{"kind": "fault", "class": "unsettled"}] and row["sidecar_retry"] == seen[0]
    assert _tasks(tmp_path) == {"kept"} and maintenance.run_job(tmp_path, "evidence_packing") is None
    assert maintenance.due(tmp_path, lane="packing", retry_child_fault=True) == ["evidence_packing"]
    assert maintenance.run_job(tmp_path, "evidence_packing", retry=True)["state"] == "done"
    assert maintenance_jobs.job(tmp_path, "evidence_packing").get("sidecar_retry") is None
