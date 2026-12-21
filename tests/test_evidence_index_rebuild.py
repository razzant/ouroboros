"""The evidence index's one builder never holds the index lock while it parses and keeps a competing usable
index; every access checks the cache's O(1) facts and writes it by its keys. No body writes a pack any more: the
packs here are written by the tests' legacy fixture, in the format the retired writer left. An idle install
recovers the index through startup, a switch and the ``evidence_index`` maintenance job, on the main root and a
retained child."""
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

from ouroboros import (evidence_index_retry, evidence_packs as packs, maintenance, maintenance_jobs, obligations, store,
                       store_import, store_journal, store_switch)
from tests import _legacy_packs as legacy
from tests._store_journal_shared import use_journal
from tests._store_shared import release_store_handles

JOB, CHILD_INDEX = evidence_index_retry.NAME, evidence_index_retry.CHILD_INDEX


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
    return legacy.write_pack(root, task, generation, [
        legacy.member(raw, path=(packs.CHECKPOINTS_REL / f"{task}-{sha}.md").as_posix())])


def _tasks(root):
    with packs.open_index(root) as conn:
        return {row[0] for row in conn.execute("SELECT task_id FROM packs")}


def _due(root, *, child=False):
    """Whether the ordinary lane's look (``child``: the look of a child that runs anyway) finds the job due."""
    return JOB in maintenance.due(root, lane="ordinary", child=child)


def _members(root):
    return obligations.members(root, CHILD_INDEX)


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
    gone, the builder rebuilds from the sidecars, and the replaced file's journal must never roll back into the new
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
    pack, sidecar = legacy.write_pack(tmp_path, "b", 1, [legacy.member(raw, ref["kind"])])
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
        legacy.index(tmp_path, pack, sidecar)  # the rows a writer of an earlier body added to an existing index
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
    pack, sidecar = legacy.write_pack(tmp_path, "b", 1, [legacy.member(raw, ref["kind"])])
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
    legacy.index(tmp_path, pack, sidecar)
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


def test_index_access_checks_o1_facts_never_the_whole_file(root, monkeypatch):
    """Writing the cache and reading it after another writer's commit run no whole-file check (each
    ran one ``PRAGMA quick_check`` before: the bytes this process had validated changed) and build
    nothing: the header names the tier, the meta row the schema, a damaged page its own SQLite error."""
    _publish(root, "first")
    packs.ensure_index(root)  # the index job's builder leaves a cache
    index = packs.packs_dir(root) / packs.INDEX_NAME
    built, statements, connect = store.file_identity(index), [], store.connect

    def traced(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(store, "connect", traced)
    late_path, late = _publish(root, "late")
    legacy.index(root, late_path, late)  # a write through ``open_index(write=True)``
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
    def index_again(path, sidecar):  # the keyed write the in-place repair uses (``_index_rows``)
        with packs.open_index(root, write=True) as conn:
            packs._index_rows(conn, path, sidecar)

    path, sidecar = _publish(root, "first")
    packs.ensure_index(root)
    index_again(path, {**sidecar, "verified_at": "v1"})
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
    index_again(path, {**sidecar, "verified_at": "v2"})
    index_again(path, {**sidecar, "verified_at": "v2"})
    index_again(path, sidecar)  # a repair by keys only, no new verification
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
    with pytest.raises(packs.EvidenceUnavailable, match="awaits its rebuild by maintenance"):
        with packs.open_index(root, wait_sec=0):
            pytest.fail("missing index was opened")
    assert not (packs.packs_dir(root) / packs.INDEX_NAME).exists() and packs.index_owed(root)


@pytest.mark.parametrize("failure", ["disk", "lock"])
def test_maintenance_rebuild_defers_until_the_publication_blocker_moves(root, monkeypatch, failure):
    """The ``evidence_index`` job's rebuild meets a full disk or a held index lock at its publication: its row keeps
    the space or lock witness, the old file stays, and while that blocker is still observed (the disk not gained what
    the build needs, the same lock) no look finds the job due and no run builds again; once it moves, one run does."""
    store_import.ensure_current_store(root, with_children=False)
    _publish(root, "archived")
    index = packs.packs_dir(root) / packs.INDEX_NAME
    original = b"not an index; packs are still authoritative"
    index.write_bytes(original)
    (index.parent / packs.DAMAGED_MARK).touch()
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
        lock_fact = {"lock": packs.INDEX_LOCK_NAME, "reason": "contention"} if failure == "lock" else {}
        assert result["jobs"][JOB] == {"state": "done", "items": 0, **lock_fact}
        assert maintenance._report_fields(json.dumps(result).encode())["jobs"][JOB] == result["jobs"][JOB]
        assert index.read_bytes() == original and builds == [1]
        # Another real maintenance pass can complete without unblocking the index job.
        maintenance_jobs.record(root, "sqlite_analyze", state="pending")
        assert maintenance.run_job(root, "sqlite_analyze")["state"] == "done"
        assert not _due(root)
        assert maintenance.run_job(root, JOB) is None
        assert builds == [1] and packs.index_owed(root)
        row = maintenance_jobs.job(root, JOB)
        assert row["retry"]["kind"] == {"disk": "space", "lock": "lock"}[failure]
        if failure == "disk":
            assert row["retry"]["retry_free"] > free[0] + 31
            for jitter in (1, 11, -8, 27):
                free[0] += jitter
                for _ in range(3):
                    assert not _due(root) and not _due(root, child=True)
                    assert maintenance.run_job(root, JOB) is None
                assert builds == [1]

    free[0] += 1024 * 1024
    assert _due(root)
    assert maintenance.run_job(root, JOB)["state"] == "done"
    assert builds == [1, 1] and _tasks(root) == {"archived"}
    assert not maintenance_jobs.job(root, JOB).get("retry") and not packs.index_owed(root)
    assert not _due(root)


@pytest.mark.parametrize('released_before_stat', [False, True])
def test_a_retained_child_index_reports_the_actual_lock_refusal_and_keeps_its_retry(root, monkeypatch, released_before_stat):
    from ouroboros import evidence_index_retry as retry, obligations

    child = (root / 'state/headless_tasks/child/data').resolve()
    for drive in (root, child):
        store_import.ensure_current_store(drive, with_children=False)
    _publish(child, 'archived')
    retry.owe_child_index(root, child)
    monkeypatch.setattr(packs, '_index_wait', lambda *_: 0)
    with ExitStack() as held:
        held.enter_context(store.name_lock(child, packs.INDEX_LOCK_NAME, timeout_sec=0))
        if released_before_stat:
            state = retry.lock_state

            def released(*args):
                held.close()
                return state(*args)

            monkeypatch.setattr(retry, 'lock_state', released)
        result = maintenance.run(root)
        outcome = maintenance._report_fields(json.dumps(result).encode())['jobs'][JOB]
        assert outcome == {'state': 'done', 'items': 0, 'lock': packs.INDEX_LOCK_NAME, 'reason': 'contention'}
        [record] = obligations.members(root, retry.CHILD_INDEX).values()
        if released_before_stat:
            assert record == {}, 'a live refusal creates no retry witness after the lock disappears'
        else:
            assert record['retry']['kind'] == 'lock' and maintenance.run_job(root, JOB) is None
    assert maintenance.run_job(root, JOB) == {'state': 'done', 'items': 1}
    assert not obligations.members(root, retry.CHILD_INDEX) and _tasks(child) == {'archived'}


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
    store_import.ensure_current_store(root, with_children=False)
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
    assert not evidence_index_retry.due(root, {"retry": retry}, {}, False)  # the job's row holds this witness
    free[0] = 10 * 1024**3 - 1024**2  # less than before the build, more than it needs
    assert evidence_index_retry.due(root, {"retry": retry}, {}, False)

    monkeypatch.setattr(packs, "replace_atomic", replace)
    assert packs.ensure_index(root)["sidecars"] == 1 and not packs.index_owed(root)
    free[0] = 4096  # full again; the run that rebuilt was killed before its row cleared the witness
    assert evidence_index_retry.due(root, {"retry": retry}, {}, False)  # the index it measured beside is gone


def test_a_marked_index_answers_no_read_by_sha_alone_while_the_task_s_own_sidecars_do(root):
    from tests.test_evidence_packs import _blob

    raw = b'"marked"'
    ref = _blob(root, raw)
    legacy.write_pack(root, "t", 1, [legacy.member(raw, ref["kind"])])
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


def test_boot_records_an_owed_child_index_and_the_job_rebuilds_it_at_that_address(tmp_path):
    child = _owed_child(tmp_path)
    assert set(_members(tmp_path)) == {"state/headless_tasks/child/data"}
    assert evidence_index_retry.due(tmp_path, {}, {}, False) and not packs.index_owed(tmp_path)
    assert _due(tmp_path)
    with pytest.raises(packs.EvidenceUnavailable):
        _tasks(child)
    assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 1}
    assert _tasks(child) == {"kept"} and not packs.index_owed(child)
    assert not evidence_index_retry.due(tmp_path, {}, {}, False) and not _due(tmp_path)
    assert not _members(tmp_path)


def test_an_address_that_names_no_own_child_is_retired_and_nothing_is_read_there(tmp_path, monkeypatch):
    """A recorded address is accepted as a chain of own child layouts before anything is read there, its witness
    included: an address outside the root, absolute, not a drive or through a link is due only to be retired, and the
    run retires it with nothing created where it points; the proven child beside them is rebuilt."""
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
        obligations.add(tmp_path, CHILD_INDEX, address, witness)
    address = "state/headless_tasks/child/data"
    obligations.add(tmp_path, CHILD_INDEX, address, {"retry": {"kind": "fault", "class": "Kept"}})
    accepted, owed = {tmp_path.resolve(), child.resolve()}, packs.index_owed

    def looked(drive):
        assert pathlib.Path(drive).resolve() in accepted, f"read an unaccepted address: {drive}"
        return owed(drive)

    with monkeypatch.context() as patch:  # an address is accepted before anything is read there, its witness included
        patch.setattr(packs, "index_owed", looked)
        patch.setattr(evidence_index_retry, "blocked", lambda *_a, **_kw: pytest.fail("a space witness was read"))
        assert evidence_index_retry.due(tmp_path, {}, {}, False)  # the proven child is held: the others are due
        assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 1}
    assert not _members(tmp_path) and _tasks(child) == {"kept"}
    assert not list((outside / "data" / packs.PACKS_REL).iterdir())
    assert not evidence_index_retry.due(tmp_path, {}, {}, False)


def test_a_child_that_cannot_be_opened_now_keeps_its_record_and_starts_nothing(tmp_path, monkeypatch):
    """A refusal is unknown, never absence: the debt stays as it was, no run is started for it, and the first look
    that can open the layout returns it. A layout proven gone owes nothing."""
    from ouroboros import confined_files

    child = _owed_child(tmp_path)
    owed = _members(tmp_path)
    with monkeypatch.context() as patch:
        def refused(*_args, **_kwargs):
            raise PermissionError(13, "not now")

        patch.setattr(confined_files, "confined_directory", refused)
        assert not evidence_index_retry.due(tmp_path, {}, {}, False)
        assert not evidence_index_retry.due(tmp_path, {}, {}, True)
        assert maintenance.run_job(tmp_path, JOB) is None
        assert evidence_index_retry.run(tmp_path, lambda: False) == {"state": "done", "items": 0}
    assert _members(tmp_path) == owed and packs.index_owed(child)
    assert evidence_index_retry.due(tmp_path, {}, {}, False)
    release_store_handles(child)
    child.rename(tmp_path / "gone")
    assert evidence_index_retry.due(tmp_path, {}, {}, False)
    assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 0}
    assert not _members(tmp_path) and not evidence_index_retry.due(tmp_path, {}, {}, False)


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
    assert set(_members(root)) == {"state/headless_tasks/child/data"}
    assert maintenance.run_job(alias, JOB)["state"] == "done"  # the job at that address, through the same spelling
    assert _tasks(child) == {"kept"} and not packs.index_owed(child) and not _members(root)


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
        legacy.write_pack(child, "entry", 1, [legacy.member(raw, "txt")])
        packs.ensure_index(child)
        pathlib.Path(ref["path"]).unlink()
        with packs.open_index(child, write=True) as conn:
            conn.execute("UPDATE meta SET value='0' WHERE key='schema_version'")
        store_journal.prepare_children(tmp_path)
        assert not _members(tmp_path)
        with monkeypatch.context() as patch:
            patch.setattr(packs, "ensure_index", lambda *_a: pytest.fail("reader rebuilt the index"))
            for _ in range(2):
                with pytest.raises(packs.EvidenceUnavailable):
                    packs.blob_bytes(tmp_path, ref)
                assert set(_members(tmp_path)) == {"state/headless_tasks/child/data"}
        assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 1}
        assert packs.blob_bytes(tmp_path, ref) == raw and not _members(tmp_path)


def test_index_reports_caught_obligation_refusals_without_changing_schedule(tmp_path, monkeypatch):
    child = _owed_child(tmp_path)
    address = "state/headless_tasks/child/data"
    actual, read, reports = obligations.members, store.open_store, []
    busy = store.StoreBusy("not a public path", lock_name=store.LOCK_NAME, reason="contention")

    def refuse_members(root, name):
        if name == CHILD_INDEX:
            assert store.bounded_wait(10) == 0
            raise busy
        return actual(root, name)

    unit = maintenance.MaintenanceChild('ordinary')
    monkeypatch.setattr(maintenance, 'lane_jobs', lambda *_: (JOB,))
    monkeypatch.setattr(maintenance, '_record', lambda _root, phase, **facts: reports.append((phase, facts)))
    with monkeypatch.context() as patch:
        patch.setattr(obligations, 'members', refuse_members)
        patch.setattr(maintenance, 'spawn_maintenance_job', lambda *_a, **_kw: pytest.fail('refused read must not spawn'))
        unit._run(tmp_path, tmp_path)
        unit._run(tmp_path, tmp_path)
    lock = {'lock': store.LOCK_NAME, 'reason': 'contention'}
    assert reports == [('deferred', lock)] and _members(tmp_path) == {address: {}}

    built = []
    ensure = packs.ensure_index

    def rebuild(drive):
        result = ensure(drive)
        built.append(drive)
        return result

    @contextlib.contextmanager
    def refuse_save(root, *, write=False, **kwargs):
        if write and pathlib.Path(root) == tmp_path and built:
            raise busy
        with read(root, write=write, **kwargs) as txn:
            yield txn

    with monkeypatch.context() as patch:
        patch.setattr(store, 'open_store', refuse_save)
        patch.setattr(packs, 'ensure_index', rebuild)
        report = maintenance._report_fields(json.dumps(maintenance.run(tmp_path)).encode())
        assert report['jobs'][JOB] == {'state': 'done', 'items': 1, **lock}
    assert built == [child] and _members(tmp_path) == {address: {}}
    assert maintenance.run_job(tmp_path, JOB) == {'state': 'done', 'items': 0}
    assert not _members(tmp_path) and _tasks(child) == {'kept'}


def test_transient_child_rebuild_fault_returns_on_a_running_child_s_look_with_no_directory_change(tmp_path,
                                                                                                  monkeypatch):
    """A child's rebuild that fails for a transient cause keeps a fault witness on its record: the ordinary look
    starts nothing for it alone, the look of a child that runs anyway (``child=True``) retries it."""
    child = _owed_child(tmp_path)
    address = "state/headless_tasks/child/data"
    before = evidence_index_retry.file_identity(packs.packs_dir(child))
    with monkeypatch.context() as patch:
        def failed(drive):
            assert drive == child
            raise PermissionError("the file is open")
        patch.setattr(packs, "ensure_index", failed)
        assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 0}
    assert before == evidence_index_retry.file_identity(packs.packs_dir(child))
    assert _members(tmp_path)[address] == {"retry": {"kind": "fault", "class": "PermissionError"}}
    assert not evidence_index_retry.due(tmp_path, {}, {}, False) and not _due(tmp_path)
    assert evidence_index_retry.due(tmp_path, {}, {}, True) and _due(tmp_path, child=True)
    assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 1} and _tasks(child) == {"kept"}
    assert not _members(tmp_path)


@pytest.mark.parametrize('locked', [False, True])
def test_a_record_of_unread_sidecars_that_cannot_be_read_now_is_a_fault_never_none(tmp_path, monkeypatch, locked):
    """After a child's rebuild the job reads what the new index records unread (``_missing``). An index that
    cannot answer now is a fault witness, never "none": the child's record stays, held from the ordinary look and
    asked again at the look of a running child, which retires it once the index answers. An index owed its rebuild
    (the mark) is that debt, never this witness."""
    child, address = _owed_child(tmp_path), "state/headless_tasks/child/data"
    fact = {"lock": packs.INDEX_LOCK_NAME, "reason": "permission"} if locked else {}
    error = (store.StoreBusy("private index path", lock_name=fact["lock"], reason=fact["reason"]) if locked
             else sqlite3.OperationalError("disk I/O error"))
    fault, real = {"kind": "fault", "class": type(error).__name__}, packs.open_index

    @contextlib.contextmanager
    def refused(drive, **kwargs):
        if pathlib.Path(drive).resolve() == child.resolve():
            raise error
        with real(drive, **kwargs) as conn:
            yield conn

    with monkeypatch.context() as patch:
        patch.setattr(packs, "open_index", refused)
        result = maintenance.run(tmp_path, lane="ordinary")  # rebuilt; its record waits
        assert maintenance._report_fields(json.dumps(result).encode())["jobs"][JOB] == {"state": "done", "items": 1, **fact}
        assert evidence_index_retry._missing(child) == fault
        (packs.packs_dir(child) / packs.DAMAGED_MARK).touch()
        assert evidence_index_retry._missing(child) is None
        (packs.packs_dir(child) / packs.DAMAGED_MARK).unlink()
    assert _members(tmp_path)[address] == {"retry": fault}
    assert _tasks(child) == {"kept"} and not packs.index_owed(child)
    assert evidence_index_retry.sidecars_read(packs.packs_dir(child), fault, packs.read_sidecar)
    assert not evidence_index_retry.due(tmp_path, {}, {}, False) and evidence_index_retry.due(tmp_path, {}, {}, True)
    assert not _due(tmp_path) and _due(tmp_path, child=True)
    assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 0}
    assert not _members(tmp_path)


def test_stop_leaves_the_recorded_children_pending_for_the_next_run(tmp_path):
    """Stop before a recorded child is rebuilt leaves its record and its debt as they were: the run is pending, the
    next look is due and the next run rebuilds it."""
    child, address = _owed_child(tmp_path), "state/headless_tasks/child/data"
    assert maintenance.run_job(tmp_path, JOB, should_stop=lambda: True) == {"state": "pending", "items": 0}
    assert _members(tmp_path) == {address: {}} and packs.index_owed(child) and _due(tmp_path)
    assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 1}
    assert _tasks(child) == {"kept"} and not _members(tmp_path) and not _due(tmp_path)


@pytest.mark.parametrize("unusable", ["format", "meta"])
def test_an_index_whose_own_header_or_meta_refuses_the_read_is_rebuilt_with_no_mark_before_it(tmp_path, monkeypatch,
                                                                                               unusable):
    """A file whose own header or meta refuses the O(1) read (a schema format number no SQLite reads, a meta table
    without its key and value) is not this schema: the index job's builder rebuilds it from the sidecars with no mark
    left before it, while a reader marks it and answers unavailable, never rebuilding. An
    I/O error or a refused open at that read proves nothing of the file: a read by sha alone is ``unreadable``, never
    ``damaged``, and marks nothing, yet a builder that cannot open it finds its way back to a working index: it
    rebuilds from the sidecars and replaces the file, marking nothing for that unknown."""
    from tests.test_evidence_packs import _blob

    use_journal(monkeypatch, "PERSIST")
    monkeypatch.setattr(packs, "index_tier", lambda _root: store.TIER_ENFORCED)
    raw = b'"kept bytes"'
    ref = _blob(tmp_path, raw)
    legacy.write_pack(tmp_path, "kept", 1, [legacy.member(raw, ref["kind"])])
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
    """Settlement moves a drive only under its owner's custody lock: the job takes it without waiting (a held one
    leaves a fault witness for the look of a running child) and accepts the address again under it, so a drive moved
    in between is retired with its record and nothing, ``state/`` included, appears where it was."""
    from ouroboros import task_custody

    child = _owed_child(tmp_path)
    address = "state/headless_tasks/child/data"
    with task_custody.task_custody_lock(tmp_path, "child", timeout_sec=0) as held:
        assert held
        assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 0}
    assert _members(tmp_path)[address]["retry"]["class"] == "CustodyBusy"
    assert packs.index_owed(child) and not evidence_index_retry.due(tmp_path, {}, {}, False)
    assert _due(tmp_path, child=True)
    trash, real = tmp_path / ".trash" / "child-settled", task_custody.task_custody_lock

    def settled_first(parent, owner, **kwargs):
        trash.parent.mkdir(exist_ok=True)
        if child.parent.exists():
            release_store_handles(child.parent)
            child.parent.rename(trash)  # the settlement that held this lock a moment ago
        return real(parent, owner, **kwargs)

    monkeypatch.setattr(task_custody, "task_custody_lock", settled_first)
    assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 0}
    assert not child.parent.exists() and not _members(tmp_path)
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
                legacy.write_pack(drive, f"t-{journal}", 1, [legacy.member(raw, "txt")])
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
            obligations.add(tmp_path, CHILD_INDEX, "state/headless_tasks/child/data",
                            {"retry": {"kind": "fault", "class": "Kept"}})
            store_journal.prepare_archive(tmp_path)
            store_journal.prepare_children(tmp_path)
            assert packs.index_owed(tmp_path) and packs.index_owed(child)
            assert _members(tmp_path)["state/headless_tasks/child/data"] == {
                "retry": {"kind": "fault", "class": "Kept"}}  # boot's enrollment keeps the recorded cause
            obligations.add(tmp_path, CHILD_INDEX, "state/headless_tasks/child/data", {})
            assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 2}
            assert not _members(tmp_path)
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
        obligations.add(tmp_path, CHILD_INDEX, address, {})

    owe()
    with task_custody.task_custody_lock(a, "B", timeout_sec=0) as held:  # B's settlement holds it
        assert held and maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 0}
    assert _members(tmp_path)[address]["retry"]["class"] == "CustodyBusy"
    assert packs.index_owed(c)
    real, calls, moved = task_custody.task_custody_lock, [], []
    monkeypatch.setattr(task_custody, "task_custody_lock",
                        lambda parent, owner, **kwargs: calls.append(owner) or real(parent, owner, **kwargs))
    assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 1} and calls == ["A", "B", "C"]
    assert _tasks(c) == {"kept"} and not _members(tmp_path)
    owe()
    trash, calls[:] = tmp_path / ".trash" / "A-settled", []

    def settled_first(parent, owner, **kwargs):
        if not calls:  # A's settlement moved it after the record was looked at, before the first lock
            trash.parent.mkdir()
            release_store_handles(a)
            a.rename(trash)
            moved.append(_tree(trash))
        calls.append(owner)
        return real(parent, owner, **kwargs)

    monkeypatch.setattr(task_custody, "task_custody_lock", settled_first)
    assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 0}
    assert calls == ["A"] and not a.exists() and _tree(trash) == moved[0]
    assert not _members(tmp_path)
    assert packs.index_owed(trash / "task_drives" / "B" / "task_drives" / "C")  # nothing was opened there


def _unreadable_sidecar(drive, how):
    from tests.test_evidence_packs import _blob

    refs = {}
    for task in ("a", "b"):
        raw = f"{task} bytes kept in {drive.name}".encode()
        ref = _blob(drive, raw, kind="txt")
        legacy.write_pack(drive, task, 1, [legacy.member(raw, "txt")])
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
def test_a_sidecar_unreadable_at_the_build_returns_by_the_job_once_it_reads(tmp_path, monkeypatch, where, how):
    """An idle install. The build that met an unreadable sidecar records, in the index, that file's stamp from before
    the read that failed; the job row or the child's record carries it, and while the file stays as it was the
    ordinary look finds nothing due (no loop). A rewrite or a ``chmod`` changes the stamp, and so does a change made
    while the run still ran: the ordinary ``maintenance.due`` -> ``run_job`` rebuilds. A refusal is read again, by its
    name alone, only at the look of a child that runs anyway (``child=True``): while it holds, that look finds nothing
    and a run other work starts repeats nothing; once released with the file's bytes and stat as they were, that look
    and its run rebuild the same way. Each time the read by sha returns the exact bytes: no task write, restart,
    deleted index or direct builder call."""
    from ouroboros.install_identity import acting_as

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
        for _ in range(1 if how == "changed_in_the_pass" else 2):  # a second run of an unchanged file: no rebuild
            maintenance.run_job(tmp_path, JOB)
        assert _tasks(drive) == {"a"}
        with pytest.raises(OSError):  # the index does not have it yet
            packs.blob_bytes(drive, refs["b"][0])
        if where == "main":
            witness = maintenance_jobs.job(tmp_path, JOB)["retry"]
        else:
            witness = _members(tmp_path)[child_address]["retry"]
            store_journal.prepare_children(tmp_path)  # a later boot's enrollment keeps the observation
            assert _members(tmp_path)[child_address]["retry"] == witness
        assert witness["kind"] == "sidecar" and witness["names"].keys() == {"b.members.json"}
        if how != "changed_in_the_pass":
            assert not _due(tmp_path)
        if where == "child" and how == "rewritten":  # damage met since is never held by the sidecar's witness
            (packs.packs_dir(drive) / packs.DAMAGED_MARK).touch()
            assert _due(tmp_path)
            assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 1}  # rebuilt, b still waits
            assert not packs.index_owed(drive) and not _due(tmp_path)
        retry = how == "released"
        if retry:  # still refused: a running child's look reads the name, finds nothing; another run repeats nothing
            assert not _due(tmp_path, child=True) and maintenance.run_job(tmp_path, JOB) is None
            index, rebuilds, real_ensure = packs.packs_dir(drive) / packs.INDEX_NAME, [], packs.ensure_index
            built = index.stat().st_ino
            monkeypatch.setattr(packs, "ensure_index", lambda at: rebuilds.append(at) or real_ensure(at))
            assert evidence_index_retry.run(tmp_path, lambda: False) == {"state": "done", "items": 0}  # unasked
            monkeypatch.setattr(packs, "ensure_index", real_ensure)
            assert rebuilds == [] and index.stat().st_ino == built and _tasks(drive) == {"a"}
            assert not _due(tmp_path, child=True)
            stat = sidecar.stat()
            refusing[0] = False  # released: same bytes, same stat
            assert sidecar.read_bytes() == good and sidecar.stat() == stat
            assert not _due(tmp_path)  # the ordinary look stays a stat
        elif how == "rewritten":
            sidecar.write_bytes(good)
        elif how == "chmod":
            sidecar.chmod(0o644)
        assert _due(tmp_path, child=retry)
        assert maintenance.run_job(tmp_path, JOB)["state"] == "done"
        assert _tasks(drive) == {"a", "b"} and not _due(tmp_path) and not _due(tmp_path, child=True)
        for task in ("a", "b"):
            assert packs.blob_bytes(drive, refs[task][0]) == refs[task][1]
        assert not _members(tmp_path)
        assert not (maintenance_jobs.job(tmp_path, JOB) or {}).get("retry")


@pytest.mark.parametrize("where", ["main", "child"])
def test_an_earlier_body_s_index_without_a_sidecar_is_enrolled_by_the_read_by_sha_that_misses_it(tmp_path, monkeypatch,
                                                                                                where):
    """An index an earlier body built records an unread sidecar only in its fault words (``sidecar_errors``: no names,
    no stamps), the job row holds no witness and a retained child's record may be gone. The cache stays usable for all
    else, so a boot owes nothing and no look finds the job due. The public read by sha that misses beside that record
    waits (``evidence_unavailable``: the address stays good) and, past the index lock, enrolls the witness of the name
    those words carry: while the file stays refused the look of a running child (``child=True``) finds nothing; once it
    reads with its bytes and stat as they were, that look's run repairs it and the same read returns the exact bytes."""
    from ouroboros.install_identity import acting_as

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
        assert not packs.index_owed(drive) and not _members(tmp_path)
        assert not (maintenance_jobs.job(tmp_path, JOB) or {}).get("retry")
        assert not _due(tmp_path) and not _due(tmp_path, child=True)
        assert packs.blob_bytes(drive, refs["a"][0]) == refs["a"][1]  # what it indexed answers as before
        _waits(lambda: packs.blob_bytes(drive, refs["b"][0]))
        if where == "main":
            witness = maintenance_jobs.job(tmp_path, JOB)["retry"]
        else:
            witness = _members(tmp_path)[child_address]["retry"]
        assert witness["kind"] == "sidecar" and witness["names"].keys() == {"b.members.json"}
        assert not _due(tmp_path) and not _due(tmp_path, child=True)  # still refused: nothing to run for it
        assert maintenance.run_job(tmp_path, JOB) is None
        index = packs.packs_dir(drive) / packs.INDEX_NAME
        built = index.stat().st_ino
        assert evidence_index_retry.run(tmp_path, lambda: False) == {"state": "done", "items": 0}  # another run
        assert index.stat().st_ino == built and _tasks(drive) == {"a"}  # no rebuild that could not add the file
        stat = sidecar.stat()
        refusing[0] = False  # released: same bytes, same stat
        assert sidecar.read_bytes() == good and sidecar.stat() == stat
        assert not _due(tmp_path)  # the ordinary look stays a stat
        assert _due(tmp_path, child=True)
        assert maintenance.run_job(tmp_path, JOB)["state"] == "done"
        assert _tasks(drive) == {"a", "b"}
        for task in ("a", "b"):
            assert packs.blob_bytes(drive, refs[task][0]) == refs[task][1]
        assert not _due(tmp_path) and not _members(tmp_path)
        assert not (maintenance_jobs.job(tmp_path, JOB) or {}).get("retry")


@pytest.mark.parametrize("where", ["main", "child"])
def test_a_sidecar_changed_but_still_unreadable_is_witnessed_again_and_starts_one_run(tmp_path, monkeypatch, where):
    """A sidecar the build could not read is rewritten, still unreadable: its changed stamp is due once, and that
    run, finding it still unreadable, records the file as it is now (in the index, so in the job row's witness or
    the child's record): the job rests instead of running again and again. Its good bytes then repair it."""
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
                return maintenance_jobs.job(tmp_path, JOB)["retry"]
            return _members(tmp_path)[child_address]["retry"]

        for _ in range(2):
            maintenance.run_job(tmp_path, JOB)
        first = witness()
        assert _tasks(drive) == {"a"} and not _due(tmp_path) and not _due(tmp_path, child=True)
        sidecar.write_bytes(b"{still not json, and longer than before")
        assert _due(tmp_path)
        assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 0}
        assert witness() != first
        assert witness()["names"]["b.members.json"] == evidence_index_retry.sidecar_stamp(sidecar)
        assert not _due(tmp_path) and maintenance.run_job(tmp_path, JOB) is None
        assert _tasks(drive) == {"a"}
        sidecar.write_bytes(good)
        assert _due(tmp_path)
        assert maintenance.run_job(tmp_path, JOB)["state"] == "done"
        assert _tasks(drive) == {"a", "b"} and packs.blob_bytes(drive, refs["b"][0]) == refs["b"][1]
        assert not _due(tmp_path)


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
    pack, sidecar = legacy.write_pack(root, task, 1, [legacy.member(raw) for raw in raws])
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
    If the main current store is held, the read never waits for it and records nothing; the next read records it."""
    from tests._store_journal_shared import exclusive_hold
    from tests.test_evidence_packs import _blob

    root = local_archive_install
    use_journal(monkeypatch, "PERSIST")
    monkeypatch.setattr(packs, "index_tier", lambda _root: store.TIER_ENFORCED)
    store_import.ensure_current_store(root, with_children=False)
    raw = b'"the same bytes twice"'
    ref = _blob(root, raw)
    first, _ = legacy.write_pack(root, "a", 1, [legacy.member(raw)])
    legacy.write_pack(root, "b", 1, [legacy.member(raw)])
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
    if main_held:
        assert not (maintenance_jobs.job(root, JOB) or {}).get("retry") and not _due(root)
        with pytest.raises(packs.EvidenceUnavailable) as again:  # the next read, the store free again
            packs.blob_bytes(root, ref)
        assert (again.value.reason, again.value.copy) == ("damaged", verdict), again.value
        witness = {"kind": "sidecar", "names": {unread.name: evidence_index_retry.sidecar_stamp(unread)}}
        assert maintenance_jobs.job(root, JOB)["retry"] == witness and not _members(root)
    retry = maintenance_jobs.job(root, JOB)["retry"]
    assert retry["kind"] == "sidecar" and list(retry["names"]) == [unread.name]
    assert not _due(root)  # an unchanged unreadable sidecar starts nothing
    unread.write_bytes(good)
    assert evidence_index_retry.sidecars_changed(packs.packs_dir(root), retry)  # the job is due by stats alone
    if main_held:
        assert _due(root)
        assert maintenance.run_job(root, JOB)["state"] == "done"
        assert not maintenance_jobs.job(root, JOB).get("retry")
    else:
        assert packs.ensure_index(root) == {"repaired": 1}
    assert packs.blob_bytes(root, ref) == raw  # first SHA read after repair; still no loose copy


def test_a_read_the_held_parent_store_refused_records_nothing_and_the_next_read_records_it(local_archive_install):
    """A read meets a retained child's owed index while another writer holds the parent's store: the read never waits
    for it and records nothing (no file on disk, no record), so the job is not due for it yet; the next read that meets
    the same debt records it at its address, and the job rebuilds the child there."""
    from tests._store_journal_shared import exclusive_hold

    tmp_path = local_archive_install
    child, address = _owed_child(tmp_path), "state/headless_tasks/child/data"
    obligations.remove(tmp_path, CHILD_INDEX, address)  # as if boot's own record had been refused
    assert not evidence_index_retry.due(tmp_path, {}, {}, False)
    holder = exclusive_hold(store.store_path(tmp_path))
    try:
        with pytest.raises(packs.EvidenceUnavailable):
            _tasks(child)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert not _members(tmp_path) and not evidence_index_retry.due(tmp_path, {}, {}, False)
    assert not [path for path in (tmp_path / "state").iterdir() if "enroll" in path.name]
    with pytest.raises(packs.EvidenceUnavailable):
        _tasks(child)
    assert _members(tmp_path) == {address: {}} and _due(tmp_path)
    assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 1}
    assert _tasks(child) == {"kept"} and not packs.index_owed(child) and not _members(tmp_path)


def test_an_unreadable_sidecar_never_stops_an_unhinted_read_of_a_healthy_pack_and_the_job_restores_it(tmp_path,
                                                                                                    monkeypatch):
    """A6. With pack B's sidecar unreadable, the index its build left is incomplete, not damaged: a lookup by sha
    alone (``blob_bytes`` without ``task_id``) of healthy pack A answers before and after a lookup of B, B answers
    ``EvidenceUnavailable`` (never absent), and nothing marks the index damaged or owes it a rebuild. B's read records
    the unread sidecar on the job's row; once B's sidecar reads again, the ``evidence_index`` job repairs the same
    index and B reads by sha alone."""
    from ouroboros.install_identity import acting_as
    from tests.test_evidence_packs import _blob

    use_journal(monkeypatch, "PERSIST")
    with acting_as(tmp_path):
        store_import.ensure_current_store(tmp_path, with_children=False)
        refs = {}
        for task in ("A", "B"):
            raw = f"the bytes of pack {task}".encode()
            ref = _blob(tmp_path, raw, kind="txt")
            legacy.write_pack(tmp_path, task, 1, [legacy.member(raw, "txt")])
            pathlib.Path(ref["path"]).unlink()  # only the pack holds them now
            refs[task] = ({key: ref[key] for key in ("sha256", "kind", "encoding", "size")}, raw)
        directory = packs.packs_dir(tmp_path)
        sidecar, index = directory / "B.members.json", directory / packs.INDEX_NAME
        mark = directory / packs.DAMAGED_MARK
        good = sidecar.read_bytes()
        sidecar.write_bytes(b"{not json")
        assert packs.ensure_index(tmp_path)["unreadable"] == 1 and _tasks(tmp_path) == {"A"}
        built = evidence_index_retry.file_identity(index)[:2]
        assert packs.blob_bytes(tmp_path, refs["A"][0]) == refs["A"][1]
        _waits(lambda: packs.blob_bytes(tmp_path, refs["B"][0]))
        assert packs.blob_bytes(tmp_path, refs["A"][0]) == refs["A"][1]
        assert not mark.exists() and not packs.index_owed(tmp_path)
        assert maintenance_jobs.job(tmp_path, JOB)["retry"]["names"].keys() == {"B.members.json"}
        assert not _due(tmp_path)  # unchanged and still unreadable: nothing to run
        sidecar.write_bytes(good)  # repaired
        assert _due(tmp_path)
        assert maintenance.run_job(tmp_path, JOB)["state"] == "done"
        assert packs.blob_bytes(tmp_path, refs["B"][0]) == refs["B"][1]
        assert packs.blob_bytes(tmp_path, refs["A"][0]) == refs["A"][1]
        assert evidence_index_retry.file_identity(index)[:2] == built and not mark.exists()  # the same index, repaired
        assert not maintenance_jobs.job(tmp_path, JOB).get("retry") and not _due(tmp_path)


def test_the_idle_index_due_check_reads_the_owed_markers_and_never_walks_the_descendant_drives(tmp_path, monkeypatch):
    """The job's due-check on a root with several retained child drives answers from the markers alone: the root's own
    mark or missing file, its row's witness, the root's ``CHILD_INDEX`` records and a few stats at each recorded
    address; a walk of the descendant drives (``store_import.descendant_drives``) on a look fails this test. With no
    record and no owed root it is not due; a recorded owed child makes it due, and the run rebuilds it there."""
    children = [tmp_path / "state/headless_tasks/one/data", tmp_path / "state/headless_tasks/two/data",
                tmp_path / "task_drives" / "three"]
    for drive in (tmp_path, *children):
        store_import.ensure_current_store(drive, with_children=False)
        _publish(drive, "kept")
        packs.ensure_index(drive)
    monkeypatch.setattr(store_import, "descendant_drives",
                        lambda *_a, **_kw: pytest.fail("the due-check walked the descendant drives"))
    for child in (False, True):
        assert not evidence_index_retry.due(tmp_path, {}, {}, child)
        assert JOB not in maintenance.due(tmp_path, child=child)
    (packs.packs_dir(children[1]) / packs.DAMAGED_MARK).touch()
    evidence_index_retry.owe_child_index(tmp_path, children[1].resolve())  # boot's record of the debt
    for child in (False, True):
        assert evidence_index_retry.due(tmp_path, {}, {}, child)
        assert JOB in maintenance.due(tmp_path, child=child)
    assert maintenance.run_job(tmp_path, JOB) == {"state": "done", "items": 1}
    assert _tasks(children[1]) == {"kept"} and not _members(tmp_path)
    assert not evidence_index_retry.due(tmp_path, {}, {}, False) and JOB not in maintenance.due(tmp_path)


def test_start_made_archives_read_byte_exact_after_the_index_is_deleted_and_rebuilt_by_the_job(tmp_path, monkeypatch):
    """Archives as an earlier body's packer left them (``tests/_legacy_packs``, proven byte-identical to that
    writer): two settled tasks whose packs hold their call blobs (one blob shared by both), a shared request view
    stored as a skeleton placement with parts, and each task's checkpoint handle; every loose copy gone. With
    ``index.sqlite`` deleted the root owes its index; the ``evidence_index`` job rebuilds it, and then every blob
    reads by its sha alone and every handle through ``handle_bytes``, byte-exact."""
    from ouroboros import observability as obs
    from ouroboros.install_identity import acting_as
    from tests.test_evidence_packs import _task

    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    with acting_as(root):
        store_import.ensure_current_store(root, with_children=False)
        shared = json.dumps({"message": {"content": "an answer both tasks received " + "s" * 3000}}).encode()
        view = {"messages": [{"role": "user", "content": f"Shared turn {n} " + "x" * 2000} for n in range(8)]}
        obs.persist_call(root, task_id="first", call_id="llm_9_request", call_type="llm_request", payload=view)
        legacy.as_an_earlier_body_wrote_it(root)  # the view's skeleton and parts loose, as that body wrote them
        handles = {}
        for task in ("first", "second"):
            handle = f"# focus of {task}\n".encode() + b"h" * 2000
            _refs, handle_ref = _task(root, task, blobs=2, payloads=[shared, f'{{"own": "{task}"}}'.encode()],
                                      handle=handle)
            handles[task] = (handle_ref["path"], handle)
        blobs = {}
        for task in ("first", "second"):
            for kind, sha, size in legacy._manifest_refs(root, task):
                ref = {"sha256": sha, "kind": kind, "encoding": "gzip", "size": size}
                blobs[(kind, sha)] = (ref, packs.blob_bytes(root, ref))
        views = [sha for kind, sha in blobs if kind == "json" and packs.shared_placement_path(root, sha).is_file()]
        assert views and (("json", hashlib.sha256(shared).hexdigest()) in blobs)
        assert legacy.pack_settled(root)["packed"] == 2
        assert not any((root / "observability" / "blobs").glob("*.gz"))  # every loose copy gone
        assert not any(packs.shared_placement_path(root, sha).exists() for sha in views)
        index = packs.packs_dir(root) / packs.INDEX_NAME
        index.unlink()
        assert packs.index_owed(root) and _due(root)
        assert maintenance.run_job(root, JOB)["state"] == "done"
        assert not packs.index_owed(root) and index.is_file() and not _due(root)
        for ref, raw in blobs.values():
            assert packs.blob_bytes(root, ref) == raw  # by its sha alone
        for task, (path, raw) in handles.items():
            assert packs.handle_bytes(root, task, path) == raw
