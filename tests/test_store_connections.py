"""Persistent SQLite connections: cost, lifetime, durability and old-body compatibility."""
import contextlib
import errno
import json
import multiprocessing
import os
import sqlite3
import subprocess
import sys
import threading
import time
import types

import pytest

from ouroboros import store, store_checkpoint, store_connections, store_import, store_switch, usage_store
from tests.test_store import publish


@pytest.fixture(autouse=True)
def release_connections():
    store.close_connections()
    yield
    store.close_connections()


@pytest.mark.parametrize("reader", ["display", "receipt"])
def test_cold_money_display_shares_its_wait_with_metadata(tmp_path, monkeypatch, reader):
    from ouroboros import platform_layer, swarm_receipt_sources

    monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced", lambda _: True)
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    usage_store.migrate_from_journal(tmp_path)
    usage_store.forget(tmp_path)  # neither a ready tier nor a reused connection at first entry
    now, lock_grants, metadata, read_grants = [100.0], [], [], []
    clock = types.SimpleNamespace(monotonic=lambda: now[0])
    for module in (store, store_connections):
        monkeypatch.setattr(module, "time", clock)
    native = sqlite3.connect
    lock = store.process_lock(tmp_path / usage_store.STORE_REL)

    class ObservedLock:
        def acquire(self, *, timeout):
            lock_grants.append(timeout)
            now[0] += 0.125  # half the allowance at cold tier acquisition
            return lock.acquire(timeout=0)

        def release(self):
            lock.release()

    class Observed(store._StoreConnection):
        def execute(self, sql, *args):
            if sql.startswith("SELECT key, value FROM meta WHERE key IN"):
                metadata.append(super().execute("PRAGMA busy_timeout").fetchone()[0])
                now[0] += 0.0625  # another quarter in the first read
            elif sql == "SELECT 1 FROM meta LIMIT 1":
                read_grants.append(super().execute("PRAGMA busy_timeout").fetchone()[0])
            return super().execute(sql, *args)

    def connect(*args, **kwargs):
        return native(*args, **{**kwargs, "factory": Observed})

    monkeypatch.setattr(usage_store, "_process_lock", lambda _: ObservedLock())
    monkeypatch.setattr(sqlite3, "connect", connect)
    for _ in range(2):
        if reader == "display":
            with usage_store.read(tmp_path, allow_stale=True) as txn:
                assert txn.meta("import")["status"] == "completed"
        else:
            assert swarm_receipt_sources._usage(tmp_path, "probe", []) == ([], "complete")
    assert lock_grants == [0.25] and metadata == [125] and read_grants == [62, 250]


@pytest.mark.parametrize("guard", ["budget", "admission"])
def test_cold_deciding_money_read_respects_outer_zero(tmp_path, monkeypatch, guard):
    from ouroboros import settings_setup_contract, usage_admission

    usage_store.migrate_from_journal(tmp_path)
    usage_store.forget(tmp_path)
    monkeypatch.setattr(settings_setup_contract, "resolve_total_budget_usd", lambda: 1.0)
    lock_grants = []

    class BusyLock:
        def acquire(self, *, timeout):
            lock_grants.append(timeout)
            return False

    def busy_ms(txn, _reached):
        return txn.conn.execute("PRAGMA busy_timeout").fetchone()[0]

    with store.acquisition_budget(0) if guard == "budget" else store.admission_acquisition():
        with monkeypatch.context() as patch:
            patch.setattr(usage_store, "_process_lock", lambda _: BusyLock())
            with pytest.raises(usage_store.UsageLockUnavailable) as caught:
                usage_admission._deciding_read(tmp_path, busy_ms, wait=1.0)
            assert caught.value.reason == "contention" and caught.value.rollback_confirmed is True
        assert lock_grants == [0.0]
        assert usage_admission._deciding_read(tmp_path, busy_ms, wait=1.0) == 0


@pytest.mark.skipif(os.name == "nt", reason="native raw-close waits are POSIX only")
@pytest.mark.parametrize("kind", ["current", "dialogue", "usage", "packs"])
def test_name_protocol_lease_has_only_the_wait_left_after_the_sidecar(tmp_path, monkeypatch, kind):
    from ouroboros import dialogue_store, evidence_packs, platform_layer

    monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced", lambda _: False)
    if kind == "current":
        publish(tmp_path, tier=store.TIER_NAME)
        path, name = store.store_path(tmp_path), store.LOCK_NAME
        begin = lambda: store.open_store(tmp_path, write=False, wait_sec=2.0)  # noqa: E731
    elif kind == "dialogue":
        dialogue_store.create(tmp_path, tier=store.TIER_NAME)
        path, name = dialogue_store.path(tmp_path), dialogue_store.LOCK_NAME
        begin = lambda: dialogue_store.transaction(tmp_path, write=False, wait_sec=2.0)  # noqa: E731
    elif kind == "usage":
        with usage_store.read(tmp_path):
            pass  # warm only the tier; the transaction's lease below opens cold
        path, name = tmp_path / usage_store.STORE_REL, usage_store.LOCK_REL.name
        begin = lambda: usage_store.hold(tmp_path, write=False, timeout_sec=2.0)  # noqa: E731
    else:
        evidence_packs.ensure_index(tmp_path)
        path, name = evidence_packs.packs_dir(tmp_path) / evidence_packs.INDEX_NAME, evidence_packs.INDEX_LOCK_NAME
        begin = lambda: evidence_packs.open_index(tmp_path, wait_sec=2.0)  # noqa: E731
    store.close_connections(path)
    info = path.stat()
    now, grants = [100.0], []
    clock = types.SimpleNamespace(monotonic=lambda: now[0])
    for module in (store, store_connections):
        monkeypatch.setattr(module, "time", clock)
    lock, reserve = platform_layer.acquire_exclusive_file_lock, store_connections.reserve_sqlite_inode

    def spent_sidecar(path, *args, **kwargs):
        fd = lock(path, *args, **kwargs)
        if fd is not None and path.name == name:
            now[0] += 1.5
        return fd

    def observe(key, deadline):
        if key == (info.st_dev, info.st_ino):
            grants.append(store_connections.remaining_wait(deadline))
        reserve(key, deadline)

    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", spent_sidecar)
    monkeypatch.setattr(store_connections, "reserve_sqlite_inode", observe)
    with begin() as opened:
        conn = opened.conn if kind in {"current", "usage"} else opened
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 0
    assert grants == ([0.5, 0.5] if kind == "packs" else [0.5])


@pytest.mark.skipif(os.name == "nt", reason="native inode check is POSIX only")
@pytest.mark.parametrize(("after_connect", "code"), [(False, errno.ENOTDIR), (True, errno.EACCES), (True, errno.ELOOP)])
@pytest.mark.parametrize("kind", ["current", "usage"])
def test_native_stat_refusal_stays_a_typed_unavailable_store(tmp_path, monkeypatch, kind, after_connect, code):
    from ouroboros import platform_layer

    tmp_path = tmp_path / "locked-directory"  # the old string test for contention must not match this path
    monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced", lambda _: True)
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    if kind == "current":
        path = publish(tmp_path)
        begin, error_type = store.open_store, store.StoreError
    else:
        with usage_store.read(tmp_path):
            pass
        path = tmp_path / usage_store.STORE_REL
        begin, error_type = usage_store.hold, usage_store.UsageAccountingError
    store.close_connections(path)
    native, stat = sqlite3.connect, os.stat
    did_open, refused = [], []

    def connect(*args, **kwargs):
        conn = native(*args, **kwargs)
        did_open.append(conn)
        return conn

    def fail_at_native_open(name, *args, **kwargs):
        caller = sys._getframe(1)
        if (name in (path, str(path)) and bool(did_open) == after_connect
                and (caller.f_code.co_name in {"counted_connect", "_open_identity"}
                     or (caller.f_back and caller.f_back.f_code.co_name == "_opening_identity"))):
            refused.append(1)
            raise OSError(code, "locked-directory name is uninspectable", str(path))
        return stat(name, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    monkeypatch.setattr(os, "stat", fail_at_native_open)
    with pytest.raises(error_type, match=errno.errorcode[code]) as caught:
        with begin(tmp_path, write=False):
            pytest.fail("uninspectable file was admitted")
    assert refused == [1] and not isinstance(caught.value, (
        store.StoreBusy, store.StoreLost, usage_store.UsageLockUnavailable, usage_store.UsageLedgerCorrupt))
    if after_connect:
        [conn] = did_open
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")
    else:
        assert not did_open


def test_pack_index_writer_retains_commit_wait_after_its_name_wait(tmp_path, monkeypatch):
    from ouroboros import evidence_packs, platform_layer

    monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced", lambda _: True)
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    evidence_packs.ensure_index(tmp_path)
    clock, grants = [100.0], []
    for module in (store, store_connections):
        monkeypatch.setattr(module, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    lock, native = platform_layer.acquire_exclusive_file_lock, sqlite3.connect

    def took_lock(path, *args, **kwargs):
        fd = lock(path, *args, **kwargs)
        if fd is not None and path.name == evidence_packs.INDEX_LOCK_NAME:
            clock[0] += 1.5
        return fd

    class Observed(store._StoreConnection):
        def execute(self, sql, *args):
            if sql in {"BEGIN IMMEDIATE", "COMMIT"}:
                grants.append(super().execute("PRAGMA busy_timeout").fetchone()[0])
            return super().execute(sql, *args)

    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", took_lock)
    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: native(*args, **{**kwargs, "factory": Observed}))
    with evidence_packs.open_index(tmp_path, write=True, wait_sec=2.0) as conn:
        conn.execute("INSERT INTO meta VALUES ('test-note', 'visible')")
    assert grants == [500, 2000]


@pytest.mark.parametrize(("tier", "money"), [
    pytest.param(store.TIER_ENFORCED, False, id='enforced-False'),
    pytest.param(store.TIER_NAME, True, id='name-True'),
])
def test_fifty_reads_open_one_connection_per_thread(tmp_path, monkeypatch, money, tier):
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    if money:
        from ouroboros import platform_layer
        monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced", lambda _path: tier == store.TIER_ENFORCED)
        usage_store.migrate_from_journal(tmp_path)
    else:
        publish(tmp_path, tier=tier)
    store.close_connections()
    opened, statements, observed, failures = [], [], [], []
    real = sqlite3.connect

    def counted(*args, **kwargs):
        conn = real(*args, **kwargs)
        opened.append(conn)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", counted)
    def read():
        try:
            conns = []
            for _ in range(50):
                with usage_store.read(tmp_path) if money else store.open_store(tmp_path, write=False) as txn:
                    assert txn.meta("lock_tier") == tier
                    conns.append(txn.conn)
                assert not txn.conn.in_transaction
            assert all(conn is conns[0] for conn in conns)
            observed.append(conns[0])
        except BaseException as exc:
            failures.append(exc)

    read()
    worker = threading.Thread(target=read)
    worker.start()
    worker.join(10)
    assert not worker.is_alive() and failures == []
    assert len(opened) == 2 and observed[0] is not observed[1]
    assert statements.count("PRAGMA synchronous = FULL") == 2
    assert statements.count("PRAGMA journal_mode = PERSIST") == 2
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        observed[1].execute("SELECT 1")  # the thread's end disposes its connections
    assert observed[0].execute("SELECT 1").fetchone()[0] == 1


def test_a_thread_that_touches_many_stores_keeps_only_its_recent_handles_open(tmp_path):
    """A long-lived thread (a server worker, a test process) touches many stores over its life:
    child drives, other roots. It keeps the recently leased handles, the hot one included, and
    closes the least recently used idle ones instead of holding a descriptor per store forever."""
    hot = tmp_path / "hot"
    publish(hot)
    with store.open_store(hot, write=False) as txn:
        hot_conn = txn.conn
    seen = []
    for index in range(3 * store_connections._THREAD_POOL_LIMIT):
        root = tmp_path / f"child-{index}"
        publish(root)
        with store.open_store(root, write=False) as txn:
            seen.append(txn.conn)
        with store.open_store(hot, write=False) as txn:  # the root store is read between them
            assert txn.conn is hot_conn
    pool = store_connections._LOCAL_CONNECTIONS.owner.pool
    assert len(pool.entries) <= store_connections._THREAD_POOL_LIMIT
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        seen[0].execute("SELECT 1")  # the least recently used idle handle was closed
    assert seen[-1].execute("SELECT 1").fetchone()[0] == 1 and hot_conn.execute("SELECT 1").fetchone()[0] == 1


@pytest.mark.parametrize("retire", ["eviction", "identity", "thread_exit"])
def test_an_idle_close_does_not_stop_an_unrelated_lease_or_look_drained(tmp_path, monkeypatch, retire):
    """While a retired handle is physically closing, its directory is not safe to move.
    The close must not make another thread wait for an unrelated SQLite lease."""
    old = publish(tmp_path / "old")
    new = publish(tmp_path / "neighbor")
    monkeypatch.setattr(store_connections, "_THREAD_POOL_LIMIT", 1)
    closing, release, finished = (threading.Event() for _ in range(3))
    real_close, victim, seen = store._StoreConnection.close, [], []

    def close(conn):
        if victim and conn is victim[0]:
            closing.set()
            assert release.wait(20)
        real_close(conn)

    def retire_victim():
        with store.connection(old, store.TIER_ENFORCED, identity=(1, 1)) as conn:
            victim.append(conn)
        if retire != "thread_exit":
            target = old if retire == "identity" else new
            with store.connection(target, store.TIER_ENFORCED, identity=(2, 1)) as conn:
                assert conn is not victim[0]
                seen.append(conn.execute("SELECT 1").fetchone()[0])

    def check_neighbor():
        with store.connection(new, store.TIER_ENFORCED) as conn:
            assert conn.execute("SELECT 1").fetchone()[0] == 1
        with pytest.raises(store.StoreBusy, match="still in use at handoff"):
            with store.drained_connections_under(old.parent.parent):
                pytest.fail("the drive looked drained before physical close")
        if retire == "eviction":
            with pytest.raises(store.StoreBusy, match="still in use at handoff"):
                with store.drained_connections_under(new.parent.parent):
                    pytest.fail("the already probed target was not reserved during eviction")
        finished.set()

    monkeypatch.setattr(store._StoreConnection, "close", close)
    retiring, neighbor = threading.Thread(target=retire_victim), threading.Thread(target=check_neighbor)
    retiring.start()
    try:
        assert closing.wait(10)
        neighbor.start()
        # Finish the neighbor's thread-exit close before eviction opens the same file.
        # On Windows those two SQLite operations can contend independently of the pool guard.
        neighbor.join(10)
        assert not neighbor.is_alive() and finished.is_set()
    finally:
        release.set()
        retiring.join(20)
        if neighbor.ident is not None:
            neighbor.join(20)
    assert not retiring.is_alive() and not neighbor.is_alive()
    assert seen == ([] if retire == "thread_exit" else [1])
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        victim[0].execute("SELECT 1")


def test_failed_eviction_releases_target_and_leaves_victim_available(tmp_path, monkeypatch):
    old, new = publish(tmp_path / "old"), publish(tmp_path / "target")
    monkeypatch.setattr(store_connections, "_THREAD_POOL_LIMIT", 1)
    with store.connection(old, store.TIER_ENFORCED) as victim:
        pass
    with monkeypatch.context() as patch:
        def refused_close(conn):
            assert conn is victim
            raise OSError("close interrupted")

        patch.setattr(store._StoreConnection, "close", refused_close)
        with pytest.raises(OSError, match="close interrupted"):
            with store.connection(new, store.TIER_ENFORCED):
                pytest.fail("the failed eviction did not stop the requested open")
        with store.drained_connections_under(new.parent.parent):
            pass  # an exceptional exit leaves no pending target lease
        with store.connection(old, store.TIER_ENFORCED) as still_cached:
            assert still_cached is victim


@contextlib.contextmanager
def _stopped_close(path, target, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    close, failures = store._StoreConnection.close, []

    def paused(conn):
        if conn is target:
            entered.set()
            assert release.wait(20)
        close(conn)

    def retire():
        try:
            store.close_connections(path)
        except BaseException as exc:
            failures.append(exc)
            entered.set()

    monkeypatch.setattr(store._StoreConnection, "close", paused)
    worker = threading.Thread(target=retire)
    worker.start()
    try:
        assert entered.wait(10) and not failures
        yield
    finally:
        release.set()
        worker.join(20)
        assert not worker.is_alive() and not failures


def test_pause_retries_when_its_idle_connection_is_closing(tmp_path, monkeypatch):
    from ouroboros import owner_pause
    from ouroboros.task_results import stamp_task_result_schema

    root = tmp_path.resolve()
    path = publish(root, stamp_task_result_schema({"task_id": "root", "status": "running"}))
    with store.open_store(root, write=False) as txn:
        target = txn.conn
    retries = []
    with contextlib.ExitStack() as closing:
        closing.enter_context(_stopped_close(path, target, monkeypatch))

        def release_on_retry(delay):
            assert not retries and delay > 0
            retries.append(delay)
            closing.close()
            assert not owner_pause.read_fence(root, "root")

        monkeypatch.setattr(owner_pause, "time", types.SimpleNamespace(
            monotonic=lambda: 0.0, time=time.time, sleep=release_on_retry))
        fence, created = owner_pause.install_fence(root, "root", request_id="pause-during-close")
    assert len(retries) == 1 and created
    assert owner_pause.read_fence(root, "root") == fence
    assert fence["generation"] == 1 and fence["state"] == owner_pause.FENCE_REQUESTED


def test_nested_held_state_defers_while_a_move_blocks_its_lease(tmp_path, monkeypatch):
    from ouroboros import owner_held_state, task_store

    root = tmp_path.resolve()
    publish(root, {"task_id": "root", "status": "running"})
    ctx = types.SimpleNamespace(task_id="root", drive_root=root, _open_relays={"r": {"relay_id": "r"}})
    close_under = store_connections._close_under

    def close_with_nested_write(subtree):
        # The move has fenced new leases, but hasn't found the active outer lease yet.
        owner_held_state.persist_held_state(ctx)
        assert ctx._held_state_dirty is True
        assert outer.conn.in_transaction and outer.load("root").get("open_relays") is None
        close_under(subtree)

    with store.open_store(root, write=True) as outer:
        outer.set_meta("keep_outer_write", True)
        with monkeypatch.context() as patch:
            patch.setattr(store_connections, "_close_under", close_with_nested_write)
            with pytest.raises(store.StoreBusy, match="still in use at handoff") as caught:
                with store.drained_connections_under(root):
                    pytest.fail("an active outer write was treated as drained")
        assert not getattr(caught.value, "rollback_confirmed", False)

    owner_held_state.flush_held_state(ctx)
    assert ctx._held_state_dirty is False
    assert task_store.read_document(root, "root")["open_relays"] == ctx._open_relays
    with store.open_store(root, write=False) as txn:
        assert txn.meta("keep_outer_write") is True


def test_history_thread_cleanup_disposes_other_handles_during_concurrent_close(tmp_path, monkeypatch):
    old, other = publish(tmp_path / "old"), publish(tmp_path / "other")
    with contextlib.ExitStack() as concurrent:
        with store.thread_read_connections():
            with store.connection(old, store.TIER_ENFORCED) as target:
                assert target.execute("SELECT 1").fetchone()[0] == 1
            with store.connection(other, store.TIER_ENFORCED) as neighbor:
                assert neighbor.execute("SELECT 1").fetchone()[0] == 1
            concurrent.enter_context(_stopped_close(old, target, monkeypatch))
        # The history scope exited while the other thread still owns the physical close.
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            neighbor.execute("SELECT 1")
        with pytest.raises(store.StoreBusy):  # ordinary thread exit doesn't weaken a handoff
            with store.drained_connections_under(old.parent.parent):
                pytest.fail("the other close is still in flight")


@pytest.mark.skipif(os.name == "nt", reason="Windows cannot rename an open rollback database")
def test_an_absent_probe_skips_an_idle_close_in_flight_but_refuses_an_active_lease(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    path = publish(tmp_path)
    moved = path.with_name("old.sqlite")
    with store.open_store(tmp_path, write=False) as txn:
        target = txn.conn
        path.rename(moved)
        try:
            with pytest.raises(store.StoreBusy):
                store.probe(tmp_path)
        finally:
            moved.rename(path)
    path.rename(moved)
    with _stopped_close(path, target, monkeypatch):
        assert store.probe(tmp_path) == ("absent", None)
    assert moved.exists()


@pytest.mark.parametrize("door", ["warm-read", "warm-hold", "cold-meta"])
def test_usage_store_typed_refusal_before_its_transaction(tmp_path, door):
    usage_store.migrate_from_journal(tmp_path)
    with usage_store.read(tmp_path):
        pass
    if door == "cold-meta":
        usage_store.forget(tmp_path)
    with store.drained_connections_under(tmp_path):
        original = usage_store.hold(tmp_path) if door == "warm-hold" else usage_store.read(tmp_path)
        with pytest.raises(usage_store.UsageLockUnavailable) as caught:
            with original:
                pytest.fail("the ledger must not enter a transaction on a moving drive")
        assert isinstance(caught.value.__cause__, store.StoreBusy)
        assert caught.value.reason == "contention" and caught.value.rollback_confirmed is True
    with usage_store.hold(tmp_path) as txn:
        txn.set_meta("handoff_test", True)


def test_usage_forget_and_uncached_tier_retain_their_contention_reason(tmp_path, monkeypatch):
    usage_store.migrate_from_journal(tmp_path)
    path = tmp_path / usage_store.STORE_REL
    with usage_store.read(tmp_path) as txn:
        target = txn.conn
        tier = txn.meta("lock_tier")
    with _stopped_close(path, target, monkeypatch):
        # A warm ledger lease hits the marked handle before any transaction starts.
        with pytest.raises(usage_store.UsageLockUnavailable) as caught:
            with usage_store.hold(tmp_path):
                pytest.fail("used a handle that is already closing")
        assert caught.value.reason == "contention" and caught.value.rollback_confirmed is True
        # Only the invalidated readiness memo is synthetic; the close and the refusal are real.
        monkeypatch.setitem(usage_store._READY, str(path), ((-1, -1), tier))
        for operation, before_transaction in ((usage_store.forget, False), (lambda root: usage_store.store_tier(root, wait_sec=0), True)):
            with pytest.raises(usage_store.UsageLockUnavailable) as caught:
                operation(tmp_path)
            assert isinstance(caught.value.__cause__, store.StoreBusy)
            assert caught.value.reason == "contention"
            assert getattr(caught.value, "rollback_confirmed", False) is before_transaction
    with usage_store.read(tmp_path) as txn:
        assert txn.meta("import")["status"] == "completed"


def test_usage_acquisition_translation_does_not_relabel_a_started_transaction(tmp_path):
    usage_store.migrate_from_journal(tmp_path)
    error = store.StoreBusy("failure from a caller that already entered", reason="contention")
    with pytest.raises(store.StoreBusy) as caught:
        with usage_store.hold(tmp_path) as txn:
            txn.set_meta("unfinished", True)
            raise error
    assert caught.value is error
    with usage_store.read(tmp_path) as txn:
        assert txn.meta("unfinished") is None


def test_connection_reuse_keeps_revision_barrier_and_rollback_semantics(tmp_path):
    publish(tmp_path)
    with store.open_store(tmp_path, write=True) as txn:
        txn.set_meta("value", 1)
        conn = txn.conn
    for barrier in (False, True):
        with store.open_store(tmp_path, write=True, barrier=barrier) as txn:
            assert txn.conn is conn and txn.revision() == 1
    with pytest.raises(ValueError):
        with store.open_store(tmp_path, write=True) as txn:
            txn.set_meta("value", 2)
            raise ValueError("rollback")
    with pytest.raises(store.StoreError, match="barrier transaction wrote"):
        with store.open_store(tmp_path, write=True, barrier=True) as txn:
            txn.set_meta("value", 3)
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.meta("value") == 1 and txn.revision() == 1
    assert not conn.in_transaction


def test_reused_connection_obeys_each_acquisition_budget(tmp_path):
    publish(tmp_path)
    # The first pooled lease spends part of its allowance opening the connection.
    with store.open_store(tmp_path, write=False) as txn:
        conn = txn.conn
    for budget, expected in ((None, 10000), (0, 0), (0.125, 125), (None, 10000)):
        with store.acquisition_budget(budget) if budget is not None else contextlib.nullcontext():
            with store.open_store(tmp_path, write=False) as txn:
                assert txn.conn is conn
                assert txn.conn.execute("PRAGMA busy_timeout").fetchone()[0] == expected
    with store.admission_acquisition():
        with store.open_store(tmp_path, write=False) as txn:
            assert txn.conn is conn
            assert txn.conn.execute("PRAGMA busy_timeout").fetchone()[0] == 0
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.conn is conn
        assert txn.conn.execute("PRAGMA busy_timeout").fetchone()[0] == 10000


@pytest.mark.skipif(os.name == "nt", reason="POSIX inode reservations")
@pytest.mark.parametrize("kind", ["current", "usage", "second_raw_batch"])
def test_cold_lease_spends_close_and_sql_contention_from_one_allowance(tmp_path, monkeypatch, kind):
    """Real raw close and SQLite write lock; move only the observed allowance clock, not the threads."""
    from ouroboros import platform_layer

    monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced", lambda *_a, **_k: True)
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    if kind == "usage":
        with usage_store.hold(tmp_path):
            pass  # warm the tier facts, not the reader thread's handle
        path = tmp_path / usage_store.STORE_REL
        lease = lambda: usage_store.hold(tmp_path, timeout_sec=20, remaining_sec=lambda: 60)  # noqa: E731
        busy_type = usage_store.UsageLockUnavailable
    else:
        path = publish(tmp_path)
        lease = lambda: store.open_store(tmp_path, write=True, wait_sec=20)  # noqa: E731
        busy_type = store.StoreBusy
    store.close_connections(path)
    raw = store.open_for_read(path)
    key = raw._key
    closing, release, waiting = (threading.Event() for _ in range(3))
    now, order, failures, typed = [100.0], [], [], []
    clock = types.SimpleNamespace(monotonic=lambda: now[0], sleep=time.sleep)
    guard, real_connect = store_connections._INODE_GUARD, sqlite3.connect
    wait = guard.wait

    class RecordClose:
        def __init__(self, handle, first):
            self.handle, self.first = handle, first

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def close(self):
            if self.first:
                closing.set()
                if not release.wait(10):
                    failures.append("raw close was not released")
            self.handle.close()
            order.append("first" if self.first else "second")

    def observe_wait(timeout=None):
        if threading.current_thread() is reader:
            waiting.set()
        return wait(timeout)

    class ObserveSql(store._StoreConnection):
        def execute(self, sql, *args, **kwargs):
            if sql == "PRAGMA synchronous = FULL":
                assert super().execute("PRAGMA busy_timeout").fetchone()[0] == 125
            if sql == "BEGIN IMMEDIATE":
                assert super().execute("PRAGMA busy_timeout").fetchone()[0] == 125
                with contextlib.closing(real_connect(path, isolation_level=None, timeout=0)) as blocker:
                    blocker.execute("BEGIN IMMEDIATE")
                    return super().execute(sql, *args, **kwargs)  # real typed contention
            return super().execute(sql, *args, **kwargs)

    def observe_open(target, *args, **kwargs):
        if threading.current_thread() is reader and str(target).startswith(path.as_uri() + "?"):
            assert order == ["first"], order
            assert kwargs["timeout"] == 0.25
            order.append("open")
            conn = real_connect(target, *args, **kwargs)
            now[0] += 0.125  # native open spends part of the same grant before configuration
            return conn
        return real_connect(target, *args, **kwargs)

    def acquire():
        try:
            with pytest.raises(busy_type) as caught:
                with lease():
                    pytest.fail("entered while SQLite held the write lock")
            typed.append(caught.value)
        except BaseException as exc:
            failures.append(exc)
        finally:
            waiting.set()

    entry = store._INODES[key]
    entry.files[0] = RecordClose(entry.files[0], first=True)
    monkeypatch.setattr(store, "time", clock)
    monkeypatch.setattr(store_connections, "time", clock)
    monkeypatch.setattr(guard, "wait", observe_wait)
    monkeypatch.setattr(store, "_StoreConnection", ObserveSql)
    monkeypatch.setattr(sqlite3, "connect", observe_open)
    closer = threading.Thread(target=raw.close, daemon=True)
    reader = threading.Thread(target=acquire, daemon=True)
    closer.start()
    try:
        assert closing.wait(10)
        reader.start()
        assert waiting.wait(10) and not failures
        if kind == "second_raw_batch":
            alias = path.with_name("alias.sqlite")
            alias.symlink_to(path)
            with store.open_for_read(alias):
                entry.files[0] = RecordClose(entry.files[0], first=False)
        now[0] += 19.75
    finally:
        release.set()
        closer.join(10)
        if reader.ident is not None:
            reader.join(10)
    assert not (reader.is_alive() or closer.is_alive()) and not failures
    assert order == (["first", "open", "second"] if kind == "second_raw_batch" else ["first", "open"])
    assert key not in store._INODES
    [error] = typed
    assert error.reason == "contention" and error.rollback_confirmed is True
    assert error.__cause__.store_busy_timeout_sec == 0.125


def test_idle_reader_sees_a_later_independent_commit(tmp_path):
    path = publish(tmp_path)
    with store.open_store(tmp_path, write=False) as txn:
        conn = txn.conn
        assert txn.meta("later") is None
    with contextlib.closing(sqlite3.connect(path, isolation_level=None, timeout=0)) as other:
        other.execute("INSERT INTO meta VALUES ('later', '42')")
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.conn is conn and txn.meta("later") == 42


def test_delete_and_persist_writers_interleave_with_full_durability(tmp_path, monkeypatch):
    """An older body (SQLite's default DELETE journal) and this one (PERSIST) write the same store in
    turn. Two bodies never run at once (the PID lock admits one), and within one install every process
    picks the same mode (a boot lock-tier re-record no longer leaves the server in DELETE mode: see
    test_store_import), so on Windows each turn of the older writer comes after this process let its
    handles go, as its exit does. There a PERSIST connection keeps its journal open for as long as it
    lives (the VFS reports UNDELETABLE_WHEN_OPEN and opens files without FILE_SHARE_DELETE), and the
    DELETE-mode commit, which deletes the journal, fails with a disk I/O error (SQLITE_IOERR_DELETE)
    while any such handle is open. POSIX closes that journal when the lock drops, so there this
    process's cached writer stays open across the foreign DELETE commits, which the test keeps covering."""
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    path = publish(tmp_path)
    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as old:
        assert old.execute("PRAGMA journal_mode=DELETE").fetchone()[0] == "delete"
        for number in range(5):
            old.execute("INSERT OR REPLACE INTO meta VALUES ('number', ?)", (str(number),))
            with store.open_store(tmp_path, write=True) as txn:
                assert txn.meta("number") == number
                assert txn.conn.execute("PRAGMA journal_mode").fetchone()[0] == "persist"
                assert txn.conn.execute("PRAGMA synchronous").fetchone()[0] == 2
                assert txn.conn.execute("PRAGMA journal_size_limit").fetchone()[0] == store_checkpoint.JOURNAL_SIZE_LIMIT
                # a rollback journal has no log: SQLite's own checkpoint threshold stays as it was (store_checkpoint)
                assert txn.conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0] == store_checkpoint.inline_frames()
                txn.set_meta("reply", number)
            if os.name == "nt":  # this body's turn ends as its exit ends it there: its handles let go
                store.close_connections(path)
            assert old.execute("SELECT value FROM meta WHERE key='reply'").fetchone()[0] == str(number)
        assert old.execute("PRAGMA journal_mode").fetchone()[0] == "delete"


@pytest.mark.parametrize("wait_sec", [5.0, 0.0], ids=["budget", "no_budget"])
def test_an_explicit_wal_selection_waits_out_another_writer_within_its_budget(tmp_path, monkeypatch, wait_sec):
    """Only a lifecycle owner turns an existing rollback-journal file into WAL (``store_journal``), and
    that switch takes the write lock from inside a read transaction, where SQLite skips the busy handler:
    another connection writing at that moment would fail it at once with "database is locked". The
    selection waits out the writer within its own budget; with no budget it still refuses at once."""
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    path = publish(tmp_path)
    store.close_connections()
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "WAL")
    writer = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    writer.execute("BEGIN IMMEDIATE")  # another connection holds the write lock
    released = threading.Timer(0.3, lambda: writer.execute("ROLLBACK"))
    released.start()
    started = time.monotonic()
    try:
        if not wait_sec:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                store.connect(path, store.TIER_ENFORCED, wait_sec=wait_sec, journal_mode="WAL")
            assert time.monotonic() - started < 0.2, "no budget, no wait"
            return
        conn = store.connect(path, store.TIER_ENFORCED, wait_sec=wait_sec, journal_mode="WAL")
        try:
            assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        finally:
            conn.close()
        assert time.monotonic() - started >= 0.25, "it waited for the writer instead of failing"
    finally:
        released.join(5)
        writer.close()


def _trace_wal_waits(monkeypatch, budget):
    """Observe the helper's clock and the timeout SQLite actually receives, without replacing waits."""
    trace = {"clock": [], "sleeps": [], "attempts": []}

    def clock():
        sample = time.monotonic()
        trace["clock"].append(sample)
        return sample

    def remaining():
        return trace["clock"][0] + budget - trace["clock"][-1]

    def sleep(seconds):
        before = time.monotonic()
        left = remaining()
        time.sleep(seconds)
        trace["sleeps"].append({"remaining": left, "granted": seconds,
                                "elapsed": time.monotonic() - before})

    class Connection(store._StoreConnection):
        def execute(self, sql, *args, **kwargs):
            if not sql.startswith("PRAGMA journal_mode = "):
                return super().execute(sql, *args, **kwargs)
            attempt = {"remaining": remaining(), "started": time.monotonic(),
                       "timeout_ms": super().execute("PRAGMA busy_timeout").fetchone()[0]}
            try:
                return super().execute(sql, *args, **kwargs)
            finally:
                attempt["elapsed"] = time.monotonic() - attempt["started"]
                trace["attempts"].append(attempt)

    monkeypatch.setattr(store, "time", types.SimpleNamespace(monotonic=clock, sleep=sleep))
    monkeypatch.setattr(store, "_StoreConnection", Connection)
    return trace


def test_an_explicit_wal_selection_never_waits_past_its_budget(tmp_path, monkeypatch):
    """The waits of an explicit WAL selection add up to its budget, not more: retries that a writer refuses at
    once, then an attempt that a remaining reader holds in SQLite's busy handler, which may wait only
    for what is left (the connection's own busy timeout would allow the whole budget again). The writer
    lets go halfway. Check waits granted against the helper's sampled deadline: under macOS CPU
    contention SQLite's busy handler can take much longer than the timeout it was given. Setup
    and native scheduling time are diagnostics, not additional waits granted by the helper."""
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    path = publish(tmp_path)
    store.close_connections()
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "WAL")
    reader = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM meta").fetchall()  # a reader that stays through the budget
    writer = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    writer.execute("BEGIN IMMEDIATE")  # a writer that lets go halfway through it
    released_at = []
    released = threading.Timer(2.0, lambda: (writer.execute("ROLLBACK"), released_at.append(time.monotonic())))
    released.start()
    budget = 4.0
    trace = _trace_wal_waits(monkeypatch, budget)
    started = time.monotonic()
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            store.connect(path, store.TIER_ENFORCED, wait_sec=budget, journal_mode="WAL")
        finished = time.monotonic()
        phases = json.dumps({"setup_sec": trace["clock"][0] - started,
                             "total_sec": finished - started, "released_at": released_at, **trace})
        # Only a writer that let go before the open ended put the reader's wait to the test.
        assert released_at and released_at[0] < finished, phases
        assert len(trace["attempts"]) > 1 and trace["sleeps"], phases
        assert all(0 < wait["granted"] <= wait["remaining"] for wait in trace["sleeps"]), phases
        # SQLite's timeout is an integer millisecond; a final sub-ms remainder may grant 1 ms.
        assert all(0 <= attempt["timeout_ms"] <= attempt["remaining"] * 1000 + 1
                   for attempt in trace["attempts"]), phases
        assert trace["attempts"][-1]["timeout_ms"] < budget * 1000, phases
    finally:
        released.join(10)
        writer.close()
        reader.execute("ROLLBACK")
        reader.close()


@pytest.mark.parametrize("case", [
    "transient", "persistent", "other_io", "untyped", "later", "expired", "no_wait",
    "woke_late", "name", "create", "handoff", "journal_change", "other_platform",
])
def test_windows_cold_truncate_reopens_once_before_any_transaction(tmp_path, monkeypatch, case):
    """#5216: a killed writer can leave the next Windows open unable to truncate during recovery."""
    path = tmp_path / "store.sqlite"
    sqlite3.connect(path).close()
    now, grants, closed, sleeps = [100.0], [], [], []

    def sleep(seconds):
        assert closed and len(closed) == len(grants)
        assert 0 < seconds <= 0.25 - (now[0] - 100.0)
        sleeps.append(seconds)
        now[0] += 0.25 if case == "woke_late" else seconds

    clock = types.SimpleNamespace(monotonic=lambda: now[0], sleep=sleep)
    monkeypatch.setattr(store, "time", clock)
    monkeypatch.setattr(store_connections, "time", clock)
    monkeypatch.setattr(store, "sys", types.SimpleNamespace(platform="linux" if case == "other_platform" else "win32"))

    class Probe(store._StoreConnection):
        def execute(self, sql, *args, **kwargs):
            if sql == "PRAGMA synchronous = FULL":
                assert len(closed) == len(grants)
                grants.append(super().execute("PRAGMA busy_timeout").fetchone()[0])
                now[0] += 0.25 if case == "expired" else 0.125
            target = "PRAGMA journal_mode" if case == "later" else "PRAGMA synchronous = FULL"
            if sql == target and (len(grants) == 1 or case == "persistent"):
                error = sqlite3.OperationalError("disk I/O error")
                if case != "untyped":
                    error.sqlite_errorname = "SQLITE_IOERR_WRITE" if case == "other_io" else "SQLITE_IOERR_TRUNCATE"
                raise error
            return super().execute(sql, *args, **kwargs)

        def close(self):
            super().close()
            closed.append(self)

    monkeypatch.setattr(store, "_StoreConnection", Probe)
    tier = store.TIER_NAME if case == "name" else store.TIER_ENFORCED
    mode = {"handoff": "", "journal_change": "WAL"}.get(case)
    wait = 0.0 if case == "no_wait" else 0.25
    if case == "transient":
        with contextlib.closing(store.connect(path, tier, wait_sec=wait)) as conn:
            assert conn is not closed[0]
            assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2
            assert not conn.in_transaction
    else:
        with pytest.raises(sqlite3.OperationalError, match="disk I/O error") as failure:
            store.connect(path, tier, wait_sec=wait, create=case == "create", journal_mode=mode)
        assert failure.value.rollback_confirmed
    if case in ("transient", "persistent"):
        assert len(sleeps) == 1
        assert grants == [250, int((100.25 - (100.125 + sleeps[0])) * 1000)]
    else:
        assert len(sleeps) == int(case == "woke_late")
        assert grants == [0 if case in ("name", "no_wait") else 250]
    assert len(closed) == len(grants)


def test_wal_retry_uses_time_left_after_open_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    path = publish(tmp_path)
    now, grants = [100.0], []

    class Probe(store._StoreConnection):
        def execute(self, sql, *args, **kwargs):
            if sql == "PRAGMA synchronous = FULL":
                now[0] += 1.75
            if sql == "PRAGMA journal_mode = WAL":
                grants.append(super().execute("PRAGMA busy_timeout").fetchone()[0])
                if len(grants) == 1:
                    now[0] += 0.125
                    raise sqlite3.OperationalError("database is locked")
            return super().execute(sql, *args, **kwargs)

    def advance(seconds):
        now[0] += seconds

    clock = types.SimpleNamespace(monotonic=lambda: now[0], sleep=advance)
    monkeypatch.setattr(store, "time", clock)
    monkeypatch.setattr(store_connections, "time", clock)
    monkeypatch.setattr(store, "_StoreConnection", Probe)
    with contextlib.closing(store.connect(path, store.TIER_ENFORCED, wait_sec=2.0, journal_mode="WAL")) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == grants[-1]
    assert len(grants) == 2 and grants[0] == 250 and 0 < grants[1] <= 115, grants


def test_leaving_wal_with_another_wal_connection_open_still_refuses_at_once(tmp_path, monkeypatch):
    """Only the switch INTO WAL waits. Leaving WAL needs every other WAL connection gone, and each keeps its
    shared lock for its life, so a lifecycle request for PERSIST on a WAL store (an older SQLite, an unknown
    filesystem) with another connection idle in it refuses at once, instead of waiting out its whole budget
    for the same refusal. The 1 s line sits far below the 4 s budget and far above a refusal at once."""
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    path = publish(tmp_path)
    store.close_connections()
    idle = sqlite3.connect(path, isolation_level=None)
    try:
        assert idle.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"  # another body's WAL store
        idle.execute("SELECT * FROM meta").fetchall()  # and its connection, idle and open for its life
        started = time.monotonic()
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            store.connect(path, store.TIER_ENFORCED, wait_sec=4.0, journal_mode="PERSIST")
        assert time.monotonic() - started < 1.0, "leaving WAL refuses at once"
    finally:
        idle.close()


def test_handoff_closes_other_threads_idle_connections_before_rename(tmp_path):
    path = publish(tmp_path)
    ready, release = threading.Event(), threading.Event()
    held, failures = [], []
    def reader():
        try:
            with store.open_store(tmp_path, write=False) as txn:
                held.append(txn.conn)
            ready.set()
            assert release.wait(10)
        except BaseException as exc:
            failures.append(exc)
    worker = threading.Thread(target=reader)
    worker.start()
    try:
        assert ready.wait(5)
        store.prepare_handoff(path, store.TIER_ENFORCED)
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            held[0].execute("SELECT 1")
        assert store.held_descriptor(path) is None
        retired = path.with_name("retired.sqlite")
        os.replace(path, retired)
        with contextlib.closing(sqlite3.connect(retired)) as conn:
            assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    finally:
        release.set()
        worker.join(10)
    assert not worker.is_alive() and failures == []


def test_handoff_refuses_active_transaction_and_succeeds_after_release(tmp_path):
    path = publish(tmp_path)
    with store.open_store(tmp_path, write=True) as txn:
        txn.set_meta("kept", True)
        with pytest.raises(store.StoreBusy):
            store.prepare_handoff(path, store.TIER_ENFORCED)
        assert txn.meta("kept") is True and txn.conn.in_transaction
    store.prepare_handoff(path, store.TIER_ENFORCED)
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.meta("kept") is True


@pytest.mark.skipif(os.name == "nt", reason="POSIX shares raw descriptors per inode")
@pytest.mark.parametrize("kind", ["current", "usage"])
@pytest.mark.parametrize("rollback", [False, True], ids=["committed", "rolled-back"])
def test_handoff_refusal_reports_the_transaction_not_the_reopen(tmp_path, monkeypatch, kind, rollback):
    if kind == "current":
        path = publish(tmp_path)
        lease = lambda: store.open_store(tmp_path, write=True, service=True)  # noqa: E731
        export_key, export_value, busy = "phase", store.EXPORTING, store.StoreBusy
    else:
        from ouroboros import platform_layer

        monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced", lambda _: True)
        usage_store.migrate_from_journal(tmp_path)
        path = tmp_path / usage_store.STORE_REL
        lease = lambda: usage_store.hold(tmp_path, exporting=True)  # noqa: E731
        export_key, export_value, busy = "export", {"status": "pending"}, usage_store.UsageLockUnavailable
    if rollback:
        # A transaction starting from an export already in progress owes cleanup even when its own body fails.
        with lease() as txn:
            txn.set_meta(export_key, export_value)

    closing, release = threading.Event(), threading.Event()
    real_prepare, failed_reopen = store.prepare_handoff, []
    closer = None

    def prepare(target, tier, **kwargs):
        assert target == path
        store.close_connections(path)  # real cache drain, with the raw descriptor still borrowed
        closer.start()
        assert closing.wait(10)
        try:
            with store.acquisition_budget(0):
                return real_prepare(target, tier, **kwargs)
        except sqlite3.OperationalError as exc:
            failed_reopen.append(exc)
            raise

    monkeypatch.setattr(store, "prepare_handoff", prepare)
    try:
        with pytest.raises(busy, match="original write failure" if rollback else "raw descriptor is closing") as caught:
            with lease() as txn:
                txn.set_meta(export_key, export_value)
                txn.set_meta("handoff_marker", "retained")
                reader = store.open_for_read(path)
                key = reader._key
                entry = store._INODES[key]
                handle = entry.files[0]

                class PausedHandle:
                    def __getattr__(self, name):
                        return getattr(handle, name)

                    def close(self):
                        closing.set()
                        assert release.wait(10)
                        handle.close()

                entry.files[0] = PausedHandle()
                closer = threading.Thread(target=reader.close)
                if rollback:
                    raise sqlite3.OperationalError("database is locked: original write failure")
    finally:
        release.set()
        if closer is not None:
            if closer.ident is None:
                reader.close()
            else:
                closer.join(10)
            assert not closer.is_alive()
    assert len(failed_reopen) == 1 and failed_reopen[0].rollback_confirmed is True
    assert caught.value.reason == "contention" and caught.value.rollback_confirmed is rollback
    # Never infer the first write's fate from a refused second connection.
    with contextlib.closing(sqlite3.connect(path)) as conn:
        row = conn.execute("SELECT value FROM meta WHERE key='handoff_marker'").fetchone()
    if rollback:
        assert row is None
    else:
        assert json.loads(row[0]) == "retained"


@pytest.mark.parametrize("kind", ["current", "usage"])
def test_committed_handoff_refusal_reacquiring_name_lock(tmp_path, monkeypatch, kind):
    if kind == "current":
        path = publish(tmp_path, tier=store.TIER_NAME)
        owner, name, busy = store, "name_lock", store.StoreBusy
        lease = lambda: store.open_store(tmp_path, write=True, service=True)  # noqa: E731
        export_key, export_value = "phase", store.EXPORTING
    else:
        from ouroboros import platform_layer

        monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced", lambda _: False)
        usage_store.migrate_from_journal(tmp_path)
        path = tmp_path / usage_store.STORE_REL
        owner, name, busy = usage_store, "_named_lock", usage_store.UsageLockUnavailable
        lease = lambda: usage_store.hold(tmp_path, exporting=True)  # noqa: E731
        export_key, export_value = "export", {"status": "pending"}
    acquire = getattr(owner, name)
    refused = busy("fixture: name re-acquisition refused", reason="contention")
    refused.rollback_confirmed = True  # local fact: this acquisition entered no new transaction
    written = False

    def name_lock(*args, **kwargs):
        if written:
            raise refused
        return acquire(*args, **kwargs)

    monkeypatch.setattr(owner, name, name_lock)
    with pytest.raises(busy, match="name re-acquisition refused") as caught:
        with lease() as txn:
            txn.set_meta(export_key, export_value)
            txn.set_meta("handoff_marker", "retained")
            written = True
    assert caught.value is refused and caught.value.rollback_confirmed is False
    with contextlib.closing(sqlite3.connect(path)) as conn:
        assert json.loads(conn.execute("SELECT value FROM meta WHERE key='handoff_marker'").fetchone()[0]) == "retained"


@pytest.mark.parametrize("spelling", ["real", "linked"])
def test_a_folder_about_to_move_releases_every_threads_handles_inside_it_and_keeps_the_rest(tmp_path, spelling):
    """Windows moves no folder while a file below it is open: every thread's idle handles on
    stores inside the folder close, an active lease inside it refuses, and a store outside it
    keeps its handle. A linked spelling of the folder names the same files."""
    drive, other = tmp_path / "drive", tmp_path / "drive2"  # a sibling sharing the name's prefix
    publish(drive)
    publish(other)
    leased = drive
    if spelling == "linked":
        leased = tmp_path / "linked"
        try:
            leased.symlink_to(drive, target_is_directory=True)
        except OSError as exc:  # Windows without the symlink privilege
            pytest.skip(f"no symlinks here: {exc}")
    ready, release = threading.Event(), threading.Event()
    held, failures = {}, []

    def reader():
        try:
            for name, root in (("drive", leased), ("other", other)):
                with store.open_store(root, write=False) as txn:
                    held[name] = txn.conn
            ready.set()
            assert release.wait(10)
        except BaseException as exc:
            failures.append(exc)

    worker = threading.Thread(target=reader)
    worker.start()
    try:
        assert ready.wait(5)
        with store.open_store(drive, write=True) as txn:
            with pytest.raises(store.StoreBusy):
                store.close_connections_under(drive)
            txn.set_meta("kept", True)
        store.close_connections_under(drive)
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            held["drive"].execute("SELECT 1")
        assert held["other"].execute("SELECT 1").fetchone()[0] == 1
        moved = tmp_path / "moved"
        os.replace(drive, moved)
        with store.open_store(moved, write=False) as txn:
            assert txn.meta("kept") is True
    finally:
        release.set()
        worker.join(10)
    assert not worker.is_alive() and failures == []


@pytest.mark.parametrize("money", [False, True])
def test_export_closes_connections_and_leaves_delete_file(tmp_path, money):
    if money:
        usage_store.migrate_from_journal(tmp_path)
        with usage_store.read(tmp_path) as txn:
            conn = txn.conn
        result = usage_store.export_journal(tmp_path)
        path = tmp_path / "state" / result["store_retired_as"]
    else:
        publish(tmp_path)
        with store.open_store(tmp_path, write=True) as txn:
            conn = txn.conn
            txn.set_meta("phase", store.EXPORTING)
        store_import.export_facts(tmp_path)
        path = tmp_path / "state" / store_switch._retire(tmp_path)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")
    with contextlib.closing(sqlite3.connect(path)) as exported:
        assert exported.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        assert exported.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert not path.with_name(path.name + "-journal").exists()


def test_replaced_file_drops_the_old_cached_connection(tmp_path, monkeypatch):
    # Only a rollback-journal file is replaced under an idle handle: an idle WAL handle keeps a shared
    # lock that every handoff out of WAL waits for, and a WAL file renamed over leaves its log to the
    # next file of that name (sqlite.org/howtocorrupt.html, "mispairing database files and hot journals").
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    path = publish(tmp_path)
    replacement = publish(tmp_path / "new")
    with store.open_store(tmp_path, write=True) as txn:
        old = txn.conn
        txn.set_meta("old", True)
    if os.name == "nt":
        store.close_connections(path)  # Windows cannot replace an open database
    os.replace(replacement, path)
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.conn is not old and txn.meta("old") is None
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        old.execute("SELECT 1")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_fork_closes_parent_cache_and_child_opens_its_own_connection(tmp_path, monkeypatch):
    publish(tmp_path)
    with store.open_store(tmp_path, write=False) as txn:
        inherited = txn.conn
    # A raw close on a different inode has no cached lease for the fork seam to drain.
    raw = store.open_for_read(publish(tmp_path / "raw"))
    entry = store._INODES[raw._key]
    handle = entry.files[0]
    closing, release, waited = (threading.Event() for _ in range(3))

    class PausedClose:
        def __getattr__(self, name):
            return getattr(handle, name)

        def close(self):
            closing.set()
            release.wait(20)
            handle.close()

    guard = getattr(store, "_INODE_GUARD", None) or store_connections._INODE_GUARD
    wait = guard.wait

    def observe_wait(timeout=None):
        # Release only when the actual pre-fork hook reaches the inode fence.
        if threading.current_thread() is threading.main_thread() and not release.is_set():
            waited.set()
            release.set()
        return wait(timeout)

    entry.files[0] = PausedClose()
    monkeypatch.setattr(guard, "wait", observe_wait)
    ctx = multiprocessing.get_context("fork")
    receiving, sending = ctx.Pipe(duplex=False)
    def child():
        try:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                inherited.execute("SELECT 1")
            with store.open_store(tmp_path, write=True) as txn:
                assert txn.conn is not inherited
                txn.set_meta("child", os.getpid())
            sending.send((os.getpid(), None))
        except BaseException as exc:
            sending.send((os.getpid(), repr(exc)))
        finally:
            sending.close()
    process = ctx.Process(target=child)
    closer = threading.Thread(target=raw.close, daemon=True)
    closer.start()
    try:
        assert closing.wait(10)
        process.start()
        sending.close()
        assert waited.is_set() and handle.closed
        assert receiving.poll(10)
        pid, failure = receiving.recv()
        process.join(10)
        assert process.exitcode == 0 and failure is None and pid != os.getpid()
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            inherited.execute("SELECT 1")
        with store.open_store(tmp_path, write=False) as txn:
            assert txn.conn is not inherited and txn.meta("child") == pid
    finally:
        release.set()
        closer.join(10)
        sending.close()
        if process.pid is not None and process.is_alive():
            process.kill()
            process.join(5)
        receiving.close()


def test_interpreter_exit_closes_both_stores_before_clearing_module_globals(tmp_path):
    publish(tmp_path)
    usage_store.migrate_from_journal(tmp_path)
    script = """
import atexit, pathlib, sqlite3, sys
connections = []
def verify_closed():
    for conn in connections:
        try:
            conn.execute('SELECT 1')
        except sqlite3.ProgrammingError:
            continue
        raise AssertionError('cached connection still open at shutdown')
    print('closed')
atexit.register(verify_closed)
from ouroboros import store, usage_store
root = pathlib.Path(sys.argv[1])
for lease in (store.open_store(root, write=True), usage_store.hold(root)):
    with lease as txn:
        txn.set_meta('exit_check', True)
        connections.append(txn.conn)
"""
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True,
                            text=True, timeout=30)
    assert result.returncode == 0 and result.stdout.strip() == "closed", result.stderr
    assert "Exception ignored" not in result.stderr
    for lease in (store.open_store(tmp_path, write=False), usage_store.read(tmp_path)):
        with lease as txn:
            assert txn.meta("exit_check") is True


def _dialogue_root(root):
    from ouroboros import dialogue_store

    dialogue_store.append(root, "chat", {"ts": "2026-10-25T00:00:00Z", "chat_id": 1, "type": "message"})
    return dialogue_store


def _tiers_leased(monkeypatch) -> list:
    leased, real = [], store.connection
    monkeypatch.setattr(store, "connection", lambda path, tier, **kwargs: leased.append(tier) or real(path, tier, **kwargs))
    return leased


@pytest.mark.parametrize("kind", ["dialogue", "current"])
def test_a_warm_read_lease_states_its_file_outside_the_pool_guard_and_reads_no_header(tmp_path, monkeypatch, kind):
    """A warm read pays its stats before the process-wide pool guard, reads the header tier once per file
    identity, and issues the lease budget, BEGIN, the snapshot's SELECT 1, its query and COMMIT, nothing
    else: on a busy server every syscall and statement is a GIL hand-off."""
    if kind == "dialogue":
        dialogue_store = _dialogue_root(tmp_path)
        lease, query = (lambda: dialogue_store.transaction(tmp_path, write=False)), "SELECT count(*) FROM dialogue"
        tier = dialogue_store.header_tier(tmp_path)
        stats_wanted = [True] if tier == store.TIER_ENFORCED else [True, True]  # a name-tier lease states it behind its lock
    else:
        publish(tmp_path)
        lease, query = (lambda: store.open_store(tmp_path, write=False)), "SELECT count(*) FROM tasks"
        tier, stats_wanted = store.TIER_ENFORCED, [True, True]  # the probe's and the lease's
    with lease() as held:
        warm = held if kind == "dialogue" else held.conn
    stats, reads, statements = [], [], []
    real_identity, real_read = store.file_identity, store._read_header

    def guard_free() -> bool:
        free = []

        def attempt():
            if store._CONNECTION_GUARD.acquire(blocking=False):
                store._CONNECTION_GUARD.release()
                free.append(True)
        helper = threading.Thread(target=attempt)
        helper.start()
        helper.join(5)
        return bool(free)

    monkeypatch.setattr(store, "file_identity", lambda path: stats.append(guard_free()) or real_identity(path))
    monkeypatch.setattr(store, "_read_header", lambda *args, **kwargs: reads.append(args) or real_read(*args, **kwargs))
    warm.set_trace_callback(statements.append)
    try:
        with lease() as held:
            conn = held if kind == "dialogue" else held.conn
            assert conn is warm
            conn.execute(query).fetchone()
    finally:
        warm.set_trace_callback(None)
    assert stats == stats_wanted and reads == []
    budget = f"PRAGMA busy_timeout = {int(store.STORE_WAIT_SEC * 1000) if tier == store.TIER_ENFORCED else 0}"
    expected = [budget, "BEGIN", "SELECT 1 FROM meta LIMIT 1", query, "COMMIT"]
    assert [text for text in statements if not text.startswith("SELECT value FROM meta")] == expected


def test_a_read_takes_its_snapshot_when_its_lease_begins_not_at_its_first_query(tmp_path):
    """The read's ``SELECT 1`` is its snapshot moment: a commit another connection attempts after the lease
    began is refused under the rollback journal (the read's shared lock) or kept out of the read under WAL,
    so the read's first query answers the state at entry; the next read sees the commit. The other
    connection is this install's (``store.connect``: the file's journal, as every writer keeps it): a raw
    DELETE-mode one could not commit on Windows while this thread's cached PERSIST handle keeps the
    journal open (SQLITE_IOERR_DELETE; test_delete_and_persist_writers_interleave_with_full_durability)."""
    dialogue_store = _dialogue_root(tmp_path)
    if dialogue_store.header_tier(tmp_path) != store.TIER_ENFORCED:
        pytest.skip("kernel locks are what a foreign connection meets here")
    write = "INSERT OR REPLACE INTO meta (key, value) VALUES ('entry_probe', '1')"
    probe = "SELECT value FROM meta WHERE key='entry_probe'"
    outcome = []
    with dialogue_store.transaction(tmp_path, write=False) as conn:
        with contextlib.closing(store.connect(dialogue_store.path(tmp_path), store.TIER_ENFORCED)) as other:
            try:
                other.execute(write)
                outcome.append("committed")
            except sqlite3.OperationalError as exc:
                assert store.busy(exc), exc
                outcome.append("refused")
        assert conn.execute(probe).fetchone() is None, outcome
    if outcome == ["refused"]:
        with contextlib.closing(store.connect(dialogue_store.path(tmp_path), store.TIER_ENFORCED, wait_sec=5)) as other:
            other.execute(write)
    with dialogue_store.transaction(tmp_path, write=False) as conn:
        assert conn.execute(probe).fetchone()["value"] == "1"


@pytest.mark.parametrize("kind", ["dialogue", "current"])
def test_a_nested_lease_that_fails_rolls_back_only_itself(tmp_path, kind):
    """A nested access on the same thread runs on a temporary connection: its exception ends its own
    transaction and leaves the caller's open, which then commits what it wrote."""
    if kind == "dialogue":
        dialogue_store = _dialogue_root(tmp_path)
        outer_lease = lambda: dialogue_store.transaction(tmp_path, write=True)  # noqa: E731
        inner_lease = lambda: dialogue_store.transaction(tmp_path, write=False)  # noqa: E731
        conn_of = lambda held: held  # noqa: E731
    else:
        publish(tmp_path)
        outer_lease = lambda: store.open_store(tmp_path, write=True)  # noqa: E731
        inner_lease = lambda: store.open_store(tmp_path, write=False)  # noqa: E731
        conn_of = lambda held: held.conn  # noqa: E731
    with outer_lease() as outer:
        conn_of(outer).execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('outer', '1')")
        with pytest.raises(ValueError, match="inner"):
            with inner_lease() as inner:
                assert conn_of(inner) is not conn_of(outer)
                raise ValueError("inner")
        assert conn_of(outer).in_transaction
    with inner_lease() as held:
        assert conn_of(held).execute("SELECT value FROM meta WHERE key='outer'").fetchone()["value"] == "1"


@pytest.mark.parametrize("finish", ["fails_after_the_header", "commits"])
def test_a_retier_in_place_never_leaves_the_old_tier_kept_for_its_file(tmp_path, monkeypatch, finish):
    """A header changes under one file identity only by a retier in place (the boot's). It marks the file
    read-every-time before it writes and records the new tier once it committed: after a retier that failed
    past its header write the next leases follow the header, and after a committed one they use the new
    tier without reading the header again."""
    dialogue_store = _dialogue_root(tmp_path)
    with dialogue_store.transaction(tmp_path, write=False):
        pass  # the tier is kept for this file now
    before = dialogue_store.header_tier(tmp_path)
    after = store.TIER_NAME if before == store.TIER_ENFORCED else store.TIER_ENFORCED
    monkeypatch.setattr(dialogue_store, "probed_tier", lambda _root: after)
    if finish == "commits":
        assert dialogue_store.retier(tmp_path) == before
    else:
        def commit_fails(conn):
            raise sqlite3.OperationalError("disk I/O error")

        with monkeypatch.context() as patched:
            patched.setattr(store, "commit", commit_fails)  # the header is written before the meta row's commit
            with pytest.raises(store.StoreError, match="disk I/O error"):
                dialogue_store.retier(tmp_path)
    assert dialogue_store.header_tier(tmp_path) == after
    leased, reads, real_read = _tiers_leased(monkeypatch), [], store._read_header
    monkeypatch.setattr(store, "_read_header", lambda *args, **kwargs: reads.append(args) or real_read(*args, **kwargs))
    for _ in range(2):
        with dialogue_store.transaction(tmp_path, write=False) as conn:
            assert conn.execute("SELECT count(*) FROM dialogue").fetchone()[0] == 1
    assert leased == [after, after]
    assert len(reads) == (0 if finish == "commits" else 2)


def test_a_move_fence_refuses_first_touch_before_it_can_create_the_store(tmp_path):
    drive = tmp_path / "drive"
    drive.mkdir()
    with store.drained_connections_under(drive):
        with pytest.raises(store.StoreBusy, match="directory is being moved"):
            with store.open_store(drive, write=True):
                pytest.fail("first touch entered the moving drive")
        assert not store.store_path(drive).exists() and not (drive / "state").exists()
    with store.open_store(drive, write=True) as txn:
        txn.set_meta("written_after_move_failed", True)
    with store.open_store(drive, write=False) as txn:
        assert txn.meta("written_after_move_failed") is True


def test_a_first_touch_already_building_keeps_the_drive_until_it_publishes(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    real = store_import.ensure_current_store
    building = []

    def importing(root, **kwargs):
        if root == drive:
            assert not store.store_path(drive).exists()
            with pytest.raises(store.StoreBusy, match="still has a first-touch import"):
                with store.drained_connections_under(drive):
                    pytest.fail("absent SQLite was mistaken for absent first-touch ownership")
            building.append(root)
        return real(root, **kwargs)

    monkeypatch.setattr(store_import, "ensure_current_store", importing)
    with store.open_store(drive, write=True) as txn:
        txn.set_meta("kept", True)
    assert building == [drive]
    with store.drained_connections_under(drive):
        assert store.store_path(drive).exists()


def test_a_released_drive_moves_and_the_files_that_take_its_path_bring_their_own_tier(tmp_path, monkeypatch):
    """The tier kept per file holds no handle and answers for that file only: once the worker that read a
    drive released its idle handles (``_release_drive_stores``; Windows moves no folder with an open file
    below it), the drive moves, its files keep their tier there, and the stores that later take the old
    path are new files whose own headers name theirs."""
    from ouroboros import dialogue_store
    from supervisor.worker_process import _release_drive_stores

    drive, moved = tmp_path / "drive", tmp_path / "moved"
    publish(drive)
    dialogue_store.create(drive, tier=store.TIER_ENFORCED)
    with store.open_store(drive, write=False), dialogue_store.transaction(drive, write=False):
        pass  # both tiers are kept for these files now
    _release_drive_stores(drive)
    os.replace(drive, moved)
    publish(drive, tier=store.TIER_NAME)
    dialogue_store.create(drive, tier=store.TIER_NAME)
    leased = _tiers_leased(monkeypatch)
    for root in (drive, moved):
        with store.open_store(root, write=False) as txn:
            assert txn.meta("lock_tier") == leased[-1]
        with dialogue_store.transaction(root, write=False) as conn:
            assert conn.execute("SELECT count(*) FROM dialogue").fetchone()[0] == 0
    assert leased == [store.TIER_NAME, store.TIER_NAME, store.TIER_ENFORCED, store.TIER_ENFORCED]


@pytest.mark.skipif(os.name == "nt", reason="Windows replaces no file a cached connection holds open")
def test_a_name_tier_lease_states_its_file_after_the_lock_it_waited_for(tmp_path, monkeypatch):
    """A name-tier read waits for the name lock; its holder may replace the store meanwhile (a lifecycle
    owner publishing a new file by rename). The lease states the file once it holds the lock, so it reads
    the file that is there now and not the one its thread's idle cached connection still has open."""
    from ouroboros import dialogue_store

    old, new = tmp_path / "root", tmp_path / "staged"
    for root, text in ((old, "old"), (new, "new")):
        dialogue_store.create(root, tier=store.TIER_NAME)
        with dialogue_store.transaction(root, write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('which', ?)", (json.dumps(text),))
    warmed, holding, waiting = threading.Event(), threading.Event(), threading.Event()
    seen, failures, real_lock = [], [], store.name_lock

    def name_lock(*args, **kwargs):  # the reader asks for the lock only after its lease's first stat
        if threading.current_thread() is worker and holding.is_set():
            waiting.set()
        return real_lock(*args, **kwargs)

    monkeypatch.setattr(store, "name_lock", name_lock)

    def reader():
        try:
            with dialogue_store.transaction(old, write=False) as conn:  # warm: an idle cached connection stays
                seen.append(json.loads(conn.execute("SELECT value FROM meta WHERE key='which'").fetchone()["value"]))
            warmed.set()
            assert holding.wait(10)
            with dialogue_store.transaction(old, write=False) as conn:  # waits for the lock held below
                seen.append(json.loads(conn.execute("SELECT value FROM meta WHERE key='which'").fetchone()["value"]))
        except BaseException as exc:
            failures.append(exc)

    worker = threading.Thread(target=reader)
    worker.start()
    assert warmed.wait(10)
    with real_lock(old, dialogue_store.LOCK_NAME, timeout_sec=10):
        holding.set()
        assert waiting.wait(10)  # the reader stated its file and now waits for this lock
        os.replace(dialogue_store.path(new), dialogue_store.path(old))
    worker.join(30)
    assert not worker.is_alive() and failures == [] and seen == ["old", "new"]


@pytest.mark.parametrize("journal", ["WAL", "PERSIST"])
@pytest.mark.parametrize("kind", ["current", "usage", "dialogue"])
def test_pooled_connections_bound_page_cache_and_spill_threshold(tmp_path, monkeypatch, journal, kind):
    """Pooled connections (``shared=True``) across all three stores bound their idle page cache and set a
    non-zero dirty-page spill threshold, while non-pooled opens (including nested leases) keep SQLite's default."""
    from ouroboros import dialogue_store

    monkeypatch.setattr(store, "_journal_mode", lambda *_: journal)
    if kind == "current":
        db_path = publish(tmp_path)
        tier = store.probe(tmp_path)[1]
        lease = lambda: store.open_store(tmp_path, write=False)  # noqa: E731
        conn_of = lambda held: held.conn  # noqa: E731
    elif kind == "usage":
        usage_store.migrate_from_journal(tmp_path)
        db_path = tmp_path / usage_store.STORE_REL
        tier = usage_store.store_tier(tmp_path, wait_sec=store.STORE_WAIT_SEC)
        lease = lambda: usage_store.read(tmp_path)  # noqa: E731
        conn_of = lambda held: held.conn  # noqa: E731
    else:
        dialogue_store.create(tmp_path)
        db_path = dialogue_store.path(tmp_path)
        tier = dialogue_store.header_tier(tmp_path)
        lease = lambda: dialogue_store.transaction(tmp_path, write=False)  # noqa: E731
        conn_of = lambda held: held  # noqa: E731
    with contextlib.closing(sqlite3.connect(db_path)) as probe:
        default_cache = probe.execute("PRAGMA cache_size").fetchone()[0]
        default_spill = probe.execute("PRAGMA cache_spill").fetchone()[0]
    with lease() as outer:
        pooled = conn_of(outer)
        assert pooled.execute("PRAGMA journal_mode").fetchone()[0] == journal.lower()
        assert pooled.execute("PRAGMA cache_size").fetchone()[0] == store.SHARED_CACHE_SIZE_KIB
        assert pooled.execute("PRAGMA cache_spill").fetchone()[0] == store.SHARED_CACHE_SPILL_PAGES > 0
        with lease() as inner:
            nested = conn_of(inner)
            assert nested is not pooled
            assert nested.execute("PRAGMA cache_size").fetchone()[0] == default_cache
            assert nested.execute("PRAGMA cache_spill").fetchone()[0] == default_spill
    with contextlib.closing(store.connect(db_path, tier, wait_sec=store.STORE_WAIT_SEC)) as direct:
        assert direct.execute("PRAGMA cache_size").fetchone()[0] == default_cache
        assert direct.execute("PRAGMA cache_spill").fetchone()[0] == default_spill


def test_pooled_cache_spill_threshold_avoids_early_spill_but_spills_huge_writes(tmp_path, monkeypatch):
    """A ~1.2 MiB transaction stays below ``SHARED_CACHE_SPILL_PAGES`` (no early WAL frames before COMMIT),
    while a transaction well above the threshold spills dirty pages to the WAL before COMMIT."""
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "WAL")
    db_path = publish(tmp_path)
    wal_path = db_path.with_name(db_path.name + "-wal")
    payload = "x" * 3800  # ~1 leaf page per row at 4 KiB page_size
    with store.open_store(tmp_path, write=True) as txn:
        assert txn.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        wal_before = wal_path.stat().st_size if wal_path.exists() else 0
        txn.conn.executemany(
            "INSERT INTO task_bodies(task_id, body) VALUES (?, ?)",
            [(f"small-{i}", payload) for i in range(300)],
        )
        wal_during_small = wal_path.stat().st_size if wal_path.exists() else 0
        assert wal_during_small == wal_before, "~1.2 MiB write must not spill before COMMIT"
    with store.open_store(tmp_path, write=True) as txn:
        wal_before = wal_path.stat().st_size if wal_path.exists() else 0
        txn.conn.executemany(
            "INSERT INTO task_bodies(task_id, body) VALUES (?, ?)",
            [(f"huge-{i}", payload) for i in range(700)],
        )
        wal_during_huge = wal_path.stat().st_size if wal_path.exists() else 0
        assert wal_during_huge > wal_before + (100 * 4096), "writes past SHARED_CACHE_SPILL_PAGES must spill"
