"""Elapsed bounds still apply to real storage contention."""
import asyncio
from contextlib import closing
from types import SimpleNamespace

import pytest

from ouroboros import _usage_wait, model_wait, queue_observation, store, usage_store


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    owner = SimpleNamespace(task={}, control_reason=lambda: "")
    monkeypatch.setattr(_usage_wait, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: owner)
    monkeypatch.setattr(model_wait, "dispatch_deadline_remaining_sec", lambda: None)
    monkeypatch.setattr(_usage_wait, "_check", lambda: None)
    monkeypatch.setattr(_usage_wait, "_hold", lambda *_args: None)
    return now, owner


def _sleep(monkeypatch, callback):
    monkeypatch.setattr(queue_observation, "_sleep", callback)

    async def sleeping(seconds):
        callback(seconds)

    monkeypatch.setattr(_usage_wait.asyncio, "sleep", sleeping)


def _retry(mode, callback, *, check=False):
    if mode == "async":
        return asyncio.run(_usage_wait.retry_presend_async(callback, check=check))
    return _usage_wait.retry_presend(callback, check=check)


def test_an_unowned_wait_keeps_its_own_elapsed_bound_during_storage_contention(monkeypatch, clock):
    now, _owner = clock
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: None)
    monkeypatch.setattr(_usage_wait, "USAGE_LOCK_TIMEOUT_SEC", 2.0)
    error = store.StoreBusy("same storage contention", reason="contention")

    def probe():
        now[0] += 3
        raise error

    _sleep(monkeypatch, lambda _: pytest.fail("the existing elapsed bound must end this wait"))
    with pytest.raises(store.StoreBusy) as caught:
        _retry("sync", probe)
    assert caught.value is error


@pytest.mark.parametrize(("mode", "check"), [("sync", False), ("sync", True), ("async", True)])
def test_released_money_store_admits_a_chat_turn_however_long_it_waited(tmp_path, monkeypatch, clock, mode, check):
    """Real SQLite contention on the first probe; the store is free an hour later. A chat turn once lost its work here
    after the silence window, though queued work waited on."""
    now, owner = clock
    owner.task["_is_direct_chat"] = True
    usage_store.migrate_from_journal(tmp_path)
    db = tmp_path / usage_store.STORE_REL
    acquire = _usage_wait.send_acquisition()
    probes, waits = [], []

    def probe():
        probes.append(now[0])
        with acquire(tmp_path) as view:
            return view.exceeds_limit(1.0)

    with closing(store.connect(db, store.TIER_ENFORCED, journal_mode="")) as holder:
        holder.execute("BEGIN IMMEDIATE")

        def release(seconds):
            assert not waits and probes == [100.0] and store.bounded_wait(1.0) == 1.0
            waits.append(seconds)
            holder.execute("ROLLBACK")
            now[0] += 3600.0

        _sleep(monkeypatch, release)
        assert _retry(mode, probe, check=check) is False
        assert probes == [100.0, 3700.0]
        assert not holder.in_transaction and waits == [_usage_wait.ACQUISITION_SLICE_SEC]
