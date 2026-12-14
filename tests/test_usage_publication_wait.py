"""Elapsed bounds still apply to real storage contention."""
import asyncio
from contextlib import closing
from types import SimpleNamespace

import pytest

from ouroboros import _usage_wait, config, model_wait, queue_observation, store, usage_store
from ouroboros.llm_attempt import PhysicalDispatchInterrupted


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


@pytest.mark.parametrize(("bound", "mode"), [("interactive", "async"), ("unowned", "sync")])
def test_other_real_elapsed_bounds_still_apply_during_storage_contention(monkeypatch, clock, mode, bound):
    now, owner = clock
    if bound == "interactive":
        owner.task["_is_direct_chat"] = True
        monkeypatch.setattr(config, "get_task_idle_timeout_sec", lambda: 2.0)
    else:
        monkeypatch.setattr(model_wait, "current_model_wait", lambda: None)
        monkeypatch.setattr(_usage_wait, "USAGE_LOCK_TIMEOUT_SEC", 2.0)
    error = store.StoreBusy("same storage contention", reason="contention")

    def probe():
        now[0] += 3
        raise error

    _sleep(monkeypatch, lambda _: pytest.fail("the existing elapsed bound must end this wait"))
    if bound == "interactive":
        with pytest.raises(PhysicalDispatchInterrupted, match="accounting_wait_expired"):
            _retry(mode, probe)
    else:
        with pytest.raises(store.StoreBusy) as caught:
            _retry(mode, probe)
        assert caught.value is error


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("elapsed", [1.75, 2.0, 2.25], ids=["inside", "at-bound", "past-bound"])
def test_released_money_store_does_not_admit_after_interactive_wait(tmp_path, monkeypatch, clock, mode, elapsed):
    """Real SQLite contention on the first probe; the store is free when the outside sleep returns."""
    now, owner = clock
    owner.task["_is_direct_chat"] = True
    monkeypatch.setattr(config, "get_task_idle_timeout_sec", lambda: 2.0)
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
            now[0] += elapsed

        _sleep(monkeypatch, release)
        if elapsed < 2.0:
            assert _retry(mode, probe, check=mode == "async") is False
            assert probes == [100.0, 100.0 + elapsed]
        else:
            with pytest.raises(PhysicalDispatchInterrupted, match="accounting_wait_expired"):
                _retry(mode, probe, check=mode == "async")
            assert probes == [100.0]
        assert not holder.in_transaction and waits == [_usage_wait.ACQUISITION_SLICE_SEC]
