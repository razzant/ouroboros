"""Elapsed bounds still apply to real storage contention."""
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


def _retry(callback, *, check=False):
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
        _retry(probe)
    assert caught.value is error


@pytest.mark.parametrize("check", [False, True])
def test_released_money_store_admits_a_chat_turn_however_long_it_waited(tmp_path, monkeypatch, clock, check):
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
        assert _retry(probe, check=check) is False
        assert probes == [100.0, 3700.0]
        assert not holder.in_transaction and waits == [_usage_wait.ACQUISITION_SLICE_SEC]


def _busy_reads(times, *, reason="contention", then=""):
    """A task's control read that finds its store held ``times`` in a row, then answers ``then``."""
    left = [times]

    def control_reason(*, strict_current=False):
        if strict_current and left[0]:
            left[0] -= 1
            raise store.StoreBusy("held by another writer", reason=reason)
        return then
    return control_reason


def test_a_call_not_yet_sent_waits_for_a_busy_store_instead_of_ending_its_work(monkeypatch, clock):
    """A refusal here ended a turn in an outside chat for good: nobody there heard back, and nothing asked again."""
    _now, owner = clock
    waits = []
    _sleep(monkeypatch, waits.append)
    owner.control_reason = _busy_reads(3)
    assert _usage_wait.awaited_control_reason() is None
    assert waits == [_usage_wait.ACQUISITION_SLICE_SEC] * 3
    # Whatever may end the work is heard meanwhile: its own controls, and what its caller asks beside them.
    owner.control_reason = _busy_reads(3, then="cancelled")
    assert _usage_wait.awaited_control_reason() == "cancelled" and len(waits) == 3
    owner.control_reason = _busy_reads(3)
    assert _usage_wait.awaited_control_reason(poll=lambda: "parent_ended") == "parent_ended" and len(waits) == 3
    # Only another writer's hold is waited out: any other cause keeps its typed refusal, at once.
    owner.control_reason = _busy_reads(1, reason="unknown")
    assert _usage_wait.awaited_control_reason() == "owner_launch_authority_unavailable" and len(waits) == 3


def test_a_call_of_no_work_is_still_refused_at_once(monkeypatch, clock):
    """A helper on a thread of its own has a deadline and no control that could end a wait."""
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: None)
    monkeypatch.setattr(model_wait, "dispatch_deadline_remaining_sec", lambda: 5.0)

    def held():
        raise store.StoreBusy("held by another writer", reason="contention")

    monkeypatch.setattr("ouroboros.owner_pause.scope_fence", held)
    _sleep(monkeypatch, lambda _: pytest.fail("nothing here could end this wait"))
    assert _usage_wait.awaited_control_reason() == "owner_launch_authority_unavailable"


def test_a_model_call_goes_out_once_after_the_busy_store_is_free(tmp_path, monkeypatch):
    """The call a tool makes (the Safety check of a message) stays the same call through the wait."""
    waits, sent = [], []
    _sleep(monkeypatch, waits.append)

    class Client:
        @model_wait.model_waitable
        def chat(self, messages, model, model_role="", model_poll_control=None):
            sent.append(messages)
            return {"role": "assistant", "content": "SAFE"}, {}

    task = {"id": "turn", "_attempt": 1}
    with model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None, worker_slot_held=False) as owner:
        monkeypatch.setattr(owner, "control_reason", _busy_reads(2))
        message, _usage = Client().chat(["may this message go?"], "any-model", model_role="safety")
    assert message["content"] == "SAFE" and sent == [["may this message go?"]] and len(waits) == 2


def test_a_claudexor_call_waits_before_its_create(tmp_path, monkeypatch):
    from ouroboros import llm_claudexor

    waits = []
    _sleep(monkeypatch, waits.append)
    call = SimpleNamespace(create_attempted=False, invocation_id="i", poll_control=None, posted=False, role="safety",
                           operation_id="", detail={}, capture=None, bind_credit_error=lambda error: error)
    with model_wait.task_model_wait_scope(task={"id": "turn", "_attempt": 1}, drive_root=tmp_path, event_queue=None,
                                          worker_slot_held=False) as owner:
        monkeypatch.setattr(owner, "control_reason", _busy_reads(2))
        llm_claudexor._ModelInvocation.check_control(call)
    assert len(waits) == 2
