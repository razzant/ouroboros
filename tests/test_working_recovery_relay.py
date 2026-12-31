"""A receiver lost before its first save must not erase its inherited cognition.

The receiver comes from the live same-id crash retry, or is a stored pre-upgrade new-ID timeout
successor (no producer mints one now, #1376); the loss of either retries through the crash rail.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from ouroboros import working_checkpoint as wc
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.task_results import load_task_result
from supervisor import queue, workers
from supervisor.events_budget import budget_hold_fact
from tests._restart_saved_work_helpers import _stop_and_boot
from tests._silence_reaper_support import historical_successor
from tests._worker_recovery_helpers import _crash
from tests.test_project_hold_recovery import worker
from tests.test_swarm_host_admission import host  # noqa: F401
from tests.test_working_recovery_admission import _running
from tests._store_shared import read_result, seed_result



def _first_receiver(host, tmp_path, monkeypatch, scope, origin="crash"):  # noqa: F811 - the imported fixture
    original = _running(host, tmp_path, monkeypatch, scope)
    if origin == "crash":
        target_id = "held"
        _crash(queue, workers, monkeypatch, "held")
    else:
        target_id = "held-retry"
        workers.RUNNING.clear()
        historical_successor(original, 1, target_id)
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    [receiver] = sent
    assert receiver["id"] == target_id and receiver["_attempt"] == 2
    ctx = SimpleNamespace(task_id=target_id, task_attempt=2, drive_root=host.root,
                          working_recovery=receiver["_working_recovery"])
    saved = wc.load_recovery(ctx)
    wc.consume_recovery(ctx, saved["_working_handoff"])
    assert not wc.checkpoint_path(host.root, target_id, 2).exists()
    assert not wc.checkpoint_path(host.root, "held", 1).exists()
    return receiver, copy.deepcopy(receiver["_working_recovery"])


@pytest.mark.parametrize(("origin", "scope"), [("crash", "main"), ("stored_new_id", "project")])
def test_real_crash_retry_carries_original_source_across_two_lost_receivers(
    host, tmp_path, monkeypatch, scope, origin,  # noqa: F811
):
    receiver, original = _first_receiver(host, tmp_path, monkeypatch, scope, origin)
    exact = read_actor_source_bytes(host.root, "held", original["source_ref"])
    target_id = receiver["id"]
    _crash(queue, workers, monkeypatch, target_id)  # lost before its first save
    [retry] = host.pending
    relay = retry["_working_recovery"]
    assert relay["target_task_id"] == target_id and relay["target_attempt"] == 3
    assert relay["continued_from_task_id"] == receiver["id"] and relay["continued_from_attempt"] == 2
    for key in ("source_ref", "source_task_id", "from_attempt", "seq"):
        assert relay[key] == original[key]
    assert read_actor_source_bytes(host.root, "held", relay["source_ref"]) == exact
    assert wc.recovery_source_for_task(host.root, retry)["messages"]
    changed = {**retry, "_attempt": 4}
    assert not wc.recovery_source_for_task(host.root, changed), "a relay names one exact receiver"
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    workers.assign_tasks()
    assert [row["id"] for row in sent] == [target_id], retry
    assert load_task_result(host.root, target_id)["admitted_dispatch_attempt"] == 3


def test_a_worker_keeps_the_saved_work_it_has_read_when_its_next_read_fails(host, tmp_path, monkeypatch):  # noqa: F811
    """A starting worker reads the saved work for its clocks, builds the context and reads it again for its loop. That
    second read met a locked file, and the work began anew from its request, the answers it had paid for dropped."""
    from ouroboros import agent, evidence_packs, loop

    _running(host, tmp_path, monkeypatch, "main")
    _crash(queue, workers, monkeypatch, "held")
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    [task] = sent

    def context():
        return SimpleNamespace(task_id="held", task_attempt=2, drive_root=host.root, budget_drive_root=host.root,
                               task_metadata={}, task_contract={}, model_wait_context=None)

    def locked(*_args, **_kwargs):
        raise PermissionError("fixture: locked for a moment")

    ctx, messages = context(), []
    read = agent._load_start_continuation(context(), task)
    agent._restore_saved_clocks(ctx, task, read)
    monkeypatch.setattr(evidence_packs, "handle_bytes", locked)
    assert loop._load_working_recovery(ctx, messages)["messages"] == read["messages"] and read["messages"] and not messages
    assert ctx.working_recovery == task["_working_recovery"], "its source retires once the loop has restored it"
    assert loop._load_working_recovery(ctx, messages) == {} and "could not be restored" in messages[0]["content"]


@pytest.mark.parametrize(("restart", "later_body"), [(False, False), (True, False), (False, True)],
                         ids=["quit", "acknowledged-restart", "after-a-rollback"])
def test_real_stop_restores_a_dispatched_receiver_without_its_first_checkpoint(
    host, tmp_path, monkeypatch, restart, later_body,  # noqa: F811
):
    from supervisor.restart_retention import prepare_restart_returns
    from tests.test_working_checkpoint_shared import freezes_the_file_itself

    if later_body:  # the source a rolled-back body froze: its receiver has no save of its own yet (#4507)
        freezes_the_file_itself(monkeypatch)
    receiver, original = _first_receiver(host, tmp_path, monkeypatch, "project")
    monkeypatch.setattr(workers, "WORKERS", {})
    if restart:
        assert prepare_restart_returns(host.root, workers.RUNNING, workers.PENDING,
                                       transaction_id="relay-return") == {"held"}
    assert _stop_and_boot(queue, workers, ready=True, restart_id="relay-return" if restart else None) == 1
    [restored] = host.pending
    assert restored["_attempt"] == 3
    assert restored["_working_recovery"]["source_ref"] == original["source_ref"]
    assert restored["_working_recovery"]["target_attempt"] == 3
    sent = worker(host, monkeypatch)
    if not restart:
        workers.assign_tasks()
        assert not sent and budget_hold_fact(restored)
        assert queue.resume_budget_paused_task("held")["ok"]
    workers.assign_tasks()
    assert len(sent) == 1 and sent[0]["_attempt"] == 3
    third = SimpleNamespace(task_id="held", drive_root=host.root, working_recovery=sent[0]["_working_recovery"])
    assert wc.load_recovery(third)["messages"][-1]["content"] == "done a"


@pytest.mark.parametrize("damage", ["missing_mark", "later_mark", "newer_torn"])
def test_a_relay_never_guesses_missing_prior_dispatch_or_replaces_a_newer_source(
    host, tmp_path, monkeypatch, damage,  # noqa: F811
):

    prior, original = _first_receiver(host, tmp_path, monkeypatch, "project")

    stored = read_result(host.root, "held")
    if damage == "missing_mark":
        stored.pop("admitted_dispatch_attempt")
    elif damage == "later_mark":
        stored["admitted_dispatch_attempt"] = 3
    elif damage == "bad_prior_attempt":
        prior["_attempt"] = 1
    elif damage == "bad_source":
        prior["_working_recovery"]["source_ref"]["sha256"] = "0" * 64
    else:
        wc.checkpoint_path(host.root, "held", 2, create=True).write_text("{")
    seed_result(host.root, "held", stored)
    next_task = {**prior, "_attempt": 3}
    assert not wc.attach_recovery(host.root, next_task, source_task_id="held", from_attempt=2,
                                  cause="worker_crash", prior_task=prior)
    assert next_task["_working_recovery"] == prior["_working_recovery"]
    assert not wc.recovery_source_for_task(host.root, next_task)
    # A conversation's retry meets no queue: its own start refuses the older source, and says that work was lost.
    start = SimpleNamespace(task_id="held", task_attempt=3, drive_root=host.root, working_recovery=next_task["_working_recovery"])
    with pytest.raises(ValueError, match="earlier attempt"):
        wc.load_recovery(start)
