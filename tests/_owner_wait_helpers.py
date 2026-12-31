"""Common worker and direct-turn wait fixtures."""
import queue
import time
from types import SimpleNamespace

import pytest

from ouroboros.model_wait import TaskModelWait
from ouroboros.owner_wait import direct_owner_wait
from ouroboros.task_results import write_task_result
from supervisor import worker_owner_wait, workers


@pytest.fixture(autouse=True)
def isolated_wait_writes(monkeypatch):
    """Each simulated server owns its deferred measurements, card writes and receipts."""
    from ouroboros import owner_quiz, owner_wait_store

    monkeypatch.setattr(owner_wait_store, "_pending", {})
    monkeypatch.setattr(owner_quiz, "_DELIVERED", {})


def context(tmp_path):
    write_task_result(tmp_path, "root-1", "running")
    return SimpleNamespace(task_id="root-1", task_attempt=1, drive_root=tmp_path,
                           budget_drive_root=str(tmp_path), _owner_wait_requested="q1",
                           _owner_directives=[{"text": "Keep the original form"}],
                           _loop_mailbox_seen_ids=set(), pending_events=[],
                           active_model="test-model", active_effort="high",
                           active_use_local=False, active_context_mode="max",
                           task_started_at=time.time() - 10)


def native_context(tmp_path):
    ctx = context(tmp_path)
    ctx.owner_wait_callback = direct_owner_wait
    ctx.event_queue = queue.Queue()
    ctx.model_wait_context = TaskModelWait(
        task={"id": ctx.task_id}, drive_root=tmp_path,
        event_queue=ctx.event_queue, worker_slot_held=False,
    )
    ctx.model_wait_context.tool_context = ctx
    return ctx


def _spent_bound(ctx, minutes=5):
    """An absolute stamp already in the past — the bound of a wait that ended."""
    import datetime

    from ouroboros.deadline_utils import utc_now

    ctx._owner_wait_deadline_at = (utc_now() - datetime.timedelta(seconds=1)).isoformat()
    ctx._owner_wait_max_minutes = minutes
    return ctx._owner_wait_deadline_at


def park(pool):
    worker_owner_wait.handle_owner_wait(pool.event, workers)
    assert pool.original.in_q.get_nowait()["phase"] == "parked"


def take_grant(pool, worker):
    grant = worker.in_q.get_nowait()
    assert grant["phase"] == "resume_granted"
    if grant.get("resume_grant_id"):
        worker_owner_wait.handle_owner_wait({**grant, "worker_id": worker.wid, "pid": worker.proc.pid,
                                             "phase": "accepted"}, pool)
        worker_owner_wait.retry_pending_owner_waits(pool)
    return grant


def run_parked_worker(root, pipe, kind):
    """A fresh interpreter has neither the server's receipt set nor its deferred writes."""
    from ouroboros import custody_owed, model_sleep, owner_wait, owner_wait_store, store, swarm_receipt, swarm_wait_facts
    from ouroboros.tools.core_artifacts import _escalate
    from ouroboros.tools.registry import ToolContext

    def receive(**kwargs):
        assert pipe.poll(20)
        return pipe.recv()

    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="owner", current_chat_id=1, event_queue=queue.Queue())
    ctx.task_attempt = 3
    ctx.model_wait_context = TaskModelWait(task={"id": "owner", "_attempt": 3}, drive_root=root,
                                          event_queue=None, worker_slot_held=True)
    ctx.owner_wait_callback = lambda c, w: owner_wait.worker_owner_wait(
        0, SimpleNamespace(get=receive), SimpleNamespace(put=pipe.send), c, w)
    budgets, write = [], swarm_wait_facts._write

    def measure(root, task_id, sleep_id, fields, **kwargs):
        if "woke_at" in fields:
            budgets.append(store.bounded_wait(10))
        return write(root, task_id, sleep_id, fields, **kwargs)

    swarm_wait_facts._write = measure
    swarm_receipt.refresh_for_task = lambda *_: budgets.append("worker waited on receipt")
    if kind.startswith("sleep"):
        assert model_sleep.request_sleep(ctx, model_sleep.selectors(ctx), "warm")["reason"] == "sleep_armed"
    else:
        args = dict(question="Proceed?", options=["Yes", "No"], wait_for_answer=True,
                    assumption="Keep the draft", request_id="same-question")
        assert _escalate(ctx, **args).startswith("OK:")
        assert ctx.event_queue.get_nowait()["type"] == "send_quiz"
    owner_wait.wait_after_tools(ctx, [], {}, {}, 1, [], set())
    assert ctx.event_queue.get_nowait()["type"] == "typing_start"
    if kind == "question":
        assert "QUIZ_REQUEST_CONFLICT" in _escalate(ctx, **args)
        assert not ctx._owner_wait_requested and ctx.event_queue.empty()
    assert not custody_owed.pending() and not owner_wait_store._pending
    pipe.send({"returned": True, "budgets": budgets})
