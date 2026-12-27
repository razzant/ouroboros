"""A running task's real controls: the model wait its turn holds, my human's Stop and Wrap up, its deadline and its
running time. Nothing here stands in for a reader: what a wait hears is written where the product writes it."""
from __future__ import annotations

import contextlib
import json
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace


@contextlib.contextmanager
def running(ctx, data, task_id, *, pooled=True):
    """``ctx`` is the turn of a running task, as the agent binds it. An ordinary pooled worker holds its slot."""
    from ouroboros.model_wait import task_model_wait_scope

    before = getattr(ctx, "model_wait_context", None)
    with task_model_wait_scope(task={"id": task_id, "root_task_id": task_id, "chat_id": 7, "_attempt": 1},
                               drive_root=data, event_queue=queue.Queue(), worker_slot_held=pooled) as waiter:
        ctx.model_wait_context, waiter.tool_context = waiter, ctx
        try:
            yield waiter
        finally:
            ctx.model_wait_context = before


def ask_to_stop(data, task_id, *, wrap_up=False):
    """The intent my human's button writes, first of all."""
    from ouroboros import cancel_intents as intents

    return intents.request_cancel(
        Path(data), task_id, reason="owner Stop", source="owner", requested_by="owner",
        requested_stop_policy=intents.STOP_POLICY_FINALIZE if wrap_up else intents.STOP_POLICY_IMMEDIATE)


def wrap_up(data, task_id, monkeypatch):
    """Wrap up as the supervisor carries it out: its intent, then the letter that asks the task for its last answer."""
    from supervisor import owner_stop, workers

    monkeypatch.setattr(workers, "get_event_q", lambda **_kwargs: queue.Queue())
    intent = ask_to_stop(data, task_id, wrap_up=True)
    pool = SimpleNamespace(
        _queue_lock=threading.Lock(), PENDING=[], DRIVE_ROOT=Path(data), FINALIZATION_GRACE_SEC=120.0,
        RUNNING={task_id: {"task": {"id": task_id, "chat_id": 7, "type": "task"}, "started_at": time.time()}},
        _task_drive_for_task=lambda _task, _task_id: Path(data), _task_deadline_ts=lambda _task: 0.0,
        get_task_abs_ceiling_sec=lambda: 10_000_000.0)
    assert owner_stop.orchestrate_graceful_stop(pool, task_id, intent, now=time.time()) is True


def host_letter(data, task_id):
    """The supervisor's letter about a task's spent running time, which its clock can reach before the wait's own."""
    from supervisor.task_reaper import request_finalization_grace

    assert request_finalization_grace(Path(data), task_id, "absolute_ceiling", chat_id=7, stamp=1, quiet=True)


def last_turn_asked(data, task_id) -> bool:
    """The loop's own next mail read: whether it still finds the letter and asks the model for the last answer."""
    from ouroboros.loop_round_limits import _drain_incoming_messages

    return bool(_drain_incoming_messages([], queue.Queue(), Path(data), task_id, None, set(),
                                         owner_ctx=SimpleNamespace(budget_drive_root=str(data))))


def pass_the_deadline(waiter):
    waiter.tool_context.task_metadata = {**(waiter.tool_context.task_metadata or {}),
                                         "deadline_at": "2020-01-01T00:00:00+00:00"}


def spend_the_running_time(waiter):
    waiter.task["execution_timeout_sec"] = 0.001


def end_the_work(ending, waiter, monkeypatch):
    """ENDING is one of ``ENDINGS``; the work of ``waiter`` ends by it now."""
    data, task_id = waiter.canonical_root, waiter.task_id
    {"stop": lambda: ask_to_stop(data, task_id), "wrap_up": lambda: wrap_up(data, task_id, monkeypatch),
     "deadline": lambda: pass_the_deadline(waiter), "ceiling": lambda: spend_the_running_time(waiter),
     "host_letter": lambda: host_letter(data, task_id)}[ending]()


# What a wait calls each ending, and how a copy it ended is recorded.
ENDINGS = {"stop": ("cancelled", "stopped"), "wrap_up": ("finalize_requested", "stopped"),
           "deadline": ("deadline", "time_over"), "ceiling": ("absolute_ceiling", "time_over"),
           "host_letter": ("absolute_ceiling", "time_over")}
LETTERS = ("wrap_up", "host_letter")  # these ask for the last answer by a letter, which nobody else may take


def forget(data, ctx=None):
    """The work goes on as if nobody had ended it: no Stop is listed, no letter waits and no time is short."""
    from ouroboros.owner_mailbox import _mailbox_path

    (Path(data) / "state" / "cancel_intents.json").unlink(missing_ok=True)
    if ctx is not None:
        ctx.task_metadata = {key: value for key, value in (ctx.task_metadata or {}).items() if key != "deadline_at"}
        _mailbox_path(Path(data), str(ctx.task_id)).unlink(missing_ok=True)


def copies_recorded(data) -> list:
    """The ordinary journal's rows about written copies."""
    from ouroboros.review_copy_write import COPY_WRITE_EVENT

    journal = Path(data) / "logs" / "events.jsonl"
    rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()] if journal.exists() else []
    return [row for row in rows if row.get("type") == COPY_WRITE_EVENT]
