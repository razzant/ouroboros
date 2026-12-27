"""A plan ask can return while its delegates are still preparing their first turns (#6605)."""

import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import budget_pause, claudexor_daemon, model_sleep, owner_mailbox, owner_wait
from ouroboros.model_wait import task_model_wait_scope
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.control_task_results import _await_messages
from ouroboros.utils import utc_now_iso
from tests._budget_pause_exact_helpers import _loop_ctx, _running_row
from tests._plan_harness import _record, _slots
from tests._plan_harness import harness as _harness
from tests._plan_tool_calls import _call, _reply
from tests._review_session_route_shared import FakeGateway, _terminal_detail
from tests._review_session_route_shared import fake_route as _fake_route
from tests._shared import write_queue_document

harness, fake_route = _harness, _fake_route
SEATS = ("one", "two", "three", "four")


@pytest.fixture
def council(harness, fake_route, monkeypatch):
    """A working task whose session reviewers stay in preparation until ``release``, or until its sends are closed:
    a cold sleep that closed them waits for these same workers."""
    slots = _slots(*((seat, "fake-review=fake-small", "session") for seat in SEATS))
    harness.state["slots"] = [replace(slot, session_target=slot.model) for slot in slots]
    ctx = harness.make_ctx(task_id="asking")
    _running_row(harness.drive, ctx.task_id)
    frame, loop = _loop_ctx(harness.drive, ctx.task_id)
    ctx.task_attempt, ctx._loop_mailbox_seen_ids = frame.task_attempt, set()
    loop.tools._ctx = ctx
    ready, release = threading.Barrier(len(SEATS) + 1, timeout=60), threading.Event()
    workers, turns, asleep = [], [], []

    class Gateway(FakeGateway):
        def create_thread(self, request, *, idempotency_key):
            workers.append(threading.current_thread())
            number = ready.wait()
            deadline = time.monotonic() + 60
            while not release.wait(.01) and not budget_pause.dispatch_fenced(ctx.task_id):
                assert time.monotonic() < deadline
            return {"id": f"thread-{number}"}

        def start_thread_turn(self, thread_id, request, *, idempotency_key):
            turns.append(thread_id)
            return {"runId": f"run-{thread_id}", "turnId": f"turn-{thread_id}"}

        def get_thread(self, thread_id):
            return {"id": thread_id, "turns": [{"id": f"turn-{t}", "runId": f"run-{t}"}
                                              for t in turns if t == thread_id]}

        def get_run(self, run_id, **kwargs):
            return _terminal_detail(_reply(f"Reply from {run_id}"))

    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", Gateway)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", Gateway)

    def participants():
        return _record(harness, ctx.task_id)["asks"][0]["participants"]

    def ask():
        """Every reviewer is inside its preparation and none has sent; returns how a refusal names each."""
        text, result = _call(ctx, ask="council", message="What would you change?")
        assert result.meta["plan_pending_asks"] == 1, text
        ready.wait()
        assert not turns
        return sorted(f"review_unsettled {participant['operation_id']}" for participant in participants())

    def park(parked_ctx, checkpoint):
        """The in-process park as it really runs; the requests can leave only once the task is asleep."""
        assert not budget_pause.dispatch_fenced(parked_ctx.task_id)
        asleep.append((checkpoint["sleep"]["mode"], len(turns)))
        release.set()
        return owner_wait.direct_owner_wait(parked_ctx, checkpoint)

    def settle():
        release.set()
        for worker in workers:
            worker.join(60)
        assert not any(worker.is_alive() for worker in workers)

    def each_went_out_once(*context):
        assert not budget_pause.dispatch_fenced(ctx.task_id), context
        settle()
        read, result = _call(harness.make_ctx(task_id=ctx.task_id))
        outcomes = {p["seat_id"]: (p["status"], p.get("failure_code")) for p in participants()}
        assert len(turns) == len(set(turns)) == len(SEATS), (*context, outcomes, read)
        assert {seat for seat, (status, _code) in outcomes.items() if status == "answered"} == set(SEATS), outcomes
        assert result.meta["plan_pending_asks"] == 0 and all(f"Reply from run-{t}" in read for t in turns), read

    ctx.owner_wait_callback = park
    with task_model_wait_scope(task={"id": ctx.task_id, "_attempt": 1}, drive_root=harness.drive,
                               event_queue=harness.events, worker_slot_held=True) as owner:
        owner.tool_context, ctx.model_wait_context = ctx, owner
        try:
            yield SimpleNamespace(ctx=ctx, loop=loop, asleep=asleep, ask=ask, each_went_out_once=each_went_out_once,
                                  settle=settle, gateway=Gateway)
        finally:
            try:
                settle()
            finally:
                budget_pause.end_dispatch_fence(ctx.task_id)


def _end_of_batch(loop):
    """The loop's order after a tool batch: a warm sleep parks here and wakes; a cold one leaves the process, and only
    then is there a mode to return."""
    ctx = loop.tools._ctx
    owner_wait.wait_after_tools(ctx, loop.messages, {}, {}, 1, [], ctx._loop_mailbox_seen_ids)
    try:
        model_sleep.enter_cold_sleep(loop)
    except budget_pause.BudgetPauseRequested as pause:
        assert budget_pause.dispatch_fenced(ctx.task_id)
        return pause.pause["sleep"]["mode"]
    return ""


@pytest.mark.parametrize("options", [{}, {"mode": "cold"}, {"mode": "warm"}], ids=["default", "cold", "warm"])
def test_sleep_during_plan_preparation_preserves_each_ask(harness, council, options):
    """Whichever mode is named, each request goes out once: the task stays in its process, asleep and woken by the
    answers, or awake after a refusal that names each reviewer. Once they have settled, the same task sleeps cold."""
    ctx, loop = council.ctx, council.loop
    reviewers = council.ask()
    receipt = _await_messages(ctx, **options)
    if options.get("mode") == "cold":
        assert receipt.startswith("⚠️ TOOL_ARG_ERROR (await_messages)"), receipt
        assert not getattr(ctx, "_model_sleep", None)
    left = _end_of_batch(loop)
    council.each_went_out_once(receipt, left)
    assert not left
    if options.get("mode") == "cold":
        assert all(name in receipt for name in reviewers), receipt
        assert not council.asleep
    else:
        armed = json.loads(receipt)
        assert (armed["reason"], armed["mode"]) == ("sleep_armed", "warm"), receipt
        assert sorted(armed.get("kept_process", [])) == ([] if options else reviewers), receipt
        assert council.asleep == [("warm", 0)], "no request had left when the sleep began"
        wait = load_task_result(harness.drive, ctx.task_id)["owner_wait"]
        assert wait["resume_reason"] == f"mail:{ctx.task_id}", wait
    assert owner_mailbox.drain_owner_entries(harness.drive, ctx.task_id, seen_ids=ctx._loop_mailbox_seen_ids)
    receipt = json.loads(_await_messages(ctx))
    assert receipt["mode"] == "cold" and "kept_process" not in receipt, receipt
    assert _end_of_batch(loop) == "cold"


def test_default_sleep_names_preparing_reviewers_and_the_folder_conflict(harness, council):
    reviewers = council.ask()
    folder = str(harness.workspace)
    write_task_result(harness.drive, "queued", "scheduled", parent_task_id="", root_task_id="queued",
                      delegation_role="", chat_id=0, project_id="room-b")
    queued = {"id": "queued", "root_task_id": "queued", "project_id": "room-b",
              "workspace_root": folder, "workspace_mode": "external", "metadata": {}}
    write_queue_document(harness.drive / "state" / "queue_snapshot.json", {
        "ts": utc_now_iso(), "pending": [{"id": "queued", "task": queued}], "running": []})
    receipt = _await_messages(council.ctx, tasks=["queued"])
    assert receipt.startswith("⚠️ TOOL_ARG_ERROR (await_messages)") and folder in receipt, receipt
    assert all(name in receipt for name in reviewers), receipt
    assert not getattr(council.ctx, "_model_sleep", None)
    council.each_went_out_once(receipt)


def test_an_ask_later_in_the_batch_withdraws_the_cold_sleep_armed_before_it(harness, council, request):
    """The last check before the sends close sees reviewers asked since the sleep was armed, and only this task's own:
    another task sleeps cold even when its id matches the review surface."""
    ctx, loop = council.ctx, council.loop
    assert json.loads(_await_messages(ctx, mode="cold"))["mode"] == "cold"
    reviewers = council.ask()
    assert not _end_of_batch(loop) and not budget_pause.dispatch_fenced(ctx.task_id) and not ctx._model_sleep
    notice = loop.messages[-1]["content"]
    assert notice.startswith("[SYSTEM NOTICE]"), notice
    assert all(name in notice for name in reviewers), notice
    other, other_loop = _loop_ctx(harness.drive, "plan_review")
    _running_row(harness.drive, other.task_id)
    request.addfinalizer(lambda: budget_pause.end_dispatch_fence(other.task_id))
    other._loop_mailbox_seen_ids = set()
    assert model_sleep.request_default_sleep(other, model_sleep.selectors(other))["mode"] == "cold"
    assert _end_of_batch(other_loop) == "cold"
    council.each_went_out_once(notice)


def test_reviewers_that_settle_on_an_unconfirmed_start_during_the_last_check_keep_the_task_awake(council, monkeypatch):
    """Between the reads of the last check each reviewer goes from preparation to a start that returned no run id, and
    settles. Only that start, read after the reviewers, can still refuse the sleep; missed, it would hold the task
    behind its closed sends (#6605)."""
    from ouroboros import external_runs, review_custody, skill_lifecycle_queue

    monkeypatch.setattr(review_custody, "_NO_RESEND", {})  # these unknown outcomes end with this test
    ctx, loop, sent = council.ctx, council.loop, []
    assert json.loads(_await_messages(ctx, mode="cold"))["mode"] == "cold"
    council.ask()

    def queued(_gateway, _thread_id, _request, *, idempotency_key):
        sent.append(idempotency_key)
        return {"state": "queued"}

    read = skill_lifecycle_queue.task_review_deliveries

    def between_the_reads(task_id):  # the tool calls are read before this, the reviewers after it
        council.settle()
        return read(task_id)

    monkeypatch.setattr(council.gateway, "start_thread_turn", queued)
    monkeypatch.setattr(skill_lifecycle_queue, "task_review_deliveries", between_the_reads)
    monkeypatch.setattr(budget_pause, "request_pause",
                        lambda *_a, **_kw: pytest.fail("the sends were closed over an unconfirmed start"))
    assert not _end_of_batch(loop) and not budget_pause.dispatch_fenced(ctx.task_id) and not ctx._model_sleep
    starts = external_runs.observe_task_runs(ctx.drive_root, ctx.task_id, request_stop=False)["runs"]
    assert not any(run["run_id"] for run in starts), starts
    assert sorted(run["invocation_id"] for run in starts) == sorted(sent) and len(set(sent)) == len(SEATS), starts
    notice = loop.messages[-1]["content"]
    assert notice.startswith("[SYSTEM NOTICE]") and "review_unsettled" not in notice, notice
    assert all(f"delegated_run {token}" in notice for token in sent), notice
