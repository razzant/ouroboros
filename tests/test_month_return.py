"""What the monthly limit stopped goes on by itself on the first, and after a raise; everything else stays.

Every scene runs the assignment pass over a real queue, a real ledger and the saved monthly sum. The stops are made now,
by the doors that make them; only the clock that names the month moves, to one minute past the next midnight of the first.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from types import SimpleNamespace

import pytest

from ouroboros import budget_pause, settings_setup_contract as contract, usage_accounting as ua, usage_days, usage_store
from ouroboros.budget_period import month_bounds, next_reset
from ouroboros.settings_setup_contract import (
    BUDGET_TIMEZONE_KEY, MONTHLY_BUDGET_KEY, MONTHLY_BUDGET_RAISED_AT_KEY, MONTHLY_BUDGET_SINCE_KEY,
)
from supervisor import month_return
from tests._budget_pause_exact_helpers import _idle_worker, _install_queue, _parked

ZONE = "Europe/Moscow"


def _iso(instant):
    return dt.datetime.fromtimestamp(instant, dt.timezone.utc).isoformat()


@pytest.fixture
def month(tmp_path, monkeypatch):
    """$20 a month, set yesterday, and all of it spent. The total budget has nothing left either, so a reader that
    forgot the month refuses every return here."""
    from ouroboros import pricing

    monkeypatch.setenv("TOTAL_BUDGET", "1")
    monkeypatch.setenv("OUROBOROS_MODEL", "openai::gpt-5.2")  # a paid route
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(pricing, "_pricing_fetch_in_progress", set())
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    state.init_state()
    sent, notes = [], []
    _idle_worker(workers, sent)
    monkeypatch.setattr(workers, "load_state", lambda: {**state.load_state(), "owner_chat_id": 1})
    monkeypatch.setattr(workers, "send_with_budget", lambda _chat, text, **kw: notes.append(text))
    monkeypatch.setattr(month_return, "_TRIED", {})

    def save(limit=20, *, since=None, raised=None):
        document = {"TOTAL_BUDGET": 1, "OUROBOROS_MODEL": "openai::gpt-5.2"}
        if limit is not None:
            document |= {MONTHLY_BUDGET_KEY: limit, BUDGET_TIMEZONE_KEY: ZONE,
                         MONTHLY_BUDGET_SINCE_KEY: _iso(since or time.time() - 86_400)}
        if raised is not None:
            document[MONTHLY_BUDGET_RAISED_AT_KEY] = _iso(raised)
        (tmp_path / "settings.json").write_text(json.dumps(document), encoding="utf-8")

    def clock(instant):
        for module in (contract, usage_days):
            monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: instant))

    def first(later=0):
        """One minute into the next month, or into a later one."""
        instant = time.time()
        for _ in range(later + 1):
            instant = next_reset(instant, ZONE)
        clock(instant + 60)
        return instant

    def spend(usd, name="spender", at=None):
        stamp = _iso(time.time() if at is None else at)
        row = {"kind": "attempt", "attempt_id": name, "task_id": name, "root_task_id": name, "model": "openai/gpt-5.2",
               "provider": "openai", "category": "task", "source": "test", "reservation_upper_bound_usd": "1",
               "pricing_known": True, "ts": stamp}
        with usage_store.hold(tmp_path) as txn:
            for step in ({"state": "reserved"}, {"state": "dispatched"},
                         {"state": "settled", "cost_usd": usd, "cost_final": True}):
                txn.write({**row, **step}, txn.attempt(name))

    def queued(task_id, **fields):
        row = {"id": task_id, "type": "task", "chat_id": 1, "priority": 1, "root_task_id": task_id,
               "admitted_dispatch": "none", "_attempt": 1, **fields}
        workers.PENDING.append(row)
        return row

    def row(task_id):
        return next(item for item in workers.PENDING if item["id"] == task_id)

    def held(task_id):
        """Whether the work still waits as money left it."""
        item = row(task_id)
        return "_budget_pause" in item and "_budget_pause_resume" not in item

    save()
    usage_store.migrate_from_journal(tmp_path)
    spend("20")
    yield SimpleNamespace(root=tmp_path, queue=queue, state=state, workers=workers, sent=sent, notes=notes, save=save,
                          clock=clock, first=first, spend=spend, queued=queued, row=row, held=held,
                          parked=lambda task_id, **kw: _parked(tmp_path, monkeypatch, task_id=task_id, **kw)[0],
                          tick=lambda: month_return.tick(queue), assign=workers.assign_tasks)
    usage_store.forget(tmp_path)


def test_a_work_saved_mid_thought_goes_on_by_itself_on_the_first(month):
    """The smallest scene: the month's money stopped a running work, the clock passes midnight, the work goes on."""
    task = month.parked("thinking")
    assert month.tick() is None and month.held("thinking")
    month.first()
    assert month.tick()["ok"] is True
    grant = task["_budget_pause_resume"]
    assert "_budget_pause" not in task
    assert grant["by"] == {"actor": "host", "text": "the monthly limit started over"}
    assert month.tick() is None  # once


def _saved_work(month, monkeypatch, task_id="saved", **fields):
    """A work that ran once and whose saved work waits for a worker: the limit holds it (its source reads as valid)."""
    from supervisor import task_admission

    monkeypatch.setattr(task_admission, "working_resume_refusal", lambda *_a, **_k: "")
    month.spend("0", task_id)
    row = month.queued(task_id, _attempt=2, _working_recovery={"source_task_id": task_id, "from_attempt": 1}, **fields)
    row.pop("admitted_dispatch")
    return row


def test_every_kind_of_stop_goes_on_one_a_pass_and_once(month, monkeypatch):
    month.parked("thinking")
    _saved_work(month, monkeypatch)
    month.queued("never")
    month.assign()  # the limit stops the two that wait for a worker
    assert month.row("saved")["_budget_pause"]["continuation"] == "working"
    assert month.row("never")["_budget_pause"]["replay_safe"] is True
    month.first()
    pressed = [month.tick()["task_id"] for _ in range(3)]
    assert pressed == ["thinking", "saved", "never"]  # the oldest stop first
    assert not any("_budget_pause" in row for row in month.workers.PENDING)
    assert month.tick() is None


def test_saved_work_held_for_days_goes_on_with_the_time_it_had(month, monkeypatch):
    """Its clock starts at its first start: the days it stood at the limit are not execution, or its lifetime
    would end it before its next call."""
    from ouroboros.model_wait import execution_elapsed_seconds

    row, days, ran = _saved_work(month, monkeypatch), 4 * 86_400, 120
    month.save(since=time.time() - 2 * days)
    month.assign()
    row["_working_recovery"]["started_at"] = time.time() - days - ran
    row["_budget_pause"]["paused_at"] = _iso(time.time() - days)
    month.first()
    assert month.tick()["ok"] is True and "_budget_pause" not in row
    clock = {**row["_working_recovery"], "task": row}  # what its next start hands its worker
    assert ran <= execution_elapsed_seconds(clock, time.time()) < ran + 60


def test_saved_work_that_kept_no_start_of_its_clock_gains_no_days(month, monkeypatch):
    """An older version's saved work: its clock starts when a worker takes it, so there is nothing to take out of it."""
    from ouroboros.model_wait import execution_elapsed_seconds

    row = _saved_work(month, monkeypatch)
    month.save(since=time.time() - 8 * 86_400)
    month.assign()
    row["_budget_pause"]["paused_at"] = _iso(time.time() - 4 * 86_400)
    month.first()
    assert month.tick()["ok"] is True
    now = time.time()
    assert execution_elapsed_seconds({**row["_working_recovery"], "started_at": now, "task": row}, now + 800) == 800


def test_a_saved_helper_its_root_resumes_goes_on_with_the_time_it_had(month, monkeypatch):
    """The root's own Resume of it closes the days at the limit as the host's does."""
    from ouroboros.model_wait import execution_elapsed_seconds

    month.parked("root")
    helper, days, ran = _saved_work(month, monkeypatch, "helper", root_task_id="root", parent_task_id="root"), 4 * 86_400, 120
    month.assign()
    helper["_working_recovery"]["started_at"] = time.time() - days - ran
    helper["_budget_pause"]["paused_at"] = _iso(time.time() - days)  # before the sum was set: the pass leaves it to its root
    month.first()
    assert month.tick()["task_id"] == "root" and month.tick() is None
    assert month.queue.resume_budget_paused_task("helper", selected_by="root")["ok"] is True
    clock = {**helper["_working_recovery"], "task": helper}
    assert ran <= execution_elapsed_seconds(clock, time.time()) < ran + 60


def test_the_assignment_pass_itself_sends_a_returned_work_to_a_worker(month):
    month.queued("never")
    month.assign()
    month.assign()
    assert month.sent == [] and month.held("never")
    month.first()
    month.assign()
    assert [task["id"] for task in month.sent] == ["never"]


@pytest.mark.parametrize("later", [0, 1])  # the computer awake on the first, or asleep through all of the next month
def test_a_saved_queue_goes_on_after_a_restart(month, later):
    month.parked("thinking")
    month.queued("never")
    month.assign()
    month.queue.persist_queue_snapshot(reason="test")
    month.workers.PENDING[:] = []
    month.first(later)
    assert month.queue.restore_pending_from_snapshot() == 2
    assert {month.tick()["task_id"], month.tick()["task_id"]} == {"thinking", "never"}


def test_a_helper_follows_its_root(month):
    """The helper stopped first, as helpers do; alone it would work for a root that still stands."""
    month.queued("helper", root_task_id="root", parent_task_id="root")
    month.assign()
    month.parked("root")
    month.first()
    assert month.row("helper")["_budget_pause"]["paused_at"] < _iso(month.row("root")["_budget_pause"]["paused_at"])
    assert [month.tick()["task_id"], month.tick()["task_id"]] == ["root", "helper"]


def _refusing(month, monkeypatch, task_id, error):
    """The door refuses this one work with ``error`` until the returned set is emptied."""
    real, refused = month.queue.resume_budget_paused_task, {task_id}
    monkeypatch.setattr(month.queue, "resume_budget_paused_task", lambda tid, **kw: (
        {"ok": False, "error": error} if tid in refused else real(tid, **kw)))
    return refused


def _returning(month):
    return set(month_return.returning(month.workers.PENDING))


@pytest.mark.parametrize("error, promised", [("update_in_progress", {"root", "helper"}), ("lifetime_exhausted", set())])
def test_a_helper_waits_for_a_refused_root_and_not_for_one_that_sleeps(month, monkeypatch, error, promised):
    month.queued("helper", root_task_id="root", parent_task_id="root")
    month.assign()
    root = month.parked("root")
    month.first()
    _refusing(month, monkeypatch, "root", error)
    assert month.tick()["error"] == error
    assert month.tick() is None and month.held("helper") and _returning(month) == promised
    root["_budget_pause"] = {**root["_budget_pause"], "reason": "sleep", "rail": budget_pause.RAIL_MODEL_SLEEP}
    assert month.tick()["task_id"] == "helper"  # the root sleeps until this helper ends


def test_a_work_past_its_deadline_is_promised_nothing_and_never_pressed(month, monkeypatch):
    """Its helper neither: it follows a root that will not go."""
    month.queued("helper", root_task_id="late", parent_task_id="late")
    month.assign()
    month.parked("late", extra={"deadline_at": _iso(time.time() - 60)})
    month.first()
    monkeypatch.setattr(month.queue, "resume_budget_paused_task", lambda *_a, **_k: pytest.fail("pressed"))
    assert _returning(month) == set() and month.tick() is None


# ---- what stays ---------------------------------------------------------------------------------------------------

def _pause(task_id):
    from supervisor.owner_pause_control import request_owner_pause

    answer = request_owner_pause(task_id, request_id=f"press-{task_id}", by={"actor": "owner"})
    assert answer.get("ok"), answer


def _fence(root, task_id):
    from ouroboros.owner_pause import fence_closed, read_fence

    return fence_closed(read_fence(root, task_id))


@pytest.mark.parametrize("started", [True, False])
def test_a_pause_pressed_on_the_waiting_card_stands(month, started):
    month.parked("work") if started else month.queued("work")
    month.assign()
    _pause("work")
    month.first()
    for _ in range(2):
        assert month.tick() is None
    assert month.held("work") and _fence(month.root, "work")


@pytest.mark.parametrize("started", [True, False])
def test_a_pause_that_lands_between_the_look_and_the_press_wins(month, monkeypatch, started):
    from supervisor import sleep_wake

    month.parked("work") if started else month.queued("work")
    month.assign()
    month.first()
    looked = sleep_wake._vetoed

    def look_then_pause(q, task):
        answer = looked(q, task)
        _pause("work")
        return answer

    monkeypatch.setattr(sleep_wake, "_vetoed", look_then_pause)
    assert month.tick()["error"] == "selection_authority_changed"
    assert month.held("work") and _fence(month.root, "work")


@pytest.mark.parametrize("started", [True, False])
def test_a_stop_under_way_ends_the_work_and_never_starts_it(month, started):
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result

    month.parked("work") if started else month.queued("work")
    month.assign()
    if not started:
        write_task_result(month.root, "work", STATUS_SCHEDULED, result="queued")
    request_cancel(month.root, "work", reason="test", source="owner")
    month.first()
    assert month.tick()["ok"] is False and month.held("work")


@pytest.mark.parametrize("after", [True, False])
def test_a_panic_after_the_stop_keeps_the_work(month, after):
    month.parked("work")
    stopped = month.row("work")["_budget_pause"]["paused_at"]
    at = int((stopped + (5 if after else -5)) * 1e9)
    month.state.update_state(lambda live: live.update(panic_ingress_receipt={"mtime_ns": at}))
    month.first()
    assert (month.tick() is None) is after


def test_an_unconfirmed_panic_receipt_starts_nothing(month):
    from supervisor import state

    month.parked("work")
    month.state.update_state(lambda live: state.mark_unconfirmed(live, "panic_ingress_receipt"))
    month.first()
    assert month.tick() is None and month_return.returning(month.workers.PENDING) == {}


@pytest.mark.parametrize("unreadable", [True, False])
def test_a_panic_whose_holds_were_not_saved_starts_nothing(month, monkeypatch, unreadable):
    """The start that should have received the Panic could not save its holds: its input still stands, so nothing goes
    on, for the pass and for the card, whatever kind of stop."""
    from ouroboros import installation_stop
    from supervisor import queue, worker_chat_lane

    month.parked("thinking")
    month.queued("never")
    month.assign()
    month.queue.persist_queue_snapshot(reason="test")
    month.workers.PENDING[:] = []
    month.first()
    if unreadable:
        monkeypatch.setattr(installation_stop, "panic_input", lambda _root: (_ for _ in ()).throw(OSError("test")))
    else:
        installation_stop.write_panic_input(month.root)
    assert month.queue.restore_pending_from_snapshot() == 2
    with monkeypatch.context() as failing:
        failing.setattr(queue, "publish_queue_snapshot", lambda **_kw: False)
        worker_chat_lane.auto_resume_after_restart()
    for _ in range(3):
        month.assign()
    assert month.sent == [] and _returning(month) == set()
    assert "_budget_pause" in month.row("thinking") and "_budget_pause" in month.row("never")


def test_a_stop_from_before_the_sum_was_set_waits_for_resume(month):
    month.parked("work")
    month.save(since=time.time() + 1)
    month.first()
    assert month.tick() is None and month.held("work")
    assert month.queue.resume_budget_paused_task("work")["ok"] is True  # a person's Resume serves it as before


def test_without_a_monthly_sum_nothing_goes_on_by_itself(month, monkeypatch):
    month.parked("work")
    month.save(None)
    monkeypatch.setattr(contract, "_total_budget", lambda *_a: 1000.0)
    month.first()
    assert month.tick() is None and month.held("work")


@pytest.mark.parametrize("stop", [
    {"reason": "sleep", "rail": budget_pause.RAIL_MODEL_SLEEP},  # it waits for what it chose
    {"rail": budget_pause.RAIL_GRACEFUL_CEILING},  # a planning stop of the task's own ceiling
    {"scope": "root", "rail": budget_pause.RAIL_DISPATCH_REFUSED},  # its own cap
    {"paused_at": None},  # nobody knows when
])
def test_other_stops_wait_for_their_own_word(month, stop):
    task = month.parked("work")
    task["_budget_pause"] = {**task["_budget_pause"], **stop}
    month.first()
    assert month.tick() is None and month_return.returning(month.workers.PENDING) == {}


@pytest.mark.parametrize("mark", [
    {"_budget_pause_hold": {"reason": "owner_restart_hold", "held_at": "2026-12-01T00:00:00+00:00"}},
    {"_budget_pause_hold": {"reason": "saved_work_hold", "door": "app_stop"}},
])
def test_a_hold_over_the_stopped_work_keeps_it(month, mark):
    month.queued("work")
    month.assign()
    month.row("work").update(mark)
    month.first()
    assert month.tick() is None and month.held("work")
    assert month_return.returning(month.workers.PENDING) == {}  # nor does its card promise it


def test_an_empty_month_presses_nothing_and_says_nothing(month):
    """January's money is gone at once: a work that never started would be let go, stopped again on the same pass and
    announced in Main each time."""
    month.queued("never")
    month.assign()
    assert len(month.notes) == 1
    stopped = month.row("never")["_budget_pause"]["paused_at"]
    first = month.first()
    month.spend("20", "january", at=first + 1)
    for _ in range(3):
        month.assign()
    assert len(month.notes) == 1 and month.row("never")["_budget_pause"]["paused_at"] == stopped


def test_an_unreadable_ledger_presses_nothing_and_is_asked_once(month, monkeypatch):
    """One payer, one question, for the pass and for the card: many works do not make many waits for a held ledger."""
    from ouroboros import usage_admission

    for name in ("one", "two", "three"):
        month.parked(name)
    month.first()
    asked = []

    def broken(_root, *, display=False):
        asked.append(display)
        raise ua.UsageAccountingError("test")

    monkeypatch.setattr(usage_admission, "global_limit_reached", broken)
    assert month.tick() is None and month.held("one") and asked == [False]
    # No money known: the cards name the next month, which is still true.
    assert set(month_return.returning(month.workers.PENDING).values()) == {_iso(next_reset(contract.time.time(), ZONE))}
    assert asked == [False, True]


def test_a_card_never_waits_for_the_exact_read_and_reads_nothing_its_state_has_read(month, monkeypatch):
    from ouroboros import usage_admission

    month.parked("work")
    raised = time.time()
    month.save(20, raised=raised)  # still spent: only the exact read may refuse, and a card does not ask it
    monkeypatch.setattr(usage_admission, "_deciding_read", lambda *_a, **_k: pytest.fail("the exact read"))
    assert month_return.returning(month.workers.PENDING) == {"work": _iso(next_reset(raised, ZONE))}
    month.save(200, raised=raised)
    monkeypatch.setattr(usage_admission, "global_limit_reached", lambda *_a, **_k: pytest.fail("a second read"))
    [stopped] = _snapshot(month)["works"]
    assert stopped["members"]["states"]["work"]["returns_on"] == _iso(raised)


def test_a_refusal_the_clock_heals_is_tried_again_and_its_card_keeps_the_promise(month, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(month_return, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    month.queued("work")
    month.assign()
    month.first()
    refused = _refusing(month, monkeypatch, "work", "update_in_progress")
    assert month.tick()["error"] == "update_in_progress"
    returns, turn, asks, controls = _shown(month)
    assert returns and turn == [] and asks is False and "pause" in controls  # ``Pause`` keeps it from the next try
    clock[0] += 599
    assert month.tick() is None
    refused.clear()
    clock[0] += 2
    assert month.tick()["ok"] is True


def test_a_refusal_only_a_person_can_settle_makes_an_ordinary_stopped_work_of_it(month, monkeypatch):
    """For this stop, after a restart as well; a person's Resume then takes the word away with the pause."""
    month.queued("work")
    month.queued("next")
    month.assign()
    month.first()
    refused = _refusing(month, monkeypatch, "work", "pause_record_unreadable")
    assert month.tick()["error"] == "pause_record_unreadable" and month.tick()["task_id"] == "next"
    month.workers.PENDING.remove(month.row("next"))
    returns, turn, asks, controls = _shown(month)
    assert returns is None and turn and asks is True and controls == {"resume", "stop"}
    month.workers.PENDING[:] = []
    assert month.queue.restore_pending_from_snapshot() == 2
    assert month.tick() is None and _returning(month) == set()
    refused.clear()
    assert month.queue.resume_budget_paused_task("work")["ok"] is True and "_budget_pause" not in month.row("work")


@pytest.mark.parametrize("started", [True, False])
def test_a_sum_removed_during_the_press_starts_nothing(month, monkeypatch, started):
    """The total would pay for a work that only the month was to bring back."""
    from supervisor import sleep_wake

    month.parked("work") if started else month.queued("work")
    month.assign()
    month.first()
    monkeypatch.setattr(contract, "_total_budget", lambda *_a: 1000.0)
    monkeypatch.setattr(sleep_wake, "_vetoed", lambda _q, _task: month.save(None) or "")
    assert month.tick()["error"] == "selection_authority_changed" and month.held("work")


def test_a_work_whose_resume_breaks_holds_up_no_other(month, monkeypatch):
    real = month.queue.resume_budget_paused_task
    monkeypatch.setattr(month.queue, "resume_budget_paused_task",
                        lambda task_id, **kw: 1 / 0 if task_id == "broken" else real(task_id, **kw))
    month.parked("broken")
    month.parked("sound")
    month.first()
    assert month.tick()["ok"] is False and month.tick()["task_id"] == "sound" and month.tick() is None


# ---- a raise in the middle of the month -----------------------------------------------------------------------------

@pytest.mark.parametrize("returns", [True, False])
def test_a_raise_returns_the_works_while_the_switch_says_so(month, monkeypatch, returns):
    monkeypatch.setattr(month_return, "RAISE_RETURNS", returns)
    task = month.parked("thinking")
    raised = time.time()
    month.save(200, raised=raised)
    # What the card is told: the past instant while only the pass is awaited, else the first of the next month.
    assert month_return.returning([task]) == {"thinking": _iso(raised if returns else next_reset(raised, ZONE))}
    answer = month.tick()
    if not returns:
        assert answer is None and month.held("thinking")
        return
    assert answer["ok"] and task["_budget_pause_resume"]["by"]["text"] == "the monthly limit was raised"


def test_a_raise_that_gives_no_room_and_a_stop_after_the_raise_return_nothing(month):
    task = month.parked("before")
    month.save(20, raised=time.time())
    assert month.tick() is None and month.held("before")  # the raised sum is spent as well
    assert month_return.returning([task]) == {"before": _iso(next_reset(time.time(), ZONE))}
    month.save(200, raised=time.time() - 60)
    assert month.tick() is None and month.held("before")  # stopped since: the raised sum itself ran out, then a price fell


# ---- what the mind, the card and Main are told ------------------------------------------------------------------------

def test_the_mind_is_told_that_the_month_started_over_and_never_that_a_person_pressed(month, monkeypatch):
    from ouroboros import owner_wait
    from tests._budget_pause_exact_helpers import _loop_ctx

    task = month.parked("thinking")
    month.first()
    assert month.tick()["ok"] is True
    ctx, _limit = _loop_ctx(month.root, "thinking")
    ctx.budget_pause_resume = task["_budget_pause_resume"]
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    messages = []
    budget_pause.resume_paused_loop(SimpleNamespace(_ctx=ctx), budget_pause.load_budget_pause(ctx), messages, {}, {}, set(),
                                    budget_remaining_usd=20.0)
    notice = messages[-1]["content"]
    assert "continued from its budget pause after the monthly limit started over (" in notice
    assert "your human" not in notice and "explicit Resume" not in notice


def test_a_returned_root_can_still_resume_its_helper(month):
    month.parked("root")
    helper = month.parked("helper", root_task_id="root", extra={"parent_task_id": "root"})
    helper["_budget_pause"]["paused_at"] = None  # the pass leaves this one to its root
    month.first()
    assert month.tick()["task_id"] == "root" and month.tick() is None
    assert month.queue.resume_budget_paused_task("helper", selected_by="root")["ok"] is True


def _snapshot(month):
    from starlette.requests import Request

    from ouroboros.gateway import state as gateway_state

    app = SimpleNamespace(state=SimpleNamespace(drive_root=month.root, repo_dir=month.root))
    return gateway_state._state_snapshot(Request({"type": "http", "app": app, "headers": [], "query_string": b""}))


def _shown(month):
    from ouroboros.gateway.main_decisions import owner_actions
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros.gateway.work_projection import works_snapshot

    raw, owners = {}, []
    _chat_activities_snapshot_safe(month.root, work_facts=raw, decision_owners=owners)
    [work] = works_snapshot(month.root, owners, raw)["works"]
    [owner] = owners
    return (work["members"]["states"]["work"].get("returns_on"), work["turn"], owner_actions(owner)[1],
            {row["action"] for row in work["controls"]})


def test_the_card_says_when_it_goes_on_and_asks_nobody(month):
    month.queued("work")
    month.assign()
    returns, turn, asks, controls = _shown(month)
    assert returns == _iso(next_reset(time.time(), ZONE))
    assert asks is False and turn == [] and controls == {"pause", "resume", "stop"}
    assert "returns_on" not in month.row("work")["_budget_pause"]  # said by the census, kept nowhere
    month.first()
    assert _shown(month)[0] == _iso(month_bounds(contract.budget_month(), ZONE)[0])  # its turn has come

    _pause("work")
    returns, _turn, _asks, controls = _shown(month)
    assert returns is None and "pause" not in controls


def test_without_a_month_the_card_waits_for_a_person_as_before(month):
    month.save(None)
    month.queued("work")
    month.assign()
    returns, turn, asks, controls = _shown(month)
    assert returns is None and asks is True and turn and controls == {"resume", "stop"}


def test_the_state_counts_the_works_that_wait_for_the_month(month):
    month.parked("one")
    month.queued("two")
    month.assign()
    assert _snapshot(month)["accounting"]["month"]["waiting"] == 2
    month.parked("own-cap", scope="root")
    month.parked("late", extra={"deadline_at": _iso(time.time() - 60)})
    assert _snapshot(month)["accounting"]["month"]["waiting"] == 2


def test_the_hold_of_an_own_wake_says_that_it_goes_on(month):
    """An own wake ends at this limit and is not held; one an older version left held returns like any other work."""
    from ouroboros.consciousness_hold import held_wake_cause

    month.parked("own-wake")
    hold = held_wake_cause(month.root, "own-wake")
    assert hold["cause"] == "total_budget" and hold["returns_on"] == _iso(next_reset(time.time(), ZONE))
    month.save(since=time.time() + 1)
    assert "returns_on" not in held_wake_cause(month.root, "own-wake")


@pytest.mark.parametrize("dated", [True, False])
def test_a_first_call_refused_before_anything_was_sent_bears_the_time_of_the_refusal(month, dated):
    from ouroboros.task_results import load_task_result
    from supervisor.events_budget import _handle_budget_pause
    from tests._budget_pause_exact_helpers import _supervisor_ctx

    task = {"id": "work", "type": "task", "chat_id": 1, "root_task_id": "work", "_attempt": 1}
    month.workers.RUNNING["work"] = {"task": task, "worker_id": 0, "attempt": 1}
    began = time.time()
    _handle_budget_pause({"type": "budget_pause", "task_id": "work", "worker_id": 0, **({"ts": _iso(began - 3)} if dated else {}), "resource_limit": {
        "status": "paused_before_dispatch", "scope": "global", "root_task_id": "work", "physical_calls": 0,
        "replay_safe": True, "auto_resume": False}}, _supervisor_ctx(month.root, month.workers, month.queue, [], []))
    paused_at = month.row("work")["_budget_pause"]["paused_at"]
    stopped = dt.datetime.fromisoformat(paused_at).timestamp()  # whole microseconds, of a clock Windows moves every 16 ms
    assert paused_at == _iso(began - 3) if dated else began - 1e-3 <= stopped <= time.time()
    assert load_task_result(month.root, "work")["resource_limit"]["paused_at"] == paused_at
    month.save(200, raised=began - 1)  # before the word of a dated refusal came, and before an undated one can have been
    assert (month.tick() or {}).get("task_id") == ("work" if dated else None)
    month.first()
    assert dated or month.tick()["task_id"] == "work"


@pytest.mark.parametrize("limit, returns, said", [
    (20, True, "go on by themselves when the month starts over or you raise the limit above what is spent."),
    (20, False, "go on by themselves when the month starts over; after a raise of the limit, Resume continues each one."),
    (None, True, "Raising the limit does not resume them automatically: Resume continues each one."),
])
def test_main_is_told_what_the_paused_works_wait_for(month, monkeypatch, limit, returns, said):
    monkeypatch.setattr(month_return, "RAISE_RETURNS", returns)
    month.save(limit)
    month.queued("work")
    month.assign()
    assert len(month.notes) == 1 and month.notes[0].endswith(said)
