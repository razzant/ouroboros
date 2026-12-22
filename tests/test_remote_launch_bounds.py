"""A remote session never outlives the task that started it, however long its start waited (#4917).

The absolute end measured before admission travels beside the body (``bound_at``) to
``remote_deadline.start_deadline``, which keeps the earlier of it and the asked duration counted from the permission.
A delegated start measures that end in ``bounded_max_seconds`` (``MaxSecondsBound.until``) and keeps the earlier of
its two measurements (``freeze_start_cap``); a review slot records its own end on its START row
(``first_start_slot``, ``generation_end_at``), capped by the end its window opened with (``first_start_closes_at``):
the calendar deadline less finalization time and the end of the task's execution window, its author's past the
review's own operation wait and a background review's frozen frame (``fresh_send_window``). That end counts from the
task's recorded start on the wall clock (``execution_window_bounds``), so sleep before the window opened is not given
back; it is read once and kept through checks and capacity admission. An end that has already come refuses the START
before its row or any POST. A lawful huge window ends past any date and records no end of its own. The first send
names that end; a continuation's window keeps it. A replay names none: the permission its first send saved keeps that
end. The stand tests run against ``tests/_remote_engine_stand.py``: no real SSH, host, engine, model or account is
used.
"""

from __future__ import annotations

import json
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from ouroboros import execution_domain as domain
from ouroboros import remote_deadline as deadline
from ouroboros.deadline_utils import parse_deadline_ts
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from tests._review_session_route_shared import fake_route as _fake_route

pytest_plugins = ("tests._remote_engine_stand",)
fake_route = _fake_route

T = 2_000_000_000.0  # the wall clock when the unit tests' task measures its end


def _at(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


class _Gateway:
    """Records what each start was handed: its key, its body and every option beside the body."""

    def __init__(self, staging: bool):
        self.stages_workspace = staging
        self.calls = []

    def start_run(self, body, *, idempotency_key, **options):
        self.calls.append((idempotency_key, dict(body), options))
        return {"runId": f"run-{len(self.calls)}"}


@pytest.fixture
def wall(monkeypatch):
    """One wall clock under both reads ``bounded_max_seconds`` makes: its own ``time.time()`` and the deadline's
    ``utc_now()``. ``back`` seconds make the second read that much earlier (the clock stepped back between them)."""
    from ouroboros import config, deadline_utils, delegate_start_claims

    clock = SimpleNamespace(now=T, back=0.0)
    monkeypatch.setattr(delegate_start_claims, "time", SimpleNamespace(time=lambda: clock.now))
    monkeypatch.setattr(deadline_utils, "utc_now",
                        lambda: datetime.fromtimestamp(clock.now - clock.back, tz=timezone.utc))
    monkeypatch.setattr(config, "get_task_abs_ceiling_sec", lambda: None)
    return clock


def _running(monkeypatch, wall, left=1800.2):
    """This task's live model-wait owner: ``left`` seconds of its execution window remained at ``T``, and the
    window spends as the wall advances."""
    from ouroboros import model_wait

    waiter = SimpleNamespace(task_id="t-bound", execution_window_remaining=lambda: left - (wall.now - T))
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: waiter)


def _task(*, deadline_in=None, lifetime=7200):
    """A task with no recorded start: a finite ``lifetime`` then counts from each read."""
    metadata = {"execution_timeout_sec": lifetime} if lifetime else {}
    if deadline_in is not None:
        metadata["deadline_at"] = _at(T + deadline_in)  # written once, whatever the wall reads later
    return SimpleNamespace(task_id="t-bound", task_started_at=None, task_metadata=metadata)


@contextmanager
def _resumed_frame(wall, monkeypatch, root):
    """The worker binds 60 s after T; the retained original start, 35 s carried and 20 s paused give T+1785."""
    from ouroboros import deadline_utils, model_wait

    wall.now, mono = T + 60, SimpleNamespace(now=5000.0)
    clock = SimpleNamespace(time=lambda: wall.now, monotonic=lambda: mono.now)
    monkeypatch.setattr(model_wait, "time", clock)
    monkeypatch.setattr(deadline_utils, "time", clock)
    task = {"id": "t-bound", "execution_timeout_sec": 1800, "_execution_consumed_sec": 35}
    ctx = _task(lifetime=1800)
    ctx.task_started_at = T
    with model_wait.task_model_wait_scope(task=task, drive_root=root, event_queue=None, worker_slot_held=False) as frame:
        frame.tool_context = ctx
        frame.restore_continuation({}, started_at=T, budget_paused_sec=20)
        yield ctx, mono


def test_the_task_end_is_its_earlier_unrounded_bound_even_when_whole_seconds_tie(wall, monkeypatch):
    """1800.9 s of deadline and 1800.2 s of execution window both round to 1800, and the tie names the deadline;
    the end the start carries is the window's, 0.7 s sooner. An explicit ask and a wire reserve change the body's
    cap only."""
    from ouroboros.delegate_registration_policy import (
        CAP_BASIS_DEADLINE_DERIVED, CAP_BASIS_LIFETIME_DERIVED, CAP_BASIS_REQUESTED,
    )
    from ouroboros.delegate_start_claims import bounded_max_seconds

    _running(monkeypatch, wall)
    derived = bounded_max_seconds(_task(deadline_in=1800.9), None)
    assert (derived.seconds, derived.basis) == (1800, CAP_BASIS_DEADLINE_DERIVED)
    assert derived.until == pytest.approx(T + 1800.2, abs=1e-6)
    asked = bounded_max_seconds(_task(deadline_in=1800.9), 600)
    assert (asked.seconds, asked.basis, asked.until) == (600, CAP_BASIS_REQUESTED, derived.until)
    reserved = bounded_max_seconds(_task(deadline_in=1800.9), None, handoff_reserve=1)
    assert (reserved.seconds, reserved.until) == (1799, derived.until)
    window_only = bounded_max_seconds(_task(), None)
    assert (window_only.seconds, window_only.basis, window_only.until) == (1800, CAP_BASIS_LIFETIME_DERIVED,
                                                                           derived.until)


def test_a_calendar_deadline_ends_at_its_written_instant_when_the_wall_steps_back_between_reads(wall):
    """The first read says T+5, the deadline's own read T: the remainder then counts 5 s too many, and adding it
    to the first read would end 5 s past the written deadline."""
    from ouroboros.delegate_start_claims import bounded_max_seconds

    wall.now, wall.back = T + 5.0, 5.0
    bound = bounded_max_seconds(_task(deadline_in=1800.9), None)
    assert bound.seconds == 1800 and bound.until == pytest.approx(T + 1800.9, abs=1e-6)


def test_the_frozen_start_keeps_the_end_its_first_measurement_saw(wall, monkeypatch):
    """Measured again 12 s later (with no recorded start the lifetime counts from each read), the window would end
    at T+1812.2. The frozen start keeps T+1800.2 beside its narrower body cap, one second of which the credit
    approval leaves for its handoff."""
    from ouroboros import claudexor_credit_dispatch
    from ouroboros.delegate_registration_policy import CAP_BASIS_LIFETIME_DERIVED
    from ouroboros.delegate_start_claims import bounded_max_seconds, freeze_start_cap

    monkeypatch.setattr(claudexor_credit_dispatch, "add_session_approval",
                        lambda _gateway, request, **_kw: request.update(creditApproval={"id": "c-1"}))
    task = _task(lifetime=1800.2)
    initial = bounded_max_seconds(task, None)
    wall.now += 12.0
    request = {"prompt": "p"}
    seconds, basis, until = freeze_start_cap(task, SimpleNamespace(), request, None, initial)
    assert (seconds, basis, request["maxSeconds"]) == (1799, CAP_BASIS_LIFETIME_DERIVED, 1799)
    assert until == initial.until == pytest.approx(T + 1800.2, abs=1e-6)


def test_a_task_with_neither_deadline_nor_finite_lifetime_names_no_end(wall, monkeypatch):
    from ouroboros import claudexor_credit_dispatch
    from ouroboros.delegate_registration_policy import CAP_BASIS_UNBOUNDED
    from ouroboros.delegate_start_claims import bounded_max_seconds, freeze_start_cap

    monkeypatch.setattr(claudexor_credit_dispatch, "add_session_approval", lambda *_args, **_kw: None)
    task = _task(lifetime=None)
    initial = bounded_max_seconds(task, None)
    assert (initial.seconds, initial.basis, initial.until) == (0, CAP_BASIS_UNBOUNDED, None)
    request = {"prompt": "p"}
    assert freeze_start_cap(task, SimpleNamespace(), request, None, initial) == (0, CAP_BASIS_UNBOUNDED, None)
    assert "maxSeconds" not in request


@pytest.mark.parametrize("staging,recovering,bound,expected", [
    (True, False, T + 1800.2, {"bound_at": T + 1800.2}),
    (True, False, None, {}),  # a start with no earlier end: its permission counts the body's duration
    (True, True, None, {"recovering": True}),  # a retry: its first bound stays in its permission
    (False, False, T + 1800.2, {}),  # a local engine keeps its own clock and its unchanged wire
])
def test_only_a_staging_gateway_receives_the_task_end_and_only_beside_the_body(tmp_path, staging, recovering,
                                                                               bound, expected):
    from ouroboros.delegate_pending import submit_start

    gateway = _Gateway(staging)
    body = {"access": "readonly", "prompt": "p", "maxSeconds": 1800}
    submit_start(SimpleNamespace(task_id="t-bound"), tmp_path, gateway, "inv-1", body, recovering=recovering,
                 evidence=None, held=None, linked={}, workspace="", bound_at=bound)
    assert gateway.calls == [("inv-1", body, expected)]


def test_a_resumed_delegation_keeps_the_same_remote_end_before_and_after_suspend(wall, monkeypatch, tmp_path):
    from ouroboros import claudexor_credit_dispatch
    from ouroboros.delegate_pending import submit_start
    from ouroboros.delegate_start_claims import bounded_max_seconds, freeze_start_cap

    monkeypatch.setattr(claudexor_credit_dispatch, "add_session_approval", lambda *_args, **_kw: None)
    with _resumed_frame(wall, monkeypatch, tmp_path) as (ctx, mono):
        mono.now += 120
        wall.now += 240  # 300 s from T on the wall, only 180 s on the restored frame, including 120 s asleep
        initial = bounded_max_seconds(ctx, None)
        wall.now += 12  # another suspend during preparation, still 1605 s by the engine body's duration clock
        remote, local, body = _Gateway(True), _Gateway(False), {"prompt": "p"}
        seconds, _, end = freeze_start_cap(ctx, remote, body, None, initial)
        assert (seconds, end) == (1605, T + 1785)
        assert bounded_max_seconds(ctx, None).until == initial.until == end
        for gateway in (remote, local):
            submit_start(ctx, tmp_path, gateway, "inv-1", body, recovering=False, evidence=None, held=None,
                         linked={}, workspace="", bound_at=end)
    assert remote.calls == [("inv-1", {"prompt": "p", "maxSeconds": 1605}, {"bound_at": T + 1785})]
    assert local.calls == [("inv-1", remote.calls[0][1], {})]


def test_a_remote_first_review_start_records_its_slot_end_and_not_its_rounded_cap(monkeypatch):
    """A slot of 1800.2 s whose start comes 12 s in: its wire cap rounds up to 1789 s, which counted from the
    later POST would outlive the slot. The START row records the slot's own end. A local engine and a send with
    no fresh window record none."""
    from ouroboros import deadline_utils
    from ouroboros.review_session_preparation import first_start_slot, fresh_review_seconds, review_first_start_window

    now = datetime.fromtimestamp(T, tz=timezone.utc)
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: now)
    with review_first_start_window(1800.2, 100.0, lambda: 112.0):
        assert fresh_review_seconds() == 1789
        assert first_start_slot(_Gateway(True)) == {"generation_end_at": (now + timedelta(seconds=1788.2)).isoformat()}
        assert first_start_slot(_Gateway(False)) == {}
    assert first_start_slot(_Gateway(True)) == {}


def test_a_lawful_huge_execution_budget_records_no_end_of_its_own_on_a_remote_first_start(monkeypatch):
    """An execution budget of 1e308 s is lawful and ends past the calendar's last date: projecting it onto the START
    row overflowed before the START. The row records no end of its own, the wire cap is the engine's maximum, and a
    nearer calendar ceiling is still recorded."""
    from ouroboros import deadline_utils
    from ouroboros.deadline_utils import bounded_seconds
    from ouroboros.review_execution import _CLAUDEXOR_MAX_SECONDS
    from ouroboros.review_session_preparation import first_start_slot, fresh_review_seconds, review_first_start_window

    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(T, tz=timezone.utc))
    with review_first_start_window(1e308, 100.0, lambda: 112.0):
        assert first_start_slot(_Gateway(True)) == {}
        seconds = fresh_review_seconds()  # the window's exact whole seconds, before the wire's clamp
        assert seconds > 10 ** 307
        assert bounded_seconds(seconds, default=1, maximum=_CLAUDEXOR_MAX_SECONDS) == _CLAUDEXOR_MAX_SECONDS
    with review_first_start_window(1e308, 100.0, lambda: 112.0, closes_at=T + 600.0):
        assert first_start_slot(_Gateway(True)) == {"generation_end_at": _at(T + 600)}


@pytest.mark.parametrize("window", [900.0, None], ids=["duration-present", "duration-lost"])
def test_a_remote_first_start_whose_end_has_come_refuses_before_its_start_row(monkeypatch, window):
    """The window still has 840 s by its own clock, but the end it opened with (the task's, T+100) came while the Mac
    slept. Recording it would hand the engine an end already past: the START refuses before its row, its paid stamp
    or any POST, as the engine would refuse that end. The absolute end suffices if the duration was lost.
    A local engine keeps its own clock."""
    from ouroboros import deadline_utils
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.review_session_preparation import first_start_slot, review_first_start_window

    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(T + 130, tz=timezone.utc))
    remote = _Gateway(True)
    with review_first_start_window(window, 100.0, lambda: 160.0, closes_at=T + 100.0):
        with pytest.raises(ReviewRouteUnavailable) as refused:
            first_start_slot(remote)
        assert first_start_slot(_Gateway(False)) == {}
    assert refused.value.code == "deadline_exhausted" and remote.calls == []


def _frame(window):
    """A task frame with no recorded start: its window counts from the wall reading its review window opens with."""
    return SimpleNamespace(execution_window_remaining=lambda: window)


@pytest.mark.parametrize("wait,lifetime,deadline_in,closes", [
    pytest.param(_frame(900.0), 7200, 1800, T + 900, id="task-frame"),
    pytest.param(SimpleNamespace(author_frame=_frame(600.0), execution_window_remaining=lambda: None), 300, None,
                 T + 600, id="operation-reads-its-author"),
    pytest.param(SimpleNamespace(author_frame=_frame(None), execution_window_remaining=lambda: None), 300, 1800,
                 T + 1680, id="unbounded-author-adds-no-end"),
    pytest.param(None, None, None, None, id="no-end"),
])
def test_a_review_window_opens_with_its_tasks_wall_end(wall, monkeypatch, wait, lifetime, deadline_in, closes):
    """The end a review window opens with: the calendar deadline less the 120 s reserve and the end of the task's
    execution window, both on the wall clock, read once. Inside a review operation the window is its author's
    (``author_frame``): the operation's own wait has no execution clock, so its fallback lifetime (300 s here) is
    never the task's, and an unbounded author adds no end."""
    from ouroboros import config, model_wait
    from ouroboros.review_session_preparation import first_start_closes_at

    monkeypatch.setattr(model_wait, "current_model_wait", lambda: wait)
    monkeypatch.setattr(config, "get_task_abs_ceiling_sec", lambda: lifetime)
    calendar = {"deadline_at": "" if deadline_in is None else _at(T + deadline_in), "reserve_sec": 120.0}
    assert first_start_closes_at(calendar) == (None if closes is None else pytest.approx(closes, abs=1e-6))


@pytest.mark.parametrize("built,operation", [
    pytest.param(0.0, False, id="task-frame"),
    pytest.param(50.0, False, id="continuation-built-after-its-original-start"),
    pytest.param(0.0, True, id="read-through-its-review-operation"),
])
def test_a_review_window_ends_with_its_task_when_the_mac_slept_before_it_opened(monkeypatch, tmp_path, built,
                                                                                 operation):
    """The task counts from T, the start it recorded (a continuation's is the supervisor's own ``started_at``); it
    carried in 15 s of execution and recorded a 20 s pause, under a 900 s ceiling. Before its review window opens, the
    wall clock runs 90 s while its monotonic clock runs 60: the Mac slept 30 s. The supervisor counts the sleep as
    execution and ends the task at T + 900 - 15 + 20 = T+905. The window's remainder counted from the later wall reading
    would end at T+935, 30 s after the task. A continuation whose worker built its frame 50 s after T restores T as its
    origin and ends at the same instant. Inside a review operation, whose own wait has no execution clock, a new send
    reads the author's window and the START the author's end."""
    from ouroboros import config, deadline_utils, model_wait
    from ouroboros.review_operation import ReviewOperation
    from ouroboros.review_session_preparation import first_start_closes_at, fresh_send_window

    clock = SimpleNamespace(wall=T + built, mono=5000.0)
    monkeypatch.setattr(model_wait, "time", SimpleNamespace(time=lambda: clock.wall, monotonic=lambda: clock.mono))
    monkeypatch.setattr(deadline_utils, "time", SimpleNamespace(monotonic=lambda: clock.mono))
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(clock.wall, tz=timezone.utc))
    monkeypatch.setattr(config, "get_task_abs_ceiling_sec", lambda: None)
    task = {"id": "t-asleep", "_attempt": 1, "execution_timeout_sec": 900, "_execution_consumed_sec": 15,
            "_budget_pause_resume": {"started_at": T, "paused_duration_sec": 20}}
    calendar = {"deadline_at": "", "reserve_sec": 120.0}
    with model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None,
                                          worker_slot_held=False) as frame:
        frame.tool_context = SimpleNamespace(task_metadata={}, task_started_at=T)  # as the worker binds its task
        if built:
            frame.restore_continuation({}, started_at=T, budget_paused_sec=20)
        clock.wall, clock.mono = clock.wall + 90.0, clock.mono + 60.0
        left = frame.execution_window_remaining()
        assert left == pytest.approx(900 - (15 + built + 60 - 20))
        assert clock.wall + left == pytest.approx(T + 935.0, abs=1e-6)  # the remainder from the later wall reading
        if operation:
            review = ReviewOperation(parent=frame, request=SimpleNamespace(surface="plan_review"),
                                     task_id="t-asleep", result_root=tmp_path)
            with model_wait.operation_wait_scope(review.wait):
                assert review.wait.execution_window_remaining() is None  # owner-controlled: no clock of its own
                assert fresh_send_window(SimpleNamespace(engine="vps"), None) == pytest.approx(left)
                closes = first_start_closes_at(calendar)
        else:
            closes = first_start_closes_at(calendar)
    assert closes == pytest.approx(T + 905.0, abs=1e-6)


def test_a_review_wire_names_its_recorded_end_only_on_a_remote_first_send():
    from ouroboros.review_execution import _submit_review_wire

    end = _at(T + 1788.2)
    remote, local = _Gateway(True), _Gateway(False)
    request = {"prompt": "p", "maxSeconds": 1789}
    for replay in (False, True):
        _submit_review_wire(remote, None, request, "seat-1", replay, None, {}, start={"generation_end_at": end})
    _submit_review_wire(remote, None, request, "seat-2", False, None, {})  # an older START row: no recorded end
    _submit_review_wire(local, None, request, "seat-3", False, None, {}, start={"generation_end_at": end})
    assert [options for _key, _body, options in remote.calls] == [
        {"bound_at": parse_deadline_ts(end).timestamp()}, {"recovering": True}, {}]
    assert all(body == request for _key, body, _options in remote.calls)
    assert local.calls == [("seat-3", request, {})]


def test_a_continuation_window_keeps_the_slot_end_the_remote_start_recorded(tmp_path, monkeypatch):
    """The receipt came 30 s into the slot: the receipt plus its whole-second cap would end 29.8 s late. A
    stricter cap still wins, and a seat with no recorded end (a local engine, an older row) keeps the receipt
    plus its cap."""
    from ouroboros import delegate_custody
    from ouroboros.review_continuation import _window_end

    opened = datetime.fromtimestamp(T, tz=timezone.utc)
    receipt, timing = opened + timedelta(seconds=30), {"cap": 1800}
    monkeypatch.setattr(delegate_custody, "run_timing",
                        lambda _drive, _run, *, window=False: (receipt.isoformat(), timing["cap"]))
    slot_end = (opened + timedelta(seconds=1800.2)).isoformat()
    assert _window_end(tmp_path, {"run_id": "run-1", "generation_end_at": slot_end}) == slot_end
    assert _window_end(tmp_path, {"run_id": "run-1"}) == (receipt + timedelta(seconds=1800)).isoformat()
    timing["cap"] = 604800  # the engine's schema maximum
    month = (opened + timedelta(days=30)).isoformat()
    assert _window_end(tmp_path, {"run_id": "run-1", "generation_end_at": month}) == (
        receipt + timedelta(days=7)).isoformat()


@pytest.mark.parametrize("remote", [False, True], ids=["owned", "remote"])
def test_a_continuation_window_under_a_huge_execution_budget_closes_only_at_a_nearer_end(wall, monkeypatch, tmp_path, remote):
    """A continuation reads its task's window at the choice and again before its START; a budget of 1e308 s overflowed
    both reads. That window ends past any date and closes nothing of its own: the recorded original end or the owner
    deadline less the finalization reserve closes it, and with neither there is no window."""
    from ouroboros import model_wait
    from ouroboros.review_continuation import _window_closes

    monkeypatch.setenv("OUROBOROS_FINALIZATION_GRACE_SEC", "120")
    task = {"id": "t-huge", "_attempt": 1, "execution_timeout_sec": 1e308}
    with model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None, worker_slot_held=False):
        assert _window_closes(SimpleNamespace(task_metadata={}), "", remote=remote) is None
        assert _window_closes(SimpleNamespace(task_metadata={}), _at(T + 1800), remote=remote) == datetime.fromtimestamp(
            T + 1800, tz=timezone.utc)
        assert _window_closes(SimpleNamespace(task_metadata={"deadline_at": _at(T + 900)}), "", remote=remote) == (
            datetime.fromtimestamp(T + 780, tz=timezone.utc))


@pytest.mark.parametrize("remote,first_sleep,last_sleep,end,cap", [
    pytest.param(True, 120, 30, 1785, 1455, id="remote-keeps-task-wall-end"),
    pytest.param(True, 1500, 150, None, None, id="remote-ended-during-preparation"),
    pytest.param(False, 120, 30, 1905, 1575, id="owned-keeps-duration"),
])
def test_a_review_successor_uses_its_predecessors_route_before_recording_its_start(
        wall, monkeypatch, tmp_path, remote, first_sleep, last_sleep, end, cap):
    """An explicit continuation's first START takes the remote predecessor's earlier bound, refuses expiry
    before opening its gateway, and carries the instant beside the wire. Owned and already recorded STARTs
    keep their existing behavior."""
    from ouroboros import delegate_custody, delegate_custody_current, observability, review_continuation
    from ouroboros.delegate_invocation import HANDOFF_UNSENT
    from ouroboros.review_execution import _submit_review_wire

    gateway, opened = _Gateway(remote), []
    gateway.store_identity, gateway.close, gateway.operations = "store", lambda: None, lambda: []
    predecessor = {"engine_ref": {"kind": "remote", "connection": "vps"}} if remote else {}
    starts = {"old": predecessor}
    decision = {"invocation_id": "new", "origin_invocation_id": "old", "continues_run": "run-old",
                "operation_id": "new-op", "surface": "change", "request_ref": "body"}

    def record_start(_root, **row):
        starts[row["invocation_id"]] = row
        return True

    monkeypatch.setattr(delegate_custody, "invocation_record", lambda _root, token: starts.get(token))
    monkeypatch.setattr(delegate_custody, "record_start_requested", record_start)
    monkeypatch.setattr(delegate_custody_current, "run", lambda *_: SimpleNamespace(daemon_store_id="store"))
    monkeypatch.setattr(domain, "run_gateway", lambda source, _default: opened.append(source) or gateway)
    monkeypatch.setattr(observability, "read_blob_ref", lambda *_args, **_kw: {"prompt": "Continue.", "maxSeconds": 1800})

    with _resumed_frame(wall, monkeypatch, tmp_path) as (ctx, mono):
        mono.now += 120
        wall.now += 120 + first_sleep
        closes = review_continuation._window_closes(ctx, "")  # the projection has not yet read the predecessor's route
        wall.now += last_sleep
        written = review_continuation._start_requested(tmp_path, "t-bound", "seat", decision, {}, closes, ctx)
        if end is None:
            assert written is None and set(starts) == {"old"} and not opened
            return
        assert written is True and opened == [predecessor]
        start = starts["new"]
        assert (start["handoff"], start["generation_end_at"], start["max_seconds"]) == (HANDOFF_UNSENT, _at(T + end), cap)
        assert review_continuation._start_requested(tmp_path, "t-bound", "seat", decision, {}, closes, ctx) is False
    _submit_review_wire(gateway, None, start["request"], "new", False, None, {}, start=start)
    assert gateway.calls == [("new", {"prompt": "Continue.", "maxSeconds": cap}, {"bound_at": T + end} if remote else {})]


@pytest.mark.parametrize("asked,held,life,kept,recorded,window", [
    (None, 1800, None, 1800, 1680, 1680),  # review_change(subject=system) names no deadline; its task's context does
    (1800, 1800, None, 1800, 1680, 1680),  # the deep_self_review task names its own deadline as well
    (1200, 1800, None, 1200, 1080, 1080),  # an earlier explicit deadline is kept
    (3600, 1800, None, 1800, 1680, 1680),  # a later one never widens the task's
    (None, 1800, 900, 1800, 900, 900),     # an earlier execution window keeps the end it opened with
    (None, 1800, 80, 1800, None, 80),      # that end came while the Mac slept: no START, though 20 s are left
    (None, None, None, None, None, None),  # no deadline and no lifetime: still no window
], ids=["tool-call", "review-task", "earlier-explicit", "later-explicit", "earlier-execution", "execution-ended-asleep",
        "unbounded"])
def test_a_slow_check_spends_the_system_reviews_window_whoever_calls_it(
    wall, monkeypatch, tmp_path, provider_catalog_offline, asked, held, life, kept, recorded, window,
):
    """``/review`` keeps its task's deadline less the 120 s finalization reserve. Freezing its checking source then
    takes 60 s by the monotonic clock while the calendar runs 90 s (the Mac slept). The wire's cap and the session's
    end are what the monotonic clock leaves of the window; the remote START row records the deadline less the
    reserve, where the later calendar reading plus that remainder would end 30 s into the reserve. An earlier
    execution window ends where it did as the window opened: the supervisor counts the 30 s the Mac slept, which the
    remainder would add again past the task's end. When that end came during the sleep, the START refuses before its
    row, though the window's own clock has 20 s left. Anchored after the check, the window would get the check's 60 s
    back; a tool call that names no deadline would have none."""
    from ouroboros import config, deep_self_review, model_wait, review_checking, review_execution, review_native_episode
    from ouroboros.review_session_preparation import first_start_slot, fresh_review_seconds
    from ouroboros.reviewer_slot_config import ConfiguredReviewerSlot
    from ouroboros.tools import review_change

    reserve, seen, mono = 120.0, {}, SimpleNamespace(now=0.0)

    class Reviewed(Exception):
        """The review ran; the record written after it is not this test's subject."""

    class RemoteSeat:
        """The session executor at its one transport seam: the two reads a remote first start makes."""

        def __init__(self, assignment, *, llm=None):
            self.assignment = assignment

        def prompt_payload(self):
            return {}

        def failure_custody(self):
            return {}

        def execute(self):
            try:
                seen.update(slot=first_start_slot(_Gateway(True)))
            except review_execution.ReviewRouteUnavailable as refused:
                seen.update(refused=refused.code)
                raise
            seen.update(cap=fresh_review_seconds(), end=self._logical_deadline_monotonic)
            return review_execution.ReviewAttemptResult(message={"content": "Report."},
                                                        usage={"resolved_model": "gpt-5.6-sol"}, raw_text="Report.")

    def slow_check(*_args, **_kwargs):
        mono.now += 60.0
        wall.now += 90.0  # the calendar runs on while the monotonic clock stands
        return {}

    real_review = deep_self_review.run_deep_self_review

    def reviewed(*args, **kwargs):
        seen["deadline_at"] = kwargs["deadline_at"]
        real_review(*args, **kwargs)
        raise Reviewed

    row = ConfiguredReviewerSlot(slot_id="deep_review_slot_1", kind="agent_session", target_id="codex=gpt-5.6-sol",
                                 session_target="codex=gpt-5.6-sol", profile_id="lagoon")
    facts = {"memory": {"inlined": 0, "total": 0, "dispositions": {}}, "bible_chars": 0, "required_sources": [],
             "governance_manifest": {}}
    monkeypatch.delenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", raising=False)
    monkeypatch.setenv("OUROBOROS_FINALIZATION_GRACE_SEC", str(int(reserve)))
    monkeypatch.setattr(config, "get_task_abs_ceiling_sec", lambda: life)
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: None)
    monkeypatch.setattr(deep_self_review, "time", SimpleNamespace(monotonic=lambda: mono.now))
    monkeypatch.setattr(deep_self_review, "_session_route_reason", lambda _row: "")
    monkeypatch.setattr(deep_self_review, "_retrieving_task", lambda *_a, **_kw: ("Review the system.", facts))
    monkeypatch.setattr(deep_self_review, "run_deep_self_review", reviewed)
    monkeypatch.setattr(review_native_episode, "review_native_transcript_bound", lambda *_a, **_kw: 400_000)
    monkeypatch.setattr(review_checking, "wave_checking_source", slow_check)
    monkeypatch.setattr(review_execution, "_review_route_executor", RemoteSeat)
    monkeypatch.setattr(review_change, "system_review_row", lambda _reviewer, _effort: row)
    monkeypatch.setattr(review_change, "_system_repo", lambda _ctx: tmp_path / "repo")
    monkeypatch.setattr(review_change, "ledger_root", lambda _ctx: tmp_path / "data")
    monkeypatch.setattr(review_change, "_system_tree", lambda _system: ("tree", "head"))
    ctx = SimpleNamespace(task_id="t-bound", drive_root=str(tmp_path / "data"), emit_progress_fn=None,
                          task_metadata={} if held is None else {"deadline_at": _at(T + held)})
    with pytest.raises(Reviewed):
        review_change.run_system_review(ctx, llm=object(), deadline_at="" if asked is None else _at(T + asked))
    if kept is None:
        assert seen == {"deadline_at": "", "slot": {}, "cap": None, "end": None}
        return
    assert seen["deadline_at"] == _at(T + kept)
    if recorded is None:  # refused at the START row, before it and any POST
        assert seen == {"deadline_at": _at(T + kept), "refused": "deadline_exhausted"}
        return
    assert seen["slot"] == {"generation_end_at": _at(T + recorded)}
    assert (seen["cap"], seen["end"]) == (window - 60, window)


@pytest.mark.parametrize("inherited,queued,wall_elapsed,slot_timeout,life,cap,end", [
    pytest.param(False, 0, 90, None, None, 1665, 1725, id="request-deadline-wall-ahead"),
    pytest.param(True, 40, 90, None, None, 1625, 1725, id="task-deadline-after-capacity-wait"),
    pytest.param(False, 0, -30, 600, None, 540, 510, id="earlier-slot-end-wall-back"),
    pytest.param(False, 0, 90, None, 900, 840, 900, id="execution-window-wall-ahead"),
    pytest.param(True, 40, 90, None, 900, 840, 900, id="execution-window-after-capacity-wait"),
    pytest.param(True, 40, 90, None, 100, None, None, id="task-ended-before-the-start"),
])
def test_an_ordinary_panel_passes_the_earlier_end_to_the_remote_start(
    wall, monkeypatch, tmp_path, provider_catalog_offline, fake_route, inherited, queued, wall_elapsed, slot_timeout,
    life, cap, end,
):
    """The ordinary panel must keep both clocks through its real session executor, up to the START and gateway.

    Preparation spends 60 slot seconds; when the calendar advances by 90, the old projection gave back 30 s
    of finalization time. Capacity waiting spends task time before the slot opens; a backward calendar step still
    leaves a shorter slot's own end in force. A 900 s execution window ends 900 s after the panel's window opened,
    on the clock the supervisor ends the task by: the slot's remainder would have added the 30 s the Mac slept and,
    once admission re-opened the slot, the 40 s spent waiting for capacity (an end at 930 or 970). A task whose 100 s
    ended while the Mac slept refuses before its START row and posts nothing, though the slot's own clock has 40 s
    left. The gateway is a double, with no SSH or model requests.
    """
    from ouroboros import config, delegate_custody, execution_domain, model_wait
    from ouroboros import review_custody, review_execution, review_substrate
    from ouroboros.review_wave import review_wave_scope
    from tests._review_session_route_shared import FakeLLM, _agent_request, _agent_slot

    reserve, mono, sends = 75, SimpleNamespace(now=100.0), []
    due = _at(T + 1800)
    monkeypatch.delenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", raising=False)
    # Set the test input, not config's getter: a lazy import in the review path
    # can bind a replaced getter permanently in other modules (e.g. task_pacing).
    monkeypatch.setenv("OUROBOROS_FINALIZATION_GRACE_SEC", str(reserve))
    monkeypatch.setattr(config, "get_task_abs_ceiling_sec", lambda: life)
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: None)
    for clock_reader in (model_wait, review_custody, review_execution, review_substrate):
        monkeypatch.setattr(clock_reader, "monotonic_now", lambda _slot=None: mono.now)

    gateway = fake_route()
    monkeypatch.setattr(gateway, "stages_workspace", True, raising=False)
    start, prepare = gateway.start_run, review_execution.prepare_review_session_request

    def remote_seat(record, _root, engine, _custody_root):
        assert record is None and engine == "vps"
        return {}, gateway

    def observe_start(body, *, idempotency_key, before_post, author_check, **options):
        before_post()
        author_check(1.0)  # the permission write also precedes the final author read
        row = delegate_custody.invocation_record(tmp_path, idempotency_key)
        sends.append((dict(body), options, row))
        return start(body, idempotency_key=idempotency_key)

    def slow_prepare(*args, **kwargs):
        mono.now += 60.0
        wall.now += wall_elapsed
        return prepare(*args, **kwargs)

    monkeypatch.setattr(execution_domain, "seat_gateway", remote_seat)
    monkeypatch.setattr(gateway, "start_run", observe_start)
    monkeypatch.setattr(review_execution, "prepare_review_session_request", slow_prepare)
    request = _agent_request(task_id=f"t-panel-clock-{queued}-{wall_elapsed}-{life}", session_root=str(tmp_path),
                             deadline_at="" if inherited else due)
    slot = _agent_slot(timeout_sec=slot_timeout, session_target="fake-review=fake-small:low", effort="low", engine="vps")
    ctx = SimpleNamespace(task_metadata={"deadline_at": due} if inherited else {})
    with review_wave_scope(capacity=1 if queued else None) as wave:
        worker = wave.worker

        @contextmanager
        def delayed_admission(entry):
            with worker(entry) as admitted:
                mono.now += queued
                wall.now += queued
                yield admitted

        monkeypatch.setattr(wave, "worker", delayed_admission)
        [actor] = review_substrate.run_review_request(
            request, slots=[slot], drive_root=tmp_path, usage_ctx=ctx, llm=FakeLLM(),
        ).actors

    if end is None:  # refused before its START row: a typed pre-dispatch refusal, nothing posted
        assert sends == []
        assert (actor["failure_code"], actor["operation_state"]) == ("deadline_exhausted", "not_dispatched"), actor
        assert "review window ended before the start" in actor["error"]
        return
    assert actor["status"] == "ok", actor
    [(body, options, row)] = sends
    assert row["state"] == "pending" and row["generation_end_at"] == _at(T + end)
    assert body["maxSeconds"] == cap and "bound_at" not in body
    assert options == {"bound_at": T + end}


def test_only_named_remote_seats_take_the_additional_author_bound(monkeypatch):
    from ouroboros import model_wait
    from ouroboros.review_session_preparation import fresh_send_window

    monkeypatch.setattr(model_wait, "current_model_wait", lambda: SimpleNamespace(author_frame=_frame(1500)))
    assert fresh_send_window(SimpleNamespace(engine=""), None) is None
    assert fresh_send_window(SimpleNamespace(native_retrieval=True), 3600) == 3600
    assert fresh_send_window(SimpleNamespace(engine="vps"), 3600) == 1500


@pytest.mark.parametrize("queued,slot_timeout,slept,budget,detached,cap,end", [
    pytest.param(0, None, 0, 1800, False, 1440, 1500, id="author-window-at-opening"),
    pytest.param(40, None, 0, 1800, False, 1400, 1500, id="author-window-after-capacity-wait"),
    pytest.param(40, None, 30, 1800, False, 1400, 1500, id="author-window-after-capacity-wait-mac-slept"),
    pytest.param(0, 600, 0, 1800, False, 540, 600, id="earlier-slot-end"),
    pytest.param(40, None, 30, 1800, True, 1370, 1500, id="detached-keeps-absolute-end"),
    pytest.param(40, None, 1500, 1800, True, None, None, id="detached-expired-before-start"),
    pytest.param(40, None, 30, None, True, None, None, id="detached-author-was-unbounded"),
])
def test_a_panel_in_its_own_review_operation_keeps_its_authors_remaining_execution_window(
    wall, monkeypatch, tmp_path, provider_catalog_offline, fake_route, queued, slot_timeout, slept, budget, detached,
    cap, end,
):
    """The counterexample: a task of 1800 s has spent 300 s and names no calendar deadline. Its panel runs in its own
    review operation, whose wait is owner-controlled and has no execution clock, so the window read there fell back to
    the global lifetime, none here: the remote START named no ``maxSeconds`` and no end, and a four-hour silence lease
    would have outlived the task. A new send reads its author's live clock at the slot's opening, or at admission after
    a capacity wait the author spends as well; preparation then takes 60 s. When the Mac sleeps 30 s through it, neither
    clock counts the sleep, but the supervisor's does: the START keeps the author's end as the window opened, where the
    remainder would end 30 s after the task. A shorter slot keeps its own end. If the author hands off to its
    owner-controlled post-task phase during admission, the relative duration disappears; the remote wire and START
    still get the time left to the original end, or refuse before START when that end is spent. An author with no
    original execution bound still gives neither limit. The author's real clock allows a few seconds of test time."""
    from ouroboros import delegate_custody, execution_domain, model_wait
    from ouroboros import review_custody, review_execution, review_operation, review_substrate
    from ouroboros.review_wave import review_wave_scope
    from ouroboros.task_results import write_task_result
    from tests._review_session_route_shared import FakeLLM, _agent_request, _agent_slot

    mono, starts, sends = SimpleNamespace(now=100.0), [], []
    task_id = f"t-panel-author-{queued}-{slot_timeout}-{slept}-{budget}-{detached}"
    write_task_result(tmp_path, task_id, "running", chat_id=7)
    monkeypatch.delenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", raising=False)
    for clock_reader in (model_wait, review_custody, review_execution, review_substrate):
        monkeypatch.setattr(clock_reader, "monotonic_now", lambda _slot=None: mono.now)

    gateway = fake_route()
    monkeypatch.setattr(gateway, "stages_workspace", True, raising=False)
    start, prepare = gateway.start_run, review_execution.prepare_review_session_request
    record_start = delegate_custody.record_start_requested

    def remote_seat(record, _root, engine, _custody_root):
        assert record is None and engine == "vps"
        return {}, gateway

    def observe_start(body, *, idempotency_key, before_post, author_check, **options):
        before_post()
        author_check(1.0)  # the permission write also precedes the final author read
        sends.append((dict(body), options, delegate_custody.invocation_record(tmp_path, idempotency_key)))
        return start(body, idempotency_key=idempotency_key)

    def observe_start_row(root, **fields):
        starts.append(fields["invocation_id"])
        return record_start(root, **fields)

    def slow_prepare(*args, **kwargs):
        mono.now += 60.0
        wall.now += 60.0 + slept  # the calendar runs on while the monotonic clocks stand
        return prepare(*args, **kwargs)

    monkeypatch.setattr(execution_domain, "seat_gateway", remote_seat)
    monkeypatch.setattr(gateway, "start_run", observe_start)
    monkeypatch.setattr(delegate_custody, "record_start_requested", observe_start_row)
    monkeypatch.setattr(review_execution, "prepare_review_session_request", slow_prepare)
    request = _agent_request(task_id=task_id, session_root=str(tmp_path))
    slot = _agent_slot(timeout_sec=slot_timeout, session_target="fake-review=fake-small:low", effort="low", engine="vps")
    task = {"id": task_id, "chat_id": 7, "_attempt": 1, "_execution_consumed_sec": 300}
    if budget is not None:
        task["execution_timeout_sec"] = budget
    with model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None,
                                          worker_slot_held=False) as author:
        with review_wave_scope(capacity=1 if queued else None) as wave:
            worker = wave.worker

            @contextmanager
            def delayed_admission(entry):
                with worker(entry) as admitted:
                    mono.now += queued
                    wall.now += queued
                    author.started_monotonic -= queued  # the author's own clock spends the wait as well
                    if detached:
                        assert model_wait.current_model_wait().author_frame is author
                        assert (author.execution_window_remaining() is None) == (budget is None)
                        author.owner_control = lambda: None  # the post-task phase no longer has an execution clock
                    yield admitted

            monkeypatch.setattr(wave, "worker", delayed_admission)
            [actor] = review_substrate.run_review_request(
                request, slots=[slot], drive_root=tmp_path, usage_ctx=SimpleNamespace(task_metadata={}), llm=FakeLLM(),
            ).actors
    stop = time.monotonic() + 10.0  # the operation closes once its drain has returned
    while time.monotonic() < stop and any(op.task_id == task_id for op in list(review_operation._LIVE.values())):
        time.sleep(0.01)

    if budget is not None and end is None:
        assert starts == sends == []
        assert (actor["failure_code"], actor["operation_state"]) == ("deadline_exhausted", "not_dispatched"), actor
        return
    assert actor["status"] == "ok", actor
    [(body, options, row)] = sends
    assert row["state"] == "pending"
    if end is None:
        assert "maxSeconds" not in body and not row.get("generation_end_at") and options == {}
        return
    assert parse_deadline_ts(row["generation_end_at"]).timestamp() == pytest.approx(T + end, abs=5)
    assert cap - 5 <= body["maxSeconds"] <= cap and "bound_at" not in body
    assert set(options) == {"bound_at"} and options["bound_at"] == pytest.approx(T + end, abs=5)


@pytest.mark.parametrize("budget,left", [pytest.param(1800, 1460, id="bounded-task"),
                                         pytest.param(None, None, id="unbounded-task")])
def test_a_background_install_review_frame_keeps_its_authors_spent_execution_time(monkeypatch, tmp_path, budget, left):
    """An install or update returns before its review runs: the review thread gets a frozen copy of the author's frame
    (``skill_source_install.start_review``). The copy starts a fresh execution clock and drops the spent-time carrier,
    so a task of 1800 s that had used 340 s handed its review the whole 1800 s again. The spent time now rides the
    copy's fresh origin (``_execution_consumed_sec``), and the copy keeps that origin's place on the wall clock
    (``started_wall``). Since the author's recorded start its clock has run 40 s and the wall clock 70 s: the Mac
    slept 30 s. The review's window still ends where its author's does; its remainder counted from the review's own
    wall reading would end 30 s later. An unbounded author hands on no window, no carrier and no end. The review's
    own operation reads its window through this frame at each new send."""
    from ouroboros import config, deadline_utils, model_wait, skill_review_runner
    from ouroboros.deadline_utils import execution_window_bounds
    from ouroboros.skill_source_install import start_review

    seen = []

    def lifecycle(review_ctx, _name, **_kwargs):
        frame, opened = model_wait.current_model_wait(), time.time()
        seen.append(SimpleNamespace(frame=frame, carried=review_ctx.model_wait_context, opened=opened,
                                    remaining=frame.execution_window_remaining(),
                                    window=deadline_utils.task_execution_window_sec(),
                                    end=execution_window_bounds(frame, opened)[1],
                                    author_end=execution_window_bounds(author, opened)[1]))
        return {}

    monkeypatch.setattr(config, "get_task_abs_ceiling_sec", lambda: None)
    monkeypatch.setattr(skill_review_runner, "run_skill_review_lifecycle_blocking", lifecycle)
    task = {"id": "t-install", "_attempt": 1, "_execution_consumed_sec": 300,
            **({} if budget is None else {"execution_timeout_sec": budget})}
    ctx = SimpleNamespace(task_id="t-install", task_metadata={}, messages=[])
    with model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None,
                                          worker_slot_held=False) as author:
        author.started_monotonic -= 40.0  # the install call has run 40 s on the author's clock
        author.tool_context = ctx  # as the worker binds its task, with the start it recorded:
        ctx.task_started_at = time.time() - 70.0  # 70 s ago on the wall clock, the Mac asleep for 30 s of them
        review = start_review(tmp_path, "weather", ctx=ctx, panel=object(), digest="sha256:d", expected_update={})
        review.join(30)
    assert not review.is_alive()
    [got] = seen
    assert got.frame is got.carried and got.frame is not author and got.frame.author_detached
    if left is None:
        assert got.remaining is None and got.window is None and "_execution_consumed_sec" not in got.frame.task
        assert got.end is None and got.author_end is None
    else:
        assert got.remaining == pytest.approx(left, abs=5) and got.window == pytest.approx(got.remaining, abs=1)
        assert got.frame.task["_execution_consumed_sec"] == pytest.approx(340, abs=5)
        assert got.end == pytest.approx(got.author_end, abs=1)  # the author's end, read at the same instant
        assert got.end == pytest.approx(got.opened + got.remaining - 30.0, abs=1)  # the 30 s asleep stay spent


# --------------------------------------------------------------------------- on the remote engine stand


@pytest.fixture
def stand(host, tmp_path, monkeypatch):
    """The stand with no Panic and the counterexample's one-hour silence period: that period never ends a session
    before its task does here, so the deadline the engine gets is the task's end."""
    from ouroboros import config, remote_engines, remote_session_policy
    from tests._remote_engine_stand import PRINCIPAL, STORE
    from tests._shared import saved_settings

    monkeypatch.setattr(deadline, "_panicked", lambda root=None: False)
    monkeypatch.setattr(deadline, "RECHECK_SEC", 0.0)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    trust = {"store": STORE, "principal": PRINCIPAL}
    subject = {**trust, **{key: host.rows[0][key] for key in ("ssh_host", "engine_home")}}
    saved_settings(monkeypatch, tmp_path, **{
        remote_engines.ENGINE_CONNECTIONS_KEY: json.dumps(host.rows),
        remote_engines.TRUST_KEY: json.dumps({"vps": trust}),
        remote_session_policy.SILENT_PERIODS_KEY: json.dumps({"vps": {"period_sec": 3600, "subject": subject}}),
    })
    return host


def _admitted_late(monkeypatch, delay):
    """Admission held the start ``delay`` seconds after its end was measured: the permission is first written on
    that later clock (``start_deadline``'s own ``now``). Returns the keyword arguments of each call."""
    real, seen = deadline.start_deadline, []

    def late(gateway, request, invocation_id, **kwargs):
        kwargs.setdefault("now", time.time() + delay)
        seen.append(dict(kwargs))
        return real(gateway, request, invocation_id, **kwargs)

    monkeypatch.setattr(deadline, "start_deadline", late)
    return seen


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _start(tmp_path, key, *, bound_at=None, **extra):
    copy = tmp_path / "local" / "copy"
    copy.mkdir(parents=True)
    _git(copy.parent, "init", "-q", str(copy))
    (copy / "a.txt").write_text("alpha\n")
    _git(copy, "add", "-A")
    _git(copy, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base")
    gateway = domain.native_gateway(engine="vps")
    try:
        return gateway.start_run({"prompt": "p", "instructions": "i", "harnesses": ["codex"],
                                  "scope": {"kind": "project", "root": str(copy)}, **extra},
                                 idempotency_key=key, **({} if bound_at is None else {"bound_at": bound_at}))
    finally:
        gateway.close()


def _posts(host):
    return [call for call in host.state["calls"] if call["path"] == "/v2/runs" and call["method"] == "POST"]


def test_an_admission_delay_never_moves_a_remote_session_past_its_task_end(stand, tmp_path, monkeypatch):
    """The counterexample: 1800.2 s were left when the cap was frozen at 1800 s, then admission held the start
    12 s. Counted from the permission the session would end 11.8 s past the task's end. Named beside the body,
    that end bounds the permission, the engine's deadline and every renewal, and the body keeps its duration."""
    seen = _admitted_late(monkeypatch, 12.0)
    hard_stop = time.time() + 1800.2
    handle = _start(tmp_path, "inv-bound", bound_at=hard_stop, maxSeconds=1800)
    [call] = seen
    assert call["bound_at"] == hard_stop and call["now"] + 1800 > hard_stop
    record = deadline.read("inv-bound")
    assert record["run_id"] == handle["runId"] and record["period_sec"] == 3600
    assert record["bound_at"] == hard_stop and record["requested_local"] == hard_stop
    [post] = _posts(stand)
    body = post["body"]
    assert body["maxSeconds"] == 1800 and not [key for key in body if key == "bound_at" or key.startswith("_")]
    assert hard_stop - 30 < deadline._epoch(body["deadline"]["at"]) <= hard_stop - 5  # the stand's stop grace
    assert deadline.earliest(record, hard_stop - 60.0) == hard_stop  # no renewal outgrows it


def test_a_start_with_no_earlier_end_counts_its_duration_from_its_permission(stand, tmp_path, monkeypatch):
    seen = _admitted_late(monkeypatch, 12.0)
    _start(tmp_path, "inv-duration", maxSeconds=1800)
    [call] = seen
    assert call["bound_at"] is None and deadline.read("inv-duration")["bound_at"] == call["now"] + 1800


def test_a_task_end_spent_while_admission_waited_refuses_before_anything_is_staged(stand, tmp_path, monkeypatch):
    """Ten seconds were left when the end was measured and admission took twelve. The asked duration alone would
    still start a run ending 12 s late; the task's end refuses it unsent, and no permission stays open."""
    _admitted_late(monkeypatch, 12.0)
    with pytest.raises(ClaudexorUnavailable) as refused:
        _start(tmp_path, "inv-spent", bound_at=time.time() + 10.0, maxSeconds=10)
    assert refused.value.code == "remote_deadline_already_reached" and refused.value.unsent
    assert not _posts(stand) and deadline.read("inv-spent") is None
    assert not (stand.remote_root / "inv-spent").exists()
