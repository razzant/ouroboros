"""A recorded continuation nothing sent yet is repaired as that same choice, within its recorded window.

After the one canonical choice, everything else is a projection. A failure there (here the owner's
real Pause refusing the successor's START at launch admission) answers ``decided_unsent`` naming the
recorded choice, and the repeat sends that operation under its recorded token. A START takes what
remains of the RECORDED window and goes out only from the call that wrote it and carried it into its
roster row: a choice no row carried settles unsent past that window (no collection grace sends it),
a START some earlier call wrote but never carried is retired and offered again (a new choice starts
it within what remains, never on its stale bytes), and settling unsent and carrying meet on that row,
so two callers straddling the window end never leave an unsent seat with a sent run. An UNKNOWN send,
whose row carried it, replays its exact key and bytes. An identical reissue of the round, the result delivery's collection and a
commit's explicit collection reach the recorded choice before any cached roster, so none of
them mints a competing wave. The engine and the API seat's model are scripted. The original request
can simulate preparation on its slot clock; continuation time moves via ``deadline_utils.utc_now``.
"""
from __future__ import annotations

import json
import math
import time
from datetime import timedelta

import pytest

from ouroboros import delegate_custody, review_continuation
from ouroboros.deadline_utils import parse_deadline_ts
from ouroboros.observability import read_blob_ref
from ouroboros.review_ledger import ledger_root, load_record
from ouroboros.review_state import load_state
from tests._review_session_route_shared import _owned_gateway_uses_each_test_transport  # noqa: F401
from tests._review_session_route_shared import elapse_during_review_preparation
# Import before fake_route can replace the gateway class captured by ClaimEngine's transport.
from tests._claim_engine_shared import BASE, ClaimEngine
from tests.test_receptive_commit_review import TASK, _git
from tests.test_review_explicit_continuation import INDEX_REVIEW, _call, _commit_call, _seat, _wave
from tests.test_review_explicit_continuation import author as _author, fake_route as _fake_route
from tests.test_review_explicit_continuation import stopped_wave as _stopped_wave

author, fake_route, stopped_wave = _author, _fake_route, _stopped_wave  # fixtures by name


def _entered_at(monkeypatch):
    """When the executor receives each invocation, after its host timeout was computed."""
    from ouroboros import review_execution

    entered, run = {}, review_execution.run_delegated_review_session
    monkeypatch.setattr(review_execution, "run_delegated_review_session", lambda *, invocation, **kw: (
        entered.setdefault(invocation.operation_id, time.monotonic()), run(invocation=invocation, **kw))[1])
    return entered


def _timed_wave(a, monkeypatch):
    """The original session spends 5.25 s preparing its START in a 600 s window."""
    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")
    with monkeypatch.context() as first_clock:
        elapse_during_review_preparation(first_clock, 5.25, slot_id="second")
        first = _wave(a)
    [(body, _key)] = a.engine.posts
    assert body["maxSeconds"] == 595, body  # ceil(600 - 5.25)
    return first


def _choice(first):
    return [{"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}]


def _recorded_then_crashed(a, monkeypatch, first):
    """The choice lands in the ledger; the process ends before its START (a failure after the choice)."""
    real = review_continuation._start_requested
    monkeypatch.setattr(review_continuation, "_start_requested", lambda *a_, **k: (_ for _ in ()).throw(
        OSError("process ended after the choice")))
    unsent = _call(a, review_reference=first["review_reference"], continue_seats=_choice(first))
    monkeypatch.setattr(review_continuation, "_start_requested", real)
    decision = _seat(a, first["record_id"])["continuations"][0]
    assert unsent["status"] == "decided_unsent" and unsent["recorded"][0]["operation_id"] == decision["operation_id"]
    assert delegate_custody.invocation_record(a.data, decision["invocation_id"]) is None and len(a.engine.posts) == 1
    return decision


def test_an_owner_pause_refusing_the_successor_start_leaves_the_choice_recorded_and_its_repeat_sends_it(
        stopped_wave, monkeypatch):
    from ouroboros import owner_pause

    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    reference, record_id = first["review_reference"], first["record_id"]
    real = review_continuation._record_choice

    def paused_after_choice(*args):  # the owner's Pause lands between the recorded choice and its START
        recorded = real(*args)
        owner_pause.install_fence(a.data, TASK, request_id="pause-after-choice")
        return recorded
    monkeypatch.setattr(review_continuation, "_record_choice", paused_after_choice)
    try:
        unsent = _call(a, review_reference=reference, continue_seats=_choice(first))
    finally:
        monkeypatch.setattr(review_continuation, "_record_choice", real)
        owner_pause.release_fence(a.data, TASK, reason="owner_resume")
    decision = _seat(a, record_id)["continuations"][0]
    assert unsent["status"] == "decided_unsent", unsent
    assert unsent["recorded"] == [{"seat_id": "second", "operation_id": decision["operation_id"],
                                   "continues": _choice(first)[0]["operation_id"]}]
    assert "nothing was sent" in unsent["consequence"] and "Nothing was decided" not in unsent["consequence"]
    assert delegate_custody.invocation_record(a.data, decision["invocation_id"]) is None and len(a.engine.posts) == 1

    sent = _call(a, review_reference=reference, continue_seats=_choice(first))  # the same call, after Resume
    assert sent["state"] == "settled" and sent["continuation"]["continued"][0]["rejoined"] is True, sent
    (_original, _k), (body, key) = a.engine.posts
    recorded = read_blob_ref(a.data, decision["request_ref"], expected_kind="json")
    assert key == decision["invocation_id"] and body["continueFrom"] == "run-1"
    assert {k: v for k, v in body.items() if k != "maxSeconds"} == {k: v for k, v in recorded.items() if k != "maxSeconds"}
    assert body["maxSeconds"] <= recorded["maxSeconds"]
    seat = _seat(a, record_id)
    assert len(seat["continuations"]) == 1 and seat["status"] == "responded"  # one choice, decided once


def test_a_recorded_choice_delayed_past_its_original_window_is_never_sent(stopped_wave, monkeypatch):
    from ouroboros import deadline_utils

    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    reference, record_id = first["review_reference"], first["record_id"]
    decision = _recorded_then_crashed(a, monkeypatch, first)
    assert decision["window_end"], "the stopped run's original window is recorded with the choice"
    later = parse_deadline_ts(decision["window_end"]) + timedelta(seconds=5)
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: later)  # the original window ended meanwhile
    collected = _call(a, review_reference=reference)  # a plain collection: the repair, under its settlement grace
    seat = _seat(a, record_id)
    assert collected["state"] == "settled" and collected["continuation"]["window_spent"] == ["second"], collected
    assert (seat["status"], seat["operation_state"], seat["failure_code"]) == (
        "not_dispatched", "not_dispatched", review_continuation.WINDOW_SPENT)
    assert delegate_custody.invocation_record(a.data, decision["invocation_id"]) is None and len(a.engine.posts) == 1
    assert review_continuation.continuable_seats(load_record(ledger_root(a.ctx), record_id)) == []  # offered no more
    again = _call(a, review_reference=reference, continue_seats=_choice(first))  # the same choice: nothing to send
    assert again["continuation"]["continued"][0]["window_spent"] is True and len(a.engine.posts) == 1


def test_a_recorded_choice_sent_later_gets_only_what_remains_of_its_window(stopped_wave, monkeypatch):
    from ouroboros import deadline_utils

    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    decision = _recorded_then_crashed(a, monkeypatch, first)
    recorded = read_blob_ref(a.data, decision["request_ref"], expected_kind="json")
    end = parse_deadline_ts(decision["window_end"])
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: end - timedelta(seconds=30))
    assert recorded["maxSeconds"] > 30, recorded  # the choice was recorded with more time than now remains
    collected = _call(a, review_reference=first["review_reference"])
    assert collected["state"] == "settled" and collected["continuation"]["repaired"] == ["second"], collected
    (_original, _k), (body, key) = a.engine.posts
    assert key == decision["invocation_id"] and body["maxSeconds"] <= 30  # never more than the window has left
    assert delegate_custody.invocation_record(a.data, key)["request"]["maxSeconds"] == body["maxSeconds"]


def test_the_status_read_recipe_sends_no_recorded_unsent_choice_and_the_bare_reference_still_repairs_it(
        stopped_wave, monkeypatch):
    """#3418 R5: review_status offers its $0 read (``wave_reader``) with these exact arguments; over a recorded choice
    the process never sent they send, repair and decide nothing. A read contradicted by another argument is refused
    before any effect. The bare reference keeps its recovery: it sends the recorded choice under its own token."""
    from ouroboros.review_status_projection import _wave_reader
    from ouroboros.tools.review_change import _handle_review_change

    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    reference, record_id = first["review_reference"], first["record_id"]
    decision = _recorded_then_crashed(a, monkeypatch, first)
    reader = _wave_reader(load_record(ledger_root(a.ctx), record_id))
    assert reader["tool"] == "review_change" and reader["arguments"]["read"] is True, reader
    read = _call(a, **reader["arguments"])
    assert read["record_id"] == record_id and not read.get("continuation"), read
    assert len(a.engine.posts) == 1 and delegate_custody.invocation_record(a.data, decision["invocation_id"]) is None
    assert _seat(a, record_id)["continuations"] == [decision], "the choice stays recorded and unsent"
    for extra in ({"continue_seats": _choice(first)}, {"author_conclusion": {"state": "in_work", "rationale": "x"}},
                  {"subject": "index"}, {"read": "yes"}, {"review_reference": None}):
        refused = _handle_review_change(a.ctx, **{"review_reference": reference, "read": True, **extra})
        assert "TOOL_ARG_ERROR" in refused and "read=true goes with the exact review_reference alone" in refused, refused
    assert len(a.engine.posts) == 1 and _seat(a, record_id)["continuations"] == [decision], "a refusal had no effect"
    collected = _call(a, review_reference=reference)  # the legacy plain collection repairs the authorized choice
    assert collected["continuation"]["repaired"] == ["second"], collected
    (_original, _k), (_body, key) = a.engine.posts
    assert key == decision["invocation_id"]


def _start_recorded_then_crashed(a, monkeypatch, first):
    """The START lands, the process ends before the roster row names the successor: recorded, provably unsent
    (collectors send only what a roster row carries)."""
    real = review_continuation.continued_row
    monkeypatch.setattr(review_continuation, "continued_row", lambda *a_, **k: (_ for _ in ()).throw(
        OSError("process ended after the START, before the roster row")))
    unsent = _call(a, review_reference=first["review_reference"], continue_seats=_choice(first))
    monkeypatch.setattr(review_continuation, "continued_row", real)
    decision = _seat(a, first["record_id"])["continuations"][0]
    start = delegate_custody.invocation_record(a.data, decision["invocation_id"])
    assert unsent["status"] == "decided_unsent" and start and len(a.engine.posts) == 1, unsent
    row = next(row for row in load_state(a.data).attempts[-1].triad_raw_results if row["slot_id"] == "second")
    assert row["operation_id"] == decision["supersedes"]
    return decision, start


@pytest.mark.parametrize("carried,fact,may_close", [
    (False, "absent", True),
    (False, "local_refusal", True),
    (False, "given_up", True),
    (False, "refused", False),
    (False, "turn_sealed", False),
    (True, "absent", False),
    (True, "local_refusal", True),
    (True, "given_up", True),
    (True, "unsent", True),
    (True, "entered", False),
    (True, "task_id", False),
    (True, "slot_id", False),
    (True, "operation_id", False),
])
def test_ended_review_continuation_closes_only_with_local_unsent_proof(tmp_path, carried, fact, may_close):
    """Drive the preview and its locked attempt-row write against the real invocation reducer, not a predicate stub."""
    from ouroboros import delegate_invocation as inv, review_state_custody as state_custody
    from ouroboros.delegate_engine_claims import retire_reserved_start
    from ouroboros.gateways.claudexor_start_claims import RUN, TURN
    from ouroboros.review_state import CommitAttemptRecord, update_state
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.review_change_custody import custody_closed_seats

    decision = {"operation_id": "successor", "supersedes": "original", "invocation_id": "start", "surface": "multi_model_review"}
    now = "2026-12-14T09:00:00Z"
    row = {"slot_id": "seat", "operation_id": "successor" if carried else "original",
           "operation_state": "in_flight" if carried else "settled"}
    if carried:
        row["pending_invocation_id"] = "start"
    attempt = CommitAttemptRecord(now, "candidate", "reviewing", task_id="review-author", attempt=1,
                                  triad_raw_results=[row])
    update_state(tmp_path, lambda state: state.record_attempt(attempt))

    ids = {"task_id": attempt.task_id, "slot_id": "seat", "operation_id": "successor"}
    if fact in ids:
        ids[fact] = "foreign"
    receipt = None
    if fact != "absent":
        write_task_result(tmp_path, ids["task_id"], "running", root_task_id=ids["task_id"])
        event = {**ids, "invocation_id": "start"}
        body = {"prompt": "check", "access": "readonly"}
        if fact == "turn_sealed":
            body["_thread_id"] = "thread"
        assert delegate_custody.record_start_requested(tmp_path, **event, surface=decision["surface"],
            idempotency_key="start", request=body,
            daemon_store_id="fixture-store", handoff=inv.HANDOFF_UNSENT, **({} if fact == "given_up" else {inv.MODE: True}))
        if fact == "given_up":  # by the pass over ended reviews' starts, before this review settled the seat itself
            assert retire_reserved_start(tmp_path, {**event, "source": "review_substrate"})
        if fact in {"entered", "refused", "turn_sealed"}:
            assert delegate_custody.emit(tmp_path, delegate_custody.START_HANDOFF, event)
        if fact in {"refused", "turn_sealed"}:
            turn = fact == "turn_sealed"
            claim = {"claim_id": "sc-" + "1" * 32, "store_id": "fixture-store", "request_digest": "sha256:" + "a" * 64,
                     "operation": TURN if turn else RUN, "thread_id": "thread" if turn else None}
            assert delegate_custody.emit(tmp_path, delegate_custody.ENGINE_CLAIM, {**event, inv.CLAIM: claim})
            receipt = {**claim, "status": fact, "decided_at": now,
                       **({"turn_id": "retained-turn", "sealed_at": now} if turn else {})}
        if fact == "local_refusal" or receipt is not None:
            assert delegate_custody.emit(tmp_path, delegate_custody.START_FAILED, {
                **event, "run_id": "", "definite": True, "reason": fact, **({inv.RECEIPT: receipt} if receipt else {})})
            saved = delegate_custody.invocation_record(tmp_path, "start")
            assert saved["state"] == "failed_definite" and saved.get(inv.RECEIPT) == receipt

    def current_row():
        return load_state(tmp_path).latest_attempt_for(task_id=attempt.task_id, attempt=1).triad_raw_results[0]

    if carried and fact in {"local_refusal", "given_up"}:  # the checkout's own repair says the same of that row
        [seat] = custody_closed_seats(tmp_path, attempt, {})
        assert (seat["operation_state"], seat["status"]) == ("not_dispatched", "not_dispatched")
    before = current_row()
    key = ("seat", decision["operation_id"])
    preview = state_custody.plan_unsent_continuation_rows(tmp_path, tmp_path, attempt, {"seat": decision},
                                                        {"seat"}, {key} if carried else set(), set())
    assert set(preview) == ({key} if may_close else set()) and current_row() == before
    result = state_custody.confirm_unsent_continuation_row(tmp_path, tmp_path, attempt, "seat", decision)
    if may_close:
        after = current_row()
        assert result and after["operation_state"] == "not_dispatched" and after["operation_id"] == key[1]
        assert after["failure_code"] == review_continuation.START_UNSENT and not after.get("pending_invocation_id")
        if fact != "absent":
            assert delegate_custody.invocation_record(tmp_path, "start")["state"] == "failed_definite"
    else:
        assert result is None and current_row() == before
        if receipt is not None:
            assert delegate_custody.invocation_record(tmp_path, "start")[inv.RECEIPT] == receipt


@pytest.mark.parametrize("fact, proof", [("reserved", "unsent"), ("given_up", "unsent"), ("entered", "")])
def test_a_reserved_reader_leaves_its_checkout_free_whether_it_waits_or_was_given_up(tmp_path, fact, proof):
    from ouroboros.delegate_engine_claims import retire_reserved_start
    from ouroboros.delegate_invocation import HANDOFF_UNSENT
    from ouroboros.task_results import write_task_result

    checkout, prior = str(tmp_path / "checkout"), "original"
    operation = review_continuation.successor_operation_id("record", "seat", prior)
    token = delegate_custody.idempotency_key("review_continue_decision", "record", "seat", operation)
    event = {"invocation_id": token, "task_id": "author", "slot_id": "seat", "operation_id": operation}
    write_task_result(tmp_path, "author", "completed", root_task_id="author")
    assert delegate_custody.record_start_requested(
        tmp_path, **event, surface="multi_model_review", idempotency_key=token, daemon_store_id="fixture-store",
        handoff=HANDOFF_UNSENT, request={"prompt": "check", "access": "readonly", "scope": {"kind": "project", "root": checkout}})
    if fact == "given_up":
        assert retire_reserved_start(tmp_path, event)
    elif fact == "entered":
        assert delegate_custody.emit(tmp_path, delegate_custody.START_HANDOFF, event)
    seat = {"seat_id": "seat", "operation_id": operation, "status": "pending", "operation_state": "in_flight",
            "superseded_operation_ids": [prior], "continuations": [{
                "operation_id": operation, "supersedes": prior, "surface": "multi_model_review", "invocation_id": token}]}
    record = {"record_id": "record", "task_id": "author"}
    assert review_continuation.checkout_reader_before_handoff(tmp_path, record, seat, checkout) == proof


def test_a_recorded_start_its_roster_never_carried_is_not_first_sent_after_its_window(stopped_wave, monkeypatch):
    from ouroboros import deadline_utils

    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    reference, record_id = first["review_reference"], first["record_id"]
    decision, _start = _start_recorded_then_crashed(a, monkeypatch, first)
    later = parse_deadline_ts(decision["window_end"]) + timedelta(seconds=5)
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: later)  # the original window ended meanwhile
    collected = _call(a, review_reference=reference)  # no settlement grace turns this into a first send
    seat = _seat(a, record_id)
    assert len(a.engine.posts) == 1, a.engine.posts[1:]
    assert collected["state"] == "settled" and collected["continuation"]["window_spent"] == ["second"], collected
    assert (seat["status"], seat["operation_state"], seat["failure_code"]) == (
        "not_dispatched", "not_dispatched", review_continuation.WINDOW_SPENT)
    assert review_continuation.continuable_seats(load_record(ledger_root(a.ctx), record_id)) == []
    again = _call(a, review_reference=reference, continue_seats=_choice(first))  # the same choice: nothing to send
    assert again["continuation"]["continued"][0]["window_spent"] is True and len(a.engine.posts) == 1
    assert _call(a, review_reference=reference)["state"] == "settled" and len(a.engine.posts) == 1
    # The never-sent START is retired as a definite zero-send: no collector, recovery or sweep can send it later.
    assert delegate_custody.invocation_record(a.data, decision["invocation_id"])["state"] == "failed_definite"
    assert decision["invocation_id"] not in {row["invocation_id"] for row in delegate_custody.pending_invocations(a.data)}


def _shifted_clock(monkeypatch, seconds, *, frozen_at=None):
    """One wall clock moved forward by ``seconds``: the window check, custody's rejoin window and the timestamp a
    START is written with (so a START written after the shift is as old as it really is)."""
    from ouroboros import deadline_utils, review_custody, utils

    real, holder = deadline_utils.utc_now, {"offset": timedelta(seconds=seconds)}

    def now():
        return (frozen_at or real()) + holder["offset"]

    monkeypatch.setattr(deadline_utils, "utc_now", now)
    monkeypatch.setattr(review_custody, "utc_now", now)
    monkeypatch.setattr(utils, "utc_now_iso", lambda: now().isoformat())
    return holder


def _host_windows(monkeypatch):
    """The window the executor runs each successor under, which it cancels at (``timeout_sec``)."""
    from ouroboros import review_execution

    seen, run = {}, review_execution.run_delegated_review_session
    monkeypatch.setattr(review_execution, "run_delegated_review_session", lambda *, invocation, **kw: (
        seen.setdefault(invocation.operation_id, invocation.timeout_sec), run(invocation=invocation, **kw))[1])
    return seen


@pytest.mark.parametrize("left", [100, 10])
def test_a_recorded_start_its_roster_never_carried_is_retired_and_a_new_choice_gets_only_what_remains(
        stopped_wave, monkeypatch, left):
    """Its bytes were decided by an earlier call (maxSeconds then ~600): sending them now would let the engine run
    past the window, and below the settlement margin the host would too. So nothing sends them; the offer names
    the successor, and the explicit new choice starts with what remains, on the engine and on the host."""
    from ouroboros import deadline_utils

    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    reference, record_id = first["review_reference"], first["record_id"]
    decision, start = _start_recorded_then_crashed(a, monkeypatch, first)
    assert start["max_seconds"] > 500
    _shifted_clock(monkeypatch, (parse_deadline_ts(decision["window_end"]) - deadline_utils.utc_now()).total_seconds() - left)
    windows = _host_windows(monkeypatch)
    collected = _call(a, review_reference=reference)  # a plain collection after much of the window went by
    seat = _seat(a, record_id)
    assert len(a.engine.posts) == 1 and collected["continuation"]["not_sent"] == ["second"], collected
    assert (seat["status"], seat["failure_code"]) == ("not_dispatched", review_continuation.START_UNSENT)
    assert delegate_custody.invocation_record(a.data, decision["invocation_id"])["state"] == "failed_definite"
    [offer] = review_continuation.continuable_seats(load_record(ledger_root(a.ctx), record_id))
    assert offer["operation_id"] == decision["operation_id"] and offer["continues_run"] == "run-1"
    again = _call(a, review_reference=reference, continue_seats=[{"seat_id": "second", "operation_id": offer["operation_id"]}])
    assert again["state"] == "settled" and _seat(a, record_id)["status"] == "responded", again
    (_original, _k), (body, key) = a.engine.posts
    successor = _seat(a, record_id)["continuations"][-1]
    assert key == successor["invocation_id"] != decision["invocation_id"] and body["continueFrom"] == "run-1"
    assert body["maxSeconds"] <= left and min(body["maxSeconds"], windows[successor["operation_id"]]) <= left


@pytest.mark.parametrize("start_recorded", [False, True])
def test_two_collections_straddling_the_window_end_never_leave_an_unsent_seat_with_a_sent_run(
        stopped_wave, monkeypatch, start_recorded):
    """A reads the window just before its end and is held before its roster row; B runs just after the end. Before
    the row arbitrated them, B settled the seat unsent and A then posted it (a started run the ledger called never
    sent). Now the row decides: B claims it unsent, and A, whose window closed while it was held, writes no START
    and sends nothing."""
    import threading

    from ouroboros.tools.review_change import _handle_review_change
    from tests._review_wait import HANG_GUARD_SEC, HOLD_SEC, join_author, until
    from tests.test_receptive_commit_review import _parent

    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    reference, record_id = first["review_reference"], first["record_id"]
    decision = (_start_recorded_then_crashed(a, monkeypatch, first)[0] if start_recorded
                else _recorded_then_crashed(a, monkeypatch, first))
    clock = _shifted_clock(monkeypatch, -5, frozen_at=parse_deadline_ts(decision["window_end"]))
    checked, release, outcome, transfer = threading.Event(), threading.Event(), {}, review_continuation.transfer_checking_copy

    def held(*args, **kw):  # the projection's next step after its window check
        if threading.current_thread().name == "collector-A":
            checked.set()
            outcome["released"] = release.wait(HOLD_SEC)
        return transfer(*args, **kw)
    monkeypatch.setattr(review_continuation, "transfer_checking_copy", held)

    def run_a():
        try:
            with _parent(a):
                outcome["A"] = _handle_review_change(a.ctx, review_reference=reference)
        except BaseException as exc:
            outcome["error"] = exc
    collector = threading.Thread(target=run_a, name="collector-A", daemon=True)
    collector.start()
    try:
        if not start_recorded:
            until(lambda: checked.is_set() or not collector.is_alive(), timeout=HANG_GUARD_SEC)
            if "error" in outcome:
                raise outcome["error"]
            assert checked.is_set(), outcome
            clock["offset"] += timedelta(seconds=10)  # now 5 s past the window end
            b = _call(a, review_reference=reference)
            assert "released" not in outcome, "A resumed before B settled the seat"
            assert _seat(a, record_id)["failure_code"] == review_continuation.WINDOW_SPENT, b
    finally:
        release.set()
        join_author(collector, HANG_GUARD_SEC)
    if "error" in outcome:
        raise outcome["error"]
    if start_recorded:  # a START an earlier call wrote: A treats it as never sent too, and claims the row
        assert not checked.is_set() and len(a.engine.posts) == 1
        seat = _seat(a, record_id)
        assert (seat["status"], seat["failure_code"]) == ("not_dispatched", review_continuation.START_UNSENT)
        return
    assert outcome["released"], "collector A's hold expired"
    seat = _seat(a, record_id)
    assert b["continuation"]["window_spent"] == ["second"] and len(a.engine.posts) == 1, a.engine.posts[1:]
    assert (seat["status"], seat["failure_code"]) == ("not_dispatched", review_continuation.WINDOW_SPENT)
    assert json.loads(outcome["A"])["state"] == "settled"
    assert delegate_custody.invocation_record(a.data, decision["invocation_id"]) is None  # A's window closed first: no START


def _fence_scope(a, fence):
    """The task's usage scope with a per-task fence of ``fence`` USD, as the loop binds it."""
    from ouroboros import usage_accounting as ua

    return ua.UsageScope(drive_root=a.data, task_id=TASK, root_task_id=TASK, root_limit_usd=fence)


def _settle_known_spend(a, usd):
    """Other work of the task settles ``usd`` of known spend in the actual usage ledger."""
    from ouroboros import usage_accounting as ua

    with ua.usage_scope(_fence_scope(a, usd)):
        row = ua.reserve_attempt(ua.AttemptRequest(model="test/m1", provider="test", source="main"))
        ua.mark_dispatched(row)
        ua.settle_attempt(row, {"prompt_tokens": 1, "completion_tokens": 1}, cost_usd=usd, cost_final=True)


def _collect_at_fence(a, fence, **kwargs):
    """The author's ``review_change`` call under the task's usage scope with that fence."""
    import threading

    from ouroboros import usage_accounting as ua
    from ouroboros.tools.review_change import _handle_review_change
    from tests.test_receptive_commit_review import _parent

    out = {}

    def run():
        with _parent(a), ua.usage_scope(_fence_scope(a, fence)):
            out["text"] = _handle_review_change(a.ctx, **kwargs)
    thread = threading.Thread(target=run)
    thread.start()
    thread.join(60)
    return json.loads(out["text"])


def test_a_recorded_choice_repaired_at_a_reached_budget_fence_sends_nothing_until_there_is_room(stopped_wave, monkeypatch):
    """The choice was recorded before its START (a crash); by the repair the task's known spend has reached its fence.
    The START it would now write is new generation: the repair leaves the choice recorded and sends nothing."""
    from ouroboros import usage_accounting as ua

    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    decision = _recorded_then_crashed(a, monkeypatch, first)
    monkeypatch.setattr(ua, "_reservation_cost", lambda request: 0.5)  # the price catalog only
    _settle_known_spend(a, 3.0)
    held = _collect_at_fence(a, 3.0, review_reference=first["review_reference"])
    assert held["status"] == "decided_unsent" and held["reason"] == "budget_insufficient" and len(a.engine.posts) == 1, held
    assert delegate_custody.invocation_record(a.data, decision["invocation_id"]) is None  # no START was written
    sent = _collect_at_fence(a, 30.0, review_reference=first["review_reference"])
    assert sent["state"] == "settled" and sent["continuation"]["repaired"] == ["second"] and len(a.engine.posts) == 2, sent


def _carried_never_posted(a, monkeypatch, first, *, accepted=False):
    """The choice is projected (START written, roster row carries it) and its call ended before any POST; with
    ``accepted`` the engine did take a POST of those bytes whose reply was lost. Clocks are then set relative to
    the end of the window that START recorded."""
    from ouroboros import deadline_utils
    from ouroboros.tools.review_collection import continue_or_repair, resolve_reference
    from tests._review_session_route_shared import FakeGateway

    root, attempt, record = resolve_reference(a.ctx, first["review_reference"])
    continue_or_repair(a.ctx, root, attempt, record, _choice(first))  # carried: from now on it may have been sent
    decision = _seat(a, first["record_id"])["continuations"][0]
    start = delegate_custody.invocation_record(a.data, decision["invocation_id"])
    if accepted:
        FakeGateway().start_run(start["request"], idempotency_key=decision["invocation_id"])
    delegate_custody._CUSTODY.clear()
    end = _original_end(a)

    def at(seconds_from_end):
        return _shifted_clock(monkeypatch, (end - deadline_utils.utc_now()).total_seconds() + seconds_from_end)
    return decision, start, at


def _original_end(a):
    """The instant the stopped seat's ORIGINAL window ends: its first run's start plus that run's cap."""
    started, cap = delegate_custody.run_timing(a.data, "run-1")
    return parse_deadline_ts(started) + timedelta(seconds=cap)


def _left_unknown(a, first, decision, start):
    """Nothing POSTed it now (its window ended, or known spend reached a fence), and nothing proves no earlier call
    did: it stays UNKNOWN, never a definite absence, with its key and exact bytes kept."""
    seat = _seat(a, first["record_id"])
    left = delegate_custody.invocation_record(a.data, decision["invocation_id"])
    assert seat["operation_id"] == decision["operation_id"] and seat["operation_state"] == "custody_lost", seat
    assert left["state"] == "pending" and left["request"] == start["request"]  # its key and exact bytes are kept


@pytest.mark.parametrize("when", ["inside", "after"])
def test_an_unknown_start_replays_its_exact_key_and_bytes_only_while_its_window_lasts(stopped_wave, monkeypatch, when):
    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    decision, start, at = _carried_never_posted(a, monkeypatch, first, accepted=True)
    at(-100 if when == "inside" else 5)
    collected = _call(a, review_reference=first["review_reference"])
    if when == "after":
        assert len(a.engine.posts) == 2, a.engine.posts[2:]  # the original wave and the accepted POST only
        _left_unknown(a, first, decision, start)
        return
    assert collected["state"] == "settled" and _seat(a, first["record_id"])["status"] == "responded", collected
    (_first, _k), (lost, lost_key), (replayed, replay_key) = a.engine.posts
    assert replay_key == lost_key == decision["invocation_id"] and replayed == lost == start["request"]


def test_a_carried_start_that_was_never_posted_is_not_first_posted_after_its_window(stopped_wave, monkeypatch):
    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    decision, start, at = _carried_never_posted(a, monkeypatch, first)
    at(5)
    _call(a, review_reference=first["review_reference"])
    assert len(a.engine.posts) == 1, a.engine.posts[1:]
    _left_unknown(a, first, decision, start)


def _launch_delayed_past(monkeypatch, end, *, crosses=True):
    """The existing launcher seam of the POST (``review_execution.run_operation``), after the window was first read
    and the gateway, START and checkpoint steps ran: with ``crosses`` it waits until the window has ended."""
    import time

    from ouroboros import review_custody, review_execution

    launched, launch = [], review_execution.run_operation

    def delayed(source, function, *args, **kwargs):
        launched.append(review_custody.utc_now())
        while crosses and review_custody.utc_now() <= end + timedelta(milliseconds=50):
            time.sleep(0.02)
        return launch(source, function, *args, **kwargs)
    monkeypatch.setattr(review_execution, "run_operation", delayed)
    return launched


@pytest.mark.parametrize("crosses", [True, False])
def test_a_launch_delay_after_the_window_check_never_carries_a_first_post_past_the_window(stopped_wave, monkeypatch, crosses):
    """The recovery reads the window before its gateway, START and checkpoint steps and the launch admission; a delay
    there that crosses the end is refused inside the send callback itself (UNKNOWN, key and bytes kept, no POST).
    A delay that stays inside sends the same key and bytes."""
    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    decision, start, at = _carried_never_posted(a, monkeypatch, first)
    end = _original_end(a)
    at(-3)  # three seconds of the window left when the recovery reads it
    launched = _launch_delayed_past(monkeypatch, end, crosses=crosses)
    _call(a, review_reference=first["review_reference"])
    assert launched and launched[0] < end, launched  # the send was prepared while the window was open
    if crosses:
        assert len(a.engine.posts) == 1, a.engine.posts[1:]
        _left_unknown(a, first, decision, start)
        return
    (_original, _k), (body, key) = a.engine.posts
    assert key == decision["invocation_id"] and body == start["request"]
    assert _seat(a, first["record_id"])["status"] == "responded"


def test_a_carried_start_with_less_left_than_the_settlement_margin_generates_only_for_what_remains(stopped_wave, monkeypatch):
    """Its exact bytes still carry their earlier cap (~600 s) and custody still grants a rejoin its 30 s settlement
    margin, but the executor stops the successor generating where the window ends; the margin is for receipts."""
    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    decision, start, at = _carried_never_posted(a, monkeypatch, first)
    at(-10)
    entered = _entered_at(monkeypatch)
    granted, polled = _host_windows(monkeypatch), _polled(monkeypatch)
    began = time.monotonic()
    collected = _call(a, review_reference=first["review_reference"])
    assert collected["state"] == "settled" and _seat(a, first["record_id"])["status"] == "responded", collected
    (_first, _k), (body, key) = a.engine.posts
    assert key == decision["invocation_id"] and body == start["request"] and body["maxSeconds"] > 500  # bytes unchanged
    lost = math.ceil(entered[decision["operation_id"]] - began)  # the 30 s grant shrinks only until the executor reads it
    assert granted[decision["operation_id"]] >= 30 - lost and polled["run-2"] <= 10, (granted, polled)


def _polled(monkeypatch):
    """The window the executor polls each run for before it cancels it (``_poll_session_terminal``)."""
    from ouroboros import review_execution

    polled, poll = {}, review_execution._poll_session_terminal
    monkeypatch.setattr(review_execution, "_poll_session_terminal", lambda gateway, custody, drive, entry, run_id, seconds: (
        polled.setdefault(run_id, seconds), poll(gateway, custody, drive, entry, run_id, seconds))[1])
    return polled


def _preparation_takes(monkeypatch, clock, seconds):
    """One step of the projection after it read the window and before the START is written (the checking copy's
    transfer, standing for the admission read and project registration beside it) takes ``seconds``."""
    transfer = review_continuation.transfer_checking_copy

    def slow(*args, **kwargs):
        clock["offset"] += timedelta(seconds=seconds)
        return transfer(*args, **kwargs)
    monkeypatch.setattr(review_continuation, "transfer_checking_copy", slow)


def _start_persisted_late(monkeypatch, clock, seconds):
    """The successor START's own persistence (its body and billing binding, before the row is stamped) takes
    ``seconds``, once: after the cap was read from the window, before the START's timestamp."""
    record, done = delegate_custody.record_start_requested, []

    def slow(*args, **kwargs):
        if not done:
            done.append(True)
            clock["offset"] += timedelta(seconds=seconds)
        return record(*args, **kwargs)
    monkeypatch.setattr(delegate_custody, "record_start_requested", slow)


@pytest.mark.parametrize("delay", ["crosses_before_the_start", "crosses_after_the_start", "inside"])
def test_a_preparation_delay_before_the_start_is_written_never_moves_the_original_window_end(
        stopped_wave, monkeypatch, delay):
    """The projection reads the window, then its steps before the START is stamped take time. The successor still
    ends where the original window ends: through its START, the send callback and the host's polling. A delay crossing
    that end sends nothing (before the START: a definite zero-send, offered no more; after it, here with the START
    stamped 5 s after its cap was read: UNKNOWN, key and bytes kept); inside it, the cap sent and the window polled
    are only what remains then."""
    from ouroboros import deadline_utils

    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    end, record_id = _original_end(a), first["record_id"]
    left, takes, stamped_after = {"crosses_before_the_start": (10, 15, 0), "crosses_after_the_start": (13, 5, 5),
                                  "inside": (13, 5, 0)}[delay]
    clock = _shifted_clock(monkeypatch, (end - deadline_utils.utc_now()).total_seconds() - left)
    _preparation_takes(monkeypatch, clock, takes)
    _start_persisted_late(monkeypatch, clock, stamped_after)
    launched, polled = _launch_delayed_past(monkeypatch, end, crosses=delay == "crosses_after_the_start"), _polled(monkeypatch)
    chosen = _call(a, review_reference=first["review_reference"], continue_seats=_choice(first))
    decision = _seat(a, record_id)["continuations"][0]
    start = delegate_custody.invocation_record(a.data, decision["invocation_id"])
    if delay == "crosses_before_the_start":
        assert len(a.engine.posts) == 1 and not launched, a.engine.posts[1:]
        assert chosen["continuation"]["continued"][0]["window_spent"] is True, chosen
        assert start is None and (_seat(a, record_id)["status"], _seat(a, record_id)["failure_code"]) == (
            "not_dispatched", review_continuation.WINDOW_SPENT)
        assert review_continuation.continuable_seats(load_record(ledger_root(a.ctx), record_id)) == []
        return
    if delay == "crosses_after_the_start":
        assert launched and launched[0] < end and len(a.engine.posts) == 1, a.engine.posts[1:]
        _left_unknown(a, first, decision, start)
    else:
        (_original, _k), (body, key) = a.engine.posts
        assert key == decision["invocation_id"] and body == start["request"] and _seat(a, record_id)["status"] == "responded"
        assert polled["run-2"] <= left - takes, polled  # the host stops it generating where the original window ends
    assert start["max_seconds"] <= left - takes, start  # what remains when the START is written, never the earlier read


def test_a_window_closing_while_the_successor_project_registers_retires_it_and_writes_no_start(stopped_wave, monkeypatch):
    """A successor whose recorded scope names a registered project registers it before its START is written, and the
    window closes during that registration: no START will ever name the registration it created, so it is retired
    again, and the seat settles as never sent (a definite zero-send, offered no more)."""
    from ouroboros import deadline_utils, delegate_registration_policy
    from tests._bound_registration import enable_start_registry
    from tests._review_session_route_shared import FakeGateway

    a = stopped_wave
    monkeypatch.setattr(delegate_registration_policy, "ephemeral_scope", lambda *_a, **_kw: False)
    first = _timed_wave(a, monkeypatch)
    scope = a.engine.posts[0][0]["scope"]
    assert scope["kind"] == "project" and not scope.get("ephemeral")
    decision = _recorded_then_crashed(a, monkeypatch, first)
    clock = _shifted_clock(monkeypatch, (_original_end(a) - deadline_utils.utc_now()).total_seconds() - 10)
    before, register = len(FakeGateway.instances), FakeGateway.register_project
    enable_start_registry(monkeypatch, FakeGateway)

    def slow_registration(self, root):  # the engine takes 15 s to register it
        clock["offset"] += timedelta(seconds=15)
        return register(self, root)
    monkeypatch.setattr(FakeGateway, "project_unregistered", True)
    monkeypatch.setattr(FakeGateway, "register_project", slow_registration)
    collected = _call(a, review_reference=first["review_reference"])
    seat = _seat(a, first["record_id"])
    gateways = FakeGateway.instances[before:]
    assert [root for gateway in gateways for root in gateway.registrations] == [scope["root"]]
    assert len(a.engine.posts) == 1 and [project for gateway in gateways for project in gateway.removals] == ["proj-new"]
    assert delegate_custody.invocation_record(a.data, decision["invocation_id"]) is None
    assert (seat["status"], seat["failure_code"]) == ("not_dispatched", review_continuation.WINDOW_SPENT), seat
    assert collected["continuation"]["window_spent"] == ["second"], collected


@pytest.mark.parametrize("threaded", [False, True], ids=["run", "thread"])
@pytest.mark.parametrize("refused", [False, True], ids=["claimed", "unsent"])
def test_review_successor_preparation_protects_the_recorded_project(fake_route, tmp_path, monkeypatch, threaded, refused):
    from ouroboros import delegate_custody_usage as usage
    from ouroboros.observability import write_blob

    body = {"prompt": "stopped review", "access": "readonly", "scope": {"kind": "project", "root": str(tmp_path)}}
    if threaded:
        body.update(_thread_id="fixture-thread", _use_thread=True)
    old = "inv-old"
    assert delegate_custody.record_start_requested(tmp_path, task_id=TASK, invocation_id=old, request=body,
                                                   project_id="proj-1", idempotency_key=old)
    assert delegate_custody.record_started(tmp_path, delegate_custody.RunCustody(
        run_id="stopped", task_id=TASK, project_id="proj-1", invocation_id=old))
    decision = {"invocation_id": "inv-new", "origin_invocation_id": old, "continues_run": "stopped",
                "request_ref": write_blob(tmp_path, body, kind="json"), "surface": "scope_review",
                "operation_id": "review_continue_fixture", "thread_id": body.get("_thread_id", "")}
    record = delegate_custody.record_start_requested
    seen = []

    def inspect(root, **kwargs):
        with usage.project_retirement_lock(root, "proj-1"):
            seen.append(usage.project_preparing(root, "proj-1", {}))
        if refused:
            raise OSError("request was not written")
        return record(root, **kwargs)

    monkeypatch.setattr(delegate_custody, "record_start_requested", inspect)
    if refused:
        with pytest.raises(OSError, match="request was not written"):
            review_continuation._start_requested(tmp_path, TASK, "seat", decision, record={}, closes=None)
        assert not delegate_custody.invocation_record(tmp_path, "inv-new")
    else:
        assert review_continuation._start_requested(tmp_path, TASK, "seat", decision, record={}, closes=None)
        assert delegate_custody.invocation_record(tmp_path, "inv-new")["project_id"] == "proj-1"
    assert seen == [True] and not fake_route.instances[-1].registrations and not fake_route.instances[-1].start_requests
    with usage.project_retirement_lock(tmp_path, "proj-1"):
        assert not usage.project_preparing(tmp_path, "proj-1", {})


def test_an_owner_deadline_inside_the_window_bounds_the_delayed_successor_start_and_its_polling(stopped_wave, monkeypatch):
    """The owner's current deadline, less the finalization reserve, ends before the original window: that narrower
    instant is the successor's end, and a delay before its START takes from it instead of adding to it."""
    from ouroboros import deadline_utils
    from ouroboros.config import get_finalization_grace_sec

    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    clock = _shifted_clock(monkeypatch, 0)
    owner_end = deadline_utils.utc_now() + timedelta(seconds=get_finalization_grace_sec() + 20)
    a.ctx.task_metadata = {**dict(a.ctx.task_metadata or {}), "deadline_at": owner_end.isoformat()}
    _preparation_takes(monkeypatch, clock, 8)
    polled = _polled(monkeypatch)
    _call(a, review_reference=first["review_reference"], continue_seats=_choice(first))
    decision = _seat(a, first["record_id"])["continuations"][0]
    (_original, _k), (body, key) = a.engine.posts
    assert decision["max_seconds"] <= 20 and key == decision["invocation_id"], decision  # the choice read the owner's bound
    assert body["maxSeconds"] <= 12 and polled["run-2"] <= 12, (body["maxSeconds"], polled)
    assert _seat(a, first["record_id"])["status"] == "responded"


@pytest.mark.parametrize("fence", [3.0, 30.0])
def test_a_carried_start_never_posted_is_first_posted_only_while_known_spend_is_below_its_fence(
        stopped_wave, monkeypatch, fence):
    """A carried START may never have been POSTed (its call ended first), so its replay can be the first paid POST; the
    send callback admits it on known spend as every review wave is admitted. With known spend at the fence nothing is
    POSTed and its outcome stays UNKNOWN, key and exact bytes kept; with room the same key sends the same bytes."""
    from ouroboros import usage_accounting as ua

    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    monkeypatch.setattr(ua, "_reservation_cost", lambda request: 0.5)  # the price catalog only
    decision, start, at = _carried_never_posted(a, monkeypatch, first)
    at(-100)  # well inside its window
    _settle_known_spend(a, 3.0)
    _collect_at_fence(a, fence, review_reference=first["review_reference"])
    if fence == 3.0:
        assert len(a.engine.posts) == 1, a.engine.posts[1:]
        _left_unknown(a, first, decision, start)
        _collect_at_fence(a, 30.0, review_reference=first["review_reference"])  # room later: UNKNOWN is never re-posted
        assert len(a.engine.posts) == 1, a.engine.posts[1:]
        _left_unknown(a, first, decision, start)
        return
    (_original, _k), (body, key) = a.engine.posts
    assert key == decision["invocation_id"] and body == start["request"] and _seat(a, first["record_id"])["status"] == "responded"


def test_known_spend_reaching_its_fence_during_the_launch_steps_stops_the_post_inside_the_send_callback(
        stopped_wave, monkeypatch):
    """Admission is read in the send callback itself: spend another call settles while this recovery's gateway, START,
    checkpoint and launch steps run still stops its POST."""
    import threading

    from ouroboros import review_execution
    from ouroboros import usage_accounting as ua

    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    monkeypatch.setattr(ua, "_reservation_cost", lambda request: 0.5)
    decision, start, at = _carried_never_posted(a, monkeypatch, first)
    at(-100)
    launch, launched = review_execution.run_operation, []

    def settled_meanwhile(source, function, *args, **kwargs):
        if not launched:  # the task's other work, on its own thread, reaches the fence before this POST
            other = threading.Thread(target=_settle_known_spend, args=(a, 3.0))
            other.start()
            other.join(30)
        launched.append(True)  # the substrate's one retry of a refused send meets the same fence
        return launch(source, function, *args, **kwargs)
    monkeypatch.setattr(review_execution, "run_operation", settled_meanwhile)
    _collect_at_fence(a, 3.0, review_reference=first["review_reference"])
    assert launched and len(a.engine.posts) == 1, a.engine.posts[1:]
    _left_unknown(a, first, decision, start)


def test_an_identical_reissue_after_a_crash_after_the_choice_sends_that_choice_never_a_competing_wave(
        stopped_wave, monkeypatch):
    a = stopped_wave
    first = _wave(a)
    record_id = first["record_id"]
    attempts = len(load_state(a.data).attempts)
    decision = _recorded_then_crashed(a, monkeypatch, first)
    again = _wave(a)  # the same unchanged call, no reference
    assert again["record_id"] == record_id and again["state"] == "settled", again
    assert [key for _body, key in a.engine.posts][1:] == [decision["invocation_id"]]  # the recorded token, once
    assert len(load_state(a.data).attempts) == attempts  # no new attempt row, no second wave
    seat = _seat(a, record_id)
    assert seat["status"] == "responded" and len(seat["continuations"]) == 1
    from ouroboros.review_price import retained_bill

    # #3418: it sent that successor, so it pays the successor's share, never the stopped one's nor a rejoin's blind $0.
    share = retained_bill(load_record(ledger_root(a.ctx), record_id), {seat["operation_id"]})
    assert again["cost"] == share != {"usd": 0.0, "unknown": False}, again


@pytest.mark.parametrize("outcome", ["created", "refused", "already_consumed", "stopped_before_create"])
def test_claimed_review_continuation_prices_only_this_calls_create(stopped_wave, monkeypatch, outcome):
    """Issue can return a consumed claim or precede a Stop. Neither is this call's first paid create."""
    from types import SimpleNamespace

    import httpx

    from ouroboros import claudexor_daemon, delegate_invocation, owner_pause
    from ouroboros.delegate_resume import StartHeld
    from tests._delegated_transport_shared import _rows
    from tests._review_session_route_shared import FakeGateway

    a = stopped_wave

    class ReviewEngine(ClaimEngine):
        successor_outcome = None

        def __call__(self, request):
            response = super().__call__(request)
            if self.successor_outcome == "already_consumed" and request.url.path == BASE + "/runs":
                # Another caller already created a job at the engine. Issue merely reports that fact.
                key = request.headers["Idempotency-Key"]
                claim = self.pending[key]
                claim["job"] = self.accept(key, claim["body"], state="succeeded", spend=0.5)
                return httpx.Response(200, json={**response.json(), "state": "consumed"})
            return response

    engine = ReviewEngine(a.data)
    budget = 8192

    def create(key, body):
        if engine.successor_outcome == "refused":
            return httpx.Response(429, json={"code": "subscription_window_exhausted", "message": "Window spent"})
        job = engine.pending[key]["job"] = engine.accept(key, body, state="succeeded", spend=0.5)
        return httpx.Response(200, json={**engine._handle(job), "storeId": engine.store})

    def gateway(**_kwargs):
        # Reuse stopped_wave's catalog and outputs. The actual claimed POSTs, their identity and their
        # settlement go through the real gateway to ClaimEngine's HTTP mock, not FakeGateway.start_run.
        client, facts = engine.gateway(), FakeGateway()
        client.agent_capabilities, client.harnesses = facts.agent_capabilities, facts.harnesses
        client.ask_input_limits = lambda *, capabilities=None: {"fake-review": {"prompt_budget": budget}}
        client.find_project_id = lambda _root: "prj-existing"

        def detail(run_id, **_kw):
            result = a.engine.detail(SimpleNamespace(run_gets=[]), run_id)
            result["summary"].update(effectiveAccess="readonly", runId=run_id)
            return result

        client.get_run = detail
        return client

    engine.before_create_reply = create
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", gateway)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", gateway)
    first = _wave(a)
    assert len(engine.creates) == 1 and len(engine.commands) == 1 and first["continuable_seats"]
    reference, record_id = first["review_reference"], first["record_id"]
    original = _seat(a, record_id)
    [offer] = first["continuable_seats"]
    original_id = original["operation_id"]
    assert offer["operation_id"] == original_id and offer["run_id"] == "run-1"
    assert original["usd"] == 0.25 and offer["cost_so_far"] == {"usd": 0.25, "unknown": False}
    original_token = engine.creates[0][0]
    original_start = delegate_custody.invocation_record(a.data, original_token)
    engine.successor_outcome = outcome

    if outcome == "stopped_before_create":
        admit = owner_pause.admitted_again

        def stop_at_create(*, create=False, **gates):
            if create:
                raise StartHeld("task_stopped")  # exact control-failure boundary, after issue and its local save
            return admit(create=create, **gates)

        monkeypatch.setattr(owner_pause, "admitted_again", stop_at_create)
    elif outcome == "already_consumed":
        # This mock accepts another sender's body as-is. Make the diagnostic cross its recorded limit
        # and make UTF-8 byte length differ from character length; neither can be read off the prior run.
        prompt = review_continuation.continuation_prompt
        monkeypatch.setattr(review_continuation, "continuation_prompt", lambda *args: prompt(*args) + "é" * budget)

    reply = _call(a, review_reference=reference, continue_seats=_choice(first))
    seat = _seat(a, record_id)
    [decision] = seat["continuations"]
    token = decision["invocation_id"]
    start = delegate_custody.invocation_record(a.data, token)
    assert seat["operation_id"] == decision["operation_id"] != original_id
    assert decision["supersedes"] == original_id
    [prior] = seat["prior_operations"]
    assert (prior["operation_id"], prior["run_id"], prior["usd"]) == (original_id, "run-1", 0.25)
    assert start[delegate_invocation.CLAIM]["claim_id"] == engine.pending[token]["echo"]["claimId"]
    creates = [key for key, _store, _body in engine.creates]
    assert engine.claim_requests.count(BASE + "/runs") == 2 and not engine.cancels

    if outcome == "stopped_before_create":
        assert start["state"] == "pending" and start[delegate_invocation.CLAIM_RETURNED]
        assert len(creates) == 1 and not engine.settle_requests and not engine.pending[token]["sealed"]
        assert reply["cost"] == {"usd": 0.0, "unknown": False}, reply
        # A read-only retrieval cannot turn the saved claim into a new send.
        reread = _call(a, review_reference=reference, read=True)
        assert reread["cost"] == {"usd": 0.0, "unknown": False}, reread
        assert [item[0] for item in engine.creates] == creates and not engine.pending[token]["sealed"]
        return

    assert reply["state"] == "settled", reply
    if outcome == "refused":
        assert creates[-1] == token and len(creates) == 2 and len(engine.commands) == 1
        assert start["state"] == "failed_definite" and engine.settle_requests == [(token, None)]
        assert seat["usd"] is None and seat["failure_details"]["claim_resolution"]["cost_kind"] == "unknown"
        assert reply["cost"] == {"usd": 0.0, "unknown": True}, reply
    else:
        assert len(engine.commands) == 2 and (seat["status"], seat["usd"], start["state"]) == ("responded", 0.5, "started")
        assert reply["cost"] == {"usd": 0.5 if outcome == "created" else 0.0, "unknown": False}, reply
        if outcome == "created":
            assert len(creates) == 2 and creates[-1] == token and not engine.settle_requests
        else:
            assert len(creates) == 1 and engine.settle_requests == [(token, None)]
            [binding] = _rows(a.data, delegate_custody.STARTED, token)
            assert start["run_id"] == binding["run_id"] == engine.commands[engine.pending[token]["job"]]["run"]
            assert start["requested_at"] and binding["window_started_at"] == start["requested_at"]
            assert binding["daemon_store_id"] == engine.store
            assert binding["accepted_start_lookup"] == "found" and "start_refusal" not in binding
            initial, successor = original_start["request"], start["request"]
            assert successor["prompt"] != initial["prompt"]
            assert {k: v for k, v in successor.items() if k not in ("prompt", "maxSeconds", "continueFrom")} == {
                k: v for k, v in initial.items() if k not in ("prompt", "maxSeconds", "continueFrom")}
            retained = delegate_custody.invocation_record(a.data, original_token)
            assert retained["request"] == initial
            assert retained["work_order_source_request"] == original_start["work_order_source_request"]
            # The choice projects an unsent request; the session executor records admission for the same request
            # before issue. Neither row proves a create, and the first row owns the invocation's replay body.
            projected, admitted = _rows(a.data, delegate_custody.START_REQUESTED, token)
            assert projected["handoff"] == delegate_invocation.HANDOFF_UNSENT and "handoff" not in admitted
            assert start["requested_at"] == projected["ts"]
            assert projected["request_ref"]["sha256"] == admitted["request_ref"]["sha256"]
            for row in (projected, admitted):
                assert (row["idempotency_key"], row["operation_id"], row["run_id"]) == (
                    token, decision["operation_id"], "")
            for facts, body, fits in (
                (original_start["work_order_source_request"], initial, True),
                (projected["work_order_source_request"], successor, False),
                (admitted["work_order_source_request"], successor, False),
                (binding["work_order_source_request"], successor, False),
            ):
                serialized = json.dumps(body, ensure_ascii=False)
                assert (facts["first_send_chars"], facts["first_send_bytes"]) == (
                    len(serialized), len(serialized.encode("utf-8")))
                assert facts["input_limit"] == {"prompt_budget": budget, "fits": fits,
                                                "prompt_chars": len(body["prompt"]) + len(body["instructions"])}
    rejoined = _call(a, review_reference=reference, **(
        {"read": True} if outcome == "refused" else {"continue_seats": _choice(first)}))
    if outcome != "refused":
        assert rejoined["continuation"]["continued"][0]["rejoined"] is True, rejoined
    assert rejoined["cost"] == {"usd": 0.0, "unknown": False}, rejoined
    assert [item[0] for item in engine.creates] == creates and not engine.cancels


def test_remote_review_does_not_attribute_a_prepared_body_to_an_already_consumed_start():
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_execution import _submit_review_wire

    class Gateway:
        stages_workspace = True

        def start_run(self, request, *, idempotency_key, posting):
            posting({**request, "prompt": "Text staged at a new path"})
            failure = ClaudexorUnavailable("engine_claim_already_accepted", "No create was sent")
            failure.engine_claim, failure.claim_create_skipped = "accepted", True
            raise failure

    previous = {"first_send_basis": "remote_http_body", "first_send_chars": 777, "first_send_bytes": 999,
                "original_prompt_sha256": "old-prompt-digest",
                "input_limit": {"prompt_budget": 33, "prompt_chars": 21, "fits": True},
                "turn_sources": {"prompt": {"path": "original-prompt"}, "instructions": {"path": "kept-instructions"}}}
    request = {"prompt": "Read the result", "instructions": ""}
    facts = review_continuation._continuation_source_request({"work_order_source_request": previous}, request,
                                                           stages_workspace=True)
    with pytest.raises(ClaudexorUnavailable, match="No create"):
        _submit_review_wire(Gateway(), None, request, "seat", False, None, facts)
    assert facts == {"first_send_basis": "remote_body_unobserved", "input_limit": {"prompt_budget": 33},
                     "turn_sources": {"instructions": {"path": "kept-instructions"}}}
    assert previous["input_limit"]["fits"] is True and "prompt" in previous["turn_sources"]


@pytest.mark.parametrize("failure", ["write-after-merge", "read-without-stat", "persistent-read"])
@pytest.mark.parametrize("base", ["", "HEAD"], ids=["gate-index", "explicit-base"])
def test_a_rejoin_with_an_unwritable_record_keeps_its_prior_purchase(stopped_wave, monkeypatch, failure, base):
    """A failed read must not turn a rejoin into a first write; a failed save still returns its merged evidence. A read
    that still fails when the answer goes back returns it with its known cost, but no delivery receipt for that
    record."""
    import pathlib

    from ouroboros import review_ledger
    from ouroboros.tools import review_change
    from ouroboros.tools.tool_result import _TOOL_RESULT_ATTR

    a = stopped_wave
    first = _call(a, **INDEX_REVIEW, base=base) if base else _wave(a)
    record_id = first["record_id"]
    attempts = len(load_state(a.data).attempts)
    stopped = _seat(a, record_id)["operation_id"]

    def unpriced(record):
        record["rows"] = [{**row, "usd": None} if row["seat_id"] == "second" else row for row in record["rows"]]
        return record

    review_ledger.revise_record(ledger_root(a.ctx), record_id, unpriced)
    decision = _recorded_then_crashed(a, monkeypatch, first)
    path = review_ledger.record_path(ledger_root(a.ctx), record_id)
    before = path.read_bytes()
    revise = review_change.revise_record
    read_text, stat = pathlib.Path.read_text, pathlib.Path.stat

    def disk_full(*args, **kwargs):
        raise OSError("No space left")

    def read_denied(target, *args, **kwargs):
        if target == path:
            raise PermissionError("Record read denied")
        return read_text(target, *args, **kwargs)

    def stat_missing(target, *args, **kwargs):
        if target == path:
            raise FileNotFoundError(str(path))
        return stat(target, *args, **kwargs)

    faults = []

    def revise_during_outage(drive, revised_id, settle):
        assert [key for _, key in a.engine.posts][1:] == [decision["invocation_id"]]
        faults.append(revised_id)
        if failure == "persistent-read":  # from the settling write on, through the delivery's own read
            monkeypatch.setattr(pathlib.Path, "read_text", read_denied)
            return revise(drive, revised_id, settle)
        with monkeypatch.context() as outage:
            if failure == "write-after-merge":
                outage.setattr(review_ledger, "write_text_atomic", disk_full)
            else:
                outage.setattr(pathlib.Path, "read_text", read_denied)
                outage.setattr(pathlib.Path, "stat", stat_missing)
            return revise(drive, revised_id, settle)

    monkeypatch.setattr(review_change, "revise_record", revise_during_outage)
    monkeypatch.setattr(a.ctx, _TOOL_RESULT_ATTR, None, raising=False)  # where this call publishes its receipt
    again = _call(a, **INDEX_REVIEW, base=base) if base else _wave(a)
    monkeypatch.setattr(pathlib.Path, "read_text", read_text)  # the outage ends only after the call returned
    assert faults == [record_id]
    assert (again["record_id"], again["durable"]) == (record_id, False), again
    assert [key for _body, key in a.engine.posts][1:] == [decision["invocation_id"]]
    assert any(reason.startswith("review_ledger_unwritten") for reason in again["degraded_reasons"]), again
    assert again["cost"] == {"usd": 0.5, "unknown": False}, again
    assert again["wave_cost"]["unknown"] is True, again
    assert path.read_bytes() == before
    published = getattr(a.ctx, _TOOL_RESULT_ATTR)
    receipt = published.meta.get("review_delivery") if published is not None else None
    assert (receipt or {}).get("record_id") == (None if failure == "persistent-read" else record_id), receipt
    assert again["review_wave_id"] == first["review_wave_id"]
    seat = next(row for row in again["rows"] if row["seat_id"] == "second")
    assert seat["operation_id"] == decision["operation_id"]
    if failure == "write-after-merge" or not base:
        assert [operation["operation_id"] for operation in seat["prior_operations"]] == [stopped], seat

    monkeypatch.setattr(review_change, "revise_record", revise)
    recovered = _call(a, review_reference=first["review_reference"], read=True) if base else _wave(a)
    assert (recovered["record_id"], recovered["state"]) == (record_id, "settled")
    assert recovered["cost"] == {"usd": 0.0, "unknown": False} and recovered["wave_cost"]["unknown"] is True
    assert len(load_state(a.data).attempts) == attempts and len(a.engine.posts) == 2
    assert _seat(a, record_id)["operation_id"] == decision["operation_id"]


def test_a_commit_offers_its_stopped_seat_and_the_landing_after_the_explicit_choice_runs_its_own_gate(
        stopped_wave, monkeypatch):
    from ouroboros.tools import git

    a = stopped_wave
    head = _git(a.repo, "rev-parse", "HEAD")
    gate_tests = []
    monkeypatch.setattr(git, "_run_review_preflight_tests", lambda *a_, **k: gate_tests.append(
        _git(a.repo, "rev-parse", "HEAD")) and None)
    returned = _commit_call(a)
    assert "continuable_seats" in returned and _git(a.repo, "rev-parse", "HEAD") == head, returned
    handback = json.JSONDecoder().raw_decode(returned, returned.index("{\"review_reference\""))[0]
    reference, offer = handback["review_reference"], handback["continuable_seats"]
    assert [item["seat_id"] for item in offer] == ["second"] and len(a.engine.posts) == 1
    _git(a.repo, "add", "change.py")  # the handback unstaged the candidate; the same reviewed bytes are staged again
    continued = _commit_call(a, review_reference=reference, continue_seats=[
        {"seat_id": "second", "operation_id": offer[0]["operation_id"]}])
    assert len(a.engine.posts) == 2 and a.engine.posts[1][0]["continueFrom"] == "run-1", continued
    assert _seat(a, reference["review_record_id"])["status"] == "responded"
    assert _git(a.repo, "rev-parse", "HEAD") == head and "Review outcome returned before commit" in continued, continued
    _git(a.repo, "add", "change.py")
    tested_before = len(gate_tests)
    landing = _commit_call(a, review_reference=json.JSONDecoder().raw_decode(
        continued, continued.index("{\"review_reference\""))[0]["review_reference"],
        author_disposition={"disposition": "accepted", "rationale": "test"})
    landed = _git(a.repo, "rev-parse", "HEAD")
    assert landed != head and _git(a.repo, "rev-list", "--count", f"{head}..{landed}") == "1", landing
    assert len(gate_tests) > tested_before and gate_tests[-1] == head  # the landing call's gate tests ran before Git
    assert len(a.engine.posts) == 2  # the landing buys no reviewer


def test_the_result_delivery_sends_a_choice_a_crash_left_unprojected_and_buys_no_other_wave(tmp_path, monkeypatch,
                                                                                             fake_route):
    from ouroboros import review_ledger
    from ouroboros.tools.review_change import _handle_review_change, run_review_change
    from ouroboros.tools.review_result import result_review_at_delivery
    from tests._review_session_route_shared import FakeGateway, _terminal_detail
    from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool
    from tests.test_result_review import _floor_ctx, _produced_answer_protocol

    ctx = _floor_ctx(tmp_path, monkeypatch)  # Required: with no review running, the host's floor would buy one
    _produced_answer_protocol(monkeypatch)
    set_review_pool(monkeypatch, pool_roster(pool_seat("independent", "fake-review=fake-small", kind="agent_session",
                                                       access="readonly")))
    posts, runs = [], {}

    def start(self, request, *, idempotency_key=""):
        self.start_requests.append(dict(request))
        posts.append((dict(request), str(idempotency_key)))
        return {"runId": runs.setdefault(str(idempotency_key), f"run-{len(runs) + 1}")}

    def detail(self, run_id, **_kw):
        if run_id != "run-1":
            return _terminal_detail('{"findings": []}', conformance="passed")
        stopped = _terminal_detail("PARTIAL: half of the evidence read", state="failed")
        stopped["summary"].update(failure={"code": "credential_pool_exhausted", "safeMessage": "Account limit reached"},
                                  resumable={"cause": "pool_exhausted", "carriers": ["native"]})
        return stopped
    monkeypatch.setattr(FakeGateway, "start_run", start)
    monkeypatch.setattr(FakeGateway, "get_run", detail)
    first = run_review_change(ctx, subject="result", answer="FINAL ANSWER: 2", goal="Check the arithmetic")
    choice = [{"seat_id": "independent", "operation_id": first["continuable_seats"][0]["operation_id"]}]
    real = review_continuation._start_requested
    monkeypatch.setattr(review_continuation, "_start_requested", lambda *a_, **k: (_ for _ in ()).throw(
        OSError("process ended after the choice")))
    unsent = json.loads(_handle_review_change(ctx, review_reference=first["review_reference"], continue_seats=choice))
    monkeypatch.setattr(review_continuation, "_start_requested", real)
    assert unsent["status"] == "decided_unsent" and len(posts) == 1, unsent
    token = {row["seat_id"]: row for row in load_record(ledger_root(ctx), first["record_id"])["rows"]}[
        "independent"]["continuations"][0]["invocation_id"]
    records = review_ledger.recent_records(ledger_root(ctx), str(ctx.task_id), limit=50, surface="result")

    trace, shown = {"tool_calls": []}, []
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True
    assert len(shown) == 1 and "PASS" in shown[0]  # the newly collected outcome reaches its author first
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is False
    assert len(shown) == 1  # a received PASS does not require another handback
    assert [(body.get("continueFrom"), key) for body, key in posts[1:]] == [("run-1", token)]  # that choice, once
    assert len(review_ledger.recent_records(ledger_root(ctx), str(ctx.task_id), limit=50, surface="result")) == len(records)
    [run] = [run for run in trace["review_runs"] if not run.get("superseded_by_revision")]
    assert (run["record_id"], run["aggregate_signal"]) == (first["record_id"], "PASS")


def test_a_plain_identical_commit_after_a_crash_after_the_choice_sends_that_choice_never_a_new_wave(
        stopped_wave, monkeypatch):
    a = stopped_wave
    head = _git(a.repo, "rev-parse", "HEAD")
    first = _commit_call(a)
    handback = json.JSONDecoder().raw_decode(first, first.index("{\"review_reference\""))[0]
    reference, offer = handback["review_reference"], handback["continuable_seats"]
    record_id = reference["review_record_id"]
    _git(a.repo, "add", "change.py")  # the reviewed bytes, staged again for the commit tool's reference collection
    real = review_continuation._start_requested
    monkeypatch.setattr(review_continuation, "_start_requested", lambda *a_, **k: (_ for _ in ()).throw(
        OSError("process ended after the choice")))
    unsent = _commit_call(a, review_reference=reference, continue_seats=[
        {"seat_id": "second", "operation_id": offer[0]["operation_id"]}])
    monkeypatch.setattr(review_continuation, "_start_requested", real)
    assert "REVIEW_CONTINUATION_UNSENT" in unsent and len(a.engine.posts) == 1, unsent
    token = _seat(a, record_id)["continuations"][0]["invocation_id"]
    attempts = len(load_state(a.data).attempts)

    # The retry key binds bytes and intent: other bytes are not the choice's subject.
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    _git(a.repo, "add", "change.py")  # #4987: the commit tool keeps a hand-staged entry, so the hand stages its new bytes
    other = _commit_call(a)
    assert token not in [key for _body, key in a.engine.posts] and _git(a.repo, "rev-parse", "HEAD") == head, other
    assert _seat(a, record_id)["status"] == "pending"  # the recorded choice stays its own subject's, unsent
    (a.repo / "change.py").write_text("value = 2\n", encoding="utf-8")
    _git(a.repo, "add", "change.py")
    sent_before, attempts = len(a.engine.posts), len(load_state(a.data).attempts)

    again = _commit_call(a)  # the same unchanged commit call of the choice's subject, with no reference
    assert [key for _body, key in a.engine.posts][sent_before:] == [token], again  # the recorded choice, once
    assert len(load_state(a.data).attempts) == attempts, "no new attempt row: the same round's attempt rejoined"
    assert _seat(a, record_id)["status"] == "responded"
    # The collected outcome is handed back; only the author's continuation commits.
    assert _git(a.repo, "rev-parse", "HEAD") == head and "Review outcome returned before commit" in again, again
