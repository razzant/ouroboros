"""A change review offers a stopped session reviewer only where its choice would find the run to continue (#4281).

The wave is the simulated two-seat wave of ``tests.test_review_explicit_continuation``: an API seat answers, a
delegated seat's run stops with work its engine can continue. The offer, a second ordinary read and the choice
read the seat's own start the same way (``review_continuation.stopped_start``): either all name the same run, or
all name the same missing fact; nothing is sent by reading, a refusal decides nothing, and the other seat's
answer stays. Only the engine and the API seat's model are scripted; ledger, attempt rows and custody are real.
"""
from __future__ import annotations

import json

import pytest

from ouroboros import delegate_custody, delegate_custody_current, delegate_invocation, review_ledger, store
from ouroboros.review_ledger import ledger_root, load_record
from ouroboros.review_state import ReviewStateMutation, load_state, update_state
from tests._review_session_route_shared import _owned_gateway_uses_each_test_transport  # noqa: F401
from tests.test_review_explicit_continuation import _call, _commit_call, _commit_json, _seat, _wave
from tests.test_review_explicit_continuation import author as _author, fake_route as _fake_route
from tests.test_review_explicit_continuation import stopped_wave as _stopped_wave

author, fake_route, stopped_wave = _author, _fake_route, _stopped_wave  # fixtures by name


def _choice(seat):
    return [{key: seat[key] for key in ("seat_id", "operation_id")}]


def _unbound_start(monkeypatch):
    """The custody store never records the run's STARTED row: the seat's start stays bound to no run."""
    publish = delegate_custody_current.publish
    monkeypatch.setattr(delegate_custody_current, "publish", lambda root, event, **kw: (
        event.get("type") != delegate_custody.STARTED and publish(root, event, **kw)))


def _sealed_start(monkeypatch):
    """The seat's start stays bound to no run, and long after its plain create the engine refused a claim for it."""
    publish = delegate_custody_current.publish

    def publishing(root, event, **kw):
        if event.get("type") != delegate_custody.STARTED:
            return publish(root, event, **kw)
        token = event["invocation_id"]
        with store.open_store(root, write=True) as txn:
            row = txn.get_row(delegate_invocation.INVOCATIONS, token)
            txn.put_row(delegate_invocation.INVOCATIONS, token, {
                **row, "state": "failed_definite", delegate_invocation.RECEIPT: {"status": "refused"}})
            txn.delete_row("custody_open", f"invocation:{token}")
        return False
    monkeypatch.setattr(delegate_custody_current, "publish", publishing)


def _gap(root, token):
    """The start's invocation row as a store that could not prove its facts keeps it."""
    with store.open_store(root, write=True) as txn:
        row = txn.get_row(delegate_invocation.INVOCATIONS, token)
        txn.put_row(delegate_invocation.INVOCATIONS, token, {**row, "legacy_gap": "start_facts_missing"})


def _incomplete_start(monkeypatch):
    publish = delegate_custody_current.publish

    def publishing(root, event, **kw):
        landed = publish(root, event, **kw)
        if event.get("type") == delegate_custody.STARTED:
            _gap(root, event["invocation_id"])
        return landed
    monkeypatch.setattr(delegate_custody_current, "publish", publishing)


def _agree_unavailable(a, first, seat, reason, words):
    """Two ordinary reads and the exact choice say the same thing, decide nothing and send nothing."""
    reference, record_id, posts = first["review_reference"], first["record_id"], list(a.engine.posts)
    [gone] = first["continuation_unavailable"]
    assert first["continuable_seats"] == [], first
    assert (gone["seat_id"], gone["operation_id"], gone["reason"]) == ("second", seat["operation_id"], reason), gone
    assert words in gone["message"], gone
    again = _call(a, review_reference=reference)
    assert (again["continuable_seats"], again["continuation_unavailable"]) == ([], [gone])
    record, attempt = load_record(ledger_root(a.ctx), record_id), load_state(a.data).attempts[-1]
    refused = _call(a, review_reference=reference, continue_seats=_choice(seat))
    assert (refused["status"], refused["reason"], refused["message"]) == ("refused", reason, gone["message"]), refused
    assert (refused["continuable_seats"], refused["continuation_unavailable"]) == ([], [gone])
    assert a.engine.posts == posts, "neither a read nor the refused choice sent anything"
    assert load_record(ledger_root(a.ctx), record_id) == record and load_state(a.data).attempts[-1] == attempt
    assert _seat(a, record_id, "first")["status"] == "responded"
    assert _seat(a, record_id)["status"] not in review_ledger.ANSWERED_STATUSES  # an unanswered seat is no verdict


@pytest.mark.parametrize("gap,words", [(_unbound_start, "its start was never bound to a run"),
                                       (_sealed_start, "its start was never bound to a run"),
                                       (_incomplete_start, "its start record is incomplete (start_facts_missing)")])
def test_a_stop_whose_start_is_unknown_is_named_from_the_first_answer_and_never_offered(stopped_wave, monkeypatch,
                                                                                        gap, words):
    a = stopped_wave
    gap(monkeypatch)
    first = _wave(a)
    seat = _seat(a, first["record_id"])
    assert seat["failure_details"]["resumable"]["cause"] == "pool_exhausted"  # the stop itself is on the record
    _agree_unavailable(a, first, seat, "no_stopped_run", words)
    assert len(a.engine.posts) == 1


def test_both_commit_offers_and_the_choice_require_the_original_start(stopped_wave):
    from ouroboros.tools.commit_gate import _return_commit_feedback
    from ouroboros.tools.review_collection import commit_offer

    a = stopped_wave
    first = _commit_json(_commit_call(a))
    reference = first["review_reference"]
    record_id = reference["review_record_id"]
    [offer] = first["continuable_seats"]
    assert _commit_json(commit_offer(a.ctx, record_id))["continuable_seats"] == [offer]
    _gap(a.data, delegate_custody_current.run(a.data, offer["run_id"]).invocation_id)

    bound = {"fingerprint": reference["pre_review_fingerprint"]}
    a.ctx._current_review_attempt_number = reference["attempt"]
    handback = _return_commit_feedback(a.ctx, "Change value", 0.0, bound, bound, pending=True)
    feedback = _commit_json(handback["message"])
    suffix = _commit_json(commit_offer(a.ctx, record_id))
    assert feedback["continuable_seats"] == suffix["continuable_seats"] == []
    [gap] = feedback["continuation_unavailable"]
    assert suffix["continuation_unavailable"] == [gap]
    assert (gap["seat_id"], gap["operation_id"], gap["run_id"]) == ("second", offer["operation_id"], offer["run_id"])
    assert gap["reason"] == "no_stopped_run" and "start_facts_missing" in gap["message"]
    refusal = _commit_call(a, review_reference=reference, continue_seats=_choice(offer))
    assert f"REVIEW_CONTINUATION_REFUSED: {gap['message']}" in refusal
    assert len(a.engine.posts) == 1 and not _seat(a, record_id).get("continuations")


def test_stopped_review_offer_and_exact_choice_lose_the_same_original_window(stopped_wave, monkeypatch):
    from ouroboros import review_continuation

    a = stopped_wave
    first = _wave(a)
    [offer] = first["continuable_seats"]
    before = list(a.engine.posts)
    monkeypatch.setattr(review_continuation, "_window_end", lambda *_: "2000-01-01T00:00:00+00:00")
    again = _call(a, review_reference=first["review_reference"])
    assert not again["continuable_seats"]
    [expired] = again["continuation_unavailable"]
    assert expired["operation_id"] == offer["operation_id"] and expired["reason"] == "window_spent"
    refused = _call(a, review_reference=first["review_reference"], continue_seats=_choice(offer))
    assert refused["reason"] == expired["reason"]
    assert refused["continuation_unavailable"] == [expired]
    assert a.engine.posts == before and not _seat(a, first["record_id"]).get("continuations")


@pytest.mark.parametrize("stopped_wave", ["writable"], indirect=True)
def test_a_stopped_writable_seat_is_offered_only_while_its_original_copy_is_held(stopped_wave):
    from ouroboros.review_checking import seat_dir

    a = stopped_wave
    first = _wave(a)
    record_id, reference = first["record_id"], first["review_reference"]
    [offer] = first["continuable_seats"]
    custody_root = delegate_custody.custody_root(a.ctx)
    run = delegate_custody_current.run(custody_root, offer["run_id"])
    original = delegate_invocation.invocation_record(custody_root, run.invocation_id)["request"]
    home = seat_dir(custody_root, a.ctx.task_id, offer["operation_id"])
    area = home / "area.noindex"
    assert original["access"] == "workspace_write" and (home / "checking.json").is_file() and area.is_dir()
    before = load_record(ledger_root(a.ctx), record_id), load_state(a.data).attempts[-1], list(a.engine.posts)
    assert _call(a, review_reference=reference)["continuable_seats"] == [offer]
    parked = area.rename(area.with_name("released-fixture"))
    try:
        _agree_unavailable(a, _call(a, review_reference=reference), _seat(a, record_id),
                           "checking_progress_unavailable", "released")
    finally:
        parked.rename(area)
    assert _call(a, review_reference=reference)["continuable_seats"] == [offer]
    assert (load_record(ledger_root(a.ctx), record_id), load_state(a.data).attempts[-1], a.engine.posts) == before


def test_read_only_closed_commit_reports_missing_roster(stopped_wave):
    """The real commit tool reads its closed outcome without rebuilding a compacted roster or posting a start."""
    from tests.test_receptive_commit_review import _git

    a = stopped_wave
    first = _commit_json(_commit_call(a))
    reference = first["review_reference"]
    [offer] = first["continuable_seats"]
    record_id = reference["review_record_id"]
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    _git(a.repo, "add", "change.py")
    head, index = (_git(a.repo, *args) for args in [("rev-parse", "HEAD"), ("write-tree",)])
    before = list(a.engine.posts)

    def readback():
        text = _commit_call(a, review_reference=reference)
        assert "read-only" in text.partition("\n")[0], text
        # Unlike the compact continuation offer suffix, this JSON is the whole readback payload.
        return text, json.JSONDecoder().raw_decode(text, text.index("\n{") + 1)[0]

    _, original = readback()
    assert original["state"] == "settled" and original["continuable_seats"] == [offer]
    assert original["review_reference"]["review_record_id"] == record_id
    assert a.engine.posts == before
    record = load_record(ledger_root(a.ctx), record_id)

    def strip_roster(state):
        attempt = next(row for row in state.attempts if row.review_record_id == record_id and row.paid)
        attempt.raw_stripped, attempt.triad_raw_results, attempt.scope_raw_result = True, [], {}
        return ReviewStateMutation(None, changed=True)

    update_state(a.data, strip_roster)
    text, compact = readback()
    assert text.startswith("Review outcome already settled, returned read-only"), text
    assert compact["state"] == "settled" and compact["aggregate"] == original["aggregate"]
    assert compact["rows"] == original["rows"] and compact["continuable_seats"] == []
    assert compact["review_reference"]["review_record_id"] == record_id
    [gap] = compact["continuation_unavailable"]
    assert (gap["seat_id"], gap["operation_id"], gap["reason"]) == (
        offer["seat_id"], offer["operation_id"], "roster_unavailable")
    refused = _commit_call(a, review_reference=reference, continue_seats=_choice(offer))
    assert "no longer has its exact evidence" in refused
    assert len(before) == 1 and a.engine.posts == before
    assert load_record(ledger_root(a.ctx), record_id) == record
    assert _git(a.repo, "rev-parse", "HEAD") == head and _git(a.repo, "write-tree") == index


def test_an_open_predecessor_commit_read_checks_the_stopped_seats_window(stopped_wave, monkeypatch):
    from ouroboros import review_continuation
    from ouroboros.owner_continue import binding_sha
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document
    from ouroboros.tools import review_collection
    from tests.test_review_explicit_continuation import _scope

    a = stopped_wave
    first = _commit_json(_commit_call(a))
    reference = first["review_reference"]
    [offer] = first["continuable_seats"]
    record_id = reference["review_record_id"]
    predecessor, successor = a.ctx.task_id, "continued-task"
    write_task_result(a.data, predecessor, "completed", chat_id=7)
    write_task_result(a.data, successor, "running", chat_id=7)
    binding = {"successor_task_id": successor}
    patch_document(a.data, predecessor, lambda row: {**row, "continued_by": {
        "successor_task_id": successor, "binding": binding, "binding_sha256": binding_sha(binding), "state": "admitted"}})

    # Recreate an open ledger that has not yet absorbed the first seat's durable reply. The other seat's real
    # stopped run and the original attempt stay intact. A settled-read fast path would miss the bug under test.
    def open_first(record):
        row = next(r for r in record["rows"] if r["seat_id"] == "first")
        row.update(status="pending", operation_state="in_flight")
        return {**record, "state": "pending"}

    review_ledger.revise_record(ledger_root(a.ctx), record_id, open_first)
    attached, calls = review_collection.attached_collection, []

    def track(*args, **kw):
        calls.append(args[-1]["record_id"])
        return attached(*args, **kw)

    monkeypatch.setattr(review_collection, "attached_collection", track)
    monkeypatch.setattr(review_continuation, "_window_end", lambda *_: "2000-01-01T00:00:00+00:00")
    posts = list(a.engine.posts)
    a.ctx.task_id = successor
    with _scope(a, successor):
        text = a.git._commit_reviewed(a.ctx, review_reference=reference)
    assert calls == [record_id] and "read-only" in text.partition("\n")[0], text
    result = json.JSONDecoder().raw_decode(text, text.index("\n{") + 1)[0]
    assert result["continuable_seats"] == []
    [gap] = result["continuation_unavailable"]
    assert (gap["seat_id"], gap["operation_id"], gap["reason"]) == ("second", offer["operation_id"], "window_spent")
    assert {row["seat_id"] for row in result["rows"]} == {"first", "second"}
    assert a.engine.posts == posts and not _seat(a, record_id).get("continuations")


@pytest.mark.parametrize("successor_usd,wave_usd", [(None, .26), (.50, .76)], ids=["unpriced", "priced"])
def test_commit_after_retaining_the_selected_outcome_checks_its_new_start(
        stopped_wave, monkeypatch, successor_usd, wave_usd):
    from ouroboros import review_pause, usage_accounting
    from tests.test_receptive_commit_review import _git

    a = stopped_wave
    real_chat = a.reviewer.chat
    detail = a.engine.detail

    def price_successor(gateway, run_id):
        result = detail(gateway, run_id)
        if run_id == "run-2":
            if successor_usd is None:
                result["summary"].pop("spendUsd")
            else:
                result["summary"]["spendUsd"] = successor_usd
        return result

    def priced_chat(*args, **kwargs):
        with usage_accounting.capture_attempt_ids() as ids:
            message, usage = real_chat(*args, **kwargs)
        return message, {**usage, "cost": .01, "cost_final": True, "ledger_attempt_ids": list(ids)}

    monkeypatch.setattr(a.engine, "detail", price_successor)
    monkeypatch.setattr(a.reviewer, "chat", priced_chat)
    a.engine.fates["run-2"] = "stop"
    first = _commit_json(_commit_call(a))
    reference = first["review_reference"]
    [offer] = first["continuable_seats"]
    record_id = reference["review_record_id"]
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    _git(a.repo, "add", "change.py")  # forces read-only commit collection of the old candidate
    head, index = _git(a.repo, "rev-parse", "HEAD"), _git(a.repo, "write-tree")

    def lose_readback(*_a, **_kw):
        seat = _seat(a, record_id)
        [decision] = seat["continuations"]
        assert seat["operation_id"] == decision["operation_id"] and not review_ledger.seat_open(seat)
        _gap(a.data, decision["invocation_id"])
        raise OSError("lost readback /private/commit-fixture")

    with monkeypatch.context() as lost:
        lost.setattr(review_pause, "watch_left_review", lose_readback)
        text = _commit_call(a, review_reference=reference, continue_seats=_choice(offer))
    assert "collected read-only" in text.partition("\n")[0] and "/private/commit-fixture" not in text
    result = json.JSONDecoder().raw_decode(text, text.index("\n{") + 1)[0]
    assert result["continuation"] == {"selected_outcomes_retained": True} and result["continuable_seats"] == []
    [gap] = result["continuation_unavailable"]
    seat = _seat(a, record_id)
    assert (gap["seat_id"], gap["operation_id"], gap["run_id"], gap["reason"]) == (
        "second", seat["operation_id"], "run-2", "no_stopped_run")
    assert _seat(a, record_id, "first")["status"] == "responded" and len(a.engine.posts) == 2
    assert _git(a.repo, "rev-parse", "HEAD") == head and _git(a.repo, "write-tree") == index
    # Only the wave includes the first seat's cent and the original stopped run's 25 cents.
    # The retained wave cannot rule out a separate Light reading, even if both runs report spend.
    assert result["cost"] == {"usd": successor_usd or 0.0, "unknown": successor_usd is None}, result
    assert result["wave_cost"] == {"usd": wave_usd, "unknown": True}, result


def test_an_older_store_without_the_operation_index_continues_through_the_run_its_record_names(stopped_wave):
    """No token on the attempt row and no operation index: the run the record names keeps the start that bound it,
    and that start is this seat's own. It is offered, read again alike, and continued from the original body."""
    a = stopped_wave
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    start = delegate_custody_current.run(a.data, "run-1").invocation_id
    with store.open_store(a.data, write=True) as txn:
        txn.set_meta(delegate_invocation.COMPLETE, False)

    def tokenless(state):
        for row in state.attempts[-1].triad_raw_results:
            row.pop("pending_invocation_id", None)
            (row.get("recovery_binding") or {}).pop("pending_invocation_id", None)
        return ReviewStateMutation(None, changed=True)
    update_state(a.data, tokenless)
    read = _call(a, review_reference=reference)
    assert read["continuable_seats"] == first["continuable_seats"] and "continuation_unavailable" not in read, read
    continued = _call(a, review_reference=reference, continue_seats=_choice(read["continuable_seats"][0]))
    assert continued["state"] == "settled" and _seat(a, record_id)["status"] == "responded", continued
    (original, _key), (successor, _key2) = a.engine.posts
    assert successor["continueFrom"] == "run-1"
    assert {name for name in {*original, *successor} if original.get(name) != successor.get(name)} <= {
        "prompt", "maxSeconds", "continueFrom"}
    assert _seat(a, record_id)["continuations"][0]["origin_invocation_id"] == start


def test_a_continued_run_whose_start_is_unknown_is_never_answered_by_continuing_the_older_run(stopped_wave):
    a = stopped_wave
    a.engine.fates["run-2"] = "stop"
    first = _wave(a)
    stopped = _call(a, review_reference=first["review_reference"], continue_seats=_choice(first["continuable_seats"][0]))
    [offer] = stopped["continuable_seats"]
    assert offer["run_id"] == "run-2" and len(a.engine.posts) == 2
    seat = _seat(a, first["record_id"])
    _gap(a.data, seat["continuations"][0]["invocation_id"])
    _agree_unavailable(a, _call(a, review_reference=first["review_reference"]), seat,
                       "no_stopped_run", "seat second stopped in run run-2, but its start record is incomplete")


def test_a_start_store_that_cannot_answer_now_lists_no_offer_and_the_next_read_offers_it(stopped_wave, monkeypatch):
    a = stopped_wave
    first = _wave(a)
    real = delegate_invocation.invocation_record
    monkeypatch.setattr(delegate_invocation, "invocation_record", lambda *_a, **_k: (_ for _ in ()).throw(OSError("busy")))
    busy = _call(a, review_reference=first["review_reference"])
    [gone] = busy["continuation_unavailable"]
    assert busy["continuable_seats"] == [] and busy["rows"] and gone["reason"] == "start_unreadable", busy
    refused = _call(a, review_reference=first["review_reference"], continue_seats=_choice(first["continuable_seats"][0]))
    assert (refused["reason"], refused["message"], refused["continuation_unavailable"]) == (
        "start_unreadable", gone["message"], [gone]), refused  # the choice meets the same gap, never a raw error
    monkeypatch.setattr(delegate_invocation, "invocation_record", real)
    read = _call(a, review_reference=first["review_reference"])
    assert read["continuable_seats"] == first["continuable_seats"] and "continuation_unavailable" not in read
    assert len(a.engine.posts) == 1


def test_a_busy_timing_read_refuses_only_the_stopped_seat_without_leaking_the_store_error(stopped_wave, monkeypatch):
    a = stopped_wave
    first = _wave(a)
    with monkeypatch.context() as busy:
        def timing(_root, run_id, *, window):
            assert run_id == first["continuable_seats"][0]["run_id"] and window
            raise store.StoreBusy("/private/store/fixture")

        busy.setattr(delegate_custody, "run_timing", timing)
        reread = _call(a, review_reference=first["review_reference"])
        _agree_unavailable(a, reread, _seat(a, first["record_id"]), "window_unreadable", "cannot be read now")
        assert "/private/store/fixture" not in json.dumps(reread["continuation_unavailable"])
    assert _call(a, review_reference=first["review_reference"])["continuable_seats"] == first["continuable_seats"]


@pytest.mark.parametrize("stopped_wave", [True], indirect=True)
def test_reuse_and_reference_need_the_original_start_of_a_never_sent_choice(stopped_wave, monkeypatch):
    from ouroboros import deadline_utils, review_continuation
    from tests.test_review_continuation_unsent import _shifted_clock, _start_recorded_then_crashed, _timed_wave

    a = stopped_wave
    first = _timed_wave(a, monkeypatch)
    assert (first["state"], first["aggregate"], first["reused"]) == ("settled", "PASS", False), first
    reference, record_id = first["review_reference"], first["record_id"]
    decision, _ = _start_recorded_then_crashed(a, monkeypatch, first)
    end = deadline_utils.parse_deadline_ts(decision["window_end"])
    _shifted_clock(monkeypatch, (end - deadline_utils.utc_now()).total_seconds() - 100)
    retired = _call(a, review_reference=reference)
    assert retired["continuation"]["not_sent"] == ["second"] and len(a.engine.posts) == 1, retired
    seat = _seat(a, record_id)
    assert seat["failure_code"] == review_continuation.START_UNSENT
    [offer] = retired["continuable_seats"]
    assert (offer["operation_id"], offer["continues_run"]) == (decision["operation_id"], "run-1")

    real, origin = delegate_invocation.invocation_record, decision["origin_invocation_id"]
    assert real(a.data, origin)["state"] == "started"
    assert real(a.data, decision["invocation_id"])["state"] == "failed_definite"
    with monkeypatch.context() as missing:
        missing.setattr(delegate_invocation, "invocation_record", lambda root, token, **kw: (
            None if token == origin else real(root, token, **kw)))
        reused = _wave(a)
        assert (reused["record_id"], reused["aggregate"], reused["reused"]) == (record_id, "PASS", True), reused
        _agree_unavailable(a, reused, seat, "original_request_unavailable", "its original start body is not retained")

    recovered = _wave(a)
    assert recovered["continuable_seats"] == [offer] and "continuation_unavailable" not in recovered
    assert len(a.engine.posts) == 1


@pytest.mark.parametrize("stopped_wave", [True], indirect=True)
def test_reuse_without_the_attempt_returns_the_verdict_but_offers_no_stopped_seat(stopped_wave):
    a = stopped_wave
    first = _wave(a)
    record_id = first["record_id"]
    assert first["aggregate"] == "PASS" and not first["reused"]
    [offer] = first["continuable_seats"]
    assert len(a.engine.posts) == 1
    record = load_record(ledger_root(a.ctx), record_id)

    def evict(state):
        state.attempts = [row for row in state.attempts if row.review_record_id != record_id]
        return ReviewStateMutation(None, changed=True)

    update_state(a.data, evict)
    reused = _wave(a)
    assert (reused["record_id"], reused["aggregate"], reused["reused"]) == (record_id, "PASS", True)
    assert reused["rows"] == record["rows"] and reused["continuable_seats"] == []
    [missing] = reused["continuation_unavailable"]
    assert missing["reason"] == "roster_unavailable"
    assert all(missing[key] == offer[key] for key in ("seat_id", "operation_id", "run_id"))
    by_link = _call(a, review_reference=first["review_reference"])
    assert by_link["record_id"] == record_id and by_link["continuable_seats"] == []
    assert len(a.engine.posts) == 1 and not load_state(a.data).attempts
