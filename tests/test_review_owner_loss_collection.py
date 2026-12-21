"""After a Restart, the exact reference collection reads a seat's saved complete answer; owner death is no verdict.

The shape of a real sample (#2590 class): the server restarted while a commit wave was settling. Every
seat had already written its complete, bound producer response (``observability/calls/<op>_response``),
but the attempt rows were still in flight and its ledger rows still open, so the confirmed death of the
owning process failed the attempt; the write that records it keeps on each tokenless row the answer its
producer saved, read outside the state lock (#3813), where the rows once read ``process_local_review_worker_lost``.
``commit_reviewed`` with the returned ``review_reference`` (no disposition: the collection of that paid
gate, the same path an explicit ``continue_seats`` takes) then recovers those saved answers at $0: no
reviewer is asked again, the ledger settles with their verdict, and nothing is offered as a continuation (a
lost process left no engine stop to continue); once its author's task ended, the late pass does the same.
Only the API seats' model is scripted; the wave, retained sources, attempt rows, owner reconciliation and
collection are real.
"""
from __future__ import annotations

import json

import pytest


from ouroboros import review_ledger
from ouroboros.review_continuation import continuable_seats
from ouroboros.review_ledger import ledger_root, load_record
from ouroboros.review_state import ReviewStateMutation, load_state, update_state
from tests.test_receptive_commit_review import _git, _join, _commit
from tests.test_receptive_commit_review import author as _author

author = _author
DEAD_OWNER = 4_194_301


def _commit_text(a, **kwargs):
    outcome = {}
    _join(_commit(a, outcome, **kwargs))
    return outcome["result"]


def _restart_left_the_wave_open(a, record_id):
    """What the Restart left: the attempt and its ledger rows open under the dead owner, answers saved."""
    def reopen(state):
        attempt = state.attempts[-1]
        attempt.status, attempt.phase, attempt.late_result_pending = "reviewing", "late_wait", True
        attempt.review_owner_pid, attempt.finished_ts = DEAD_OWNER, ""
        for row in attempt.triad_raw_results:
            row.update(operation_state="in_flight", status="pending", late_result_pending=True)
            for key in ("error", "failure_code", "raw_text", "text", "verdict"):
                row.pop(key, None)
        return ReviewStateMutation(None, changed=True)
    update_state(a.data, reopen)

    def open_rows(record):
        for seat in record["rows"]:
            seat.update(status="pending", operation_state="in_flight")
        return {**record, "state": review_ledger.STATE_PENDING}
    review_ledger.revise_record(ledger_root(a.ctx), record_id, open_rows)


def _forget_this_process(a):
    """A new server process: nothing in memory replays the earlier wave (only the disk speaks)."""
    from ouroboros import delegate_custody, review_custody

    for name in ("_review_settled_attempts", "_review_pending_invocations"):
        setattr(a.ctx, name, {})
    with review_custody._ACTIVE_LOCK:
        review_custody._ACTIVE.clear()
        review_custody._NO_RESEND.clear()
    delegate_custody._CUSTODY.clear()


def test_a_reference_collection_after_a_restart_reads_the_saved_answers_and_offers_no_continuation(author):
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths

    a = author
    a.reviewer.release()
    head = _git(a.repo, "rev-parse", "HEAD")
    first = _commit_text(a)
    reference = json.JSONDecoder().raw_decode(first, first.index("{\"review_reference\""))[0]["review_reference"]
    record_id = reference["review_record_id"]
    asked = list(a.reviewer.rounds)
    assert sorted(asked) == ["m1", "m2"] and load_record(ledger_root(a.ctx), record_id)["verdict"]["aggregate"] == "PASS"

    _restart_left_the_wave_open(a, record_id)
    _forget_this_process(a)
    reconciled = reconcile_review_custody_after_confirmed_process_deaths(a.data, {DEAD_OWNER})
    attempt = load_state(a.data).attempts[-1]
    assert reconciled["reconciled"] and attempt.status == "failed", attempt
    assert not any(row.get("failure_code") for row in attempt.triad_raw_results), attempt.triad_raw_results
    lost = load_record(ledger_root(a.ctx), record_id)
    assert {seat["operation_state"] for seat in lost["rows"]} == {"in_flight"}  # the ledger never heard of the death
    assert continuable_seats(lost) == []  # owner death leaves nothing an engine could continue

    _git(a.repo, "add", "change.py")  # the handback unstaged the candidate; the reviewed bytes again
    collected = _commit_text(a, review_reference=reference)
    record = load_record(ledger_root(a.ctx), record_id)
    assert a.reviewer.rounds == asked, "the saved answers were read; no reviewer was asked again"
    assert record["state"] == "settled" and record["verdict"]["aggregate"] == "PASS", record["verdict"]
    assert {seat["status"] for seat in record["rows"]} == {"responded"}
    assert "continuable_seats" not in collected and _git(a.repo, "rev-parse", "HEAD") == head, collected


def test_a_dead_commit_authors_saved_answers_reach_its_late_mark_while_its_attempt_stays_failed(author):
    """#3813 R3(3): the same death of a commit wave's owner keeps each producer's saved answer on its tokenless row
    and the attempt failed, so its duty is owed. Once the author's task ended, the late pass settles the record from
    those answers and its ONE mark carries their verdict; no reviewer is asked again (base: each row read
    ``process_local_review_worker_lost``, the death owed no duty, and a late close failed both seats as lost workers
    while the ordinary reference still read their answers)."""
    from ouroboros import late_review_marks
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths
    from ouroboros.task_results import write_task_result

    a = author
    a.reviewer.release()
    first = _commit_text(a)
    reference = json.JSONDecoder().raw_decode(first, first.index("{\"review_reference\""))[0]["review_reference"]
    record_id = reference["review_record_id"]
    asked = list(a.reviewer.rounds)
    _restart_left_the_wave_open(a, record_id)
    _forget_this_process(a)
    assert reconcile_review_custody_after_confirmed_process_deaths(a.data, {DEAD_OWNER})["reconciled"]
    attempt = load_state(a.data).attempts[-1]
    assert (attempt.status, attempt.phase) == ("failed", "infra")
    assert not any(row.get("failure_code") for row in attempt.triad_raw_results), attempt.triad_raw_results
    [duty] = _owed(a.data).values()  # its rows kept an answer (``_kept_answer``): the death owes the wave its mark
    assert (duty["left_review"]["left"], duty["left_review"]["reason"]) == ("uncollected", "owner_ended")

    write_task_result(a.data, attempt.task_id, "completed", chat_id=7)
    assert late_review_marks.replay_owed_late_reviews(a.data)["settled"] == 1
    record = load_record(ledger_root(a.ctx), record_id)
    assert record["state"] == "settled" and record["verdict"]["aggregate"] == "PASS", record["verdict"]
    assert {seat["status"] for seat in record["rows"]} == {"responded"}
    [mark] = _late_marks(a.data)
    assert mark["review"]["outcome"]["verdict"] == "PASS", mark["review"]
    assert "confirmed dead" not in mark["text"] and "outcome unknown" not in mark["text"], mark["text"]
    assert a.reviewer.rounds == asked and load_state(a.data).attempts[-1].status == "failed"
    assert _owed(a.data) == {} and late_review_marks.replay_owed_late_reviews(a.data)["settled"] == 0


def _dead_owners_paid_wave(tmp_path, *, tool="commit_reviewed", answer="raw_text"):
    """A paid commit wave (``tool``) whose owner died with one seat answered (FAIL, kept as ``answer``: ``raw_text``,
    ``text``, or ``""`` for none) and one still running without a start token: the death closes the attempt."""
    from ouroboros.review_state import CommitAttemptRecord
    from tests.test_review_ledger import _facts, _raw

    for sub in ("logs", "locks", "state"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    raws = [_raw("s1", "m1"), _raw("s2", "m2", "pending", operation_state="in_flight", late_result_pending=True)]
    record = review_ledger.build_wave_record(_facts(raws, task_id="dead-author", pending=True), drive_root=tmp_path,
                                             surface="commit_gate" if tool == "commit_reviewed" else "change")
    review_ledger.write_record(tmp_path, record)
    fail = '[{"item": "bug", "verdict": "FAIL", "severity": "critical", "reason": "the amount is wrong"}]'
    rows = [{"slot_id": "s1", "model_id": "m1", "status": "ok" if answer else "error", "operation_id": "op-s1",
             "operation_state": "settled", "late_result_pending": False, **({answer: fail} if answer else {"error": "x"})},
            {"slot_id": "s2", "model_id": "m2", "status": "error", "operation_id": "op-s2", "operation_state": "in_flight",
             "late_result_pending": True}]
    update_state(tmp_path, lambda state: state.record_attempt(CommitAttemptRecord(
        ts="2026-12-01T10:00:00+00:00", commit_message="candidate", status="reviewing", phase="late_wait",
        task_id="dead-author", repo_key="/repo", tool_name=tool, attempt=1, paid=True,
        late_result_pending=True, review_retry_key="round-1", review_record_id=record.record_id,
        review_owner_pid=DEAD_OWNER, review_owner_session_id="gone", triad_raw_results=rows)))
    return record.record_id


def _owed(root):
    from ouroboros import store
    from ouroboros.late_review_marks import OWED_SET

    with store.open_store(root, write=False) as txn:
        return {key: row for key, row in txn.set_rows(OWED_SET).items() if "left_review" in row}


def test_a_death_that_closes_a_paid_wave_with_a_kept_answer_owes_its_mark_before_the_save(tmp_path, monkeypatch):
    """The death closes the attempt (its custody drops, so no later pass derives a duty from it): its duty is written
    first, under its dead owner, with what the death established (``owner_ended``); a refused write keeps the attempt
    held for the next pass. The mark follows the task's end, once, still stating the death's own fact, and a second
    pass places nothing."""
    from ouroboros import late_review_marks
    from ouroboros.chronicle_store import ChronicleStore, is_late_review_mark
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths
    from ouroboros.review_state import _attempt_has_active_review_custody
    from ouroboros.task_results import write_task_result

    _dead_owners_paid_wave(tmp_path)
    with monkeypatch.context() as refused:
        refused.setattr(late_review_marks, "owe_after_end", lambda *_a, **_k: False)
        assert reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {DEAD_OWNER})["reconciled"] == []
    assert _attempt_has_active_review_custody(load_state(tmp_path).attempts[-1]) and _owed(tmp_path) == {}

    assert reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {DEAD_OWNER})["reconciled"]
    closed = load_state(tmp_path).attempts[-1]
    assert (closed.status, closed.phase) == ("failed", "infra") and not _attempt_has_active_review_custody(closed)
    [duty] = _owed(tmp_path).values()
    assert (duty["left_review"]["left"], duty["left_review"]["reason"]) == ("uncollected", "owner_ended")
    assert duty["controller"]["pid"] == DEAD_OWNER

    write_task_result(tmp_path, "dead-author", "running", chat_id=1)
    assert late_review_marks.replay_owed_late_reviews(tmp_path)["settled"] == 0
    write_task_result(tmp_path, "dead-author", "completed", chat_id=1)
    assert late_review_marks.replay_owed_late_reviews(tmp_path)["settled"] == 1
    marks = [mark for mark in ChronicleStore(tmp_path).active_marks(None) if is_late_review_mark(mark)]
    assert len(marks) == 1 and marks[0]["review"]["outcome"]["verdict"] == "QUORUM_FAILED", marks  # one seat was lost
    [source] = _sources(tmp_path)
    assert (source["left"], source["reason"]) == ("uncollected", "owner_ended"), "the task's end rewrote no reason"
    assert _owed(tmp_path) == {} and late_review_marks.replay_owed_late_reviews(tmp_path)["settled"] == 0
    assert len([mark for mark in ChronicleStore(tmp_path).active_marks(None) if is_late_review_mark(mark)]) == 1


@pytest.mark.parametrize("owner", ["unknown", "dead"])
def test_a_death_closed_wave_whose_task_wrote_no_row_does_not_wait_for_one(tmp_path, monkeypatch, owner):
    """The duty an owner's death writes waits for its task's end; a wave whose task never wrote a row would wait for
    a terminal row forever. It follows the derived pass's rule: collected at $0 once the process that bought it is
    proven gone, left owed while that is unknown (a living task's row keeps it waiting: the test above). Its mark
    states what the death established, not the rule's own reason."""
    from ouroboros import late_review_marks, review_operation, store
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.late_review_marks import OWED_SET
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths

    _dead_owners_paid_wave(tmp_path)
    assert reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {DEAD_OWNER})["reconciled"]
    [duty_id] = _owed(tmp_path)
    monkeypatch.setattr(review_operation, "controller_state", lambda *_a, **_k: owner)
    late_review_marks.replay_owed_late_reviews(tmp_path)
    assert (list(_owed(tmp_path)) == [duty_id]) is (owner == "unknown")
    if owner == "dead":  # the buyer is gone; the mark is already listed without a room
        with store.open_store(tmp_path, write=False) as txn:
            assert not txn.set_rows(OWED_SET)
        [mark] = _late_marks(tmp_path)
        assert mark["room_id"] == ""
        source = json.loads(read_actor_source_bytes(tmp_path, "dead-author", mark["target_ref"]))
        assert (source["left"], source["reason"]) == ("uncollected", "owner_ended")
    else:
        assert _late_marks(tmp_path) == []


def _late_marks(root):
    from ouroboros.chronicle_store import ChronicleStore, is_late_review_mark

    return [mark for mark in ChronicleStore(root).active_marks(None) if is_late_review_mark(mark)]


def test_a_wave_its_author_left_and_its_owner_death_closed_owes_one_duty_and_one_mark(tmp_path):
    """A change wave its author left unwaited (its duty keyed attempt 0, as every change, result and skill author
    writer keys it), then its owner dies with an answer kept: the death's duty is the same duty, so the task's end
    brings ONE mark."""
    from ouroboros import late_review_marks, review_pause
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths
    from ouroboros.task_results import write_task_result

    record_id = _dead_owners_paid_wave(tmp_path, tool="review_change")
    assert review_pause._owe_left_review({"surface": "change", "task_id": "dead-author", "attempt": 0,
                                          "record_id": record_id, "retry_key": "round-1", "unknown_seats": 0,
                                          "left": "unwaited", "drive_root": str(tmp_path), "canonical_root": str(tmp_path),
                                          "msg_id": "change-review-settled:t"})
    assert reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {DEAD_OWNER})["reconciled"]
    assert len(_owed(tmp_path)) == 1
    write_task_result(tmp_path, "dead-author", "completed", chat_id=1)
    late_review_marks.replay_owed_late_reviews(tmp_path)
    late_review_marks.replay_owed_late_reviews(tmp_path)
    assert len(_late_marks(tmp_path)) == 1


@pytest.mark.parametrize("tool", ["review_change", "review_result", "review_skill"])
def test_a_held_wave_whose_record_file_is_absent_gets_one_mark_and_closes_as_infrastructure(tmp_path, tool):
    """A change, result or skill row that names a panel record whose file is absent, still ``reviewing`` and held
    because nobody reconciled its dead owner: while its task runs nothing is marked and the row stays held; once the
    task ended the derived pass places its ONE mark, named by that record (attempt 0), and the row closes as
    infrastructure with its payment kept; a further pass adds nothing."""
    from ouroboros import late_review_marks
    from ouroboros.review_state import _attempt_has_active_review_custody
    from ouroboros.task_results import write_task_result

    record_id = _dead_owners_paid_wave(tmp_path, tool=tool)
    review_ledger.record_path(tmp_path, record_id).unlink()
    write_task_result(tmp_path, "dead-author", "running", chat_id=1)
    late_review_marks.replay_owed_late_reviews(tmp_path)
    assert _late_marks(tmp_path) == [] and _attempt_has_active_review_custody(load_state(tmp_path).attempts[-1])
    write_task_result(tmp_path, "dead-author", "completed", chat_id=1)
    late_review_marks.replay_owed_late_reviews(tmp_path)
    late_review_marks.replay_owed_late_reviews(tmp_path)
    [mark] = _late_marks(tmp_path)
    assert (mark["review"]["subject"]["attempt"], mark["review"]["subject"]["record_id"]) == (0, record_id)
    row = load_state(tmp_path).attempts[-1]
    assert (row.status, row.phase, row.paid) == ("failed", "infra", True) and not _attempt_has_active_review_custody(row)


@pytest.mark.parametrize("answer", ["raw_text", "text", ""])
def test_owner_death_owes_a_duty_for_an_answer_kept_as_the_projection_reads_it(tmp_path, answer):
    """A seat answer kept only in ``text`` is an answer, as the seat projection reads it: the death owes its duty; a
    wave that kept nothing owes none."""
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths

    _dead_owners_paid_wave(tmp_path, answer=answer)
    assert reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {DEAD_OWNER})["reconciled"]
    assert len(_owed(tmp_path)) == (1 if answer else 0)


@pytest.mark.parametrize("typed, extra, owes", [
    ([{"item": "bug", "verdict": "FAIL", "severity": "critical", "seat_id": "s1", "reason": "defect"}], {}, 1),
    ([], {}, 0),  # blank, nothing typed: no answer
    ([{"item": "bug", "verdict": "FAIL", "severity": "critical", "seat_id": "s2", "reason": "defect"}], {}, 0),  # a foreign seat's item
    ([{"item": "bug", "verdict": "FAIL", "severity": "critical", "seat_id": "s1", "reason": "defect"}],
     {"outcome": {"parts": ["change"]}}, 0),  # a modern row speaks through its outcome, never through a typed list
], ids=["own_typed_critical", "blank", "foreign_seat", "modern_outcome"])
def test_owner_death_owes_a_duty_for_a_historical_typed_critical_of_its_own_seat_only(tmp_path, typed, extra, owes):
    """#3813 finding 6: an older body's seat with a blank ``raw_text`` that spoke only through typed critical items
    naming itself is an answer as the seat projection reads it (``_left_seat``): the owner's death owes its duty and
    the task's end brings its one mark, at $0. A blank row, an item naming another seat, and a modern row (outcome)
    owe none."""
    from ouroboros import late_review_marks
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths
    from ouroboros.task_results import write_task_result
    from tests.launcher_network_guard import deny_real_network

    with deny_real_network() as attempts:
        record_id = _dead_owners_paid_wave(tmp_path)

        def amend(state):
            state.attempts[0].triad_raw_results[0].update(status="responded", raw_text="", critical_findings=typed, **extra)
            return ReviewStateMutation(None, changed=True)
        update_state(tmp_path, amend)

        def pending(record):  # the ledger still holds the seat open, as the dead wave left it
            record["rows"][0].update(status="pending", operation_state="in_flight", operation_id="op-s1")
            record["rows"][0].pop("answers", None)
            return record
        review_ledger.revise_record(tmp_path, record_id, pending)
        assert reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {DEAD_OWNER})["reconciled"]
        assert len(_owed(tmp_path)) == owes
        write_task_result(tmp_path, "dead-author", "completed", chat_id=1)
        late_review_marks.replay_owed_late_reviews(tmp_path)
        late_review_marks.replay_owed_late_reviews(tmp_path)
        assert len(_late_marks(tmp_path)) == owes
    assert not attempts


def test_an_owner_death_duty_waits_while_a_recorded_continue_runs(tmp_path):
    """The duty an owner's death writes follows the derived rule alone: its task ended but a recorded Continue of it
    still runs, so nothing is placed; once the chain ended, its one mark is."""
    from ouroboros import late_review_marks
    from ouroboros.owner_continue import binding_sha
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths
    from ouroboros.task_results import write_task_result

    _dead_owners_paid_wave(tmp_path)
    assert reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {DEAD_OWNER})["reconciled"]
    binding = {"predecessor_task_id": "dead-author", "successor_task_id": "continuing-author"}
    write_task_result(tmp_path, "dead-author", "completed", chat_id=1, continued_by={
        "successor_task_id": "continuing-author", "binding": binding, "binding_sha256": binding_sha(binding),
        "state": "admitted"})
    write_task_result(tmp_path, "continuing-author", "running", chat_id=1)
    assert late_review_marks.replay_owed_late_reviews(tmp_path)["settled"] == 0 and _late_marks(tmp_path) == []
    write_task_result(tmp_path, "continuing-author", "completed", chat_id=1)
    assert late_review_marks.replay_owed_late_reviews(tmp_path)["settled"] == 1 and len(_late_marks(tmp_path)) == 1


def test_a_publication_with_no_proven_room_is_placed_once_its_room_is_proven(tmp_path):
    """An already listed roomless mark moves once to the proven room, retaining its source and its release."""
    from ouroboros import late_review_marks, store
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.chronicle import _memory_read
    from tests.test_late_review_marks import _ctx, _release

    _dead_owners_paid_wave(tmp_path)
    assert reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {DEAD_OWNER})["reconciled"]
    late_review_marks.replay_owed_late_reviews(tmp_path)  # the task wrote no row: its buyer is gone, no room proven
    with store.open_store(tmp_path, write=False) as txn:
        assert not txn.set_rows(late_review_marks.OWED_SET)
    [unplaced] = _late_marks(tmp_path)
    reader = _ctx(tmp_path, "direct-reader", direct=True)
    assert unplaced["room_id"] == "" and "Without a room: 1" in _memory_read(reader, room_id="late_reviews")
    assert "the amount is wrong" in _memory_read(reader, source_ref=unplaced["target_ref"])
    write_task_result(tmp_path, "dead-author", "completed", chat_id=1)
    assert late_review_marks.replay_owed_late_reviews(tmp_path)["settled"] == 0  # placement, not another publication
    late_review_marks.replay_owed_late_reviews(tmp_path)
    [mark] = _late_marks(tmp_path)
    assert (mark["room_id"], mark["id"], mark["target_ref"]) == ("1", unplaced["id"], unplaced["target_ref"])
    [placement] = ChronicleStore(tmp_path).targeting(mark["id"], ("mark_place",))
    assert placement["room_id"] == "1" and "Without a room:" not in _memory_read(reader, room_id="late_reviews")
    assert _release(tmp_path, mark["id"], direct=True)["ok"]
    late_review_marks.replay_owed_late_reviews(tmp_path)
    assert _late_marks(tmp_path) == [] and "the amount is wrong" in _memory_read(reader, source_ref=mark["target_ref"])


# --- one wave, one identity: its panel record when it has one, else its attempt number ---------------------------

def _purchase(root, number, *, record=True, status="reviewing", owner=0):
    """Another purchase of the dead author's retry key (``round-1``): attempt ``number``, bound to a record of its own
    (``record``) or to none, its one seat answered; ``owner`` its review owner process (0: none). Returns its record id."""
    from ouroboros.review_state import CommitAttemptRecord
    from tests.test_review_ledger import _facts, _raw

    record_id = ""
    if record:
        wave = review_ledger.build_wave_record(_facts([_raw("s1", "m1", "pending", operation_id=f"op-{number}",
                                                            operation_state="in_flight")], task_id="dead-author", pending=True),
                                               drive_root=root, surface="change")
        review_ledger.write_record(root, wave)
        record_id = wave.record_id
    update_state(root, lambda state: state.record_attempt(CommitAttemptRecord(
        ts=f"2026-12-0{number}T10:00:00+00:00", commit_message="candidate", status=status, phase="review",
        task_id="dead-author", repo_key="/repo", tool_name="review_change", attempt=number, paid=True,
        review_retry_key="round-1", review_record_id=record_id, review_owner_pid=owner,
        review_owner_session_id="gone" if owner else "", triad_raw_results=[
            {"slot_id": "s1", "model_id": "m1", "status": "ok", "operation_id": f"op-{number}",
             "operation_state": "settled", "late_result_pending": False, "raw_text": "[]"}])))
    return record_id


def _attempt(root, number):
    return next(row for row in load_state(root).attempts if row.attempt == number)


def _sources(root):
    from ouroboros.artifacts import read_actor_source_bytes

    return [json.loads(read_actor_source_bytes(root, "dead-author", mark["target_ref"])) for mark in _late_marks(root)]


def test_a_recordless_purchases_owner_death_duty_reads_that_purchase_never_a_later_recorded_one(tmp_path):
    """The duty an owner's death writes for a purchase that formed no record names it by its attempt number: its kept
    answer is published, never a later purchase of the same retry key its author collected under a record of its own,
    which stays as it was."""
    from ouroboros import late_review_marks
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths
    from ouroboros.task_results import write_task_result

    _dead_owners_paid_wave(tmp_path, tool="review_change")
    update_state(tmp_path, lambda state: setattr(state.attempts[-1], "review_record_id", ""))
    assert reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {DEAD_OWNER})["reconciled"]
    _purchase(tmp_path, 2, status="reviewed")
    collected = _attempt(tmp_path, 2)
    write_task_result(tmp_path, "dead-author", "completed", chat_id=1)
    late_review_marks.replay_owed_late_reviews(tmp_path)
    [source] = _sources(tmp_path)
    assert source["attempt_row"]["attempt"] == 1 and source["seats"][0]["raw_text"].startswith('[{"item": "bug"')
    assert _attempt(tmp_path, 2) == collected


def test_two_recordless_purchases_an_owner_death_closes_owe_two_duties_and_two_marks(tmp_path):
    """Two purchases of one retry key that formed no record are two waves, each its attempt number: the death that
    closes both owes two duties, and the task's end places two marks."""
    from ouroboros import late_review_marks
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths
    from ouroboros.task_results import write_task_result

    _dead_owners_paid_wave(tmp_path, tool="review_change")
    update_state(tmp_path, lambda state: setattr(state.attempts[-1], "review_record_id", ""))
    _purchase(tmp_path, 2, record=False, owner=DEAD_OWNER)
    assert len(reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {DEAD_OWNER})["reconciled"]) == 2
    assert len(_owed(tmp_path)) == 2
    write_task_result(tmp_path, "dead-author", "completed", chat_id=1)
    for _ in range(2):
        late_review_marks.replay_owed_late_reviews(tmp_path)
    assert sorted(source["attempt_row"]["attempt"] for source in _sources(tmp_path)) == [1, 2]


@pytest.mark.parametrize("first", ["placed_mark", "kept_publication", "owner_death"])
def test_a_wave_both_the_derived_pass_and_its_owner_death_reach_gets_one_mark(tmp_path, monkeypatch, first):
    """The derived pass and an owner's death key one wave alike: whether the pass placed its mark, or kept its
    publication owed, with the row still held when the death closed it, or the death came first, ONE mark."""
    from ouroboros import late_review_marks
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths
    from ouroboros.review_state import _attempt_has_active_review_custody
    from ouroboros.task_results import write_task_result

    def refused(*_args, **_kwargs):
        raise RuntimeError("the attempt row's close was refused")

    _dead_owners_paid_wave(tmp_path, tool="review_change")
    write_task_result(tmp_path, "dead-author", "completed", chat_id=1)
    if first != "owner_death":
        with monkeypatch.context() as held:
            if first == "placed_mark":
                held.setattr("ouroboros.tools.review_change_custody.settle_collected_attempt", refused)
            else:
                held.setattr(late_review_marks, "_publish", lambda _root, mark_id, _facts: late_review_marks.LateReviewMark(
                    "failed", mark_id))
            late_review_marks.replay_owed_late_reviews(tmp_path)
        assert _attempt_has_active_review_custody(_attempt(tmp_path, 1))
        assert len(_late_marks(tmp_path)) == int(first == "placed_mark")
    assert reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {DEAD_OWNER})["reconciled"]
    for _ in range(2):
        late_review_marks.replay_owed_late_reviews(tmp_path)
    assert len(_late_marks(tmp_path)) == 1


def test_a_publication_kept_owed_for_one_purchase_never_hides_a_later_purchase(tmp_path, monkeypatch):
    """A publication kept owed names its own purchase (attempt 0, by its record): a later purchase of the same retry key
    whose author can no longer collect it is derived and placed while the first one's publication still waits."""
    from ouroboros import late_review_marks, store
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths
    from ouroboros.review_state import _attempt_has_active_review_custody
    from ouroboros.task_results import write_task_result

    def owed_rows():
        with store.open_store(tmp_path, write=False) as txn:
            return txn.set_rows(late_review_marks.OWED_SET)

    _dead_owners_paid_wave(tmp_path, tool="review_change")
    assert reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {DEAD_OWNER})["reconciled"]
    write_task_result(tmp_path, "dead-author", "completed", chat_id=1)
    publish = late_review_marks._publish
    with monkeypatch.context() as busy:
        busy.setattr(late_review_marks, "_publish", lambda _root, mark_id, _facts: late_review_marks.LateReviewMark(
            "failed", mark_id))
        late_review_marks.replay_owed_late_reviews(tmp_path)
    [(kept, row)] = owed_rows().items()
    assert row["record"]["subject"]["attempt"] == 0
    later = _purchase(tmp_path, 2)
    monkeypatch.setattr(late_review_marks, "_publish", lambda root, mark_id, facts: (
        late_review_marks.LateReviewMark("failed", mark_id) if mark_id == kept else publish(root, mark_id, facts)))
    late_review_marks.replay_owed_late_reviews(tmp_path)
    assert [mark["review"]["subject"]["record_id"] for mark in _late_marks(tmp_path)] == [later]
    assert list(owed_rows()) == [kept] and not _attempt_has_active_review_custody(_attempt(tmp_path, 2))
