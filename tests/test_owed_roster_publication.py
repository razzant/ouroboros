"""A dead owner's owed late publication keeps its roster through ledger compaction (#3813, K4).

A confirmed owner death closes a paid wave with its answers kept, but the duty written after the end
(``review_owner_custody._owe_closed_waves``) carries identifiers only: the roster those answers live in
stays compaction-proof (``owed_roster_publication``) until the owed publication closes the attempt row,
and only then is the old roster compacted again. An ordinary failed paid wave no review is expected of
compacts as before, and a Pause duty kept by ``replace=False`` owes the same roster.
"""
from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

import pytest

from ouroboros import review_pause
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.review_owner_custody import _owe_closed_waves
from ouroboros.review_state import (
    AdvisoryReviewState,
    CommitAttemptRecord,
    load_state,
    save_state,
    update_state,
)
from ouroboros.review_state_custody import _attempt_review_roster_rows, _strip_attempt_heavy_payload
from ouroboros.review_state_records import _merge_attempt

TASK = "owed-roster-author"
RETRY = "commit_review:owed-roster-1"
ANSWER = "kept answer: the seam is fragile"


def _data(tmp_path):
    for sub in ("logs", "locks", "state"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    return tmp_path


def _roster(answer=ANSWER):
    row = {"slot_id": "slot-api", "model": "m-review", "status": "error", "operation_id": "op-1",
           "operation_state": "settled", "late_result_pending": False, "parts": ["change"],
           "failure_code": "process_local_review_worker_lost", "cost_usd": 0.0, "usage": {}}
    if answer is not None:
        row["raw_text"] = answer
    return [row]


def _dead_world(tmp_path, *, roster):
    """A paid commit wave exactly as a confirmed owner death closed it: failed infra, custody gone, its seats'
    settled answers kept on the row — the state the duty writer and compaction both see."""
    root = _data(tmp_path)
    save_state(root, AdvisoryReviewState(attempts=[CommitAttemptRecord(
        ts="2026-12-19T00:00:00Z", commit_message="paid review", status="failed", phase="infra",
        block_reason="infra_failure", task_id=TASK, tool_name="commit_reviewed", attempt=1, paid=True,
        review_retry_key=RETRY, review_owner_pid=424242, triad_raw_results=roster)]))
    return root


def _wave_row(root):
    return next(row for row in load_state(root).attempts if row.task_id == TASK)


def _duty_rows(root):
    from ouroboros import store
    from ouroboros.late_review_marks import OWED_SET

    with store.open_store(root, write=False) as txn:
        return {key: row for key, row in txn.set_rows(OWED_SET).items() if "left_review" in row}


def _discharge(root, duty):
    from ouroboros import store
    from ouroboros.late_review_marks import OWED_SET

    with store.open_store(root, write=True) as txn:
        txn.delete_row(OWED_SET, review_pause._left_mark_id(duty))


def _paid_noise(root, count, first=0):
    """Later paid review attempts: preserved rows the window cannot evict, so the old wave slides out of it."""

    def add(state):
        for index in range(count):
            state.record_attempt(CommitAttemptRecord(
                ts=f"2026-12-19T01:{first + index:02d}:00Z", commit_message="noise", status="reviewed",
                task_id=f"noise-{first + index}", tool_name="commit_reviewed", attempt=1, paid=True,
                review_retry_key=f"commit_review:noise-{first + index}"))

    update_state(root, add)


def _pin_the_duty(root):
    """The death path's own call, under the review-state lock exactly as its caller holds it."""

    def pin(state):
        row = next(item for item in state.attempts if item.task_id == TASK)
        assert _owe_closed_waves(root, [row]) is True

    update_state(root, pin)


def test_an_owed_roster_survives_fifty_newer_attempts_until_its_publication_closes_it(tmp_path, monkeypatch):
    root = _dead_world(tmp_path, roster=_roster())
    _pin_the_duty(root)

    [duty_row] = _duty_rows(root).values()
    duty = duty_row["left_review"]
    assert duty["retry_key"] == RETRY and duty["left"] == "uncollected"
    assert not any(key in duty for key in ("rows", "seats", "triad_raw_results"))  # identifiers only
    row = _wave_row(root)
    assert row.owed_roster_publication is True and row.triad_raw_results[0]["raw_text"] == ANSWER

    _paid_noise(root, 51)  # fifty-one newer paid attempts push the wave outside the newest-50 window
    row = _wave_row(root)
    assert row.owed_roster_publication is True and row.raw_stripped is False
    assert _attempt_review_roster_rows(row) and row.triad_raw_results[0]["raw_text"] == ANSWER

    # The author's task ended; the maintenance sweep publishes the real answers and closes the duty.
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.task_results import write_task_result

    write_task_result(root, TASK, "completed")
    published = []
    monkeypatch.setattr("ouroboros.late_review_marks.publish_late_review",
                        lambda root_, mark: published.append(mark) or SimpleNamespace(status="saved"))
    report = replay_owed_late_reviews(root)
    assert report["settled"] == 1 and not _duty_rows(root)

    [mark] = published
    assert "per-seat attempt details are unavailable" not in mark["lines"][0]
    assert "each seat's recorded state follows" in mark["lines"][0]
    source = json.loads(read_actor_source_bytes(root, str(mark["task_id"]), mark["source_ref"]))
    assert [seat["raw_text"] for seat in source["seats"]] == [ANSWER]  # the room's retained source, not a gap

    # Only now the old roster is compacted again: the row keeps its accounting, drops its payload.
    assert _wave_row(root).owed_roster_publication is False
    _paid_noise(root, 1, first=100)
    row = _wave_row(root)
    assert row.raw_stripped is True and _attempt_review_roster_rows(row) == []
    assert row.paid is True  # accounting facts survive the strip by design


def test_an_ordinary_failed_wave_no_review_is_expected_of_compacts_as_before(tmp_path):
    root = _dead_world(tmp_path, roster=_roster(answer=None))
    _pin_the_duty(root)
    assert not _duty_rows(root)  # no seat kept an answer: nothing is owed
    assert _wave_row(root).owed_roster_publication is False

    _paid_noise(root, 51)
    row = _wave_row(root)
    assert row.raw_stripped is True and _attempt_review_roster_rows(row) == []


def test_a_kept_pause_duty_does_not_block_the_pin(tmp_path):
    from ouroboros.late_review_marks import owe_after_end

    root = _dead_world(tmp_path, roster=_roster())
    pause = {"surface": "commit", "task_id": TASK, "retry_key": RETRY, "attempt": 1, "record_id": "",
             "left": "wait_only", "drive_root": str(root), "canonical_root": str(root)}
    assert owe_after_end(root, review_pause._left_mark_id(pause), {"left_review": pause, "controller": None})
    _pin_the_duty(root)

    [duty_row] = _duty_rows(root).values()
    assert duty_row["left_review"]["left"] == "wait_only"  # the earlier duty is kept, not replaced
    row = _wave_row(root)
    assert row.owed_roster_publication is True

    _paid_noise(root, 51)
    row = _wave_row(root)
    assert row.raw_stripped is False and row.triad_raw_results[0]["raw_text"] == ANSWER


def test_a_pinned_roster_survives_a_forced_restrip_and_a_late_merge(tmp_path):
    root = _dead_world(tmp_path, roster=_roster())
    _pin_the_duty(root)
    row = _wave_row(root)

    _strip_attempt_heavy_payload(row, force=True)  # a forced late merge must not resurrect or erase it
    assert row.raw_stripped is False and row.triad_raw_results[0]["raw_text"] == ANSWER

    incoming = CommitAttemptRecord(
        ts="2026-12-19T02:00:00Z", commit_message="late terminal", status="failed", task_id=TASK,
        tool_name="commit_reviewed", attempt=1, paid=True, review_retry_key=RETRY)
    merged = _merge_attempt(load_state(root).attempts[0], incoming)
    assert merged.owed_roster_publication is True  # a later terminal merge keeps the pin
    assert merged.triad_raw_results[0]["raw_text"] == ANSWER


# An author's own duty pins the same roster (N1): a wave that returned whole while a stopped seat's words did not read
# in time owes that read (``left="stop_read"``), and a mail-left or unread duty owes the wave's mark. The wave's row is
# settled, so no active custody protects it; only the pin, set once the duty is written, keeps its roster.


def _returned_whole(tmp_path, monkeypatch):
    """A ``review_change`` wave that returned whole, its author ended: seat ``t1`` stopped and its run's whole output did
    not read in time (its receipt keeps ``retry: transient``), seat ``cpl`` answered; the attempt row is settled. The
    engine serves the stop's words on the next read."""
    from tests import test_late_review_return as late
    from tests._terminal_answer_pair import B_PATH, meta, transient

    t1, cpl = late._seat("t1", session=True, reason=late.WORDS["t1"]), late._seat("cpl", "coupling")
    world = late._world(tmp_path, monkeypatch, [t1, cpl])
    late._started_runs(world.root, t1, ["run-t1"])
    whole = f"{late.WORDS['t1']}: auth_token = {late.SECRET} near lock.py:2. " + "Other notes stay advisory. " * 12 + late.TAIL
    detail = {"summary": {"state": "cancelled", "outputConformance": "",
                          "failure": {"code": "run_cancelled", "safeMessage": "The run was cancelled"}},
              "primaryOutput": meta(B_PATH, whole, preview=whole[:40])}
    engine = late._StopEngine(detail, [transient("the stop's artifact"), whole.encode()])
    usage = {"delegated_run_started": True, "delegated_run_id": "run-t1"}
    late._stopped_seat_receipt(world.root, t1, engine, "run-t1", usage)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda **_: engine)
    owed = {"partial": True, "votes": False, "retry": "transient", "gap": "the artifact did not answer"}
    stopped = {**t1.row, "status": "error", "operation_state": "settled", "late_result_pending": False,
               "failure_code": "review_run_cancelled", "usage": {**usage, "partial_output": owed}}
    answered = {**cpl.row, "status": "ok", "operation_state": "settled", "late_result_pending": False, "raw_text": cpl.text}

    def settle(state):
        [row] = state.attempts
        row.status, row.phase, row.late_result_pending = "reviewed", "reviewed", False
        row.triad_raw_results, row.scope_raw_result = [stopped], answered

    update_state(world.root, settle)
    world.engine, world.stopped = engine, stopped
    return world, late


def _author_row(root):
    from tests.test_late_review_return import TASK as LATE_TASK

    return next(row for row in load_state(root).attempts if row.task_id == LATE_TASK)


def _owe(world, late, left):
    """The author's duty as its own writer leaves it: the whole return's stop read, a mail-left wait, an unread outcome."""
    ctx = SimpleNamespace(task_id=late.TASK, drive_root=world.root, _review_detached_operations=[])
    if left == "stop_read":  # the whole return's own call: no wait left, a stop's words still owed
        review_pause.bind_wave_settlement(ctx, {"record_id": late.RECORD, "state": "settled"}, surface="change",
                                          retry_key=late.WAVE, durable=True, seats=[world.stopped])
    elif left == "unread":
        assert review_pause.owe_unwaited_review(ctx, surface="change", retry_key=late.WAVE, record_id=late.RECORD,
                                                left="unread")
    else:  # mail-left, as ``watch_left_review`` writes it
        assert review_pause._owe_left_review({
            "surface": "change", "task_id": late.TASK, "attempt": 0, "record_id": late.RECORD, "retry_key": late.WAVE,
            "msg_id": "change-review-settled:mail", "unknown_seats": 0, "continued": [],
            "drive_root": str(world.root), "canonical_root": str(world.root)})
    duties = [row["left_review"].get("left") for row in _duty_rows(world.root).values()]
    assert duties == [None if left == "mail_left" else left]


@pytest.mark.parametrize("left", ["stop_read", "mail_left", "unread"])
def test_an_authors_owed_duty_keeps_a_settled_waves_roster_until_its_stop_words_reach_the_room(tmp_path, monkeypatch, left):
    """N1: the duty pins the settled row it names; fifty-one newer paid attempts leave its roster, the replay reads the
    stopped reviewer's words once, masked and voting nothing, never the compacted gap, and only then the pin ends (base:
    no author writer pinned, the roster was stripped and the mark said "compacted" for good)."""
    world, late = _returned_whole(tmp_path, monkeypatch)
    _owe(world, late, left)
    row = _author_row(world.root)
    assert row.owed_roster_publication is True and (row.status, row.phase) == ("reviewed", "reviewed")

    _paid_noise(world.root, 51)
    row = _author_row(world.root)
    assert row.raw_stripped is False and _attempt_review_roster_rows(row), "the owed roster was compacted"

    late._pass(world)
    assert world.report["settled"] == 1 and not _duty_rows(world.root), world.report
    [mark] = late._late_marks(world.root)
    texts, sources = late._seen(world)
    shown = late._shown(texts, sources)
    assert "compacted" not in shown and "keeps no seat roster" not in shown
    [body] = map(json.loads, sources["alpha"])
    [seat] = [found for found in body["seats"] if found["slot_id"] == "t1"]
    words = seat["usage"]["partial_output"]
    assert (words["partial"], words["votes"]) == (True, False) and "retry" not in words, words
    assert words["text"].startswith(late.WORDS["t1"]) and words["text"].endswith(late.TAIL) and "REDACTED" in words["text"]
    assert late._outcome(mark).get("verdict") != "FAIL"
    late._no_secret(texts, sources)
    assert world.engine.calls.count(("artifact", "run-t1")) == 1 and world.engine.served == []
    assert _author_row(world.root).owed_roster_publication is False  # released with the publication that closed it

    calls = list(world.engine.calls)
    late._pass(world)
    assert world.engine.calls == calls and [found["id"] for found in late._late_marks(world.root)] == [mark["id"]]


def test_a_refused_duty_or_a_missing_row_sets_no_pin_and_creates_no_row(tmp_path, monkeypatch):
    root = _dead_world(tmp_path, roster=_roster())
    duty = {"surface": "commit", "task_id": TASK, "retry_key": RETRY, "attempt": 1, "record_id": "", "left": "stop_read",
            "unknown_seats": 0, "drive_root": str(root), "canonical_root": str(root)}
    monkeypatch.setattr("ouroboros.late_review_marks.owe_after_end", lambda *_a, **_k: False)
    assert review_pause._owe_left_review(duty) is False
    assert _wave_row(root).owed_roster_publication is False
    monkeypatch.undo()

    before = [(row.task_id, row.status, row.phase) for row in load_state(root).attempts]
    assert review_pause._owe_left_review({**duty, "retry_key": "commit_review:no-such-wave"}) is True
    assert [(row.task_id, row.status, row.phase) for row in load_state(root).attempts] == before
    assert _wave_row(root).owed_roster_publication is False

    assert review_pause._owe_left_review(duty) is True
    row = _wave_row(root)
    assert row.owed_roster_publication is True and (row.status, row.phase, row.block_reason) == (
        "failed", "infra", "infra_failure")  # a failed attempt stays failed: the pin restores no authority


def test_a_duty_the_busy_owed_store_refused_rechecks_its_pin_after_a_release(tmp_path, monkeypatch):
    from ouroboros import late_review_marks, review_state
    from ouroboros.review_owner_custody import release_duty_roster

    root = _dead_world(tmp_path, roster=_roster())
    owe, unlock = late_review_marks.owe_after_end, review_state.release_review_state_lock
    calls, cleared = [], []

    def busy_once(*args, **kwargs):
        calls.append(_wave_row(root).owed_roster_publication)
        return len(calls) > 1 and owe(*args, **kwargs)

    def release_between_writes(*args):
        unlock(*args)
        if calls == [True] and not cleared:
            cleared.append(True)
            release_duty_roster(_base_duty(root))
            assert _wave_row(root).owed_roster_publication is False

    monkeypatch.setattr(late_review_marks, "owe_after_end", busy_once)
    monkeypatch.setattr(review_state, "release_review_state_lock", release_between_writes)
    assert review_pause._owe_left_review(_base_duty(root)) is True and calls == [True, True]
    assert cleared == [True]
    assert len(_duty_rows(root)) == 1 and _wave_row(root).owed_roster_publication is True


def test_the_pin_stays_while_another_duty_names_the_wave_and_ends_with_the_last(tmp_path):
    from ouroboros.review_owner_custody import release_owed_roster

    root = _dead_world(tmp_path, roster=_roster())
    base = {"surface": "commit", "task_id": TASK, "retry_key": RETRY, "attempt": 1, "record_id": "", "left": "unwaited",
            "unknown_seats": 0, "drive_root": str(root), "canonical_root": str(root)}
    chosen = {**base, "continued": ["op-2"]}
    assert review_pause._owe_left_review(base) and review_pause._owe_left_review(chosen)
    assert len(_duty_rows(root)) == 2 and _wave_row(root).owed_roster_publication is True

    _discharge(root, chosen)
    release_owed_roster(chosen, _wave_row(root))  # the chosen continuation's publication closed; the base still owes
    assert _wave_row(root).owed_roster_publication is True
    _paid_noise(root, 51)
    assert _wave_row(root).raw_stripped is False

    release_owed_roster(base, _wave_row(root))  # asked before its own duty is discharged: nothing ends yet
    assert _wave_row(root).owed_roster_publication is True
    _discharge(root, base)
    release_owed_roster(base, _wave_row(root))
    assert _wave_row(root).owed_roster_publication is False


def test_a_retired_unread_duty_ends_its_pin(tmp_path, monkeypatch):
    root = _dead_world(tmp_path, roster=_roster())
    monkeypatch.setattr("ouroboros.config.DATA_DIR", root)
    ctx = SimpleNamespace(task_id=TASK, drive_root=root)
    assert review_pause.owe_unwaited_review(ctx, surface="commit", retry_key=RETRY, record_id="rl-unread",
                                            left="unread")
    assert _wave_row(root).owed_roster_publication is True
    assert review_pause.retire_unread_review(ctx, surface="commit", record_id="rl-unread") is True
    assert not _duty_rows(root) and _wave_row(root).owed_roster_publication is False


# Every discharge ends the pin (N1b): a selection rolled back by its failed writer, a duty the replay discharges without a
# close (a mark the room refused as ``invalid``), and an unrecorded selection ``ended_left_review`` collects; a collision
# or a publication kept owed keeps both the duty and the pin, as does any other duty still naming the wave.


def _chosen(root):
    """A pre-choice selection of the dead wave's seat, its continuation ``op-2``, as ``record_explicit_selection`` and
    ``owe_unwaited_review`` key it (record ``rec-1``, attempt 1; the legacy row binds by its attempt number)."""
    return {"surface": "commit", "task_id": TASK, "attempt": 1, "record_id": "rec-1", "retry_key": RETRY,
            "unknown_seats": 0, "left": "unwaited", "continued": ["op-2"], "selected_operations": ["op-2"],
            "drive_root": str(root), "canonical_root": str(root)}


def _choice_unrecorded(monkeypatch):
    monkeypatch.setattr("ouroboros.review_ledger.load_record", lambda *_a, **_k: {"record_id": "rec-1", "rows": []})


@pytest.mark.parametrize("other_duty", [False, True])
def test_a_selection_rolled_back_by_its_failed_writer_ends_its_pin_unless_another_duty_names_the_wave(
        tmp_path, monkeypatch, other_duty):
    from ouroboros.review_state_custody import record_explicit_selection

    root = _dead_world(tmp_path, roster=_roster())
    monkeypatch.setattr("ouroboros.config.DATA_DIR", root)
    _choice_unrecorded(monkeypatch)
    if other_duty:  # an earlier continuation of the same wave, still owed
        assert review_pause._owe_left_review({**_chosen(root), "continued": ["op-9"], "selected_operations": ["op-9"]})
    ctx = SimpleNamespace(task_id=TASK, drive_root=root)
    record = {"surface": "commit_gate", "record_id": "rec-1", "rows": [{"seat_id": "slot-api", "operation_id": "op-1"}]}
    choice = SimpleNamespace(rejoin=None, seat_id="slot-api", entry={"operation_id": "op-2"})
    pinned = []

    def writer(*_args):
        pinned.append(_wave_row(root).owed_roster_publication)
        raise RuntimeError("the choice was not recorded")

    with pytest.raises(RuntimeError):
        record_explicit_selection(ctx, root, record, SimpleNamespace(retry_key=RETRY, task_id=TASK), [choice], writer,
                                  attempt=1)
    assert pinned == [True]  # the selection's duty was written and pinned before its writer ran
    assert review_pause._left_mark_id(_chosen(root)) not in _duty_rows(root)  # rolled back
    assert len(_duty_rows(root)) == int(other_duty)
    assert _wave_row(root).owed_roster_publication is other_duty


def test_a_duty_discharged_without_a_close_ends_its_pin_and_a_kept_or_colliding_one_keeps_it(tmp_path, monkeypatch):
    from ouroboros.late_review_marks import _settle_owed, replay_owed_late_reviews
    from ouroboros.task_results import write_task_result

    root = _dead_world(tmp_path, roster=_roster())
    _pin_the_duty(root)
    write_task_result(root, TASK, "completed")
    status = {}
    monkeypatch.setattr("ouroboros.late_review_marks.publish_late_review",
                        lambda *_a: SimpleNamespace(status=status["now"]))
    for kept in ("conflict", "failed"):  # a mark-id collision, a publication kept owed: the duty stays, so the pin
        status["now"] = kept
        replay_owed_late_reviews(root)
        assert len(_duty_rows(root)) == 1 and _wave_row(root).owed_roster_publication is True, kept

    [(duty_id, row)] = _duty_rows(root).items()
    monkeypatch.setattr("ouroboros.review_pause.settle_left_review", lambda *_a, **_k: "memory_not_activated")
    assert _settle_owed(root, duty_id, row) == "waiting" and _wave_row(root).owed_roster_publication is True
    monkeypatch.undo()
    monkeypatch.setattr("ouroboros.late_review_marks.publish_late_review", lambda *_a: SimpleNamespace(status="invalid"))

    report = replay_owed_late_reviews(root)  # the room refused the mark: no close, yet the duty is discharged
    assert report["settled"] == 1 and not _duty_rows(root)
    row = _wave_row(root)
    assert row.owed_roster_publication is False and (row.status, row.phase) == ("failed", "infra")
    _paid_noise(root, 51)
    assert _wave_row(root).raw_stripped is True  # compaction's again


def test_an_unrecorded_selection_collected_after_its_author_ended_ends_its_pin(tmp_path, monkeypatch):
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.task_results import write_task_result

    root = _dead_world(tmp_path, roster=_roster())
    _choice_unrecorded(monkeypatch)
    duty = _chosen(root)
    assert review_pause._owe_left_review(duty) and _wave_row(root).owed_roster_publication is True

    assert review_pause.ended_left_review(duty) == "collected"  # the choice never landed: nothing to publish
    assert _duty_rows(root) and _wave_row(root).owed_roster_publication is True  # still owed until it is discharged
    write_task_result(root, TASK, "completed")
    assert replay_owed_late_reviews(root)["settled"] == 1 and not _duty_rows(root)
    assert _wave_row(root).owed_roster_publication is False


# One invariant at the write and at the discharge (#3813): a row is pinned while an owed ``left_review`` duty names that
# very row. The pin is saved before its duty, both under the row's review-state lock, and a release reads the duties
# under that lock; a publication discharges or freezes only the version of the duty it was composed from.


def _base_duty(root, **changed):
    return {"surface": "commit", "task_id": TASK, "retry_key": RETRY, "attempt": 1, "record_id": "", "left": "unwaited",
            "unknown_seats": 0, "drive_root": str(root), "canonical_root": str(root), **changed}


def _refuse_late_marks(patch, error):
    """The chronicle's one writer fails on a late mark alone, as ``error(records)`` raises it."""
    from ouroboros.chronicle_store import ChronicleStore, is_late_review_mark

    publish = ChronicleStore.publish

    def refusing(self, records, *args, **kwargs):
        records = list(records)
        if any(is_late_review_mark(record) for record in records):
            raise error(records)
        return publish(self, records, *args, **kwargs)

    patch.setattr(ChronicleStore, "publish", refusing)


class _Died(BaseException):
    """The process ends here; nothing after this point of the pass runs."""


@pytest.mark.parametrize("outcome", ["written", "died", "unconfirmed"])
def test_a_derived_duty_keeps_its_roster_through_a_repair_and_fifty_one_later_attempts(tmp_path, monkeypatch, outcome):
    """No author wrote this wave's duty. The derived pass dies as it publishes (``written``: it died right after writing
    the duty, and the next pass dies there), or its Chronicle write stays unconfirmed; the checkout pass then repairs the
    held attempt, so no custody protects it, and fifty-one later paid attempts arrive. A dead pass leaves the duty: its
    pin, saved before it, keeps the roster (base: never pinned, and the late mark said "compacted" for good; a pin set
    after the write misses the first death). An unconfirmed one leaves a frozen publication with its own source: the pin
    ends with that handoff, the roster compacts, and the words arrive all the same."""
    from ouroboros import late_review_marks
    from ouroboros.chronicle_store import ChronicleWriteUnconfirmed
    from ouroboros.tools.review_change_custody import repair_held_attempts
    from tests import test_late_review_return as late

    seats = [late._seat("s1"), late._seat("s2", verdict="FAIL"), late._seat("cpl", "coupling")]
    world = late._world(tmp_path, monkeypatch, seats)
    owed = outcome != "unconfirmed"
    with monkeypatch.context() as patch:
        if outcome == "written":
            owe = late_review_marks.owe_after_end

            def written_then_died(*args, **kwargs):
                assert owe(*args, **kwargs)
                raise _Died()

            patch.setattr(late_review_marks, "owe_after_end", written_then_died)
            with pytest.raises(_Died):
                late._pass(world)
            assert (len(_duty_rows(world.root)), _author_row(world.root).owed_roster_publication) == (1, True)
            patch.setattr(late_review_marks, "owe_after_end", owe)
        if owed:
            _refuse_late_marks(patch, lambda _records: _Died())
            with pytest.raises(_Died):
                late._pass(world)
        else:
            _refuse_late_marks(patch, ChronicleWriteUnconfirmed)
            late._pass(world)
    assert late._late_marks(world.root) == []
    assert (len(_duty_rows(world.root)), _author_row(world.root).owed_roster_publication) == (int(owed), owed)
    repair_held_attempts(world.root, load_state(world.root))
    assert late._held_and_waiting(world.root) == (False, set())

    _paid_noise(world.root, 51)
    assert _author_row(world.root).raw_stripped is not owed and bool(_attempt_review_roster_rows(_author_row(world.root))) is owed
    late._pass(world)
    [mark] = late._late_marks(world.root)
    shown = late._shown(*late._seen(world))
    assert [slot for slot in ("s1", "s2", "cpl") if late.WORDS[slot] not in shown] == [] and "compacted" not in shown
    assert late._outcome(mark).get("verdict") == "FAIL"
    assert not _duty_rows(world.root) and _author_row(world.root).owed_roster_publication is False
    _paid_noise(world.root, 1, first=52)
    assert _author_row(world.root).raw_stripped is True
    assert late._pass(world) == [] and [found["id"] for found in late._late_marks(world.root)] == [mark["id"]]


def test_a_death_right_after_the_dead_owners_duty_is_written_leaves_it_pinned(tmp_path, monkeypatch):
    """The death path saves the pin before it writes the duty, both under the lock its caller holds: a death right after
    the write leaves the duty with its pin (a pin saved only with the caller's custody drop would be lost with it)."""
    from ouroboros import late_review_marks

    root = _dead_world(tmp_path, roster=_roster())
    owe = late_review_marks.owe_after_end

    def written_then_died(*args, **kwargs):
        assert owe(*args, **kwargs)
        raise _Died()

    with monkeypatch.context() as patch:
        patch.setattr(late_review_marks, "owe_after_end", written_then_died)
        with pytest.raises(_Died):
            _pin_the_duty(root)
    assert len(_duty_rows(root)) == 1 and _wave_row(root).owed_roster_publication is True
    _paid_noise(root, 51)
    assert _wave_row(root).triad_raw_results[0]["raw_text"] == ANSWER


def test_a_derived_duty_waits_for_its_pin_while_the_review_state_is_busy(tmp_path, monkeypatch):
    """The derived pass writes no duty it cannot pin: its wave stays in custody, and the next pass writes both."""
    from ouroboros import review_state
    from tests import test_late_review_return as late

    world = late._world(tmp_path, monkeypatch, [late._seat("s1"), late._seat("cpl", "coupling")])
    with monkeypatch.context() as patch:
        patch.setattr(review_state, "acquire_review_state_lock", lambda *_a, **_k: None)
        late._pass(world)
    assert world.report["failed"] == 1 and not _duty_rows(world.root) and late._held_and_waiting(world.root)[0]
    assert _author_row(world.root).owed_roster_publication is False
    late._pass(world)
    assert [mark["id"] for mark in late._late_marks(world.root)] and not _duty_rows(world.root)


def test_a_publication_frozen_by_an_unconfirmed_write_ends_the_pin_of_its_authors_duty(tmp_path, monkeypatch):
    """The frozen row replaces the author's duty under its id and retains its own source, so the roster's pin ends at that
    handoff (base: only a ``left_review`` discharge released it, and the frozen row's later one never did)."""
    from ouroboros.chronicle_store import ChronicleWriteUnconfirmed
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.task_results import write_task_result
    from tests.test_late_review_return import _late_marks

    root = _dead_world(tmp_path, roster=_roster())
    assert review_pause._owe_left_review(_base_duty(root)) and _wave_row(root).owed_roster_publication is True
    write_task_result(root, TASK, "completed", chat_id=1)
    with monkeypatch.context() as patch:
        _refuse_late_marks(patch, ChronicleWriteUnconfirmed)
        replay_owed_late_reviews(root)
    assert not _duty_rows(root) and _wave_row(root).owed_roster_publication is False
    _paid_noise(root, 51)
    assert _wave_row(root).raw_stripped is True
    assert replay_owed_late_reviews(root)["settled"] == 1
    [mark] = _late_marks(root)
    source = json.loads(read_actor_source_bytes(root, TASK, mark["target_ref"]))
    assert [seat["raw_text"] for seat in source["seats"]] == [ANSWER]  # whole, from its own retained source


def test_a_duty_written_before_a_release_reads_keeps_the_pin(tmp_path, monkeypatch):
    """The last owed duty ends while the author's selection writes its own for the same row, which it finds pinned: the
    release reads the duties under the state lock and sees the new one, so the pin stays."""
    import threading

    from ouroboros import review_owner_custody, review_state

    root = _dead_world(tmp_path, roster=_roster())
    first, chosen = _base_duty(root), _base_duty(root, continued=["op-2"])
    assert review_pause._owe_left_review(first)
    _discharge(root, first)
    writer = threading.Thread(target=review_pause._owe_left_review, args=(chosen,))
    update = review_state.update_state

    def write_then_update(*args, **kwargs):
        monkeypatch.setattr(review_state, "update_state", update)
        writer.start()
        writer.join(10)
        return update(*args, **kwargs)

    monkeypatch.setattr(review_state, "update_state", write_then_update)
    review_owner_custody.release_duty_roster(first)
    assert not writer.is_alive() and list(_duty_rows(root)) == [review_pause._left_mark_id(chosen)]
    assert _wave_row(root).owed_roster_publication is True
    _paid_noise(root, 51)
    assert _wave_row(root).triad_raw_results[0]["raw_text"] == ANSWER


def test_a_compaction_while_a_selection_waits_on_a_release_strips_no_roster_a_written_duty_names(tmp_path, monkeypatch):
    """The release has read no duty and holds the state lock; the author's selection waits for that lock, and the next
    paid attempt wins it before the selection does, outside the newest fifty: compaction then takes a roster no
    written duty names. The selection's duty, written under the lock after its pin, names a row compacted before any
    duty owed it, and its mark says so (a duty written before taking the lock for its pin was in the store, naming that
    roster, while compaction took it with neither pin nor custody to stop it)."""
    import threading

    from ouroboros import review_owner_custody, review_state

    root = _dead_world(tmp_path, roster=_roster())
    first, chosen = _base_duty(root), _base_duty(root, continued=["op-2"])
    assert review_pause._owe_left_review(first)
    _discharge(root, first)
    writer = threading.Thread(target=review_pause._owe_left_review, args=(chosen,))
    waiting, compacted, named = threading.Event(), threading.Event(), []
    acquire, read, strip = (review_state.acquire_review_state_lock, review_owner_custody._roster_owed,
                            review_state._strip_attempt_heavy_payload)

    def acquire_after_compaction(*args, **kwargs):
        if threading.current_thread() is writer:  # the selection waits for the lock; the compaction wins it first
            waiting.set()
            compacted.wait(10)
        return acquire(*args, **kwargs)

    def read_then_write(*args):
        owed = read(*args)
        if writer.ident is None:
            writer.start()
            assert waiting.wait(10)
        return owed

    def strip_checked(item, *args, **kwargs):
        if item.task_id == TASK and not item.raw_stripped and not item.owed_roster_publication:
            named.append(any(review_pause._left_binding(row["left_review"], item) for row in _duty_rows(root).values()))
        return strip(item, *args, **kwargs)

    monkeypatch.setattr(review_state, "acquire_review_state_lock", acquire_after_compaction)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(review_owner_custody, "_roster_owed", read_then_write)
            review_owner_custody.release_duty_roster(first)
        with monkeypatch.context() as patch:
            patch.setattr(review_state, "_strip_attempt_heavy_payload", strip_checked)
            _paid_noise(root, 51)
    finally:
        compacted.set()
        if writer.ident is not None:
            writer.join(10)
    assert not writer.is_alive() and named == [False]  # the compaction found no written duty naming that roster
    assert list(_duty_rows(root)) == [review_pause._left_mark_id(chosen)]
    row = _wave_row(root)
    assert row.owed_roster_publication is True and row.raw_stripped is True


def test_a_newer_duty_under_the_same_id_outlives_a_collected_one_with_its_pin(tmp_path, monkeypatch):
    """An unwaited wave is found collected while a mail-left duty replaces it under the same mark id: the discharge
    compares the row it settled and leaves the newer one, and so does the pin (base: the close had already ended it)."""
    from ouroboros.late_review_marks import _settle_owed

    root = _dead_world(tmp_path, roster=_roster())
    unwaited, mail = _base_duty(root), {**_base_duty(root), "msg_id": "mail"}
    del mail["left"]
    assert review_pause._owe_left_review(unwaited)
    [(duty_id, row)] = _duty_rows(root).items()

    def collected(_root, _row, **_kwargs):
        assert review_pause._owe_left_review(mail)
        review_pause._close_left_attempt(unwaited, _wave_row(root), _roster(), None)
        return "collected"

    monkeypatch.setattr(review_pause, "settle_left_review", collected)
    assert _settle_owed(root, duty_id, row) == "waiting"
    assert _duty_rows(root)[duty_id]["left_review"]["msg_id"] == "mail"
    assert _wave_row(root).owed_roster_publication is True


@pytest.mark.parametrize("path", ["replay", "watcher"])
@pytest.mark.parametrize("newer", ["same_id", "continuation", "progress"])
def test_a_duty_written_while_the_mark_is_published(tmp_path, monkeypatch, newer, path):
    """A duty written again while the mark is published, by the maintenance replay or by its watcher, is another duty:
    the publication discharges only the one it was composed from, so the newer one stays owed with the pin, and its own
    replay discharges it with the mark already in view, placing nothing twice (base: the publication deleted whatever
    duty its mark id held). A continuation's duty is another publication: it and the pin stay. Wait progress written in
    place on the same duty leaves it the same: it goes with the mark, and so does the pin."""
    from ouroboros import late_review_marks
    from ouroboros.task_results import write_task_result
    from tests.test_late_review_return import _late_marks

    root = _dead_world(tmp_path, roster=_roster())
    duty = _base_duty(root)
    assert review_pause._owe_left_review(duty)
    write_task_result(root, TASK, "completed", chat_id=1)
    publish = late_review_marks._publish
    again = {**duty, "msg_id": "again", **({"continued": ["op-2"]} if newer == "continuation" else {})}
    del again["left"]

    def written_meanwhile(*args):
        if newer == "progress":
            late_review_marks.update_wait_cursors(root, review_pause._left_mark_id(duty), {"seen_helpers": ["h1"]})
        else:
            assert review_pause._owe_left_review(again)
        return publish(*args)

    same, stays = newer == "same_id", newer != "progress"
    with monkeypatch.context() as patch:
        patch.setattr(late_review_marks, "_publish", written_meanwhile)
        if path == "replay":
            report = late_review_marks.replay_owed_late_reviews(root)
            assert (report["settled"], report["waiting"]) == (int(not same), int(same))
        else:  # the watcher's own publication, with the version of the duty it wrote
            written = json.loads(json.dumps({"left_review": duty}, default=str))  # as ``watch_left_review`` keeps it
            assert review_pause.ended_left_review(duty, owed=written) == "saved"
    assert [row["left_review"]["msg_id"] for row in _duty_rows(root).values()] == ["again"] * stays
    assert _wave_row(root).owed_roster_publication is stays
    [mark] = _late_marks(root)
    if same:
        assert late_review_marks.replay_owed_late_reviews(root)["settled"] == 1
        assert [found["id"] for found in _late_marks(root)] == [mark["id"]]
        assert not _duty_rows(root) and _wave_row(root).owed_roster_publication is False


def test_a_row_retired_as_naming_nothing_spares_a_duty_written_under_its_id_since(tmp_path, monkeypatch):
    """The pass retires a row that names nothing it can owe, the row it read: a duty written under that id since then
    stays owed with its pin (base: the retirement deleted whatever its id held by then)."""
    from ouroboros import late_review_marks

    root = _dead_world(tmp_path, roster=_roster())
    duty = _base_duty(root)
    del duty["left"]  # mail-left: it replaces what its id holds
    duty_id, owed, written = review_pause._left_mark_id(duty), late_review_marks._owed, []
    assert owed(root, duty_id, {"legacy": True})

    def written_since(drive_root, mark_id, row, **kwargs):
        if row is None and not written:
            written.append(review_pause._owe_left_review(duty))
        return owed(drive_root, mark_id, row, **kwargs)

    monkeypatch.setattr(late_review_marks, "_owed", written_since)
    assert late_review_marks.replay_owed_late_reviews(root)["retired"] == 0 and written == [True]
    assert list(_duty_rows(root)) == [duty_id] and _wave_row(root).owed_roster_publication is True


@pytest.mark.parametrize("reader", ["maintenance", "watcher"])
@pytest.mark.parametrize("status", ["saved", "failed"])
def test_replaying_a_frozen_publication_spares_a_newer_left_duty(tmp_path, monkeypatch, reader, status):
    from ouroboros import late_review_marks as late, store
    from ouroboros.chronicle_store import ChronicleWriteUnconfirmed
    from ouroboros.task_results import write_task_result

    root = _dead_world(tmp_path, roster=_roster())
    duty = _base_duty(root)
    duty_id = review_pause._left_mark_id(duty)
    assert review_pause._owe_left_review(duty)
    write_task_result(root, TASK, "completed", chat_id=1)
    with monkeypatch.context() as patch:
        _refuse_late_marks(patch, ChronicleWriteUnconfirmed)
        late.replay_owed_late_reviews(root)
    with store.open_store(root, write=False) as txn:
        frozen = txn.get_row(late.OWED_SET, duty_id)
    assert frozen.get("record") and "left_review" not in frozen
    newer = {**duty, "msg_id": "newer"}
    del newer["left"]

    def replaced_while_publishing(*_args):
        # Another reader discharged the old frozen row. A new obligation now holds its former id.
        assert late._owed(root, duty_id, None, expected=frozen)
        assert review_pause._owe_left_review(newer)
        return late.LateReviewMark(status, duty_id, "1")

    monkeypatch.setattr(late, "_publish", replaced_while_publishing)
    if reader == "maintenance":
        assert late._settle_owed(root, duty_id, frozen) == ("waiting" if status == "saved" else "failed")
    else:
        assert late.replay_settled_late_review(root, duty_id).status == status
    assert _duty_rows(root)[duty_id]["left_review"]["msg_id"] == "newer"
    assert _wave_row(root).owed_roster_publication is True


@pytest.mark.parametrize("ended, owed", [(1, 2), (2, 1)])
def test_two_purchases_of_one_retry_key_are_released_each_by_its_own_duty(tmp_path, ended, owed):
    """Base: the retry key alone matched, so either purchase's duty held the other's pin, which then had no end."""
    from ouroboros.review_owner_custody import release_duty_roster

    root = _dead_world(tmp_path, roster=_roster())

    def second(state):
        state.record_attempt(CommitAttemptRecord(
            ts="2026-12-19T00:30:00Z", commit_message="paid review", status="failed", phase="infra", task_id=TASK,
            block_reason="infra_failure", tool_name="commit_reviewed", attempt=2, paid=True, review_retry_key=RETRY,
            triad_raw_results=_roster()))

    update_state(root, second)
    for attempt in (1, 2):
        assert review_pause._owe_left_review(_base_duty(root, attempt=attempt))
    _discharge(root, _base_duty(root, attempt=ended))
    release_duty_roster(_base_duty(root, attempt=ended))
    pins = {row.attempt: row.owed_roster_publication for row in load_state(root).attempts if row.task_id == TASK}
    assert pins == {ended: False, owed: True}


def test_a_pin_left_behind_by_a_crash_or_an_unread_store_ends_with_the_next_pass(tmp_path, monkeypatch):
    from ouroboros import store
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.review_owner_custody import release_duty_roster

    root = _dead_world(tmp_path, roster=_roster())
    duty = _base_duty(root)
    assert review_pause._owe_left_review(duty)
    replay_owed_late_reviews(root)  # the author lives: still owed, still pinned
    assert _duty_rows(root) and _wave_row(root).owed_roster_publication is True

    _discharge(root, duty)  # the process ended between the discharge and its release
    with monkeypatch.context() as patch:
        def unread(*_args, **_kwargs):
            raise store.StoreBusy("synthetic contention")

        patch.setattr(store, "open_store", unread)
        release_duty_roster(duty)
    assert _wave_row(root).owed_roster_publication is True  # unknown is not "nothing owed"
    replay_owed_late_reviews(root)
    assert _wave_row(root).owed_roster_publication is False


def test_a_row_already_pinned_is_not_saved_again(tmp_path):
    root = _dead_world(tmp_path, roster=_roster())
    assert review_pause._owe_left_review(_base_duty(root))
    saved = (root / "state" / "advisory_review.json").stat()
    assert review_pause._owe_left_review(_base_duty(root, continued=["op-2"]))
    again = (root / "state" / "advisory_review.json").stat()
    assert (again.st_ino, again.st_mtime_ns) == (saved.st_ino, saved.st_mtime_ns)


# R5 finding 1 (#3813): a whole wave whose stopped seat still owes its run's words stays held, findable by the
# derived pass, until a duty owes that read with its roster pinned; a refused registration keeps it held.
_STOP_OWED = {"partial": True, "votes": False, "retry": "transient", "gap": "its output did not read in time"}


def _stop_held_world(tmp_path, **fields):
    """A whole wave as ``settle_attempt`` leaves it when a stopped seat still owes its run's words: reviewed, held."""
    root = _data(tmp_path)
    stopped = {"slot_id": "slot-api", "model": "m-review", "status": "error", "operation_id": "op-1",
               "operation_state": "settled", "late_result_pending": False, "parts": ["change"],
               "failure_code": "review_session_stopped", "usage": {"partial_output": dict(_STOP_OWED)}}
    save_state(root, AdvisoryReviewState(attempts=[CommitAttemptRecord(
        ts="2026-12-19T00:00:00Z", commit_message="whole stop", status="reviewed", phase="review", task_id=TASK,
        tool_name="commit_reviewed", attempt=1, paid=True, review_retry_key=RETRY, review_owner_pid=424242,
        late_result_pending=True, triad_raw_results=[stopped], **fields)]))
    return root


def test_a_stop_read_hold_ends_only_with_its_pinned_duty(tmp_path):
    from ouroboros.review_state_custody import _attempt_has_active_review_custody, _end_stop_read_hold, _stop_read_held

    held = _wave_row(_stop_held_world(tmp_path))
    assert _stop_read_held(held) and _attempt_has_active_review_custody(held)
    assert not _end_stop_read_hold(held) and held.late_result_pending  # no pinned duty owes the read yet
    held.owed_roster_publication = True
    assert not _stop_read_held(held) and _end_stop_read_hold(held) and not held.late_result_pending

    # Controls: a seat still pending keeps its hold; a stop whose words were kept owes no read and is not held for it.
    pending = _wave_row(_stop_held_world(tmp_path / "pending", owed_roster_publication=True))
    pending.triad_raw_results.append({"slot_id": "slot-b", "operation_id": "op-2", "operation_state": "in_flight"})
    assert not _end_stop_read_hold(pending) and pending.late_result_pending
    kept = _wave_row(_stop_held_world(tmp_path / "kept"))
    kept.triad_raw_results[0]["usage"] = {"partial_output": {"partial": True, "votes": False, "text": "kept words"}}
    assert not _stop_read_held(kept)


def test_a_dead_owner_does_not_drop_a_wave_held_for_its_stop_read(tmp_path):
    root = _stop_held_world(tmp_path)
    state = load_state(root)
    assert state.reconcile_process_local_review_custody_after_owner_loss(confirmed_dead_owner_pids={424242}) == []
    assert state.attempts[0].late_result_pending and state.attempts[0].status == "reviewed"


def test_a_refused_stop_read_handoff_stays_held_and_a_pinned_retry_releases_it(tmp_path, monkeypatch):
    from ouroboros import late_review_marks

    root = _stop_held_world(tmp_path)
    duty = _base_duty(root, left="stop_read")
    with monkeypatch.context() as patch:
        patch.setattr(late_review_marks, "owe_after_end", lambda *_args, **_kwargs: False)
        assert not review_pause._owe_left_review(duty)
    held = _wave_row(root)
    assert held.late_result_pending and not _duty_rows(root)  # still the derived pass's to find, nothing owed yet

    assert review_pause._owe_left_review(duty)  # the exact handoff, now durable
    released = _wave_row(root)
    assert _duty_rows(root) and released.owed_roster_publication and not released.late_result_pending
    assert released.status == "reviewed" and released.triad_raw_results == held.triad_raw_results  # verdict untouched


def test_an_ordinary_whole_wave_gets_no_extra_hold_or_duty(tmp_path):
    from ouroboros.review_state_custody import _stop_read_held

    root = _dead_world(tmp_path, roster=_roster())
    row = _wave_row(root)
    assert not _stop_read_held(row) and not _duty_rows(root)


# R5 finding 4 (#3813): ending a pin on another task's child drive never recreates a drive its retirement moved.
def _predecessor_drive(tmp_path):
    from ouroboros.task_custody import TASK_DRIVES_DIR

    root = _data(_data(tmp_path) / TASK_DRIVES_DIR / "old")
    row = CommitAttemptRecord(ts="2026-12-19T00:00:00Z", commit_message="held", status="failed", phase="infra",
                              task_id="old", repo_key="/repro", tool_name="commit_reviewed", attempt=1, paid=True,
                              review_retry_key="wave", review_record_id="rl-wave", owed_roster_publication=True)
    save_state(root, AdvisoryReviewState(attempts=[row]))
    record = {"canonical_root": str(tmp_path), "drive_root": str(tmp_path), "attempt_root": str(root),
              "task_id": "successor", "attempt_task_id": "old", "surface": "commit", "record_id": "rl-wave",
              "retry_key": "wave"}
    return root, row, record


def test_a_foreign_pin_release_never_recreates_a_retired_drive(tmp_path, monkeypatch):
    from ouroboros import review_state
    from ouroboros.review_owner_custody import release_owed_roster

    root, row, record = _predecessor_drive(tmp_path)
    original, seen = review_state.update_state, []

    def retire_between(where, mutate):  # Astra's interleaving: retirement moves the drive between check and update
        seen.append((tmp_path / "task_results" / "old.custody.lock").exists())
        if not seen[-1]:
            root.rename(tmp_path / "retired")
        return original(where, mutate)

    monkeypatch.setattr(review_state, "update_state", retire_between)
    release_owed_roster(record, row)
    assert not (tmp_path / "retired").exists() or not root.exists()
    assert seen == [True] and load_state(root).attempts[0].owed_roster_publication is False  # positive control


def test_a_foreign_pin_waits_while_its_owner_holds_custody(tmp_path):
    from ouroboros.review_owner_custody import release_owed_roster
    from ouroboros.task_custody import task_custody_lock

    root, row, record = _predecessor_drive(tmp_path)
    with task_custody_lock(tmp_path, "old", timeout_sec=0) as held:
        assert held
        release_owed_roster(record, row)  # its settlement may be moving the drive: nothing is written
    assert load_state(root).attempts[0].owed_roster_publication is True
    root.rename(tmp_path / "retired")
    release_owed_roster(record, row)  # moved: no state file is recreated where it was
    assert not root.exists() and load_state(tmp_path / "retired").attempts[0].owed_roster_publication is True
