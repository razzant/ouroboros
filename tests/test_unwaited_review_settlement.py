"""A paid review its author stopped waiting for settles its own record (owner 17.10.2026, Q3-2).

A wave that returns to its author with seats still running, and no addressed message behind it, owes
its settlement (one duty row of ``late_review_marks``): once its seats are collectable at $0 and its
author's task ended, the record settles to its verdict without a re-issue and the outcome is kept in
the author's room. A wave its author collected itself while running needs no mark.
"""
from __future__ import annotations

import pathlib
from types import SimpleNamespace

import pytest

from ouroboros import review_ledger as rl
from ouroboros import review_pause
from tests.test_review_ledger import CRITICAL, _answer, _facts, _raw

TASK = "unwaited-author"


def _data(tmp_path):
    for sub in ("logs", "locks", "state"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    return tmp_path


def _record(data, *, pending=True):
    second = (_raw("s2", "m2", "pending", operation_state="in_flight", late_result_pending=True) if pending
              else _raw("s2", "m2"))
    first = _raw("s1", "m1", parts=("change", "coupling"), raw_text="two-part answer")  # answers coupling too
    record = rl.build_wave_record(_facts([first, second], task_id=TASK, pending=pending),
                                  surface="change", drive_root=data)
    rl.write_record(data, record)
    return record.record_id


def _owed_rows(data):
    from ouroboros import store
    from ouroboros.late_review_marks import OWED_SET

    with store.open_store(data, write=False) as txn:
        return {key: row for key, row in txn.set_rows(OWED_SET).items() if "left_review" in row}


def _seats():
    return [{"surface": "change", "slot_id": slot, "parts": ["change"], "model": model, "status": "ok",
             "operation_state": "settled", "late_result_pending": False, "raw_text": "[]"}
            for slot, model in (("s1", "m1"), ("s2", "m2"))]


def _owe(data, record_id):
    ctx = SimpleNamespace(task_id=TASK, drive_root=data, task_metadata={"budget_drive_root": str(data)})
    assert review_pause.owe_unwaited_review(ctx, surface="change", retry_key="round-1", record_id=record_id)
    [row] = _owed_rows(data).values()
    return row


def test_an_unwaited_review_settles_its_record_once_its_author_ended(tmp_path, monkeypatch):
    data = _data(tmp_path)
    record_id = _record(data)
    row = _owe(data, record_id)
    assert row["after_end"] is True and row["left_review"]["left"] == "unwaited"
    assert row["left_review"]["record_id"] == record_id
    published = []
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (None, _seats(), ""))
    monkeypatch.setattr("ouroboros.late_review_marks.publish_late_review",
                        lambda root, mark: published.append(mark) or SimpleNamespace(status="saved"))

    assert review_pause.ended_left_review(row["left_review"]) == "saved"

    settled = rl.load_record(data, record_id)
    assert settled["state"] == "settled" and settled["verdict"]["aggregate"] == "PASS"
    [mark] = published
    head = mark["lines"][0]
    assert "that its author stopped waiting for" in head and "Its record now reads PASS" in head
    assert "kept here because its author's task ended" in head and "addressed message" not in head


@pytest.mark.parametrize("delivery", ["whole", "partial", "checkpoint_lost"])
def test_an_unwaited_review_its_author_collected_while_running_needs_no_mark(tmp_path, monkeypatch, delivery):
    from ouroboros import review_waiting, working_checkpoint
    from tests.test_review_waiting import _receipt

    data = _data(tmp_path)
    record_id = _record(data, pending=False)
    row = _owe(data, record_id)
    ctx = SimpleNamespace(task_id=TASK, drive_root=data, budget_drive_root=None)
    record = rl.load_record(data, record_id)
    rendered = None if delivery == "cursor_only" else record["rows"][:1] if delivery == "partial" else record["rows"]
    receipt = _receipt(ctx, record, rendered)
    review_waiting.acknowledge_delivery(ctx, receipt)
    if delivery != "checkpoint_lost":
        working_checkpoint.flush_content_acks(ctx)
    before = rl.load_record(data, record_id)
    published = []
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (None, _seats(), ""))
    monkeypatch.setattr("ouroboros.late_review_marks.publish_late_review",
                        lambda root, mark: published.append(mark) or SimpleNamespace(status="saved"))

    # No next delivery: Stop, a budget exit or the forced final may end the author here.
    assert review_pause.ended_left_review(row["left_review"]) == ("collected" if delivery == "whole" else "saved")
    assert len(published) == (0 if delivery == "whole" else 1)
    after = rl.load_record(data, record_id)
    assert (after["rows"], after["verdict"], after["revision"]) == (before["rows"], before["verdict"], before["revision"])


def test_a_left_review_whose_seats_still_run_keeps_its_record_pending_in_process(tmp_path, monkeypatch):
    """The in-process notice settles the record only when every seat has its outcome; a seat that may
    still answer keeps it pending and the notice names no verdict."""
    data = _data(tmp_path)
    record_id = _record(data)
    running = [_seats()[0], {**_seats()[1], "operation_state": "in_flight", "late_result_pending": True,
                             "status": "error", "raw_text": ""}]
    # S3 collection updates the paid attempt as well as its ledger record.
    from ouroboros.review_state import CommitAttemptRecord, update_state
    attempt = CommitAttemptRecord(ts="2026-10-22T00:00:00Z", commit_message="review", status="reviewed",
        task_id=TASK, tool_name="review_change", attempt=1, paid=True, review_record_id=record_id,
        review_retry_key="round-1", triad_raw_results=running, late_result_pending=True)
    update_state(data, lambda state: state.record_attempt(attempt))
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (attempt, running, ""))
    record = {"surface": "change", "task_id": TASK, "record_id": record_id, "retry_key": "round-1",
              "drive_root": str(data), "canonical_root": str(data)}
    assert review_pause._settled_aggregate(record) == ""
    assert rl.load_record(data, record_id)["state"] == "pending"
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (attempt, _seats(), ""))
    assert review_pause._settled_aggregate(record) == "PASS"
    assert rl.load_record(data, record_id)["state"] == "settled"


def test_a_headless_authors_left_seats_are_read_from_the_canonical_custody_root(tmp_path, monkeypatch):
    """The substrate writes a seat's assignment and outcome at the canonical custody root; a headless or forked
    author's own drive holds only the attempt row. Reading the seat from the author's drive called every owed
    seat "Original review assignment unavailable" (SC-C group A). Two-sided: the canonical root when the duty
    names one, the author's drive otherwise."""
    canonical, child = tmp_path / "data", tmp_path / "data" / "state" / "headless_tasks" / TASK / "data"
    attempt = SimpleNamespace(root_task_id=TASK, review_contract_fingerprint="cf")
    row = {"slot_id": "s2", "model": "m2", "operation_id": "op-2", "operation_state": "in_flight",
           "late_result_pending": True, "parts": ["change"]}
    roots = []
    monkeypatch.setattr(review_pause, "_left_attempt", lambda record: attempt)
    monkeypatch.setattr(review_pause, "_left_rows", lambda attempt: [("change", "s2", row)])
    monkeypatch.setattr("ouroboros.review_operation.collect_recorded_review_actor",
                        lambda root, **identity: roots.append(root) or {"status": "ok", "raw_text": "[]",
                                                                        "operation_state": "settled"})
    record = {"surface": "change", "task_id": TASK, "retry_key": "round-1", "drive_root": str(child),
              "canonical_root": str(canonical)}
    _attempt, seats, gap = review_pause._left_seats(record)
    assert gap == "" and roots == [canonical] and seats[0]["raw_text"] == "[]"
    review_pause._left_seats({**record, "canonical_root": ""})
    assert roots[-1] == child


def test_an_unwaited_result_review_settles_into_its_rooms_mark_with_each_seats_answer(tmp_path, monkeypatch):
    """A Presence result's Required review runs with nobody waiting: once its author ended, its record settles
    from the recorded seats' findings arrays and the outcome is kept in the room, each seat named by its
    result answer (a result seat answers contract A, never the two-part object)."""
    data = _data(tmp_path)
    second = _raw("s2", "m2", "pending", parts=("result",), operation_state="in_flight", late_result_pending=True)
    record = rl.build_wave_record(_facts([_raw("s1", "m1", parts=("result",)), second], task_id=TASK, pending=True),
                                  surface="result", drive_root=data)
    rl.write_record(data, record)
    ctx = SimpleNamespace(task_id=TASK, drive_root=data, task_metadata={"budget_drive_root": str(data)})
    assert review_pause.owe_unwaited_review(ctx, surface="result", retry_key="round-1", record_id=record.record_id)
    [row] = _owed_rows(data).values()
    seats = [{**seat, "surface": "result", "parts": ["result"]} for seat in _seats()]
    published = []
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (None, seats, ""))
    monkeypatch.setattr("ouroboros.late_review_marks.publish_late_review",
                        lambda root, mark: published.append(mark) or SimpleNamespace(status="saved"))

    assert review_pause.ended_left_review(row["left_review"]) == "saved"

    settled = rl.load_record(data, record.record_id)
    assert settled["state"] == "settled" and settled["verdict"]["aggregate"] == "PASS"
    [mark] = published
    assert "result review" in mark["lines"][0] and "Its record now reads PASS" in mark["lines"][0]
    body = "\n".join(mark["lines"][1:])
    assert "result PASS" in body and "retained source" not in body, mark["lines"]


# --- #2587/#2590: the one settlement writer ends a settled commit review's phase for its consumers -----

FAIL_TEXT = '[{"item": "bug", "verdict": "FAIL", "severity": "critical", "reason": "the amount is wrong"}]'


def _commit_world(tmp_path, monkeypatch, *, phase="late_wait", adviser=False, scope=False, record_rows=None):
    """A commit wave its author left by mail, persisted as the gate leaves it: every seat in flight with its start
    token, the record pending. ``adviser`` adds an additional seat; ``scope`` puts the second seat on the scope
    roster, ``"listed"`` in its ``raw_results`` or ``"single"`` as the historical wrapper that is its own row."""
    import subprocess

    from ouroboros.review_state import CommitAttemptRecord, make_repo_key, update_state
    from ouroboros.tools.registry import ToolContext
    from tests.test_review_ledger import _plan

    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", "advisory")
    data, repo = _data(tmp_path / "data"), tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    seats = [("s1", "m1", ("change", "coupling")), ("s2", "m2", ("change",))] + ([("a1", "m3", ("change",))] if adviser else [])
    raws = [_raw(slot, model, "pending", parts=parts, operation_id=f"op-{slot}", operation_state="in_flight",
                 late_result_pending=True) for slot, model, parts in seats]
    plans = [_plan(slot, model, parts=parts, additional=slot == "a1") for slot, model, parts in seats]
    record = rl.build_wave_record(_facts(raws, rows=record_rows or plans, task_id=TASK, pending=True,
                                         binding_fingerprint="fp-reviewed"), surface="commit_gate", drive_root=data)
    rl.write_record(data, record)

    def row(slot, model, surface="multi_model_review"):
        return {"slot_id": slot, "model_id": model, "status": "error", "operation_id": f"op-{slot}",
                "operation_state": "in_flight", "late_result_pending": True, "pending_invocation_id": f"inv-{slot}",
                **({"review_plan": {"additional": True}} if slot == "a1" else {})}
    triad = [row(slot, model) for slot, model, _parts in seats if not (scope and slot == "s2")]
    attempt = CommitAttemptRecord(ts="2026-11-03T20:00:00+00:00", commit_message="candidate", status="reviewing",
        phase=phase, task_id=TASK, repo_key=make_repo_key(repo), tool_name="commit_reviewed", attempt=1, paid=True,
        late_result_pending=True, pre_review_fingerprint="fp-reviewed", review_retry_key="round-1",
        review_record_id=record.record_id, triad_raw_results=triad,
        scope_raw_result={"raw_results": [row("s2", "m2")]} if scope == "listed" else row("s2", "m2") if scope else {})
    update_state(data, lambda state: state.record_attempt(attempt))
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id=TASK)
    left = {"surface": "commit", "task_id": TASK, "record_id": record.record_id, "retry_key": "round-1",
            "drive_root": str(data), "canonical_root": str(data), "attempt": 1}
    return SimpleNamespace(data=data, repo=repo, ctx=ctx, record_id=record.record_id, left=left, attempt=attempt)


def _two_part_pass():
    import json

    from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS
    return json.dumps({"change": [], "change_clean": True, "coupling": [
        {"item": item, "verdict": "PASS", "severity": "advisory", "reason": "checked the change and its consumers"}
        for item in sorted(SCOPE_REQUIRED_ITEMS)]})


def _seat(slot, surface="multi_model_review", text="", **extra):
    """A collected terminal seat in the production shape: its start token is not among the carried facts. ``s1``
    was asked both parts and answers the two-part object; the others answer the change question."""
    both = slot == "s1"
    return {"surface": surface, "slot_id": slot, "parts": ["change", "coupling"] if both else ["change"],
            "model": f"m-{slot}", "status": "ok", "operation_id": f"op-{slot}", "operation_state": "settled",
            "late_result_pending": False, "raw_text": text or (_two_part_pass() if both else "[]"), "usage": {}, **extra}


def _saved(world):
    from ouroboros.review_state import load_state

    return load_state(world.data).attempts[-1]


def _reference(attempt):
    return {"surface": "commit", "review_record_id": attempt.review_record_id, **{key: getattr(attempt, key) for key in (
        "repo_key", "task_id", "tool_name", "attempt", "pre_review_fingerprint")}}


@pytest.mark.parametrize("phase", ["late_wait", "review"])
@pytest.mark.parametrize("token", ["omitted", "empty"])
def test_a_settled_left_commit_wave_ends_its_review_phase_for_every_consumer(tmp_path, monkeypatch, phase, token):
    """#2587/#2590: the left wave settles FAIL through the real writer. The row takes the commit's settled projection
    (reviewed/review_only), each closed seat loses the start token its terminal outcome contradicts, and the next
    consumers read it as settled: the continuation reference resolves, the overlap check holds nothing, Storage
    no longer counts the round's checkout as in use and an identical re-issue would collect it. FAIL stays FAIL."""
    from ouroboros import review_checking_prune
    from ouroboros.review_state import _attempt_has_active_review_custody, settle_completed_round
    from ouroboros.tools.commit_gate import _check_overlapping_review_attempt, resolve_commit_review_reference
    from ouroboros.tools.review_subject import checkout_token

    world = _commit_world(tmp_path, monkeypatch, phase=phase)
    extra = {"pending_invocation_id": ""} if token == "empty" else {}
    seats = [_seat("s1", **extra), _seat("s2", text=FAIL_TEXT, **extra)]
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (world.attempt, seats, ""))

    assert review_pause._settled_aggregate(world.left) == "FAIL"

    saved = _saved(world)
    assert (saved.status, saved.phase, saved.late_result_pending) == ("reviewed", "review_only", False)
    assert all("pending_invocation_id" not in row or not row["pending_invocation_id"] for row in saved.triad_raw_results)
    assert not _attempt_has_active_review_custody(saved) and saved.triad_raw_results[1]["raw_text"] == FAIL_TEXT
    assert rl.load_record(world.data, world.record_id)["verdict"]["aggregate"] == "FAIL"
    assert resolve_commit_review_reference(world.ctx, _reference(saved)).attempt == 1
    assert _check_overlapping_review_attempt(world.ctx) is None and not world.ctx._review_resume_pending
    active, _owners = review_checking_prune._review_rounds(world.data)
    assert checkout_token("round-1", task_id=TASK) not in active
    reused = settle_completed_round(world.ctx, world.data, repo_key=saved.repo_key, tool_name="commit_reviewed",
                                    task_id=TASK, review_retry_key="round-1")
    assert reused is not None and reused.attempt == 1


@pytest.mark.parametrize("case", ["unresolved_usage_token", "other_operation", "superseded_successor"])
def test_a_seat_without_terminal_proof_keeps_its_custody(tmp_path, monkeypatch, case):
    """Only a terminal outcome of the row's own operation closes its token: a seat whose usage still holds the start
    token, another operation's outcome, a lost seat, an outcome naming no operation and a late outcome of the
    operation an explicit continuation superseded leave the row in custody (the successor keeps its own token) and
    the attempt reviewing, so nothing is projected settled."""
    from ouroboros.review_state import _attempt_has_active_review_custody, update_state
    from ouroboros.tools.review_change_custody import settle_collected_attempt

    world = _commit_world(tmp_path, monkeypatch)
    token = "inv-s1"
    if case == "superseded_successor":  # the seat was continued: its row now names the successor in flight
        token = "inv-s1b"
        update_state(world.data, lambda state: state.attempts[-1].triad_raw_results[0].update(
            operation_id="op-s1b", superseded_operation_ids=["op-s1"], pending_invocation_id=token))
    incoming = {"unresolved_usage_token": _seat("s1", operation_state="in_flight", late_result_pending=True,
                                                usage={"pending_invocation_id": "inv-s1"}),
                "other_operation": _seat("s1", operation_id="op-successor"),
                "custody_lost": _seat("s1", operation_state="custody_lost", late_result_pending=True),
                "unidentified": _seat("s1", operation_id=""), "superseded_successor": _seat("s1")}[case]
    if case == "unidentified":  # a historical row that never named its operation
        world.attempt.triad_raw_results[0].pop("operation_id")
    record = rl.load_record(world.data, world.record_id)

    settle_collected_attempt(world.data, world.attempt, [incoming, _seat("s2")], record)

    first = _saved(world).triad_raw_results[0]
    assert first["pending_invocation_id"] == token, first
    assert _saved(world).status == "reviewing" and _attempt_has_active_review_custody(_saved(world))


@pytest.mark.parametrize("shape", ["listed", "single"])
def test_a_legacy_scope_seat_settles_on_its_own_roster(tmp_path, monkeypatch, shape):
    world = _commit_world(tmp_path, monkeypatch, scope=shape)
    seats = [_seat("s1"), _seat("s2", surface="scope_review")]
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (world.attempt, seats, ""))

    assert review_pause._settled_aggregate(world.left) == "PASS"

    saved = _saved(world)
    assert [row["slot_id"] for row in saved.triad_raw_results] == ["s1"], "a scope seat never joins the triad"
    [scope_row] = saved.scope_raw_result["raw_results"] if shape == "listed" else [saved.scope_raw_result]
    assert scope_row["operation_state"] == "settled" and not scope_row.get("pending_invocation_id")
    assert scope_row["slot_id"] == "s2" and ("raw_results" in saved.scope_raw_result) == (shape == "listed")
    assert (saved.status, saved.phase) == ("reviewed", "review_only")


def test_an_additional_adviser_keeps_its_custody_and_gets_no_veto(tmp_path, monkeypatch):
    """Counted completion ends the review phase while the additional adviser still runs: its row keeps its start
    token and keeps Storage's checkout held, yet it holds no new candidate and the counted verdict is reusable
    by an identical re-issue (no second paid wave)."""
    from ouroboros import review_checking_prune
    from ouroboros.review_state import settle_completed_round
    from ouroboros.tools.commit_gate import _check_overlapping_review_attempt
    from ouroboros.tools.review_change_custody import settle_collected_attempt
    from ouroboros.tools.review_subject import checkout_token

    world = _commit_world(tmp_path, monkeypatch, adviser=True)
    rl.settle_from_collected(world.data, world.record_id, [
        {**_raw("s1", "m1", parts=("change", "coupling")), "operation_id": "op-s1"},
        {**_raw("s2", "m2"), "operation_id": "op-s2"}])
    record = rl.load_record(world.data, world.record_id)
    assert record["state"] == "pending" and record["verdict"]["aggregate"] == "PASS"  # the adviser is still open

    settle_collected_attempt(world.data, world.attempt, [_seat("s1"), _seat("s2")], record)

    saved = _saved(world)
    adviser = next(row for row in saved.triad_raw_results if row["slot_id"] == "a1")
    assert (saved.status, saved.phase, saved.late_result_pending) == ("reviewed", "review_only", True)
    assert adviser["operation_state"] == "in_flight" and adviser["pending_invocation_id"] == "inv-a1"
    assert _check_overlapping_review_attempt(world.ctx) is None and not world.ctx._review_resume_pending
    active, _owners = review_checking_prune._review_rounds(world.data)
    assert checkout_token("round-1", task_id=TASK) in active, "the live adviser's checkout stays held"
    reused = settle_completed_round(world.ctx, world.data, repo_key=saved.repo_key, tool_name="commit_reviewed",
                                    task_id=TASK, review_retry_key="round-1")
    assert reused is not None and reused.attempt == 1


def _prefix_shape(world):
    """The persisted pre-fix shape: the old writer merged each terminal seat over its row but kept the row's start
    token, status and phase; the record settled FAIL."""
    from ouroboros.review_state import update_state

    def old_merge(state):
        row = state.attempts[-1]
        for seat in row.triad_raw_results:
            seat.update(operation_state="settled", late_result_pending=False, status="responded", raw_text="[]")
        row.late_result_pending = False
    rl.settle_from_collected(world.data, world.record_id, [
        {**_raw("s1", "m1", parts=("change", "coupling")), "operation_id": "op-s1"},
        {**_raw("s2", "m2", answers={"change": _answer("change", "FAIL", [CRITICAL])}), "operation_id": "op-s2"}])
    update_state(world.data, old_merge)


@pytest.mark.parametrize("consumer", ["reference", "identical_reissue", "review_status"])
def test_a_persisted_prefix_row_is_repaired_exactly_where_a_consumer_would_hold_it(tmp_path, monkeypatch, consumer):
    """A row the old writer left reviewing with closed seats' tokens is repaired from its exact bound settled record,
    outside the state lock, only when a consumer would refuse or hold it; ``review_status`` reads the same fact
    and offers the reference without writing anything."""
    import json as _json

    from ouroboros.review_state import load_state, settle_completed_round
    from ouroboros.tools.commit_gate import _check_overlapping_review_attempt, resolve_commit_review_reference
    from ouroboros.tools.preflight_review import _handle_review_status

    world = _commit_world(tmp_path, monkeypatch, phase="review")
    _prefix_shape(world)
    stale = _saved(world)
    assert (stale.status, stale.phase) == ("reviewing", "review") and stale.triad_raw_results[0]["pending_invocation_id"]

    if consumer == "reference":
        assert resolve_commit_review_reference(world.ctx, _reference(stale)).phase == "review_only"
    elif consumer == "overlap":
        assert _check_overlapping_review_attempt(world.ctx) is None and not world.ctx._review_resume_pending
    elif consumer == "identical_reissue":
        assert settle_completed_round(world.ctx, world.data, repo_key=stale.repo_key, tool_name="commit_reviewed",
                                      task_id=TASK, review_retry_key="round-1") is not None
    else:
        before = load_state(world.data).attempts
        payload = _json.loads(_handle_review_status(world.ctx, task_id=TASK))
        assert payload["review_reference"]["review_record_id"] == world.record_id, payload
        assert load_state(world.data).attempts == before, "review_status writes nothing"
        return
    repaired = _saved(world)
    assert (repaired.status, repaired.phase) == ("reviewed", "review_only")
    assert not any(row.get("pending_invocation_id") for row in repaired.triad_raw_results)
    assert rl.load_record(world.data, world.record_id)["verdict"]["aggregate"] == "FAIL"


@pytest.mark.parametrize("evidence", ["missing_record_id", "unreadable_record", "record_seat_naming_no_operation"])
def test_a_prefix_row_without_exact_settled_evidence_stays_held(tmp_path, monkeypatch, evidence):
    """Settlement is proved only positively: a record with no counted seat, a counted seat reopened to a successor,
    or one naming no operation proves nothing, whatever ``counted_pending`` alone would say."""
    from ouroboros.review_state import update_state
    from ouroboros.tools.commit_gate import resolve_commit_review_reference

    world = _commit_world(tmp_path, monkeypatch, phase="review")
    _prefix_shape(world)
    if evidence == "missing_record_id":
        update_state(world.data, lambda state: setattr(state.attempts[-1], "review_record_id", ""))
    elif evidence == "foreign_binding":
        rl.revise_record(world.data, world.record_id, lambda payload: {
            **payload, "fingerprints": {**payload["fingerprints"], "binding": "another-subject"}})
    elif evidence == "unreadable_record":
        rl.record_path(world.data, world.record_id).write_text("{not json", encoding="utf-8")
    elif evidence in {"empty_record_roster", "reopened_record_seat", "record_seat_naming_no_operation"}:
        def seats(payload):
            rows = [] if evidence == "empty_record_roster" else [dict(row) for row in payload["rows"]]
            for row in rows[1:]:
                if evidence == "reopened_record_seat":
                    row.update(operation_id="op-s2b", status="pending", operation_state="in_flight",
                               continuations=[{"operation_id": "op-s2b", "supersedes": "op-s2"}])
                else:
                    row.pop("operation_id", None)
            return {**payload, "rows": rows}
        rl.revise_record(world.data, world.record_id, seats)
    else:
        update_state(world.data, lambda state: state.attempts[-1].triad_raw_results[1].update(
            operation_state="in_flight", late_result_pending=True))

    with pytest.raises(ValueError, match="missing or no longer has its exact evidence"):
        resolve_commit_review_reference(world.ctx, _reference(_saved(world)))

    kept = _saved(world)
    assert (kept.status, kept.phase) == ("reviewing", "review") and kept.triad_raw_results[0]["pending_invocation_id"]


@pytest.mark.parametrize("record", ["settled", "missing"])
def test_a_compacted_settled_row_still_names_its_review_for_an_explicit_continuation(tmp_path, monkeypatch, record):
    """A settled row compacted outside the newest-50 window keeps continuation through its exact settled record
    (whose seats keep their retained sources); without that record the refusal stays honest."""
    from ouroboros.review_state import update_state
    from ouroboros.review_state_custody import _strip_attempt_heavy_payload
    from ouroboros.tools.commit_gate import resolve_commit_review_reference

    world = _commit_world(tmp_path, monkeypatch)
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (world.attempt, [_seat("s1"), _seat("s2")], ""))
    assert review_pause._settled_aggregate(world.left) == "PASS"
    update_state(world.data, lambda state: _strip_attempt_heavy_payload(state.attempts[-1]))
    assert _saved(world).raw_stripped and _saved(world).triad_raw_results == []
    if record == "missing":
        rl.record_path(world.data, world.record_id).unlink()
        with pytest.raises(ValueError, match="missing or no longer has its exact evidence"):
            resolve_commit_review_reference(world.ctx, _reference(_saved(world)))
        return
    assert resolve_commit_review_reference(world.ctx, _reference(_saved(world))).raw_stripped


def test_a_definite_pre_dispatch_refusal_ends_custody_but_is_no_verdict(tmp_path, monkeypatch):
    """A counted seat whose start was definitely refused (``not_dispatched``) is that operation's terminal fact: its
    token closes and the phase ends, so nothing holds the next candidate, yet no verdict is read into it. Its round
    is not collected as a decided review, so the next identical call dispatches a new wave."""
    from ouroboros.review_state import _attempt_has_active_review_custody, settle_completed_round
    from ouroboros.tools.commit_gate import _check_overlapping_review_attempt, resolve_commit_review_reference

    world = _commit_world(tmp_path, monkeypatch)
    refused = {**_seat("s2"), "status": "not_dispatched", "operation_state": "not_dispatched", "raw_text": "",
               "failure_code": "START_UNSENT", "error": "the start was refused before any send"}
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (world.attempt, [_seat("s1"), refused], ""))

    aggregate = review_pause._settled_aggregate(world.left)

    assert aggregate not in ("PASS", "FAIL"), aggregate
    saved = _saved(world)
    second = saved.triad_raw_results[1]
    assert second["operation_state"] == "not_dispatched" and not second.get("pending_invocation_id"), second
    assert (saved.status, saved.phase, saved.late_result_pending) == ("reviewed", "review_only", False)
    assert not _attempt_has_active_review_custody(saved)
    assert _check_overlapping_review_attempt(world.ctx) is None and not world.ctx._review_resume_pending
    assert settle_completed_round(world.ctx, world.data, repo_key=saved.repo_key, tool_name="commit_reviewed",
                                  task_id=TASK, review_retry_key="round-1") is None
    assert resolve_commit_review_reference(world.ctx, _reference(saved)).phase == "review_only"


@pytest.mark.parametrize("roster", ["empty", "reserved"])
def test_a_roster_reserved_before_dispatch_stays_held_and_unrepaired(tmp_path, monkeypatch, roster):
    """A row whose roster is still empty or only reserved (``pending_dispatch``) proves no outcome, even beside a
    settled record a naive repair could read: it is not repaired or projected, its own task's next call rejoins it
    instead of buying a new wave, its round is not collected, and its reference stays refused."""
    from ouroboros.review_state import settle_completed_round, update_state
    from ouroboros.tools.commit_gate import _check_overlapping_review_attempt, resolve_commit_review_reference
    from ouroboros.tools.review_change_custody import repair_settled_attempt

    world = _commit_world(tmp_path, monkeypatch, phase="review")
    rl.settle_from_collected(world.data, world.record_id, [
        {**_raw("s1", "m1", parts=("change", "coupling")), "operation_id": "op-s1"},
        {**_raw("s2", "m2"), "operation_id": "op-s2"}])
    rows = [] if roster == "empty" else [{"slot_id": slot, "operation_id": f"op-{slot}", "status": "pending",
                                          "operation_state": "pending_dispatch"} for slot in ("s1", "s2")]
    update_state(world.data, lambda state: setattr(state.attempts[-1], "triad_raw_results", rows))
    before = _saved(world)

    assert repair_settled_attempt(world.data, world.data, before) is None
    with pytest.raises(ValueError, match="missing or no longer has its exact evidence"):
        resolve_commit_review_reference(world.ctx, _reference(before))
    assert _check_overlapping_review_attempt(world.ctx) is None and world.ctx._review_resume_pending
    assert settle_completed_round(world.ctx, world.data, repo_key=before.repo_key, tool_name="commit_reviewed",
                                  task_id=TASK, review_retry_key="round-1") is None
    after = _saved(world)
    assert (after.status, after.phase, after.triad_raw_results) == ("reviewing", "review", rows)


@pytest.mark.parametrize("adviser", [False, True])
def test_storage_holds_a_rounds_checkout_by_custody_until_settled_then_by_its_own_rules(tmp_path, monkeypatch,
                                                                                         adviser):
    """Storage's checkout prune reads the same custody fact. While the wave runs, its round's checkout is held as
    ``review_custody_active``; once the counted seats settle, that hold ends and Storage's own retention rules
    decide (here the author's task has not ended). A running additional adviser keeps it held. Only judged here:
    nothing is deleted."""
    import json

    from ouroboros import review_checking_prune
    from ouroboros.tools.review_change_custody import settle_collected_attempt
    from ouroboros.tools.review_subject import CHECKOUT_MARKER, checkout_token

    world = _commit_world(tmp_path, monkeypatch, adviser=adviser)
    entry = world.data / "review_checkouts" / checkout_token("round-1", task_id=TASK)
    entry.mkdir(parents=True)
    (entry / CHECKOUT_MARKER).write_text(json.dumps({"schema_version": 1, "task_id": TASK}), encoding="utf-8")

    def hold():
        return review_checking_prune._checkout_hold(world.data, entry, rounds=review_checking_prune._review_rounds(
            world.data), sources=set(), live=lambda _task: False, cutoff=0.0)

    assert hold() == "review_custody_active"
    if adviser:
        rl.settle_from_collected(world.data, world.record_id, [
            {**_raw("s1", "m1", parts=("change", "coupling")), "operation_id": "op-s1"},
            {**_raw("s2", "m2"), "operation_id": "op-s2"}])
        settle_collected_attempt(world.data, world.attempt, [_seat("s1"), _seat("s2")],
                                 rl.load_record(world.data, world.record_id))
    else:
        monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (world.attempt, [_seat("s1"), _seat("s2")], ""))
        assert review_pause._settled_aggregate(world.left) == "PASS"

    assert hold() == ("review_custody_active" if adviser else "task_not_terminal")
    assert entry.is_dir()


def _late_wait_write(world, rows, **kwargs):
    """A pending write by a call still holding its snapshot of this attempt's seats (``_finalize_pending_review``)."""
    from ouroboros.tools.commit_gate import _record_commit_attempt

    world.ctx._current_review_attempt_number = 1
    _record_commit_attempt(world.ctx, "candidate", kwargs.pop("status", "reviewing"), triad_raw_results=rows,
                           scope_raw_result={}, pre_review_fingerprint="fp-reviewed", review_retry_key="round-1",
                           **kwargs)


@pytest.mark.parametrize("case", ["late_wait", "late_wait_adviser_running", "cyber_terminal_write"])
def test_a_stale_pending_write_after_settlement_reopens_nothing(tmp_path, monkeypatch, case):
    """#2587: once a collector settled the counted seats, a write from a call that still holds its earlier pending
    snapshot of the same operations adds nothing: no second attempt row (a late one never expires), no reopened
    phase, no token back on a settled seat and no late flag raised by Cyber's terminal write. The settled FAIL stays,
    nothing holds the next candidate, a running adviser keeps its own custody and the counted verdict stays
    collectible at $0."""
    import copy

    from ouroboros import config
    from ouroboros.review_state import _attempt_has_active_review_custody, load_state, settle_completed_round
    from ouroboros.tools.commit_gate import _check_overlapping_review_attempt
    from ouroboros.tools.review_change_custody import settle_collected_attempt

    adviser = case == "late_wait_adviser_running"
    world = _commit_world(tmp_path, monkeypatch, adviser=adviser)
    stale = copy.deepcopy(world.attempt.triad_raw_results)
    seats = [_seat("s1"), _seat("s2", text=FAIL_TEXT)]
    if adviser:
        rl.settle_from_collected(world.data, world.record_id, [
            {**_raw("s1", "m1", parts=("change", "coupling")), "operation_id": "op-s1"},
            {**_raw("s2", "m2", answers={"change": _answer("change", "FAIL", [CRITICAL])}), "operation_id": "op-s2"}])
        settle_collected_attempt(world.data, world.attempt, seats, rl.load_record(world.data, world.record_id))
    else:
        monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (world.attempt, seats, ""))
        assert review_pause._settled_aggregate(world.left) == "FAIL"
    settled = _saved(world)

    config.reset_runtime_mode_baseline_for_tests()
    config.initialize_runtime_mode_baseline("cyber_pro" if case == "cyber_terminal_write" else "pro")
    try:
        if case == "cyber_terminal_write":
            _late_wait_write(world, stale, status="reviewed", phase="review_only")
        else:
            _late_wait_write(world, stale, phase="late_wait", late_result_pending=True,
                             block_reason="review_late_result_pending")
    finally:
        config.reset_runtime_mode_baseline_for_tests()

    attempts = load_state(world.data).attempts
    assert [row.attempt for row in attempts] == [1], "no second row for a wave already settled"
    saved = attempts[0]
    assert (saved.status, saved.phase, saved.late_result_pending) == ("reviewed", "review_only", adviser)
    counted = [row for row in saved.triad_raw_results if row["slot_id"] != "a1"]
    assert all(row["operation_state"] == "settled" and not row.get("pending_invocation_id") for row in counted)
    assert counted[1]["raw_text"] == FAIL_TEXT and saved.triad_raw_results == settled.triad_raw_results
    assert _attempt_has_active_review_custody(saved) == adviser
    assert _check_overlapping_review_attempt(world.ctx) is None and not world.ctx._review_resume_pending
    reused = settle_completed_round(world.ctx, world.data, repo_key=saved.repo_key, tool_name="commit_reviewed",
                                    task_id=TASK, review_retry_key="round-1")
    assert reused is not None and reused.attempt == 1


@pytest.mark.parametrize("row_state", ["reviewing", "closed"])
def test_a_later_send_after_a_definite_refusal_is_recorded(tmp_path, monkeypatch, row_state):
    """A definite non-send is no outcome: when that same operation is later sent (a recorded choice sent on its
    repeat), the pending write that carries it is kept, so its custody is never hidden behind the refusal."""
    import copy

    from ouroboros.review_state import load_state, update_state

    world = _commit_world(tmp_path, monkeypatch)

    def refuse(state):
        row = state.attempts[-1]
        row.triad_raw_results[1].update(status="not_dispatched", operation_state="not_dispatched",
                                        late_result_pending=False, pending_invocation_id="")
        if row_state == "closed":
            row.triad_raw_results[0].update(status="ok", operation_state="settled", late_result_pending=False,
                                            pending_invocation_id="", raw_text=_two_part_pass())
            row.status, row.phase, row.late_result_pending = "reviewed", "review_only", False
    update_state(world.data, refuse)
    sent = copy.deepcopy(world.attempt.triad_raw_results)
    sent[1]["pending_invocation_id"] = "inv-s2-sent"

    _late_wait_write(world, sent if row_state == "reviewing" else sent[1:], phase="late_wait",
                     late_result_pending=True, block_reason="review_late_result_pending")

    carried = [row for attempt in load_state(world.data).get_active_attempts() for row in attempt.triad_raw_results
               if row["slot_id"] == "s2"]
    assert [row["pending_invocation_id"] for row in carried] == ["inv-s2-sent"], carried
    assert carried[0]["operation_state"] == "in_flight"


def test_a_recorded_choice_beside_a_running_adviser_is_this_rounds_open_work(tmp_path, monkeypatch):
    """A round whose counted seats settled while an additional adviser still runs, and whose record holds an explicit
    continuation a crash left unprojected, is still this task's open work for the next plain commit call
    (``decided_round_attempts``): the running adviser no longer hides it, so that call rejoins the recorded choice
    rather than buying a competing wave."""
    from ouroboros.tools.commit_gate import _check_overlapping_review_attempt
    from ouroboros.tools.review_change_custody import settle_collected_attempt

    world = _commit_world(tmp_path, monkeypatch, adviser=True)
    rl.settle_from_collected(world.data, world.record_id, [
        {**_raw("s1", "m1", parts=("change", "coupling")), "operation_id": "op-s1"},
        {**_raw("s2", "m2"), "operation_id": "op-s2"}])
    settle_collected_attempt(world.data, world.attempt, [_seat("s1"), _seat("s2")],
                             rl.load_record(world.data, world.record_id))

    def choose(payload):  # the explicit choice reached the record; its projection onto the attempt never ran
        rows = [dict(row) for row in payload["rows"]]
        for row in rows:
            if row.get("seat_id") == "s2":
                row.update(operation_id="op-s2b", status="pending", operation_state="in_flight", continuations=[
                    {"operation_id": "op-s2b", "supersedes": "op-s2", "invocation_id": "inv-s2b"}])
        return {**payload, "rows": rows}
    rl.revise_record(world.data, world.record_id, choose)

    assert _check_overlapping_review_attempt(world.ctx) is None
    assert [attempt.attempt for attempt in world.ctx._review_open_peers] == [1]


@pytest.mark.parametrize("next_reader", ["review_status_and_reference", "another_tasks_commit"])
def test_an_ended_authors_settled_wave_ends_its_review_phase(tmp_path, monkeypatch, next_reader):
    """Independent review, critical: the ended author's producer (``ended_left_review``) settles the wave's record and
    hands the same collected seats to the shared writer before it returns, so the reference ``review_status`` offers
    resolves and another task's next commit is not held by finished work. The FAIL stays the record's."""
    import json

    from ouroboros import config
    from ouroboros.tools.commit_gate import _check_overlapping_review_attempt, resolve_commit_review_reference
    from ouroboros.tools.preflight_review import _handle_review_status
    from ouroboros.tools.registry import ToolContext

    config.reset_runtime_mode_baseline_for_tests()
    config.initialize_runtime_mode_baseline("pro")
    try:
        world = _commit_world(tmp_path, monkeypatch)
        monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (
            world.attempt, [_seat("s1"), _seat("s2", text=FAIL_TEXT)], ""))
        monkeypatch.setattr("ouroboros.late_review_marks.publish_late_review",
                            lambda root, mark: SimpleNamespace(status="saved"))

        assert review_pause.ended_left_review({**world.left, "left": "unwaited"}) == "saved"

        assert rl.load_record(world.data, world.record_id)["verdict"]["aggregate"] == "FAIL"
        saved = _saved(world)
        assert (saved.status, saved.phase, saved.late_result_pending) == ("reviewed", "review_only", False)
        if next_reader == "review_status_and_reference":
            status = json.loads(_handle_review_status(world.ctx, task_id=TASK))
            assert status["review_reference"]["review_record_id"] == world.record_id
            assert resolve_commit_review_reference(world.ctx, _reference(saved)).attempt == 1
        else:
            other = ToolContext(repo_dir=world.repo, drive_root=world.data, task_id="next-author")
            assert _check_overlapping_review_attempt(other) is None
    finally:
        config.reset_runtime_mode_baseline_for_tests()


def test_a_left_waves_counted_outcome_ends_its_phase_at_its_producer_while_an_adviser_runs(tmp_path, monkeypatch):
    """Independent review, critical: the left-wave producer (``_settled_aggregate``) projects counted completion through
    the shared writer even though its record stays pending for a running additional adviser, and sends no whole-wave
    notice yet. A fresh context then collects the counted FAIL at $0 instead of buying a wave, the overlap check holds
    nothing, and the adviser keeps its own custody and checkout."""
    from ouroboros import review_checking_prune
    from ouroboros.review_state import settle_completed_round
    from ouroboros.tools.commit_gate import _check_overlapping_review_attempt
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_subject import checkout_token

    world = _commit_world(tmp_path, monkeypatch, adviser=True)
    running = {**world.attempt.triad_raw_results[-1], "surface": "multi_model_review", "parts": ["change"]}
    seats = [_seat("s1"), _seat("s2", text=FAIL_TEXT), running]
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (world.attempt, seats, ""))

    assert review_pause._settled_aggregate(world.left) == "", "no whole-wave notice while the adviser runs"

    record = rl.load_record(world.data, world.record_id)
    assert record["state"] == "pending" and record["verdict"]["aggregate"] == "FAIL"
    saved = _saved(world)
    adviser = next(row for row in saved.triad_raw_results if row["slot_id"] == "a1")
    assert (saved.status, saved.phase, saved.late_result_pending) == ("reviewed", "review_only", True)
    assert adviser["operation_state"] == "in_flight" and adviser["pending_invocation_id"] == "inv-a1"
    fresh = ToolContext(repo_dir=world.repo, drive_root=world.data, task_id=TASK)
    assert _check_overlapping_review_attempt(fresh) is None and not fresh._review_resume_pending
    reused = settle_completed_round(fresh, world.data, repo_key=saved.repo_key, tool_name="commit_reviewed",
                                    task_id=TASK, review_retry_key="round-1", exclude_attempt=2)
    assert reused is not None and reused.attempt == 1, "the counted FAIL is collected at $0"
    active, _owners = review_checking_prune._review_rounds(world.data)
    assert checkout_token("round-1", task_id=TASK) in active, "the running adviser keeps its checkout"


def test_a_stale_pending_write_after_history_compaction_opens_no_row_that_would_hold_the_next_candidate(
        tmp_path, monkeypatch):
    """Independent review: once the settled row is compacted out of the newest 50, a late pending write from a call
    that still holds its old snapshot finds no rows on it. Its bound settled record now stands for them, so no
    second row opens. Such a row would never expire (it is late), would make this task's next, different intent
    rejoin it and wait, and would keep Storage holding the round's checkout."""
    import copy

    from ouroboros import review_checking_prune
    from ouroboros.review_state import CommitAttemptRecord, load_state, update_state
    from ouroboros.tools.commit_gate import _check_overlapping_review_attempt
    from ouroboros.tools.review_subject import checkout_token

    world = _commit_world(tmp_path, monkeypatch)
    snapshot = copy.deepcopy(world.attempt.triad_raw_results)
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (
        world.attempt, [_seat("s1"), _seat("s2", text=FAIL_TEXT)], ""))
    assert review_pause._settled_aggregate(world.left) == "FAIL"

    def add_history(state):  # ordinary bounded history: fifty newer rows push the settled row out
        for number in range(2, 52):
            state.record_attempt(CommitAttemptRecord(
                ts=f"2026-11-04T{number // 60:02}:{number % 60:02}:00+00:00", commit_message="another review",
                status="reviewed", phase="review_only", paid=True, task_id=f"other-task-{number}",
                repo_key=world.attempt.repo_key, tool_name="commit_reviewed", attempt=1))
    update_state(world.data, add_history)
    assert next(row for row in load_state(world.data).attempts if row.task_id == TASK).raw_stripped
    world.ctx._current_review_record_id = world.record_id

    _late_wait_write(world, snapshot, phase="late_wait", late_result_pending=True,
                     block_reason="review_late_result_pending")

    assert [row.attempt for row in load_state(world.data).attempts if row.task_id == TASK] == [1]
    assert _check_overlapping_review_attempt(world.ctx) is None and not world.ctx._review_resume_pending
    active, _owners = review_checking_prune._review_rounds(world.data)
    assert checkout_token("round-1", task_id=TASK) not in active
    assert rl.load_record(world.data, world.record_id)["verdict"]["aggregate"] == "FAIL"


def _state_writes(monkeypatch):
    """Every actual write of the shared review-state file from here on (a save its no-op comparison skipped is none)."""
    from ouroboros import review_state

    writes, real = [], review_state.write_text_atomic

    def counting(path, *args, **kwargs):
        if pathlib.Path(path).name == "advisory_review.json":
            writes.append(path)
        return real(path, *args, **kwargs)
    monkeypatch.setattr(review_state, "write_text_atomic", counting)
    return writes


def test_an_ended_authors_waiting_wave_rewrites_its_row_only_when_a_seat_closes(tmp_path, monkeypatch):
    """Independent review (perf_lifecycle): the 300 s owed-duty replay of an ended author's wave that still waits for a
    counted seat hands the closed seat to the shared writer on every pass. Only the pass that closes it writes the
    review state; the later passes, which change nothing, write nothing. The running seat keeps its token."""
    world = _commit_world(tmp_path, monkeypatch)
    running = {**world.attempt.triad_raw_results[1], "surface": "multi_model_review", "parts": ["change"]}
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (world.attempt, [_seat("s1"), running], ""))
    monkeypatch.setattr("ouroboros.late_review_marks.publish_late_review", lambda root, mark: SimpleNamespace(status="saved"))
    writes = _state_writes(monkeypatch)

    statuses, per_pass = [], []
    for _ in range(3):
        before = len(writes)
        statuses.append(review_pause.ended_left_review({**world.left, "left": "unwaited"}))
        per_pass.append(len(writes) - before)

    assert statuses == ["waiting"] * 3 and per_pass == [1, 0, 0], (statuses, per_pass)
    saved = _saved(world)
    assert (saved.status, saved.phase) == ("reviewing", "late_wait")
    assert [row.get("pending_invocation_id") for row in saved.triad_raw_results] == [None, "inv-s2"]


def test_a_repeated_collection_of_seats_with_named_evidence_costs_no_state_rewrite(tmp_path, monkeypatch):
    """The saved row keeps a seat's named-evidence inventory as a reference to its producer payload; a repeated
    collection brings the full inventory back, which saves to the same bytes, so nothing is rewritten."""
    from ouroboros.tools.review_change_custody import settle_collected_attempt

    world = _commit_world(tmp_path, monkeypatch, adviser=True)
    rl.settle_from_collected(world.data, world.record_id, [
        {**_raw("s1", "m1", parts=("change", "coupling")), "operation_id": "op-s1"},
        {**_raw("s2", "m2"), "operation_id": "op-s2"}])
    record = rl.load_record(world.data, world.record_id)
    usage = {"checking_evidence": {"named_evidence": [{"path": "ouroboros/a.py", "lines": "1-9"}]}}
    seats = [_seat(slot, response_ref=f"obs:{slot}", usage=usage) for slot in ("s1", "s2")]
    settle_collected_attempt(world.data, world.attempt, seats, record)
    saved = _saved(world)
    held = [row for row in saved.triad_raw_results if row.get("slot_id") in ("s1", "s2")]
    assert held and all(set(row["usage"]["checking_evidence"]["named_evidence"]) == {
        "retained_in", "sha256", "bytes", "file_count"} for row in held)
    writes = _state_writes(monkeypatch)

    settle_collected_attempt(world.data, world.attempt, seats, record)

    assert writes == [] and _saved(world) == saved


def test_a_counted_outcome_beside_a_running_adviser_costs_no_state_rewrite(tmp_path, monkeypatch):
    """Independent review (perf_lifecycle): once counted completion is projected while an additional adviser still
    runs, every commit call's overlap check and a repeated collection of the same seats leave the review state
    unwritten; the row stays exactly as projected and the adviser keeps its custody."""
    from ouroboros.tools.commit_gate import _check_overlapping_review_attempt
    from ouroboros.tools.review_change_custody import settle_collected_attempt

    world = _commit_world(tmp_path, monkeypatch, adviser=True)
    rl.settle_from_collected(world.data, world.record_id, [
        {**_raw("s1", "m1", parts=("change", "coupling")), "operation_id": "op-s1"},
        {**_raw("s2", "m2"), "operation_id": "op-s2"}])
    record = rl.load_record(world.data, world.record_id)
    settle_collected_attempt(world.data, world.attempt, [_seat("s1"), _seat("s2")], record)
    projected = _saved(world)
    assert (projected.status, projected.phase, projected.late_result_pending) == ("reviewed", "review_only", True)
    writes = _state_writes(monkeypatch)

    for _ in range(3):
        assert _check_overlapping_review_attempt(world.ctx) is None and not world.ctx._review_resume_pending
    settle_collected_attempt(world.data, world.attempt, [_seat("s1"), _seat("s2")], record)

    assert writes == [] and _saved(world) == projected
    adviser = next(row for row in projected.triad_raw_results if row["slot_id"] == "a1")
    assert adviser["operation_state"] == "in_flight" and adviser["pending_invocation_id"] == "inv-a1"


@pytest.mark.parametrize("stale", ["counted", "scope", "adviser"])
def test_a_projected_row_whose_closed_seat_kept_its_token_holds_nothing(tmp_path, monkeypatch, stale):
    """An old writer's row already in the settled projection whose closed seat (counted, on the scope roster, or a
    finished adviser its record confirms) kept its start token holds nothing (#2710: the seat's own settled
    operation outranks the leftover token), so the overlap check neither waits on it nor rewrites the state."""
    from ouroboros.review_state import _attempt_has_active_review_custody, _attempt_review_roster_rows, update_state
    from ouroboros.tools.commit_gate import _check_overlapping_review_attempt

    world = _commit_world(tmp_path, monkeypatch, phase="review", adviser=stale == "adviser",
                          scope="listed" if stale == "scope" else False)
    rl.settle_from_collected(world.data, world.record_id, [
        {**_raw("s1", "m1", parts=("change", "coupling")), "operation_id": "op-s1"},
        {**_raw("s2", "m2"), "operation_id": "op-s2"}, *([{**_raw("a1", "m3"), "operation_id": "op-a1"}]
                                                           if stale == "adviser" else [])])

    def old_projection(state):  # each seat terminal, its token kept, the row projected
        row = state.attempts[-1]
        for seat in _attempt_review_roster_rows(row):
            seat.update(operation_state="settled", late_result_pending=False, status="responded", raw_text="[]")
        row.status, row.phase, row.late_result_pending = "reviewed", "review_only", False
    update_state(world.data, old_projection)
    assert not _attempt_has_active_review_custody(_saved(world))
    writes = _state_writes(monkeypatch)

    for _ in range(2):
        assert _check_overlapping_review_attempt(world.ctx) is None and not world.ctx._review_resume_pending

    kept = _saved(world)
    assert writes == [] and not _attempt_has_active_review_custody(kept), writes
    assert all(row.get("pending_invocation_id") for row in _attempt_review_roster_rows(kept)), "nothing was rewritten"
    assert (kept.status, kept.phase) == ("reviewed", "review_only")


@pytest.mark.parametrize("adviser", ["none", "settled", "running", "different_operation"])
def test_storages_checkout_pass_repairs_an_old_writers_finished_row_by_its_exact_record(tmp_path, monkeypatch, adviser):
    """#2710: before it judges custody the checkout pass repairs a finished row an old writer left reviewing with
    closed seats' start tokens, from its exact settled record, in one locked write (the next pass writes nothing), so
    Storage's own rules decide its checkout (here the author's task still runs). An adviser its attempt still holds
    in flight keeps the review hold whatever its record says; the owner's Free listing only reads."""
    import json

    from ouroboros import review_checking_prune
    from ouroboros.review_state import load_state, update_state
    from ouroboros.tools.review_subject import CHECKOUT_MARKER, checkout_token

    running = adviser in {"running", "different_operation"}
    world = _commit_world(tmp_path, monkeypatch, phase="review", adviser=adviser != "none")
    _prefix_shape(world)
    if running:  # the old writer merged terminal seats only: a seat still in flight kept its row
        update_state(world.data, lambda state: state.attempts[-1].triad_raw_results[-1].update(
            operation_state="in_flight", late_result_pending=True, status="error"))
    if adviser in {"settled", "different_operation"}:
        rl.settle_from_collected(world.data, world.record_id, [
            {**_raw("a1", "m3"), "operation_id": "op-a1"}])
    if adviser == "different_operation":
        def change_operation(payload):
            rows = [dict(row) for row in payload["rows"]]
            next(row for row in rows if row["seat_id"] == "a1")["operation_id"] = "op-a1-successor"
            return {**payload, "rows": rows}
        rl.revise_record(world.data, world.record_id, change_operation)
    entry = world.data / "review_checkouts" / checkout_token("round-1", task_id=TASK)
    entry.mkdir(parents=True)
    (entry / CHECKOUT_MARKER).write_text(json.dumps({"schema_version": 1, "task_id": TASK}), encoding="utf-8")
    before = load_state(world.data).attempts
    assert entry.name in review_checking_prune._review_rounds(world.data)[0], "the old row reads as custody"
    assert load_state(world.data).attempts == before, "Free's listing writes nothing"
    writes = _state_writes(monkeypatch)

    holds, per_pass = [], []
    for _ in range(2):
        count = len(writes)
        holds.append(review_checking_prune._checkout_hold(world.data, entry, rounds=review_checking_prune._review_rounds(
            world.data, repair=True), sources=set(), live=lambda: set(), cutoff=0.0))
        per_pass.append(len(writes) - count)

    assert holds == ["review_custody_active" if running else "task_not_terminal"] * 2 and entry.is_dir(), holds
    assert per_pass == [1, 0], per_pass
    repaired = _saved(world)
    assert (repaired.status, repaired.phase) == ("reviewed", "review_only")
    seats = {row["slot_id"]: row for row in repaired.triad_raw_results}
    assert not any(seats[slot].get("pending_invocation_id") for slot in ("s1", "s2"))
    if running:
        assert seats["a1"]["operation_state"] == "in_flight" and seats["a1"]["pending_invocation_id"] == "inv-a1"


def _mixed_commit_world(tmp_path, monkeypatch):
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.review_waiting import acknowledge_delivery, received_whole
    from ouroboros.task_results import write_task_result
    from ouroboros.working_checkpoint import flush_content_acks
    from tests.test_review_waiting import _receipt

    world = _commit_world(tmp_path, monkeypatch, adviser=True)
    rl.settle_from_collected(world.data, world.record_id, [
        {**_raw("s1", "m1", parts=("change", "coupling")), "operation_id": "op-s1"}, {**_raw("s2", "m2"), "operation_id": "op-s2"}])
    rl.revise_record(world.data, world.record_id, lambda cur: {**cur, "state": "settled", "review_wave_id": "round-1"})
    rl.note_author_decision(world.data, world.record_id, {"disposition": "accepted", "rationale": "counted pass"})
    world.ack = lambda rows: (acknowledge_delivery(world.ctx, _receipt(world.ctx, rl.load_record(world.data, world.record_id), rows)),
                              flush_content_acks(world.ctx))
    world.end_task = lambda: write_task_result(world.data, TASK, "completed", chat_id=1)
    world.mark = lambda mark_id: ChronicleStore(world.data).get(mark_id)
    world.whole = lambda rec: received_whole(rec, rec, task_id=TASK)
    return world


def test_mixed_left_wave_reuses_same_record_and_duty_across_custody_recollection_and_late_mark(tmp_path, monkeypatch):
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.owner_mailbox import acknowledge_transcript_entry, drain_owner_entries
    from ouroboros.owner_wait import park_for_left_review
    from ouroboros.tools.commit_gate import resolve_commit_review_reference

    world = _mixed_commit_world(tmp_path, monkeypatch)
    monkeypatch.setattr(review_pause, "notify_when_settled", lambda rows, cb, settled_keys=(): cb(
        sum(str(r.get("attempt_key") or "") not in set(settled_keys) for r in rows if r.get("attempt_key"))) or True)
    running_a1 = {**world.attempt.triad_raw_results[-1], "surface": "multi_model_review", "parts": ["change"]}
    monkeypatch.setattr(review_pause, "_left_seats", lambda _rec, **_: (_saved(world), [_seat("s1"), _seat("s2"), running_a1], ""))
    world.ctx._review_detached_operations = [{"retry_key": "round-1", "slot_id": "s2", "operation_id": "op-s2",
                                              "attempt_key": "k-s2", "reason": review_pause.ADDRESSED_EVENT}]
    world.ctx._review_settled_attempts = {"k-s2": object()}
    wait1 = review_pause.watch_left_review(world.ctx, surface="commit", retry_key="round-1", attempt=1, record_id=world.record_id, reissue="commit_reviewed")
    [early] = drain_owner_entries(world.data, TASK, set(), 1)
    assert wait1["msg_id"] == early["msg_id"] and early["msg_id"].endswith(":custody")
    assert early["text"].startswith("[Review custody]") and early["review_feedback"]["settled"] is False
    assert early["review_feedback"]["record_id"] == world.record_id and acknowledge_transcript_entry(world.data, TASK, early, attempt_key=1)
    assert not park_for_left_review(SimpleNamespace(_ctx=world.ctx), SimpleNamespace(owner_msg_seen={early["msg_id"]}), "ack", None)
    assert (_saved(world).status, _saved(world).phase, _saved(world).late_result_pending) == ("reviewed", "review_only", True)
    assert resolve_commit_review_reference(world.ctx, _reference(_saved(world))).attempt == 1
    [duty_id] = list(_owed_rows(world.data))
    world.ack(rl.load_record(world.data, world.record_id)["rows"][:2])
    assert review_pause.ended_left_review({**_owed_rows(world.data)[duty_id]["left_review"], "left": "unwaited"}) == "waiting"

    monkeypatch.setattr(review_pause, "_left_seats", lambda _rec, **_: (_saved(world), [_seat("s1"), _seat("s2"), _seat("a1", text=FAIL_TEXT)], ""))
    wait2 = review_pause.watch_left_review(world.ctx, surface="commit", retry_key="round-1", attempt=1, record_id=world.record_id, reissue="commit_reviewed")
    assert wait2["duty_id"] == duty_id and list(_owed_rows(world.data)) == [duty_id]
    [final] = drain_owner_entries(world.data, TASK, set(), 1)
    assert wait2["msg_id"] == final["msg_id"] == early["msg_id"].removesuffix(":custody")
    assert final["text"].startswith("[Review settled]") and final["review_feedback"] == {**final["review_feedback"], "record_id": world.record_id, "settled": True}
    assert acknowledge_transcript_entry(world.data, TASK, final, attempt_key=1)
    review_pause.watch_left_review(world.ctx, surface="commit", retry_key="round-1", attempt=1, record_id=world.record_id, reissue="commit_reviewed")
    assert drain_owner_entries(world.data, TASK, set(), 1) == []
    settled = rl.load_record(world.data, world.record_id)
    assert not rl.open_additional_seats(settled) and not world.whole(settled) and len(settled["verdict"]["additional_findings"]) == 1
    assert settled["verdict"]["aggregate"] == "PASS" and settled["author_decision"]["disposition"] == "accepted"
    duty = _owed_rows(world.data)[duty_id]["left_review"]
    world.ack(settled["rows"])
    assert review_pause.ended_left_review({**duty, "left": "unwaited"}) == "collected"
    world.end_task()
    assert replay_owed_late_reviews(world.data)["settled"] == 1 and _owed_rows(world.data) == {}
    assert (world.mark(duty_id)["review"]["outcome"]["verdict"], world.mark(duty_id)["review"]["outcome"]["additional"], world.mark(duty_id)["review"]["outcome"]["unheard"]) == ("PASS", 1, 0)
    assert review_pause.ended_left_review(duty) == "unchanged" and replay_owed_late_reviews(world.data)["settled"] == 0


@pytest.mark.parametrize("operation_state", ["custody_lost", "settled"])
def test_left_notice_distinguishes_lost_custody_from_a_saved_terminal_error(tmp_path, monkeypatch, operation_state):
    from ouroboros.owner_mailbox import drain_owner_entries

    world = _mixed_commit_world(tmp_path, monkeypatch)
    adviser = _seat("a1", operation_state=operation_state, status="error", raw_text="", error="synthetic review error")
    monkeypatch.setattr(review_pause, "_left_seats", lambda _rec, **_: (_saved(world), [_seat("s1"), _seat("s2"), adviser], ""))
    monkeypatch.setattr(review_pause, "notify_when_settled", lambda _rows, cb, settled_keys=(): cb(1) or True)
    world.ctx._review_detached_operations = [{"retry_key": "round-1", "attempt_key": "missing-local-key",
                                              "reason": review_pause.ADDRESSED_EVENT}]
    wait = review_pause.watch_left_review(world.ctx, surface="commit", retry_key="round-1", attempt=1,
                                          record_id=world.record_id, reissue="commit_reviewed")
    stored = rl.load_record(world.data, world.record_id)
    assert stored["state"] == "settled" and stored["verdict"]["aggregate"] == "PASS"
    assert next(row for row in stored["rows"] if row["seat_id"] == "a1")["operation_state"] == operation_state
    [notice] = drain_owner_entries(world.data, TASK, set(), 1)
    lost = operation_state == "custody_lost"
    assert notice["msg_id"].endswith(":custody") is lost and wait["done"] and wait["noticed"]
    assert notice["review_feedback"]["settled"] is not lost
    assert notice["review_feedback"]["unknown_seats"] == wait["unknown_seats"] == int(lost)


@pytest.mark.parametrize("history", ["stale", "reopened_stripped", "compacted", "compacted_complete", "missing"])
def test_stale_compacted_or_missing_mixed_attempt_distinctions(tmp_path, monkeypatch, history):
    from ouroboros.review_operation import controller_identity
    from ouroboros.review_state import update_state

    world = _mixed_commit_world(tmp_path, monkeypatch)
    world.ack(rl.load_record(world.data, world.record_id)["rows"][:2])
    assert review_pause.owe_unwaited_review(world.ctx, surface="commit", retry_key="round-1", record_id=world.record_id, attempt=1)
    world.end_task()
    (duty_id, row), = _owed_rows(world.data).items()
    if history == "stale":
        monkeypatch.setattr(review_pause, "_left_seats", lambda _rec, **_: (_saved(world), [_seat("s1"), _seat("s2"), _seat("a1", operation_id="op-stale", text=FAIL_TEXT)], ""))
        assert review_pause.settle_left_review(world.data, row) == "waiting" and world.mark(duty_id) is None
        return
    if history == "reopened_stripped":
        update_state(world.data, lambda st: setattr(st.attempts[-1], "raw_stripped", True))
        row["controller"] = {**controller_identity(), "session": ""}
        assert _saved(world).raw_stripped and review_pause._left_seats(row["left_review"])[2] == ""
        assert review_pause.settle_left_review(world.data, row) == "waiting" and world.mark(duty_id) is None
        return
    if history in {"compacted", "compacted_complete"}:
        if history == "compacted_complete":
            rl.settle_from_collected(world.data, world.record_id, [
                {**_raw("a1", "m3", answers={"change": _answer("change", "FAIL", [CRITICAL])}), "operation_id": "op-a1", "review_wave_id": "round-1"}])
        update_state(world.data, lambda st: (setattr(st.attempts[-1], "raw_stripped", True), setattr(st.attempts[-1], "triad_raw_results", []), setattr(st.attempts[-1], "scope_raw_result", {})))
        monkeypatch.setattr("ouroboros.review_operation.collect_recorded_review_actor", lambda *_a, **_kw: pytest.fail("compacted row recovered"))
        probe = dict(row["left_review"])
        assert review_pause._settled_aggregate(probe) == ("PASS" if history == "compacted_complete" else "")
        row["controller"] = {**controller_identity(), "session": ""}
        if history == "compacted":
            with monkeypatch.context() as live:
                live.setattr("ouroboros.review_state_custody.wave_has_live_review_operation", lambda *_a, **_kw: True)
                assert review_pause.settle_left_review(world.data, row) == "waiting"
    else:
        update_state(world.data, lambda st: st.attempts.clear())
        row["controller"] = {**controller_identity(), "birth": "earlier", "session": "before-exec"}
    assert review_pause.settle_left_review(world.data, row) == "saved"
    after = rl.load_record(world.data, world.record_id)
    assert rl.open_additional_seats(after) is (history != "compacted_complete") and after["author_decision"]["disposition"] == "accepted"
    mark = world.mark(duty_id)
    assert (mark["review"]["outcome"]["verdict"], mark["review"]["outcome"]["unheard"]) == ("PASS", 0 if history == "compacted_complete" else 1)
    assert ("compacted and keeps no seat roster" if "compacted" in history else "not in the review state") in mark["text"]
    assert "per-seat attempt details are unavailable" in mark["text"] and "saved ledger outcome is retained" in mark["text"]
    assert "its record could not be read" not in mark["text"] and "every seat's outcome stays unknown" not in mark["text"]


# --- a paid wave no owed row names reaches its room once its author can no longer collect it (K04 late) --------

def _left_marks(world):
    from ouroboros.chronicle_store import ChronicleStore, is_late_review_mark

    return [mark for mark in ChronicleStore(world.data).active_marks(None) if is_late_review_mark(mark)]


def _end(world, task_id=TASK, status="completed", **fields):
    from ouroboros.task_results import write_task_result

    write_task_result(world.data, task_id, status, chat_id=1, **fields)


def _held(world):
    from ouroboros.review_state import _attempt_has_active_review_custody

    return _attempt_has_active_review_custody(_saved(world))


def test_a_held_paid_wave_no_row_names_is_marked_once_after_its_task_ended(tmp_path, monkeypatch):
    """Its buyer ended mid-wave and wrote no duty: once the task is over, the replay derives the duty, collects at $0,
    keeps ONE mark in the task's room and only then closes the row; a second pass writes nothing. No owed row is ever
    written for it, and a living task's wave is not touched."""
    import json

    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.late_review_marks import replay_owed_late_reviews

    world = _commit_world(tmp_path, monkeypatch)
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (_saved(world), [_seat("s1"), _seat("s2", text=FAIL_TEXT)], ""))
    _end(world, status="running")
    assert replay_owed_late_reviews(world.data) == {"settled": 0, "waiting": 0, "retired": 0, "failed": 0}
    assert _held(world) and _left_marks(world) == [], "a living author keeps its wave"

    _end(world)
    assert replay_owed_late_reviews(world.data) == {"settled": 1, "waiting": 0, "retired": 0, "failed": 0}
    [mark] = _left_marks(world)
    assert mark["room_id"] == "1" and mark["review"]["outcome"]["verdict"] == "FAIL"
    source = json.loads(read_actor_source_bytes(world.data, TASK, mark["target_ref"]))
    assert (source["left"], source["reason"]) == ("uncollected", "task_ended"), "the derived rule's own reason"
    assert "started 2026-11-03T20:00:00+00:00" in mark["text"] and "Its record now reads FAIL" in mark["text"]
    assert not _held(world) and (_saved(world).status, _saved(world).phase) == ("reviewed", "review_only")
    assert _owed_rows(world.data) == {}
    assert replay_owed_late_reviews(world.data)["settled"] == 0 and len(_left_marks(world)) == 1


def test_a_wave_an_owed_row_names_is_left_to_that_row(tmp_path, monkeypatch):
    from ouroboros.late_review_marks import replay_owed_late_reviews

    world = _commit_world(tmp_path, monkeypatch)
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (_saved(world), [_seat("s1"), _seat("s2")], ""))
    assert review_pause.owe_unwaited_review(world.ctx, surface="commit", retry_key="round-1", record_id=world.record_id)
    [duty_id] = list(_owed_rows(world.data))
    _end(world)
    assert replay_owed_late_reviews(world.data) == {"settled": 1, "waiting": 0, "retired": 0, "failed": 0}
    [mark] = _left_marks(world)
    assert mark["id"] == duty_id and "that its author stopped waiting for" in mark["text"] and not _held(world)


def test_a_living_continue_successor_keeps_its_predecessors_wave(tmp_path, monkeypatch):
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.owner_continue import binding_sha

    world = _commit_world(tmp_path, monkeypatch)
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (_saved(world), [_seat("s1"), _seat("s2")], ""))
    binding = {"predecessor_task_id": TASK, "successor_task_id": "continued-author"}
    _end(world, continued_by={"successor_task_id": "continued-author", "binding": binding,
                              "binding_sha256": binding_sha(binding), "state": "admitted"})
    _end(world, "continued-author", "running")
    assert replay_owed_late_reviews(world.data)["settled"] == 0 and _held(world) and _left_marks(world) == []
    _end(world, "continued-author")
    assert replay_owed_late_reviews(world.data)["settled"] == 1 and not _held(world) and len(_left_marks(world)) == 1


@pytest.mark.parametrize("record", ["bound", "none"])
def test_a_seat_that_may_still_return_keeps_the_wave_waiting_with_or_without_a_record(tmp_path, monkeypatch, record):
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.review_state import update_state

    world = _commit_world(tmp_path, monkeypatch)
    if record == "none":
        update_state(world.data, lambda state: setattr(state.attempts[-1], "review_record_id", ""))
    running = {**_seat("s2"), "operation_state": "in_flight", "late_result_pending": True, "raw_text": ""}
    monkeypatch.setattr(review_pause, "_left_seats", lambda _record, **_: (_saved(world), [_seat("s1"), running], ""))
    _end(world)
    assert replay_owed_late_reviews(world.data) == {"settled": 0, "waiting": 1, "retired": 0, "failed": 0}
    assert _held(world) and _left_marks(world) == [], "nothing is published while a seat may still return"
    monkeypatch.setattr(review_pause, "_left_seats", lambda _record, **_: (_saved(world), [_seat("s1"), _seat("s2")], ""))
    assert replay_owed_late_reviews(world.data)["settled"] == 1 and len(_left_marks(world)) == 1 and not _held(world)


def test_the_mark_lands_before_the_row_closes_and_a_crash_between_converges_without_a_second_mark(tmp_path, monkeypatch):
    """Publish first, then close: a publication that failed leaves the row held for the next pass (never closed with
    no mark), and a pass that died after its mark closes the row through that very mark."""
    from ouroboros import late_review_marks as late
    from ouroboros.late_review_marks import replay_owed_late_reviews

    world = _commit_world(tmp_path, monkeypatch)
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (_saved(world), [_seat("s1"), _seat("s2")], ""))
    _end(world)
    with monkeypatch.context() as refused:
        refused.setattr(late, "_publish", lambda root, mark_id, facts: late.LateReviewMark("failed", mark_id))
        replay_owed_late_reviews(world.data)
    assert _held(world) and _left_marks(world) == [], "no close before the mark is in view"
    with monkeypatch.context() as crash:
        crash.setattr(review_pause, "_close_left_attempt", lambda *_a, **_k: None)  # dies right after publishing
        replay_owed_late_reviews(world.data)
    assert _held(world) and len(_left_marks(world)) == 1
    assert replay_owed_late_reviews(world.data)["settled"] == 1 and not _held(world)
    assert len(_left_marks(world)) == 1 and replay_owed_late_reviews(world.data)["settled"] == 0


def test_a_publication_kept_owed_names_its_wave_so_its_held_attempt_yields_one_mark(tmp_path, monkeypatch):
    """The author's duty (keyed by its attempt number, as a commit's author keys it) publishes into a store that cannot
    serve: its row becomes the frozen publication and the attempt stays held. That frozen row still names the wave, so
    later passes derive no second duty for it: when the store recovers, the wave has ONE mark and its row closes."""
    from ouroboros import late_review_marks

    world = _commit_world(tmp_path, monkeypatch)
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (_saved(world), [_seat("s1"), _seat("s2", text=FAIL_TEXT)], ""))
    assert review_pause.owe_unwaited_review(world.ctx, surface="commit", retry_key="round-1", record_id=world.record_id,
                                           attempt=1)
    _end(world)
    with monkeypatch.context() as busy:
        busy.setattr(late_review_marks, "_publish", lambda _root, mark_id, _facts: late_review_marks.LateReviewMark(
            "failed", mark_id, "", "StoreBusy"))
        for _ in range(2):
            late_review_marks.replay_owed_late_reviews(world.data)
    from ouroboros import store

    with store.open_store(world.data, write=False) as txn:
        assert len(txn.set_rows(late_review_marks.OWED_SET)) == 1 and _held(world)
    for _ in range(3):
        late_review_marks.replay_owed_late_reviews(world.data)
    assert len(_left_marks(world)) == 1 and not _held(world)


@pytest.mark.parametrize("later", ["bound", "unbound"])
def test_an_attempt_zero_duty_never_publishes_a_later_purchases_answers(tmp_path, later):
    """The same material bought again after a wave with no usable verdict is a new attempt under the same retry key;
    the first purchase's duty (attempt 0, its record named) reads its own attempt, never the newer one's answers,
    whether that one is bound to a record of its own or to none, and never closes the newer one under its record."""
    import json

    from ouroboros import review_state
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolContext

    for sub in ("state", "logs", "locks"):
        (tmp_path / sub).mkdir()
    old = rl.build_wave_record(_facts([_raw("s1", "m1", "error", operation_id="old-op")], task_id=TASK),
                               surface="change", drive_root=tmp_path)
    old.state, old.verdict = "settled", {**old.verdict, "aggregate": "QUORUM_FAILED"}
    rl.write_record(tmp_path, old)
    newer = rl.build_wave_record(_facts([_raw("s1", "m1", "pending", operation_id="new-op", operation_state="in_flight")],
                                        task_id=TASK, pending=True), surface="change", drive_root=tmp_path)
    rl.write_record(tmp_path, newer)

    def purchase(number, record_id, operation, status, raw):
        return review_state.CommitAttemptRecord(
            ts=f"2026-12-0{number}T10:00:00+00:00", commit_message="review", task_id=TASK, tool_name="review_change",
            repo_key="/synthetic", attempt=number, paid=True, status=status, phase="review", review_retry_key="same-round",
            review_record_id=record_id, triad_raw_results=[{"slot_id": "s1", "model_id": "m1", "operation_id": operation,
                                                            "operation_state": "settled", "status": "responded", "raw_text": raw}])
    review_state.update_state(tmp_path, lambda state: state.record_attempt(purchase(1, old.record_id, "old-op", "reviewed",
                                                                                     "first paid answer")))
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=TASK)
    assert review_pause.owe_unwaited_review(ctx, surface="change", retry_key="same-round", record_id=old.record_id)
    second = newer.record_id if later == "bound" else ""
    review_state.update_state(tmp_path, lambda state: state.record_attempt(purchase(2, second, "new-op", "reviewing",
                                                                                     "second paid answer")))
    write_task_result(tmp_path, TASK, "completed", chat_id=1)
    replay_owed_late_reviews(tmp_path)
    from ouroboros.chronicle_store import ChronicleStore, is_late_review_mark

    [mark] = [m for m in ChronicleStore(tmp_path).active_marks(None) if is_late_review_mark(m)
              and m["review"]["subject"]["record_id"] == old.record_id]
    source = json.loads(read_actor_source_bytes(tmp_path, TASK, mark["target_ref"]))
    assert source["attempt_row"]["attempt"] == 1 and source["seats"][0]["raw_text"] == "first paid answer"
    newer_row = next(row for row in review_state.load_state(tmp_path).attempts if row.attempt == 2)
    assert newer_row.review_record_id == second and (later == "bound" or newer_row.status != "reviewed"), newer_row


def test_a_duty_naming_only_its_attempt_number_reads_that_row_after_a_rejoin_bound_a_record_to_it(tmp_path, monkeypatch):
    """A commit author left its wave on mail while the ledger write failed, so its duty names attempt 1 and no record;
    its rejoin then wrote a record, bound it to that same row and collected the seats. The attempt number stays the
    wave's identity: once the task ended the duty reads that row and its mark keeps each seat's answer, never a gap."""
    import json

    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.review_state import update_state
    from ouroboros.tools.commit_gate import _bind_attempt_record_id, watch_left_commit_review
    from ouroboros.tools.review_change_custody import settle_collected_attempt

    world = _commit_world(tmp_path, monkeypatch)
    update_state(world.data, lambda state: setattr(state.attempts[-1], "review_record_id", ""))
    world.ctx._current_review_retry_key, world.ctx._current_review_attempt_number = "round-1", 1
    world.ctx._current_review_record_id = ""  # the gate's ledger write failed
    world.ctx._review_detached_operations = [{"retry_key": "round-1", "slot_id": "s2", "operation_id": "op-s2",
                                              "attempt_key": "k-s2", "reason": review_pause.ADDRESSED_EVENT}]
    monkeypatch.setattr(review_pause, "notify_when_settled", lambda *_a, **_k: False)
    assert watch_left_commit_review(world.ctx)
    [duty] = _owed_rows(world.data).values()
    assert (duty["left_review"]["attempt"], duty["left_review"]["record_id"]) == (1, "")
    _bind_attempt_record_id(world.ctx, world.record_id)  # the rejoin's record, on the same row
    rl.settle_from_collected(world.data, world.record_id, [  # the one writer settles the record before the row takes seats
        {**_raw("s1", "m1", parts=("change", "coupling")), "operation_id": "op-s1"},
        {**_raw("s2", "m2", answers={"change": _answer("change", "FAIL", [CRITICAL])}), "operation_id": "op-s2"}])
    settle_collected_attempt(world.data, _saved(world), [_seat("s1"), _seat("s2", text=FAIL_TEXT)],
                             rl.load_record(world.data, world.record_id))
    _end(world)

    assert replay_owed_late_reviews(world.data)["settled"] == 1
    [mark] = _left_marks(world)
    source = json.loads(read_actor_source_bytes(world.data, TASK, mark["target_ref"]))
    assert source["gap"] == "" and source["record_id"] == "" and source["attempt_row"]["review_record_id"] == world.record_id
    subject = mark["review"]["subject"]
    assert subject["record_id"] == "" and subject["attempt"] == 1
    assert source["settled_record_id"] == subject["settled_record_id"] == world.record_id
    assert [(seat["slot_id"], seat["raw_text"]) for seat in source["seats"]] == [("s1", _two_part_pass()), ("s2", FAIL_TEXT)]
    assert replay_owed_late_reviews(world.data)["settled"] == 0 and len(_left_marks(world)) == 1


@pytest.mark.parametrize("task_drive", ["bound_row", "no_row"])
def test_an_unreadable_root_is_remembered_while_the_duty_reads_its_other_root(tmp_path, task_drive):
    """A duty's attempt row is looked up on every root it admits: with the canonical review state unreadable, the row
    bound to the duty's record on the author's own drive is still read; with no such row there, the final collection
    gets the read failure (a read to retry, the duty stays owed), never a definite gap."""
    from ouroboros.review_state import CommitAttemptRecord, update_state

    canonical, drive = tmp_path / "canonical", tmp_path / "drive"
    for root in (canonical, drive):
        for sub in ("logs", "locks", "state"):
            (root / sub).mkdir(parents=True)
    if task_drive == "bound_row":
        update_state(drive, lambda state: state.record_attempt(CommitAttemptRecord(
            ts="2026-10-16T00:00:00+00:00", commit_message="review", task_id=TASK, tool_name="review_change", attempt=1,
            paid=True, status="reviewed", phase="review", review_record_id="rl-kept", review_retry_key="round-1")))
    (canonical / "state" / "advisory_review.json").write_text("{broken", encoding="utf-8")
    duty = {"surface": "change", "task_id": TASK, "record_id": "rl-kept", "retry_key": "round-1", "attempt": 0,
            "canonical_root": str(canonical), "drive_root": str(drive)}
    if task_drive == "bound_row":
        assert review_pause._left_attempt(duty, strict=True).review_record_id == "rl-kept"
    else:
        with pytest.raises(OSError):
            review_pause._left_attempt(duty, strict=True)


def test_a_wave_its_author_collects_while_the_pass_runs_is_left_as_its_author_closed_it(tmp_path, monkeypatch):
    """The pass's first read only selects: a held wave whose author collects it (its row closes with its own outcome)
    and ends while the pass handles an earlier wave is read again at its turn and left as its author closed it, with no
    mark; the earlier wave nobody collected gets its one mark."""
    from dataclasses import replace

    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.review_state import _attempt_has_active_review_custody, load_state, update_state
    from ouroboros.tools.review_change_custody import settle_collected_attempt

    world = _commit_world(tmp_path, monkeypatch)
    other = rl.build_wave_record(_facts([_raw("s1", "m1"), _raw("s2", "m2")], task_id="collecting-author", pending=True),
                                 surface="commit_gate", drive_root=world.data)
    rl.write_record(world.data, other)
    update_state(world.data, lambda state: state.record_attempt(replace(
        _saved(world), task_id="collecting-author", review_retry_key="round-2", review_record_id=other.record_id)))

    def row(task):
        return next(row for row in load_state(world.data).attempts if row.task_id == task)
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (
        row(record["task_id"]), [_seat("s1"), _seat("s2", text=FAIL_TEXT)], ""))
    settle = review_pause.settle_left_review

    def then_the_other_author_collects(drive_root, duty, **kwargs):
        status = settle(drive_root, duty, **kwargs)
        if duty["left_review"]["task_id"] == TASK:
            settle_collected_attempt(world.data, row("collecting-author"), [_seat("s1"), _seat("s2")],
                                     {"record_id": other.record_id})
            _end(world, "collecting-author")
        return status
    monkeypatch.setattr(review_pause, "settle_left_review", then_the_other_author_collects)
    _end(world)

    assert replay_owed_late_reviews(world.data)["settled"] == 1
    assert [mark["review"]["task_id"] for mark in _left_marks(world)] == [TASK]
    collected = row("collecting-author")
    assert (collected.status, collected.phase) == ("reviewed", "review_only")
    assert not _attempt_has_active_review_custody(collected) and not _attempt_has_active_review_custody(row(TASK))


@pytest.mark.parametrize("writer", ["handback", "death"])
def test_a_duty_written_for_a_held_wave_after_the_pass_started_leaves_it_one_mark(tmp_path, monkeypatch, writer):
    """A duty its author's handback or its owner's death writes for a held wave after the pass's first read names that
    wave at its turn (its row and the owed rows are read again there): the duty delivers it, so two passes place ONE
    mark, the duty's own."""
    import json

    from ouroboros import review_owner_custody
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.chronicle_store import ChronicleStore, is_late_review_mark
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.task_results import write_task_result
    from tests.test_review_owner_loss_collection import DEAD_OWNER, _dead_owners_paid_wave

    if writer == "handback":
        world = _commit_world(tmp_path, monkeypatch)
        root, task = world.data, TASK
        monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (_saved(world), [_seat("s1"), _seat("s2")], ""))

        def write():
            return review_pause.owe_unwaited_review(world.ctx, surface="commit", retry_key="round-1",
                                                    record_id=world.record_id, attempt=1)
    else:
        root, task = tmp_path, "dead-author"
        _dead_owners_paid_wave(root, tool="review_change")

        def write():
            return review_owner_custody.reconcile_review_custody_after_confirmed_process_deaths(root, {DEAD_OWNER})
    write_task_result(root, task, "completed", chat_id=1)
    reason, written = review_owner_custody._uncollected_reason, []

    def meanwhile(drive_root, attempt, owner):
        if not written:
            written.append(write())
        return reason(drive_root, attempt, owner)
    monkeypatch.setattr(review_owner_custody, "_uncollected_reason", meanwhile)
    for _ in range(2):
        replay_owed_late_reviews(root)
    [mark] = [mark for mark in ChronicleStore(root).active_marks(None) if is_late_review_mark(mark)]
    source = json.loads(read_actor_source_bytes(root, task, mark["target_ref"]))
    assert written and source["left"] == ("unwaited" if writer == "handback" else "uncollected")


def test_a_checkout_repair_keeps_a_seat_whose_settled_receipt_does_not_read_now_held(tmp_path, monkeypatch):
    """#3813 K3 (Astra, round 4): the ledger settled on s2's answer, then the process died before the attempt row and the
    mark were written. The checkout pass repairs the held attempt while s2's delegated receipt does not read for now; its
    start's own custody proves the run ended. Base: the unread read becomes plain "no outcome", the custody proof closes
    s2 by the record's status alone, and the next pass skips the receipt and publishes the wave with s2 "failed, no
    answer". The row stays held while its receipt does not read; once it reads, the repair closes s2 with its answer,
    read once, and the owed wave's replay tells the room that answer."""
    from ouroboros import review_owner_custody
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.review_state import load_state
    from ouroboros.tools import review_change_custody as custody

    world = _commit_world(tmp_path, monkeypatch)
    rl.settle_from_collected(world.data, world.record_id, [
        _raw("s1", "m1", parts=("change", "coupling"), operation_id="op-s1"),
        _raw("s2", "m2", operation_id="op-s2", answers={"change": _answer("change", "FAIL", [CRITICAL])})])
    assert rl.load_record(world.data, world.record_id)["state"] == "settled"
    assert review_pause.owe_unwaited_review(world.ctx, surface="commit", retry_key="round-1", record_id=world.record_id,
                                           attempt=1)  # the duty the crash left before its publication
    reads, receipt = [], {"state": "unread"}

    def read(ledger, attempt, row):
        reads.append(row["slot_id"])
        if row["slot_id"] == "s1":
            return {**_seat("s1"), "surface": row["surface"]}, ""
        if receipt["state"] == "unread":
            return None, "OSError: synthetic: the delegated receipt does not read for now"
        return {**_seat("s2", text=FAIL_TEXT), "surface": row["surface"]}, ""

    monkeypatch.setattr(review_owner_custody, "read_seat_outcome", read)
    monkeypatch.setattr(custody, "read_seat_outcome", read, raising=False)
    monkeypatch.setattr(custody, "_invocation_closed", lambda root, attempt, row, surface: (
        "late_settled", {"invocation_id": row["pending_invocation_id"], "run_id": "run-x", "run_state": "completed"}))

    custody.repair_held_attempts(world.data, load_state(world.data))
    s2 = next(row for row in _saved(world).triad_raw_results if row["slot_id"] == "s2")
    assert s2["operation_state"] == "in_flight" and s2["pending_invocation_id"] == "inv-s2", s2
    assert _saved(world).status == "reviewing"
    assert reads.count("s2") == 1, reads  # read once in this pass, never again for the custody proof

    receipt["state"] = "read"
    custody.repair_held_attempts(world.data, load_state(world.data))
    s2 = next(row for row in _saved(world).triad_raw_results if row["slot_id"] == "s2")
    assert s2["operation_state"] != "in_flight" and s2["raw_text"] == FAIL_TEXT, s2

    _end(world)
    replay_owed_late_reviews(world.data)
    [mark] = _left_marks(world)  # the owed wave's replay tells the room s2's own answer, never "failed, no answer"
    assert mark["review"]["outcome"]["verdict"] == "FAIL" and "Its record now reads FAIL, 1 critical" in mark["text"]
    assert "- m-s2 (seat s2): change FAIL (1 critical)" in mark["text"] and "no answer" not in mark["text"], mark["text"]


@pytest.mark.parametrize("failure, checkpoints", [(OSError("the stop's artifact read did not answer"), True),
                                                  (RuntimeError("not a read that may heal"), False)])
def test_a_stop_read_that_may_heal_keeps_the_siblings_already_read_closed_on_the_row(tmp_path, monkeypatch, failure, checkpoints):
    """#3813 finding 5: the seat s2 was stopped and still owes its run's words (``retry: transient``); its sibling s1
    answered whole. The ledger settles on the collection, so the wave is no longer open and the open-wave checkpoint
    never runs; the stop's late read then fails. The failed pass keeps the exact sibling closed on the attempt row (one
    state write), the stop-owing seat holds the row (custody unchanged, status ``failed``, duty owed), and the retry
    writes nothing more. Paired control: an error no retry can heal (``RuntimeError``) checkpoints nothing."""
    from ouroboros import review_owner_custody
    from ouroboros.review_custody import _row_is_pending

    world = _commit_world(tmp_path, monkeypatch)
    owing = {"partial_output": {"retry": "transient", "partial": True, "votes": False, "text": ""}}
    seats = [_seat("s1"), _seat("s2", status="error", failure_code="review_run_cancelled", raw_text="", usage=owing)]
    monkeypatch.setattr(review_pause, "_left_seats", lambda record, **_: (world.attempt, seats, ""))
    monkeypatch.setattr("ouroboros.late_review_marks.publish_late_review", lambda root, mark: SimpleNamespace(status="saved"))
    reads = []

    def unreadable(*args, **kwargs):
        reads.append(1)
        raise failure
    monkeypatch.setattr(review_owner_custody, "recover_stop_words", unreadable)
    writes = _state_writes(monkeypatch)

    statuses, per_pass = [], []
    for _ in range(2):
        before = len(writes)
        statuses.append(review_pause.ended_left_review({**world.left, "left": "unwaited"}))
        per_pass.append(len(writes) - before)

    assert len(reads) == 2, "each pass reached the stop's late read (the wave was not held open by the ledger)"
    assert statuses == ["failed", "failed"] and per_pass == ([1, 0] if checkpoints else [0, 0]), (statuses, per_pass)
    rows = {row["slot_id"]: row for row in _saved(world).triad_raw_results}
    assert _row_is_pending(rows["s2"]) and _held(world) and _left_marks(world) == []
    assert (not _row_is_pending(rows["s1"])) is checkpoints, rows["s1"]


@pytest.mark.parametrize("legacy_duty", [False, True], ids=["new-duty", "pre-pin-duty"])
def test_packed_siblings_of_a_wave_with_a_stop_outage_are_not_opened_again_by_the_retry(tmp_path, monkeypatch, legacy_duty):
    """#3813 finding 5 (the Astra witness, kept whole): a stopped session seat whose artifact read fails four times, a
    FAIL sibling and a coupling seat, all packed. Once the siblings are read and the ledger settled, the failed retries
    open none of their packed prompt or response bodies again; the wave still ends in its one mark and buys nothing."""
    from ouroboros import claudexor_daemon, review_state
    from tests import test_late_review_return as late
    from tests._terminal_answer_pair import B_PATH, meta, transient
    from tests.launcher_network_guard import deny_real_network

    stopped = late._seat("t1", session=True)
    world = late._world(tmp_path, monkeypatch, [stopped, late._seat("s2", verdict="FAIL"), late._seat("cpl", "coupling")])
    run = "run-t1"
    late._started_runs(world.root, stopped, [run])
    whole = "the bug in task.py is active " + "extra context " * 10
    detail = {"summary": {"state": "cancelled", "failure": {"code": "run_cancelled", "safeMessage": "The run was cancelled"}},
              "primaryOutput": meta(B_PATH, whole, preview=whole[:10])}
    engine = late._StopEngine(detail, [transient() for _ in range(4)] + [whole.encode()])
    late._stopped_seat_receipt(world.root, stopped, engine, run, {"delegated_run_started": True, "delegated_run_id": run})
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_: engine)
    if legacy_duty:
        ctx = SimpleNamespace(task_id=late.TASK, drive_root=world.root)
        assert review_pause.owe_unwaited_review(ctx, surface="change", retry_key=late.WAVE, record_id=late.RECORD)
        review_state.update_state(world.root, lambda state: setattr(state.attempts[-1], "owed_roster_publication", False))

    with deny_real_network() as attempts:
        reads = [late._pass(world)]
        assert review_state.load_state(world.root).attempts[-1].owed_roster_publication
        reads.extend(late._pass(world) for _ in range(4))

    assert not attempts
    assert reads[0].count("op-t1_prompt") == 1, reads
    assert all(reads[0].count(f"op-{seat}_{suffix}") == 1 for seat in ("s2", "cpl")
               for suffix in ("prompt", "response")), reads
    assert not any(reads[1:3]), reads  # the retries while the stop's artifact still fails read none of them again
    assert len(late._late_marks(world.root)) == 1 and late._purchases(world.root) == world.purchases
