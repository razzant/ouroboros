"""A recorded review read by reference, and a Required result review that sent nothing (#3418, #2901).

A change, result or skill wave's record is readable by its id from the reservation on, before any seat can be sent, and
settles under that id (``review_change_custody.opened_reservation``). A recorded Continue successor reads the review its
predecessor received at $0, attached without sending authority (``review_collection.collect_change``); the public
``skill_review(skill, review_reference=B)`` reads B before any lifecycle step and never reviews the installed C. A record
whose attempt row is no longer kept is read alone under the reference its wave returned, a key it cannot prove named
(``record_read``). A Required review the delivery could not send names its cause on the review axis and the card's
objective, with no run bound and Presence speech never held.
"""
from __future__ import annotations

import copy
import json
import pathlib
from types import SimpleNamespace

import pytest

from ouroboros import review_ledger
from ouroboros.task_results import write_task_result


def _continue(root, predecessor, successor):
    """The owner's Continue as it is recorded: a hash-bound ``continued_by`` claim on the predecessor's own result."""
    from ouroboros.owner_continue import binding_sha
    from ouroboros.task_store import patch_document

    binding = {"successor_task_id": successor}
    claim = {"successor_task_id": successor, "binding": binding, "binding_sha256": binding_sha(binding),
             "state": "admitted"}
    patch_document(root, predecessor, lambda current: {**current, "continued_by": claim})


def _tasks(root, *, continued=True, author="author-task"):
    for task, status in ((author, "completed"), ("successor-task", "running"), ("stranger-task", "running")):
        write_task_result(root, task, status, chat_id=7)
    if continued:
        _continue(root, author, "successor-task")


@pytest.fixture
def reviewed_b(tmp_path, monkeypatch):
    """Skill ``alpha`` at bytes B reviewed clean by its author task, then its installed files changed to C."""
    from ouroboros.review_ledger import ledger_root
    from ouroboros.skill_loader import compute_content_hash
    from ouroboros.skill_review import review_skill
    from ouroboros.tools.registry import ToolContext
    from tests.test_skill_review_persist_guard import _build_script_skill, _clean_wave

    repo_dir, drive, skills = tmp_path / "repo", tmp_path / "drive", tmp_path / "skills"
    repo_dir.mkdir()
    drive.mkdir()
    skill_dir = _build_script_skill(skills)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills))
    sends = _clean_wave(monkeypatch)
    ctx = ToolContext(repo_dir=repo_dir, drive_root=drive, task_id="author-task")
    outcome = review_skill(ctx, "alpha")
    assert outcome.record_id and outcome.status != "pending" and sends, outcome
    (skill_dir / "scripts" / "run.py").write_text("print('C')\n", encoding="utf-8")
    assert compute_content_hash(skill_dir) != outcome.content_hash
    _tasks(ledger_root(ctx))
    return SimpleNamespace(ctx=ctx, drive=drive, sends=sends, paid=len(sends), outcome=outcome,
                           reference={"record_id": outcome.record_id, "content_hash": outcome.content_hash})


def _no_lifecycle(monkeypatch):
    from ouroboros import skill_review_runner

    monkeypatch.setattr(skill_review_runner, "run_skill_review_lifecycle_blocking",
                        lambda *_a, **_kw: pytest.fail("a reference read starts no review lifecycle"))


def _read_payload(text):
    head, body = text.split("\n", 1)
    return head, json.loads(body)


def test_skill_review_reference_b_reads_b_for_a_continue_successor_and_never_reviews_c(reviewed_b, monkeypatch):
    from ouroboros.review_state import load_state
    from ouroboros.skill_loader import load_review_state
    from ouroboros.tools import skill_exec

    b, ctx = reviewed_b, reviewed_b.ctx
    before = load_review_state(b.drive, "alpha")
    root = review_ledger.ledger_root(ctx)
    original = {row["seat_id"]: row for row in review_ledger.load_record(root, b.outcome.record_id)["rows"]}
    attempts = len(load_state(root).attempts)
    _no_lifecycle(monkeypatch)
    for reader in ("successor-task", "author-task"):  # a recorded Continue successor, and the author itself
        ctx.task_id = reader
        head, payload = _read_payload(skill_exec._handle_review_skill(ctx, skill="alpha", review_reference=b.reference))
        assert head.startswith("Recorded skill review read at $0") and "installed files differ" in head, head
        assert payload["record_id"] == b.outcome.record_id and payload["state"] == "settled"
        assert payload["review_reference"]["task_id"] == "author-task", "the reference keeps its original author"
        assert payload["cost"] == {"usd": 0.0, "unknown": False}
        if reader == "successor-task":
            assert payload["continuable_seats"] == [], "a read grants no continuation"
        link = payload["skill_review_reference"]
        assert link == {"record_id": b.outcome.record_id, "content_hash": b.outcome.content_hash}
        again_head, again = _read_payload(skill_exec._handle_review_skill(ctx, skill="alpha", review_reference=link))
        assert "installed files differ" in again_head and again["skill_review_reference"] == link
        assert {r["seat_id"] for r in again["rows"]} == set(original)
        for row in again["rows"]:
            assert row["outcome"] == original[row["seat_id"]]["outcome"]
            assert row["answers"] == original[row["seat_id"]]["answers"]
        seat = next(row for row in again["rows"] if row["seat_id"] == "t1")
        source = next(ref for ref in seat["source_refs"] if ref.get("role") == "response")
        assert source["seat_id"] == seat["seat_id"] and seat["operation_id"] == original["t1"]["operation_id"]
        assert review_ledger.read_source(root, again["review_reference"]["task_id"], source) == b"[]\nNO_FINDINGS"
    after = load_review_state(b.drive, "alpha")
    assert (after.content_hash, after.record_id, after.status) == (before.content_hash, before.record_id, before.status)
    assert len(load_state(root).attempts) == attempts, "a read starts no attempt"
    assert len(b.sends) == b.paid, "nothing was sent: neither B again nor the installed C"


@pytest.mark.parametrize("case", ["stranger", "other_hash", "no_record"])
def test_skill_review_reference_that_names_no_readable_review_is_refused_at_zero(reviewed_b, monkeypatch, case):
    from ouroboros.review_state import load_state
    from ouroboros.tools import skill_exec
    from ouroboros.tools.tool_result import (
        ToolResult,
        _install_tool_result_sidecar,
        _published_tool_result,
        _restore_tool_result_sidecar,
    )

    b, ctx = reviewed_b, reviewed_b.ctx
    _no_lifecycle(monkeypatch)
    attempts = len(load_state(review_ledger.ledger_root(ctx)).attempts)
    ctx.task_id = "stranger-task" if case == "stranger" else "successor-task"
    reference = {**b.reference, **({"content_hash": "0" * 64} if case == "other_hash" else {}),
                 **({"record_id": "rl-missing"} if case == "no_record" else {})}
    sentinel = object()
    token = _install_tool_result_sidecar(ctx, sentinel)
    try:
        refused = skill_exec._handle_review_skill(ctx, skill="alpha", review_reference=reference)
        typed = _published_tool_result(ctx, sentinel)
    finally:
        _restore_tool_result_sidecar(token)
    assert isinstance(typed, ToolResult) and typed.code == "TOOL_ARG_ERROR" and typed.text == refused, refused
    assert "NO_FINDINGS" not in refused and '"rows"' not in refused, "a refusal shows no review it does not name"
    assert len(b.sends) == b.paid and len(load_state(review_ledger.ledger_root(ctx)).attempts) == attempts


def test_a_successor_cannot_continue_its_predecessors_seats_and_review_change_reads_the_same_record(reviewed_b):
    """Both doors refuse: ``skill_review`` before any lifecycle, the shared collector before any choice or send."""
    from ouroboros.skill_review import continue_skill_review
    from ouroboros.tools.review_change import _handle_review_change
    from ouroboros.tools.review_collection import collect_change

    b, ctx = reviewed_b, reviewed_b.ctx
    ctx.task_id = "successor-task"
    seats = [{"seat_id": "s1", "operation_id": "op-s1"}]
    continued = continue_skill_review(ctx, "alpha", reference=b.reference, continue_seats=seats)
    assert continued.status == "pending" and continued.dispatch_refusal_code == "TOOL_ARG_ERROR"
    assert "does not name this author's review record" in continued.error and continued.total_usd == 0.0, continued.error
    shared = {"record_id": b.outcome.record_id, "task_id": "author-task", "surface": "skill"}
    with pytest.raises(ValueError, match="continues this task's own review"):
        collect_change(ctx, shared, seats)
    read = json.loads(_handle_review_change(ctx, review_reference=shared))
    assert read["record_id"] == b.outcome.record_id and read["continuable_seats"] == []
    assert len(b.sends) == b.paid


def test_a_settled_record_whose_attempt_row_is_gone_is_read_from_the_record_alone(reviewed_b, monkeypatch):
    from ouroboros.review_ledger import ledger_root
    from ouroboros.review_state import ReviewStateMutation, update_state
    from ouroboros.tools import skill_exec

    b, ctx = reviewed_b, reviewed_b.ctx

    def evict(state):  # the hot history keeps no row of this wave any more (compaction, eviction)
        state.attempts = [row for row in state.attempts if row.review_record_id != b.outcome.record_id]
        return ReviewStateMutation(None, changed=True)

    update_state(ledger_root(ctx), evict)
    _no_lifecycle(monkeypatch)
    ctx.task_id = "successor-task"
    head, payload = _read_payload(skill_exec._handle_review_skill(ctx, skill="alpha", review_reference=b.reference))
    record = review_ledger.load_record(ledger_root(ctx), b.outcome.record_id)
    assert head.startswith("Recorded skill review read at $0")
    assert payload["aggregate"] == record["verdict"]["aggregate"] and "collection_gap" not in payload
    assert len(b.sends) == b.paid


def test_a_pending_record_without_its_row_names_the_gap_and_collects_nothing(tmp_path, monkeypatch):
    from ouroboros import review_operation
    from ouroboros.tools.review_collection import collect_change
    from tests.test_review_ledger import BOTH, _facts, _raw

    raws = [_raw(seat, seat, "in_flight", parts=BOTH, operation_id=seat, operation_state="in_flight",
                 late_result_pending=True) for seat in ("a", "b")]
    record = review_ledger.write_record(tmp_path, review_ledger.build_commit_gate_record(
        _facts(raws, task_id="author-task"), drive_root=tmp_path))
    record = review_ledger.revise_record(tmp_path, record["record_id"], lambda row: {**row, "surface": "change"})
    _tasks(tmp_path)
    monkeypatch.setattr(review_operation, "collect_recorded_review_actor",
                        lambda *_a, **_kw: pytest.fail("no row is left to collect a seat from"))
    reference = {"record_id": record["record_id"], "task_id": "author-task", "surface": "change"}
    successor = SimpleNamespace(task_id="successor-task", drive_root=tmp_path, budget_drive_root=None)
    read = collect_change(successor, reference)
    assert read["state"] == "pending" and read["continuable_seats"] == [] and "this read sent nothing" in read["collection_gap"]
    with pytest.raises(ValueError, match="own review over its kept attempt row only"):
        collect_change(successor, reference, [{"seat_id": "a", "operation_id": "a"}])
    stranger = SimpleNamespace(task_id="stranger-task", drive_root=tmp_path, budget_drive_root=None)
    with pytest.raises(ValueError, match="does not name this author's review record"):
        collect_change(stranger, reference)


def test_a_presence_required_review_refused_before_its_send_speaks_and_names_why(tmp_path, monkeypatch):
    """Substitution only: the live case of this exception on a valid install is not established (#2901). The refused
    send is recorded as the decision's cause; Presence speech still leaves, and no run is invented for it."""
    from ouroboros.outcomes import derive_loop_outcome
    from ouroboros.tools import review_change
    from ouroboros.tools.review_result import result_review_at_delivery
    from tests.test_result_review import _floor_ctx, _produced_answer_protocol

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    ctx.task_metadata = {**dict(getattr(ctx, "task_metadata", None) or {}), "presence_event_identity": "event-1"}

    def refuse(*_args, **_kwargs):
        raise review_change.ReviewChangeArgumentError("synthetic: the panel was refused before any request")

    monkeypatch.setattr(review_change, "run_review_change", refuse)
    trace = {"tool_calls": []}
    assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, lambda text: pytest.fail(text)) is False
    assert not trace.get("review_runs")
    assert trace["review_decision"]["trigger"] == "not_dispatched"
    assert trace["review_decision"]["reason"] == "synthetic: the panel was refused before any request"
    objective = derive_loop_outcome("FINAL ANSWER: 2", {}, trace)["outcome_axes"]["objective"]
    assert "result_review_not_dispatched" in objective["warnings"], objective


@pytest.mark.parametrize("kind", ["same_answer", "earlier_version", "before_verdict"])
def test_the_review_axis_names_what_the_authors_finish_went_over(kind):
    """The author's finish over a received FAIL of this very answer, a revision after its earlier version's FAIL, and a
    finish before any verdict stay three facts; none of them is a delivery receipt, and a later verdict is no choice."""
    from ouroboros.outcomes import _review_axis
    from ouroboros.tools.review_result import _acceptance, _bind_review_run, _finish_pending

    ctx = SimpleNamespace(_completion_selected={"rationale": "shipping with the finding disclosed"}, task_metadata={},
                          task_id="finish-task")
    trace: dict = {}
    reviewed = "earlier" if kind == "earlier_version" else "current"
    record = {"record_id": "rec-1", "state": "settled", "subject": {"diff_sha": reviewed},
              "verdict": {"aggregate": "FAIL", "reason": "", "critical_findings": [{"item": "x"}]},
              "rows": [{"seat_id": "s1", "operation_id": "op-1", "status": "complete",
                        "outcome": {"outcome_id": "out-1", "status": "complete"}}]}
    if kind == "before_verdict":
        _finish_pending(ctx, trace, "rec-1", SimpleNamespace(diff_sha="current"))
    else:
        run = _bind_review_run(trace, record, "current", "advisory", earlier_revision=kind == "earlier_version")
        run["informed_finish"] = _acceptance(ctx, "current", record)
    axis = _review_axis(trace)
    assert axis["author_finish_over"] == {"kind": kind, "verdict": "" if kind == "before_verdict" else "FAIL"}, axis


@pytest.mark.parametrize("carrier", ["canonical", "legacy"])
def test_finish_wording_uses_the_review_that_supplied_the_decision(carrier):
    """An earlier event can describe its own FAIL, but cannot supply the verdict of a different stored decision."""
    from ouroboros.project_dialogue import TASK_CAUSE_PHRASES, _completion_verdict

    decision = {"status": "finalized_unaccepted", "source": "result_review", "reason": "author_finish"}
    review = {"status": "degraded", "source": "result_review", "author_finish": "author_finish",
              "acceptance_decision": decision}
    event = {"status": "completed", "reason_code": "final_message", "outcome_axes": {
        "objective": {"status": "pass", "source": "author_acceptance"},
        "review": {**review, "status": "fail", "author_finish_over": {"kind": "same_answer", "verdict": "FAIL"}}}}
    assert _completion_verdict({}, event) == TASK_CAUSE_PHRASES["author_finish_over_fail"]
    result = {"outcome_axes": {"review": review}} if carrier == "canonical" else {"review_status": review}
    assert _completion_verdict(result, event) == TASK_CAUSE_PHRASES["author_finish"]


def _json(text):
    return json.JSONDecoder().raw_decode(text[text.index("{"):])[0]


def _seen_at_paid_stamp(monkeypatch, root, seen):
    """Wrap the wave's write-ahead paid stamp, written before its first physical send: read what the ledger holds then."""
    from ouroboros import review_state

    real = review_state.mark_review_attempt_paid

    def stamp(drive, **identity):
        [row] = [row for row in review_state.load_state(root).attempts if row.status == "reviewing"]
        seen.append({"row": row, "record": review_ledger.load_record(root, row.review_record_id) or {},
                     "listed": [r["record_id"] for r in review_ledger.recent_records(root, row.task_id, 5, hot_only=True)]})
        return real(drive, **identity)

    monkeypatch.setattr(review_state, "mark_review_attempt_paid", stamp)


def _first_wave(surface, tmp_path, monkeypatch, *, change_answer=None, system_index=False):
    """One real wave of ``surface`` through its own entry (the tool for change and result, ``review_skill`` for a skill),
    over the fake physical transport under real custody; ``reference`` is what that entry returned."""
    import ouroboros.review_substrate as substrate
    from tests import _contributor_packet_shared as shared

    sends, seen = [], []
    if surface == "skill":
        from ouroboros.skill_review import review_skill
        from ouroboros.tools.registry import ToolContext
        from tests.test_skill_review_persist_guard import _build_script_skill, _clean_wave

        (tmp_path / "repo").mkdir()
        (tmp_path / "drive").mkdir()
        _build_script_skill(tmp_path / "skills")
        monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(tmp_path / "skills"))
        _clean_wave(monkeypatch, sends)
        ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path / "drive", task_id="author-task")
        root = review_ledger.ledger_root(ctx)
        _seen_at_paid_stamp(monkeypatch, root, seen)
        outcome = review_skill(ctx, "alpha")
        reference = {"record_id": outcome.record_id, "content_hash": outcome.content_hash}
    else:
        from ouroboros.tools.review_change import _handle_review_change
        from tests.test_result_review import _floor_ctx, _produced_answer_protocol, _seam

        ctx = _floor_ctx(tmp_path, monkeypatch)
        root = review_ledger.ledger_root(ctx)
        if surface == "change":
            project = pathlib.Path(ctx.repo_dir if system_index else ctx.workspace_root)
            (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
            shared.git(project, "add", "app.py")
            if change_answer is not None:
                from functools import partial

                change_answer = partial(change_answer, ctx)
            monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=change_answer))
            ask = {"subject": "index", "goal": "Bump", "scope": "app.py"}
            if system_index:
                ask["root"] = "system_repo"
        else:
            _produced_answer_protocol(monkeypatch)
            monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends))
            ask = {"subject": "result", "answer": "FINAL ANSWER: 2"}
        _seen_at_paid_stamp(monkeypatch, root, seen)
        reference = _json(_handle_review_change(ctx, **ask))["review_reference"]
    return SimpleNamespace(ctx=ctx, root=root, sends=sends, seen=seen, reference=reference,
                           ask=None if surface == "skill" else ask)


def _successor(ctx):
    successor = copy.copy(ctx)
    successor.task_id = "successor-task"
    return successor


@pytest.mark.parametrize("surface", ["change", "result", "skill"])
def test_a_waves_record_is_readable_by_its_id_before_any_send_and_read_again_at_zero(surface, tmp_path, monkeypatch):
    """When the paid stamp is about to be written, before any seat is sent, the wave's record already exists under its id:
    revision 0, pending, each reserved operation's send unproven, listed in the hot index and in the card's projection as
    awaiting. It settles under that id and subject, and its recorded Continue successor reads it through both doors
    without another POST, attempt row or continuation."""
    from ouroboros.review_projection import ledger_record_panel
    from ouroboros.review_state import load_state
    from ouroboros.tools import skill_exec
    from ouroboros.tools.review_change import _handle_review_change

    wave = _first_wave(surface, tmp_path, monkeypatch)
    [before] = wave.seen
    opened, row = before["record"], before["row"]
    assert row.paid is False and (opened.get("revision"), opened.get("state")) == (0, "pending"), opened
    assert {seat["operation_state"] for seat in opened["rows"]} == {"pending_dispatch"}
    assert sorted(seat["operation_id"] for seat in opened["rows"]) == sorted(r["operation_id"] for r in row.triad_raw_results)
    assert opened["subject"]["diff_sha"] == row.pre_review_fingerprint and opened["record_id"] in before["listed"]
    panel = ledger_record_panel(opened)  # what a task card's Reviews prints for it
    assert (panel["record_state"], panel["revision"]) == ("pending", 0)
    assert {(actor["operation_state"], actor["transport_status"]) for actor in panel["actors"]} == {("pending_dispatch", "pending")}
    settled = review_ledger.load_record(wave.root, opened["record_id"])
    assert settled["state"] == "settled" and settled["revision"] >= 1
    assert settled["subject"]["diff_sha"] == opened["subject"]["diff_sha"] and wave.reference["record_id"] == opened["record_id"]
    paid, rows = len(wave.sends), len(load_state(wave.root).attempts)
    assert paid == 3
    _tasks(wave.root, author=wave.ctx.task_id)
    successor = _successor(wave.ctx)
    reference = wave.reference if surface != "skill" else {
        "record_id": opened["record_id"], "task_id": wave.ctx.task_id, "surface": "skill"}
    read = _json(_handle_review_change(successor, review_reference=reference))
    assert read["record_id"] == opened["record_id"] and read["continuable_seats"] == []
    assert read["subject"]["diff_sha"] == opened["subject"]["diff_sha"] and read["aggregate"] == settled["verdict"]["aggregate"]
    if surface == "skill":
        head, payload = _read_payload(skill_exec._handle_review_skill(successor, skill="alpha", review_reference=wave.reference))
        assert head.startswith("Recorded skill review read at $0") and payload["record_id"] == opened["record_id"], head
    assert len(wave.sends) == paid and len(load_state(wave.root).attempts) == rows, "no POST, no new attempt"


@pytest.mark.parametrize("surface", ["change", "result"])
def test_the_returned_reference_reads_its_record_alone_once_the_row_is_gone(surface, tmp_path, monkeypatch):
    """The reference the tool returned reads the record alone once its attempt row is evicted. A reference carrying an
    attempt row's full keys is held against what the record proves: the binding and retry key prove the material and the
    repository key, the attempt number no saved fact proves and is named, and a contradicted key is refused at $0."""
    from ouroboros.review_state import ReviewStateMutation, load_state, update_state
    from ouroboros.tools.review_change import _handle_review_change
    from ouroboros.tools.review_collection import reference_for

    wave = _first_wave(surface, tmp_path, monkeypatch)
    record = review_ledger.load_record(wave.root, wave.reference["record_id"])
    [row] = [row for row in load_state(wave.root).attempts if row.review_record_id == record["record_id"]]
    full = reference_for(record, row)

    def evict(state):
        state.attempts = [item for item in state.attempts if item.review_record_id != record["record_id"]]
        return ReviewStateMutation(None, changed=True)

    update_state(wave.root, evict)
    read = _json(_handle_review_change(wave.ctx, review_reference=wave.reference))
    assert read["record_id"] == record["record_id"] and read["aggregate"] == record["verdict"]["aggregate"]
    assert read["continuable_seats"] == [] and "reference_gap" not in read and "collection_gap" not in read
    gap = _json(_handle_review_change(wave.ctx, review_reference=full))["reference_gap"]
    assert "this reference's attempt:" in gap, gap
    for key, value in (("pre_review_fingerprint", "0" * 64), ("repo_key", "/elsewhere"), ("tool_name", "commit_reviewed"),
                       ("unknown_key", 1), ("unknown_key", None)):
        refused = _handle_review_change(wave.ctx, review_reference={**full, key: value})
        assert "TOOL_ARG_ERROR" in refused and f"{key} differs from what its review record holds" in refused, refused
    refused = _handle_review_change(wave.ctx, review_reference=wave.reference,
                                    continue_seats=[{"seat_id": "t1", "operation_id": "op"}])
    assert "TOOL_ARG_ERROR" in refused and "nothing was decided or sent" in refused, refused
    assert len(wave.sends) == 3


def test_a_predecessors_row_on_its_retained_drive_is_attached_and_an_unreadable_state_is_refused(tmp_path, monkeypatch):
    from ouroboros.review_state import ReviewStateMutation, load_state, update_state
    from ouroboros.tools import review_collection
    from ouroboros.tools.review_change import _handle_review_change

    wave = _first_wave("change", tmp_path, monkeypatch)
    record_id = wave.reference["record_id"]
    [row] = [row for row in load_state(wave.root).attempts if row.review_record_id == record_id]
    child = wave.root / "state" / "headless_tasks" / wave.ctx.task_id / "data"
    for sub in ("state", "locks"):
        (child / sub).mkdir(parents=True)

    def take(state):
        state.attempts = [item for item in state.attempts if item.review_record_id != record_id]
        return ReviewStateMutation(None, changed=True)

    update_state(wave.root, take)  # written before custody moved: the predecessor's row is on its own drive
    update_state(child, lambda state: state.record_attempt(row))
    _tasks(wave.root, author=wave.ctx.task_id)
    successor = _successor(wave.ctx)
    with monkeypatch.context() as alone:
        alone.setattr(review_collection, "record_read", lambda *_a, **_k: pytest.fail("the retained row is attached"))
        read = _json(_handle_review_change(successor, review_reference=wave.reference))
    assert read["record_id"] == record_id and read["continuable_seats"] == [] and "collection_gap" not in read

    def compact(state):
        for item in state.attempts:
            item.raw_stripped, item.triad_raw_results = True, []
        return ReviewStateMutation(None, changed=True)

    update_state(child, compact)
    read = _json(_handle_review_change(successor, review_reference=wave.reference))
    assert read["record_id"] == record_id and read["state"] == "settled" and "collection_gap" not in read, "nothing is open"
    (wave.root / "state" / "advisory_review.json").write_text("{unreadable", encoding="utf-8")
    refused = _handle_review_change(successor, review_reference=wave.reference)
    assert "attempt state is unreadable" in refused and "read and sent nothing" in refused, refused
    assert len(wave.sends) == 3


@pytest.mark.parametrize("paid", [False, True])
def test_a_dead_owners_opened_record_is_closed_from_its_row_never_left_pending(tmp_path, paid):
    """The record a reservation opened, its owner proven dead: an unpaid wave sent nothing (write-ahead stamp), a paid one
    keeps each seat's recorded loss; no collection, send or remote read is needed to stop it reading as pending."""
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths
    from ouroboros.review_state import CommitAttemptRecord, update_state
    from tests.test_review_ledger import BOTH, _facts, _raw

    seats = ("a", "b")
    raws = [_raw(seat, seat, "pending", parts=BOTH, operation_id=f"op-{seat}", operation_state="pending_dispatch",
                 late_result_pending=True) for seat in seats]
    record = review_ledger.build_wave_record(_facts(raws, task_id="author-task"), surface="change", drive_root=tmp_path)
    record.revision = 0
    review_ledger.write_record(tmp_path, record)
    (tmp_path / "locks").mkdir(exist_ok=True)
    update_state(tmp_path, lambda state: state.record_attempt(CommitAttemptRecord(
        ts="2026-12-01T00:00:00+00:00", commit_message="wave", status="reviewing", phase="review", task_id="author-task",
        repo_key="/repo", tool_name="review_change", attempt=1, paid=paid, late_result_pending=True,
        review_record_id=record.record_id, review_retry_key="review:/repo:index:diff:change",
        review_owner_pid=424242, review_owner_session_id="ended",
        triad_raw_results=[{"slot_id": seat, "model_id": seat, "status": "in_flight", "operation_id": f"op-{seat}",
                            "operation_state": "in_flight", "late_result_pending": True,
                            "review_plan": {"parts": list(BOTH)}} for seat in seats])))
    reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {424242})
    closed = review_ledger.load_record(tmp_path, record.record_id)
    assert (closed["state"], closed["revision"]) == ("settled", 1), closed
    # The public status counts the record's seats apart: lost workers, or seats never sent.
    from ouroboros.tools.preflight_review import _handle_review_status
    from ouroboros.tools.registry import ToolContext

    shown = _json(_handle_review_status(ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="author-task"),
                                        repo_key="/repo", tool_name="review_change"))["wave_record"]
    assert (shown["state"], shown["aggregate"]) == ("settled", closed["verdict"]["aggregate"]), shown
    assert shown["seats"]["worker_lost" if paid else "not_dispatched"] == 2 == sum(shown["seats"].values()), shown
    if paid:  # a paid stamp proves no seat's send, and a lost seat's money stays unknown, never a zero
        assert closed["verdict"]["aggregate"] != "NOT_DISPATCHED"
        assert {seat.get("failure_code") for seat in closed["rows"]} == {"process_local_review_worker_lost"}
        assert closed["cost"]["unknown"] is True, closed["cost"]
    else:  # no write-ahead paid stamp: nothing was sent, so the wave spent a known $0 (no refusal is invented)
        assert closed["verdict"]["aggregate"] == "NOT_DISPATCHED", closed["verdict"]
        assert {seat["status"] for seat in closed["rows"]} == {"not_dispatched"}
        assert closed["cost"] == {"usd": 0.0, "unknown": False} and closed.get("dispatch_refusal") is None, closed["cost"]


def _reopened(wave, record_id, seats, *, controller=True):
    """Restore unanswered seats from their actual reservation, before any response or source link existed: under a
    worker controller stamped in another live process, or (``controller=False``) exactly as reserved, stamping none."""
    import os

    from ouroboros.review_state import ReviewStateMutation, update_state

    [before] = wave.seen
    assert before["record"]["record_id"] == record_id
    raw = {row["slot_id"]: row for row in before["row"].triad_raw_results}
    reserved = {row["seat_id"]: row for row in before["record"]["rows"]}

    def reopen(state):
        [attempt] = [row for row in state.attempts if row.review_record_id == record_id]
        attempt.status, attempt.phase, attempt.late_result_pending, attempt.finished_ts = "reviewing", "late_wait", True, ""
        for i, row in enumerate(attempt.triad_raw_results):
            sid = row["slot_id"]
            if sid in seats:
                assert raw[sid]["operation_id"] == row["operation_id"]
                attempt.triad_raw_results[i] = copy.deepcopy(raw[sid]) if not controller else {
                    **copy.deepcopy(raw[sid]), "status": "pending", "operation_state": "in_flight",
                    "late_result_pending": True, "usage": {"review_controller": {"pid": os.getppid(), "birth": ""}},
                }
        return ReviewStateMutation(None, changed=True)

    update_state(wave.root, reopen)

    def open_rows(record):
        return {**record, "state": review_ledger.STATE_PENDING, "rows": [
            {**reserved[row["seat_id"]], "status": "pending", "operation_state": "in_flight"}
            if row["seat_id"] in seats else row for row in record["rows"]
        ]}

    review_ledger.revise_record(wave.root, record_id, open_rows)


def _producer_words(root, author, seat):
    """Read the expected bytes from the test transport's original operation, independently of the ledger projection."""
    from ouroboros.observability import read_call_payload

    operation = seat["operation_id"]
    manifest, payload, _ = read_call_payload(root, task_id=author, call_id=f"{operation}_response")
    assert manifest["producer_complete"] and manifest["slot_id"] == seat["seat_id"]
    assert payload["producer_outcome"]["operation_id"] == operation
    words = payload["message"]["content"].encode("utf-8")
    assert words
    return words


def _assert_no_response_source(row):
    refs = [*row.get("source_refs", []), *row.get("historical_source_refs", [])]
    assert not any(ref["role"] in {"response", "observability_response"} and ref.get("ref") for ref in refs), refs


@pytest.mark.parametrize("case", ["partial", "full", "open", "ended"])
def test_a_dead_owner_past_its_reservation_keeps_a_saved_answer_and_records_only_the_real_loss(tmp_path, monkeypatch, case):
    """#3418 (L, owner death at revision > 0): the record is past its reservation (the wave settled it, a reopen revised
    it again), one seat's producer saved its answer, the other's saved nothing (``full``: both saved theirs), and then the
    owner process died. Its confirmed death marks both rows lost; closing the opened record at any revision gives a saved
    seat its retained answer under its own operation, records a real loss with its money unknown, and leaves the closed
    neighbour as it was. Nothing is sent. Before the repair the record stayed pending and a later read took the loss for
    both. The public ``review_status`` then shows the attempt's failure and, apart from it, the record's own seats and,
    once settled, its aggregate (``open``: the close did not run, so no verdict is shown); a recorded Continue successor
    reads the same, another task nothing of it. In ``ended``, the wave and seats already settled; only the controller's
    attempt closes after its death."""
    from types import SimpleNamespace as _NS

    from ouroboros import review_owner_custody
    from ouroboros.delegate_custody import custody_root
    from ouroboros.observability import call_manifest_path
    from ouroboros.review_state import ReviewStateMutation, load_state, update_state
    from ouroboros.tools.preflight_review import _handle_review_status
    from tests.test_review_owner_loss_collection import DEAD_OWNER, _forget_this_process

    wave = _first_wave("change", tmp_path, monkeypatch)
    record_id = wave.reference["record_id"]
    settled = review_ledger.load_record(wave.root, record_id)
    seats, saved = {seat["seat_id"]: seat for seat in settled["rows"]}, "t1"
    unsaved = None if case in ("full", "ended") else "s1"
    if unsaved:
        path = call_manifest_path(custody_root(wave.ctx), wave.ctx.task_id, f"{seats[unsaved]['operation_id']}_response")
        path.rename(path.with_name(path.name + ".unsaved"))  # this seat's producer saved no outcome
    if case != "ended":
        _reopened(wave, record_id, {saved, "s1"})

    def owned_by_the_dead(state):
        [attempt] = [row for row in state.attempts if row.review_record_id == record_id]
        attempt.review_owner_pid = DEAD_OWNER
        if case == "ended":  # Only the controller's attempt is open; the seats and wave have settled.
            attempt.status, attempt.phase, attempt.late_result_pending, attempt.finished_ts = "reviewing", "late_wait", True, ""
        return ReviewStateMutation(None, changed=True)

    update_state(wave.root, owned_by_the_dead)
    _forget_this_process(_NS(ctx=wave.ctx))
    before = review_ledger.load_record(wave.root, record_id)
    expected_state = "settled" if case == "ended" else "pending"
    assert before["revision"] > 0 and before["state"] == expected_state, (before["revision"], before["state"])
    if case == "open":
        monkeypatch.setattr(review_owner_custody, "_close_opened_records", lambda *_a, **_k: None)  # the record stays open
    review_owner_custody.reconcile_review_custody_after_confirmed_process_deaths(wave.root, {DEAD_OWNER})
    closed = review_ledger.load_record(wave.root, record_id)
    rows = {row["seat_id"]: row for row in closed["rows"]}
    if case == "ended":
        assert closed == settled, "an already settled wave is not rewritten"
    elif case == "open":
        assert closed == before, "no close ran"
    else:
        assert (closed["revision"], closed["state"]) == (before["revision"] + 1, "settled"), closed
        assert rows[saved]["status"] == "responded" and rows[saved]["operation_id"] == seats[saved]["operation_id"]
        # The saved seat keeps its producer's own bytes, its verdict and its known price (the golden seam's t1 $0.0125).
        expected = _producer_words(custody_root(wave.ctx), wave.ctx.task_id, seats[saved])
        [source] = [ref for ref in rows[saved]["source_refs"] if ref["role"] == "response"]
        assert review_ledger.read_source(wave.root, wave.ctx.task_id, source) == expected
        assert rows[saved]["outcome"] == seats[saved]["outcome"]
        assert closed["verdict"]["per_row"][saved] == settled["verdict"]["per_row"][saved], closed["verdict"]
        assert rows[saved]["usd"] == seats[saved]["usd"] == 0.0125, rows[saved]
        assert all(rows[row["seat_id"]] == row for row in before["rows"] if row["seat_id"] not in (saved, "s1"))
    if unsaved and case != "open":  # the unsaved seat's loss, its price unknown, never a guessed $0
        assert rows[unsaved]["status"] != "responded" and not rows[unsaved].get("parts_answered")
        assert rows[unsaved].get("failure_code") == "process_local_review_worker_lost", rows[unsaved]
        assert rows[unsaved]["usd"] is None and closed["cost"]["unknown"] is True, (rows[unsaved], closed["cost"])
    if case == "full":  # every producer saved its answer: the record reduces to the verdict the wave first settled
        assert rows["s1"]["status"] == "responded" and rows["s1"]["usd"] == seats["s1"]["usd"], rows["s1"]
        assert closed["verdict"]["per_row"] == settled["verdict"]["per_row"], closed["verdict"]
        assert closed["verdict"]["aggregate"] == settled["verdict"]["aggregate"], closed["verdict"]
    assert len(wave.sends) == 3, "no seat was sent again"
    # The public status: the attempt's own failure, and apart from it what its wave record holds. No verdict is invented
    # for the attempt, and the record's aggregate shows only once the record settled.
    [attempt] = [row for row in load_state(wave.root).attempts if row.review_record_id == record_id]

    def status(ctx):
        return _json(_handle_review_status(ctx, repo_key=attempt.repo_key, tool_name="review_change"))

    read = status(wave.ctx)
    shown, record = read["selected_commit_attempt"], read["wave_record"]
    assert (shown["tool_name"], shown["status"], shown["block_reason"]) == ("review_change", "failed", "infra_failure")
    assert "every tokenless review worker was lost" not in shown["block_details_preview"], shown
    kept, lost = (1, 1) if unsaved else (2, 0)
    if case == "ended":
        # The death's own words, never an internal field name: the pointer to the wave record's verdict lives in
        # ``status_summary`` beside the record this status read, and only when that record was found.
        assert "confirmed dead" in shown["block_details_preview"], shown
        assert "wave_record" not in shown["block_details_preview"], shown
    else:
        assert f"{kept} seat(s) kept" in shown["block_details_preview"], shown
        assert f"{lost} worker(s) were lost" in shown["block_details_preview"], shown
    assert (record["record_id"], record["state"], record["revision"]) == (record_id, closed["state"], closed["revision"])
    assert sum(record["seats"].values()) == len(closed["rows"]), record
    if case == "open":
        assert record["aggregate"] is None and record["seats"]["open"] == 2, record
        assert "wave record settled" not in read["status_summary"], read["status_summary"]
    else:
        assert record["aggregate"] == closed["verdict"]["aggregate"], (record, closed["verdict"])
        assert record["seats"]["answered"] == sum(row["status"] == "responded" for row in closed["rows"]), record
        assert (record["seats"]["worker_lost"], record["seats"]["open"]) == (lost, 0), record
        assert f"Its wave record settled {record['aggregate']}" in read["status_summary"], read["status_summary"]
    # The previous owner's wave: its recorded Continue successor reads the same facts, another task reads none of them.
    _tasks(wave.root, author=wave.ctx.task_id)
    assert status(_successor(wave.ctx))["wave_record"] == record
    stranger = copy.copy(wave.ctx)
    stranger.task_id = "stranger-task"
    assert set(status(stranger)["wave_record"]) == {"not_read"}
    assert len(wave.sends) == 3 and review_ledger.load_record(wave.root, record_id) == closed, "reading changes nothing"


def test_a_successors_read_at_the_reservation_and_after_the_prompt_never_settles_a_working_owners_seat(tmp_path, monkeypatch):
    """#3418 (L, reads during the original worker's life): two seats are back exactly as reserved, stamping no controller
    of their own, under an owner process that still runs (its identity unproven either way). A recorded Continue
    successor reads the wave before either seat's prompt exists, then once both prompts exist and no producer outcome
    does, right before a send could happen: each read keeps both seats and the record open, never takes the working owner
    for dead and sends nothing. Once one producer saves its answer the next read collects exactly that answer; the other
    seat stays open."""
    import os
    from types import SimpleNamespace as _NS

    from ouroboros.delegate_custody import custody_root
    from ouroboros.observability import call_manifest_path
    from ouroboros.review_state import ReviewStateMutation, load_state, update_state
    from ouroboros.tools.review_change import _handle_review_change
    from tests.test_review_owner_loss_collection import _forget_this_process

    wave = _first_wave("change", tmp_path, monkeypatch)
    record_id, author = wave.reference["record_id"], wave.ctx.task_id
    seats = {seat["seat_id"]: seat for seat in review_ledger.load_record(wave.root, record_id)["rows"]}
    working, hidden = ("t1", "s1"), {}
    for sid in working:
        for suffix in ("prompt", "response"):
            path = call_manifest_path(custody_root(wave.ctx), author, f"{seats[sid]['operation_id']}_{suffix}")
            hidden[sid, suffix] = (path, path.rename(path.with_name(path.name + ".later")))
    _reopened(wave, record_id, set(working), controller=False)

    def owned_elsewhere(state):
        [attempt] = [row for row in state.attempts if row.review_record_id == record_id]
        attempt.review_owner_pid, attempt.review_owner_session_id = os.getppid(), "the-owners-own-session"
        return ReviewStateMutation(None, changed=True)

    update_state(wave.root, owned_elsewhere)
    _forget_this_process(_NS(ctx=wave.ctx))
    _tasks(wave.root, author=author)
    successor, attempts = _successor(wave.ctx), len(load_state(wave.root).attempts)

    def read():
        answer = _json(_handle_review_change(successor, review_reference=wave.reference))
        assert answer["record_id"] == record_id and answer["continuable_seats"] == [], answer
        assert len(wave.sends) == 3 and len(load_state(wave.root).attempts) == attempts, "a read sends and starts nothing"
        return review_ledger.load_record(wave.root, record_id)

    def restore(sid, suffix):
        path, moved = hidden.pop((sid, suffix))
        moved.rename(path)

    for step in ("reservation", "prompt"):
        if step == "prompt":
            for sid in working:
                restore(sid, "prompt")
        record = read()
        rows = {row["seat_id"]: row for row in record["rows"]}
        assert record["state"] == review_ledger.STATE_PENDING, (step, record["state"])
        for sid in working:
            assert review_ledger.seat_open(rows[sid]) and not rows[sid].get("failure_code"), (step, rows[sid])
    restore("t1", "response")
    rows = {row["seat_id"]: row for row in read()["rows"]}
    assert rows["t1"]["status"] == "responded" and rows["t1"]["operation_id"] == seats["t1"]["operation_id"], rows["t1"]
    [source] = [ref for ref in rows["t1"]["source_refs"] if ref["role"] == "response"]
    assert review_ledger.read_source(wave.root, author, source) == _producer_words(custody_root(wave.ctx), author, seats["t1"])
    assert review_ledger.seat_open(rows["s1"]) and not rows["s1"].get("failure_code"), rows["s1"]


@pytest.mark.parametrize("paid", [True, False])
def test_a_dead_owners_rows_carry_what_is_proven_before_any_record_close(tmp_path, monkeypatch, paid):
    """#3418 (L, an owner's death read before its record closes): the write that records the confirmed death already gives
    each seat what is proven, so a successor's read reaches the same seats whether or not the opened record was closed
    after it. Paid: the seat whose producer saved its answer keeps it with its known price, the other is lost with its
    money unknown. Unpaid (no write-ahead paid stamp): nothing was sent, each seat a known $0 and no refusal invented.
    Nothing is sent again."""
    from types import SimpleNamespace as _NS

    from ouroboros import review_owner_custody
    from ouroboros.delegate_custody import custody_root
    from ouroboros.observability import call_manifest_path
    from ouroboros.review_state import ReviewStateMutation, load_state, update_state
    from ouroboros.tools.review_change import _handle_review_change
    from tests.test_review_owner_loss_collection import DEAD_OWNER, _forget_this_process

    wave = _first_wave("change", tmp_path, monkeypatch)
    record_id, author = wave.reference["record_id"], wave.ctx.task_id
    seats = {seat["seat_id"]: seat for seat in review_ledger.load_record(wave.root, record_id)["rows"]}
    reopened = {"t1", "s1"} if paid else set(seats)
    # Paid: t1's producer saved its answer and s1's saved nothing. Unpaid: no seat was ever prompted or sent.
    for sid in (reopened - {"t1"}) if paid else reopened:
        for suffix in ("response",) if paid else ("prompt", "response"):
            path = call_manifest_path(custody_root(wave.ctx), author, f"{seats[sid]['operation_id']}_{suffix}")
            path.rename(path.with_name(path.name + ".never"))
    _reopened(wave, record_id, reopened, controller=False)

    def owned_by_the_dead(state):
        [attempt] = [row for row in state.attempts if row.review_record_id == record_id]
        attempt.review_owner_pid, attempt.paid = DEAD_OWNER, paid
        return ReviewStateMutation(None, changed=True)

    update_state(wave.root, owned_by_the_dead)
    _forget_this_process(_NS(ctx=wave.ctx))
    monkeypatch.setattr(review_owner_custody, "_close_opened_records", lambda *_a, **_k: None)  # the record stays open
    review_owner_custody.reconcile_review_custody_after_confirmed_process_deaths(wave.root, {DEAD_OWNER})
    [attempt] = [row for row in load_state(wave.root).attempts if row.review_record_id == record_id]
    written = {row["slot_id"]: row for row in attempt.triad_raw_results}
    assert review_ledger.load_record(wave.root, record_id)["state"] == review_ledger.STATE_PENDING
    if paid:  # the death write keeps the saved words under their own operation, and only the real loss
        words = _producer_words(custody_root(wave.ctx), author, seats["t1"])
        assert written["t1"]["operation_id"] == seats["t1"]["operation_id"] and not written["t1"].get("failure_code")
        assert written["t1"]["operation_state"] in {"settled", "late_settled"} and written["t1"]["raw_text"].encode() == words
        assert written["s1"]["failure_code"] == "process_local_review_worker_lost", written["s1"]
    else:
        assert all(row["status"] == "not_dispatched" and row["cost_usd"] == 0.0 for row in written.values()), written
    _tasks(wave.root, author=author)
    answer = _json(_handle_review_change(_successor(wave.ctx), review_reference=wave.reference))
    closed = review_ledger.load_record(wave.root, record_id)
    rows = {row["seat_id"]: row for row in closed["rows"]}
    assert answer["record_id"] == record_id and closed["state"] == "settled", closed["state"]
    if paid:
        assert rows["t1"]["status"] == "responded" and rows["t1"]["outcome"] == seats["t1"]["outcome"], rows["t1"]
        [source] = [ref for ref in rows["t1"]["source_refs"] if ref["role"] == "response"]
        assert review_ledger.read_source(wave.root, author, source) == words
        assert rows["t1"]["usd"] == seats["t1"]["usd"] and rows["s1"]["usd"] is None, (rows["t1"], rows["s1"])
        assert rows["s1"]["failure_code"] == "process_local_review_worker_lost" and closed["cost"]["unknown"] is True
    else:
        assert closed["verdict"]["aggregate"] == "NOT_DISPATCHED", closed["verdict"]
        assert {row["status"] for row in rows.values()} == {"not_dispatched"}
        assert closed["cost"] == {"usd": 0.0, "unknown": False} and closed.get("dispatch_refusal") is None, closed["cost"]
    assert len(wave.sends) == 3, "no seat was sent again"


@pytest.mark.parametrize("case,expected", [
    ("all_unsent", "refused"), ("adviser_answered", "answered"), ("prior_sent", "sent"),
    ("prior_unresolved", "unknown"), ("adviser_in_flight", "unknown"), ("row_unreadable", "unknown"),
    ("prior_unreadable", "unknown"), ("parse_failure", "sent"), ("own_refusal_before_launch", "refused"),
    ("launch_unresolved", "unknown"), ("owner_paused", "paused"), ("prepared", "prepared"),
])
def test_review_participation_reads_every_operation_of_the_wave(case, expected):
    """``review_state.review_participation`` over the whole wave, as a result or skill card reads it before ordering another
    Required review: only a wave whose every operation (a counted seat's, an adviser's, one a Continue superseded) is
    proven unsent reads ``refused``, ``prepared`` or ``paused``; a positive witness wins; an unresolved operation, or an
    entry that is no readable seat or operation, leaves ``unknown``."""
    from ouroboros.review_state import review_participation

    unsent = {"status": "not_dispatched", "operation_state": "not_dispatched"}
    rows = [{"seat_id": "a", **unsent}, {"seat_id": "b", **unsent}]
    record = {"state": "settled", "verdict": {"aggregate": "NOT_DISPATCHED"}, "rows": rows}
    if case == "adviser_answered":
        rows.append({"seat_id": "c", "additional": True, "status": "responded", "operation_state": "settled"})
    elif case == "prior_sent":
        rows[0]["prior_operations"] = [{"operation_id": "op-0", "status": "error", "operation_state": "settled",
                                        "physical_dispatch_observed": True}]
    elif case == "prior_unresolved":
        rows[0]["prior_operations"] = [{"operation_id": "op-0", "status": "pending", "operation_state": "in_flight"}]
    elif case == "adviser_in_flight":
        rows.append({"seat_id": "c", "additional": True, "status": "pending", "operation_state": "in_flight"})
    elif case == "row_unreadable":
        rows.append("c")
    elif case == "prior_unreadable":
        rows[0]["prior_operations"] = ["op-0"]
    elif case == "parse_failure":
        rows.append({"seat_id": "c", "status": "parse_failure", "operation_state": "settled"})
    elif case in ("own_refusal_before_launch", "launch_unresolved"):
        rows[:] = [{"seat_id": seat, "status": "pending", "operation_state": "pending_dispatch"} for seat in "ab"]
        record["dispatch_refusal"] = {"kind": "deadline_reserve"} if case == "own_refusal_before_launch" else None
    elif case in ("owner_paused", "prepared"):
        record = {"state": "pending", "rows": rows}
        if case == "owner_paused":
            rows[:] = [{"seat_id": seat, "status": "pending", "operation_state": "pending_dispatch",
                        "owner_pause_preparing": True} for seat in "ab"]
    assert review_participation(record) == expected


@pytest.mark.parametrize("writer", ["note_merge", "conclude_change"])
def test_a_merge_noted_on_a_reservation_names_its_own_revision_and_hides_no_later_verdict(tmp_path, writer):
    """#3418 (L, coupling): a reservation is revision 0 and the ledger's next write is revision 1. A merge noted on the
    reservation names revision 1, so the verdict written after it (revision 2) stays the record's latest review; a note
    naming 2 would hide that verdict from ``latest_review_revision``. The author's ``conclude_change`` word names its
    revision by the same ledger rule (``review_ledger.record_revision``)."""
    from ouroboros.review_doctrine import CONCLUSIONS_KEY, MERGED_UNDER_KEY, latest_review_revision
    from ouroboros.tools.github import _note_merge
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_collection import conclude_change
    from tests.test_review_ledger import BOTH, _facts, _raw

    (tmp_path / "repo").mkdir()
    (tmp_path / "drive").mkdir()
    ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path / "drive",
                      task_id="merge-task" if writer == "note_merge" else "author-task")
    root = review_ledger.ledger_root(ctx)
    raws = [_raw("a", "a", "pending", parts=BOTH, operation_id="op-a", operation_state="pending_dispatch",
                 late_result_pending=True)]
    record = review_ledger.build_wave_record(_facts(raws, task_id="author-task"), surface="change", drive_root=root)
    record.revision = 0
    review_ledger.write_record(root, record)
    if writer == "note_merge":
        _note_merge(ctx, record.record_id, {"receipt_id": "r-1", "number": 7, "outcome": {"merged_at": "2026-12-06T00:00:00Z"}})
        key = MERGED_UNDER_KEY
    else:
        conclude_change(ctx, {"record_id": record.record_id}, {"state": "merged", "rationale": "Merged by hand."})
        key = CONCLUSIONS_KEY
    noted = review_ledger.load_record(root, record.record_id)
    assert noted["revision"] == 1 and [row["revision"] for row in noted[key]] == [1], noted.get(key)
    verdict = review_ledger.settle_from_collected(root, record.record_id, [_raw("a", "a", parts=BOTH, operation_id="op-a")])
    assert (verdict["revision"], verdict["state"]) == (2, "settled")
    assert latest_review_revision(verdict, 0) == 2


@pytest.mark.parametrize("surface,keep_attempt", [("change", True), ("change", False), ("result", False),
                                                 ("skill", True), ("skill", False)])
def test_a_continue_chains_successor_collects_a_seat_saved_late_and_leaves_its_neighbour_unknown(
    surface, keep_attempt, tmp_path, monkeypatch,
):
    """Continue A→B→C; the fixture can remove the attempt without removing the reservation or producer sources."""
    from types import SimpleNamespace as _NS

    from ouroboros.delegate_custody import custody_root
    from ouroboros.observability import call_manifest_path
    from ouroboros.review_state import ReviewStateMutation, load_state, update_state
    from ouroboros.tools import skill_exec
    from ouroboros.tools.review_change import _handle_review_change
    from tests.test_review_owner_loss_collection import _forget_this_process

    wave = _first_wave(surface, tmp_path, monkeypatch)
    record_id, author = wave.reference["record_id"], wave.ctx.task_id
    settled = review_ledger.load_record(wave.root, record_id)
    seats, late, unknown = {seat["seat_id"]: seat for seat in settled["rows"]}, "t1", "s1"  # two API seats; t2 keeps its own
    expected = _producer_words(custody_root(wave.ctx), author, seats[late])
    [original_ref] = [ref for ref in seats[late]["source_refs"] if ref["role"] == "response"]
    saved = {}
    for seat_id in (late, unknown):  # each seat's producer outcome, retained by the real seam; not yet saved here
        path = call_manifest_path(custody_root(wave.ctx), author, f"{seats[seat_id]['operation_id']}_response")
        assert path.is_file(), path
        saved[seat_id] = (path, path.rename(path.with_name(path.name + ".unsaved")))
    _reopened(wave, record_id, {late, unknown})
    _forget_this_process(_NS(ctx=wave.ctx))
    if not keep_attempt:
        def evict(state):
            state.attempts = [row for row in state.attempts if row.review_record_id != record_id]
            return ReviewStateMutation(None, changed=True)

        update_state(wave.root, evict)
    skill_files = {}
    if surface == "skill":
        _no_lifecycle(monkeypatch)
        (tmp_path / "skills" / "alpha" / "scripts" / "run.py").write_text("print('C')\n", encoding="utf-8")

        def skill_snapshot():
            paths = list((tmp_path / "skills").rglob("*")) + list(wave.root.glob("state/skills/alpha/*"))
            return {p: (p.stat().st_mode, p.read_bytes()) for p in paths if p.is_file()}

        skill_files = skill_snapshot()
    for task, status in ((author, "completed"), ("middle-task", "completed"), ("successor-task", "running")):
        write_task_result(wave.root, task, status, chat_id=7)
    _continue(wave.root, author, "middle-task")
    _continue(wave.root, "middle-task", "successor-task")
    successor, rows = _successor(wave.ctx), len(load_state(wave.root).attempts)
    reads = []  # The payloads received by the caller, in addition to the ledger observations below.

    def read():
        if surface == "skill":
            head, answer = _read_payload(skill_exec._handle_review_skill(
                successor, skill="alpha", review_reference=reads[-1]["skill_review_reference"] if reads else wave.reference))
            assert "installed files differ" in head and skill_snapshot() == skill_files
        else:
            answer = _json(_handle_review_change(successor, review_reference=wave.reference))
        reads.append(answer)
        record = review_ledger.load_record(wave.root, record_id)
        assert answer["record_id"] == record_id and answer["subject"] == settled["subject"]
        assert answer["continuable_seats"] == [] and not answer.get("continuation"), answer
        assert answer["cost"] == {"usd": 0.0, "unknown": False}
        assert len(wave.sends) == 3 and len(load_state(wave.root).attempts) == rows, "no POST, replay or new attempt"
        return {seat["seat_id"]: review_ledger.seat_open(seat) for seat in record["rows"]}

    assert read() == {**{seat["seat_id"]: False for seat in settled["rows"]}, late: True, unknown: True}
    gap = reads[-1].get("collection_gap") or ""
    assert ("holds no attempt row" in gap) == (not keep_attempt), gap
    first = {row["seat_id"]: row for row in reads[-1]["rows"]}
    for sid in (late, unknown):
        _assert_no_response_source(first[sid])
    path, held = saved[late]
    held.rename(path)  # the late answer, saved by its producer before any background servicing
    after = read()
    assert (after[late], after[unknown]) == (False, True), after
    by_seat = {row["seat_id"]: row for row in reads[-1]["rows"]}
    late_row, unknown_row = by_seat[late], by_seat[unknown]
    assert late_row["status"] == "responded" and late_row["operation_id"] == seats[late]["operation_id"]
    assert late_row["outcome"] == seats[late]["outcome"]
    _assert_no_response_source(unknown_row)
    [source] = [ref for ref in late_row["source_refs"] if ref["role"] == "response"]
    assert source == original_ref and source["seat_id"] == late
    ref = reads[-1]["review_reference"]
    assert (ref["record_id"], ref["task_id"]) == (record_id, author)
    assert review_ledger.read_source(wave.root, ref["task_id"], source) == expected
    assert unknown_row["status"] != "responded" and not unknown_row.get("parts_answered")
    assert all(not part.get("verdict") for part in unknown_row["answers"].values())
    revision = review_ledger.load_record(wave.root, record_id)["revision"]
    assert read() == after
    assert review_ledger.load_record(wave.root, record_id)["revision"] == revision
    [collected] = [seat for seat in review_ledger.load_record(wave.root, record_id)["rows"] if seat["seat_id"] == late]
    assert collected["status"] == "responded" and collected["operation_id"] == seats[late]["operation_id"]
    assert collected["outcome"] == seats[late]["outcome"]


@pytest.mark.parametrize("surface", ["change", "result", "skill"])
def test_a_successor_collects_an_adviser_saved_late_from_a_settled_waves_compacted_row(surface, tmp_path, monkeypatch):
    """The wave's counted verdict is settled, one additional adviser is still open, and its attempt row was compacted: the
    row keeps its identity and no roster. A recorded Continue successor's exact reference collects that adviser's outcome
    once its producer saved it, by the operation the record reserved; the counted seats and verdict stay as they were, a
    reference the row contradicts is refused, and nothing is sent, continued or written onto the row."""
    from types import SimpleNamespace as _NS

    from ouroboros.delegate_custody import custody_root
    from ouroboros.observability import call_manifest_path
    from ouroboros.review_state import ReviewStateMutation, load_state, update_state
    from ouroboros.tools import skill_exec
    from ouroboros.tools.review_change import _handle_review_change
    from ouroboros.tools.review_collection import reference_for
    from tests.test_review_owner_loss_collection import _forget_this_process

    wave = _first_wave(surface, tmp_path, monkeypatch)
    record_id, author, adviser = wave.reference["record_id"], wave.ctx.task_id, "t1"
    root = wave.root
    settled = review_ledger.load_record(root, record_id)
    [seat] = [row for row in settled["rows"] if row["seat_id"] == adviser]
    path = call_manifest_path(custody_root(wave.ctx), author, f"{seat['operation_id']}_response")
    unsaved = path.rename(path.with_name(path.name + ".unsaved"))  # its producer has not saved its outcome yet
    _reopened(wave, record_id, {adviser})
    _forget_this_process(_NS(ctx=wave.ctx))

    def compacted(state):
        [attempt] = [row for row in state.attempts if row.review_record_id == record_id]
        attempt.status, attempt.phase, attempt.late_result_pending = "reviewed", "complete", False
        attempt.raw_stripped, attempt.triad_raw_results = True, []
        return ReviewStateMutation(None, changed=True)

    update_state(root, compacted)
    review_ledger.revise_record(root, record_id, lambda record: {
        **record, "state": review_ledger.STATE_SETTLED,
        "rows": [{**row, "additional": True} if row["seat_id"] == adviser else row for row in record["rows"]]})
    opened = review_ledger.load_record(root, record_id)
    assert review_ledger.open_additional_seats(opened)
    for task, status in ((author, "completed"), ("middle-task", "completed"), ("successor-task", "running"),
                         ("stranger-task", "running")):
        write_task_result(root, task, status, chat_id=7)
    _continue(root, author, "middle-task")
    _continue(root, "middle-task", "successor-task")
    successor = _successor(wave.ctx)
    [row] = [item for item in load_state(root).attempts if item.review_record_id == record_id]
    exact = reference_for(opened, row)
    assert row.paid and not row.triad_raw_results and exact["attempt"] == row.attempt
    if surface == "skill":
        _no_lifecycle(monkeypatch)

    def read(reference=exact):
        answer = _json(_handle_review_change(successor, review_reference=reference))
        assert answer["continuable_seats"] == [] and not answer.get("continuation") and "reference_gap" not in answer, answer
        assert answer["record_id"] == record_id and answer["subject"] == settled["subject"]
        assert len(wave.sends) == 3, "no POST or replay"
        assert [item for item in load_state(root).attempts if item.review_record_id == record_id] == [row], "the row as it was"
        return answer, review_ledger.load_record(root, record_id)

    def refused_exactly():
        for key, value in (("attempt", row.attempt + 1), ("pre_review_fingerprint", "0" * 64), ("repo_key", "/elsewhere")):
            refusal = _handle_review_change(successor, review_reference={**exact, key: value})
            assert "TOOL_ARG_ERROR" in refusal and "identity differs from the recorded paid attempt" in refusal, refusal
        stranger = copy.copy(wave.ctx)
        stranger.task_id = "stranger-task"
        refusal = _handle_review_change(stranger, review_reference=exact)
        assert "TOOL_ARG_ERROR" in refusal and "does not name this author's review record" in refusal, refusal
        refusal = _handle_review_change(successor, review_reference=exact, continue_seats=[
            {"seat_id": adviser, "operation_id": seat["operation_id"]}])
        assert "TOOL_ARG_ERROR" in refusal and "nothing was decided or sent" in refusal, refusal

    before, unread = read()
    assert review_ledger.open_additional_seats(unread) and unread["verdict"] == opened["verdict"]
    assert "compacted" in before["collection_gap"] and "this read sent nothing" in before["collection_gap"]
    unsaved.rename(path)  # the late answer, saved by its producer
    refused_exactly()
    assert review_ledger.load_record(root, record_id)["revision"] == unread["revision"], "a refusal collected nothing"
    if surface == "skill":  # the skill's own door, read first, collects the late adviser by its own reference
        head, payload = _read_payload(skill_exec._handle_review_skill(successor, skill="alpha", review_reference=wave.reference))
        assert head.startswith("Recorded skill review read at $0") and payload["record_id"] == record_id, head
        [first] = [item for item in payload["rows"] if item["seat_id"] == adviser]
        assert first["status"] == "responded" and (first["operation_id"], first["outcome"]) == (
            seat["operation_id"], seat["outcome"]), first
        [source] = [ref for ref in first["source_refs"] if ref.get("role") == "response"]
        assert review_ledger.read_source(root, author, source) == _producer_words(custody_root(wave.ctx), author, seat)
        assert len(wave.sends) == 3, "no POST or replay"
    answer, after = read()
    assert after["state"] == "settled" and not any(review_ledger.seat_open(item) for item in after["rows"])
    assert answer["aggregate"] == opened["verdict"]["aggregate"] and "collection_gap" not in answer
    assert f"{adviser}: no verified complete producer outcome" in before["collection_gap"], "the first read named what it lacked"
    moved = {"per_row", "additional_findings"}
    assert ({key: value for key, value in after["verdict"].items() if key not in moved}
            == {key: value for key, value in opened["verdict"].items() if key not in moved}), "the counted verdict is as it was"
    assert ([item for item in after["rows"] if item["seat_id"] != adviser]
            == [item for item in opened["rows"] if item["seat_id"] != adviser]), "and so is every counted seat"
    [collected] = [item for item in after["rows"] if item["seat_id"] == adviser]
    assert collected["additional"] is True and collected["status"] == "responded"
    assert (collected["operation_id"], collected["outcome"]) == (seat["operation_id"], seat["outcome"])
    again, same = read()
    assert same["revision"] == after["revision"] and again["aggregate"] == answer["aggregate"] and "collection_gap" not in again


@pytest.mark.parametrize("door", ["skill-full", "skill-record-only", "skill-arrives-on-attach", "skill-review-change-read",
                                  "skill-review-change-continue", "result-review-change-read", "continue", "identical-system-index"])
def test_review_read_previews_a_verified_late_adviser_when_ledger_write_fails(tmp_path, monkeypatch, door):
    from ouroboros import review_history, review_pause, review_waiting
    from ouroboros.delegate_custody import custody_root
    from ouroboros.observability import call_manifest_path
    from ouroboros.review_state import ReviewStateMutation, load_state, update_state
    from ouroboros.tools import review_collection, skill_exec
    from ouroboros.tools.review_change import _handle_review_change
    from tests.test_review_owner_loss_collection import _forget_this_process

    surface = "skill" if door.startswith("skill-") else "result" if door.startswith("result-") else "change"
    priced_skill = door.startswith("skill-review-change-")
    if priced_skill:
        from ouroboros import review_price
        from tests._contributor_packet_shared import GOLDEN_USAGE

        for slot, usd in (("s1", .20), ("t1", .04), ("t2", 0.0)):
            monkeypatch.setitem(GOLDEN_USAGE, slot, {**GOLDEN_USAGE[slot], "cost": usd, "cost_final": True})
        # The usage ledger has a separate $0.10 Light call. Stub the ledger observation, not the pricing or writer.
        monkeypatch.setattr(review_price, "skill_review_progress", lambda *_a, **_kw: {"total_usd": .34})
    wave = _first_wave(surface, tmp_path, monkeypatch, system_index=door == "identical-system-index")
    record_id, author, adviser = wave.reference["record_id"], wave.ctx.task_id, "t1"
    root, custody = wave.root, custody_root(wave.ctx)
    prior = review_ledger.load_record(root, record_id)
    [seat] = [row for row in prior["rows"] if row["seat_id"] == adviser]
    expected = _producer_words(custody, author, seat)
    manifest = call_manifest_path(custody, author, f"{seat['operation_id']}_response")
    unsaved = manifest.rename(manifest.with_suffix(".unsaved"))
    _reopened(wave, record_id, {adviser})
    _forget_this_process(SimpleNamespace(ctx=wave.ctx))
    opened = review_ledger.revise_record(root, record_id, lambda record: {
        **record, "state": review_ledger.STATE_SETTLED,
        "rows": [{**row, "additional": True} if row["seat_id"] == adviser else row for row in record["rows"]]})
    if door == "skill-record-only":
        def evict(state):
            state.attempts = [row for row in state.attempts if row.review_record_id != record_id]
            return ReviewStateMutation(None, changed=True)
        update_state(root, evict)
    if surface == "skill":
        _no_lifecycle(monkeypatch)
    assert review_ledger.open_additional_seats(opened)
    reference = review_collection.reference_for(opened) if surface == "skill" else wave.reference
    reader = wave.ctx
    if door.endswith("continue"):
        _tasks(root, author=author)
        reader = _successor(reader)

    def read():
        if door.endswith("-read") or priced_skill:
            return _json(_handle_review_change(reader, review_reference=reference, read=door.endswith("-read")))
        if door == "identical-system-index":
            return _json(_handle_review_change(reader, **wave.ask))
        if surface == "skill":
            text = skill_exec._handle_review_skill(reader, skill="alpha", review_reference=wave.reference)
            assert text.startswith("Recorded skill review read at $0"), text
            return _read_payload(text)[1]
        return _json(_handle_review_change(reader, review_reference=reference))

    before = read()
    assert next(row for row in before["rows"] if row["seat_id"] == adviser)["status"] != "responded"
    if door != "skill-arrives-on-attach":
        unsaved.rename(manifest)  # the original operation's complete response, not a fake collector result
    path, write = review_ledger.record_path(root, record_id), review_ledger.write_text_atomic
    saved, attempts, sends = path.read_bytes(), load_state(root).attempts, list(wave.sends)
    faults = []

    def fail_write(target, text, *args, **kwargs):
        if target == path:
            proposed = json.loads(text)
            [merged] = [row for row in proposed["rows"] if row["seat_id"] == adviser]
            assert (merged["operation_id"], merged["outcome"]) == (seat["operation_id"], seat["outcome"])
            if priced_skill:
                assert review_ledger.record_cost(proposed["rows"]) == {"usd": .24, "unknown": False}
                assert proposed["cost"] == {"usd": .34, "unknown": False}
            faults.append(target)
            raise OSError("injected late skill adviser ledger write failure")
        return write(target, text, *args, **kwargs)

    with monkeypatch.context() as patch:
        def forbidden(*_a, **_kw):
            pytest.fail("an unwritten preview must not reconcile or certify delivery")
        patch.setattr(review_ledger, "write_text_atomic", fail_write)
        patch.setattr(review_pause, "_settle_left_attempt", forbidden)
        patch.setattr(review_history, "retain_original_run_answers", forbidden)
        patch.setattr(review_waiting, "publish_delivery", forbidden)
        if door == "skill-arrives-on-attach":
            recorded = review_collection._recorded_producers

            def arrives(*args, **kwargs):
                prior_read = recorded(*args, **kwargs)
                unsaved.rename(manifest)
                return prior_read

            patch.setattr(review_collection, "_recorded_producers", arrives)
        preview = read()

    assert faults == [path] and path.read_bytes() == saved and load_state(root).attempts == attempts
    assert preview["durable"] is False and not preview["continuable_seats"]
    assert "same reference again at $0" in preview["collection_gap"]
    assert any(reason.startswith("review_ledger_unwritten:") for reason in preview["degraded_reasons"])
    if priced_skill:
        assert preview["wave_cost"] == {"usd": .24, "unknown": True}
    elif surface == "skill":
        assert preview["skill_review_reference"] == wave.reference
        assert preview["wave_cost"] == before["wave_cost"]
    assert preview["review_reference"] == before["review_reference"]
    assert (preview["aggregate"], preview["quorum"], preview["cost"]) == (before["aggregate"], before["quorum"], before["cost"])
    [observed] = [row for row in preview["rows"] if row["seat_id"] == adviser]
    assert (observed["status"], observed["operation_id"], observed["outcome"]) == ("responded", seat["operation_id"], seat["outcome"])
    retry = read()
    assert retry["cost"] == {"usd": 0.0, "unknown": False}
    assert retry.get("durable") is not False and not retry.get("collection_gap") and wave.sends == sends
    stored = review_ledger.load_record(root, record_id)
    if priced_skill:
        assert retry["wave_cost"] == stored["cost"] == {"usd": .34, "unknown": False}
    assert (stored["state"], stored["verdict"]["aggregate"], stored["verdict"]["quorum"]) == (
        "settled", opened["verdict"]["aggregate"], opened["verdict"]["quorum"])
    [collected] = [row for row in stored["rows"] if row["seat_id"] == adviser]
    assert collected["operation_id"] == seat["operation_id"] and collected["outcome"] == seat["outcome"]
    assert review_ledger.read_source(root, author, review_ledger.seat_text_source(collected)) == expected


def test_an_issued_skill_reuse_reads_an_adviser_the_original_wave_saved_late_and_a_stranger_collects_nothing(
        tmp_path, monkeypatch):
    """Task B was issued a reuse receipt for A's skill wave (``retain_job_receipt(issued_reuse=True)``, the host's own
    writer), whose additional adviser was still open. B's recorded Continue successor reads B's reference: before the
    adviser's producer saved its outcome the read names that gap; once it is saved the next read carries exactly that
    answer, under A's original operation. Nothing is sent, no attempt or continuation is created, A's row stays as it
    was, and no lifecycle step runs. A stranger holding the same reference is refused before any collection."""
    from types import SimpleNamespace as _NS

    from ouroboros.delegate_custody import custody_root
    from ouroboros.observability import call_manifest_path
    from ouroboros.review_state import ReviewStateMutation, load_state, update_state
    from ouroboros.skill_review_history import retain_job_receipt
    from ouroboros.tools import review_collection, skill_exec
    from tests.test_review_owner_loss_collection import _forget_this_process

    wave = _first_wave("skill", tmp_path, monkeypatch)
    record_id, digest, author, adviser, root = (wave.reference["record_id"], wave.reference["content_hash"],
                                                wave.ctx.task_id, "t1", wave.root)
    settled = review_ledger.load_record(root, record_id)
    [seat] = [row for row in settled["rows"] if row["seat_id"] == adviser]
    path = call_manifest_path(custody_root(wave.ctx), author, f"{seat['operation_id']}_response")
    unsaved = path.rename(path.with_name(path.name + ".unsaved"))  # its producer has not saved its outcome yet
    _reopened(wave, record_id, {adviser})
    _forget_this_process(_NS(ctx=wave.ctx))

    def compacted(state):
        [attempt] = [row for row in state.attempts if row.review_record_id == record_id]
        attempt.status, attempt.phase, attempt.late_result_pending = "reviewed", "complete", False
        attempt.raw_stripped, attempt.triad_raw_results = True, []
        return ReviewStateMutation(None, changed=True)

    update_state(root, compacted)
    review_ledger.revise_record(root, record_id, lambda record: {
        **record, "state": review_ledger.STATE_SETTLED,
        "rows": [{**row, "additional": True} if row["seat_id"] == adviser else row for row in record["rows"]]})
    opened = review_ledger.load_record(root, record_id)
    assert review_ledger.open_additional_seats(opened)
    retain_job_receipt(root, {"source": "tool", "task_id": "reuser-task", "skill": "alpha", "job_id": "job-b",
                              "content_hash": digest, "record_id": record_id}, issued_reuse=True)
    for task, status in ((author, "completed"), ("reuser-task", "completed"), ("reuser-next", "running"),
                         ("stranger-task", "running")):
        write_task_result(root, task, status, chat_id=7)
    _continue(root, "reuser-task", "reuser-next")
    reference = {"job_id": "job-b", "content_hash": digest, "record_id": record_id}
    reader, stranger = copy.copy(wave.ctx), copy.copy(wave.ctx)
    reader.task_id, stranger.task_id = "reuser-next", "stranger-task"
    _no_lifecycle(monkeypatch)
    sends, attempts = len(wave.sends), len(load_state(root).attempts)
    [row] = [item for item in load_state(root).attempts if item.review_record_id == record_id]

    def unchanged():
        assert len(wave.sends) == sends, "no POST or replay"
        assert len(load_state(root).attempts) == attempts, "a read starts no attempt"
        assert [item for item in load_state(root).attempts if item.review_record_id == record_id] == [row]

    def read():
        head, payload = _read_payload(skill_exec._handle_review_skill(reader, skill="alpha", review_reference=reference))
        assert head.startswith("Recorded skill review read at $0") and payload["record_id"] == record_id, head
        assert payload["continuable_seats"] == [] and not payload.get("continuation"), payload
        unchanged()
        return payload, review_ledger.load_record(root, record_id)

    with monkeypatch.context() as guard:
        guard.setattr(review_collection, "_recorded_producers",
                      lambda *_a, **_k: pytest.fail("a stranger's reference collects nothing"))
        assert "does not identify" in skill_exec._handle_review_skill(stranger, skill="alpha", review_reference=reference)
    unchanged()
    before, unread = read()
    assert unread["revision"] == opened["revision"] and review_ledger.open_additional_seats(unread)
    assert f"{adviser}: no verified complete producer outcome" in before["collection_gap"], before
    assert "this read sent nothing" in before["collection_gap"]
    unsaved.rename(path)  # the late answer, saved by A's original producer
    answer, after = read()
    assert after["state"] == "settled" and not any(review_ledger.seat_open(item) for item in after["rows"])
    assert "collection_gap" not in answer and answer["aggregate"] == opened["verdict"]["aggregate"]
    [collected] = [item for item in answer["rows"] if item["seat_id"] == adviser]
    assert collected["status"] == "responded" and (collected["operation_id"], collected["outcome"]) == (
        seat["operation_id"], seat["outcome"]), collected
    [source] = [ref for ref in collected["source_refs"] if ref.get("role") == "response"]
    assert review_ledger.read_source(root, author, source) == _producer_words(custody_root(wave.ctx), author, seat)
    assert ([item for item in after["rows"] if item["seat_id"] != adviser]
            == [item for item in opened["rows"] if item["seat_id"] != adviser]), "every counted seat as it was"
    with monkeypatch.context() as guard:  # after the late answer the stranger is still refused before any collection
        guard.setattr(review_collection, "_recorded_producers",
                      lambda *_a, **_k: pytest.fail("a stranger's reference collects nothing"))
        assert "does not identify" in skill_exec._handle_review_skill(stranger, skill="alpha", review_reference=reference)
    unchanged()


def test_a_code_reuse_of_another_tasks_wave_names_its_reference_as_the_original_lineages_only(tmp_path, monkeypatch):
    """The same request on the same checkout from another task reuses the settled record at $0 and returns its full
    result, but the returned ``review_reference`` names the original wave's task: only that task and its recorded
    Continue chain can read or collect it. The reuse says so beside the result; it issues no grant, and the reference
    stays refused to the reusing task. The author and its Continue successor see no such note."""
    from ouroboros.tools.review_change import _handle_review_change

    wave = _first_wave("change", tmp_path, monkeypatch)
    root, author, record_id = wave.root, wave.ctx.task_id, wave.reference["record_id"]
    aggregate = review_ledger.load_record(root, record_id)["verdict"]["aggregate"]
    ask, sends = {"subject": "index", "goal": "Bump", "scope": "app.py"}, len(wave.sends)

    def reuse(task):
        ctx = copy.copy(wave.ctx)
        ctx.task_id = task
        answer = _json(_handle_review_change(ctx, **ask))
        assert (answer["record_id"], answer["reused"], answer["aggregate"]) == (record_id, True, aggregate), answer
        assert answer["review_reference"]["task_id"] == author and answer["continuable_seats"] == []
        return ctx, answer

    assert "reference_scope" not in reuse(author)[1]
    _tasks(root, author=author)  # successor-task continues the author; stranger-task is unrelated
    assert "reference_scope" not in reuse("successor-task")[1]
    stranger, other = reuse("stranger-task")
    assert other["reference_scope"]["readable_by"] == "original_lineage_only", other
    assert other["reference_scope"]["task_id"] == author and "nothing was bought or sent" in other["reference_scope"]["detail"]
    refusal = _handle_review_change(stranger, review_reference=other["review_reference"])
    assert "does not name this author's review record" in refusal, refusal
    assert len(wave.sends) == sends, "a reuse sends nothing"


def test_an_attach_reads_the_row_its_record_found_never_a_same_ordinals_twin_elsewhere(tmp_path, monkeypatch):
    """A legacy drive keeps the predecessor's row; canonical custody holds another row with the same tool, task, retry key
    and attempt for another record. The attach reads the row ``record_attempt`` found, on its drive and by its record."""
    import dataclasses

    from ouroboros import review_pause
    from ouroboros.review_state import ReviewStateMutation, load_state, update_state
    from ouroboros.tools.review_change import _handle_review_change

    wave = _first_wave("change", tmp_path, monkeypatch)
    record_id = wave.reference["record_id"]
    [row] = [row for row in load_state(wave.root).attempts if row.review_record_id == record_id]
    child = wave.root / "state" / "headless_tasks" / wave.ctx.task_id / "data"
    for sub in ("state", "locks"):
        (child / sub).mkdir(parents=True)

    def take(state):
        state.attempts = [item for item in state.attempts if item.review_record_id != record_id]
        return ReviewStateMutation(None, changed=True)

    update_state(wave.root, take)
    update_state(child, lambda state: state.record_attempt(row))
    update_state(wave.root, lambda state: state.record_attempt(dataclasses.replace(row, review_record_id="another-record")))
    _tasks(wave.root, author=wave.ctx.task_id)
    real, read_rows = review_pause._left_attempt, []
    monkeypatch.setattr(review_pause, "_left_attempt", lambda left: read_rows.append(real(left)) or read_rows[-1])
    answer = _json(_handle_review_change(_successor(wave.ctx), review_reference=wave.reference))
    assert answer["record_id"] == record_id and "collection_gap" not in answer, answer
    assert [attempt.review_record_id for attempt in read_rows] == [record_id], read_rows
    assert len(wave.sends) == 3


def test_preflight_reserves_its_address_before_sending_without_heading_the_checkout(tmp_path, monkeypatch):
    """#4896's checkout heads (``review_state.current_look``) around three preflight looks: each opens its record at its
    reservation (revision 0, pending, before its paid stamp and first send) without heading its checkout; the settled
    look heads only its own checkout under the same id; a Continue successor then reads A and B at $0 by reference,
    sending nothing and moving no head. Only the fake model's physical send is stubbed."""
    import hashlib

    import requests

    from ouroboros import review_state, review_substrate
    from ouroboros.owner_continue import binding_sha
    from ouroboros.task_store import patch_document
    from ouroboros.tools.review_change import _handle_review_change
    from tests import _contributor_packet_shared as shared
    from tests.test_result_review import _floor_ctx

    monkeypatch.setenv('OUROBOROS_REVIEW_MAX_CYCLES', '5')
    ctx = _floor_ctx(tmp_path, monkeypatch)
    root = review_ledger.ledger_root(ctx)
    project, system = pathlib.Path(ctx.workspace_root), pathlib.Path(ctx.repo_dir)
    own, other = map(review_state.make_repo_key, (project, system))
    assert own != other
    sends, seen, catalogue_reads = [], [], []

    def catalogue_get(url, **kwargs):
        assert url == 'https://openrouter.ai/api/v1/models', url
        catalogue_reads.append(url)
        return SimpleNamespace(status_code=200, json=lambda: {'data': []})

    monkeypatch.setattr(requests, 'get', catalogue_get)
    paid_stamp = review_state.mark_review_attempt_paid
    fake_send = shared.golden_physical_seam(sends)

    def heads():
        return tuple((review_state.current_look(root, key) or {}).get('record_id') for key in (own, other, ''))

    def stamp(drive, **identity):
        [row] = [row for row in review_state.load_state(root).attempts if row.status == 'reviewing']
        opened = review_ledger.load_record(root, row.review_record_id) or {}
        seen.append({'id': row.review_record_id, 'paid': row.paid, 'record': opened,
                     'heads': heads(), 'prior_sends': len(sends)})
        return paid_stamp(drive, **identity)

    monkeypatch.setattr(review_state, 'mark_review_attempt_paid', stamp)
    monkeypatch.setattr(review_substrate.ReviewCoordinator, '_run_slot', fake_send)

    def ask(where, path, content, reviewer):
        path.write_bytes(content)
        shared.git(path.parent, 'add', path.name)
        return _json(_handle_review_change(ctx, root=where, subject='index', surface='preflight',
                                          reviewers=[reviewer], goal='Inspect the edit', scope=path.name))

    first = ask('active_workspace', project / 'app.py', b'VALUE = 2\n', 't1')
    a = first['record_id']
    assert heads() == (a, None, a)
    second = ask('system_repo', system / 'README.md', b'# Other checkout\n', 't1')
    b = second['record_id']
    before_c = heads()
    assert before_c == (a, b, b)
    last = ask('active_workspace', project / 'app.py', b'VALUE = 3\n', 's1')
    c = last['record_id']
    after_c = heads()
    assert len({a, b, c}) == 3 and after_c == (c, b, c)
    assert [observation['heads'] for observation in seen] == [(None, None, None), (a, None, a), before_c]
    assert [observation['prior_sends'] for observation in seen] == [0, 1, 2]

    def facts(payload):
        [row] = payload['rows']
        source = review_ledger.seat_text_source(row)
        if source is not None:
            assert source['role'] == 'response' and source['status'] == 'retained', source
            assert source['seat_id'] == row['seat_id'] and source['task_id'] == ctx.task_id, source
            answer = review_ledger.read_selected_source(root, ctx.task_id, payload['record_id'], row['seat_id'],
                role='response', part=source['part'], sha256=source['ref']['sha256'])
        else:
            answer = b''
        return {'id': payload['record_id'], 'state': payload['state'], 'revision': payload['revision'],
                'subject_sha': payload['subject']['diff_sha'],
                'capture_started_at': payload['subject']['capture_started_at'],
                'seat': row['seat_id'], 'operation': row['operation_id'], 'status': row['status'],
                'operation_state': row['operation_state'],
                'answer_role': (source or {}).get('role'), 'answer_source_status': (source or {}).get('status'),
                'answer_sha256': hashlib.sha256(answer).hexdigest(), 'answer_chars': len(answer.decode())}

    records = []
    for observed, result, send in zip(seen, (first, second, last), sends, strict=True):
        assert observed['paid'] is False and observed['id'] == result['record_id']
        reserved, settled = map(facts, (observed['record'], result))
        assert (reserved['id'], reserved['state'], reserved['revision']) == (settled['id'], 'pending', 0)
        assert (reserved['operation_state'], reserved['answer_chars']) == ('pending_dispatch', 0)
        assert (settled['state'], settled['revision']) == ('settled', 1)
        assert settled['status'] in review_ledger.ANSWERED_STATUSES and settled['answer_chars'] > 0
        for key in ('subject_sha', 'capture_started_at', 'operation', 'seat'):
            assert reserved[key] == settled[key], key
        assert settled['capture_started_at'] and settled['operation'] == send['operation_id']
        records.append({'reserved': reserved, 'settled': settled})
    assert len(records) == 3
    times = [record['settled']['capture_started_at'] for record in records]
    assert times[0] < times[1] < times[2]
    assert len({record['settled']['subject_sha'] for record in records}) == 3

    write_task_result(root, ctx.task_id, 'completed', chat_id=7)
    write_task_result(root, 'successor-task', 'running', chat_id=7)
    binding = {'successor_task_id': 'successor-task'}
    claim = {**binding, 'binding': binding, 'binding_sha256': binding_sha(binding), 'state': 'admitted'}
    patch_document(root, ctx.task_id, lambda document: {**document, 'continued_by': claim})
    successor = copy.copy(ctx)
    successor.task_id = 'successor-task'
    counts_before = (len(sends), len(review_state.load_state(root).attempts))
    catalogue_before = len(catalogue_reads)
    for index, prior in enumerate((first, second)):
        read = _json(_handle_review_change(successor, review_reference=prior['review_reference']))
        assert read['continuable_seats'] == [] and read['cost'] == {'usd': 0.0, 'unknown': False}
        assert 'collection_gap' not in read and read['reused'] is True
        measured = facts(read)
        for key, before_value in records[index]['settled'].items():
            if key != 'revision':  # a retained supplementary source may update record metadata
                assert measured[key] == before_value, (key, read)
        assert heads() == after_c
    counts_after = (len(sends), len(review_state.load_state(root).attempts))
    assert counts_before == counts_after == (3, 3)
    assert len(catalogue_reads) == catalogue_before


def test_a_continue_chain_reads_the_reply_whose_original_save_failed(tmp_path, monkeypatch):
    """#4964's held answer, read through a two-step Continue (#2901): the reply its save lost is not invented before the
    original writer lands it, then it is the original bytes under the original reference, record and operation, with
    one send. A read neither continues the seat nor dispatches; the author's own collection only nudges its writer."""
    from ouroboros import review_custody
    from ouroboros import review_substrate as substrate
    from ouroboros.observability import read_call_payload
    from ouroboros.review_dispatch import invoke_review_paid_stamp
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_change import _handle_review_change
    from tests import _contributor_packet_shared as fixture
    from tests.test_review_change_end_to_end import _foreign_project, _paid_rows

    monkeypatch.setattr("ouroboros.review_wave.SAVE_RETRY_FIRST_SEC", 3600.0)  # only a deliberate collection retries
    author, repo = _foreign_project(tmp_path, monkeypatch)
    root = author.drive_root
    (repo / "app.py").write_bytes(b"VALUE = 2\n")
    fixture.git(repo, "add", "app.py")
    tree_b = fixture.git(repo, "write-tree")
    words = fixture.ANSWERS["s1"].replace("s1 scope matches the title", "исходный отзыв Δ")
    sent, writes, writable = [], [], [False]
    persist = substrate.persist_call

    def model(assignment, **kwargs):
        invoke_review_paid_stamp(assignment.dispatch_stamp)
        sent.append((assignment.slot.slot_id, assignment.call_id))
        return substrate.ReviewAttemptResult({"content": words}, dict(fixture.GOLDEN_USAGE["s1"]), words)

    def store(drive, **kw):
        if sent and kw["call_id"] == sent[0][1] + "_response" and (kw.get("manifest") or {}).get("producer_complete"):
            writes.append(writable[0])
            if not writable[0]:
                raise OSError("synthetic producer store temporarily unavailable")
        return persist(drive, **kw)

    monkeypatch.setattr(substrate, "_execute_slot_attempt", model)
    monkeypatch.setattr(substrate, "persist_call", store)
    first = _json(_handle_review_change(author, subject="index", goal="Bump", scope="app.py",
                                        reviewers=["s1"], reason="one synthetic seat"))
    [(sid, op)] = sent
    ref = first["review_reference"]
    assert (sid, ref["task_id"], ref["record_id"]) == ("s1", author.task_id, first["record_id"])
    assert first["state"] == "pending" and first["subject"]["tree_sha"] == tree_b
    [pending] = first["rows"]
    assert (pending["operation_id"], pending["status"]) == (op, "pending"), pending  # held, its save failed
    _assert_no_response_source(pending)
    assert writes and not any(writes)
    producer = dict(task_id=author.task_id, call_id=op + "_response")
    with pytest.raises(FileNotFoundError):
        read_call_payload(root, **producer)

    (repo / "app.py").write_bytes(b"VALUE = 3\n")  # the current index differs from the reviewed one now
    fixture.git(repo, "add", "app.py")
    assert fixture.git(repo, "write-tree") != tree_b
    for task, status in ((author.task_id, "completed"), ("middle-task", "completed"), ("reader-task", "running")):
        write_task_result(root, task, status, chat_id=7)
    _continue(root, author.task_id, "middle-task")
    _continue(root, "middle-task", "reader-task")
    reader = ToolContext(repo_dir=author.repo_dir, system_repo_dir=author.system_repo_dir, drive_root=root,
                         workspace_root=repo, workspace_mode="external", task_id="reader-task")

    def read():
        result = _json(_handle_review_change(reader, review_reference=ref))
        assert result["review_reference"] == ref and result["subject"] == first["subject"]
        assert result["continuable_seats"] == [] and not result.get("continuation")
        assert result["cost"] == {"usd": 0.0, "unknown": False}
        assert sent == [(sid, op)], "reading this reference dispatched another reviewer"
        return result

    before = read()
    assert before["state"] == "pending" and before["rows"][0]["operation_id"] == op
    _assert_no_response_source(before["rows"][0])
    with pytest.raises(FileNotFoundError):
        read_call_payload(root, **producer)
    n = len(writes)
    refusal = _handle_review_change(reader, review_reference=ref, continue_seats=[{"seat_id": sid, "operation_id": op}])
    assert "TOOL_ARG_ERROR" in refusal and "own review" in refusal and len(writes) == n

    with review_custody._ACTIVE_LOCK:
        [original] = [entry for entry in review_custody._ACTIVE.values() if entry.operation_id == op]
    assert not original.event.is_set() and original.save_requested is not None
    writable[0] = True
    _handle_review_change(author, review_reference=ref)  # the author's own collection nudges the original writer
    assert original.event.wait(10)
    with review_custody._ACTIVE_LOCK:
        assert original.key not in review_custody._ACTIVE

    after = read()
    [row] = after["rows"]
    assert (after["state"], after["record_id"], row["status"], row["operation_id"]) == (
        "settled", first["record_id"], "responded", op)
    manifest, payload, _ = read_call_payload(root, **producer)
    assert manifest["producer_complete"] and manifest["slot_id"] == sid
    assert payload["producer_outcome"]["operation_id"] == op and payload["message"]["content"] == words
    [source] = [s for s in row["source_refs"] if s["role"] == "response"]
    assert source["seat_id"] == sid and source["task_id"] == author.task_id
    assert review_ledger.read_source(root, ref["task_id"], source) == words.encode("utf-8")
    [attempt] = _paid_rows(root, repo, paid_only=False)
    assert attempt.paid and attempt.task_id == author.task_id and attempt.review_record_id == first["record_id"]
    assert sent == [("s1", op)] and writes.count(True) == 1


def test_a_dead_owners_unreadable_saved_answer_stays_an_open_gap_and_is_read_at_zero_once_readable(tmp_path, monkeypatch):
    """#3418 R4 (1): a dead owner's paid seat whose producer DID save its answer, but whose saved bytes cannot be read when
    the death is recorded (an I/O failure, not a missing file), is neither kept nor lost: its row stays an open
    ``review_outcome_unread`` gap, its record seat stays open, the attempt itself is closed (no worker is said to be live)
    and a read while the bytes still fail closes nothing. Once they read, the next read by reference collects exactly the
    producer's bytes under the original operation at $0. Before the repair the death closed that seat as a lost worker."""
    from types import SimpleNamespace as _NS

    from ouroboros import observability, review_owner_custody
    from ouroboros.delegate_custody import custody_root
    from ouroboros.review_operation import UNREAD_OUTCOME
    from ouroboros.review_state import ReviewStateMutation, _attempt_has_active_review_custody, load_state, update_state
    from ouroboros.tools.review_change import _handle_review_change
    from tests.test_review_owner_loss_collection import DEAD_OWNER, _forget_this_process

    wave = _first_wave("change", tmp_path, monkeypatch)
    record_id, author = wave.reference["record_id"], wave.ctx.task_id
    seats = {seat["seat_id"]: seat for seat in review_ledger.load_record(wave.root, record_id)["rows"]}
    words = _producer_words(custody_root(wave.ctx), author, seats["t1"])
    _reopened(wave, record_id, {"t1", "s1"}, controller=False)

    def owned_by_the_dead(state):
        [attempt] = [row for row in state.attempts if row.review_record_id == record_id]
        attempt.review_owner_pid, attempt.paid = DEAD_OWNER, True
        return ReviewStateMutation(None, changed=True)

    update_state(wave.root, owned_by_the_dead)
    _forget_this_process(_NS(ctx=wave.ctx))
    real, unreadable = observability.read_call_payload, {f"{seats['t1']['operation_id']}_response"}

    def flaky(drive_root, *, task_id, call_id):
        if call_id in unreadable:
            raise PermissionError(13, "Permission denied", call_id)
        return real(drive_root, task_id=task_id, call_id=call_id)

    monkeypatch.setattr(observability, "read_call_payload", flaky)
    review_owner_custody.reconcile_review_custody_after_confirmed_process_deaths(wave.root, {DEAD_OWNER})
    [attempt] = [row for row in load_state(wave.root).attempts if row.review_record_id == record_id]
    written = {row["slot_id"]: row for row in attempt.triad_raw_results}
    assert (written["t1"]["failure_code"], written["t1"]["operation_state"], written["t1"]["late_result_pending"]) == (
        UNREAD_OUTCOME, "custody_lost", True), written["t1"]
    assert written["s1"]["operation_state"] in {"settled", "late_settled"} and not written["s1"].get("failure_code")
    assert attempt.status == "failed" and not _attempt_has_active_review_custody(attempt), "no worker is said to be live"
    assert "1 seat(s) kept" in attempt.block_details and "1 seat(s) keep a saved outcome not readable yet" in attempt.block_details
    rows = {row["seat_id"]: row for row in review_ledger.load_record(wave.root, record_id)["rows"]}
    assert review_ledger.seat_open(rows["t1"]) and not rows["t1"].get("failure_code"), rows["t1"]
    assert rows["s1"]["status"] == "responded", rows["s1"]
    _tasks(wave.root, author=author)
    successor, attempts = _successor(wave.ctx), len(load_state(wave.root).attempts)

    def read():
        answer = _json(_handle_review_change(successor, review_reference=wave.reference))
        assert answer["record_id"] == record_id and answer["continuable_seats"] == [], answer
        assert len(wave.sends) == 3 and len(load_state(wave.root).attempts) == attempts, "a read sends and starts nothing"
        return review_ledger.load_record(wave.root, record_id)

    held = read()
    t1 = next(row for row in held["rows"] if row["seat_id"] == "t1")
    assert held["state"] == review_ledger.STATE_PENDING and review_ledger.seat_open(t1), t1
    assert t1.get("failure_code") not in {"process_local_review_worker_lost", "review_custody_lost"}, t1
    unreadable.clear()  # the same saved bytes read now
    closed = read()
    t1 = next(row for row in closed["rows"] if row["seat_id"] == "t1")
    assert closed["state"] == "settled" and t1["status"] == "responded", (closed["state"], t1)
    assert (t1["operation_id"], t1["outcome"], t1["usd"]) == (seats["t1"]["operation_id"], seats["t1"]["outcome"], seats["t1"]["usd"])
    [source] = [ref for ref in t1["source_refs"] if ref["role"] == "response"]
    assert review_ledger.read_source(wave.root, author, source) == words


def test_maintenance_keeps_an_ended_authors_unread_saved_answer_owed_and_settles_it_at_zero_once_readable(tmp_path, monkeypatch):
    """#3418 R5 (1): the same unreadable saved answer under the owed duty of an ended author, its controller dead, so the
    maintenance pass takes the final close (``ended_left_review``). A final close used to fail the ``review_outcome_unread``
    seat as lost; now the first pass while the bytes still fail keeps the duty owed, the seat open and publishes nothing,
    and once the bytes read the next pass settles that original operation with the producer's own bytes. Nothing is sent."""
    from types import SimpleNamespace as _NS

    from ouroboros import late_review_marks, observability, review_owner_custody, review_pause, store
    from ouroboros.delegate_custody import custody_root
    from ouroboros.late_review_marks import OWED_SET, replay_owed_late_reviews
    from ouroboros.review_operation import UNREAD_OUTCOME
    from ouroboros.review_state import ReviewStateMutation, load_state, update_state
    from tests.test_review_owner_loss_collection import DEAD_OWNER, _forget_this_process

    wave = _first_wave("change", tmp_path, monkeypatch)
    record_id, author = wave.reference["record_id"], wave.ctx.task_id
    seats = {seat["seat_id"]: seat for seat in review_ledger.load_record(wave.root, record_id)["rows"]}
    words = _producer_words(custody_root(wave.ctx), author, seats["t1"])
    _reopened(wave, record_id, {"t1", "s1"}, controller=False)

    def owned_by_the_dead(state):
        [attempt] = [row for row in state.attempts if row.review_record_id == record_id]
        attempt.review_owner_pid, attempt.paid = DEAD_OWNER, True
        return ReviewStateMutation(None, changed=True)

    update_state(wave.root, owned_by_the_dead)
    _forget_this_process(_NS(ctx=wave.ctx))
    real, unreadable = observability.read_call_payload, {f"{seats['t1']['operation_id']}_response"}

    def flaky(drive_root, *, task_id, call_id):
        if call_id in unreadable:
            raise PermissionError(13, "Permission denied", call_id)
        return real(drive_root, task_id=task_id, call_id=call_id)

    monkeypatch.setattr(observability, "read_call_payload", flaky)
    review_owner_custody.reconcile_review_custody_after_confirmed_process_deaths(wave.root, {DEAD_OWNER})
    [attempt] = [row for row in load_state(wave.root).attempts if row.review_record_id == record_id]
    duty = {"surface": "change", "task_id": author, "record_id": record_id, "retry_key": attempt.review_retry_key,
            "attempt": int(attempt.attempt or 0)}
    assert review_pause.owe_unwaited_review(wave.ctx, **{k: v for k, v in duty.items() if k != "task_id"})
    duty_id = review_pause._left_mark_id(duty)
    _tasks(wave.root, author=author)  # the author's task ended
    with store.open_store(wave.root, write=True) as txn:  # its controller is gone: the replay takes the final close
        for duty_id, row in txn.set_rows(OWED_SET).items():
            txn.put_row(OWED_SET, duty_id, {**row, "controller": {"pid": 999999, "birth": "dead", "session": "dead"}})
    published, attempts = [], len(load_state(wave.root).attempts)
    monkeypatch.setattr(late_review_marks, "publish_late_review",
                        lambda _root, mark: published.append(mark) or _NS(status="saved"))

    def owed():
        with store.open_store(wave.root, write=False) as txn:
            return txn.set_rows(OWED_SET)

    def t1_of(record):
        return next(row for row in record["rows"] if row["seat_id"] == "t1")

    first = replay_owed_late_reviews(wave.root)
    assert first["waiting"] >= 1 and first["failed"] == 0, first
    assert duty_id in owed() and published == [], "the duty stays owed and no mark speaks for an unread answer"
    held = review_ledger.load_record(wave.root, record_id)
    assert held["state"] == review_ledger.STATE_PENDING and review_ledger.seat_open(t1_of(held)), t1_of(held)
    assert t1_of(held).get("failure_code") not in {"review_custody_lost", "process_local_review_worker_lost"}, t1_of(held)
    [row] = [r for r in load_state(wave.root).attempts if r.review_record_id == record_id]
    assert {r["slot_id"]: r for r in row.triad_raw_results}["t1"]["failure_code"] == UNREAD_OUTCOME
    assert len(wave.sends) == 3 and len(load_state(wave.root).attempts) == attempts, "a pass sends and starts nothing"
    unreadable.clear()  # the same saved bytes read now
    second = replay_owed_late_reviews(wave.root)
    assert second["settled"] >= 1 and second["failed"] == 0 and duty_id not in owed(), second
    closed = review_ledger.load_record(wave.root, record_id)
    t1 = t1_of(closed)
    assert closed["state"] == "settled" and t1["status"] == "responded", (closed["state"], t1)
    assert (t1["operation_id"], t1["outcome"], t1["usd"]) == (seats["t1"]["operation_id"], seats["t1"]["outcome"], seats["t1"]["usd"])
    [source] = [ref for ref in t1["source_refs"] if ref["role"] == "response"]
    assert review_ledger.read_source(wave.root, author, source) == words
    assert len(wave.sends) == 3 and len(load_state(wave.root).attempts) == attempts, "no seat was sent again"


@pytest.mark.parametrize("failure", ["unwritten", "unindexed"])
def test_a_record_that_cannot_be_opened_withdraws_its_reservation_as_a_zero_send(failure, tmp_path, monkeypatch):
    """#3418 R4 (3): the reservation wrote the roster row, then opening the wave's record failed before any worker started
    (``unwritten``: nothing reached disk; ``unindexed``: the record file was written, its index row was not). The row is
    withdrawn as the no-send it is (each seat ``not_dispatched`` at $0, the attempt closed, no open operation), a record
    left readable closes NOT_DISPATCHED, and the next identical request reviews instead of waiting on seats nobody sent.
    Before the repair that row stayed in flight and the next identical request rejoined it."""
    import ouroboros.review_substrate as substrate
    from ouroboros.review_state import _attempt_has_active_review_custody, load_state
    from ouroboros.tools.review_change import _handle_review_change
    from tests import _contributor_packet_shared as shared
    from tests.test_result_review import _floor_ctx

    ctx = _floor_ctx(tmp_path, monkeypatch)
    root = review_ledger.ledger_root(ctx)
    project = pathlib.Path(ctx.workspace_root)
    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends, failed = [], []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends))
    real = review_ledger._write_and_index

    def opening_fails(drive_root, path, payload, previous, prior=None):
        if not failed and payload.get("revision") == 0:  # the reservation's record, once
            failed.append(payload["record_id"])
            if failure == "unindexed":
                review_ledger.write_text_atomic(path, review_ledger.json_dumps_utf8(payload, ensure_ascii=False, indent=2) + "\n")
            raise OSError(28, "No space left on device")
        return real(drive_root, path, payload, previous, prior=prior)

    monkeypatch.setattr(review_ledger, "_write_and_index", opening_fails)
    ask = {"subject": "index", "goal": "Bump", "scope": "app.py"}
    _handle_review_change(ctx, **ask)
    assert failed and sends == [], "no seat was sent"
    [attempt] = [row for row in load_state(root).attempts if row.review_record_id == failed[0]]
    assert not attempt.paid and attempt.status != "reviewing" and not _attempt_has_active_review_custody(attempt), attempt
    assert attempt.triad_raw_results and all(
        row["operation_state"] == "not_dispatched" and row["cost_usd"] == 0.0 and not row.get("late_result_pending")
        for row in attempt.triad_raw_results), attempt.triad_raw_results
    record = review_ledger.load_record(root, failed[0])
    if failure == "unindexed":  # the half-written reservation closed from the withdrawn seats
        assert record["state"] == "settled" and record["verdict"]["aggregate"] == "NOT_DISPATCHED", record["verdict"]
        assert {row["operation_state"] for row in record["rows"]} == {"not_dispatched"}
        assert record["cost"] == {"usd": 0.0, "unknown": False}, record["cost"]
    assert record is None or not any(review_ledger.seat_open(row) for row in record["rows"]), record
    again = _json(_handle_review_change(ctx, **ask))
    assert len(sends) == 3 and again["review_reference"]["record_id"] != failed[0], "the next identical request reviews"


def test_a_paid_verdict_whose_ledger_write_failed_is_collected_by_the_identical_call_never_bought_again(
        tmp_path, monkeypatch):
    """A paid change wave answered, then replacing its pending reservation with the verdict failed. Its paid
    row stays the open custody of what its producers saved, so the identical warm call rejoins that purchase: the
    original record settles from the saved answers, with no send, attempt or cycle more and a $0 share of its own.
    Before the repair the row closed as reviewed and the identical call bought and sent the whole wave again."""
    from ouroboros import delegate_custody as custody
    from ouroboros.review_state import _attempt_has_active_review_custody, load_state
    from ouroboros.tools.review_change import _handle_review_change

    def answer(ctx, request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        if slot.slot_id == "t2":
            # Recovery needs this session's own start, not the unrelated run in the golden transcript.
            root = custody.custody_root(ctx)
            token, run_id = f"inv-{actor.operation_id}", f"run-{actor.operation_id}"
            pending_invocation_checkpoint(token)
            assert custody.record_started(root, custody.RunCustody(
                run_id=run_id, task_id=request.task_id, invocation_id=token, idempotency_key=token,
                root_task_id=actor.recovery_binding.get("root_task_id") or request.task_id))
            assert custody.emit(root, custody.SETTLED, {"run_id": run_id, "state": "succeeded"})
            actor.usage.update(delegated_run_id=run_id, delegated_run_started=True)
        return actor

    real, failed = review_ledger.write_text_atomic, []

    def verdict_unwritten(path, text, *args, **kwargs):
        payload = json.loads(text) if str(path).endswith(".json") else None
        replacing = isinstance(payload, dict) and payload.get("state") == "settled" and pathlib.Path(path).is_file()
        if not failed and replacing:
            failed.append(payload["record_id"])  # the pending reservation is about to be replaced
            raise OSError(28, "No space left on device")
        return real(path, text, *args, **kwargs)

    monkeypatch.setattr(review_ledger, "write_text_atomic", verdict_unwritten)
    wave = _first_wave("change", tmp_path, monkeypatch, change_answer=answer)
    monkeypatch.setattr(review_ledger, "write_text_atomic", real)
    record_id, sent = wave.reference["record_id"], len(wave.sends)
    pending = review_ledger.load_record(wave.root, record_id)
    assert failed == [record_id] and pending["revision"] == 0 and sent == 3
    expected = {seat["operation_id"]: _producer_words(custody.custody_root(wave.ctx), wave.ctx.task_id, seat)
                for seat in pending["rows"]}
    assert set(expected) == {send["operation_id"] for send in wave.sends}
    rows = load_state(wave.root).attempts
    [row] = [row for row in rows if row.review_record_id == record_id]
    assert row.paid and _attempt_has_active_review_custody(row), row
    again = _json(_handle_review_change(wave.ctx, subject="index", goal="Bump", scope="app.py"))
    settled = review_ledger.load_record(wave.root, record_id)
    assert (again["record_id"], again["state"], again["durable"]) == (record_id, "settled", True), again
    assert settled["state"] == "settled" and settled["verdict"]["aggregate"] == again["aggregate"], settled["verdict"]
    assert {seat["operation_id"] for seat in settled["rows"]} == set(expected)
    for seat in settled["rows"]:
        [source] = [ref for ref in seat["source_refs"] if ref["role"] == "response"]
        assert review_ledger.read_source(wave.root, wave.ctx.task_id, source) == expected[seat["operation_id"]]
    assert len(wave.sends) == sent, "nothing was sent again"
    after = load_state(wave.root).attempts
    assert len(after) == len(rows) and [item.review_record_id for item in after if item.paid] == [record_id], after
    assert again["cost"] == {"usd": 0.0, "unknown": False}, again["cost"]


def test_a_collectors_revision_before_the_waves_write_keeps_the_checkout_it_retained(tmp_path, monkeypatch):
    """#3418 R4 (2): a collector revised the wave's record before the wave wrote its own pending outcome. The
    wave's write keeps the identity the seats read, every answer already in, and the checkout its open seat still
    retains. Before the repair only a settled write carried retention, so this record named no retained checkout."""
    import ouroboros.review_substrate as substrate
    from ouroboros.tools import review_change
    from ouroboros.tools.registry import ToolContext
    from tests import _contributor_packet_shared as shared

    fixture = shared.init_installed_body(tmp_path)
    repo, drive = pathlib.Path(fixture["repo"]), tmp_path / "drive"
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", shared.golden_pool())
    golden = shared.golden_substrate([])

    def run_review_request(request, *, slots, **kwargs):
        result = golden(request, slots=slots, **kwargs)
        for actor in result.actors:
            if actor["slot_id"] == "t2":
                actor.update(status="error", raw_text="", error="logical wait expired", operation_state="in_flight",
                             late_result_pending=True)
        return result

    monkeypatch.setattr(substrate, "run_review_request", run_review_request)
    ctx = ToolContext(repo_dir=repo, drive_root=drive)
    revised, build = [], review_change.build_wave_record

    def collector_first(facts, **kwargs):
        record = build(facts, **kwargs)
        if not revised and review_ledger.load_record(drive, record.record_id):  # a collector revises before the wave writes
            revised.append(review_ledger.revise_record(drive, record.record_id, lambda current: current))
        return record

    monkeypatch.setattr(review_change, "build_wave_record", collector_first)
    result = review_change.run_review_change(ctx, root="system_repo", surface="change", goal="pending custody",
                                             subject="base..head", base=fixture["base_sha"], head=fixture["head_sha"])
    assert revised and revised[0]["revision"] >= 1, revised
    record = review_ledger.load_record(drive, result["record_id"])
    assert record["revision"] > revised[0]["revision"] and record["state"] == review_ledger.STATE_PENDING, (
        record["revision"], record["state"])
    subject = record["subject"]
    assert subject["checkout"] and subject["retained_checkout"] == subject["checkout"], subject
    assert pathlib.Path(subject["retained_checkout"]).is_dir() and subject["retention"]["seats"] == ["t2"], subject
    assert subject == result["subject"]
    rows = {row["seat_id"]: row for row in record["rows"]}
    assert review_ledger.seat_open(rows["t2"]) and all(
        row["status"] == "responded" for sid, row in rows.items() if sid != "t2"), rows


def test_the_original_authors_bare_skill_review_reads_its_own_late_seat_at_zero(tmp_path, monkeypatch):
    """#3418 R4 (4): the skill wave's own author reads its pending wave through the bare ``skill_review`` reference. Its
    late seat stays open while its producer has saved nothing; once the producer saved it, the author's next bare read
    collects exactly those bytes under the original operation, read-only, sending nothing and starting no attempt. Before
    the repair only another task's read collected; the author's own read returned the record as it stood."""
    from types import SimpleNamespace as _NS

    from ouroboros.delegate_custody import custody_root
    from ouroboros.observability import call_manifest_path
    from ouroboros.review_state import load_state
    from ouroboros.tools import skill_exec
    from tests.test_review_owner_loss_collection import _forget_this_process

    wave = _first_wave("skill", tmp_path, monkeypatch)
    record_id, author, late = wave.reference["record_id"], wave.ctx.task_id, "t1"
    seats = {seat["seat_id"]: seat for seat in review_ledger.load_record(wave.root, record_id)["rows"]}
    expected = _producer_words(custody_root(wave.ctx), author, seats[late])
    path = call_manifest_path(custody_root(wave.ctx), author, f"{seats[late]['operation_id']}_response")
    held = path.rename(path.with_name(path.name + ".unsaved"))
    _reopened(wave, record_id, {late})
    _forget_this_process(_NS(ctx=wave.ctx))
    _no_lifecycle(monkeypatch)
    attempts = len(load_state(wave.root).attempts)

    def read():
        head, answer = _read_payload(skill_exec._handle_review_skill(wave.ctx, skill="alpha", review_reference=wave.reference))
        assert head.startswith("Recorded skill review read at $0") and answer["record_id"] == record_id, head
        assert len(wave.sends) == 3 and len(load_state(wave.root).attempts) == attempts, "no POST, replay or new attempt"
        return answer, {seat["seat_id"]: seat for seat in review_ledger.load_record(wave.root, record_id)["rows"]}

    _, before = read()
    assert review_ledger.seat_open(before[late]), before[late]
    held.rename(path)  # its producer saved the answer
    answer, after = read()
    assert not review_ledger.seat_open(after[late]) and after[late]["status"] == "responded", after[late]
    assert (after[late]["operation_id"], after[late]["outcome"]) == (seats[late]["operation_id"], seats[late]["outcome"])
    [source] = [ref for ref in after[late]["source_refs"] if ref["role"] == "response"]
    assert review_ledger.read_source(wave.root, author, source) == expected
    assert next(row for row in answer["rows"] if row["seat_id"] == late)["status"] == "responded"


def test_a_skill_review_read_offers_a_stopped_seat_only_to_the_author_who_can_continue_it(reviewed_b, monkeypatch):
    """#3418 R4 (4): a settled skill wave read through the bare reference by a recorded Continue successor names a stopped
    seat as unavailable to it, never as an offer it cannot take; the read sends nothing."""
    from ouroboros.tools import review_change, skill_exec

    b, ctx = reviewed_b, reviewed_b.ctx
    real, stop = review_change.review_result, {"seat_id": "t1", "operation_id": "op-stopped", "run_id": "run-stopped"}
    monkeypatch.setattr(review_change, "review_result", lambda record, *, reused, cost=None: {
        **real(record, reused=reused, cost=cost), "continuable_seats": [dict(stop)]})
    _no_lifecycle(monkeypatch)
    ctx.task_id = "successor-task"
    _head, payload = _read_payload(skill_exec._handle_review_skill(ctx, skill="alpha", review_reference=b.reference))
    assert payload["continuable_seats"] == [], payload["continuable_seats"]
    [refused] = payload["continuation_unavailable"]
    assert (refused["seat_id"], refused["reason"]) == ("t1", "roster_unavailable"), refused
    assert "own author's to continue" in refused["message"], refused
    assert len(b.sends) == b.paid


@pytest.mark.parametrize("surface,compacted,explicit_read", [
    ("change", False, False), ("change", True, False), ("result", True, False), ("change", True, True), ("result", True, True)])
def test_the_original_authors_bare_reference_collects_an_adviser_saved_late_after_the_counted_verdict(
        surface, compacted, explicit_read, tmp_path, monkeypatch):
    """#3418: the counted verdict is settled and one additional adviser is still open. The original author's
    ``review_change(review_reference=...)``, bare or with the offered ``read=True``, collects that adviser's answer once its
    producer saved it, by the operation the record reserved, with its attempt row kept or compacted (an explicit read of a
    compacted row has no roster to join and reads the record's own addresses); the counted seats and verdict stay as they
    were, and nothing is sent, continued or started, not even a recorded choice left unsent."""
    from types import SimpleNamespace as _NS

    from ouroboros.delegate_custody import custody_root
    from ouroboros.observability import call_manifest_path
    from ouroboros.review_state import ReviewStateMutation, load_state, update_state
    from ouroboros.tools.review_change import _handle_review_change
    from tests.test_review_owner_loss_collection import _forget_this_process

    wave = _first_wave(surface, tmp_path, monkeypatch)
    record_id, author, adviser, root = wave.reference["record_id"], wave.ctx.task_id, "t1", wave.root
    settled = review_ledger.load_record(root, record_id)
    [seat] = [row for row in settled["rows"] if row["seat_id"] == adviser]
    path = call_manifest_path(custody_root(wave.ctx), author, f"{seat['operation_id']}_response")
    unsaved = path.rename(path.with_name(path.name + ".unsaved"))
    _reopened(wave, record_id, {adviser}, controller=False)
    _forget_this_process(_NS(ctx=wave.ctx))
    if compacted:
        def compact(state):
            [attempt] = [row for row in state.attempts if row.review_record_id == record_id]
            attempt.status, attempt.phase, attempt.late_result_pending = "reviewed", "complete", False
            attempt.raw_stripped, attempt.triad_raw_results = True, []
            return ReviewStateMutation(None, changed=True)
        update_state(root, compact)
    unsent = [{"operation_id": seat["operation_id"], "supersedes": "op-before-the-choice"}] if explicit_read else []
    review_ledger.revise_record(root, record_id, lambda record: {
        **record, "state": review_ledger.STATE_SETTLED,
        "rows": [{**row, "additional": True, **({"continuations": unsent} if unsent else {})}
                 if row["seat_id"] == adviser else row for row in record["rows"]]})
    opened = review_ledger.load_record(root, record_id)
    assert review_ledger.open_additional_seats(opened)
    from ouroboros.review_continuation import current_decisions
    assert bool(current_decisions(opened)) is explicit_read  # a read never restores this recorded, unsent choice
    sent = len(wave.sends)
    [paid] = [row for row in load_state(root).attempts if row.review_record_id == record_id]

    def read():
        answer = _json(_handle_review_change(wave.ctx, review_reference=wave.reference, **(
            {"read": True} if explicit_read else {})))
        assert not answer.get("continuation") and answer["record_id"] == record_id, answer
        assert len(wave.sends) == sent, "no POST, replay or new start"
        [row] = [row for row in load_state(root).attempts if row.review_record_id == record_id]
        assert (row.attempt, row.paid, row.review_retry_key) == (paid.attempt, paid.paid, paid.review_retry_key)
        return answer, review_ledger.load_record(root, record_id)

    before, unread = read()
    assert review_ledger.open_additional_seats(unread) and unread["verdict"] == opened["verdict"]
    assert f"{adviser}: no verified complete producer outcome" in before["collection_gap"], before
    unsaved.rename(path)  # the late answer, saved by its producer
    answer, after = read()
    assert after["state"] == "settled" and not any(review_ledger.seat_open(item) for item in after["rows"])
    assert answer["aggregate"] == opened["verdict"]["aggregate"] and "collection_gap" not in answer
    moved = {"per_row", "additional_findings"}
    assert ({key: value for key, value in after["verdict"].items() if key not in moved}
            == {key: value for key, value in opened["verdict"].items() if key not in moved}), "the counted verdict is as it was"
    assert ([item for item in after["rows"] if item["seat_id"] != adviser]
            == [item for item in opened["rows"] if item["seat_id"] != adviser]), "and so is every counted seat"
    [collected] = [item for item in after["rows"] if item["seat_id"] == adviser]
    assert collected["additional"] is True and collected["status"] == "responded"
    assert (collected["operation_id"], collected["outcome"]) == (seat["operation_id"], seat["outcome"])
    again, same = read()
    assert same["revision"] == after["revision"] and "collection_gap" not in again
