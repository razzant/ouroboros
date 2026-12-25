"""The words an answer has read are separate from what the answer means.

An accepted answer has read my human's words up to the version its own request
carried (``delivery_seal.acknowledge_shown_words``): that moves neither the
review subject, a review already bought nor the answer's evidence binding. The
root admission seal (``delivery_seal``) reads the same fact.
"""
from __future__ import annotations

import copy
import json
import queue
import threading
from types import SimpleNamespace

import pytest

from ouroboros import loop
from ouroboros.delivery_seal import (
    _end_task_acceptance_fence,
    _owner_generation_changed,
    _release_for_owner_followup,
)
from ouroboros.loop_delivery import (
    _PARTIAL_EVIDENCE_PREFIX,
    _current_delivery_candidate,
    _no_tool_final_answer,
    _replace_delivery_candidate,
    completion_observation,
    consume_completion_request,
    delivery_subject_hash,
    delivery_subject_projection,
)
from ouroboros.loop_messages import _record_owner_directive, owner_source_sha256


@pytest.fixture
def case(tmp_path):
    agent = SimpleNamespace(_owner_message_generation=0, _accepting_owner_messages=True)
    tool_ctx = SimpleNamespace(
        task_id="root", task_attempt=1, drive_root=tmp_path, budget_drive_root=tmp_path,
        task_metadata={"root_task_id": "root"}, task_contract={"expected_output": "Complete report"},
        _owner_directives=[], _loop_mailbox_seen_ids=set(), owner_message_admission_agent=agent,
        owner_message_admission_lock=threading.RLock(),
    )
    _record_owner_directive(tool_ctx, source="initial_user", content="Prepare the full report.", msg_id="first")
    tools = SimpleNamespace(_ctx=tool_ctx)
    trace = {"tool_calls": [], "review_runs": [], "reasoning_notes": []}
    ctx = SimpleNamespace(
        tools=tools, task_id="root", root_task_id="root", drive_root=tmp_path, status_drive_root=tmp_path,
        drive_logs=tmp_path / "logs", messages=[], incoming_messages=queue.Queue(),
        accumulated_usage={}, event_queue=None, round_idx=2, max_rounds=20, task_type="task",
    )
    tool_ctx._loop_incoming_messages = ctx.incoming_messages
    tool_ctx._completion_observation = completion_observation(tool_ctx, trace)
    candidate = _replace_delivery_candidate(tools, ctx, trace, "The complete report.", control="candidate")
    run = {"authority": "host_root", "candidate_hash": candidate.content_sha256,
           "panel_id": "panel", "binding_hash": "binding", "aggregate_signal": "PASS"}
    trace["review_runs"].append(run)
    trace["review_decision"] = {"panel_id": "panel", "binding_hash": "binding"}
    return tool_ctx, tools, ctx, trace, candidate, run


def _followup(tool_ctx, text):
    tool_ctx.owner_message_admission_agent._owner_message_generation += 1
    _record_owner_directive(tool_ctx, source="direct_incoming", content=text, msg_id="followup")


def _finish(tool_ctx, **selected):
    from ouroboros.tools.control_runtime import _finish_task

    assert json.loads(_finish_task(tool_ctx, action="finish", **selected))["status"] == "completion_requested"


def _select_retained(tools, ctx, trace):
    """The next request, with everything read so far, and its choice of the kept answer."""
    tool_ctx = tools._ctx
    tool_ctx._completion_observation = completion_observation(tool_ctx, trace)
    _finish(tool_ctx, answer_sha256=tool_ctx._delivery_candidate.content_sha256)
    assert consume_completion_request(tools, ctx, trace)
    return tool_ctx._delivery_candidate.full_text


@pytest.mark.parametrize("text", ["Как дела?", "То есть мне нужен тот же полный отчёт."])
def test_consumed_status_or_rephrasing_keeps_subject_and_review_evidence(case, text):
    tool_ctx, tools, ctx, trace, candidate, run = case
    before = delivery_subject_hash(tool_ctx, trace)
    original = copy.deepcopy(tool_ctx._owner_directives)
    _followup(tool_ctx, text)
    assert _owner_generation_changed(tool_ctx)
    assert delivery_subject_hash(tool_ctx, trace) == before
    assert _current_delivery_candidate(ctx, trace) is None
    tool_ctx._delivery_control_required = True
    answer = _select_retained(tools, ctx, trace)
    assert answer == "The complete report."
    assert delivery_subject_hash(tool_ctx, trace) == before
    assert not run.get("superseded_by_revision")
    assert _current_delivery_candidate(ctx, trace) is candidate
    assert tool_ctx._owner_directives[:1] == original
    assert tool_ctx._owner_directives[-1]["content"] == text


def test_memory_narration_and_context_view_do_not_change_subject(case):
    tool_ctx, _tools, ctx, trace, _candidate, _run = case
    before = delivery_subject_hash(tool_ctx, trace)
    trace["reasoning_notes"].append("The current report is complete.")
    trace["tool_calls"].append({"tool": "knowledge_write", "args": {"topic": "lesson"},
                               "status": "ok", "result": "Knowledge recorded"})
    ctx.messages.clear()  # Rebuilding a model view cannot lose the retained owner source.
    assert delivery_subject_hash(tool_ctx, trace) == before
    assert "Prepare the full report." in json.dumps(delivery_subject_projection(tool_ctx, trace))


@pytest.mark.parametrize("arrival", ["delivered", "incoming_queue", "mailbox"])
def test_an_answer_never_counts_words_its_request_did_not_carry(case, arrival):
    """Whatever came after the request left is not read by its answer: words a later drain already showed move the
    corpus past the version the answer has read, and words still waiting refuse the root's seal."""
    tool_ctx, tools, ctx, trace, candidate, _run = case
    sealed = []
    tool_ctx._task_acceptance_fence_token = "final"
    tool_ctx.end_acceptance_fence = lambda **kwargs: sealed.append(kwargs["outcome"]) or {"ok": True, "status": "sealed"}
    tool_ctx._completion_observation = completion_observation(tool_ctx, trace)
    carried = tool_ctx._completion_observation["owner_source_sha256"]
    _finish(tool_ctx, answer_sha256=candidate.content_sha256)
    if arrival == "incoming_queue":
        ctx.incoming_messages.put("Still unread")
    elif arrival == "mailbox":
        from ouroboros.owner_mailbox import write_owner_message
        assert write_owner_message(tool_ctx.drive_root, "Still unread", "root", msg_id="queued")
    assert consume_completion_request(tools, ctx, trace)
    if arrival == "delivered":
        _record_owner_directive(tool_ctx, source="direct_incoming", content="New requirement")
    assert tool_ctx._acceptance_ack_source_sha256 == carried
    assert _owner_generation_changed(tool_ctx) is (arrival == "delivered")
    assert _end_task_acceptance_fence(tool_ctx, outcome="author_stop") and sealed == ["revision"]


def test_arrival_retains_old_paid_review_instead_of_declaring_semantic_change(case):
    """An owner follow-up reopens a sealed root for Main: the selected completion is
    void and the seal is released as a revision, while the paid review and its
    decision stay exactly as they were — arrival is unread input, not a judgment."""
    tool_ctx, _tools, _ctx, trace, _candidate, run = case
    trace["task_completion"] = {"action": "stop", "rationale": "Waiting for the owner.", "answer_sha256": "a" * 64}
    tool_ctx._task_acceptance_sealed_fence_token = "sealed-root"
    calls = []
    tool_ctx.end_acceptance_fence = lambda **kwargs: calls.append(kwargs) or {"ok": True, "status": "released"}
    _followup(tool_ctx, "Status?")
    assert _release_for_owner_followup(tool_ctx, trace)
    assert [call["outcome"] for call in calls] == ["revision"]
    assert tool_ctx._task_acceptance_fence_generation_mismatch is False
    assert "task_completion" not in trace
    assert not run.get("superseded_by_revision")
    assert trace["review_decision"] == {"panel_id": "panel", "binding_hash": "binding"}
    assert "acceptance_decision" not in trace


def test_freezing_a_request_counts_nothing_as_read_until_its_answer_is_accepted(case):
    tool_ctx, _tools, _ctx, trace, _candidate, _run = case
    previous = tool_ctx._acceptance_ack_source_sha256
    _followup(tool_ctx, "Status?")
    observed = completion_observation(tool_ctx, trace)
    assert observed["owner_source_sha256"] == owner_source_sha256(tool_ctx) != previous
    assert tool_ctx._acceptance_ack_source_sha256 == previous


def test_a_selected_finish_delivers_without_opening_the_seal_and_closes_ingress(case, monkeypatch):
    """A plain finish never opens the root admission seal (only an author stop does);
    delivery finalizes services, passes the result review step, and closes owner
    ingress under the admission lock."""
    tool_ctx, tools, ctx, trace, candidate, _run = case
    tool_ctx._delivery_control_required = True
    seen = []
    monkeypatch.setattr(loop, "_project_child_result_dispositions", lambda *_args: None)
    monkeypatch.setattr(loop, "_enforce_plan_gate", lambda *_args: False)
    monkeypatch.setattr(loop, "_compute_subagent_handoff", lambda *_args: "")
    monkeypatch.setattr(loop, "_maybe_inject_finalization_nudges", lambda *_args: False)
    monkeypatch.setattr(loop, "_finalize_task_services", lambda *_args: seen.append("services") or False)
    monkeypatch.setattr(loop, "_plan_gate_disclosure", lambda *_args: "")
    monkeypatch.setattr(loop, "_forced_orphan_note", lambda *_args, **_kwargs: "")
    fences = []
    tool_ctx.begin_acceptance_fence = lambda **kwargs: fences.append(kwargs) or {"token": "never", "owner_message_generation": 0}
    tool_ctx.end_acceptance_fence = lambda **kwargs: fences.append(kwargs) or {"ok": True, "status": "sealed"}

    def review(_ctx, content, _trace, _hold):
        seen.append(content)
        return False

    monkeypatch.setattr("ouroboros.tools.review_result.result_review_at_delivery", review)
    monkeypatch.setattr(loop, "_handle_text_response", lambda text, *_args: (text, {}, trace))
    selected = _select_retained(tools, ctx, trace)
    returned = _no_tool_final_answer(
        selected, ctx, trace, tools, ctx.incoming_messages,
        set(), lambda *_args: None, explicit_candidate=True,
    )
    assert seen == ["services", candidate.full_text]
    assert returned[0] == candidate.full_text
    assert fences == []
    assert not getattr(tool_ctx, "_task_acceptance_sealed_fence_token", None)
    assert tool_ctx.owner_message_admission_agent._accepting_owner_messages is False


def test_pending_ingress_cannot_be_hidden_by_a_new_final_fence(case):
    tool_ctx, _tools, ctx, _trace, _candidate, _run = case
    tool_ctx._task_acceptance_fence_token = "final"
    tool_ctx._task_acceptance_owner_generation = 1
    tool_ctx.owner_message_admission_agent._owner_message_generation = 1
    called = []
    tool_ctx.end_acceptance_fence = lambda **kwargs: called.append(kwargs) or {"ok": True, "status": "released"}
    ctx.incoming_messages.put("Not yet delivered to Main")
    assert _end_task_acceptance_fence(tool_ctx, outcome="author_stop")
    assert called[-1]["outcome"] == "revision"
    assert tool_ctx._task_acceptance_fence_generation_mismatch is True


def _reviewed(tool_ctx, trace):
    """A settled result review of the answer as it stands."""
    from ouroboros.tools.review_result import _bind_review_run

    subject_sha = delivery_subject_hash(tool_ctx, trace)
    bound = _bind_review_run(trace, {"record_id": "r1", "verdict": {"aggregate": "PASS"},
                                     "subject": {"diff_sha": subject_sha}}, subject_sha, "advisory")
    assert not bound.get("superseded_by_revision")
    return bound


@pytest.mark.parametrize("selected", ["same words", "hash"])
def test_changed_material_under_the_same_reply_supersedes_the_bound_result_run(case, selected):
    """#3304: finishing with the same reply over changed material (a file edited since) is a new review subject: the
    earlier result run is superseded, the finish door's one fact turns unexamined and the record keeps
    ``receipt_absent``. New words of my human alone change none of it. A hash names the kept answer with its old
    evidence, so the host shows the change once and the repeated selection binds the new material."""
    from ouroboros.outcomes import EXECUTION_OK, apply_receipt_absent_flag, result_unexamined
    from ouroboros.delivery_facts import evidence_notice_control

    tool_ctx, tools, ctx, trace, candidate, _run = case
    trace["tool_calls"].append({"tool": "write_file", "args": {"path": "report.md"}, "status": "ok"})
    candidate = _replace_delivery_candidate(tools, ctx, trace, candidate.full_text, control="candidate")
    bound = _reviewed(tool_ctx, trace)
    assert result_unexamined(trace) is False
    _followup(tool_ctx, "Is it ready?")

    def finish():
        tool_ctx._completion_observation = completion_observation(tool_ctx, trace)
        _finish(tool_ctx, **({"answer": candidate.full_text} if selected == "same words"
                             else {"answer_sha256": candidate.content_sha256}))
        assert consume_completion_request(tools, ctx, trace)
        return tool_ctx._delivery_candidate

    assert finish() is candidate and not bound.get("superseded_by_revision"), "unchanged material keeps the run current"
    assert result_unexamined(trace) is False

    trace["tool_calls"].append({"tool": "write_file", "args": {"path": "extra.md", "content": "New"}, "status": "ok"})
    fresh = finish()
    if selected == "hash":
        assert fresh is candidate and not bound.get("superseded_by_revision"), "the kept answer, with its old evidence"
        candidate.finalization_control = evidence_notice_control(
            tool_ctx._delivery_evidence_revision, tool_ctx._delivery_evidence_fingerprint)  # shown once by delivery
        fresh = finish()
    assert fresh is not candidate and fresh.full_text == candidate.full_text
    assert bound.get("superseded_by_revision"), "changed material is a new review subject (#3304)"
    assert result_unexamined(trace) is True, "the door's one fact turns unexamined again"
    outcome = {"outcome_axes": {"objective": {"status": "not_evaluated"}, "execution": {"status": EXECUTION_OK}}}
    apply_receipt_absent_flag(outcome, trace, tool_ctx.drive_root, "root")
    assert "receipt_absent" in (outcome["outcome_axes"]["objective"].get("warnings") or []), "the record keeps the fact"


@pytest.mark.parametrize("evidence", ["readable", "partly unread"])
def test_reading_new_words_expires_no_review_and_rebinds_no_evidence(case, monkeypatch, evidence):
    """My human asked something while the review of this answer runs: finishing with the kept answer counts their words
    as read, and the paid review, its subject and the answer's evidence binding stay as they were (#5690)."""
    tool_ctx, tools, ctx, trace, candidate, _run = case
    bound, before = _reviewed(tool_ctx, trace), delivery_subject_hash(tool_ctx, trace)
    binding = (candidate.evidence_revision, candidate.evidence_fingerprint)
    _followup(tool_ctx, "How long will it take?")
    if evidence == "partly unread":  # one provider of the evidence is down: every observation of it is partial
        monkeypatch.setattr("ouroboros.loop_delivery.observed_delivery_evidence",
                            lambda *_args, **_kwargs: _PARTIAL_EVIDENCE_PREFIX + "f" * 64)
    _select_retained(tools, ctx, trace)
    assert tool_ctx._acceptance_ack_source_sha256 == owner_source_sha256(tool_ctx)
    assert not bound.get("superseded_by_revision")
    assert (candidate.evidence_revision, candidate.evidence_fingerprint) == binding
    if evidence == "readable":
        assert delivery_subject_hash(tool_ctx, trace) == before
