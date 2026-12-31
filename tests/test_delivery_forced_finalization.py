from __future__ import annotations

import copy
import hashlib
import json
import queue
import threading
import time
from types import SimpleNamespace

import pytest

from tests._delivery_candidate_shared import (
    write_child as _write_child,
    write_confirmed_disposition_fixture as _write_confirmed_disposition,
)


def _forced_test_context(tmp_path, *, usage=None, incoming=None):
    from tests.test_loop_acceptance_gate import _seed_acceptance_root
    _seed_acceptance_root(tmp_path, "parent1", SimpleNamespace())
    import ouroboros.loop as loop
    from ouroboros.tools.registry import ToolRegistry

    trace = {"tool_calls": [], "reasoning_notes": []}
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.task_id = "parent1"
    registry._ctx.task_contract = {"expected_output": "A verified result"}
    registry._ctx.task_metadata = {
        "budget_drive_root": str(tmp_path), "root_task_id": "parent1",
    }
    ctx = loop._RoundLimitContext(
        [{"role": "user", "content": "task"}],
        SimpleNamespace(),
        "test-model",
        "medium",
        1,
        tmp_path / "logs",
        "parent1",
        2,
        None,
        usage if usage is not None else {},
        "",
        False,
        10,
        drive_root=tmp_path,
        incoming_messages=incoming,
        owner_msg_seen=set(),
    )
    loop._finalize_limit_ctx(ctx, registry, trace)
    return loop, registry, ctx, trace


def _select_completion(registry, ctx, trace, *, answer=None, answer_sha256=None, action="finish", rationale=""):
    """Stage the author's current observation and consume its real request."""
    from ouroboros.loop_delivery import completion_observation, consume_completion_request
    from ouroboros.tools.control_runtime import stage_completion_request

    registry._ctx._completion_observation = completion_observation(registry._ctx, trace)
    response = stage_completion_request(registry._ctx, {"action": action, "answer": answer,
        "answer_sha256": answer_sha256, "rationale": rationale})
    assert json.loads(response)["status"] == "completion_requested"
    assert consume_completion_request(registry, ctx, trace), trace.get("completion_refusals")


def _bind_host_pass(loop, registry, trace, candidate):
    """Attach a pre-fold exact authoritative PASS to the current delivery candidate.

    Nothing writes these any more: the panel records and the binding are the shapes the
    retired task acceptance stored (its binder's exact output), as a candidate restored
    from an old record still carries them, so the rails' handling of a historical binding
    stays pinned.
    """

    trace["review_decision"] = {
        "eligibility": "eligible",
        "trigger": "auto_nondirect",
        "panel_id": "panel-accepted",
        "binding_hash": "binding-accepted",
    }
    trace["acceptance_decision"] = {
        "status": "accepted",
        "source": "task_acceptance_review",
        "rationale": "The exact candidate passed host acceptance.",
    }
    run = {
        "request": {
            "surface": "task_acceptance",
            "policy": {"min_successful_slots": 1},
        },
        "actors": [],
        "authority": "host_root",
        "candidate_hash": candidate.content_sha256,
        "panel_id": "panel-accepted",
        "binding_hash": "binding-accepted",
        "evidence_revision": "accepted-evidence",
        "fence_hash": "accepted-fence",
        "aggregate_signal": "PASS",
        "enforcement_impact": "allows_completion",
    }
    trace["review_runs"] = [run]
    candidate.acceptance_binding = {
        **loop._unaccepted_delivery_binding(registry, candidate.content_sha256),
        "acceptance_status": "pass",
        "authoritative": True,
        "panel_id": run["panel_id"],
        "binding_hash": run["binding_hash"],
        "fence_hash": run["fence_hash"],
        "review_evidence_revision": run["evidence_revision"],
    }
    loop._publish_delivery_candidate(registry, candidate, trace)
    return run


def _write_deferred_child(tmp_path):
    _write_child(tmp_path)
    _write_confirmed_disposition(
        tmp_path,
        disposition="deferred",
        rationale="defer until the next run",
    )


def _assert_forced_deferred_outcome(text, usage, trace, reason_code):
    from ouroboros.outcomes import derive_loop_outcome

    projection = trace["child_result_dispositions"]
    assert projection["deferred_count"] == 1
    assert projection["current"][0]["child_task_id"] == "child1"
    assert projection["current"][0]["disposition"] == "deferred"
    outcome = derive_loop_outcome(text, usage, trace)
    assert outcome["outcome_axes"]["execution"]["status"] == "best_effort"
    assert outcome["outcome_axes"]["execution"]["reason_code"] == reason_code
    assert outcome["outcome_axes"]["objective"]["status"] == "best_effort"
    assert outcome["outcome_axes"]["objective"]["source"] == "child_result_disposition"
    assert outcome["outcome_axes"]["objective"]["deferred_count"] == 1
    # The trace is not stored: the forced rail's verdict reaches the result only through its trace refs.
    assert outcome["trace_refs"]["forced_finalization"] == trace["forced_finalization"]
    assert outcome["trace_refs"]["forced_finalization"]["reason_code"] == reason_code


def test_forced_verdicts_ride_trace_refs_and_ordinary_finals_carry_none():
    from ouroboros.outcomes import collect_trace_refs

    verdict = {"reason_code": "round_limit", "source": "round_limit", "degraded": True, "candidate_sha256": "c1"}
    request = {"form": "native", "status": "refused", "tool_call_count": 1, "reason": "completion_argument"}
    refs = collect_trace_refs({}, {"forced_finalization": verdict, "forced_completion_request": request})
    assert refs["forced_finalization"] == verdict and refs["forced_completion_request"] == request
    verdict["source"] = "mutated after collection"
    assert refs["forced_finalization"]["source"] == "round_limit"  # a copy, not the live trace object
    ordinary = collect_trace_refs({}, {"tool_calls": [], "forced_finalization": "not a verdict"})
    assert "forced_finalization" not in ordinary and "forced_completion_request" not in ordinary


def test_round_limit_projects_deferred_child_before_forced_return(tmp_path, monkeypatch):
    _write_deferred_child(tmp_path)
    loop, _registry, limit_ctx, _trace = _forced_test_context(tmp_path)
    monkeypatch.setattr(
        loop,
        "call_llm_with_retry",
        lambda *_args, **_kwargs: (
            {"role": "assistant", "content": "Best answer before the round limit."},
            0.0,
        ),
    )

    text, usage, returned_trace = loop._handle_round_limit(limit_ctx)

    _assert_forced_deferred_outcome(
        text, usage, returned_trace, "round_limit",
    )


def test_post_round_finalize_control_binds_its_grace_deadline(tmp_path, monkeypatch):
    """A finalize control drained after an answer uses the mailbox grace deadline.

    The post-round drain reaches the same forced rail as the early-round path;
    it must not fall back to the task's raw transport deadline.
    """
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    registry._ctx.owner_message_admission_lock = threading.RLock()
    registry._ctx.owner_message_admission_agent = SimpleNamespace(
        _accepting_owner_messages=False,
        _busy=True,
        _current_task_id="parent1",
    )
    grace_deadline = time.time() + 42.0
    monkeypatch.setattr(loop, "_resolve_delivery_control", lambda content, *_args: ("fresh", content))
    monkeypatch.setattr(loop, "_enforce_plan_gate", lambda *_args: False)
    monkeypatch.setattr(loop, "_compute_subagent_handoff", lambda *_args: None)
    monkeypatch.setattr(loop, "_maybe_inject_finalization_nudges", lambda *_args: False)
    monkeypatch.setattr(loop, "_finalize_task_services", lambda *_args: False)
    monkeypatch.setattr("ouroboros.tools.review_result.result_review_at_delivery", lambda *_args: False)
    monkeypatch.setattr(
        loop,
        "_drain_incoming_messages",
        lambda *_args, **_kwargs: {
            "finalize_now": "deadline",
            "finalize_deadline_ts": grace_deadline,
        },
    )
    observed = {}

    def _capture_forced(ctx, reason):
        observed["deadline_ts"] = ctx.deadline_ts
        observed["reason"] = reason
        return "forced", {}, {}

    monkeypatch.setattr(loop, "_handle_forced_finalization", _capture_forced)
    result = loop._no_tool_final_answer(
        "answer",
        limit_ctx,
        trace,
        registry,
        queue.Queue(),
        set(),
        lambda _msg: None,
    )

    assert result[:2] == ("forced", {})
    assert observed == {"deadline_ts": grace_deadline, "reason": "deadline"}


def test_budget_exhaustion_projects_deferred_child_before_forced_return(
    tmp_path, monkeypatch,
):
    import ouroboros.usage_accounting as accounting

    _write_deferred_child(tmp_path)
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    loop._replace_delivery_candidate(
        registry,
        limit_ctx,
        trace,
        "Best answer retained before the budget rail.",
        control="candidate",
    )
    monkeypatch.setattr(
        accounting,
        "usage_breakdown",
        lambda *_args, **_kwargs: {"physical_calls": 1, "integrity_degraded": False},
    )
    exit_ctx = loop._LoopExitContext(
        tools=registry,
        drive_root=tmp_path,
        task_id="parent1",
        event_queue=None,
        drive_logs=tmp_path / "logs",
        accumulated_usage=limit_ctx.accumulated_usage,
        llm_trace=trace,
    )

    text, usage, returned_trace = loop._handle_budget_exceeded(
        accounting.BudgetExceeded(
            "root budget closed", limit_scope="root", root_task_id="parent1",
        ),
        exit_ctx,
        limit_ctx=limit_ctx,
    )

    _assert_forced_deferred_outcome(
        text, usage, returned_trace, "budget_exhausted",
    )


def test_an_open_plan_round_rail_preserves_useful_candidate(tmp_path, monkeypatch):
    from tests.test_plan_gate import _plan, _participant, OBJECTION, SEAT

    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    _plan(tmp_path, "parent1", participants=[_participant(SEAT, reply=OBJECTION)])
    loop._replace_delivery_candidate(
        registry,
        limit_ctx,
        trace,
        "Useful verified work completed before the rail.",
        control="candidate",
    )
    monkeypatch.setattr(
        loop,
        "call_llm_with_retry",
        lambda *_args, **_kwargs: ({"role": "assistant", "content": ""}, 0.0),
    )

    text, usage, _returned_trace = loop._handle_round_limit(limit_ctx)

    assert text.startswith("Useful verified work completed before the rail.")
    # A real counted objection stays open even when the task-wide rail forces
    # best-effort delivery. It is disclosed without erasing the useful candidate.
    assert "Plan review is open" in usage["terminal_host_notice"] and "Blocking" not in usage["terminal_host_notice"]
    assert "`round_limit`" in usage["terminal_host_notice"]
    assert usage["reason_code"] == "round_limit"


def test_forced_managed_swarm_runs_the_ordinary_final_model_call(tmp_path, monkeypatch):
    loop, registry, limit_ctx, _trace = _forced_test_context(tmp_path)
    registry._ctx.task_metadata.update({"subagents_mode": "swarm", "force_plan": True, "force_plan_source": "swarm"})
    calls = []
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_args, **_kwargs: calls.append("forced") or (
            {"role": "assistant", "content": "Verified work before the limit."}, 0.0),
    )
    text, usage, _returned_trace = loop._handle_round_limit(limit_ctx)
    assert calls == ["forced"]
    assert text == "Verified work before the limit."
    assert usage["reason_code"] == "round_limit"
    assert not usage.get("terminal_plan_review_open")
    assert "Plan review is open" not in usage.get("terminal_host_notice", "")


def test_presence_handoff_does_not_replace_ordinary_forced_finalization(tmp_path, monkeypatch):
    loop, registry, limit_ctx, _trace = _forced_test_context(tmp_path)
    registry._ctx.task_metadata["presence"] = {"binding_id": "presence-binding"}
    registry._ctx._swarm_handoff_attempt = {
        "task_id": "presence-work", "routing_token": "route-token", "status": "queued", "reason": "",
    }
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_args, **_kwargs: (
        {"role": "assistant", "content": "Current verified Presence work."}, 0.0))
    text, usage, _returned_trace = loop._handle_round_limit(limit_ctx)
    assert text == "Current verified Presence work."
    assert registry._ctx._swarm_handoff_attempt["task_id"] == "presence-work"
    assert usage["reason_code"] == "round_limit"


def test_physical_budget_exit_discloses_stale_candidate_after_service_teardown(
    tmp_path, monkeypatch,
):
    import hashlib

    import ouroboros.usage_accounting as accounting
    from ouroboros.tools import services as services_mod

    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    old = loop._replace_delivery_candidate(
        registry,
        limit_ctx,
        trace,
        "Answer completed before service teardown.",
        control="replace",
    )
    old.acceptance_binding = {
        "candidate_sha256": old.content_sha256,
        "evidence_revision": old.evidence_revision,
        "acceptance_status": "pass",
        "authoritative": True,
        "panel_id": "panel-old",
        "binding_hash": "binding-old",
    }
    loop._publish_delivery_candidate(registry, old, trace)

    monkeypatch.setattr(
        accounting,
        "usage_breakdown",
        lambda *_args, **_kwargs: {"physical_calls": 1, "integrity_degraded": False},
    )
    monkeypatch.setattr(
        services_mod,
        "stop_task_services",
        lambda _ctx: [{
            "service_id": "preview",
            "name": "preview",
            "lifecycle": "stopped",
            "artifact_output_failed": True,
            "artifact_outputs": "report.html is missing",
        }],
    )
    exit_ctx = loop._LoopExitContext(
        tools=registry,
        drive_root=tmp_path,
        task_id="parent1",
        event_queue=None,
        drive_logs=tmp_path / "logs",
        accumulated_usage=limit_ctx.accumulated_usage,
        llm_trace=trace,
    )

    text, usage, returned_trace = loop._handle_budget_exceeded(
        accounting.BudgetExceeded(
            "root budget closed", limit_scope="root", root_task_id="parent1",
        ),
        exit_ctx,
        limit_ctx=limit_ctx,
    )

    candidate = registry._ctx._delivery_candidate
    assert text == candidate.full_text
    assert text.startswith(old.full_text)
    assert "may be out of date" in usage["terminal_host_notice"]
    assert "Ask for an updated answer" in usage["terminal_host_notice"]
    assert candidate is not old
    assert candidate.content_sha256 == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert candidate.revision > old.revision
    assert candidate.evidence_revision == old.evidence_revision
    assert candidate.acceptance_binding["acceptance_status"] == "unaccepted"
    assert candidate.acceptance_binding["authoritative"] is False
    assert candidate.acceptance_binding["stale_evidence"] is True
    assert returned_trace["delivery_candidate"]["evidence_current"] is False
    forced = returned_trace["forced_finalization"]
    assert forced["source"] == (
        "budget_stale_candidate_preserved_stale_evidence_resume_required"
    )
    assert forced["evidence_current"] is False
    assert forced["evidence_revision"] == old.evidence_revision
    assert forced["current_evidence_revision"] > old.evidence_revision
    assert returned_trace["verification_events"][0]["kind"] == "services_stopped"
    assert "SERVICE_FINALIZATION_EVIDENCE" in str(limit_ctx.messages)
    assert usage["_best_effort_extracted"] is True
    assert usage["reason_code"] == "budget_exhausted"


def test_budget_dispatch_rail_keeps_candidate_beside_undispositioned_child_notice(
    tmp_path, monkeypatch,
):
    import hashlib

    import ouroboros.usage_accounting as accounting

    _write_child(tmp_path, status="running")
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    original = loop._replace_delivery_candidate(
        registry,
        limit_ctx,
        trace,
        "Complete answer retained before the budget rail.",
        control="replace",
    )
    _bind_host_pass(loop, registry, trace, original)
    monkeypatch.setattr(
        accounting,
        "usage_breakdown",
        lambda *_args, **_kwargs: {"physical_calls": 1, "integrity_degraded": False},
    )
    exit_ctx = loop._LoopExitContext(
        tools=registry,
        drive_root=tmp_path,
        task_id="parent1",
        event_queue=None,
        drive_logs=tmp_path / "logs",
        accumulated_usage=limit_ctx.accumulated_usage,
        llm_trace=trace,
    )

    text, usage, returned_trace = loop._handle_budget_exceeded(
        accounting.BudgetExceeded(
            "root budget closed", limit_scope="root", root_task_id="parent1",
        ),
        exit_ctx,
        limit_ctx=limit_ctx,
    )

    candidate = registry._ctx._delivery_candidate
    assert text == candidate.full_text
    assert text.startswith(original.full_text)
    assert "child1 [running]" in usage["terminal_host_notice"]
    assert candidate.content_sha256 == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert candidate is original
    assert candidate.acceptance_binding["acceptance_status"] == "pass"
    assert candidate.acceptance_binding["authoritative"] is True
    assert returned_trace["forced_finalization"]["source"] == "budget_preserve"
    assert usage["reason_code"] == "budget_exhausted"


def test_budget_latch_preserves_stale_candidate_with_resume_disclosure(
    tmp_path, monkeypatch,
):
    import hashlib

    import ouroboros.usage_accounting as accounting

    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    answer = "Latched complete answer after verified work."
    old = loop._replace_delivery_candidate(
        registry,
        limit_ctx,
        trace,
        answer,
        control="replace",
    )
    old.acceptance_binding = {
        "candidate_sha256": old.content_sha256,
        "evidence_revision": old.evidence_revision,
        "acceptance_status": "pass",
        "authoritative": True,
        "panel_id": "panel-old",
        "binding_hash": "binding-old",
    }
    loop._publish_delivery_candidate(registry, old, trace)
    loop._latch_final_answer_marker(trace, f"FINAL ANSWER: {answer}")

    # Unprocessed owner input prevents final acceptance, but does not itself
    # change the semantic criteria. Preserve the answer and evidence provenance
    # with a loud resume disclosure until Main processes the new source.
    registry._ctx._owner_directives = [{"content": "Late answer constraint"}]
    monkeypatch.setattr(
        accounting,
        "usage_breakdown",
        lambda *_args, **_kwargs: {"physical_calls": 1, "integrity_degraded": False},
    )
    exit_ctx = loop._LoopExitContext(
        tools=registry,
        drive_root=tmp_path,
        task_id="parent1",
        event_queue=None,
        drive_logs=tmp_path / "logs",
        accumulated_usage=limit_ctx.accumulated_usage,
        llm_trace=trace,
    )

    text, usage, returned_trace = loop._handle_budget_exceeded(
        accounting.BudgetExceeded(
            "root budget closed",
            limit_scope="root",
            root_task_id="parent1",
        ),
        exit_ctx,
        limit_ctx=limit_ctx,
    )

    rebound = registry._ctx._delivery_candidate
    assert text.startswith(answer)
    assert "may be out of date" in usage["terminal_host_notice"]
    assert "was not checked again" in usage["terminal_host_notice"]
    assert rebound is not old
    assert rebound.content_sha256 == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert rebound.revision > old.revision
    assert rebound.evidence_revision == old.evidence_revision
    assert rebound.degraded is True
    assert rebound.degraded_reason == "budget_exhausted"
    assert rebound.finalization_control == "forced_stale_preserve:budget_exhausted"
    assert rebound.acceptance_binding["acceptance_status"] == "unaccepted"
    assert rebound.acceptance_binding["authoritative"] is False
    assert rebound.acceptance_binding["stale_evidence"] is True
    assert returned_trace["delivery_candidate"]["evidence_current"] is True
    forced = returned_trace["forced_finalization"]
    assert forced["source"] == (
        "budget_latched_fallback_stale_evidence_resume_required"
    )
    assert forced["evidence_current"] is False  # Preserved stale bytes are not current evidence.
    assert forced["evidence_revision"] == old.evidence_revision
    assert forced["current_evidence_revision"] == old.evidence_revision
    assert usage["_best_effort_extracted"] is True
    assert trace["tool_calls"] == []


def test_provider_unavailable_preserves_stale_candidate_with_resume_disclosure(
    tmp_path, monkeypatch,
):
    import hashlib

    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    answer = "Complete answer preserved through provider failure."
    old = loop._replace_delivery_candidate(
        registry,
        limit_ctx,
        trace,
        answer,
        control="replace",
    )
    old.acceptance_binding = {
        "candidate_sha256": old.content_sha256,
        "evidence_revision": old.evidence_revision,
        "acceptance_status": "pass",
        "authoritative": True,
        "panel_id": "panel-old",
        "binding_hash": "binding-old",
    }
    loop._publish_delivery_candidate(registry, old, trace)
    # Source acknowledgement and semantic evidence have separate generations.
    # Provider failure cannot acknowledge this source or infer new criteria.
    registry._ctx._owner_directives = [{"content": "Late answer constraint"}]

    forced_calls = 0

    def empty_forced_call(*_args, **_kwargs):
        nonlocal forced_calls
        forced_calls += 1
        return None, 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", empty_forced_call)

    text, usage, returned_trace = loop._handle_provider_unavailable(limit_ctx)

    rebound = registry._ctx._delivery_candidate
    assert forced_calls == 1
    assert text.startswith(answer)
    assert "may be out of date" in usage["terminal_host_notice"]
    assert "Ask for an updated answer" in usage["terminal_host_notice"]
    assert rebound is not old
    assert rebound.content_sha256 == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert rebound.revision > old.revision
    assert rebound.evidence_revision == old.evidence_revision
    assert rebound.degraded is True
    assert rebound.degraded_reason == "provider_unavailable"
    assert rebound.finalization_control == "forced_stale_preserve:provider_unavailable"
    assert rebound.acceptance_binding["acceptance_status"] == "unaccepted"
    assert rebound.acceptance_binding["authoritative"] is False
    assert rebound.acceptance_binding["stale_evidence"] is True
    assert returned_trace["delivery_candidate"]["evidence_current"] is True
    forced = returned_trace["forced_finalization"]
    assert forced["source"] == "host_fallback_stale_evidence_resume_required"
    assert forced["evidence_current"] is False  # Preserved stale bytes are not current evidence.
    assert forced["evidence_revision"] == old.evidence_revision
    assert forced["current_evidence_revision"] == old.evidence_revision
    assert usage["_best_effort_extracted"] is True
    assert usage["terminal_origin"] == "host_salvage"
    assert trace["tool_calls"] == []


def test_provider_unavailable_keeps_current_model_candidate_byte_exact(
    tmp_path, monkeypatch,
):
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    answer = "Complete current model answer."
    loop._replace_delivery_candidate(registry, limit_ctx, trace, answer, control="replace")
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: (None, 0.0))
    monkeypatch.setattr(loop, "_plan_gate_disclosure", lambda *_a, **_k: "\nHOST FACT")

    text, usage, returned_trace = loop._handle_provider_unavailable(limit_ctx)

    assert text == answer
    assert usage["terminal_origin"] == "model_final"
    assert usage["terminal_plan_review_open"] is True
    assert "HOST FACT" not in text
    assert returned_trace["forced_finalization"]["source"] == "retained_candidate"


def test_provider_unavailable_strips_host_suffix_already_on_retained_candidate(
    tmp_path, monkeypatch,
):
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    loop._replace_delivery_candidate(
        registry, limit_ctx, trace, "Model answer.\nHOST FACT",
        control="host_suffix", model_text="Model answer.",
    )
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: (None, 0.0))

    text, usage, returned_trace = loop._handle_provider_unavailable(limit_ctx)

    assert text == "Model answer."
    assert usage["terminal_origin"] == "model_final"
    assert registry._ctx._delivery_candidate.full_text == text
    assert returned_trace["forced_finalization"]["candidate_sha256"] == hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def test_provider_unavailable_forced_model_answer_excludes_host_suffix(
    tmp_path, monkeypatch,
):
    loop, _registry, limit_ctx, _trace = _forced_test_context(tmp_path)
    monkeypatch.setattr(
        loop,
        "call_llm_with_retry",
        lambda *_a, **_k: ({"content": "Fresh forced model answer."}, 0.0),
    )
    monkeypatch.setattr(loop, "_plan_gate_disclosure", lambda *_a, **_k: "\nHOST FACT")

    text, usage, returned_trace = loop._handle_provider_unavailable(limit_ctx)

    assert text == "Fresh forced model answer."
    assert usage["terminal_origin"] == "model_final"
    assert usage["terminal_plan_review_open"] is True
    assert returned_trace["forced_finalization"]["source"] == "model"


def test_provider_unavailable_classifies_forced_response_shape(tmp_path):
    missing = object()
    cases = (
        ("stop", "stop", [], "model_final"),
        ("end-turn", "end_turn", [], "model_final"),
        ("refusal", "refusal", [], "model_final"),
        ("absent", missing, [], "model_final"),
        ("null", None, [], "host_salvage"),
        ("length", "length", [], "host_salvage"),
        ("max-tokens", "max_tokens", [], "host_salvage"),
        ("context", "context_length_exceeded", [], "host_salvage"),
        ("function-call", "function_call", [], "host_salvage"),
        (
            "tool-call",
            "stop",
            [{"id": "call-1", "type": "function", "function": {"name": "noop", "arguments": "{}"}}],
            "host_salvage",
        ),
    )

    for label, finish_reason, tool_calls, expected_origin in cases:
        root = tmp_path / label
        (root / "logs").mkdir(parents=True)
        loop, _registry, limit_ctx, _trace = _forced_test_context(root)
        expected_text = f"forced response {label}"

        class ForcedResponseLLM:
            def chat(self, **_kwargs):
                response_usage = {"provider": "fake", "resolved_model": "fake/model"}
                if finish_reason is not missing:
                    response_usage["response_finish_reason"] = finish_reason
                return {
                    "content": expected_text,
                    "tool_calls": tool_calls,
                }, response_usage

        limit_ctx.llm = ForcedResponseLLM()
        text, usage, returned_trace = loop._handle_provider_unavailable(limit_ctx)

        assert text == expected_text, label
        assert usage["terminal_origin"] == expected_origin, label
        expected_source = (
            "model" if expected_origin == "model_final" else "forced_model_incomplete"
        )
        assert returned_trace["forced_finalization"]["source"] == expected_source, label


def test_provider_unavailable_prefers_current_candidate_over_incomplete_forced_response(
    tmp_path,
):
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    answer = "Complete current model answer."
    loop._replace_delivery_candidate(registry, limit_ctx, trace, answer, control="replace")

    class LengthStoppedLLM:
        def chat(self, **_kwargs):
            return (
                {"content": "partial replacement"},
                {
                    "provider": "fake",
                    "resolved_model": "fake/model",
                    "response_finish_reason": "length",
                },
            )

    limit_ctx.llm = LengthStoppedLLM()
    text, usage, returned_trace = loop._handle_provider_unavailable(limit_ctx)

    assert text == answer
    assert usage["terminal_origin"] == "model_final"
    assert returned_trace["forced_finalization"]["source"] == "retained_candidate"


def test_provider_unavailable_without_model_answer_stamps_host_notice(
    tmp_path, monkeypatch,
):
    """Nothing salvaged: the text is the host's own notice, so it is ``host_notice``
    (its words are the row), never a ``host_salvage`` "preserved output" receipt."""
    loop, _registry, limit_ctx, _trace = _forced_test_context(tmp_path)
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: (None, 0.0))

    text, usage, _returned_trace = loop._handle_provider_unavailable(limit_ctx)

    assert "The model request ended without a usable response." in text
    assert usage["terminal_origin"] == "host_notice"
    assert text == usage["terminal_provider_notice"]


def test_deadline_exhausted_forced_finalization_keeps_local_reason(tmp_path, monkeypatch):
    import time
    from ouroboros.outcomes import derive_loop_outcome

    loop, _registry, limit_ctx, _trace = _forced_test_context(
        tmp_path, usage={"_last_llm_error_kind": "deadline_exhausted"},
    )
    limit_ctx.deadline_ts = time.time() + 30
    monkeypatch.setattr(
        loop,
        "call_llm_with_retry",
        lambda *_args, **_kwargs: (
            {"role": "assistant", "content": "Best answer before deadline."},
            0.0,
        ),
    )

    text, usage, returned_trace = loop._handle_provider_unavailable(
        limit_ctx, error_kind="deadline_exhausted",
    )

    assert text == "Best answer before deadline."
    assert usage["reason_code"] == "deadline_local"
    assert usage["execution_status"] == "failed"
    assert usage["_best_effort_extracted"] is True
    assert returned_trace["forced_finalization"]["reason_code"] == "deadline_local"
    outcome = derive_loop_outcome(text, usage, returned_trace)
    assert outcome["outcome_axes"]["execution"]["status"] == "best_effort"
    assert outcome["outcome_axes"]["execution"]["reason_code"] == "deadline_local"


def test_normal_host_notice_stays_outside_candidate_and_review_subject(tmp_path, monkeypatch):
    import hashlib

    _write_child(tmp_path)
    _write_confirmed_disposition(
        tmp_path,
        disposition="deferred",
        rationale="defer until the next run",
    )
    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    captured = {}

    monkeypatch.setattr(loop, "_compute_subagent_handoff", lambda *_a, **_k: None)
    monkeypatch.setattr(loop, "_maybe_inject_finalization_nudges", lambda *_a, **_k: False)

    def capture_review(_ctx, content, _llm_trace, _hold):
        captured["content"] = content
        return False

    monkeypatch.setattr("ouroboros.tools.review_result.result_review_at_delivery", capture_review)
    result = loop._no_tool_final_answer(
        "Base complete answer.",
        ctx,
        trace,
        registry,
        queue.Queue(),
        set(),
        lambda _text: None,
    )

    assert result is not None
    text, usage, returned_trace = result
    assert text == captured["content"]
    assert text == "Base complete answer."
    assert usage["terminal_host_notice"].count("DEFERRED CHILD RESULTS") == 1
    assert returned_trace["delivery_candidate"]["content_sha256"] == hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()
    assert registry._ctx._delivery_candidate.full_text == text
    assert registry._ctx._delivery_candidate.model_text == "Base complete answer."


def test_forced_retained_candidate_notice_preserves_unchanged_revision(
    tmp_path, monkeypatch,
):
    import hashlib

    _write_child(tmp_path, status="running")
    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    original = loop._replace_delivery_candidate(
        registry, ctx, trace, "Retained complete answer.", control="candidate",
    )
    _bind_host_pass(loop, registry, trace, original)
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: (None, 0.0))

    text, usage, returned_trace = loop._forced_final_answer(
        ctx,
        prompt="finalize",
        fallback_text="host fallback",
        reason_code="round_limit",
    )

    candidate = registry._ctx._delivery_candidate
    assert text == candidate.full_text
    assert "NOTE: finalized" in usage["terminal_host_notice"]
    assert candidate is original
    assert candidate.content_sha256 == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert candidate.acceptance_binding["acceptance_status"] == "pass"
    assert candidate.acceptance_binding["authoritative"] is True
    assert returned_trace["delivery_candidate"]["content_sha256"] == candidate.content_sha256


def test_forced_accepting_exit_carries_the_reply_target(tmp_path, monkeypatch):
    """A deadline/budget wrap-up that accepted finish_task(about_work=…) keeps the addressee in
    usage exactly as the ordinary exit does (loop_delivery's _completion_selected transfer), and the
    terminal send event then addresses that work — never a fresher id. The work it names is one this
    turn itself started or told, landed or not."""
    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    tool_ctx = registry._ctx
    # An owner turn that started this work (is_direct_chat + owner ingress).
    tool_ctx.is_direct_chat = True
    tool_ctx.task_metadata = {**tool_ctx.task_metadata, "origin_suppressed": True}
    tool_ctx.unconfirmed_routing_acts = [
        {"action": "promote_chat_to_task", "target": "work-started", "about_work": "work-started"}]

    answer = "Wrap-up: the first probe is green; the second one is still unread."
    request = {"action": "finish", "answer": answer, "about_work": "work-started"}
    monkeypatch.setattr(loop, "call_llm_with_retry",
                        lambda *_a, **_k: ({"role": "assistant", "content": json.dumps(request)}, 0.0))

    text, usage, returned_trace = loop._forced_final_answer(
        ctx, prompt="finalize", fallback_text="host fallback", reason_code="deadline_local")

    assert text == answer
    assert returned_trace["forced_completion_request"]["status"] == "selected"
    assert usage.get("about_work_task_id") == "work-started"
    # The terminal projection addresses that work (the ordinary rail's same consumer).
    from ouroboros.task_finalization import TERMINAL_ORIGIN_MODEL_FINAL, prepare_terminal_send_event

    event = prepare_terminal_send_event(
        tmp_path, {"id": "parent1", "chat_id": 1, "_is_direct_chat": True}, text,
        {**usage, "terminal_origin": TERMINAL_ORIGIN_MODEL_FINAL},
        {"type": "send_message", "chat_id": 1, "task_id": "parent1", "text": text},
        presence=False, custody_audit={})
    assert event["progress_meta"]["about_work_task_id"] == "work-started"


def test_forced_finalization_stops_services_before_model_and_binds_evidence(
    tmp_path, monkeypatch,
):
    from ouroboros.tools import services as services_mod

    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    order = []

    def stop_services(_ctx):
        order.append("services")
        return [{
            "service_id": "preview",
            "name": "preview",
            "lifecycle": "stopped",
            "artifact_output_failed": True,
            "artifact_outputs": "report.html is missing: " + ("x" * 9000),
        }]

    captured = []

    def forced_model(_llm, messages, *_args, **_kwargs):
        order.append("model")
        captured.append(str(messages))
        return {"role": "assistant", "content": "Answer disclosing the missing report."}, 0.0

    monkeypatch.setattr(services_mod, "stop_task_services", stop_services)
    monkeypatch.setattr(loop, "call_llm_with_retry", forced_model)

    text, _usage, returned_trace = loop._forced_final_answer(
        ctx,
        prompt="finalize",
        fallback_text="fallback",
        reason_code="deadline_local",
    )

    assert order == ["services", "model"]
    assert "SERVICE_FINALIZATION_EVIDENCE" in captured[0]
    assert "artifact_output_failed" in captured[0]
    assert "report.html is missing: " + ("x" * 9000) in captured[0]
    assert text == "Answer disclosing the missing report."
    assert returned_trace["forced_finalization"]["source"] == "model"
    assert text == registry._ctx._delivery_candidate.full_text
    assert returned_trace["verification_events"][0]["kind"] == "services_stopped"
    assert len(returned_trace["verification_events"][0]["services"][0]["artifact_outputs"]) > 8000
    assert returned_trace["delivery_candidate"]["evidence_current"] is True


def test_forced_model_call_rebinds_latest_child_result_and_suffix(tmp_path, monkeypatch):
    import hashlib

    from ouroboros.task_results import write_task_result
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.tools import services as services_mod
    from ouroboros.tools.join_ledger import _child_result_sha256

    _write_child(tmp_path, status="running")
    initial_child = load_effective_task_result(tmp_path, "child1")
    initial_hash = _child_result_sha256(initial_child)
    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    calls = 0

    def forced_model(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        write_task_result(
            tmp_path,
            "child1",
            "completed",
            parent_task_id="parent1",
            root_task_id="parent1",
            delegation_role="subagent",
            result="latest child result produced during forced synthesis",
            trace_summary="latest trace",
            artifact_status="ready",
            artifacts=[{
                "kind": "report",
                "name": "latest.md",
                "sha256": "b" * 64,
            }],
        )
        return {"role": "assistant", "content": "Forced answer draft."}, 0.0

    monkeypatch.setattr(services_mod, "stop_task_services", lambda _ctx: [])
    monkeypatch.setattr(loop, "call_llm_with_retry", forced_model)

    text, _usage, returned_trace = loop._forced_final_answer(
        ctx,
        prompt="finalize",
        fallback_text="fallback",
        reason_code="round_limit",
    )

    latest_child = load_effective_task_result(tmp_path, "child1")
    latest_hash = _child_result_sha256(latest_child)
    candidate = registry._ctx._delivery_candidate
    evidence_revision, evidence_fingerprint = loop._delivery_evidence_state(
        registry, ctx, trace,
    )
    assert calls == 1
    assert latest_hash != initial_hash
    assert "child1 [completed]" in ctx.accumulated_usage["terminal_host_notice"]
    assert "child1 [running]" not in ctx.accumulated_usage["terminal_host_notice"]
    assert text == candidate.full_text
    assert candidate.content_sha256 == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert candidate.evidence_revision == evidence_revision
    assert candidate.evidence_fingerprint == evidence_fingerprint
    assert loop._current_delivery_candidate(ctx, trace) is candidate
    assert returned_trace["delivery_candidate"]["content_sha256"] == candidate.content_sha256


@pytest.mark.parametrize("arm", ["wrap-up", "admitted wrap-up", "owed resume send"])
def test_a_resumed_works_note_reaches_its_forced_final_as_input(tmp_path, monkeypatch, arm):
    """ARCHITECTURE §10 invariant 33 on the forced rail: a work saved while notes returned as turns of mine resumes,
    and its first send is a forced final (the owner's wrap-up, a deadline inside the finalization reserve, a budget
    soft-land), which never passes a round's head (``context_renewal.notes_as_input`` there:
    ``tests/test_main_authored_context.py``). The note goes to that send as the host's input, role alone changed; an
    admitted wrap-up priced on the view that still held it as my turn is built anew from the view it sends
    (``task_pacing.prepared_wrapup_candidate``, as a soft landing builds it). The row and the checkpoint the work saved
    stay as saved, and a rail that sends nothing (a Resume's owed send: no recap) leaves its view as it found it."""
    from ouroboros import task_pacing
    from ouroboros.transport_custody import LEGACY_RESUME_SEND_KEY
    from tests._working_notes import _note, _undated

    loop, registry, ctx, _trace = _forced_test_context(tmp_path)
    saved = tmp_path / "saved"
    legacy = _undated(_note(saved, "The sample holds; nothing else is open."))
    as_saved, stored = copy.deepcopy(legacy), {path: path.read_bytes() for path in saved.rglob("*") if path.is_file()}
    ctx.messages.append(legacy)
    registry._ctx.messages = ctx.messages
    sent, built = [], []

    def forced_model(_llm, messages, *_args, initial_messages=None, **_kwargs):
        sent.append(copy.deepcopy(messages if initial_messages is None else initial_messages))
        return {"role": "assistant", "content": "The sample holds."}, 0.0

    def prepared(_ctx, messages, **_kwargs):  # the admitted copy is the view it is built from
        built.append(copy.deepcopy(messages))
        return SimpleNamespace(model=ctx.active_model, provider="fixture"), copy.deepcopy(messages)

    monkeypatch.setattr(loop, "call_llm_with_retry", forced_model)
    monkeypatch.setattr(task_pacing, "prepared_wrapup_candidate", prepared)
    options = dict(prompt="[OWNER_STOP] Summarize and stop now.", fallback_text="fallback",
                   reason_code="owner_requested_finalization", single_semantic_turn=True)
    if arm == "admitted wrap-up":
        prospective = [dict(row) for row in ctx.messages]
        loop._append_or_merge_user_message(prospective, "[BUDGET LIMIT] Budget exhausted.")
        request, priced = task_pacing.prepared_wrapup_candidate(ctx, prospective, allow_server_web_search=False)
        options = dict(prompt="[BUDGET LIMIT] Budget exhausted.", fallback_text="fallback", reason_code="budget_exhausted",
                       _prompt_prepared=True, _initial_messages=priced, _admitted_request=request)
    elif arm == "owed resume send":
        ctx.accumulated_usage[LEGACY_RESUME_SEND_KEY] = {"round_idx": ctx.round_idx}
    loop._forced_final_answer(ctx, **options)

    assert legacy == as_saved and stored == {path: path.read_bytes() for path in saved.rglob("*") if path.is_file()}
    if arm == "owed resume send":
        assert not sent and legacy in ctx.messages
        return
    [request] = sent
    [note] = [row for row in request if isinstance(row.get("content"), list) and row["content"]
              and isinstance(row["content"][0], dict) and "_context_capsule" in row["content"][0]]
    assert note["role"] == "user" and note["content"] == as_saved["content"]  # the same block, byte for byte
    # priced first on the view that held the note as my turn, then built anew from the view that sends it
    assert [note in rows for rows in built] == ([False, True] if arm == "admitted wrap-up" else [])


def test_production_budget_wrapup_routes_through_delivery_candidate(tmp_path, monkeypatch):
    import hashlib

    from ouroboros import task_pacing

    loop, registry, ctx, trace = _forced_test_context(
        tmp_path, usage={"cost": 5.0},
    )
    monkeypatch.setattr(
        loop,
        "call_llm_with_retry",
        lambda *_a, **_k: ({"role": "assistant", "content": "Budget-bound answer."}, 0.0),
    )

    result = loop._check_budget_limits(
        ctx,
        budget_remaining_usd=8.0,
        cost_ceiling=task_pacing.CostCeiling(
            state=task_pacing.COST_CEILING_ACTIVE, ceiling_usd=4.0,
        ),
    )

    assert result is not None
    text, usage, returned_trace = result
    assert text == registry._ctx._delivery_candidate.full_text
    assert returned_trace["delivery_candidate"]["content_sha256"] == hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()
    assert usage["reason_code"] == "budget_exhausted"


def test_production_budget_wrapup_propagates_budget_exceeded(tmp_path, monkeypatch):
    import pytest

    import ouroboros.usage_accounting as accounting
    from ouroboros import task_pacing

    loop, registry, ctx, trace = _forced_test_context(
        tmp_path, usage={"cost": 5.0},
    )
    # The paid wrap-up at a reached ceiling is an explicit experiment profile's authored rail.
    registry._ctx.task_contract = {**registry._ctx.task_contract, "budget_profile": {"cost_hard_stop_pct": 50}}

    def reject_dispatch(*_args, **_kwargs):
        raise accounting.BudgetExceeded(
            "root budget closed", limit_scope="root", root_task_id="parent1",
        )

    monkeypatch.setattr(loop, "call_llm_with_retry", reject_dispatch)
    with pytest.raises(accounting.BudgetExceeded):
        loop._check_budget_limits(
            ctx,
            budget_remaining_usd=8.0,
            cost_ceiling=task_pacing.CostCeiling(
                state=task_pacing.COST_CEILING_ACTIVE, ceiling_usd=4.0,
            ),
        )


def test_wrapup_is_forced_while_real_ledger_admission_still_fits(tmp_path, monkeypatch):
    """The post-round rail reserves the last affordable send before another
    ordinary round could consume it; the forced call crosses real admission."""
    from ouroboros import task_pacing
    import ouroboros.usage_accounting as accounting

    loop, registry, ctx, _trace = _forced_test_context(
        tmp_path, usage={"cost": 1.0, "_context_prompt_estimate": 1000},
    )
    # The last-fit rail is an explicit experiment profile's authored rail (#1128).
    registry._ctx.task_contract = {**registry._ctx.task_contract, "budget_profile": {"cost_hard_stop_pct": 50}}
    scope = accounting.UsageScope(
        drive_root=tmp_path, task_id="parent1", root_task_id="parent1",
        global_limit_usd=1000.0, root_limit_usd=100.0,
    )
    with accounting.usage_scope(scope):
        prior = accounting.reserve_attempt(accounting.AttemptRequest(
            model="test-model", provider="openrouter", reservation_usd=96.5,
        ))
        accounting.mark_dispatched(prior)
        accounting.settle_attempt(prior, {}, cost_usd=96.5, cost_final=True)

        monkeypatch.setattr(accounting, "_reservation_cost", lambda _request: 2.0)
        admitted = []

        def forced_model(*_args, **_kwargs):
            reservation = accounting.reserve_attempt(accounting.AttemptRequest(
                model="test-model", provider="openrouter", reservation_usd=2.0,
            ))
            accounting.mark_dispatched(reservation)
            accounting.settle_attempt(reservation, {}, cost_usd=2.0, cost_final=True)
            admitted.append(reservation.attempt_id)
            return {"role": "assistant", "content": "Affordable final answer."}, 0.0

        monkeypatch.setattr(loop, "call_llm_with_retry", forced_model)
        result = loop._check_budget_limits(
            ctx, budget_remaining_usd=900.0,
            cost_ceiling=task_pacing.resolve_cost_ceiling(
                900.0, {"cost_hard_stop_pct": 50}, root_cap_usd=100.0,
            ),
        )

    assert result is not None and result[0].startswith("Affordable final answer.")
    assert len(admitted) == 1
    assert accounting.usage_projection(tmp_path, root_task_id="parent1")["accounted_usd"] == 98.5


class _AdmissionLock:
    """Not recursive, as the agent's own: a second take by its holder fails here instead of hanging."""

    held = False

    def acquire(self):
        assert not self.held, "the admission lock was taken again by its holder"
        self.held = True

    def release(self):
        self.held = False

    __enter__ = acquire

    def __exit__(self, *_exc):
        self.release()


@pytest.mark.parametrize("sealed", [False, True], ids=["unsealed", "sealed"])
def test_forced_owner_arrival_gets_one_complete_refresh(tmp_path, monkeypatch, sealed):
    """Words that land during the forced call make its draft stale and buy one refresh. When an earlier author stop
    left the root sealed, the real release runs before that refresh: it takes the admission lock itself, withdraws
    the recorded stop and drops the token."""
    import hashlib

    from ouroboros.delivery_seal import seal_author_stop
    from ouroboros.loop_completion_schema import record_stopped_completion

    incoming = queue.Queue()
    loop, registry, ctx, trace = _forced_test_context(tmp_path, incoming=incoming)
    old = loop._replace_delivery_candidate(
        registry, ctx, trace, "Previously accepted answer.", control="candidate",
    )
    old.acceptance_binding = {
        "candidate_sha256": old.content_sha256,
        "acceptance_status": "pass",
        "authoritative": True,
        "panel_id": "old-panel",
        "binding_hash": "old-binding",
    }
    trace["review_runs"] = [{
        "authority": "host_root",
        "candidate_hash": old.content_sha256,
        "panel_id": "old-panel",
        "binding_hash": "old-binding",
        "aggregate_signal": "PASS",
    }]
    calls, at_call, released, lock = [], [], [], _AdmissionLock()

    def end_fence(*, outcome, **facts):
        if outcome == "author_stop":
            return {"ok": True, "status": "sealed"}
        released.append((outcome, facts, lock.held, "task_completion" in trace))
        return {"ok": True, "status": "released"}

    if sealed:  # the retained answer was a stop whose seal closed the root before its delivery was held
        registry._ctx.owner_message_admission_lock = lock
        registry._ctx.owner_message_admission_agent = SimpleNamespace(
            _owner_message_generation=0, _accepting_owner_messages=True)
        registry._ctx.begin_acceptance_fence = lambda **_kw: {
            "ok": True, "status": "active", "token": "root-seal", "owner_message_generation": 3}
        registry._ctx.end_acceptance_fence = end_fence
        record_stopped_completion(trace, {"rationale": "The rest needs the owner's decision."}, old)
        assert seal_author_stop(registry._ctx, "parent1", trace) is True

    def forced_model(_llm, messages, *_args, **_kwargs):
        calls.append(str(messages))
        at_call.append((getattr(registry._ctx, "_task_acceptance_sealed_fence_token", None),
                        "task_completion" in trace, len(released)))
        if len(calls) == 1:
            incoming.put("also include the newly requested criterion")
            return {"role": "assistant", "content": "Stale forced draft."}, 0.0
        assert "newly requested criterion" in str(messages)
        assert "FORCED_OWNER_REFRESH" in str(messages)
        return {"role": "assistant", "content": "Refreshed forced answer."}, 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", forced_model)
    text, _usage, returned_trace = loop._forced_final_answer(
        ctx,
        prompt="finalize",
        fallback_text="fallback",
        reason_code="finalization_grace",
    )

    assert len(calls) == 2
    assert text == "Refreshed forced answer."
    assert "Stale forced draft" not in text
    assert registry._ctx._delivery_candidate.content_sha256 == hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()
    assert len(registry._ctx._owner_directives) == 1
    assert returned_trace["delivery_candidate"]["acceptance_binding"]["authoritative"] is False
    # (token, stop recorded, releases so far) at each call: still sealed for the first, released before the refresh.
    assert at_call == ([("root-seal", True, 0), (None, False, 1)] if sealed else [(None, False, 0)] * 2)
    # One request, for the retained token, inside the lock, after the stop was withdrawn.
    release = ("revision", {"token": "root-seal", "expected_generation": 3}, True, False)
    assert released == ([release] if sealed else [])
    assert "task_completion" not in returned_trace


def test_forced_owner_refresh_keeps_words_without_resending_rejected_tools(tmp_path, monkeypatch):
    incoming = queue.Queue()
    loop, registry, ctx, _trace = _forced_test_context(tmp_path, incoming=incoming)
    calls = []

    def rejected(_llm, messages, *_args, **_kwargs):
        calls.append(str(messages))
        assert len(calls) == 1, "the same tool schema must not be sent for a refresh"
        ctx.accumulated_usage["_last_llm_failure"] = {
            "model": ctx.active_model, "use_local": ctx.active_use_local, "status_code": 400,
            "failure_code": "bad_request", "request_parameter_code": "unsupported_parameter",
            "attempt_custody_state": "settled", "attempt_end_known": True,
        }
        incoming.put("also include the new calibration result")
        return None, 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", rejected)
    text, _usage, trace = loop._forced_final_answer(
        ctx, prompt="finalize", fallback_text="fallback", reason_code="finalization_grace")
    assert len(calls) == 1 and trace["forced_finalization"]["source"] == "same_route_refusal_no_resend"
    assert "Your directive is saved" in text
    assert len(registry._ctx._owner_directives) == 1
    assert any("new calibration result" in str(row) for row in ctx.messages)


def test_a_forced_replacement_never_keeps_an_earlier_answers_result_review_current(tmp_path, monkeypatch):
    """A result review speaks only for the answer it reviewed (``select_current_review_runs``):
    a forced rail that delivers a NEW answer leaves the earlier answer's PASS superseded, so the
    replacement the reviewers never saw is not reported as a passed review."""
    from ouroboros.outcomes import derive_loop_outcome
    from ouroboros.tools.review_result import _bind_review_run

    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    loop._replace_delivery_candidate(registry, ctx, trace, "Previously reviewed complete answer.", control="candidate")
    # The result review the delivery step bound to that earlier answer (its own subject sha).
    prior_run = _bind_review_run(trace, {"record_id": "result-record-1", "verdict": {"aggregate": "PASS"}},
                                 "a" * 64, "advisory")
    monkeypatch.setattr(
        loop,
        "call_llm_with_retry",
        lambda *_args, **_kwargs: (
            {"role": "assistant", "content": "Forced replacement answer."},
            0.0,
        ),
    )

    text, usage, returned_trace = loop._forced_final_answer(
        ctx,
        prompt="finalize",
        fallback_text="fallback",
        reason_code="round_limit",
    )

    assert text == "Forced replacement answer."
    assert returned_trace["delivery_candidate"]["acceptance_binding"]["authoritative"] is False
    assert prior_run.get("superseded_by_revision")
    outcome = derive_loop_outcome(text, usage, returned_trace)
    review = outcome["outcome_axes"]["review"]
    assert review["status"] == "degraded"
    assert review["run_count"] == 0
    assert review["superseded_run_count"] == 1
    assert review["superseded_aggregate_signals"] == ["PASS"]
    assert outcome["outcome_axes"]["objective"]["status"] != "pass"


def test_second_forced_owner_arrival_returns_exact_resume_fallback(tmp_path, monkeypatch):
    import hashlib

    incoming = queue.Queue()
    loop, registry, ctx, trace = _forced_test_context(tmp_path, incoming=incoming)
    calls = 0

    def forced_model(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        incoming.put(f"owner directive {calls}")
        return {"role": "assistant", "content": f"stale draft {calls}"}, 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", forced_model)
    text, _usage, returned_trace = loop._forced_final_answer(
        ctx,
        prompt="finalize",
        fallback_text="fallback",
        reason_code="round_limit",
    )

    assert calls == 2
    assert "saved but remains unanswered" in text and "Continue" not in text
    assert "stale draft" not in text
    assert len(registry._ctx._owner_directives) == 2
    assert registry._ctx._delivery_candidate.full_text == text
    assert returned_trace["delivery_candidate"]["content_sha256"] == hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()
    assert returned_trace["forced_finalization"]["source"] == (
        "late_owner_directive_requires_resume"
    )


@pytest.mark.parametrize("rail", ["round_limit", "grace", "owner_stop", "owner_stop_window", "budget", "hard_budget",
                                  "timeout_repeat", "deadline_in_a_failed_round", "stop_now_over_a_notice", "tools"])
def test_an_ending_whose_call_gives_nothing_hands_over_the_answer_that_newer_words_overtook(tmp_path, monkeypatch, rail):
    """My human wrote after the answer was complete, and the work ends: its last call gives nothing, or there is no time
    or money for one. The complete answer goes out under the host's own line, which says what it was written before. The
    host speaks in that row of the room, so the newer words stay unanswered; a silent answer stays unspoken."""
    import ouroboros.usage_accounting as accounting
    from ouroboros import loop_round_limits
    from ouroboros.loop_llm_call import TIMEOUT_REPEAT_KEY
    from ouroboros.loop_messages import owner_source_sha256
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION, selected_final_answer
    from ouroboros.task_finalization import prepare_terminal_send_event

    loop, registry, ctx, trace = _forced_test_context(tmp_path, incoming=queue.Queue())
    registry._ctx._owner_directives = [{"source": "initial_user", "content": "Write the report."}]
    report = "The complete report.\n\u2028FINAL ANSWER: 42"  # a line for the reader of answers, whatever broke it
    kept = loop._replace_delivery_candidate(registry, ctx, trace, report, control="candidate")
    registry._ctx._acceptance_ack_source_sha256 = kept.owner_source_sha256 = owner_source_sha256(registry._ctx)
    if rail == "tools":  # work after the answer, no new words
        trace["tool_calls"].append({"tool": "write_file", "args": {"path": "a.md"}, "result": "ok", "is_error": False})
    else:
        registry._ctx._owner_directives.append({"source": "owner_mailbox", "content": "Leave the prices out."})
    assert loop._current_delivery_candidate(ctx, trace) is None, "the answer is not current: that is the scene"
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_args, **_kwargs: (None, 0.0))
    if rail == "owner_stop_window":
        monkeypatch.setattr(loop_round_limits, "_owner_stop_window_elapsed", lambda _ctx: True)
    if rail == "stop_now_over_a_notice":  # a refusal left its own record; the stop won and speaks for itself
        ctx.accumulated_usage["host_notice_row"] = {"text": "Paused.", "record": "The billing authority cannot be read."}
    if rail == "timeout_repeat":  # a sentence beside later work is no answer to put in the kept one's place
        ctx.messages.append({"role": "assistant", "content": "Now the prices."})
        ctx.accumulated_usage[TIMEOUT_REPEAT_KEY] = {"owed": True}
    monkeypatch.setattr(accounting, "usage_breakdown", lambda *_args, **_kwargs: {"physical_calls": 1, "integrity_degraded": False})
    exit_ctx = loop._LoopExitContext(tools=registry, drive_root=tmp_path, task_id="parent1", event_queue=None,
        drive_logs=tmp_path / "logs", accumulated_usage=ctx.accumulated_usage, llm_trace=trace)
    ends = {"grace": lambda: loop_round_limits._handle_forced_finalization(ctx, "deadline"),
            "owner_stop": lambda: loop_round_limits._handle_forced_finalization(ctx, REASON_OWNER_REQUESTED_FINALIZATION),
            "budget": lambda: loop._forced_final_answer(ctx, prompt="[BUDGET LIMIT]", fallback_text="Budget exhausted.",
                                                        reason_code="budget_exhausted"),
            "hard_budget": lambda: loop._handle_budget_exceeded(accounting.BudgetExceeded(
                "root budget closed", limit_scope="root", root_task_id="parent1"), exit_ctx, limit_ctx=ctx),
            "timeout_repeat": lambda: loop._forced_final_answer(ctx, prompt="[DEADLINE]", fallback_text="Time is up.",
                                                                reason_code="deadline_local"),
            "deadline_in_a_failed_round": lambda: loop._handle_provider_unavailable(ctx, error_kind="deadline_exhausted"),
            "stop_now_over_a_notice": lambda: loop_round_limits._handle_direct_turn_hard_stop(ctx)}
    ends["owner_stop_window"] = ends["owner_stop"]
    end = ends.get(rail, lambda: loop_round_limits._handle_round_limit(ctx))
    since = "the work last changed" if rail == "tools" else "the newest words arrived"
    text, usage, _trace = end()
    line, _, saved = text.partition("\n\nThe last complete answer, written before ")
    assert line and "report" not in line and saved == f"{since}:\n\n> The complete report.\n> \u2028> FINAL ANSWER: 42"
    assert usage["terminal_origin"] == "host_notice"
    assert selected_final_answer(text, {"tool_calls": []}) == "", "an older line is no answer to what came after it"
    seen = prepare_terminal_send_event(tmp_path, {"id": "parent1", "chat_id": 1}, text, usage, {"text": text}, presence=False)
    assert (seen["role"], seen["text"]) == ("system", text)
    registry._ctx._delivery_candidate = kept
    kept.quiet = True
    assert "report" not in end()[0]


@pytest.mark.parametrize("met, line", [
    ("nothing", "⚠️ The limit was reached."),
    ("a_draft_that_read_nothing_new", "⚠️ Your latest directive is saved but remains unanswered."),
    ("an_unknown_outcome", "⚠️ Provider outcome unknown. Your directive is saved. Check the result before trying again."),
    ("a_refused_field", "⚠️ The provider rejected a request field. Your directive is saved but remains unanswered."),
])
def test_words_that_land_during_a_last_call_that_cannot_answer_them_are_named_in_its_ending(tmp_path, monkeypatch, met, line):
    """The kept answer was current when the last call began. My human wrote while it ran, and no call is left that could
    answer them: the ending says what the answer was written before as things stand then, not as they stood at the start."""
    from ouroboros.delivery_facts import FACTS_NOTED_CONTROL

    loop, registry, ctx, trace = _forced_test_context(tmp_path, incoming=queue.Queue())
    kept = loop._replace_delivery_candidate(registry, ctx, trace, "The complete\nreport.", control="candidate")
    kept.finalization_control = FACTS_NOTED_CONTROL  # facts came back with it once: a final that replaced it would show it first
    calls, shown = [], []
    ctx.emit_progress = lambda text, **_kw: shown.append(text)

    def late(*_args, **_kwargs):
        calls.append(None)
        if met.startswith("a_draft") or len(calls) == 1:
            ctx.incoming_messages.put(f"Leave the prices out, {len(calls)}.")
        if met == "an_unknown_outcome":
            ctx.accumulated_usage["_last_llm_error_kind"] = "provider_outcome_unknown"
        if met == "a_refused_field":
            ctx.accumulated_usage["_last_llm_failure"] = {
                "model": ctx.active_model, "use_local": ctx.active_use_local, "status_code": 400,
                "failure_code": "bad_request", "request_parameter_code": "unsupported_parameter",
                "attempt_custody_state": "settled", "attempt_end_known": True}
        return ({"role": "assistant", "content": "A draft."} if met.startswith("a_draft") else None), 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", late)
    text, usage, _trace = loop._forced_final_answer(ctx, prompt="finalize", fallback_text="⚠️ The limit was reached.",
                                                    reason_code="round_limit")
    assert len(calls) == (2 if met in ("nothing", "a_draft_that_read_nothing_new") else 1)
    assert text == line + "\n\nThe last complete answer, written before the newest words arrived:\n\n> The complete\n> report."
    assert usage["terminal_origin"] == "host_notice" and not any("report." in told for told in shown), "it is there once"


@pytest.mark.parametrize("met", ["row_and_new_evidence", "stop_now_and_no_money"])
def test_what_lands_during_a_last_call_is_told_whatever_the_call_gives(tmp_path, monkeypatch, met):
    """The last call names the kept answer by its hash while a row is carried in and the evidence changes: the answer goes
    with both facts. Or it fails for money while my human pressed Stop now: the turn ends as their stop, not as a cost."""
    from ouroboros.loop_messages import void_unread_answers
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message
    from ouroboros.usage_accounting import BillingAuthorityUnavailable
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN

    loop, registry, ctx, trace = _forced_test_context(tmp_path, incoming=queue.Queue())
    kept = loop._replace_delivery_candidate(registry, ctx, trace, "The complete report.", control="awaiting_control")
    if met == "row_and_new_evidence":
        def reply(*_args, **_kwargs):
            trace["tool_calls"].append({"tool": "write_file", "args": {"path": "a.md"}, "result": "ok", "is_error": False})
            return {"role": "assistant", "content": json.dumps({"action": "finish", "answer_sha256": kept.content_sha256})}, 0.0

        monkeypatch.setattr(loop, "_drain_incoming_messages", lambda *_args, owner_ctx, **_kwargs: (
            void_unread_answers(owner_ctx), {"owner_carried_addressed": ["row:1@x"]})[1])
    else:
        def reply(*_args, **_kwargs):
            write_owner_message(tmp_path, REASON_OWNER_STOPPED_DIRECT_TURN, ctx.task_id, kind=KIND_FINALIZE_NOW)
            raise BillingAuthorityUnavailable("the wallet cannot be read")

    monkeypatch.setattr(loop, "call_llm_with_retry", reply)
    text, usage, out = loop._forced_final_answer(ctx, prompt="finalize", fallback_text="Budget exhausted.",
                                                 reason_code="budget_exhausted", single_semantic_turn=True)
    if met == "row_and_new_evidence":
        notice = usage["terminal_host_notice"]
        assert text == "The complete report." and "it has not read them" in notice and "rests on changed after it was written" in notice
        assert out["delivery_candidate"]["owner_source_current"] is out["delivery_candidate"]["evidence_current"] is False
    else:
        assert usage["reason_code"] == "owner_requested_finalization" and "Budget exhausted" not in text
        assert registry._ctx._skip_post_task_synthesis is True


def test_a_last_reply_during_which_my_humans_files_were_decided_says_it_has_not_seen_them(tmp_path, monkeypatch):
    """The words of a carried row were in view, its files were decided while the last call ran: that reply goes to the
    parent marked as not having read them. A rail with another call left asks once more instead."""
    from ouroboros.loop_messages import void_unread_answers

    loop, registry, ctx, _trace = _forced_test_context(tmp_path, incoming=queue.Queue())
    replies, decided = [], []

    def drain(*_args, owner_ctx, **_kwargs):
        if decided or not replies:  # nothing before the call: what is read there, the call carries
            return {}
        decided.append(void_unread_answers(owner_ctx))
        return {"files_decided": True}

    def reply(*_args, **_kwargs):
        replies.append(f"reply {len(replies) + 1}")
        return {"role": "assistant", "content": replies[-1]}, 0.0

    monkeypatch.setattr(loop, "_drain_incoming_messages", drain)
    monkeypatch.setattr(loop, "call_llm_with_retry", reply)
    for turns, read in ((1, False), (2, True)):
        replies.clear(), decided.clear(), ctx.accumulated_usage.clear()
        text, usage, out = loop._forced_final_answer(ctx, prompt="finalize", fallback_text="fallback",
                                                     reason_code="round_limit", single_semantic_turn=turns == 1)
        assert text == f"reply {turns}" and out["delivery_candidate"]["owner_source_current"] is read
        assert ("it has not read them" in str(usage.get("terminal_host_notice"))) is not read


def test_forced_owner_refresh_does_not_resend_unknown_provider_outcome(tmp_path, monkeypatch):
    incoming = queue.Queue()
    loop, registry, ctx, _trace = _forced_test_context(tmp_path, incoming=incoming)
    calls = 0

    def forced_model(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        ctx.accumulated_usage["_last_llm_error_kind"] = "provider_outcome_unknown"
        incoming.put("retain this owner directive for resume")
        return {"role": "assistant", "content": ""}, 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", forced_model)
    text, _usage, returned_trace = loop._forced_final_answer(
        ctx,
        prompt="finalize",
        fallback_text="fallback",
        reason_code="round_limit",
    )

    assert calls == 1
    assert "Check the result before trying again" in text and "Continue" not in text
    assert len(registry._ctx._owner_directives) == 1
    assert returned_trace["forced_finalization"]["source"] == (
        "provider_outcome_unknown_no_resend"
    )


def test_a_child_result_that_changes_after_the_review_step_requires_a_complete_replacement(tmp_path, monkeypatch):
    """Delivery evidence that moves while the delivery's result review runs (a child finishes
    during that wait) holds the retained answer: a complete replacement is
    required ("after the answer was retained"), and its exact bytes are reviewed at delivery in
    turn before they are delivered."""
    import ouroboros.loop as loop
    from ouroboros.task_results import write_task_result

    _write_child(tmp_path)
    _loop, registry, ctx, trace = _forced_test_context(tmp_path)
    registry._ctx.is_direct_chat = False
    reviewed = []

    race = {"mutated": False}

    def review_then_deliver(_ctx, content, _llm_trace, _hold):
        reviewed.append(content)
        if not race["mutated"]:
            # The child finishes while the review runs. No shared child read of the finalization
            # (``finalization_child_scope``) spans that wait, so the pass after it reads again.
            race["mutated"] = True
            write_task_result(
                tmp_path,
                "child1",
                "completed",
                parent_task_id="parent1",
                root_task_id="parent1",
                delegation_role="subagent",
                result="late child result v2",
                trace_summary="trace",
                artifact_status="ready",
                artifacts=[{
                    "kind": "report",
                    "name": "report.md",
                    "sha256": "b" * 64,
                }],
            )
        return False

    monkeypatch.setattr("ouroboros.tools.review_result.result_review_at_delivery", review_then_deliver)
    monkeypatch.setattr(loop, "_compute_subagent_handoff", lambda *_a, **_k: None)
    monkeypatch.setattr(loop, "_maybe_inject_finalization_nudges", lambda *_a, **_k: False)
    monkeypatch.setattr(loop, "_finalize_task_services", lambda *_a, **_k: False)

    first = loop._no_tool_final_answer("Answer based on child result v1.", ctx, trace, registry,
                                       queue.Queue(), set(), lambda _text: None)

    assert first is None
    assert reviewed == ["Answer based on child result v1."]
    assert registry._ctx._delivery_control_required is True
    assert "this work's evidence changed after this answer was prepared" in str(ctx.messages)

    answer = "Replacement answer incorporating late child result v2."
    _select_completion(registry, ctx, trace, answer=answer)
    second = loop._no_tool_final_answer(answer, ctx, trace, registry, queue.Queue(), set(),
                                        lambda _text: None, explicit_candidate=True)

    assert second is not None
    text, _usage, returned_trace = second
    assert text == answer
    assert reviewed == ["Answer based on child result v1.", answer]
    assert returned_trace["delivery_candidate"]["content_sha256"] == hashlib.sha256(answer.encode("utf-8")).hexdigest()
    assert returned_trace["delivery_candidate"]["acceptance_binding"]["authoritative"] is False


# ---------------------------------------------------------------------------
# F1 (slime saga): a forced finalization while the delivery-control latch is
# armed must RESOLVE the protocol object purely (no repair round — a hard stop
# may not re-loop), never ship raw {"delivery_control": ...} JSON to the chat
# or the durable result, and never eat legitimate JSON when the latch is off.


def _arm_latch_with_candidate(loop, registry, limit_ctx, trace, text="Retained complete answer."):
    candidate = loop._replace_delivery_candidate(
        registry, limit_ctx, trace, text, control="awaiting_control",
    )
    registry._ctx._delivery_control_required = True  # replace() resets the latch
    return candidate


def test_forced_round_limit_resolves_explicit_answer_request(tmp_path, monkeypatch):
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    _arm_latch_with_candidate(loop, registry, limit_ctx, trace)
    control = json.dumps({
        "action": "finish",
        "answer": "Complete replacement answer for the owner.",
    })
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_a, **_k: ({"role": "assistant", "content": control}, 0.0),
    )

    text, usage, _returned_trace = loop._handle_round_limit(limit_ctx)

    assert text.startswith("Complete replacement answer for the owner.")
    assert "delivery_control" not in text
    assert registry._ctx._delivery_control_required is False
    assert registry._ctx._delivery_candidate.full_text == text
    assert usage["reason_code"] == "round_limit"


@pytest.mark.parametrize("choice", ["hash_recovered", "hash_recovered_in_call", "hash_complete", "hash_unchanged",
                                   "literal", "author_stop", "owner_stop"])
def test_forced_door_compares_a_retained_selector_against_the_final_child_sample(tmp_path, monkeypatch, choice):
    from ouroboros import task_tree_ledger
    from ouroboros.finalization_timing import finalization_pass_active
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN

    loop, registry, ctx, trace = _forced_test_context(tmp_path, incoming=queue.Queue())
    _write_child(tmp_path)
    _write_confirmed_disposition(tmp_path, disposition="integrated", rationale="Read it.")
    read, real_current = task_tree_ledger.child_result_disposition_row, loop._current_delivery_candidate
    replied, recovered = False, choice == "hash_complete"
    early, final_reads = [], []

    def ledger(*args, **kwargs):
        if args[2] == "child1":
            if replied and finalization_pass_active():
                final_reads.append(recovered)
            if not recovered:
                raise OSError("temporary decision gap")
        return read(*args, **kwargs)

    def current(*args, **kwargs):
        nonlocal recovered
        scoped = finalization_pass_active()
        if replied and early and scoped and choice != "hash_unchanged":
            recovered = True  # after parsing the selection, before the actual publication pass samples children
        candidate = real_current(*args, **kwargs)
        if replied and not scoped and not early:
            early.append(candidate)
        return candidate

    monkeypatch.setattr(task_tree_ledger, "child_result_disposition_row", ledger)
    monkeypatch.setattr(loop, "_current_delivery_candidate", current)
    monkeypatch.setattr("ouroboros.tools.control_runtime._handed_to", lambda _ctx, work: work == "linked-work")
    dispatched = []
    monkeypatch.setattr("ouroboros.tools.control_runtime.commit_forced_work_replies",
                        lambda *_args: dispatched.append(True))
    old = loop._replace_delivery_candidate(registry, ctx, trace, "Retained body.", control="candidate")
    original = old.revision, old.evidence_revision, old.evidence_fingerprint, dict(old.acceptance_binding)
    recovered = False  # the cases that recover in the call prepare the final prompt during a gap
    args = {"action": "finish", "summary": "The forced author chose this.", "fold_read": True,
            "relay_replies": {"test-relay": "A synthetic reply."}}
    if choice == "literal":
        args["answer"] = old.full_text  # same words, newly authored, different semantics from selecting a hash
    else:
        args["answer_sha256"] = old.content_sha256
    if choice == "author_stop":
        args.update(action="stop", rationale="More is owed.")
    else:
        args["about_work"] = "linked-work"

    def forced_model(_llm, messages, *_args, **_kwargs):
        nonlocal replied, recovered
        assert not replied, "no repeat or repair request"
        replied = True
        if choice in {"hash_recovered_in_call", "hash_complete"}:
            assert "children_disposition_unavailable=1" in str(messages)
            recovered = True  # before anything can sample the evidence again
        if choice == "owner_stop":
            write_owner_message(tmp_path, REASON_OWNER_STOPPED_DIRECT_TURN, ctx.task_id, kind=KIND_FINALIZE_NOW)
        return {"role": "assistant", "content": json.dumps(args)}, 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", forced_model)
    text, usage, returned = loop._forced_final_answer(ctx, prompt="finalize", fallback_text="Fallback.",
                                                     reason_code="round_limit")
    # A literal has its own dispatch. A hash needs complete matching material for its keyed reply.
    assert dispatched == ([True] if choice in {"hash_complete", "literal"} else [])
    assert early == ([None] if choice == "hash_recovered_in_call" else [old])
    assert (registry._ctx._acceptance_ack_source_sha256
            == registry._ctx._completion_observation["owner_source_sha256"]), "the adopted request's own input"
    if choice == "owner_stop":
        assert usage["reason_code"] == "owner_requested_finalization" and registry._ctx._skip_post_task_synthesis
    else:
        assert text == old.full_text and final_reads == [choice != "hash_unchanged"]
    if choice in {"hash_complete", "hash_unchanged", "literal"}:
        assert returned["forced_completion_request"]["status"] == "selected"
        assert usage["wake_summary"] == args["summary"] and usage["fold_read"] is True
        assert usage["about_work_task_id"] == "linked-work"
        if choice == "hash_complete":
            assert returned["delivery_candidate"]["evidence_current"] is True
            assert old.evidence_revision == original[1]
        elif choice == "literal":
            assert returned["delivery_candidate"]["evidence_current"] is True
            assert registry._ctx._delivery_candidate.evidence_revision > old.evidence_revision
        else:
            assert not returned["delivery_candidate"]["subject_sha256"]
            assert "could not verify child result decisions" in usage["terminal_host_notice"]
    else:
        assert (old.revision, old.evidence_revision, old.evidence_fingerprint, old.acceptance_binding) == original
        assert returned["forced_completion_request"]["reason"] == "stale_evidence"
        assert "task_completion" not in returned
        assert not {"wake_summary", "fold_read", "about_work_task_id", "wake_silent"} & usage.keys()
        if choice != "owner_stop":
            # The kept answer's own record had the gap: the whole one read now proves no change.
            assert "could not be read, so" in usage["terminal_host_notice"] and "changed after" not in usage["terminal_host_notice"]
            assert "may be out of date" in usage["terminal_host_notice"]
            assert "could not verify child result decisions" not in usage["terminal_host_notice"]
            assert returned["delivery_candidate"]["evidence_fingerprint"] == old.evidence_fingerprint
            assert returned["delivery_candidate"]["acceptance_binding"]["stale_evidence"] is True
            assert not returned["forced_finalization"]["evidence_current"]


def test_forced_finalization_resolves_explicit_retained_selector(tmp_path, monkeypatch):
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    candidate = _arm_latch_with_candidate(loop, registry, limit_ctx, trace)
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_a, **_k: (
            {"role": "assistant", "content": json.dumps({"action": "finish", "answer_sha256": candidate.content_sha256})}, 0.0,
        ),
    )

    text, _usage, _returned_trace = loop._forced_final_answer(
        limit_ctx, prompt="finalize", fallback_text="fallback", reason_code="finalization_grace",
    )

    assert text.startswith("Retained complete answer.")
    assert "delivery_control" not in text
    assert registry._ctx._delivery_control_required is False


def test_forced_finalization_degrades_malformed_control_to_retained_candidate(
    tmp_path, monkeypatch,
):
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    _arm_latch_with_candidate(loop, registry, limit_ctx, trace)
    # Duplicate protocol key -> invalid control object with control intent.
    malformed = '{"delivery_control":"keep","delivery_control":"replace"}'
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_a, **_k: ({"role": "assistant", "content": malformed}, 0.0),
    )

    text, _usage, returned_trace = loop._forced_final_answer(
        limit_ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit",
    )

    assert text.startswith("Retained complete answer.")
    assert "delivery_control" not in text
    candidate = registry._ctx._delivery_candidate
    assert candidate.degraded is True
    assert candidate.degraded_reason == "delivery_control_degraded"
    assert returned_trace["delivery_candidate"]["degraded_reason"] == "delivery_control_degraded"


def test_forced_finalization_passes_json_through_when_latch_not_armed(tmp_path, monkeypatch):
    """Legitimate user-facing JSON is never eaten while no control round is open."""
    loop, registry, limit_ctx, _trace = _forced_test_context(tmp_path)
    legitimate = json.dumps({"delivery_control": "keep"})
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_a, **_k: ({"role": "assistant", "content": legitimate}, 0.0),
    )

    text, _usage, _returned_trace = loop._forced_final_answer(
        limit_ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit",
    )

    assert text.startswith(legitimate)


def test_forced_finalization_degrades_unknown_verb_control_to_retained_candidate(
    tmp_path, monkeypatch,
):
    """An armed latch treats ANY parsed object carrying the protocol key as
    protocol — an unknown verb is a mangled control, never the owner's answer."""
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    _arm_latch_with_candidate(loop, registry, limit_ctx, trace)
    unknown_verb = json.dumps({
        "delivery_control": "publish",
        "full_answer": "text behind an unknown verb",
    })
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_a, **_k: ({"role": "assistant", "content": unknown_verb}, 0.0),
    )

    text, _usage, _returned_trace = loop._forced_final_answer(
        limit_ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit",
    )

    assert text.startswith("Retained complete answer.")
    assert "delivery_control" not in text
    assert "publish" not in text
    candidate = registry._ctx._delivery_candidate
    assert candidate.degraded is True
    assert candidate.degraded_reason == "delivery_control_degraded"


def test_forced_finalization_degrades_broken_json_looking_text_to_retained_candidate(
    tmp_path, monkeypatch,
):
    """Armed latch + JSON-looking text that FAILS to parse: the model was
    explicitly instructed to answer with the protocol object, so a broken
    brace-blob is a mangled protocol attempt — resolve to the retained
    candidate with the typed degraded reason; never ship the broken JSON raw."""
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    _arm_latch_with_candidate(loop, registry, limit_ctx, trace)
    broken = '{"delivery_control": "replace", "full_answer": "truncated mid-'
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_a, **_k: ({"role": "assistant", "content": broken}, 0.0),
    )

    text, _usage, _returned_trace = loop._forced_final_answer(
        limit_ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit",
    )

    assert text.startswith("Retained complete answer.")
    assert '{"delivery_control"' not in text
    candidate = registry._ctx._delivery_candidate
    assert candidate.degraded is True
    assert candidate.degraded_reason == "delivery_control_degraded"


def test_forced_finalization_keeps_armed_prose_as_the_answer(tmp_path, monkeypatch):
    """Armed latch + plain prose (no protocol object): the fresh text stands.
    Trailing and fenced protocol objects are contained separately (tests
    below); the disclosed residual is a control object quoted MID-prose."""
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    _arm_latch_with_candidate(loop, registry, limit_ctx, trace)
    prose = "A reconsidered complete prose answer for the owner."
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_a, **_k: ({"role": "assistant", "content": prose}, 0.0),
    )

    text, _usage, _returned_trace = loop._forced_final_answer(
        limit_ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit",
    )

    assert text.startswith(prose)
    assert registry._ctx._delivery_control_required is False


def test_forced_finalization_passes_broken_json_through_when_latch_not_armed(
    tmp_path, monkeypatch,
):
    """Unarmed: broken JSON-looking output is an ordinary (bad) answer, not a
    protocol attempt — it passes through untouched."""
    loop, registry, limit_ctx, _trace = _forced_test_context(tmp_path)
    broken = '{"some_json_like": "output that never closes'
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_a, **_k: ({"role": "assistant", "content": broken}, 0.0),
    )

    text, _usage, _returned_trace = loop._forced_final_answer(
        limit_ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit",
    )

    assert text.startswith(broken)


def test_nonforced_resolver_contains_unknown_legacy_control_in_a_migrated_episode(tmp_path):
    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    candidate = _arm_latch_with_candidate(loop, registry, ctx, trace)
    candidate.control_episode_seen = True
    raw = json.dumps({"delivery_control": "finalize"})
    for _ in range(3):
        status, text = loop._resolve_delivery_control(raw, registry, ctx, trace)
        assert status == "retry" and text == candidate.full_text
        assert ctx.messages[-1]["role"] == "user"
        assert ctx.messages[-2] == {"role": "assistant", "content": raw}
        assert "latest whole held response" not in ctx.messages[-1]["content"]
    assert candidate.degraded is False
    assert "DELIVERY_CONTROL_REPAIR" not in str(ctx.messages)


def test_nonforced_resolver_selects_whole_held_prose_explicitly_after_legacy_control(tmp_path):
    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    candidate = _arm_latch_with_candidate(loop, registry, ctx, trace)
    candidate.control_episode_seen = True
    loop._resolve_delivery_control('{"delivery_control":"finalize"}', registry, ctx, trace)
    prose = "A short corrected answer."
    assert loop._resolve_delivery_control(prose, registry, ctx, trace) == ("retry", candidate.full_text)
    assert registry._ctx._delivery_candidate is candidate
    _select_completion(registry, ctx, trace, answer_sha256=hashlib.sha256(prose.encode()).hexdigest())
    assert registry._ctx._delivery_candidate.full_text == prose
    assert trace["delivery_candidate"]["degraded"] is False
    assert trace["delivery_candidate"]["acceptance_binding"]["authoritative"] is False


def test_nonforced_duplicate_legacy_control_never_spends_a_repair_or_terminal_budget(tmp_path):
    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    candidate = _arm_latch_with_candidate(loop, registry, ctx, trace)
    candidate.control_episode_seen = True
    raw = '{"delivery_control":"keep","delivery_control":"replace","full_answer":"Wrong answer"}'
    for _ in range(4):
        before = len(ctx.messages)
        assert loop._resolve_delivery_control(raw, registry, ctx, trace) == ("retry", candidate.full_text)
        assert len(ctx.messages) == before + 2
        assert ctx.messages[-2] == {"role": "assistant", "content": raw}
        assert ctx.messages[-1]["role"] == "user"
    assert not candidate.degraded and not candidate.degraded_reason
    _select_completion(registry, ctx, trace, answer_sha256=candidate.content_sha256)
    assert registry._ctx._delivery_candidate.full_text == candidate.full_text

# ---------------------------------------------------------------------------
# D2c (custody-absorption sprint, owner Q4=A): protocol-intent containment.
# Both latch-gated resolvers share one fence-strip normalization with
# observability._is_delivery_control_payload and treat a balanced protocol
# object at the very END of prose as a protocol attempt — never publishable
# text. Disclosed residual: a control object quoted MID-prose stays prose.


def test_forced_finalization_contains_trailing_protocol_object_in_prose(
    tmp_path, monkeypatch,
):
    """Armed latch + prose ENDING with the protocol object (the incident
    form): a protocol attempt mixed with text is never honored and never
    published raw — the retained candidate stands with the typed degraded
    reason, and the note discloses the preservation (the raw response itself
    stays persisted by the observability layer; P1)."""
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    _arm_latch_with_candidate(loop, registry, limit_ctx, trace)
    mixed = (
        "Here is a summary of what happened during the run.\n"
        + json.dumps({"delivery_control": "replace", "full_answer": "smuggled"})
    )
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_a, **_k: ({"role": "assistant", "content": mixed}, 0.0),
    )

    text, _usage, returned_trace = loop._forced_final_answer(
        limit_ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit",
    )

    assert text.startswith("Retained complete answer.")
    assert '{"delivery_control"' not in text
    assert "smuggled" not in text
    candidate = registry._ctx._delivery_candidate
    assert candidate.degraded is True
    assert candidate.degraded_reason == "delivery_control_degraded"
    assert any(
        "invalid delivery-control object" in str(note)
        for note in returned_trace.get("reasoning_notes", [])
    )


def test_forced_finalization_resolves_fenced_completion_request(tmp_path, monkeypatch):
    """A fenced completion request selects exact retained bytes, never raw JSON."""
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    candidate = _arm_latch_with_candidate(loop, registry, limit_ctx, trace)
    fenced = '```json\n' + json.dumps({"action": "finish", "answer_sha256": candidate.content_sha256}) + '\n```'
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_a, **_k: ({"role": "assistant", "content": fenced}, 0.0),
    )

    text, _usage, _returned_trace = loop._forced_final_answer(
        limit_ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit",
    )

    assert text.startswith("Retained complete answer.")
    assert "delivery_control" not in text
    assert registry._ctx._delivery_control_required is False


def test_forced_finalization_degrades_fenced_broken_control_to_retained_candidate(
    tmp_path, monkeypatch,
):
    """A fenced BROKEN protocol blob is a mangled protocol attempt after the
    fence-strip (the leading-brace heuristic applies to the normalized body):
    the retained candidate stands with the typed degraded reason."""
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    _arm_latch_with_candidate(loop, registry, limit_ctx, trace)
    fenced_broken = '```json\n{"delivery_control": "replace", "full_answer": "truncated mid-\n```'
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_a, **_k: ({"role": "assistant", "content": fenced_broken}, 0.0),
    )

    text, _usage, _returned_trace = loop._forced_final_answer(
        limit_ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit",
    )

    assert text.startswith("Retained complete answer.")
    assert '{"delivery_control"' not in text
    candidate = registry._ctx._delivery_candidate
    assert candidate.degraded is True
    assert candidate.degraded_reason == "delivery_control_degraded"


def test_forced_finalization_keeps_midprose_quotation_as_prose(tmp_path, monkeypatch):
    """A control object quoted MID-prose stays prose (the disclosed residual
    of the trailing-object containment rule): Ouroboros legitimately quotes
    the literal in its own PR bodies and docs."""
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    _arm_latch_with_candidate(loop, registry, limit_ctx, trace)
    prose = (
        'The loop emits {"delivery_control": "keep"} objects during control '
        "rounds, and the documentation now says so explicitly."
    )
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_a, **_k: ({"role": "assistant", "content": prose}, 0.0),
    )

    text, _usage, _returned_trace = loop._forced_final_answer(
        limit_ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit",
    )

    assert text.startswith(prose)


def test_nonforced_resolver_privately_holds_trailing_legacy_protocol_object(tmp_path):
    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    candidate = _arm_latch_with_candidate(loop, registry, ctx, trace)
    candidate.control_episode_seen = True
    mixed = "Prose half of a contradictory answer.\n" + json.dumps({"delivery_control": "keep"})
    for _ in range(2):
        assert loop._resolve_delivery_control(mixed, registry, ctx, trace) == ("retry", candidate.full_text)
        assert ctx.messages[-2]["content"] == mixed
        assert "latest whole held response" not in ctx.messages[-1]["content"]
    assert not candidate.degraded


def test_forced_finalization_contains_trailing_fenced_protocol_object(
    tmp_path, monkeypatch,
):
    """Armed latch + prose ending with a FENCED protocol object (models fence
    JSON by default): the same protocol attempt as a bare trailing object —
    never honored, never published raw."""
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    _arm_latch_with_candidate(loop, registry, limit_ctx, trace)
    mixed = (
        "Here is my final summary of the run.\n```json\n"
        + json.dumps({"delivery_control": "replace", "full_answer": "smuggled"})
        + "\n```"
    )
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_a, **_k: ({"role": "assistant", "content": mixed}, 0.0),
    )

    text, _usage, _trace = loop._forced_final_answer(
        limit_ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit",
    )

    assert text.startswith("Retained complete answer.")
    assert '{"delivery_control"' not in text
    assert "smuggled" not in text
    candidate = registry._ctx._delivery_candidate
    assert candidate.degraded is True
    assert candidate.degraded_reason == "delivery_control_degraded"


def test_nonforced_resolver_privately_holds_trailing_fenced_legacy_protocol(tmp_path):
    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    candidate = _arm_latch_with_candidate(loop, registry, ctx, trace)
    candidate.control_episode_seen = True
    mixed = 'Prose half of a contradictory answer.\n```json\n{"delivery_control":"keep"}\n```'
    for _ in range(2):
        assert loop._resolve_delivery_control(mixed, registry, ctx, trace) == ("retry", candidate.full_text)
        assert ctx.messages[-2]["content"] == mixed
        assert "latest whole held response" not in ctx.messages[-1]["content"]
    assert not candidate.degraded


def test_parse_body_survives_degenerate_nested_trailing_blob(tmp_path):
    """A repetition-loop blob (deeply nested braces) after prose must classify
    as not-a-control instead of escaping RecursionError into the round loop."""
    from ouroboros import loop

    blob = "prose answer text\n" + '{"a":' * 2000 + "1" + "}" * 2000
    parsed, duplicate, embedded = loop._parse_delivery_control_body(blob)
    assert parsed is None and duplicate is False and embedded is False


def test_nonforced_fenced_legacy_control_is_inert_until_tool_selection(tmp_path):
    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    candidate = _arm_latch_with_candidate(loop, registry, ctx, trace)
    candidate.control_episode_seen = True
    fenced = '```json\n{"delivery_control":"keep"}\n```'
    assert loop._resolve_delivery_control(fenced, registry, ctx, trace) == ("retry", candidate.full_text)
    assert registry._ctx._delivery_control_required is True
    _select_completion(registry, ctx, trace, answer_sha256=candidate.content_sha256)
    assert registry._ctx._delivery_control_required is False


def test_nonforced_midprose_quotation_is_held_as_selectable_complete_prose(tmp_path):
    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    candidate = loop._replace_delivery_candidate(registry, ctx, trace, "Retained complete answer.", control="candidate")
    candidate.finalization_control = loop._SKILL_ACTION_HOLD_CONTROL
    prose = 'As noted, the old loop emitted {"delivery_control":"keep"} in control rounds; this is explanatory prose.'
    assert loop._resolve_delivery_control(prose, registry, ctx, trace) == ("retry", candidate.full_text)
    assert registry._ctx._completion_held_sha256 == hashlib.sha256(prose.encode()).hexdigest()
    assert ctx.messages[-2]["content"] == prose and ctx.messages[-1]["role"] == "user"


def test_nonforced_resolver_passes_mixed_prose_json_when_latch_not_armed(tmp_path):
    """Latch OFF: prose+JSON through the ORDINARY resolver passes untouched —
    parity with the forced latch-off pin above."""
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    loop._replace_delivery_candidate(
        registry, limit_ctx, trace, "Retained complete answer.", control="candidate",
    )
    registry._ctx._delivery_control_required = False
    mixed = "Final summary for the owner.\n" + json.dumps({"delivery_control": "keep"})

    status, text = loop._resolve_delivery_control(mixed, registry, limit_ctx, trace)

    assert status == "fresh"
    assert text == mixed


def test_forced_rail_truncated_trailing_fragment_is_a_disclosed_residual(
    tmp_path, monkeypatch,
):
    """Pin the THIRD disclosed containment residual: an armed forced rail
    publishes prose ending with a TRUNCATED (unbalanced) protocol fragment as
    prose — a fragment is not a parseable object, and containing it would need
    the substring scanning the containment rule deliberately rejects
    (ARCHITECTURE ~1024 / DEVELOPMENT ~2196)."""
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    _arm_latch_with_candidate(loop, registry, limit_ctx, trace)
    truncated = (
        "Here is my summary before the cut.\n"
        '{"delivery_control": "replace", "full_answer": "cut'
    )
    monkeypatch.setattr(
        loop, "call_llm_with_retry",
        lambda *_a, **_k: ({"role": "assistant", "content": truncated}, 0.0),
    )

    text, _usage, _trace = loop._forced_final_answer(
        limit_ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit",
    )

    assert text.startswith("Here is my summary before the cut.")
    assert '"delivery_control"' in text  # the documented residual, not a leak fix
    candidate = registry._ctx._delivery_candidate
    # The fragment rode the rail's ORDINARY forced packaging (degraded by the
    # rail reason), never the protocol-containment path.
    assert candidate.degraded_reason == "round_limit"
    assert candidate.finalization_control == "forced_replace:round_limit"


def test_salvage_predicate_keeps_mixed_answers_and_skips_pure_protocol():
    """observability's salvage predicate keeps its latch-free whole-object
    semantics after the fence-strip sharing: a MIXED prose+object answer
    stays salvageable (never destroyed), while the pure — optionally fenced —
    protocol object is skipped as a non-answer (it remains forensic evidence
    in the observability store)."""
    from ouroboros.observability import _is_delivery_control_payload

    assert _is_delivery_control_payload('{"delivery_control": "keep"}') is True
    assert _is_delivery_control_payload(
        '```json\n{"delivery_control": "keep"}\n```'
    ) is True
    assert _is_delivery_control_payload(
        'Real answer text.\n{"delivery_control": "keep"}'
    ) is False


def test_post_tool_evidence_change_arms_after_children_dispositioned(tmp_path):
    """A child decision recorded after the answer was retained changes the delivery
    evidence: the evidence-change seam escalates through the ordinary arm (the free
    post-action escalation path)."""
    _write_child(tmp_path)
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    candidate = loop._replace_delivery_candidate(
        registry, limit_ctx, trace, "Retained complete answer.", control="candidate",
    )
    _write_confirmed_disposition(
        tmp_path, disposition="integrated", rationale="absorbed the child result",
    )

    loop._prepare_post_tool_budget_context(
        registry, limit_ctx, trace, "test-model", False, "medium",
    )

    assert registry._ctx._delivery_control_required is True
    assert candidate.finalization_control == "effect_revision_required"
    assert any(
        "[DELIVERY_FINALIZATION_CONTROL]" in str(m.get("content") or "")
        for m in limit_ctx.messages
    )


# ---------------------------------------------------------------------------
# An explicit unfinished stop with a running child is free of new review calls
# and never cancels the child's independent work.


def test_explicit_stop_with_running_child_finishes_without_a_review_or_cancelling_it(tmp_path, monkeypatch):
    from ouroboros.task_status import load_effective_task_result

    _write_child(tmp_path, status="running")
    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("stop bought a model call")))
    monkeypatch.setattr("ouroboros.tools.review_result.result_review_at_delivery",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("stop bought a review")))
    answer = "Useful partial answer. The child is still running."
    _select_completion(registry, ctx, trace, answer=answer, action="stop", rationale="Child results remain unfinished.")
    result = loop._no_tool_final_answer(answer, ctx, trace, registry, queue.Queue(), set(), lambda _t: None, explicit_candidate=True)
    assert result is not None and result[0] == answer
    assert trace["task_completion"]["action"] == "stop"
    assert load_effective_task_result(tmp_path, "child1")["status"] == "running"
    assert "forced_finalization" not in trace


def test_orphan_label_keeps_cancelled_lifecycle_and_terminal_result(monkeypatch, tmp_path):
    import ouroboros.loop as loop

    ctx = SimpleNamespace()
    monkeypatch.setattr(
        loop,
        "_direct_child_results",
        lambda _ctx: [{
            "task_id": "child1",
            "status": "cancelled",
            "child_status": "completed",
        }],
    )
    monkeypatch.setattr(loop, "_child_disposition_state", lambda _child: "")

    note = loop._forced_orphan_note(ctx)

    assert "child1 [cancelled; terminal_result=completed]" in note


def test_orphan_note_names_claimed_but_failed_disposition(monkeypatch, tmp_path):
    """W2: a child whose disposition row exists on the blackboard but no longer
    binds the current result was READ and decided — the forced orphan note says
    so instead of the misleading 'unread'. It says only what the ledger PROVES:
    the row exists, so the write did NOT fail; the binding to the current result
    is what is missing."""
    import ouroboros.loop as loop
    from ouroboros.tools.join_ledger import _child_result_sha256

    child = {
        "task_id": "child1",
        "status": "completed",
        "result": "new result the parent has not re-hashed",
    }
    monkeypatch.setattr(loop, "_direct_child_results", lambda _ctx: [dict(child)])
    monkeypatch.setattr(loop, "_child_disposition_state", lambda _child: "")
    stale_sha = "0" * 64
    assert _child_result_sha256(child) != stale_sha
    monkeypatch.setattr(
        loop,
        "_claimed_child_dispositions",
        lambda _ctx: {"child1": ("integrated", stale_sha)},
    )

    note = loop._forced_orphan_note(SimpleNamespace())

    assert "integrated recorded for an EARLIER result hash" in note
    assert "the current result is not bound" in note
    assert "child1 [completed;" in note
    # The row's existence disproves a failed write; the note must not claim one.
    assert "write failed" not in note

    # Same row, hash STILL matching: the write plainly succeeded and bound, so the
    # honest gap is the projection this round, not the ledger.
    monkeypatch.setattr(
        loop,
        "_claimed_child_dispositions",
        lambda _ctx: {"child1": ("integrated", _child_result_sha256(child))},
    )
    bound_note = loop._forced_orphan_note(SimpleNamespace())
    assert "recorded for this exact result hash" in bound_note
    assert "write failed" not in bound_note


def test_claimed_child_dispositions_reads_the_blackboard(tmp_path):
    from ouroboros.task_tree_ledger import tree_ledger_append
    import ouroboros.loop as loop

    tree_ledger_append(
        "root1", "decision", "integrated after review",
        task_id="parent1", role="orchestrator",
        payload={
            "type": "child_result_disposition", "child_task_id": "child1",
            "disposition": "integrated", "child_result_sha256": "a" * 64,
        },
        allow_child_result_disposition=True,
        data_root=tmp_path,
    )
    # A plain decision note (no typed payload) and another parent's row are ignored.
    tree_ledger_append(
        "root1", "decision", "plain note", task_id="parent1", data_root=tmp_path,
    )
    ctx = SimpleNamespace(
        status_drive_root=tmp_path, drive_root=tmp_path,
        root_task_id="root1", task_id="parent1",
    )

    claims = loop._claimed_child_dispositions(ctx)

    assert claims == {"child1": ("integrated", "a" * 64)}
    # Fail-soft on junk context.
    assert loop._claimed_child_dispositions(SimpleNamespace()) == {}


def test_forced_final_sends_the_round_tool_envelope(tmp_path, monkeypatch):
    """The forced wrap-up call reuses the round's exact tool envelope."""

    loop, registry, limit_ctx, _trace = _forced_test_context(tmp_path)
    schemas = [{"type": "function", "function": {"name": "read_file"}}]
    limit_ctx.tool_schemas = schemas
    seen: dict = {}

    def _capture(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return {"role": "assistant", "content": "wrapped up"}, 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", _capture)

    loop._handle_round_limit(limit_ctx)

    assert seen["args"][3] is schemas
    assert seen["kwargs"]["allow_server_web_search"] == loop._server_web_allowed_by_task(
        registry._ctx
    )
    assert "tool_choice" not in seen["kwargs"]


def test_forced_final_tool_call_only_reply_falls_back_to_host_text(tmp_path, monkeypatch):
    """A tool-calls-only reply on a budget rail degrades to the host fallback text."""

    loop, _registry, limit_ctx, _trace = _forced_test_context(tmp_path)
    limit_ctx.tool_schemas = [{"type": "function", "function": {"name": "read_file"}}]
    monkeypatch.setattr(
        loop,
        "call_llm_with_retry",
        lambda *_args, **_kwargs: (
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            },
            0.0,
        ),
    )

    text, usage, trace = loop._handle_round_limit(limit_ctx)

    assert text
    assert not usage.get("_best_effort_extracted")
    assert trace.get("forced_finalization", {}).get("source") != "forced_model_incomplete"


def test_forced_final_mixed_content_and_tool_calls_is_degraded(tmp_path, monkeypatch):
    """Content beside an unexecuted tool call is a preamble, not a final."""

    loop, _registry, limit_ctx, _trace = _forced_test_context(tmp_path)
    limit_ctx.tool_schemas = [{"type": "function", "function": {"name": "read_file"}}]
    monkeypatch.setattr(
        loop,
        "call_llm_with_retry",
        lambda *_args, **kwargs: (
            kwargs["response_meta_out"].update(tool_call_count=1, finish_reason="tool_calls") or
            {
                "role": "assistant",
                "content": "here is the answer",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            },
            0.0,
        ),
    )

    text, usage, trace = loop._handle_round_limit(limit_ctx)

    assert "here is the answer" in text
    assert usage.get("terminal_origin") != "model_final"
    assert trace.get("forced_finalization", {}).get("source") == "forced_model_incomplete"


def test_web_forbidding_contract_keeps_the_forced_call_web_free(tmp_path, monkeypatch):
    """A task that forbids web never gets server web search on the forced call."""

    loop, registry, limit_ctx, _trace = _forced_test_context(tmp_path)
    registry._ctx.task_contract = {"allowed_resources": {"web": False}}
    seen: dict = {}

    def _capture(*args, **kwargs):
        seen.update(kwargs)
        return {"role": "assistant", "content": "wrapped up"}, 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", _capture)

    loop._handle_round_limit(limit_ctx)

    assert seen["allow_server_web_search"] is False


def test_orphan_note_names_failed_children_and_skips_rows_this_chat_already_has(tmp_path, monkeypatch):
    """Owner item spam G, corrected: the note described children it could not
    describe, and then silenced far more than it meant to.

    The two-way clause said running children may be incomplete and completed
    ones may be unread, so a FAILED or CANCELLED child was told about as
    something it is not. The first skip then asked only whether a canonical
    receipt EXISTS, which is true of every settled task, so every completed,
    failed and cancelled child vanished from the note and the forced contract
    ("the parent may not have seen completions") was void. The receipt now
    records the chat its row went to, and only that reader is spared the repeat.

    Driven through the real writers, because a fixture that omits the receipt
    production always writes cannot show either half.
    """
    import ouroboros.loop as loop
    from ouroboros.project_dialogue import append_terminal_task_projection
    from ouroboros.task_results import write_task_result
    from ouroboros.task_status import find_child_tasks

    for tid, status in (("kid-done", "completed"), ("kid-failed", "failed")):
        child = {"id": tid, "chat_id": 7, "parent_task_id": "parent",
                 "root_task_id": "parent", "delegation_role": "subagent"}
        stored = write_task_result(tmp_path, tid, status, result=f"{tid} output", **{
            key: value for key, value in child.items() if key != "id"
        })
        assert append_terminal_task_projection(
            tmp_path, tid, child, stored, {"status": status, "chat_id": 7},
        )
    rows = find_child_tasks(tmp_path, parent_task_id="parent", root_task_id="parent",
                            exclude_task_id="parent", scope="direct")
    assert len(rows) == 2 and all(r.get("canonical_terminal_projection") for r in rows)
    monkeypatch.setattr(loop, "_direct_child_results", lambda _ctx: [dict(r) for r in rows])
    monkeypatch.setattr(loop, "_child_disposition_state", lambda _child: "")
    monkeypatch.setattr(loop, "_claimed_child_dispositions", lambda _ctx: {})

    def _ctx(chat_id):
        return SimpleNamespace(tools=SimpleNamespace(
            _ctx=SimpleNamespace(current_chat_id=chat_id)))

    # The reader that already has both terminal rows is not told twice.
    assert loop._forced_orphan_note(_ctx(7)) == ""
    # Every other reader, and an unknown one, gets the whole note.
    for elsewhere in (_ctx(1), _ctx(None), SimpleNamespace()):
        note = loop._forced_orphan_note(elsewhere)
        assert "finished ones (completed, failed or cancelled) may be UNREAD" in note
        assert "kid-done [completed]" in note and "kid-failed [failed]" in note
        assert "2 child task(s) not explicitly absorbed" in note

    # A claimed disposition that no longer binds is a DIFFERENT fact: the child's
    # terminal row never carried it, so that hint survives in its own chat too.
    from ouroboros.tools.join_ledger import _child_result_sha256

    monkeypatch.setattr(loop, "_claimed_child_dispositions",
                        lambda _ctx: {"kid-done": ("integrated", "0" * 64)})
    same_chat = loop._forced_orphan_note(_ctx(7))
    assert "kid-done [completed;" in same_chat
    assert "integrated recorded for an EARLIER result hash" in same_chat
    assert "kid-failed" not in same_chat
    assert _child_result_sha256(rows[0]) != "0" * 64


@pytest.mark.parametrize("selection", ["answer", "retained_hash", "held_hash"])
def test_forced_request_uses_explicit_completion_selection_without_tool_execution(tmp_path, monkeypatch, selection):
    from ouroboros.loop_delivery import hold_completion_response

    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    retained = _arm_latch_with_candidate(loop, registry, ctx, trace)
    held = "A short correction."
    hold_completion_response(held, registry, ctx, trace)
    expected = retained.full_text if selection == "retained_hash" else held
    request = {"action": "finish"}
    request.update({"answer": held} if selection == "answer" else {
        "answer_sha256": retained.content_sha256 if selection == "retained_hash" else hashlib.sha256(held.encode()).hexdigest()})
    calls = []
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: (
        calls.append(1) or {"role": "assistant", "content": json.dumps(request)}, 0.0))
    text, usage, _trace = loop._handle_round_limit(ctx)
    assert text == expected and calls == [1]
    assert usage["reason_code"] == "round_limit" and trace["tool_calls"] == []
    assert registry._ctx._delivery_candidate.full_text == expected


@pytest.mark.parametrize("body", [
    '{"action":"finish","action":"stop","answer":"Do not publish"}',
    '{"action":"finish","answer":"First","answer":"Second"}',
    '{"action":"finish","answer_sha256":"unoffered"}',
])
def test_forced_invalid_completion_request_preserves_answer_without_repair_call(tmp_path, monkeypatch, body):
    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    retained = _arm_latch_with_candidate(loop, registry, ctx, trace)
    calls = []
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: (
        calls.append(1) or {"role": "assistant", "content": body}, 0.0))
    text, usage, _trace = loop._handle_round_limit(ctx)
    assert text.startswith(retained.full_text) and calls == [1]
    assert registry._ctx._delivery_candidate.degraded is True
    assert usage["reason_code"] == "round_limit" and trace["tool_calls"] == []
    assert body not in text


@pytest.mark.parametrize("body", [
    '{"delivery_control":"keep"}',
    '{"delivery_control":"replace","full_answer":"Unselected legacy replacement"}',
])
def test_forced_legacy_control_is_containment_only_and_cannot_select_replacement(tmp_path, monkeypatch, body):
    loop, registry, ctx, trace = _forced_test_context(tmp_path)
    retained = _arm_latch_with_candidate(loop, registry, ctx, trace)
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: ({"role": "assistant", "content": body}, 0.0))
    text, usage, returned_trace = loop._handle_round_limit(ctx)
    assert text == retained.full_text
    assert "delivery_control" not in text and "Unselected legacy replacement" not in text
    assert usage["reason_code"] == "round_limit"
    assert returned_trace["delivery_candidate"]["acceptance_binding"]["authoritative"] is False


def test_a_forced_answer_shows_the_answer_one_shot_facts_returned_before_replacing_it(tmp_path, monkeypatch):
    """Panel 7 (Kimi): one-shot facts returned the full answer, then the round limit's forced wrap-up writes a shorter
    text that replaces it. The displaced answer reaches the room first; the forced text is what is delivered."""
    from ouroboros.delivery_facts import FACTS_NOTED_CONTROL

    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    shown = []
    limit_ctx.emit_progress = lambda text, **_kw: shown.append(text)
    report = "Full report: three findings, each with its evidence and the fix applied."
    candidate = loop._replace_delivery_candidate(registry, limit_ctx, trace, report, control="candidate")
    candidate.finalization_control = FACTS_NOTED_CONTROL  # what delivery_facts.note_delivery_facts leaves
    monkeypatch.setattr(loop, "call_llm_with_retry",
                        lambda *_a, **_k: ({"role": "assistant", "content": "Done, see above."}, 0.0))

    text, _usage, _trace = loop._handle_round_limit(limit_ctx)

    assert text.startswith("Done, see above.") and shown == [report]
    assert registry._ctx._delivery_candidate.full_text == text


@pytest.mark.parametrize("denied", [True, False], ids=["denial", "ordinary"])
def test_a_received_codex_denial_buys_the_two_attempt_forced_rail_no_second_send(tmp_path, monkeypatch, denied):
    from ouroboros.llm_claudexor import CODEX_CONTENT_POLICY_DENIED, CODEX_CONTENT_POLICY_DISPLAY

    loop, _registry, ctx, _frame = _forced_test_context(tmp_path)
    calls = 0

    def refused(*_args, **_kwargs):  # what a classified refusal leaves: this attempt's kind stamped, no reply
        nonlocal calls
        calls += 1
        ctx.accumulated_usage["_last_llm_error_kind"] = CODEX_CONTENT_POLICY_DENIED if denied else "bad_request"
        return None, 0.0

    drain = loop._drain_forced_owner_directives
    monkeypatch.setattr(loop, "call_llm_with_retry", refused)
    monkeypatch.setattr(loop, "_drain_forced_owner_directives", lambda *a, **k: (drain(*a, **k), "carried")[1])  # a late context-only row
    text, usage, _trace = loop._forced_final_answer(
        ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit")
    assert calls == (1 if denied else 2)  # the ordinary kind keeps today's refresh
    assert text == "fallback"
    assert (CODEX_CONTENT_POLICY_DISPLAY in usage.get("terminal_host_notice", "")) is denied


def _seed_work_reply_rows(root, *texts, start=0):
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address
    from ouroboros.owner_relay import owner_row_identity

    out = []
    for idx, text in enumerate(texts, start=start):
        row = {
            "chat_id": 1, "direction": "in", "ts": f"2026-11-24T12:{idx:02d}:00Z",
            "text": text, "client_message_id": f"wr-msg-{idx}", "attachments": [],
        }
        dialogue_store.append(root, "chat", row)
        out.append((row, format_address(owner_row_identity(row))))
    return out


@pytest.mark.parametrize("mode", ["fresh_answer", "retained_sha256"])
def test_forced_valid_completion_dispatches_exact_work_reply(tmp_path, monkeypatch, mode):
    """A genuinely selected JSON-text completion at the forced boundary returns its exact keyed work_reply via
    send_user_message, whatever an older transcript made the model put into ``acceptance_subject``."""
    from ouroboros.loop_messages import _record_owner_directive
    from ouroboros.owner_relay import owner_quote, write_relay
    from supervisor.terminal_delivery import pending_deliveries

    loop, registry, ctx, trace = _forced_test_context(tmp_path, incoming=queue.Queue())
    ctx.tool_schemas = registry.schemas()
    registry._ctx.current_chat_id = 1
    registry._ctx.event_queue = ctx.event_queue = queue.Queue()
    _record_owner_directive(registry._ctx, source="initial_user", content="Deliver verified report.", msg_id="init")

    (row1, addr1), (row2, addr2), (row_tell, addr_tell) = _seed_work_reply_rows(
        tmp_path, "Can you answer this Reply?", "Leave this second Reply open", "Forwarded by teller",
    )
    r1, r2, rtell = f"work-reply:{addr1}", f"work-reply:{addr2}", f"tell:{addr_tell}"
    for rid, row, addr, is_wr in ((r1, row1, addr1, True), (r2, row2, addr2, True), (rtell, row_tell, addr_tell, False)):
        write_relay(
            tmp_path, ctx.task_id, relay_id=rid, note="" if is_wr else "teller", chat_id=1,
            teller_task_id="" if is_wr else "teller-1", quotes=[owner_quote(tmp_path, row, address=addr)],
            canonical_root=tmp_path, work_reply=is_wr,
        )

    retained = None
    if mode == "fresh_answer":
        from ouroboros.cancel_intents import STOP_POLICY_FINALIZE, active_intent, request_cancel
        from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
        from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message
        from ouroboros.task_results import write_task_result
        from supervisor.owner_stop import owner_stop_control_id

        write_task_result(tmp_path, ctx.task_id, "running", chat_id=1, root_task_id=ctx.task_id)
        intent = request_cancel(tmp_path, ctx.task_id, requested_stop_policy=STOP_POLICY_FINALIZE)
        write_owner_message(
            tmp_path, REASON_OWNER_REQUESTED_FINALIZATION, ctx.task_id,
            msg_id=owner_stop_control_id(intent), kind=KIND_FINALIZE_NOW,
        )
    else:
        loop._drain_forced_owner_directives(ctx, trace)
        retained = loop._replace_delivery_candidate(
            registry, ctx, trace, "Retained verified report.", control="awaiting_control",
        )
        registry._ctx._delivery_control_required = True

    def _reply(_llm, _messages, *_a, **_kw):
        payload = {
            "action": "finish",
            **({"answer": "Fresh verified report."} if mode == "fresh_answer" else {"answer_sha256": retained.content_sha256}),
            "acceptance_subject": {"owner_source_sha256": "not-the-observed-owner-source", "material_tool_indices": [99]},
            "relay_replies": {r1: "Exact answer to first Reply", rtell: "Must not steal tell_task"},
        }
        return {"role": "assistant", "content": json.dumps(payload)}, 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", _reply)
    text, usage, returned_trace = loop._forced_final_answer(
        ctx, prompt="[ROUND_LIMIT]", fallback_text="host fallback", reason_code="round_limit",
    )
    if mode == "fresh_answer":
        assert active_intent(tmp_path, ctx.task_id).get("control_drained_at")
        assert not returned_trace.get("_forced_direct_stop_now") and not hasattr(registry._ctx, "_forced_direct_stop_now")

    assert text == ("Fresh verified report." if mode == "fresh_answer" else "Retained verified report.")
    assert usage["terminal_origin"] == "model_final" and usage.get("owner_message_sent") is True
    assert returned_trace["forced_completion_request"]["status"] == "selected"
    assert returned_trace["delivery_candidate"]["degraded"] is True
    assert returned_trace["delivery_candidate"]["degraded_reason"] == "round_limit"
    assert returned_trace["delivery_candidate"]["acceptance_binding"]["authoritative"] is False
    assert not any("invalid delivery-control object" in str(n) for n in returned_trace.get("reasoning_notes", []))

    sent = [
        e for e in iter(lambda: ctx.event_queue.get_nowait() if not ctx.event_queue.empty() else None, None)
        if e.get("type") == "send_message" and not e.get("is_progress")
    ]
    assert len(sent) == 1
    [event] = sent
    assert (
        event["chat_id"], event["system_type"], event["progress_meta"]["reply_to_relay"],
        event["progress_meta"]["reply_to"]["address"], event["text"],
    ) == (1, "relay_reply", r1, addr1, "Exact answer to first Reply")
    assert event.get("delivery_id")
    assert [row["delivery_id"] for row in pending_deliveries(tmp_path)] == [event["delivery_id"]]
    by_relay = {row["relay_id"]: row for row in returned_trace["forced_work_replies"]}
    assert set(by_relay) == {r1, rtell}
    assert by_relay[r1]["status"] == "ok" and by_relay[r1]["code"] == "OK"
    if "delivery_id" in by_relay[r1]:
        assert by_relay[r1]["delivery_id"] == event["delivery_id"]
    assert by_relay[rtell] == {
        "relay_id": rtell, "status": "blocked", "code": "ACCESS_BLOCKED", "reason_code": "RELAY_RETURN_UNRESOLVED",
    }
    assert set(registry._ctx._open_relays) == {r2, rtell}


@pytest.mark.parametrize("case", [
    "duplicate_key_refused", "invalid_argument_refused",
    "mailbox_stop_before_call", "mailbox_stop_after_call", "presence_stop_now",
])
def test_forced_refused_or_stopped_completion_never_dispatches_work_reply(tmp_path, monkeypatch, case):
    """Refused outer completion requests and immediate Stop never dispatch a staged work_reply and leave open Replies untouched."""
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, KIND_OWNER_TEXT, write_owner_message
    from ouroboros.owner_relay import owner_quote, write_relay
    from ouroboros.task_results import write_task_result
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN
    from supervisor.terminal_delivery import pending_deliveries

    loop, registry, ctx, trace = _forced_test_context(tmp_path, incoming=queue.Queue())
    ctx.tool_schemas = registry.schemas()
    registry._ctx.current_chat_id = 1
    registry._ctx.event_queue = ctx.event_queue = queue.Queue()
    [(row, addr)] = _seed_work_reply_rows(tmp_path, f"Question for {case}")
    r1 = f"work-reply:{addr}"
    write_relay(
        tmp_path, ctx.task_id, relay_id=r1, note="", chat_id=1, teller_task_id="",
        quotes=[owner_quote(tmp_path, row, address=addr)], canonical_root=tmp_path, work_reply=True,
    )

    kept = None
    calls = 0
    prepared = False
    prompt = "[ROUND_LIMIT]"
    if case == "duplicate_key_refused":
        loop._drain_forced_owner_directives(ctx, trace)
        kept = _arm_latch_with_candidate(loop, registry, ctx, trace)
        body = f'{{"action":"finish","action":"stop","answer":"Bad","relay_replies":{{"{r1}":"Leak"}}}}'
        monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: ({"role": "assistant", "content": body}, 0.0))
    elif case == "invalid_argument_refused":
        body = json.dumps({
            "action": "finish", "answer": "Try", "about_work": "unconfirmed", "relay_replies": {r1: "Leak"},
        })
        monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: ({"role": "assistant", "content": body}, 0.0))
    elif case == "mailbox_stop_before_call":
        write_owner_message(
            tmp_path, REASON_OWNER_STOPPED_DIRECT_TURN, ctx.task_id, msg_id="stop-ctrl-before", kind=KIND_FINALIZE_NOW,
        )
        prompt = loop._prepare_forced_prompt(ctx, "[BUDGET_LIMIT]", trace)
        prepared = True
        assert "stop-ctrl-before" in ctx.owner_msg_seen and trace.get("_forced_direct_stop_now") is True
        assert ctx._forced_direct_stop_now is True and not hasattr(registry._ctx, "_forced_direct_stop_now")
        write_owner_message(tmp_path, "Unrelated later note", ctx.task_id, msg_id="note-after-stop", kind=KIND_OWNER_TEXT)
        monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: pytest.fail("Stop sent a forced model call"))
    elif case == "mailbox_stop_after_call":
        def _stop_during_call(*_a, **_k):
            nonlocal calls
            calls += 1
            write_owner_message(tmp_path, REASON_OWNER_STOPPED_DIRECT_TURN, ctx.task_id, kind=KIND_FINALIZE_NOW)
            write_owner_message(tmp_path, "Simultaneous late note", ctx.task_id, kind=KIND_OWNER_TEXT)
            return {"role": "assistant", "content": json.dumps({
                "action": "finish", "answer": "Draft before stop",
                "relay_replies": {r1: "Must not send on Stop"},
            })}, 0.0

        monkeypatch.setattr(loop, "call_llm_with_retry", _stop_during_call)
    else:
        write_task_result(tmp_path, ctx.task_id, "running", chat_id=1, root_task_id=ctx.task_id)
        registry._ctx.model_wait_context = SimpleNamespace(
            task={"_presence_turn": True}, worker_slot_held=False, task_id=ctx.task_id, canonical_root=tmp_path,
        )
        monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: (
            request_cancel(tmp_path, ctx.task_id, reason="owner_stop", source="owner_ui") and None
            or {"role": "assistant", "content": json.dumps({
                "action": "finish", "answer": "Draft before stop",
                "relay_replies": {r1: "Must not send on Stop"},
            })}, 0.0,
        ))

    text, usage, out_trace = loop._forced_final_answer(
        ctx, prompt=prompt, fallback_text="Host fallback.", reason_code="round_limit", _prompt_prepared=prepared,
    )
    if case == "duplicate_key_refused":
        assert text.startswith(kept.full_text) and out_trace["forced_completion_request"]["status"] == "refused"
        assert any("invalid delivery-control object" in str(n) for n in out_trace.get("reasoning_notes", []))
    elif case == "invalid_argument_refused":
        assert text == "Host fallback." and out_trace["forced_completion_request"]["status"] == "refused"
    elif case == "mailbox_stop_before_call":
        assert "note-after-stop" in ctx.owner_msg_seen and out_trace.get("_forced_direct_stop_now") is True
        assert text == "⏹ The owner stopped this chat turn; no further work was done."
        assert usage["reason_code"] == "owner_requested_finalization"
        assert out_trace["forced_finalization"]["source"] == "owner_stopped_direct_turn"
        assert registry._ctx._skip_post_task_synthesis is True
    else:
        if case == "mailbox_stop_after_call":
            assert calls == 1 and registry._ctx._skip_post_task_synthesis is True
        assert text == "Draft before stop" and usage["reason_code"] == "owner_requested_finalization"
    assert "forced_work_replies" not in out_trace and getattr(registry._ctx, "_forced_work_replies_pending", None) is None
    assert set(registry._ctx._open_relays) == {r1}
    sent = [
        e for e in iter(lambda: ctx.event_queue.get_nowait() if not ctx.event_queue.empty() else None, None)
        if e.get("type") == "send_message" and not e.get("is_progress")
    ]
    assert not sent and not registry._ctx.pending_events and not pending_deliveries(tmp_path)

    if case in {"mailbox_stop_before_call", "mailbox_stop_after_call"}:
        from tests.test_loop_acceptance_gate import _seed_acceptance_root

        assert not hasattr(registry._ctx, "_forced_direct_stop_now")
        _seed_acceptance_root(tmp_path, "parent2", SimpleNamespace())
        loop._reset_turn_state(registry._ctx)
        registry._ctx.task_id = "parent2"
        registry._ctx.task_metadata = {"budget_drive_root": str(tmp_path), "root_task_id": "parent2"}
        registry._ctx._skip_post_task_synthesis = False
        registry._ctx._open_relays = {}
        [(next_row, next_addr)] = _seed_work_reply_rows(tmp_path, f"Next turn Reply after {case}", start=1)
        r_next = f"work-reply:{next_addr}"
        write_relay(
            tmp_path, "parent2", relay_id=r_next, note="", chat_id=1, teller_task_id="",
            quotes=[owner_quote(tmp_path, next_row, address=next_addr)], canonical_root=tmp_path, work_reply=True,
        )
        next_trace = {"tool_calls": [], "reasoning_notes": []}
        next_ctx = loop._RoundLimitContext(
            [{"role": "user", "content": "next independent turn"}], SimpleNamespace(), "test-model", "medium",
            1, tmp_path / "logs", "parent2", 2, queue.Queue(), {}, "", False, 10,
            drive_root=tmp_path, incoming_messages=queue.Queue(), owner_msg_seen=set(), tool_schemas=registry.schemas(),
        )
        loop._finalize_limit_ctx(next_ctx, registry, next_trace)
        registry._ctx.event_queue = next_ctx.event_queue
        loop._initialize_owner_directives(registry._ctx, next_ctx.messages)
        next_calls = 0

        def _healthy_turn(*_a, **_k):
            nonlocal next_calls
            next_calls += 1
            return {"role": "assistant", "content": json.dumps({
                "action": "finish", "answer": "Healthy next turn.",
                "relay_replies": {r_next: "Healthy next Reply"},
            })}, 0.0

        monkeypatch.setattr(loop, "call_llm_with_retry", _healthy_turn)
        next_text, next_usage, next_out_trace = loop._forced_final_answer(
            next_ctx, prompt="[ROUND_LIMIT]", fallback_text="Host fallback.", reason_code="round_limit",
        )
        assert next_calls == 1 and next_text == "Healthy next turn."
        assert next_usage["reason_code"] == "round_limit" and next_usage["terminal_origin"] == "model_final"
        assert not next_out_trace.get("_forced_direct_stop_now")
        assert next_out_trace["forced_finalization"]["source"] == "model"
        assert [row["status"] for row in next_out_trace["forced_work_replies"]] == ["ok"]
        assert not registry._ctx._open_relays
