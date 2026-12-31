"""Focused truth/transport/runtime tests for managed skill publication."""

from __future__ import annotations

import dataclasses
import json
import time
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.skill_publish_result import (
    SKILL_PUBLISH_TARGET_METADATA_KEY,
    apply_skill_publish_receipt_veto,
    extract_skill_publish_result_metadata,
    serialize_skill_publish_result,
    validate_skill_publish_receipt,
)
from ouroboros.skill_publish_scanner import SecretFinding
from ouroboros.tool_capabilities import FOREGROUND_MUTATIVE_TOOLS, tool_result_limit

SNAPSHOT_HASH = "a" * 64
RULESET_SHA256 = "b" * 64
REPOSITORY = "OuroborosHub/OuroborosHub"


def _receipt(*, skill: str = "demo", repository: str = REPOSITORY, number: int = 17):
    return {
        "kind": "github_pull_request",
        "repository": repository,
        "url": f"https://github.com/{repository}/pull/{number}",
        "number": number,
        "skill": skill,
        "snapshot_hash": SNAPSHOT_HASH,
        "ruleset_sha256": RULESET_SHA256,
    }


def _success_result(*, skill: str = "demo", repository: str = REPOSITORY) -> str:
    receipt = _receipt(skill=skill, repository=repository)
    return serialize_skill_publish_result(
        ok=True,
        status="pr_opened",
        reason_code="",
        skill=skill,
        snapshot_hash=SNAPSHOT_HASH,
        scanner={
            "engine": "betterleaks",
            "version": "1.10.1",
            "ruleset_sha256": RULESET_SHA256,
        },
        completed_stage="pr_opened",
        completed_effects=[
            {"stage": "branch_created", "kind": "branch", "branch": "submit/demo-v1"},
            {"stage": "commit_created", "kind": "commit", "commit_sha": "c" * 40},
            {"stage": "pr_opened", "kind": "pull_request"},
        ],
        receipt=receipt,
        expected_repository=repository,
    )


def _failed_result(*, skill: str = "demo", status: str = "scanner_blocked",
                   completed_stage: str = "local_preflight", reason_code: str = "scanner_high_confidence") -> str:
    return serialize_skill_publish_result(
        ok=False,
        status=status,
        reason_code=reason_code,
        skill=skill,
        snapshot_hash=SNAPSHOT_HASH,
        scanner={
            "engine": "betterleaks",
            "version": "1.10.1",
            "ruleset_sha256": RULESET_SHA256,
        },
        completed_stage=completed_stage,
        completed_effects=[],
        blocker_count=1,
        repair_hint="Remove the finding and run a fresh skill review.",
    )


def _task(*, task_type: str = "skill_publish", skill: str = "demo", repository: str = REPOSITORY):
    return {
        "type": task_type,
        "metadata": {
            SKILL_PUBLISH_TARGET_METADATA_KEY: {
                "skill": skill,
                "repository": repository,
            },
        },
    }


def _loop_outcome(objective_status: str):
    return {
        "outcome_axes": {
            "execution": {"status": "ok", "reason_code": "final_message"},
            "objective": {
                "status": objective_status,
                "source": "task_acceptance_review" if objective_status != "not_evaluated" else "none",
            },
        },
    }


def _trace_call(result: str, *, is_error: bool = False):
    metadata = extract_skill_publish_result_metadata(result)
    return {
        "tool": "submit_skill_to_hub",
        "is_error": is_error,
        "status": "tool_reported_failure" if is_error else "ok",
        **metadata,
    }


def test_real_pr_receipt_survives_missing_scanner_evidence_and_keeps_advice():
    receipt = {**_receipt(), "ruleset_sha256": ""}
    encoded = serialize_skill_publish_result(
        ok=True, status="pr_opened", reason_code="", skill="demo",
        snapshot_hash=SNAPSHOT_HASH, scanner={"engine": "betterleaks"},
        completed_stage="pr_opened", receipt=receipt, expected_repository=REPOSITORY,
        extra_fields={
            "safety_advisory": True, "scanner_status": "scanner_error",
            "scanner_errors": "scanner_missing: Original repair hint",
            "review_status": "blockers", "review_stale": True,
            "reviewed_content_hash": "c" * 64,
        },
    )
    call = _trace_call(encoded)
    assert call["skill_publish_receipt"] == receipt
    attempt = call["skill_publish_attempt"]
    assert attempt["scanner_status"] == "scanner_error"
    assert attempt["scanner_errors"] == "scanner_missing: Original repair hint"
    assert attempt["review_status"] == "blockers" and attempt["review_stale"] is True
    assert attempt["reviewed_content_hash"] == "c" * 64
    outcome = _loop_outcome("pass")
    apply_skill_publish_receipt_veto(outcome, _task(), {"tool_calls": [call]})
    assert outcome["outcome_axes"]["objective"]["status"] == "pass"
    assert validate_skill_publish_receipt(
        receipt, expected_repository="other/repo", expected_snapshot_hash=SNAPSHOT_HASH,
    ) is None
    assert validate_skill_publish_receipt(
        receipt, expected_repository=REPOSITORY, expected_snapshot_hash="d" * 64,
    ) is None


@pytest.mark.parametrize(("success", "safety_note"), [
    (False, ""),
    (True, "⚠️ SAFETY_WARNING: allowed with a warning."),
])
def test_registry_notes_preserve_publication_trace_metadata(tmp_path, monkeypatch, safety_note, success):
    from ouroboros import safety
    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.tools.registry import ToolRegistry

    payload = json.loads(_success_result() if success else _failed_result(status="partial"))
    if not success:
        payload.update(
            reason_code="fork_sync_failed", completed_stage="fork_ready",
            error_detail="⚠️ GH_ERROR: denied (HTTP 403)",
            github_status=403, github_operation="merge-upstream",
        )
    # JSON escapes this literal boundary inside a value; it remains producer data.
    payload["repair_hint"] = "Read the cause, including quoted text:\n\n⚠️ not a host note."
    encoded = json.dumps(payload)
    skill_dir = tmp_path / "skills" / "external" / "demo"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo\nversion: 1.0.0\ndescription: fixture\n---\nFixture.\n",
        encoding="utf-8",
    )
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_kw: (True, safety_note))
    registry.override_handler(
        "submit_skill_to_hub", lambda _ctx, _resolved_binding=None, **_args: encoded,
    )

    result = registry.execute_result("submit_skill_to_hub", {
        "skill": "demo", "confirm_public_submission": True,
    })
    assert result.text == encoded + ("\n\n" + safety_note if safety_note else "")
    trace = _typed_result_metadata(
        "submit_skill_to_hub", result.text, is_error=not success, tool_result=result,
    )
    assert trace["skill_publish_attempt"] == extract_skill_publish_result_metadata(encoded)["skill_publish_attempt"]
    if success:
        assert trace["skill_publish_receipt"] == _receipt()
    else:
        assert trace["skill_publish_attempt"]["github_status"] == 403
        assert trace["skill_publish_attempt"]["github_operation"] == "merge-upstream"
        assert trace["skill_publish_attempt"]["error_detail"] == payload["error_detail"]
        assert "skill_publish_receipt" not in trace


@pytest.mark.parametrize("corrupt", [
    lambda text: text[:-1] + ',"ok":false}',
    lambda text: text.replace('"engine":"betterleaks"', '"engine":"betterleaks","engine":"other"'),
    lambda text: text + " trailing junk",
])
def test_host_note_does_not_make_invalid_publication_json_valid(corrupt):
    assert extract_skill_publish_result_metadata(
        corrupt(_success_result()) + "\n\n⚠️ SAFETY_WARNING: allowed with a warning."
    ) == {}


def test_bounded_result_is_deterministic_parseable_and_exact_about_omissions():
    candidate = "candidate-value-must-never-be-visible"
    findings = [
        {
            "path": f"payload/{index:04d}-" + "x" * 500,
            "line": index + 1,
            "detector": "generic-password-" + "d" * 200,
            "confidence": "medium",
            "reason": "safe reason " + "r" * 500,
            "verification": "not_attempted",
            "disposition": "warning",
            "column": 2,
            "rule_id": "obsolete-rule-id",
            "classification": "obsolete-warning",
            "match": candidate,
            "raw": {"secret": candidate},
        }
        for index in range(600)
    ]
    kwargs = {
        "ok": False,
        "status": "scanner_blocked",
        "reason_code": "scanner_high_confidence",
        "skill": "demo",
        "snapshot_hash": SNAPSHOT_HASH,
        "scanner": {
            "engine": "betterleaks",
            "version": "1.10.1",
            "ruleset_sha256": RULESET_SHA256,
            "raw_config": candidate,
        },
        "completed_stage": "commit_created",
        "completed_effects": [
            {
                "stage": "branch_created",
                "kind": "branch",
                "branch": "b" * 600,
                "unredacted": candidate,
            },
            {"stage": "commit_created", "kind": "commit", "commit_sha": "c" * 64},
        ],
        "findings": findings,
        "blocker_count": 3,
        "warning_count": 597,
        "audited_false_positive_count": 9,
        "repair_hint": "repair " + "h" * 2000,
    }

    encoded = serialize_skill_publish_result(**kwargs)
    reversed_encoded = serialize_skill_publish_result(**{**kwargs, "findings": list(reversed(findings))})
    assert encoded == reversed_encoded
    assert len(encoded) < tool_result_limit("submit_skill_to_hub")
    parsed = json.loads(encoded)
    assert parsed["omitted_count"] == len(findings) - len(parsed["findings"])
    assert parsed["omitted_count"] > 0
    assert candidate not in encoded
    assert all(
        set(row)
        == {
            "path",
            "line",
            "detector",
            "confidence",
            "reason",
            "verification",
            "disposition",
        }
        for row in parsed["findings"]
    )
    assert [row["stage"] for row in parsed["completed_effects"]] == [
        "branch_created",
        "commit_created",
    ]
    assert len(parsed["repair_hint"]) == 600


def test_bounded_result_keeps_blockers_ahead_of_nonblocking_findings():
    base = {
        "line": 1,
        "detector": "provider-key",
        "confidence": "high",
        "reason": "Scanner finding requires review before publication.",
        "verification": "not_attempted",
    }
    findings = [
        {
            **base,
            "path": f"fixtures/{index:03d}/" + "x" * 250,
            "disposition": "audited_false_positive",
        }
        for index in range(160)
    ]
    findings.append(
        {
            **base,
            "path": "payload/real-blocker.txt",
            "disposition": "blocker",
        }
    )
    parsed = json.loads(
        serialize_skill_publish_result(
            ok=False,
            status="scanner_blocked",
            reason_code="scanner_high_confidence",
            skill="demo",
            findings=findings,
            blocker_count=1,
            audited_false_positive_count=160,
        )
    )
    assert parsed["omitted_count"] > 0
    assert parsed["findings"][0]["disposition"] == "blocker"
    assert any(row["path"] == "payload/real-blocker.txt" for row in parsed["findings"])


def test_result_finding_vocabulary_matches_scanner_and_preserves_audited_high():
    finding = SecretFinding(
        path="fixtures/provider.txt",
        line=7,
        detector="provider-key",
        confidence="high",
        reason="Inline allowance was surfaced by the audit pass.",
        verification="not_attempted",
        disposition="audited_false_positive",
    )

    encoded = serialize_skill_publish_result(
        ok=False,
        status="scanner_findings",
        reason_code="scanner_findings",
        skill="demo",
        findings=[dataclasses.asdict(finding)],
        blocker_count=0,
        audited_false_positive_count=1,
    )

    row = json.loads(encoded)["findings"][0]
    assert set(row) == set(dataclasses.asdict(finding))
    assert row["confidence"] == "high"
    assert row["disposition"] == "audited_false_positive"
    assert "column" not in row
    assert "rule_id" not in row
    assert "classification" not in row


def test_success_has_one_nested_authority_and_no_top_level_pr_aliases():
    parsed = json.loads(_success_result())
    assert parsed["ok"] is True
    assert parsed["status"] == "pr_opened"
    assert parsed["receipt"] == _receipt()
    assert not ({"url", "number", "pr_url", "pr_number", "pr_opened"} & set(parsed))


@pytest.mark.parametrize(
    ("changes", "expected_repository"),
    [
        ({"url": "http://github.com/OuroborosHub/OuroborosHub/pull/17"}, REPOSITORY),
        ({"url": "https://github.com/OuroborosHub/OuroborosHub/issues/17"}, REPOSITORY),
        ({"snapshot_hash": SNAPSHOT_HASH + "c"}, REPOSITORY),
        ({}, "different/repository"),
    ],
)
def test_receipt_rejects_wrong_host_repo_path_number_or_empty_text(changes, expected_repository):
    receipt = {**_receipt(), **changes}
    assert (
        validate_skill_publish_receipt(
            receipt,
            expected_repository=expected_repository,
            expected_skill="demo",
        )
        is None
    )


def test_receipt_validation_is_case_insensitive_only_for_repository():
    receipt = _receipt(repository="OuroborosHub/OuroborosHub")
    assert (
        validate_skill_publish_receipt(
            receipt,
            expected_repository="ouroboroshub/ouroboroshub",
            expected_skill="demo",
        )
        is not None
    )
    assert (
        validate_skill_publish_receipt(
            receipt,
            expected_repository=REPOSITORY,
            expected_skill="DEMO",
        )
        is None
    )


def test_canonical_unicode_skill_identifier_is_preserved_and_matches_exactly():
    skill = "навык"
    receipt = _receipt(skill=skill)
    encoded = serialize_skill_publish_result(
        ok=True,
        status="pr_opened",
        reason_code="",
        skill=skill,
        snapshot_hash=SNAPSHOT_HASH,
        scanner={
            "engine": "betterleaks",
            "version": "1.10.1",
            "ruleset_sha256": RULESET_SHA256,
        },
        completed_stage="pr_opened",
        receipt=receipt,
        expected_repository=REPOSITORY,
    )
    assert json.loads(encoded)["skill"] == skill
    assert extract_skill_publish_result_metadata(encoded)["skill_publish_receipt"]["skill"] == skill


def test_overlong_skill_identity_is_rejected_instead_of_prefix_truncated():
    with pytest.raises(ValueError, match="invalid skill"):
        serialize_skill_publish_result(
            ok=False,
            status="blocked",
            reason_code="invalid_skill",
            skill="x" * 65,
        )


def test_metadata_is_extracted_from_full_result_before_visible_head_truncation(tmp_path):
    from ouroboros.loop_tool_execution import _extract_result_metadata
    from tests._tool_result_delivery_shared import deliver, delivery_ctx, measured_fit, result_row

    payload = json.loads(_success_result())
    receipt = payload.pop("receipt")
    payload["ignored_padding"] = "x" * (tool_result_limit("submit_skill_to_hub") + 5000)
    payload["receipt"] = receipt
    full = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    # The actor's view in a small measured frame omits most of the padding; the
    # metadata is read from the FULL result, never from the view, and reaches the trace.
    metadata = _extract_result_metadata("submit_skill_to_hub", full, False)
    messages, trace = deliver(
        delivery_ctx(tmp_path), [result_row("publish", "submit_skill_to_hub", full, meta=metadata)],
        measured_fit(window=16_000, reserve=1_000))
    visible, call = messages[0]["content"], trace["tool_calls"][0]
    assert call["result_partial"] is True
    assert len(visible) < len(full) and "x" * 10_000 not in visible
    assert call["skill_publish_receipt"]["url"] == receipt["url"]
    assert call["skill_publish_attempt"]["completed_stage"] == "pr_opened"


def test_typed_failed_publish_is_delivered_to_the_next_llm_turn():
    from ouroboros.loop_tool_execution import (
        _extract_result_metadata,
        _typed_execution_failure,
        process_tool_results,
    )
    from ouroboros.tools.tool_result import LegacyTextResultAdapter

    result = _failed_result()
    typed = LegacyTextResultAdapter.from_text("submit_skill_to_hub", result)
    is_error = _typed_execution_failure(True, typed)
    assert is_error is True
    result_meta = _extract_result_metadata("submit_skill_to_hub", result, is_error)
    messages: list = []
    trace = {"tool_calls": []}
    errors = process_tool_results(
        [
            {
                "tool_call_id": "publish-1",
                "fn_name": "submit_skill_to_hub",
                "result": result,
                "is_error": is_error,
                "tool_args": {"skill": "demo"},
                "args_for_log": {"skill": "demo"},
                "is_code_tool": False,
                "result_meta": result_meta,
                "tool_result": typed,
            }
        ],
        messages,
        trace,
        emit_progress=lambda _message, *, incident=None: None,
    )

    assert errors == 1
    assert [{k: v for k, v in row.items() if k != "_tool_result_record"} for row in messages] == [
        {"role": "tool", "tool_call_id": "publish-1", "content": result}]
    assert messages[0]["_tool_result_record"]["facts"]["is_error"] is True
    assert trace["tool_calls"][0]["status"] == "tool_reported_failure"
    assert trace["tool_calls"][0]["skill_publish_attempt"]["status"] == "scanner_blocked"


@pytest.mark.parametrize("tool", ["skill_preflight", "ext_1_demo_diagnostic"])
def test_unrelated_json_ok_false_keeps_current_nonblocking_execution_semantics(tool):
    from ouroboros.loop_tool_execution import _extract_result_metadata
    from ouroboros.outcomes import derive_loop_outcome

    result = '{"ok":false,"error":"diagnostic finding"}'
    metadata = _extract_result_metadata(tool, result, True)
    assert metadata == {"status": "tool_reported_failure"}
    outcome = derive_loop_outcome(
        "Diagnostic reported.",
        {},
        {
            "tool_calls": [
                {
                    "tool": tool,
                    "is_error": True,
                    "result": result,
                    **metadata,
                }
            ]
        },
    )
    assert outcome["outcome_axes"]["execution"]["status"] == "ok"
    assert outcome["outcome_axes"]["objective"]["status"] == "not_evaluated"


@pytest.mark.parametrize("objective_status", ["pass", "best_effort"])
def test_absent_partial_or_wrong_target_receipt_demotes_only_success(objective_status):
    from ouroboros.outcomes import normalize_outcome_axes

    partial = _trace_call(_failed_result(), is_error=True)
    wrong_skill = _trace_call(_success_result(skill="other"))
    wrong_repository = _trace_call(_success_result(repository="other/repository"))

    for trace in (
        {"tool_calls": []},
        {"tool_calls": [partial]},
        {"tool_calls": [wrong_skill]},
        {"tool_calls": [wrong_repository]},
    ):
        outcome = _loop_outcome(objective_status)
        returned = apply_skill_publish_receipt_veto(outcome, _task(), trace)
        assert returned is outcome
        objective = outcome["outcome_axes"]["objective"]
        assert objective["status"] == "fail"
        assert objective["source"] == "result_review"
        assert objective["outcome_tier"] == "blocked_with_evidence"
        assert objective["receipt_veto"]["reason"] == objective["reason"]
        normalized = normalize_outcome_axes({"outcome_axes": outcome["outcome_axes"]})
        assert normalized["objective"]["status"] == "fail"
        assert normalized["objective"]["receipt_veto"] == objective["receipt_veto"]


def test_later_valid_same_skill_receipt_wins_without_erasing_earlier_attempt():
    earlier = _trace_call(_failed_result(), is_error=True)
    later = _trace_call(_success_result())
    trace = {"tool_calls": [earlier, later]}
    outcome = _loop_outcome("pass")

    apply_skill_publish_receipt_veto(outcome, _task(), trace)

    assert outcome["outcome_axes"]["objective"]["status"] == "pass"
    assert trace["tool_calls"][0]["is_error"] is True
    assert trace["tool_calls"][0]["skill_publish_attempt"]["status"] == "scanner_blocked"


def test_receipt_without_its_validated_attempt_metadata_cannot_satisfy_veto():
    outcome = _loop_outcome("pass")
    apply_skill_publish_receipt_veto(
        outcome,
        _task(),
        {
            "tool_calls": [
                {
                    "tool": "submit_skill_to_hub",
                    "is_error": False,
                    "skill_publish_receipt": _receipt(),
                }
            ]
        },
    )
    assert outcome["outcome_axes"]["objective"]["status"] == "fail"
    assert outcome["outcome_axes"]["objective"]["reason"] == "skill_publish_receipt_mismatch"


@pytest.mark.parametrize("objective_status", ["fail", "not_evaluated", "degraded"])
def test_valid_receipt_never_promotes_existing_objective(objective_status):
    outcome = _loop_outcome(objective_status)
    before = json.loads(json.dumps(outcome))
    apply_skill_publish_receipt_veto(
        outcome,
        _task(),
        {"tool_calls": [_trace_call(_success_result())]},
    )
    assert outcome == before


@pytest.mark.parametrize(("stage", "reason", "objective_status"), [
    ("local_preflight", "github_actor_unavailable", "pass"),
    ("local_preflight", "github_actor_unavailable", "fail"),
    ("local_preflight", "github_actor_unavailable", "not_evaluated"),
    ("fork_ready", "fork_sync_failed", "best_effort"),
    ("fork_ready", "fork_sync_failed", "degraded"),
])
def test_definite_pre_branch_failure_is_failed_even_when_review_degrades(objective_status, stage, reason):
    from ouroboros.outcomes import normalize_outcome_axes
    from ouroboros.project_dialogue import outcome_phase

    outcome = _loop_outcome(objective_status)
    review = {"status": "degraded", "reason": "quorum_unavailable"}
    outcome["outcome_axes"]["review"] = review
    trace = {"tool_calls": [_trace_call(_failed_result(completed_stage=stage, reason_code=reason))]}
    original_trace = json.loads(json.dumps(trace))
    apply_skill_publish_receipt_veto(outcome, _task(), trace)
    assert outcome["reason_code"] == "skill_publish_pr_not_created"
    assert outcome["outcome_axes"]["objective"]["status"] == "fail"
    assert outcome["outcome_axes"]["objective"]["receipt_veto"]["detail"].startswith("PR not created;")
    assert outcome["outcome_axes"]["review"] is review
    assert outcome["outcome_axes"]["execution"]["status"] == "ok"
    assert trace == original_trace
    record = {"status": "completed", **outcome}
    assert normalize_outcome_axes(record)["objective"]["status"] == "fail"
    assert outcome_phase(record, {}) == "error"


@pytest.mark.parametrize(("objective_status", "reverse", "stage", "reason"), [
    ("degraded", False, "fork_ready", "branch_create_failed"),
    ("degraded", False, "branch_created", "commit_failed"),
    ("fail", True, "fork_synced", "branch_create_failed"),
    ("fail", True, "pr_create_attempted", "pr_open_indeterminate"),
])
def test_an_unconfirmed_branch_or_pr_attempt_survives_other_pre_branch_failures(stage, reason, reverse, objective_status):
    outcome = _loop_outcome(objective_status)
    unknown = _trace_call(_failed_result(status="partial", completed_stage=stage, reason_code=reason))
    calls = [unknown, _trace_call(_failed_result())]
    if reverse:
        calls.reverse()
    apply_skill_publish_receipt_veto(outcome, _task(), {"tool_calls": calls})
    assert outcome["outcome_axes"]["objective"]["status"] == objective_status
    assert "receipt_veto" not in outcome["outcome_axes"]["objective"]


@pytest.mark.parametrize("reverse", [False, True])
def test_any_valid_same_target_receipt_preserves_degraded_review(reverse):
    calls = [_trace_call(_success_result()), _trace_call(_failed_result())]
    if reverse:
        calls.reverse()
    outcome = _loop_outcome("degraded")
    apply_skill_publish_receipt_veto(outcome, _task(), {"tool_calls": calls})
    assert outcome["outcome_axes"]["objective"]["status"] == "degraded"
    assert "reason_code" not in outcome


def test_ordinary_task_is_not_failed_by_a_publication_tool_attempt():
    outcome = _loop_outcome("degraded")
    apply_skill_publish_receipt_veto(outcome, _task(task_type="task"), {
        "tool_calls": [_trace_call(_failed_result())],
    })
    assert outcome["outcome_axes"]["objective"]["status"] == "degraded"


@pytest.mark.parametrize("task_type", ["task", "Skill_publish", ""])
def test_veto_activates_only_for_literal_skill_publish_type(task_type):
    outcome = _loop_outcome("pass")
    apply_skill_publish_receipt_veto(outcome, _task(task_type=task_type), {"tool_calls": []})
    assert outcome["outcome_axes"]["objective"]["status"] == "pass"


def test_foreground_publish_timeout_waits_until_fake_mutator_terminalizes(tmp_path):
    from ouroboros.loop_tool_execution import _execute_with_timeout

    assert FOREGROUND_MUTATIVE_TOOLS == frozenset({"submit_skill_to_hub", "write_file", "edit_text", "edit_batch", "apply_patch"})
    lifecycle: list[str] = []
    live_events: list = []

    def execute(_name, _args):
        lifecycle.append("running")
        time.sleep(0.05)
        lifecycle.append("terminal")
        return _failed_result(status="pr_open_indeterminate")

    from ouroboros.tools.tool_result import LegacyTextResultAdapter

    tools = SimpleNamespace(
        CODE_TOOLS=set(),
        _ctx=SimpleNamespace(
            event_queue=SimpleNamespace(put_nowait=lambda event: live_events.append(event)),
            task_metadata={},
        ),
        execute=execute,
        # The loop reads the typed dispatch seam (D02); adapt the text the way
        # the real registry adapts a legacy handler.
        execute_result=lambda name, args: LegacyTextResultAdapter.from_text(
            name, execute(name, args)
        ),
        get_schema_by_name=lambda _name: None,
    )
    logs = tmp_path / "logs"
    logs.mkdir()
    started = time.perf_counter()
    result = _execute_with_timeout(
        tools,
        {"id": "publish-call", "function": {"name": "submit_skill_to_hub", "arguments": "{}"}},
        logs,
        timeout_sec=0.001,
        task_id="task-publish",
    )
    elapsed = time.perf_counter() - started

    assert lifecycle == ["running", "terminal"]
    assert elapsed >= 0.04
    assert result["result"] == _failed_result(status="pr_open_indeterminate")
    payloads = [event.get("data") or {} for event in live_events]
    assert any(payload.get("type") == "tool_call_late" for payload in payloads)
    assert any(payload.get("terminal_wait") is True for payload in payloads)
    frozen = list(lifecycle)
    time.sleep(0.02)
    assert lifecycle == frozen


def test_api_preserves_literal_type_without_workspace_and_queue_gives_priority_zero(
    tmp_path,
    monkeypatch,
):
    import ouroboros.gateway.tasks as gateway_tasks
    import supervisor.queue as queue

    captured = {}

    def complete(task, **_kwargs):
        captured.update(task)
        return JSONResponse({"ok": True, "task_id": task["id"], "status": "scheduled"})

    monkeypatch.setattr(
        "supervisor.queue.reserve_task_admission",
        lambda *_args, **_kwargs: {"status": "reserved", "reason": ""},
    )
    monkeypatch.setattr(gateway_tasks, "prepare_task_drive", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("ouroboros.artifacts.stage_task_attachments", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(gateway_tasks, "_complete_api_task_admission", complete)

    repo = tmp_path / "repo"
    data = tmp_path / "data"
    repo.mkdir()
    data.mkdir()
    app = Starlette(routes=[Route("/api/tasks", endpoint=gateway_tasks.api_tasks_create, methods=["POST"])])
    app.state.repo_dir = repo
    app.state.drive_root = data
    payload = {
        "description": "Publish the selected skill.",
        "type": "skill_publish",
        "metadata": {
            SKILL_PUBLISH_TARGET_METADATA_KEY: {
                "skill": "demo",
                "repository": REPOSITORY,
            },
        },
    }

    response = TestClient(app).post("/api/tasks", json=payload)

    assert response.status_code == 200, response.text
    assert "workspace_root" not in payload
    assert captured["type"] == "skill_publish"
    assert captured["workspace_root"] == ""
    assert captured["task_contract"]["task_type"] == "skill_publish"
    assert (
        captured["metadata"][SKILL_PUBLISH_TARGET_METADATA_KEY]
        == payload["metadata"][SKILL_PUBLISH_TARGET_METADATA_KEY]
    )

    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(queue, "QUEUE_SEQ_COUNTER_REF", {"value": 0})
    monkeypatch.setattr(queue, "ADMISSION_RESERVATIONS", {})
    admitted = queue.enqueue_task(
        {
            "id": "queued-publish",
            "type": captured["type"],
            "metadata": captured["metadata"],
        }
    )
    assert admitted["type"] == "skill_publish"
    assert admitted["priority"] == 0
    assert admitted["task_contract"]["task_type"] == "skill_publish"


def test_pipeline_uses_leaf_veto(monkeypatch):
    import ouroboros.agent_task_pipeline as pipeline

    monkeypatch.setattr(pipeline, "_attach_host_mutation_projection", lambda *_args: None)
    monkeypatch.setattr(
        pipeline,
        "derive_loop_outcome",
        lambda *_args: _loop_outcome("pass"),
    )
    outcome = pipeline._derive_host_bound_loop_outcome(
        SimpleNamespace(),
        _task(),
        "done",
        {},
        {"tool_calls": []},
    )
    assert outcome["outcome_axes"]["objective"]["status"] == "fail"


def test_destination_comparison_is_typed_bounded_and_reaches_the_attempt_record():
    """Rows beyond the envelope's share are counted, never silently dropped; a malformed comparison is
    refused; the trace keeps the state, the decision value and the mind's rationale."""
    rows = [{"path": f"skills/demo/f{index}.py", "effect": "replaced", "upstream": "changed_since_base"}
            for index in range(25)]
    comparison = {"state": "decision_required", "destination_state": "D" * 64, "head_commit": "1" * 40,
                  "base_commit": "", "base_reason": "no_install_record", "base_version": "",
                  "metadata_path": "entries/demo.json", "paths": rows,
                  "fields": [{"field": "description", "change": "replaced", "upstream": "unknown"}],
                  "artifact": {"root": "artifact_store", "path": "skill-publish-comparison-demo.md",
                               "sha256": "e" * 64, "bytes": 10}}
    envelope = json.loads(serialize_skill_publish_result(
        ok=False, status="blocked", reason_code="destination_decision_required", skill="demo",
        destination_comparison=comparison, extra_fields={"replacement_rationale": "why"}))
    shown = envelope["destination_comparison"]
    assert (len(shown["paths"]), shown["omitted_paths"], shown["omitted_fields"]) == (20, 5, 0)
    assert shown["destination_state"] == "d" * 64 and shown["artifact"]["path"] == "skill-publish-comparison-demo.md"
    attempt = extract_skill_publish_result_metadata(json.dumps(envelope))["skill_publish_attempt"]
    assert (attempt["destination_comparison"], attempt["destination_state"], attempt["replacement_rationale"]) == (
        "decision_required", "d" * 64, "why")
    for broken in ({**comparison, "state": "maybe"}, {**comparison, "head_commit": "HEAD"},
                   {**comparison, "paths": [{"path": "x", "effect": "moved", "upstream": "unknown"}]},
                   {**comparison, "artifact": {"root": "user_files", "path": "x", "sha256": "e" * 64, "bytes": 1}}):
        with pytest.raises(ValueError):
            serialize_skill_publish_result(ok=False, status="blocked", reason_code="x", skill="demo",
                                           destination_comparison=broken)


@pytest.mark.parametrize("success", [True, False])
def test_comparison_shares_the_envelope_budget_without_losing_the_receipt(success):
    rows = [{"path": f"skills/demo/{i:03d}" + "x" * 210, "effect": "replaced", "upstream": "changed_since_base"}
            for i in range(25)]
    comparison = {"state": "decided", "destination_state": "d" * 64, "head_commit": "1" * 40,
                  "base_commit": "2" * 40, "base_reason": "install_record", "base_version": "1.0.0",
                  "metadata_path": "entries/demo.json", "paths": rows, "fields": [],
                  "artifact": {"root": "artifact_store", "path": "comparison.md", "sha256": "e" * 64, "bytes": 10000}}
    kwargs = dict(ok=success, status="pr_opened" if success else "partial", reason_code="" if success else "write_failed",
                  skill="demo", snapshot_hash=SNAPSHOT_HASH, scanner={"ruleset_sha256": RULESET_SHA256},
                  completed_stage="pr_opened" if success else "commit_created", destination_comparison=comparison,
                  extra_fields={"author_rationale": "r" * 7900, "scanner_errors": "e" * 1000})
    if success:
        kwargs.update(receipt=_receipt(), expected_repository=REPOSITORY)
    encoded = serialize_skill_publish_result(**kwargs)
    assert len(encoded) < tool_result_limit("submit_skill_to_hub")
    result = json.loads(encoded)
    shown = result["destination_comparison"]
    assert len(shown["paths"]) < 20
    assert len(shown["paths"]) + shown["omitted_paths"] == len(rows)
    assert shown["destination_state"] == comparison["destination_state"] and shown["artifact"] == comparison["artifact"]
    if success:
        assert extract_skill_publish_result_metadata(encoded)["skill_publish_receipt"] == _receipt()
