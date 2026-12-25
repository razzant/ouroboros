"""Delivered answers, tool-call facts, and acceptance remain separate axes."""

import copy

import pytest

from ouroboros.outcomes import derive_loop_outcome, normalize_outcome_axes
from tests._cases import plain_rows
from tests._safety_fixtures import supervisor as _supervisor
from tests.test_place_guard import REAL_CALL_PLACE_FACTS, REAL_EFFECT_OF, places as _places
from tests.test_tool_effects import published_tool as _published_tool

places, published_tool, supervisor = _places, _published_tool, _supervisor


TOOL_ERRORS = [
    pytest.param({"tool": "run_command", "args": {"cmd": ["node", "--version"]},
                  "is_error": True, "status": "non_zero_exit", "exit_code": -9,
                  "signal": "SIGKILL", "result": "SHELL_EXIT_ERROR"}, id="signal-death"),
    pytest.param({"tool": "search_code", "args": {}, "is_error": True,
                  "status": "error", "result": "SEARCH_ERROR: query is required"}, id="missing-query"),
    pytest.param({"tool": "run_command", "args": {"cmd": ["false"]}, "is_error": True,
                  "status": "non_zero_exit", "exit_code": 1, "result": "SHELL_EXIT_ERROR"}, id="plain-exit"),
]


def test_tool_errors_do_not_decide_delivery_or_acceptance(subtests):
    for tool_error in plain_rows(TOOL_ERRORS):
        for review in [None, "PASS", "FAIL", "DEGRADED"]:
            for text, usage, extra, execution, reason in [("Delivered answer.", {}, {}, "ok", "final_message"), ("", {}, {}, "failed", "empty_final_text"), ("Retained answer", {"execution_status": "infra_failed", "reason_code": "provider_unavailable"}, {}, "infra_failed", "provider_unavailable"), ("Retained answer", {"execution_status": "failed", "reason_code": "task_exception"}, {}, "failed", "task_exception"), ("Retained answer", {"execution_status": "failed", "reason_code": "deadline_local",
                               "_best_effort_extracted": True}, {}, "best_effort", "deadline_local"), ("Retained answer", {}, {"delivery_candidate": {
   "degraded": True, "degraded_reason": "invalid_delivery_control_after_repair"}}, "degraded", "invalid_delivery_control_after_repair"), ("Retained answer", {}, {"child_result_dispositions": {"deferred_count": 1}}, "degraded", "child_results_deferred"), ("Retained answer", {}, {"verification_events": [{"services": [
   {"name": "result", "artifact_output_failed": True}]}]}, "degraded", "tool_failure")]:
                with subtests.test(tool_error=tool_error, review=review, text=text, usage=usage, extra=extra, execution=execution, reason=reason):
                    trace = {"tool_calls": [copy.deepcopy(tool_error)], **copy.deepcopy(extra)}
                    if review:
                        trace.update(review_runs=[{"authority": "host_root", "aggregate_signal": review}],
                                     review_decision={"eligibility": "eligible", "trigger": "host_root_effects"})
                    outcome = derive_loop_outcome(text, usage, trace)
                    axes = outcome["outcome_axes"]
                    assert axes["execution"]["status"] == execution
                    assert axes["execution"]["reason_code"] == reason
                    judged = {None: "not_evaluated", "PASS": "pass", "FAIL": "fail", "DEGRADED": "degraded"}[review]
                    if "child_result_dispositions" in extra and review != "FAIL":
                        judged = "best_effort"
                    elif "delivery_candidate" in extra and review is None:
                        judged = "degraded"
                    assert axes["objective"]["status"] == judged
                    # A failed read (owner 06.11, A) and a command the task went past (owner 09.11, A) stay in the
                    # details; a signal-killed command warns when nothing judged the result.
                    loud = bool(tool_error.get("signal"))
                    assert bool(axes["objective"].get("warning")) == (judged == "not_evaluated" and loud)
                    errors = axes["execution"]["unresolved_tool_errors"] or axes["execution"]["cosmetic_tool_errors"]
                    assert errors[0]["status"] == tool_error["status"]
                    assert bool(errors[0].get("read_only") or errors[0].get("details_only")) == (not loud)
                    if tool_error.get("signal"):
                        assert errors[0]["signal"] == "SIGKILL"
                        assert errors[0]["exit_code"] == -9
                        assert not axes["execution"]["cosmetic_tool_errors"]
                    if execution == "ok":
                        assert outcome["failure"] is None
                    if review and judged == review.lower():
                        assert axes["objective"]["source"] == "task_acceptance_review"


def test_advisory_review_cannot_clear_unreviewed_tool_error_warning():
    trace = {"tool_calls": [{"tool": "write_file", "is_error": True, "status": "error"}],
             "review_runs": [{"authority": "agent_advisory", "aggregate_signal": "PASS"}]}
    axes = derive_loop_outcome("Delivered answer.", {}, trace)["outcome_axes"]
    assert axes["execution"]["status"] == "ok"
    assert axes["execution"]["unresolved_tool_errors"]
    assert axes["objective"]["status"] == "not_evaluated"
    assert axes["objective"]["source"] == "none"
    assert axes["objective"]["warning"] == "residual_tool_errors_without_review"


@pytest.mark.parametrize(("call", "loud", "flag"), [
    pytest.param({"tool": "read_file", "status": "argument_error"}, False, "read_only", id="failed-read"),
    pytest.param({"tool": "search_code", "status": "error"}, False, "read_only", id="failed-search"),
    pytest.param({"tool": "browse_page", "status": "error"}, False, "read_only", id="failed-page-read"),
    pytest.param({"tool": "github_read", "status": "error"}, False, "read_only", id="failed-github-read"),
    pytest.param({"tool": "tree_read", "status": "error"}, False, "read_only", id="failed-inert-read"),
    pytest.param({"tool": "write_file", "status": "error"}, True, "", id="unfulfilled-write"),
    pytest.param({"tool": "github_write", "status": "safety_violation"}, True, "", id="send-stopped-by-safety"),
    pytest.param({"tool": "run_command", "status": "non_zero_exit", "exit_code": 1}, False, "details_only", id="failed-command"),
    pytest.param({"tool": "run_script", "status": "timeout"}, False, "details_only", id="timed-out-script"),
    pytest.param({"tool": "run_command", "status": "safety_violation"}, True, "", id="command-stopped-by-safety"),
    pytest.param({"tool": "run_script", "status": "safety_violation"}, True, "", id="script-stopped-by-safety"),
    pytest.param({"tool": "run_script", "status": "run_script_error"}, True, "", id="script-run-error"),
    pytest.param({"tool": "run_command", "status": "artifact_output_error"}, True, "", id="command-output-unregistered"),
    pytest.param({"tool": "run_command", "status": "non_zero_exit", "exit_code": -9, "signal": "SIGKILL"}, True, "",
                 id="signal-killed-command"),
    pytest.param({"tool": "edit_batch", "status": "argument_error"}, False, "details_only", id="rejected-write-call"),
    pytest.param({"tool": "enable_tools", "status": "unknown_tool"}, False, "details_only", id="call-named-no-tool"),
    pytest.param({"tool": "mcp_gitlab__get_commit", "status": "mcp_error"}, True, "", id="unknown-kind"),
    pytest.param({"tool": "skill_exec", "status": "error"}, True, "", id="unknown-builtin-kind-that-ran"),
    pytest.param({"tool": "github_write", "status": "safety_returned"}, False, "", id="write-safety-returned"),
    pytest.param({"tool": "run_command", "status": "safety_unavailable"}, False, "",
                 id="command-safety-could-not-read"),
])
def test_only_a_loud_leftover_warns_without_review(call, loud, flag):
    """Owner 06.11 («A — изменения и команды») revised 09.11 («Q1: A»): with no review, Done turns into Done with
    warnings only for a loud leftover — an effect that did not land, a send or command Safety stopped, a signal-killed
    command, a command whose declared output never registered, or a tool of unknown kind that ran and failed. A failed
    read (``read_only``), a command that ran and failed or timed out and a call the tool refused before running
    (``details_only``) are still recorded, in the details."""
    axes = derive_loop_outcome("Delivered answer.", {}, {"tool_calls": [{**call, "is_error": True, "args": {}}]})["outcome_axes"]
    assert axes["objective"]["status"] == "not_evaluated" and axes["execution"]["status"] == "ok"
    assert bool(axes["objective"].get("warning")) == loud
    stored = normalize_outcome_axes({"status": "completed", "outcome_axes": axes})  # a stored result read back
    assert bool(stored["objective"].get("warning")) == loud
    [error] = axes["execution"]["unresolved_tool_errors"] or axes["execution"]["cosmetic_tool_errors"]
    assert error["tool"] == call["tool"]
    assert {key for key in ("read_only", "details_only") if error.get(key)} == ({flag} if flag else set())


@pytest.mark.parametrize("call", [{"tool": "github_write", "status": "safety_returned"},
                                  {"tool": "run_command", "status": "safety_unavailable"}])
def test_a_call_safety_held_is_no_failure_and_no_host_sentence_names_it(call):
    """A call Safety returned or could not read counts as no tool failure and alone never makes a task Done with
    warnings, and no host sentence names it, with review details or without: only the open Done card does (owner
    11.11, A), while a real warning beside it keeps its own sentence. The record keeps it unresolved while its
    identical call (same tool and target) has not got past Safety. That call replaces it once it got past Safety and
    then succeeded or failed in its handler, a failure being recorded as itself; a refusal the registry returns before
    the Safety check (or a status a handler shares with one) and another call through the tool leave it held, and an
    old record's ``safety_violation`` stays a loud failure."""
    from ouroboros.outcomes import build_verification_ledger
    from ouroboros.project_dialogue import _completion_verdict, outcome_phase

    def card(calls):
        trace = {"tool_calls": [{"args": {}, **item} for item in calls]}
        outcome = derive_loop_outcome("Delivered answer.", {}, trace)
        record = {"status": "completed", "reason_code": "final_message", "outcome_axes": outcome["outcome_axes"]}
        ledger = build_verification_ledger(task={}, loop_outcome=outcome, llm_trace=trace, artifact_bundle={})
        lines = [_completion_verdict(record, {}, include_review_details=details) for details in (True, False)]
        assert not [line for line in lines if "Safety Supervisor" in line], lines
        return outcome_phase(record, {}), lines[0], ledger["summary"]["has_failures"], outcome

    def left(outcome):
        execution = outcome["outcome_axes"]["execution"]
        return [e["status"] for e in execution["unresolved_tool_errors"] + execution["cosmetic_tool_errors"]]
    held = {**call, "is_error": True}
    phase, line, failed, outcome = card([held])
    assert (phase, line, failed, outcome["failure"], left(outcome)) == ("done", "", False, None, [call["status"]])
    assert not outcome["outcome_axes"]["objective"].get("warning")
    phase, line, failed, outcome = card([held, {"tool": "write_file", "status": "error", "is_error": True}])
    assert (phase, line, failed, left(outcome)) == ("warn", "A file write failed.", True, [call["status"], "error"])
    assert card([held, {"tool": call["tool"], "status": "ok"}])[:3] == ("done", "", False)
    phase, line, failed, _ = card([{**held, "status": "safety_violation"}])
    assert phase == "warn" and "returned" not in line and failed
    probe = {"tool": "run_command", "args": {"cmd": ["echo", "sample"]}}
    command = {**probe, "status": call["status"], "is_error": True}
    assert left(card([command, {**probe, "status": "ok"}])[3]) == []  # its identical call got past Safety
    assert left(card([command, dict(command)])[3]) == [call["status"]] * 2  # held again: neither got past it
    # These results measure a process, not just that the caller stopped waiting for a tool.
    for failure in ({"status": "non_zero_exit", "exit_code": 1}, {"status": "timeout", "timed_out": True},
                    {"status": "timeout", "exit_code": 1}):
        phase, line, failed, outcome = card([command, {**probe, **failure, "is_error": True}])
        assert (line, failed, left(outcome)) == ("", True, [failure["status"]])
        [recovered] = outcome["outcome_axes"]["execution"]["recoveries"]
        assert recovered["recovered_by_call_index"] == 2
    for refused in ("resource_constraint_blocked", "argument_error", "light_mode_blocked", "unavailable", "cwd_blocked",
                    "error"):  # refused before the Safety check, or a status a handler shares with such a refusal
        assert left(card([command, {**probe, "status": refused, "is_error": True}])[3])[0] == call["status"], refused
    other = card([command, {"tool": "run_command", "status": "ok", "args": {"cmd": ["echo", "other"]}}])
    assert other[:3] == ("done", "", False) and left(other[3]) == [call["status"]]  # a different command


@pytest.mark.parametrize("timeout_facts", [
    {}, {"tool_result_code": "TOOL_TIMEOUT", "tool_result_meta": {"timeout_sec": 30}},
], ids=["legacy-status", "caller-wait-ended"])
def test_a_wait_timeout_alone_is_not_recorded_retry_execution(timeout_facts):
    call = {"tool": "run_command", "args": {"cmd": ["echo", "sample"]}, "is_error": True}
    held = {**call, "status": "safety_returned"}
    waited = {**call, "status": "timeout", **timeout_facts}
    axes = derive_loop_outcome("Delivered answer.", {}, {"tool_calls": [held, waited]})["outcome_axes"]
    assert [error["status"] for error in axes["execution"]["unresolved_tool_errors"]] == ["safety_returned", "timeout"]
    assert not axes["execution"]["recoveries"]


@pytest.mark.parametrize("later_code,recovered", [("COGNITIVE_TOOL_REQUIRED", False), ("OK", True)])
def test_a_cognitive_redirect_does_not_clear_a_held_call_on_the_finished_card(later_code, recovered):
    """Only synthetic results: both later calls look non-error/ok, but the redirect did not enter a handler."""
    from ouroboros.late_review_marks import current_outcome
    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.project_dialogue import _completion_verdict
    from ouroboros.tools.tool_result import ToolResult

    call = {"tool": "write_file", "args": {"root": "runtime_data", "path": "example.txt", "content": "sample"}}
    held = ToolResult("blocked", "SAFETY_RETURNED", "Synthetic recorded return")
    later = ToolResult("ok", later_code, "Same nonempty preview for both cases")
    trace = {"tool_calls": [
        {**call, "is_error": denied, **_typed_result_metadata(call["tool"], result.text, denied, result)}
        for denied, result in [(True, held), (False, later)]
    ]}
    assert trace["tool_calls"][1]["status"] == "ok"
    outcome = derive_loop_outcome("Delivered answer.", {}, trace)
    card = current_outcome({"status": "completed", "reason_code": "final_message", "result": "Delivered answer.",
                            "outcome_axes": outcome["outcome_axes"]})
    assert card["outcome_phase"] == "done" and _completion_verdict(card, {}) == ""
    execution = card["outcome_axes"]["execution"]
    assert execution["status"] == "ok" and not card["outcome_axes"]["objective"].get("warning")
    if recovered:
        assert not execution["unresolved_tool_errors"]
        [recovery] = execution["recoveries"]
        assert recovery["status"] == "safety_returned" and recovery["recovered_by_call_index"] == 2
    else:
        assert [item["status"] for item in execution["unresolved_tool_errors"]] == ["safety_returned"]
        assert not execution["recoveries"]


@pytest.mark.parametrize("tool,held,later", [
    ("github_write", {"issue": 12}, {"issue": 13}),
    ("place_reply", {}, {}),
    ("send", {"name": "", "text": "a"}, {"name": "", "text": "a"}),
    ("send", {"cwd": "/work"}, {"cwd": "/work"}),
    ("send", {"name": "report", "room": "one"}, {"name": "report", "room": "two"}),
    ("send", {"name": "report", "text": "<TRUNCATED:text:5000ch:sha=123>"},
             {"name": "report", "text": "<TRUNCATED:text:5000ch:sha=123>"}),
    ("send", {"name": "report", "token": "*** REDACTED ***"}, {"name": "report", "token": "*** REDACTED ***"}),
    ("send", {"name": "***REDACTED[str:len=4:sha256_8=12345678]***"},
             {"name": "***REDACTED[str:len=4:sha256_8=12345678]***"}),
])
def test_held_action_needs_positive_recorded_identity(tool, held, later):
    from ouroboros.outcomes import _classify_tool_errors

    calls = [{"tool": tool, "args": held, "is_error": True, "status": "safety_returned", "result": "same preview"},
             {"tool": tool, "args": later, "is_error": False, "status": "ok", "result": "same preview"}]
    classified = _classify_tool_errors({"tool_calls": calls})
    assert not classified["recovered"]
    assert [item["status"] for item in classified["unresolved"]] == ["safety_returned"]


def test_a_held_call_is_identified_by_its_recorded_address_and_complete_arguments():
    from ouroboros.extension_surface_names import extension_surface_name
    from ouroboros.outcomes import _classify_tool_errors
    from ouroboros.tool_effects import RETAINED_DECLARATION

    def recovered(first, second):
        result = _classify_tool_errors({"tool_calls": [
            {**first, "is_error": True, "status": "safety_returned"},
            {**second, "is_error": False, "status": "ok"}]})
        assert len(result["unresolved"]) + len(result["recovered"]) == 1
        return bool(result["recovered"])

    pause = {"tool": "pause_task", "args": {"task_id": "reports", "reason": "waiting for input"}}
    assert recovered(pause, pause)
    assert not recovered(pause, {**pause, "args": {**pause["args"], "task_id": "drafts"}})
    gh = {"tool": "github_write", "args": {"method": "comment", "repo": "example/demo", "target": 12, "body": "Reviewed."}}
    assert recovered(gh, gh)
    assert not recovered(gh, {**gh, "args": {**gh["args"], "body": "A different comment."}})
    for tool, args in (("send_file", {"file_path": "/r.pdf"}), ("pr_merge", {"number": 12, "method": "merge"}),
                       ("github_write", {"method": "api", "http_method": "DELETE", "route": "repos/o/r/git/refs/heads/x"})):
        assert recovered({"tool": tool, "args": args}, {"tool": tool, "args": args})

    name = extension_surface_name("example", "announce")
    declaration = {"skill": "example", "extension_generation": "one", "tool": {
        "name": "announce", "effect": "message", "target": "envelope.channel"}}
    send = {"tool": name, "args": {"envelope": {"channel": "reports"}, "text": "ok"}, RETAINED_DECLARATION: declaration}
    assert recovered(send, send)
    assert not recovered(send, {**send, RETAINED_DECLARATION: {**declaration, "extension_generation": "two"}})
    assert not recovered(send, {**send, "args": {**send["args"], "envelope": {"channel": "drafts"}}})
    for unknown in ({**send, "args": {"text": "ok"}}, {k: v for k, v in send.items() if k != RETAINED_DECLARATION}):
        assert not recovered(unknown, unknown)


def test_a_place_paused_after_a_safety_return_keeps_the_return_named(supervisor, published_tool, places, monkeypatch):
    """Safety returns a message to a place, the place is then paused, and the identical call is refused by the place
    guard, which the registry asks before Safety: the record still holds the returned call, which only the open Done
    card names."""
    from dataclasses import replace

    from ouroboros import place_guard, tool_effects
    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.project_dialogue import _completion_verdict
    from ouroboros.tools.registry_guards import _capability_resource_guard_result
    from ouroboros.tools.tool_result import ToolResult, safety_refusal

    rows, ctx = places
    ctx._current_llm_call_meta = {"llm_call_id": "round-1"}
    monkeypatch.setattr(tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(place_guard, "call_place_facts", REAL_CALL_PLACE_FACTS)
    name, descriptor = published_tool("message", target="room", conversation="room", text="text")
    args = {"room": "C2", "text": "Prepared notes."}
    assert _capability_resource_guard_result(ctx, name, args, descriptor) is None
    supervisor.replies.append({"status": "DANGEROUS", "reason": "The standing words keep these notes private."})
    allowed, words = supervisor.module.check_safety(name, args, ctx=ctx, ext_tool=descriptor)
    assert not allowed and len(supervisor.calls) == 1
    rows[1] = replace(rows[1], state="paused")
    refused = _capability_resource_guard_result(ctx, name, args, descriptor)
    assert refused.code == "RESOURCE_CONSTRAINT_BLOCKED"
    trace = {"tool_calls": [{"tool": name, "args": args, "is_error": True,
                             **_typed_result_metadata(name, item.text, True, item)}
                            for item in (ToolResult(*safety_refusal(words), text=words), refused)]}
    outcome = derive_loop_outcome("Prepared the notes.", {}, trace)
    record = {"status": "completed", "reason_code": "final_message", "outcome_axes": outcome["outcome_axes"]}
    unresolved = outcome["outcome_axes"]["execution"]["unresolved_tool_errors"]
    assert [e["tool"] for e in unresolved if e["status"] == "safety_returned"] == [name]
    assert "Safety Supervisor" not in _completion_verdict(record, {})


def test_a_record_written_before_the_flags_stays_loud():
    """A stored error without ``read_only`` or ``details_only`` (written before either flag) keeps the warning: the
    presentation never guesses that an old command error was harmless."""
    from ouroboros.outcomes import normalize_outcome_axes

    legacy = {"status": "completed", "outcome_axes": {
        "execution": {"status": "ok", "cosmetic_tool_errors": [{"tool": "run_command", "status": "non_zero_exit", "exit_code": 1}]},
        "objective": {"status": "not_evaluated", "source": "none"},
    }}
    assert normalize_outcome_axes(legacy)["objective"]["warning"] == "residual_tool_errors_without_review"


@pytest.mark.parametrize(("extra", "execution", "reason", "exit_code", "signal", "bucket"), [
    pytest.param({}, "ok", "final_message", -9, "SIGKILL", "unresolved_tool_errors", id='extra0-ok-final_message--9-SIGKILL-unresolved_tool_errors'),
    pytest.param({"delivery_candidate": {"degraded": True, "degraded_reason": "invalid_delivery_control_after_repair"}}, "degraded", "invalid_delivery_control_after_repair", -9, "SIGKILL", "unresolved_tool_errors", id='extra1-degraded-invalid_delivery_control_after_repair--9-SIGKILL-unresolved_tool_errors'),
    pytest.param({"child_result_dispositions": {"deferred_count": 1}}, "degraded", "child_results_deferred", -9, "SIGKILL", "unresolved_tool_errors", id='extra2-degraded-child_results_deferred--9-SIGKILL-unresolved_tool_errors'),
])
def test_persisted_unjudged_objective_keeps_warning_after_normalization(
    tmp_path, exit_code, signal, bucket, extra, execution, reason,
):
    from types import SimpleNamespace

    from ouroboros.agent_task_pipeline import _store_task_result
    from ouroboros.outcomes import public_task_result
    from ouroboros.task_results import load_task_result

    call = {"tool": "run_command", "args": {"cmd": ["false"]}, "is_error": True,
            "status": "non_zero_exit", "exit_code": exit_code, "result": "SHELL_EXIT_ERROR"}
    if signal:
        call["signal"] = signal
    _store_task_result(
        env=SimpleNamespace(drive_root=tmp_path),
        task={"id": "normalized-warning", "type": "task", "text": "Produce an answer"},
        text="Retained answer.", usage={"rounds": 2, "cost": 0},
        llm_trace={"tool_calls": [call], **copy.deepcopy(extra)}, review_evidence={},
    )
    saved = load_task_result(tmp_path, "normalized-warning")
    original = copy.deepcopy(saved)
    public = public_task_result(saved)
    for record in (saved, public, public_task_result(public)):
        axes = record["outcome_axes"]
        assert axes["objective"]["status"] == "not_evaluated"
        assert axes["objective"]["warnings"].count("residual_tool_errors_without_review") == 1
        assert axes["execution"]["status"] == execution
        assert axes["execution"]["reason_code"] == reason
        assert axes["execution"][bucket][0]["exit_code"] == exit_code
    assert saved == original


@pytest.mark.parametrize("verdict", ["pass", "fail", "degraded"])
def test_normalization_does_not_warn_over_authoritative_acceptance(verdict):
    from ouroboros.outcomes import normalize_outcome_axes

    record = {"status": "completed", "outcome_axes": {
        "objective": {"status": verdict, "source": "task_acceptance_review"},
        "execution": {"status": "ok", "unresolved_tool_errors": [{"exit_code": -9}]},
    }}
    original = copy.deepcopy(record)
    assert normalize_outcome_axes(record)["objective"] == original["outcome_axes"]["objective"]
    assert record == original


@pytest.mark.parametrize("status, is_error, fails", [
    ("ok_autocorrected", False, False), ("artifact_output_undeclared", False, False), ("untyped", False, False),
    ("artifact_output_error", True, True), ("non_zero_exit", True, True),
    ("review_blocked", False, True), ("git_error", False, True)])  # typed ok codes, yet not a success
def test_the_ledger_lists_a_typed_ok_answer_without_calling_it_a_failure(status, is_error, fails):
    """#3214: a call the execution axis reads as a success (``_OK_TOOL_STATUSES``: a shell regex corrected and run, a
    finished command carrying the undeclared-output note, an untyped dynamic success) stays a listed ``tool_call``
    entry, and the ledger summary's ``has_failures`` no longer counts it; a failed registration, a non-zero exit,
    a review block and a git error still count."""
    from ouroboros.outcomes import build_verification_ledger

    trace = {"tool_calls": [{"tool": "run_command", "status": status, "is_error": is_error, "args": {}}]}
    outcome = derive_loop_outcome("Delivered answer.", {}, trace)
    ledger = build_verification_ledger(task={}, loop_outcome=outcome, llm_trace=trace, artifact_bundle={})
    assert [entry["status"] for entry in ledger["entries"] if entry["kind"] == "tool_call"] == [status]
    assert ledger["summary"]["has_failures"] is fails


def test_outcomes_recovery_uses_typed_artifact_flag():
    """An output error is recovered by a later typed `artifact_registered` flag on the same output, never by a
    marker in the (truncatable) result preview; without the flag it stays unresolved (C9.5)."""
    from ouroboros.outcomes import _classify_tool_errors

    def classify(registered):
        later = {"tool": "run_command", "is_error": False, "status": "ok",
                 "args": {"cmd": "build", "outputs": ["dist/app"]}}
        # Registered: the typed flag with a preview that has no marker. Unregistered: the marker text the
        # legacy capture once read (``ARTIFACT_OUTPUTS``) in the preview, but no typed flag.
        later = ({**later, "artifact_registered": True, "result": "ok"} if registered
                 else {**later, "result": "ARTIFACT_OUTPUTS: dist/app"})
        return _classify_tool_errors({"tool_calls": [
            {"tool": "run_command", "is_error": True, "status": "artifact_output_error",
             "args": {"cmd": "build", "outputs": ["dist/app"]}, "result": "preview truncated, no marker here"},
            later]})

    recovered, unregistered = classify(True), classify(False)
    assert recovered["recovered"] and not recovered["unresolved"]
    assert unregistered["unresolved"] and not unregistered["recovered"]


def _call(tool, status="ok", *, meta=None, registered=False, exit_code=None, declared=None, **args):
    row = {"tool": tool, "status": status, "is_error": status != "ok", "args": args}
    return {**row, **({"tool_result_meta": meta} if meta else {}), **({"artifact_registered": True} if registered else {}),
            **({"exit_code": exit_code} if exit_code else {}), **({"bound_declaration": declared} if declared else {})}


def _patch(*files):
    return "*** Begin Patch\n" + "".join(f"*** Update File: {name}\n@@\n-a\n+b\n" for name in files) + "*** End Patch"


_POST = {"skill": "slack", "extension_generation": "g", "tool": {"name": "post", "effect": "message", "target": "channel"}}
_SAVE_OR_SEND = {**_POST, "tool": {"name": "post", "effect": "write", "target": "channel",
                                   "sends": {"when": {"context": "send"}, "target": "channel"}}}
_ROUTED = {**_POST, "tool": {**_POST["tool"], "target": "route.to"}}
_BESIDE = {**_POST, "plugin_api": "2.5", "tool": {**_POST["tool"], "conversation": "channel", "touches": [
    {"conversation": "body.to", "thread": "body.thread", "effect": "message"}]}}
_PUSH = {**_POST, "tool": {**_POST["tool"], "target": "token"}}
_ODD_NAME = {**_SAVE_OR_SEND, "tool": {**_SAVE_OR_SEND["tool"], "target": "effect", "sends": {"when": {"context": "send"}, "target": "effect"}}}
_CUT_INSIDE = {"mentions": [*range(50), {"_truncated": "... 1 more items"}]}
_TO_MANY = [*(f"C{number}" for number in range(50)), {"_truncated": "... 1 more items"}]
_LOOK = {"skill": "slack", "extension_generation": "g", "tool": {"name": "post", "effect": "read"}}
_WROTE_A = {"changed_paths": ["a.py"], "resolved_root": "/work"}
_ABC = [{"path": "a.py"}, {"path": "b.py"}, {"path": "c.py"}]
_MAKE = {"cmd": ["make"], "cwd": "app"}


@pytest.mark.parametrize(("failed", "later", "reading"), [
    # Beside each stranger's success, which clears nothing, the success that does.
    pytest.param(_call("github_write", "error", method="comment", target=12, body="a"),
                 [_call("github_write", method="comment", target=15, body="b")], "loud", id="another-issue"),
    pytest.param(_call("github_write", "error", method="comment", target=12, body="a"),
                 [_call("github_write", method="comment", target=12, body="b")], "recovered", id="same-issue-corrected-text"),
    # Two reviewers asked on one pull request: an answer to one is none to the other.
    pytest.param(_call("github_write", "error", method="comment", target=12, reply_to=107, body="a"),
                 [_call("github_write", method="comment", target=12, reply_to=205, body="b")], "details", id="another-thread"),
    pytest.param(_call("github_write", "error", method="comment", target=12, reply_to=107, body="a"),
                 [_call("github_write", method="comment", target=12, reply_to=107, body="b")], "recovered", id="same-thread"),
    pytest.param(_call("delegate_answer", "error", run_id="R", interaction_id="q1", answers=["a"]),
                 [_call("delegate_answer", run_id="R", interaction_id="q2", answers=["b"])], "details", id="another-question"),
    pytest.param(_call("start_task", "error", project_id="P", title="a"), [_call("start_task", project_id="P", title="b")],
                 "details", id="another-task-in-one-project"),
    # One tool, several acts on one thing: the comment that says a close was refused is no close.
    pytest.param(_call("github_write", "error", method="update", target=12, state="closed"),
                 [_call("github_write", method="comment", target=12, body="b")], "details", id="refused-close-then-a-comment"),
    pytest.param(_call("manage_schedules", "error", action="delete", schedule_id="S"),
                 [_call("manage_schedules", action="get", schedule_id="S")], "details", id="refused-deletion-then-a-look"),
    pytest.param(_call("pr_merge", "error", number=12, method="squash"),
                 [_call("pr_merge", number=12, method="merge")], "details", id="same-merge-another-way"),
    pytest.param(_call("commit_reviewed", "error", paths=["a.py"], message="m"),
                 [_call("commit_reviewed", paths=["a.py", "b.py"], message="m")], "details", id="wider-commit"),
    pytest.param(_call("github_write", "error", method="comment", target=12, repo="a/b"),
                 [_call("github_write", method="comment", target=12, repo="c/d")], "loud", id="same-number-another-repository"),
    pytest.param(_call("github_write", "error", method="create_issue", title="x"),
                 [_call("github_write", method="comment", target=15, body="b")], "loud", id="creation-then-a-comment"),
    # A call that makes something new is known by what it makes, whoever is sent and whatever the words.
    pytest.param(_call("github_write", "error", method="create_issue", title="x", body="a"),
                 [_call("github_write", method="create_issue", title="x", body="b")], "recovered", id="same-new-issue"),
    pytest.param(_call("github_write", "error", method="create_issue", title="x"),
                 [_call("github_write", method="create_issue", title="y")], "loud", id="another-new-issue"),
    # GitHub's own API: a REST route is an address; a mutation names its object inside its text, so nobody can tell.
    pytest.param(_call("github_write", "error", method="api", route="repos/o/r/issues/12/labels", input={"labels": ["a"]}),
                 [_call("github_write", method="api", route="repos/o/r/issues/15/labels", input={"labels": ["a"]})],
                 "loud", id="api-another-route"),
    pytest.param(_call("github_write", "error", method="api", route="repos/o/r/issues/12/labels", input={"labels": "a"}),
                 [_call("github_write", method="api", route="repos/o/r/issues/12/labels", input={"labels": ["a"]})],
                 "details", id="api-same-route-another-body"),
    pytest.param(_call("github_write", "error", method="api", graphql="mutation A"),
                 [_call("github_write", method="api", graphql="mutation B")], "details", id="api-another-mutation"),
    pytest.param(_call("schedule_subagent", "error", subagent_id="one", objective="read the log"),
                 [_call("schedule_subagent", subagent_id="two", objective="read the log")], "details", id="same-help-another-helper"),
    pytest.param(_call("schedule_subagent", "error", subagent_id="one", objective="read the log"),
                 [_call("schedule_subagent", subagent_id="one", objective="write the page")], "loud", id="another-help"),
    pytest.param(_call("tell_task", "error", task_id="A", note="x"), [_call("tell_task", task_id="B", note="x")],
                 "loud", id="another-task"),
    pytest.param(_call("tell_task", "error", task_id="A", note="x"), [_call("tell_task", task_id="A", note="y")],
                 "recovered", id="same-task-corrected-text"),
    pytest.param(_call("github_write", "error", method="update", target=12, labels=["ready"]),
                 [_call("github_write", method="update", target=12, body="y")], "details", id="same-issue-another-field"),
    pytest.param(_call("github_write", "error", method="update", target=12, body="x"),
                 [_call("github_write", method="update", target=12, body="y")], "recovered", id="same-issue-same-field"),
    pytest.param(_call("ext_7_r_slack_post", "error", declared=_POST, channel="C1", text="x"),
                 [_call("ext_7_r_slack_post", declared=_POST, channel="C2", text="x")], "loud", id="skill-another-channel"),
    pytest.param(_call("ext_7_r_slack_post", "error", declared=_POST, channel="C1", text="x"),
                 [_call("ext_7_r_slack_post", declared=_POST, channel="C1", text="y")], "recovered", id="skill-same-channel"),
    pytest.param(_call("ext_7_r_slack_post", "error", declared=_POST, channel=_TO_MANY),
                 [_call("ext_7_r_slack_post", declared=_POST, channel=_TO_MANY)], "details", id="skill-recipients-the-log-cut"),
    pytest.param(_call("ext_7_r_slack_post", "error", declared=_ROUTED, route={"to": _TO_MANY}, text="x"),
                 [_call("ext_7_r_slack_post", declared=_ROUTED, route={"to": _TO_MANY}, text="x")], "details", id="skill-nested-recipients-the-log-cut"),
    pytest.param(_call("ext_7_r_slack_post", "error", declared=_POST, channel="C1"),
                 [_call("ext_7_r_slack_post", declared=_SAVE_OR_SEND, channel="C1")], "loud", id="skill-declared-anew-in-between"),
    pytest.param(_call("ext_7_r_slack_post", "error", declared=_BESIDE, channel="C1", body={"to": "a", "text": "x"}),
                 [_call("ext_7_r_slack_post", declared=_BESIDE, channel="C1", body={"to": "b", "text": "x"})], "loud", id="skill-somebody-else-beside"),
    pytest.param(_call("ext_7_r_slack_post", "error", declared=_BESIDE, channel="C1", body={"to": "a", "text": "x"}),
                 [_call("ext_7_r_slack_post", declared=_BESIDE, channel="C1", body={"to": "a", "text": "y"})], "recovered", id="skill-the-same-beside"),
    pytest.param(_call("ext_7_r_slack_post", "error", declared=_PUSH, token="*** REDACTED ***", text="x"),
                 [_call("ext_7_r_slack_post", declared=_PUSH, token="*** REDACTED ***", text="x")], "details", id="skill-recipient-the-log-masked"),
    pytest.param(_call("ext_7_r_slack_post", "error", declared=_POST, channel="C1", options=_CUT_INSIDE),
                 [_call("ext_7_r_slack_post", declared=_POST, channel="C1", options=_CUT_INSIDE)], "details", id="skill-a-list-cut-inside"),
    pytest.param(_call("ext_7_r_slack_post", "error", declared=_ODD_NAME, effect="C1", context="send"),
                 [_call("ext_7_r_slack_post", declared=_ODD_NAME, effect="C1", context="save")], "loud", id="skill-target-called-effect"),
    pytest.param(_call("ext_7_r_slack_post", "error", declared=_SAVE_OR_SEND, channel="C1", context="send"),
                 [_call("ext_7_r_slack_post", declared=_SAVE_OR_SEND, channel="C1", context="save")], "loud", id="skill-saved-is-not-sent"),
    pytest.param(_call("ext_7_r_slack_post", "error", declared=_POST, channel="C1", outputs=["r.pdf"]),
                 [_call("write_file", path="r.pdf")], "loud", id="skill-whose-own-argument-is-called-outputs"),
    pytest.param(_call("send_file", "error", file_path="a.pdf"), [_call("send_file", file_path="b.pdf")], "loud", id="another-file-sent"),
    pytest.param(_call("send_file", "argument_error", file_path="a.pdf"), [_call("send_file", file_path="out/a.pdf")],
                 "details", id="a-missing-file-then-its-right-path"),
    # Files: by name, whichever editor wrote them and in however many steps.
    pytest.param(_call("edit_batch", "error", edits=_ABC[:1]), [_call("edit_batch", edits=_ABC[1:])], "loud", id="batch-other-files"),
    pytest.param(_call("write_file", "error", root="user_files", files=_ABC[:1]),
                 [_call("write_file", root="user_files", files=_ABC[1:])], "loud", id="write-other-files-same-root"),
    pytest.param(_call("apply_patch", "error", patch=_patch("a.py")), [_call("apply_patch", patch=_patch("b.py"))],
                 "loud", id="patch-other-file"),
    pytest.param(_call("apply_patch", "error", patch=_patch("a.py")), [_call("apply_patch", patch=_patch("b.py", "a.py"))],
                 "recovered", id="patch-covers-the-file"),
    pytest.param(_call("apply_patch", "error", patch="<TRUNCATED:patch:9000ch:sha=1>"),
                 [_call("apply_patch", patch=_patch("b.py"))], "loud", id="patch-the-log-cut"),
    pytest.param(_call("write_file", "error", path="a.py"), [_call("edit_text", path="./a.py")], "recovered", id="another-editor"),
    pytest.param(_call("write_file", "error", path="/work/a.py"), [_call("apply_patch", patch=_patch("a.py"), meta=_WROTE_A)],
                 "recovered", id="another-spelling"),
    pytest.param(_call("write_file", "error", path="a.py", root="user_files"), [_call("write_file", path="a.py")],
                 "loud", id="same-name-another-root"),
    pytest.param(_call("write_file", "error", root="skill_payload", skill_name="one", path="SKILL.md"),
                 [_call("write_file", root="skill_payload", skill_name="two", path="SKILL.md")], "loud", id="same-name-another-skill"),
    pytest.param(_call("edit_batch", "error", meta=_WROTE_A, edits=_ABC),
                 [_call("edit_text", path="b.py"), _call("write_file", path="c.py")], "recovered", id="partly-landed-then-the-rest"),
    pytest.param(_call("edit_batch", "error", meta=_WROTE_A, edits=_ABC), [_call("edit_text", path="b.py")],
                 "loud", id="partly-landed-one-still-missing"),
    pytest.param(_call("write_file", "artifact_output_error", root="user_files", path="a.md"),
                 [_call("write_file", registered=True, root="user_files", path="a.md", files=[{"path": "b.md"}])], "loud",
                 id="the-path-beside-a-list-is-not-written"),
    pytest.param(_call("write_file", "artifact_output_error", root="user_files", files=[{"path": "a.md"}, {"path": "b.md"}],
                       meta={"changed_paths": ["Deliverables/a.md", "Deliverables/b.md"], "changed_versions": ["", "sha256:1"]}),
                 [_call("write_file", registered=True, root="user_files", path="a.md")], "recovered",
                 id="the-one-copy-that-failed-then-made"),
    pytest.param(_call("write_file", "artifact_output_error", root="user_files", files=[{"path": "a.md"}, {"path": "b.md"}],
                       meta={"changed_paths": ["a.md", "b.md"]}),
                 [_call("write_file", registered=True, root="user_files", path="a.md")], "loud",
                 id="no-copy-is-known-to-have-been-made"),
    pytest.param(_call("write_file", "artifact_output_error", root="user_files",
                       files=[{"path": "old/now/r.md"}, {"path": "now/r.md"}, {"path": "c.md"}],
                       meta={"changed_paths": ["old/now/r.md", "v2/r.md", "c.md"], "changed_versions": ["sha256:1", "", ""]}),
                 [_call("write_file", registered=True, root="user_files", path="c.md")], "loud",
                 id="the-copy-of-a-file-with-the-same-ending"),
    pytest.param(_call("write_file", "artifact_output_error", root="user_files", files=[{"path": "a.md"}, {"path": "b.md"}],
                       meta={"changed_paths": ["b.md"], "changed_versions": ["sha256:1"]}),
                 [_call("write_file", registered=True, root="user_files", path="b.md")], "loud",
                 id="one-of-them-was-not-written-at-all"),
    # Commands: a shared folder is no shared file.
    pytest.param(_call("run_command", "artifact_output_error", outputs=["r.pdf"], **_MAKE),
                 [_call("run_command", registered=True, cmd=["x"], cwd="app", outputs=["z.pdf"])], "loud", id="another-output"),
    pytest.param(_call("run_command", "artifact_output_error", outputs=["r.pdf"], **_MAKE),
                 [_call("run_script", registered=True, script="cp", cwd="app", outputs=["./r.pdf"])], "recovered",
                 id="same-output-registered"),
    pytest.param(_call("run_command", "artifact_output_error", outputs=["r.pdf"], **_MAKE),
                 [_call("run_command", registered=True, cmd=["make"], cwd="site", outputs=["r.pdf"])], "loud",
                 id="same-output-name-in-another-folder"),
    pytest.param(_call("run_command", "artifact_output_error", outputs=["r.pdf"], cmd=["make"], cwd="user_files/out"),
                 [_call("write_file", registered=True, root="user_files", path="out/r.pdf")], "recovered",
                 id="same-output-by-an-editor"),
    pytest.param(_call("run_command", "artifact_output_error", outputs=["a.csv", "b.csv"], meta={"outputs_saved": [0]}, **_MAKE),
                 [_call("run_command", registered=True, outputs=["b.csv"], cmd=["x"], cwd="app", meta={"outputs_saved": [0]})],
                 "recovered", id="one-of-two-outputs-then-the-other"),
    pytest.param(_call("run_command", "artifact_output_error", outputs=["site"], meta={"outputs_saved": []}, **_MAKE),
                 [_call("run_command", registered=True, outputs=["site", "b.csv"], cmd=["x"], cwd="app", meta={"outputs_saved": [1]})],
                 "loud", id="still-empty-beside-one-that-was-saved"),
    pytest.param(_call("run_command", "artifact_output_error", outputs=["r.pdf"], cmd=["make"], cwd="user_files"),
                 [_call("write_file", registered=True, root="user_files", path="r.pdf")], "recovered", id="same-deliverable-by-an-editor"),
    *(pytest.param(_call("run_command", "artifact_output_error", outputs=[one], cmd=["make"], cwd="user_files"),
                   [_call("run_command", registered=True, outputs=[other], cmd=["cp"], cwd=where)], "loud",
                   id=f"in-the-deliverables-and-at-home-{number}")
      for number, (one, other, where) in enumerate((("out/r.pdf", "r.pdf", "user_files/out"), ("site", ".", "user_files/site"),
                                                    ("r.pdf", "r.pdf", "user_files/."), ("r.pdf", "../r.pdf", "user_files")))),
    pytest.param(_call("run_command", "non_zero_exit", registered=True, outputs=["r.csv"], exit_code=-9, **_MAKE),
                 [_call("run_command", registered=True, outputs=["r.csv"], cmd=["x"], cwd="app", meta={"outputs_saved": [0]})],
                 "recovered", id="killed-halfway-then-made-by-another-command"),
    pytest.param(_call("run_command", "artifact_output_error", outputs=["a", {"_truncated": "... 1 more items"}], cmd=["x"]),
                 [_call("run_command", registered=True, outputs=["a"], cmd=["y"])], "loud", id="outputs-the-log-cut"),
    pytest.param(_call("run_command", "artifact_output_error", outputs=["r.pdf"], **_MAKE),
                 [_call("write_file", path="r.pdf")], "loud", id="same-output-only-written"),
    pytest.param(_call("run_command", "non_zero_exit", exit_code=-9, **_MAKE),
                 [_call("run_script", registered=True, script="y", cwd="app", outputs=["q"])], "loud", id="stranger-in-the-same-folder"),
    pytest.param(_call("run_command", "non_zero_exit", exit_code=-9, **_MAKE), [_call("run_command", timeout_sec=900, **_MAKE)],
                 "recovered", id="same-command-more-time"),
    # Nobody says where it went: an identical call is the same act, any other is neither its repair nor a warning.
    pytest.param(_call("mcp_x__post", "mcp_error", channel="C1"), [_call("mcp_x__post", channel="C1")], "recovered", id="mcp-same-call"),
    pytest.param(_call("mcp_x__post", "mcp_error", channel="C1"), [_call("mcp_x__post", channel="C2")], "details", id="mcp-other-call"),
    pytest.param(_call("mcp_x__post", "mcp_error", channel="C1"), [_call("mcp_y__post", channel="C1")], "loud", id="mcp-another-tool"),
    pytest.param(_call("browser_action", "error", action="click", selector="#a"),
                 [_call("browser_action", action="click", selector="#b")], "details", id="browser-another-step"),
    pytest.param(_call("send_user_message", "error", text="a"), [_call("send_user_message", text="b")],
                 "details", id="another-message-to-my-human"),
    pytest.param(_call("mcp_x__post", "mcp_error", channel="C1", token="*** REDACTED ***"),
                 [_call("mcp_x__post", channel="C1", token="*** REDACTED ***")], "details", id="mcp-same-but-masked"),
    # Known reads: a built-in one, and one its own declaration says.
    pytest.param(_call("peek_task", "error", task_id="A"), [_call("peek_task", task_id="B")], "details", id="built-in-read"),
    pytest.param(_call("ext_7_r_slack_post", "error", declared=_LOOK), [], "details", id="declared-read"),
])
def test_only_success_with_the_same_file_or_address_clears_an_error(failed, later, reading):
    """Someone else's success is no repair: an error is recovered by the same file (whichever editor wrote it, in
    however many steps), the same call again, or the same address with other words, and stays in the record otherwise.
    The card warns where the later success went elsewhere, or nothing succeeded; not where nobody can tell."""
    from ouroboros.outcomes import _classify_tool_errors, warns_without_review

    found = _classify_tool_errors({"tool_calls": [failed, *later]})
    left = [*found["unresolved"], *found["cosmetic"]]
    assert ("recovered" if found["recovered"] and not left else "loud" if warns_without_review(left) else "details") == reading
    assert len(found["recovered"]) + len(left) == 1
    if reading == "recovered":
        assert found["recovered"][0]["recovered_by_call_index"] == 1 + len(later)


@pytest.mark.parametrize("retried,left", [("a.txt", False), ("b.txt", True)])
def test_a_batch_owes_only_the_copy_that_failed(tmp_path, monkeypatch, retried, left):
    """Two files written for my human, one copy into the result failed: writing that one again settles the call."""
    from ouroboros import artifacts, safety
    from ouroboros.loop_tool_execution import _typed_execution_failure, _typed_result_metadata
    from ouroboros.outcomes import _classify_tool_errors, warns_without_review
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    for name in ("repo", "data", "home"):
        (tmp_path / name).mkdir()
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path / "home"))
    monkeypatch.setenv("OUROBOROS_DELIVERABLES_ROOT", "")
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    registry.set_context(ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data", task_id="writing"))
    copy = artifacts.copy_file_to_task_artifacts

    def write(**args):
        result = registry.execute_result("write_file", {"root": "user_files", **args})
        failed = _typed_execution_failure(True, result)
        return {"tool": "write_file", "args": {"root": "user_files", **args}, "is_error": failed,
                **_typed_result_metadata("write_file", result.text, failed, result)}

    def one_fails(ctx, source, **kwargs):
        if source.name == "a.txt":
            raise PermissionError("fixture: locked for a moment")
        return copy(ctx, source, **kwargs)

    with monkeypatch.context() as failing:
        failing.setattr(artifacts, "copy_file_to_task_artifacts", one_fails)
        batch = write(files=[{"path": "a.txt", "content": "A"}, {"path": "b.txt", "content": "B"}])
    assert batch["status"] == "artifact_output_error" and batch["tool_result_meta"]["changed_versions"][0] == "", batch
    found = _classify_tool_errors({"tool_calls": [batch, write(path=retried, content="again")]})
    assert (bool(found["unresolved"]), warns_without_review(found["unresolved"])) == (left, left), found


def test_what_a_failed_command_left_repairs_nothing():
    """It opened the report, wrote half of it and crashed: a report that never came is still to be named."""
    from ouroboros.outcomes import _classify_tool_errors, warns_without_review

    missing = _call("run_command", "artifact_output_error", outputs=["r.pdf"], meta={"outputs_saved": []}, **_MAKE)
    crashed = _call("run_command", "non_zero_exit", registered=True, outputs=["r.pdf"], cmd=["x"], cwd="app", exit_code=1)
    found = _classify_tool_errors({"tool_calls": [missing, crashed]})
    assert not found["recovered"] and warns_without_review(found["unresolved"])


def test_a_repair_is_credited_to_the_call_that_made_it():
    """The second batch failed on another file, but what the first still owed landed with it, not with the read after."""
    first = _call("edit_batch", "error", meta={"changed_paths": ["a.py"]}, edits=_ABC[:2])
    second = _call("edit_batch", "error", meta={"changed_paths": ["b.py"]}, edits=_ABC[1:])
    for tail in ([], [_call("query_data", sql="select 1")]):
        axis = derive_loop_outcome("Done.", {}, {"tool_calls": [first, second, *tail]})["outcome_axes"]["execution"]
        assert [row["recovered_by_call_index"] for row in axis["recoveries"]] == [2], axis
        assert len(axis["unresolved_tool_errors"]) == 1


@pytest.mark.parametrize("wrong", [{"edits": 1}, {"files": 3}, {"files": ["a.py"]}, {"outputs": 5}])
def test_a_refused_call_with_a_wrong_argument_breaks_no_record(wrong):
    from ouroboros.post_task_synthesis import build_trace_summary

    tool = "run_command" if "outputs" in wrong else "write_file" if "files" in wrong else "edit_batch"
    for status in ("argument_error", "root_required_user_files"):
        trace = {"tool_calls": [_call(tool, status, **wrong), _call("query_data", sql="select 1")]}
        assert derive_loop_outcome("Done.", {}, trace)["outcome_axes"] and build_trace_summary(trace)


def test_a_long_tail_of_failed_reads_never_hides_the_error_the_card_names():
    reads = [_call("query_data", "error", sql=f"select {n}") for n in range(30)]
    axes = derive_loop_outcome("Delivered.", {}, {"tool_calls": [*reads, _call("write_file", "error", path="a.py")]})["outcome_axes"]
    kept = axes["execution"]["unresolved_tool_errors"]
    assert len(kept) == 20 and kept[0]["tool"] == "write_file" and axes["objective"]["warning"]


@pytest.mark.parametrize("answered", [
    {"status": "error", "is_error": True, "result": "provider error"},
    {"status": "timeout", "is_error": True, "tool_result_code": "TOOL_TIMEOUT"},
], ids=["error", "caller-wait-ended"])
def test_an_admitted_repeat_retires_its_hold_and_keeps_its_own_failure(answered):
    """The typed fact that Safety let the identical MCP call through (``safety_overridden``, written only after
    admission) retires the held call whatever the tool then answered; that later failure stays its own record. The
    same answer without the fact never shows the call got past Safety, so the hold stays named."""
    from ouroboros.outcomes import _classify_tool_errors

    call = {"tool": "mcp_board__post_message", "args": {"channel": "front-desk", "text": "Doors open at nine."}}
    held = {**call, "is_error": True, "status": "safety_returned"}
    admitted = _classify_tool_errors({"tool_calls": [held, {**call, **answered,
                                                            "tool_result_meta": {"safety_overridden": True}}]})
    [recovery] = admitted["recovered"]
    assert recovery["status"] == "safety_returned" and recovery["recovered_by_call_index"] == 2
    assert [item["status"] for item in admitted["unresolved"]] == [answered["status"]]
    unproven = _classify_tool_errors({"tool_calls": [held, {**call, **answered}]})
    assert not unproven["recovered"]
    assert [item["status"] for item in unproven["unresolved"]] == ["safety_returned", answered["status"]]


def test_an_mcp_call_without_arguments_is_identified_by_its_whole_call():
    """Safety reads an MCP call as its exact call, an empty argument object included: only the identical call resolves
    its return; another tool or other arguments do not."""
    from ouroboros.outcomes import _classify_tool_errors

    held = {"tool": "mcp_board__archive_all", "args": {}, "is_error": True, "status": "safety_returned"}
    for later, resolved in (({"tool": "mcp_board__archive_all", "args": {}}, True),
                            ({"tool": "mcp_board__archive_all", "args": {"room": "a"}}, False),
                            ({"tool": "mcp_board__archive_old", "args": {}}, False)):
        classified = _classify_tool_errors({"tool_calls": [held, {**later, "is_error": False, "status": "ok"}]})
        assert bool(classified["recovered"]) is resolved and bool(classified["unresolved"]) is not resolved
