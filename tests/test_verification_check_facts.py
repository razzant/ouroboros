"""#1585: a check that ran is not a criterion that was met.

``verify_and_record`` keeps its string return and its durable receipt; after the
receipt write it publishes the recorded verdict (``verification``) beside the call's
own classification, which stays the legacy adapter's (a handled FAIL is a completed,
``ok`` call). These tests drive the real registry and the real loop wrapper and read
every consumer: the durable tools.jsonl row and trace payload, the live frames, the
model's compact facts, the llm trace, history replay, and the reflection/error
readers that must NOT treat a failed criterion as a failed call.
"""
from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests._process_environment import process_context as _process_context

process_context = _process_context


_KEYS = {"status", "contract_kind", "expected_match", "check", "check_rendering",
         "criterion_source", "receipt_ts"}


def _receipts(data, task_id):
    from ouroboros.outcomes import verification_receipts_path

    path = verification_receipts_path(data, task_id)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _printing(text):
    return [sys.executable, "-c", f"print({text!r})"]


def _verify(registry, workspace, **args):
    return registry.execute_result("verify_and_record", {
        "contract_kind": "explicit_command", "cwd": str(workspace), **args})


def _legacy(text):
    from ouroboros.tools.tool_result import LegacyTextResultAdapter

    typed = LegacyTextResultAdapter.from_text("verify_and_record", text)
    return typed.status, typed.code


@pytest.mark.parametrize("kind", ["artifact_observation", "no_visible_machine_contract"])
def test_refused_room_verification_without_command_uses_only_its_own_resources(process_context, kind):
    registry, ctx, _, data = process_context
    ctx.workspace_root, ctx.workspace_mode, ctx.is_direct_chat = None, "", True
    ctx.task_metadata = {"_project_room_note": "The project folder was refused"}
    artifact = ctx.task_drive_root() / "proof.txt"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("evidence", encoding="utf-8")
    (ctx.repo_dir / "proof.txt").write_text("body fixture", encoding="utf-8")

    args = {"contract_kind": kind}
    if kind == "artifact_observation":
        args["artifact_paths"] = [str(artifact)]
    result = registry.execute_result("verify_and_record", args)
    assert result.status == "ok", result.text
    expected = "observed" if kind == "artifact_observation" else "declared"
    assert _receipts(data, ctx.task_id)[-1]["status"] == expected
    if kind == "artifact_observation":
        for path in (artifact.name, str(ctx.repo_dir / artifact.name)):
            result = registry.execute_result("verify_and_record", {**args, "artifact_paths": [path]})
            assert "REFUSED_OUT_OF_SCOPE" in result.text
            assert _receipts(data, ctx.task_id)[-1]["status"] == "refused_out_of_scope"


@pytest.mark.parametrize("absolute", [False, True])
def test_refused_room_bytes_equal_checks_the_explicit_cwd(process_context, monkeypatch, absolute):
    registry, ctx, _, data = process_context
    ctx.workspace_root, ctx.workspace_mode, ctx.is_direct_chat = None, "", True
    ctx.task_metadata = {"_project_room_note": "The project folder was refused"}
    cwd = ctx.task_drive_root()
    cwd.mkdir(parents=True, exist_ok=True)
    for name in ("a.bin", "b.bin"):
        (cwd / name).write_bytes(b"fixture bytes")
    paths = [str(cwd / name) if absolute else name for name in ("a.bin", "b.bin")]
    args = {"contract_kind": "explicit_metric", "check": ["true"],
            "expected_match": "bytes_equal", "artifact_paths": paths}
    execute = Mock(return_value=subprocess.CompletedProcess(["true"], 0, "", ""))
    monkeypatch.setattr("ouroboros.tools.shell._tracked_subprocess_run", execute)

    result = registry.execute_result("verify_and_record", args)
    assert "CWD_BLOCKED" in result.text
    execute.assert_not_called()
    assert not _receipts(data, ctx.task_id)

    result = registry.execute_result("verify_and_record", {**args, "cwd": "task_drive"})
    assert result.meta["verification"]["status"] == "pass", result.text
    assert execute.call_args.kwargs["cwd"] == str(cwd)
    assert _receipts(data, ctx.task_id)[-1]["matched"] is True


@pytest.fixture
def holding_safety(process_context, monkeypatch):
    registry, _, _, _ = process_context
    safety = Mock(return_value=(False, "⚠️ SAFETY_RETURNED: fixture"))
    monkeypatch.setattr("ouroboros.safety.check_safety", safety)
    monkeypatch.setattr(registry, "_invoke_builtin_handler", Mock(side_effect=AssertionError("handler reached")))
    return safety


@pytest.mark.parametrize("kind,arguments,received", [
    ("visible_verifier", {}, "this call sent none"),
    ("explicit_metric", {"check": []}, "check=[] holds no command"),
    ("explicit_command", {"check": ["", "sample"], "env_from_settings": {"VALUE": "FIXTURE_KEY"}},
     "the supplied check holds no command"),
])
def test_missing_command_returns_before_target_and_safety(
        process_context, holding_safety, monkeypatch, kind, arguments, received):
    registry, ctx, workspace, data = process_context
    monkeypatch.setattr("ouroboros.tools.tool_resolution._normalize_dispatch_path_args_result",
                        Mock(side_effect=AssertionError("target preparation reached")))
    monkeypatch.setattr("ouroboros.config.selection_settings",
                        Mock(side_effect=AssertionError("process settings selected")))
    result = _verify(registry, workspace, contract_kind=kind, **arguments)
    holding_safety.assert_not_called()
    assert (result.status, result.code) == ("error", "TOOL_ARG_ERROR")
    assert f"contract_kind={kind} requires `check`" in result.text and received in result.text
    if "env_from_settings" in arguments:
        assert "sample" not in result.text and "FIXTURE_KEY" not in result.text
    assert _receipts(data, ctx.task_id) == []


def test_unknown_argument_still_precedes_missing_command(process_context, holding_safety):
    registry, ctx, workspace, data = process_context
    result = _verify(registry, workspace, extra_field="sample")
    assert (result.status, result.code) == ("error", "TOOL_ARG_ERROR")
    assert "unsupported argument(s): extra_field" in result.text
    holding_safety.assert_not_called()
    assert _receipts(data, ctx.task_id) == []


def test_disabled_verifier_precedes_missing_command(process_context, holding_safety):
    registry, ctx, workspace, data = process_context
    ctx.task_contract = {"disabled_tools": ["verify_and_record"]}
    result = _verify(registry, workspace)
    assert (result.status, result.code) == ("blocked", "RESOURCE_CONSTRAINT_BLOCKED")
    holding_safety.assert_not_called()
    assert _receipts(data, ctx.task_id) == []


@pytest.mark.parametrize("args", [{}, {"contract_kind": "unlisted_kind"}])
def test_kind_validation_returns_before_target_preparation(process_context, holding_safety, monkeypatch, args):
    registry, ctx, _, data = process_context
    monkeypatch.setattr("ouroboros.tools.tool_resolution._normalize_dispatch_path_args_result",
                        Mock(side_effect=AssertionError("target preparation reached")))
    result = registry.execute_result("verify_and_record", args)
    assert (result.status, result.code) == ("error", "TOOL_ARG_ERROR")
    assert "contract_kind must be one of" in result.text
    holding_safety.assert_not_called()
    assert _receipts(data, ctx.task_id) == []


@pytest.mark.parametrize("kind,check,guard_argv", [
    ("visible_verifier", "echo ok", ["sh", "-c", "echo ok"]),
    (" explicit_command ", ["echo", ""], ["echo", ""]),
    ("explicit_metric", '["echo","ok"]', ["echo", "ok"]),
])
def test_command_reaches_shell_guard_then_safety(
        process_context, holding_safety, monkeypatch, kind, check, guard_argv):
    from ouroboros.tools import registry_guard_process

    registry, ctx, workspace, data = process_context
    guard = Mock(wraps=registry_guard_process._run_shell_safety_check)
    monkeypatch.setattr(registry_guard_process, "_run_shell_safety_check", guard)
    result = _verify(registry, workspace, contract_kind=kind, check=check, expected="ok", timeout=5)
    guard.assert_called_once()
    assert guard.call_args.args[1]["cmd"] == guard_argv
    holding_safety.assert_called_once()
    name, args = holding_safety.call_args.args
    assert name == "verify_and_record" and args["check"] == check and args["timeout_sec"] == 5
    binding = guard.call_args.args[3]
    assert binding is not None
    assert binding is holding_safety.call_args.kwargs["resolved_binding"]
    assert binding.target_path.resolve() == workspace.resolve()
    assert (result.status, result.code) == ("blocked", "SAFETY_RETURNED")
    assert _receipts(data, ctx.task_id) == []


@pytest.mark.parametrize("kind,arguments,receipt_status", [
    ("artifact_observation", {"artifact_paths": ["."]}, "observed"),
    ("no_visible_machine_contract", {"expected": "manual observation"}, "declared"),
    ("delegation_zero_run", {"zero_run_decision": "incomplete", "zero_run_basis": "Fixture leaf never started."},
     "declared"),
])
def test_non_run_kinds_still_record_after_safety(process_context, monkeypatch, kind, arguments, receipt_status):
    registry, ctx, workspace, data = process_context
    safety = Mock(return_value=(True, ""))
    monkeypatch.setattr("ouroboros.safety.check_safety", safety)
    if kind == "delegation_zero_run":
        ctx._configured_actor_bootstrap = {"route_id": "fixture", "physical_started": False}
    result = _verify(registry, workspace, contract_kind=kind, **arguments)
    safety.assert_called_once()
    assert result.status == "ok"
    [receipt] = _receipts(data, ctx.task_id)
    assert (receipt["contract_kind"], receipt["status"]) == (kind, receipt_status)


# ---------------------------------------------------------------------------
# Producer: the verdict is published beside an unchanged call classification
# ---------------------------------------------------------------------------


def test_text_mismatch_is_a_completed_call_with_a_failed_verdict(process_context):
    registry, ctx, workspace, data = process_context
    result = _verify(registry, workspace, check=_printing("hello"), expected="goodbye",
                     criterion_id="C1", criterion_source="task_stated")
    [receipt] = _receipts(data, ctx.task_id)
    fact = dict(result.meta["verification"])
    assert (result.status, result.code) == ("ok", "OK") == _legacy(result.text)
    assert result.text.startswith("verify_and_record [explicit_command] FAIL: exit=0 expected='goodbye'")
    assert set(fact) == _KEYS | {"criterion_id", "matched"}
    assert fact == {
        "status": "fail", "contract_kind": "explicit_command", "expected_match": "substring",
        "matched": False, "check": receipt["check"], "check_rendering": receipt["check_rendering"],
        "criterion_id": "C1", "criterion_source": "task_stated", "receipt_ts": receipt["ts"],
    }
    assert receipt["status"] == "fail" and receipt["matched"] is False and receipt["returncode"] == 0


@pytest.mark.parametrize("mode,expected,output,matches", [
    ("exact", "hello", "hello world", False),
    ("exact", "hello world", "hello world", True),
    ("exact_line", "two", "one\ntwo three", False),
    ("json_equals", '{"a": 1}', '{"a": 2}', False),
])
def test_each_match_mode_reports_its_own_evaluated_match(process_context, mode, expected, output, matches):
    registry, ctx, workspace, data = process_context
    result = _verify(registry, workspace, check=_printing(output), expected=expected, expected_match=mode)
    fact = result.meta["verification"]
    assert (fact["expected_match"], fact["matched"]) == (mode, matches)
    assert fact["status"] == ("pass" if matches else "fail") == _receipts(data, ctx.task_id)[-1]["status"]
    assert (result.status, result.code) == ("ok", "OK")


def test_no_expected_text_means_no_comparison_ran(process_context):
    from ouroboros.tools.process_facts import consume_last_process_facts

    registry, ctx, workspace, data = process_context
    consume_last_process_facts()
    result = _verify(registry, workspace, check=[sys.executable, "-c", "raise SystemExit(3)"])
    fact = result.meta["verification"]
    assert fact["status"] == "fail" and "matched" not in fact
    # The exit stays a process fact on its own channel, never a second schema here.
    assert "exit_code" not in fact and "returncode" not in fact
    assert consume_last_process_facts()["exit_code"] == 3
    assert _receipts(data, ctx.task_id)[-1]["matched"] is None
    assert (result.status, result.code) == ("ok", "OK")


def test_timeout_records_no_comparison_in_receipt_and_published_fact(process_context, monkeypatch):
    registry, ctx, workspace, data = process_context

    def timeout(cmd, **_kwargs):
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr("ouroboros.tools.shell._tracked_subprocess_run", timeout)
    result = _verify(registry, workspace, check=_printing("x"), expected="x")
    receipt = _receipts(data, ctx.task_id)[-1]
    fact = result.meta["verification"]
    assert receipt["matched"] is None and receipt["returncode"] is None
    assert "check_unconfirmed" not in receipt and "check_unconfirmed" not in fact
    assert "operation_outcome" not in result.meta  # the primary wait's legacy quota semantics stand
    from ouroboros._outcome_receipts import verification_receipt_ledger_row
    assert verification_receipt_ledger_row(receipt)["matched"] is None
    # Historical receipts are not rewritten by this new producer convention.
    assert verification_receipt_ledger_row(dict(receipt, matched=False))["matched"] is False
    assert fact["status"] == "fail" and "matched" not in fact
    assert fact["detail"].startswith("check timed out after")
    assert (result.status, result.code) == ("ok", "OK") == _legacy(result.text)


@pytest.mark.parametrize("case,prefix,status", [
    ("differ", "bytes differ at offset 3", "fail"),
    ("missing", "bytes_equal: file not found: b.bin", "fail"),
    ("equal", "bytes_equal: a.bin == b.bin", "pass"),
])
def test_bytes_equal_keeps_the_producers_own_detail(process_context, case, prefix, status):
    registry, ctx, workspace, data = process_context
    (workspace / "a.bin").write_bytes(b"abcdef")
    if case != "missing":
        (workspace / "b.bin").write_bytes(b"abcdef" if case == "equal" else b"abcXef")
    result = _verify(registry, workspace, check=[sys.executable, "-c", "pass"], expected_match="bytes_equal",
                     artifact_paths=["a.bin", "b.bin"])
    fact = result.meta["verification"]
    # A missing file is not "differing bytes": no byte verdict, so no `matched`, and the
    # recorded sentence and the durable nullable match both say which it was.
    assert fact["detail"].startswith(prefix) and fact["status"] == status
    assert fact.get("matched", "absent") == {"differ": False, "missing": "absent", "equal": True}[case]
    assert fact["expected_match"] == "bytes_equal"
    from ouroboros._outcome_receipts import verification_receipt_ledger_row
    receipt = _receipts(data, ctx.task_id)[-1]
    match = {"differ": False, "missing": None, "equal": True}[case]
    assert receipt["matched"] is match
    assert verification_receipt_ledger_row(receipt)["matched"] is match


@pytest.mark.parametrize("file_observation", [False, True])
def test_receipt_custody_failure_stays_an_error_without_a_recorded_verdict(process_context, monkeypatch, file_observation):
    registry, ctx, workspace, data = process_context
    monkeypatch.setattr("ouroboros.tools.verify.append_verification_receipt", lambda *_a, **_k: False)
    args = ({"contract_kind": "artifact_observation", "artifact_paths": ["missing.txt"]} if file_observation
            else {"check": _printing("hello"), "expected": "goodbye"})
    result = _verify(registry, workspace, **args)
    assert (result.status, result.code) == ("error", "TOOL_ERROR")
    assert "receipt_custody_failed" in result.text and "verification" not in result.meta
    assert _receipts(data, ctx.task_id) == []


@pytest.mark.parametrize("secret", ["1", "a"])
def test_selected_secret_cannot_rewrite_the_verdict_vocabulary(process_context, monkeypatch, secret):
    registry, ctx, workspace, data = process_context
    monkeypatch.setattr("ouroboros.config.load_settings", lambda: {"CUSTOM_KEY": secret})
    result = _verify(registry, workspace, check=[sys.executable, "-c", "import os; print(os.environ['TOKEN'])"],
                     expected="zzz", env_from_settings={"TOKEN": "CUSTOM_KEY"})
    receipt = _receipts(data, ctx.task_id)[-1]
    fact = result.meta["verification"]
    assert (fact["status"], fact["contract_kind"], fact["expected_match"], fact["criterion_source"]) == (
        "fail", "explicit_command", "substring", "agent_defined")
    assert fact["receipt_ts"] == receipt["ts"] and fact["check_rendering"] == receipt["check_rendering"]
    assert fact["check"] == receipt["check"]  # the identity text is masked exactly as the receipt's


def test_wide_characters_stay_inside_the_result_meta_bound(process_context):
    registry, ctx, workspace, data = process_context
    wide = "\U0001F600" * 400
    result = _verify(registry, workspace, check=[sys.executable, "-c", "pass", wide], expected="absent",
                     criterion_id=wide)
    fact = result.meta["verification"]
    assert fact["status"] == "fail" and len(fact["criterion_id"]) == 120
    assert "truncated" in fact["check"]
    receipt = _receipts(data, ctx.task_id)[-1]
    assert receipt["returncode"] == 0 and receipt["matched"] is False


# ---------------------------------------------------------------------------
# The real loop wrapper and every downstream consumer
# ---------------------------------------------------------------------------


def _loop(process_context):
    registry, ctx, workspace, data = process_context
    frames = []
    ctx.event_queue = SimpleNamespace(put_nowait=lambda env: frames.append(env.get("data", env)), put=None)
    logs = data / "logs"
    logs.mkdir(exist_ok=True)
    counter = iter(range(1, 100))

    def call(**args):
        from ouroboros.loop_tool_execution import _execute_with_timeout

        tc = {"id": f"call-{next(counter)}", "function": {"name": "verify_and_record", "arguments": json.dumps(
            {"contract_kind": "explicit_command", "cwd": str(workspace), **args})}}
        return _execute_with_timeout(registry, tc, logs, 120, ctx.task_id)

    return call, frames, logs, ctx, data


def _tool_rows(logs):
    return [json.loads(line) for line in (logs / "tools.jsonl").read_text(encoding="utf-8").splitlines()]


def test_failed_check_reaches_every_consumer_as_one_completed_call(process_context):
    from ouroboros.loop_tool_execution import process_tool_results
    from ouroboros.observability import read_call_payload
    from ouroboros.outcomes import _OK_TOOL_STATUSES, _classify_tool_errors
    from ouroboros.post_task_synthesis import task_tool_metrics
    from ouroboros.tool_call_log import replay_evidence
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY

    call, frames, logs, ctx, data = _loop(process_context)
    exec_result = call(check=_printing("hello"), expected="goodbye", criterion_id="C1")
    verdict = exec_result["result_meta"]["verification"]
    assert exec_result["is_error"] is False and exec_result["result_meta"]["status"] == "ok"
    assert verdict["status"] == "fail" and verdict["matched"] is False
    # Durable record: the tools.jsonl settlement and the trace payload.
    settled = _tool_rows(logs)[-1]
    assert (settled["type"], settled["status"], settled["is_error"]) == ("tool_call", "ok", False)
    assert settled["tool_result_meta"]["verification"] == verdict and settled["exit_code"] == 0
    _manifest, payload, _ = read_call_payload(data, task_id=ctx.task_id, call_id=exec_result["trace_ref"]["call_id"])
    assert payload["semantic_ok"] is True and payload["result_meta"]["verification"] == verdict
    # Live: the settled frame and the finished frame both carry the verdict, once each.
    live = {frame.get("type"): frame for frame in frames}
    assert live["tool_call"]["tool_result_meta"]["verification"] == verdict
    finished = live["tool_call_finished"]
    assert finished["verification"] == verdict and finished["is_error"] is False and finished["exit_code"] == 0
    assert finished["invocation_id"] == settled["invocation_id"]
    # Model view and trace: compact facts on the canonical row, the full verdict on the trace row.
    messages, llm_trace = [], {"tool_calls": []}
    assert process_tool_results([exec_result], messages, llm_trace, lambda _m: None) == 0
    facts = messages[-1][TOOL_RESULT_RECORD_KEY]["facts"]
    assert facts["verification"] == {"status": "fail", "contract_kind": "explicit_command",
                                     "expected_match": "substring", "matched": False, "criterion_id": "C1",
                                     "criterion_source": "agent_defined"}
    assert (facts["status"], facts["is_error"], facts["exit_code"]) == ("ok", False, 0)
    [row] = llm_trace["tool_calls"]
    assert row["verification"] == verdict and row["status"] == "ok"
    # No error bucket and no error in the task-facts census, for a handled criterion failure.
    assert not row["is_error"] and row["status"] in _OK_TOOL_STATUSES
    assert task_tool_metrics(llm_trace)["tool_errors"] == 0
    assert not any(_classify_tool_errors(llm_trace).values())
    # History replay: the settled observation carries the verdict and the live preview.
    observation = next(o for o in replay_evidence(data, ctx.task_id)["observations"] if o["fact"] == "settled")
    assert (observation["status"], observation["verification"]) == ("ok", verdict)
    assert observation["result_preview"] == finished["result_preview"]
    assert observation["key"] == f"tool:{ctx.task_id}:{finished['invocation_id']}"
    assert observation["ts"] == settled["ts"] and observation["exit_code"] == 0


def test_cmp_timeout_reaches_compact_call_facts_and_history_without_a_primary_timeout(process_context, monkeypatch):
    from ouroboros.loop_tool_execution import process_tool_results
    from ouroboros.task_finalization import _prior_tools_allow_quota_continue
    from ouroboros.tool_call_log import replay_evidence
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY
    from ouroboros.workspace_executor import ExecutorResult

    call, frames, logs, ctx, data = _loop(process_context)
    paths = ["a.bin", "b.bin"]
    for name in paths:
        (ctx.workspace_root / name).write_bytes(b"x")
    commands = []

    def execute(_ctx, cmd, _cwd, timeout, **_kwargs):
        commands.append(cmd)
        if cmd[0] == "cmp":
            raise subprocess.TimeoutExpired(cmd, timeout)
        if cmd == ["true"]:
            return ExecutorResult(0, operation_outcome="completed")
        return ExecutorResult(1, operation_outcome="unknown")  # CLI exit, not the file probe's

    monkeypatch.setattr("ouroboros.tools.shell._executor_can_run_cwd", lambda *_a, **_k: True)
    monkeypatch.setattr("ouroboros.workspace_executor.execute", execute)
    # A selected Settings value must not erase the same word when it is host vocabulary.
    monkeypatch.setattr("ouroboros.config.load_settings", lambda: {"FIXTURE_KEY": "timeout", "PROBE_KEY": "unavailable"})
    result = call(check=["true"], expected_match="bytes_equal", artifact_paths=paths,
                  env_from_settings={"VALUE": "FIXTURE_KEY", "PROBE": "PROBE_KEY"})
    [receipt] = _receipts(data, ctx.task_id)
    [finished] = [f for f in frames if f.get("type") == "tool_call_finished"]
    [seen] = [o for o in replay_evidence(data, ctx.task_id)["observations"] if o["fact"] == "settled"]
    row = _tool_rows(logs)[-1]
    fact = result["result_meta"]["verification"]
    assert commands == [["true"], ["cmp", "--", *paths],
                        *(["sh", "-c", 'test -e "$1"', "_", path] for path in paths)]
    assert receipt["comparison_cause"] == fact["comparison_cause"] == "timeout" and receipt["matched"] is None
    assert receipt["artifact_lifecycle"] == [
        {"path": path, "exists_after": None, "check_surface": "unavailable"} for path in paths]
    assert "artifacts_missing_after" not in receipt and "absent after check:" not in result["result"]
    assert "matched" not in fact and not {"timed_out", "check_unconfirmed"}.intersection(receipt) and not result["is_error"]
    assert row["tool_result_meta"]["verification"] == finished["verification"] == seen["verification"] == fact
    assert all(r["exit_code"] == 0 and "timed_out" not in r for r in (row, finished, seen))
    messages, trace = [], {"tool_calls": []}
    assert process_tool_results([result], messages, trace, lambda _m: None) == 0
    assert messages[-1][TOOL_RESULT_RECORD_KEY]["facts"]["verification"]["comparison_cause"] == "timeout"
    assert row["tool_result_meta"]["operation_outcome"] == "unknown"
    assert not _prior_tools_allow_quota_continue(trace["tool_calls"])


@pytest.mark.parametrize("outcome,cmp_exit,matched,written", [
    pytest.param("completed", 0, True, True, id="confirmed-equal"),
    pytest.param("completed", 1, False, True, id="confirmed-different"),
    pytest.param("unknown", 0, None, True, id="unknown-cli-zero"),
    pytest.param("unknown", 1, None, True, id="unknown-cli-one"),
    pytest.param("not_started", None, None, True, id="cmp-start-refused"),
    pytest.param("not_started", None, None, False, id="cmp-start-refused-write-failed"),
    pytest.param("unknown", 0, None, False, id="cmp-unconfirmed-write-failed"),
    pytest.param("timeout", None, None, False, id="cmp-timeout-write-failed"),
])
def test_cmp_completion_fact_reaches_quota_continue(process_context, monkeypatch, outcome, cmp_exit, matched, written):
    from ouroboros.loop_tool_execution import process_tool_results
    from ouroboros.task_finalization import _prior_tools_allow_quota_continue
    from ouroboros.workspace_executor import ExecutorResult

    call, _, logs, ctx, data = _loop(process_context)
    paths = ["a.bin", "b.bin"]
    for i, name in enumerate(paths):
        (ctx.workspace_root / name).write_bytes(b"y" if i and cmp_exit else b"x")

    def execute(_ctx, cmd, _cwd, timeout, **_kwargs):
        if cmd == ["cmp", "--", *paths]:
            if outcome == "timeout":
                raise subprocess.TimeoutExpired(cmd, timeout)
            if outcome == "not_started":
                refused = FileNotFoundError("cmp fixture")
                refused.process_not_started = True
                raise refused
            return ExecutorResult(cmp_exit, operation_outcome=outcome)
        return ExecutorResult(0, operation_outcome="completed")

    monkeypatch.setattr("ouroboros.tools.shell._executor_can_run_cwd", lambda *_a, **_k: True)
    monkeypatch.setattr("ouroboros.workspace_executor.execute", execute)
    # The selected Settings value is secret text, not the typed outcome of the invocation.
    monkeypatch.setattr("ouroboros.config.load_settings", lambda: {"FIXTURE_KEY": "unknown"})
    if not written:
        monkeypatch.setattr("ouroboros.tools.verify.append_verification_receipt", lambda *_a, **_k: False)
    result = call(check=["true"], expected_match="bytes_equal", artifact_paths=paths,
                  env_from_settings={"VALUE": "FIXTURE_KEY"})
    unsettled = outcome in ("unknown", "timeout")
    trace = {"tool_calls": []}
    assert process_tool_results([result], [], trace, lambda _m: None) == (0 if written else 1)
    [row] = trace["tool_calls"]
    meta = row["tool_result_meta"]
    assert _tool_rows(logs)[-1]["tool_result_meta"] == meta
    assert meta.get("operation_outcome") == ("unknown" if unsettled else None)
    assert _prior_tools_allow_quota_continue(trace["tool_calls"]) is (written and not unsettled)
    if not written:
        assert (row["tool_result_status"], row["tool_result_code"]) == ("error", "TOOL_ERROR")
        assert "verification" not in meta and not _receipts(data, ctx.task_id)
        assert "receipt_custody_failed" in result["result"]
        assert ("inspect the executor's state" in result["result"]) is unsettled
        assert ("retry after receipt custody recovers" in result["result"]) is not unsettled
        return
    [receipt] = _receipts(data, ctx.task_id)
    assert receipt["matched"] is matched and receipt["returncode"] == 0
    assert receipt["status"] == ("pass" if matched is True else "fail")
    assert not {"operation_outcome", "timed_out", "check_unconfirmed"}.intersection(receipt)
    assert (row["status"], row["tool_result_status"], row["tool_result_code"], row["exit_code"]) == ("ok", "ok", "OK", 0)
    if matched is None:
        assert "matched" not in meta["verification"] and "operation_outcome" not in meta["verification"]
        assert meta["verification"]["comparison_cause"] == receipt["comparison_cause"] == (
            "unconfirmed" if outcome == "unknown" else outcome)
    else:
        assert "operation_outcome" not in meta
        assert meta["verification"]["matched"] is matched and "comparison_cause" not in receipt


@pytest.mark.parametrize("cli_exit,match_args", [
    pytest.param(0, {"expected": "marker"}, id="cli-zero-with-matching-output"),
    pytest.param(1, {"expected_match": "bytes_equal", "artifact_paths": ["a.bin", "b.bin"]}, id="cli-one-before-cmp"),
])
def test_unconfirmed_primary_records_no_exit_or_match(process_context, monkeypatch, cli_exit, match_args):
    from ouroboros._outcome_receipts import red_check_fact, verification_receipt_ledger_row
    from ouroboros.loop_tool_execution import process_tool_results
    from ouroboros.task_finalization import _prior_tools_allow_quota_continue
    from ouroboros.tool_call_log import replay_evidence
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY
    from ouroboros.workspace_executor import ExecutorResult

    call, frames, logs, ctx, data = _loop(process_context)
    argv = ["fixture-check", "one argument"]
    output = "marker\nunknown"
    if paths := match_args.get("artifact_paths"):
        for path in paths:
            (ctx.workspace_root / path).write_bytes(b"same bytes from before the check")
        output += "\n" + "x" * 5000
    execute = Mock(return_value=ExecutorResult(cli_exit, output, operation_outcome="unknown"))
    monkeypatch.setattr("ouroboros.tools.shell._executor_can_run_cwd", lambda *_a, **_k: True)
    monkeypatch.setattr("ouroboros.workspace_executor.execute", execute)
    # The same spelling is a selected secret in stdout and an executor fact in metadata.
    monkeypatch.setattr("ouroboros.config.load_settings", lambda: {"FIXTURE_KEY": "unknown"})
    result = call(check=argv, env_from_settings={"VALUE": "FIXTURE_KEY"}, **match_args)
    execute.assert_called_once()  # no second command for cmp or artifact probes
    assert execute.call_args.args[1] == argv
    [receipt] = _receipts(data, ctx.task_id)
    why = "the executor did not confirm that the check finished"
    assert receipt["status"] == "fail" and receipt["returncode"] is None and receipt["matched"] is None
    assert receipt["check"] == "fixture-check 'one argument'" and "check_rendering" in receipt
    assert why in receipt["summary"] and why in result["result"]
    for text in (receipt["summary"], result["result"]):
        assert "Captured masked output:" in text and "marker" in text and "unknown" not in text
    if paths:
        assert receipt["output_source"]["size"] > 5000
    assert not {"timed_out", "signal", "comparison_cause", "comparison_detail",
                "artifact_lifecycle", "artifacts_missing_after"}.intersection(receipt)
    ledger = verification_receipt_ledger_row(receipt)
    red = red_check_fact([receipt])
    assert receipt["check_unconfirmed"] is ledger["check_unconfirmed"] is red["check_unconfirmed"] is True
    assert ledger["returncode"] is red["exit_code"] is None
    assert (result["tool_result"].status, result["tool_result"].code, result["is_error"]) == ("ok", "OK", False)
    fact = result["result_meta"]["verification"]
    assert fact["status"] == "fail" and why in fact["detail"] and fact["check_unconfirmed"] is True
    assert not {"matched", "comparison_cause", "operation_outcome"}.intersection(fact)
    [finished] = [frame for frame in frames if frame.get("type") == "tool_call_finished"]
    [seen] = [o for o in replay_evidence(data, ctx.task_id)["observations"] if o["fact"] == "settled"]
    row = _tool_rows(logs)[-1]
    assert row["tool_result_meta"]["verification"] == finished["verification"] == seen["verification"] == fact
    assert row["tool_result_meta"]["operation_outcome"] == "unknown"
    for evidence in (row, finished, seen):
        assert not {"exit_code", "signal", "timed_out"}.intersection(evidence)
    messages, trace = [], {"tool_calls": []}
    assert process_tool_results([result], messages, trace, lambda _m: None) == 0
    assert messages[-1][TOOL_RESULT_RECORD_KEY]["facts"]["verification"]["check_unconfirmed"] is True
    assert not _prior_tools_allow_quota_continue(trace["tool_calls"])


@pytest.mark.parametrize("outcome", ["completed", "unknown"])
def test_receipt_custody_failure_does_not_reparse_masked_text(process_context, monkeypatch, outcome):
    from ouroboros.workspace_executor import ExecutorResult

    registry, ctx, workspace, data = process_context
    monkeypatch.setattr("ouroboros.config.load_settings", lambda: {"FIXTURE_KEY": "ERROR"})
    monkeypatch.setattr("ouroboros.tools.shell._executor_can_run_cwd", lambda *_a, **_k: True)
    monkeypatch.setattr("ouroboros.workspace_executor.execute",
                        Mock(return_value=ExecutorResult(0, "sample ERROR", operation_outcome=outcome)))
    monkeypatch.setattr("ouroboros.tools.verify.append_verification_receipt", lambda *_a, **_k: False)
    result = _verify(registry, workspace, check=["fixture-check"], env_from_settings={"VALUE": "FIXTURE_KEY"})
    unsettled = outcome == "unknown"
    assert (result.status, result.code) == ("error", "TOOL_ERROR")
    assert result.meta.get("operation_outcome") == ("unknown" if unsettled else None)
    assert "verification" not in result.meta
    assert "receipt_custody_failed" in result.text and "ERROR" not in result.text
    assert ("did not confirm that the check finished" in result.text) is unsettled
    assert ("inspect the executor's state" in result.text) is unsettled
    assert ("retry after receipt custody recovers" in result.text) is not unsettled
    assert _receipts(data, ctx.task_id) == []


def test_failed_then_passing_check_keeps_both_verdicts_and_counts_no_error(process_context):
    from ouroboros.loop_tool_execution import process_tool_results
    from ouroboros.tool_call_log import replay_evidence

    call, _frames, _logs, ctx, data = _loop(process_context)
    target = ctx.workspace_root / "out.txt"
    target.write_text("draft\n", encoding="utf-8")
    check = [sys.executable, "-c", f"print(open({str(target)!r}).read())"]
    first = call(check=check, expected="final")
    target.write_text("final\n", encoding="utf-8")
    second = call(check=check, expected="final")
    llm_trace = {"tool_calls": []}
    assert process_tool_results([first, second], [], llm_trace, lambda _m: None) == 0
    assert [row["verification"]["status"] for row in llm_trace["tool_calls"]] == ["fail", "pass"]
    settled = [o for o in replay_evidence(data, ctx.task_id)["observations"] if o["fact"] == "settled"]
    assert [(o["status"], o["verification"]["status"]) for o in settled] == [("ok", "fail"), ("ok", "pass")]
    assert "result_preview" in settled[0] and "result_preview" not in settled[1]
    assert [r["status"] for r in _receipts(data, ctx.task_id)] == ["fail", "pass"]


def test_custody_failure_through_the_loop_stays_one_error_without_a_verdict(process_context, monkeypatch):
    from ouroboros.tool_call_log import replay_evidence

    monkeypatch.setattr("ouroboros.tools.verify.append_verification_receipt", lambda *_a, **_k: False)
    call, frames, _logs, ctx, data = _loop(process_context)
    exec_result = call(check=_printing("hello"), expected="goodbye")
    assert exec_result["is_error"] is True and "verification" not in exec_result["result_meta"]
    finished = next(frame for frame in frames if frame.get("type") == "tool_call_finished")
    assert finished["is_error"] is True and "verification" not in finished
    settled = next(o for o in replay_evidence(data, ctx.task_id)["observations"] if o["fact"] == "settled")
    assert settled["status"] == "error" and "verification" not in settled


@pytest.mark.parametrize("kind", ["missing", "unnamed", "observed", "refused"])
def test_artifact_observation_only_publishes_a_recorded_failure(process_context, kind):
    from ouroboros.tool_call_log import replay_evidence

    call, frames, logs, ctx, data = _loop(process_context)
    (ctx.workspace_root / "report.txt").write_text("report", encoding="utf-8")
    paths = {"missing": ["missing.txt"], "unnamed": [], "observed": ["report.txt"],
             "refused": [str(ctx.repo_dir / "private.txt")]}[kind]
    result = call(contract_kind="artifact_observation", artifact_paths=paths)
    [receipt] = _receipts(data, ctx.task_id)
    assert receipt["status"] == {"missing": "fail", "unnamed": "fail", "observed": "observed",
                                 "refused": "refused_out_of_scope"}[kind]
    [row] = [r for r in _tool_rows(logs) if r["type"] == "tool_call"]
    [finished] = [r for r in frames if r.get("type") == "tool_call_finished"]
    [seen] = [r for r in replay_evidence(data, ctx.task_id)["observations"] if r["fact"] == "settled"]
    assert seen["key"] == f"tool:{ctx.task_id}:{row['invocation_id']}" and seen["status"] == "ok"
    assert not result["is_error"] and not finished["is_error"]
    fact = row["tool_result_meta"].get("verification")
    assert fact == finished.get("verification") == seen.get("verification")
    if receipt["status"] == "fail":
        assert fact["status"] == "fail" and fact["contract_kind"] == "artifact_observation"
        assert fact["paths_named"] is bool(paths) and "matched" not in fact
        assert ("missing.txt" if paths else "no artifact_paths") in fact["detail"]
        assert seen.get("exit_code") is None
    else:
        assert fact is None


def test_replay_ignores_rows_without_a_typed_verdict():
    from ouroboros.tool_call_log import _check_verdict

    assert _check_verdict({"tool_result_meta": None}) == {}
    assert _check_verdict({"tool_result_meta": {"verification": "fail"}}) == {}
    assert _check_verdict({"result_preview": "verify_and_record [explicit_command] FAIL"}) == {}
