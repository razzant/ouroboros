"""Generation-only catalog admission and attempt-bound video trace results."""

import json
import sys
from threading import Event

import httpx
import pytest

from ouroboros import consciousness_authority, loop_tool_execution as execution, task_pacing
from ouroboros.contracts.task_constraint import TaskConstraint
from ouroboros.outcomes import build_verification_ledger, derive_loop_outcome, reviewable_effect_projection
from ouroboros.task_results import write_task_result
from ouroboros.tool_policy import select_tool_schemas
from ouroboros.tools.registry import ToolContext, ToolRegistry
from ouroboros.tools.tool_discovery import bind_resident_schemas
from ouroboros.tools.tool_result import TOOL_CODE_SPECS, ToolResult
from tests._safety_fixtures import settings_install as install_fixture

settings_install = install_fixture


_GENERATE = {"prompt": "A paper boat on a pond", "model": "openrouter::fixture/video",
             "duration": 5, "resolution": "720p", "aspect_ratio": "16:9", "wait_sec": 0}
_CALLS = {"list_video_models": {}, "generate_video": _GENERATE, "recover_video": {"request_id": "fixture"}}
_EFFECT_TOOLS = {"generate_video", "recover_video"}


@pytest.fixture
def registry(tmp_path, monkeypatch, settings_install):
    settings_install.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda *a, **kw: pytest.fail("unexpected provider HTTP"))
    repo, workspace, drive = (tmp_path / name for name in ("repo", "workspace", "drive"))
    for path in (repo, workspace, drive):
        path.mkdir()
    ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id="video-task",
                      workspace_root=workspace, workspace_mode="external")
    write_task_result(drive, ctx.task_id, "running", chat_id=1)
    reg = ToolRegistry(repo, drive)
    reg.set_context(ctx)
    return reg


def _returned(ctx, **_kwargs):
    return ToolResult(status="ok", code="OK", text="Reached the permitted handler.")


def _stop_at_handler(ctx, **_kwargs):
    pytest.fail("a boundary refusal entered the handler")


@pytest.mark.parametrize("frozen", [False, True], ids=["package-scan", "frozen-list"])
def test_video_tools_are_registered_but_cold(monkeypatch, registry, frozen):
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    reg = ToolRegistry(registry._ctx.repo_dir, registry._ctx.drive_root)
    reg.set_context(registry._ctx)
    schemas = reg.schemas()
    names = {row["function"]["name"] for row in schemas}
    assert _CALLS.keys() <= names and "inspect_video" not in names
    for mode in ("nano", "low", "max"):
        standing = select_tool_schemas(schemas, context_mode=mode, standing_pins=())
        assert not _CALLS.keys() & set(standing.chosen)
    bind_resident_schemas(reg, list(standing.schemas), gateway=True)
    reg.override_handler("list_video_models", _returned)
    result = reg.execute_result("call_tool", {"name": "list_video_models", "arguments": {}})
    assert result.code == "OK" and "Reached the permitted handler" in result.text


@pytest.mark.parametrize("profile", ["acting", "readonly", "observe", "network-disabled"],
                         ids=["child-artifacts", "child-discovery-only", "observe-dispatch-only", "offline"])
def test_video_access_matches_image_tools(registry, profile):
    ctx = registry._ctx
    if profile == "acting":
        ctx.task_constraint = TaskConstraint(mode="acting_subagent", surface="external_workspace",
                                             write_root=str(ctx.workspace_root), allow_enable=False)
    elif profile == "readonly":
        ctx.task_constraint = TaskConstraint(mode="local_readonly_subagent", allow_enable=False)
    elif profile == "observe":
        ctx.task_metadata = {"initiator": "consciousness", "consciousness_autonomy": "observe",
                             "disabled_tools": consciousness_authority.disabled_tools_for("observe")}
    else:
        ctx.task_metadata = {"allowed_resources": {"network": False}}
    registry.set_context(ctx)
    for name, args in _CALLS.items():
        hidden = profile == "network-disabled" or (profile == "readonly" and name in _EFFECT_TOOLS)
        blocked = hidden or (profile == "observe" and name in _EFFECT_TOOLS)
        assert (registry.get_schema_by_name(name) is None) == hidden
        registry.override_handler(name, _stop_at_handler if blocked else _returned)
        result = registry.execute_result(name, args)
        if profile == "network-disabled":
            assert result.code == "RESOURCE_CONSTRAINT_BLOCKED" and "network" in result.text.lower()
        elif blocked:
            assert result.status == "blocked"
        else:
            assert result.code == "OK"


def test_video_presence_grant_does_not_add_recovery_or_delivery(registry):
    from ouroboros.presence_authority import presence_ceiling_payload
    from tests._presence_authority_fixtures import _ceiling
    from tests.frozen_presence_capabilities import PresenceToolTarget

    ceiling = _ceiling(PresenceToolTarget("builtin", "generate_video"))
    ctx = registry._ctx
    ctx.task_contract = {"capability_ceiling": presence_ceiling_payload(ceiling)}
    registry.set_context(ctx)
    registry.override_handler("generate_video", _returned)
    assert registry.execute_result("generate_video", _GENERATE).code == "OK"
    for name in ("list_video_models", "recover_video", "send_video"):
        assert registry.get_schema_by_name(name) is None
        registry.override_handler(name, _stop_at_handler)
        assert "PRESENCE_CAPABILITY_BLOCKED" in registry.execute_result(name, _CALLS.get(name, {})).text


def test_video_generation_and_recovery_can_be_held_before_handler(registry, monkeypatch):
    def supervisor(name, args, *, declared_policy, **_kwargs):
        assert declared_policy == ("check" if name in _EFFECT_TOOLS else "skip")
        return (False, "SAFETY_RETURNED: fixture refusal") if name in _EFFECT_TOOLS else (True, "")

    monkeypatch.setattr("ouroboros.safety.check_safety", supervisor)
    registry.override_handler("list_video_models", _returned)
    assert registry.execute_result("list_video_models", {}).code == "OK"
    for name in sorted(_EFFECT_TOOLS):
        registry.override_handler(name, _stop_at_handler)
        assert registry.execute_result(name, _CALLS[name]).code == "SAFETY_RETURNED"


def test_video_network_tools_share_the_task_deadline_clamp(registry, monkeypatch):
    monkeypatch.setattr("ouroboros.deadline_utils.deadline_remaining_sec", lambda _: 40)
    monkeypatch.setattr(task_pacing, "effective_finalization_reserve_sec", lambda _: 15)
    for name, args in _CALLS.items():
        assert execution._get_tool_timeout(registry, name, args) == 25


def _trace_call(registry, trace, name, args, *, timeout=None):
    ctx = registry._ctx
    # The model's call id may repeat in a later turn; it is not the paid or host identity.
    tc = {"id": "reused-id", "function": {"name": name, "arguments": json.dumps(args)}}
    common = (registry, tc, ctx.drive_root / "logs")
    if timeout is None:
        row = execution._execute_single_tool(*common, task_id=ctx.task_id)
    else:
        row = execution._execute_with_timeout(*common, timeout_sec=timeout, task_id=ctx.task_id)
    errors = execution.process_tool_results([row], [], trace, lambda _: None, tools=registry)
    assert errors == int(trace["tool_calls"][-1]["is_error"])
    return row["tool_result"]


def _video_return(code, attempt="fixture", *, artifact=False, invocation=None, create_rejected=False):
    meta = {"artifact_registered": artifact}
    if attempt is not None:
        meta["video_attempt_id"] = attempt
    if invocation is not None:
        meta["video_origin_invocation_id"] = invocation
    if create_rejected:
        meta["video_create_rejected"] = True
    return ToolResult(status=TOOL_CODE_SPECS[code].status, code=code, text=code, meta=meta)


def test_pending_video_trace_is_an_observation_until_collection(registry):
    def pending(ctx, **_):
        return _video_return("VIDEO_GENERATION_PENDING")

    registry.override_handler("generate_video", pending)
    registry.override_handler("recover_video", pending)
    trace = {"tool_calls": []}
    for name in ("generate_video", "recover_video"):
        assert _trace_call(registry, trace, name, _CALLS[name]).code == "VIDEO_GENERATION_PENDING"
    assert not reviewable_effect_projection(trace)
    registry.override_handler("recover_video", lambda ctx, **_: _video_return("OK", artifact=True))
    _trace_call(registry, trace, "recover_video", _CALLS["recover_video"])
    assert [effect["index"] for effect in reviewable_effect_projection(trace)] == [2]
    outcome = derive_loop_outcome("Collected.", {}, trace)
    ledger = build_verification_ledger(task={}, loop_outcome=outcome, llm_trace=trace, artifact_bundle={})
    assert [e["status"] for e in ledger["entries"] if e["kind"] == "tool_call"] == ["video_generation_pending"] * 2
    assert ledger["summary"]["has_failures"] is False


def _execution(trace):
    return derive_loop_outcome("Video result.", {}, trace)["outcome_axes"]["execution"]


@pytest.mark.parametrize("name", ["generate_video", "recover_video"])
def test_video_exact_admitted_repeat_retires_only_its_safety_hold(registry, monkeypatch, name):
    from ouroboros.safety_records import SafetyNote

    decisions = iter(((False, "SAFETY_RETURNED: fixture refusal"),
                      (True, SafetyNote("SAFETY_NOTE: fixture release", overridden=True))))
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **kw: next(decisions))
    registry.override_handler(name, lambda ctx, **_: _video_return("VIDEO_OUTCOME_UNKNOWN"))
    trace = {"tool_calls": []}
    assert _trace_call(registry, trace, name, _CALLS[name]).code == "SAFETY_RETURNED"
    assert _trace_call(registry, trace, name, _CALLS[name]).meta["safety_overridden"] is True
    axes = _execution(trace)
    [recovery] = axes["recoveries"]
    assert recovery["status"] == "safety_returned" and recovery["recovered_by_call_index"] == 2
    assert [e["status"] for e in axes["unresolved_tool_errors"]] == ["error"]


@pytest.mark.parametrize("name,held,admitted", [
    ("generate_video", _GENERATE, {**_GENERATE, "prompt": "A different clip"}),
    ("generate_video", _GENERATE, {**_GENERATE, "wait_sec": 30}),
    ("generate_video", _GENERATE, {**_GENERATE, "model": "openrouter@other::fixture/video"}),
    ("generate_video", {**_GENERATE, "model": "fixture/video"}, None),
    ("generate_video", {**_GENERATE, "model": "openrouter::"}, None),
    ("generate_video", {**_GENERATE, "model": "openrouter::bad model"}, None),
    ("generate_video", {**_GENERATE, "prompt": "*** REDACTED ***"}, None),
    ("generate_video", {**_GENERATE, "prompt": "[REDACTED_PRIVATE_KEY]"}, None),
    ("generate_video", {**_GENERATE, "prompt": "<TRUNCATED:redacted preview>"}, None),
    ("recover_video", _CALLS["recover_video"], {"request_id": "second-take"}),
    ("recover_video", _CALLS["recover_video"], {"request_id": "fixture", "refresh_price": True}),
    ("recover_video", _CALLS["recover_video"], {}),
    ("recover_video", {"request_id": "***REDACTED***"}, None),
    ("recover_video", {"request_id": "   "}, None),
    ("recover_video", {"request_id": 123}, None),
    ("recover_video", {"after_request_id": "fixture"}, None),
    ("recover_video", {"request_id": "fixture", "after_request_id": "second-take"}, None),
    ("recover_video", {}, None),
])
def test_video_held_calls_need_a_whole_matching_take_identity(name, held, admitted):
    # Deliberately include malformed/partial persisted arguments and even an override marker:
    # the execution outcome must not mistake either for evidence linking the two calls.
    axes = _execution({"tool_calls": [
        {"tool": name, "args": held, "is_error": True, "status": "safety_returned"},
        {"tool": name, "args": held if admitted is None else admitted, "status": "ok",
         "tool_result_meta": {"safety_overridden": True}},
    ]})
    assert not axes["recoveries"]
    assert [e["status"] for e in axes["unresolved_tool_errors"]] == ["safety_returned"]


@pytest.mark.parametrize("name,code,rejected,recovered", [
    ("generate_video", "TOOL_ARG_ERROR", False, True),
    ("generate_video", "VIDEO_INPUT_INVALID", False, True),
    ("generate_video", "VIDEO_ROUTE_UNAVAILABLE", False, True),
    ("generate_video", "VIDEO_NOT_DISPATCHED", False, True),
    ("generate_video", "VIDEO_PROVIDER_REJECTED", True, True),
    ("generate_video", "VIDEO_RATE_LIMITED", True, True),
    ("generate_video", "VIDEO_PROVIDER_REJECTED", False, False),
    ("generate_video", "VIDEO_RATE_LIMITED", False, False),
    ("generate_video", "VIDEO_OUTCOME_UNKNOWN", True, False),
    ("recover_video", "VIDEO_NOT_DISPATCHED", False, True),
    ("recover_video", "VIDEO_PROVIDER_REJECTED", True, True),
    ("recover_video", "VIDEO_RATE_LIMITED", True, True),
    ("recover_video", "VIDEO_PROVIDER_REJECTED", False, False),
    ("recover_video", "TOOL_ARG_ERROR", False, False),
])
def test_only_proven_no_order_is_recovered_by_a_corrected_create(registry, name, code, rejected, recovered):
    attempt = "fixture" if code in {"VIDEO_NOT_DISPATCHED", "VIDEO_PROVIDER_REJECTED", "VIDEO_RATE_LIMITED",
                                    "VIDEO_OUTCOME_UNKNOWN"} else None
    registry.override_handler(name, lambda ctx, **_: _video_return(code, attempt, create_rejected=rejected))
    trace = {"tool_calls": []}
    assert _trace_call(registry, trace, name, _CALLS[name]).code == code
    registry.override_handler("generate_video", lambda ctx, **_: _video_return("OK", "second-take", artifact=False))
    _trace_call(registry, trace, "generate_video", _GENERATE)
    assert not _execution(trace)["recoveries"]  # an OK without a registered artifact is not a result
    registry.override_handler("generate_video", lambda ctx, **_: _video_return("OK", "second-take", artifact=True))
    _trace_call(registry, trace, "generate_video", {**_GENERATE, "model": "openrouter::fixture/corrected-video"})
    axes = _execution(trace)
    assert [e["recovered_by_call_index"] for e in axes["recoveries"]] == ([3] if recovered else [])
    if recovered:
        assert not axes["unresolved_tool_errors"] and not axes["policy_denials"]
    else:
        leftovers = [*axes["unresolved_tool_errors"], *axes["policy_denials"]]
        assert [e["tool"] for e in leftovers] == [name]


@pytest.mark.parametrize("name,code,attempt,rejected,recovered", [
    ("generate_video", "VIDEO_INPUT_INVALID", None, False, True),
    ("recover_video", "VIDEO_NOT_DISPATCHED", "fixture", False, True),
    ("recover_video", "VIDEO_PROVIDER_REJECTED", "fixture", True, True),
    ("recover_video", "VIDEO_PROVIDER_REJECTED", "fixture", False, False),
    ("generate_video", "VIDEO_OUTCOME_UNKNOWN", "fixture", False, False),
])
def test_corrected_pending_video_needs_its_own_collected_clip(registry, name, code, attempt, rejected, recovered):
    trace = {"tool_calls": []}

    def record(tool, args, code, attempt, **meta):
        registry.override_handler(tool, lambda ctx, **_: _video_return(code, attempt, **meta))
        assert _trace_call(registry, trace, tool, args).code == code

    # This already existing order cannot become a correction, even if observed as pending again.
    record("generate_video", _GENERATE, "VIDEO_GENERATION_PENDING", "existing-take")
    record(name, _CALLS[name], code, attempt, create_rejected=rejected)
    record("generate_video", {**_GENERATE, "model": "openrouter::fixture/corrected-video"},
           "VIDEO_GENERATION_PENDING", "corrected-take")
    record("generate_video", _GENERATE, "VIDEO_GENERATION_PENDING", "newer-take")
    record("recover_video", {}, "OK", None)  # order listing
    record("recover_video", {"request_id": "existing-take"}, "VIDEO_GENERATION_PENDING", "existing-take")
    record("recover_video", {"request_id": "existing-take"}, "OK", "existing-take", artifact=True)
    record("recover_video", {"request_id": "corrected-take"}, "OK", "corrected-take")
    assert not _execution(trace)["recoveries"]

    record("recover_video", {"request_id": "corrected-take"}, "OK", "corrected-take", artifact=True)
    axes = _execution(trace)
    assert [e["recovered_by_call_index"] for e in axes["recoveries"]] == ([9] if recovered else [])
    leftovers = [*axes["unresolved_tool_errors"], *axes["policy_denials"]]
    assert [e["tool"] for e in leftovers] == ([] if recovered else [name])


@pytest.mark.parametrize("observed_attempt,code,proved,credited,unresolved", [
    pytest.param("fixture", "VIDEO_PROVIDER_REJECTED", True, ["generate_video", "recover_video"], [], id="same-take"),
    pytest.param("older-take", "VIDEO_PROVIDER_REJECTED", True, ["recover_video"], ["generate_video"], id="other-take"),
    pytest.param("fixture", "VIDEO_PROVIDER_REJECTED", False, [], ["generate_video", "recover_video"], id="no-proof"),
    pytest.param("fixture", "VIDEO_OUTCOME_UNKNOWN", True, [], ["generate_video", "recover_video"], id="wrong-code"),
])
def test_replayed_create_refusal_supplies_proof_for_its_original_error(
        registry, observed_attempt, code, proved, credited, unresolved):
    trace = {"tool_calls": []}
    registry.override_handler("generate_video", lambda ctx, **_: _video_return("VIDEO_PROVIDER_REJECTED"))
    _trace_call(registry, trace, "generate_video", _GENERATE)
    registry.override_handler("recover_video", lambda ctx, **_: _video_return(
        code, observed_attempt, create_rejected=proved))
    _trace_call(registry, trace, "recover_video", {"request_id": observed_attempt})
    assert not _execution(trace)["recoveries"]  # proof of refusal is not a completed take

    registry.override_handler("generate_video", lambda ctx, **_: _video_return("OK", "corrected-take", artifact=True))
    _trace_call(registry, trace, "generate_video", {**_GENERATE, "model": "openrouter::fixture/corrected-video"})
    axes = _execution(trace)
    assert [(e["tool"], e["recovered_by_call_index"]) for e in axes["recoveries"]] == [(tool, 3) for tool in credited]
    assert [e["tool"] for e in axes["unresolved_tool_errors"]] == unresolved


@pytest.mark.parametrize("case,credits,unresolved_statuses", [
    ("saved-watch", 2, []),
    ("identity-only", 2, []),
    ("other-origin", 0, ["error", "timeout"]),
    ("earlier-create", 1, ["error"]),
    ("handler-only", 0, ["error", "timeout"]),
    ("recovery-wait", 1, ["error"]),
    ("unknown-original", 1, ["error"]),
    ("no-clip", 0, ["error", "timeout"]),
])
def test_corrected_video_with_ended_outer_wait_needs_its_own_collected_clip(case, credits, unresolved_statuses):
    # The registry tests below exercise both real wait-end trace shapes. Here their order
    # relative to the original error matters, so use a retained trace without running workers.
    original = {"tool": "generate_video", "status": "error", "is_error": True,
                "tool_result_code": "VIDEO_PROVIDER_REJECTED",
                "tool_result_meta": {"video_attempt_id": "refused-take", "video_create_rejected": True}}
    origin = "a" * 32
    wait = {"tool": "generate_video", "status": "timeout", "is_error": True, "tool_result_code": "TOOL_TIMEOUT"}
    if case == "identity-only":
        wait["wait_ended_invocation_id"] = origin
    elif case != "handler-only":
        wait["late_watch"] = {"invocation_id": origin}
    if case == "recovery-wait":
        wait.update(tool="recover_video", args={"request_id": "corrected-take"})
    if case == "unknown-original":
        original.update(tool_result_code="VIDEO_OUTCOME_UNKNOWN", tool_result_meta={"video_attempt_id": "refused-take"})
    collected = {"tool": "recover_video", "status": "ok", "args": {"request_id": "corrected-take"},
                 "tool_result_meta": {"video_attempt_id": "corrected-take", "artifact_registered": case != "no-clip",
                                      "video_origin_invocation_id": "b" * 32 if case == "other-origin" else origin}}
    errors = [wait, original] if case == "earlier-create" else [original, wait]
    axes = _execution({"tool_calls": [*errors, collected]})
    assert [e["recovered_by_call_index"] for e in axes["recoveries"]] == [3] * credits
    assert [e["status"] for e in axes["unresolved_tool_errors"]] == unresolved_statuses


def test_video_recovery_requires_the_original_attempt_and_a_clip(registry):
    trace = {"tool_calls": []}
    for name in ("generate_video", "recover_video"):
        registry.override_handler(name, lambda ctx, **_: _video_return("VIDEO_ARTIFACT_UNAVAILABLE"))
        _trace_call(registry, trace, name, _CALLS[name])
    for name, args, attempt, artifact in (
        ("generate_video", _GENERATE, "second-take", True),
        ("recover_video", {}, None, False),
        ("recover_video", {"request_id": "second-take"}, "second-take", True),
        ("recover_video", _CALLS["recover_video"], "fixture", False),
        ("recover_video", _CALLS["recover_video"], "fixture", True),
    ):
        registry.override_handler(name, lambda ctx, **_: _video_return("OK", attempt, artifact=artifact))
        _trace_call(registry, trace, name, args)
        axes = _execution(trace)
        if name == "recover_video" and attempt == "fixture" and artifact:
            assert not axes["unresolved_tool_errors"]
            assert [e["recovered_by_call_index"] for e in axes["recoveries"]] == [7, 7]
        else:
            assert [e["tool"] for e in axes["unresolved_tool_errors"]] == ["generate_video", "recover_video"]
            assert not axes["recoveries"]


@pytest.mark.parametrize("name", ["generate_video", "recover_video"], ids=["create-invocation", "recovery-selector"])
@pytest.mark.parametrize("manifest_saved", [True, False], ids=["saved-watch", "unsaved-wait-end"])
def test_video_wait_end_correlates_to_the_original_order(registry, monkeypatch, name, manifest_saved):
    from ouroboros.tool_call_log import current_args_source

    entered, release = Event(), Event()
    origin, futures = [], []

    def wait_for_job(ctx, **_):
        call_id = current_args_source()["args_source_ref"]["call_id"]
        origin.append(call_id.removeprefix("tool_dispatch_"))
        entered.set()
        assert release.wait(15)
        return _video_return("VIDEO_GENERATION_PENDING")

    def end_wait(future, timeout):
        futures.append(future)
        assert entered.wait(15)
        raise TimeoutError

    registry.override_handler(name, wait_for_job)
    monkeypatch.setattr(execution, "future_result", end_wait)
    if not manifest_saved:
        persist_call = execution.persist_call

        def fail_timeout_manifest(*args, **kwargs):
            if kwargs.get("call_type") == "tool_timeout":
                raise OSError("synthetic timeout manifest write failure")
            return persist_call(*args, **kwargs)

        monkeypatch.setattr(execution, "persist_call", fail_timeout_manifest)
    trace = {"tool_calls": []}
    try:
        waited = _trace_call(registry, trace, name, _CALLS[name], timeout=20)
        assert waited.code == "TOOL_TIMEOUT" and "video_attempt_id" not in waited.meta
        timed_out = trace["tool_calls"][0]
        if manifest_saved:
            assert timed_out["late_watch"]["invocation_id"] == origin[0]
        else:
            assert "late_watch" not in timed_out and timed_out["wait_ended_invocation_id"] == origin[0]
    finally:
        release.set()
        for future in futures:
            future.result(timeout=15)
    registry.override_handler("generate_video", lambda ctx, **_: _video_return(
        "OK", "second-take", artifact=True, invocation=origin[0]))
    _trace_call(registry, trace, "generate_video", _GENERATE)
    assert [e["status"] for e in _execution(trace)["unresolved_tool_errors"]] == ["timeout"]
    mismatch = (("second-take", "different-origin") if name == "generate_video" else ("second-take", origin[0]))
    for attempt, invocation in (mismatch, ("fixture", origin[0])):
        registry.override_handler("recover_video", lambda ctx, **_: _video_return(
            "OK", attempt, artifact=True, invocation=invocation))
        _trace_call(registry, trace, "recover_video", {"request_id": attempt})
        axes = _execution(trace)
        if (attempt, invocation) != mismatch:
            assert not axes["unresolved_tool_errors"]
            assert [e["recovered_by_call_index"] for e in axes["recoveries"]] == [4]
        else:
            assert [e["status"] for e in axes["unresolved_tool_errors"]] == ["timeout"]


@pytest.mark.parametrize("name", ["generate_video", "recover_video"])
def test_video_handler_timeout_without_wait_end_cannot_claim_recovery(registry, name):
    trace = {"tool_calls": []}
    registry.override_handler(name, lambda ctx, **_: _video_return("TOOL_TIMEOUT", attempt=None))
    assert _trace_call(registry, trace, name, _CALLS[name]).code == "TOOL_TIMEOUT"
    assert not (trace["tool_calls"][0].keys() & {"late_watch", "wait_ended_invocation_id"})
    registry.override_handler("recover_video", lambda ctx, **_: _video_return(
        "OK", artifact=True, invocation="fixture-origin"))
    _trace_call(registry, trace, "recover_video", _CALLS["recover_video"])
    axes = _execution(trace)
    assert [e["status"] for e in axes["unresolved_tool_errors"]] == ["timeout"]
    assert not axes["recoveries"]
