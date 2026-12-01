"""Read an old paid-repeat checkpoint using the real budget Resume carrier."""

from __future__ import annotations

import asyncio
import json
import socket
import time

import httpx
import pytest

from ouroboros import budget_pause, loop, loop_llm_call, loop_transport, owner_wait, working_checkpoint
from ouroboros import usage_accounting as ua
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.llm_attempt import _execute_candidate
from ouroboros.llm_claudexor import ClaudexorModelError
from ouroboros.loop import run_llm_loop
from ouroboros.transport_custody import arm_legacy_resume, claim_legacy_resume_send, single_physical_send
from tests._budget_pause_exact_helpers import _fast_hold, _install_queue, _loop_ctx, _quiet_external, _running_row
from tests import _native_model_testing
from tests._shared import saved_settings
from tests.test_transport_death_retry import _events, _ledger, _LedgerLLM, _loop_kwargs, _primary_call, _ScriptedLLM, _status_failure, OK_RESPONSE
from tests.test_stream_timeout_repeat import Wire, WireLLM, chunk, ok_wire

native_setup = _native_model_testing.setup
WORK = "t-death"
ROUND = "old-exec:round:4"
LEGACY = {"round_id": ROUND, "count": 1, "backoff_sec": 4.0, "error_kind": "provider_outcome_unknown"}


class _ResumeLedgerLLM(_LedgerLLM):
    """Use physical admission and its claim; only the response peer is synthetic."""

    def chat(self, **_kwargs):
        self.calls += 1
        step = self.script.pop(0) if self.script else "ok"

        def send():
            if callable(step):
                raise RuntimeError("Connection error.") from step()
            return {"content": "done", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.01}}

        request = ua.AttemptRequest(model="test-model", provider="openrouter", reservation_usd=1.0,
                                    drive_root=self.root, task_id=WORK, root_task_id=WORK, source="test.legacy_resume")
        _execute_candidate(request, send, None)
        return OK_RESPONSE


def _wire(root, monkeypatch, *steps):
    import ouroboros.pricing as pricing
    import ouroboros.request_wire_contract as wire

    def no_socket(*_a, **_kw):
        pytest.fail("the provider peer must be the scripted in-process endpoint")

    monkeypatch.setattr(socket.socket, "connect", no_socket)
    monkeypatch.setattr(socket, "create_connection", no_socket)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key")
    llm = WireLLM(*steps)
    monkeypatch.setattr(llm, "_get_supported_parameters", lambda *_a, **_kw: None)
    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: root)
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *_a, **_kw: None)
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *_a, **_kw: {})
    monkeypatch.setattr(ua, "_reservation_cost", lambda _request: 1.0)
    return llm


def _wire_scope(root):
    """The worker normally supplies this account identity to the wire path."""
    return ua.usage_scope(ua.UsageScope(drive_root=root, task_id=WORK, root_task_id=WORK))


def _isolated_queue(root, monkeypatch):
    saved_settings(monkeypatch, root, OUROBOROS_MODEL_FALLBACKS="gpt-4.1", OUROBOROS_TASK_REVIEW_MODE="off")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    queue, state, workers = _install_queue(root, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0)
    _fast_hold(monkeypatch, budget_pause)
    _quiet_external(monkeypatch, budget_pause)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_kw: (None, "max"))
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda *_a, **kw: (None, kw["start_mode"]))
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: pytest.fail("held old request"))
    return queue, workers


def _mark_parked(root):
    row = budget_pause.budget_pause_row(root, WORK)
    budget_pause.end_dispatch_fence(WORK)
    budget_pause.set_budget_pause(root, WORK, {**row, "state": budget_pause.STATE_PAUSED})
    return row


def _create_old_pause(root, sticky):
    _running_row(root, WORK)
    old = _LedgerLLM(root, lambda: httpx.ReadError("old response lost"))
    with pytest.raises(RuntimeError, match="Connection error"):
        old.chat()
    before = _ledger(root)
    assert len(before) == 1 and before[0]["state"] == "unresolved"
    _, limit = _loop_ctx(root, WORK)
    limit.messages[:] = [{"role": "user", "content": "continue the work"}]
    limit.budget_tail = "no_tool"
    limit.accumulated_usage.update(execution_id="old-exec", _last_llm_error_kind=sticky,
                                    _last_llm_retry_same_request=True, _transport_deaths=dict(LEGACY))
    with pytest.raises(budget_pause.BudgetPauseRequested):
        budget_pause.request_pause(limit, rail=budget_pause.RAIL_GLOBAL_EXHAUSTED, scope="global", reason_text="historical budget stop")
    return _mark_parked(root)


def _resume_kwargs(root, queue, workers, row, llm):
    task = {"id": WORK, "type": "task", "chat_id": 0, "root_task_id": WORK, "_attempt": 1,
            "_budget_pause": budget_pause.exact_pause_marker(row, default_root=WORK)}
    workers.PENDING[:] = [task]
    assert queue.resume_budget_paused_task(WORK)["ok"]
    assert budget_pause.budget_pause_row(root, WORK)["grant"]["authority"] == "explicit_resume"
    kwargs = _loop_kwargs(root, llm, [])
    tools_ctx = kwargs["tools"]._ctx
    tools_ctx.task_id = WORK
    tools_ctx.task_attempt = 1
    tools_ctx.task_started_at = time.time()
    tools_ctx.budget_drive_root = root
    tools_ctx.owner_wait_callback = lambda *_a, **_kw: "owner_input"
    tools_ctx.budget_pause_resume = task["_budget_pause_resume"]
    return kwargs


def _repause(root, queue, workers, row):
    # The worker consumes the actual grant and the owner parks it again before
    # a new call has a chance to dispatch. Use the actual checkpoint writer.
    llm = _LedgerLLM(root, lambda: pytest.fail("second pause precedes dispatch"))
    tools = _resume_kwargs(root, queue, workers, row, llm)["tools"]
    state = budget_pause.load_budget_pause(tools._ctx, tools._ctx.budget_pause_resume)
    messages, trace, usage, seen = [], {}, {}, set()
    before = _ledger(root)
    _, _, _, _, round_idx, _ = budget_pause.resume_paused_loop(
        tools, state, messages, trace, usage, seen, budget_remaining_usd=5.0)
    _, limit = _loop_ctx(root, WORK)
    limit.tools, limit.round_idx, limit.budget_tail = tools, round_idx, "no_tool"
    limit.messages, limit.llm_trace = messages, trace
    limit.accumulated_usage, limit.owner_msg_seen = usage, seen
    with pytest.raises(budget_pause.BudgetPauseRequested):
        budget_pause.request_pause(limit, rail=budget_pause.RAIL_GLOBAL_EXHAUSTED, scope="global", reason_text="second pause")
    assert llm.calls == 0
    assert _ledger(root) == before
    return _mark_parked(root)


def _resume_lost(root, queue, workers, row):
    old_id = next(r["attempt_id"] for r in _ledger(root) if r["task_id"] == WORK)
    resumed = _ResumeLedgerLLM(root, lambda: httpx.ReadError("resume response lost"))
    kwargs = _resume_kwargs(root, queue, workers, row, resumed)
    grant_id = kwargs["tools"]._ctx.budget_pause_resume["grant_id"]
    text, usage, trace = run_llm_loop(**kwargs)
    assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"
    errors = _events(root, "llm_api_error")
    rows = [r for r in _ledger(root) if r["task_id"] == WORK]
    observed = (resumed.calls, [(r["round_id"], r["physical_attempt_id"]) for r in errors],
                [(r["attempt_id"], r["state"]) for r in rows], ua.usage_projection(root)["unresolved_upper_bound_usd"])
    print("LEGACY_RESUME_OBSERVED", observed)
    assert resumed.calls == 1 and len(errors) == 1
    assert errors[0]["round_id"] == ROUND and errors[0]["physical_attempt_id"] != old_id
    assert {r["attempt_id"] for r in rows} == {old_id, errors[0]["physical_attempt_id"]}
    assert [r["state"] for r in rows] == ["unresolved", "unresolved"]
    assert ua.usage_projection(root)["unresolved_upper_bound_usd"] == 2.0
    assert "no terminal provider outcome" in text
    assert usage["budget_pause_resume"]["grant_id"] == grant_id


@pytest.mark.parametrize("sticky", ["provider_outcome_unknown", "bad_request"])
def test_budget_resume_from_old_unknown_round(tmp_path, monkeypatch, sticky):
    root = tmp_path / "data"
    root.mkdir()
    queue, workers = _isolated_queue(root, monkeypatch)
    _resume_lost(root, queue, workers, _create_old_pause(root, sticky))


@pytest.mark.parametrize("sticky", ["provider_outcome_unknown", "bad_request"])
def test_budget_repause_preserves_original_unknown_record(tmp_path, monkeypatch, sticky):
    root = tmp_path / "data"
    root.mkdir()
    queue, workers = _isolated_queue(root, monkeypatch)
    row = _repause(root, queue, workers, _create_old_pause(root, sticky))
    saved = json.loads(read_actor_source_bytes(root, WORK, row["source_ref"]))
    assert saved["usage"]["_transport_deaths"] == LEGACY
    assert "_restored_unknown_transport_round" not in saved["usage"]
    _resume_lost(root, queue, workers, row)


def _resume_success_then_new_round(root, queue, workers, row):
    class WithToolTail(_ResumeLedgerLLM):
        def chat(self, **kwargs):
            reply, usage = super().chat(**kwargs)
            usage = {**usage, "ledger_attempt_ids": [_ledger(root)[-1]["attempt_id"]]}
            if self.calls == 1:
                return {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "tool-1", "type": "function", "function": {"name": "list_files", "arguments": "{}"},
                }]}, usage
            assert sum(m.get("role") == "tool" and m.get("tool_call_id") == "tool-1"
                       for m in kwargs["messages"]) == 1
            return reply, usage

    resumed = WithToolTail(root, "tool", "ok")
    kwargs = _resume_kwargs(root, queue, workers, row, resumed)
    text, usage, _trace = run_llm_loop(**kwargs)
    rows = [r for r in _ledger(root) if r["task_id"] == WORK]
    calls = [(r["round_id"], r["physical_attempt_id"]) for r in _events(root, "llm_round")]
    print("LEGACY_SUCCESS_OBSERVED", calls, [(r["attempt_id"], r["state"]) for r in rows])
    assert text == "done" and resumed.calls == 2
    assert [round_id for round_id, _id in calls] == [ROUND, "old-exec:round:5"]
    assert [r["state"] for r in rows] == ["unresolved", "settled", "settled"]
    assert set(attempt_id for _, attempt_id in calls) == {r["attempt_id"] for r in rows[1:]}
    assert "_transport_deaths" not in usage and "_pending_transport_outcome" not in usage
    assert ua.usage_projection(root)["unresolved_upper_bound_usd"] == 1.0


def test_budget_repause_success_allows_new_round_after_tool(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    queue, workers = _isolated_queue(root, monkeypatch)
    row = _repause(root, queue, workers, _create_old_pause(root, "bad_request"))
    before_effects = working_checkpoint.save_before_effects
    saved_rounds = []

    def observe(limit):
        if limit.round_idx == 4:
            saved_rounds.append(limit.round_idx)
            assert "_transport_deaths" not in limit.accumulated_usage
        return before_effects(limit)

    monkeypatch.setattr(working_checkpoint, "save_before_effects", observe)
    _resume_success_then_new_round(root, queue, workers, row)
    assert saved_rounds


@pytest.mark.parametrize("status", [402, 429, 503, "empty"])
def test_resume_has_no_second_wire_send_after_an_unusable_response(tmp_path, monkeypatch, status):
    queue, workers = _isolated_queue(tmp_path, monkeypatch)
    row = _create_old_pause(tmp_path, "provider_outcome_unknown")
    first = (Wire(chunk({}, finish="stop"), b"data: [DONE]\n\n") if status == "empty"
             else httpx.HTTPStatusError("fixture refusal", request=httpx.Request("POST", "https://fixture.invalid"),
                                       response=httpx.Response(status)))
    llm = _wire(tmp_path, monkeypatch, first, ok_wire("duplicate must not be sent"))
    kwargs = _resume_kwargs(tmp_path, queue, workers, row, llm)
    with _wire_scope(tmp_path):
        text, usage, trace = run_llm_loop(**kwargs)
    rows = [r for r in _ledger(tmp_path) if r["task_id"] == WORK]
    assert len(llm.sent) == 1 and len({r["attempt_id"] for r in rows}) == 2
    assert usage["_transport_deaths"] == LEGACY and rows[0]["state"] == "unresolved"
    assert "duplicate must not be sent" not in text and usage["execution_status"] == "infra_failed"
    assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"


@pytest.mark.parametrize("reason", ["deadline_exhausted", "context_overflow"])
def test_unsent_resume_refusal_reports_failure_without_settling_old_attempt(tmp_path, monkeypatch, reason):
    from ouroboros import llm_attempt

    queue, workers = _isolated_queue(tmp_path, monkeypatch)
    row = _create_old_pause(tmp_path, "provider_outcome_unknown")
    before = _ledger(tmp_path)
    llm = _wire(tmp_path, monkeypatch, ok_wire("this resume must not be sent"))
    kwargs = _resume_kwargs(tmp_path, queue, workers, row, llm)
    if reason == "deadline_exhausted":
        dispatch = loop.call_llm_with_retry

        def expire_at_dispatch(*args, **kw):
            return dispatch(*args, **{**kw, "deadline_ts": 1.0})

        monkeypatch.setattr(loop, "call_llm_with_retry", expire_at_dispatch)
    else:
        monkeypatch.setattr(llm_attempt, "main_context_fit_refusal",
                            lambda _request: {"cause": "known_window_prediction"})
    with _wire_scope(tmp_path):
        text, usage, trace = run_llm_loop(**kwargs)
    after = _ledger(tmp_path)
    assert not llm.sent and after[:len(before)] == before
    # A deadline can refuse before reservation. Wire admission checks fit after
    # preparing the candidate, so it must release that new reservation instead.
    new_rows = after[len(before):]
    if reason == "context_overflow":
        refused, = new_rows
        assert refused["task_id"] == WORK and refused["state"] == "released"
        assert refused["reason"].startswith("before_dispatch_failed:")
        assert refused["candidate_manifest_ref"]
    else:
        assert not new_rows
    assert usage["_transport_deaths"] == LEGACY and "attempt_id" not in usage["_legacy_resume_send"]
    assert (usage["execution_status"], usage["reason_code"]) == ("infra_failed", reason)
    assert "this resume must not be sent" not in text and usage["terminal_provider_notice"]
    assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"


def test_early_deadline_preserves_saved_outcome_as_separate_host_notice(tmp_path, monkeypatch):
    queue, workers = _isolated_queue(tmp_path, monkeypatch)
    row = _create_old_pause(tmp_path, "provider_outcome_unknown")
    before = _ledger(tmp_path)
    llm = _ResumeLedgerLLM(tmp_path, lambda: pytest.fail("expired deadline must send nothing"))
    kwargs = _resume_kwargs(tmp_path, queue, workers, row, llm)
    kwargs["tools"]._ctx.task_metadata = {"deadline_at": "2000-01-01T00:00:00+00:00"}
    text, usage, trace = run_llm_loop(**kwargs)
    assert llm.calls == 0 and _ledger(tmp_path) == before
    assert usage["_transport_deaths"] == LEGACY
    assert usage["reason_code"] == "deadline_local" and usage["execution_status"] == "failed"
    assert "deadline" in text and "no terminal provider outcome" not in text
    assert "no terminal provider outcome" in usage["terminal_host_notice"]
    assert trace["forced_finalization"]["source"] == "deadline_local_window_elapsed"


@pytest.mark.parametrize("released_before_wire", [False, True])
def test_worker_loss_redials_only_a_positively_released_claim(tmp_path, monkeypatch, released_before_wire):
    from tests.test_stream_timeout_recovery import WorkerLost

    def lose_worker():
        raise WorkerLost()

    class LoseWorkerAfterRelease(_ResumeLedgerLLM):
        def chat(self, **kwargs):
            try:
                return super().chat(**kwargs)
            except RuntimeError as exc:
                assert isinstance(exc.__cause__, httpx.ConnectError)
                assert _ledger(tmp_path)[-1]["state"] == "released"
                raise WorkerLost() from exc

    queue, workers = _isolated_queue(tmp_path, monkeypatch)
    row = _create_old_pause(tmp_path, "provider_outcome_unknown")
    llm = (LoseWorkerAfterRelease(tmp_path, lambda: httpx.ConnectError("dial never connected"), "ok")
           if released_before_wire else _wire(tmp_path, monkeypatch, Wire(on_read=lose_worker), ok_wire("duplicate must not be sent")))
    with _wire_scope(tmp_path), pytest.raises(WorkerLost):
        run_llm_loop(**_resume_kwargs(tmp_path, queue, workers, row, llm))
    _, ready = working_checkpoint.read_working(tmp_path, WORK, 1)
    claim = ready["usage"]["_legacy_resume_send"]
    rows = [r for r in _ledger(tmp_path) if r["task_id"] == WORK]
    assert len(rows) == 2 and claim["attempt_id"] == rows[-1]["attempt_id"]
    assert rows[-1]["state"] in ({"released"} if released_before_wire else {"unresolved", "dispatched"})
    task = {"id": WORK}
    assert working_checkpoint.attach_recovery(tmp_path, task, source_task_id=WORK, from_attempt=1, cause="worker_crash")
    kwargs = _loop_kwargs(tmp_path, llm, [])
    ctx = kwargs["tools"]._ctx
    ctx.task_id, ctx.task_attempt, ctx.budget_drive_root = WORK, 2, tmp_path
    ctx.working_recovery = task["_working_recovery"]
    with _wire_scope(tmp_path):
        text, usage, trace = run_llm_loop(**kwargs)
    after = [r for r in _ledger(tmp_path) if r["task_id"] == WORK]
    assert after[:2] == rows
    if released_before_wire:
        assert llm.calls == 2 and text == "done" and [r["state"] for r in after] == ["unresolved", "released", "settled"]
        assert "_transport_deaths" not in usage and after[-1]["attempt_id"] != claim["attempt_id"]
    else:
        assert len(llm.sent) == 1 and after == rows
        assert "duplicate must not be sent" not in text and usage["_legacy_resume_send"] == claim
        assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"


def test_old_unresolved_record_does_not_fence_a_different_logical_round(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_kw: True)
    usage = {"execution_id": "old-exec", "_transport_deaths": dict(LEGACY, round_id="old-exec:round:1")}
    llm = _ScriptedLLM(lambda: _status_failure(503), OK_RESPONSE)
    msg, _ = _primary_call(llm, tmp_path, usage, round_idx=3)
    assert msg == OK_RESPONSE[0] and llm.calls == 2 and "_transport_deaths" not in usage


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_claudexor_claim_is_durable_before_create_and_blocks_replay(native_setup, monkeypatch, asynchronous):
    root, gateway, client = native_setup
    root.mkdir(exist_ok=True)
    _fast_hold(monkeypatch, budget_pause)
    ctx, limit = _loop_ctx(root, "task-one")
    usage = {"execution_id": "old-exec", "_transport_deaths": dict(LEGACY)}
    arm_legacy_resume(usage, ctx.task_id, limit.round_idx, {"authority": "explicit_resume", "grant_id": "fixture-grant"})
    limit.accumulated_usage = usage
    assert working_checkpoint.save_round(limit, "ready")

    create = gateway.create_model_operation
    saved_before_create = []

    def observe_create(*args, **kwargs):
        _, ready = working_checkpoint.read_working(root, ctx.task_id, 1)
        saved_before_create.append(ready["usage"]["_legacy_resume_send"])
        return create(*args, **kwargs)

    def lose_receipt(*_args, **_kwargs):
        raise ClaudexorUnavailable("model_operation_not_found", "controlled missing receipt", status_code=404)

    def send_from(saved_usage):
        limit.accumulated_usage = saved_usage
        record = saved_usage["_legacy_resume_send"]
        with working_checkpoint.model_call_scope(limit), single_physical_send(
            lambda reservation: claim_legacy_resume_send(record, ctx.task_id, ROUND, reservation)
        ):
            if asynchronous:
                return asyncio.run(client.chat_async(limit.messages[:1], _native_model_testing.MODEL))
            return client.chat(limit.messages[:1], _native_model_testing.MODEL)

    gateway.pending = True
    monkeypatch.setattr(gateway, "create_model_operation", observe_create)
    monkeypatch.setattr(gateway, "get_model_operation", lose_receipt)
    with pytest.raises(ClaudexorModelError) as lost:
        send_from(usage)
    assert lost.value.code == "model_outcome_unknown"
    original, = _ledger(root)
    assert original["state"] == "unresolved"
    saved, = saved_before_create
    assert saved["attempt_id"] == original["attempt_id"]

    _, restored = working_checkpoint.read_working(root, ctx.task_id, 1)
    assert restored["usage"]["_legacy_resume_send"] == saved
    with pytest.raises(ua.PhysicalAttemptPreconditionFailed, match="legacy Resume send already claimed"):
        send_from(restored["usage"])
    assert len(gateway.creates) == len(gateway.accepted_operations) == 1
    held, refused = _ledger(root)
    assert held == original and refused["state"] == "released"
