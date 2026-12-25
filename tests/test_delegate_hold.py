"""Incident-shaped contracts for the unknown-provider hold (nanny-leaf D1-min).

A configured-session nanny whose metered round dies ``provider_outcome_unknown``
while EXACTLY one delegated leaf is alive must hold on the LEAF (zero provider
calls) and resume with a wake-bearing NEW round — the unknown request is never
resent. Control wakes keep their no-resend terminal. When no hold applies,
ordinary managed recovery can restore the supervising model.
"""

from __future__ import annotations

import json
import queue
import time
from types import SimpleNamespace

import pytest

import ouroboros.delegate_hold as delegate_hold
import ouroboros.loop as loop_mod
import ouroboros.loop_transport as transport
from ouroboros import delegate_custody as custody
from ouroboros.delegate_shared import _fail, delegate_result
from ouroboros.delegate_supervision import read_unknown_hold, write_unknown_hold
from ouroboros.loop import run_llm_loop
from ouroboros.tools.registry import ToolRegistry
from tests._run_wait_shared import reads as reads  # noqa: F401
from tests.test_subscription_main_wait import _without_context_facts


def _wake(payload):
    """The NATIVE shape the supervising wait answers with (delegate_shared owns it)."""
    return delegate_result(payload)


def _read_hold_events(tmp_path):
    path = tmp_path / "events.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [row for row in rows if row.get("type") == "delegate_hold"]


def _configured_registry(tmp_path, task_id="t-hold"):
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.task_id = task_id
    registry._ctx.exact_model_route = True
    registry._ctx._configured_subagent_route_kind = "agent_session"
    registry._ctx.task_metadata = {"configured_subagent": {"config_fingerprint": "fp"}}
    return registry


def _start_leaf(tmp_path, task_id="t-hold", run_id="run-leaf"):
    custody._CUSTODY.pop(run_id, None)
    row = custody.RunCustody(run_id=run_id, task_id=task_id, route_id="claude", model="m")
    assert custody.record_started(tmp_path, row)
    return run_id


@pytest.fixture(autouse=True)
def _quiet_probe(monkeypatch):
    """Default leaf probe: read-only poll sees a live engine state; releases are
    recorded, not executed. These contracts hold on the leaf: the finish door's one notice about a run still
    open in custody (its home: tests/test_nanny_finalization_nudge.py) is silenced, so the scripted rounds stay theirs."""
    monkeypatch.setattr("ouroboros.loop_nudges._claim_pre_delivery_notice", lambda *_a, **_k: "")
    import ouroboros.claudexor_daemon as daemon_mod
    import ouroboros.delegate_progress as progress_mod

    monkeypatch.setattr(daemon_mod, "ensure_owned_gateway",
                        lambda **_k: SimpleNamespace(close=lambda: None), raising=False)
    monkeypatch.setattr(daemon_mod, "read_owned_gateway",  # the loop exit attaches only
                        lambda **_k: SimpleNamespace(close=lambda: None), raising=False)
    monkeypatch.setattr(
        progress_mod, "bounded_poll",
        lambda _gw, _run, _sec, **_k: {"summary": {"state": "running"}, "lastSeq": 1},
    )
    released = []
    monkeypatch.setattr(custody, "release_task_runs", lambda root, tid, **_k: released.append(tid))
    yield released


def _loop_kwargs(tmp_path, registry, notes):
    return dict(
        messages=[{"role": "user", "content": "supervise"}],
        tools=registry,
        llm=SimpleNamespace(default_model=lambda: "test-model"),
        drive_logs=tmp_path,
        emit_progress=lambda text, *, incident=None: notes.append(text),
        incoming_messages=queue.Queue(),
        task_id=str(registry._ctx.task_id),
        drive_root=tmp_path,
    )


def _unknown_then_check_call(check):
    calls = {"n": 0}

    def fake_call(_llm, messages, _model, _tools, _effort, _max_retries, _drive_logs,
                  _task_id, _round_idx, _event_queue, accumulated_usage, *_a, **_k):
        calls["n"] += 1
        if calls["n"] == 1:
            accumulated_usage["_last_llm_error_kind"] = "provider_outcome_unknown"
            accumulated_usage.update(execution_status="infra_failed", reason_code="llm_api_error")
            return None, 0.0
        return check(messages, accumulated_usage)

    return fake_call, calls


def _recover_model(monkeypatch):
    monkeypatch.setattr(transport, "upstream_transport_reachable",
                        lambda *a, **kw: {"kind": "upstream_http", "status_code": 200})
    monkeypatch.setattr(transport, "interruptible_wait_sleep", lambda *a: False)

    def recovered(_messages, usage):
        usage.pop("_last_llm_error_kind", None)
        return {"role": "assistant", "content": "recovered"}, 0.0

    return recovered


def test_unknown_with_live_leaf_holds_and_resumes_with_wake(tmp_path, monkeypatch, _quiet_probe):
    monkeypatch.setattr(transport, "upstream_transport_reachable",
                        lambda *a, **kw: pytest.fail("live hold must precede provider recovery"))
    wake_payload = {"status": "succeeded", "run_id": "run-leaf", "supervision_wake_id": "w1"}
    monkeypatch.setattr(delegate_hold, "hold_wake",
                        lambda _ctx, _runs, **_k: _wake(wake_payload))
    acks = []
    monkeypatch.setattr(delegate_hold, "acknowledge_pending_wake",
                        lambda _ctx, delivered=None: acks.append(delivered) or True)

    def check(messages, accumulated_usage):
        assert "[DELEGATED LEAF WAKE / UNKNOWN-HOLD RESUME]" in _without_context_facts(messages)[-1]["content"]
        assert "run-leaf" in _without_context_facts(messages)[-1]["content"]
        accumulated_usage.pop("_last_llm_error_kind", None)
        return {"role": "assistant", "content": "integrated"}, 0.0

    fake_call, calls = _unknown_then_check_call(check)
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    registry = _configured_registry(tmp_path)
    _start_leaf(tmp_path)
    notes = []
    result, usage, _trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, notes))

    assert result == "integrated"
    assert usage.get("reason_code") != "provider_unavailable"
    assert calls["n"] == 2  # the unknown request itself was never resent
    phases = [(row["phase"], row.get("detail", "")) for row in _read_hold_events(tmp_path)]
    assert ("entered", "") in phases
    assert any(p == "resumed" for p, _d in phases)
    assert acks and acks[0]["supervision_wake_id"] == "w1"
    assert not read_unknown_hold(registry._ctx).get("run_id")  # inactive tombstone
    assert _quiet_probe == ["t-hold"]  # release only at the (successful) terminal
    assert any("holding on the leaf" in note for note in notes)
    assert not any(json.loads(line).get("type") == "network_wait"
                   for line in (tmp_path / "events.jsonl").read_text().splitlines())
    assert "transport_recovery" not in usage


def test_terminal_leaf_never_enters_hold(tmp_path, monkeypatch, _quiet_probe):
    import ouroboros.delegate_progress as progress_mod

    monkeypatch.setattr(
        progress_mod, "bounded_poll",
        lambda _gw, _run, _sec, **_k: {"summary": {"state": "succeeded"}},
    )
    monkeypatch.setattr(delegate_hold, "hold_wake",
                        lambda *_a, **_k: pytest.fail("terminal leaf must not hold"))
    fake_call, calls = _unknown_then_check_call(_recover_model(monkeypatch))
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    registry = _configured_registry(tmp_path)
    _start_leaf(tmp_path)
    notes = []
    result, usage, _trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, notes))

    assert calls["n"] == 2 and result == "recovered"
    assert usage["transport_recovery"]["old_outcome"] == "unknown"
    assert _read_hold_events(tmp_path) == []


def test_control_wake_exits_through_no_call_terminal(tmp_path, monkeypatch, _quiet_probe):
    monkeypatch.setattr(
        delegate_hold, "hold_wake",
        lambda _ctx, _runs, **_k: _wake({
            "status": "progress",
            "wake_events": [{"type": "cancellation_intent"}],
            "supervision_wake_id": "w2",
        }),
    )
    fake_call, calls = _unknown_then_check_call(lambda *_: pytest.fail("no dial after Stop"))
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    registry = _configured_registry(tmp_path)
    _start_leaf(tmp_path)
    notes = []
    _r, usage, trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, notes))

    assert calls["n"] == 1  # zero provider calls after the control wake
    assert usage.get("execution_status") == "infra_failed"
    assert trace.get("forced_finalization", {}).get("source") == "provider_outcome_unknown_no_resend"
    details = [row.get("detail") for row in _read_hold_events(tmp_path) if row["phase"] == "ended"]
    assert "control_wake" in details
    assert _quiet_probe == ["t-hold"]  # the terminal cleanup owns the leaf now


def test_finalize_now_mid_hold_takes_no_call_terminal(tmp_path, monkeypatch, _quiet_probe):
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message

    def waiting_forever(_ctx, _runs, **_k):
        time.sleep(30)
        pytest.fail("the hold's wake should have been pre-empted by finalize_now")

    # finalize_now lands BETWEEN the failing round and the next round top, so
    # the latched hold sees it in controls before any wait starts.
    monkeypatch.setattr(delegate_hold, "hold_wake", waiting_forever)

    def check(_messages, _usage):
        pytest.fail("no dial")

    fake_call, calls = _unknown_then_check_call(check)
    orig_fake = fake_call

    def fake_with_mailbox(*args, **kwargs):
        out = orig_fake(*args, **kwargs)
        if calls["n"] == 1:
            write_owner_message(tmp_path, "wrap up", "t-hold", kind=KIND_FINALIZE_NOW)
        return out

    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_with_mailbox)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    registry = _configured_registry(tmp_path)
    _start_leaf(tmp_path)
    notes = []
    _r, usage, trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, notes))

    assert calls["n"] == 1
    assert trace.get("forced_finalization", {}).get("source") == "provider_outcome_unknown_no_resend"
    details = [row.get("detail") for row in _read_hold_events(tmp_path) if row["phase"] == "ended"]
    assert "finalize_now" in details


def test_generic_task_does_not_hold_but_configured_multiple_runs_do(tmp_path, monkeypatch, _quiet_probe):
    monkeypatch.setattr(delegate_hold, "hold_wake",
                        lambda *_a, **_k: pytest.fail("ineligible shapes must not hold"))
    fake_call, calls = _unknown_then_check_call(_recover_model(monkeypatch))
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)

    # Generic tasks use the network owner, never the single-leaf nanny hold.
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.task_id = "t-generic"
    _start_leaf(tmp_path, task_id="t-generic", run_id="run-g")
    result, usage, _t = run_llm_loop(**_loop_kwargs(tmp_path, registry, []))
    assert calls["n"] == 2 and result == "recovered"
    assert usage["transport_recovery"]["old_outcome"] == "unknown"

    registry2 = _configured_registry(tmp_path, task_id="multi")
    _start_leaf(tmp_path, task_id="multi", run_id="multi-a")
    _start_leaf(tmp_path, task_id="multi", run_id="multi-b")
    assert delegate_hold.latch_after_unknown(registry2, error_kind="provider_outcome_unknown",
        drive_logs=tmp_path, task_id="multi", emit_progress=lambda *_a: None)
    assert set(read_unknown_hold(registry2._ctx)["run_ids"]) == {"multi-a", "multi-b"}


def test_recovered_latch_reenters_hold_before_any_dispatch(tmp_path, monkeypatch, _quiet_probe):
    """The durable latch (worker-crash adoption) parks the successor's FIRST
    round in the hold before any LLM call — sol #5 contract."""
    wake_payload = {"status": "attention", "run_id": "run-leaf", "supervision_wake_id": "w3"}
    order = []
    monkeypatch.setattr(
        delegate_hold, "hold_wake",
        lambda _ctx, _runs, **_k: order.append("wait") or _wake(wake_payload),
    )
    monkeypatch.setattr(delegate_hold, "acknowledge_pending_wake", lambda *_a, **_k: True)

    def fake_call(_llm, messages, *_a, **_k):
        order.append("dispatch")
        wakes = [m for m in messages if m.get("role") == "user"
                 and "[DELEGATED LEAF WAKE / UNKNOWN-HOLD RESUME]" in str(m.get("content", ""))]
        assert len(wakes) == 1
        assert "run-leaf" in wakes[0]["content"] and "w3" in wakes[0]["content"]
        return {"role": "assistant", "content": "resumed"}, 0.0

    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    registry = _configured_registry(tmp_path)
    _start_leaf(tmp_path)
    write_unknown_hold(registry._ctx, "run-leaf", {
        "run_id": "run-leaf", "entered_at": "2026-08-30T00:00:00Z", "hold_cycles": 1,
    })
    result, _u, _t = run_llm_loop(**_loop_kwargs(tmp_path, registry, []))
    assert result == "resumed"
    assert order == ["wait", "dispatch"]


def test_repeated_unknown_reholds_with_backoff_floor(tmp_path, monkeypatch, _quiet_probe):
    wake_payload = {"status": "progress_report", "run_id": "run-leaf", "supervision_wake_id": "w4"}
    monkeypatch.setattr(delegate_hold, "hold_wake",
                        lambda _ctx, _runs, **_k: _wake(wake_payload))
    monkeypatch.setattr(delegate_hold, "acknowledge_pending_wake", lambda *_a, **_k: True)
    sleeps = []
    monkeypatch.setattr(delegate_hold.time, "sleep", lambda sec: sleeps.append(sec))
    calls = {"n": 0}

    def fake_call(_llm, _messages, _model, _tools, _effort, _max_retries, _drive_logs,
                  _task_id, _round_idx, _event_queue, accumulated_usage, *_a, **_k):
        calls["n"] += 1
        if calls["n"] <= 2:
            accumulated_usage["_last_llm_error_kind"] = "provider_outcome_unknown"
            accumulated_usage.update(execution_status="infra_failed", reason_code="llm_api_error")
            return None, 0.0
        accumulated_usage.pop("_last_llm_error_kind", None)
        return {"role": "assistant", "content": "done"}, 0.0

    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    registry = _configured_registry(tmp_path)
    _start_leaf(tmp_path)
    result, _u, _t = run_llm_loop(**_loop_kwargs(tmp_path, registry, []))

    assert result == "done"
    assert calls["n"] == 3
    cycle_counts = [row["hold_cycles"] for row in _read_hold_events(tmp_path)
                    if row["phase"] == "entered"]
    assert cycle_counts == [1, 2]
    # The patch is on the GLOBAL time.sleep, so a daemon thread leaked by an earlier test on the
    # same xdist worker (a 0.5 s poll loop; windows-latest, rc.13 dispatch) lands in ``sleeps``
    # too: pin the backoff floor of the second cycle by presence, not by position.
    assert any(4.0 <= sec <= 15.0 for sec in sleeps), sleeps  # backoff floor on the second cycle


def test_refused_probe_and_state_less_payload_never_hold(tmp_path, monkeypatch, _quiet_probe):
    """A daemon refusal or a state-less payload is not evidence of a live leaf
    and does not prohibit recovery of the supervising model."""
    import ouroboros.delegate_progress as progress_mod

    monkeypatch.setattr(delegate_hold, "hold_wake",
                        lambda *_a, **_k: pytest.fail("refused probe must not hold"))
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)

    def raising_poll(_gw, _run, _sec, **_k):
        raise RuntimeError("daemon unreachable")

    monkeypatch.setattr(progress_mod, "bounded_poll", raising_poll)
    fake_call, calls = _unknown_then_check_call(_recover_model(monkeypatch))
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    registry = _configured_registry(tmp_path, task_id="t-refused")
    _start_leaf(tmp_path, task_id="t-refused", run_id="run-r1")
    result, usage, _t = run_llm_loop(**_loop_kwargs(tmp_path, registry, []))
    assert calls["n"] == 2 and result == "recovered"
    assert usage["transport_recovery"]["old_outcome"] == "unknown"

    monkeypatch.setattr(progress_mod, "bounded_poll", lambda _gw, _run, _sec, **_k: {})
    calls["n"] = 0
    registry2 = _configured_registry(tmp_path, task_id="t-stateless")
    _start_leaf(tmp_path, task_id="t-stateless", run_id="run-r2")
    result, usage2, _t = run_llm_loop(**_loop_kwargs(tmp_path, registry2, []))
    assert calls["n"] == 2 and result == "recovered"
    assert usage2["transport_recovery"]["old_outcome"] == "unknown"
    assert _read_hold_events(tmp_path) == []


def test_refused_wait_takes_terminal_not_paid_resume(tmp_path, monkeypatch, _quiet_probe):
    """A refused/fault wait status is a daemon statement, not a leaf wake
    (fable F3): no paid resume round is bought on it."""
    monkeypatch.setattr(delegate_hold, "hold_wake",
                        lambda _ctx, _runs, **_k: _fail("delegate_wait", "daemon_unreachable",
                                                        "the daemon answered nothing"))
    fake_call, calls = _unknown_then_check_call(lambda *_: pytest.fail("no dial on refusal"))
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    registry = _configured_registry(tmp_path)
    _start_leaf(tmp_path)
    _r, usage, trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, []))

    assert calls["n"] == 1
    assert trace.get("forced_finalization", {}).get("source") == "provider_outcome_unknown_no_resend"
    details = [row.get("detail") for row in _read_hold_events(tmp_path) if row["phase"] == "ended"]
    assert "wait_refused" in details


def test_an_unreadable_tick_through_the_real_wait_takes_the_fault_terminal(tmp_path, monkeypatch, _quiet_probe):
    """#947 through the real wake publication: the host's unreadable read of the run a wake speaks for
    is a typed failure that still says ``fault``, so the hold buys no paid resume on it and ends with
    ``wait_fault``."""
    from tests._run_wait_shared import wake_now

    monkeypatch.setattr(delegate_hold, "hold_wake", lambda ctx, runs, **_k: wake_now(
        ctx, runs, wait_once=lambda *_a, **_k: "<html>proxy</html>"))
    fake_call, calls = _unknown_then_check_call(lambda *_: pytest.fail("no dial on an unreadable tick"))
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    registry = _configured_registry(tmp_path)
    _start_leaf(tmp_path)
    _r, _usage, trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, []))

    assert calls["n"] == 1
    assert trace.get("forced_finalization", {}).get("source") == "provider_outcome_unknown_no_resend"
    assert "wait_fault" in [row.get("detail") for row in _read_hold_events(tmp_path) if row["phase"] == "ended"]


def test_ack_failure_fails_closed_without_dispatch(tmp_path, monkeypatch, _quiet_probe):
    """One wake = one dispatch (sol CRITICAL #1): a wake that cannot be durably
    acknowledged is never dispatched — the appended receipt is removed and the
    task takes the honest no-resend terminal."""
    wake_payload = {"status": "succeeded", "run_id": "run-leaf", "supervision_wake_id": "w5"}
    monkeypatch.setattr(delegate_hold, "hold_wake",
                        lambda _ctx, _runs, **_k: _wake(wake_payload))
    monkeypatch.setattr(delegate_hold, "acknowledge_pending_wake", lambda *_a, **_k: False)
    monkeypatch.setattr(delegate_hold.time, "sleep", lambda _s: None)
    seen_messages = []

    def fake_call(_llm, messages, _model, _tools, _effort, _max_retries, _drive_logs,
                  _task_id, _round_idx, _event_queue, accumulated_usage, *_a, **_k):
        seen_messages.append(list(messages))
        accumulated_usage["_last_llm_error_kind"] = "provider_outcome_unknown"
        accumulated_usage.update(execution_status="infra_failed", reason_code="llm_api_error")
        return None, 0.0

    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    registry = _configured_registry(tmp_path)
    _start_leaf(tmp_path)
    _r, _u, trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, []))

    assert len(seen_messages) == 1  # only the original unknown round dialed
    assert trace.get("forced_finalization", {}).get("source") == "provider_outcome_unknown_no_resend"
    details = [row.get("detail") for row in _read_hold_events(tmp_path) if row["phase"] == "ended"]
    assert "ack_failed" in details


def test_owner_input_resumes_without_wait(tmp_path, monkeypatch, _quiet_probe):
    """An owner message drained at the round top IS material new input (sol
    HIGH #4): the hold resumes on it without reading its wake."""
    monkeypatch.setattr(delegate_hold, "hold_wake",
                        lambda *_a, **_k: pytest.fail("owner input must resume without waiting"))

    def fake_call(_llm, messages, *_a, **_k):
        assert any("please integrate" in str(m.get("content")) for m in messages)
        return {"role": "assistant", "content": "resumed-on-owner-input"}, 0.0

    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    registry = _configured_registry(tmp_path)
    _start_leaf(tmp_path)
    write_unknown_hold(registry._ctx, "run-leaf", {
        "run_id": "run-leaf", "entered_at": "2026-08-30T00:00:00Z", "hold_cycles": 1,
    })
    kwargs = _loop_kwargs(tmp_path, registry, [])
    # The transcript tail is LONGER than the owner message: an appended short
    # message must still read as new input (final-pair fable F1 — a naive
    # length-sum signature missed exactly this common shape).
    kwargs["messages"] = [
        {"role": "user", "content": "supervise"},
        {"role": "assistant", "content": "long tool result " * 50},
    ]
    kwargs["incoming_messages"].put("please integrate")
    result, _u, _t = run_llm_loop(**kwargs)
    assert result == "resumed-on-owner-input"
    details = [row.get("detail") for row in _read_hold_events(tmp_path) if row["phase"] == "resumed"]
    assert "owner_input" in details


def test_recovered_latch_control_wake_stays_no_call(tmp_path, monkeypatch, _quiet_probe):
    """Fable F1: after crash recovery the usage record is fresh — a control
    wake must still exit through the no-call unknown terminal, never a paid
    [PROVIDER_UNAVAILABLE] forced final."""
    monkeypatch.setattr(
        delegate_hold, "hold_wake",
        lambda _ctx, _runs, **_k: _wake({
            "status": "progress", "wake_events": [{"type": "cancellation_intent"}],
        }),
    )
    monkeypatch.setattr(loop_mod, "call_llm_with_retry",
                        lambda *_a, **_k: pytest.fail("Stop after recovery must not dial"))
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    registry = _configured_registry(tmp_path)
    _start_leaf(tmp_path)
    write_unknown_hold(registry._ctx, "run-leaf", {
        "run_id": "run-leaf", "entered_at": "2026-08-30T00:00:00Z", "hold_cycles": 1,
    })
    _r, _u, trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, []))
    assert trace.get("forced_finalization", {}).get("source") == "provider_outcome_unknown_no_resend"


def test_round_limit_with_live_hold_takes_no_call_terminal(tmp_path, monkeypatch, _quiet_probe):
    """Sol CRITICAL #2 / fable F2: an unknown on the last legal round must not
    buy a paid [ROUND_LIMIT] dial — the hold closes into the no-call unknown
    terminal and the latch does not dangle."""
    monkeypatch.setattr(delegate_hold, "hold_wake",
                        lambda *_a, **_k: pytest.fail("round-limit hold must not wait"))
    calls = {"n": 0}

    def fake_call(_llm, _messages, _model, _tools, _effort, _max_retries, _drive_logs,
                  _task_id, _round_idx, _event_queue, accumulated_usage, *_a, **_k):
        calls["n"] += 1
        accumulated_usage["_last_llm_error_kind"] = "provider_outcome_unknown"
        accumulated_usage.update(execution_status="infra_failed", reason_code="llm_api_error")
        return None, 0.0

    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    registry = _configured_registry(tmp_path)
    _start_leaf(tmp_path)
    _r, _u, trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, []))

    assert calls["n"] == 1  # the [ROUND_LIMIT] wrap-up never dialed
    assert trace.get("forced_finalization", {}).get("source") == "provider_outcome_unknown_no_resend"
    details = [row.get("detail") for row in _read_hold_events(tmp_path) if row["phase"] == "ended"]
    assert "round_limit" in details
    assert not read_unknown_hold(registry._ctx)  # no stale latch left behind


def test_latch_survives_the_real_wake_publication_state_write(tmp_path, monkeypatch, _quiet_probe):
    """Final-pair CRITICAL (sol #1 / fable F2): the REAL wake publication's
    state write for a run must carry the durable latch — a worker crash
    after it must find it, or the successor resends."""
    import ouroboros.delegate_supervision as sup
    from tests._run_wait_shared import wake_now

    registry = _configured_registry(tmp_path, task_id="t-reset")
    _start_leaf(tmp_path, task_id="t-reset", run_id="run-reset")
    write_unknown_hold(registry._ctx, "run-reset", {
        "run_id": "run-reset", "entered_at": "2026-08-30T00:00:00Z", "hold_cycles": 1,
    })

    def wait_once(_ctx, _run, _sec, _seq):
        data = json.loads(sup._state_path(registry._ctx).read_text())
        assert data.get("unknown_provider_hold", {}).get("run_id") == "run-reset"
        return json.dumps({"status": "succeeded", "run_id": "run-reset", "last_seq": 2})

    raw = wake_now(registry._ctx, "run-reset", wait_once=wait_once)
    data = json.loads(sup._state_path(registry._ctx).read_text())  # the publication persisted its wake
    assert sup._load_state(registry._ctx, "run-reset")["pending_wake"]
    assert data.get("unknown_provider_hold", {}).get("run_id") == "run-reset"
    assert json.loads(raw.text).get("status") == "succeeded"
    assert (raw.status, raw.code) == ("ok", "OK")  # a leaf wake is a successful observation
    assert read_unknown_hold(registry._ctx).get("run_id") == "run-reset"


def test_unreadable_latch_fails_closed_to_terminal(tmp_path, monkeypatch, _quiet_probe):
    """Final-pair sol #2: an existing-but-corrupt latch file must not read as
    'no hold' — dispatching there could resend the unknown request."""
    import ouroboros.delegate_supervision as sup

    registry = _configured_registry(tmp_path, task_id="t-corrupt")
    _start_leaf(tmp_path, task_id="t-corrupt", run_id="run-c")
    path = sup._state_path(registry._ctx)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{corrupt json", encoding="utf-8")
    monkeypatch.setattr(delegate_hold, "hold_wake",
                        lambda *_a, **_k: pytest.fail("corrupt latch must not wait"))
    monkeypatch.setattr(loop_mod, "call_llm_with_retry",
                        lambda *_a, **_k: pytest.fail("corrupt latch must not dispatch"))
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    _r, _u, trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, []))
    assert trace.get("forced_finalization", {}).get("source") == "provider_outcome_unknown_no_resend"
    details = [row.get("detail") for row in _read_hold_events(tmp_path) if row["phase"] == "ended"]
    assert "latch_unreadable" in details


def test_eligibility_probe_closes_its_gateway(tmp_path, monkeypatch, _quiet_probe):
    """Final-pair sol #5 / fable F3: the probe owns close() on the gateway."""
    import ouroboros.claudexor_daemon as daemon_mod

    closed = []

    class _Gw:
        def close(self):
            closed.append(True)

    monkeypatch.setattr(daemon_mod, "ensure_owned_gateway",
                        lambda **_k: _Gw(), raising=False)
    registry = _configured_registry(tmp_path, task_id="t-gw")
    _start_leaf(tmp_path, task_id="t-gw", run_id="run-gw")
    assert delegate_hold._eligible_live_runs(registry._ctx) == ["run-gw"]
    assert closed == [True]


def test_review_panel_work_is_not_a_leaf_this_nanny_may_hold_on(tmp_path, _quiet_probe):
    """Issue #1006: the hold's cardinality is over the task's OWN delegation.
    A live review slot beside the one real leaf must not read as two leaves, and
    a review invocation is not a pending start of this task's own. With only
    review rows there is no leaf at all, so no hold applies."""
    registry = _configured_registry(tmp_path, task_id="t-review-hold")
    custody._CUSTODY.pop("run-panel", None)
    assert custody.record_started(tmp_path, custody.RunCustody(
        run_id="run-panel", task_id="t-review-hold", route_id="codex",
        source="review_substrate", category="task_acceptance_review"))
    assert custody.record_start_requested(
        tmp_path, run_id="", task_id="t-review-hold", invocation_id="inv-panel",
        idempotency_key="inv-panel", request={"prompt": "packet"},
        route="codex", source="review_substrate.extraction")
    custody._CUSTODY.clear()
    assert delegate_hold._eligible_live_runs(registry._ctx) == []

    _start_leaf(tmp_path, task_id="t-review-hold", run_id="run-leaf")
    custody._CUSTODY.clear()
    assert delegate_hold._eligible_live_runs(registry._ctx) == ["run-leaf"]


def test_transport_dead_observation_keeps_the_hold_instead_of_a_refused_exit(
    tmp_path, monkeypatch, _quiet_probe,
):
    """A dead socket at the one read a hold's wake makes is a quiet observation with the typed reason
    ``daemon_unreachable`` (never a ``refused`` wait), so ``_NON_WAKE_STATUSES`` must not take the
    no-resend terminal: the hold keeps holding while nothing is ready and resumes on the leaf's
    terminal the body recorded in custody. Drives the REAL hold wake over a scripted daemon."""
    import ouroboros.delegate_progress as progress_mod
    from ouroboros.gateways import claudexor as gateway_module
    from tests._run_wait_shared import held_run

    polls, beats = [], []

    def scripted_poll(_gw, _run, _sec, **_k):
        polls.append(1)
        if len(polls) == 1:  # the hold's own liveness probe: the leaf is alive
            return {"summary": {"state": "running", "effectiveAccess": "readonly"}, "lastSeq": 1}
        raise gateway_module.ClaudexorUnavailable(  # the wake's one read: the daemon socket is dead
            "daemon_unreachable", "ConnectError: [Errno 61]", observation_timeout=True)

    def body_beat(_sec):  # no continuation owner: the hold holds in place while the body observes
        beats.append(_sec)
        if len(beats) == 2:
            held_run(tmp_path, "run-dead-socket", "t-dead-socket", ended="succeeded")

    class _Gateway:
        engine_version = ""

        def handshake(self, **_kw):
            self.engine_version = "3.10.2"
            return {}

        def close(self):
            pass

    monkeypatch.setattr(progress_mod, "bounded_poll", scripted_poll)
    monkeypatch.setattr(gateway_module, "ClaudexorGateway", lambda: _Gateway())
    monkeypatch.setattr(delegate_hold.time, "sleep", body_beat)

    def check(messages, accumulated_usage):
        receipt = _without_context_facts(messages)[-1]["content"]
        assert "[DELEGATED LEAF WAKE / UNKNOWN-HOLD RESUME]" in receipt and "terminal_custody" in receipt
        accumulated_usage.pop("_last_llm_error_kind", None)
        return {"role": "assistant", "content": "integrated"}, 0.0

    fake_call, calls = _unknown_then_check_call(check)
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    registry = _configured_registry(tmp_path, task_id="t-dead-socket")
    _start_leaf(tmp_path, task_id="t-dead-socket", run_id="run-dead-socket")
    notes = []
    result, _usage, _trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, notes))

    assert result == "integrated" and calls["n"] == 2
    assert len(polls) == 2 and len(beats) >= 2  # held with no read until the terminal was recorded
    details = [row.get("detail") for row in _read_hold_events(tmp_path) if row["phase"] == "ended"]
    assert "wait_refused" not in details and "wait_observation_pending" not in details
    assert [row["phase"] for row in _read_hold_events(tmp_path)] == ["entered", "resumed"]


# --- #2992: a spilled wake the hold delivers ------------------------------------------------------------------

_HOLD_TAIL, _HOLD_MAIL = "LEAF-RESULT-TAIL-hold", "Owner instruction: integrate the leaf now"


def _spilling_hold(tmp_path, monkeypatch):
    """The real wake publication under the hold: its one read answers a leaf result too long to inline, so the wake
    spills; the owner writes while the hold reads, so that mail wakes nothing here and is the round-top drain's."""
    from ouroboros.owner_mailbox import write_owner_message
    from tests._run_wait_shared import wake_now

    def observe(_ctx, rid, *_a, **_k):
        assert write_owner_message(tmp_path, _HOLD_MAIL, "t-hold", msg_id="owner-mail")
        return json.dumps({"status": "succeeded", "run_id": rid, "last_seq": 2,
                           "result": "Leaf result: " + "one exact long line; " * 1200 + _HOLD_TAIL})

    monkeypatch.setattr(delegate_hold, "hold_wake", lambda ctx, runs, **_k: wake_now(ctx, runs, wait_once=observe))
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    registry = _configured_registry(tmp_path)
    _start_leaf(tmp_path)
    return registry


def _hold_wake_facts(tmp_path, registry):
    import ouroboros.delegate_supervision as sup
    from ouroboros.owner_mailbox import drain_owner_entries

    state = sup._load_state(registry._ctx, "run-leaf")
    return (bool(state.get("pending_wake")),
            [entry["msg_id"] for entry in drain_owner_entries(tmp_path, "t-hold", set(), "1")])


@pytest.mark.parametrize("tombstone", ["written", "refused"])
def test_a_spilled_wake_reaches_the_hold_receipt_whole_before_its_acknowledgement(tmp_path, monkeypatch, _quiet_probe, tombstone):
    """The hold appends its receipt and ACKs at once; a spilled wake's summary would acknowledge what it cut. The
    receipt carries the wake's exact source instead, then the ACK covers what it showed. The owner's words, written
    after this round's drain while the hold read its leaf, reach the same resumed request once, as their own row:
    the resumed hold drains again before the request (``delegate_hold.round_top`` -> ``"redrain"``)."""
    registry = _spilling_hold(tmp_path, monkeypatch)
    if tombstone == "refused":  # the latch stays active: the resumed request still carries the mail with the receipt
        real_write = delegate_hold.write_unknown_hold

        def no_tombstone(ctx, run_id, fields):
            if not run_id:
                raise OSError("controlled tombstone failure")
            return real_write(ctx, run_id, fields)

        monkeypatch.setattr(delegate_hold, "write_unknown_hold", no_tombstone)
    seen = []

    def check(messages, accumulated_usage):
        seen.append([str(row.get("content") or "") for row in _without_context_facts(messages)])
        accumulated_usage.pop("_last_llm_error_kind", None)
        return {"role": "assistant", "content": "integrated"}, 0.0

    fake_call, calls = _unknown_then_check_call(check)
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    result, _usage, _trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, []))

    assert result == "integrated" and calls["n"] == 2
    [receipt] = [text for text in seen[0] if text.startswith("[DELEGATED LEAF WAKE / UNKNOWN-HOLD RESUME]")]
    assert _HOLD_TAIL in receipt and '"wake_delivery"' not in receipt, "the whole wake, not its summary"
    assert _HOLD_MAIL not in receipt and sum(text.count(_HOLD_MAIL) for text in seen[0]) == 1, "once, as its own row"
    assert _hold_wake_facts(tmp_path, registry) == (False, [])


def test_an_unreadable_spilled_wake_source_takes_the_no_resend_exit_and_acknowledges_nothing(
        tmp_path, monkeypatch, _quiet_probe):
    """No fallback to the summary: the hold cannot show the whole wake, so it takes its honest no-resend terminal;
    the wake stays unacknowledged and the owner's mail unread for the next attempt."""
    import ouroboros.artifacts as artifacts

    registry = _spilling_hold(tmp_path, monkeypatch)
    real = artifacts.read_actor_source_bytes

    def unreadable(drive_root, task_id, ref, **kwargs):
        if "delegate-wake-" in str((ref or {}).get("path") or ""):
            raise OSError("controlled unreadable wake source")
        return real(drive_root, task_id, ref, **kwargs)

    monkeypatch.setattr(artifacts, "read_actor_source_bytes", unreadable)
    fake_call, calls = _unknown_then_check_call(lambda *_a: pytest.fail("no paid round without the whole wake"))
    monkeypatch.setattr(loop_mod, "call_llm_with_retry", fake_call)
    _r, _u, trace = run_llm_loop(**_loop_kwargs(tmp_path, registry, []))

    assert calls["n"] == 1
    assert trace.get("forced_finalization", {}).get("source") == "provider_outcome_unknown_no_resend"
    assert "wake_source_unreadable" in [row.get("detail") for row in _read_hold_events(tmp_path) if row["phase"] == "ended"]
    assert _hold_wake_facts(tmp_path, registry) == (True, ["owner-mail"])


# --- #2992: a wake the lost round had read, replayed or copied after a worker crash, is no new input ----------


def _look(ctx, run_id, **answer):
    """The inspection wake ``ctx``'s attempt publishes from one read of its leaf, quiet unless ``answer`` says more."""
    from tests._run_wait_shared import wake_now

    return json.loads(wake_now(ctx, run_id, lambda *_a: json.dumps({
        "status": "no_progress", "run_id": run_id, "last_seq": 1, **answer}),
        woke_by="timeout", checkpoint_reason="look").text)


def _saved_look(ctx, run_id):
    from ouroboros import delegate_supervision as ds

    assert ds.acknowledge_pending_wake(ctx, _look(ctx, run_id))


def _unsaved_look(monkeypatch, ctx, run_id, *, partial=False, **answer):
    """A look the next request held (whole, a spilled one from its exact source, or only in part), while the one save
    of its acknowledgement failed."""
    from ouroboros import delegate_supervision as ds
    from ouroboros import delegate_supervision_state as checkpoints
    from ouroboros.working_checkpoint import flush_content_acks
    from tests._run_wait_shared import disk_full

    look = delegate_hold._whole_wake(ctx, _look(ctx, run_id, **answer))
    ds.deliver_wake(ctx, {"result_meta": {"tool_result_meta": {"supervision_wake_id": look["supervision_wake_id"]}}},
                    {"result_partial": partial}, json.dumps(look))
    with monkeypatch.context() as full:
        full.setattr(checkpoints, "atomic_write_json", disk_full)
        flush_content_acks(ctx)


def _question_closes(root, run_id):
    """The body's next look at a live run lists no question any more: answered or expired, custody does not say."""
    from ouroboros import delegate_custody_current as current
    from ouroboros.delegate_collection import observe_run

    assert observe_run(root, current.run(root, run_id), {
        "summary": {"runId": run_id, "state": "running"}, "lastSeq": 5, "pendingInteractions": []})


def _latched_hold(tmp_path, monkeypatch, *runs, read=_saved_look):
    """The nanny read one look at each leaf (``read``), then its next paid round was lost and the hold latched: its
    task, context, loop and round top."""
    from ouroboros import delegate_supervision as ds
    from tests._run_wait_shared import _nanny
    from tests.test_delegate_plural_recovery import add_holder, task_and_context

    monkeypatch.setattr(ds, "_loop_gateway", lambda _entry: None)
    (task, _ctx), (ctx, limit) = task_and_context(tmp_path), _nanny(tmp_path, "root")
    task["_working_recovery"] = {}
    ctx.exact_model_route, ctx.task_metadata["configured_subagent"] = True, {"config_fingerprint": "fp"}
    limit.messages, limit.drive_logs, limit.task_id = [], tmp_path, "root"
    for run_id in runs:
        add_holder(tmp_path, task, run_id)
        read(ctx, run_id)
    assert delegate_hold.latch_after_unknown(limit.tools, error_kind="provider_outcome_unknown", drive_logs=tmp_path,
                                             task_id="root", emit_progress=lambda *_a: None)

    def top(new_input=False):
        return delegate_hold.round_top(limit.tools, limit, {}, lambda *_a: None, new_input=new_input)

    return task, ctx, limit, top


def _crashed_hold(tmp_path, monkeypatch, *runs, before_exit=lambda _ctx: None, read=_saved_look):
    """``_latched_hold`` whose worker exited 1 before the hold could park. The real reservation, adoption and startup
    receipt give the successor: its context, its loop and its round top."""
    from ouroboros.subagent_bootstrap import _adopt_recovery_handoff, append_startup_receipt
    from tests.test_delegate_plural_recovery import reserve

    task, ctx, limit, top = _latched_hold(tmp_path, monkeypatch, *runs, read=read)
    before_exit(ctx)
    assert reserve(tmp_path, task, worker_id=11, exitcode=1)
    ctx.task_attempt = 2
    append_startup_receipt(ctx, limit.messages, _adopt_recovery_handoff(ctx, task))
    return ctx, limit, top


@pytest.mark.parametrize("told,worker,latch", [
    ("quiet", "lives", "saves"), ("a_childs_end", "lives", "saves"), ("quiet", "dies", "saves"),
    ("a_childs_end", "lives", "fails")])
def test_a_look_the_lost_round_had_read_buys_no_round_when_its_acknowledgement_was_not_saved(
        tmp_path, monkeypatch, reads, told, worker, latch):
    """The lost request held the look whole and the one save of its acknowledgement failed. The latch saves it, or
    each of its attempts fails too and the look stays owed; the hold names it as read either way. So neither the look,
    a child's end it told nor its copy after a worker crash ends the hold; the leaf's own end does."""
    from ouroboros import delegate_supervision as ds
    from ouroboros import delegate_supervision_state as checkpoints
    from ouroboros.task_results import write_task_result
    from tests._run_wait_shared import _ended, acknowledged_wakes, disk_full, supervision_rows

    if told == "a_childs_end":
        write_task_result(tmp_path, "child", "completed", result="done", root_task_id="root", parent_task_id="root",
                          delegation_role="subagent")
    real_write, failed, attempts = checkpoints.atomic_write_json, [], delegate_hold._ACK_ATTEMPTS

    def write(path, data):  # full for every attempt of the latch, then with room for the hold, the same file's next save
        if latch == "fails" and len(failed) < attempts:
            failed.append(path)
            disk_full()
        return real_write(path, data)

    def read(ctx, run_id):
        _unsaved_look(monkeypatch, ctx, run_id)
        full.setattr(checkpoints, "atomic_write_json", write)
        full.setattr(delegate_hold.time, "sleep", lambda _sec: None)

    build = _latched_hold if worker == "lives" else _crashed_hold
    with monkeypatch.context() as full:
        *_, ctx, limit, top = build(tmp_path, monkeypatch, "leaf", read=read)
    unsaved, *again = [row["wake_id"] for row in supervision_rows(tmp_path, "wake_ack_refused")]
    assert again == ([unsaved] * attempts if latch == "fails" else [])
    assert (ds._load_state(ctx, "leaf")["pending_wake"].get("wake_id") == unsaved) == (latch == "fails"), "still owed"
    assert read_unknown_hold(ctx)["read_wakes"] == {"leaf": unsaved}

    def park(_ctx, _checkpoint):  # the leaf ends while the hold sleeps
        _ended(tmp_path, "leaf")
        return "run:leaf"

    ctx.owner_wait_callback = park
    assert top() == "park" and reads == []
    assert top() == "redrain"
    receipt = limit.messages[-1]["content"]
    assert '"status": "terminal"' in receipt and unsaved not in receipt and "child_terminal" not in receipt
    assert (unsaved in acknowledged_wakes(tmp_path)) == (latch == "saves"), "no row claims the owed acknowledgement"


@pytest.mark.parametrize("case", ["read_whole", "shown_in_part", "older_state", "another_task"])
def test_a_look_read_before_a_cold_sleep_buys_no_round_after_it(tmp_path, monkeypatch, case):
    """The one save of the look's acknowledgement failed, then the nanny slept cold while its leaf ran on. Its saved
    state names the look beside the transcript that holds it, so the round lost after the return had read it too. A
    look shown only in part, a state an older body saved and another task's state name nothing: the look replays."""
    from ouroboros import budget_pause as bp, delegate_supervision as ds, owner_wait
    from ouroboros.owner_mailbox import write_owner_message
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests._budget_pause_exact_helpers import _loop_ctx
    from tests.test_cold_external_custody import _park, _setup

    monkeypatch.setattr(ds, "_loop_gateway", lambda _entry: None)
    env = _setup(tmp_path, monkeypatch)
    _unsaved_look(monkeypatch, env.ctx, "run-one", partial=case == "shown_in_part")
    _park(env, tmp_path, monkeypatch)
    assert write_owner_message(tmp_path, "come back", "sleeper", msg_id="owner-wake")
    [woken] = wake_ready_sleepers(env.q)
    assert woken["ok"], woken

    ctx, limit = _loop_ctx(tmp_path, "sleeper")  # a new process holds only what the pause saved
    ctx.budget_pause_resume = env.workers.PENDING[0]["_budget_pause_resume"]
    saved = bp.load_budget_pause(ctx)
    if case == "older_state":
        saved.pop("shown_wakes", None)
    elif case == "another_task":
        saved["task_id"] = "another"
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a: (None, "max"))
    bp.resume_paused_loop(limit.tools, saved, limit.messages, {}, {}, {"owner-wake"}, budget_remaining_usd=5.0)
    owed = ds._load_state(ctx, "run-one")["pending_wake"]["wake_id"]  # neither the sleep nor the return settled it
    ctx.exact_model_route, ctx.task_metadata = True, {"configured_subagent": {"config_fingerprint": "fp"}}
    assert delegate_hold.latch_after_unknown(limit.tools, error_kind="provider_outcome_unknown", drive_logs=tmp_path,
                                             task_id="sleeper", emit_progress=lambda *_a: None)
    read = case == "read_whole"
    assert read_unknown_hold(ctx)["read_wakes"] == {"run-one": owed if read else ""}
    replay = ds.hold_wake(ctx, ["run-one"])
    assert replay is None if read else owed in replay.text


@pytest.mark.parametrize("asker", ["leaf", "another"])
def test_a_question_that_closed_after_the_lost_round_read_it_buys_no_round(tmp_path, monkeypatch, reads, asker):
    """The lost request held the question whole and its acknowledgement was not saved; custody's next look at the run
    that asked (the leaf, or another run its look lists) shows it closed. The ids the wake kept are history: the hold
    names it as read, and the leaf's own end, a new event, ends the hold."""
    from tests._run_wait_shared import _asks, _ended, supervision_rows

    def read(ctx, run_id):
        if run_id == asker:
            _asks(tmp_path, asker)
        if run_id == "leaf":
            _unsaved_look(monkeypatch, ctx, run_id, **({} if asker == "another" else {
                "status": "waiting_on_user", "last_seq": 3, "pending_interactions": [{"interaction_id": "q1"}]}))
            _question_closes(tmp_path, asker)

    *_, ctx, limit, top = _latched_hold(tmp_path, monkeypatch, *dict.fromkeys((asker, "leaf")), read=read)
    [look] = [row["wake_id"] for row in supervision_rows(tmp_path, "wake_ack_refused")]
    assert read_unknown_hold(ctx)["read_wakes"]["leaf"] == look

    def park(_ctx, _checkpoint):  # the leaf ends while the hold sleeps
        _ended(tmp_path, "leaf")
        return "run:leaf"

    ctx.owner_wait_callback = park
    assert top() == "park" and reads == []
    assert top() == "redrain"
    receipt = limit.messages[-1]["content"]
    assert '"status": "terminal"' in receipt and look not in receipt


@pytest.mark.parametrize("left", [
    "shown_in_part", "a_question", "a_question_custody_lists", "a_question_since_custody_looked"])
def test_a_wake_the_latch_may_not_settle_stays_pending_and_ends_the_hold(tmp_path, monkeypatch, left):
    """A look the request held only in part and one whose leaf may still wait for an answer (custody never saw the
    question, lists it, or last looked before it was asked) both replay. Only the whole read is named by the hold."""
    from ouroboros import delegate_supervision as ds
    from tests._run_wait_shared import _asks

    question = {"status": "waiting_on_user", "last_seq": 6, "pending_interactions": [{"interaction_id": "q"}]}

    def read(ctx, run_id):
        if left == "a_question_custody_lists":
            _asks(tmp_path, run_id, "q")
        elif left == "a_question_since_custody_looked":
            _asks(tmp_path, run_id, "earlier")
            _question_closes(tmp_path, run_id)
        _unsaved_look(monkeypatch, ctx, run_id, partial=left == "shown_in_part",
                      **({} if left == "shown_in_part" else question))

    _task, ctx, limit, top = _latched_hold(tmp_path, monkeypatch, "leaf", read=read)
    owed = ds._load_state(ctx, "leaf")["pending_wake"]["wake_id"]
    assert read_unknown_hold(ctx)["read_wakes"] == {"leaf": "" if left == "shown_in_part" else owed}
    assert top() == "redrain" and owed in limit.messages[-1]["content"]
    assert ds._load_state(ctx, "leaf")["last_acknowledged_wake"]["wake_id"] == owed


def _asking(seq, ids, pick="pick"):
    """The leaf's run detail at ``seq``: running, with one open question per id."""
    return {"summary": {"runId": "leaf", "state": "running", "waitingOnUser": bool(ids)}, "lastSeq": seq,
            "timeline": [], "pendingInteractions": [{"interactionId": iid, "questions": [
                {"id": pick, "question": f"Which port for {iid}?"}]} for iid in ids]}


def _capped(detail):
    """What the one read answers of questions already shown: the real bounded rows in the real result budget."""
    from ouroboros.delegate_interactions import _bounded_interactions
    from ouroboros.delegate_progress import present_payload
    from ouroboros.gateways.claudexor import pending_interactions
    from ouroboros.tool_capabilities import tool_result_limit

    answer = present_payload(
        run_id="leaf", state="running", last_seq=detail["lastSeq"], moved=False, elapsed_seconds=None,
        max_seconds=None, waiting_on_user=True, detail=detail, budget=tool_result_limit("delegate_wait"),
        pending_interactions=_bounded_interactions(pending_interactions(detail)))
    del answer["run_id"]  # ``_look`` names it
    return answer


@pytest.mark.parametrize("since", ["the_cut_one_is_open", "no_look_and_every_row_cut", "all_closed"])
def test_a_question_the_look_had_no_room_for_is_settled_only_once_its_run_lists_none(
        tmp_path, monkeypatch, reads, since):
    """The nanny had been told every question, so no source wakes it for them again; then its look showed the first
    rows and only a count of the rest. That every shown id closed proves nothing of the cut ones: while the leaf lists
    any question, or custody has not looked since, the look is owed and its replay resumes the nanny. Once a later
    look lists none, the look is read and only the leaf's own end ends the hold."""
    from ouroboros import delegate_custody_current as current, delegate_supervision as ds
    from ouroboros.delegate_collection import observe_run
    from tests._run_wait_shared import _ended, supervision_rows

    ids, unseen = [f"int-{i}" for i in range(60)], since == "no_look_and_every_row_cut"

    def look_again(seq, still_open):
        assert observe_run(tmp_path, current.run(tmp_path, "leaf"), _asking(seq, still_open))

    def read(ctx, run_id):
        if unseen:  # one question whose answer key alone overflows the result: no row, no id, a count
            _unsaved_look(monkeypatch, ctx, run_id, **_capped(_asking(6, ids[-1:], pick="p" * 20_000)))
        else:
            look_again(3, ids)
            _saved_look(ctx, run_id)  # custody's whole list, seen and acknowledged
            _unsaved_look(monkeypatch, ctx, run_id, **_capped(_asking(6, ids)))
        pending = ds._load_state(ctx, run_id)["pending_wake"]
        shown, asked = pending["interaction_ids"], 1 if unseen else len(ids)
        assert pending["payload"]["interactions_omitted"] == asked - len(shown) > 0, "premise: rows were cut"
        assert ids[-1] not in shown and bool(shown) != unseen and "questions" not in pending["payload"], "premise"
        if not unseen:
            look_again(7, ids[-1:] if since == "the_cut_one_is_open" else [])

    *_, ctx, limit, top = _latched_hold(tmp_path, monkeypatch, "leaf", read=read)
    [look] = [row["wake_id"] for row in supervision_rows(tmp_path, "wake_ack_refused")]
    settled = since == "all_closed"
    assert read_unknown_hold(ctx)["read_wakes"]["leaf"] == look
    assert (ds._load_state(ctx, "leaf")["pending_wake"].get("wake_id") == look) == (not settled)

    def park(_ctx, _checkpoint):  # the leaf ends while the hold sleeps
        _ended(tmp_path, "leaf")
        return "run:leaf"

    ctx.owner_wait_callback = park
    if settled:
        assert top() == "park" and reads == []
    assert top() == "redrain"
    receipt = limit.messages[-1]["content"]
    assert (look in receipt) == (not settled) and ('"status": "terminal"' in receipt) == settled


@pytest.mark.parametrize("saved_by", ["this_body", "older_body"])
def test_a_crash_copy_of_a_wake_the_lost_round_had_read_buys_no_round(tmp_path, monkeypatch, reads, saved_by):
    """The successor's record owes a copy of the look the lost round had already read. Its startup receipt shows that
    copy and the park acknowledges it, while the hold goes on until the leaf ends. A hold an older body saved names no
    wake it had read, so no copy proves itself new there either."""
    from ouroboros import delegate_supervision as ds
    from tests._run_wait_shared import _ended

    def before_exit(ctx):
        if saved_by == "older_body":
            hold = read_unknown_hold(ctx)
            del hold["read_wakes"]
            write_unknown_hold(ctx, hold["run_id"], hold)

    ctx, limit, top = _crashed_hold(tmp_path, monkeypatch, "leaf", before_exit=before_exit)
    copy, parks = ds._load_state(ctx, "leaf")["pending_wake"]["wake_id"], []
    [startup] = [row["content"] for row in limit.messages]
    assert startup.count(copy) == 1 and '"replayed_after_worker_loss": true' in startup, "still disclosed"

    def park(_ctx, checkpoint):  # the leaf ends while the hold sleeps
        state = ds._load_state(ctx, "leaf")
        parks.append((checkpoint["reason"], state["pending_wake"], state["last_acknowledged_wake"]["wake_id"]))
        _ended(tmp_path, "leaf")
        return "run:leaf"

    ctx.owner_wait_callback = park
    assert top() == "park" and reads == [] and parks == [("sleep", {}, copy)]
    assert read_unknown_hold(ctx)["run_id"] == "leaf"
    assert [row["phase"] for row in _read_hold_events(tmp_path)] == ["entered"]
    assert top() == "redrain" and len(parks) == 1
    receipt = limit.messages[-1]["content"]
    assert receipt.startswith("[DELEGATED LEAF WAKE / UNKNOWN-HOLD RESUME]")
    assert '"status": "terminal"' in receipt and copy not in receipt
    assert not read_unknown_hold(ctx).get("run_id")


@pytest.mark.parametrize("seen,settled", [
    ("still_open", False), ("stale_close", False), ("later_close", True), ("after_latch_close", True),
])
def test_a_crashed_hold_replays_a_read_question_until_its_close_is_proved(tmp_path, monkeypatch, reads, seen, settled):
    """A question acknowledged before the crash can still need the successor's attention. A nested source naming the
    same question does not weaken the read's own sequence; only a later observation can prove it closed."""
    from ouroboros import delegate_supervision as ds
    from tests._run_wait_shared import _asks, _ended

    def read(ctx, run_id):
        _asks(tmp_path, run_id, "q")
        seq = 6 if seen == "stale_close" else 4
        looked = _look(ctx, run_id, status="waiting_on_user", last_seq=seq, pending_interactions=[{"interaction_id": "q"}])
        assert looked["questions"][0]["pending_interaction_ids"] == ["q"]
        assert ds.acknowledge_pending_wake(ctx, looked)
        if seen in {"stale_close", "later_close"}:
            _question_closes(tmp_path, run_id)

    def before_exit(_ctx):
        if seen == "after_latch_close":
            _question_closes(tmp_path, "leaf")

    ctx, limit, top = _crashed_hold(tmp_path, monkeypatch, "leaf", read=read, before_exit=before_exit)
    replay = ds._load_state(ctx, "leaf")["pending_wake"]

    def park(_ctx, _checkpoint):
        _ended(tmp_path, "leaf")
        return "run:leaf"

    ctx.owner_wait_callback = park
    if settled:
        assert top() == "park" and reads == []
    assert top() == "redrain"
    receipt = limit.messages[-1]["content"]
    assert (replay["wake_id"] in receipt) == (not settled)
    assert ('"status": "terminal"' in receipt) == settled


@pytest.mark.parametrize("comes,step,detail", [
    ("owner_words", "resume", "owner_input"), ("stop", "terminal", "control_wake"),
    ("leaf_end", "redrain", "terminal"), ("later_wake", "redrain", "inspection_checkpoint")])
def test_what_is_new_since_the_lost_round_ends_a_hold_that_outlived_its_worker(
        tmp_path, monkeypatch, reads, comes, step, detail):
    """The owner's words, a Stop, the leaf's own end, and a wake taken only after the latch (the worker died before its
    tombstone) each end the hold at the successor's first round top; only that last copy is itself the new input."""
    from ouroboros import delegate_supervision as ds
    from ouroboros.cancel_intents import request_cancel
    from tests._run_wait_shared import _ended

    def before_exit(ctx):
        if comes == "later_wake":
            assert ds.acknowledge_pending_wake(ctx, _look(ctx, "leaf"))

    ctx, limit, top = _crashed_hold(tmp_path, monkeypatch, "leaf", before_exit=before_exit)
    copy = ds._load_state(ctx, "leaf")["pending_wake"]["wake_id"]
    if comes == "stop":
        assert request_cancel(tmp_path, "root", reason="Stop", source="test")
        took = delegate_hold.hold_step(limit.tools, controls={}, messages=limit.messages, drive_logs=tmp_path,
                                       task_id="root", emit_progress=lambda *_a: None)
    else:
        if comes == "leaf_end":
            _ended(tmp_path, "leaf")
        took = top(new_input=comes == "owner_words")
    assert took == step and _read_hold_events(tmp_path)[-1]["detail"] == detail
    assert [copy in row["content"] for row in limit.messages[1:]] == (
        [comes == "later_wake"] if step == "redrain" else [])
    assert not read_unknown_hold(ctx).get("run_id")


def test_a_hold_over_several_leaves_resumes_on_the_one_wake_nobody_had_read(tmp_path, monkeypatch):
    """The copy of a read look is passed over and another leaf's unread wake behind it resumes the hold; the startup
    receipt showed both, so its acknowledgement then retires the copy."""
    from ouroboros import delegate_supervision as ds
    from ouroboros.working_checkpoint import flush_content_acks

    ctx, limit, top = _crashed_hold(tmp_path, monkeypatch, "read", "unread",
                                    before_exit=lambda old: _look(old, "unread"))
    assert read_unknown_hold(ctx)["run_ids"] == ["read", "unread"], "premise: the copy stands first"
    copy, owed = (ds._load_state(ctx, run_id)["pending_wake"]["wake_id"] for run_id in ("read", "unread"))
    assert copy in limit.messages[0]["content"] and owed in limit.messages[0]["content"]
    assert top() == "redrain"
    receipt = limit.messages[-1]["content"]
    assert owed in receipt and copy not in receipt
    flush_content_acks(ctx)
    state = ds._load_state(ctx, "read")
    assert (state["pending_wake"], state["last_acknowledged_wake"]["wake_id"]) == ({}, copy)
