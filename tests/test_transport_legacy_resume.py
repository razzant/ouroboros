"""Read an old paid-repeat checkpoint through the real budget Resume carrier and the real working recovery."""

from __future__ import annotations

import asyncio
import json
import socket
import time
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from ouroboros import (budget_pause, cancel_intents, loop, loop_llm_call, loop_transport, owner_mailbox, owner_wait,
                       working_checkpoint)
from ouroboros import usage_accounting as ua
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.llm_attempt import PhysicalDispatchInterrupted, _execute_candidate
from ouroboros.llm_claudexor import ClaudexorModelError
from ouroboros.loop import run_llm_loop
from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
from ouroboros.transport_custody import arm_legacy_resume, claim_legacy_resume_send, single_physical_send
from supervisor.owner_stop import owner_stop_control_id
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


def _wire(root, monkeypatch, *steps, http_peer=None):
    import ouroboros.pricing as pricing
    import ouroboros.request_wire_contract as wire

    def no_socket(*_a, **_kw):
        pytest.fail("the provider peer must be the scripted in-process endpoint")

    monkeypatch.setattr(socket.socket, "connect", no_socket)
    monkeypatch.setattr(socket, "create_connection", no_socket)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key")
    if http_peer is None:
        llm = WireLLM(*steps)
    else:
        from ouroboros.llm import LLMClient
        from tests._openrouter_wire import _socket_wire

        _socket_wire(monkeypatch, http_peer)
        llm = LLMClient(api_key="fixture-key")
    monkeypatch.setattr(llm, "_get_supported_parameters", lambda *_a, **_kw: None)
    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: root)
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *_a, **_kw: None)
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *_a, **_kw: {})
    monkeypatch.setattr(ua, "_reservation_cost", lambda _request: 1.0)
    return llm


def _wire_scope(root):
    """The worker normally supplies this account identity to the wire path."""
    return ua.usage_scope(ua.UsageScope(drive_root=root, task_id=WORK, root_task_id=WORK))


def _isolated_queue(root, monkeypatch, *, fallback="gpt-4.1"):
    saved_settings(monkeypatch, root, OUROBOROS_MODEL_FALLBACKS=fallback, OUROBOROS_TASK_REVIEW_MODE="off")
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


def _old_round(root, sticky, *, primary_wait=False):
    """An older body's round 4: one dispatched request without an outcome, and its saved repeat record."""
    _running_row(root, WORK)
    old = _LedgerLLM(root, lambda: httpx.ReadError("old response lost"))
    with pytest.raises(RuntimeError, match="Connection error"):
        old.chat()
    before = _ledger(root)
    assert len(before) == 1 and before[0]["state"] == "unresolved"
    ctx, limit = _loop_ctx(root, WORK)
    ctx.route_wait_on_primary = primary_wait
    limit.messages[:] = [{"role": "user", "content": "continue the work"}]
    limit.budget_tail = "no_tool"
    limit.accumulated_usage.update(execution_id="old-exec", _last_llm_error_kind=sticky,
                                    _last_llm_retry_same_request=True, _transport_deaths=dict(LEGACY))
    return limit


def _create_old_pause(root, sticky, *, primary_wait=False):
    with pytest.raises(budget_pause.BudgetPauseRequested):
        budget_pause.request_pause(_old_round(root, sticky, primary_wait=primary_wait),
                                   rail=budget_pause.RAIL_GLOBAL_EXHAUSTED, scope="global",
                                   reason_text="historical budget stop")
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


def _recovered_kwargs(root, llm):
    """Attempt 2 restores attempt 1's working checkpoint as a crash or restart does: no Resume grant."""
    task = {"id": WORK}
    assert working_checkpoint.attach_recovery(root, task, source_task_id=WORK, from_attempt=1, cause="worker_crash")
    kwargs = _loop_kwargs(root, llm, [])
    ctx = kwargs["tools"]._ctx
    ctx.task_id, ctx.task_attempt, ctx.budget_drive_root = WORK, 2, root
    ctx.working_recovery = task["_working_recovery"]
    return kwargs


def _run_parkable_wire(root, llm, clock, task):
    from ouroboros.model_wait import task_model_wait_scope

    kwargs = _loop_kwargs(root, llm, [])
    ctx = kwargs["tools"]._ctx  # a fresh loop, registry and mailbox on every entry
    ctx.task_id, ctx.task_attempt, ctx.task_started_at = WORK, 1, clock.time()
    ctx.task_metadata, ctx.budget_drive_root, ctx.task_lifecycle_bound = task["metadata"], root, True
    ctx.owner_wait_callback = lambda *_a, **_kw: "owner_input"
    ctx.budget_pause_resume = task.get("_budget_pause_resume")
    with (_wire_scope(root), task_model_wait_scope(
        task=task, drive_root=root, event_queue=None, worker_slot_held=False, owner_control=lambda: "",
    ) as waiter):
        waiter.tool_context = ctx
        ctx.model_wait_context = waiter
        return run_llm_loop(**kwargs, task_type="task")


@pytest.mark.parametrize("window, vendor, spare_lost, arrival", [
    pytest.param(150, True, False, "", id="resumes-after-provider-delay"),
    pytest.param(45, True, False, "", id="deadline-ends-without-recap"),
    pytest.param(45, True, True, "", id="deadline-after-spare-loss-still-fails"),
    pytest.param(150, False, False, "", id="quick-pause-is-not-a-new-owner-message"),
    pytest.param(150, False, False, "owner", id="owner-words-during-cold-pause-advance-redial"),
    pytest.param(150, True, False, "owner", id="owner-words-during-cold-pause-keep-server-minimum"),
    pytest.param(150, True, False, "short", id="pause-before-spare-keeps-next-primary-lap"),
    pytest.param(150, True, True, "inline", id="loss-in-walk-after-inline-wait-still-needs-probe-on-resume"),
    pytest.param(20, True, False, "final-redial", id="pause-after-final-redial-cannot-send-again"),
])
def test_cold_owner_pause_keeps_the_unfinished_round_wait(tmp_path, monkeypatch, window, vendor, spare_lost, arrival):
    """A fresh loop keeps the old timer even if Pause looked like mail or the spare failed more recently."""
    from supervisor.events_budget import install_exact_budget_pause
    from supervisor.owner_pause_control import request_owner_pause
    from tests.test_budget_pause_lineage import _sup
    from tests.test_unknown_fallback_first import REACHED, _dispatch_deadline, _http_refusal, _redial_clock

    spare = "vendor/spare"
    short, inline = arrival == "short", arrival == "inline"
    final_redial = arrival == "final-redial"
    tail = "vendor/last" if inline else spare
    fallback = f"{spare},{tail}" if inline else spare
    queue, workers = _isolated_queue(tmp_path, monkeypatch, fallback=fallback if vendor else "")
    monkeypatch.setenv("OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL", "1")
    probes = []

    def observe(_llm, model, **_kw):
        probes.append((clock.monotonic(), model, len(llm.sent)))
        return REACHED

    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", observe)
    monkeypatch.setattr(budget_pause, "_publish_hold", lambda _ctx, row: pytest.fail(f"exact park/Resume held: {row}"))

    def lost_wire():
        return Wire(chunk({"content": "uncommitted"}))

    if final_redial:
        steps = [lost_wire(), lost_wire(), _http_refusal(503), lost_wire(), _http_refusal(503), lost_wire()]
    elif short:
        steps = [lost_wire(), _http_refusal(503, retry_after=1)]
    elif inline:
        steps = [_http_refusal(503, retry_after=1), _http_refusal(400), lost_wire()]
    else:
        steps = [lost_wire()] + ([_http_refusal(503, retry_after=120), lost_wire() if spare_lost else _http_refusal(400)]
                                 if vendor else [])
    llm = _wire(tmp_path, monkeypatch, *steps, ok_wire("Recovered same round."))
    primary, pause_at = llm.default_model(), []
    prefix_models = [primary, primary, spare] if vendor else [primary]
    prefix_times = [0, 4, 4] if vendor else [0]
    if short:
        prefix_models, prefix_times = [primary, primary], [0, 4]
    if inline:
        prefix_times = [0, 1, 1]
    if final_redial:
        prefix_models = [primary, primary, spare, primary, spare, primary]
        prefix_times = [0, 4, 4, 12, 12, 17]
    earliest = 124 if vendor else (3 if arrival == "owner" else 4)

    def pause_now(at):
        assert request_owner_pause(WORK, request_id="during-model-wait")["ok"]
        pause_at.append(at)

    def during_sleep(now, seconds):
        when = now if vendor else 2
        if short or inline or final_redial or len(llm.sent) != len(prefix_times) or pause_at or not now <= when <= now + seconds:
            return None
        pause_now(when)
        return when - now

    _redial_clock(monkeypatch, llm, during_sleep=during_sleep)
    clock = loop_transport.time
    sent_at, create = [], llm._endpoint.chat.completions.create
    if short or inline or final_redial:
        def rebind(plan, *_a, model, start_mode, publish=True, **_kw):
            if not publish and model == tail and not pause_at and len(llm.sent) == len(prefix_times):
                pause_now(clock.monotonic())  # no HTTP call has been made to this fallback
            return plan, start_mode

        monkeypatch.setattr(loop, "_rebind_context_fit_plan", rebind)

    def physical_send(**kw):
        sent_at.append(clock.monotonic())
        if short and kw["model"] == spare:
            llm.sent.append(kw)
            raise _http_refusal(400)
        return create(**kw)

    monkeypatch.setattr(llm._endpoint.chat.completions, "create", physical_send)
    deadline = _dispatch_deadline(monkeypatch, window)
    task = {"id": WORK, "type": "task", "chat_id": 0, "root_task_id": WORK, "_attempt": 1,
            "metadata": {"root_task_id": WORK, "deadline_at": deadline}}
    _running_row(tmp_path, WORK)
    workers.RUNNING[WORK] = {"task": task, "worker_id": 0, "attempt": 1}

    with pytest.raises(budget_pause.BudgetPauseRequested) as caught:
        _run_parkable_wire(tmp_path, llm, clock, task)
    budget_pause.end_dispatch_fence(WORK)  # the departing worker no longer owns the in-process guard
    paused = caught.value.pause
    assert paused["rail"] == budget_pause.RAIL_OWNER_PAUSE
    assert pause_at == [17 if final_redial else 1 if inline else 4 if vendor else 2]
    assert [post["model"] for post in llm.sent] == prefix_models and sent_at == prefix_times
    saved = json.loads(read_actor_source_bytes(tmp_path, WORK, paused["source_ref"]))
    assert saved["resume_point"]["budget_tail"] == "no_tool" and saved["resume_point"]["phase"] == "boundary"
    assert saved["resume_point"]["round_idx"] == saved["round_idx"] == 1
    lost = next(row for row in saved["usage"]["llm_call_refs"] if row["failure_code"] == "provider_outcome_unknown")
    other = saved["usage"]["llm_call_refs"][1:]
    assert lost["failure_code"] == "provider_outcome_unknown"
    if final_redial:
        assert sum(row.get("status_code") == 503 for row in other) == 2
    elif vendor and not (short or inline):
        busy, spare_failure = other
        assert busy["status_code"] == 503 and busy["retry_after_until_ts"] == clock.time() + 120
        assert spare_failure["failure_code"] == ("provider_outcome_unknown" if spare_lost else "bad_request")
    elif not vendor:
        assert not other and not lost.get("retry_after_until_ts")
    before = _ledger(tmp_path)
    loss = next(row for row in before if row["attempt_id"] == lost["physical_attempt_id"])
    assert len(before) == len(prefix_times) and loss["state"] == "unresolved" and loss.get("cost_usd") is None
    assert not loss.get("cost_final")
    if final_redial:
        lost_ids = {row["physical_attempt_id"] for row in saved["usage"]["llm_call_refs"]
                    if row["failure_code"] == "provider_outcome_unknown"}
        # A 503 can also leave its charge unresolved. Only the primary lost answers.
        assert lost_ids == {before[i]["attempt_id"] for i in (0, 1, 3, 5)}
        assert len(lost_ids) == 4 and all(row["state"] == "unresolved" for row in before if row["attempt_id"] in lost_ids)

    install_exact_budget_pause(_sup(tmp_path, queue, workers), WORK, budget_pause.exact_pause_marker(paused)["checkpoint"])
    clock.sleep(1 if final_redial else 2 if short or inline else 10 if vendor else 1)
    letter = "Use these new owner words on the next attempt."
    if arrival == "owner":
        assert owner_mailbox.write_owner_message(tmp_path, letter, WORK, msg_id="words-while-cold")
    assert queue.resume_budget_paused_task(WORK)["ok"]
    task, = workers.PENDING
    text, usage, trace = _run_parkable_wire(tmp_path, llm, clock, task)

    assert budget_pause.budget_pause_row(tmp_path, WORK)["state"] == budget_pause.STATE_RESUMED
    assert usage["budget_pause_resume"]["grant_id"] == task["_budget_pause_resume"]["grant_id"]
    after = _ledger(tmp_path)
    assert after[:len(before)] == before
    if short or inline:
        if short:
            assert sent_at[:2] == [0, 4] and llm.sent[-1]["model"] == primary and sent_at[-1] >= 12
        else:
            assert sent_at[:3] == [0, 1, 1] and len(sent_at) == 4 and sent_at[-1] > 3
            assert any(3 < at <= sent_at[-1] and already_sent == 3 for at, _model, already_sent in probes)
        assert text == "Recovered same round." and after[-1]["state"] == "settled" and "forced_finalization" not in trace
    elif window > earliest:
        assert sent_at == prefix_times + [earliest] and llm.sent[-1]["model"] == primary and text == "Recovered same round."
        if arrival == "owner":
            assert letter in json.dumps(llm.sent[-1]["messages"])
        accepted, = _events(tmp_path, "llm_round")
        assert accepted["round_id"] == lost["round_id"] and "forced_finalization" not in trace
        assert len(after) == len(before) + 1 and after[-1]["state"] == "settled"
    else:
        assert sent_at == prefix_times and after == before  # neither a redial nor a paid deadline recap
        assert text != "Recovered same round." and trace["forced_finalization"]
        assert usage.get("execution_status") == "infra_failed"
        notice = (text + "\n" + usage.get("terminal_provider_notice", "")).lower()
        if final_redial:
            assert _events(tmp_path, "network_wait")[-1]["detail"] == "deadline_after_final_redial"
            assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"
        losses = "4 lost answers" if final_redial else "2 lost answers" if spare_lost else "1 lost answer"
        assert losses in notice and "cost" in notice and "unknown" in notice


@pytest.mark.parametrize("fault, rail, exit_detail, losses", [
    pytest.param(lambda: ua.BudgetExceeded("fixture", root_task_id=WORK), budget_pause.RAIL_DISPATCH_REFUSED,
                 "budget_exhausted", 1, id="budget"),
    pytest.param(lambda: ua.BudgetExceeded("fixture", root_task_id=WORK), budget_pause.RAIL_DISPATCH_REFUSED,
                 "budget_exhausted", 2, id="budget-after-second-loss"),
    pytest.param(lambda: ua.BillingAuthorityUnavailable("fixture", cause="tree_accounting_unavailable"),
                 budget_pause.RAIL_BILLING_AUTHORITY, "billing_authority_unreadable", 1, id="billing-read"),
    pytest.param(lambda: ua.ControlAuthorityUnavailable("fixture", cause="dispatch_fence_unreadable"),
                 budget_pause.RAIL_CONTROL_AUTHORITY, "control_authority_unreadable", 1, id="control-read"),
    pytest.param(lambda: PhysicalDispatchInterrupted("owner_pause_authority_unreadable"),
                 budget_pause.RAIL_CONTROL_AUTHORITY, "owner_pause_authority_unreadable", 1, id="pause-fence-read"),
])
def test_refusal_before_spare_dispatch_parks_a_fresh_probe_on_resume(tmp_path, monkeypatch, fault, rail, exit_detail, losses):
    """An admission fault on the spare, which reaches no wire, follows a lost primary answer and a missed probe, or the
    second answer lost to a repeat. The lap that repeat still owes starts before the park, so the paused time counts."""
    from supervisor.events_budget import install_exact_budget_pause
    from tests.test_budget_pause_lineage import _sup
    from tests.test_unknown_fallback_first import REACHED, _dispatch_deadline, _redial_clock

    spare = "vendor/spare"
    queue, workers = _isolated_queue(tmp_path, monkeypatch, fallback=spare)
    llm = _wire(tmp_path, monkeypatch, *(Wire(chunk({"content": "uncommitted"})) for _ in range(losses)),
                ok_wire("Recovered after a fresh probe."))
    _redial_clock(monkeypatch, llm)
    clock, primary = loop_transport.time, llm.default_model()
    deadline = _dispatch_deadline(monkeypatch, 150)
    task = {"id": WORK, "type": "task", "chat_id": 0, "root_task_id": WORK, "_attempt": 1,
            "metadata": {"root_task_id": WORK, "deadline_at": deadline}}
    _running_row(tmp_path, WORK)
    workers.RUNNING[WORK] = {"task": task, "worker_id": 0, "attempt": 1}
    probes, refused, before_wire = [], [], []

    def probe(_llm, model, **_kw):
        probes.append((clock.monotonic(), model, len(llm.sent)))
        return REACHED if len(probes) + losses > 2 else {}  # the first probe succeeds only where a second loss follows

    reserve = ua.reserve_attempt

    def reserve_spare(request):
        if request.model == spare and not refused:
            refused.append(request.model)
            raise fault()
        return reserve(request)

    create = llm._endpoint.chat.completions.create

    def physical_send(**kwargs):
        before_wire.append((clock.monotonic(), kwargs["model"], len(probes)))
        return create(**kwargs)

    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", probe)
    monkeypatch.setattr(llm._endpoint.chat.completions, "create", physical_send)
    monkeypatch.setattr(budget_pause, "_publish_hold", lambda _ctx, row: pytest.fail(f"exact park/Resume held: {row}"))
    with monkeypatch.context() as unavailable:
        unavailable.setattr(ua, "reserve_attempt", reserve_spare)
        with pytest.raises(budget_pause.BudgetPauseRequested) as caught:
            _run_parkable_wire(tmp_path, llm, clock, task)
    budget_pause.end_dispatch_fence(WORK)
    paused = caught.value.pause
    assert paused["rail"] == rail and refused == [spare] and probes == [(4, primary, 1)]
    assert before_wire == [(0, primary, 0), (4, primary, 1)][:losses]
    saved = json.loads(read_actor_source_bytes(tmp_path, WORK, paused["source_ref"]))
    carried = saved["usage"]["_round_wait"]
    assert carried["wait_cause"] == "provider_outcome_unknown" and carried["route"] == [primary, False]
    assert carried["noted_losses"] == losses
    assert carried["redial_at"] == (clock.time() + 8 if losses == 2 else None)  # no call since the missed probe: none owed
    before = _ledger(tmp_path)
    assert len(before) == losses and all(row["state"] == "unresolved" and row.get("cost_usd") is None for row in before)
    assert carried["outcome_custody"]["physical_attempt_id"] == before[-1]["attempt_id"]
    assert [(event["phase"], event["detail"]) for event in _events(tmp_path, "network_wait")
            if event["phase"] == "ended"] == [("ended", exit_detail)]

    install_exact_budget_pause(_sup(tmp_path, queue, workers), WORK, budget_pause.exact_pause_marker(paused)["checkpoint"])
    clock.sleep(2 if losses == 1 else 20)  # the second loss's 8-second lap ends while the work is parked
    at = clock.monotonic()
    # The admission fault is gone when the supervisor parks. The technical
    # rails therefore wake at confirmation; only the money rail needs Resume.
    money = rail == budget_pause.RAIL_DISPATCH_REFUSED
    if money:
        grant = queue.resume_budget_paused_task(WORK)
        assert grant["ok"], grant
    resumed, = workers.PENDING
    handoff = resumed["_budget_pause_resume"]
    assert handoff["authority"] == ("explicit_resume" if money else "authority_readable")
    assert handoff["pause_id"] == paused["pause_id"] and handoff["source_ref"] == paused["source_ref"]
    assert resumed["metadata"]["deadline_at"] == deadline
    text, usage, trace = _run_parkable_wire(tmp_path, llm, clock, resumed)
    assert probes == [(4, primary, 1), (at, primary, losses)]  # fresh primary probe before any new paid call
    assert before_wire[losses:] == [(at, primary, 2)]
    assert text == "Recovered after a fresh probe." and "forced_finalization" not in trace
    assert budget_pause.budget_pause_row(tmp_path, WORK)["state"] == budget_pause.STATE_RESUMED
    assert usage["budget_pause_resume"]["grant_id"] == resumed["_budget_pause_resume"]["grant_id"]
    assert _events(tmp_path, "llm_round")[-1]["round_id"] == carried["round_id"]
    *old, accepted = _ledger(tmp_path)
    assert old == before and accepted["state"] == "settled"
    assert accepted["attempt_id"] not in {row["attempt_id"] for row in before}


def _wrap_up(root):
    """The owner's Wrap up as Stop writes it: a finalize intent and its mailbox control."""
    intent = cancel_intents.request_cancel(root, WORK, requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
    assert owner_mailbox.write_owner_message(root, REASON_OWNER_REQUESTED_FINALIZATION, WORK,
                                             msg_id=owner_stop_control_id(intent), kind=owner_mailbox.KIND_FINALIZE_NOW)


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


def _resume_success_then_new_round(root, queue, workers, row, *, wrap_up=False):
    class WithToolTail(_ResumeLedgerLLM):
        def chat(self, **kwargs):
            reply, usage = super().chat(**kwargs)
            usage = {**usage, "ledger_attempt_ids": [_ledger(root)[-1]["attempt_id"]]}
            if self.calls == 1:
                if wrap_up:  # the owner's Wrap up lands before this round's tool tail
                    _wrap_up(root)
                return {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "tool-1", "type": "function", "function": {"name": "list_files", "arguments": "{}"},
                }]}, usage
            assert sum(m.get("role") == "tool" and m.get("tool_call_id") == "tool-1"
                       for m in kwargs["messages"]) == 1
            return reply, usage

    resumed = WithToolTail(root, "tool", "ok")
    kwargs = _resume_kwargs(root, queue, workers, row, resumed)
    text, usage, trace = run_llm_loop(**kwargs)
    rows = [r for r in _ledger(root) if r["task_id"] == WORK]
    calls = [(r["round_id"], r["physical_attempt_id"]) for r in _events(root, "llm_round")]
    print("LEGACY_SUCCESS_OBSERVED", calls, [(r["attempt_id"], r["state"]) for r in rows])
    # The usable reply ends the old round's fence: its own Wrap up summarizes as usual, else round 5 runs.
    assert text == "done" and resumed.calls == 2
    assert [round_id for round_id, _id in calls] == [ROUND, ROUND if wrap_up else "old-exec:round:5"]
    assert [r["state"] for r in rows] == ["unresolved", "settled", "settled"]
    assert set(attempt_id for _, attempt_id in calls) == {r["attempt_id"] for r in rows[1:]}
    assert not {"_transport_deaths", "_legacy_resume_send", "_pending_transport_outcome"} & set(usage)
    assert ua.usage_projection(root)["unresolved_upper_bound_usd"] == 1.0
    if wrap_up:
        assert (usage["reason_code"], trace["forced_finalization"]["source"]) == (REASON_OWNER_REQUESTED_FINALIZATION, "model")


@pytest.mark.parametrize("wrap_up", [False, True])
def test_usable_resumed_reply_ends_the_fence_for_its_tail_and_next_round(tmp_path, monkeypatch, wrap_up):
    root = tmp_path / "data"
    root.mkdir()
    queue, workers = _isolated_queue(root, monkeypatch)
    row = _repause(root, queue, workers, _create_old_pause(root, "bad_request"))
    before_effects = working_checkpoint.save_before_effects
    saved_rounds = []

    def observe(limit):
        if limit.round_idx == 4:
            saved_rounds.append(limit.round_idx)
            assert not {"_transport_deaths", "_legacy_resume_send"} & set(limit.accumulated_usage)
        return before_effects(limit)

    monkeypatch.setattr(working_checkpoint, "save_before_effects", observe)
    _resume_success_then_new_round(root, queue, workers, row, wrap_up=wrap_up)
    assert saved_rounds


@pytest.mark.parametrize("status, primary_wait, place_work", [
    (402, False, False), (429, False, False), (503, False, False), ("empty", False, False), (402, True, False),
    pytest.param(401, True, True, id="place-primary-auth"), pytest.param(402, True, True, id="place-primary-quota"),
])
def test_resume_has_no_second_wire_send_after_an_unusable_response(tmp_path, monkeypatch, status, primary_wait, place_work):
    from ouroboros import model_wait

    queue, workers = _isolated_queue(tmp_path, monkeypatch, fallback="" if place_work else "gpt-4.1")
    row = _create_old_pause(tmp_path, "provider_outcome_unknown", primary_wait=primary_wait)
    if place_work:
        sends = []

        def peer(request):
            if request.method != "POST":
                return httpx.Response(404)
            assert request.url.path.endswith("/chat/completions")
            sends.append(request)
            return httpx.Response(status, json={"error": {"code": status, "message": "fixture refusal"}})

        llm = _wire(tmp_path, monkeypatch, http_peer=peer)
    else:
        first = (Wire(chunk({}, finish="stop"), b"data: [DONE]\n\n") if status == "empty"
                 else httpx.HTTPStatusError("fixture refusal", request=httpx.Request("POST", "https://fixture.invalid"),
                                           response=httpx.Response(status)))
        llm = _wire(tmp_path, monkeypatch, first, ok_wire("duplicate must not be sent"))
        sends = llm.sent
    kwargs = _resume_kwargs(tmp_path, queue, workers, row, llm)
    monkeypatch.setattr(model_wait.TaskModelWait, "wait", lambda *_a, **_kw: pytest.fail("Resume allowed only one send"))
    task = {"id": WORK, "_attempt": 1,
            **({"metadata": {"presence_binding_authority": {"binding_id": "test-place"}}} if place_work else {})}
    with (_wire_scope(tmp_path), model_wait.task_model_wait_scope(
            task=task, drive_root=tmp_path, event_queue=None, worker_slot_held=False, owner_control=lambda: "") as waiter):
        assert waiter.place_bound is place_work and waiter.waits_allowed
        waiter.tool_context = kwargs["tools"]._ctx
        waiter.tool_context.model_wait_context = waiter
        text, usage, trace = run_llm_loop(**kwargs)
        assert bool(waiter.tool_context.route_wait_on_primary) is primary_wait
    rows = [r for r in _ledger(tmp_path) if r["task_id"] == WORK]
    assert len(sends) == 1 and len({r["attempt_id"] for r in rows}) == 2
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


@pytest.mark.parametrize(("start", "control"), [
    ("recovered", None), ("recovered", "wrap_up"), ("granted", "wrap_up"), ("recovered", "deadline"), ("granted", "deadline"),
])
def test_old_round_before_its_own_send_dials_no_sender(tmp_path, monkeypatch, start, control):
    """A ready saved in the old round and recovered without a grant, or a granted round before its send: a sender
    that would answer is never dialed and the ledger keeps its rows. Wrap up, or the deadline's finalization
    window while still open, ends on the saved work without a summary call."""
    queue, workers = _isolated_queue(tmp_path, monkeypatch)
    llm = _ResumeLedgerLLM(tmp_path)  # it would answer "done" if dialed
    if start == "recovered":
        assert working_checkpoint.save_round(_old_round(tmp_path, "provider_outcome_unknown"), "ready")
        kwargs = _recovered_kwargs(tmp_path, llm)
    else:
        kwargs = _resume_kwargs(tmp_path, queue, workers, _create_old_pause(tmp_path, "provider_outcome_unknown"), llm)
    before = _ledger(tmp_path)
    if control == "wrap_up":
        _wrap_up(tmp_path)
    elif control == "deadline":  # inside the finalization grace, not past the deadline
        deadline = datetime.now(timezone.utc) + timedelta(seconds=30)
        kwargs["tools"]._ctx.task_metadata = {"deadline_at": deadline.isoformat()}
    _text, usage, trace = run_llm_loop(**kwargs)
    assert llm.calls == 0 and _ledger(tmp_path) == before and usage["_transport_deaths"] == LEGACY
    assert ("_legacy_resume_send" in usage) is (start == "granted")
    assert "attempt_id" not in usage.get("_legacy_resume_send", {})
    reason, source = {None: ("provider_unavailable", "provider_outcome_unknown_no_resend"),
                      "wrap_up": (REASON_OWNER_REQUESTED_FINALIZATION, "legacy_resume_no_recap"),
                      "deadline": ("deadline_local", "legacy_resume_no_recap")}[control]
    assert (usage["reason_code"], trace["forced_finalization"]["source"]) == (reason, source)
    if control is not None:
        assert usage["execution_status"] == "failed"
    if control == "deadline":
        assert "no terminal provider outcome" in usage["terminal_host_notice"]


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
    with _wire_scope(tmp_path):
        text, usage, trace = run_llm_loop(**_recovered_kwargs(tmp_path, llm))
    after = [r for r in _ledger(tmp_path) if r["task_id"] == WORK]
    assert after[:2] == rows
    if released_before_wire:
        assert llm.calls == 2 and text == "done" and [r["state"] for r in after] == ["unresolved", "released", "settled"]
        assert not {"_transport_deaths", "_legacy_resume_send"} & set(usage) and after[-1]["attempt_id"] != claim["attempt_id"]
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
