"""A cold owner Pause in a denial round loses no terminal failure status.

A answers 400, the first spare B answers a quota refusal (the owner's wait card opens) and the second spare C answers a
typed Codex denial. On B's card the owner Pauses: the round parks cold through the real park
(``budget_pause._exact_continuation_row``), whose own filter drops ``execution_status`` / ``reason_code`` from the
saved usage. While the work is paused B is removed from Settings; the same round is then resumed cold by a fresh
worker through the real ``resume_paused_loop``. B is gone and C is the model that declined, so the round must end on
its own with the failure status initialized and a provider notice that names the denial. A refused but did not
decline: after the restore it may be asked again, as in any round (the base release's rule), and refuses once more.

The park here is the real ``budget_pause._exact_continuation_row`` over the loop's live limit context and the real
cold Resume. The context is the one the loop's own owner-pause boundary (``enter_owner_pause``) is handed after the
owner's fence closed at the card poll: the card poll raises the interruption a real Pause raises, and the test stops
at that boundary.
"""

from copy import deepcopy
import json
import queue

import pytest

from ouroboros import budget_pause, loop, loop_transport, route_choice
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.model_wait import ModelWaitInterrupted
from tests._native_model_testing import _loop_tools, result
from tests._native_model_testing import A, B, C, SIBLING, THIRD, _BAD, _DENIED, _QUOTA, _WORDS, _says, _sibling_main, live_wait as live_wait, main_call as main_call, setup as setup  # noqa: F401 -- the shared scripted engine and its fixtures

REFUSAL_NO_RESEND = "same_route_refusal_no_resend"


class CardOpen(BaseException):
    """The test's own stop at the moment the owner would press Pause on the open wait card."""


@pytest.mark.parametrize("retry_after", [False, True], ids=["ordinary-refusal", "pending-provider-delay"])
def test_a_cold_pause_restore_of_a_denial_round_never_resends_the_declined_model(main_call, monkeypatch, retry_after):
    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _sibling_main(monkeypatch, ctx, owner, [SIBLING, THIRD], accounts=("account-b", "account-c"))
    inner = tools._ctx
    root, task_id = ctx.drive_root, "task-one"  # live_wait's task
    inner.task_id = task_id
    inner.budget_drive_root = inner.drive_root

    first = _BAD
    if retry_after:
        busy = result(outcome="failed", problem={"code": "provider_failed", "message": "Provider asked to wait.",
            "retryable": True, "context": {"httpStatus": 503, "failure": {"cause": "overload", "retryAfterMs": 120_000,
                                                                       "otherCleanAccountsAvailable": False}}})
        first = (dict(busy, message=None, usage=None, cost=None), "response_received")
    steps = {A: [first, _BAD, _says("never")], B: [_QUOTA, _says("again")], C: [_DENIED, _says("third")]}
    waits, sent, create = [], [], gateway.create_model_operation
    probes = []

    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda seconds, _wake: waits.append(seconds) or False)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_k: probes.append(1) or {
        "kind": "upstream_http", "status_code": 200})
    monkeypatch.setattr("ouroboros.loop_llm_call._sleep_within_deadline", lambda *_a, **_k: True)
    monkeypatch.setattr(ctx.llm, "claudexor_model_catalog",
                        lambda source, account=None, *, requested_model="", **_k: {"source": source, "models": [{"id": requested_model}]})
    monkeypatch.setattr(budget_pause, "observe_task_runs", lambda *_a, **_k: {
        "runs": [], "observed_at": 0.0, "custody_read": "ok", "coverage_basis": "test"})  # no external work to stop

    # The round reaches the card once every route answered (A refused, B's quota deferred it, C declined); the owner's
    # Pause lands on the card's first poll: the owner's fence closes and the poll raises the interruption a real
    # Pause raises. The test stops at the loop's own owner-pause boundary, the round's live limit context in hand.
    watch, real_watch = [], route_choice.wait_watch_change
    held = {}
    real_enter = budget_pause.enter_owner_pause

    def watching(waiter, *args, **kwargs):
        watch.append(1)
        if [model for model, _account in sent] == [A, C] and not held.get("fenced"):
            budget_pause.begin_dispatch_fence(task_id)
            held["fenced"] = True
            raise ModelWaitInterrupted("owner_pause", role="fallback:0")
        return real_watch(waiter, *args, **kwargs)

    def entering(limit, *args, **kwargs):  # the loop's owner-pause boundary: at the round's start the fence is open
        if held.get("fenced"):
            held["limit"] = limit
            raise CardOpen
        return real_enter(limit, *args, **kwargs)

    monkeypatch.setattr(route_choice, "wait_watch_change", watching)
    monkeypatch.setattr(budget_pause, "enter_owner_pause", entering)

    def scripted(ref, *, idempotency_key, **options):
        if idempotency_key not in gateway.accepted_operations:
            payload = gateway.uploads[-1][0]
            rows = steps[payload["model"]]
            step = rows.pop(0) if len(rows) > 1 else rows[0]
            value, state = deepcopy(step)
            if value.get("route"):
                value["route"] = {**value["route"], "model": payload["model"],
                                  "credentialProfileId": payload["account"].get("profileId")}
            gateway.results.append(value)
            gateway.dispatch.append(state)
            if state != "not_started":
                sent.append((payload["model"], payload["account"].get("profileId")))
            assert len(gateway.results) < 40, f"runaway: {sent}"
        return create(ref, idempotency_key=idempotency_key, **options)

    gateway.results, gateway.dispatch = [], []
    monkeypatch.setattr(gateway, "create_model_operation", scripted)
    held["limit"] = None

    def run():
        return loop.run_llm_loop(ctx.messages, tools, ctx.llm, ctx.drive_logs, lambda *_a, **_k: None, queue.Queue(),
                                task_id=task_id, drive_root=root, event_queue=events, initial_effort="high",
                                task_type="task")

    with pytest.raises(CardOpen):
        run()
    assert held.get("limit") is not None, "the loop never reached its owner-pause boundary"
    limit, before, live = held["limit"], list(sent), dict(inner._accumulated_usage)
    budget_pause.end_dispatch_fence(task_id)
    held["fenced"] = False
    assert [model for model, _account in before] == [A, C], before  # B's quota refusal sent nothing
    cards = [event for event in list(events.queue) if event.get("type") == "task_model_wait"]
    assert cards and cards[0]["state"] == "waiting"  # the owner's card for B is what the Pause lands on
    assert any(row.get("failure_code") == "codex_content_policy_denied" for row in live.get("llm_call_refs") or ())

    # The real park, on the owner rail: one stored continuation source and the pause row (the supervisor then parks
    # the task over it and grants its explicit Resume).
    monkeypatch.setattr(budget_pause, "_hold_control_reason", lambda _ctx: "")
    budget_pause.begin_dispatch_fence(task_id)
    try:
        paused = budget_pause._exact_continuation_row(
            limit, inner, pause_id="cold-pause-1", rail=budget_pause.RAIL_OWNER_PAUSE, scope="root",
            reason_text="This task tree was paused.", root_task_id=task_id, fault={},
            local=budget_pause.local_producer_observation(inner, timeout_sec=0.0))
    finally:
        budget_pause.end_dispatch_fence(task_id)
    assert paused["rail"] == budget_pause.RAIL_OWNER_PAUSE and paused["source_ref"]
    saved = json.loads(read_actor_source_bytes(root, task_id, paused["source_ref"]))
    assert "execution_status" not in saved["usage"] and "reason_code" not in saved["usage"]  # the cold park's filter
    assert saved["usage"]["llm_call_refs"] == live["llm_call_refs"]  # the round's denial travels with the source
    if retry_after:
        import time

        busy, = [row for row in saved["usage"]["llm_call_refs"] if row.get("status_code") == 503]
        assert busy["failure_code"] == "provider_transient" and busy["retry_after_until_ts"] > time.time()

    # While the work is paused the owner removes B from Settings; a fresh worker then takes the granted Resume.
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", THIRD)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-c"]}))
    fresh = _loop_tools(ctx, owner)
    resumed = fresh._ctx
    for name in ("task_metadata", "is_direct_chat", "current_task_type", "budget_drive_root"):
        setattr(resumed, name, getattr(inner, name))
    budget_pause.set_budget_pause(root, task_id, {**paused, "state": budget_pause.STATE_RESUME_GRANTED,
                                                  "grant": {"grant_id": "owner-resume-1", "generation": 1,
                                                            "paused_duration_sec": 1.0}})
    resumed.task_id, resumed.task_attempt = task_id, inner.task_attempt
    resumed.budget_pause_resume = {"pause_id": "cold-pause-1", "pause_generation": paused["pause_generation"],
                                   "grant_id": "owner-resume-1", "grant_generation": 1, "authority": "explicit_resume"}
    tools, inner = fresh, resumed
    text, usage, trace = run()

    after = sent[len(before):]
    assert budget_pause.budget_pause_row(root, task_id)["state"] == budget_pause.STATE_RESUMED
    assert usage["budget_pause_resume"]["grant_id"] == "owner-resume-1"  # the same round, resumed cold
    # A may be asked once more after an ordinary refusal. With a pending server minimum the round must not ask A
    # early or reopen an automatic wait after the denial, and C still cannot be asked on any account.
    assert [model for model, _account in after] == ([] if retry_after else [A]) and waits == [] and probes == [], (before, after, waits, probes)
    # (a) the park dropped both keys; the round's own end after the restore initializes them again.
    assert usage.get("execution_status") == "infra_failed" and usage.get("reason_code"), usage
    # (b) the round ended on its refusals (a refusal no-resend source, no degraded or delivery path), and its notice
    # names the failure.
    source = (trace.get("forced_finalization") or {}).get("source")
    if not retry_after:
        assert source == REFUSAL_NO_RESEND, source
    notice = usage.get("terminal_provider_notice") or text
    assert _WORDS in notice and C in notice, (notice, text)
    assert usage["terminal_provider_notice"] and text != usage["terminal_provider_notice"]  # the host notice, no summary call
    assert text not in ("never", "again", "third")
