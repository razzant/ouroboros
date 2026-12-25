"""A released ``auth_changed`` receipt is asked once more as a new operation on the same route.

The engine proves the request never left (``dispatch.state=not_started``) because the account's
authentication changed. The transport sends the same request ONCE more as a new operation (new
attempt, idempotency key and operation id; same route, account choice, pin and effort) inside the
existing no-start repair chain. A second refusal, an unknown outcome, an unreleased attempt and every
other code keep the caller's previous path: the classifier and the configured routes.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from ouroboros import llm_claudexor as transport
from ouroboros import usage_accounting as ua
from ouroboros.loop_llm_call import classify_llm_exception
from tests._native_model_testing import live_wait as live_wait
from tests.test_llm_claudexor import MODEL, ROUTE, ledger, result, setup as setup_fixture
from tests.test_model_substitution_rail import substituted
from tests.test_processing_claudexor import receipt, refusal

setup = setup_fixture
AUTH = {"code": "auth_changed", "message": "The account's authentication changed; retry the operation.",
        "context": {"generationStarted": False}}


def auth_refusal():
    return result(outcome="failed", problem=AUTH)


def send(client, asynchronous, **kwargs):
    messages = [{"role": "user", "content": "hi"}]
    if asynchronous:
        return asyncio.run(client.chat_async(messages, MODEL, **kwargs))
    return client.chat(messages, MODEL, **kwargs)


def events(root, kind):
    path = root / "logs" / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return [row for row in rows if row.get("type") == kind]


@pytest.mark.parametrize(("pin", "asynchronous"), [("", False), ("account-a", False), ("account-a", True)])
def test_released_auth_change_answers_from_one_new_operation_on_the_same_route(setup, asynchronous, pin):
    root, gateway, client = setup
    gateway.results, gateway.dispatch = [auth_refusal(), result()], ["not_started", "response_received"]
    message, usage = send(client, asynchronous, reasoning_effort="high", model_account_override=pin)
    assert message["content"] == "Ответ 🐍"
    first, second = (payload for payload, _key in gateway.uploads)
    assert first == second and "retryOfOperationId" not in second
    assert second["account"] == ({"mode": "pin", "profileId": pin} if pin else {"mode": "auto"})
    assert second["options"]["reasoningEffort"] == "high" and second["model"] == "exact-model"
    assert gateway.creates[0] != gateway.creates[1] and len(gateway.accepted_operations) == 2
    assert len(set(usage["ledger_attempt_ids"])) == 2 and usage["claudexor"]["operation_id"] == "op-1"
    assert [row["state"] for row in ledger(root)] == ["released", "settled"]
    [event] = events(root, "model_operation_reissued")
    assert (event["cause"], event["operation_id"], event["task_id"]) == ("auth_changed", "op-0", "task-one")


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("with_waiter", [False, True])
def test_a_reissue_without_a_fresh_fit_preserves_the_original_refusal(setup, request, asynchronous, with_waiter):
    """A physical request can outlive its maker or have a waiter without a callback for this role."""
    root, gateway, client = request.getfixturevalue("live_wait")[:3] if with_waiter else setup
    gateway.results, gateway.dispatch = [auth_refusal(), result()], ["not_started", "response_received"]
    fit = ua.PhysicalAttemptContext("owner_max", "max", "cold_estimate", "old-account", "round-one", None, 900_000,
                                  False, False)
    with ua.bind_physical_attempt_context(fit):
        with pytest.raises(transport.ClaudexorModelNotDispatched) as raised:
            send(client, asynchronous, model_role="main")
    assert raised.value.code == "auth_changed" and raised.value.operation_id == "op-0"
    assert raised.value.presence_all_operations_not_started is True
    assert [row["state"] for row in ledger(root)] == ["released"]
    assert len(gateway.accepted_operations) == 1 and not events(root, "model_operation_reissued")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_second_auth_change_keeps_the_previous_refusal(setup, asynchronous):
    root, gateway, client = setup
    gateway.results, gateway.dispatch = [auth_refusal()] * 3, ["not_started"] * 3
    with pytest.raises(transport.ClaudexorModelNotDispatched) as raised:
        send(client, asynchronous)
    assert raised.value.code == "auth_changed" and raised.value.operation_id == "op-1"
    assert raised.value.presence_all_operations_not_started is True
    assert len(gateway.accepted_operations) == 2
    assert [row["state"] for row in ledger(root)] == ["released", "released"]
    classified = classify_llm_exception(raised.value)
    assert (classified.kind, classified.retry_same_request) == ("bad_request", False)


@pytest.mark.parametrize(("case", "asynchronous"), [
    ("unknown_outcome", False),
    ("unknown_dispatch", False),
    ("unknown_dispatch", True),
    ("unreleased", False),
    ("other_code", False),
    ("other_code", True),
])
def test_only_a_released_typed_auth_change_is_asked_again(setup, monkeypatch, asynchronous, case):
    root, gateway, client = setup
    value, dispatch = auth_refusal(), "not_started"
    if case == "unknown_outcome":
        value["outcome"], dispatch = "unknown", "response_received"
    if case == "unknown_dispatch":
        dispatch = "unknown"
    if case == "unreleased":
        monkeypatch.setattr(ua, "release_pre_dispatch_attempt", lambda *_: False)
    if case == "other_code":
        value["problem"] = {**AUTH, "code": "auth_unavailable"}
    gateway.results, gateway.dispatch = [value, result()], [dispatch, "response_received"]
    with pytest.raises(transport.ClaudexorModelError) as raised:
        send(client, asynchronous)
    assert len(gateway.accepted_operations) == 1 and not events(root, "model_operation_reissued")
    if case.startswith("unknown"):
        assert raised.value.code == "model_outcome_unknown"
    if case == "unreleased":
        assert raised.value.physical_attempt_capture.state == "unresolved"


def test_a_pause_after_the_refusal_sends_nothing_more(setup):
    _root, gateway, client = setup
    gateway.results, gateway.dispatch = [auth_refusal(), result()], ["not_started", "response_received"]
    with pytest.raises(transport.ClaudexorModelNotDispatched) as raised:
        send(client, False, model_poll_control=lambda: "owner_paused" if gateway.accepted_operations else None)
    assert raised.value.control_reason == "owner_paused" and len(gateway.accepted_operations) == 1


@pytest.mark.parametrize("order", [("auth", "native"), ("native", "auth"), ("processing", "native", "auth")])
def test_each_cause_keeps_its_one_repair_in_the_same_bounded_loop(setup, monkeypatch, order):
    root, gateway, client = setup
    monkeypatch.setattr(transport, "model_sources", lambda **_kw: {
        "sources": [{"id": "codex", "processingPreferences": ["standard", "fast", "economy"]}]})
    native = result(outcome="failed", route={**ROUTE, "credentialProfileId": "account-b"},
                    problem={"code": "invalid_continuation", "message": "Account changed"})
    steps = {"auth": (auth_refusal(), "not_started"), "native": (native, "not_started"),
             "processing": (refusal(), "response_received")}
    gateway.results = [steps[cause][0] for cause in order] + [{**result(), "processing": receipt()}]
    gateway.dispatch = [steps[cause][1] for cause in order] + ["response_received"]
    client.chat([result()["message"]], MODEL, processing_preference="economy")
    assert len(gateway.accepted_operations) == len(order) + 1
    states = [row["state"] for row in ledger(root)]
    assert states == ["settled" if cause == "processing" else "released" for cause in order] + ["settled"]


def test_a_discarded_answer_ends_presence_no_start_but_not_the_repair(setup, monkeypatch):
    """Presence's all-not-started fact only accumulates; the repair reads this refusal's own receipt."""
    _root, gateway, client = setup
    monkeypatch.setenv("OUROBOROS_SERVED_MODEL_REDOS", "1")
    gateway.results = [substituted(), auth_refusal(), auth_refusal()]
    gateway.dispatch = ["response_received", "not_started", "not_started"]
    with pytest.raises(transport.ClaudexorModelNotDispatched) as raised:
        send(client, False)
    assert len(gateway.accepted_operations) == 3
    assert raised.value.presence_all_operations_not_started is False


@pytest.mark.parametrize(("asynchronous", "case"), [
    (False, "released"), (True, "released"), (False, "received"), (True, "received"), (False, "unknown"),
    (False, "unreleased"), (True, "unreleased"), (False, "contradictory"),
    (False, "different_attempt"), (True, "different_attempt"), (False, "other_strict"),
    (False, "overlapping_strict"), (True, "overlapping_strict"), (False, "other_code"),
    (False, "same_error_twice"), (True, "same_error_twice"), (False, "text_only"),
])
def test_legacy_resume_reissues_only_its_unstarted_auth_operation(setup, monkeypatch, asynchronous, case):
    from dataclasses import replace

    from ouroboros import budget_pause, working_checkpoint
    from ouroboros.transport_custody import LegacyResumeSend, arm_legacy_resume, single_physical_send
    from tests._budget_pause_exact_helpers import _fast_hold, _loop_ctx

    root, gateway, client = setup
    root.mkdir(exist_ok=True)
    _fast_hold(monkeypatch, budget_pause)
    ctx, limit = _loop_ctx(root, "task-one")
    round_id = f"old-exec:round:{limit.round_idx}"
    history = {"round_id": round_id, "count": 1, "error_kind": "provider_outcome_unknown"}
    usage = {"execution_id": "old-exec", "_transport_deaths": history.copy()}
    arm_legacy_resume(usage, ctx.task_id, limit.round_idx, {"authority": "explicit_resume", "grant_id": "g"})
    limit.accumulated_usage = usage
    old = ua.reserve_attempt(ua.AttemptRequest(model=MODEL, provider="claudexor", reservation_usd=1.0))
    ua.mark_dispatched(old)
    ua.mark_unresolved(old, "old fixture outcome is unknown")
    [prior] = ledger(root)
    assert working_checkpoint.save_round(limit, "ready")

    unsent = {**auth_refusal(), "message": None, "usage": None, "cost": None, "appliedOptions": None}
    value, dispatch = unsent, "not_started"
    if case == "received":
        dispatch = "response_received"
    elif case == "unknown":
        dispatch = "unknown"
    elif case == "contradictory":
        value = auth_refusal()  # not_started beside an actual answer, tokens and valuation
    elif case == "other_code":
        value = {**unsent, "problem": {**AUTH, "code": "auth_unavailable"}}
    elif case == "text_only":
        value = {**unsent, "problem": {"message": "auth_changed"}}
    elif case == "unreleased":
        monkeypatch.setattr(ua, "release_pre_dispatch_attempt", lambda *_: False)
    elif case == "different_attempt":
        record_capture = ua._record_attempt_capture

        def misbound_capture(*args, **kwargs):
            capture = record_capture(*args, **kwargs)
            if capture.state == "released" and (error := kwargs.get("exc")) is not None:
                error.physical_attempt_capture = replace(capture, attempt_id=old.attempt_id)
            return capture

        monkeypatch.setattr(ua, "_record_attempt_capture", misbound_capture)
    gateway.results = [value, unsent if case == "same_error_twice" else result()]
    gateway.dispatch = [dispatch, "not_started" if case == "same_error_twice" else "response_received"]
    record = usage["_legacy_resume_send"]
    claim = (lambda _reservation: None) if case == "other_strict" else LegacyResumeSend(
        record, ctx.task_id, round_id, auth_reissue=case != "overlapping_strict")
    create, claims_at_create = gateway.create_model_operation, []

    def observe_create(*args, **kwargs):
        if case != "other_strict":
            _, ready = working_checkpoint.read_working(root, ctx.task_id, 1)
            claims_at_create.append(ready["usage"]["_legacy_resume_send"]["attempt_id"])
        return create(*args, **kwargs)

    monkeypatch.setattr(gateway, "create_model_operation", observe_create)
    with working_checkpoint.model_call_scope(limit), single_physical_send(claim):
        if case == "released":
            message, facts = send(client, asynchronous, model_account_override="account-a")
            assert message["content"] == "Ответ 🐍" and facts["claudexor"]["operation_id"] == "op-1"
        else:
            with pytest.raises(transport.ClaudexorModelError):
                send(client, asynchronous, model_account_override="account-a")
    rows = ledger(root)
    assert rows[0] == prior and usage["_transport_deaths"] == history
    assert len(gateway.accepted_operations) == (2 if case in {"released", "same_error_twice"} else 1)
    if case != "other_strict":
        assert claims_at_create == gateway.creates == [row["attempt_id"] for row in rows[1:]]
    if case in {"released", "same_error_twice"}:
        first, second = [payload for payload, _ in gateway.uploads]
        assert first == second and second["account"] == {"mode": "pin", "profileId": "account-a"}
        assert "retryOfOperationId" not in second and gateway.creates[0] != gateway.creates[1]
        assert [gateway.dispatch[i] for i in gateway.accepted_operations.values()] == (
            ["not_started", "response_received"] if case == "released" else ["not_started", "not_started"])
        assert [row["state"] for row in rows] == ["unresolved", "released", "settled" if case == "released" else "released"]
    elif case in {"unknown", "contradictory", "unreleased"}:
        assert rows[-1]["state"] == "unresolved"
