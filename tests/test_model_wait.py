"""Model-wait ownership, controls and execution clocks preserve the live task."""

import contextvars
from concurrent.futures import ThreadPoolExecutor
import json
from types import SimpleNamespace
from datetime import datetime, timedelta, timezone

import pytest

from ouroboros import owner_mailbox as mailbox
from ouroboros import dialogue_store, model_wait
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.task_results import load_task_result, write_task_result
from tests._native_model_testing import MODEL, live_wait as live_wait, main_call as main_call, result, setup as setup
from tests._usage_store_testing import attempt_rows_in_start_order, ledger_rows as ledger
from tests._native_model_testing import ANOTHER_MODEL, substituted
from ouroboros.store import StoreError
from tests._store_shared import result_signature, seed_result, unreadable_result
from tests import _dialogue as dialogue_test

def test_wait_controls_never_enter_owner_dialogue_or_steal_other_kinds(tmp_path):
    mailbox.write_owner_message(tmp_path, "change the answer", "task-one", msg_id="owner-one")
    mailbox.write_owner_message(tmp_path, '{"wait_id":"wait-one"}', "task-one",
                                msg_id="wait-action", kind=mailbox.KIND_MODEL_WAIT)
    mailbox.write_owner_message(tmp_path, "finalize", "task-one", msg_id="stop-one",
                                kind=mailbox.KIND_FINALIZE_NOW)
    waiter_seen = set()
    waits = mailbox.drain_owner_entries(tmp_path, "task-one", waiter_seen,
                                        kinds={mailbox.KIND_MODEL_WAIT})
    assert [entry["msg_id"] for entry in waits] == ["wait-action"]
    assert waiter_seen == {"wait-action"}
    normal_seen = set()
    normal = mailbox.drain_owner_entries(tmp_path, "task-one", normal_seen)
    assert [entry["msg_id"] for entry in normal] == ["owner-one", "stop-one"]
    assert normal_seen == {"owner-one", "stop-one"}
    assert mailbox.drain_owner_entries(tmp_path, "task-one", waiter_seen,
                                        kinds={mailbox.KIND_MODEL_WAIT}) == []


def test_revoked_wait_control_is_withheld_by_selective_reader(tmp_path):
    mailbox.write_owner_message(tmp_path, "request", "task-one", msg_id="wait-action",
                                kind=mailbox.KIND_MODEL_WAIT)
    assert mailbox.revoke_owner_control(tmp_path, "task-one", "wait-action")
    assert mailbox.drain_owner_entries(tmp_path, "task-one", kinds={mailbox.KIND_MODEL_WAIT}) == []


@pytest.mark.parametrize("source, metadata, quota_wait, other_wait", [
    pytest.param("promote_chat_to_task", {"work_kind": "owner"}, True, True, id="owner-project"),
    pytest.param("start_task", {"work_kind": "owner", "presence_binding_relation": {"binding_id": "p"}}, True, True,
                 id="private-owner-work-related-to-place"),
    pytest.param("presence_promote", {"presence": {"binding_id": "p"}}, False, True, id="work-for-place"),
    pytest.param("continue", {"presence_binding_authority": {"binding_id": ""}}, False, True,
                 id="narrowed-place-binding"),
])
def test_account_selection_wait_is_absolute_for_direct_turns_and_quota_only_for_place_work(
        tmp_path, source, metadata, quota_wait, other_wait):
    task = {"id": "task-one", "type": "task", "source": source, "project_id": "same-project", "metadata": metadata}
    with model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None,
                                          worker_slot_held=False) as control:
        assert control.waits_allowed is True
        assert model_wait.owner_wait_allowed(control, "quota") is quota_wait
        assert model_wait.owner_wait_allowed(control, "auth") is other_wait
        assert model_wait.owner_wait_allowed(control, "connection_unavailable") is other_wait


@pytest.mark.parametrize("extra", [
    pytest.param({"_presence_turn": True}, id="direct-presence"),
    pytest.param({"admission_author": {"late_report_ref": "late-result-one"}}, id="bounded-program-return"),
])
def test_direct_presence_and_bounded_returns_never_open_account_selection(tmp_path, extra):
    task = {"id": "task-one", "type": "task", "metadata": {"presence": {"binding_id": "p"}}, **extra}
    with model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None,
                                          worker_slot_held=False) as control:
        assert control.waits_allowed is False
        assert model_wait.owner_wait_allowed(control, "quota") is False
        assert model_wait.owner_wait_allowed(control, "auth") is False


@pytest.mark.parametrize("redos, chosen", [
    pytest.param(2, (MODEL, MODEL), id="for the same model"),
    pytest.param(1, (ANOTHER_MODEL, MODEL), id="with another model in between"),
])
def test_a_call_without_a_turn_keeps_its_redos_over_its_waits(live_wait, monkeypatch, redos, chosen):
    """Twice a redo finds the quota spent and the call waits. The answers of other models discarded before a wait stay
    counted after it, for each model alone: the call buys no more of them than without the waits."""
    from ouroboros import config
    from ouroboros.llm_claudexor import ClaudexorModelError

    root, transport, client, controller, _events, _decide = live_wait
    monkeypatch.setattr(config, "get_model_substitution_redos", lambda: redos)
    spent = result(outcome="failed", route={}, problem={
        "code": "credential_pool_exhausted", "message": "Every compatible account is at its limit.", "retryable": False,
        "context": {"source": "codex", "poolCause": "quota"}})
    first, second, third = (substituted({**result()["route"], "credentialProfileId": name, "accountFingerprint": name})
                            for name in ("account-a", "account-b", "account-c"))
    transport.results = [first, spent, second, spent, third, result()]
    transport.dispatch = ["response_received", "not_started"] * 3
    models = iter(chosen)
    monkeypatch.setattr(controller, "wait", lambda _client, _error, values: {**values, "model": next(models)})
    with pytest.raises(ClaudexorModelError) as raised:
        client.chat([{"role": "user", "content": "go"}], MODEL, model_role="light")
    context = raised.value.problem["context"]
    assert (raised.value.code, context["reason"], context["redos"]) == ("model_substituted", "redos_exhausted", redos)
    rows = attempt_rows_in_start_order(root)
    assert [row["state"] for row in rows] == ["settled", "released", "settled", "released", "settled"]
    assert raised.value.ledger_attempt_ids == [row["attempt_id"] for row in rows]
    assert model_wait.WAITED_CALL.get() is None  # nothing of it is left to the next call


@pytest.mark.parametrize("abandoned", [False, True])
def test_a_call_names_each_attempt_once_over_its_waits_and_an_abandoned_one_only_its_own(live_wait, monkeypatch, abandoned):
    """An attempt only its capture names counts too. An abandoned call names only what may still run."""
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched

    _root, _transport, _client, controller, _events, _decide = live_wait
    names, told = iter("abcde"), []

    class Receiver:
        @model_wait.model_waitable
        def chat(self, model, model_role, model_poll_control=None):
            own = next(names)
            if own == "e":
                error = RuntimeError("ended")
                error.receiver_abandoned = abandoned
            else:
                error = ClaudexorModelNotDispatched({"code": "subscription_window_exhausted", "message": "quota"})
                error.physical_attempt_capture = SimpleNamespace(attempt_id=own, state="released")
            if own != "d":
                error.ledger_attempt_ids = [own]
            raise error

    def waited(_receiver, error, values):
        told.append("".join(error.ledger_attempt_ids))
        return values

    monkeypatch.setattr(controller, "wait", waited)
    with pytest.raises(RuntimeError, match="ended") as raised:
        Receiver().chat(MODEL, "light")
    assert told == ["a", "ab", "abc", "abc"]  # the last one is named by its capture beside them
    assert raised.value.ledger_attempt_ids == (["e"] if abandoned else [*"abcde"])


class _WaitReached(Exception):
    pass


@pytest.mark.parametrize("task, code, context, waits", [
    pytest.param({"id": "task-one", "metadata": {"presence": {"binding_id": "p"}}},
                 "auth_required", {}, True, id="place-auth"),
    pytest.param({"id": "task-one", "metadata": {"presence": {"binding_id": "p"}}},
                 "subscription_window_exhausted", {"resetsAt": "2099-01-01T00:00:00Z"}, False, id="place-quota"),
    pytest.param({"id": "task-one", "metadata": {"presence": {"binding_id": "p"}}},
                 "credential_pool_exhausted", {"poolCause": "mixed"}, True, id="place-mixed"),
    pytest.param({"id": "task-one", "metadata": {"presence": {"binding_id": "p"}}},
                 "connection_unavailable", {}, True, id="place-connection"),
    pytest.param({"id": "task-one", "_presence_turn": True, "metadata": {"presence": {"binding_id": "p"}}},
                 "auth_required", {}, False, id="direct-presence-auth"),
])
def test_place_work_waits_only_for_non_quota_refusals(live_wait, monkeypatch, task, code, context, waits):
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, transport, client, controller, _events, _decide = live_wait
    controller.task.update(task)
    transport.results = [result(outcome="failed", problem={
        "code": code, "message": "fixture resource refusal", "context": context,
    })]
    transport.dispatch = ["not_started"]

    def reached(receiver, error, values):
        assert receiver is client and error.code == code and values["model_role"] == "main"
        raise _WaitReached

    monkeypatch.setattr(controller, "wait", reached)
    with pytest.raises(_WaitReached if waits else ClaudexorModelError) as caught:
        client.chat([{"role": "user", "content": "Keep completed work"}], MODEL, model_role="main")
    if not waits:
        assert caught.value.code == code and caught.value.physical_attempt_capture.state == "released"
    assert len(transport.accepted_operations) == 1


@pytest.mark.parametrize("reason, expected", [("auth", True), ("quota", False)])
def test_place_work_without_configured_routes_reaches_owner_wait_only_for_non_quota(
        main_call, monkeypatch, reason, expected):
    from ouroboros import loop, loop_model_call
    from tests.test_model_wait_controls import _loop_tools

    ctx, _gateway, controller, _events, _decide, _observations = main_call
    controller.task["metadata"] = {"presence_binding_authority": {"binding_id": "p"}}
    tools = _loop_tools(ctx, controller)
    tools._ctx._deferred_resource_refusal = SimpleNamespace(
        fact={"reason": reason, "transport_reason": reason},
        ask_owner=lambda _waiter: {}, terminal=lambda **fields: {"reason": reason, **fields})
    monkeypatch.setattr(loop_model_call, "_route_candidates", lambda *_a, **_k: [])
    monkeypatch.setattr(loop, "_reconcile_transport_wait", lambda current, *_a, **_k: current)
    calls = []

    def chain(**kwargs):
        calls.append(kwargs)
        return None, kwargs["active_model"], False, kwargs["context_fit_plan"], "max"

    monkeypatch.setattr(loop, "_run_cross_model_fallback_chain", chain)
    loop_model_call._recover_failed_round(
        ctx, tools, None, None, context_fit_plan=ctx.context_fit_plan,
        active_context_mode="max", emit_progress=lambda *_a, **_kw: None)
    assert bool(calls) is expected


def test_task_retry_retires_old_wait_control_and_keeps_owner_text(tmp_path):
    mailbox.write_owner_message(tmp_path, "owner instruction", "task-one", msg_id="owner-one")
    mailbox.write_owner_message(tmp_path, "request", "task-one", msg_id="wait-action",
                                kind=mailbox.KIND_MODEL_WAIT)
    assert mailbox.reset_attempt_controls_for_retry(tmp_path, "task-one") == 1
    assert mailbox.reset_attempt_controls_for_retry(tmp_path, "task-one") == 0
    assert mailbox.drain_owner_entries(tmp_path, "task-one", kinds={mailbox.KIND_MODEL_WAIT}) == []
    assert mailbox.drain_owner_messages(tmp_path, "task-one") == ["owner instruction"]


def test_parallel_quota_waits_charge_union_to_task_and_own_duration_to_each_slot(tmp_path):
    controller = model_wait.TaskModelWait(task={"id": "task-one"}, drive_root=tmp_path,
                                         event_queue=None, worker_slot_held=False)
    controller.quota_enter("wait-a", "slot-a", now=10.0)
    controller.quota_enter("wait-b", "slot-b", now=15.0)
    controller.quota_enter("wait-a", "slot-a", now=17.0)
    controller.quota_leave("wait-a", "slot-a", now=20.0)
    controller.quota_leave("unknown", "slot-b", now=22.0)
    assert controller.paused_seconds(now=25.0) == 15.0
    assert controller.paused_seconds("slot-a", now=25.0) == 10.0
    assert controller.paused_seconds("slot-b", now=25.0) == 10.0
    controller.quota_leave("wait-b", "slot-b", now=30.0)
    assert controller.paused_seconds(now=100.0) == 20.0
    assert controller.paused_seconds("slot-b", now=100.0) == 15.0


def test_wait_context_is_task_scoped_and_shared_by_copied_threads(tmp_path):
    assert model_wait.current_model_wait() is None
    with model_wait.task_model_wait_scope(task={"id": "task-one"}, drive_root=tmp_path,
                                          event_queue=None, worker_slot_held=False) as controller:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(contextvars.copy_context().run, model_wait.current_model_wait)
            second = pool.submit(contextvars.copy_context().run, model_wait.current_model_wait)
            assert first.result() is second.result() is controller
        assert not controller.closed
    assert controller.closed and model_wait.current_model_wait() is None


def test_reprepare_callback_is_lexical_and_does_not_mutate_supplied_kwargs(tmp_path):
    with model_wait.task_model_wait_scope(task={"id": "task-one"}, drive_root=tmp_path,
                                          event_queue=None, worker_slot_held=False) as controller:
        kwargs = {"messages": [{"role": "user", "content": "old"}]}

        def prepare(values):
            values["messages"][0]["content"] = "new"
            return values

        with controller.register_reprepare("main", prepare):
            assert controller.reprepare("main", kwargs)["messages"][0]["content"] == "new"
            assert kwargs["messages"][0]["content"] == "old"
        assert controller.reprepare("main", kwargs) == kwargs


def test_existing_physical_context_requires_its_reprepare_callback(tmp_path, monkeypatch):
    from ouroboros import usage_accounting

    monkeypatch.setattr(usage_accounting, "current_physical_attempt_context", lambda: object())
    controller = model_wait.TaskModelWait(task={"id": "task-one"}, drive_root=tmp_path,
                                         event_queue=None, worker_slot_held=False)
    with pytest.raises(model_wait.ModelWaitInterrupted) as raised:
        controller.reprepare("main", {"messages": []})
    assert raised.value.control_reason == "model_wait_reprepare_required"


def _decision_clients(root):
    """Real Web/Host ingress sharing one root and the installation's live getter."""
    from contextlib import ExitStack, contextmanager
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros.gateway.host_service import create_host_service_app
    from ouroboros.gateway.task_decision import api_decision_answer
    from tests.test_host_service_api import _seed_token

    @contextmanager
    def clients():
        _seed_token(root, permissions=["inject_chat"])
        web = Starlette(routes=[Route("/api/decisions", api_decision_answer, methods=["POST"])])
        web.state.drive_root = root
        host = create_host_service_app(root)
        with ExitStack() as stack:
            web_client = stack.enter_context(TestClient(web))
            host_client = stack.enter_context(TestClient(host, headers={"x-skill-token": "token"}))
            yield {"web": lambda body: web_client.post("/api/decisions", json=body),
                   "host": lambda body: host_client.post("/chat/decision", json=body)}
    return clients()


@pytest.fixture
def elapsed_quota_wait(live_wait, monkeypatch):
    """Advance catalog time explicitly; an immediate lookup may share one OS tick."""
    _root, _transport, client, controller, _events, _decide = live_wait
    clock = SimpleNamespace(now=controller.started_monotonic)
    monkeypatch.setattr(model_wait.time, "monotonic", lambda: clock.now)
    catalog = client.claudexor_model_catalog

    def elapsed_catalog(*args, **kwargs):
        clock.now += 2.5
        return catalog(*args, **kwargs)

    monkeypatch.setattr(client, "claudexor_model_catalog", elapsed_catalog)
    return live_wait


def _refusal(code="subscription_window_exhausted"):
    return result(outcome="failed", problem={"code": code, "message": "fixture resource refusal",
                                             "context": {"resetsAt": "2099-01-01T00:00:00Z"}})


def _action_for(event, action, **fields):
    return {"request_id": "request-one", "decision_id": f"model_wait:{event['task_id']}:{event['wait_id']}",
            "revision": event["revision"], "action": action, **fields}


def test_quota_wait_rejoins_call_without_replaying_tools_and_keeps_ledger(elapsed_quota_wait):
    root, transport, client, controller, events, _decide = elapsed_quota_wait
    transport.results = [_refusal(), result()]
    transport.dispatch = ["not_started", "response_received"]
    messages = [{"role": "user", "content": "request"}, result()["message"],
                {"role": "tool", "tool_call_id": "a", "content": "already executed"},
                {"role": "tool", "tool_call_id": "b", "content": "already executed too"}]
    answer, usage = client.chat(messages, MODEL, model_role="main")
    assert answer == result()["message"]
    assert transport.uploads[0][0]["messages"] == transport.uploads[1][0]["messages"]
    # The never-started release retains its failure evidence before the answered repeat.
    attempts = ledger(root)
    assert [(row["state"], row["revision"]) for row in attempts] == [("released", 4), ("settled", 3)]
    assert attempts[0]["physical_failure"]["stage"] == "raised_exception"
    assert len(usage["ledger_attempt_ids"]) == 2
    rows = list(events.queue)
    assert rows[0]["state"] == "waiting" and rows[-1]["state"] == "resolved"
    assert all(row["requires_owner_action"] is False for row in rows)
    assert rows[-1]["resolution"] == "resource_available" and rows[-1]["credential_harness"] == "actual-harness"
    assert rows[-1]["revision"] > rows[0]["revision"]
    assert all(row["worker_slot_held"] is True and row["is_progress"] is False for row in rows)
    assert load_task_result(root, "task-one")["model_waits"][rows[0]["wait_id"]]["state"] == "resolved"
    assert controller.paused_seconds() == pytest.approx(2.5)


@pytest.mark.parametrize("advisory", [False, True])
def test_auto_wait_requests_its_model_and_resumes_when_compatible_second_account_recovers(live_wait, monkeypatch, advisory):
    _root, transport, client, _controller, events, _decide = live_wait
    recovered = result()
    recovered["route"].update(credentialProfileId="account-b", accountFingerprint="identity-b")
    transport.results = [_refusal(), recovered]
    transport.dispatch = ["not_started", "response_received"]
    calls = []

    def catalog(source, profile=None, *, requested_model=None):
        calls.append((source, profile, requested_model))
        assert requested_model == "exact-model"
        return {"source": source, "credentialProfileId": "account-b",
                "accountFingerprint": "identity-b", "models": [] if advisory else [{"id": "exact-model"}],
                "admission": {"requestedModel": requested_model, "inventoryAbsence": "advisory" if advisory else "authoritative"}}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    _, usage = client.chat([{"role": "user", "content": "continue exact model"}], MODEL, model_role="main")
    assert calls == [("codex", None, "exact-model")]
    assert list(events.queue)[-1]["resolution"] == "resource_available"
    assert len(transport.uploads) == 2
    assert usage["model_role_route"]["credential_profile_id"] == ""  # Auto stays unpinned.
    assert usage["claudexor"]["route"]["credentialProfileId"] == "account-b"


def test_owner_switch_is_local_to_role_and_persists_only_when_checked(live_wait, monkeypatch):
    root, transport, client, controller, events, decide = live_wait
    transport.results = [_refusal(), result(), result(), result()]
    transport.dispatch = ["not_started", "response_received", "response_received", "response_received"]
    acted = False

    def catalog(*_, **_kw):
        nonlocal acted
        if not acted:
            current = list(events.queue)[-1]
            response = decide(_action_for(current, "switch", model=MODEL, credential_profile_id="account-b",
                                          use_local=False, persist_role=False))
            assert response.status_code == 202 and json.loads(response.body)["saved"] is False
            acted = True
        raise ClaudexorUnavailable("subscription_window_exhausted", "not ready")

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    _, usage = client.chat([{"role": "user", "content": "same model"}], MODEL, model_role="light")
    client.chat([{"role": "user", "content": "next"}], MODEL, model_role="light")
    client.chat([{"role": "user", "content": "main unchanged"}], MODEL, model_role="main")
    assert [entry[0]["account"] for entry in transport.uploads] == [
        {"mode": "auto"}, {"mode": "pin", "profileId": "account-b"},
        {"mode": "pin", "profileId": "account-b"}, {"mode": "auto"}]
    assert usage["model_role_route"]["role"] == "light"
    assert usage["model_role_route"]["credential_profile_id"] == "account-b"
    assert controller.overrides["light"]["model_account_override"] == "account-b"
    assert not (root / "settings.json").exists()


def test_owner_decision_revision_pending_and_replay_fences(live_wait):
    root, _transport, _client, controller, _events, decide = live_wait
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": "main"}
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    event = {**row, "task_id": "task-one"}
    body = _action_for(event, "auto_continue", auto_continue=False)
    first = decide(body)
    assert first.status_code == 202 and json.loads(first.body)["applied"] is False
    replay = decide(body)
    assert replay.status_code == 200 and json.loads(replay.body)["duplicate"] is True
    competing = decide({**body, "request_id": "another-request"})
    assert competing.status_code == 409 and json.loads(competing.body)["reason_code"] == "model_wait_action_pending"
    controller.waits["wait-one"] = dict(row)
    controller.revision = 1
    controller._drain_controls()
    assert controller.waits["wait-one"]["auto_continue"] is False
    applied = decide(body)
    assert applied.status_code == 200 and json.loads(applied.body)["applied"] is True
    stale = decide({**body, "request_id": "new-request"})
    assert stale.status_code == 409 and json.loads(stale.body)["reason_code"] == "stale_model_wait"


def test_wait_projection_refuses_unreadable_existing_task_result(tmp_path, monkeypatch):
    seed_result(tmp_path, "task-one", {"task_id": "task-one", "status": "running"})
    before = result_signature(tmp_path, "task-one")
    unreadable = unreadable_result(monkeypatch, "task-one")
    with pytest.raises(StoreError):
        model_wait.mutate_wait(tmp_path, "task-one", "wait-one", lambda _: {"state": "waiting"})
    unreadable["on"] = False
    assert result_signature(tmp_path, "task-one") == before  # the row is exactly as before


def test_dated_pool_of_unknown_cause_waits_visibly_as_unavailable_never_as_quota(elapsed_quota_wait):
    """#1409 case 1: an engine-dated pool refusal is neither quota nor sign-in. With no later
    route it takes the visible, interruptible live wait under its own reason and heals on the
    SAME call; it never sleeps to the reset and never reads as quota."""
    root, transport, client, controller, events, _decide = elapsed_quota_wait
    transport.results = [_refusal("credential_pool_exhausted"), result()]
    transport.dispatch = ["not_started", "response_received"]
    answer, usage = client.chat([{"role": "user", "content": "hi"}], MODEL, model_role="main")
    assert answer == result()["message"] and len(usage["ledger_attempt_ids"]) == 2
    rows = list(events.queue)
    assert rows[0]["reason"] == rows[-1]["reason"] == "unavailable"
    assert rows[0]["reset_at"] == "2099-01-01T00:00:00Z" and rows[0]["quota_clock"]["active"] is False
    assert rows[-1]["resolution"] == "resource_available" and controller.paused_seconds() == 0
    assert load_task_result(root, "task-one")["model_waits"][rows[0]["wait_id"]]["reason"] == "unavailable"


@pytest.mark.parametrize(("code", "context", "reason"), [
    ("subscription_window_exhausted", {"resetsAt": "2099-01-01T00:00:00Z"}, "quota"),
    ("credential_pool_exhausted", {"poolCause": "quota"}, "quota"),
    ("auth_required", {"resetsAt": "2099-01-01T00:00:00Z"}, "auth"),
    ("credential_pool_exhausted", {"poolCause": "mixed", "resetsAt": None}, "auth_quota"),
    ("credential_pool_exhausted", {"resetsAt": "2099-01-01T00:00:00Z"}, "unavailable"),
], ids=["quota", "pool-quota", "auth", "combined", "unavailable"])
def test_a_live_wait_row_carries_what_its_confirmed_refusal_proved_for_the_card(elapsed_quota_wait, code, context, reason):
    """The card words the wait and offers sign-in from ``access_reason`` (model_wait.js): the engine's own typed refusal,
    with its custody confirmed, proves exactly its admission reason, on every row of the wait through its resolution."""
    _root, transport, client, _controller, events, _decide = elapsed_quota_wait
    transport.results = [result(outcome="failed", problem={"code": code, "message": "fixture resource refusal",
                                                           "context": context}), result()]
    transport.dispatch = ["not_started", "response_received"]
    client.chat([{"role": "user", "content": "hi"}], MODEL, model_role="main")
    rows = list(events.queue)
    assert rows[0]["state"] == "waiting" and rows[-1]["state"] == "resolved"
    assert {row["reason"] for row in rows} == {reason} and {row["access_reason"] for row in rows} == {reason}
    assert "availability_observation" not in rows[0], "an engine route is observed: its card may offer sign-in"


def test_a_wait_without_a_confirmed_refusal_proves_no_access_reason(live_wait):
    """The admission reason still governs the wait, but a refusal whose custody is not confirmed proves nothing the card
    could act on: it says "Waiting for provider access" and offers no sign-in."""
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched

    _root, _transport, client, controller, events, _decide = live_wait
    error = ClaudexorModelNotDispatched({"code": "auth_required", "context": {}}, model_role="main")
    with pytest.raises(model_wait.ModelWaitInterrupted):
        controller.wait(client, error, {"model": MODEL, "model_role": "main", "model_poll_control": lambda: "cancelled"})
    waiting = list(events.queue)[0]
    assert waiting["state"] == "waiting" and (waiting["reason"], waiting["access_reason"]) == ("auth", "")


def test_a_wait_on_the_local_runtime_observes_no_subscription_access(live_wait):
    """A call the local runtime serves has no subscription access to watch, whatever its model text names: its wait
    names no source, watches no catalog and never continues by itself; the same text on the network is the control."""
    _root, _transport, client, controller, events, _decide = live_wait
    for local in (True, False):
        error = RuntimeError("fixture refusal")
        error.task_resource_wait_reason = "quota"  # a primary round's classified refusal
        with pytest.raises(model_wait.ModelWaitInterrupted):
            controller.wait(client, error, {"model": MODEL, "model_role": "main", "use_local": local,
                                            "model_poll_control": lambda: "cancelled"})
        waiting = [row for row in events.queue if row["state"] == "waiting"][-1]
        assert (waiting["source"], waiting["auto_continue"]) == (("", False) if local else ("codex", True)), local
        assert ("availability_observation" in waiting, "access_reason" in waiting) == (local, not local), local


def test_a_callers_own_control_resolves_only_its_wait_and_keeps_shared_task(live_wait):
    """The task did not stop: its shared controller stays open and serves the caller's next call."""
    root, transport, client, controller, events, _decide = live_wait
    transport.results, transport.dispatch = [_refusal(), result()], ["not_started", "response_received"]
    messages = [{"role": "user", "content": "hi"}]
    with pytest.raises(model_wait.ModelWaitInterrupted, match="cancelled"):
        client.chat(messages, MODEL, model_role="main",
                    model_poll_control=lambda: "cancelled" if controller.waits else None)
    assert list(events.queue)[-1]["resolution"] == "cancelled"
    assert not controller.closed and len(transport.accepted_operations) == 1
    assert all(row["state"] == "resolved" for row in load_task_result(root, "task-one")["model_waits"].values())
    assert client.chat(messages, MODEL, model_role="main")[0] == result()["message"]


def test_auth_wait_does_not_pause_execution_clock(live_wait, monkeypatch):
    _root, transport, client, controller, _events, _decide = live_wait
    transport.results = [_refusal("auth_required"), result()]
    transport.dispatch = ["not_started", "response_received"]
    original = client.claudexor_model_catalog

    def catalog(*args, **kwargs):
        assert controller.paused_seconds() == 0
        return original(*args, **kwargs)

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    client.chat([{"role": "user", "content": "hi"}], MODEL, model_role="light")
    assert controller.paused_seconds() == 0


def test_skill_reviewer_sign_in_returns_without_opening_a_wait(live_wait):
    from dataclasses import replace
    from ouroboros import usage_accounting as ua
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, transport, client, controller, events, _decide = live_wait
    transport.results = [_refusal("auth_required"), result()]
    transport.dispatch = ["not_started", "response_received"]
    with ua.usage_scope(replace(ua.current_usage_scope(), review_skill="fixture")):
        with pytest.raises(ClaudexorModelError) as caught:
            client.chat([{"role": "user", "content": "review"}], MODEL, model_role="light")
    assert caught.value.code == "auth_required"
    assert not controller.waits and events.empty() and len(transport.accepted_operations) == 1


@pytest.mark.parametrize("code", ["auth_unavailable", "auth_refresh_failed"])
def test_a_declared_primary_wait_keeps_an_engine_sign_in_refusal(live_wait, code):
    """``model_wait_reason`` types neither engine sign-in code; a declared Wait on the primary (the round's
    ``held_reason``) keeps its classified sign-in on the card, while an undeclared call returns the refusal as it was."""
    from ouroboros.failure_classification import declared_wait_reason
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, transport, client, controller, events, _decide = live_wait
    refusal = result(outcome="failed", problem={"code": code, "message": "fixture sign-in refusal", "context": {}})
    transport.results, transport.dispatch = [refusal, refusal], ["not_started", "not_started"]
    controller.owner_control = lambda: "cancelled" if controller.waits else None  # Stop once a card is open
    for declared in (None, declared_wait_reason):  # the round's own binding (loop_model_call._dispatch_round_model)
        with (controller.register_reprepare("main", lambda values: values, held_reason=declared),
              pytest.raises((ClaudexorModelError, model_wait.ModelWaitInterrupted)) as raised):
            client.chat([{"role": "user", "content": "hi"}], MODEL, model_role="main")
        assert isinstance(raised.value, model_wait.ModelWaitInterrupted) is (declared is not None)
    waits = [row for row in events.queue if row.get("type") == "task_model_wait"]
    assert waits and waits[0]["state"] == "waiting" and waits[0]["reason"] == "auth"
    assert waits[-1]["resolution"] == "cancelled" and len(transport.accepted_operations) == 2


def test_confirmed_quota_pauses_the_clock_but_an_unconfirmed_declared_wait_does_not(elapsed_quota_wait):
    """Scenario pair for the clock's evidence: a typed engine refusal with released custody proves quota
    in ``access_reason`` and pauses execution; the same admission reason on an unconfirmed refusal (the
    declared primary Wait maps the coarse classification while ``access_reason`` stays empty) still waits
    but consumes execution. DESIGN "Subscription waits inside task cards"."""
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched

    _root, transport, client, controller, events, _decide = elapsed_quota_wait
    transport.results = [_refusal(), result()]
    transport.dispatch = ["not_started", "response_received"]
    client.chat([{"role": "user", "content": "confirmed quota heals on the same call"}], MODEL, model_role="main")
    rows = list(events.queue)
    confirmed = [row for row in rows if row["state"] == "waiting"]
    # One wait identity per episode, though the live wait republishes the same wait_id as
    # increasing revisions once its credential harness is identified (TaskModelWait._publish).
    assert {row["wait_id"] for row in confirmed} == {confirmed[0]["wait_id"]}
    revisions = [row["revision"] for row in confirmed]
    assert revisions == sorted(revisions) and len(set(revisions)) == len(revisions)
    assert {row["reason"] for row in confirmed} == {"quota"}
    assert {row["access_reason"] for row in confirmed} == {"quota"}  # every waiting revision carries the proof
    assert all(row["quota_clock"]["active"] is True for row in confirmed), "confirmed quota pauses the clock"
    resolved = [row for row in rows if row["wait_id"] == confirmed[0]["wait_id"] and row["state"] == "resolved"]
    assert len(resolved) == 1 and resolved[0]["resolution"] == "resource_available"
    assert resolved[0]["quota_clock"]["active"] is False
    assert controller.paused_seconds() == pytest.approx(2.5)

    unconfirmed = ClaudexorModelNotDispatched({"code": "quota_exhausted", "message": "untyped status fallback"},
                                              model_role="main")
    unconfirmed.task_resource_wait_reason = "quota"  # the declared wait's mapping of the coarse classification
    with pytest.raises(model_wait.ModelWaitInterrupted):
        controller.wait(client, unconfirmed, {"model": MODEL, "model_role": "main",
                                              "model_poll_control": lambda: "cancelled"})
    confirmed_id = confirmed[0]["wait_id"]
    waiting = [row for row in events.queue
               if row.get("wait_id") != confirmed_id and row["state"] == "waiting"]
    # The second episode is its own wait identity; its reused row keeps the parsed source.
    assert {row["wait_id"] for row in waiting} == {waiting[0]["wait_id"]}
    assert all(row["source"] == confirmed[0]["source"] for row in waiting)
    assert {row["reason"] for row in waiting} == {"quota"} and {row["access_reason"] for row in waiting} == {""}
    assert all(row["quota_clock"]["active"] is False for row in waiting), \
        "admission is unchanged; only confirmed evidence pauses the clock"
    cleanup = [row for row in events.queue if row["wait_id"] == waiting[0]["wait_id"] and row["state"] == "resolved"]
    assert len(cleanup) == 1 and cleanup[0]["resolution"] == "cancelled"
    assert controller.paused_seconds() == pytest.approx(2.5), "the unconfirmed wait added no paused time"


def test_quota_pause_cannot_move_explicit_calendar_deadline(tmp_path):
    task = {"id": "task-one", "metadata": {"deadline_at": "2000-01-01T00:00:00Z"}}
    controller = model_wait.TaskModelWait(task=task, drive_root=tmp_path, event_queue=None, worker_slot_held=False)
    controller.quota_enter("wait-a", "")
    assert controller.control_reason() == "deadline"
    controller.task["metadata"].clear()
    with model_wait.calendar_scope("2000-01-01T00:00:00Z"):
        assert controller.control_reason() == "deadline"
    assert controller.control_reason() is None


def test_prepared_send_binds_new_main_authority_and_restores_outer_context():
    from ouroboros import usage_accounting as accounting

    first = accounting.PhysicalAttemptContext(
        profile="owner_max", rendered_mode="max", measurement_basis="cold_estimate", route_fp="first",
        round_id="round-one", target_total_tokens=None, capacity_total_tokens=None,
        context_target_miss=False, automatic_pass_used=False)
    from dataclasses import replace
    second = replace(first, route_fp="second")
    original_predicate, new_predicate = lambda _: True, lambda _: False
    with accounting.bind_physical_attempt_context(first, original_predicate):
        with model_wait.prepared_call_scope(model_wait.PreparedModelCall({"model": "new"}, second, new_predicate)) as values:
            assert values == {"model": "new"}
            assert accounting.current_physical_attempt_context() is second
            assert accounting.current_physical_attempt_predicate() is new_predicate
        assert accounting.current_physical_attempt_context() is first
        assert accounting.current_physical_attempt_predicate() is original_predicate


def test_same_future_keeps_execution_budget_during_quota_pause(tmp_path, monkeypatch):
    from concurrent.futures import TimeoutError as FutureTimeout

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(model_wait, "time", SimpleNamespace(monotonic=lambda: clock.now))
    with model_wait.task_model_wait_scope(task={"id": "task-one"}, drive_root=tmp_path,
                                          event_queue=None, worker_slot_held=False) as controller:
        controller.quota_enter("wait-a", "")

        class Future:
            timeouts = []

            def result(self, timeout):
                self.timeouts.append(timeout)
                if len(self.timeouts) == 1:
                    clock.now = 20.0
                    raise FutureTimeout()
                return "done"

            def done(self):
                return False

        future = Future()
        assert model_wait.future_result(future, 10.0) == "done"
        assert future.timeouts == [10.0, 10.0]


def test_two_waits_can_receive_same_request_id_without_control_collision(live_wait):
    root, _transport, _client, controller, _events, decide = live_wait
    for index, role in enumerate(("main", "light"), 1):
        row = {"wait_id": f"wait-{index}", "revision": index, "task_attempt": 1, "state": "waiting", "role": role}
        model_wait.mutate_wait(root, "task-one", row["wait_id"], lambda _, row=row: row)
        controller.waits[row["wait_id"]] = dict(row)
        response = decide(_action_for({**row, "task_id": "task-one"}, "auto_continue", auto_continue=False))
        assert response.status_code == 202
    controller.revision = 2
    controller._drain_controls()
    assert all(row["auto_continue"] is False for row in controller.waits.values())
    assert controller.auto_continue == {"main": False, "light": False}


@pytest.mark.parametrize("role", ["main", "light", "reviewer:one"])
def test_update_pending_wait_keeps_application_separate_from_settings(live_wait, monkeypatch, role):
    from ouroboros import config, review_operation, settings_tier_boot as boot

    root, _, _, controller, events, decide = live_wait
    path = root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    seat = {"subagent_id": "one", "recommended_use": "Reviews.", "review_eligible": True,
            "route": {"kind": "api_model", "target_id": MODEL}}
    path.write_text(json.dumps({"OUROBOROS_MODEL": MODEL, "OUROBOROS_MODEL_SAFETY": "fixed/checker",
                                "OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": [seat]})}))
    before = path.read_bytes()
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": role}
    direct = role == "reviewer:one"
    if direct:
        controller = review_operation._OperationWait(task=controller.task, drive_root=root, event_queue=events,
                                                     worker_slot_held=False)
        controller.owner_id = "fixture-review"
        row.update(model_wait_owner_id=controller.owner_id, review_operation={"owner_id": controller.owner_id})
        monkeypatch.setattr(review_operation, "review_operation_controller", lambda *_: controller)
    controller.mutate_row("wait-one", lambda _: row)
    action = _action_for({**row, "task_id": "task-one"}, "switch", model="openai::fixture",
                         credential_profile_id="", use_local=False, persist_role=True)

    def pending(*args, **kwargs):
        if direct:  # A review can apply the published claim while the Settings writer is still running.
            controller._publish(dict(row), applied_request_id=action["request_id"], resolution="model_switched")
        raise boot.ProcessingUpdatePending()

    monkeypatch.setattr(config, "serialize_settings", pending)
    response = decide(action)
    reply = json.loads(response.body)
    assert (response.status_code, reply["reason_code"]) == (409, boot.CODE)
    assert reply["applied"] is direct and reply["saved"] is False
    assert "pending_action" not in reply["wait"] and "Update" in reply["error"]
    assert ("uncheck" in reply["error"]) is (not direct)
    assert not mailbox._mailbox_path(root, "task-one").exists()
    if not direct:
        assert decide({**action, "persist_role": False, "request_id": "temporary",
                       "revision": reply["wait"]["revision"]}).status_code == 202
    assert path.read_bytes() == before


@pytest.mark.parametrize("role", ["main", "reviewer:main"])
def test_main_wait_confirms_settings_before_exposing_switch(live_wait, monkeypatch, role):
    from ouroboros import config
    from ouroboros.gateway import owner_settings

    root, _transport, _client, controller, _events, decide = live_wait
    path = root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    old = {"OUROBOROS_MODEL": MODEL, "OUROBOROS_MODEL_ACCOUNTS": '{"main":"first"}',
           "OUROBOROS_MODEL_PROCESSING_PREFERENCES": '{"main":"ultrafast"}'}
    path.write_text(json.dumps(old))
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": role}
    if role == "reviewer:main":
        from ouroboros import review_operation
        controller = review_operation._OperationWait(task=controller.task, drive_root=root, event_queue=None, worker_slot_held=False)
        controller.owner_id = "fixture-review"
        row.update(model_wait_owner_id=controller.owner_id, review_operation={"owner_id": controller.owner_id})
        monkeypatch.setattr(review_operation, "review_operation_controller", lambda *_: controller)
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    controller.waits["wait-one"] = dict(row)
    action = _action_for({**row, "task_id": "task-one"}, "switch", model=MODEL,
                         credential_profile_id="second", use_local=False, persist_role=True)
    writer = owner_settings._owner_update_settings

    def before_save(*args, **kwargs):
        current = load_task_result(root, "task-one")["model_waits"]["wait-one"]
        assert "pending_action" not in current  # even an eager direct-review controller cannot consume it
        return writer(*args, **kwargs)

    monkeypatch.setattr(owner_settings, "_owner_update_settings", before_save)
    path.write_text("[")
    unreadable = decide(action)
    reply = json.loads(unreadable.body)
    assert (unreadable.status_code, reply["saved"], reply["applied"]) == (503, None, False)
    assert "This attempt did not save your choice" in reply["error"]
    assert "pending_action" not in reply["wait"] and path.read_text() == "["
    path.write_text(json.dumps(old))

    invalid = decide({**action, "model": "openai::fixture"})  # an API model cannot keep a pinned account
    assert invalid.status_code == 400
    assert (invalid_reply := json.loads(invalid.body))["reason_code"] == "invalid_role_update"
    assert (invalid_reply["saved"], invalid_reply["applied"]) == (False, False)
    refused = decide(action)
    assert refused.status_code == 400
    reply = json.loads(refused.body)
    assert (reply["saved"], reply["applied"]) == (False, False) and "uncheck" in reply["error"]
    assert json.loads(path.read_text()) == old
    current = load_task_result(root, "task-one")["model_waits"]["wait-one"]
    assert "pending_action" not in current
    assert not (root / "memory/owner_mailbox/task-one.jsonl").exists()
    assert decide({**action, "persist_role": False}).status_code == 202
    if role == "reviewer:main":
        controller._drain_controls()
        assert controller.waits["wait-one"]["_action"]["credential_profile_id"] == "second"
    assert json.loads(path.read_text()) == old

    # A second wait on the same task with the same request id is another decision. An explicit
    # Standard on Main now permits the persistent pin change and this wait owns its receipt.
    next_row = {**row, "wait_id": "wait-two", "revision": 2}
    model_wait.mutate_wait(root, "task-one", "wait-two", lambda _: next_row)
    controller.waits["wait-two"] = dict(next_row)
    path.write_text(json.dumps({**old, "OUROBOROS_MODEL_PROCESSING_PREFERENCES": '{"main":"standard"}'}))
    monkeypatch.setattr(owner_settings, "_owner_update_settings", writer)
    second = {**action, "decision_id": "model_wait:task-one:wait-two", "revision": 2}

    def before_replace(*_args, **_kwargs):
        raise OSError("fixture Settings replace refused")

    with monkeypatch.context() as fault:
        fault.setattr(owner_settings, "write_text_atomic", before_replace)
        refused = decide(second)
    assert refused.status_code == 503 and json.loads(refused.body)["saved"] is False
    assert "pending_action" not in load_task_result(root, "task-one")["model_waits"]["wait-two"]
    accepted = decide(second)  # a proved pre-replace error releases only this attempt's private marker
    assert accepted.status_code == 202 and json.loads(accepted.body)["saved"]
    assert json.loads(json.loads(path.read_text())["OUROBOROS_MODEL_ACCOUNTS"])["main"] == "second"
    controller._drain_controls()
    assert controller.waits["wait-two"]["_action"]["request_id"] == action["request_id"]


@pytest.mark.parametrize("role,surface", [pytest.param("main", "web", id="main-web"),
                                         pytest.param("reviewer:main", "host", id="reviewer-main-host")])
def test_main_wait_repeat_cannot_resave_after_its_receipt_rolled_back(live_wait, monkeypatch, role, surface):
    import sqlite3
    from ouroboros import config, store, review_operation
    from ouroboros.gateway import owner_settings

    root, _, _, controller, _, decide = live_wait
    path = root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    original = {"OUROBOROS_MODEL": MODEL, "OUROBOROS_MODEL_ACCOUNTS": '{"main":"account-a"}',
                "OUROBOROS_MODEL_PROCESSING_PREFERENCES": '{"main":"standard"}'}
    path.write_text(json.dumps(original))
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": role}
    if role == "reviewer:main":
        controller = review_operation._OperationWait(task=controller.task, drive_root=root, event_queue=None, worker_slot_held=False)
        controller.owner_id = "fixture-review"
        row.update(model_wait_owner_id=controller.owner_id, review_operation={"owner_id": controller.owner_id})
        monkeypatch.setattr(review_operation, "review_operation_controller", lambda *_: controller)
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    controller.waits["wait-one"] = dict(row)
    body = _switch({**row, "task_id": "task-one"})
    mail = mailbox._mailbox_path(root, "task-one")

    put, replaced = store.Txn.put_handoff, []

    def lose_receipt(txn, task_id, kind, op_id, facts):
        put(txn, task_id, kind, op_id, facts)
        if (task_id, kind, op_id) == ("task-one", "model_waits", "wait-one") and facts.get("saved_request_id") == body["request_id"]:
            replaced.append(json.loads(json.loads(path.read_text())["OUROBOROS_MODEL_ACCOUNTS"])["main"])
            raise sqlite3.OperationalError("fixture wait-row receipt rolled back after replacing Settings")

    with monkeypatch.context() as fault:
        fault.setattr(store.Txn, "put_handoff", lose_receipt)
        first = decide(body)  # treat the answer of this physically committed call as lost to the second tab
    assert first.status_code == 503 and json.loads(first.body)["saved"] is True
    assert replaced == ["account-b"] and not mail.exists()
    previous = load_task_result(root, "task-one")["model_waits"]["wait-one"]
    assert "pending_action" not in previous and "saved_request_id" not in previous
    controller._drain_controls()
    assert "_action" not in controller.waits["wait-one"]

    # An independent Settings change now binds Ultrafast elsewhere. The same pin on a fresh wait really is refused.
    path.write_text(json.dumps({**original, "OUROBOROS_MODEL_ACCOUNTS": '{"main":"account-c"}',
                                "OUROBOROS_MODEL_PROCESSING_PREFERENCES": '{"main":"ultrafast"}'}))
    newer = path.read_bytes(), path.stat().st_mtime_ns
    fresh = {**row, "wait_id": "fresh-wait"}
    model_wait.mutate_wait(root, "task-one", "fresh-wait", lambda _: fresh)
    with _decision_clients(root) as clients:
        send = clients[surface]
        fresh_body = _switch({**fresh, "task_id": "task-one"})
        for module, lock, unavailable, expected_error in (
            (config, "_acquire_settings_lock", lambda: None,
             "This attempt could not lock Settings, so it did not save your choice."),
            (owner_settings, "_settings_document_lock", SimpleNamespace(acquire=lambda **_: False),
             "This attempt did not save your choice because another settings write is still in progress."),
        ):
            with monkeypatch.context() as fault:
                fault.setattr(module, lock, unavailable)
                for press in (fresh_body, body):  # no prior writer vs a real replace with a rolled-back receipt
                    blocked = send(press)
                    reply = blocked.json()
                    assert (blocked.status_code, reply["reason_code"], reply["saved"], reply["applied"]) == (
                        503, "model_wait_decision_failed", None, False)
                    assert reply["error"] == expected_error
                    assert "pending_action" not in reply["wait"] and not mail.exists()
        refused = send(fresh_body)
        assert (refused.status_code, refused.json()["reason_code"], refused.json()["saved"]) == (400, "main_binding_invalid", False)
        retry = send(body)
        reply = retry.json()
        assert (retry.status_code, reply["reason_code"], reply["saved"], reply["applied"]) == (
            503, "model_wait_settings_unconfirmed", None, False)
        assert "Models in Settings" in reply["error"] and "pending_action" not in reply["wait"]
        assert not any(key.startswith("_") for key in reply["wait"])
        assert not mail.exists()
        temporary = send({**body, "request_id": "task-only", "persist_role": False})
        assert temporary.status_code == 202 and temporary.json()["saved"] is False
    assert (path.read_bytes(), path.stat().st_mtime_ns) == newer
    controller._drain_controls()
    assert controller.waits["wait-one"]["_action"]["request_id"] == "task-only"


def test_permanent_switch_uses_existing_owner_writer_once(live_wait, monkeypatch):
    from ouroboros import config

    root, _transport, _client, controller, _events, decide = live_wait
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    # This owner decision edits Light; changing the inherited Supervisor uses its dedicated owner door.
    (root / "settings.json").write_text(json.dumps({"OUROBOROS_MODEL_SAFETY": "fixed/checker"}))
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": "light"}
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    controller.waits["wait-one"] = dict(row)
    controller.revision = 1
    body = _action_for({**row, "task_id": "task-one"}, "switch", model=MODEL,
                       credential_profile_id="account-b", use_local=False, persist_role=True)
    response = decide(body)
    assert response.status_code == 202 and json.loads(response.body)["saved"] is True
    settings = json.loads((root / "settings.json").read_text())
    assert settings["OUROBOROS_MODEL_LIGHT"] == MODEL
    assert json.loads(settings["OUROBOROS_MODEL_ACCOUNTS"])["light"] == "account-b"
    stamp = (root / "settings.json").stat().st_mtime_ns
    replay = decide(body)
    assert replay.status_code == 200 and json.loads(replay.body)["saved"] is True
    assert (root / "settings.json").stat().st_mtime_ns == stamp


@pytest.mark.parametrize("surface, role, key", [
    ("web", "main", "OUROBOROS_MODEL"), ("web", "light", "OUROBOROS_MODEL_LIGHT"), ("host", "fallback:0", "OUROBOROS_MODEL_FALLBACKS")])
def test_permanent_switch_to_the_shown_default_authors_the_slot(live_wait, monkeypatch, surface, role, key):
    """Keeping a model is a choice even when it is the default an unsaved slot shows: the card saves
    it, and the next task keeps it after an access change moves the slots nobody chose. An
    unrelated owner write beside it still authors no slot."""
    from ouroboros import config
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document
    from ouroboros.provider_models import ANTHROPIC_DIRECT_DEFAULTS
    from ouroboros.subagent_runtime import apply_task_start_settings

    root, _transport, _client, controller, _events, _decide = live_wait
    path = root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    for name in (*config.SETTINGS_DEFAULTS, "OUROBOROS_MODEL_FALLBACK"):
        monkeypatch.delenv(name, raising=False)
    path.write_text(json.dumps({"OPENROUTER_API_KEY": "-".join(("sk", "or", "present", "key"))}))
    _owner_update_settings(fields_on_saved_document({"OUROBOROS_TOOL_TIMEOUT_SEC": 77}))
    assert key not in json.loads(path.read_text())
    chosen = config.SETTINGS_DEFAULTS[key]
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": role}
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    controller.waits["wait-one"] = dict(row)
    with _decision_clients(root) as clients:
        response = clients[surface](_action_for({**row, "task_id": "task-one"}, "switch", model=chosen,
                                                credential_profile_id="", use_local=False, persist_role=True))
    assert response.status_code == 202 and response.json()["saved"] is True
    document = json.loads(path.read_text())
    assert document[key] == chosen
    del document["OPENROUTER_API_KEY"]
    path.write_text(json.dumps({**document, "ANTHROPIC_API_KEY": "-".join(("sk", "ant", "present", "key"))}))
    started = apply_task_start_settings().settings
    assert started[key] == chosen
    other = "OUROBOROS_MODEL_LIGHT" if key == "OUROBOROS_MODEL" else "OUROBOROS_MODEL"
    assert started[other] == ANTHROPIC_DIRECT_DEFAULTS["light" if key == "OUROBOROS_MODEL" else "main"]


@pytest.mark.parametrize("case", ["withdraw-unsent", "retain-acknowledged", "retry-after-mail-lock",
                                  "retain-letter-on-retry", "retain-while-saving"])
def test_invalid_persistent_choice_and_failed_revalidation_do_not_wedge_action(live_wait, monkeypatch, case):
    from ouroboros import config, model_slots
    from ouroboros.deployment_policy import served_wait
    from ouroboros.gateway import owner_settings
    from ouroboros.outcomes import public_task_result
    from ouroboros.task_custody import task_mail_lock
    from supervisor import message_bus, queue

    root, _transport, _client, controller, _events, decide = live_wait
    path = root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    # This owner decision edits Light; changing the inherited Supervisor uses its dedicated owner door.
    path.write_text(json.dumps({"OUROBOROS_MODEL_SAFETY": "fixed/checker"}))
    before = path.read_bytes()
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": "light"}
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    valid = _action_for({**row, "task_id": "task-one"}, "switch", model=MODEL,
                        credential_profile_id="account-a", use_local=False, persist_role=True)
    assert decide({**valid, "model": "openai::model", "credential_profile_id": "invalid-api-pin"}).status_code == 400
    assert "pending_action" not in load_task_result(root, "task-one")["model_waits"]["wait-one"]
    original = model_slots.apply_model_role_override
    calls, published, pending = [], [], []
    msg_id = f"model_wait:wait-one:{valid['request_id']}"
    mail_path = mailbox._mailbox_path(root, "task-one")
    queue.RUNNING["task-one"]["task"]["chat_id"] = 1
    monkeypatch.setattr(message_bus, "try_get_bridge", lambda: SimpleNamespace(push_log=published.append))

    def changed_setting(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            # Before the Settings write finishes, the second tab can learn the accepted claim from a real 409.
            losing = decide(_action_for({**row, "task_id": "task-one"}, "retry", request_id="second-tab"))
            conflict = json.loads(losing.body)
            assert losing.status_code == 409 and conflict["reason_code"] == "model_wait_action_pending"
            assert conflict["wait"]["revision"] == row["revision"]
            assert conflict["wait"]["pending_action"]["request_id"] == valid["request_id"]
            pending.append(conflict["wait"])
            if case == "retain-while-saving":
                # A second _decide runs before the original leaves the real document lock.
                monkeypatch.setattr(config, "get_settings_document_lock_timeout_sec", lambda: 0)
                competing = decide(valid)
                reply = json.loads(competing.body)
                assert competing.status_code == 503 and "another settings write" in reply["error"]
                assert reply["wait"] == conflict["wait"] and not published
                assert path.read_bytes() == before and not mail_path.exists()
                return original(*args, **kwargs)
            if case == "retain-acknowledged":
                # A concurrent sender's already-drained letter: absence of bytes in the mailbox is not absence of delivery.
                assert mailbox.acknowledge_task_messages(root, "task-one", [msg_id], wake_id="fixture")
            raise ValueError("role changed between preview and atomic save")
        return original(*args, **kwargs)

    def refused_before_save(response, error):
        reply = json.loads(response.body)
        assert response.status_code == 503 and (reply["saved"], reply["applied"]) == (False, False)
        assert reply["reason_code"] == "model_wait_decision_failed" and reply["error"] == error
        assert path.read_bytes() == before
        return reply

    monkeypatch.setattr(model_slots, "apply_model_role_override", changed_setting)
    if case == "retain-while-saving":
        accepted = decide(valid)
        reply = json.loads(accepted.body)
        assert accepted.status_code == 202 and reply["saved"] and not reply["applied"]
        assert reply["wait"]["saved_request_id"] == valid["request_id"] and not published
        assert json.loads(path.read_bytes())["OUROBOROS_MODEL_LIGHT"] == MODEL
        assert [entry["msg_id"] for entry in mailbox.iter_mail_records(mail_path)] == [msg_id]
        return

    busy_mail = case in {"retry-after-mail-lock", "retain-letter-on-retry"}
    if busy_mail:
        with task_mail_lock(root, "task-one", timeout_sec=0) as locked:
            assert locked
            refused = decide(valid)
        assert not mail_path.exists()
    else:
        refused = decide(valid)
    answer = refused_before_save(refused, "role changed between preview and atomic save")
    if case != "withdraw-unsent":
        [accepted_wait] = pending
        assert answer["wait"] == accepted_wait and not published
        if case == "retain-letter-on-retry":
            control = {**accepted_wait["pending_action"], "wait_id": "wait-one", "task_attempt": 1}
            assert mailbox.write_owner_message(root, json.dumps(control), "task-one", msg_id=msg_id,
                                               kind=mailbox.KIND_MODEL_WAIT, once=True)

        def fail_replace(target, _value, **_how):
            assert target == path
            raise OSError("fixture Settings replace refused")

        with monkeypatch.context() as fault:
            fault.setattr(owner_settings, "write_text_atomic", fail_replace)
            answer = refused_before_save(decide(valid), "fixture Settings replace refused")

    result = load_task_result(root, "task-one")
    current = result["model_waits"]["wait-one"]
    if case in {"retain-acknowledged", "retain-letter-on-retry"}:
        assert served_wait(current) == answer["wait"] == accepted_wait and not published
        assert public_task_result(result)["model_waits"]["wait-one"] == accepted_wait
        assert [entry["msg_id"] for entry in mailbox.iter_mail_records(mail_path)] == (
            [msg_id] if case == "retain-letter-on-retry" else [])
        return
    assert current == answer["wait"] and current["revision"] == row["revision"] + 1 and "pending_action" not in current
    [event] = published
    assert (event["type"], event["chat_id"], event["revision"]) == ("task_model_wait", 1, current["revision"])
    assert "pending_action" not in event and "quota_clock" not in event
    late = decide(valid)
    reply = json.loads(late.body)
    assert late.status_code == 409 and reply["reason_code"] == "stale_model_wait"
    assert reply["saved"] is False  # the open wait has no claim for the withdrawn press
    assert not mail_path.exists()
    corrected = decide({**valid, "request_id": "corrected", "revision": current["revision"]})
    assert corrected.status_code == 202
    [letter] = list(mailbox.iter_mail_records(mail_path))
    assert letter["msg_id"] == "model_wait:wait-one:corrected"


@pytest.mark.parametrize("receipt_available, surface, phase", [
    pytest.param(True, None, "open", id="repair-receipt"),
    pytest.param(False, None, "open", id="both-row-writes-refused"),
    pytest.param(False, "web", "during-save", id="wait-ends-during-retry-web"),
    pytest.param(False, "host", "during-save", id="wait-ends-during-retry-host"),
    pytest.param(False, "web", "before-claim", id="wait-ends-before-claim-web"),
    pytest.param(False, "host", "before-claim", id="wait-ends-before-claim-host"),
    pytest.param(False, "web", "ended", id="already-ended-web"),
    pytest.param(False, "host", "ended", id="already-ended-host"),
    pytest.param(False, "web", "unreadable", id="wait-read-failed-web"),
    pytest.param(False, "host", "unreadable", id="wait-read-failed-host"),
    pytest.param(False, "web", "door-refusal", id="settings-door-refusal-web"),
    pytest.param(True, "host", "door-refusal", id="settings-door-keeps-receipt-host"),
    pytest.param(True, "host", "task-not-live", id="ended-task-keeps-receipt-host"),
])
def test_persistent_switch_file_replace_outlives_wait_row_rollback(live_wait, monkeypatch, receipt_available, surface, phase):
    import sqlite3
    from ouroboros import config, store
    from ouroboros.gateway import owner_settings, task_model_wait

    root, _, _, controller, events, decide = live_wait
    path = _light_wait(live_wait, monkeypatch)
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": "light"}
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    controller.waits["wait-one"], controller.revision = dict(row), 1
    body = _switch({**row, "task_id": "task-one"})
    mail = mailbox._mailbox_path(root, "task-one")
    put, rollbacks = store.Txn.put_handoff, []

    def rollback_after_replace(txn, task_id, kind, op_id, facts):
        put(txn, task_id, kind, op_id, facts)
        if ((task_id, kind, op_id) == ("task-one", "model_waits", "wait-one")
                and facts.get("saved_request_id") == body["request_id"]
                and len(rollbacks) < (1 if receipt_available else 2)):
            # A real write transaction rolls its row back; the actual Settings replacement is already visible.
            rollbacks.append(json.loads(json.loads(path.read_bytes())["OUROBOROS_MODEL_ACCOUNTS"])["light"])
            raise sqlite3.OperationalError("fixture wait-row publication failed")

    with monkeypatch.context() as fault:
        fault.setattr(store.Txn, "put_handoff", rollback_after_replace)
        first = decide(body)
    reply = json.loads(first.body)
    assert first.status_code == 503 and (reply["saved"], reply["applied"]) == (True, False)
    assert rollbacks and all(pin == "account-b" for pin in rollbacks) and not mail.exists()
    assert mailbox.acknowledged_task_message_ids(root, "task-one") == set()
    # The second tab cannot switch or change the exact request while earlier custody is unsettled.
    conflict = decide(_action_for({**row, "task_id": "task-one"}, "retry", request_id="second-tab"))
    assert conflict.status_code == 409 and json.loads(conflict.body)["reason_code"] == "model_wait_action_pending"
    waiting = json.loads(conflict.body)["wait"]
    assert waiting["revision"] == 1 and waiting["pending_action"]["request_id"] == body["request_id"]
    assert not any(key.startswith("_") for key in waiting)

    if not receipt_available:
        assert "saved_request_id" not in waiting
        with monkeypatch.context() as fault:
            fault.setattr(config, "_acquire_settings_lock", lambda: None)  # the real writer refuses at its file lock
            blocked = decide(body)
        refused = json.loads(blocked.body)
        assert blocked.status_code == 503 and (refused["saved"], refused["applied"]) == (None, False)
        assert refused["error"] == "This attempt could not lock Settings, so it did not save your choice."
        assert refused["wait"] == waiting and not mail.exists()
        controller._publish(controller.waits["wait-one"])  # a worker's ordinary projection refreshes the revision
        assert not any(key.startswith("_") for key in list(events.queue)[-1])

    # If Settings were changed again, recovering delivery is not another settings save.
    owner_settings._owner_update_settings(owner_settings.fields_on_saved_document({
        "OUROBOROS_MODEL_ACCOUNTS": '{"light":"account-c"}'}))
    newer = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    if surface:
        def end_wait():
            assert controller._publish(controller.waits["wait-one"], resolution="task_ended") is None

        def end_after_waiting(observed):
            assert observed["state"] == "waiting" and observed["pending_action"] == waiting["pending_action"]
            end_wait()

        with _decision_clients(root) as clients:
            with monkeypatch.context() as fault:
                if phase == "during-save":
                    report = task_model_wait._unconfirmed_settings_save

                    def end_before_reread(observed):
                        end_after_waiting(observed)
                        return report(observed)

                    fault.setattr(task_model_wait, "_unconfirmed_settings_save", end_before_reread)
                elif phase == "before-claim":
                    mutate = task_model_wait.mutate_wait

                    def end_after_first_read(*args):
                        observed = mutate(*args)  # let the worker settle after the first read commits
                        if controller.waits["wait-one"]["state"] == "waiting":
                            end_after_waiting(observed)
                        return observed

                    fault.setattr(task_model_wait, "mutate_wait", end_after_first_read)
                elif phase in {"ended", "task-not-live"}:
                    end_wait()
                    if phase == "task-not-live":
                        from supervisor import queue

                        fault.delitem(queue.RUNNING, "task-one")
                elif phase == "unreadable":
                    handoff = store.Txn.handoff

                    def fail_wait_read(txn, task_id, op_id):
                        if (task_id, op_id) == ("task-one", "wait-one"):
                            raise sqlite3.OperationalError("fixture wait row unreadable")
                        return handoff(txn, task_id, op_id)

                    fault.setattr(store.Txn, "handoff", fail_wait_read)
                elif phase == "door-refusal":
                    from ouroboros.gateway import onboarding_host

                    fault.setattr(onboarding_host, "_reset_interrupted_response", lambda *args, **kwargs:
                                  owner_settings.unsaved_error("fixture interrupted Reset", 409,
                                                               reason_code="reset_interrupted"))
                retry = clients[surface](body)
        answer = retry.json()
    else:
        retry = decide(body)
        answer = json.loads(retry.body)
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == newer
    assert json.loads(json.loads(newer[0])["OUROBOROS_MODEL_ACCOUNTS"])["light"] == "account-c"
    assert rollbacks == ["account-b"] * (1 if receipt_available else 2)
    if receipt_available and phase == "open":
        assert waiting["saved_request_id"] == body["request_id"]
        assert retry.status_code == 200 and (answer["duplicate"], answer["saved"], answer["applied"]) == (True, True, False)
        assert decide(body).status_code == 200
        [letter] = list(mailbox.iter_mail_records(mail))
        assert letter["msg_id"] == "model_wait:wait-one:request-one"
        assert json.loads(letter["text"]) == {**waiting["pending_action"], "wait_id": "wait-one", "task_attempt": 1}
    else:
        status, reason = {
            "open": (503, "model_wait_settings_unconfirmed"),
            "during-save": (503, "model_wait_settings_unconfirmed"),
            "before-claim": (409, "stale_model_wait"),
            "ended": (409, "stale_model_wait"),
            "task-not-live": (409, "task_not_live"),
            "unreadable": (503, "model_wait_decision_failed"),
            "door-refusal": (409, "reset_interrupted"),
        }[phase]
        assert (retry.status_code, answer["reason_code"]) == (status, reason)
        assert answer["saved"] is (True if receipt_available else None)
        if phase != "door-refusal":
            assert answer["applied"] is False
        assert not mail.exists() and mailbox.acknowledged_task_message_ids(root, "task-one") == set()
        current = load_task_result(root, "task-one")["model_waits"]["wait-one"]
        assert current.get("saved_request_id") == (body["request_id"] if receipt_available else None)
        if phase in {"during-save", "before-claim", "ended", "task-not-live"}:
            assert (current["state"], current["resolution"]) == ("resolved", "task_ended")
            assert current["revision"] > waiting["revision"] and "pending_action" not in current
            if phase != "task-not-live":
                assert answer["wait"]["state"] == "resolved"
        else:
            assert current["pending_action"] == waiting["pending_action"]


def test_a_first_save_cannot_land_after_the_duplicate_proves_no_save(live_wait, monkeypatch):
    from contextlib import contextmanager
    from ouroboros import config
    from ouroboros.gateway import owner_settings

    root, *_rest, decide = live_wait
    path = _light_wait(live_wait, monkeypatch)
    before = path.read_bytes()
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": "light"}
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    body = _switch({**row, "task_id": "task-one"})
    acquire, second = owner_settings.settings_document_mutation, []

    @contextmanager
    def duplicate_first():
        if not second:
            second.append(None)  # original claimed; the duplicate enters the process mutex first
            with monkeypatch.context() as fault:
                fault.setattr(config, "_acquire_settings_lock", lambda: None)
                second[0] = decide(body)
        with acquire():
            yield

    monkeypatch.setattr(owner_settings, "settings_document_mutation", duplicate_first)
    original = decide(body)
    [duplicate] = second
    refused = json.loads(duplicate.body)
    assert duplicate.status_code == 503 and (refused["saved"], refused["applied"]) == (False, False)
    assert "pending_action" not in refused["wait"] and refused["wait"]["revision"] == 2
    assert original.status_code == 409 and json.loads(original.body)["reason_code"] == "stale_model_wait"
    assert decide(body).status_code == 409 and path.read_bytes() == before
    assert not mailbox._mailbox_path(root, "task-one").exists()


def test_metadata_revision_drift_does_not_discard_accepted_action(live_wait):
    root, _transport, _client, controller, _events, decide = live_wait
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": "main"}
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    controller.waits["wait-one"] = dict(row)
    controller.revision = 1
    assert decide(_action_for({**row, "task_id": "task-one"}, "auto_continue", auto_continue=False)).status_code == 202
    controller.waits["wait-one"]["credential_harness"] = "newly-discovered-harness"
    controller._publish(controller.waits["wait-one"])
    assert controller.waits["wait-one"]["revision"] == 2
    controller._drain_controls()
    stored = load_task_result(root, "task-one")["model_waits"]["wait-one"]
    assert stored["auto_continue"] is False and stored["applied_request_id"] == "request-one"
    assert stored["revision"] == 3 and "pending_action" not in stored


def test_wait_context_copy_does_not_import_parents_physical_capture(tmp_path):
    from ouroboros import usage_accounting as accounting

    request = accounting.AttemptRequest(model=MODEL, provider="claudexor", drive_root=tmp_path,
                                         force_unknown_reservation=True)
    accounting.execute_physical_attempt(request, lambda: {}, extractor=lambda _: ({}, None, False))
    assert accounting.last_physical_attempt_capture() is not None
    with model_wait.task_model_wait_scope(task={"id": "task-one"}, drive_root=tmp_path,
                                          event_queue=None, worker_slot_held=False) as controller:
        def inspect_context():
            return model_wait.current_model_wait(), accounting.last_physical_attempt_capture()

        with ThreadPoolExecutor(max_workers=1) as pool:
            actual, capture = pool.submit(model_wait.copy_wait_context().run, inspect_context).result()
        assert actual is controller and capture is None


def test_generic_client_parameter_flattens_kwargs_and_keeps_string_product(live_wait):
    _root, _transport, client, _controller, _events, _decide = live_wait
    calls = []

    @model_wait.model_waitable(client_parameter="client")
    def child_call(client, *, model_role="vision", **kwargs):
        calls.append((client, model_role, kwargs))
        return "image description", {"ledger_attempt_ids": ["existing-attempt"]}

    product, usage = child_call(client, model=MODEL, prompt="describe", images=[])
    assert product == "image description" and len(calls) == 1
    assert calls[0][0] is client and calls[0][1] == "vision" and calls[0][2]["prompt"] == "describe"
    assert "kwargs" not in calls[0][2]
    assert usage["model_role_route"]["role"] == "vision"


@pytest.mark.parametrize("delta", [{"revision": True}, {"action": []}, {"model": 3}])
def test_malformed_switch_is_refused_before_effects(live_wait, delta):
    root, _transport, _client, _controller, _events, decide = live_wait
    body = {"request_id": "request-one", "decision_id": "model_wait:task-one:wait-one", "revision": 1,
            "action": "switch", "model": MODEL, "credential_profile_id": "", "use_local": False, "persist_role": False}
    response = decide({**body, **delta})
    assert response.status_code == 400 and json.loads(response.body)["ok"] is False
    assert not (root / "settings.json").exists()
    assert not (root / "memory/owner_mailbox/task-one.jsonl").exists()


def test_terminal_and_cancel_pending_tasks_refuse_stale_controls(live_wait, monkeypatch):
    from supervisor import queue as task_queue
    from ouroboros import cancel_intents

    _root, _transport, _client, _controller, _events, decide = live_wait
    body = _action_for({"task_id": "task-one", "wait_id": "wait-one", "revision": 1}, "retry")
    monkeypatch.setattr(cancel_intents, "cancel_pending", lambda *_: True)
    assert json.loads(decide(body).body)["reason_code"] == "cancel_pending"
    task_queue.RUNNING.clear()
    assert json.loads(decide(body).body)["reason_code"] == "task_not_live"


def test_supervisor_reordering_keeps_latest_union_clock_and_never_marks_progress(live_wait):
    from supervisor import task_model_wait as projection
    from supervisor import queue as task_queue

    root, _transport, _client, _controller, _events, _decide = live_wait
    pushed = []
    ctx = SimpleNamespace(RUNNING=task_queue.RUNNING, DRIVE_ROOT=root,
                          bridge=SimpleNamespace(push_log=pushed.append))
    first = {"type": "task_model_wait", "task_id": "task-one", "wait_id": "wait-a", "revision": 1,
             "task_attempt": 1, "state": "waiting", "is_progress": False,
             "requires_owner_action": True,
             "quota_clock": {"revision": 1, "elapsed_sec": 0.0, "active": True, "observed_at": 100.0}}
    last = {**first, "revision": 3, "state": "resolved", "requires_owner_action": False,
            "quota_clock": {"revision": 3, "elapsed_sec": 20.0, "active": False, "observed_at": 120.0}}
    sibling = {**first, "wait_id": "wait-b", "revision": 2}
    for event in (last, first, sibling):
        projection.handle_task_model_wait(event, ctx)
    meta = task_queue.RUNNING["task-one"]
    assert meta["task"]["model_waits"]["wait-a"]["state"] == "resolved"
    assert meta["task"]["model_waits"]["wait-b"]["state"] == "waiting"
    assert meta["task"]["model_waits"]["wait-a"]["requires_owner_action"] is False
    assert meta["task"]["model_waits"]["wait-b"]["requires_owner_action"] is True
    assert projection.quota_waited_seconds(meta, 200.0) == 20.0
    persisted = dialogue_test.progress_rows(root)
    assert "last_progress_at" not in meta and len(pushed) == len(persisted) == 2


def test_history_preserves_typed_wait_map_without_counting_progress_or_human_rows(tmp_path):
    from ouroboros.gateway.history import _assemble_history_response

    stamp = datetime.now(timezone.utc)
    for seconds, wait_id, revision, state in ((0, "wait-a", 1, "waiting"), (1, "wait-b", 2, "waiting"), (2, "wait-a", 3, "resolved")):
        dialogue_store.append(tmp_path, "progress", {
            "type": "task_model_wait", "task_id": "task-one", "chat_id": 1,
            "wait_id": wait_id, "revision": revision, "task_attempt": 1, "state": state,
            "ts": (stamp + timedelta(seconds=seconds)).isoformat(), "is_progress": False,
        })
    write_task_result(tmp_path, "task-one", "completed")
    data = json.loads(_assemble_history_response(tmp_path, 1, 0, 5))
    rows = [row for row in data["messages"] if row.get("system_type") == "task_model_wait"]
    assert len(rows) == 1 and rows[0]["is_progress"] is False
    assert rows[0]["model_waits"]["wait-a"]["revision"] == 3
    assert rows[0]["model_waits"]["wait-b"]["revision"] == 2
    assert rows[0]["task_terminal_status"] == "completed"


@pytest.mark.parametrize("tier", ["economy", "standard"])
def test_a_waiting_row_names_the_processing_tier_its_call_pays(elapsed_quota_wait, tier):
    """The card's model picker names a catalog price only where the continuation pays it (model_wait.js)."""
    _root, transport, client, _controller, events, _decide = elapsed_quota_wait
    transport.results = [result(outcome="failed", problem={
        "code": "credential_pool_exhausted", "retryable": False,
        "message": "No account can serve this model request",
        "context": {"poolCause": "mixed", "resetsAt": None},
    }), result()]
    transport.dispatch = ["not_started", "response_received"]
    client.chat([{"role": "user", "content": "Keep completed work"}], MODEL, model_role="light", processing_preference=tier)
    rows = list(events.queue)
    assert rows[0]["state"] == "waiting" and rows[0]["processing_preference"] == tier


@pytest.mark.parametrize("dispatch", ["not_started", "response_received"])
def test_confirmed_mixed_pool_waits_and_heals_on_the_same_live_call(elapsed_quota_wait, dispatch):
    root, transport, client, controller, events, _decide = elapsed_quota_wait
    transport.results = [result(outcome="failed", problem={
        "code": "credential_pool_exhausted", "retryable": False,
        "message": "No account can serve this model request",
        "context": {"poolCause": "mixed", "resetsAt": None},
    }), result()]
    transport.dispatch = [dispatch, "response_received"]
    messages = [{"role": "user", "content": "Keep completed work"}]
    answer, usage = client.chat(messages, MODEL, model_role="light")
    assert answer == result()["message"]
    assert transport.uploads[0][0]["messages"] == transport.uploads[1][0]["messages"]
    assert len(usage["ledger_attempt_ids"]) == 2
    rows = list(events.queue)
    assert rows[0]["reason"] == rows[-1]["reason"] == "auth_quota"
    assert {row["access_reason"] for row in rows} == {"auth_quota"}  # released or settled custody: the same proof
    assert all(row["requires_owner_action"] is False for row in rows)
    assert rows[0]["credential_profile_id"] == "", "A mixed pool has no single login target"
    assert rows[0]["quota_clock"]["active"] is True
    assert rows[-1]["state"] == "resolved" and rows[-1]["resolution"] == "resource_available"
    assert rows[-1]["quota_clock"]["active"] is False and controller.paused_seconds() == pytest.approx(2.5)
    assert load_task_result(root, "task-one")["model_waits"][rows[0]["wait_id"]]["reason"] == "auth_quota"


@pytest.mark.parametrize("pool_context", [{}, {"poolCause": "unavailable"}, {"poolCauses": ["auth", "quota"]}])
def test_unproved_pool_cause_never_enters_resource_wait(live_wait, pool_context):
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, transport, client, controller, events, _decide = live_wait
    transport.results = [result(outcome="failed", problem={
        "code": "credential_pool_exhausted", "message": "Unavailable", "context": pool_context,
    })]
    transport.dispatch = ["not_started"]
    with pytest.raises(ClaudexorModelError, match="credential_pool_exhausted"):
        client.chat([{"role": "user", "content": "Do not infer quota"}], MODEL, model_role="main")
    assert not controller.waits and events.empty() and len(transport.accepted_operations) == 1


def test_mixed_pool_cannot_bypass_unknown_physical_custody(live_wait):
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, transport, client, controller, events, _decide = live_wait
    transport.results = [result(outcome="unknown", problem={
        "code": "credential_pool_exhausted", "context": {"poolCause": "mixed"},
    })]
    transport.dispatch = ["unknown"]
    with pytest.raises(ClaudexorModelError, match="model_outcome_unknown"):
        client.chat([{"role": "user", "content": "No duplicate generation"}], MODEL, model_role="main")
    assert not controller.waits and events.empty() and len(transport.accepted_operations) == 1


def test_mixed_pool_wait_keeps_calendar_deadline_and_existing_quota_union(live_wait, monkeypatch):
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched

    _root, _transport, client, controller, events, _decide = live_wait
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(model_wait, "time", SimpleNamespace(
        monotonic=lambda: clock.now, time=__import__("time").time, sleep=lambda _seconds: None))
    controller.started_monotonic = 90.0
    controller.quota_enter("other-reviewer", "other-slot", now=90.0)

    def expired_calendar():
        clock.now = 110.0
        controller.task["deadline_at"] = "2000-01-01T00:00:00Z"
        return controller.control_reason()

    error = ClaudexorModelNotDispatched({
        "code": "credential_pool_exhausted", "context": {"poolCause": "mixed"},
    }, model_role="main")
    with pytest.raises(model_wait.ModelWaitInterrupted) as raised:
        controller.wait(client, error, {"model": MODEL, "model_role": "main",
                        "model_poll_control": expired_calendar})
    assert raised.value.control_reason == "deadline"
    controller.quota_leave("other-reviewer", "other-slot", now=110.0)
    assert controller.paused_seconds(now=120.0) == 20.0, "Concurrent pauses count their union, not 30 seconds"
    assert list(events.queue)[-1]["resolution"] == "deadline"


@pytest.mark.parametrize("code", ["auth_required", "subscription_window_exhausted", "credential_pool_exhausted"])
def test_call_can_decline_resource_wait_without_losing_task_binding(live_wait, code):
    from ouroboros.llm_claudexor import ClaudexorModelError

    root, transport, client, controller, events, _decide = live_wait
    failure = _refusal(code)
    if code == "credential_pool_exhausted":
        failure["problem"]["context"]["poolCause"] = "mixed"
    transport.results = [failure, failure, result()]
    transport.dispatch = ["not_started", "not_started", "response_received"]
    controller.overrides["light"] = {"model": MODEL, "use_local": False, "model_account_override": ""}
    messages = [{"role": "user", "content": "Return an unavailable advisory, retaining the owner"}]

    def call(**kwargs):
        return client.chat(messages, MODEL, model_role="light", **kwargs)

    with controller.defer_resource_wait("light") as deferred, pytest.raises(ClaudexorModelError) as caught:
        call(wait_for_resources=False)
    assert not deferred.fact  # an opted-out call cannot become a later round's owner wait
    error = caught.value
    assert error.code == code and error.operation_id == "op-0"
    assert error.physical_attempt_capture.state == "released"
    assert error.model_role_route == {"role": "light", "model": MODEL, "use_local": False,
                                     "credential_profile_id": ""}
    assert not controller.waits and events.empty() and len(transport.accepted_operations) == 1
    assert transport.uploads[0][0]["account"] == {"mode": "auto"}
    assert "wait_for_resources" not in json.dumps(transport.uploads[0][0])
    assert model_wait.current_model_wait() is controller and not controller.closed
    attempts = ledger(root)
    assert [(row["state"], row["revision"]) for row in attempts] == [("released", 4)]
    assert attempts[0]["physical_failure"]["stage"] == "raised_exception"

    answer, usage = call()
    assert answer == result()["message"] and len(transport.accepted_operations) == 3
    assert len(usage["ledger_attempt_ids"]) == 2
    assert any(row["state"] == "waiting" for row in list(events.queue))
    assert controller.overrides["light"]["model_account_override"] == ""


def test_declining_resource_wait_still_honors_owner_control(live_wait, monkeypatch):
    _root, transport, client, controller, events, _decide = live_wait
    monkeypatch.setattr(controller, "control_reason", lambda *, strict_current=False: "finalize_requested")
    with pytest.raises(model_wait.ModelWaitInterrupted) as caught:
        args = ([{"role": "user", "content": "Respect Stop"}], MODEL)
        client.chat(*args, model_role="light", wait_for_resources=False)
    assert caught.value.control_reason == "finalize_requested"
    assert not transport.accepted_operations and not controller.waits and events.empty()


@pytest.mark.parametrize("role,key", [("light", "OUROBOROS_MODEL_LIGHT"),
                                      ("main", "OUROBOROS_MODEL"), ("safety", "OUROBOROS_MODEL_SAFETY")])
def test_owner_keep_checker_role_persists_and_resumes_but_nonowner_cannot(live_wait, monkeypatch, role, key):
    from ouroboros import config

    root, transport, client, controller, events, decide = live_wait
    path = root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    monkeypatch.setattr(config, "DATA_DIR", root)
    config.initialize_runtime_mode_baseline("light")
    path.write_text(json.dumps({"OUROBOROS_RUNTIME_MODE": "light",
                               "OUROBOROS_MODEL": "original/main", "OUROBOROS_MODEL_LIGHT": "" if role == "main" else "original/light",
                               "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}))
    before = path.read_bytes()
    with pytest.raises(PermissionError, match="owner-controlled"):
        config.save_settings({**config.load_settings(), key: MODEL})
    assert path.read_bytes() == before
    transport.results = [_refusal(), result()]
    transport.dispatch = ["not_started", "response_received"]
    acted = False

    def catalog(*_, **_kw):
        nonlocal acted
        if not acted:
            response = decide(_action_for(list(events.queue)[-1], "switch", model=MODEL,
                                          credential_profile_id="account-b", use_local=False, persist_role=True))
            assert response.status_code == 202 and json.loads(response.body)["saved"] is True
            acted = True
        raise ClaudexorUnavailable("subscription_window_exhausted", "not ready")

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    answer, _usage = client.chat([{"role": "user", "content": "resume with owner choice"}], MODEL, model_role=role)
    assert acted and answer == result()["message"]
    assert json.loads(path.read_text())[key] == MODEL
    assert json.loads(json.loads(path.read_text())["OUROBOROS_MODEL_ACCOUNTS"])[role] == "account-b"
    assert controller.overrides[role]["model_account_override"] == "account-b"
    assert len(transport.uploads) == 2
    assert list(events.queue)[-1]["resolution"] == "model_switched"
    assert list(events.queue)[-1]["state"] == "resolved"


def _light_wait(live_wait, monkeypatch):
    """A Light call refused for quota; Light is set to its model in a Settings document a test may edit under it.
    Safety is pinned: a Light save that moved the Safety it inherits would need Safety's own owner door."""
    from ouroboros import config

    root, transport, *_ = live_wait
    path = root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    path.write_text(json.dumps({"OUROBOROS_MODEL_SAFETY": "fixed/checker", "OUROBOROS_MODEL_LIGHT": MODEL}))
    transport.results = [_refusal(), result()]
    transport.dispatch = ["not_started", "response_received"]
    return path


def _switch(event, persist_role=True):
    return _action_for(event, "switch", model=MODEL, credential_profile_id="account-b", use_local=False,
                       persist_role=persist_role)


def _move_light_account(path):
    """An independent Settings edit: Light keeps its model and pins another account."""
    path.write_text(json.dumps({**json.loads(path.read_text()), "OUROBOROS_MODEL_ACCOUNTS": '{"light": "account-c"}'}))


def test_a_choice_accepted_after_the_mail_read_outranks_the_move_its_own_save_made(live_wait, monkeypatch):
    """#5247: the gateway accepts after the loop read its mail and before a passive end closes the wait. That end
    (Light moved by this very save) yields on the claimed row, and the letter applies on the next pass."""
    from ouroboros import route_choice

    _root, transport, client, controller, events, decide = live_wait
    _light_wait(live_wait, monkeypatch)
    watch, seen, checks = route_choice.wait_watch_change, [], []

    def accepted_after_mail_read(waiter, state, **options):
        if not seen:
            response = decide(_switch(list(events.queue)[-1]))
            assert response.status_code == 202 and json.loads(response.body)["saved"] is True
        seen.append(watch(waiter, state, **options))
        assert len(seen) < 4, "a claimed row holds its wait only until the letter"
        return seen[-1]

    monkeypatch.setattr(route_choice, "wait_watch_change", accepted_after_mail_read)
    monkeypatch.setattr(client, "claudexor_model_catalog", lambda *args, **_kw: checks.append(args) or {})
    answer, _usage = client.chat([{"role": "user", "content": "keep the owner's choice"}], MODEL, model_role="light")
    assert answer == result()["message"] and not checks
    assert [reason for reason, _binding in seen] == [route_choice.ROUTE_MOVED_WAKE]
    last = list(events.queue)[-1]
    assert (last["state"], last["resolution"]) == ("resolved", "model_switched")
    assert last["applied_request_id"] == "request-one"
    assert controller.overrides["light"]["model_account_override"] == "account-b"
    assert transport.uploads[1][0]["account"] == {"mode": "pin", "profileId": "account-b"}


def test_a_delivered_choice_decides_this_work_while_an_independent_edit_stays_in_settings(live_wait, monkeypatch):
    """An independent Settings edit (C) and the owner's task-only choice (B), accepted after the mail read, meet on
    one pass: B decides this work and C stays in Settings for later work; neither is credited to the other."""
    from ouroboros import route_choice

    _root, transport, client, controller, events, decide = live_wait
    path = _light_wait(live_wait, monkeypatch)
    watch, seen = route_choice.wait_watch_change, []

    def edited_then_accepted(waiter, state, **options):
        if not seen:
            _move_light_account(path)
            assert decide(_switch(list(events.queue)[-1], persist_role=False)).status_code == 202
        moved = watch(waiter, state, **options)
        seen.append(moved[0])
        assert len(seen) < 4, "a claimed row holds its wait only until the letter"
        return moved

    monkeypatch.setattr(route_choice, "wait_watch_change", edited_then_accepted)
    answer, _usage = client.chat([{"role": "user", "content": "B for this work"}], MODEL, model_role="light")
    assert answer == result()["message"] and seen == [route_choice.ROUTE_MOVED_WAKE]
    last = list(events.queue)[-1]
    assert (last["resolution"], last["applied_request_id"]) == ("model_switched", "request-one")
    assert controller.overrides["light"]["model_account_override"] == "account-b"
    assert transport.uploads[1][0]["account"] == {"mode": "pin", "profileId": "account-b"}
    assert json.loads(path.read_text())["OUROBOROS_MODEL_ACCOUNTS"] == '{"light": "account-c"}'


def test_an_undelivered_choice_holds_its_wait_until_its_exact_repeat_applies_it_once(live_wait, monkeypatch):
    """The letter of an accepted, saved choice fails: the wait does not end on the move that save made. The exact
    repeat writes no second Settings save and delivers the letter; the next pass applies it once."""
    from ouroboros import route_choice

    root, _transport, client, controller, events, decide = live_wait
    path = _light_wait(live_wait, monkeypatch)
    watch, write, seen, replies, sent = route_choice.wait_watch_change, mailbox.write_owner_message, [], [], {}

    def owner_acts(waiter, state, **options):
        if not replies:  # accepted and saved; its letter cannot be written
            sent["body"] = _switch(list(events.queue)[-1])
            monkeypatch.setattr(mailbox, "write_owner_message", lambda *_a, **_k: False)
            replies.append(decide(sent["body"]))
            monkeypatch.setattr(mailbox, "write_owner_message", write)
            sent["settings"] = (path.stat().st_ino, path.stat().st_mtime_ns)
        elif len(replies) == 1:  # held on that move; the card repeats the same request
            held = load_task_result(root, "task-one")["model_waits"][list(events.queue)[-1]["wait_id"]]
            assert held["state"] == "waiting" and held["pending_action"]["request_id"] == "request-one"
            replies.append(decide(sent["body"]))
        moved = watch(waiter, state, **options)
        seen.append(moved[0])
        assert len(seen) < 5, "the delivered repeat ends the hold"
        return moved

    monkeypatch.setattr(route_choice, "wait_watch_change", owner_acts)
    monkeypatch.setattr(client, "claudexor_model_catalog", lambda *_a, **_kw: {})
    answer, _usage = client.chat([{"role": "user", "content": "deliver the owner's choice"}], MODEL, model_role="light")
    failed, repeated = (json.loads(reply.body) for reply in replies)
    assert [reply.status_code for reply in replies] == [503, 200]
    assert (failed["reason_code"], failed["saved"], failed["applied"]) == ("mailbox_write_failed", True, False)
    assert repeated["duplicate"] is True and repeated["saved"] is True
    assert (path.stat().st_ino, path.stat().st_mtime_ns) == sent["settings"], "the repeat saves nothing again"
    assert answer == result()["message"] and seen == [route_choice.ROUTE_MOVED_WAKE, ""]
    last = list(events.queue)[-1]
    assert (last["resolution"], last["applied_request_id"]) == ("model_switched", "request-one")
    assert controller.overrides["light"]["model_account_override"] == "account-b"
    assert len(mailbox.drain_owner_entries(root, "task-one", set(), kinds={mailbox.KIND_MODEL_WAIT})) == 1


@pytest.mark.parametrize("role,model,local,pin,slot_model,independent", [
    pytest.param("safety", "fixture-local (local)", True, "", "fixture-local", False, id="safety-local-label"),
    pytest.param("light", "fixture-local (local)", True, "", "fixture-local (local)", False, id="light-local-flag"),
    pytest.param("light", MODEL + " (local)", False, "account-b", MODEL + " (local)", False, id="light-network-pin"),
    pytest.param("safety", "test-provider/wait-model (local)", True, "", "test-provider/wait-model", True,
                 id="independent-settings-edit"),
])
def test_undelivered_switch_compares_its_saved_slot_without_rewriting_the_request(
        live_wait, monkeypatch, role, model, local, pin, slot_model, independent):
    from ouroboros import config, route_choice
    from ouroboros.gateway.safety_settings import _api_owner_safety_model_sync
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_ROLE_SETTINGS

    root, _transport, client, controller, events, decide = live_wait
    path = root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    key = MODEL_ROLE_SETTINGS[role]
    # The independent edit selects an OpenRouter-shaped id on a synthetic endpoint; wait() never sends to it.
    network_fixture = {"OPENROUTER_API_KEY": "test-only-key"} if independent else {}
    if independent:
        monkeypatch.setattr("ouroboros.openrouter_attribution.OPENROUTER_BASE_URL", "https://wait-fixture.invalid/api/v1")
    path.write_text(json.dumps({"OUROBOROS_MODEL_SAFETY": MODEL, "OUROBOROS_MODEL_LIGHT": MODEL,
                                "USE_LOCAL_LIGHT": False, MODEL_ACCOUNTS_KEY: '{"light":"account-a","safety":"account-a"}',
                                **network_fixture}))
    watch, moves, sent = route_choice.wait_watch_change, [], {}

    def interleave(waiter, state, **options):
        if not moves:  # the card's save lands after the controller read mail; the letter does not
            sent["body"] = _action_for(list(events.queue)[-1], "switch", model=model, use_local=local,
                                       credential_profile_id=pin, persist_role=True)
            with monkeypatch.context() as failure:
                failure.setattr(mailbox, "write_owner_message", lambda *_a, **_kw: False)
                response = decide(sent["body"])
            failed = json.loads(response.body)
            assert (response.status_code, failed["reason_code"], failed["saved"], failed["applied"]) == (
                503, "mailbox_write_failed", True, False)
            saved = json.loads(path.read_bytes())
            assert saved[key] == model and json.loads(saved[MODEL_ACCOUNTS_KEY]).get(role, "") == pin
            if role == "light":
                assert saved["USE_LOCAL_LIGHT"] is local
            sent["file"] = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
        elif len(moves) == 2:  # let the controller reobserve on its own before the test sends anything else
            held = load_task_result(root, "task-one")["model_waits"][list(events.queue)[-1]["wait_id"]]
            action = {field: value for field, value in sent["body"].items() if field != "decision_id"}
            assert held["state"] == "waiting" and held["saved_request_id"] == action["request_id"]
            assert held["pending_action"] == action and "applied_request_id" not in held
            assert not mailbox.drain_owner_entries(root, "task-one", set(), kinds={mailbox.KIND_MODEL_WAIT})
            if independent:  # same observed model name, different lane
                request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(drive_root=root)),
                                          headers={"X-Ouroboros-Surface": "app"})
                project = config.apply_settings_to_env
                with monkeypatch.context() as isolate:
                    # Isolate only the process environment; the live route view projects into its own mapping.
                    isolate.setattr(config, "apply_settings_to_env", lambda settings, *, environ=None:
                                    project(settings, environ={} if environ is None else environ))
                    response = _api_owner_safety_model_sync(request, {"settings": {key: slot_model}})
                assert response.status_code == 200 and json.loads(response.body)["ok"] is True
            else:
                response = decide(sent["body"])
                repeated = json.loads(response.body)
                assert response.status_code == 200 and (repeated["duplicate"], repeated["saved"], repeated["applied"]) == (
                    True, True, False)
                assert repeated["request_id"] == action["request_id"]
        moves.append(watch(waiter, state, **options))
        assert len(moves) <= 3, "the exact letter or the independent Settings edit must end the wait"
        return moves[-1]

    monkeypatch.setattr(route_choice, "wait_watch_change", interleave)
    monkeypatch.setattr(client, "claudexor_model_catalog", lambda *_a, **_kw: {})
    values = {"model": MODEL, "model_role": role, "use_local": False, "model_account_override": "account-a"}
    resumed = controller.wait(client, ClaudexorUnavailable("subscription_window_exhausted", "fixture quota"), values)
    assert moves[:2] == [(route_choice.ROUTE_MOVED_WAKE, (slot_model, local, pin)), ("", None)]
    [last] = [row for row in list(events.queue) if row["state"] == "resolved"]
    request_id = sent["body"]["request_id"]
    letters = mailbox.drain_owner_entries(root, "task-one", set(), kinds={mailbox.KIND_MODEL_WAIT})
    if independent:
        assert moves[2:] == [(route_choice.ROUTE_MOVED_WAKE, (slot_model, False, ""))]
        assert last["resolution"] == route_choice.ROUTE_MOVED_WAKE and "applied_request_id" not in last
        assert not controller.overrides and not letters
        assert resumed == {**values, "model": slot_model, "model_account_override": ""}
        assert json.loads(path.read_bytes())[key] == slot_model
        late = decide(sent["body"])
        assert late.status_code == 409 and json.loads(late.body)["saved"] is True
    else:
        switched = {"model": model, "use_local": local, "model_account_override": pin}
        assert (last["resolution"], last["applied_request_id"]) == ("model_switched", request_id)
        assert controller.overrides[role] == switched and resumed == {**values, **switched}
        assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == sent["file"]
        [letter] = letters
        assert letter["msg_id"] == f"model_wait:{last['wait_id']}:{request_id}"
        assert json.loads(letter["text"]) == {
            **{field: value for field, value in sent["body"].items() if field != "decision_id"},
            "wait_id": last["wait_id"], "task_attempt": last["task_attempt"],
        }


def test_restored_access_yields_to_a_choice_accepted_while_it_was_checked(live_wait, monkeypatch):
    """The check that finds access back runs as the owner's task-only choice is accepted: the choice decides."""
    _root, transport, client, controller, events, decide = live_wait
    _light_wait(live_wait, monkeypatch)
    checks = []

    def catalog(source, profile=None, *, requested_model=None, **_kw):
        if not checks:
            assert decide(_switch(list(events.queue)[-1], persist_role=False)).status_code == 202
        checks.append(profile)
        assert len(checks) < 3, "a claimed row holds its wait only until the letter"
        return {"source": source, "credentialProfileId": "account-a", "models": [{"id": requested_model}]}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    answer, _usage = client.chat([{"role": "user", "content": "switch as access returns"}], MODEL, model_role="light")
    assert answer == result()["message"] and checks == [None]
    last = list(events.queue)[-1]
    assert (last["resolution"], last["applied_request_id"]) == ("model_switched", "request-one")
    assert controller.overrides["light"]["model_account_override"] == "account-b"
    assert transport.uploads[1][0]["account"] == {"mode": "pin", "profileId": "account-b"}


def _following_main(live_wait, monkeypatch):
    from ouroboros import route_choice

    root, _, _, controller, *_ = live_wait
    path = _light_wait(live_wait, monkeypatch)
    path.write_text(json.dumps({**json.loads(path.read_text()), "OUROBOROS_MODEL": MODEL}))
    controller.tool_context = SimpleNamespace(route_choice=route_choice.following("main"), active_model=MODEL,
                                              active_use_local=False, task_id="task-one", drive_root=root)
    return path


def test_a_round_route_move_yields_to_a_choice_accepted_just_after_the_mail_read(live_wait, monkeypatch):
    root, _transport, client, controller, events, decide = live_wait
    path = _following_main(live_wait, monkeypatch)
    drain, accepted = controller._drain_controls, []

    def drained_then_accepted():
        drain()
        if not accepted:
            path.write_text(json.dumps({**json.loads(path.read_text()), "OUROBOROS_MODEL": "openai::other"}))
            accepted.append(decide(_switch(list(events.queue)[-1], persist_role=False)).status_code)

    monkeypatch.setattr(controller, "_drain_controls", drained_then_accepted)
    with controller.register_reprepare("main", lambda values: values, owner_model_wake=True):
        resumed = controller.wait(client, RuntimeError("resource unavailable"), {"model": MODEL, "model_role": "main"})
    assert accepted == [202]
    assert resumed == {"model": MODEL, "model_role": "main", "use_local": False, "model_account_override": "account-b"}
    last = list(events.queue)[-1]
    assert (last["resolution"], last["applied_request_id"]) == ("model_switched", "request-one")
    assert load_task_result(root, "task-one")["model_waits"][last["wait_id"]]["state"] == "resolved"


@pytest.mark.parametrize("control", ["finalize_requested", "owner_pause", "deadline"])
def test_hard_control_ends_a_wait_held_by_an_undelivered_choice(live_wait, monkeypatch, control):
    """A claimed row holds passive ends only; it cannot outlive the work's controls or deadline."""
    from ouroboros import route_choice

    _root, transport, client, controller, events, decide = live_wait
    path = _light_wait(live_wait, monkeypatch)
    watch, write, sent = route_choice.wait_watch_change, mailbox.write_owner_message, []

    def edited_while_undelivered(waiter, state, **options):
        assert not sent, "Stop ends the held wait on the next pass"
        _move_light_account(path)
        sent.append(_switch(list(events.queue)[-1], persist_role=False))
        monkeypatch.setattr(mailbox, "write_owner_message", lambda *_a, **_k: False)
        sent.append(decide(sent[0]))
        monkeypatch.setattr(mailbox, "write_owner_message", write)
        if control == "deadline":
            controller.task["deadline_at"] = "2000-01-01T00:00:00Z"
        elif control == "owner_pause":
            monkeypatch.setattr(controller, "pre_dispatch_pause", lambda: control)
        else:
            monkeypatch.setattr(controller, "control_reason", lambda **_kw: control)
        moved = watch(waiter, state, **options)
        assert moved[0] == route_choice.ROUTE_MOVED_WAKE
        return moved

    monkeypatch.setattr(route_choice, "wait_watch_change", edited_while_undelivered)
    with pytest.raises(model_wait.ModelWaitInterrupted) as stopped:
        client.chat([{"role": "user", "content": "Stop outranks a held wait"}], MODEL, model_role="light")
    body, failed = sent
    assert stopped.value.control_reason == control and failed.status_code == 503
    last = list(events.queue)[-1]
    assert (last["state"], last["resolution"]) == ("resolved", control)
    assert "applied_request_id" not in last
    late = decide(body)
    assert late.status_code == 409 and json.loads(late.body)["reason_code"] == "stale_model_wait"
    assert "light" not in controller.overrides and len(transport.uploads) == 1


def test_a_passive_end_that_closes_first_refuses_a_later_choice_before_any_settings_write(live_wait, monkeypatch):
    """The other order of that race: the close lands first and fences the claim; Settings keep the independent edit."""
    from ouroboros import route_choice

    _root, transport, client, controller, events, decide = live_wait
    path = _light_wait(live_wait, monkeypatch)
    watch, publish, late = route_choice.wait_watch_change, controller._publish, []

    def edited(waiter, state, **options):
        if not late:
            _move_light_account(path)
        return watch(waiter, state, **options)

    def closed_then_claimed(row, **options):
        if options.get("passive_claim") is None:
            return publish(row, **options)
        body, before = _switch(list(events.queue)[-1]), path.read_bytes()
        refused = publish(row, **options)
        response = decide(body)
        late.append((options["resolution"], refused is None, response.status_code,
                     json.loads(response.body), path.read_bytes() == before))
        return refused

    monkeypatch.setattr(route_choice, "wait_watch_change", edited)
    monkeypatch.setattr(controller, "_publish", closed_then_claimed)
    answer, _usage = client.chat([{"role": "user", "content": "follow the edit"}], MODEL, model_role="light")
    [(resolution, closed, status, reply, unchanged)] = late
    assert (resolution, closed, status, unchanged) == (route_choice.ROUTE_MOVED_WAKE, True, 409, True)
    # A resolved wait without save evidence cannot distinguish a first press from
    # a repeated save whose receipt was lost, even though this POST wrote nothing.
    assert (reply["reason_code"], reply["saved"], reply["applied"]) == ("stale_model_wait", None, False)
    assert answer == result()["message"] and "light" not in controller.overrides
    assert transport.uploads[1][0]["account"] == {"mode": "pin", "profileId": "account-c"}
    assert list(events.queue)[-1]["resolution"] == route_choice.ROUTE_MOVED_WAKE


@pytest.mark.parametrize("delivery", ["absent", "torn", "framed-torn", "whole"])
def test_an_independent_account_move_only_retires_a_provably_undelivered_choice(live_wait, monkeypatch, delivery):
    from ouroboros import route_choice

    root, transport, client, controller, events, decide = live_wait
    path = _light_wait(live_wait, monkeypatch)
    watch, append, state = route_choice.wait_watch_change, mailbox.append_jsonl, {}
    seen = []
    mail = mailbox._mailbox_path(root, "task-one")
    prior = b'{"msg_id":"unfinished-ordinary"'

    def write_refusal(mail, entry, **options):
        if delivery == "whole":
            assert append(mail, entry, **options)  # a complete letter, despite the write reporting failure
        elif delivery == "torn":
            mail.parent.mkdir(parents=True, exist_ok=True)
            mail.write_bytes(b'{"msg_id":')  # a retry can append a new record without losing these bytes
        return False

    def interleave(waiter, baseline, **options):
        if not state:
            if delivery == "framed-torn":
                mail.parent.mkdir(parents=True, exist_ok=True)
                mail.write_bytes(prior)
                assert mailbox.write_owner_message(root, "An independent letter", "task-one", msg_id="next-owner")
            state["post"] = _switch(list(events.queue)[-1])
            with monkeypatch.context() as failure:
                failure.setattr(mailbox, "append_jsonl", write_refusal)
                response = decide(state["post"])
            assert response.status_code == 503 and json.loads(response.body)["saved"] is True
            assert json.loads(response.body)["applied"] is False
            _move_light_account(path)
        elif delivery == "torn" and len(seen) == 2:
            held = load_task_result(root, "task-one")["model_waits"][list(events.queue)[-1]["wait_id"]]
            assert held["state"] == "waiting" and "applied_request_id" not in held
            assert decide(state["post"]).status_code == 200
        seen.append(1)
        assert len(seen) <= 3, "a readable failure must not leave the independent Settings move stuck"
        return watch(waiter, baseline, **options)

    monkeypatch.setattr(route_choice, "wait_watch_change", interleave)
    answer, _usage = client.chat([{"role": "user", "content": "continue on the justified route"}], MODEL, model_role="light")
    assert answer == result()["message"] and len(transport.uploads) == 2
    [last] = [event for event in list(events.queue) if event.get("state") == "resolved"]
    assert json.loads(json.loads(path.read_text())["OUROBOROS_MODEL_ACCOUNTS"])["light"] == "account-c"
    if delivery in {"absent", "framed-torn"}:
        assert last["resolution"] == route_choice.ROUTE_MOVED_WAKE and "applied_request_id" not in last
        assert "light" not in controller.overrides and transport.uploads[1][0]["account"]["profileId"] == "account-c"
        if delivery == "framed-torn":
            assert mail.read_bytes().startswith(prior + b"\n")
            history = {}
            [letter] = mailbox.drain_owner_entries(root, "task-one", _read_status=history)
            assert letter["msg_id"] == "next-owner" and history["complete"] is False
        late = decide(state["post"])
        assert late.status_code == 409 and json.loads(late.body)["saved"] is True
    else:
        assert (last["resolution"], last["applied_request_id"]) == ("model_switched", "request-one")
        assert controller.overrides["light"]["model_account_override"] == "account-b"
        assert transport.uploads[1][0]["account"]["profileId"] == "account-b"


def test_owner_model_mail_still_ends_a_wait_held_by_its_own_settings_save(live_wait, monkeypatch):
    from ouroboros import route_choice
    from ouroboros.task_store import patch_document

    root, _transport, client, controller, events, decide = live_wait
    _following_main(live_wait, monkeypatch)
    watch, scans = route_choice.wait_watch_change, []

    def interleave(waiter, state, **options):
        if not scans:
            with monkeypatch.context() as failure:
                failure.setattr(mailbox, "write_owner_message", lambda *_a, **_k: False)
                response = decide({**_switch(list(events.queue)[-1]), "model": "openai::saved", "credential_profile_id": ""})
            assert response.status_code == 503 and json.loads(response.body)["saved"] is True
        else:
            patch_document(root, "task-one", lambda doc: {**doc, "owner_model": {"request_id": "new-owner-act"}})
            assert mailbox.write_owner_message(root, "owner_model", "task-one", msg_id="owner_model:new-owner-act",
                                               kind=mailbox.KIND_OWNER_MODEL)
        moved = watch(waiter, state, **options)
        scans.append(moved[0])
        assert len(scans) <= 2
        return moved

    monkeypatch.setattr(route_choice, "wait_watch_change", interleave)
    with controller.register_reprepare("main", lambda values: values, owner_model_wake=True):
        with pytest.raises(model_wait.ModelWaitInterrupted) as stopped:
            controller.wait(client, RuntimeError("resource unavailable"), {"model": MODEL, "model_role": "main"})
    last = list(events.queue)[-1]
    assert stopped.value.control_reason == last["resolution"] == "owner_model"
    assert "applied_request_id" not in last and not controller.overrides


def test_repair_of_a_newly_saved_fallback_key_is_independent_of_the_failed_letter(live_wait, monkeypatch):
    from ouroboros import route_choice
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document
    from ouroboros.llm_claudexor import ClaudexorModelError

    root, transport, client, controller, events, decide = live_wait
    _following_main(live_wait, monkeypatch)
    _owner_update_settings(fields_on_saved_document({"OUROBOROS_MODEL_FALLBACKS": "claudexor::codex=old-fallback",
                                                     "USE_LOCAL_FALLBACK": False,
                                                     "OPENAI_API_KEY": "fixture-key-before"}))
    role, replacement = "fallback:0", "openai::replacement"
    watch, observed = route_choice.wait_watch_change, []
    monkeypatch.setattr(client, "claudexor_model_catalog", lambda *_a, **_k: {})

    def interleave(waiter, baseline, **options):
        if not observed:
            before = route_choice.api_connection_watch_state(replacement, False)
            assert before and before[0] and before[1] is True
            with monkeypatch.context() as fault:
                fault.setattr(mailbox, "append_jsonl", lambda *_a, **_kw: False)
                accepted = decide({**_switch(list(events.queue)[-1]), "model": replacement, "credential_profile_id": ""})
            assert accepted.status_code == 503 and json.loads(accepted.body)["saved"] is True
            _owner_update_settings(fields_on_saved_document({"OPENAI_API_KEY": "fixture-key-after"}))
            after = route_choice.api_connection_watch_state(replacement, False)
            assert after and after[0] and after[0] != before[0] and after[1] is True
        change = watch(waiter, baseline, **options)
        observed.append(change)
        assert len(observed) <= 2, "an ignored fallback binding cannot mask the new key's revision"
        return change

    monkeypatch.setattr(route_choice, "wait_watch_change", interleave)
    refusal = ClaudexorModelError({"code": "subscription_window_exhausted", "message": "Fixture limit"})
    with controller.register_reprepare(role, lambda values: values, owner_model_wake=True):
        with pytest.raises(model_wait.ModelWaitInterrupted) as woke:
            controller.wait(client, refusal, {"model": MODEL, "model_role": role},
                            after_fallback_walk=True)
    assert woke.value.control_reason == route_choice.ROUTE_MOVED_WAKE and len(observed) == 2
    assert not controller.overrides and not transport.uploads
    [last] = [event for event in list(events.queue) if event.get("state") == "resolved"]
    canonical = load_task_result(root, "task-one")["model_waits"][last["wait_id"]]
    assert canonical["saved_request_id"] == "request-one" and "applied_request_id" not in canonical


def test_two_pending_retries_cannot_save_a_helper_choice_twice_over_a_new_setting(live_wait, monkeypatch):
    from contextlib import contextmanager
    from threading import Event, get_ident
    from ouroboros.gateway import owner_settings

    root, _, _, _, _, decide = live_wait
    path = _light_wait(live_wait, monkeypatch)
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": "light"}
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    body = _switch({**row, "task_id": "task-one"})
    main_thread, acquire = get_ident(), owner_settings.settings_document_mutation
    arrived, resume = Event(), Event()

    @contextmanager
    def delayed_duplicate():
        if get_ident() != main_thread:
            arrived.set()  # the first caller owns a row claim; neither caller saved yet
            assert resume.wait(10)
        with acquire():
            yield

    monkeypatch.setattr(owner_settings, "settings_document_mutation", delayed_duplicate)
    with ThreadPoolExecutor(max_workers=1) as pool:
        other = pool.submit(decide, body)
        try:
            assert arrived.wait(10)
            duplicate = decide(body)
            assert duplicate.status_code == 200 and json.loads(duplicate.body)["saved"] is True
            owner_settings._owner_update_settings(owner_settings.fields_on_saved_document({
                "OUROBOROS_MODEL_ACCOUNTS": '{"light":"account-c"}'}))
            newer_document = path.read_bytes()
            stamp = path.stat().st_ino, path.stat().st_mtime_ns
        finally:
            resume.set()
        original = other.result(timeout=10)
    assert original.status_code == 202 and json.loads(original.body)["saved"] is True
    assert path.read_bytes() == newer_document and (path.stat().st_ino, path.stat().st_mtime_ns) == stamp
    assert json.loads(json.loads(newer_document)["OUROBOROS_MODEL_ACCOUNTS"])["light"] == "account-c"
    letters = list(mailbox.iter_mail_records(mailbox._mailbox_path(root, "task-one")))
    assert [entry["msg_id"] for entry in letters] == ["model_wait:wait-one:request-one"]


@pytest.mark.parametrize("wake", ["connection_updated", "resource_available"])
def test_independent_access_can_wake_a_wait_when_its_own_saved_route_cannot(live_wait, monkeypatch, wake):
    from ouroboros import route_choice
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document
    from ouroboros.llm_attempt import ConnectionUnavailable

    _, _, client, controller, events, decide = live_wait
    path = _light_wait(live_wait, monkeypatch)
    key_wake = wake == "connection_updated"
    original = "openai::original" if key_wake else MODEL
    values = {"model": original, "model_role": "light", "model_account_override": "" if key_wake else "account-a"}
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    path.write_text(json.dumps({**json.loads(path.read_text()), "OUROBOROS_MODEL_LIGHT": original}))
    observed, watch = [], route_choice.wait_watch_change

    def interleave(waiter, state, **options):
        if not observed:
            with monkeypatch.context() as failure:
                failure.setattr(mailbox, "write_owner_message", lambda *_a, **_kw: False)
                assert decide(_switch(list(events.queue)[-1])).status_code == 503
            if key_wake:
                _owner_update_settings(fields_on_saved_document({"OPENAI_API_KEY": "fixture-key"}))
        wakeup = watch(waiter, state, **options)
        observed.append(wakeup[0])
        assert len(observed) <= 2
        return wakeup

    monkeypatch.setattr(route_choice, "wait_watch_change", interleave)
    error = ConnectionUnavailable("openai", "disabled") if key_wake else RuntimeError("no access")
    assert controller.wait(client, error, values) == values
    last = list(events.queue)[-1]
    assert last["resolution"] == wake and "applied_request_id" not in last and not controller.overrides


@pytest.mark.parametrize("reassigned", [{"task_attempt": 2}, {"model_wait_owner_id": "another-controller"}])
def test_a_save_cannot_land_after_its_claims_wait_changes_owner(live_wait, monkeypatch, reassigned):
    from ouroboros.gateway import owner_settings

    root, _, _, _, _, decide = live_wait
    path = _light_wait(live_wait, monkeypatch)
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": "light"}
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    before, writer = path.read_bytes(), owner_settings._owner_update_settings

    def after_claim(*args, **kwargs):
        model_wait.mutate_wait(root, "task-one", "wait-one", lambda current: {**current, **reassigned})
        return writer(*args, **kwargs)

    monkeypatch.setattr(owner_settings, "_owner_update_settings", after_claim)
    refused = decide(_switch({**row, "task_id": "task-one"}))
    assert refused.status_code == 409 and json.loads(refused.body)["reason_code"] == "stale_model_wait"
    assert path.read_bytes() == before and not mailbox._mailbox_path(root, "task-one").exists()
