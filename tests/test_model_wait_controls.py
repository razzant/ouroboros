"""Live model waits retain their owner, accepted controls and terminal rails."""

import asyncio
from copy import deepcopy
import json
import os
import pathlib
import queue
from types import SimpleNamespace

import pytest

from tests._native_model_testing import _loop_tools as _loop_tools

from ouroboros import cancel_intents, loop, model_wait, owner_mailbox, usage_accounting as ua
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.settings_integrity import task_settings_snapshot
from ouroboros.task_results import STATUS_RUNNING, load_task_result, write_task_result
from tests.test_llm_claudexor import MODEL, result, setup as gateway_fixture
from tests.test_model_wait import live_wait as wait_fixture
from tests.test_subscription_main_wait import main_call as main_fixture
from tests._usage_store_testing import ledger_rows
from tests._shared import saved_settings

setup = gateway_fixture
live_wait = wait_fixture
main_call = main_fixture


def _accepted_switch(live_wait):
    root, _gateway, _client, owner, _events, decide = live_wait
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": "light"}
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    owner.waits["wait-one"] = dict(row)
    body = {"request_id": "switch-one", "decision_id": "model_wait:task-one:wait-one", "revision": 1,
            "action": "switch", "model": MODEL, "credential_profile_id": "account-b", "use_local": False}
    assert decide(body).status_code == 202
    return root, owner, body, decide


def test_failed_mailbox_read_retries_accepted_switch_without_another_post(live_wait, monkeypatch):
    root, owner, _body, _decide = _accepted_switch(live_wait)
    mailbox = owner_mailbox._mailbox_path(root, "task-one")
    read = pathlib.Path.read_text
    failed = False

    def fail_once(path, *args, **kwargs):
        nonlocal failed
        if path == mailbox and not failed:
            failed = True
            raise OSError("one failed read")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", fail_once)
    owner._drain_controls()
    assert not owner.seen_controls and owner.mailbox_stamp is None
    owner._drain_controls()
    assert owner.waits["wait-one"]["_action"]["credential_profile_id"] == "account-b"


def test_failed_canonical_read_does_not_consume_accepted_control(live_wait, monkeypatch):
    _root, owner, _body, _decide = _accepted_switch(live_wait)
    reader = owner.read_rows
    monkeypatch.setattr(owner, "read_rows", lambda: (_ for _ in ()).throw(ValueError("unreadable authority")))
    with pytest.raises(ValueError, match="unreadable authority"):
        owner._drain_controls()
    assert not owner.seen_controls and owner.mailbox_stamp is None
    monkeypatch.setattr(owner, "read_rows", reader)
    owner._drain_controls()
    assert owner.waits["wait-one"]["_action"]["request_id"] == "switch-one"


def test_torn_mailbox_read_cannot_apply_or_consume_a_parsed_control(live_wait, monkeypatch):
    root, owner, _body, _decide = _accepted_switch(live_wait)
    path = owner_mailbox._mailbox_path(root, "task-one")
    complete = path.read_bytes()
    path.write_bytes(complete.rstrip(b"\r\n"))
    with monkeypatch.context() as spy:
        spy.setattr(owner_mailbox, "_mail_text", lambda _path: pytest.fail("open tail needs only a last-byte probe"))
        for _ in range(3):
            owner._drain_controls()
    assert not owner.seen_controls and owner.mailbox_stamp is None
    assert "_action" not in owner.waits["wait-one"]
    path.write_bytes(complete)
    owner._drain_controls()
    assert owner.waits["wait-one"]["_action"]["request_id"] == "switch-one"


def test_a_parseable_torn_control_is_not_a_delivery_receipt_for_its_retry(live_wait):
    root, owner, body, decide = _accepted_switch(live_wait)
    path = owner_mailbox._mailbox_path(root, "task-one")
    torn = path.read_bytes().rstrip(b"\r\n")
    path.write_bytes(torn)
    assert decide(body).status_code == 200
    retry = path.read_bytes()
    prefix = torn + b"\n"
    assert retry.startswith(prefix) and retry.endswith(b"\n")
    original, letter = owner_mailbox.iter_mail_records(path)
    assert json.loads(retry[len(prefix):]) == letter  # the retry must write a new row, not just frame the old one
    assert original["msg_id"] == letter["msg_id"] == "model_wait:wait-one:switch-one"
    assert original["text"] == letter["text"]
    owner._drain_controls()
    assert owner.waits["wait-one"].pop("_action")["request_id"] == "switch-one"
    owner._drain_controls()
    assert "_action" not in owner.waits["wait-one"]


def test_an_ack_is_not_absence_even_after_a_boundary_repairs_the_mailbox(tmp_path):
    task, msg_id = "task-one", "model_wait:wait-one:switch-one"
    path = owner_mailbox._mailbox_path(tmp_path, task)
    path.parent.mkdir(parents=True)
    path.write_bytes(b'{"text":"torn ordinary letter"')
    assert owner_mailbox.write_owner_message(tmp_path, "another ordinary letter", task, msg_id="ordinary")
    assert owner_mailbox.with_model_wait_letter_absence(tmp_path, task, msg_id, bool)
    assert owner_mailbox.acknowledge_task_messages(tmp_path, task, [msg_id], wake_id="received")
    assert not owner_mailbox.with_model_wait_letter_absence(tmp_path, task, msg_id, bool)


@pytest.mark.parametrize("revoked", [False, True], ids=["pending", "revoked"])
def test_exact_wait_retry_recovers_past_a_torn_later_append(live_wait, monkeypatch, revoked):
    root, owner, body, decide = _accepted_switch(live_wait)
    path = owner_mailbox._mailbox_path(root, "task-one")
    msg_id = "model_wait:wait-one:switch-one"
    if revoked:
        assert owner_mailbox.revoke_owner_control(root, "task-one", msg_id)
    original = path.read_bytes()

    def tear(mail, entry, **_options):
        assert mail == path and entry["kind"] == owner_mailbox.KIND_OWNER_TEXT
        with mail.open("ab") as handle:
            handle.write(json.dumps(entry).encode("utf-8")[:-11])
        return False

    with monkeypatch.context() as fault:
        fault.setattr(owner_mailbox, "append_jsonl", tear)
        assert not owner_mailbox.write_owner_message(root, "unrelated later text", "task-one", msg_id="later-text")
    torn = path.read_bytes()
    assert torn != original and torn.startswith(original) and not torn.endswith(b"\n")
    owner._drain_controls()
    assert "_action" not in owner.waits["wait-one"] and not owner.seen_controls

    response = decide(body)
    receipt = json.loads(response.body)
    assert response.status_code == 200 and receipt["duplicate"] and not receipt["applied"]
    recovered = path.read_bytes()
    assert recovered.startswith(torn + b"\n") and recovered.endswith(b"\n")
    assert json.loads(recovered[len(torn) + 1:])["msg_id"] == msg_id
    assert decide(body).status_code == 200 and path.read_bytes() == recovered  # normal replays remain write-free
    owner._drain_controls()
    if revoked:
        assert "_action" not in owner.waits["wait-one"]
    else:
        assert owner.waits["wait-one"]["_action"] == {
            **{key: value for key, value in body.items() if key != "decision_id"}, "persist_role": False,
        }


def test_a_torn_revocation_neither_releases_nor_acknowledges_its_control(live_wait):
    root, owner, body, decide = _accepted_switch(live_wait)
    path = owner_mailbox._mailbox_path(root, "task-one")
    assert owner_mailbox.revoke_owner_control(root, "task-one", "model_wait:wait-one:switch-one")
    complete = path.read_bytes()
    path.write_bytes(complete.rstrip(b"\r\n"))
    owner._drain_controls()
    assert "_action" not in owner.waits["wait-one"] and not owner.seen_controls
    assert all(row["kind"] != owner_mailbox.KIND_CONTROL_REVOKED for row in owner_mailbox.iter_mail_records(path))
    assert decide(body).status_code == 200
    assert path.read_bytes().startswith(complete)
    owner._drain_controls()
    assert "_action" not in owner.waits["wait-one"] and owner.mailbox_stamp is not None


@pytest.mark.parametrize("attempt,state,expected", [(1, "waiting", False), (2, "waiting", True), (2, "resolved", False)])
def test_supervisor_wait_belongs_to_current_retry_attempt(attempt, state, expected):
    from supervisor.task_model_wait import model_waiting

    task = {"_attempt": 1, "model_waits": {"wait": {"state": state, "task_attempt": attempt}}}
    retried = dict(task)
    retried["_attempt"] = 2
    assert model_waiting({"task": retried, "attempt": 2}) is expected
    assert task["model_waits"] == retried["model_waits"]  # History is retained.


def test_plan_executor_carries_wait_and_admitted_wallet_without_main_capture(tmp_path, monkeypatch):
    from ouroboros import review_substrate
    from ouroboros.tools import plan_review_runtime

    observed = []
    wallet = ua.UsageScope(drive_root=tmp_path, task_id="plan", root_task_id="root", root_limit_usd=17)
    physical = ua.PhysicalAttemptContext("owner_max", "max", "cold_estimate", "main-route", "round", None, 872000, False, False)

    def review(*args, **kwargs):
        observed.append((model_wait.current_model_wait(), ua.current_usage_scope(),
                         ua.current_physical_attempt_context(), ua.current_physical_attempt_predicate()))
        return SimpleNamespace(actors=[])

    monkeypatch.setattr(review_substrate, "run_review_request", review)
    with ua.usage_scope(wallet), ua.bind_physical_attempt_context(physical, lambda _candidate: False):
        with model_wait.task_model_wait_scope(task={"id": "plan"}, drive_root=tmp_path,
                                              event_queue=None, worker_slot_held=True) as owner:
            asyncio.run(plan_review_runtime.run_plan_review_slots(
                SimpleNamespace(drive_root=tmp_path, task_id="plan"), [], system_prompt="Review", user_content="Plan"))
    assert observed == [(owner, wallet, None, None)]


@pytest.mark.parametrize("advisory", [False, True])
def test_pinned_wait_rejects_other_catalog_account_before_new_generation(live_wait, monkeypatch, advisory):
    _root, gateway, client, _owner, _events, _decide = live_wait
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    from ouroboros import config
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    gateway.results = [result(outcome="failed", problem={"code": "subscription_window_exhausted", "message": "quota"}), result()]
    gateway.dispatch = ["not_started", "response_received"]
    polls = []

    def catalog(source, profile=None, **kwargs):
        assert profile == "account-a" and len(gateway.accepted_operations) == 1
        polls.append(profile)
        return {"source": source, "credentialProfileId": "account-b" if len(polls) == 1 else "account-a",
                "models": [] if advisory else [{"id": "exact-model"}],
                "admission": {"requestedModel": "exact-model", "inventoryAbsence": "advisory" if advisory else "authoritative"}}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    client.chat([], MODEL, model_role="light")
    assert len(polls) == 2 and len(gateway.accepted_operations) == 2
    assert all(payload["account"] == {"mode": "pin", "profileId": "account-a"} for payload, _key in gateway.uploads)


def test_main_quota_calls_configured_api_fallback_before_any_owner_wait(main_call, monkeypatch):
    """Owner order: Auto rotation, then the configured fallback, and only then the owner question."""
    from ouroboros.llm_attempt import _attempt_request, _candidate_before_dispatch

    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _loop_tools(ctx, owner)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "openai::alternate")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    gateway.results = [result(outcome="failed", problem={"code": "subscription_window_exhausted", "message": "quota"})]
    gateway.dispatch = ["not_started"]
    api_calls = []
    remote = ctx.llm._chat_remote

    def send(target, messages, schemas, *args, **kwargs):
        if target["provider"] == "claudexor":
            return remote(target, messages, schemas, *args, **kwargs)
        api_calls.append(target["provider"])
        request_body = {"messages": deepcopy(messages), "tools": schemas or [], "model": "alternate"}
        request = _attempt_request(target, request_body)
        usage = {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.1, "provider": "openai",
                 "resolved_model": "alternate", "cost_final": True}
        return ua.execute_physical_attempt(request, lambda: ({"role": "assistant", "content": "Finished"}, usage),
                                           extractor=lambda value: (value[1], 0.1, True),
                                           before_dispatch=_candidate_before_dispatch(request_body, request))

    def catalog(*args, **kwargs):
        pytest.fail("the owner is asked only after every configured route of the round failed")

    monkeypatch.setattr(ctx.llm, "_chat_remote", send)
    monkeypatch.setattr(ctx.llm, "claudexor_model_catalog", catalog)
    text, usage, _trace = loop.run_llm_loop(
        ctx.messages, tools, ctx.llm, ctx.drive_logs, lambda *_args, **_kwargs: None, queue.Queue(),
        task_id="task-one", drive_root=ctx.drive_root, event_queue=events)
    assert text == "Finished" and api_calls == ["openai"]
    assert not [event for event in list(events.queue) if event.get("type") == "task_model_wait"]
    assert usage["_model_route"] == {} and len(gateway.accepted_operations) == 1
    assert any(message.get("content") == "verified read A" for message in ctx.messages)
    assert any(message.get("content") == "completed review B" for message in ctx.messages)


def test_graceful_intent_waits_for_current_control_and_never_looks_like_hard_cancel(live_wait):
    from supervisor.owner_stop import owner_stop_control_id
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION

    root, _gateway, _client, owner, _events, _decide = live_wait
    intent = cancel_intents.request_cancel(root, "task-one", requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
    assert owner.control_reason() is None
    owner_mailbox.write_owner_message(root, REASON_OWNER_REQUESTED_FINALIZATION, "task-one",
                                     msg_id=owner_stop_control_id(intent), kind=owner_mailbox.KIND_FINALIZE_NOW)
    assert owner.control_reason() == "finalize_requested"
    owner.tool_context = SimpleNamespace(_loop_mailbox_seen_ids={owner_stop_control_id(intent)})
    assert owner.control_reason() is None
    cancel_intents.request_cancel(root, "task-one", requested_stop_policy=cancel_intents.STOP_POLICY_IMMEDIATE)
    assert owner.control_reason() == "cancelled"


def test_pre_call_graceful_control_after_round_drain_runs_one_final_turn(main_call, monkeypatch):
    """Wrap up arriving between the round drain and model admission keeps its final turn."""
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from supervisor.owner_stop import owner_stop_control_id

    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _loop_tools(ctx, owner)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    final = result()
    final["message"] = {"role": "assistant", "content": "Verified work summarized after owner stop"}
    gateway.results = [final]
    gateway.dispatch = ["response_received"]
    call = loop._call_round_model
    injected = []

    def after_drain(model_call):
        assert not injected
        injected.append(True)
        intent = cancel_intents.request_cancel(ctx.drive_root, "task-one",
            requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
        assert owner_mailbox.write_owner_message(ctx.drive_root,
            REASON_OWNER_REQUESTED_FINALIZATION, "task-one",
            msg_id=owner_stop_control_id(intent), kind=owner_mailbox.KIND_FINALIZE_NOW)
        return call(model_call)

    monkeypatch.setattr(loop, "_call_round_model", after_drain)
    text, usage, trace = loop.run_llm_loop(ctx.messages, tools, ctx.llm, ctx.drive_logs,
        lambda *_args, **_kwargs: None, queue.Queue(), task_id="task-one",
        drive_root=ctx.drive_root, event_queue=events)
    assert text == final["message"]["content"] and len(gateway.creates) == 1
    assert usage["reason_code"] == REASON_OWNER_REQUESTED_FINALIZATION
    assert usage["terminal_origin"] == "model_final"
    assert trace["forced_finalization"]["source"] == "model"
    assert owner.control_reason() is None  # The final call did not re-read its own stop control.
    assert any(message.get("content") == "verified read A" for message in gateway.uploads[0][0]["messages"])


def test_pre_call_graceful_control_after_settled_provider_hiccup_keeps_final_turn(main_call, monkeypatch):
    """A SETTLED earlier provider hiccup leaves the mutable ``_last_llm_error_kind``
    projection behind; only OPEN custody (the round's ``_transport_deaths`` record)
    may deny the owner's pre-call Wrap up its one final turn (E10 CI signature)."""
    from ouroboros.loop_llm_call import RESTORED_UNKNOWN_ROUND_KEY
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from supervisor.owner_stop import owner_stop_control_id

    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _loop_tools(ctx, owner)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    mid_task = next(message for message in ctx.messages if message.get("role") == "assistant")
    mid_task["content"] = "still working"
    final = result()
    final["message"] = {"role": "assistant", "content": "Verified work summarized after the settled hiccup"}
    gateway.results = [final]
    gateway.dispatch = ["response_received"]
    call = loop._call_round_model
    injected = []

    def after_drain(model_call):
        assert not injected
        injected.append(True)
        # The projection of an attempt that already SETTLED; no open custody record exists.
        model_call.accumulated_usage["_last_llm_error_kind"] = "provider_outcome_unknown"
        assert RESTORED_UNKNOWN_ROUND_KEY not in model_call.accumulated_usage
        intent = cancel_intents.request_cancel(ctx.drive_root, "task-one",
            requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
        assert owner_mailbox.write_owner_message(ctx.drive_root,
            REASON_OWNER_REQUESTED_FINALIZATION, "task-one",
            msg_id=owner_stop_control_id(intent), kind=owner_mailbox.KIND_FINALIZE_NOW)
        return call(model_call)

    monkeypatch.setattr(loop, "_call_round_model", after_drain)
    text, usage, trace = loop.run_llm_loop(ctx.messages, tools, ctx.llm, ctx.drive_logs,
        lambda *_args, **_kwargs: None, queue.Queue(), task_id="task-one",
        drive_root=ctx.drive_root, event_queue=events)
    assert text == final["message"]["content"] and text != "still working" and len(gateway.creates) == 1
    assert usage["reason_code"] == REASON_OWNER_REQUESTED_FINALIZATION
    assert usage["terminal_origin"] == "model_final"
    assert usage.get("_best_effort_extracted") is True  # outcomes.py lifts this to best-effort, not failed
    assert trace["forced_finalization"]["source"] == "model"


def test_pre_call_wrap_keeps_the_existing_transport_episode_no_call(main_call, monkeypatch):
    from ouroboros import loop_transport
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from supervisor.owner_stop import owner_stop_control_id

    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _loop_tools(ctx, owner)
    saved_settings(monkeypatch, ctx.drive_root, OUROBOROS_MODEL_FALLBACKS="")  # a saved blank: no chain
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda *_args: False)
    call, reconcile = loop._call_round_model, loop._reconcile_transport_wait
    passes, episodes = [], []

    def observe_episode(*args, **kwargs):
        episode = reconcile(*args, **kwargs)
        if episode is not None:
            episodes.append(episode)
        return episode

    def before_redial(model_call):
        passes.append(True)
        if len(passes) == 1:
            model_call.accumulated_usage["_last_llm_error_kind"] = "transport_unavailable"
            model_call.accumulated_usage["_last_llm_error"] = "Controlled connection refusal"
            return None, 0.0, model_call.active_context_mode
        assert len(passes) == 2 and isinstance(episodes[0], loop_transport.TransportWaitEpisode)
        intent = cancel_intents.request_cancel(ctx.drive_root, "task-one",
            requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
        assert owner_mailbox.write_owner_message(ctx.drive_root,
            REASON_OWNER_REQUESTED_FINALIZATION, "task-one",
            msg_id=owner_stop_control_id(intent), kind=owner_mailbox.KIND_FINALIZE_NOW)
        return call(model_call)

    monkeypatch.setattr(loop, "_reconcile_transport_wait", observe_episode)
    monkeypatch.setattr(loop, "_call_round_model", before_redial)
    _text, _usage, trace = loop.run_llm_loop(ctx.messages, tools, ctx.llm, ctx.drive_logs,
        lambda *_args, **_kwargs: None, queue.Queue(), task_id="task-one",
        drive_root=ctx.drive_root, event_queue=events)
    assert not gateway.creates
    assert trace["forced_finalization"]["source"] == "transport_unavailable_no_resend"


def test_wrap_up_between_fallback_sends_keeps_the_rounds_lost_answer(main_call, monkeypatch):
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from supervisor.owner_stop import owner_stop_control_id
    from tests._native_model_testing import A, B, C, SIBLING, THIRD, _BAD, _LOST, _says, _scripted_round

    ctx, gateway, *_ = main_call
    rebind = loop._rebind_context_fit_plan
    stopped = []

    def before_third(*args, **kwargs):
        if kwargs["model"] == THIRD and not kwargs.get("publish", True):
            assert len(gateway.accepted_operations) == 2 and not stopped
            intent = cancel_intents.request_cancel(ctx.drive_root, "task-one",
                requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
            assert owner_mailbox.write_owner_message(ctx.drive_root, REASON_OWNER_REQUESTED_FINALIZATION, "task-one",
                msg_id=owner_stop_control_id(intent), kind=owner_mailbox.KIND_FINALIZE_NOW)
            stopped.append(True)
        return rebind(*args, **kwargs)

    monkeypatch.setattr(loop, "_rebind_context_fit_plan", before_third)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                          {A: [_BAD, _says("unexpected paid summary")], B: [_LOST], C: [_says("not sent")]})
    assert stopped and run.models == [A, B] and len(gateway.creates) == 2
    assert not run.waits and run.usage["reason_code"] == REASON_OWNER_REQUESTED_FINALIZATION
    assert run.source == "model_wait_control"
    assert "1 lost answer; unreported cost remains unknown." in run.usage["terminal_host_notice"]
    assert [line for line in run.notes if "lost answer" in line] == ["1 lost answer; unreported cost remains unknown."]


@pytest.mark.parametrize("lost", [True, False], ids=["lost", "none-lost"])
def test_wrap_up_at_round_entry_buys_no_recap_over_a_lost_answer(tmp_path, monkeypatch, lost):
    """A granted repeat never left and its pin moved, so the round's wait is closed before the drain reads the Wrap up.
    The loss still forbids a paid summary; the same released request without a loss keeps the ordinary final turn."""
    from ouroboros import loop_round_limits
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from tests.test_delivery_forced_finalization import _forced_test_context

    call = {"round_id": "e:round:2", "round": 2}
    loss = {**call, "llm_call_id": "one", "failure_code": "provider_outcome_unknown", "physical_attempt_id": "lost",
            "attempt_custody_state": "unresolved"}
    released = {**call, "llm_call_id": "two", "failure_code": "transport_unavailable", "attempt_custody_state": "released"}
    _, registry, limit, trace = _forced_test_context(
        tmp_path, usage={"execution_id": "e", "llm_call_refs": [loss, released] if lost else [released]})
    summary, asked = ("paid summary", limit.accumulated_usage, trace), []
    monkeypatch.setattr(loop, "_handle_forced_finalization", lambda _limit, text: asked.append(text) or summary)

    ended = loop_round_limits._maybe_early_finalize(limit, registry, {"finalize_now": REASON_OWNER_REQUESTED_FINALIZATION})
    if not lost:
        assert ended is summary and asked == [REASON_OWNER_REQUESTED_FINALIZATION]
        return
    text, usage, trace = ended
    assert not asked and "owner requested Wrap up" in text
    assert text.count("1 lost answer; unreported cost remains unknown.") == 1
    forced = trace["forced_finalization"]
    assert (forced["source"], forced["control_reason"]) == ("provider_outcome_unknown_no_resend", REASON_OWNER_REQUESTED_FINALIZATION)
    assert usage["_pending_transport_outcome"]["physical_attempt_id"] == "lost"


_LOSS = "1 lost answer; unreported cost remains unknown."


def _lost_call(round_idx):
    return {"round_id": f"e:round:{round_idx}", "round": round_idx, "llm_call_id": "one", "physical_attempt_id": "lost",
            "failure_code": "provider_outcome_unknown", "attempt_custody_state": "unresolved"}


@pytest.mark.parametrize("lost", [True, False], ids=["lost", "none-lost"])
def test_own_clock_budget_stop_names_the_lost_answer_beside_its_ending(main_call, monkeypatch, lost):
    """An own-clock wake never parks on money. The primary refused, the first spare lost its answer and the global budget
    refuses the second one's reservation: the wake ends there, opens no wait and names the loss beside its own words and,
    since no chat shows that record, once on its card. A spare that refused too lost nothing: neither place says so."""
    from tests._native_model_testing import A, B, C, SIBLING, THIRD, _BAD, _LOST, _says, _scripted_round
    from tests.test_transport_death_retry import _events

    ctx, gateway, *_ = main_call
    reserve, refused = ua.reserve_attempt, []

    def out_of_money(request):
        if request.model.endswith(C):
            refused.append(request.model)
            raise ua.BudgetExceeded("global model budget exhausted")
        return reserve(request)

    monkeypatch.setattr(ua, "reserve_attempt", out_of_money)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                          {A: [_BAD], B: [_LOST if lost else _BAD], C: [_says("not sent")]},
                          metadata={"initiator": "consciousness", "wake_cause": "own_clock"})
    assert len(refused) == 1 and run.models == [A, B] and len(gateway.creates) == 2
    assert not run.waits and not _events(ctx.drive_logs, "network_wait")
    assert (run.usage["reason_code"], run.source, run.usage["terminal_origin"]) == (
        "budget_exhausted", "budget_host_fallback", "host_notice")
    assert "lost answer" not in run.text
    assert [line for line in run.notes if "lost answer" in line or not line.strip()] == [_LOSS] * lost
    assert str(run.usage.get("terminal_host_notice") or "").count(_LOSS) == lost


@pytest.mark.parametrize("lost", [True, False], ids=["lost", "none-lost"])
@pytest.mark.parametrize("stop", ["first-request", "own-clock", "no-exact-pause", "ceiling"])
def test_a_resumed_budget_check_buys_no_recap_over_a_lost_answer(tmp_path, monkeypatch, stop, lost):
    """A cold Resume meets the budget check in the very round whose answer was lost, before any new send. Where no exact
    pause can be saved, the work ends in the host's own words and names the loss once on its card and once in its record:
    a lost first request is no refusal before work either. Without a loss each exit is what it was."""
    from ouroboros import loop_budget, task_pacing
    from tests.test_delivery_forced_finalization import _forced_test_context

    round_idx = 1 if stop == "first-request" else 2
    _, registry, limit, trace = _forced_test_context(
        tmp_path, usage={"execution_id": "e", "cost": 2.0, "llm_call_refs": [_lost_call(round_idx)] if lost else []})
    notes, recaps, ceiling = [], [], None
    limit.round_idx, limit.emit_progress = round_idx, lambda text, **_kw: notes.append(text)
    if stop == "own-clock":
        registry._ctx.task_metadata.update(initiator="consciousness", wake_cause="own_clock")
    if stop == "ceiling":
        task_pacing._remember_cost_stop_policy(registry._ctx, {"authority": task_pacing.COST_STOP_EXPLICIT})
        ceiling = task_pacing.CostCeiling(state=task_pacing.COST_CEILING_ACTIVE, ceiling_usd=1.0, basis="fixture")
    monkeypatch.setattr(loop_budget, "_next_round_pays", lambda _ctx: True)
    monkeypatch.setattr(loop, "_forced_final_answer",
                        lambda *_a, **_kw: recaps.append(True) or ("paid recap", limit.accumulated_usage, trace))

    text, usage, ended = loop._check_budget_limits(limit, None if ceiling else 0.0, ceiling)

    assert notes == [_LOSS] * lost and "lost answer" not in text
    assert str(usage.get("terminal_host_notice") or "").count(_LOSS) == lost
    if not lost and stop in ("no-exact-pause", "ceiling"):
        assert recaps and text == "paid recap"
        return
    assert not recaps and usage["reason_code"] == "budget_exhausted"
    assert ended["forced_finalization"]["source"] == (
        "host_budget_rejection_before_work" if stop == "first-request" and not lost else "budget_host_fallback")


@pytest.mark.parametrize("fits", [True, False], ids=["one-recap-fits", "none-fits"])
def test_the_last_fit_stop_buys_no_recap_over_a_lost_answer(tmp_path, monkeypatch, fits):
    """An explicit profile stops one call early. With no exact pause saved, a recap that still fits is not bought over the
    loss, and either ending names it once on the card and once in the record."""
    from tests.test_place_forced_wrapup_intake import _budget_rail

    rail, notes = _budget_rail(tmp_path, monkeypatch, exact_fits=fits, second_fits=False), []
    rail.ctx.emit_progress = lambda text, **_kw: notes.append(text)
    rail.ctx.accumulated_usage.update(execution_id="e", llm_call_refs=[_lost_call(rail.ctx.round_idx)])

    text, usage, trace = rail.check()

    assert not rail.sent and notes == [_LOSS] and "lost answer" not in text
    assert usage["terminal_host_notice"].count(_LOSS) == 1 and usage["cost_stop_rail"] == "wrapup_reservation_last_fit"
    assert trace["forced_finalization"]["source"] == ("budget_host_fallback" if fits else "budget_wrapup_unaffordable")


@pytest.mark.parametrize("interactive", [False, True])
def test_outage_wrap_keeps_older_wire_death_custody_without_summary(tmp_path, monkeypatch, interactive):
    import httpx
    from ouroboros import loop_llm_call, loop_transport
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from supervisor.owner_stop import owner_stop_control_id
    from tests.test_transport_death_retry import _LedgerLLM, _ledger, _loop_kwargs, _no_chain

    llm = _LedgerLLM(tmp_path, lambda: httpx.ReadError("controlled wire death"))

    class ControlledLLM:
        def default_model(self):
            return llm.default_model()

        @model_wait.model_waitable
        def chat(self, **kwargs):
            return llm.chat(**kwargs)

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL_FALLBACKS="")  # a saved blank: no chain
    monkeypatch.setattr(loop, "_run_cross_model_fallback_chain", _no_chain)
    posted = []

    def release_wait_after_control_check(_seconds, wake_check):
        assert not wake_check() and not posted
        posted.append(True)
        intent = cancel_intents.request_cancel(tmp_path, "t-death",
            requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
        assert owner_mailbox.write_owner_message(tmp_path,
            REASON_OWNER_REQUESTED_FINALIZATION, "t-death",
            msg_id=owner_stop_control_id(intent), kind=owner_mailbox.KIND_FINALIZE_NOW)
        return True

    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", release_wait_after_control_check)
    def run():
        kwargs = _loop_kwargs(tmp_path, ControlledLLM(), [])
        kwargs["tools"]._ctx.is_direct_chat = interactive
        if interactive:
            kwargs["task_type"] = kwargs["tools"]._ctx.current_task_type = "presence"
        with model_wait.task_model_wait_scope(task={"id": "t-death"}, drive_root=tmp_path,
                event_queue=None, worker_slot_held=not interactive) as owner:
            owner.tool_context = kwargs["tools"]._ctx
            return loop.run_llm_loop(**kwargs)

    # The managed task's Pause authority is its lifecycle row, which the agent
    # publishes as RUNNING before the loop's first round (agent.py). Without it
    # the authority is unknown: the loop refuses before any reservation or send.
    with pytest.raises(model_wait.ModelWaitInterrupted, match="owner_pause_authority_unreadable"):
        run()
    assert not posted and llm.calls == 0 and not ledger_rows(tmp_path)
    write_task_result(tmp_path, "t-death", STATUS_RUNNING, root_task_id="t-death",
                      _is_direct_chat=interactive)
    _text, usage, trace = run()
    assert posted and llm.calls == 1
    assert [row["state"] for row in _ledger(tmp_path)] == ["unresolved"]
    assert loop_llm_call.provider_no_call_source(usage, False)[0] == "provider_outcome_unknown_no_resend"
    assert "owner requested Wrap up" in _text
    assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"


@pytest.mark.parametrize("stop,expected_reason", [
    ("wrap", "owner_requested_finalization"), ("deadline", "deadline_local"),
    ("ceiling", "finalization_grace"),
])
def test_real_main_control_preserves_candidate_without_new_summary(main_call, monkeypatch, stop, expected_reason):
    from ouroboros import config
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from supervisor.owner_stop import owner_stop_control_id

    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _loop_tools(ctx, owner)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    completed = result()
    completed["message"] = {"role": "assistant", "content": "Verified answer retained before the wait"}
    refused = result(outcome="failed", problem={"code": "subscription_window_exhausted", "message": "quota"})
    gateway.results = [completed, refused]
    gateway.dispatch = ["response_received", "not_started"]
    held = []

    def hold(content, limit, trace, actual_tools, _incoming_messages, _owner_msg_seen, _emit_progress,
             *, explicit_candidate, resume_candidate, kept_candidate):
        assert explicit_candidate is resume_candidate is kept_candidate is False, \
            "this fixture holds the first ordinary answer, without an already kept candidate"
        held.append(loop._replace_delivery_candidate(actual_tools, limit, trace, content, control="hold_for_verification"))
        if stop == "wrap_unknown":
            gateway.pending = True
        return None

    def request_stop():
        if stop == "deadline":
            owner.task["deadline_at"] = "2000-01-01T00:00:00Z"
            tools._ctx.task_metadata["deadline_at"] = owner.task["deadline_at"]
        elif stop == "ceiling":
            monkeypatch.setattr(config, "get_task_abs_ceiling_sec", lambda: 0)
        else:
            intent = cancel_intents.request_cancel(ctx.drive_root, "task-one", requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
            owner_mailbox.write_owner_message(ctx.drive_root, REASON_OWNER_REQUESTED_FINALIZATION, "task-one",
                                             msg_id=owner_stop_control_id(intent), kind=owner_mailbox.KIND_FINALIZE_NOW)

    def catalog(*args, **kwargs):
        request_stop()
        raise ClaudexorUnavailable("subscription_window_exhausted", "still waiting")

    read = gateway.get_model_operation

    def pending_read(*args, **kwargs):
        request_stop()
        return read(*args, **kwargs)

    monkeypatch.setattr(loop, "_no_tool_final_answer", hold)
    monkeypatch.setattr(ctx.llm, "claudexor_model_catalog", catalog)
    if stop == "wrap_unknown":
        monkeypatch.setattr(gateway, "get_model_operation", pending_read)
    text, usage, trace = loop.run_llm_loop(
        ctx.messages, tools, ctx.llm, ctx.drive_logs, lambda *_args, **_kwargs: None, queue.Queue(),
        task_id="task-one", drive_root=ctx.drive_root, event_queue=events)
    assert len(held) == 1 and text == completed["message"]["content"]
    assert usage["reason_code"] == trace["forced_finalization"]["reason_code"] == expected_reason
    assert len(gateway.accepted_operations) == 2  # Paid answer + interrupted call, never a summary retry.
    assert trace["forced_finalization"]["source"].startswith("model_wait_retained_candidate")
    if stop == "wrap_unknown":
        assert usage["_last_llm_error_kind"] == "provider_outcome_unknown"
        assert trace["forced_finalization"]["physical_attempt_state"] == "unresolved"
        assert len(gateway.cancels) == 1
    else:
        assert trace["forced_finalization"]["physical_attempt_state"] == "released"


def test_hard_cancel_returns_empty_events_to_real_worker_loop_and_keeps_queue_owner(main_call, monkeypatch):
    import sys
    from ouroboros import agent as agent_module, config, extension_loader, platform_layer, process_custody, subagent_runtime, utils
    from supervisor import queue as task_queue, worker_process
    from tests.test_llm_claudexor import ledger

    ctx, gateway, _owner, events, _decide, _observations = main_call
    monkeypatch.setenv("OUROBOROS_IN_WORKER", "1")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setattr(agent_module.OuroborosAgent, "_log_worker_boot_once", lambda *_args: None)
    actual = agent_module.OuroborosAgent(agent_module.Env(ctx.drive_root, ctx.drive_root), event_queue=events)
    actual.llm = ctx.llm
    actual.tools._ctx.context_fit_plan = ctx.context_fit_plan
    actual.tools._ctx.task_model_override = MODEL
    actual.tools._ctx.task_attempt = 1
    actual.tools._ctx.task_metadata = {}

    def prepare(task, _refusal):
        model_wait.current_model_wait().tool_context = actual.tools._ctx
        actual._persist_running_record(task)
        return actual.tools._ctx, ctx.messages, {"budget_remaining": 100}

    monkeypatch.setattr(actual, "_prepare_task_context", prepare)
    monkeypatch.setattr(actual, "_start_task_heartbeat_loop", lambda *_args: None)
    monkeypatch.setattr(subagent_runtime, "apply_task_start_settings_or_disclose",
                        lambda *_args: task_settings_snapshot({}, os.environ))
    monkeypatch.setattr(agent_module, "make_agent", lambda **_kwargs: actual)
    monkeypatch.setattr(worker_process, "_bind_worker_repo_root", lambda *_args: None)
    monkeypatch.setattr(worker_process, "_prepare_worker_task_runtime", lambda: None)
    monkeypatch.setattr(worker_process, "_adopt_published_extensions", lambda *_args: None)
    monkeypatch.setattr(platform_layer, "create_new_session", lambda: None)
    monkeypatch.setattr(process_custody, "start_parent_lifeline", lambda **_kwargs: None)
    monkeypatch.setattr(extension_loader, "reload_all", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(config, "initialize_runtime_mode_baseline", lambda: None)
    monkeypatch.setattr(utils, "set_log_sink", lambda *_args: None)
    monkeypatch.setattr(utils, "get_git_info", lambda *_args: ("fixture", "fixture"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    crashes = []
    monkeypatch.setattr(worker_process, "_log_worker_crash", lambda *args: crashes.append(args))
    gateway.pending = True
    read = gateway.get_model_operation

    def cancel_during_read(*args, **kwargs):
        cancel_intents.request_cancel(ctx.drive_root, "task-one", requested_stop_policy=cancel_intents.STOP_POLICY_IMMEDIATE)
        return read(*args, **kwargs)

    monkeypatch.setattr(gateway, "get_model_operation", cancel_during_read)
    task = task_queue.RUNNING["task-one"]["task"]
    task.update(type="task", text="Continue verified work")
    reads = []

    class Input:
        def get(self):
            reads.append(True)
            if len(reads) == 1:
                return task
            assert "task-one" in task_queue.RUNNING
            assert load_task_result(ctx.drive_root, "task-one")["status"] == "running"
            assert cancel_intents.cancel_pending(ctx.drive_root, "task-one")
            assert not any(row.get("type") == "task_done" for row in list(events.queue))
            assert not crashes
            return None  # End the test's worker only after verifying retained ownership.

    worker_process.worker_main(1, Input(), events, str(ctx.drive_root), str(ctx.drive_root))
    assert len(reads) == 2 and len(gateway.accepted_operations) == 1 and not crashes
    assert ledger(ctx.drive_root)[-1]["state"] == "unresolved"


@pytest.mark.parametrize("stop,deadline,transport,expected", [
    (True, True, False, ["stop"]), (False, False, False, ["deadline", "cost"]), (False, True, True, ["cost"]),
])
def test_pre_round_terminal_order_keeps_cost_after_stop_and_deadline(monkeypatch, stop, deadline, transport, expected):
    from ouroboros import loop_round_limits

    calls = []
    result_value = ("finished", {}, {})
    monkeypatch.setattr(loop, "_handle_forced_finalization", lambda *_args: calls.append("stop") or result_value)
    monkeypatch.setattr(loop_round_limits, "_maybe_deadline_local_finalize",
                        lambda *_args: calls.append("deadline") or (result_value if deadline else None))
    monkeypatch.setattr(loop, "_soft_land_exhausted_ceiling", lambda *_args: calls.append("cost") or result_value)
    result_value_actual = loop_round_limits._maybe_early_finalize(
        SimpleNamespace(), SimpleNamespace(_ctx=SimpleNamespace()),
        {"finalize_now": "deadline"} if stop else {},
        cost_ceiling=object(), transport_episode=object() if transport else None)
    assert result_value_actual == result_value and calls == expected


@pytest.mark.parametrize(("persist_role", "first"), [(False, "host"), (True, "web")])
def test_web_and_host_wait_decisions_share_saved_replay_and_attempt_fences(live_wait, monkeypatch, first, persist_role):
    from ouroboros import config
    from supervisor import queue as task_queue
    from tests.test_model_wait import _decision_clients

    root, _gateway, _client, owner, _events, _decide = live_wait
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    if persist_role:
        config.SETTINGS_PATH.write_text(json.dumps({"OUROBOROS_MODEL_SAFETY": "fixed/checker",
            "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}), encoding="utf-8")
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": "light"}
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    owner.waits["wait-one"] = dict(row)
    owner.revision = 1
    body = {"request_id": "cross-surface", "decision_id": "model_wait:task-one:wait-one", "revision": 1,
            "action": "switch", "model": MODEL, "credential_profile_id": "account-b",
            "use_local": False, "persist_role": persist_role}
    with _decision_clients(root) as clients:
        response = clients[first](body)
        assert response.status_code == 202 and response.json()["saved"] is persist_role
        path = root / "settings.json"
        saved_bytes = path.read_bytes() if path.exists() else None
        saved_stamp = path.stat().st_mtime_ns if path.exists() else None
        other = "host" if first == "web" else "web"
        replay = clients[other](body)
        assert replay.status_code == 200 and replay.json()["duplicate"] is True
        assert replay.json()["saved"] is persist_role
        assert (path.read_bytes() if path.exists() else None) == saved_bytes
        assert (path.stat().st_mtime_ns if path.exists() else None) == saved_stamp
        owner._drain_controls()
        assert owner.waits["wait-one"]["_action"]["credential_profile_id"] == "account-b"
        task_queue.RUNNING["task-one"]["attempt"] = 2
        stale = clients[other]({**body, "request_id": "stale-attempt"})
        assert stale.status_code == 409 and stale.json()["reason_code"] == "stale_model_wait"
        if persist_role:
            settings = json.loads(saved_bytes)
            assert settings["OUROBOROS_MODEL_LIGHT"] == MODEL
            assert json.loads(settings[MODEL_ACCOUNTS_KEY])["light"] == "account-b"
        else:
            assert saved_bytes is None


@pytest.mark.parametrize(("persist_role", "declared"), [(True, True), (True, False), (False, False)])
def test_a_main_model_saved_on_a_wait_card_is_recorded_like_a_settings_save(live_wait, monkeypatch, declared,
                                                                             persist_role):
    """ORDER item 4: the card's saved choice records the writer's receipt as one ``settings_changed`` with the origin
    its client declared; the app's card declares itself and puts no row in Main, an undeclared caller gets one. A
    choice for this task only writes and records nothing."""
    import supervisor.message_bus as bus
    import supervisor.state as state
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros import config
    from ouroboros.gateway.task_decision import api_decision_answer

    root, _gateway, _client, owner, _events, _decide = live_wait
    sent = []
    monkeypatch.setattr(bus, "send_with_budget", lambda *args, **kwargs: sent.append((args, kwargs)))
    monkeypatch.setattr(state, "load_state", lambda: {"owner_chat_id": 77})
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    config.SETTINGS_PATH.write_text(json.dumps({"OUROBOROS_MODEL": "openrouter/old-main"}), encoding="utf-8")
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": "main"}
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    owner.waits["wait-one"], owner.revision = dict(row), 1
    web = Starlette(routes=[Route("/api/decisions", api_decision_answer, methods=["POST"])])
    web.state.drive_root = root
    with TestClient(web) as client:
        response = client.post("/api/decisions", headers={"X-Ouroboros-Surface": "app", "X-Ouroboros-Actor": "owner"}
                               if declared else {}, json={
            "request_id": "main-saved", "decision_id": "model_wait:task-one:wait-one", "revision": 1,
            "action": "switch", "model": MODEL, "credential_profile_id": "", "use_local": False,
            "persist_role": persist_role})
    assert response.status_code == 202 and response.json()["saved"] is persist_role
    events = root / "logs" / "events.jsonl"
    records = [entry for entry in map(json.loads, events.read_text(encoding="utf-8").splitlines())
               if entry.get("action") == "settings_changed"] if events.exists() else []
    if not persist_role:
        assert records == [] and sent == []
        return
    [record] = records
    assert record["changes"]["OUROBOROS_MODEL"] == {"old": "openrouter/old-main", "new": MODEL}
    assert (record["surface"], record["actor"]) == (("app", "owner") if declared else ("api", "not declared"))
    if declared:
        assert sent == []
    else:
        [((chat, text), kwargs)] = sent
        notice = kwargs.pop("progress_meta")["notice"]
        assert chat == 77 and kwargs == {"role": "system", "system_type": "settings_changed"}
        assert notice["code"] == "settings_changed"
        parts = notice["parts"]
        model, actor = parts[0], parts[-1]
        assert (model["template"], model["values"]) == (
            "Main model: {old} → {new}.", {"old": "openrouter/old-main", "new": MODEL})
        assert actor["template"] == "Changed outside the app."
        assert text == " ".join(part["template"].format(**part.get("values", {})) for part in parts)


@pytest.mark.parametrize("surface", ["web", "host"])
def test_wait_decision_preserves_existing_settings_timeout_receipt(live_wait, monkeypatch, surface):
    import threading
    from ouroboros import config
    from ouroboros.gateway import task_model_wait as gateway
    from tests.test_model_wait import _decision_clients

    root, _gateway, _client, _owner, _events, _decide = live_wait
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    monkeypatch.setattr(config, "get_settings_document_lock_timeout_sec", lambda: 0.02)
    row = {"wait_id": "wait-one", "revision": 1, "task_attempt": 1, "state": "waiting", "role": "light"}
    model_wait.mutate_wait(root, "task-one", "wait-one", lambda _: row)
    release, completed = threading.Event(), threading.Event()
    decide = gateway._decide

    def held(*args, **kwargs):
        try:
            response = decide(*args, **kwargs)
            assert release.wait(5)
            return response
        finally:
            completed.set()

    monkeypatch.setattr(gateway, "_decide", held)
    body = {"request_id": "slow-save", "decision_id": "model_wait:task-one:wait-one", "revision": 1,
            "action": "switch", "model": MODEL, "credential_profile_id": "account-b",
            "use_local": False, "persist_role": True}
    with _decision_clients(root) as clients:
        try:
            response = clients[surface](body)
            assert response.status_code == 503
            assert response.json()["code"] == "settings_save_timeout"
            assert response.json()["saved"] is None
        finally:
            release.set()
            assert completed.wait(5)


class _AppliedPlan:
    """An identity token for a plan the call applied before it yielded (an authored view, a low retry, a card's
    rebind). Every attribute reads as None, so these tests never reach a real rebind: the harness has no context core."""

    def __getattr__(self, _name):
        return None


class _Answering:
    calls = 0

    def default_model(self):
        return "test-model"

    def chat(self, **_kwargs):
        self.calls += 1
        return {"role": "assistant", "content": "done"}, {"prompt_tokens": 1, "completion_tokens": 1}


@pytest.mark.parametrize("reason", ["owner_words_waiting", "owner_model"])
@pytest.mark.parametrize("where", ["in_call", "before_call"])
def test_a_yielded_round_redials_from_what_its_call_applied(tmp_path, monkeypatch, reason, where):
    """Before a call yields to an owner control it may apply the owner's wait-card route, the mind's authored memory view
    or a low retry, each rewriting the transcript in place. The free redial starts from that route, plan and mode.
    A yield before this round's call has nothing of it to carry: the loop keeps its own state."""
    from ouroboros.route_choice import explicit
    from ouroboros.tools.registry import ToolRegistry
    from tests.test_loop_transport_wait import _loop_kwargs

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    call_round, inject, seen, applied = loop._call_round_model, loop._inject_round_checkpoints, [], _AppliedPlan()

    def call(model_call):
        seen.append((model_call.active_model, model_call.active_use_local, model_call.context_fit_plan,
                     model_call.active_context_mode))
        if where == "in_call" and len(seen) == 1:  # what _reprepare_waiting_main, a view and _reproject_actual_overflow_low set
            model_call.active_model, model_call.active_use_local = "card/model", True
            model_call.context_fit_plan, model_call.active_context_mode = applied, "low"
            model_call.tools._ctx.route_choice = explicit("wait_card")
            raise model_wait.ModelWaitInterrupted(reason)
        if where == "in_call":  # the applied plan is a stand-in: this redial's answer is scripted
            return {"role": "assistant", "content": "done"}, 0.0, model_call.active_context_mode
        return call_round(model_call)

    def checkpoints(**kwargs):
        if where == "before_call" and not seen and not kwargs["accumulated_usage"].get("_probe_yielded"):
            kwargs["accumulated_usage"]["_probe_yielded"] = True
            raise model_wait.ModelWaitInterrupted(reason)
        return inject(**kwargs)

    monkeypatch.setattr(loop, "_call_round_model", call)
    monkeypatch.setattr(loop, "_inject_round_checkpoints", checkpoints)
    from ouroboros import config as cfg

    (tmp_path / "settings.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json")
    result, _usage, _trace = loop.run_llm_loop(
        **_loop_kwargs(tmp_path, ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path), [], llm=_Answering()))
    assert result == "done"
    if where == "in_call":
        assert seen[0] == ("test-model", False, None, "max") and len(seen) == 2
        assert seen[1][:2] == ("card/model", True) and seen[1][2] is applied and seen[1][3] == "low"
    else:
        assert seen == [("test-model", False, None, "max")]  # one call, from the loop's own state, after the early yield


@pytest.mark.parametrize("reason", ["owner_words_waiting", "owner_model"])
def test_a_later_rounds_early_yield_never_adopts_an_earlier_rounds_call(tmp_path, monkeypatch, reason):
    """Round 1's call ends; round 2 binds the view the mind authored meanwhile and yields before its own call. The redial
    keeps round 2's plan: nothing of round 1's finished call is carried."""
    from ouroboros.tools.registry import ToolRegistry
    from tests.test_loop_transport_wait import _loop_kwargs

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    inject, seen, yielded = loop._inject_round_checkpoints, [], []
    first, authored = _AppliedPlan(), _AppliedPlan()
    tool_call = {"id": "c1", "type": "function", "function": {"name": "no_such_tool", "arguments": "{}"}}

    def call(model_call):
        seen.append(model_call.context_fit_plan)
        if len(seen) == 1:  # round 1 applies a plan, answers with a tool call, and leaves an authored view for round 2
            model_call.context_fit_plan, model_call.tools._ctx._authored_memory_plan = first, authored
            return {"role": "assistant", "content": "", "tool_calls": [tool_call]}, 0.0, model_call.active_context_mode
        return {"role": "assistant", "content": "done"}, 0.0, model_call.active_context_mode

    def checkpoints(**kwargs):
        if kwargs["round_idx"] == 2 and not yielded:
            yielded.append(True)
            raise model_wait.ModelWaitInterrupted(reason)
        return inject(**kwargs)

    monkeypatch.setattr(loop, "_call_round_model", call)
    monkeypatch.setattr(loop, "_inject_round_checkpoints", checkpoints)
    result, _usage, _trace = loop.run_llm_loop(
        **_loop_kwargs(tmp_path, ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path), [], llm=_Answering()))
    assert result == "done" and yielded == [True] and len(seen) == 2
    assert seen[0] is None and seen[1] is authored  # round 2's bound view, not round 1's finished call


@pytest.mark.parametrize("initial_pin, expect_pinned_field", [
    ("account-a", "account-a"),
    ("", None),
])
def test_wait_card_keeps_refused_pin_while_polling_newly_saved_pin(
        live_wait, monkeypatch, initial_pin, expect_pinned_field):
    """Changing Settings from pin A (or Auto) to pin B while a call is in flight must not mislabel the wait card
    with B, while catalog polling still inspects live B."""
    _root, gateway, client, _owner, events, _decide = live_wait
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": initial_pin}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    from ouroboros import config
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    gateway.results = [result(outcome="failed", problem={"code": "subscription_window_exhausted", "message": "quota"}), result()]
    gateway.dispatch = ["not_started", "response_received"]

    orig_create = gateway.create_model_operation

    def move_pin_in_flight(*args, **kwargs):
        res = orig_create(*args, **kwargs)
        if len(gateway.accepted_operations) == 1:
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
        return res

    monkeypatch.setattr(gateway, "create_model_operation", move_pin_in_flight)
    polls = []

    def catalog(source, profile=None, **kwargs):
        polls.append(profile)
        return {"source": source, "credentialProfileId": profile or "account-b",
                "models": [{"id": "exact-model"}]}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    client.chat([], MODEL, model_role="light")
    drained = []
    while not events.empty():
        drained.append(events.get_nowait())
    wait_rows = [ev for ev in drained if ev.get("type") == "task_model_wait" and ev.get("state") == "waiting"]
    assert wait_rows
    card = wait_rows[0]
    assert card.get("pinned_credential_profile_id") == expect_pinned_field
    if initial_pin:
        assert card["credential_profile_id"] == "account-a"
    assert polls == ["account-b"] or (not polls and any(ev.get("resolution") == "route_moved" for ev in drained))
    assert gateway.uploads[-1][0]["account"] == {"mode": "pin", "profileId": "account-b"}


def test_inherited_supervisor_wait_polls_live_followed_pin_not_obsolete_pin(live_wait, monkeypatch):
    """A follows_role supervisor whose request went out on inherited pin A while Main moved to B on the same model
    must poll live B rather than looping on obsolete A."""
    from ouroboros.llm_claudexor import ClaudexorModelError
    from tests.test_subscription_send_binding import ROLE, TASK

    _root, _gateway, client, owner, events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    from ouroboros import config
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    owner.tool_context = SimpleNamespace(
        task_metadata=TASK["task_metadata"],
        route_choice={"kind": "explicit", "source": "switch_model"},
    )
    polls = []

    def catalog(source, profile=None, **kwargs):
        polls.append(profile)
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if profile == "account-b" else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    error = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
    )
    error.status_code = 429
    error.provider_response_received = True
    error.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    error.model_role_route = {"role": ROLE, "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    error.requested_profile = "account-a"
    owner.wait(client, error, {"model": MODEL, "model_role": ROLE, "use_local": False, "model_account_override": "account-a"})
    assert polls == ["account-b"]
    drained = []
    while not events.empty():
        drained.append(events.get_nowait())
    waiting = [ev for ev in drained if ev.get("type") == "task_model_wait" and ev.get("state") == "waiting"]
    assert waiting and waiting[0]["credential_profile_id"] == "account-a"
    assert waiting[0]["pinned_credential_profile_id"] == "account-a"


def test_wait_card_prefers_physical_requested_profile_over_preliminary_route_projection(live_wait, monkeypatch):
    """If Settings changed A->B between route_projection and transport dispatch, the card reflects B consistently."""
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, events, _decide = live_wait
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    from ouroboros import config
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_catalog",
                        lambda source, profile=None, **k: {"source": source, "credentialProfileId": profile, "models": [{"id": "exact-model"}]})
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    error = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-b"},
    )
    error.status_code = 429
    error.provider_response_received = True
    error.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    error.model_role_route = {"role": "light", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    error.requested_profile = "account-b"
    owner.wait(client, error, {"model": MODEL, "model_role": "light", "use_local": False})
    drained = []
    while not events.empty():
        drained.append(events.get_nowait())
    waiting = [ev for ev in drained if ev.get("type") == "task_model_wait" and ev.get("state") == "waiting"]
    assert waiting and waiting[0]["credential_profile_id"] == "account-b"
    assert waiting[0]["pinned_credential_profile_id"] == "account-b"


def test_main_second_quota_wait_after_reprepare_polls_newly_saved_pin(live_wait, monkeypatch):
    """After replacement_account materializes Main's Settings pin A for retry 2, a Settings move A->B during call 2
    must still poll live B on the second quota wait (not obsolete A), while explicit wait-card overrides stay pinned."""
    from ouroboros.failure_classification import replacement_account
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    from ouroboros import config
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    tool_ctx = SimpleNamespace(task_metadata={}, route_choice={"kind": "explicit", "source": "switch_model"})
    owner.tool_context = tool_ctx
    call = SimpleNamespace(
        model_role="main", active_model=MODEL, active_use_local=False,
        tools=SimpleNamespace(_ctx=tool_ctx), accumulated_usage={}, round_idx=1, checked_account=None,
    )
    with model_wait.operation_wait_scope(owner):
        materialized = replacement_account(call, "main", None, (MODEL, False))
    assert materialized == "account-a"
    assert getattr(materialized, "settings_binding", None) == (MODEL, False, "account-a")

    # Settings moves A->B while call 2 (sent with materialized "account-a") is in flight and hits quota.
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    polls = []

    def catalog(source, profile=None, **kwargs):
        polls.append(profile)
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if profile == "account-b" else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    error = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
    )
    error.status_code = 429
    error.provider_response_received = True
    error.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    error.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    error.requested_profile = "account-a"
    owner.wait(client, error, {"model": MODEL, "model_role": "main", "use_local": False, "model_account_override": materialized})
    assert polls == ["account-b"]
    drained = []
    while not events.empty():
        drained.append(events.get_nowait())
    waiting = [ev for ev in drained if ev.get("type") == "task_model_wait" and ev.get("state") == "waiting"]
    assert waiting and waiting[0]["credential_profile_id"] == "account-a"
    assert waiting[0]["pinned_credential_profile_id"] == "account-a"


def test_fallback_walk_checked_account_preserves_settings_provenance_for_wait_polling(live_wait, monkeypatch):
    """When the fallback walk supplies checked_account='account-a' for a Settings-backed fallback role,
    replacement_account keeps Settings provenance so a Settings move A->B during the call polls live B."""
    from ouroboros.failure_classification import replacement_account
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", "openrouter/primary")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"fallback": ["account-a"]}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    from ouroboros import config
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    tool_ctx = SimpleNamespace(task_metadata={}, route_choice={"kind": "following", "role": "main"},
                               active_model="openrouter/primary", active_use_local=False)
    owner.tool_context = tool_ctx
    call = SimpleNamespace(
        model_role="fallback:0", active_model=MODEL, active_use_local=False,
        tools=SimpleNamespace(_ctx=tool_ctx), accumulated_usage={}, round_idx=1, checked_account="account-a",
    )
    with model_wait.operation_wait_scope(owner):
        materialized = replacement_account(call, "fallback:0", None)
    assert materialized == "account-a"
    assert getattr(materialized, "settings_binding", None) == (MODEL, False, "account-a")

    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"fallback": ["account-b"]}))
    polls = []

    def catalog(source, profile=None, **kwargs):
        polls.append(profile)
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if profile == "account-b" else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    error = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
    )
    error.status_code = 429
    error.provider_response_received = True
    error.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    error.model_role_route = {"role": "fallback:0", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    error.requested_profile = "account-a"
    with owner.register_reprepare("fallback:0", lambda kw: kw, owner_model_wake=True):
        owner.wait(client, error, {"model": MODEL, "model_role": "fallback:0", "use_local": False,
                                   "model_account_override": materialized})
    assert polls == ["account-b"]


def test_same_model_different_pin_fallback_wait_does_not_false_wake_route_moved(live_wait, monkeypatch):
    """Main and fallback:0 sharing the same model with different pins (A vs B) must not overwrite Main's watched
    slot baseline with fallback:0's pin B and falsely raise route_moved without any Settings edit."""
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.llm_route_options import settings_pin

    _root, _gateway, client, owner, events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-b"]}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    from ouroboros import config
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    tool_ctx = SimpleNamespace(task_metadata={}, route_choice={"kind": "following", "role": "main"},
                               active_model=MODEL, active_use_local=False)
    owner.tool_context = tool_ctx
    polls = []

    def catalog(source, profile=None, **kwargs):
        polls.append(profile)
        return {"source": source, "credentialProfileId": profile or "", "models": [{"id": "exact-model"}]}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    error = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-b"},
    )
    error.status_code = 429
    error.provider_response_received = True
    error.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    error.model_role_route = {"role": "fallback:0", "model": MODEL, "use_local": False, "credential_profile_id": "account-b"}
    error.requested_profile = "account-b"
    with owner.register_reprepare("fallback:0", lambda kw: kw, owner_model_wake=True):
        owner.wait(client, error, {"model": MODEL, "model_role": "fallback:0", "use_local": False,
                                   "model_account_override": settings_pin("account-b", (MODEL, False, "account-b"))})
    assert polls == ["account-b"]
    drained = []
    while not events.empty():
        drained.append(events.get_nowait())
    resolved = [ev for ev in drained if ev.get("type") == "task_model_wait" and ev.get("state") == "resolved"]
    assert resolved and resolved[-1]["resolution"] == "resource_available"


def test_passive_helper_rebind_preserves_settings_provenance_across_second_wait(live_wait, monkeypatch):
    """After Light passively rebinds from pin A to B on a Settings edit, a later Settings move B->C during call 2
    must still be treated as Settings-derived so wait #2 rebinds/polls C rather than sticking on B."""
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    from ouroboros import config
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    def make_error(pin):
        err = ClaudexorModelError(
            {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
            route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": pin},
        )
        err.status_code = 429
        err.provider_response_received = True
        err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
        err.model_role_route = {"role": "light", "model": MODEL, "use_local": False, "credential_profile_id": pin}
        err.requested_profile = pin
        return err

    # Wait #1: while waiting on A, Settings changes to B -> passive rebind returns kwargs with Settings-tagged "B".
    def move_to_b_on_poll(source, profile=None, **kwargs):
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
        return {"source": source, "credentialProfileId": profile or "", "models": []}

    monkeypatch.setattr(client, "claudexor_model_catalog", move_to_b_on_poll)
    rebound = owner.wait(client, make_error("account-a"), {"model": MODEL, "model_role": "light", "use_local": False})
    assert rebound["model_account_override"] == "account-b"
    assert getattr(rebound["model_account_override"], "settings_binding", None) == (MODEL, False, "account-b")

    # Wait #2: Settings moved B->C while call 2 was in flight -> wait #2 immediately observes C (never stuck on B).
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-c"}))
    polls2 = []
    monkeypatch.setattr(client, "claudexor_model_catalog",
                        lambda source, profile=None, **k: polls2.append(profile) or {"source": source, "credentialProfileId": profile or "", "models": []})
    rebound2 = owner.wait(client, make_error("account-b"), rebound)
    assert rebound2["model_account_override"] == "account-c"
    assert getattr(rebound2["model_account_override"], "settings_binding", None) == (MODEL, False, "account-c")
    assert "account-b" not in polls2


def test_helper_sources_mid_poll_move_rebinds_instead_of_retrying_obsolete_pin(live_wait, monkeypatch):
    """R4-1 / R5-1: Mid-poll Settings moves (during sources() or catalog(), including B->C->B reversals and
    same-account native-model moves) never authorize retrying an obsolete binding."""
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.llm_route_options import settings_pin

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    from ouroboros import config
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)

    def make_err(pin):
        err = ClaudexorModelError(
            {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
            route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": pin},
        )
        err.status_code = 429
        err.provider_response_received = True
        err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
        err.model_role_route = {"role": "light", "model": MODEL, "use_local": False, "credential_profile_id": pin}
        err.requested_profile = pin
        return err

    # Case 1 (R4-1): B->C during claudexor_model_sources(), C admits -> rebinds to C.
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
    polls = []
    monkeypatch.setattr(client, "claudexor_model_sources", lambda **_k: (
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-c"})),
        {"sources": [{"id": "codex", "credentialHarness": "codex"}]},
    )[1])
    monkeypatch.setattr(client, "claudexor_model_catalog", lambda source, profile=None, **k: (
        polls.append(profile),
        {"source": source, "credentialProfileId": profile or "", "models": [{"id": "exact-model"}]},
    )[1])
    out = owner.wait(client, make_err("account-b"), {
        "model": MODEL, "model_role": "light", "use_local": False,
        "model_account_override": settings_pin("account-b", (MODEL, False, "account-b")),
    })
    assert polls == ["account-c"] and out["model_account_override"] == "account-c"

    # Case 2 (R5-1a): initial call (override=None) on B, B->C in sources(), C->B inside C's admitting catalog ->
    # discards C's admission and polls B honestly before resolving resource_available!
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
    polls2 = []
    monkeypatch.setattr(client, "claudexor_model_sources", lambda **_k: (
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-c"})),
        {"sources": [{"id": "codex", "credentialHarness": "codex"}]},
    )[1])

    def catalog_reverts_to_b(source, profile=None, **k):
        polls2.append(profile)
        if profile == "account-c":
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
        return {"source": source, "credentialProfileId": profile or "", "models": [{"id": "exact-model"}]}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog_reverts_to_b)
    out2 = owner.wait(client, make_err("account-b"), {"model": MODEL, "model_role": "light", "use_local": False})
    assert polls2 == ["account-c", "account-b"] and out2["model"] == MODEL

    # Case 3 (R5-1b): rebound call on B, B->C while B's admitting catalog is in flight -> rebinds to C (never B).
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    monkeypatch.setattr(client, "claudexor_model_catalog", lambda source, profile=None, **k: (
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-c"})),
        {"source": source, "credentialProfileId": profile or "", "models": [{"id": "exact-model"}]},
    )[1])
    out3 = owner.wait(client, make_err("account-b"), {
        "model": MODEL, "model_role": "light", "use_local": False,
        "model_account_override": settings_pin("account-b", (MODEL, False, "account-b")),
    })
    assert out3["model_account_override"] == "account-c"

    # Case 4 (R5-1c): same-account native-model change during catalog -> rebinds to newer model (never retries old).
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
    monkeypatch.setattr(client, "claudexor_model_catalog", lambda source, profile=None, **k: (
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "claudexor::codex=newer-model"),
        {"source": source, "credentialProfileId": profile or "", "models": [{"id": "exact-model"}]},
    )[1])
    out4 = owner.wait(client, make_err("account-b"), {
        "model": MODEL, "model_role": "light", "use_local": False,
        "model_account_override": settings_pin("account-b", (MODEL, False, "account-b")),
    })
    assert (out4["model"], out4["model_account_override"]) == ("claudexor::codex=newer-model", "account-b")


@pytest.mark.parametrize("new_model", [
    "claudexor@other::codex=exact-model",
    "claudexor::claude=exact-model",
    "claudexor::codex=newer-model",
])
def test_helper_in_flight_model_or_engine_change_wakes_and_rebinds_instead_of_stalling(live_wait, monkeypatch, new_model):
    """R4-2 / R5-2: A fresh consolidation Light binding (from _light_dispatch_binding, with no private waiter state)
    keeps Settings provenance so an in-flight move to another engine/source/model immediately rebinds."""
    from ouroboros import consolidator
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    from ouroboros import config
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    with model_wait.operation_wait_scope(owner):
        dispatch = consolidator._light_dispatch_binding()
    assert dispatch == {"model": MODEL, "use_local": False, "model_account_override": "account-b"}

    # Move Light in flight before the quota refusal arrives.
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", new_model)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-c"}))
    monkeypatch.setattr(client, "claudexor_model_sources", lambda **_k: pytest.fail("should rebind before polling"))
    monkeypatch.setattr(client, "claudexor_model_catalog", lambda *a, **k: pytest.fail("should rebind before polling"))
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-b"},
    )
    err.status_code = 429
    err.provider_response_received = True
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "light", "model": MODEL, "use_local": False, "credential_profile_id": "account-b"}
    err.requested_profile = "account-b"
    out = owner.wait(client, err, {"model_role": "light", **dispatch})
    assert (out["model"], out["use_local"], out["model_account_override"]) == (new_model, False, "account-c")
    assert getattr(out["model_account_override"], "settings_binding", None) == (new_model, False, "account-c")


def test_concurrent_light_helpers_on_shared_waiter_keep_independent_settings_baselines(live_wait, monkeypatch):
    """R5-3: Two concurrent Light calls sharing one waiter via copy_wait_context() never overwrite each other's
    call-local Settings baseline when Settings moves between call 1's projection and call 1's quota refusal."""
    import threading
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    from ouroboros import config
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources", lambda **_k: pytest.fail("call 1 should rebind without polling"))
    monkeypatch.setattr(client, "claudexor_model_catalog", lambda *a, **k: pytest.fail("call 1 should rebind without polling"))

    new_model = "claudexor@other::codex=new-model"
    call1_started, release_call1 = threading.Event(), threading.Event()
    sends, results = [], {}

    @model_wait.model_waitable()
    def fake_chat(self, *, model, use_local=False, model_role="light", model_account_override=None,
                  model_poll_control=None, wait_for_resources=True, tag="c1"):
        sends.append((tag, model, model_account_override))
        if tag == "c1" and model == MODEL:
            call1_started.set()
            assert release_call1.wait(5)
            err = ClaudexorModelError(
                {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
                route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-b"},
            )
            err.status_code = 429
            err.provider_response_received = True
            err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
            err.requested_profile = "account-b"
            raise err
        return {"content": f"{tag}:{model}:{model_account_override}"}, {}

    with model_wait.operation_wait_scope(owner):
        ctx1, ctx2 = model_wait.copy_wait_context(), model_wait.copy_wait_context()

    def run_call(ctx, tag, model):
        results[tag] = ctx.run(fake_chat, client, model=model, use_local=False, model_role="light", tag=tag)

    t1 = threading.Thread(target=run_call, args=(ctx1, "c1", MODEL))
    t1.start()
    assert call1_started.wait(5)
    # Move Light to another engine/pin and run concurrent call 2 on the SAME waiter to completion.
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", new_model)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-c"}))
    t2 = threading.Thread(target=run_call, args=(ctx2, "c2", new_model))
    t2.start()
    t2.join(5)
    assert not t2.is_alive() and results["c2"][0]["content"].startswith(f"c2:{new_model}:")
    # Now release call 1's quota refusal: it must immediately rebind to (new_model, account-c) with zero stall!
    release_call1.set()
    t1.join(5)
    assert not t1.is_alive()
    assert results["c1"][0]["content"] == f"c1:{new_model}:account-c"
    assert ("c1", new_model, "account-c") in sends


def test_adopted_fallback_does_not_repeat_route_moved_when_configured_fallback_slot_differs(live_wait, monkeypatch):
    """R4-3: An already-adopted explicit fallback:0 acting on MODEL while Settings fallback:0 holds another model
    must wait normally without rewriting fallback_entry and triggering an infinite route_moved redial loop."""
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.llm_route_options import settings_pin

    _root, _gateway, client, owner, events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", "openrouter/primary")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "claudexor::codex=new-model")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"fallback": ["account-a"]}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    from ouroboros import config
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice={"kind": "explicit", "source": "fallback"},
                                         active_model=MODEL, active_use_local=False)
    polls = []
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    monkeypatch.setattr(client, "claudexor_model_catalog",
                        lambda source, profile=None, **k: polls.append(profile) or {
                            "source": source, "credentialProfileId": profile or "", "models": [{"id": "exact-model"}]})
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
    )
    err.status_code = 429
    err.provider_response_received = True
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "fallback:0", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    err.requested_profile = "account-a"
    with owner.register_reprepare("fallback:0", lambda kw: kw, owner_model_wake=True):
        owner.wait(client, err, {"model": MODEL, "model_role": "fallback:0", "use_local": False,
                                 "model_account_override": settings_pin("account-a", (MODEL, False, "account-a"))},
                   after_fallback_walk=True)
    assert polls == ["account-a"]
    drained = []
    while not events.empty():
        drained.append(events.get_nowait())
    resolved = [ev for ev in drained if ev.get("type") == "task_model_wait" and ev.get("state") == "resolved"]
    assert resolved and resolved[-1]["resolution"] == "resource_available"


def test_unmanaged_safety_revalidates_slot_watch_after_catalog_admission(live_wait, monkeypatch):
    """R6-P1-2: Unmanaged Safety passing its account by value revalidates SafetySlotWatch after catalog admission;
    managed Safety and wait-card overrides keep their exclusions."""
    from ouroboros import config, deployment_policy
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.model_slots import SafetySlotWatch, safety_slot_watch

    _root, _gateway, client, owner, events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL_SAFETY", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"safety": "account-b"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    def make_err():
        err = ClaudexorModelError(
            {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
            route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-b"},
        )
        err.status_code = 429
        err.provider_response_received = True
        err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
        err.model_role_route = {"role": "safety", "model": MODEL, "use_local": False, "credential_profile_id": "account-b"}
        err.requested_profile = "account-b"
        return err

    # Case 1: Unmanaged Safety switches to pin C mid-catalog -> route_moved rebinding to C (not resource_available on B).
    def catalog_move(source, profile=None, **k):
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"safety": "account-c"}))
        return {"source": source, "credentialProfileId": profile or "", "models": [{"id": "exact-model"}]}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog_move)
    watch = SafetySlotWatch((MODEL, False, "account-b"))
    with safety_slot_watch(watch):
        out = owner.wait(client, make_err(), {"model": MODEL, "model_role": "safety", "use_local": False,
                                              "model_account_override": "account-b"})
    assert (out["model"], out["use_local"], out["model_account_override"]) == (MODEL, False, "account-c")
    assert watch.binding == (MODEL, False, "account-c")
    drained = []
    while not events.empty():
        drained.append(events.get_nowait())
    resolved = [ev for ev in drained if ev.get("type") == "task_model_wait" and ev.get("state") == "resolved"]
    assert resolved and resolved[-1]["resolution"] == "route_moved"

    # Case 2: Managed Safety keeps its exclusion even when Settings changes mid-catalog.
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"safety": "account-b"}))
    monkeypatch.setattr(deployment_policy, "managed_model_roles", lambda: frozenset({"safety"}))
    out_managed = owner.wait(client, make_err(), {"model": MODEL, "model_role": "safety", "use_local": False,
                                                  "model_account_override": "account-b"})
    assert out_managed["model_account_override"] == "account-b"
    drained.clear()
    while not events.empty():
        drained.append(events.get_nowait())
    resolved = [ev for ev in drained if ev.get("type") == "task_model_wait" and ev.get("state") == "resolved"]
    assert resolved and resolved[-1]["resolution"] == "resource_available"


def test_deferred_fallback_catalog_admission_revalidates_watched_main_slot(live_wait, monkeypatch):
    """R6-P2-1: A deferred fallback:0 wait watching Main wakes route_moved if Main's pin changes during B's catalog lookup."""
    from ouroboros import config, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.llm_route_options import settings_pin

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-b"]}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.following("main"),
                                         active_model=MODEL, active_use_local=False)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    def catalog_moves_main(source, profile=None, **k):
        assert profile == "account-b"
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c", "fallback": ["account-b"]}))
        return {"source": source, "credentialProfileId": profile or "", "models": [{"id": "exact-model"}]}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog_moves_main)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-b"},
    )
    err.status_code = 429
    err.provider_response_received = True
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "fallback:0", "model": MODEL, "use_local": False, "credential_profile_id": "account-b"}
    err.requested_profile = "account-b"
    with owner.register_reprepare("fallback:0", lambda kw: kw, owner_model_wake=True):
        with pytest.raises(model_wait.ModelWaitInterrupted) as woken:
            owner.wait(client, err, {"model": MODEL, "model_role": "fallback:0", "use_local": False,
                                     "model_account_override": settings_pin("account-b", (MODEL, False, "account-b"))},
                       after_fallback_walk=True)
    assert woken.value.control_reason == route_choice.ROUTE_MOVED_WAKE


@pytest.mark.parametrize("role,given", [("light", None), ("safety", "account-a")])
def test_unconfirmed_wait_card_switch_keeps_polling_and_retrying_original_account(live_wait, monkeypatch, role, given):
    """R7-P1: When a wait-card switch saves account B to Settings but mailbox delivery fails (letter proven absent),
    both catalog polling and the recovered retry stay on original account A rather than polling B or sending B."""
    import contextlib
    from ouroboros import config
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.model_slots import SafetySlotWatch, safety_slot_watch

    _root, _gateway, client, owner, _events, _decide = live_wait
    env_key = "OUROBOROS_MODEL_SAFETY" if role == "safety" else "OUROBOROS_MODEL_LIGHT"
    monkeypatch.setenv(env_key, MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({role: "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    polls = []
    def catalog(source, profile=None, **k):
        polls.append(profile)
        # Poll 1: A admits -> triggers unconfirmed switch saving B; Poll 2: only B would admit (A still down); Poll 3: A recovers.
        admitted = (profile == "account-b") or (profile == "account-a" and len(polls) != 2)
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if admitted else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish
    injected = [False]

    def publish_with_unconfirmed_switch(row, **kw):
        if kw.get("resolution") == "resource_available" and not injected[0]:
            injected[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({role: "account-b"}))
            return {**row, "state": "waiting", "saved_request_id": "req-sw", "_mail_write_unconfirmed": "req-sw",
                    "pending_action": {"request_id": "req-sw", "action": "switch", "model": MODEL,
                                       "use_local": False, "credential_profile_id": "account-b"}}
        return orig_publish(row, **kw)

    monkeypatch.setattr(owner, "_publish", publish_with_unconfirmed_switch)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
    )
    err.status_code = 429
    err.provider_response_received = True
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": role, "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    err.requested_profile = "account-a"
    kwargs = {"model": MODEL, "model_role": role, "use_local": False, **({"model_account_override": given} if given is not None else {})}
    ctx_mgr = safety_slot_watch(SafetySlotWatch((MODEL, False, "account-a"))) if role == "safety" else contextlib.nullcontext()
    with ctx_mgr:
        out = owner.wait(client, err, kwargs)
    # Every poll must query account-a (never account-b even when only B admits on poll 2), and retry stays on account-a!
    assert polls == ["account-a", "account-a", "account-a"]
    assert out["model_account_override"] == "account-a"


@pytest.mark.parametrize("saved_model", [MODEL, "claudexor::gemini=gemini-3"])
def test_r26_consecutive_refusals_preserve_unconfirmed_switch_exclusion(live_wait, monkeypatch, saved_model):
    """R26-P1: Across consecutive quota refusals on a recovered verified retry while an unconfirmed wait-card switch
    (Codex B or Gemini B) still stands in Settings, the second wait inherits ignored_slot so it resolves via catalog
    admission for A (A -> A -> A, never B), while a genuine independent move to C still rebinds to C."""
    from ouroboros import config, llm_claudexor, llm_route_options
    from ouroboros.llm_claudexor import ClaudexorModelError

    assert llm_route_options._same_route_dest((), ()) is True
    assert llm_route_options._same_route_dest((), (MODEL, False)) is False

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    polls, resolutions, sent = [], [], []
    injected = [False]

    def catalog(source, profile=None, **k):
        polls.append(profile)
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if profile == "account-a" else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish

    def publish_hook(row, **kw):
        res = kw.get("resolution")
        if res == "resource_available" and not injected[0]:
            injected[0] = True
            monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", saved_model)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
            return {**row, "state": "waiting", "saved_request_id": "req-r26", "_mail_write_unconfirmed": "req-r26",
                    "pending_action": {"request_id": "req-r26", "action": "switch", "model": saved_model,
                                       "use_local": False, "credential_profile_id": "account-b"}}
        if res:
            resolutions.append(res)
        return orig_publish(row, **kw)

    monkeypatch.setattr(owner, "_publish", publish_hook)

    def fake_chat_claudexor(target, messages, tools, **parameters):
        req = llm_claudexor._request(target, messages, tools, parameters)
        sent.append((target["usage_model"], req["account"]))
        if len(sent) <= 2:
            err = ClaudexorModelError(
                {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
                route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"})
            err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
            err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
            raise err
        return {"role": "assistant", "content": "ok"}, {"prompt_tokens": 1, "completion_tokens": 1}

    monkeypatch.setattr(llm_claudexor, "chat_claudexor", fake_chat_claudexor)
    with model_wait.operation_wait_scope(owner):
        msg, _usage = client.chat([{"role": "user", "content": "hi"}], model=MODEL, model_role="light")
    assert msg["content"] == "ok"
    assert sent == [
        (MODEL, {"mode": "pin", "profileId": "account-a"}),
        (MODEL, {"mode": "pin", "profileId": "account-a"}),
        (MODEL, {"mode": "pin", "profileId": "account-a"}),
    ]
    assert resolutions == ["resource_available", "resource_available"]
    assert polls and set(polls) == {"account-a"}

    # Genuine independent move to C during the second wait still rebinds to C!
    sent_c, res_c, moved_c = [], [], [False]
    injected_c = [False]

    def publish_move_c(row, **kw):
        res = kw.get("resolution")
        if res == "resource_available" and not injected_c[0]:
            injected_c[0] = True
            monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", saved_model)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
            return {**row, "state": "waiting", "saved_request_id": "req-r26-c", "_mail_write_unconfirmed": "req-r26-c",
                    "pending_action": {"request_id": "req-r26-c", "action": "switch", "model": saved_model,
                                       "use_local": False, "credential_profile_id": "account-b"}}
        if not res and len(sent_c) == 2 and not moved_c[0]:
            moved_c[0] = True
            monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-c"}))
        if res:
            res_c.append(res)
        return orig_publish(row, **kw)

    monkeypatch.setattr(owner, "_publish", publish_move_c)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-a"}))

    def fake_chat_move_c(target, messages, tools, **parameters):
        req = llm_claudexor._request(target, messages, tools, parameters)
        sent_c.append((target["usage_model"], req["account"]))
        if len(sent_c) <= 2:
            err = ClaudexorModelError(
                {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
                route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"})
            err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
            err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
            raise err
        return {"role": "assistant", "content": "ok-c"}, {"prompt_tokens": 1, "completion_tokens": 1}

    monkeypatch.setattr(llm_claudexor, "chat_claudexor", fake_chat_move_c)
    with model_wait.operation_wait_scope(owner):
        msg_c, _usage = client.chat([{"role": "user", "content": "hi"}], model=MODEL, model_role="light")
    assert msg_c["content"] == "ok-c"
    assert sent_c == [
        (MODEL, {"mode": "pin", "profileId": "account-a"}),
        (MODEL, {"mode": "pin", "profileId": "account-a"}),
        (MODEL, {"mode": "pin", "profileId": "account-c"}),
    ]
    assert res_c == ["resource_available", "route_moved"]


def test_pre_send_control_interrupt_preserves_projected_model_role_route(live_wait, monkeypatch):
    """R7-P2: A pre-send control_reason() interruption raises ModelWaitInterrupted with model_role_route intact and zero sends."""
    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
    monkeypatch.setattr(owner, "control_reason", lambda **_k: "finalize_requested")
    sends = []

    @model_wait.model_waitable()
    def send(self, *, model, use_local=False, model_role="light", model_account_override=None,
             model_poll_control=None, wait_for_resources=True):
        sends.append((model, model_account_override))
        return {"content": "never"}, {}

    with model_wait.operation_wait_scope(owner):
        with pytest.raises(model_wait.ModelWaitInterrupted) as interrupted:
            send(client, model=MODEL, use_local=False, model_role="light")
    assert interrupted.value.control_reason == "finalize_requested"
    assert interrupted.value.model_role_route == {
        "role": "light", "model": MODEL, "use_local": False, "credential_profile_id": "account-b",
    }
    assert sends == []


def test_unconfirmed_switch_verified_retry_survives_reprepare_checked_fallback_and_deferred_main(live_wait, monkeypatch):
    """R8-P1: After an unconfirmed saved switch writes B to Settings and A recovers via catalog,
    Main's second quota wait, a checked fallback, and a deferred Main retry all keep A through reprepare and send_account."""
    from ouroboros import config, failure_classification, llm_substitution, model_slots, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.llm_route_options import settings_pin

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    target = {"source": "codex", "model": MODEL, "resolved_model": "exact-model"}

    for scenario, role, checked in (
        ("main_second_wait", "main", settings_pin("account-a", (MODEL, False, "account-a"))),
        ("checked_fallback", "fallback:0", "account-a"),
        ("deferred_main", "main", None),
    ):
        monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", MODEL)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-a"]}))
        polls = []
        monkeypatch.setattr(client, "claudexor_model_catalog",
                            lambda source, profile=None, _p=polls, **k: _p.append(profile) or {
                                "source": source, "credentialProfileId": profile or "",
                                "models": [{"id": "exact-model"}] if (profile == "account-b" or len(_p) != 2) else []})
        orig_publish = owner._publish
        injected = [False]

        def publish_unconfirmed(row, _orig=orig_publish, _inj=injected, _role=role, **kw):
            if kw.get("resolution") == "resource_available" and not _inj[0]:
                _inj[0] = True
                if _role == "fallback:0":
                    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-b"]}))
                else:
                    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b", "fallback": ["account-a"]}))
                return {**row, "state": "waiting", "saved_request_id": "req-sw", "_mail_write_unconfirmed": "req-sw",
                        "pending_action": {"request_id": "req-sw", "action": "switch", "model": MODEL,
                                           "use_local": False, "credential_profile_id": "account-b"}}
            return _orig(row, **kw)

        monkeypatch.setattr(owner, "_publish", publish_unconfirmed)
        err = ClaudexorModelError(
            {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
            route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
        )
        err.status_code = 429
        err.provider_response_received = True
        err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
        err.model_role_route = {"role": role, "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
        err.requested_profile = "account-a"
        owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                             active_model=MODEL, active_use_local=False)
        wait_kw = {"model": MODEL, "model_role": role, "use_local": False,
                   **({"model_account_override": checked} if checked is not None else {})}
        out = owner.wait(client, err, wait_kw)
        monkeypatch.setattr(owner, "_publish", orig_publish)
        assert polls == ["account-a", "account-a", "account-a"], scenario
        assert out["model_account_override"] == "account-a" and getattr(out["model_account_override"], "verified_retry", False), scenario

        with model_wait.operation_wait_scope(owner):
            if scenario == "deferred_main":
                _, acct = model_slots.prepared_model_binding(
                    {"model_role": role, "task_metadata": {}}, overrides=owner.overrides, send_route=(MODEL, False))
                if acct is None and getattr(out.get("model_account_override"), "verified_retry", False):
                    acct = out["model_account_override"]
                kept_checked = failure_classification.unheld_account(
                    owner.tool_context, role, (MODEL, False), acct, failure_classification.RecoveryRoutes({}, 1))
                retry_call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=kept_checked,
                                             active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1,
                                             defer_resource_wait=False)
                opts = failure_classification.continuation_send_options(retry_call, role, None, ordinary=True)
                selected_pin = opts["model_account_override"]
            else:
                call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=checked,
                                       active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
                selected_pin = failure_classification.replacement_account(
                    call, role, out["model_account_override"], (MODEL, False))
            wire_account, _ = llm_substitution.send_account(
                target, [], {"model_role": role, "model_account_override": selected_pin})
            assert wire_account == {"mode": "pin", "profileId": "account-a"}, (scenario, wire_account)


def test_explicit_main_wait_detects_early_unconfirmed_switch_before_first_catalog_poll(live_wait, monkeypatch):
    """R8-P2: On an explicit Main wait (no followed-slot wake), an unconfirmed saved switch to unavailable B that
    lands before the first catalog poll is detected from the canonical wait row so poll #1 checks A and recovers."""
    from ouroboros import config, failure_classification, llm_substitution, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    polls = []
    def catalog(source, profile=None, **k):
        polls.append(profile)
        assert len(polls) <= 2, f"explicit Main wait kept polling wrong account: {polls}"
        # A is continuously available; B is continuously unavailable.
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if profile == "account-a" else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish
    planted = [False]

    def publish_then_save_early_unconfirmed(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and not planted[0]:
            planted[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "saved_request_id": "req-early", "_mail_write_unconfirmed": "req-early",
                "pending_action": {"request_id": "req-early", "action": "switch", "model": MODEL,
                                   "use_local": False, "credential_profile_id": "account-b"}})
        return res

    monkeypatch.setattr(owner, "_publish", publish_then_save_early_unconfirmed)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
    )
    err.status_code = 429
    err.provider_response_received = True
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    err.requested_profile = "account-a"
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    out = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False})
    assert polls == ["account-a"]
    assert out["model_account_override"] == "account-a" and getattr(out["model_account_override"], "verified_retry", False)
    with model_wait.operation_wait_scope(owner):
        call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account="account-a",
                               active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
        pin = failure_classification.replacement_account(call, "main", out["model_account_override"], (MODEL, False))
        wire_account, _ = llm_substitution.send_account(
            {"source": "codex", "model": MODEL, "resolved_model": "exact-model"}, [],
            {"model_role": "main", "model_account_override": pin})
        assert wire_account == {"mode": "pin", "profileId": "account-a"}


@pytest.mark.parametrize("orig_pin,unconfirmed_model,unconfirmed_pin,expected_wire", [
    ("account-a", "claudexor::claude=claude-opus-5-6", "claude-b", {"mode": "pin", "profileId": "account-a"}),
    ("account-a", "claudexor@other::codex=exact-model", "other-b", {"mode": "pin", "profileId": "account-a"}),
    ("", "claudexor::claude=claude-opus-5-6", "claude-b", {"mode": "auto"}),
])
def test_deferred_following_main_verified_retry_survives_bind_send_across_source_engine_and_auto(
        live_wait, monkeypatch, tmp_path, orig_pin, unconfirmed_model, unconfirmed_pin, expected_wire):
    """R9-P1: Deferred following-Main retry preserves its verified account (pinned or Auto) through real bind_send,
    continuation_send_options, and send_account even when an unconfirmed switch saved another source or engine."""
    from ouroboros import config, failure_classification, llm_substitution, model_slots, route_choice, window_learning
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": orig_pin} if orig_pin else {}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    polls = []
    monkeypatch.setattr(client, "claudexor_model_catalog",
                        lambda source, profile=None, **k: polls.append(profile) or {
                            "source": source, "credentialProfileId": profile or "auto-a",
                            "models": [{"id": "exact-model"}]})
    orig_publish = owner._publish
    injected = [False]

    def publish_unconfirmed(row, **kw):
        if kw.get("resolution") == "resource_available" and not injected[0]:
            injected[0] = True
            monkeypatch.setenv("OUROBOROS_MODEL", unconfirmed_model)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": unconfirmed_pin}))
            return {**row, "state": "waiting", "saved_request_id": "req-sw", "_mail_write_unconfirmed": "req-sw",
                    "pending_action": {"request_id": "req-sw", "action": "switch", "model": unconfirmed_model,
                                       "use_local": False, "credential_profile_id": unconfirmed_pin}}
        return orig_publish(row, **kw)

    monkeypatch.setattr(owner, "_publish", publish_unconfirmed)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": orig_pin or "auto-a"},
    )
    err.status_code = 429
    err.provider_response_received = True
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": orig_pin}
    err.requested_profile = orig_pin
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.following("main"),
                                         active_model=MODEL, active_use_local=False)
    out = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False})
    monkeypatch.setattr(owner, "_publish", orig_publish)
    assert polls == [orig_pin or None, orig_pin or None]
    assert out["model_account_override"] == orig_pin and getattr(out["model_account_override"], "verified_retry", False)

    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    with model_wait.operation_wait_scope(owner):
        _, acct = model_slots.prepared_model_binding(
            {"model_role": "main", "task_metadata": {}}, overrides=owner.overrides, send_route=(MODEL, False))
        if acct is None and getattr(out.get("model_account_override"), "verified_retry", False):
            acct = out["model_account_override"]
        kept = failure_classification.unheld_account(
            owner.tool_context, "main", (MODEL, False), acct, failure_classification.RecoveryRoutes({}, 1))
        retry_call = SimpleNamespace(model_role="main", active_model=MODEL, active_use_local=False,
                                     tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=kept,
                                     accumulated_usage={}, round_idx=1, task_id="t-def", task_type="task",
                                     drive_logs=logs, event_queue=None, defer_resource_wait=False)
        role, bound_acct = window_learning.bind_send(retry_call, None)
        assert role == "main" and bound_acct == orig_pin
        opts = failure_classification.continuation_send_options(retry_call, role, bound_acct, ordinary=False)
        assert not getattr(retry_call.checked_account, "verified_retry", False)
        wire, _ = llm_substitution.send_account(
            {"source": "codex", "model": MODEL, "resolved_model": "exact-model"}, [],
            {"model_role": "main", "model_account_override": opts["model_account_override"]})
        assert wire == expected_wire
        # While Settings still holds the excluded unapplied switch, bind_send keeps orig_pin instead of adopting it.
        assert window_learning.bind_send(retry_call, None)[1] == orig_pin
        # Control: once Settings moves to an independent non-excluded route, bind_send raises ROUTE_MOVED_WAKE.
        monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=gemini-independent")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-ind"}))
        with pytest.raises(model_wait.ModelWaitInterrupted) as woken:
            window_learning.bind_send(retry_call, None)
        assert woken.value.control_reason == route_choice.ROUTE_MOVED_WAKE


def test_first_catalog_poll_handles_unconfirmed_save_racing_between_row_read_and_settings_read(live_wait, monkeypatch):
    """R9-P2: Even if an unconfirmed switch saves B to Settings and marks the canonical row right between the first
    row read and the Settings read, select_poll_pin still polls A on poll #1 with zero B polls and zero backoff stall."""
    from ouroboros import config, llm_route_options, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    polls = []
    monkeypatch.setattr(client, "claudexor_model_catalog",
                        lambda source, profile=None, **k: polls.append(profile) or {
                            "source": source, "credentialProfileId": profile or "",
                            "models": [{"id": "exact-model"}] if profile == "account-a" else []})

    orig_wait_poll = llm_route_options.wait_poll_pin
    raced = [False]

    def race_before_settings_read(watched_role, from_settings, model, use_local, given, account_intent, ignored_slot=()):
        # Inject the unconfirmed switch AFTER select_poll_pin's first canonical-row read, right before Settings is read!
        if not raced[0] and not ignored_slot and owner.waits:
            raced[0] = True
            wid = next(iter(owner.waits))
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
            owner.mutate_row(wid, lambda prev: {
                **(prev or {}), "saved_request_id": "req-race", "_mail_write_unconfirmed": "req-race",
                "pending_action": {"request_id": "req-race", "action": "switch", "model": MODEL,
                                   "use_local": False, "credential_profile_id": "account-b"}})
        return orig_wait_poll(watched_role, from_settings, model, use_local, given, account_intent, ignored_slot)

    monkeypatch.setattr(llm_route_options, "wait_poll_pin", race_before_settings_read)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
    )
    err.status_code = 429
    err.provider_response_received = True
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    err.requested_profile = "account-a"
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    out = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False})
    assert raced == [True]
    assert polls == ["account-a"]
    assert out["model_account_override"] == "account-a" and getattr(out["model_account_override"], "verified_retry", False)


def test_main_settings_save_marker_keeps_polling_and_retrying_original_account(live_wait, monkeypatch):
    """R10-P1: While _main_settings_save_request_id stands on the canonical wait row (pre-commit save window or
    rolled-back receipt), explicit Main keeps polling A (never resolves on B) and sends A on recovery."""
    from ouroboros import config, failure_classification, llm_substitution, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    polls = []
    def catalog(source, profile=None, **k):
        polls.append(profile)
        # Poll 1: only B would admit (A still down); Poll 2: A recovers.
        admitted = (profile == "account-b") or (profile == "account-a" and len(polls) >= 2)
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if admitted else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish
    planted = [False]

    def plant_rolled_back_main_save(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and not planted[0]:
            planted[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "_main_settings_save_request_id": "req-rolled-back",
                "_main_settings_save_binding": [MODEL, False, "account-b"]})
        return res

    monkeypatch.setattr(owner, "_publish", plant_rolled_back_main_save)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
    )
    err.status_code = 429
    err.provider_response_received = True
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    err.requested_profile = "account-a"
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    out = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False})
    assert polls == ["account-a", "account-a"]
    assert out["model_account_override"] == "account-a" and getattr(out["model_account_override"], "verified_retry", False)
    with model_wait.operation_wait_scope(owner):
        call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account="account-a",
                               active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
        pin = failure_classification.replacement_account(call, "main", out["model_account_override"], (MODEL, False))
        wire, _ = llm_substitution.send_account(
            {"source": "codex", "model": MODEL, "resolved_model": "exact-model"}, [],
            {"model_role": "main", "model_account_override": pin})
        assert wire == {"mode": "pin", "profileId": "account-a"}


@pytest.mark.parametrize("following", [False, True])
def test_r27_inherited_exclusion_does_not_mask_newer_rolled_back_main_save(live_wait, monkeypatch, following):
    """R27-P1-1: On consecutive Main quota refusals, when wait #1 carried an unconfirmed switch B and wait #2 acquires
    a newer rolled-back Main save C, wait #2 reconciles C ahead of inherited B (both explicit and following Main),
    resolving via resource_available on A (A -> A -> A, never polling/sending C or waking route_moved)."""
    from ouroboros import config, failure_classification, llm_route_options, llm_substitution, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    polls = []

    def catalog(source, profile=None, **k):
        polls.append(profile)
        admitted = (profile == "account-c") or (profile == "account-a" and len(polls) >= 2)
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if admitted else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish
    planted, resolutions = [False], []

    def plant_newer_rollback(row, **kw):
        res = orig_publish(row, **kw)
        if kw.get("resolution"):
            resolutions.append(kw["resolution"])
        if not kw.get("resolution") and not planted[0]:
            planted[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "_main_settings_save_request_id": "req-rolled-back-c",
                "_main_settings_save_binding": [MODEL, False, "account-c"]})
        return res

    monkeypatch.setattr(owner, "_publish", plant_newer_rollback)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
    )
    err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    owner.tool_context = SimpleNamespace(
        task_metadata={},
        route_choice=route_choice.following("main") if following else route_choice.explicit("switch_model"),
        active_model=MODEL, active_use_local=False)
    inherited_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", MODEL, False, "account-b"))
    with owner.register_reprepare("main", lambda kw: kw, owner_model_wake=True):
        out = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False,
                                       "model_account_override": inherited_a})
    assert polls == ["account-a", "account-a"]
    assert resolutions == ["resource_available"]
    assert str(out["model_account_override"]) == "account-a"
    assert getattr(out["model_account_override"], "verified_retry", False) is True
    slots = llm_route_options.exclusion_slots(getattr(out["model_account_override"], "ignored_slot", ()))
    assert ("main", MODEL, False, "account-c") in slots and ("main", MODEL, False, "account-b") in slots
    with model_wait.operation_wait_scope(owner):
        call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account="account-a",
                               active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
        pin = failure_classification.replacement_account(call, "main", out["model_account_override"], (MODEL, False))
        wire, _ = llm_substitution.send_account(
            {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}, [],
            {"model_role": "main", "model_account_override": pin})
        assert wire == {"mode": "pin", "profileId": "account-a"}


@pytest.mark.parametrize("following", [False, True])
def test_r28_late_main_rollback_and_armed_save_reconcile_with_inherited_exclusion(live_wait, monkeypatch, following):
    """R28-P1-1 & R28-P1-2: With inherited exclusion B on Main (both explicit and following with owner_model_wake=True):
    (1) A late rolled-back Main save C committed right before closing _publish() replaces B at atomic closure so the
    retry sends A (never C); (2) An armed C marker planted while Settings still holds B preserves B's protection during
    route watching and polling (polls A, never B, no premature route_moved); (3) Manual Retry on a fixed account
    unwraps verified_retry cleanly."""
    from ouroboros import config, failure_classification, llm_route_options, llm_substitution, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    def quota_err():
        err = ClaudexorModelError(
            {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
            route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
        )
        err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
        err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
        err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
        return err

    owner.tool_context = SimpleNamespace(
        task_metadata={},
        route_choice=route_choice.following("main") if following else route_choice.explicit("switch_model"),
        active_model=MODEL, active_use_local=False)
    inherited_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", MODEL, False, "account-b"))
    orig_publish = owner._publish

    # 1. R28-P1-1: Late rollback C commits immediately before closing _publish() after A's catalog admission.
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    polls_late, res_late = [], []
    monkeypatch.setattr(client, "claudexor_model_catalog", lambda source, profile=None, **k: (
        polls_late.append(profile) or {"source": source, "credentialProfileId": profile or "",
                                       "models": [{"id": "exact-model"}] if profile == "account-a" else []}))

    def publish_late_rollback(row, **kw):
        if kw.get("resolution") == "resource_available":
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "_main_settings_save_request_id": "req-late-c",
                "_main_settings_save_binding": [MODEL, False, "account-c"]})
            res_late.append("resource_available")
        return orig_publish(row, **kw)

    monkeypatch.setattr(owner, "_publish", publish_late_rollback)
    with owner.register_reprepare("main", lambda kw: kw, owner_model_wake=True):
        out_late = owner.wait(client, quota_err(), {"model": MODEL, "model_role": "main", "use_local": False,
                                                    "model_account_override": inherited_a})
    assert polls_late == ["account-a"] and res_late == ["resource_available"]
    slots_late = llm_route_options.exclusion_slots(getattr(out_late["model_account_override"], "ignored_slot", ()))
    assert ("main", MODEL, False, "account-c") in slots_late and ("main", MODEL, False, "account-b") in slots_late
    with model_wait.operation_wait_scope(owner):
        call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account="account-a",
                               active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
        pin = failure_classification.replacement_account(call, "main", out_late["model_account_override"], (MODEL, False))
        wire, _ = llm_substitution.send_account(
            {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}, [],
            {"model_role": "main", "model_account_override": pin})
        assert wire == {"mode": "pin", "profileId": "account-a"}

    # 2. R28-P1-2: Armed C marker planted BEFORE Settings commits (Settings still holds inherited B).
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    polls_arm, res_arm, armed = [], [], [False]
    monkeypatch.setattr(client, "claudexor_model_catalog", lambda source, profile=None, **k: (
        polls_arm.append(profile) or {"source": source, "credentialProfileId": profile or "",
                                      "models": [{"id": "exact-model"}] if (profile == "account-b" or (profile == "account-a" and len(polls_arm) >= 2)) else []}))

    def publish_armed_c(row, **kw):
        out = orig_publish(row, **kw)
        if kw.get("resolution"):
            res_arm.append(kw["resolution"])
        if not kw.get("resolution") and not armed[0]:
            armed[0] = True
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "_main_settings_save_request_id": "req-armed-c",
                "_main_settings_save_binding": [MODEL, False, "account-c"]})
        return out

    monkeypatch.setattr(owner, "_publish", publish_armed_c)
    with owner.register_reprepare("main", lambda kw: kw, owner_model_wake=True):
        out_arm = owner.wait(client, quota_err(), {"model": MODEL, "model_role": "main", "use_local": False,
                                                   "model_account_override": inherited_a})
    assert polls_arm == ["account-a", "account-a"] and res_arm == ["resource_available"]
    slots_arm = llm_route_options.exclusion_slots(getattr(out_arm["model_account_override"], "ignored_slot", ()))
    assert ("main", MODEL, False, "account-b") in slots_arm and ("main", MODEL, False, "account-c") in slots_arm
    with model_wait.operation_wait_scope(owner):
        call2 = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account="account-a",
                                active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
        pin2 = failure_classification.replacement_account(call2, "main", out_arm["model_account_override"], (MODEL, False))
        wire2, _ = llm_substitution.send_account(
            {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}, [],
            {"model_role": "main", "model_account_override": pin2})
        assert wire2 == {"mode": "pin", "profileId": "account-a"}

    # 3. Bonus: manual_retry_kwargs unwraps verified_retry on a fixed-account call.
    fixed_v = llm_route_options.settings_pin("fixed", None, verified_retry=True, ignored_slot=("light", MODEL, False, "account-b"))
    unwrapped = llm_route_options.manual_retry_kwargs(
        owner, "light", "light", False, {"model": MODEL, "use_local": False, "model_account_override": fixed_v},
        "fixed", (), {})
    assert type(unwrapped["model_account_override"]) is str and unwrapped["model_account_override"] == "fixed"


def test_r29_second_unconfirmed_switch_racing_snapshot_never_exposes_inherited_b(live_wait, monkeypatch):
    """R29-P1-1: When a second unconfirmed switch C lands immediately after route_settings_view() pins inherited B
    inside confirm_catalog_retry() or select_poll_pin(), restarting with a fresh snapshot + dual exclusion keeps
    both Light and following Main on A (A -> A -> A, never B or premature route_moved)."""
    from ouroboros import llm_route_options, route_choice

    _root, _gateway, _client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    orig_view = route_choice.route_settings_view

    for role in ("light", "main"):
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({role: "account-b"}))
        wait_id = f"w-r29-{role}"
        row = {"wait_id": wait_id, "task_attempt": owner.attempt, "role": role, "model": MODEL, "state": "waiting",
               "auto_continue": True, **({"model_wait_owner_id": owner.owner_id} if owner.owner_id else {})}
        owner.waits[wait_id] = row
        owner._publish(row)
        owner.tool_context = SimpleNamespace(
            task_metadata={},
            route_choice=route_choice.following("main") if role == "main" else route_choice.explicit("switch_model"),
            active_model=MODEL, active_use_local=False)
        watch_state = {"model": MODEL, "use_local": False, "round_wake": role == "main",
                       "slot_entry": (role, (MODEL, False, "account-a")), "fallback_entry": None, "connection_entry": None}
        injected = [False]

        def view_and_inject_c():
            res = orig_view()
            if not injected[0]:
                injected[0] = True
                monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({role: "account-c"}))
                owner.mutate_row(wait_id, lambda prev: {
                    **(prev or row), "saved_request_id": "req-r29-c", "_mail_write_unconfirmed": "req-r29-c",
                    "pending_action": {"request_id": "req-r29-c", "action": "switch", "model": MODEL,
                                       "use_local": False, "credential_profile_id": "account-c"}})
            return res

        monkeypatch.setattr(route_choice, "route_settings_view", view_and_inject_c)
        # 1. confirm_catalog_retry restarts cleanly and resolves resource_available on A (never B or route_moved)!
        passive, rebind, _unc, kept_ignored, unapplied = llm_route_options.confirm_catalog_retry(
            owner, wait_id, role, watch_state, role, True, MODEL, False, "account-a",
            account_intent="account-a", unconfirmed={}, ignored_slot=(role, MODEL, False, "account-b"))
        assert (passive, rebind, unapplied) == ("resource_available", None, True)
        kept_slots = [s[:4] for s in llm_route_options.exclusion_slots(kept_ignored)]
        assert (role, MODEL, False, "account-c") in kept_slots and (role, MODEL, False, "account-b") in kept_slots

        # 2. select_poll_pin with same race mid-snapshot never polls B or C — keeps polling A!
        injected[0] = False
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({role: "account-b"}))
        owner.mutate_row(wait_id, lambda prev: {
            k: v for k, v in (prev or row).items() if k not in {"saved_request_id", "_mail_write_unconfirmed", "pending_action"}})
        _u2, _i2, live = llm_route_options.select_poll_pin(
            owner, wait_id, role, role, True, MODEL, False, None, "account-a", {}, (role, MODEL, False, "account-b"))
        assert live == ("account-a",)


def test_r29_deferred_main_retry_preserves_exclusion_after_verified_flag_clears(live_wait, monkeypatch):
    """R29-P1-2: When deferred_retry_account selects compatible C with ignored_slot=B and verified_retry=False,
    bind_send + continuation_send_options -> replacement_account preserves ignored_slot=B and restore_none=True
    on the returned pin so a subsequent quota refusal on C while Settings holds B polls and sends C (never B)."""
    from ouroboros import config, failure_classification, llm_route_options, route_choice, window_learning
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    owner.tool_context = SimpleNamespace(
        task_metadata={}, route_choice=route_choice.explicit("switch_model"),
        active_model=MODEL, active_use_local=False)
    excluded_b = ("main", MODEL, False, "account-b")
    resumed_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True, ignored_slot=excluded_b)
    with model_wait.operation_wait_scope(owner):
        rec = failure_classification.RecoveryRoutes({}, 1)
        checked = llm_route_options.deferred_retry_account(
            {"model_role": "main", "task_metadata": {}}, None, owner,
            {"model": MODEL, "use_local": False, "model_account_override": resumed_a},
            owner.tool_context, None, MODEL, False, "main", rec)
        assert str(checked) == "account-c" and getattr(checked, "verified_retry", False) is False
        assert getattr(checked, "ignored_slot", ()) == excluded_b

        call = SimpleNamespace(
            model_role="main", active_model=MODEL, active_use_local=False,
            tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=checked,
            accumulated_usage={}, round_idx=1, defer_resource_wait=False)
        role, bound = window_learning.bind_send(call, None)
        assert role == "main" and str(bound) == "account-c" and getattr(bound, "ignored_slot", ()) == excluded_b
        opts = failure_classification.continuation_send_options(call, role, bound, ordinary=False)
        send_pin = opts["model_account_override"]
        assert str(send_pin) == "account-c"
        assert getattr(send_pin, "ignored_slot", ()) == excluded_b
        assert getattr(send_pin, "restore_none", False) is True

        # Return Settings to excluded B and refuse C on quota -> next wait MUST poll and return C (never B)!
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        polls = []
        monkeypatch.setattr(client, "claudexor_model_catalog", lambda source, profile=None, **k: (
            polls.append(profile) or {"source": source, "credentialProfileId": profile or "",
                                      "models": [{"id": "exact-model"}] if (profile == "account-b" or (profile == "account-c" and len(polls) >= 2)) else []}))
        err = ClaudexorModelError(
            {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
            route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-c"})
        err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-c"
        err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
        err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": "account-c"}
        next_kw = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False,
                                           "model_account_override": send_pin})
        assert polls == ["account-c", "account-c"]
        assert str(next_kw["model_account_override"]) == "account-c"


@pytest.mark.parametrize("mode", ["light", "main_following", "main_explicit"])
def test_r30_p1_1_second_unconfirmed_switch_keeps_inherited_exclusion_on_return_to_b(live_wait, monkeypatch, mode):
    """R30-P1-1: When a wait has inherited exclusion B, a second unconfirmed switch saves C, and Settings returns
    to B during the catalog request (or before manual Retry reprepare), BOTH C and B stay excluded so polling and
    dispatch stay on A (A -> A -> A, never B or spurious route_moved)."""
    from ouroboros import config, llm_route_options, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    role = "light" if mode == "light" else "main"
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT" if role == "light" else "OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_LIGHT" if role == "light" else "USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({role: "account-b"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    owner.tool_context = SimpleNamespace(
        task_metadata={},
        route_choice=route_choice.following("main") if mode == "main_following" else route_choice.explicit("switch_model"),
        active_model=MODEL, active_use_local=False)
    inherited_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=(role, MODEL, False, "account-b"))

    orig_publish = owner._publish
    planted, polls = [False], []

    def plant_second_unconfirmed_c(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and not planted[0]:
            planted[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({role: "account-c"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "saved_request_id": "req-r30-c", "_mail_write_unconfirmed": "req-r30-c",
                "pending_action": {"request_id": "req-r30-c", "action": "switch", "model": MODEL,
                                   "use_local": False, "credential_profile_id": "account-c"}})
        return res

    monkeypatch.setattr(owner, "_publish", plant_second_unconfirmed_c)

    def catalog_return_to_b(source, profile=None, **_k):
        polls.append(profile)
        if len(polls) == 1:
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({role: "account-b"}))
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if profile == "account-a" else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog_return_to_b)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"})
    err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": role, "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    with owner.register_reprepare(role, lambda kw: kw, owner_model_wake=(role == "main")):
        out = owner.wait(client, err, {"model": MODEL, "model_role": role, "use_local": False,
                                       "model_account_override": inherited_a})
    assert polls == ["account-a"]
    assert str(out["model_account_override"]) == "account-a"
    assert getattr(out["model_account_override"], "verified_retry", False) is True
    assert llm_route_options.verified_retry_pin_stands(out["model_account_override"], role) is True

    # Manual Retry with newer Main rollback marker C also preserves inherited B when Settings returns to B.
    if mode == "main_explicit":
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
        row_c = {"_main_settings_save_request_id": "req-rb-c", "_main_settings_save_binding": [MODEL, False, "account-c"]}
        retried = llm_route_options.manual_retry_kwargs(
            owner, "main", "main", True, {"model": MODEL, "use_local": False, "model_account_override": inherited_a},
            "account-a", ("main", MODEL, False, "account-b"), row_c)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        assert llm_route_options.verified_retry_pin_stands(retried["model_account_override"], "main") is True


def test_r30_p1_2_connection_recovery_keeps_unapplied_helper_switch_excluded(live_wait, monkeypatch):
    """R30-P1-2: When Light waits on disabled API connection A, an unconfirmed switch saves subscription B,
    and A's connection is repaired (connection_updated), LLMClient.chat retries API A and never rebinds to B."""
    from ouroboros import config, llm_route_options, route_choice
    from ouroboros.llm_attempt import ConnectionUnavailable

    _root, _gateway, client, owner, _events, _decide = live_wait
    api_model = "openrouter/test-api-model"
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", api_model)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)

    conn_usable = [False]
    monkeypatch.setattr(route_choice, "api_connection_watch_state",
                        lambda m, u: ("rev-1", conn_usable[0]) if m == api_model and not u else None)

    orig_publish = owner._publish
    stage = [0]

    def drive_switch_then_repair(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and stage[0] == 0:
            stage[0] = 1
            monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "saved_request_id": "req-r30-api-b", "_mail_write_unconfirmed": "req-r30-api-b",
                "pending_action": {"request_id": "req-r30-api-b", "action": "switch", "model": MODEL,
                                   "use_local": False, "credential_profile_id": "account-b"}})
        elif kw.get("resolution") == "route_moved" and stage[0] == 1:
            stage[0] = 2
            conn_usable[0] = True
        return res

    monkeypatch.setattr(owner, "_publish", drive_switch_then_repair)
    dispatched = []

    def fake_resolve(model):
        return {"provider": "openrouter", "model": model, "usage_model": model, "resolved_model": model}

    def fake_remote(target, _messages, *_a, **kw):
        dispatched.append((target["usage_model"], kw.get("model_account_override")))
        if len(dispatched) == 1:
            err = ConnectionUnavailable("disabled connection", reason="connection_disabled")
            err.task_resource_wait_reason = "connection_unavailable"
            raise err
        return {"role": "assistant", "content": "ok"}, {"prompt_tokens": 1, "completion_tokens": 1}

    monkeypatch.setattr(client, "_resolve_remote_target", fake_resolve)
    monkeypatch.setattr(client, "_chat_remote", fake_remote)

    with model_wait.operation_wait_scope(owner):
        msg, _usage = client.chat(
            messages=[{"role": "user", "content": "hi"}], model=api_model, model_role="light", use_local=False)
    assert msg["content"] == "ok"
    assert [m for m, _p in dispatched] == [api_model, api_model]
    assert llm_route_options.verified_retry_pin_stands(dispatched[1][1], "light") is True


def test_r30_p1_3_following_main_keeps_excluded_destination_across_all_boundaries(live_wait, monkeypatch):
    """R30-P1-3: Following Main retries Codex A excluding unapplied Gemini B; Settings temporarily moves to
    compatible Codex C (verified_retry clears), then returns to Gemini B before bind_send, replacement_account,
    route_projection_pin, and send_account_pin. None raise route_moved, while independent Gemini D still does."""
    from ouroboros import failure_classification, llm_route_options, route_choice, window_learning
    from ouroboros.model_wait import ModelWaitInterrupted

    _root, _gateway, _client, owner, _events, _decide = live_wait
    gemini_b, gemini_d = "claudexor::gemini=gemini-b", "claudexor::gemini=gemini-d"
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))

    owner.tool_context = SimpleNamespace(
        task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False)
    excluded_b = ("main", gemini_b, False, "gemini-b")
    resumed_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True, ignored_slot=excluded_b)
    with model_wait.operation_wait_scope(owner):
        rec = failure_classification.RecoveryRoutes({}, 1)
        pin_c = llm_route_options.deferred_retry_account(
            {"model_role": "main", "task_metadata": {}}, None, owner,
            {"model": MODEL, "use_local": False, "model_account_override": resumed_a},
            owner.tool_context, None, MODEL, False, "main", rec)
        assert str(pin_c) == "account-c" and getattr(pin_c, "verified_retry", False) is False
        assert getattr(pin_c, "ignored_slot", ()) == excluded_b

        # Return Settings to excluded Gemini B -> all 4 boundaries keep C without raising route_moved!
        monkeypatch.setenv("OUROBOROS_MODEL", gemini_b)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-b"}))
        call = SimpleNamespace(
            model_role="main", active_model=MODEL, active_use_local=False,
            tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=pin_c,
            accumulated_usage={}, round_idx=1, defer_resource_wait=False)
        role, bound = window_learning.bind_send(call, None)
        assert role == "main" and str(bound) == "account-c" and getattr(bound, "ignored_slot", ()) == excluded_b
        rep = failure_classification.replacement_account(call, "main", bound, (MODEL, False))
        assert str(rep) == "account-c" and getattr(rep, "ignored_slot", ()) == excluded_b
        proj, _orig = llm_route_options.route_projection_pin(owner, "main", MODEL, False, rep, round_wake=True)
        assert str(proj) == "account-c"
        assert llm_route_options.send_account_pin("main", MODEL, rep) == "account-c"

        # Independent move to non-excluded Gemini D STILL raises route_moved across all 4 boundaries!
        monkeypatch.setenv("OUROBOROS_MODEL", gemini_d)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-d"}))
        for fn in (
            lambda: window_learning.bind_send(call, None),
            lambda: failure_classification.replacement_account(call, "main", bound, (MODEL, False)),
            lambda: llm_route_options.route_projection_pin(owner, "main", MODEL, False, rep, round_wake=True),
            lambda: llm_route_options.send_account_pin("main", MODEL, rep),
        ):
            with pytest.raises(ModelWaitInterrupted) as exc:
                fn()
            assert exc.value.control_reason == route_choice.ROUTE_MOVED_WAKE


@pytest.mark.parametrize("excluded_model,excluded_pin", [
    (MODEL, "account-b"),
    ("claudexor::gemini=gemini-b", "gemini-b"),
])
def test_r30_p1_4_same_round_redial_preserves_exclusion_and_hold(live_wait, monkeypatch, excluded_model, excluded_pin):
    """R30-P1-4: Both (1) an independent fallback edit waking Main's wait and (2) an active Retry-After interrupting
    deferred preparation via unheld_account() carry Main's exclusion across the free redial so round_route never
    adopts B, _acting_binding/named_route_binding/interrupted_retry_after preserve A's hold, and bind_send sends A."""
    import time
    from ouroboros import (
        config, lead_fact, llm_route_options, loop_transport,
        primary_route_observation, route_choice, window_learning,
    )
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.model_wait import ModelWaitInterrupted

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", excluded_model)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "openrouter/fb-old")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": excluded_pin}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)

    excluded_b = ("main", excluded_model, False, excluded_pin)
    inherited_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True, ignored_slot=excluded_b)
    owner.tool_context = SimpleNamespace(
        task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False,
        primary_route={"model": MODEL, "use_local": False, "role": "main"})

    # Path 1: Independent fallback edit wakes Main A's wait while unapplied B sits in Main Settings.
    orig_publish = owner._publish
    edited = [False]

    def edit_fallback_after_open(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and not edited[0]:
            edited[0] = True
            monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "openrouter/fb-new")
        return res

    monkeypatch.setattr(owner, "_publish", edit_fallback_after_open)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"})
    err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    with owner.register_reprepare("main", lambda kw: kw, owner_model_wake=True):
        with pytest.raises(ModelWaitInterrupted) as exc1:
            owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False,
                                     "model_account_override": inherited_a})
    assert exc1.value.control_reason == route_choice.ROUTE_MOVED_WAKE

    with model_wait.operation_wait_scope(owner):
        # Free redial: round_route & following_moved ignore excluded B, _acting_binding & named_route_binding resolve A!
        assert route_choice.round_route(owner.tool_context, None, (MODEL, False)) is None
        assert route_choice.following_moved(owner.tool_context) is False
        assert loop_transport._acting_binding(owner.tool_context, MODEL) == (MODEL, False, "account-a")
        assert lead_fact.named_route_binding(MODEL, False, "main", tool_ctx=owner.tool_context)[:3] == (MODEL, False, "account-a")
        redial_call = SimpleNamespace(
            model_role="main", active_model=MODEL, active_use_local=False,
            tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=None,
            accumulated_usage={}, round_idx=1)
        role, bound = window_learning.bind_send(redial_call, None)
        assert role == "main" and str(bound) == "account-a" and getattr(bound, "ignored_slot", ()) == excluded_b

        # Path 2: Active Retry-After hold on A interrupts deferred_retry_account -> unheld_account(); redial preserves A's hold!
        llm_route_options.clear_carried_excluded_pin(owner.tool_context)
        hold_row = {"round_idx": 1, "model": MODEL, "use_local": False, "account_pin": "account-a",
                    "retry_after_until_monotonic": time.monotonic() + 60.0, "failure_code": "rate_limit"}
        rec = SimpleNamespace(holds=lambda b: (60.0, hold_row) if b == (MODEL, False, "account-a") else (0.0, {}))
        with pytest.raises(ModelWaitInterrupted) as exc2:
            llm_route_options.deferred_retry_account(
                {"model_role": "main", "task_metadata": {}}, None, owner,
                {"model": MODEL, "use_local": False, "model_account_override": inherited_a},
                owner.tool_context, None, MODEL, False, "main", rec)
        assert exc2.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        assert route_choice.round_route(owner.tool_context, None, (MODEL, False)) is None
        assert loop_transport._acting_binding(owner.tool_context, MODEL) == (MODEL, False, "account-a")
        assert rec.holds(loop_transport._acting_binding(owner.tool_context, MODEL))[0] > 0
        # Accepted round result clears the carried exclusion cleanly.
        primary_route_observation.record_round_route_result(redial_call, "main", accepted=True)
        assert llm_route_options.carried_excluded_pin(owner.tool_context, "main", (MODEL, False)) is None


@pytest.mark.parametrize("excluded_model,excluded_pin", [
    (MODEL, "account-b"),
    ("claudexor::gemini=gemini-b", "gemini-b"),
])
def test_r31_p1_1_account_change_wake_carries_exclusion_across_redial(live_wait, monkeypatch, excluded_model, excluded_pin):
    """R31-P1-1: When Settings moves to compatible C right before bind_send or continuation_send_options
    (raising ROUTE_MOVED_WAKE) and then returns to excluded B before the free redial, both boundaries carry the
    exclusion so the redial selects A (never B)."""
    from ouroboros import failure_classification, llm_route_options, route_choice, window_learning
    from ouroboros.model_wait import ModelWaitInterrupted

    _root, _gateway, _client, owner, _events, _decide = live_wait
    excluded_b = ("main", excluded_model, False, excluded_pin)
    verified_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True, ignored_slot=excluded_b)
    for boundary in ("bind_send", "replacement_account"):
        owner.tool_context = SimpleNamespace(
            task_metadata={}, route_choice=route_choice.following("main"),
            active_model=MODEL, active_use_local=False)
        monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
        monkeypatch.setenv("USE_LOCAL_MAIN", "false")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
        with model_wait.operation_wait_scope(owner):
            call = SimpleNamespace(
                model_role="main", active_model=MODEL, active_use_local=False,
                tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=verified_a,
                accumulated_usage={}, round_idx=1, defer_resource_wait=False)
            with pytest.raises(ModelWaitInterrupted) as exc:
                if boundary == "bind_send":
                    window_learning.bind_send(call, None)
                else:
                    failure_classification.continuation_send_options(call, "main", verified_a, ordinary=False)
            assert exc.value.control_reason == route_choice.ROUTE_MOVED_WAKE
            # Settings returns to excluded B before the free redial!
            monkeypatch.setenv("OUROBOROS_MODEL", excluded_model)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": excluded_pin}))
            assert route_choice.round_route(owner.tool_context, None, (MODEL, False)) is None
            redial = SimpleNamespace(
                model_role="main", active_model=MODEL, active_use_local=False,
                tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=None,
                accumulated_usage={}, round_idx=1)
            role, bound = window_learning.bind_send(redial, None)
            assert role == "main" and str(bound) == "account-a"


def test_r31_p1_2_and_p1_3_cross_provider_fallback_and_multi_role_exclusion_isolation(live_wait, monkeypatch):
    """R31-P1-2 & R31-P1-3: (1) Cross-provider fallback exclusion keeps Codex A in fallback_candidates and
    named_route_binding even when Settings holds unapplied Gemini B; (2) Independent roles retain separate carried
    exclusions without overwriting each other."""
    from ouroboros import lead_fact, llm_route_options, loop_routes, loop_transport, route_choice

    _root, _gateway, _client, owner, _events, _decide = live_wait
    gemini_b = "claudexor::gemini=gemini-b"
    fb_codex = "claudexor::codex=fb-model"
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{gemini_b},openrouter/fb-second")
    monkeypatch.setenv("USE_LOCAL_FALLBACK", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b", "fallback": ["account-fb-b", ""]}))

    owner.tool_context = SimpleNamespace(
        task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False,
        primary_route={"model": MODEL, "use_local": False, "role": "main"})
    main_pin = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", MODEL, False, "account-b"))
    fb_pin = llm_route_options.settings_pin(
        "account-fb-a", (fb_codex, False, "account-fb-a"), verified_retry=True, restore_none=True,
        ignored_slot=("fallback:0", gemini_b, False, "account-fb-b", None))

    # Carry Main exclusion, then carry fallback:0 cross-provider exclusion — BOTH must coexist independently!
    llm_route_options.carry_excluded_pin(owner.tool_context, "main", (MODEL, False), main_pin)
    llm_route_options.carry_excluded_pin(owner.tool_context, "fallback:0", (fb_codex, False), fb_pin)
    with model_wait.operation_wait_scope(owner):
        assert loop_transport._acting_binding(owner.tool_context, MODEL) == (MODEL, False, "account-a")
        cands = loop_routes.fallback_candidates(owner.tool_context, MODEL, False, "main", owner)
        assert any(m == fb_codex and r == "fallback:0" for m, r, _l, _p in cands)
        assert not any(m == gemini_b for m, _r, _l, _p in cands)
        assert lead_fact.named_route_binding(fb_codex, False, "fallback:0", tool_ctx=owner.tool_context)[:3] == (
            fb_codex, False, "account-fb-a")
        assert lead_fact.named_route_binding(gemini_b, False, "fallback:0", tool_ctx=owner.tool_context)[:3] == (
            fb_codex, False, "account-fb-a")


@pytest.mark.parametrize("excluded_model,excluded_pin", [
    (MODEL, "account-b"),
    ("claudexor::gemini=gemini-b", "gemini-b"),
])
def test_r31_p1_4_and_p1_5_lost_answer_recovery_and_continuation_with_exclusion(live_wait, monkeypatch, excluded_model, excluded_pin):
    """R31-P1-4 & R31-P1-5: (1) Catalog recovery with an exclusion populates the per-role carried exclusion so a
    subsequent unknown-outcome probe selects A (never B); (2) With an active transport_continuation episode probed
    on A, bind_send + continuation_send_options + PrimaryContinuationRetry authorize A cleanly with zero loop."""
    from ouroboros import config, failure_classification, llm_route_options, loop_transport, route_choice, window_learning
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", excluded_model)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": excluded_pin}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    monkeypatch.setattr(client, "claudexor_model_catalog", lambda source, profile=None, **_k: {
        "source": source, "credentialProfileId": profile or "",
        "models": [{"id": "exact-model"}] if profile == "account-a" else []})

    excluded_b = ("main", excluded_model, False, excluded_pin)
    inherited_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True, ignored_slot=excluded_b)
    owner.tool_context = SimpleNamespace(
        task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False,
        primary_route={"model": MODEL, "use_local": False, "role": "main"})
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"})
    err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    with owner.register_reprepare("main", lambda kw: kw, owner_model_wake=True):
        out = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False,
                                       "model_account_override": inherited_a})
    assert str(out["model_account_override"]) == "account-a"

    with model_wait.operation_wait_scope(owner):
        probe = llm_route_options.continuation_probe_binding(owner.tool_context, MODEL, False)
        assert probe and probe[2] == "account-a"
        episode = loop_transport.TransportWaitEpisode(wait_cause="provider_outcome_unknown", started_monotonic=0.0)
        episode.continuation_granted, episode.probe_binding = True, probe
        call = SimpleNamespace(
            model_role="main", active_model=MODEL, active_use_local=False,
            tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=None,
            transport_continuation=episode, accumulated_usage={}, round_idx=1)
        role, bound = window_learning.bind_send(call, None)
        assert role == "main" and str(bound) == "account-a"
        opts = failure_classification.continuation_send_options(call, role, bound, ordinary=True)
        retry = opts["continuation_retry"]
        assert str(retry.attempt_account(MODEL, False, "main", None)) == "account-a"
        assert str(retry.attempt_account(MODEL, False, "main", None)) == "account-a"


def test_r31_p1_6_unresolved_hold_guard_expires_cleanly_after_retry_after(live_wait, monkeypatch):
    """R31-P1-6: When an unresolved_hold guard is carried across ROUTE_MOVED_WAKE, carrying strips unresolved_hold
    so Retry-After eligibility is recomputed from live deadlines and succeeds once the hold expires."""
    from ouroboros import failure_classification, llm_route_options, route_choice, window_learning
    from ouroboros.model_wait import ModelWaitInterrupted

    _root, _gateway, _client, owner, _events, _decide = live_wait
    gemini_temp = "claudexor::gemini=temp"
    monkeypatch.setenv("OUROBOROS_MODEL", gemini_temp)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-tmp"}))
    owner.tool_context = SimpleNamespace(
        task_metadata={}, route_choice=route_choice.explicit("switch_model"),
        active_model=MODEL, active_use_local=False)
    excluded_b = ("main", MODEL, False, "account-b")
    source_c = llm_route_options.settings_pin(
        "account-c", (MODEL, False, "account-c"), verified_retry=True, restore_none=True, ignored_slot=excluded_b)
    with model_wait.operation_wait_scope(owner):
        rec = SimpleNamespace(
            has_route_hold=lambda _t: True,
            holds=lambda b: (30.0, {"failure_code": "rate_limit"}) if b == (MODEL, False, "account-c") else (0.0, {}))
        call = SimpleNamespace(
            model_role="main", active_model=MODEL, active_use_local=False,
            tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=source_c,
            accumulated_usage={}, round_idx=1, walk_recovery=rec)
        guarded = failure_classification.replacement_account(call, "main", source_c)
        assert getattr(guarded, "unresolved_hold", False) is True and getattr(guarded, "verified_retry", False) is False
        # Settings returns to excluded B -> projection wakes and carries C without stale unresolved_hold!
        monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        with pytest.raises(ModelWaitInterrupted):
            llm_route_options.route_projection_pin(owner, "main", MODEL, False, guarded, round_wake=True)
        # Hold expires -> next redial binds, projects, and sends C cleanly!
        redial = SimpleNamespace(
            model_role="main", active_model=MODEL, active_use_local=False,
            tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=None,
            accumulated_usage={}, round_idx=1)
        role, bound = window_learning.bind_send(redial, None)
        assert role == "main" and str(bound) == "account-c" and getattr(bound, "unresolved_hold", False) is False
        proj, _orig = llm_route_options.route_projection_pin(owner, "main", MODEL, False, bound, round_wake=True)
        assert str(proj) == "account-c"
        assert llm_route_options.send_account_pin("main", MODEL, bound) == "account-c"


@pytest.mark.parametrize("excluded_model,excluded_pin", [
    (MODEL, "account-b"),
    ("claudexor::gemini=gemini-b", "gemini-b"),
])
def test_r31_p1_7_forced_finalization_honors_standing_exclusion(live_wait, monkeypatch, excluded_model, excluded_pin):
    """R31-P1-7: Both priced_wrapup_options and wrapup_model_options honor a standing carried exclusion on the
    owner context so forced finalization prices and sends A (never excluded B)."""
    from ouroboros import llm_route_options, llm_substitution, route_choice, task_pacing

    _root, _gateway, _client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", excluded_model)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": excluded_pin}))
    owner.tool_context = SimpleNamespace(
        task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False, context_fit_plan=None, model_turn_state=None)
    pin_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", excluded_model, False, excluded_pin))
    llm_route_options.carry_excluded_pin(owner.tool_context, "main", (MODEL, False), pin_a)
    limit_ctx = SimpleNamespace(
        tools=SimpleNamespace(_ctx=owner.tool_context), active_model=MODEL, active_use_local=False, model_role="main")
    with model_wait.operation_wait_scope(owner):
        priced = task_pacing.priced_wrapup_options(limit_ctx)
        assert str(priced["model_account_override"]) == "account-a"
        send_opts = task_pacing.wrapup_model_options(limit_ctx)
        assert str(send_opts["model_account_override"]) == "account-a"
        wire, _ = llm_substitution.send_account(
            {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}, [],
            {"model_role": "main", "model_account_override": send_opts["model_account_override"]})
        assert wire == {"mode": "pin", "profileId": "account-a"}


def test_r31_p1_8_unrelated_main_move_never_interrupts_stable_light_helper(live_wait, monkeypatch):
    """R31-P1-8: When a task follows Main on A and Settings moves Main to Gemini while Light stays on its own
    subscription model and account L, a Light helper sharing the task waiter succeeds without ROUTE_MOVED_WAKE."""
    from ouroboros import llm_route_options, route_choice

    _root, _gateway, _client, owner, _events, _decide = live_wait
    light_model = "claudexor::codex=light-model"
    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=moved-main")
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", light_model)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-m", "light": "account-l"}))
    owner.tool_context = SimpleNamespace(
        task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False)
    light_pin = llm_route_options.settings_pin("account-l", (light_model, False, "account-l"), restore_none=True)
    with model_wait.operation_wait_scope(owner):
        proj, _orig = llm_route_options.route_projection_pin(owner, "light", light_model, False, light_pin, round_wake=False)
        assert str(proj) == "account-l"
        assert llm_route_options.send_account_pin("light", light_model, light_pin) == "account-l"


def test_r32_all_six_p1_regressions(live_wait, monkeypatch):
    """R32-P1-1..6: (1) Main route switch clears only Main's exclusion, preserving fallback:0; (2) compatible
    fallback transition keeps ignored_slot across quota wait; (3) context-overflow redispatch on same call keeps
    compatible C + ignored_slot when Settings returns to B; (4) PrimaryContinuationRetry repeat yields ROUTE_MOVED
    when Settings moves to compatible C even when passed original settings_pin override; (5) forced finalization
    materializes compatible C with ignored_slot so returning to B never dispatches B; (6) cross-provider excluded
    Gemini B on unresolved_hold yields ROUTE_MOVED_WAKE instead of ConnectionUnavailable."""
    from ouroboros import (
        config, failure_classification, lead_fact, llm_route_options, llm_substitution,
        loop_routes, loop_transport, route_choice, task_pacing, window_learning,
    )
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.model_wait import ModelWaitInterrupted

    _root, _gateway, client, owner, _events, _decide = live_wait
    fb_codex, gemini_b = "claudexor::codex=fb-model", "claudexor::gemini=gemini-b"
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    # P1-1: Main model change clears only Main, keeping fallback:0 exclusion intact.
    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::codex=main-c")
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", gemini_b)
    monkeypatch.setenv("USE_LOCAL_FALLBACK", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "main-c", "fallback": ["fb-b"]}))
    ctx = SimpleNamespace(
        task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False,
        primary_route={"model": MODEL, "use_local": False, "role": "main"})
    owner.tool_context = ctx
    fb_pin = llm_route_options.settings_pin(
        "fb-a", (fb_codex, False, "fb-a"), verified_retry=True, restore_none=True,
        ignored_slot=("fallback:0", gemini_b, False, "fb-b", None))
    llm_route_options.carry_excluded_pin(ctx, "fallback:0", (fb_codex, False), fb_pin)
    llm_route_options.clear_carried_excluded_pin(ctx, "main")
    with model_wait.operation_wait_scope(owner):
        cands = loop_routes.fallback_candidates(ctx, "claudexor::codex=main-c", False, "main", owner)
        assert any(m == fb_codex and r == "fallback:0" for m, r, _l, _p in cands)

    # P1-2: Compatible fallback transition C keeps ignored_slot=B across subsequent quota wait.
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", fb_codex)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "main-c", "fallback": ["fb-c"]}))
    fb_same_b = llm_route_options.settings_pin(
        "fb-a", (fb_codex, False, "fb-a"), verified_retry=True, restore_none=True,
        ignored_slot=("fallback:0", fb_codex, False, "fb-b", None))
    llm_route_options.clear_carried_excluded_pin(ctx)
    llm_route_options.carry_excluded_pin(ctx, "fallback:0", (fb_codex, False), fb_same_b)
    with model_wait.operation_wait_scope(owner):
        _m, _l, fb_c_pin = lead_fact.named_route_binding(fb_codex, False, "fallback:0", tool_ctx=ctx)
        assert str(fb_c_pin) == "fb-c" and getattr(fb_c_pin, "ignored_slot", ()) == ("fallback:0", fb_codex, False, "fb-b", None)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "main-c", "fallback": ["fb-b"]}))
        polls = []
        monkeypatch.setattr(client, "claudexor_model_catalog", lambda source, profile=None, **_k: (
            polls.append(profile) or {"source": source, "credentialProfileId": profile or "",
                                      "models": [{"id": "fb-model"}] if profile == "fb-c" else []}))
        err = ClaudexorModelError(
            {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
            route={"source": "codex", "requestedModel": "fb-model", "credentialProfileId": "fb-c"})
        err.status_code, err.provider_response_received, err.requested_profile = 429, True, "fb-c"
        err.physical_attempt_capture = SimpleNamespace(state="released", model=fb_codex)
        err.model_role_route = {"role": "fallback:0", "model": fb_codex, "use_local": False, "credential_profile_id": "fb-c"}
        out_fb = owner.wait(client, err, {"model": fb_codex, "model_role": "fallback:0", "use_local": False,
                                          "model_account_override": fb_c_pin})
        assert polls == ["fb-c"] and str(out_fb["model_account_override"]) == "fb-c"

    # P1-3: Context-overflow redispatch on same call keeps C + ignored_slot when Settings returns to B.
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    llm_route_options.clear_carried_excluded_pin(ctx)
    main_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", MODEL, False, "account-b"))
    llm_route_options.carry_excluded_pin(ctx, "main", (MODEL, False), main_a)
    with model_wait.operation_wait_scope(owner):
        call = SimpleNamespace(
            model_role="main", active_model=MODEL, active_use_local=False,
            tools=SimpleNamespace(_ctx=ctx), checked_account=None, accumulated_usage={}, round_idx=1)
        _r1, b1 = window_learning.bind_send(call, None)
        assert str(b1) == "account-c"
        _r2, b2 = window_learning.bind_send(call, None)  # second dispatch on same call after context_overflow
        assert str(b2) == "account-c" and getattr(b2, "ignored_slot", ()) == ("main", MODEL, False, "account-b")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        assert llm_route_options.send_account_pin("main", MODEL, b2) == "account-c"

    # P1-4: PrimaryContinuationRetry repeat yields ROUTE_MOVED_WAKE when Settings moves to compatible C even
    # when passed the original settings_pin override (production call_llm_with_retry behavior).
    llm_route_options.clear_carried_excluded_pin(ctx)
    llm_route_options.carry_excluded_pin(ctx, "main", (MODEL, False), main_a)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    with model_wait.operation_wait_scope(owner):
        probe = llm_route_options.continuation_probe_binding(ctx, MODEL, False)
        episode = loop_transport.TransportWaitEpisode(wait_cause="provider_outcome_unknown", started_monotonic=0.0)
        episode.continuation_granted, episode.probe_binding = True, probe
        call4 = SimpleNamespace(
            model_role="main", active_model=MODEL, active_use_local=False,
            tools=SimpleNamespace(_ctx=ctx), checked_account=None,
            transport_continuation=episode, accumulated_usage={}, round_idx=1)
        role4, bound4 = window_learning.bind_send(call4, None)
        opts4 = failure_classification.continuation_send_options(call4, role4, bound4, ordinary=True)
        retry4 = opts4["continuation_retry"]
        assert str(retry4.attempt_account(MODEL, False, "main", bound4)) == "account-a"
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
        with pytest.raises(ModelWaitInterrupted) as exc4:
            retry4.attempt_account(MODEL, False, "main", bound4)
        assert exc4.value.control_reason == route_choice.ROUTE_MOVED_WAKE

    # P1-5: Forced finalization materializes compatible C with ignored_slot so returning to B never sends B.
    llm_route_options.clear_carried_excluded_pin(ctx)
    llm_route_options.carry_excluded_pin(ctx, "main", (MODEL, False), main_a)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    ctx.context_fit_plan, ctx.model_turn_state = None, None
    limit_ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=ctx), active_model=MODEL, active_use_local=False, model_role="main")
    with model_wait.operation_wait_scope(owner):
        wrap_opts = task_pacing.wrapup_model_options(limit_ctx)
        assert str(wrap_opts["model_account_override"]) == "account-c"
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        wire5, _ = llm_substitution.send_account(
            {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}, [],
            {"model_role": "main", "model_account_override": wrap_opts["model_account_override"]})
        assert wire5 == {"mode": "pin", "profileId": "account-c"}

    # P1-6: Cross-provider excluded Gemini B on unresolved_hold yields ROUTE_MOVED_WAKE, never ConnectionUnavailable.
    ctx.route_choice = route_choice.explicit("switch_model")
    monkeypatch.setenv("OUROBOROS_MODEL", gemini_b)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-b"}))
    guarded = llm_route_options.settings_pin(
        "account-c", (MODEL, False, "account-c"), verified_retry=False, restore_none=True,
        ignored_slot=("main", gemini_b, False, "gemini-b"), unresolved_hold=True)
    with model_wait.operation_wait_scope(owner):
        for fn in (
            lambda: llm_route_options.route_projection_pin(owner, "main", MODEL, False, guarded, round_wake=True),
            lambda: llm_route_options.send_account_pin("main", MODEL, guarded),
        ):
            with pytest.raises(ModelWaitInterrupted) as exc6:
                fn()
            assert exc6.value.control_reason == route_choice.ROUTE_MOVED_WAKE


def test_r33_all_seven_p1_regressions(live_wait, monkeypatch):
    """R33-P1-1..7: (1) Main Settings move while acting on fallback:0 rebinds to Main role & preserves fallback:0
    exclusion; (2) changing fallback model to M2/C keeps M2/B exclusion; (3) fallback account edit during fitting
    never redirects an already-fitted request; (4) continuation repeat retains ignored_slot; (5) forced finalization
    during incompatible intermediate Gemini edit keeps carried guard when returning to B; (6) finish_chat_route
    retires only helper slots, never acting rounds before accepted reply; (7) forced_fit_binding honors carried
    exclusion A instead of excluded B."""
    from ouroboros import (
        failure_classification, lead_fact, llm_route_options, llm_substitution,
        loop_routes, loop_transport, route_choice, task_pacing, window_learning,
    )

    _root, _gateway, _client, owner, _events, _decide = live_wait
    fb1, fb2 = "claudexor::codex=fb-one", "claudexor::codex=fb-two"
    main_new = "claudexor::codex=main-new"

    # P1-1: Acting on fallback:0 with carried exclusion B; Main moves to main_new/C -> rebinds to Main role, keeps fallback:0 exclusion.
    monkeypatch.setenv("OUROBOROS_MODEL", main_new)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", fb1)
    monkeypatch.setenv("USE_LOCAL_FALLBACK", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "main-c", "fallback": ["fb-b"]}))
    fb_plan = SimpleNamespace(model_role="fallback:0", core_sha256="core")
    ctx = SimpleNamespace(
        task_metadata={}, route_choice=route_choice.following("main"),
        active_model=fb1, active_use_local=False, context_fit_plan=fb_plan,
        primary_route={"model": MODEL, "use_local": False, "role": "main"},
        model_wait_context=owner)
    owner.tool_context = ctx
    fb_pin = llm_route_options.settings_pin(
        "fb-a", (fb1, False, "fb-a"), verified_retry=True, restore_none=True,
        ignored_slot=("fallback:0", fb1, False, "fb-b", None))
    llm_route_options.carry_excluded_pin(ctx, "fallback:0", (fb1, False), fb_pin)
    rebound_calls = []
    orig_loop = loop_routes._loop
    fake_loop = SimpleNamespace(
        _apply_runtime_overrides=lambda c, m, l, e: (
            getattr(c, "active_model_override", None) or m,
            getattr(c, "active_use_local_override", l) if getattr(c, "active_model_override", None) else l, e),
        _rebind_context_fit_plan=lambda plan, _t, _m, **kw: (
            rebound_calls.append(kw) or (SimpleNamespace(model_role=kw.get("model_role", plan.model_role), core_sha256="core"), "max")))
    monkeypatch.setattr(loop_routes, "_loop", lambda: fake_loop)
    with model_wait.operation_wait_scope(owner):
        m1, _l1, _e1, new_plan, _mode = loop_routes._apply_round_route_overrides(
            ctx, SimpleNamespace(_ctx=ctx), [], (fb1, False, "medium"), fb_plan, "max", "max", [])
    monkeypatch.setattr(loop_routes, "_loop", orig_loop)
    assert m1 == main_new and rebound_calls and rebound_calls[-1]["model_role"] == "main"
    assert new_plan.model_role == "main"
    assert llm_route_options.carried_excluded_pin(ctx, "fallback:0", (fb1, False)) is not None

    # P1-2: Carry fallback fb1/A excluding fb2/B; Settings moves to fb2/C -> named_route_binding preserves ignored_slot!
    llm_route_options.clear_carried_excluded_pin(ctx)
    fb_cross = llm_route_options.settings_pin(
        "fb-a", (fb1, False, "fb-a"), verified_retry=True, restore_none=True,
        ignored_slot=("fallback:0", fb2, False, "fb-b", None))
    llm_route_options.carry_excluded_pin(ctx, "fallback:0", (fb1, False), fb_cross)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", fb2)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "main-c", "fallback": ["fb-c"]}))
    with model_wait.operation_wait_scope(owner):
        _m, _l, fb2_c = lead_fact.named_route_binding(fb2, False, "fallback:0", tool_ctx=ctx)
        assert str(fb2_c) == "fb-c" and getattr(fb2_c, "ignored_slot", ()) == ("fallback:0", fb2, False, "fb-b", None)

    # P1-3: Fallback fitted for C; Settings edits fallback to D during fitting -> bind_send keeps C (never D)!
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "main-c", "fallback": ["fb-d"]}))
    with model_wait.operation_wait_scope(owner):
        fb_call = SimpleNamespace(
            model_role="fallback:0", active_model=fb2, active_use_local=False,
            tools=SimpleNamespace(_ctx=ctx), checked_account=fb2_c,
            accumulated_usage={}, round_idx=1, defer_resource_wait=True)
        r3, b3 = window_learning.bind_send(fb_call, None)
        assert r3 == "fallback:0" and str(b3) == "fb-c"
        assert getattr(b3, "ignored_slot", ()) == ("fallback:0", fb2, False, "fb-b", None)

    # P1-4: Continuation repeat on compatible C preserves ignored_slot=B when reconstructing repeat pin.
    ctx.route_choice, ctx.active_model, ctx.context_fit_plan = route_choice.explicit("switch_model"), MODEL, None
    ctx.primary_route = {"model": MODEL, "use_local": False, "role": "main"}
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    llm_route_options.clear_carried_excluded_pin(ctx)
    main_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", MODEL, False, "account-b"))
    llm_route_options.carry_excluded_pin(ctx, "main", (MODEL, False), main_a)
    with model_wait.operation_wait_scope(owner):
        probe4 = llm_route_options.continuation_probe_binding(ctx, MODEL, False)
        ep4 = loop_transport.TransportWaitEpisode(wait_cause="provider_outcome_unknown", started_monotonic=0.0)
        ep4.continuation_granted, ep4.probe_binding = True, probe4
        call4 = SimpleNamespace(
            model_role="main", active_model=MODEL, active_use_local=False,
            tools=SimpleNamespace(_ctx=ctx), checked_account=None,
            transport_continuation=ep4, accumulated_usage={}, round_idx=1)
        r4, b4 = window_learning.bind_send(call4, None)
        retry4 = failure_classification.continuation_send_options(call4, r4, b4, ordinary=True)["continuation_retry"]
        assert str(retry4.attempt_account(MODEL, False, "main", b4)) == "account-c"
        rep4 = retry4.attempt_account(MODEL, False, "main", b4)
        assert str(rep4) == "account-c" and getattr(rep4, "ignored_slot", ()) == ("main", MODEL, False, "account-b")

    # P1-5 & P1-7: Forced wrapup during incompatible Gemini G retains carried guard when returning to B, and
    # forced_fit_binding selects A (never excluded B).
    llm_route_options.clear_carried_excluded_pin(ctx)
    llm_route_options.carry_excluded_pin(ctx, "main", (MODEL, False), main_a)
    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=temp-g")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-g"}))
    limit_ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=ctx), active_model=MODEL, active_use_local=False, model_role="main")
    with model_wait.operation_wait_scope(owner):
        priced5 = task_pacing.priced_wrapup_options(limit_ctx)
        assert str(priced5["model_account_override"]) == "account-a"
        monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        wire5, _ = llm_substitution.send_account(
            {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}, [],
            {"model_role": "main", "model_account_override": priced5["model_account_override"]})
        assert wire5 == {"mode": "pin", "profileId": "account-a"}
        fit_role, fit_acct = task_pacing.forced_fit_binding(ctx, limit_ctx, None)
        assert fit_role == "main" and str(fit_acct) == "account-a"

    # P1-6: finish_chat_route does NOT clear acting-round Main or acting Light exclusion, only helper-owned slots.
    light_pin = llm_route_options.settings_pin(
        "light-a", (MODEL, False, "light-a"), verified_retry=True, restore_none=True,
        ignored_slot=("light", MODEL, False, "light-b"))
    llm_route_options.carry_excluded_pin(ctx, "light", (MODEL, False), light_pin, acting=True)
    llm_route_options.carry_excluded_pin(ctx, "light", (MODEL, False), light_pin, acting=False)
    with owner.register_reprepare("main", lambda kw: kw, owner_model_wake=True):
        llm_route_options.finish_chat_route(owner, {"model_role": "main"}, None, {})
        assert llm_route_options.carried_excluded_pin(ctx, "main", (MODEL, False)) is not None
        llm_route_options.finish_chat_route(owner, {"model_role": "light"}, None, {})
        assert "helper:light" not in getattr(ctx, "_carried_excluded_pins", {})
        assert llm_route_options.carried_excluded_pin(ctx, "light", (MODEL, False)) is not None


def test_r34_all_six_p1_regressions(live_wait, monkeypatch, tmp_path):
    """R34-P1-1..6: (1) forced finalization rebinds on followed ROUTE_MOVED_WAKE and terminates safely on unprogressable
    fallback ROUTE_MOVED_WAKE; (2) owner_model wake in TaskModelWait.wait preserves unconfirmed fallback:0 exclusion;
    (3) cold Pause/Resume JSON round-trip preserves carried exclusions before route fitting & bind_send; (4) forced
    Light round preserves exclusion across llm_output_exhausted + late refresh and unrelated Light helpers; (5) forced
    fitting compares account_pin, sent_as(prepared=True) honors exclusion, and prospective_wrapup_attempt_request prices
    cleanly during temporary cross-source Gemini edit; (6) following Main's Settings move preserves supervisor billing
    role and frozen Economy processing."""
    from ouroboros import (
        compatible_profiles, config, lead_fact, llm_route_options, loop, loop_forced_finalization,
        loop_round_limits, loop_routes, model_slots, owner_wait, route_choice, task_pacing, window_learning,
    )
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.model_wait import ModelWaitInterrupted, TaskModelWait

    root, _gateway, client, owner, _events, _decide = live_wait
    m2, fb1 = "claudexor::codex=exact-m2", "claudexor::codex=fb-one"

    # P1-1A: Main follows M1/A excluding M1/B -> Settings moves to compatible M2/C -> forced finalization rebinds & sends M2/C once.
    monkeypatch.setenv("OUROBOROS_MODEL", m2)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    tctx1 = SimpleNamespace(
        task_id="t-r34-1a", task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False, _route_binding=(MODEL, False),
        primary_route={"model": MODEL, "use_local": False, "role": "main"},
        context_fit_plan=None, model_wait_context=owner, _owner_directives=[], drive_root=tmp_path)
    owner.tool_context = tctx1
    main_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", MODEL, False, "account-b"))
    llm_route_options.carry_excluded_pin(tctx1, "main", (MODEL, False), main_a)
    dispatches_1a = []
    orig_forced_once = loop._call_forced_model_once

    def fake_forced_once_1a(lctx, **_kw):
        opts = task_pacing.wrapup_model_options(lctx)
        pin, _ = llm_route_options.route_projection_pin(
            owner, opts["model_role"], lctx.active_model, lctx.active_use_local, opts["model_account_override"], round_wake=True)
        dispatches_1a.append((lctx.active_model, str(pin)))
        lctx.accumulated_usage["_forced_response_meta"] = {"author_model": lctx.active_model, "finish_reason": "stop"}
        return "Final on M2"

    monkeypatch.setattr(loop, "_call_forced_model_once", fake_forced_once_1a)
    lctx1 = loop_round_limits._RoundLimitContext(
        messages=[{"role": "user", "content": "hi"}], llm=client, active_model=MODEL, active_effort="medium",
        max_retries=0, drive_logs=tmp_path, task_id="t-r34-1a", round_idx=1, event_queue=None,
        accumulated_usage={}, task_type="task", active_use_local=False, max_rounds=5,
        drive_root=tmp_path, tools=SimpleNamespace(_ctx=tctx1))
    with model_wait.operation_wait_scope(owner):
        text1a, _, _ = loop_forced_finalization._forced_final_answer(
            lctx1, prompt="wrap up", fallback_text="fallback", reason_code="round_limit", _prompt_prepared=True)
    assert text1a == "Final on M2" and dispatches_1a == [(m2, "account-c")]

    # P1-1B: Acting fallback:0 on fb1/A excluding fb1/B + incompatible Gemini G edit -> terminates safely, zero spin.
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "claudexor::gemini=temp-g")
    monkeypatch.setenv("USE_LOCAL_FALLBACK", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c", "fallback": ["gemini-g"]}))
    tctx1b = SimpleNamespace(
        task_id="t-r34-1b", task_metadata={"model_role": "fallback:0"}, route_choice=route_choice.explicit("fallback"),
        active_model=fb1, active_use_local=False, context_fit_plan=SimpleNamespace(model_role="fallback:0"),
        primary_route={"model": MODEL, "use_local": False, "role": "main"},
        model_wait_context=owner, _owner_directives=[], drive_root=tmp_path)
    owner.tool_context = tctx1b
    fb_a = llm_route_options.settings_pin(
        "fb-a", (fb1, False, "fb-a"), verified_retry=True, restore_none=True,
        ignored_slot=("fallback:0", fb1, False, "fb-b", None))
    llm_route_options.carry_excluded_pin(tctx1b, "fallback:0", (fb1, False), fb_a)
    wakes_1b = []

    def fake_forced_once_1b(lctx, **_kw):
        opts = task_pacing.wrapup_model_options(lctx)
        wakes_1b.append(str(opts["model_account_override"]))
        llm_route_options.route_projection_pin(
            owner, opts["model_role"], lctx.active_model, lctx.active_use_local, opts["model_account_override"], round_wake=True)
        return "unexpected"

    monkeypatch.setattr(loop, "_call_forced_model_once", fake_forced_once_1b)
    lctx1b = loop_round_limits._RoundLimitContext(
        messages=[{"role": "user", "content": "hi"}], llm=client, active_model=fb1, active_effort="medium",
        max_retries=0, drive_logs=tmp_path, task_id="t-r34-1b", round_idx=1, event_queue=None,
        accumulated_usage={}, task_type="task", active_use_local=False, max_rounds=5,
        drive_root=tmp_path, tools=SimpleNamespace(_ctx=tctx1b))
    with model_wait.operation_wait_scope(owner):
        text1b, usage1b, _ = loop_forced_finalization._forced_final_answer(
            lctx1b, prompt="wrap up", fallback_text="fallback-1b", reason_code="round_limit", _prompt_prepared=True)
    monkeypatch.setattr(loop, "_call_forced_model_once", orig_forced_once)
    assert len(wakes_1b) == 1 and text1b == "fallback-1b" and usage1b.get("execution_status") == "failed"

    # P1-2: fallback:0 waits on fb-a; unconfirmed Switch writes fb-b; owner_model wake arrives -> exclusion survives!
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", fb1)
    monkeypatch.setenv("USE_LOCAL_FALLBACK", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["fb-a"]}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    tctx2 = SimpleNamespace(
        task_id="t-r34-2", task_metadata={}, route_choice=route_choice.following("main"),
        active_model=fb1, active_use_local=False, primary_route={"model": MODEL, "use_local": False, "role": "main"},
        model_wait_context=owner)
    owner.tool_context = tctx2
    orig_pub2 = owner._publish
    stage2 = [0]

    def pub2(row, **kw):
        res = orig_pub2(row, **kw)
        if not kw.get("resolution") and stage2[0] == 0:
            stage2[0] = 1
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["fb-b"]}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "saved_request_id": "req-fb-2", "_mail_write_unconfirmed": "req-fb-2",
                "pending_action": {"request_id": "req-fb-2", "action": "switch", "model": fb1,
                                   "use_local": False, "credential_profile_id": "fb-b"}})
        return res

    monkeypatch.setattr(owner, "_publish", pub2)
    monkeypatch.setattr(client, "claudexor_model_catalog",
                        lambda *_a, **_k: {"source": "codex", "credentialProfileId": "fb-a", "models": []})
    err2 = ClaudexorModelError(
        {"code": "quota_exceeded", "message": "quota"},
        route={"source": "codex", "credentialProfileId": "fb-a"})
    err2.usage = {"claudexor": {"requested_profile": "fb-a"}}
    with model_wait.operation_wait_scope(owner), owner.register_reprepare("fallback:0", lambda kw: kw, owner_model_wake=True):
        with pytest.raises(ModelWaitInterrupted) as exc2:
            owner.wait(client, err2, {
                "model": fb1, "use_local": False, "model_role": "fallback:0", "model_account_override": None,
                "model_poll_control": lambda: "owner_model" if stage2[0] >= 1 else None})
    monkeypatch.setattr(owner, "_publish", orig_pub2)
    assert exc2.value.control_reason == "owner_model"
    assert llm_route_options.carried_excluded_pin(tctx2, "fallback:0", (fb1, False)) is not None
    llm_route_options.clear_carried_excluded_pin(tctx2, "main")  # Main owner_model change never clears fallback:0
    with model_wait.operation_wait_scope(owner):
        cands2 = loop_routes.fallback_candidates(tctx2, MODEL, False, "main", owner)
        assert cands2 and cands2[0][:2] == (fb1, "fallback:0")
        _fm, _fl, fpin = lead_fact.named_route_binding(fb1, False, "fallback:0", tool_ctx=tctx2)
        assert str(fpin) == "fb-a"

    # P1-3: Real TaskModelWait.wait admits A over unconfirmed B -> JSON round-trip continuation_state -> fresh waiter/ctx keeps A!
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    tctx3 = SimpleNamespace(
        task_id="t-r34-3", task_attempt=1, task_started_at=100.0, task_metadata={},
        route_choice=route_choice.following("main"), active_model=MODEL, active_effort="medium",
        active_use_local=False, active_context_mode="max", context_fit_plan=None,
        primary_route={"model": MODEL, "use_local": False, "role": "main"},
        model_wait_context=owner, _owner_directives=[], drive_root=tmp_path)
    owner.tool_context = tctx3
    stage3 = [0]

    def pub3(row, **kw):
        res = orig_pub2(row, **kw)
        if not kw.get("resolution") and stage3[0] == 0:
            stage3[0] = 1
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "saved_request_id": "req-m-3", "_mail_write_unconfirmed": "req-m-3",
                "pending_action": {"request_id": "req-m-3", "action": "switch", "model": MODEL,
                                   "use_local": False, "credential_profile_id": "account-b"}})
        return res

    monkeypatch.setattr(owner, "_publish", pub3)
    monkeypatch.setattr(client, "claudexor_model_catalog",
                        lambda source, profile=None, **_k: {"source": source, "credentialProfileId": profile or "", "models": [{"id": "exact-model"}]})
    err3 = ClaudexorModelError(
        {"code": "quota_exceeded", "message": "quota"},
        route={"source": "codex", "credentialProfileId": "account-a"})
    err3.usage = {"claudexor": {"requested_profile": "account-a"}}
    with model_wait.operation_wait_scope(owner), owner.register_reprepare("main", lambda kw: kw, owner_model_wake=True):
        resumed3 = owner.wait(client, err3, {"model": MODEL, "use_local": False, "model_role": "main", "model_account_override": None})
    monkeypatch.setattr(owner, "_publish", orig_pub2)
    assert str(resumed3["model_account_override"]) == "account-a"
    raw_state = owner_wait.continuation_state(tctx3, [{"role": "user", "content": "hi"}], {}, {}, 1, [], set())
    roundtripped = json.loads(json.dumps(raw_state))
    assert "carried_excluded_pins" in roundtripped and "carried_excluded_pins" in roundtripped["model_wait"]
    fresh_waiter = TaskModelWait(task={"id": "t-r34-3"}, drive_root=root, event_queue=None, worker_slot_held=False)
    # Restore BEFORE binding tool_context to prove lazy hydration works regardless of attach order.
    fresh_waiter.restore_continuation(roundtripped["model_wait"], started_at=100.0)
    fresh_ctx = SimpleNamespace(
        task_id="t-r34-3", task_attempt=1, task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False, active_effort="medium", context_fit_plan=None,
        primary_route={"model": MODEL, "use_local": False, "role": "main"},
        model_wait_context=fresh_waiter, drive_root=tmp_path)
    fresh_waiter.tool_context = fresh_ctx
    fit3, _ = owner_wait._continuation_fit_route(fresh_ctx, roundtripped, roundtripped["messages"], initial_effort="medium")
    assert str(fit3["credential_profile_id"]) == "account-a"
    other_ctx = SimpleNamespace(task_id="other-task", task_metadata={})
    compatible_profiles.restore_route_exclusions(other_ctx, roundtripped)
    assert compatible_profiles.carried_excluded_pin(other_ctx, "main", (MODEL, False)) is None
    with model_wait.operation_wait_scope(fresh_waiter):
        call3 = SimpleNamespace(
            model_role="main", active_model=MODEL, active_use_local=False,
            tools=SimpleNamespace(_ctx=fresh_ctx), checked_account=None, accumulated_usage={}, round_idx=2)
        r3_role, r3_pin = window_learning.bind_send(call3, None)
        assert r3_role == "main" and str(r3_pin) == "account-a"
        assert getattr(r3_pin, "verified_retry", False) and not getattr(r3_pin, "unresolved_hold", False)

    # P1-4: Forced Light round keeps exclusion across llm_output_exhausted + unrelated Light helper + late refresh.
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "light-b"}))
    tctx4 = SimpleNamespace(
        task_id="t-r34-4", task_metadata={"model_role": "light"}, route_choice=route_choice.following("light"),
        active_model=MODEL, active_use_local=False, context_fit_plan=SimpleNamespace(model_role="light"),
        primary_route={"model": MODEL, "use_local": False, "role": "light"},
        model_wait_context=owner, _owner_directives=[], drive_root=tmp_path)
    owner.tool_context = tctx4
    light_a = llm_route_options.settings_pin(
        "light-a", (MODEL, False, "light-a"), verified_retry=True, restore_none=True,
        ignored_slot=("light", MODEL, False, "light-b"))
    llm_route_options.carry_excluded_pin(tctx4, "light", (MODEL, False), light_a, acting=True)
    # Unrelated Light helper completing outside acting_forced_call_scope must NOT clear acting Light's exclusion.
    llm_route_options.finish_chat_route(owner, {"model_role": "light"}, None, {})
    assert llm_route_options.carried_excluded_pin(tctx4, "light", (MODEL, False)) is not None
    # Inside forced call: attempt 0 fails with llm_output_exhausted (finish_chat_route runs!), late directive triggers attempt 1.
    seen_light_accts = []
    orig_drain = loop._drain_forced_owner_directives

    def fake_forced_light(lctx, **_kw):
        opts = task_pacing.wrapup_model_options(lctx)
        seen_light_accts.append(str(opts["model_account_override"]))
        llm_route_options.finish_chat_route(owner, {"model_role": "light"}, None, {})
        if len(seen_light_accts) == 1:
            lctx.accumulated_usage["_last_llm_error_kind"] = "llm_output_exhausted"
            lctx.accumulated_usage["_forced_response_meta"] = {"finish_reason": "length"}
            return ""
        lctx.accumulated_usage["_last_llm_error_kind"] = ""
        lctx.accumulated_usage["_forced_response_meta"] = {"author_model": MODEL, "finish_reason": "stop"}
        return "Accepted Light final"

    drain_calls = [0]
    def fake_drain(_lctx, _trace):
        drain_calls[0] += 1
        return drain_calls[0] == 2

    monkeypatch.setattr(loop, "_call_forced_model_once", fake_forced_light)
    monkeypatch.setattr(loop, "_drain_forced_owner_directives", fake_drain)
    lctx4 = loop_round_limits._RoundLimitContext(
        messages=[{"role": "user", "content": "hi"}], llm=client, active_model=MODEL, active_effort="medium",
        max_retries=0, drive_logs=tmp_path, task_id="t-r34-4", round_idx=1, event_queue=None,
        accumulated_usage={}, task_type="task", active_use_local=False, max_rounds=5,
        drive_root=tmp_path, tools=SimpleNamespace(_ctx=tctx4))
    with model_wait.operation_wait_scope(owner):
        text4, _, _ = loop_forced_finalization._forced_final_answer(
            lctx4, prompt="wrap up", fallback_text="fb4", reason_code="round_limit", _prompt_prepared=True)
    monkeypatch.setattr(loop, "_call_forced_model_once", orig_forced_once)
    monkeypatch.setattr(loop, "_drain_forced_owner_directives", orig_drain)
    assert text4 == "Accepted Light final" and seen_light_accts == ["light-a", "light-a"]
    assert llm_route_options.carried_excluded_pin(tctx4, "light", (MODEL, False)) is None  # retired after acceptance

    # P1-5: Forced plan freshness checks account_pin; sent_as(prepared=True) honors exclusion; prospective pricing survives Gemini G.
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    plan_a = SimpleNamespace(
        model=MODEL, provider="claudexor", model_role="main", account_pin="account-a",
        route_api_surface="", start_reasoning_effort="medium", first_contact_normal=None)
    tctx5 = SimpleNamespace(
        task_metadata={}, route_choice=route_choice.explicit("switch_model"),
        active_model=MODEL, active_use_local=False, context_fit_plan=plan_a, active_context_mode="max",
        model_wait_context=owner)
    owner.tool_context = tctx5
    llm_route_options.carry_excluded_pin(tctx5, "main", (MODEL, False), main_a)
    lctx5 = SimpleNamespace(tools=SimpleNamespace(_ctx=tctx5), active_model=MODEL, active_use_local=False,
                            active_effort="medium", model_role="main", messages=[{"role": "user", "content": "hi"}], tool_schemas=[])
    with model_wait.operation_wait_scope(owner):
        assert not loop_forced_finalization._plan_for_acting_route(plan_a, lctx5, "medium")  # A != C
        # Standing B exclusion with verified A -> sent_as(prepared=True) picks A (never B), and plan_b fails freshness.
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        prep5 = window_learning.sent_as(lctx5, SimpleNamespace(_ctx=tctx5), plan_a, prepared=True)
        assert str(prep5["credential_profile_id"]) == "account-a"
        plan_b = SimpleNamespace(
            model=MODEL, provider="claudexor", model_role="main", account_pin="account-b",
            route_api_surface="", start_reasoning_effort="medium", first_contact_normal=None)
        assert not loop_forced_finalization._plan_for_acting_route(plan_b, lctx5, "medium")  # B != A
        # Explicit Codex route + carried A excluding B + temporary Gemini G -> prospective_wrapup_attempt_request prices cleanly.
        monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=temp-g")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-g"}))
        priced5 = task_pacing.priced_wrapup_options(lctx5)
        assert str(priced5["model_account_override"]) == "account-a"
        req5 = task_pacing.prospective_wrapup_attempt_request(
            llm=client, messages=[{"role": "user", "content": "hi"}], model=MODEL,
            reasoning_effort="medium", tools=[], use_local=False, **priced5)
        assert req5 is not None and req5.model == MODEL

    # P1-6: Schema-2 inherited supervisor following Main's Settings move keeps subagent:leaf billing role & Economy processing.
    monkeypatch.setenv("OUROBOROS_MODEL", m2)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    monkeypatch.setenv("OUROBOROS_MODEL_PROCESSING_PREFERENCES", json.dumps({"main": "ultrafast"}))
    sup_meta = {
        "configured_subagent": {"selected_subagent_id": "leaf", "route": {"kind": "agent_session"}},
        "parent_cognitive_route": {
            "schema": 2, "chosen_by": "inherited", "follows_role": "main", "source_role": "main",
            "model": MODEL, "effort": "medium", "use_local_model": False, "credential_profile_id": "account-a",
            "processing_preference": "economy",
        },
    }
    sup_plan = SimpleNamespace(model_role="subagent:leaf", core_sha256="core")
    sup_ctx = SimpleNamespace(
        task_metadata=sup_meta, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False, context_fit_plan=sup_plan,
        primary_route={"model": MODEL, "use_local": False, "role": "subagent:leaf"},
        model_wait_context=owner)
    rebound6 = []
    orig_loop6 = loop_routes._loop
    fake_loop6 = SimpleNamespace(
        _apply_runtime_overrides=lambda c, m, l, e: (
            getattr(c, "active_model_override", None) or m,
            getattr(c, "active_use_local_override", l) if getattr(c, "active_model_override", None) else l, e),
        _rebind_context_fit_plan=lambda plan, _t, _m, **kw: (
            rebound6.append(kw) or (SimpleNamespace(model_role=kw.get("model_role", plan.model_role), core_sha256="core"), "max")))
    monkeypatch.setattr(loop_routes, "_loop", lambda: fake_loop6)
    with model_wait.operation_wait_scope(owner):
        m6, _l6, _e6, new_sup_plan, _ = loop_routes._apply_round_route_overrides(
            sup_ctx, SimpleNamespace(_ctx=sup_ctx), [], (MODEL, False, "medium"), sup_plan, "max", "max", [])
    monkeypatch.setattr(loop_routes, "_loop", orig_loop6)
    assert m6 == m2 and rebound6 and rebound6[-1]["model_role"] == "subagent:leaf"
    assert new_sup_plan.model_role == "subagent:leaf"
    sup_role, sup_acct = model_slots.task_model_binding(
        {"task_metadata": sup_meta}, context_fit_plan=new_sup_plan, send_route=(m2, False))
    assert sup_role == "subagent:leaf" and sup_acct == "account-c"
    assert model_slots.send_processing_preference(sup_meta, m2, False, sup_role, account=sup_acct) == "economy"


def test_r35_all_five_p1_regressions(live_wait, monkeypatch, tmp_path):
    """R35-P1-1..5: (1) control exit atomically captures concurrent unapplied Switch inside resolving mutation even under
    read_rows/mutate_row StoreBusy; (2) cold route preview isolates _carried_excluded_pins without mutating live ctx;
    (3) forced route rebinding retains exclusions across M1/A -> M2/C -> M2/B until reply acceptance; (4) forced resource
    waits separate acting-route watching from owner_model mailbox wake for explicit Light & following Main; (5) rebound
    forced sends enforce active same-round Retry-After deadlines and terminate safely without hitting the provider."""
    import time
    from ouroboros import (
        compatible_profiles, config, llm_route_options, loop_forced_finalization,
        loop_round_limits, owner_wait, route_choice, window_learning,
    )
    from ouroboros.failure_classification import RecoveryRoutes
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.model_wait import ModelWaitInterrupted, TaskModelWait
    from ouroboros.store import StoreBusy

    root, gateway, client, owner, _events, _decide = live_wait
    m2 = "claudexor::codex=exact-m2"
    gemini = "claudexor::gemini=temp-g"

    # P1-1: Concurrent switch saved RIGHT BEFORE resolving mutation + read_rows raising StoreBusy -> still carried & survives Pause/Resume!
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    tctx1 = SimpleNamespace(
        task_id="t-r35-1", task_attempt=1, task_started_at=100.0, task_metadata={},
        route_choice=route_choice.following("main"), active_model=MODEL, active_effort="medium",
        active_use_local=False, active_context_mode="max", context_fit_plan=None,
        primary_route={"model": MODEL, "use_local": False, "role": "main"},
        model_wait_context=owner, _owner_directives=[], drive_root=tmp_path)
    owner.tool_context = tctx1
    orig_mutate1, orig_read1 = owner.mutate_row, owner.read_rows
    injected_race = [False]

    def racing_mutate(wait_id, fn):
        def wrapped(prev):
            if prev and prev.get("state") == "waiting" and not injected_race[0]:
                # Simulate concurrent Switch landing RIGHT BEFORE the resolving mutation!
                if getattr(wrapped, "_arm", False):
                    injected_race[0] = True
                    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
                    prev = {**prev, "saved_request_id": "req-race", "_mail_write_unconfirmed": "req-race",
                            "pending_action": {"request_id": "req-race", "action": "switch", "model": MODEL,
                                               "use_local": False, "credential_profile_id": "account-b"}}
            return fn(prev)
        wrapped._arm = True
        return orig_mutate1(wait_id, wrapped)

    orig_pub1 = owner._publish
    def pub1_with_race(row, **kw):
        if kw.get("resolution") == "owner_pause":
            monkeypatch.setattr(owner, "read_rows", lambda: (_ for _ in ()).throw(StoreBusy("transient read contention")))
            monkeypatch.setattr(owner, "mutate_row", racing_mutate)
        return orig_pub1(row, **kw)

    monkeypatch.setattr(owner, "_publish", pub1_with_race)
    err1 = ClaudexorModelError(
        {"code": "quota_exceeded", "message": "quota"},
        route={"source": "codex", "credentialProfileId": "account-a"})
    err1.usage = {"claudexor": {"requested_profile": "account-a"}}
    with model_wait.operation_wait_scope(owner), owner.register_reprepare("main", lambda kw: kw, owner_model_wake=True):
        with pytest.raises(ModelWaitInterrupted) as exc1:
            owner.wait(client, err1, {
                "model": MODEL, "use_local": False, "model_role": "main", "model_account_override": None,
                "model_poll_control": lambda: "owner_pause"})
    monkeypatch.setattr(owner, "_publish", orig_pub1)
    monkeypatch.setattr(owner, "mutate_row", orig_mutate1)
    monkeypatch.setattr(owner, "read_rows", orig_read1)
    assert exc1.value.control_reason == "owner_pause" and injected_race[0]
    assert llm_route_options.carried_excluded_pin(tctx1, "main", (MODEL, False)) is not None
    state1 = json.loads(json.dumps(owner_wait.continuation_state(tctx1, [{"role": "user", "content": "hi"}], {}, {}, 1, [], set())))
    w1 = TaskModelWait(task={"id": "t-r35-1"}, drive_root=root, event_queue=None, worker_slot_held=False)
    w1.restore_continuation(state1["model_wait"], started_at=100.0)
    c1 = SimpleNamespace(
        task_id="t-r35-1", task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False, active_effort="medium", context_fit_plan=None,
        primary_route={"model": MODEL, "use_local": False, "role": "main"}, model_wait_context=w1)
    w1.tool_context = c1
    with model_wait.operation_wait_scope(w1):
        _, pin1 = window_learning.bind_send(
            SimpleNamespace(model_role="main", active_model=MODEL, active_use_local=False,
                            tools=SimpleNamespace(_ctx=c1), checked_account=None, accumulated_usage={}, round_idx=2), None)
        assert str(pin1) == "account-a"

    # P1-2: Cold route preview during temporary M2/C move must NOT mutate live ctx._carried_excluded_pins!
    monkeypatch.setenv("OUROBOROS_MODEL", m2)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    before_keys = dict(c1._carried_excluded_pins)
    fit2, _ = owner_wait._continuation_fit_route(c1, state1, state1["messages"], initial_effort="medium")
    assert fit2["model"] == m2
    assert c1._carried_excluded_pins == before_keys  # live exclusion table completely untouched!
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    with model_wait.operation_wait_scope(w1):
        _, pin2 = window_learning.bind_send(
            SimpleNamespace(model_role="main", active_model=MODEL, active_use_local=False,
                            tools=SimpleNamespace(_ctx=c1), checked_account=None, accumulated_usage={}, round_idx=2), None)
        assert str(pin2) == "account-a"

    # P1-3: Forced rebind M1/A (excluding M2/B) -> M2/C -> Settings flips to M2/B before rebound dispatch -> sends M2/C, NEVER M2/B!
    monkeypatch.setenv("OUROBOROS_MODEL", m2)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    tctx3 = SimpleNamespace(
        task_id="t-r35-3", task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False, _route_binding=(MODEL, False),
        primary_route={"model": MODEL, "use_local": False, "role": "main"},
        context_fit_plan=None, model_wait_context=owner, _owner_directives=[], drive_root=tmp_path)
    owner.tool_context = tctx3
    pin_excl_m2b = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", m2, False, "account-b"))
    llm_route_options.carry_excluded_pin(tctx3, "main", (MODEL, False), pin_excl_m2b)
    orig_rebind_route = loop_forced_finalization._bind_forced_route

    def flip_to_m2b_on_rebind(lctx):
        res = orig_rebind_route(lctx)
        if lctx.active_model == m2:
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        return res

    monkeypatch.setattr(loop_forced_finalization, "_bind_forced_route", flip_to_m2b_on_rebind)
    gateway.uploads.clear(); gateway.creates.clear()
    gateway.results = [result()]
    gateway.dispatch = ["response_received"]
    lctx3 = loop_round_limits._RoundLimitContext(
        messages=[{"role": "user", "content": "hi"}], llm=client, active_model=MODEL, active_effort="medium",
        max_retries=0, drive_logs=tmp_path, task_id="t-r35-3", round_idx=1, event_queue=None,
        accumulated_usage={}, task_type="task", active_use_local=False, max_rounds=5,
        drive_root=tmp_path, tools=SimpleNamespace(_ctx=tctx3))
    with model_wait.operation_wait_scope(owner):
        text3, _, _ = loop_forced_finalization._forced_final_answer(
            lctx3, prompt="wrap up", fallback_text="fb3", reason_code="round_limit", _prompt_prepared=True)
    monkeypatch.setattr(loop_forced_finalization, "_bind_forced_route", orig_rebind_route)
    assert text3 and len(gateway.uploads) == 1
    assert gateway.uploads[0][0]["model"] == "exact-m2"
    assert gateway.uploads[0][0]["account"] == {"mode": "pin", "profileId": "account-c"}

    # P1-4: Forced resource waits separate acting-route watching from owner_model mailbox wake.
    # (a) Explicit forced Light + auth refusal + cross-source Gemini edit -> must NOT rebind to Gemini!
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "light-a"}))
    tctx4a = SimpleNamespace(
        task_id="t-r35-4a", task_metadata={"model_role": "light"}, route_choice=route_choice.explicit("switch_model"),
        active_model=MODEL, active_use_local=False, context_fit_plan=SimpleNamespace(model_role="light"),
        primary_route={"model": MODEL, "use_local": False, "role": "light"}, model_wait_context=owner)
    owner.tool_context = tctx4a
    polls_4a = [0]

    def ctl_4a():
        polls_4a[0] += 1
        if polls_4a[0] == 1:
            monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", gemini)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "gemini-g"}))
            return None
        return "cancelled" if polls_4a[0] >= 3 else None

    auth_err4 = ClaudexorModelError(
        {"code": "auth_required", "message": "login"},
        route={"source": "codex", "credentialProfileId": "light-a"})
    with model_wait.operation_wait_scope(owner), compatible_profiles.acting_forced_call_scope():
        with pytest.raises(ModelWaitInterrupted) as exc4a:
            owner.wait(client, auth_err4, {
                "model": MODEL, "use_local": False, "model_role": "light", "model_account_override": None,
                "model_poll_control": ctl_4a})
    assert exc4a.value.control_reason == "cancelled"  # stayed on wait, never silently rebound to Gemini!

    # (b) Forced following Main + auth refusal + Settings move to M2 -> wakes ROUTE_MOVED_WAKE immediately (never parks)!
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    tctx4b = SimpleNamespace(
        task_id="t-r35-4b", task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False, _route_binding=(MODEL, False),
        primary_route={"model": MODEL, "use_local": False, "role": "main"}, model_wait_context=owner)
    owner.tool_context = tctx4b
    polls_4b = [0]

    def ctl_4b():
        polls_4b[0] += 1
        if polls_4b[0] == 1:
            monkeypatch.setenv("OUROBOROS_MODEL", m2)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
            return None
        return "cancelled" if polls_4b[0] >= 3 else None

    with model_wait.operation_wait_scope(owner), compatible_profiles.acting_forced_call_scope():
        with pytest.raises(ModelWaitInterrupted) as exc4b:
            owner.wait(client, auth_err4, {
                "model": MODEL, "use_local": False, "model_role": "main", "model_account_override": None,
                "model_poll_control": ctl_4b})
    assert exc4b.value.control_reason == route_choice.ROUTE_MOVED_WAKE

    # P1-5: Active same-round Retry-After on M2/C blocks rebound forced send (zero provider calls, safe termination)!
    monkeypatch.setenv("OUROBOROS_MODEL", m2)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    tctx5 = SimpleNamespace(
        task_id="t-r35-5", task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False, _route_binding=(MODEL, False),
        primary_route={"model": MODEL, "use_local": False, "role": "main"},
        context_fit_plan=None, model_wait_context=owner, _owner_directives=[], drive_root=tmp_path)
    owner.tool_context = tctx5
    llm_route_options.carry_excluded_pin(
        tctx5, "main", (MODEL, False),
        llm_route_options.settings_pin("account-a", (MODEL, False, "account-a"), verified_retry=True,
                                       restore_none=True, ignored_slot=("main", MODEL, False, "account-b")))
    usage5 = {
        "execution_id": "exec-r35-5",
        "llm_call_refs": [{
            "round_id": "exec-r35-5:round:1", "model": m2, "use_local": False, "model_role": "main",
            "failure_code": "rate_limit", "requested_profile": "account-c",
            "retry_after_until_ts": time.time() + 300.0,
        }],
    }
    assert RecoveryRoutes(usage5, 1).holds((m2, False, "account-c"))[0]
    gateway.uploads.clear(); gateway.creates.clear()
    gateway.results = [result()]
    gateway.dispatch = ["response_received"]
    lctx5 = loop_round_limits._RoundLimitContext(
        messages=[{"role": "user", "content": "hi"}], llm=client, active_model=MODEL, active_effort="medium",
        max_retries=0, drive_logs=tmp_path, task_id="t-r35-5", round_idx=1, event_queue=None,
        accumulated_usage=usage5, task_type="task", active_use_local=False, max_rounds=5,
        drive_root=tmp_path, tools=SimpleNamespace(_ctx=tctx5))
    with model_wait.operation_wait_scope(owner):
        text5, out_usage5, _ = loop_forced_finalization._forced_final_answer(
            lctx5, prompt="wrap up", fallback_text="fb5", reason_code="round_limit", _prompt_prepared=True)
    assert gateway.creates == [] and gateway.uploads == [] and text5 == "fb5" and out_usage5.get("execution_status") == "failed"


def test_r36_all_six_p1_regressions(live_wait, monkeypatch, tmp_path):
    """R36-P1-1..6: (1) forced rebind resolves destination & account in one snapshot and rejects excluded M2/B;
    (2) ordinary round route movement M1/A (excl M2/B) -> M2/C -> M2/B preserves exclusion until acceptance;
    (3) forced resource-wait retries recheck Retry-After before nested dispatch; (4) same-model forced account recovery
    without a fit plan reads error.previous_error and succeeds on C; (5) non-Main receipt rollback (pending_action
    with persist_role and popped _settings_unwritten_request_id, no saved_request_id) preserves exclusion across pause;
    (6) exhausted StoreBusy retries preserve owner_pause, stop quota clock, and owe canonical settlement via custody_owed."""
    import time
    from ouroboros import (
        compatible_profiles, config, custody_owed, llm_route_options, loop_forced_finalization,
        loop_round_limits, loop_routes, owner_wait, route_choice, window_learning,
    )
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.model_wait import ModelWaitInterrupted, TaskModelWait
    from ouroboros.store import StoreBusy

    root, gateway, client, owner, _events, _decide = live_wait
    m2 = "claudexor::codex=exact-m2"

    # P1-1: Forced rebind sees M2/B (excluded!) directly inside single snapshot -> refuses rebind, never selects B!
    monkeypatch.setenv("OUROBOROS_MODEL", m2)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    tctx1 = SimpleNamespace(
        task_id="t-r36-1", task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False, _route_binding=(MODEL, False),
        primary_route={"model": MODEL, "use_local": False, "role": "main"},
        context_fit_plan=None, model_wait_context=owner, _owner_directives=[], drive_root=tmp_path)
    owner.tool_context = tctx1
    pin_m1a_excl_m2b = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", m2, False, "account-b"))
    llm_route_options.carry_excluded_pin(tctx1, "main", (MODEL, False), pin_m1a_excl_m2b)
    lctx1 = SimpleNamespace(active_model=MODEL, active_use_local=False, llm=client, messages=[], task_id="t-r36-1", drive_root=tmp_path)
    with model_wait.operation_wait_scope(owner):
        assert not compatible_profiles.rebind_forced_on_wake(
            lctx1, tctx1, ModelWaitInterrupted(route_choice.ROUTE_MOVED_WAKE, role="main"),
            rebind_route_fn=lambda _c: False)
        assert lctx1.active_model == MODEL
        assert llm_route_options.carried_excluded_pin(tctx1, "main", (MODEL, False)) is not None

    # P1-2: Ordinary round move M1/A (excl M2/B) -> M2/C -> Settings flips to M2/B after fit -> bind_send selects C, never B!
    monkeypatch.setenv("OUROBOROS_MODEL", m2)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    plan2 = SimpleNamespace(model_role="main", core_sha256="core")
    tctx2 = SimpleNamespace(
        task_id="t-r36-2", task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False, _route_binding=(MODEL, False),
        primary_route={"model": MODEL, "use_local": False, "role": "main"},
        context_fit_plan=plan2, model_wait_context=owner)
    owner.tool_context = tctx2
    llm_route_options.carry_excluded_pin(tctx2, "main", (MODEL, False), pin_m1a_excl_m2b)
    orig_loop2 = loop_routes._loop
    fake_loop2 = SimpleNamespace(
        _apply_runtime_overrides=lambda c, m, l, e: (
            getattr(c, "active_model_override", None) or m,
            getattr(c, "active_use_local_override", l) if getattr(c, "active_model_override", None) else l, e),
        _rebind_context_fit_plan=lambda p, _t, _m, **kw: (
            SimpleNamespace(model_role=kw.get("model_role", p.model_role), core_sha256="core"), "max"))
    monkeypatch.setattr(loop_routes, "_loop", lambda: fake_loop2)
    with model_wait.operation_wait_scope(owner):
        m_out, _l_out, _e_out, p_out, _ = loop_routes._apply_round_route_overrides(
            tctx2, SimpleNamespace(_ctx=tctx2), [], (MODEL, False, "medium"), plan2, "max", "max", [])
    monkeypatch.setattr(loop_routes, "_loop", orig_loop2)
    assert m_out == m2
    # Return Settings to excluded M2/B before bind_send!
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    with model_wait.operation_wait_scope(owner):
        call2 = SimpleNamespace(
            model_role="main", active_model=m2, active_use_local=False,
            tools=SimpleNamespace(_ctx=tctx2), checked_account=None, accumulated_usage={}, round_idx=1)
        r2, pin2 = window_learning.bind_send(call2, p_out)
        assert r2 == "main" and str(pin2) == "account-c"

    # P1-3: Forced resource-wait retry rechecks Retry-After before nested dispatch!
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    tctx3 = SimpleNamespace(
        task_id="t-r36-3", task_metadata={}, route_choice=route_choice.explicit("switch_model"),
        active_model=MODEL, active_use_local=False, context_fit_plan=None,
        primary_route={"model": MODEL, "use_local": False, "role": "main"},
        model_wait_context=owner, _owner_directives=[], drive_root=tmp_path)
    owner.tool_context = tctx3
    usage3 = {
        "execution_id": "exec-r36-3",
        "llm_call_refs": [{
            "round_id": "exec-r36-3:round:1", "model": MODEL, "use_local": False, "model_role": "main",
            "failure_code": "rate_limit", "requested_profile": "account-b",
            "retry_after_until_ts": time.time() + 300.0,
        }],
    }
    orig_pub3 = owner._publish
    switched_to_b = [False]

    def pub3_flip_to_b(row, **kw):
        res = orig_pub3(row, **kw)
        if not kw.get("resolution") and not switched_to_b[0]:
            switched_to_b[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        return res

    monkeypatch.setattr(owner, "_publish", pub3_flip_to_b)
    monkeypatch.setattr(client, "claudexor_model_catalog",
                        lambda source, profile=None, **_k: {"source": source, "credentialProfileId": profile or "", "models": [{"id": "exact-model"}]})
    gateway.uploads.clear(); gateway.creates.clear(); gateway.accepted_operations.clear()
    gateway.results = [result(outcome="failed", problem={"code": "auth_required", "message": "login"}), result()]
    gateway.dispatch = ["response_received", "response_received"]
    lctx3 = loop_round_limits._RoundLimitContext(
        messages=[{"role": "user", "content": "hi"}], llm=client, active_model=MODEL, active_effort="medium",
        max_retries=0, drive_logs=tmp_path, task_id="t-r36-3", round_idx=1, event_queue=None,
        accumulated_usage=usage3, task_type="task", active_use_local=False, max_rounds=5,
        drive_root=tmp_path, tools=SimpleNamespace(_ctx=tctx3))
    with model_wait.operation_wait_scope(owner):
        text3, out_usage3, _ = loop_forced_finalization._forced_final_answer(
            lctx3, prompt="wrap up", fallback_text="fb3", reason_code="round_limit", _prompt_prepared=True)
    monkeypatch.setattr(owner, "_publish", orig_pub3)
    # Only the initial auth-refused A send ran; B's wait-recovery retry was blocked by Retry-After!
    assert len(gateway.uploads) == 1 and gateway.uploads[0][0]["account"] == {"mode": "pin", "profileId": "account-a"}
    assert text3 == "fb3" and out_usage3.get("execution_status") == "failed"

    # P1-4: Same-model forced account recovery (A -> C) without a fit plan succeeds on C via error.previous_error!
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    tctx4 = SimpleNamespace(
        task_id="t-r36-4", task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False, _route_binding=(MODEL, False),
        primary_route={"model": MODEL, "use_local": False, "role": "main"},
        context_fit_plan=None, model_wait_context=owner, _owner_directives=[], drive_root=tmp_path)
    owner.tool_context = tctx4
    flipped_to_c = [False]

    def pub4_flip_to_c(row, **kw):
        res = orig_pub3(row, **kw)
        if not kw.get("resolution") and not flipped_to_c[0]:
            flipped_to_c[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
        return res

    monkeypatch.setattr(owner, "_publish", pub4_flip_to_c)
    gateway.uploads.clear(); gateway.creates.clear(); gateway.accepted_operations.clear()
    gateway.results = [result(outcome="failed", problem={"code": "auth_required", "message": "login"}), result()]
    gateway.dispatch = ["response_received", "response_received"]
    lctx4 = loop_round_limits._RoundLimitContext(
        messages=[{"role": "user", "content": "hi"}], llm=client, active_model=MODEL, active_effort="medium",
        max_retries=0, drive_logs=tmp_path, task_id="t-r36-4", round_idx=1, event_queue=None,
        accumulated_usage={}, task_type="task", active_use_local=False, max_rounds=5,
        drive_root=tmp_path, tools=SimpleNamespace(_ctx=tctx4))
    with model_wait.operation_wait_scope(owner):
        text4, _, _ = loop_forced_finalization._forced_final_answer(
            lctx4, prompt="wrap up", fallback_text="fb4", reason_code="round_limit", _prompt_prepared=True)
    monkeypatch.setattr(owner, "_publish", orig_pub3)
    assert text4 and text4 != "fb4" and len(gateway.uploads) == 2
    assert [u[0]["account"] for u in gateway.uploads] == [
        {"mode": "pin", "profileId": "account-a"}, {"mode": "pin", "profileId": "account-c"}]

    # P1-5: Non-Main Light receipt rollback (pending_action with persist_role=True, no saved_request_id, no _settings_unwritten_request_id)
    # preserves exclusion across owner_pause + JSON continuation restore!
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "light-a"}))
    tctx5 = SimpleNamespace(
        task_id="t-r36-5", task_attempt=1, task_started_at=100.0, task_metadata={"model_role": "light"},
        route_choice=route_choice.following("light"), active_model=MODEL, active_effort="medium",
        active_use_local=False, active_context_mode="max", context_fit_plan=SimpleNamespace(model_role="light"),
        primary_route={"model": MODEL, "use_local": False, "role": "light"},
        model_wait_context=owner, _owner_directives=[], drive_root=tmp_path)
    owner.tool_context = tctx5
    rolled_back = [False]

    def pub5_rollback(row, **kw):
        res = orig_pub3(row, **kw)
        if not kw.get("resolution") and not rolled_back[0]:
            rolled_back[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "light-b"}))
            # Armed persistent Light Switch whose receipt + repair both rolled back: no saved_request_id, no _settings_unwritten_request_id!
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row),
                "pending_action": {"request_id": "req-light-rb", "action": "switch", "persist_role": True,
                                   "model": MODEL, "use_local": False, "credential_profile_id": "light-b"}})
        return res

    monkeypatch.setattr(owner, "_publish", pub5_rollback)
    err5 = ClaudexorModelError(
        {"code": "quota_exceeded", "message": "quota"},
        route={"source": "codex", "credentialProfileId": "light-a"})
    err5.usage = {"claudexor": {"requested_profile": "light-a"}}
    with model_wait.operation_wait_scope(owner), owner.register_reprepare("light", lambda kw: kw, owner_model_wake=True):
        with pytest.raises(ModelWaitInterrupted) as exc5:
            owner.wait(client, err5, {
                "model": MODEL, "use_local": False, "model_role": "light", "model_account_override": None,
                "model_poll_control": lambda: "owner_pause" if rolled_back[0] else None})
    monkeypatch.setattr(owner, "_publish", orig_pub3)
    assert exc5.value.control_reason == "owner_pause"
    state5 = json.loads(json.dumps(owner_wait.continuation_state(tctx5, [{"role": "user", "content": "hi"}], {}, {}, 1, [], set())))
    w5 = TaskModelWait(task={"id": "t-r36-5"}, drive_root=root, event_queue=None, worker_slot_held=False)
    w5.restore_continuation(state5["model_wait"], started_at=100.0)
    c5 = SimpleNamespace(
        task_id="t-r36-5", task_metadata={"model_role": "light"}, route_choice=route_choice.following("light"),
        active_model=MODEL, active_use_local=False, active_effort="medium",
        context_fit_plan=SimpleNamespace(model_role="light"),
        primary_route={"model": MODEL, "use_local": False, "role": "light"}, model_wait_context=w5)
    w5.tool_context = c5
    with model_wait.operation_wait_scope(w5):
        _, pin5 = window_learning.bind_send(
            SimpleNamespace(model_role="light", active_model=MODEL, active_use_local=False,
                            tools=SimpleNamespace(_ctx=c5), checked_account=None, accumulated_usage={}, round_idx=2),
            c5.context_fit_plan)
        assert str(pin5) == "light-a"

    # P1-6: 5 consecutive StoreBusy failures preserve ModelWaitInterrupted('owner_pause'), stop quota clock, and owe canonical settlement!
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    tctx6 = SimpleNamespace(
        task_id="t-r36-6", task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False, primary_route={"model": MODEL, "use_local": False, "role": "main"},
        model_wait_context=owner)
    owner.tool_context = tctx6
    busy_count = [0]
    wid6 = [""]

    def pub6_always_busy_on_exit(row, **kw):
        if kw.get("resolution") == "owner_pause":
            busy_count[0] += 1
            raise StoreBusy("store locked")
        wid6[0] = row["wait_id"]
        return orig_pub3(row, **kw)

    monkeypatch.setattr(owner, "_publish", pub6_always_busy_on_exit)
    err6 = ClaudexorModelError(
        {"code": "quota_exceeded", "message": "quota"},
        route={"source": "codex", "credentialProfileId": "account-a"})
    err6.usage = {"claudexor": {"requested_profile": "account-a"}}
    with model_wait.operation_wait_scope(owner), owner.register_reprepare("main", lambda kw: kw, owner_model_wake=True):
        with pytest.raises(ModelWaitInterrupted) as exc6:
            owner.wait(client, err6, {
                "model": MODEL, "use_local": False, "model_role": "main", "model_account_override": None,
                "model_poll_control": lambda: "owner_pause"})
    monkeypatch.setattr(owner, "_publish", orig_pub3)
    assert exc6.value.control_reason == "owner_pause" and busy_count[0] == 5
    assert not owner.quota_clock_snapshot()["active"]
    assert owner.waits[wid6[0]]["state"] == "resolved" and owner.waits[wid6[0]]["resolution"] == "owner_pause"
    assert wid6[0] in getattr(owner, "_unsettled_wait_exits", {})
    assert any(f"model_wait_exit:{wid6[0]}" in lbl for lbl in custody_owed.labels())
    custody_owed.drain()
    assert wid6[0] not in getattr(owner, "_unsettled_wait_exits", {})
    canonical6 = owner.read_rows()[wid6[0]]
    assert canonical6["state"] == "resolved" and canonical6["resolution"] == "owner_pause"


def test_r37_all_four_p1_regressions(live_wait, monkeypatch, tmp_path):
    """R37-P1-1..4: (1) forced adapter auth_changed repair rechecks Retry-After before rebuilt physical dispatch;
    (2) explicit M1/A retaining M2/B exclusion never returns to excluded primary M2/B via fallback_candidates /
    named_route_binding / bind_send; (3) persistent StoreBusy across wait exit & continuation_state stages unsettled
    wait identity so cold resume reconciles exclusions even after late custody_owed.drain(); (4) deferred settlement
    publishes monotonic resolved task_model_wait event with stopped union quota clock so supervisor execution clock advances."""
    import queue as queue_mod
    import time
    from ouroboros import (
        config, custody_owed, lead_fact, llm_route_options, loop_forced_finalization,
        loop_round_limits, loop_routes, owner_wait, route_choice, window_learning,
    )
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.model_wait import ModelWaitInterrupted, TaskModelWait
    from ouroboros.store import StoreBusy
    from supervisor import queue_timeouts, task_model_wait as sup_tmw

    root, gateway, client, owner, _events, _decide = live_wait
    m2 = "claudexor::codex=exact-m2"

    # P1-1: Forced adapter-internal auth_changed repair switches A -> C where C has 300s Retry-After -> blocked before 2nd dispatch!
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    tctx1 = SimpleNamespace(
        task_id="t-r37-1", task_metadata={}, route_choice=route_choice.explicit("switch_model"),
        active_model=MODEL, active_use_local=False, context_fit_plan=None,
        primary_route={"model": MODEL, "use_local": False, "role": "main"},
        model_wait_context=owner, _owner_directives=[], drive_root=tmp_path)
    owner.tool_context = tctx1
    pin_a_excl_b = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", MODEL, False, "account-b"))
    llm_route_options.carry_excluded_pin(tctx1, "main", (MODEL, False), pin_a_excl_b)
    usage1 = {
        "execution_id": "exec-r37-1",
        "llm_call_refs": [{
            "round_id": "exec-r37-1:round:1", "model": MODEL, "use_local": False, "model_role": "main",
            "failure_code": "rate_limit", "requested_profile": "account-c",
            "retry_after_until_ts": time.time() + 300.0,
        }],
    }
    gateway.uploads.clear(); gateway.creates.clear(); gateway.accepted_operations.clear()
    gateway.results = [result(outcome="failed", problem={"code": "auth_changed", "message": "reauth"}), result()]
    gateway.dispatch = ["not_started", "response_received"]
    orig_upload = gateway.upload_model_request

    def upload_flip_to_c(payload, **kw):
        res = orig_upload(payload, **kw)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
        return res

    monkeypatch.setattr(gateway, "upload_model_request", upload_flip_to_c)
    lctx1 = loop_round_limits._RoundLimitContext(
        messages=[{"role": "user", "content": "hi"}], llm=client, active_model=MODEL, active_effort="medium",
        max_retries=0, drive_logs=tmp_path, task_id="t-r37-1", round_idx=1, event_queue=None,
        accumulated_usage=usage1, task_type="task", active_use_local=False, max_rounds=5,
        drive_root=tmp_path, tools=SimpleNamespace(_ctx=tctx1))
    with model_wait.operation_wait_scope(owner):
        text1, out_usage1, _ = loop_forced_finalization._forced_final_answer(
            lctx1, prompt="wrap up", fallback_text="fb1", reason_code="round_limit", _prompt_prepared=True)
    monkeypatch.setattr(gateway, "upload_model_request", orig_upload)
    assert len(gateway.uploads) == 1 and gateway.uploads[0][0]["account"] == {"mode": "pin", "profileId": "account-a"}
    assert text1 == "fb1" and out_usage1.get("execution_status") == "failed"

    # P1-2: Explicit M1/A retaining M2/B exclusion -> Settings moves M2/C (refreshing primary) -> returns to M2/B ->
    # fallback_candidates skips excluded M2/B, named_route_binding never returns B, bind_send rejects self-excluded B!
    monkeypatch.setenv("OUROBOROS_MODEL", m2)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    tctx2 = SimpleNamespace(
        task_id="t-r37-2", task_metadata={}, route_choice=route_choice.explicit("switch_model"),
        active_model=MODEL, active_use_local=False, _route_binding=(MODEL, False),
        primary_route={"model": MODEL, "use_local": False, "role": "main"},
        model_wait_context=owner)
    owner.tool_context = tctx2
    pin_m1a_excl_m2b = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", m2, False, "account-b"))
    llm_route_options.carry_excluded_pin(tctx2, "main", (MODEL, False), pin_m1a_excl_m2b)
    # Settings moves to M2/C: opening-choice refreshes primary["model"] = M2 while acting route stays explicit M1/A.
    assert route_choice.round_route(tctx2, None, (MODEL, False)) is None
    assert tctx2.primary_route["model"] == m2
    # Settings returns to excluded M2/B!
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    with model_wait.operation_wait_scope(owner):
        cands2 = loop_routes.fallback_candidates(tctx2, MODEL, False, "main", owner)
        assert all(c[0] != m2 for c in cands2)
        _m2n, _l2n, pin2n = lead_fact.named_route_binding(m2, False, "main", tool_ctx=tctx2)
        assert str(pin2n or "") != "account-b"
        bad_self_b = llm_route_options.settings_pin(
            "account-b", (m2, False, "account-b"), verified_retry=True, restore_none=True,
            ignored_slot=("main", m2, False, "account-b"))
        with pytest.raises(ModelWaitInterrupted) as exc2:
            window_learning.bind_send(
                SimpleNamespace(model_role="main", active_model=m2, active_use_local=False,
                                tools=SimpleNamespace(_ctx=tctx2), checked_account=bad_self_b,
                                accumulated_usage={}, round_idx=1), None)
        assert exc2.value.control_reason == route_choice.ROUTE_MOVED_WAKE

    # P1-3: Persistent StoreBusy across wait exit AND continuation_state -> late custody_owed.drain() runs ->
    # fresh cold-resumed waiter/ctx reconciles armed Light exclusion from resolved canonical row and sends light-a!
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "light-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    tctx3 = SimpleNamespace(
        task_id="t-r37-3", task_attempt=1, task_started_at=100.0, task_metadata={"model_role": "light"},
        route_choice=route_choice.following("light"), active_model=MODEL, active_effort="medium",
        active_use_local=False, active_context_mode="max", context_fit_plan=SimpleNamespace(model_role="light"),
        primary_route={"model": MODEL, "use_local": False, "role": "light"},
        model_wait_context=owner, _owner_directives=[], drive_root=tmp_path)
    owner.tool_context = tctx3
    orig_pub3, orig_read3 = owner._publish, owner.read_rows
    armed3 = [False]

    def pub3_busy_after_arm(row, **kw):
        if kw.get("resolution") == "owner_pause":
            raise StoreBusy("exit write busy")
        res = orig_pub3(row, **kw)
        if not kw.get("resolution") and not armed3[0]:
            armed3[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "light-b"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row),
                "pending_action": {"request_id": "req-r37-light", "action": "switch", "persist_role": True,
                                   "model": MODEL, "use_local": False, "credential_profile_id": "light-b"}})
            monkeypatch.setattr(owner, "read_rows", lambda: (_ for _ in ()).throw(StoreBusy("read busy")))
        return res

    monkeypatch.setattr(owner, "_publish", pub3_busy_after_arm)
    err3 = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota"},
        route={"source": "codex", "credentialProfileId": "light-a"})
    err3.usage = {"claudexor": {"requested_profile": "light-a"}}
    with model_wait.operation_wait_scope(owner), owner.register_reprepare("light", lambda kw: kw, owner_model_wake=True):
        with pytest.raises(ModelWaitInterrupted) as exc3:
            owner.wait(client, err3, {
                "model": MODEL, "use_local": False, "model_role": "light", "model_account_override": None,
                "model_poll_control": lambda: "owner_pause" if armed3[0] else None})
    assert exc3.value.control_reason == "owner_pause"
    # Serialize continuation WHILE store is STILL busy!
    state3 = json.loads(json.dumps(owner_wait.continuation_state(tctx3, [{"role": "user", "content": "hi"}], {}, {}, 1, [], set())))
    assert "__unsettled_waits__" in state3.get("carried_excluded_pins", {})
    # Restore store readability and run late custody_owed.drain() on the old live process!
    monkeypatch.setattr(owner, "_publish", orig_pub3)
    monkeypatch.setattr(owner, "read_rows", orig_read3)
    custody_owed.drain()
    # Cold resume into a fresh waiter & fresh context using the earlier continuation JSON!
    w3 = TaskModelWait(task={"id": "t-r37-3"}, drive_root=root, event_queue=None, worker_slot_held=False,
                       rows_reader=orig_read3)
    w3.restore_continuation(state3["model_wait"], started_at=100.0)
    c3 = SimpleNamespace(
        task_id="t-r37-3", task_metadata={"model_role": "light"}, route_choice=route_choice.following("light"),
        active_model=MODEL, active_use_local=False, active_effort="medium",
        context_fit_plan=SimpleNamespace(model_role="light"),
        primary_route={"model": MODEL, "use_local": False, "role": "light"}, model_wait_context=w3)
    w3.tool_context = c3
    with model_wait.operation_wait_scope(w3):
        _, pin3 = window_learning.bind_send(
            SimpleNamespace(model_role="light", active_model=MODEL, active_use_local=False,
                            tools=SimpleNamespace(_ctx=c3), checked_account=None, accumulated_usage={}, round_idx=2),
            c3.context_fit_plan)
        assert str(pin3) == "light-a"

    # P1-4: Deferred settlement on confirmed subscription_window_exhausted publishes monotonic resolved event with
    # stopped quota clock so supervisor clears model_waiting and execution_elapsed_seconds advances normally!
    ev_q = queue_mod.Queue()
    w4 = TaskModelWait(task={"id": "t-r37-4", "chat_id": 1}, drive_root=root, event_queue=ev_q, worker_slot_held=True,
                       row_mutator=owner.mutate_row, rows_reader=orig_read3)
    tctx4 = SimpleNamespace(
        task_id="t-r37-4", task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False, primary_route={"model": MODEL, "use_local": False, "role": "main"},
        model_wait_context=w4)
    w4.tool_context = tctx4
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    orig_pub4 = w4._publish

    def pub4_busy_on_pause(row, **kw):
        if kw.get("resolution") == "owner_pause":
            raise StoreBusy("busy")
        return orig_pub4(row, **kw)

    monkeypatch.setattr(w4, "_publish", pub4_busy_on_pause)
    err4 = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota"},
        route={"source": "codex", "credentialProfileId": "account-a"})
    err4.usage = {"claudexor": {"requested_profile": "account-a"}}
    err4.physical_attempt_capture = SimpleNamespace(state="settled", model=MODEL, connection_profile=None)
    with model_wait.operation_wait_scope(w4), w4.register_reprepare("main", lambda kw: kw, owner_model_wake=True):
        with pytest.raises(ModelWaitInterrupted) as exc4:
            w4.wait(client, err4, {
                "model": MODEL, "use_local": False, "model_role": "main", "model_account_override": None,
                "model_poll_control": lambda: "owner_pause"})
    assert exc4.value.control_reason == "owner_pause"
    monkeypatch.setattr(w4, "_publish", orig_pub4)
    # Apply the initial waiting event into a supervisor RUNNING meta row!
    sup_meta = {"task": {"id": "t-r37-4", "model_wait_owner_id": w4.owner_id}, "attempt": w4.attempt, "started_at": time.time() - 10.0}
    sup_ctx = SimpleNamespace(RUNNING={"t-r37-4": sup_meta}, DRIVE_ROOT=root, bridge=SimpleNamespace(push_log=lambda _p: None))
    while not ev_q.empty():
        sup_tmw.handle_task_model_wait(ev_q.get_nowait(), sup_ctx)
    assert sup_tmw.model_waiting(sup_meta) and sup_meta["model_wait_quota_clock"]["active"] is True
    # Now drain deferred settlement -> must publish monotonic resolved event stopping supervisor's quota clock!
    custody_owed.drain()
    drained_events = []
    while not ev_q.empty():
        ev = ev_q.get_nowait()
        drained_events.append(ev)
        sup_tmw.handle_task_model_wait(ev, sup_ctx)
    assert drained_events and drained_events[-1]["state"] == "resolved"
    assert not sup_tmw.model_waiting(sup_meta) and sup_meta["model_wait_quota_clock"]["active"] is False
    now0 = time.time()
    e0 = queue_timeouts.execution_elapsed_seconds(sup_meta, now0)
    e1 = queue_timeouts.execution_elapsed_seconds(sup_meta, now0 + 60.0)
    assert e1 - e0 >= 59.0


def test_r38_all_three_p1_and_read_waits_regressions(live_wait, monkeypatch, tmp_path):
    """R38 regressions: (1) cold resume holds provisional pre-wait pin through continued StoreBusy in preview/bind
    and reconciles before dispatch (plus disk fallback read_waits without waiter), (2) saved switch matching the
    acting binding never self-excludes into a redial loop or forced inconsistency, (3) active execution drains owed
    quota-wait settlements automatically before/during the next model call without explicit drain."""
    import queue as queue_mod
    import time
    from ouroboros import config, custody_owed, llm_route_options, owner_wait, route_choice, task_results, window_learning
    from ouroboros.compatible_profiles import resolve_carried_wrapup_account, settings_pin
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.model_wait import ModelWaitInterrupted, TaskModelWait
    from ouroboros.store import StoreBusy
    from supervisor import queue_timeouts, task_model_wait as sup_tmw
    from tests._native_model_testing import result

    root, gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)

    # R38-P1-1: Continued StoreBusy across preview and bind_send -> readability returns before dispatch -> sends light-a
    # (never light-b); also verify continued StoreBusy AT dispatch still holds light-a; also verify read_waits with no waiter.
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "light-a"}))
    tctx1 = SimpleNamespace(
        task_id="t-r38-1", task_attempt=1, task_started_at=100.0, task_metadata={"model_role": "light"},
        route_choice=route_choice.following("light"), active_model=MODEL, active_effort="medium",
        active_use_local=False, active_context_mode="max", context_fit_plan=SimpleNamespace(model_role="light"),
        primary_route={"model": MODEL, "use_local": False, "role": "light"},
        model_wait_context=owner, _owner_directives=[], drive_root=tmp_path)
    owner.tool_context = tctx1
    orig_pub1, orig_read1 = owner._publish, owner.read_rows
    armed1 = [False]

    def pub1_busy(row, **kw):
        if kw.get("resolution") == "owner_pause":
            raise StoreBusy("exit busy")
        res = orig_pub1(row, **kw)
        if not kw.get("resolution") and not armed1[0]:
            armed1[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "light-b"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "saved_request_id": "req-r38-1",
                "pending_action": {"request_id": "req-r38-1", "action": "switch", "persist_role": True,
                                   "model": MODEL, "use_local": False, "credential_profile_id": "light-b"}})
            monkeypatch.setattr(owner, "read_rows", lambda: (_ for _ in ()).throw(StoreBusy("read busy")))
        return res

    monkeypatch.setattr(owner, "_publish", pub1_busy)
    err1 = ClaudexorModelError({"code": "subscription_window_exhausted", "message": "quota"},
                               route={"source": "codex", "credentialProfileId": "light-a"})
    err1.usage = {"claudexor": {"requested_profile": "light-a"}}
    with model_wait.operation_wait_scope(owner), owner.register_reprepare("light", lambda kw: kw, owner_model_wake=True):
        with pytest.raises(ModelWaitInterrupted) as exc1:
            owner.wait(client, err1, {"model": MODEL, "use_local": False, "model_role": "light",
                                      "model_account_override": None, "model_poll_control": lambda: "owner_pause" if armed1[0] else None})
    assert exc1.value.control_reason == "owner_pause"
    state1 = json.loads(json.dumps(owner_wait.continuation_state(tctx1, [{"role": "user", "content": "hi"}], {}, {}, 1, [], set())))
    monkeypatch.setattr(owner, "_publish", orig_pub1)
    monkeypatch.setattr(owner, "read_rows", orig_read1)
    custody_owed.drain()
    # Cold resume with canonical reads STILL raising StoreBusy during preview AND bind_send, then restored before dispatch!
    busy_flag = [True]

    def gated_read1():
        if busy_flag[0]:
            raise StoreBusy("still busy")
        return orig_read1()

    w1 = TaskModelWait(task={"id": "t-r38-1"}, drive_root=root, event_queue=None, worker_slot_held=False, rows_reader=gated_read1)
    w1.restore_continuation(state1["model_wait"], started_at=100.0)
    c1 = SimpleNamespace(
        task_id="t-r38-1", task_metadata={"model_role": "light"}, route_choice=route_choice.following("light"),
        active_model=MODEL, active_use_local=False, active_effort="medium",
        context_fit_plan=SimpleNamespace(model_role="light"),
        primary_route={"model": MODEL, "use_local": False, "role": "light"}, model_wait_context=w1, drive_root=tmp_path)
    w1.tool_context = c1
    prev_route1, _ = owner_wait._continuation_fit_route(c1, state1, state1["messages"], initial_effort="medium")
    assert str(prev_route1["credential_profile_id"]) == "light-a"
    with model_wait.operation_wait_scope(w1):
        _, bound_pin1 = window_learning.bind_send(
            SimpleNamespace(model_role="light", active_model=MODEL, active_use_local=False,
                            tools=SimpleNamespace(_ctx=c1), checked_account=None, accumulated_usage={}, round_idx=2),
            c1.context_fit_plan)
        assert str(bound_pin1) == "light-a" and getattr(bound_pin1, "unsettled_provisional", False)
        # Even if StoreBusy persists at dispatch, route_projection_pin & send_account_pin still return light-a (never light-b)
        still_busy_pin, _ = llm_route_options.route_projection_pin(w1, "light", MODEL, False, bound_pin1, round_wake=True)
        assert str(still_busy_pin) == "light-a"
        assert llm_route_options.send_account_pin("light", MODEL, still_busy_pin) == "light-a"
        # Restore readability right before dispatch -> upgrades provisional pin to canonical exclusion pin on light-a!
        busy_flag[0] = False
        reconciled_pin, _ = llm_route_options.route_projection_pin(w1, "light", MODEL, False, bound_pin1, round_wake=True)
        assert str(reconciled_pin) == "light-a" and getattr(reconciled_pin, "ignored_slot", ())
        assert not getattr(reconciled_pin, "unsettled_provisional", False)
        assert llm_route_options.send_account_pin("light", MODEL, reconciled_pin) == "light-a"
        # Also verify direct None dispatch after readability restores still reconciles onto light-a, never light-b!
        gateway.uploads.clear(); gateway.creates.clear(); gateway.accepted_operations.clear()
        gateway.results = [result()]
        client.chat([{"role": "user", "content": "hi"}], model=MODEL, model_role="light", model_account_override=bound_pin1)
        assert gateway.uploads[-1][0]["account"]["profileId"] == "light-a"

    # Unranked defect: context_start_route with unsettled checkpoint and NO attached waiter uses model_wait.read_waits!
    disk_task = "t-r38-disk"
    task_results.write_task_result(tmp_path, disk_task, "running", model_waits=orig_read1())
    disk_state = json.loads(json.dumps(state1))
    disk_state["task_id"] = disk_task
    for entry in disk_state["carried_excluded_pins"]["__unsettled_waits__"]:
        entry["drive_root"], entry["task_id"] = str(tmp_path), disk_task
    c_no_waiter = SimpleNamespace(
        task_id=disk_task, task_metadata={"model_role": "light"}, route_choice=route_choice.following("light"),
        active_model=MODEL, active_use_local=False, active_effort="medium",
        context_fit_plan=SimpleNamespace(model_role="light"),
        primary_route={"model": MODEL, "use_local": False, "role": "light"}, model_wait_context=None, drive_root=tmp_path)
    rq_disk, _ = owner_wait.context_start_route(c_no_waiter, {"id": disk_task}, disk_state, "medium")
    assert str(rq_disk.route_fields["credential_profile_id"]) == "light-a"

    # R38-P1-2: Light configured as old/light-a, explicit acting route on exact-model/light-a, persistent Switch saves
    # exact-model/light-a before Pause -> resume makes immediate progress on exact-model/light-a (no redial loop, and
    # forced wrap-up matches); synthetic self-excluded pin in resolve_carried_wrapup_account is never returned.
    old_m, exact_m = "claudexor::codex=gpt-old-r38", MODEL
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", old_m)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "light-a"}))
    task_results.write_task_result(root, "t-r38-2", "running")
    w2 = TaskModelWait(task={"id": "t-r38-2", "chat_id": 1}, drive_root=root, event_queue=None, worker_slot_held=False,
                       row_mutator=owner.mutate_row, rows_reader=orig_read1, owner_control=lambda: None)
    tctx2 = SimpleNamespace(
        task_id="t-r38-2", task_attempt=1, task_started_at=100.0, task_metadata={"model_role": "light"},
        route_choice=route_choice.explicit("task"), exact_model_route=True, active_model=exact_m, active_effort="medium",
        active_use_local=False, active_context_mode="max", context_fit_plan=SimpleNamespace(model_role="light"),
        primary_route={"model": exact_m, "use_local": False, "role": "light"},
        model_wait_context=w2, _owner_directives=[], drive_root=root)
    w2.tool_context = tctx2
    armed2, orig_pub2 = [False], w2._publish

    def pub2_save_same(row, **kw):
        res = orig_pub2(row, **kw)
        if not kw.get("resolution") and not armed2[0]:
            armed2[0] = True
            monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", exact_m)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "light-a"}))
            w2.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "saved_request_id": "req-r38-2",
                "pending_action": {"request_id": "req-r38-2", "action": "switch", "persist_role": True,
                                   "model": exact_m, "use_local": False, "credential_profile_id": "light-a"}})
        return res

    monkeypatch.setattr(w2, "_publish", pub2_save_same)
    err2 = ClaudexorModelError({"code": "subscription_window_exhausted", "message": "quota"},
                               route={"source": "codex", "credentialProfileId": "light-a"})
    err2.usage = {"claudexor": {"requested_profile": "light-a"}}
    with model_wait.operation_wait_scope(w2), w2.register_reprepare("light", lambda kw: kw, owner_model_wake=True):
        with pytest.raises(ModelWaitInterrupted) as exc2:
            w2.wait(client, err2, {"model": exact_m, "use_local": False, "model_role": "light",
                                   "model_account_override": None, "model_poll_control": lambda: "owner_pause" if armed2[0] else None})
    assert exc2.value.control_reason == "owner_pause"
    state2 = json.loads(json.dumps(owner_wait.continuation_state(tctx2, [{"role": "user", "content": "hi"}], {}, {}, 1, [], set())))
    assert "light" not in state2.get("carried_excluded_pins", {})
    w2_res = TaskModelWait(task={"id": "t-r38-2"}, drive_root=root, event_queue=None, worker_slot_held=False)
    w2_res.restore_continuation(state2["model_wait"], started_at=100.0)
    c2_res = SimpleNamespace(
        task_id="t-r38-2", task_metadata={"model_role": "light"}, route_choice=route_choice.explicit("task"),
        exact_model_route=True, active_model=exact_m, active_use_local=False, active_effort="medium",
        context_fit_plan=SimpleNamespace(model_role="light"),
        primary_route={"model": exact_m, "use_local": False, "role": "light"}, model_wait_context=w2_res)
    w2_res.tool_context = c2_res
    with model_wait.operation_wait_scope(w2_res):
        role2, pin2 = window_learning.bind_send(
            SimpleNamespace(model_role="light", active_model=exact_m, active_use_local=False,
                            tools=SimpleNamespace(_ctx=c2_res), checked_account=None, accumulated_usage={}, round_idx=2),
            c2_res.context_fit_plan)
        assert role2 == "light" and pin2 is None
        wrap2 = resolve_carried_wrapup_account(c2_res, "light", (exact_m, False), None, {})
        assert wrap2 is None
        gateway.uploads.clear(); gateway.creates.clear(); gateway.accepted_operations.clear()
        gateway.results = [result()]
        client.chat([{"role": "user", "content": "hi"}], model=exact_m, model_role="light", model_account_override=pin2)
        assert gateway.uploads[-1][0]["account"]["profileId"] == "light-a"
    # Synthetic self-excluded pin directly on _carried_excluded_pins must not be returned by resolve_carried_wrapup_account
    synth_ctx = SimpleNamespace(_carried_excluded_pins={
        "light": ((exact_m, False), settings_pin("light-a", (exact_m, False, "light-a"), verified_retry=True,
                                                 ignored_slot=("light", exact_m, False, "light-a")))})
    assert resolve_carried_wrapup_account(synth_ctx, "light", (exact_m, False), "light-c", {}) == "light-c"

    # R38-P1-3: Active execution drains owed quota-wait settlement automatically on next model dispatch (without any
    # tool call, worker park, or explicit manual custody_owed.drain()), clearing supervisor model_waiting!
    ev_q3 = queue_mod.Queue()
    w3 = TaskModelWait(task={"id": "t-r38-3", "chat_id": 1}, drive_root=root, event_queue=ev_q3, worker_slot_held=True,
                       row_mutator=owner.mutate_row, rows_reader=orig_read1, owner_control=lambda: None)
    tctx3 = SimpleNamespace(
        task_id="t-r38-3", task_metadata={}, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False, primary_route={"model": MODEL, "use_local": False, "role": "main"},
        model_wait_context=w3)
    w3.tool_context = tctx3
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    orig_pub3 = w3._publish

    def pub3_busy_on_owner_model(row, **kw):
        if kw.get("resolution") == "owner_model":
            raise StoreBusy("exit busy")
        return orig_pub3(row, **kw)

    monkeypatch.setattr(w3, "_publish", pub3_busy_on_owner_model)
    err3 = ClaudexorModelError({"code": "subscription_window_exhausted", "message": "quota"},
                               route={"source": "codex", "credentialProfileId": "account-a"})
    err3.usage = {"claudexor": {"requested_profile": "account-a"}}
    err3.physical_attempt_capture = SimpleNamespace(state="settled", model=MODEL, connection_profile=None)
    with model_wait.operation_wait_scope(w3), w3.register_reprepare("main", lambda kw: kw, owner_model_wake=True):
        with pytest.raises(ModelWaitInterrupted) as exc3:
            w3.wait(client, err3, {"model": MODEL, "use_local": False, "model_role": "main",
                                   "model_account_override": None, "model_poll_control": lambda: "owner_model"})
    assert exc3.value.control_reason == "owner_model" and custody_owed.pending() >= 1
    monkeypatch.setattr(w3, "_publish", orig_pub3)
    sup_meta3 = {"task": {"id": "t-r38-3", "model_wait_owner_id": w3.owner_id}, "attempt": w3.attempt, "started_at": time.time() - 10.0}
    sup_ctx3 = SimpleNamespace(RUNNING={"t-r38-3": sup_meta3}, DRIVE_ROOT=root, bridge=SimpleNamespace(push_log=lambda _p: None))
    while not ev_q3.empty():
        sup_tmw.handle_task_model_wait(ev_q3.get_nowait(), sup_ctx3)
    assert sup_tmw.model_waiting(sup_meta3) and sup_meta3["model_wait_quota_clock"]["active"] is True
    # Dispatch next model call WITHOUT calling custody_owed.drain() manually!
    gateway.uploads.clear(); gateway.creates.clear(); gateway.accepted_operations.clear()
    gateway.results = [result()]
    with model_wait.operation_wait_scope(w3):
        client.chat([{"role": "user", "content": "next"}], model=MODEL, model_role="main", model_account_override=None)
    assert custody_owed.pending() == 0
    while not ev_q3.empty():
        sup_tmw.handle_task_model_wait(ev_q3.get_nowait(), sup_ctx3)
    assert not sup_tmw.model_waiting(sup_meta3) and sup_meta3["model_wait_quota_clock"]["active"] is False
    now3 = time.time()
    assert queue_timeouts.execution_elapsed_seconds(sup_meta3, now3 + 60.0) - queue_timeouts.execution_elapsed_seconds(sup_meta3, now3) >= 59.0

    # Narrow-recheck P1-1: Inherited older carried exclusion (A/B) must NOT defeat a newer StoreBusy provisional pin (A/C)!
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "light-c"}))
    busy_c = lambda: (_ for _ in ()).throw(StoreBusy("busy-c"))
    w_inh = TaskModelWait(task={"id": "t-r38-inh", "chat_id": 1}, drive_root=root, event_queue=None, worker_slot_held=False,
                          rows_reader=busy_c, owner_control=lambda: None)
    c_inh = SimpleNamespace(
        task_id="t-r38-inh", task_metadata={"model_role": "light"}, route_choice=route_choice.following("light"),
        active_model=MODEL, active_use_local=False, active_effort="medium",
        context_fit_plan=SimpleNamespace(model_role="light"),
        primary_route={"model": MODEL, "use_local": False, "role": "light"}, model_wait_context=w_inh,
        _carried_excluded_pins={"light": ((MODEL, False), settings_pin("light-a", (MODEL, False, "light-a"), verified_retry=True,
                                                                       restore_none=True, ignored_slot=("light", MODEL, False, "light-b")))},
        _unsettled_wait_exits={"w-inh-c": {"wait_id": "w-inh-c", "role": "light", "route": [MODEL, False],
                                           "account_intent": "light-a", "from_settings": True, "restore_none": True,
                                           "round_wake": True, "drive_root": str(root), "task_id": "t-r38-inh"}})
    w_inh.tool_context = c_inh
    with model_wait.operation_wait_scope(w_inh):
        assert str(resolve_carried_wrapup_account(c_inh, "light", (MODEL, False), None, {})) == "light-a"
        _, pin_inh = window_learning.bind_send(
            SimpleNamespace(model_role="light", active_model=MODEL, active_use_local=False,
                            tools=SimpleNamespace(_ctx=c_inh), checked_account=None, accumulated_usage={}, round_idx=2),
            c_inh.context_fit_plan)
        assert str(pin_inh) == "light-a" and getattr(pin_inh, "unsettled_provisional", False)
        # Even if a non-provisional override carrying old A/B exclusion reaches chat(), route_projection upgrades to light-a!
        stale_c = settings_pin("light-c", (MODEL, False, "light-c"), restore_none=True, ignored_slot=("light", MODEL, False, "light-b"))
        gateway.uploads.clear(); gateway.creates.clear(); gateway.accepted_operations.clear()
        gateway.results = [result()]
        client.chat([{"role": "user", "content": "hi"}], model=MODEL, model_role="light", model_account_override=stale_c)
        assert gateway.uploads[-1][0]["account"]["profileId"] == "light-a"

    # Narrow-recheck P1-2: Unchanged 5-tuple API fallback connection must also be filtered as a self-exclusion!
    from ouroboros.compatible_profiles import _filter_self_exclusion
    fb_model = "openrouter@work::anthropic/claude-opus-5.5"
    monkeypatch.setattr(route_choice, "api_connection_watch_state", lambda m, loc: ("openrouter@work", True) if m == fb_model else None)
    same_conn_slot = ("fallback:0", fb_model, False, "", ("openrouter@work", True))
    diff_conn_slot = ("fallback:0", fb_model, False, "", ("openrouter@work", False))
    assert _filter_self_exclusion("fallback:0", (fb_model, False), "", same_conn_slot) == ()
    assert _filter_self_exclusion("fallback:0", (fb_model, False), "", diff_conn_slot) == diff_conn_slot


def test_catalog_admission_reconciles_unconfirmed_switch_without_backoff(live_wait, monkeypatch):
    """R10-P2: When saved_request_id is visible before poll #1 and _mail_write_unconfirmed lands during A's catalog
    request, confirm_catalog_retry reconciles the canonical row immediately and resolves on poll #1 with zero backoff."""
    from ouroboros import config, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 4)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    polls = []
    def catalog(source, profile=None, **k):
        polls.append(profile)
        assert len(polls) == 1, f"expected immediate resolution without backoff retry, saw polls={polls}"
        wid = next(iter(owner.waits))
        owner.mutate_row(wid, lambda prev: {**(prev or {}), "_mail_write_unconfirmed": "req-inflight"})
        return {"source": source, "credentialProfileId": profile or "", "models": [{"id": "exact-model"}]}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish
    planted = [False]

    def plant_inflight_saved_switch(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and not planted[0]:
            planted[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "saved_request_id": "req-inflight",
                "pending_action": {"request_id": "req-inflight", "action": "switch", "model": MODEL,
                                   "use_local": False, "credential_profile_id": "account-b"}})
        return res

    monkeypatch.setattr(owner, "_publish", plant_inflight_saved_switch)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
    )
    err.status_code = 429
    err.provider_response_received = True
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    err.requested_profile = "account-a"
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    out = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False})
    assert polls == ["account-a"]
    assert out["model_account_override"] == "account-a" and getattr(out["model_account_override"], "verified_retry", False)


@pytest.mark.parametrize("orig_pin,expected_wire", [
    ("account-a", {"mode": "pin", "profileId": "account-a"}),
    ("", {"mode": "auto"}),
])
def test_receipt_rollback_between_confirm_and_publish_preserves_verified_retry(live_wait, monkeypatch, orig_pin, expected_wire):
    """R11-P1a: If a Main save commits Settings B and rolls back its receipt between confirm_catalog_retry() and
    _publish(), the atomic closing transaction still observes _main_settings_save_request_id and keeps A/Auto."""
    from ouroboros import config, failure_classification, llm_substitution, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": orig_pin} if orig_pin else {}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    monkeypatch.setattr(client, "claudexor_model_catalog",
                        lambda source, profile=None, **k: {
                            "source": source, "credentialProfileId": profile or "auto-a",
                            "models": [{"id": "exact-model"}]})
    orig_publish = owner._publish

    def race_before_passive_close(row, **kw):
        if kw.get("resolution") == "resource_available":
            # Save Settings B + write rollback marker right AFTER confirm_catalog_retry() and BEFORE _publish() txn!
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "_main_settings_save_request_id": "req-late-rollback",
                "_main_settings_save_binding": [MODEL, False, "account-b"]})
        return orig_publish(row, **kw)

    monkeypatch.setattr(owner, "_publish", race_before_passive_close)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": orig_pin or "auto-a"},
    )
    err.status_code = 429
    err.provider_response_received = True
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": orig_pin}
    err.requested_profile = orig_pin
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    out = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False})
    assert out["model_account_override"] == orig_pin and getattr(out["model_account_override"], "verified_retry", False)
    with model_wait.operation_wait_scope(owner):
        call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=orig_pin,
                               active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
        pin = failure_classification.replacement_account(call, "main", out["model_account_override"], (MODEL, False))
        wire, _ = llm_substitution.send_account(
            {"source": "codex", "model": MODEL, "resolved_model": "exact-model"}, [],
            {"model_role": "main", "model_account_override": pin})
        assert wire == expected_wire


@pytest.mark.parametrize("timing", ["before_poll", "during_catalog"])
def test_following_main_rollback_marker_does_not_wake_route_moved(live_wait, monkeypatch, timing):
    """R11-P1b: On following Main (owner_model_wake=True), a rolled-back Main save marker suppresses route_moved both
    before the first poll and during A's catalog request, polling A and retrying A through send_account."""
    from ouroboros import config, failure_classification, llm_substitution, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    polls = []
    def plant_rollback(wid, row=None):
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        owner.mutate_row(wid, lambda prev: {
            **(prev or row or {}), "_main_settings_save_request_id": f"req-{timing}",
            "_main_settings_save_binding": [MODEL, False, "account-b"]})

    def catalog(source, profile=None, **k):
        polls.append(profile)
        if timing == "during_catalog" and len(polls) == 1:
            plant_rollback(next(iter(owner.waits)))
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if profile == "account-a" else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish
    planted = [False]

    def publish_hook(row, **kw):
        res = orig_publish(row, **kw)
        if timing == "before_poll" and not kw.get("resolution") and not planted[0]:
            planted[0] = True
            plant_rollback(row["wait_id"], row)
        return res

    monkeypatch.setattr(owner, "_publish", publish_hook)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
    )
    err.status_code = 429
    err.provider_response_received = True
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    err.requested_profile = "account-a"
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.following("main"),
                                         active_model=MODEL, active_use_local=False)
    with owner.register_reprepare("main", lambda kw: kw, owner_model_wake=True):
        out = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False})
    assert polls == ["account-a"]
    assert out["model_account_override"] == "account-a" and getattr(out["model_account_override"], "verified_retry", False)
    with model_wait.operation_wait_scope(owner):
        call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account="account-a",
                               active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
        pin = failure_classification.replacement_account(call, "main", out["model_account_override"], (MODEL, False))
        wire, _ = llm_substitution.send_account(
            {"source": "codex", "model": MODEL, "resolved_model": "exact-model"}, [],
            {"model_role": "main", "model_account_override": pin})
        assert wire == {"mode": "pin", "profileId": "account-a"}


@pytest.mark.parametrize("orig_pin", ["account-a", ""])
def test_late_receipt_rollback_preserves_catalog_admitted_pin_not_original_intent(live_wait, monkeypatch, orig_pin):
    """R12-P1a: Explicit Main starts on A/Auto, Settings independently moves to C, catalog admits only C, then a
    rolled-back save writes B between confirmation and _publish(). Must keep C (never revert to A/Auto or send B)."""
    from ouroboros import config, failure_classification, llm_substitution, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": orig_pin} if orig_pin else {}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    polls = []
    def catalog(source, profile=None, **k):
        polls.append(profile)
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if profile == "account-c" else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish
    moved = [False]

    def publish_hook(row, **kw):
        if not kw.get("resolution") and not moved[0]:
            res = orig_publish(row, **kw)
            moved[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
            return res
        if kw.get("resolution") == "resource_available":
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "_main_settings_save_request_id": "req-rb",
                "_main_settings_save_binding": [MODEL, False, "account-b"]})
        return orig_publish(row, **kw)

    monkeypatch.setattr(owner, "_publish", publish_hook)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": orig_pin or "auto-a"},
    )
    err.status_code = 429
    err.provider_response_received = True
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": orig_pin}
    err.requested_profile = orig_pin
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    out = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False})
    assert polls == ["account-c"]
    assert out["model_account_override"] == "account-c" and getattr(out["model_account_override"], "verified_retry", False)
    with model_wait.operation_wait_scope(owner):
        call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=orig_pin,
                               active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
        pin = failure_classification.replacement_account(call, "main", out["model_account_override"], (MODEL, False))
        wire, _ = llm_substitution.send_account(
            {"source": "codex", "model": MODEL, "resolved_model": "exact-model"}, [],
            {"model_role": "main", "model_account_override": pin})
        assert wire == {"mode": "pin", "profileId": "account-c"}


def test_disarmed_main_save_marker_is_cleared_from_local_row_on_publish(live_wait):
    """R12-P1b: When a gateway arms _main_settings_save_request_id, a metadata publish copies it onto local row, and
    the gateway subsequently disarms it on the canonical row, the next _publish() removes the obsolete local marker."""
    _root, _gateway, _client, owner, _events, _decide = live_wait
    row = {"wait_id": "w-disarm", "task_attempt": owner.attempt, "role": "main", "model": MODEL,
           "source": "codex", "state": "waiting", "auto_continue": True, "reason": "quota",
           "credential_harness": "", "model_wait_owner_id": owner.owner_id}
    owner.waits["w-disarm"] = row
    assert owner._publish(row) is None
    # Gateway arms marker -> metadata publish copies marker into local `row`.
    owner.mutate_row("w-disarm", lambda prev: {
        **(prev or {}), "_main_settings_save_request_id": "req-arm",
        "_main_settings_save_binding": [MODEL, False, "account-b"]})
    row["credential_harness"] = "codex"
    assert owner._publish(row) is None
    assert row.get("_main_settings_save_request_id") == "req-arm"
    # Gateway disarms marker on canonical row -> closing _publish() must clear stale local marker from `row`.
    def disarm(prev):
        out = dict(prev or {})
        out.pop("_main_settings_save_request_id", None)
        out.pop("_main_settings_save_binding", None)
        return out
    owner.mutate_row("w-disarm", disarm)
    assert owner._publish(row, resolution="resource_available", passive_claim={}) is None
    assert "_main_settings_save_request_id" not in row and "_main_settings_save_binding" not in row


def test_scoped_rollback_marker_allows_independent_main_move_and_connection_updated_wake(live_wait, monkeypatch):
    """R12-P1c: A rolled-back Main save marker scoped to binding B never suppresses an independent Settings move to C
    nor masks a repaired API connection_updated wake."""
    from ouroboros import config, llm_route_options, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    # 1. Explicit Main: rollback to B -> poll 1 checks A (exhausted), independent move to C -> poll 2 checks C & recovers.
    polls = []
    def catalog(source, profile=None, **k):
        polls.append(profile)
        if len(polls) == 1:
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
            return {"source": source, "credentialProfileId": profile or "", "models": []}
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if profile == "account-c" else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish
    planted = [False]

    def plant_rb(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and not planted[0]:
            planted[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "_main_settings_save_request_id": "req-rb-c",
                "_main_settings_save_binding": [MODEL, False, "account-b"]})
        return res

    monkeypatch.setattr(owner, "_publish", plant_rb)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
    )
    err.status_code = 429
    err.provider_response_received = True
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    err.requested_profile = "account-a"
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    out = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False})
    assert polls == ["account-a", "account-c"]
    assert llm_route_options.send_account_pin("main", MODEL, out.get("model_account_override")) == "account-c"
    # Armed rollback marker B stays excluded across ABA (C -> B still sends C), while an independent move to D sends D.
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    assert llm_route_options.send_account_pin("main", MODEL, out.get("model_account_override")) == "account-c"
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-d"}))
    assert llm_route_options.send_account_pin("main", MODEL, out.get("model_account_override")) == "account-d"
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))

    # 2 & 3. Following Main: rolled-back B suppresses only B -> independent move to C wakes route_moved, and while B
    # stands, a repaired API connection immediately wakes connection_updated without being masked by slot_entry!
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.following("main"),
                                         active_model="openrouter/primary", active_use_local=False)
    w_row = {"wait_id": "w-conn", "task_attempt": owner.attempt, "role": "main", "state": "waiting",
             "model_wait_owner_id": owner.owner_id, "_main_settings_save_request_id": "req-rb-api",
             "_main_settings_save_binding": ["openrouter/other", False, ""]}
    owner.mutate_row("w-conn", lambda _: w_row)
    watch = {"model": "openrouter/primary", "use_local": False, "round_wake": True,
             "slot_entry": ("main", ("openrouter/primary", False, "")), "fallback_entry": None,
             "connection_entry": ("rev-1", False)}
    monkeypatch.setenv("OUROBOROS_MODEL", "openrouter/other")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
    monkeypatch.setattr(route_choice, "api_connection_watch_state", lambda _m, _l: ("rev-2", True))
    assert llm_route_options.wait_watch_with_save_guard(owner, "w-conn", "main", watch) == (
        route_choice.CONNECTION_UPDATED_WAKE, None)
    monkeypatch.setattr(route_choice, "api_connection_watch_state", lambda _m, _l: ("rev-1", False))
    monkeypatch.setenv("OUROBOROS_MODEL", "openrouter/independent")
    assert llm_route_options.wait_watch_with_save_guard(owner, "w-conn", "main", watch) == (
        route_choice.ROUTE_MOVED_WAKE, None)


@pytest.mark.parametrize("orig_pin", ["account-a", ""])
def test_verified_retry_is_consumed_after_consecutive_refusal_without_reprepare(live_wait, monkeypatch, orig_pin):
    """R13-P1a: Without a registered reprepare callback, a one-shot verified retry on C is consumed on the next wait
    so a subsequent independent move to D sends D (never sticking on C)."""
    from ouroboros import config, llm_route_options, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": orig_pin} if orig_pin else {}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})

    stage, sends, polls = [0], [], []

    def catalog(source, profile=None, **k):
        polls.append(profile)
        target_acct = "account-c" if stage[0] == 1 else "account-d"
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if profile == target_acct else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish

    def publish_hook(row, **kw):
        if stage[0] == 1 and not kw.get("resolution") and row.get("state") == "waiting":
            res = orig_publish(row, **kw)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
            return res
        if stage[0] == 1 and kw.get("resolution") == "resource_available":
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "_main_settings_save_request_id": "req-rb-1",
                "_main_settings_save_binding": [MODEL, False, "account-b"]})
        if stage[0] == 2 and not kw.get("resolution") and row.get("state") == "waiting":
            res = orig_publish(row, **kw)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-d"}))
            return res
        return orig_publish(row, **kw)

    monkeypatch.setattr(owner, "_publish", publish_hook)
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)

    @model_wait.model_waitable()
    def send(self, *, model, use_local=False, model_role="main", model_account_override=None,
             model_poll_control=None, wait_for_resources=True):
        resolved = llm_route_options.send_account_pin(model_role, model, model_account_override)
        sends.append(resolved)
        if len(sends) <= 2:
            stage[0] = len(sends)
            err = ClaudexorModelError(
                {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
                route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": resolved or "auto-a"},
            )
            err.status_code = 429
            err.provider_response_received = True
            err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
            err.requested_profile = resolved
            raise err
        return {"content": f"ok:{resolved}"}, {}

    with model_wait.operation_wait_scope(owner):
        msg, _usage = send(client, model=MODEL, use_local=False, model_role="main")
    assert sends == [orig_pin, "account-c", "account-d"]
    assert polls == ["account-c", "account-d"]
    assert msg["content"] == "ok:account-d"


def test_transient_store_busy_in_save_guard_does_not_discard_accepted_retry(live_wait, monkeypatch):
    """R13-P1b: With Auto-continue off, a single StoreBusy during save-guard canonical read defers observation cleanly
    instead of closing the wait as task_ended and discarding an accepted Retry."""
    from ouroboros import config, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.store import StoreBusy

    _root, _gateway, client, owner, events, decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    owner.auto_continue["main"] = False
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)

    orig_read_rows = owner.read_rows
    busy_fired, retry_accepted = [False], [False]

    def read_rows_with_single_busy():
        if not busy_fired[0] and owner.waits:
            busy_fired[0] = True
            wid = next(iter(owner.waits))
            row = owner.waits[wid]
            resp = decide({"decision_id": f"model_wait:{owner.task_id}:{wid}",
                           "request_id": "req-retry", "action": "retry", "revision": row["revision"]})
            assert resp.status_code == 202
            retry_accepted[0] = True
            raise StoreBusy("transient contention during save guard", reason="contention")
        return orig_read_rows()

    monkeypatch.setattr(owner, "read_rows", read_rows_with_single_busy)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
    )
    err.status_code = 429
    err.provider_response_received = True
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "main", "model": MODEL, "use_local": False, "credential_profile_id": "account-a"}
    err.requested_profile = "account-a"
    out = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False})
    assert busy_fired == [True] and retry_accepted == [True]
    assert out["model"] == MODEL
    drained = []
    while not events.empty():
        drained.append(events.get_nowait())
    resolved = [ev for ev in drained if ev.get("type") == "task_model_wait" and ev.get("state") == "resolved"]
    assert resolved and resolved[-1]["resolution"] == "retry_requested"
    assert resolved[-1].get("applied_request_id") == "req-retry"


def test_fixed_account_verified_retry_never_becomes_settings_following(live_wait, monkeypatch):
    """R14-P1: A caller-owned fixed account (from_settings=False) stays plain str even when an unconfirmed saved
    switch modifies Settings for the same role; consecutive dispatches keep sending the fixed account."""
    from ouroboros import config
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    claude_model = "claudexor::claude=claude-sonnet-4-5"
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    polls = []

    def catalog(source, profile=None, **k):
        polls.append((source, profile))
        return {"source": source, "credentialProfileId": profile or "", "models": [{"id": "exact-model"}]}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish
    sent = []

    def publish_hook(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and len(sent) == 1:
            monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", claude_model)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "saved_request_id": "req-unconf", "_mail_write_unconfirmed": "req-unconf",
                "pending_action": {"request_id": "req-unconf", "action": "switch", "model": claude_model,
                                   "use_local": False, "credential_profile_id": "account-b", "persist_role": True}})
        return res

    monkeypatch.setattr(owner, "_publish", publish_hook)

    @model_wait.model_waitable()
    def send(self, *, model, use_local=False, model_role="light", model_account_override=None,
             model_poll_control=None, wait_for_resources=True):
        sent.append((model, str(model_account_override), getattr(model_account_override, "settings_binding", None),
                     type(model_account_override).__name__, getattr(model_account_override, "verified_retry", False)))
        if len(sent) < 3:
            err = ClaudexorModelError(
                {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
                route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": str(model_account_override)},
            )
            err.status_code, err.provider_response_received, err.requested_profile = 429, True, str(model_account_override)
            err.physical_attempt_capture = SimpleNamespace(state="released", model=model)
            raise err
        return {"content": "ok"}, {}

    with model_wait.operation_wait_scope(owner):
        msg, _usage = send(client, model=MODEL, use_local=False, model_role="light", model_account_override="fixed")
    assert msg == {"content": "ok"}
    assert [(m, a, sb) for m, a, sb, _, _ in sent] == [(MODEL, "fixed", None)] * 3
    assert sent[2][3:] == ("str", False)
    assert polls == [("codex", "fixed"), ("codex", "fixed")]


def test_manual_retry_refreshes_wrapped_pin_and_guards_unapplied_main_save(live_wait, monkeypatch):
    """R14 remaining P1s: (1) manual Retry refreshes a wrapped Settings pin when Settings moved C->D without reprepare;
    (2) manual Retry respects Main's rolled-back save B and consumes the one-shot verified retry on the next wait;
    (3) StoreBusy inside _drain_controls defers cleanly without losing the accepted Retry or closing as task_ended."""
    from ouroboros import config, llm_route_options, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.store import StoreBusy

    _root, _gateway, client, owner, events, decide = live_wait
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    owner.auto_continue["light"] = False
    owner.auto_continue["main"] = False

    def quota(pin):
        err = ClaudexorModelError(
            {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
            route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": pin},
        )
        err.status_code, err.provider_response_received, err.requested_profile = 429, True, pin
        err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
        return err

    # 1. Wrapped pin on Light (restore_none=False, no reprepare): Settings moves C -> D, manual Retry sends D.
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-c"}))
    orig_publish = owner._publish
    retried = [False]

    def accept_retry_on_publish(req_id, on_wait=None):
        def hook(row, **kw):
            res = orig_publish(row, **kw)
            if not kw.get("resolution") and not retried[0]:
                retried[0] = True
                if on_wait:
                    on_wait(row)
                resp = decide({"decision_id": f"model_wait:{owner.task_id}:{row['wait_id']}",
                               "request_id": req_id, "action": "retry", "revision": row["revision"]})
                assert resp.status_code == 202
            return res
        return hook

    monkeypatch.setattr(owner, "_publish", accept_retry_on_publish(
        "req-light-retry", lambda _row: monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-d"}))))
    wrapped_c = llm_route_options.settings_pin("account-c", (MODEL, False, "account-c"))
    out = owner.wait(client, quota("account-c"), {"model": MODEL, "model_role": "light", "use_local": False,
                                                  "model_account_override": wrapped_c})
    assert out["model_account_override"] == "account-d"

    # 2 & 3. Main rollback B standing in Settings + single StoreBusy inside _drain_controls:
    # Retry is preserved (not lost to task_ended), sends account-a (not rolled-back B), and restores None on next move to D.
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    orig_read_rows = owner.read_rows
    drain_busy, sends, injected = [False], [], set()

    def publish_main(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and row["wait_id"] not in injected:
            wid = row["wait_id"]
            injected.add(wid)
            if len(sends) == 1:
                monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
                owner.mutate_row(wid, lambda prev: {
                    **(prev or row), "_main_settings_save_request_id": "req-rb-main",
                    "_main_settings_save_binding": [MODEL, False, "account-b"]})
                resp = decide({"decision_id": f"model_wait:{owner.task_id}:{wid}",
                               "request_id": "req-retry-drain", "action": "retry", "revision": row["revision"]})
                assert resp.status_code == 202
            elif len(sends) == 2:
                monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-d"}))
                resp = decide({"decision_id": f"model_wait:{owner.task_id}:{wid}",
                               "request_id": "req-retry-2", "action": "retry", "revision": row["revision"]})
                assert resp.status_code == 202
        return res

    def read_rows_busy_in_drain():
        if not drain_busy[0] and len(sends) == 1:
            drain_busy[0] = True
            raise StoreBusy("contention inside _drain_controls", reason="contention")
        return orig_read_rows()

    monkeypatch.setattr(owner, "_publish", publish_main)
    monkeypatch.setattr(owner, "read_rows", read_rows_busy_in_drain)

    @model_wait.model_waitable()
    def send_main(self, *, model, use_local=False, model_role="main", model_account_override=None,
                  model_poll_control=None, wait_for_resources=True):
        pin = llm_route_options.send_account_pin(model_role, model, model_account_override)
        sends.append((pin, getattr(model_account_override, "verified_retry", False)))
        if len(sends) <= 2:
            raise quota(pin)
        return {"content": f"ok:{pin}"}, {}

    with model_wait.operation_wait_scope(owner):
        msg, _usage = send_main(client, model=MODEL, use_local=False, model_role="main")
    assert drain_busy == [True]
    assert sends == [("account-a", False), ("account-a", True), ("account-d", False)]
    assert msg["content"] == "ok:account-d"
    drained = []
    while not events.empty():
        drained.append(events.get_nowait())
    resolved = [ev for ev in drained if ev.get("type") == "task_model_wait" and ev.get("state") == "resolved"]
    assert any(ev.get("resolution") == "retry_requested" and ev.get("applied_request_id") == "req-retry-drain" for ev in resolved)


@pytest.mark.parametrize("mode", ["manual", "automatic"])
def test_reprepare_preserves_settings_pin_across_consecutive_account_moves(live_wait, monkeypatch, mode):
    """R15-P1a: replacement_account preserves _SettingsBindingPin provenance when Settings moves A -> B -> C across
    consecutive retries (both manual and automatic), never freezing the route on B."""
    from ouroboros import config, failure_classification, llm_route_options, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    owner.auto_continue["main"] = (mode == "automatic")
    slot = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                           active_model=MODEL, active_use_local=False)
    owner.tool_context = slot
    call = SimpleNamespace(tools=SimpleNamespace(_ctx=slot), accumulated_usage={}, round_idx=1,
                           active_model=MODEL, active_use_local=False, checked_account="account-a")
    sends, polls, injected = [], [], set()
    targets = ("account-a", "account-b", "account-c")

    def catalog(source, profile=None, **k):
        polls.append(profile)
        want = targets[min(len(sends), len(targets) - 1)]
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if profile == want else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish

    def publish_hook(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and row["wait_id"] not in injected:
            injected.add(row["wait_id"])
            nxt = targets[min(len(sends), len(targets) - 1)]
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": nxt}))
            if mode == "manual":
                resp = decide({"decision_id": f"model_wait:{owner.task_id}:{row['wait_id']}",
                               "request_id": f"req-r-{len(sends)}", "action": "retry", "revision": row["revision"]})
                assert resp.status_code == 202
        return res

    monkeypatch.setattr(owner, "_publish", publish_hook)

    def reprepare(kw):
        kw["model_account_override"] = failure_classification.replacement_account(
            call, "main", kw.get("model_account_override"), (kw["model"], bool(kw.get("use_local"))))
        return kw

    @model_wait.model_waitable()
    def send(self, *, model, use_local=False, model_role="main", model_account_override=None,
             model_poll_control=None, wait_for_resources=True):
        pin = llm_route_options.send_account_pin(model_role, model, model_account_override)
        sends.append((pin, getattr(model_account_override, "settings_binding", None) is not None))
        if len(sends) < 4:
            err = ClaudexorModelError(
                {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
                route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": pin},
            )
            err.status_code, err.provider_response_received, err.requested_profile = 429, True, pin
            err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
            raise err
        return {"content": f"ok:{pin}"}, {}

    wrapped_a = llm_route_options.settings_pin("account-a", (MODEL, False, "account-a"))
    with model_wait.operation_wait_scope(owner), owner.register_reprepare("main", reprepare):
        msg, _usage = send(client, model=MODEL, use_local=False, model_role="main", model_account_override=wrapped_a)
    assert [pin for pin, _ in sends] == ["account-a", "account-b", "account-c", "account-c"]
    assert all(has_origin for _, has_origin in sends)
    assert msg["content"] == "ok:account-c"


def test_store_busy_on_retry_receipt_write_and_review_operation_preserves_accepted_retry(live_wait, monkeypatch):
    """R15-P1b: Transient StoreBusy during TaskModelWait Retry receipt commit OR review_operation._OperationWait
    canonical read defers cleanly without closing the wait as task_ended or losing the accepted Retry."""
    from ouroboros import config, review_operation, route_choice, task_store
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.store import StoreBusy

    _root, _gateway, client, owner, events, decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    owner.auto_continue["main"] = False
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)

    def quota():
        err = ClaudexorModelError(
            {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
            route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
        )
        err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
        err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
        return err

    # 1. Transient StoreBusy during TaskModelWait Retry receipt commit (_publish resolution='retry_requested').
    orig_publish = owner._publish
    injected, busy_write = [False], [False]

    def publish_busy_once(row, **kw):
        if kw.get("resolution") == "retry_requested" and not busy_write[0]:
            busy_write[0] = True
            raise StoreBusy("transient write contention", reason="contention")
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and not injected[0]:
            injected[0] = True
            resp = decide({"decision_id": f"model_wait:{owner.task_id}:{row['wait_id']}",
                           "request_id": "req-write-busy", "action": "retry", "revision": row["revision"]})
            assert resp.status_code == 202
        return res

    monkeypatch.setattr(owner, "_publish", publish_busy_once)
    out = owner.wait(client, quota(), {"model": MODEL, "model_role": "main", "use_local": False})
    assert busy_write == [True] and out["model"] == MODEL
    drained = []
    while not events.empty():
        drained.append(events.get_nowait())
    resolved = [ev for ev in drained if ev.get("type") == "task_model_wait" and ev.get("state") == "resolved"]
    assert resolved and resolved[-1]["resolution"] == "retry_requested"
    assert resolved[-1].get("applied_request_id") == "req-write-busy"

    # 2. Transient StoreBusy during review_operation._OperationWait._drain_controls canonical read.
    import copy
    import queue

    db, op_busy, op_injected = {}, [False], [False]

    def op_mutate(wid, transform):
        updated = transform(copy.deepcopy(db.get(wid)))
        if updated is not None:
            db[wid] = updated
        return copy.deepcopy(db.get(wid) or {})

    def op_read():
        if op_injected[0] and not op_busy[0]:
            op_busy[0] = True
            raise StoreBusy("review op read contention", reason="contention")
        return copy.deepcopy(db)

    op_wait = review_operation._OperationWait(
        task={"id": "op-task", "_attempt": 1, "model_wait_owner_id": "op-owner"},
        drive_root=str(_root), event_queue=queue.Queue(), worker_slot_held=False,
        row_mutator=op_mutate, rows_reader=op_read, owner_control=lambda: None,
    )
    op_wait.canonical_root = str(_root)
    op_wait.auto_continue["reviewer:main"] = False
    op_wait.pre_dispatch_pause = lambda: None
    op_wait.author_call_awaited = lambda: False
    monkeypatch.setattr(task_store, "signature", lambda *_a: (1, "rev-op") if op_injected[0] else None)
    orig_op_publish = op_wait._publish

    def op_publish(row, **kw):
        res = orig_op_publish(row, **kw)
        if not kw.get("resolution") and not op_injected[0]:
            op_injected[0] = True
            op_mutate(row["wait_id"], lambda prev: {
                **prev, "pending_action": {"request_id": "req-op-retry", "action": "retry"}})
        return res

    monkeypatch.setattr(op_wait, "_publish", op_publish)
    op_out = op_wait.wait(client, quota(), {"model": MODEL, "model_role": "reviewer:main", "use_local": False,
                                            "model_account_override": "account-a"})
    assert op_busy == [True] and op_out["model_account_override"] == "account-a"
    final_row = next(iter(db.values()))
    assert final_row["state"] == "resolved" and final_row["resolution"] == "retry_requested"
    assert final_row.get("applied_request_id") == "req-op-retry"


@pytest.mark.parametrize("orig_pin,expected_wire", [
    ("account-a", {"mode": "pin", "profileId": "account-a"}),
    ("", {"mode": "auto"}),
])
def test_deferred_fallback_verified_retry_survives_ask_kept_and_catches_independent_edit(
        live_wait, monkeypatch, tmp_path, orig_pin, expected_wire):
    """R16-P1a: After a primary content refusal, a deferred fallback's verified retry (pinned A or Auto) survives
    ask_kept() when an unconfirmed switch saved B, while an independent edit to C still wakes ROUTE_MOVED_WAKE."""
    from ouroboros import (
        config, failure_classification, llm_substitution, loop_routes,
        model_slots, route_choice, window_learning,
    )
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", "openrouter/primary")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"fallback": [orig_pin]}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    polls = []

    def catalog(source, profile=None, **k):
        polls.append(profile)
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if (profile or "") == orig_pin else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish
    injected = [False]

    def publish_unconfirmed(row, **kw):
        if kw.get("resolution") == "resource_available" and not injected[0]:
            injected[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"fallback": ["account-b"]}))
            return {**row, "state": "waiting", "saved_request_id": "req-sw-fb", "_mail_write_unconfirmed": "req-sw-fb",
                    "pending_action": {"request_id": "req-sw-fb", "action": "switch", "model": MODEL,
                                       "use_local": False, "credential_profile_id": "account-b"}}
        return orig_publish(row, **kw)

    monkeypatch.setattr(owner, "_publish", publish_unconfirmed)
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)

    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": orig_pin or "auto-a"},
    )
    err.status_code, err.provider_response_received, err.requested_profile = 429, True, orig_pin
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    err.model_role_route = {"role": "fallback:0", "model": MODEL, "use_local": False, "credential_profile_id": orig_pin}

    @model_wait.model_waitable()
    def send_fb(self, *, model, use_local=False, model_role="fallback:0", model_account_override=None,
                model_poll_control=None, wait_for_resources=True):
        raise err

    with model_wait.operation_wait_scope(owner), owner.defer_resource_wait("fallback:0", defer_allowed=True) as deferred:
        with pytest.raises(ClaudexorModelError):
            send_fb(client, model=MODEL, use_local=False, model_role="fallback:0", model_account_override=orig_pin)
    quota_held = [(deferred, None, (MODEL, False, orig_pin))]
    usage = {"execution_id": "exec-r16", "llm_call_refs": [
        {"round": 1, "round_id": "exec-r16:round:1", "model": "openrouter/primary", "use_local": False,
         "failure_code": "content_filter", "llm_call_id": "call-denial"},
    ]}
    resumed = loop_routes.ask_kept(deferred, quota_held, owner, usage, 1)
    assert resumed["model_account_override"] == orig_pin
    assert getattr(resumed["model_account_override"], "verified_retry", False)

    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    with model_wait.operation_wait_scope(owner):
        _, acct = model_slots.prepared_model_binding(
            {"model_role": "fallback:0", "task_metadata": {}}, overrides=owner.overrides, send_route=(MODEL, False))
        if acct is None and getattr(resumed.get("model_account_override"), "verified_retry", False):
            acct = resumed["model_account_override"]
        kept = failure_classification.unheld_account(
            owner.tool_context, "fallback:0", (MODEL, False), acct, failure_classification.RecoveryRoutes({}, 1))
        retry_call = SimpleNamespace(model_role="fallback:0", active_model=MODEL, active_use_local=False,
                                     tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=kept,
                                     accumulated_usage={}, round_idx=1, task_id="t-fb", task_type="task",
                                     drive_logs=logs, event_queue=None, defer_resource_wait=False)
        role, bound = window_learning.bind_send(retry_call, None)
        opts = failure_classification.continuation_send_options(retry_call, role, bound, ordinary=False)
        wire, _ = llm_substitution.send_account(
            {"source": "codex", "model": MODEL, "resolved_model": "exact-model"}, [],
            {"model_role": role, "model_account_override": opts["model_account_override"]})
        assert wire == expected_wire

    # Control: an independent Settings edit to account-c invalidates verified_retry_stands and wakes ROUTE_MOVED_WAKE.
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"fallback": ["account-c"]}))
    monkeypatch.setattr(deferred, "ask_owner", lambda _w: resumed)
    with pytest.raises(model_wait.ModelWaitInterrupted) as woken:
        loop_routes.ask_kept(deferred, quota_held, owner, usage, 1)
    assert woken.value.control_reason == route_choice.ROUTE_MOVED_WAKE

    # R17-P1a & R18-P1a: Independent edit AFTER ask_kept() (before bind_send, between bind_send and
    # continuation_send_options, or before direct replacement_account): all reject stale verified_retry with ROUTE_MOVED_WAKE.
    with model_wait.operation_wait_scope(owner):
        stale_call = SimpleNamespace(model_role="fallback:0", active_model=MODEL, active_use_local=False,
                                     tools=SimpleNamespace(_ctx=owner.tool_context),
                                     checked_account=resumed["model_account_override"],
                                     accumulated_usage={}, round_idx=1, task_id="t-fb2", task_type="task",
                                     drive_logs=logs, event_queue=None, defer_resource_wait=False)
        with pytest.raises(model_wait.ModelWaitInterrupted) as woken_refit:
            window_learning.bind_send(stale_call, None)
        assert woken_refit.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        assert stale_call.checked_account is None
        rep_call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context),
                                   checked_account=resumed["model_account_override"],
                                   active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
        with pytest.raises(model_wait.ModelWaitInterrupted) as woken_rep:
            failure_classification.replacement_account(
                rep_call, "fallback:0", resumed["model_account_override"], (MODEL, False))
        assert woken_rep.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        with pytest.raises(model_wait.ModelWaitInterrupted) as woken_opt:
            failure_classification.continuation_send_options(
                SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context),
                                checked_account=resumed["model_account_override"], defer_resource_wait=False,
                                active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1),
                "fallback:0", resumed["model_account_override"], ordinary=False)
        assert woken_opt.value.control_reason == route_choice.ROUTE_MOVED_WAKE


def test_verified_retry_invalidated_on_following_main_source_change_and_api_fallback_connection_toggle(
        live_wait, monkeypatch, tmp_path):
    """R17-P1a & R17-P1b: (1) An independent following-Main source change (even to Auto with no pin) before bind_send
    invalidates verified_retry and wakes ROUTE_MOVED_WAKE; (2) toggling an API fallback's connection state after an
    unconfirmed switch invalidates _ignored_switch_stands / verified_retry_stands and wakes ROUTE_MOVED_WAKE."""
    from ouroboros import config, llm_route_options, loop_routes, route_choice, window_learning
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)

    # 1. Following Main: verified_retry ignored unconfirmed Claude B, then independent edit moves Main to Gemini Auto!
    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=gemini-3")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.following("main"),
                                         active_model=MODEL, active_use_local=False)
    stale_main_pin = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", "claudexor::claude=claude-opus-5-6", False, "claude-b", None))
    main_call = SimpleNamespace(model_role="main", active_model=MODEL, active_use_local=False,
                                tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=stale_main_pin,
                                accumulated_usage={}, round_idx=1, task_id="t-main-src", task_type="task",
                                drive_logs=logs, event_queue=None, defer_resource_wait=False)
    with model_wait.operation_wait_scope(owner):
        with pytest.raises(model_wait.ModelWaitInterrupted) as woken_main:
            window_learning.bind_send(main_call, None)
    assert woken_main.value.control_reason == route_choice.ROUTE_MOVED_WAKE
    assert main_call.checked_account is None

    # 2. API fallback connection toggled (enabled -> disabled, and disabled -> enabled) after unconfirmed switch.
    api_model = "openrouter@work::anthropic/claude-opus-5.5"
    for before_enabled, after_enabled in ((True, False), (False, True)):
        monkeypatch.setenv("OUROBOROS_MODEL", "openrouter/primary")
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", MODEL)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"fallback": ["account-a"]}))
        monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([
            {"kind": "openrouter", "name": "work", "label": "Work", "enabled": before_enabled, "api_key": "fixture-key"}
        ]))
        monkeypatch.setattr(client, "claudexor_model_catalog", lambda source, profile=None, **k: {
            "source": source, "credentialProfileId": profile or "",
            "models": [{"id": "exact-model"}] if profile == "account-a" else []})
        owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.following("main"),
                                             active_model=MODEL, active_use_local=False)
        orig_publish = owner._publish
        planted = [False]

        def plant_api_unconfirmed(row, _orig=orig_publish, _planted=planted, **kw):
            res = _orig(row, **kw)
            if not kw.get("resolution") and not _planted[0]:
                _planted[0] = True
                saved_conn = route_choice.api_connection_watch_state(api_model, False)
                monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", api_model)
                monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
                owner.mutate_row(row["wait_id"], lambda prev: {
                    **(prev or row), "saved_request_id": "req-api-sw", "_saved_fallback_connection": saved_conn,
                    "_mail_write_unconfirmed": "req-api-sw",
                    "pending_action": {"request_id": "req-api-sw", "action": "switch", "model": api_model,
                                       "use_local": False, "credential_profile_id": "", "persist_role": True}})
            return res

        monkeypatch.setattr(owner, "_publish", plant_api_unconfirmed)
        err = ClaudexorModelError(
            {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
            route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
        )
        err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
        err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
        deferred = model_wait.ResourceDeferral("fallback:0")
        with model_wait.operation_wait_scope(owner):
            deferred.retain(client, err, {"model": MODEL, "use_local": False, "model_role": "fallback:0",
                                          "model_account_override": llm_route_options.settings_pin("account-a", (MODEL, False, "account-a"))})
            resumed = deferred.ask_owner(owner)
        monkeypatch.setattr(owner, "_publish", orig_publish)
        assert llm_route_options.verified_retry_stands(resumed, "fallback:0") is True
        # Toggle the API connection's enabled state -> verified_retry_stands MUST turn False and ask_kept wakes!
        monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([
            {"kind": "openrouter", "name": "work", "label": "Work", "enabled": after_enabled, "api_key": "fixture-key"}
        ]))
        assert llm_route_options.verified_retry_stands(resumed, "fallback:0") is False
        held = [(deferred, None, (MODEL, False, "account-a"))]
        usage = {"execution_id": "exec-conn", "llm_call_refs": [
            {"round": 1, "round_id": "exec-conn:round:1", "model": "openrouter/primary", "use_local": False,
             "failure_code": "content_filter", "llm_call_id": "deny-conn"},
        ]}
        monkeypatch.setattr(deferred, "ask_owner", lambda _w, _r=resumed: _r)
        with pytest.raises(model_wait.ModelWaitInterrupted) as woken_conn:
            loop_routes.ask_kept(deferred, held, owner, usage, 1)
        assert woken_conn.value.control_reason == route_choice.ROUTE_MOVED_WAKE


def test_r18_source_change_after_bind_send_and_helper_retry_revalidate_verified_pin(live_wait, monkeypatch):
    """R18-P1a & R18-P1b: (1) Changing Settings to Gemini Auto between bind_send() and continuation_send_options()
    (or before direct reprepare) wakes ROUTE_MOVED_WAKE on both Main and fallback:0 instead of sending Codex Auto;
    (2) Light helper retries without reprepare revalidate Settings-derived verified_retry (sending C, or rebinding
    when Light's model moves) while preserving genuinely fixed caller-owned accounts."""
    from ouroboros import failure_classification, llm_route_options, llm_substitution, route_choice

    _root, _gateway, _client, owner, _events, _decide = live_wait
    target = {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}

    # 1. Source change to Gemini Auto between bind_send() and continuation_send_options() / direct reprepare.
    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=gemini-3")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "claudexor::gemini=gemini-3")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.following("main"),
                                         active_model=MODEL, active_use_local=False)
    for role, ignored_model in (
        ("main", "claudexor::claude=claude-opus-5-6"),
        ("fallback:0", "claudexor::claude=claude-opus-5-6"),
    ):
        stale_pin = llm_route_options.settings_pin(
            "account-a", (MODEL, False, "account-a") if role == "main" else None,
            verified_retry=True, restore_none=(role == "main"),
            ignored_slot=(role, ignored_model, False, "claude-b", None))
        call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=stale_pin,
                               defer_resource_wait=False, active_model=MODEL, active_use_local=False,
                               accumulated_usage={}, round_idx=1)
        with model_wait.operation_wait_scope(owner):
            with pytest.raises(model_wait.ModelWaitInterrupted) as w_cont:
                failure_classification.continuation_send_options(call, role, stale_pin, ordinary=False)
            assert w_cont.value.control_reason == route_choice.ROUTE_MOVED_WAKE
            call2 = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=stale_pin,
                                    active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
            with pytest.raises(model_wait.ModelWaitInterrupted) as w_rep:
                failure_classification.replacement_account(call2, role, stale_pin, (MODEL, False))
            assert w_rep.value.control_reason == route_choice.ROUTE_MOVED_WAKE

    # 2. Light helper without registered reprepare callback:
    # (a) Settings-derived verified_retry invalidated by independent move B -> C resolves C in reprepare,
    #     route_projection_pin, and send_account (wire pins C, never stale A).
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-c"}))
    owner.tool_context = None
    stale_light = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=False,
        ignored_slot=("light", MODEL, False, "account-b", None))
    reprepared = owner.reprepare("light", {"model": MODEL, "use_local": False, "model_role": "light",
                                           "model_account_override": stale_light})
    assert reprepared["model_account_override"] == "account-c"
    assert getattr(reprepared["model_account_override"], "settings_binding", None) == (MODEL, False, "account-c")
    assert not getattr(reprepared["model_account_override"], "verified_retry", False)
    assert llm_route_options.route_projection_pin(owner, "light", MODEL, False, stale_light, round_wake=False) == (
        "account-c", (MODEL, False, "account-c"))
    wire_c, _ = llm_substitution.send_account(target, [], {"model_role": "light", "model_account_override": stale_light})
    assert wire_c == {"mode": "pin", "profileId": "account-c"}

    # (b) Genuinely fixed caller-owned account (settings_binding=None) stays pinned to "fixed" in all three paths!
    fixed_pin = llm_route_options.settings_pin(
        "fixed", None, verified_retry=True, restore_none=False,
        ignored_slot=("light", MODEL, False, "account-b", None))
    rep_fixed = owner.reprepare("light", {"model": MODEL, "use_local": False, "model_role": "light",
                                          "model_account_override": fixed_pin})
    assert rep_fixed["model_account_override"] == "fixed" and type(rep_fixed["model_account_override"]) is str
    assert llm_route_options.route_projection_pin(owner, "light", MODEL, False, fixed_pin, round_wake=False) == (
        "fixed", None)
    wire_fixed, _ = llm_substitution.send_account(target, [], {"model_role": "light", "model_account_override": fixed_pin})
    assert wire_fixed == {"mode": "pin", "profileId": "fixed"}


def test_store_busy_in_pre_dispatch_pause_preserves_accepted_retry(live_wait, monkeypatch):
    """R16-P1b: Transient StoreBusy from pre_dispatch_pause() right after an accepted Retry (or after a requeued
    receipt write) defers cleanly on both TaskModelWait and review_operation._OperationWait without task_ended."""
    import copy
    import queue
    from ouroboros import config, review_operation, route_choice, task_store
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.store import StoreBusy

    _root, _gateway, client, owner, events, decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    owner.auto_continue["main"] = False
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)

    def quota():
        err = ClaudexorModelError(
            {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
            route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
        )
        err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
        err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
        return err

    # 1. TaskModelWait: Retry accepted -> StoreBusy on pre_dispatch_pause right before apply -> StoreBusy on receipt write
    # -> StoreBusy on pre_dispatch_pause after requeue -> finally commits retry_requested cleanly.
    orig_publish = owner._publish
    injected, pause_busy_count, write_busy = [False], [0], [False]

    def publish_hook(row, **kw):
        if kw.get("resolution") == "retry_requested" and not write_busy[0]:
            write_busy[0] = True
            raise StoreBusy("write contention", reason="contention")
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and not injected[0]:
            injected[0] = True
            resp = decide({"decision_id": f"model_wait:{owner.task_id}:{row['wait_id']}",
                           "request_id": "req-pause-busy", "action": "retry", "revision": row["revision"]})
            assert resp.status_code == 202
        return res

    def pause_busy():
        if any(r.get("_action") for r in owner.waits.values()) and pause_busy_count[0] < 2:
            pause_busy_count[0] += 1
            raise StoreBusy("pause fence contention", reason="contention")
        return None

    monkeypatch.setattr(owner, "_publish", publish_hook)
    monkeypatch.setattr(owner, "pre_dispatch_pause", pause_busy)
    out = owner.wait(client, quota(), {"model": MODEL, "model_role": "main", "use_local": False})
    assert pause_busy_count == [2] and write_busy == [True] and out["model"] == MODEL
    drained = []
    while not events.empty():
        drained.append(events.get_nowait())
    resolved = [ev for ev in drained if ev.get("type") == "task_model_wait" and ev.get("state") == "resolved"]
    assert resolved and resolved[-1]["resolution"] == "retry_requested"
    assert resolved[-1].get("applied_request_id") == "req-pause-busy"

    # 2. _OperationWait: StoreBusy from pre_dispatch_pause right after _drain_controls queues Retry.
    db, op_injected, op_pause_busy = {}, [False], [False]

    def op_mutate(wid, transform):
        updated = transform(copy.deepcopy(db.get(wid)))
        if updated is not None:
            db[wid] = updated
        return copy.deepcopy(db.get(wid) or {})

    op_wait = review_operation._OperationWait(
        task={"id": "op-pause", "_attempt": 1, "model_wait_owner_id": "op-owner"},
        drive_root=str(_root), event_queue=queue.Queue(), worker_slot_held=False,
        row_mutator=op_mutate, rows_reader=lambda: copy.deepcopy(db), owner_control=lambda: None,
    )
    op_wait.canonical_root = str(_root)
    op_wait.auto_continue["reviewer:main"] = False
    op_wait.author_call_awaited = lambda: False

    def op_pause():
        if any(r.get("_action") for r in op_wait.waits.values()) and not op_pause_busy[0]:
            op_pause_busy[0] = True
            raise StoreBusy("op pause contention", reason="contention")
        return None

    op_wait.pre_dispatch_pause = op_pause
    monkeypatch.setattr(task_store, "signature", lambda *_a: (1, "rev-op2") if op_injected[0] else None)
    orig_op_publish = op_wait._publish

    def op_publish(row, **kw):
        res = orig_op_publish(row, **kw)
        if not kw.get("resolution") and not op_injected[0]:
            op_injected[0] = True
            op_mutate(row["wait_id"], lambda prev: {
                **prev, "pending_action": {"request_id": "req-op-pause-retry", "action": "retry"}})
        return res

    monkeypatch.setattr(op_wait, "_publish", op_publish)
    op_out = op_wait.wait(client, quota(), {"model": MODEL, "model_role": "reviewer:main", "use_local": False,
                                            "model_account_override": "account-a"})
    assert op_pause_busy == [True] and op_out["model_account_override"] == "account-a"
    final_row = next(iter(db.values()))
    assert final_row["state"] == "resolved" and final_row["resolution"] == "retry_requested"
    assert final_row.get("applied_request_id") == "req-op-pause-retry"


def test_r19_adapter_repair_declines_moved_helper_destination(live_wait, monkeypatch):
    """R19-P1a: On auth_changed after a verified Light retry, _retry_preparation declines the optional adapter repair
    whenever Settings moved Light to another source/model (e.g. Gemini pinned) or to local execution, instead of
    rebuilding the original Codex target with a foreign profileId or remote Auto; same-model account move still repairs."""
    from ouroboros import llm_claudexor, llm_route_options

    _root, _gateway, _client, owner, _events, _decide = live_wait
    owner.tool_context = None
    target = {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}
    payload = {"messages": [{"role": "user", "content": "hi"}], "tools": None}
    stale_light = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=False,
        ignored_slot=("light", MODEL, False, "account-b", None))
    params = {"model_role": "light", "model_account_override": stale_light}
    err = llm_claudexor.ClaudexorModelNotDispatched(
        {"code": "auth_changed", "message": "auth rotated"},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"},
    )
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)

    with model_wait.operation_wait_scope(owner):
        # 1. Settings moved Light to Gemini pinned (gemini-only): repair MUST be declined (None).
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "claudexor::gemini=gemini-3")
        monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "gemini-only"}))
        assert llm_claudexor._retry_preparation(target, payload, params, err) is None

        # 2. Settings moved Light to local execution (even with same model string): repair MUST be declined (None).
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
        monkeypatch.setenv("USE_LOCAL_LIGHT", "true")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
        assert llm_claudexor._retry_preparation(target, payload, params, err) is None

        # 3. Control: Settings moved Light to account-c on the SAME Codex model: repair succeeds with account-c.
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
        monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-c"}))
        repaired = llm_claudexor._retry_preparation(target, payload, params, err)
        assert isinstance(repaired, dict)
        assert repaired["model"] == MODEL and repaired["use_local"] is False
        assert repaired["model_account_override"] == "account-c"


@pytest.mark.parametrize("timing", ["post_reprepare", "wire_time"])
@pytest.mark.parametrize("dest_model,dest_local", [
    ("claudexor::gemini=gemini-3", False),
    ("local/llama-3", True),
])
def test_r19_late_helper_source_change_rebinds_without_obsolete_send(
    live_wait, monkeypatch, timing, dest_model, dest_local
):
    """R19-P1b: When Light moves to Gemini Auto or local execution AFTER reprepare() (before route_projection_pin
    or between route_projection_pin and send_account_pin), no obsolete remote Codex Auto send is ever issued;
    model_waitable rebinds cleanly to the new destination, and direct send_account raises ROUTE_MOVED_WAKE."""
    from ouroboros import llm_route_options, llm_substitution, route_choice

    _root, _gateway, client, owner, _events, _decide = live_wait
    owner.tool_context = None
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
    stale_light = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=False,
        ignored_slot=("light", MODEL, False, "account-b", None))

    def move_light():
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", dest_model)
        monkeypatch.setenv("USE_LOCAL_LIGHT", "true" if dest_local else "false")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))

    dispatched = []

    @model_wait.model_waitable()
    def send(self, *, model, use_local=False, model_role="light", model_account_override=None,
             model_poll_control=None, wait_for_resources=True):
        if timing == "wire_time" and model == MODEL and not use_local:
            move_light()
        if not use_local:
            wire, _ = llm_substitution.send_account(
                {"source": "codex" if "codex" in model else "gemini", "usage_model": model, "resolved_model": "m"},
                [], {"model_role": model_role, "model_account_override": model_account_override})
        else:
            wire = {"mode": "local"}
        dispatched.append((model, use_local, wire))
        return {"content": "ok"}, {}

    if timing == "post_reprepare":
        move_light()
    with model_wait.operation_wait_scope(owner):
        msg, _usage = send(client, model=MODEL, use_local=False, model_role="light",
                           model_account_override=stale_light)
    assert msg["content"] == "ok"
    assert dispatched == [(dest_model, dest_local, {"mode": "local"} if dest_local else {"mode": "auto"})]

    # Direct send_account outside model_waitable also refuses obsolete Codex Auto with ROUTE_MOVED_WAKE.
    with pytest.raises(model_wait.ModelWaitInterrupted) as exc:
        llm_substitution.send_account(
            {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}, [],
            {"model_role": "light", "model_account_override": stale_light})
    assert exc.value.control_reason == route_choice.ROUTE_MOVED_WAKE
    assert exc.value.helper_rebind == (dest_model, dest_local, "")


@pytest.mark.parametrize("restore_none", [False, True])
def test_r19_aba_split_settings_read_never_restores_unconfirmed_account(live_wait, monkeypatch, restore_none):
    """R19-P1c: With authorized A, ignored B, and successive Settings readings yielding C then B (ABA race),
    one live_route_scope() covers validation, movement checks, and pin resolution so neither Light nor direct
    Main reprepare can ever restore unconfirmed B."""
    from ouroboros import failure_classification, llm_route_options, llm_substitution, route_choice

    _root, _gateway, _client, owner, _events, _decide = live_wait
    target = {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}

    def install_aba(role_key: str, slot_env: str):
        reads = [0]
        seq = [
            {slot_env: MODEL, MODEL_ACCOUNTS_KEY: json.dumps({role_key: "account-c"})},
            {slot_env: MODEL, MODEL_ACCOUNTS_KEY: json.dumps({role_key: "account-b"})},
        ]

        def aba_reading():
            idx = min(reads[0], len(seq) - 1)
            reads[0] += 1
            return (dict(seq[idx]), dict(seq[idx])), ("aba", idx, 0, 0, 0)

        monkeypatch.setattr(route_choice, "_route_view_reading", aba_reading)
        return reads

    # 1. Light send_account_pin: read 1 = C, read 2 = B -> must return C in ONE reading.
    owner.tool_context = None
    stale_light = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=restore_none,
        ignored_slot=("light", MODEL, False, "account-b", None))
    reads = install_aba("light", "OUROBOROS_MODEL_LIGHT")
    wire, _ = llm_substitution.send_account(target, [], {"model_role": "light", "model_account_override": stale_light})
    assert wire == {"mode": "pin", "profileId": "account-c"} and reads == [1]

    # 2. Light route_projection_pin: read 1 = C, read 2 = B -> must return C in ONE reading.
    reads = install_aba("light", "OUROBOROS_MODEL_LIGHT")
    pin, origin = llm_route_options.route_projection_pin(owner, "light", MODEL, False, stale_light, round_wake=False)
    assert pin == "account-c" and origin == (MODEL, False, "account-c") and reads == [1]

    # 3. Light refresh_retry_kwargs followed by send_account_pin after flip to B -> wire is still C (never B).
    reads = install_aba("light", "OUROBOROS_MODEL_LIGHT")
    refreshed = owner.reprepare("light", {"model": MODEL, "use_local": False, "model_role": "light",
                                          "model_account_override": stale_light})
    assert refreshed["model_account_override"] == "account-c" and reads == [1]
    wire_after, _ = llm_substitution.send_account(target, [], refreshed)
    assert wire_after == {"mode": "pin", "profileId": "account-c"}

    # 4. Direct explicit Main replacement_account: read 1 = C, read 2 = B -> must return C in ONE reading.
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    stale_main = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=restore_none,
        ignored_slot=("main", MODEL, False, "account-b", None))
    reads = install_aba("main", "OUROBOROS_MODEL")
    with model_wait.operation_wait_scope(owner):
        call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=stale_main,
                               active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
        rep = failure_classification.replacement_account(call, "main", stale_main, (MODEL, False))
        assert rep == "account-c" and reads == [1]
        assert getattr(rep, "settings_binding", None) == (MODEL, False, "account-c")
        assert getattr(rep, "restore_none", False) is restore_none
        assert not getattr(rep, "verified_retry", False)
        wire_main, _ = llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": rep})
        assert wire_main == {"mode": "pin", "profileId": "account-c"}


@pytest.mark.parametrize("role,settings_binding", [
    ("main", (MODEL, False, "account-a")),
    ("fallback:0", (MODEL, False, "account-a")),
    ("fallback:0", None),
])
def test_r20_main_and_fallback_keep_verified_retry_protection_after_replacement(
    live_wait, monkeypatch, role, settings_binding
):
    """R20-P1-1: replacement_account() clears verified_retry on call.checked_account (so subsequent bind_send never
    bypasses) while preserving verified_retry + ignored_slot on the returned dispatch pin for Main and fallback:0
    (including checked_fallback with settings_binding=None) across projection, wire send, and auth_changed repair."""
    import pathlib
    from ouroboros import failure_classification, llm_claudexor, llm_route_options, llm_substitution, route_choice

    _root, _gateway, _client, owner, _events, _decide = live_wait
    target = {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b", "fallback": ["account-b"]}))
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.following("main"),
                                         active_model=MODEL, active_use_local=False)
    verified = llm_route_options.settings_pin(
        "account-a", settings_binding, verified_retry=True, restore_none=(role == "main"),
        ignored_slot=(role, MODEL, False, "account-b", None))
    call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=verified,
                           defer_resource_wait=False, active_model=MODEL, active_use_local=False,
                           accumulated_usage={}, round_idx=1)

    with model_wait.operation_wait_scope(owner):
        opts = failure_classification.continuation_send_options(call, role, verified, ordinary=False)
        dispatch_pin = opts["model_account_override"]
        # call.checked_account drops verified_retry, while dispatch_pin preserves it for THIS physical dispatch.
        assert not getattr(call.checked_account, "verified_retry", False)
        assert dispatch_pin == "account-a" and getattr(dispatch_pin, "verified_retry", False)

        # While ignored B still stands, wire sends A cleanly.
        wire_ok, _ = llm_substitution.send_account(target, [], {"model_role": role, "model_account_override": dispatch_pin})
        assert wire_ok == {"mode": "pin", "profileId": "account-a"}

        # Now Settings independently moves to Gemini Auto -> projection, wire, and auth_changed repair ALL wake!
        monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=gemini-3")
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "claudexor::gemini=gemini-3")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_proj:
            llm_route_options.route_projection_pin(owner, role, MODEL, False, dispatch_pin, round_wake=True)
        assert w_proj.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_wire:
            llm_substitution.send_account(target, [], {"model_role": role, "model_account_override": dispatch_pin})
        assert w_wire.value.control_reason == route_choice.ROUTE_MOVED_WAKE

        # auth_changed adapter repair via _unstarted_repair (both without callback and via replacement_account callback)
        # MUST raise ROUTE_MOVED_WAKE and NEVER emit model_operation_reissued!
        reissued = []
        monkeypatch.setattr(llm_claudexor, "append_jsonl", lambda _p, ev: reissued.append(ev.get("type")))
        inv = SimpleNamespace(root=pathlib.Path(_root), task_id="t-r20", role=role, operation_id="op-r20")
        err = llm_claudexor.ClaudexorModelNotDispatched(
            {"code": "auth_changed", "message": "rotated"}, operation_id="op-r20",
            route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"})
        err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
        payload = {"messages": [{"role": "user", "content": "hi"}], "tools": None}
        params = {"model_role": role, "model_account_override": dispatch_pin}
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_auth:
            llm_claudexor._unstarted_repair(target, payload, params, inv, err, set())
        assert w_auth.value.control_reason == route_choice.ROUTE_MOVED_WAKE and reissued == []
        # Also verify _reprepare_waiting_main's replacement_account gate when _model_observed_route is present.
        def main_cb(kw):
            account = kw.get("model_account_override")
            if account is None or "_model_observed_route" not in kw or getattr(account, "verified_retry", False):
                kw["model_account_override"] = failure_classification.replacement_account(
                    call, role, account, (kw["model"], bool(kw.get("use_local"))))
            return kw
        with owner.register_reprepare(role, main_cb, owner_model_wake=True):
            with pytest.raises(model_wait.ModelWaitInterrupted) as w_auth_cb:
                llm_claudexor._unstarted_repair(target, payload, params, inv, err, set())
        assert w_auth_cb.value.control_reason == route_choice.ROUTE_MOVED_WAKE and reissued == []


@pytest.mark.parametrize("exit_mode", ["manual_retry", "auto_catalog"])
def test_r20_aba_across_wait_to_reprepare_never_sends_unconfirmed_b(live_wait, monkeypatch, exit_mode):
    """R20-P1-2: With an armed Main rollback marker for B, manual Retry or automatic catalog recovery selects/admits C
    and carries B's exclusion across wait -> replacement_account -> deferred bind_send -> send_account so returning
    Settings to unconfirmed B before reprepare NEVER constructs a payload pinned to B."""
    from ouroboros import config, failure_classification, llm_substitution, model_slots, route_choice, window_learning
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, decide = live_wait
    target = {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    owner.auto_continue["main"] = (exit_mode == "auto_catalog")
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)

    polls = []
    def catalog(source, profile=None, **k):
        polls.append(profile)
        if len(polls) == 1:
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
            return {"source": source, "credentialProfileId": profile or "", "models": []}
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if profile == "account-c" else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish
    planted = [False]

    def publish_hook(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and not planted[0]:
            planted[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "_main_settings_save_request_id": f"req-r20-{exit_mode}",
                "_main_settings_save_binding": [MODEL, False, "account-b"]})
            if exit_mode == "manual_retry":
                # Independent move to C right before Retry is accepted.
                monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
                resp = decide({"decision_id": f"model_wait:{owner.task_id}:{row['wait_id']}",
                               "request_id": "req-r20-retry", "action": "retry", "revision": row["revision"]})
                assert resp.status_code == 202
        return res

    monkeypatch.setattr(owner, "_publish", publish_hook)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"})
    err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    out = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False})
    monkeypatch.setattr(owner, "_publish", orig_publish)

    # ABA flip: Settings returns to unconfirmed B BEFORE replacement_account() and BEFORE deferred retry binding!
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    with model_wait.operation_wait_scope(owner):
        # 1. Direct reprepare path (replacement_account -> send_account).
        call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account="account-a",
                               active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
        pin = failure_classification.replacement_account(call, "main", out["model_account_override"], (MODEL, False))
        wire, _ = llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": pin})
        assert wire == {"mode": "pin", "profileId": "account-c"}

        # 2. Deferred retry path (loop_model_call:343 -> bind_send -> continuation_send_options -> send_account).
        _, acct = model_slots.prepared_model_binding(
            {"model_role": "main", "task_metadata": {}}, overrides=owner.overrides, send_route=(MODEL, False))
        if acct is None and getattr(out.get("model_account_override"), "verified_retry", False):
            from ouroboros import llm_route_options
            if llm_route_options.verified_retry_stands(out, "main"):
                acct = out["model_account_override"]
        kept = failure_classification.unheld_account(
            owner.tool_context, "main", (MODEL, False), acct, failure_classification.RecoveryRoutes({}, 1))
        deferred_call = SimpleNamespace(model_role="main", active_model=MODEL, active_use_local=False,
                                        tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=kept,
                                        accumulated_usage={}, round_idx=1, defer_resource_wait=False)
        role, bound = window_learning.bind_send(deferred_call, None)
        opts = failure_classification.continuation_send_options(deferred_call, role, bound, ordinary=False)
        wire_def, _ = llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": opts["model_account_override"]})
        assert wire_def == {"mode": "pin", "profileId": "account-c"}


@pytest.mark.parametrize("wrapped_initial", [False, True])
@pytest.mark.parametrize("dest_model,dest_local", [
    ("local/llama-3", True),
    ("claudexor::gemini=gemini-3", False),
])
def test_r20_manual_retry_rebinds_moved_helper_to_local_and_gemini(
    live_wait, monkeypatch, wrapped_initial, dest_model, dest_local
):
    """R20-P1-3: On Light (initially implicit None or Settings-wrapped), moving Light to Local or Gemini Auto
    while manual Retry is accepted rebinds via apply_wait_rebind() instead of sending remote Codex Auto."""
    from ouroboros import config, llm_route_options, llm_substitution
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, decide = live_wait
    owner.tool_context = None
    owner.auto_continue["light"] = False
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)

    orig_publish = owner._publish
    accepted = [False]

    def publish_and_move(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and not accepted[0]:
            accepted[0] = True
            monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", dest_model)
            monkeypatch.setenv("USE_LOCAL_LIGHT", "true" if dest_local else "false")
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
            resp = decide({"decision_id": f"model_wait:{owner.task_id}:{row['wait_id']}",
                           "request_id": "req-r20-helper-retry", "action": "retry", "revision": row["revision"]})
            assert resp.status_code == 202
        return res

    monkeypatch.setattr(owner, "_publish", publish_and_move)
    sent = []

    @model_wait.model_waitable()
    def send(self, *, model, use_local=False, model_role="light", model_account_override=None,
             model_poll_control=None, wait_for_resources=True):
        if not use_local:
            wire, _ = llm_substitution.send_account(
                {"source": "codex" if "codex" in model else "gemini", "usage_model": model, "resolved_model": "m"},
                [], {"model_role": model_role, "model_account_override": model_account_override})
        else:
            wire = {"mode": "local"}
        sent.append((model, use_local, wire))
        if len(sent) == 1:
            err = ClaudexorModelError(
                {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
                route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"})
            err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
            err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
            raise err
        return {"content": "ok"}, {}

    initial_acct = llm_route_options.settings_pin("account-a", (MODEL, False, "account-a")) if wrapped_initial else None
    with model_wait.operation_wait_scope(owner):
        msg, _usage = send(client, model=MODEL, use_local=False, model_role="light", model_account_override=initial_acct)
    assert msg["content"] == "ok"
    assert sent == [
        (MODEL, False, {"mode": "pin", "profileId": "account-a"}),
        (dest_model, dest_local, {"mode": "local"} if dest_local else {"mode": "auto"}),
    ]


@pytest.mark.parametrize("wait2_mode", ["auto_catalog", "manual_retry"])
def test_r20_refreshed_restore_none_pin_updates_on_subsequent_wait(live_wait, monkeypatch, wait2_mode):
    """R20-P1-4: A refreshed non-verified wrapper with restore_none=True (created after Wait 1 moved B -> C)
    never freezes C across a second refusal; Wait 2 (automatic admission or manual Retry) advances to D (A -> C -> D)."""
    from ouroboros import config, llm_substitution, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, decide = live_wait
    target = {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(client, "claudexor_model_sources",
                        lambda **_k: {"sources": [{"id": "codex", "credentialHarness": "codex"}]})
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    stage, sends = [0], []

    def catalog(source, profile=None, **k):
        want = "account-a" if stage[0] == 1 else "account-d"
        return {"source": source, "credentialProfileId": profile or "",
                "models": [{"id": "exact-model"}] if profile == want else []}

    monkeypatch.setattr(client, "claudexor_model_catalog", catalog)
    orig_publish = owner._publish
    w1_planted, w2_acted = [False], [False]

    def publish_hook(row, **kw):
        if stage[0] == 1 and kw.get("resolution") == "resource_available" and not w1_planted[0]:
            w1_planted[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "_main_settings_save_request_id": "req-r20-p14-rb",
                "_main_settings_save_binding": [MODEL, False, "account-b"]})
            res = orig_publish(row, **kw)
            # Right after Wait 1 closes with verified_retry(A, restore_none=True), Settings moves to C before reprepare!
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
            return res
        res = orig_publish(row, **kw)
        if stage[0] == 2 and not kw.get("resolution") and not w2_acted[0]:
            w2_acted[0] = True
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-d"}))
            if wait2_mode == "manual_retry":
                resp = decide({"decision_id": f"model_wait:{owner.task_id}:{row['wait_id']}",
                               "request_id": "req-r20-p14-retry", "action": "retry", "revision": row["revision"]})
                assert resp.status_code == 202
        return res

    monkeypatch.setattr(owner, "_publish", publish_hook)

    @model_wait.model_waitable()
    def send(self, *, model, use_local=False, model_role="main", model_account_override=None,
             model_poll_control=None, wait_for_resources=True):
        wire, _ = llm_substitution.send_account(target, [], {"model_role": model_role, "model_account_override": model_account_override})
        pin = wire.get("profileId", "")
        sends.append(pin)
        if len(sends) <= 2:
            stage[0] = len(sends)
            if stage[0] == 2 and wait2_mode == "manual_retry":
                owner.auto_continue["main"] = False
            err = ClaudexorModelError(
                {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
                route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": pin})
            err.status_code, err.provider_response_received, err.requested_profile = 429, True, pin
            err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
            raise err
        return {"content": f"ok:{pin}"}, {"claudexor": {"requested_profile": pin}}

    with model_wait.operation_wait_scope(owner):
        msg, _usage = send(client, model=MODEL, use_local=False, model_role="main")
    assert sends == ["account-a", "account-c", "account-d"]
    assert msg["content"] == "ok:account-d"


@pytest.mark.parametrize("wire_target,expected_pin", [
    ({"safety": "account-c"}, "account-c"),
    ({}, ""),
])
def test_r20_safety_repair_reconciles_wire_time_account_change(live_wait, monkeypatch, wire_target, expected_pin):
    """R20-P1-5: When a verified Safety pin becomes invalid between route_projection and wire send so send_account_pin
    selects C (or Auto ''), model_waitable reconciles usage['model_role_route']['credential_profile_id'] with the
    physical request's requested_profile, so Safety's JSON repair runs on C (or Auto ''), never reverting to A."""
    from ouroboros import llm_route_options, llm_substitution, safety_evidence

    _root, _gateway, client, owner, _events, _decide = live_wait
    owner.tool_context = None
    target = {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}
    monkeypatch.setenv("OUROBOROS_MODEL_SAFETY", MODEL)
    monkeypatch.setenv("USE_LOCAL_SAFETY", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"safety": "account-b"}))
    stale_safety = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=False,
        ignored_slot=("safety", MODEL, False, "account-b", None))

    sent_pins = []

    @model_wait.model_waitable()
    def safety_chat(self, *, model, use_local=False, model_role="safety", model_account_override=None,
                    model_poll_control=None, wait_for_resources=True):
        if len(sent_pins) == 0:
            # Move Settings AFTER route_projection (which recorded account-a) and BEFORE send_account_pin!
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps(wire_target))
        wire, _ = llm_substitution.send_account(target, [], {"model_role": model_role, "model_account_override": model_account_override})
        requested = wire.get("profileId", "") if wire.get("mode") == "pin" else ""
        sent_pins.append(requested)
        content = "not-valid-json" if len(sent_pins) == 1 else '{"safe": true}'
        return {"content": content}, {"claudexor": {"requested_profile": requested}}

    with model_wait.operation_wait_scope(owner):
        _msg1, usage1 = safety_chat(client, model=MODEL, use_local=False, model_role="safety",
                                    model_account_override=stale_safety)
        route1 = safety_evidence._safety_attempt_route(usage1)
        resumed = safety_evidence._safety_attempt_binding(route1, (MODEL, False, "account-a"))
        assert resumed == (MODEL, False, expected_pin)
        _msg2, usage2 = safety_chat(client, model=resumed[0], use_local=resumed[1], model_role="safety",
                                    model_account_override=resumed[2])
        assert safety_evidence._safety_attempt_binding(safety_evidence._safety_attempt_route(usage2), resumed) == (
            MODEL, False, expected_pin)
    assert sent_pins == [expected_pin, expected_pin]


def test_r21_incompatible_intermediate_account_preserves_b_exclusion(live_wait, monkeypatch):
    """R21-P1-1: Explicit Codex Main with a rollback marker excluding B keeps B excluded even when Settings
    temporarily holds an incompatible Gemini account (gemini-only) during manual Retry, replacement_account,
    or deferred preparation; returning Settings to B never sends B, while staying on gemini-only refuses cleanly."""
    from ouroboros import config, failure_classification, llm_attempt, llm_route_options, llm_substitution, route_choice, window_learning
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, decide = live_wait
    target = {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    owner.auto_continue["main"] = False
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    orig_publish = owner._publish
    planted = [False]

    def plant_and_retry(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and not planted[0]:
            planted[0] = True
            owner.mutate_row(row["wait_id"], lambda prev: {
                **(prev or row), "_main_settings_save_request_id": "req-r21-rb",
                "_main_settings_save_binding": [MODEL, False, "account-b"]})
            monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=gemini-3")
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-only"}))
            resp = decide({"decision_id": f"model_wait:{owner.task_id}:{row['wait_id']}",
                           "request_id": "req-r21-retry", "action": "retry", "revision": row["revision"]})
            assert resp.status_code == 202
        return res

    monkeypatch.setattr(owner, "_publish", plant_and_retry)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"})
    err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    out = owner.wait(client, err, {"model": MODEL, "model_role": "main", "use_local": False})
    monkeypatch.setattr(owner, "_publish", orig_publish)

    # 1. Staying on incompatible Gemini + gemini-only: replacement_account preserves exclusion and wire refuses cleanly.
    with model_wait.operation_wait_scope(owner):
        call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account="account-a",
                               active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
        rep = failure_classification.replacement_account(call, "main", out["model_account_override"], (MODEL, False))
        assert getattr(rep, "verified_retry", False)
        with pytest.raises(llm_attempt.ConnectionUnavailable):
            llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": rep})

        # 2. Returning Settings to unconfirmed B BEFORE projection/wire: NEVER sends B!
        monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        wire_b, _ = llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": rep})
        assert wire_b == {"mode": "pin", "profileId": "account-a"}

        # 3. Deferred path via deferred_retry_account with incompatible Gemini + gemini-only, then B before bind_send.
        monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=gemini-3")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-only"}))
        checked_pin = llm_route_options.deferred_retry_account(
            {"model_role": "main", "task_metadata": {}}, None, owner, out, owner.tool_context, None,
            MODEL, False, "main", failure_classification.RecoveryRoutes({}, 1))
        monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        def_call = SimpleNamespace(model_role="main", active_model=MODEL, active_use_local=False,
                                   tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=checked_pin,
                                   accumulated_usage={}, round_idx=1, defer_resource_wait=False)
        role, bound = window_learning.bind_send(def_call, None)
        opts = failure_classification.continuation_send_options(def_call, role, bound, ordinary=False)
        wire_def, _ = llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": opts["model_account_override"]})
        assert wire_def == {"mode": "pin", "profileId": "account-a"}

        # 4. Automatic recovery admitting C with B excluded: Gemini+gemini-only during replacement_account, then B before wire -> sends C.
        verified_c = llm_route_options.settings_pin(
            "account-c", (MODEL, False, "account-c"), verified_retry=True, restore_none=True,
            ignored_slot=("main", MODEL, False, "account-b"))
        monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=gemini-3")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-only"}))
        rep_c = failure_classification.replacement_account(call, "main", verified_c, (MODEL, False))
        monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        wire_c, _ = llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": rep_c})
        assert wire_c == {"mode": "pin", "profileId": "account-c"}


def test_r21_destination_bound_ultrafast_never_transfers_to_verified_retry_account(monkeypatch):
    """R21-P1-2: Ultrafast confirmed specifically for account B never transfers to a verified retry on A or Auto
    while Settings holds unapplied B."""
    from ouroboros import llm_route_options, model_slots

    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    monkeypatch.setenv(model_slots.MODEL_PROCESSING_PREFERENCES_KEY, json.dumps({"main": "standard"}))
    metadata = {"processing": {"source": "room", "tier": "ultrafast", "route": [MODEL, False, "account-b"]}}

    for retry_pin in (
        llm_route_options.settings_pin("account-a", (MODEL, False, "account-a"), verified_retry=True,
                                       ignored_slot=("main", MODEL, False, "account-b")),
        llm_route_options.settings_pin("", (MODEL, False, ""), verified_retry=True,
                                       ignored_slot=("main", MODEL, False, "account-b")),
    ):
        assert model_slots.moved_send_processing_options(
            metadata, "standard", MODEL, False, "main", overrides={}, account=retry_pin
        )["processing_preference"] == "standard"
        assert model_slots.send_processing_options(
            metadata, MODEL, False, "main", overrides={}, account=retry_pin
        )["processing_preference"] == "standard"

    # Control: a dispatch genuinely bound to account-b still receives ultrafast.
    assert model_slots.moved_send_processing_options(
        metadata, "standard", MODEL, False, "main", overrides={}, account="account-b"
    )["processing_preference"] == "ultrafast"


@pytest.mark.parametrize("wrapped_initial", [False, True])
@pytest.mark.parametrize("move_stage", ["post_reprepare", "wire_time"])
def test_r21_manual_light_retry_post_reprepare_and_wire_move_to_local_rebinds(
    live_wait, monkeypatch, wrapped_initial, move_stage
):
    """R21-P1-3: After manual Light Retry is accepted while Settings still holds Codex A, moving Light to Local
    immediately after reprepare() or between route_projection and wire send rebinds to Local for both implicit
    None and Settings-wrapped accounts, with zero obsolete remote Codex Auto or Codex A payload."""
    from ouroboros import config, llm_route_options, llm_substitution
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, decide = live_wait
    owner.tool_context = None
    owner.auto_continue["light"] = False
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)

    def move_to_local():
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "local/llama-3")
        monkeypatch.setenv("USE_LOCAL_LIGHT", "true")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))

    orig_publish = owner._publish
    retried = [False]

    def publish_retry(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and not retried[0]:
            retried[0] = True
            resp = decide({"decision_id": f"model_wait:{owner.task_id}:{row['wait_id']}",
                           "request_id": "req-r21-light-retry", "action": "retry", "revision": row["revision"]})
            assert resp.status_code == 202
        return res

    monkeypatch.setattr(owner, "_publish", publish_retry)
    orig_reprepare = owner.reprepare
    moved = [False]

    def reprepare_hook(role, kw):
        out = orig_reprepare(role, kw)
        if move_stage == "post_reprepare" and not moved[0]:
            moved[0] = True
            move_to_local()
        return out

    monkeypatch.setattr(owner, "reprepare", reprepare_hook)
    sent = []

    @model_wait.model_waitable()
    def send(self, *, model, use_local=False, model_role="light", model_account_override=None,
             model_poll_control=None, wait_for_resources=True):
        if move_stage == "wire_time" and len(sent) == 1 and not use_local and not moved[0]:
            moved[0] = True
            move_to_local()
        if not use_local:
            wire, _ = llm_substitution.send_account(
                {"source": "codex", "usage_model": model, "resolved_model": "exact-model"},
                [], {"model_role": model_role, "model_account_override": model_account_override})
        else:
            wire = {"mode": "local"}
        sent.append((model, use_local, wire))
        if len(sent) == 1:
            err = ClaudexorModelError(
                {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
                route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"})
            err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
            err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
            raise err
        return {"content": "ok"}, {}

    initial_acct = llm_route_options.settings_pin("account-a", (MODEL, False, "account-a")) if wrapped_initial else None
    with model_wait.operation_wait_scope(owner):
        msg, _usage = send(client, model=MODEL, use_local=False, model_role="light", model_account_override=initial_acct)
    assert msg["content"] == "ok"
    assert sent == [
        (MODEL, False, {"mode": "pin", "profileId": "account-a"}),
        ("local/llama-3", True, {"mode": "local"}),
    ]


@pytest.mark.parametrize("role,env_key", [
    ("consciousness", "OUROBOROS_MODEL_CONSCIOUSNESS"),
    ("deep_review", "OUROBOROS_MODEL_DEEP_REVIEW"),
    ("light", "OUROBOROS_MODEL_LIGHT"),
])
def test_r21_manual_retry_preserves_explicit_round_model_for_helper_roles(live_wait, monkeypatch, role, env_key):
    """R21-P1-4: An acting round on Consciousness, Deep Review, or Light with an explicit switch_model choice on Codex
    keeps Codex on manual Retry even when the configured role slot in Settings is Gemini."""
    from ouroboros import config, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, decide = live_wait
    owner.auto_continue[role] = False
    monkeypatch.setenv(env_key, "claudexor::gemini=gemini-3")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    owner.tool_context = SimpleNamespace(
        task_metadata={"model_role": role}, route_choice=route_choice.explicit("switch_model"),
        active_model=MODEL, active_use_local=False)

    orig_publish = owner._publish
    retried = [False]

    def publish_retry(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and not retried[0]:
            retried[0] = True
            resp = decide({"decision_id": f"model_wait:{owner.task_id}:{row['wait_id']}",
                           "request_id": f"req-r21-exp-{role}", "action": "retry", "revision": row["revision"]})
            assert resp.status_code == 202
        return res

    monkeypatch.setattr(owner, "_publish", publish_retry)
    err = ClaudexorModelError(
        {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "auto-a"})
    err.status_code, err.provider_response_received, err.requested_profile = 429, True, ""
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)

    # Tested both with owner_model_wake=True (acting round) and direct wait with explicit tool_context.
    with owner.register_reprepare(role, lambda kw: kw, owner_model_wake=True):
        out_round = owner.wait(client, err, {"model": MODEL, "model_role": role, "use_local": False})
    assert out_round["model"] == MODEL and out_round["use_local"] is False
    retried[0] = False
    out_direct = owner.wait(client, err, {"model": MODEL, "model_role": role, "use_local": False})
    assert out_direct["model"] == MODEL and out_direct["use_local"] is False


def test_r21_wire_time_main_account_change_wakes_route_moved_for_hold_and_fit(live_wait, monkeypatch):
    """R21-P1-5: When a verified Main retry was prepared for A (with B excluded and round_wake=True), moving
    Settings to C after preparation/projection raises ROUTE_MOVED_WAKE so C's Retry-After hold and fit are checked
    instead of dispatching C with A's prepared fit."""
    from ouroboros import llm_route_options, llm_substitution, route_choice

    _root, _gateway, _client, owner, _events, _decide = live_wait
    target = {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    verified_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", MODEL, False, "account-b"))

    with model_wait.operation_wait_scope(owner), owner.register_reprepare("main", lambda kw: kw, owner_model_wake=True):
        # Settings moves to C after preparation -> both projection and wire wake ROUTE_MOVED_WAKE!
        monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_proj:
            llm_route_options.route_projection_pin(owner, "main", MODEL, False, verified_a, round_wake=True)
        assert w_proj.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_wire:
            llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": verified_a})
        assert w_wire.value.control_reason == route_choice.ROUTE_MOVED_WAKE

        # Control: Settings moving back to A (same prepared account) still sends A without spurious wake.
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
        wire_a, _ = llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": verified_a})
        assert wire_a == {"mode": "pin", "profileId": "account-a"}


def test_r21_deferred_following_main_refreshed_to_c_still_wakes_on_gemini_auto(live_wait, monkeypatch):
    """R21-P1-6: When deferred following Main refreshes verified A (excluding B) to compatible Codex C before
    bind_send, C keeps Settings provenance so a subsequent move to Gemini Auto raises ROUTE_MOVED_WAKE at
    bind_send, replacement_account, and send_account instead of sending Codex pinned to C."""
    from ouroboros import failure_classification, llm_route_options, llm_substitution, route_choice, window_learning

    _root, _gateway, _client, owner, _events, _decide = live_wait
    target = {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.following("main"),
                                         active_model=MODEL, active_use_local=False)
    resumed = {"model_account_override": llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", MODEL, False, "account-b"))}

    # Step 1: Settings moves to compatible Codex C during deferred preparation (deferred_retry_account).
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    with model_wait.operation_wait_scope(owner):
        checked_pin = llm_route_options.deferred_retry_account(
            {"model_role": "main", "task_metadata": {}}, None, owner, resumed, owner.tool_context, None,
            MODEL, False, "main", failure_classification.RecoveryRoutes({}, 1))
        assert checked_pin == "account-c" and getattr(checked_pin, "settings_binding", None) == (MODEL, False, "account-c")

        # Step 2: Settings moves Main to Gemini Auto BEFORE bind_send -> bind_send, replacement_account, and send_account all wake!
        monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=gemini-3")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
        retry_call = SimpleNamespace(model_role="main", active_model=MODEL, active_use_local=False,
                                     tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=checked_pin,
                                     accumulated_usage={}, round_idx=1, defer_resource_wait=False)
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_bind:
            window_learning.bind_send(retry_call, None)
        assert w_bind.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_rep:
            failure_classification.replacement_account(retry_call, "main", checked_pin, (MODEL, False))
        assert w_rep.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_wire:
            llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": checked_pin})
        assert w_wire.value.control_reason == route_choice.ROUTE_MOVED_WAKE


@pytest.mark.parametrize("return_stage", ["projection", "wire"])
def test_r22_cross_model_refresh_never_rebinds_back_to_excluded_unconfirmed_switch(
    live_wait, monkeypatch, return_stage
):
    """R22-P1-1: Light recovers Codex A while excluding unconfirmed Gemini B, refreshes to Codex C during
    reprepare, then Settings returns to Gemini B before projection or wire -> MUST reject rebind to B and send Codex C."""
    from ouroboros import llm_route_options, llm_substitution

    _root, _gateway, client, owner, _events, _decide = live_wait
    owner.tool_context = None
    gemini = "claudexor::gemini=gemini-3"
    verified_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("light", gemini, False, "account-b", None))

    # Step 1: During reprepare, Settings temporarily moves to Codex C -> refreshes to C while preserving ignored_slot!
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-c"}))
    refreshed = owner.reprepare("light", {"model": MODEL, "use_local": False, "model_role": "light",
                                          "model_account_override": verified_a})
    assert refreshed["model_account_override"] == "account-c"
    assert not getattr(refreshed["model_account_override"], "verified_retry", False)
    assert getattr(refreshed["model_account_override"], "ignored_slot", ()) == ("light", gemini, False, "account-b", None)

    def restore_excluded_gemini_b():
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", gemini)
        monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))

    dispatched = []

    @model_wait.model_waitable()
    def send(self, *, model, use_local=False, model_role="light", model_account_override=None,
             model_poll_control=None, wait_for_resources=True):
        if return_stage == "wire" and not dispatched:
            restore_excluded_gemini_b()
        wire, _ = llm_substitution.send_account(
            {"source": "codex" if "codex" in model else "gemini", "usage_model": model, "resolved_model": "m"},
            [], {"model_role": model_role, "model_account_override": model_account_override})
        dispatched.append((model, use_local, wire))
        return {"content": "ok"}, {}

    if return_stage == "projection":
        restore_excluded_gemini_b()
    with model_wait.operation_wait_scope(owner):
        msg, _usage = send(client, **refreshed)
    assert msg["content"] == "ok"
    assert dispatched == [(MODEL, False, {"mode": "pin", "profileId": "account-c"})]

    # Control: an independent move to a DIFFERENT Gemini account D still rebinds to Gemini D.
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", gemini)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-d"}))
    dispatched.clear()
    with model_wait.operation_wait_scope(owner):
        send(client, **refreshed)
    assert dispatched == [(gemini, False, {"mode": "pin", "profileId": "account-d"})]


def test_r22_ordinary_main_and_continuation_never_transfer_ultrafast_across_accounts(live_wait, monkeypatch):
    """R22-P1-2: (1) Ordinary Main resolves Ultrafast for A then Settings moves to B before _request -> payload asks B
    with Standard, never Ultrafast; (2) Primary continuation retaining probed A when Settings moved to B resolves
    Standard via continuation_retry.checked_account, never B's Ultrafast."""
    from ouroboros import failure_classification, llm_claudexor, model_slots, route_choice

    _root, _gateway, _client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(model_slots.MODEL_PROCESSING_PREFERENCES_KEY, json.dumps({"main": "standard"}))

    # 1. Ordinary Main: Ultrafast confirmed for A, resolved for A, then Settings switches to B before _request!
    meta_a = {"processing": {"source": "room", "tier": "ultrafast", "route": [MODEL, False, "account-a"]}}
    owner.tool_context = SimpleNamespace(task_metadata=meta_a, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    proc_opts = model_slots.send_processing_options(meta_a, MODEL, False, "main", overrides={})
    assert proc_opts["processing_preference"] == "ultrafast"
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
    target = {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model",
              "processing_preference": proc_opts["processing_preference"],
              "processing_preferences": ["standard", "ultrafast"]}
    with model_wait.operation_wait_scope(owner):
        payload = llm_claudexor._request(target, [{"role": "user", "content": "hi"}], None,
                                         {"model_role": "main", "model_account_override": None})
    assert payload["account"] == {"mode": "pin", "profileId": "account-b"}
    assert payload["options"].get("processingPreference") == "standard"

    # 2. Primary continuation retains probed A while Settings moved to B (with Ultrafast confirmed for B).
    meta_b = {"processing": {"source": "room", "tier": "ultrafast", "route": [MODEL, False, "account-b"]}}
    owner.tool_context = SimpleNamespace(task_metadata=meta_b, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False,
                                         primary_route={"role": "main", "model": MODEL, "use_local": False})
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    episode = SimpleNamespace(probe_binding=failure_classification.live_retry_binding((MODEL, False, "account-a")),
                              continuation_granted=True)
    call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), transport_continuation=episode,
                           active_model=MODEL, active_use_local=False, accumulated_usage={}, round_idx=1)
    with model_wait.operation_wait_scope(owner):
        send_opts = failure_classification.continuation_send_options(call, "main", None, ordinary=True)
        assert send_opts.get("model_account_override") is None and send_opts.get("continuation_retry") is not None
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        acct = (send_opts["model_account_override"] if send_opts.get("model_account_override") is not None
                else getattr(send_opts.get("continuation_retry"), "checked_account", None))
        tier = model_slots.send_processing_options(meta_b, MODEL, False, "main", overrides={}, account=acct)["processing_preference"]
        assert tier == "standard"


def test_r22_auth_changed_repair_updates_target_processing_preference(live_wait, monkeypatch):
    """R22-P1-3: When an initial request on A carried A's Ultrafast and auth_changed triggers reprepare after
    Settings moved to C, _retry_preparation carries processing_preference and chat_claudexor updates target so
    the repaired payload for C sends Standard, never A's Ultrafast."""
    from ouroboros import llm_claudexor, model_slots, route_choice

    _root, _gateway, _client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(model_slots.MODEL_PROCESSING_PREFERENCES_KEY, json.dumps({"main": "standard"}))
    meta_a = {"processing": {"source": "room", "tier": "ultrafast", "route": [MODEL, False, "account-a"]}}
    owner.tool_context = SimpleNamespace(task_metadata=meta_a, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)

    def reprepare_main(kw):
        assert kw.get("processing_preference") == "ultrafast"
        updated = {**kw, "model_account_override": "account-c"}
        updated.update(model_slots.moved_send_processing_options(
            meta_a, kw["processing_preference"], MODEL, False, "main", overrides={}, account="account-c"))
        return updated

    target = {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model",
              "processing_preference": "ultrafast", "processing_preferences": ["standard", "ultrafast"]}
    payload = {"messages": [{"role": "user", "content": "hi"}], "tools": None}
    err = llm_claudexor.ClaudexorModelNotDispatched(
        {"code": "auth_changed", "message": "rotated"},
        route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"})
    err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))

    with model_wait.operation_wait_scope(owner), owner.register_reprepare("main", reprepare_main, owner_model_wake=True):
        prepared = llm_claudexor._retry_preparation(target, payload, {"model_role": "main", "model_account_override": None}, err)
        assert prepared["processing_preference"] == "standard"
        next_target = llm_claudexor.prepare_processing_target({**target, "processing_preference": prepared["processing_preference"]})
        rebuilt = llm_claudexor._request(next_target, prepared["messages"], prepared.get("tools"), prepared)
    assert rebuilt["account"] == {"mode": "pin", "profileId": "account-c"}
    assert rebuilt["options"].get("processingPreference") == "standard"


def test_r22_deferred_compatible_account_move_before_bind_or_continuation_wakes_route_moved(live_wait, monkeypatch):
    """R22-P1-4: A deferred verified Main retry measured for A (excluding B) wakes ROUTE_MOVED_WAKE if Settings
    moves to compatible Codex C immediately before bind_send OR immediately before continuation_send_options,
    instead of sending C with A's prepared fit."""
    from ouroboros import failure_classification, llm_route_options, route_choice, window_learning

    _root, _gateway, _client, owner, _events, _decide = live_wait
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    verified_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True,
        ignored_slot=("main", MODEL, False, "account-b"))
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))

    with model_wait.operation_wait_scope(owner):
        # 1. Move to compatible C right before bind_send -> wakes ROUTE_MOVED_WAKE!
        call1 = SimpleNamespace(model_role="main", active_model=MODEL, active_use_local=False,
                                tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=verified_a,
                                accumulated_usage={}, round_idx=1, defer_resource_wait=False)
        with pytest.raises(model_wait.ModelWaitInterrupted) as w1:
            window_learning.bind_send(call1, None)
        assert w1.value.control_reason == route_choice.ROUTE_MOVED_WAKE

        # 2. Move to compatible C right before continuation_send_options -> wakes ROUTE_MOVED_WAKE!
        call2 = SimpleNamespace(model_role="main", active_model=MODEL, active_use_local=False,
                                tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=verified_a,
                                accumulated_usage={}, round_idx=1, defer_resource_wait=False)
        with pytest.raises(model_wait.ModelWaitInterrupted) as w2:
            failure_classification.continuation_send_options(call2, "main", verified_a, ordinary=False)
        assert w2.value.control_reason == route_choice.ROUTE_MOVED_WAKE


def test_r22_incompatible_intermediate_pin_cannot_bypass_active_retry_after(live_wait, monkeypatch):
    """R22-P1-5: On explicit Codex Main with an active Retry-After hold on C, an incompatible Gemini pin during
    acting_account/replacement_account returns an unresolved_hold guard: staying incompatible raises
    ConnectionUnavailable, and moving to C before projection/wire wakes ROUTE_MOVED_WAKE instead of bypassing C's hold."""
    import time
    from ouroboros import failure_classification, llm_attempt, llm_route_options, llm_substitution, route_choice

    _root, _gateway, _client, owner, _events, _decide = live_wait
    target = {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    usage = {"execution_id": "exec-hold", "llm_call_refs": [{
        "round_id": "exec-hold:round:1", "model": MODEL, "use_local": False,
        "requested_profile": "account-c", "retry_after_until_ts": time.time() + 300.0, "failure_code": "rate_limit",
    }]}
    call = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=None,
                           active_model=MODEL, active_use_local=False, accumulated_usage=usage, round_idx=1)

    with model_wait.operation_wait_scope(owner):
        # Incompatible Gemini credentials during acting_account -> returns unresolved_hold guard!
        monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=gemini-3")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-only"}))
        guarded = failure_classification.acting_account(call, MODEL, False, "main", None)
        assert getattr(guarded, "unresolved_hold", False) is True
        # Staying incompatible refuses with ConnectionUnavailable.
        with pytest.raises(llm_attempt.ConnectionUnavailable):
            llm_route_options.route_projection_pin(owner, "main", MODEL, False, guarded, round_wake=True)
        with pytest.raises(llm_attempt.ConnectionUnavailable):
            llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": guarded})
        # Moving to held Codex C before projection or wire MUST wake ROUTE_MOVED_WAKE!
        monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_proj:
            llm_route_options.route_projection_pin(owner, "main", MODEL, False, guarded, round_wake=True)
        assert w_proj.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_wire:
            llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": guarded})
        assert w_wire.value.control_reason == route_choice.ROUTE_MOVED_WAKE


def test_r22_light_helper_under_explicit_light_acting_round_still_rebinds_to_local(live_wait, monkeypatch):
    """R22-P1-6: A separate Settings-following Light helper (Codex A) sharing a waiter whose tool_context is an
    explicit Light acting round on a different model keeps its call-local Settings provenance and rebinds to Local
    on wire-time move after manual Retry, instead of sending remote Codex Auto."""
    from ouroboros import config, llm_substitution, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, decide = live_wait
    owner.auto_continue["light"] = False
    # Parent acting round is an explicit Light round using a DIFFERENT model (Gemini), while Settings's Light slot is Codex A!
    owner.tool_context = SimpleNamespace(
        task_metadata={"model_role": "light"}, route_choice=route_choice.explicit("switch_model"),
        active_model="claudexor::gemini=gemini-3", active_use_local=False)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-a"}))
    monkeypatch.setattr(model_wait.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)

    orig_publish = owner._publish
    retried = [False]

    def publish_retry(row, **kw):
        res = orig_publish(row, **kw)
        if not kw.get("resolution") and not retried[0]:
            retried[0] = True
            resp = decide({"decision_id": f"model_wait:{owner.task_id}:{row['wait_id']}",
                           "request_id": "req-r22-light-helper", "action": "retry", "revision": row["revision"]})
            assert resp.status_code == 202
        return res

    monkeypatch.setattr(owner, "_publish", publish_retry)
    sent, moved = [], [False]

    @model_wait.model_waitable()
    def send(self, *, model, use_local=False, model_role="light", model_account_override=None,
             model_poll_control=None, wait_for_resources=True):
        if len(sent) == 1 and not use_local and not moved[0]:
            moved[0] = True
            monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "local/llama-3")
            monkeypatch.setenv("USE_LOCAL_LIGHT", "true")
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
        if not use_local:
            wire, _ = llm_substitution.send_account(
                {"source": "codex", "usage_model": model, "resolved_model": "exact-model"},
                [], {"model_role": model_role, "model_account_override": model_account_override})
        else:
            wire = {"mode": "local"}
        sent.append((model, use_local, wire))
        if len(sent) == 1:
            err = ClaudexorModelError(
                {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
                route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": "account-a"})
            err.status_code, err.provider_response_received, err.requested_profile = 429, True, "account-a"
            err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
            raise err
        return {"content": "ok"}, {}

    with model_wait.operation_wait_scope(owner):
        msg, _usage = send(client, model=MODEL, use_local=False, model_role="light")
    assert msg["content"] == "ok"
    assert sent == [
        (MODEL, False, {"mode": "pin", "profileId": "account-a"}),
        ("local/llama-3", True, {"mode": "local"}),
    ]


def test_r23_light_implicit_rebind_to_local_preserves_excluded_unconfirmed_switch(live_wait, monkeypatch):
    """R23-P1-1: Implicit helper rebinds (including locality/model changes to Local) keep ignored_slot so returning
    Settings to an excluded unconfirmed switch (Gemini B) before projection or wire never restores B."""
    from ouroboros import llm_route_options, llm_substitution, model_slots

    _root, _gateway, _client, owner, _events, _decide = live_wait
    gemini = "claudexor::gemini=gemini-3"
    excluded_b = ("light", gemini, False, "account-b")
    verified_a = llm_route_options.settings_pin(
        "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True, ignored_slot=excluded_b)
    kwargs = {"model": MODEL, "use_local": False, "model_role": "light", "model_account_override": verified_a}

    with model_wait.operation_wait_scope(owner):
        # 1. Independent move to Local during reprepare preserves ignored_slot across apply_wait_rebind.
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "local/llama-3")
        monkeypatch.setenv("USE_LOCAL_LIGHT", "true")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
        rebound = llm_route_options.refresh_retry_kwargs(owner, "light", kwargs)
        assert (rebound["model"], rebound["use_local"]) == ("local/llama-3", True)
        assert getattr(rebound["model_account_override"], "ignored_slot", ()) == excluded_b

        # Returning Settings to excluded Gemini B before projection MUST NOT rebind to B!
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", gemini)
        monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
        pin, origin = llm_route_options.route_projection_pin(
            owner, "light", rebound["model"], rebound["use_local"], rebound["model_account_override"], round_wake=False)
        assert pin == "" and origin == ("local/llama-3", True, "")

        # Moving Settings to non-excluded Gemini D DOES rebind to D, still carrying ignored_slot=B!
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-d"}))
        with pytest.raises(model_wait.ModelWaitInterrupted) as moved:
            llm_route_options.route_projection_pin(
                owner, "light", rebound["model"], rebound["use_local"], rebound["model_account_override"], round_wake=False)
        assert moved.value.helper_rebind == (gemini, False, "account-d")
        rebound_d = model_slots.apply_wait_rebind(rebound, moved.value.helper_rebind)
        assert getattr(rebound_d["model_account_override"], "ignored_slot", ()) == excluded_b

        # Flipping back to excluded Gemini B before wire still rejects B and sends D.
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-b"}))
        wire, _ = llm_substitution.send_account(
            {"source": "gemini", "usage_model": gemini, "resolved_model": "gemini-3"},
            [], {"model_role": "light", "model_account_override": rebound_d["model_account_override"]})
        assert wire == {"mode": "pin", "profileId": "account-d"}

        # 2. manual_retry_kwargs moving to Local also preserves ignored_slot even when kwargs had no pin yet.
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "local/llama-3")
        monkeypatch.setenv("USE_LOCAL_LIGHT", "true")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
        manual = llm_route_options.manual_retry_kwargs(
            owner, "light", "light", True, {"model": MODEL, "use_local": False, "model_role": "light", "model_account_override": None},
            "account-a", excluded_b, {}, slot_followed=True)
        assert (manual["model"], manual["use_local"]) == ("local/llama-3", True)
        assert getattr(manual["model_account_override"], "ignored_slot", ()) == excluded_b

        # 3. Control: an explicit wait-card Switch clears ignored_slot as intended.
        switched = model_slots.apply_wait_rebind(rebound, (gemini, False, "account-b"), explicit=True)
        assert switched["model_account_override"] == "account-b"
        assert getattr(switched["model_account_override"], "ignored_slot", ()) == ()


def test_r23_stale_verified_retry_with_incompatible_pin_still_enforces_retry_after(live_wait, monkeypatch):
    """R23-P1-2: When replacement_account sees stale_verified + ignored_slot alongside an incompatible pin and an
    active Retry-After hold, returning to held C wakes ROUTE_MOVED_WAKE instead of dispatching held C, while an unheld
    source pin A still protects against returning to excluded B."""
    import time
    from ouroboros import failure_classification, llm_attempt, llm_route_options, llm_substitution, route_choice

    _root, _gateway, _client, owner, _events, _decide = live_wait
    target = {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"}
    owner.tool_context = SimpleNamespace(task_metadata={}, route_choice=route_choice.explicit("switch_model"),
                                         active_model=MODEL, active_use_local=False)
    usage = {"execution_id": "exec-r23-hold", "llm_call_refs": [{
        "round_id": "exec-r23-hold:round:1", "model": MODEL, "use_local": False,
        "requested_profile": "account-c", "retry_after_until_ts": time.time() + 300.0, "failure_code": "rate_limit",
    }]}
    excluded_b = ("main", MODEL, False, "account-b")

    with model_wait.operation_wait_scope(owner):
        # Subcase A: Manual Retry selected held C while excluding B; Settings holds incompatible Gemini during reprepare.
        source_c = llm_route_options.settings_pin(
            "account-c", (MODEL, False, "account-c"), verified_retry=True, restore_none=True, ignored_slot=excluded_b)
        call_c = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=source_c,
                                 active_model=MODEL, active_use_local=False, accumulated_usage=usage, round_idx=1)
        monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=gemini-3")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-only"}))
        guarded_c = failure_classification.replacement_account(call_c, "main", source_c, (MODEL, False))
        assert getattr(guarded_c, "unresolved_hold", False) is True
        assert getattr(guarded_c, "verified_retry", False) is False

        # Staying incompatible refuses with ConnectionUnavailable.
        with pytest.raises(llm_attempt.ConnectionUnavailable):
            llm_route_options.route_projection_pin(owner, "main", MODEL, False, guarded_c, round_wake=True)
        with pytest.raises(llm_attempt.ConnectionUnavailable):
            llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": guarded_c})

        # Returning Settings to held C MUST wake ROUTE_MOVED_WAKE (never dispatch C with ~299s remaining)!
        monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_proj:
            llm_route_options.route_projection_pin(owner, "main", MODEL, False, guarded_c, round_wake=True)
        assert w_proj.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_wire:
            llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": guarded_c})
        assert w_wire.value.control_reason == route_choice.ROUTE_MOVED_WAKE

        # Returning Settings to excluded B while C is held also wakes instead of sending either B or held C.
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_b:
            llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": guarded_c})
        assert w_b.value.control_reason == route_choice.ROUTE_MOVED_WAKE

        # Subcase B: Source pin A is UNHELD while C is held; incompatible Gemini during reprepare keeps BOTH protections!
        source_a = llm_route_options.settings_pin(
            "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True, ignored_slot=excluded_b)
        call_a = SimpleNamespace(tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=source_a,
                                 active_model=MODEL, active_use_local=False, accumulated_usage=usage, round_idx=1)
        monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=gemini-3")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-only"}))
        guarded_a = failure_classification.replacement_account(call_a, "main", source_a, (MODEL, False))
        assert getattr(guarded_a, "unresolved_hold", False) is True
        assert getattr(guarded_a, "verified_retry", False) is True

        # Returning to excluded B sends unheld A (keeps B excluded!).
        monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        pin_b, _ = llm_route_options.route_projection_pin(owner, "main", MODEL, False, guarded_a, round_wake=True)
        assert str(pin_b) == "account-a" and getattr(pin_b, "unresolved_hold", False) is True
        wire_b, _ = llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": pin_b})
        assert wire_b == {"mode": "pin", "profileId": "account-a"}

        # Moving to held C before wire STILL wakes ROUTE_MOVED_WAKE!
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_ac:
            llm_substitution.send_account(target, [], {"model_role": "main", "model_account_override": pin_b})
        assert w_ac.value.control_reason == route_choice.ROUTE_MOVED_WAKE


def test_r23_deferred_supervisor_inherited_account_change_wakes_and_refits(live_wait, monkeypatch):
    """R23-P1-3: A deferred supervisor inheriting Main's account (measured for A) wakes ROUTE_MOVED_WAKE in bind_send
    when Main's account moves to C or Auto instead of overwriting checked_account and sending C with A's fit, and honors
    verified_retry when Main still holds an excluded switch."""
    from ouroboros import failure_classification, llm_route_options, route_choice, window_learning

    _root, _gateway, _client, owner, _events, _decide = live_wait
    sup_meta = {
        "delegation_role": "subagent",
        "configured_subagent": {"selected_subagent_id": "nanny", "route": {"kind": "agent_session"}},
        "parent_cognitive_route": {
            "schema": 2, "model": MODEL, "effort": "medium", "use_local_model": False, "source_role": "main",
            "follows_role": "main", "chosen_by": "inherited", "credential_profile_id": "", "processing_preference": "",
        },
    }
    owner.tool_context = SimpleNamespace(
        task_metadata=sup_meta, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False)
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")

    with model_wait.operation_wait_scope(owner):
        # 1. Deferred supervisor measured for A; Settings moves Main to C -> bind_send MUST wake ROUTE_MOVED_WAKE!
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
        call_c = SimpleNamespace(model_role="subagent:nanny", active_model=MODEL, active_use_local=False,
                                 tools=SimpleNamespace(_ctx=owner.tool_context), checked_account="account-a",
                                 accumulated_usage={}, round_idx=1, defer_resource_wait=False)
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_c:
            window_learning.bind_send(call_c, None)
        assert w_c.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        assert call_c.checked_account is None

        # 2. Moving Main from A to Auto "" also wakes ROUTE_MOVED_WAKE!
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
        call_auto = SimpleNamespace(model_role="subagent:nanny", active_model=MODEL, active_use_local=False,
                                    tools=SimpleNamespace(_ctx=owner.tool_context), checked_account="account-a",
                                    accumulated_usage={}, round_idx=1, defer_resource_wait=False)
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_auto:
            window_learning.bind_send(call_auto, None)
        assert w_auto.value.control_reason == route_choice.ROUTE_MOVED_WAKE

        # 3. Unchanged A proceeds cleanly.
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
        call_ok = SimpleNamespace(model_role="subagent:nanny", active_model=MODEL, active_use_local=False,
                                  tools=SimpleNamespace(_ctx=owner.tool_context), checked_account="account-a",
                                  accumulated_usage={}, round_idx=1, defer_resource_wait=False)
        assert window_learning.bind_send(call_ok, None) == ("subagent:nanny", "account-a")

        # 4. Verified retry on inheriting supervisor honors A even while Main holds excluded Gemini B!
        excluded_b = ("main", "claudexor::gemini=gemini-3", False, "account-b")
        verified_a = llm_route_options.settings_pin(
            "account-a", (MODEL, False, "account-a"), verified_retry=True, restore_none=True, ignored_slot=excluded_b)
        monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=gemini-3")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))
        rec = failure_classification.RecoveryRoutes({}, 1)
        checked = llm_route_options.deferred_retry_account(
            {"model_role": "subagent:nanny", "task_metadata": sup_meta}, None, owner,
            {"model": MODEL, "use_local": False, "model_account_override": verified_a},
            owner.tool_context, None, MODEL, False, "subagent:nanny", rec)
        assert str(checked) == "account-a" and getattr(checked, "verified_retry", False) is True
        call_v = SimpleNamespace(model_role="subagent:nanny", active_model=MODEL, active_use_local=False,
                                 tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=checked,
                                 accumulated_usage={}, round_idx=1, defer_resource_wait=False)
        assert window_learning.bind_send(call_v, None) == ("subagent:nanny", checked)


def test_r23_primary_continuation_enforces_active_retry_after_hold(live_wait, monkeypatch):
    """R23-P1-4: Primary continuation enforces active Retry-After holds on the exact probed account before authorizing
    PrimaryContinuationRetry and inside attempt_account(), rather than bypassing acting_account."""
    import time
    from ouroboros import failure_classification, loop_transport, route_choice

    _root, _gateway, _client, owner, _events, _decide = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    owner.tool_context = SimpleNamespace(
        task_metadata={}, route_choice=route_choice.explicit("switch_model"),
        active_model=MODEL, active_use_local=False,
        primary_route={"role": "main", "model": MODEL, "use_local": False})
    probed = failure_classification.live_retry_binding((MODEL, False, "account-c"))
    usage = {"execution_id": "exec-r23-cont", "llm_call_refs": [{
        "round_id": "exec-r23-cont:round:1", "model": MODEL, "use_local": False,
        "requested_profile": "account-c", "retry_after_until_ts": time.time() + 300.0, "failure_code": "rate_limit",
    }]}

    with model_wait.operation_wait_scope(owner):
        # 1. continuation_send_options rejects held C and revokes continuation_granted!
        ep = loop_transport.TransportWaitEpisode(
            wait_cause="provider_outcome_unknown", started_monotonic=time.monotonic(),
            continuation_granted=True, probe_binding=probed)
        call = SimpleNamespace(
            tools=SimpleNamespace(_ctx=owner.tool_context), active_model=MODEL, active_use_local=False,
            accumulated_usage=usage, round_idx=1, transport_continuation=ep, checked_account=None)
        with pytest.raises(model_wait.ModelWaitInterrupted) as w1:
            failure_classification.continuation_send_options(call, "main", None, ordinary=True)
        assert w1.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        assert ep.continuation_granted is False

        # 2. PrimaryContinuationRetry.attempt_account also enforces a newly stamped Retry-After hold on C!
        usage_fresh = {"execution_id": "exec-r23-cont2", "llm_call_refs": []}
        ep2 = loop_transport.TransportWaitEpisode(
            wait_cause="provider_outcome_unknown", started_monotonic=time.monotonic(),
            continuation_granted=True, probe_binding=probed)
        call2 = SimpleNamespace(
            tools=SimpleNamespace(_ctx=owner.tool_context), active_model=MODEL, active_use_local=False,
            accumulated_usage=usage_fresh, round_idx=1, transport_continuation=ep2, checked_account=None)
        opts = failure_classification.continuation_send_options(call2, "main", None, ordinary=True)
        retry = opts["continuation_retry"]
        usage_fresh["llm_call_refs"].append({
            "round_id": "exec-r23-cont2:round:1", "model": MODEL, "use_local": False,
            "requested_profile": "account-c", "retry_after_until_ts": time.time() + 300.0, "failure_code": "rate_limit",
        })
        with pytest.raises(model_wait.ModelWaitInterrupted) as w2:
            retry.attempt_account(MODEL, False, "main", None)
        assert w2.value.control_reason == route_choice.ROUTE_MOVED_WAKE
        assert ep2.continuation_granted is False
        assert getattr(w2.value, "released_continuation_episode", None) is None

        # 3. Positive control: a hold on a DIFFERENT account (account-a) does NOT block probed account-c!
        usage_other = {"execution_id": "exec-r23-cont3", "llm_call_refs": [{
            "round_id": "exec-r23-cont3:round:1", "model": MODEL, "use_local": False,
            "requested_profile": "account-a", "retry_after_until_ts": time.time() + 300.0, "failure_code": "rate_limit",
        }]}
        ep3 = loop_transport.TransportWaitEpisode(
            wait_cause="provider_outcome_unknown", started_monotonic=time.monotonic(),
            continuation_granted=True, probe_binding=probed)
        call3 = SimpleNamespace(
            tools=SimpleNamespace(_ctx=owner.tool_context), active_model=MODEL, active_use_local=False,
            accumulated_usage=usage_other, round_idx=1, transport_continuation=ep3, checked_account=None)
        opts3 = failure_classification.continuation_send_options(call3, "main", None, ordinary=True)
        assert str(opts3["continuation_retry"].attempt_account(MODEL, False, "main", None)) == "account-c"


def test_r24_helper_default_engine_spelling_does_not_loop_rebind(live_wait, monkeypatch):
    """R24-P1-1 & R25-P1-1: Supported spellings (`claudexor@default::codex=exact-model`, `claudexor::codex= exact-model`)
    resolve canonically to `claudexor::codex=exact-model`; send_account_pin and route_projection_pin compare normalized
    route identities so helper calls complete on the first attempt instead of looping helper_rebind (pinned and Auto)."""
    from ouroboros import llm_claudexor

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")

    for spelling in ("claudexor@default::codex=exact-model", "claudexor::codex= exact-model"):
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", spelling)
        for pin, expected in (("account-a", {"mode": "pin", "profileId": "account-a"}), ("", {"mode": "auto"})):
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": pin} if pin else {}))
            seen = []

            def fake_chat_claudexor(target, messages, tools, **parameters):
                req = llm_claudexor._request(target, messages, tools, parameters)
                seen.append((target["usage_model"], req["account"]))
                return {"role": "assistant", "content": "ok"}, {"prompt_tokens": 1, "completion_tokens": 1}

            monkeypatch.setattr(llm_claudexor, "chat_claudexor", fake_chat_claudexor)
            with model_wait.operation_wait_scope(owner):
                msg, _usage = client.chat([{"role": "user", "content": "hi"}], model=spelling, model_role="light")
            assert msg["content"] == "ok"
            assert seen == [(MODEL, expected)]


def test_r25_equivalent_route_spelling_does_not_bypass_auto_continue_off(live_wait, monkeypatch):
    """R25-P1-2: When Settings uses an equivalent spelling (`claudexor@default::codex=exact-model` or whitespace around `=`)
    and Auto-continue is Off, a quota wait on canonical `claudexor::codex=exact-model` stays waiting instead of resolving
    as `route_moved` and issuing a second request to the identical canonical destination and account (pinned and Auto)."""
    from ouroboros import config, llm_claudexor, route_choice
    from ouroboros.llm_claudexor import ClaudexorModelError

    _root, _gateway, client, owner, _events, _decide = live_wait
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.0)
    monkeypatch.setattr(config, "NETWORK_WAIT_BACKOFF_START_SEC", 0)
    monkeypatch.setattr(model_wait.time, "sleep", lambda _s: None)

    for settings_spelling in ("claudexor@default::codex=exact-model", "claudexor::codex= exact-model"):
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", settings_spelling)
        for pin in ("account-a", ""):
            owner.auto_continue["light"] = False
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": pin} if pin else {}))
            calls, polls = [], [0]

            def stop_after_three_polls():
                polls[0] += 1
                return "task_cancelled" if polls[0] >= 4 else None

            def fake_chat_claudexor(target, messages, tools, **parameters):
                req = llm_claudexor._request(target, messages, tools, parameters)
                calls.append((target["usage_model"], req["account"]))
                err = ClaudexorModelError(
                    {"code": "subscription_window_exhausted", "message": "quota", "context": {"resetsAt": "2026-12-26T15:00:00Z"}},
                    route={"source": "codex", "requestedModel": "exact-model", "credentialProfileId": pin})
                err.status_code, err.provider_response_received, err.requested_profile = 429, True, pin
                err.physical_attempt_capture = SimpleNamespace(state="released", model=MODEL)
                raise err

            monkeypatch.setattr(llm_claudexor, "chat_claudexor", fake_chat_claudexor)
            with model_wait.operation_wait_scope(owner):
                with pytest.raises(model_wait.ModelWaitInterrupted) as interrupted:
                    client.chat([{"role": "user", "content": "hi"}], model=MODEL, model_role="light",
                                model_poll_control=stop_after_three_polls)
            # Must stay waiting until cancelled — NEVER wake route_moved or send a second request!
            assert interrupted.value.control_reason == "task_cancelled"
            assert interrupted.value.control_reason != route_choice.ROUTE_MOVED_WAKE
            assert len(calls) == 1


def test_r24_deferred_inherited_supervisor_stale_auto_wakes_when_main_becomes_pinned(live_wait, monkeypatch):
    """R24-P1-2: A deferred inherited supervisor carrying verified Codex Auto (`""`, excluding Gemini B) wakes
    ROUTE_MOVED_WAKE in continuation_send_options/replacement_account if Main moves to Codex C right before
    continuation_send_options, instead of resolving `subagent:nanny` directly and sending Auto."""
    from ouroboros import failure_classification, llm_attempt, llm_route_options, llm_substitution, route_choice, window_learning

    _root, _gateway, _client, owner, _events, _decide = live_wait
    sup_meta = {
        "delegation_role": "subagent",
        "configured_subagent": {"selected_subagent_id": "nanny", "route": {"kind": "agent_session"}},
        "parent_cognitive_route": {
            "schema": 2, "model": MODEL, "effort": "medium", "use_local_model": False, "source_role": "main",
            "follows_role": "main", "chosen_by": "inherited", "credential_profile_id": "", "processing_preference": "",
        },
    }
    owner.tool_context = SimpleNamespace(
        task_metadata=sup_meta, route_choice=route_choice.following("main"),
        active_model=MODEL, active_use_local=False)
    excluded_b = ("main", "claudexor::gemini=gemini-3", False, "account-b")
    verified_auto = llm_route_options.settings_pin(
        "", (MODEL, False, ""), verified_retry=True, restore_none=True, ignored_slot=excluded_b)
    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=gemini-3")
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-b"}))

    with model_wait.operation_wait_scope(owner):
        rec = failure_classification.RecoveryRoutes({}, 1)
        checked = llm_route_options.deferred_retry_account(
            {"model_role": "subagent:nanny", "task_metadata": sup_meta}, None, owner,
            {"model": MODEL, "use_local": False, "model_account_override": verified_auto},
            owner.tool_context, None, MODEL, False, "subagent:nanny", rec)
        assert str(checked) == "" and getattr(checked, "verified_retry", False) is True
        call = SimpleNamespace(model_role="subagent:nanny", active_model=MODEL, active_use_local=False,
                               tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=checked,
                               accumulated_usage={}, round_idx=1, defer_resource_wait=False)
        role, bound = window_learning.bind_send(call, None)
        assert (role, bound) == ("subagent:nanny", checked)

        # 1. Move Main to Codex C right before continuation_send_options -> MUST wake ROUTE_MOVED_WAKE (never Auto)!
        monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
        with pytest.raises(model_wait.ModelWaitInterrupted) as w_c:
            failure_classification.continuation_send_options(call, role, bound, ordinary=False)
        assert w_c.value.control_reason == route_choice.ROUTE_MOVED_WAKE

        # 2. Move Main to Codex Auto (same as verified_auto) -> proceeds with Auto cleanly!
        call_auto = SimpleNamespace(model_role="subagent:nanny", active_model=MODEL, active_use_local=False,
                                    tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=checked,
                                    accumulated_usage={}, round_idx=1, defer_resource_wait=False)
        monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({}))
        opts_auto = failure_classification.continuation_send_options(call_auto, role, bound, ordinary=False)
        wire_auto, _ = llm_substitution.send_account(
            {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"},
            [], {"model_role": role, "model_account_override": opts_auto["model_account_override"]})
        assert wire_auto == {"mode": "auto"}

        # 3. Incompatible Gemini pin on Main (non-following explicit context) -> refuses ConnectionUnavailable!
        owner.tool_context = SimpleNamespace(
            task_metadata=sup_meta, route_choice=route_choice.explicit("switch_model"),
            active_model=MODEL, active_use_local=False)
        call_inc = SimpleNamespace(model_role="subagent:nanny", active_model=MODEL, active_use_local=False,
                                   tools=SimpleNamespace(_ctx=owner.tool_context), checked_account=checked,
                                   accumulated_usage={}, round_idx=1, defer_resource_wait=False)
        monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::gemini=gemini-3")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "gemini-only"}))
        opts_inc = failure_classification.continuation_send_options(call_inc, role, bound, ordinary=False)
        with pytest.raises(llm_attempt.ConnectionUnavailable):
            llm_substitution.send_account(
                {"source": "codex", "usage_model": MODEL, "resolved_model": "exact-model"},
                [], {"model_role": role, "model_account_override": opts_inc["model_account_override"]})
