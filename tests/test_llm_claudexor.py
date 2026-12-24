"""Subscription model calls retain ordinary LLM, physical ledger and result custody."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from copy import deepcopy
import hashlib
import json
import threading
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import llm_claudexor as transport
from ouroboros import usage_accounting as ua
from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable
from ouroboros.llm import LLMClient
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.transport_custody import is_pre_dispatch_transport_failure
from tests._native_model_testing import MODEL, REF, ROUTE, Gateway as Gateway, result, setup as setup
from tests._usage_store_testing import ledger_rows


@pytest.mark.parametrize("unknown", [False, True])
def test_display_diagnostics_preserve_exception_and_private_problem(unknown):
    problem = {"code": "invalid_request", "message": "Codex model request was refused (HTTP 400).",
               "retryable": True, "context": {"httpStatus": 400, "resetsAt": "2099-01-01T00:00:00Z",
                   "vendorCode": "string_above_max_length", "parameter": "instructions",
                   "providerMessage": "private provider body", "requestId": "private-request"}}
    original = deepcopy(problem)
    error = transport.ClaudexorModelError(problem, model_role="main", operation_id="op-1", route=ROUTE, unknown=unknown)
    code = "model_outcome_unknown" if unknown else "invalid_request"
    generic = f"{code}: {problem['message']}"
    assert error.args == (generic,) and str(error) == generic
    assert repr(error) == f"ClaudexorModelError({generic!r})"
    assert error.code == code and error.body == ({"code": code} if unknown else original)
    assert error.status_code == (0 if unknown else 400) and error.retryable is (not unknown)
    assert error.reset_at == original["context"]["resetsAt"]
    assert error.model_role == "main" and error.operation_id == "op-1" and error.route == ROUTE
    display = error.display_message
    assert ("provider_error_type=string_above_max_length, parameter=instructions" in display[:220]) is (not unknown)
    assert "private provider body" not in display and "private-request" not in display
    if unknown:
        assert display == generic
    problem["context"]["parameter"] = "changed after construction"
    assert error.problem == original and error.display_message == display


@pytest.mark.parametrize("context", [{}, {"vendorCode": None, "parameter": 42},
                                     {"vendorCode": "  ", "parameter": ["private provider data"]}])
def test_display_ignores_absent_or_nontext_details(context):
    error = transport.ClaudexorModelError({"code": "invalid_request", "message": "Controlled refusal", "context": context})
    assert error.display_message == str(error)


def test_display_redacts_typed_details_without_mutating_custody():
    token = "sk-" + "secretfixture" * 4
    context = {"vendorCode": token, "parameter": "https://user:private-password@example.test/input"}
    error = transport.ClaudexorModelError({"code": "invalid_request", "message": "Controlled refusal", "context": context})
    assert token not in error.display_message and "private-password" not in error.display_message
    assert "REDACTED" in error.display_message and error.problem["context"] == context


@pytest.mark.parametrize("code,status,unknown,kind,retry,wait,vendor", [
    ("provider_failed", 400, False, "context_overflow", False, "", "context_length_exceeded"),
    ("invalid_request", 400, False, "context_overflow", False, "", " context_length_exceeded "),
    # One input string over its length (OpenAI's 10 MiB text, 07.11.2026): a smaller input cures it, as the window.
    ("invalid_request", 400, False, "context_overflow", False, "", "string_above_max_length"),
    ("invalid_request", 400, False, "bad_request", False, "", "invalid_value"),
])
def test_vendor_facts_reach_shared_readers_without_changing_wrapper_custody(code, status, unknown, kind, retry, wait, vendor):
    from ouroboros.llm_attempt import is_size_refusal
    from ouroboros.loop_llm_call import classify_llm_exception
    from ouroboros.model_wait import model_wait_reason

    problem = {"code": code, "message": "Controlled model refusal", "retryable": True,
        "context": {"httpStatus": status, "vendorCode": vendor, "parameter": "input"}}
    error = transport.ClaudexorModelError(problem, unknown=unknown, operation_id="op-1", route=ROUTE)
    classified = classify_llm_exception(error)
    assert error.display_message and classify_llm_exception(error) == classified
    assert classified.kind == kind and classified.retry_same_request is retry
    assert model_wait_reason(error) == wait
    assert is_size_refusal(error) is (kind == "context_overflow")
    # The request that continues reads the engine's typed fields as fields: no sentence is invented for it.
    from ouroboros.loop_transport import stamp_owner_provider_message
    from ouroboros.primary_route_observation import failed_attempt_facts

    usage = {"_last_llm_failure": {"model": "claudexor::codex=exact-model", "failure_code": classified.kind,
                                   "status_code": status, "ts": "2026-11-15T18:20:21+00:00"}}
    stamp_owner_provider_message(usage, error, classified)
    told = failed_attempt_facts(usage, "claudexor::codex=exact-model", False)
    assert f': its typed error code was "{vendor.strip()}"; its parameter was "input".' in told
    assert " said " not in told and "Controlled model refusal" not in told and failed_attempt_facts(usage, "other/model", False) == ""
    wrapper = "model_outcome_unknown" if unknown else code
    assert error.code == wrapper and error.problem == problem
    assert error.body == ({"code": wrapper} if unknown else problem)
    assert error.operation_id == "op-1" and error.route == ROUTE
    facts = ua._provider_exception_facts(error)
    assert facts[1] == wrapper
    expected_type = vendor.strip() if not unknown and code in {"provider_failed", "invalid_request"} and isinstance(vendor, str) else ""
    assert facts[2] == (expected_type or "ClaudexorModelError")
    typed = transport.ClaudexorModelError({"code": "context_length_exceeded", "message": "Controlled refusal"})
    assert classify_llm_exception(typed).kind == "context_overflow"


def ledger(root):
    return ledger_rows(root)


def test_the_fixture_owns_its_data_root_for_every_reader(setup):
    """Both spellings of the data root are this test's tree: the environment's, and ``config.DATA_DIR``, which
    conftest binds once per worker and a request's runtime section reads (razzant/ouroboros#3394)."""
    import os

    root, _gateway, _client = setup
    assert str(transport.config.DATA_DIR) == str(root) == os.environ["OUROBOROS_DATA_DIR"]


def retained(root, suffix="response", *, raw=False):
    files = list((root / "observability" / "calls" / "task-one").glob(f"*_model_{suffix}.json"))
    assert files
    manifest = json.loads(files[-1].read_text())
    assert manifest["full_payload_redacted"] is False
    # The response and the request view are call bodies in the task's private call container: the verified
    # reader finds them there (a request view's skeleton is spliced with its parts).
    from ouroboros.observability import read_blob_ref

    payload = read_blob_ref(root, manifest["full_payload_ref"])
    if suffix != "response":
        return payload
    return payload["result_json_utf8"].encode("utf-8") if raw else json.loads(payload["result_json_utf8"])


def test_sync_preserves_system_images_tool_cycle_and_native_custody(setup, monkeypatch):
    root, gateway, client = setup
    initial = [{"role": "system", "content": "Own SYSTEM\r\nBIBLE 🐍"}, {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]}]
    tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
    choice = {"type": "function", "function": {"name": "read"}}
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    original = deepcopy(initial)
    answer, usage = client.chat(initial, MODEL, tools, tool_choice=choice, model_role="main", max_tokens=65432)
    assert initial == original
    payload = gateway.uploads[0][0]
    assert payload["messages"] == original and payload["tools"] == tools and payload["toolChoice"] == choice
    assert payload["account"] == {"mode": "pin", "profileId": "account-a"}
    assert "maxOutputTokens" not in payload["options"]
    assert answer == result()["message"]
    assert usage["claudexor"]["output_reserve_tokens"] == 65432 and usage["claudexor"]["output_cap_applied"] is False
    assert usage["cached_tokens"] == 12 and usage["prompt_tokens"] == 20
    assert usage["cost"] is None and usage["cost_final"] is False
    assert usage["claudexor"]["cost_evidence"]["valuationUsd"] == 12.5
    assert retained(root) == result()
    assert retained(root, "request") == payload
    followup = initial + [answer, {"role": "tool", "tool_call_id": "a", "content": "first"},
                          {"role": "tool", "tool_call_id": "b", "content": "second"}]
    gateway.results.append(result())
    gateway.dispatch.append("response_received")
    client.chat(followup, MODEL, tools)
    assert gateway.uploads[-1][0]["messages"] == followup
    assert gateway.uploads[-1][0]["account"] == {"mode": "auto", "preferredProfileId": "account-a"}
    assert [row["state"] for row in ledger(root)] == ["settled"] * 2
    assert len(usage["ledger_attempt_ids"]) == 1


def test_two_registration_orders_send_one_wire_and_the_named_call_reaches_its_own_handler(setup, monkeypatch):
    """#3898: the sender uploads the registry's very schemas in name order, every nested field whole, as copies made
    before serialization (the real ``_request`` observed: no nested object of the passed list is shared), with the
    named ``tool_choice`` as passed, and leaves the caller's list and objects as they were; the call the model names,
    decoded from the answer, is dispatched by the real registry to its own handler, whatever the registration order."""
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolEntry, ToolRegistry

    root, gateway, client = setup
    write_task_result(root, "task-one", "running", root_task_id="task-one")
    ran = []
    entries = {name: ToolEntry(name, {"name": name, "description": f"Fixture {name}.", "parameters": {
        "type": "object", "properties": {"path": {"type": "string", "enum": ["a", "b"]}, "depth": {"type": "integer"}},
        "required": ["path"], "additionalProperties": False}},
        lambda ctx, path, depth=0, name=name: ran.append((name, path, depth)) or f"{name} read {path} at {depth}",
        safety_policy="skip") for name in ("zeta_read", "alpha_count", "mid_echo")}
    call = {"id": "call-1", "type": "function",
            "function": {"name": "zeta_read", "arguments": '{"path": "b", "depth": 2}'}}
    gateway.results = [{**result(), "message": {**result()["message"], "tool_calls": [call]}}] * 2
    gateway.dispatch = ["response_received"] * 2
    choice, seen, real_request = {"type": "function", "function": {"name": "zeta_read"}}, [], transport._request

    def observed(target, messages, tools, parameters):  # the real request, its input and output kept for the check
        payload = real_request(target, messages, tools, parameters)
        seen.append((tools, payload["tools"]))
        return payload

    monkeypatch.setattr(transport, "_request", observed)
    answers = []
    for order in (("zeta_read", "alpha_count", "mid_echo"), ("mid_echo", "alpha_count", "zeta_read")):
        registry = ToolRegistry(repo_dir=root, drive_root=root)
        registry._ctx.task_id = registry._ctx.root_task_id = "task-one"
        for name in order:
            registry.register(entries[name], origin="tests.fixture")
        tools = [registry._schema_for_entry(entries[name]) for name in order]  # one list, as the caller passes it
        originals = deepcopy(tools)
        seen.clear()
        answer, _usage = client.chat([{"role": "user", "content": "hi"}], MODEL, tools, tool_choice=choice)
        assert tools == originals and [tool["function"]["name"] for tool in tools] == list(order)
        [(passed, sent)] = seen
        assert passed is tools, "the real _request did not receive this call's list"
        mine = {tool["function"]["name"]: tool["function"] for tool in passed}
        for wire in (tool["function"] for tool in sent):
            own = mine[wire["name"]]
            assert wire == own and wire is not own and wire["parameters"] is not own["parameters"]
            assert wire["parameters"]["properties"] is not own["parameters"]["properties"], wire["name"]
        uploaded = gateway.uploads[-1][0]
        assert uploaded["tools"] == sorted(originals, key=lambda tool: tool["function"]["name"])
        assert uploaded["toolChoice"] == choice
        [named] = answer["tool_calls"]
        answers.append(registry.execute_result(named["function"]["name"], json.loads(named["function"]["arguments"])))
    assert ran == [("zeta_read", "b", 2)] * 2 and [answer.text for answer in answers] == ["zeta_read read b at 2"] * 2
    assert gateway.uploads[0][0]["tools"] == gateway.uploads[1][0]["tools"]


@pytest.mark.parametrize("cash,knowledge,expected,final", [(0, "exact", 0, True), (0.25, "exact", 0.25, True),
                                                        (0.4, "estimated", 0.4, False), (0, "unknown", None, False)])
def test_cash_is_independent_from_valuation_and_credentials(setup, cash, knowledge, expected, final):
    root, gateway, client = setup
    gateway.results = [result(cash=cash, knowledge=knowledge)]
    _, usage = client.chat([{"role": "user", "content": "hi"}], MODEL)
    assert usage["cost"] == expected and usage["cost_final"] is final
    row = ledger(root)[-1]
    assert row["cost_usd"] == expected and row["cost_final"] is final


def test_same_model_roles_bind_separate_accounts_and_unlabelled_is_auto(setup, monkeypatch):
    _, gateway, client = setup
    gateway.results *= 4
    gateway.dispatch *= 4
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "first", "light": "second", "fallback": ["third"]}))
    for role in ("main", "light", "fallback:0", ""):
        client.chat([{"role": "user", "content": "hi"}], MODEL, model_role=role)
    assert [payload["account"] for payload, _ in gateway.uploads] == [
        {"mode": "pin", "profileId": "first"}, {"mode": "pin", "profileId": "second"},
        {"mode": "pin", "profileId": "third"}, {"mode": "auto"},
    ]


@pytest.mark.parametrize(("override", "method"), [
    (None, "chat"),
    (None, "remote"),
    ("", "chat"),
    ("", "chat_async"),
    ("account-b", "vision_query"),
])
def test_explicit_account_override_keeps_role_and_auto_semantics(setup, monkeypatch, method, override):
    _, gateway, client = setup
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "main-pin", "vision": "vision-pin"}))
    control = lambda: None
    options = {"model_poll_control": control, "model_account_override": override}
    if method == "vision_query":
        text, usage = client.vision_query("describe", [{"url": "data:image/png;base64,AAAA"}], model=MODEL, **options)
        assert text == result()["message"]["content"]
    elif method == "remote":
        _, usage = client._chat_remote(client._resolve_remote_target(MODEL), [], None, "medium", 10,
                                       "auto", None, model_role="main", **options)
    else:
        value = getattr(client, method)([{"role": "user", "content": "hi"}], MODEL, model_role="main", **options)
        _, usage = asyncio.run(value) if method == "chat_async" else value
    role = "vision" if method == "vision_query" else "main"
    expected = f"{role}-pin" if override is None else override
    assert gateway.uploads[0][0]["account"] == ({"mode": "pin", "profileId": expected} if expected else {"mode": "auto"})
    assert usage["claudexor"]["model_role"] == role


def test_vision_alternative_cannot_send_the_saved_pin_to_another_source(setup, monkeypatch):
    from ouroboros.llm_attempt import ConnectionUnavailable

    _, gateway, client = setup
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", "claudexor::claude=fixture-vision")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"vision": "shared-name"}))
    images = [{"url": "data:image/png;base64,AAAA"}]
    with pytest.raises(ConnectionUnavailable) as refused:
        client.vision_query("describe", images, model=MODEL)
    assert refused.value.reason == "account_pinned_on_another_source"
    assert not gateway.uploads and not gateway.creates
    client.vision_query("describe", images, model=MODEL, model_account_override="codex-choice")
    assert [body["account"] for body, _ in gateway.uploads] == [{"mode": "pin", "profileId": "codex-choice"}]


def test_lost_create_reply_rejoins_without_second_physical_attempt(setup):
    root, gateway, client = setup
    gateway.lose_create = True
    answer, usage = client.chat([{"role": "user", "content": "hi"}], MODEL)
    assert answer["content"] == "Ответ 🐍"
    assert len(gateway.creates) == 2 and gateway.creates[0] == gateway.creates[1]
    assert len(gateway.accepted_operations) == 1 and len(usage["ledger_attempt_ids"]) == 1
    assert [row["state"] for row in ledger(root)] == ["settled"]


@pytest.mark.parametrize("fault", ["stall_then_ready", "install_then_ready", "start_then_ready", "recovery_then_ready",
                                   "deadline", "forbidden", "forbidden_unread"])
def test_precreate_handshake_waits_only_for_unanswered_transport(setup, monkeypatch, fault):
    from ouroboros import loop_transport, model_concurrency

    root, gateway, client = setup
    clock, calls, said = [0.0], [], []
    for module in (transport, model_concurrency):
        monkeypatch.setattr(module, "time", SimpleNamespace(
            monotonic=lambda: clock[0], sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)))

    def ensure(**bounds):
        calls.append(bounds)
        if fault == "forbidden":
            raise ClaudexorUnavailable("forbidden", "refused", status_code=403)
        if fault == "forbidden_unread":  # the refusal's headers came, its body broke off
            raise ClaudexorUnavailable("daemon_unreachable", "ReadError", status_code=403)
        if len(calls) == 1 and fault == "install_then_ready":
            raise ClaudexorUnavailable("runtime_install_in_progress", "another process installs the managed runtime")
        if len(calls) == 1 and fault == "start_then_ready":
            clock[0] += bounds["startup_wait_sec"]
            raise ClaudexorUnavailable("daemon_starting", "still starting", status_code=503)
        if len(calls) == 1 and fault == "recovery_then_ready":
            clock[0] += bounds["admission_wait_sec"]
            raise ClaudexorUnavailable("daemon_recovery_only", "admits only recovery work")
        if len(calls) == 1 or fault == "deadline":
            clock[0] += 0.1
            raise ClaudexorUnavailable("daemon_unreachable", "handshake unanswered", observation_timeout=True)
        return gateway

    monkeypatch.setattr(transport, "ensure_owned_gateway", ensure)
    if fault.endswith("then_ready"):
        with model_concurrency.slot_wait_notes(loop_transport.slot_wait_note(said.append)):
            answer, _usage = client.chat([], MODEL, timeout=60)
        assert calls[0] == {"admission_wait_sec": 5.0, "startup_wait_sec": 20.0}  # one turn, not the whole call
        # The chat reads at once that a live process is at work; a silence of a moment is not worth a line.
        work = {"install_then_ready": "being installed", "start_then_ready": "still starting",
                "recovery_then_ready": "still starting"}.get(fault)
        assert said == ([f"🌐 The local Claudexor engine is {work}; this request waits for it (nothing sent, $0) and "
                         "keeps its model."] if work else [])
        assert answer["content"] == "Ответ 🐍"
        assert len(calls) == 2 and len(gateway.creates) == 1
        assert [row["state"] for row in ledger(root)] == ["settled"]
    else:
        with pytest.raises(transport.ClaudexorModelNotDispatched):
            client.chat([], MODEL, timeout=0.3)
        assert not gateway.creates and not gateway.uploads
        assert len(calls) == (3 if fault == "deadline" else 1)
        assert all(row["state"] == "released" for row in ledger(root))


@pytest.mark.parametrize("pressed", ["owner_stop", "owner_pause"])
@pytest.mark.parametrize(("code", "bound"), [("daemon_starting", "startup_wait_sec"),
                                             ("daemon_recovery_only", "admission_wait_sec")])
def test_stop_and_pause_end_the_wait_for_a_starting_engine_after_its_turn(setup, monkeypatch, code, bound, pressed):
    """A start or a recovery may take minutes while the call has forty-five: both are asked between its turns."""
    from ouroboros import llm_attempt, owner_pause

    root, gateway, client = setup
    clock = [0.0]
    monkeypatch.setattr(transport, "time", SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)))

    def still_starting(**bounds):
        clock[0] += bounds[bound]
        raise ClaudexorUnavailable(code, "still starting", status_code=503)

    monkeypatch.setattr(transport, "ensure_owned_gateway", still_starting)
    monkeypatch.setattr(owner_pause, "scope_fence", lambda: (
        {"state": "closed"} if pressed == "owner_pause" and clock[0] >= 1 else {}))
    with pytest.raises((transport.ClaudexorModelNotDispatched, llm_attempt.PhysicalDispatchInterrupted)) as ended:
        client.chat([], MODEL, timeout=2700, model_poll_control=lambda: (
            pressed if pressed == "owner_stop" and clock[0] >= 1 else None))
    assert ended.value.control_reason == pressed and clock[0] < 21 and not gateway.creates
    assert [row["state"] for row in ledger(root)] == ["released"]


@pytest.mark.parametrize(("content", "asynchronous"), [
    (None, False),
    ("Original answer\r\n", False),
    pytest.param([{"type": "text", "text": "Original block 🐍"}], False, id='content2-False'),
    pytest.param([{"type": "text", "text": "Original block 🐍"}], True, id='content2-True'),
])
def test_direct_provider_history_keeps_refusal_text_and_omits_stop_metadata(setup, content, asynchronous):
    _, gateway, client = setup
    refusal = "Cannot comply with this request. 🐍\r\n"
    messages = [{"role": "assistant", "content": content, "refusal": refusal, "stop_reason": "end_turn"}]
    original = deepcopy(messages)
    if asynchronous:
        asyncio.run(client.chat_async(messages, MODEL))
    else:
        client.chat(messages, MODEL)
    sent = gateway.uploads[0][0]["messages"][0]
    assert set(sent) == {"role", "content"}
    expected = (refusal if content is None else
                [*([{"type": "text", "text": content}] if isinstance(content, str) else content),
                 {"type": "text", "text": refusal}])
    assert sent["content"] == expected
    assert messages == original


@pytest.mark.parametrize(("phase", "code", "status", "not_sent", "asynchronous"), [
    ("create", "model_request_invalid", 400, True, False),
    ("create", "model_request_invalid", 400, True, True),
    ("get", "model_request_invalid", 400, False, False),
    ("get", "model_request_invalid", 400, False, True),
    ("create", "http_400", 400, False, False),
    ("create", "auth_required", 401, False, False),
    ("get", "subscription_window_exhausted", 429, False, False),
    ("get", "subscription_window_exhausted", 429, False, True),
    # After engine retention, missing request bytes/receipts prove no old non-dispatch.
    ("create", "resource_not_found", 404, False, False),
    ("get", "model_operation_not_found", 404, False, False),
    ("get", "model_operation_not_found", 404, False, True),
])
def test_only_exact_pre_admission_create_refusal_releases_the_attempt(setup, monkeypatch, phase, code, status, not_sent, asynchronous):
    root, gateway, client = setup
    calls = []

    def refuse(*_args, **_kwargs):
        calls.append(phase)
        raise ClaudexorUnavailable(code, "Controlled control-plane refusal", status_code=status)

    if phase == "get":
        gateway.pending = True
        monkeypatch.setattr(gateway, "get_model_operation", refuse)
    else:
        monkeypatch.setattr(gateway, "create_model_operation", refuse)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        if asynchronous:
            asyncio.run(client.chat_async([], MODEL))
        else:
            client.chat([], MODEL)
    assert isinstance(caught.value, transport.ClaudexorModelNotDispatched) is not_sent
    assert caught.value.code == (code if not_sent else "model_outcome_unknown")
    assert ledger(root)[-1]["state"] == ("released" if not_sent else "unresolved")
    assert calls == [phase]


@pytest.mark.parametrize("code", ["rate_limited", "provider_failed", "catalog_unavailable"])
def test_confirmed_ordinary_model_failure_keeps_helper_fallback_policy(code):
    error = transport.ClaudexorModelError({"code": code, "message": "Controlled ordinary refusal"})
    for state in ("released", "settled"):
        error.physical_attempt_capture = SimpleNamespace(state=state)
        assert transport.propagate_model_error(error) is None
    error.physical_attempt_capture = SimpleNamespace(state="unresolved")
    with pytest.raises(transport.ClaudexorModelError) as caught:
        transport.propagate_model_error(error)
    assert caught.value is error


@pytest.mark.parametrize("code", ["auth_required", "model_outcome_unknown", "model_operation_interrupted"])
def test_helper_fallback_never_swallows_resource_control_or_unknown(code):
    error = transport.ClaudexorModelError({"code": code, "message": "Controlled retained outcome",
        "context": {"vendorCode": "context_length_exceeded", "parameter": "input"}})
    assert not error.type
    with pytest.raises(transport.ClaudexorModelError) as caught:
        transport.propagate_model_error(error)
    assert caught.value is error


def test_control_connect_failure_after_acceptance_stays_unknown(setup):
    root, gateway, client = setup
    gateway.pending = gateway.read_error = True
    with pytest.raises(transport.ClaudexorModelError) as raised:
        client.chat([{"role": "user", "content": "hi"}], MODEL, timeout=0.01)
    error = raised.value
    assert error.code == "model_outcome_unknown" and error.operation_id == "op-0"
    assert not is_pre_dispatch_transport_failure(error)
    assert ledger(root)[-1]["state"] == "unresolved" and len(gateway.accepted_operations) == 1
    assert not gateway.acks


def test_proven_never_started_quota_attempts_do_not_spend_generation_limit(setup):
    root, gateway, client = setup
    refused = result(outcome="failed", problem={"code": "credential_pool_exhausted", "message": "quota"})
    gateway.results, gateway.dispatch = [refused] * 3 + [result()], ["not_started"] * 3 + ["response_received"]
    with ua.physical_attempt_limit(1):
        for _ in range(3):
            with pytest.raises(transport.ClaudexorModelNotDispatched) as no_start:
                client.chat([], MODEL)
            assert no_start.value.presence_all_operations_not_started is True
        client.chat([], MODEL)
        with pytest.raises(ua.PhysicalAttemptLimitExceeded):
            client.chat([], MODEL)
    assert len(gateway.accepted_operations) == 4
    assert [r['state'] for r in ledger(root)].count('settled') == 1


def test_unknown_outcome_keeps_its_generation_limit_claim(setup):
    _, gateway, client = setup
    gateway.results, gateway.dispatch = [result(outcome="unknown")], ["unknown"]
    with ua.physical_attempt_limit(1):
        with pytest.raises(transport.ClaudexorModelError):
            client.chat([], MODEL)
        with pytest.raises(ua.PhysicalAttemptLimitExceeded):
            client.chat([], MODEL)
    assert len(gateway.accepted_operations) == 1


def test_confirmed_provider_failure_settles_real_usage_before_raising(setup):
    root, gateway, client = setup
    # Auto asks the engine once more; it reselects the refused account, which ends rotation.
    gateway.results = [result(outcome="failed", cash=0.13, knowledge="exact", problem={
        "code": "subscription_window_exhausted", "message": "window exhausted", "retryable": True,
        "context": {"resetsAt": "2099-01-01T00:00:00Z", "httpStatus": 429},
    })] * 2
    gateway.dispatch = ["response_received"] * 2
    with pytest.raises(transport.ClaudexorModelError) as raised:
        client.chat([{"role": "user", "content": "hi"}], MODEL, model_role="vision")
    error = raised.value
    assert error.account_rotation["stop"] == "engine_reselected_refused_account"
    assert error.code == "subscription_window_exhausted" and error.model_role == "vision"
    assert error.reset_at == "2099-01-01T00:00:00Z"
    assert error.physical_attempt_capture.state == "settled"
    assert getattr(error, "presence_all_operations_not_started", False) is False
    assert ledger(root)[-1]["cost_usd"] == 0.13 and ledger(root)[-1]["prompt_tokens"] == 20
    assert retained(root) == gateway.results[0]


def test_earlier_dispatched_rotation_cannot_hide_behind_final_not_started(setup):
    _root, gateway, client = setup
    refusal = {"code": "subscription_window_exhausted", "message": "quota", "retryable": True,
               "context": {"resetsAt": "2099-01-01T00:00:00Z", "httpStatus": 429}}
    gateway.results = [result(outcome="failed", problem=refusal),
                       result(outcome="failed", problem=refusal)]
    gateway.dispatch = ["response_received", "not_started"]
    with pytest.raises(transport.ClaudexorModelNotDispatched) as caught:
        client.chat([{"role": "user", "content": "hi"}], MODEL)
    assert caught.value.presence_all_operations_not_started is False
    assert len(gateway.accepted_operations) == 2


@pytest.mark.parametrize("dispatch,problem,asks", [
    ("not_started", {"code": "credential_pool_exhausted", "message": "quota", "context": {"poolCause": "quota"}}, True),
    ("response_received", {"code": "subscription_window_exhausted", "message": "spent", "retryable": True,
                           "context": {"resetsAt": "2099-01-01T00:00:00Z", "httpStatus": 429}}, True),
    ("response_received", {"code": "rate_limited", "message": "slow down", "context": {"httpStatus": 429}}, False),
    ("not_started", {"code": "credential_pool_exhausted", "message": "no account serves it",
                     "context": {"poolCause": "structural"}}, False),
    ("response_received", {"code": "provider_failed", "message": "ordinary"}, False),
    ("response_received", None, False),  # an answer
])
def test_a_caller_owned_model_call_on_a_limit_asks_the_subscription_census_for_a_read(setup, monkeypatch, dispatch,
                                                                                      problem, asks):
    """Main's own calls are the most common limit event: an engine refusal before dispatch or a provider limit after
    it leaves the census duty's request; a structural pool, an ordinary failure or an answer does not."""
    from ouroboros import claudexor_daemon
    from ouroboros import subscription_census as census

    _root, gateway, client = setup
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda: True)
    gateway.results = [result(outcome="completed" if problem is None else "failed", problem=problem)] * 4
    gateway.dispatch = [dispatch] * 4
    try:
        client.chat([{"role": "user", "content": "hi"}], MODEL)
    except transport.ClaudexorModelError:
        assert problem is not None
    assert (census.request_mtime() is not None) is asks


@pytest.mark.parametrize("answer,asks", [
    ((429, {"code": "credential_pool_exhausted", "message": "quota", "context": {"poolCause": "quota"}}), True),
    ((409, {"code": "credential_pool_exhausted", "message": "no account serves it",
            "context": {"poolCause": "structural"}}), False),
    (None, False),  # a transport failure with no answer: nothing typed to read
])
def test_a_create_refused_on_a_limit_asks_the_subscription_census_for_a_read(setup, monkeypatch, answer, asks):
    """The create POST itself can be refused before any operation exists: its typed answer, as the gateway's problem
    classifier builds it, asks the census for a read; the admission and rejoin semantics stay as they are."""
    from ouroboros import claudexor_daemon
    from ouroboros import subscription_census as census

    _root, gateway, client = setup
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda: True)
    if answer is None:
        gateway.lose_create = True  # the create's reply is lost once; the same create then succeeds
        client.chat([{"role": "user", "content": "hi"}], MODEL)
    else:
        status, body = answer
        response = httpx.Response(status, json=body,
                                  request=httpx.Request("POST", "http://127.0.0.1:1/v2/model-operations"))
        refusal = ClaudexorGateway._problem(ClaudexorGateway.__new__(ClaudexorGateway), response, "POST")

        def refuse(*_args, **_kwargs):
            raise refusal

        monkeypatch.setattr(gateway, "create_model_operation", refuse)
        with pytest.raises(transport.ClaudexorModelError):
            client.chat([{"role": "user", "content": "hi"}], MODEL)
    assert (census.request_mtime() is not None) is asks


@pytest.mark.parametrize("code,label", [("provider_failed", "provider_error_type"), ("invalid_request", "provider_error_type"),
                                        ("rate_limited", "vendor_code")])
def test_a_vendor_code_is_labelled_by_the_event_field_only_when_it_fills_that_field(code, label):
    """The text names provider_error_type only when this error's own type carries the code into that field."""
    from ouroboros.transport_custody import attempt_custody_event_fields

    error = transport.ClaudexorModelError({"code": code, "message": "m", "context": {"vendorCode": "v1"}})
    assert error.display_message.startswith(f"{label}=v1")
    assert (attempt_custody_event_fields(error).get("provider_error_type") == "v1") is (label == "provider_error_type")


@pytest.mark.parametrize(("code", "vendor", "asynchronous"), [
    ("invalid_request", "string_above_max_length", False),
    ("invalid_request", "context_length_exceeded", False),
    ("invalid_request", "context_length_exceeded", True),
    ("provider_failed", "context_length_exceeded", False),
])
def test_field_refusal_retains_then_acknowledges_once_with_display(setup, asynchronous, code, vendor):
    root, gateway, client = setup
    problem = {"code": code, "message": "Codex model request was refused (HTTP 400).", "retryable": False,
               "context": {"httpStatus": 400, "vendorCode": vendor, "parameter": "input"}}
    gateway.results = [result(outcome="failed", problem=problem)]
    acknowledge = gateway.acknowledge_model_result

    def after_retention(*args):
        assert retained(root) == gateway.results[0]
        return acknowledge(*args)

    gateway.acknowledge_model_result = after_retention
    with pytest.raises(transport.ClaudexorModelError) as caught:
        if asynchronous:
            asyncio.run(client.chat_async([], MODEL, model_role="main"))
        else:
            client.chat([], MODEL, model_role="main")
    error = caught.value
    assert error.problem == problem and error.body == problem and error.code == code and error.type == vendor
    assert error.status_code == 400 and error.retryable is False
    assert error.operation_id == "op-0" and error.model_role == "main" and error.route == ROUTE
    assert f"provider_error_type={vendor}, parameter=input" in error.display_message[:220]
    assert error.physical_attempt_capture.state == "settled"
    assert error.usage["claudexor"]["result_custody"]["state"] == "acknowledged"
    assert len(gateway.accepted_operations) == len(gateway.creates) == len(gateway.acks) == 1
    assert [row["state"] for row in ledger(root)] == ["settled"]


@pytest.mark.parametrize("code,vendor", [("unsupported_parameter", ""),
    ("provider_failed", "context_length_exceeded"), ("invalid_request", "context_length_exceeded")])
def test_proven_not_started_releases_and_never_fabricates_provider_usage(setup, code, vendor):
    root, gateway, client = setup
    gateway.results = [result(outcome="failed", problem={"code": code, "message": "Controlled refusal",
        "context": {"httpStatus": 400, "vendorCode": vendor, "parameter": "input"}})]
    gateway.dispatch = ["not_started"]
    with pytest.raises(transport.ClaudexorModelNotDispatched) as raised:
        client.chat([{"role": "user", "content": "hi"}], MODEL, temperature=0.2)
    assert raised.value.physical_attempt_capture.state == "released"
    assert raised.value.physical_attempt_capture.provider_code == code
    assert raised.value.physical_attempt_capture.provider_error_type == (vendor or "ClaudexorModelNotDispatched")
    assert gateway.uploads[0][0]["options"]["temperature"] == 0.2
    assert [row["state"] for row in ledger(root)] == ["released"]
    assert len(gateway.accepted_operations) == 1


@pytest.mark.parametrize(("proven", "proof"), [(True, "connection_not_written"), (False, "incomplete_upload")])
def test_upload_proof_refines_terminal_without_resending_or_inventing_usage(setup, proof, proven):
    from ouroboros.loop_llm_call import classify_llm_exception

    root, gateway, client = setup
    problem = {"code": "transport_not_delivered" if proven else "transport_unknown",
               "message": "Controlled transport outcome", "retryable": proven,
               "context": {"proof": proof, "bodyBytes": 3_000_000,
                           "handedToSocketBytes": 65_536 if proven else 3_000_000}}
    value = result(outcome="failed" if proven else "unknown", problem=problem)
    value.update(message=None, usage={"input_tokens": None, "output_tokens": None},
                 cost={"knowledge": "unknown", "cashUsd": None, "valuationUsd": None})
    gateway.results = [value]
    gateway.dispatch = ["not_started" if proven else "unknown"]
    original_detail = gateway.detail
    gateway.detail = lambda index: {**original_detail(index), "dispatch": {
        "state": gateway.dispatch[index], "startedAt": "2026-09-30T00:00:00Z", "route": dict(ROUTE)}}
    with pytest.raises(transport.ClaudexorModelError) as raised:
        client.chat([{"role": "user", "content": "hi"}], MODEL)
    error = raised.value
    assert isinstance(error, transport.ClaudexorModelNotDispatched) is proven
    assert error.problem == problem
    assert ledger(root)[-1]["state"] == ("released" if proven else "unresolved")
    classified = classify_llm_exception(error)
    assert classified.retry_same_request is proven
    # The kind decides the free wait (12.10: a proven non-delivery read as provider_error).
    assert classified.kind == ("transport_unavailable" if proven else "provider_outcome_unknown")
    assert error.physical_attempt_capture.route_is_loopback is False  # the daemon is no model server
    assert len(gateway.accepted_operations) == len(gateway.creates) == 1


@pytest.mark.parametrize("code, basis, cause, kind", [
    ("transport_not_delivered", "incomplete_upload", "EPIPE", "transport_unavailable"),
    ("auth_unavailable", "", "", "auth_error"),
    ("model_source_unavailable", "", "", "bad_request"),
])
def test_engine_not_started_receipt_is_classified_by_its_typed_code(setup, code, basis, cause, kind):
    """The 12.10 receipt verbatim waits as a free outage; a typed engine precondition
    refusal before dispatch never waits as one (it would hold the task for hours)."""
    from ouroboros.loop_llm_call import classify_llm_exception

    root, gateway, client = setup
    context = ({"errorCode": cause, "stage": "fetch", "generationStarted": False,
                "requestDelivery": {"basis": basis, "state": "not_delivered", "bodyBytes": 4_910_776,
                                    "handedOffBytes": 3_997_696, "responseReceived": False}} if basis else {})
    message = ("The complete Codex request was not delivered; generation did not start." if basis
               else "Controlled engine refusal")
    value = result(outcome="failed", problem={"code": code, "message": message, "retryable": bool(basis),
                                              "context": context})
    gateway.results = [value]
    gateway.dispatch = ["not_started"]
    with pytest.raises(transport.ClaudexorModelNotDispatched) as raised:
        client.chat([{"role": "user", "content": "hi"}], MODEL)
    assert raised.value.physical_attempt_capture.state == "released"
    assert [row["state"] for row in ledger(root)] == ["released"]
    classified = classify_llm_exception(raised.value)
    assert classified.kind == kind
    assert classified.retry_same_request is (kind == "transport_unavailable")


def test_typed_subject_refusal_suppresses_next_auto_preference(setup):
    _, gateway, client = setup
    refusal = result(outcome="failed", problem={
        "code": "subscription_window_exhausted", "message": "window spent",
        "context": {"httpStatus": 429},
    })
    gateway.results = [refusal, result()]
    gateway.dispatch = ["not_started", "response_received"]
    messages = [result()["message"]]

    with pytest.raises(transport.ClaudexorModelNotDispatched):
        client.chat(messages, MODEL, cache_affinity="execution-refusal")
    client.chat(messages, MODEL, cache_affinity="execution-refusal")

    assert gateway.uploads[0][0]["account"]["preferredProfileId"] == "account-a"
    assert gateway.uploads[1][0]["account"] == {"mode": "auto"}


def _plan(**change):
    """A Main plan as ``send_account`` reads it: built on ROUTE's exact account with a known, fresh window."""
    return SimpleNamespace(**{"provider": "claudexor", "model_role": "main", "account_pin": "", "window_witness_bound": True,
                              "stale": False, "status": "confirmed", "model_route": dict(ROUTE), **change})


def _planned_send(monkeypatch, plan, messages=(), **parameters):
    monkeypatch.delenv(MODEL_ACCOUNTS_KEY, raising=False)
    monkeypatch.setattr(transport, "current_model_wait",
                        lambda: SimpleNamespace(tool_context=SimpleNamespace(context_fit_plan=plan)))
    return transport._request({"source": "codex", "resolved_model": "exact-model"},
                              [*messages, {"role": "user", "content": "hi"}], None, {"model_role": "main", **parameters})


@pytest.mark.parametrize("change,parameters,named", [
    ({}, {}, "account-a"),  # an exact account-bound plan: the first send names its account
    ({"model_route": {"source": "codex", "model": "exact-model"}}, {}, None),  # a pool bound names no account
    ({"status": "unprobeable", "stale": True}, {}, None),  # an unknown window
    ({"model_route": {**ROUTE, "accountFingerprint": ""}}, {}, None),  # a profile name without its fingerprint
    ({"model_route": {**ROUTE, "model": "other-model"}}, {}, None),  # another model's plan
    ({"model_role": "light"}, {}, None),  # another role's plan
    ({"account_pin": "account-a"}, {}, None),  # a pinned plan is no Auto plan
    ({}, {"_no_account_preference": True}, None),  # a redo or a re-ask after a refusal
])
def test_the_first_send_names_the_account_of_an_exact_bound_plan_only(monkeypatch, change, parameters, named):
    """H5 (W2, 12.11.2026): with no answer of this model in the conversation, the send names the account its plan was
    built on as ``preferredProfileId``: advice the engine may overrule (a mark, a refusal, login or quota send it to the
    pool), never a pin, and only for an exact account-bound record of the same source and model."""
    payload = _planned_send(monkeypatch, _plan(**change), **parameters)
    assert payload["account"] == ({"mode": "auto", "preferredProfileId": named} if named else {"mode": "auto"})


def test_the_conversation_and_a_failed_account_outrank_the_plans_account(monkeypatch):
    """The order is the pin, the last answer of this model, the plan's account. The account that just failed is named
    by nothing: a prospective build reads that fact, only a dispatch spends it, and the plan's account returns after."""
    from ouroboros import llm_substitution
    from ouroboros.llm_substitution import send_account

    answered = [{"role": "assistant", "content": "", "nativeContinuation": {"route": {
        **ROUTE, "credentialProfileId": "account-b", "accountFingerprint": "fingerprint-b"}}}]
    assert _planned_send(monkeypatch, _plan(), answered)["account"] == {"mode": "auto", "preferredProfileId": "account-b"}
    assert send_account({"source": "codex", "resolved_model": "exact-model"}, answered, {"model_role": "main"},
                        plan=_plan())[1]["accountFingerprint"] == "fingerprint-b"  # the identity its evidence binds
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-c"}))
    assert send_account({"source": "codex", "resolved_model": "exact-model"}, answered, {"model_role": "main"},
                        plan=_plan()) == ({"mode": "pin", "profileId": "account-c"}, {})  # a pin stays a pin
    token = llm_substitution._FAILED_PROFILE.set(("execution-a", "codex", "exact-model", "account-a"))
    try:
        assert _planned_send(monkeypatch, _plan(), cache_affinity="execution-a", prospective=True)["account"] == {"mode": "auto"}
        assert _planned_send(monkeypatch, _plan(), cache_affinity="execution-a")["account"] == {"mode": "auto"}  # spent
        assert _planned_send(monkeypatch, _plan(), cache_affinity="execution-a")["account"] == {
            "mode": "auto", "preferredProfileId": "account-a"}
    finally:
        llm_substitution._FAILED_PROFILE.reset(token)


def test_a_round_names_the_engines_account_choice_and_its_time_until_dispatch(setup, monkeypatch):
    """W2 H7: a round's usage carries the account its send preferred, the engine's ``routing.selectionReason`` and the
    time until dispatch started by the engine's own record (not bytes left for the vendor); its receipt names the
    candidate's measurement and reservation. A field the engine leaves out adds nothing."""
    import json as _json
    from ouroboros.llm_observability import round_receipt, round_window

    _, gateway, client = setup
    detail = gateway.detail

    def timed_detail(index):
        value = detail(index)
        return {**value, "startedAt": "2026-11-12T10:00:00.000Z", "routing": {"selectionReason": "preferred", "poolEvents": []},
                "dispatch": {**value["dispatch"], "startedAt": "2026-11-12T10:00:01.930Z"}}

    monkeypatch.setattr(gateway, "detail", timed_detail)
    with round_window():
        _, usage = client.chat([result()["message"], {"role": "user", "content": "next"}], MODEL)
        receipt = round_receipt()
    named = {key: usage["claudexor"][key] for key in ("preferred_profile", "selection_reason", "engine_until_dispatch_ms")}
    assert named == {"preferred_profile": "account-a", "selection_reason": "preferred", "engine_until_dispatch_ms": 1930}
    assert len(_json.dumps(named)) < 120  # what a round's line adds, in archives kept for good
    assert {"candidate.measure", "candidate.reserve"} <= set(receipt["host_steps"]["sections_ms"])
    monkeypatch.setattr(gateway, "detail", detail)
    gateway.results.append(result())
    gateway.dispatch.append("response_received")
    _, plain = client.chat([{"role": "user", "content": "hi"}], MODEL)
    assert not {"preferred_profile", "selection_reason", "engine_until_dispatch_ms"} & set(plain["claudexor"])


def test_a_correlated_retry_never_gets_the_plans_account_back(tmp_path):
    """The one engine-granted retry on another account is built from the refused send with ``{"mode": "auto"}``."""
    from ouroboros.llm_substitution import CapabilityRetry

    invocation = SimpleNamespace(payload={"account": {"mode": "auto", "preferredProfileId": "account-a"}, "messages": []},
                                 operation_id="op-0", root=tmp_path, task_id="", role="main")
    error = transport.ClaudexorModelNotDispatched({"code": "model_capability_refused", "message": "refused", "context": {
        "retryOnOtherAccount": True, "generationStarted": False, "operationId": "op-0"}}, operation_id="op-0")
    error.physical_attempt_capture = SimpleNamespace(state="released", attempt_id="attempt-0")
    retry = CapabilityRetry().refused(invocation, error)
    assert retry["account"] == {"mode": "auto"} and retry["retryOfOperationId"] == "op-0"


@pytest.mark.parametrize("change", [{"credentialProfileId": "account-b", "accountFingerprint": "fingerprint-b"},
                                     {"model": None}, {"source": "different-source"}])
def test_native_reset_keeps_canonical_tools_and_only_claims_a_real_account_change(setup, change):
    """A refused continuation is retried WITHOUT it, whatever the engine's reason.

    The account reset is still the only repair that claims a new account: when
    the refusal names the same account (an engine that binds a continuation to
    the model which produced it, and answered with another one), the retry just
    drops this source's continuations and says so with an empty new route.
    """
    root, gateway, client = setup
    old = result()["message"]
    messages = [old, {"role": "tool", "tool_call_id": "a", "content": "result-a"},
                {"role": "tool", "tool_call_id": "b", "content": "result-b"}]
    original = deepcopy(messages)
    changed = {**ROUTE, **change}
    rerouted = bool(set(change) & {"credentialProfileId", "accountFingerprint"})
    gateway.results = [result(outcome="failed", route=changed, problem={"code": "invalid_continuation", "message": "different account"}), result(route=changed)]
    gateway.dispatch = ["not_started", "response_received"]
    _, usage = client.chat(messages, MODEL)
    assert len(usage["ledger_attempt_ids"]) == 2
    assert gateway.creates[0] != gateway.creates[1]
    resent = gateway.uploads[1][0]["messages"]
    assert "nativeContinuation" not in resent[0]
    assert resent[0]["tool_calls"] == original[0]["tool_calls"] and resent[1:] == original[1:]
    assert [row["state"] for row in ledger(root)] == ["released", "settled"]
    event = json.loads((root / "logs/events.jsonl").read_text().splitlines()[-1])
    assert event["type"] == "native_continuation_reset" and "payload" not in json.dumps(event)
    assert event["routes"] == [{"old_route": ROUTE, "new_route": changed if rerouted else {}}]
    assert messages == original
    # The reset names the account the request asked for and the one the engine bound (C2 S5).
    assert (event["requested_profile"], event["observed_profile"]) == (ROUTE["credentialProfileId"],
                                                                  changed["credentialProfileId"])


@pytest.mark.parametrize(("with_message_token", "asynchronous"), [(False, False), (True, False), (True, True)])
def test_native_reset_clears_both_surfaces_and_adopts_the_new_turn(
    setup, turn_engine, asynchronous, with_message_token,
):
    root, gateway, client = setup
    failure = result(outcome="failed", route=ROUTE,
                     problem={"code": "invalid_continuation", "message": "same route refused"})
    gateway.results = [failure, {**result(), "nativeContinuation": deepcopy(TURN)}, result()]
    gateway.dispatch = ["not_started", "response_received", "response_received"]
    slot = transport.ModelTurnState(deepcopy(EARLIER))
    messages = ([result()["message"], {"role": "tool", "tool_call_id": "a", "content": "verified 🐍"}]
                if with_message_token else [{"role": "user", "content": "hi"}])
    original = deepcopy(messages)

    def send():
        if asynchronous:
            return asyncio.run(client.chat_async(messages, MODEL, model_turn_state=slot))
        return client.chat(messages, MODEL, model_turn_state=slot)

    _, usage = send()
    assert gateway.uploads[0][0]["nativeContinuation"] == EARLIER
    resent = gateway.uploads[1][0]
    assert "nativeContinuation" in resent and resent["nativeContinuation"] is None
    assert all("nativeContinuation" not in message for message in resent["messages"])
    expected = deepcopy(original)
    for message in expected:
        message.pop("nativeContinuation", None)
    assert resent["messages"] == expected and messages == original
    assert slot.envelope == TURN
    ordinary = json.dumps(usage, default=str) + json.dumps(ledger(root))
    ordinary += "".join(path.read_text(encoding="utf-8") for path in (root / "logs").glob("*.jsonl"))
    for token in (EARLIER["payload"]["turnState"], TURN["payload"]["turnState"], "opaque+=="):
        assert token not in ordinary
    events = [json.loads(line) for line in (root / "logs/events.jsonl").read_text(encoding="utf-8").splitlines()]
    resets = [event for event in events if event["type"] == "native_continuation_reset"]
    assert len(resets) == 1 and resets[0]["surface"] == "top_level_turn_slot"
    assert len(resets[0]["routes"]) == (2 if with_message_token else 1)
    assert [row["state"] for row in ledger(root)] == ["released", "settled"]
    send()
    assert gateway.uploads[2][0]["nativeContinuation"] == TURN
    assert slot.envelope is None


@pytest.mark.parametrize("asynchronous", [False, True])
def test_dual_continuation_repair_is_bounded_to_one_retry(setup, turn_engine, asynchronous):
    root, gateway, client = setup
    failure = result(outcome="failed", problem={"code": "invalid_continuation", "message": "refused"})
    gateway.results, gateway.dispatch = [failure, failure], ["not_started", "not_started"]
    slot = transport.ModelTurnState(deepcopy(EARLIER))
    messages = [result()["message"]]
    original = deepcopy(messages)
    with pytest.raises(transport.ClaudexorModelNotDispatched):
        if asynchronous:
            asyncio.run(client.chat_async(messages, MODEL, model_turn_state=slot))
        else:
            client.chat(messages, MODEL, model_turn_state=slot)
    assert len(gateway.accepted_operations) == 2 and slot.envelope is None
    assert messages == original
    assert [row["state"] for row in ledger(root)] == ["released"] * 2


@pytest.mark.parametrize(("dispatch", "asynchronous"), [("not_started", False), ("unknown", False), ("unknown", True)])
def test_unresolved_dual_continuation_refusal_preserves_the_slot(
    setup, turn_engine, monkeypatch, asynchronous, dispatch,
):
    root, gateway, client = setup
    failure = result(outcome="failed" if dispatch == "not_started" else "unknown",
                     problem={"code": "invalid_continuation", "message": "refused"})
    gateway.results, gateway.dispatch = [failure], [dispatch]
    monkeypatch.setattr(ua, "release_pre_dispatch_attempt", lambda *_: False)
    slot = transport.ModelTurnState(deepcopy(EARLIER))
    messages = [result()["message"]]
    original = deepcopy(messages)
    with pytest.raises(transport.ClaudexorModelError) as raised:
        if asynchronous:
            asyncio.run(client.chat_async(messages, MODEL, model_turn_state=slot))
        else:
            client.chat(messages, MODEL, model_turn_state=slot)
    assert raised.value.physical_attempt_capture.state == "unresolved"
    assert len(gateway.accepted_operations) == 1
    assert slot.envelope == EARLIER and messages == original
    assert ledger(root)[-1]["state"] == "unresolved"
    assert all("native_continuation_reset" not in path.read_text(encoding="utf-8")
               for path in (root / "logs").glob("*.jsonl"))


@pytest.mark.parametrize("asynchronous", [False, True])
def test_legacy_schema_message_repair_never_clears_the_unoffered_turn_slot(setup, monkeypatch, asynchronous):
    _root, gateway, client = setup
    monkeypatch.setattr(transport, "owned_engine_version", lambda: "3.10.3")
    failure = result(outcome="failed", problem={"code": "invalid_continuation", "message": "refused"})
    gateway.results, gateway.dispatch = [failure, result()], ["not_started", "response_received"]
    slot = transport.ModelTurnState(deepcopy(EARLIER))
    messages = [result()["message"]]
    if asynchronous:
        asyncio.run(client.chat_async(messages, MODEL, model_turn_state=slot))
    else:
        client.chat(messages, MODEL, model_turn_state=slot)
    assert len(gateway.accepted_operations) == 2
    assert all("nativeContinuation" not in payload for payload, _key in gateway.uploads)
    assert "nativeContinuation" not in gateway.uploads[-1][0]["messages"][0]
    assert slot.envelope == EARLIER


@pytest.mark.parametrize("error", [ClaudexorUnavailable("daemon_unreachable", "ACK reply lost"), RuntimeError("ACK parser failed")])
def test_ack_failure_preserves_paid_result_and_does_not_repeat(setup, error):
    root, gateway, client = setup
    gateway.ack_error = error
    answer, usage = client.chat([{"role": "user", "content": "hi"}], MODEL)
    assert answer == result()["message"] and retained(root) == result()
    assert usage["claudexor"]["result_custody"]["state"] == "pending"
    assert len(gateway.accepted_operations) == 1 and ledger(root)[-1]["state"] == "settled"


def test_failed_local_result_retention_withholds_ack_but_keeps_answer(setup, monkeypatch):
    _, gateway, client = setup
    persist = transport.persist_call

    def failing(*args, **kwargs):
        if kwargs["call_type"] == "llm_claudexor_response":
            raise OSError("disk unavailable")
        return persist(*args, **kwargs)

    monkeypatch.setattr(transport, "persist_call", failing)
    answer, usage = client.chat([{"role": "user", "content": "hi"}], MODEL)
    assert answer == result()["message"] and not gateway.acks
    assert usage["claudexor"]["result_custody"]["reason"] == "result_retention_failed:OSError"


@pytest.mark.parametrize("option", [{"response_format": {"type": "json_object"}}, {"allow_server_web_search": True}, {"bypass_response_cache": True}])
def test_unsupported_request_intent_is_not_silently_ignored(setup, option):
    root, gateway, client = setup
    with pytest.raises(transport.ClaudexorModelError) as raised:
        client.chat([{"role": "user", "content": "hi"}], MODEL, **option)
    assert raised.value.code == "unsupported_parameter" and not gateway.creates and not ledger(root)


@pytest.mark.parametrize("model,expected", [(MODEL, False), ("anthropic::some-model", False),
                                            ("gigachat::some-model", False), ("openai::some-model", True),
                                            ("provider/router-model", True)])
def test_optional_response_format_is_a_transport_capability(model, expected):
    assert LLMClient.supports_response_format(model) is expected
    assert LLMClient.supports_response_format(model, use_local=True) is False


@pytest.mark.parametrize("asynchronous", [False, True])
def test_async_tools_and_capture_remain_in_callers_context(setup, asynchronous):
    root, gateway, client = setup
    asked = dict(messages=[{"role": "user", "content": "hi"}], model=MODEL,
                 tools=[{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}])

    async def run():
        answer, usage = await client.chat_async(**asked) if asynchronous else client.chat(**asked)
        capture = ua.last_physical_attempt_capture()
        assert capture.state == "settled" and capture.attempt_id in usage["ledger_attempt_ids"]
        assert answer == result()["message"]

    asyncio.run(run())
    assert len(gateway.accepted_operations) == 1 and ledger(root)[-1]["state"] == "settled"


def test_gigachat_async_tools_still_refuse_before_provider_io(setup, monkeypatch):
    _, gateway, client = setup
    monkeypatch.setattr(client, "_resolve_remote_target", lambda _: {"provider": "gigachat"})
    with pytest.raises(ValueError, match="does not support GigaChat tool calls"):
        asyncio.run(client.chat_async([], "gigachat::some-model", tools=[{"type": "function"}]))
    assert not gateway.creates


@pytest.mark.parametrize("profile", [None, "account-b"])
@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("requested_model", [None, "exact-model"])
@pytest.mark.parametrize("admission_supported", [False, True])
def test_catalog_metadata_uses_exact_optional_profile_and_closes(setup, monkeypatch, profile, fails,
                                                               requested_model, admission_supported):
    from ouroboros import llm_capability_policy

    root, gateway, client = setup
    monkeypatch.setattr(llm_capability_policy, "read_owned_gateway", lambda: gateway)
    catalog = {"source": "opaque-source", "route": {"credentialProfileId": profile}, "models": []}
    if admission_supported:
        gateway.operation_catalog = [{"method": "GET", "path": "/v2/model-sources/:id/models",
            "parameters": [{"name": "includeAdmission", "location": "query", "enum": ["true", "false"]}]}]

    def read(source, credential_profile_id, **kwargs):
        assert source == "opaque-source" and credential_profile_id == profile
        expected = {"requested_model": requested_model} if requested_model else {}
        if requested_model and admission_supported:
            expected["include_admission"] = True
        assert kwargs == expected
        if fails:
            raise ClaudexorUnavailable("catalog_unavailable", "No catalog evidence")
        return catalog

    gateway.list_source_models = read
    if fails:
        with pytest.raises(ClaudexorUnavailable):
            client.claudexor_model_catalog("opaque-source", profile, requested_model=requested_model)
    else:
        assert client.claudexor_model_catalog("opaque-source", profile, requested_model=requested_model) is catalog
    assert gateway.closed == 1 and not gateway.creates and not ledger(root)
    assert gateway.catalog_reads == int(requested_model is not None)


def test_cold_actual_model_call_still_ensures_engine_after_unknown_metadata(setup, monkeypatch):
    from ouroboros import capability_evidence as ce, claudexor_daemon as owned
    from ouroboros.gateways import claudexor as wire

    root, gateway, client = setup
    monkeypatch.setattr(owned, "owned_config_dir", lambda: root / "cold-owned")
    evidence = ce.probe(root, provider="claudexor", model=MODEL,
        allow_fetch=True)
    assert evidence.status == ce.STATUS_FAILED and evidence.window_tokens == 0
    assert not ledger(root) and not gateway.creates
    startup = []
    endpoint = wire.DaemonEndpoint("127.0.0.1", 1, "fixture-owned-token")

    def start(**_bounds):
        startup.append("ensure_running")
        return endpoint

    def connect(actual_endpoint):
        assert actual_endpoint is endpoint
        return gateway

    gateway.handshake = lambda **_kwargs: startup.append("handshake") or {}
    monkeypatch.setattr(owned, "get_owned_daemon", lambda: SimpleNamespace(
        ensure_running=start, reconcile_rotation=lambda _gateway: startup.append("reconcile")))
    monkeypatch.setattr(wire, "ClaudexorGateway", connect)
    monkeypatch.setattr(transport, "ensure_owned_gateway", owned.ensure_owned_gateway)
    answer, usage = client.chat([{"role": "system", "content": "Own SYSTEM"},
        {"role": "user", "content": "hello"}], MODEL, model_role="main")
    assert answer == result()["message"]
    assert startup == ["ensure_running", "handshake", "reconcile"]
    assert len(gateway.creates) == 1 and len(usage["ledger_attempt_ids"]) == 1
    assert [row["state"] for row in ledger(root)] == ["settled"]
    assert gateway.closed == 1


@pytest.mark.parametrize("method", ["chat", "chat_async", "vision_query"])
def test_operation_observer_has_recovery_identity_without_provider_content(setup, method):
    root, gateway, client = setup
    events = []
    kwargs = {"model": MODEL, "model_operation_observer": lambda value: events.append(deepcopy(value))}
    if method == "vision_query":
        client.vision_query("describe", [{"url": "data:image/png;base64,AAAA"}], **kwargs)
    else:
        call = getattr(client, method)([], **kwargs)
        if method == "chat_async":
            asyncio.run(call)
    assert [value["operation_id"] for value in events] == ["", "op-0", "op-0"]
    assert [value["model_activity"]["phase"] for value in events] == ["preparing", "response_ready", "response_received"]
    assert events[0]["invocation_id"] == events[1]["invocation_id"]
    assert events[1]["request_ref"] == REF
    assert events[1]["request_manifest_ref"]["path"]
    assert events[1]["request_manifest_ref"]["sha256"]
    assert set(events[1]) == {"operation_id", "invocation_id", "request_ref", "request_manifest_ref", "model_activity",
                              "dispatch_evidence"}
    assert [value.get("dispatch_evidence") for value in events] == [None, "response_received", "response_received"]
    assert set(events[1]["model_activity"]) == {"operation_id", "invocation_id", "phase"}
    assert "model_operation_observer" not in gateway.uploads[0][0]
    assert retained(root, "request") == gateway.uploads[0][0]


def test_acceptance_updates_only_receipt_and_preserves_physical_seal(setup, monkeypatch):
    root, gateway, client = setup
    initial, physical, payload_passes = {}, {}, []
    persist = transport.persist_call

    def counted(*args, **kwargs):
        if kwargs["call_type"] == "llm_claudexor_request":
            payload_passes.append(kwargs["call_id"])
        return persist(*args, **kwargs)

    def observe(value):
        if value["operation_id"]:
            return
        directory = root / "observability" / "calls" / "task-one"
        initial.update(json.loads((directory / f'{value["invocation_id"]}_model_request.json').read_text()))
        path = directory / f'{value["invocation_id"]}.json'
        physical[path] = path.read_bytes()

    monkeypatch.setattr(transport, "persist_call", counted)
    client.chat([], MODEL, model_operation_observer=observe)
    path = root / "observability" / "calls" / "task-one" / f'{initial["call_id"]}.json'
    accepted = json.loads(path.read_text())
    assert len(payload_passes) == 1
    assert accepted == {**initial, "operation_id": "op-0"}
    assert all(path.read_bytes() == raw for path, raw in physical.items())
    assert len(gateway.accepted_operations) == 1


def test_uploaded_bytes_match_the_immutable_send_seal(setup):
    root, gateway, client = setup
    client.chat([{"role": "user", "content": "exact bytes 🐍"}], MODEL)
    [raw], [row] = gateway.uploaded_bytes, ledger(root)
    path = root / "observability" / "calls" / "task-one" / f'{row["attempt_id"]}.json'
    seal = json.loads(path.read_text())["model_send_seal"]
    assert hashlib.sha256(raw).hexdigest() == seal["pre_redaction_sha256"] == row["candidate_raw_sha256"]
    assert len(raw) == seal["size_bytes"] == row["candidate_raw_size_bytes"]


def test_equal_payloads_remain_separate_invocations(setup, monkeypatch):
    root, gateway, client = setup
    monkeypatch.setattr(transport, "stamp_clock_note", lambda payload: deepcopy(payload))
    gateway.results.append(result())
    gateway.dispatch.append("response_received")
    client.chat([], MODEL)
    client.chat([], MODEL)
    assert gateway.uploads[0][0] == gateway.uploads[1][0]
    assert gateway.uploads[0][1] != gateway.uploads[1][1]
    assert len(gateway.accepted_operations) == 2
    assert len(ledger(root)) == 2


@pytest.mark.parametrize("outcome", ["completed", "failed", pytest.param("incomplete", id="incomplete-empty")])
def test_acceptance_checkpoint_recovers_same_operation_after_crash(setup, monkeypatch, outcome):
    root, gateway, client = setup
    gateway.results = [result(outcome=outcome, cash=0.125, knowledge="exact")]
    if outcome == "incomplete":
        gateway.results[0].update(message={"role": "assistant", "content": ""},
                                  problem={"code": "incomplete", "context": {"reason": "max_output_tokens"}})

    def crash(_self, _raw):
        raise OSError("Process lost before retaining the response")

    monkeypatch.setattr(transport._ModelInvocation, "retain", crash)
    with pytest.raises(OSError, match="Process lost"):
        client.chat([], MODEL)
    [row] = ledger(root)
    assert row["state"] == "unresolved"
    reservation = ua.AttemptReservation(row["attempt_id"], root, MODEL, "claudexor", None)
    ua.terminalize_abandoned_attempt(reservation, reason="fixture_owner_terminal", expected_revision=row["revision"])
    [row] = ledger(root)
    recovered = transport.recover_model_attempt(root, row, gateway_factory=lambda: gateway)
    assert recovered[0] == "settled"
    stored = ua.settle_attempt(reservation, recovered[1], cost_usd=recovered[2], cost_final=recovered[3],
                               expected_revision=row["revision"])
    assert stored["physical_failure"] == row["physical_failure"] and stored["settle_reason"] == "late_receipt"
    from ouroboros.route_inspection import inspect_route

    monkeypatch.setattr(transport, "metadata_gateway", lambda *a, **kw: None)
    stats = inspect_route(drive_root=root, route=MODEL)["empirical"]
    assert stats["accepted_calls"] == int(outcome == "completed")
    assert stats["failed_calls"] == int(outcome != "completed")
    assert stats["settled_calls"] == 1 and stats["unresolved_calls"] == 0
    assert stats["cost"] == 0.125 and stats["duration_samples"] == 0
    if outcome == "incomplete":
        assert stored["model_response"] == {"outcome": "failed", "cause": "response_rejected"}
        assert stats["failure_causes"] == [{"status": None, "words": "response_rejected", "count": 1}]
    assert gateway.reads == ["op-0"]
    assert len(gateway.creates) == len(gateway.accepted_operations) == 1


def test_observer_failure_does_not_lose_response_or_repeat_generation(setup):
    root, gateway, client = setup

    def failed(_value):
        raise OSError("IPC recipient gone")

    answer, _ = client.chat([], MODEL, model_operation_observer=failed)
    assert answer == result()["message"] and retained(root) == result()
    assert len(gateway.accepted_operations) == 1 and ledger(root)[-1]["state"] == "settled"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_async_local_switch_projects_its_new_capture_to_the_caller(setup, monkeypatch, asynchronous):
    root, _gateway, client = setup

    def local(*_args, **_kwargs):
        request = ua.AttemptRequest(model="local-fixture", provider="local", drive_root=root)
        msg, usage = ua.execute_physical_attempt(
            request, lambda: ({"content": "local answer"}, {"prompt_tokens": 1, "completion_tokens": 1}),
            extractor=lambda value: (value[1], 0.0, True))
        return msg, usage

    monkeypatch.setattr(client, "_chat_local", local)

    async def run():
        answer, usage = (await client.chat_async([], MODEL, use_local=True) if asynchronous
                         else client.chat([], MODEL, use_local=True))
        assert answer["content"] == "local answer"
        assert ua.last_physical_attempt_capture().provider == "local"
        assert ua.last_physical_attempt_capture().attempt_id in usage["ledger_attempt_ids"]

    asyncio.run(run())


def test_lost_result_read_recovers_same_operation(setup):
    root, gateway, client = setup
    original = gateway.get_model_result
    reads = []

    def read(operation_id, **kwargs):
        reads.append(operation_id)
        if len(reads) == 1:
            raise ClaudexorUnavailable("daemon_unreachable", "result reply lost")
        return original(operation_id, **kwargs)

    gateway.get_model_result = read
    answer, usage = client.chat([{"role": "user", "content": "hi"}], MODEL)
    assert answer == result()["message"]
    assert reads == ["op-0", "op-0"] and len(gateway.creates) == 1
    assert len(usage["ledger_attempt_ids"]) == 1 and ledger(root)[-1]["state"] == "settled"


def test_pending_operation_has_no_whole_generation_http_deadline(setup, monkeypatch):
    root, gateway, client = setup
    original = gateway.detail
    observed = 0
    # Every poll advances the transport clock far beyond the HTTP bound. A
    # healthy typed pending response never spends an outage's clock.
    def detail(index):
        nonlocal observed
        observed += 1
        gateway.pending = observed < 5
        return original(index)

    gateway.detail = detail
    ticks = iter(range(100, 10000, 100))
    monkeypatch.setattr(transport, "time", SimpleNamespace(
        monotonic=lambda: next(ticks) if gateway.creates else 0, sleep=lambda _seconds: None))
    answer, _ = client.chat([{"role": "user", "content": "hi"}], MODEL, timeout=0.001)
    assert observed == 5 and answer == result()["message"]
    assert not gateway.cancels and ledger(root)[-1]["state"] == "settled"


@pytest.mark.parametrize("code,vendor", [("engine_died", ""), ("provider_failed", "context_length_exceeded"),
                                      ("invalid_request", "context_length_exceeded")])
def test_unknown_engine_outcome_retains_response_without_resend_or_false_zero(setup, code, vendor):
    root, gateway, client = setup
    gateway.results = [result(outcome="unknown", cash=0, knowledge="unknown", problem={
        "code": code, "message": "Provider outcome is unknown", "context": {"vendorCode": vendor, "parameter": "input"}})]
    gateway.dispatch = ["unknown"]
    with pytest.raises(transport.ClaudexorModelError) as raised:
        client.chat([{"role": "user", "content": "hi"}], MODEL)
    assert raised.value.code == "model_outcome_unknown" and not raised.value.type
    assert retained(root) == gateway.results[0] and not gateway.acks
    assert len(gateway.accepted_operations) == 1 and ledger(root)[-1]["state"] == "unresolved"
    assert ledger(root)[-1].get("cost_usd") is None


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_tracked_send_is_recorded_before_create_and_hears_its_end(setup, asynchronous):
    from ouroboros.llm_attempt import track_physical_attempts

    root, gateway, client = setup

    class Tracker:
        def __init__(self):
            self.claimed, self.creates_at_claim, self.heard = [], [], []

        def __call__(self, reservation):
            self.claimed.append(reservation.attempt_id)
            self.creates_at_claim.append(len(gateway.creates))

        def attempt_ended(self, capture, error):
            self.heard.append((capture.attempt_id, capture.state, error is None))

    tracker = Tracker()
    with track_physical_attempts(tracker):
        if asynchronous:
            asyncio.run(client.chat_async([{"role": "user", "content": "hi"}], MODEL))
        else:
            client.chat([{"role": "user", "content": "hi"}], MODEL)
    assert tracker.creates_at_claim == [0]
    assert tracker.heard == [(tracker.claimed[0], "settled", True)]
    assert ledger(root)[-1]["attempt_id"] == tracker.claimed[0]


def test_continuation_repair_is_bounded_to_one_unstarted_operation(setup):
    root, gateway, client = setup
    changed = {**ROUTE, "credentialProfileId": "account-b"}
    failure = result(outcome="failed", route=changed, problem={"code": "invalid_continuation", "message": "different account"})
    gateway.results = [failure, failure]
    gateway.dispatch = ["not_started", "not_started"]
    with pytest.raises(transport.ClaudexorModelNotDispatched):
        client.chat([result()["message"]], MODEL)
    assert len(gateway.accepted_operations) == 2
    assert [row["state"] for row in ledger(root)] == ["released"] * 2


def test_unreleased_attempt_cannot_authorize_continuation_repair(setup, monkeypatch):
    root, gateway, client = setup
    changed = {**ROUTE, "credentialProfileId": "account-b"}
    gateway.results = [result(outcome="failed", route=changed, problem={"code": "invalid_continuation", "message": "different account"})]
    gateway.dispatch = ["not_started"]
    monkeypatch.setattr(ua, "release_pre_dispatch_attempt", lambda *_: False)
    with pytest.raises(transport.ClaudexorModelNotDispatched) as raised:
        client.chat([result()["message"]], MODEL)
    assert raised.value.physical_attempt_capture.state == "unresolved"
    assert len(gateway.accepted_operations) == 1 and ledger(root)[-1]["state"] == "unresolved"


def test_model_switch_strips_native_envelope_but_not_tool_results():
    messages = [result()["message"], {"role": "tool", "tool_call_id": "a", "content": "unchanged"}]
    original = deepcopy(messages)
    assert LLMClient.sanitize_reasoning_on_model_switch(messages, MODEL, MODEL) is messages
    for destination in ("claudexor::codex=other-model", "openai::some-model"):
        switched = LLMClient.sanitize_reasoning_on_model_switch(messages, MODEL, destination)
        assert "nativeContinuation" not in switched[0]
        assert switched[0]["tool_calls"] == original[0]["tool_calls"] and switched[1] == original[1]
    assert messages == original


def test_caller_control_interrupts_pending_operation_without_false_success(setup, monkeypatch):
    from ouroboros.route_inspection import inspect_route

    root, gateway, client = setup
    gateway.pending = True
    with pytest.raises(transport.ClaudexorModelError) as raised:
        client.chat([{"role": "user", "content": "hi"}], MODEL,
                    model_poll_control=lambda: "deadline_exceeded" if gateway.accepted_operations else None)
    assert raised.value.control_reason == "deadline_exceeded"
    assert gateway.cancels == [("op-0", "host_cancelled")]
    assert ledger(root)[-1]["state"] == "unresolved" and not gateway.acks and gateway.closed == 1
    monkeypatch.setattr(transport, "metadata_gateway", lambda *a, **kw: None)
    stats = inspect_route(drive_root=root, route=MODEL)["empirical"]
    assert (stats["accepted_calls"], stats["failed_calls"], stats["unresolved_calls"],
            stats["duration_samples"]) == (0, 0, 1, 0)


OVERLOADED = dict(result(outcome="failed", problem={
    "code": "provider_failed", "message": "Codex model request was refused (HTTP 503).", "retryable": True,
    "context": {"httpStatus": 503, "vendorCode": "server_is_overloaded", "failure": {"cause": "overload"}},
}), message=None, usage=None)


@pytest.mark.parametrize("answer", [result(), OVERLOADED], ids=["completed", "refused"])
def test_control_after_response_preserves_cas_and_never_returns_success(setup, monkeypatch, answer):
    from ouroboros.route_inspection import inspect_route

    root, gateway, client = setup
    gateway.results = [answer]
    received = False
    original = gateway.get_model_result

    def read(*args, **kwargs):
        nonlocal received
        received = True
        return original(*args, **kwargs)

    gateway.get_model_result = read
    with pytest.raises(transport.ClaudexorModelError) as raised:
        client.chat([{"role": "user", "content": "hi"}], MODEL,
                    model_poll_control=lambda: "owner_cancelled" if received else None)
    assert raised.value.control_reason == "owner_cancelled"
    assert retained(root) == answer and not gateway.acks and gateway.closed == 1
    assert raised.value.model_result == answer
    assert raised.value.usage["claudexor"]["result_custody"]["retained_manifest_ref"]
    assert ledger(root)[-1]["state"] == "settled"
    monkeypatch.setattr(transport, "metadata_gateway", lambda *a, **kw: None)
    stats = inspect_route(drive_root=root, route=MODEL)["empirical"]
    assert (stats["accepted_calls"], stats["failed_calls"]) == ((0, 1) if answer is OVERLOADED else (1, 0))


def test_exact_response_bytes_are_retained_before_ack(setup):
    root, gateway, client = setup
    # Noncanonical whitespace, escaped Unicode and exponent spelling all survive.
    gateway.raw_result = (" \n" + json.dumps(result(), ensure_ascii=True, indent=3).replace("12.5", "1.25e1") + "\r\n").encode("utf-8")
    original = gateway.acknowledge_model_result

    def acknowledge(*args):
        assert retained(root, raw=True) == gateway.raw_result
        return original(*args)

    gateway.acknowledge_model_result = acknowledge
    answer, _ = client.chat([{"role": "user", "content": "hi"}], MODEL)
    assert answer == result()["message"]
    assert gateway.acks and retained(root, raw=True) == gateway.raw_result


@pytest.mark.parametrize("raw", [b"[]", b'{"value": NaN}', b'{"value": "\xff"}'])
def test_gateway_raw_result_still_validates_json_object_and_utf8(raw):
    gateway = object.__new__(ClaudexorGateway)
    gateway._request = lambda *_args, **_kwargs: raw
    ref = {"resourceId": "model-result", "sha256": "sha256:" + hashlib.sha256(raw).hexdigest(), "sizeBytes": len(raw)}
    with pytest.raises(ClaudexorUnavailable, match="Model"):
        gateway.get_model_result("op-0", expected_ref=ref, raw_bytes=True)


def test_gateway_raw_and_default_result_share_integrity_validation():
    gateway = object.__new__(ClaudexorGateway)
    raw = b' { "message" : "ok" }\r\n'
    gateway._request = lambda *_args, **_kwargs: raw
    ref = {"resourceId": "model-result", "sha256": "sha256:" + hashlib.sha256(raw).hexdigest(), "sizeBytes": len(raw)}
    assert gateway.get_model_result("op-0", expected_ref=ref) == {"message": "ok"}
    assert gateway.get_model_result("op-0", expected_ref=ref, raw_bytes=True) == raw
    with pytest.raises(ClaudexorUnavailable, match="size and SHA-256"):
        gateway.get_model_result("op-0", expected_ref={**ref, "sizeBytes": len(raw) + 1}, raw_bytes=True)


def test_missing_old_account_drops_the_continuation_without_claiming_a_reset(setup):
    root, gateway, client = setup
    message = result()["message"]
    message["nativeContinuation"]["route"] = {"source": "codex", "model": "exact-model"}
    gateway.results = [result(outcome="failed", problem={"code": "invalid_continuation", "message": "missing binding"}),
                       result()]
    gateway.dispatch = ["not_started", "response_received"]
    client.chat([message], MODEL)
    # No account identity was invented from an unbound continuation: the retry
    # simply stops replaying it.
    assert "nativeContinuation" not in gateway.uploads[1][0]["messages"][0]
    event = json.loads((root / "logs/events.jsonl").read_text().splitlines()[-1])
    assert event["routes"] == [{"old_route": {"source": "codex", "model": "exact-model"}, "new_route": {}}]


@pytest.mark.parametrize("phase", ["upload", "create"])
def test_daemon_read_timeout_repeats_only_before_create(setup, monkeypatch, phase):
    from ouroboros.loop_llm_call import call_llm_with_retry

    root, _gateway, client = setup
    sends, slept = [], []

    def fail(request):
        assert request.url.path == ("/v2/uploads" if phase == "upload" else "/v2/model-operations")
        sends.append(request.headers["Idempotency-Key"])
        raise httpx.ReadTimeout("Lost daemon reply", request=request)

    def connect():
        gateway = object.__new__(ClaudexorGateway)
        gateway._client = httpx.Client(base_url="http://daemon.test", transport=httpx.MockTransport(fail))
        gateway.operations = lambda **_kwargs: []
        if phase == "create":
            gateway.upload_model_request = lambda *_args, **_kwargs: REF
        return gateway

    # Built before the call, and a send window of 50 ms below: the window is checked right after the gateway is
    # obtained, and on Windows before Python 3.13 the monotonic clock moves in ticks of 15.6 ms, so a 10 ms window
    # could end, unsent, on one tick. Such an attempt is not the lost upload reply under test.
    ready = [connect() for _ in range(4)]
    monkeypatch.setattr(transport, "ensure_owned_gateway", lambda **_kwargs: ready.pop() if ready else connect())
    monkeypatch.setattr(transport, "llm_transport_timeout_sec", lambda _timeout: 0.05)
    monkeypatch.setattr(transport.time, "sleep", slept.append)
    usage = {}
    answer, _ = call_llm_with_retry(client, [{"role": "user", "content": "hello"}], MODEL, None, "high", 3,
                                  root / "logs", "task-one", 1, None, usage)
    assert answer is None
    rows = ledger(root)
    if phase == "upload":
        assert len(sends) == len(set(sends)) == len(rows) == 3
        assert len(slept) == 2 and all(0.75 * b <= s <= 1.25 * b for s, b in zip(slept, (4.0, 8.0)))
        assert {row["state"] for row in rows} == {"released"}
        assert usage["_last_llm_failure"]["operation_id"] == ""
        assert usage["_last_llm_error_kind"] == "transport_unavailable"
    else:
        assert len(rows) == len(set(sends)) == 1  # control re-POSTs retain the invocation key
        assert rows[0]["state"] == "unresolved"
        assert usage["_last_llm_error_kind"] == "provider_outcome_unknown"
        assert 4.0 not in slept and 8.0 not in slept


@pytest.mark.parametrize("served", [None, "other-model"])
def test_a_failed_operation_route_names_the_model_it_requested(setup, monkeypatch, served):
    """The engine's route of a failed operation may name no model (every Codex size refusal of 07.11 did). The loop's
    receipt then names the model this operation requested, so the refusing account binds and a measured numberless
    refusal bounds its window; a model the engine did name stays as named and binds nothing for this one. The error
    event keeps the engine's raw route."""
    from dataclasses import replace
    from ouroboros import capability_evidence as ce
    from ouroboros.context_anchor import record_refused_input
    from ouroboros.loop_llm_call import call_llm_with_retry
    from tests.test_context_fit_integration import _plan

    root, gateway, client = setup
    route = {**ROUTE, "model": served}
    gateway.results = [result(outcome="failed", route=route, problem={
        "code": "invalid_request", "message": "Codex model request was refused (HTTP 400).", "retryable": False,
        "context": {"httpStatus": 400, "vendorCode": "context_length_exceeded", "parameter": "input"}})]
    usage = {}
    answer, _ = call_llm_with_retry(client, [{"role": "user", "content": "hello"}], MODEL, None, "high", 3,
                                    root / "logs", "task-one", 1, None, usage)
    assert answer is None and usage["_model_route"] == {**ROUTE, "model": served or "exact-model"}
    events = [json.loads(line) for line in (root / "logs/events.jsonl").read_text().splitlines()]
    assert [event["observed_route"] for event in events if event.get("type") == "llm_api_error"] == [route]
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: root)
    auto = replace(_plan(), model=MODEL, provider="claudexor", route_fp="auto", window_witness_bound=False)
    record_refused_input(usage, auto, 900_000, measured=True)
    assert bool(ce._read(root).get("main_windows")) is (served is None)


@pytest.mark.parametrize("uploaded", [False, True])
def test_caller_control_before_create_proves_no_dispatch(setup, uploaded):
    """The control stands from the start, or arrives while the request is being uploaded."""
    root, gateway, client = setup
    with pytest.raises(transport.ClaudexorModelNotDispatched) as raised:
        client.chat([], MODEL,
                    model_poll_control=lambda: "owner_cancelled" if gateway.uploads or not uploaded else None)
    assert len(gateway.uploads) == gateway.closed == uploaded and not gateway.creates
    assert raised.value.physical_attempt_capture.state == "released"
    assert [row["state"] for row in ledger(root)] == ["released"]
    assert ua.usage_projection(root)["integrity_degraded"] is False


@pytest.mark.parametrize("phase", ["upload", "result", "ack"])
def test_async_cancellation_preserves_io_ownership_outside_polling(setup, monkeypatch, phase):
    root, gateway, client = setup
    entered, release, closed = Future(), threading.Event(), Future()
    if phase == "result":  # the caller leaves while the terminal result of a finished operation is being read
        gateway.results = [OVERLOADED]
    name = {"upload": "upload_model_request", "result": "get_model_result", "ack": "acknowledge_model_result"}[phase]
    original = getattr(gateway, name)
    original_close = gateway.close

    def blocked(*args, **kwargs):
        entered.set_result(None)
        release.wait()
        assert not closed.done()
        return original(*args, **kwargs)

    def close():
        original_close()
        closed.set_result(None)

    setattr(gateway, name, blocked)
    gateway.close = close

    async def run():
        task = asyncio.create_task(client.chat_async([], MODEL))
        try:
            # Witness the I/O owner directly, without another executor waiter or
            # a two-second performance requirement on request preparation.
            await asyncio.wrap_future(entered)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not closed.done()
        finally:
            task.cancel()
            release.set()  # also unblock the owner if the scenario fails
        await asyncio.wrap_future(closed)

    asyncio.run(asyncio.wait_for(run(), timeout=30))
    assert gateway.closed == 1
    if phase == "upload":
        assert not gateway.creates and ledger(root)[-1]["state"] == "released"
        assert ua.usage_projection(root)["integrity_degraded"] is False
    elif phase == "result":  # the late refusal is kept and counted; it is never adopted, priced or acknowledged
        from ouroboros.route_inspection import inspect_route

        row, = ledger(root)
        assert retained(root) == OVERLOADED and not gateway.acks
        assert row["state"] == "unresolved" and row.get("cost_usd") is None
        assert row.get("model_response") == {"outcome": "failed", "cause": "overload", "status": 503}
        monkeypatch.setattr(transport, "metadata_gateway", lambda *a, **kw: None)
        stats = inspect_route(drive_root=root, route=MODEL)["empirical"]
        assert (stats["accepted_calls"], stats["failed_calls"], stats["unresolved_calls"]) == (0, 1, 0)
        assert stats["failure_causes"] == [{"status": 503, "words": "overload", "count": 1}]
    else:
        assert retained(root) == result() and ledger(root)[-1]["state"] == "settled"


def test_async_cancellation_leaves_io_owner_to_cancel_and_close(setup, monkeypatch):
    root, gateway, client = setup
    entered, release, closed = Future(), threading.Event(), Future()
    gateway.pending = True
    original = gateway.get_model_operation
    original_close = gateway.close

    def read(*args, **kwargs):
        entered.set_result(None)
        release.wait()
        return original(*args, **kwargs)

    def close():
        original_close()
        closed.set_result(None)

    gateway.get_model_operation, gateway.close = read, close

    async def run():
        task = asyncio.create_task(client.chat_async([{"role": "user", "content": "hi"}], MODEL))
        try:
            await asyncio.wrap_future(entered)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not closed.done()
        finally:
            task.cancel()
            release.set()
        await asyncio.wrap_future(closed)

    asyncio.run(asyncio.wait_for(run(), timeout=30))
    assert gateway.cancels == [("op-0", "host_cancelled")]
    assert ledger(root)[-1]["state"] == "unresolved" and not gateway.acks
    from ouroboros.route_inspection import inspect_route

    monkeypatch.setattr(transport, "metadata_gateway", lambda *a, **kw: None)
    stats = inspect_route(drive_root=root, route=MODEL)["empirical"]
    assert (stats["accepted_calls"], stats["failed_calls"], stats["unresolved_calls"],
            stats["duration_samples"]) == (0, 0, 1, 0)


TURN = {"route": ROUTE, "format": "codex.turn.v1", "payload": {"turnState": "opaque-turn-state"}}
EARLIER = {"route": ROUTE, "format": "codex.turn.v1", "payload": {"turnState": "earlier-turn"}}


@pytest.fixture
def turn_engine(monkeypatch):
    """A serving engine whose strict request schema accepts the active-turn field."""
    monkeypatch.setattr(transport, "owned_engine_version",
                        lambda: transport.config.CLAUDEXOR_MODEL_TURN_STATE_MIN_VERSION)


@pytest.mark.parametrize("version,opted", [("3.10.4", True), ("3.10.3", False), ("", False)])
def test_active_turn_is_offered_only_where_the_request_schema_accepts_it(setup, monkeypatch, version, opted):
    _, gateway, client = setup
    monkeypatch.setattr(transport, "owned_engine_version", lambda: version)
    slot = transport.ModelTurnState()
    client.chat([{"role": "user", "content": "hi"}], MODEL, model_turn_state=slot)
    payload = gateway.uploads[-1][0]
    # Absent is the legacy stateless shape; explicit null opts into an empty turn.
    assert ("nativeContinuation" in payload) is opted
    assert payload.get("nativeContinuation") is None and slot.envelope is None


def test_request_carries_a_copy_of_the_slot_value(turn_engine):
    slot = transport.ModelTurnState(deepcopy(TURN))
    payload = transport._request({"source": "codex", "resolved_model": "exact-model"}, [], None,
                                 {"model_turn_state": slot})
    assert payload["nativeContinuation"] == TURN
    payload["nativeContinuation"]["payload"]["turnState"] = "mutated inside the frozen request"
    assert slot.envelope == TURN


def test_dispatched_result_replaces_the_slot_and_the_next_send_replays_it(setup, turn_engine):
    _, gateway, client = setup
    gateway.results = [{**result(), "nativeContinuation": deepcopy(TURN)} for _ in range(2)]
    gateway.dispatch = ["response_received"] * 2
    slot = transport.ModelTurnState()
    client.chat([{"role": "user", "content": "hi"}], MODEL, model_turn_state=slot)
    assert slot.envelope == TURN and gateway.uploads[0][0]["nativeContinuation"] is None
    client.chat([{"role": "user", "content": "hi"}], MODEL, model_turn_state=slot)
    assert gateway.uploads[-1][0]["nativeContinuation"] == TURN


def test_a_result_without_an_envelope_leaves_the_turn_stateless(setup, turn_engine):
    _, gateway, client = setup
    slot = transport.ModelTurnState(deepcopy(EARLIER))
    client.chat([{"role": "user", "content": "hi"}], MODEL, model_turn_state=slot)
    assert gateway.uploads[-1][0]["nativeContinuation"] == EARLIER and slot.envelope is None


@pytest.mark.parametrize("dispatch,outcome", [("not_started", "completed"), ("unknown", "unknown")])
def test_a_not_dispatched_or_unknown_outcome_never_touches_the_slot(setup, turn_engine, dispatch, outcome):
    _, gateway, client = setup
    gateway.results = [{**result(outcome=outcome), "nativeContinuation": deepcopy(TURN)}]
    gateway.dispatch = [dispatch]
    slot = transport.ModelTurnState(deepcopy(EARLIER))
    with pytest.raises(transport.ClaudexorModelError):
        client.chat([{"role": "user", "content": "hi"}], MODEL, model_turn_state=slot)
    assert slot.envelope == EARLIER


@pytest.mark.parametrize("method", ["chat", "chat_async"])
@pytest.mark.parametrize(("case", "stated"), [("stateless", True), ("message_continuation", False),
                                              ("turn_continuation", False), ("incomplete", False)])
def test_only_a_completed_reply_no_native_continuation_carries_is_stated_stateless(setup, turn_engine, case, stated,
                                                                                    method):
    """``claudexor.stateless_completed`` is the engine's proved ``completed`` result whose message and turn carry no
    native continuation; the finish stays unstated, so usability is unchanged. A native continuation (on the message or
    the turn) or an incomplete outcome states none, and only this provider's usage reaches the round's facts (#4028)."""
    from ouroboros.loop_llm_call import _replace_response_meta

    _, gateway, client = setup
    value = (result(outcome="incomplete", problem={"code": "provider_incomplete", "context": {
        "reason": "max_output_tokens"}}) if case == "incomplete" else result())
    if case != "message_continuation":
        value["message"].pop("nativeContinuation")
    if case == "turn_continuation":
        value["nativeContinuation"] = deepcopy(TURN)
    gateway.results = [value]
    call = (client.chat_async if method == "chat_async" else client.chat)(
        [{"role": "user", "content": "hi"}], MODEL, model_turn_state=transport.ModelTurnState())
    answer, usage = asyncio.run(call) if method == "chat_async" else call
    assert usage["claudexor"].get("stateless_completed", False) is stated and json.dumps(usage)
    assert usage.get("response_finish_reason") == ("length" if case == "incomplete" else None)
    facts = {}
    _replace_response_meta(facts, usage, answer)
    assert facts.get("stateless_completed", False) is stated
    assert facts["finish_reason_present"] is (case == "incomplete")
    _replace_response_meta(facts, {**usage, "provider": "openrouter"}, answer)
    assert "stateless_completed" not in facts


@pytest.mark.parametrize(("context", "admission", "round_fact"), [
    ({}, "incomplete", {}),
    ({"reason": None}, "incomplete", {"finish_reason": None}),
    ({"reason": "max_output_tokens"}, "length", {"finish_reason": "max_output_tokens"}),
    ({"reason": "engine_specific_cut"}, "incomplete", {"finish_reason_unrecognized": True}),
    ({"reason": "error"}, "incomplete", {"finish_reason": "error"}),
])
def test_an_incomplete_reply_keeps_the_engine_own_finish_fact(setup, turn_engine, context, admission, round_fact):
    """The engine's own typed reason for a cut reply is this round's finish fact, with its presence: a synthesized
    Chat label ("length", "incomplete") would lose both the exact reason and whether one was stated at all."""
    from ouroboros._usage_response import finish_reason_field
    from ouroboros.loop_llm_call import _replace_response_meta

    _, gateway, client = setup
    value = result(outcome="incomplete", problem={"code": "provider_incomplete", "context": dict(context)})
    value["message"].pop("nativeContinuation")
    gateway.results = [value]
    answer, usage = client.chat([{"role": "user", "content": "hi"}], MODEL,
                               model_turn_state=transport.ModelTurnState())
    assert usage["response_finish_reason"] == admission
    assert finish_reason_field(usage, answer) == round_fact
    facts = {}
    _replace_response_meta(facts, usage, answer)
    assert facts["finish_reason_present"] and facts["finish_reason"] == admission


def test_the_active_turn_token_never_reaches_usage_the_ledger_or_ordinary_logs(setup, turn_engine):
    root, gateway, client = setup
    gateway.results = [{**result(), "nativeContinuation": deepcopy(TURN)}]
    slot = transport.ModelTurnState()
    _, usage = client.chat([{"role": "user", "content": "hi"}], MODEL, model_turn_state=slot)
    assert slot.envelope == TURN and repr(slot) == "ModelTurnState(active=True)"
    token = TURN["payload"]["turnState"]
    assert token not in json.dumps(usage, default=str) and token not in json.dumps(ledger(root))
    assert all(token not in path.read_text(encoding="utf-8") for path in (root / "logs").glob("*.jsonl"))


DENIAL_PROBLEM = {"code": "provider_failed", "message": "Synthetic refusal text.", "retryable": False,
                  "context": {"vendorCode": "cyber_policy"}}  # shape of Claudexor run 44417855654, case 697/legacy-failure


def _chat_once(client, method="chat"):
    value = getattr(client, method)([{"role": "user", "content": "synthetic request"}], MODEL, model_role="main", timeout=2)
    return asyncio.run(value) if method == "chat_async" else value


@pytest.mark.parametrize("method", ["chat", "chat_async"])
@pytest.mark.parametrize("code", ["provider_failed", "provider_content_refused"])
def test_a_settled_codex_content_policy_denial_ends_its_call_with_custody_intact(setup, monkeypatch, method, code):
    from ouroboros import llm_substitution

    root, gateway, client = setup
    problem = {**deepcopy(DENIAL_PROBLEM), "code": code}
    gateway.results = [{**result(outcome="failed", problem=problem), "message": None}, result()]
    gateway.dispatch = ["response_received"] * 2
    spied = []
    monkeypatch.setattr(llm_substitution.AccountRotation, "refused_call",
                        lambda self, *a, **k: spied.append("rotation") or True)
    monkeypatch.setattr(llm_substitution, "remember_failed_profile", lambda *a, **k: spied.append("penalty"))
    admitted = []
    monkeypatch.setattr(transport.SubstitutionBudget, "admit", lambda self, *a, **k: admitted.append(True) or False)
    with pytest.raises(transport.ClaudexorModelError) as raised:
        _chat_once(client, method)
    error = raised.value
    assert error.content_policy_denial is True and transport.codex_content_policy_denial(error)
    assert error.code == code and error.problem == problem
    assert error.physical_attempt_capture.state == "settled" and not admitted
    assert error.display_message == transport.CODEX_CONTENT_POLICY_DISPLAY
    assert "cyber_policy" not in error.display_message and "Synthetic" not in error.display_message
    assert not spied  # no rotation, no account penalty
    assert len(gateway.uploads) == len(gateway.creates) == len(gateway.acks) == 1
    assert error.usage["claudexor"]["result_custody"]["state"] == "acknowledged"
    rows = ledger(root)
    assert len(rows) == 1 and rows[0]["state"] == "settled"  # settled billing keeps its row


@pytest.mark.parametrize("problem,route,dispatch", [
    pytest.param({**DENIAL_PROBLEM, "context": {"vendorCode": "server_overloaded"}}, None, "response_received", id="ordinary-overload"),
    pytest.param({**DENIAL_PROBLEM, "retryable": True}, None, "response_received", id="retryable"),
    pytest.param({**DENIAL_PROBLEM, "context": {"vendorCode": " cyber_policy"}}, None, "response_received", id="padded-code"),
    pytest.param({**DENIAL_PROBLEM, "context": {"vendorCode": "CYBER_POLICY"}}, None, "response_received", id="other-case"),
    pytest.param({**DENIAL_PROBLEM, "code": "invalid_request"}, None, "response_received", id="other-wrapper-code"),
    pytest.param({**DENIAL_PROBLEM, "code": "provider_content_refused", "context": {"vendorCode": "server_overloaded"}}, None, "response_received", id="different-vendor-typed-code"),
    pytest.param(DENIAL_PROBLEM, {**ROUTE, "source": "other"}, "response_received", id="not-codex"),
    pytest.param(DENIAL_PROBLEM, None, "unknown", id="outcome-unknown"),
])
def test_only_the_exact_received_typed_denial_is_a_denial(setup, problem, route, dispatch):
    root, gateway, client = setup
    gateway.results = [result(outcome="failed", problem=deepcopy(problem), route=route) for _ in range(12)]
    gateway.dispatch = [dispatch] * 12
    with pytest.raises(transport.ClaudexorModelError) as raised:
        _chat_once(client)
    assert getattr(raised.value, "content_policy_denial", False) is False


def test_a_control_interruption_after_receipt_outranks_the_denial(setup, monkeypatch):
    root, gateway, client = setup
    gateway.results = [result(outcome="failed", problem=deepcopy(DENIAL_PROBLEM)), result()]
    gateway.dispatch = ["response_received"] * 2
    acknowledged = []
    acknowledge, check = transport._ModelInvocation.acknowledge, transport._ModelInvocation.check_control
    monkeypatch.setattr(transport._ModelInvocation, "acknowledge", lambda self: acknowledged.append(1) or acknowledge(self))

    def interrupted(self, *args, **kwargs):  # Stop/Pause arrives between settlement and the verdict
        if acknowledged:
            raise transport.ClaudexorModelError(
                {"code": "model_operation_interrupted", "message": "Stopped", "context": {"control_reason": "cancelled"}},
                model_role=self.role, operation_id=self.operation_id)
        return check(self, *args, **kwargs)

    monkeypatch.setattr(transport._ModelInvocation, "check_control", interrupted)
    with pytest.raises(transport.ClaudexorModelError) as raised:
        _chat_once(client)
    assert raised.value.code == "model_operation_interrupted" and not raised.value.content_policy_denial
    assert raised.value.model_result["outcome"] == "failed"
    assert len(gateway.creates) == len(gateway.acks) == 1  # one send, ACKed once, no denial raised


def test_admission_is_still_asked_for_an_ordinary_answer(setup, monkeypatch):
    root, gateway, client = setup
    admitted = []
    monkeypatch.setattr(transport.SubstitutionBudget, "admit", lambda self, *a, **k: admitted.append(1) or False)
    _chat_once(client)
    assert admitted == [1]


@pytest.mark.parametrize("code,received,retryable,status,expected", [
    ("server_error", True, True, 0, "provider_transient"),
    ("server_is_overloaded", True, True, 503, "provider_transient"),
    ("server_error", False, True, 0, "provider_error"),
    ("server_is_overloaded", True, False, 0, "provider_error"),
    ("server_error", True, True, 401, "auth_error"),
    ("vendor_other", True, True, 0, "provider_error"),
])
def test_typed_server_retry_requires_a_received_claudexor_reply(code, received, retryable, status, expected):
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.loop_llm_call import classify_llm_exception

    error = ClaudexorModelError({"code": "provider_failed", "message": "The request ended (server_error).",
                                "retryable": retryable, "context": {"vendorCode": code, "httpStatus": status}})
    if received:
        error.provider_response_received = True
    classified = classify_llm_exception(error)
    assert classified.kind == expected
    if expected == "provider_transient":
        assert classified.retry_same_request and classified.provider_code == code
