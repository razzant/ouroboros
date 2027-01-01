"""Subscription model calls retain ordinary LLM, physical ledger and result custody."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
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
from tests._native_model_testing import tracked_round as tracked_round
from tests._native_model_testing import main_call as main_call, live_wait as live_wait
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
    (None, "chat"), (None, "remote"), ("", "chat"), ("account-b", "vision_query")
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
        _, usage = value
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
    assert len(gateway.creates) == 1 and gateway.creates == gateway.lookups
    assert len(gateway.accepted_operations) == 1 and len(usage["ledger_attempt_ids"]) == 1
    assert [row["state"] for row in ledger(root)] == ["settled"]


@pytest.mark.parametrize("origin", ["lookup", "create"])
@pytest.mark.parametrize("partial", [{}, {"dispatch": {"state": "not_started"}}, {"state": "new_state"}])
def test_lookup_without_a_known_state_joins_by_id(setup, monkeypatch, partial, origin):
    root, gateway, client = setup
    gateway.lose_create = origin == "lookup"
    method = f"{origin}_model_operation"
    send = getattr(gateway, method)

    def incomplete(*args, **kwargs):
        return {"id": send(*args, **kwargs)["id"], **partial}

    monkeypatch.setattr(gateway, method, incomplete)
    assert client.chat([], MODEL)[0] == result()["message"]
    assert gateway.reads == ["op-0"] and len(gateway.creates) == 1
    assert [row["state"] for row in ledger(root)] == ["settled"]


@pytest.mark.parametrize("partial", [{}, {"state": ""}, {"state": "new_state"}, {"state": []}])
def test_unknown_status_by_id_leaves_only_the_original_operation_recoverable(
        tracked_round, engine_clock, monkeypatch, partial):
    ctx, gateway, *_ = tracked_round
    gateway.pending = True
    admission = {"client": "example", "harnessId": "codex", "profileId": "profile", "payerId": "payer"}

    def incomplete(operation_id, **kwargs):
        gateway.reads.append(operation_id)
        assert len(gateway.reads) == 1, "a malformed GET must not keep the sender polling"
        return {"id": operation_id, "dispatch": {"state": "not_started", "creditAdmission": admission}, **partial}

    with monkeypatch.context() as broken:
        broken.setattr(gateway, "get_model_operation", incomplete)
        with pytest.raises(transport.ClaudexorModelError) as caught:
            ctx.llm.chat([], MODEL)
    assert caught.value.code == "model_outcome_unknown" and caught.value.same_operation_recoverable
    assert caught.value.operation_id == "op-0" and not caught.value.dispatch_not_started
    assert caught.value.new_generation_forbidden
    assert gateway.reads == ["op-0"] and len(gateway.creates) == 1 and not gateway.acks
    row, = ledger(ctx.drive_root)
    assert row["state"] == "unresolved" and row["credit_admissions"] == [admission]
    gateway.pending = False
    assert transport.recover_model_attempt(ctx.drive_root, row, gateway_factory=lambda: gateway)[0] == "settled"
    assert gateway.reads == ["op-0", "op-0"] and not gateway.lookups and len(gateway.creates) == 1


@pytest.fixture
def engine_clock(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from ouroboros import deadline_utils, model_wait

    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda delay: setattr(clock, "now", clock.now + delay)
    start = datetime.now(timezone.utc)
    clock.end = start.timestamp() + 10
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: start + timedelta(seconds=clock.now))
    monkeypatch.setattr(model_wait, "monotonic_now", lambda *_: clock.now)
    monkeypatch.setattr(transport, "time", clock)
    monkeypatch.setattr(transport.config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.25)
    return clock


@pytest.mark.parametrize("accepted", [True, False])
@pytest.mark.parametrize("when", ["backoff", "admission"])
def test_expired_descriptor_after_lookup_miss_rechecks_the_key(tracked_round, engine_clock, monkeypatch, accepted, when):
    from ouroboros.gateways.claudexor import DaemonEndpoint
    from ouroboros.gateways.claudexor_metadata import descriptor_stamp

    ctx, gateway, *_ = tracked_round
    descriptor = ctx.drive_root / "control-api.json"
    monkeypatch.setattr(Gateway, "store_identity", ClaudexorGateway.store_identity, raising=False)
    other = Gateway()

    def publish(client, generation):
        descriptor.write_text(generation, encoding="utf-8")
        client._endpoint = DaemonEndpoint("127.0.0.1", 1, "fixture", str(descriptor), descriptor_stamp(descriptor))
        client._store_identity = "store-a"

    def restart(seconds):
        if not hasattr(other, "_endpoint"):
            publish(other, "replacement")
            if accepted:  # The original POST committed between the miss and restart.
                other.accepted_operations[gateway.creates[0]] = 0
        engine_clock.now += seconds

    def busy(ref, *, idempotency_key, **kw):
        gateway.creates.append(idempotency_key)
        raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)

    publish(gateway, "old")
    monkeypatch.setattr(gateway, "create_model_operation", busy)
    if when == "backoff":
        monkeypatch.setattr(engine_clock, "sleep", restart)
    else:
        admit = transport.claudexor_credit_dispatch.admit_raw_create

        def replace_after_check(call):
            admit(call)
            if call.posted:
                restart(0)

        monkeypatch.setattr(transport.claudexor_credit_dispatch, "admit_raw_create", replace_after_check)
    monkeypatch.setattr(transport, "read_owned_gateway", lambda **_: other)
    answer, _ = ctx.llm.chat([], MODEL, caller_deadline_ts=engine_clock.end + 10)
    assert answer == result()["message"] and not gateway.store_identity
    assert other.lookups == gateway.lookups == gateway.creates
    assert other.creates == ([] if accepted else gateway.creates)
    assert len(other.accepted_operations) == 1 and ledger(ctx.drive_root)[0]["state"] == "settled"


@pytest.mark.parametrize("when", ["opening", "admission", "legacy_replay"])
def test_stale_descriptor_is_not_a_legacy_store(setup, engine_clock, monkeypatch, when):
    from ouroboros.gateways.claudexor import DaemonEndpoint
    from ouroboros.gateways.claudexor_metadata import descriptor_stamp

    root, gateway, client = setup
    path = root / "descriptor"
    path.parent.mkdir(exist_ok=True)
    path.write_text("first")
    gateway._endpoint = DaemonEndpoint("127.0.0.1", 1, "token", str(path), descriptor_stamp(path))
    gateway._store_identity = "" if when == "legacy_replay" else "original"
    monkeypatch.setattr(Gateway, "store_identity", ClaudexorGateway.store_identity, raising=False)
    admit = transport.claudexor_credit_dispatch.admit_raw_create

    def rotate(call):
        admit(call)
        if when == "admission" or call.posted:
            path.write_text("replacement")

    def busy(*args, **kwargs):
        gateway.creates.append(kwargs["idempotency_key"])
        raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)

    monkeypatch.setattr(gateway, "create_model_operation", busy)
    monkeypatch.setattr(transport.claudexor_credit_dispatch, "admit_raw_create", rotate)
    if when == "opening":
        path.unlink()
    with pytest.raises(transport.ClaudexorModelError) as caught:
        client.chat([], MODEL, caller_deadline_ts=engine_clock.end, timeout=1)
    assert caught.value.code in {"model_operation_interrupted", "model_outcome_unknown", "daemon_descriptor_changed"}
    assert len(gateway.creates) == int(when == "legacy_replay")
    if when == "opening":
        assert not gateway.uploads


def test_descriptor_replaced_during_discovery_never_receives_the_lookup(setup, engine_clock, monkeypatch):
    _, gateway, client = setup
    gateway.store_identity = "original"
    gateway.lose_create = True
    other = Gateway()
    other.store_identity = "original"
    other.accepted_operations = gateway.accepted_operations
    read = gateway.operations

    def catalog(**kwargs):
        rows = read(**kwargs)
        if gateway.creates:
            gateway.store_identity = ""
        return rows

    monkeypatch.setattr(gateway, "operations", catalog)
    monkeypatch.setattr(transport, "read_owned_gateway", lambda **_: other)
    answer, _ = client.chat([], MODEL, caller_deadline_ts=engine_clock.end)
    assert answer == result()["message"]
    assert other.lookups == gateway.creates and len(gateway.creates) == 1
    assert not gateway.lookups and not other.creates


@pytest.mark.parametrize("status", [409, 413, 429])
def test_create_refusal_survives_a_key_miss_as_unknown(setup, monkeypatch, status):
    root, gateway, client = setup
    code, message = f"refused_{status}", "The engine refused this upload"

    def refuse(*args, **kwargs):
        raise ClaudexorUnavailable(code, message, status_code=status)

    monkeypatch.setattr(gateway, "create_model_operation", refuse)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        client.chat([], MODEL)
    error = caught.value
    assert error.code == "model_outcome_unknown" and error.new_generation_forbidden and not error.status_code
    assert error.problem["code"] == code and code in error.display_message and message in str(error)
    assert len(gateway.lookups) == 1 and ledger(root)[0]["state"] == "unresolved"


@pytest.mark.parametrize("code", ["daemon_busy", "daemon_unreachable"])
def test_lookup_misses_tell_the_waiting_chat_once(tracked_round, engine_clock, monkeypatch, code):
    from ouroboros import reply_wait
    from tests.test_reply_wait import PRIVATE, QUESTION

    ctx, gateway, owner, *_ = tracked_round
    owner.task.update(origin_message_ref=QUESTION, metadata={"origin_message_ref": QUESTION})
    owner.reply_wait.chat = PRIVATE
    engine_clock.time = engine_clock.monotonic
    monkeypatch.setattr(reply_wait, "time", engine_clock)
    heard, create = [], gateway.create_model_operation
    owner.reply_wait.emit_progress = lambda text, **kw: heard.append((engine_clock.now, text))

    def delayed(*args, **kwargs):
        if engine_clock.now < 600:
            raise ClaudexorUnavailable(code, "waiting", status_code=503 if code == "daemon_busy" else 0)
        return create(*args, **kwargs)

    monkeypatch.setattr(gateway, "create_model_operation", delayed)
    answer, _ = ctx.llm.chat([], MODEL)
    assert answer == result()["message"] and len(gateway.creates) == 1
    assert [when for when, _ in heard] == [60.0]
    assert "may already have" in heard[0][1]


def test_accepted_operation_never_moves_to_another_store(setup, engine_clock, monkeypatch):
    root, gateway, client = setup
    gateway.store_identity = "original"
    gateway.pending = gateway.read_error = True
    other = Gateway()
    other.store_identity = "another"
    other.pending = True
    monkeypatch.setattr(transport, "read_owned_gateway", lambda **_: other)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        client.chat([], MODEL, model_poll_control=lambda: "cancelled" if engine_clock.now >= 2 else None)
    assert not (other.reads or other.cancels or other.lookups or other.creates)
    assert caught.value.code == "model_outcome_unknown" and caught.value.same_operation_recoverable
    assert caught.value.operation_id == "op-0" and other.closed == 1
    assert ledger(root)[0]["state"] == "unresolved"


@pytest.mark.parametrize("rotation", ["before_get", "before_download", "before_ack"])
def test_terminal_reader_keeps_the_store_of_an_interrupted_operation(setup, rotation):
    root, gateway, client = setup
    gateway.store_identity = "original"
    gateway.pending = True
    with pytest.raises(transport.ClaudexorModelError):
        client.chat([], MODEL, model_poll_control=lambda: "cancelled" if gateway.creates else None)
    row = ledger(root)[0]
    other = Gateway()
    other.store_identity = "another" if rotation == "before_get" else "original"

    def rotate_after(read):
        def rotated(*args, **kwargs):
            data = read(*args, **kwargs)
            other.store_identity = ""
            return data
        return rotated

    if rotation == "before_download":
        other.get_model_operation = rotate_after(other.get_model_operation)
        other.get_model_result = lambda *a, **k: pytest.fail("expired descriptor received the download")
    if rotation == "before_ack":
        other.get_model_result = rotate_after(other.get_model_result)
        assert transport.recover_model_attempt(root, row, gateway_factory=lambda: other)[0] == "settled"
    else:
        with pytest.raises(ClaudexorUnavailable) as exc:
            transport.recover_model_attempt(root, row, gateway_factory=lambda: other)
        assert exc.value.code == "model_engine_replaced"
    assert not other.acks and other.reads == ([] if rotation == "before_get" else ["op-0"])
    gateway.pending = False
    assert transport.recover_model_attempt(root, row, gateway_factory=lambda: gateway)[0] == "settled"


def test_managed_remote_replacement_is_a_recoverable_unknown(tracked_round, engine_clock, monkeypatch):
    ctx, gateway, *_ = tracked_round
    gateway.pending = gateway.read_error = True
    gateway.engine_ref = {"kind": "remote", "connection": "remote-a", "store": "original"}
    gateway.store_identity = "original"

    def replaced(*args, **kwargs):
        raise ClaudexorUnavailable("remote_engine_changed", "A different store answered")

    monkeypatch.setattr("ouroboros.remote_engines.bound_gateway", replaced)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        ctx.llm.chat([], MODEL, model_poll_control=lambda: "cancelled" if engine_clock.now >= 10 else None)
    assert caught.value.code == "model_outcome_unknown" and caught.value.same_operation_recoverable
    assert not gateway.cancels and gateway.reads == ["op-0"]


@pytest.mark.parametrize("status,code", [(404, "model_operation_not_found"), (410, "gone")])
def test_managed_missing_operation_ends_without_a_new_generation(tracked_round, engine_clock, monkeypatch, status, code):
    ctx, gateway, *_ = tracked_round
    gateway.pending = True

    def missing(operation_id, **kwargs):
        gateway.reads.append(operation_id)
        raise ClaudexorUnavailable(code, "operation absent", status_code=status)

    monkeypatch.setattr(gateway, "get_model_operation", missing)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        ctx.llm.chat([], MODEL, caller_deadline_ts=engine_clock.end)
    assert gateway.reads == ["op-0"] and len(gateway.creates) == 1
    assert caught.value.code == "model_outcome_unknown" and caught.value.new_generation_forbidden
    assert not caught.value.same_operation_recoverable
    assert ledger(ctx.drive_root)[0]["state"] == "unresolved"


def test_replay_validation_cannot_release_a_lost_first_create(setup, engine_clock, monkeypatch):
    root, gateway, client = setup
    gateway.operation_catalog = [{"method": "POST", "path": "/v2/model-operations"}]

    def send(*args, idempotency_key, **kwargs):
        gateway.creates.append(idempotency_key)
        if len(gateway.creates) == 1:
            raise ClaudexorUnavailable("daemon_unreachable", "reply lost")
        raise ClaudexorUnavailable("model_request_invalid", "new validation", status_code=400)

    monkeypatch.setattr(gateway, "create_model_operation", send)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        client.chat([], MODEL, caller_deadline_ts=engine_clock.end)
    assert len(gateway.creates) == 2 and len(set(gateway.creates)) == 1
    assert caught.value.code == "model_outcome_unknown" and caught.value.new_generation_forbidden
    assert ledger(root)[0]["state"] == "unresolved"


@pytest.mark.parametrize("clock", ["calendar", "execution", "dispatch_only"])
def test_rejoin_obeys_hard_clocks_without_task_wait(setup, engine_clock, monkeypatch, clock):
    root, gateway, client = setup
    attempts, create = [], gateway.create_model_operation

    def slow(*args, **kwargs):
        attempts.append(engine_clock.now)
        if len(attempts) == 1:
            engine_clock.now = 9.9
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        return create(*args, **kwargs)

    monkeypatch.setattr(gateway, "create_model_operation", slow)
    if clock == "dispatch_only":
        answer, _ = client.chat([], MODEL, caller_dispatch_deadline_ts=engine_clock.end)
        assert answer == result()["message"] and len(attempts) == 2
        return
    bounds = {"caller_deadline_ts": engine_clock.end} if clock == "calendar" else {"caller_execution_deadline": 10}
    with pytest.raises(transport.ClaudexorModelError) as caught:
        client.chat([], MODEL, **bounds)
    assert caught.value.control_reason in {"deadline", "execution_deadline"}
    assert attempts == [0] and ledger(root)[0]["state"] == "unresolved"


@pytest.mark.parametrize("reason", ["deadline", "execution_deadline", "absolute_ceiling"])
def test_timeout_hands_cancel_and_late_answer_to_reconciliation(setup, engine_clock, monkeypatch, reason):
    from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage

    root, gateway, client = setup
    gateway.store_identity, gateway.pending = "original", True
    gateway.results = [result(knowledge="exact", cash=0.4)]
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        client.chat([], MODEL, model_poll_control=lambda: reason if gateway.creates else None)
    assert caught.value.control_reason == reason and not gateway.cancels
    assert caught.value.problem["context"]["cancellation"] == "unconfirmed"
    assert ledger(root)[0]["interruption_cause"] == "host_timeout"
    gateway.store_identity = "different"
    reconcile_abandoned_usage(root)
    assert not gateway.cancels and not gateway.reads
    gateway.store_identity = "original"
    reconcile_abandoned_usage(root)
    reconcile_abandoned_usage(root)
    assert gateway.cancels == [("op-0", "host_cancelled")]
    gateway.pending = False
    reconcile_abandoned_usage(root)
    assert len(gateway.creates) == len(gateway.cancels) == len(gateway.acks) == 1
    assert ledger(root)[0]["cost_usd"] == 0.4


@pytest.mark.parametrize("owner_deadline", ["task", "execution", "ceiling"])
def test_owner_time_left_reaches_reopen_status_and_download(main_call, engine_clock, monkeypatch, owner_deadline):
    from datetime import datetime, timezone

    ctx, gateway, owner, *_ = main_call
    if owner_deadline == "task":
        owner.task["deadline_at"] = datetime.fromtimestamp(engine_clock.end, timezone.utc).isoformat()
    elif owner_deadline == "ceiling":
        monkeypatch.setattr(owner, "execution_window_remaining", lambda: 10 - engine_clock.now)
    gateway.store_identity, gateway.pending = "original", True
    other = Gateway()
    other.store_identity = "original"
    bounds = []

    def bounded(fn, elapsed):
        def invoke(*args, timeout_sec=None, **kwargs):
            bounds.append(timeout_sec)
            engine_clock.now += elapsed
            return fn(*args, **kwargs)
        return invoke

    def replace_after_create(*args, **kwargs):
        gateway.store_identity = ""
        engine_clock.now = 8.75
        return gateway.detail(0)

    monkeypatch.setattr(gateway, "create_model_operation", replace_after_create)
    monkeypatch.setattr(transport, "read_owned_gateway", bounded(lambda: other, 0.25))
    monkeypatch.setattr(other, "get_model_operation", bounded(other.get_model_operation, 0.25))
    monkeypatch.setattr(other, "get_model_result", bounded(other.get_model_result, 0.25))
    monkeypatch.setattr(other, "acknowledge_model_result", bounded(other.acknowledge_model_result, 0))
    options = {"caller_execution_deadline": 10} if owner_deadline == "execution" else {}
    answer, _ = ctx.llm.chat([], MODEL, caller_dispatch_deadline_ts=engine_clock.end - 5, **options)
    assert answer == result()["message"] and bounds == pytest.approx([1, .75, .5, .25])


@pytest.mark.parametrize("phase", ["upload", "catalog", "reopen"])
def test_slow_descriptor_check_spends_the_callers_window(setup, engine_clock, monkeypatch, phase):
    _, gateway, client = setup
    gateway.store_identity = "original"
    gateway.lose_create = phase != "upload"
    same, bounds = transport.same_operation_store, []

    def check(current, store):
        if not bounds and (bool(gateway.creates) or phase == "upload"):
            engine_clock.now += 2.5
            if phase == "reopen":
                gateway.store_identity = ""
        return same(current, store)

    def upload(*args, remaining, **kwargs):
        bounds.append(remaining())
        return Gateway.upload_model_request(gateway, *args, **kwargs)

    def catalog(*, timeout_sec):
        if gateway.creates:
            bounds.append(timeout_sec)
        return gateway.operation_catalog

    def reopen(*, timeout_sec):
        bounds.append(timeout_sec)
        other = Gateway()
        other.store_identity, other.accepted_operations = "original", gateway.accepted_operations
        return other

    monkeypatch.setattr(transport, "same_operation_store", check)
    monkeypatch.setattr(transport, "read_owned_gateway", reopen)
    monkeypatch.setattr(gateway, "operations", catalog)
    if phase == "upload":
        monkeypatch.setattr(gateway, "upload_model_request", upload)
    assert client.chat([], MODEL, caller_deadline_ts=engine_clock.end)[0] == result()["message"]
    assert bounds == pytest.approx([7.5])


@pytest.mark.parametrize("phase", ["replay", "cancel", "stop", "pause", "expired"])
def test_control_posts_share_the_hard_window(setup, engine_clock, monkeypatch, phase):
    from ouroboros._usage_open_sets import expired_model_call

    monkeypatch.setattr("ouroboros.claudexor_model_recovery.time", engine_clock)
    root, gateway, client = setup
    bounds = []

    def post(*args, timeout_sec=60, **kwargs):
        bounds.append(timeout_sec)
        engine_clock.now += 9.5 if phase == "replay" and len(bounds) == 1 else timeout_sec
        raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)

    def read(*args, timeout_sec):
        engine_clock.now += timeout_sec if phase == "expired" else 9.25
        return gateway.detail(0)

    if phase == "replay":
        monkeypatch.setattr(gateway, "create_model_operation", post)
    else:
        gateway.pending = True
        monkeypatch.setattr(gateway, "get_model_operation", read)
        monkeypatch.setattr(gateway, "cancel_model_operation", post)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        client.chat([], MODEL, caller_deadline_ts=engine_clock.end,
                    model_poll_control=lambda: ("owner_pause" if phase == "pause" else "cancelled")
                    if phase in ("stop", "pause") and gateway.creates or phase == "cancel" and engine_clock.now >= 9 else None)
    if phase in ("stop", "pause"):
        assert bounds == [2] and caught.value.cancel_pending
        assert expired_model_call(ledger(root)[0]) is (phase == "stop")
        assert gateway.closed == 1
        return
    assert engine_clock.now == 10
    assert bounds == {"replay": [10, 0.25], "cancel": [0.5], "expired": []}[phase]
    if phase != "replay":
        assert caught.value.problem["context"]["cancellation"] == "unconfirmed"
    assert ledger(root)[0]["state"] == "unresolved"


@pytest.mark.parametrize("phase", ["status", "result", "cancel"])
@pytest.mark.parametrize("same_store", [True, False])
def test_bound_operation_checks_the_descriptor_before_io(setup, engine_clock, monkeypatch, phase, same_store):
    root, gateway, client = setup
    other = Gateway()
    gateway.store_identity = "original"
    other.store_identity = "original" if same_store else "another"
    gateway.pending = phase in {"status", "cancel"}
    handshakes = []
    monkeypatch.setattr(transport, "read_owned_gateway", lambda **kw: handshakes.append(kw) or other)
    create = gateway.create_model_operation

    def accept(*args, **kwargs):
        detail = create(*args, **kwargs)
        gateway.store_identity = ""
        return detail

    monkeypatch.setattr(gateway, "create_model_operation", accept)
    monkeypatch.setattr(gateway, "get_model_result", lambda *a, **kw: pytest.fail("expired descriptor"))
    def call():
        return client.chat([], MODEL, caller_deadline_ts=engine_clock.end,
                           model_poll_control=lambda: "cancelled" if phase == "cancel" and gateway.creates else None)

    if phase == "cancel" or not same_store:
        with pytest.raises(transport.ClaudexorModelError) as caught:
            call()
        if phase == "cancel":
            assert caught.value.problem["context"]["cancellation"] == "unconfirmed"
            assert not handshakes and caught.value.cancel_pending and not other.cancels
            from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage
            other.pending = True
            monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: other)
            reconcile_abandoned_usage(root)
            assert other.cancels == ([("op-0", "host_cancelled")] if same_store else [])
        else:
            assert caught.value.same_operation_recoverable
        assert ledger(root)[0]["state"] == "unresolved"
    else:
        assert call()[0] == result()["message"]
        assert bool(other.acks) == same_store
    assert not (gateway.reads or gateway.cancels or gateway.acks or other.creates)
    assert len(gateway.creates) == 1 and len(handshakes) == int(phase != "cancel")
    if not same_store:
        assert not (other.reads or other.cancels or other.acks)


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("remaining", [None, 600, 1])
def test_ack_never_reopens_a_stale_gateway(setup, engine_clock, monkeypatch, remote, remaining):
    root, gateway, client = setup
    gateway.store_identity = "original"
    if remote:
        gateway.engine_ref = {"kind": "remote", "connection": "one", "store": "original"}
    download = gateway.get_model_result

    def forbidden(*args, **kwargs):
        pytest.fail("ACK must not open or refresh a gateway")

    def rotate(*args, **kwargs):
        reply = download(*args, **kwargs)
        gateway.store_identity = ""
        monkeypatch.setattr(transport, "ensure_owned_gateway", forbidden)
        monkeypatch.setattr(transport, "read_owned_gateway", forbidden)
        monkeypatch.setattr("ouroboros.remote_engines.bound_gateway", forbidden)
        return reply

    monkeypatch.setattr(gateway, "get_model_result", rotate)
    answer, usage = client.chat([], MODEL, caller_execution_deadline=remaining)
    assert answer["content"] == result()["message"]["content"] and retained(root) == result()
    if remote:
        assert answer["nativeContinuation"]["route"][transport.CONTINUATION_ENGINE_KEY][3] == "original"
    custody = usage["claudexor"]["result_custody"]
    assert custody["state"] == "pending" and custody["reason"] == "daemon_descriptor_changed"
    assert custody["retained_manifest_ref"] and custody["operation_id"] == "op-0" and custody["response_ref"] == REF
    assert len(gateway.creates) == 1 and not gateway.acks and ledger(root)[0]["state"] == "settled"


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("stale", [False, True])
def test_ack_uses_only_the_time_left_after_the_store_check(setup, engine_clock, monkeypatch, remote, stale):
    root, gateway, client = setup
    gateway.store_identity = "original"
    if remote:
        gateway.engine_ref = {"kind": "remote", "connection": "one", "store": "original"}
    download, check = gateway.get_model_result, transport.same_operation_store
    acknowledge = gateway.acknowledge_model_result
    bounds = []

    def slow_check(client, store):
        engine_clock.now += 1.7
        if stale:
            client.store_identity = ""
        return check(client, store)

    def read(*args, **kwargs):
        reply = download(*args, **kwargs)
        engine_clock.now = 7  # three seconds left before the descriptor check
        monkeypatch.setattr(transport, "same_operation_store", slow_check)
        return reply

    def slow_reopen(*args, timeout_sec, **kwargs):
        engine_clock.now += timeout_sec

    def post(*args, timeout_sec):
        bounds.append(timeout_sec)
        return acknowledge(*args, timeout_sec=timeout_sec)

    monkeypatch.setattr(gateway, "get_model_result", read)
    monkeypatch.setattr(gateway, "acknowledge_model_result", post)
    monkeypatch.setattr(transport, "read_owned_gateway", slow_reopen)
    monkeypatch.setattr("ouroboros.remote_engines.bound_gateway", slow_reopen)
    monkeypatch.setattr("ouroboros.claudexor_model_recovery.time", engine_clock)
    answer, usage = client.chat([], MODEL, caller_execution_deadline=10)
    assert answer["content"] == result()["message"]["content"] and retained(root) == result()
    assert engine_clock.now == pytest.approx(8.7) and len(gateway.creates) == 1
    custody = usage["claudexor"]["result_custody"]
    if stale:
        assert custody["state"] == "pending" and custody["reason"] == "daemon_descriptor_changed"
        assert not bounds and not gateway.acks
    else:
        assert custody["state"] == "acknowledged" and gateway.acks == [("op-0", REF["sha256"])]
        assert bounds == pytest.approx([1.3])


@pytest.mark.parametrize("same_store", [True, False])
@pytest.mark.parametrize("discarded", [True, False])
def test_expired_download_ack_is_bounded_on_the_original_store(setup, engine_clock, monkeypatch, same_store, discarded):
    from tests._native_model_testing import substituted
    from tests.test_model_substitution_rail import events

    root, gateway, client = setup
    if discarded:
        gateway.results = [substituted()]
    gateway.store_identity = "original"
    download = gateway.get_model_result
    acks = []

    def expire(*args, **kwargs):
        reply = download(*args, **kwargs)
        engine_clock.now = 11
        if not same_store:
            gateway.store_identity = "replacement"
        return reply

    def acknowledge(op, digest, *, timeout_sec):
        acks.append((op, digest, timeout_sec))
        return {"response": {"state": "acknowledged"}}

    monkeypatch.setattr(gateway, "get_model_result", expire)
    monkeypatch.setattr(gateway, "acknowledge_model_result", acknowledge)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        client.chat([], MODEL, caller_execution_deadline=10)
    if discarded:
        assert caught.value.problem["context"]["reason"] == "deadline_spent"
        custody = events(root, "model_served_mismatch")[0]["result_custody"]
    else:
        assert caught.value.control_reason == "deadline" and caught.value.model_result == gateway.results[0]
        custody = caught.value.usage["claudexor"]["result_custody"]
    if not same_store:
        assert custody["state"] == "pending" and custody["reason"] == "daemon_descriptor_changed"
    assert len(gateway.creates) == 1
    assert acks == ([("op-0", REF["sha256"], 2)] if same_store else [])


def test_ack_that_spends_the_deadline_is_not_repeated(setup, engine_clock, monkeypatch):
    _, gateway, client = setup
    acknowledge = gateway.acknowledge_model_result

    def expire(*args, **kwargs):
        engine_clock.now = 11
        return acknowledge(*args, **kwargs)

    monkeypatch.setattr(gateway, "acknowledge_model_result", expire)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        client.chat([], MODEL, caller_execution_deadline=10)
    assert caught.value.control_reason == "deadline" and len(gateway.acks) == 1
    assert caught.value.usage["claudexor"]["result_custody"]["state"] == "acknowledged"


@pytest.mark.parametrize("bounded,offline", [(True, True), (True, False), (False, False)])
def test_remote_rejoin_opens_no_tunnel_on_a_caller_deadline(setup, engine_clock, monkeypatch, bounded, offline):
    root, gateway, client = setup
    gateway.store_identity = "original"
    gateway.engine_ref = {"kind": "remote", "connection": "one", "store": "original"}
    gateway.pending = True
    other = Gateway()
    other.engine_ref, other.store_identity = gateway.engine_ref, gateway.store_identity
    attaches = []

    def reopen(ref, *, attach=True, **options):
        attaches.append(attach)
        if offline and not attach:
            engine_clock.now += options["timeout_sec"]  # spend the caller's deadline before the refusal
            raise ClaudexorUnavailable("remote_engine_offline", "no tunnel")
        return other

    send = gateway.create_model_operation

    def rotate(*args, **kwargs):
        reply = send(*args, **kwargs)
        gateway.store_identity = ""
        return reply

    monkeypatch.setattr(gateway, "create_model_operation", rotate)
    monkeypatch.setattr("ouroboros.remote_engines.bound_gateway", reopen)
    if offline:
        with pytest.raises(transport.ClaudexorModelError) as caught:
            client.chat([], MODEL, caller_deadline_ts=engine_clock.end)
        assert caught.value.cancel_pending and ledger(root)[0]["state"] == "unresolved"
    else:
        answer, usage = client.chat([], MODEL, caller_deadline_ts=engine_clock.end if bounded else None)
        assert answer["content"] == result()["message"]["content"]
        assert answer["nativeContinuation"]["route"][transport.CONTINUATION_ENGINE_KEY][3] == "original"
        assert usage["claudexor"]["result_custody"]["state"] == "acknowledged"
    assert attaches == [not bounded]
    assert len(gateway.creates) == 1 and not other.creates and len(other.acks) == int(not offline)
    assert not gateway.acks and not gateway.reads


@pytest.mark.parametrize("remote", [False, True])
def test_busy_admission_post_waits_only_here(setup, engine_clock, monkeypatch, remote):
    _, gateway, _ = setup
    attempts = []

    def admit(*args, **kwargs):
        attempts.append(engine_clock.now)
        if len(attempts) == 1:
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        return gateway

    monkeypatch.setattr(transport, "ensure_owned_gateway", admit)
    monkeypatch.setattr(transport, "metadata_gateway", admit)
    call = transport._ModelInvocation({"connection": "other" if remote else ""}, {}, {"timeout": 2})
    if remote:
        with pytest.raises(ClaudexorUnavailable, match="busy"):
            call.reach(lambda *_: True)
        assert attempts == [0]
    else:
        assert call.reach(lambda *_: True)
        assert attempts == [0, 0.25]


def test_catalog_retries_thin_out_before_create_and_hear_stop(setup, engine_clock, monkeypatch):
    _, gateway, client = setup
    reads = []

    def silent(**kwargs):
        reads.append(engine_clock.now)
        raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503, observation_timeout=True)

    monkeypatch.setattr(gateway, "operations", silent)
    with pytest.raises(transport.ClaudexorModelNotDispatched) as caught:
        client.chat([], MODEL, timeout=120, model_poll_control=lambda: "cancelled" if engine_clock.now >= 65 else None)
    assert caught.value.control_reason == "cancelled" and engine_clock.now == 65
    assert reads == [n / 4 for n in range(40)] + list(range(10, 60)) + [60, 62, 64]
    assert not gateway.creates


def test_standalone_busy_replays_back_off_and_hear_pause(setup, engine_clock, monkeypatch):
    _, gateway, client = setup
    times = []

    def busy(*a, **kw):
        times.append(engine_clock.now)
        raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)

    monkeypatch.setattr(gateway, "create_model_operation", busy)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        client.chat([], MODEL, timeout=120, model_poll_control=lambda: "pause" if engine_clock.now >= 62.01 else None)
    assert caught.value.control_reason == "pause" and engine_clock.now == 62.25
    assert len(times) == len(gateway.lookups) <= 10
    assert times[2] - times[1] > times[1] - times[0]


@pytest.mark.parametrize("stop", [False, True])
def test_managed_rediscovery_checks_stop_and_remaining_window(tracked_round, engine_clock, monkeypatch, stop):
    from ouroboros.model_wait import ModelWaitInterrupted

    ctx, gateway, *_ = tracked_round
    gateway.lose_create = True
    handshakes = []

    def silent(*args, **kwargs):
        engine_clock.now = 9
        raise ClaudexorUnavailable("daemon_unreachable", "no answer")

    def handshake(**kwargs):
        handshakes.append(kwargs.get("timeout_sec"))
        return gateway

    monkeypatch.setattr(gateway, "lookup_model_operation", silent)
    monkeypatch.setattr(transport, "read_owned_gateway", handshake)
    with pytest.raises(ModelWaitInterrupted):
        ctx.llm.chat([], MODEL, caller_deadline_ts=engine_clock.end,
                     model_poll_control=lambda: "cancelled" if stop and engine_clock.now >= 9 else None)
    if stop:
        assert not handshakes
    else:
        assert all(t is not None and 0 < t <= 1 for t in handshakes)


@pytest.mark.parametrize("deadline,ready_at", [(10, 5), (61, 60.35), (61, 60.60), (62.1, 61.5)])
def test_ready_inside_last_poll_interval(tracked_round, engine_clock, monkeypatch, deadline, ready_at):
    ctx, gateway, *_ = tracked_round
    gateway.pending = deadline > 60
    download = gateway.get_model_result

    def read(*args, **kwargs):
        gateway.pending = engine_clock.now < ready_at and deadline > 60
        if not gateway.pending and deadline > 60:
            engine_clock.now += .12
        return gateway.detail(0)

    def result_when_ready(*args, **kwargs):
        if engine_clock.now < ready_at:
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        if deadline > 60:
            engine_clock.now += .12
        return download(*args, **kwargs)

    monkeypatch.setattr(gateway, "get_model_operation", read)
    monkeypatch.setattr(gateway, "get_model_result", result_when_ready)
    answer, _ = ctx.llm.chat([], MODEL, caller_deadline_ts=engine_clock.end + deadline - 10)
    assert answer == result()["message"] and ready_at <= engine_clock.now < deadline
    assert len(gateway.creates) == len(gateway.acks) == 1 and not gateway.cancels


def test_busy_result_keeps_the_same_wait_until_download(tracked_round, engine_clock, monkeypatch):
    from ouroboros import loop_transport

    ctx, gateway, *_ = tracked_round
    reads, phases = [], []
    monkeypatch.setattr(transport, "read_owned_gateway", lambda **_: pytest.fail("busy engine was already reached"))
    download = gateway.get_model_result

    def blocked(*args, **kwargs):
        reads.append(engine_clock.now)
        if len(reads) < 4:
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        return download(*args, **kwargs)

    monkeypatch.setattr(gateway, "get_model_result", blocked)
    monkeypatch.setattr(loop_transport, "emit_network_wait_event", lambda *a, phase, **kw: phases.append(phase))
    answer, _ = ctx.llm.chat([], MODEL)
    assert answer == result()["message"] and len(gateway.creates) == 1
    assert reads == [0, 4, 8, 12]
    assert phases == ["waiting"] * 3 + ["recovered"]


def test_ready_after_slow_status_uses_the_remaining_download_window(setup, engine_clock, monkeypatch):
    _, gateway, client = setup
    gateway.pending = True
    download = gateway.get_model_result
    bounds = []

    def ready(*args, **kwargs):
        engine_clock.now = 9.9
        gateway.pending = False
        return gateway.detail(0)

    def read(*args, **kwargs):
        bounds.append(kwargs["timeout_sec"])
        return download(*args, **kwargs)

    monkeypatch.setattr(gateway, "get_model_operation", ready)
    monkeypatch.setattr(gateway, "get_model_result", read)
    client.chat([], MODEL, caller_deadline_ts=engine_clock.end)
    assert bounds == [pytest.approx(0.1)]


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("changed_store", [False, True])
def test_only_the_original_store_can_receive_a_create_after_reconnect(setup, monkeypatch, changed_store, legacy):
    root, gateway, client = setup
    gateway.store_identity = "store-a"
    other = Gateway()
    if legacy:
        other.operation_catalog = [{"method": "POST", "path": "/v2/model-operations"}]
    other.store_identity = "store-b" if changed_store else "store-a"
    gateway.lose_create = True
    other.accepted_operations = gateway.accepted_operations
    original_lookup = other.lookup_model_operation

    def disconnect(*args, **kwargs):
        raise ClaudexorUnavailable("daemon_unreachable", "old port") from httpx.ConnectError("disconnected")

    def miss(ref, **options):
        monkeypatch.setattr(other, "lookup_model_operation", original_lookup)
        raise ClaudexorUnavailable("model_operation_not_found", "still validating", status_code=404)

    def failed_replay(ref, *, idempotency_key, **kwargs):
        if legacy:
            return Gateway.create_model_operation(other, ref, idempotency_key=idempotency_key, **kwargs)
        other.creates.append(idempotency_key)
        disconnect()  # says nothing about the original POST

    monkeypatch.setattr(gateway, "lookup_model_operation", disconnect)
    monkeypatch.setattr(transport, "read_owned_gateway", lambda **_: other)
    monkeypatch.setattr(other, "lookup_model_operation", miss)
    monkeypatch.setattr(other, "create_model_operation", failed_replay)
    if changed_store:
        with pytest.raises(transport.ClaudexorModelError) as caught:
            client.chat([], MODEL)
        assert caught.value.new_generation_forbidden and not other.creates
        assert ledger(root)[0]["state"] == "unresolved"
    else:
        answer, _ = client.chat([], MODEL)
        assert answer == result()["message"]
        assert other.creates == gateway.creates and len(ledger(root)) == 1
        assert other.lookups == ([] if legacy else gateway.creates)


@pytest.mark.parametrize("timeout", [1, 120])
def test_repeated_lookup_misses_use_the_first_create_clock_and_hear_stop(setup, monkeypatch, timeout):
    _, gateway, client = setup
    now, creates, probes = [0.0], [], []
    monkeypatch.setattr(transport.config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.25)
    monkeypatch.setattr(transport, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds)))

    def create(ref, *, timeout_sec, **kwargs):
        creates.append((now[0], ref, kwargs))
        raise ClaudexorUnavailable("daemon_busy", "timeout", status_code=503)

    def lookup(ref, *, timeout_sec, **kwargs):
        probes.append((now[0], ref, kwargs))
        raise ClaudexorUnavailable("model_operation_not_found", "no receipt", status_code=404)

    monkeypatch.setattr(gateway, "create_model_operation", create)
    monkeypatch.setattr(gateway, "lookup_model_operation", lookup)
    with pytest.raises(transport.ClaudexorModelError) as stopped:
        client.chat([], MODEL, timeout=timeout, model_poll_control=lambda: "cancelled" if now[0] >= 62.01 else None)
    assert creates == probes and all(entry[1:] == creates[0][1:] for entry in creates)
    if timeout == 1:
        assert now[0] == 1 and stopped.value.new_generation_forbidden
        return
    assert stopped.value.control_reason == "cancelled" and now[0] == 62.25
    assert [stamp for stamp, *_ in creates] == [0, 0.25, 0.75, 1.75, 3.75, 7.75, 15.75, 31.75]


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
        assert calls[0] == {"admission_wait_sec": 5.0, "startup_wait_sec": 20.0, "model_wait": 60.0}  # one turn, not the whole call
        # The chat reads at once that a live process is at work; a silence of a moment is not worth a line.
        work = {"install_then_ready": "being installed", "start_then_ready": "still starting",
                "recovery_then_ready": "recovering"}.get(fault)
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


@pytest.mark.parametrize("content", [None, "Original answer\r\n", [{"type": "text", "text": "Original block 🐍"}]])
def test_direct_provider_history_keeps_refusal_text_and_omits_stop_metadata(setup, content):
    _, gateway, client = setup
    refusal = "Cannot comply with this request. 🐍\r\n"
    messages = [{"role": "assistant", "content": content, "refusal": refusal, "stop_reason": "end_turn"}]
    original = deepcopy(messages)
    client.chat(messages, MODEL)
    sent = gateway.uploads[0][0]["messages"][0]
    assert set(sent) == {"role", "content"}
    expected = (refusal if content is None else
                [*([{"type": "text", "text": content}] if isinstance(content, str) else content),
                 {"type": "text", "text": refusal}])
    assert sent["content"] == expected
    assert messages == original


@pytest.mark.parametrize(("phase", "code", "status", "not_sent"), [
    ("create", "model_request_invalid", 400, True),
    ("get", "model_request_invalid", 400, False),
    ("create", "http_400", 400, False),
    ("create", "auth_required", 401, False),
    ("get", "subscription_window_exhausted", 429, False),
    # After engine retention, missing request bytes/receipts prove no old non-dispatch.
    ("create", "resource_not_found", 404, False),
    ("get", "model_operation_not_found", 404, False),
])
def test_only_exact_pre_admission_create_refusal_releases_the_attempt(setup, monkeypatch, phase, code, status, not_sent):
    root, gateway, client = setup
    calls = []

    def refuse(*_args, **_kwargs):
        calls.append(phase)
        raise ClaudexorUnavailable(code, "Controlled control-plane refusal", status_code=status)

    if phase == "get":
        gateway.pending = True
        monkeypatch.setattr(gateway, "get_model_operation", refuse)
    else:
        gateway.operation_catalog = [{"method": "POST", "path": "/v2/model-operations"}]
        monkeypatch.setattr(gateway, "create_model_operation", refuse)
    with pytest.raises(transport.ClaudexorModelError) as caught:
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


def test_standalone_read_reopens_the_engine_without_creating_again(setup, monkeypatch):
    root, gateway, client = setup
    gateway.pending = gateway.read_error = True
    replacement = Gateway()
    gateway.store_identity = replacement.store_identity = "original"
    replacement.accepted_operations = gateway.accepted_operations

    def reopen(*, timeout_sec):
        assert 0 < timeout_sec <= 1
        return replacement

    monkeypatch.setattr(transport, "read_owned_gateway", reopen)
    answer, _ = client.chat([], MODEL, timeout=1)
    assert answer == result()["message"] and ledger(root)[0]["state"] == "settled"
    assert gateway.reads == replacement.reads == ["op-0"]
    assert len(gateway.creates) == 1 and not replacement.creates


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
        gateway.lose_create = True  # the create's reply is lost once; lookup then succeeds
        client.chat([{"role": "user", "content": "hi"}], MODEL)
    else:
        status, body = answer
        response = httpx.Response(status, json=body,
                                  request=httpx.Request("POST", "http://127.0.0.1:1/v2/model-operations"))
        refusal = ClaudexorGateway._problem(ClaudexorGateway.__new__(ClaudexorGateway), response, "POST")

        def refuse(*_args, **_kwargs):
            raise refusal

        gateway.operation_catalog = [{"method": "POST", "path": "/v2/model-operations"}]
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


@pytest.mark.parametrize(("code", "vendor"), [
    ("invalid_request", "string_above_max_length"), ("invalid_request", "context_length_exceeded"),
    ("provider_failed", "context_length_exceeded")
])
def test_field_refusal_retains_then_acknowledges_once_with_display(setup, code, vendor):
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


@pytest.mark.parametrize("with_message_token", [False, True])
def test_native_reset_clears_both_surfaces_and_adopts_the_new_turn(setup, turn_engine, with_message_token):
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


def test_dual_continuation_repair_is_bounded_to_one_retry(setup, turn_engine):
    root, gateway, client = setup
    failure = result(outcome="failed", problem={"code": "invalid_continuation", "message": "refused"})
    gateway.results, gateway.dispatch = [failure, failure], ["not_started", "not_started"]
    slot = transport.ModelTurnState(deepcopy(EARLIER))
    messages = [result()["message"]]
    original = deepcopy(messages)
    with pytest.raises(transport.ClaudexorModelNotDispatched):
        client.chat(messages, MODEL, model_turn_state=slot)
    assert len(gateway.accepted_operations) == 2 and slot.envelope is None
    assert messages == original
    assert [row["state"] for row in ledger(root)] == ["released"] * 2


@pytest.mark.parametrize("dispatch", ["not_started", "unknown"])
def test_unresolved_dual_continuation_refusal_preserves_the_slot(setup, turn_engine, monkeypatch, dispatch):
    root, gateway, client = setup
    failure = result(outcome="failed" if dispatch == "not_started" else "unknown",
                     problem={"code": "invalid_continuation", "message": "refused"})
    gateway.results, gateway.dispatch = [failure], [dispatch]
    monkeypatch.setattr(ua, "release_pre_dispatch_attempt", lambda *_, **_kw: False)
    slot = transport.ModelTurnState(deepcopy(EARLIER))
    messages = [result()["message"]]
    original = deepcopy(messages)
    with pytest.raises(transport.ClaudexorModelError) as raised:
        client.chat(messages, MODEL, model_turn_state=slot)
    assert raised.value.physical_attempt_capture.state == "unresolved"
    assert len(gateway.accepted_operations) == 1
    assert slot.envelope == EARLIER and messages == original
    assert ledger(root)[-1]["state"] == "unresolved"
    assert all("native_continuation_reset" not in path.read_text(encoding="utf-8")
               for path in (root / "logs").glob("*.jsonl"))


def test_legacy_schema_message_repair_never_clears_the_unoffered_turn_slot(setup, monkeypatch):
    _root, gateway, client = setup
    monkeypatch.setattr(transport, "owned_engine_version", lambda: "3.10.3")
    failure = result(outcome="failed", problem={"code": "invalid_continuation", "message": "refused"})
    gateway.results, gateway.dispatch = [failure, result()], ["not_started", "response_received"]
    slot = transport.ModelTurnState(deepcopy(EARLIER))
    messages = [result()["message"]]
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


def test_tools_and_capture_remain_in_callers_context(setup):
    root, gateway, client = setup
    answer, usage = client.chat([{"role": "user", "content": "hi"}], MODEL,
                                tools=[{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}])
    capture = ua.last_physical_attempt_capture()
    assert capture.state == "settled" and capture.attempt_id in usage["ledger_attempt_ids"]
    assert answer == result()["message"]
    assert len(gateway.accepted_operations) == 1 and ledger(root)[-1]["state"] == "settled"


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


@pytest.mark.parametrize("method", ["chat", "vision_query"])
def test_operation_observer_has_recovery_identity_without_provider_content(setup, method):
    root, gateway, client = setup
    events = []
    kwargs = {"model": MODEL, "model_operation_observer": lambda value: events.append(deepcopy(value))}
    if method == "vision_query":
        client.vision_query("describe", [{"url": "data:image/png;base64,AAAA"}], **kwargs)
    else:
        client.chat([], **kwargs)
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


def test_a_local_switch_projects_its_new_capture_to_the_caller(setup, monkeypatch):
    root, _gateway, client = setup

    def local(*_args, **_kwargs):
        request = ua.AttemptRequest(model="local-fixture", provider="local", drive_root=root)
        msg, usage = ua.execute_physical_attempt(
            request, lambda: ({"content": "local answer"}, {"prompt_tokens": 1, "completion_tokens": 1}),
            extractor=lambda value: (value[1], 0.0, True))
        return msg, usage

    monkeypatch.setattr(client, "_chat_local", local)

    answer, usage = client.chat([], MODEL, use_local=True)
    assert answer["content"] == "local answer"
    assert ua.last_physical_attempt_capture().provider == "local"
    assert ua.last_physical_attempt_capture().attempt_id in usage["ledger_attempt_ids"]


@pytest.mark.parametrize("code", ["model_result_missing", "http_404"])
@pytest.mark.parametrize("tracked", [False, True])
def test_result_404_ends_the_read_without_another_status_poll(setup, engine_clock, request, monkeypatch, code, tracked):
    root, gateway, client = setup
    if tracked:
        request.getfixturevalue("tracked_round")

    def missing(operation_id, **kwargs):
        assert operation_id == "op-0" and not gateway.reads
        raise ClaudexorUnavailable(code, "result missing", status_code=404)

    monkeypatch.setattr(gateway, "get_model_result", missing)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        client.chat([], MODEL, timeout=3, caller_deadline_ts=engine_clock.end)
    assert caught.value.problem["code"] == code and caught.value.provider_response_received
    assert caught.value.operation_id == "op-0" and caught.value.same_operation_recoverable
    assert engine_clock.now == 0 and not (gateway.reads or gateway.acks)
    row, = ledger(root)
    assert row["state"] == "unresolved" and gateway.creates == [row["attempt_id"]]


def test_standard_retry_marks_one_answer_across_repeated_downloads(setup, engine_clock, monkeypatch):
    from ouroboros.transport_custody import standard_retry_sink
    from tests._native_model_testing import SOURCES, receipt, refusal

    _, gateway, client = setup
    monkeypatch.setattr(transport, "model_sources", lambda **kw: SOURCES)
    gateway.results, gateway.dispatch = [refusal(), {**result(), "processing": receipt()}], ["response_received"] * 2
    download, marks = gateway.get_model_result, []
    problems = iter([(503, "daemon_busy"), (500, "http_500"), (409, "model_result_not_ready")])

    def mark():
        marks.append(len(gateway.reads))

    def read(operation_id, **kwargs):
        if operation_id == "op-1" and (problem := next(problems, None)):
            status, code = problem
            raise ClaudexorUnavailable(code, "retry download", status_code=status)
        return download(operation_id, **kwargs)

    mark.task_attempt = 0
    monkeypatch.setattr(gateway, "get_model_result", read)
    with standard_retry_sink(mark):
        assert client.chat([], MODEL, timeout=3, processing_preference="economy")[0] == result()["message"]
    assert gateway.reads == ["op-1"] * 3 and len(gateway.creates) == 2
    assert marks == [0]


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


def test_a_tracked_send_is_recorded_before_create_and_hears_its_end(setup):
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
    monkeypatch.setattr(ua, "release_pre_dispatch_attempt", lambda *_, **_kw: False)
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


def test_long_model_polls_thin_out_without_delaying_stop(setup, monkeypatch):
    _, gateway, client = setup
    gateway.pending = True
    now, reads = [0.0], []
    monkeypatch.setattr(transport.config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.25)
    monkeypatch.setattr(transport, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds)))
    read = gateway.get_model_operation

    def poll(*args, **kwargs):
        reads.append(now[0])
        return read(*args, **kwargs)

    monkeypatch.setattr(gateway, "get_model_operation", poll)
    with pytest.raises(transport.ClaudexorModelError) as raised:
        client.chat([], MODEL, model_poll_control=lambda: "owner_cancelled" if now[0] >= 66.01 else None)
    assert raised.value.control_reason == "owner_cancelled" and gateway.cancels == [("op-0", "host_cancelled")]
    assert now[0] == 66.25
    assert reads == [n / 4 for n in range(1, 41)] + list(range(11, 61)) + [62, 64, 66]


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


@pytest.mark.parametrize("phase", ["upload", "create", "unreleased_upload"])
def test_daemon_read_timeout_starts_new_attempts_only_before_create(setup, monkeypatch, phase):
    from ouroboros.loop_llm_call import call_llm_with_retry

    root, _gateway, client = setup
    sends, slept = [], []
    if phase == "unreleased_upload":
        def unavailable(*_a, **_kw):
            raise OSError("The hold could not be released")
        monkeypatch.setattr(ua, "release_attempt", unavailable)

    def fail(request):
        assert request.url.path == ("/v2/model-operations" if phase == "create" else "/v2/uploads")
        sends.append(request.headers["Idempotency-Key"])
        raise httpx.ReadTimeout("Lost daemon reply", request=request)

    def connect():
        gateway = object.__new__(ClaudexorGateway)
        gateway._client = httpx.Client(base_url="http://daemon.test", transport=httpx.MockTransport(fail))
        gateway.operations = lambda **_kwargs: [{"method": "POST", "path": "/v2/model-operations"}]
        if phase == "create":
            gateway.upload_model_request = lambda *_args, **_kwargs: REF
        return gateway

    monkeypatch.setattr(transport, "ensure_owned_gateway", lambda **_kwargs: connect())
    monkeypatch.setattr(transport, "llm_transport_timeout_sec", lambda _timeout: 0.05)
    monkeypatch.setattr(transport.time, "sleep", slept.append)
    monkeypatch.setattr(transport, "time", SimpleNamespace(monotonic=lambda: sum(slept), sleep=slept.append))
    usage = {}
    answer, _ = call_llm_with_retry(client, [{"role": "user", "content": "hello"}], MODEL, None, "high", 3,
                                  root / "logs", "task-one", 1, None, usage)
    assert answer is None
    rows = ledger(root)
    if phase != "create":
        assert len(sends) == len(set(sends)) == len(rows) == 3
        assert len(slept) == 2 and all(0.75 * b <= s <= 1.25 * b for s, b in zip(slept, (4.0, 8.0)))
        assert {row["state"] for row in rows} == {"reserved" if phase == "unreleased_upload" else "released"}
        assert usage["_last_llm_failure"]["not_dispatched_provider"] == "claudexor"
        assert usage["_last_llm_failure"]["operation_id"] == ""
        assert usage["_last_llm_error_kind"] == "transport_unavailable"
    else:
        assert len(rows) == len(set(sends)) == 1 and len(sends) > 1  # legacy replay within this one attempt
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


@pytest.mark.parametrize(("case", "stated"), [("stateless", True), ("message_continuation", False),
                                              ("turn_continuation", False), ("incomplete", False)])
def test_only_a_completed_reply_no_native_continuation_carries_is_stated_stateless(setup, turn_engine, case, stated):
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
    answer, usage = client.chat(
        [{"role": "user", "content": "hi"}], MODEL, model_turn_state=transport.ModelTurnState())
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


def _chat_once(client):
    return client.chat([{"role": "user", "content": "synthetic request"}], MODEL, model_role="main", timeout=2)


@pytest.mark.parametrize("code", ["provider_failed", "provider_content_refused"])
def test_a_settled_codex_content_policy_denial_ends_its_call_with_custody_intact(setup, monkeypatch, code):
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
        _chat_once(client)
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


def _fail_release(*args, **kwargs):
    raise OSError("cannot write the release")


@pytest.mark.parametrize("failure,alternate", [
    ("poll_wall_timeout", False), ("daemon_recovery_only", False),
    ("route_moved", False), ("route_moved", True), ("daemon_unreachable", True),
])
@pytest.mark.parametrize("held", [True, False])
def test_unsent_reservation_precedes_burst_walk_and_account_move(main_call, monkeypatch, failure, alternate, held):
    from ouroboros.model_wait import ModelWaitInterrupted
    from tests._native_model_testing import A, B, C, SIBLING, THIRD, _BAD, _says, _scripted_round

    ctx, engine, *_ = main_call
    prepared, check = [], transport.revalidate_input_account
    if held:
        monkeypatch.setattr(ua, "release_attempt", _fail_release)

    def interrupt(target, payload, role, override):
        check(target, payload, role, override)
        prepared.append(payload["model"])
        if len(prepared) == 1 + alternate:
            if failure == "route_moved":
                raise ModelWaitInterrupted(failure, role=role)
            raise ClaudexorUnavailable(failure, "controlled prepare failure")

    monkeypatch.setattr(transport, "revalidate_input_account", interrupt)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                          {A: ([_BAD] if alternate else []) + [_says("A")], B: [_says("B")], C: [_says("C")]})
    if not held:
        assert len(prepared) > 1 + alternate and run.text in ("A", "B", "C")
        return
    assert prepared == ([A, B] if alternate else [A])
    assert len(engine.uploads) == len(engine.creates) == int(alternate)
    assert not run.cards and not run.waits
    last = run.usage["_last_llm_failure"]
    assert last["provider_code"] == failure and last["attempt_custody_state"] == "reserved"
    rows = ledger(ctx.drive_root)
    assert len(rows) == 1 + alternate
    assert [r["attempt_id"] for r in rows if r["state"] == "reserved"] == [last["physical_attempt_id"]]
    assert "reservation" in run.usage["terminal_provider_notice"]
    if alternate:
        assert run.usage["_acting_route_failure"]["failure_code"] == "bad_request"
        assert run.usage["_acting_route_failure"]["model"] == MODEL
        assert last["model"] == SIBLING


@pytest.mark.parametrize("held", [False, True])
def test_light_account_move_checks_release_before_reprepare(live_wait, monkeypatch, held):
    from ouroboros.model_wait import ModelWaitInterrupted

    root, gateway, client, owner, *_ = live_wait
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", MODEL)
    if held:
        monkeypatch.setattr(ua, "release_attempt", _fail_release)
    calls, check = [], transport.revalidate_input_account

    def edit(target, payload, role, override):
        check(target, payload, role, override)
        calls.append(role)
        if len(calls) == 1:
            move = ModelWaitInterrupted("route_moved", role=role)
            move.helper_rebind = (MODEL, False, "")
            raise move

    monkeypatch.setattr(transport, "revalidate_input_account", edit)
    prepared = []
    with owner.register_reprepare("light", lambda values: prepared.append("load") or values):
        if held:
            with pytest.raises(ModelWaitInterrupted) as move:
                client.chat([], MODEL, model_role="light")
            assert move.value.physical_attempt_capture.state == "reserved"
            assert not prepared and calls == ["light"] and not gateway.uploads and not gateway.creates
        else:
            client.chat([], MODEL, model_role="light")
            assert prepared == ["load"] and calls == ["light", "light"] and len(gateway.creates) == 1


@pytest.mark.parametrize("ready,by_key", [(False, False), (True, False), (False, True)])
def test_stop_at_hard_deadline_can_only_cancel_the_same_pending_operation(setup, engine_clock, monkeypatch, ready, by_key):
    from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage

    root, gateway, client = setup
    gateway.store_identity, gateway.pending, gateway.lose_create = "first", True, by_key
    gateway.results = [result(knowledge="exact", cash=0.4)]
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: gateway)

    def control():
        if gateway.creates:
            engine_clock.now = 10
            return "cancelled"

    with pytest.raises(transport.ClaudexorModelError) as exc:
        client.chat([], MODEL, model_poll_control=control, caller_deadline_ts=engine_clock.end)
    assert exc.value.control_reason == "cancelled" and not gateway.cancels
    assert ledger(root)[0]["interruption_cause"] == "cancelled"
    gateway.store_identity = "other"
    reconcile_abandoned_usage(root)
    assert not (gateway.cancels or gateway.reads or gateway.lookups)
    gateway.store_identity, gateway.pending = "first", not ready
    reconcile_abandoned_usage(root)
    reconcile_abandoned_usage(root)
    assert gateway.cancels == ([] if ready else [("op-0", "host_cancelled")])
    assert gateway.lookups == (gateway.creates if by_key else [])
    gateway.pending = False
    reconcile_abandoned_usage(root)
    assert len(gateway.acks) == len(gateway.creates) == 1 and ledger(root)[0]["cost_usd"] == .4


@pytest.mark.parametrize("standalone", [False, True])
def test_upload_store_changes_between_state_and_put(main_call, monkeypatch, standalone):
    ctx, gateway, *_ = main_call
    gateway.store_identity = "first"
    requests = []

    def send(stage, method, path, **kwargs):
        requests.append(method)
        if method == "GET":
            gateway.store_identity += "-replaced"
        if method == "PUT":
            raise ClaudexorUnavailable("unexpected", "the bytes went to a replaced engine")
        return {"uploadId": "u", "state": "open"}

    monkeypatch.setattr(gateway, "_upload_request", send, raising=False)
    monkeypatch.setattr(gateway, "put_upload_bytes", ClaudexorGateway.put_upload_bytes.__get__(gateway), raising=False)
    monkeypatch.setattr(gateway, "upload_model_request", ClaudexorGateway.upload_model_request.__get__(gateway))
    with pytest.raises(transport.ClaudexorModelNotDispatched) as exc:
        ctx.llm.chat([], MODEL, model_turn_state=None if standalone else transport.ModelTurnState())
    # A standalone client may rebuild once after release. Neither upload can PUT on a changed store.
    assert requests == ["POST", "GET"] * (2 if standalone else 1) and not gateway.creates
    assert exc.value.code == "daemon_descriptor_changed" and exc.value.physical_attempt_capture.state == "released"


def _no_engine_connection():
    raise transport.ClaudexorModelNotDispatched({"code": "daemon_unreachable", "message": "No connection"})


@pytest.fixture
def busy_release(monkeypatch):
    """Keep a second SQLite writer through one release's acquisition budget."""
    transition, lock, writes = ua._transition, ua._locked, []

    def contend(reservation, state, **fields):
        if state != "released" or fields.get("_expected_revision") is not None:  # later maintenance uses revision
            return transition(reservation, state, **fields)
        writes.append(reservation.attempt_id)
        if writes.count(reservation.attempt_id) > 1:
            pytest.fail("release was retried")
        with lock(reservation.drive_root), monkeypatch.context() as patch:
            patch.setattr(ua, "_locked", lambda root, **kw: lock(root, **{**kw, "timeout_sec": .01}))
            return transition(reservation, state, **fields)

    monkeypatch.setattr(ua, "_transition", contend)
    return writes


def test_busy_ledger_retries_only_the_unsent_model(main_call, monkeypatch, busy_release):
    from tests._native_model_testing import A, B, SIBLING, _says, _scripted_round

    ctx, gateway, *_ = main_call
    with ua.physical_attempt_limit(1):
        run = _scripted_round(main_call, monkeypatch, [SIBLING],
                              {A: [_no_engine_connection, _says(A)], B: [_says(B)]})
    assert run.text == A and run.models == [A]
    assert [body["model"] for body, _ in gateway.uploads] == [A, A]
    first, second = ledger(ctx.drive_root)
    assert busy_release == [first["attempt_id"]]
    assert first["state"] == "unresolved" and first.get("cost_usd") is None and first["physical_failure"]
    assert second["state"] == "settled" and second["attempt_id"] != first["attempt_id"]


@pytest.mark.parametrize("code", ["credit_dispatch_not_admitted", "model_routing_withheld"])
def test_busy_ledger_does_not_retry_an_unrelated_veto(main_call, monkeypatch, busy_release, code):
    from tests._native_model_testing import A, B, SIBLING, _says, _scripted_round

    def veto():
        error = transport.ClaudexorModelNotDispatched({"code": code, "message": "Withheld by host"})
        error.credit_withheld_before_create = code == "credit_dispatch_not_admitted"
        raise error

    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [veto, _says(A)], B: [_says(B)]})
    assert len(busy_release) == 1 and not run.waits and not run.sent
    assert run.usage["_last_llm_error_kind"] == "host_dispatch_withheld"


@pytest.mark.parametrize("catalog", ["miss", "unread"])
def test_nested_timeout_bounds_the_same_key_recovery(main_call, engine_clock, monkeypatch, catalog):
    ctx, gateway, *_ = main_call
    posts = []

    def lose(_ref, *, idempotency_key, **kwargs):
        posts.append(idempotency_key)
        if catalog == "unread":
            gateway.operation_catalog = None
        raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)

    def guard():
        if engine_clock.now > 1:
            pytest.fail("The nested call inherited the round's unlimited rejoin")

    monkeypatch.setattr(gateway, "create_model_operation", lose)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        ctx.llm.chat([], MODEL, timeout=1, model_role="light", model_poll_control=guard)
    assert engine_clock.now == 1 and caught.value.new_generation_forbidden
    assert len(set(posts)) == 1 and len(ledger(ctx.drive_root)) == 1
    assert bool(gateway.lookups) == (catalog == "miss")


def test_open_hold_on_a_spare_stops_the_walk(main_call, monkeypatch, busy_release):
    from tests._native_model_testing import A, B, C, SIBLING, THIRD, _DENIED, _says, _scripted_round

    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                          {A: [_DENIED], B: [_no_engine_connection], C: [_says(C)]})
    assert run.models == [A] and len(busy_release) == 1
    assert [payload["model"] for payload, _ in run.uploads] == [A, B]


@pytest.mark.parametrize("phase", ["create", "status", "result"])
def test_nested_read_timeout_can_still_rejoin(setup, engine_clock, monkeypatch, phase):
    root, gateway, client = setup
    gateway.pending = phase == "status"
    method = {"create": "create_model_operation", "status": "get_model_operation", "result": "get_model_result"}[phase]
    original, reads = getattr(gateway, method), []

    def slow(*args, timeout_sec, **kwargs):
        reads.append(timeout_sec)
        reply = original(*args, timeout_sec=timeout_sec, **kwargs)
        if len(reads) == 1:
            engine_clock.now += timeout_sec
            gateway.pending = False
            raise ClaudexorUnavailable("daemon_unreachable", "read timed out", observation_timeout=True) from httpx.ReadTimeout("slow")
        return reply

    monkeypatch.setattr(gateway, method, slow)
    answer, _ = client.chat([], MODEL, timeout=1, model_role="light", caller_deadline_ts=engine_clock.end)
    assert answer == result()["message"] and reads[0] == 1
    assert len(gateway.creates) == len(ledger(root)) == 1
    assert gateway.lookups == (gateway.creates if phase == "create" else [])


@pytest.mark.parametrize("replace", [False, True])
def test_nested_outage_bounds_reconnect_and_status_then_download_uses_its_own_window(setup, engine_clock, monkeypatch, replace):
    _, gateway, client = setup
    other = Gateway() if replace else gateway
    gateway.store_identity = other.store_identity = "original"
    gateway.pending = True
    reads, download = [], other.get_model_result

    def reopen(*, timeout_sec):
        reads.append(("open", timeout_sec))
        engine_clock.now += .25
        return other

    def status(operation_id, *, timeout_sec):
        reads.append(("status", timeout_sec))
        if len(reads) == 1:
            if replace:
                gateway.store_identity = ""
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        engine_clock.now += .25
        other.pending = False
        return other.detail(0)

    def ready(*args, timeout_sec, **kwargs):
        reads.append(("result", timeout_sec))
        return download(*args, **kwargs)

    monkeypatch.setattr(transport, "read_owned_gateway", reopen)
    monkeypatch.setattr(gateway, "get_model_operation", status)
    monkeypatch.setattr(other, "get_model_operation", status)
    monkeypatch.setattr(other, "get_model_result", ready)
    assert client.chat([], MODEL, timeout=1, model_role="light", caller_deadline_ts=engine_clock.end)[0] == result()["message"]
    assert reads == ([("status", 1), ("open", .75), ("status", .5), ("result", 1)] if replace else
                     [("status", 1), ("status", .75), ("result", 1)])


def test_late_cancel_keeps_its_gateway_until_both_users_finish(setup, monkeypatch):
    import threading

    _, gateway, client = setup
    gateway.pending = True
    finish, workers, observed = threading.Event(), [], []

    def cancel(operation_id, **kwargs):
        workers.append(threading.current_thread())
        observed.append((operation_id, finish.wait(6), gateway.closed))

    monkeypatch.setattr(gateway, "cancel_model_operation", cancel)
    try:
        with pytest.raises(transport.ClaudexorModelError) as caught:
            client.chat([], MODEL, model_poll_control=lambda: "cancelled" if gateway.creates else None)
        assert caught.value.cancel_pending and workers and not gateway.closed
    finally:
        finish.set()
        for worker in workers:
            worker.join(2)
    assert observed == [("op-0", True, 0)] and gateway.closed == 1


@pytest.mark.parametrize("caller_left", [0, .25, 8])
def test_nested_catalog_and_lookup_share_the_shorter_window(setup, engine_clock, monkeypatch, caller_left):
    root, gateway, client = setup
    monkeypatch.setattr("ouroboros.claudexor_model_recovery.time", engine_clock)
    calls, create, catalog, lookup = [], gateway.create_model_operation, gateway.operations, gateway.lookup_model_operation

    def lose(*args, timeout_sec, **kwargs):
        create(*args, **kwargs)
        engine_clock.now += timeout_sec
        raise ClaudexorUnavailable("daemon_unreachable", "lost reply", observation_timeout=True)

    def discover(*, timeout_sec):
        if gateway.creates:
            calls.append(("catalog", timeout_sec))
            engine_clock.now += .125
        return catalog()

    def read(*args, timeout_sec, **kwargs):
        calls.append(("lookup", timeout_sec))
        return lookup(*args, **kwargs)

    monkeypatch.setattr(gateway, "create_model_operation", lose)
    monkeypatch.setattr(gateway, "operations", discover)
    monkeypatch.setattr(gateway, "lookup_model_operation", read)
    options = dict(timeout=1, model_role="light", caller_deadline_ts=engine_clock.end - 9 + caller_left)
    if caller_left:
        assert client.chat([], MODEL, **options)[0] == result()["message"]
        bound = min(caller_left, 1)
        assert calls == [("catalog", bound), ("lookup", bound - .125)]
        assert gateway.creates == gateway.lookups
    else:
        with pytest.raises(transport.ClaudexorModelError) as caught:
            client.chat([], MODEL, **options)
        assert caught.value.control_reason == "deadline" and not calls
    assert len(gateway.creates) == len(ledger(root)) == 1


@pytest.mark.parametrize("same_reason", [True, False])
def test_late_refusal_adds_credit_without_replacing_the_winners_evidence(setup, same_reason):
    root, _, _ = setup
    reservation = ua.reserve_attempt(ua.AttemptRequest(model=MODEL, provider="claudexor", force_unknown_reservation=True))
    seq, _ = ua.mark_dispatched(reservation)
    reason = "before_dispatch_failed:" + ("ClaudexorModelNotDispatched" if same_reason else "ProviderNotDispatched")
    ua._transition(reservation, "released", _allow_dispatched_release=True, reason=reason,
                   physical_failure={"stage": "raised_exception", "exception_type": "first"})
    before, = ledger(root)
    error = transport.ClaudexorModelNotDispatched({"code": "model_request_invalid"}, operation_id="op")
    error.credit_invocation_id = reservation.attempt_id
    error.credit_observation = {"credit_operation_id": "op", "credit_admissions": [
        {"client": "codex", "harnessId": "h", "profileId": "p", "payerId": "u"}]}
    assert ua._terminalize_failed_attempt(reservation, error, dispatch_seq=seq) == "released"
    after, = ledger(root)
    assert after == {**before, "revision": before["revision"] + 1, **error.credit_observation}


@pytest.mark.parametrize("signal", ["cancelled", "owner_pause", "finalize_requested", "deadline"])
def test_busy_release_preserves_pre_post_control(setup, monkeypatch, busy_release, signal):
    from ouroboros.llm_attempt import physical_attempt_headroom

    root, gateway, client = setup
    admit = transport.claudexor_credit_dispatch.admit_raw_create
    stopped = False

    def interrupt(invocation):
        nonlocal stopped
        stopped = True
        admit(invocation)

    monkeypatch.setattr(transport.claudexor_credit_dispatch, "admit_raw_create", interrupt)
    with ua.physical_attempt_limit(1):
        with pytest.raises(transport.ClaudexorModelNotDispatched) as caught:
            client.chat([], MODEL, model_poll_control=lambda: signal if stopped else None)
        assert physical_attempt_headroom() == 1
    row, = ledger(root)
    assert caught.value.control_reason == signal and not gateway.creates
    assert busy_release == [row["attempt_id"]] and row["state"] == "unresolved"
    assert row["physical_failure"] and not row["physical_failure"].get("cancel_pending")


@pytest.mark.parametrize("clock", ["caller_deadline_ts", "caller_dispatch_deadline_ts"])
def test_expiry_between_admission_and_first_post_is_unsent(setup, engine_clock, monkeypatch, clock):
    root, gateway, client = setup
    admit = transport.claudexor_credit_dispatch.admit_raw_create

    def slow(invocation):
        admit(invocation)
        engine_clock.now = 10

    monkeypatch.setattr(transport.claudexor_credit_dispatch, "admit_raw_create", slow)
    error = transport._PhysicalSendNotStarted if clock == "caller_dispatch_deadline_ts" else transport.ClaudexorModelNotDispatched
    with pytest.raises(error) as caught:
        client.chat([], MODEL, **{clock: engine_clock.end})
    assert caught.value.control_reason == "deadline" and not gateway.creates
    assert ledger(root)[0]["state"] == "released"


def test_invalid_create_losing_the_release_stops_fallback(main_call, monkeypatch):
    from tests._native_model_testing import A, B, SIBLING, _says, _scripted_round

    ctx, gateway, *_ = main_call

    def refuse():
        reservation = ua.AttemptReservation(gateway.uploads[-1][1], ctx.drive_root, MODEL, "claudexor", None)
        ua.settle_attempt(reservation, cost_usd=.12, cost_final=True)
        raise ClaudexorUnavailable("model_request_invalid", "invalid", status_code=400)

    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [refuse, _says(A)], B: [_says(B)]})
    assert len(run.uploads) == 1 and not (run.models or run.cards or run.waits)
    row, = ledger(ctx.drive_root)
    assert row["state"] == "settled" and row["cost_usd"] == .12
    assert run.usage["_last_llm_failure"]["attempt_not_released"]


@pytest.mark.parametrize("by_key", [False, True])
@pytest.mark.parametrize("caller_limit", [None, 45])
def test_nested_backoff_leaves_a_last_read_and_download(setup, engine_clock, monkeypatch, by_key, caller_limit):
    root, gateway, client = setup
    gateway.pending, gateway.lose_create = True, by_key
    monkeypatch.setattr("ouroboros.claudexor_model_recovery.time", engine_clock)
    method = "lookup_model_operation" if by_key else "get_model_operation"
    read, download, probes = getattr(gateway, method), gateway.get_model_result, []

    def busy(*args, timeout_sec, **kwargs):
        probes.append(engine_clock.now)
        if engine_clock.now < 40:
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        assert timeout_sec >= .25
        gateway.pending = False
        engine_clock.now += .125
        return read(*args, **kwargs)

    def ready(*args, timeout_sec, **kwargs):
        assert timeout_sec >= .125
        engine_clock.now += .125
        return download(*args, **kwargs)

    monkeypatch.setattr(gateway, method, busy)
    monkeypatch.setattr(gateway, "get_model_result", ready)
    options = {"caller_deadline_ts": engine_clock.end - 10 + caller_limit} if caller_limit else {}
    assert client.chat([], MODEL, timeout=60, model_role="light", **options)[0] == result()["message"]
    assert 40 <= probes[-1] < engine_clock.now <= (caller_limit or probes[0] + 60)
    assert len(gateway.creates) == len(ledger(root)) == len(gateway.acks) == 1
    assert gateway.lookups == (gateway.creates if by_key else [])


@pytest.mark.parametrize("managed", [True, False])
def test_read_immediately_after_same_store_reconnect(main_call, engine_clock, monkeypatch, managed):
    from contextlib import nullcontext
    from tests._native_model_testing import round_attempts

    ctx, gateway, *_ = main_call
    gateway.pending = gateway.read_error = True
    replacement = Gateway()
    gateway.store_identity = replacement.store_identity = "same"
    observed = []

    def reopen(**kwargs):
        observed.append(engine_clock.now)
        return replacement

    monkeypatch.setattr(transport, "read_owned_gateway", reopen)
    with round_attempts(ctx.drive_root) if managed else nullcontext():
        assert ctx.llm.chat([], MODEL, timeout=10)[0] == result()["message"]
    assert observed == [engine_clock.now]
    assert gateway.reads == replacement.reads == ["op-0"] and len(gateway.creates) == 1


@pytest.mark.parametrize("refused", [False, True])
def test_owner_switch_during_engine_wait_survives_busy_release(main_call, monkeypatch, busy_release, refused):
    from ouroboros import owner_model
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._native_model_testing import A, B, C, SIBLING, THIRD, _BAD, _says, _scripted_round

    ctx, gateway, *_ = main_call
    root, task = ctx.drive_root, ctx.task_id
    _, _, workers = _install_queue(root, monkeypatch)
    workers.RUNNING[task] = {"attempt": 1, "lead": {"model": MODEL, "use_local": False, "basis": "main"},
                             "task": {"id": task, "type": "task", "chat_id": 7, "root_task_id": task,
                                      "drive_root": str(root), "metadata": {}}}
    calls = []

    def ensure(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            owner_model.request(task, {"request_id": "press", "action": "set", "model": SIBLING, "use_local": False})
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        return gateway

    monkeypatch.setattr(transport, "ensure_owned_gateway", ensure)
    run = _scripted_round(main_call, monkeypatch, [THIRD], {A: [_says(A)], B: [_BAD if refused else _says(B)], C: [_says(C)]})
    assert run.models == [B] and len(gateway.uploads) == 1
    if refused:
        assert run.source == "same_route_refusal_no_resend"
    else:
        assert run.text == B
    first, second = ledger(root)
    assert busy_release == [first["attempt_id"]] and first["state"] == "reserved" and second["state"] == "settled"


@pytest.mark.parametrize("case", ["key", "slow", "still_busy"])
def test_round_last_recovery_read_before_deadline(tracked_round, engine_clock, monkeypatch, case):
    from ouroboros.model_wait import ModelWaitInterrupted

    ctx, gateway, *_ = tracked_round
    gateway.pending, gateway.lose_create = True, case == "key"
    method = "lookup_model_operation" if gateway.lose_create else "get_model_operation"
    probes, read = [], getattr(gateway, method)

    def busy(*args, **kwargs):
        probes.append(engine_clock.now)
        if len(probes) > 3:
            pytest.fail("recovery spun at the deadline")
        if case != "key" and len(probes) == 1:
            engine_clock.now = 9.8
        if engine_clock.now < 5 or case == "still_busy" or len(probes) == 1:
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        gateway.pending = False
        return read(*args, **kwargs)

    monkeypatch.setattr(gateway, method, busy)

    def chat():
        return ctx.llm.chat([], MODEL, caller_deadline_ts=engine_clock.end, model_role="main")[0]

    if case == "still_busy":
        with pytest.raises(ModelWaitInterrupted) as caught:
            chat()
        assert caught.value.control_reason == "deadline" and engine_clock.now == pytest.approx(10)
    else:
        assert chat() == result()["message"] and engine_clock.now < 10
    assert len(probes) == (3 if case == "key" else 2)
    assert len(gateway.creates) == len(gateway.accepted_operations) == 1


@pytest.mark.parametrize("wait", ["nested", "standalone"])
@pytest.mark.parametrize("status,code", [(404, "http_404"), (409, "model_result_not_ready")])
def test_nested_temporary_read_rejoins_by_id(setup, engine_clock, monkeypatch, request, wait, status, code):
    from ouroboros.model_wait import current_model_wait
    from ouroboros.transport_custody import physical_attempt_tracker

    root, gateway, client = setup
    if wait == "nested":
        request.getfixturevalue("main_call")
    assert (current_model_wait() is None) == (wait == "standalone")
    assert physical_attempt_tracker() is None
    gateway.pending, gateway.store_identity = status == 404, "original"
    method = "get_model_operation" if gateway.pending else "get_model_result"
    probes, read = [], getattr(gateway, method)

    def delayed(operation, **kwargs):
        probes.append(operation)
        if len(probes) == 1:
            gateway.pending = False
            raise ClaudexorUnavailable(code, "not ready", status_code=status)
        return read(operation, **kwargs)

    monkeypatch.setattr(gateway, method, delayed)
    assert client.chat([], MODEL, timeout=10, model_role="light")[0] == result()["message"]
    assert probes == ["op-0", "op-0"] and len(gateway.creates) == 1 and not gateway.lookups
    row, = ledger(root)
    assert row["state"] == "settled" and row["attempt_id"] == gateway.creates[0]
    assert engine_clock.now < 10

@pytest.mark.parametrize("status,code", [(404, "http_404"), (409, "model_result_not_ready")])
def test_persistent_operation_reply_names_last_status(main_call, engine_clock, monkeypatch, status, code):
    ctx, gateway, *_ = main_call
    gateway.pending = status == 404

    def absent(*args, **kwargs):
        raise ClaudexorUnavailable(code, "not ready", status_code=status)

    monkeypatch.setattr(gateway, "get_model_operation" if gateway.pending else "get_model_result", absent)
    with pytest.raises(transport.ClaudexorModelError) as caught:
        ctx.llm.chat([], MODEL, timeout=2, model_role="light")
    assert caught.value.same_operation_recoverable and caught.value.operation_id == "op-0"
    assert f"HTTP {status}" in str(caught.value) and len(gateway.creates) == 1


def test_read_cap_does_not_spend_last_read_before_outage_ends(setup, engine_clock, monkeypatch):
    _, gateway, client = setup
    gateway.pending = True
    read = gateway.get_model_operation

    def busy(*args, **kwargs):
        if engine_clock.now < 149:
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        gateway.pending = False
        return read(*args, **kwargs)

    monkeypatch.setattr(gateway, "get_model_operation", busy)
    assert client.chat([], MODEL, timeout=150)[0] == result()["message"]
    assert 149 <= engine_clock.now < 150 and len(gateway.creates) == 1

@pytest.mark.parametrize("switch", [False, True], ids=["wrap_only", "switch_and_wrap"])
def test_wrap_up_can_finish_after_unsent_release_failed(main_call, monkeypatch, busy_release, switch):
    from ouroboros import cancel_intents, owner_mailbox, owner_model
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from supervisor.owner_stop import owner_stop_control_id
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._native_model_testing import A, B, SIBLING, _says, _scripted_round

    ctx, gateway, waiter, *_ = main_call
    if switch:
        _, _, workers = _install_queue(ctx.drive_root, monkeypatch)
        workers.RUNNING[ctx.task_id] = {"attempt": 1, "lead": {"model": MODEL, "use_local": False, "basis": "main"},
            "task": {"id": ctx.task_id, "type": "task", "chat_id": 7, "root_task_id": ctx.task_id,
                     "drive_root": str(ctx.drive_root), "metadata": {}}}
    admit = transport.claudexor_credit_dispatch.admit_raw_create

    def wrap_up(invocation):
        if len(gateway.uploads) == 1:
            if switch:
                owner_model.request(ctx.task_id, {"request_id": "press", "action": "set", "model": SIBLING, "use_local": False})
            intent = cancel_intents.request_cancel(ctx.drive_root, ctx.task_id,
                requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
            assert owner_mailbox.write_owner_message(ctx.drive_root, REASON_OWNER_REQUESTED_FINALIZATION,
                ctx.task_id, kind=owner_mailbox.KIND_FINALIZE_NOW, msg_id=owner_stop_control_id(intent))
        admit(invocation)

    monkeypatch.setattr(transport.claudexor_credit_dispatch, "admit_raw_create", wrap_up)
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [_says("summary")], B: [_says(B)]})
    assert busy_release == [gateway.uploads[0][1]]
    if switch:
        assert owner_model.recorded_primary(owner_model.read_current(waiter.tool_context))["model"] == SIBLING
        assert run.models == [] and gateway.creates == [] and len(gateway.uploads) == 1
        assert run.text == result()["message"]["content"]
        assert run.usage["reason_code"] == REASON_OWNER_REQUESTED_FINALIZATION
    else:
        assert run.models == [A] and run.text == "summary" and len(gateway.uploads) == 2
        assert gateway.creates == [gateway.uploads[1][1]]

def test_same_model_refusal_does_not_erase_the_earlier_open_hold(main_call, monkeypatch, busy_release):
    from tests._native_model_testing import A, B, SIBLING, _BAD, _says, _scripted_round

    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [_no_engine_connection, _BAD], B: [_says(B)]})
    assert len(busy_release) == 1 and run.models == [A]
    assert [payload["model"] for payload, _ in run.uploads] == [A, A]

def test_a_new_outage_has_its_own_last_read(setup, engine_clock, monkeypatch):
    _, gateway, client = setup
    gateway.pending = True
    read, ready = gateway.get_model_operation, []

    def status(*args, **kwargs):
        if engine_clock.now < (19 if ready else 9):
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        gateway.pending = not ready
        ready.append(engine_clock.now)
        return read(*args, **kwargs)

    monkeypatch.setattr(gateway, "get_model_operation", status)
    assert client.chat([], MODEL, timeout=10)[0] == result()["message"]
    assert len(ready) == 2 and 9 <= ready[0] < 10 and 19 <= ready[1] < 20
    assert len(gateway.creates) == 1

def test_ready_status_ends_the_nested_outage_before_download(setup, engine_clock, monkeypatch):
    _, gateway, client = setup
    gateway.pending = True
    download = gateway.get_model_result
    bounds = []

    def status(operation, *, timeout_sec):
        if engine_clock.now < .5:
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        engine_clock.now += timeout_sec  # the last successful status uses the entire old read window
        gateway.pending = False
        return gateway.detail(0)

    def ready(*args, timeout_sec, **kwargs):
        bounds.append(timeout_sec)
        return download(*args, **kwargs)

    monkeypatch.setattr(gateway, "get_model_operation", status)
    monkeypatch.setattr(gateway, "get_model_result", ready)
    assert client.chat([], MODEL, timeout=1, caller_deadline_ts=engine_clock.end - 8.5)[0] == result()["message"]
    assert bounds == [pytest.approx(.25)] and len(gateway.creates) == 1


def test_second_short_outage_still_gets_its_last_read(setup, engine_clock, monkeypatch):
    _, gateway, client = setup
    gateway.pending = True
    times = []

    def status(operation, **kwargs):
        times.append(engine_clock.now)
        if len(times) in (1, 3):
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        gateway.pending = len(times) < 4
        return gateway.detail(0)

    monkeypatch.setattr(gateway, "get_model_operation", status)
    assert client.chat([], MODEL, timeout=.2)[0] == result()["message"]
    assert times == [.25, .25, .5, .5] and len(gateway.creates) == 1


@pytest.mark.parametrize("cause,scope", [("deadline", "task"), ("invalid", "task"), ("connect", "task"),
                                         ("deadline", "system"), ("connect", "review")])
def test_unsent_prepared_key_is_released_locally(setup, monkeypatch, busy_release, cause, scope):
    from dataclasses import replace
    from ouroboros._usage_open_sets import expired_model_call
    from ouroboros.task_results import write_task_result
    from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage

    root, gateway, client = setup
    admitted, opened = [], []
    admit = transport.claudexor_credit_dispatch.admit_raw_create

    def after_admit(call):
        admit(call)
        admitted.append(call.invocation_id)

    def fail(*args, **kwargs):
        if cause == "invalid":
            raise ClaudexorUnavailable("model_request_invalid", "invalid", status_code=400)
        raise ClaudexorUnavailable("daemon_unreachable", "refused") from httpx.ConnectError("no connection")

    monkeypatch.setattr(transport.claudexor_credit_dispatch, "admit_raw_create", after_admit)
    monkeypatch.setattr(gateway, "create_model_operation", fail)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: opened.append(True) or gateway)
    owner = ua.current_usage_scope()
    if scope == "review":
        owner = replace(owner, review_slot_id="seat")
    elif scope == "system":
        owner = ua.UsageScope(drive_root=root, task_id="system:translation", non_task_operation=True)
    with ua.usage_scope(owner), pytest.raises(transport.ClaudexorModelNotDispatched):
        client.chat([], MODEL, model_poll_control=lambda: "deadline" if cause == "deadline" and admitted else None)
    row, = ledger(root)
    assert row["state"] == "unresolved" and busy_release == admitted == [row["attempt_id"]]
    write_task_result(root, "task-one", "cancelled", root_task_id="task-one")
    reconcile_abandoned_usage(root)
    assert not opened and not gateway.lookups and not gateway.cancels
    assert ledger(root)[0]["state"] == "released"
    assert not expired_model_call(row)


def test_last_lookup_after_miss_cannot_replay_create(tracked_round, engine_clock, monkeypatch):
    ctx, gateway, *_ = tracked_round
    create, lookup = gateway.create_model_operation, gateway.lookup_model_operation
    gateway.lose_create = True
    times = []

    def delayed(ref, **options):
        times.append(("lookup", engine_clock.now))
        if engine_clock.now < 2:
            raise ClaudexorUnavailable("model_operation_not_found", "not yet", status_code=404)
        return lookup(ref, **options)

    def posted(ref, **options):
        times.append(("create", engine_clock.now))
        return create(ref, **options)

    monkeypatch.setattr(gateway, "create_model_operation", posted)
    monkeypatch.setattr(gateway, "lookup_model_operation", delayed)
    assert ctx.llm.chat([], MODEL, caller_deadline_ts=engine_clock.end - 7)[0] == result()["message"]
    assert [kind for kind, _ in times] == ["create", "lookup", "lookup"]
    assert 2 <= times[-1][1] < 3 and len(gateway.accepted_operations) == 1


def test_an_open_spare_then_a_released_retry_cannot_redial_the_primary(main_call, monkeypatch):
    from tests._native_model_testing import A, B, C, SIBLING, THIRD, _BAD, _says, _scripted_round

    release = ua.release_pre_dispatch_attempt
    withheld = []

    def busy_once(reservation, error, **options):
        if not withheld and reservation.model == SIBLING:
            withheld.append(reservation.attempt_id)
            return ""
        return release(reservation, error, **options)

    monkeypatch.setenv("OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL", "2")
    monkeypatch.setattr(ua, "release_pre_dispatch_attempt", busy_once)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                          {A: [_BAD, _says("unexpected")], B: [_no_engine_connection], C: [_says(C)]})
    assert withheld and [payload["model"] for payload, _ in run.uploads] == [A, B, B]
    assert run.models == [A] and run.source == "same_route_refusal_no_resend"


def test_short_outage_keeps_polling_after_the_first_shortened_pause(setup, engine_clock, monkeypatch):
    _, gateway, client = setup
    gateway.pending = True
    probes = []

    def read(operation, **kwargs):
        probes.append(engine_clock.now)
        if engine_clock.now < .9:
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        gateway.pending = False
        return gateway.detail(0)

    monkeypatch.setattr(gateway, "get_model_operation", read)
    assert client.chat([], MODEL, timeout=1, model_role="light")[0] == result()["message"]
    assert probes == [.25, .5, .75, 1] and len(gateway.creates) == 1


def test_engine_returns_inside_last_long_pause_before_create(setup, engine_clock, monkeypatch):
    _, gateway, client = setup
    probes = []

    def opening(**kwargs):
        probes.append(engine_clock.now)
        if engine_clock.now < 10.5:
            raise ClaudexorUnavailable("daemon_not_answering", "busy")
        return gateway

    monkeypatch.setattr(transport, "ensure_owned_gateway", opening)
    assert client.chat([], MODEL, timeout=11)[0] == result()["message"]
    assert probes[-3:] == [10, 10.25, 10.5] and len(gateway.creates) == 1


@pytest.mark.parametrize("pause", [False, True])
def test_cutoff_before_sender_handoff_leaves_local_proof(setup, engine_clock, monkeypatch, busy_release, pause):
    from ouroboros.credit_admission_evidence import host_refused_create
    from ouroboros.task_results import write_task_result
    from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage

    root, gateway, client = setup

    def interrupt(_capture):
        if pause:
            monkeypatch.setattr("ouroboros.owner_pause.scope_fence", lambda: {"state": "requested"})
        else:
            engine_clock.now = 10

    monkeypatch.setattr(ua, "_observe_dispatched", interrupt)
    monkeypatch.setattr("ouroboros.owner_pause.submit_model", lambda *_: pytest.fail("submitted after cutoff"))
    opened = []
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda **_: opened.append(True) or gateway)
    with pytest.raises(transport._PhysicalSendNotStarted) as caught:
        client.chat([], MODEL, caller_dispatch_deadline_ts=engine_clock.end)
    assert caught.value.control_reason == ("owner_pause" if pause else "deadline")
    row, = ledger(root)
    assert row["state"] == "unresolved" and busy_release == [row["attempt_id"]]
    write_task_result(root, "task-one", "cancelled", root_task_id="task-one")
    reconcile_abandoned_usage(root)
    assert not opened and not gateway.lookups and not gateway.cancels and not gateway.creates
    assert host_refused_create(row, row["attempt_id"]) and row["physical_failure"]["cancel_pending"] is False
    assert ledger(root)[0]["state"] == "released"


@pytest.mark.parametrize("control", ["owner_pause", "cancelled"])
def test_task_control_wins_at_dispatch_cutoff(live_wait, engine_clock, monkeypatch, control):
    from ouroboros.model_wait import ModelWaitInterrupted

    root, gateway, client, waiter, *_ = live_wait
    admit = transport.claudexor_credit_dispatch.admit_raw_create

    def cutoff(invocation):
        admit(invocation)
        engine_clock.now = 10
        waiter.owner_control = lambda: control

    monkeypatch.setattr(transport.claudexor_credit_dispatch, "admit_raw_create", cutoff)
    with pytest.raises(ModelWaitInterrupted) as ended:
        client.chat([], MODEL, caller_dispatch_deadline_ts=engine_clock.end)
    assert ended.value.control_reason == control and not gateway.creates
    assert ledger(root)[0]["state"] == "released"
