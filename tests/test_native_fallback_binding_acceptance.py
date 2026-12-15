"""Independent #1407/#1409 native request proofs, proposed for the frozen candidate.

Uses existing main_call/setup fixtures and the real loop, rebind, LLMClient,
Claudexor serializer and physical ledger. No provider calls. Not run by the scout.
"""

from copy import deepcopy
from dataclasses import replace
import json
import queue
from types import SimpleNamespace

import pytest
import httpx

from ouroboros import context, failure_classification, llm_claudexor, loop
from ouroboros import loop_transport
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.model_wait import ModelWaitInterrupted
from ouroboros.tools.control_runtime import _switch_model
from tests._usage_store_testing import attempt_rows_in_start_order
from tests._cases import case_folders, chosen_rows
from tests._native_model_testing import (
    MODEL, ROUTE, ROUTE_B, ROUTE_C, _bounded_creates, _capacity_main, _loop_tools, _reply, _run_denial_loop,
    live_wait as live_wait, main_call as main_call, result, setup as setup,
)
from tests.test_llm_claudexor import ledger
from tests.test_nano_local_exact import _local_lane
@pytest.mark.parametrize(("primary_account", "role", "direct"), [
    pytest.param("account-a", "main", False, id='pinned-A-main-False'),
    pytest.param("account-a", "consciousness", True, id='pinned-A-consciousness-True'),
    pytest.param("", "main", True, id='Auto-main-True'),
])
def test_native_loop_fallback_then_symbolic_return_uses_real_role_account_and_fit(
        main_call, monkeypatch, role, direct, primary_account):
    """A -> B -> primary: equal model names do not make equal account/role bindings.

    The fallback MODEL is deliberately identical to the primary MODEL. A wrong
    fallback:0 role on return would send pin B, and a global-Main return from
    consciousness would send the decoy model/account. Both fail physical assertions.
    """
    ctx, gateway, owner, events, _decide, _observations = main_call
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "off")
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "4")
    monkeypatch.setenv("MCP_ENABLED", "false")
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "inline")
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL if role == "main" else "claudexor::codex=decoy-main")
    monkeypatch.setenv("OUROBOROS_MODEL_CONSCIOUSNESS", MODEL)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", MODEL)
    monkeypatch.delenv("USE_LOCAL_MAIN", raising=False)
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    pins = {"main": "decoy-main-pin", "consciousness": "decoy-consciousness-pin", "fallback": ["account-b"]}
    pins[role] = primary_account
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps(pins))
    # The primary's own lost answer takes one upstream observation first; a miss walks the configured routes.
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda *_args: False)

    # Metadata is the only route observation stub. _rebind_context_fit_plan,
    # task_model_binding and every physical preparation/send stay real.
    def route_evidence(task, **_kwargs):
        actual_role = task["model_role"]
        assert actual_role in (role, "fallback:0")
        assert task["model"] == MODEL and not task["use_local_model"]
        observed = task.get("model_route") or {}
        explicit = task.get("credential_profile_id")
        configured = "account-b" if actual_role == "fallback:0" else primary_account
        profile = (explicit if explicit is not None else configured) or observed.get("credentialProfileId") or "account-c"
        window = 240_000 if profile == "account-b" else 900_000
        return ({"model": MODEL, "provider": "claudexor"}, SimpleNamespace(
            route_fp=f"capacity-{profile}", status="confirmed", stale=False, window_tokens=window,
            source_id="codex", source="advertised", credential_profile_id=profile,
            account_fingerprint=f"fingerprint-{profile.removeprefix('account-')}"))

    monkeypatch.setattr(context, "_context_fit_route", route_evidence)
    ctx.context_fit_plan = replace(ctx.context_fit_plan, model_role=role, model_route=deepcopy(ROUTE))
    tools = _loop_tools(ctx, owner)
    tools._ctx.task_metadata = {"model_role": role}
    tools._ctx.is_direct_chat = direct
    tools._ctx.model_wait_context = owner
    owner.worker_slot_held = not direct
    original_tools = deepcopy([row for row in ctx.messages if row.get("role") == "tool"])
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}
    ctx.messages.append({"role": "user", "content": [{"type": "text", "text": "Keep the diagram"}, image]})
    return_call = {"id": "return-primary", "type": "function", "function": {
        "name": "switch_model", "arguments": json.dumps({"primary": "return"})}}
    answered_route = ROUTE if primary_account else ROUTE_C
    gateway.results = [
        result(outcome="unknown", route=ROUTE),
        _reply(ROUTE_B, {"role": "assistant", "content": "Returning to the original role.",
                         "tool_calls": [return_call]}),
        _reply(answered_route, {"role": "assistant", "content": "Primary answered after return."}),
    ]
    gateway.dispatch = ["unknown", "response_received", "response_received"]
    _bounded_creates(monkeypatch, gateway, 3)

    text, usage, trace = loop.run_llm_loop(
        ctx.messages, tools, ctx.llm, ctx.drive_logs, lambda *_args, **_kwargs: None,
        queue.Queue(), task_id="task-one", drive_root=ctx.drive_root, event_queue=events,
        initial_effort="high",
    )

    assert text == "Primary answered after return."
    assert len(gateway.uploads) == len(gateway.creates) == len(gateway.accepted_operations) == 3
    payloads = [payload for payload, _key in gateway.uploads]
    assert all(payload["model"] == "exact-model" for payload in payloads)
    assert payloads[1]["account"] == {"mode": "pin", "profileId": "account-b"}
    for index in (0, 2):
        account = payloads[index]["account"]
        if primary_account:
            assert account == {"mode": "pin", "profileId": "account-a"}
        else:
            assert account["mode"] == "auto" and "profileId" not in account
    # A returned Auto account is observation, not permission to convert Auto to pin C.
    assert tools._ctx.context_fit_plan.model_role == role
    assert tools._ctx.context_fit_plan.model_route["credentialProfileId"] == answered_route["credentialProfileId"]
    assert tools._ctx.primary_route == {"model": MODEL, "use_local": False, "role": role}
    request_manifests = [json.loads((ctx.drive_root / "observability" / "calls" / "task-one" /
                         f"{attempt}_model_request.json").read_text(encoding="utf-8"))
                         for attempt in gateway.creates]
    assert [manifest["model_role"] for manifest in request_manifests] == [role, "fallback:0", role]
    # One current row per attempt, in start order; each keeps its dispatch context.
    rows = attempt_rows_in_start_order(ctx.drive_root)
    assert [(row["state"], row["revision"]) for row in rows] == [("unresolved", 4), ("settled", 3), ("settled", 3)]
    assert rows[0]["physical_failure"]["stage"] == "raised_exception"
    dispatched = rows
    assert len({row["attempt_id"] for row in dispatched}) == 3
    # Each attempt's frame: the line its request is admitted at (the stated total less the reply floor) plus the reserve.
    assert [row["physical_context"]["capacity_total_tokens"] for row in dispatched] == [
        window - 8_192 + 65_536 for window in (900_000, 240_000, 900_000)]
    assert [row["physical_context"]["route_fp"] for row in dispatched] == [
        "capacity-account-a", "capacity-account-b", f"capacity-{answered_route['credentialProfileId']}"]
    assert usage["transport_recovery"]["previous_attempt"]["physical_attempt_id"] == dispatched[0]["attempt_id"]
    for payload in payloads:
        sent = payload["messages"]
        for completed in original_tools:
            matches = [row for row in sent if row.get("role") == "tool" and
                       row.get("tool_call_id") == completed["tool_call_id"]]
            assert len(matches) == 1 and matches[0]["content"] == completed["content"]
        assert any(image in row.get("content", []) for row in sent if isinstance(row.get("content"), list))
    returned_tool = [row for row in payloads[2]["messages"] if row.get("role") == "tool" and
                     row.get("tool_call_id") == "return-primary"]
    assert len(returned_tool) == 1 and "OK: switching to primary route" in returned_tool[0]["content"]
    assert [call["tool"] for call in trace["tool_calls"]] == ["switch_model"]


@pytest.mark.parametrize("direct", [False, True], ids=["queued", "direct"])
def test_accepted_get_404_recovers_same_native_operation_for_both_turns(live_wait, monkeypatch, direct):
    root, gateway, client, owner, _events, _decide = live_wait
    owner.tool_context = SimpleNamespace(task_id="task-one", is_direct_chat=direct, task_metadata={})
    owner.worker_slot_held = not direct
    gateway.pending = True
    original_get = gateway.get_model_operation
    observed_reads = []

    def read(operation_id, **kwargs):
        observed_reads.append(operation_id)
        if len(observed_reads) <= 2:
            raise ClaudexorUnavailable("http_404", "accepted operation temporarily not readable", status_code=404)
        gateway.pending = False
        return original_get(operation_id, **kwargs)

    monkeypatch.setattr(gateway, "get_model_operation", read)
    monkeypatch.setattr(llm_claudexor, "read_owned_gateway", lambda: gateway)
    now = [0.0]
    monkeypatch.setattr(llm_claudexor, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds)))
    _bounded_creates(monkeypatch, gateway, 1)
    message, usage = client.chat([{"role": "user", "content": "recover this response"}], MODEL,
                                 model_role="main", timeout=1)
    assert message == result()["message"]
    assert observed_reads == ["op-0"] * 3
    assert len(gateway.uploads) == len(gateway.creates) == len(gateway.accepted_operations) == 1
    assert [(row["state"], row["revision"]) for row in ledger(root)] == [("settled", 3)]
    assert len(usage["ledger_attempt_ids"]) == 1 and not gateway.cancels
    events = [json.loads(line) for line in (root / "logs/events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(event.get("detail") == "same_model_operation_rejoined" for event in events)


def test_lost_create_reply_without_operation_id_cannot_authorize_new_generation(main_call, monkeypatch):
    """A generic create 4xx is not model_request_invalid: accepted custody may exist.

    Same-key rereads are allowed. After the second lost reply the scripted owner
    stops observation; neither another physical id nor a fallback send is allowed.
    An immediate honest recoverable-unknown terminal is also no-new-generation.
    """
    ctx, gateway, owner, events, _decide, _observations = main_call
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "off")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-b"]}))
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable",
                        lambda *_args, **_kwargs: pytest.fail("metadata cannot authorize a new generation"))
    tools = _loop_tools(ctx, owner)
    tools._ctx.is_direct_chat = True
    owner.worker_slot_held = False
    create = gateway.create_model_operation
    original_key = []

    def lost_reply(ref, *, idempotency_key, **kwargs):
        if original_key and idempotency_key != original_key[0]:
            pytest.fail("lost create reply caused a NEW physical id/fallback generation")
        original_key[:] = [idempotency_key]
        create(ref, idempotency_key=idempotency_key, **kwargs)  # engine accepted; host never sees its id
        raise ClaudexorUnavailable("http_404", "create reply lost after admission", status_code=404)

    monkeypatch.setattr(gateway, "create_model_operation", lost_reply)
    monkeypatch.setattr(llm_claudexor, "read_owned_gateway", lambda: gateway)
    owner.owner_control = lambda: "cancelled" if len(gateway.creates) >= 2 else None
    now = [0.0]
    monkeypatch.setattr(llm_claudexor, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds)))
    with pytest.raises(ModelWaitInterrupted, match="cancelled"):
        loop.run_llm_loop(
            ctx.messages, tools, ctx.llm, ctx.drive_logs, lambda *_args, **_kwargs: None,
            queue.Queue(), task_id="task-one", drive_root=ctx.drive_root, event_queue=events, initial_effort="high",
        )
    assert len(gateway.accepted_operations) == len(gateway.uploads) == 1
    assert set(gateway.creates) == {original_key[0]}
    assert gateway.uploads[0][0]["account"] == {"mode": "pin", "profileId": "account-a"}
    rows = ledger(ctx.drive_root)
    assert [(row["state"], row["revision"]) for row in rows] == [("unresolved", 4)]
    assert rows[0]["physical_failure"]["stage"] == "raised_exception"
    assert len({row["attempt_id"] for row in rows}) == 1
    assert not gateway.acks


def test_duplicate_model_slots_keep_their_distinct_native_accounts(main_call, monkeypatch):
    ctx, gateway, owner, events, _decide, _observations = main_call
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{MODEL},{MODEL}")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-b", "account-c"]}))
    # The primary's own lost answer takes one upstream observation first; a miss walks both configured slots.
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda *_args: False)
    tools = _loop_tools(ctx, owner)
    gateway.results = [result(outcome="unknown", route=ROUTE), result(outcome="unknown", route=ROUTE_B),
                       _reply(ROUTE_C, {"role": "assistant", "content": "Third account answered."})]
    gateway.dispatch = ["unknown", "unknown", "response_received"]
    _bounded_creates(monkeypatch, gateway, 3)
    text, _usage, _trace = loop.run_llm_loop(
        ctx.messages, tools, ctx.llm, ctx.drive_logs, lambda *_args, **_kwargs: None,
        queue.Queue(), task_id="task-one", drive_root=ctx.drive_root, event_queue=events)
    assert text == "Third account answered."
    assert [payload["account"] for payload, _ in gateway.uploads] == [
        {"mode": "pin", "profileId": pin} for pin in ("account-a", "account-b", "account-c")]
    assert tools._ctx.context_fit_plan.model_role == "fallback:1"
    assert [row["state"] for row in ledger(ctx.drive_root)].count("unresolved") == 2


@pytest.mark.parametrize(("wire", "status", "reason", "refusal"), [
    ("http", 401, "auth", "api_key_auth"),
    ("http-damaged", 401, "", ""),
    ("http-unread", 401, "", ""),
    ("http-with-usage", 401, "", ""),
    ("sse", 402, "unavailable", "api_key_billing"),
    ("sse", 400, "", ""),
])
def test_primary_wait_honors_a_direct_api_access_refusal(main_call, monkeypatch, status, reason, refusal, wire):
    """A declared wait must not be undone by a paid fallback merely because access uses an API key. A stream's
    refusal is the frame this very attempt retained from its wire, which proves the key's own refusal."""
    from ouroboros import usage_accounting as ua
    from ouroboros.llm_attempt import _attempt_request, _candidate_before_dispatch

    ctx, gateway, owner, events, _decide, _observations = main_call
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", MODEL)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    ctx.active_model = "openai::primary-test"
    ctx.context_fit_plan = replace(ctx.context_fit_plan, model=ctx.active_model, provider="openai", model_route={})
    ctx.tools._ctx.context_fit_plan = ctx.context_fit_plan
    ctx.tools._ctx.primary_route = {"model": ctx.active_model, "use_local": False, "role": "main"}
    ctx.tools._ctx.model_wait_context = owner
    _switch_model(ctx.tools._ctx, primary="wait")
    sent = []
    original_send = ctx.llm._chat_remote

    def send(target, messages, schemas, *args, **kwargs):
        if target["provider"] != "openai":
            return original_send(target, messages, schemas, *args, **kwargs)
        assert target["provider"] == "openai"
        sent.append(target["provider"])
        body = {"messages": deepcopy(messages), "tools": schemas or [], "model": "primary-test"}
        request = _attempt_request(target, body)

        def refused():
            if wire == "sse":
                from ouroboros.llm_stream import consume_stream
                frame = b"data: " + json.dumps({"error": {"code": status, "message": "Access refused"}}).encode() + b"\n\n"
                consume_stream(SimpleNamespace(headers={}, close=lambda: None, iter_bytes=lambda: iter([frame])))
            opts = {"http-damaged": {"content": b'{"error":'}, "http-unread": {"stream": httpx.ByteStream(b"")},
                    "http-with-usage": {"json": {"error": {"code": 401}, "usage": {"prompt_tokens": 10}}}}
            raise httpx.HTTPStatusError("Access refused", request=httpx.Request("POST", "https://fixture.invalid"),
                                       response=httpx.Response(status, **opts.get(wire, {})))

        return ua.execute_physical_attempt(request, refused, before_dispatch=_candidate_before_dispatch(body, request))

    monkeypatch.setattr(ctx.llm, "_chat_remote", send)
    monkeypatch.setattr(ctx.llm, "claudexor_model_sources", lambda: pytest.fail("API wait has no subscription observer"))
    owner.owner_control = lambda: "cancelled" if any(row.get("state") == "waiting" for row in owner.waits.values()) else None
    if wire.startswith("http-"):
        assert loop._call_round_model(ctx)[0] is None
        assert not owner.waits and sent == ["openai"] and gateway.creates == []
        attempt, = ledger(ctx.drive_root)
        assert attempt["state"] == "unresolved" and attempt.get("cost_usd") is None and not attempt.get("cost_final")
        return
    if not reason:  # Invalid request is not unavailable access: ordinary fallback still works.
        from ouroboros.loop_model_call import _recover_failed_round
        assert loop._call_round_model(ctx)[0] is None
        gateway.results = [_reply(ROUTE_B, {"role": "assistant", "content": "Alternative accepted the request."})]
        gateway.dispatch = ["response_received"]
        reply, *_ = _recover_failed_round(ctx, ctx.tools, None, None, context_fit_plan=ctx.context_fit_plan,
            active_context_mode="max", emit_progress=lambda *_a, **_k: None)
        assert reply["content"] == "Alternative accepted the request."
        assert not owner.waits and sent == ["openai"] and len(gateway.creates) == 1
        return
    with pytest.raises(ModelWaitInterrupted, match="cancelled"):
        loop._call_round_model(ctx)
    waits = [row for row in list(events.queue) if row.get("type") == "task_model_wait"]
    assert waits[0]["state"] == "waiting" and (waits[0]["reason"], waits[0].get("refusal_code")) == (reason, refusal)
    assert waits[0]["availability_observation"] == "unavailable" and waits[0]["auto_continue"] is False
    assert waits[0]["credential_harness"] == "" and waits[-1]["resolution"] == "cancelled"
    assert sent == ["openai"] and gateway.creates == []
    if wire == "http":
        attempt, = ledger(ctx.drive_root)
        assert attempt["state"] == "unresolved" and attempt.get("cost_usd") is None and not attempt.get("cost_final")


@pytest.mark.parametrize("primary_account,fallback_account", [("account-a", "account-b"), ("", "account-b"), ("account-a", "")])
def test_transient_fallback_keeps_other_native_account_available(main_call, monkeypatch, primary_account, fallback_account):
    from ouroboros import loop_model_call

    ctx, gateway, owner, _events, _decide, _observations = main_call
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": primary_account, "fallback": ["decoy"]}))
    owner.overrides["fallback:0"] = {"model_account_override": fallback_account}
    inner = ctx.tools._ctx
    inner.primary_route = {"model": MODEL, "use_local": False, "role": "main"}
    ctx.accumulated_usage["_last_llm_error_kind"] = "provider_transient"
    gateway.results = [_reply(ROUTE_B, {"role": "assistant", "content": "Other account answered."})]
    gateway.dispatch = ["response_received"]
    _bounded_creates(monkeypatch, gateway, 1)
    reply, *_ = loop_model_call._run_cross_model_fallback_chain(
        llm=ctx.llm, ctx=inner, tools=ctx.tools, messages=ctx.messages, active_model=MODEL,
        active_use_local=False, tool_schemas=[], active_effort="high", max_retries=1,
        drive_logs=ctx.drive_logs, task_id=inner.task_id, round_idx=1, event_queue=ctx.event_queue,
        accumulated_usage=ctx.accumulated_usage, task_type="task", emit_progress=lambda *_a, **_k: None,
        context_fit_plan=ctx.context_fit_plan, active_context_mode="max")
    assert reply["content"] == "Other account answered."
    sent = gateway.uploads[0][0]["account"]
    if fallback_account:
        assert sent == {"mode": "pin", "profileId": fallback_account}
    else:
        assert sent["mode"] == "auto" and "profileId" not in sent
    assert loop_model_call._route_follows([(MODEL, "fallback:0", False, False)])


@pytest.mark.parametrize(("primary_account", "choice"), [("account-a", "return"), ("", "wait")])
def test_primary_choice_survives_shared_cold_continuation(main_call, monkeypatch, choice, primary_account):
    from ouroboros import budget_pause, loop_routes, owner_wait
    from ouroboros.model_slots import route_binding

    ctx, _gateway, owner, _events, _decide, _observations = main_call
    # This route-only fixture has no resident or current tool catalog.
    monkeypatch.setattr(ctx.tools, "schemas", lambda: [], raising=False)
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)  # the primary follows Main: its current slot is this model
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "decoy", "fallback": ["account-b"]}))
    owner.overrides["main"] = {"model_account_override": primary_account}
    inner = ctx.tools._ctx
    inner.model_wait_context = owner
    inner.active_effort, inner.active_use_local = "high", False
    inner.context_fit_plan = replace(ctx.context_fit_plan, model_role="fallback:0")
    inner.primary_route = {"model": MODEL, "use_local": False, "role": "main"}
    loop._reset_turn_state(inner)
    assert "OK:" in _switch_model(inner, primary=choice)
    inner._route_facts_pending = "dated refusal fact"
    state = owner_wait.continuation_state(inner, ctx.messages, {}, {}, 1, [], set())
    # JSON storage and a fresh turn can replace the initial role before restore.
    state = json.loads(json.dumps(state))
    loop._reset_turn_state(inner)
    inner.primary_route = {"model": "decoy", "use_local": False, "role": "fallback:0"}
    inner.budget_drive_root = inner.drive_root = ctx.drive_root
    state["_pause_row"] = {"pause_id": "primary-pause", "state": budget_pause.STATE_RESUME_GRANTED,
                           "rail": budget_pause.RAIL_GLOBAL_EXHAUSTED, "grant": {"grant_id": "owner-resume"}}
    budget_pause.set_budget_pause(ctx.drive_root, inner.task_id, state["_pause_row"])
    model, effort, local, mode, _round, restored_plan = budget_pause.resume_paused_loop(
        ctx.tools, state, ctx.messages, {}, {}, set(), budget_remaining_usd=5.0)
    assert budget_pause.budget_pause_row(ctx.drive_root, inner.task_id)["state"] == budget_pause.STATE_RESUMED
    assert any("after an explicit Resume (" in str(row.get("content")) for row in ctx.messages)  # a grant naming nobody
    model, local, effort, plan, _mode = loop_routes._apply_round_route_overrides(
        inner, ctx.tools, ctx.messages, (model, local, effort), restored_plan, mode, "max", [])
    assert plan.model_role == "main" and inner.route_wait_on_primary is (choice == "wait")
    assert route_binding(model, local, plan.model_role, overrides=owner.overrides) == (MODEL, False, primary_account)
    assert inner.primary_route == {"model": MODEL, "use_local": False, "role": "main"}
    assert inner._route_facts_pending == "dated refusal fact" and effort == "high"


_REFUSAL_CASES = [
    (wire, status, ending) for wire in ("managed", "http", "sse")
    for status in (429, 503, 529) for ending in ("answer", "stop", "deadline")
] + [("managed", 503, "wrap")]

# All wire/status, wire/ending and status/ending pairs. The complete table below
# proves that each wire/status becomes the same refusal policy before an ending
# is applied; these cases additionally compose it with the loop and real ledger.
_REFUSAL_LOOP_CASES = [
    (wire, status, ("answer", "stop", "deadline")[(wire_index + status_index) % 3])
    for wire_index, wire in enumerate(("managed", "http", "sse"))
    for status_index, status in enumerate((429, 503, 529))
] + [("managed", 503, "wrap")]


def _wire_refusal(wire, status):
    if wire == "managed":
        return llm_claudexor.ClaudexorModelError(json.loads(json.dumps({
            "code": "provider_failed", "message": "Upstream refused", "retryable": True,
            "context": {"httpStatus": status}})), model_role="main", route=ROUTE)
    if wire == "sse":
        from ouroboros.llm_stream import ChatAccumulator, ProviderStreamError

        with pytest.raises(ProviderStreamError) as raised:
            ChatAccumulator().accept("message", json.dumps({
                "error": {"code": status, "message": "Temporary refusal"}}))
        return raised.value
    return httpx.HTTPStatusError("Temporary refusal",
        request=httpx.Request("POST", "https://fixture.invalid"), response=httpx.Response(status))


def test_primary_refusal_policy_preserves_every_wire_status_and_ending(subtests, tmp_path, monkeypatch):
    case_paths = case_folders(tmp_path)
    for wire, status, ending in _REFUSAL_CASES:
        tmp_path = next(case_paths)
        with subtests.test(wire=wire, status=status, ending=ending), monkeypatch.context() as monkeypatch:
            from datetime import datetime, timezone
            from ouroboros.loop_llm_call import classify_llm_exception
            from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
            from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN

            refusal = classify_llm_exception(_wire_refusal(wire, status))
            assert (refusal.kind, refusal.retry_same_request, refusal.status_code) == ("provider_transient", True, status)
            if wire == "managed":
                payload = llm_claudexor._request({"source": ROUTE["source"], "resolved_model": ROUTE["model"]},
                    [{"role": "user", "content": "Keep waiting on the primary."}], None,
                    {"model_role": "main", "model_account_override": "account-a", "prospective": True})
                assert json.loads(json.dumps(payload))["account"] == {"mode": "pin", "profileId": "account-a"}
            ctx = SimpleNamespace(route_wait_on_primary=True, is_direct_chat=ending != "wrap", task_metadata={})
            assert not loop_transport.fallback_chain_allowed(ctx, refusal.kind, None)
            ctx.route_wait_on_primary = False
            assert loop_transport.fallback_chain_allowed(ctx, refusal.kind, None)
            ctx.route_wait_on_primary = True
            now, waits, notes = [1000.0], [], []
            monkeypatch.setattr(loop_transport, "time", SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[0]))

            def sleep(seconds, _wake):
                waits.append(seconds)
                now[0] += seconds
                return False

            monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", sleep)
            common = {"drive_logs": tmp_path, "task_id": "task-one", "model": MODEL,
                      "emit_progress": lambda text, **_kw: notes.append(text)}
            episode = loop_transport.reconcile_transport_wait(None, ctx, msg_present=False, error_kind=refusal.kind, **common)
            assert episode.wait_cause == refusal.kind and episode.interactive is (ending != "wrap")
            step = {**common, "tools": SimpleNamespace(_ctx=ctx), "drive_root": None,
                    "incoming_messages": None, "owner_msg_seen": set()}
            assert loop_transport.transport_wait_step(episode, error_kind=refusal.kind, **step)
            assert waits == [4.0]
            if ending == "answer":
                # Another real refusal preserves this episode: it cannot reset its
                # pacing or claim that an available catalog was a recovered generation.
                assert loop_transport.reconcile_transport_wait(episode, ctx, msg_present=False,
                                                               error_kind=refusal.kind, **common) is episode
                assert loop_transport.transport_wait_step(episode, error_kind=refusal.kind, **step)
                assert waits == [4.0, 8.0] and episode.redials == 2
                assert loop_transport.reconcile_transport_wait(episode, ctx, msg_present=True,
                                                               error_kind="", **common) is None
            else:
                control = {"stop": REASON_OWNER_STOPPED_DIRECT_TURN, "wrap": REASON_OWNER_REQUESTED_FINALIZATION}.get(ending, "")

                def terminal(**facts):
                    assert facts["error_kind"] == facts["wait_cause"] == refusal.kind
                    assert facts["control_reason"] == control
                    return loop_transport.provider_terminal_fallback_text(
                        {"_last_llm_error_kind": refusal.kind, "_last_llm_status_code": status},
                        is_context_overflow=False, is_transport_wait=True, is_deadline_exhausted=ending == "deadline",
                        waited_sec=facts["waited_sec"], interactive=facts["interactive"],
                        control_reason=facts["control_reason"], wait_cause=facts["wait_cause"])

                if ending == "deadline":
                    ctx.task_metadata["deadline_at"] = datetime.fromtimestamp(now[0] - 1, timezone.utc).isoformat()
                    assert not loop_transport.transport_wait_step(episode, error_kind="deadline_exhausted", **step)
                    notice = terminal(error_kind=refusal.kind, wait_cause=episode.wait_cause,
                                      waited_sec=episode.waited_sec, interactive=episode.interactive, control_reason="")
                else:
                    notice = loop_transport.finalize_now_transport_terminal(episode, drive_logs=tmp_path,
                        task_id="task-one", model=MODEL, handle_provider_unavailable=terminal, control_reason=control)
                assert "No new summary request was sent" in notice
                assert "provider connection was unavailable" not in notice and "$0" not in notice
                assert "refusing requests" in notice
                assert waits == [4.0] and episode.redials == 1
            assert any("primary provider temporarily refused" in note for note in notes)
            assert not any("$0" in note or "connection restored" in note.lower() for note in notes)
            if ending == "wrap":
                assert any(note.endswith("Stop cancels.") for note in notes)
            events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            assert events[0]["detail"] == refusal.kind
            assert events[-1]["phase"] == ("recovered" if ending == "answer" else "ended")


@pytest.mark.parametrize("wire,status,ending", chosen_rows(_REFUSAL_LOOP_CASES, 0, 4, 9))
def test_primary_refusal_wait_paces_real_requests_without_catalog_recovery(
        main_call, monkeypatch, wire, status, ending):
    from datetime import datetime, timedelta, timezone
    from ouroboros import loop_llm_call, owner_mailbox, usage_accounting as ua
    from ouroboros.llm_attempt import _attempt_request, _candidate_before_dispatch
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN

    ctx, gateway, owner, events, _decide, _observations = main_call
    primary = MODEL if wire == "managed" else "openai::primary-test"
    for key, value in {"OUROBOROS_CONTEXT_MODE": "max", "OUROBOROS_TASK_REVIEW_MODE": "off",
                       "OUROBOROS_SAFETY_MODE": "off", "MCP_ENABLED": "false",
                       "OUROBOROS_TRANSIENT_RETRY_MAX": "6", "OUROBOROS_MODEL_FALLBACKS": MODEL,
                       "OPENAI_API_KEY": "fixture-key"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-b"]}))
    ctx.context_fit_plan = replace(ctx.context_fit_plan, model=primary,
        provider="claudexor" if wire == "managed" else "openai", model_route=ROUTE if wire == "managed" else {})
    tools = _loop_tools(ctx, owner)
    tools._ctx.task_model_override, tools._ctx.is_direct_chat = primary, ending != "wrap"
    tools._ctx.model_wait_context = owner
    owner.worker_slot_held = ending == "wrap"
    wait_call = {"id": "wait-primary", "type": "function", "function": {
        "name": "switch_model", "arguments": json.dumps({"primary": "wait"})}}
    first = {"role": "assistant", "content": "", "tool_calls": [wait_call]}
    final = {"role": "assistant", "content": "The primary answered."}
    failures = 12
    gateway.results = [_reply(ROUTE, first)] + [result(outcome="failed", problem={
        "code": "provider_failed", "message": "Upstream refused", "retryable": True,
        "context": {"httpStatus": status}}) for _ in range(failures)] + [_reply(ROUTE, final)]
    gateway.dispatch = ["response_received"] * (failures + 2)
    _bounded_creates(monkeypatch, gateway, failures + 2)
    sent = []
    if wire != "managed":
        def send(target, messages, schemas, *args, **kwargs):
            assert target["provider"] == "openai", "a chosen primary wait must not dispatch a fallback"
            sent.append(target["provider"])
            body = {"messages": deepcopy(messages), "tools": schemas or [], "model": "primary-test"}
            request = _attempt_request(target, body)
            def physical():
                if len(sent) in (1, failures + 2):
                    return (first if len(sent) == 1 else final), {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.01, "cost_final": True}
                if wire == "sse":
                    from ouroboros.llm_stream import ChatAccumulator
                    ChatAccumulator().accept("message", json.dumps({"error": {"code": status, "message": "Temporary refusal"}}))
                raise httpx.HTTPStatusError("Temporary refusal", request=httpx.Request("POST", "https://fixture.invalid"),
                                           response=httpx.Response(status))
            return ua.execute_physical_attempt(request, physical,
                extractor=lambda value: (value[1], 0.01, True), before_dispatch=_candidate_before_dispatch(body, request))
        monkeypatch.setattr(ctx.llm, "_chat_remote", send)
    def no_probe(*_a, **_kw):
        pytest.fail("an available catalog does not prove generation recovery")
    monkeypatch.setattr(ctx.llm, "claudexor_model_catalog", no_probe)
    monkeypatch.setattr(ctx.llm, "claudexor_model_sources", no_probe)
    bursts, waits, notes = [], [], []
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda seconds, *_a, **_k: bursts.append(seconds) or True)
    def pause(seconds, _wake):
        waits.append(seconds)
        if ending in {"stop", "wrap"}:
            from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
            reason = REASON_OWNER_STOPPED_DIRECT_TURN if ending == "stop" else REASON_OWNER_REQUESTED_FINALIZATION
            msg_id = "stop-primary-wait"
            if ending == "wrap":
                from ouroboros import cancel_intents
                from supervisor.owner_stop import owner_stop_control_id
                intent = cancel_intents.request_cancel(ctx.drive_root, "task-one",
                    requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
                msg_id = owner_stop_control_id(intent)
            owner_mailbox.write_owner_message(ctx.drive_root, reason, "task-one",
                msg_id=msg_id, kind=owner_mailbox.KIND_FINALIZE_NOW)
        elif ending == "deadline":
            tools._ctx.task_metadata["deadline_at"] = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
        return ending != "answer"
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", pause)
    text, usage, _trace = loop.run_llm_loop(
        ctx.messages, tools, ctx.llm, ctx.drive_logs, lambda text, **_kw: notes.append(text), queue.Queue(),
        task_id="task-one", drive_root=ctx.drive_root, event_queue=events)
    attempts = len(gateway.creates) if wire == "managed" else len(sent)
    assert attempts == (failures + 2 if ending == "answer" else 7)
    assert waits == ([4.0, 8.0] if ending == "answer" else [4.0])
    expected_bursts = [4.0, 8.0, 16.0, 32.0, 60.0] * (2 if ending == "answer" else 1)
    assert len(bursts) == len(expected_bursts) and all(
        0.75 * b <= s <= 1.25 * b for s, b in zip(bursts, expected_bursts))
    assert not owner.waits  # no immediate resource_available row/new paid call loop
    if wire == "managed":
        assert all(payload["account"] == {"mode": "pin", "profileId": "account-a"} for payload, _ in gateway.uploads)
    rows = ledger(ctx.drive_root)  # one current row per attempt: every sent attempt
    assert sum(row["state"] in {"dispatched", "settled", "unresolved"} for row in rows) == attempts
    assert not any(row["state"] == "released" for row in rows)
    assert any("primary provider temporarily refused" in note for note in notes)
    assert not any("$0" in note or "connection restored" in note.lower() for note in notes)
    if ending == "answer":
        assert text == final["content"]
    else:
        notice = usage.get("terminal_provider_notice", text)
        if ending == "stop":
            assert "owner stopped this chat turn" in notice
        else:
            assert "No new summary request was sent" in notice
        if ending == "wrap":
            assert "owner requested Wrap up while the primary provider was refusing requests" in notice
            assert any(note.endswith("Stop cancels.") for note in notes)
        assert "provider connection was unavailable" not in notice and "$0" not in notice


# --- a received, settled Codex content-policy denial ends its request (synthetic engine facts only) -----
_DENIAL = {"code": "provider_failed", "message": "Synthetic refusal text.", "retryable": False,
           "context": {"vendorCode": "cyber_policy"}}
_BAD_REQUEST = {"code": "invalid_request", "message": "Synthetic bad request.", "retryable": False,
                "context": {"httpStatus": 400, "vendorCode": "invalid_value"}}
_WORDS = "Codex content-policy denial"


def _denial_main(monkeypatch, ctx, owner, *, fallbacks):
    for key, value in {"OUROBOROS_CONTEXT_MODE": "max", "OUROBOROS_TASK_REVIEW_MODE": "off", "MCP_ENABLED": "false", "OUROBOROS_MAX_ROUNDS": "4",
                       "OUROBOROS_IMAGE_INPUT_MODE": "inline", "OUROBOROS_MODEL": MODEL,
                       "OUROBOROS_MODEL_FALLBACKS": ",".join([MODEL] * fallbacks)}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("USE_LOCAL_MAIN", raising=False)
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-b", "account-c"][:fallbacks]}))

    def route_evidence(task, **_kwargs):
        configured = {"main": "account-a", "fallback:0": "account-b", "fallback:1": "account-c"}[task["model_role"]]
        explicit = task.get("credential_profile_id")
        profile = (explicit if explicit is not None else configured) or "account-c"
        return ({"model": MODEL, "provider": "claudexor"}, SimpleNamespace(
            route_fp=f"capacity-{profile}", status="confirmed", stale=False, window_tokens=900_000, source_id="codex",
            source="advertised", credential_profile_id=profile,
            account_fingerprint=f"fingerprint-{profile.removeprefix('account-')}"))

    monkeypatch.setattr(context, "_context_fit_route", route_evidence)
    ctx.context_fit_plan = replace(ctx.context_fit_plan, model_role="main", model_route=deepcopy(ROUTE))
    tools = _loop_tools(ctx, owner)
    tools._ctx.task_metadata = {"model_role": "main"}
    tools._ctx.is_direct_chat = True
    tools._ctx.model_wait_context = owner
    owner.worker_slot_held = False
    return tools


def _decoys(count=4):
    return [_reply(ROUTE_B, {"role": "assistant", "content": "A re-send or alternative answered."}) for _ in range(count)]


@pytest.mark.parametrize("fallbacks", [1, 2], ids=["one-alternative", "two-alternatives"])
def test_primary_denial_sends_nothing_after_it_through_the_real_main_walk(main_call, monkeypatch, fallbacks):
    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _denial_main(monkeypatch, ctx, owner, fallbacks=fallbacks)
    gateway.results = [result(outcome="failed", problem=deepcopy(_DENIAL)), *_decoys()]
    gateway.dispatch = ["response_received"] * len(gateway.results)
    _bounded_creates(monkeypatch, gateway, 1)
    text, usage, _trace = _run_denial_loop(ctx, tools, events)
    notice = usage.get("terminal_provider_notice", text)
    assert "A re-send or alternative answered." not in text
    assert len(gateway.uploads) == len(gateway.creates) == len(gateway.acks) == 1
    rows = attempt_rows_in_start_order(ctx.drive_root)
    assert len(rows) == 1 and rows[0]["state"] == "settled"
    assert _WORDS in notice and "cyber_policy" not in notice and "Synthetic" not in notice


def test_denial_from_the_first_alternative_sends_nothing_after_it(main_call, monkeypatch):
    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _denial_main(monkeypatch, ctx, owner, fallbacks=2)  # a second alternative is still eligible
    gateway.results = [result(outcome="failed", problem=deepcopy(_BAD_REQUEST)),
                       result(outcome="failed", problem=deepcopy(_DENIAL), route=ROUTE_B), *_decoys()]
    gateway.dispatch = ["response_received"] * len(gateway.results)
    _bounded_creates(monkeypatch, gateway, 2)
    text, usage, _trace = _run_denial_loop(ctx, tools, events)
    assert [payload["account"] for payload, _key in gateway.uploads] == [
        {"mode": "pin", "profileId": "account-a"}, {"mode": "pin", "profileId": "account-b"}]
    assert len(gateway.creates) == len(gateway.acks) == 2
    assert attempt_rows_in_start_order(ctx.drive_root)[-1]["state"] == "settled"
    assert "A re-send or alternative answered." not in text
    assert _WORDS in usage.get("terminal_provider_notice", text)


@pytest.mark.parametrize(("vendor_code", "spare", "kind", "reason", "notice"), [
    ("server_is_overloaded", "small", "provider_transient", "provider_unavailable", "reported overload"),
    ("", "small", "provider_transient", "provider_unavailable", "returned a server error"),
    ("server_is_overloaded", "fits", None, "final_message", ""),
    ("context_length_exceeded", "small", "context_overflow", "context_capacity", "Context-size recovery ended"),
    ("server_is_overloaded", "later-failure", "bad_request", "provider_unavailable", "a rejected request"),
    ("server_is_overloaded", "fitting-400", "bad_request", "provider_unavailable", "a rejected request"),
    ("invalid_value", "later-503", "provider_transient", "provider_unavailable", "returned a server error"),
    ("invalid_value", "small", "bad_request", "provider_unavailable", "a rejected request"),
    ("rate_limit_exceeded", "small", "provider_transient", "provider_unavailable", "a rate limit"),
    ("rate_limit_exceeded", "fitting-400", "bad_request", "provider_unavailable", "a rejected request"),
    ("server_is_overloaded", "sse-small", "provider_transient", "provider_unavailable", "reported overload"),
    ("server_error", "sse-small", "provider_transient", "provider_unavailable", "returned a server error"),
    ("server_is_overloaded", "sse-none", "provider_transient", "provider_unavailable", "reported overload"),
    ("server_error", "sse-none", "provider_transient", "provider_unavailable", "returned a server error"),
    ("invalid_value", "sse-none", "bad_request", "provider_unavailable", "a rejected request"),
    ("invalid_request_error", "sse-none", "bad_request", "provider_unavailable", "a rejected request"),
])
def test_native_fallback_local_size_is_not_the_rounds_deciding_failure(main_call, monkeypatch, vendor_code,
                                                                      spare, kind, reason, notice):
    from ouroboros.context_anchor import CONTEXT_REFUSAL_ROUND_KEY
    from ouroboros.context_view_facts import FALLBACK_PRESEND_SIZE_KEY, SIZE_REFUSAL_KEY
    from ouroboros.outcomes import derive_loop_outcome

    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _capacity_main(monkeypatch, ctx, owner, fallback_window=400_000 if spare in {"fits", "fitting-400"} else 150_000,
                           third=spare in {"later-failure", "later-503"})
    if spare == "sse-none":
        monkeypatch.delenv("OUROBOROS_MODEL_FALLBACKS")
    size = vendor_code == "context_length_exceeded"
    primary_bad = size or vendor_code in {"invalid_value", "invalid_request_error"}
    primary_rate_limited = vendor_code == "rate_limit_exceeded"
    sse = spare.startswith("sse-")
    first_count = 1 if primary_bad else 6
    if size:  # this control supplies no successful reduction; refusal passes have their own tests
        monkeypatch.setattr("ouroboros.loop_model_call._apply_refusal_pass", lambda *_a, **_kw: False)
    gateway.results = [result(outcome="failed", route=ROUTE, problem={
        "code": "invalid_request" if primary_bad and not sse else "provider_failed", "message": "Synthetic provider reply",
        "retryable": not (primary_bad or sse), "context": ({"httpStatus": 400 if primary_bad else 429 if primary_rate_limited else 503}
            if not sse and vendor_code not in {"server_is_overloaded", "server_error"} else {})
            | ({"vendorCode": vendor_code} if vendor_code else {}) | ({"stage": "event"} if sse else {})
            | ({"parameter": "reasoning.effort"} if sse and vendor_code == "invalid_value" else {}),
    })] * first_count
    if spare == "fits":
        gateway.results.append(_reply(ROUTE_B, {"role": "assistant", "content": "Spare answered"}))
    if spare in {"later-failure", "fitting-400"}:
        gateway.results.append(result(outcome="failed", route=ROUTE_B, problem={
            "code": "unsupported_parameter", "message": "Synthetic unsupported parameter", "retryable": False,
            "context": {"httpStatus": 400},
        }))
    if spare == "later-503":
        gateway.results.extend([result(outcome="failed", route=ROUTE_B, problem={
            "code": "provider_failed", "message": "Synthetic service unavailable", "retryable": True,
            "context": {"httpStatus": 503},
        })] * failure_classification.attempts_per_model())
    gateway.dispatch = ["response_received"] * len(gateway.results)
    _bounded_creates(monkeypatch, gateway, len(gateway.results))

    notes = []
    text, usage, trace = loop.run_llm_loop(ctx.messages, tools, ctx.llm, ctx.drive_logs, lambda text, **_kw: notes.append(text),
                                         queue.Queue(), task_id="task-one", drive_root=ctx.drive_root,
                                         event_queue=events, initial_effort="high")
    accounts = [payload["account"]["profileId"] for payload, _key in gateway.uploads]
    assert accounts == ["account-a"] * first_count + ["account-b"] * (len(gateway.results) - first_count)
    assert len(gateway.creates) == len(accounts)
    assert derive_loop_outcome(text, usage, trace)["reason_code"] == reason
    assert usage.get("_last_llm_error_kind") == kind
    if spare == "fits":
        assert text == "Spare answered" and SIZE_REFUSAL_KEY not in usage
        return
    terminal = usage["terminal_provider_notice"]
    assert notice in terminal
    if spare in {"sse-none", "fitting-400"}:
        assert "not sent" not in terminal and FALLBACK_PRESEND_SIZE_KEY not in usage
        if spare == "sse-none" and primary_bad:
            failure = usage["_last_llm_failure"]
            assert failure["request_parameter_code"] == vendor_code and not failure["status_code"]
            assert trace["forced_finalization"]["source"] == "same_route_refusal_no_resend"
        if spare == "fitting-400":
            assert usage["_last_llm_failure"]["status_code"] == 400
            assert usage["_last_llm_failure"]["requested_profile"] == "account-b"
            assert any(note.startswith("⚡ Fallback: the last attempt, on ") and
                       "ended without a usable reply after a rejected request" in note for note in notes)
    else:
        assert any(note.startswith("⚡ Fallback: the request to ") and
                   note.endswith(" was not sent because it did not fit that context window.") for note in notes)
        assert not any(note.startswith("⚡ Fallback: the last attempt, on ") for note in notes)
        slot = usage[SIZE_REFUSAL_KEY]
        assert slot["route_fp"] == f"capacity-account-{'c' if spare in {'later-failure', 'later-503'} else 'b'}"
        assert slot["basis"] == "known_window_prediction" and "The last alternative was not sent" in terminal
        assert usage["_last_llm_failure"]["failure_code"] == "context_overflow"
        deciding = usage[FALLBACK_PRESEND_SIZE_KEY]
        assert deciding["failure"]["requested_profile"] == ("account-b" if spare in {"later-failure", "later-503"} else "account-a")
        if size:
            assert deciding["size"]["route_fp"] == "capacity-account-a"
        elif kind == "provider_transient" and not primary_rate_limited:
            cause = "server_is_overloaded" if vendor_code == "server_is_overloaded" else "server_error"
            assert usage["terminal_provider_cause"] == cause
            assert "The model provider" in terminal.splitlines()[0]
            assert "claudexor::" not in terminal.splitlines()[0]
            assert "task's Logs" in terminal.split("\n", 1)[1]
            assert "The last alternative was not sent because the request did not fit its context window." in terminal
            if vendor_code not in {"server_is_overloaded", "server_error"}:
                assert deciding["failure"]["status_code"] == 503
                assert deciding["failure"]["provider_code"] not in {"server_is_overloaded", "server_error"}
        else:
            assert usage.get("terminal_provider_cause") == ("bad_request" if kind == "bad_request" else None)
            assert deciding["failure"]["status_code"] == (429 if primary_rate_limited else 400)
    if not size and spare != "later-503":
        assert CONTEXT_REFUSAL_ROUND_KEY not in usage
        assert "context_view_renewed" not in (ctx.drive_logs / "events.jsonl").read_text()


def test_native_fallback_exact_local_nano_refusal_preserves_server_reply(main_call, monkeypatch):
    from ouroboros.context_view_facts import FALLBACK_PRESEND_SIZE_KEY, SIZE_REFUSAL_KEY
    from ouroboros.outcomes import derive_loop_outcome

    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _capacity_main(monkeypatch, ctx, owner, fallback_window=400_000)
    local_lane = _local_lane(ctx.drive_root, monkeypatch)
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "nano")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "synthetic-local")
    monkeypatch.setenv("USE_LOCAL_FALLBACK", "true")
    local_lane["window"], local_lane["count"] = 400_000, lambda _payload: 399_000
    monkeypatch.setattr(ctx.llm, "_get_local_client", local_lane["client"]._get_local_client)
    gateway.results = [result(outcome="failed", route=ROUTE, problem={
        "code": "provider_failed", "message": "Synthetic overload", "retryable": True,
        "context": {"vendorCode": "server_is_overloaded"},
    })] * 6
    gateway.dispatch = ["response_received"] * 6
    _bounded_creates(monkeypatch, gateway, 6)
    text, usage, trace = _run_denial_loop(ctx, tools, events)
    assert len(gateway.creates) == 6 and not local_lane["sent"]
    assert local_lane["measured"] and usage[SIZE_REFUSAL_KEY]["basis"] == "exact_local_count"
    rows = attempt_rows_in_start_order(ctx.drive_root)
    assert len(rows) == 6 and all(row["state"] == "settled" for row in rows)
    assert not usage["_last_llm_failure"].get("attempt_custody_state")
    assert derive_loop_outcome(text, usage, trace)["reason_code"] == "provider_unavailable"
    assert usage[FALLBACK_PRESEND_SIZE_KEY]["failure"]["requested_profile"] == "account-a"
    assert "reported overload" in usage["terminal_provider_notice"]


@pytest.mark.parametrize(("vendor_fields", "kind", "retry"), [
    pytest.param({"vendorCode": "invalid_request_error"}, "bad_request", False, id="request-format"),
    pytest.param({"vendorCode": "invalid_value"}, "bad_request", False, id="invalid-value"),
    pytest.param({"diagnosticVendorType": "invalid_request_error"}, "provider_error", True, id="display-only"),
    pytest.param({"vendorCode": "context_length_exceeded"}, "context_overflow", False, id="context-size"),
    pytest.param({"vendorCode": "server_error"}, "provider_transient", True, id="server-error"),
])
def test_claudexor_received_event_without_http_status(setup, vendor_fields, kind, retry):
    from ouroboros.llm_substitution import received_parameter_refusal, request_parameter_refusal, stamp_parameter_refusal
    from ouroboros.loop_llm_call import classify_llm_exception

    _, gateway, client = setup
    problem = {"code": "provider_failed", "message": "The provider refused the request.", "retryable": False,
               "context": {"stage": "event", **vendor_fields}}
    gateway.results = [{**result(outcome="failed", problem=problem), "message": None}]
    gateway.dispatch = ["response_received"]
    with pytest.raises(llm_claudexor.ClaudexorModelError) as raised:
        client.chat([{"role": "user", "content": "An ordinary test."}], MODEL, model_role="main")
    error = raised.value
    assert error.provider_response_received and error.physical_attempt_capture.state == "settled"
    assert error.status_code == 0 and error.retryable is False
    assert error.type == vendor_fields.get("vendorCode", "") and len(gateway.accepted_operations) == 1
    classification = classify_llm_exception(error)
    assert (classification.kind, classification.retry_same_request) == (kind, retry)
    code, field = request_parameter_refusal(error)
    failure = {"failure_code": classification.kind, "status_code": classification.status_code,
               "attempt_custody_state": error.physical_attempt_capture.state, "provider_code": classification.provider_code}
    assert field == ""  # no named field was rejected for any of the fixture variants
    if kind == "bad_request":
        assert code == error.type
        stamp_parameter_refusal(failure, code, limit=None)
        assert received_parameter_refusal(failure) is True
        if code == "invalid_request_error":
            assert not received_parameter_refusal({**failure, "request_parameter_code": ""})
    else:
        assert code == "" and not received_parameter_refusal(failure)
