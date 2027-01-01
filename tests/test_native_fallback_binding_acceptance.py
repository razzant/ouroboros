"""Independent #1407/#1409 native request proofs, proposed for the frozen candidate.

Uses existing main_call/setup fixtures and the real loop, rebind, LLMClient,
Claudexor serializer and physical ledger. No provider calls. Not run by the scout.
"""

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import queue
from types import SimpleNamespace

import pytest
import httpx

from ouroboros import context, failure_classification, llm_claudexor, loop, loop_routes, loop_transport
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.model_wait import ModelWaitInterrupted
from ouroboros.tools.control_runtime import _switch_model
from tests._usage_store_testing import attempt_rows_in_start_order
from tests._cases import case_folders, chosen_rows
from tests._native_model_testing import (  # noqa: F401 -- the shared scripted engine, its refusals and the fixtures
    ANSWERED, CLAUDE, MODEL, ROUTE, ROUTE_B, ROUTE_C, _bounded_creates, _capacity_main, _ends, _loop_tools, _lost, _reply,
    claude as claude, fixed_redial_clock as fixed_redial_clock,
    _BAD_REQUEST, _run_denial_loop, _refusal_rows, live_wait as live_wait, main_call as main_call, result, setup as setup,
    _BAD, _DENIAL, _DENIED, _FILTERED, _FILTER, _LOST, _QUOTA, _UNDELIVERED, _WORDS, A, B, C, SIBLING, SIBLING_C, THIRD, THIRD_B, _run_sibling_loop, _says, _scripted_round, _sibling_main, _sent, substituted,
)
from tests.test_llm_claudexor import ledger
from tests.test_nano_local_exact import _local_lane


def test_a_spent_alternative_is_not_resent_once_no_route_may_follow_the_wait(main_call, monkeypatch):
    """: every route was undeliverable and, on the walk, the primary declined on another account. A round that met
    a typed denial waits for no route: no wait opens, the declined model is asked on no account, and the run ends on its
    refusals."""
    run = _scripted_round(main_call, monkeypatch, [MODEL, SIBLING], {
        A: [_UNDELIVERED] * 3 + [_DENIED, _says("never")], B: [_UNDELIVERED, _BAD, _says("resent")]})
    assert run.waits == [] and run.source == "same_route_refusal_no_resend", (run.models, run.waits)
    assert "never" not in run.text and "resent" not in run.text and run.models.count(A) <= 1  # the native id, not the picker's spelling


@pytest.mark.usefixtures("fixed_redial_clock")
def test_no_wait_is_kept_when_the_declined_model_is_the_rounds_only_route_left(main_call, monkeypatch):
    """The probe reports a reachable provider. After two lost replies, the model declines.
    The only wait precedes the denial and the unknown outcome stays on record."""
    before_wait = []
    run = _scripted_round(main_call, monkeypatch, [MODEL], {A: [_LOST, _LOST, _DENIED, _says("never")]},
                          on_wait=lambda _: before_wait.append(len(main_call[1].creates)))
    assert before_wait == [1], run.sent
    assert run.sent == [(A, "account-a"), (A, "account-a"), (A, "account-b")]
    assert run.waits == [4.0] and run.text != "never"
    assert run.usage.get("_pending_transport_outcome") and run.source == "provider_outcome_unknown_no_resend"


def test_the_facts_after_an_unsent_skip_name_the_refusals_own_dated_row(main_call, monkeypatch):
    """: the terminal of a round that declined on the primary and lost the spare's reply names the denial by its
    recorded row, never an unrecorded time or a skip's words; the lost attempt's unknown outcome stays its own."""
    seen = []

    def steps(tools):
        seen.append(tools._ctx)
        return {A: [_DENIED], B: [_LOST]}

    run = _scripted_round(main_call, monkeypatch, [SIBLING], steps)
    denial = next(row for row in run.usage["llm_call_refs"] if row.get("failure_code") == "codex_content_policy_denied")
    said = json.dumps([payload["messages"] for payload, _key in run.uploads]) + json.dumps(run.notes) + str(getattr(seen[0], "_route_facts_pending", ""))
    assert run.models == [A, B] and run.source == "provider_outcome_unknown_no_resend"
    assert "an unrecorded time" not in said and "not sent:" not in said and denial["ts"] in said
    lost = [row for row in run.usage["llm_call_refs"] if row.get("failure_code") == "provider_outcome_unknown"]
    assert lost and all(row.get("failure_code") != "codex_content_policy_denied" for row in lost)


def test_a_model_sheet_pick_is_noted_in_the_lives_usage_at_its_handover(main_call, monkeypatch):
    """: the handover that applies the owner's Model-sheet pick writes it into the usage the round really reads,
    dated by the pick's own durable decision; so the model that declined before it is sent again."""
    from ouroboros.loop_routes import OWNER_CHOICES_KEY, _choice_key, bind_round_route, route_declined, route_identity

    ctx, _gateway, owner, _events, _decide, _observations = main_call
    tools = _sibling_main(monkeypatch, ctx, owner, [SIBLING])
    denial = {"model": SIBLING, "use_local": False, "failure_code": "codex_content_policy_denied",
              "round_id": "e:round:1", "round": 1, "llm_call_id": "call-1", "ts": "2026-12-16T10:00:02+00:00"}
    tools._ctx._accumulated_usage = usage = {"execution_id": "e", "llm_call_refs": [denial]}
    assert route_declined(usage, SIBLING, round_idx=1)
    tools._ctx._owner_model_request_id, tools._ctx._owner_model_decided_at = "pick-1", "2026-12-16T10:00:05+00:00"
    tools._ctx.active_model_override, tools._ctx.active_use_local_override = SIBLING, False  # as ``apply_current`` leaves them
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda plan, *_args, **_kwargs: (plan, "max"))
    bind_round_route(tools, [], (MODEL, False, "medium"), ctx.context_fit_plan, "max", "max", [])
    assert usage[OWNER_CHOICES_KEY] == {_choice_key(route_identity(SIBLING, False)): "2026-12-16T10:00:05+00:00"}
    assert not route_declined(usage, SIBLING, round_idx=1) and not route_declined(usage, MODEL, round_idx=1)
    assert tools._ctx._owner_model_applied_id == "pick-1" and tools._ctx._owner_model_decided_at is None


def test_a_model_sheet_pick_after_a_denial_is_sent_through_the_real_loop(main_call, monkeypatch):
    """: B declined and C refuses on quota; while that card is open the owner picks B on the work's Model sheet.
    The durable decision reaches the next handover of the real loop, and B, chosen after its denial, is asked again."""
    from ouroboros import owner_model

    picks = []

    def steps(_tools):
        def quota_then_pick():
            picks.append(owner_model.request("task-one", {"action": "set", "request_id": "pick-1",
                                                          "model": SIBLING, "use_local": False}))
            return _QUOTA
        return {A: [_DENIED, _says("summary")], B: [_DENIED, _says("picked")], C: [quota_then_pick, _FILTERED]}

    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], steps, accounts=("account-b", "account-c", "account-d"))
    assert picks and picks[0]["applied"] == "next_step"
    assert run.text == "picked" and run.models[-1] == B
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
    ctx.active_model = ctx.tools._ctx.active_model = "openai::primary-test"
    monkeypatch.setenv("OUROBOROS_MODEL", ctx.active_model)  # Settings name the route this work follows: it has not moved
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
    owner.overrides["main"] = {"model": MODEL, "use_local": False, "model_account_override": primary_account}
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
    # The restored route itself: ``route_binding`` below reads the card's model over whatever stands here.
    assert (model, local) == (MODEL, False)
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
            assert episode.wait_cause == refusal.kind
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
                        waited_sec=facts["waited_sec"],
                        control_reason=facts["control_reason"], wait_cause=facts["wait_cause"])

                if ending == "deadline":
                    ctx.task_metadata["deadline_at"] = datetime.fromtimestamp(now[0] - 1, timezone.utc).isoformat()
                    assert not loop_transport.transport_wait_step(episode, error_kind="deadline_exhausted", **step)
                    notice = terminal(error_kind=refusal.kind, wait_cause=episode.wait_cause,
                                      waited_sec=episode.waited_sec, control_reason="")
                else:
                    notice = loop_transport.finalize_now_transport_terminal(episode, drive_logs=tmp_path,
                        task_id="task-one", model=MODEL, handle_provider_unavailable=terminal, control_reason=control)
                assert "No new summary request was sent" in notice
                assert "provider connection was unavailable" not in notice and "$0" not in notice
                assert "refusing requests" in notice
                assert waits == [4.0] and episode.redials == 1
            assert any("primary provider temporarily refused" in note for note in notes)
            assert not any("$0" in note or "connection restored" in note.lower() for note in notes)
            assert any(note.endswith("Stop cancels.") for note in notes)
            events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            assert events[0]["detail"] == refusal.kind
            assert events[-1]["phase"] == ("recovered" if ending == "answer" else "ended")


@pytest.mark.usefixtures("fixed_redial_clock")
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


def test_declined_model_is_skipped_on_every_account_and_another_codex_model_continues(main_call, monkeypatch):
    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _sibling_main(monkeypatch, ctx, owner, [MODEL, SIBLING])
    gateway.results = [result(outcome="failed", problem=deepcopy(_DENIAL)), _reply(SIBLING_C, {"role": "assistant", "content": "The sibling answered."})]
    gateway.dispatch = ["response_received"] * 2
    _bounded_creates(monkeypatch, gateway, 2)
    text, usage, notes, _trace = _run_sibling_loop(ctx, tools, events)
    assert text == "The sibling answered."
    assert _sent(gateway) == [("codex", "exact-model", "account-a"), ("codex", "sibling-model", "account-c")]
    assert len(gateway.acks) == 2
    rows = attempt_rows_in_start_order(ctx.drive_root)
    assert [row["state"] for row in rows] == ["settled"] * 2
    said = " ".join(notes) + json.dumps(usage.get("_lead") or usage.get("route_choice") or "")
    assert "exact-model" in " ".join(notes) and "declined this request under the Codex content policy" in " ".join(notes)
    assert "cyber_policy" not in said and "codex_content_policy_denied" not in said
    # The declined set is never kept in the usage dict: an owner park, an owner Pause and a budget pause write the
    # live usage with plain JSON, through the park's own filter (``owner_wait``'s warm park).
    usage_for_state = {key: value for key, value in usage.items() if key not in (
        "execution_status", "reason_code", "_best_effort_extracted", "budget_pause_hold", "_llm_round_started")}
    json.dumps(usage_for_state)
    assert any(row.get("failure_code") == "codex_content_policy_denied" for row in usage.get("llm_call_refs") or ())


def test_failed_walk_sends_nothing_more_when_the_no_call_rail_reads_nothing(main_call, monkeypatch):
    """The rail blind (as after a deadline-stopped walk), the round still ends on its two sends: the last check before
    each physical attempt is reached (the loop's own call site is patched) and holds."""
    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _sibling_main(monkeypatch, ctx, owner, [SIBLING])
    monkeypatch.setattr(loop, "provider_no_call_source", lambda *_a, **_k: ("", False))
    real, asked = loop_routes.declined_send, []
    monkeypatch.setattr(loop_routes, "declined_send", lambda *args, **kw: asked.append(args[1]) or real(*args, **kw))
    gateway.results = [result(outcome="failed", problem=deepcopy(_DENIAL)), result(outcome="failed", problem=deepcopy(_FILTER), route=ROUTE_B)]
    gateway.dispatch = ["response_received"] * 2
    _bounded_creates(monkeypatch, gateway, 2)
    text, usage, _notes, _trace = _run_sibling_loop(ctx, tools, events)
    assert [row[1] for row in _sent(gateway)] == ["exact-model", "sibling-model"]
    assert asked == [MODEL, SIBLING, MODEL]  # the last check is reached thrice: the salvage prepared for the declined
    # model again is stopped there, so the two sends above are all the round made


def test_a_later_round_keeps_the_alternative_and_offers_no_fallback_route_return(main_call, monkeypatch):
    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _sibling_main(monkeypatch, ctx, owner, [MODEL, SIBLING])
    gateway.results = [result(outcome="failed", problem=deepcopy(_DENIAL)), result(route={**ROUTE_C, "model": "sibling-model"}),
                       _reply(SIBLING_C, {"role": "assistant", "content": "The sibling finished."})]
    gateway.dispatch = ["response_received"] * 3
    _bounded_creates(monkeypatch, gateway, 3)
    text, usage, notes, _trace = _run_sibling_loop(ctx, tools, events)
    later = [payload for payload, _key in gateway.uploads][1:]
    assert [payload["model"] for payload in later] == ["sibling-model"] * 2  # the tool round's request and the final reply's
    assert text == "The sibling finished." and len(gateway.acks) == 3
    assert not any("[Fallback route]" in json.dumps(payload["messages"]) for payload in later)


def test_sibling_denial_skips_its_accounts_too_and_the_walk_continues(main_call, monkeypatch):
    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _sibling_main(monkeypatch, ctx, owner, [MODEL, SIBLING, SIBLING, THIRD], accounts=("account-b", "account-c", "account-d", "account-e"))
    gateway.results = [result(outcome="failed", problem=deepcopy(_DENIAL)),
                       result(outcome="failed", problem=deepcopy(_DENIAL), route=ROUTE_C),
                       _reply(THIRD_B, {"role": "assistant", "content": "The third model answered."})]
    gateway.dispatch = ["response_received"] * 3
    _bounded_creates(monkeypatch, gateway, 3)
    text, usage, _notes, _trace = _run_sibling_loop(ctx, tools, events)
    assert text == "The third model answered."
    assert _sent(gateway) == [("codex", "exact-model", "account-a"), ("codex", "sibling-model", "account-c"),
                              ("codex", "third-model", "account-e")]


@pytest.mark.parametrize("problem, code", [(deepcopy(_FILTER), "content_filter"), (deepcopy(_BAD_REQUEST), "bad_request")],
                         ids=["content-filter", "400"])
def test_failed_walk_never_reasks_a_declined_model(main_call, monkeypatch, problem, code):
    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _sibling_main(monkeypatch, ctx, owner, [SIBLING])
    gateway.results = [result(outcome="failed", problem=deepcopy(_DENIAL)),
                       result(outcome="failed", problem=deepcopy(problem), route=ROUTE_B)]
    gateway.dispatch = ["response_received"] * 2
    _bounded_creates(monkeypatch, gateway, 2)
    text, usage, _notes, trace = _run_sibling_loop(ctx, tools, events)
    assert [row[1] for row in _sent(gateway)] == ["exact-model", "sibling-model"]
    assert trace["forced_finalization"]["source"] == "same_route_refusal_no_resend"
    notice = usage.get("terminal_provider_notice", text)
    assert "Codex content-policy denial" in notice and "exact-model" in notice and "sibling-model" in notice
    assert "Summarize" not in text and "PROVIDER_UNAVAILABLE" not in text
    codes = {str(row.get("model") or "").partition("=")[2]: row.get("failure_code") for row in usage.get("llm_call_refs") or ()}
    assert codes == {"exact-model": "codex_content_policy_denied", "sibling-model": code}


def test_an_ordinary_error_before_a_denial_does_not_stop_the_walk(main_call, monkeypatch):
    """The walk may meet the refusal after an ordinary error, not only as the round's first failure."""
    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _sibling_main(monkeypatch, ctx, owner, [MODEL, SIBLING, THIRD])
    gateway.results = [result(outcome="failed", problem=deepcopy(_BAD_REQUEST)), result(outcome="failed", problem=deepcopy(_DENIAL)),
                       _reply(ROUTE_C, {"role": "assistant", "content": "The next model answered."})]
    gateway.dispatch = ["response_received"] * 3
    _bounded_creates(monkeypatch, gateway, 3)
    text, _usage, _notes, _trace = _run_sibling_loop(ctx, tools, events)
    sent = [model for _source, model, _account in _sent(gateway)]
    assert text == "The next model answered."
    assert sent in (["exact-model", "sibling-model", "third-model"], ["exact-model", "exact-model", "sibling-model"])


def test_an_unreachable_primary_is_not_redialed_once_its_spare_declined(main_call, monkeypatch):
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [_UNDELIVERED] * 12 + [_says("primary")], B: [_DENIED]})
    assert run.text != "primary" and run.models.count(B) == 1 and run.waits == [] and run.source == "same_route_refusal_no_resend"


def test_a_denial_inside_the_deadline_reserve_buys_no_grace_call(main_call, monkeypatch):
    def steps(tools):
        def late():
            tools._ctx.task_metadata["deadline_at"] = (datetime.now(timezone.utc) + timedelta(seconds=20)).isoformat()
            return _DENIED
        return {A: [late, _says("grace")], B: [_says("spare")]}
    run = _scripted_round(main_call, monkeypatch, [SIBLING], steps)
    assert run.models == [A] and run.text != "grace" and run.source == "same_route_refusal_no_resend"


def test_no_retry_after_timer_is_kept_for_a_model_whose_round_declined_on_another_account(main_call, monkeypatch):
    """The primary's own overload answer would pace a Retry-After wait; its next account declines the request instead.
    The round waits for nothing and no route is asked again."""
    overload = (result(outcome="failed", problem={"code": "server_is_overloaded", "retryable": True, "message": "Synthetic overload"}),
                "response_received")
    run = _scripted_round(main_call, monkeypatch, [MODEL, SIBLING], {A: [overload, _DENIED, _says("never")], B: [_FILTERED]},
                         accounts=("account-b", "account-c"))
    assert run.waits == [] and run.source == "same_route_refusal_no_resend" and "never" not in run.text, (run.models, run.waits)
    assert [model for model, _account in run.sent] == [A, A, B] and run.models.count(A) == 2, run.sent  # nothing after the denial


def test_a_denial_before_a_deadline_withheld_candidate_buys_no_summary_call(main_call, monkeypatch):
    """: the reserve stopped the last candidate before it was sent; the recap still reads the round's own rows."""
    def steps(tools):
        def late():
            tools._ctx.task_metadata["deadline_at"] = (datetime.now(timezone.utc) + timedelta(seconds=20)).isoformat()
            return _DENIED
        return {A: [_FILTERED, _says("summary")], B: [late], C: [_says("third")]}
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], steps, accounts=("account-b", "account-c", "account-d"))
    assert run.models == [A, B] and run.source == "same_route_refusal_no_resend" and run.text != "summary"


def _cut(route):
    row = _reply(route, {"role": "assistant", "content": ""})
    row.update(outcome="incomplete", problem={"code": "incomplete", "context": {"reason": "max_output_tokens"}})
    return (row, "response_received")


def test_a_denial_elsewhere_does_not_block_another_models_cut_reply_recovery(main_call, monkeypatch):
    """: the refusal holds back a new send of the refused request, not another model's own recovery of its cut reply."""
    from ouroboros.route_inspection import inspect_route_tool
    from tests._openrouter_wire import observe_route

    ctx, gateway, *_ = main_call
    now = 10.0
    get_result = gateway.get_model_result

    def timed_result(operation_id, **kwargs):
        nonlocal now
        now += {"op-0": 0.125, "op-1": 0.25, "op-2": 0.5}[operation_id]
        return get_result(operation_id, **kwargs)

    monkeypatch.setattr(llm_claudexor, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(gateway, "get_model_result", timed_result)
    replies = [deepcopy(_DENIED), _cut(SIBLING_C), _says("whole")]
    for (body, _dispatch), cash in zip(replies, (0.125, 0.25, 0.375)):
        body["cost"].update(cashUsd=cash, knowledge="exact")
    denied, cut, whole = replies
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [denied], B: [cut, whole]})
    assert run.models == [A, B, B] and run.text == "whole"
    rows = ledger(ctx.drive_root)
    assert [row["attempt_id"] for row in rows] == gateway.creates
    assert [(row["state"], row["cost_usd"], row["cost_final"]) for row in rows] == [
        ("settled", 0.125, True), ("settled", 0.25, True), ("settled", 0.375, True)]
    assert rows[1]["model_response"] == {"outcome": "failed", "cause": "response_rejected"}
    assert rows[2]["model_response"] == {"outcome": "accepted"}
    monkeypatch.setattr(llm_claudexor, "metadata_gateway", lambda *a, **kw: None)
    for route, accepted, failed, cash in ((MODEL, 0, 1, 0.125), (SIBLING, 1, 1, 0.625)):
        tool = json.loads(inspect_route_tool(SimpleNamespace(drive_root=ctx.drive_root), route=route))["empirical"]
        for stats in (tool, observe_route(ctx.drive_root, monkeypatch, route)):
            assert (stats["accepted_calls"], stats["failed_calls"], stats["unresolved_calls"]) == (accepted, failed, 0)
            assert (stats["settled_calls"], stats["priced_calls"], stats["cost"]) == (accepted + failed, accepted + failed, cash)
            assert (stats["duration_samples"], stats["ttft_samples"]) == (accepted, 0)
            if accepted:
                assert stats["duration_ms_p50"] == stats["duration_ms_p90"] == 500.0
                assert stats["failure_causes"] == [{"status": None, "words": "response_rejected", "count": 1}]


def test_an_unsent_skip_keeps_the_last_attempts_own_row_and_names_the_denial_by_its_record():
    """: a route skipped for its earlier denial is its own typed result; the last physical attempt's row is not rewritten."""
    from ouroboros.loop_routes import UNSENT_DECLINE_KEY, declined_send

    denial = {"model": MODEL, "failure_code": "codex_content_policy_denied", "round_id": "e:round:2", "llm_call_id": "a-1"}
    lost = {"model": SIBLING, "failure_code": "provider_outcome_unknown", "round_id": "e:round:2", "llm_call_id": "b-1",
            "physical_attempt_id": "op-1", "ts": "2026-12-16T10:00:05+00:00"}
    usage = {"execution_id": "e", "llm_call_refs": [denial, lost], "_last_llm_failure": lost,
             "_last_llm_error_kind": "provider_outcome_unknown"}
    assert declined_send(usage, MODEL, False, "main", None, 2)
    assert usage["_last_llm_failure"] is lost and usage["_last_llm_failure"].get("physical_attempt_id") == "op-1"  # B's own outcome
    skip = usage[UNSENT_DECLINE_KEY]
    assert skip["model"] == MODEL and skip["round"] == 2 and usage["_last_llm_error_kind"] == "codex_content_policy_denied"
    assert [row["llm_call_id"] for row in usage["llm_call_refs"]] == ["a-1", "b-1"]  # no synthetic refusal row


@pytest.mark.parametrize("then", [_FILTERED, _BAD], ids=["content-filter", "400"])
def test_a_failed_retry_after_the_owner_wait_ends_as_the_refusal(main_call, monkeypatch, then):
    """The spare's quota card was answered and its retry failed: no summary goes to the model that declined."""
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {A: [_DENIED, _says("summary")], B: [_QUOTA, then], C: [_FILTERED]})
    assert run.models == [A, C, B] and run.cards == 1 and run.source == "same_route_refusal_no_resend"
    assert _WORDS in run.usage["terminal_provider_notice"]


@pytest.mark.parametrize("waitable", [True, False], ids=["owner-can-wait", "no-wait-allowed"])
def test_no_quota_wait_is_opened_for_a_model_that_declined_on_another_account(main_call, monkeypatch, waitable):
    if not waitable:
        monkeypatch.setattr("ouroboros.model_wait.deferred_owner_wait_allowed", lambda *_a, **_k: False)
    run = _scripted_round(main_call, monkeypatch, [MODEL, SIBLING], {A: [_QUOTA, _DENIED, _says("rotated")], B: [_FILTERED]})
    assert run.sent == [(A, "account-b"), (B, "account-c")] and run.cards == 0
    assert run.usage["reason_code"] == "provider_unavailable" and not run.usage.get("resource_refusal")
    assert run.source == "same_route_refusal_no_resend"


@pytest.mark.parametrize("fallbacks", [[MODEL, SIBLING, THIRD], [SIBLING, MODEL, THIRD]],
                         ids=["declined-quota-first", "spare-quota-first"])
def test_another_models_quota_still_gets_its_wait(main_call, monkeypatch, fallbacks):
    """Every kept quota refusal stays with its call in walk order; the wait is the first one whose model has not declined."""
    run = _scripted_round(main_call, monkeypatch, fallbacks, {A: [_QUOTA, _DENIED, _says("rotated")],
                          B: [_QUOTA, _says("spare")], C: [_FILTERED]}, accounts=("account-b", "account-c", "account-d"))
    assert run.text == "spare" and run.models == [A, C, B] and run.cards == 1


@pytest.mark.parametrize("fallbacks, steps, to, models", [
    ([SIBLING], {A: [_QUOTA, _says("main")], B: [_DENIED, _says("switched")]}, SIBLING, [B, B]),
    ([SIBLING, THIRD], {A: [_DENIED, _says("switched")], B: [_QUOTA], C: [_FILTERED]}, MODEL, [A, C, A]),
], ids=["main-quota-then-spare-declined", "main-declined-then-spare-quota"])
def test_a_switch_on_the_after_walk_card_asks_the_declined_model_it_names(main_call, monkeypatch, fallbacks, steps, to, models):
    """A Switch is the owner's own choice of that model: its earlier denial does not hold that send back."""
    run = _scripted_round(main_call, monkeypatch, fallbacks, steps, switch_to=to)
    assert run.switched == [202] and run.cards == 1
    assert run.text == "switched" and run.models == models


@pytest.mark.parametrize("selected", [MODEL, "claudexor@default::codex=exact-model"])
def test_a_switch_back_to_the_pinned_account_that_answered_as_another_model_asks_it_once(main_call, monkeypatch, selected):
    """The primary's pinned account answered as another model, and the same model's other account is out of quota. On its
    card the owner names the first account again: that send goes there, instead of ending on the answer it gave before."""
    run = _scripted_round(main_call, monkeypatch, [MODEL], {A: [(substituted(), "response_received"), _QUOTA, _says("switched")]},
                          switch_to=selected, switch_account="account-a")
    assert run.switched == [202] and run.cards == 1
    assert run.text == "switched" and run.sent == [(A, "account-a")] * 2


#6707: the round's redos are spent on other models' answers, and a Switch back to the same model — on Auto, or for the
# forced last answer — is a fresh ask, not a redo of the answer another model gave.
def test_a_switch_back_to_the_same_model_on_auto_sends_the_round_one_more_request(main_call, monkeypatch):
    """Main runs on Auto: another model answers in its place until the round's redos are used up, the spare is out of
    quota, and the owner presses Switch back to Main's model on Auto. The Switch is a fresh choice of that model: one
    more request goes out and its answer is accepted, instead of nothing being sent and the work ending on the refusal.
    One Switch buys that one request, not a new set of redos."""
    run = _scripted_round(main_call, monkeypatch, [SIBLING],
                          {A: [(substituted(), "response_received")] * 3 + [_says("switched")], B: [_QUOTA, _says("spare")]},
                          switch_to=MODEL, switch_account="", main_account="")
    assert run.switched == [202] and run.cards == 1
    assert run.models == [A] * 4  # three discarded answers of another model, then the Switch's one more request
    assert run.text == "switched" and run.source is None


def test_the_forced_last_answer_is_asked_when_a_pinned_account_gave_one_other_answer(main_call, monkeypatch):
    """Main is pinned and its account gives one answer of another model; the spare then refuses with 400. The forced
    last answer is the round's final ask — no redo of that discarded answer — so it is sent and the model gives its
    own words, instead of the work ending on the host's."""
    run = _scripted_round(main_call, monkeypatch, [SIBLING],
                          {A: [(substituted(), "response_received"), _says("last words")], B: [_BAD]},
                          plan_account_pin="account-a")
    assert run.sent == [(A, "account-a"), (B, "account-b"), (A, "account-a")]
    assert run.text == "last words" and run.source == "model"


def test_only_the_owners_own_choice_after_a_denial_sets_it_aside_and_a_new_one_holds_again(monkeypatch):
    """: the order is the owner's own recorded time against the denial's, not the order the loop reads either."""
    from ouroboros.loop_routes import OWNER_CHOICES_KEY, note_owner_choice, route_declined
    from ouroboros.model_slots import route_binding

    denial = {"model": MODEL, "use_local": False, "failure_code": "codex_content_policy_denied", "round_id": "e:round:2",
              "llm_call_id": "call-1", "ts": "2026-12-16T10:00:02+00:00"}
    usage = {"execution_id": "e", "llm_call_refs": [denial]}
    earlier = SimpleNamespace(overrides={"main": {"model": MODEL, "use_local": False, "model_account_override": ""}})
    assert route_binding(SIBLING, False, "main", overrides=earlier.overrides)[:2] == (MODEL, False)
    assert route_declined(usage, SIBLING, False, "main", earlier, round_idx=2)  # an earlier card's choice is no new one
    note_owner_choice(usage, SIBLING, False, ts="2026-12-16T10:00:03+00:00")
    assert route_declined(usage, MODEL, round_idx=2)  # another model's choice sets nothing aside
    note_owner_choice(usage, MODEL, False, ts="2026-12-16T10:00:01+00:00")  # the owner picked it while it was in flight
    assert route_declined(usage, MODEL, round_idx=2)  # that choice precedes its later denial and sets nothing aside
    note_owner_choice(usage, MODEL, False, ts="2026-12-16T10:00:03+00:00")  # picked again, after the denial
    assert not route_declined(usage, MODEL, round_idx=2) and set(usage[OWNER_CHOICES_KEY].values()) == {"2026-12-16T10:00:03+00:00"}
    usage["llm_call_refs"].append({**denial, "llm_call_id": "call-2", "ts": "2026-12-16T10:00:04+00:00"})
    assert route_declined(usage, MODEL, round_idx=2)  # it declined again after the owner's choice
    # A Model-sheet pick is dated by its durable decision, so a handover read after a later denial keeps its true order.
    late = {**denial, "round_id": "e:round:3", "ts": "2026-12-16T11:00:00+00:00"}
    picked = {"execution_id": "e", "llm_call_refs": [late]}
    note_owner_choice(picked, MODEL, False, ts="2026-12-16T10:59:00+00:00")  # decided before that denial, applied after it
    assert route_declined(picked, MODEL, round_idx=3) and list(picked[OWNER_CHOICES_KEY].values()) == ["2026-12-16T10:59:00+00:00"]
    note_owner_choice(picked, MODEL, False, ts="2026-12-16T11:00:01+00:00")
    assert not route_declined(picked, MODEL, round_idx=3)


def test_a_forced_summary_never_goes_to_a_route_the_round_already_asked_after_a_denial(main_call, monkeypatch):
    """A content filter, the typed denial, a content filter: the round's salvage reads the denial, not the last row."""
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], {A: [_FILTERED, _says("summary")], B: [_DENIED], C: [_FILTERED]})
    assert run.models == [A, B, C] and run.source == "same_route_refusal_no_resend" and run.text != "summary"


@pytest.mark.parametrize("fallbacks, declined, optional", [
    ([SIBLING], True, True), ([SIBLING, THIRD], True, False), ([SIBLING], False, False),
], ids=["only-spare-declined", "another-spare-left", "no-denial"])
def test_a_declined_spare_is_no_route_that_keeps_the_tool_catalogue(monkeypatch, fallbacks, declined, optional):
    from ouroboros import loop_model_call
    from ouroboros.loop_routes import catalogue_optional

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", ",".join(fallbacks))
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-b", "account-c"]}))
    for key in ("USE_LOCAL_MAIN", "USE_LOCAL_FALLBACK"):
        monkeypatch.delenv(key, raising=False)
    rows = [{"model": SIBLING, "use_local": False, "failure_code": "codex_content_policy_denied", "round_id": "e:round:3",
             "llm_call_id": "call-1"}] if declined else []
    tool_ctx = SimpleNamespace(primary_route=None, exact_model_route=False, route_wait_on_primary=False,
                               task_metadata={"model_role": "main"}, route_choice=None)
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=tool_ctx), active_model=MODEL, active_use_local=False,
                          accumulated_usage={"execution_id": "e", "llm_call_refs": rows}, round_idx=3, model_role="main",
                          context_fit_plan=SimpleNamespace(model_role="main"))
    assert loop_model_call._fallback_route_follows(ctx, refused=True) is not optional
    assert catalogue_optional(ctx) is optional


def test_another_account_of_the_declined_model_is_no_route_that_follows_the_spare(main_call, monkeypatch):
    """The spare listed before it is the round's last route: it may wait on its own card and take its last fit."""
    from ouroboros import loop_model_call, loop_routes

    before, left = [], []
    follows = loop_routes._route_follows

    def at_entry(rows, *tried, **kw):
        if kw.get("declined_in") is not None:
            before.append([row[0] for row in rows])
        return follows(rows, *tried, **kw)

    def on_walk(rows):
        left.append([row[0] for row in rows])
        return follows(rows)

    monkeypatch.setattr(loop_routes, "_route_follows", at_entry)
    monkeypatch.setattr(loop_model_call, "_route_follows", on_walk)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, MODEL], {A: [_DENIED], B: [_says("spare")]})
    assert run.text == "spare" and run.models == [A, B]
    assert before[0] == [SIBLING, MODEL] and left[-1] == []


@pytest.mark.parametrize("before", [[], [A]], ids=["first-failure", "mid-walk"])
@pytest.mark.parametrize("metadata, walks", [
    ({"presence": {"binding_id": "place"}}, True),                     # owner decision: Presence walks configured fallbacks too
    ({"presence_binding_authority": {"binding_id": "place"}}, True),   # its helper walks configured fallbacks too
    ({"presence_binding_relation": {"binding_id": "place"}}, True),    # the owner's own work related to the place
    ({}, True)], ids=["speaker", "helper", "owner-related", "owner"])
def test_only_work_acting_for_a_place_keeps_its_denial_terminal(main_call, monkeypatch, metadata, walks, before):
    declined, spare = (B, C) if before else (A, B)
    steps = {A: [_BAD], declined: [_DENIED], spare: [_says("spare")]}
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD], steps, metadata=metadata)
    assert run.models == [*before, declined, *([spare] if walks else [])] and (run.text == "spare") is walks
    assert walks or _WORDS in run.usage["terminal_provider_notice"]


def test_a_declared_wait_on_the_primary_ends_the_run_on_the_refusal(main_call, monkeypatch):
    def steps(tools):
        def declared():  # as ``switch_model(primary="wait")`` leaves it for this round
            tools._ctx.route_wait_on_primary = True
            return _DENIED
        return {A: [declared, _says("again")], B: [_says("spare")]}
    run = _scripted_round(main_call, monkeypatch, [SIBLING], steps)
    assert run.models == [A] and run.source == "same_route_refusal_no_resend"
    assert (run.usage["execution_status"], run.usage["reason_code"]) == ("infra_failed", "provider_unavailable")


def test_the_denial_record_is_the_rounds_own_rows_read_on_the_sends_own_binding():
    from ouroboros.loop_routes import declined_send, route_declined, route_identity

    denial = {"model": MODEL, "use_local": False, "failure_code": "codex_content_policy_denied", "round_id": "e:round:2"}
    usage = {"execution_id": "e", "llm_call_refs": [denial]}
    assert route_declined(usage, MODEL, round_idx=2) and not route_declined(usage, SIBLING, round_idx=2)
    assert not route_declined(usage, MODEL, round_idx=3)  # a later round is a new request
    switched = SimpleNamespace(overrides={"main": {"model": MODEL, "use_local": False, "model_account_override": ""}})
    assert route_declined(usage, SIBLING, False, "main", switched, round_idx=2)  # the send would use the override
    assert route_identity("openai::gpt-test") is None and route_identity("qwen3", True) is None
    assert not route_declined({**usage, "llm_call_refs": [{**denial, "model": "broken-row"}]}, "openai::gpt-test", round_idx=2)
    assert declined_send(usage, MODEL, False, "main", None, 2)  # a resumed Pause kept the rows, not the round's status
    assert (usage["execution_status"], usage["reason_code"]) == ("infra_failed", "provider_unavailable")


def test_a_declined_end_is_told_as_a_models_refusal_never_as_an_outage(main_call, monkeypatch):
    from ouroboros.llm_claudexor import CODEX_CONTENT_POLICY_DISPLAY
    from ouroboros.task_finalization import _provider_incident, provider_incident_line, terminal_incident_view

    assert CODEX_CONTENT_POLICY_DISPLAY.startswith("A model declined this request") and "Codex content policy" in CODEX_CONTENT_POLICY_DISPLAY
    code, words = _provider_incident("codex_content_policy_denied")
    assert code == "model_content_policy_denial" and words == CODEX_CONTENT_POLICY_DISPLAY
    line = provider_incident_line({"terminal_provider_cause": "codex_content_policy_denied"})
    assert line == CODEX_CONTENT_POLICY_DISPLAY and "outage" not in line.lower()
    run = _scripted_round(main_call, monkeypatch, [SIBLING], {A: [_DENIED], B: [_DENIED]})
    assert run.models == [A, B] and run.source == "same_route_refusal_no_resend"
    notice = run.usage["terminal_provider_notice"]
    assert notice.startswith(f"⚠️ {CODEX_CONTENT_POLICY_DISPLAY}") and "provider returned no usable response" not in notice
    phrase, meta = terminal_incident_view(run.usage["terminal_provider_cause"], notice)
    assert phrase == CODEX_CONTENT_POLICY_DISPLAY and meta["notice"]["code"] == "model_content_policy_denial"
    assert run.usage["terminal_provider_cause"] == "codex_content_policy_denied"  # the refusal's own typed code
    assert "exact-model" in meta["notice"]["details"] and "sibling-model" in meta["notice"]["details"]  # behind Details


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


@pytest.mark.usefixtures("claude", "fixed_redial_clock")
@pytest.mark.parametrize("begun,spares,told", [
    (False, ["small", "fits"], "trying {c} after a connection reset on {lost}; the earlier attempt’s outcome and any unreported cost "
                               "stay unknown. The request to {b} was not sent."),
    (False, ["held", "fits"], "trying {c} after no usable answer on {model}. That came after a connection reset on {lost}; the earlier "
                              "attempt’s outcome and any unreported cost stay unknown."),
    (True, ["small", "small"], "the request to {model} was not sent because it did not fit that context window. That came after a "
                               "connection reset on {lost}; generation had already begun there, and any unreported cost stays unknown."),
], ids=["past_one_that_is_too_small", "past_one_a_gate_held", "none_was_sent"])
def test_the_reason_of_a_lost_claude_code_request_waits_past_a_spare_that_was_not_sent(main_call, monkeypatch, begun, spares, told):
    """A spare's own row is never shown when its request is not sent. The walk's next row tells the reason it would have
    told, once and as the lost request's own. The row of a spare that is sent starts with it and then names the request
    that was not; a row past a gate and the walk's last row add it after their own words."""
    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _capacity_main(monkeypatch, ctx, owner, fallback_window=150_000, third=True)
    monkeypatch.setenv("OUROBOROS_MODEL", CLAUDE)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "claude-login", "fallback": ["account-b", "account-c"]}))
    codex_route = context._context_fit_route

    def route_evidence(task, **kwargs):
        route, evidence = codex_route(task, **kwargs)
        if (role := task["model_role"]) == "main":
            route["model"], evidence.route_fp, evidence.source_id = CLAUDE, "capacity-claude-login", "claude"
            evidence.credential_profile_id, evidence.account_fingerprint = "claude-login", None
        else:
            evidence.window_tokens = 150_000 if spares[int(role.removeprefix("fallback:"))] == "small" else 400_000
        return route, evidence

    monkeypatch.setattr(context, "_context_fit_route", route_evidence)
    ctx.context_fit_plan = tools._ctx.context_fit_plan = replace(
        ctx.context_fit_plan, model=CLAUDE, model_route=dict(ANSWERED), route_fp="capacity-claude-login")
    tools._ctx.task_model_override = CLAUDE
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda *_a: False)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: {})
    if "held" in spares:  # it ends the first spare's call before the send and leaves no row of that call
        monkeypatch.setattr("ouroboros.loop_llm_call.timeout_repeat_blocked",
                            lambda _usage: getattr(tools._ctx.context_fit_plan, "model_role", "") == "fallback:0")
    answers = ROUTE_C if "fits" in spares else ANSWERED  # with no spare that fits, Main itself writes the closing summary
    _ends(gateway, _lost(begun), _reply(answers, {"role": "assistant", "content": "Answered."}))
    _bounded_creates(monkeypatch, gateway, 2)
    text, _usage, notes, _trace = _run_sibling_loop(ctx, tools, events)

    assert [account for _source, _model, account in _sent(gateway)] == ["claude-login", answers["credentialProfileId"]]
    b, c = (f"{MODEL} (account: account-{name}; pinned account: siblings were not tried)" for name in "bc")
    assert text == "Answered." and [note for note in notes if "connection reset" in note] == [
        "⚡ Fallback: " + told.format(b=b, c=c, model=MODEL, lost=CLAUDE)]


def test_native_fallback_exact_local_nano_refusal_preserves_server_reply(main_call, monkeypatch):
    from ouroboros.context_view_facts import FALLBACK_PRESEND_SIZE_KEY, SIZE_REFUSAL_KEY
    from ouroboros.outcomes import derive_loop_outcome
    from ouroboros.route_inspection import inspect_route_tool
    from tests._openrouter_wire import observe_route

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
    # No typed failure arrives: the engine's vendor code alone names the recorded cause.
    assert [row.get("model_response") for row in rows] == [{"outcome": "failed", "cause": "overload"}] * 6
    monkeypatch.setattr(llm_claudexor, "metadata_gateway", lambda *a, **kw: None)
    tool = json.loads(inspect_route_tool(SimpleNamespace(drive_root=ctx.drive_root), route=MODEL))["empirical"]
    for stats in (tool, observe_route(ctx.drive_root, monkeypatch, MODEL)):
        assert (stats["accepted_calls"], stats["failed_calls"], stats["unresolved_calls"]) == (0, 6, 0)
        assert stats["failure_causes"] == [{"status": None, "words": "overload", "count": 6}]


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


# --- a round without a typed denial redials as it always did (the control for the denial suites) -----


@pytest.mark.usefixtures("fixed_redial_clock")
def test_without_a_typed_denial_the_round_redials_as_it_always_did(main_call, monkeypatch):
    """W5 (control): the W4 sequence with a non-refusal error in place of a content refusal behaves as the base release:
    the primary's own failure holds nothing back, and the redial after the wait is the base's (there, the primary)."""
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                         {A: [_BAD, _says("never")], B: [_BAD], C: [_LOST] * 8 + [_says("third")]},
                         accounts=("account-b", "account-c"))
    assert run.models[:4] == [A, B, C, A] and run.waits == [4.0]


def test_content_filter_refusal_shares_strict_denial_lifecycle(main_call, monkeypatch):
    """Any content refusal (content_filter from Claude/API or Codex cyber_policy) enforces the unified denial
    lifecycle: zero same-round redial and zero recovery wait beside an unknown attempt."""
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                         {A: [_BAD, _says("never")], B: [_FILTERED], C: [_LOST] * 8 + [_says("third")]},
                         accounts=("account-b", "account-c"))
    assert run.models == [A, B, C] and run.waits == [] and run.source == "provider_outcome_unknown_no_resend"


def test_claude_mid_launch_content_refusal_falls_back_with_telemetry_and_no_account_penalty(main_call, monkeypatch):
    """A settled Claudexor Claude mid-launch refusal_retry short-circuits without account rotation, falls back
    immediately to the configured spare, records refusal telemetry on llm_api_error, and sets _primary_departure_cause."""
    import json
    from tests._native_model_testing import result as engine_result

    claude_refusal = (
        {
            **engine_result(
                outcome="failed",
                route={"source": "claude", "credentialProfileId": "account-a", "accountFingerprint": None, "model": "claude-opus-5-6"},
                problem={
                    "code": "provider_refused",
                    "message": "Claude declined the content of this request (frontier_llm).",
                    "retryable": False,
                    "context": {
                        "stopReason": "refusal",
                        "refusalCategory": "frontier_llm",
                        "midLaunchRefusal": True,
                        "refusalRetries": 1,
                        "failure": {"cause": "content_refusal", "scope": "request", "generation": "started"},
                    },
                },
            ),
            "message": None,
        },
        "response_received",
    )
    run = _scripted_round(
        main_call, monkeypatch, [SIBLING],
        {A: [claude_refusal, _says("never")], B: [_says("codex-saved")]},
        accounts=("account-a", "account-b"),
    )
    assert run.text == "codex-saved" and run.models == [A, B]
    events = [json.loads(line) for line in (main_call[0].drive_logs / "events.jsonl").read_text().splitlines()]
    api_err = next(e for e in events if e.get("type") == "llm_api_error" and e.get("error_kind") == "content_filter")
    assert api_err["refusal_category"] == "frontier_llm"
    assert api_err["mid_launch_refusal"] is True
    assert api_err["refusal_retries"] == 1
    dep = run.usage.get("_primary_departure_cause")
    assert isinstance(dep, dict) and dep.get("cause") == "content_filter"


def test_review_regressions_locality_unproved_scope_empty_refusal_and_salvage(tmp_path):
    """Regression locks from dual-model review:
    - remote vs local same-selector model_identity stays distinct (never excludes local fallback)
    - unproved scope='account' / retryable=True content_refusal is not classified as content_filter
    - empty reply with msg.refusal + finish_reason='stop' classifies as provider_content_refusal
    - latest_llm_response_text never resurrects rejected content_filter payloads as host_salvage."""
    from ouroboros.failure_classification import classify_claudexor_failure_fact
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.loop_llm_call import _classify_empty_response
    from ouroboros.loop_routes import model_identity
    from ouroboros.observability import latest_llm_response_text, persist_call

    # 1. Locality-preserving identity for API selectors (and always tuple, never str chars)
    rem = model_identity("openai::gpt-5", False)
    loc = model_identity("openai::gpt-5", True)
    assert isinstance(rem, tuple) and isinstance(loc, tuple) and rem != loc

    # 2. Unproved scope=account / retryable=True does NOT trigger content_filter
    unproved = ClaudexorModelError({
        "code": "provider_refused", "message": "account policy", "retryable": False,
        "context": {"failure": {"cause": "content_refusal", "scope": "account", "generation": "unknown"}},
    })
    assert classify_claudexor_failure_fact(unproved, 403) is None

    # 3. Empty reply with message.refusal + finish_reason='stop'
    assert _classify_empty_response(
        {"prompt_tokens": 5, "response_finish_reason": "stop"},
        {"role": "assistant", "content": "", "refusal": "Cannot assist."},
    ) == ("provider_content_refusal", False, True)

    # 4. latest_llm_response_text skips rejected content_filter payloads
    drive = tmp_path / "drive"
    persist_call(
        drive, task_id="t-salv", call_id="llm_0001_response", call_type="llm_response",
        payload={
            "message": {"role": "assistant", "content": '{"verdict":"PASS"}'},
            "usage": {"response_finish_reason": "content_filter"},
        },
    )
    assert latest_llm_response_text(drive, "t-salv") == ""

