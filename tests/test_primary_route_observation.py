"""Natural-round consumer regressions: metadata never becomes a recovery send."""
from types import SimpleNamespace

import pytest

from ouroboros import primary_route_observation as observation
from tests import test_unknown_fallback_first as fallback_fixtures
from tests.test_unknown_fallback_first import PRIMARY, _RouteLLM, _death, _run

data_root = fallback_fixtures.data_root


def test_shared_loop_observes_only_at_natural_boundaries_and_keeps_failed_refresh_historical(data_root, tmp_path, monkeypatch):
    from ouroboros import llm_probe
    from tests.test_completion_selection import finish
    from tests._usage_store_testing import ledger_rows

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one")
    clock, probes = [0], []
    monkeypatch.setattr(observation, "time", SimpleNamespace(monotonic=lambda: clock[0], time=lambda: 1))
    answers = iter([{"kind": "upstream_catalog", "source": "codex", "credential_profile_id": "new-account",
                     "account_fingerprint": "new-fingerprint", "observed_at": "2026-10-09T10:00:00Z"},
                    {"kind": "upstream_catalog", "source": "codex", "credential_profile_id": "new-account",
                     "account_fingerprint": "new-fingerprint", "observed_at": "2026-10-09T10:03:00Z"}, {}])
    def metadata(*args, **kwargs):
        probes.append((args, kwargs))
        return next(answers)
    monkeypatch.setattr(llm_probe, "upstream_transport_reachable", metadata)
    llm = _RouteLLM(data_root, **{PRIMARY: [_death]})
    chat, rounds = llm.chat, []
    def scripted(**kwargs):
        message, usage = chat(**kwargs)
        assert kwargs["model"] == "fb/one"
        rounds.append(kwargs)
        clock[0] = [0, 30, 150, 300, 301][len(rounds) - 1]
        if len(rounds) == 5:
            return finish("completed on fallback"), usage
        return {"role": "assistant", "content": "", "tool_calls": [{"id": f"read-{len(rounds)}", "type": "function",
                 "function": {"name": "chat_history", "arguments": "{}"}}]}, usage
    llm.chat = scripted
    text, usage, trace, registry = _run(tmp_path, llm)
    assert text == "completed on fallback"
    assert [model for model, _ in llm.sent] == [PRIMARY] + ["fb/one"] * 5
    assert len(ledger_rows(data_root)) == 6  # observations create no attempts or reservation
    assert len(probes) == 3
    assert all(args[1] == PRIMARY and kw["account_override"] == "" and kw["expected_route"] is None
               and 0 < kw["timeout"] <= 3 for args, kw in probes)
    notes = trace["primary_route_observations"]
    assert [note["facts"]["kind"] for note in notes] == ["upstream_catalog", "unconfirmed"]
    assert all(note["generation_tested"] is False for note in notes)
    assert registry._ctx._primary_route_observation["facts"] == {"kind": "unconfirmed"}
    final_prompt = str(rounds[-1]["messages"])
    assert "Earlier observations are historical" in final_prompt and 'switch_model(primary="return")' in final_prompt
    assert not usage.get("primary_return_results")


@pytest.mark.parametrize("role,pin,local,exact,deferred", [
    ("consciousness", "", False, False, None), ("main", "chosen-account", False, False, None),
    ("main", "", True, False, None), ("main", "", False, True, None), ("main", "", False, False, True),
])
def test_round_consumer_preserves_role_pin_locality_and_exact_isolation(monkeypatch, role, pin, local, exact, deferred):
    import json
    from ouroboros import llm_probe, loop, loop_model_call, local_model
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY

    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({role: pin}))
    probes = []
    monkeypatch.setattr(llm_probe, "upstream_transport_reachable", lambda *a, **k: probes.append(k) or {"kind": "upstream_http"})
    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(serving_context_evidence=lambda: {"confirmed": True, "source": "owned_server_arguments"}))
    owner = SimpleNamespace(primary_route={"model": "claudexor::codex=future", "use_local": local, "role": role},
                            exact_model_route=exact, task_metadata={}, _execution_trace={})
    monkeypatch.setattr(loop, "_dispatch_round_model", lambda *_a, **_k: ({"content": "accepted fallback"}, 0))
    monkeypatch.setattr(loop, "_measure_round_main_fit", lambda *_a, **_k: None)
    monkeypatch.setattr(loop_model_call.routing_wait, "append_routing_receipts", lambda _ctx: False)
    monkeypatch.setattr(loop_model_call, "_project_wake_input", lambda _ctx: False)
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=owner), llm=object(), context_fit_plan=None,
        messages=[{"role": "user", "content": "go"}], defer_resource_wait=deferred, attempt_cap=None,
        accumulated_usage={}, active_context_mode="max", active_model="fallback/model", active_use_local=False, tool_schemas=[])
    loop_model_call._call_round_model(ctx)
    assert bool(probes) is (not local and not exact and deferred is None)
    if probes:
        assert probes[0]["model_role"] == role and probes[0]["account_override"] == pin
    assert bool(owner._execution_trace) is (not exact and deferred is None)


def test_a_requested_return_is_not_an_accepted_response(monkeypatch):
    owner = SimpleNamespace(_execution_trace={})
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=owner), active_model=PRIMARY, active_use_local=False, accumulated_usage={})
    observation.record_primary_return_request(owner, PRIMARY, False, "main")
    observation.record_round_route_result(ctx, "main", accepted=False)
    ctx.active_model = "fallback/model"
    observation.record_round_route_result(ctx, "fallback:0", accepted=True)
    assert owner._execution_trace["primary_return_requests"][0]["status"] == "requested"
    assert ctx.accumulated_usage["primary_return_results"][0]["status"] == "no_accepted_response"
    assert [row["to_binding"][0] for row in ctx.accumulated_usage["accepted_routes"]] == ["fallback/model"]


def test_a_return_answered_by_another_route_is_not_the_primarys_accepted_response():
    owner = SimpleNamespace(_execution_trace={})
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=owner), active_model=PRIMARY, active_use_local=False, accumulated_usage={})
    observation.record_primary_return_request(owner, PRIMARY, False, "main")
    ctx.active_model = "fallback/model"  # the round's wait reroute answered on the fallback
    observation.record_round_route_result(ctx, "main", accepted=True)
    result = ctx.accumulated_usage["primary_return_results"][0]
    assert result["status"] == "answered_by_other_route"
    assert result["requested_binding"][0] == PRIMARY and result["actual_binding"][0] == "fallback/model"
    assert [row["to_binding"][0] for row in ctx.accumulated_usage["accepted_routes"]] == ["fallback/model"]


@pytest.mark.parametrize('accepted', [True, False])
def test_shared_loop_records_requested_return_separately_from_actual_acceptance(data_root, tmp_path, monkeypatch, accepted):
    from tests.test_completion_selection import finish
    from ouroboros import llm_probe
    monkeypatch.setenv('OUROBOROS_MODEL_FALLBACKS', 'fb/one')
    monkeypatch.setattr(llm_probe, 'upstream_transport_reachable', lambda *a, **k: {})
    scripts = [_death] + ([] if accepted else [lambda: RuntimeError('HTTP 400 bad request')])
    llm = _RouteLLM(data_root, **{PRIMARY: scripts})
    import queue
    events = queue.Queue()
    chat, requested = llm.chat, []
    published_at_send = []
    def scripted(**kwargs):
        published_at_send.append([row["lead"] for row in list(events.queue) if row.get("type") == "work_lead"])
        message, usage = chat(**kwargs)
        if not requested:
            requested.append(True)
            return {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'return', 'type': 'function',
                'function': {'name': 'switch_model', 'arguments': '{"primary":"return"}'}}]}, usage
        return finish('finished'), usage
    llm.chat = scripted
    _, usage, trace, _ = _run(tmp_path, llm, event_queue=events)
    assert len(trace['primary_return_requests']) == 1
    returned = usage['primary_return_results']
    assert len(returned) == 1 and returned[0]['requested_binding'][0] == PRIMARY
    assert returned[0]['status'] == ('accepted_response' if accepted else 'no_accepted_response')
    assert [model for model, _ in llm.sent][:3] == [PRIMARY, 'fb/one', PRIMARY]
    assert llm.sent[-1][0] == (PRIMARY if accepted else 'fb/one')

    facts = [row["lead"] for row in list(events.queue) if row.get("type") == "work_lead"]
    assert facts[0] == {"model": PRIMARY, "use_local": False, "basis": "main"}
    assert facts[1]["basis"] == "fallback" and facts[1]["role"] == "fallback:0"
    assert facts[1]["primary"]["model"] == PRIMARY
    # Applying a request before the send does not yet claim the primary answered.
    assert published_at_send[2][-1]["basis"] == "fallback", (
        [[r["basis"] for r in rows] for rows in published_at_send], [r["basis"] for r in facts])
    assert [fact["basis"] for fact in facts] == (["main", "fallback", "main"] if accepted else ["main", "fallback"])


@pytest.mark.parametrize('elapsed', [1, 4])
def test_owned_metadata_handshake_and_catalog_share_one_non_generating_budget(monkeypatch, elapsed):
    from ouroboros import llm_capability_policy, llm_claudexor
    calls = []
    clock = iter([10, 10 + elapsed])
    monkeypatch.setattr('time.monotonic', lambda: next(clock, 10 + elapsed))
    gateway = SimpleNamespace(operations=lambda **kw: calls.append(('operations', kw)) or [],
                              list_source_models=lambda *a, **kw: calls.append(('catalog', kw)) or {},
                              close=lambda: calls.append(('closed', {})))
    def read(**kwargs):
        calls.append(('handshake', kwargs))
        return gateway
    monkeypatch.setattr(llm_capability_policy, 'read_owned_gateway', read)
    if elapsed > 3:
        with pytest.raises(TimeoutError):
            llm_claudexor.model_catalog('codex', timeout_sec=3)
        assert [name for name, _ in calls] == ['handshake', 'closed']
    else:
        llm_claudexor.model_catalog('codex', requested_model='future', timeout_sec=3)
        assert calls[0] == ('handshake', {'timeout_sec': 3})
        assert calls[1:3] == [('operations', {'timeout_sec': 2}),
                              ('catalog', {'requested_model': 'future', 'timeout_sec': 2})]
        assert calls[-1][0] == 'closed'


# -- the selected alternate's own first input (#3169) --------------------------------------------------------------

TRIAL_FALLBACK = "fb/one"


def _trial(*, usage=None, round_idx=2, model=TRIAL_FALLBACK, primary=PRIMARY, is_primary=False, chosen_by=""):
    """The rows a selected alternate's request gains before its fit, from the host's record of the turn alone."""
    ctx = SimpleNamespace(primary_route={"model": primary, "use_local": False, "role": "main"}, task_metadata={},
                          task_model_override=primary if chosen_by else "", task_route_source=chosen_by)
    rows: list = []
    observation.tell_fallback_trial(rows, tool_ctx=ctx, model=model, use_local=False, role="fallback:0", waiter=None,
                                    held=None, is_primary=is_primary, usage=dict(usage or {}), round_idx=round_idx)
    return rows


def test_a_selected_alternate_reads_its_role_the_primary_and_each_bindings_payment_before_its_first_send():
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, host_row_intact

    earlier = {"execution_id": "exec", "_last_llm_failure": {"failure_code": "auth_error", "error": "fixture 401 words"}}
    [row] = _trial(usage=earlier)
    text = row["content"]
    assert row[HOST_CONTEXT_KIND_KEY] == observation.FALLBACK_TRIAL_KIND and host_row_intact(row)
    assert f"{TRIAL_FALLBACK} as the fallback (role fallback:0)" in text and f"primary then was {PRIMARY}" in text
    # Each payment basis is its own binding's, never a price or an earlier answer's money.
    assert f"The primary's payment: {observation._payment_basis(PRIMARY, False)}." in text
    assert f"The selected route's payment: {observation._payment_basis(TRIAL_FALLBACK, False)}." in text
    assert "$" not in text and "answered" not in text
    # The earlier failure admits nothing here: neither its class nor its words are repeated.
    assert "auth_error" not in text and "fixture 401 words" not in text
    [earlier] = _trial(round_idx=1)
    before = dict(earlier)
    for choices in (("return", "wait"), ("return",), ("wait",), (), None):
        schemas = [{"type": "function", "function": {"name": "switch_model", "parameters": {
            "properties": {"primary": {"enum": choices}}}}}] if choices is not None else []
        rows = [earlier, row]
        assert observation.project_fallback_trial(rows, schemas, row) is row
        assert host_row_intact(row) and earlier == before
        assert ('switch_model(primary="return")' in row["content"]) is ("return" in (choices or ()))
        assert ('switch_model(primary="wait")' in row["content"]) is ("wait" in (choices or ()))
        assert ("whether it accepted the request" in row["content"]) is bool(choices)
    assert observation.project_fallback_trial([earlier], [], row) is None
    assert earlier == before


BILLED_PRIMARY = "claudexor::codex=example"


@pytest.mark.parametrize("model,local,pin,reported", [
    pytest.param(BILLED_PRIMARY, False, "", True, id="same"),
    pytest.param(BILLED_PRIMARY, False, "old-account", False, id="other-pin"),
    pytest.param(BILLED_PRIMARY, True, "", False, id="other-locality"),
    pytest.param("another/model", False, "", False, id="other-model"),
])
def test_previous_primary_payment_requires_the_same_binding(monkeypatch, model, local, pin, reported):
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY

    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, "{}")
    monkeypatch.setattr("ouroboros.utils.utc_now_iso", lambda: "2026-01-01T00:00:00Z")
    prior = {"request_binding": [model, local, pin], "billing": "subscription_entitlement", "cost": 37}
    [row] = _trial(primary=BILLED_PRIMARY, usage={observation.PRIMARY_CALL_KEY: prior})
    assert ("The engine reported subscription entitlement billing for the last accepted call" in row["content"]) is reported
    assert "37" not in row["content"]


@pytest.mark.parametrize("chosen_by,named", [("owner", "chosen by my human on this work's card"), ("", None)])
def test_the_primarys_chooser_is_named_only_where_the_host_recorded_it(chosen_by, named):
    [row] = _trial(chosen_by=chosen_by)
    chooser = row["content"].split("(role main", 1)[1].split("). The primary's payment", 1)[0]
    assert chooser == (f"; {named}" if named else "")


@pytest.mark.parametrize("stop,told", [
    pytest.param({"failure_code": "content_filter"}, False, id="filtered-reply"),
    pytest.param({"failure_code": "codex_content_policy_denied"}, False, id="codex-denial"),
    pytest.param({"failure_code": "auth_error", "stream_403_display_kind": "content_filter"}, False, id="policy-403"),
    pytest.param({"failure_code": "auth_error", "stream_403_display_kind": "access_refused"}, True, id="plain-403"),
    pytest.param({"failure_code": "content_filter", "round": 1, "round_id": "exec:round:1"}, True, id="earlier-round"),
    pytest.param({"failure_code": "content_filter", "round_id": "earlier-exec:round:2"}, True, id="earlier-execution"),
])
def test_a_round_that_met_a_content_stop_offers_no_route_choice_over_it(stop, told):
    usage = {"execution_id": "exec", "llm_call_refs": [{"llm_call_id": "c1", "round": 2, "round_id": "exec:round:2", **stop}]}
    assert bool(_trial(usage=usage)) is told


def test_only_a_configured_alternate_adds_a_selection_record():
    assert _trial(is_primary=True) == [] and _trial(is_primary=None) == [] and _trial(model=PRIMARY) == []
    [trial] = _trial()
    assert "while preparing this request in round 2" in trial["content"]
    assert "not a later route decision or instruction" in trial["content"]


@pytest.mark.parametrize("pin,later,attributed", [
    pytest.param("account-a", "account-b", False, id="changed-pin"),
    pytest.param("account-a", "account-a", True, id="same-pin"),
    pytest.param("", "", True, id="auto-remains-auto"),
    pytest.param("", "account-b", False, id="auto-to-pin"),
    pytest.param(None, "", False, id="unrecorded-is-not-auto"),
])
def test_primary_billing_uses_the_accepted_requests_pin_not_later_settings(monkeypatch, pin, later, attributed):
    import json

    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY

    owner = SimpleNamespace(primary_route={"model": BILLED_PRIMARY, "use_local": False, "role": "main"})
    receipt = {"round": 1, "llm_call_id": "call-1", "model": BILLED_PRIMARY, "use_local": False,
               "requested_profile": pin, "observed_route": {"credentialProfileId": "served-account"}}
    call = {"round": 1, "billing": "subscription_entitlement"}
    usage = {"_last_round_cache_usage": call, "_last_llm_call_meta": receipt}
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=owner), active_model=BILLED_PRIMARY,
                          active_use_local=False, round_idx=1, accumulated_usage=usage)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": later}))
    observation.record_round_route_result(ctx, "main", accepted=True, own_call=receipt)
    prior = usage[observation.PRIMARY_CALL_KEY]
    assert prior["request_binding"] == ([BILLED_PRIMARY, False, pin] if pin is not None else None)
    [row] = _trial(primary=BILLED_PRIMARY, usage=usage)
    assert ("The engine reported subscription entitlement billing" in row["content"]) is attributed
    assert "served-account" not in row["content"]


def test_a_zai_notice_names_the_selected_connections_plan_without_inferring_a_charge(monkeypatch):
    from ouroboros.provider_models import CONNECTIONS_KEY

    settings = {"ZAI_PLAN": "", CONNECTIONS_KEY: [
        {"kind": "zai", "name": "coding-fixture", "plan": "coding", "api_key": "synthetic"},
        {"kind": "zai", "name": "unconfigured-fixture", "plan": "coding"},
    ]}
    monkeypatch.setattr("ouroboros.provider_connections.runtime_setting", settings.get)
    [row] = _trial(primary="zai@coding-fixture::glm", model="zai::glm")
    text = row["content"]
    assert "The primary's payment: configured Z.ai Coding Plan endpoint" in text
    assert "The selected route's payment: configured Z.ai pay-as-you-go endpoint" in text
    assert text.count("does not establish the individual call's charge") == 2
    assert "api.z.ai" not in text
    [row] = _trial(primary="zai@unconfigured-fixture::glm", model="zai::glm")
    assert "its configured payment plan could not be read" in row["content"] and "Coding Plan" not in row["content"]


@pytest.mark.parametrize("model", [BILLED_PRIMARY, BILLED_PRIMARY + " (local)"], ids=["plain-id", "id-ending-in-label"])
def test_a_network_bindings_account_payment_and_receipt_follow_its_lane_not_its_label(monkeypatch, model):
    """A binding states its lane: on the network lane an id ending in " (local)" is still the engine route a send
    takes (``parse_model_route(use_local=False)``), with its chosen account, payment and receipt; the local lane and Auto
    stay themselves."""
    import json

    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY

    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "chosen-fixture"}))
    asked = []
    monkeypatch.setattr("ouroboros.loop_messages.cached_tariff_text",
                        lambda name, provider, prompt: asked.append((name, provider)) or "tariff fixture")
    agent = SimpleNamespace(task_metadata={"configured_subagent": {"selected_subagent_id": "agent-fixture", "route": {
        "kind": "api_model", "credential_profile_id": "agent-pin-fixture"}}})
    assert observation._prepared_binding(agent, model, False, "subagent:agent-fixture", None) == (
        model, False, "agent-pin-fixture")
    owner = SimpleNamespace(primary_route={"model": model, "use_local": False, "role": "main"}, task_metadata={},
                            task_model_override="", task_route_source="")
    binding = observation._prepared_binding(owner, model, False, "main", None)
    assert binding == (model, False, "chosen-fixture")
    assert observation._route_words(binding) == f"{model} (account: chosen-fixture)"
    assert observation._payment_basis(model, False).startswith("a Claudexor model route")
    receipt = {"round": 1, "llm_call_id": "call-1", "model": model, "use_local": False, "requested_profile": "chosen-fixture"}
    usage = {"_last_round_cache_usage": {"round": 1, "billing": "subscription_entitlement"}, "_last_llm_call_meta": receipt}
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=owner), active_model=model, active_use_local=False, round_idx=1,
                          accumulated_usage=usage)
    observation.record_round_route_result(ctx, "main", accepted=True, own_call=receipt)
    assert usage[observation.PRIMARY_CALL_KEY]["request_binding"] == list(binding)
    [row] = _trial(primary=model, usage=usage)
    assert f"primary then was {model} (account: chosen-fixture) (role main)" in row["content"]
    assert "The engine reported subscription entitlement billing for the last accepted call" in row["content"]
    facts = observation.route_facts_text(owner, model=TRIAL_FALLBACK, use_local=False, role="fallback:0",
                                         failed_model=model, failure={"failure_code": "quota_exhausted"}, waiter=None,
                                         usage=usage, round_idx=1)
    assert f"primary route is {model} (role main; account chosen-fixture) via claudexor" in facts
    assert "The primary's own last accepted call in this task (round 1, call-1)" in facts and (model, "claudexor") in asked
    local = observation._prepared_binding(owner, BILLED_PRIMARY, True, "main", None)
    assert local == (BILLED_PRIMARY, True, "") and observation._route_words(local) == f"{BILLED_PRIMARY} (local)"
    assert observation._payment_basis(BILLED_PRIMARY, True) == "the built-in local route has no provider charge"
    assert observation._request_binding({**receipt, "model": BILLED_PRIMARY, "use_local": True}) == [BILLED_PRIMARY, True, ""]
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, "{}")
    auto = observation._prepared_binding(owner, model, False, "main", None)
    assert auto == (model, False, "") and observation._route_words(auto) == f"{model} (account: Auto)"


@pytest.mark.parametrize("failure_code", ["content_filter", "codex_content_policy_denied"])
def test_content_refusal_departure_suppresses_primary_probes_across_hops_until_primary_accepts(
        data_root, tmp_path, monkeypatch, failure_code):
    """Departing the primary on a content refusal suppresses 120s primary probes, survives fallback B -> C hops,
    omits primary='wait' in route facts, and resumes normal probing once an accepted primary response clears it."""
    from ouroboros import llm_probe
    from tests.test_completion_selection import finish

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "fb/one,fb/two")
    clock, probes = [0], []
    monkeypatch.setattr(observation, "time", SimpleNamespace(monotonic=lambda: clock[0], time=lambda: 1))
    monkeypatch.setattr(llm_probe, "upstream_transport_reachable",
                        lambda *a, **k: probes.append((a, k)) or {"kind": "upstream_http"})

    from ouroboros.llm_claudexor import ClaudexorModelError

    if failure_code == "content_filter":
        refusal_step = (
            {"role": "assistant", "content": "", "refusal": "Blocked by policy."},
            {"prompt_tokens": 5, "response_finish_reason": "content_filter"},
        )
    else:
        def refusal_step():
            err = ClaudexorModelError(
                {"code": "provider_failed", "message": "cyber_policy", "retryable": False,
                 "context": {"vendorCode": "cyber_policy"}},
                route={"source": "codex", "model": PRIMARY},
            )
            err.content_policy_denial = True
            return err

    def _non_refusal():
        return RuntimeError("HTTP 400 bad request")

    # Primary: round 1 content refusal; round 2 walk tries primary (refuses again -> fb/two); round 4 accepted return; round 5 non-refusal error.
    # fb/one: round 1 answers; round 2 non-refusal error (triggers hop to fb/two); round 5 answers; round 6 finishes.
    # fb/two: round 2 answers; round 3 requests explicit switch_model(primary="return").
    llm = _RouteLLM(data_root, **{PRIMARY: [refusal_step, refusal_step, None, _non_refusal],
                                  "fb/one": [None, _non_refusal, None, None], "fb/two": [None, None]})
    chat, step, prompts_seen = llm.chat, [0], []

    def scripted(**kwargs):
        prompts_seen.append((kwargs["model"], str(kwargs["messages"])))
        step[0] += 1
        clock[0] = step[0] * 200
        message, usage = chat(**kwargs)
        if message.get("refusal") or usage.get("response_finish_reason") == "content_filter":
            return message, usage
        model = kwargs["model"]
        if model == "fb/one" and step[0] == 2:  # round 1 adopted fb/one
            return {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                    "function": {"name": "chat_history", "arguments": "{}"}}]}, usage
        if model == "fb/two" and step[0] == 5:  # round 2 hopped fb/one -> (primary refused) -> fb/two
            return {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function",
                    "function": {"name": "chat_history", "arguments": "{}"}}]}, usage
        if model == "fb/two" and step[0] == 6:  # round 3 explicit return
            return {"role": "assistant", "content": "", "tool_calls": [{"id": "ret", "type": "function",
                    "function": {"name": "switch_model", "arguments": '{"primary":"return"}'}}]}, usage
        if model == PRIMARY and step[0] == 7:  # round 4 primary accepted
            return {"role": "assistant", "content": "", "tool_calls": [{"id": "c4", "type": "function",
                    "function": {"name": "chat_history", "arguments": "{}"}}]}, usage
        if model == "fb/one" and step[0] == 9:  # round 5 primary failed non-refusal -> fb/one
            return {"role": "assistant", "content": "", "tool_calls": [{"id": "c5", "type": "function",
                    "function": {"name": "chat_history", "arguments": "{}"}}]}, usage
        return finish("done"), usage

    llm.chat = scripted
    text, usage, trace, _registry = _run(tmp_path, llm)
    assert text == "done"
    assert [m for m, _ in llm.sent] == [PRIMARY, "fb/one", "fb/one", PRIMARY, "fb/two", "fb/two", PRIMARY, PRIMARY, "fb/one", "fb/one"]
    # Probes were suppressed on rounds 2 & 3 (while departed on refusal, even across fb/one -> fb/two),
    # and resumed ONLY on round 6 after primary accepted and later departed on non-refusal error.
    assert len(probes) == 1
    assert len(trace.get("primary_route_observations") or []) == 1
    assert 'switch_model(primary="wait")' not in prompts_seen[2][1]  # round 2 route facts omitted wait
    assert (usage.get("_primary_departure_cause") or {}).get("cause") == "bad_request"


def test_departure_cause_hides_wait_on_later_trial_and_clears_when_primary_changes():
    """Later B->C fallback trials omit switch_model(primary='wait') when primary departed on refusal,
    and replacing the primary route in Settings stops suppressing probes for the new primary."""
    usage = {"_primary_departure_cause": {"binding": [PRIMARY, False, ""], "cause": "content_filter"}}
    owner = SimpleNamespace(primary_route={"model": PRIMARY, "use_local": False, "role": "main"}, task_metadata={})
    assert observation.primary_departed_on_content_refusal(usage, owner) is True

    [trial] = _trial(usage=usage)
    schemas = [{"type": "function", "function": {"name": "switch_model", "parameters": {
        "properties": {"primary": {"enum": ("return", "wait")}}}}}]
    observation.project_fallback_trial([trial], schemas, trial, hide_wait=True)
    assert 'switch_model(primary="return")' in trial["content"]
    assert 'switch_model(primary="wait")' not in trial["content"]

    # Primary replaced by Settings: stale departure cause no longer applies to the new primary.
    owner.primary_route = {"model": "new/primary", "use_local": False, "role": "main"}
    assert observation.primary_departed_on_content_refusal(usage, owner) is False


@pytest.mark.parametrize("executor", ["followed", "frozen-row", "frozen-supervisor"])
def test_pinned_supervisor_primary_return_matches_accepted_response(executor):
    """record_primary_return_request must record the supervisor's actual pinned account (followed or frozen)
    so a matching return records accepted_response instead of answered_by_other_route."""
    from ouroboros import route_choice
    from tests.test_subscription_send_binding import CODEX, EXECUTORS, ROLE, SETTINGS

    task, account = EXECUTORS[executor]
    owner = SimpleNamespace(
        task_metadata=task["task_metadata"],
        primary_route={"model": CODEX, "use_local": False, "role": ROLE},
        _execution_trace={},
    )
    receipt = {"round": 1, "llm_call_id": "call-ret", "model": CODEX, "use_local": False, "requested_profile": account}
    usage = {"_last_round_cache_usage": {"round": 1}, "_last_llm_call_meta": receipt}
    ctx = SimpleNamespace(
        tools=SimpleNamespace(_ctx=owner), active_model=CODEX, active_use_local=False,
        round_idx=1, accumulated_usage=usage,
    )
    with route_choice.live_route_scope(read_only_settings=SETTINGS):
        observation.record_primary_return_request(owner, CODEX, False, ROLE)
        assert owner._execution_trace["primary_return_requests"][0]["requested_binding"] == (CODEX, False, account)
        observation.record_round_route_result(ctx, ROLE, accepted=True, own_call=receipt)
    result = usage["primary_return_results"][0]
    assert result["status"] == "accepted_response"
    assert result["requested_binding"] == (CODEX, False, account)
    assert result["actual_binding"] == (CODEX, False, account)


def test_pinned_supervisor_fallback_candidates_and_content_refusal_observation(monkeypatch):
    """R14 remaining P1: A pinned supervisor inheriting Main's account keeps same-model Auto fallbacks distinct in
    fallback_candidates, records its inherited pin in primary_and_acting, and drops content-refusal suppression when
    Main's pin moves to another account."""
    import json
    from ouroboros import loop_routes, route_choice
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    from tests.test_subscription_send_binding import CODEX, EXECUTORS, ROLE

    task, _orig_account = EXECUTORS["followed"]
    monkeypatch.setenv("OUROBOROS_MODEL", CODEX)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", CODEX)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    owner = SimpleNamespace(
        task_metadata=task["task_metadata"],
        primary_route={"model": CODEX, "use_local": False, "role": ROLE},
    )
    candidates = loop_routes.fallback_candidates(owner, CODEX, False, ROLE, waiter=None)
    assert candidates == [(CODEX, "fallback:0", False, False)]

    ctx = SimpleNamespace(
        tools=SimpleNamespace(_ctx=owner), active_model=CODEX, active_use_local=False,
        context_fit_plan=SimpleNamespace(model_role="fallback:0"),
    )
    assert observation.primary_and_acting(ctx, waiter=None) == ((CODEX, False, "account-a"), (CODEX, False, ""))

    usage = {}
    observation.update_primary_departure_cause(
        usage, owner, model=CODEX, use_local=False, role="fallback:0",
        entry_model=CODEX, entry_use_local=False, entry_role=ROLE,
        entry_failure={"failure_code": "content_filter"}, round_idx=1, answered=True, waiter=None,
    )
    assert usage["_primary_departure_cause"] == {"binding": [CODEX, False, "account-a"], "cause": "content_filter"}
    assert observation.primary_departed_on_content_refusal(usage, owner) is True

    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-d"}))
    with route_choice.live_route_scope():
        assert observation.primary_departed_on_content_refusal(usage, owner) is False

    # R15-P1c: If inherited pin A was refused and Main moved to D BEFORE fallback adoption, adoption uses the
    # failed request's recorded binding (A) and never attaches content-refusal suppression to D.
    usage_moved = {"llm_call_refs": [
        {"round_id": "exec:round:1", "model": CODEX, "use_local": False, "requested_profile": "account-a",
         "failure_code": "content_filter"},
    ], "execution_id": "exec"}
    with route_choice.live_route_scope():
        observation.update_primary_departure_cause(
            usage_moved, owner, model=CODEX, use_local=False, role="fallback:0",
            entry_model=CODEX, entry_use_local=False, entry_role=ROLE,
            entry_failure={"model": CODEX, "use_local": False, "requested_profile": "account-a",
                           "failure_code": "content_filter"},
            round_idx=1, answered=True, waiter=None,
        )
        assert "_primary_departure_cause" not in usage_moved
        assert observation.primary_departed_on_content_refusal(usage_moved, owner) is False

    # R16-P1c: Same-round skipped denial carrying only failure_code + refusal_id (no model/profile fields) resolves
    # through recorded_denial() so Main and inherited supervisor never attach suppression to the new pin D.
    for role_under_test, target_owner in (
        (ROLE, owner),
        ("main", SimpleNamespace(task_metadata={}, primary_route={"model": CODEX, "use_local": False, "role": "main"})),
    ):
        usage_skip = {
            "execution_id": "exec-skip",
            "llm_call_refs": [
                {"round": 1, "round_id": "exec-skip:round:1", "llm_call_id": "call-ref-a",
                 "model": CODEX, "use_local": False, "requested_profile": "account-a",
                 "failure_code": "content_filter"},
            ],
            loop_routes.UNSENT_DECLINE_KEY: {"failure_code": "content_filter", "refusal_id": "call-ref-a"},
        }
        skipped = loop_routes.skipped_denial(usage_skip, {})
        assert skipped == {"failure_code": "content_filter", "refusal_id": "call-ref-a"}
        with route_choice.live_route_scope():
            observation.update_primary_departure_cause(
                usage_skip, target_owner, model=CODEX, use_local=False, role="fallback:0",
                entry_model=CODEX, entry_use_local=False, entry_role=role_under_test,
                entry_failure=skipped, round_idx=1, answered=True, waiter=None,
            )
            assert "_primary_departure_cause" not in usage_skip
            assert observation.primary_departed_on_content_refusal(usage_skip, target_owner) is False
