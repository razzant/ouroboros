"""Main Ultrafast and its path through call receipts, review admission and inherited helper tiers."""
from __future__ import annotations

import copy
import json
import time
from types import SimpleNamespace
from typing import get_args, get_type_hints

import pytest

from ouroboros import route_choice
from ouroboros.model_slots import (
    CALL_TIERS,
    PROCESSING_PREFERENCES,
    normalize_call_tier,
    normalize_model_role_options,
    normalize_processing_preference,
    resolve_processing_preference,
    task_processing_preference,
)
from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as ROLES
from ouroboros.model_slots import PROCESSING_PREFERENCE_KEY as GLOBAL
from tests._safety_fixtures import settings_install as settings_install
from tests._task_settings_helpers import save_role_choices
from tests.test_llm_claudexor import MODEL, ledger, result, setup  # noqa: F401 -- the Claudexor engine double
from tests.test_processing_claudexor import receipt, refusal
from tests.test_processing_payment_source import HOME, SAME_KEY, WORK_KEY, sent_tier  # noqa: F401 -- native API send
from tests.test_processing_transport import transport  # noqa: F401 -- the API provider double
from tests.test_usage_accounting import data_root  # noqa: F401 -- a usage ledger root


def _literal(annotation) -> set:
    """The string values of a (NotRequired-wrapped) Literal annotation."""
    while get_args(annotation) and not all(isinstance(value, str) for value in get_args(annotation)):
        annotation = get_args(annotation)[0]
    return set(get_args(annotation))


# --- The vocabulary ------------------------------------------------------------------------------------------------


def test_ultrafast_is_a_call_tier_and_can_be_saved_only_for_main():
    assert PROCESSING_PREFERENCES == ("standard", "fast", "economy")
    assert CALL_TIERS == ("standard", "fast", "economy", "ultrafast")
    assert normalize_call_tier(" Ultrafast ") == "ultrafast" and normalize_call_tier(None) == normalize_call_tier("") == ""
    for bad in ("turbo", "auto", 1, {}, ["fast"]):
        with pytest.raises(ValueError):
            normalize_call_tier(bad)
    with pytest.raises(ValueError):
        normalize_processing_preference("ultrafast")
    for options in ({"light": "ultrafast"}, {"safety": "ultrafast"}, {"fallback": ["", "ultrafast"]}):
        with pytest.raises(ValueError):
            normalize_model_role_options(ROLES, options)
    assert resolve_processing_preference(override="ultrafast") == "ultrafast"
    settings = {ROLES: '{"main":"ultrafast"}', GLOBAL: "economy"}
    assert resolve_processing_preference("main", settings=settings) == "ultrafast"
    assert resolve_processing_preference("main", override="", settings=settings) == ""
    assert resolve_processing_preference("light", settings=settings) == "economy"
    with pytest.raises(ValueError):
        resolve_processing_preference(settings={GLOBAL: "ultrafast"})


def test_an_agents_row_keeps_the_settings_vocabulary():
    from ouroboros.configured_subagents import normalize_configured_subagents
    from tests.test_processing_preferences import actor_settings

    with pytest.raises(ValueError):
        normalize_configured_subagents(actor_settings("ultrafast")["OUROBOROS_SUBAGENTS"])


def test_the_tier_contracts_name_ultrafast_where_a_room_a_work_or_a_call_holds_it():
    from ouroboros.gateway.client_contracts import OwnerChatProcessingRequest, OwnerChatProcessingResponse
    from ouroboros.gateway.contracts import ProjectEntry
    from ouroboros.gateway.work_contracts import ProcessingTier, ProcessingTiers, TaskModelRequest, WorkProcessing

    calls, settings = {"", *CALL_TIERS}, {"", *PROCESSING_PREFERENCES}
    assert _literal(ProcessingTier) == calls
    for cls, field in ((OwnerChatProcessingRequest, "processing"), (OwnerChatProcessingResponse, "processing_choice"),
                       (OwnerChatProcessingResponse, "previous_processing_choice"), (ProjectEntry, "processing_choice"),
                       (TaskModelRequest, "processing"), (WorkProcessing, "choice")):
        assert _literal(get_type_hints(cls, include_extras=True)[field]) == calls, (cls.__name__, field)
    # Main the role's own tier and the default are the state's (``processing_tiers``): the chat writer answers
    # for its room alone, the Main chat included.
    tiers = get_type_hints(ProcessingTiers)
    assert _literal(tiers["main"]) == calls and _literal(tiers["default"]) == settings
    assert set(get_type_hints(OwnerChatProcessingResponse)) == {
        "ok", "project_id", "processing_choice", "previous_processing_choice", "processing_target", "processing_withheld"}


def test_a_carrier_on_ultrafast_answers_for_the_roots_own_calls_and_says_so():
    from ouroboros.lead_fact import processing_fact
    from ouroboros.owner_model import PROCESSING_WORDS

    route = (MODEL, False, "")
    for source in ("room", "owner"):
        carrier = route_choice.processing_carrier(source, "ultrafast", [MODEL, False])
        assert route_choice.processing_snapshot(carrier) == carrier
        assert route_choice.logical_processing(carrier)["tier"] == "ultrafast"
        metadata = {"processing": carrier}
        assert route_choice.task_processing(metadata, route) == "ultrafast"
        assert task_processing_preference({"metadata": metadata}, route=route) == "ultrafast"
        assert task_processing_preference({"metadata": metadata}, model_role="fallback:0", route=route) == "ultrafast"
        assert processing_fact(metadata, route=route) == {"choice": "ultrafast", "source": source}
        assert route_choice.task_processing({**metadata, "delegation_role": "subagent"}, route) == ""
    assert PROCESSING_WORDS["ultrafast"] == "Ultrafast"


# --- One call through a surface without a native Ultrafast carrier --------------------------------------------------


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_an_api_call_on_ultrafast_sends_no_invented_native_field(transport, monkeypatch, provider):  # noqa: F811
    from tests._usage_store_testing import ledger_rows

    root, client, sent = transport
    monkeypatch.setenv("OPENAI_API_SURFACE", "chat_completions")
    message, usage = client.chat(messages=[{"role": "user", "content": "unchanged input"}],
                                 model=f"{provider}::test-model", model_role="light", processing_preference="ultrafast",
                                 max_tokens=12)
    assert message["content"] == "ok" and len(sent) == 1
    candidate = sent[0]["payload"] if provider == "anthropic" else sent[0]
    assert "service_tier" not in candidate and "speed" not in candidate and "processing_preference" not in candidate
    if provider == "anthropic":
        assert "fast-mode" not in sent[0]["headers"].get("anthropic-beta", "")
    assert usage["processing"]["requested"] == "ultrafast"
    assert usage["processing"]["submitted"] is None and usage["processing"]["submittedNative"] is None
    assert usage["processing"]["reason"] == "processing_not_submitted"
    assert usage["processing"]["observed"] == "unknown"
    rows = ledger_rows(root)
    assert all(row["processing_preference"] == "ultrafast" for row in rows)
    assert all(not row.get("submitted_processing_mode") for row in rows)
    assert rows[-1]["processing"] == usage["processing"]


@pytest.mark.parametrize("provider", ["openai", "openrouter", "anthropic", "claudexor", "openai-compatible"])
def test_ultrafast_needs_a_known_adapter_endpoint_and_surface(provider):
    from ouroboros.llm_attempt import apply_processing_preference

    target, payload = {"provider": provider, "processing_preference": "ultrafast"}, {"model": "m"}
    apply_processing_preference(target, payload)
    assert payload == {"model": "m"} and "processing_native_origin" not in target
    # An explicit native choice still wins, as for every tier.
    target, payload = {"provider": "openai", "processing_preference": "ultrafast"}, {"service_tier": "flex"}
    apply_processing_preference(target, payload)
    assert payload == {"service_tier": "flex"} and target["processing_native_origin"] == "native_override"


def test_the_receipt_of_an_unsubmitted_ultrafast_says_so():
    from ouroboros._usage_response import processing_receipt

    assert processing_receipt("openai", {}, requested="ultrafast") == {
        "requested": "ultrafast", "submitted": None, "submittedNative": None, "observed": "unknown",
        "observedNative": [], "reason": "processing_not_submitted", "source": "host_request"}
    assert processing_receipt("anthropic", {"speed": "standard"}, requested="ultrafast")["observed"] == "standard"


_FILTERS = {"require_parameters": True, "allow_fallbacks": False}  # the adapter's own pins: they drop endpoints


@pytest.mark.parametrize(("routing", "preference", "native", "pinned"), [
    (None, "fast", "priority", False),
    (_FILTERS, "fast", "priority", False),
    (None, "economy", "flex", False),
    (_FILTERS, "economy", "flex", True),  # dropping every Flex endpoint may route the call normally
    ({"allow_fallbacks": False, "only": ["vendor-a"]}, "fast", "priority", True),  # the router re-ask rung
    ({"order": ["vendor-b"]}, "fast", "priority", True),
    ("unreadable", "fast", "priority", True),
])
def test_a_reservation_prices_the_routing_its_sealed_candidate_carries(monkeypatch, routing, preference, native,
                                                                       pinned):
    """The tier pool's routing fact is read off the exact candidate, so a connection whose routing changes before
    reserve, or a rung that adds its own provider selection, is priced as sent; the settings are not reread."""
    from ouroboros import llm_route_options, llm_routing
    from ouroboros import usage_accounting as ua
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import _attempt_request, apply_processing_preference

    slug = "vendor/synthetic-routing"
    payload = {"model": slug, "messages": [{"role": "user", "content": "input"}],
               **({"extra_body": {"provider": copy.deepcopy(routing)}} if routing is not None else {})}
    target = {**LLMClient().resolve_remote_target(slug), "processing_preference": preference}
    apply_processing_preference(target, payload)
    request = _attempt_request(target, payload)
    assert request.submitted_processing_mode == native and request.provider_routing_pinned is pinned
    for module in (llm_route_options, llm_routing):
        monkeypatch.setattr(module, "_resolve_or_provider", lambda *_a: pytest.fail("settings reread at reserve"))
    seen = []
    monkeypatch.setattr(ua, "estimate_cost_optional", lambda model, *a, **kw: seen.append(
        (kw["processing_mode"], kw["routing_pinned"])) or 1.0)
    assert ua._reservation_cost(request) == 1.0 and seen == [(native, pinned)]


@pytest.mark.parametrize(("add_on", "unknown"), [
    ({"tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]}, False),
    ({"tools": [{"type": "openrouter:web_search", "parameters": {"max_total_results": 10}}]}, True),
    ({"extra_body": {"plugins": [{"id": "web"}]}}, True),
    ({"web_search_options": {"search_context_size": "low"}}, True),
    ({"model": "vendor/synthetic-routing:online"}, True),
], ids=["function_tool", "server_tool", "plugin", "web_search_options", "online_shortcut"])
def test_an_add_on_charge_leaves_the_reservation_unknown_never_a_token_bound(monkeypatch, add_on, unknown):
    """A server tool or plugin is billed per use beside the tokens, so no token tariff bounds that call: its
    reservation is unknown whatever tier it carries, while an ordinary function tool keeps its tier pool."""
    from ouroboros import usage_accounting as ua
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import _attempt_request, apply_processing_preference

    slug = "vendor/synthetic-routing"
    payload = {"model": slug, "messages": [{"role": "user", "content": "input"}], **copy.deepcopy(add_on)}
    target = {**LLMClient().resolve_remote_target(slug), "processing_preference": "fast"}
    apply_processing_preference(target, payload)
    request = _attempt_request(target, payload)
    assert request.submitted_processing_mode == "priority" and request.force_unknown_reservation is unknown
    monkeypatch.setattr(ua, "estimate_cost_optional", lambda *a, **kw: 1.0)
    assert ua._reservation_cost(request) == (None if unknown else 1.0)


def test_a_review_preflight_projects_its_seats_routing_and_locality(monkeypatch):
    """Before any candidate exists the projection carries what the adapter will add from the seat's resolved connection
    (its provider routing), and a local seat is the local lane's own request, never its remote model's tariff."""
    from ouroboros import usage_accounting as ua
    from ouroboros.llm import LLMClient
    from ouroboros.usage_admission import projected_pricing_request

    monkeypatch.delenv("OUROBOROS_OR_PROVIDER", raising=False)
    slug = "vendor/synthetic-routing"
    base = LLMClient().resolve_remote_target(slug)
    for routing, pinned in ((None, False), ("repro", False), ({"only": ["vendor-a"]}, True)):
        request = projected_pricing_request(slug, "fast", lambda _model, value=routing: {**base, "provider_routing": value},
                                            review=True, use_local=False)
        assert (request.submitted_processing_mode, request.provider_routing_pinned) == ("priority", pinned)
    local = projected_pricing_request(slug, "fast", lambda _model: pytest.fail("a local seat resolves no remote route"),
                                      review=True, use_local=True)
    assert (local.provider, local.model, local.force_unknown_reservation) == ("local", "local-model", False)
    assert ua._reservation_cost(local) == 0.0
    online = projected_pricing_request(slug + ":online", "fast", LLMClient().resolve_remote_target, review=True,
                                       use_local=False)
    assert online.force_unknown_reservation and ua._reservation_cost(online) is None


@pytest.mark.parametrize(("slug", "sealed", "routing", "wire_usd", "preflight_usd"), [
    ("anthropic/fixture", False, {"require_parameters": True}, 0.009, 0.009),
    ("vendor/fixture", True, {"allow_fallbacks": False}, 0.009, 0.009),
    ("vendor/fixture", False, {}, 0.001, 0.009),
    ("google/gemini-fixture", True, {}, 0.001, 0.001),
])
def test_flex_preflight_bounds_the_chat_adapters_actual_provider_pool(
        monkeypatch, slug, sealed, routing, wire_usd, preflight_usd):
    from ouroboros import pricing, usage_accounting as ua
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import _attempt_request

    monkeypatch.setenv("OUROBOROS_OR_PROVIDER", "")
    key = ("openrouter", slug)
    tariffs = {tier: pricing.PricingSchedule((0, 0, 0, rate), cache_write_1h=0, source={"processing": tier})
               for tier, rate in [("economy", 1), ("standard", 9)]}
    monkeypatch.setattr(pricing, "_cached_pricing", {key: tariffs})
    monkeypatch.setattr(pricing, "_pricing_fetched_at", {key: time.time()})
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *args: pytest.fail(f"unexpected fetch {args}"))
    client = LLMClient()
    target = {**client.resolve_remote_target(slug), "processing_preference": "economy"}
    messages = [{"role": "user", "content": "input"}]
    if sealed:
        messages.append({"role": "assistant", "content": "output",
                         "reasoning_details": [{"type": "reasoning.encrypted", "data": "fixture"}]})
    payload = client._build_remote_kwargs(target, messages, "medium", 1000, "auto", None, None,
                                          skip_capability_fetch=True)
    assert payload["extra_body"].get("provider", {}) == routing and payload["service_tier"] == "flex"
    physical = _attempt_request(target, payload)
    assert ua._reservation_cost(physical) == pytest.approx(wire_usd)
    wave = ua.review_wave_admission(root_task_id="review", models=[slug], use_local=False,
                                   prompt_chars=physical.prompt_tokens_estimate * 4, max_completion_tokens=1000,
                                   processing_preferences="economy", remaining_usd_override=1)
    assert wave["slot_bounds"] == [preflight_usd] and wave["unpriced_slots"] == 0


def test_review_prices_ultrafast_on_openai_chat_as_the_request_it_sends(data_root, monkeypatch):  # noqa: F811
    """OpenAI Chat cannot carry Ultrafast: its sender omits the field and sends the ordinary request (receipt
    ``processing_not_submitted``), so a review seat is priced as that request, as the update door prices it (#5202);
    a word the send refuses is never priced as another tier."""
    from ouroboros import usage_accounting as ua
    from ouroboros.llm_routing import apply_processing_preference, resolve_target

    monkeypatch.setenv("OPENAI_API_SURFACE", "chat_completions")
    target = {**resolve_target("openai::same"), "processing_preference": "ultrafast"}
    payload = {"model": target["resolved_model"]}
    apply_processing_preference(target, payload)
    assert "service_tier" not in payload  # the request the chat sender sends is the ordinary one
    priced, real = [], ua._reservation_cost

    def reservation(request):
        priced.append((request.processing_preference, request.submitted_processing_mode,
                       request.force_unknown_reservation))
        return real(request)
    monkeypatch.setattr(ua, "_reservation_cost", reservation)
    monkeypatch.setattr(ua, "estimate_cost_optional", lambda *a, **kw: 0.25)
    result = ua.review_wave_admission(data_root, root_task_id="review", models=["openai::same"] * 6,
                                      prompt_chars=400, remaining_usd_override=10,
                                      processing_preferences=["standard", "ultrafast", " Ultrafast ", "", "fast",
                                                              "priority"])
    assert priced == [("standard", "default", False), ("ultrafast", "", False), (" Ultrafast ", "", False),
                      ("", "", False), ("fast", "priority", False), ("priority", "", True)]
    bounds = result["slot_bounds"]
    assert bounds[5] is None
    assert all(isinstance(bound, float) and bound > 0 for bound in bounds[:5])
    assert result["unpriced_slots"] == 1
    assert result["estimated_wave_usd"] == round(sum(bounds[:5]), 6)


# --- Claudexor: submitted where advertised; the proved advisory refusal retries Standard once -----------------------


def _advertise(monkeypatch, *preferences):
    from ouroboros import llm_claudexor as cx

    monkeypatch.setattr(cx, "model_sources", lambda **kwargs: {
        "sources": [{"id": "codex", "processingPreferences": list(preferences)}]})


def test_a_source_that_advertises_ultrafast_receives_it(setup, monkeypatch):  # noqa: F811
    root, gateway, client = setup
    _advertise(monkeypatch, "standard", "fast", "economy", "ultrafast")
    observed = receipt("ultrafast", "ultrafast", "ultrafast")
    gateway.results = [{**result(), "processing": observed}]
    _message, usage = client.chat([{"role": "user", "content": "input"}], MODEL, processing_preference="ultrafast")
    assert gateway.uploads[0][0]["options"]["processingPreference"] == "ultrafast"
    assert usage["processing"] == observed and ledger(root)[-1]["processing"] == observed


def test_a_source_that_does_not_advertise_ultrafast_never_receives_it(setup, monkeypatch):  # noqa: F811
    root, gateway, client = setup
    _advertise(monkeypatch, "standard", "fast", "economy")
    _message, usage = client.chat([{"role": "user", "content": "input"}], MODEL, processing_preference="ultrafast")
    assert "processingPreference" not in gateway.uploads[0][0]["options"]
    assert usage["processing"]["requested"] == "ultrafast" and usage["processing"]["submitted"] is None
    assert ledger(root)[-1]["processing"] == usage["processing"]


def test_a_proved_pre_generation_ultrafast_refusal_retries_standard_once(setup, monkeypatch):  # noqa: F811
    root, gateway, client = setup
    _advertise(monkeypatch, "standard", "fast", "economy", "ultrafast")
    gateway.results = [refusal("ultrafast", "unsupported"), {**result(), "processing": receipt()}]
    gateway.dispatch = ["response_received", "response_received"]
    _message, usage = client.chat(messages=[{"role": "user", "content": "input"}], model=MODEL,
                                  processing_preference="ultrafast")
    first, second = [row[0] for row in gateway.uploads]
    assert first["options"]["processingPreference"] == "ultrafast"
    assert {**first, "options": {**first["options"], "processingPreference": "standard"}} == second
    finals = ledger(root)
    assert [row["state"] for row in finals] == ["settled", "settled"]
    assert all(row["processing_preference"] == "ultrafast" for row in finals)
    # The call asked Ultrafast and was sent and served Standard: its receipt says so (owner 13.11: continue on
    # Standard, the choice and the outcome visible); the physical attempt keeps the engine's own receipt.
    assert usage["processing"] == {**receipt(), "requested": "ultrafast", "reason": "submitted_mode_differs"}
    assert finals[-1]["processing"] == receipt()


def test_an_ultrafast_refusal_without_proof_is_not_retried(setup, monkeypatch):  # noqa: F811
    from ouroboros import llm_claudexor as cx

    _root, gateway, client = setup
    _advertise(monkeypatch, "standard", "fast", "economy", "ultrafast")
    response = refusal("ultrafast", "unsupported")
    response["problem"]["context"]["generationStarted"] = True
    gateway.results = [response]
    with pytest.raises(cx.ClaudexorModelError):
        client.chat([], MODEL, processing_preference="ultrafast")
    assert len(gateway.accepted_operations) == 1


# --- A fallback row serves the work's own tier ---------------------------------------------------------------------


NATIVE = {"standard": "default", "fast": "priority", "economy": "flex"}


@pytest.mark.parametrize("row_tier", ["economy", "fast"])
@pytest.mark.parametrize("carrier,override", [
    (route_choice.processing_carrier("owner", "economy"), "economy"),
    (route_choice.processing_carrier("owner", "standard"), "standard"),
    (route_choice.processing_carrier("owner", "fast", [MODEL, False]), "fast"),
    (route_choice.processing_carrier("room", "economy"), "economy"),
    ({"source": "default"}, None),
    (None, None),  # admitted before tiers
])
def test_a_round_on_a_fallback_row_sends_the_works_own_tier_over_the_rows(
        settings_install, setup, monkeypatch, row_tier, carrier, override):  # noqa: F811
    root, _, _ = setup
    _advertise(monkeypatch, "standard", "fast", "economy")
    monkeypatch.setenv(GLOBAL, "")
    settings = {"OUROBOROS_MODEL_FALLBACKS": MODEL, ROLES: json.dumps({"main": "standard", "fallback": [row_tier]})}
    if row_tier == "fast":
        settings_install.write_text(json.dumps(settings), encoding="utf-8")
        save_role_choices({"fallback:0": (MODEL, False)})
    else:
        for key, value in settings.items():
            monkeypatch.setenv(key, value)
    work = {"lead": {"source": "main"}, **({"processing": carrier} if carrier else {})}
    expected = override or row_tier
    observed = receipt(expected, NATIVE[expected], expected)
    sent = _round_sent(setup, work, role="fallback:0", processing=observed)
    [attempt] = ledger(root)
    assert sent["tier"] == expected == attempt["processing_preference"]
    assert attempt["processing"] == observed


# --- A tier confirmed for one model and profile reaches the engine on that destination alone ------------------------


def _round_sent(setup, metadata, *, role="main", model=MODEL, answered=None, usage=None, processing=None) -> dict:  # noqa: F811
    """One round of a work carrying ``metadata``, through the loop's own dispatch to the engine double: what the
    engine was sent (the model, the account the send names and the tier). ``role``: the role serving the round;
    ``answered``: the route the engine names in its answer; ``usage``: what the work's earlier calls left."""
    from ouroboros.loop_model_call import _RoundModelCallContext, _call_round_model
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolRegistry

    root, gateway, client = setup
    write_task_result(root, "task-one", "running", root_task_id="task-one", _attempt=1)
    served = result(route=answered)
    if processing is not None:
        served["processing"] = processing
    before = len(gateway.uploads)
    gateway.results, gateway.dispatch = [*gateway.results[:before], served], [*gateway.dispatch[:before], "response_received"]
    tools = ToolRegistry(repo_dir=root.parent, drive_root=root)
    tools._ctx.task_metadata = metadata
    tools._ctx.active_model = model
    # The role's row serves this round, on the route the engine names: nothing is rebound after the answer.
    tools._ctx.context_fit_plan = SimpleNamespace(model_role=role, model_route=copy.deepcopy(served["route"]))
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    message, _cost, _mode = _call_round_model(_RoundModelCallContext(
        llm=client, messages=[{"role": "system", "content": "Own SYSTEM"}, {"role": "user", "content": "go on"}],
        tools=tools, context_fit_plan=None, active_model=model, tool_schemas=[], active_effort="high", max_retries=1,
        drive_logs=logs, task_id="task-one", round_idx=before + 1, event_queue=None, accumulated_usage=dict(usage or {}),
        task_type="task", active_use_local=False, active_context_mode="max", drive_root=root, attempt_cap=1))
    assert message["content"] == "Ответ 🐍"
    assert len(gateway.uploads) == before + 1
    payload = gateway.uploads[-1][0]
    return {"model": payload["model"], "account": payload["account"], "tier": payload["options"].get("processingPreference")}


@pytest.mark.parametrize("role,initial,final,expected", [
    ("main", "account-a", "account-b", None),
    ("main", "account-a", "", None),
    ("main", "", "account-b", None),
    ("main", "", "", "ultrafast"),
    ("fallback:0", "account-a", "account-b", "economy"),
])
def test_a_new_pin_cannot_take_the_prepared_main_ultrafast(
        setup, monkeypatch, role, initial, final, expected):  # noqa: F811
    """Change Settings after the round prepared its options, before the client binds the actual request."""
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, moved_send_processing_options, processing_on_target
    from tests.test_llm_claudexor import ROUTE

    root, _gateway, client = setup
    _advertise(monkeypatch, "standard", "economy", "ultrafast")
    monkeypatch.setenv(GLOBAL, "")
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", MODEL)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": initial, "fallback": [initial]}))
    monkeypatch.setenv(ROLES, '{"main":"ultrafast"}')
    chat, work, prepared = client.chat, {"processing": {"source": "default"}}, []

    def after_preparation(**kwargs):
        prepared.append(kwargs["processing_preference"])
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": final, "fallback": [final]}))
        # Even a new confirmation for Main cannot move the old one. A fallback has its own tier.
        monkeypatch.setenv(ROLES, '{"main":"ultrafast","fallback":["economy"]}')
        return chat(**kwargs)

    monkeypatch.setattr(client, "chat", after_preparation)
    sent = _round_sent(setup, work, role=role,
                       answered={**ROUTE, "credentialProfileId": final or "account-a"})
    assert prepared == ["ultrafast"]
    assert sent["account"]["mode"] == ("pin" if final else "auto")
    assert sent["account"].get("profileId", "") == final
    assert sent["tier"] == expected
    assert ledger(root)[-1].get("processing_preference", "") == (expected or "")
    rebuilt = moved_send_processing_options(work, prepared[0], MODEL, False, role,
                                            previous=(MODEL, False), account=final)
    assert rebuilt["processing_preference"] == (expected or "")
    assert not processing_on_target({"provider": "openai"}, prepared[0], None)


def test_work_admitted_on_the_main_chats_ultrafast_sends_it_to_that_model_and_profile_alone_from_its_first_round(setup, monkeypatch):  # noqa: F811
    """What the engine double receives round by round. A work was admitted on the Main chat's Ultrafast for Main's
    model on the profile ``account-a`` and carries that destination by name. Every send pinned to that model and
    profile asks Ultrafast, the first one included and the ones after another account signed in to the profile; a
    send to another profile, another model or a fallback row asks what it would without that choice."""
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    from tests.test_llm_claudexor import ROUTE

    _advertise(monkeypatch, "standard", "fast", "economy", "ultrafast")
    monkeypatch.setenv(GLOBAL, "")
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", MODEL)
    monkeypatch.setenv(ROLES, json.dumps({"main": "standard", "fallback": ["economy"]}))

    def pin(profile):  # Main's pinned profile, as Settings holds it now
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": profile, "fallback": ["account-f"]}))

    pin("account-a")
    work = {"lead": {"source": "main"}, "processing": {"source": "room", "tier": "ultrafast", "route": [MODEL, False, "account-a"]}}
    on_profile = {"model": "exact-model", "account": {"mode": "pin", "profileId": "account-a"}, "tier": "ultrafast"}
    # The first round: the work holds no receipt, no account record and no reading of who is signed in.
    assert _round_sent(setup, work) == on_profile
    # A new sign-in to the same profile: the engine's answers now name another account behind it. The profile's
    # name is what was confirmed, so the later rounds ask the same.
    relogged = {**ROUTE, "accountFingerprint": "fingerprint-after-a-new-sign-in"}
    assert _round_sent(setup, work, answered=relogged, usage={"_model_route": relogged}) == on_profile
    # Main's pin moves to another profile under the running work: that profile pays Main's own tier.
    pin("account-b")
    other = {**ROUTE, "credentialProfileId": "account-b", "accountFingerprint": "fingerprint-b"}
    assert _round_sent(setup, work, answered=other) == {
        "model": "exact-model", "account": {"mode": "pin", "profileId": "account-b"}, "tier": "standard"}
    pin("account-a")
    assert _round_sent(setup, work) == on_profile  # back on the profile it was confirmed for, by the same name
    # A fallback row and another model given to the work are other destinations.
    row = {**ROUTE, "credentialProfileId": "account-f", "accountFingerprint": "fingerprint-f"}
    assert _round_sent(setup, work, role="fallback:0", answered=row) == {
        "model": "exact-model", "account": {"mode": "pin", "profileId": "account-f"}, "tier": "economy"}
    another = "claudexor::codex=another-model"
    assert _round_sent(setup, work, model=another, answered={**ROUTE, "model": "another-model"}) == {
        "model": "another-model", "account": {"mode": "pin", "profileId": "account-a"}, "tier": "standard"}
    # No settings document exists on this stand, so no choice of the Main chat stands at all, as after any later
    # choice there: the profile's work carried its own answer through every round above.


def test_work_admitted_on_auto_keeps_the_main_chats_ultrafast_for_the_pool_whatever_the_chat_chooses_later(setup, monkeypatch):  # noqa: F811
    """Auto is its source's pool: the send names no account, and no profile was confirmed for it. Work carries its
    answer from admission (``route_choice.task_processing``): it asks Ultrafast on the pool for as long as it runs,
    whatever tier the Main chat takes afterwards (a later chip change never reprices started work). The tier is
    the pool's alone: a send that Main's pin binds to a named profile is another destination and asks the default."""
    from ouroboros import config
    from ouroboros.composer_cognition import chat_consent_word
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY

    root, _gateway, _client = setup
    _advertise(monkeypatch, "standard", "fast", "economy", "ultrafast")
    root.mkdir(parents=True, exist_ok=True)
    document = root / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", document)

    def chat(tier, accounts="{}"):  # the settings document as it stands: Main on Auto, the Main chat's own model and tier
        document.write_text(json.dumps({"OUROBOROS_MODEL": MODEL, MODEL_ACCOUNTS_KEY: accounts, ROLES: "{}", GLOBAL: "economy",
                                        "OUROBOROS_MAIN_CHAT_MODEL": MODEL, "OUROBOROS_MAIN_CHAT_PROCESSING": tier}), encoding="utf-8")

    chat("ultrafast@" + chat_consent_word([MODEL, False, ""]))
    auto = {"lead": {"source": "room", "model": MODEL, "use_local": False},
            "processing": {"source": "room", "tier": "ultrafast", "route": [MODEL, False, ""]}}
    pool = {"model": "exact-model", "account": {"mode": "auto"}}  # no account is named, and none is assumed
    assert _round_sent(setup, auto, role="lead") == {**pool, "tier": "ultrafast"}
    chat("fast")  # another tier chosen in the chat afterwards: the started work keeps what it was admitted on
    assert _round_sent(setup, auto, role="lead") == {**pool, "tier": "ultrafast"}
    chat("ultrafast@" + chat_consent_word([MODEL, False, "account-a"]))  # a choice for a profile changes nothing either
    assert _round_sent(setup, auto, role="lead") == {**pool, "tier": "ultrafast"}
    # The other direction: a send bound to a named profile is not the pool the tier was confirmed for.
    chat("fast", json.dumps({"main": "account-a"}))
    pinned = _round_sent(setup, auto, role="main")
    assert pinned["account"] == {"mode": "pin", "profileId": "account-a"} and pinned["tier"] == "economy"


# --- A helper's tier ------------------------------------------------------------------------------------------------


def _rows(*rows) -> dict:
    return {"OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": list(rows)}), GLOBAL: "economy"}


def _session(row_id="session-builder", processing=None):
    from tests.test_available_subagents_runtime import _session_row

    row = _session_row(row_id)
    if processing is not None:
        row["processing_preference"] = processing
    return row


def _runs_on(snapshot) -> str:
    """What a helper's run asks for (the one seam both doors use): the work's tier a row without one took."""
    from ouroboros.subagent_runtime import run_processing

    return run_processing(snapshot)


WORK_MODEL = "claudexor::codex=gpt-5.6-sol"  # paid to the subscription the rows below run on
ELSEWHERE = "openai/gpt-5.6-sol"  # and a connection paid by the call


def _chosen(tier, source="owner", model=WORK_MODEL, *, recipient=None) -> dict:
    """A work with a tier of its own, chosen on ``model``."""
    if not tier:
        return {"processing": {"source": "default"}}
    chosen = [model, False] if tier in ("fast", "ultrafast") else None
    connection = "api:openrouter#" + "a" * 32 if chosen and model == ELSEWHERE else None
    return {"processing": route_choice.processing_carrier(source, tier, chosen, connection=connection, recipient=recipient)}


def _starts(work, settings, row_id="session-builder") -> dict:
    """The snapshot a helper of ``work`` starts with, as both doors take it once the row is placed."""
    from ouroboros.subagent_runtime import select_subagent_snapshot
    from ouroboros.supervisor_route import with_work_tier

    return with_work_tier(work, select_subagent_snapshot(settings, subagent_id=row_id)[0], settings)


@pytest.mark.parametrize("work,own,expected", [
    ("fast", None, "fast"),  # a row without a tier of its own takes the work's
    ("ultrafast", None, "ultrafast"),
    ("fast", "standard", "standard"),  # a row with its own keeps it
    (None, None, "economy"),  # nothing known of the work's tier: the inherited default stands
    ("", None, ""),  # a work resolved to no tier hands none
    ("", "standard", "standard"),
])
def test_a_helper_without_a_tier_of_its_own_takes_the_works(monkeypatch, work, own, expected):
    from ouroboros import supervisor_route
    from ouroboros.subagent_history import execution_identity
    from ouroboros.subagent_runtime import select_subagent_snapshot, validate_subagent_snapshot

    monkeypatch.setattr(supervisor_route, "work_tier", lambda *_args: work)
    snapshot = _starts(SimpleNamespace(), _rows(_session(processing=own)))
    assert _runs_on(snapshot) == expected
    # The row's identity (its history and statistics) stays the row's own; the work's tier rides beside it.
    row_only, _ = select_subagent_snapshot(_rows(_session(processing=own)), subagent_id="session-builder")
    assert execution_identity(snapshot) == execution_identity(row_only)
    # A started helper's snapshot is frozen: a later reading keeps what it captured, Ultrafast included.
    assert _runs_on(validate_subagent_snapshot(copy.deepcopy(snapshot))) == expected
    child = {"task_metadata": {"configured_subagent": snapshot, "delegation_role": "subagent", **_chosen("standard")}}
    assert task_processing_preference(child, model_role="subagent:session-builder") == expected


@pytest.mark.parametrize("terminal", ["settled", "start_failed"])
def test_a_session_run_on_its_works_tier_is_filed_under_its_rows_own(tmp_path, terminal):
    """The run asks the work's tier; its receipt and measurements stay the row's (``row_processing``, as ``row_effort``
    keeps the row's pin): the row's own read finds the run, and its receipt never reads as "Earlier settings"."""
    from ouroboros import delegate_custody as custody
    from ouroboros import maintenance
    from ouroboros import subagent_metrics as metrics
    from ouroboros.subagent_history import (
        execution_identity,
        record_session_execution,
        session_request_facts,
        subagent_last_delegation,
    )
    from ouroboros.task_results import write_task_result
    from tests.test_supervisor_route import parent

    snapshot = _starts(parent(task_metadata=_chosen("fast")), _rows(_session()))
    assert (_runs_on(snapshot), snapshot["processing_preference"]) == ("fast", "economy")
    identity = execution_identity(snapshot)
    route_id, model = identity["target_id"].split("=", 1)
    row = {"row_effort": snapshot["effort"], "row_processing": snapshot["processing_preference"]}
    if terminal == "settled":
        write_task_result(tmp_path, "root", "completed")
        record_session_execution(tmp_path, custody.RunCustody(
            task_id="root", run_id="run", route_id=route_id, model=model, selected_subagent_id="session-builder",
            profile_id=identity["credential_profile_id"], access=identity["access"], effort="high",
            processing_preference="fast", mode="execution", started_ts="2026-11-14T00:00:00Z", **row),
            {"summary": {"state": "succeeded", "answer_received": True, "startedAt": "2026-11-14T00:00:00Z",
                         "finishedAt": "2026-11-14T00:00:05Z", "durationSec": 5}}, {"model": model})
        maintenance.run_job(tmp_path, "subagent_metrics")
        assert metrics.read(tmp_path, "session-builder", row_identity=identity)["rows"], "the row's own read finds it"
        assert metrics.fact_line({"configured_subagent": snapshot}, drive_root=tmp_path)
    else:
        facts = session_request_facts({"model": model, "credentialProfileId": identity["credential_profile_id"],
                                       "effort": "high", "access": identity["access"]},
                                      selected_subagent_id="session-builder", task_id="root", route=route_id,
                                      processing={"requested": "fast"}, **row)
        assert facts["processing_preference"] == "fast", "the run's request stays a fact of the failure"
        assert custody.emit(tmp_path, custody.START_FAILED, {**facts, "invocation_id": "attempt", "definite": True,
                                                             "reason": "start_refused"})
    recorded = subagent_last_delegation(tmp_path)["identity"]
    assert {key: recorded.get(key) for key in identity} == identity


def _probe_start(tmp_path, monkeypatch, metadata, settings=None, active_model="", acting=None, **spec):
    """``exact_start`` up to the snapshot it would start with (the leaf-effort step is where the probe stops)."""
    import ouroboros.subagent_runtime as runtime
    from ouroboros.subagent_runtime import SubagentSelectionError
    from ouroboros.tools.registry import ToolContext

    monkeypatch.setattr("ouroboros.config.load_settings", lambda: copy.deepcopy(settings or _rows(_session())))
    seen = []

    def stop(_ctx, snapshot, *_args, **_kwargs):
        seen.append(copy.deepcopy(snapshot))
        raise SubagentSelectionError("probe_stop", "The probe stops before any start.")
    monkeypatch.setattr(runtime, "_leaf_effort_choice", stop)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id, ctx.task_metadata = "t-a", copy.deepcopy(metadata)
    if active_model:
        ctx.active_model = active_model  # the work's own send binding, read for the tier it runs on
    for key, value in (acting or {}).items():  # the work's live call binding (a fallback row it runs on)
        setattr(ctx, key, copy.deepcopy(value))
    payload = json.loads(runtime.exact_start(ctx, "bounded leaf", {"subagent_id": "session-builder", **spec}).text)
    assert payload["reason"] == "probe_stop", payload
    return seen[-1]


@pytest.mark.parametrize("metadata,expected", [
    (_chosen("fast"), "fast"),
    (_chosen("ultrafast", "room"), "ultrafast"),
    ({"processing": {"source": "default"}}, "economy"),  # the decided Default: the old resolution
    ({}, "economy"),
    ({**_chosen("fast"), "delegation_role": "subagent"}, "economy"),  # never a child's
])
def test_a_fresh_delegated_start_captures_the_works_tier(tmp_path, monkeypatch, metadata, expected):
    # This inheritance matrix intentionally exercises an Economy default; pin it so the official Standard default
    # composed by the parent cannot silently change the fixture under test.
    monkeypatch.setenv(GLOBAL, "economy")
    assert _runs_on(_probe_start(tmp_path, monkeypatch, metadata)) == expected


def _start_actor(tmp_path, monkeypatch, metadata, settings=None, **spec) -> dict:
    """``exact_start`` through ``_delegate_start`` to the run's actor (``prepare_delegate_start_actor``, real), the one
    hop that carries the selection's tier into the run's request; the start stops right after it, before any engine."""
    import ouroboros.tools.delegate as delegate
    from ouroboros.delegate_shared import _fail
    import ouroboros.subagent_runtime as runtime
    from ouroboros.tools.registry import ToolContext

    monkeypatch.setattr("ouroboros.config.load_settings", lambda: copy.deepcopy(settings or _rows(_session())))
    real, seen = delegate.prepare_delegate_start_actor, []

    def prepared(*args, **kwargs):
        actor, refusal = real(*args, **kwargs)
        assert refusal is None, refusal
        seen.append(copy.deepcopy(actor))
        return actor, _fail("delegate_start", "probe_stop", "The probe stops before the engine is touched.", definitely_unrun=True)
    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", prepared)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id, ctx.task_metadata = "t-a", copy.deepcopy(metadata)
    payload = json.loads(runtime.exact_start(ctx, "bounded leaf", {"subagent_id": "session-builder", **spec}).text)
    assert payload["reason"] == "probe_stop", payload
    return seen[-1]


@pytest.mark.parametrize("metadata,own,expected", [
    (_chosen("fast"), None, "fast"),  # a row without a tier takes the work's
    (_chosen("ultrafast", "room"), None, "ultrafast"),
    (_chosen("fast"), "standard", "standard"),  # a row with its own keeps it
    ({}, None, "economy"),  # nothing carried: the default resolution
])
def test_a_fresh_delegated_start_asks_its_run_for_the_tier_it_selected(tmp_path, monkeypatch, metadata, own, expected):
    # This inheritance matrix intentionally exercises an Economy default; pin it so the official Standard default
    # composed by the parent cannot silently change the fixture under test.
    monkeypatch.setenv(GLOBAL, "economy")
    actor = _start_actor(tmp_path, monkeypatch, metadata, settings=_rows(_session(processing=own)))
    assert actor["selected_subagent_id"] == "session-builder" and actor["processing_preference"] == expected


MAIN_STANDARD = {ROLES: json.dumps({"main": "standard"}), "OUROBOROS_MODEL": WORK_MODEL}
OWN_MODEL = {"lead": {"source": "room", "model": "claudexor::codex=gpt-6-astra", "use_local": False}}


@pytest.mark.parametrize("metadata,expected", [
    ({}, "standard"),  # a work that follows Main runs on Main's tier
    ({"processing": {"source": "default"}}, "standard"),
    (_chosen("fast"), "fast"),
    (_chosen("economy", "room"), "economy"),  # a carrier of the work's own wins
    (OWN_MODEL, "economy"),  # a work on its own model runs on the default tier, never Main's
])
def test_a_new_helper_takes_the_tier_its_work_runs_on_mains_included(monkeypatch, metadata, expected):
    """Owner 13.11, 17:22: a new helper without a tier of its own takes the tier its work runs on, Main's included."""
    from ouroboros.supervisor_route import work_tier
    from tests.test_supervisor_route import parent

    settings, here = {**_rows(_session()), **MAIN_STANDARD}, (WORK_MODEL, False)
    monkeypatch.setattr("ouroboros.config.load_settings", lambda: copy.deepcopy(settings))
    monkeypatch.setenv(GLOBAL, "economy")
    for key, value in MAIN_STANDARD.items():  # Main's tier as the live settings read it, on Main's own route
        monkeypatch.setenv(key, value)
    work = parent(task_metadata=copy.deepcopy(metadata), active_model=WORK_MODEL)
    assert work_tier(work, settings, here) == expected
    assert task_processing_preference({"task_metadata": metadata}, route=here) == expected or metadata == OWN_MODEL, \
        "the helper takes what the work's own calls ask"
    snapshot = _starts(work, settings)
    assert _runs_on(snapshot) == expected
    # A tier equal to the row's own resolution rides as none: the snapshot stays the row's.
    assert "work_processing" not in snapshot if expected == snapshot["processing_preference"] else snapshot["work_processing"] == expected
    own_row = _starts(work, {**settings, **_rows(_session(processing="standard"))})
    assert _runs_on(own_row) == "standard", "an Agents row with a tier of its own keeps it"
    # An unreadable binding inherits nothing beyond the work's own carrier (None: unknown) and never blocks a start.
    import ouroboros.supervisor_route as supervisor_route

    def unreadable(*_args):
        raise ValueError("the binding cannot be read")
    monkeypatch.setattr(supervisor_route, "_inherited_cognition", unreadable)
    assert work_tier(work, settings, here) == (route_choice.task_processing(metadata, here) or None)


@pytest.mark.parametrize("work,expected", [("ultrafast", "ultrafast"), ("fast", "fast"), ("", ""), (None, "economy")])
def test_the_base_agent_of_an_empty_catalog_takes_the_works_tier_like_every_row_without_one(monkeypatch, work, expected):
    """A switched-on catalog without rows offers Main's model as its base agent; Main's own tier is no tier of that
    row's own, so a helper started from it takes its work's (Main's reaches it as the work's, for work following Main)."""
    from ouroboros import supervisor_route

    if not work:
        monkeypatch.setattr(supervisor_route, "work_tier", lambda *_args: work)
    revision = "api:openrouter#" + "a" * 32
    monkeypatch.setattr("ouroboros.provider_connections.live_connection_account", lambda _model: revision)
    monkeypatch.setattr("ouroboros.route_health.live_connection_revision_key", lambda _model: revision)
    settings = {**_rows(), "OUROBOROS_MODEL": ELSEWHERE, "OPENROUTER_API_KEY": "sk-or-present",
                ROLES: json.dumps({"main": "standard"})}
    snapshot = _starts(SimpleNamespace(task_metadata=_chosen(work, model=ELSEWHERE)), settings, "main")
    assert (snapshot["selected_subagent_id"], _runs_on(snapshot)) == ("main", expected)
    if work:
        assert snapshot["processing_connection"] == revision


@pytest.mark.parametrize("metadata,expected", [({}, "standard"), (_chosen("fast"), "fast"), (OWN_MODEL, "economy")])
def test_both_doors_start_a_helper_on_the_tier_its_work_runs_on(tmp_path, monkeypatch, metadata, expected):
    settings = {**_rows(_session()), **MAIN_STANDARD}
    monkeypatch.setenv(GLOBAL, "economy")
    for key, value in MAIN_STANDARD.items():
        monkeypatch.setenv(key, value)
    assert _runs_on(_probe_start(tmp_path, monkeypatch, metadata, settings=settings, active_model=WORK_MODEL)) == expected
    assert _runs_on(_scheduled(monkeypatch, tmp_path, metadata, "session-builder", settings, active_model=WORK_MODEL)) == expected


@pytest.mark.parametrize("computers,tier,model,expected", [
    ({}, "fast", WORK_MODEL, "fast"),
    ({"session-builder": "build-box"}, "fast", WORK_MODEL, ""),  # the other engine uses its own subscription
    ({"session-builder": "build-box"}, "fast", "claudexor@build-box::codex=gpt-6-astra", "fast"),
    ({"session-builder": "build-box"}, "economy", WORK_MODEL, "economy"),
])
def test_both_doors_judge_a_helper_where_it_is_placed(tmp_path, monkeypatch, computers, tier, model, expected):
    from ouroboros.remote_placement import COMPUTERS_KEY, processing_recipient
    from tests.test_remote_placement_roles import _trust

    monkeypatch.setenv(GLOBAL, "")
    monkeypatch.setenv(COMPUTERS_KEY, json.dumps(computers))
    settings = {**_rows(_session()), GLOBAL: "", COMPUTERS_KEY: json.dumps(computers)}
    _trust(monkeypatch, settings, "build-box")
    recipient = processing_recipient("build-box", settings) if model.startswith("claudexor@build-box::") else None
    metadata = _chosen(tier, model=model, recipient=recipient)
    for snapshot in (_probe_start(tmp_path, monkeypatch, metadata, settings=settings),
                     _scheduled(monkeypatch, tmp_path, metadata, "session-builder", settings)):
        assert snapshot["route"].get("engine", "") == computers.get("session-builder", "")
        assert _runs_on(snapshot) == expected


@pytest.mark.parametrize("work,own,expected", [
    (None, None, ""),  # an unreadable binding cannot give a legacy global Fast a payer
    ("", None, ""),  # the work resolved to no tier: its new helper asks none, never today's global Fast
    ("standard", None, "standard"), ("fast", None, "fast"), ("economy", None, "economy"),
    ("ultrafast", None, "ultrafast"),
    ("", "standard", "standard"), (None, "economy", "economy"),  # a row's own tier keeps priority
])
def test_a_resolved_empty_work_tier_is_inherited_never_replaced_by_todays_global(monkeypatch, work, own, expected):
    """A ``work_tier`` of None is "unknown", ``""`` a resolved tier of none (Astra rl-20261115T134200-6ffa9baa207d)."""
    from ouroboros import supervisor_route
    from ouroboros.subagent_history import execution_identity
    from ouroboros.subagent_runtime import select_subagent_snapshot, validate_subagent_snapshot

    monkeypatch.setattr(supervisor_route, "work_tier", lambda *_args: work)
    settings = {**_rows(_session(processing=own)), GLOBAL: "fast"}
    snapshot = _starts(SimpleNamespace(), settings)
    assert _runs_on(snapshot) == expected
    assert _runs_on(validate_subagent_snapshot(copy.deepcopy(snapshot))) == expected, "frozen as captured"
    omitted, _ = select_subagent_snapshot(settings, subagent_id="session-builder")
    assert execution_identity(snapshot) == execution_identity(omitted), "the row's identity stays its own"
    assert omitted["processing_preference"] == (own or "fast"), "the selection alone: the row's own resolution"


API_ROW = "api-builder"


def _api(processing=None):
    from tests.test_available_subagents_runtime import _api_row

    row = _api_row(API_ROW, WORK_MODEL)
    if processing is not None:
        row["processing_preference"] = processing
    return row


def _scheduled(monkeypatch, tmp_path, metadata, row_id, settings, **acting) -> dict:
    """``schedule_subagent`` up to the snapshot its child would be admitted with (the real selection, placed and with the
    work's tier). ``acting``: the work's live call binding."""
    from ouroboros import supervisor_route
    from ouroboros.subagent_runtime import SubagentSelectionError
    from ouroboros.tools import control
    from ouroboros.tools.control import _schedule_task
    from ouroboros.tools.registry import ToolContext

    # control binds load_settings at its first import (possibly another test's double): this door reads these.
    monkeypatch.setattr(control, "load_settings", lambda: copy.deepcopy(settings))
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", settings["OUROBOROS_SUBAGENTS"])
    real, seen = supervisor_route.with_work_tier, []

    def taken(*args, **kwargs):
        seen.append(real(*args, **kwargs))
        raise SubagentSelectionError("probe_stop", "The probe stops before any child is admitted.")
    monkeypatch.setattr(supervisor_route, "with_work_tier", taken)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id, ctx.task_metadata = "t-a", copy.deepcopy(metadata)
    for key, value in acting.items():
        setattr(ctx, key, copy.deepcopy(value))
    assert "probe_stop" in _schedule_task(ctx, subagent_id=row_id, objective="Do the part", expected_output="Done")
    monkeypatch.setattr(supervisor_route, "with_work_tier", real)
    [snapshot] = seen
    return snapshot


def _again(tmp_path, monkeypatch, original, name, metadata, settings) -> dict:
    """``_start_actor`` once more in one test: its own drive, and the real actor hop restored, not the last probe's."""
    import ouroboros.tools.delegate as delegate

    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", original)
    drive = tmp_path / f"start-{name}"
    drive.mkdir()
    return _start_actor(drive, monkeypatch, metadata, settings=settings)


def _session_request(actor) -> tuple[dict, dict]:
    from ouroboros.tools.delegate import _processing_start_request

    catalog = {"harnesses": [{"id": "codex", "processingPreferences": ["standard", "fast", "economy", "ultrafast"]}]}
    return _processing_start_request({}, actor, catalog, SimpleNamespace(route_id="codex"))


@pytest.mark.parametrize("captured,later", [
    ("", "fast"),  # Astra's case: an API helper captured no tier, then the owner made the global Fast
    ("standard", "fast"), ("economy", "fast"), ("ultrafast", "fast"), ("fast", "economy"),
])
def test_two_generations_of_api_helpers_keep_the_tier_captured_before_the_global_changed(
        tmp_path, monkeypatch, captured, later):
    """Both doors, two API generations, to the request each new helper would make; a row's own tier wins."""
    import ouroboros.tools.delegate as delegate
    from tests.test_supervisor_route import parent

    original = delegate.prepare_delegate_start_actor

    def settings_at(global_tier, own=None):
        return {"OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": [
            _session(processing=own), _api(processing=own)]}), GLOBAL: global_tier}

    monkeypatch.delenv(ROLES, raising=False)
    monkeypatch.setenv(GLOBAL, "")
    first = _starts(parent(task_metadata=_chosen(captured), active_model=WORK_MODEL), settings_at(""), API_ROW)
    assert _runs_on(first) == captured
    # The owner changes the global default; the started API helper keeps asking what it captured.
    monkeypatch.setenv(GLOBAL, later)
    settings = settings_at(later)
    generation = {"configured_subagent": first, "delegation_role": "subagent"}
    assert task_processing_preference({"task_metadata": generation}, model_role=f"subagent:{API_ROW}") == captured
    for depth in (2, 3):
        # delegate_start: the session run's actor and the request it would send to the engine (one drive per start).
        actor = _again(tmp_path, monkeypatch, original, depth, generation, settings)
        request, receipt = _session_request(actor)
        assert actor["processing_preference"] == captured and receipt["requested"] == captured
        assert request.get("processingPreference") == (captured or None)
        # schedule_subagent: the next API generation and what its own calls ask.
        child = _scheduled(monkeypatch, tmp_path, generation, API_ROW, settings)
        assert _runs_on(child) == captured
        generation = {"configured_subagent": child, "delegation_role": "subagent"}
        assert task_processing_preference({"task_metadata": generation}, model_role=f"subagent:{API_ROW}") == captured
    # A row's own tier keeps priority at both doors.
    own = "standard" if captured != "standard" else "economy"
    owned = settings_at(later, own=own)
    assert _again(tmp_path, monkeypatch, original, "own", generation, owned)["processing_preference"] == own
    assert _runs_on(_scheduled(monkeypatch, tmp_path, generation, API_ROW, owned)) == own


def test_an_unreadable_work_binding_never_grants_an_unproven_fast_or_blocks_a_start(tmp_path, monkeypatch):
    import ouroboros.supervisor_route as supervisor_route
    from ouroboros.subagent_runtime import select_subagent_snapshot
    from ouroboros.supervisor_route import work_tier

    settings = {"OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": [_session(), _api()]}), GLOBAL: "fast"}
    monkeypatch.setenv(GLOBAL, "fast")
    here = (WORK_MODEL, False)
    captured_empty, _ = select_subagent_snapshot({**settings, GLOBAL: ""}, subagent_id=API_ROW)
    generation = {"configured_subagent": captured_empty, "delegation_role": "subagent"}

    def unreadable(*_args):
        raise ValueError("the binding cannot be read")
    monkeypatch.setattr(supervisor_route, "_inherited_cognition", unreadable)
    assert work_tier(SimpleNamespace(task_metadata=generation), settings, here) is None
    assert _start_actor(tmp_path, monkeypatch, generation, settings=settings)["processing_preference"] == ""
    child = _scheduled(monkeypatch, tmp_path, generation, API_ROW, settings)
    assert _runs_on(child) == child["work_processing"] == ""
    # A root's own carrier needs no binding read and still answers, its Fast withheld from another connection included.
    assert work_tier(SimpleNamespace(task_metadata=_chosen("economy")), settings, here) == "economy"
    assert work_tier(SimpleNamespace(task_metadata=_chosen("fast")), settings, (ELSEWHERE, False)) == ""


def _catalog(global_tier, own=None, *extra) -> dict:
    """The owner's Agents rows (a session and an API row, a tier of their own or none) and global tier."""
    return {"OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": [
        _session(processing=own), _api(processing=own), *extra]}), GLOBAL: global_tier}


def _engine(monkeypatch) -> list:
    """The serving engine of a session start (``_LiveRunStub``, tests._delegated_transport_shared), advertising every
    tier and ``continueFrom`` for the rows' ``codex`` route; returns the start requests it receives, as JSON."""
    from ouroboros import claudexor_daemon
    from ouroboros.gateways import claudexor as gateway
    from tests._delegated_transport_shared import _LiveRunStub

    requests = []

    class Engine(_LiveRunStub):
        def agent_capabilities(self, **_kw):
            return {"runControlKeys": ["continueFrom"], "harnesses": [{
                "id": "codex", "enabled": True, "status": "ok", "accessProfilesSupported": ["readonly"],
                "processingPreferences": ["standard", "fast", "economy", "ultrafast"]}]}

        def start_run(self, request, *, idempotency_key=""):
            requests.append(json.loads(json.dumps(request)))
            return {"runId": f"run-{len(requests)}"}

    monkeypatch.setattr(gateway, "ClaudexorGateway", lambda *_a, **_k: Engine())
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda **_kw: Engine())
    return requests


def _owner_saves(monkeypatch, drive, settings):
    """The owner's settings as both doors read them now (the saved document and control's reader: ``root_context``,
    tests.test_supervisor_route_flow; the config reader and the environment); returns a root work's context."""
    from ouroboros.model_slots import ProfileUltrafast
    from tests.test_supervisor_route_flow import root_context

    monkeypatch.setattr("ouroboros.config.DATA_DIR", drive)
    monkeypatch.setattr("ouroboros.config.load_settings", lambda: copy.deepcopy(settings))
    for key in ("OUROBOROS_SUBAGENTS", GLOBAL):
        monkeypatch.setenv(key, settings[key])
    ctx = root_context(drive, settings, monkeypatch)
    if ProfileUltrafast.proof(settings):
        save_role_choices({}, main_ultrafast=True)
    return ctx


def _started(drive, work, **spec) -> dict:
    """``delegate_start`` by its tool entry (``exact_start``: the real selection, actor and start) from a work, to the
    start's answer; the read-only nanny is ``_plain_ctx`` (tests._delegated_transport_shared)."""
    import ouroboros.subagent_runtime as runtime
    import ouroboros.tools.delegate as delegate
    from tests._delegated_transport_shared import _plain_ctx

    ctx = _plain_ctx(drive)
    ctx.task_metadata = {**copy.deepcopy(work), **ctx.task_metadata}
    delegate._CUSTODY.clear()
    payload = json.loads(runtime.exact_start(ctx, "Inspect the fixture.", {"subagent_id": "session-builder", **spec}).text)
    delegate._CUSTODY.clear()
    assert payload["status"] == "started", payload
    return payload


def _submitted(ctx, task_id, work, **spec) -> dict:
    """``schedule_subagent`` from a work to the request it submits: the event the supervisor's live queue receives,
    through the pickling a process queue applies; the durable requested row holds the same frozen row."""
    import pickle
    import queue
    from multiprocessing.reduction import ForkingPickler

    from ouroboros.task_results import load_task_result
    from ouroboros.tools.control_scheduling import _schedule_task

    ctx.task_id, ctx.task_metadata = task_id, {**copy.deepcopy(work), "root_task_id": "root"}
    ctx.event_queue = queue.Queue()
    answer = _schedule_task(ctx, objective="Inspect the assigned files", expected_output="Findings",
                            memory_mode="empty", **spec)
    assert answer.startswith("Subagent request queued"), answer
    event = pickle.loads(ForkingPickler.dumps(ctx.event_queue.get_nowait()))
    assert ctx.event_queue.empty() and event["type"] == "schedule_subagent"
    assert load_task_result(ctx.drive_root, event["task_id"])["configured_subagent"] == event["configured_subagent"]
    return event


def _child(event) -> dict:
    """What the submitted child's own calls read: its frozen row and its role."""
    return {key: event[key] for key in ("configured_subagent", "delegation_role")}


@pytest.mark.parametrize("main,selected", [
    ("", "profile-2"), ("profile-1", ""), ("profile-1", "profile-2"), ("", ""), ("profile-1", "profile-1"),
])
def test_main_ultrafast_needs_the_same_assignment_for_a_helper_and_its_supervisor(
        tmp_path, monkeypatch, main, selected):
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, send_processing_options
    from ouroboros.supervisor_route import capture_cognitive_route
    from tests.test_supervisor_route import parent

    session, api = _session(), _api()
    for row in (session, api):
        row["route"]["credential_profile_id"] = selected
    settings = {**_rows(session, api), GLOBAL: "", ROLES: '{"main":"ultrafast"}',
                "OUROBOROS_MODEL": WORK_MODEL, MODEL_ACCOUNTS_KEY: json.dumps({"main": main})}
    _owner_saves(monkeypatch, tmp_path, settings)
    work = parent(route_choice=route_choice.following("main"))
    leaf, reader = _starts(work, settings), _starts(work, settings, API_ROW)
    named = capture_cognitive_route(work, leaf, settings, supervisor=API_ROW)
    inherited = capture_cognitive_route(work, leaf, settings)
    expected = "ultrafast" if main == selected else ""
    assert _runs_on(leaf) == _runs_on(reader) == named["processing_preference"] == expected
    assert inherited["credential_profile_id"] == main and inherited["processing_preference"] == "ultrafast"

    for actor, supervisor, pin, tier in ((reader, {}, selected, expected), (leaf, named, selected, expected),
                                         (leaf, inherited, main, "ultrafast")):
        metadata = json.loads(json.dumps({"delegation_role": "subagent", "configured_subagent": actor,
                                          "parent_cognitive_route": supervisor}))
        role = "subagent:session-builder" if supervisor is inherited else f"subagent:{API_ROW}"

        def send(model, account):
            return send_processing_options(metadata, model, False, role, account=account)["processing_preference"]

        assert send(WORK_MODEL, pin) == tier
        assert send(WORK_MODEL, "another") == send(WORK_MODEL + "-other", pin) == ""
        grandchild = _starts(parent(task_metadata=metadata), settings, API_ROW)
        assert _runs_on(grandchild) == expected
        assert not _runs_on({**grandchild, "route": {**grandchild["route"], "credential_profile_id": "another"}})


@pytest.mark.parametrize("origin,change,expected", [
    ("main", {}, "ultrafast"),
    ("main", {"credential_profile_id": "profile-2"}, "standard"),
    ("main", {"target_id": "codex=other"}, "standard"),
    ("card", {"credential_profile_id": "profile-2", "target_id": "codex=other"}, "ultrafast"),
    ("fast", {"credential_profile_id": "profile-2", "target_id": "codex=other"}, "fast"),
    ("chat", {}, "standard"),
])
def test_continued_session_keeps_the_scope_of_its_original_tier(tmp_path, monkeypatch, origin, change, expected):
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    from tests.test_continuation_access_inheritance import _settle

    requests = _engine(monkeypatch)
    session = _session()
    settings = {GLOBAL: "", ROLES: json.dumps({"main": "ultrafast" if origin == "main" else "standard"}),
                "OUROBOROS_MODEL": WORK_MODEL, MODEL_ACCOUNTS_KEY: '{"main":"profile-1"}'}
    _owner_saves(monkeypatch, tmp_path, {**_rows(session), **settings})
    work = {"main": {}, "card": _chosen("ultrafast"), "fast": _chosen("fast"),
            "chat": {"processing": {"source": "room", "tier": "ultrafast", "route": [WORK_MODEL, False, "profile-1"]}}}
    started = _started(tmp_path, work[origin], access="readonly")
    assert requests[-1]["processingPreference"] == {"fast": "fast", "chat": "standard"}.get(origin, "ultrafast")
    _settle(tmp_path, started["run_id"])
    session["route"].update(change)
    _owner_saves(monkeypatch, tmp_path, {**_rows(session), **settings})
    _started(tmp_path, _chosen("standard"), continue_from=started["run_id"])
    assert requests[-1]["processingPreference"] == expected


@pytest.mark.parametrize("tier,own,expected", [
    ("", None, ""),  # a helper that captured no tier hands none down
    ("", "standard", "standard"),
    ("ultrafast", None, "ultrafast"),  # the helper hands down the work's confirmed choice
    ("ultrafast", "standard", "standard"),  # rows with a tier of their own keep it
])
def test_both_doors_send_their_real_requests_on_the_tier_captured_before_the_global_became_fast(
        tmp_path, monkeypatch, tier, own, expected):
    """An API helper keeps what it took from its work after the owner changes Settings. Each door,
    from that helper and from the API child it schedules, is read where its request leaves the host: delegate_start
    in the engine's start request, schedule_subagent in the event submitted to the supervisor; continuing the last
    run keeps the tier it was captured with."""
    from ouroboros import delegate_custody as custody
    from tests.test_continuation_access_inheritance import _settle

    requests = _engine(monkeypatch)
    monkeypatch.delenv(ROLES, raising=False)
    initial = {**_catalog(""), ROLES: "{}", "OUROBOROS_MODEL": WORK_MODEL}
    first = _submitted(_owner_saves(monkeypatch, tmp_path, initial), "root", _chosen(tier), subagent_id=API_ROW)
    assert _runs_on(first["configured_subagent"]) == tier
    assert first["configured_subagent"]["processing_preference"] == ""
    ctx = _owner_saves(monkeypatch, tmp_path, {**_catalog("fast", own), ROLES: "{}", "OUROBOROS_MODEL": WORK_MODEL})
    assert task_processing_preference({}) == "fast"
    seen, work, task_id = {}, _child(first), first["task_id"]
    for generation in (1, 2):
        run_work, started = work, _started(tmp_path, work, access="readonly")
        seen[f"delegate_start {generation}"] = requests[-1].get("processingPreference", "")
        seen[f"its run's custody {generation}"] = custody.replay(tmp_path)[started["run_id"]].processing_preference
        event = _submitted(ctx, task_id, work, subagent_id=API_ROW)
        seen[f"schedule_subagent {generation}"] = _runs_on(event["configured_subagent"])
        work, task_id = _child(event), event["task_id"]
        seen[f"its child's calls {generation}"] = task_processing_preference(
            {"task_metadata": work}, model_role=f"subagent:{API_ROW}")
    _settle(tmp_path, started["run_id"])
    continued = _started(tmp_path, run_work, continue_from=started["run_id"])
    assert requests[-1]["continueFrom"] == started["run_id"] != continued["run_id"]
    seen["continuation"] = requests[-1].get("processingPreference", "")
    assert seen == dict.fromkeys(seen, expected)


@pytest.mark.parametrize("foreign", [False, True])
def test_an_unreadable_work_binding_keeps_unproven_fast_off_both_real_requests(tmp_path, monkeypatch, foreign):
    """A known withholding survives an unrelated read failure, even with a legacy Fast default."""
    import ouroboros.supervisor_route as supervisor_route
    from tests.test_supervisor_route import cognition_row

    requests = _engine(monkeypatch)
    monkeypatch.delenv(ROLES, raising=False)
    first = _submitted(_owner_saves(monkeypatch, tmp_path, _catalog("")), "root", {}, subagent_id=API_ROW)
    assert _runs_on(first["configured_subagent"]) == ""
    supervisor = cognition_row()
    supervisor.pop("processing_preference")  # a supervisor row without a tier of its own
    ctx = _owner_saves(monkeypatch, tmp_path, _catalog("fast", None, supervisor))

    def unreadable(*_args):
        raise ValueError("the binding cannot be read")
    monkeypatch.setattr(supervisor_route, "_inherited_cognition", unreadable)
    work = _chosen("fast", model="claudexor@other::codex=second", recipient="a" * 64) if foreign else _child(first)
    _started(tmp_path, work, access="readonly")
    event = _submitted(ctx, "root" if foreign else first["task_id"], work, subagent_id="session-builder",
                       supervisor="cognition")
    selected = event["parent_cognitive_route"]["selected_supervisor_snapshot"]
    seen = {"delegate_start": requests[-1].get("processingPreference", ""),
            "schedule_subagent leaf": _runs_on(event["configured_subagent"]),
            "its supervisor": event["parent_cognitive_route"]["processing_preference"]}
    assert seen == dict.fromkeys(seen, "")
    for row in (event["configured_subagent"], selected):
        assert row["processing_preference"] == "fast"
        assert row["work_processing"] == ""


FALLBACK_MODEL = "claudexor::codex=gpt-6-astra"
ON_FALLBACK = {"context_fit_plan": SimpleNamespace(model_role="fallback:0"), "route_choice": route_choice.explicit("fallback"),
               "primary_route": {"model": WORK_MODEL, "use_local": False, "role": "main"},
               "active_model": FALLBACK_MODEL}


@pytest.mark.parametrize("metadata,own,chain,fallback,expected", [
    ({}, None, FALLBACK_MODEL, "economy", "economy"),
    ({"processing": {"source": "default"}}, None, FALLBACK_MODEL, "economy", "economy"),
    (_chosen("standard"), None, FALLBACK_MODEL, "economy", "standard"),
    ({}, "standard", FALLBACK_MODEL, "economy", "standard"),  # the helper's own tier wins
    ({}, None, ELSEWHERE, "fast", "standard"),  # an unbound fallback can't hand its Fast to a helper
    ({}, None, "", "fast", "standard"),
    (_chosen("fast"), None, FALLBACK_MODEL, "economy", "fast"),
    (_chosen("fast"), None, ELSEWHERE, "economy", "fast"),  # the helper is back on the chosen subscription
])
def test_a_work_on_its_fallback_starts_a_helper_on_the_tier_it_actually_runs(
        tmp_path, monkeypatch, metadata, own, chain, fallback, expected):
    """The helper takes the work's tier on its own connection. The nanny still inherits the primary model."""
    from ouroboros.supervisor_route import _inherited_cognition, work_tier
    from ouroboros.tools.registry import ToolContext

    tiers = json.dumps({"main": "standard", "fallback": [fallback]})
    settings = {**_rows(_session(processing=own)), ROLES: tiers, GLOBAL: ""}
    monkeypatch.setenv(GLOBAL, "")
    monkeypatch.setenv(ROLES, tiers)
    monkeypatch.setenv("OUROBOROS_MODEL", WORK_MODEL)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", chain)
    acting = {**ON_FALLBACK, "active_model": chain or FALLBACK_MODEL}
    assert _runs_on(_probe_start(tmp_path, monkeypatch, metadata, settings=settings, acting=acting)) == expected
    assert _runs_on(_scheduled(monkeypatch, tmp_path, metadata, "session-builder", settings, **acting)) == expected
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id, ctx.task_metadata = "t-a", copy.deepcopy(metadata)
    for key, value in acting.items():
        setattr(ctx, key, copy.deepcopy(value))
    # The nanny's model still inherits the primary (Main on Standard), not the fallback route or tier.
    carried = route_choice.task_processing(metadata, (WORK_MODEL, False))
    nanny = _inherited_cognition(ctx, settings)
    assert (nanny["model"], nanny["source_role"], nanny["processing_preference"]) == (WORK_MODEL, "main", carried or "standard")
    # Back on its primary, the work with no explicit choice hands down Main's Standard.
    ctx.context_fit_plan, ctx.route_choice = SimpleNamespace(model_role="main"), route_choice.following("main")
    assert work_tier(ctx, settings, (WORK_MODEL, False)) == (carried or "standard")


@pytest.mark.parametrize("captured", ["standard", "", "fast", "ultrafast"])
def test_a_continuation_keeps_the_tier_its_run_was_captured_with(tmp_path, monkeypatch, captured):
    from ouroboros import delegate_continuation as continuation
    from ouroboros.tools.delegate import _processing_start_request
    from tests.test_delegate_continuation import ACTOR, _seed

    source = {"processing_chosen_on": [WORK_MODEL, False]} if captured in ("fast", "ultrafast") else {}
    prior = _seed(tmp_path, "run-captured", actor=ACTOR, route="codex", processing_preference=captured,
                  processing_source=source)
    assert continuation.inherited_processing(prior, (WORK_MODEL, False)) == captured
    snapshot = _probe_start(tmp_path, monkeypatch, _chosen("fast"), continue_from="run-captured")
    # The run's captured tier, never the work's current one nor today's row or global one (Economy here): a run that
    # asked for no tier keeps asking for none.
    assert snapshot["work_processing"] == captured and _runs_on(snapshot) == captured
    catalog = {"harnesses": [{"id": "codex", "processingPreferences": ["standard", "fast", "economy", "ultrafast"]}]}
    request, receipt = _processing_start_request({}, {"processing_preference": _runs_on(snapshot)}, catalog,
                                                 SimpleNamespace(route_id="codex"))
    assert request.get("processingPreference") == (captured or None)
    assert receipt["requested"] == captured


@pytest.mark.parametrize("record", [{}, {"route": "codex", "processing_preference": "fast"}])
@pytest.mark.parametrize("current", ["fast", "standard"])
def test_a_continuation_without_a_proven_tier_takes_the_works(tmp_path, monkeypatch, record, current):
    from ouroboros import delegate_continuation as continuation
    from tests.test_delegate_continuation import ACTOR, _seed

    prior = _seed(tmp_path, "run-legacy", actor=ACTOR, **record)
    assert continuation.inherited_processing(prior, (WORK_MODEL, False)) is None
    assert continuation.inherited_processing(None, (WORK_MODEL, False)) is None
    snapshot = _probe_start(tmp_path, monkeypatch, _chosen(current), continue_from="run-legacy")
    assert _runs_on(snapshot) == current


@pytest.mark.parametrize("captured,metadata,expected", [
    ("fast", {}, ""),  # paid for on the predecessor's harness: the new executor asks the ordinary mode
    ("ultrafast", _chosen("fast"), ""),  # and the work's Fast belongs to that same subscription
    ("fast", _chosen("fast", model="claudexor::claude=claude-opus-5.6"), "fast"),  # the work's own, chosen on this one
    ("economy", _chosen("fast"), "economy"),  # Economy, Standard and none travel with the session
    ("standard", _chosen("fast"), "standard"),
    ("", _chosen("fast"), ""),
])
def test_a_continuation_on_another_harness_never_takes_its_predecessors_fast(tmp_path, monkeypatch, captured, metadata, expected):
    from tests.test_available_subagents_runtime import _session_row
    from tests.test_delegate_continuation import ACTOR, _seed

    source = {"processing_chosen_on": [WORK_MODEL, False]} if captured in ("fast", "ultrafast") else {}
    _seed(tmp_path, "run-captured", actor=ACTOR, route="codex", processing_preference=captured, processing_source=source)
    settings = {**_rows(_session_row("session-builder", "claude=claude-opus-5.6")), GLOBAL: ""}
    monkeypatch.setenv(GLOBAL, "")
    monkeypatch.delenv(ROLES, raising=False)
    snapshot = _probe_start(tmp_path, monkeypatch, metadata, settings=settings, active_model=WORK_MODEL,
                            continue_from="run-captured")
    assert _runs_on(snapshot) == expected


@pytest.mark.parametrize("prior_harness,prior_tier,expected", [
    ("codex", "fast", "fast"), ("codex", "", ""), ("other", "fast", ""), ("other", "economy", "economy"),
])
def test_a_nanny_continues_the_run_on_its_computer_without_reselecting_its_assignment(
        tmp_path, monkeypatch, prior_harness, prior_tier, expected):
    from ouroboros.delegate_start_claims import _recipient_digest
    from ouroboros.remote_placement import bind_agent_fast
    from tests.test_delegate_continuation import _seed
    from tests.test_remote_placement_roles import _trust
    from tests.test_supervisor_route import parent

    settings = _rows(_session(processing="fast"))
    bind_agent_fast(settings, "session-builder", {})
    original = _starts(parent(), settings)
    ref = _trust(monkeypatch, settings, "other")
    source = {"processing_chosen_on": [f"claudexor@other::{prior_harness}=auto", False],
              "processing_recipient": _recipient_digest(ref)} if prior_tier == "fast" else {}
    _seed(tmp_path, "remote", route=prior_harness, processing_preference=prior_tier, engine_ref=ref, processing_source=source)
    snapshot = _probe_start(tmp_path, monkeypatch, {}, subagent_id="", snapshot=original,
                            continue_from="remote", compiled_work_order=True)
    assert snapshot["route"]["engine"] == "other" and not snapshot["route"]["credential_profile_id"]
    assert snapshot["access"] == "readonly" and _runs_on(snapshot) == expected
    assert "engine" not in original["route"] and _runs_on(original) == "fast"


def test_a_retry_replays_without_consulting_the_continued_runs_tier(tmp_path, monkeypatch):
    import ouroboros.subagent_runtime as runtime
    from ouroboros import delegate_continuation as continuation
    from ouroboros.tools.registry import ToolContext

    monkeypatch.setattr(continuation, "inherited_processing",
                        lambda *_a, **_k: pytest.fail("a retry replays its recorded body"))
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id = "t-a"
    payload = json.loads(runtime.exact_start(ctx, "", {"retry_of": "no-such-invocation"}).text)
    assert payload["status"] == "refused" and payload["reason"] == "unknown_invocation"


@pytest.mark.parametrize("metadata,expected", [
    (_chosen("ultrafast"), "ultrafast"),
    ({"processing": {"source": "default"}}, "economy"),
    ({**_chosen("fast", "room"), "delegation_role": "subagent"}, "economy"),
])
def test_a_scheduled_helper_captures_the_works_tier(tmp_path, monkeypatch, metadata, expected):
    """The work's tier is what its own calls ask: its carrier, else the default."""
    monkeypatch.setenv(GLOBAL, "economy")
    assert _runs_on(_scheduled(monkeypatch, tmp_path, metadata, "session-builder", _rows(_session()))) == expected


@pytest.mark.parametrize("metadata,own,expected", [
    (_chosen("fast"), None, "fast"),  # a named row without a tier of its own takes the work's
    (_chosen("ultrafast"), None, "ultrafast"),
    (_chosen("fast"), "standard", "standard"),  # a row with one keeps it
    (_chosen("fast", model=ELSEWHERE), None, ""),  # chosen on another connection: this supervisor asks the ordinary mode
    ({}, None, "economy"),  # without a carrier: what the work's calls ask by the default resolution
])
def test_a_named_supervisor_row_takes_the_works_tier_unless_it_has_its_own(monkeypatch, metadata, own, expected):
    from ouroboros.subagent_history import execution_identity
    from ouroboros.supervisor_route import capture_cognitive_route
    from tests.test_available_subagents_runtime import _settings, _snapshot
    from tests.test_supervisor_route import cognition_row, parent

    monkeypatch.setenv(GLOBAL, "economy")
    row = cognition_row()
    row.pop("processing_preference")
    if own:
        row["processing_preference"] = own
    settings = _settings(_session(), row)
    leaf = _snapshot(settings, "session-builder")
    work = parent(task_metadata=metadata)
    route = capture_cognitive_route(work, leaf, settings, supervisor="cognition")
    assert route["chosen_by"] == "delegator" and route["processing_preference"] == expected
    assert task_processing_preference({"configured_subagent": leaf, "parent_cognitive_route": route}) == expected
    # The row's own stays its identity (history, statistics); the work's tier rides beside it.
    selected = route["selected_supervisor_snapshot"]
    assert execution_identity(selected) == execution_identity(_snapshot(settings, "cognition"))


@pytest.mark.parametrize("metadata,expected", [
    (_chosen("ultrafast"), "ultrafast"), (_chosen("fast", "room"), "fast"),
    (_chosen("fast", model=ELSEWHERE), ""),  # the parent itself asks no Fast where it runs now
])
def test_a_nannys_inherited_cognition_takes_the_parents_carried_tier(monkeypatch, metadata, expected):
    from ouroboros.supervisor_route import capture_cognitive_route
    from tests.test_available_subagents_runtime import _settings, _snapshot
    from tests.test_supervisor_route import parent

    monkeypatch.setenv(GLOBAL, "economy")
    settings = _settings(_session())
    leaf = _snapshot(settings, "session-builder")
    route = capture_cognitive_route(parent(task_metadata=metadata), leaf, settings)
    assert route["processing_preference"] == expected
    assert task_processing_preference({"configured_subagent": leaf, "parent_cognitive_route": route}) == expected


@pytest.mark.parametrize("child", ["api", "inherited", "named"])
@pytest.mark.parametrize("origin", ["work", "row", "other"])
def test_queued_agent_payment_source_reaches_the_physical_request(
        transport, sent_tier, monkeypatch, child, origin):  # noqa: F811
    """After queuing, switch keys, return on a second model, then replace the key under the same name."""
    from ouroboros import config, provider_connections
    from ouroboros.model_slots import send_processing_options
    from supervisor.task_dispatch import build_scheduled_task_payload
    from tests._helper_owner_words_shared import _api_row, root_context

    root, client, sent = transport
    monkeypatch.setattr(client, "_api_key_override", None)  # use the saved connection, as the worker does
    row = _api_row("reader", HOME)
    if origin == "row":
        row["processing_preference"] = "fast"
    settings = {**_rows(row, _session()), GLOBAL: "", ROLES: "{}",
                "OUROBOROS_MODEL": HOME, "OUROBOROS_MODEL_FALLBACKS": "", "OPENAI_API_KEY": "synthetic-one",
                "OPENAI_API_SURFACE": "chat_completions", "OUROBOROS_CONNECTIONS": [
                    {"kind": "openai", "name": "work", "label": "Work", "api_key": "synthetic-other"}]}
    ctx = root_context(root, settings, monkeypatch)
    ctx.active_model = HOME
    for key in ("OPENAI_API_KEY", "OUROBOROS_CONNECTIONS"):
        monkeypatch.delenv(key, raising=False)

    def save(key):
        document = {**settings, "OPENAI_API_KEY": key}
        plan = provider_connections.plan_connection_revisions(provider_connections.settings_snapshot(), settings, document)
        if origin == "row" and key == "synthetic-one":
            from ouroboros.remote_placement import AGENT_FAST, bind_agent_fast

            bind_agent_fast(document, "reader", plan, confirmed_connection=provider_connections.api_connection_for_model(HOME, False))
            settings[AGENT_FAST] = document[AGENT_FAST]
            settings["OUROBOROS_SUBAGENTS"] = document["OUROBOROS_SUBAGENTS"]
        config.SETTINGS_PATH.write_text(config.serialize_settings(document), encoding="utf-8")
        provider_connections.record_connection_revisions(document, plan["after"])
        return provider_connections.live_processing_revision(HOME)

    revision = save("synthetic-one")
    assert revision.startswith("api:")
    work = _chosen("fast") if origin == "other" else {}
    if origin == "work":
        work = {"processing": route_choice.processing_carrier("owner", "fast", [HOME, False], connection=revision)}
    selected = "reader" if child == "api" else "session-builder"
    event = _submitted(ctx, "root", work, subagent_id=selected, **({"supervisor": "reader"} if child == "named" else {}))
    metadata = build_scheduled_task_payload({**event, "tid": event["task_id"], "parent_id": "root"})["metadata"]
    role = "subagent:session-builder" if child == "inherited" else "subagent:reader"
    # An inherited nanny has no claim on the reader's own choice, even on the same model.
    expected = "priority" if origin == "work" or (origin == "row" and child != "inherited") else None
    captured = send_processing_options(metadata, HOME, False, role)
    for model, tier in [(HOME, expected), (WORK_KEY, None), (SAME_KEY, expected)]:
        sent.clear()
        assert sent_tier(metadata, model, role) == tier
        assert sent[0]["model"] == model.split("::")[1]
    assert save("synthetic-two") != revision
    sent.clear()
    assert sent_tier(metadata, HOME, role) is None
    # The replacement can also happen after the round chose its options.
    client.chat([{"role": "user", "content": "again"}], HOME, model_role=role, **captured)
    assert len(sent) == 2 and "service_tier" not in sent[-1]


@pytest.mark.parametrize("own,work,expected", [
    (None, _chosen("fast"), "fast"),
    (None, _chosen("ultrafast"), "ultrafast"),
    (None, _chosen("fast", model=ELSEWHERE), ""),
    (None, {"processing": {"source": "owner", "tier": "fast"}}, ""),  # a legacy work never named a payer
    (None, {"processing": {"source": "room", "tier": "ultrafast", "route": [WORK_MODEL, False, "profile-1"]}}, ""),
    ("economy", _chosen("fast"), "economy"),
])
def test_lost_start_replays_its_body_then_continues_on_the_original_tier(tmp_path, monkeypatch, own, work, expected):
    from ouroboros import delegate_custody, subagent_runtime
    from ouroboros.gateways import claudexor as gateway
    from tests._delegated_transport_shared import _plain_ctx
    from tests.test_continuation_access_inheritance import _settle

    requests = _engine(monkeypatch)
    engine = type(gateway.ClaudexorGateway())
    send, tokens = engine.start_run, []

    def lost_once(self, request, *, idempotency_key=""):
        tokens.append(idempotency_key)
        reply = send(self, request, idempotency_key=idempotency_key)
        if len(tokens) == 1:
            raise gateway.ClaudexorUnavailable("daemon_unreachable", "lost response", status_code=503)
        return reply

    monkeypatch.setattr(engine, "start_run", lost_once)
    _owner_saves(monkeypatch, tmp_path, {**_catalog("", own), ROLES: "{}", "OUROBOROS_MODEL": WORK_MODEL})
    ctx = _plain_ctx(tmp_path)
    ctx.active_model = WORK_MODEL
    ctx.task_metadata.update(work)

    def start(**spec):
        delegate_custody._CUSTODY.clear()
        try:
            return json.loads(subagent_runtime.exact_start(ctx, "Inspect fixture.", spec).text)
        finally:
            delegate_custody._CUSTODY.clear()

    first = start(subagent_id="session-builder", access="readonly")
    ctx.task_metadata.update(_chosen("standard"))
    replay = start(retry_of=first["pending_invocation_id"])
    assert replay["status"] == "started" and replay["idempotent_recovery"]
    assert len(requests) == 2 and requests[0] == requests[1] and tokens[0] == tokens[1] != ""
    _settle(tmp_path, replay["run_id"])
    continued = start(subagent_id="session-builder", continue_from=replay["run_id"])
    assert continued["status"] == "started" and requests[-1]["continueFrom"] == replay["run_id"]
    assert [body.get("processingPreference", "") for body in requests] == [expected] * 3
    assert all(body["access"] == "readonly" and body["authPreference"] == "subscription" for body in requests)
