"""OpenRouter serving choices at the send and the switch that sets them (#4951).

A child's options follow its lane and inherit by default; one work's options survive X -> Y -> X with their
citation, a checkpoint and a copied context; a switch saves options only on its own applied outcome; owner words
keep every compatible key; a protocol retry keeps the attempt's own selection, Settings' own pin included; and a mind
narrowing that serves the send's request worse than the owner's route (its input, the reply that route offers, the
parameters it sends) yields for it, never the owner's layers, while every planned reply budget reads the owner's route.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import queue
from types import SimpleNamespace

import pytest

from ouroboros.pricing import PartialEndpointCatalog, PricingSchedule
from tests._openrouter_wire import _socket_wire, completion, rows, run_driver
from tests._openrouter_wire import isolated as isolated
from tests._shared import saved_settings

ROUTE = "openrouter::z-ai/glm-5.3"


def _ep(tag: str, name: str, context_length: int, *, prompt_cap: int = 0, out: int = 8_192, quantization="fp8",
        params=None) -> PricingSchedule:
    source = {"tag": tag, "endpoint_tag": tag, "provider_name": name, "quantization": quantization,
              "max_completion_tokens": out, "context_length": context_length, "status": 0}
    if prompt_cap:
        source["max_prompt_tokens"] = prompt_cap
    if params is not None:
        source["supported_parameters"] = params
    return PricingSchedule((0.5, 0.05, None, 2.0), source=source)


def _catalog() -> dict:
    return {"wafer/us": _ep("wafer/us", "Wafer", 1_048_576, out=65_536),
            "baidu/fp8": _ep("baidu/fp8", "Baidu", 131_072, prompt_cap=131_072)}


@pytest.fixture
def routed(tmp_path, monkeypatch):
    """Fixture storage, a cached endpoint catalog and a resolvable OpenRouter route; no network."""
    catalog = _catalog()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    monkeypatch.delenv("OUROBOROS_SETTINGS_SHA256", raising=False)
    monkeypatch.delenv("OUROBOROS_OR_PROVIDER", raising=False)
    monkeypatch.setattr("ouroboros.config.get_runtime_mode", lambda: "pro")
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: catalog)
    monkeypatch.setattr("ouroboros.pricing.read_openrouter_endpoint_catalog",
                        lambda *_a, **_k: (catalog, "2026-12-06T00:00:00+00:00"))
    monkeypatch.setattr("ouroboros.llm_routing.resolve_target",
                        lambda m, *_a, **_k: {"provider": "openrouter", "model": m.split("::")[-1],
                                              "provider_routing": None})
    monkeypatch.setattr("ouroboros.tools.control_models.cyber_pro", lambda _ctx: False)
    return SimpleNamespace(root=tmp_path, catalog=catalog)


def _work_ctx(root, **extra):
    return SimpleNamespace(drive_root=root, task_id="root1", task_metadata={"type": "user"},
                           active_model=ROUTE, active_use_local=False, work_route_options=None, **extra)


# --- A child's options follow its lane -------------------------------------------------------------------------

def test_child_route_options_inherit_by_default_opt_out_on_openrouter_and_refuse_elsewhere(routed):
    from ouroboros.tools.control_route_options import attach_subagent_route_options, child_serving_note

    ctx, base = _work_ctx(routed.root), {"subagent_id": "or-scout"}
    openrouter = {"kind": "api_model", "target_id": ROUTE}
    for fields in ({}, {"route_options": None}, {"route_options": ""}, {"route_options": "  "}):
        assert attach_subagent_route_options(ctx, fields, openrouter, dict(base)) == (base, "")  # inherits

    for asked in ({}, "{}"):
        opted, err = attach_subagent_route_options(ctx, {"route_options": asked}, openrouter, dict(base))
        assert err == "" and opted["route_options"] == {} and opted["route_options_route"] == ROUTE
        note = child_serving_note(opted)
        assert "drops only my standing serving choice for its route" in note
        assert "Settings, my human's words and host pins still bind" in note and "{}" in note

    chosen, err = attach_subagent_route_options(ctx, {"route_options": {"ignore": ["baidu"]}}, openrouter, dict(base))
    assert err == "" and chosen["route_options"] == {"ignore": ["baidu"]}
    assert "for this child alone" in child_serving_note(chosen) and "quantizations admitted=[fp8]" in child_serving_note(chosen)
    assert child_serving_note(base) == ""

    lane_refusal = "⚠️ no_serving_choice_on_lane: subagent route '{}' ({}) has no OpenRouter serving options."
    for other, said in (
            ({"kind": "agent_session", "target_id": "codex"},
             "⚠️ no_serving_choice_on_lane: route_options applies only to OpenRouter API-model subagents "
             "(agent_session / subscription rows have no OpenRouter serving options)."),
            ({"kind": "api_model", "target_id": "openai::gpt-5"}, lane_refusal.format("openai::gpt-5", "openai")),
            ({"kind": "api_model", "target_id": "qwen-light (local)"},  # dispatch runs this one locally
             lane_refusal.format("qwen-light (local)", "local"))):
        assert attach_subagent_route_options(ctx, {"route_options": {}}, other, dict(base)) == (base, "")  # no-op
        kept, refusal = attach_subagent_route_options(ctx, {"route_options": {"ignore": ["x"]}}, other, dict(base))
        assert kept == base and refusal == said


@pytest.mark.parametrize("target,lane", [("openai::gpt-5", "openai"), ("qwen-light (local)", "local")])
def test_child_options_refused_on_another_lane_queue_no_start(tmp_path, monkeypatch, target, lane):
    import ouroboros.safety as safety
    from ouroboros.tools import control
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setattr(control, "load_settings", lambda: {"OUROBOROS_SUBAGENTS": {"enabled": True, "items": [{
        "subagent_id": "direct", "recommended_use": "Inspect the assigned source.",
        "route": {"kind": "api_model", "target_id": target}}]}})
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path / "data")
    registry._ctx.task_id, registry._ctx.pending_events = "parent", []
    ask = {"subagent_id": "direct", "objective": "Inspect source.", "expected_output": "Findings."}

    refused = registry.execute_result("schedule_subagent", {**ask, "route_options": {"ignore": ["baidu"]}})
    assert (refused.status, refused.code, refused.meta.get("reason")) == ("error", "TOOL_ARG_ERROR", "invalid_route_options")
    assert refused.text == (f"⚠️ no_serving_choice_on_lane: subagent route '{target}' ({lane}) "
                            "has no OpenRouter serving options."), refused.text
    assert registry._ctx.pending_events == []  # refused before any start

    queued = registry.execute_result("schedule_subagent", {**ask, "route_options": {}})
    assert (queued.status, queued.code) == ("ok", "OK"), queued.text
    event, = [row for row in registry._ctx.pending_events if row["type"] == "schedule_subagent"]
    assert "route_options" not in event["configured_subagent"] and "Serving:" not in queued.text


# --- One work's options, one owner ----------------------------------------------------------------------------

def test_work_route_options_survive_x_y_x_checkpoint_legacy_and_copies():
    from ouroboros.serving_preferences import (
        WorkRouteOptions, restore_work_route_checkpoint, set_work_route_choice, work_route_checkpoint, work_route_state)
    from ouroboros.tools.tool_context import ToolContext

    other = "openrouter::deepseek/deepseek-v4.1-flash"
    basis = {"source": "chat", "quoted": "only wafer"}
    ctx = SimpleNamespace(work_route_options=None, task_metadata={})
    set_work_route_choice(ctx, ROUTE, {"only": ["wafer/us"]}, by="owner_words", basis=basis)
    set_work_route_choice(ctx, other, {"ignore": ["baidu"]})  # X -> Y
    back = work_route_state(ctx).choice(ROUTE)  # -> X
    assert (back.options, back.by, back.basis) == ({"only": ["wafer/us"]}, "owner_words", basis)
    assert work_route_state(ctx).choice(other).options == {"ignore": ["baidu"]}

    clone = copy.copy(ctx)  # a copied context shares nothing it can change
    set_work_route_choice(clone, ROUTE, {})
    assert work_route_state(ctx).choice(ROUTE).options == {"only": ["wafer/us"]}

    resumed = SimpleNamespace(work_route_options=None)
    rest = restore_work_route_checkpoint(resumed, {"work_route_options": work_route_checkpoint(ctx), "kept": 1})
    assert rest == {"kept": 1} and resumed.work_route_options == ctx.work_route_options  # Pause/Resume

    legacy = SimpleNamespace(work_route_options=None)
    restore_work_route_checkpoint(legacy, {"active_route_options": {"ignore": ["baidu"]},
                                           "active_route_options_route": ROUTE, "active_route_options_by": "owner_words"})
    old = legacy.work_route_options.choice(ROUTE)
    assert (old.options, old.by, old.basis) == ({"ignore": ["baidu"]}, "owner_words", None)  # no citation invented
    unrouted = SimpleNamespace(work_route_options=WorkRouteOptions())
    restore_work_route_checkpoint(unrouted, {"active_route_options": {"ignore": ["baidu"]}, "active_route_options_route": ""})
    assert unrouted.work_route_options is None  # a slot naming no route restores nothing

    child = SimpleNamespace(work_route_options=None, task_metadata={"configured_subagent": {
        "route_options": {"ignore": ["baidu"]}, "route_options_route": ROUTE}})
    assert work_route_state(child).choice(ROUTE).options == {"ignore": ["baidu"]}  # attached at its start
    set_work_route_choice(child, ROUTE, {})
    assert work_route_state(child).choice(ROUTE).options == {}  # its own choice over its parent's

    names = [f.name for f in dataclasses.fields(ToolContext)]
    assert names[-1] == "work_route_options" and not {"active_route_options", "active_route_options_route"} & set(names)


@pytest.fixture
def wait_card_posts(isolated, monkeypatch):
    """An ordinary lead's card and SDK over a synthetic peer with short prompts and no backoff delays."""
    import httpx

    from ouroboros import config, loop, loop_llm_call, model_wait, provider_connections, response_limits, route_choice, task_pacing
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.gateway import task_model_wait as card
    from ouroboros.llm import LLMClient
    from ouroboros.observability import read_call_payload
    from ouroboros.serving_preferences import set_work_route_choice
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.tools.registry import ToolRegistry
    from supervisor import queue as supervisor_queue
    from tests._context_fit_fixtures import _plan

    root, task_id = isolated, "attr-task"
    alpha, beta = "vendor/alpha", "vendor/beta"

    def run(*, named, switch, starts_at_alpha, transient=None, route_options=False):
        prefix = "openrouter@work" if named else "openrouter"
        a, b = f"{prefix}::{alpha}", f"{prefix}::{beta}"
        initial, replacement = (a, b) if starts_at_alpha else (b, a)
        key = "fixture-named" if named else "fixture-default"
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
        monkeypatch.setattr(config, "DATA_DIR", root)
        for name in ("OPENROUTER_API_KEY", "OUROBOROS_CONNECTIONS", "OUROBOROS_OR_PROVIDER",
                     "OUROBOROS_PROCESSING_PREFERENCE", "OUROBOROS_SETTINGS_SHA256", "OUROBOROS_TRANSIENT_RETRY_MAX"):
            monkeypatch.delenv(name, raising=False)
        path = saved_settings(
            monkeypatch, root, OUROBOROS_MODEL=initial, OUROBOROS_MODEL_FALLBACKS="", USE_LOCAL_MAIN=False,
            OPENROUTER_API_KEY="fixture-default", TOTAL_BUDGET=100,
            OUROBOROS_CONNECTIONS=[{"kind": "openrouter", "name": "work", "api_key": "fixture-named"}],
            OUROBOROS_MODEL_PROCESSING_PREFERENCES={"main": "fast"},
        )
        document = json.loads(path.read_text(encoding="utf-8"))
        revisions = provider_connections.plan_connection_revisions(None, {}, document)
        path.write_text(config.serialize_settings(document), encoding="utf-8")
        provider_connections.record_connection_revisions(document, revisions["after"])
        revision = provider_connections.live_connection_account(a)
        assert revision.startswith(f"api:{prefix}#")

        posts, presses = [], []
        statuses = iter((401, transient, 200) if transient else (401, 200))

        def provider(request):
            if request.method != "POST":  # no vendor metadata is required to send these synthetic routes
                return httpx.Response(404)
            assert (request.url.host, request.url.path, request.headers["authorization"]) == (
                "openrouter.ai", "/api/v1/chat/completions", f"Bearer {key}")
            body = json.loads(request.content)
            posts.append((body["model"], (body.get("provider") or {}).get("only"), body.get("service_tier"),
                          body.get("max_tokens", body.get("max_completion_tokens"))))
            status = next(statuses)
            if status in (401, "raised"):
                code = 401 if status == 401 else 500
                return httpx.Response(code, json={"error": {"message": "Fixture refusal", "code": code}})
            reply = completion(model=body["model"])
            if status == "returned":
                reply["choices"][0]["message"]["content"] = ""
            return httpx.Response(200, json=reply)

        watch = route_choice.wait_watch_change

        def choose(waiter, state, **watch_options):
            if presses:
                return watch(waiter, state, **watch_options)
            waiting, = (row for row in waiter.read_rows().values() if row["state"] == "waiting")
            status, answer = asyncio.run(card.answer_model_wait_decision(root, {
                "request_id": "wire-choice", "decision_id": f"model_wait:{task_id}:{waiting['wait_id']}",
                "revision": waiting["revision"], "action": "switch" if switch else "retry",
                **({"model": replacement, "use_local": False, "credential_profile_id": ""} if switch else {}),
            }))
            presses.append((len(posts), waiting["role"], waiting.get("refusal_code"), waiting["model"], status, answer))
            assert status == 202, answer  # stop this wait if the decision was rejected
            return watch(waiter, state, **watch_options)

        def nonstream(model, **options):
            return {**wire_options(model, **options), "stream": False}

        def fit_plan(plan, *_a, model, model_role=None, **_k):
            if plan is None:
                return None, "max"
            # Seed only the route evidence; the round still measures the prepared messages and validates the wire.
            total = WindowLimit(plan.window_tokens, "total", "provider_metadata")
            output = WindowLimit(131_072, "output", "provider_metadata") if model == a else None
            evidence = WindowRecord(model, total=total, output=output, declared=(total,))
            return dataclasses.replace(plan, model=model, model_role=model_role or plan.model_role,
                                       route_fp=model, window_record=evidence), "max"

        wire_options = task_pacing.main_loop_wire_options
        _socket_wire(monkeypatch, provider)
        monkeypatch.setattr(task_pacing, "main_loop_wire_options", nonstream)
        monkeypatch.setattr(loop_llm_call, "main_loop_wire_options", nonstream)
        monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_k: True)
        monkeypatch.setattr(loop, "_server_web_allowed_by_task", lambda _ctx: False)
        monkeypatch.setattr(loop, "_rebind_context_fit_plan", fit_plan)
        if transient:
            # Either route can carry a larger send if asked. Only alpha has the proof in its logical fit to ask.
            monkeypatch.setattr(response_limits, "response_limit_for_target", lambda *_a, **_k:
                                response_limits.ResponseLimit(131_072, "confirmed", "owner_ack"))
        monkeypatch.setattr(route_choice, "wait_watch_change", choose)
        task = {"id": task_id, "_attempt": 1, "drive_root": str(root)}
        monkeypatch.setattr(card, "_live_task", lambda _id: task)
        monkeypatch.setattr(supervisor_queue, "_task_drive_for_task", lambda *_: root)
        # The loop reads this carrier from the work record before its first send, not just from admission memory.
        metadata = {"lead": {"source": "room", "model": initial, "use_local": False},
                    "processing": {"source": "room", "tier": "ultrafast", "route": [a, False, ""],
                                   "connection": revision}}
        write_task_result(root, task_id, "running", metadata=metadata)
        tools = ToolRegistry(repo_dir=root, drive_root=root)
        tools._ctx.task_metadata = metadata
        if transient:
            # The fit plan's role takes precedence over metadata.lead in dispatch.
            tools._ctx.context_fit_plan, _ = fit_plan(dataclasses.replace(_plan(preferred="max"), provider="openrouter"),
                                                      model=initial, model_role="lead")
        route_choice.bind_task_route(tools._ctx, tools._ctx.task_metadata, presence=False)
        if route_options:
            for route, only in ((a, "wafer/us"), (b, "baidu/fp8")):
                set_work_route_choice(tools._ctx, route, {"only": [only]}, by="owner_words",
                                      basis={"source": "chat", "quoted": f"Use only {only} on {route}"})

        with model_wait.task_model_wait_scope(task=task, drive_root=root, event_queue=None,
                                              worker_slot_held=False, owner_control=lambda: "") as waiter:
            waiter.tool_context = tools._ctx
            tools._ctx.model_wait_context = waiter
            text, usage, _ = loop.run_llm_loop(
                messages=[{"role": "user", "content": "Answer this task."}], tools=tools, llm=LLMClient(),
                drive_logs=root / "logs", emit_progress=lambda *_a, **_k: None, incoming_messages=queue.Queue(),
                task_id=task_id, drive_root=root)
        # A fixture assertion inside the retry loop can itself be retried. Check the observation from outside it.
        assert len(presses) == 1, (presses, posts)
        assert presses[0][:-1] == (1, "lead", "api_key_auth", initial, 202), presses
        resolved, = load_task_result(root, task_id, strict=True)["model_waits"].values()
        assert (resolved.get("applied_request_id"), resolved.get("resolution")) == (
            "wire-choice", "model_switched" if switch else "retry_requested"), (resolved, posts)
        assert text == "done"
        if transient:
            sent = usage["llm_call_refs"][-1]
            _, request, _ = read_call_payload(root, task_id=task_id, call_id=f"{sent['llm_call_id']}_request")
            assert (request["model"], request["max_tokens"]) == (replacement, posts[-1][3])
        return posts

    return run


@pytest.mark.parametrize(("named", "switch"), [(False, True), (True, True), (True, False)],
                         ids=["default-switch", "named-switch", "named-retry"])
def test_wait_card_applies_the_work_route_on_the_first_replacement_post(wait_card_posts, named, switch):
    posts = wait_card_posts(named=named, switch=switch, starts_at_alpha=False, route_options=True)
    assert [(model, only) for model, only, _tier, _reply in posts] == [
        ("vendor/beta", ["baidu/fp8"]), ("vendor/alpha", ["wafer/us"]) if switch else ("vendor/beta", ["baidu/fp8"]),
    ]


@pytest.mark.parametrize("transient", ["raised", "returned"])
@pytest.mark.parametrize("starts_at_alpha", [True, False], ids=["away-from-confirmed", "towards-confirmed"])
def test_switch_keeps_the_replacement_tier_on_inline_retry(wait_card_posts, starts_at_alpha, transient):
    posts = wait_card_posts(named=True, switch=True, starts_at_alpha=starts_at_alpha, transient=transient,
                            route_options=True)
    a = ("vendor/alpha", ["wafer/us"], "ultrafast", 131_072)
    b = ("vendor/beta", ["baidu/fp8"], None, 65_536)  # lead's ordinary default, not Main's Fast
    assert posts == ([a, b, b] if starts_at_alpha else [b, a, a])


# --- A switch saves options only on its own applied outcome --------------------------------------------------

@pytest.mark.parametrize("state", ["applied", "requested", "refused", "partial"])
def test_cited_switch_saves_route_options_only_when_applied(routed, monkeypatch, state):
    from ouroboros.serving_preferences import work_route_state
    from ouroboros.tools.control_models import SwitchOutcome
    from ouroboros.tools.control_route_options import run_cited_switch_with_route_options

    monkeypatch.setattr("ouroboros.owner_words.cited_owner_basis",
                        lambda *_a, **_k: ({"source": "chat", "quoted": "only wafer"}, ""))
    ctx = _work_ctx(routed.root)

    def switch(_ctx, **_kw):
        if state == "partial":  # the catalog changes after the preflight: the options no longer compose
            routed.catalog.pop("wafer/us")
        outcome = {"applied": "applied", "partial": "applied", "requested": "requested", "refused": "refused"}[state]
        return SwitchOutcome(f"model {outcome}", outcome, *((ROUTE, False) if outcome != "refused" else ()))

    out = run_cited_switch_with_route_options(
        ctx, cited_switch=switch, refuse=lambda _c, text: f"REFUSED: {text}", model=ROUTE, owner_words="only wafer",
        scope="work", project_id="", effort="", model_as_typed=False,
        ro_kw={"route_options": {"only": ["wafer/us"]}, "route_scope": "work", "route": "", "why": ""})
    saved = work_route_state(ctx).choice(ROUTE)
    if state == "applied":
        assert "OK (route_options)" in out and saved.options == {"only": ["wafer/us"]} and saved.by == "owner_words"
        return
    assert saved is None and "OK (route_options)" not in out
    assert {"requested": "route_options not saved: the model change is requested, not yet applied",
            "refused": "route_options not saved: the model choice did not apply",
            "partial": "the model choice above stands"}[state] in out


# --- The send's composition -----------------------------------------------------------------------------------

def test_owner_words_conflict_keeps_every_compatible_key():
    from ouroboros.openrouter_routing import compose_openrouter_routing_for_dispatch

    composed = compose_openrouter_routing_for_dispatch(
        route_model=ROUTE, route_key=ROUTE, host_pins={}, owner_floor={"only": ["wafer/us"]},
        owner_words_options={"only": ["baidu/fp8"], "zdr": True}, standing_options=None, work_options=None,
        cyber_pro=False)
    assert composed.provider == {"only": ["wafer/us"], "zdr": True}
    assert composed.provenance["zdr"] == "owner_words" and composed.provenance["_dropped_keys"] == "only"
    assert composed.provenance["_dropped_layer"] == "owner_words" and composed.provenance["_drop_code"]


def test_stripped_retry_keeps_the_attempts_own_selection(routed):
    from ouroboros.llm import LLMClient
    from ouroboros.serving_preferences import save_serving_preference

    sealed = [{"role": "assistant", "content": "hi", "reasoning_details": [{"type": "reasoning.encrypted", "data": "x"}]}]
    sent = {"model": "z-ai/glm-5.3", "messages": sealed,
            "extra_body": {"provider": {"only": ["wafer/us"], "allow_fallbacks": False}}}
    target = {"provider": "openrouter", "supports_openrouter_extensions": True}
    # A concurrent standing edit after the send never relaxes what the attempt itself asked.
    save_serving_preference(ROUTE, {"allow_fallbacks": True}, by="mind", drive_root=routed.root)
    for held, kept in (("owner_words+host_pin", True), ("mind_work+host_pin", True), ("", True), ("host_pin", False)):
        target["_routing_provenance"] = {"only": "owner_words", **({"allow_fallbacks": held} if held else {})}
        retry = LLMClient()._reroute_same_model_kwargs(target, copy.deepcopy(sent))
        assert ("allow_fallbacks" in retry["extra_body"]["provider"]) is kept, held
        assert retry["extra_body"]["provider"]["only"] == ["wafer/us"]


_TARGET = {"provider": "openrouter", "resolved_model": "z-ai/glm-5.3", "usage_model": "z-ai/glm-5.3",
           "base_url": "https://openrouter.ai/api/v1", "processing_preference": ""}


def _send(target, messages, *, reply=8_192, tools=(), parameters=frozenset()):
    from ouroboros.llm_routing import openrouter_chat_routing

    sent = {"parameters": frozenset(parameters)} if parameters else {}
    routing = openrouter_chat_routing(target, messages, tools=list(tools), reply_tokens=reply, **sent)
    return routing, target["_routing_provenance"]


def _tokens(count):
    return [{"role": "user", "content": "x" * (4 * count)}]


def test_a_mind_narrowing_yields_only_where_it_serves_the_request_worse_than_the_owners_route(routed, monkeypatch):
    """The reply compared is the one the owner's route offers this input, the route's own ceiling included: 131k/8k
    beside 1M/64k keeps a 4,096 reply and yields 32,768 or an 858k input; two pools capped at 32,768 under a nominal
    65,536 keep the choice while it holds the input and that reply."""
    from ouroboros.capability_evidence import canonical_evidence_root
    from ouroboros.llm_routing import with_work_route_options
    from ouroboros.response_limits import record_response_ack
    from ouroboros.serving_preferences import save_serving_preference

    with with_work_route_options({"only": ["baidu/fp8"]}, route=ROUTE, by="mind"):
        assert _send(dict(_TARGET), _tokens(300), reply=4_096)[0] == {"only": ["baidu/fp8"]}  # it serves 4,096
        assert _send(dict(_TARGET), [], reply=65_536)[0] == {"only": ["baidu/fp8"]}  # a projection: no check
        routing, prov = _send(dict(_TARGET), _tokens(300), reply=32_768)  # a child's first send: 8,192 < 32,768
        assert routing == {} and prov["_dropped_layer"] == "work" and prov["_drop_code"] == "pool_window_too_small"
        assert "at most 8,192 reply tokens" in prov["_drop_message"] and "carries 32,768" in prov["_drop_message"]
        routing, prov = _send(dict(_TARGET), _tokens(858_000))  # 858k cannot fit baidu's 131k: the input stays intact
        assert routing == {} and "no reply tokens" in prov["_drop_message"]

        record_response_ack(canonical_evidence_root(), provider="openrouter", model="z-ai/glm-5.3",
                            max_output_tokens=4_096)  # the owner's cap is the comparison: 4,096 fits baidu
        assert _send(dict(_TARGET), _tokens(300), reply=65_536)[0] == {"only": ["baidu/fp8"]}
        record_response_ack(canonical_evidence_root(), provider="openrouter", model="z-ai/glm-5.3",
                            max_output_tokens=0)

        capped = {"wafer/us": _ep("wafer/us", "Wafer", 1_048_576, out=32_768),
                  "baidu/fp8": _ep("baidu/fp8", "Baidu", 131_072, out=32_768)}
        monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: capped)
        assert _send(dict(_TARGET), _tokens(90_000), reply=65_536)[0] == {"only": ["baidu/fp8"]}  # 32,768 both
        assert _send(dict(_TARGET), _tokens(120_000), reply=65_536)[0] == {}  # baidu's room left: 11,072

        for unknown in (PartialEndpointCatalog(rows=_catalog()), {}):  # an incomplete or unread pool proves nothing
            monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, _u=unknown, **_k: _u)
            assert _send(dict(_TARGET), _tokens(858_000))[0] == {"only": ["baidu/fp8"]}
        withdrawn = {"wafer/us": _ep("wafer/us", "Wafer", 1_048_576, out=65_536),
                     "relace/us": _ep("relace/us", "Relace", 262_144)}  # a complete refresh without baidu
        monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: withdrawn)
        routing, prov = _send(dict(_TARGET), _tokens(300), reply=4_096)
        assert routing == {} and prov["_drop_code"] == "empty_provider_pool"
        monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: routed.catalog)

    save_serving_preference(ROUTE, {"only": ["baidu/fp8"]}, by="owner_words", owner_words="only baidu",
                            drive_root=routed.root)
    routing, prov = _send(dict(_TARGET), _tokens(858_000))
    assert routing == {"only": ["baidu/fp8"]} and "_dropped_layer" not in prov  # owner words never yield


def test_require_parameters_admits_by_the_fields_a_send_carries(routed, monkeypatch):
    """A text-only endpoint cannot serve a send with tools under ``require_parameters``; a text send it can; an
    endpoint without a catalogued list stays possible."""
    from ouroboros.llm_routing import with_work_route_options

    catalog = {"small/tools": _ep("small/tools", "Small", 131_072, out=65_536, params=["tools", "max_tokens"]),
               "wide/text": _ep("wide/text", "Wide", 1_048_576, out=65_536, params=["max_tokens"]),
               "wide/tools": _ep("wide/tools", "Broad", 1_048_576, out=65_536, params=["tools", "max_tokens"])}
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: catalog)
    target = {**_TARGET, "provider_routing": {"require_parameters": True}}
    with with_work_route_options({"only": ["small/tools", "wide/text"]}, route=ROUTE, by="mind"):
        routing, prov = _send(dict(target), _tokens(200_000), tools=[{"type": "function"}], parameters={"tools"})
        assert "only" not in routing and prov["_drop_code"] == "pool_window_too_small"  # wide/text takes no tools
        assert _send(dict(target), _tokens(200_000))[0]["only"] == ["small/tools", "wide/text"]  # a text send
        catalog["wide/text"].source.pop("supported_parameters")  # unknown support: it may serve
        assert _send(dict(target), _tokens(200_000), parameters={"tools"})[0]["only"] == ["small/tools", "wide/text"]


@pytest.mark.parametrize("lacks", ["reasoning", "temperature", "nothing", "no_list", "dropped"])
def test_require_parameters_matches_the_reasoning_and_temperature_a_send_carries(routed, isolated, monkeypatch, lacks):
    """Through the real kwargs builder and the chat driver, under the owner's ``require_parameters``: a mind's pin to
    an endpoint whose catalogued list omits the reasoning object or the temperature this send carries yields to the
    owner's route, which still sends both; an endpoint listing both, or listing nothing, keeps the pin, and so does
    one without temperature when the model's own metadata drops that field from the wire."""
    from ouroboros.llm import LLMClient
    from ouroboros.llm_routing import with_work_route_options
    from ouroboros.request_wire_recovery import request_wire_call_scope

    every = ["include_reasoning", "max_tokens", "reasoning", "temperature"]
    listed = {"reasoning": ["max_tokens", "temperature"], "temperature": every[:3], "nothing": every, "no_list": None,
              "dropped": every[:3]}[lacks]
    routed.catalog.clear()
    routed.catalog.update({"pinned/fp8": _ep("pinned/fp8", "Pinned", 1_048_576, out=65_536, params=listed),
                           "other/fp8": _ep("other/fp8", "Other", 1_048_576, out=65_536, params=every)})
    if lacks == "dropped":  # the model's own metadata states no temperature: the send drops the field
        monkeypatch.setattr(LLMClient, "_get_supported_parameters", lambda *_a, **_k: set(every[:3]))
    target = {**_TARGET, "supports_openrouter_extensions": True, "supports_generation_cost": False,
              "api_key": "fixture", "provider_routing": {"require_parameters": True}}
    sent = []
    with request_wire_call_scope(), with_work_route_options({"only": ["pinned/fp8"]}, route=ROUTE, by="mind"):
        kwargs = LLMClient()._build_remote_kwargs(target, _tokens(300), "high", 4_096, "auto", 0.45, None,
                                                  skip_capability_fetch=lacks != "dropped")
        run_driver(lambda **wire: sent.append(copy.deepcopy(wire)) or completion(), kwargs, target)
    (wire,) = sent
    provider = wire["extra_body"]["provider"]
    assert provider["require_parameters"] is True and wire["extra_body"]["reasoning"]["effort"] == "high"
    assert wire.get("temperature") == (None if lacks == "dropped" else 0.45)
    if lacks in ("reasoning", "temperature"):
        assert "only" not in provider and target["_routing_provenance"]["_drop_code"] == "empty_provider_pool"
    else:
        assert provider["only"] == ["pinned/fp8"] and "_dropped_layer" not in target["_routing_provenance"]


def test_a_quantization_level_admits_its_documented_variants_and_an_unstated_format_is_no_exclusion(routed, monkeypatch):
    """OpenRouter's ``fp8`` admits ``mxfp8`` (``fp4``: ``mxfp4``/``nvfp4``); a pool whose every catalogued format is
    excluded is known empty; an endpoint stating no format may still serve, so its pool is not."""
    from ouroboros.llm_routing import with_work_route_options

    catalog = {"wide/mx": _ep("wide/mx", "Mx", 1_048_576, out=65_536, quantization="mxfp8"),
               "narrow/fp8": _ep("narrow/fp8", "Narrow", 131_072), "plain/bf16": _ep("plain/bf16", "Plain", 262_144,
                                                                                   quantization="bf16")}
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: catalog)
    with with_work_route_options({"quantizations": ["fp8"]}, route=ROUTE, by="mind"):
        assert _send(dict(_TARGET), _tokens(858_000))[0] == {"quantizations": ["fp8"]}  # fp8 admits mxfp8
    with with_work_route_options({"quantizations": ["int4"]}, route=ROUTE, by="mind"):
        assert _send(dict(_TARGET), _tokens(300))[1]["_drop_code"] == "empty_provider_pool"
        catalog["plain/bf16"].source["quantization"] = None  # unstated: its exclusion is unproven
        assert _send(dict(_TARGET), _tokens(300))[0] == {"quantizations": ["int4"]}


def test_a_drop_names_the_cause_of_the_layer_it_sets_aside(routed):
    """A work layer that does not compose, then a standing one that yields for the window: the standing layer's drop
    says the window, never the work layer's conflict."""
    from ouroboros.openrouter_routing import compose_openrouter_routing_for_dispatch

    composed = compose_openrouter_routing_for_dispatch(
        route_model=ROUTE, route_key=ROUTE, host_pins={}, owner_floor={"ignore": ["relace"]},
        owner_words_options=None, standing_options={"only": ["baidu/fp8"]}, work_options={"only": ["relace"]},
        cyber_pro=False, request_input=lambda: 858_000, reply_tokens=8_192)
    assert composed.provider == {"ignore": ["relace"]}
    assert (composed.provenance["_dropped_layer"], composed.provenance["_drop_code"]) == ("standing", "pool_window_too_small")


def test_settings_keep_their_pin_through_an_owner_words_conflict(routed):
    """Stale owner words that conflict with Settings leave Settings' ``allow_fallbacks: false`` theirs beside the
    sealed-reasoning pin, so a stripped retry keeps it."""
    from ouroboros.llm import LLMClient
    from ouroboros.serving_preferences import save_serving_preference

    save_serving_preference(ROUTE, {"only": ["baidu/fp8"]}, by="owner_words", owner_words="only baidu",
                            drive_root=routed.root)
    sealed = [{"role": "assistant", "content": "hi", "reasoning_details": [{"type": "reasoning.encrypted", "data": "x"}]}]
    target = {**_TARGET, "provider_routing": {"order": ["wafer"], "allow_fallbacks": False},
              "supports_openrouter_extensions": True}
    routing, prov = _send(target, sealed)
    assert routing == {"order": ["wafer"], "allow_fallbacks": False} and prov["_dropped_layer"] == "owner_words"
    assert prov["allow_fallbacks"] == "owner_settings+host_pin"
    sent = {"model": "z-ai/glm-5.3", "messages": sealed, "extra_body": {"provider": dict(routing)}}
    retry = LLMClient()._reroute_same_model_kwargs(target, copy.deepcopy(sent))
    assert retry["extra_body"]["provider"]["allow_fallbacks"] is False


@pytest.mark.parametrize("mind", [{"standing": {"only": ["baidu/fp8"]}}, {"work": {"only": ["baidu/fp8"]}},
                                  {"standing": {"only": ["baidu/fp8"]}, "work": {}}])
def test_a_planned_reply_budget_reads_the_owners_route_never_a_droppable_mind_layer(routed, mind):
    """Main's response limit (``probe_response_limit``), a reviewer's or helper's allowance (``response_allowance``,
    ``_out_budget``) and the first child send's reply are planned before a transcript: the mind's layer may yield at
    that send, so none of them is cut to its pool's 8,192 (the owner's route offers 65,536 there)."""
    from contextlib import nullcontext

    from ouroboros.llm_routing import with_work_route_options
    from ouroboros.response_limits import probe_response_limit, response_allowance
    from ouroboros.serving_preferences import save_serving_preference

    if "standing" in mind:
        save_serving_preference(ROUTE, mind["standing"], by="mind", drive_root=routed.root)
    scope = with_work_route_options(mind["work"], route=ROUTE, by="mind") if "work" in mind else nullcontext()
    with scope:
        assert response_allowance(ROUTE, 65_536) == 65_536
        route = {"provider": "openrouter", "model": "z-ai/glm-5.3", "options": None, "allow_fetch": False,
                 "base_url": ""}
        limit = probe_response_limit(routed.root, SimpleNamespace(account_fingerprint=""), route)
        assert limit.max_output_tokens != 8_192 and limit.source != "openrouter_endpoints"


def test_the_first_send_carries_the_reply_its_owners_route_offers(routed):
    """Through the real kwargs builder and the wire's reply bound: a 65,536 request beside a narrow 8,192 pool goes to
    the owner's route with its whole reply; a 4,096 one keeps the mind's pool and its own size. Main's send counts its
    input at the density its fit measured: 70k estimated tokens at 2.0 do not fit baidu's 131k."""
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import bound_reply_allowance
    from ouroboros.physical_attempt_context import PhysicalAttemptContext
    from ouroboros.serving_preferences import save_serving_preference
    from ouroboros.usage_accounting import bind_physical_attempt_context

    save_serving_preference(ROUTE, {"only": ["baidu/fp8"]}, by="mind", drive_root=routed.root)
    target = {**_TARGET, "supports_openrouter_extensions": True, "api_key": "fixture"}

    def send(messages, asked):
        kwargs = LLMClient()._build_remote_kwargs(dict(target), messages, "high", asked, "auto", None, None,
                                                  skip_capability_fetch=True)
        return (kwargs.get("extra_body") or {}).get("provider"), bound_reply_allowance(dict(target), kwargs)["max_tokens"]

    assert send(_tokens(300), 65_536) == (None, 65_536)
    assert send(_tokens(300), 4_096) == ({"only": ["baidu/fp8"]}, 4_096)
    main = PhysicalAttemptContext(
        profile="owner_max", rendered_mode="max", measurement_basis="fresh_route_usage", route_fp="fp",
        round_id="exec:round:1", target_total_tokens=None, capacity_total_tokens=1_048_576, context_target_miss=False,
        automatic_pass_used=False, measurement_density=2.0)
    with bind_physical_attempt_context(main):
        assert send(_tokens(300), 65_536) == (None, 65_536)
        assert send(_tokens(70_000), 4_096) == (None, 4_096)
    assert send(_tokens(70_000), 4_096) == ({"only": ["baidu/fp8"]}, 4_096)  # the same request, estimated alone


@pytest.mark.parametrize("case", ["mixed", "fitting", "helper", "owner_cap"])
def test_a_mind_pool_never_cuts_the_reply_main_proves_on_the_owners_route(routed, monkeypatch, case):
    """Through the real kwargs builder and the wire's reply bound, Main's attempt context bound: a mind's hard pin to
    a 65,536 and a 131,072 endpoint proves Main only 65,536, so it yields and the send keeps the 131,072 the owner's
    route proves; a pin to the 131,072 endpoint, a helper's send (its route ceiling: 131,072) and an owner's cap of
    65,536 keep the choice, and that cap is never raised."""
    from contextlib import nullcontext

    from ouroboros import response_limits
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import bound_reply_allowance
    from ouroboros.llm_routing import with_work_route_options
    from ouroboros.physical_attempt_context import PhysicalAttemptContext
    from ouroboros.usage_accounting import bind_physical_attempt_context
    from ouroboros.utils import utc_now_iso

    at = utc_now_iso()
    total = WindowLimit(1_048_576, "total", "provider_metadata", at)
    main = PhysicalAttemptContext(
        profile="owner_max", rendered_mode="max", measurement_basis="fresh_route_usage", route_fp="fp",
        round_id="exec:round:1", target_total_tokens=None, capacity_total_tokens=1_048_576, context_target_miss=False,
        automatic_pass_used=False, measurement_density=1.0, window_record=WindowRecord(
            "fp", total=total, output=WindowLimit(131_072, "output", "provider_metadata", at), reserve=65_536,
            declared=(total,)))
    owner = case == "owner_cap"
    limit = response_limits.ResponseLimit(65_536 if owner else 131_072, "confirmed",
                                          "owner_ack" if owner else "openrouter_catalog max_completion_tokens", at)
    monkeypatch.setattr(response_limits, "response_limit_for_target", lambda *_a, **_k: limit)
    routed.catalog.clear()
    routed.catalog.update({tag: _ep(tag, tag, 1_048_576, out=out)
                           for tag, out in (("cap64", 65_536), ("cap128", 131_072))})
    pin = ["cap128"] if case == "fitting" else ["cap128", "cap64"]  # as the composed ``only`` lists them

    def send(options):
        target = {**_TARGET, "supports_openrouter_extensions": True, "supports_generation_cost": False,
                  "api_key": "fixture"}
        bound = nullcontext() if case == "helper" else bind_physical_attempt_context(main)
        with bound, with_work_route_options(options, route=ROUTE, by="mind"):
            kwargs = LLMClient()._build_remote_kwargs(target, _tokens(300), "high", 131_072, "auto", None, None,
                                                      skip_capability_fetch=True)
            sent = bound_reply_allowance(target, kwargs)
        return ((sent.get("extra_body") or {}).get("provider") or {}).get("only"), sent["max_tokens"], target

    only, reply, _ = send({})
    assert (only, reply) == (None, 65_536 if owner else 131_072)
    only, kept, target = send({"only": pin, "allow_fallbacks": False})
    assert kept == reply and only == (None if case == "mixed" else pin)
    assert target["_routing_provenance"].get("_drop_code") == ("pool_window_too_small" if case == "mixed" else None)


def test_a_send_keeps_its_own_routing_record_through_the_reads_planned_inside_it(routed, isolated):
    """Through the real kwargs builder and the chat driver, whose helper window probe reads a planned ceiling inside
    the send: the attempt whose mind pool yielded seals what was set aside and why (``route_drop``) in its own
    candidate, one that keeps the pool records none, and the pin a reasoning-strip retry may relax stays named."""
    from ouroboros import observability
    from ouroboros.llm import LLMClient
    from ouroboros.serving_preferences import save_serving_preference

    save_serving_preference(ROUTE, {"only": ["baidu/fp8"]}, by="mind", drive_root=routed.root)
    sealed = [{"role": "assistant", "content": "hi", "reasoning_details": [{"type": "reasoning.encrypted", "data": "x"}]},
              {"role": "user", "content": "go on"}]
    seen = []
    for messages, asked in ((_tokens(300), 65_536), (_tokens(300), 4_096), (sealed, 4_096)):
        target = {**_TARGET, "supports_openrouter_extensions": True, "supports_generation_cost": False,
                  "api_key": "fixture"}
        kwargs = LLMClient()._build_remote_kwargs(target, messages, "high", asked, "auto", None, None,
                                                  skip_capability_fetch=True)
        run_driver(lambda **_k: completion(), kwargs, target)
        ref = rows(routed.root)[-1]["candidate_manifest_ref"]
        seen.append((observability.read_call_manifest_ref(routed.root, ref, task_id="attr-task").get("route_drop"),
                     target["_routing_provenance"]))
    (drop, _), (kept, _), (_, pinned) = seen
    assert (drop["dropped_layer"], drop["drop_code"]) == ("standing", "pool_window_too_small")
    assert "at most 8,192 reply tokens" in drop["drop_message"] and kept is None
    assert pinned == {"only": "mind_standing", "allow_fallbacks": "host_pin"}
