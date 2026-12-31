"""The voice contract (PluginAPI 2.3): provider catalogs, route facts, call configuration, registration."""
from __future__ import annotations

import asyncio
import importlib.util
import pathlib
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from ouroboros import extension_plugin_api as plugin_api_impl
from ouroboros.contracts.live_conversation import CallTool, LiveConfig, LiveOptions
from ouroboros.contracts.realtime import (CatalogModel, CatalogVoice, ProviderCatalog, RealtimeRoute,
                                          RealtimeSetupError, RouteFacts)

REPO = pathlib.Path(__file__).resolve().parents[1]
ROUTE = RealtimeRoute("test_realtime", "wss://example.invalid/live", "test::")


def _model(model_id="m1", **kwargs):
    return CatalogModel(model_id, model_id.upper(), RouteFacts(conversation_window_tokens=90_000), **kwargs)


def test_route_facts_keep_the_reserve_inside_the_window_and_unknown_as_none():
    facts = RouteFacts(conversation_window_tokens=90_000, accepted_input_tokens=231_828, working_reserve_tokens=10_000)
    assert facts.conversation_window_tokens == 90_000
    assert RouteFacts().conversation_window_tokens is None  # unknown stays unknown
    with pytest.raises(RealtimeSetupError):
        RouteFacts(conversation_window_tokens=10_000, working_reserve_tokens=10_000)
    with pytest.raises(RealtimeSetupError):
        RouteFacts(conversation_window_tokens=0)
    with pytest.raises(RealtimeSetupError):
        RouteFacts(basis="o200k")  # no tokenizer in the runtime: provider or estimator units only


def test_catalog_model_pairs_thinking_levels_with_the_knob_and_notes_only_unhonoured_knobs():
    assert _model(thinking_levels=("low", "high"), honours=frozenset({"thinking"})).thinking_levels == ("low", "high")
    with pytest.raises(RealtimeSetupError):
        _model(thinking_levels=("low",))
    with pytest.raises(RealtimeSetupError):
        _model(honours=frozenset({"thinking"}))
    with pytest.raises(RealtimeSetupError):
        _model(honours=frozenset({"pause"}), notes=(("pause", "Not here."),))
    with pytest.raises(RealtimeSetupError):
        _model(honours=frozenset({"teleport"}))
    with pytest.raises(RealtimeSetupError):
        _model(voices=(CatalogVoice("eve"), CatalogVoice("eve")))
    assert _model(notes=(("pause", "The engine decides."),)).note("pause") == "The engine decides."


def test_provider_catalog_has_one_default_and_refuses_unknown_models():
    catalog = ProviderCatalog("Test", (_model("a", default=True), _model("b")), ("TEST_API_KEY",))
    assert catalog.model("").id == "a"
    assert catalog.model("b").id == "b"
    with pytest.raises(RealtimeSetupError) as refused:
        catalog.model("c")
    assert refused.value.code == "model_unavailable"
    with pytest.raises(RealtimeSetupError):
        ProviderCatalog("Test", (_model("a"), _model("b")), ("TEST_API_KEY",))
    with pytest.raises(RealtimeSetupError):
        ProviderCatalog("Test", (_model("a", default=True), _model("b", default=True)), ("TEST_API_KEY",))
    with pytest.raises(RealtimeSetupError):
        ProviderCatalog("Test", (_model("a", default=True),), ())


def test_live_config_has_no_cap_or_reserve_and_validates_choices():
    config = LiveConfig(enabled=True, provider="gemini_live:gemini", pause="long", interruptions=False)
    assert config.pause == "long" and not hasattr(config, "max_seconds") and not hasattr(config, "reservation_usd")
    with pytest.raises(RealtimeSetupError):
        LiveConfig(enabled=True)
    with pytest.raises(RealtimeSetupError):
        LiveConfig(pause="forever")
    with pytest.raises(RealtimeSetupError):
        LiveConfig(enabled="yes", provider="x:y")
    assert LiveOptions(languages=("ru-RU", "en-US")).languages == ("ru-RU", "en-US")
    with pytest.raises(RealtimeSetupError):
        LiveOptions(languages=["ru-RU"])
    with pytest.raises(RealtimeSetupError):
        LiveOptions(model_output_bound_tokens=0)


def _api(tmp_path, monkeypatch, *permissions):
    monkeypatch.delenv("OUROBOROS_EXTENSION_PROCESS_CHILD", raising=False)
    config = plugin_api_impl._PluginAPIConfig(skill_name="sk", permissions=permissions, env_allowlist=(),
                                              state_dir=tmp_path, settings_reader=lambda: {})
    return plugin_api_impl.PluginAPIImpl(config)


def test_provider_registration_requires_a_typed_catalog(tmp_path, monkeypatch):
    api = _api(tmp_path, monkeypatch, "realtime_provider")
    catalog = ProviderCatalog("Test", (_model("a", default=True),), ("TEST_API_KEY",))
    with pytest.raises(plugin_api_impl.ExtensionRegistrationError):
        api.register_realtime_provider("voice", route=ROUTE, session=lambda *a, **k: None, catalog={"models": []})
    api.register_realtime_provider("voice", route=ROUTE, session=lambda *a, **k: None, catalog=catalog)
    assert api._staged.realtime_providers["sk:voice"]["catalog"] is catalog
    assert "handler" not in api._staged.realtime_providers["sk:voice"]


def test_feature_registration_takes_async_call_tools_with_unique_names(tmp_path, monkeypatch):
    async def run(host):
        return None

    async def end(host, arguments):
        return ""

    api = _api(tmp_path, monkeypatch, "live_conversation")
    tool = CallTool("end_call", "End the call.", {"type": "object", "properties": {}}, end, silent=True)
    with pytest.raises(plugin_api_impl.ExtensionRegistrationError):
        api.register_live_conversation("call", run, configure=LiveConfig, call_tools=({"name": "end_call"},))
    with pytest.raises(plugin_api_impl.ExtensionRegistrationError):
        api.register_live_conversation("call", run, configure=LiveConfig, call_tools=(
            CallTool("end_call", "End.", {}, lambda host, arguments: ""),))
    with pytest.raises(plugin_api_impl.ExtensionRegistrationError):
        api.register_live_conversation("call", run, configure=LiveConfig, call_tools=(tool, tool))
    api.register_live_conversation("call", run, configure=LiveConfig, call_tools=(tool,))
    assert api._staged.conversation_features["sk:call"]["call_tools"] == (tool,)


def test_two_conversations_of_one_skill_run_beside_each_other(tmp_path, monkeypatch):
    """A session is not one of the skill's one-at-a-time handlers: the second is served while the first still talks."""
    both = threading.Barrier(2, timeout=10)  # broken when the second waits for the first to end

    async def run(room):
        await asyncio.to_thread(both.wait)
        return room

    monkeypatch.delenv("OUROBOROS_EXTENSION_PROCESS_CHILD", raising=False)
    api = plugin_api_impl.PluginAPIImpl(plugin_api_impl._PluginAPIConfig(
        skill_name="sk", permissions=("live_conversation",), env_allowlist=(), state_dir=tmp_path,
        settings_reader=lambda: {}, skill_dir=tmp_path))
    api.register_live_conversation("call", run, configure=LiveConfig)
    handler = api._staged.conversation_features["sk:call"]["handler"]
    with ThreadPoolExecutor(2) as calls:
        assert list(calls.map(lambda room: asyncio.run(handler(room)), ("kitchen", "office"))) == ["kitchen", "office"]


def _plugin(skill):
    spec = importlib.util.spec_from_file_location(f"_catalog_{skill}", REPO / "skills" / skill / "plugin.py",
                                                  submodule_search_locations=[str(REPO / "skills" / skill)])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _plugin_catalog(skill):
    return _plugin(skill).CATALOG


def test_openai_states_its_measured_accepted_input_reserve_and_raise():
    """27.11.2026: the window is a whole spoken call's size; the larger accepted input, the working reserve and the
    route's ability to raise its record on a larger accepted input are their own facts."""
    facts = _plugin_catalog("openai_realtime").model("gpt-realtime-2.1").facts
    assert facts.accepted_input_tokens == 493_554
    assert facts.working_reserve_tokens == 10_000 and facts.acceptance_can_raise is True and facts.basis == "provider"
    # Calls settings show the source: the vendor's figure, the measuring account, and the clock the latency used.
    assert "vendor documents a 128,000" in facts.source and "measuring account" in facts.source
    assert "end of the probe's sent audio" in facts.source and "typically 1-3 s" in facts.source


@pytest.mark.parametrize("skill,window,credential", [
    ("gemini_live", 118_000, "GEMINI_API_KEY"),  # a reserve under its own eviction trigger (27.11)
    ("grok_realtime", 80_000, "XAI_API_KEY"),
    ("openai_realtime", 290_666, "OPENAI_API_KEY"),  # a whole spoken call measured 27.11, not the documented 128,000
])
def test_built_in_engines_declare_labelled_dated_windows(skill, window, credential):
    catalog = _plugin_catalog(skill)
    default = catalog.model("")
    assert default.facts.conversation_window_tokens == window
    for model in catalog.models:  # every selection, not only the default, states a dated, sourced window
        facts = model.facts
        assert facts.source and facts.observed and facts.conversation_window_tokens
        assert facts.accepted_input_tokens is None or facts.accepted_input_tokens >= facts.conversation_window_tokens
    assert catalog.credential_settings == (credential,)
    assert catalog.privacy


@pytest.mark.parametrize("saved", ["made-up-key", " made-up-key\n"])
@pytest.mark.parametrize("skill,setting,session_class,sent", [
    ("gemini_live", "GEMINI_API_KEY", "GeminiSession", {"x-goog-api-key": "made-up-key"}),
    ("grok_realtime", "XAI_API_KEY", "GrokSession", {"Authorization": "Bearer made-up-key"}),
])
def test_a_voice_sends_its_own_key_without_outer_whitespace(skill, setting, session_class, sent, saved, monkeypatch):
    """To the host these two keys are custom secrets, so it hands them over exactly as saved."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from ouroboros import realtime_session

    module, sessions, opened = _plugin(skill), [], []
    monkeypatch.setattr(module, session_class, lambda *args, connect, **kwargs: connect)  # the voice's own connect
    monkeypatch.setattr(realtime_session, "connect_provider",
                        lambda uri, *, headers: opened.append(headers) or nullcontext())
    module.register(SimpleNamespace(
        get_settings=lambda keys: {setting: saved},
        register_realtime_provider=lambda name, *, session, **kwargs: sessions.append(session)))

    async def call():
        async with sessions[0](None, None, observe=None)("model"):
            pass

    asyncio.run(call())
    assert opened == [sent]


def test_plugin_api_keeps_memory_voice_and_every_prior_minimum(monkeypatch):
    from ouroboros.contracts import plugin_api as papi
    from ouroboros.contracts.plugin_api import (PLUGIN_API_SURFACE_FINGERPRINTS, PLUGIN_API_VERSION,
                                                VALID_EXTENSION_PERMISSIONS, negotiate_plugin_api, plugin_api_surface_fingerprint)

    # 2.3 united the memory reader and voice; 2.4 added settings state and a companion refresh beside them; 2.5 added
    # no method (the minimum a connector's target groups, ``touches``, declare); 2.6 added the running call's Stop; 2.7
    # added no method (the minimum a connector that stops following work for finals declares, owner 21.11 1A); 2.8
    # adds plugin-first routing: a model router and a bound call's model and source calls; 2.9 added no method (the host
    # reads a ``web_search_provider`` block; a payload checks the reported version before registering its adapter).
    assert PLUGIN_API_VERSION == "2.9"
    assert PLUGIN_API_SURFACE_FINGERPRINTS == {
        "2.0": "03fabdf4334e6b2bde217b4cb83a80faaebc773ddce870546dd2108b75de17ca",
        "2.1": "7e288212fd5bcaaa5de961bde9180ca8669e45c00bbfa8d59ffbccccf9442cdb",
        "2.2": "46ee2d134ca3c3957adef9366b326b97a84abaae757e8e9d18030a7838329506",
        "2.3": "bd1062f96b99607b4651ba319e74f9620a5bae08ad1aa0d5dcb106d8ad542d12",
        "2.4": "c472950639f4467a21f4407d9416871e8f744f27392f1a8d5f711ade39579d7c",
        "2.5": "b1539cbdb03a6b4d05111f645c94f9de32c3113b36be68d21fd6cc8d809a5a52",
        "2.6": "0f47e50817ed993991d5cf163af8bbc4de737d454fdb8f09eb962ed6bf2cf8fa",
        "2.7": "6c8caf340396e1e1f091a54a401c846c19635cc45156c8d20a91712f667996cc",
        "2.8": "84fb3f85982f4a166880bafd485ae6ecb29d2072374b0e58939376746bf2bcde",
        "2.9": plugin_api_surface_fingerprint(),
    }
    monkeypatch.setattr(papi, "PLUGIN_API_VERSION", "2.8")  # the same surface under 2.8's name: 2.9 added no method
    assert plugin_api_surface_fingerprint() == PLUGIN_API_SURFACE_FINGERPRINTS["2.8"]
    # 2.8's three methods and their capabilities are the whole difference from 2.7: without them, under 2.7's name,
    # the live surface is 2.7's.
    monkeypatch.setattr(papi, "PLUGIN_API_VERSION", "2.7")
    monkeypatch.setattr(papi, "MATRIX_CAPABILITIES", papi.MATRIX_CAPABILITIES - {"register_model_router"})
    monkeypatch.setattr(papi, "ALWAYS_AVAILABLE_CAPABILITIES",
                        papi.ALWAYS_AVAILABLE_CAPABILITIES - {"ask_model", "read_source"})
    for method in ("register_model_router", "ask_model", "read_source"):
        monkeypatch.delattr(papi.PluginAPI, method)
    assert plugin_api_surface_fingerprint() == PLUGIN_API_SURFACE_FINGERPRINTS["2.7"]
    monkeypatch.setattr(papi, "PLUGIN_API_VERSION", "2.6")  # the same surface under 2.6's name: 2.7 added no method
    assert plugin_api_surface_fingerprint() == PLUGIN_API_SURFACE_FINGERPRINTS["2.6"]
    # 2.6's one new method is the whole difference from 2.5: without it, under 2.5's name, the live surface is 2.5's.
    monkeypatch.setattr(papi, "PLUGIN_API_VERSION", "2.5")
    monkeypatch.setattr(papi, "ALWAYS_AVAILABLE_CAPABILITIES", papi.ALWAYS_AVAILABLE_CAPABILITIES - {"get_stop_state"})
    monkeypatch.delattr(papi.PluginAPI, "get_stop_state")
    assert plugin_api_surface_fingerprint() == PLUGIN_API_SURFACE_FINGERPRINTS["2.5"]
    monkeypatch.undo()
    assert {"realtime_provider", "live_conversation", "call_peer"} <= VALID_EXTENSION_PERMISSIONS

    from types import SimpleNamespace
    for minimum in ("2.0", "2.1", "2.2", "2.3", "2.4", "2.5", "2.6", "2.7", "2.8", "2.9"):
        for capabilities in (["read_memory"], ["register_realtime_provider", "register_live_conversation"],
                             ["get_stop_state"], ["register_model_router", "ask_model", "read_source"]):
            result = negotiate_plugin_api(SimpleNamespace(plugin_api={"version": minimum, "capabilities": capabilities}))
            assert result.ok and result.generation == "2.9", result


def test_new_fit_ports_keep_old_host_defaults():
    import asyncio
    from ouroboros.contracts.live_conversation import LiveHost
    observed = []
    class OldHost(LiveHost):
        async def observe_context(self, row):
            observed.append(row)
    old = OldHost()
    asyncio.run(old.record_fact('A peer joined.'))
    assert observed == [{'role': 'user', 'content': '[Host fact; not owner words]\nA peer joined.'}], (
        'a call fact is never silently lost on a host without its own record')
    assert old.fitted_frame_rows() == ()
    assert asyncio.run(old.delivery_fits([], [])) is False
    assert asyncio.run(old.tool_result_fallback([], [])) is None


def test_gemini_selections_declare_the_measured_window_under_the_adapters_eviction_trigger():
    """Both Gemini selections: a 118,000 window with a 10,000 reserve, 129,060 accepted input as evidence only, and the
    window plus its reserve no higher than the adapter's own compression trigger (27.11.2026 spoken probes)."""
    import importlib.util
    import sys
    from pathlib import Path
    folder = Path(__file__).resolve().parents[1] / "skills" / "gemini_live"
    spec = importlib.util.spec_from_file_location("_gemini_window_pin", folder / "plugin.py",
                                                  submodule_search_locations=[str(folder)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["_gemini_window_pin"] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop("_gemini_window_pin", None)
    assert (module.COMPRESSION_TRIGGER_TOKENS, module.COMPRESSION_TARGET_TOKENS) == (128_000, 118_000)
    for model in module.CATALOG.models:
        facts = model.facts
        assert (facts.conversation_window_tokens, facts.working_reserve_tokens, facts.accepted_input_tokens) == (
            118_000, 10_000, 129_060), model.id
        assert facts.basis == "provider" and not facts.acceptance_can_raise
        assert facts.conversation_window_tokens + facts.working_reserve_tokens <= module.COMPRESSION_TRIGGER_TOKENS
        assert facts.observed == "2026-11-27" and "128,000" in facts.source
