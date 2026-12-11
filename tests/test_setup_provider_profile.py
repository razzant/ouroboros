"""The profile the setup bootstrap proposes (``initialState``) follows the connections that serve now.

The wizard mirrors this in ``setupProviderProfile``; the backend must not read the flat keys alone: one enabled named
key of a kind is a source, a key the default override switched off is not, and a named OpenAI key's own API surface
decides the Responses profile.
"""

from __future__ import annotations

import pytest

from ouroboros.provider_connections import DIRECT_PROVIDER_DEFAULTS, OPENAI_RESPONSES_DIRECT_DEFAULTS
from ouroboros.settings_setup_contract import build_initial_setup_state, model_defaults_for_profile

_KEY = "test-key-not-real"


def _row(kind, name, **extra):
    return {"kind": kind, "name": name, "api_key": _KEY, "enabled": True, **extra}


def _off(kind):
    """The built-in key's default override, switched off."""
    return {"kind": kind, "name": "default", "enabled": False}


def _state(settings):
    return build_initial_setup_state(settings)


def test_a_single_named_aimlapi_key_proposes_its_profile_and_defaults():
    state = _state({"OUROBOROS_CONNECTIONS": [_row("aimlapi", "work")]})
    assert state["providerProfile"] == "aimlapi"
    assert state["connections"][0]["kind"] == "aimlapi"
    assert state["mainModel"] == DIRECT_PROVIDER_DEFAULTS["aimlapi"]["main"] == "aimlapi::anthropic/claude-sonnet-5.5"
    assert state["lightModel"] == DIRECT_PROVIDER_DEFAULTS["aimlapi"]["light"]


def test_a_flat_key_its_default_override_switched_off_does_not_serve():
    settings = {"OPENAI_API_KEY": _KEY, "OUROBOROS_CONNECTIONS": [_off("openai"), _row("aimlapi", "work")]}
    assert _state(settings)["providerProfile"] == "aimlapi"


def test_a_disabled_named_key_is_not_a_source():
    settings = {"AIMLAPI_API_KEY": _KEY, "OUROBOROS_CONNECTIONS": [_row("deepseek", "off", enabled=False)]}
    assert _state(settings)["providerProfile"] == "aimlapi"
    assert _state({"OUROBOROS_CONNECTIONS": [_row("aimlapi", "off", enabled=False)]})["providerProfile"] == "openrouter"


def test_a_flat_key_beside_an_enabled_named_one_of_another_kind_is_a_multi_setup():
    settings = {"DEEPSEEK_API_KEY": _KEY, "OUROBOROS_CONNECTIONS": [_row("aimlapi", "work")]}
    assert _state(settings)["providerProfile"] == "direct-multi"


def test_several_keys_of_one_kind_are_one_kind():
    settings = {"AIMLAPI_API_KEY": _KEY, "OUROBOROS_CONNECTIONS": [_row("aimlapi", "a"), _row("aimlapi", "b")]}
    assert _state(settings)["providerProfile"] == "aimlapi"


def test_openrouter_and_a_compatible_endpoint_come_first():
    named = [_row("aimlapi", "work")]
    assert _state({"OPENROUTER_API_KEY": _KEY, "OUROBOROS_CONNECTIONS": named})["providerProfile"] == "openrouter"
    endpoint = _row("openai-compatible", "lab", base_url="https://models.example.test/v1")
    assert _state({"OUROBOROS_CONNECTIONS": [*named, endpoint]})["providerProfile"] == "openai-compatible"
    legacy = {"OPENAI_API_KEY": _KEY, "OPENAI_BASE_URL": "https://models.example.test/v1", "OUROBOROS_CONNECTIONS": named}
    assert _state(legacy)["providerProfile"] == "openai-compatible"


def test_a_qwencloud_key_counts_only_when_nothing_else_serves():
    qwen = _row("openai-compatible", "qwen", profile="qwencloud", base_url="https://maas.qwencloudapi.com/compatible-mode/v1")
    assert _state({"OUROBOROS_CONNECTIONS": [qwen, _row("aimlapi", "work")]})["providerProfile"] == "aimlapi"
    assert _state({"OUROBOROS_CONNECTIONS": [qwen]})["providerProfile"] == "openai-compatible"


def test_no_source_proposes_local_or_openrouter():
    assert _state({})["providerProfile"] == "openrouter"
    assert _state({"LOCAL_MODEL_SOURCE": "org/model"})["providerProfile"] == "local"
    assert _state({"LOCAL_MODEL_SOURCE": "org/model", "OUROBOROS_CONNECTIONS": [_row("aimlapi", "work")]})["providerProfile"] == "aimlapi"


@pytest.mark.parametrize("surface, profile", [("responses", "openai-responses"), ("chat_completions", "openai"), ("", "openai")])
def test_a_named_openai_keys_own_surface_picks_the_openai_profile(surface, profile):
    row = _row("openai", "work", **({"api_surface": surface} if surface else {}))
    assert _state({"OUROBOROS_CONNECTIONS": [row]})["providerProfile"] == profile
    if profile == "openai-responses":
        assert model_defaults_for_profile(profile)["main"] == OPENAI_RESPONSES_DIRECT_DEFAULTS["main"]


def test_roles_the_owner_saved_are_not_overwritten_by_the_profile():
    settings = {"OUROBOROS_CONNECTIONS": [_row("aimlapi", "work")], "OUROBOROS_MODEL": "openai::gpt-x"}
    state = _state(settings)
    assert state["providerProfile"] == "aimlapi"
    assert state["mainModel"] == "openai::gpt-x"


@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
def test_several_named_openai_keys_leave_the_surface_unguessed_whatever_their_order(order):
    rows = {"a": _row("openai", "a", api_surface="responses"), "b": _row("openai", "b")}
    state = _state({"OUROBOROS_CONNECTIONS": [rows[name] for name in order]})
    assert state["providerProfile"] == "openai"
    # The built-in key decides alone, whatever named rows stand beside it.
    builtin = {"OPENAI_API_KEY": _KEY, "OUROBOROS_CONNECTIONS": [rows[name] for name in order]}
    assert _state(builtin)["providerProfile"] == "openai"
