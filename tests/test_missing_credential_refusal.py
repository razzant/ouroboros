"""A route with no key this request could read sends nothing and ends the call at once, on every transport.

The openai SDK, native Anthropic and native Ollama each refuse before any HTTP (``credential_refusal.require_key``); a
named connection that exists but holds no key refuses where the route reads it (``provider_connections``). One
refusal, ``CredentialMissing``: unavailable to every reader asking whether the connection can serve, it opens no
model wait, unlike a key that is gone or turned off. A compatible route with no address and a GigaChat route with no
usable auth refuse the same way, before an SDK client exists. Keys here are fixtures; no request leaves the test.
"""
from __future__ import annotations


import pytest
import requests

import ouroboros.usage_accounting as ua
from ouroboros.llm import LLMClient
from ouroboros.llm_attempt import PROVIDER_POLICY_REFUSAL, ConnectionUnavailable
from ouroboros.llm_routing import resolve_target
from ouroboros.model_wait import model_wait_reason
from ouroboros.provider_models import CONNECTIONS_KEY

MESSAGES = [{"role": "user", "content": "Reply OK"}]
ANTHROPIC = "anthropic::claude-opus-5-5"
CHECK = "Check the connection in Settings › Accounts and keys, or choose another model."


def _refused_at_once(error, where, model):
    """The one refusal: unavailable to readers, typed permanent, no wait, nothing dispatched, its words the turn's reason."""
    from ouroboros.transport_custody import ProviderNotDispatched

    assert isinstance(error, ConnectionUnavailable) and isinstance(error, ProviderNotDispatched)
    assert error.reason == "missing_credential"
    assert error.code == PROVIDER_POLICY_REFUSAL and model_wait_reason(error) == "" and error.route_withheld is True
    assert error.route_caution == error.display_message == (
        f"This request could not get an API key for {where}, so {model} was not asked. {CHECK}")


@pytest.fixture
def sends(tmp_path, monkeypatch):
    """Every POST the native transports attempt, recorded and stopped before the network."""
    import ouroboros.pricing as pricing
    import ouroboros.request_wire_contract as wire

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *a, **k: None)
    monkeypatch.setattr(ua, "_reservation_cost", lambda _request: 0.01)
    monkeypatch.setattr(LLMClient, "_get_supported_parameters", lambda *a, **k: None)
    posted = []

    def post(*args, **kwargs):
        posted.append({"url": str(args[-1] if args else kwargs.get("url")), **(kwargs.get("headers") or {})})
        raise requests.ConnectionError("the test sends nothing")

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(requests.Session, "post", lambda self, *args, **kwargs: post(*args, **kwargs))
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="no-key-task", root_task_id="no-key-task")):
        yield posted


NATIVE_ANTHROPIC = {
    "chat": lambda: LLMClient().chat(messages=MESSAGES, model=ANTHROPIC, max_tokens=16, timeout=5),
    "no-proxy": lambda: LLMClient().chat(messages=MESSAGES, model=ANTHROPIC, max_tokens=16, timeout=5, no_proxy=True),
}


@pytest.mark.parametrize("send", list(NATIVE_ANTHROPIC))
def test_native_anthropic_without_its_key_sends_nothing(sends, send):
    """Native Anthropic posted the model request to /v1/messages with an empty x-api-key (Astra r1)."""
    with pytest.raises(ConnectionUnavailable) as refused:
        NATIVE_ANTHROPIC[send]()
    _refused_at_once(refused.value, "Anthropic", "claude-opus-5-5")
    assert sends == []


def test_a_blank_key_is_no_key_and_a_real_one_is_sent(sends, monkeypatch):
    """Whitespace is no key on either SDK or native route; a keyless endpoint the route declares keeps its keyless
    client, and a real key is what the native request carries."""
    import openai

    from ouroboros.net_transport import openai_client_class

    monkeypatch.setenv("ANTHROPIC_API_KEY", "   ")
    with pytest.raises(ConnectionUnavailable) as refused:
        NATIVE_ANTHROPIC["chat"]()
    _refused_at_once(refused.value, "Anthropic", "claude-opus-5-5")
    target = {"provider": "openrouter", "connection": "", "resolved_model": "vendor/model", "api_key": "  \t"}
    with pytest.raises(ConnectionUnavailable) as refused:
        openai_client_class(target)
    _refused_at_once(refused.value, "OpenRouter", "vendor/model")
    keyless = openai_client_class({**target, "provider": "openai-compatible", "keyless": True,
                                   "base_url": "https://compatible.invalid/v1"})
    assert keyless is not openai.OpenAI and issubclass(keyless, openai.OpenAI)
    assert sends == []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fixture")
    with pytest.raises(Exception):
        NATIVE_ANTHROPIC["chat"]()
    assert [sent["x-api-key"] for sent in sends] == ["sk-ant-fixture"] and sends[0]["url"].endswith("/v1/messages")


ROWS = [
    {"kind": "openai", "name": "work", "api_key": ""},  # the owner cleared its key; the row stays enabled
    {"kind": "openai", "name": "off", "api_key": "row-oa", "enabled": False},
    {"kind": "gigachat", "name": "corp", "user": "u", "password": "row-pw"},  # its other credential, no auth key
    {"kind": "openai-compatible", "name": "box", "api_key": "row-ck"},  # no endpoint: not a key question
]


def test_a_named_connection_without_its_key_refuses_at_once_and_an_absent_or_disabled_one_still_waits():
    """An enabled ``openai@work`` row with a cleared key read as a missing connection, so the call opened an owner
    wait (``model_wait``) where a built-in route without its key ends at once (Astra r1). The fact is one: no key."""
    from ouroboros.provider_connections import connection_configured, connection_references, settings_view
    from ouroboros.provider_models import parse_model_route

    settings = {CONNECTIONS_KEY: [dict(row) for row in ROWS], "OUROBOROS_MODEL": "openai@work::gpt-5.5"}
    with pytest.raises(ConnectionUnavailable) as refused:
        resolve_target("openai@work::gpt-5.5", settings)
    _refused_at_once(refused.value, "the openai@work connection", "gpt-5.5")
    for route, reason in (("openai@gone::gpt-5.5", "missing"), ("openai@off::gpt-5.5", "disabled"),
                          ("openai-compatible@box::m", "missing")):
        with pytest.raises(ConnectionUnavailable) as unavailable:
            resolve_target(route, settings)
        assert (unavailable.value.code, unavailable.value.reason) == ("connection_unavailable", reason), route
        assert model_wait_reason(unavailable.value) == "connection_unavailable", route
    assert resolve_target("gigachat@corp::GigaChat", settings)["password"] == "row-pw"  # alternate auth still serves
    read, rows = settings_view(settings)
    assert not connection_configured(parse_model_route("openai@work::gpt-5.5"), read, rows)
    assert [(row["route"], row["reason"]) for row in connection_references(settings)] == [
        ("openai@work::gpt-5.5", "missing_credential")]


def test_native_ollama_without_its_key_is_the_same_refusal():
    from ouroboros.llm_ollama import _client_options

    with pytest.raises(ConnectionUnavailable) as refused:
        _client_options({"provider": "openai", "connection": "lab", "resolved_model": "qwen3.5:9b", "api_key": " ",
                         "keyless": False}, 5)
    _refused_at_once(refused.value, "the openai@lab connection", "qwen3.5:9b")


@pytest.fixture
def no_client(monkeypatch):
    """Every SDK client a send would build, recorded and refused: the openai SDK's, and GigaChat's library."""
    import sys
    import types

    import openai

    built = []

    def forbid(*args, **kwargs):
        built.append(kwargs)
        raise AssertionError("a refused route built an SDK client")

    monkeypatch.setattr(openai, "OpenAI", forbid)
    monkeypatch.setitem(sys.modules, "gigachat", types.SimpleNamespace(GigaChat=forbid))
    for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL",
                "GIGACHAT_CREDENTIALS", "GIGACHAT_USER", "GIGACHAT_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    return built


COMPATIBLE_SENDS = {
    "chat": lambda model: LLMClient().chat(messages=MESSAGES, model=model, max_tokens=16, timeout=5),
    "no-proxy": lambda model: LLMClient().chat(messages=MESSAGES, model=model, max_tokens=16, timeout=5, no_proxy=True),
}


@pytest.mark.parametrize("send", list(COMPATIBLE_SENDS))
@pytest.mark.parametrize("environ", [{"OPENAI_API_KEY": "fixture-openai"}, {"OPENAI_COMPATIBLE_API_KEY": "fixture-compatible"}, {}],
                         ids=["direct-openai-key-only", "dedicated-key-without-address", "nothing-saved"])
def test_a_compatible_route_with_no_address_refuses_before_any_client_and_never_reaches_openai(
        sends, no_client, monkeypatch, send, environ):
    """The SDK takes a missing base URL for OpenAI's own host, so a selected compatible route left without an address
    (beside a direct OpenAI key the legacy pair kept, or none) would have carried its text there. It is the route's own
    ``missing`` connection instead, raised before the client is built, and nothing is sent."""
    for key, value in environ.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ConnectionUnavailable) as refused:
        COMPATIBLE_SENDS[send]("openai-compatible::fictional-light")
    assert (refused.value.code, refused.value.connection, refused.value.reason) == (
        "connection_unavailable", "openai-compatible", "missing")
    assert no_client == [] and sends == []


def test_configured_compatible_routes_and_direct_openai_still_build_their_client(monkeypatch):
    """The refusal is the missing address only: a dedicated endpoint (keyed or keyless), the complete legacy pair and
    direct OpenAI build the real SDK client on their own address, with nothing sent."""
    for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    cases = [
        ({"OPENAI_COMPATIBLE_BASE_URL": "https://dedicated.invalid/v1"}, "openai-compatible::m", "dedicated.invalid"),
        ({"OPENAI_COMPATIBLE_BASE_URL": "https://dedicated.invalid/v1", "OPENAI_COMPATIBLE_API_KEY": "k"},
         "openai-compatible::m", "dedicated.invalid"),
        ({"OPENAI_API_KEY": "k", "OPENAI_BASE_URL": "https://legacy.invalid/v1"}, "openai-compatible::m", "legacy.invalid"),
        ({"OPENAI_API_KEY": "k"}, "openai::gpt-5.5", "api.openai.com"),
    ]
    for environ, model, host in cases:
        with pytest.MonkeyPatch.context() as local:
            for key, value in environ.items():
                local.setenv(key, value)
            client = LLMClient()
            built = client._get_remote_client(client._resolve_remote_target(model))
            assert built.base_url.host == host, (environ, model)


@pytest.mark.parametrize("environ", [{}, {"GIGACHAT_USER": "only-a-user"}, {"GIGACHAT_PASSWORD": "only-a-password"}],
                         ids=["no-auth", "user-without-password", "password-without-user"])
def test_a_selected_gigachat_without_usable_auth_refuses_before_its_library_client_exists(sends, no_client, monkeypatch, environ):
    """Neither an authorization key nor a complete user and password pair nor an access token is no auth the library
    could use: the call ends at once with the one credential refusal, never with an unauthenticated request. The
    built-in operator's headless ``GIGACHAT_ACCESS_TOKEN`` IS usable auth (see the passthrough test below), so these
    cases clear it too — what refuses is a route with no auth anywhere, not one the operator supplied a token for."""
    monkeypatch.delenv("GIGACHAT_ACCESS_TOKEN", raising=False)
    for key, value in environ.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ConnectionUnavailable) as refused:
        LLMClient().chat(messages=MESSAGES, model="gigachat::GigaChat-2", max_tokens=16, timeout=5)
    _refused_at_once(refused.value, "GigaChat", "GigaChat-2")
    assert no_client == [] and sends == []


def test_a_builtin_gigachat_operator_token_serves_and_a_named_connection_does_not_borrow_it(monkeypatch):
    """The library reads ``GIGACHAT_ACCESS_TOKEN`` (its settings' ``env_prefix="GIGACHAT_"``) as a headless JWE auth.
    The BUILT-IN connection's operator may supply it: the route is ready and its client carries the token, with nothing
    sent. A NAMED connection authenticates as itself and never borrows the built-in environment token."""
    from ouroboros.credential_refusal import gigachat_auth_ready
    from ouroboros.llm_gigachat import _GigaChatLaneMixin

    for key in ("GIGACHAT_CREDENTIALS", "GIGACHAT_USER", "GIGACHAT_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "operator-headless-token")
    builtin = LLMClient()._resolve_remote_target("gigachat::GigaChat-2")
    assert gigachat_auth_ready(builtin), "the operator's environment token is the built-in connection's auth"
    assert _GigaChatLaneMixin._new_gigachat_client(builtin)._settings.access_token == "operator-headless-token"
    settings = {CONNECTIONS_KEY: [{"kind": "gigachat", "name": "corp", "user": "row-user", "password": "row-password"}]}
    named = LLMClient()._resolve_remote_target("gigachat@corp::GigaChat-2", settings=settings)
    assert not gigachat_auth_ready({**named, "user": "", "password": ""}), "a named connection never borrows the env token"
    named_client = _GigaChatLaneMixin._new_gigachat_client(named)
    assert not named_client._settings.access_token and named_client.token is None


@pytest.mark.parametrize("environ, ready", [
    ({}, False), ({"GIGACHAT_ACCESS_TOKEN": "  "}, False), ({"GIGACHAT_USER": "only-a-user"}, False),
    ({"GIGACHAT_ACCESS_TOKEN": "operator-headless-token"}, True), ({"GIGACHAT_CREDENTIALS": "auth-key"}, True),
], ids=["nothing", "blank-token", "half-a-pair", "launch-token", "authorization-key"])
def test_the_built_in_gigachat_is_configured_exactly_when_its_client_would_have_an_auth(monkeypatch, environ, ready):
    """One rule: what starts the install, picks a slot with access and answers a readiness question is what the send asks."""
    from ouroboros.credential_refusal import gigachat_auth_ready
    from ouroboros.provider_models import credentialed_slot, model_has_credentials

    for key in ("GIGACHAT_ACCESS_TOKEN", "GIGACHAT_CREDENTIALS", "GIGACHAT_USER", "GIGACHAT_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    for key, value in environ.items():
        monkeypatch.setenv(key, value)
    model = "gigachat::GigaChat-2"
    assert gigachat_auth_ready(LLMClient()._resolve_remote_target(model)) is ready
    assert model_has_credentials(model) is ready
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", model)
    assert credentialed_slot("deepseek::keyless") == ((model, "light") if ready else ("deepseek::keyless", ""))


def test_the_model_list_of_a_named_gigachat_connection_is_asked_as_itself(monkeypatch):
    """Each time the choice of a model opened, a work key's own server was given a token of the person's built-in
    account: the list left the empty fields out, and the library filled them from the environment. The library's own
    client is built here, and only the question itself is not sent."""
    import asyncio
    from types import SimpleNamespace

    import gigachat

    from ouroboros.gateway import models

    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "builtin-account-credentials")
    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "builtin-account-token")
    asked = {}

    class Asked(gigachat.GigaChatAsyncClient):
        async def aget_models(self):
            asked[self._settings.base_url] = {field: getattr(self._settings, field) for field in (
                "credentials", "access_token", "user", "password")}
            return SimpleNamespace(data=[SimpleNamespace(id_="GigaChat-2")])

    monkeypatch.setattr(gigachat, "GigaChatAsyncClient", Asked)
    own, work = "https://own.giga.invalid/v1", "https://work.giga.invalid/v1"
    settings = {CONNECTIONS_KEY: [{"kind": "gigachat", "name": "corp", "user": "row-user", "password": "row-password",
                                   "base_url": work}],
                "GIGACHAT_CREDENTIALS": "builtin-account-credentials", "GIGACHAT_BASE_URL": own}
    for source, loader in models._provider_specs(settings):
        if source["id"].startswith("gigachat"):
            assert [item["name"] for item in asyncio.run(loader(None))] == ["GigaChat-2"], source
    assert asked[work] == {"credentials": "", "access_token": "", "user": "row-user", "password": "row-password"}
    assert asked[own]["credentials"] == "builtin-account-credentials"


def test_a_named_gigachat_connection_authenticates_as_itself_beside_the_built_in_account(monkeypatch):
    """The library loads an auth field the caller omits from ``GIGACHAT_*`` and tries an authorization key before a
    user and password, so a named password connection would have signed in as the built-in account. Every auth field
    is the target's, an empty one included (Provider Test's own form), and an explicit token still stands."""
    from ouroboros.llm_gigachat import _GigaChatLaneMixin

    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "builtin-account-credentials")
    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "builtin-account-token")
    settings = {CONNECTIONS_KEY: [{"kind": "gigachat", "name": "corp", "user": "row-user", "password": "row-password"}],
                "GIGACHAT_CREDENTIALS": "builtin-account-credentials"}
    target = LLMClient()._resolve_remote_target("gigachat@corp::GigaChat-2", settings=settings)
    named = _GigaChatLaneMixin._new_gigachat_client(target)
    assert (named._settings.credentials, named._settings.user, named._settings.password) == ("", "row-user", "row-password")
    assert not named._settings.access_token and named.token is None
    builtin = _GigaChatLaneMixin._new_gigachat_client(LLMClient()._resolve_remote_target("gigachat::GigaChat-2", settings=settings))
    assert builtin._settings.credentials == "builtin-account-credentials" and not builtin._settings.user
    explicit = _GigaChatLaneMixin._new_gigachat_client({**target, "access_token": "provider-test-token"})
    assert explicit.token == "provider-test-token"


def test_a_gigachat_client_is_constructed_with_every_auth_field_the_target_names(monkeypatch):
    """The constructor itself receives the target's key, user, password and token, a blank one as ``""``, so the
    library has no auth field left to fill from ``GIGACHAT_*``. A fake constructor: nothing is built or sent."""
    import sys
    import types

    from ouroboros.llm_gigachat import _GigaChatLaneMixin

    seen: list = []
    fake = types.ModuleType("gigachat")

    class _GigaChat:
        def __init__(self, **kwargs):
            seen.append(kwargs)

    fake.GigaChat = _GigaChat  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gigachat", fake)
    target = {"provider": "gigachat", "connection": "corp", "scope": "GIGACHAT_API_PERS"}
    _GigaChatLaneMixin._new_gigachat_client({**target, "api_key": "fixture-key"})
    _GigaChatLaneMixin._new_gigachat_client({**target, "user": "fixture-user", "password": "fixture-password"})
    fields = ("credentials", "user", "password", "access_token")
    assert [[call[field] for field in fields] for call in seen] == [
        ["fixture-key", "", "", ""], ["", "fixture-user", "fixture-password", ""]]
