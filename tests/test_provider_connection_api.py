"""Connections in the Settings API, the model catalog and Provider Test (C5, C6).

GET masks row secrets and describes every connection in ``_meta.connections``; a
save validates the rows, rehydrates placeholders by (kind, name) and names the rows
that still point at a connection which cannot serve them. The catalog reads each
connection that can serve, so the same model on two keys is two entries; Provider
Test tests one named connection with that row's draft fields. Keys are fixtures.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
from typing import Any, Dict

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

import ouroboros.gateway.models as models_api
from ouroboros.llm import LLMClient
from ouroboros.provider_models import CONNECTIONS_KEY

BYOK = {"kind": "openrouter", "name": "byok", "label": "Claude credits", "api_key": "sk-or-v1-named-0123456789"}


@pytest.fixture()
def settings_client(tmp_path, monkeypatch):
    import server as srv

    on_disk: Dict[str, Any] = {"OPENROUTER_API_KEY": "sk-or-v1-builtin-0123456789", CONNECTIONS_KEY: [dict(BYOK)]}
    saved: Dict[str, Any] = {}

    def load():
        return copy.deepcopy(on_disk)

    def save(settings, *_a, **_k):
        saved.clear()
        saved.update(settings)
        on_disk.update(settings)

    gateway = srv._gateway_settings
    defaults = lambda settings: (dict(settings), False, [])  # noqa: E731
    # gateway.settings reads through settings_read_view; each request's sync copies server's binding.
    monkeypatch.setattr(srv, "load_settings", load)
    for module in (gateway, srv):
        monkeypatch.setattr(module, "save_settings", save, raising=False)
        monkeypatch.setattr(module, "_apply_settings_to_env", lambda *a, **k: None)
        monkeypatch.setattr(module, "apply_runtime_provider_defaults", defaults)
    monkeypatch.setattr(gateway, "_owner_read_settings_raw", load)
    monkeypatch.setattr(gateway, "settings_read_view", lambda **_: (load(), load()))
    monkeypatch.setattr(gateway, "_owner_write_settings", save)
    app = Starlette(routes=[Route("/api/settings", endpoint=srv.api_settings_get, methods=["GET"]),
                            Route("/api/settings", endpoint=srv.api_settings_post, methods=["POST"])])
    app.state.drive_root = tmp_path
    app.state.repo_dir = tmp_path
    with TestClient(app) as client:
        yield client, on_disk, saved


def test_get_masks_row_secrets_and_describes_every_connection(settings_client):
    client, _on_disk, _saved = settings_client
    body = client.get("/api/settings").json()
    assert BYOK["api_key"] not in json.dumps(body)
    assert body[CONNECTIONS_KEY] == [{**BYOK, "api_key": "sk-or-v1..."}]
    meta = {row["id"]: row for row in body["_meta"]["connections"]}
    byok = dict(meta["openrouter@byok"])
    # ``connection_revisions`` adds ``<id>#<24 hex>`` per row (``owner_settings.connection_revision``): the row's own id
    # plus a process-salted digest, never a bare token.
    assert re.fullmatch(r"openrouter@byok#[0-9a-f]{24}", byok.pop("revision"))
    assert re.fullmatch(r"openrouter@byok#[0-9a-f]{24}", byok.pop("edit_revision"))
    assert byok == {
        "kind": "openrouter", "name": "byok", "label": "Claude credits", "builtin": False, "enabled": True,
        "configured": True, "source": "settings", "id": "openrouter@byok", "display": "OpenRouter · Claude credits"}
    assert meta["openrouter"]["display"] == "OpenRouter" and meta["openrouter"]["source"] == "settings"
    assert [row["id"] for row in body["_meta"]["connections"]][:2] == ["openrouter", "openrouter@byok"]


def test_settings_get_masks_built_in_and_named_aimlapi_secrets(settings_client):
    client, on_disk, _ = settings_client
    flat = "flat-fixture-5240"
    named = {"kind": "aimlapi", "name": "team", "api_key": "named-fixture-5240"}
    on_disk.update(AIMLAPI_API_KEY=flat, OUROBOROS_CONNECTIONS=[named])

    response = client.get("/api/settings")
    assert response.status_code == 200
    assert flat not in response.text and named["api_key"] not in response.text
    body = response.json()
    assert body["AIMLAPI_API_KEY"] == "flat-fix..."
    assert body[CONNECTIONS_KEY] == [{**named, "api_key": "named-fi..."}]
    assert {"aimlapi", "aimlapi@team"} <= {row["id"] for row in body["_meta"]["connections"]}


def test_a_consent_is_saved_as_the_id_of_its_endpoint_and_read_back_as_the_admission(settings_client, monkeypatch, tmp_path):
    """A compatible key's consent (``llm_ollama_guard``) names its base URL: the save keeps that endpoint's id, so
    no path, query or userinfo is written a second time; the read says whether it admits the endpoint the key has."""
    from ouroboros import capability_evidence as ce
    from ouroboros.llm_ollama_guard import endpoint_id

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    client, on_disk, saved = settings_client
    flat, named = "http://127.0.0.1:8080/v1", "http://user-name:pass-word@gateway.lan:8080/tenant-token-9f3/v1?api_key=query-secret"
    lab = {"kind": "openai-compatible", "name": "lab", "base_url": named, "continue_unconfirmed": named}
    assert client.post("/api/settings", json={
        "OPENAI_COMPATIBLE_BASE_URL": flat, "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": flat,
        CONNECTIONS_KEY: [lab]}).status_code == 200
    [row] = saved[CONNECTIONS_KEY]
    assert (saved["OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"], row["continue_unconfirmed"]) == (endpoint_id(flat), endpoint_id(named))
    assert row["base_url"] == named and len(endpoint_id(named)) == 24
    for secret in ("user-name", "pass-word", "tenant-token", "query-secret", "gateway.lan"):
        assert secret not in row["continue_unconfirmed"]

    def admissions():
        meta = {entry["id"]: entry for entry in client.get("/api/settings").json()["_meta"]["connections"]}
        return [meta[key]["unidentified"]["admission"] for key in ("openai-compatible", "openai-compatible@lab")]

    assert admissions() == ["consent", "consent"]
    # The saved id read back and posted again stays; another tenant behind the same address, or another address,
    # is not what the owner consented to.
    assert client.post("/api/settings", json={CONNECTIONS_KEY: [{**row, "base_url": named.replace("query-secret", "other-secret")}],
                                              "OPENAI_COMPATIBLE_BASE_URL": "http://localhost:8080/v1"}).status_code == 200
    assert saved[CONNECTIONS_KEY][0]["continue_unconfirmed"] == endpoint_id(named) and admissions() == ["", ""]
    assert client.post("/api/settings", json={"OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": ""}).status_code == 200
    assert saved["OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"] == "", "cleared, it is withdrawn"


def test_an_ollama_keep_alive_is_one_of_its_choices_and_reads_back_as_saved(settings_client, monkeypatch, tmp_path):
    """How long Ollama keeps the model loaded, on the built-in connection and on a named one: a choice is read back as
    saved, blank gives it back to the server, and any other word is refused with nothing saved."""
    from ouroboros import capability_evidence as ce

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    client, _on_disk, saved = settings_client
    lab = {"kind": "openai-compatible", "name": "lab", "base_url": "http://lab.lan/v1"}

    def save(flat, named):
        return client.post("/api/settings", json={"OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE": flat,
                                                  CONNECTIONS_KEY: [{**lab, "ollama_keep_alive": named}]})

    def shown():
        body = client.get("/api/settings").json()
        return body["OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE"], body[CONNECTIONS_KEY][0]["ollama_keep_alive"]

    assert save("15m", "30m").status_code == 200 and shown() == ("15m", "30m")
    for flat, named, where in (("45m", "30m", "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE"), ("15m", "45m", "ollama_keep_alive")):
        refused = save(flat, named)
        assert refused.status_code == 400 and f"{where} must be 15m or 30m" in refused.json()["error"]
        assert shown() == ("15m", "30m")
    assert save("", "").status_code == 200 and shown() == ("", "")


def test_reposting_the_masked_rows_keeps_the_saved_key(settings_client):
    client, on_disk, saved = settings_client
    rows = client.get("/api/settings").json()[CONNECTIONS_KEY]
    response = client.post("/api/settings", json={CONNECTIONS_KEY: rows + [
        {"kind": "anthropic", "name": "k2", "api_key": "sk-ant-typed-0123456789"}]})
    assert response.status_code == 200, response.text
    assert saved[CONNECTIONS_KEY] == [BYOK, {"kind": "anthropic", "name": "k2", "api_key": "sk-ant-typed-0123456789"}]
    assert "connection_references" not in response.json()


@pytest.mark.parametrize("old", [False, True])
def test_renaming_a_compatible_key_keeps_the_pasted_key_not_its_mask(settings_client, old):
    from ouroboros.hopscotch import BASE_URL, PROFILE

    client, on_disk, _ = settings_client
    row = {"kind": "openai-compatible", "base_url": BASE_URL}
    rows = [{**row, "name": "team", "profile": PROFILE, "api_key": "  fixture-key-for-profile  "},
            {**row, "name": "short", "api_key": "fixture8 "}, {**row, "name": "blank", "api_key": "   "},
            {**row, "name": "unset", "profile": PROFILE, "api_key": "   "}]
    if old:
        on_disk[CONNECTIONS_KEY] = copy.deepcopy(rows)
    else:
        assert client.post("/api/settings", json={CONNECTIONS_KEY: rows}).status_code == 200
        rows[0]["api_key"], rows[1]["api_key"] = "fixture-key-for-profile", "fixture8"
    editable = client.get("/api/settings").json()[CONNECTIONS_KEY]
    # A blank-filled manual key keeps its old round trip; Hopscotch displays it as unset.
    assert [key["api_key"] for key in editable] == ["fixture-...", "***", "***", ""]
    editable[0]["label"] = "Studio"
    assert client.post("/api/settings", json={CONNECTIONS_KEY: editable}).status_code == 200
    *kept, unset = on_disk[CONNECTIONS_KEY]
    assert kept == [{**rows[0], "label": "Studio"}, *rows[1:3]] and not unset["api_key"].strip()


def test_a_provider_key_entered_with_outer_whitespace_is_saved_clean_and_no_other_secret_is(settings_client):
    """A password's spaces, or those of a secret that is no provider key, may be its own; blanks alone stay as today."""
    client, on_disk, _ = settings_client
    on_disk["MCP_SERVERS"] = []
    entered, clean, blank = " \tfixture-entered-0123456789\r\n", "fixture-entered-0123456789", "   "
    others = dict.fromkeys(("GIGACHAT_PASSWORD", "OUROBOROS_NETWORK_PASSWORD", "GITHUB_TOKEN", "MY_CUSTOM_TOKEN"), entered)
    server = {"id": "docs", "name": "Docs", "url": "https://mcp.example/mcp", "auth_token": entered}
    giga = {"kind": "gigachat", "name": "corp", "user": "u", "credentials": entered, "password": entered}
    anthropic, blanks = {"kind": "anthropic", "name": "k2", "api_key": entered}, {"kind": "zai", "name": "none", "api_key": blank}
    response = client.post("/api/settings", json={
        "OPENROUTER_API_KEY": entered, "GIGACHAT_CREDENTIALS": entered, "DEEPSEEK_API_KEY": blank, **others,
        CONNECTIONS_KEY: [anthropic, giga, blanks], "MCP_SERVERS": [server]})
    assert response.status_code == 200, response.text
    assert [on_disk[key] for key in ("OPENROUTER_API_KEY", "GIGACHAT_CREDENTIALS", "DEEPSEEK_API_KEY")] == [clean, clean, blank]
    assert {key: on_disk[key] for key in others} == others and on_disk["MCP_SERVERS"][0]["auth_token"] == entered
    assert on_disk[CONNECTIONS_KEY] == [{**anthropic, "api_key": clean}, {**giga, "credentials": clean}, blanks]


def test_a_malformed_row_is_refused_before_anything_is_saved(settings_client):
    client, on_disk, saved = settings_client
    response = client.post("/api/settings", json={CONNECTIONS_KEY: [{"kind": "openrouter", "name": "Bad Name"}]})
    assert response.status_code == 400 and "name must be" in response.json()["error"]
    assert saved == {} and on_disk[CONNECTIONS_KEY] == [BYOK]
    response = client.post("/api/settings", json={CONNECTIONS_KEY: [
        {"kind": "openrouter", "name": "default", "enabled": False, "api_key": "k"}]})
    assert response.status_code == 400 and "carries only kind, name and enabled" in response.json()["error"]


def test_the_save_names_rows_left_pointing_at_a_removed_connection(settings_client):
    client, on_disk, _saved = settings_client
    on_disk["OUROBOROS_MODEL"] = "openrouter@byok::anthropic/claude-opus-5.5"
    response = client.post("/api/settings", json={CONNECTIONS_KEY: []})
    assert response.status_code == 200, response.text
    assert response.json()["connection_references"] == [{
        "setting": "OUROBOROS_MODEL", "route": "openrouter@byok::anthropic/claude-opus-5.5",
        "connection": "openrouter@byok", "reason": "missing"}]


def _catalog(monkeypatch, settings):
    seen = []

    async def fake_openrouter(_client, api_key, _base_url, _cache_ttl="", *, record_image_input=False):
        seen.append(("openrouter", api_key))
        return [models_api._build_model_catalog_entry("openrouter", "Anthropic", "anthropic/claude-opus-5.5",
                                                      "Claude Opus 5.5", source="OpenRouter")]

    async def fake_compatible(_client, provider_id, label, api_key, base_url, **_kwargs):
        seen.append((provider_id, api_key, base_url))
        return [models_api._build_model_catalog_entry(provider_id, label, "llama-4", "llama-4")]

    monkeypatch.setattr(models_api, "load_settings", lambda: copy.deepcopy(settings))
    monkeypatch.setattr(models_api, "_subscription_model_catalog", lambda *_a: {"items": [], "errors": [], "model_sources": []})
    monkeypatch.setattr(models_api, "_fetch_openrouter_model_catalog", fake_openrouter)
    monkeypatch.setattr(models_api, "_fetch_openai_compatible_model_catalog", fake_compatible)
    response = asyncio.run(models_api.api_model_catalog(None))
    return json.loads(response.body.decode("utf-8")), seen


def test_the_catalog_lists_the_same_model_once_per_connection(monkeypatch):
    payload, seen = _catalog(monkeypatch, {
        "OPENROUTER_API_KEY": "builtin-key", CONNECTIONS_KEY: [
            dict(BYOK), {"kind": "openai-compatible", "name": "vllm", "base_url": "https://vllm.example/v1"},
            {"kind": "openrouter", "name": "off", "api_key": "off-key", "enabled": False}]})
    items = {item["value"]: item for item in payload["items"]}
    assert set(items) == {"anthropic/claude-opus-5.5", "openrouter@byok::anthropic/claude-opus-5.5",
                          "openai-compatible@vllm::llama-4"}
    named = items["openrouter@byok::anthropic/claude-opus-5.5"]
    assert {key: named[key] for key in ("provider", "provider_label", "provider_id", "label")} == {
        "provider": "openrouter@byok", "provider_label": "OpenRouter · Claude credits",
        "provider_id": "openrouter@byok", "label": "OpenRouter · Claude credits · Claude Opus 5.5"}
    assert items["anthropic/claude-opus-5.5"]["provider"] == "Anthropic"  # built-in items are unchanged
    assert sorted(seen) == sorted([("openrouter", "builtin-key"), ("openrouter", BYOK["api_key"]),
                                   ("openai-compatible", "", "https://vllm.example/v1")])  # its own /models
    from ouroboros.gateway.management_contracts import ModelCatalogResponse
    from ouroboros.gateway.schema import validate_ingress

    assert not validate_ingress(payload, ModelCatalogResponse)  # the published shape carries named items


def _provider_test(payload):
    class _Request:
        async def json(self):
            return payload

    response = asyncio.run(models_api.api_provider_test(_Request()))
    return response.status_code, json.loads(response.body.decode("utf-8"))


@pytest.mark.parametrize("padding,placeholder", [("", "sk-or-v1..."), (" ", "sk-or-v1..."), (" ", " sk-or-v...")])
def test_provider_test_reaches_the_named_connection_with_its_draft(monkeypatch, padding, placeholder):
    probes = []

    def probe(self, model, *, settings, timeout=20.0):
        target = self._resolve_remote_target(model, settings=settings)
        probes.append((model, target["api_key"], target["connection"]))
        return {"ok": True, "status_code": 200, "exception_type": ""}

    saved = {"OPENROUTER_API_KEY": "builtin-key", "OUROBOROS_MODEL": "anthropic/claude-opus-5.5",
             CONNECTIONS_KEY: [{**BYOK, "api_key": padding + BYOK["api_key"], "enabled": False}]}
    monkeypatch.setattr(models_api, "load_settings", lambda: copy.deepcopy(saved))
    monkeypatch.setattr(LLMClient, "probe_provider_readiness", probe)
    # The saved, switched-off key: an explicit Test still reaches it; a placeholder keeps the saved value.
    assert _provider_test({"provider_id": "openrouter", "connection": "byok",
                           "overrides": {"api_key": placeholder}}) == (200, {"ok": True})
    # A draft row not saved yet is tested from its fields alone.
    assert _provider_test({"provider_id": "openrouter", "connection": "fresh",
                           "overrides": {"api_key": "draft-key"}}) == (200, {"ok": True})
    # Without a connection the built-in key is tested, as before.
    assert _provider_test({"provider_id": "openrouter"}) == (200, {"ok": True})
    assert probes == [("openrouter@byok::anthropic/claude-opus-5.5", BYOK["api_key"], "byok"),
                      ("openrouter@fresh::anthropic/claude-opus-5.5", "draft-key", "fresh"),
                      ("anthropic/claude-opus-5.5", "builtin-key", "")]
    assert saved[CONNECTIONS_KEY][0]["enabled"] is False  # nothing is saved


@pytest.mark.parametrize("kind", ["openai-compatible", "openrouter"])
def test_wizard_test_refuses_a_changed_connection_list_before_dispatch(tmp_path, monkeypatch, kind):
    from ouroboros import config
    from ouroboros.gateway import owner_settings
    from ouroboros.gateway.onboarding_host import api_onboarding_bootstrap
    from ouroboros.hopscotch import BASE_URL, PROFILE

    row = {"kind": kind, "name": "team", "label": "Original team", "api_key": "fixture-first-key"}
    model = "z-ai/glm-5.3"
    if kind == "openai-compatible":
        row.update(base_url=BASE_URL, profile=PROFILE)
        model = f"{kind}@team::{model}"
    settings = {CONNECTIONS_KEY: [row], "OUROBOROS_MODEL": model}
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    path = "/api/providers/test"
    app = Starlette(routes=[Route("/api/onboarding/bootstrap", api_onboarding_bootstrap),
                            Route(path, models_api.api_provider_test, methods=["POST"])])
    app.state.drive_root = tmp_path
    sends = []

    def probe(self, selected, *, settings):
        target = self._resolve_remote_target(selected, settings=settings)
        sends.append((target["connection"], target["api_key"]))
        return {"ok": True}

    monkeypatch.setattr(LLMClient, "probe_provider_readiness", probe)
    monkeypatch.setattr(models_api, "_discover_provider_test_model", lambda *_: pytest.fail("unexpected provider discovery"))
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    with TestClient(app) as client:
        def bootstrap():
            response = client.get("/api/onboarding/bootstrap")
            assert response.status_code == 200
            return response.json()["bootstrap"]["initialState"]

        def test_key(view, **changes):
            return client.post(path, json={"provider_id": kind, "connection": row["name"],
                                           "connections_if_unchanged": view["connections_if_unchanged"], "overrides": changes})

        def assert_sent(reply, key):
            assert reply.status_code == 200 and reply.json() == {"ok": True}
            assert sends == [(row["name"], key)]
            sends.clear()

        old = bootstrap()
        assert old["connections"][0]["label"] == "Original team"
        assert old["connections"][0]["api_key"] != row["api_key"]
        assert_sent(test_key(old), row["api_key"])

        changed = {**row, "label": "Different team", "api_key": "fixture-replaced-key"}
        disk = json.dumps({**settings, CONNECTIONS_KEY: [changed]})
        settings_path.write_text(disk, encoding="utf-8")
        stale = test_key(old)
        assert (stale.status_code, stale.json().get("code"), sends) == (409, "launch_rows_changed", [])
        assert "Reload setup" in stale.json()["error"]
        assert test_key(old, api_key="fixture-typed-replacement").status_code == 409 and not sends

        fresh = bootstrap()
        assert fresh["connections"][0]["label"] == changed["label"]
        read = owner_settings.settings_read_view
        reads = []

        def counted_read(**kwargs):
            reads.append(kwargs)
            return read(**kwargs)

        monkeypatch.setattr(owner_settings, "settings_read_view", counted_read)
        assert_sent(test_key(fresh), changed["api_key"])
        assert_sent(test_key(fresh, api_key="fixture-typed-replacement"), "fixture-typed-replacement")
        assert reads == [{"strict": True}] * 2
        assert settings_path.read_text(encoding="utf-8") == disk  # Test never saves the typed key


@pytest.mark.parametrize("payload,fragment", [
    ({"provider_id": "openrouter", "connection": "Bad Name"}, "connection must be"),
    ({"provider_id": "openrouter", "connection": "byok", "overrides": {"OPENROUTER_API_KEY": "k"}},
     "unsupported override keys"),
    ({"provider_id": "minimax", "connection": "cn", "overrides": {"api_key": "k", "region": "mars"}},
     "unknown MiniMax region"),
])
def test_provider_test_refuses_a_malformed_connection_request(monkeypatch, payload, fragment):
    monkeypatch.setattr(models_api, "load_settings", lambda: {})
    monkeypatch.setattr(LLMClient, "probe_provider_readiness", lambda *a, **k: pytest.fail("must not probe"))
    status, body = _provider_test(payload)
    assert status == 400 and fragment in body["error"]


def test_review_model_warning_reads_a_named_route_by_its_native_id(monkeypatch):
    from ouroboros.gateway import settings as gateway_settings

    monkeypatch.setattr(LLMClient, "openrouter_context_length", classmethod(lambda cls, *_a, **_k: 0))
    monkeypatch.setattr(LLMClient, "_CAPABILITIES_FETCH_OK", True)
    monkeypatch.setattr(LLMClient, "_CONTEXT_LENGTH_CACHE", {"anthropic/claude-opus-5.5": 1000000})
    assert gateway_settings._unrecognised_review_models(
        ["openrouter@byok::anthropic/claude-opus-5.5", "openrouter::anthropic/claude-opus-5.5"]) == []
    assert gateway_settings._unrecognised_review_models(["openrouter@byok::anthropic/claude-opus-5"]) == [
        "openrouter@byok::anthropic/claude-opus-5"]  # the twin: a truncated id is still named


def test_wizard_model_discovery_restores_only_the_selected_connection_secret(monkeypatch):
    from types import SimpleNamespace
    from ouroboros.gateway.secret_rows import mask_connections
    rows = [{"kind": "openai-compatible", "name": name, "base_url": "http://localhost:41001/v1",
             "api_key": f" fixture-{name}-key "} for name in ("alpha", "beta")]
    saved = copy.deepcopy(rows)
    monkeypatch.setattr(models_api, "load_settings", lambda: {CONNECTIONS_KEY: rows})
    sent = []

    async def discover(client, provider, label, key, url, *, target=None):
        sent.append((key, url))
        return [{"value": "openai-compatible::same-model"}]

    monkeypatch.setattr(models_api, "_fetch_openai_compatible_model_catalog", discover)
    for name, key in (("beta", mask_connections(rows)[1]["api_key"]), ("beta", " fixture..."),  # an earlier version's mask
                      ("alpha", ""), ("new", "x"), ("missing", "***set***")):
        async def body():
            return {"connection": name, "baseUrl": "http://localhost:41001/v1", "apiKey": key}
        response = asyncio.run(models_api.api_openai_compatible_models(SimpleNamespace(json=body)))
        assert response.status_code == 200
        assert json.loads(response.body) == {"models": ["same-model"]}
    assert sent == [(key, "http://localhost:41001/v1") for key in ("fixture-beta-key", "fixture-beta-key", "", "x", "")]
    assert rows == saved


@pytest.mark.parametrize("saved, key, expected", [
    ({"OPENAI_COMPATIBLE_API_KEY": "dedicated-key", "OPENAI_COMPATIBLE_BASE_URL": "https://saved.example/v1"}, "***set***", "dedicated-key"),
    ({"OPENAI_API_KEY": "legacy-key", "OPENAI_BASE_URL": "https://legacy.example/v1"}, "***set***", "legacy-key"),
    ({"OPENAI_COMPATIBLE_API_KEY": "saved-key", "OPENAI_COMPATIBLE_BASE_URL": "https://saved.example/v1"}, "", ""),
])
def test_wizard_discovery_resolves_the_builtin_secret_without_changing_settings(monkeypatch, saved, key, expected):
    from copy import deepcopy
    from types import SimpleNamespace

    # Discovery is explicit even when routing through Default is switched off.
    saved[CONNECTIONS_KEY] = [{"kind": "openai-compatible", "name": "default", "enabled": False}]
    before = deepcopy(saved)
    monkeypatch.setattr(models_api, "load_settings", lambda: dict(saved))
    sent = []

    async def discover(client, provider, label, api_key, url, *, target=None):
        sent.append((api_key, url, target))
        return [{"value": "openai-compatible::same-model"}]

    url = saved.get("OPENAI_COMPATIBLE_BASE_URL") or saved["OPENAI_BASE_URL"]

    async def body():
        return {"baseUrl": url, "apiKey": key}

    monkeypatch.setattr(models_api, "_fetch_openai_compatible_model_catalog", discover)
    response = asyncio.run(models_api.api_openai_compatible_models(SimpleNamespace(json=body)))
    assert response.status_code == 200 and json.loads(response.body) == {"models": ["same-model"]}
    assert sent == [(expected, url, None)]  # the built-in pair lends its key alone, never its resolved headers
    assert saved == before


@pytest.mark.parametrize("body", [
    {"baseUrl": "https://elsewhere.example/v1", "apiKey": "***set***"},
    {"baseUrl": "https://elsewhere.example/v1", "apiKey": "***set***", "connection": "beta"},
    {"baseUrl": "https://elsewhere.example/v1", "apiKey": "saved-be...", "connection": "beta"},
])
def test_wizard_discovery_never_sends_a_saved_key_to_another_endpoint(monkeypatch, body):
    from types import SimpleNamespace

    # Any page can post here on a loopback install without a password: a placeholder must not
    # carry the saved key to an address it was not saved with. A changed address needs its key again.
    monkeypatch.setattr(models_api, "load_settings", lambda: {
        "OPENAI_COMPATIBLE_API_KEY": "saved-builtin-key", "OPENAI_COMPATIBLE_BASE_URL": "https://saved.example/v1",
        CONNECTIONS_KEY: [{"kind": "openai-compatible", "name": "beta", "base_url": "https://beta.example/v1",
                           "api_key": "saved-beta-key"}]})
    sent = []

    async def discover(client, provider, label, api_key, url, *, target=None):
        sent.append((api_key, url))
        return []

    async def read():
        return body

    monkeypatch.setattr(models_api, "_fetch_openai_compatible_model_catalog", discover)
    response = asyncio.run(models_api.api_openai_compatible_models(SimpleNamespace(json=read)))
    assert response.status_code == 400 and json.loads(response.body)["code"] == "masked_key_endpoint_changed"
    assert sent == []


def _discover(monkeypatch, settings, body):
    from types import SimpleNamespace

    monkeypatch.setattr(models_api, "load_settings", lambda: copy.deepcopy(settings))
    sent = []

    async def discover(client, provider, label, api_key, url, *, target=None):
        sent.append((api_key, url))
        return []

    async def read():
        return body

    monkeypatch.setattr(models_api, "_fetch_openai_compatible_model_catalog", discover)
    response = asyncio.run(models_api.api_openai_compatible_models(SimpleNamespace(json=read)))
    return response.status_code, json.loads(response.body), sent


@pytest.mark.parametrize("dedicated_url, legacy_url", [
    ("https://dedicated.example/v1", "https://legacy.example/v1"),
    ("https://same.example/v1", "https://same.example/v1"),  # one address, two keys: the URL cannot tell them apart
])
def test_discovery_keeps_the_key_of_the_pair_the_draft_selects(monkeypatch, dedicated_url, legacy_url):
    """#2497: both pairs saved; a draft that cleared the dedicated address reaches the legacy pair, so its kept key
    is the legacy one, named by ``apiKeySetting``, never the saved effective (dedicated) key; restoring it
    selects the dedicated key again. A pair's kept key still goes only to the address saved with it."""
    saved = {"OPENAI_COMPATIBLE_BASE_URL": dedicated_url, "OPENAI_COMPATIBLE_API_KEY": "dedicated-key",
             "OPENAI_BASE_URL": legacy_url, "OPENAI_API_KEY": "legacy-key"}
    for setting, url, key in (("OPENAI_API_KEY", legacy_url, "legacy-key"),
                              ("OPENAI_COMPATIBLE_API_KEY", dedicated_url, "dedicated-key")):
        status, _body, sent = _discover(monkeypatch, saved, {"baseUrl": url, "apiKey": "***set***", "apiKeySetting": setting})
        assert (status, sent) == (200, [(key, url)])
    if dedicated_url != legacy_url:
        status, body, sent = _discover(monkeypatch, saved, {"baseUrl": dedicated_url, "apiKey": "***set***",
                                                            "apiKeySetting": "OPENAI_API_KEY"})
        assert (status, body.get("code"), sent) == (400, "masked_key_endpoint_changed", [])


@pytest.mark.parametrize("selector", [{"apiKeySetting": "ANTHROPIC_API_KEY"}, {"apiKeySetting": ["OPENAI_API_KEY"]},
                                      {"apiKeySetting": "OPENAI_API_KEY", "connection": "beta"}])
def test_discovery_refuses_an_unknown_or_misplaced_pair_selector(monkeypatch, selector):
    status, body, sent = _discover(monkeypatch, _SAVED_ENDPOINTS,
                                   {"baseUrl": "https://saved.example/v1", "apiKey": "***set***", **selector})
    assert (status, sent) == (400, []) and "apiKeySetting" in body["error"]


_SAVED_ENDPOINTS = {
    "OPENAI_COMPATIBLE_API_KEY": "saved-builtin-key", "OPENAI_COMPATIBLE_BASE_URL": "https://saved.example/v1",
    CONNECTIONS_KEY: [{"kind": "openai-compatible", "name": "beta", "base_url": "https://beta.example/v1",
                       "api_key": "saved-beta-key"}]}


@pytest.mark.parametrize("second_name, key", [("beta", "typed-key"), (" beta ", "saved-be...")],
                         ids=["exact-name-typed-key", "padded-name-returned-mask"])
def test_duplicate_connection_name_stops_listing_and_test_before_dispatch(monkeypatch, second_name, key):
    settings = copy.deepcopy(_SAVED_ENDPOINTS)
    row = settings[CONNECTIONS_KEY][0]
    row["label"] = "Test one"
    settings[CONNECTIONS_KEY].append({**row, "name": second_name, "label": "Test two", "api_key": "another-key"})
    probes = []
    monkeypatch.setattr(models_api, "_run_provider_test_with_settings", lambda *args: probes.append(args) or {"ok": True})
    status, listing, sent = _discover(monkeypatch, settings, {
        "connection": "beta", "apiKey": key, "baseUrl": row["base_url"]})
    assert (status, sent) == (400, [])
    status, body = _provider_test({"provider_id": "openai-compatible", "connection": "beta",
                                   "overrides": {"api_key": key}})
    assert (status, body.get("code"), probes) == (400, "duplicate_connection_name", [])
    assert listing["error"] == body["error"]
    assert isinstance(body["error"], str) and CONNECTIONS_KEY in body["error"]


def test_a_namesake_of_another_kind_is_no_duplicate_for_listing_or_test(monkeypatch):
    """Both endpoints use the compatible key even when an OpenRouter row with the same name comes first."""
    settings = {**copy.deepcopy(_SAVED_ENDPOINTS), "OUROBOROS_MODEL": "openai-compatible@beta::llama-4"}
    settings[CONNECTIONS_KEY].insert(0, {"kind": "openrouter", "name": "beta", "api_key": "saved-router-key"})
    beta = settings[CONNECTIONS_KEY][1]
    probed = []

    def probe(self, model, *, settings, timeout=20.0):
        target = self._resolve_remote_target(model, settings=settings)
        probed.append((model, target["api_key"], target["base_url"]))
        return {"ok": True}

    monkeypatch.setattr(LLMClient, "probe_provider_readiness", probe)
    assert _discover(monkeypatch, settings, {
        "connection": "beta", "apiKey": "saved-be...", "baseUrl": beta["base_url"]}) == (
            200, {"models": []}, [(beta["api_key"], beta["base_url"])])
    assert _provider_test({"provider_id": "openai-compatible", "connection": "beta",
                           "overrides": {"api_key": "saved-be..."}}) == (200, {"ok": True})
    assert probed == [(settings["OUROBOROS_MODEL"], beta["api_key"], beta["base_url"])]


def test_listing_reads_settings_off_the_event_loop_for_a_typed_key(monkeypatch):
    import threading

    reads = []
    reader = models_api.skill_settings

    def observe(load):
        reads.append(threading.get_ident())
        return reader(load)

    monkeypatch.setattr(models_api, "skill_settings", observe)
    status, _, sent = _discover(monkeypatch, {}, {"apiKey": "typed-key", "baseUrl": "https://example.invalid/v1"})
    assert status == 200 and sent == [("typed-key", "https://example.invalid/v1")]
    assert reads and threading.get_ident() not in reads


@pytest.mark.parametrize("name", ["", "beta"])
def test_only_an_explicit_key_can_follow_a_changed_address(monkeypatch, name):
    saved = copy.deepcopy(_SAVED_ENDPOINTS)
    field, address = ("api_key", "base_url") if name else ("OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL")
    (saved[CONNECTIONS_KEY][0] if name else saved)[field] = " \r\nABCDE-secret"
    new_url = "https://other.example/v1"
    probes = []
    monkeypatch.setattr(models_api, "_run_provider_test_with_settings", lambda *args: probes.append(args) or {"ok": True})
    for value in (" \r\nABCDE...", " ABCDE...", " Bonjour..."):
        status, _, sent = _discover(monkeypatch, saved, {"connection": name, "apiKey": value, "baseUrl": new_url})
        result = models_api._run_provider_test("openai-compatible", {field: value, address: new_url}, name)
        if value == " Bonjour...":
            assert (status, sent, len(probes)) == (200, [("Bonjour...", new_url)], 1)
        else:
            assert (status, sent, result.get("code"), probes) == (400, [], "masked_key_endpoint_changed", [])


@pytest.mark.parametrize("connection, requested, same", [
    ("", "https://SAVED.example:443/v1/", True),
    ("", "https://saved.example/v1/", True),
    ("beta", "https://Beta.Example:443/v1", True),
    ("", "http://saved.example/v1", False),  # plain HTTP is not the TLS endpoint the key was saved for
    ("", "https://saved.example:8443/v1", False),
    ("", "https://saved.example/v2", False),
    ("beta", "https://other.example/v1", False),
])
def test_discovery_and_provider_test_bind_a_saved_key_to_one_endpoint_identity(monkeypatch, connection, requested, same):
    """#2574: a kept key goes to the endpoint it was saved for, spelled any equivalent way, and nowhere else."""
    from types import SimpleNamespace

    monkeypatch.setattr(models_api, "load_settings", lambda: copy.deepcopy(_SAVED_ENDPOINTS))
    sent, probed = [], []

    async def discover(client, provider, label, api_key, url, *, target=None):
        sent.append((api_key, url))
        return []

    async def read():
        return {"baseUrl": requested, "apiKey": "***set***", **({"connection": connection} if connection else {})}

    monkeypatch.setattr(models_api, "_fetch_openai_compatible_model_catalog", discover)
    monkeypatch.setattr(models_api, "_run_provider_test_with_settings", lambda *args: probed.append(args) or {"ok": True})
    response = asyncio.run(models_api.api_openai_compatible_models(SimpleNamespace(json=read)))
    key = "saved-beta-key" if connection else "saved-builtin-key"
    assert (response.status_code, sent) == ((200, [(key, requested)]) if same else (400, []))
    # Provider Test of the same draft address keeps or refuses that key by the same identity.
    tested = models_api._run_provider_test(
        "openai-compatible", {"base_url" if connection else "OPENAI_COMPATIBLE_BASE_URL": requested},
        *((connection,) if connection else ()))
    assert (tested.get("code") != "masked_key_endpoint_changed", len(probed)) == (same, int(same))


# --- OpenAI's API (``api_surface``, the owner's choice of 16.11.2026) ---------------------------------------
# A key new to this install is saved on Responses; a key the settings read already sees, saved earlier or from
# the environment, keeps what it reads (Chat Completions when never chosen); a value outside the closed set saves
# nothing. The page's strip reads the flat value and the row's field. Provider Test sends its one probe through
# the API its draft names. Keys are fixtures; only the physical client is fake.

OPENAI_ROW = {"kind": "openai", "name": "work", "api_key": "sk-proj-work-0123456789"}


def _post_ok(client, body):
    response = client.post("/api/settings", json=body)
    assert response.status_code == 200, response.text
    return client.get("/api/settings").json()


def test_a_new_openai_key_is_saved_on_responses_and_then_keeps_its_api(settings_client):
    client, on_disk, saved = settings_client
    key, surface_key = "OPENAI_API_KEY", "OPENAI_API_SURFACE"
    first = _post_ok(client, {key: "sk-proj-new-0123456789"})
    assert first[surface_key] == saved[surface_key] == on_disk[surface_key] == "responses"
    for body, surface in (({key: "sk-proj-next-0123456789"}, "responses"),
                          ({surface_key: " Chat_Completions "}, "chat_completions"),
                          ({key: "sk-proj-third-0123456789"}, "chat_completions")):
        shown = _post_ok(client, body)
        assert (surface_key in saved) == (surface_key in body)
        assert shown[surface_key] == on_disk[surface_key] == surface


@pytest.mark.parametrize("in_document", [True, False], ids=["saved", "environment"])
def test_an_openai_key_already_read_stays_on_chat_completions(settings_client, monkeypatch, in_document):
    import server as srv
    from ouroboros.provider_models import openai_api_surface

    client, on_disk, saved = settings_client
    key, surface_key = "OPENAI_API_KEY", "OPENAI_API_SURFACE"
    launch = {} if in_document else {key: "sk-proj-old-0123456789"}
    if in_document:
        on_disk.update({key: "sk-proj-old-0123456789", surface_key: ""})
    def load():
        return {surface_key: "", **launch, **copy.deepcopy(on_disk)}

    gateway = srv._gateway_settings
    monkeypatch.setattr(srv, "load_settings", load)
    monkeypatch.setattr(gateway, "_owner_read_settings_raw", lambda: copy.deepcopy(on_disk))
    monkeypatch.setattr(gateway, "settings_read_view", lambda **_: (load(), copy.deepcopy(on_disk)))
    shown = _post_ok(client, {key: "sk-proj-typed-0123456789"})
    assert saved[key] == "sk-proj-typed-0123456789" and surface_key not in saved
    assert (surface_key in on_disk) is in_document  # no change to the source that selected the API
    assert openai_api_surface(shown[surface_key]) == "chat_completions"


def test_a_new_named_openai_row_is_saved_on_responses_and_a_kept_row_keeps_its_api(settings_client):
    client, on_disk, saved = settings_client
    on_disk[CONNECTIONS_KEY] = [dict(BYOK), {"kind": "openai", "name": "old", "api_key": "sk-proj-old-0123456789"}]

    def surfaces():
        return {row["name"]: row.get("api_surface", "") for row in saved[CONNECTIONS_KEY] if row["kind"] == "openai"}

    rows = client.get("/api/settings").json()[CONNECTIONS_KEY]  # masked, as the page reposts them
    rows = _post_ok(client, {CONNECTIONS_KEY: rows + [dict(OPENAI_ROW)]})[CONNECTIONS_KEY]
    assert surfaces() == {"old": "", "work": "responses"}
    assert {row["name"]: row.get("api_surface", "") for row in rows if row["kind"] == "openai"} == surfaces()
    chosen = {"old": "responses", "work": "chat_completions"}  # the strip writes the row's own field
    _post_ok(client, {CONNECTIONS_KEY: [{**row, "api_surface": chosen[row["name"]]} if row["name"] in chosen else row
                                        for row in rows]})
    assert surfaces() == chosen and saved[CONNECTIONS_KEY][1]["api_key"] == "sk-proj-old-0123456789"


@pytest.mark.parametrize("body,fragment", [
    ({"OPENAI_API_KEY": "sk-proj-new-0123456789", "OPENAI_API_SURFACE": "auto"},
     "OPENAI_API_SURFACE must be chat_completions or responses."),
    ({CONNECTIONS_KEY: [dict(BYOK), {**OPENAI_ROW, "api_surface": "assistants"}]},
     "api_surface must be chat_completions or responses."),
])
def test_an_openai_api_outside_the_closed_set_saves_nothing(settings_client, body, fragment):
    client, on_disk, saved = settings_client
    before = copy.deepcopy(on_disk)
    response = client.post("/api/settings", json=body)
    assert response.status_code == 400 and fragment in response.json()["error"]
    assert saved == {} and on_disk == before


class _Reply:
    def __init__(self, payload):
        self.payload = payload

    def model_dump(self, **_kwargs):
        return copy.deepcopy(self.payload)


class _OpenAIPeer:
    """The physical OpenAI client: each send's API and payload, answered with one call of the test function."""

    def __init__(self):
        import types

        self.sends = []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._chat))
        self.responses = types.SimpleNamespace(create=self._responses)

    def with_options(self, **_kwargs):
        return self

    def _chat(self, **payload):
        self.sends.append(("chat.completions", payload))
        return _Reply({"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                                    "tool_calls": [{"id": "c1", "type": "custom", "custom": {
                                        "name": "provider_test", "input": '{"ok":true}'}}]}}]})

    def _responses(self, **payload):
        self.sends.append(("responses", payload))
        return _Reply({"status": "completed", "output": [{
            "type": "function_call", "call_id": "c1", "name": "provider_test", "arguments": '{"ok":true}',
            "status": "completed"}], "usage": {"input_tokens": 3, "output_tokens": 2}})


@pytest.fixture()
def openai_peer(monkeypatch):
    import ouroboros.llm_attempt as llm_attempt

    peer, targets = _OpenAIPeer(), []
    monkeypatch.setattr(llm_attempt, "execute_physical_attempt", lambda _request, send, **_options: send())
    monkeypatch.setattr(LLMClient, "_new_remote_client", lambda _self, target: targets.append(target) or peer)
    return peer, targets


def test_provider_test_probes_through_the_api_its_draft_names(monkeypatch, openai_peer):
    peer, targets = openai_peer
    saved = {"OPENAI_API_KEY": "sk-proj-builtin-0123456789", CONNECTIONS_KEY: [dict(OPENAI_ROW)]}
    monkeypatch.setattr(models_api, "load_settings", lambda: copy.deepcopy(saved))
    for payload, surface, model in (
            ({"provider_id": "openai"}, "chat.completions", "gpt-5.6-terra"),  # never chosen: Chat, its own profile
            ({"provider_id": "openai", "overrides": {"OPENAI_API_SURFACE": "responses"}}, "responses", "gpt-6.1-terra"),
            ({"provider_id": "openai", "connection": "work", "overrides": {"api_surface": "responses"}},
             "responses", "gpt-6.1-terra"),
            ({"provider_id": "openai", "connection": "work"}, "chat.completions", "gpt-5.6-terra")):
        assert _provider_test(payload) == (200, {"ok": True}), payload
        api, sent = peer.sends.pop()
        setting = {"chat.completions": "chat_completions"}.get(surface, surface)  # the target keeps the choice's spelling
        assert (api, sent["model"], targets[-1]["api_surface"]) == (surface, model, setting)
        assert ("input" in sent, sent["tool_choice"]) == (surface == "responses", "required")
        assert [tool["type"] for tool in sent["tools"]] == ["function" if surface == "responses" else "custom"]
        assert targets[-1]["api_key"] == (OPENAI_ROW["api_key"] if "connection" in payload else saved["OPENAI_API_KEY"])
    assert peer.sends == [] and saved[CONNECTIONS_KEY] == [OPENAI_ROW]  # one send each; nothing is saved


@pytest.mark.parametrize("payload", [
    {"provider_id": "openai", "overrides": {"OPENAI_API_SURFACE": "auto"}},
    {"provider_id": "openai", "connection": "work", "overrides": {"api_surface": "assistants"}},
])
def test_provider_test_refuses_an_openai_api_outside_the_closed_set(monkeypatch, openai_peer, payload):
    peer, targets = openai_peer
    monkeypatch.setattr(models_api, "load_settings", lambda: {"OPENAI_API_KEY": "sk-proj-builtin-0123456789",
                                                              CONNECTIONS_KEY: [dict(OPENAI_ROW)]})
    assert _provider_test(payload) == (400, {"error": "unknown OpenAI API"})
    assert peer.sends == [] and targets == []


def test_a_draft_not_saved_yet_is_tested_on_the_api_its_save_would_store(monkeypatch, openai_peer):
    """Test and Save resolve a new draft by one rule (``seed_new_api_surfaces``): a named row or a built-in key the
    install does not hold yet is tested on Responses, as its save stores it; a saved row or key that never chose
    keeps Chat Completions in both, and an explicit choice stands as written."""
    peer, targets = openai_peer
    saved = {CONNECTIONS_KEY: [{"kind": "openai", "name": "old", "api_key": "sk-proj-old-0123456789"}]}
    monkeypatch.setattr(models_api, "load_settings", lambda: copy.deepcopy(saved))
    for payload, surface in (
            ({"provider_id": "openai", "connection": "work", "overrides": {"api_key": "sk-proj-new-0123456789"}},
             "responses"),
            ({"provider_id": "openai", "overrides": {"OPENAI_API_KEY": "sk-proj-first-0123456789"}}, "responses"),
            ({"provider_id": "openai", "connection": "old"}, "chat_completions"),
            ({"provider_id": "openai", "connection": "work", "overrides": {
                "api_key": "sk-proj-new-0123456789", "api_surface": "chat_completions"}}, "chat_completions")):
        assert _provider_test(payload) == (200, {"ok": True}), payload
        assert targets[-1]["api_surface"] == surface, payload
    saved["OPENAI_API_KEY"] = "sk-proj-kept-0123456789"  # a key the install holds is no longer new
    assert _provider_test({"provider_id": "openai", "overrides": {"OPENAI_API_KEY": "sk-proj-typed-0123456789"}})[0] == 200
    assert targets[-1]["api_surface"] == "chat_completions" and len(peer.sends) == 5


def test_provider_test_never_borrows_a_model_its_key_s_api_cannot_call(monkeypatch, openai_peer):
    """A Chat key with no route of its own is tested on its own profile, not on the Sol 6.1 another key runs on
    Responses; a key on the same API still lends its route, and a key's own route always wins."""
    peer, targets = openai_peer
    saved = {"OPENAI_API_KEY": "sk-proj-builtin-0123456789", "OUROBOROS_MODEL": "openai@work::gpt-6.1-sol",
             CONNECTIONS_KEY: [{**OPENAI_ROW, "api_surface": "responses"},
                               {"kind": "openai", "name": "twin", "api_key": "sk-proj-twin-0123456789",
                                "api_surface": "responses"}]}
    monkeypatch.setattr(models_api, "load_settings", lambda: copy.deepcopy(saved))
    for payload, model in (({"provider_id": "openai"}, "gpt-5.6-terra"),
                           ({"provider_id": "openai", "connection": "twin"}, "gpt-6.1-sol"),
                           ({"provider_id": "openai", "connection": "work"}, "gpt-6.1-sol")):
        assert _provider_test(payload) == (200, {"ok": True}), payload
        assert peer.sends.pop()[1]["model"] == model, payload
