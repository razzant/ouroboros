"""Account status reads metadata; only launch preparation probes executables."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import claudexor_daemon as owned
from ouroboros import claudexor_runtime as runtime
from ouroboros.gateway.claudexor_accounts import api_claudexor_status
from ouroboros.gateway.models import api_model_catalog


@pytest.fixture
def metadata_engine(monkeypatch, tmp_path):
    """Real descriptor discovery and gateway HTTP, with no engine or vendor process."""
    from ouroboros.gateways import claudexor as wire

    config_dir = tmp_path / "claudexor"
    monkeypatch.setattr(owned, "owned_config_dir", lambda: config_dir)
    calls = []
    # Ready-event acquisition is covered in test_harness_program_facts; this home measures the status/catalog request.
    monkeypatch.setattr("ouroboros.harness_program_facts._launch", lambda *_: None)

    def forbidden(*_args, **_kwargs):
        pytest.fail("metadata must not start, install, reconcile or use the operator engine")

    monkeypatch.setattr(owned.OwnedClaudexorDaemon, "ensure_running", forbidden)
    monkeypatch.setattr(owned.OwnedClaudexorDaemon, "reconcile_rotation", forbidden)
    monkeypatch.setattr(runtime.ClaudexorRuntimeManager, "ensure", forbidden)
    monkeypatch.setattr(owned.subprocess, "Popen", forbidden)
    monkeypatch.setattr(wire, "discover_daemon", forbidden)
    state = {"reachable": True, "handshake_error": False, "accounts_view": False,
             "engine_version": wire.CLAUDEXOR_MIN_VERSION}

    def respond(request):
        calls.append((request.method, request.url.path, dict(request.url.params)))
        assert request.headers["Authorization"] == "Bearer fixture-owned-token"
        if not state["reachable"]:
            raise httpx.ConnectError("owned engine is stopped", request=request)
        if request.url.path == "/v2/handshake":
            return httpx.Response(200, json={"compatible": not state["handshake_error"],
                "protocolMajor": wire.CLAUDEXOR_PROTOCOL_MAJOR,
                "engine": {"version": state["engine_version"]}})
        if request.url.path == "/v2/operations" and "operations" in state:
            return httpx.Response(200, json={"operations": deepcopy(state["operations"])})
        if request.url.path == "/v2/operations":
            return httpx.Response(200, json={"operations": [
                {"method": "GET", "path": path, "parameters": [
                    {"name": "view", "location": "query", "enum": ["accounts"]}]}
                for path in ("/v2/model-sources", "/v2/model-sources/:id/models", "/v2/harnesses/:id/models")
            ] if state["accounts_view"] else []})
        if request.url.path in state.get("responses", {}):
            answer = state["responses"][request.url.path]
            # A callable is a non-200 engine answer, e.g. a typed ControlProblem.
            return answer(request) if callable(answer) else httpx.Response(200, json=deepcopy(answer))
        if request.url.path == "/v2/model-sources":
            return httpx.Response(200, json={"sources": [{"id": "codex", "label": "Codex",
                "credentialHarness": "codex"}]})
        assert request.url.path == "/v2/model-sources/codex/models"
        return httpx.Response(200, json={"source": "codex", "credentialProfileId": "account-a",
            "accountFingerprint": "identity-a", "provenance": "fixture exact catalog",
            "observedAt": "2026-09-07T00:00:00Z", "models": [{"id": "exact-model",
                "contextWindow": 272000, "maxContextWindow": 872000}]})

    original_init = wire.ClaudexorGateway.__init__
    clients = []

    def initialize(gateway, endpoint):
        original_init(gateway, endpoint)
        gateway._client.close()
        gateway._client = httpx.Client(base_url="http://127.0.0.1:1",
            headers={"Authorization": f"Bearer {endpoint.token}"},
            transport=httpx.MockTransport(respond))
        clients.append(gateway._client)

    monkeypatch.setattr(wire.ClaudexorGateway, "__init__", initialize)

    def provision():
        descriptor = config_dir / "daemon" / "control-api.json"
        descriptor.parent.mkdir(parents=True)
        token = config_dir / "daemon" / "token"
        token.write_text("fixture-owned-token", encoding="utf-8")
        descriptor.write_text(json.dumps({"host": "127.0.0.1", "port": 1,
            "tokenPath": str(token)}), encoding="utf-8")

    return state, calls, clients, provision, config_dir


@pytest.mark.parametrize("provisioned", [False, True])
@pytest.mark.parametrize("query", ["", "?view=sources", "?source_id=codex&credential_profile_id=account-a",
    "?harness_id=cursor&contexts=1"])
def test_catalog_get_cold_or_stopped_never_starts_engine(metadata_engine, monkeypatch, query, provisioned):
    from ouroboros.gateway import models

    state, calls, clients, provision, config_dir = metadata_engine
    monkeypatch.setattr(models, "load_settings", lambda: {})
    if provisioned:
        provision()
        state["reachable"] = False
    before = sorted(str(path) for path in config_dir.rglob("*"))
    app = Starlette(routes=[Route("/api/model-catalog", api_model_catalog)])
    with TestClient(app) as client:
        payload = client.get("/api/model-catalog" + query).json()
    assert payload["items"] == [] and payload["model_sources"] == []
    if provisioned or "source_id" in query or "contexts=1" in query:
        assert payload["errors"][0]["code"] == (
            "daemon_unreachable" if provisioned else "daemon_not_discovered")
    else:
        assert payload["errors"] == [] and calls == []
    if "contexts=1" in query:
        row = payload["session_catalog"]
        assert row["id"] == "cursor" and row["models"] == [] and row["model_contexts"] == "unread"
        assert "context_account_scope" not in row
    assert sorted(str(path) for path in config_dir.rglob("*")) == before
    assert all(client.is_closed for client in clients)


@pytest.mark.parametrize("accounts_view", [False, True])
def test_source_choices_read_only_the_engines_declared_transports(metadata_engine, monkeypatch, accounts_view):
    from ouroboros.gateway import models

    state, calls, _, provision, _ = metadata_engine
    provision()
    state["accounts_view"] = accounts_view
    source = {"id": "raw-models", "label": "Subscription", "credentialHarness": "codex"}
    state["responses"] = {"/v2/model-sources": {"sources": [source]}}
    monkeypatch.setattr(models, "load_settings", lambda: pytest.fail("source choices must not load API providers"))
    app = Starlette(routes=[Route("/api/model-catalog", api_model_catalog)])
    with TestClient(app) as client:
        response = client.get("/api/model-catalog?view=sources")
        assert response.status_code == 200
        assert response.json() == {"items": [], "errors": [], "model_sources": [source], "model_sources_complete": True}
        assert client.get("/api/model-catalog?view=sources&source_id=raw-models").status_code == 400
    assert calls == [("POST", "/v2/handshake", {}), ("GET", "/v2/operations", {}),
                     ("GET", "/v2/model-sources", {"view": "accounts"} if accounts_view else {})]


def test_warm_owned_metadata_preserves_models_profiles_and_closes(metadata_engine):
    from ouroboros.llm import LLMClient

    _, calls, clients, provision, _ = metadata_engine
    provision()
    app = Starlette(routes=[Route("/api/model-catalog", api_model_catalog)])
    with TestClient(app) as client:
        payload = client.get("/api/model-catalog?source_id=codex&credential_profile_id=account-a").json()
    assert payload["errors"] == []
    assert payload["items"][0]["value"] == "claudexor::codex=exact-model"
    assert payload["items"][0]["credential_profile_id"] == "account-a"
    assert LLMClient.claudexor_model_sources()["sources"][0]["id"] == "codex"
    catalog = LLMClient.claudexor_model_catalog("codex", "account-a", requested_model="exact-model")
    assert catalog["models"][0]["maxContextWindow"] == 872000
    assert calls[-1][2] == {"credentialProfileId": "account-a", "requestedModel": "exact-model"}
    assert sum(path == "/v2/handshake" for _, path, _ in calls) == 3
    assert len(clients) == 3 and all(client.is_closed for client in clients)


@pytest.mark.parametrize("pin", ["", "account-b"])
@pytest.mark.parametrize("account_view", [False, True])
def test_selected_session_catalog_reads_just_its_harness_and_pin(metadata_engine, account_view, pin):
    state, calls, clients, provision, _ = metadata_engine
    provision()
    state["accounts_view"] = account_view
    route = "/v2/harnesses/other/models"
    profiles = [pin] if pin else ["account-a", "account-b"]
    envelope = {"harnessId": "other", "partial": False, "accounts": [
        {"credentialProfileId": profile, "availability": "available", "catalog": {
            "models": [{"id": profile + "-only"}], "sourceProgram": {"version": "2"}}} for profile in profiles]}
    state["responses"] = {route: envelope if account_view else {"models": [{"id": "legacy"}]}}
    app = Starlette(routes=[Route("/api/model-catalog", api_model_catalog)])
    with TestClient(app) as client:
        response = client.get("/api/model-catalog", params={"harness_id": "other",
                              **({"credential_profile_id": pin} if pin else {})})
    body = response.json()
    row = body["session_catalog"]
    assert response.status_code == 200 and row["id"] == "other" and body["items"] == [] and body["model_sources"] == []
    reads = [call for call in calls if call[1] not in ("/v2/handshake", "/v2/operations")]
    if pin and not account_view:
        assert reads == [] and row["models"] == [] and body["errors"][0]["code"] == "profile_catalog_unsupported"
    else:
        query = {"view": "accounts", **({"credentialProfileId": pin} if pin else {})} if account_view else {}
        assert reads == [("GET", route, query)] and not body["errors"]
        if account_view:
            assert row["model_catalog"] == envelope
            assert [m["credential_profile_id"] for m in row["models"]] == profiles
        else:
            assert row["models"] == [{"id": "legacy"}]
    assert all(client.is_closed for client in clients)


def test_account_catalog_view_reaches_raw_http_without_affecting_execution_discovery(metadata_engine):
    from ouroboros.llm import LLMClient

    state, calls, clients, provision, _ = metadata_engine
    state["accounts_view"] = True
    envelope = {"source": "codex", "partial": True, "accounts": [
        {"credentialProfileId": "account-a", "availability": "available", "problem": None,
         "catalog": {"source": "codex", "credentialProfileId": "account-a", "observedAt": None,
                     "provenance": "fixture", "models": [{"id": "exact-model"}]}},
        {"credentialProfileId": "account-b", "availability": "unknown", "catalog": None,
         "problem": {"code": "model_catalog_unavailable", "message": "Read failed"}},
    ]}
    state["responses"] = {"/v2/model-sources/codex/models": envelope}
    provision()
    app = Starlette(routes=[Route("/api/model-catalog", api_model_catalog)])
    with TestClient(app) as client:
        payload = client.get("/api/model-catalog?source_id=codex").json()
    assert payload["account_catalogs"] == [envelope]
    assert payload["items"][0]["observed_at"] is None and payload["partial"] is True
    assert ("GET", "/v2/model-sources", {"view": "accounts"}) in calls
    assert calls[-1] == ("GET", "/v2/model-sources/codex/models", {"view": "accounts"})
    LLMClient.claudexor_model_catalog("codex", "account-a", requested_model="exact-model")
    assert calls[-1][2] == {"credentialProfileId": "account-a", "requestedModel": "exact-model"}
    assert all(client.is_closed for client in clients)


@pytest.mark.parametrize("account_view,wire_mode", [(False, "legacy"), (True, "stub"), (True, "http")])
def test_status_native_models_reuse_negotiated_account_catalog(metadata_engine, monkeypatch, account_view, wire_mode):
    from ouroboros.gateway.claudexor_accounts import _status_payload

    state, calls, clients, provision, _ = metadata_engine
    state["accounts_view"] = account_view
    records = [
        {"credentialProfileId": profile, "availability": availability, "problem": None,
         "catalog": {"harnessId": "codex", "credentialProfileId": profile, "source": "manifest",
                     "verifiedAgainst": "fixture-v1", "provenance": "manifest", "observedAt": None,
                     "sourceProgram": {"path": "/vendor/program", "version": "2.0.0"},
                     "models": [{"id": model, "processing": {"modes": modes, "eligible": None}}]}}
        for profile, availability, model, modes in (
            ("account-a", "available", "model-a", ["standard"]),
            ("account-b", "unavailable", "model-b", ["standard", "fast"]))
    ]
    records.append({"credentialProfileId": "account-c", "availability": "unknown", "catalog": None,
                    "problem": {"code": "model_catalog_unavailable", "message": "Could not read catalog"}})
    envelope = {"harnessId": "codex", "accounts": records, "partial": True}
    state["responses"] = {
        "/v2/agent-capabilities": {"harnesses": [{"id": "codex", "displayName": "Codex", "enabled": True}]},
        "/v2/harnesses": {"harnesses": []},
        "/v2/credential-profiles": {"profiles": [], "harnessAccounts": [], "accountPools": []},
        "/v2/quota": {"snapshots": [], "absences": []},
        "/v2/harnesses/codex/models": envelope if account_view else {"harnessId": "codex", "models": [{"id": "legacy"}]},
    }
    if wire_mode == "stub":
        from ouroboros.gateways.claudexor import ClaudexorGateway

        def catalog_stub(gateway, harness, *, view):
            assert harness == "codex" and view == "accounts"
            calls.append(("STUB", "/v2/harnesses/codex/models", {"view": view}))
            return deepcopy(envelope)

        monkeypatch.setattr(ClaudexorGateway, "harness_model_catalog", catalog_stub, raising=False)
    monkeypatch.setattr(owned, "get_owned_daemon", lambda: SimpleNamespace(status_dict=lambda: {"state": "running"}))
    provision()
    payload = _status_payload(include_models=True)
    assert payload["reads"] == dict.fromkeys(("catalog", "accounts", "quota"), "ok")
    harness, = payload["harnesses"]
    if account_view:
        assert harness["model_catalog"] == envelope
        assert [(model["id"], model["credential_profile_id"], model["availability"]) for model in harness["models"]] == [
            ("model-a", "account-a", "available"), ("model-b", "account-b", "unavailable")]
        assert all(model["observed_at"] is None and model["catalog_source"] == "manifest" for model in harness["models"])
        assert all("sourceProgram" not in model for model in harness["models"])
        assert harness["model_catalog"]["accounts"][0]["catalog"]["sourceProgram"] == {"path": "/vendor/program", "version": "2.0.0"}
        assert harness["models"][1]["processing"]["modes"] == ["standard", "fast"]
    else:
        assert harness["models"] == [{"id": "legacy"}] and "model_catalog" not in harness
    assert sum(path == "/v2/operations" for _, path, _ in calls) == 1
    assert calls[-1] == ("STUB" if wire_mode == "stub" else "GET", "/v2/harnesses/codex/models",
                         {"view": "accounts"} if account_view else {})
    assert all(client.is_closed for client in clients)


STATUS_GOLDEN = Path(__file__).resolve().parents[1] / "web" / "tests" / "fixtures" / "status_quota_refused.json"


def test_status_golden_is_this_producers_answer_to_one_refused_read(metadata_engine, monkeypatch, tmp_path):
    """web/tests/fixtures/status_quota_refused.json, the payload the status store is judged
    against, is this producer's answer when the catalog and a unified roster land and only
    the quota read is refused. Engine HTTP is faked; the clock and the home path are fixed.
    After a deliberate producer change, rerun with OUROBOROS_WRITE_STATUS_GOLDEN=1 and
    review web/tests/claudexor_status_store.test.js against the rewritten file."""
    from ouroboros import config, utils
    from ouroboros.gateway.claudexor_accounts import _status_payload

    state, _, clients, provision, config_dir = metadata_engine
    state["engine_version"] = "4.7.0"
    state["responses"] = {
        "/v2/agent-capabilities": {"harnesses": [{
            "id": "codex", "displayName": "Codex CLI", "status": "ok", "enabled": True,
            "providerFamily": "openai", "accessProfilesSupported": ["readonly", "workspace_write"]}]},
        "/v2/harnesses": {"harnesses": []},
        "/v2/credential-profiles": {
            "profiles": [{"profile": {"harness_id": "codex", "profile_id": "lagoon", "enabled": True},
                          "status": {"verification": "passed", "verification_source": "vendor"},
                          "identity": {"email": "owner@example.com", "plan": "pro"}}],
            "harnessAccounts": [],
            "accountPools": [{"harness_id": "codex", "next_up": {"kind": "profile", "profileId": "lagoon"}}]},
        "/v2/quota": lambda _request: httpx.Response(
            503, json={"code": "quota_probe_failed", "message": "quota read died"}),
    }
    monkeypatch.setattr(owned, "get_owned_daemon", lambda: SimpleNamespace(status_dict=lambda: {
        "state": "running",
        "runtime": {"state": "ready", "version": "4.7.0", "target_version": "4.7.0", "source": "release"}}))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")  # no delegated run recorded
    monkeypatch.setattr(utils, "utc_now_iso", lambda: "2026-10-27T12:00:00+00:00")
    provision()
    payload = json.loads(json.dumps(_status_payload(include_models=False, join=False)))
    assert payload["config_dir"] == str(config_dir)
    payload["config_dir"] = "/tmp/claudexor"
    if os.environ.get("OUROBOROS_WRITE_STATUS_GOLDEN") == "1":
        STATUS_GOLDEN.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    assert json.loads(STATUS_GOLDEN.read_text(encoding="utf-8")) == payload, (
        f"{STATUS_GOLDEN.name} drifted from _status_payload; see this test's docstring")
    assert all(client.is_closed for client in clients)


@pytest.mark.parametrize("operation", ["sources", "catalog", "capability"])
def test_cold_metadata_is_unknown_not_healthy(metadata_engine, tmp_path, operation):
    from ouroboros import capability_evidence as ce
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.llm import LLMClient

    _, calls, clients, _, config_dir = metadata_engine
    if operation == "capability":
        evidence = ce.probe(tmp_path / "evidence", provider="claudexor",
            model="claudexor::codex=exact-model", allow_fetch=True)
        assert evidence.status == ce.STATUS_FAILED and evidence.window_tokens == 0
    else:
        with pytest.raises(ClaudexorUnavailable) as caught:
            if operation == "sources":
                LLMClient.claudexor_model_sources()
            else:
                LLMClient.claudexor_model_catalog("codex")
        assert caught.value.code == "daemon_not_discovered"
    assert not config_dir.exists() and not calls and not clients


def test_read_gateway_closes_after_failed_handshake(metadata_engine):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    state, _, clients, provision, _ = metadata_engine
    provision()
    state["handshake_error"] = True
    with pytest.raises(ClaudexorUnavailable) as caught:
        owned.read_owned_gateway()
    assert caught.value.code == "protocol_incompatible"
    assert len(clients) == 1 and clients[0].is_closed


@pytest.mark.parametrize("state", ["not_provisioned", "stale"])
def test_status_get_never_prepares_or_probes_a_launch(monkeypatch, tmp_path, state):
    """Installed metadata remains visible without even the first Node probe."""
    manager = runtime.ClaudexorRuntimeManager()
    pin = manager.pin
    assert pin is not None
    metadata = {
        "version": pin.version, "build_sha": pin.build_sha,
        "node_version": pin.node_version, "archive_source": "cache",
    }
    monkeypatch.setattr(manager, "_managed_metadata", lambda: dict(metadata))
    monkeypatch.setattr(manager, "_install_in_progress", lambda: False)
    monkeypatch.setattr(runtime, "get_runtime_manager", lambda: manager)
    monkeypatch.setattr(runtime, "managed_runtime_root", lambda: tmp_path / "runtime")
    daemon = owned.OwnedClaudexorDaemon()
    monkeypatch.setattr(daemon, "_classify_liveness", lambda: (None, state, ""))
    monkeypatch.setattr(owned, "get_owned_daemon", lambda: daemon)
    monkeypatch.setattr(owned, "owned_config_dir", lambda: tmp_path / "claudexor")
    monkeypatch.setattr(owned, "verify_owned_home", lambda: "")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("passive status must not prepare a command or start a process")

    monkeypatch.setattr(manager, "resolve_command", forbidden)
    monkeypatch.setattr(manager, "ensure", forbidden)
    monkeypatch.setattr(daemon, "ensure_running", forbidden)
    monkeypatch.setattr(owned.subprocess, "Popen", forbidden)
    app = Starlette(routes=[Route("/api/claudexor/status", api_claudexor_status)])
    with TestClient(app) as client:
        for _ in range(2):
            response = client.get("/api/claudexor/status?include=models")
            assert response.status_code == 200
            payload = response.json()
            assert payload["daemon"]["state"] == state
            assert payload["daemon"]["runtime"]["state"] == "ready"
            assert payload["daemon"]["runtime"]["node_version"] == pin.node_version
            assert "binary" not in payload["daemon"]
            assert payload["reads"] == dict.fromkeys(("catalog", "accounts", "quota"), "not_read")


def test_launch_preparation_still_probes_the_exact_node(monkeypatch, tmp_path):
    manager = runtime.ClaudexorRuntimeManager()
    pin = manager.pin
    assert pin is not None
    monkeypatch.delenv("OUROBOROS_CLAUDEXOR_BIN", raising=False)
    monkeypatch.setattr(manager, "_managed_metadata", lambda: {"version": pin.version})
    monkeypatch.setattr(runtime, "managed_runtime_root", lambda: tmp_path / "runtime")
    calls = []

    def resolve_node(requested_pin):
        assert requested_pin is pin
        calls.append("node")
        return str(tmp_path / "node")

    monkeypatch.setattr(manager, "_resolve_node", resolve_node)
    monkeypatch.setattr(manager, "_probe", lambda command, requested_pin: calls.append("engine"))
    assert manager.ensure()[0] == str(tmp_path / "node")
    assert calls == ["node", "engine"]


@pytest.mark.parametrize("accounts", [1, 44])
def test_status_at_scale_carries_program_once_per_catalog_not_model(metadata_engine, monkeypatch, accounts):
    from ouroboros.gateway.claudexor_accounts import _status_payload
    state, calls, _clients, provision, _ = metadata_engine
    state["accounts_view"] = True
    program = {"path": "/fixture/vendor/releases/program/bin/program", "version": "2.1.322"}
    records = [{"credentialProfileId": f"account-{n}", "availability": "available", "problem": None,
                "catalog": {"harnessId": "future", "credentialProfileId": f"account-{n}", "source": "vendor",
                            "sourceProgram": program, "models": [{"id": f"model-{m}"} for m in range(24)]}}
               for n in range(accounts)]
    state["responses"] = {
        "/v2/agent-capabilities": {"harnesses": [{"id": "future", "enabled": True}]},
        "/v2/harnesses": {"harnesses": []},
        "/v2/credential-profiles": {"profiles": [], "harnessAccounts": [], "accountPools": []},
        "/v2/quota": {"snapshots": [], "absences": []},
        "/v2/harnesses/future/models": {"harnessId": "future", "accounts": records, "partial": False},
    }
    monkeypatch.setattr(owned, "get_owned_daemon", lambda: SimpleNamespace(status_dict=lambda: {"state": "running"}))
    provision()
    for _ in range(12):
        payload = _status_payload(include_models=True)
        family, = payload["harnesses"]
        assert len(family["models"]) == 24 * accounts
        assert all("sourceProgram" not in row for row in family["models"])
        assert all(row["catalog"]["sourceProgram"] == program for row in family["model_catalog"]["accounts"])
    assert sum(path == "/v2/harnesses/future/models" for _, path, _ in calls) == 12
    assert not any("/maintenance" in path for _, path, _ in calls)
    old_rows = [{**row, "sourceProgram": program} for row in family["models"]]
    saved_bytes = len(json.dumps(old_rows)) - len(json.dumps(family["models"]))
    assert saved_bytes == accounts * 24 * (len(json.dumps(program)) + len(', "sourceProgram": '))


_VIEW = {"name": "view", "location": "query", "enum": ["accounts"]}
_FAMILIES = {"name": "includeModelFamilies", "location": "query", "enum": ["true", "false"]}


_RUNS = {"method": "GET", "path": "/v2/runs", "parameters": []}


def _models_operation(parameters):
    return {"method": "GET", "path": "/v2/harnesses/:id/models", "parameters": parameters}


@pytest.mark.parametrize("operations,families,query", [
    # undeclared shape: flat catalog, families unread
    ([_RUNS, _models_operation(5)], "unread", {}), ([_RUNS, _models_operation({"name": "view"})], "unread", {}),
    ([_RUNS, _models_operation([_VIEW])], "undeclared", {"view": "accounts"}),  # an older engine: no families
    ([_RUNS, _models_operation([_VIEW, _FAMILIES])], "declared", {"view": "accounts", "includeModelFamilies": "true"}),
    # a non-object in the outer list: the answer is unread as a whole, never an older engine's shorter list
    ([_RUNS, None], "unread", {}), ([_RUNS, _models_operation([_VIEW, _FAMILIES]), None], "unread", {}),
])
def test_status_with_models_reads_a_malformed_models_declaration_as_unread(metadata_engine, monkeypatch,
                                                                          operations, families, query):
    """``GET /api/claudexor/status?include=models`` through the handler, a nonempty harness list: a models
    operation whose ``parameters`` is not a list, or a catalog list holding a non-object, still answers Accounts
    (flat list, families unread), beside correctly read old and new descriptors."""
    state, calls, _clients, provision, _ = metadata_engine
    state["operations"] = operations
    catalog = {"harnessId": "agy", "partial": False, "accounts": [
        {"credentialProfileId": "account-a", "availability": "available", "problem": None,
         "catalog": {"source": "vendor", "models": [{"id": "gemini-4-neon-high"}], "modelFamilies": []}}]}
    state["responses"] = {
        "/v2/agent-capabilities": {"harnesses": [{"id": "agy", "displayName": "Antigravity", "enabled": True}]},
        "/v2/harnesses": {"harnesses": []},
        "/v2/credential-profiles": {"profiles": [], "harnessAccounts": [], "accountPools": []},
        "/v2/quota": {"snapshots": [], "absences": []},
        "/v2/harnesses/agy/models": catalog if query else {"harnessId": "agy", "models": [{"id": "gemini-4-neon-high"}]},
    }
    monkeypatch.setattr(owned, "get_owned_daemon", lambda: SimpleNamespace(status_dict=lambda: {"state": "running"}))
    provision()
    app = Starlette(routes=[Route("/api/claudexor/status", api_claudexor_status)])
    with TestClient(app) as client:
        response = client.get("/api/claudexor/status?include=models")
    assert response.status_code == 200, response.text
    harness, = response.json()["harnesses"]
    assert harness["model_families"] == families and harness["models"][0]["id"] == "gemini-4-neon-high"
    assert "models_error" not in harness
    assert [params for _, path, params in calls if path == "/v2/harnesses/agy/models"] == [query]


def _unavailable(status):
    return lambda _request: httpx.Response(status, json={"code": "catalog_unavailable", "message": "fixture refusal"})


@pytest.mark.parametrize("operations,families", [
    ([_RUNS, _models_operation([_VIEW])], "undeclared"),               # an older engine: its declaration is known
    ([_RUNS, _models_operation([_VIEW, _FAMILIES])], "declared"),
])
def test_a_failed_models_read_keeps_the_catalogs_family_declaration(metadata_engine, monkeypatch, operations, families):
    """W4: the operation catalog was read; only the harness's own model list failed. What the catalog declares about
    families is a fact of that catalog, independent of the failed list, so the row keeps it beside its error."""
    state, _calls, _clients, provision, _ = metadata_engine
    state["operations"] = operations
    state["responses"] = {
        "/v2/agent-capabilities": {"harnesses": [{"id": "agy", "displayName": "Antigravity", "enabled": True}]},
        "/v2/harnesses": {"harnesses": []},
        "/v2/credential-profiles": {"profiles": [], "harnessAccounts": [], "accountPools": []},
        "/v2/quota": {"snapshots": [], "absences": []},
        "/v2/harnesses/agy/models": _unavailable(503),
    }
    monkeypatch.setattr(owned, "get_owned_daemon", lambda: SimpleNamespace(status_dict=lambda: {"state": "running"}))
    provision()
    app = Starlette(routes=[Route("/api/claudexor/status", api_claudexor_status)])
    with TestClient(app) as client:
        response = client.get("/api/claudexor/status?include=models")
    assert response.status_code == 200, response.text
    harness, = response.json()["harnesses"]
    assert harness["models_error"] and harness["models"] == []
    assert harness["model_families"] == families


class _FailingSessionGateway:
    """A session-catalog engine whose operation catalog answers (or fails) and whose model list always fails."""

    def __init__(self, operations):
        self._operations = operations

    def operations(self):
        if self._operations is None:
            from ouroboros.gateways.claudexor import ClaudexorUnavailable
            raise ClaudexorUnavailable("daemon_unreachable", "the catalog read did not answer")
        return self._operations

    def harness_models(self, _harness):
        from ouroboros.gateways.claudexor import ClaudexorUnavailable
        raise ClaudexorUnavailable("catalog_unavailable", "the model list did not answer")

    harness_model_catalog = lambda self, *_a, **_k: self.harness_models("")  # noqa: E731


@pytest.mark.parametrize("operations,pin,code,families", [
    # An older engine without the accounts view refuses a pinned list; it still declares no families.
    ([_RUNS, _models_operation([])], "personal", "profile_catalog_unsupported", "undeclared"),
    ([_RUNS, _models_operation([_VIEW])], "personal", "catalog_unavailable", "undeclared"),
    ([_RUNS, _models_operation([_VIEW, _FAMILIES])], "personal", "catalog_unavailable", "declared"),
    ([_RUNS, _models_operation([_VIEW, _FAMILIES])], "", "catalog_unavailable", "declared"),
    (None, "personal", "profile_catalog_unsupported", "unread"),      # no catalog read: nothing is known
])
def test_a_failed_session_read_keeps_the_known_family_declaration(monkeypatch, operations, pin, code, families):
    import contextlib

    from ouroboros import claudexor_daemon
    from ouroboros.gateway.claudexor_accounts import session_model_catalog

    gateway = _FailingSessionGateway(operations)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda *a, **k: contextlib.nullcontext(gateway))
    row = session_model_catalog("agy", pin)["session_catalog"]
    assert (row["models"], row["models_error"]) == ([], code)
    assert row["model_families"] == families


def _family_models_operation(*parameters):
    return {"method": "GET", "path": "/v2/harnesses/:id/models",
            "parameters": [{"name": name, "location": "query", "enum": enum} for name, enum in parameters]}


class _SessionGateway:
    def __init__(self, operations):
        self._operations, self.paths = operations, []

    def operations(self):
        return self._operations

    def _request(self, method, path, **_):
        self.paths.append(path)
        return {"harnessId": "agy", "partial": False, "accounts": [{"credentialProfileId": "personal",
                "availability": "available", "problem": None, "catalog": {"models": [{"id": "gemini-4-neon-high"}],
                "modelFamilies": []}}]}

    from ouroboros.gateways.claudexor import ClaudexorGateway as _Real
    harness_model_catalog = _Real.harness_model_catalog


@pytest.mark.parametrize("declared,expected", [(True, True), (False, False)])
def test_session_catalog_asks_for_families_only_when_declared(monkeypatch, declared, expected):
    import contextlib

    from ouroboros import claudexor_daemon
    from ouroboros.gateway.claudexor_accounts import session_model_catalog

    parameters = [("view", ["accounts"])] + ([("includeModelFamilies", ["true"])] if declared else [])
    gateway = _SessionGateway([_family_models_operation(*parameters)])
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda *a, **k: contextlib.nullcontext(gateway))
    result = session_model_catalog("agy", "personal")
    assert len(gateway.paths) == 1, "one read; families add no provider request"
    assert ("includeModelFamilies=true" in gateway.paths[0]) is expected
    assert result["session_catalog"]["model_families"] == ("declared" if declared else "undeclared")
    assert "credentialProfileId=personal" in gateway.paths[0]
    catalog = result["session_catalog"]["model_catalog"]["accounts"][0]["catalog"]
    assert catalog["modelFamilies"] == [], "an advertised empty list reaches the page as itself"


@pytest.mark.parametrize("contexts,declared", [(True, True), (True, False), (False, True)])
def test_session_catalog_asks_for_context_offers_only_on_an_explicit_declared_read(monkeypatch, contexts, declared):
    import contextlib

    from ouroboros import claudexor_daemon
    from ouroboros.gateway.claudexor_accounts import session_model_catalog

    parameters = [("view", ["accounts"])] + ([("includeModelContexts", ["true"])] if declared else [])
    gateway = _SessionGateway([_family_models_operation(*parameters)])
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda *a, **k: contextlib.nullcontext(gateway))
    row = session_model_catalog("cursor", "personal", contexts)["session_catalog"]
    assert ("includeModelContexts=true" in gateway.paths[0]) is (contexts and declared)
    assert row.get("model_contexts") == (("declared" if declared else "undeclared") if contexts else None)
    assert "context_account_scope" not in row


@pytest.mark.parametrize("query,status,asked", [
    ("harness_id=cursor&contexts=1", 200, True), ("harness_id=cursor", 200, False),
    ("harness_id=cursor&contexts=1&credential_profile_id=personal", 200, True),
    ("harness_id=agy&contexts=1", 400, None), ("harness_id=cursor&contexts=0", 400, None),
    # contexts without harness_id=cursor (or riding another selector) never reaches any branch (CLIENT_CONTRACT §14).
    ("contexts=1", 400, None), ("contexts=0", 400, None),
    ("contexts=1&source_id=cursor", 400, None), ("contexts=1&provider_id=openrouter", 400, None),
    ("contexts=1&view=sources", 400, None), ("processing_model=openrouter/x&contexts=1", 400, None),
])
def test_only_an_explicit_cursor_row_read_asks_for_context_offers(monkeypatch, query, status, asked):
    from ouroboros.gateway import claudexor_accounts

    seen = []
    monkeypatch.setattr(claudexor_accounts, "session_model_catalog", lambda *args: seen.append(args) or {
        "items": [], "model_sources": [], "errors": [], "session_catalog": {}})
    with TestClient(Starlette(routes=[Route("/api/model-catalog", api_model_catalog)])) as client:
        assert client.get(f"/api/model-catalog?{query}").status_code == status
    assert [args[2] for args in seen] == ([] if asked is None else [asked])
