"""Browser-to-owned-engine resource contract, without a daemon or provider call."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.gateway.claudexor_accounts import api_claudexor_status
from ouroboros.gateway.claudexor_quota import api_claudexor_account_reset, api_claudexor_quota_refresh
from ouroboros.gateways.claudexor import account_resource_capabilities

WIRE = json.loads((Path(__file__).resolve().parents[1]
                   / "web/tests/fixtures/account_resources.json").read_text(encoding="utf-8"))


@pytest.fixture
def engine(monkeypatch, tmp_path):
    from ouroboros import claudexor_daemon as owned
    from ouroboros.gateways import claudexor as wire

    calls, clients = [], []
    state = {"operations": deepcopy(WIRE["operations"]), "error": None, "quota_mode": "ignored"}
    monkeypatch.setattr(owned, "owned_config_dir", lambda: tmp_path / "owned")
    monkeypatch.setattr(owned, "get_owned_daemon", lambda: SimpleNamespace(status_dict=lambda: {"state": "running"}))

    def forbidden(*_args, **_kwargs):
        pytest.fail("resource reads and controls cannot start a daemon or inspect the operator home")

    monkeypatch.setattr(owned.OwnedClaudexorDaemon, "ensure_running", forbidden)
    monkeypatch.setattr(wire, "discover_daemon", forbidden)
    endpoint = wire.DaemonEndpoint("127.0.0.1", 1, "private-fixture-token")

    def discover(path):
        assert path == tmp_path / "owned"
        return endpoint

    monkeypatch.setattr(wire, "discover_daemon_at", discover)

    def respond(request):
        body = json.loads(request.content) if request.content else None
        calls.append((request.method, request.url.path, dict(request.url.params), body,
                      request.headers.get("Idempotency-Key")))
        assert request.headers["Authorization"] == "Bearer private-fixture-token"
        if request.url.path == "/v2/handshake":
            return httpx.Response(200, json={"compatible": True, "protocolMajor": 3,
                                            "engine": {"version": wire.CLAUDEXOR_MIN_VERSION}})
        if request.url.path == "/v2/operations":
            if state.get("catalog_error") == "transport":
                raise httpx.ReadTimeout("catalog timeout", request=request)
            if state.get("catalog_error"):
                return httpx.Response(503, json={"code": "catalog_unavailable",
                    "message": "Operation catalog could not be read", "requiredActions": ["retry_catalog"]},
                    headers={"Retry-After": "7"})
            return httpx.Response(200, json={"operations": state["operations"]})
        if state["error"] and request.url.path.startswith("/v2/account-resets"):
            return httpx.Response(state["error"], json={"code": "idempotency_conflict",
                "message": "The key belongs to another request", "requiredActions": ["inspect_original_request"]},
                headers={"Retry-After": "3"})
        if request.url.path == "/v2/quota":
            if state.get("quota_error"):
                return httpx.Response(503, json={"code": "quota_unavailable", "message": "Quota could not be read"})
            result = deepcopy(WIRE["quota"])
            if state.get("resources") is not None:
                result["resources"] = deepcopy(state["resources"])
            view = request.url.params.get("view")
            if view == "resources_freshness" and state["quota_mode"] == "refused":
                return httpx.Response(400, json={"code": "invalid_query", "message": "view must be resources"})
            if view == "resources_freshness" and state["quota_mode"] == "current":
                for snapshot in result["snapshots"]:
                    for constraint in snapshot["constraints"]:
                        constraint["freshness"] = "fresh"
                result["availability_scope"] = {
                    "model": request.url.params.get("model"),
                    "requestKind": request.url.params.get("requestKind"), "basis": "quota_block"}
            elif view != "resources":
                result.pop("resources")
                # An ignored selector's first epoch must not be merged into the
                # negotiated resources fallback, even though both GETs succeed.
                if state.get("distinct_epochs"):
                    result["snapshots"][0]["source"] = "ignored-first-epoch"
            if state.get("malformed_resources"):
                result.pop("resources", None)
            return httpx.Response(200, json=result)
        if request.url.path.startswith("/v2/account-resets"):
            return httpx.Response(200, json=WIRE["receipt"])
        if request.url.path == "/v2/credential-profiles":
            return httpx.Response(200, json={"profiles": [{"profile": {
                "harness_id": "claude", "profile_id": "claude-default", "enabled": False}}],
                "harnessAccounts": [], "accountPools": []})
        if request.url.path == "/v2/agent-capabilities" and state.get("hold_catalog"):
            entered, release = state.pop("hold_catalog")
            entered.set()
            assert release.wait(10)
        if request.url.path in {"/v2/harnesses", "/v2/agent-capabilities"}:
            return httpx.Response(200, json={"harnesses": []})
        raise AssertionError(f"Unexpected engine call: {request.method} {request.url.path}")

    original = wire.ClaudexorGateway.__init__

    def initialize(gateway, actual):
        assert actual is endpoint
        original(gateway, actual)
        gateway._client.close()
        gateway._client = httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(respond),
                                      headers={"Authorization": "Bearer private-fixture-token"})
        clients.append(gateway._client)

    monkeypatch.setattr(wire.ClaudexorGateway, "__init__", initialize)
    app = Starlette(routes=[
        Route("/api/claudexor/status", api_claudexor_status),
        Route("/api/claudexor/quota/refresh", api_claudexor_quota_refresh, methods=["POST"]),
        Route("/api/claudexor/account-resets", api_claudexor_account_reset, methods=["POST"]),
        Route("/api/claudexor/account-resets/{operation_id}", api_claudexor_account_reset),
    ])
    with TestClient(app) as client:
        yield client, state, calls
    assert all(client.is_closed for client in clients)


def test_catalog_negotiates_each_operation_not_version_or_similar_query():
    assert all(account_resource_capabilities(WIRE["operations"]).values())
    wrong = deepcopy(WIRE["operations"][:2])
    wrong[0]["parameters"][0]["location"] = "body"
    wrong[1]["parameters"][0]["enum"] = ["accounts"]
    assert not any(account_resource_capabilities(wrong).values())


@pytest.mark.parametrize("legacy", [False, True])
def test_status_negotiates_rich_quota_once_and_preserves_legacy_accounts(engine, legacy):
    client, state, calls = engine
    if legacy:
        state["operations"] = []
    payload = client.get("/api/claudexor/status").json()
    quota_calls = [call for call in calls if call[1] == "/v2/quota"]
    selectors = [{"view": "resources_freshness", "requestKind": "text"}]
    if not legacy:
        selectors.append({"view": "resources"})
    assert quota_calls == [("GET", "/v2/quota", query, None, None) for query in selectors]
    assert payload["quota"] == WIRE["quota"]["snapshots"]
    assert payload["profiles"]["profiles"][0]["profile"]["enabled"] is False
    assert payload["reads"] == {"catalog": "ok", "accounts": "ok", "quota": "ok"}
    assert payload["resource_capabilities_read"] == "ok"
    if legacy:
        assert "resources" not in payload
    else:
        assert payload["resources"] == WIRE["quota"]["resources"]
    assert "private-fixture-token" not in json.dumps(payload)


def test_status_and_passive_quota_preserve_their_legacy_resource_contracts(engine):
    """Full Accounts keeps advertised resources; passive reads add no catalog barrier."""
    client, _, calls = engine
    status = client.get("/api/claudexor/status").json()
    passive_start = len(calls)
    passive = client.get("/api/claudexor/status?view=quota").json()
    assert [params for _, path, params, *_ in calls if path == "/v2/quota"] == [
        {"view": "resources_freshness", "requestKind": "text"}, {"view": "resources"},
        {"view": "resources_freshness", "requestKind": "text"}]
    assert status["resources"] == WIRE["quota"]["resources"]
    assert passive["reads"] == {"catalog": "not_read", "accounts": "ok", "quota": "ok"}
    assert passive["quota"] == WIRE["quota"]["snapshots"]
    assert not {"resources", "resource_capabilities", "resource_capabilities_read"} & set(passive)
    assert sorted(path for _, path, *_ in calls[passive_start:]) == ["/v2/credential-profiles", "/v2/quota"]


@pytest.mark.parametrize("mode", ["ignored", "refused", "current"])
def test_missing_advertised_resources_is_failed_quota_not_fresh_empty(engine, mode):
    client, state, calls = engine
    state["quota_mode"] = mode
    state["malformed_resources"] = True
    payload = client.get("/api/claudexor/status").json()
    assert payload["reads"] == {"catalog": "ok", "accounts": "ok", "quota": "failed"}
    assert payload["facets"]["quota"]["error"] == "malformed_response"
    assert "resources" not in payload and "availability_scope" not in payload
    # A current scoped envelope missing its advertised facet is malformed, not
    # permission to read a second epoch and hide the producer's broken answer.
    assert len([call for call in calls if call[1] == "/v2/quota"]) == (1 if mode == "current" else 2)


@pytest.mark.parametrize("mode", ["ignored", "refused"])
def test_older_resource_engine_preserves_complete_account_facets(engine, mode):
    from ouroboros.claudexor_observations import quota_availability

    client, state, calls = engine
    state.update(quota_mode=mode, distinct_epochs=True)
    payload = client.get("/api/claudexor/status").json()
    assert payload["reads"]["quota"] == "ok"
    assert payload["resource_capabilities"]["read"] is True
    assert payload["resources"] == WIRE["quota"]["resources"]
    for facet in ("balances", "spending", "resets"):
        assert payload["resources"][0][facet] == WIRE["quota"]["resources"][0][facet]
    assert payload["quota"] == WIRE["quota"]["snapshots"]
    assert "availability_scope" not in payload
    assert quota_availability({"snapshots": payload["quota"]}, "claude")["state"] == "unknown"
    assert [params for _, path, params, *_ in calls if path == "/v2/quota"] == [
        {"view": "resources_freshness", "requestKind": "text"}, {"view": "resources"}]
    assert len([call for call in calls if call[1] == "/v2/operations"]) == 1


def test_current_combined_envelope_reaches_full_and_passive_contracts_unchanged(engine):
    from ouroboros.gateway.contracts import ClaudexorQuotaResponse, ClaudexorStatusResponse

    client, state, calls = engine
    state["quota_mode"] = "current"
    full = client.get("/api/claudexor/status").json()
    passive_start = len(calls)
    passive = client.get("/api/claudexor/status?view=quota").json()
    scope = {"model": None, "requestKind": "text", "basis": "quota_block"}
    for payload, contract in ((full, ClaudexorStatusResponse), (passive, ClaudexorQuotaResponse)):
        assert set(payload) <= set(get_type_hints(contract))
        assert payload["resources"] == WIRE["quota"]["resources"]
        assert payload["availability_scope"] == scope
        assert all(c["freshness"] == "fresh" for c in payload["quota"][0]["constraints"])
    assert [params for _, path, params, *_ in calls if path == "/v2/quota"] == [
        {"view": "resources_freshness", "requestKind": "text"}] * 2
    assert sorted(path for _, path, *_ in calls[passive_start:]) == ["/v2/credential-profiles", "/v2/quota"]


def test_disabled_named_default_refresh_forwards_exact_target_without_wake(engine):
    from ouroboros.gateway.management_contracts import ClaudexorAccountResources, ClaudexorRefreshAttempt
    from ouroboros.gateway.schema import json_schema_for

    client, _, calls = engine
    target = WIRE["receipt"]["request"]["target"]
    response = client.post("/api/claudexor/quota/refresh", json={"target": target})
    assert response.status_code == 200
    from datetime import datetime

    envelope = response.json()
    assert set(envelope) <= set(get_type_hints(ClaudexorAccountResources))
    assert "refresh_attempt" not in json_schema_for(ClaudexorAccountResources).get("required", [])
    attempt = envelope.pop("refresh_attempt")
    assert set(attempt) == set(get_type_hints(ClaudexorRefreshAttempt))
    assert attempt["reused"] is False
    assert datetime.fromisoformat(attempt["started_at"]) <= datetime.fromisoformat(attempt["completed_at"])
    assert envelope == WIRE["quota"]
    assert calls[-1] == ("POST", "/v2/quota", {"view": "resources"}, {"target": target}, None)
    assert calls[0][1] == "/v2/handshake"


def test_old_engine_preserves_full_refresh_and_refuses_only_unsupported_target(engine):
    client, state, calls = engine
    state["operations"] = []
    assert client.post("/api/claudexor/quota/refresh").status_code == 200
    assert calls[-1] == ("POST", "/v2/quota", {}, {}, None)
    calls.clear()
    result = client.post("/api/claudexor/quota/refresh", json={"target": WIRE["receipt"]["request"]["target"]})
    assert result.status_code == 503 and result.json()["code"] == "account_resources_unsupported"
    assert not any(path == "/v2/quota" for _, path, *_ in calls)
    result = client.post("/api/claudexor/account-resets", json=WIRE["receipt"]["request"],
                         headers={"Idempotency-Key": "legacy"})
    assert result.status_code == 503 and result.json()["code"] == "account_resets_unsupported"
    result = client.get("/api/claudexor/account-resets/legacy")
    assert result.status_code == 503 and result.json()["code"] == "account_resets_unsupported"


@pytest.mark.parametrize("failure", ["http", "transport"])
def test_unread_operations_catalog_does_not_erase_successful_siblings(engine, failure):
    client, state, calls = engine
    state["catalog_error"] = failure
    payload = client.get("/api/claudexor/status").json()
    assert payload["resource_capabilities_read"] == "failed"
    assert payload["reads"] == {"catalog": "ok", "accounts": "ok", "quota": "ok"}
    assert payload["quota"] == WIRE["quota"]["snapshots"]
    assert payload["profiles"]["profiles"][0]["profile"]["profile_id"] == "claude-default"
    assert [call for call in calls if call[1] == "/v2/quota"] == [
        ("GET", "/v2/quota", {"view": "resources_freshness", "requestKind": "text"}, None, None)]
    state["catalog_error"] = None
    payload = client.get("/api/claudexor/status").json()
    assert payload["resource_capabilities_read"] == "ok"
    assert payload["resources"] == WIRE["quota"]["resources"]


def test_an_unread_operations_answer_keeps_the_last_resource_observation(engine):
    """Astra r3: after a read that observed resources, the same engine lists its operations beside a non-object row
    (rich quota still ignored). That catalog was not read: no negotiated absence of resources, no legacy query, and the
    siblings stand; the host keeps its observation, and the next healthy read updates it as usual."""
    client, state, calls = engine
    first = client.get("/api/claudexor/status").json()
    assert first["resource_capabilities_read"] == "ok" and first["resources"] == WIRE["quota"]["resources"]
    state["operations"] = [*WIRE["operations"], None]
    before = len(calls)
    middle = client.get("/api/claudexor/status").json()
    assert middle["reads"] == {"catalog": "ok", "accounts": "ok", "quota": "ok"}
    assert middle["resource_capabilities_read"] == "failed", "an unread catalog read as an engine without resources"
    assert "resources" not in middle, "it observed none (the browser keeps its own: claudexor_observation_reads)"
    assert middle["quota"] == WIRE["quota"]["snapshots"]
    assert middle["profiles"]["profiles"][0]["profile"]["profile_id"] == "claude-default"
    assert [call[2] for call in calls[before:] if call[1] == "/v2/quota"] == [
        {"view": "resources_freshness", "requestKind": "text"}], "no resources view negotiated from it"
    # The host still holds the last observation: a read whose quota facet fails serves it beside its rows, stale.
    state["quota_error"] = True
    held = client.get("/api/claudexor/status").json()
    assert held["reads"]["quota"] == "failed" and held["facets"]["quota"]["stale"] is True
    assert held["resources"] == WIRE["quota"]["resources"]
    # Healthy again, with a changed account resource: the next read negotiates and replaces the list.
    newer = deepcopy(WIRE["quota"]["resources"])
    newer[0]["target"] = {**newer[0]["target"], "profile_id": "claude-renamed"}
    state.update(quota_error=False, operations=deepcopy(WIRE["operations"]), resources=newer)
    last = client.get("/api/claudexor/status").json()
    assert last["resource_capabilities_read"] == "ok" and last["resources"] == newer
    assert last["facets"]["quota"]["stale"] is False


def test_an_older_read_keeps_the_resources_a_newer_read_could_not_negotiate(engine):
    """A plain read held at its agent catalog lands after a models read whose operations catalog failed.
    This engine serves resources only through the negotiated fallback, so the newer rows came without
    them: the older read's rows are discarded, its own list is the only one observed."""
    import threading

    from ouroboros.gateway import claudexor_accounts as accounts

    _, state, calls = engine
    entered, release, answers = threading.Event(), threading.Event(), []
    state["hold_catalog"] = (entered, release)
    older = threading.Thread(target=lambda: answers.append(accounts._status_payload(False)))
    older.start()
    try:
        assert entered.wait(10)
        for _ in range(1000):  # its quota is read through the negotiated fallback before the catalog fails
            if any(path == "/v2/quota" and params == {"view": "resources"} for _, path, params, *_ in list(calls)):
                break
            threading.Event().wait(0.01)
        state["catalog_error"] = "http"
        newer = accounts._status_payload(True)
    finally:
        state["catalog_error"] = None
        release.set()
        older.join(10)
    assert (newer["reads"]["quota"], newer["resource_capabilities_read"]) == ("ok", "failed")
    assert "resources" not in newer
    answer = answers[0]
    assert answer["reads"]["quota"] == "not_read" and answer["quota"] == newer["quota"]
    assert answer["facets"]["quota"]["observed_at"] == newer["facets"]["quota"]["observed_at"]
    assert answer["resources"] == WIRE["quota"]["resources"]
    assert answer["resource_capabilities"]["read"] is True
    assert len([call for call in calls if call[1] == "/v2/quota"]) == 3, "no additional engine request"
    # A later read that negotiates again owns the list as before.
    payload = accounts._status_payload(False)
    assert payload["reads"]["quota"] == "ok" and payload["resources"] == WIRE["quota"]["resources"]


@pytest.mark.parametrize(("action", "failure"), [
    ("full_refresh", "http"),
    ("target_refresh", "transport"),
    ("reset", "http"),
    ("inspect", "transport"),
])
def test_explicit_operations_preserve_catalog_failure_instead_of_claiming_unsupported(engine, failure, action):
    client, state, calls = engine
    state["catalog_error"] = failure
    if action.endswith("refresh"):
        result = client.post("/api/claudexor/quota/refresh", json=(
            {"target": WIRE["receipt"]["request"]["target"]} if action == "target_refresh" else {}))
    elif action == "reset":
        result = client.post("/api/claudexor/account-resets", json=WIRE["receipt"]["request"],
                             headers={"Idempotency-Key": "catalog-gap"})
    else:
        result = client.get("/api/claudexor/account-resets/original")
    assert result.status_code == 503
    if failure == "http":
        assert result.json()["code"] == "catalog_unavailable"
        assert result.json()["error"] == "Operation catalog could not be read"
        assert result.json()["required_actions"] == ["retry_catalog"]
        assert result.headers["Retry-After"] == "7"
    else:
        assert result.json()["code"] == "daemon_unreachable"
    assert [call[1] for call in calls] == ["/v2/handshake", "/v2/operations"]


def test_reset_replay_read_and_typed_refusal_keep_exact_contract(engine):
    client, state, calls = engine
    for _ in range(2):
        response = client.post("/api/claudexor/account-resets", json=WIRE["receipt"]["request"],
                               headers={"Idempotency-Key": "one-logical-operation"})
        assert response.json() == WIRE["receipt"]
        assert response.json()["outcome"] == "reset"
        assert response.json()["readback"]["state"] == "failed"
    reset_calls = [call for call in calls if call[1] == "/v2/account-resets"]
    assert reset_calls == [("POST", "/v2/account-resets", {}, WIRE["receipt"]["request"], "one-logical-operation")] * 2
    assert client.get("/api/claudexor/account-resets/reset-fixture").json() == WIRE["receipt"]
    assert calls[-1] == ("GET", "/v2/account-resets/reset-fixture", {}, None, None)
    state["error"] = 409
    result = client.post("/api/claudexor/account-resets", json=WIRE["receipt"]["request"], headers={"Idempotency-Key": "same"})
    assert result.status_code == 409
    assert result.json()["code"] == "idempotency_conflict"
    assert result.json()["required_actions"] == ["inspect_original_request"]
    assert result.headers["Retry-After"] == "3"


@pytest.mark.parametrize("body", [None, [], {"unknown": 1}])
def test_refresh_invalid_body_never_becomes_full_refresh(engine, body):
    client, _, calls = engine
    response = client.post("/api/claudexor/quota/refresh", content=json.dumps(body))
    assert response.status_code == 400
    assert calls == []


def test_reset_requires_exact_body_and_key_before_transport(engine):
    client, _, calls = engine
    for body in ({}, {**WIRE["receipt"]["request"], "grant_id": None}, {**WIRE["receipt"]["request"], "confirmation": True}):
        assert client.post("/api/claudexor/account-resets", json=body, headers={"Idempotency-Key": "k"}).status_code == 400
    assert client.post("/api/claudexor/account-resets", json=WIRE["receipt"]["request"]).status_code == 400
    assert calls == []
