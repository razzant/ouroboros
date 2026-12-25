"""Quota consumers read cached quota and roster without status diagnostics."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import logging
import os
import re
from threading import Barrier, Event
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import claudexor_daemon as owned
from ouroboros import claudexor_runtime as runtime
from ouroboros.gateway import claudexor_passive
from ouroboros.gateway.claudexor_accounts import api_claudexor_status
from ouroboros.gateways import claudexor as wire


QUOTA_URL = "/api/claudexor/status?view=quota"
# The current (unified, 3.6.0+) producer's empty roster: its legacy carrier stays present and empty.
EMPTY_ROSTER = {"profiles": [], "harnessAccounts": [], "accountPools": []}
QUOTA_VIEW = {"view": "resources_freshness", "requestKind": "text"}
# The engine contract's recorded opt-in response: each constraint carries its own
# read-time freshness beside the conservative aggregate. Without that field it is
# exactly the legacy response of an engine that ignores the selector.
ENGINE_FRESHNESS_QUOTA = {
    "snapshots": [{
        "subject": {"harness": "claude", "credential_route": "vendor_native",
                    "plan_label": None, "subject_id": "fixture"},
        "constraints": [
            {"id": "five_hour", "label": "5h", "used_ratio": 0.8, "window_seconds": 18000,
             "resets_at": "2026-10-10T12:00:30.000Z", "cooldown_until": None, "freshness": "stale"},
            {"id": "weekly", "label": "Weekly", "used_ratio": 0.4, "window_seconds": 604800,
             "resets_at": "2026-10-11T12:00:00.000Z", "cooldown_until": None, "freshness": "fresh"},
        ],
        "source": "claude_oauth_usage",
        "observed_at": "2026-10-10T12:00:00.000Z",
        "freshness": "stale",
        "snapshot_id": "claude\x00vendor_native\x00fixture\x00claude_oauth_usage",
        "availability": {"state": "available", "blocking_constraints": [], "resets_at": None,
                         "model_scoped_exhaustions": []},
    }],
    "absences": [],
    "refreshed_at": None,
}


@pytest.fixture
def passive_engine(monkeypatch, tmp_path):
    """Real descriptor discovery and gateway transport, no operator daemon."""
    config_dir = tmp_path / "claudexor"
    from ouroboros.gateway import claudexor_accounts

    monkeypatch.setattr(claudexor_accounts, "_STATUS_IN_FLIGHT", {})
    monkeypatch.setattr(claudexor_accounts, "_FACET_MEMORY", {})
    monkeypatch.setattr(claudexor_accounts, "_ACCOUNTS_REVISION", 0)
    monkeypatch.setattr(claudexor_passive, "_PASSIVE_IN_FLIGHT", {})
    monkeypatch.setattr(claudexor_passive, "_last_sample", None, raising=False)
    monkeypatch.setattr(owned, "owned_config_dir", lambda: config_dir)
    calls = []
    clients = []
    state = {
        "responses": {
            "/v2/credential-profiles": EMPTY_ROSTER,
            "/v2/quota": {"snapshots": [], "absences": []},
        },
        "errors": {},
        "hooks": {},
    }

    def forbidden(*_args, **_kwargs):
        raise AssertionError("quota view must not run status, handshake, diagnostics or mutation")

    monkeypatch.setattr(owned, "get_owned_daemon", forbidden)
    monkeypatch.setattr(owned.OwnedClaudexorDaemon, "ensure_running", forbidden)
    monkeypatch.setattr(owned.OwnedClaudexorDaemon, "reconcile_rotation", forbidden)
    monkeypatch.setattr(runtime.ClaudexorRuntimeManager, "ensure", forbidden)
    monkeypatch.setattr(runtime.ClaudexorRuntimeManager, "status", forbidden)
    monkeypatch.setattr(owned.subprocess, "Popen", forbidden)
    monkeypatch.setattr(wire, "discover_daemon", forbidden)

    def respond(request):
        path = request.url.path
        calls.append((request.method, path, dict(request.url.params)))
        assert request.headers["Authorization"] == "Bearer fixture-passive-token"
        assert request.headers[wire.PROTOCOL_HEADER] == str(wire.CLAUDEXOR_PROTOCOL_MAJOR)
        # Hooks judge the request they intercept: roster and quota reads are
        # concurrent, so the last recorded call may belong to the other read.
        hook = state["hooks"].get(path)
        if hook is not None:
            hook(request)
        failure = state["errors"].get(path)
        if failure is not None:
            if isinstance(failure, Exception):
                raise failure
            return httpx.Response(failure[0], json=failure[1])
        if path == "/v2/handshake" and state.get("full_status"):
            return httpx.Response(200, json={
                "compatible": True,
                "protocolMajor": wire.CLAUDEXOR_PROTOCOL_MAJOR,
                "engine": {"version": wire.CLAUDEXOR_MIN_VERSION},
            })
        if path == "/v2/credential-profiles/claude/work-research" and state.get("account_mutations"):
            roster = deepcopy(state["responses"]["/v2/credential-profiles"])
            if request.method == "DELETE":
                roster["profiles"] = []
            else:
                assert request.method == "PATCH"
                roster["profiles"][0]["profile"]["enabled"] = json.loads(request.content)["enabled"]
            state["responses"]["/v2/credential-profiles"] = roster
            return httpx.Response(200, json={"ok": True})
        assert request.method == "GET", "passive consumer sent a mutation or handshake"
        assert path in state["responses"], "passive consumer requested a diagnostic dependency"
        return httpx.Response(200, json=deepcopy(state["responses"][path]))

    original_init = wire.ClaudexorGateway.__init__

    def initialize(gateway, endpoint):
        original_init(gateway, endpoint)
        headers = dict(gateway._client.headers)
        timeout = gateway._client.timeout
        gateway._client.close()
        gateway._client = httpx.Client(
            base_url="http://127.0.0.1:1",
            headers=headers, timeout=timeout, trust_env=False,
            transport=httpx.MockTransport(respond),
        )
        clients.append(gateway._client)

    monkeypatch.setattr(wire.ClaudexorGateway, "__init__", initialize)

    def provision():
        descriptor = config_dir / "daemon" / "control-api.json"
        descriptor.parent.mkdir(parents=True)
        token = config_dir / "daemon" / "token"
        token.write_text("fixture-passive-token", encoding="utf-8")
        descriptor.write_text(json.dumps({
            "host": "127.0.0.1", "port": 1, "tokenPath": str(token),
        }), encoding="utf-8")

    return SimpleNamespace(
        state=state, calls=calls, clients=clients, provision=provision, config_dir=config_dir,
    )


def _app():
    return Starlette(routes=[Route("/api/claudexor/status", api_claudexor_status)])


def _read(client, url=QUOTA_URL):
    response = client.get(url)
    assert response.status_code == 200
    payload = response.json()
    assert payload["view"] == "quota"
    assert type(payload["unified_accounts"]) is bool
    assert payload["reads"]["catalog"] == "not_read"
    assert "daemon" not in payload and "harnesses" not in payload
    assert set(payload["read_errors"]) <= {"discovery", "accounts", "quota"}
    for error in payload["read_errors"].values():
        assert set(error) <= {"code", "status_code"}
        assert re.fullmatch(r"[a-z0-9_]{1,64}", error["code"])
        if "status_code" in error:
            assert type(error["status_code"]) is int
    timings = payload["timings_ms"]
    assert {"discovery", "total"} <= set(timings) <= {"discovery", "accounts", "quota", "total"}
    assert all(type(value) is int and 0 <= value <= 2_147_483_647 for value in timings.values())
    assert timings["total"] >= max(timings.values())
    return payload


def test_quota_view_preserves_roster_and_one_quota_epoch_without_diagnostics(passive_engine):
    engine = passive_engine
    roster = {
        "profiles": [{
            "profile": {"profile_id": "account-a", "harness_id": "codex",
                        "enabled": False, "kind": "native_session"},
            "status": {"verification": "passed", "verification_source": "local_store"},
            "identity": {"email": "quota-test@example.invalid", "plan": "pro"},
        }, {"profile": {"profile_id": "api-key", "harness_id": "openrouter", "kind": "api_key"}}],
        "harnessAccounts": [{"harness_id": "claude", "native_login_detected": True,
                             "identity": {"plan": "max"}}],
        "accountPools": [{"harness_id": "codex", "members": ["account-a"]}],
        "future_roster_fact": {"value": True},
    }
    snapshot = {
        "subject": {"harness": "codex", "subject_id": "account-a"},
        "freshness": "fresh", "observed_at": "2026-10-09T00:00:00Z", "constraints": [],
        "reset_credits": {"available": 2},
    }
    absence = {"subject": {"harness": "claude", "subject_id": "native"}, "reason": "poll_paced"}
    engine.state["responses"].update({
        "/v2/credential-profiles": roster,
        "/v2/quota": {"snapshots": [snapshot], "absences": [absence]},
    })
    # A rendezvous verifies the two required reads are concurrent, independent
    # of the wall-clock values in the response's diagnostic timing fields.
    rendezvous = Barrier(2, timeout=5)
    engine.state["hooks"] = dict.fromkeys(engine.state["responses"], lambda _request: rendezvous.wait())
    engine.provision()
    before = {path: path.read_bytes() for path in engine.config_dir.rglob("*") if path.is_file()}
    with TestClient(_app()) as client:
        payload = _read(client)
    assert payload["reads"] == {"catalog": "not_read", "accounts": "ok", "quota": "ok"}
    assert payload["profiles"] == roster
    assert payload["unified_accounts"] is True
    assert payload["quota"] == [snapshot] and payload["quota_absences"] == [absence]
    assert payload["read_errors"] == {}
    assert set(payload["timings_ms"]) == {"discovery", "accounts", "quota", "total"}
    assert sorted(engine.calls) == [
        ("GET", "/v2/credential-profiles", {}), ("GET", "/v2/quota", QUOTA_VIEW),
    ]
    assert before == {path: path.read_bytes() for path in engine.config_dir.rglob("*") if path.is_file()}
    assert len(engine.clients) == 1 and engine.clients[0].is_closed
    assert "fixture-passive-token" not in json.dumps(payload)


def test_quota_view_known_empty_is_distinct_from_undiscovered(passive_engine):
    engine = passive_engine
    with TestClient(_app()) as client:
        missing = _read(client)
        assert missing["profiles"] == {} and missing["quota"] == []
        assert missing["unified_accounts"] is False
        assert missing["reads"] == dict.fromkeys(("catalog", "accounts", "quota"), "not_read")
        assert missing["read_errors"]["discovery"]["code"] == "daemon_not_discovered"
        assert set(missing["timings_ms"]) == {"discovery", "total"}
        assert not engine.config_dir.exists() and engine.calls == [] and engine.clients == []
        engine.provision()
        empty = _read(client)
    assert empty["reads"] == {"catalog": "not_read", "accounts": "ok", "quota": "ok"}
    assert empty["profiles"] == EMPTY_ROSTER
    assert empty["unified_accounts"] is True
    assert empty["quota"] == [] and empty["quota_absences"] == []
    assert empty["read_errors"] == {}
    assert all(client.is_closed for client in engine.clients)


@pytest.mark.parametrize(("quota_failed", "pools"), [
    pytest.param(False, [], id='False-pools0'),
    pytest.param(True, [{"harness_id": "codex", "members": ["account-a"]}], id='True-pools1'),
])
def test_quota_view_unified_marker_comes_from_successful_roster_without_operations(
    passive_engine, pools, quota_failed,
):
    engine = passive_engine
    roster = {"profiles": [], "harnessAccounts": [], "accountPools": pools}
    engine.state["responses"]["/v2/credential-profiles"] = roster
    if quota_failed:
        engine.state["errors"]["/v2/quota"] = httpx.ReadTimeout("fixture quota unavailable")
    engine.provision()
    with TestClient(_app()) as client:
        payload = _read(client)
    assert payload["reads"]["accounts"] == "ok"
    assert payload["reads"]["quota"] == ("failed" if quota_failed else "ok")
    assert payload["profiles"] == roster and payload["unified_accounts"] is True
    assert sorted(engine.calls) == [
        ("GET", "/v2/credential-profiles", {}), ("GET", "/v2/quota", QUOTA_VIEW),
    ]
    assert all(client.is_closed for client in engine.clients)


@pytest.mark.parametrize("body", [
    None, {"profiles": [{"profile": {"harness_id": "codex", "profile_id": "a", "enabled": "false"}}],
     "harnessAccounts": []},
    {"profiles": [{"profile": {"harness_id": "codex"}}], "harnessAccounts": [], "accountPools": []},
])
def test_quota_view_malformed_roster_does_not_claim_authoritative_empty(passive_engine, body):
    engine = passive_engine
    engine.state["responses"]["/v2/credential-profiles"] = body
    engine.provision()
    with TestClient(_app()) as client:
        payload = _read(client)
    assert payload["reads"] == {"catalog": "not_read", "accounts": "failed", "quota": "ok"}
    assert payload["profiles"] == {}
    assert payload["unified_accounts"] is False
    assert payload["read_errors"] == {"accounts": {"code": "malformed_response"}}
    assert all(client.is_closed for client in engine.clients)


@pytest.mark.parametrize("body", [
    None, [], {"snapshots": [], "absences": [None]},
])
def test_quota_view_malformed_quota_preserves_successful_roster(passive_engine, body):
    engine = passive_engine
    engine.state["responses"]["/v2/quota"] = body
    engine.provision()
    with TestClient(_app()) as client:
        payload = _read(client)
    assert payload["reads"] == {"catalog": "not_read", "accounts": "ok", "quota": "failed"}
    assert payload["profiles"] == EMPTY_ROSTER
    assert payload["quota"] == [] and payload["quota_absences"] == []
    assert set(payload["read_errors"]) == {"quota"}
    assert all(client.is_closed for client in engine.clients)


def test_quota_view_accepts_legacy_absence_omission(passive_engine):
    engine = passive_engine
    engine.state["responses"]["/v2/quota"] = {"snapshots": []}
    engine.provision()
    with TestClient(_app()) as client:
        payload = _read(client)
    assert payload["reads"]["quota"] == "ok" and payload["quota_absences"] == []
    assert payload["read_errors"] == {}


@pytest.mark.parametrize(("failure_type", "facet", "path"), [
    ("refusal", "quota", "/v2/quota"),
    ("transport", "accounts", "/v2/credential-profiles"),
    ("malformed_code", "quota", "/v2/quota"),
])
def test_quota_view_errors_are_bounded_and_preserve_successful_sibling(
    passive_engine, caplog, facet, path, failure_type,
):
    engine = passive_engine
    secret = "private-account-token-do-not-emit"
    caplog.set_level(logging.INFO, logger="ouroboros.gateway.claudexor_passive")
    if failure_type == "transport":
        failure = httpx.ReadTimeout(secret)
    else:
        failure = (503, {
            "code": "daemon_recovery_only" if failure_type == "refusal" else f"/{secret}/" * 100,
            "message": secret, "context": {"token": secret}, "requiredActions": [secret],
        })
    engine.state["errors"][path] = failure
    engine.provision()
    with TestClient(_app()) as client:
        payload = _read(client)
    other = "quota" if facet == "accounts" else "accounts"
    assert payload["reads"][facet] == "failed" and payload["reads"][other] == "ok"
    assert payload["unified_accounts"] is (facet == "quota")
    assert set(payload["read_errors"]) == {facet}
    error = payload["read_errors"][facet]
    if failure_type == "refusal":
        assert error == {"code": "daemon_recovery_only", "status_code": 503}
    elif failure_type == "transport":
        assert error["code"] == "observation_read_timeout"
    assert secret not in json.dumps(payload) and secret not in caplog.text
    assert "fixture-passive-token" not in json.dumps(payload)
    records = [record for record in caplog.records if record.name == "ouroboros.gateway.claudexor_passive"]
    assert len(records) == 1
    assert records[0].args == (payload["reads"], payload["read_errors"], payload["timings_ms"])
    assert all(client.is_closed for client in engine.clients)


def test_the_passive_record_is_a_dated_sample_on_change_or_once_a_minute_not_one_per_poll(passive_engine, caplog):
    """The visible views poll every 5 s; engine_facts reads the newest INFO record. Between a change of
    verdict or error and the next minute the same format logs at DEBUG, which server.log does not keep."""
    engine = passive_engine
    engine.provision()
    caplog.set_level(logging.DEBUG, logger="ouroboros.gateway.claudexor_passive")

    def levels():
        found = [record.levelno for record in caplog.records if record.name == "ouroboros.gateway.claudexor_passive"]
        caplog.clear()
        return found

    with TestClient(_app()) as client:
        payloads = [_read(client) for _ in range(3)]
        assert levels() == [logging.INFO, logging.DEBUG, logging.DEBUG]
        # A minute later the steady state is sampled again.
        sampled_at, verdict = claudexor_passive._last_sample
        claudexor_passive._last_sample = (sampled_at - 61, verdict)
        _read(client)
        _read(client)
        assert levels() == [logging.INFO, logging.DEBUG]
        # A changed verdict or error code is news at once, in both directions.
        engine.state["errors"]["/v2/quota"] = (503, {"code": "daemon_recovery_only", "message": "busy"})
        failed = _read(client)
        _read(client)
        del engine.state["errors"]["/v2/quota"]
        _read(client)
        assert levels() == [logging.INFO, logging.DEBUG, logging.INFO]
    assert failed["reads"]["quota"] == "failed" and payloads[0]["reads"]["quota"] == "ok"


def test_quota_consumer_returns_while_full_status_catalog_is_still_blocked(passive_engine, monkeypatch):
    """The real route serves quota before the delayed diagnostic is released."""
    engine = passive_engine
    engine.state["full_status"] = True
    engine.state["responses"].update({
        "/v2/agent-capabilities": {"harnesses": []},
        "/v2/harnesses": {"harnesses": []},
        "/v2/operations": {"operations": []},
    })
    engine.state["responses"]["/v2/quota"] = {
        "snapshots": [{"subject": {"harness": "codex", "subject_id": "account-a"}, "constraints": []}],
        "absences": [],
    }
    catalog_entered = Event()
    release_catalog = Event()

    def delayed_catalog(_request):
        catalog_entered.set()
        assert release_catalog.wait(10), "test cleanup did not release catalog"

    engine.state["hooks"]["/v2/agent-capabilities"] = delayed_catalog
    status_reads = []

    def status_dict():
        status_reads.append(True)
        return {"state": "running"}

    monkeypatch.setattr(owned, "get_owned_daemon", lambda: SimpleNamespace(status_dict=status_dict))
    engine.provision()
    with TestClient(_app()) as client, ThreadPoolExecutor(max_workers=2) as consumers:
        full_status = consumers.submit(client.get, "/api/claudexor/status")
        try:
            assert catalog_entered.wait(5), "full status never reached delayed catalog control"
            passive = consumers.submit(_read, client)
            payload = passive.result(timeout=5)
            assert payload["quota"][0]["subject"]["subject_id"] == "account-a"
            assert not release_catalog.is_set() and not full_status.done()
            assert status_reads == [True], "passive reader invoked status_dict"
            assert sum(path == "/v2/handshake" for _, path, _ in engine.calls) == 1
            assert sum(path == "/v2/agent-capabilities" for _, path, _ in engine.calls) == 1
        finally:
            release_catalog.set()
        original = full_status.result(timeout=5)
    assert original.status_code == 200 and "view" not in original.json()
    assert original.json()["reads"] == dict.fromkeys(("catalog", "accounts", "quota"), "ok")
    # Full Accounts and passive consumers share one opt-in observation contract.
    quota_params = [params for _, path, params in engine.calls if path == "/v2/quota"]
    assert quota_params == [QUOTA_VIEW, QUOTA_VIEW]
    assert len(engine.clients) == 2 and all(client.is_closed for client in engine.clients)


def _without_constraint_freshness(body):
    legacy = deepcopy(body)
    for snapshot in legacy["snapshots"]:
        for constraint in snapshot["constraints"]:
            del constraint["freshness"]
    return legacy


def test_gateway_quota_selector_is_opt_in(passive_engine):
    engine = passive_engine
    engine.provision()
    with wire.ClaudexorGateway(wire.discover_daemon_at(engine.config_dir)) as gateway:
        assert gateway.quota_state() == engine.state["responses"]["/v2/quota"]
        assert gateway.quota_state(view="resources_freshness", request_kind="text") == engine.state["responses"]["/v2/quota"]
    assert engine.calls == [("GET", "/v2/quota", {}), ("GET", "/v2/quota", QUOTA_VIEW)]


def test_quota_view_preserves_engine_constraint_freshness_from_one_read(passive_engine):
    engine = passive_engine
    engine.state["responses"]["/v2/quota"] = ENGINE_FRESHNESS_QUOTA
    engine.provision()
    with TestClient(_app()) as client:
        payload = _read(client)
    assert payload["reads"]["quota"] == "ok" and payload["read_errors"] == {}
    assert payload["quota"] == ENGINE_FRESHNESS_QUOTA["snapshots"]
    assert payload["quota"][0]["freshness"] == "stale"
    assert [row["freshness"] for row in payload["quota"][0]["constraints"]] == ["stale", "fresh"]
    assert sorted(engine.calls) == [
        ("GET", "/v2/credential-profiles", {}), ("GET", "/v2/quota", QUOTA_VIEW),
    ]


def test_quota_view_selector_ignored_by_an_older_engine_keeps_the_legacy_envelope(passive_engine):
    engine = passive_engine
    legacy = _without_constraint_freshness(ENGINE_FRESHNESS_QUOTA)
    engine.state["responses"]["/v2/quota"] = legacy
    engine.provision()
    with TestClient(_app()) as client:
        payload = _read(client)
    assert payload["reads"]["quota"] == "ok" and payload["read_errors"] == {}
    assert payload["quota"] == legacy["snapshots"]
    # One selector read: no capability discovery, retry or fallback request.
    assert sorted(engine.calls) == [
        ("GET", "/v2/credential-profiles", {}), ("GET", "/v2/quota", QUOTA_VIEW),
    ]


def test_quota_view_repeated_refusal_stops_after_supported_view_ladder(passive_engine):
    engine = passive_engine
    engine.state["errors"]["/v2/quota"] = (400, {"code": "invalid_query", "message": "view"})
    engine.provision()
    with TestClient(_app()) as client:
        payload = _read(client)
    assert payload["reads"] == {"catalog": "not_read", "accounts": "ok", "quota": "failed"}
    assert payload["read_errors"] == {"quota": {"code": "read_refused", "status_code": 400}}
    assert [params for _, path, params in engine.calls if path == "/v2/quota"] == [
        QUOTA_VIEW, {"view": "constraint_freshness"}, {},
    ]


def test_quota_view_325_selector_refusal_uses_one_passive_legacy_response(passive_engine, monkeypatch):
    engine = passive_engine
    engine.state["responses"]["/v2/quota"] = _without_constraint_freshness(ENGINE_FRESHNESS_QUOTA)
    # Pin the interleaving where the concurrent roster read is recorded after the
    # selector request and before its refusal is decided.
    selector_recorded = Event()
    roster_recorded = Event()
    read_roster = wire.ClaudexorGateway.credential_profiles

    def roster_after_selector(gateway):
        assert selector_recorded.wait(5), "quota selector request never reached the engine"
        return read_roster(gateway)

    def refuse_selector_only(request):
        if dict(request.url.params) == QUOTA_VIEW:
            selector_recorded.set()
            assert roster_recorded.wait(5), "roster read did not overlap the selector request"
        if request.url.params.get("view"):
            engine.state["errors"]["/v2/quota"] = (400, {"code": "invalid_request", "message": "view must be resources"})
        else:
            engine.state["errors"].pop("/v2/quota", None)

    monkeypatch.setattr(wire.ClaudexorGateway, "credential_profiles", roster_after_selector)
    engine.state["hooks"].update({
        "/v2/credential-profiles": lambda _request: roster_recorded.set(),
        "/v2/quota": refuse_selector_only,
    })
    engine.provision()
    with TestClient(_app()) as client:
        payload = _read(client)
    assert payload["reads"] == {"catalog": "not_read", "accounts": "ok", "quota": "ok"}
    assert payload["quota"][0]["freshness"] == "stale"
    assert all("freshness" not in c for c in payload["quota"][0]["constraints"])
    assert engine.calls == [
        ("GET", "/v2/quota", QUOTA_VIEW), ("GET", "/v2/credential-profiles", {}),
        ("GET", "/v2/quota", {"view": "constraint_freshness"}), ("GET", "/v2/quota", {}),
    ]
    assert [params for _, path, params in engine.calls if path == "/v2/quota"] == [
        QUOTA_VIEW, {"view": "constraint_freshness"}, {},
    ]
    assert all(method == "GET" for method, _, _ in engine.calls)


@pytest.mark.parametrize("change", [
    lambda snapshots: snapshots[0]["constraints"][1].pop("freshness"),
    lambda snapshots: snapshots[0]["constraints"][1].update(freshness="Fresh"),
    lambda snapshots: snapshots[0]["constraints"][1].update(freshness=None),
], ids=["partial", "case", "null"])
def test_quota_view_incomplete_constraint_freshness_fails_only_the_quota_facet(passive_engine, change):
    engine = passive_engine
    body = deepcopy(ENGINE_FRESHNESS_QUOTA)
    change(body["snapshots"])
    engine.state["responses"]["/v2/quota"] = body
    engine.provision()
    with TestClient(_app()) as client:
        payload = _read(client)
    assert payload["reads"] == {"catalog": "not_read", "accounts": "ok", "quota": "failed"}
    assert payload["read_errors"] == {"quota": {"code": "malformed_response"}}
    assert payload["quota"] == [] and payload["quota_absences"] == []
    assert payload["profiles"] == EMPTY_ROSTER


def test_quota_view_dispatch_is_exact_and_does_not_change_default_status(monkeypatch):
    from ouroboros.gateway import claudexor_accounts

    calls = []

    def full_status(include_models):
        calls.append(include_models)
        return {"existing_full_status": True}

    monkeypatch.setattr(claudexor_accounts, "_status_payload", full_status)
    with TestClient(_app()) as client:
        for query in ("", "?include=models", "?view=other", "?view=quotas", "?view=Quota"):
            response = client.get("/api/claudexor/status" + query)
            assert response.status_code == 200 and response.json() == {"existing_full_status": True}
    assert calls == [False, True, False, False, False]


def test_actor_inspection_real_wire_sends_exact_scope_not_account(passive_engine):
    from ouroboros.settings_integrity import task_settings_scope
    from ouroboros.subagent_inspection import inspect_subagent
    from tests.test_subagent_inspection import _resource, _snapshot

    passive_engine.provision()
    passive_engine.state["responses"]["/v2/quota"] = {
        "snapshots": [], "absences": [], "resources": [_resource(), _resource("healthy-sibling")],
        "availability_scope": {"model": "auto", "requestKind": "image", "basis": "quota_block"},
    }
    with task_settings_scope(_snapshot("cursor=auto")):
        result = inspect_subagent("builder", request_kind="image")
    assert result["configured"]["access"] == "readonly"
    assert result["availability"]["state"] == "unknown" and result["availability"]["scope"] == "quota_only"
    assert result["engine"]["resources"] == [_resource()]
    assert sorted(passive_engine.calls) == [
        ("GET", "/v2/credential-profiles", {}),
        ("GET", "/v2/quota", {"view": "resources_freshness", "model": "auto", "requestKind": "image"}),
    ]


# -- #244: ONE account-model decision for full Accounts status and the passive read ----------------
# The roster itself carries the model: the unified producer (Claudexor 3.6.0+) always emits
# `accountPools`; a well-formed roster without it is the retired pre-unified model. The
# operations catalog stays a read for other capabilities and never decides this.

_NAMED = {"profile": {"harness_id": "claude", "profile_id": "work-research", "enabled": True},
          "status": {"verification": "passed", "verification_source": "vendor"}, "identity": None}
_NATIVE = {"harness_id": "claude", "native_credentials_enabled": True, "native_login_detected": True,
           "identity": {"email": "native@example.invalid"}, "next_up": {"kind": "native", "route": "local_session"}}
_POOL = {"harness_id": "claude", "next_up": {"kind": "profile", "profileId": "work-research"}}


def _full_status_engine(engine, monkeypatch, *, operations=None):
    engine.state["full_status"] = True
    engine.state["responses"].update({
        "/v2/agent-capabilities": {"harnesses": [
            {"id": "claude", "displayName": "Claude Code", "status": "ok", "enabled": True}]},
        "/v2/harnesses": {"harnesses": []},
        "/v2/operations": {"operations": operations if operations is not None else []},
    })
    monkeypatch.setattr(owned, "get_owned_daemon",
                        lambda: SimpleNamespace(status_dict=lambda: {"state": "running"}))


@pytest.mark.parametrize("view", ["", "?view=quota"])
@pytest.mark.parametrize("method", ["PATCH", "DELETE"])
def test_confirmed_account_write_fences_another_clients_earlier_read(passive_engine, monkeypatch, view, method):
    from ouroboros.gateway.claudexor_accounts import api_claudexor_credential_profile

    engine = passive_engine
    _full_status_engine(engine, monkeypatch)
    engine.state["responses"]["/v2/credential-profiles"] = {
        "profiles": [deepcopy(_NAMED)], "accountPools": [_POOL]}
    engine.state["account_mutations"] = True
    roster_read, sibling_entered, release = Event(), Event(), Event()
    original = wire.ClaudexorGateway.credential_profiles

    def read_roster(gateway, **kwargs):
        result = original(gateway, **kwargs)
        roster_read.set()
        return result

    held_calls = 0

    def hold_first_sibling(_request):
        nonlocal held_calls
        held_calls += 1
        if held_calls == 1:
            sibling_entered.set()
            assert release.wait(10)

    monkeypatch.setattr(wire.ClaudexorGateway, "credential_profiles", read_roster)
    delayed_path = "/v2/quota" if view else "/v2/agent-capabilities"
    engine.state["hooks"][delayed_path] = hold_first_sibling
    engine.provision()
    app = Starlette(routes=[
        Route("/api/claudexor/status", api_claudexor_status),
        Route("/api/claudexor/credential-profiles/{harness}/{profile_id}",
              api_claudexor_credential_profile, methods=["PATCH", "DELETE"]),
    ])
    with TestClient(app) as reader, TestClient(app) as writer, ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(reader.get, "/api/claudexor/status" + view)
        try:
            assert roster_read.wait(5) and sibling_entered.wait(5)
            arguments = {"json": {"enabled": False}} if method == "PATCH" else {}
            confirmed = writer.request(method,
                "/api/claudexor/credential-profiles/claude/work-research", **arguments)
            assert confirmed.status_code == 200
            if view:
                current = pool.submit(writer.get, "/api/claudexor/status" + view).result(5).json()
                assert not pending.done(), "post-write quota GET must answer under its new revision before GET #1 releases"
        finally:
            release.set()
        late = pending.result(5).json()
        if not view:
            current = reader.get("/api/claudexor/status" + view).json()
    assert late["reads"]["accounts"] == "not_read" and late["unified_accounts"] is False
    assert not any(row["profile"]["enabled"] for row in late["profiles"].get("profiles", []))
    assert late["reads"]["quota"] == "ok", "account ordering never discards an independent quota read"
    assert current["reads"]["accounts"] == "ok" and current["unified_accounts"] is True
    assert current["profiles"]["profiles"] == ([] if method == "DELETE" else [
        {**_NAMED, "profile": {**_NAMED["profile"], "enabled": False}}])
    assert "account_revision" not in late and "accountRevision" not in late


@pytest.mark.parametrize("body,state,code,unified", [
    ({"profiles": [_NAMED], "harnessAccounts": [], "accountPools": [_POOL]}, "ok", None, True),
    ({"profiles": [_NAMED], "accountPools": [_POOL]}, "ok", None, True),
    ({"profiles": [_NAMED], "harnessAccounts": [_NATIVE], "accountPools": [_POOL]}, "ok", None, True),
    ({"profiles": [], "harnessAccounts": [], "accountPools": []}, "ok", None, True),
    ({"profiles": [_NAMED], "harnessAccounts": [_NATIVE]}, "failed", "account_model_unsupported", False),
    ({"profiles": [_NAMED]}, "failed", "malformed_response", False),
], ids=["unified", "unified-without-legacy-carrier", "poisoned-hybrid", "valid-empty-unified",
        "legacy-native-and-named", "no-model-carrier"])
def test_full_status_and_passive_read_make_one_account_model_decision(
    passive_engine, monkeypatch, body, state, code, unified,
):
    engine = passive_engine
    engine.state["responses"]["/v2/credential-profiles"] = body
    _full_status_engine(engine, monkeypatch)
    engine.provision()
    with TestClient(_app()) as client:
        passive = _read(client)
        response = client.get("/api/claudexor/status")
    assert response.status_code == 200
    full = response.json()
    assert passive["reads"]["accounts"] == state and full["reads"]["accounts"] == state
    assert passive["unified_accounts"] is unified and full["unified_accounts"] is unified
    assert passive.get("read_errors", {}).get("accounts", {}).get("code") == code
    assert full["facets"]["accounts"]["error"] == code
    if state == "ok":
        assert passive["profiles"] == body
        assert [w["profile"]["profile_id"] for w in full["profiles"]["profiles"]] == \
            [w["profile"]["profile_id"] for w in body["profiles"]]
    else:
        # Nothing was held from an earlier answer: the refused roster is never served as an empty one.
        assert passive["profiles"] == {} and full["profiles"] == {}
        assert full["facets"]["accounts"]["stale"] is False
    # The sibling facets of one fan-out keep their own verdicts.
    assert full["reads"]["catalog"] == "ok" and full["reads"]["quota"] == "ok"


@pytest.mark.parametrize("operations", [
    httpx.ReadTimeout("fixture catalog unavailable"), (503, {"code": "daemon_busy"}), [{"id": "get:quota"}],
], ids=["catalog-transport-failure", "catalog-refusal", "catalog-without-pool-route"])
def test_a_unified_roster_is_not_downgraded_by_the_operations_catalog(passive_engine, monkeypatch, operations):
    engine = passive_engine
    roster = {"profiles": [_NAMED], "harnessAccounts": [], "accountPools": [_POOL]}
    engine.state["responses"]["/v2/credential-profiles"] = roster
    _full_status_engine(engine, monkeypatch, operations=operations if isinstance(operations, list) else [])
    if not isinstance(operations, list):
        engine.state["errors"]["/v2/operations"] = operations
    engine.provision()
    with TestClient(_app()) as client:
        full = client.get("/api/claudexor/status").json()
    assert full["reads"]["accounts"] == "ok" and full["unified_accounts"] is True
    assert [w["profile"]["profile_id"] for w in full["profiles"]["profiles"]] == ["work-research"]
    assert full["profiles"]["accountPools"] == [_POOL]
    # The catalog keeps its own job: resource capabilities say what happened to THAT read.
    expected_capabilities = "ok" if isinstance(operations, list) else "failed"
    assert full["resource_capabilities_read"] == expected_capabilities


def test_the_passive_reader_does_not_load_the_http_accounts_module(tmp_path):
    """The HTTP handler fences each passive answer; the reader (also the agent worker's) stays independent."""
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import pathlib, sys\n"
        "from ouroboros import claudexor_daemon\n"
        "from ouroboros.gateway import claudexor_passive\n"
        "claudexor_daemon.owned_config_dir = lambda: pathlib.Path(sys.argv[1])\n"
        "payload = claudexor_passive._quota_payload()\n"
        "assert payload['read_errors'].get('discovery'), payload\n"
        "print('ouroboros.gateway.claudexor_accounts' in sys.modules)\n")
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path / "no-daemon")], capture_output=True,
                            text=True, cwd=Path(__file__).resolve().parents[1], timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "False"


def test_a_confirmed_settings_change_marks_the_subscription_census_and_a_refused_one_does_not(
    passive_engine, monkeypatch, tmp_path,
):
    """The Settings route over the engine's own transport: a refused disable leaves the census and the accounts
    revision alone; a confirmed one moves the revision, marks the census pending and asks for its read, which then
    reads the changed roster."""
    from ouroboros import config
    from ouroboros import subscription_census as census
    from ouroboros.gateway import claudexor_accounts
    from ouroboros.gateway.claudexor_accounts import api_claudexor_credential_profile

    engine = passive_engine
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(census, "_PASS", {"confirmed_at": None, "failing_since": None, "dispatched": 0.0})
    _full_status_engine(engine, monkeypatch)
    named = deepcopy(_NAMED)
    named["profile"]["credential_kind"] = "config_dir_login"
    engine.state["responses"]["/v2/credential-profiles"] = {"profiles": [named], "harnessAccounts": [], "accountPools": []}
    engine.state["responses"]["/v2/quota"] = {"snapshots": [{
        "subject": {"harness": "claude", "credential_route": "vendor_native", "plan_label": None,
                    "subject_id": "work-research"},
        "source": "fixture", "freshness": "fresh", "observed_at": "2026-11-21T13:00:00Z",
        "constraints": [{"id": "weekly", "used_ratio": 0.3, "window_seconds": 604800, "freshness": "fresh"}],
        "availability": {"state": "available", "blocking_constraints": [], "resets_at": None,
                         "model_scoped_exhaustions": []}}],
        "absences": [], "availability_scope": {"model": None, "requestKind": "text", "basis": "quota_block"}}
    engine.state["account_mutations"] = True
    engine.provision()
    assert census.refresh() == "written" and "claude 1 with room" in census.census_text(census.read_file())
    path, mutation = "/api/claudexor/credential-profiles/claude/work-research", "/v2/credential-profiles/claude/work-research"
    app = Starlette(routes=[Route("/api/claudexor/credential-profiles/{harness}/{profile_id}",
                                  api_claudexor_credential_profile, methods=["PATCH", "DELETE"])])
    with TestClient(app) as client:
        engine.state["errors"][mutation] = (409, {"code": "credential_profile_conflict", "message": "refused"})
        assert client.patch(path, json={"enabled": False}).status_code != 200
        assert claudexor_accounts.account_read_revision() == 0
        assert census.request_mtime() is None and not census.read_file().get("pending")
        del engine.state["errors"][mutation]
        assert client.patch(path, json={"enabled": False}).status_code == 200
    assert claudexor_accounts.account_read_revision() == 1
    assert census.read_file()["pending"] is True and census.request_mtime() is not None
    assert census.refresh() == "none"  # the duty's read lands: no enabled subscription account now


def test_concurrent_passive_callers_join_one_read_pair_without_cross_contaminating_selectors_or_caching(
    passive_engine, caplog,
):
    """Concurrent same-key _quota_payload callers share 1 engine GET pair and 1 log sample, get independent deep
    copies, keep distinct (model, request_kind) selectors separate, and issue a fresh read once completed."""
    engine = passive_engine
    engine.provision()
    named = deepcopy(_NAMED)
    engine.state["responses"]["/v2/credential-profiles"] = {
        "profiles": [named], "harnessAccounts": [], "accountPools": [_POOL],
    }
    engine.state["responses"]["/v2/quota"] = deepcopy(ENGINE_FRESHNESS_QUOTA)
    quota_entered, release_default = Event(), Event()

    def hold_default_quota(request):
        if dict(request.url.params) == QUOTA_VIEW:
            quota_entered.set()
            assert release_default.wait(10)

    engine.state["hooks"]["/v2/quota"] = hold_default_quota
    caplog.set_level(logging.DEBUG, logger="ouroboros.gateway.claudexor_passive")

    with ThreadPoolExecutor(max_workers=6) as pool:
        leader = pool.submit(claudexor_passive._quota_payload)
        assert quota_entered.wait(5)
        for _ in range(200):
            if len(claudexor_passive._PASSIVE_IN_FLIGHT) == 1:
                break
            Event().wait(0.005)
        assert len(claudexor_passive._PASSIVE_IN_FLIGHT) == 1
        joiners = [pool.submit(claudexor_passive._quota_payload) for _ in range(3)]
        # Distinct (model, request_kind) selectors run independently without joining the blocked default read.
        scoped_text = pool.submit(claudexor_passive._quota_payload, model="auto", request_kind="text")
        scoped_image = pool.submit(claudexor_passive._quota_payload, model="auto", request_kind="image")
        assert scoped_text.result(5)["reads"]["quota"] == "ok"
        assert scoped_image.result(5)["reads"]["quota"] == "ok"
        release_default.set()
        shared_answers = [leader.result(5), *(future.result(5) for future in joiners)]

    assert claudexor_passive._PASSIVE_IN_FLIGHT == {}
    quota_calls = [params for _, path, params in engine.calls if path == "/v2/quota"]
    roster_calls = [path for _, path, _ in engine.calls if path == "/v2/credential-profiles"]
    assert quota_calls.count(QUOTA_VIEW) == 1, "4 concurrent default callers issued exactly 1 default quota GET"
    assert quota_calls.count({"view": "resources_freshness", "model": "auto", "requestKind": "text"}) == 1
    assert quota_calls.count({"view": "resources_freshness", "model": "auto", "requestKind": "image"}) == 1
    assert len(roster_calls) == 3, "1 roster read per distinct selector key"
    records = [r for r in caplog.records if r.name == "ouroboros.gateway.claudexor_passive"]
    assert len(records) == 3, "1 log record per physical passive read"

    # Independent deep copies: mutating one caller's returned dict leaves siblings untouched.
    shared_answers[0]["profiles"]["profiles"].clear()
    shared_answers[0]["quota"][0]["constraints"].clear()
    assert len(shared_answers[1]["profiles"]["profiles"]) == 1
    assert len(shared_answers[1]["quota"][0]["constraints"]) == 2

    # No TTL cache: a subsequent call after completion executes a fresh engine read pair.
    engine.state["hooks"].pop("/v2/quota", None)
    engine.state["responses"]["/v2/credential-profiles"] = EMPTY_ROSTER
    after = claudexor_passive._quota_payload()
    assert after["profiles"] == EMPTY_ROSTER
    assert [params for _, path, params in engine.calls if path == "/v2/quota"].count(QUOTA_VIEW) == 2


def test_mid_flight_account_change_fences_every_joined_passive_caller_and_error_propagates_cleanly(
    passive_engine, monkeypatch,
):
    """If _account_changed fires while a shared passive read is in flight, every pre-write caller gets
    reads.accounts='not_read', profiles={}, unified_accounts=False, and 'accounts' stripped from read_errors
    while keeping quota intact; a post-write caller starts a fresh revision key; and BaseException propagates."""
    from ouroboros.gateway import claudexor_accounts

    engine = passive_engine
    engine.provision()
    engine.state["errors"]["/v2/credential-profiles"] = (503, {"code": "daemon_recovery_only", "message": "busy"})
    engine.state["responses"]["/v2/quota"] = deepcopy(ENGINE_FRESHNESS_QUOTA)
    quota_entered, follower_joined, release = Event(), Event(), Event()
    real_acquire = claudexor_passive._acquire_in_flight

    def spy_acquire(key, *, join=True):
        shared, owner = real_acquire(key, join=join)
        if not owner:
            follower_joined.set()
        return shared, owner

    monkeypatch.setattr(claudexor_passive, "_acquire_in_flight", spy_acquire)
    quota_calls = []

    def hold_quota(_request):
        quota_calls.append(1)
        if len(quota_calls) == 1:
            quota_entered.set()
            assert release.wait(10)

    engine.state["hooks"]["/v2/quota"] = hold_quota
    with ThreadPoolExecutor(max_workers=4) as pool:
        first = pool.submit(claudexor_passive._quota_payload)
        assert quota_entered.wait(5)
        second = pool.submit(claudexor_passive._quota_payload)
        assert follower_joined.wait(5), "follower must join _PASSIVE_IN_FLIGHT before revision advances"
        claudexor_accounts._account_changed("claude", "work-research", False, home=str(engine.config_dir))
        engine.state["errors"].pop("/v2/credential-profiles", None)
        engine.state["responses"]["/v2/credential-profiles"] = {
            "profiles": [{**_NAMED, "profile": {**_NAMED["profile"], "enabled": False}}],
            "harnessAccounts": [], "accountPools": [],
        }
        # Both sync and HTTP post-write callers must use the new revision key BEFORE the pre-write read finishes.
        post_write = pool.submit(claudexor_passive._quota_payload)
        fresh = post_write.result(5)
        import asyncio
        from starlette.requests import Request

        async def _http_after_write():
            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            req = Request({"type": "http", "method": "GET", "path": "/api/claudexor/status",
                           "query_string": b"view=quota", "headers": []}, receive)
            return json.loads((await api_claudexor_status(req)).body)

        fresh_http = asyncio.run(_http_after_write())
        assert fresh_http["reads"] == {"catalog": "not_read", "accounts": "ok", "quota": "ok"}
        assert fresh_http["profiles"]["profiles"][0]["profile"]["enabled"] is False
        release.set()
        fenced_a, fenced_b = first.result(5), second.result(5)

    for fenced in (fenced_a, fenced_b):
        assert fenced["reads"] == {"catalog": "not_read", "accounts": "not_read", "quota": "ok"}
        assert fenced["profiles"] == {} and fenced["unified_accounts"] is False
        assert "accounts" not in fenced["read_errors"]
        assert fenced["quota"] == ENGINE_FRESHNESS_QUOTA["snapshots"]
    assert fresh["reads"] == {"catalog": "not_read", "accounts": "ok", "quota": "ok"}
    assert fresh["profiles"]["profiles"][0]["profile"]["enabled"] is False
    assert claudexor_passive._PASSIVE_IN_FLIGHT == {}

    # HTTP-to-HTTP revision straddle on one ASGI loop: GET #1 holds on /v2/quota after reading enabled=True;
    # _account_changed disables the profile; GET #2 answers accounts="ok" with enabled=False BEFORE GET #1 releases.
    engine.state["responses"]["/v2/credential-profiles"] = {
        "profiles": [deepcopy(_NAMED)], "harnessAccounts": [], "accountPools": [_POOL],
    }
    http_entered, http_roster_read, http_release = Event(), Event(), Event()
    http_quota_calls = 0
    real_roster = wire.ClaudexorGateway.credential_profiles

    def spy_http_roster(gateway, **kwargs):
        out = real_roster(gateway, **kwargs)
        http_roster_read.set()
        return out

    def hold_first_http_quota(_request):
        nonlocal http_quota_calls
        http_quota_calls += 1
        if http_quota_calls == 1:
            http_entered.set()
            assert http_release.wait(10)

    with monkeypatch.context() as http_patch:
        http_patch.setattr(wire.ClaudexorGateway, "credential_profiles", spy_http_roster)
        engine.state["hooks"]["/v2/quota"] = hold_first_http_quota

        async def _http_straddle():
            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            def make_req():
                return Request({"type": "http", "method": "GET", "path": "/api/claudexor/status",
                                "query_string": b"view=quota", "headers": []}, receive)

            get_1 = asyncio.create_task(api_claudexor_status(make_req()))
            try:
                await asyncio.to_thread(lambda: assert_ev(http_roster_read) and assert_ev(http_entered))
                claudexor_accounts._account_changed("claude", "work-research", False, home=str(engine.config_dir))
                engine.state["responses"]["/v2/credential-profiles"] = {
                    "profiles": [{**_NAMED, "profile": {**_NAMED["profile"], "enabled": False}}],
                    "harnessAccounts": [], "accountPools": [_POOL],
                }
                get_2_body = json.loads((await asyncio.wait_for(api_claudexor_status(make_req()), timeout=5)).body)
                assert not get_1.done(), "HTTP GET #2 must not join pre-write HTTP GET #1's held flight"
                assert get_2_body["reads"] == {"catalog": "not_read", "accounts": "ok", "quota": "ok"}
                assert get_2_body["profiles"]["profiles"][0]["profile"]["enabled"] is False
            finally:
                http_release.set()
            get_1_body = json.loads((await asyncio.wait_for(get_1, timeout=5)).body)
            assert get_1_body["reads"] == {"catalog": "not_read", "accounts": "not_read", "quota": "ok"}
            assert get_1_body["profiles"] == {} and get_1_body["unified_accounts"] is False

        def assert_ev(ev):
            assert ev.wait(5)
            return True

        asyncio.run(_http_straddle())
    engine.state["hooks"].pop("/v2/quota", None)
    assert claudexor_passive._PASSIVE_IN_FLIGHT == {}

    # BaseException in _read_quota_payload runs once, propagates to leader + joined follower, and clears _PASSIVE_IN_FLIGHT.
    class InjectedAbort(BaseException):
        pass

    boom_entered, boom_release = Event(), Event()
    follower_joined.clear()
    boom_calls = []

    def boom(**_kwargs):
        boom_calls.append(1)
        boom_entered.set()
        assert boom_release.wait(10)
        raise InjectedAbort("injected passive base exception")

    with monkeypatch.context() as patch:
        patch.setattr(claudexor_passive, "_read_quota_payload", boom)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(claudexor_passive._quota_payload)
            assert boom_entered.wait(5)
            f2 = pool.submit(claudexor_passive._quota_payload)
            assert follower_joined.wait(5), "follower must join _PASSIVE_IN_FLIGHT before exception fires"
            boom_release.set()
            with pytest.raises(InjectedAbort, match="injected passive base exception"):
                f1.result(5)
            with pytest.raises(InjectedAbort, match="injected passive base exception"):
                f2.result(5)
        assert len(boom_calls) == 1, "joined follower must not trigger a second physical read on BaseException"
        assert claudexor_passive._PASSIVE_IN_FLIGHT == {}
    assert claudexor_passive._quota_payload()["reads"]["quota"] == "ok"


# Claudexor #793: Google refusing a signed-in Antigravity account where the engine runs, typed only for a reader that
# asked for it. Synthetic: no real account, the engine's own fixed sentence.
_AGY_REFUSED = {
    "profile": {"profile_id": "abroad", "harness_id": "agy", "enabled": True, "kind": "config_dir_login"},
    "status": {"harness_id": "agy", "profile_id": "abroad", "availability": "available", "verification": "failed",
               "verification_source": "vendor", "verification_reason": "unsupported_location",
               "detail": "Your current account is not eligible for Antigravity, because it is not currently available "
                         "in your location.", "last_verified_at": "2026-12-13T08:00:00.000Z"},  # when Google was asked
    "identity": None,
}


def test_the_passive_roster_asks_for_profile_reasons_and_keeps_a_typed_refusal_unchanged(passive_engine):
    engine = passive_engine
    roster = {"profiles": [deepcopy(_AGY_REFUSED)], "harnessAccounts": [], "accountPools": []}
    engine.state["responses"]["/v2/credential-profiles"] = roster
    asked = []
    engine.state["hooks"]["/v2/credential-profiles"] = lambda request: asked.append(
        request.headers.get(wire.PROFILE_REASONS_HEADER))
    engine.provision()
    with TestClient(_app()) as client:
        payload = _read(client)
    assert asked == ["1"]
    assert payload["reads"] == {"catalog": "not_read", "accounts": "ok", "quota": "ok"}
    assert payload["profiles"] == roster


def test_a_sign_in_seen_settled_fences_a_passive_read_begun_before_it(passive_engine):
    """The settled job may have changed the engine's verdict on its account: a passive read that crossed its answer
    keeps its quota and drops its roster, and one asked after it starts its own read instead of joining."""
    from ouroboros.gateway import claudexor_accounts

    engine = passive_engine
    engine.provision()
    engine.state["responses"]["/v2/quota"] = deepcopy(ENGINE_FRESHNESS_QUOTA)
    quota_entered, release = Event(), Event()
    quota_calls = []

    def hold_first_quota(_request):
        quota_calls.append(1)
        if len(quota_calls) == 1:
            quota_entered.set()
            assert release.wait(10)

    engine.state["hooks"]["/v2/quota"] = hold_first_quota
    with ThreadPoolExecutor(max_workers=2) as pool:
        before = pool.submit(claudexor_passive._quota_payload)
        try:
            assert quota_entered.wait(5)
            claudexor_accounts._login_seen({"job": {"id": "j1", "state": "failed",
                                                   "outcome": {"reason": "auth_not_ready"}}})
            engine.state["responses"]["/v2/credential-profiles"] = {
                "profiles": [deepcopy(_AGY_REFUSED)], "harnessAccounts": [], "accountPools": []}
            after = pool.submit(claudexor_passive._quota_payload).result(5)
        finally:
            release.set()
        fenced = before.result(5)
    assert fenced["reads"] == {"catalog": "not_read", "accounts": "not_read", "quota": "ok"}
    assert fenced["profiles"] == {} and fenced["unified_accounts"] is False
    assert fenced["quota"] == ENGINE_FRESHNESS_QUOTA["snapshots"]
    assert after["reads"] == {"catalog": "not_read", "accounts": "ok", "quota": "ok"}
    assert after["profiles"]["profiles"] == [_AGY_REFUSED]
    assert len(quota_calls) == 2 and claudexor_passive._PASSIVE_IN_FLIGHT == {}


def test_simultaneous_http_quota_requests_coalesce_on_loop_before_thread_dispatch(
    passive_engine, monkeypatch,
):
    """Four concurrent GET /api/claudexor/status?view=quota requests arriving before the worker thread starts
    register 1 Future on the event loop, schedule 1 to_thread job, issue 1 roster GET + 1 quota GET, return
    independent copies, and execute a 2nd read pair on a 5th request after completion."""
    import asyncio
    from starlette.requests import Request
    from ouroboros.gateway import claudexor_accounts

    engine = passive_engine
    engine.provision()
    engine.state["responses"]["/v2/credential-profiles"] = {
        "profiles": [deepcopy(_NAMED)], "harnessAccounts": [], "accountPools": [_POOL],
    }
    engine.state["responses"]["/v2/quota"] = deepcopy(ENGINE_FRESHNESS_QUOTA)

    real_to_thread = asyncio.to_thread
    real_acquire = claudexor_passive._acquire_in_flight
    to_thread_calls = []
    followers_joined = []
    all_four_entered = asyncio.Event()
    returned_dicts = []
    real_await_quota = claudexor_passive.await_quota_payload

    def spy_acquire(key, *, join=True):
        shared, owner = real_acquire(key, join=join)
        if not owner:
            followers_joined.append(1)
            if len(followers_joined) == 3:
                all_four_entered.set()
        return shared, owner

    async def held_to_thread(func, *args, **kwargs):
        to_thread_calls.append(1)
        if len(to_thread_calls) == 1:
            await asyncio.wait_for(all_four_entered.wait(), timeout=5)
        return await real_to_thread(func, *args, **kwargs)

    async def recording_await_quota(**kwargs):
        result = await real_await_quota(**kwargs)
        returned_dicts.append(result)
        return result

    monkeypatch.setattr(claudexor_passive, "_acquire_in_flight", spy_acquire)
    monkeypatch.setattr(claudexor_accounts.asyncio, "to_thread", held_to_thread)
    monkeypatch.setattr(claudexor_passive, "await_quota_payload", recording_await_quota)

    async def scenario():
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        def req():
            return Request({"type": "http", "method": "GET", "path": "/api/claudexor/status",
                            "query_string": b"view=quota", "headers": []}, receive)

        first_wave = await asyncio.gather(*(api_claudexor_status(req()) for _ in range(4)))
        assert len(to_thread_calls) == 1, "4 concurrent HTTP requests scheduled exactly 1 worker thread"
        assert len(engine.calls) == 2, "4 concurrent HTTP requests issued 1 roster GET + 1 quota GET"
        fifth = await api_claudexor_status(req())
        return first_wave, fifth

    responses, fifth = asyncio.run(scenario())
    assert [r.status_code for r in responses] == [200, 200, 200, 200]
    assert len(followers_joined) == 3
    # Before the 5th request: 1 to_thread call; with the 5th request: 2 total to_thread calls and 2 GET pairs.
    assert len(to_thread_calls) == 2
    assert [path for _, path, _ in engine.calls].count("/v2/credential-profiles") == 2
    assert [path for _, path, _ in engine.calls].count("/v2/quota") == 2
    assert len({id(d["profiles"]) for d in returned_dicts[:4]}) == 4, "each HTTP caller gets an independent deep copy"
    returned_dicts[0]["profiles"]["profiles"].clear()
    assert len(returned_dicts[1]["profiles"]["profiles"]) == 1
    assert fifth.status_code == 200 and json.loads(fifth.body)["reads"]["quota"] == "ok"


def test_cancelling_an_async_http_waiter_never_cancels_the_shared_passive_read(passive_engine):
    """Cancelling the HTTP leader or an HTTP follower never cancels the shared physical read for surviving waiters."""
    import asyncio
    from starlette.requests import Request

    engine = passive_engine
    engine.provision()
    engine.state["responses"]["/v2/quota"] = deepcopy(ENGINE_FRESHNESS_QUOTA)
    quota_entered, release = Event(), Event()

    def hold_quota(_request):
        quota_entered.set()
        assert release.wait(10)

    engine.state["hooks"]["/v2/quota"] = hold_quota

    async def scenario():
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        def req():
            return Request({"type": "http", "method": "GET", "path": "/api/claudexor/status",
                            "query_string": b"view=quota", "headers": []}, receive)

        leader_task = asyncio.create_task(api_claudexor_status(req()))
        await asyncio.to_thread(lambda: assert_wait(quota_entered))
        cancelled_follower = asyncio.create_task(api_claudexor_status(req()))
        surviving_follower = asyncio.create_task(api_claudexor_status(req()))
        await asyncio.sleep(0.02)
        leader_task.cancel()
        cancelled_follower.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leader_task
        with pytest.raises(asyncio.CancelledError):
            await cancelled_follower
        release.set()
        r2 = await surviving_follower
        return json.loads(r2.body)

    def assert_wait(ev):
        assert ev.wait(5)

    b2 = asyncio.run(scenario())
    assert b2["reads"]["quota"] == "ok"
    assert b2["quota"] == ENGINE_FRESHNESS_QUOTA["snapshots"]
    assert [path for _, path, _ in engine.calls if path == "/v2/quota"] == ["/v2/quota"]


def _fork_child_passive_probe(conn) -> None:
    """Top-level picklable entry for the fork-reset test."""
    in_flight_after_fork = len(claudexor_passive._PASSIVE_IN_FLIGHT)
    payload = claudexor_passive._quota_payload()
    conn.send((in_flight_after_fork, payload["reads"]))
    conn.close()


@pytest.mark.skipif(not hasattr(os, "register_at_fork"), reason="POSIX fork reset only applies where os.fork exists")
def test_forked_worker_resets_inherited_passive_in_flight_registry(passive_engine):
    """A worker started under OUROBOROS_WORKER_START_METHOD=fork while a parent passive quota read is in flight
    starts with an empty _PASSIVE_IN_FLIGHT registry and fresh lock instead of hanging on the parent's Future."""
    import multiprocessing as mp

    engine = passive_engine
    engine.provision()
    engine.state["responses"]["/v2/quota"] = deepcopy(ENGINE_FRESHNESS_QUOTA)
    quota_entered, release = Event(), Event()
    parent_pid = os.getpid()

    def hold_parent_only(_request):
        if os.getpid() == parent_pid and not release.is_set():
            quota_entered.set()
            assert release.wait(10)

    engine.state["hooks"]["/v2/quota"] = hold_parent_only
    with ThreadPoolExecutor(max_workers=1) as pool:
        parent_call = pool.submit(claudexor_passive._quota_payload)
        assert quota_entered.wait(5)
        assert len(claudexor_passive._PASSIVE_IN_FLIGHT) == 1
        ctx = mp.get_context("fork")
        recv_conn, send_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_fork_child_passive_probe, args=(send_conn,))
        proc.start()
        send_conn.close()
        try:
            assert recv_conn.poll(5), "forked child hung waiting on inherited parent Future"
            child_in_flight, child_reads = recv_conn.recv()
            proc.join(timeout=5)
            assert proc.exitcode == 0
        finally:
            release.set()
            recv_conn.close()
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2)
        parent_payload = parent_call.result(5)

    assert child_in_flight == 0
    assert child_reads == {"catalog": "not_read", "accounts": "ok", "quota": "ok"}
    assert parent_payload["reads"] == {"catalog": "not_read", "accounts": "ok", "quota": "ok"}
    assert claudexor_passive._PASSIVE_IN_FLIGHT == {}
