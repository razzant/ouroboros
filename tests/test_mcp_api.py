"""HTTP surface tests for ouroboros.gateway.mcp.

Uses a narrow Starlette TestClient app around the real endpoint callables.
The MCP manager is wired with a fake transport so no live MCP server is
needed, and the full server lifespan is deliberately not started.
"""

from __future__ import annotations

import json
import queue
import shutil
import subprocess
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import Mock, patch
from urllib.parse import urlencode

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import mcp_catalog, mcp_client, mcp_oauth, oauth_engine
from tests.test_settings_secret_mask import settings_client  # noqa: F401


@pytest.fixture(autouse=True)
def _isolate_manager():
    mcp_client.reset_manager_for_tests()
    _wire_singleton(_FakeTransport([]))
    yield
    mcp_client.reset_manager_for_tests()


@pytest.fixture
def settings_refresh_request(monkeypatch):
    """Record the save's refresh request without discovering unrelated remote tools."""
    refresh = Mock()
    monkeypatch.setattr(mcp_client.MCPManager, "refresh_all_background", refresh)
    return refresh


class _FakeTransport:
    def __init__(self, response):
        self.response = response
        self.list_calls = []
        self.call_calls = []

    async def list_tools(self, cfg, timeout):
        self.list_calls.append(
            (cfg.id, cfg.url, cfg.auth_token, timeout, cfg.command, list(cfg.args))
        )
        return list(self.response)

    async def call_tool(self, cfg, name, arguments, timeout):
        self.call_calls.append((cfg.id, name, dict(arguments or {}), timeout))
        return f"echo({cfg.id}/{name})"


def _wire_singleton(transport):
    mgr = mcp_client.get_manager()
    mgr._async_list_tools = transport.list_tools
    mgr._async_call_tool = transport.call_tool


def _good_server(**overrides) -> dict:
    base = {
        "id": "demo",
        "name": "Demo",
        "enabled": True,
        "transport": "streamable_http",
        "url": "https://e.example/mcp",
        "auth_header": "Authorization",
        "auth_token": "Bearer secret-1234",
        "allowed_tools": [],
    }
    base.update(overrides)
    return base


def _make_client(tmp_path, monkeypatch):
    import server as srv
    from ouroboros.gateway import mcp as mcp_api

    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    patches = [
        patch.object(srv, "_start_supervisor_if_needed", lambda *_a, **_k: None),
        patch.object(srv, "_apply_settings_to_env", lambda *_a, **_k: None),
        patch.object(srv, "apply_runtime_provider_defaults", lambda s: (s, False, [])),
        patch("ouroboros.server_auth.get_configured_network_password", return_value=""),
    ]
    for p in patches:
        p.start()
    app = Starlette(routes=[
        Route("/api/settings", endpoint=srv.api_settings_get, methods=["GET"]),
        Route("/api/settings", endpoint=srv.api_settings_post, methods=["POST"]),
        Route("/api/mcp/status", endpoint=mcp_api.api_mcp_status, methods=["GET"]),
        Route("/api/mcp/refresh", endpoint=mcp_api.api_mcp_refresh, methods=["POST"]),
        Route("/api/mcp/test", endpoint=mcp_api.api_mcp_test, methods=["POST"]),
    ])
    app.state.drive_root = drive_root
    app.state.repo_dir = tmp_path / "repo"
    return TestClient(app), patches


def test_test_endpoint_uses_selected_settings_and_edited_cwd(tmp_path, monkeypatch):
    seen = []

    async def list_tools(cfg, timeout):
        seen.append(cfg)
        return [{"name": "probe", "description": cfg.env["TOKEN"], "input_schema": {}}]

    mcp_client.get_manager()._async_list_tools = list_tools
    raw = {"id": "selected", "enabled": True, "transport": "stdio", "command": "python",
           "cwd": "/saved/project", "env_from_settings": {"TOKEN": "CUSTOM_MCP_KEY"}}
    settings = {"MCP_ENABLED": True, "MCP_SERVERS": [raw], "CUSTOM_MCP_KEY": "synthetic-660-api"}
    client, patches = _make_client(tmp_path, monkeypatch)
    try:
        with patch("ouroboros.gateway.mcp.load_settings", return_value=settings):
            response = client.post("/api/mcp/test", json={"server_id": "selected", "server": {**raw, "cwd": "/edited/project"}})
        assert response.json()["ok"]
        assert seen[-1].cwd == "/edited/project"
        assert seen[-1].env == {"TOKEN": settings["CUSTOM_MCP_KEY"]}
        assert settings["CUSTOM_MCP_KEY"] not in response.text
        assert raw["cwd"] == "/saved/project"
    finally:
        client.close()
        for item in patches:
            item.stop()


def _stop(patches):
    for p in patches:
        try:
            p.stop()
        except RuntimeError:
            pass


def test_status_endpoint_returns_redacted_payload(tmp_path, monkeypatch):
    from ouroboros import config

    fake = _FakeTransport([
        {"name": "ping", "description": "Ping", "input_schema": {"type": "object", "properties": {}}},
    ])
    _wire_singleton(fake)
    settings = {
        "MCP_ENABLED": True,
        "MCP_TOOL_TIMEOUT_SEC": 30,
        "MCP_SERVERS": [_good_server()],
    }
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    mcp_client.reconfigure_from_settings(settings)
    mcp_client.get_manager().refresh_server("demo")

    client, patches = _make_client(tmp_path, monkeypatch)
    try:
        resp = client.get("/api/mcp/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["enabled"] is True
        assert data["sdk_available"] in (True, False)  # depends on host
        body = data["servers"]
        assert body and body[0]["id"] == "demo"
        assert body[0]["auth_configured"] is True
        assert "auth_token" not in body[0]  # never leaked
        assert "secret-1234" not in resp.text
    finally:
        _stop(patches)


def test_test_endpoint_with_inline_server(tmp_path, monkeypatch):
    fake = _FakeTransport([
        {"name": "hello", "description": "Say hi", "input_schema": {}},
    ])
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings({
        "MCP_ENABLED": True,
        "MCP_TOOL_TIMEOUT_SEC": 10,
        "MCP_SERVERS": [],
    })
    client, patches = _make_client(tmp_path, monkeypatch)
    try:
        with patch("ouroboros.gateway.mcp.load_settings", return_value={
            "MCP_ENABLED": True,
            "MCP_TOOL_TIMEOUT_SEC": 10,
            "MCP_SERVERS": [],
        }):
            _wire_singleton(fake)
            resp = client.post(
                "/api/mcp/test",
                json={"server": _good_server(id="probe")},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["tool_count"] == 1
        assert data["tools"][0]["name"] == "hello"
    finally:
        _stop(patches)


def test_test_endpoint_accepts_inline_stdio_server(tmp_path, monkeypatch):
    fake = _FakeTransport([
        {"name": "hello", "description": "Say hi", "input_schema": {}},
    ])
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings({
        "MCP_ENABLED": True,
        "MCP_TOOL_TIMEOUT_SEC": 10,
        "MCP_SERVERS": [],
    })
    client, patches = _make_client(tmp_path, monkeypatch)
    try:
        with patch("ouroboros.gateway.mcp.load_settings", return_value={
            "MCP_ENABLED": True,
            "MCP_TOOL_TIMEOUT_SEC": 10,
            "MCP_SERVERS": [],
        }):
            _wire_singleton(fake)
            resp = client.post(
                "/api/mcp/test",
                json={"server": {
                    "id": "local",
                    "transport": "stdio",
                    "command": "python3",
                    "args": ["server.py", "value with spaces"],
                }},
            )
        assert resp.status_code == 200
        assert resp.json()["ok"] is True
        assert fake.list_calls[-1][1:3] == ("", "")
        assert fake.list_calls[-1][4:] == (
            "python3",
            ["server.py", "value with spaces"],
        )
    finally:
        _stop(patches)


@pytest.mark.parametrize("mask", ["Bear...", "Bearer p..."])
def test_test_endpoint_rehydrates_masked_inline_candidate_by_server_id(tmp_path, monkeypatch, mask):
    """Saved-server Test flow must use edited fields plus persisted token.

    A saved card arrives in the UI with a masked auth token. If the user
    edits URL/transport/header and clicks Test, the frontend sends both
    ``server_id`` and the edited inline ``server`` payload. The backend
    must rehydrate the masked token from saved settings while preserving
    the edited URL (otherwise Test either runs unauthenticated or checks
    stale config).
    """
    fake = _FakeTransport([
        {"name": "hello", "description": "Say hi", "input_schema": {}},
    ])
    _wire_singleton(fake)
    persisted = _good_server(id="demo", url="https://saved.example/mcp")
    persisted["auth_token"] = "Bearer persisted-secret"
    mcp_client.reconfigure_from_settings({
        "MCP_ENABLED": True,
        "MCP_TOOL_TIMEOUT_SEC": 10,
        "MCP_SERVERS": [persisted],
    })
    client, patches = _make_client(tmp_path, monkeypatch)
    try:
        with patch("ouroboros.gateway.mcp.load_settings", return_value={
            "MCP_ENABLED": True,
            "MCP_TOOL_TIMEOUT_SEC": 10,
            "MCP_SERVERS": [persisted],
        }):
            _wire_singleton(fake)
            edited = dict(persisted)
            edited["url"] = "https://edited.example/mcp"
            edited["auth_token"] = mask
            resp = client.post(
                "/api/mcp/test",
                json={"server_id": "demo", "server": edited},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert fake.list_calls, "fake transport was not called"
        # It must test the edited candidate URL while using the persisted
        # real token rehydrated from saved settings.
        assert fake.list_calls[-1][1] == "https://edited.example/mcp"
        assert fake.list_calls[-1][2] == "Bearer persisted-secret"
        assert "persisted-secret" not in resp.text
    finally:
        _stop(patches)


_MCP_TOKEN_CASES = [
    (" Bearer persisted-secret", " Bearer ...", True),
    ("    Bearer persisted-secret", "    Bear...", True),  # four visible characters after trimming
    ("\r\n\r\nBearer persisted-secret", "Bear...", True),  # a single-line input drops CR/LF
    (" Bearer persisted-secret", " Bea...", False),
    ("\nabcde", "abc...", False),
]


@pytest.mark.parametrize("original,posted,keep", _MCP_TOKEN_CASES)
def test_old_mcp_token_echo_is_bound_to_the_saved_recipient(tmp_path, monkeypatch, original, posted, keep):
    fake = _FakeTransport([])
    saved = _good_server(auth_token=original)
    client, patches = _make_client(tmp_path, monkeypatch)
    try:
        with patch("ouroboros.gateway.mcp.load_settings", return_value={"MCP_ENABLED": True, "MCP_SERVERS": [saved]}):
            _wire_singleton(fake)

            def probe(**fields):
                return client.post("/api/mcp/test", json={"server_id": "demo", "server": {**saved, **fields}})

            other = "https://other.example.invalid/mcp"
            if keep:
                for edit in ({"url": other}, {"auth_header": "X-Other"}, {"transport": "sse"}):
                    refused = probe(auth_token=posted, **edit)
                    assert refused.status_code == 409 and refused.json()["code"] == "MCP_HEADER_REENTER"
                assert not fake.list_calls
            assert probe(auth_token=posted).json()["ok"]
            assert fake.list_calls[-1][2] == (original if keep else posted).strip()
            assert probe(auth_token=" Bonjour...", url=other).json()["ok"]
            assert fake.list_calls[-1][1:3] == (other, "Bonjour...")
    finally:
        _stop(patches)


@pytest.mark.parametrize("original,posted,keep", _MCP_TOKEN_CASES)
def test_mcp_save_distinguishes_old_echo_from_short_replacement(
        settings_client, settings_refresh_request, original, posted, keep):  # noqa: F811
    client, on_disk, saved = settings_client
    server = _good_server(auth_token=original)
    on_disk.update(MCP_ENABLED=False, MCP_SERVERS=[server])
    edited = {**server, "name": "Renamed", "allowed_tools": ["search"], "auth_token": posted}
    if keep:
        refused = client.post("/api/settings", json={"MCP_SERVERS": [{**edited, "auth_header": "X-Other"}]})
        assert refused.status_code == 409 and refused.json()["code"] == "MCP_HEADER_REENTER"
        assert not saved
    response = client.post("/api/settings", json={"MCP_SERVERS": [edited]})
    assert response.status_code == 200, response.text
    assert saved["MCP_SERVERS"] == [{**edited, "auth_token": original if keep else posted}]


def test_test_endpoint_accepts_friendly_server_id(tmp_path, monkeypatch):
    """Single-server test lookup canonicalizes ``server_id`` before matching."""
    fake = _FakeTransport([
        {"name": "hello", "description": "Say hi", "input_schema": {}},
    ])
    _wire_singleton(fake)
    persisted = _good_server(id="GitHub Server!", url="https://saved.example/mcp")
    persisted["auth_token"] = "Bearer persisted-secret"
    mcp_client.reconfigure_from_settings({
        "MCP_ENABLED": True,
        "MCP_TOOL_TIMEOUT_SEC": 10,
        "MCP_SERVERS": [persisted],
    })
    client, patches = _make_client(tmp_path, monkeypatch)
    try:
        with patch("ouroboros.gateway.mcp.load_settings", return_value={
            "MCP_ENABLED": True,
            "MCP_TOOL_TIMEOUT_SEC": 10,
            "MCP_SERVERS": [persisted],
        }):
            _wire_singleton(fake)
            resp = client.post("/api/mcp/test", json={"server_id": "GitHub Server!"})
        assert resp.status_code == 200
        assert resp.json()["ok"] is True
        assert fake.list_calls[-1][0] == "github_server"
    finally:
        _stop(patches)


def test_test_endpoint_rejects_invalid_url(tmp_path, monkeypatch):
    client, patches = _make_client(tmp_path, monkeypatch)
    try:
        with patch("ouroboros.gateway.mcp.load_settings", return_value={
            "MCP_ENABLED": True,
            "MCP_TOOL_TIMEOUT_SEC": 10,
            "MCP_SERVERS": [],
        }):
            resp = client.post(
                "/api/mcp/test",
                json={"server": {"id": "x", "url": "ftp://nope"}},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is False
        assert "Invalid" in data["error"]
    finally:
        _stop(patches)


def test_refresh_endpoint_targets_single_server(tmp_path, monkeypatch):
    fake = _FakeTransport([
        {"name": "ping", "description": "", "input_schema": {"type": "object", "properties": {}}},
    ])
    _wire_singleton(fake)
    mcp_client.reconfigure_from_settings({
        "MCP_ENABLED": True,
        "MCP_TOOL_TIMEOUT_SEC": 10,
        "MCP_SERVERS": [_good_server()],
    })
    client, patches = _make_client(tmp_path, monkeypatch)
    try:
        with patch("ouroboros.gateway.mcp.load_settings", return_value={
            "MCP_ENABLED": True,
            "MCP_TOOL_TIMEOUT_SEC": 10,
            "MCP_SERVERS": [_good_server()],
        }):
            _wire_singleton(fake)
            resp = client.post("/api/mcp/refresh", json={"server_id": "demo"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["server_id"] == "demo"
        assert data["ok"] is True
        assert data["tool_count"] == 1
    finally:
        _stop(patches)


def test_settings_mcp_flags_survive_browser_json(settings_client, settings_refresh_request):  # noqa: F811
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed for the browser JSON round-trip")
    client, on_disk, saved = settings_client
    values = json.loads('[1.0, 1.0, 1, true, false, "1", " YES ", "false", "1.0"]')
    flag_keys = ("enabled", "schemas_at_start", "task_session", "browser_policy")
    rows = [dict(id=f"example-{i}", url="https://example.test/mcp", enabled=value, schemas_at_start=value)
            for i, value in enumerate(values)]
    server_name = "Example → Browser"
    rows[0]["name"] = server_name
    rows[1].update(task_session=1.0, browser_policy=1.0)
    on_disk.update(MCP_ENABLED=False, MCP_SERVERS=rows)
    original = json.dumps(rows)

    # writeEntry edits one row but JSON.stringify sends every row from a fresh Settings GET.
    def save_field(index, field, value):
        response = client.get("/api/settings")
        assert response.status_code == 200, response.text
        body = subprocess.run([node, "-e", "const {MCP_SERVERS} = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));"
                               "MCP_SERVERS[process.argv[1]][process.argv[2]] = JSON.parse(process.argv[3]);"
                               "process.stdout.write(JSON.stringify({MCP_SERVERS}));", str(index), field, json.dumps(value)],
                              input=response.text, capture_output=True, encoding="utf-8", check=True, timeout=10).stdout
        posted = client.post("/api/settings", content=body, headers={"content-type": "application/json"})
        assert posted.status_code == 200, posted.text

    save_field(0, "schemas_at_start", True)
    assert json.dumps(rows) == original, "the reader must not edit its input"
    stored = saved["MCP_SERVERS"]
    assert stored[0]["name"] == server_name
    assert stored[0]["enabled"] is False and stored[0]["schemas_at_start"] is True
    assert all(stored[1][key] is False for key in flag_keys)
    assert json.dumps([row["enabled"] for row in stored[2:]]) == json.dumps(values[2:])
    assert [mcp_client.normalize_server_config(row, settings={}).enabled for row in stored] == [
        False, False, True, True, False, True, True, False, False]

    save_field(0, "enabled", True)
    assert mcp_client.normalize_server_config(saved["MCP_SERVERS"][0], settings={}).enabled
    save_field(2, "enabled", False)
    assert not mcp_client.normalize_server_config(saved["MCP_SERVERS"][2], settings={}).enabled


def test_settings_post_rehydrates_masked_auth_token(tmp_path, monkeypatch, settings_refresh_request):
    """End-to-end HTTP test: real token must survive a masked-token round-trip.

    The UI flow is:
      1. GET /api/settings  -> server returns auth_token masked as ``"abcd..."``.
      2. User edits other fields (name, transport, allowed_tools, ...).
      3. POST /api/settings -> the masked token must be replaced by the
         on-disk real token before persistence; otherwise the next save
         silently overwrites the working credential with the literal
         mask string.

    This is the test critic finding #4 (real bug surface). The mask is
    written by ``server._mask_mcp_servers_payload`` and the rehydration
    is performed by ``server._rehydrate_mcp_servers_payload``; both
    paths must hold for this round-trip to succeed.
    """
    import server as srv

    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    tmp_path / "settings.json"

    # Seed: a real auth token already saved on disk.
    real_token = "Bearer plaintext-live-token-DO-NOT-LEAK"
    on_disk = {
        "MCP_ENABLED": True,
        "MCP_TOOL_TIMEOUT_SEC": 60,
        "MCP_SERVERS": [
            {
                "id": "demo",
                "name": "Demo",
                "enabled": True,
                "transport": "streamable_http",
                "url": "https://example.com/mcp",
                "auth_header": "Authorization",
                "auth_token": real_token,
                "allowed_tools": [],
            }
        ],
    }

    saved_payload: Dict[str, Any] = {}

    def fake_load_settings():
        # Always return a fresh copy so the merge logic does not mutate
        # the shared seed dict in place.
        import copy
        return copy.deepcopy(on_disk)

    def fake_save_settings(settings, *_, **__):
        saved_payload.clear()
        saved_payload.update(settings)
        # Mirror what ``save_settings`` would do: persist for subsequent
        # ``load_settings`` calls in the same test by mutating the seed.
        on_disk.update(settings)

    patches = [
        patch.object(srv, "_start_supervisor_if_needed", lambda *_a, **_k: None),
        patch.object(srv, "_apply_settings_to_env", lambda *_a, **_k: None),
        patch.object(srv, "apply_runtime_provider_defaults", lambda s: (dict(s), False, [])),
        patch.object(srv, "load_settings", side_effect=fake_load_settings),
        patch.object(srv, "save_settings", side_effect=fake_save_settings),
        patch.object(srv._gateway_settings, "_owner_read_settings_raw", side_effect=fake_load_settings),
        patch.object(srv._gateway_settings, "settings_read_view", side_effect=lambda **_: (fake_load_settings(), fake_load_settings())),
        patch.object(srv._gateway_settings, "_owner_write_settings", side_effect=fake_save_settings),
        patch("ouroboros.server_auth.get_configured_network_password", return_value=""),
    ]
    for p in patches:
        p.start()
    try:
        app = Starlette(routes=[
            Route("/api/settings", endpoint=srv.api_settings_get, methods=["GET"]),
            Route("/api/settings", endpoint=srv.api_settings_post, methods=["POST"]),
        ])
        app.state.drive_root = drive_root
        app.state.repo_dir = tmp_path / "repo"
        with TestClient(app) as client:
            # Step 1: GET — verify the wire surface masks the token.
            resp = client.get("/api/settings")
            assert resp.status_code == 200
            wire_servers = resp.json().get("MCP_SERVERS") or []
            assert wire_servers and wire_servers[0]["auth_configured"] is True
            wire_token = wire_servers[0]["auth_token"]
            assert wire_token != real_token  # must be masked
            assert real_token not in resp.text

            # Step 2 + 3: POST the wire shape back unchanged (user edited
            # `name` / `allowed_tools` but did NOT re-type the token).
            edited = dict(wire_servers[0])
            edited["name"] = "Demo Renamed"
            edited["allowed_tools"] = ["search"]
            payload = {
                "MCP_ENABLED": True,
                "MCP_TOOL_TIMEOUT_SEC": 90,
                "MCP_SERVERS": [edited],
            }
            resp = client.post("/api/settings", json=payload)
            assert resp.status_code == 200, resp.text

            # Persisted dict must contain the REAL token, not the mask.
            persisted_servers = saved_payload.get("MCP_SERVERS") or []
            assert persisted_servers, "MCP_SERVERS not persisted"
            persisted = persisted_servers[0]
            assert persisted["auth_token"] == real_token, (
                f"Rehydration regression: expected real token, got {persisted['auth_token']!r}"
            )
            # And the cosmetic edits flowed through.
            assert persisted["name"] == "Demo Renamed"
            assert persisted["allowed_tools"] == ["search"]
            assert saved_payload["MCP_TOOL_TIMEOUT_SEC"] == 90
            settings_refresh_request.assert_called_once_with(reason="settings")
    finally:
        _stop(patches)


def test_settings_post_canonicalizes_mcp_server_ids(tmp_path, monkeypatch, settings_refresh_request):
    """Friendly server ids should be canonicalized before persistence.

    This keeps settings.json, /api/settings, /api/mcp/status, and single
    server actions from disagreeing about the id for e.g. "GitHub Server!".
    """
    import server as srv

    _wire_singleton(_FakeTransport([]))  # Exercise refresh without a live example.com request.

    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    saved_payload: Dict[str, Any] = {}

    def fake_load_settings():
        return {
            "MCP_ENABLED": True,
            "MCP_TOOL_TIMEOUT_SEC": 60,
            "MCP_SERVERS": [
                {
                    "id": "GitHub Server!",
                    "name": "GitHub",
                    "enabled": True,
                    "transport": "streamable_http",
                    "url": "https://example.com/mcp",
                    "auth_header": "Authorization",
                    "auth_token": "Bearer real-token",
                    "allowed_tools": [],
                }
            ],
        }

    def fake_save_settings(settings, *_, **__):
        saved_payload.clear()
        saved_payload.update(settings)

    patches = [
        patch.object(srv, "_start_supervisor_if_needed", lambda *_a, **_k: None),
        patch.object(srv, "_apply_settings_to_env", lambda *_a, **_k: None),
        patch.object(srv, "apply_runtime_provider_defaults", lambda s: (dict(s), False, [])),
        patch.object(srv, "load_settings", side_effect=fake_load_settings),
        patch.object(srv, "save_settings", side_effect=fake_save_settings),
        patch.object(srv._gateway_settings, "_owner_read_settings_raw", side_effect=fake_load_settings),
        patch.object(srv._gateway_settings, "settings_read_view", side_effect=lambda **_: (fake_load_settings(), fake_load_settings())),
        patch.object(srv._gateway_settings, "_owner_write_settings", side_effect=fake_save_settings),
        patch("ouroboros.server_auth.get_configured_network_password", return_value=""),
    ]
    for p in patches:
        p.start()
    try:
        app = Starlette(routes=[
            Route("/api/settings", endpoint=srv.api_settings_get, methods=["GET"]),
            Route("/api/settings", endpoint=srv.api_settings_post, methods=["POST"]),
        ])
        app.state.drive_root = drive_root
        app.state.repo_dir = tmp_path / "repo"
        with TestClient(app) as client:
            get_resp = client.get("/api/settings")
            assert get_resp.status_code == 200
            assert (get_resp.json().get("MCP_SERVERS") or [])[0]["id"] == "github_server"

            post_resp = client.post(
                "/api/settings",
                json={
                    "MCP_ENABLED": True,
                    "MCP_TOOL_TIMEOUT_SEC": 60,
                    "MCP_SERVERS": [
                        {
                            "id": "GitHub Server!",
                            "name": "GitHub",
                            "enabled": True,
                            "transport": "streamable_http",
                            "url": "https://example.com/mcp",
                            "auth_header": "Authorization",
                            "auth_token": "Bearer r...",
                            "auth_configured": True,
                            "allowed_tools": [],
                        }
                    ],
                },
            )
            assert post_resp.status_code == 200, post_resp.text
            persisted = (saved_payload.get("MCP_SERVERS") or [])[0]
            assert persisted["id"] == "github_server"
            assert persisted["auth_token"] == "Bearer real-token"
            settings_refresh_request.assert_called_once_with(reason="settings")
    finally:
        _stop(patches)


def test_settings_get_masks_mcp_auth_token(tmp_path, monkeypatch):
    """The full /api/settings GET path must mask MCP auth tokens.

    This is independent of the manager — the mask is applied in
    ``server.api_settings_get``.
    """
    import server as srv

    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    fake_settings = {
        "MCP_ENABLED": True,
        "MCP_TOOL_TIMEOUT_SEC": 30,
        "MCP_SERVERS": [_good_server(auth_token="Bearer plain-text-token-XYZ")],
    }
    patches = [
        patch.object(srv, "_start_supervisor_if_needed", lambda *_a, **_k: None),
        patch.object(srv, "_apply_settings_to_env", lambda *_a, **_k: None),
        patch.object(srv, "apply_runtime_provider_defaults", lambda s: (dict(s), False, [])),
        patch.object(srv, "load_settings", return_value=fake_settings),
        patch.object(srv._gateway_settings, "settings_read_view", return_value=(fake_settings, {})),
        patch("ouroboros.server_auth.get_configured_network_password", return_value=""),
    ]
    for p in patches:
        p.start()
    try:
        app = Starlette(routes=[
            Route("/api/settings", endpoint=srv.api_settings_get, methods=["GET"]),
        ])
        app.state.drive_root = drive_root
        app.state.repo_dir = tmp_path / "repo"
        with TestClient(app) as client:
            resp = client.get("/api/settings")
            assert resp.status_code == 200
            assert "plain-text-token-XYZ" not in resp.text
            data = resp.json()
            servers = data.get("MCP_SERVERS") or []
            assert servers and servers[0]["auth_configured"] is True
            assert servers[0]["auth_token"] != "Bearer plain-text-token-XYZ"
    finally:
        _stop(patches)


@pytest.fixture(autouse=True)
def _private_mcp_catalog_root(tmp_path, monkeypatch):
    from ouroboros import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)


@pytest.fixture
def recovery_mcp(tmp_path, monkeypatch):
    """Real HTTP routes and manager, with synthetic OAuth and tool exchanges only."""
    from ouroboros import config
    from ouroboros.gateway import mcp as mcp_api

    settings = {"MCP_ENABLED": True, "MCP_SERVERS": [
        _good_server(id="notes", auth_token=""), _good_server(id="keyed_api"),
        {"id": "local_files", "enabled": True, "transport": "stdio", "command": "fictional"},
    ]}
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    config.SETTINGS_PATH.write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setattr(config, "load_settings", lambda **_options: settings)
    monkeypatch.setattr(mcp_api, "load_settings", lambda: settings)
    manager = mcp_client.get_manager()
    manager.reconfigure(settings)
    exchange = Mock()

    async def complete(grant, returned):
        exchange(grant.path.stem, returned)
        nonce = f"synthetic-consent-{exchange.call_count}"
        doc = {"consent_nonce": nonce, "client": {"client_id": "mock-client"},
               "tokens": {"access_token": f"mock-bearer-{exchange.call_count}", "scope": "list"}}
        assert oauth_engine.save(grant, doc)
        return doc

    monkeypatch.setattr(oauth_engine, "complete", complete)
    with TestClient(Starlette(routes=mcp_api.mcp_routes())) as client:
        yield SimpleNamespace(client=client, manager=manager, settings=settings, exchange=exchange)


def _provider_fields():
    return {"state": oauth_engine.state("mcp", "notes", "mock-nonce"), "code": "one-time-test-code"}


def _pasted_address():
    return "https://callback.example.test/return?" + urlencode(_provider_fields())


@pytest.fixture
def saved_recovery_mcp(recovery_mcp, monkeypatch):
    from ouroboros import config
    from ouroboros.gateway import mcp as mcp_api

    path = config.SETTINGS_PATH
    path.write_text(json.dumps(recovery_mcp.settings), encoding="utf-8")

    def read(*, strict=False):
        return config.load_settings_lock_held(_settings_lock_held=False, strict=strict)

    monkeypatch.setattr(config, "load_settings", read)
    monkeypatch.setattr(mcp_api, "load_settings", lambda: read(strict=True))
    return recovery_mcp, path


@pytest.mark.parametrize("action", ["begin", "complete", "sign_out", "refresh", "test"])
def test_saved_card_actions_compare_the_settings_list_token_before_resolving_target(saved_recovery_mcp, monkeypatch, action):
    from ouroboros.gateway.owner_settings import setting_tokens, settings_read_view
    from tests._client_contract import assert_bound

    recovery, path = saved_recovery_mcp
    transport = _FakeTransport([])
    _wire_singleton(transport)
    seen = []

    async def step(cfg, **_options):
        seen.append(cfg.url)
        return {"server": cfg.id}

    monkeypatch.setattr(mcp_oauth, "begin", step)
    monkeypatch.setattr(mcp_oauth, "sign_out", step)

    def condition():
        effective, document = settings_read_view(strict=True)
        return setting_tokens(document, ("MCP_SERVERS",), effective=effective)

    body = {"server_id": "notes", "if_unchanged": condition()}
    if action in ("begin", "complete", "sign_out"):
        route = "/api/mcp/sign-in"
        body["action"] = action
        if action == "complete":
            body["returned_url"] = _pasted_address()
    else:
        route = f"/api/mcp/{action}"
    old = recovery.manager.server_config("notes").url
    new = "https://second.example.test/mcp"
    recovery.settings["MCP_SERVERS"][0]["url"] = new
    path.write_text(json.dumps(recovery.settings), encoding="utf-8")
    refusal = recovery.client.post(route, json=body)
    assert refusal.status_code == 409 and refusal.json()["ok"] is False
    assert assert_bound(f"POST {route}", refusal) == {
        "/api/mcp/sign-in": "McpSignInResponse", "/api/mcp/refresh": "McpRefreshResponse", "/api/mcp/test": "McpTestResponse",
    }[route]
    assert refusal.json()["code"] == "MCP_SETTINGS_CHANGED" and refusal.json()["error"]
    assert seen == transport.list_calls == [] and recovery.exchange.call_count == 0
    assert recovery.manager.server_config("notes").url == old  # the stale action did not even adopt a new target

    response = recovery.client.post(route, json={**body, "if_unchanged": condition()})
    assert response.status_code == 200 and response.json()["ok"] is True
    if action in ("complete", "refresh", "test"):
        assert [call[1] for call in transport.list_calls] == [new]
        assert recovery.exchange.call_count == int(action == "complete")
    else:
        assert seen == [new]


@pytest.mark.parametrize("case", ["saved", "selected_form", "unselected_form", "changed_row", "ambiguous",
                                  "pruned_then_replaced", "new_consent", "step_up", "success"])
def test_saved_card_test_records_a_first_challenge_without_replacing_a_current_grant(
    saved_recovery_mcp, monkeypatch, case,
):
    recovery, path = saved_recovery_mcp
    client, manager = recovery.client, recovery.manager
    original = manager.server_config("notes")
    grant = mcp_oauth._path(original.id)
    mcp_oauth._save(original, {"tokens": {"access_token": "synthetic-old-consent"}})
    before = grant.read_bytes()
    current = {**recovery.settings["MCP_SERVERS"][0], "url": "https://replacement.example.test/mcp"}

    def save_rows(*rows):
        path.write_text(json.dumps({**recovery.settings, "MCP_SERVERS": list(rows)}), encoding="utf-8")

    save_rows(current)  # the replacement is saved; the earlier address's grant survived deferred prune
    check = Mock(wraps=mcp_oauth._saved_sign_in_address)
    monkeypatch.setattr(mcp_oauth, "_saved_sign_in_address", check)
    sent, newer_grant = [], []

    @asynccontextmanager
    async def session(cfg):
        async def answer(request):
            sent.append((str(request.url), request.headers.get("Authorization")))
            if case == "changed_row":  # same address but no longer the row Test captured
                save_rows({**current, "name": "Changed while connecting"})
            elif case == "ambiguous":
                save_rows(current, {**current, "url": original.url})
            elif case == "pruned_then_replaced":
                save_rows({**current, "url": "https://newest.example.test/mcp"})
                grant.unlink()  # configuration pruning completed before the old Test heard the challenge
            elif case == "new_consent":
                grant.unlink()  # a completed sign-in for the replacement followed the Test's send
                async with mcp_oauth._locked(cfg):
                    mcp_oauth._save(cfg, {"tokens": {"access_token": "synthetic-new-consent"}})
                newer_grant.append(grant.read_bytes())
            if case == "success":
                return httpx.Response(200)
            if case == "step_up":
                return httpx.Response(403, headers={"WWW-Authenticate": 'Bearer error="insufficient_scope", scope="list"'})
            return httpx.Response(401, headers={"WWW-Authenticate": "Bearer"})

        async with httpx.AsyncClient(auth=mcp_oauth.StoredBearer(cfg), transport=httpx.MockTransport(answer)) as http:
            async def initialize():
                (await http.get(cfg.url)).raise_for_status()
                return SimpleNamespace(instructions="")

            async def list_tools():
                return SimpleNamespace(tools=[SimpleNamespace(name="discovered")])

            yield SimpleNamespace(initialize=initialize, list_tools=list_tools)

    monkeypatch.setattr(mcp_client, "_session", session)
    manager._async_list_tools = lambda cfg, timeout: mcp_client._list_tools_async(cfg, timeout_sec=timeout)
    status = client.get("/api/mcp/status").json()
    body = {"server_id": original.id, "if_unchanged": {"MCP_SERVERS": status["server_list_token"]}}
    if case == "selected_form":
        body["server"] = current  # even identical submitted values are a form, not proof of a selected saved Test
    elif case == "unselected_form":
        body = {"server": current}
    response = client.post("/api/mcp/test", json=body)
    assert response.status_code == 200 and sent == [(current["url"], None)]
    result = response.json()
    assert not mcp_catalog.catalog_path(original.id).exists()  # Test never publishes a tool catalog
    if case == "saved":
        assert not result["ok"] and "MCP_AUTH_REQUIRED" in result["error"]
        filed = json.loads(grant.read_bytes())
        assert filed["url"] == current["url"] and "tokens" not in filed
        row = next(row for row in client.get("/api/mcp/status").json()["servers"] if row["id"] == original.id)
        assert row["sign_in"]["state"] == "sign_in_required" and row["sign_in"]["reason"] == "not_signed_in"
        check.assert_called_once()
    elif case in ("changed_row", "ambiguous", "pruned_then_replaced"):
        assert not result["ok"] and result["code"] == "MCP_REFRESH_STALE"
        if case == "pruned_then_replaced":
            assert not grant.exists()
        else:
            assert grant.read_bytes() == before
        check.assert_called_once()
    elif case == "new_consent":
        assert not result["ok"] and result["code"] == "MCP_REFRESH_STALE"
        assert newer_grant == [grant.read_bytes()] != [before]
        check.assert_not_called()
    else:
        if case == "success":
            assert result["ok"] and result["tool_count"] == 1
        else:
            assert not result["ok"] and "MCP_AUTH_REQUIRED" in result["error"]
        assert grant.read_bytes() == before
        check.assert_not_called()


def test_unreadable_settings_keep_status_and_post_sign_in_listing_unconfirmed(saved_recovery_mcp, monkeypatch):
    from tests._client_contract import assert_bound

    recovery, path = saved_recovery_mcp
    client, manager = recovery.client, recovery.manager
    transport = _FakeTransport([{"name": "last_good", "input_schema": {}}])
    _wire_singleton(transport)
    before = client.post("/api/mcp/refresh", json={"server_id": "notes"}).json()
    catalog = mcp_catalog.catalog_path("notes").read_bytes()
    clean = path.read_bytes()
    path.write_text("{", encoding="utf-8")
    status = client.get("/api/mcp/status")
    assert status.status_code == 503 and assert_bound("GET /api/mcp/status", status) == "ErrorResponse"
    assert "server_list_token" not in status.json()
    for action, extra in (("test", {}), ("refresh", {}), ("sign-in", {"action": "begin"})):
        route = f"/api/mcp/{action}"
        refused = client.post(route, json={"server_id": "notes", **extra})
        assert refused.status_code == 503 and assert_bound(f"POST {route}", refused) == "ErrorResponse"
    assert manager.server_config("notes") is not None
    path.write_bytes(clean)

    finish = oauth_engine.complete

    async def complete(grant, returned):
        doc = await finish(grant, returned)
        path.write_text("{", encoding="utf-8")
        return doc

    monkeypatch.setattr(oauth_engine, "complete", complete)
    receipt = client.post("/api/mcp/sign-in", json={"action": "complete", **_provider_fields()}).json()
    assert receipt["ok"] is True and receipt["listing"]["code"] == "MCP_REFRESH_ERROR"
    assert receipt["listing"]["published"] is False and "tool_count" not in receipt["listing"]
    assert len(transport.list_calls) == 1 and recovery.exchange.call_count == 1
    assert mcp_catalog.catalog_path("notes").read_bytes() == catalog
    row = next(row for row in manager.status_payload()["servers"] if row["id"] == "notes")
    assert row["listed_at"] == before["listed_at"] and row["tool_count"] == 1


@pytest.mark.parametrize("change", ["address", "pending", "sign_out", "late_refusal"])
def test_old_listing_refusal_cannot_mark_a_replacement(saved_recovery_mcp, change):
    recovery_mcp, path = saved_recovery_mcp
    client, manager = recovery_mcp.client, recovery_mcp.manager
    _wire_singleton(_FakeTransport([{"name": "previous", "input_schema": {}}]))
    assert client.post("/api/mcp/refresh", json={"server_id": "notes"}).json()["published"]
    catalog = mcp_catalog.catalog_path("notes").read_bytes()
    grant_path = mcp_oauth._path("notes")
    kept = []

    async def list_tools(cfg, _timeout):
        async def answer(_request):
            if change in ("address", "late_refusal"):
                recovery_mcp.settings["MCP_SERVERS"][0]["url"] = "https://replacement.example.test/mcp"
                path.write_text(json.dumps(recovery_mcp.settings), encoding="utf-8")
                manager.reconfigure(recovery_mcp.settings)
                current = manager.server_config("notes")
            else:
                current = cfg
            if change == "sign_out":
                await mcp_oauth.sign_out(current)
            else:
                async with mcp_oauth._locked(current):
                    mcp_oauth._save(current, {"pending": {"nonce": "synthetic-next-sign-in"}})
            kept.append(grant_path.read_bytes())
            if change == "late_refusal":  # the transport already classified its answer before publication checked the config
                raise mcp_oauth.MCPAuthRequired(cfg.id, "token_rejected")
            return httpx.Response(401, headers={"WWW-Authenticate": "Bearer"})

        async with httpx.AsyncClient(auth=mcp_oauth.StoredBearer(cfg), transport=httpx.MockTransport(answer)) as http:
            (await http.get(cfg.url)).raise_for_status()
        pytest.fail("the refused listing obtained tools")

    manager._async_list_tools = list_tools
    result = client.post("/api/mcp/refresh", json={"server_id": "notes"}).json()
    assert result["code"] == "MCP_REFRESH_STALE" and not result["published"]
    assert not {"tool_count", "reason", "signed_in"} & result.keys()
    assert kept == [grant_path.read_bytes()] and mcp_catalog.catalog_path("notes").read_bytes() == catalog


def test_completed_sign_in_keeps_a_late_tool_refusal_out_of_status(recovery_mcp):
    manager = recovery_mcp.manager
    _wire_singleton(_FakeTransport([{"name": "previous", "input_schema": {}}]))
    assert manager.refresh_server("notes")["published"]

    async def refused(cfg, *_args):
        async with mcp_oauth._locked(cfg):
            exc = mcp_oauth.MCPAuthRequired(cfg.id, "token_rejected")
            exc.observed_consent = mcp_oauth.listing_snapshot(cfg)
            mcp_oauth._save(cfg, {"consent_nonce": "synthetic-new-consent", "tokens": {"access_token": "synthetic"}})
        raise exc

    manager._async_call_tool = refused
    result = manager._call_tool_result("mcp_notes__previous", {})
    assert result.code == "MCP_UNAVAILABLE" and "sign_in_reason" not in result.meta
    assert "sign-in changed" in result.text and result.meta["mcp_call_not_sent"]
    assert mcp_catalog.latest_call(manager.server_config("notes")) is None


@pytest.mark.parametrize("pasted", [False, True])
def test_sign_in_complete_checks_expected_server_before_exchange(recovery_mcp, pasted):
    returned = {"returned_url": _pasted_address()} if pasted else _provider_fields()
    wrong = recovery_mcp.client.post("/api/mcp/sign-in", json={
        "action": "complete", "server_id": "keyed_api", **returned,
    })
    assert wrong.status_code == 400 and "not a sign-in return" in wrong.json()["error"]
    recovery_mcp.exchange.assert_not_called()

    body = {"action": "complete", **returned}
    if pasted:
        body["server_id"] = "Notes"  # same canonical id; automatic return has no separate id
    good = recovery_mcp.client.post("/api/mcp/sign-in", json=body)
    assert good.status_code == 200 and good.json()["ok"] is True and good.json()["server"] == "notes"
    recovery_mcp.exchange.assert_called_once()


@pytest.mark.parametrize("outcome", ["empty", "partial", "transport", "first_failure", "pause", "publication", "exception"])
def test_sign_in_receipt_reports_catalog_independently_of_the_exchange(recovery_mcp, monkeypatch, outcome):
    from ouroboros.gateway.schema import contract_typed_dict, validate_ingress
    from ouroboros.owner_pause import OwnerPauseRefused

    manager, client = recovery_mcp.manager, recovery_mcp.client
    _wire_singleton(_FakeTransport([{"name": "previous", "input_schema": {}}, {"name": "other", "input_schema": {}}]))
    before = {} if outcome == "first_failure" else client.post("/api/mcp/refresh", json={"server_id": "notes"}).json()

    async def list_tools(cfg, timeout):
        assert recovery_mcp.exchange.call_count == 1  # listing ran after the sign-in exchange
        if outcome in ("transport", "first_failure"):
            raise TimeoutError("tool list timeout")
        if outcome == "pause":
            raise OwnerPauseRefused("owner_pause")
        return {"empty": [], "publication": [{"name": "new", "input_schema": {}}], "partial": [
            {"name": "new", "input_schema": {}}, {"_pagination_truncated": True},
        ]}[outcome]

    manager._async_list_tools = list_tools
    if outcome == "publication":
        monkeypatch.setattr(mcp_catalog, "publish", Mock(side_effect=OSError("test disk full")))
    if outcome == "exception":
        monkeypatch.setattr(manager, "refresh_server", Mock(side_effect=RuntimeError("private test diagnostic")))

    response = client.post("/api/mcp/sign-in", json={"action": "complete", **_provider_fields()})
    body = response.json()
    listing = body["listing"]
    assert response.status_code == 200 and body["ok"] is True and body["scope"] == "list"
    assert not validate_ingress(body, contract_typed_dict("McpSignInResponse"))
    assert "private test diagnostic" not in response.text and "expected_identity" not in response.text
    recovery_mcp.exchange.assert_called_once()
    assert listing["complete"] is (outcome in ("empty", "publication"))
    assert listing["partial"] is (outcome == "partial")
    assert listing["ok"] is (outcome in ("empty", "partial", "publication"))
    assert listing["published"] is (outcome not in ("pause", "publication", "exception"))
    assert listing["retained_previous"] is (outcome in ("partial", "transport"))
    if outcome in ("empty", "publication"):
        assert listing["tool_count"] == (0 if outcome == "empty" else 1) and listing["listed_at"]
    elif outcome in ("partial", "transport"):
        assert listing["tool_count"] == before["tool_count"] == 2 and listing["listed_at"] == before["listed_at"]
    else:
        assert "tool_count" not in listing and "listed_at" not in listing
    if outcome == "pause":
        assert listing["not_started"] is True
    if outcome == "exception":
        assert listing["code"] == "MCP_REFRESH_ERROR" and "not_started" not in listing
    if outcome == "publication":
        assert "test disk full" in listing["publication_error"]


def test_sign_in_listing_excludes_a_replacement_and_keeps_the_exchange(recovery_mcp, monkeypatch):
    manager = recovery_mcp.manager
    replacement = "https://replacement.example.test/mcp"
    transport = _FakeTransport([])
    _wire_singleton(transport)
    finish = mcp_oauth.complete

    async def complete(cfg, **returned):
        result = await finish(cfg, **returned)
        recovery_mcp.settings["MCP_SERVERS"][0]["url"] = replacement
        manager.reconfigure(recovery_mcp.settings)
        return result

    monkeypatch.setattr(mcp_oauth, "complete", complete)
    body = recovery_mcp.client.post("/api/mcp/sign-in", json={"action": "complete", **_provider_fields()}).json()
    assert body["ok"] is True and body["listing"]["code"] == "MCP_REFRESH_STALE"
    assert body["listing"]["not_started"] is True and "tool_count" not in body["listing"]
    assert not transport.list_calls


@pytest.mark.parametrize("withdrawn", [False, True])
def test_sign_in_listing_uses_the_filed_consent_not_a_later_read(recovery_mcp, monkeypatch, withdrawn):
    manager, client = recovery_mcp.manager, recovery_mcp.client
    cfg = manager.server_config("notes")
    transport = _FakeTransport([])
    _wire_singleton(transport)
    finish = oauth_engine.complete

    async def complete(grant, returned):
        filed = await finish(grant, returned)
        if withdrawn:
            await mcp_oauth.sign_out(cfg)
        else:
            assert oauth_engine.save(grant, {**filed, "consent_nonce": "replacement-consent"})
        return filed

    monkeypatch.setattr(oauth_engine, "complete", complete)
    response = client.post("/api/mcp/sign-in", json={"action": "complete", **_provider_fields()})
    body = response.json()
    listing = body["listing"]
    assert body["ok"] and listing["code"] == "MCP_REFRESH_STALE" and listing["not_started"]
    assert not listing["published"] and "tool_count" not in listing and not transport.list_calls
    assert mcp_catalog.identity(cfg) not in response.text and "expected_consent" not in response.text
    assert (mcp_oauth.listing_consent(cfg) or "replacement-consent") not in response.text


@pytest.mark.parametrize("change", ["replace", "out", "late_replace", "rotate", "refused", "scope"])
def test_sign_in_listing_checks_consent_between_pages_and_at_publication(recovery_mcp, monkeypatch, change):
    client, manager = recovery_mcp.client, recovery_mcp.manager
    requests = []
    if change in ("refused", "scope"):
        _wire_singleton(_FakeTransport([{"name": "previous", "input_schema": {}}]))
        previous = manager.refresh_server("notes")

    @asynccontextmanager
    async def session(cfg):
        def answer(request):
            requests.append(request.headers.get("Authorization"))
            if len(requests) == 2 and change == "refused":
                return httpx.Response(401, headers={"WWW-Authenticate": 'Bearer error="invalid_token"'})
            if len(requests) == 2 and change == "scope":
                return httpx.Response(403, headers={"WWW-Authenticate": 'Bearer error="insufficient_scope", scope="more"'})
            return httpx.Response(200)

        async with httpx.AsyncClient(auth=mcp_oauth.StoredBearer(cfg), transport=httpx.MockTransport(answer)) as http:
            async def initialize():
                return SimpleNamespace(instructions="")

            async def list_tools(cursor=None):
                (await http.get(cfg.url)).raise_for_status()
                doc = mcp_oauth._load(cfg)
                if cursor is None:
                    if change == "out":
                        await mcp_oauth.sign_out(cfg)
                    elif change == "replace":
                        mcp_oauth._save(cfg, {**doc, "consent_nonce": "replacement-consent"})
                    elif change == "rotate":
                        doc["tokens"].update(expires_at=0, refresh_token="mock-refresh")
                        mcp_oauth._save(cfg, doc)
                elif change == "late_replace":
                    mcp_oauth._save(cfg, {**doc, "consent_nonce": "replacement-consent"})
                return SimpleNamespace(tools=[SimpleNamespace(name=cursor or "first")],
                                       nextCursor=None if cursor else "second")

            yield SimpleNamespace(initialize=initialize, list_tools=list_tools)

    async def refresh(doc, **kwargs):
        assert change == "rotate" and doc["tokens"]["refresh_token"] == "mock-refresh"
        return httpx.Response(200, request=httpx.Request("POST", "https://issuer.example.test/token"),
                              json={"access_token": "mock-bearer-rotated", "token_type": "Bearer"}), 1.0

    monkeypatch.setattr(mcp_client, "_session", session)
    monkeypatch.setattr(oauth_engine, "refresh_request", refresh)
    manager._async_list_tools = lambda cfg, timeout: mcp_client._list_tools_async(cfg, timeout_sec=timeout)
    receipt = client.post("/api/mcp/sign-in", json={"action": "complete", **_provider_fields()}).json()
    outcome = receipt["listing"]
    assert receipt["ok"] and not outcome["not_started"]
    assert requests[0] == "Bearer mock-bearer-1"
    if change == "rotate":
        assert outcome["ok"] and outcome["published"] and outcome["complete"] and outcome["tool_count"] == 2
        assert requests[1:] == ["Bearer mock-bearer-rotated"]
        assert set(row["raw_name"] for row in manager.list_tools_for_registry()) == {"first", "second"}
    elif change in ("refused", "scope"):
        assert not outcome["ok"] and outcome["published"] and outcome["code"] == "MCP_AUTH_REQUIRED"
        assert outcome["retained_previous"] and outcome["listed_at"] == previous["listed_at"]
        assert outcome["tool_count"] == previous["tool_count"] == 1
        assert outcome["reason"] == ("token_rejected" if change == "refused" else "insufficient_scope")
        assert outcome.get("signed_in", False) is (change == "scope")
        row = next(row for row in manager.status_payload()["servers"] if row["id"] == "notes")
        assert row["latest_attempt"]["ok"] is False and row["listed_at"] == previous["listed_at"]
        assert [tool["name"] for tool in row["tools"]] == ["previous"]
        assert bool(mcp_oauth.listing_consent(manager.server_config("notes"))) is (change == "scope")
        assert len(requests) == 2
    else:
        assert not outcome["ok"] and not outcome["published"] and outcome["code"] == "MCP_REFRESH_STALE"
        assert "tool_count" not in outcome and not mcp_catalog.catalog_path("notes").exists()
        assert len(requests) == (1 if change in ("replace", "out") else 2)


def test_sign_in_receipt_uses_its_own_listing_even_after_another_refresh(recovery_mcp, monkeypatch):
    manager = recovery_mcp.manager
    original = manager.refresh_server
    transport = _FakeTransport([])
    _wire_singleton(transport)

    def refresh_then_replace(server_id, **kwargs):
        listed = original(server_id, **kwargs)
        transport.response = [{"name": "later", "input_schema": {}}]
        assert original(server_id)["tool_count"] == 1
        return listed

    monkeypatch.setattr(manager, "refresh_server", refresh_then_replace)
    body = recovery_mcp.client.post("/api/mcp/sign-in", json={"action": "complete", **_provider_fields()}).json()
    assert body["ok"] is True and body["listing"]["published"] is True and body["listing"]["tool_count"] == 0


def test_mcp_status_exposes_only_the_recovery_fact_of_a_transport_call(recovery_mcp):
    from ouroboros.tools.tool_result import ToolResult
    from ouroboros.gateway.schema import contract_typed_dict, validate_ingress

    manager, client = recovery_mcp.manager, recovery_mcp.client
    _wire_singleton(_FakeTransport([{"name": "note", "input_schema": {}}]))
    refreshed = client.post("/api/mcp/refresh", json={"server_id": "notes"}).json()
    assert refreshed["complete"] and refreshed["published"] and refreshed["tool_count"] == 1
    assert not validate_ingress(refreshed, contract_typed_dict("McpRefreshResponse"))

    async def unanswered(*args):
        raise TimeoutError("hidden call diagnostic")

    manager._async_call_tool = unanswered
    assert manager._call_tool_result("mcp_notes__note", {}).code == "MCP_TIMEOUT"
    failed = client.get("/api/mcp/status").json()
    rows = {row["id"]: row for row in failed["servers"]}
    assert rows["notes"]["sign_in_supported"] is True
    assert rows["keyed_api"]["sign_in_supported"] is False and rows["local_files"]["sign_in_supported"] is False
    assert not validate_ingress(failed, contract_typed_dict("McpStatusResponse"))
    call = rows["notes"]["latest_call"]
    assert call == {"ok": False, "code": "MCP_TIMEOUT", "at": call["at"], "since": call["at"]} and call["at"]
    assert manager.server_records()["facts"]["notes"]["latest_call"] == {**call, "method": "note"}
    assert "hidden call diagnostic" not in json.dumps(failed)

    async def answered_with_error(*args):
        return ToolResult(status="error", code="MCP_ERROR", text="private application message", meta={"mcp_is_error": True})

    manager._async_call_tool = answered_with_error
    assert manager._call_tool_result("mcp_notes__note", {}).status == "error"
    status = client.get("/api/mcp/status").json()
    call = next(row["latest_call"] for row in status["servers"] if row["id"] == "notes")
    assert call == {"ok": True, "code": "", "at": call["at"]}
    assert "private application message" not in json.dumps(status)


def test_mcp_status_does_not_advertise_sign_in_without_the_sdk(recovery_mcp, monkeypatch):
    monkeypatch.setattr(mcp_client, "_MCP_SDK_AVAILABLE", False)
    status = recovery_mcp.client.get("/api/mcp/status").json()
    assert not status["sdk_available"] and status["servers"]
    assert all(row["sign_in_supported"] is False for row in status["servers"])


def test_worker_sign_in_queues_only_a_listing_on_its_own_identity(recovery_mcp, monkeypatch):
    from ouroboros.tools.mcp_sign_in import _mcp_sign_in
    from supervisor import events_worker_reports

    manager = recovery_mcp.manager
    transport = _FakeTransport([])
    _wire_singleton(transport)
    launches = []

    class ImmediateThread:
        def __init__(self, *, target, **kwargs):
            launches.append(target)
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(events_worker_reports, "threading", SimpleNamespace(Thread=ImmediateThread))
    events = queue.Queue()
    ctx = SimpleNamespace(event_queue=events)
    receipt = _mcp_sign_in(ctx, action="complete", returned_url=_pasted_address())
    handed = events.get_nowait()
    cfg = manager.server_config("notes")
    old_identity, old_consent = mcp_catalog.identity(cfg), mcp_oauth.listing_consent(cfg)
    assert handed == {"type": "mcp_signed_in", "server_id": "notes", "expected_identity": old_identity,
                      "expected_consent": old_consent}
    assert json.loads(receipt)["catalog_refresh"] == "queued_for_host"
    assert old_identity not in receipt and old_consent not in receipt

    events_worker_reports._handle_mcp_signed_in({key: value for key, value in handed.items()
                                                 if key != "expected_consent"}, None)
    assert not launches and not transport.list_calls
    _mcp_sign_in(ctx, action="complete", returned_url=_pasted_address())
    next_handoff = events.get_nowait()
    assert next_handoff["expected_identity"] == old_identity and next_handoff["expected_consent"] != old_consent
    events_worker_reports._handle_mcp_signed_in(handed, None)
    assert len(launches) == 1 and not transport.list_calls

    replacement = "https://replacement.example.test/mcp"
    recovery_mcp.settings["MCP_SERVERS"][0]["url"] = replacement
    events_worker_reports._handle_mcp_signed_in(next_handoff, None)
    assert len(launches) == 2 and manager.server_config("notes").url == replacement and not transport.list_calls

    # The synthetic exchange skips begin. Reconcile the old grant as Save does before signing in at a new address.
    mcp_oauth.prune([manager.server_config("notes")])
    _mcp_sign_in(ctx, action="complete", returned_url=_pasted_address())
    events_worker_reports._handle_mcp_signed_in(events.get_nowait(), None)
    assert len(transport.list_calls) == 1 and transport.list_calls[0][:2] == ("notes", replacement)


@pytest.mark.parametrize("disabled", ["client", "server"])
def test_disabled_listing_does_not_block_explicit_sign_in_or_sign_out(saved_recovery_mcp, monkeypatch, disabled):
    recovery, path = saved_recovery_mcp
    client = recovery.client
    transport = _FakeTransport([])
    _wire_singleton(transport)
    if disabled == "client":
        recovery.settings["MCP_ENABLED"] = False
    else:
        recovery.settings["MCP_SERVERS"][0]["enabled"] = False
    path.write_text(json.dumps(recovery.settings), encoding="utf-8")
    started = Mock()

    async def begin(cfg, **_options):
        started(cfg.id)
        return {"server": cfg.id, "url": "https://provider.example.test/authorize"}

    monkeypatch.setattr(mcp_oauth, "begin", begin)
    selection = {"server_id": "notes"}
    outcome = client.post("/api/mcp/refresh", json=selection).json()
    assert (outcome["ok"], outcome["code"], outcome["not_started"]) == (False, "MCP_DISABLED", True)
    assert client.post("/api/mcp/sign-in", json={**selection, "action": "begin"}).json()["ok"] is True
    started.assert_called_once_with("notes")
    done = client.post("/api/mcp/sign-in", json={**selection, "action": "complete", **_provider_fields()}).json()
    assert done["ok"] is True and done["listing"]["code"] == "MCP_DISABLED" and done["listing"]["not_started"] is True
    assert client.post("/api/mcp/sign-in", json={**selection, "action": "sign_out"}).json()["ok"] is True
    assert not transport.list_calls


def test_worker_stale_sign_in_does_not_claim_it_never_ran(recovery_mcp, monkeypatch):
    from ouroboros.tools.mcp_sign_in import _mcp_sign_in
    from ouroboros.tools.tool_result import _published_tool_result

    async def stale(_cfg, **_options):
        raise mcp_oauth.StaleRequest()

    monkeypatch.setattr(mcp_oauth, "begin", stale)
    ctx = SimpleNamespace(_active_builtin_tool_result=None)
    text = _mcp_sign_in(ctx, action="begin", server="notes")
    result = _published_tool_result(ctx, None)
    assert result.text == text and result.code == "MCP_UNAVAILABLE"
    assert result.meta["operation_outcome"] == "unknown" and "sign_in_reason" not in result.meta
    assert "Check its current state" in text and "Nothing ran" not in text
