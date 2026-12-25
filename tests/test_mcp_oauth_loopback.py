"""A remote MCP server's sign-in against a real loopback authorization server (``ouroboros/mcp_oauth.py``).

One FastMCP app is also its own OAuth server through the SDK's provider interface: dynamic
registration, PKCE, refresh tokens that rotate (a reused one is refused, as for public clients),
revocation and an ``iss`` in every return. The real SDK transport lists and calls through
``StoredBearer``; ``begin``, the provider's redirect and ``complete`` run as the owner's browser and
the builtin return page would. Review findings that need no real server run on the shared ``in_memory_provider``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import threading
import time
import urllib.parse

import httpx
import pytest

from ouroboros import config, mcp_catalog, mcp_client, mcp_oauth, oauth_engine
from tests._mcp_loopback import _Provider, bearer_call, in_memory_provider, loopback  # noqa: F401 -- the SSE fixture


def _serve_authorizing_server(running):
    import uvicorn
    from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions, RevocationOptions
    from mcp.server.fastmcp import FastMCP

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    provider = _Provider(base)
    server = FastMCP("signin", host="127.0.0.1", port=port, log_level="WARNING", auth_server_provider=provider,
                     auth=AuthSettings(issuer_url=base, resource_server_url=base + "/mcp", required_scopes=["mcp"],
                                       client_registration_options=ClientRegistrationOptions(
                                           enabled=True, valid_scopes=["mcp"], default_scopes=["mcp"]),
                                       revocation_options=RevocationOptions(enabled=True)))

    @server.tool()
    def echo(text: str) -> str:
        return f"echo:{text}"

    uv = uvicorn.Server(uvicorn.Config(server.streamable_http_app(), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=uv.run, name="mcp-oauth-loopback", daemon=True)
    thread.start()
    running.append((uv, thread))
    deadline = time.monotonic() + 10
    while not uv.started:
        assert thread.is_alive() and time.monotonic() < deadline, "loopback authorization server did not start"
        time.sleep(0.02)
    return provider, base + "/mcp"


@pytest.fixture
def signin(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(mcp_client.MCPManager, "refresh_all_background", lambda *args, **kwargs: None)
    running = []
    mcp_client.reset_manager_for_tests()

    def start():
        provider, url = _serve_authorizing_server(running)
        settings = {"MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": 20,
                    "MCP_SERVERS": [{"id": "docs", "enabled": True, "transport": "streamable_http", "url": url}]}
        manager = mcp_client.get_manager()
        manager.reconfigure(settings)
        return provider, manager, manager.server_config("docs"), settings

    try:
        yield start
    finally:
        mcp_client.reset_manager_for_tests()
        for server, thread in running:
            server.should_exit = True
            thread.join(10)


def _provider_return(cfg) -> str:
    """``begin``, then the owner's browser at the provider: the address it is sent back to."""
    started = asyncio.run(mcp_oauth.begin(cfg))
    answer = httpx.get(started["url"], follow_redirects=False, timeout=10)
    assert answer.status_code in (302, 303, 307), answer.text
    assert answer.headers["location"].startswith(started["redirect_uri"])
    return answer.headers["location"]


def _complete(cfg, address: str) -> dict:
    return asyncio.run(mcp_oauth.complete(cfg, **mcp_oauth.parse_return(address)))[0]


def _file(cfg) -> dict:
    return json.loads(mcp_oauth._path(cfg.id).read_text(encoding="utf-8"))


def _sign_in_row(manager) -> dict:
    return next(row for row in manager.status_payload()["servers"] if row["id"] == "docs").get("sign_in") or {}


def test_an_unsigned_server_refuses_at_once_and_the_return_page_route_signs_it_in(signin, monkeypatch):
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from ouroboros.gateway import mcp as gateway_mcp

    provider, manager, cfg, settings = signin()
    began = time.monotonic()
    listed = manager.refresh_server("docs")
    assert listed["ok"] is False and listed["code"] == "MCP_AUTH_REQUIRED", listed
    assert time.monotonic() - began < 5  # a typed refusal, not a wait for a browser no one sees
    assert _sign_in_row(manager) == {"state": "sign_in_required", "reason": "not_signed_in",
                                     "since": _sign_in_row(manager)["since"], "issuer": ""}

    returned = _provider_return(cfg)
    monkeypatch.setattr(gateway_mcp, "load_settings", lambda: settings)
    monkeypatch.setattr(config, "load_settings", lambda **_options: settings)
    client = TestClient(Starlette(routes=gateway_mcp.mcp_routes()))
    body = {"action": "complete", **mcp_oauth.parse_return(returned)}  # what the builtin return page posts
    answer = client.post("/api/mcp/sign-in", json=body).json()
    assert answer["ok"] is True and answer["server"] == "docs" and answer["listing"]["tool_count"] == 1, answer
    assert client.post("/api/mcp/sign-in", json=body).json()["reason"] == "sign_in_superseded"  # no replay

    called = manager._call_tool_result("mcp_docs__echo", {"text": "hi"})
    assert called.status == "ok" and "echo:hi" in called.text
    row, stored = _sign_in_row(manager), _file(cfg)
    assert row["state"] == "signed_in" and row["issuer"] == stored["issuer"] and provider.counts["register"] == 1
    assert stored["tokens"]["access_token"] not in json.dumps(manager.status_payload())
    assert os.stat(mcp_oauth._path(cfg.id)).st_mode & 0o777 == 0o600 or os.name == "nt"


def test_refresh_needs_no_sign_in_happens_once_for_concurrent_callers_and_a_revoked_grant_refuses(signin):
    provider, manager, cfg, _settings = signin()
    _complete(cfg, _provider_return(cfg))
    assert manager.refresh_server("docs")["ok"] is True
    path = mcp_oauth._path(cfg.id)

    # The recorded expiry passed: two callers (threads, or processes on the same lock file) at once.
    doc = _file(cfg)
    doc["tokens"]["expires_at"] = time.time() - 1
    path.write_text(json.dumps(doc), encoding="utf-8")
    tokens = []
    callers = [threading.Thread(target=lambda: tokens.append(asyncio.run(mcp_oauth.current_token(cfg))))
               for _ in range(2)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(30)
    assert len(tokens) == 2 and len(set(tokens)) == 1
    assert provider.counts["refresh_ok"] == 1 and provider.counts["refresh_refused"] == 0  # rotation survived

    # The server forgot the access token (a 401 challenge): one refresh, one retry, the call succeeds.
    provider.access.clear()
    called = manager._call_tool_result("mcp_docs__echo", {"text": "again"})
    assert called.status == "ok" and "echo:again" in called.text, called.text
    assert provider.counts["refresh_ok"] == 2

    # Revoked at the provider: refused at once, the dead grant is not kept, the card says why.
    provider.access.clear()
    provider.refresh.clear()
    began = time.monotonic()
    refused = manager._call_tool_result("mcp_docs__echo", {"text": "gone"})
    assert refused.status == "unavailable" and refused.code == "MCP_AUTH_REQUIRED", refused.text
    assert refused.meta["mcp_call_not_sent"] is True and refused.meta["sign_in_reason"] == "refresh_rejected"
    assert time.monotonic() - began < 5
    assert "tokens" not in _file(cfg) and _sign_in_row(manager)["reason"] == "refresh_rejected"


def test_returns_that_do_not_match_the_pending_sign_in_are_refused(signin):
    provider, manager, cfg, _settings = signin()
    older = _provider_return(cfg)
    newer = _provider_return(cfg)  # a later begin replaces the earlier one, its client reused
    assert provider.counts["register"] == 1

    def refusal(address, **changes):
        fields = {**mcp_oauth.parse_return(address), **changes}
        with pytest.raises(mcp_oauth.MCPAuthRequired) as caught:
            asyncio.run(mcp_oauth.complete(cfg, **{key: value for key, value in fields.items() if value is not None}))
        return caught.value.reason

    assert refusal(older) == "sign_in_superseded"
    assert refusal(newer, iss="https://elsewhere.example/") == "issuer_mismatch"  # RFC 9207
    doc = _file(cfg)
    doc["pending"]["metadata"]["authorization_response_iss_parameter_supported"] = True
    mcp_oauth._path(cfg.id).write_text(json.dumps(doc), encoding="utf-8")
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(newer).query))
    with pytest.raises(mcp_oauth.MCPAuthRequired) as caught:  # promised an iss, sent none
        asyncio.run(mcp_oauth.complete(cfg, state=query["state"], code=query["code"]))
    assert caught.value.reason == "issuer_missing"
    assert "tokens" not in _file(cfg)  # refusals changed nothing
    assert _complete(cfg, newer)["ok"] is True and _sign_in_row(manager)["state"] == "signed_in"


def test_a_sign_in_nobody_could_read_is_not_taken_for_another_servers(signin, monkeypatch):
    """A settings save prunes the sign-ins of removed servers. One failed read of a kept server's file is no reason."""
    from pathlib import Path

    _provider, _manager, cfg, _settings = signin()
    _complete(cfg, _provider_return(cfg))
    path, real = mcp_oauth._path(cfg.id), Path.read_text
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("injected"))
                      if self == path else real(self, *a, **k))
        mcp_oauth.prune([cfg])
        assert path.exists()
        mcp_oauth.prune([])
    assert not path.exists(), "a removed server's goes unread: no address could make it somebody's"


def test_the_owners_own_app_signs_in_with_its_secret_and_sign_out_revokes(signin):
    from mcp.shared.auth import OAuthClientInformationFull

    provider, manager, cfg, _settings = signin()
    provider.clients["owner-app"] = OAuthClientInformationFull(  # registered by the owner at the provider
        client_id="owner-app", client_secret="owner-app-secret-0001", redirect_uris=[mcp_oauth.redirect_uri("")],
        token_endpoint_auth_method="client_secret_post", grant_types=["authorization_code", "refresh_token"],
        response_types=["code"], scope="mcp")
    started = asyncio.run(mcp_oauth.begin(cfg, client_id="owner-app", client_secret="owner-app-secret-0001"))
    answer = httpx.get(started["url"], follow_redirects=False, timeout=10)
    assert _complete(cfg, answer.headers["location"])["ok"] is True and provider.counts["register"] == 0
    stored = _file(cfg)
    assert stored["client"]["source"] == "owner" and "owner-app-secret-0001" in mcp_oauth.secret_values(cfg.id)

    out = asyncio.run(mcp_oauth.sign_out(cfg))
    assert out == {"ok": True, "server": "docs", "revoked": True} and provider.counts["revoke"] == 2
    assert stored["tokens"]["refresh_token"] not in provider.refresh
    assert stored["tokens"]["access_token"] not in provider.access
    assert "tokens" not in _file(cfg) and _file(cfg)["client"]["client_id"] == "owner-app"
    assert _sign_in_row(manager)["reason"] == "signed_out"


def test_the_minds_sign_in_hands_the_new_listing_to_the_server_process(signin, monkeypatch):
    import queue
    import types

    from ouroboros.tools.mcp_sign_in import _mcp_sign_in
    from supervisor.events_worker_reports import _handle_mcp_signed_in

    provider, manager, cfg, settings = signin()
    monkeypatch.setattr(config, "load_settings", lambda **_options: settings)
    events = queue.Queue()
    ctx = types.SimpleNamespace(event_queue=events)
    began = json.loads(_mcp_sign_in(ctx, action="begin", server="docs"))
    assert began["server"] == "docs" and began["url"].startswith(provider.base) and "note" in began
    location = httpx.get(began["url"], follow_redirects=False, timeout=10).headers["location"]
    done = json.loads(_mcp_sign_in(ctx, action="complete", returned_url=location))
    assert done["ok"] is True and done["catalog_refresh"] == "queued_for_host"
    handed = events.get_nowait()
    assert handed == {"type": "mcp_signed_in", "server_id": "docs", "expected_identity": mcp_catalog.identity(cfg),
                      "expected_consent": mcp_oauth.listing_consent(cfg)}
    assert handed["expected_consent"] not in json.dumps(done)

    _handle_mcp_signed_in(handed, None)  # the server process lists that server on its own thread
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and not any(
            row["id"] == "docs" and row.get("tool_count") for row in manager.status_payload()["servers"]):
        time.sleep(0.05)
    assert next(row for row in manager.status_payload()["servers"] if row["id"] == "docs")["tool_count"] == 1
    refused = _mcp_sign_in(ctx, action="complete", returned_url="https://elsewhere.example/?state=x")
    assert "TOOL_ARG_ERROR" in refused  # no code: not a provider's return
    out = json.loads(_mcp_sign_in(ctx, action="sign_out", server="docs"))
    assert out["ok"] is True and _sign_in_row(manager)["reason"] == "signed_out"


def test_a_bare_401_without_a_bearer_challenge_stays_an_ordinary_error(tmp_path, monkeypatch):
    from tests._mcp_loopback import start_asgi

    async def bare_401(scope, receive, send):
        if scope["type"] == "http":
            await send({"type": "http.response.start", "status": 401, "headers": []})
            await send({"type": "http.response.body", "body": b"no"})

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    running = []
    mcp_client.reset_manager_for_tests()
    try:
        port = start_asgi(bare_401, running)
        manager = mcp_client.get_manager()
        manager.reconfigure({"MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": 10, "MCP_SERVERS": [
            {"id": "plain", "enabled": True, "url": f"http://127.0.0.1:{port}/mcp"}]})
        outcome = manager.refresh_server("plain")
        assert outcome["ok"] is False and outcome.get("code") != "MCP_AUTH_REQUIRED"
        assert not mcp_oauth._path("plain").exists()
        [row] = manager.status_payload()["servers"]
        assert row["id"] == "plain" and row["sign_in_supported"] is True and "sign_in" not in row
    finally:
        mcp_client.reset_manager_for_tests()
        for server, thread in running:
            server.should_exit = True
            thread.join(10)


# -- review findings (MCP_RV1), each against its producer ------------------------------------------------------


def _state_of(started) -> str:
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(started["url"]).query))["state"]


def test_an_issuer_published_without_a_trailing_slash_is_compared_as_published(monkeypatch, tmp_path):
    cfg, _metadata, _seen = in_memory_provider(monkeypatch, tmp_path)  # "https://auth.example", as the RFC 9207 iss sends it
    started = asyncio.run(mcp_oauth.begin(cfg))
    assert asyncio.run(mcp_oauth.complete(cfg, state=_state_of(started), code="c", iss="https://auth.example"))[0]["ok"]
    assert _file(cfg)["issuer"] == "https://auth.example"


def test_without_resource_metadata_the_issuer_must_be_the_servers_origin(monkeypatch, tmp_path):
    cfg, metadata, _seen = in_memory_provider(monkeypatch, tmp_path, issuer="https://mcp.example", prm=404)
    assert asyncio.run(mcp_oauth.begin(cfg))["url"].startswith("https://mcp.example/authorize")  # legacy, honest
    metadata["issuer"] = "https://elsewhere.example"
    with pytest.raises(mcp_oauth.MCPAuthRequired) as caught:
        asyncio.run(mcp_oauth.begin(cfg))
    assert caught.value.reason == "issuer_mismatch"


def test_a_busy_resource_server_stops_discovery_instead_of_trying_another_issuer(monkeypatch, tmp_path):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, prm=503)
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(mcp_oauth.begin(cfg))
    assert not any("oauth-authorization-server" in url for url in seen.requests)


def test_a_draft_test_of_another_address_never_replaces_the_saved_sign_in(signin):
    _provider, manager, cfg, settings = signin()
    _complete(cfg, _provider_return(cfg))
    before = _file(cfg)
    draft = {**settings["MCP_SERVERS"][0], "url": cfg.url + "?edited-draft=1"}
    assert manager.test_server(draft)["ok"] is False  # the draft asked for sign-in ...
    assert _file(cfg) == before  # ... and the saved server keeps its grant
    assert manager.test_server(settings["MCP_SERVERS"][0])["ok"] is True  # the saved address still uses it


def test_an_sse_post_refused_for_sign_in_ends_the_session_at_once(loopback, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mcp_client.MCPManager, "refresh_all_background", lambda *args, **kwargs: None)

    class RefusePosts:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            if scope["type"] == "http" and scope["method"] == "POST":
                await send({"type": "http.response.start", "status": 401, "headers": [(b"www-authenticate", b"Bearer")]})
                await send({"type": "http.response.body", "body": b"no grant"})
                return
            await self.app(scope, receive, send)

    _app, url = loopback("sse", {}, wrap=RefusePosts)
    manager = mcp_client.get_manager()
    manager.reconfigure({"MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": 10, "MCP_SERVERS": [
        {"id": "sseprobe", "enabled": True, "transport": "sse", "url": url}]})
    began = time.monotonic()
    result = manager.refresh_server("sseprobe")
    assert result.get("code") == "MCP_AUTH_REQUIRED", result
    assert time.monotonic() - began < 5  # not the 10 s tool timeout


def test_insufficient_scope_keeps_the_grant_and_shows_the_step_up(monkeypatch, tmp_path):
    cfg, _metadata, _seen = in_memory_provider(monkeypatch, tmp_path)
    times = iter(["2026-11-22T10:00:00+00:00", "2026-11-22T11:00:00+00:00"])
    monkeypatch.setattr(mcp_oauth, "utc_now_iso", lambda: next(times))
    grant = {"tokens": {"access_token": "synthetic-access", "scope": "files:read"}}
    mcp_oauth._save(cfg, grant)

    def write_refused():
        return bearer_call(cfg, lambda request: httpx.Response(403, headers={
            "WWW-Authenticate": 'Bearer error="insufficient_scope", scope="files:write"'}))
    assert write_refused().reason == "insufficient_scope"
    row = mcp_oauth.status(cfg)
    assert (row["state"], row["reason"], row["required_scope"]) == ("signed_in", "insufficient_scope", "files:read files:write")
    assert row["required_scope_since"] == "2026-11-22T10:00:00+00:00"  # the gap is dated when it opens
    write_refused()
    assert mcp_oauth.status(cfg)["required_scope_since"] == "2026-11-22T10:00:00+00:00"  # a repeat keeps its start
    mcp_oauth._save(cfg, {**grant, "required_scope": "files:read files:write"})  # a file written before kept none
    write_refused()
    assert mcp_oauth.status(cfg)["required_scope_since"] is None  # its start stays unknown


def test_a_403_after_a_refreshed_retry_is_still_the_typed_step_up(monkeypatch, tmp_path):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path)
    seen.granted = None  # the refresh answer names no scope
    mcp_oauth._save(cfg, {"tokens": {"access_token": "old-access", "refresh_token": "synthetic-refresh"},
                          "metadata": {"token_endpoint": "https://auth.example/token"}, "client": {"client_id": "c"}})
    answers = [httpx.Response(401, headers={"WWW-Authenticate": "Bearer"}),
               httpx.Response(403, headers={"WWW-Authenticate": 'Bearer error="insufficient_scope", scope="write"'})]
    assert bearer_call(cfg, lambda request: answers.pop(0)).reason == "insufficient_scope"
    assert mcp_oauth._load(cfg)["required_scope"] == "write"


def test_two_requests_of_one_event_loop_share_one_refresh_without_blocking_it(monkeypatch, tmp_path):
    cfg, _metadata, _seen = in_memory_provider(monkeypatch, tmp_path)
    mcp_oauth._save(cfg, {"tokens": {"access_token": "old-access", "expires_at": 1, "refresh_token": "synthetic-refresh"},
                          "metadata": {"token_endpoint": "https://auth.example/token"}, "client": {"client_id": "c"}})
    monkeypatch.setattr(oauth_engine, "MCP_OAUTH_LOCK_WAIT_SEC", 0.25)  # only the failure wait is shortened
    refreshes = []

    async def answer(request):
        refreshes.append(request.url.path)
        await asyncio.sleep(0.05)
        return httpx.Response(200, json={"access_token": "new-access", "expires_in": 3600})

    monkeypatch.setattr(oauth_engine, "http_client", lambda **_options: httpx.AsyncClient(transport=httpx.MockTransport(answer)))

    async def both():
        return await asyncio.gather(mcp_oauth.current_token(cfg), mcp_oauth.current_token(cfg), return_exceptions=True)

    assert asyncio.run(both()) == ["new-access", "new-access"] and refreshes == ["/token"]


def test_a_scope_the_token_endpoint_does_not_repeat_survives_a_step_up(monkeypatch, tmp_path):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, prm_scopes=["files:read"])
    seen.granted = None  # token answers omit scope (RFC 6749 §5.1: unchanged)
    started = asyncio.run(mcp_oauth.begin(cfg))
    asyncio.run(mcp_oauth.complete(cfg, state=_state_of(started), code="c", iss="https://auth.example"))
    assert _file(cfg)["tokens"]["scope"] == "files:read"
    bearer_call(cfg, lambda request: httpx.Response(403, headers={
        "WWW-Authenticate": 'Bearer error="insufficient_scope", scope="files:write"'}))
    again = asyncio.run(mcp_oauth.begin(cfg))
    asked = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(again["url"]).query))["scope"]
    assert set(asked.split()) == {"files:read", "files:write"}
    assert asyncio.run(mcp_oauth.complete(cfg, state=_state_of(again), code="c2", iss="https://auth.example"))[0]["ok"]
    assert not {"required_scope", "required_scope_since", "challenge", "pending"} & _file(cfg).keys()
    row = mcp_oauth.status(cfg)
    assert (row["state"], row.get("reason")) == ("signed_in", None)


def test_a_malformed_refresh_keeps_the_grant_and_a_refused_one_asks_for_sign_in(monkeypatch, tmp_path):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path)
    grant = {"tokens": {"access_token": "old-access", "expires_at": 1, "refresh_token": "synthetic-refresh"},
             "metadata": {"token_endpoint": "https://auth.example/token"}, "client": {"client_id": "c"}}
    for error, kept in (("invalid_request", True), ("invalid_grant", False)):
        mcp_oauth._save(cfg, grant)
        seen.refresh = (400, {"error": error})
        with pytest.raises(httpx.HTTPStatusError if kept else mcp_oauth.MCPAuthRequired):
            asyncio.run(mcp_oauth.current_token(cfg))
        assert ("tokens" in _file(cfg)) is kept, error


def test_parallel_streams_of_a_real_session_survive_one_rejected_access_token(signin, monkeypatch):
    provider, manager, cfg, _settings = signin()
    _complete(cfg, _provider_return(cfg))
    old_access = _file(cfg)["tokens"]["access_token"]
    load, refresh = provider.load_access_token, provider.exchange_refresh_token
    old_seen, both_rejected = 0, None

    async def reject_after_initialize(token):  # the GET stream and the POST are both refused together
        nonlocal old_seen, both_rejected
        if token == old_access:
            old_seen += 1
            if old_seen > 1:
                if both_rejected is None:
                    both_rejected = asyncio.Event()
                else:
                    both_rejected.set()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(both_rejected.wait(), 2)
                return None
        return await load(token)

    async def slow_refresh(client, refresh_token, scopes):
        await asyncio.sleep(0.1)
        return await refresh(client, refresh_token, scopes)

    monkeypatch.setattr(provider, "load_access_token", reject_after_initialize)
    monkeypatch.setattr(provider, "exchange_refresh_token", slow_refresh)
    monkeypatch.setattr(oauth_engine, "MCP_OAUTH_LOCK_WAIT_SEC", 0.25)
    assert manager.refresh_server("docs")["ok"] is True


def test_the_sign_in_tool_honours_the_tasks_network_contract(tmp_path):
    from ouroboros.tools import registry_guards
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    repo, drive = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    drive.mkdir()
    ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id="oauth-gate",
                      task_metadata={"task_contract": {"allowed_resources": {"network": False}}})
    registry = ToolRegistry(repo_dir=repo, drive_root=drive)
    registry.set_context(ctx)
    args = {"action": "begin", "server": "docs"}
    assert registry.get_schema_by_name("remote_mcp_sign_in") is None
    assert getattr(registry_guards._capability_resource_guard_result(ctx, "remote_mcp_sign_in", args), "code",
                   None) == "RESOURCE_CONSTRAINT_BLOCKED"
    ctx.task_metadata["task_contract"]["allowed_resources"]["network"] = True
    assert registry.get_schema_by_name("remote_mcp_sign_in") is not None
    assert registry_guards._capability_resource_guard_result(ctx, "remote_mcp_sign_in", args) is None


# -- review findings (MCP_RV2) ------------------------------------------------------------------------------


def test_a_revoked_registration_is_not_reused_from_an_unfinished_sign_in(signin, monkeypatch):
    provider, _manager, cfg, _settings = signin()
    _complete(cfg, _provider_return(cfg))
    original = _file(cfg)
    asyncio.run(mcp_oauth.begin(cfg))  # a step-up begun and left pending, with the same registration
    provider.clients.clear()  # the provider revokes the registration

    async def invalid_client(http, endpoint, client, data):
        return httpx.Response(401, json={"error": "invalid_client"}, request=httpx.Request("POST", endpoint))

    with monkeypatch.context() as stub:
        stub.setattr(oauth_engine, "token_request", invalid_client)
        with pytest.raises(mcp_oauth.MCPAuthRequired):
            asyncio.run(mcp_oauth.current_token(cfg, rejected=original["tokens"]["access_token"]))
    assert not _file(cfg).get("client") and not _file(cfg).get("pending") and not _file(cfg).get("tokens")
    restarted = asyncio.run(mcp_oauth.begin(cfg))
    client_id = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(restarted["url"]).query))["client_id"]
    assert client_id in provider.clients and provider.counts["register"] == 2  # registered again
    answer = httpx.get(restarted["url"], follow_redirects=False, timeout=10)
    assert _complete(cfg, answer.headers["location"])["ok"] is True


def test_invalid_client_keeps_a_pending_sign_in_of_another_registration(monkeypatch, tmp_path):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path)
    pending = {"nonce": "n", "client": {"client_id": "replacement-client", "issuer": "https://auth.example"}}
    mcp_oauth._save(cfg, {"tokens": {"access_token": "a", "refresh_token": "r", "expires_at": 1}, "pending": pending,
                          "metadata": {"token_endpoint": "https://auth.example/token"},
                          "client": {"client_id": "old-client", "issuer": "https://auth.example"}})
    seen.refresh = (401, {"error": "invalid_client"})
    with pytest.raises(mcp_oauth.MCPAuthRequired):
        asyncio.run(mcp_oauth.current_token(cfg))
    assert _file(cfg)["pending"] == pending and not _file(cfg).get("client")


@pytest.mark.parametrize(("status", "error"), [(400, None), (401, None), (401, "invalid_client")])
def test_refresh_refusals_without_a_body_ask_for_sign_in(monkeypatch, tmp_path, status, error):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path)
    mcp_oauth._save(cfg, {"tokens": {"access_token": "a", "refresh_token": "r", "expires_at": 1},
                          "metadata": {"token_endpoint": "https://auth.example/token"}, "client": {"client_id": "c"}})
    seen.refresh = (status, {"error": error} if error else None)
    with pytest.raises(mcp_oauth.MCPAuthRequired) as caught:
        asyncio.run(mcp_oauth.current_token(cfg))
    assert caught.value.reason == "refresh_rejected" and not _file(cfg).get("tokens")
    assert bool(_file(cfg).get("client")) is (error != "invalid_client")


def test_saving_a_new_address_while_an_old_refresh_finishes_allows_the_new_sign_in(signin, monkeypatch):
    _provider, manager, cfg, settings = signin()
    _complete(cfg, _provider_return(cfg))
    old_access = _file(cfg)["tokens"]["access_token"]
    newer = {**settings, "MCP_SERVERS": [{**settings["MCP_SERVERS"][0], "url": cfg.url + "?saved-new-address=1"}]}
    config.SETTINGS_PATH.write_text(json.dumps(newer), encoding="utf-8")
    real_token_request = oauth_engine.token_request

    async def interleave():
        entered, release = asyncio.Event(), asyncio.Event()

        async def delayed(http, endpoint, client, data):
            entered.set()
            await release.wait()
            return await real_token_request(http, endpoint, client, data)

        with monkeypatch.context() as stub:
            stub.setattr(oauth_engine, "token_request", delayed)
            refresh = asyncio.create_task(mcp_oauth.current_token(cfg, rejected=old_access))
            await entered.wait()
            manager.configuration_changed(newer, reason="settings")  # never wait for the in-flight refresh
            release.set()
            await refresh  # the old refresh may finish on its own file, before the replacement's sign-in

    asyncio.run(interleave())
    new_cfg = manager.server_config("docs")
    assert _file(new_cfg)["url"] == cfg.url and mcp_oauth.status(new_cfg) is None  # prune deferred while A held the lock
    listed = manager.refresh_server("docs")  # B must record its own first challenge before explicit begin
    assert (listed["code"], listed["reason"]) == ("MCP_AUTH_REQUIRED", "not_signed_in")
    fresh = _file(new_cfg)
    assert fresh["url"] == new_cfg.url and not fresh.get("tokens")
    assert _sign_in_row(manager)["reason"] == "not_signed_in"
    with pytest.raises(mcp_oauth.StaleRequest):
        asyncio.run(mcp_oauth.StoredBearer(cfg)._record_challenge({}, {"bearer": True}))
    assert _file(new_cfg) == fresh  # a late unsigned A cannot replace the current B
    assert _complete(new_cfg, _provider_return(new_cfg))["ok"] is True


@pytest.mark.parametrize("selection", ["not_saved", "ambiguous", "draft"])
def test_only_a_unique_saved_replacement_may_record_its_first_challenge(monkeypatch, tmp_path, selection):
    cfg, _metadata, _seen = in_memory_provider(monkeypatch, tmp_path)
    path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    old = {"id": cfg.id, "enabled": True, "url": cfg.url}
    new = {**old, "url": "https://replacement.example.test/mcp"}
    saved = {"not_saved": [old], "ambiguous": [old, new], "draft": [new]}[selection]
    path.write_text(json.dumps({"MCP_ENABLED": True, "MCP_SERVERS": saved}), encoding="utf-8")
    mcp_oauth._save(cfg, {"tokens": {"access_token": "old-synthetic-token"}})
    before = _file(cfg)
    challenger = mcp_oauth.StoredBearer(mcp_client.normalize_server_config(new))
    with (mcp_oauth.testing(saved=False) if selection == "draft" else contextlib.nullcontext()):
        with pytest.raises(mcp_oauth.MCPAuthRequired if selection == "draft" else mcp_oauth.StaleRequest):
            asyncio.run(challenger._record_challenge({}, {"bearer": True}))
    assert _file(cfg) == before


def test_a_contended_lock_does_not_keep_its_finished_event_loop(monkeypatch, tmp_path):
    import gc
    import weakref

    cfg, _metadata, _seen = in_memory_provider(monkeypatch, tmp_path)

    async def contend():
        loop_ref, ready = weakref.ref(asyncio.get_running_loop()), asyncio.Event()

        async def holder():
            async with mcp_oauth._locked(cfg):
                ready.set()
                await asyncio.sleep(0.02)

        async def waiter():
            await ready.wait()
            async with mcp_oauth._locked(cfg):
                pass

        await asyncio.gather(holder(), waiter())
        return loop_ref

    loop_ref = asyncio.run(contend())
    gc.collect()
    assert loop_ref() is None


# -- review findings (MCP_RV3) ------------------------------------------------------------------------------


@pytest.mark.parametrize("replacement", ["issuer", "secret"])
def test_invalid_client_of_the_old_grant_keeps_a_pending_sign_in_with_new_credentials(monkeypatch, tmp_path,
                                                                                         replacement):
    issuer = "https://auth.example"
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, issuer=issuer)
    first = asyncio.run(mcp_oauth.begin(cfg, client_id="owner-app", client_secret="old-secret"))
    assert asyncio.run(mcp_oauth.complete(cfg, state=_state_of(first), code="first", iss=issuer))[0]["ok"]
    old_access = _file(cfg)["tokens"]["access_token"]
    new_issuer = "https://replacement.example" if replacement == "issuer" else issuer
    new_secret = "new-secret" if replacement == "secret" else "old-secret"
    seen.move(new_issuer)  # the same MCP address, newly published metadata
    started = asyncio.run(mcp_oauth.begin(cfg, client_id="owner-app", client_secret=new_secret))

    async def refused_old_client(http, endpoint, client, data):
        assert client["client_secret"] == "old-secret"
        return httpx.Response(401, json={"error": "invalid_client"}, request=httpx.Request("POST", endpoint))

    with monkeypatch.context() as stub:
        stub.setattr(oauth_engine, "token_request", refused_old_client)
        with pytest.raises(mcp_oauth.MCPAuthRequired):
            asyncio.run(mcp_oauth.current_token(cfg, rejected=old_access))
    assert asyncio.run(mcp_oauth.complete(cfg, state=_state_of(started), code="new", iss=new_issuer))[0]["ok"]


def test_a_new_pending_sign_in_survives_an_old_refresh_that_finishes_after_it(signin, monkeypatch):
    from ouroboros import store

    _provider, manager, cfg, settings = signin()
    _complete(cfg, _provider_return(cfg))
    old_access = _file(cfg)["tokens"]["access_token"]
    newer = {**settings, "MCP_SERVERS": [{**settings["MCP_SERVERS"][0], "url": cfg.url + "?saved=2"}]}
    config.SETTINGS_PATH.write_text(json.dumps(newer), encoding="utf-8")
    real_token_request, real_save, real_name_lock = oauth_engine.token_request, oauth_engine.save, store.name_lock
    entered, release, failures = threading.Event(), threading.Event(), []
    main_thread = threading.current_thread()

    # The old refresh resumes when the new begin either writes its pending (the broken order) or finds the
    # lock busy (the fixed one); no scheduling sleep decides the order.
    def saved(grant, doc):
        real_save(grant, doc)
        if grant.binding.get("url") == newer["MCP_SERVERS"][0]["url"]:
            release.set()

    @contextlib.contextmanager
    def observed_lock(root, filename, **kwargs):
        try:
            with real_name_lock(root, filename, **kwargs):
                yield
        except store.StoreBusy:
            if threading.current_thread() is main_thread and filename == f"mcp/oauth/server-{cfg.id}.lock":
                release.set()
            raise

    async def delayed(http, endpoint, client, data):
        if data["grant_type"] == "refresh_token":
            entered.set()
            assert await asyncio.to_thread(release.wait, 20)
        return await real_token_request(http, endpoint, client, data)

    def old_refresh():
        try:
            asyncio.run(mcp_oauth.current_token(cfg, rejected=old_access))
        except BaseException as exc:  # noqa: BLE001 -- reported below
            failures.append(exc)

    monkeypatch.setattr(oauth_engine, "token_request", delayed)
    monkeypatch.setattr(oauth_engine, "save", saved)
    monkeypatch.setattr(store, "name_lock", observed_lock)
    thread = threading.Thread(target=old_refresh, name="mcp-oauth-old-refresh")
    thread.start()
    try:
        assert entered.wait(10)
        manager.configuration_changed(newer, reason="settings")  # Save prunes the old address's file
        new_cfg = manager.server_config("docs")
        returned = _provider_return(new_cfg)
    finally:
        release.set()
        thread.join(20)
    assert not thread.is_alive() and not failures
    assert _complete(new_cfg, returned)["ok"] is True


def test_a_repeated_sign_in_refusal_keeps_the_open_states_start_and_a_later_one_starts_anew(monkeypatch, tmp_path):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path)
    times = iter(["2026-11-19T09:50:00+00:00", "2026-11-20T08:00:00+00:00"])
    monkeypatch.setattr(oauth_engine, "utc_now_iso", lambda: next(times))
    challenge = lambda request: httpx.Response(401, headers={"WWW-Authenticate": "Bearer"})  # noqa: E731
    bearer_call(cfg, challenge)
    assert _file(cfg)["sign_in"] == {"state": "sign_in_required", "reason": "not_signed_in",
                                     "since": "2026-11-19T09:50:00+00:00"}
    bearer_call(cfg, challenge)  # still not signed in: the open state's start survives the repeat
    assert _file(cfg)["sign_in"]["since"] == "2026-11-19T09:50:00+00:00"
    mcp_oauth._save(cfg, {**_file(cfg), "tokens": {"access_token": "a", "refresh_token": "r", "expires_at": 1},
                          "metadata": {"token_endpoint": "https://auth.example/token"}, "client": {"client_id": "c"},
                          "sign_in": {"state": "signed_in", "since": "2026-11-19T21:47:00+00:00"}})
    seen.refresh = (400, {"error": "invalid_grant"})
    with pytest.raises(mcp_oauth.MCPAuthRequired):
        asyncio.run(mcp_oauth.current_token(cfg))
    assert _file(cfg)["sign_in"] == {"state": "sign_in_required", "reason": "refresh_rejected",
                                     "since": "2026-11-20T08:00:00+00:00"}  # after the 21:47 sign-in: its own start


@pytest.mark.parametrize(("code", "cleared"), [("MCP_AUTH_REQUIRED", True), ("MCP_TIMEOUT", False)])
def test_a_completed_sign_in_clears_a_sign_in_refusal_but_not_a_transport_failure(monkeypatch, tmp_path, code, cleared):
    from ouroboros import mcp_catalog

    cfg, _metadata, _seen = in_memory_provider(monkeypatch, tmp_path)
    mcp_catalog.publish(cfg, mcp_catalog.attempt_envelope(cfg, None, at="2026-11-22T10:00:00+00:00", items=[],
                                                          complete=True))
    assert mcp_catalog.record_call(cfg, ok=False, code=code, method="echo", at="2026-11-22T10:00:01+00:00")
    started = asyncio.run(mcp_oauth.begin(cfg))
    assert asyncio.run(mcp_oauth.complete(cfg, state=_state_of(started), code="c", iss="https://auth.example"))[0]["ok"]
    assert (mcp_catalog.latest_call(cfg) is None) is cleared, mcp_catalog.latest_call(cfg)


def test_a_completed_sign_in_answers_and_lists_even_when_its_call_record_cannot_be_removed(signin, monkeypatch):
    from pathlib import Path

    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from ouroboros import mcp_catalog
    from ouroboros.gateway import mcp as gateway_mcp

    _, manager, cfg, settings = signin()
    assert _complete(cfg, _provider_return(cfg))["ok"] and manager.refresh_server(cfg.id)["ok"]
    assert asyncio.run(mcp_oauth.sign_out(cfg))["ok"]
    assert manager._call_tool_result("mcp_docs__echo", {"text": "signed out"}).code == "MCP_AUTH_REQUIRED"
    assert mcp_catalog.latest_call(cfg)["code"] == "MCP_AUTH_REQUIRED"
    monkeypatch.setattr(gateway_mcp, "load_settings", lambda: settings)
    monkeypatch.setattr(config, "load_settings", lambda **_options: settings)
    client = TestClient(Starlette(routes=gateway_mcp.mcp_routes()))
    payload = {"action": "complete", **mcp_oauth.parse_return(_provider_return(cfg))}
    held, unlink = mcp_catalog.calls_path(cfg.id), Path.unlink

    def sharing_violation(path, *args, **kwargs):
        if path == held:  # Windows: another process holds the file open
            raise PermissionError("the call record is open in another process")
        return unlink(path, *args, **kwargs)
    with monkeypatch.context() as locked:
        locked.setattr(Path, "unlink", sharing_violation)
        answer = client.post("/api/mcp/sign-in", json=payload)
    assert answer.status_code == 200 and answer.json()["ok"] and answer.json()["listing"]["ok"], answer.text
    assert mcp_oauth.status(cfg)["state"] == "signed_in"
    assert client.post("/api/mcp/sign-in", json=payload).json()["reason"] == "sign_in_superseded"  # consumed once
    assert mcp_catalog.latest_call(cfg)["code"] == "MCP_AUTH_REQUIRED"  # kept, not reported removed
    assert manager._call_tool_result("mcp_docs__echo", {"text": "signed in"}).status == "ok"
    assert mcp_catalog.latest_call(cfg)["ok"] is True  # the next call replaces it


def test_an_open_sign_in_requirement_written_before_starts_were_kept_reads_as_unknown_and_a_new_one_is_dated(
        monkeypatch, tmp_path):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path)
    times = iter(["2026-11-20T08:00:00+00:00", "2026-11-20T09:00:00+00:00"])
    monkeypatch.setattr(oauth_engine, "utc_now_iso", lambda: next(times))
    old = {"v": 1, "url": cfg.url, "client": {"client_id": "c", "issuer": "https://auth.example"},
           "pending": {"nonce": "n", "started": "2026-11-19T21:00:00+00:00"},  # what the v1 writer left
           "sign_in": {"state": "sign_in_required", "reason": "token_rejected", "since": "2026-11-19T21:07:00+00:00"}}
    mcp_oauth._path(cfg.id).parent.mkdir(parents=True, exist_ok=True)
    mcp_oauth._path(cfg.id).write_text(json.dumps(old), encoding="utf-8")
    assert mcp_oauth.status(cfg)["since"] is None  # 21:07 was only its latest refusal; the start is unknown
    assert _file(cfg) == old  # reading upgrades in memory only; the v1 file is untouched
    bearer_call(cfg, lambda request: httpx.Response(401, headers={"WWW-Authenticate": "Bearer"}))
    upgraded = _file(cfg)
    assert upgraded["v"] == 2 and upgraded["sign_in"]["since"] is None  # a repeat keeps the unknown start
    assert upgraded["client"] == old["client"] and upgraded["pending"] == old["pending"]
    mcp_oauth._save(cfg, {**upgraded, "tokens": {"access_token": "a", "refresh_token": "r", "expires_at": 1},
                          "metadata": {"token_endpoint": "https://auth.example/token"},
                          "sign_in": {"state": "signed_in", "since": "2026-11-20T07:00:00+00:00"}})
    seen.refresh = (400, {"error": "invalid_grant"})
    with pytest.raises(mcp_oauth.MCPAuthRequired):
        asyncio.run(mcp_oauth.current_token(cfg))
    assert mcp_oauth.status(cfg)["since"] == "2026-11-20T08:00:00+00:00"  # a fresh requirement is dated


def test_sign_out_keeps_an_open_requirements_start_and_dates_one_after_a_sign_in(monkeypatch, tmp_path):
    cfg, _metadata, _seen = in_memory_provider(monkeypatch, tmp_path)
    times = iter(["2026-11-19T09:50:00+00:00", "2026-11-20T10:00:00+00:00"])
    monkeypatch.setattr(oauth_engine, "utc_now_iso", lambda: next(times))
    bearer_call(cfg, lambda request: httpx.Response(401, headers={"WWW-Authenticate": "Bearer"}))
    assert asyncio.run(mcp_oauth.sign_out(cfg))["ok"]  # cancelling an unfinished sign-in: still the same state
    assert _file(cfg)["sign_in"] == {"state": "sign_in_required", "reason": "signed_out",
                                     "since": "2026-11-19T09:50:00+00:00"}
    mcp_oauth._save(cfg, {**_file(cfg), "tokens": {"access_token": "a"}, "pending": {"nonce": "n"},
                          "sign_in": {"state": "signed_in", "since": "2026-11-20T09:00:00+00:00"}})
    assert asyncio.run(mcp_oauth.sign_out(cfg))["ok"]  # a real sign-out of a signed-in grant
    record = _file(cfg)
    assert record["sign_in"] == {"state": "sign_in_required", "reason": "signed_out",
                                 "since": "2026-11-20T10:00:00+00:00"}
    assert "tokens" not in record and "pending" not in record
