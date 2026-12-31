"""Real loopback MCP servers over HTTP and SSE, shared by the tests that need a real answer.

``loopback(transport, required, wrap=None)`` serves one synthetic FastMCP app (one ``echo`` tool) behind a guard
that records and checks request headers, on a free loopback port (``start_asgi``), and resets the process
manager around the test. ``refuses`` is a ``wrap`` that answers one method's POSTs with an HTTP status.
``_Provider`` is an in-memory authorization server for the SDK's auth routes;
``in_memory_provider`` is one without any server, behind ``oauth_engine.http_client``; ``bearer_call`` sends one
request through the transport's ``StoredBearer`` to a synthetic answer.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import socket
import threading
import time
import types
import urllib.parse

import httpx
import pytest

from ouroboros import config, mcp_client, mcp_oauth, oauth_engine


class _Synthetic:
    """One FastMCP app behind a guard that records and checks request headers."""

    def __init__(self, transport, required):
        from mcp.server.fastmcp import FastMCP

        server = FastMCP("synthetic", host="127.0.0.1", log_level="WARNING")

        @server.tool()
        def echo(text: str) -> str:
            return f"echo:{text}"

        self.app = server.streamable_http_app() if transport == "http" else server.sse_app()
        self.required, self.seen = required, []

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {key.decode().lower(): value.decode() for key, value in scope["headers"]}
            self.seen.append(headers)
            if any(headers.get(name.lower()) != value for name, value in self.required.items()):
                await send({"type": "http.response.start", "status": 401, "headers": []})
                await send({"type": "http.response.body", "body": b"missing synthetic header"})
                return
        await self.app(scope, receive, send)


class _Provider:
    """The SDK provider interface, in memory, auto-approving (no login page)."""

    def __init__(self, base: str) -> None:
        self.base, self.clients, self.codes, self.access, self.refresh = base, {}, {}, {}, {}
        self.counts = {"register": 0, "refresh_ok": 0, "refresh_refused": 0, "revoke": 0}

    async def get_client(self, client_id):
        return self.clients.get(client_id)

    async def register_client(self, client_info):
        self.counts["register"] += 1
        self.clients[client_info.client_id] = client_info

    async def authorize(self, client, params):
        from mcp.server.auth.provider import AuthorizationCode, construct_redirect_uri

        code = secrets.token_urlsafe(16)
        self.codes[code] = AuthorizationCode(
            code=code, scopes=params.scopes or ["mcp"], expires_at=time.time() + 300, client_id=client.client_id,
            code_challenge=params.code_challenge, redirect_uri=params.redirect_uri,
            redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly, resource=params.resource)
        return construct_redirect_uri(str(params.redirect_uri), code=code, state=params.state, iss=self.base + "/")

    async def load_authorization_code(self, client, code):
        return self.codes.get(code)

    def _issue(self, client_id, scopes):
        from mcp.server.auth.provider import AccessToken, RefreshToken
        from mcp.shared.auth import OAuthToken

        access, refresh = secrets.token_urlsafe(16), secrets.token_urlsafe(16)
        self.access[access] = AccessToken(token=access, client_id=client_id, scopes=scopes,
                                          expires_at=int(time.time()) + 3600)
        self.refresh[refresh] = RefreshToken(token=refresh, client_id=client_id, scopes=scopes)
        return OAuthToken(access_token=access, token_type="Bearer", expires_in=3600, refresh_token=refresh,
                          scope=" ".join(scopes))

    async def exchange_authorization_code(self, client, code):
        self.codes.pop(code.code, None)
        return self._issue(client.client_id, code.scopes)

    async def load_refresh_token(self, client, refresh_token):
        found = self.refresh.get(refresh_token)
        if found is None:
            self.counts["refresh_refused"] += 1
        return found

    async def exchange_refresh_token(self, client, refresh_token, scopes):
        from mcp.server.auth.provider import TokenError

        if self.refresh.pop(refresh_token.token, None) is None:  # rotation: each refresh token works once
            self.counts["refresh_refused"] += 1
            raise TokenError("invalid_grant", "refresh token already used")
        self.counts["refresh_ok"] += 1
        return self._issue(client.client_id, scopes or refresh_token.scopes)

    async def load_access_token(self, token):
        return self.access.get(token)

    async def revoke_token(self, token):
        self.counts["revoke"] += 1
        self.access.pop(token.token, None)
        self.refresh.pop(token.token, None)


def in_memory_provider(monkeypatch, tmp_path, *, url="https://mcp.example/mcp", issuer="https://auth.example", prm=200,
                       prm_resource=None, prm_scopes=None, registration=201, cimd=True, methods=("none",)):
    """One remote MCP server (``url``) and its authorization server in memory, behind ``oauth_engine.http_client``;
    returns ``(cfg, metadata, seen)``, the metadata as served (a test may edit it).

    Resource metadata answers ``prm``: 200 names ``prm_resource`` (default: the server's address), ``seen.issuer`` and
    ``prm_scopes``; another status comes bare (404: no metadata, so pass the server's origin as ``issuer``).
    ``registration`` (``seen.registration``): None for no endpoint, a status, ``(status, error body)``,
    ``"unreachable"`` or ``"garbage"``. The token endpoint issues ``access-<n>`` with ``seen.granted`` as its scope
    (None omits it); a refresh gets ``seen.refresh`` instead when that is set, a ``(status, body or None)`` refusal.
    ``seen.requests`` lists every address asked; ``seen.move(issuer)`` makes the resource name another authorization
    server, whose endpoints (registration too) move along."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.delenv(mcp_oauth.PUBLIC_BASE_ENV, raising=False)
    cfg = mcp_client.normalize_server_config({"id": "synthetic", "enabled": True, "url": url})
    metadata = {"issuer": issuer, "authorization_endpoint": issuer + "/authorize", "token_endpoint": issuer + "/token",
                "code_challenge_methods_supported": ["S256"], "authorization_response_iss_parameter_supported": True,
                "scopes_supported": ["everything:all"]}
    if registration is not None:
        metadata["registration_endpoint"] = issuer + "/register"
    if cimd is not None:
        metadata["client_id_metadata_document_supported"] = cimd
    if methods is not None:
        metadata["token_endpoint_auth_methods_supported"] = list(methods)
    seen = types.SimpleNamespace(requests=[], registrations=[], tokens=[], registration=registration, issuer=issuer,
                                 granted="files:read", refresh=None)

    def move(to: str) -> None:
        seen.issuer = to
        metadata.update(issuer=to, authorization_endpoint=to + "/authorize", token_endpoint=to + "/token",
                        **({"registration_endpoint": to + "/register"} if "registration_endpoint" in metadata else {}))

    def answer(request):
        seen.requests.append(str(request.url))
        path = request.url.path
        if "oauth-protected-resource" in path:
            if prm != 200:
                return httpx.Response(prm)
            return httpx.Response(200, json={"resource": prm_resource or cfg.url, "authorization_servers": [seen.issuer],
                                             **({"scopes_supported": prm_scopes} if prm_scopes else {})})
        if "oauth-authorization-server" in path:
            return httpx.Response(200, json=metadata)
        if path == "/register":
            seen.registrations.append(json.loads(request.content))
            if seen.registration == "unreachable":
                raise httpx.ConnectError("synthetic: no route", request=request)
            if seen.registration == "garbage":
                return httpx.Response(201, text="not a client")
            status, error = seen.registration if isinstance(seen.registration, tuple) else (seen.registration, None)
            if status in (200, 201):
                return httpx.Response(status, json={**json.loads(request.content), "client_id": "registered-client"})
            return httpx.Response(status, json=error) if error else httpx.Response(status)
        if path == "/token":
            seen.tokens.append(dict(urllib.parse.parse_qsl(request.content.decode())))
            if seen.tokens[-1].get("grant_type") == "refresh_token" and seen.refresh:
                status, error = seen.refresh
                return httpx.Response(status, json=error) if error else httpx.Response(status)
            return httpx.Response(200, json={"access_token": f"access-{len(seen.tokens)}", "refresh_token": "refresh",
                                             "expires_in": 3600, "token_type": "Bearer",
                                             **({"scope": seen.granted} if seen.granted is not None else {})})
        raise AssertionError(str(request.url))

    seen.move = move
    monkeypatch.setattr(oauth_engine, "http_client",
                        lambda **_options: httpx.AsyncClient(transport=httpx.MockTransport(answer)))
    return cfg, metadata, seen


def bearer_call(cfg, resource):
    """One request to ``cfg.url`` through ``mcp_oauth.StoredBearer``, answered by ``resource(request)``; returns the
    ``MCPAuthRequired`` it must raise."""
    async def call():
        async with httpx.AsyncClient(auth=mcp_oauth.StoredBearer(cfg), transport=httpx.MockTransport(resource)) as client:
            with pytest.raises(mcp_oauth.MCPAuthRequired) as caught:
                await client.get(cfg.url)
            return caught.value

    return asyncio.run(call())


def start_asgi(app, running, name="mcp-loopback", port=0, **options):
    """Serve one ASGI app on a loopback port (a free one by default); ``running`` collects it for shutdown.
    ``options`` go to ``uvicorn.Config`` (``ssl_certfile``/``ssl_keyfile`` serve HTTPS)."""
    import uvicorn

    if not port:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
    # A bound on the graceful stop: a connection a client abandoned mid-handshake (a refused certificate) can stay
    # registered on Windows, and uvicorn would wait for it forever, leaving this thread alive after the test.
    options.setdefault("timeout_graceful_shutdown", 2)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", **options))
    thread = threading.Thread(target=server.run, name=name, daemon=True)
    thread.start()
    running.append((server, thread))
    deadline = time.monotonic() + 10
    while not server.started:
        assert thread.is_alive() and time.monotonic() < deadline, "synthetic MCP server did not start"
        time.sleep(0.02)
    return port


def refuses(status, body="", *, method="tools/call", when=lambda: True, seen=None):
    """A ``wrap`` for ``loopback``: while ``when()``, each ``method`` POST gets ``status`` with ``body``, where ``%s`` stands
    for the request's own id, and a ``Retry-After``; status 0 breaks the connection without an answer. ``seen`` collects
    the refused requests as ``(path, headers)``."""
    def wrap(app):
        async def route(scope, receive, send):
            if scope.get("type") != "http" or scope.get("method") != "POST" or not when():
                return await app(scope, receive, send)
            events = []
            while not events or events[-1].get("more_body"):
                events.append(await receive())
            sent = json.loads(b"".join(event.get("body", b"") for event in events))
            if sent.get("method") != method:
                async def replay():
                    return events.pop(0) if events else await receive()
                return await app(scope, replay, send)
            if seen is not None:
                seen.append((scope["path"], dict(scope["headers"])))
            if not status:
                return send.__self__.transport.abort()  # uvicorn's own request cycle
            kind = b"text/html" if body.startswith("<") else b"application/json" if body.startswith("{") else b"text/plain"
            await send({"type": "http.response.start", "status": status,
                        "headers": [(b"content-type", kind), (b"retry-after", b"60")]})
            await send({"type": "http.response.body", "body": body.replace("%s", json.dumps(sent["id"])).encode()})
        return route
    return wrap


@pytest.fixture
def loopback():
    running = []

    def serve(transport, required, wrap=None):
        app = _Synthetic(transport, required)
        port = start_asgi(wrap(app) if wrap else app, running, f"mcp-loopback-{transport}")
        path = "/mcp" if transport == "http" else "/sse"
        return app, f"http://127.0.0.1:{port}{path}"

    mcp_client.reset_manager_for_tests()
    try:
        yield serve
    finally:
        mcp_client.reset_manager_for_tests()
        for server, thread in running:
            server.should_exit = True
            thread.join(10)
