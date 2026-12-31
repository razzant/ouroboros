"""A browser signs in to a local CIMD-only provider, through the real MCP routes and return page.

The Settings shell supplies only a disposable settings read. The provider resolves the desktop ID to the shipped
site bytes and the server ID to the live fixture's public route. Neither ID is resolved over the public network.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import ssl
from contextlib import contextmanager
from html import escape
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse
from starlette.routing import Route

from tests._mcp_loopback import _Synthetic, start_asgi
from tests._throwaway_ca import throwaway_ca

pytestmark = pytest.mark.ui_browser
REPO = Path(__file__).resolve().parents[1]
CALLBACK = "/onboarding/static/provider-return.html"
METADATA = "/auth/mcp-client.json"
DESKTOP_ID = "https://ouroboros-agent.ai/mcp-client.json"
SERVER_HOST = "client.example.test"
SIGN_IN = "/api/mcp/sign-in"
PASSWORD = "fixture-password"

_SETTINGS_VIEW = """<!doctype html><html class="ouro-ui"><head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="/onboarding/static/theme.js"></script>
<link rel="stylesheet" href="/onboarding/static/ui.css">
<link rel="stylesheet" href="/onboarding/static/style.css">
<link rel="stylesheet" href="/onboarding/static/settings.css">
<title>MCP servers</title></head><body><main id="settings"></main><script type="module">
import '/onboarding/static/modules/mcp_settings.js';
import {settingsPageFor} from '/onboarding/static/modules/settings_pages.js';
import {fetchJson} from '/onboarding/static/modules/api_client.js';
const host = document.querySelector('#settings');
const ctx = {readSettings: () => fetchJson('/api/settings'), openSettings};
let current;
async function openSettings(path) {
    current?.unmount();
    current = await settingsPageFor(path).mount(host, {path, ctx});
}
await openSettings('tools');
</script></body></html>"""


def _check_redirect(document, *, client_id, redirect, hosted):
    assert document["client_id"] == client_id
    assert document["client_name"]
    assert document["token_endpoint_auth_method"] == "none"
    assert "authorization_code" in document["grant_types"] and "code" in document["response_types"]
    if hosted:
        assert redirect in document["redirect_uris"]
    else:
        from ouroboros.config import AGENT_SERVER_PORT

        # This provider accepts a different port only if the same loopback IP/path is registered without one.
        actual = urlsplit(redirect)
        assert actual.hostname == "127.0.0.1" and actual.port != AGENT_SERVER_PORT
        assert f"http://127.0.0.1:{AGENT_SERVER_PORT}{CALLBACK}" in document["redirect_uris"]
        assert actual._replace(netloc=actual.hostname).geturl() in document["redirect_uris"]


class _CimdOnlyProvider:
    def __init__(self, fetch_document, expected_id, expected_return, *, hosted):
        self.base = ""  # assigned when the loopback listener is bound, before any client connects
        self.expect_id = expected_id
        self.expect_return = expected_return
        self.fetch_document = fetch_document
        self.hosted = hosted
        self.pending = {}
        self.authorization = None
        self.exchanges = 0
        self.access = ""
        self.resource = _Synthetic("http", {})
        self.routes = Starlette(routes=[
            Route("/.well-known/oauth-protected-resource/mcp", self.resource_metadata),
            Route("/.well-known/oauth-protected-resource", self.resource_metadata),
            Route("/.well-known/oauth-authorization-server", self.issuer_metadata),
            Route("/authorize", self.authorize), Route("/approve", self.approve),
            Route("/token", self.exchange, methods=["POST"]),
        ])

    def resource_url(self):
        return self.base + "/mcp"

    async def resource_metadata(self, _request):
        return JSONResponse({"resource": self.resource_url(), "authorization_servers": [self.base],
                             "scopes_supported": ["mcp"]})

    async def issuer_metadata(self, _request):
        return JSONResponse({"issuer": self.base, "authorization_endpoint": self.base + "/authorize",
                             "token_endpoint": self.base + "/token", "response_types_supported": ["code"],
                             "grant_types_supported": ["authorization_code"], "scopes_supported": ["mcp"],
                             "code_challenge_methods_supported": ["S256"], "token_endpoint_auth_methods_supported": ["none"],
                             "authorization_response_iss_parameter_supported": True,
                             "client_id_metadata_document_supported": True})

    async def authorize(self, request):
        query = dict(request.query_params)
        assert query["client_id"] == self.expect_id()
        assert query["redirect_uri"] == self.expect_return()
        assert query["code_challenge_method"] == "S256" and len(query["code_challenge"]) == 43
        assert query["response_type"] == "code" and query["resource"] == self.resource_url() and query["state"]
        assert self.authorization is None, "a second authorization was started"
        document = await self.fetch_document(query["client_id"])
        _check_redirect(document, client_id=query["client_id"], redirect=query["redirect_uri"], hosted=self.hosted)
        self.authorization = query
        href = "/approve?" + urlencode({"state": query["state"]})
        return HTMLResponse(f'<!doctype html><a href="{escape(href)}">Allow fixture access</a>')

    async def approve(self, request):
        query = self.authorization
        assert query is not None and query["state"] == request.query_params["state"]
        code = "fixture-code"
        assert not self.pending and not self.exchanges
        self.pending[code] = query
        return RedirectResponse(query["redirect_uri"] + "?" + urlencode(
            {"code": code, "state": query["state"], "iss": self.base}), status_code=303)

    async def exchange(self, request):
        self.exchanges += 1
        data = parse_qs((await request.body()).decode(), keep_blank_values=True)
        query = self.pending.pop(data["code"][0], None)
        assert query is not None, "one-time code was exchanged twice"
        verifier, = data["code_verifier"]
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
        assert challenge == query["code_challenge"]
        for field in ("client_id", "redirect_uri", "resource"):
            assert data[field] == [query[field]]
        assert data["grant_type"] == ["authorization_code"]
        assert "client_secret" not in data and not request.headers.get("authorization")
        self.access = secrets.token_urlsafe(24)
        return JSONResponse({"access_token": self.access, "token_type": "Bearer", "expires_in": 3600, "scope": "mcp"})

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] != "/mcp":
            return await self.routes(scope, receive, send)
        if scope["type"] == "http" and (not self.access or dict(scope["headers"]).get(b"authorization")
                                       != f"Bearer {self.access}".encode()):
            response = JSONResponse({}, status_code=401, headers={
                "WWW-Authenticate": f'Bearer resource_metadata="{self.base}/.well-known/oauth-protected-resource/mcp"'})
            return await response(scope, receive, send)
        return await self.resource(scope, receive, send)


@contextmanager
def _flow(tmp_path, monkeypatch, *, hosted):
    from ouroboros import config, mcp_client, oauth_engine, server_auth
    from ouroboros.gateway import mcp as gateway_mcp, owner_settings
    from ouroboros.server_web import ServedUI, UiSelection, _Generation

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setenv("OUROBOROS_NETWORK_PASSWORD", PASSWORD if hosted else "")
    monkeypatch.delenv("OUROBOROS_MCP_PUBLIC_BASE", raising=False)
    monkeypatch.setattr(server_auth, "_saved_password", lambda: {})
    monkeypatch.setattr(server_auth, "_auth_secret_cache", b"\x02" * 32)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(mcp_client.MCPManager, "refresh_all_background", lambda *args, **kwargs: None)
    mcp_client.reset_manager_for_tests()

    settings = {"MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": 10, "MCP_SERVERS": []}
    # Discovery checks the saved connection again after waiting for the sign-in and listing locks.
    monkeypatch.setattr(config, "load_settings", lambda *, strict=False: settings)
    monkeypatch.setattr(gateway_mcp, "load_settings", lambda *, strict=False: settings)
    monkeypatch.setattr(owner_settings, "settings_read_view", lambda *, strict: (settings, settings))
    seen, fetched, running = [], [], []
    tls = {}
    if hosted:
        ca, leaf, key = throwaway_ca(tmp_path / "tls")
        tls = {"ssl_certfile": str(leaf), "ssl_keyfile": str(key)}
        trust = ssl.create_default_context(cafile=str(ca))

    async def fetch_document(client_id):
        if hosted:
            assert client_id == origin + METADATA
            async with httpx.AsyncClient(verify=trust, trust_env=False, timeout=10) as client:
                reply = await client.get(f"https://127.0.0.1:{ui_port}" + METADATA,
                                         headers={"Host": urlsplit(origin).netloc})
            assert reply.status_code == 200, reply.text
            assert reply.headers["content-type"].split(";", 1)[0] == "application/json"
            document = reply.json()
        else:
            assert client_id == DESKTOP_ID
            document = json.loads((REPO / "site/public/mcp-client.json").read_bytes())
        fetched.append(client_id)
        return document

    provider = _CimdOnlyProvider(fetch_document, lambda: origin + METADATA if hosted else DESKTOP_ID,
                                 lambda: origin + CALLBACK, hosted=hosted)
    try:
        provider_port = start_asgi(provider, running, name="cimd-provider", proxy_headers=False)
        provider.base = f"http://localhost:{provider_port}"
        settings["MCP_SERVERS"].append({"id": "docs", "name": "Fixture documents", "enabled": True,
                                        "transport": "streamable_http", "url": provider.resource_url()})

        # Keep the real HTTP client, but confine OAuth discovery and exchange to this listener even on a regression.
        original_http_client = oauth_engine.http_client

        async def check_oauth_target(request):
            address = urlsplit(str(request.url))
            assert f"{address.scheme}://{address.netloc}" == provider.base

        def oauth_client(**options):
            client = original_http_client(**options)
            client.event_hooks["request"].append(check_oauth_target)
            return client

        monkeypatch.setattr(oauth_engine, "http_client", oauth_client)

        async def shell(_request):
            return HTMLResponse(_SETTINGS_VIEW)

        async def read_settings(_request):
            tokens = owner_settings.setting_tokens(settings, ("MCP_SERVERS",), effective=settings)
            return JSONResponse({**settings, "_meta": {"tokens": tokens}})

        async def language(_request):
            return JSONResponse({"language": "en", "entries": {}})

        served = ServedUI(REPO)
        served._current = _Generation(UiSelection("none"), None)
        routes = gateway_mcp.mcp_routes()  # the production route family must precede the public asset mount
        app = Starlette(routes=[Route("/", shell), Route("/api/settings", read_settings),
                                Route("/api/ui/i18n", language), *routes, *served.mounts()])
        app.state.drive_root = tmp_path
        gate = server_auth.NetworkAuthGate(app, served_ui=served)

        async def edge(scope, receive, send):
            if scope["type"] == "http":
                headers = dict(scope["headers"])
                seen.append((scope["method"], scope["path"], scope["scheme"], headers.get(b"host"),
                             headers.get(b"sec-fetch-site"), bool(headers.get(b"cookie"))))
                if hosted:
                    scope = {**scope, "client": ("198.51.100.20", 1234)}
            await gate(scope, receive, send)

        ui_port = start_asgi(edge, running, name="cimd-client", proxy_headers=False, lifespan="off", **tls)
        origin = f"https://{SERVER_HOST}:{ui_port}" if hosted else f"http://127.0.0.1:{ui_port}"
        if hosted:
            monkeypatch.setenv("OUROBOROS_MCP_PUBLIC_BASE", origin)
        manager = mcp_client.get_manager()
        manager.reconfigure(settings)
        assert manager.refresh_server("docs")["code"] == "MCP_AUTH_REQUIRED"
        yield origin, provider, manager, seen, fetched, owner_settings.setting_tokens(settings, ("MCP_SERVERS",), effective=settings)
    finally:
        mcp_client.reset_manager_for_tests()
        for server, _thread in running:
            server.should_exit = True
        for _server, thread in running:
            thread.join(10)
            assert not thread.is_alive(), thread.name


def _capture(page, name):
    if root := os.environ.get("OUROBOROS_UI_EVIDENCE_DIR"):
        folder = Path(root)
        folder.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(folder / f"cimd-{name}.png"), animations="disabled")


def _owner_login(page):
    page.locator("#password").fill(PASSWORD)
    page.locator("button[type=submit]").click()


@pytest.mark.parametrize("hosted", [False, True], ids=["desktop-http", "server-https"])
def test_cimd_browser_sign_in(tmp_path, monkeypatch, hosted):
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("set OUROBOROS_RUN_UI_SMOKE=1 to run browser UI smoke")
    from playwright.sync_api import expect, sync_playwright

    name = "server-https" if hosted else "desktop-http"
    with _flow(tmp_path, monkeypatch, hosted=hosted) as fixture, sync_playwright() as pw:
        origin, provider, manager, seen, fetched, revision = fixture
        # The browser maps the fixture origin to loopback and accepts the throwaway IP certificate in this context.
        browser = pw.chromium.launch(headless=True, executable_path=os.environ.get("OUROBOROS_UI_BROWSER_EXECUTABLE") or None,
                                     args=[f"--host-resolver-rules=MAP {SERVER_HOST} 127.0.0.1", "--no-proxy-server"])
        context = browser.new_context(ignore_https_errors=hosted,
                                      viewport={"width": 1000 if hosted else 390, "height": 844},
                                      color_scheme="dark" if hosted else "light", service_workers="block")
        try:
            allowed = {origin, provider.base}

            def only_fixture(route):
                address = urlsplit(route.request.url)
                if f"{address.scheme}://{address.netloc}" in allowed:
                    route.continue_()
                else:
                    route.abort()

            context.route("**/*", only_fixture)
            page = context.new_page()
            start = page.goto(origin + "/")
            assert start.status == (401 if hosted else 200)
            if hosted:
                _owner_login(page)
            sign_in = page.locator('[data-entry-id="docs"] [data-entry-sign-in]')
            expect(sign_in).to_have_text("Sign in")
            _capture(page, f"{name}-sign-in")
            with context.expect_page() as popup, page.expect_response(origin + SIGN_IN) as beginning:
                sign_in.click()
            assert revision["MCP_SERVERS"]
            assert beginning.value.request.post_data_json == {"action": "begin", "server_id": "docs", "if_unchanged": revision}
            begin = beginning.value.json()
            assert begin["ok"] is True and begin["redirect_uri"] == origin + CALLBACK, begin
            back = popup.value
            expect(back.get_by_text("Allow fixture access", exact=True)).to_be_visible()
            if hosted:
                # Expire the browser's owner session during provider consent; return must recover through the real gate.
                context.clear_cookies()
                back.get_by_text("Allow fixture access", exact=True).click()
                expect(back.locator("#password")).to_be_visible()
                assert provider.exchanges == 0
                _capture(back, f"{name}-network-login")
            with back.expect_response(origin + SIGN_IN) as finishing:
                if hosted:
                    _owner_login(back)
                else:
                    back.get_by_text("Allow fixture access", exact=True).click()
            expected_doc = origin + METADATA if hosted else DESKTOP_ID
            assert fetched == [expected_doc]
            assert finishing.value.request.post_data_json == {
                "action": "complete", "code": "fixture-code", "state": provider.authorization["state"], "iss": provider.base}
            completed = finishing.value.json()
            listing = completed["listing"]
            assert completed["ok"] is True and listing.get("listed_at"), completed
            assert listing == {
                "ok": True, "tool_count": 1, "error": "", "listed_at": listing["listed_at"],
                "published": True, "complete": True, "partial": False, "retained_previous": False,
                "not_started": False, "publication_error": "",
            }, completed
            expect(back.locator('[data-return-status][data-tone="ok"]')).to_have_text("Account connected")
            expect(back.locator("[data-return-account]")).to_have_text("docs")
            expect(back.locator("[data-return-detail]")).to_contain_text("1 tool discovered.")
            expect(back.locator("[data-return-again]")).not_to_be_visible()
            assert back.url == origin + CALLBACK
            assert not back.evaluate("document.documentElement.scrollWidth > innerWidth")
            _capture(back, f"{name}-connected")

            back.reload()
            expect(back.locator('[data-return-status][data-tone="warn"]')).to_be_visible()
            page.reload()
            expect(page.locator('[data-entry-id="docs"] [data-mcp-state]')).to_contain_text("1 tool")
            expect(sign_in).to_have_count(0)
            result = manager._call_tool_result("mcp_docs__echo", {"text": "cimd-browser"})
            assert result.status == "ok" and "echo:cimd-browser" in result.text
            assert any(headers.get("authorization") == f"Bearer {provider.access}" for headers in provider.resource.seen)
            assert provider.exchanges == 1

            address = urlsplit(origin).netloc.encode()
            posts = [entry for entry in seen if entry[:2] == ("POST", SIGN_IN)]
            assert posts == [("POST", SIGN_IN, urlsplit(origin).scheme, address, b"same-origin", hosted)] * 2, posts
            assert any(entry[:5] == ("GET", CALLBACK, urlsplit(origin).scheme, address, b"cross-site") for entry in seen)
            if hosted:
                assert ("GET", METADATA, "https", address, None, False) in seen
                assert ("GET", CALLBACK, "https", address, b"cross-site", False) in seen
        finally:
            context.close()
            browser.close()
