"""Real UI modules against controlled subscription API responses, without runtime startup."""
from __future__ import annotations

import copy
import json
import os
import time
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlparse

import pytest
from tests.test_onboarding_complete_endpoint import (
    LIVE_SNAPSHOT, _choose_tiers_elsewhere, _pool, _profile, _setup_state,
    onboarding as onboarding,  # explicit re-export of the real atomic settings fixture
)
from tests.ui_chat_viewport_smoke import wait_drawer_closed
from tests.ui_console_errors import PageErrors
from tests._wizard_walk import past_quick_steps, rail_shows_its_steps, step_order, walk

pytestmark = [pytest.mark.ui_browser]
WEB = Path(__file__).resolve().parents[1] / "web"
# What ouroboros.server_web stamps on the core's builtin index: the proven data profile's saved-preview scope
# (web/modules/chat_preview.js). These synthetic documents stand in for that page, so they name the same fact
# before the app's scripts run; a document without it is no profile proof and opens on the canonical history.
PREVIEW_SCOPE = "0123456789abcdef"
PREVIEW_META = f'<meta name="ouroboros-chat-preview-scope" content="{PREVIEW_SCOPE}">'
# The serving socket's first frame (ouroboros/gateway/ws.py `_register`): it proves the same profile. A page whose
# document names a scope drops every frame until this proof arrives (web/modules/ws.js), and reads only history pages
# that carry the same `profile_scope` (web/modules/api_client.js `chatHistory`).
PROFILE_FRAME = json.dumps({"type": "connection_profile", "profile_scope": PREVIEW_SCOPE})


def passive_status(status):
    """The host's `GET /api/claudexor/status?view=quota` envelope (gateway/claudexor_passive.py) for a full answer."""
    reads = status.get("reads") or {}
    accounts, quota = reads.get("accounts", "ok"), reads.get("quota", "ok")
    body = {"view": "quota", "profiles": status.get("profiles") or {}, "quota": status.get("quota") or [],
            "quota_absences": status.get("quota_absences") or [], "unified_accounts": accounts == "ok",
            "reads": {"catalog": "not_read", "accounts": accounts, "quota": quota},
            "read_errors": {facet: {"code": (status.get("facets") or {}).get(facet, {}).get("error")}
                            for facet in ("accounts", "quota") if reads.get(facet, "ok") != "ok"
                            and (status.get("facets") or {}).get(facet, {}).get("error")},
            "timings_ms": {}}
    body.update({key: status[key] for key in ("resources", "availability_scope") if key in status})
    return body


def status_answer(route, status):
    """Fulfill a Claudexor status route like the host: full, or the passive `?view=quota` envelope."""
    passive = parse_qs(urlparse(route.request.url).query).get("view") == ["quota"]
    route.fulfill(json=passive_status(status) if passive else status)


def scoped_catalog_answer(url, catalog, harnesses):
    """Serve the models and account evidence belonging to the requested source."""
    query = parse_qs(urlparse(url).query)
    pin = query.get("credential_profile_id", [""])[0]
    if query.get("view") == ["sources"]:
        return {"items": [], "errors": [], "model_sources": catalog.get("model_sources", [])}
    if harness := query.get("harness_id"):
        source = next((row for row in harnesses if row["id"] == harness[0]), {"id": harness[0], "models": []})
        native = copy.deepcopy(source)
        if pin:
            native["models"] = [item for item in native.get("models", []) if item.get("credential_profile_id") == pin]
            if native.get("model_catalog"):
                native["model_catalog"]["accounts"] = [a for a in native["model_catalog"]["accounts"] if a["credentialProfileId"] == pin]
                native["model_catalog"]["partial"] = any(a.get("catalog") is None for a in native["model_catalog"]["accounts"])
        return {"items": [], "model_sources": [], "errors": [], "session_catalog": native, "partial": bool(native.get("model_catalog", {}).get("partial"))}
    if source := query.get("source_id"):
        source_id = source[0]
        accounts = [{**env, "accounts": [a for a in env["accounts"] if not pin or a.get("credentialProfileId") == pin]}
                    for env in catalog.get("account_catalogs", []) if env["source"] == source_id]
        if pin:
            for env in accounts:
                env["partial"] = any(a.get("catalog") is None for a in env["accounts"])
        return {**catalog, "model_sources": [s for s in catalog.get("model_sources", []) if s["id"] == source_id],
                "items": [item for item in catalog.get("items", [])
                          if (item.get("source_id") == source_id or item.get("value", "").startswith(f"claudexor::{source_id}="))
                          and (not pin or item.get("credential_profile_id") == pin)],
                "account_catalogs": accounts, "partial": any(env.get("partial") for env in accounts),
                "errors": [error for error in catalog.get("errors", []) if not pin or error.get("credential_profile_id", pin) == pin]}
    if provider := query.get("provider_id"):
        return {**catalog, "model_sources": [], "account_catalogs": [], "items": [item for item in catalog.get("items", [])
                if item.get("value", "").startswith(provider[0] + "::") or provider == ["openrouter"] and "::" not in item.get("value", "")]}
    return catalog


@pytest.fixture
def subscription_ui():
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("Set OUROBOROS_RUN_UI_SMOKE=1 to run the browser flow")
    playwright = pytest.importorskip("playwright.sync_api")
    bootstrap = json.loads((WEB / "tests/fixtures/onboarding_bootstrap.json").read_text(encoding="utf-8"))
    bootstrap["freshInstall"] = True
    fixture = json.loads((WEB / "tests/fixtures/subscription_setup.json").read_text(encoding="utf-8"))
    fixture['status']['quota'] = [{
        'subject': {'harness': 'codex', 'subject_id': 'personal'}, 'freshness': 'fresh',
        'constraints': [{'id': 'window', 'used_ratio': 0.38,
                         'resets_at': (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()}],
    }]
    posts = []
    reads = []
    backend = {}
    settings = {
        **fixture["preview"]["model_settings"],
        "OUROBOROS_SUBAGENTS": fixture["preview"]["available_subagents"],
        "OUROBOROS_RUNTIME_MODE": "advanced",
        "OUROBOROS_CONTEXT_MODE": "max",
        # Main's route, all three role maps, and the Web search pair as the settings document carries them.
        "USE_LOCAL_MAIN": False,
        "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {},
        "_meta": {"setup_contract": bootstrap["contract"],
                  "tokens": {key: f"fixture-{key.lower()}" for key in (
                      "OUROBOROS_MODEL", "USE_LOCAL_MAIN", "OUROBOROS_MODEL_ACCOUNTS",
                      "OUROBOROS_MODEL_CONTEXT_WINDOWS", "OUROBOROS_MODEL_PROCESSING_PREFERENCES",
                      "OUROBOROS_WEBSEARCH_BACKEND", "OUROBOROS_WEBSEARCH_MODEL")}},
    }

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_HEAD(self):
            if self.path in backend.get("downloads", {}):
                self.do_GET()
                return
            super().do_HEAD()

        def do_GET(self):
            # Browser-managed downloads may bypass Playwright's page routing.
            # Tests can give the isolated HTTP server exact download bytes too.
            if self.path in backend.get("downloads", {}):
                body = backend["downloads"][self.path]
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", 'attachment; filename="archive.zip"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)
                return
            if self.path == "/onboarding":
                body = (WEB / "onboarding_template.html").read_text(encoding="utf-8").replace(
                    "__ONBOARDING_BOOTSTRAP__", json.dumps(bootstrap))
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(body.encode())
                return
            if self.path.startswith("/api/tasks/") and backend.get("task_gateway"):
                response = backend["task_gateway"].get(self.path)
                self.send_response(response.status_code)
                for key in ("content-type", "content-disposition", "content-length"):
                    if key in response.headers:
                        self.send_header(key, response.headers[key])
                self.end_headers()
                self.wfile.write(response.content)
                return
            if self.path.split("?", 1)[0] in ("/", "/index.html"):
                document = (WEB / "index.html").read_text(encoding="utf-8").replace(
                    "<head>", "<head>" + PREVIEW_META, 1)
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(document.encode())
                return
            # The wizard loads the core's builtin tree from /onboarding/static, the SPA from /static.
            self.path = self.path.removeprefix("/onboarding").removeprefix("/static")
            super().do_GET()

    def respond(route):
        request = route.request
        path = urlparse(request.url).path
        reads.append(request.url)
        body = {}
        draft_catalog = path == "/api/onboarding/model-catalog"  # the wizard's catalog read: a POST answered below, as a GET's
        if request.method == "POST" and not draft_catalog:
            payload = request.post_data_json or {}
            posts.append((path, payload))
            if path == "/api/onboarding/subagents/preview":
                if backend.get("preview_client"):
                    result = backend["preview_client"].post(path, json=payload)
                    route.fulfill(status=result.status_code, content_type="application/json", body=result.text)
                    return
                if backend.get("recovery_error") and payload.get("skipSubscriptionPresets"):
                    route.fulfill(status=400, content_type="application/json", body=json.dumps({
                        "ok": False, "error": "Reviewer recovery unavailable.", "detail": backend["recovery_error"], "saved": False,
                    }))
                    return
                if backend.get("preview_error") and not payload.get("skipSubscriptionPresets"):
                    route.fulfill(status=503, content_type="application/json", body=json.dumps({
                        "ok": False, "error": "Automatic assignments unavailable.", "code": "models_unavailable",
                        "detail": backend["preview_error"], "can_skip": True, "saved": False,
                    }))
                    return
                body = copy.deepcopy(fixture["preview"])
                if payload.get("subscriptionsConnected") and not payload.get("skipSubscriptionPresets"):
                    from ouroboros.provider_models import model_has_credentials_in_settings
                    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

                    main = payload.get("OUROBOROS_MODEL")
                    if main and (main != SETTINGS_DEFAULTS["OUROBOROS_MODEL"]
                                 or model_has_credentials_in_settings(main, payload)):
                        body["model_settings"] = {}
                    else:
                        # A blank or shipped slot, and only one the request lets a proposal fill (`propose_models`).
                        body["model_settings"] = {key: value for key, value in body["model_settings"].items()
                                                  if key in payload.get("propose_models", [key])
                                                  and (not payload.get(key) or payload[key] == SETTINGS_DEFAULTS.get(key))}
                if not payload.get('subscriptionsConnected'):
                    body['model_settings'] = {key: payload.get(key, '') for key in body['model_settings']}
                    main = payload.get('OUROBOROS_MODEL')
                    # The endpoint mints the factory reviewer row of an API-only draft.
                    body['available_subagents'] = {'enabled': True, 'items': [{
                        'subagent_id': 'review-1', 'recommended_use': 'Independent review.', 'effort': 'high',
                        'route': {'kind': 'api_model', 'target_id': main},
                        'review_eligible': True, 'minted_from': 'factory_default'}] if main else []}
                if payload.get("skipSubscriptionPresets"):
                    body["model_settings"] = {key: payload.get(key, '') for key in body["model_settings"]}
                    catalog = payload.get("OUROBOROS_SUBAGENTS") or body["available_subagents"]
                    pin = payload.get("OUROBOROS_MODEL_ACCOUNTS", {}).get("main")
                    # Like ``review_rows_on_main``: every marked row moves onto Main; the rest stay.
                    catalog["items"] = [{
                        **{key: row[key] for key in ("subagent_id", "recommended_use", "effort", "review_eligible",
                                                     "minted_from", "enabled") if key in row},
                        "route": {"kind": "api_model", "target_id": payload["OUROBOROS_MODEL"],
                                  **({"credential_profile_id": pin} if pin else {})},
                    } if row.get("review_eligible") is True else row for row in catalog["items"]]
                    body["available_subagents"] = catalog
            elif path == "/api/onboarding/complete":
                assert "OUROBOROS_REVIEWER_SLOTS" not in payload, "the wizard never authors review lanes"
                assert isinstance(payload["OUROBOROS_SUBAGENTS"], dict)
                if backend.get("client"):
                    result = backend["client"].post(path, json=payload)
                    route.fulfill(status=result.status_code, content_type="application/json", body=result.text)
                    return
                body = {"ok": True, "runtime_mode": "advanced", "restart_required": False}
            elif path == "/api/settings":
                body = {"ok": True, "saved": True}
            elif path == "/api/owner/safety-model":
                # Save writes the checker's changed keys first (models, their flags and per-slot
                # options, the Agents roster), in the gateway's owner transaction.
                settings.update(payload.get("settings") or {})
                body = {"ok": True}
        elif path == "/api/claudexor/maintenance/harnesses":
            body = {"harnesses": []}  # the running engine's answer with no program of its own; a test serves its rows
        elif path == "/api/claudexor/status":
            body = fixture["status"]
            if parse_qs(urlparse(request.url).query).get("view") == ["quota"]:
                body = passive_status(body)
        elif path == "/api/settings":
            query = parse_qs(urlparse(request.url).query)
            if query.get("response_limit_preview") == ["1"] and backend.get("response_preview"):
                body = backend["response_preview"](query)
            elif query.get("response_limit_preview") == ["1"]:
                from ouroboros.context_view_facts import window_projection
                from ouroboros.context_window import WindowLimit, WindowRecord
                window = int(query.get("window", [0])[0])
                body = {"route": {}, "response_limit": {}, "window_ack": False,
                        "window": window_projection(WindowRecord("fixture", reserve=65536,
                            total=WindowLimit(window, "total", "user_setting") if window else None))}
            else:
                body = settings
        elif path == "/api/review-pool":
            body = backend.get("review_pool", {"pool": [], "excluded": [], "last_executions": {},
                                               "row_costs": {}, "config_error": "", "migration": None})
        elif path == "/api/model-catalog" or draft_catalog:
            # The wizard reads the catalog of its draft's access (POST); Settings reads the saved one (GET). A fresh
            # install has no engine rows before an account is connected, so a draft with none lists none of the
            # fixture's subscription models (a provisioned engine would still answer its rows).
            unconnected = draft_catalog and not fixture["status"]["profiles"]["profiles"]
            body = copy.deepcopy(backend.get("catalog_response", {"items": [], "model_sources": [], "errors": []}
                                             if unconnected else fixture["catalog"]))
            if backend.get("catalog_status"):
                route.fulfill(status=backend["catalog_status"], content_type="application/json", body=json.dumps(body))
                return
            body = scoped_catalog_answer(request.url, body, fixture["status"]["harnesses"])
        elif path == "/api/onboarding":
            route.fulfill(status=204)
            return
        elif path == "/api/ui/i18n":
            # The normal fresh-install envelope (gateway/ui_i18n.py::memory_payload), not the default {}.
            body = {"language": "", "chosen": False, "english": True, "revision": 0, "profile": None,
                    "plural_select": None, "plural_categories": None, "entries": {}, "languages": [],
                    "stats": {"entries": 0, "generated": 0, "owner": 0, "imported": 0,
                              "stale": None, "pending": 0, "refused": 0}, "updated_at": "", "memory_error": "",
                    "generator": {"state": "idle", "error": "", "updated_at": "", "applied": 0, "language": "", "in_flight": 0}}
        elif path == "/api/state":
            # The core always answers `sha` (gateway/state_publication.py); "" is its unversioned fact. Without it, the
            # reconnect after this stub socket's silence (ws.js watchdog, 45 s) reloads the page as `sha-unknown`.
            body = {"sha": "", "supervisor_ready": True, "active_chat_activities": [], "projects": []}
        elif path == "/api/projects":
            body = {"projects": []}
        elif path == "/api/chat/history":
            # A whole, empty room: the newest page with nothing older (web/modules/chat_history.js `land`).
            body = {"profile_scope": PREVIEW_SCOPE, "messages": [], "progress": [], "has_more": False,
                    "page_cursor": "recent"}
        elif path == "/api/health":
            body = {"ok": True, "version": "fixture"}
        route.fulfill(content_type="application/json", body=json.dumps(body))

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(WEB)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with playwright.sync_playwright() as pw:
            engine = os.environ.get("OUROBOROS_UI_BROWSER_ENGINE", "chromium")
            if engine not in {"chromium", "webkit", "firefox"}:
                raise ValueError(f"Unsupported browser engine: {engine}")
            page_errors = PageErrors(None, engine)
            # A caller may start the engine with its own switches (a JSON list), as for an input it cannot otherwise
            # emulate; none by default.
            browser = getattr(pw, engine).launch(
                headless=True, executable_path=os.environ.get("OUROBOROS_UI_BROWSER_EXECUTABLE") or None,
                args=json.loads(os.environ.get("OUROBOROS_UI_BROWSER_ARGS") or "[]"))
            try:
                def new_page(*, context=None, **options):
                    # A caller may ask for its own viewport or a touch context.
                    if context is None:
                        context = browser.new_context(**{"viewport": {"width": 1360, "height": 900},
                                                         "has_touch": os.environ.get("OUROBOROS_UI_HAS_TOUCH") == "1",
                                                         **options})
                    page = context.new_page()
                    page.route_web_socket('**/ws', lambda ws: ws.send(json.dumps({"type": "heartbeat"})))
                    page.route("**/api/**", respond)
                    # Every error of every page counts unless the test declares a page it navigates
                    # (``ui["errors"].watch(page)`` before the reload): then only WebKit's report of that
                    # page's own cut-off fetch is set aside (tests/ui_console_errors.py).
                    return page_errors.watch(page, navigates=False)

                yield {"page": new_page(), "new_page": new_page, "url": f"http://127.0.0.1:{server.server_port}",
                       "posts": posts, "reads": reads, "fixture": fixture,
                       "settings": settings, "errors": page_errors, "backend": backend, "bootstrap": bootstrap}
                assert not page_errors.unexpected(), page_errors.report()
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def settings_saves(ui):
    """What each Settings Save wrote: its generic body together with the checker's keys the same
    Save sent first through the owner transaction (`/api/owner/safety-model`)."""
    saves, checker = [], {}
    for path, body in ui["posts"]:
        if path == "/api/owner/safety-model":
            checker = {**checker, **(body.get("settings") or {})}
        elif path == "/api/settings":
            saves.append({**body, **checker})
            checker = {}
    return saves


def capture(page, name):
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")
    if root:
        target = Path(root)
        target.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(target / f"{name}.png"), animations="disabled")


def capture_window_themes(page, name, subject=None):
    if not os.environ.get("OUROBOROS_UI_EVIDENCE_DIR"):
        return
    from playwright.sync_api import expect

    engine = os.environ.get("OUROBOROS_UI_BROWSER_ENGINE", "chromium")
    previous = page.evaluate("() => window.ouroTheme.choice")
    try:
        for theme in ("light", "dark"):
            page.evaluate("theme => window.ouroTheme.set(theme)", theme)
            expect(page.locator("html")).to_have_attribute("data-theme", theme)
            if subject is not None:
                subject.scroll_into_view_if_needed()
            capture(page, f"{name}-{engine}-{theme}")
    finally:
        page.evaluate("theme => window.ouroTheme.set(theme)", previous)


def show_fallback(page):
    """Close and leave Main's model list, then bring the Fallback group into view clear of the pinned footer."""
    from playwright.sync_api import expect

    main = page.locator('[data-model-role="main"] [data-model-role-model]')
    main.press('Escape')
    main.blur()
    expect(page.locator('[data-model-role="main"] [data-model-popup]')).to_be_hidden()
    group = page.locator('[data-model-role-group="fallback"]')
    group.evaluate("el => el.scrollIntoView({block: 'center'})")
    box, footer = group.bounding_box(), page.locator('.wizard-footer').bounding_box()
    assert box['y'] + box['height'] <= footer['y'], (box, footer)


def held_route(page, routes, request, method="POST"):
    """The route holding `request`, the exact request a test awaited, among `routes()`, the routes its handler holds.
    Sync Playwright dispatches route handlers only while inside its API. Yield to it in short intervals until the
    actual route arrives, without busy page evaluations or a single sleep that assumes it has arrived."""
    if request.method != method:
        raise AssertionError(f"expected a held {method}, got {request.method} {request.url}")
    deadline = time.monotonic() + 5
    while True:
        route = next((route for route in routes() if route.request is request), None)
        if route is not None:
            return route
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError(f"no route holds {request.method} {request.url}")
        page.wait_for_timeout(min(25, remaining * 1000))


def _refresh_changed_inventory(page):
    """Read the wizard's new status rather than joining a read started before the fixture changed."""
    page.evaluate("async () => (await import('/onboarding/static/modules/claudexor_status_store.js'))"
                  ".claudexorStatus.refresh({afterCurrent: true})")


def summary_roles(page):
    """Summary's assignments, opened: one role's row by its label."""
    if not page.locator('[data-summary-assignments]').evaluate('el => el.open'):
        page.locator('[data-summary-assignments] > summary').click()
    rows = page.locator('[data-summary-part="assignments"] .summary-kv')
    return lambda label: rows.filter(has=page.get_by_text(label, exact=True))


def test_cursor_login_and_catalog_are_not_execution_readiness(subscription_ui):
    """Real Accounts and onboarding consumers, no generation or live credentials."""
    ui = subscription_ui
    ui["fixture"]["status"]["profiles"]["profiles"] = [{
        "profile": {"profile_id": "cursor-default", "harness_id": "cursor", "enabled": True},
        "status": {"verification": "passed", "verification_source": "vendor", "availability": "available"},
        "identity": {"label": "Cursor account"},
    }]
    ui["fixture"]["status"]["harnesses"] = [{
        "id": "cursor", "display_name": "Cursor", "enabled": True, "status": "ok",
        "models": [{"id": "cursor-test"}],
    }]
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": []}
    assert all(source["id"] != "cursor" for source in ui["fixture"]["catalog"]["model_sources"])
    page = ui["page"]
    from tests.settings_browser_helpers import open_settings
    page.goto(ui["url"] + "/#settings")
    # Settings › Accounts and keys › Cursor: the provider's own page holds its accounts.
    cursor = open_settings(page, "accounts/cursor").locator('[data-family="cursor"]')
    cursor.get_by_text("Signed in", exact=True).wait_for()
    # A vendor-verified sign-in draws no warning beside the account (an ok badge has no words,
    # harness_accounts.js rowHtml), and nothing on the page says the account is connected.
    assert "Signed in — not verified live" not in cursor.text_content()
    assert "Connected" not in cursor.text_content()
    cursor.scroll_into_view_if_needed()
    capture(page, "cursor-auth-only-settings")
    ui["errors"].watch(page)  # leaving Settings may cut off the page's own reads (tests/ui_console_errors.py)
    page.goto(ui["url"] + "/onboarding")
    page.wait_for_function("() => document.querySelector('#agents-outcome')?.textContent.includes('Signed in to Cursor')")
    outcome = page.locator("#agents-outcome").inner_text()
    assert "Sign-in does not verify main-chat support or agent execution" in outcome
    # What Main still needs is said once, beside the disabled Continue.
    page.wait_for_function("() => document.querySelector('.wizard-error').textContent.includes('Ouroboros itself still needs a model')")
    assert "still needs" not in outcome
    capture(page, "cursor-auth-only-onboarding")
    assert not ui["posts"] or all(path == "/api/onboarding/subagents/preview" for path, _ in ui["posts"])


def test_codex_quick_setup_computes_skipped_steps_and_finishes_once(subscription_ui, onboarding):
    ui = subscription_ui
    ui['backend']['client'] = onboarding.client
    onboarding.calls['snapshot_payload'] = {
        **LIVE_SNAPSHOT, 'harnesses': [LIVE_SNAPSHOT['harnesses'][1]],
        'profiles': {'profiles': [_profile('codex', 'personal')], 'harnessAccounts': [],
                     'accountPools': [_pool('codex', {'kind': 'profile', 'profileId': 'personal'})]},
        'model_catalog': ui['fixture']['catalog']['items'],
    }
    ui['fixture']['status']['profiles']['profiles'] = ui['fixture']['status']['profiles']['profiles'][:1]
    page = ui["page"]
    page.goto(ui["url"] + "/onboarding")
    page.wait_for_selector('#quick-start-btn:not([hidden])')
    assert rail_shows_its_steps(page)
    capture(page, "accounts-connected")
    page.click('#quick-start-btn')
    past_quick_steps(page)  # Review & start passes Consciousness and Skills where offered, then Summary
    page.wait_for_selector('.summary-card')
    assert "gpt-test" in page.locator('.summary-card').inner_text()
    page.locator('[data-summary-assignments] > summary').press('Enter')
    reviewers = page.locator('.summary-kv').filter(has=page.get_by_text('Reviewers', exact=True))
    assert "codex=gpt-test" in reviewers.inner_text()
    page.get_by_text('English, the source text; no language chosen yet.', exact=True).wait_for()
    capture(page, "summary-quick")
    page.click('#next-btn')
    page.wait_for_url(ui["url"] + "/")
    writes = [body for path, body in ui["posts"] if path == '/api/onboarding/complete']
    assert len(writes) == 1
    assert writes[0]["OPENROUTER_API_KEY"] == ""
    assert writes[0]["OUROBOROS_MODEL"] == 'claudexor::codex=gpt-test'
    # The reviewers are the catalog rows marked Reviewer; no lane is sent or kept.
    assert [row.get("review_eligible") for row in writes[0]["OUROBOROS_SUBAGENTS"]["items"]] == [True]
    assert not any(path == '/api/settings' for path, _ in ui["posts"])
    saved = onboarding.saved()
    assert saved['OUROBOROS_MODEL'] == writes[0]['OUROBOROS_MODEL']
    catalog = saved['OUROBOROS_SUBAGENTS']
    catalog = json.loads(catalog) if isinstance(catalog, str) else catalog
    posted = writes[0]["OUROBOROS_SUBAGENTS"]["items"]
    # The visible rows are saved as shown (the subscription preset may only append its own).
    assert [(row['subagent_id'], row.get('review_eligible')) for row in catalog['items'][:len(posted)]] == [('codex', True)]
    assert 'OUROBOROS_REVIEWER_SLOTS' not in saved
    assert not saved['OPENAI_API_KEY'] and not saved['OPENROUTER_API_KEY']
    assert onboarding.calls['supervisor'] == 1


@pytest.mark.parametrize("source, filename, expected_source, artifact", [
    (r"W:\fixture\direct.gguf", "quant/previous.gguf", r"W:\fixture\direct.gguf", "direct.gguf"),
    ("fixture-labs/Local-GGUF", "quant/repository.gguf", "fixture-labs/Local-GGUF / quant/repository.gguf", "repository.gguf"),
], ids=["direct-Windows-file", "repository-file"])
def test_summary_local_artifact_and_late_review_pool_preserve_the_draft(subscription_ui, source, filename, expected_source, artifact):
    from playwright.sync_api import expect

    ui = subscription_ui
    page = ui["page"]
    legacy = "https://legacy.example.invalid/v1"
    ui["bootstrap"]["initialState"].update(
        localSource=source, localFilename=filename, localRoutingMode="all", legacyCompatibleBaseUrl=legacy,
        openaiKey=ui["bootstrap"]["secretPlaceholder"], compatibleBaseUrl="https://dedicated.example.invalid/v1",
    )
    page.route("**/*", lambda route: route.fallback() if route.request.url.startswith(ui["url"] + "/") else route.abort())
    page.goto(ui["url"] + "/onboarding")
    page.wait_for_selector("#quick-start-btn:not([hidden])")
    walk(page, "accounts", "budget")
    preview_path = "**/api/onboarding/subagents/preview"
    held = []
    page.route(preview_path, lambda route: held.append(route))
    with page.expect_request(preview_path) as asked:
        page.click("#next-btn")
    page.wait_for_selector(".summary-card")
    summary = page.locator(".summary-card")

    def row(label):
        return summary.locator(".summary-kv").filter(has=page.get_by_text(label, exact=True)).locator("span")

    expect(row("Local source")).to_have_text(expected_source)
    expect(row("Main model")).to_have_text(f"Local · {artifact}")
    assert row("OpenAI").inner_text().startswith(f"configured for the legacy address {legacy}")
    assert "dedicated.example" not in row("OpenAI").inner_text()
    details = summary.locator("[data-summary-assignments]")
    caption = details.locator(":scope > summary")
    warning = page.locator("[data-review-pool-warning]")
    expect(warning).to_be_hidden()
    assert not details.evaluate("node => node.open")
    page.locator("#ui-language-select").select_option("__other__")
    language = page.locator("#ui-language-other")
    language.fill("pt-BR")
    language.press("Home")
    original = language.element_handle()
    caret = language.evaluate("node => node.selectionStart")

    def preview(request, *, packet, target):
        """Answers every held preview once `request`, the one the step asked for, is among them."""
        reply = copy.deepcopy(ui["fixture"]["preview"])
        reply["available_subagents"] = {"enabled": True, "items": [{
            "subagent_id": "fixture-reviewer", "review_eligible": True, "delivery": "packet" if packet else "native",
            "route": {"kind": "api_model", "target_id": target}, "recommended_use": "Fixture review.",
        }]}
        held_route(page, lambda: held, request)
        for route in held:
            route.fulfill(json=reply)
        held.clear()

    preview(asked.value, packet=True, target="openai::fixture-packet")
    expect(warning).to_be_visible()
    expect(warning).to_contain_text("Every reviewer is a Packet row")
    assert details.evaluate("node => node.open")
    assert original.evaluate("node => node === document.activeElement && node.isConnected")
    assert language.input_value() == "pt-BR" and language.evaluate("node => node.selectionStart") == caret
    expect(row("Safety Supervisor")).to_contain_text(f"Uses Light · Local · {artifact}")
    expect(row("Vision")).to_contain_text(f"Uses Main · Local · {artifact}")
    capture(page, f"summary-{artifact}-warning")

    # New ordinary status evidence asks for another preview while Summary remains mounted.
    def new_status(label):
        harness = ui["fixture"]["status"]["harnesses"][0]
        harness["models_error"] = label
        with page.expect_request(preview_path) as asked:
            _refresh_changed_inventory(page)
        return asked.value

    caption.press("Enter")
    assert not details.evaluate("node => node.open")
    preview(new_status("Fixture catalog changed"), packet=True, target="openai::fixture-fresh-packet")
    expect(row("Reviewers")).to_contain_text("fixture-fresh-packet", use_inner_text=False)
    assert not details.evaluate("node => node.open")
    expect(caption).to_be_focused()
    caption.press("Enter")
    assert details.evaluate("node => node.open")
    preview(new_status(""), packet=False, target="openai::fixture-reader")
    expect(warning).to_be_hidden()
    expect(row("Reviewers")).to_contain_text("fixture-reader")
    assert details.evaluate("node => node.open")
    expect(caption).to_be_focused()
    capture(page, f"summary-{artifact}-fresh-pool")

    language.press("Enter")  # Stage, do not save yet.
    assert not any(path == "/api/ui/i18n/language" for path, _ in ui["posts"])
    page.locator("#next-btn").press("Enter")
    page.wait_for_url(ui["url"] + "/")
    (writes,) = [body for path, body in ui["posts"] if path == "/api/onboarding/complete"]
    assert (writes["LOCAL_MODEL_SOURCE"], writes["LOCAL_MODEL_FILENAME"]) == (source, filename)
    assert [path for path, _ in ui["posts"] if path not in {"/api/onboarding/subagents/preview"}] == [
        "/api/onboarding/complete", "/api/ui/i18n/language",
    ]


@pytest.mark.parametrize("credential_harness, expected", [("codex", True), ("claude", False)])
def test_quick_start_requires_a_model_source_for_the_connected_harness(subscription_ui, credential_harness, expected):
    ui, page = subscription_ui, subscription_ui["page"]
    ui["fixture"]["catalog"]["model_sources"] = [
        {"id": "opaque-source", "label": "Managed models", "credentialHarness": credential_harness},
    ]
    with page.expect_response("**/api/model-catalog?view=sources"):
        page.goto(ui["url"] + "/onboarding")
    page.wait_for_function(
        "expected => document.querySelector('#quick-start-btn').hidden !== expected", arg=expected)
    assert page.locator("#quick-start-btn").is_visible() is expected


def test_proposal_for_other_roles_keeps_the_mounted_vision_draft(subscription_ui):
    ui = subscription_ui
    page = ui['page']
    path = '**/api/onboarding/subagents/preview'
    phase = 'initial'
    held = []

    perverse = set()

    def respond(route):
        body = copy.deepcopy(ui['fixture']['preview'])
        if phase == 'hold':
            held.append(route)
            return
        if phase in ('fresh', 'current'):
            proposed_light = 'gpt-current' if phase == 'current' else 'gpt-lighter'
            proposals = {'OUROBOROS_MODEL': 'claudexor::codex=gpt-fresh',
                         'OUROBOROS_MODEL_LIGHT': f'claudexor::codex={proposed_light}'}
            # The real server proposes nothing for a slot the request already sets. The first answer
            # of a phase is deliberately contrary so the wizard asks once for the held draft; every
            # later answer of that phase converges on the roles the request actually names.
            if phase not in perverse:
                perverse.add(phase)
                proposals['OUROBOROS_MODEL_VISION'] = 'claudexor::codex=not-the-owner'
            body['model_settings'] = proposals
            body['available_subagents']['items'][0]['recommended_use'] = f'{phase} reviewer'
        # A held read answers for the submitted model fields, with no proposals (nor snapshot model maps).
        if route.request.post_data_json.get('propose_models') == []:
            body['model_settings'] = {}
        route.fulfill(json=body)

    def discover(model):
        ui['fixture']['status']['harnesses'][0]['models'].append({'id': model})
        _refresh_changed_inventory(page)

    def wait_for_roster(label):
        page.wait_for_function("label => [...document.querySelectorAll('input, textarea')].some(node => node.value === label)", arg=label)

    page.route(path, respond)
    page.goto(ui['url'] + '/onboarding')
    page.wait_for_selector('#quick-start-btn:not([hidden])')
    page.click('#next-btn')
    main = page.locator('[data-model-role="main"] [data-model-role-model]')
    light = page.locator('[data-model-role="light"] [data-model-role-model]')
    vision = page.locator('[data-model-role="vision"] [data-model-role-model]')
    page.wait_for_function("document.querySelector('[data-model-role=light] input[data-model-chooser]')?.value === 'gpt-test'")
    page.click('[data-model-add]')
    assert light.input_value() == 'gpt-test', 'editing the fallback list alone is not a new proposal'
    vision.fill('vision-owner-123')
    before = vision.evaluate("node => { window.visionBefore = node; node.setSelectionRange(7, 12, 'backward'); "
                             "return [node.value, node.selectionStart, node.selectionEnd, node.selectionDirection]; }")
    assert before == ['vision-owner-123', 7, 12, 'backward']
    assert vision.evaluate('node => document.activeElement === node')
    capture(page, 'vision-before-late-proposal')

    with page.expect_response(lambda response: response.url.endswith('/subagents/preview')) as received:
        phase = 'fresh'
        discover('gpt-lighter')
    payload = received.value.request.post_data_json
    # The visibly refreshed roster tells us the actual wizard consumed the response, including on controls
    # where policy suppresses adopting the proposed roles.
    wait_for_roster('fresh reviewer')
    after = vision.evaluate("node => ({ value: node.value, selection: [node.selectionStart, node.selectionEnd, node.selectionDirection], "
                            "same: node === window.visionBefore, focused: document.activeElement === node })")
    observations = {'before': before, 'after': after, 'main': main.input_value(), 'light': light.input_value(),
                    'draft_vision': payload['OUROBOROS_MODEL_VISION'],
                    'fallback_rows': page.locator('[data-model-role-group="fallback"] [data-model-role]').count()}
    print('WIZARD_PROPOSAL', json.dumps(observations, sort_keys=True))
    capture(page, 'vision-after-late-proposal')
    assert observations == {'before': before, 'after': {'value': before[0], 'selection': before[1:], 'same': True, 'focused': True},
                            'main': 'gpt-fresh', 'light': 'gpt-lighter', 'draft_vision': 'claudexor::codex=vision-owner-123',
                            'fallback_rows': 1}
    assert page.locator('[data-model-role="safety"] [data-model-role-model]').get_attribute('placeholder').endswith('gpt-lighter')
    assert page.locator('[data-model-role="consciousness"] [data-model-role-model]').get_attribute('placeholder').endswith('gpt-fresh')

    # This time the response was compiled before the next keystroke. Retire it, then get a new preview for
    # the edited draft, without a click or a wait for another status change.
    with page.expect_request(lambda request: request.url.endswith('/subagents/preview')) as asked:
        phase = 'hold'
        discover('gpt-current')
    held_route(page, lambda: held, asked.value)  # the request is held when the person types
    page.keyboard.type('x')  # replace the still-selected substring
    assert len(held) == 1
    stale = copy.deepcopy(ui['fixture']['preview'])
    stale['model_settings']['OUROBOROS_MODEL_LIGHT'] = 'claudexor::codex=not-current'
    stale['available_subagents']['items'][0]['recommended_use'] = 'stale reviewer'
    with page.expect_request(lambda request: request.url.endswith('/subagents/preview')) as retried:
        phase = 'current'
        held[0].fulfill(json=stale)
    assert retried.value.post_data_json['OUROBOROS_MODEL_VISION'] == 'claudexor::codex=vision-x-123'
    wait_for_roster('current reviewer')
    assert light.input_value() == 'gpt-current'
    assert vision.input_value() == 'vision-x-123'
    assert vision.evaluate('node => node === window.visionBefore && node === document.activeElement')


def test_model_roles_pin_context_fallback_and_manual_draft_survive_preview(subscription_ui, onboarding, tmp_path, monkeypatch):
    from playwright.sync_api import expect

    from ouroboros import capability_evidence as ce
    from ouroboros.llm import LLMClient
    from ouroboros.provider_models import provider_for_model
    from ouroboros.response_limits import response_limit_preview
    from ouroboros.settings_setup_contract import TIERS_READ_FIELD

    ui = subscription_ui
    page = ui["page"]
    tiers = 'OUROBOROS_MODEL_PROCESSING_PREFERENCES'
    # Light's saved Fast as the real bootstrap reads it (`_live_setup`): the map, and the tier read Start binds.
    monkeypatch.delenv(tiers, raising=False)
    onboarding.settings_path.write_text(json.dumps({tiers: {'light': 'fast'}}), encoding='utf-8')
    read = _setup_state(onboarding)
    assert read['modelProcessingPreferences']['light'] == 'fast'
    ui['bootstrap']['initialState'].update({key: read[key] for key in ('modelProcessingPreferences', TIERS_READ_FIELD)})
    partial_work_catalog = False
    def catalog(source, profile=None, **_kw):
        profile = profile or "personal"
        row = ui["fixture"]["catalog"]["items"][0]
        maximum = 500000 if profile == "work" else row["max_context_window"]
        model = {"id": row["id"], "maxOutputTokens": 8192 if profile == "work" else 4096}
        if not partial_work_catalog or profile != "work":
            model["maxContextWindow"] = maximum
        return {"source": source, "credentialProfileId": profile, "accountFingerprint": f"identity-{profile}",
                "observedAt": ce.utc_now_iso(), "provenance": "fixture", "models": [model]}
    monkeypatch.setattr(LLMClient, "claudexor_model_catalog", staticmethod(catalog))
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    # Discovery stores windows; each passive preview binds them through a fresh local catalog read.
    for profile in ("personal", "work"):
        ce.probe(tmp_path, provider="claudexor", model="claudexor::codex=gpt-test", base_url="",
                 options={"source_id": "codex", "credential_profile_id": profile})
    partial_work_catalog = True  # The current read identifies the work account but no longer lists its window.
    before = ce._store_path(tmp_path).read_bytes()
    def preview(query):
        model = query["model"][0]
        return response_limit_preview(tmp_path, {"model": model, "provider": provider_for_model(model), "base_url": "",
            "use_local": query["local"] == ["true"]}, account=query.get("account", [""])[0], settings=ui["settings"],
            role=query["role"][0], window=int(query["window"][0]),
            window_from=query.get("window_from", [""])[0], window_account=query.get("window_account", [""])[0])
    ui["backend"]["response_preview"] = preview
    page.goto(ui["url"] + "/onboarding")
    page.wait_for_selector('#quick-start-btn:not([hidden])')
    page.click('#next-btn')
    page.wait_for_selector('[data-model-role="main"]')
    main = page.locator('[data-model-role="main"]')
    light = page.locator('[data-model-role="light"]')
    vision = page.locator('[data-model-role="vision"]')
    main_note = main.locator('[data-model-context-note]')
    light_note = light.locator('[data-model-context-note]')
    light_account = light.locator('[data-model-role-account]')
    main.locator('[data-model-role-account]').select_option('personal')
    light_account.select_option('personal')
    main.locator('.model-role-details > summary').click()
    light.locator('.model-role-details > summary').click()
    expect(light_note).to_contain_text('Window 872k tokens (from the server)')
    held_preview = []
    preview_pattern = '**/api/settings?*account=work&role=light&*'
    def window_draft(request):
        query = parse_qs(urlparse(request.url).query, keep_blank_values=True)
        return tuple(query[key][0] for key in ('model', 'window', 'window_from', 'window_account'))
    page.route(preview_pattern, lambda route: held_preview.append(route))
    with page.expect_request(preview_pattern) as explicit:
        light_account.select_option('work')
    held_route(page, lambda: held_preview, explicit.value, 'GET')
    expect(light_note).to_have_text('Context limit not known for this route.')
    expect(light.locator('[data-response-note]')).to_have_text('Reading…')
    expect(light_account).to_have_value('work')
    assert window_draft(explicit.value) == ('claudexor::codex=gpt-test', '0', '', '')
    capture_window_themes(page, 'setup-light-window-reading', light)
    for pending in held_preview:
        pending.fulfill(status=503, json={'error': 'The window preview could not be read.'})
    expect(light.locator('[data-response-note]')).to_contain_text('The window preview could not be read.')
    expect(light_note).to_have_text('Context limit not known for this route.')
    expect(light_account).to_have_value('work')
    capture_window_themes(page, 'setup-light-window-unavailable', light)
    page.unroute(preview_pattern)
    light_account.select_option('personal')
    expect(light_note).to_contain_text('Window 872k tokens (from the server)')
    light_account.select_option('work')
    expect(light_note).to_contain_text('Window 500k tokens (from the server)')
    expect(main_note).to_contain_text('Window 872k tokens (from the server)')
    assert '872k' not in light_note.inner_text() and '500k' not in main_note.inner_text()
    main.locator('[data-model-role-context]').fill('1000000')
    expect(main_note).to_contain_text('Window 1M tokens (set in Settings)')
    # The fixture chose Light explicitly. Vision has no model of its own and follows the draft Main on a different pin.
    with page.expect_request('**/api/settings?*account=work&role=vision&*') as inherited:
        vision.locator('[data-model-role-account]').select_option('work')
    assert window_draft(inherited.value) == ('claudexor::codex=gpt-test', '1000000', 'main', 'personal')
    vision.locator('.model-role-details > summary').click()
    vision_note = vision.locator('[data-model-context-note]')
    expect(vision_note).to_contain_text('Window 500k tokens (from the server)')
    expect(vision_note).to_contain_text('Main is set to 1M; this account has a smaller confirmed window')
    expect(vision.locator('[data-model-role-context]')).to_have_value('')
    expect(light_note).to_contain_text('Window 500k tokens (from the server)')
    expect(light_note).not_to_contain_text('Main is set to')
    vision_note.evaluate("el => el.scrollIntoView({block: 'center'})")
    capture(page, 'setup-vision-inherited-window')
    capture_window_themes(page, 'setup-vision-inherited-window', vision_note)
    vision_context = vision.locator('[data-model-role-context]')
    vision_context.fill('700000')
    expect(vision_note).to_contain_text('Window 700k tokens (set in Settings)')
    capture_window_themes(page, 'setup-vision-own-window', vision_note)
    vision_context.fill('0')  # Restore the draft the rest of the original test exercises.
    page.click('[data-model-add]')
    fallback = page.locator('[data-model-role-group="fallback"]')
    fallback.locator('[data-model-role-source]').select_option('subscription:codex')
    fallback.locator('[data-model-role-model]').fill('first')
    fallback.locator('[data-model-role-account]').select_option('work')
    page.click('[data-model-add]')
    fallback.locator('[data-model-role-model]').last.fill('openai::second')
    fallback.locator('[data-model-up]').last.click()
    main.locator('[data-model-role-model]').fill('owner-model')
    page.evaluate('window.scrollTo(0, 0)')
    capture(page, "models-desktop")
    # A reviewer is a catalog row marked Reviewer, edited where the row is.
    page.locator('[data-collapse="subagents"] > summary').click()
    reviewer = page.locator('[data-subagent-row]').first
    assert reviewer.locator('[data-subagent-field="review_eligible"]').is_checked()
    assert page.locator('[data-review-pool-count]').inner_text() == 'Reviewers: 1'
    default_effort = reviewer.locator('[data-subagent-field="effort"] option[value=""]')
    assert default_effort.inner_text() == 'Auto (reviews at the top of the chat range)'
    reviewer.locator('[data-subagent-field="effort"]').select_option('high')
    assert reviewer.locator('[data-subagent-field="effort"]').input_value() == 'high'
    reviewer.scroll_into_view_if_needed()
    capture(page, "reviewer-row-editable")
    page.click('#next-btn')
    assert page.locator('[data-reviewers-note]').inner_text().startswith('Reviewers: 1 — the rows marked Reviewer')
    capture(page, "review-editable")
    page.click('#next-btn')
    if "consciousness" in step_order(page):
        page.wait_for_selector('[data-consciousness-step]')
        capture(page, "consciousness-subscription")
        page.click('#next-btn')
    if "skills" in step_order(page):
        page.wait_for_selector('[data-starter-skills="step"]')
        page.click('#next-btn')
    page.wait_for_selector('[data-collapse="api-budget"]')
    assert not page.locator('[data-collapse="api-budget"]').evaluate('(el) => el.open')
    capture(page, "budget-subscription")
    page.click('#next-btn')
    page.wait_for_selector('.summary-card')
    page.wait_for_function("() => !document.querySelector('.wizard-error').textContent")
    summary = page.locator('.summary-card')
    assert 'Codex · owner-model · Account: personal' in summary.inner_text(), "Main among the choices: source, model, pinned account"
    assert '1,000,000 tokens, set by you' not in summary.inner_text(), "the whole assignments wait behind their disclosure"
    summary.locator('[data-summary-assignments] > summary').click()
    assert '1,000,000 tokens, set by you' in summary.inner_text()
    safety = summary.locator('.summary-kv').filter(has=page.get_by_text('Safety Supervisor', exact=True))
    assert 'Uses Light · Codex · gpt-test · Account: work · Processing: Fast' in safety.inner_text()
    vision_summary = summary.locator('.summary-kv').filter(has=page.get_by_text('Vision', exact=True))
    assert 'Uses Main' in vision_summary.inner_text()
    assert 'Account: work' in vision_summary.inner_text()
    reviewers = summary.locator('.summary-kv').filter(has=page.get_by_text('Reviewers', exact=True))
    assert 'codex=gpt-test · Computer: This computer · Auto rotation · Effort: high' in reviewers.inner_text()
    capture(page, "summary-manual")
    page.click('#next-btn')
    page.wait_for_url(ui["url"] + "/")
    body = [body for path, body in ui["posts"] if path == '/api/onboarding/complete'][0]
    assert body['OUROBOROS_MODEL'] == 'claudexor::codex=owner-model'
    assert body['OUROBOROS_MODEL_LIGHT'] == 'claudexor::codex=gpt-test'
    assert body['OUROBOROS_MODEL_VISION'] == ''
    assert body['OUROBOROS_MODEL_ACCOUNTS']['main'] == 'personal'
    assert body['OUROBOROS_MODEL_ACCOUNTS']['light'] == 'work'
    assert body['OUROBOROS_MODEL_ACCOUNTS']['vision'] == 'work'
    assert body['OUROBOROS_MODEL_ACCOUNTS']['fallback'] == ['', 'work']
    windows = body['OUROBOROS_MODEL_CONTEXT_WINDOWS']
    assert [windows.get(role, 0) for role in ('main', 'light', 'vision')] == [1000000, 0, 0]
    # Moving untiered fallback rows and editing windows are not tier choices: Start and preview send only the read.
    assert tiers not in body and body[TIERS_READ_FIELD] == read[TIERS_READ_FIELD]
    previews = [sent for path, sent in ui['posts'] if path == '/api/onboarding/subagents/preview']
    assert previews and all(tiers not in sent and sent[TIERS_READ_FIELD] == read[TIERS_READ_FIELD] for sent in previews)
    assert body['OUROBOROS_MODEL_FALLBACKS'] == 'openai::second, claudexor::codex=first'
    (row,) = body['OUROBOROS_SUBAGENTS']['items']
    assert (row['subagent_id'], row['review_eligible'], row['effort']) == ('codex', True, 'high')
    assert ce._store_path(tmp_path).read_bytes() == before


def test_settings_accounts_and_model_roles_use_the_same_compact_components(subscription_ui):
    from tests.settings_browser_helpers import open_settings
    ui = subscription_ui
    page = ui['page']
    page.goto(ui['url'] + '/#settings')
    # Subscription accounts live on Accounts and keys, never on Agents.
    accounts = open_settings(page, 'accounts')
    accounts.locator('[data-open-path^="accounts/"]').first.wait_for(state='visible')
    assert open_settings(page, 'agents').locator('#harness-accounts-groups, [data-open-path^="accounts/"]').count() == 0
    role = open_settings(page, 'models/role/main')
    main = role.locator('[data-model-role="main"]')
    main.locator('[data-model-role-model]').wait_for(state='visible')
    main.locator('[data-model-role-account]').select_option('work')
    controls = main.locator('.model-role-controls input, .model-role-controls select:not([data-model-role-source]), .model-role-controls [data-source-picker]')
    shapes = controls.evaluate_all("""(els) => els.filter((el) => !el.hidden && el.getClientRects().length).map((el) => ({
        font: getComputedStyle(el).fontSize, height: Math.round(el.getBoundingClientRect().height) }))""")
    assert len(shapes) >= 3, shapes  # source, model and account at least
    assert {shape['font'] for shape in shapes} == {'14px'}, shapes
    assert max(s['height'] for s in shapes) - min(s['height'] for s in shapes) <= 2, shapes
    capture(page, 'settings-models-desktop')
    page.set_viewport_size({'width': 390, 'height': 844})
    wait_drawer_closed(page)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    capture(page, 'settings-models-narrow')


def test_cursor_only_does_not_claim_model_access_and_api_only_finishes(subscription_ui):
    ui = subscription_ui
    ui['fixture']['status']['profiles']['profiles'] = [{
        'profile': {'profile_id': 'cursor-only', 'harness_id': 'cursor', 'enabled': True},
        'status': {'verification': 'passed'},
    }]
    page = ui['page']
    page.goto(ui['url'] + '/onboarding')
    page.wait_for_function("() => document.querySelector('[data-agent-family=cursor]').textContent.includes('Signed in')")
    assert page.locator('#quick-start-btn').is_hidden()
    assert page.locator('#next-btn').is_disabled()
    page.wait_for_function("() => document.querySelector('.wizard-error').textContent.startsWith('Cursor can run agents; Ouroboros itself still needs a model.')")
    assert 'still needs' not in page.locator('#agents-outcome').inner_text()
    # Removing the optional agent gives the API-only path the same five steps.
    ui['fixture']['status']['profiles']['profiles'] = []
    ui['errors'].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload()
    page.locator('[data-collapse="api-access"] > summary').click()
    page.locator('#openai-key').fill('fixture-api-credential')
    page.click('#next-btn')
    page.wait_for_selector('#main-model')
    assert page.locator('#main-model').input_value()
    walk(page, 'models', 'summary')
    page.wait_for_selector('.summary-card')
    assert 'no API key' not in page.locator('.summary-card').inner_text()
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    body = [body for path, body in ui['posts'] if path == '/api/onboarding/complete'][0]
    assert body['OPENAI_API_KEY'] == 'fixture-api-credential'
    assert body['OUROBOROS_MODEL'].startswith('openai::')
    assert not body['subscriptionsConnected']


@pytest.mark.parametrize('sources_read', [True, False])
def test_an_agent_only_subscription_reads_what_it_runs_and_retry_stays_wherever_it_can_help(subscription_ui, sources_read):
    """Only agent subscriptions connected. Once the engine has named its model sources and none of them is connected,
    the reason beside Continue says what the subscriptions can run and what Ouroboros itself still needs; a healthy
    read leaves discovery nothing to retry, so there is no Retry and no "Optional" on the way forward. Retry stays
    wherever it can help: while the source list is unread, after a later read fails, and once a key makes the
    button the catalog's manual refresh again."""
    ui, page = subscription_ui, subscription_ui['page']
    ui['fixture']['status']['profiles']['profiles'] = [{
        'profile': {'profile_id': f'{harness}-only', 'harness_id': harness, 'enabled': True},
        'status': {'verification': 'passed'},
    } for harness in ('claude', 'cursor')]
    if not sources_read:
        ui['backend'].update(catalog_status=500, catalog_response={'error': 'Raw model service unavailable.'})
    page.goto(ui['url'] + '/onboarding')
    page.wait_for_function("() => document.querySelector('[data-agent-family=cursor]').textContent.includes('Signed in')")
    reason = page.locator('.wizard-error')
    retry = page.locator('#onboarding-access-retry')
    optional = page.locator('[data-collapse="api-access"] > summary .selection-badge')
    if not sources_read:
        page.wait_for_function("() => document.querySelector('#onboarding-access-note').textContent.includes('Raw model service unavailable')")
        assert reason.inner_text().startswith('Could not confirm that a connected account can run')
        assert 'Retry model discovery' in reason.inner_text() and retry.is_visible()
        assert optional.is_visible() and optional.inner_text() == 'Optional'
        assert page.locator('#next-btn').is_disabled()
        return
    page.wait_for_function("() => document.querySelector('.wizard-error').textContent.includes('still needs a model')")
    text = reason.inner_text()
    assert text == ('Claude Code and Cursor can run agents; Ouroboros itself still needs a model. '
                    'Connect Codex, add an API key, or choose a local model.')
    assert retry.is_hidden() and optional.is_hidden()
    assert page.locator('#next-btn').is_disabled() and page.locator('#quick-start-btn').is_hidden()
    capture(page, 'agent-only-sources-read')
    # A later read that fails is named, and named failures keep their Retry.
    ui['backend'].update(catalog_status=500, catalog_response={'error': 'Raw model service unavailable.'})
    ui['fixture']['status']['profiles']['profiles'].pop()  # Cursor disconnects: the connected set changes, the catalog is read again
    _refresh_changed_inventory(page)
    page.wait_for_function("() => document.querySelector('#onboarding-access-note').textContent.includes('Raw model service unavailable')"
                           " && document.querySelector('.wizard-error').textContent.trim().startsWith('Claude Code can run agents;')")
    assert retry.is_visible() and reason.inner_text().startswith('Claude Code can run agents;')
    ui['backend'].pop('catalog_status'), ui['backend'].pop('catalog_response')
    with page.expect_response('**/api/onboarding/model-catalog'):
        retry.click()
    page.wait_for_function("() => document.querySelector('#onboarding-access-retry').hidden")
    # A key is another way to Main: Continue opens, and the button is the catalog's manual refresh again.
    page.locator('[data-collapse="api-access"] > summary').click()
    page.locator('#openai-key').fill('fixture-api-credential')
    page.wait_for_selector('#next-btn:not([disabled])')
    assert retry.is_visible() and reason.inner_text() == ''
    assert optional.is_visible() and optional.inner_text() == 'Configured', 'the badge follows what is entered'
    assert not any(path == '/api/onboarding/complete' for path, _ in ui['posts'])


@pytest.mark.parametrize('edit_after_recovery', [False, True, 'main'])
def test_failed_preview_allows_manual_main_and_visible_reviewer_recovery_before_save(subscription_ui, onboarding, edit_after_recovery):
    ui, page = subscription_ui, subscription_ui['page']
    ui['backend'].update(preview_client=onboarding.client, client=onboarding.client)
    onboarding.calls['snapshot_payload'] = {
        **LIVE_SNAPSHOT,
        'harnesses': [{**LIVE_SNAPSHOT['harnesses'][1], 'models': []}],
        'profiles': {'profiles': [_profile('codex', 'personal')], 'harnessAccounts': [],
                     'accountPools': [_pool('codex', {'kind': 'profile', 'profileId': 'personal'})]},
        'model_catalog': ui['fixture']['catalog']['items'],
    }
    page.goto(ui['url'] + '/onboarding')
    page.wait_for_selector('#next-btn:not([disabled])')
    page.wait_for_function("() => document.querySelector('#onboarding-access-note').textContent.includes('listed no models')")
    assert not any(path == '/api/onboarding/complete' for path, _ in ui['posts'])
    page.set_viewport_size({'width': 390, 'height': 844})
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    capture(page, 'accounts-preview-failure-narrow')
    page.set_viewport_size({'width': 1360, 'height': 900})
    page.click('#next-btn')
    main = page.locator('[data-model-role="main"]')
    assert main.locator('[data-model-role-model]').input_value() == ''
    assert page.locator('#next-btn').is_disabled()
    main.locator('[data-model-role-source]').select_option('subscription:codex')
    main.locator('[data-model-role-model]').fill('owner-main')
    main.locator('[data-model-role-account]').select_option('personal')
    walk(page, 'models', 'summary')
    page.wait_for_selector('.summary-card')
    page.wait_for_selector('#skip-presets-btn:not([hidden])')
    assert page.locator('#skip-presets-btn').text_content().strip() == 'Skip agent defaults'
    page.click('#skip-presets-btn')
    page.wait_for_function("() => document.querySelector('[data-recovery-note]')?.textContent.includes('Skipping kept the assigned reviewers if there was a saved list')")
    assert not any(path == '/api/onboarding/complete' for path, _ in ui['posts']), 'Recovery is a preview, not a write'
    assert not onboarding.settings_path.exists()
    reviewers = page.locator('.summary-kv').filter(has=page.get_by_text('Reviewers', exact=True))
    assert 'claudexor::codex=owner-main · Computer: This computer · Account: personal' in reviewers.inner_text()
    capture(page, 'manual-main-reviewer-recovery')
    if edit_after_recovery == 'main':
        walk(page, 'summary', 'models')
        page.locator('[data-model-role="main"] [data-model-role-model]').fill('new-main')
        walk(page, 'models', 'summary')
        page.wait_for_selector('#skip-presets-btn:not([hidden])')
        assert page.locator('#next-btn').is_enabled()
        assert 'Main changed; reviewers keep the assignments shown above' in page.locator('[data-recovery-note]').inner_text()
        assert 'owner-main' in reviewers.inner_text() and 'new-main' not in reviewers.inner_text()
    elif edit_after_recovery:
        # The reviewers are rows of the Models step's catalog: edit one there.
        walk(page, 'summary', 'models')
        page.locator('[data-collapse="subagents"] > summary').click()
        first = page.locator('[data-subagent-row]').filter(has=page.locator('[data-subagent-field="review_eligible"]:checked')).first
        assert first.count() == 1
        first.locator('[data-subagent-field="model"]').fill('owner-deep')
        walk(page, 'models', 'summary')
        page.wait_for_function("() => !document.querySelector('.wizard-error').textContent")
        assert 'claudexor::codex=owner-deep' in reviewers.inner_text()
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    bodies = [body for path, body in ui['posts'] if path == '/api/onboarding/complete']
    assert len(bodies) == 1 and bodies[0]['skipSubscriptionPresets'] is True
    assert bodies[0]['OUROBOROS_MODEL'] == ('claudexor::codex=new-main' if edit_after_recovery == 'main' else 'claudexor::codex=owner-main')
    saved = onboarding.saved()
    catalog = saved['OUROBOROS_SUBAGENTS']
    catalog = json.loads(catalog) if isinstance(catalog, str) else catalog
    marked = [row for row in catalog['items'] if row.get('review_eligible') is True]
    assert marked == [row for row in bodies[0]['OUROBOROS_SUBAGENTS']['items'] if row.get('review_eligible') is True]
    assert 'OUROBOROS_REVIEWER_SLOTS' not in saved
    assert onboarding.calls['supervisor'] == 1
    assert marked, 'Skip agent defaults kept the reviewers: none were dropped'
    for index, row in enumerate(marked):
        expected = 'owner-deep' if edit_after_recovery is True and index == 0 else 'owner-main'
        assert row['route'] == {'kind': 'api_model', 'target_id': f'claudexor::codex={expected}',
                                'credential_profile_id': 'personal'}


def test_failed_main_reviewer_recovery_does_not_latch_finish(subscription_ui):
    # A refused recovery preview must leave the wizard on its ordinary path:
    # the packaged setup window has no reload, so the owner needs both the
    # normal Finish and a working Skip agent defaults retry after the backend refuses once.
    ui, page = subscription_ui, subscription_ui['page']
    ui['backend'].update(preview_error='Agent model discovery unavailable.',
                         recovery_error='A Main account pin requires a managed model source.')
    page.goto(ui['url'] + '/onboarding')
    page.wait_for_selector('#next-btn:not([disabled])')
    page.click('#next-btn')
    main = page.locator('[data-model-role="main"]')
    main.locator('[data-model-role-source]').select_option('subscription:codex')
    main.locator('[data-model-role-model]').fill('owner-main')
    walk(page, 'models', 'summary')
    page.wait_for_selector('#skip-presets-btn:not([hidden])')
    page.click('#skip-presets-btn')
    page.wait_for_function("() => document.querySelector('.wizard-error').textContent.includes('managed model source')")
    page.wait_for_selector('#skip-presets-btn:not([hidden])')
    page.click('#next-btn')
    page.wait_for_function("() => document.querySelector('.wizard-error').textContent")
    assert 'Skip agent defaults to prepare' not in page.locator('.wizard-error').inner_text()
    assert not any(path == '/api/onboarding/complete' for path, _ in ui['posts'])
    ui['backend'].pop('recovery_error')
    page.click('#skip-presets-btn')
    page.wait_for_function("() => document.querySelector('[data-recovery-note]')?.textContent.includes('Skipping kept the assigned reviewers if there was a saved list')")
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    bodies = [body for path, body in ui['posts'] if path == '/api/onboarding/complete']
    assert len(bodies) == 1 and bodies[0]['skipSubscriptionPresets'] is True
    assert bodies[0]['OUROBOROS_MODEL'] == 'claudexor::codex=owner-main'


@pytest.mark.parametrize('http_status', [200, 500])
def test_accounts_catalog_failure_is_visible_and_retry_keeps_the_draft(subscription_ui, http_status):
    ui, page = subscription_ui, subscription_ui['page']
    ui['backend'].update(preview_error='Agent model discovery unavailable.', catalog_status=http_status,
                         catalog_response={'error': 'Raw model service unavailable.'})
    page.goto(ui['url'] + '/onboarding')
    page.wait_for_function("() => document.querySelector('#onboarding-access-note').textContent.includes('Raw model service unavailable')")
    assert page.locator('#next-btn').is_disabled()
    # The note offers only what the buttons allow: with Continue disabled, a Retry alone.
    page.wait_for_function("() => document.querySelector('#onboarding-access-note').textContent.trim()"
                           ".endsWith('Agent model discovery unavailable. Retry.')")
    assert 'or Continue' not in page.locator('#onboarding-access-note').inner_text()
    page.locator('[data-collapse="api-access"] > summary').click()
    page.locator('#openai-key').fill('owner-draft-credential')
    ui['backend'].pop('catalog_status')
    ui['backend'].pop('catalog_response')
    page.click('#onboarding-access-retry')
    page.wait_for_selector('#quick-start-btn:not([hidden])')
    assert page.locator('#openai-key').input_value() == 'owner-draft-credential'
    assert page.locator('[data-collapse="api-access"]').evaluate('(el) => el.open')
    assert not any(path == '/api/onboarding/complete' for path, _ in ui['posts'])


def test_models_step_read_again_on_a_core_that_lists_all_models_together_asks_the_drafts_list_again(subscription_ui):
    """A core that lists all models together answers no scoped read: setup's sources and a key's list are views of the
    draft's one list. After that list failed, the owner types a model on a key's role; once the core answers, the role's
    own Read again (Models step, owner decision of 27.11.2026) asks the draft's list once through setup's discovery, as a
    POST of the draft with the key typed on Accounts, never the Settings reader; the typed model stays, and a keyboard
    press leaves the caret on the role's source picker once the role has read the new list, never on the page."""
    ui, page = subscription_ui, subscription_ui['page']
    ui['bootstrap']['contract']['scopedModelCatalogs'] = False
    page.goto(ui['url'] + '/onboarding')
    page.locator('[data-collapse="api-access"] > summary').click()
    page.locator('#openai-key').fill('fixture-api-credential')
    ui['backend'].update(catalog_status=500, catalog_response={'error': 'Fixture list timed out.'})
    page.locator('#next-btn').click()
    main = page.locator('[data-model-role="main"]')
    main.locator('[data-model-role-source]').select_option('api:openai')
    model = main.locator('[data-model-role-model]')
    model.fill('owner-typed-model')
    model.press('Escape')  # the model list closes, as the owner closes it before pressing what it covered
    retry = main.locator('[data-model-role-retry]')
    retry.wait_for(state='visible')
    ui['backend'].pop('catalog_status'), ui['backend'].pop('catalog_response')
    before = len(ui['reads'])
    retry.focus()
    with page.expect_request(lambda request: urlparse(request.url).path == '/api/onboarding/model-catalog') as sent:
        retry.press('Enter')
    assert sent.value.method == 'POST'
    assert (sent.value.post_data_json or {}).get('OPENAI_API_KEY') == 'fixture-api-credential', 'the draft, with the key typed on Accounts'
    retry.wait_for(state='hidden')
    page.wait_for_function("() => document.activeElement?.matches('[data-model-role=\"main\"] [data-source-picker]')")
    asked = [urlparse(url) for url in ui['reads'][before:]]
    assert [url.path for url in asked].count('/api/onboarding/model-catalog') == 1, ui['reads'][before:]
    assert not [url for url in asked if url.path == '/api/model-catalog' and not url.query], 'never the Settings reader'
    assert main.locator('[data-model-role-model]').input_value() == 'owner-typed-model'


@pytest.mark.parametrize('state, words', [('partial', 'Some model sources could not be read'), ('stale', 'Model sources are last known')])
def test_models_step_source_list_says_how_far_the_list_was_read_and_points_to_its_read_again(subscription_ui, state, words):
    """On a core that lists all models together, a draft list read in part or only last known leaves the sources in that
    state: the role's source list says so and points to the Read again under the row, which reads that list again."""
    ui, page = subscription_ui, subscription_ui['page']
    ui['bootstrap']['contract']['scopedModelCatalogs'] = False
    page.goto(ui['url'] + '/onboarding')
    page.locator('[data-collapse="api-access"] > summary').click()
    page.locator('#openai-key').fill('fixture-api-credential')
    ui['backend']['catalog_response'] = {'items': [{'id': 'fixture', 'value': 'openai::fixture', 'provider_id': 'openai'}],
                                         'model_sources': [], 'read_state': state, 'errors': [{'error': 'One source was unavailable.'}]}
    page.locator('#next-btn').click()
    main = page.locator('[data-model-role="main"]')
    main.locator('[data-model-role-source]').select_option('api:openai')
    main.locator('[data-model-role-model]').press('Escape')  # the model list the new source opened closes, as the owner closes it
    retry = main.locator('[data-model-role-retry]')
    retry.wait_for(state='visible')
    said = main.locator('[data-model-role-source] option:disabled').all_text_contents()
    assert f'{words}: press Read again below' in said, said
    assert not any('in Models' in text or 'not read yet' in text for text in said), said
    ui['backend'].pop('catalog_response')
    with page.expect_request(lambda request: urlparse(request.url).path == '/api/onboarding/model-catalog'):
        retry.click()
    retry.wait_for(state='hidden')


@pytest.mark.parametrize('answered', [True, False], ids=['answered-account', 'failed-account'])
def test_models_step_read_again_reads_a_siblings_account_list_only_when_it_came_short(subscription_ui, answered):
    """The draft's list comes back through Main's Read again on a core that lists all models together: Light's own account
    list that answered is not asked again (a failure of that needless request would replace a working line), while one
    that failed is read again once."""
    ui, page = subscription_ui, subscription_ui['page']
    ui['bootstrap']['contract']['scopedModelCatalogs'] = False
    # Light is the owner's saved Codex choice: while the draft's list is down, nothing here could name that source anew.
    initial = ui['bootstrap']['initialState']
    initial.update(lightModel='claudexor::codex=gpt-test',
                   automaticModels=[key for key in initial['automaticModels'] if key != 'lightModel'])
    page.goto(ui['url'] + '/onboarding')
    page.locator('[data-collapse="api-access"] > summary').click()
    page.locator('#openai-key').fill('fixture-api-credential')
    state = {'list_down': True, 'account_down': not answered}
    accounts = []

    def draft_list(route):
        if state['list_down']:
            route.fulfill(status=503, content_type='application/json', body=json.dumps({'error': 'Fixture list unavailable.'}))
        else:
            route.fallback()

    def account_list(route):
        if not parse_qs(urlparse(route.request.url).query).get('source_id'):
            route.fallback()
            return
        accounts.append(route.request.url)
        if state['account_down']:
            route.fulfill(status=503, content_type='application/json', body=json.dumps({'error': 'Fixture account unavailable.'}))
        else:
            route.fallback()

    page.route('**/api/onboarding/model-catalog', draft_list)
    page.route('**/api/model-catalog*', account_list)
    page.locator('#next-btn').click()
    main, light = page.locator('[data-model-role="main"]'), page.locator('[data-model-role="light"]')
    main.locator('[data-model-role-source]').select_option('api:openai')
    main.locator('[data-model-role-model]').press('Escape')  # the model list the new source opened closes, as the owner closes it
    assert light.locator('[data-model-role-source]').input_value() == 'subscription:codex', 'saved, never proposed or reselected'
    assert light.locator('[data-model-role-model]').input_value() == 'gpt-test'
    status = light.locator('[data-model-role-status]')
    expect_line = 'Uses your subscription' if answered else 'Fixture account unavailable'
    page.wait_for_function("words => document.querySelector('[data-model-role=\"light\"] [data-model-role-status]').textContent.includes(words)",
                           arg=expect_line)
    state.update(list_down=False, account_down=answered)  # an answered account would now fail, should it be asked
    before = len(accounts)
    retry = main.locator('[data-model-role-retry]')
    with page.expect_request(lambda request: urlparse(request.url).path == '/api/onboarding/model-catalog'):
        retry.click()
    retry.wait_for(state='hidden')
    page.wait_for_load_state('networkidle')
    assert len(accounts) - before == (0 if answered else 1), accounts[before:]
    assert 'Uses your subscription' in status.inner_text()


# The Work account list's reads, counted where the page makes them: `asked` at the call, `settled` in a task after the
# page has taken the answer in. A read the page never made shows in neither, whatever the network's timing.
WORK_ACCOUNT_READS = """(() => {
    const reads = window.__workReads = { asked: 0, settled: 0 };
    const settle = () => setTimeout(() => { reads.settled += 1; });
    const native = window.fetch;
    window.fetch = (input, init) => {
        const answer = native.call(window, input, init);
        if (!String(input?.url ?? input).includes('credential_profile_id=work')) return answer;
        reads.asked += 1;
        return answer.then((response) => {
            const body = response.json.bind(response);
            response.json = () => body().finally(settle);
            return response;
        }, (error) => { settle(); throw error; });
    };
})()"""


@pytest.mark.parametrize('first', ['answered', 'empty', 'pending', 'failed', 'partial'])
def test_models_step_read_again_reads_an_opened_reviewers_account_list_only_when_it_came_short(subscription_ui, first):
    """The Agents list keeps the roles' policy (#4594). On a core that lists all models together, two reviewers pinned to
    the Work account share its list; the first has its chooser opened and closed while the draft's list is down (the
    second's, opened while that list is on its way, joins it). Main's Read again then leaves the list alone when it
    answered (an empty list too) or is still on its way (the Read again joins it), and reads one that failed or came in
    part once for both. Reopening the chooser keeps an answer and reads a failure again, and a change of accounts reads
    the list anew."""
    ui, page = subscription_ui, subscription_ui['page']
    ui['bootstrap']['contract']['scopedModelCatalogs'] = False
    ui['fixture']['preview']['available_subagents']['items'] = [{
        'subagent_id': f'review-work-{n}', 'recommended_use': 'Independent review.', 'review_eligible': True,
        'route': {'kind': 'api_model', 'target_id': 'claudexor::codex=gpt-test', 'credential_profile_id': 'work'}} for n in (1, 2)]
    work = [item for item in ui['fixture']['catalog']['items'] if item['credential_profile_id'] == 'work']
    # The answers to the account list's reads in turn, the last one repeating: after an answer, a needless read fails.
    answers = {'answered': ['ok', 'down'], 'empty': ['empty', 'down'], 'pending': ['held', 'down'],
               'failed': ['down', 'ok'], 'partial': ['partial', 'down', 'ok']}[first]
    served, held, state = [], [], {'list_down': True, 'released': False}

    def draft_list(route):
        if state['list_down']:
            route.fulfill(status=503, content_type='application/json', body=json.dumps({'error': 'Fixture list unavailable.'}))
        else:
            route.fallback()

    def account_list(route):
        if parse_qs(urlparse(route.request.url).query).get('credential_profile_id') != ['work']:
            route.fallback()
            return
        served.append(route.request.url)
        answer = answers[min(len(served), len(answers)) - 1]
        if answer == 'held' and not state['released']:
            held.append(route)  # still on its way until the test lets it answer
        elif answer == 'down':
            route.fulfill(status=503, content_type='application/json', body=json.dumps({'error': 'Fixture account unavailable.'}))
        elif answer in ('empty', 'partial'):
            route.fulfill(json={'items': work if answer == 'partial' else [], 'model_sources': ui['fixture']['catalog']['model_sources'],
                                'errors': [{'error': 'One list came short.'}] if answer == 'partial' else []})
        else:
            route.fallback()

    page.add_init_script(WORK_ACCOUNT_READS)
    page.route('**/api/onboarding/model-catalog', draft_list)
    page.route('**/api/model-catalog*', account_list)
    page.goto(ui['url'] + '/onboarding')
    page.locator('[data-collapse="api-access"] > summary').click()
    page.locator('#openai-key').fill('fixture-api-credential')
    page.locator('#next-btn').click()
    main = page.locator('[data-model-role="main"]')
    main.locator('[data-model-role-source]').select_option('api:openai')
    main.locator('[data-model-role-model]').press('Escape')  # the model list the new source opened closes, as the owner closes it
    retry = main.locator('[data-model-role-retry]')
    retry.wait_for(state='visible')
    page.locator('[data-collapse="subagents"] > summary').click()
    reviewer = page.locator('[data-subagent-row]').first
    assert reviewer.locator('[data-subagent-field="review_eligible"]').is_checked()
    chooser = reviewer.locator('[data-subagent-field="model"]')

    def asked():
        return page.evaluate('() => window.__workReads.asked')

    def settled(count):
        page.wait_for_function('count => window.__workReads.settled >= count', arg=count)

    assert asked() == 0, 'an unopened chooser asks nothing'
    chooser.click()
    chooser.press('Escape')
    assert asked() == 1, served
    if first == 'pending':
        twin = page.locator('[data-subagent-row]').nth(1).locator('[data-subagent-field="model"]')
        twin.click()
        twin.press('Escape')
        assert asked() == 1, ('a chooser opened while its list is on its way joins that read', served)
    else:
        settled(1)
    came_short = first in ('failed', 'partial')
    state['list_down'] = False
    with page.expect_request(lambda request: urlparse(request.url).path == '/api/onboarding/model-catalog'):
        retry.click()
    retry.wait_for(state='hidden')
    assert asked() == (2 if came_short else 1), served
    if first == 'pending':
        state['released'] = True
        for route in held:
            route.fallback()
    settled(asked())
    chooser.click()
    chooser.press('Escape')
    # An answer stays; the partial list's second read failed, so reopening reads it again: a later retry is never blocked.
    assert asked() == {'partial': 3, 'failed': 2}.get(first, 1), served
    settled(asked())
    before = asked()
    ui['fixture']['status']['profiles']['profiles'][0]['status']['verification'] = 'failed'
    page.evaluate("async () => (await import('/onboarding/static/modules/claudexor_status_store.js')).claudexorStatus.refresh()")
    page.wait_for_function('count => window.__workReads.asked > count', arg=before)  # accounts that changed are read anew


@pytest.mark.parametrize('fresh_install', [False, True])
def test_declared_source_with_failed_inventory_preserves_stored_or_owner_authored_defaults(subscription_ui, fresh_install):
    ui, page = subscription_ui, subscription_ui['page']
    ui['bootstrap']['freshInstall'] = fresh_install
    if not fresh_install:  # a stored install's bootstrap: its document sets every slot, none is the wizard's (#2969)
        ui['bootstrap']['initialState']['automaticModels'] = []
    initial = ui['bootstrap']['initialState']['mainModel']
    ui['backend'].update(preview_error='Agent inventory unavailable.', catalog_response={
        'items': [], 'model_sources': ui['fixture']['catalog']['model_sources'],
        'read_state': 'partial', 'errors': [{'error': 'Account model inventory unavailable.'}],
    })
    page.goto(ui['url'] + '/onboarding')
    page.wait_for_selector('#next-btn:not([disabled])')
    page.click('#next-btn')
    main = page.locator('[data-model-role="main"]')
    if fresh_install:
        assert main.locator('[data-model-role-model]').input_value() == ''
        main.locator('[data-model-role-model]').fill(initial)
        page.click('#back-btn')
        page.click('#onboarding-access-retry')
        page.wait_for_selector('#onboarding-access-retry:not([disabled])')
        page.click('#next-btn')
    assert main.locator('[data-model-role-model]').input_value() == initial
    assert page.locator('#next-btn').is_disabled()
    assert 'Main uses OpenRouter' in page.locator('.wizard-error').inner_text()
    main.locator('[data-model-role-source]').select_option('subscription:codex')
    main.locator('[data-model-role-model]').fill('typed-without-inventory')
    assert page.locator('#next-btn').is_enabled()


def test_late_catalog_does_not_restore_access_after_the_account_disconnects(subscription_ui):
    ui, page = subscription_ui, subscription_ui['page']
    ui['backend']['preview_error'] = 'Agent inventory unavailable.'
    held = []
    sources_pattern = '**/api/model-catalog?view=sources'
    page.route(sources_pattern, lambda route: held.append(route))
    with page.expect_request(sources_pattern) as asked:
        page.goto(ui['url'] + '/onboarding')
    request = asked.value
    held_route(page, lambda: held, request, 'GET')
    # The fixture has two verified Codex profiles; the family row shows their count, not a single login.
    page.wait_for_function("() => document.querySelector('#onboarding-access-note').textContent.includes('Checking model sources')"
                           " && document.querySelector('[data-agent-family=codex] .agent-family-status')?.textContent === '2 accounts signed in'")
    ui['fixture']['status']['profiles']['profiles'] = []
    _refresh_changed_inventory(page)
    page.wait_for_function("() => document.querySelector('[data-agent-family=codex] .agent-family-status')?.textContent === 'No account connected'")
    assert 'Checking model sources' in page.locator('#onboarding-access-note').inner_text()
    with page.expect_response(lambda response: response.request is request) as answered:
        for route in held:
            route.fulfill(content_type='application/json', body=json.dumps(ui['fixture']['catalog']))
    assert answered.value.ok and answered.value.finished() is None
    page.unroute(sources_pattern)
    # The wizard's own discovery has settled; a fulfilled route alone does not mean it processed the answer.
    page.wait_for_function("() => !document.querySelector('#onboarding-access-note').textContent.includes('Checking model sources')")
    assert page.locator('#next-btn').is_disabled()
    assert page.locator('#quick-start-btn').is_hidden()


def _zai_key(page, plan):
    page.locator('[data-collapse="api-access"] > summary').click()
    page.locator('[data-collapse="more-providers"] > summary').click()
    page.locator('#zai-key').fill('zai-fixture-credential')
    page.locator('#zai-plan').fill(plan)


@pytest.mark.parametrize('plan, owner_vision', [('', None), ('coding', None), ('payg', ''), ('payg', 'zai::glm-ocr')])
def test_fresh_zai_setup_proposes_the_image_capable_vision_the_owner_may_change(subscription_ui, plan, owner_vision):
    """PR #1560: a fresh Z.ai-only setup shows and saves Flash in Vision; an owner's
    clear or replacement survives Back/Next and is what gets saved."""
    ui, page = subscription_ui, subscription_ui['page']
    ui['fixture']['status']['profiles']['profiles'] = []
    page.goto(ui['url'] + '/onboarding')
    _zai_key(page, plan)
    page.click('#next-btn')
    vision = page.locator('[data-model-role="vision"] [data-model-role-model]')
    vision.wait_for()
    assert vision.input_value().endswith('glm-5.3-flash')
    capture(page, f'zai-models-{plan or "default"}')
    if owner_vision is not None:
        vision.fill(owner_vision)
        page.click('#back-btn')
        page.click('#next-btn')
        assert vision.input_value() == owner_vision.rpartition('::')[2]   # the source picker holds "zai"
    walk(page, 'models', 'summary')
    page.wait_for_selector('.summary-card')
    capture(page, f'zai-summary-{plan or "default"}-{"owner" if owner_vision is not None else "default"}')
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    body = [body for path, body in ui['posts'] if path == '/api/onboarding/complete'][0]
    assert (body['ZAI_API_KEY'], body['ZAI_PLAN'], body['OUROBOROS_MODEL']) == ('zai-fixture-credential', plan, 'zai::glm-5.3')
    assert body['OUROBOROS_MODEL_VISION'] == ('zai::glm-5.3-flash' if owner_vision is None else owner_vision)


def test_a_connected_subscription_keeps_the_zai_vision_default_out(subscription_ui):
    """The subscription path owns model selection: a Z.ai key beside it adds no Vision default."""
    ui, page = subscription_ui, subscription_ui['page']
    page.goto(ui['url'] + '/onboarding')
    page.wait_for_selector('#next-btn:not([disabled])')
    _zai_key(page, '')
    page.click('#next-btn')
    page.wait_for_function("() => document.querySelector('[data-model-role=\"main\"] [data-model-role-model]')?.value === 'gpt-test'")
    assert page.locator('[data-model-role="vision"] [data-model-role-model]').input_value() == ''
    capture(page, 'zai-with-subscription-models')


@pytest.mark.parametrize('scenario, expected_vision', [
    ('key-first', ''), ('local-first', ''), ('remote-default', ''),
    ('remote-main-edit', ''), ('remote-clear', ''),
    ('remote-custom', 'zai::glm-ocr'), ('remote-explicit-default', 'zai::glm-5.3-flash'),
    ('local-fallback', 'zai::glm-5.3-flash'),
])
def test_local_main_with_zai_defaults_only_untouched_vision(subscription_ui, monkeypatch, scenario, expected_vision):
    ui, page = subscription_ui, subscription_ui['page']
    ui['fixture']['status']['profiles']['profiles'] = []
    page.goto(ui['url'] + '/onboarding')

    def disclosure(name):
        details = page.locator(f'[data-collapse="{name}"]')
        if not details.evaluate('el => el.open'):
            details.locator(':scope > summary').click()

    def key():
        disclosure('api-access')
        disclosure('more-providers')
        page.locator('#zai-key').fill('zai-fixture-credential')

    def local():
        disclosure('api-access')
        disclosure('local-model')
        page.locator('#local-source').fill('/models/local-test.gguf')
        mode = 'fallback' if scenario == 'local-fallback' else 'all'
        page.locator(f'[data-local-mode="{mode}"]').click()

    vision = page.locator('[data-model-role="vision"] [data-model-role-model]')
    if scenario == 'local-first':
        local()
        key()
    else:
        key()
        if scenario.startswith('remote-'):
            page.click('#next-btn')
            assert vision.input_value() == 'glm-5.3-flash'
            if scenario == 'remote-main-edit':
                page.locator('[data-model-role="main"] [data-model-role-model]').fill('owner-main')
            elif scenario in {'remote-clear', 'remote-custom', 'remote-explicit-default'}:
                # Even an explicit choice equal to the suggestion belongs to the owner.
                vision.fill(expected_vision.rpartition('::')[2])
            page.click('#back-btn')
        local()
    page.click('#next-btn')
    capture(page, f'local-zai-models-{scenario}')
    assert vision.input_value() == expected_vision.rpartition('::')[2]
    walk(page, 'models', 'summary')
    page.wait_for_selector('.summary-card')
    capture(page, f'local-zai-summary-{scenario}')
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    writes = [body for path, body in ui['posts'] if path == '/api/onboarding/complete']
    assert len(writes) == 1
    body = writes[0]
    assert body['OUROBOROS_MODEL_VISION'] == expected_vision
    assert body['LOCAL_ROUTING_MODE'] == ('fallback' if scenario == 'local-fallback' else 'all')
    if scenario == 'remote-main-edit':
        assert body['OUROBOROS_MODEL'] == 'zai::owner-main'
    if not expected_vision:
        # Continue the actual browser draft through the validator and caption
        # consumer: a present Z.ai key must not turn local Main into a paid call.
        from ouroboros.llm import LLMClient
        from ouroboros.settings_setup_contract import validate_setup_payload
        from ouroboros.vision_routing import VisionRoutingContext, prepare_messages_for_send

        settings, error = validate_setup_payload(body, {})
        assert not error
        assert settings['USE_LOCAL_MAIN'] is True
        for key, value in settings.items():
            if isinstance(value, (str, bool, int, float)):
                monkeypatch.setenv(key, str(value))
        monkeypatch.setenv('OUROBOROS_IMAGE_INPUT_MODE', 'caption')
        calls = []
        monkeypatch.setattr(LLMClient, 'vision_query', lambda *_a, **_k: calls.append(_k))
        message = [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {
            'url': 'data:image/png;base64,aW1hZ2U='}}]}]
        result = prepare_messages_for_send(message, routing=VisionRoutingContext(
            settings['OUROBOROS_MODEL'], LLMClient(), {}, use_local=settings['USE_LOCAL_MAIN']))
        assert calls == []
        assert result[0]['content'][0]['text'] == (
            '[image omitted: our local llama.cpp transport lane cannot carry images; no caption route is available]')


@pytest.mark.parametrize('choice', ['generated', 'main-edited', 'deliberate-Flash'])
def test_review_shortcut_reconciles_local_vision_before_preview(
        subscription_ui, onboarding, monkeypatch, record_property, choice):
    """The shortcut must reconcile the same draft as Next, before preview or save."""
    import httpx
    from ouroboros import net_transport
    from ouroboros.llm import LLMClient
    from ouroboros.vision_routing import VisionRoutingContext, prepare_messages_for_send

    ui, page = subscription_ui, subscription_ui['page']
    profiles = ui['fixture']['status']['profiles']['profiles']
    ui['fixture']['status']['profiles']['profiles'] = []
    ui['backend'].update(preview_client=onboarding.client, client=onboarding.client)
    page.goto(ui['url'] + '/onboarding')
    _zai_key(page, 'coding')
    page.click('#next-btn')
    vision = page.locator('[data-model-role="vision"] [data-model-role-model]')
    assert vision.input_value() == 'glm-5.3-flash'
    if choice == 'deliberate-Flash':
        vision.fill('glm-5.3-flash')
    elif choice == 'main-edited':
        page.locator('[data-model-role="main"] [data-model-role-model]').fill('owner-main')
    capture(page, f'shortcut-initial-vision-{choice}')
    page.click('#back-btn')
    # Observe a newly connected Codex account without a live login or daemon.
    ui['fixture']['status']['profiles']['profiles'] = profiles
    onboarding.calls['snapshot_payload'] = {
        **LIVE_SNAPSHOT, 'harnesses': [LIVE_SNAPSHOT['harnesses'][1]],
        'profiles': {'profiles': [_profile('codex', 'personal')], 'harnessAccounts': [],
                     'accountPools': [_pool('codex', {'kind': 'profile', 'profileId': 'personal'})]},
        'model_catalog': ui['fixture']['catalog']['items'],
    }
    _refresh_changed_inventory(page)
    page.wait_for_selector('#quick-start-btn:not([hidden])')
    page.wait_for_selector('#onboarding-access-retry:not([disabled])')
    page.locator('[data-collapse="local-model"] > summary').click()
    page.locator('#local-source').fill('/models/local-test.gguf')
    page.locator('[data-local-mode="all"]').click()
    capture(page, f'shortcut-local-accounts-{choice}')
    page.click('#quick-start-btn')
    past_quick_steps(page)  # Review & start passes Consciousness and Skills where offered, then Summary
    page.wait_for_selector('.summary-card')
    main = page.locator('.summary-kv').filter(has=page.get_by_text('Main model', exact=True))
    assert 'Local · local-test.gguf' in main.inner_text()
    page.locator('[data-summary-assignments] > summary').press('Enter')
    summary = page.locator('.summary-kv').filter(has=page.get_by_text('Vision', exact=True)).inner_text()
    capture(page, f'shortcut-summary-{choice}')
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    writes = [body for path, body in ui['posts'] if path == '/api/onboarding/complete']
    assert len(writes) == 1
    saved = onboarding.saved()
    assert saved['USE_LOCAL_MAIN'] is True
    for key, value in saved.items():
        if isinstance(value, (str, bool, int, float)):
            monkeypatch.setenv(key, str(value))
    monkeypatch.setenv('OUROBOROS_IMAGE_INPUT_MODE', 'caption')
    wire = []

    def answer(request):
        wire.append({'url': str(request.url), 'body': json.loads(request.content)})
        return httpx.Response(200, json={
            'id': 'shortcut-test', 'object': 'chat.completion', 'created': 0, 'model': 'glm-5.3-flash',
            'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'Dark red'}}],
            'usage': {'prompt_tokens': 9, 'completion_tokens': 2, 'total_tokens': 11},
        })

    monkeypatch.setattr(net_transport, 'remote_httpx_transport', lambda *_a, **_k: httpx.MockTransport(answer))
    image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,aW1hZ2U='}}
    result = prepare_messages_for_send([{'role': 'user', 'content': [image]}], routing=VisionRoutingContext(
        saved['OUROBOROS_MODEL'], LLMClient(), {}, use_local=saved['USE_LOCAL_MAIN']))
    record_property('caption_consumer', json.dumps({'vision': saved['OUROBOROS_MODEL_VISION'], 'wire': wire, 'result': result}))
    expected = 'zai::glm-5.3-flash' if choice == 'deliberate-Flash' else ''
    local_previews = [body for path, body in ui['posts']
                      if path == '/api/onboarding/subagents/preview' and body.get('LOCAL_ROUTING_MODE') == 'all']
    assert local_previews and all(body['OUROBOROS_MODEL_VISION'] == expected for body in local_previews)
    assert writes[0]['subscriptionsConnected'] is True
    assert writes[0]['OUROBOROS_MODEL_VISION'] == saved['OUROBOROS_MODEL_VISION'] == expected
    if choice == 'main-edited':
        assert saved['OUROBOROS_MODEL'] == 'zai::owner-main'
    if expected:
        assert 'glm-5.3-flash' in summary and 'Uses Main' not in summary
        assert len(wire) == 1
        assert wire[0]['url'] == 'https://api.z.ai/api/coding/paas/v4/chat/completions'
        assert wire[0]['body']['model'] == 'glm-5.3-flash'
        assert image in wire[0]['body']['messages'][0]['content']
        assert result[0]['content'][0]['text'] == '[image caption: Dark red]'
    else:
        assert 'Uses Main' in summary
        assert wire == []
        assert result[0]['content'][0]['text'] == (
            '[image omitted: our local llama.cpp transport lane cannot carry images; no caption route is available]')


@pytest.mark.parametrize(('explicit_fallback', 'main_route'), [
    (False, 'claudexor::codex=gpt-test'), (True, 'claudexor::codex=gpt-test'),
    (False, 'claudexor@studio-server::codex=gpt-remote'), (True, 'claudexor@studio-server::codex=gpt-remote'),
], ids=['False', 'True', 'remote-auto', 'remote-explicit'])
def test_mixed_wizard_keeps_paid_fallback_only_after_choice(subscription_ui, explicit_fallback, main_route):
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui['page']
    initial = ui['bootstrap']['initialState']
    initial.update(openrouterKey='fixture-openrouter-key', mainModel='openai/prior-main',
                   lightModel='openai/prior-light', fallbackModel='openai/prior-fallback',
                   automaticModels=['mainModel', 'lightModel', 'fallbackModel', 'safetyModel'])
    # A mixed connection may start on the API Main; completing a later, explicit
    # Main change must reconcile the visible defaults even without a new preview.
    ui['fixture']['preview']['model_settings'] = {}
    page.goto(ui['url'] + '/onboarding')
    page.click('#next-btn')
    main = page.locator('[data-model-role="main"] [data-model-role-model]')
    light = page.locator('[data-model-role="light"] [data-model-role-source]')
    fallback = page.locator('[data-model-role-group="fallback"] [data-model-role-model]')
    expect(fallback).to_have_value(ui['bootstrap']['modelDefaults']['openrouter']['fallback'])
    if explicit_fallback:
        fallback.fill('openai/my-paid-reserve')
    main.fill(main_route)
    expect(light).to_have_value('inherit')
    expect(main).to_be_focused()
    if explicit_fallback:
        expect(fallback).to_have_value('openai/my-paid-reserve')
    else:
        expect(fallback).to_have_count(0)
    show_fallback(page)
    name = f'mixed-onboarding-{main_route.split("::")[0]}-explicit-fallback-{explicit_fallback}'
    capture(page, name)
    walk(page, 'models', 'summary')
    if '@studio-server' in main_route:
        expect(page.locator('[data-summary-part="choices"]')).to_contain_text('studio-server · Codex · gpt-remote')
    roles = summary_roles(page)
    expect(roles('Light')).to_contain_text('Uses Main')
    expect(roles('Fallback')).to_contain_text('openai/my-paid-reserve' if explicit_fallback else 'None')
    capture(page, f'{name}-summary')
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    (saved,) = [body for path, body in ui['posts'] if path == '/api/onboarding/complete']
    assert saved['OUROBOROS_MODEL'] == main_route
    assert saved['OUROBOROS_MODEL_LIGHT'] == saved['OUROBOROS_MODEL_SAFETY'] == ''
    assert saved['OUROBOROS_MODEL_FALLBACKS'] == ('openai/my-paid-reserve' if explicit_fallback else '')
    # Start learns which roles are still the wizard's own: a typed Main or Fallback is the owner's.
    assert 'OUROBOROS_MODEL' not in saved['propose_models']
    assert ('OUROBOROS_MODEL_FALLBACKS' in saved['propose_models']) is not explicit_fallback


@pytest.mark.parametrize('retyped', [False, True], ids=['untouched', 'retyped'])
def test_a_repeat_setup_keeps_the_local_only_fallback_until_its_route_is_typed(subscription_ui, onboarding, monkeypatch, retyped):
    """Re-entered over Settings' local-only Fallback (the saved blank and the choice beside it), the wizard shows Main's
    local label, and the one Start keeps that choice as Settings does. The same label typed into the field is the owner's
    chain and is saved as typed. Both Starts send that text; only `propose_models` tells them apart."""
    from playwright.sync_api import expect
    from ouroboros.gateway.onboarding import _setup_read
    from ouroboros.settings_setup_contract import build_initial_setup_state

    monkeypatch.delenv('OUROBOROS_MODEL_FALLBACKS', raising=False)
    ui, page = subscription_ui, subscription_ui['page']
    main = 'claudexor::codex=gpt-test'
    label = f'{main} (local)'
    onboarding.settings_path.write_text(json.dumps({  # as a Fallback Save in Settings › Models leaves it
        'OUROBOROS_MODEL': main, 'OUROBOROS_MODEL_FALLBACKS': '', 'USE_LOCAL_FALLBACK': True,
        '_local_fallback_only': True, 'LOCAL_MODEL_SOURCE': '/fixture/test.gguf'}), encoding='utf-8')
    read, stored = _setup_read()
    form = build_initial_setup_state(read, 'desktop', stored)  # what the core serves the wizard over that document
    assert (form['fallbackModel'], form['localFallbackOnly'], form['localRoutingMode']) == (label, True, 'fallback')
    ui['bootstrap']['initialState'] = form
    ui['backend']['client'] = onboarding.client
    onboarding.calls['snapshot_payload'] = {
        **LIVE_SNAPSHOT, 'harnesses': [LIVE_SNAPSHOT['harnesses'][1]],
        'profiles': {'profiles': [_profile('codex', 'personal')], 'harnessAccounts': [],
                     'accountPools': [_pool('codex', {'kind': 'profile', 'profileId': 'personal'})]},
        'model_catalog': ui['fixture']['catalog']['items'],
    }
    ui['fixture']['status']['profiles']['profiles'] = ui['fixture']['status']['profiles']['profiles'][:1]
    page.goto(ui['url'] + '/onboarding')
    page.click('#next-btn')
    fallback = page.locator('[data-model-role-group="fallback"] [data-model-role-model]')
    expect(fallback).to_have_value('gpt-test (local)')
    if retyped:  # the text shown, typed again
        shown = fallback.input_value()
        fallback.fill('')
        fallback.fill(shown)
        fallback.press('Escape')
    fallback.scroll_into_view_if_needed()
    capture(page, f'repeat-setup-local-only-fallback-{"retyped" if retyped else "untouched"}')
    walk(page, 'models', 'summary')
    page.wait_for_selector('.summary-card')
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    (sent,) = [body for path, body in ui['posts'] if path == '/api/onboarding/complete']
    assert sent['OUROBOROS_MODEL_FALLBACKS'] == label
    assert ('OUROBOROS_MODEL_FALLBACKS' in sent['propose_models']) is not retyped
    saved = onboarding.saved()
    assert (saved['OUROBOROS_MODEL_FALLBACKS'], saved.get('_local_fallback_only')) == ((label, None) if retyped else ('', True))


def _recovery_light(ui, onboarding, monkeypatch, starts_inherited):
    """A setup reopened over the old global tier (Fast, kept: no role map saved) beside the launch map's Standard Main,
    Light following Main or on its own model, as the real bootstrap serves it; its catalog prices both models."""
    main_model, light_model = 'openai/fixture-main', 'openai/fixture-light'
    monkeypatch.setenv('OUROBOROS_MODEL_PROCESSING_PREFERENCES', '{"main": "standard"}')
    onboarding.settings_path.write_text(json.dumps({'OPENROUTER_API_KEY': 'fixture-openrouter-key',
        'OUROBOROS_MODEL': main_model, 'OUROBOROS_MODEL_LIGHT': '' if starts_inherited else light_model,
        'OUROBOROS_MODEL_FALLBACKS': '', 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE': 'full',
        'OUROBOROS_PROCESSING_PREFERENCE': 'fast'}), encoding='utf-8')
    initial = _setup_state(onboarding)  # `_live_setup`: the kept old tier and the tier read Start binds
    assert initial['retainedTier'] == {'tier': 'fast', 'launch': {'main': 'standard'}}
    ui['bootstrap'].update(initialState=initial, freshInstall=False)
    ui['fixture']['status']['profiles']['profiles'] = []
    ui['backend'].update(preview_client=onboarding.client, client=onboarding.client, catalog_response={
        'items': [{'id': model, 'value': model, 'label': model, 'price': {'input': 4, 'output': 20}}
                  for model in (main_model, light_model)], 'model_sources': [], 'errors': [], 'read_state': 'ok'})
    return initial, light_model


@pytest.mark.parametrize('choice', ['choose-default', 'choose-fast', 'keep-map'])
def test_recovery_light_tier_follows_its_route_on_models_and_start_keeps_the_choice(subscription_ui, onboarding, monkeypatch, choice):
    from playwright.sync_api import expect
    from ouroboros.settings_setup_contract import TIERS_READ_FIELD

    ui, page = subscription_ui, subscription_ui['page']
    key = 'OUROBOROS_MODEL_PROCESSING_PREFERENCES'
    legacy = 'OUROBOROS_PROCESSING_PREFERENCE'
    light = 'OUROBOROS_MODEL_LIGHT'
    starts_inherited = choice != 'choose-fast'
    initial, light_model = _recovery_light(ui, onboarding, monkeypatch, starts_inherited)
    page.goto(ui['url'] + '/onboarding')
    page.click('#next-btn')
    # Rows are in a closed disclosure; their presence witnesses initial preview without clicking nested summaries.
    page.locator('[data-collapse="subagents"] [data-subagent-row]').first.wait_for(state='attached')
    token = initial[TIERS_READ_FIELD]
    preview_path = '/api/onboarding/subagents/preview'
    first = next(body for path, body in ui['posts'] if path == preview_path)
    assert first[TIERS_READ_FIELD] == token and key not in first
    assert first[light] == ('' if starts_inherited else light_model)

    role = page.locator('[data-model-role-group="light"]')
    model = role.locator('[data-model-role-model]')
    select = role.locator('[data-model-role-processing]')
    before = onboarding.settings_path.read_bytes()
    previous = 'Standard' if starts_inherited else 'Fast'
    refreshed = 'Fast' if starts_inherited else 'Standard'
    chosen = 'Route default' if choice == 'choose-default' else 'Fast'
    frame = f'recovery-light-{choice}'
    final_route = light_model if starts_inherited else ''
    expect(role.locator('[data-processing-summary]')).to_contain_text(previous)
    model.fill(final_route)
    # The tier the new route takes is drawn from setup's read at once: no preview, no Continue, nothing held unknown.
    expect(role.locator('[data-processing-summary]')).to_contain_text(refreshed)
    expect(model).to_be_focused()
    model.press('Escape')
    expect(role.locator('[data-model-role-status]')).to_contain_text('Price unknown' if starts_inherited else 'Uses Main')
    role.locator('.model-role-details > summary').click()
    expect(select).to_be_enabled()
    expect(select).to_have_value(refreshed.lower() if starts_inherited else '')
    capture(page, f'{frame}-models-before-choice')
    if choice != 'keep-map':
        select.select_option('' if choice == 'choose-default' else 'fast')
        expect(role.locator('[data-processing-summary]')).to_contain_text(chosen)
        if choice == 'choose-default':
            expect(role.locator('[data-model-role-status]')).to_contain_text('Catalog rate · $4 in / $20 out')
        capture(page, f'{frame}-models-after-choice')
    assert onboarding.settings_path.read_bytes() == before
    before_continue = len(ui['posts'])
    walk(page, 'models', 'summary')
    light_summary = summary_roles(page)('Light')
    expect(light_summary).to_contain_text(f'Processing: {chosen}')
    light_summary.scroll_into_view_if_needed()
    capture(page, f'{frame}-summary')
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    (sent,) = [body for path, body in ui['posts'] if path == '/api/onboarding/complete']
    # Continue refreshes the roster. The final preview and Start use the same draft and the bootstrap's token.
    preview = [body for path, body in ui['posts'][before_continue:] if path == preview_path][-1]
    for body in (preview, sent):
        assert body[TIERS_READ_FIELD] == token and body[light] == final_route
        if choice == 'keep-map':
            assert key not in body
        else:
            # Default on a role with no entry authors the map (retires legacy) without adding a blank Light.
            assert body[key] == ({'main': 'standard', 'light': 'fast'} if choice == 'choose-fast' else {'main': 'standard'})
    saved = onboarding.saved()
    assert saved[light] == final_route
    if choice == 'keep-map':
        assert saved[legacy] == 'fast' and key not in saved
    else:
        assert legacy not in saved and json.loads(saved[key]) == sent[key]


def test_a_start_refused_for_tiers_saved_elsewhere_keeps_the_draft_and_asks_for_a_reload(subscription_ui, onboarding, monkeypatch):
    """Summary shows tiers drawn from setup's read. Once another window saves tiers, Start writes nothing and says to
    reload; the owner's picks stay as they were, and a second Start from the same Summary is refused again."""
    from playwright.sync_api import expect
    from ouroboros.settings_setup_contract import TIERS_READ_FIELD

    ui, page = subscription_ui, subscription_ui['page']
    initial, light_model = _recovery_light(ui, onboarding, monkeypatch, True)
    page.goto(ui['url'] + '/onboarding')
    page.click('#next-btn')
    page.locator('[data-collapse="subagents"] [data-subagent-row]').first.wait_for(state='attached')
    role = page.locator('[data-model-role-group="light"]')
    role.locator('[data-model-role-model]').fill(light_model)
    role.locator('[data-model-role-model]').press('Escape')
    role.locator('.model-role-details > summary').click()
    role.locator('[data-model-role-processing]').select_option('')
    walk(page, 'models', 'summary')
    expect(summary_roles(page)('Light')).to_contain_text('Processing: Route default')
    _choose_tiers_elsewhere({'main': 'economy'})
    assert 'OUROBOROS_PROCESSING_PREFERENCE' not in onboarding.saved()
    moved = onboarding.settings_path.read_bytes()
    for attempt in (1, 2):
        page.click('#next-btn')
        expect(page.locator('.wizard-error')).to_contain_text('Reload this page to see them, then start again.')
        sent = [body for path, body in ui['posts'] if path == '/api/onboarding/complete']
        assert len(sent) == attempt and sent[-1][TIERS_READ_FIELD] == initial[TIERS_READ_FIELD]
        assert sent[-1]['OUROBOROS_MODEL_LIGHT'] == light_model
        assert sent[-1]['OUROBOROS_MODEL_PROCESSING_PREFERENCES'] == {'main': 'standard'}
        expect(summary_roles(page)('Light')).to_contain_text('Processing: Route default')
        assert onboarding.settings_path.read_bytes() == moved
    capture(page, 'recovery-light-tiers-saved-elsewhere')


def test_unfinished_fallback_and_paid_neighbour_survive_a_subscription_main(subscription_ui):
    """The owner's paid Fallback and a second row whose Codex source is chosen but whose model is not typed yet stay
    as they are (the same rows) when Main becomes a subscription, and the unfinished row keeps Next disabled; once it
    is typed, Summary and the one Start carry the whole chain in order. The preview stub proposes no models here, so
    this is the wizard's own follow of the new Main (`followSubscriptionDefaults`), not the server's offer."""
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui['page']
    ui['bootstrap']['initialState'].update(openrouterKey='fixture-openrouter-key', mainModel='openai/prior-main',
                                           lightModel='openai/prior-light', fallbackModel='openai/prior-fallback',
                                           automaticModels=['mainModel', 'lightModel', 'fallbackModel', 'safetyModel'])
    ui['fixture']['preview']['model_settings'] = {}
    page.goto(ui['url'] + '/onboarding')
    page.click('#next-btn')
    group = page.locator('[data-model-role-group="fallback"]')
    rows, models = group.locator('[data-model-role]'), group.locator('[data-model-role-model]')
    models.first.fill('openai/my-paid-reserve')
    group.locator('[data-model-add]').click()
    rows.nth(1).locator('[data-model-role-source]').select_option('subscription:codex')
    expect(models.nth(1)).to_have_value('')
    # A row the switch redrew would lose these marks: the same nodes must stay.
    group.evaluate("g => g.querySelectorAll('[data-model-role]').forEach((row, i) => { row.dataset.fixtureRow = String(i); })")
    page.locator('[data-model-role="main"] [data-model-role-model]').fill('claudexor::codex=gpt-test')
    expect(page.locator('[data-model-role="light"] [data-model-role-source]')).to_have_value('inherit')
    expect(rows).to_have_count(2)
    for index in (0, 1):
        expect(rows.nth(index)).to_have_attribute('data-fixture-row', str(index))
    expect(models.first).to_have_value('openai/my-paid-reserve')
    expect(rows.nth(1).locator('[data-model-role-source]')).to_have_value('subscription:codex')
    expect(models.nth(1)).to_have_value('')
    expect(page.locator('#next-btn')).to_be_disabled()
    show_fallback(page)
    capture(page, 'unfinished-fallback-kept-under-subscription-main')
    models.nth(1).fill('gpt-reserve')
    expect(page.locator('#next-btn')).to_be_enabled()
    walk(page, 'models', 'budget')
    budget = page.locator('.panel-card').filter(has=page.get_by_role('heading', name='Subscription quota', exact=True))
    budget_note = budget.locator('.field-note')
    expect(budget_note).to_be_visible()
    quota_note = budget_note.inner_text().strip()
    assert quota_note
    budget_note.scroll_into_view_if_needed()
    capture(page, 'unfinished-fallback-budget')
    walk(page, 'budget', 'summary')
    expect(page.locator('[data-summary-part="choices"]')).to_contain_text('Codex · gpt-test')
    summary_quota = page.locator('[data-summary-part="limits"] .summary-kv').filter(
        has=page.get_by_text('When quota runs out', exact=True)).locator('span')
    expect(summary_quota).to_have_text(quota_note)
    roles = summary_roles(page)
    expect(roles('Light')).to_contain_text('Uses Main')
    expect(roles('Fallback')).to_contain_text('Codex · gpt-reserve')
    chain = roles('Fallback').inner_text()
    assert chain.index('openai/my-paid-reserve') < chain.index('→') < chain.index('Codex · gpt-reserve'), chain
    capture(page, 'unfinished-fallback-summary')
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    (saved,) = [body for path, body in ui['posts'] if path == '/api/onboarding/complete']
    assert saved['OUROBOROS_MODEL'] == 'claudexor::codex=gpt-test'
    assert saved['OUROBOROS_MODEL_LIGHT'] == saved['OUROBOROS_MODEL_SAFETY'] == ''
    assert saved['OUROBOROS_MODEL_FALLBACKS'] == 'openai/my-paid-reserve, claudexor::codex=gpt-reserve'
    assert saved.get('OUROBOROS_MODEL_ACCOUNTS', {}).get('fallback', ['', '']) == ['', '']


def test_a_late_main_proposal_leaves_a_window_typed_on_the_inherited_light_with_its_old_source(subscription_ui):
    """The person types Light's window while Light follows Main and Main's proposal is still to come. When it comes, on
    another computer's engine, the typed number keeps its field, caret and focus, and the digits typed on in that field
    still belong to the source it was begun on. Leaving the field shows the new source's own window (Auto); the whole
    number comes back when Main returns there, and the record of the new Main does not carry it."""
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui['page']
    own, remote = 'claudexor::codex=gpt-test', 'claudexor@studio-server::codex=gpt-remote'
    ui['fixture']['preview']['model_settings']['OUROBOROS_MODEL_LIGHT'] = ''  # Light follows Main
    preview_url = '/api/onboarding/subagents/preview'
    phase, initial, held, summary_reads = 'accounts', [], [], []
    ready = 'Initial Models reviewer'
    final_budget = 137.25

    def preview_post(request):
        return request.method == 'POST' and request.url.endswith(preview_url)

    def edited_preview(request):
        if not preview_post(request):
            return False
        payload = request.post_data_json or {}
        return ((payload.get('OUROBOROS_MODEL_CONTEXT_WINDOWS') or {}).get('light') == 6553
                and 'OUROBOROS_MODEL' in payload.get('propose_models', []))

    def summary_preview(request):
        return preview_post(request) and (request.post_data_json or {}).get('TOTAL_BUDGET') == final_budget

    def answer(route, stage):
        payload = route.request.post_data_json or {}
        body = copy.deepcopy(ui['fixture']['preview'])
        if stage == 'models':
            body['available_subagents']['items'][0]['recommended_use'] = ready
        elif stage == 'late':
            body['model_settings'] = {'OUROBOROS_MODEL': remote}
        else:
            body['model_settings'] = {}
            if stage == 'summary':
                body['available_subagents']['items'][0]['effort'] = 'high'
        # Like the server, a proposal only for a slot the request lets it fill.
        body['model_settings'] = {key: value for key, value in body['model_settings'].items()
                                  if key in payload.get('propose_models', [key])}
        route.fulfill(json=body)

    def respond(route):
        if phase == 'accounts':
            initial.append(route)
        elif phase == 'hold' and edited_preview(route.request):
            held.append(route)
        elif summary_preview(route.request):
            if phase == 'summary':
                summary_reads.append(route)
            else:
                answer(route, 'summary')
        else:
            answer(route, 'quiet' if phase == 'summary' else phase)

    page.route(f'**{preview_url}', respond)
    with page.expect_request(lambda request: preview_post(request)
                             and (request.post_data_json or {}).get('subscriptionsConnected')) as accounts:
        page.goto(ui['url'] + '/onboarding')
    page.wait_for_selector('#quick-start-btn:not([hidden])')
    held_route(page, lambda: initial, accounts.value)
    # Force the delayed Accounts order. Next and the Models mount can both send before the click returns.
    # No answer arrives until then: give all initial replies the same witness, and let the client discard old generations.
    page.locator('#next-btn').click()
    phase = 'models'
    for route in initial:
        answer(route, 'models')
    page.wait_for_function("label => [...document.querySelectorAll('#onboarding-available-subagents input,"
                           " #onboarding-available-subagents textarea')].some(node => node.value === label)", arg=ready)
    main = page.locator('[data-model-role="main"] [data-model-role-model]')
    vision = page.locator('[data-model-role="vision"] [data-model-role-model]')
    light = page.locator('[data-model-role="light"]')
    source = light.locator('[data-model-role-source]')
    window = light.locator('[data-model-role-context]')
    expect(main).to_have_value('gpt-test')
    expect(source).to_have_value('inherit')
    if not window.is_visible():
        light.locator('summary').click()
    neighbour = vision.input_value()
    window.fill('6553')  # Light is the person's now; Main still the proposal's
    # An edit invalidates an old preview; the ordinary catalog refresh asks for a new one.
    with page.expect_request(edited_preview, timeout=5000) as asked:
        phase = 'hold'
        ui['fixture']['status']['harnesses'][0]['models'].append({'id': 'gpt-remote'})
        _refresh_changed_inventory(page)
    late = held_route(page, lambda: held, asked.value)
    assert len(held) == 1
    assert window.evaluate("node => { window.typedWindow = node; return document.activeElement === node; }") is True
    answer(late, 'late')  # the proposal arrives now, moving Main to another computer's engine
    page.wait_for_function("document.querySelector('[data-model-role=main] [data-model-role-model]').value === 'gpt-remote'")
    assert len(held) == 1
    phase = 'quiet'
    capture(page, 'light-window-under-late-main')
    capture_window_themes(page, 'setup-light-window-under-late-main', window)
    state = "node => ({ value: node.value, same: node === window.typedWindow, focused: document.activeElement === node })"
    assert window.evaluate(state) == {'value': '6553', 'same': True, 'focused': True}, 'the typed text, its field and focus stay'
    expect(source).to_have_value('inherit')
    assert vision.input_value() == neighbour, 'a neighbouring role is as it was'
    page.keyboard.type('6')  # the person types on, in the same field
    assert window.evaluate(state) == {'value': '65536', 'same': True, 'focused': True}
    window.blur()  # and leaves it before any other change
    expect(window).to_have_value('')  # the new source's own window: Auto
    expect(source).to_have_value('inherit')

    for route, size in ((own, '65536'), (remote, ''), (own, '65536'), (remote, '')):
        main.fill(route)
        main.press('Escape')
        expect(source).to_have_value('inherit')
        expect(window).to_have_value(size, timeout=5000)  # the window of each source returns with it
    walk(page, 'models', 'budget')
    spending = page.locator('[data-collapse="api-budget"]')
    if not spending.evaluate('node => node.open'):
        spending.locator(':scope > summary').click()
    budget = spending.locator('#total-budget')
    expect(budget).not_to_have_value(str(final_budget))
    budget.fill(str(final_budget))
    # Skills → Budget can also send a preview. Its request may arrive late, but it cannot carry the value just
    # entered on Budget. Only answers to that edited draft name the reviewer's high effort.
    phase = 'summary'
    with page.expect_request(summary_preview) as requested:
        page.click('#next-btn')
    held_route(page, lambda: summary_reads, requested.value)
    reviewers = page.locator('.summary-card .summary-kv').filter(has=page.get_by_text('Reviewers', exact=True))
    expect(reviewers.locator('span')).not_to_contain_text('Effort: high', use_inner_text=False)
    phase = 'quiet'
    for route in summary_reads:
        answer(route, 'summary')
    expect(reviewers.locator('span')).to_contain_text('Effort: high', use_inner_text=False)
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    (sent,) = [data for path, data in ui['posts'] if path == '/api/onboarding/complete']
    assert (sent['OUROBOROS_MODEL'], sent['OUROBOROS_MODEL_LIGHT']) == (remote, '')
    assert not (sent.get('OUROBOROS_MODEL_CONTEXT_WINDOWS') or {}).get('light'), 'the number typed on this computer stays off the new one'
    assert sent['TOTAL_BUDGET'] == final_budget
