"""Synthetic subscription APIs and settings fixtures for the real browser pages."""
from __future__ import annotations

import copy
import json
import os
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlparse

import pytest

from tests.settings_browser_helpers import open_entry, open_settings
from tests.ui_console_errors import PageErrors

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
        # The real answer (gateway/models.py::api_model_catalog -> claudexor_accounts.session_model_catalog) reports
        # the engine's own `model_contexts` declaration only on the explicit `contexts=1` read, and asks each account for
        # `modelContexts` only when that declaration is `declared` (`include_model_contexts`). An ordinary session read
        # carries neither, so a window never rides a model or family list; a harness row that declares nothing is an
        # engine without the offers (`undeclared`), never an invented window list.
        declared = native.pop("model_contexts", None)
        offered = query.get("contexts") == ["1"]
        if offered:
            native["model_contexts"] = declared or "undeclared"
        if not (offered and native["model_contexts"] == "declared"):
            for account in native.get("model_catalog", {}).get("accounts") or []:
                if isinstance(account, dict) and isinstance(account.get("catalog"), dict):
                    account["catalog"].pop("modelContexts", None)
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


def recovery_refusal(path: str):
    """What the gateway answers for a route the recovering engine refuses: it admits its status and its recovery alone
    (Claudexor control-protocol.ts), and every other read or write is a 503 with this code."""
    code, words = "daemon_recovery_only", ("daemon is serving recovery only; product routes are closed until journal "
                                           "recovery completes")
    if path.startswith("/api/claudexor/maintenance/"):  # harness_maintenance.py: the engine's problem as it came
        return {"error": {"code": code, "message": words, "retryable": True, "context": {}, "fieldErrors": {},
                          "requiredActions": ["retry after recovery completes"], "evidenceRefs": []}}
    return {"error": words, "code": code, "required_actions": ["retry after recovery completes"]}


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

    def read_settings():
        """What a settings GET answers: the document with the read token of the roster in it, by the server's own rule
        (a roster write without one is not sent), and '' for a roster that was never saved. A scenario that serves a
        gateway's whole answer keeps that answer's token."""
        from ouroboros.configured_subagents import SUBAGENTS_SETTING
        from ouroboros.gateway.owner_settings import setting_tokens

        meta = settings.get("_meta") or {}
        tokens = meta.get("tokens") or {}
        if SUBAGENTS_SETTING in tokens:
            return settings
        return {SUBAGENTS_SETTING: "", **settings,
                "_meta": {**meta, "tokens": {**tokens, **setting_tokens(settings, (SUBAGENTS_SETTING,))}}}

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
        if (fixture["status"].get("daemon", {}).get("servingMode") == "recovery_only"
                and path.startswith(("/api/claudexor/maintenance/", "/api/claudexor/quota/refresh"))):
            if request.method == "POST":
                posts.append((path, request.post_data_json or {}))
            route.fulfill(status=503, json=recovery_refusal(path))
            return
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
                if payload.get("skipSubscriptionPresets"):
                    from ouroboros.gateway.onboarding import recovery_reviewers, with_factory_review_rows

                    body["model_settings"] = {}
                    catalog = payload.get("OUROBOROS_SUBAGENTS")
                    body["available_subagents"] = recovery_reviewers(catalog, payload) if catalog else (
                        with_factory_review_rows({"enabled": True, "items": []}, payload, recovery=True))
                elif not payload.get('subscriptionsConnected'):
                    body['model_settings'] = {key: payload.get(key, '') for key in body['model_settings']}
                    main = payload.get('OUROBOROS_MODEL')
                    # The endpoint mints the factory reviewer row of an API-only draft.
                    body['available_subagents'] = {'enabled': True, 'items': [{
                        'subagent_id': 'review-1', 'recommended_use': 'Independent review.', 'effort': 'high',
                        'route': {'kind': 'api_model', 'target_id': main},
                        'review_eligible': True, 'minted_from': 'factory_default'}] if main else []}
            elif path == "/api/onboarding/complete":
                assert "OUROBOROS_REVIEWER_SLOTS" not in payload, "the wizard never authors review lanes"
                if bootstrap["freshInstall"]:  # a used install names its list only where this run changed it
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
            body = {"harnesses": backend.get("programs", [])}  # the running engine's answer; none unless a test gives rows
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
                body = read_settings()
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


@pytest.fixture
def role_ui(subscription_ui):
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY, MODEL_ROLE_OPTION_KEYS

    ui = subscription_ui
    settings = ui["settings"]
    meta = settings["_meta"]
    # This fixture serves saved maps except for the retained tier's launch inputs.
    tiers = MODEL_PROCESSING_PREFERENCES_KEY
    settings.update(USE_LOCAL_LIGHT=False, USE_LOCAL_FALLBACK=False)
    # A real read has a token for every role's route and Local box; moving Main to another source holds its followers' too.
    for slot in meta["setup_contract"]["modelSlots"]:
        local = [f"USE_LOCAL_{slot['slot'].upper()}"] if slot.get("settingsToggleId") else []
        for key in (slot["settingKey"], *local):
            meta["tokens"][key] = f"fixture-{key.lower()}"

    def settings_route(route):
        if route.request.method == "POST":
            payload = route.request.post_data_json
            path = urlparse(route.request.url).path
            role = payload.get("role_options")
            if path == "/api/owner/safety-model" and not role:
                return route.fallback()
            ui["posts"].append((path, payload))
            fields = dict(payload["settings"]) if path == "/api/owner/safety-model" else {
                key: value for key, value in payload.items() if key not in ("if_unchanged", "role_options")}
            result = {"ok": True, "status": "saved", "saved": True, "restart_required": False}
            search = ('OUROBOROS_WEBSEARCH_BACKEND', 'OUROBOROS_WEBSEARCH_MODEL')
            if any(key in fields for key in search):
                tokens = ui['settings']['_meta']['tokens']
                if payload.get('if_unchanged') != {key: tokens[key] for key in search}:
                    route.fulfill(status=409, json={'saved': False, 'code': 'settings_changed_elsewhere'})
                    return
                result['changes'] = {}
                for key in fields.keys() & set(search):
                    tokens[key] += '-next'
                    result['changes'][key] = {'old': ui['settings'].get(key), 'new': fields[key], 'token': tokens[key]}
            if role:
                for key in fields.keys() & set(MODEL_ROLE_OPTION_KEYS):
                    assert list(fields[key]) == [role]
                    fields[key] = {**settings.get(key, {}), **fields[key]}
                    if key == tiers and (retained := meta.get("retained_tier")):
                        retained.update(launch=fields[key], chosen=sorted({*retained.get("chosen", []), role}))
                    meta["tokens"][key] += "-next"
                    result.setdefault("changes", {})[key] = {"withheld": "structure", "token": meta["tokens"][key]}
            settings.update(fields)
        else:
            saved = {key: list(settings[key]) for key in MODEL_ROLE_OPTION_KEYS if key in settings}
            if retained := meta.get("retained_tier"):
                saved[tiers] = retained.get("chosen", [])
            meta["role_options_saved"] = saved
            return route.fallback()  # the shared read, with the token of the roster it answers
        route.fulfill(content_type="application/json", body=json.dumps(result))

    ui["page"].route("**/api/settings", settings_route)
    ui["page"].route("**/api/owner/safety-model", settings_route)
    ui["page"].route("**/api/owner/runtime-mode", lambda route: route.fulfill(
        content_type="application/json", body=json.dumps({"ok": True, "saved": True,
            "runtime_mode": "advanced", "restart_required": False})))
    return ui


def open_agents(ui):
    """Settings › Agents: the list, once its heads are drawn."""
    page = ui["page"]
    page.goto(ui["url"] + "/#settings")
    open_settings(page, "agents").locator("[data-entry-id]").first.wait_for(state="visible")
    return page


def open_agent(ui, agent_id, *, fresh=True, settled=False):
    """One agent's page, opened from the list; returns the page's form (its `[data-subagent-row]`). The form stands at once
    as the last read of Settings has it and is drawn once more as the page's own read lands, with the words and the focus
    it holds: `settled` returns it after that, for a test that keeps its nodes."""
    page = open_agents(ui) if fresh else ui["page"]
    if not fresh:
        open_settings(page, "agents").locator("[data-entry-id]").first.wait_for(state="visible")
    if not settled:
        return open_entry(page, agent_id).locator("[data-subagent-row]")
    with page.expect_response(lambda answer: urlparse(answer.url).path == "/api/settings") as own:
        form = open_entry(page, agent_id).locator("[data-subagent-row]")
    own.value.finished()
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
    return form


def roster_writes(ui):
    """Every roster the owner transaction wrote, in order."""
    return [body["settings"]["OUROBOROS_SUBAGENTS"] for path, body in ui["posts"]
            if path == "/api/owner/safety-model" and "OUROBOROS_SUBAGENTS" in (body.get("settings") or {})]


def saved_catalog(ui):
    actors = roster_writes(ui)[-1]
    return json.loads(actors) if isinstance(actors, str) else actors
