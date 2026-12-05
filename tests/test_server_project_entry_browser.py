"""End-to-end browser tests for separate Ouroboros server Project entry and exact read-only reconnect.

Uses:
- A real destination Ouroboros server (``direct_server_with_data``, settled via ``settle_first_launch`` so it holds a
  stable proven ``profile_scope`` and passes readiness),
- A distinct source HTTP origin (a lightweight local HTTP server on a separate loopback port serving the same SPA
  static files with read-only stubs) to prove genuine cross-origin top-level navigation with zero CORS/proxy/local
  folder browsing,
- Synthetic project data only.
"""
from __future__ import annotations

import functools
import http.server
import json
import pathlib
import threading
from urllib.parse import parse_qs, urlparse

import pytest

from tests.test_ui_smoke_playwright import (
    direct_server_with_data,  # noqa: F401 - pytest fixture
    settle_first_launch,
)

pytestmark = [pytest.mark.ui_browser]


def _browser(pw, engine):
    try:
        return getattr(pw, engine).launch(headless=True)
    except Exception as exc:  # noqa: BLE001
        if "Executable doesn't exist" in str(exc):
            pytest.skip(f"Installed {engine} unavailable: {exc}")
        raise


def _start_source_origin(web_dir: pathlib.Path):
    """Minimal separate-origin HTTP server serving the client SPA + read-only boot endpoints (no CORS)."""
    web_root = str(web_dir)

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def translate_path(self, path):
            parsed = urlparse(path).path
            if parsed in ("", "/"):
                return str(web_dir / "index.html")
            if parsed.startswith("/static/"):
                return str(web_dir / parsed[len("/static/"):])
            return super().translate_path(path)

        def send_head(self):
            root = pathlib.Path(self.directory).resolve()
            candidate = pathlib.Path(self.translate_path(self.path)).resolve()
            if not candidate.is_relative_to(root) or not candidate.is_file():
                self.send_error(404)
                return None
            return super().send_head()

        def do_GET(self):  # noqa: N802
            parsed = urlparse(self.path).path
            if parsed == "/api/onboarding":
                self.send_response(204)
                self.end_headers()
                return
            if parsed == "/api/state":
                self._json({"supervisor_ready": True, "projects": [], "project_chat_ids": [], "active_chat_activities": []})
                return
            if parsed == "/api/ui/preferences":
                self._json({})
                return
            if parsed == "/api/ui/i18n":
                self._json({"language": "en", "english": True, "revision": 1, "entries": {}})
                return
            if parsed == "/api/health":
                self._json({"status": "ok", "version": "test", "abi_version": "7.0"})
                return
            if parsed == "/api/chat/history":
                self._json({"messages": [], "has_more": False})
                return
            super().do_GET()

        def _json(self, payload):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = http.server.ThreadingHTTPServer(("localhost", 0), functools.partial(Handler, directory=web_root))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://localhost:{server.server_address[1]}"


def _start_old_ui_origin(tmp_path: pathlib.Path):
    """Genuine static HTTP handler serving a small regular synthetic old UI tree lacking project-entry-v1.html."""
    old_web = tmp_path / "old_ui_web"
    old_web.mkdir(exist_ok=True)
    (old_web / "index.html").write_text(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Older Ouroboros</title></head>"
        "<body><main id='old-ui-root'>Older server home</main></body></html>",
        encoding="utf-8",
    )
    return _start_source_origin(old_web)


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_separate_origin_create_copy_save_reload_and_fresh_reopen(direct_server_with_data, engine):  # noqa: F811
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import expect, sync_playwright

    settle_first_launch(direct_server_with_data)
    dest_url = direct_server_with_data["url"].rstrip("/")
    dest_host = urlparse(dest_url).netloc
    source_server, source_url = _start_source_origin(pathlib.Path(direct_server_with_data["repo_dir"]) / "web")
    assert urlparse(source_url).netloc != dest_host

    try:
        with sync_playwright() as pw:
            browser = _browser(pw, engine)
            try:
                # 1. Source origin: New project -> Another server (no local folder browsing, no local create).
                src_ctx = browser.new_context(viewport={"width": 1280, "height": 800})
                src = src_ctx.new_page()
                src_fs_calls = []
                src_creates = []
                src_cross_origin_fetches = []
                src.on("request", lambda req: (
                    src_fs_calls.append(req.url) if "/api/fs/dirs" in req.url else None,
                    src_creates.append(req.url) if req.method == "POST" and "/api/projects" in req.url else None,
                    src_cross_origin_fetches.append((req.resource_type, req.url))
                    if req.resource_type in ("fetch", "xhr") and urlparse(req.url).netloc == dest_host else None,
                ))
                src.goto(f"{source_url}/", wait_until="domcontentloaded")
                src.wait_for_selector("#nav-projects-add")
                src.locator("#nav-projects-add").click()
                dialog = src.locator(".new-project-dialog")
                expect(dialog).to_be_visible()
                dialog.locator('[data-np-where="server"]').click()
                expect(dialog.locator("[data-np-local]")).to_be_hidden()
                expect(dialog.locator("[data-np-server]")).to_be_visible()
                expect(dialog.locator(".ui-modal-actions [data-primary]")).to_have_count(1)
                expect(dialog.locator(".ui-modal-actions [data-primary]")).to_be_visible()
                expect(dialog.locator("[data-sp-primary][data-primary]")).to_contain_text("Open server")
                expect(dialog.locator("[data-sp-secondary]")).to_contain_text("New project on server")
                assert dialog.locator(".ui-modal-actions button:not(.btn-default)").count() == 0

                # Enter destination server origin and click secondary New project on server -> opens real popup/tab to versioned entry.
                dialog.locator("[data-sp-input]").fill(dest_url)
                dialog.locator("[data-sp-label]").fill("Synthetic Server")
                with src_ctx.expect_page() as dest_page_info:
                    dialog.locator("[data-sp-secondary]").click()
                dest = dest_page_info.value
                assert not src_fs_calls, f"Server mode must never browse local folders: {src_fs_calls}"
                assert not src_creates, f"Server mode must never create locally: {src_creates}"
                assert not src_cross_origin_fetches, f"Must never perform cross-origin fetch/xhr: {src_cross_origin_fetches}"

                # 2. Real navigation through /static/project-entry-v1.html?ouro_new_project=1 lands on native New project
                #    naming the destination server and creates nothing until the user clicks Create project.
                dest_dialog = dest.locator(".new-project-dialog")
                expect(dest_dialog).to_be_visible(timeout=15_000)
                expect(dest_dialog.locator("[data-np-title]")).to_contain_text(f"New project on {dest_host}")
                expect(dest_dialog.locator("[data-np-server-context]")).to_be_visible()
                expect(dest_dialog.locator(".ui-modal-actions [data-primary]")).to_have_count(1)
                expect(dest_dialog.locator("[data-np-create][data-primary]")).to_be_visible()
                assert "ouro_new_project" not in dest.url, f"one-shot create param must clear: {dest.url}"

                # Switching from This server to Another server hides server-A disclosure and resets the title.
                dest_dialog.locator('[data-np-where="server"]').click()
                expect(dest_dialog.locator("[data-np-title]")).to_have_text("New project")
                expect(dest_dialog.locator("[data-np-server-context]")).to_be_hidden()
                expect(dest_dialog.locator(".ui-modal-actions [data-primary]")).to_have_count(1)
                expect(dest_dialog.locator("[data-sp-primary][data-primary]")).to_contain_text("Open server")
                assert dest_dialog.locator(".ui-modal-actions button:not(.btn-default)").count() == 0
                dest_dialog.locator('[data-np-where="local"]').click()
                expect(dest_dialog.locator("[data-np-title]")).to_contain_text(f"New project on {dest_host}")
                expect(dest_dialog.locator("[data-np-server-context]")).to_be_visible()

                # Override clipboard on destination page (executable JS) and create synthetic server project.
                dest.evaluate("""(() => {
                    window.__copiedLink = '';
                    Object.defineProperty(navigator, 'clipboard', {
                        configurable: true,
                        value: { writeText: async (text) => { window.__copiedLink = String(text); } },
                    });
                })()""")
                dest_dialog.locator("[data-np-name]").fill("Overnight Server Project")
                dest_dialog.locator("[data-np-create]").click()
                expect(dest.locator("#project-panel")).to_be_visible(timeout=10_000)
                expect(dest.locator("#project-panel-title")).to_have_text("Overnight Server Project")

                # 3. Copy versioned exact project permalink from row menu.
                page_scope = dest.evaluate("document.querySelector('meta[name=\"ouroboros-chat-preview-scope\"]')?.content || ''")
                assert len(page_scope) == 16, page_scope
                row = dest.locator("#nav-projects-list .nav-project-item").filter(has_text="Overnight Server Project").first
                row.hover()
                row.locator(".nav-project-kebab").click()
                menu = dest.locator("body > .project-row-menu")
                expect(menu).to_be_visible()
                menu.locator('[data-prm="copy-link"]').click()
                dest.wait_for_function("() => Boolean(window.__copiedLink)", timeout=5_000)
                permalink = dest.evaluate("window.__copiedLink")
                parsed = urlparse(permalink)
                qs = parse_qs(parsed.query)
                assert parsed.path == "/static/project-entry-v1.html", permalink
                assert qs.get("ouro_scope") == [page_scope], (permalink, page_scope)
                assert qs.get("ouro_project") and int(qs["ouro_room"][0]) > 1, permalink
                dest.close()

                # 4. Source origin saves the copied permalink in the unified list (no raw scope hash in primary text)
                #    and reopens it via real top-level navigation.
                src.locator("#nav-projects-add").click()
                dialog = src.locator(".new-project-dialog")
                dialog.locator('[data-np-where="server"]').click()
                dialog.locator("[data-sp-input]").fill(permalink)
                dialog.locator("[data-sp-label]").fill("Morning Return")
                dialog.locator("[data-sp-secondary]").click()  # Save
                saved_row = dialog.locator(".ui-row[data-sp-entry-key]").filter(has_text="Morning Return").first
                expect(saved_row).to_be_visible()
                assert page_scope[:8] not in saved_row.inner_text()
                with src_ctx.expect_page() as reopened_info:
                    saved_row.locator("[data-sp-row-reopen]").click()
                reopened = reopened_info.value
                reopen_mutations = []
                reopened.on("request", lambda req: reopen_mutations.append((req.method, req.url))
                            if req.method == "POST" and ("/api/projects" in req.url or "/api/tasks" in req.url) else None)
                expect(reopened.locator("#project-panel")).to_be_visible(timeout=15_000)
                expect(reopened.locator("#project-panel-title")).to_have_text("Overnight Server Project")
                # Scoped versioned permalink is retained in the address bar for reload/bookmark/session restore.
                reopened.wait_for_function("() => window.location.pathname === '/static/project-entry-v1.html'", timeout=5_000)
                assert urlparse(reopened.url).path == "/static/project-entry-v1.html", reopened.url
                assert parse_qs(urlparse(reopened.url).query).get("ouro_scope") == [page_scope], reopened.url

                # 5. Browser reload re-verifies and reopens the exact Project without creating or resending anything.
                reopened.reload(wait_until="domcontentloaded")
                expect(reopened.locator("#project-panel")).to_be_visible(timeout=15_000)
                expect(reopened.locator("#project-panel-title")).to_have_text("Overnight Server Project")
                assert not reopen_mutations, f"Reopen/reload must never mutate: {reopen_mutations}"
                src_ctx.close()

                # 6. Fresh browser context (after sleep / session restore) opens permalink read-only with zero mutations.
                fresh_ctx = browser.new_context(viewport={"width": 1280, "height": 800})
                fresh = fresh_ctx.new_page()
                fresh_mutations = []
                fresh.on("request", lambda req: fresh_mutations.append((req.method, req.url))
                         if req.method == "POST" and ("/api/projects" in req.url or "/api/tasks" in req.url) else None)
                fresh.goto(permalink, wait_until="domcontentloaded")
                expect(fresh.locator("#project-panel")).to_be_visible(timeout=15_000)
                expect(fresh.locator("#project-panel-title")).to_have_text("Overnight Server Project")
                fresh.wait_for_function("() => window.location.pathname === '/static/project-entry-v1.html'", timeout=5_000)
                assert urlparse(fresh.url).path == "/static/project-entry-v1.html", fresh.url
                assert not fresh_mutations, f"Fresh reopen must never mutate: {fresh_mutations}"
                fresh_ctx.close()
            finally:
                browser.close()
    finally:
        source_server.shutdown()
        source_server.server_close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_versioned_entry_fails_closed_on_old_server_missing_answer_scope_and_mismatches(direct_server_with_data, tmp_path, engine):  # noqa: F811
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import expect, sync_playwright

    settle_first_launch(direct_server_with_data)
    server_url = direct_server_with_data["url"].rstrip("/")
    old_server, old_url = _start_old_ui_origin(tmp_path)

    try:
        with sync_playwright() as pw:
            browser = _browser(pw, engine)
            try:
                ctx = browser.new_context(viewport={"width": 1280, "height": 800})
                page = ctx.new_page()
                page.goto(f"{server_url}/", wait_until="domcontentloaded")
                page.wait_for_selector("#nav-projects-add")
                created = page.evaluate("""async () => {
                    const res = await fetch('/api/projects', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ name: 'Scope Bound Project', no_folder: true }),
                    });
                    const body = await res.json();
                    const scope = document.querySelector('meta[name="ouroboros-chat-preview-scope"]')?.content || '';
                    return { project: body.project, scope };
                }""")
                pid = created["project"]["id"]
                room = created["project"]["chat_id"]
                scope = created["scope"]
                other_scope = ("0" if scope[0] != "0" else "1") + scope[1:]
                ctx.close()

                # 1. Versioned entry path is a genuine 404 on an older static UI server (while '/' still serves old UI).
                old_ctx = browser.new_context(viewport={"width": 1280, "height": 800})
                old_page = old_ctx.new_page()
                home_resp = old_page.goto(f"{old_url}/", wait_until="domcontentloaded")
                assert home_resp.status == 200
                expect(old_page.locator("#old-ui-root")).to_be_visible()
                resp = old_page.goto(f"{old_url}/static/project-entry-v1.html?ouro_project={pid}&ouro_room={room}&ouro_scope={scope}")
                assert resp.status == 404
                assert old_page.locator("#project-panel").count() == 0
                old_ctx.close()

                # 2. Mismatched profile, room, absent project, and malformed link stay on entry page with clear status and only appropriate visible actions.
                cases = [
                    ("recreated_scope", f"{server_url}/static/project-entry-v1.html?ouro_project={pid}&ouro_room={room}&ouro_scope={other_scope}", "different server data profile", False),
                    ("wrong_room", f"{server_url}/static/project-entry-v1.html?ouro_project={pid}&ouro_room={room + 999}&ouro_scope={scope}", "does not match", False),
                    ("absent_project", f"{server_url}/static/project-entry-v1.html?ouro_project=missing-proj-xyz&ouro_room=99&ouro_scope={scope}", "was not found", True),
                    ("missing_scope", f"{server_url}/static/project-entry-v1.html?ouro_project={pid}&ouro_room={room}", "missing its server profile", False),
                ]
                for label, bad_url, expected_text, expect_retry in cases:
                    c = browser.new_context(viewport={"width": 1280, "height": 800})
                    p = c.new_page()
                    mutations = []
                    p.on("request", lambda req: mutations.append((req.method, req.url))
                         if req.method == "POST" and ("/api/projects" in req.url or "/api/tasks" in req.url) else None)
                    p.goto(bad_url, wait_until="domcontentloaded")
                    expect(p.locator("[data-entry-status]")).to_contain_text(expected_text, timeout=10_000)
                    expect(p.locator("[data-entry-home]")).to_be_visible()
                    expect(p.locator("[data-entry-setup]")).to_be_hidden()
                    if expect_retry:
                        expect(p.locator("[data-entry-retry]")).to_be_visible()
                        expect(p.locator("[data-entry-retry][data-primary]")).to_be_visible()
                    else:
                        expect(p.locator("[data-entry-retry]")).to_be_hidden()
                        expect(p.locator("[data-entry-home][data-primary]")).to_be_visible()
                    expect(p.locator(".ui-section-actions[data-entry-actions] [data-primary]")).to_have_count(1)
                    assert p.locator("[data-entry-actions] .btn:not(.btn-default)").count() == 0
                    assert urlparse(p.url).path == "/static/project-entry-v1.html", (label, p.url)
                    assert p.locator("#page-chat").count() == 0, f"{label} must not pretend Main is the requested room"
                    assert not mutations, f"{label} must never mutate: {mutations}"
                    c.close()

                # 3. Missing answer.profile_scope on GET /api/projects?id=... fails closed even when document has old scope meta.
                c = browser.new_context(viewport={"width": 1280, "height": 800})
                p = c.new_page()
                p.route(
                    "**/api/projects?id=*",
                    lambda route: route.fulfill(
                        status=200,
                        content_type="application/json",
                        body=json.dumps({"projects": [{"id": pid, "name": "Scope Bound Project", "chat_id": room, "lifecycle": "active"}]}),
                    ),
                )
                # Hit root directly so the serving document HAS the matching <meta name="ouroboros-chat-preview-scope">:
                p.goto(f"{server_url}/?ouro_project={pid}&ouro_room={room}&ouro_scope={scope}", wait_until="domcontentloaded")
                expect(p.locator(".confirm-dialog")).to_contain_text("did not confirm its data profile", timeout=10_000)
                expect(p.locator("#project-panel")).to_be_hidden()
                c.close()

                # 4. Storage write failure is reported truthfully in Another server mode.
                sc = browser.new_context(viewport={"width": 1280, "height": 800})
                sp = sc.new_page()
                sp.add_init_script("(() => { Storage.prototype.setItem = () => { throw new Error('QuotaExceededError'); }; })()")
                sp.goto(f"{server_url}/", wait_until="domcontentloaded")
                sp.wait_for_selector("#nav-projects-add")
                sp.locator("#nav-projects-add").click()
                dlg = sp.locator(".new-project-dialog")
                dlg.locator('[data-np-where="server"]').click()
                dlg.locator("[data-sp-input]").fill(f"{server_url}/static/project-entry-v1.html?ouro_project={pid}&ouro_room={room}&ouro_scope={scope}")
                dlg.locator("[data-sp-secondary]").click()  # Save
                expect(dlg.locator("[data-sp-error]")).to_contain_text("Could not save")
                sc.close()
            finally:
                browser.close()
    finally:
        old_server.shutdown()
        old_server.server_close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_superseded_boot_navigation_observer_entry_setup_intent_and_i18n(direct_server_with_data, engine):  # noqa: F811
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import expect, sync_playwright

    settle_first_launch(direct_server_with_data)
    server_url = direct_server_with_data["url"].rstrip("/")
    server_host = urlparse(server_url).netloc

    with sync_playwright() as pw:
        browser = _browser(pw, engine)
        try:
            ctx = browser.new_context(viewport={"width": 1280, "height": 800})
            page = ctx.new_page()
            page.goto(f"{server_url}/", wait_until="domcontentloaded")
            page.wait_for_selector("#nav-projects-add")
            created = page.evaluate("""async () => {
                const res = await fetch('/api/projects', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ name: 'Observer And Supersede Project', no_folder: true }),
                });
                const body = await res.json();
                const scope = document.querySelector('meta[name="ouroboros-chat-preview-scope"]')?.content || '';
                return { project: body.project, scope };
            }""")
            pid = created["project"]["id"]
            room = created["project"]["chat_id"]
            scope = created["scope"]
            ctx.close()

            # 1. Pending boot room navigation superseded by clicking Settings clears boot query so reload does not jump back.
            sup_ctx = browser.new_context(viewport={"width": 1280, "height": 800})
            sup = sup_ctx.new_page()
            sup.add_init_script(f"""(() => {{
                if (window.sessionStorage.getItem('__boot_gate_done') === '1') return;
                const origFetch = window.fetch.bind(window);
                window.__bootLookupStarted = false;
                let release = null;
                const gate = new Promise((resolve) => {{ release = resolve; }});
                window.__releaseBootLookup = () => {{
                    window.sessionStorage.setItem('__boot_gate_done', '1');
                    release?.();
                }};
                window.fetch = async (input, init) => {{
                    const url = typeof input === 'string' ? input : (input?.url || '');
                    if (url.includes('/api/projects?id={pid}')) {{
                        window.__bootLookupStarted = true;
                        const res = await origFetch(input, init);
                        await gate;
                        return res;
                    }}
                    return origFetch(input, init);
                }};
            }})()""")
            sup.goto(f"{server_url}/?ouro_project={pid}&ouro_room={room}&ouro_scope={scope}", wait_until="domcontentloaded")
            sup.wait_for_function("() => window.__bootLookupStarted === true", timeout=10_000)
            sup.locator('[data-nav-page="settings"]').click()
            expect(sup.locator("#page-settings.active")).to_be_visible(timeout=10_000)
            assert "ouro_project" not in sup.url, f"superseded boot query must clear immediately: {sup.url}"
            assert urlparse(sup.url).path == "/", sup.url
            sup.evaluate("window.__releaseBootLookup()")
            sup.wait_for_timeout(300)
            expect(sup.locator("#project-panel")).to_be_hidden()
            expect(sup.locator("#page-settings.active")).to_be_visible()
            sup.reload(wait_until="domcontentloaded")
            sup.wait_for_selector("#nav-projects-add", timeout=10_000)
            sup.wait_for_timeout(300)
            expect(sup.locator("#project-panel")).to_be_hidden()
            assert "ouro_project" not in sup.url
            sup_ctx.close()

            # 2. Observer mode (?observer=1) survives /static/project-entry-v1.html -> / redirect and never ACKs reads.
            obs_ctx = browser.new_context(viewport={"width": 1280, "height": 800})
            obs = obs_ctx.new_page()
            read_acks = []

            def _record_ack(req):
                if req.method != "POST":
                    return
                if "/api/chat/shared_read" in req.url:
                    read_acks.append((req.url, req.post_data))
                elif "/api/ui/preferences" in req.url and req.post_data:
                    if any(k in req.post_data for k in ("project_seen_revision", "main_seen_revision")):
                        read_acks.append((req.url, req.post_data))

            obs.on("request", _record_ack)
            obs.goto(
                f"{server_url}/static/project-entry-v1.html?ouro_project={pid}&ouro_room={room}&ouro_scope={scope}&observer=1",
                wait_until="domcontentloaded",
            )
            expect(obs.locator("#project-panel")).to_be_visible(timeout=15_000)
            expect(obs.locator("#project-panel-title")).to_have_text("Observer And Supersede Project")
            assert obs.evaluate("window.sessionStorage.getItem('ouroboros.observer')") == "1"
            obs.wait_for_timeout(400)
            assert not read_acks, f"Observer navigation must never ACK unread state: {read_acks}"
            obs_ctx.close()

            # 3. Normal entry -> open room -> leave via x / Escape / Settings / native Back (incl. after reload) settles cleanly and reload stays out.
            entry_permalink = f"{server_url}/static/project-entry-v1.html?ouro_project={pid}&ouro_room={room}&ouro_scope={scope}"
            for leave_mode in ("close_button", "escape", "settings", "browser_back", "reload_then_close"):
                lc = browser.new_context(viewport={"width": 1280, "height": 800})
                lp = lc.new_page()
                lp.goto(entry_permalink, wait_until="domcontentloaded")
                expect(lp.locator("#project-panel")).to_be_visible(timeout=15_000)
                expect(lp.locator("#project-panel-title")).to_have_text("Observer And Supersede Project")
                lp.wait_for_function("() => window.location.pathname === '/static/project-entry-v1.html'", timeout=5_000)

                if leave_mode == "reload_then_close":
                    lp.reload(wait_until="domcontentloaded")
                    expect(lp.locator("#project-panel")).to_be_visible(timeout=15_000)
                    lp.wait_for_function("() => window.location.pathname === '/static/project-entry-v1.html'", timeout=5_000)
                    lp.locator("#project-panel-close").click()
                elif leave_mode == "close_button":
                    lp.locator("#project-panel-close").click()
                elif leave_mode == "escape":
                    lp.keyboard.press("Escape")
                elif leave_mode == "settings":
                    lp.locator('[data-nav-page="settings"]').click()
                    expect(lp.locator("#page-settings.active")).to_be_visible(timeout=10_000)
                elif leave_mode == "browser_back":
                    lp.go_back()

                expect(lp.locator("#project-panel")).to_be_hidden(timeout=10_000)
                lp.wait_for_timeout(250)  # allow layers.js sentinel history.back()/popstate to settle
                assert urlparse(lp.url).path == "/", (leave_mode, lp.url)
                assert "ouro_project" not in lp.url, (leave_mode, lp.url)
                lp.reload(wait_until="domcontentloaded")
                lp.wait_for_selector("#nav-projects-add", timeout=10_000)
                lp.wait_for_timeout(300)
                expect(lp.locator("#project-panel")).to_be_hidden()
                assert "ouro_project" not in lp.url, (leave_mode, lp.url)
                lc.close()

            # 4. Standalone setup readiness links to native root '/?...' preserving intent + observer=1 and opens the real native setup overlay.
            setup_ctx = browser.new_context(viewport={"width": 1280, "height": 800})
            setup_ctx.route("**/api/onboarding", lambda route: route.fulfill(status=200, content_type="application/json", body="{}"))
            setup_page = setup_ctx.new_page()
            setup_page.goto(f"{server_url}/static/project-entry-v1.html?ouro_new_project=1&observer=1", wait_until="domcontentloaded")
            expect(setup_page.locator("[data-entry-setup]")).to_be_visible(timeout=10_000)
            expect(setup_page.locator("[data-entry-home]")).to_be_visible()
            expect(setup_page.locator("[data-entry-retry]")).to_be_visible()
            setup_href = setup_page.locator("[data-entry-setup]").get_attribute("href") or ""
            assert setup_href == "/?ouro_new_project=1&observer=1", setup_href
            expect(setup_page.locator(".ui-section-actions[data-entry-actions] [data-primary]")).to_have_count(1)
            expect(setup_page.locator("[data-entry-setup][data-primary]")).to_be_visible()
            assert setup_page.locator("[data-entry-actions] .btn:not(.btn-default)").count() == 0
            setup_page.locator("[data-entry-setup]").click()
            expect(setup_page.locator("#onboarding-overlay")).to_be_visible(timeout=15_000)
            assert parse_qs(urlparse(setup_page.url).query).get("ouro_new_project") == ["1"], setup_page.url
            assert setup_page.evaluate("window.sessionStorage.getItem('ouroboros.observer')") == "1"
            setup_ctx.close()

            # 5. Non-English i18n translates start/recovery copy on /static/project-entry-v1.html without leaking hosts/ids.
            i18n_ctx = browser.new_context(viewport={"width": 1280, "height": 800})
            i18n_page = i18n_ctx.new_page()
            miss_payloads = []
            i18n_page.route(
                "**/api/ui/i18n",
                lambda route: route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps({
                        "language": "ru",
                        "english": False,
                        "revision": 9,
                        "entries": {
                            "Checking {host}…": {"text": "Проверяем {host}…"},
                            "Project could not be opened": {"text": "Не удалось открыть проект"},
                            "Project “{name}” was not found on this server.": {"text": "Проект «{name}» не найден на этом сервере."},
                            "Open server home": {"text": "Открыть главную сервера"},
                            "Try again": {"text": "Повторить"},
                        },
                    }),
                ),
            )
            i18n_page.route(
                "**/api/ui/i18n/missing",
                lambda route: (miss_payloads.append(route.request.post_data or ""), route.fulfill(status=200, content_type="application/json", body='{"ok":true}')),
            )
            i18n_page.goto(
                f"{server_url}/static/project-entry-v1.html?ouro_project=missing-proj-i18n&ouro_room=99&ouro_scope={scope}",
                wait_until="domcontentloaded",
            )
            expect(i18n_page.locator("[data-entry-title]")).to_have_text("Не удалось открыть проект", timeout=10_000)
            expect(i18n_page.locator("[data-entry-status]")).to_have_text("Проект «missing-proj-i18n» не найден на этом сервере.", timeout=10_000)
            expect(i18n_page.locator("[data-entry-retry]")).to_have_text("Повторить")
            expect(i18n_page.locator("[data-entry-home]")).to_have_text("Открыть главную сервера")
            i18n_page.wait_for_timeout(1700)
            joined_misses = "\n".join(miss_payloads)
            assert "missing-proj-i18n" not in joined_misses, joined_misses
            assert server_host not in joined_misses, joined_misses
            i18n_ctx.close()
        finally:
            browser.close()
