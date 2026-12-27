"""First-run named servers through the real atomic writer and Settings readback."""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread

import pytest
from tests._wizard_walk import untick_starter_skills, walk

from ouroboros.test_evidence import diagnostic_directory
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data
from tests.settings_browser_helpers import open_settings
from tests.ui_console_errors import record_console_errors, record_failed_loads, unexpected_console_errors

pytestmark = [pytest.mark.ui_browser]

_ADD_COMPATIBLE = '[data-connection-add="openai-compatible"]:not([data-connection-preset])'


@contextmanager
def _server():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            calls.append({"path": self.path, "authorization": self.headers.get("Authorization")})
            # At /props it names its program as llama.cpp does: a private server that names none sends only with
            # its connection's consent (ouroboros/llm_ollama_guard.py), and this journey is about routes and keys.
            body = json.dumps({"default_generation_settings": {"n_ctx": 2_000_000}, "total_slots": 1}
                              if self.path == "/props" else {"data": [{"id": "same-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            calls.append({"path": self.path, "authorization": self.headers.get("Authorization"), "model": body.get("model")})
            data = json.dumps({"id": "fixture", "choices": [{"message": {"role": "assistant", "content": "OK"}}],
                               "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


# What a stand-in provider answers each key with; any key not here is refused, as a mistyped one is, and `_SLOW` only once
# the test lets it.
_ANSWERS = {"fixture-paid": 200, "fixture-unpaid": 402, "fixture-busy": 429, "fixture-down": 500}
_SLOW = "fixture-mistyped-slow"


@contextmanager
def _provider():
    """A provider of an OpenAI-shaped chat that knows its keys: its address, the keys it was asked with, the event its
    answer about `_SLOW` waits for, and the call that takes it off the network."""
    asked, answer = [], Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            key = self.headers.get("Authorization", "").removeprefix("Bearer ")
            asked.append(key)
            if key == _SLOW:
                answer.wait(timeout=60)
            status = _ANSWERS.get(key, 401)
            body = json.dumps({"id": "fixture", "object": "chat.completion", "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}} if status == 200
                else {"error": {"message": "fixture"}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def leave():
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", asked, answer, leave
    finally:
        leave()


def _frame(page, evidence, name):
    page.screenshot(path=str(evidence / f"{name}.png"), animations="disabled")
    return page.evaluate("""() => ({viewport: [innerWidth, innerHeight],
        body: [document.body.clientWidth, document.body.scrollWidth],
        scrollBodies: [...document.querySelectorAll('[data-settings-page], .wizard-content')]
            .filter(el => el.getBoundingClientRect().width).map(el => [el.clientWidth, el.scrollWidth]),
        overflow: [...document.querySelectorAll('input, select, .connection-row, .settings-provider-card')]
            .filter(el => el.getBoundingClientRect().width && el.getBoundingClientRect().right > innerWidth + 1)
            .map(el => ({tag: el.tagName, id: el.id, right: el.getBoundingClientRect().right}))})""")


def _open_compatible_card(page):
    """With settings.json gone the wizard's own read finds no route (#4149: the process mirror of the deleted document no
    longer poses as launch environment), so "API keys and local models" and its compatible card start closed: open them as an
    owner would."""
    page.locator("[data-collapse='api-access'] > summary").click()
    toggle = page.locator('[data-provider-card="compatible"] [data-provider-toggle]')
    if toggle.get_attribute("aria-expanded") != "true":
        toggle.click()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_first_run_named_servers_keep_routes_and_credentials_in_settings(direct_server_with_data, tmp_path, engine):
    from playwright.sync_api import expect, sync_playwright

    ui = direct_server_with_data
    evidence = diagnostic_directory(tmp_path / "frames", f"named-servers-{engine}", publish=True)
    # The running fixture owns this isolated root. Absence is the actual first-install proof.
    (ui["data_dir"] / "settings.json").unlink()
    report = {"candidate_identity": ui["candidate_identity"], "sentinel": ui["candidate_sentinel"].decode(),
              "version": ui["candidate_version"], "engine": engine, "frames": {}}
    with _server() as (alpha_url, alpha_calls), _server() as (beta_url, beta_calls), sync_playwright() as pw:
        browser = getattr(pw, engine).launch(headless=True)
        context = browser.new_context(viewport={"width": 1360, "height": 900}, device_scale_factor=2)
        page = context.new_page()
        errors, failed = record_console_errors(page), record_failed_loads(page)
        # These are deliberate no-engine fixture reads; retain all raw diagnostics below.
        page.goto(ui["url"] + "/onboarding", wait_until="networkidle")
        _open_compatible_card(page)
        expect(page.locator(_ADD_COMPATIBLE)).to_be_visible()
        # The card's shared renderer resolves assets beside its own builtin module,
        # independently of the main interface's selected /static tree.
        icon = page.locator('[data-provider-card="compatible"] .settings-provider-icon')
        expect(icon).to_have_attribute('src', ui["url"] + '/onboarding/static/providers/openai-compatible.svg')
        assert icon.evaluate('(img) => img.complete && img.naturalWidth > 0')
        default = page.locator('[data-connection-row][data-kind="openai-compatible"][data-builtin="1"]')
        expect(default.locator('[data-connection-status]')).to_have_text('No key')  # a first install starts with no route
        page.locator('#s-openai-compatible-base-url').fill(alpha_url)  # the owner types one: an unsaved draft
        page.locator('#s-openai-compatible-key').fill('typed')
        expect(default.locator('[data-connection-status]')).to_have_text('Not saved')
        page.locator('#s-openai-compatible-base-url').fill('')  # and takes it back: the baseline again
        page.locator('#s-openai-compatible-key').fill('')
        expect(default.locator('[data-connection-status]')).to_have_text('No key')
        report['cleared_default'] = {
            'base_url': default.locator('[data-connection-field="base_url"]').input_value(),
            'status': default.locator('[data-connection-status]').inner_text(),
        }
        for label, url, key in (("Local reasoning server with a long descriptive name", alpha_url, ""),
                                ("Research server", beta_url, "b")):
            page.locator(_ADD_COMPATIBLE).click()
            row = page.locator('[data-connection-row][data-uid]').last
            row.locator('[data-connection-field="base_url"]').fill(url)
            expect(page.locator('#next-btn')).to_be_disabled()
            row.locator('[data-connection-label]').fill(label)
            row.locator('[data-connection-field="api_key"]').fill(key)
        for theme in ("light", "dark"):
            page.evaluate("theme => document.documentElement.dataset.theme = theme", theme)
            page.locator('[data-provider-card="compatible"]').scroll_into_view_if_needed()
            report["frames"][f"accounts-{theme}"] = _frame(page, evidence, f"after-accounts-{theme}")
        page.click('#next-btn')
        page.wait_for_selector('[data-model-role="main"]')
        expect(page.locator('[data-model-role="heavy"], #s-model-heavy')).to_have_count(0)
        # Names are derived by the shared editor; read the exact saved values, never invent a second slugger.
        choices = page.locator('[data-model-role="main"] [data-model-role-source] option').evaluate_all(
            "nodes => nodes.map(n => n.value).filter(v => v.startsWith('api:openai-compatible@'))")
        assert len(choices) == 2
        sources = [choice.removeprefix('api:') for choice in choices]
        for role, source in zip(("main", "light"), sources):
            page.locator(f'[data-model-role="{role}"] [data-model-role-source]').select_option('api:' + source)
            page.locator('#compatible-model-source').select_option(source)
            with page.expect_response('**/api/openai-compatible/models') as discovery:
                page.click('#load-compatible-models')
            assert discovery.value.status == 200
            field = page.locator(f'[data-model-role="{role}"] [data-model-role-model]')
            if role == 'main':
                field.click()
                page.get_by_role('option', name='same-model', exact=True).click()
            else:
                field.fill('same-model')  # manual IDs stay valid even without discovery
        # Fallback is an explicit connection+model choice, independent of Main's identical model ID.
        page.locator('[data-model-role-group="fallback"] [data-model-add]').click()
        fallback = page.locator('[data-model-role-group="fallback"] [data-model-role]')
        expect(fallback).to_have_count(1)
        fallback.locator('[data-model-role-source]').select_option('api:' + sources[1])
        fallback.locator('[data-model-role-model]').fill('same-model')
        fallback_route = sources[1] + '::same-model'
        assert alpha_calls and beta_calls
        assert all(call['authorization'] is None for call in alpha_calls)
        assert all(call['authorization'] == 'Bearer b' for call in beta_calls)
        # An endpoint may have no model-list API. A failed lookup cannot erase the manual model.
        page.route('**/api/openai-compatible/models', lambda route: route.fulfill(
            status=502, json={"error": "Model discovery unavailable in fixture"}))
        page.click('#load-compatible-models')
        expect(page.locator('#compatible-load-status')).to_contain_text('You can type a model ID below.')
        expect(page.locator('[data-model-role="light"] [data-model-role-model]')).to_have_value('same-model')
        for theme in ('light', 'dark'):
            page.evaluate('theme => document.documentElement.dataset.theme = theme', theme)
            report['frames'][f'discovery-failure-{theme}'] = _frame(page, evidence, f'after-discovery-failure-{theme}')
        page.unroute('**/api/openai-compatible/models')
        # Back keeps both rows and their immutable names; editing a display label keeps Light's identity.
        page.click('#back-btn')
        beta = page.locator('[data-connection-row][data-uid]').last
        beta.locator('[data-connection-label]').fill('Research server renamed')
        beta.locator('.secret-toggle').click()
        expect(beta.locator('.settings-secret-value')).to_have_text('b')
        beta.locator('.secret-toggle').click()
        page.click('#next-btn')
        for role, source in zip(("main", "light"), sources):
            expect(page.locator(f'[data-model-role="{role}"] [data-model-role-source]')).to_have_value('api:' + source)
            expect(page.locator(f'[data-model-role="{role}"] [data-model-role-model]')).to_have_value('same-model')
        expect(fallback.locator('[data-model-role-source]')).to_have_value('api:' + sources[1])
        expect(fallback.locator('[data-model-role-model]')).to_have_value('same-model')
        for theme in ("light", "dark"):
            page.evaluate("theme => document.documentElement.dataset.theme = theme", theme)
            report["frames"][f"models-{theme}"] = _frame(page, evidence, f"after-models-{theme}")
            fallback.scroll_into_view_if_needed()
            report['frames'][f'fallback-{theme}'] = _frame(page, evidence, f'after-fallback-{theme}')
            page.evaluate('window.scrollTo(0, 0)')
        page.set_viewport_size({'width': 390, 'height': 844})
        report['frames']['narrow-models'] = _frame(page, evidence, 'after-models-narrow')
        page.set_viewport_size({'width': 1360, 'height': 900})
        page.click('#next-btn')  # Review
        page.locator('[data-runtime-mode="light"]').click()
        walk(page, 'review_mode', 'summary')  # Consciousness and Skills where offered, Budget, Summary
        # Disable optional starter installation: this test makes no public network requests.
        untick_starter_skills(page)
        receipts = []

        def keep_receipt(route):
            response = route.fetch()
            receipts.append(response.json())
            report['completion_routes'] = {key: route.request.post_data_json.get(key, '') for key in (
                'OUROBOROS_MODEL', 'OUROBOROS_MODEL_LIGHT', 'OUROBOROS_MODEL_FALLBACKS')}
            route.fulfill(response=response)

        page.route('**/api/onboarding/complete', keep_receipt)
        with page.expect_response('**/api/onboarding/complete') as completion:
            page.click('#next-btn')
        assert completion.value.status == 200, completion.value.text()
        report['receipt'] = receipts[-1]
        saved = json.loads((ui['data_dir'] / 'settings.json').read_text(encoding="utf-8"))
        assert saved['OUROBOROS_MODEL'] == sources[0] + '::same-model'
        assert saved['OUROBOROS_MODEL_LIGHT'] == sources[1] + '::same-model'
        assert report['completion_routes']['OUROBOROS_MODEL_FALLBACKS'] == fallback_route
        assert saved['OUROBOROS_MODEL_FALLBACKS'] == fallback_route
        report['saved_routes'] = {key: saved[key] for key in report['completion_routes']}
        assert saved['OUROBOROS_CONNECTIONS'][0].get('api_key', '') == ''
        assert saved['OUROBOROS_CONNECTIONS'][1]['api_key'] == 'b'
        # Follow the wizard's completion handoff before opening Settings. A second goto
        # here races its location.replace and can abort either navigation.
        page.wait_for_url(ui['url'] + '/', wait_until='domcontentloaded')
        for role, source in zip(('main', 'light'), sources):
            open_settings(page, f"models/role/{role}")
            expect(page.locator(f'[data-model-role="{role}"] [data-model-role-source]')).to_have_value('api:' + source)
            expect(page.locator(f'[data-model-role="{role}"] [data-model-role-model]')).to_have_value('same-model')
        fallback = open_settings(page, "models/role/fallback/1")
        expect(fallback.locator('[data-model-role-source]')).to_have_value('api:' + sources[1])
        expect(fallback.locator('[data-model-role-model]')).to_have_value('same-model')
        settings = page.request.get(ui['url'] + '/api/settings').json()
        assert settings['OUROBOROS_MODEL_FALLBACKS'] == fallback_route
        report['reloaded_routes'] = {key: settings[key] for key in report['completion_routes']}
        for theme in ('light', 'dark'):
            page.evaluate('theme => document.documentElement.dataset.theme = theme', theme)
            report['frames'][f'settings-fallback-{theme}'] = _frame(page, evidence, f'after-settings-fallback-{theme}')
        listing = open_settings(page, "accounts")
        for source in sources:
            expect(listing.locator(f'[data-entry-id="{source}"]')).to_have_count(1)
        # Each saved destination has its own editor; its Test uses only that connection's saved credential.
        for source in sources:
            kind, name = source.split('@', 1)
            editor = open_settings(page, f"accounts/key/{kind}/{name}")
            row = editor.locator('[data-connection-row]')
            if source == sources[1]:
                expect(row.locator('[data-connection-label]')).to_have_value('Research server renamed')
            with page.expect_response('**/api/providers/test') as tested:
                row.locator('[data-connection-test]').click()
            assert tested.value.status == 200 and tested.value.json()['ok'], tested.value.text()
            revision = next(entry['edit_revision'] for entry in settings['_meta']['connections'] if entry['id'] == source)
            assert tested.value.request.post_data_json == {
                'provider_id': 'openai-compatible', 'connection': name, 'overrides': {}, 'connection_edit': revision,
            }
            expect(row.locator('[data-editor-result]')).to_have_text('Works')
            # A verdict is about the tested draft; editing clears it, without saving anything.
            field = row.locator('[data-connection-field="base_url"]')
            original = field.input_value()
            field.fill('')
            expect(row.locator('[data-editor-result]')).to_have_text('')
            field.fill(original)
        assert any(call.get('model') == 'same-model' for call in alpha_calls)
        assert any(call.get('model') == 'same-model' for call in beta_calls)
        assert all(call['authorization'] is None for call in alpha_calls)
        assert all(call['authorization'] == 'Bearer b' for call in beta_calls)
        report.update(alpha_calls=alpha_calls, beta_calls=beta_calls, console_errors=errors, failed_loads=failed,
                      unexpected_console_errors=unexpected_console_errors(errors, failed))
        page.set_viewport_size({'width': 390, 'height': 844})
        row.scroll_into_view_if_needed()
        report['frames']['narrow-accounts'] = _frame(page, evidence, 'after-settings-accounts-narrow')
        (evidence / 'consumer-proof.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        assert all(not frame['overflow'] and frame['body'][1] <= frame['viewport'][0] + 1 for frame in report['frames'].values())
        assert all(width >= scroll - 1 for frame in report['frames'].values() for width, scroll in frame['scrollBodies'])
        browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_undo_named_server_edits_restores_the_current_wizard_draft(direct_server_with_data, tmp_path, engine):
    from playwright.sync_api import expect, sync_playwright

    ui = direct_server_with_data
    evidence = diagnostic_directory(tmp_path / "frames", f"undo-server-{engine}", publish=True)
    (ui["data_dir"] / "settings.json").unlink()
    with _server() as (url, calls), sync_playwright() as pw:
        browser = getattr(pw, engine).launch(headless=True)
        page = browser.new_page(viewport={"width": 1360, "height": 900})
        errors, failed = record_console_errors(page), record_failed_loads(page)
        page.goto(ui["url"] + "/onboarding", wait_until="networkidle")
        _open_compatible_card(page)
        default = page.locator('[data-connection-row][data-kind="openai-compatible"][data-builtin="1"]')
        base = default.locator('[data-connection-field="base_url"]')
        initial_url = base.input_value()
        assert initial_url == '', "first install: no route is configured until the owner adds one"
        expect(default.locator('[data-connection-status]')).to_have_text('No key')
        page.locator('#s-openai-compatible-base-url').fill(url)
        expect(default.locator('[data-connection-status]')).to_have_text('Not saved')
        base.fill(initial_url)
        expect(default.locator('[data-connection-status]')).to_have_text('No key')
        base.fill('')
        page.locator('#s-openai-compatible-key').fill('')
        page.locator(_ADD_COMPATIBLE).click()
        row = page.locator('[data-connection-row][data-uid]').last
        row.locator('[data-connection-label]').fill('Research server')
        row.locator('[data-connection-field="base_url"]').fill(url)
        row.locator('[data-connection-field="api_key"]').fill('b')
        page.click('#next-btn')
        main = page.locator('[data-model-role="main"]')
        source = main.locator('[data-model-role-source] option').evaluate_all(
            "nodes => nodes.map(n => n.value).find(v => v.startsWith('api:openai-compatible@'))")
        main.locator('[data-model-role-source]').select_option(source)
        main.locator('[data-model-role-model]').fill('same-model')
        page.click('#back-btn')  # The editor now has a nonempty mount baseline.
        row = page.locator('[data-connection-row][data-uid]').last
        row.locator('[data-connection-toggle]').click()
        expect(row.locator('[data-connection-status]')).to_have_text('Disabled')
        expect(page.locator('#next-btn')).to_be_disabled()
        row.locator('[data-connection-toggle]').click()
        expect(row.locator('[data-connection-status]')).to_have_text('Ready')
        expect(page.locator('#next-btn')).to_be_enabled()
        report = {"candidate_identity": ui["candidate_identity"], "engine": engine,
                  "toggle_back": _frame(page, evidence, 'toggle-back')}
        # Returning fields to the loaded values emits an empty patch, not a new document.
        row.locator('[data-connection-field="base_url"]').fill('http://127.0.0.1:1/v1')
        expect(row.locator('[data-connection-status]')).to_have_text('Not saved')
        row.locator('[data-connection-field="base_url"]').fill(url)
        expect(row.locator('[data-connection-status]')).to_have_text('Ready')
        row.locator('[data-connection-field="api_key"]').fill('temporary-draft-key')
        expect(row.locator('[data-connection-status]')).to_have_text('Not saved')
        row.locator('[data-connection-field="api_key"]').fill('b')
        expect(row.locator('[data-connection-status]')).to_have_text('Ready')
        page.click('#next-btn')
        expect(main.locator('[data-model-role-source]')).to_have_value(source)
        expect(main.locator('[data-model-role-model]')).to_have_value('same-model')
        page.locator('#compatible-model-source').select_option(source.removeprefix('api:'))
        with page.expect_response('**/api/openai-compatible/models') as discovery:
            page.click('#load-compatible-models')
        assert discovery.value.status == 200
        sent = discovery.value.request.post_data_json
        assert sent['baseUrl'] == url and sent['apiKey'] == 'b'
        assert calls and all(call['authorization'] == 'Bearer b' for call in calls)
        report.update(discovery_payload=sent, upstream_calls=calls, console_errors=errors,
                      failed_loads=failed, models=_frame(page, evidence, 'undone-models'))
        (evidence / 'undo-proof.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        browser.close()


# As an engine reports a paste, without touching the clipboard this computer shares with its owner.
_PASTE = """([id, value]) => { const field = document.getElementById(id); field.focus(); field.value = value;
    field.dispatchEvent(new InputEvent('input', {bubbles: true, inputType: 'insertFromPaste'})); }"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_setup_asks_the_provider_about_a_typed_key_and_stops_only_at_a_refused_one(direct_server_with_data, tmp_path, engine):
    """The real page, route and probe before anything is saved: only the provider is a stand-in, at the address the launch
    gives Cloud.ru. A key for an address of the install's own is not sent there unasked, so the page is then told that
    this one is the vendor's. Typing asks nothing; a finished key is asked about once; a refused one holds Continue; a provider
    that is out of credits, limits, is down or cannot be reached says so and lets go; and the install is as new after it
    all as before."""
    from playwright.sync_api import expect, sync_playwright

    ui = direct_server_with_data
    evidence = diagnostic_directory(tmp_path / "frames", f"key-check-{engine}", publish=True)
    with _provider() as (address, asked, answer, leave), sync_playwright() as pw:
        ui["env"]["CLOUDRU_FOUNDATION_MODELS_BASE_URL"] = address
        ui["restart_server"]()
        (ui["data_dir"] / "settings.json").unlink()  # its absence is the first-install proof
        browser = getattr(pw, engine).launch(headless=True)
        def open_keys(told=None):
            page = browser.new_page(viewport={"width": 980, "height": 752})  # the desktop setup window's inside
            errors, failed = record_console_errors(page), record_failed_loads(page)
            if told:
                page.route("**/onboarding", told)
            page.goto(ui["url"] + "/onboarding", wait_until="networkidle")
            page.locator("[data-collapse='api-access'] > summary").click()
            page.locator("[data-collapse='more-providers'] > summary").click()
            return page, errors, failed

        page, *_ = open_keys()
        page.evaluate(_PASTE, ["cloudru-key", "fixture-mistyped"])
        expect(page.locator("#wizard-more-providers-badge")).to_have_text("Configured")
        page.click("#next-btn")
        page.wait_for_selector('[data-model-role="main"]')
        assert asked == [], "nobody was shown where this key would go"
        page.close()

        def vendors_own(route):
            told, body = '"ownAddressKinds": ["cloudru"]', (reply := route.fetch()).text()
            assert told in body
            route.fulfill(response=reply, body=body.replace(told, '"ownAddressKinds": []'))

        page, errors, failed = open_keys(vendors_own)
        key, line = page.locator("#cloudru-key"), page.locator('[data-key-check="cloudru-key"]')
        said, again = line.locator('[role="status"]'), line.get_by_role("button", name="Try again")
        next_step, reason = page.locator("#next-btn"), page.locator(".wizard-error")
        badge = page.locator("[data-collapse='api-access'] > summary .selection-badge")
        expect(line).to_be_hidden()

        key.press_sequentially("fixture-mistyped")
        assert asked == [], "no letter is sent"
        height = line.bounding_box()["height"]  # the line is there from the first one, so nothing moves under a press
        assert height > 0
        key.blur()
        refused = "Cloud.ru Foundation Models rejected this key. Copy it again or clear it."
        expect(said).to_have_text(refused, timeout=30_000)  # the server's first probe loads the provider's client
        expect(reason).to_have_text(refused)
        expect(next_step).to_be_disabled()
        expect(key).to_have_attribute("aria-invalid", "true")
        expect(key).to_have_css("box-shadow", re.compile("0px 0px 0px 2px$"))  # the red frame, drawn without the focus
        expect(key).to_have_accessible_description(refused)
        expect(badge).to_have_text("Optional")
        _frame(page, evidence, "refused")

        for typed, words in (("fixture-unpaid", "This key has no credits"), ("fixture-busy", "Cloud.ru Foundation Models is limiting requests"),
                             ("fixture-down", "Cloud.ru Foundation Models is down right now")):
            page.evaluate(_PASTE, ["cloudru-key", typed])
            expect(said).to_have_text(words)
            expect(again).to_be_visible()
            expect(next_step).to_be_enabled()
            expect(reason).to_have_text("")
            expect(badge).to_have_text("Optional")
            assert line.bounding_box()["height"] == height, "the answer takes the room that was there"
        assert key.get_attribute("aria-invalid") is None
        _frame(page, evidence, "down")
        assert asked == ["fixture-mistyped", "fixture-unpaid", "fixture-busy", "fixture-down"], "each key once"
        with page.expect_response("**/api/providers/test") as tried:
            again.click()
        assert tried.value.request.post_data_json == {"provider_id": "cloudru", "overrides": {"CLOUDRU_FOUNDATION_MODELS_API_KEY": "fixture-down"}}
        expect(said).to_have_text("Cloud.ru Foundation Models is down right now")
        assert asked[4:] == ["fixture-down"], "Try again is one more question"

        # Typed and continued with at once: Continue asks and waits. Refused, it leaves the person on the key, although
        # the held button let the keyboard's focus go; taken, it goes on by itself.
        key.fill(_SLOW)
        next_step.press("Enter")
        expect(reason).to_have_text("Checking the key…")
        expect(next_step).to_be_disabled()
        answer.set()
        expect(reason).to_have_text(refused)
        expect(key).to_be_focused()
        key.fill("fixture-paid")
        next_step.click()
        page.wait_for_selector('[data-model-role="main"]')
        assert asked[5:] == [_SLOW, "fixture-paid"]
        page.click("#back-btn")
        expect(said).to_have_text("Works")
        expect(badge).to_have_text("Configured")
        expect(page.locator("#wizard-more-providers-badge")).to_have_text("Configured")
        expect(again).to_be_hidden()
        _frame(page, evidence, "works")
        page.click("#next-btn")
        page.wait_for_selector('[data-model-role="main"]')
        assert asked[5:] == [_SLOW, "fixture-paid"], "an answered key is not asked about again"

        # Clear forgets the answer with the key: the same one typed again is asked about anew.
        page.click("#back-btn")
        page.click('[data-clear="cloudru-key"]')
        expect(line).to_be_hidden()
        page.evaluate(_PASTE, ["cloudru-key", "fixture-paid"])
        expect(said).to_have_text("Works")
        assert asked[7:] == ["fixture-paid"]

        # Without a way to the provider nobody has judged the key: the line says so and Continue goes on.
        leave()
        page.evaluate(_PASTE, ["cloudru-key", "fixture-offline"])
        expect(said).to_have_text("Could not reach Cloud.ru Foundation Models")
        expect(badge).to_have_text("Optional")
        expect(reason).to_have_text("")
        _frame(page, evidence, "unreachable")
        page.click("#next-btn")
        page.wait_for_selector('[data-model-role="main"]')

        # Nothing was saved, and the install that asked is still a first one.
        assert not (ui["data_dir"] / "settings.json").exists()
        boot = page.request.get(ui["url"] + "/api/onboarding/bootstrap").json()["bootstrap"]
        assert boot["freshInstall"] is True and boot["initialState"]["cloudruKey"] == ""
        # An empty draft's preview is refused, as before; nothing else complains.
        assert not unexpected_console_errors([entry for entry in errors if entry[1] != "/api/onboarding/subagents/preview"], failed), errors
        browser.close()
