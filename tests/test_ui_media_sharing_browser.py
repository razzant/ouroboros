"""Media sharing on the actual Settings, Model sheet and work card with synthetic recipient responses.

Only the view and its preview/confirm protocol are under test. The stand sends no files and opens no server engine.
"""
from __future__ import annotations

import os
import re
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from tests._card_model_stand import Stand, _lead, _open, _route, _serve, _show
from tests.settings_browser_helpers import open_settings
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401 - pytest fixture import


MODEL = "claudexor@orchard::codex=studio-editor"
STORE = "fixture-orchard-store-000001"
ENGINE = {"name": "orchard", "label": "Orchard studio’s editorial render server",
          "ssh_host": "editor@orchard.invalid", "engine_home": "~/.claudexor/v3", "trusted": True}
CONFIRM = "recipient_confirmation"


def _serve_media_stand(page):
    class MediaStand(Stand):
        def state(self, real):
            return {**super().state(real), "main_chat": {"model_choice": {"kind": "model", **_route(MODEL)}},
                    "computers": {"engines": [ENGINE]}}

    stand = MediaStand()
    stand.leads["t-own"] = _lead(MODEL, "room")
    _serve(page, stand)
    grants = dict.fromkeys(("main", "vision", "main_chat", "work"), False)
    commits, error_scope, late = [], set(), {}
    seen_previews = {}

    def respond(route, scopes):
        request = route.request.post_data_json
        answer = request[CONFIRM]
        scope = answer["media_scope"]
        assert scope in scopes, request
        if scope in {"main", "vision"}:
            assert set(request) == {CONFIRM} and answer["engine"] == ENGINE["name"], request
        elif scope == "main_chat":
            assert request["scope"] == scope and request["model"] == MODEL, request
        else:
            assert request["action"] == "set" and request["model"] == MODEL and request["request_id"], request
        if scope in error_scope:
            return route.fulfill(status=503, json={"saved": False, "error": "Could not check the selected engine."})
        if answer.get("preview"):
            fingerprint = f"{len(seen_previews) + 1:032x}"
            seen_previews[fingerprint] = (scope, grants[scope], request.get("request_id"))
            media = not grants[scope]
            send = {"scope": scope, "role": scope if scope in {"main", "vision"} else "lead", "model": MODEL,
                    "media": media, "carries": "Audio, PDF and video sent for this model to read, with the request about them"
                    if media else "Remove permission for audio, PDF and video for this choice. Any separate permissions stay as they are."}
            return route.fulfill(status=409, json={"ok": False, "saved": False, "code": "remote_recipient_preview",
                "recipients": {"needed": True, "fingerprint": fingerprint, "recipients": [{
                    **ENGINE, "engine": ENGINE["name"], "store": STORE, "source": "codex", "sends": [send]}]}})
        assert seen_previews.pop(answer["fingerprint"]) == (scope, grants[scope], request.get("request_id")), request
        grants[scope] = not grants[scope]
        commits.append((scope, grants[scope]))
        reply = {"ok": True, "saved": True, "project_id": "", "model_choice": {"kind": "model", **_route(MODEL)},
                 "task_id": "t-own", "applied": "next_step", "lead": stand.leads["t-own"]}
        if scope in late:  # saved here; the page hears of it when the test lets this answer go
            late[scope] = lambda: route.fulfill(json=reply)
            return None
        return route.fulfill(json=reply)

    def settings(route):
        if route.request.method == "POST":
            if CONFIRM in (route.request.post_data_json or {}):
                return respond(route, {"main", "vision"})
            pytest.fail("unexpected Settings write")
        document = {**route.fetch().json(), "OUROBOROS_ENGINE_CONNECTIONS": [ENGINE],
                    "OUROBOROS_ENGINE_TRUST": {ENGINE["name"]: {"store": STORE, "principal": "fixture-principal"}}}
        route.fulfill(json=document)

    page.route(re.compile(r"/api/settings$"), settings)
    page.route("**/api/owner/chat-model", lambda r: respond(r, {"main_chat"}))
    page.route("**/api/tasks/t-own/model", lambda r: respond(r, {"work"}))
    page.route("**/api/engine-connections**", lambda r: r.fulfill(json={"connections": [{
        **ENGINE, "observation": {"state": "unknown"}}]}))
    return error_scope, commits, late


@pytest.mark.ui_browser
@pytest.mark.parametrize(("engine", "width", "height", "touch"), [("chromium", 1149, 813, False), ("webkit", 390, 844, True)])
def test_media_sharing_add_withdraw_cancel_and_unavailable(direct_server_with_data, engine, width, height, touch, tmp_path):  # noqa: F811
    sync = pytest.importorskip("playwright.sync_api")
    origin = direct_server_with_data["url"]
    output = Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(tmp_path)))
    output.mkdir(parents=True, exist_ok=True)

    def tap(control):
        control.tap() if touch else control.click()

    with sync.sync_playwright() as pw:
        browser = getattr(pw, engine).launch(headless=True)
        try:
            for theme in ("light", "dark"):
                with closing(browser.new_context(viewport={"width": width, "height": height}, has_touch=touch,
                                                 color_scheme=theme, device_scale_factor=1, reduced_motion="reduce",
                                                 service_workers="block")) as context:
                    context.route("**/*", lambda r: r.continue_() if urlsplit(r.request.url).netloc ==
                                  urlsplit(origin).netloc else r.abort())
                    page = context.new_page()
                    errors = []
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    error_scope, commits, late = _serve_media_stand(page)
                    _open(page, origin, f"{engine}-{width}", None)
                    page.locator(f'html[data-theme="{theme}"]').wait_for()
                    dialog = page.locator(".confirm-dialog")
                    notices = page.get_by_role("status").filter(has_text=re.compile(r"^Media sharing updated\.$"))
                    said = page.locator(".toast").filter(has_text="Media sharing updated.")  # the waiting one too

                    def capture(name, node):
                        node.scroll_into_view_if_needed()
                        page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
                        assert node.evaluate("""e => {
                            const b = e.getBoundingClientRect();
                            return b.left >= -1 && b.right <= innerWidth + 1 && e.scrollWidth <= e.clientWidth + 1;
                        }"""), name
                        page.screenshot(path=str(output / f"sharing-{engine}-{width}-{theme}-{name}.png"),
                                        animations="disabled", scale="css")

                    def in_sheet(which, value=None):
                        sheet = page.locator(".model-sheet:visible")
                        if not sheet.count():
                            if which == "work":
                                _show(page, "t-own")
                                tap(page.locator('.chat-live-card[data-task-id="t-own"] button.card-model-fact'))
                            else:
                                tap(page.locator(".chat-model-head:visible").first)
                            sheet.wait_for()
                        control = sheet.get_by_role("button", name=re.compile(r"^Media sharing · " + (value or "")))
                        control.wait_for()
                        return control

                    def toggle(open_control, scope, adding, *, cancel=False, reopened=False):
                        before = list(commits)
                        tap(open_control("Off" if adding else "On"))
                        action = "Allow sharing" if adding else "Withdraw permission"
                        dialog.get_by_role("button", name=action, exact=True).wait_for()
                        sync.expect(dialog).to_contain_text(ENGINE["label"])
                        sync.expect(dialog).to_contain_text("studio-editor")
                        sync.expect(dialog).to_contain_text("Audio, PDF and video" if adding else "Any separate permissions")
                        assert commits == before, "rendering a preview did not commit anything"
                        capture(f"{scope}-{'allow' if adding else 'withdraw'}{'-cancel' if cancel else ''}", dialog)
                        if cancel:
                            tap(dialog.get_by_role("button", name="Cancel", exact=True))
                            dialog.wait_for(state="hidden")
                            open_control("Off" if adding else "On")
                            assert commits == before, "Cancel left this scope and all neighbouring scopes unchanged"
                            if scope in {"main_chat", "work"}:
                                sync.expect(page.locator(".toast").filter(has_text="Nothing was changed.")).to_have_count(0)
                            return
                        if reopened:  # the room's sheet is open again before the server's answer comes
                            late[scope] = None
                            tap(dialog.get_by_role("button", name=action, exact=True))
                            dialog.wait_for(state="hidden")
                            open_control("On" if adding else "Off")
                            assert commits == [*before, (scope, adding)]
                            said.evaluate_all("nodes => nodes.forEach(node => node.setAttribute('data-earlier', ''))")
                            late.pop(scope)()
                            sync.expect(page.locator(".toast[data-earlier]")).to_have_count(0)
                            sync.expect(said).to_have_count(1)
                            sync.expect(said).to_be_hidden()
                            return
                        with page.expect_response(lambda response: response.request.method == "POST" and response.status == 200
                                                  and CONFIRM in (response.request.post_data or "")):
                            tap(dialog.get_by_role("button", name=action, exact=True))
                        dialog.wait_for(state="hidden")
                        assert commits == [*before, (scope, adding)]
                        if scope in {"main_chat", "work"}:
                            page.locator(".model-sheet:visible").wait_for(state="hidden")
                            sync.expect(notices).to_have_count(1)
                            sync.expect(notices).to_be_visible()
                            sync.expect(page.locator("#toast-stack").get_by_text("Media sharing updated.")).to_have_count(0)
                        open_control("On" if adding else "Off")
                        if scope in {"main_chat", "work"}:  # it waits behind the sheet, which hangs where it stood
                            sync.expect(said).to_be_hidden()

                    for scope in ("main_chat", "work"):
                        def opener(value, scope=scope):
                            return in_sheet(scope, value)

                        capture(f"{scope}-off", opener("Off"))
                        toggle(opener, scope, True, cancel=True)
                        toggle(opener, scope, True)
                        capture(f"{scope}-on", opener("On"))
                        toggle(opener, scope, False, reopened=True)
                        page.keyboard.press("Escape")
                        page.locator(".model-sheet:visible").wait_for(state="hidden")
                        sync.expect(notices).to_be_visible()

                    settings = open_settings(page, "engines/orchard", timeout=20_000)
                    # A computer's room lives on under the window, and its notice there, out of reach, until its time is out.
                    assert not said.evaluate_all("""nodes => nodes.some(node => { const at = node.getBoundingClientRect();
                        return node.contains(document.elementFromPoint(at.left + at.width / 2, at.top + at.height / 2)); })""")
                    sync.expect(said).to_have_count(0, timeout=10_000)

                    def settings_control(scope, name):
                        item = settings.locator(f'[data-computer-sends-review="{scope}"]')
                        sync.expect(item).to_have_text(f"{scope.title()} media sharing · {name}")
                        return item

                    for scope in ("main", "vision"):
                        def opener(value, scope=scope):
                            return settings_control(scope, value)

                        capture(f"settings-{scope}-off", opener("Off"))
                        toggle(opener, scope, True)
                        capture(f"settings-{scope}-on", opener("On"))
                        toggle(opener, scope, False)

                    error_scope.add("vision")
                    before = list(commits)
                    tap(settings_control("vision", "Off"))
                    failed = settings.locator("[data-computer-sends-result]")
                    sync.expect(failed).to_contain_text("Could not check the selected engine")
                    capture("settings-vision-unavailable", settings_control("vision", "Status unavailable"))
                    settings_control("main", "Off")
                    assert commits == before and not dialog.count()
                    assert not errors, errors
        finally:
            browser.close()
