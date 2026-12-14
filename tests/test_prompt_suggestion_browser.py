"""A real send, the live direct-turn receipt and an inert next draft in the same room."""

import pytest

from tests._shared import producer_evidence_dir
from tests.settings_browser_helpers import open_settings
from tests.test_design_system_gate_browser import open_nav
from tests.test_effort_range_browser import _launch, _open_chat
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401

pytestmark = pytest.mark.ui_browser
HINT = "Run the check on the next batch"


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_tab_inserts_without_sending(direct_server_with_data, engine, tmp_path):  # noqa: F811
    from playwright.sync_api import expect, sync_playwright

    root = producer_evidence_dir(tmp_path, "prompt-suggestion")
    calls, errors = [], []

    def preview(route):
        calls.append(route.request.post_data_json)
        route.fulfill(json={"suggestion": HINT})

    with sync_playwright() as pw:
        browser, page = _launch(pw, engine)
        try:
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.route("**/api/chat/suggestion", preview)
            _open_chat(page, direct_server_with_data["url"], width=1180, height=760,
                       theme="light" if engine == "chromium" else "dark")
            field = page.locator("#chat-input")
            hint = page.locator("#page-chat [data-prompt-suggestion]")
            page.wait_for_function("() => window.__ouroWs.isConnected()")
            page.screenshot(path=str(root / f"{engine}-empty.png"), animations="disabled")
            field.fill("Check the first batch and reply with OK.")
            field.press("Enter")
            expect(page.locator(".chat-bubble.assistant:not(.typing-bubble)").last).to_contain_text("OK", timeout=60000)
            expect(hint).to_be_visible(timeout=20000)
            assert len(calls) == 1 and set(calls[0]) == {"task_id", "client_message_id", "chat_id"}
            assert calls[0]["chat_id"] == 1 and calls[0]["client_message_id"]
            expect(field).to_have_value("")
            expect(hint).to_contain_text(HINT)
            assert field.evaluate("e => getComputedStyle(e, '::placeholder').color") == "rgba(0, 0, 0, 0)"
            page.screenshot(path=str(root / f"{engine}-preview.png"), animations="disabled")
            field.press("Tab")
            expect(field).to_have_value(HINT)
            expect(field).to_be_focused()
            expect(hint).to_be_hidden()
            expect(page.locator(".chat-bubble.user")).to_have_count(1)
            page.screenshot(path=str(root / f"{engine}-draft.png"), animations="disabled")
            field.press("End")
            field.press_sequentially(" too")
            expect(field).to_have_value(HINT + " too")
            level = open_settings(page, "appearance", "appearance:suggestions")
            toggle = level.locator("[data-prompt-toggle]")
            expect(toggle).to_be_checked()
            toggle.locator("..").click()
            expect(toggle).not_to_be_checked()
            page.screenshot(path=str(root / f"{engine}-settings.png"), animations="disabled")
            page.reload()
            expect(open_settings(page, "appearance").locator("[data-prompt-toggle]")).not_to_be_checked()
            open_nav(page, "chat")
            page.wait_for_function("() => window.__ouroWs.isConnected()")
            page.evaluate("""() => {
                const off = window.__ouroWs.on('log', ({ data }) => {
                    if (data?.type === 'task_done' && data._is_direct_chat && !data._historical) {
                        window.nextStatus = data.status;
                        off();
                    }
                });
            }""")
            field.fill("Check the last batch.")
            field.press("Enter")
            page.wait_for_function("() => window.nextStatus === 'completed'", timeout=60000)
            expect(hint).to_be_hidden()
            assert len(calls) == 1 and not errors
        finally:
            browser.close()
