"""Main after a window could not hold the next request (#3206, #3276, #3773), read by the real page: each row says its
phrase and its step on one line and opens the measured facts from its own Details, and the resumed work's card says
the short cause.

The rows are their real producers' (a start refused on an input limit; the work its required handbook ended after an
exact Resume, from the refused round itself), stored as delivery stores a task's notice. A call's own ending is read
in its call card (``test_live_conversation_browser``). Synthetic data; screenshots go to ``OUROBOROS_UI_EVIDENCE_DIR``.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests._capacity_round import refused_start_row, resumed_book_round
from tests._native_model_testing import live_wait as live_wait, main_call as main_call, setup as setup

pytest_plugins = ("tests.test_ui_smoke_playwright",)

pytestmark = [pytest.mark.ui_browser]


@pytest.mark.parametrize("width", [1280, 390])
def test_main_says_the_phrase_the_step_and_opens_the_details(
    direct_server_with_data, width, main_call, monkeypatch, record_property,
):
    playwright_api = pytest.importorskip("playwright.sync_api")

    from ouroboros import dialogue_store
    from ouroboros.host_notice import STEPS
    from ouroboros.project_dialogue import TASK_CAUSE_PHRASES
    from supervisor.message_ingress import _chat_record
    from tests.ui_chat_viewport_smoke import (
        _CAPTURE_TEST_SOCKET, _OBSERVE_STATE_READS, _emit_ws_frame, _wait_socket_open_quiescent,
    )
    from tests.ui_console_errors import PageErrors

    expect = playwright_api.expect
    root, url = direct_server_with_data["data_dir"], direct_server_with_data["url"]
    evidence = Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(root.parent)))
    evidence.mkdir(parents=True, exist_ok=True)
    # The round runs in this process on the served tree (``setup`` and the server share ``tmp_path / "data"``): the
    # model slots it saves are its own, so the server's settings are put back as they were.
    settings = root / "settings.json"
    served = settings.read_bytes()
    scene = resumed_book_round(main_call, monkeypatch)
    settings.write_bytes(served)
    rows = [("refused-start", refused_start_row()), (scene.task_id, scene.notice_row)]
    for task_id, row in rows:
        _root, stored = _chat_record("system", 1, 0, row["text"], record_type="task_error", task_id=task_id,
                                     drive_root=root, message_meta={"role": "system", "system_type": "task_error",
                                                                    "notice": row["notice"]})
        dialogue_store.append(root, "chat", stored)
    with playwright_api.sync_playwright() as playwright:
        engine = os.environ.get("OUROBOROS_UI_BROWSER_ENGINE", "chromium")
        if engine not in {"chromium", "webkit", "firefox"}:
            raise ValueError(f"Unsupported browser engine: {engine}")
        try:
            browser = getattr(playwright, engine).launch()
        except playwright_api.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip(f"{engine} is not installed: {exc}")
            raise
        try:
            page = browser.new_page(viewport={"width": width, "height": 900})
            record_property("browser_engine", browser.browser_type.name)
            errors = PageErrors(page, browser.browser_type.name)
            page.add_init_script(f"({_CAPTURE_TEST_SOCKET})()")
            page.add_init_script(f"({_OBSERVE_STATE_READS})()")
            with page.expect_response(lambda response: "/api/chat/history" in response.url):
                page.goto(url, wait_until="domcontentloaded")
            page.wait_for_selector("#chat-input", state="attached")
            _wait_socket_open_quiescent(page)
            for task_id, row in rows:
                notice = row["notice"]
                bubble = page.locator(".chat-bubble.system", has_text=row["text"][:60]).first
                bubble.wait_for(state="visible")
                # The first thing read: the phrase, then the step that follows from it; the facts wait behind Details.
                expect(bubble.locator(":scope > .message")).to_contain_text(f"{row['text']} {STEPS[notice['step']]}")
                facts = bubble.locator("details.ui-disclosure > pre.ui-result-details")
                expect(facts).to_have_count(1)
                expect(facts).to_be_hidden()
                bubble.locator("details.ui-disclosure > summary").click()
                expect(facts).to_be_visible()
                expect(facts).to_contain_text(notice["details"].splitlines()[0])
                bubble.screenshot(path=str(evidence / f"capacity-{task_id}-{width}.png"))
            _emit_ws_frame(page, {"type": "chat", "role": "assistant", "is_progress": True, "narration": True,
                                  "task_id": scene.task_id, "chat_id": 1, "content": "Checking the saved work",
                                  "ts": "2026-11-29T10:00:00+00:00"})
            outcome = scene.outcome
            _emit_ws_frame(page, {"type": "log", "chat_id": 1, "data": {
                "type": "task_done", "task_id": scene.task_id, "status": "failed",
                "reason_code": outcome["reason_code"], "outcome_axes": outcome["outcome_axes"],
                "ts": "2026-11-29T10:01:00+00:00"}})
            card = page.locator(f'.chat-live-card[data-task-id="{scene.task_id}"]')
            cause = card.locator("[data-live-activity]")
            expect(cause).to_be_visible()
            expect(cause).to_contain_text(TASK_CAUSE_PHRASES[outcome["reason_code"]])
            card.screenshot(path=str(evidence / f"capacity-card-{width}.png"))
            page.screenshot(path=str(evidence / f"capacity-main-{width}.png"))
            # The same Main renderer also receives an ordinary best-effort finish.
            _emit_ws_frame(page, {"type": "chat", "role": "assistant", "is_progress": True, "narration": True,
                                  "task_id": "round-limit", "chat_id": 1, "content": "Reviewing the draft",
                                  "ts": "2026-11-29T10:02:00+00:00"})
            _emit_ws_frame(page, {"type": "log", "chat_id": 1, "data": {
                "type": "task_done", "task_id": "round-limit", "status": "completed", "reason_code": "round_limit",
                "outcome_axes": {"execution": {"status": "best_effort", "reason_code": "round_limit"}},
                "ts": "2026-11-29T10:03:00+00:00"}})
            ordinary = page.locator('.chat-live-card[data-task-id="round-limit"]')
            line = ordinary.locator("[data-live-activity]")
            expect(line).to_be_visible()
            expect(line).to_contain_text("The task hit its round limit before it could finish cleanly")
            expect(line).not_to_contain_text("context window")
            ordinary.screenshot(path=str(evidence / f"round-limit-card-{width}.png"))
            assert not errors.unexpected(), errors
        finally:
            browser.close()
