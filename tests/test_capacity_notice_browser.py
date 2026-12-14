"""Main after a window could not hold the next request (#3206, #3276, #3773), read by the real page: each row says its
phrase and its step on one line and opens the measured facts from its own Details, and the resumed work's card says
the short cause.

The rows are their real producers' (a measured refusal without advice, a refusal with a checked retry estimate,
and a round its required handbook ended after exact Resume), stored as delivery stores a task's notice. A call's
own ending is read in its call card (``test_live_conversation_browser``). Synthetic data; screenshots go to
``OUROBOROS_UI_EVIDENCE_DIR``.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests._capacity_round import advised_start_row, refused_start_row, resumed_book_round
from tests._native_model_testing import live_wait as live_wait, main_call as main_call, setup as setup

pytest_plugins = ("tests.test_ui_smoke_playwright",)

pytestmark = [pytest.mark.ui_browser]


@pytest.mark.parametrize("width", [1280, 390])
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_main_says_the_phrase_the_step_and_opens_the_details(
    direct_server_with_data, width, theme, main_call, monkeypatch, record_property,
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
    advised, refusal = advised_start_row(root.parent / "advised-start", monkeypatch)
    catalogue, catalogue_refusal = advised_start_row(root.parent / "catalogue-start", monkeypatch, editable=False)
    scene = resumed_book_round(main_call, monkeypatch)
    settings.write_bytes(served)
    rows = [("refused-start", refused_start_row()), ("advised-start", advised), ("catalogue-start", catalogue),
            (scene.task_id, scene.notice_row)]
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
            page.add_init_script(f"localStorage.setItem('ouroboros.theme', '{theme}')")
            page.add_init_script(f"({_CAPTURE_TEST_SOCKET})()")
            page.add_init_script(f"({_OBSERVE_STATE_READS})()")
            with page.expect_response(lambda response: "/api/chat/history" in response.url):
                page.goto(url, wait_until="domcontentloaded")
            page.wait_for_selector("#chat-input", state="attached")
            _wait_socket_open_quiescent(page)
            for task_id, row in rows:
                notice = row["notice"]
                bubble = page.locator(".chat-bubble.system", has_text=f"{row['text']} {STEPS[notice['step']]}")
                bubble.wait_for(state="visible")
                # The first thing read: the phrase, then the step that follows from it; the facts wait behind Details.
                line = bubble.locator(":scope > .message")
                expect(line).to_contain_text(f"{row['text']} {STEPS[notice['step']]}")
                summary = bubble.locator("details.ui-disclosure > summary")
                facts = bubble.locator("details.ui-disclosure > pre.ui-result-details")
                expect(facts).to_have_count(1)
                expect(facts).to_be_hidden()
                if task_id == "advised-start":
                    named = f"{refusal.retry_limit_tokens:,}"
                    expect(line).to_contain_text(f"total window of about {named} tokens")
                    expect(line).to_contain_text("On the same route")
                    expect(line).to_contain_text("Settings › Models › Main")
                    expect(line).not_to_contain_text("Measured, in tokens:")
                    bubble.screenshot(path=str(evidence / f"capacity-advised-start-closed-{theme}-{width}.png"))
                if task_id == "catalogue-start":
                    expect(line).to_contain_text(f"total window of about {catalogue_refusal.retry_limit_tokens:,} tokens")
                    expect(line).to_contain_text("A different model may need a different size")
                    expect(line).to_contain_text("Choose a model with a larger window")
                    expect(line).not_to_contain_text("set Context window")
                summary.click()
                expect(facts).to_be_visible()
                expect(facts).to_have_text(notice["details"])
                if task_id == "advised-start":
                    expect(facts).to_contain_text(f"Measured, in tokens: input {refusal.estimated_input_tokens:,}")
                    expect(facts).to_contain_text(f"reserve for the reply and the work {refusal.response_reserve_tokens:,}")
                    expect(facts).to_contain_text(f"window {refusal.window_tokens:,} total")
                    expect(facts).to_contain_text("live additions, new input or a different route can change the estimate")
                    boxes = [element.bounding_box() for element in (line, summary, facts)]
                    assert all(box is not None for box in boxes), boxes
                    assert all(a["y"] + a["height"] <= b["y"] + 1 for a, b in zip(boxes, boxes[1:])), boxes
                    assert all(element.evaluate("el => el.scrollWidth <= el.clientWidth + 1") for element in (line, facts))
                bubble.screenshot(path=str(evidence / f"capacity-{task_id}-{theme}-{width}.png"))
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
            card.screenshot(path=str(evidence / f"capacity-card-{theme}-{width}.png"))
            page.screenshot(path=str(evidence / f"capacity-main-{theme}-{width}.png"))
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
            ordinary.screenshot(path=str(evidence / f"round-limit-card-{theme}-{width}.png"))
            assert not errors.unexpected(), errors
        finally:
            browser.close()
