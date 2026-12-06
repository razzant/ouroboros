"""Unified Main background deck & Turn-into-project gating in the real SPA (docs/DESIGN.md "Replies").

Exercises real `/api/chat/history` hydration + real `chat_relay_deck.js`, `work_portal.js`, `chat_row_menu.js`,
and `web/style.css` over an isolated server in headless Chromium across dark, light, phone (390px), and narrow (320px).
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ouroboros import dialogue_store as ds
from ouroboros.chat_references import reference_from_row
from ouroboros.projects_registry import create_project
from tests._shared import producer_evidence_dir
from tests._store_shared import seed_result
from tests.test_chat_history_paging_browser import _FRAMES, _open, MAIN
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data

pytestmark = [pytest.mark.ui_browser]


def _seed_main_quiet_feed(root: Path) -> None:
    sender = create_project(root, "bg-sender", name="Release checks", origin="owner_ui")
    start = datetime(2026, 10, 22, 10, 0, tzinfo=timezone.utc)

    owner_msg = {
        "chat_id": 1,
        "ts": start.isoformat(),
        "direction": "in",
        "text": "Check the release pipeline and report back.",
        "client_message_id": "owner-msg-1",
    }
    ds.append(root, "chat", owner_msg, feed=True)
    origin_ref = reference_from_row(owner_msg)

    def add_task_card(task_id: str, minute: int, text: str, result_fields: dict, summary_fields: dict | None = None) -> None:
        ts = (start + timedelta(minutes=minute)).isoformat()
        seed_result(root, task_id, {
            "task_id": task_id,
            "status": "completed",
            "chat_id": 1,
            "outcome_phase": "done",
            "result": text,
            **result_fields,
        })
        ds.append(root, "progress", {
            "chat_id": 1,
            "ts": ts,
            "task_id": task_id,
            "text": text,
            "direction": "out",
            "is_progress": True,
        }, feed=True)
        ds.append(root, "chat", {
            "chat_id": 1,
            "ts": ts,
            "direction": "system",
            "type": "task_summary",
            "task_id": task_id,
            "status": "completed",
            "text": text,
            **(summary_fields or {}),
        }, feed=True)

    # 1. Ordinary owner task in Main: stays unstacked AND keeps Turn into project (button + row menu).
    owner_tid = "owner-task-1"
    add_task_card(
        owner_tid,
        minute=1,
        text="Pipeline checks are green.",
        result_fields={
            "text": owner_msg["text"],
            "title": "Release pipeline check",
            "origin_message_ref": origin_ref,
            "metadata": {"work_kind": "owner"},
        },
        summary_fields={"title": "Release pipeline check"},
    )

    # 2. Four consecutive clean completed background rows in Main (all derived by the real server):
    #    Presence root + relay note with owner words + quiet own-clock wake + quiet schedule run.
    presence_meta = {
        "work_kind": "presence",
        "focus": {
            "place_id": "tg:abstract-chat",
            "actor": {"display_name": "Wernisag"},
            "matched_wakes": ["reply"],
            "matched_labels": {"reply": "reply to it"},
        },
        "presence": {
            "place": {"label": "Abstract Ouroboros Chat"},
            "event": {"provider": "Telegram"},
        },
    }
    add_task_card(
        "bg-presence-1",
        minute=5,
        text="Answered the group question concisely.",
        result_fields={
            "wake_silent": True,
            "quiet_effective": True,
            "main_message_sent": False,
            "title": "Replied to Wernisag in Abstract Ouroboros Chat",
            "wake_summary": "Answered the group question concisely.",
            "metadata": presence_meta,
        },
        summary_fields={"wake_silent": True, "quiet_effective": True},
    )

    ds.append(root, "chat", {
        "chat_id": 1,
        "ts": (start + timedelta(minutes=9)).isoformat(),
        "direction": "out",
        "type": "relay_entry",
        "client_message_id": "bg-relay-1",
        "text": "Verified the checklist items and noted the remaining release check.",
        "relay": {
            "relay_id": "bg-relay-1",
            "sender": {"id": sender["id"], "name": sender["name"], "chat_id": sender["chat_id"]},
            "target": {"task_id": owner_tid, "title": "Release pipeline check"},
            "summary": "Checklist verified; ready for final sign-off.",
            "quotes": [{
                "text": "Keep the release notes concise and factual.",
                "source": {"chat_id": 1, "label": "Main", "ts": start.isoformat()},
            }],
        },
    }, feed=True)

    add_task_card(
        "bg-wake-1",
        minute=14,
        text="Everything clean; nothing needs attention.",
        result_fields={
            "wake_silent": True,
            "quiet_effective": True,
            "main_message_sent": False,
            "title": "Checked repo drift and nightly logs",
            "wake_summary": "Everything clean; nothing needs attention.",
            "metadata": {"initiator": "consciousness", "wake_cause": "own_clock", "work_kind": "consciousness"},
        },
        summary_fields={"initiator": "consciousness", "wake_silent": True, "quiet_effective": True},
    )

    add_task_card(
        "bg-sched-1",
        minute=19,
        text="All services healthy; no alerts.",
        result_fields={
            "wake_silent": True,
            "quiet_effective": True,
            "main_message_sent": False,
            "schedule_name": "Hourly health sweep",
            "title": "Hourly health sweep",
            "wake_summary": "All services healthy; no alerts.",
            "metadata": {"schedule_occurrence": "occ-1", "schedule_name": "Hourly health sweep", "work_kind": "owner"},
        },
        summary_fields={"schedule_name": "Hourly health sweep", "wake_silent": True, "quiet_effective": True},
    )

    # 3. Unclean quiet wake with an independent review override must NEVER fold into the stack!
    add_task_card(
        "bg-review-warn-1",
        minute=23,
        text="Completed with a recorded review override.",
        result_fields={
            "wake_silent": True,
            "quiet_effective": True,
            "main_message_sent": False,
            "title": "Nightly audit with review override",
            "wake_summary": "Completed with a recorded review override.",
            "review_overrides": {
                "count": 1,
                "latest": {"at": (start + timedelta(minutes=23)).isoformat(), "reason": "fail", "task_id": "bg-review-warn-1", "text": "Checklist item failed"},
            },
            "metadata": {"initiator": "consciousness", "wake_cause": "own_clock", "work_kind": "consciousness"},
        },
        summary_fields={"initiator": "consciousness", "wake_silent": True, "quiet_effective": True},
    )


def _save_shot(page, tmp_path: Path, name: str) -> None:
    dest = producer_evidence_dir(tmp_path, "main-background-deck")
    dest.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(dest / f"{name}.png"), animations="disabled", scale="css")


def test_main_unified_background_deck_and_convert_gating(direct_server_with_data, tmp_path):
    from playwright.sync_api import sync_playwright

    root = Path(direct_server_with_data["data_dir"])
    _seed_main_quiet_feed(root)
    errors: list[str] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
        page.on("console", lambda msg: msg.type == "error" and errors.append(f"console: {msg.text}"))
        try:
            _open(page, direct_server_with_data["url"])
            page.locator(f'{MAIN} .chat-live-card[data-task-id="bg-sched-1"][data-deck="closed"]').wait_for(
                state="visible", timeout=10000
            )
            page.evaluate(_FRAMES)

            # 1. Owner task anchor: NOT stacked, keeps visible Turn into project button AND row-menu item.
            owner_card = page.locator(f'{MAIN} .chat-live-card[data-task-id="owner-task-1"]')
            assert owner_card.get_attribute("data-deck") is None
            assert owner_card.get_attribute("data-bg-foldable") is None
            owner_convert = owner_card.locator("button").filter(has_text="Turn into project")
            assert owner_convert.count() >= 1 and owner_convert.first.is_visible()

            # 1b. Unclean quiet wake with review override: stays OUTSIDE the stack and visible!
            warn_card = page.locator(f'{MAIN} .chat-live-card[data-task-id="bg-review-warn-1"]')
            assert warn_card.is_visible()
            assert warn_card.get_attribute("data-deck") is None
            assert warn_card.get_attribute("data-bg-foldable") is None

            # 2. Unified 4-item background stack: front card closed with 2 ledges, '4 updates' pill, time span, blue mark, no Turn into project.
            front = page.locator(f'{MAIN} .chat-live-card[data-task-id="bg-sched-1"]')
            assert front.get_attribute("data-deck") == "closed"
            assert front.get_attribute("data-deck-edges") == "2"
            act = front.locator(":scope > .chat-live-foot .chat-relay-act")
            assert act.is_visible()
            assert act.inner_text().strip() == "4 updates"
            span = front.locator(".chat-bg-deck-span")
            assert span.is_visible() and "–" in span.inner_text()
            words_mark = front.locator(":scope > .chat-relay-words-inside")
            assert words_mark.is_visible()
            assert "Your words in 1 earlier note" in words_mark.inner_text()
            assert front.locator("button").filter(has_text="Turn into project").count() == 0

            tucked = page.locator(f'{MAIN} [data-deck-tucked="1"]')
            assert tucked.count() == 3

            _save_shot(page, tmp_path, "01_dark_1280_closed")

            # 3. Right-click owner card -> Turn into project IS in row menu.
            owner_card.click(button="right")
            page.evaluate(_FRAMES)
            menu_items = [t.strip() for t in page.locator(".chat-row-menu button, .chat-row-menu [role='menuitem']").all_inner_texts()]
            assert "Turn into project" in menu_items, menu_items
            page.keyboard.press("Escape")
            page.evaluate(_FRAMES)

            # 4. Expand the 4-item stack via capsule -> all 4 visible, Show less on first, open body click stays inert.
            act.click()
            page.evaluate(_FRAMES)
            assert page.locator(f'{MAIN} [data-deck-tucked="1"]').count() == 0
            first_card = page.locator(f'{MAIN} .chat-live-card[data-task-id="bg-presence-1"]')
            assert first_card.get_attribute("data-deck") == "open"
            assert first_card.get_attribute("data-deck-first") == "1"
            show_less = first_card.locator(":scope > .chat-live-foot .chat-relay-act")
            assert show_less.is_visible() and show_less.inner_text().strip() == "Show less"
            assert front.locator(":scope > .chat-relay-words-inside").count() == 0
            assert page.locator(f'{MAIN} .chat-bg-deck-card button').filter(has_text="Turn into project").count() == 0

            _save_shot(page, tmp_path, "02_dark_1280_open")

            # Open card body click must NOT collapse the deck (Doors vs. Containers).
            front.locator(".chat-live-title").click()
            page.evaluate(_FRAMES)
            assert front.get_attribute("data-deck") == "open"

            # Right-click background Presence card -> NO Turn into project in row menu.
            first_card.click(button="right")
            page.evaluate(_FRAMES)
            bg_menu_items = [t.strip() for t in page.locator(".chat-row-menu button, .chat-row-menu [role='menuitem']").all_inner_texts()]
            assert "Turn into project" not in bg_menu_items, bg_menu_items
            _save_shot(page, tmp_path, "03_dark_1280_bg_menu")
            page.keyboard.press("Escape")
            page.evaluate(_FRAMES)

            # Collapse back via Show less.
            show_less.click()
            page.evaluate(_FRAMES)
            assert front.get_attribute("data-deck") == "closed"
            assert page.locator(f'{MAIN} [data-deck-tucked="1"]').count() == 3

            # 5. Light theme desktop (closed + open) + 390px phone (closed + open) + 320px narrow overflow checks & vision shots.
            page.evaluate("() => { document.documentElement.dataset.theme = 'light'; }")
            page.evaluate(_FRAMES)
            _save_shot(page, tmp_path, "04_light_1280_closed")
            act.click()
            page.evaluate(_FRAMES)
            _save_shot(page, tmp_path, "04b_light_1280_open")
            show_less.click()
            page.evaluate(_FRAMES)

            for width, height, tag in ((390, 844, "05_dark_390_closed"), (320, 700, "06_dark_320_closed")):
                page.evaluate("() => { document.documentElement.dataset.theme = 'dark'; }")
                page.set_viewport_size({"width": width, "height": height})
                page.evaluate(_FRAMES)
                overflow = page.evaluate("""() => {
                    const feed = document.querySelector('#chat-messages');
                    return { vw: innerWidth, docW: document.documentElement.scrollWidth,
                             feedW: feed ? feed.clientWidth : 0, feedSW: feed ? feed.scrollWidth : 0 };
                }""")
                assert overflow["docW"] <= overflow["vw"] + 1, (tag, overflow)
                assert overflow["feedSW"] <= overflow["feedW"] + 1, (tag, overflow)
                _save_shot(page, tmp_path, tag)
                if width == 390:
                    act.click()
                    page.evaluate(_FRAMES)
                    overflow_open = page.evaluate("""() => {
                        const feed = document.querySelector('#chat-messages');
                        return { vw: innerWidth, docW: document.documentElement.scrollWidth,
                                 feedW: feed ? feed.clientWidth : 0, feedSW: feed ? feed.scrollWidth : 0 };
                    }""")
                    assert overflow_open["docW"] <= overflow_open["vw"] + 1, ("05b_dark_390_open", overflow_open)
                    assert overflow_open["feedSW"] <= overflow_open["feedW"] + 1, ("05b_dark_390_open", overflow_open)
                    _save_shot(page, tmp_path, "05b_dark_390_open")
                    show_less.click()
                    page.evaluate(_FRAMES)

            maintenance = "/api/claudexor/maintenance/harnesses"
            unexpected = [e for e in errors if maintenance not in e and "503" not in e]
            assert not unexpected, unexpected
        finally:
            dest = producer_evidence_dir(tmp_path, "main-background-deck")
            dest.mkdir(parents=True, exist_ok=True)
            try:
                page.screenshot(path=str(dest / "last.png"), animations="disabled", scale="css")
                dom_diag = page.evaluate("""() => [...document.querySelectorAll('#chat-messages > *')].map(el => ({
                    cls: el.className, task: el.dataset.taskId || '', deck: el.dataset.deck || '',
                    foldable: el.dataset.bgFoldable || '', finished: el.dataset.finished || '',
                    phase: el.querySelector('.chat-live-phase')?.className || '',
                    text: (el.innerText || '').slice(0, 120)
                }))""")
                (dest / "dom_diag.json").write_text(json.dumps(dom_diag, indent=2), encoding="utf-8")
            except Exception:
                pass
            (dest / "errors.json").write_text(json.dumps(errors), encoding="utf-8")
            browser.close()
