"""Unified Main background deck & Turn-into-project gating in the real SPA (docs/DESIGN.md "Replies").

Exercises real `/api/chat/history` hydration + real `chat_relay_deck.js`, `work_portal.js`, `chat_row_menu.js`,
and `web/style.css` over an isolated server in headless Chromium across dark, light, phone (390px), and narrow (320px).
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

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
            "wake_silent": False,
            "quiet_effective": False,
            "main_message_sent": False,
            "title": "Replied to Wernisag in Abstract Ouroboros Chat",
            "wake_summary": "Answered the group question concisely.",
            "outcome_axes": {
                "lifecycle": {"status": "completed"},
                "execution": {"status": "ok"},
                "objective": {"status": "solved", "warnings": ["receipt_absent"]},
            },
            "metadata": presence_meta,
        },
        summary_fields={"wake_silent": False, "quiet_effective": False},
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
        summary_fields={"wake_silent": True, "quiet_effective": True},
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

    # 2b. Clean speaking consciousness wake (owner 2A): its proactive_message bubble stays an unstacked visible anchor
    #     AFTER its clean green Done card, while its clean green Done card folds alongside adjacent background cards!
    add_task_card(
        "bg-speaking-wake-1",
        minute=21,
        text="Shared a short morning note in Main.",
        result_fields={
            "wake_silent": False,
            "quiet_effective": False,
            "owner_message_sent": True,
            "main_message_sent": True,
            "title": "Morning check-in note",
            "wake_summary": "Shared a short morning note in Main.",
            "metadata": {"initiator": "consciousness", "wake_cause": "own_clock", "work_kind": "consciousness"},
        },
        summary_fields={"initiator": "consciousness", "main_message_sent": True},
    )
    ds.append(root, "chat", {
        "chat_id": 1,
        "ts": (start + timedelta(minutes=21, seconds=30)).isoformat(),
        "direction": "out",
        "type": "proactive_message",
        "task_id": "bg-speaking-wake-1",
        "text": "Good morning — the nightly checks finished cleanly.",
    }, feed=True)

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

    # 4. Genuine unfinished Presence turn (Bug #3, R2-07): seeded AFTER boot as a real running result + chat anchor
    #    + tools.jsonl row (zero competing progress/summary rows) so real GET /api/chat/history synthesizes
    #    system_type='task_evidence', task_phase='unfinished', convertible_to_project=False, and place_origin.
    live_tid = "bg-presence-live-1"
    live_ts = (start + timedelta(minutes=25)).isoformat()
    seed_result(root, live_tid, {
        "task_id": live_tid,
        "status": "scheduled",
        "chat_id": 1,
        "title": "Checking reply in Abstract Ouroboros Chat",
        "metadata": presence_meta,
    })
    ds.append(root, "chat", {
        "chat_id": 1,
        "ts": live_ts,
        "role": "assistant",
        "direction": "out",
        "type": "proactive_message",
        "task_id": live_tid,
        "text": "Checking the group thread now.",
    }, feed=True)
    (root / "logs").mkdir(exist_ok=True)
    with (root / "logs" / "tools.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "task_id": live_tid,
            "ts": live_ts,
            "type": "tool_call",
            "tool": "read_file",
            "invocation_id": "presence-live-tool-1",
            "is_error": False,
        }) + "\n")


def _save_shot(page, tmp_path: Path, name: str) -> None:
    dest = producer_evidence_dir(tmp_path, "main-background-deck")
    dest.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(dest / f"{name}.png"), animations="disabled", scale="css")


def test_main_unified_background_deck_and_convert_gating(direct_server_with_data, tmp_path):
    from playwright.sync_api import sync_playwright

    root = Path(direct_server_with_data["data_dir"])
    _seed_main_quiet_feed(root)
    errors: list[dict] = []
    http_errors: list[dict] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.on("pageerror", lambda exc: errors.append({"kind": "pageerror", "text": str(exc)}))
        page.on("console", lambda msg: msg.type == "error" and errors.append({
            "kind": "console", "text": msg.text, "location": msg.location,
        }))
        history_payloads: list[dict] = []

        def _capture_history(resp):
            if resp.status >= 400:
                http_errors.append({"url": resp.url, "status": resp.status})
            if urlsplit(resp.url).path == "/api/chat/history" and resp.status == 200:
                try:
                    history_payloads.append(resp.json())
                except Exception:
                    pass

        page.on("response", _capture_history)
        try:
            _open(page, direct_server_with_data["url"])
            page.locator(f'{MAIN} .chat-live-card[data-task-id="bg-speaking-wake-1"][data-deck="closed"]').wait_for(
                state="visible", timeout=10000
            )
            page.evaluate(_FRAMES)

            # 0. Verify real GET /api/chat/history itself synthesized unfinished task_evidence for bg-presence-live-1 (no route stub!).
            live_rows = [
                row
                for payload in history_payloads
                for row in (payload.get("messages") or [])
                if row.get("task_id") == "bg-presence-live-1" and row.get("system_type") == "task_evidence"
            ]
            assert live_rows, history_payloads
            assert live_rows[-1].get("task_phase") == "unfinished", live_rows[-1]
            assert live_rows[-1].get("convertible_to_project") is False, live_rows[-1]
            assert (live_rows[-1].get("place_origin") or {}).get("place_id") == "tg:abstract-chat", live_rows[-1]

            # 1. Owner task anchor: NOT stacked, keeps visible Turn into project button AND row-menu item.
            owner_card = page.locator(f'{MAIN} .chat-live-card[data-task-id="owner-task-1"]')
            assert owner_card.get_attribute("data-deck") is None
            assert owner_card.get_attribute("data-bg-foldable") is None
            owner_convert = owner_card.locator("button").filter(has_text="Turn into project")
            assert owner_convert.count() >= 1 and owner_convert.first.is_visible()

            # 1a. Speaking wake's proactive_message bubble (owner 2A) stays visible & unstacked beside the deck!
            proactive_bubble = page.locator(f'{MAIN} .chat-bubble.assistant').filter(
                has_text="Good morning — the nightly checks finished cleanly."
            )
            assert proactive_bubble.count() == 1 and proactive_bubble.first.is_visible()
            assert proactive_bubble.first.get_attribute("data-deck") is None

            # 1b. Unclean quiet wake with review override: stays OUTSIDE the stack and visible!
            warn_card = page.locator(f'{MAIN} .chat-live-card[data-task-id="bg-review-warn-1"]')
            assert warn_card.is_visible()
            assert warn_card.get_attribute("data-deck") is None
            assert warn_card.get_attribute("data-bg-foldable") is None

            # 1c. Genuine unfinished Presence task_evidence (Bug #3): NOT failed, stays unstacked, NEVER flashes Turn into project.
            live_presence = page.locator(f'{MAIN} .chat-live-card[data-task-id="bg-presence-live-1"]')
            assert live_presence.is_visible()
            assert live_presence.get_attribute("data-finished") == "0"
            assert "error" not in (live_presence.locator(".chat-live-phase").get_attribute("class") or "")
            assert live_presence.get_attribute("data-deck") is None
            assert live_presence.locator("button").filter(has_text="Turn into project").count() == 0
            live_presence.click(button="right")
            page.evaluate(_FRAMES)
            live_menu_items = [t.strip() for t in page.locator(".chat-row-menu button, .chat-row-menu [role='menuitem']").all_inner_texts()]
            assert "Turn into project" not in live_menu_items, live_menu_items
            page.keyboard.press("Escape")
            page.evaluate(_FRAMES)

            # 2. Unified 5-item background stack (incl. receipt_absent Presence card + speaking wake 2A):
            #    front card closed with 2 ledges, '5 updates' pill, time span, blue mark, native card color, no Turn into project.
            front = page.locator(f'{MAIN} .chat-live-card[data-task-id="bg-speaking-wake-1"]')
            assert front.get_attribute("data-deck") == "closed"
            assert front.get_attribute("data-deck-edges") == "2"
            act = front.locator(":scope > .chat-live-foot .chat-relay-act")
            assert act.is_visible()
            assert act.inner_text().strip() == "5 updates"
            span = front.locator(".chat-bg-deck-span")
            assert span.is_visible() and "–" in span.inner_text()
            words_mark = front.locator(":scope > .chat-relay-words-inside")
            assert words_mark.is_visible()
            assert "Your words in 1 earlier note" in words_mark.inner_text()
            assert front.locator("button").filter(has_text="Turn into project").count() == 0
            # Stacked card face keeps native .chat-live-card background colour (no shift to relay-note tint).
            bg_parity = page.evaluate("""() => {
                const owner = document.querySelector('#chat-messages .chat-live-card[data-task-id="owner-task-1"]');
                const face = document.querySelector('#chat-messages .chat-live-card[data-task-id="bg-speaking-wake-1"] > .chat-relay-face');
                return { ownerBg: getComputedStyle(owner).backgroundColor, faceBg: getComputedStyle(face).backgroundColor };
            }""")
            assert bg_parity["faceBg"] == bg_parity["ownerBg"], bg_parity

            tucked = page.locator(f'{MAIN} [data-deck-tucked="1"]')
            assert tucked.count() == 4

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
            assert page.locator(f'{MAIN} [data-deck-tucked="1"]').count() == 4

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
            unexpected_console = [
                e for e in errors
                if not (
                    e.get("kind") == "console"
                    and urlsplit((e.get("location") or {}).get("url", "")).path == maintenance
                    and "503" in str(e.get("text") or "")
                )
            ]
            unexpected_http = [
                e for e in http_errors
                if not (urlsplit(e["url"]).path == maintenance and e["status"] == 503)
            ]
            assert not unexpected_console, {"console": unexpected_console, "http": http_errors}
            assert not unexpected_http, unexpected_http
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
