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

            # 4. The capsule opens the stack. The count, range and caret form one heading that folds it.
            #    A click on the open card body leaves the stack open.
            act.click()
            page.evaluate(_FRAMES)
            assert page.locator(f'{MAIN} [data-deck-tucked="1"]').count() == 0
            first_card = page.locator(f'{MAIN} .chat-live-card[data-task-id="bg-presence-1"]')
            assert first_card.get_attribute("data-deck") == "open"
            assert first_card.get_attribute("data-deck-first") == "1"
            assert first_card.locator(":scope > .chat-live-foot .chat-relay-act").is_hidden()
            show_less = page.locator(f'{MAIN} .chat-deck-head')
            assert show_less.count() == 1 and show_less.is_visible()
            assert show_less.locator(".chat-deck-head-count").inner_text().strip() == "5 updates"
            assert "–" in show_less.locator(".chat-deck-head-span").inner_text()
            assert show_less.get_attribute("aria-expanded") == "true"
            assert show_less.evaluate("(head) => head.parentElement?.dataset.taskId") == "bg-presence-1"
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

            # Collapse back via the group's head.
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


FRONT_A = f'{MAIN} .chat-live-card[data-task-id="bg-speaking-wake-1"]'
ACT_A = f'{FRONT_A} .chat-relay-act'
FRONT_B = f'{MAIN} .chat-relay-note[data-track="front-b"]'
HEAD = f'{MAIN} .chat-deck-head'
OWNER_ROW = f'{MAIN} .chat-bubble.user'


def _seed_second_stack(root: Path) -> None:
    """After the quiet feed: the owner's question, then three notes between works (Main's second, note-only stack)."""
    start = datetime(2026, 10, 22, 10, 40, tzinfo=timezone.utc)
    ds.append(root, "chat", {"chat_id": 1, "ts": start.isoformat(), "direction": "in",
                             "text": "Anything else from the works?", "client_message_id": "owner-msg-2"}, feed=True)
    for i in range(3):
        ds.append(root, "chat", {
            "chat_id": 1, "ts": (start + timedelta(minutes=1 + i)).isoformat(), "direction": "out",
            "type": "relay_entry", "client_message_id": f"group-relay-{i}",
            "text": f"Second-stack note {i + 1}: the check finished and its evidence is saved.",
            "relay": {"relay_id": f"group-relay-{i}", "sender": {"name": "Main", "chat_id": 1},
                      "summary": f"Check {i + 1} finished; evidence saved."},
        }, feed=True)


_FIRST_PAINT = """async (feed, prior, closing, sample, rate = 1) => {
    // The first frame belongs to the deck, including its clock start. Inspect before holding anything.
    // A slow runner can paint the next frame after the entire flight (#4656). Let that first paint
    // finish at the starting pose. Only the browser may produce an intermediate position.
    const frame = () => new Promise(requestAnimationFrame);
    const first = await frame();
    sample?.(first);
    const sheet = getComputedStyle(document.documentElement);
    const duration = parseFloat(sheet.getPropertyValue(closing ? '--motion-close' : '--motion-open'));
    const compact = text => text.replaceAll(' ', '').trim();
    const ease = compact(sheet.getPropertyValue('--ease-sheet'));
    // A reversed fold can still have ledges settling on the previous clock. Measure the rows and pictures.
    const group = document.getAnimations().filter(a => !prior.has(a) && a.constructor.name === 'Animation'
        && (a.effect.target.parentElement === feed || a.effect.target.parentElement?.classList.contains('chat-deck-pictures')));
    if (!group.length) throw Error('no native deck flight');
    let finished = 0;
    for (const a of group) {
        const timing = a.effect.getTiming();
        if (a.playState !== 'running' || a.startTime === null || Math.abs(a.startTime - first) > 1
            || Math.abs(a.currentTime) > 1 || a.playbackRate !== 1 || timing.duration !== duration || compact(timing.easing) !== ease)
            throw Error('wrong deck clock ' + JSON.stringify([first, a.startTime, a.playState, timing, duration, ease]));
    }
    for (const a of group) {
        a.finished.then(() => { finished++; }, () => {});
        a.pause();
        a.currentTime = 0;
    }
    const paused = performance.now();
    await frame();
    const heldMs = performance.now() - paused;
    const lost = group.some(a => a.playState !== 'paused');
    for (const a of group) {
        if (a.playState !== 'paused') continue;
        if (rate !== 1) a.playbackRate = rate;
        a.play();
    }
    if (lost) throw Error('the glide ended before the first paint');
    return () => {
        if (finished !== group.length) throw Error('the stack did not finish: ' + finished + '/' + group.length);
        if (group.some(a => a.playbackRate !== rate)) throw Error('the deck changed speed mid-flight');
        return { heldMs, rate };
    };
}"""


def _press_to_open(page, selector, touch):
    """For a real press, the deck's write schedules its clock before this observer schedules the first-paint check."""
    # Geometry on real presses: a 25px trip on the sheet curve can already be within 2px of its
    # target at the second paint. After checking the real clock, sample the same native flight at
    # quarter speed. _TRACK still runs at the published speed. No intermediate position is set.
    page.evaluate("""rate => {
        const feed = document.querySelector('#chat-messages'), prior = new Set(document.getAnimations());
        window.__flight = null;
        const change = new MutationObserver(() => {
            change.disconnect();
            window.__flight = (""" + _FIRST_PAINT + """)(feed, prior, false, null, rate).catch(error => () => { throw error; });
        });
        change.observe(feed, { subtree: true, attributeFilter: ['data-deck'] });
    }""", 0.25)
    _press(page, selector, touch)


_CHECK_FLIGHT = """async () => {
    if (!window.__flight) throw Error('the press changed no deck');
    return (await window.__flight)();
}"""
# Screen positions on both sides of a gesture, and painted-frame samples until the feed holds still.
_TRACK = """async ({ names, act, delayFirstFrame, closing }) => {
    const feed = document.querySelector('#chat-messages');
    const tops = () => names.map((name) => {
        const el = feed.querySelector(`[data-track="${name}"]`);
        return el && el.getClientRects().length ? el.getBoundingClientRect().top : null;
    });
    const presses = [];
    window.__deckPress = (button) => {
        const before = tops();
        button.click();
        presses.push({ before, after: tops() });
    };
    if (delayFirstFrame) await new Promise(requestAnimationFrame);
    const before = tops();
    const frames = [];
    let stop = false;
    const loop = (t) => { if (stop) return; frames.push({ t, tops: tops() }); requestAnimationFrame(loop); };
    const prior = new Set(document.getAnimations());
    const action = window[act]();
    if (delayFirstFrame) {
        // Miss one render opportunity with the old clock already armed. In WebKit the start pose must still
        // reach the next frame; how much wall time the worker lost after launch isn't a geometry assertion.
        const a = feed.querySelector('[data-track="front-a"]').getAnimations().find((a) => a.constructor.name === 'Animation');
        const end = performance.now() + a.effect.getComputedTiming().duration / 2;
        while (performance.now() < end) { /* one simulated cold frame */ }
    }
    const start = performance.now();
    const check = await (""" + _FIRST_PAINT + """)(feed, prior, closing, t => frames.push({ t, tops: tops() }));
    requestAnimationFrame(loop);
    await action;
    const moving = () => Boolean(feed.parentElement.querySelector(':scope > .chat-deck-pictures'))
        || document.getAnimations().some((a) => ['paused', 'running'].includes(a.playState) && a.effect?.target?.parentElement === feed);
    while (moving() && performance.now() - start < 3000) await new Promise((done) => requestAnimationFrame(done));
    if (moving()) throw Error('the stack did not settle');
    check();
    await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
    stop = true;
    return { before, frames, after: tops(), presses, delayFirstFrame };
}"""
_SETTLED = """() => new Promise((done, fail) => {
    const feed = document.querySelector('#chat-messages');
    const still = () => !feed.parentElement.querySelector(':scope > .chat-deck-pictures')
        && !document.getAnimations().some((a) => ['paused', 'running'].includes(a.playState) && a.effect?.target?.parentElement === feed);
    const start = performance.now();
    const tick = () => (still() ? requestAnimationFrame(() => requestAnimationFrame(done))
        : performance.now() - start > 4000 ? fail(Error('the stack did not settle')) : requestAnimationFrame(tick));
    tick();
})"""
_TAG = """() => {
    const feed = document.querySelector('#chat-messages');
    const shown = (el) => el && !el.hidden && el.getClientRects().length;
    const front = feed.querySelector('.chat-live-card[data-task-id="bg-speaking-wake-1"]');
    let below = front.nextElementSibling;
    while (below && !shown(below)) below = below.nextElementSibling;
    front.dataset.track = 'front-a';
    if (below) below.dataset.track = 'below-a';
    const notes = [...feed.querySelectorAll(':scope > .chat-relay-note')];
    notes[notes.length - 1].dataset.track = 'front-b';
    notes[notes.length - 2].dataset.track = 'b2';
    notes[notes.length - 3].dataset.track = 'b1';
    let above = notes[notes.length - 3].previousElementSibling;
    while (above && !shown(above)) above = above.previousElementSibling;
    above.dataset.track = 'above-b';
}"""
# The pictures of a fold held in flight, and from the next gesture's click on A's front (after its own handler) every
# painted frame until they go: where each is drawn, when it went, and where B's front card is.
_CARRY = """() => {
    const feed = document.querySelector('#chat-messages');
    const pictures = () => [...document.querySelectorAll('.chat-deck-pictures > *')];
    const box = (n) => { const r = n.getBoundingClientRect();
        return { top: r.top, left: r.left, width: r.width, opacity: Number(getComputedStyle(n).opacity) }; };
    const front = () => feed.querySelector('[data-track="front-b"]').getBoundingClientRect().top;
    const held = pictures();
    const watch = window.__carry = { held: held.map(box), names: held.map((n) => n.dataset.track || ''), heldFront: front(),
        frames: [], gone: held.map(() => null), clicked: null, atClick: null, layer: null, stop: false };
    feed.querySelector('[data-track="front-a"]').addEventListener('click', () => {
        watch.clicked = performance.now();
        watch.atClick = held.map((n) => (n.isConnected ? box(n) : null));
        watch.layer = pictures().map((n) => n.dataset.track || '');
        // The layer goes at completion. The last frame sampled before that can still be far from the front.
        // Read each actual picture at its native finish, before the group's cleanup removes it.
        watch.landed = held.map(() => null);
        held.forEach((n, i) => {
            const flight = n.getAnimations().find(a => a.constructor.name === 'Animation');
            flight?.finished.then(() => { if (n.isConnected) watch.landed[i] = box(n).top; }, () => {});
        });
    }, { once: true });
    const loop = () => {
        if (watch.stop) return;
        const now = performance.now();
        held.forEach((n, i) => { if (!n.isConnected && watch.gone[i] == null) watch.gone[i] = now; });
        if (watch.clicked != null) watch.frames.push({ t: now, front: front(),
            tops: held.map((n) => (n.isConnected ? n.getBoundingClientRect().top : null)) });
        requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
    return held.length;
}"""
# The top of the band Main's reading place is read from (project_read_state.js readBand, as chat.js calls it).
_BAND_TOP = """() => {
    const feed = document.querySelector('#chat-messages'), header = document.querySelector('#page-chat .chat-page-header');
    let top = feed.getBoundingClientRect().top;
    if (header?.getClientRects().length) {
        const box = header.getBoundingClientRect(), tint = header.querySelector(':scope > .room-edge[data-edge="tint"]');
        const drawn = tint ? parseFloat(getComputedStyle(tint).height) - header.clientHeight : NaN;
        const edge = Number.isFinite(drawn) ? Math.max(0, drawn) : parseFloat(getComputedStyle(header).getPropertyValue('--edge-reach')) || 0;
        top = Math.max(top, box.bottom + edge * (header.offsetHeight > 0 && box.height > 0 ? box.height / header.offsetHeight : 1));
    }
    return top;
}"""


def _glides(track: dict, index: int, label: str, *, moves: bool = True) -> None:
    """No discontinuity at a gesture (a reversal included); demand actual intermediate geometry, not a wall-clock cadence."""
    path = [frame["tops"][index] for frame in track["frames"]]
    before, after = track["before"][index], track["after"][index]
    assert before is not None and after is not None and path and None not in path, (label, before, after, path)
    poses = []
    for press in track["presses"]:
        start, inverted = press["before"][index], press["after"][index]
        assert start is not None and inverted is not None and abs(start - inverted) <= 1.5, (label, start, inverted)
        poses.append(start)
    if track.get("delayFirstFrame"):
        assert abs(path[0] - before) <= 1.5, (label, "first frame spent the curve before painting", before, path[:4])
    if moves:
        if len(poses) > 1:  # A reversal was requested at an intermediate pose of the first leg.
            assert abs(poses[1] - before) > 8, (label, before, poses)
        else:
            lo, hi = sorted((before, after))
            assert hi - lo > 8 and any(lo + 2 < top < hi - 2 for top in path), (label, before, after, path)
    assert abs(path[-1] - after) <= 1.5, (label, path[-3:], after)


def _point(page, selector: str, words: str = "") -> tuple[float, float]:
    """Where the element is drawn now; `words`: on those words inside it (a row's own text beside its quote and
    buttons, an inline link's first line)."""
    return page.evaluate("""([s, words]) => {
        const el = document.querySelector(s);
        let r = el.getBoundingClientRect();
        const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
        for (let n = walker.nextNode(); words && n; n = walker.nextNode()) {
            if (!n.nodeValue.includes(words)) continue;
            const range = document.createRange(); range.selectNodeContents(n); r = range.getClientRects()[0]; break;
        }
        return [r.left + r.width / 2, r.top + Math.min(r.height / 2, 24)];
    }""", [selector, words])


def _press(page, selector: str, touch: bool, words: str = "") -> None:
    """A real press where the element is drawn now, without waiting for it to hold still: a finger on a touch page."""
    x, y = _point(page, selector, words)
    if touch:
        page.touchscreen.tap(x, y)
    else:
        page.mouse.click(x, y)


def _press_and_hold(page, selector, touch, share):
    """Hold the requested pose on the deck's first frame. Waiting until the driver returns can miss the entire fold."""
    page.evaluate("""share => {
        const feed = document.querySelector('#chat-messages');
        window.__held = 0;
        const change = new MutationObserver(() => {
            change.disconnect();
            // The deck scheduled its clock start in the same write that changed data-deck.
            requestAnimationFrame(() => {
                for (const a of document.getAnimations()) {
                    const el = a.effect?.target;
                    if (a.constructor.name !== 'Animation' || !(feed.contains(el) || el?.closest?.('.chat-deck-pictures'))) continue;
                    if (a.playState !== 'running' || a.startTime === null) continue;
                    const { delay, duration } = a.effect.getComputedTiming();
                    a.pause(); a.currentTime = delay + duration * share;
                    window.__held++;
                }
            });
        });
        change.observe(feed, { subtree: true, attributeFilter: ['data-deck'] });
    }""", share)
    _press(page, selector, touch)
    page.evaluate(_FRAMES)
    assert page.evaluate("() => window.__held") > 0


def _deck(page, selector: str) -> str | None:
    return page.locator(selector).get_attribute("data-deck")


@pytest.mark.parametrize("browser_engine,viewport", [
    ("webkit", (1100, 750)),
    ("webkit", (375, 812)),
    ("chromium", (1100, 750)),
], ids=["webkit-desktop", "webkit-touch", "chromium-desktop"])
def test_main_group_head_outside_press_escape_and_motion(direct_server_with_data, browser_engine, viewport, tmp_path):
    from playwright.sync_api import sync_playwright

    root = Path(direct_server_with_data["data_dir"])
    _seed_main_quiet_feed(root)
    _seed_second_stack(root)
    touch = viewport[0] < 600
    evidence = producer_evidence_dir(tmp_path, "main-deck-group")
    evidence.mkdir(parents=True, exist_ok=True)
    tag = f"{browser_engine}-{viewport[0]}"
    errors: list = []
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        page = browser.new_page(viewport={"width": viewport[0], "height": viewport[1]}, device_scale_factor=2,
                                has_touch=touch, is_mobile=touch)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        try:
            _open(page, direct_server_with_data["url"])
            page.locator(f'{FRONT_A}[data-deck="closed"]').wait_for(state="visible", timeout=10000)
            page.locator(f'{MAIN} .chat-relay-note[data-deck="closed"]').last.wait_for(state="visible")
            page.evaluate(_TAG)
            # Clicks that reached their targets, as the page saw them (bubbling, after every capture handler).
            page.evaluate("""() => { window.__reached = [];
                document.addEventListener('click', (e) => window.__reached.push(e.target.closest('.chat-bubble, textarea')?.className || ''));
            }""")
            page.evaluate("""() => { window.__openA = () => window.__deckPress(
                document.querySelector('#chat-messages [data-track="front-a"] .chat-relay-act')); }""")
            page.locator(FRONT_A).evaluate("n => n.scrollIntoView({ block: 'center' })")
            page.evaluate(_FRAMES)

            opened = page.evaluate(_TRACK, {"names": ["front-a", "below-a"], "act": "__openA",
                                            "delayFirstFrame": browser_engine == "webkit" and touch})
            _glides(opened, 0, "front opening", moves=False)
            _glides(opened, 1, "the row below opening")
            head = page.locator(HEAD)

            # 2. A press on the composer folds it; the field takes the press and the keyboard; the front in sight holds
            #    its place (with the front out of sight, the row in sight above the group would).
            field = page.locator("#chat-input")
            page.locator(FRONT_A).evaluate("n => n.scrollIntoView({ block: 'center' })")
            page.evaluate(_FRAMES)
            front_top = page.locator(FRONT_A).evaluate("n => n.getBoundingClientRect().top")
            _press(page, "#chat-input", touch)
            page.wait_for_function("s => document.querySelector(s)?.dataset.deck === 'closed'", arg=FRONT_A)
            page.evaluate(_SETTLED)
            assert head.count() == 0
            assert field.evaluate("n => n === document.activeElement")
            page.keyboard.type("hi")
            assert field.input_value().endswith("hi")
            assert abs(page.locator(FRONT_A).evaluate("n => n.getBoundingClientRect().top") - front_top) <= 1.5
            field.fill("")
            field.evaluate("n => n.blur()")

            # 3. A press on another row folds it, reaches that row and keeps it where it is on the screen.
            page.locator(ACT_A).click()
            page.evaluate(_SETTLED)
            owner = page.locator(OWNER_ROW).first
            owner.evaluate("n => n.scrollIntoView({ block: 'center' })")
            page.evaluate(_FRAMES)
            owner_top = owner.evaluate("n => n.getBoundingClientRect().top")
            page.evaluate("() => { window.__reached = []; }")
            _press(page, OWNER_ROW, touch)
            page.wait_for_function("s => document.querySelector(s)?.dataset.deck === 'closed'", arg=FRONT_A)
            page.evaluate(_SETTLED)
            assert any("chat-bubble" in str(c) for c in page.evaluate("() => window.__reached")), "the press reached its row"
            assert abs(owner.evaluate("n => n.getBoundingClientRect().top") - owner_top) <= 1.5

            # 4. Escape folds the group; a field keeps its own Escape.
            page.locator(ACT_A).click()
            page.evaluate(_SETTLED)
            field.focus()
            page.keyboard.press("Escape")
            assert _deck(page, FRONT_A) == "open", "Escape in a field is the field's"
            field.evaluate("n => n.blur()")
            page.keyboard.press("Escape")
            page.evaluate(_SETTLED)
            assert _deck(page, FRONT_A) == "closed"

            # 5. What takes the first press or Escape: a selection (read as the press starts), a menu, a staged reply.
            page.locator(ACT_A).click()
            page.evaluate(_SETTLED)
            select = """() => { const at = document.querySelector('#chat-messages [data-task-id="bg-wake-1"] .chat-live-title')
                || document.querySelector('#chat-messages [data-task-id="bg-wake-1"]');
                const range = document.createRange(); range.selectNodeContents(at);
                getSelection().removeAllRanges(); getSelection().addRange(range); }"""
            page.evaluate(select)
            _press(page, OWNER_ROW, touch)
            page.evaluate(_SETTLED)
            assert _deck(page, FRONT_A) == "open", "the press that ends a selection is the selection's"
            page.evaluate(select)
            page.keyboard.press("Escape")
            assert _deck(page, FRONT_A) == "open", "Escape with a selection is the selection's"
            page.evaluate("() => getSelection().removeAllRanges()")
            if not touch:
                page.locator(f'{MAIN} [data-task-id="bg-wake-1"]').click(button="right")
                page.locator(".chat-row-menu").wait_for(state="visible")
                _press(page, OWNER_ROW, touch)
                page.evaluate(_SETTLED)
                assert _deck(page, FRONT_A) == "open", "a press that closes a menu folds nothing"
                page.locator(".chat-row-menu").wait_for(state="detached")
            page.keyboard.press("Escape")
            page.evaluate(_SETTLED)
            assert _deck(page, FRONT_A) == "closed"

            # 6. Following the newest message: the stack at the end and the ordinary reply beside it glide together.
            # The reader's own way to the newest message: ↓ latest, which also makes the room follow it.
            page.evaluate("() => { const f = document.querySelector('#chat-messages'); f.scrollTop = 0; f.dispatchEvent(new Event('scroll')); }")
            page.locator("#chat-scroll-bottom").wait_for(state="visible")
            _press(page, "#chat-scroll-bottom", touch)
            page.wait_for_function("() => { const f = document.querySelector('#chat-messages'); return f.scrollHeight - f.scrollTop - f.clientHeight < 2; }")
            page.evaluate(_FRAMES)
            page.evaluate(_FRAMES)
            page.evaluate("""() => {
                const feed = document.querySelector('#chat-messages');
                const open = () => feed.querySelector('[data-track="front-b"] .chat-relay-act');
                const fold = () => feed.querySelector('.chat-deck-head');
                window.__openB = () => window.__deckPress(open());
                window.__foldB = () => window.__deckPress(fold());
                window.__midDeck = () => {
                    for (const a of document.getAnimations()) {
                        const el = a.effect?.target;
                        if (a.constructor.name !== 'Animation' || !(feed.contains(el) || el?.closest('.chat-deck-pictures'))) continue;
                        const { delay, duration } = a.effect.getComputedTiming();
                        a.pause(); a.currentTime = delay + duration / 3;
                    }
                };
                window.__reverseB = () => { window.__openB(); window.__midDeck(); window.__foldB(); };
            }""")
            followed = page.evaluate(_TRACK, {"names": ["front-b", "above-b"], "act": "__openB"})
            _glides(followed, 1, "reply beside the stack, opening while following")
            _glides(followed, 0, "front of the stack, opening while following", moves=False)
            folded = page.evaluate(_TRACK, {"names": ["front-b", "above-b"], "act": "__foldB", "closing": True})
            _glides(folded, 1, "reply beside the stack, folding while following")
            _glides(folded, 0, "front of the stack, folding while following", moves=False)
            # Quick reversal: the head pressed while the group still opens; every row sets out from where it is drawn.
            reversed_ = page.evaluate(_TRACK, {"names": ["front-b", "above-b"], "act": "__reverseB", "closing": True})
            _glides(reversed_, 1, "reply beside the stack, reversing")
            _glides(reversed_, 0, "front of the stack, reversing", moves=False)
            assert _deck(page, FRONT_B) == "closed" and head.count() == 0
            assert page.locator(f"{MAIN} ~ .chat-deck-pictures, .chat-deck-pictures + {MAIN}").count() == 0
            # ...and back: a fold reopened at once sets its cards out from their pictures.
            page.locator(f'{FRONT_B} .chat-relay-act').click()
            page.evaluate(_SETTLED)
            page.evaluate("""() => { window.__reopenB = () => {
                window.__foldB();
                const feed = document.querySelector('#chat-messages');
                const picture = feed.previousElementSibling;
                window.__ghosts = picture.matches('.chat-deck-pictures') ? picture.childElementCount : 0;
                window.__copies = [...picture.querySelectorAll('[data-message-key]')].map((n) => n.dataset.messageKey);
                window.__isolated = window.__copies.length > 0 && window.__copies.every((key) =>
                    [...feed.querySelectorAll('[data-message-key]')].filter((n) => n.dataset.messageKey === key).length === 1);
                window.__midDeck();
                // Each tucked card's picture where the fold has drawn it, then the card's first pose coming back.
                const cards = ['b1', 'b2'].map((name) => feed.querySelector(`[data-track="${name}"]`));
                const ghosts = cards.map((el) => (el.__deckGhost?.isConnected ? el.__deckGhost : null));
                const drawn = ghosts.map((ghost) => ghost && ghost.getBoundingClientRect().top);
                window.__openB();
                window.__comeBack = cards.map((el, i) => ghosts[i] && { name: el.dataset.track, picture: drawn[i],
                    card: el.getBoundingClientRect().top, gone: !ghosts[i].isConnected });
            }; }""")
            reopened = page.evaluate(_TRACK, {"names": ["front-b", "above-b"], "act": "__reopenB"})
            assert page.evaluate("() => window.__ghosts") > 0, "the fold drew its cards as pictures"
            assert page.evaluate("() => window.__isolated"), "the live history/media key sees one original during the fold"
            came_back = [card for card in page.evaluate("() => window.__comeBack") if card]
            (evidence / f"{tag}-reversal.json").write_text(json.dumps(came_back), encoding="utf-8")
            assert came_back and all(abs(c["card"] - c["picture"]) <= 1.5 and c["gone"] for c in came_back), \
                ("a card coming back sets out from its picture, which then goes", came_back)
            _glides(reopened, 1, "reply beside the stack, reopening")
            assert _deck(page, FRONT_B) == "open" and head.count() == 1
            assert head.locator(".chat-deck-head-count").inner_text() == "3 notes"
            assert page.locator(f"{MAIN} ~ .chat-deck-pictures, .chat-deck-pictures + {MAIN}").count() == 0

            # 7. One group folding (held at a fifth of its curve) while a real press opens the other: the press acts where
            #    it lands, the folding cards' pictures go on from where they are drawn on the new gesture's clock beside
            #    the opening card's own, and the rows in sight set out from where they are drawn.
            page.set_viewport_size({"width": viewport[0], "height": 1400})
            page.evaluate(_FRAMES)
            page.locator(FRONT_A).evaluate("""n => { const f = n.parentElement;
                f.scrollTop += n.getBoundingClientRect().top - f.getBoundingClientRect().top - 140; }""")
            page.evaluate(_FRAMES)
            sight = [page.evaluate(_IN_SIGHT, s) for s in (ACT_A, f'{MAIN} [data-track="b1"]')]
            assert all(s["drawn"] and s["from"] <= s["top"] and s["bottom"] <= s["to"] for s in sight), sight
            page.evaluate("""() => {
                const feed = document.querySelector('#chat-messages');
                window.__flips = { a: [], b: [] };
                for (const [key, name] of [['a', 'front-a'], ['b', 'front-b']]) {
                    const el = feed.querySelector(`[data-track="${name}"]`);
                    let last = el.dataset.deck;  // a repaint that writes the same state is no flip
                    new MutationObserver(() => {
                        if (el.dataset.deck !== last) window.__flips[key].push(last = el.dataset.deck);
                    }).observe(el, { attributeFilter: ['data-deck'] });
                }
            }""")
            _press_and_hold(page, HEAD, touch, 0.2)
            assert page.evaluate(_CARRY) > 0, "the fold drew its leaving cards as pictures"
            _press_to_open(page, ACT_A, touch)
            page.evaluate(_SETTLED)
            clock = page.evaluate(_CHECK_FLIGHT)
            carry = page.evaluate("() => { const w = window.__carry; w.stop = true; return w; }")
            flips = page.evaluate("() => window.__flips")
            open_ms = page.evaluate("() => parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--motion-open'))")
            (evidence / f"{tag}-carried-pictures.json").write_text(json.dumps(dict(carry, flips=flips, open_ms=open_ms, clock=clock)),
                                                                   encoding="utf-8")
            assert carry["atClick"] and all(carry["atClick"]), ("the pictures were drawn as the opening began", carry)
            for name, held, at_click in zip(carry["names"], carry["held"], carry["atClick"]):
                assert all(abs(at_click[k] - held[k]) <= 1.5 for k in ("top", "left", "width")) \
                    and abs(at_click["opacity"] - held["opacity"]) <= 0.05, (name, held, at_click)
            assert sorted(carry["layer"]) == sorted([*carry["names"], "front-a"]), carry["layer"]
            assert abs(carry["frames"][0]["front"] - carry["heldFront"]) <= 1.5, \
                ("the folding front card set out where it was drawn", carry["heldFront"], carry["frames"][:2])
            for i, name in enumerate(carry["names"]):
                assert carry["gone"][i] is not None, (name, "picture still present")
                elapsed = (carry["gone"][i] - carry["clicked"] - clock["heldMs"]) * clock["rate"]
                assert elapsed >= 0.6 * open_ms, \
                    (name, "the picture went before the new gesture's clock ran", carry["gone"][i], carry["clicked"])
                path = [frame["tops"][i] for frame in carry["frames"] if frame["tops"][i] is not None]
                start, end, front = carry["atClick"][i]["top"], carry["landed"][i], carry["frames"][-1]["front"]
                assert path and end is not None, (name, "no native finish in the layer", path, end)
                lo, hi = sorted((start, end))
                assert abs(end - front) <= 6 and (hi - lo <= 8 or any(lo + 2 < top < hi - 2 for top in path)), \
                    (name, "the picture travels to its front card", start, end, front, path)
            assert flips == {"a": ["open"], "b": ["closed"]}, flips
            assert head.count() == 1 and head.locator(".chat-deck-head-count").inner_text() == "5 updates"
            # ...and the other group's capsule pressed while this one is open: its own click comes first, then one write
            # opens it and folds this one.
            page.locator(FRONT_B).evaluate("n => n.scrollIntoView({ block: 'center' })")
            page.evaluate(_FRAMES)
            page.evaluate("""() => {
                const feed = document.querySelector('#chat-messages');
                const a = feed.querySelector('[data-track="front-a"]'), b = feed.querySelector('[data-track="front-b"]');
                b.addEventListener('click', () => { window.__targetSawOtherOpen = a.dataset.deck === 'open'; },
                    { capture: true, once: true });
            }""")
            _press(page, f'{FRONT_B} .chat-relay-act', touch)
            page.evaluate(_SETTLED)
            assert page.evaluate("() => window.__targetSawOtherOpen"), "the target received its click before the other group folded"
            flips = page.evaluate("() => window.__flips")
            assert flips == {"a": ["open", "closed"], "b": ["closed", "open"]}, flips
            assert head.count() == 1 and head.locator(".chat-deck-head-count").inner_text() == "3 notes"
            # B opening, not folding: capture the drawn pose at the trusted press on A, then the new fold's pictures.
            _press(page, HEAD, touch)
            page.evaluate(_SETTLED)
            b_act = f'{FRONT_B} .chat-relay-act'
            # Center the pair in the readable band, not A alone in the feed: the floating composer can cover B.
            page.evaluate("""([a, b]) => {
                const f = document.querySelector('#chat-messages'), band = f.getBoundingClientRect();
                const composer = document.querySelector('#chat-input-area').getBoundingClientRect();
                const latest = document.querySelector('#chat-scroll-bottom').getBoundingClientRect();
                const ceiling = latest.height ? Math.min(composer.top, latest.top) : composer.top;
                const top = document.querySelector(a).getBoundingClientRect().top;
                const bottom = document.querySelector(b).getBoundingClientRect().bottom;
                f.scrollTop += (top + bottom - band.top - Math.min(band.bottom, ceiling)) / 2;
            }""", [ACT_A, b_act])
            page.evaluate(_FRAMES)

            def hit(act):
                return page.evaluate("""([s, x, y]) => {
                    const target = document.elementFromPoint(x, y);
                    return { x, y, hit: document.querySelector(s).contains(target), actual: target?.className || '' };
                }""", [act, *_point(page, act)])

            hits = [hit(ACT_A), hit(b_act)]
            (evidence / f"{tag}-opening-hits.json").write_text(json.dumps(hits), encoding="utf-8")
            assert all(item["hit"] for item in hits), hits
            _press_and_hold(page, b_act, touch, 1 / 3)
            assert _deck(page, FRONT_B) == "open", "the first press must open B"
            a_hit = hit(ACT_A)
            assert a_hit["hit"], a_hit
            page.evaluate("""() => {
                const feed = document.querySelector('#chat-messages'), a = feed.querySelector('[data-track="front-a"]');
                const pose = (n) => { const {top, left, width} = n.getBoundingClientRect();
                    return {top, left, width, opacity: Number(getComputedStyle(n).opacity)}; };
                addEventListener('pointerdown', (e) => {
                    const b = feed.querySelector('[data-track="front-b"]');
                    const card = feed.querySelector('[data-track="b1"]');
                    window.__handoff = {trusted: e.isTrusted, hit: a.contains(e.target), state: b.dataset.deck,
                        mid: card.getAnimations().some((m) => m.effect.getComputedTiming().progress > 0
                            && m.effect.getComputedTiming().progress < 1), down: pose(card), downFront: pose(b)};
                    a.addEventListener('click', () => { Object.assign(window.__handoff, {
                        leaving: card.__deckGhost && pose(card.__deckGhost), nextFront: pose(b), targetOpen: a.dataset.deck,
                        otherClosed: b.dataset.deck }); }, {once: true});
                }, {capture: true, once: true});
            }""")
            _press(page, ACT_A, touch)
            page.evaluate(_SETTLED)
            handoff = page.evaluate("() => ({ ...window.__handoff, flips: window.__flips })")
            (evidence / f"{tag}-opening-handoff.json").write_text(json.dumps(dict(handoff, a_hit=a_hit)), encoding="utf-8")
            assert handoff["trusted"] and handoff["hit"] and handoff["mid"] and handoff["state"] == "open", handoff
            assert handoff["targetOpen"] == "open" and handoff["otherClosed"] == "closed", handoff
            for before, after in (("down", "leaving"), ("downFront", "nextFront")):
                assert handoff[after] and all(abs(handoff[before][k] - handoff[after][k]) <= 1.5
                    for k in ("top", "left", "width")), handoff
                assert abs(handoff[before]["opacity"] - handoff[after]["opacity"]) <= 0.05, handoff
            assert handoff["flips"] == {"a": ["open", "closed", "open"],
                                        "b": ["closed", "open", "closed", "open", "closed"]}, handoff
            _press(page, f'{FRONT_B} .chat-relay-act', touch)
            page.evaluate(_SETTLED)
            page.set_viewport_size({"width": viewport[0], "height": viewport[1]})
            page.evaluate(_FRAMES)

            if not touch:
                # 7b. Rows that split the open group (questions dated between its notes), the keyboard on its head: the
                #     head goes with the two notes left and the keyboard with it; when those split too and no group is
                #     left, the keyboard stays in the card the head lay in, never on the page.
                b1, b2 = f'{MAIN} [data-track="b1"]', f'{MAIN} [data-track="b2"]'
                page.locator(HEAD).focus()
                assert page.locator(b1).evaluate("n => n.contains(document.activeElement)")
                split = """([s, label]) => { const n = document.querySelector(s), row = document.createElement('div');
                    row.className = 'chat-bubble assistant'; row.dataset.probe = 'split'; row.textContent = label; n.after(row); }"""
                where = """s => { const n = document.querySelector(s), a = document.activeElement;
                    return { inside: n.contains(a), page: a === document.body, head: Boolean(a?.matches?.('.chat-deck-head')),
                        focused: a?.className || a?.tagName || '',
                        heads: [...document.querySelectorAll('#chat-messages .chat-deck-head')]
                            .map((h) => h.closest('[data-track]')?.dataset.track || '') }; }"""
                page.evaluate(split, [b1, "A question dated after the first note."])
                page.evaluate(_FRAMES)
                kept = page.evaluate(where, b2)
                page.evaluate(split, [b2, "A question dated after the second note."])
                page.evaluate(_FRAMES)
                alone = page.evaluate(where, b2)
                (evidence / f"{tag}-split-focus.json").write_text(json.dumps({"kept": kept, "alone": alone}), encoding="utf-8")
                assert kept["heads"] == ["b2"] and kept["head"] and kept["inside"], kept
                assert alone["heads"] == [] and alone["inside"] and not alone["head"] and not alone["page"], alone
                page.evaluate("() => document.querySelectorAll('#chat-messages [data-probe=\"split\"]').forEach((n) => n.remove())")
                page.evaluate(_FRAMES)
                page.evaluate(_SETTLED)
                if head.count():
                    head.first.click()
                    page.evaluate(_SETTLED)

                # 7c. A press that leaves Main (Settings) folds the open group where it lies, at once: what Settings shows
                #     keeps the keyboard, and Main comes back with the reader's line where it was and nothing moving.
                page.locator(ACT_A).click()
                page.evaluate(_SETTLED)
                band_top = page.evaluate(_BAND_TOP)
                page.locator(FRONT_A).evaluate("""(n, top) => { const f = n.parentElement;
                    f.scrollTop += n.getBoundingClientRect().top - top + 20; }""", band_top)
                page.evaluate(_FRAMES)
                page.wait_for_timeout(150)
                tops = """() => Object.fromEntries(['front-a', 'below-a'].map((name) => [name,
                    document.querySelector(`#chat-messages [data-track="${name}"]`).getBoundingClientRect().top]))"""
                before = page.evaluate(tops)
                focus = """() => { const el = document.activeElement;
                    return { name: el?.id || el?.className || el?.tagName || '', main: Boolean(el?.closest?.('#page-chat')) }; }"""
                page.locator(FRONT_A).evaluate("""front => {
                    const feed = front.parentElement;
                    window.__hiddenFold = null;
                    const watch = new MutationObserver(() => {
                        if (front.dataset.deck !== 'closed') return;
                        watch.disconnect();
                        window.__hiddenFold = {
                            away: !document.querySelector('#page-chat.active'),
                            moving: feed.getAnimations({subtree: true}).some(a => a.constructor.name === 'Animation'
                                && ['running', 'paused'].includes(a.playState)),
                            pictures: Boolean(feed.parentElement.querySelector(':scope > .chat-deck-pictures')),
                        };
                    });
                    watch.observe(front, { attributeFilter: ['data-deck'] });
                }""")
                settings = page.locator('#primary-sidebar [data-nav-page="settings"]')
                settings.click()
                page.locator("#page-settings.active").wait_for(state="attached")
                landed = page.evaluate(focus)
                page.wait_for_function("() => window.__hiddenFold !== null")
                at_fold = page.evaluate("() => window.__hiddenFold")
                assert at_fold == {"away": True, "moving": False, "pictures": False}, at_fold
                page.wait_for_timeout(300)
                away = {"focus": page.evaluate(focus), "deck": _deck(page, FRONT_A)}
                page.locator('#primary-sidebar [data-nav-page="chat"]').click()
                page.locator("#page-chat.active").wait_for(state="attached")
                page.evaluate(_FRAMES)
                moving = page.evaluate("""() => Boolean(document.querySelector('.chat-deck-pictures'))
                    || document.getAnimations().some((a) => a.playState === 'running'
                        && a.effect?.target?.parentElement === document.querySelector('#chat-messages'))""")
                rested = page.evaluate(_STILL)
                back = page.evaluate(tops)
                (evidence / f"{tag}-leave-and-return.json").write_text(json.dumps(dict(
                    band_top=band_top, before=before, landed=landed, at_fold=at_fold, away=away, moving=moving, back=back)),
                    encoding="utf-8")
                assert away["deck"] == "closed", "the group folded while Main was away"
                assert away["focus"] == landed and not landed["main"], (landed, away)
                assert not moving and rested, "Main came back still"
                # The line read lies in the front card, which stays drawn: the folded cards above it took no place from it.
                assert abs(back["front-a"] - before["front-a"]) <= 1.5, (before, back)
                page.locator(ACT_A).click()
                page.evaluate(_SETTLED)

                # 7d. Keyboard navigation leaves the group open. A free Escape in Settings belongs to that page,
                #     and the pointer press to return begins outside Main too.
                assert _deck(page, FRONT_A) == "open"
                settings.press("Enter")
                page.locator("#page-settings.active").wait_for(state="attached")
                page.evaluate("""() => {
                    document.activeElement?.blur();
                    document.addEventListener('keydown', (e) => { window.__settingsEscape = e; }, { capture: true, once: true });
                }""")
                page.keyboard.press("Escape")
                key = page.evaluate("""() => { const e = window.__settingsEscape;
                    return e && { trusted: e.isTrusted, body: e.target === document.body, prevented: e.defaultPrevented };
                }""")
                assert key == {"trusted": True, "body": True, "prevented": False}, key
                assert page.locator("#page-settings.active").count() == 1 and _deck(page, FRONT_A) == "open"
                page.locator('#primary-sidebar [data-nav-page="chat"]').click()
                page.locator("#page-chat.active").wait_for(state="attached")
                page.evaluate(_SETTLED)
                assert _deck(page, FRONT_A) == "open"

            # 8. A docked Project takes the first Escape; changing rooms leaves no head and no pictures behind.
            if not touch:
                page.locator(".nav-project-row", has_text="Release checks").click()
                page.locator(".project-panel").wait_for(state="visible")
                page.evaluate(_SETTLED)
                assert _deck(page, FRONT_A) == "closed", "the press on the sidebar was outside the group"
                assert page.locator(".project-panel .chat-deck-head").count() == 0
                page.evaluate("() => document.activeElement?.blur()")
                page.keyboard.press("Escape")
                page.locator(".project-panel").wait_for(state="hidden")
                # The panel covers Main at this width: open the group first, then dock the Project from the keyboard
                # (a key's click is no press outside, so the group stays open under the panel).
                page.locator(ACT_A).click()
                page.evaluate(_SETTLED)
                page.locator(".nav-project-row", has_text="Release checks").focus()
                page.keyboard.press("Enter")
                page.locator(".project-panel").wait_for(state="visible")
                page.evaluate(_SETTLED)
                assert _deck(page, FRONT_A) == "open"
                page.evaluate("() => document.activeElement?.blur()")
                page.keyboard.press("Escape")
                page.locator(".project-panel").wait_for(state="hidden")
                assert _deck(page, FRONT_A) == "open", "the first Escape closed the docked Project only"
                page.keyboard.press("Escape")
                page.evaluate(_SETTLED)
                assert _deck(page, FRONT_A) == "closed"
            assert page.locator(".chat-deck-pictures").count() == 0

            # 9. Light theme, open (evidence), and reduced motion: nothing travels, the new cards only fade.
            if _deck(page, FRONT_A) == "open":  # touch skipped step 8
                page.locator(HEAD).click()
                page.evaluate(_SETTLED)
            page.evaluate("() => { document.documentElement.dataset.theme = 'light'; }")
            page.locator(ACT_A).click()
            page.evaluate(_SETTLED)
            page.screenshot(path=str(evidence / f"{tag}-light-open.png"), animations="disabled")
            page.locator(HEAD).click()
            page.evaluate(_SETTLED)
            page.emulate_media(reduced_motion="reduce")
            travel = """() => document.getAnimations().filter((a) => a.effect?.target?.closest?.('#chat-messages'))
                .map((a) => a.effect.getKeyframes().some((k) => k.transform && !/^(none|translateY\\(0px\\))$/.test(k.transform)))"""
            page.locator(ACT_A).click()
            assert not any(page.evaluate(travel))
            page.evaluate(_SETTLED)
            page.locator(HEAD).click()
            assert not any(page.evaluate(travel))
            page.evaluate(_SETTLED)
            assert _deck(page, FRONT_A) == "closed"
            assert not errors, errors
        finally:
            try:
                page.screenshot(path=str(evidence / f"{tag}-last.png"))
            except Exception:
                pass
            browser.close()


def test_main_group_yields_to_the_control_that_owns_the_gesture(direct_server_with_data):
    from playwright.sync_api import expect, sync_playwright

    _seed_main_quiet_feed(Path(direct_server_with_data["data_dir"]))
    with sync_playwright() as pw:
        browser = pw.webkit.launch(headless=True)
        page = browser.new_page(viewport={"width": 1720, "height": 860}, reduced_motion="reduce")
        url = direct_server_with_data["url"]
        _open(page, url)
        field, front, head = page.locator("#chat-input"), page.locator(FRONT_A), page.locator(HEAD)
        staged = page.locator("#page-chat .chat-quote--composer:not([inert])")

        def open_group():
            page.locator(ACT_A).evaluate("n => n.click()")
            expect(front).to_have_attribute("data-deck", "open")

        def press_field():
            box = field.bounding_box()
            page.mouse.click(box["x"] + 22, box["y"] + box["height"] / 2)
            expect(field).to_be_focused()

        def stays_open():
            page.evaluate(_FRAMES)
            expect(front).to_have_attribute("data-deck", "open")

        open_group()
        capsule = page.locator("#chat-context-mode .chat-capsule, #chat-context-mode.chat-capsule")
        capsule_head = capsule.locator(".chat-capsule-head")
        capsule_head.press("Enter")
        expect(capsule).to_have_attribute("data-open", "true")
        page.keyboard.press("Escape")
        expect(capsule).to_have_attribute("data-open", "false")
        expect(capsule_head).to_be_focused()
        stays_open()
        page.keyboard.press("Escape")
        expect(front).to_have_attribute("data-deck", "closed")

        open_group()
        capsule_head.press("Enter")
        press_field()
        expect(capsule).to_have_attribute("data-open", "false")
        stays_open()
        press_field()
        expect(front).to_have_attribute("data-deck", "closed")

        source = page.locator(f'{MAIN} .chat-bubble.assistant').filter(has_text="Good morning — the nightly checks finished cleanly.")
        address = source.get_attribute("data-row-address")
        assert address
        reply = source.locator(".chat-message-reply")
        reply.evaluate("n => n.click()")
        expect(staged).to_be_visible()
        open_group()
        field.press("Escape")
        expect(staged).to_have_count(0)
        stays_open()
        reply.evaluate("n => n.click()")
        search = page.locator("#page-chat .chat-find-input")
        page.keyboard.press("ControlOrMeta+f")
        expect(search).to_be_focused()
        page.keyboard.press("Escape")
        expect(search).to_be_hidden()
        stays_open()
        page.keyboard.press("ControlOrMeta+f")
        expect(search).to_be_focused()
        press_field()
        expect(front).to_have_attribute("data-deck", "closed")
        expect(staged).to_be_visible()
        expect(search).to_be_visible()
        page.keyboard.type("ac")
        page.keyboard.press("ArrowLeft")
        page.keyboard.type("b")
        expect(field).to_have_value("abc")
        field.press("Enter")
        expect(page.locator(f'{MAIN} .chat-bubble.user[data-row-address]').filter(has_text="abc")).to_have_count(1)
        saved = page.request.get(f"{url}/api/chat/history?chat_id=1").json()["messages"]
        assert [row["reply_to"]["address"] for row in saved if row.get("text") == "abc" and row.get("role") == "user"] == [address]
        search.press("Escape")

        open_group()
        details = page.locator(f'{MAIN} [data-task-id="bg-presence-1"] [data-live-disclosure]')
        more = page.locator(f'{MAIN} .chat-relay-more')
        for control in (details, more):
            control.click()
            press_field()
            stays_open()
            expect(control).to_have_attribute("aria-expanded", "true")
            if control is more:
                # The keyboard on the full note's `more`: Escape keeps what the note shows, and the group with it.
                more.focus()
                page.keyboard.press("Escape")
                stays_open()
                expect(more).to_have_attribute("aria-expanded", "true")
                expect(more).to_be_focused()
            control.click()
        head.press("Escape")
        expect(front).to_have_attribute("data-deck", "closed")
        # Only what is drawn holds the group: a timeline line left expanded under closed Details is not.
        open_group()
        timeline = page.locator(f'{MAIN} [data-task-id="bg-presence-1"] .chat-live-timeline')
        expect(timeline).to_be_hidden()
        timeline.evaluate("""n => { const line = document.createElement('div');
            line.className = 'chat-live-line-toggle'; line.setAttribute('aria-expanded', 'true'); n.append(line); }""")
        press_field()
        expect(front).to_have_attribute("data-deck", "closed")

        open_group()
        page.locator(".nav-project-row", has_text="Release checks").press("Enter")
        panel = page.locator(".project-panel")
        expect(panel).to_be_visible()
        # Main stays mounted and non-inert on a desk, but its Project scrim still takes a pointer press.
        scrim = page.locator("#project-panel-backdrop")
        expect(scrim).to_be_visible()
        target = field.evaluate("""n => { const r = n.getBoundingClientRect();
            return document.elementFromPoint(r.x + 22, r.y + r.height / 2)?.id; }""")
        assert target == "project-panel-backdrop", target
        _press(page, "#chat-input", touch=False)
        expect(panel).to_be_hidden()
        expect(scrim).to_be_hidden()
        stays_open()
        # Now the same ordinary press reaches and focuses the composer, and also folds the group.
        press_field()
        expect(front).to_have_attribute("data-deck", "closed")
        browser.close()


def test_main_map_pick_does_not_open_its_stack_or_fold_the_neighbor(tmp_path):
    from tests.test_task_card_b_browser import _at, _done, _history, _say, _skip_without_smoke, card_room

    playwright = _skip_without_smoke()
    parent = "bg-speaking-wake-1"
    frames = []
    for task_id, minute in (("early-check", 30), (parent, 31), ("other-check", 33), ("late-check", 34)):
        frames += [_say(task_id, "Scheduled verification complete.", _at(f"22:{minute}:00"), suggested_name=task_id),
                   _done(task_id, _at(f"22:{minute}:50"), quiet_effective=True)]
    frames.append(("chat", {"chat_id": 1, "role": "user", "ts": _at("22:32"), "text": "Anything else?"}))
    # A settled team this wide waits behind its Team door; its list names every member, one row each.
    for i in range(24):
        child = f"morning-check-{i}"
        frames.append(_say(child, "Check complete.", _at(f"22:31:{i + 1:02d}"), subagent_task_id=child,
                           subagent_event="completed", parent_task_id=parent, root_task_id=parent,
                           delegation_role="subagent", subagent_role=f"Check {i + 1}", status="completed"))

    expect = playwright.expect
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "dark", 390, 844, coarse=True,
                                                       rows=_history(frames)) as room:
        page = room["page"]
        page.emulate_media(reduced_motion="reduce")
        page.set_default_timeout(5000)
        front = page.locator(FRONT_A)
        expect(front).to_have_attribute("data-deck", "closed")
        front.locator(f'[data-team="{parent}"][aria-expanded="false"]').tap()
        hits = front.locator('.task-map-roster:not([hidden]) .task-map-member')
        expect(hits.first).to_be_visible()
        second = page.locator(f'{MAIN} > .chat-live-card[data-task-id="late-check"]')
        second.locator('.chat-relay-act').tap()
        expect(second).to_have_attribute("data-deck", "open")
        expect(front).to_have_attribute("data-deck", "closed")

        # Record the trusted browser hit, not merely the selector asked of the driver.
        page.evaluate("""() => { window.__mapPress = [];
            for (const type of ['pointerdown', 'click']) document.addEventListener(type, (e) => {
                const {tagName} = e.target, member = Boolean(e.target.closest?.('.task-map-member'));
                window.__mapPress.push({type, tagName, member, trusted: e.isTrusted, pointer: e.pointerType});
            }, true);
        }""")
        hits.first.scroll_into_view_if_needed()
        _save_shot(page, tmp_path, "map-before-press")
        hit = hits.first.evaluate("""n => { const r = n.getBoundingClientRect(), x = r.x + r.width / 2, y = r.y + r.height / 2;
            return {x, y, exact: n.contains(document.elementFromPoint(x, y))}; }""")
        assert hit["exact"], hit
        page.touchscreen.tap(hit["x"], hit["y"])
        plate = front.locator('.chat-live-card.subagent[data-map-place="plate"]')
        page.evaluate(_SETTLED)
        trace = {"press": page.evaluate("window.__mapPress"), "plate": plate.is_visible(),
                 "states": [front.get_attribute("data-deck"), second.get_attribute("data-deck")]}
        dest = producer_evidence_dir(tmp_path, "main-background-deck")
        (dest / "map-press.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
        _save_shot(page, tmp_path, "map-after-press")
        assert any(e["type"] == "pointerdown" and e["pointer"] == "touch" and e["trusted"] for e in trace["press"]), trace
        assert any(e["type"] == "click" and e["member"] and e["trusted"] for e in trace["press"]), trace
        assert trace["plate"], trace
        assert trace["states"] == ["closed", "open"], trace

        # The map's own Back gives the list back, opening and folding no stack either.
        front.locator('.task-map-head > [data-back]').tap()
        expect(hits.first).to_be_visible()
        expect(plate).to_have_count(0)
        expect(front).to_have_attribute("data-deck", "closed")
        expect(second).to_have_attribute("data-deck", "open")
        # The timestamp is plain card face, and the explicit capsule still opens the same stack.
        front.locator('.chat-bg-deck-span').tap()
        expect(front).to_have_attribute("data-deck", "open")
        expect(second).to_have_attribute("data-deck", "closed")
        page.locator(HEAD).tap()
        expect(front).to_have_attribute("data-deck", "closed")
        front.locator('.chat-relay-act').tap()
        expect(front).to_have_attribute("data-deck", "open")


def _seed_jump_feed(root: Path) -> dict[str, str]:
    """Main for jumps: a group of notes older than the first page (150 messages), plain messages, a recent group in the
    middle of the newest page, then three ways back to a row (a quote into the recent group, a row link to the question
    above it, a quote into the older group) and more plain messages. Returns the rows' addresses by name."""
    start = datetime(2026, 10, 21, 8, 0, tzinfo=timezone.utc)
    rows: list[dict] = []

    def say(text: str, **extra) -> dict:
        row = {"chat_id": 1, "ts": (start + timedelta(minutes=len(rows))).isoformat(), "direction": "out",
               "text": text, **extra}
        ds.append(root, "chat", row, feed=True)
        rows.append(row)
        return row

    def notes(kind: str) -> list[dict]:
        return [say(f"{kind.title()} note {i + 1}: the check finished and its evidence is saved.", type="relay_entry",
                    client_message_id=f"{kind}-relay-{i}",
                    relay={"relay_id": f"{kind}-relay-{i}", "sender": {"name": "Main", "chat_id": 1},
                           "summary": f"{kind.title()} check {i + 1} finished; evidence saved."}) for i in range(3)]

    def plain(count: int, first: int) -> None:
        for i in range(first, first + count):
            say(f"Plain message {i}: nothing to fold here.", direction="in" if i % 2 else "out")

    address = lambda row: reference_from_row(row)["address"]  # noqa: E731
    say("What did the older works find?", direction="in")
    older = notes("older")
    plain(160, 1)
    question = say("Anything else from the works?", direction="in")
    recent = notes("recent")
    into = say("Back to the recent group's first note.", direction="in", reply_to=reference_from_row(recent[0]))
    link = say(f"The [question before the recent group]({address(question)}) is answered by its notes.")
    far = say("And the older group's second note?", direction="in", reply_to=reference_from_row(older[1]))
    plain(12, 161)
    return {name: address(row) for name, row in (("older", older[1]), ("older_front", older[2]), ("question", question),
                                                 ("recent", recent[0]), ("recent_mid", recent[1]),
                                                 ("recent_front", recent[2]), ("into", into), ("link", link), ("far", far))}


# Where a row is drawn against the band the reader sees (under the header, above the composer), and who has the keyboard.
_IN_SIGHT = """s => {
    const el = document.querySelector(s), feed = document.querySelector('#chat-messages');
    const r = el.getBoundingClientRect(), f = feed.getBoundingClientRect();
    const composer = feed.closest('.page, .chat-instance-panel')?.querySelector('.chat-input-area');
    return { top: r.top, bottom: r.bottom, from: f.top, to: Math.min(f.bottom, composer?.getBoundingClientRect().top ?? f.bottom),
        drawn: el.getClientRects().length > 0, focused: document.activeElement === el, deck: el.dataset.deck || '' };
}"""
# The group's own motion (element animations of rows and pictures) until it holds still, bounded.
_STILL = """async () => {
    const feed = document.querySelector('#chat-messages');
    const ours = (a) => a.constructor.name === 'Animation'
        && (a.effect?.target?.parentElement === feed || a.effect?.target?.closest?.('.chat-deck-pictures'));
    const moving = () => Boolean(feed.parentElement.querySelector(':scope > .chat-deck-pictures'))
        || document.getAnimations().some((a) => ours(a) && ['paused', 'running'].includes(a.playState));
    const start = performance.now();
    while (moving() && performance.now() - start < 4000) await new Promise((done) => requestAnimationFrame(done));
    await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
    return !moving();
}"""
# The row at the middle of the band: what the reader is reading.
_READ_ROW = """() => {
    const feed = document.querySelector('#chat-messages'), f = feed.getBoundingClientRect(), mid = (f.top + f.bottom) / 2;
    const rows = [...feed.querySelectorAll(':scope > [data-row-address]')].filter((n) => n.getClientRects().length);
    const row = rows.find((n) => { const r = n.getBoundingClientRect(); return r.top <= mid && r.bottom >= mid; })
        || rows.find((n) => n.getBoundingClientRect().top >= mid);
    return { address: row.dataset.rowAddress, top: row.getBoundingClientRect().top };
}"""
# Painted frames of named rows from now on, around a real press made in between; then, bounded, until the group holds still.
_RECORD = """selectors => {
    const tops = () => selectors.map((s) => { const el = document.querySelector(s);
        return el && el.getClientRects().length ? el.getBoundingClientRect().top : null; });
    const rec = window.__rec = { before: tops(), frames: [], stop: false };
    const loop = () => { if (rec.stop) return; rec.frames.push(tops()); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
    rec.tops = tops;
}"""
_RECORDED = """async () => {
    const rec = window.__rec, feed = document.querySelector('#chat-messages');
    const moving = () => Boolean(feed.parentElement.querySelector(':scope > .chat-deck-pictures'))
        || document.getAnimations().some((a) => a.constructor.name === 'Animation' && ['paused', 'running'].includes(a.playState)
            && (a.effect?.target?.parentElement === feed || a.effect?.target?.closest?.('.chat-deck-pictures')));
    const start = performance.now();
    await new Promise((done) => requestAnimationFrame(done));
    while (moving() && performance.now() - start < 4000) await new Promise((done) => requestAnimationFrame(done));
    await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
    rec.stop = true;
    return { before: rec.before, frames: rec.frames, after: rec.tops(), still: !moving() };
}"""
# A real press on a row, as the page meets it before the deck does (window capture): where the row is drawn as the button
# goes down and comes up, how many of the group's motions run then and are held, each click and whether it reached the
# row, and the row's place on every painted frame.
_PRESS_PROBE = """s => {
    const feed = document.querySelector('#chat-messages'), row = () => document.querySelector(s);
    const ours = (a) => a.constructor.name === 'Animation'
        && (a.effect?.target?.parentElement === feed || a.effect?.target?.closest?.('.chat-deck-pictures'));
    const count = (state) => document.getAnimations().filter((a) => ours(a) && a.playState === state).length;
    window.__paused = () => count('paused');
    window.__running = () => count('running');
    const probe = window.__probe = { down: null, up: null, clicks: [], frames: [], stop: false };
    addEventListener('pointerdown', (e) => { probe.down = { top: row().getBoundingClientRect().top, hit: row().contains(e.target),
        trusted: e.isTrusted, moving: count('running'), id: e.pointerId, t: performance.now() }; }, { capture: true, once: true });
    addEventListener('pointerup', () => { probe.up = { top: row().getBoundingClientRect().top, held: count('paused') }; },
        { capture: true, once: true });
    const click = (e) => probe.clicks.push(row().contains(e.target));
    document.addEventListener('click', click);
    probe.off = () => { probe.stop = true; document.removeEventListener('click', click); };
    const loop = () => { if (probe.stop) return; probe.frames.push([performance.now(), row().getBoundingClientRect().top]);
        requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
}"""
_PROBED = """s => { const p = window.__probe; p.off();
    return { down: p.down, up: p.up, clicks: p.clicks, frames: p.frames,
        after: document.querySelector(s).getBoundingClientRect().top, paused: window.__paused() }; }"""
# How a held press ends without its click: the button found up on the pointer's next move, a cancel, the window losing
# the focus, or a click that never reaches the page.
_RELEASE = """([edge, x, y]) => {
    const pointerId = window.__probe.down.id;
    if (edge === 'lost') document.dispatchEvent(new PointerEvent('pointermove', { pointerId, isPrimary: true, buttons: 0,
        clientX: x, clientY: y, bubbles: true }));
    if (edge === 'cancel') document.dispatchEvent(new PointerEvent('pointercancel', { pointerId, isPrimary: true, bubbles: true }));
    if (edge === 'blur') dispatchEvent(new Event('blur'));
    if (edge === 'noclick') addEventListener('click', (e) => e.stopImmediatePropagation(), { capture: true, once: true });
}"""
# Layout reads of the rows lying more than a view's height above the band, while a gesture runs: all of them, and those
# the deck itself makes (the innermost page script frame).
_READ_PROBE = """() => {
    const feed = document.querySelector('#chat-messages'), original = Element.prototype.getBoundingClientRect;
    const view = original.call(feed);
    const far = new Set([...feed.children].filter((el) => { const r = original.call(el); return r.height && r.bottom < view.top - view.height; }));
    const reads = window.__reads = { rows: far.size, far: 0, deck: 0 };
    Element.prototype.getBoundingClientRect = function deckReadProbe() {
        if (far.has(this)) {
            reads.far += 1;
            const frames = String(new Error().stack || '').split('\\n').filter((line) => line.includes('.js') && !line.includes('deckReadProbe'));
            if ((frames[0] || '').includes('chat_relay_deck')) reads.deck += 1;
        }
        return original.call(this);
    };
    reads.restore = () => { Element.prototype.getBoundingClientRect = original; };
}"""


@pytest.mark.parametrize("browser_engine,viewport", [
    ("webkit", (375, 812)),
    ("chromium", (1100, 750)),
], ids=["webkit-touch", "chromium-desktop"])
def test_main_group_keeps_a_jump_and_the_reading_place(direct_server_with_data, browser_engine, viewport, tmp_path):
    """A quote's or a row link's jump lands its row in sight with the keyboard, into an open group or across one, at once
    or after a read, and nothing folds it away; the next plain press folds. Escape for a group the reader left folds it
    where it lies; a row pressed while a group moves stays where it was drawn (docs/DESIGN.md "Replies")."""
    from playwright.sync_api import sync_playwright

    at = _seed_jump_feed(Path(direct_server_with_data["data_dir"]))
    # A Project question waiting beyond the loaded rows, dated just before the recent group (the waiting pill's target).
    question = {"task_id": "question-task", "quiz_id": "waiting", "quiz_state": "open", "project_id": "build",
                "project_name": "Build", "project_chat_id": 12, "question": "Keep this output?",
                "options": ["Yes", "No"], "ts": "2026-10-21T10:44:30Z"}
    census = {"current_questions": [question], "current_questions_complete": True}
    touch = viewport[0] < 600
    evidence = producer_evidence_dir(tmp_path, "main-deck-jumps")
    evidence.mkdir(parents=True, exist_ok=True)
    tag = f"{browser_engine}-{viewport[0]}"
    errors: list = []

    def row(name: str) -> str:
        return f'{MAIN} [data-row-address="{at[name]}"]'

    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        page = browser.new_page(viewport={"width": viewport[0], "height": viewport[1]}, device_scale_factor=2,
                                has_touch=touch, is_mobile=touch)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.route(lambda url: urlsplit(url).path == "/api/state", lambda route: route.fulfill(
            response=(response := route.fetch()), json={**response.json(), **census}))
        page.route("**/api/tasks/question-task", lambda route: route.fulfill(json={
            "task_id": "question-task", "project_id": "build",
            "question_rooms": {"waiting": {"state": "known", "chat_id": 12, "project_id": "build"}},
            "owner_quiz": {"waiting": {**question, "state": "open", "asked_at": question["ts"]}}}))

        def still() -> None:
            assert page.evaluate(_STILL), "the group held still"

        def deck_is(name: str, state: str) -> None:
            page.wait_for_function("([s, state]) => document.querySelector(s)?.dataset.deck === state",
                                   arg=[row(name), state], timeout=10_000)
            still()

        def landed(name: str, label: str) -> dict:
            page.wait_for_function("a => document.activeElement?.dataset?.rowAddress === a", arg=at[name], timeout=20_000)
            still()
            seen = page.evaluate(_IN_SIGHT, row(name))
            assert seen["drawn"] and seen["focused"] and seen["from"] - 1 <= seen["top"] < seen["to"] - 16, (label, seen)
            page.screenshot(path=str(evidence / f"{tag}-{label}.png"))
            page.wait_for_timeout(250)  # past the click's queued fold and any motion it would have started
            still()
            again = page.evaluate(_IN_SIGHT, row(name))
            assert again["focused"] and abs(again["top"] - seen["top"]) <= 1.5, (label, seen, again)
            return again

        def into_view(name: str, offset: int) -> None:
            page.locator(row(name)).evaluate("""(n, offset) => { const f = n.parentElement;
                f.scrollTop += n.getBoundingClientRect().top - f.getBoundingClientRect().top - offset; }""", offset)
            page.evaluate(_FRAMES)

        def open_recent() -> None:
            into_view("recent_front", 160)
            _press(page, f'{row("recent_front")} .chat-relay-act', touch)
            deck_is("recent_front", "open")

        def press_field() -> None:
            _press(page, "#chat-input", touch)
            page.locator("#chat-input").evaluate("n => n.blur()")

        try:
            _open(page, direct_server_with_data["url"])
            page.locator(f'{row("recent_front")}[data-deck="closed"]').wait_for(state="attached", timeout=15_000)
            assert page.locator(row("older")).count() == 0, "the older group lies beyond the first page"

            # 1. A quote into the open group: its row lands in sight with the keyboard, and the group stays open.
            open_recent()
            into_view("into", 260)
            _press(page, f'{row("into")} .chat-quote-main', touch)
            landed("recent", "quote-into-open-group")
            assert page.evaluate(_IN_SIGHT, row("recent_front"))["deck"] == "open"
            # ...until the next plain press, which folds it.
            press_field()
            deck_is("recent_front", "closed")

            # 2. A row link across the open group to the question above it.
            open_recent()
            into_view("link", 260)
            _press(page, f'{row("link")} [data-row-link]', touch, words="question before")
            landed("question", "row-link-across-open-group")
            assert page.evaluate(_IN_SIGHT, row("recent_front"))["deck"] == "open"

            # 3. The reader scrolls back into older messages, the keyboard still on the question (outside the group):
            #    Escape folds the group where it lies, and what the reader reads stays where it is.
            page.evaluate("() => { const f = document.querySelector('#chat-messages'); f.scrollTop -= 1600; }")
            page.evaluate(_FRAMES)
            assert page.evaluate(_IN_SIGHT, row("recent"))["top"] > page.evaluate(_IN_SIGHT, row("recent"))["to"], \
                "the group is out of sight"
            reading = page.evaluate(_READ_ROW)
            page.keyboard.press("Escape")
            deck_is("recent_front", "closed")
            now = page.locator(f'{MAIN} [data-row-address="{reading["address"]}"]').evaluate("n => n.getBoundingClientRect().top")
            assert abs(now - reading["top"]) <= 1.5, ("Escape moved the view", reading, now)

            # 4. A row pressed while the group opens (held at a third of its curve) stays where it was drawn.
            into_view("recent_front", 160)
            _press_and_hold(page, f'{row("recent_front")} .chat-relay-act', touch, 1 / 3)
            page.evaluate("""s => { window.__down = null; addEventListener('pointerdown', (event) => {
                const row = document.querySelector(s), pose = getComputedStyle(row).transform;
                window.__down = {top:row.getBoundingClientRect().top,
                    shift:pose === 'none' ? 0 : new DOMMatrixReadOnly(pose).m42,
                    hit:row.contains(event.target), trusted:event.isTrusted}; }, { capture: true, once: true }); }""",
                          row("into"))
            drawn = page.evaluate(_IN_SIGHT, row("into"))["top"]
            _press(page, row("into"), touch, words="Back to the recent group")
            deck_is("recent_front", "closed")
            down = page.evaluate("() => window.__down")
            after = page.evaluate(_IN_SIGHT, row("into"))
            (evidence / f"{tag}-pressed-row.json").write_text(json.dumps(dict(down=down, drawn=drawn, after=after)),
                                                              encoding="utf-8")
            assert down and down["hit"] and down["trusted"] and abs(down["shift"]) > 1.5, down
            assert abs(down["top"] - drawn) <= 1.5, (down, drawn)
            assert abs(after["top"] - down["top"]) <= 1.5, ("the pressed row stayed where it was drawn", down, after)

            if not touch:
                def watch_moving_press(target):
                    # The deck holds the start pose until its first frame. Observe native motion before aiming.
                    page.evaluate(_PRESS_PROBE, target)
                    page.wait_for_function("() => window.__running() > 0", timeout=4_000)

                # 4b. The same press in real time: the button goes down on the moving row and comes up 100 ms later,
                #     nothing paused by the test (a long opening keeps the row moving through the press). The deck holds
                #     its motion while the button is down: the row stays under the pointer, takes one click, and the fold
                #     that click makes keeps it where it was drawn; nothing is left held.
                page.evaluate("() => document.documentElement.style.setProperty('--motion-open', '1200ms')")
                into_view("recent_front", 160)
                _press(page, f'{row("recent_front")} .chat-relay-act', touch)
                watch_moving_press(row("into"))
                x, y = _point(page, row("into"), "Back to the recent group")
                page.mouse.move(x, y)
                page.mouse.down()
                page.wait_for_timeout(100)
                page.mouse.up()
                deck_is("recent_front", "closed")
                probe = page.evaluate(_PROBED, row("into"))
                (evidence / f"{tag}-real-press.json").write_text(json.dumps(probe), encoding="utf-8")
                down, up = probe["down"], probe["up"]
                assert down and down["hit"] and down["trusted"] and down["moving"] > 0, down
                assert up and up["held"] > 0 and abs(up["top"] - down["top"]) <= 1.5, ("held under the pointer", down, up)
                assert probe["clicks"] == [True], ("one click, on the row", probe["clicks"])
                drift = [top - down["top"] for t, top in probe["frames"] if t >= down["t"]]
                assert drift and max(map(abs, drift)) <= 1.5, ("the pressed row moved after the press", drift)
                assert abs(probe["after"] - down["top"]) <= 1.5 and probe["paused"] == 0, probe

                # 4c. A control in the moving group acts once: its press holds the motion, its click toggles it once, and
                #     the motion goes on.
                into_view("recent_front", 160)
                _press(page, f'{row("recent_front")} .chat-relay-act', touch)
                more = f'{row("recent_front")} .chat-relay-more'
                page.evaluate("""s => { const el = document.querySelector(s); window.__more = { toggles: [], clicks: 0 };
                    new MutationObserver(() => window.__more.toggles.push(el.getAttribute('aria-expanded')))
                        .observe(el, { attributeFilter: ['aria-expanded'] });
                    el.addEventListener('click', () => { window.__more.clicks += 1; }); }""", more)
                watch_moving_press(more)
                _press(page, more, touch)
                still()
                probe = page.evaluate(_PROBED, more)
                down, up = probe["down"], probe["up"]
                assert down and down["hit"] and down["trusted"] and down["moving"] > 0, down
                assert up and up["held"] > 0, up
                acted = page.evaluate("() => ({ ...window.__more, paused: window.__paused() })")
                assert acted == {"toggles": ["true"], "clicks": 1, "paused": 0}, acted
                page.locator(more).click()
                press_field()
                deck_is("recent_front", "closed")

                # 4d. The ways a held press ends without its click, each of which lets the motion go on at once: a drag,
                #     the button found up on the pointer's next move, a cancel, the window losing the focus, and a click
                #     that never reaches the page (a frame after the button came up).
                edges = {}
                for edge in ("drag", "lost", "cancel", "blur", "noclick"):
                    into_view("recent_front", 160)
                    _press(page, f'{row("recent_front")} .chat-relay-act', touch)
                    watch_moving_press(row("into"))
                    x, y = _point(page, row("into"), "Back to the recent group")
                    page.mouse.move(x, y)
                    page.mouse.down()
                    page.wait_for_timeout(60)
                    held = page.evaluate("() => window.__paused()")
                    if edge == "drag":
                        page.mouse.move(x, y + 24, steps=4)
                    else:
                        page.evaluate(_RELEASE, [edge, x, y])
                    released = page.evaluate("() => window.__paused()")
                    page.mouse.up()
                    page.evaluate(_FRAMES)
                    edges[edge] = {"held": held, "released": released, "up": page.evaluate("() => window.__paused()"),
                                   "clicks": page.evaluate(_PROBED, row("into"))["clicks"]}
                    assert held > 0 and edges[edge]["up"] == 0 and (released > 0 if edge == "noclick" else released == 0), \
                        (edge, edges[edge])
                    still()
                    page.evaluate("() => getSelection().removeAllRanges()")
                    if _deck(page, row("recent_front")) == "open":
                        press_field()
                    deck_is("recent_front", "closed")
                (evidence / f"{tag}-press-release-edges.json").write_text(json.dumps(edges), encoding="utf-8")
                page.evaluate("() => document.documentElement.style.removeProperty('--motion-open')")

            # 5. A quote pressed where it is drawn while the group still opens: the gesture ends at once and the jump
            #    lands on rows at rest.
            into_view("recent_front", 160)
            _press_and_hold(page, f'{row("recent_front")} .chat-relay-act', touch, 1 / 3)
            _press(page, f'{row("into")} .chat-quote-main', touch)
            landed("recent", "quote-mid-motion")
            assert page.evaluate(_IN_SIGHT, row("recent_front"))["deck"] == "open"

            # 6. A quote below the open group into the older group, which a read brings first: it lands in sight with the
            #    keyboard and its group open, and nothing folded on the way; the next plain press folds.
            page.locator(row("recent_front")).evaluate("""n => { window.__flips = [];
                new MutationObserver(() => window.__flips.push(n.dataset.deck)).observe(n, { attributeFilter: ['data-deck'] }); }""")
            into_view("far", 260)
            _press(page, f'{row("far")} .chat-quote-main', touch)
            landed("older", "async-quote-into-older-group")
            assert page.evaluate(_IN_SIGHT, row("older"))["deck"] == "open"
            assert "closed" not in page.evaluate("() => window.__flips"), page.evaluate("() => window.__flips")
            press_field()
            deck_is("older_front", "closed")

            # 7. A group opened in sight while another lies open out of sight: the press folds the far one in the opener's
            #    own write, and the opener glides through intermediate poses to its rest (no stop at either end).
            into_view("older_front", 160)
            _press(page, f'{row("older_front")} .chat-relay-act', touch)
            deck_is("older_front", "open")
            into_view("recent_front", 300)
            assert page.evaluate(_IN_SIGHT, row("older_front"))["bottom"] < page.evaluate(_IN_SIGHT, row("older_front"))["from"]
            page.locator(row("recent_front")).evaluate("""n => { window.__flips = [];
                new MutationObserver(() => window.__flips.push(n.dataset.deck)).observe(n, { attributeFilter: ['data-deck'] }); }""")
            tracked = [row("question"), row("recent_front"), row("into")]
            page.evaluate(_READ_PROBE)
            page.evaluate(_RECORD, tracked)
            _press_to_open(page, f'{row("recent_front")} .chat-relay-act', touch)
            opened = page.evaluate(_RECORDED)
            page.evaluate(_CHECK_FLIGHT)
            reads = page.evaluate("() => { const r = window.__reads; r.restore(); return { rows: r.rows, far: r.far, deck: r.deck }; }")
            flips = page.evaluate("() => window.__flips")
            (evidence / f"{tag}-opener-frames.json").write_text(json.dumps(dict(opened, rows=tracked, flips=flips, reads=reads)),
                                                                encoding="utf-8")
            assert opened["still"], "the group held still"
            # What the reader sees is found near the view: the deck reads a bounded few of the rows far above it.
            assert reads["rows"] > 100 and reads["deck"] <= 24, reads
            assert flips and set(flips) == {"open"} and _deck(page, row("recent_front")) == "open", flips
            assert page.evaluate(_IN_SIGHT, row("older_front"))["deck"] == "closed", "the far group folded"
            moved = 0
            for index, label in enumerate(("question", "front", "below")):
                before, after = opened["before"][index], opened["after"][index]
                path = [frame[index] for frame in opened["frames"]]
                assert None not in path and abs(path[-1] - after) <= 1.5, (label, path[-3:], after)
                if abs(after - before) > 8:
                    moved += 1
                    lo, hi = sorted((before, after))
                    assert any(lo + 2 < top < hi - 2 for top in path), ("no intermediate pose", label, before, after, path)
            assert moved, ("the opening moved nothing in sight", opened["before"], opened["after"])

            # 8. A scroll while the group folds (held at a fifth of its curve): the leaving pictures, one for each tucked
            #    card, all ride with the feed and none goes.
            into_view("recent_front", 420)
            _press_and_hold(page, HEAD, touch, 0.2)
            held = page.evaluate("""() => { window.__pictures = [...document.querySelectorAll('.chat-deck-pictures > *')];
                return window.__pictures.map((n) => ({ top: n.getBoundingClientRect().top, address: n.dataset.rowAddress || '' })); }""")
            addresses = [picture["address"] for picture in held]
            assert held and len(set(addresses)) == len(held) and set(addresses) <= {at["recent"], at["recent_mid"]}, held
            rest = page.evaluate(_IN_SIGHT, row("question"))["top"]
            page.evaluate("() => { const f = document.querySelector('#chat-messages'); f.scrollTop += 48; }")
            page.evaluate(_FRAMES)
            shift = page.evaluate(_IN_SIGHT, row("question"))["top"] - rest
            now = page.evaluate("""() => ({ count: document.querySelectorAll('.chat-deck-pictures > *').length,
                pictures: window.__pictures.map((n) => ({ top: n.getBoundingClientRect().top, drawn: n.isConnected })) })""")
            (evidence / f"{tag}-scroll-mid-fold.json").write_text(json.dumps({"row": shift, "held": held, "now": now}),
                                                                 encoding="utf-8")
            assert now["count"] == len(held) and all(picture["drawn"] for picture in now["pictures"]), (held, now)
            assert abs(shift + 48) <= 1.5 and all(abs(p["top"] - h["top"] - shift) <= 1.5 for p, h in zip(now["pictures"], held)), \
                (shift, held, now)
            page.evaluate("() => document.getAnimations().forEach((a) => a.playState === 'paused' && a.play())")
            deck_is("recent_front", "closed")

            # 9. The waiting pill pressed while a group is open: its question lands under the header with the keyboard on
            #    its words, and the fold that press makes keeps it there, though the group's front card is in sight too
            #    (a window tall enough for the landed card, the group's older notes and its front).
            page.set_viewport_size({"width": viewport[0], "height": 1200})
            page.evaluate(_FRAMES)
            into_view("recent_front", 40)
            _press(page, f'{row("recent_front")} .chat-relay-act', touch)
            deck_is("recent_front", "open")
            pill = page.locator('#page-chat .chat-toolbar-row > button.chat-question-nav')
            pill.wait_for(state="visible", timeout=10_000)
            card = f'{MAIN} .chat-quiz-card[data-quiz-id="waiting"]'
            # Where the pill's own click landed the card (its handler lands a Project question's copy synchronously).
            page.evaluate("""([s, f]) => document.addEventListener('click', () => {
                const el = document.querySelector(s); window.__landed = el && el.getBoundingClientRect().top;
                window.__front = document.querySelector(f).getBoundingClientRect().top; }, { once: true })""", [card, row("recent_front")])
            _press(page, '#page-chat .chat-toolbar-row > button.chat-question-nav', touch)
            deck_is("recent_front", "closed")
            landing = {"top": page.evaluate("() => window.__landed"), "front": page.evaluate("() => window.__front")}
            assert landing["top"] is not None, "the pill landed its question in its own click"
            page.wait_for_timeout(250)
            still()
            kept = page.evaluate(_IN_SIGHT, card)
            focused = page.locator(f"{card} .chat-quiz-question").evaluate("n => n === document.activeElement")
            (evidence / f"{tag}-question-pill.json").write_text(json.dumps({"landing": landing, "kept": kept, "focused": focused}),
                                                                encoding="utf-8")
            assert abs(kept["top"] - landing["top"]) <= 1.5 and kept["from"] <= kept["top"] < kept["to"], (landing, kept)
            assert focused, "the question keeps the keyboard"
            assert not errors, errors
        finally:
            try:
                page.screenshot(path=str(evidence / f"{tag}-last.png"))
            except Exception:
                pass
            browser.close()


def test_waiting_pill_folds_both_halves_of_the_group_it_splits(direct_server_with_data, tmp_path):
    from playwright.sync_api import sync_playwright

    _seed_main_quiet_feed(Path(direct_server_with_data["data_dir"]))
    question = {"task_id": "split-question", "quiz_id": "split", "quiz_state": "open", "project_id": "build",
                "project_name": "Build", "project_chat_id": 12, "question": "Keep this output?",
                "options": ["Yes", "No"], "ts": "2026-10-22T10:10:00Z"}
    card = f'{MAIN} .chat-quiz-card[data-quiz-id="split"]'
    pill = '#page-chat .chat-toolbar-row > button.chat-question-nav'
    evidence = producer_evidence_dir(tmp_path, "main-deck-split")
    evidence.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1100, "height": 1000})
        page.route(lambda url: urlsplit(url).path == "/api/state", lambda route: route.fulfill(
            response=(response := route.fetch()), json={**response.json(), "current_questions": [question],
                                                       "current_questions_complete": True}))
        page.route("**/api/tasks/split-question", lambda route: route.fulfill(json={
            "task_id": "split-question", "project_id": "build",
            "question_rooms": {"split": {"state": "known", "chat_id": 12, "project_id": "build"}},
            "owner_quiz": {"split": {**question, "state": "open", "asked_at": question["ts"]}}}))
        try:
            _open(page, direct_server_with_data["url"])
            page.locator(ACT_A).click()
            page.evaluate(_SETTLED)
            assert page.locator(HEAD).count() == 1 and _deck(page, FRONT_A) == "open"
            assert page.locator(card).count() == 0, "the pill must insert an unloaded question"
            page.locator(pill).wait_for(state="visible")
            page.evaluate("""([pill, card]) => {
                const feed = document.querySelector('#chat-messages');
                window.__split = () => {
                    const quiz = document.querySelector(card), focus = quiz?.querySelector('.chat-quiz-question');
                    const row = quiz?.closest('.project-question');
                    const deck = (n) => n && {state: n.dataset.deck, id: n.dataset.taskId || n.dataset.messageKey};
                    return { top: row?.getBoundingClientRect().top, focused: focus === document.activeElement,
                        heads: feed.querySelectorAll('.chat-deck-head').length,
                        left: deck(row?.previousElementSibling), right: deck(row?.nextElementSibling),
                        states: [...feed.querySelectorAll(':scope > [data-deck]')].map(deck) };
                };
                document.querySelector(pill).addEventListener('click', (e) => {
                    window.__land = {...window.__split(), trusted: e.isTrusted};
                    queueMicrotask(() => { window.__reconciled = window.__split(); });
                }, {once: true});
            }""", [pill, card])
            _press(page, pill, touch=False)
            page.evaluate(_SETTLED)
            seen = page.evaluate("() => ({land: window.__land, split: window.__reconciled, after: window.__split()})")
            (evidence / "waiting-split.json").write_text(json.dumps(seen), encoding="utf-8")
            page.screenshot(path=str(evidence / "waiting-split.png"))
            land, split, after = seen["land"], seen["split"], seen["after"]
            assert land["trusted"] and land["focused"] and split["heads"] == 2, seen
            assert split["left"]["state"] == split["right"]["state"] == "open", seen
            assert after["heads"] == 0 and [row["state"] for row in after["states"]] == ["closed"] * 5, seen
            assert after["focused"] and abs(after["top"] - land["top"]) <= 1.5, seen
        finally:
            browser.close()


def test_main_group_pictures_stay_out_of_the_interface_translation(direct_server_with_data):
    """The folding cards' pictures lie outside the transcript, marked authored as they are drawn: an install in another
    language never reports a note's words as interface strings. No model and no network: this page answers the
    translation memory and its misses itself."""
    from playwright.sync_api import sync_playwright

    root = Path(direct_server_with_data["data_dir"])
    _seed_main_quiet_feed(root)
    _seed_second_stack(root)
    url = direct_server_with_data["url"]
    reported: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1100, "height": 750})
        memory = {**page.request.get(f"{url}/api/ui/i18n").json(), "language": "ru", "english": False, "entries": {}}

        def misses(route) -> None:
            reported.extend(str(item.get("key", "")) for item in (route.request.post_data_json or {}).get("items", []))
            route.fulfill(json={"ok": True})

        page.route("**/api/ui/i18n", lambda route: route.fulfill(json=memory))
        page.route("**/api/ui/i18n/missing", misses)
        try:
            _open(page, url)
            front = page.locator(f"{MAIN} .chat-relay-note").last
            page.locator(f'{MAIN} .chat-relay-note[data-deck="closed"]').last.wait_for(state="attached", timeout=15_000)
            page.evaluate("""() => { window.__pictures = [];
                new MutationObserver((records) => { for (const r of records) for (const n of r.addedNodes) {
                    if (n.classList?.contains('chat-deck-pictures')) window.__pictures.push({ authored: n.hasAttribute('data-i18n-authored'),
                        hidden: n.getAttribute('aria-hidden'), words: n.textContent.includes('Second-stack note') });
                } }).observe(document.querySelector('#chat-messages').parentElement, { childList: true }); }""")
            front.evaluate("n => n.scrollIntoView({ block: 'center' })")
            front.locator(".chat-relay-act").click()
            assert page.evaluate(_STILL)
            page.locator(HEAD).click()
            assert page.evaluate(_STILL) and front.get_attribute("data-deck") == "closed"
            pictures = page.evaluate("() => window.__pictures")
            assert pictures and all(p == {"authored": True, "hidden": "true", "words": True} for p in pictures), pictures
            # The control: an interface line outside the transcript is reported, so the misses do reach this page.
            page.evaluate("""() => document.querySelector('#chat-messages').parentElement.append(Object.assign(
                document.createElement('p'), { textContent: 'Pictures probe: an interface line outside the transcript.' }))""")
            page.wait_for_timeout(2500)  # the overlay's frame, then its miss batch (i18n.js MISS_FLUSH_MS)
            assert any("Pictures probe" in key for key in reported), reported[:20]
            assert not [key for key in reported if "Second-stack note" in key or "evidence saved" in key], reported
        finally:
            browser.close()
