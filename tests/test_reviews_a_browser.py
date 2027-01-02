"""Reviews A in WebKit by default: isolated server → ledger → task detail → closed card → keyed update → reader.

The records are written by the ledger's own builder and a pending one is settled by the real late-settlement
path (``settle_from_collected``) while the task's saved document stays as it was: the card reads the settled
revision through the ordinary task detail GET, the hydrator and the keyed renderer. Refresh signals and a duration
update are injected frames. Read opens the existing document reader. No mock HTML runtime and no paid calls: the fixture
serves this checkout with a local fake provider and reaps its server before releasing the copy. A focused run can
select the browser, viewport, answer and evidence directory; its report names the browser that actually ran.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store
from ouroboros import review_ledger as rl
from ouroboros.agent_task_pipeline import _store_task_result
from ouroboros.post_task_synthesis import _compact_review_projection, _record_task_facts
from ouroboros.task_results import load_task_result, write_task_result
from tests._shared import LINE_END_SCALES
from tests.test_review_record_card_projection import CRITICAL, _answer, _gate_record
from tests.ui_chat_viewport_smoke import _CAPTURE_TEST_SOCKET, _emit_ws_frame

pytest_plugins = ("tests.test_ui_smoke_playwright",)
pytestmark = [pytest.mark.ui_browser]
TASK, QUIET = "reviews-a-browser", "reviews-a-quiet"
BROWSER_ENGINE = "webkit"
COMBOS = (("dark", 1100, 750), ("light", 1100, 750), ("dark", 390, 844), ("light", 390, 844))
LIVE = {f"{theme}-{width}": f"reviews-a-live-{theme}-{width}" for theme, width, _height in COMBOS}
BODY = "# Saved reviewer answer\n\n" + "".join(
    f"## Finding {n}\n\nThe change keeps record {n} readable; its neighbour stays visible when one record breaks.\n\n"
    f"- evidence: `review_projection.py` line {100 + n}\n- fix: keep each read local\n\n" for n in range(40)) + "Final limits: TAIL\n"
EVIDENCE: Path | None = None
TOKENS = re.compile(r"PASS|FAIL|QUORUM_FAILED|NOT_PERFORMED|NOT_DISPATCHED|DEGRADED|UNKNOWN|\bterminal\b")
STATES = """root => [...root.querySelectorAll('.review-state')].map(node => node.textContent.trim())"""
SETTLE = """() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"""


def _store(root, repo, task_id, text):
    env, task = SimpleNamespace(drive_root=root, repo_dir=repo), {"id": task_id, "type": "task", "chat_id": 1}
    _store_task_result(env, task, text, {"rounds": 1, "cost": 0}, {"tool_calls": []})
    _record_task_facts(env, task, {"rounds": 1}, {"tool_calls": []}, root / "logs")


def _retain(root, task_id, record, seats):
    for seat in record.rows:
        if seat["seat_id"] in seats:
            seat["source_refs"].append(rl.retain_text_source(
                root, task_id, record_id=record.record_id, seat_id=seat["seat_id"], role="response",
                part=",".join(seat["parts"]), text=BODY))
    return rl.write_record(root, record)


def _start_reviews(root, task_id):
    """Each viewport gets its own open task. The last record is lost and the first still awaits an answer."""
    records = []
    for n in range(7):
        record = _gate_record(task_id, opus_findings=12, opus_pending=n == 0)
        record.brief["goal"] = f"Saved changes {n}"
        records.append(_retain(root, task_id, record, {"sol"} if n == 0 else {"sol", "opus"}))
    rl.record_path(root, records[-1]["record_id"]).unlink()
    projection = _compact_review_projection({}, {"id": task_id}, root)
    write_task_result(root, task_id, "running", chat_id=1, review_projection=projection)
    dialogue_store.append(root, "progress", {**_reference(task_id, "b"), "type": "review_reference", "direction": "out"})


def _window(response, status):
    """Each detail GET carries four readable panels and the missing record's own slot."""
    assert response.status == 200 and response.request.method == "GET"
    detail = response.json()
    assert detail["status"] == status
    projection = detail["review_projection"]
    gap, = projection["gaps"]
    assert gap["review_gap"] == "missing"
    ids = [panel["record_id"] for panel in projection["panels"]] + [gap["record_id"]]
    assert len(ids) == len(set(ids)) == 5, ids
    return set(ids)


def seed(fixture):
    """One finished task per viewport awaiting a late reviewer, plus a quiet task after index rotation."""
    root, repo = fixture["data_dir"], fixture["repo_dir"]
    fixture["stop_server"]()
    pending, revisions = {}, {}
    for key, task_id in LIVE.items():
        record = _gate_record(task_id, opus_pending=True, critic_answers=True)
        record.panel.update(pool=["sol", "opus"], strictness="blocking")
        record.brief["goal"] = "Live change"
        written = _retain(root, task_id, record, {"sol"})
        pending[key], revisions[key] = written["record_id"], written["revision"]
        _store(root, repo, task_id, "Live review check")
    # An archived index segment makes every record-less task's omitted count "unknown" (R1's phantom card).
    (rl.ledger_dir(root) / "index.20261001T000000000000.jsonl").write_text("", encoding="utf-8")
    _store(root, repo, QUIET, "A quiet answer")
    fixture["start_server"]()
    return pending, revisions


def _settle(fixture, record_id):
    """The opus seat's late answer arrives through the real settlement, with the usage of the operation it collects
    (a witnessed send whose reply named the model that answered, beside the target it is priced under); the task's
    saved document is not written again."""
    return rl.settle_from_collected(fixture["data_dir"], record_id, [{
        "slot_id": "opus", "model_id": "anthropic/claude-opus-5", "status": "responded", "parts": ["change"],
        "operation_state": "settled", "usage": {"physical_dispatch_observed": True, "provider": "anthropic",
                                                "resolved_model": "anthropic/claude-opus-5",
                                                "reported_model": "anthropic/claude-opus-5"},
        "answers": {"change": _answer("change", "FAIL", [CRITICAL])}, "raw_text": "The retry loop never ends.",
    }])


def _saved(fixture, task_id):
    """The task's saved document as the store holds it, canonically serialized."""
    return json.dumps(load_task_result(fixture["data_dir"], task_id), sort_keys=True, default=str)


def _detail_panel(page, url, task_id, record_id):
    """The ordinary task detail GET the card reads, and its panel of ``record_id``."""
    detail = page.request.get(f"{url}/api/tasks/{task_id}")
    assert detail.status == 200, detail.status
    return next(panel for panel in detail.json()["review_projection"]["panels"] if panel.get("record_id") == record_id)


def _reference(task_id, revision):
    return {"type": "chat", "role": "system", "system_type": "review_reference", "is_progress": True,
            "task_id": task_id, "chat_id": 1, "surface": "task_acceptance", "state_revision": revision * 64,
            "text": "", "ts": "2026-10-25T19:00:00Z"}


def _focus_probe(page, selector):
    """Focus a control by keyboard and mark the node, so the same node can be recognized after an update."""
    page.locator(selector).focus()
    page.evaluate("""sel => { const node = document.querySelector(sel); node.__reviewsProbe = true; }""", selector)


def _measure(page, selector):
    return page.evaluate("""sel => { const node = document.querySelector(sel); if (!node) return null;
        const s = getComputedStyle(node); return {focusVisible: node.matches(':focus-visible'), fontSize: s.fontSize, fontWeight: s.fontWeight, color: s.color,
        outlineStyle: s.outlineStyle, outlineWidth: s.outlineWidth, outlineColor: s.outlineColor, outlineOffset: s.outlineOffset}; }""",
        selector)


def test_reviews_a_real_webkit_card_reader_and_history(direct_server_with_data, tmp_path, subtests):
    from playwright.sync_api import expect, sync_playwright

    started = time.monotonic()
    pending, pending_revisions = seed(direct_server_with_data)
    prepare_sec = round(time.monotonic() - started, 3)  # the records and the server restart, apart from any painting
    url = direct_server_with_data["url"]
    evidence = EVIDENCE or Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR") or tmp_path / "reviews-a-evidence")
    evidence.mkdir(parents=True, exist_ok=True)
    results = []
    with sync_playwright() as pw:
        browser = getattr(pw, BROWSER_ENGINE).launch(headless=True)
        assert browser.browser_type.name == BROWSER_ENGINE
        try:
            for (theme, width, height), (key, live_task) in zip(COMBOS, LIVE.items()):
                task_id = f"{TASK}-{key}"
                _start_reviews(direct_server_with_data["data_dir"], task_id)
                page = browser.new_page(viewport={"width": width, "height": height}, accept_downloads=True)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.add_init_script(f"({_CAPTURE_TEST_SOCKET})()")
                # Expose the instance driving the actual Main page so the test can await its ordinary history paint.
                def expose_main(route):
                    response = route.fetch()
                    route.fulfill(response=response, body=response.text() + "\nwindow.__reviewsMain = mainChat;")

                page.route("**/static/app.js*", expose_main)  # the core's index names app.js by its version
                pattern = re.compile(r".*/api/tasks/" + task_id + r"(?:\?.*)?$")
                with page.expect_response(pattern) as initial:
                    page.goto(url, wait_until="domcontentloaded")
                first = _window(initial.value, "running")
                page.evaluate("theme => document.documentElement.dataset.theme = theme", theme)
                selector = f'.chat-live-card[data-task-id="{task_id}"]'
                card = page.locator(selector)
                card.wait_for(state="visible", timeout=30000)
                assert card.get_attribute("data-expanded") == "0"
                # R1 phantom: a quiet task with no review stays without a card, a door or the word "terminal".
                assert page.locator(f'.chat-live-card[data-task-id="{QUIET}"]:visible').count() == 0
                assert "terminal" not in page.locator("#chat-messages").inner_text()
                door = card.locator("[data-live-review-summary]")
                door.wait_for(state="visible", timeout=10000)
                assert door.inner_text().strip() == "Reviews 5"
                card.screenshot(path=str(evidence / f"closed-{theme}-{width}.png"))
                door.focus()
                page.keyboard.press("Enter")
                section = card.locator("[data-review-section]")
                section.wait_for(state="visible")
                assert door.get_attribute("aria-expanded") == "true"
                assert card.get_attribute("data-expanded") == "0", "Reviews never needs Details"
                section.filter(has_text=re.compile(r"Saved changes")).wait_for(state="attached")
                door_focus = _measure(page, f'{selector} [data-live-review-summary]')
                gap = section.locator('[data-review-group]', has_text="Review record unavailable")
                assert "could not be read" in gap.inner_text()
                assert not [word for word in section.evaluate(STATES) if TOKENS.search(word)], section.evaluate(STATES)
                group = section.locator("[data-review-group]", has_text="Saved changes 5")
                group.locator("[data-review-group-toggle]").click()
                seats = group.locator("[data-review-opinion]")
                assert seats.count() == 3
                assert "rejected it" in seats.nth(1).inner_text()
                assert "12 findings" in seats.nth(1).inner_text()
                assert "adviser, not counted" in seats.nth(2).inner_text()
                assert group.locator("[data-review-facts]").count() == 1
                assert not [word for word in group.evaluate(STATES) if TOKENS.search(word)]
                card.locator("[data-live-title]").scroll_into_view_if_needed()
                page.wait_for_timeout(250)
                page.screenshot(path=str(evidence / f"open-{theme}-{width}.png"))
                card.screenshot(path=str(evidence / f"card-{theme}-{width}.png"))
                assert card.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
                type_scale = {name: _measure(page, f'{selector} {sel}') for name, sel in (
                    ("subject", ".review-check-subject"), ("state", ".review-check-head .review-state"),
                    ("seat", ".review-seat-name"), ("line", ".review-line"), ("read", ".review-read"))}

                # Reader: the exact retained source, Download byte-identical, Escape returns focus to Read.
                read = group.locator("[data-review-read-url]").first
                source = read.get_attribute("data-review-read-url")
                response = page.request.get(url + source)
                assert response.status == 200 and response.body() == BODY.encode("utf-8")
                # Read goes on to the reader: its chevron points to the line's end, mirrored right to left.
                assert read.locator(".review-chevron-right").evaluate(LINE_END_SCALES) == ["none", "-1 1"]
                read.focus()
                read_focus = _measure(page, f'{selector} [data-review-read-url]')
                page.keyboard.press("Enter")
                reader = page.locator("dialog[open]:has(.document-reader-panel)")
                reader.wait_for(state="visible")
                last = BODY.strip().splitlines()[-1].strip()
                page.wait_for_function("last => document.querySelector('dialog[open] .document-reader-body')?.textContent.includes(last)", arg=last)
                page.screenshot(path=str(evidence / f"reader-{theme}-{width}.png"))
                meta = card.locator(".chat-live-meta")
                assert "1m 15s" not in meta.text_content()
                _emit_ws_frame(page, {"type": "log", "chat_id": 1, "data": {
                    "type": "task_metrics_event", "task_id": task_id, "duration_sec": 75}})
                expect(meta).to_contain_text("1m 15s")
                assert last in reader.locator(".document-reader-body").inner_text(), "an update never switches the selected source"
                with page.expect_download() as download:
                    reader.locator('[data-reader-action="download"]').click()
                saved = evidence / f"saved-{theme}-{width}.txt"
                download.value.save_as(saved)
                assert saved.read_bytes() == BODY.encode("utf-8")
                page.keyboard.press("Escape")
                reader.wait_for(state="hidden")
                assert read.evaluate("el => el === document.activeElement")

                # Record facts: opened by the owner, scrolled inside, focused; a keyed update keeps all three.
                facts = group.locator("[data-review-facts]")
                facts.locator("summary").click()
                body = facts.locator(".review-facts-body")
                body.evaluate("el => { el.scrollTop = 60; }")
                scrolled = body.evaluate("el => el.scrollTop")
                assert scrolled > 0, "Record facts scroll inside their own box"
                facts.locator("summary").focus()
                page.evaluate("() => { document.activeElement.__reviewsProbe = true; }")
                # A new review of the same task lands while the owner reads: the keyed update adds its row only.
                arrived = _gate_record(task_id, opus_findings=2)
                arrived.brief["goal"] = f"Arrived while reading {key}"
                _retain(direct_server_with_data["data_dir"], task_id, arrived, {"sol"})
                _store(direct_server_with_data["data_dir"], direct_server_with_data["repo_dir"], task_id, "Reviews A check")
                with page.expect_response(pattern) as finished:
                    _emit_ws_frame(page, _reference(task_id, "a"))
                second = _window(finished.value, "completed")
                assert second - first == {arrived.record_id}
                page.wait_for_function("task => document.querySelector(`.chat-live-card[data-task-id=\"${task}\"] [data-live-review-summary]`)?.textContent === 'Reviews 6'",
                                       arg=task_id, timeout=15000)
                groups = section.locator("[data-review-group]").evaluate_all("nodes => nodes.map(n => n.dataset.reviewGroup)")
                assert len(groups) == 6 and {g.split(":")[-1] for g in groups} == first | second, groups
                assert arrived.brief["goal"] in section.inner_text()
                assert facts.get_attribute("open") is not None
                at_update, focus_at_update = body.evaluate("el => el.scrollTop"), page.evaluate(
                    "() => document.activeElement?.__reviewsProbe === true")
                with subtests.test(stage="saved facts: same scroll after new review", viewport=key):
                    assert at_update == scrolled
                with subtests.test(stage="saved facts: original summary still focused", viewport=key):
                    assert focus_at_update
                facts_text = body.inner_text()
                assert "Verdict" in facts_text and "FAIL" in facts_text, "the record's own tokens stay in Record facts"

                # History: earlier records outside the compact window are read on request.
                section.locator("[data-review-history]").click()
                section.filter(has_text=re.compile(r"Saved changes 0")).wait_for(state="attached")
                # The page that click read names no task status. Its oldest record, first shown here, still owes one
                # counted answer, and the task is finished: it reads like its newer neighbours' task, never "awaiting".
                older = section.locator("[data-review-group]", has_text="Saved changes 0")
                older.locator("[data-review-group-toggle]").click()
                older_head = older.locator(".review-check-head .review-state")
                assert older_head.inner_text().strip() == "no verdict · 1 of 2 answered"
                assert "awaiting answers" not in older.inner_text()

                # Real late settlement on this viewport's live task: pending → FAIL in place, focus kept. The ledger
                # settles while the task's saved document stays byte for byte: the ordinary task GET reads the settled
                # revision (#4169). One answer's model is witnessed by its execution receipt (opus, late); sol answered
                # with only its request's label and the adviser likewise, so two answers stay unknown.
                live = page.locator(f'.chat-live-card[data-task-id="{live_task}"]')
                live.scroll_into_view_if_needed()
                live.locator("[data-live-review-summary]").click()
                live_group = live.locator("[data-review-group]", has_text="Live change")
                live_group.locator("[data-review-group-toggle]").click()
                head = live_group.locator(".review-check-head .review-state")
                assert head.inner_text().strip() == "no verdict · 1 of 2 answered"
                waiting = live_group.locator('[data-review-opinion$=":opus"] .review-state')
                assert waiting.inner_text().strip() == "awaiting"
                live_facts = live_group.locator("[data-review-facts]")
                live_facts.locator("summary").click()
                page.wait_for_timeout(250)  # the chevron's turn ends before the frame
                saved_before, get_before = _saved(direct_server_with_data, live_task), _detail_panel(page, url, live_task, pending[key])
                answer_line = live_facts.locator('dt:text-is("Panel answers") + dd')
                facts_before, words_before = live_facts.inner_text(), answer_line.inner_text()
                answer_line.evaluate("n => n.scrollIntoView({block: 'center', inline: 'nearest'})")
                page.evaluate(SETTLE)
                (evidence / f"pending-{theme}-{width}.txt").write_text(live_group.inner_text() + "\n", encoding="utf-8")
                page.screenshot(path=str(evidence / f"pending-{theme}-{width}.png"))
                _focus_probe(page, f'.chat-live-card[data-task-id="{live_task}"] [data-review-opinion$=":sol"] [data-review-read-url]')
                started = time.monotonic()
                settled = _settle(direct_server_with_data, pending[key])
                settle_sec = round(time.monotonic() - started, 3)
                assert settled["state"] == "settled" and settled["revision"] > get_before["revision"]
                _emit_ws_frame(page, _reference(live_task, "c"))  # injected: only the refresh signal
                started = time.monotonic()
                head.filter(has_text=re.compile(r"^\s*rejected\s*$")).wait_for(state="attached", timeout=15000)
                update_sec = round(time.monotonic() - started, 3)
                assert waiting.inner_text().strip() == "rejected it"
                assert live_group.locator(".review-state", has_text="awaiting").count() == 0
                assert "awaiting" not in live_group.inner_text()
                assert page.evaluate("() => document.activeElement?.__reviewsProbe === true && document.activeElement.isConnected")
                assert live_group.locator("[data-review-group-toggle]").get_attribute("aria-expanded") == "true"
                assert live.get_attribute("data-expanded") == "0" and live_facts.get_attribute("open") is not None
                get_after = _detail_panel(page, url, live_task, pending[key])
                assert _saved(direct_server_with_data, live_task) == saved_before, "the saved task is never rewritten"
                assert (get_before["revision"], get_after["revision"]) == (pending_revisions[key], settled["revision"])
                assert (get_before["aggregate_signal"], get_after["aggregate_signal"]) == ("NOT_PERFORMED", "FAIL")
                assert get_before["panel_answers"] == {"counted_answers": 1, "adviser_answers": 1,
                                                       "known_answer_models": 0, "unknown_answer_models": 2}
                assert get_after["panel_answers"] == {"counted_answers": 2, "adviser_answers": 1,
                                                      "known_answer_models": 1, "unknown_answer_models": 2}
                words_after = answer_line.inner_text()
                assert "1 counted answer, 1 adviser answer (not counted)" in words_before
                assert "model not observed for 2 answers" in words_before and "known model" not in words_before
                assert "2 counted answers, 1 adviser answer (not counted)" in words_after
                assert "1 known model among answers" in words_after and "model not observed for 2 answers" in words_after
                assert all(x not in facts_before + live_facts.inner_text() for x in ("0 distinct models", "repeated runs"))
                with page.expect_response(lambda response: "/api/chat/history" in response.url) as replay:
                    painted = page.evaluate("() => window.__reviewsMain.refreshHistory({revision: Number.MAX_SAFE_INTEGER, why: {whole: true}})")
                assert painted["painted"] and replay.value.ok
                saved_panels = [panel for msg in replay.value.json()["messages"] if msg.get("task_id") == live_task
                                for panel in (msg.get("review_projection") or {}).get("panels", [])
                                if panel.get("record_id") == pending[key]]
                assert saved_panels and all(panel["revision"] == pending_revisions[key] for panel in saved_panels)
                assert head.inner_text().strip() == "rejected" and waiting.inner_text().strip() == "rejected it"
                assert answer_line.inner_text() == words_after
                assert _saved(direct_server_with_data, live_task) == saved_before
                answer_line.evaluate("n => n.scrollIntoView({block: 'center', inline: 'nearest'})")
                page.evaluate(SETTLE)
                (evidence / f"settled-{theme}-{width}.txt").write_text(live_group.inner_text() + "\n", encoding="utf-8")
                page.screenshot(path=str(evidence / f"settled-{theme}-{width}.png"))
                late = {"record_id": pending[key], "revisions": [get_before["revision"], get_after["revision"]],
                        "saved_task_sha256": hashlib.sha256(saved_before.encode("utf-8")).hexdigest(),
                        "refresh_signal": "injected review_reference frame; settlement and task GET are real",
                        "history_replay_revision": saved_panels[0]["revision"], "history_painted": painted["painted"],
                        "settle_sec": settle_sec, "card_update_sec": update_sec,
                        "frames": [f"pending-{theme}-{width}.png", f"settled-{theme}-{width}.png"],
                        "dom": [f"pending-{theme}-{width}.txt", f"settled-{theme}-{width}.txt"]}

                # A failed refresh stays visible on the closed Reviews door, and Retry reads the real task again.
                door.click()
                assert section.get_attribute("data-expanded") == "0"
                page.route(pattern, lambda route: route.fulfill(status=503, content_type="application/json",
                                                                body='{"error":"controlled read refusal"}'))
                _emit_ws_frame(page, _reference(task_id, "d"))
                retry = section.locator("[data-review-hydrate-retry]")
                retry.wait_for(state="visible", timeout=15000)
                assert "shown data may be incomplete" in section.inner_text()
                card.screenshot(path=str(evidence / f"hydration-{theme}-{width}.png"))
                page.unroute(pattern)
                retry.click()
                retry.wait_for(state="detached")
                assert card.get_attribute("data-expanded") == "0"
                assert not errors, errors
                results.append({"engine": browser.browser_type.name, "browser_version": browser.version,
                                "theme": theme, "width": width, "height": height, "door": door_focus, "read_focus": read_focus,
                                "type": type_scale, "source_sha256": hashlib.sha256(response.body()).hexdigest(),
                                "download_sha256": hashlib.sha256(saved.read_bytes()).hexdigest(), "late_settlement": late,
                                "server_prepare_sec": prepare_sec,
                                "page_errors": errors})
                page.close()
        finally:
            browser.close()
    (evidence / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
