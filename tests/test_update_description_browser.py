"""Real Dashboard › Updates and the legacy Apply confirmation with the update description.

The page is the shipped SPA modules (dashboard.js, updates.js, update_status.js, confirm_dialog.js,
chat_markdown.js) served from ``web/``; only the API replies are synthetic, derived from the real
``1b5608..fcd6`` and ``#2367`` ranges (``tests/fixtures/update_description_ranges.json``: receipts
parsed by the production collector, post-merge runs from a retained live read). No runtime, task or
model starts. Screens land in the test-evidence directory for inspection.

Covered: an update on offer with nothing written offers one action, Describe this update; it posts one
request naming that range, with no check, and the request's task shows as writing, with the owner's fixed request time and a
door that opens that task's card in Main (kept through a passive refresh and the check that writes nothing
while it writes, gone once it saved; where it lands is the writing note's own test, through the real gateway
and router, with a status frame before the answer and an answer that never arrives); Apply opened meanwhile
pins only its own prose, so the worker's ``update_progress_changed`` and the task's ``task_done`` behind it
still read the status and Cancel shows the large structured description rendered as Markdown; Check again
(beside Update) over a current text keeps the read text's DOM; the Apply confirmation renders a large and a small
description in a bounded region that scrolls to the text's last paragraph, keeps the consequences in its body
at the prose's size and ink (ordinary dialogs keep theirs) and every per-commit receipt inside collapsed
Details, and cancels by Escape and by Cancel without applying; Rewrite waits in Details. The third test loads
the whole SPA (app.js and its sidebar): the panel's Read all follows a description saved while the Dashboard
is away and a window that narrows (#2934), and a link the keyboard holds that a column reflow folds away hands
its focus to Read all.
"""
import copy
import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qsl, urlparse

import pytest

from ouroboros.test_evidence import diagnostic_directory
from tests._shell_navigation import close_place, open_nav, rest
from tests.test_subscription_setup_browser import subscription_ui as subscription_ui  # pytest fixture: the real SPA
from tests.test_subscription_setup_browser import PREVIEW_SCOPE, held_route
from tests.test_update_letter_browser import WEB
from tests.test_update_description import BASE, NEWER, TARGET, _checked, _key, _offer
from tests.test_update_description import _no_git_for_versions as _no_git_for_versions  # autouse pytest fixture
from tests.test_update_description import door as door  # pytest fixture; the alias re-exports it (no F811)
from tests.ui_console_errors import PageErrors

pytestmark = [pytest.mark.ui_browser]
FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "update_description_ranges.json").read_text(encoding="utf-8"))
BOOT = """<script type="module">
import {initDashboard} from '/static/modules/dashboard.js';
import {initUpdates} from '/static/modules/updates.js';
document.querySelectorAll('[data-nav-page]').forEach(node=>node.classList.toggle('active',node.dataset.navPage==='dashboard'));
const state={activePage:'dashboard',dashboardActiveSubtab:'updates'};
const dashboard=initDashboard({state}); dashboard.page.classList.add('active');
const handlers=new Map();
window.__wsHandlers=handlers;
const ws={on(type,fn){handlers.set(type,fn);return()=>handlers.delete(type);},isConnected:()=>true};
initUpdates({mount:document.getElementById('dashboard-panel-updates'),state,ws});
dashboard.activateTab('updates');
</script>"""
TASK = "d3adb33f"
# The version row's one-time notice of a new build (update_announcement.js), in whatever words the overlay gives it: no
# other notice of these checks carries an action.
ARRIVAL = ".toast:has(> .toast-action)"
INK = "el => [getComputedStyle(el).fontSize, getComputedStyle(el).color]"
# The letter's head as drawn: the label's and the date's own text widths (their line boxes, whatever width flex gives
# their elements), the visible actions' widths, the gaps between them, the head's room, and the rectangles of the
# label, the date and the first action. Nothing on the page is restyled to read it.
HEAD_FIT = """() => {
    const head = document.querySelector('.updates-letter-head');
    const heading = head.querySelector('.updates-letter-heading');
    const actions = head.querySelector('.updates-letter-actions');
    const label = head.querySelector('#updates-letter-label'), date = head.querySelector('#updates-letter-meta');
    const buttons = [...actions.children].filter(el => !el.hidden);
    const text = el => { const range = document.createRange(); range.selectNodeContents(el);
        return [...range.getClientRects()].reduce((sum, r) => sum + r.width, 0); };
    const gap = el => parseFloat(getComputedStyle(el).columnGap) || 0;
    const rect = el => {
        const r = el.getBoundingClientRect();
        return {left: r.left, right: r.right, top: r.top, bottom: r.bottom};
    };
    const pair = text(label) + gap(heading) + text(date);
    const controls = buttons.reduce((sum, el) => sum + el.getBoundingClientRect().width, 0)
        + gap(actions) * Math.max(0, buttons.length - 1);
    return {room: head.clientWidth, pair, need: pair + gap(head) + controls,
            label: rect(label), date: rect(date), action: rect(buttons[0])};
}"""
# The host's own line for the large range: two of its merges carry a receipt that observed no bound review. Its
# summary in Details goes on to say this install's own rows were not read for it (unknown, never none).
OVER_LINE = "Went in over a review FAIL or no verdict: 2 merges."
NOT_READ = "Made on this computer: Not read for this range: whether its commits landed over a review FAIL or no verdict is unknown."
OVER_SUMMARY = f"{OVER_LINE} {NOT_READ}"
CHECK_FAILED = "fetch_failed:git fetch exceeded 300s"
PIN = {"action": "keep", "direction": "forward", "serving": {"version": "4.8.0"}, "target": {"version": "4.8.0"}}
EFFECTS = {"engine": PIN, "replacement_engine": PIN, "active_work": {"status": "known", "model": 0, "non_model": 1},
           "runtime": {"installed": {"python": "3.10.19", "sqlite": "3.50.4"},
                       "bundle": {"python": "3.10.19", "sqlite": "3.50.4"}}}


def _letter(case, state):
    """The ``letter`` the backend projects for one case and stage (shapes of update_letter.project_letter)."""
    key = case["key"]
    base = {"state": "none", "relation": "", "text": "", "author_version": "", "target_version": "", "written_at": "",
            "error_kind": "", "error_text": "", "key": {}, "has_last_good": False, "description_current": False,
            "failed_at": "", "latest_failed_key": None, "qualification": case["qualification"], "revision": 0,
            "author": {}, "checked_key": key, "material": {"key": key, "text_bytes": 152000, "commits": case["commits"]},
            "request": None}
    request = {"task_id": TASK, "mode": "write", "key": key, "requested_at": "2026-10-28T11:20:00Z"}
    if state == "writing":
        return {**base, "request": {**request, "status": "running", "saved": False}}
    if state == "ready":
        return {**base, "state": "ready", "relation": "pending", "text": case["text"], "key": key,
                "description_current": True, "revision": 1, "author_version": "7.8.1", "target_version": case["version"],
                "written_at": "2026-10-28T11:31:00Z",
                "author": {"task_id": TASK, "model": "anthropic/claude-opus-5.5", "requested": True},
                "request": {**request, "status": "completed", "saved": True}}
    return base


def _status(case, letter):
    key = case["key"]
    return {"managed": True, "check_ok": None, "available": True, "safe_to_apply": True,
            "current_version": "7.8.1", "latest_version": case["version"], "current_sha": key["base_sha"],
            "current_short_sha": key["base_sha"][:8], "running_sha": key["base_sha"], "latest_sha": key["target_sha"],
            "latest_short_sha": key["target_sha"][:8], "checked_target_sha": key["target_sha"],
            "update_channel": "development", "target_ref": "managed/ouroboros", "behind": case["commits"], "ahead": 0,
            "local_changes": "absent", "warnings": [], "update_tx": {"active": False}, "update_progress": {},
            "checked_at": "2026-10-28T08:10:03Z", "letter": letter}


def _preflight(case):
    key = case["key"]
    plan = {"available": True, "kind": "clean", "auto_mergeable": True, "base_sha": key["base_sha"],
            "target_sha": key["target_sha"], "local_dirty_count": 0, "update_channel": "development",
            "target_ref": "managed/ouroboros", "recommended_strategy": "auto_merge"}
    return {"merge_plan": plan, "effects": {**EFFECTS, "target_sha": key["target_sha"]},
            "letter": _letter(case, "ready"), "qualification": case["qualification"]}


def _shot_attempt_rows(page, shot, rows):
    # IntersectionObserver accounts for nested scroll clips. Check the text rectangles too: a visible
    # <dd> with its URL clipped at the right edge is not a screenshot of the URL.
    visible = '''rows => Promise.all(rows.flatMap(row => ['dt', 'dd'].map(tag => new Promise(resolve => {
        const el = row.querySelector(tag);
        const observer = new IntersectionObserver(([e]) => {
            observer.disconnect();
            const clip = e.intersectionRect, range = document.createRange();
            range.selectNodeContents(el);
            const text = [...range.getClientRects()].filter(r => r.width && r.height);
            resolve(e.isIntersecting && text.length > 0 && text.every(r => r.left >= clip.left - 1 &&
                r.right <= clip.right + 1 && r.top >= clip.top - 1 && r.bottom <= clip.bottom + 1));
        });
        observer.observe(el);
    })))).then(results => results.every(Boolean))'''
    rows[0].evaluate("el => el.scrollIntoView({block: 'start', behavior: 'instant'})")
    if page.evaluate(visible, [row.element_handle() for row in rows]):
        shot(page, '06-attempt-rows')
    else:
        for attempt, row in zip((2, 1, 'unknown'), rows):
            row.evaluate("el => el.scrollIntoView({block: 'center', behavior: 'instant'})")
            assert page.evaluate(visible, [row.element_handle()]), f'attempt row {attempt}: label or URL clipped'
            shot(page, f'06-attempt-rows-{attempt}')


@pytest.mark.parametrize(("engine", "width", "height"), [("webkit", 1044, 653), ("chromium", 1044, 653),
                                                          ("webkit", 390, 844)])
def test_describe_this_update_then_apply_read_the_description_as_prose(engine, width, height, tmp_path):
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("Set OUROBOROS_RUN_UI_SMOKE=1")
    playwright = pytest.importorskip("playwright.sync_api")
    output = diagnostic_directory(tmp_path, "update-description", publish=True)
    large, small = FIXTURE["large"], FIXTURE["small"]
    current = {"status": _status(large, _letter(large, "none")), "preflight": _preflight(large)}
    calls = []

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == "/fixture":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                html = (WEB / "index.html").read_text(encoding="utf-8").replace(
                    '<script type="module" src="/static/app.js"></script>', BOOT)
                self.wfile.write(html.encode("utf-8"))
            else:
                self.path = self.path.removeprefix("/static")
                super().do_GET()

    def respond(route):
        path = urlparse(route.request.url).path
        calls.append((path, route.request.method, route.request.post_data))
        if path == "/api/update/description":
            asked = json.loads(route.request.post_data or "{}")
            letter = current["status"]["letter"]
            case = large if letter["key"] in ({}, large["key"]) else small
            current["status"] = _status(case, _letter(case, "writing"))
            body = {"status": "queued", "task_id": TASK, "key": case["key"]}
            if asked.get("mode") == "offer":  # the passive status, as the server reads it with no check
                body.update(checked_key=case["key"], update=current["status"])
        elif path == "/api/update/check" and current.get("check_fails"):
            body = {**current["status"], "check_ok": False, "warnings": [CHECK_FAILED]}
        elif path in ("/api/update/status", "/api/update/check"):
            body = {**current["status"], "check_ok": path == "/api/update/check" or None}
        elif path == "/api/update/preflight":
            body = current["preflight"]
        elif path == "/api/update/apply":
            body = {"status": "ok", "restarting": True}
        else:
            body = {"commits": [], "tags": []}
        route.fulfill(content_type="application/json", body=json.dumps(body))

    def shot(page, name):
        path = output / f"{name}-{engine}-{width}.png"
        page.screenshot(path=str(path), full_page=False)
        print(f"UPDATE_DESCRIPTION_SCREENSHOT={path}")

    def posted(path):
        return [json.loads(body) if body else None for p, method, body in calls if p == path and method == "POST"]

    def status_reads():
        return sum(1 for p, _method, _body in calls if p == "/api/update/status")

    def wait_until(condition, what):
        for _ in range(50):
            if condition():
                return
            page.wait_for_timeout(100)
        raise AssertionError(f"the panel never read the status again after {what}")

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(WEB)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with playwright.sync_playwright() as pw:
            if engine == "webkit" and not Path(pw.webkit.executable_path).is_file():
                pytest.skip(f"{engine} is not installed in the test interpreter")
            browser = getattr(pw, engine).launch(headless=True)
            try:
                # The request's time is shown on the owner's clock; UTC makes the expected words exact.
                page = browser.new_page(viewport={"width": width, "height": height}, has_touch=width < 980,
                                        timezone_id="UTC")
                errors = PageErrors(page, engine)
                page.route("**/api/**", respond)
                page.goto(f"http://127.0.0.1:{server.server_port}/fixture")

                # 1. An update on offer with nothing written: the section stays, with its one action.
                page.wait_for_selector("#updates-letter:not([hidden])")
                assert page.locator("#updates-letter-note").inner_text() == "No description of this update yet."
                action = page.locator("#updates-letter-action")
                assert action.is_visible() and action.inner_text() == "Describe this update" and action.is_enabled()
                assert page.locator(".updates-letter-actions button:visible").count() == 1
                assert page.locator("#btn-update-primary").inner_text() == "Update to 7.8.1"
                check = page.locator("#btn-update-check")  # the check that writes nothing stands beside Update
                assert check.is_visible() and check.inner_text() == "Check again" and check.is_enabled()
                # The description or its state reads first: the range's review history is not above it (owner's
                # choice, 9 Dec 2026). With Details closed the line is not visible at all.
                over = page.locator("#updates-letter-over")
                assert not over.is_visible()
                assert page.locator("#updates-letter-note-line").bounding_box()["y"] < page.locator(
                    "#updates-letter-details").bounding_box()["y"], "the state stands above Details"
                page.locator("#updates-letter-details summary").click()
                assert over.is_visible() and over.inner_text() == OVER_SUMMARY, "one summary, counting once"
                assert over.get_attribute("data-tone") == "warn" and "ui-status" in over.get_attribute("class").split()
                named = page.locator("#updates-letter-over-names")  # Details name what the line counts, once each
                assert named.is_visible() and named.locator("dt").count() == 2
                assert named.inner_text().count("Merged with no review verdict recorded.") == 2
                assert "Went in over" not in named.inner_text(), "the items name, the summary counts"
                over.scroll_into_view_if_needed()
                shot(page, "01b-review-history")
                page.evaluate("document.documentElement.dataset.theme='light'")
                shot(page, "01b-review-history-light")
                page.evaluate("delete document.documentElement.dataset.theme")
                page.locator("#updates-letter-details summary").click()
                assert not over.is_visible() and not named.is_visible(), "closed again: none of it shows"
                shot(page, "01-empty")

                # 2. Describe this update is one request naming the range shown, with no check; the request's own task
                #    shows as writing and the section asks nothing more.
                action.click()
                page.wait_for_selector("#updates-letter-task button")
                assert action.is_hidden()
                [first_request] = posted("/api/update/description")
                assert first_request == {"mode": "offer", "update_channel": "development", "target_ref": "managed/ouroboros",
                                         "base_sha": large["key"]["base_sha"], "target_sha": large["key"]["target_sha"]}
                assert posted("/api/update/check") == [], "the update shown is described as its last check found it"
                # The panel's one time formatter, as this engine writes it ("28 Oct, 11:20" / "28 Oct at 11:20").
                asked = page.evaluate("import('/static/modules/update_status.js')"
                                      ".then(m => m.attemptTime('2026-10-28T11:20:00Z'))")
                assert "28 Oct" in asked and "11:20" in asked, asked
                assert page.locator("#updates-letter-note").inner_text() == (
                    f"Ouroboros is writing the description you asked for on {asked} (task {TASK}).")
                door = page.locator("#updates-letter-task button")
                assert door.inner_text() == "Open in Main ↗" and door.is_visible()
                line = page.locator("#updates-letter-note-line")
                assert line.evaluate("el => el.scrollWidth <= el.clientWidth"), "the line wraps, never widens"
                assert page.evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth")
                shot(page, "02-writing")
                line.screenshot(path=str(output / f"02-writing-note-{engine}-{width}.png"))
                # The keyboard reaches it on its way down from the headline's actions (WebKit's plain Tab skips buttons as
                # macOS does, Option+Tab reaches every control). A passive refresh while it still writes keeps the very
                # door node, and with it focus.
                check.focus()
                for _ in range(8):
                    page.keyboard.press("Alt+Tab" if engine == "webkit" else "Tab")
                    if door.evaluate("el => el === document.activeElement"):
                        break
                assert door.evaluate("el => el === document.activeElement && el.matches(':focus-visible')")
                line.screenshot(path=str(output / f"02-writing-note-focus-{engine}-{width}.png"))
                page.evaluate("document.documentElement.dataset.theme='light'")
                line.screenshot(path=str(output / f"02-writing-note-light-{engine}-{width}.png"))
                page.evaluate("delete document.documentElement.dataset.theme")
                page.evaluate("window.savedDoor=document.querySelector('#updates-letter-task button')")
                before = status_reads()
                page.evaluate("window.__wsHandlers.get('update_progress_changed')()")
                wait_until(lambda: status_reads() > before, "a passive refresh")
                page.wait_for_timeout(200)
                assert page.evaluate("window.savedDoor===document.querySelector('#updates-letter-task button')"
                                     " && document.activeElement===window.savedDoor")
                # The check that writes nothing while it writes: one fetching check, no second request, and the
                # writer's note and door stay through it.
                check.click()
                wait_until(lambda: len(posted("/api/update/check")) == 1, "the check while it writes")
                page.wait_for_function("document.querySelector('#btn-update-check').textContent === 'Check again'")
                assert len(posted("/api/update/description")) == 1
                assert page.evaluate("window.savedDoor===document.querySelector('#updates-letter-task button')")
                # The press is the one navigation to that task's card in Main (its landing: the test below).
                page.evaluate("window.addEventListener('ouro:open-task', e => { window.openedTask = { task_id: e.detail.task_id, chat_id: e.detail.chat_id }; })")
                door.click()
                assert page.evaluate("window.openedTask") == {"task_id": TASK, "chat_id": 1}

                # 3. Apply opened while it writes: the plan has no text yet and the confirmation says so. The
                #    worker's save (update_progress_changed) and its task's end (task_done) arrive while it is
                #    open; the plan pins only the dialog's prose, so Cancel shows the description now saved.
                current["preflight"] = {**_preflight(large), "letter": _letter(large, "none")}
                page.locator("#btn-update-primary").click()
                dialog = page.locator('[role="dialog"]:not(#place-window):visible')
                dialog.wait_for()
                assert f"This update ({large['key']['base_sha'][:8]} → {large['key']['target_sha'][:8]}) has no description yet." in dialog.inner_text()
                assert dialog.locator("[data-confirm-content] .updates-letter-over").count() == 0, (
                    "the confirmation keeps no review line above the description")
                current["status"] = _status(large, _letter(large, "ready"))
                for frame in ("window.__wsHandlers.get('update_progress_changed')()",
                              f"window.__wsHandlers.get('log')({{data: {{type: 'task_done', task_id: '{TASK}'}}}})"):
                    before = status_reads()
                    page.evaluate(frame)
                    wait_until(lambda: status_reads() > before, frame)
                page.wait_for_function("document.querySelector('#updates-letter-body').textContent.includes('Что будет заметно сразу')")
                assert f"This update ({large['key']['base_sha'][:8]} → {large['key']['target_sha'][:8]}) has no description yet." in dialog.inner_text()
                dialog.get_by_role("button", name="Cancel", exact=True).click()
                dialog.wait_for(state="detached")
                preflight = _preflight(large)
                preflight["qualification"] = copy.deepcopy(preflight["qualification"])
                attempts = preflight["qualification"]["github"]["runs"]
                rerun_url = "https://github.com/example/fixture/actions/runs/42"
                rerun_sha = large["key"]["target_sha"]
                attempts.extend({"sha": rerun_sha, "status": "completed", "conclusion": conclusion,
                                 "run_id": 42, "attempt": attempt, "url": rerun_url}
                                for attempt, conclusion in ((2, "success"), (1, "failure")))
                # A dispatch of the same commit, saved while it ran and kept by a read that could not say how it ended.
                kept_url = "https://github.com/example/fixture/actions/runs/43"
                attempts.append({"sha": rerun_sha, "status": "in_progress", "conclusion": None, "run_id": 43,
                                 "attempt": 1, "url": kept_url, "retained": True})
                # The fixture's read predates this merge and lists it unobserved; with its attempts observed it is not.
                preflight["qualification"]["github"]["missing_shas"].remove(rerun_sha)
                current["preflight"] = preflight
                page.wait_for_selector("#updates-letter-body h2, #updates-letter-body .md-h2")
                body = page.locator("#updates-letter-body")
                rendered = body.inner_text()
                assert "Что будет заметно сразу" in rendered and "Telegram." in rendered
                assert "##" not in rendered and "**" not in rendered, "Markdown renders, never shows raw"
                assert body.locator("li").count() >= 12
                assert not over.is_visible(), "the review history is not above the description"
                assert body.bounding_box()["y"] < page.locator("#updates-letter-details").bounding_box()["y"]
                page.locator("#updates-letter-details summary").click()
                assert over.is_visible() and over.inner_text() == OVER_SUMMARY
                assert over.bounding_box()["y"] < page.locator("#updates-letter-over-names").bounding_box()["y"], (
                    "in Details the counted line leads the items it names")
                page.locator("#updates-letter-details summary").click()
                assert page.locator("#updates-letter-label").inner_text() == "What's new"
                # The range the text covers is its provenance, in the letter's Details (the heading keeps its date).
                covers = page.locator("#updates-letter-provenance").text_content()
                assert f"{large['key']['base_sha'][:8]} → {large['key']['target_sha'][:8]}" in covers
                assert action.is_hidden(), "described: nothing is left to ask for this range here"
                assert check.is_visible() and check.is_enabled(), "finding a newer update starts neither Apply nor a writer"
                assert page.locator("#updates-letter-note").is_hidden()
                assert page.locator("#updates-letter-task button").count() == 0, "an ended request has no door"
                assert page.evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth")
                # The heading and the actions share a row while both fit in the card, else the actions follow; the date
                # stays on its label's line wherever the two fit. The oracle reads the head as drawn (HEAD_FIT), at this
                # size by its actual room and, on a desktop, once more at a width where both certainly fit.
                def head(where):
                    page.evaluate(FRAMES)
                    fit = page.evaluate(HEAD_FIT)
                    print(f"UPDATE_DESCRIPTION_HEAD {engine} {where} {json.dumps(fit)}")
                    label, date, button = fit["label"], fit["date"], fit["action"]
                    if fit["pair"] <= fit["room"] - 1:
                        assert (date["top"] < label["bottom"] and date["bottom"] > label["top"]
                                and date["left"] >= label["right"] - 1), (
                            "the date stays beside its label", where, fit)
                    beside = (button["top"] < label["bottom"] and button["bottom"] > label["top"]
                              and button["left"] >= date["right"] - 1)
                    if fit["need"] <= fit["room"] - 1:
                        assert beside, ("one row while both fit", where, fit)
                    elif fit["need"] > fit["room"] + 1:
                        assert not beside and button["top"] >= max(label["bottom"], date["bottom"]) - 1, (
                            "a row each once they do not fit", where, fit)
                    return fit, beside

                # The text of an earlier package inside a newer offer keeps its date beside the section's action.
                newer = {**large["key"], "target_sha": "f" * 40}
                partial_status = _status({**large, "key": newer}, {**_letter(large, "ready"), "checked_key": newer,
                                         "relation": "superseded", "description_current": False, "target_in_offer": True})
                current["status"] = partial_status
                page.evaluate("window.__wsHandlers.get('update_progress_changed')()")
                page.wait_for_function("document.querySelector('#updates-letter-action').textContent === 'Update description'"
                                       " && !document.querySelector('#updates-letter-action').hidden")
                fit, beside = head(f"{width}x{height}")
                if width < 500:  # a phone: the actions follow the heading instead of squeezing its date and range
                    assert fit["need"] > fit["room"] + 1 and not beside, fit
                else:
                    page.set_viewport_size({"width": 1440, "height": height})
                    wide, beside = head(f"1440x{height}")
                    assert wide["need"] <= wide["room"] - 1 and beside, ("a wide card holds one row", wide)
                    page.set_viewport_size({"width": width, "height": height})
                    page.evaluate(FRAMES)
                shot(page, "03-earlier-inside")
                current["status"] = _status(large, _letter(large, "ready"))
                page.evaluate("window.__wsHandlers.get('update_progress_changed')()")
                page.wait_for_function("document.querySelector('#updates-letter-action').hidden")
                shot(page, "03-large")
                page.locator("#updates-letter-details summary").click()
                provenance = page.locator("#updates-letter-provenance").inner_text()
                assert f"in task {TASK}" in provenance and "at your request" in provenance
                # Asking again for this very range waits here, after the sentence on what writing uses.
                rewrite = page.locator("#updates-letter-rewrite")
                assert rewrite.is_visible() and rewrite.inner_text() == "Rewrite" and rewrite.is_enabled()
                shot(page, "03b-details")
                named = page.locator("#updates-letter-over-names").inner_text()  # Details name what the line counts
                assert named.count("Merged with no review verdict recorded.") == 2 and "Went in over" not in named
                assert page.locator("#updates-letter-details").inner_text().count("Not read for this range") == 1, (
                    "rows that were not read are unknown, never none, and said once")
                page.locator("#updates-letter-details summary").click()

                # 4. Check again over the text of the very range it finds keeps it: no task, no request, and a refreshed
                #    run leaves the read text's very DOM node in place.
                page.evaluate("window.savedBody=document.querySelector('#updates-letter-body').firstChild")
                ready = _status(large, _letter(large, "ready"))
                ready["letter"]["qualification"] = copy.deepcopy(large["qualification"])
                ready["letter"]["qualification"]["github"]["runs"][0]["conclusion"] = "failure"
                current["status"] = ready
                check.click()
                wait_until(lambda: len(posted("/api/update/check")) == 2, "the check over a current text")
                page.wait_for_function("document.querySelector('#btn-update-check').textContent === 'Check again'")
                assert page.evaluate("window.savedBody===document.querySelector('#updates-letter-body').firstChild")
                assert posted("/api/update/description") == [first_request]

                # 5. Apply: the large description reads as prose in its own region; evidence stays in Details.
                page.locator("#btn-update-primary").click()
                dialog = page.locator('[role="dialog"]:not(#place-window):visible')
                dialog.wait_for()
                region = dialog.locator("[data-confirm-content]")
                assert region.get_attribute("aria-label") == "What's new"
                region_text = region.inner_text()
                assert "Что будет заметно сразу" in region_text and "##" not in region_text and "**" not in region_text
                assert region.locator("li").count() >= 12
                assert region.locator(".updates-letter-over").count() == 0, "no review line above the description"
                assert OVER_LINE not in region_text
                dialog_body = region.locator(".updates-letter-body")
                assert region.locator(".updates-letter-label").first.bounding_box()["y"] < dialog_body.bounding_box()["y"]
                assert dialog_body.evaluate(
                    "el => !el.hasAttribute('data-fold-clipped') && !el.classList.contains('is-open')"
                    " && getComputedStyle(el).maxHeight === 'none'"
                ), "Apply dialog copy keeps no fold clamp or mask"
                plain = dialog.locator(".ui-modal-body > p").inner_text()
                for fact in ("Git applies this update directly", "Claudexor: 4.8.0 → 4.8.0", "forward-only"):
                    assert fact in plain, fact
                details = dialog.locator("details.confirm-dialog-details")
                assert details.locator("summary").inner_text() == "Checks for this range"
                assert details.get_attribute("open") is None, "per-commit receipts stay collapsed"
                # Beside the prose, the consequences and the Details summary read at its size and ink.
                prose = region.locator(".updates-letter-body").evaluate(INK)
                assert prose[0] == "14px" and dialog.locator(".ui-modal-body > p").evaluate(INK) == prose
                assert details.locator("summary").evaluate(INK) == prose
                assert "post-merge" not in plain and "full_battery" not in plain and "receipt" not in plain
                box = region.bounding_box()
                assert box["height"] <= min(0.42 * height, 380) + 2, box
                actions = dialog.locator(".ui-modal-actions").bounding_box()
                assert actions["y"] + actions["height"] <= height, "the actions stay in view beside long prose"
                shot(page, "04-apply-large")
                assert not details.get_by_text(OVER_LINE, exact=True).is_visible(), "closed Details show no history"
                details.locator("summary").click()
                rows = details.locator(".confirm-dialog-detail-row")
                assert rows.nth(1).is_visible(), "open, the review history is the row after the range"
                # The range's Commits row leads, then its review history counted once, two summary rows (landed rows
                # not read, 7 of 17 receipts), each listed commit, GitHub checks, its runs, and the unobserved tail.
                assert rows.count() == 1 + 1 + 2 + len(large["qualification"]["commits"]) + 1 + len(attempts) + 1
                attempt_rows = []
                for attempt, conclusion in ((2, "success"), (1, "failure")):
                    label = f"{rerun_sha[:8]} post-merge · run ID 42, attempt {attempt}"
                    row = rows.filter(has=page.get_by_text(label, exact=True))
                    assert row.count() == 1
                    assert row.locator("dd").inner_text() == f"{conclusion} {rerun_url}/attempts/{attempt}"
                    attempt_rows.append(row)
                # The kept dispatch names no outcome: its exact attempt and link stay, and it is not said to run.
                kept = rows.filter(has=page.get_by_text(f"{rerun_sha[:8]} post-merge · run ID 43, attempt 1", exact=True))
                assert kept.count() == 1
                assert kept.locator("dd").inner_text() == (
                    f"final outcome unknown, last seen in_progress (previously observed) {kept_url}/attempts/1")
                attempt_rows.append(kept)
                assert rows.nth(0).inner_text().replace("\n", " ") == f"Commits {large['key']['base_sha'][:8]} → {large['key']['target_sha'][:8]}"
                assert rows.nth(1).inner_text().replace("\n", " ") == f"Review history {OVER_LINE}"
                assert details.inner_text().count("Went in over a review FAIL") == 1, "counted once"
                assert rows.nth(2).inner_text().replace("\n", " ").startswith("Made on this computer Not read for this range")
                assert "7 of the 17 commits listed here carry one" in rows.nth(3).inner_text()
                assert "Not read for this range" in details.inner_text(), "the range's review history is in Details"
                assert "Not read for this range" not in region.inner_text(), "and never in the visible content"
                assert "Merge pull request #2384" in details.inner_text() and "No matching run observed" in details.inner_text()
                unobserved = rows.filter(has=page.get_by_text("No matching run observed", exact=True))
                assert unobserved.count() == 1 and rerun_sha[:8] not in unobserved.locator("dd").inner_text(), (
                    "a commit whose attempts are listed is not also listed as unobserved")
                rows.nth(3).scroll_into_view_if_needed()
                shot(page, "05-apply-large-details")
                _shot_attempt_rows(page, shot, attempt_rows)
                # Keyboard: the prose region takes focus and scrolls; Escape cancels without applying.
                region.focus()
                assert page.evaluate("document.activeElement.matches('[data-confirm-content]')")
                page.keyboard.press("End")  # it scrolls the whole description to its last paragraph (animated)
                page.wait_for_function("""el => { const box = el.getBoundingClientRect();
                    const last = el.querySelector('.updates-letter-body').lastElementChild.getBoundingClientRect();
                    return el.scrollTop > 0 && last.top >= box.top && last.bottom <= box.bottom + 1; }""",
                                       arg=region.element_handle(), timeout=5000)
                shot(page, "05b-apply-large-end")
                page.keyboard.press("Escape")
                dialog.wait_for(state="detached")
                assert posted("/api/update/apply") == []

                # 5b. The same screens in the light theme (the product has two).
                page.evaluate("document.documentElement.dataset.theme='light'")
                shot(page, "03-large-light")
                page.locator("#btn-update-primary").click()
                dialog.wait_for()
                shot(page, "04-apply-large-light")
                dialog.locator("details.confirm-dialog-details summary").click()
                dialog.locator(".confirm-dialog-detail-row").nth(1).scroll_into_view_if_needed()
                shot(page, "05-apply-large-details-light")
                dialog.get_by_role("button", name="Cancel", exact=True).click()
                dialog.wait_for(state="detached")
                page.evaluate("delete document.documentElement.dataset.theme")

                # The dialog has the newer range B. Cancel's failed status read keeps the panel's text A.
                current["preflight"] = _preflight(small)
                page.locator("#btn-update-primary").click()
                dialog.wait_for()
                assert "Небольшое исправление Dashboard" in dialog.locator("[data-confirm-content]").inner_text()
                assert "Что будет заметно сразу" in body.text_content()
                page.route("**/api/update/status", lambda r: r.fulfill(status=503, json={"error": "offline"}), times=1)
                dialog.get_by_role("button", name="Cancel", exact=True).click()
                page.wait_for_function("document.querySelector('#updates-letter-label').textContent === 'Saved description'")
                assert page.evaluate("window.savedBody===document.querySelector('#updates-letter-body').firstChild")
                assert "Что будет заметно сразу" in body.inner_text()
                assert page.locator("#btn-update-replace").is_disabled()
                assert posted("/api/update/apply") == []

                # 6. A small description reads the same way; Cancel closes without applying.
                current["preflight"] = _preflight(small)
                current["status"] = _status(small, _letter(small, "ready"))
                page.evaluate("window.__wsHandlers.get('update_progress_changed')()")
                page.wait_for_function(f"document.querySelector('#updates-letter-provenance').textContent.includes('{small['key']['target_sha'][:8]}')")
                page.locator("#btn-update-primary").click()
                dialog.wait_for()
                small_text = dialog.locator("[data-confirm-content]").inner_text()
                assert "Небольшое исправление Dashboard" in small_text and "**" not in small_text
                # A range whose receipts all passed has no line, in the panel and in the confirmation alike.
                assert page.locator("#updates-letter-over").is_hidden() and dialog.locator(".updates-letter-over").count() == 0
                shot(page, "06-apply-small")
                dialog.get_by_role("button", name="Cancel", exact=True).click()
                dialog.wait_for(state="detached")
                assert posted("/api/update/apply") == []
                # An ordinary dialog keeps its own text: only a dialog carrying prose steps its facts down.
                page.evaluate("import('/static/modules/confirm_dialog.js')"  # the dialog's own promise stays open
                              ".then((m) => { m.openConfirmDialog({title: 'Plain', body: 'An ordinary question.'}); })")
                dialog.wait_for()
                assert dialog.locator(".ui-modal-body > p").evaluate(
                    "el => getComputedStyle(el).fontSize === getComputedStyle(el.parentElement).fontSize")
                page.keyboard.press("Escape")
                dialog.wait_for(state="detached")

                # 7. Rewrite (Details) is the explicit request for the shown text's own range, with no check first.
                page.locator("#updates-letter-details summary").click()
                page.locator("#updates-letter-rewrite").click()
                page.wait_for_selector("#updates-letter-task button")
                assert posted("/api/update/description")[-1] == {"mode": "rewrite", "base_sha": small["key"]["base_sha"],
                                                                 "target_sha": small["key"]["target_sha"]}
                assert len(posted("/api/update/check")) == 2 and page.locator("#updates-letter-rewrite").is_hidden()

                # 8. A check that does not finish is said on the main view in owner words; its raw reason waits in the
                #    description's Details, unseen until they open.
                page.evaluate("document.querySelector('#updates-letter-details').open = false")
                current["check_fails"] = True
                check.click()
                wait_until(lambda: len(posted("/api/update/check")) == 3, "the check that fails")
                page.wait_for_function("document.querySelector('#updates-letter-error').textContent.includes('Last check failed')")
                failure = page.locator("#updates-letter-error")
                assert CHECK_FAILED in failure.text_content() and not failure.is_visible()
                assert "The last check did not finish." in page.locator("#dashboard-panel-updates").inner_text()
                shot(page, "08-check-failed")
                page.locator("#updates-letter-details summary").click()
                assert failure.is_visible()
                failure.scroll_into_view_if_needed()
                shot(page, "08b-check-failed-details")
                page.evaluate("document.documentElement.dataset.theme='light'")
                shot(page, "08b-check-failed-details-light")
                page.evaluate("delete document.documentElement.dataset.theme")
                assert errors.unexpected() == []
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _successor(root, handle, task, lineage):
    """The request's current task after a host retry or an admitted Continue, recorded by their own writers
    as the backend tests record them: the first attempt spoke once, its successor has not spoken yet."""
    from ouroboros import dialogue_store
    from ouroboros.owner_continue import binding_sha, claim_on_predecessor, mark_claim_admitted, successor_id
    from ouroboros.task_results import write_task_result

    dialogue_store.append(root, "progress", {"ts": "2026-10-30T09:59:00Z", "chat_id": 1, "task_id": handle,
                                             "content": "Reading the update changes."})
    if lineage == "retry":
        current = f"{handle}-retry"
        write_task_result(root, current, "running", chat_id=1, root_task_id=handle, original_task_id=handle,
                          timeout_retry_from=handle, supersedes_task_id=handle, delegation_role="root")
        write_task_result(root, handle, "interrupted", reason_code="idle_timeout_retry", retry_task_id=current,
                          superseded_by=current)
        return current, {**task, "id": current, "original_task_id": handle, "timeout_retry_from": handle, "_attempt": 2}
    nonce = "door-continue"
    current = successor_id(handle, nonce)
    binding = {"verb": "continue", "binding_version": 1, "predecessor_task_id": handle, "action_nonce": nonce,
               "successor_task_id": current, "cause": "snapshot_restore"}
    write_task_result(root, handle, "cancelled", cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
    claim_on_predecessor(root, handle, nonce, binding)
    write_task_result(root, current, "running", chat_id=1, root_task_id=current, delegation_role="root",
                      continuation_admission={"binding": binding, "binding_sha256": binding_sha(binding)})
    mark_claim_admitted(root, handle, nonce)
    return current, {**task, "id": current, "root_task_id": current}


def _assert_update_door_newest(query):
    assert query.get("chat_id", "1") == "1" and query.get("mode") == "newest", query
    assert query.get("repair") == "settled", query
    assert {"around", "cursor", "n_human", "n_progress"}.isdisjoint(query), query
    assert query.get("reason") in {"open", "reconnect"}, query


def _open_update_door_with_history_held(page, button, held):
    with page.expect_request(lambda req: urlparse(req.url).path == "/api/chat/history") as request:
        button.click()
    route = held_route(page, lambda: [r for r, _ in held], request.value, "GET")
    page.wait_for_selector("#page-chat.active")
    rest(page)  # the sheet has gone: Main takes a word or a press again
    assert not page.get_by_text("This task is unavailable.", exact=True).count()
    [(_, answer)] = held
    return route, answer


@pytest.mark.parametrize(("engine", "width", "height", "owner_chat", "lineage", "reply", "warm"), [
    ("webkit", 390, 844, None, "", "held", False), ("chromium", 390, 844, None, "", "lost", False),
    ("chromium", 390, 844, 1, "", "held", False),
    ("chromium", 390, 844, 1, "retry", "held", False), ("chromium", 390, 844, 1, "continue", "held", False),
    pytest.param("chromium", 1044, 653, 1, "", "held", True, id="chromium-warm-main")])
def test_the_writing_note_opens_main_s_card_before_its_first_message(door, monkeypatch, engine, width, height,
                                                                      owner_chat, lineage, reply, warm, tmp_path, request):
    """Describe this update pressed before any owner message (the binding known empty) or after the web owner bound
    Main, through the real gateway: the server admits the request as Main's work with no fetch, and the status frame
    it broadcasts reaches the window before the answer does, so the writer and its door show while the press is
    still unanswered; an answer that never arrives is said beside that writer, never taken for it. The request's
    current task (the first one, a host retry or an admitted Continue) calls a tool before it says anything, and
    the note's door waits for the covering newest read and lands on the card, focused under the header, without a second
    history read (around-history has no row of it yet). That is a cold start on the Dashboard of a phone, where Main rests
    under the sheet; the warm Main lives under a desk's window, has heard the task there, and is read no more.
    The build's arrival toast stands until Updates opens and does not come back for that build: in Main the landed
    card's Details, which on a phone lies where the toast stood, takes an ordinary press (#5441)."""
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("Set OUROBOROS_RUN_UI_SMOKE=1")
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", engine)
    ui = request.getfixturevalue("subscription_ui")
    from ouroboros import dialogue_store, update_letter as ul
    from ouroboros.task_results import write_task_result
    from tests.test_update_description import _read_only
    from ouroboros.tool_call_log import append_call_row, invocation_fields, new_invocation
    from supervisor import queue, state

    state.update_state(lambda live: live.update(owner_chat_id=owner_chat))
    _offer(door.root)
    reads = _read_only(monkeypatch, _checked(monkeypatch))  # the server reads what its last check recorded
    output = diagnostic_directory(tmp_path, "update-description-door", publish=True)
    visit = "warm" if warm else lineage or "first"
    case = {"key": _key(), "commits": 1, "version": "6.114.0", "qualification": None}
    history_reads, held, held_history, sockets = [], [], [], []
    hold_history = False

    def shot(name, **options):
        path = output / f"{name}-{engine}-{width}-{owner_chat}-{visit}.png"
        page.screenshot(path=str(path), full_page=False, **options)
        print(f"UPDATE_DESCRIPTION_SCREENSHOT={path}")

    def respond(route):
        url = urlparse(route.request.url)
        if url.path == "/api/update/status":
            letter = ul.project_letter_for_panel({"running_sha": BASE, "checked_target_sha": TARGET}, drive_root=door.root)
            feed = {name: case["key"][name] for name in ("update_channel", "target_ref")}  # the checked offer's own channel
            route.fulfill(content_type="application/json", body=json.dumps({**_status(case, letter), **feed}))
        elif url.path in ("/api/update/description", "/api/chat/history"):
            if url.path == "/api/chat/history":
                history_reads.append(dict(parse_qsl(url.query)))
            answer = door.client.request(route.request.method, url.path, params=parse_qsl(url.query),
                                         content=route.request.post_data_buffer)
            if url.path == "/api/update/description":
                held.append((route, answer))  # the server has answered; the window has not heard it yet
                return
            if hold_history and not held_history:
                held_history.append((route, answer))
                return
            route.fulfill(status=answer.status_code, json={**answer.json(), "profile_scope": PREVIEW_SCOPE})

    page = ui["new_page"](viewport={"width": width, "height": height}, has_touch=width < 980, timezone_id="UTC")
    page.route_web_socket("**/ws", lambda socket: (sockets.append(socket), _open_serving_socket(socket)))
    for path in ("update/status", "update/description", "chat/history*"):
        page.route("**/api/" + path, respond)
    previously_read = "Main was already open before the update."
    visible_reads = 0
    if warm:
        dialogue_store.append(door.root, "chat", {
            "chat_id": 1, "direction": "out", "text": previously_read, "ts": "2026-10-30T09:50:00Z",
        })
        page.goto(ui["url"] + "/")
        page.wait_for_function("scope => window.__ouroWs?.servingProfileScope() === scope", arg=PREVIEW_SCOPE)
        feed = page.locator('#page-chat.active #chat-messages[data-history-hydrated="true"]')
        feed.get_by_text(previously_read, exact=True).wait_for()
        assert history_reads and len(sockets) == 1
        visible_reads = len(history_reads)
        open_nav(page, "dashboard")
    else:
        page.goto(ui["url"] + "/#dashboard")
    arrival = page.locator(ARRIVAL)
    arrival.wait_for()
    shot("arrival", animations="disabled")
    page.click('[data-dashboard-tab="updates"]')
    arrival.wait_for(state="detached")
    page.wait_for_selector('html[data-update-mark="ok"] #btn-update-primary[data-action="update"]:enabled')
    shot("updates", animations="disabled")
    action = page.locator("#updates-letter-action")
    assert action.inner_text() == "Describe this update"
    action.click()
    for _ in range(100):  # the gateway has admitted; its answer is held from the window
        if held:
            break
        page.wait_for_timeout(100)
    [task] = door.pending
    assert task["chat_id"] == 1, "the panel's request is Main's work, even before any owner message"
    assert json.loads(held[0][1].content)["status"] == "queued" and door.frames
    task_id = task["id"]
    assert reads == [False], "the press read the recorded check and fetched nothing"
    # The server's status frame arrives first: the writer and its door show while the press is unanswered.
    sockets[-1].send(SAVED)
    door_button = page.locator("#updates-letter-task button")
    door_button.wait_for()
    assert task_id in page.locator("#updates-letter-note").inner_text()
    assert page.locator("#btn-update-check").is_disabled() and action.is_hidden()
    page.evaluate("window.heldDoor=document.querySelector('#updates-letter-task button')")
    route, answer = held.pop()
    if reply == "lost":
        route.abort()
    else:
        route.fulfill(status=answer.status_code, content_type="application/json", body=answer.content)
    page.wait_for_function("!document.querySelector('#btn-update-check').disabled")
    note = page.locator("#updates-letter-note").inner_text()
    if reply == "lost":  # the writer is a status fact, not this press's answer
        assert note.startswith("This press received no confirmation (")
    else:
        assert not note.startswith("This press received no confirmation")
    assert task_id in note and len(door.pending) == 1, "nothing is asked again on its own"
    assert page.evaluate("window.heldDoor===document.querySelector('#updates-letter-task button')"), (
        "the door stayed the same node from the frame to the answer")

    # The current task calls a tool before its first message (the real tool-log writer).
    door.pending.clear()
    write_task_result(door.root, task_id, "running")
    if lineage:
        task_id, task = _successor(door.root, task_id, task, lineage)
    queue.RUNNING[task_id] = {"task": task}
    call = {"task_id": task_id, "tool": "query_data", "args": {"kind": "update_material"},
            **invocation_fields(new_invocation("door-read-1", {"execution_id": "door-exec",
                                                               "round_id": "door-round", "llm_call_id": "door-llm"}, 1))}
    meta = {"root_task_id": task_id, "delegation_role": "root"}
    rows = ({"type": "tool_call_started", "ts": "2026-10-30T09:59:58Z"},
            {"type": "tool_call", "status": "ok", "is_error": False, "elapsed_ms": 1,
             "result_preview": "material", "ts": "2026-10-30T09:59:59Z"})
    for row in rows:
        assert append_call_row(meta, door.root / "logs", {**call, **row})["task_log"] is True
    around = door.client.get("/api/chat/history", params={"chat_id": 1, "around": f"task:{task_id}"}).json()
    assert around["anchor"]["state"] == "absent", "around-history has no row of it before it speaks"
    # Without a live frame of the task only the covering history can draw this writer in Main.
    card = page.locator(f'#page-chat .chat-live-card[data-task-id="{task_id}"]')
    for row in rows if warm else ():
        sockets[-1].send(json.dumps({"type": "log", "chat_id": 1, "data": {**meta, **call, **row, "chat_id": 1}}))
    card.wait_for(state="attached") if warm else page.evaluate(FRAMES)
    assert card.count() == int(warm)
    sockets[-1].send(SAVED)
    page.wait_for_function(f"document.querySelector('#updates-letter-note').textContent.includes('{task_id}')")
    assert not [read for read in history_reads if "around" in read], history_reads
    assert len(history_reads) == visible_reads, "Main does not read history while covered by Dashboard"

    expected = []
    if warm:
        door_button.click()
        assert page.get_by_text(previously_read, exact=True).is_visible()
    else:
        hold_history = True
        route, answer = _open_update_door_with_history_held(page, door_button, held_history)
        expected = [query] = history_reads[visible_reads:]
        _assert_update_door_newest(query)
        assert not card.count(), "the tool-only writer is absent while the covering response is held"
        payload = answer.json()
        if not lineage:
            assert any(row.get("task_id") == task_id and row.get("system_type") == "task_evidence"
                       and row.get("tool_evidence") for row in payload["messages"])
        route.fulfill(status=answer.status_code, json={**payload, "profile_scope": PREVIEW_SCOPE})
    unavailable = page.get_by_text("This task is unavailable.", exact=True)
    page.wait_for_function("document.querySelector('#page-chat .is-quote-target') || document.body.innerText.includes('This task is unavailable.')")
    assert not unavailable.count(), history_reads
    card.wait_for(state="attached")
    page.locator(f'#page-chat .chat-live-card[data-task-id="{task_id}"].is-quote-target').wait_for(state="attached")
    rest(page)  # the focus goes to it once the sheet has gone
    landing = card.evaluate("""el => {
        const card = el.getBoundingClientRect(), feed = el.closest('#chat-messages').getBoundingClientRect();
        return { focused: document.activeElement === el, top: card.top, feedTop: feed.top,
                 feedBottom: feed.bottom, page: document.getElementById("page-chat").classList.contains("active"), address: el.dataset.rowAddress };
    }""")
    assert landing["focused"] and landing["page"] and landing["address"] == f"task:{task_id}", landing
    assert landing["feedTop"] - 2 <= landing["top"] < min(height, landing["feedBottom"]), landing
    shot("main-card")
    assert history_reads[visible_reads:] == expected and len(sockets) == 1, history_reads
    assert not arrival.count(), "the build's notice came back over Main"
    head = card.locator(":scope > [data-live-summary-button]")
    details = head.locator("[data-live-disclosure]")
    # Playwright's click scrolls a covered control clear when it can, so the place the card landed at is hit-tested first.
    assert details.evaluate("""el => { const r = el.getBoundingClientRect();
        return el.contains(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)); }"""), landing
    details.click()
    head.locator('[data-live-disclosure][aria-expanded="true"]').wait_for()
    shot("main-details", animations="disabled")
    assert ui["errors"].unexpected() == []


@pytest.mark.parametrize("choice", ["missing", "leave", "write", "scroll"])
def test_update_task_door_waits_for_a_return_without_stealing_a_later_choice(subscription_ui, door, choice):
    """A genuinely absent task takes one exact lookup. Leaving, writing or reading while Main catches up cancels it. On a
    phone, where Main rested under the sheet and has something to catch up."""
    case = FIXTURE["small"]
    page = subscription_ui["page"]
    page.set_viewport_size({"width": 390, "height": 844})
    reads, held = [], []

    def history(route):
        query = dict(parse_qsl(urlparse(route.request.url).query))
        reads.append(query)
        answer = door.client.get("/api/chat/history", params=query)
        if len(reads) == 1:
            held.append((route, answer))
        else:
            route.fulfill(status=answer.status_code, json={**answer.json(), "profile_scope": PREVIEW_SCOPE})

    page.route_web_socket("**/ws", _open_serving_socket)
    page.route("**/api/update/status", lambda route: route.fulfill(json=_status(case, _letter(case, "writing"))))
    page.route("**/api/chat/history*", history)
    page.goto(subscription_ui["url"] + "/#dashboard")
    page.click('[data-dashboard-tab="updates"]')
    assert not reads, "cold Main did not read history while covered"
    route, answer = _open_update_door_with_history_held(page, page.locator("#updates-letter-task button"), held)
    [covering] = reads
    _assert_update_door_newest(covering)
    if choice == "leave":
        open_nav(page, "dashboard")
    elif choice == "write":
        page.fill("#chat-input", "still writing")
    elif choice == "scroll":
        page.locator("#chat-messages").hover()
        page.mouse.wheel(0, -120)
        page.evaluate(FRAMES)
    route.fulfill(status=answer.status_code, json={**answer.json(), "profile_scope": PREVIEW_SCOPE})
    unavailable = page.get_by_text("This task is unavailable.", exact=True)
    if choice == "missing":
        unavailable.wait_for()
        assert reads == [covering, {"around": f"task:{TASK}", "reason": "navigate", "mode": "around"}], reads
    else:
        if choice != "leave":
            page.wait_for_selector('#chat-messages[data-history-hydrated="true"]')
        page.evaluate(FRAMES)
        assert not unavailable.count() and reads == [covering], reads
        if choice == "write":
            assert page.locator("#chat-input").evaluate("el => el === document.activeElement && el.value === 'still writing'")
        if choice == "leave":
            assert page.locator("#page-dashboard.active").is_visible()


@pytest.mark.parametrize(("engine", "width", "height", "found"), [
    ("chromium", 1044, 653, True), ("webkit", 390, 844, True), ("chromium", 1044, 653, False)])
def test_the_headline_check_of_a_current_install_describes_what_it_finds(door, monkeypatch, engine, width, height,
                                                                         found, tmp_path):
    """Up to date with nothing recorded and no update known: the headline's one action is Check and describe. One
    press sends the single server-side request through the real gateway; when its check finds an update exactly one
    writer is admitted and shown with its door, and when it finds none nothing is admitted and the headline stays
    up to date. No second press and no second check."""
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("Set OUROBOROS_RUN_UI_SMOKE=1")
    playwright = pytest.importorskip("playwright.sync_api")
    from ouroboros import update_letter as ul

    _checked(monkeypatch, available=found)  # what the server's own check finds
    output = diagnostic_directory(tmp_path, "update-description-headline", publish=True)
    case = {"key": _key(), "commits": 1, "version": "6.114.0", "qualification": None}
    level = {"managed": True, "check_ok": None, "available": False, "current_version": "7.8.1",
             "current_sha": BASE, "current_short_sha": BASE[:8], "running_sha": BASE, "checked_target_sha": BASE,
             "update_channel": "stable", "target_ref": "managed/main", "checked_at": "2026-11-17T08:00:00Z",
             "warnings": [], "update_tx": {"active": False}, "update_progress": {}}
    asked, calls, held = [], [], []
    transaction = {"active": False}

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == "/fixture":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                html = (WEB / "index.html").read_text(encoding="utf-8").replace(
                    '<script type="module" src="/static/app.js"></script>', BOOT)
                self.wfile.write(html.encode("utf-8"))
            else:
                self.path = self.path.removeprefix("/static")
                super().do_GET()

    def respond(route):
        url = urlparse(route.request.url)
        calls.append(url.path)
        if url.path == "/api/update/description":
            asked.append(json.loads(route.request.post_data))
            answer = door.client.post(url.path, json=asked[-1])
            held.append((route, answer))
        elif url.path == "/api/update/status":
            offered = bool(asked) and found  # after the press, the status reads what the server's check recorded
            feed = {name: level[name] for name in ("update_channel", "target_ref")}  # the press changes no channel
            status = {**_status(case, None), **feed, "checked_at": "2026-11-17T09:00:00Z"} if offered else dict(level)
            status["update_tx"] = transaction
            status["letter"] = ul.project_letter_for_panel(
                {"running_sha": BASE, "checked_target_sha": TARGET if offered else BASE}, drive_root=door.root)
            if held and offered:  # status sampled before admission, delivered while its reply is pending
                status["letter"] = _letter({**case, "text": FIXTURE["small"]["text"]}, "ready")
            route.fulfill(content_type="application/json", body=json.dumps(status))
        elif url.path == "/api/update/preflight":
            route.fulfill(json=_preflight(FIXTURE["small"]))
        else:
            route.fulfill(content_type="application/json", body=json.dumps({"commits": [], "tags": []}))

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(WEB)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with playwright.sync_playwright() as pw:
            if engine == "webkit" and not Path(pw.webkit.executable_path).is_file():
                pytest.skip(f"{engine} is not installed in the test interpreter")
            browser = getattr(pw, engine).launch(headless=True)
            try:
                page = browser.new_page(viewport={"width": width, "height": height}, has_touch=width < 980,
                                        timezone_id="UTC")
                errors = PageErrors(page, engine)
                page.route("**/api/**", respond)
                page.goto(f"http://127.0.0.1:{server.server_port}/fixture")
                primary = page.locator("#btn-update-primary")
                page.wait_for_function("document.querySelector('#btn-update-primary').textContent === 'Check and describe'")
                assert page.locator("#updates-summary").inner_text() == "Up to date · 7.8.1"
                assert page.locator("#updates-letter").is_hidden() and door.pending == []
                page.screenshot(path=str(output / f"01-current-{engine}-{width}.png"))
                primary.click()
                page.wait_for_function("document.querySelector('#btn-update-primary').textContent === 'Checking…'")
                assert primary.is_disabled()
                for _ in range(100):
                    if held:
                        break
                    page.wait_for_timeout(50)
                assert len(held) == 1
                if found:
                    # A WS read overtakes the held reply. The visible primary action now belongs to Update.
                    page.evaluate("window.__wsHandlers.get('update_progress_changed')()")
                    page.wait_for_function("document.querySelector('#btn-update-primary').dataset.action === 'update'")
                    assert primary.is_enabled() and primary.inner_text() == "Update to 6.114.0"
                    secondary = page.locator("#updates-letter-action")
                    assert secondary.is_hidden(), "the text read meanwhile is this very range's"
                    check = page.locator("#btn-update-check")
                    assert check.is_visible() and check.is_disabled()
                    page.locator("#updates-letter-details summary").click()
                    rewrite = page.locator("#updates-letter-rewrite")
                    assert rewrite.is_visible() and rewrite.is_disabled()
                    for control in (check, rewrite):
                        control.dispatch_event("click")  # Exercise the handler as well as the native disabled gate.
                    primary.click()
                    dialog = page.locator('[role="dialog"]:not(#place-window):visible')
                    dialog.get_by_role("button", name="Cancel", exact=True).click()
                    dialog.wait_for(state="detached")
                    assert calls.count("/api/update/preflight") == 1 and "/api/update/apply" not in calls
                    # Durable recovery may instead require a restart, a plain check or no action at all.
                    for tx_phase, action in (("pending_boot_smoke", "restart"), ("gate_blocked", "check"),
                                             ("assisted_resolution", "")):
                        transaction = {"active": True, "phase": tx_phase}
                        if tx_phase == "pending_boot_smoke":
                            transaction["pre_restart_smoke"] = "passed"
                        page.evaluate("window.__wsHandlers.get('update_progress_changed')()")
                        page.wait_for_function("action => document.querySelector('#btn-update-primary').dataset.action === action",
                                               arg=action)
                        if action:
                            assert primary.is_enabled()
                        else:
                            assert primary.is_hidden()
                    transaction = {"active": False}
                route, answer = held.pop()
                route.fulfill(status=answer.status_code, content_type="application/json", body=answer.content)
                if found:
                    page.wait_for_function("document.querySelector('#updates-letter-task button')"
                                           " && !document.querySelector('#btn-update-check').disabled")
                    [task] = door.pending
                    assert task["id"] in page.locator("#updates-letter-note").inner_text()
                    assert primary.inner_text() == "Update to 6.114.0"
                    assert secondary.is_hidden() and check.inner_text() == "Check again", "the writer's free check"
                else:
                    page.wait_for_selector(".toast")
                    assert page.locator(".toast").first.inner_text() == "No new update to describe."
                    assert door.pending == [] and page.locator("#updates-letter").is_hidden()
                    page.wait_for_function("document.querySelector('#btn-update-primary').textContent === 'Check and describe'")
                    assert page.locator("#updates-summary").inner_text() == "Up to date · 7.8.1"
                assert asked == [{"mode": "latest"}] and "/api/update/check" not in calls, "one request, one check"
                assert page.evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth")
                page.screenshot(path=str(output / f"02-{'writing' if found else 'no-update'}-{engine}-{width}.png"))
                assert errors.unexpected() == []
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _open_serving_socket(socket):
    """Open a routed /ws as the serving core does (gateway/ws.py ``_register``): its data-profile proof first, then a
    heartbeat. ``subscription_ui`` stamps PREVIEW_SCOPE on the page, and a scoped page's ws.js drops every frame until
    its socket names that profile, so without the proof the server's ``update_progress_changed`` never reaches it."""
    socket.send(json.dumps({"type": "connection_profile", "profile_scope": PREVIEW_SCOPE}))
    socket.send(json.dumps({"type": "heartbeat"}))


# The owner's window (macOS pywebview, WebKit, 100%) and the frame the server broadcasts once a description is saved
# (supervisor/events_worker_reports.py): it carries nothing, the status read brings the text.
OWNER_WINDOW = {"width": 1282, "height": 747}
SAVED = json.dumps({"type": "update_progress_changed"})
# Both status readers (the panel and the sidebar notice) read once per frame. A read counts once the page has parsed
# its body; the render that follows runs in the same microtask chain, before any frame.
COUNT_STATUS_READS = """() => {
    window.statusReads = {started: 0, read: 0};
    const nativeFetch = window.fetch.bind(window);
    window.fetch = (input, init) => {
        if (new URL(String(input?.url || input), location.href).pathname !== '/api/update/status') return nativeFetch(input, init);
        statusReads.started += 1;
        return nativeFetch(input, init).then((response) => {
            const json = response.json.bind(response);
            response.json = () => json().finally(() => { statusReads.read += 1; });
            return response;
        });
    };
}"""
QUIET = "statusReads.started === statusReads.read"
FRAMES = "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
LETTER = """() => {
    const body = document.querySelector('#updates-letter-body'), more = document.querySelector('#updates-letter-more');
    const box = body.getBoundingClientRect(), end = body.lastElementChild.getBoundingClientRect();
    return {height: body.clientHeight, content: body.scrollHeight, open: body.classList.contains('is-open'),
            clipped: body.hasAttribute('data-fold-clipped'), scrollTop: body.scrollTop,
            more: more.hidden ? null : more.textContent, expanded: more.getAttribute('aria-expanded'),
            controls: more.getAttribute('aria-controls'), last: body.lastElementChild.textContent,
            lastInView: end.top >= 0 && end.bottom <= Math.min(box.bottom + 1, innerHeight)};
}"""
SELECT_LAST = """() => {
    const body = document.querySelector('#updates-letter-body'), range = document.createRange();
    range.selectNodeContents(body.lastElementChild);
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    window.kept = {first: body.firstChild, last: body.lastElementChild, text: getSelection().toString()};
}"""
KEPT = """() => {
    const body = document.querySelector('#updates-letter-body'), selection = getSelection();
    return body.firstChild === kept.first && body.lastElementChild === kept.last && selection.toString() === kept.text
        && kept.last.contains(selection.anchorNode);
}"""


@pytest.fixture(params=["webkit", "chromium"])
def letter_ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    ui = request.getfixturevalue("subscription_ui")
    ui["engine"] = request.param
    return ui


def test_read_all_follows_a_description_saved_while_the_dashboard_is_away(letter_ui, tmp_path):
    """#2934 through app.js and its sidebar at the owner's window: covers away/return, Read all / Show less,
    passive refresh keeping selection, viewport and column-only resizes, phone list return, straddling-table
    and tall-child-resize keyboard focus isolation without inerting the preview, a focused link a column reflow
    folds away handing its focus to Read all (no page scroll, no Enter on a hidden link), keyboard Enter refold
    focus retention, and Recovery vertical scroll fades (#updates-commits, #updates-official-tags)."""
    ui, engine = letter_ui, letter_ui["engine"]
    output = diagnostic_directory(tmp_path, "update-description-away", publish=True)
    large = FIXTURE["large"]
    # About four lines in the Updates page's column at the owner's width: with Dashboard's list beside the open page
    # (PR #3369) that column is narrower than the whole content area the first two paragraphs were sized for.
    short = FIXTURE["small"]["text"].split("\n\n")[0]
    commits = [
        {"sha": f"{i:040x}", "short_sha": f"{i:08x}", "date": "2026-11-20 12:00:00 +0300",
         "message": f"Recovery commit entry {i}"}
        for i in range(1, 21)
    ]
    many_tags = [{"tag": f"v7.{i}.0", "sha": f"{i:040x}"} for i in range(1, 21)]
    few_tags = many_tags[:2]
    current = {"status": {**_status(large, {**_letter(large, "ready"), "text": short}), "official_tags": many_tags}}
    sockets = []

    def connect(socket):
        sockets.append(socket)
        _open_serving_socket(socket)

    page = ui["new_page"](viewport=OWNER_WINDOW, color_scheme="dark")
    page.route_web_socket("**/ws", connect)
    page.route("**/api/update/status", lambda route: route.fulfill(content_type="application/json",
                                                                   body=json.dumps(current["status"])))
    page.route("**/api/update/check", lambda route: route.fulfill(
        content_type="application/json", body=json.dumps({**current["status"], "check_ok": True, "official_tags": few_tags})))
    page.route("**/api/git/log", lambda route: route.fulfill(
        content_type="application/json",
        body=json.dumps({"branch": "ouroboros", "sha": "aaaa1111", "commits": commits, "tags": []}),
    ))
    page.add_init_script(f"({COUNT_STATUS_READS})()")

    def shot(name):
        path = output / f"{name}-{engine}.png"
        page.screenshot(path=str(path))
        print(f"UPDATE_DESCRIPTION_SCREENSHOT={path}")

    def show(where):
        close_place(page) if where == "chat" else open_nav(page, where)
        page.evaluate(FRAMES)

    def letter(step):
        seen = page.evaluate(LETTER)
        print(f"UPDATE_DESCRIPTION_LETTER {engine} {step} {json.dumps(seen, ensure_ascii=False)}")
        return seen

    def shows(text):
        page.wait_for_function("t => document.querySelector('#updates-letter-body').textContent.startsWith(t)",
                               arg=text[:40])

    def saved_while_away(text):
        show("chat")
        current["status"] = _status(large, {**_letter(large, "ready"), "text": text})
        sockets[-1].send(SAVED)
        shows(text)
        assert page.evaluate("document.querySelector('#updates-letter-body').clientHeight") == 0, "rendered off-page"
        show("dashboard")

    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    show("dashboard")
    page.click('[data-dashboard-tab="updates"]')
    shows(short)
    page.evaluate(FRAMES)
    fresh = letter("fresh-short")
    assert fresh["more"] is None and not fresh["clipped"] and fresh["expanded"] == "false" and fresh["controls"] == "updates-letter-body", fresh

    # 1. The long description is saved while the owner is in Chat; the sidebar brings the Dashboard back on Updates.
    saved_while_away(large["text"])
    shot("01-returned")
    returned = letter("returned")
    assert returned["more"] == "Read all" and returned["clipped"] and returned["expanded"] == "false" and returned["scrollTop"] == 0 and returned["content"] > returned["height"] > 0, returned

    # 2. Read all opens the whole text in place, to its last paragraph.
    page.locator("#updates-letter-more").click()
    page.evaluate("document.querySelector('#updates-letter-body').lastElementChild.scrollIntoView({block: 'center'})")
    page.evaluate(FRAMES)
    shot("02-read-all-end")
    opened = letter("read-all")
    assert opened["open"] and not opened["clipped"] and opened["more"] == "Show less" and opened["expanded"] == "true" and opened["content"] <= opened["height"] + 1, opened
    assert opened["last"] == large["text"].split("\n\n")[-1] and opened["lastInView"], opened

    # 3. A passive refresh of the same text keeps the open text's very nodes and the owner's selection in it.
    page.evaluate(SELECT_LAST)
    page.wait_for_function(QUIET)
    read = page.evaluate("statusReads.read")
    sockets[-1].send(SAVED)
    page.wait_for_function(f"statusReads.read >= {read + 2} && {QUIET}")
    page.evaluate(FRAMES)
    assert page.evaluate(KEPT), "the refresh kept the open DOM and the selection"
    refreshed = letter("refreshed")
    assert refreshed["more"] == "Show less" and not refreshed["clipped"] and refreshed["expanded"] == "true", refreshed

    # 4. Show less folds it; switching subtabs away and back keeps the offer.
    page.locator("#updates-letter-more").click()
    folded = letter("show-less")
    assert not folded["open"] and folded["clipped"] and folded["more"] == "Read all" and folded["expanded"] == "false" and folded["scrollTop"] == 0 and folded["content"] > folded["height"], folded
    page.click('[data-dashboard-tab="logs"]')
    assert page.locator("#dashboard-panel-logs").is_visible() and page.locator("#dashboard-panel-updates").is_hidden()
    page.click('[data-dashboard-tab="updates"]')
    page.wait_for_function(QUIET)  # the subtab re-reads the status; the same text keeps its nodes
    page.evaluate(FRAMES)
    subtabs = letter("subtabs")
    assert subtabs["more"] == "Read all" and subtabs["clipped"], subtabs

    # 5. A short text saved the same way offers no button.
    saved_while_away(short)
    shot("03-short-returned")
    back = letter("short-returned")
    assert back["more"] is None and not back["clipped"] and back["expanded"] == "false" and back["content"] <= back["height"] + 1, back

    # 6. A narrower window (or interface size) folds some of it: Read all comes, and goes at the owner's width again.
    # A phone's column folds it. There a Dashboard brought back by the sidebar may give its page up for its list (each
    # showing resets the open page, dashboard.js onPageShown; only a row pressed in the visit keeps it); the owner then
    # opens Updates from the list. Either way the letter is read on Updates.
    page.set_viewport_size({"width": 320, "height": OWNER_WINDOW["height"]})
    page.evaluate(FRAMES)
    if not page.locator("#dashboard-panel-updates").is_visible():
        page.click('[data-dashboard-tab="updates"]')
        page.wait_for_selector("#dashboard-panel-updates", state="visible")
        page.evaluate(FRAMES)
    shot("04-short-narrow")
    narrow = letter("short-narrow")
    assert narrow["more"] == "Read all" and narrow["clipped"] and narrow["expanded"] == "false" and narrow["content"] > narrow["height"], narrow
    page.set_viewport_size(OWNER_WINDOW)
    page.evaluate(FRAMES)
    owner_width = letter("short-owner-width")
    assert owner_width["more"] is None and not owner_width["clipped"], owner_width

    # 6b. Column resize WITHOUT viewport resize re-measures data-fold-clipped and Read all in both directions.
    page.evaluate("() => { window.__resizes = 0; window.addEventListener('resize', () => { window.__resizes += 1; }); }")
    page.evaluate("() => { document.querySelector('#updates-status-card').style.maxWidth = '200px'; }")
    page.evaluate(FRAMES)
    col_narrow = letter("column-narrow")
    assert page.evaluate("window.__resizes") == 0 and col_narrow["more"] == "Read all" and col_narrow["clipped"], col_narrow
    page.evaluate("() => { document.querySelector('#updates-status-card').style.maxWidth = ''; }")
    page.evaluate(FRAMES)
    col_wide = letter("column-wide")
    assert page.evaluate("window.__resizes") == 0 and col_wide["more"] is None and not col_wide["clipped"], col_wide

    # 6c. The same column reflow can fold away a link the keyboard holds. It hands its focus to Read all, in place (the
    # page keeps its scroll), so Enter opens the text instead of following a link nobody can see; opening gives the
    # authored order back. The window is short and scrolled so that Read all lies below the page's fold: a plain focus
    # would scroll to it.
    tab_key = "Alt+Tab" if engine == "webkit" else "Tab"
    opening_link = '#updates-letter-body a[href="https://example.com/opening"]'
    reflow_link = '#updates-letter-body a[href="https://example.com/reflow"]'
    reflow_md = "\n\n".join([
        "A short [opening link](https://example.com/opening) line.",
        " ".join(f"reflow{i:02d}" for i in range(1, 41)),
        "Then the [Reflowed link](https://example.com/reflow) and a few more words after it.",
        *(f"Closing paragraph {i} keeps the text longer than its folded height." for i in range(1, 5)),
    ])
    current["status"] = _status(large, {**_letter(large, "ready"), "text": reflow_md})
    sockets[-1].send(SAVED)
    page.wait_for_function(f"document.querySelector('{reflow_link}') !== null")
    page.set_viewport_size({"width": OWNER_WINDOW["width"], "height": 360})
    page.add_style_tag(content="*, *::before, *::after { overflow-anchor: none !important; }")
    page.evaluate(FRAMES)
    # The page's own scroller: the nearest ancestor that scrolls, else the document.
    outer_of = """(from) => {
        for (let n = from.parentElement; n; n = n.parentElement) {
            if (/(auto|scroll)/.test(getComputedStyle(n).overflowY) && n.scrollHeight > n.clientHeight + 1) return n;
        }
        return document.scrollingElement;
    }"""
    reflow_state = """() => {
        const body = document.querySelector('#updates-letter-body'), link = body.querySelector('a[href="https://example.com/reflow"]');
        const more = document.querySelector('#updates-letter-more'), end = body.getBoundingClientRect().bottom;
        const outer = (__OUTER__)(body);
        const view = outer === document.scrollingElement ? {top: 0, bottom: innerHeight} : outer.getBoundingClientRect();
        const active = document.activeElement, rect = link.getBoundingClientRect();
        return {clipped: body.hasAttribute('data-fold-clipped'), more: more.hidden ? null : more.textContent,
                linkHidden: rect.top >= end - 1, linkBelow: Math.round(rect.top - end), linkInView: rect.top >= view.top && rect.bottom <= view.bottom,
                moreBelowView: more.getBoundingClientRect().top >= view.bottom, stop: link.hasAttribute('data-fold-stop'),
                tabindex: link.getAttribute('tabindex'), active: active.id || active.getAttribute('href') || active.tagName,
                outerScrolls: outer.scrollHeight > outer.clientHeight + 1, scroll: outer.scrollTop, windowScroll: scrollY,
                clicks: window.__linkClicks || 0};
    }""".replace("__OUTER__", outer_of)
    narrow = "() => { document.querySelector('#updates-status-card').style.maxWidth = '200px'; }"
    widen = "() => { document.querySelector('#updates-status-card').style.maxWidth = ''; }"
    page.evaluate("""() => {
        window.__linkClicks = 0;
        document.querySelector('#updates-letter-body a[href="https://example.com/reflow"]').addEventListener('click', (event) => {
            window.__linkClicks += 1; event.preventDefault(); event.stopPropagation();
        }, true);
    }""")
    # A link the reflow leaves in sight keeps the keyboard: only a control newly folded away hands its focus over.
    page.locator(opening_link).evaluate("link => link.focus({preventScroll: true})")
    page.evaluate(narrow)
    page.wait_for_function(f"document.querySelector('{reflow_link}').hasAttribute('data-fold-stop')")
    page.evaluate(FRAMES)
    kept = page.evaluate(reflow_state)
    assert kept["linkHidden"] and kept["stop"] and kept["active"] == "https://example.com/opening", ("a link still in sight keeps focus", kept)
    page.evaluate(widen)
    page.wait_for_function(f"!document.querySelector('{reflow_link}').hasAttribute('data-fold-stop')")
    page.evaluate(FRAMES)
    # The keyboard reaches the reflow link in order; the page is then scrolled to leave it just inside the visible
    # bottom edge, with Read all out of view below it.
    page.keyboard.press(tab_key)
    page.evaluate("""() => {
        const link = document.querySelector('#updates-letter-body a[href="https://example.com/reflow"]');
        link.scrollIntoView({block: 'end'});
        (__OUTER__)(link).scrollTop += 2;
    }""".replace("__OUTER__", outer_of))
    wide_link = page.evaluate(reflow_state)
    print(f"UPDATE_DESCRIPTION_REFLOW {engine} wide {json.dumps(wide_link)}")
    assert (wide_link["clipped"] and wide_link["more"] == "Read all" and not wide_link["linkHidden"] and wide_link["linkInView"]
            and wide_link["moreBelowView"] and wide_link["outerScrolls"] and not wide_link["stop"] and wide_link["tabindex"] is None
            and wide_link["active"] == "https://example.com/reflow"), wide_link
    page.evaluate(narrow)
    page.wait_for_function(f"document.querySelector('{reflow_link}').hasAttribute('data-fold-stop')")
    page.evaluate(FRAMES)
    folded_link = page.evaluate(reflow_state)
    print(f"UPDATE_DESCRIPTION_REFLOW {engine} narrow {json.dumps(folded_link)}")
    assert folded_link["linkHidden"] and folded_link["linkBelow"] > 100 and folded_link["stop"] and folded_link["tabindex"] == "-1", folded_link
    assert folded_link["active"] == "updates-letter-more", ("focus left the folded-away link for Read all", folded_link)
    assert (folded_link["scroll"], folded_link["windowScroll"]) == (wide_link["scroll"], wide_link["windowScroll"]), \
        ("Read all took focus without scrolling the page", wide_link, folded_link)
    page.evaluate("document.querySelector('#updates-letter-more').scrollIntoView({block: 'center'})")
    shot("06-reflow-focus-on-read-all")
    page.keyboard.press("Enter")
    opened_link = page.evaluate(reflow_state)
    assert opened_link["clicks"] == 0, ("Enter followed the link nobody could see", opened_link)
    assert (opened_link["more"] == "Show less" and not opened_link["clipped"] and not opened_link["stop"]
            and opened_link["tabindex"] is None and opened_link["active"] == "updates-letter-more"), opened_link
    page.keyboard.press("Enter")
    page.evaluate(widen)
    page.set_viewport_size(OWNER_WINDOW)
    page.evaluate(FRAMES)

    # 7. On a phone the Dashboard's list stands in place of its page. A long description saved while the list shows
    # is measured once the owner opens Updates from the list: pressing the row that is already chosen changes no tab
    # (dashboard.js openLevel), so the body's own size is the door, and Read all is offered.
    page.set_viewport_size({"width": 320, "height": OWNER_WINDOW["height"]})
    page.evaluate(FRAMES)
    if page.locator("#dashboard-panel-updates").is_visible():
        page.get_by_role("button", name="Back to Dashboard", exact=True).click()
        page.wait_for_selector("#dashboard-panel-updates", state="hidden")
    current["status"] = _status(large, {**_letter(large, "ready"), "text": large["text"]})
    sockets[-1].send(SAVED)
    shows(large["text"])
    page.evaluate(FRAMES)
    assert page.evaluate("document.querySelector('#updates-letter-body').clientHeight") == 0, "rendered behind the list"
    page.click('[data-dashboard-tab="updates"]')
    page.wait_for_selector("#dashboard-panel-updates", state="visible")
    page.evaluate(FRAMES)
    shot("05-long-from-list")
    from_list = letter("long-from-list")
    assert from_list["more"] == "Read all" and from_list["clipped"] and from_list["expanded"] == "false" and from_list["content"] > from_list["height"] > 0, from_list

    # 8. Rich folded preview at owner's width: visible & straddling blocks stay interactive/selectable,
    #    full text (including below the fold) stays accessible without inert holes, fully out-of-view
    #    fragments are skipped in Tab order via data-fold-stop/tabindex="-1" with scrollTop === 0,
    #    growing a child above a link inside the same clamped height reclassifies it, opening restores
    #    keyboard stops and scroller tabindex, and keyboard Enter refold keeps focus on the toggle.
    page.set_viewport_size(OWNER_WINDOW)
    page.evaluate(FRAMES)
    wide_code_line = " ".join(f"folded_wide_code_{i:02d}" for i in range(1, 16))
    rich_md = "\n\n".join([
        "Read [Top link](https://example.com/top) here.",
        "Media host paragraph above the link.",
        "Check [Shift link](https://example.com/shift) mid-preview.",
        "\n".join([
            "| Col A | Col B | Col C | Col D | Col E | Col F | Col G | Col H |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
            "| [Table visible](https://example.com/tvis) | AlphaLong01 | BetaLong02 | GammaLong03 | DeltaLong04 | EpsilonLong05 | ZetaLong06 | EtaLong07 |",
            *(f"| Row {i} | AlphaLong0{i} | BetaLong0{i} | GammaLong0{i} | DeltaLong0{i} | EpsilonLong0{i} | ZetaLong0{i} | EtaLong0{i} |" for i in range(2, 7)),
            "| [Table hidden](https://example.com/thid) | AlphaLong07 | BetaLong07 | GammaLong07 | DeltaLong07 | EpsilonLong07 | ZetaLong07 | EtaLong07 |",
        ]),
        "Tail paragraph with [Hidden link](https://example.com/hidden).",
        "```text\nfolded code block below the edge\n```",
        f"```text\n{wide_code_line}\n```",
        "| Tail A | Tail B | Tail C | Tail D | Tail E | Tail F | Tail G | Tail H |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| [Tail table link](https://example.com/ttail) | TailBeta02 | TailGamma03 | TailDelta04 | TailEpsilon05 | TailZeta06 | TailEta07 | TailTheta08 |",
        "Final line below the fold stays accessible.",
    ])
    current["status"] = _status(large, {**_letter(large, "ready"), "text": rich_md})
    sockets[-1].send(SAVED)
    page.wait_for_function('document.querySelector(\'#updates-letter-body a[href="https://example.com/ttail"]\') !== null')
    page.evaluate(FRAMES)
    rich_state = """() => {
        const b = document.querySelector('#updates-letter-body');
        const tables = b.querySelectorAll('.md-table-wrap'), pres = b.querySelectorAll('pre');
        const nodes = {
            top: b.querySelector('a[href="https://example.com/top"]'),
            shift: b.querySelector('a[href="https://example.com/shift"]'),
            straddleTable: tables[0],
            tableVis: b.querySelector('a[href="https://example.com/tvis"]'),
            tableHid: b.querySelector('a[href="https://example.com/thid"]'),
            hidden: b.querySelector('a[href="https://example.com/hidden"]'),
            shortPre: pres[0], widePre: pres[1], tailTable: tables[1],
            tailTableLink: b.querySelector('a[href="https://example.com/ttail"]'),
        };
        return {
            bodyInert: b.inert,
            inertCount: b.querySelectorAll('[inert], [data-fold-inert]').length,
            stopped: Object.entries(nodes).filter(([, el]) => el.hasAttribute('data-fold-stop')).map(([k]) => k),
            tabs: Object.fromEntries(Object.entries(nodes).map(([k, el]) => [k, el.getAttribute('tabindex')])),
        };
    }"""
    closed = page.evaluate(rich_state)
    assert not closed["bodyInert"] and closed["inertCount"] == 0
    assert closed["stopped"] == ["tableHid", "hidden", "shortPre", "widePre", "tailTable", "tailTableLink"]
    assert closed["tabs"] == {
        "top": None, "shift": None, "straddleTable": "0", "tableVis": None,
        "tableHid": "-1", "hidden": "-1", "shortPre": "-1", "widePre": "-1", "tailTable": "-1", "tailTableLink": "-1",
    }
    # Both visible straddling text and off-fold final text remain selectable/accessible (no inert holes);
    # sequential Tab skips only stopped off-fold fragments and never scrolls the closed preview.
    selected = page.evaluate("""() => {
        const pick = (el) => {
            const range = document.createRange();
            range.selectNodeContents(el);
            getSelection().removeAllRanges();
            getSelection().addRange(range);
            return getSelection().toString();
        };
        const cell = document.querySelector('#updates-letter-body .md-table-wrap td');
        const finalLine = [...document.querySelectorAll('#updates-letter-body > p')].at(-1);
        return { visible: pick(cell), finalLine: pick(finalLine), finalInert: finalLine.inert };
    }""")
    assert "Table visible" in selected["visible"]
    assert selected["finalLine"] == "Final line below the fold stays accessible." and selected["finalInert"] is False
    page.locator('#updates-letter-body a[href="https://example.com/top"]').focus()
    for expected in (
        "el => el?.getAttribute('href') === 'https://example.com/shift'",
        "el => el?.classList.contains('md-table-wrap')",
        "el => el?.getAttribute('href') === 'https://example.com/tvis'",
        "el => el?.id === 'updates-letter-more'",
    ):
        page.keyboard.press(tab_key)
        assert page.evaluate(f"({expected})(document.activeElement)"), expected
    assert page.evaluate("document.querySelector('#updates-letter-body').scrollTop") == 0

    # Growing an existing child above [Shift link] reclassifies it even though the clamped height stays identical.
    clamped_h = page.evaluate("document.querySelector('#updates-letter-body').clientHeight")
    page.evaluate("""() => {
        const media = document.createElement('span');
        media.style.display = 'block';
        media.style.height = '140px';
        document.querySelectorAll('#updates-letter-body > p')[1].appendChild(media);
    }""")
    page.evaluate(FRAMES)
    assert page.evaluate("document.querySelector('#updates-letter-body').clientHeight") == clamped_h
    shifted = page.evaluate(rich_state)
    assert shifted["inertCount"] == 0 and "shift" in shifted["stopped"] and shifted["tabs"]["shift"] == "-1"

    # Native pointer click opens all fragments and restores original/scroller tabindex; sequential Tab reaches
    # previously stopped links and scrollers, and keyboard Enter on focused Show less refolds and keeps focus.
    page.locator("#updates-letter-more").click()
    page.evaluate(FRAMES)
    opened_rich = letter("rich-open")
    assert opened_rich["open"] and not opened_rich["clipped"] and opened_rich["expanded"] == "true", opened_rich
    opened = page.evaluate(rich_state)
    assert opened["inertCount"] == 0 and opened["stopped"] == []
    assert opened["tabs"] == {
        "top": None, "shift": None, "straddleTable": "0", "tableVis": None,
        "tableHid": None, "hidden": None, "shortPre": None, "widePre": "0", "tailTable": "0", "tailTableLink": None,
    }
    page.locator('#updates-letter-body a[href="https://example.com/tvis"]').focus()
    for expected in (
        "el => el?.getAttribute('href') === 'https://example.com/thid'",
        "el => el?.getAttribute('href') === 'https://example.com/hidden'",
        "el => el?.tagName === 'PRE' && el.textContent.includes('folded_wide_code_01')",
        "el => el?.classList.contains('md-table-wrap') && el.textContent.includes('Tail table link')",
        "el => el?.getAttribute('href') === 'https://example.com/ttail'",
        "el => el?.id === 'updates-letter-more'",
    ):
        page.keyboard.press(tab_key)
        assert page.evaluate(f"({expected})(document.activeElement)"), expected
    assert page.locator("#updates-letter-body > p").last.is_visible()
    page.locator("#updates-letter-more").focus()
    page.keyboard.press("Enter")
    refolded_rich = letter("rich-refold")
    assert not refolded_rich["open"] and refolded_rich["clipped"] and refolded_rich["expanded"] == "false" and refolded_rich["scrollTop"] == 0, refolded_rich
    assert page.evaluate("document.activeElement === document.querySelector('#updates-letter-more')")
    refolded = page.evaluate(rich_state)
    assert refolded["inertCount"] == 0 and {"hidden", "widePre", "tailTable", "tailTableLink"} <= set(refolded["stopped"])
    assert all(refolded["tabs"][k] == "-1" for k in ("hidden", "widePre", "tailTable", "tailTableLink"))

    # 9. Recovery vertical scrollers (#updates-commits and #updates-official-tags) track shared scroll fades.
    scroller_state = """sel => {
        const el = document.querySelector(sel);
        return {
            fadeClass: el.classList.contains('scroll-fade-y'),
            overflows: el.scrollHeight > el.clientHeight + 1,
            above: el.hasAttribute('data-scroll-above'),
            below: el.hasAttribute('data-scroll-below'),
            tabindex: el.getAttribute('tabindex'),
            role: el.getAttribute('role'),
            label: el.getAttribute('aria-label'),
        };
    }"""
    page.locator("details.updates-recovery > summary").click()
    page.wait_for_function("document.querySelectorAll('#updates-commits .updates-restore-row').length === 20")
    page.evaluate(FRAMES)
    commits_short = page.evaluate(scroller_state, "#updates-commits")
    assert commits_short["fadeClass"] and not commits_short["overflows"] and not commits_short["above"] and not commits_short["below"], commits_short
    page.locator("#updates-commits-more").click()
    page.evaluate(FRAMES)
    commits_top = page.evaluate(scroller_state, "#updates-commits")
    assert commits_top["overflows"] and not commits_top["above"] and commits_top["below"], commits_top
    page.evaluate("() => { const el = document.querySelector('#updates-commits'); el.scrollTop = Math.floor((el.scrollHeight - el.clientHeight) / 2); }")
    page.evaluate(FRAMES)
    assert page.evaluate(scroller_state, "#updates-commits")["above"] and page.evaluate(scroller_state, "#updates-commits")["below"]
    page.evaluate("() => { const el = document.querySelector('#updates-commits'); el.scrollTop = el.scrollHeight; }")
    page.evaluate(FRAMES)
    commits_end = page.evaluate(scroller_state, "#updates-commits")
    assert commits_end["above"] and not commits_end["below"], commits_end
    page.locator("#updates-commits-more").click()
    page.evaluate(FRAMES)
    commits_collapsed = page.evaluate(scroller_state, "#updates-commits")
    assert not commits_collapsed["overflows"] and not commits_collapsed["above"] and not commits_collapsed["below"], commits_collapsed

    tags_top = page.evaluate(scroller_state, "#updates-official-tags")
    assert (tags_top["fadeClass"] and tags_top["overflows"] and not tags_top["above"] and tags_top["below"]
            and tags_top["tabindex"] == "0" and tags_top["role"] == "region" and tags_top["label"] == "Official releases"), tags_top
    page.evaluate("() => { const el = document.querySelector('#updates-official-tags'); el.scrollTop = Math.floor((el.scrollHeight - el.clientHeight) / 2); }")
    page.evaluate(FRAMES)
    assert page.evaluate(scroller_state, "#updates-official-tags")["above"] and page.evaluate(scroller_state, "#updates-official-tags")["below"]
    page.evaluate("() => { const el = document.querySelector('#updates-official-tags'); el.scrollTop = el.scrollHeight; }")
    page.evaluate(FRAMES)
    tags_end = page.evaluate(scroller_state, "#updates-official-tags")
    assert tags_end["above"] and not tags_end["below"], tags_end
    page.locator("#btn-update-check").click()
    page.wait_for_function("document.querySelectorAll('#updates-official-tags .updates-restore-row').length === 2")
    page.evaluate(FRAMES)
    tags_short = page.evaluate(scroller_state, "#updates-official-tags")
    assert (not tags_short["overflows"] and not tags_short["above"] and not tags_short["below"]
            and tags_short["tabindex"] is None and tags_short["role"] is None and tags_short["label"] is None), tags_short


@pytest.mark.parametrize("channel", ["stable", "qa", "development"])
def test_applied_update_button_admits_retained_range(subscription_ui, door, tmp_path, channel):
    """Real SPA button → gateway → admitted task → its save, on a merged install after a level check: the serving
    merge holds the official target, so the checked pair names nothing incoming and the section's action is Write
    for the retained material. Older prose reads "Earlier update"; the text saved for the material reads neutrally
    until the next check refreshes its ancestry, with Rewrite in Details; with no text, Details name the range and
    no offer."""
    from ouroboros import update_letter as ul
    from tests.test_update_description import TARGET, NEWER, _request, _finish

    ui = subscription_ui
    merge = "d" * 40
    recent = {"base_sha": TARGET, "target_sha": NEWER, "update_channel": channel,
              "target_ref": {"development": "managed/ouroboros", "qa": "managed/ouroboros-stable",
                             "stable": "managed/main"}[channel]}
    # What the level check recorded: the pair M..N and, for the older text it showed, that its target is inside M.
    level = {"checked_key": {**recent, "base_sha": merge}, "material": {"key": recent, "text_bytes": 123},
             "checked_running_sha": merge, "target_in_running": True, "target_in_for": TARGET}
    # The older text's own key names the Stable line: with nothing on offer it reads on every channel.
    _offer(door.root, state="ready", text="Older update: widgets and sharing.", revision=23, **level)
    status = {**_status(FIXTURE["small"], {}), "available": False, "check_ok": True,
              "current_sha": merge, "running_sha": merge, "latest_sha": "", "checked_target_sha": NEWER,
              "current_version": "7.11.1-alpha.0", "update_channel": channel, "target_ref": recent["target_ref"]}
    calls, sockets = [], []

    def respond(route):
        path = urlparse(route.request.url).path
        if path == "/api/update/description":
            posted = json.loads(route.request.post_data)
            calls.append(posted)
            response = door.client.post(path, json=posted)
            route.fulfill(status=response.status_code, content_type="application/json", body=response.text)
        else:
            projected = ul.project_letter_for_panel(status, drive_root=door.root)
            route.fulfill(content_type="application/json", body=json.dumps({**status, "letter": projected}))

    def connect(socket):
        sockets.append(socket)
        _open_serving_socket(socket)

    def saved_shows(text):  # the server's own frame after a save; the status read brings the text
        sockets[-1].send(json.dumps({"type": "update_progress_changed"}))
        page.wait_for_function("t => document.querySelector('#updates-letter-body').textContent.includes(t)", arg=text)

    page = ui["new_page"](viewport={"width": 1422, "height": 1058}, color_scheme="dark")
    page.route_web_socket("**/ws", connect)
    page.route("**/api/update/status", respond)
    page.route("**/api/update/check", respond)
    page.route("**/api/update/description", respond)
    page.goto(ui["url"] + "/")
    page.click('[data-nav-page="dashboard"]')
    page.click('[data-dashboard-tab="updates"]')
    button, label, note = (page.locator(f"#updates-letter-{part}") for part in ("action", "label", "note"))
    provenance = page.locator("#updates-letter-provenance")
    button.wait_for()
    assert button.inner_text() == "Write description"
    assert label.inner_text() == "Earlier update"
    assert note.inner_text() == f"This description covers an earlier update ({BASE[:8]} → {TARGET[:8]})."
    assert "Older update" in page.locator("#updates-letter-body").inner_text()
    output = diagnostic_directory(tmp_path, "update-range", publish=True)
    page.screenshot(path=str(output / f"{channel}-retained.png"))
    assert door.pending == [] and calls == []
    button.click()
    # The headline's own action checks, so while the request writes the section adds no second check.
    page.wait_for_function("document.querySelector('#updates-letter-action').hidden")
    assert calls == [{"mode": "write", "base_sha": TARGET, "target_sha": NEWER}]
    [task] = door.pending
    assert task["metadata"]["update_description"]["key"] == recent
    assert f"{TARGET}..{NEWER}" in task["text"]
    assert ul.read_record(door.root)["text"] == "Older update: widgets and sharing."
    # The requested task saves the retained range; until the next check its ancestry still describes the older
    # text, so the heading is neutral, no note calls it earlier and Rewrite names its own range.
    saved = ul.save_description("What this update brings: a calmer Updates panel.", TARGET, NEWER, 23,
                                author={"task_id": task["id"], "model": "test"}, drive_root=door.root)
    assert saved["outcome"] == "saved"
    _finish(door.root, task["id"], "completed")
    saved_shows("a calmer Updates panel")
    page.wait_for_function("!document.querySelector('#updates-letter-rewrite').hidden")
    assert label.inner_text() == "What's new" and note.is_hidden() and button.is_hidden()
    assert f"Changes {TARGET[:8]} → {NEWER[:8]}." in provenance.text_content()
    page.screenshot(path=str(output / f"{channel}-saved.png"))
    # The public API still lets an owner intentionally rephrase the saved text.
    rephrase = _request(door, mode="rewrite", base=TARGET, target=NEWER)
    assert rephrase.status_code == 200
    _finish(door.root, rephrase.json()["task_id"], "completed")
    # With no text at all, Write still names the retained range and Details name it without claiming an offer.
    _offer(door.root, **level)
    sockets[-1].send(json.dumps({"type": "update_progress_changed"}))
    page.wait_for_function("document.querySelector('#updates-letter-action').textContent === 'Write description'")
    assert label.inner_text() == "What's new" and note.inner_text() == "No description of this update yet."
    assert provenance.text_content() == f"Changes {TARGET[:8]} → {NEWER[:8]}."
    page.screenshot(path=str(output / f"{channel}-letterless.png"))


@pytest.mark.parametrize("ws_first", [True, False])
@pytest.mark.parametrize("saved", [True, False])
def test_late_failed_check_keeps_the_writer_or_text_read_through_ws(subscription_ui, door, monkeypatch,
                                                                 ws_first, saved):
    """The two HTTP/WS orderings through the real gateway: a failed check's old payload cannot roll back
    another window's admitted writer or saved text. The reconciliation read may itself be unavailable. No check
    recorded this offer, so the section's action is Check and describe (one recorded is Describe this update)."""
    from ouroboros import update_letter as ul
    from tests.test_update_description import _describe, _request

    _offer(door.root, checked_key=None)
    _checked(monkeypatch)
    ui, held, sockets, posts = subscription_ui, [], [], []
    fail_status = False

    def status(route):
        if fail_status:
            route.fulfill(status=503, content_type="application/json", body='{"error":"status unavailable"}')
        else:
            response = door.client.get("/api/update/status")
            route.fulfill(status=response.status_code, content_type="application/json", body=response.content)

    def describe(route):
        posts.append(route.request.post_data_json)
        _checked(monkeypatch, check_ok=False)
        held.append((route, _describe(door)))
        _checked(monkeypatch)

    def connect(socket):
        sockets.append(socket)
        _open_serving_socket(socket)

    page = ui["new_page"](viewport={"width": 1044, "height": 653})
    page.route_web_socket("**/ws", connect)
    page.route("**/api/update/status", status)
    page.route("**/api/update/description", describe)
    page.goto(ui["url"] + "/")
    page.click('[data-nav-page="dashboard"]')
    page.click('[data-dashboard-tab="updates"]')
    page.locator("#updates-letter-action").click()
    page.wait_for_function("document.querySelector('#updates-letter-action').textContent === 'Checking…'")
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(50)
    assert len(held) == 1
    route, answer = held.pop()
    failed = answer.json()
    assert failed["status"] == "check_failed" and failed["checked_key"] is None
    assert failed["update"]["check_ok"] is False

    def newer():
        task_id = _request(door, mode="write").json()["task_id"]
        if saved:
            assert ul.save_description("The newer saved description.", BASE, TARGET, 0,
                author={"task_id": task_id, "model": "test"}, drive_root=door.root)["outcome"] == "saved"
        sockets[-1].send(json.dumps({"type": "update_progress_changed"}))
        page.wait_for_selector(f'#updates-letter-task [data-open-task="{task_id}"]')
        if saved:
            page.wait_for_function("document.querySelector('#updates-letter-body').textContent.includes('newer saved')")
        return task_id

    if ws_first:
        task_id = newer()
    fail_status = True
    route.fulfill(status=answer.status_code, content_type="application/json", body=answer.content)
    page.wait_for_function("document.querySelector('#updates-letter-action').textContent !== 'Checking…'")
    if not ws_first:
        fail_status = False
        task_id = newer()
    assert page.locator(f'#updates-letter-task [data-open-task="{task_id}"]').is_visible()
    assert task_id in page.locator("#updates-letter-note").inner_text()
    assert page.locator("#updates-letter-body").text_content().strip() == (
        "The newer saved description." if saved else "")
    assert "Last check failed" in page.locator("#updates-letter-error").text_content()
    assert len(door.pending) == 1 and posts == [{"mode": "latest"}]


@pytest.mark.parametrize("read_failure", ["http_503", "unreadable_200", "empty_object", "letter_record"])
@pytest.mark.parametrize(("outcome", "newer_first"), [
    ("queued", False), ("writing", False), ("current", False), ("queued", True), ("current", True)])
def test_confirmed_description_reply_survives_a_failed_passive_read(subscription_ui, door, monkeypatch, outcome,
                                                                 newer_first, read_failure):
    """An admission receipt of Describe this update is still known when its following GET fails. The receipt opens
    the actual task without claiming it is running; task_done can reconcile it even without a prior status. `current`
    is the press whose view is behind: another window's writer saved this very range's text first."""
    from ouroboros import update_letter as ul
    from tests.test_update_description import NEWER, _describe_offer, _finish, _read_only, _request

    target = NEWER
    # The newer offer's check judged the described target inside its whole range, though not on its first-parent line
    # (a merged side branch): the same package grew. The press reads that recorded judgement without Git.
    grown = {
        "range_witness": {"base_sha": BASE, "target_sha": NEWER, "inside": {TARGET: True}},
        "qualification": {"base_sha": BASE, "target_sha": NEWER, "landed_over_review": [],
                          "commits": [{"sha": NEWER, "subject": "merge the earlier update"}]}}
    _offer(door.root, state="ready", text="The saved description.", revision=1, checked_key=_key(BASE, target),
           request={"task_id": "ended-writer", "mode": "write", "key": _key(), "revision_at_request": 0}, **grown)
    _finish(door.root, "ended-writer", "completed")
    reads = _read_only(monkeypatch, _checked(monkeypatch, target=target))
    ui, sockets, receipts, posts, held = subscription_ui, [], [], [], []
    fail_status = False

    def with_unread_letter(call, *args, **kwargs):
        path, read = ul.record_path(door.root), Path.read_text

        def read_file(target, *read_args, **read_kwargs):
            if target == path:
                raise PermissionError("letter unavailable on this status read")
            return read(target, *read_args, **read_kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(Path, "read_text", read_file)
            return call(*args, **kwargs)

    def status(route):
        if fail_status and read_failure != "letter_record":
            bodies = {"http_503": '{"error":"status unavailable"}', "unreadable_200": '{"letter":', "empty_object": '{}'}
            route.fulfill(status=503 if read_failure == "http_503" else 200, content_type="application/json",
                          body=bodies[read_failure])
        else:
            response = (with_unread_letter(door.client.get, "/api/update/status") if fail_status
                        else door.client.get("/api/update/status"))
            if fail_status:
                assert response.status_code == 200 and response.json()["letter_unavailable"] is True
                assert response.json()["available"] and response.json()["safe_to_apply"]
            route.fulfill(status=response.status_code, content_type="application/json", body=response.content)

    def describe(route):
        posts.append(route.request.post_data_json)
        if outcome == "writing":  # another window wins admission before this press
            assert _request(door, mode="rewrite").status_code == 200
        if outcome == "current":  # another window's text of this very range was saved before this press
            assert ul.save_description("The saved description.", BASE, NEWER, 1, author={"task_id": "other-writer",
                                       "model": "test"}, drive_root=door.root)["outcome"] == "saved"
        if read_failure == "letter_record":
            project = ul.project_letter_for_panel

            with monkeypatch.context() as fault:
                fault.setattr(ul, "project_letter_for_panel", partial(with_unread_letter, project))
                response = _describe_offer(door, _key(BASE, target))
            assert response.json()["update"]["letter_unavailable"]
        else:
            response = _describe_offer(door, _key(BASE, target))
        receipts.append(response.json())
        held.append((route, response))

    def connect(socket):
        sockets.append(socket)
        _open_serving_socket(socket)

    page = ui["new_page"](viewport={"width": 1044, "height": 653})
    page.route_web_socket("**/ws", connect)
    page.route("**/api/update/status", status)
    page.route("**/api/update/description", describe)
    page.goto(ui["url"] + "/")
    page.click('[data-nav-page="dashboard"]')
    page.click('[data-dashboard-tab="updates"]')
    body = page.locator("#updates-letter-body")
    body.wait_for()
    assert body.inner_text() == "The saved description."
    page.locator("#updates-letter-action").click()
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(50)
    assert len(held) == 1
    route, response = held.pop()
    if newer_first:
        key = receipts[0]["key"]
        assert ul.save_description("Newer text already observed through WS.", key["base_sha"], key["target_sha"],
            2 if outcome == "current" else 1,
            author={"task_id": receipts[0].get("task_id", "other-writer"), "model": "test"},
            drive_root=door.root)["outcome"] == "saved"
        sockets[-1].send(json.dumps({"type": "update_progress_changed"}))
        page.wait_for_function("document.querySelector('#updates-letter-body').textContent.includes('already observed')")
    fail_status = True
    route.fulfill(status=response.status_code, content_type="application/json", body=response.content)
    page.wait_for_function("document.querySelector('#updates-letter-note').textContent.includes('Current status could not be refreshed')")
    assert receipts[0]["status"] == outcome
    assert receipts[0]["checked_key"] == _key(BASE, target)
    # The other window's Rewrite still owns A..B; this press did not turn that writer into A..C.
    assert receipts[0]["key"] == _key(BASE, TARGET if outcome == "writing" else target)
    assert "Could not check" not in page.locator("#updates-summary").inner_text()
    assert "unknown" not in page.locator("#updates-letter-note").inner_text()
    assert page.locator("#updates-letter-rewrite").is_hidden()
    if outcome == "queued" and not newer_first:
        # This press's own admission replaces the earlier text; the unread status does not bring it back.
        assert body.is_hidden() and page.locator("#updates-letter-meta").is_hidden()
    else:
        # The last observation stays: an exact text, a newer one read meanwhile, or the earlier text that another
        # window's writer of its own range rewrites (the press under way hid it only while it ran).
        assert body.is_visible()
        assert body.inner_text() == (
            "Newer text already observed through WS." if newer_first else "The saved description.")
        assert page.locator("#updates-letter-label").inner_text() == "Saved description"
    primary = page.locator("#btn-update-primary")
    only_letter_failed = read_failure == "letter_record"
    assert page.locator("#btn-update-replace").is_disabled() == (not only_letter_failed)
    if only_letter_failed:
        assert primary.get_attribute("data-action") == "update" and primary.is_enabled()
    else:  # an unread status offers the check that writes nothing, whatever the receipt says
        assert primary.get_attribute("data-action") == "check"
    check = page.locator("#btn-update-check") if only_letter_failed else primary
    assert check.inner_text().startswith("Check") and "describe" not in check.inner_text() and check.is_enabled()
    asked = [{"mode": "offer", **_key(BASE, target)}]
    if outcome == "current":
        assert page.locator("#updates-letter-task [data-open-task]").count() == 0
    else:
        task_id = receipts[0]["task_id"]
        assert page.locator(f'#updates-letter-task [data-open-task="{task_id}"]').is_visible()
        if outcome == "queued" and not newer_first:
            assert "is writing" not in page.locator("#updates-letter-note").inner_text(), "receipt is not a liveness fact"
            if read_failure == "empty_object":
                page.route("**/api/update/check", lambda r: r.fulfill(json={}), times=1)
                with page.expect_request(lambda req: urlparse(req.url).path == "/api/update/check" and req.method == "POST"):
                    check.click()
                page.wait_for_function("document.querySelector('#btn-update-primary').dataset.action === 'check'"
                                       " && !document.querySelector('#btn-update-primary').disabled")
                assert page.locator(f'#updates-letter-task [data-open-task="{task_id}"]').is_visible()
                assert posts == asked
        key = receipts[0]["key"]
        assert ul.save_description("The finished description.", key["base_sha"], key["target_sha"], 2 if newer_first else 1,
            author={"task_id": task_id, "model": "test"}, drive_root=door.root)["outcome"] == "saved"
        _finish(door.root, task_id, "completed")
        fail_status = False
        sockets[-1].send(json.dumps({"type": "log", "data": {"type": "task_done", "task_id": task_id}}))
        page.wait_for_function("document.querySelector('#updates-letter-body').textContent.includes('finished description')")
        assert "could not be refreshed" not in page.locator("#updates-letter-note").text_content()
        action = page.locator("#updates-letter-action")  # the other window's text is the earlier range's: this one is still to ask
        assert action.inner_text() == "Update description" if outcome == "writing" else action.is_hidden()
    assert posts == asked and len(door.pending) == (0 if outcome == "current" else 1)
    assert reads and not any(reads), "nothing fetched"



def test_channel_choice_hides_the_other_description_but_keeps_its_writer(subscription_ui, door, tmp_path):
    """Real channel control/save/refresh, with backend-shaped unchecked facts for the new selection:
    old prose is not shown for the unchecked channel; the existing writer stays addressable."""
    from ouroboros import update_letter as ul
    from tests.test_update_description import _request

    ui, posts = subscription_ui, []
    channel_key = "OUROBOROS_UPDATE_CHANNEL"
    ui["settings"][channel_key] = "stable"
    _offer(door.root, state="ready", text="The saved description remains readable.", revision=1)
    task_id = _request(door, mode="rewrite").json()["task_id"]

    def settings(route):
        if route.request.method != "POST":
            route.fallback()
            return
        body = route.request.post_data_json
        posts.append(body)
        changes = {key: {"old": ui["settings"].get(key), "new": value, "token": f"{key}@1"}
                   for key, value in body.items()}
        ui["settings"].update(body)
        route.fulfill(content_type="application/json", body=json.dumps({"status": "saved", "changes": changes}))

    def status(route):
        chosen = ui["settings"][channel_key]
        data = {"managed": True, "check_ok": None, "available": chosen == "stable", "safe_to_apply": True,
                "running_sha": BASE, "current_sha": BASE, "current_version": "6.113.5",
                "update_channel": chosen, "target_ref": "managed/main" if chosen == "stable" else "managed/ouroboros",
                "latest_sha": TARGET if chosen == "stable" else "", "latest_version": "6.114.0",
                "warnings": [] if chosen == "stable" else ["official_status_requires_check"]}
        data["letter"] = ul.project_letter_for_panel(data, drive_root=door.root)
        route.fulfill(content_type="application/json", body=json.dumps(data))

    page = ui["new_page"](viewport={"width": 1044, "height": 653})
    page.route("**/api/settings", settings)
    page.route("**/api/update/status", status)
    page.goto(ui["url"] + "/")
    page.click('[data-nav-page="dashboard"]')
    page.click('[data-dashboard-tab="updates"]')
    page.locator(f'#updates-letter-task [data-open-task="{task_id}"]').wait_for()
    assert page.locator("#updates-letter-body").inner_text() == "The saved description remains readable."
    page.locator(f'[data-setting-row="{channel_key}"] [data-setting-value="development"]').click()
    page.wait_for_function("document.querySelector('#updates-summary').textContent.includes('has not been checked')")
    assert posts == [{channel_key: "development"}]
    assert page.locator("#updates-letter").is_visible()
    assert page.locator("#updates-letter-body").is_hidden()
    assert page.locator("#updates-letter-meta").is_hidden()
    assert page.locator("#updates-letter-rewrite").is_hidden()
    assert page.locator(f'#updates-letter-task [data-open-task="{task_id}"]').is_visible()
    assert f"{BASE[:8]} → {TARGET[:8]}" in page.locator("#updates-letter-note").inner_text()
    assert "selected channel has not been checked" in page.locator("#updates-letter-note").inner_text()
    assert page.locator("#btn-update-primary").inner_text() == "Check for updates"
    assert page.locator("#updates-letter-action").is_hidden() and len(door.pending) == 1
    output = diagnostic_directory(tmp_path, "update-description-channel", publish=True)
    page.screenshot(path=str(output / "unchecked-channel-keeps-writer.png"))


@pytest.mark.parametrize("mode", ["write", "rewrite"])
@pytest.mark.parametrize("read_failure", ["http_503", "unreadable_200"])
@pytest.mark.parametrize("newer_first", [False, True])
def test_named_description_keeps_admission_and_text_when_status_read_fails(subscription_ui, door, monkeypatch,
                                                                         mode, read_failure, newer_first):
    from ouroboros import update_letter as ul
    from tests.test_update_description import NEWER, _finish

    # After applying B, retained A..B still offers Write; the shown A..C text has its own Rewrite.
    _offer(door.root, state="ready", text="Saved text before the request.", revision=1, key=_key(BASE, NEWER))
    _checked(monkeypatch, base=TARGET, target=TARGET, available=False)
    ui, sockets, posts, held = subscription_ui, [], [], []
    fail_status = False

    def status(route):
        if fail_status:
            route.fulfill(status=503 if read_failure == "http_503" else 200, content_type="application/json",
                          body='{"error":"status unavailable"}' if read_failure == "http_503" else '{"letter":')
        else:
            response = door.client.get("/api/update/status")
            route.fulfill(status=response.status_code, content_type="application/json", body=response.content)

    def request(route):
        posts.append(route.request.post_data_json)
        response = door.client.post("/api/update/description", json=posts[-1])
        held.append((route, response))

    def connect(socket):
        sockets.append(socket)
        _open_serving_socket(socket)

    page = ui["new_page"](viewport={"width": 1044, "height": 653})
    page.route_web_socket("**/ws", connect)
    page.route("**/api/update/status", status)
    page.route("**/api/update/description", request)
    page.goto(ui["url"] + "/")
    page.click('[data-nav-page="dashboard"]')
    page.click('[data-dashboard-tab="updates"]')
    if mode == "rewrite":
        page.locator("#updates-letter-details summary").click()
        page.locator("#updates-letter-rewrite").click()
    else:
        page.wait_for_function("document.querySelector('#updates-letter-action')?.textContent === 'Write description'")
        assert page.locator("#updates-letter-action").inner_text() == "Write description"
        page.locator("#updates-letter-action").click()
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(50)
    assert len(held) == 1
    route, response = held.pop()
    assert response.status_code == 200, response.text
    receipt = response.json()
    task_id, key = receipt["task_id"], receipt["key"]
    assert receipt["status"] == "queued"
    if newer_first:
        assert ul.save_description("New text already seen through WS.", key["base_sha"], key["target_sha"], 1,
            author={"task_id": task_id, "model": "test"}, drive_root=door.root)["outcome"] == "saved"
        sockets[-1].send(json.dumps({"type": "update_progress_changed"}))
        page.wait_for_function("document.querySelector('#updates-letter-body').textContent.includes('already seen')")
    fail_status = True
    route.fulfill(status=200, content_type="application/json", body=response.content)
    page.wait_for_function("document.querySelector('#updates-letter-note').textContent.includes('Current status could not be refreshed')")
    assert page.locator(f'#updates-letter-task [data-open-task="{task_id}"]').is_visible()
    assert page.locator("#updates-letter-body").inner_text() == (
        "New text already seen through WS." if newer_first else "Saved text before the request.")
    assert "Could not check" not in page.locator("#updates-summary").inner_text()
    assert page.locator("#btn-update-primary").get_attribute("data-action") == "check"
    assert page.locator("#btn-update-primary").is_enabled() and page.locator("#updates-letter-rewrite").is_hidden()
    assert page.locator("#btn-update-replace").is_disabled()
    if not newer_first:
        assert "is writing" not in page.locator("#updates-letter-note").inner_text()
    assert posts == [{"mode": mode, "base_sha": BASE, "target_sha": TARGET if mode == "write" else NEWER}]
    assert len(door.pending) == 1
    _finish(door.root, task_id, "completed")
    fail_status = False
    sockets[-1].send(json.dumps({"type": "log", "data": {"type": "task_done", "task_id": task_id}}))
    page.wait_for_function("!document.querySelector('#updates-letter-note').textContent.includes('could not be refreshed')")
    assert len(door.pending) == 1 and len(posts) == 1


@pytest.mark.parametrize("mode", ["write", "rewrite"])
@pytest.mark.parametrize("read_failure", ["http_503", "unreadable_200"])
def test_named_description_says_an_unknown_outcome_when_its_answer_is_unreadable(subscription_ui, door, monkeypatch,
                                                                                    mode, read_failure):
    """A named Write/Rewrite whose answer cannot be read is an unknown outcome: the press says so, the old text
    stays, and the writer the server really admitted is neither doubled nor claimed as a refusal."""
    from tests.test_update_description import NEWER

    _offer(door.root, state="ready", text="Saved text before the request.", revision=1, key=_key(BASE, NEWER))
    _checked(monkeypatch, base=TARGET, target=TARGET, available=False)
    ui, sockets, posts, held = subscription_ui, [], [], []
    fail_status = False

    def status(route):
        if fail_status:
            route.fulfill(status=503 if read_failure == "http_503" else 200, content_type="application/json",
                          body='{"error":"status unavailable"}' if read_failure == "http_503" else '{"letter":')
        else:
            response = door.client.get("/api/update/status")
            route.fulfill(status=response.status_code, content_type="application/json", body=response.content)

    def request(route):
        posts.append(route.request.post_data_json)
        response = door.client.post("/api/update/description", json=posts[-1])
        held.append((route, response))

    def connect(socket):
        sockets.append(socket)
        _open_serving_socket(socket)

    page = ui["new_page"](viewport={"width": 1044, "height": 653})
    page.route_web_socket("**/ws", connect)
    page.route("**/api/update/status", status)
    page.route("**/api/update/description", request)
    page.goto(ui["url"] + "/")
    page.click('[data-nav-page="dashboard"]')
    page.click('[data-dashboard-tab="updates"]')
    if mode == "rewrite":
        page.locator("#updates-letter-details summary").click()
        page.locator("#updates-letter-rewrite").click()
    else:
        page.wait_for_function("document.querySelector('#updates-letter-action')?.textContent === 'Write description'")
        page.locator("#updates-letter-action").click()
    # Every read after the press fails, so the press is left with its own answer alone.
    fail_status = True
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(50)
    assert len(held) == 1
    route, response = held.pop()
    assert response.status_code == 200, response.text
    receipt = response.json()
    assert receipt["status"] == "queued", "the server admitted its writer; only the answer is unreadable"
    # The writer is admitted, the answer arrives cut in half: the press cannot know the outcome.
    body = response.content.decode("utf-8")
    route.fulfill(status=200, content_type="application/json", body=body[: len(body) // 2])
    page.wait_for_function("document.querySelector('#updates-letter-note').textContent.includes('no confirmation')")
    note = page.locator("#updates-letter-note").inner_text()
    assert "whether it requested a description is unknown" in note
    assert "Could not request a description" not in note, "an unreadable answer is not a refusal the server stated"
    assert page.locator("#updates-letter-body").inner_text() == "Saved text before the request."
    assert "Could not check" not in page.locator("#updates-summary").inner_text()
    assert page.locator("#updates-letter-task [data-open-task]").count() == 0, "an unknown outcome names no task"
    assert posts == [{"mode": mode, "base_sha": BASE, "target_sha": TARGET if mode == "write" else NEWER}]
    assert len(door.pending) == 1, "one writer, the one the server admitted; nothing is requested twice"


def _gateway_window(ui, door, posts, sockets, *, theme="light"):
    """One window of the real SPA on Updates whose status, check and description requests the real gateway answers."""
    def forward(route):
        path = urlparse(route.request.url).path
        if route.request.method == "POST":
            posts.append(route.request.post_data_json)
            response = door.client.post(path, json=route.request.post_data_json)
        else:
            response = door.client.get(path)
        route.fulfill(status=response.status_code, content_type="application/json", body=response.content)

    page = ui["new_page"](viewport=OWNER_WINDOW, color_scheme=theme)
    page.route_web_socket("**/ws", lambda socket: (sockets.append(socket), _open_serving_socket(socket)))
    for path in ("status", "check", "description"):
        page.route(f"**/api/update/{path}", forward)
    page.goto(ui["url"] + "/")
    page.click('[data-nav-page="dashboard"]')
    page.click('[data-dashboard-tab="updates"]')
    return page


def _fixture_offer_versions(monkeypatch):
    from supervisor import update_source

    versions = {f"{TARGET}:VERSION": "7.14.0", f"{NEWER}:VERSION": "7.14.1"}

    def read_version(argv, **_kwargs):
        assert argv[:2] == ["git", "show"]
        return (0, versions[argv[2]], "") if argv[2] in versions else (1, "", "")

    monkeypatch.setattr(update_source, "read_serving_git", read_version)


def test_describe_this_update_reads_its_own_saved_text_in_two_windows_without_a_fetch(subscription_ui, door,
                                                                                      monkeypatch, tmp_path):
    """Offline after a successful check, through the real SPA, api_client and gateway: two windows show the checked
    offer with Describe this update and, beside Update, Check again. One press admits one writer for exactly that
    range; the other window, still on its earlier view, is answered with that writer. The writer's synthetic save
    (no model) reaches both windows as the text of its own range. Then Check again fails: the offer returns by itself
    with its text, the main view says why in owner words with the last successful check, a passive read keeps it, the
    raw reason is the card's Details, and the next check that succeeds ends it."""
    from datetime import datetime, timedelta, timezone

    from ouroboros import update_letter as ul
    from tests.test_update_description import _finish, _read_only, _save_check_cache

    _offer(door.root)
    checked_at = (datetime.now(timezone.utc) - timedelta(minutes=20)).isoformat()
    status = {**_checked(monkeypatch), "checked_at": checked_at}
    _save_check_cache(door.root, status)
    reads = _read_only(monkeypatch, status)
    _fixture_offer_versions(monkeypatch)
    import supervisor.git_ops as git_ops

    posts, sockets = [], []
    first = _gateway_window(subscription_ui, door, posts, sockets, theme="dark")
    second = _gateway_window(subscription_ui, door, posts, sockets)
    for page in (first, second):
        page.wait_for_function("document.querySelector('#updates-letter-action')?.textContent === 'Describe this update'")
    output = diagnostic_directory(tmp_path, "update-describe-offer", publish=True)
    first.screenshot(path=str(output / "1-offer-describe-this-update.png"), full_page=True)
    for page in (first, second):
        assert page.locator("#btn-update-primary").inner_text() == "Update to 7.14.0"
        assert page.locator("#btn-update-check").is_visible() and page.locator("#btn-update-check").inner_text() == "Check again"
    first.locator("#updates-letter-action").click()
    [task] = door.pending
    first.wait_for_selector(f'#updates-letter-task [data-open-task="{task["id"]}"]')
    assert task["metadata"]["update_description"]["key"] == _key()
    second.locator("#updates-letter-action").click()  # its view still offers the press: the server names the writer
    second.wait_for_selector(f'#updates-letter-task [data-open-task="{task["id"]}"]')
    assert len(door.pending) == 1 and posts == [{"mode": "offer", **_key()}] * 2
    first.screenshot(path=str(output / "2-writer-requested.png"), full_page=True)

    text = "## What changes\n\nThe Updates page describes the update it shows without fetching again."
    saved = ul.save_description(text, BASE, TARGET, 0, author={"task_id": task["id"], "model": "synthetic"},
                                drive_root=door.root)
    assert saved["outcome"] == "saved"
    _finish(door.root, task["id"], "completed")
    for socket in sockets:
        socket.send(json.dumps({"type": "update_progress_changed"}))
    for page in (first, second):
        page.wait_for_function("document.querySelector('#updates-letter-body').textContent.includes('without fetching again')")
        assert page.locator("#updates-letter-label").inner_text() == "What's new"
        assert page.locator("#updates-letter-action").is_hidden(), "described: Check again beside Update is the next step"
        assert f"Changes {BASE[:8]} → {TARGET[:8]}." in page.locator("#updates-letter-provenance").text_content()
    first.screenshot(path=str(output / "3-own-text-saved.png"), full_page=True)
    assert reads and not any(reads), "nothing fetched"

    # An observed release listing must survive the next check's failed read.
    check, hint = first.locator("#btn-update-check"), first.locator("#updates-hint")
    tags = first.locator("#updates-official-tags")
    monkeypatch.setattr(git_ops, "compute_managed_update_status", lambda fetch, **_: dict(status))
    monkeypatch.setattr(git_ops, "list_official_update_tags", lambda: [{"tag": "v7.13.3", "sha": BASE, "source": "official"}])
    check.click()
    tags.locator("text=v7.13.3").wait_for(state="attached")

    # A fetch that failed, as supervisor.git_ops answers it: no offer, no target and no stamp of a check.
    failed = {**status, "check_ok": False, "available": False, "safe_to_apply": False, "latest_sha": "",
              "warnings": ["fetch_error:git fetch exceeded 300s and was terminated"]}
    for stamp in ("checked_at", "checked_target_sha"):
        failed.pop(stamp)
    monkeypatch.setattr(git_ops, "compute_managed_update_status", lambda fetch, **_: dict(failed if fetch else status))
    def said():
        first.wait_for_function("document.querySelector('#updates-hint').textContent.includes('The last check did not finish')"
                                " && document.querySelector('#updates-summary').textContent.startsWith('Update available')"
                                " && !document.querySelector('#btn-update-check').disabled")
        assert hint.inner_text().endswith("The last check did not finish. "
                                          "Showing the last successful check.") and "fetch_error" not in hint.inner_text()
        assert first.locator("#updates-action-note").inner_text() == "checked 20 min ago"
        assert "exceeded 300s" in first.locator("#updates-facts").text_content()
        assert tags.locator("text=v7.13.3").count() == 1
        assert first.locator("#updates-letter-body").text_content().count("without fetching again") == 1
        assert first.locator("#btn-update-primary").get_attribute("data-action") == "update" and check.inner_text() == "Check again"

    check.click()
    first.wait_for_selector(".toast-danger .toast-words")
    assert "The update check did not finish." in first.locator(".toast-danger .toast-words").inner_text()
    said()  # the offer came back with no other event
    with first.expect_response("**/api/update/status") as passive:
        sockets[0].send(json.dumps({"type": "update_progress_changed"}))
    passive.value.finished()
    first.evaluate(FRAMES)
    said()
    first.screenshot(path=str(output / "4-check-failed-after-passive-read.png"), full_page=True)
    assert first.locator("html").get_attribute("data-theme") == "dark"
    first.locator("#updates-facts-more summary").click()
    assert first.locator("#updates-facts").is_visible()
    assert "exceeded 300s" in first.locator("#updates-facts").inner_text()
    first.evaluate(FRAMES)
    first.screenshot(path=str(output / "4b-dark-failed-check-top-details.png"))

    status = {**status, "checked_at": datetime.now(timezone.utc).isoformat()}
    _save_check_cache(door.root, status)
    monkeypatch.setattr(git_ops, "compute_managed_update_status", lambda fetch, **_: dict(status))
    monkeypatch.setattr(git_ops, "list_official_update_tags", lambda: [])
    check.click()
    first.wait_for_function("document.querySelector('#updates-action-note').textContent === 'checked just now'")
    assert "The last check did not finish" not in hint.text_content() and "exceeded 300s" not in first.locator("#updates-facts").text_content()
    assert first.locator("#updates-letter-body").text_content().count("without fetching again") == 1
    assert tags.text_content() == "No official releases found."
    assert len(door.pending) == 1 and posts[2:] == [{}] * 3, "plain checks, no second request"


def test_a_different_update_found_by_preflight_is_not_given_the_shown_one_s_description(subscription_ui, door,
                                                                                        monkeypatch, tmp_path):
    """B is described and on offer; Update's fresh preflight finds C. The confirmation never reads B's text as C's and
    still installs C; it says which update lacks a description and how to ask for one. Cancel, Check again and Describe
    this update ask one writer for C: opening the confirmation, cancelling and checking ask none. Each keeps its own
    range's review history in its Details: B's, whose receipts are all read and one of which observed a FAIL, on the
    page; C's, with merges of no verdict and a receipt not read, in the confirmation."""
    from ouroboros import update_impact, update_letter as ul
    from supervisor import update_merge
    from tests.test_update_description import _finish

    def merge(sha, observed, subject):
        return {"sha": sha, "subject": subject, "body_read": True,
                "receipt": {"checks": [], "review": {"observed": observed, "declared": "PASS"}}}

    b_facts = {**_key(), "landed_over_review": [], "github": {"status": "observed", "runs": []},
               "commits": [merge("1" * 40, "FAIL", "Merge B one"), merge("2" * 40, "PASS", "Merge B two")]}
    c_facts = {**_key(BASE, NEWER), "landed_over_review": [], "github": {"status": "observed", "runs": []},
               "commits": [merge("3" * 40, "NOT_PERFORMED", "Merge C one"), merge("4" * 40, "unknown", "Merge C two"),
                           {"sha": "5" * 40, "subject": "Merge C three", "body_read": False, "receipt": None}]}
    text = "Ten changes, as B brings them."
    b_record = _offer(door.root, state="ready", text=text, revision=1, qualification=b_facts,
                      request_saved="writer-b", author={"task_id": "writer-b", "requested": True},
                      request={"task_id": "writer-b", "mode": "write", "key": _key(), "revision_at_request": 0})
    _finish(door.root, "writer-b", "completed")
    _checked(monkeypatch)
    _fixture_offer_versions(monkeypatch)
    posts, sockets, applied = [], [], []
    page = _gateway_window(subscription_ui, door, posts, sockets, theme="dark")
    fixture = _preflight(FIXTURE["small"])
    plan = {**fixture["merge_plan"], **_key(BASE, NEWER)}
    monkeypatch.setattr(update_merge, "plan_managed_update_merge", lambda *, fetch: plan)
    monkeypatch.setattr(update_impact, "update_effects", lambda p: {**fixture["effects"], "target_sha": p["target_sha"]})
    assert door.client.post("/api/update/preflight", json={}).json()["qualification"] is None, "B's facts stay with B"

    def preflight(route):
        reply = door.client.post("/api/update/preflight", json={})
        route.fulfill(status=reply.status_code, content_type="application/json", body=reply.content)

    page.route("**/api/update/preflight", preflight)
    page.route("**/api/update/apply", lambda route: (applied.append(route.request.post_data_json), route.abort()))
    body, action, check = (page.locator(q) for q in ("#updates-letter-body", "#updates-letter-action", "#btn-update-check"))
    page.wait_for_function("document.querySelector('#updates-letter-body').textContent.includes('Ten changes')")
    assert page.locator("#btn-update-primary").inner_text() == "Update to 7.14.0"
    assert action.is_hidden() and check.inner_text() == "Check again"
    output = diagnostic_directory(tmp_path, "update-newer-found", publish=True)
    # B's review history: all its receipts read, one FAIL among them; counted once and named once, in Details only.
    b_line = "Went in over a review FAIL or no verdict: 1 merge."
    over, names = page.locator("#updates-letter-over"), page.locator("#updates-letter-over-names")
    assert over.text_content() == b_line and not over.is_visible() and not names.is_visible()
    page.locator("#updates-letter-details summary").click()
    assert over.is_visible() and over.inner_text() == b_line and over.get_attribute("data-tone") == "warn"
    assert names.inner_text().replace("\n", " ") == "11111111 Merge B one Merged over a review FAIL."
    assert "not read" not in page.locator("#updates-letter-details").inner_text(), "every receipt of B was read"
    assert page.locator("html").get_attribute("data-theme") == "dark"
    over.scroll_into_view_if_needed()
    page.screenshot(path=str(output / "4-page-review-history-of-b.png"))
    page.locator("#updates-letter-details summary").click()
    path = ul.record_path(door.root)
    ul.atomic_write_json(path, {**b_record, "qualification": c_facts})  # a check recorded C's facts, but no C prose
    page.locator("#btn-update-primary").click()
    dialog = page.locator('[role="dialog"]:not(#place-window):visible')
    dialog.wait_for()
    said = dialog.inner_text()
    changed = f"The update to install ({BASE[:8]} → {NEWER[:8]}) differs from the one shown when you clicked Update."
    assert (f"{changed} It has no description yet. "
            "To read one first, cancel, press Check again, then Describe this update.") in said
    assert text not in said and dialog.get_by_role("button", name="Update now", exact=True).is_enabled()
    # Its Details are C's: closed they show nothing of it; open, C's history once, never B's.
    c_line = "Went in over a review FAIL or no verdict: 2 merges."
    history = dialog.locator(".confirm-dialog-detail-row").nth(1)
    assert not history.is_visible() and c_line not in said and b_line not in said
    page.screenshot(path=str(output / "5-apply-found-a-different-update.png"))
    dialog.locator("details.confirm-dialog-details summary").click()
    assert history.is_visible() and history.inner_text().replace("\n", " ") == f"Review history {c_line}"
    opened = dialog.locator("details.confirm-dialog-details").inner_text()
    assert opened.count("Went in over a review FAIL") == 1 and "11111111" not in opened and "Merge B one" not in opened
    assert "2 of the 3 commits listed here carry one; 1 commit body was not read." in opened
    assert "Review observed NOT_PERFORMED" in opened and "Review observed unknown" in opened
    assert "older commit" not in opened, "what was not read is said once, by the receipts row"
    assert dialog.locator("details.confirm-dialog-details").get_attribute("open") is not None
    history.evaluate("el => el.scrollIntoView({block: 'center', behavior: 'instant'})")
    page.evaluate(FRAMES)
    page.screenshot(path=str(output / "5b-apply-found-a-different-update-details.png"))
    ul.atomic_write_json(path, b_record)
    dialog.get_by_role("button", name="Cancel", exact=True).click()
    dialog.wait_for(state="detached")
    page.wait_for_function("!document.querySelector('#btn-update-check').disabled")
    assert body.inner_text().strip() == text and door.pending == [] and posts == [] and applied == []

    # A genuinely unreadable record is not proof of absence and cannot hide the changed target.
    path.write_text("{invalid JSON", encoding="utf-8")
    page.locator("#btn-update-primary").click()
    dialog.wait_for()
    assert f"{changed} Its description is unavailable." in dialog.inner_text()
    assert "no description yet" not in dialog.inner_text() and text not in dialog.inner_text()
    page.screenshot(path=str(output / "6-dark-exact-description-unavailable.png"))
    ul.atomic_write_json(path, b_record)
    dialog.get_by_role("button", name="Cancel", exact=True).click()
    dialog.wait_for(state="detached")
    page.wait_for_function("!document.querySelector('#btn-update-check').disabled")
    assert body.inner_text().strip() == text and applied == []

    # A fresh install can have discovered B with no local letter file at all.
    path.unlink()
    page.locator("#btn-update-primary").click()
    dialog.wait_for()
    assert f"{changed} It has no description yet." in dialog.inner_text()
    ul.atomic_write_json(path, b_record)
    dialog.get_by_role("button", name="Cancel", exact=True).click()
    dialog.wait_for(state="detached")
    page.wait_for_function("!document.querySelector('#btn-update-check').disabled")

    ul.atomic_write_json(path, {"key": _key(BASE, NEWER), "state": "ready", "text": "Only C's description."})
    page.locator("#btn-update-primary").click()
    dialog.wait_for()
    said = dialog.inner_text()
    assert said.index("Only C's description.") < said.index(changed)
    assert text not in said and "unavailable" not in said and "no description yet" not in said
    ul.atomic_write_json(path, b_record)
    dialog.get_by_role("button", name="Cancel", exact=True).click()
    dialog.wait_for(state="detached")
    page.wait_for_function("!document.querySelector('#btn-update-check').disabled")

    _checked(monkeypatch, target=NEWER)  # what the next check finds
    check.click()
    page.wait_for_function("document.querySelector('#updates-letter-action').textContent === 'Describe this update'")
    assert body.is_hidden() and door.pending == [] and posts == [{}], "checking asks no writer"
    action.click()
    page.wait_for_selector("#updates-letter-task [data-open-task]")
    [task] = door.pending
    assert task["metadata"]["update_description"]["key"] == _key(BASE, NEWER)
    assert posts == [{}, {"mode": "offer", **_key(BASE, NEWER)}] and applied == []
