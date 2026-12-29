"""The installed skills in their two columns, in real engines: where each column stands as the page narrows, the whole way
through a card and a removal by the keyboard alone, and how a removal ends when its page is closed, left, put away or
offline, or when a second window was first.

The rules of the list are web/tests/skill_columns.test.js, of a removal web/tests/skill_removal.test.js; the geometry of the
card itself is test_skills_card_head_browser.py. A page that is gone sends its last request past Playwright's routes, so
those cases have a small server of their own that hears it and changes its listing as the real one does.
"""
from __future__ import annotations

import json
import mimetypes
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pytest

from tests._skills_page_harness import URL, WEB, _document, capture, no_overflow, open_rows, open_skills
from tests._skills_page_harness import skills_browser as _skills_browser

pytestmark = pytest.mark.ui_browser
skills_browser = _skills_browser
ENGINES = ["chromium", "webkit"]


def _skill(name: str, enabled: bool, **extra):
    return {"name": name, "source": "ouroboroshub", "type": "instruction", "description": f"About {name}.", "version": "1.0",
            "enabled": enabled, "review_status": "clean", "review_stale": False, "review_gate": {"executable_review": True},
            "content_hash": "a" * 64, "payload_root": f"skills/ouroboroshub/{name}", "grants": {"all_granted": True},
            "permissions": [], "removal": "uninstall",
            "install": {"source": {"id": "ouroboros", "name": "Ouroboros", "kind": "hub"}, "release": {"version": "1.0"}}, **extra}


def _names(page, side: str):
    return page.locator(f'[data-skills-column="{side}"] .skills-installed-card:not([hidden])').evaluate_all(
        "cards => cards.map(card => card.dataset.skill)")


# Each column's place while it is drawn, the heads that show, whether the phone's strip does, and what it says.
PLACES = """() => {
    const box = (side) => { const r = document.querySelector(`[data-skills-column="${side}"]`).getBoundingClientRect();
        return r.width ? {left: r.left, right: r.right, top: r.top, bottom: r.bottom} : null; };
    const words = (selector) => [...document.querySelectorAll(selector)].filter(node => node.getClientRects().length)
        .map(node => node.innerText.replace(/\\s+/g, ' ').trim());
    return {on: box('on'), off: box('off'), heads: words('.skills-column > .section-group-title'), strip: words('#skills-sides [data-skills-side]')};
}"""


@pytest.mark.parametrize("engine", ENGINES)
def test_the_columns_stand_side_by_side_one_under_the_other_or_one_at_a_time_by_the_room_they_have(skills_browser, engine):
    from playwright.sync_api import expect

    browser = getattr(skills_browser, engine).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        rows = [_skill("weather", True), _skill("notes", True), _skill("calendar", False),
                _skill("mail", False, grants={"all_granted": False, "missing_keys": ["MAIL_KEY"]})]
        skills = open_skills(page, extensions=rows)
        page.goto(URL, wait_until="networkidle")
        wide = page.evaluate(PLACES)
        assert wide["on"]["top"] == wide["off"]["top"] and wide["off"]["left"] > wide["on"]["right"], wide
        assert (wide["heads"], wide["strip"]) == (["On 2", "Switched off 2"], []), wide
        assert _names(page, "off") == ["mail", "calendar"], "what needs the owner stands first"

        page.set_viewport_size({"width": 500, "height": 900})  # a narrow window of a computer
        narrow = page.evaluate(PLACES)
        assert narrow["off"]["top"] > narrow["on"]["bottom"] and narrow["off"]["left"] == narrow["on"]["left"], narrow
        assert (narrow["heads"], narrow["strip"]) == (["On 2", "Switched off 2"], []) and no_overflow(page), narrow

        page.evaluate("document.documentElement.dataset.layout = 'stack'")  # a phone's layout, which layout.js states
        for width in (390, 320):
            page.set_viewport_size({"width": width, "height": 844})
            for side, other in (("off", "on"), ("on", "off")):
                page.locator(f'[data-skills-side="{side}"]').click()
                phone = page.evaluate(PLACES)
                assert phone[side] and phone[other] is None, (width, side, phone)
                assert (phone["heads"], phone["strip"]) == ([], ["On 2", "Off 2"]) and no_overflow(page), (width, side, phone)
                expect(page.locator(f'[data-skills-side="{side}"]')).to_have_attribute("aria-pressed", "true")
                capture(page, engine, width, f"columns-{side}")
        expect(page.locator('[data-skills-side="off"] .skills-side-mark'), "the strip says where something waits").to_be_visible()
        expect(page.locator('[data-skills-side="on"] .skills-side-mark')).to_be_hidden()
        # What is looked for stands in the other column alone: that one shows, and the choice stands when the words are gone.
        page.locator("#skills-installed-search").fill("needs you")
        assert page.evaluate(PLACES)["on"] is None and _names(page, "off") == ["mail"]
        page.locator("#skills-installed-search").fill("")
        assert page.evaluate(PLACES)["off"] is None

        # Switched off by a key, a skill leaves the only column in view: the row beside it takes the keyboard.
        def off(_request):
            skills.set_skills([{**rows[0], "enabled": False}, *rows[1:]])
            return {"ok": True}

        skills.answers["/api/skills/weather/toggle"] = off
        page.locator('[data-skill="weather"] .skills-toggle').focus()
        page.keyboard.press("Space")
        expect(page.locator('[data-skill="notes"] .skills-card-name')).to_be_focused()
        assert _names(page, "on") == ["notes"]
    finally:
        if skills:
            skills.close(browser)


# What each folded row says beside its name, how high it is, how many lines its name takes, and whether a word but the source is cut.
ROWS = """() => Object.fromEntries([...document.querySelectorAll('.skills-installed-card[data-folded]')].filter(card => card.getClientRects().length).map(card => {
    const name = card.querySelector('.skills-card-name'), line = parseFloat(getComputedStyle(name).lineHeight);
    const facts = [...card.querySelectorAll('.skills-card-source, .skills-card-waits, .skills-chip')].filter(node => node.getClientRects().length);
    return [card.dataset.skill, {fact: facts.map(node => node.textContent.trim()), height: card.getBoundingClientRect().height,
        lines: Math.round(name.getBoundingClientRect().height / line),
        cut: [name, ...facts].filter(node => !node.matches('.skills-card-source') && node.scrollWidth > node.clientWidth + 1).length}];
}))"""


@pytest.mark.parametrize("engine", ENGINES)
def test_a_row_says_one_fact_and_every_row_whose_name_fits_is_one_line_of_one_height(skills_browser, engine):
    """A row said the source and the state, so most of those that wait took two lines and the column ran in two heights."""
    browser = getattr(skills_browser, engine).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": 760, "height": 900})  # two columns as wide as in the window at 1440 px, then at 1100
        hub = {"source": {"id": "ouroboros", "name": "Ouroboros Community", "kind": "hub"}, "release": {"version": "1.0"}}
        says = {"weather": "Ouroboros", "reversing": "Ouroboros Community", "writing": "Update available", "browser": "Tools not connected",
                "keys": "Needs you", "research": "Needs access", "observer": "Ouroboros"}
        skills = open_skills(page, extensions=[
            _skill("weather", True, title="Weather"), _skill("reversing", True, title="REA reverse engineering", install=hub),
            _skill("writing", True, title="Better writing", install={**hub, "update_available": {"version": "2.0", "digest": "d"}}),
            _skill("browser", True, title="Chrome (shared tab)", mcp_servers=[{"id": "chrome", "title": "Chrome", "configured": False}]),
            _skill("keys", True, title="Provider keys", install={**hub, "withdrawn": {"reason": "broken"}}),
            _skill("research", False, title="Deep research", grants={"all_granted": False, "missing_keys": ["KEY"]}),
            _skill("observer", True, title="Second installation — server observations and alerts")])
        page.goto(URL, wait_until="networkidle")
        for width, layout in ((760, "docked"), (580, "docked"), (390, "stack")):
            page.set_viewport_size({"width": width, "height": 900})
            page.evaluate("layout => { document.documentElement.dataset.layout = layout; }", layout)
            seen = page.evaluate(ROWS)
            capture(page, engine, width, "rows")
            shown = says if layout == "docked" else {name: fact for name, fact in says.items() if name != "research"}  # a phone shows one column
            assert {name: row["fact"] for name, row in seen.items()} == {name: [fact] for name, fact in shown.items()}, seen
            assert not any(row["cut"] for row in seen.values()) and no_overflow(page), (width, seen)
            long = seen.pop("observer")
            assert {row["lines"] for row in seen.values()} == {1}, (width, seen)
            heights = sorted({round(row["height"]) for row in seen.values()})
            assert long["height"] > heights[0] + 10, ("a name that leaves its fact no room has it underneath", width, seen, long)
            # Narrow columns hold no name with its state beside it: the state stands under the name, which stays whole.
            assert heights[-1] - heights[0] <= (20 if width == 580 else 0), (width, seen)
    finally:
        if skills:
            skills.close(browser)


@pytest.mark.parametrize("engine", ENGINES)
def test_the_keyboard_alone_opens_switches_folds_removes_and_brings_back_a_skill(skills_browser, engine):
    from playwright.sync_api import expect

    browser = getattr(skills_browser, engine).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        rows = [_skill(name, name == "weather") for name in ("weather", *(f"spare-{index}" for index in range(30)), "notes")]
        skills = open_skills(page, extensions=rows)

        def toggle(request):
            name, on = urlsplit(request.url).path.split("/")[3], request.post_data_json["enabled"]
            next(row for row in rows if row["name"] == name)["enabled"] = on
            skills.set_skills(rows)
            return {"ok": True}

        def removed(_request):
            rows[:] = [row for row in rows if row["name"] != "notes"]
            skills.set_skills(rows)
            return {"ok": True, "name": "notes"}

        for row in rows:
            skills.answers[f"/api/skills/{row['name']}/toggle"] = toggle
        skills.answers["/api/skills/notes/uninstall"] = removed
        page.goto(URL, wait_until="networkidle")
        card = page.locator('.skills-installed-card[data-skill="notes"]')
        name, switch = card.locator(".skills-card-name"), card.locator(".skills-toggle")
        name.focus()
        expect(name).to_have_attribute("aria-expanded", "false")
        ring = "name => { const s = getComputedStyle(name, '::after'); return [s.outlineStyle, Math.round(name.closest('article').getBoundingClientRect().width - parseFloat(s.width))]; }"
        assert name.evaluate(ring) == ["solid", 0], "the ring runs round the whole row"
        page.keyboard.press("Enter")
        expect(card).not_to_have_attribute("data-folded", "")
        expect(name).to_be_focused()

        # Switched on from the end of a long column: it goes to the other one, and the keyboard and the window go with it.
        switch.focus()
        page.keyboard.press("Space")
        expect(page.locator('[data-skills-column="on"] .skills-installed-card[data-skill="notes"]')).to_have_count(1)
        expect(switch).to_be_checked()
        expect(switch).to_be_enabled()
        expect(switch).to_be_focused()
        assert _names(page, "on") == ["notes", "weather"]

        card.locator("[data-skill-fold]").focus()
        page.keyboard.press("Enter")
        expect(card).to_have_attribute("data-folded", "")
        expect(name).to_be_focused()

        def uninstall():
            page.keyboard.press("Enter")  # the row, or the way in to its menu while the card is open
            card.locator("[data-skill-menu-trigger]").focus()
            page.keyboard.press("Enter")
            page.keyboard.press("End")
            expect(page.locator(":focus")).to_have_text("Uninstall")
            page.keyboard.press("Enter")
            expect(card).to_have_count(0)
            expect(page.locator(".confirm-dialog"), "nothing is asked").to_have_count(0)
            expect(page.locator(".toast:not(.is-hiding)", has_text="notes is removed").locator(".toast-action")).to_be_focused()

        uninstall()
        page.keyboard.press("Enter")  # Undo
        expect(name).to_be_focused()
        assert _names(page, "on") == ["notes", "weather"] and not skills.posted("/api/skills/notes/uninstall")
        card.locator("[data-skill-fold]").focus()
        page.keyboard.press("Enter")
        uninstall()
        page.locator(".toast:not(.is-hiding)", has_text="notes is removed").locator(".toast-dismiss").focus()
        page.keyboard.press("Enter")
        skills.wait_for_count(("POST", "/api/skills/notes/uninstall"), 1)
        expect(page.locator('[data-skill="weather"] .skills-card-name'), "the row now in its place takes the keyboard").to_be_focused()
        assert skills.posted("/api/skills/notes/uninstall") == [{"expected_content_hash": "a" * 64}], "and names the copy that was removed"
        page.wait_for_timeout(300)
        assert skills.requests.count(("POST", "/api/skills/notes/uninstall")) == 1 and _names(page, "on") == ["weather"]
    finally:
        if skills:
            skills.close(browser)


@contextmanager
def _installation(*skills):
    """The checkout's own page over a server that keeps the listing: `/uninstall` takes a skill out of it, once."""
    listed, asked = list(skills), []
    reads = {"/api/state": {"github_token_configured": True}, "/api/skills/lifecycle-queue": {"events": [], "active": None},
             "/api/skill-sources": {"sources": [], "materialized": False, "problem": ""},
             "/api/skill-catalog": {"items": [], "categories": [], "sources": [], "starter": {}}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, status, body, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self._send(200, _document().encode("utf-8"), "text/html; charset=utf-8")
            elif path.startswith("/static/") and (WEB / path.removeprefix("/static/")).is_file():
                self._send(200, (WEB / path.removeprefix("/static/")).read_bytes(), mimetypes.guess_type(path)[0] or "text/javascript")
            elif path == "/api/extensions":
                self._send(200, json.dumps({"skills": listed, "live": {}}).encode("utf-8"))
            else:
                self._send(200 if path in reads else 404, json.dumps(reads.get(path, {"error": "not here"})).encode("utf-8"))

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            name = urlsplit(self.path).path.split("/")[3]
            asked.append(name)
            found = next((skill for skill in listed if skill["name"] == name), None)
            if found:
                listed.remove(found)
            body = {"ok": True, "name": name} if found else {"ok": False, "code": "not_installed", "error": f"{name} is not installed."}
            self._send(200 if found else 404, json.dumps(body).encode("utf-8"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/", asked
    finally:
        server.shutdown()
        server.server_close()


def _window(context, address):
    page = context.new_page()
    page.goto(address, wait_until="networkidle")
    page.locator('.skills-installed-card[data-skill="weather"]').wait_for()
    return page


def _remove(page):
    """Uninstall `weather` from its card's menu and leave the notice standing."""
    open_rows(page, "weather")
    page.locator('.skills-installed-card[data-skill="weather"] [data-skill-menu-trigger]').click()
    page.locator("body > .skills-card-menu-dialog:not([data-leaving]) .skills-uninstall").click()
    notice = page.locator(".toast", has_text="weather is removed")
    notice.wait_for()
    assert _names(page, "on") == ["notes"]
    return notice


def _heard(asked, count=1):
    deadline = time.monotonic() + 5
    while len(asked) < count and time.monotonic() < deadline:
        time.sleep(0.05)
    return list(asked)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("ending", ["closed", "left", "put away"])
def test_a_removal_whose_page_goes_is_sent_and_the_next_page_shows_the_skill_gone(skills_browser, engine, ending):
    browser = getattr(skills_browser, engine).launch(headless=True)
    try:
        with _installation(_skill("weather", True), _skill("notes", True)) as (address, asked):
            context = browser.new_context(viewport={"width": 1280, "height": 900})
            page = _window(context, address)
            notice = _remove(page)
            assert asked == [], "nothing is sent while it can be undone"
            if ending == "closed":
                page.close()
            elif ending == "left":
                page.goto("about:blank")
            else:
                page.evaluate("""() => { Object.defineProperty(document, 'hidden', {configurable: true, value: true});
                    document.dispatchEvent(new Event('visibilitychange')); }""")
            assert _heard(asked) == ["weather"], ending
            if ending == "put away":  # nothing is left to undo when the page is shown again
                notice.wait_for(state="detached")
                page.evaluate("() => { delete document.hidden; document.dispatchEvent(new Event('visibilitychange')); }")
                assert _names(page, "on") == ["notes"]
            again = context.new_page()
            again.goto(address, wait_until="networkidle")
            assert _names(again, "on") == ["notes"] and asked == ["weather"]
    finally:
        browser.close()


@pytest.mark.parametrize("engine", ENGINES)
def test_a_removal_without_a_connection_brings_the_skill_back_and_one_a_second_window_made_first_is_simply_gone(skills_browser, engine):
    from playwright.sync_api import expect

    browser = getattr(skills_browser, engine).launch(headless=True)
    try:
        with _installation(_skill("weather", True), _skill("notes", True)) as (address, asked):
            context = browser.new_context(viewport={"width": 1280, "height": 900})
            first, second = _window(context, address), _window(context, address)
            notice = _remove(first)
            assert _names(second, "on") == ["notes", "weather"], "until it is sent the skill is there, and another window says so"
            context.set_offline(True)
            notice.locator(".toast-dismiss").click()
            expect(first.locator('[data-skills-column="on"] .skills-installed-card[data-skill="weather"]')).to_have_count(1)
            expect(first.locator(".toast", has_text="weather:"), "and the page says why").to_be_visible()
            assert _names(first, "on") == ["notes", "weather"] and asked == []
            context.set_offline(False)

            notice = _remove(first)
            _remove(second).locator(".toast-dismiss").click()
            assert _heard(asked) == ["weather"]
            notice.locator(".toast-dismiss").click()
            assert _heard(asked, 2) == ["weather", "weather"]
            notice.wait_for(state="detached")
            first.wait_for_timeout(300)
            assert _names(first, "on") == _names(second, "on") == ["notes"]
            expect(first.locator(".toast", has_text="not installed"), "it is gone, as was asked").to_have_count(0)
    finally:
        browser.close()
