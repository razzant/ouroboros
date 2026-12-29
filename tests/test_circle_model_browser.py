"""A circle's model and what a place inherits, on a phone (docs/DESIGN.md "Circles and Add", "Place sheet").

Owner, 10.11.2026: a circle may have a model; a place inherits it and may override it; the default is the
consciousness model. The real page at 390 px, with the places list and the two writes answered by the test in the
contract's shapes: the head names a circle's model only when it has one, a place row a model only when the place
overrides, and the open circle says how many places keep their own; Edit holds the model in the place sheet's chooser
(the local model is not offered there) and saves it with the circle under its revision; the place sheet's empty
Model field says whose model the place uses, and clearing an override returns the place to it. Nothing is wider
than the screen. The place sheet's Disconnect asks in the shared confirmation over the sheet, usable in its top layer.
"""
from __future__ import annotations

import json
import os
import pathlib

import pytest

from tests._phone_room_shared import facts, shot, telegram_sdk
from tests.test_effort_range_browser import _launch
from tests.test_subscription_setup_browser import subscription_ui  # noqa: F401 - pytest fixture: the real SPA over a static server
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401 - pytest fixture import

pytestmark = [pytest.mark.ui_browser]

GLM, GPT, ASTRA = "z-ai/glm-5.3", "openai::gpt-6", "claudexor::codex=gpt-6-astra"


def _place(place_id: str, label: str, circle: str, model: str, route: dict, **extra) -> dict:
    return {
        "place_id": place_id, "connector": "chat-bridge", "provider": "chat", "account_id": "acme", "conversation_id": place_id,
        "label": label, "state": "active", "wakes": [], "notes": [], "owner_accounts": [], "working_folder": "", "model": model,
        "model_route": route, "context_topics": [], "legacy_binding_ids": [], "revision": 2, "thread_id": "", "destination": "vendor:chat",
        "scope": "conversation", "contribution_id": "", "reply_destination": None, "icon": {}, "readiness": {"text": "Connector on", "tone": "ok"},
        "wake_suggestions": [], "rooms": [], "unanswered": 0, "last_activity_at": "", "activity_coverage": "", "spent_24h_usd": None,
        "account_candidates": [], "shared_owner_accounts": [], "circle": {"circle_id": circle, "placed_by": "owner", "placed_at": ""},
        "description": None, **extra,
    }


def _circle(circle_id: str, name: str, model: str, revision: int) -> dict:
    return {"circle_id": circle_id, "name": name, "text": "Help the team by the facts.", "text_author": "owner", "text_at": "",
            "revision": revision, "model": model}


def _catalog() -> dict:
    row = lambda provider, source, model, value, **extra: {  # noqa: E731
        "provider_id": provider, "provider": source, "source": source, "id": model, "name": model, "value": value,
        "label": f"{source} · {model}", **extra}
    return {"items": [row("openrouter", "OpenRouter", "z-ai/glm-5.3", GLM), row("openai", "OpenAI", "gpt-6", GPT),
                      row("local", "Local", "qwen3.gguf", "local::qwen3.gguf", use_local=True)], "errors": [], "model_sources": []}


_FACTS = """() => {
    const text = (node) => (node ? node.innerText.replace(/\\s+/g, ' ').trim() : null);
    const fold = (id) => document.querySelector(`.circle-fold[data-circle="${id}"]`);
    return {
        heads: Object.fromEntries(['team', 'home'].map((id) => [id, text(fold(id)?.querySelector('summary .circle-head-count'))])),
        rows: Object.fromEntries([...document.querySelectorAll('[data-place-open]')].map((row) => [row.dataset.placeOpen, text(row.querySelector('.consciousness-place-facts'))])),
        own: text(document.querySelector('[data-circle-own-models]')),
        wide: document.documentElement.scrollWidth - window.innerWidth,
        clipped: [...document.querySelectorAll('.circle-head-count, .place-row, .circle-editor, dialog[open] .ui-control')]
            .filter((node) => node.getClientRects().length && node.getBoundingClientRect().right > window.innerWidth + 0.5).map((node) => node.className),
    };
}"""


# Whatever the names, nothing of the directory leaves the screen and no head is wider than itself.
_HOLDS = """() => {
    const text = (node) => (node ? node.innerText.replace(/\\s+/g, ' ').trim() : null);
    const box = (node) => { const r = node.getBoundingClientRect(); return { left: r.left, right: r.right, width: r.width }; };
    const head = document.querySelector('.circle-fold[data-circle="team"] > summary');
    return {
        wide: document.documentElement.scrollWidth - window.innerWidth,
        out: [...document.querySelectorAll('.circles-directory *')].filter((node) => node.getClientRects().length
            && (node.getBoundingClientRect().right > window.innerWidth + 0.5 || node.getBoundingClientRect().left < -0.5)).map((node) => node.className || node.tagName),
        head: head.scrollWidth - head.clientWidth,
        count: text(head.querySelector('.circle-head-count')), countBox: box(head.querySelector('.circle-head-count')),
        name: text(head.querySelector('.circle-head-name')), nameBox: box(head.querySelector('.circle-head-name')),
        rows: Object.fromEntries([...document.querySelectorAll('[data-place-open]')].map((row) => {
            const facts = row.querySelector('.consciousness-place-facts');
            return [row.dataset.placeOpen, { facts: text(facts), cut: facts.scrollWidth - facts.clientWidth, over: row.scrollWidth - row.clientWidth }];
        })),
    };
}"""

# The sheet read to its end, where More and its Model field are.
_TO_END = "() => { const body = document.querySelector('dialog[open] [data-place-body]'); body.scrollTop = body.scrollHeight; }"


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_circles_model_and_what_a_place_inherits_on_a_phone(direct_server_with_data, engine, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    shots = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(tmp_path)))
    shots.mkdir(parents=True, exist_ok=True)
    circles = {"team": _circle("team", "Team", GLM, 3), "home": _circle("home", "Home", "", 4)}
    places = {
        "alpha": _place("alpha", "Chat · alpha", "team", "", {"value": GLM, "layer": "circle"}),
        "beta": _place("beta", "Chat · beta", "team", GPT, {"value": GPT, "layer": "place"}),
        "gamma": _place("gamma", "Chat · gamma", "home", "", {"value": ASTRA, "layer": "consciousness"}),
    }
    writes: list = []

    def listing(route):
        if route.request.method != "GET":
            return route.continue_()
        route.fulfill(json={"ok": True, "places": list(places.values()), "circles": list(circles.values()), "migration_problems": [],
                            "connectors": [{"connector": "chat-bridge", "label": "Chat", "destination": "vendor:chat",
                                            "readiness": {"text": "Connector on", "tone": "ok"}}]})

    def circle_write(route):
        circle_id = route.request.url.rsplit("/", 1)[-1]
        body = json.loads(route.request.post_data or "{}")
        writes.append(("circle", circle_id, body))
        row = circles[circle_id]
        row.update({key: body[key] for key in ("name", "text", "model") if key in body}, revision=row["revision"] + 1)
        # A circle's model reaches the places that inherit it at their next read, their own rows unrevised.
        for place in places.values():
            if place["circle"]["circle_id"] == circle_id and not place["model"]:
                place["model_route"] = {"value": row["model"] or ASTRA, "layer": "circle" if row["model"] else "consciousness"}
        route.fulfill(json={"ok": True, "circle": row})

    def place_write(route):
        place_id = route.request.url.rsplit("/", 1)[-1]
        body = json.loads(route.request.post_data or "{}")
        writes.append(("place", place_id, body))
        row = places[place_id]
        if "model" in body:
            circle = circles[row["circle"]["circle_id"]]
            row["model"] = body["model"]
            row["model_route"] = ({"value": body["model"], "layer": "place"} if body["model"]
                                  else {"value": circle["model"] or ASTRA, "layer": "circle" if circle["model"] else "consciousness"})
        row["revision"] += 1
        route.fulfill(json={"ok": True, "place": row})

    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 390, "height": 844})
        try:
            page.route("**/api/places", listing)
            page.route("**/api/places/*/rooms", lambda route: route.fulfill(json={
                "place_id": route.request.url.split("/")[-2], "rooms": [], "coverage": {"discovery": "arrivals", "importing": False, "gaps": False}}))
            page.route("**/api/circles/*", circle_write)
            page.route("**/api/places/*", lambda route: place_write(route) if route.request.method == "POST" else route.continue_())
            page.route("**/api/model-catalog*", lambda route: route.fulfill(json=_catalog()))
            page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            page.wait_for_selector("#chat-input", timeout=30_000)
            page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-circles', {detail: {circle: 'team'}}))")
            page.wait_for_selector('.circle-fold[data-circle="team"][open] [data-place-open="beta"]', timeout=30_000)
            page.wait_for_timeout(400)

            seen = page.evaluate(_FACTS)
            assert seen["heads"] == {"team": "2 places · model glm-5.3", "home": "1 place"}, seen
            assert seen["rows"]["beta"].endswith("· model gpt-6") and "model" not in seen["rows"]["alpha"], seen
            assert "model" not in seen["rows"]["gamma"], seen
            assert seen["own"] == "1 place here keeps a model of its own and does not follow the circle's.", seen
            assert seen["wide"] <= 0 and not seen["clipped"], seen
            page.screenshot(path=str(shots / f"{engine}-1-circles.png"), animations="disabled")

            # Edit: the circle's model in the place sheet's chooser; its suggestions are routes, the local model is not one.
            page.click('.circle-fold[data-circle="team"] [data-circles-act="edit"]')
            field = page.locator('[data-circles-draft="team:model"]')
            assert field.input_value() == GLM
            assert "1 place here keeps a model of its own" in page.locator("#circle-model-help-team").inner_text()
            field.click()
            field.fill("")
            page.wait_for_selector(".ui-model-options:not([hidden]) .ui-model-option", timeout=10_000)
            offered = page.locator(".ui-model-options:not([hidden]) .ui-model-option").evaluate_all("nodes => nodes.map(n => n.dataset.modelValue)")
            assert offered == [GLM, GPT], offered
            seen = page.evaluate(_FACTS)
            assert seen["wide"] <= 0 and not seen["clipped"], seen
            page.screenshot(path=str(shots / f"{engine}-2-circle-editor.png"), animations="disabled")
            page.locator(f'.ui-model-options:not([hidden]) .ui-model-option[data-model-value="{GPT}"]').click()
            assert field.input_value() == GPT
            page.click('.circle-fold[data-circle="team"] [data-circles-act="save"]')
            page.wait_for_function("""() => document.querySelector('.circle-fold[data-circle="team"] summary .circle-head-count')?.innerText.includes('model gpt-6')""", timeout=10_000)
            assert writes == [("circle", "team", {"model": GPT, "expected_revision": 3})], writes

            # The place sheet of a place that inherits: the empty field says whose model it uses.
            page.click('[data-place-open="alpha"]')
            page.wait_for_selector("dialog[open] .place-more", timeout=10_000)
            page.click("dialog[open] .place-more > summary")
            model = page.locator('dialog[open] [data-place-draft="model"]')
            assert model.input_value() == "" and model.get_attribute("placeholder") == "Uses Team's model: gpt-6"
            assert page.locator("#place-model-help").inner_text() == "The model it thinks with when it wakes here; empty uses Team's model, gpt-6."
            page.evaluate(_TO_END)
            seen = page.evaluate(_FACTS)
            assert seen["wide"] <= 0 and not seen["clipped"], seen
            page.screenshot(path=str(shots / f"{engine}-3-place-inherits.png"), animations="disabled")
            page.click("dialog[open] [data-place-close]")

            # A place with its own model: clearing the field returns it to the circle's.
            page.click('[data-place-open="beta"]')
            page.wait_for_selector("dialog[open] .place-more", timeout=10_000)
            page.click("dialog[open] .place-more > summary")
            model = page.locator('dialog[open] [data-place-draft="model"]')
            assert model.input_value() == GPT
            model.fill("")
            page.click('dialog[open] [data-place-act="save-model"]')
            page.wait_for_function("() => document.querySelector('dialog[open]')?.innerText.includes(\"Now uses Team's model: gpt-6.\")", timeout=10_000)
            assert writes[-1] == ("place", "beta", {"model": "", "expected_revision": 2}), writes
            page.evaluate(_TO_END)
            page.screenshot(path=str(shots / f"{engine}-4-place-cleared.png"), animations="disabled")
            page.click("dialog[open] [data-place-close]")
            page.wait_for_function("""() => !document.querySelector('[data-place-open="beta"] .consciousness-place-facts').innerText.includes('model')""", timeout=10_000)
            assert page.evaluate(_FACTS)["own"] is None, "no place keeps its own model now: the circle says nothing"

            # In a circle without a model the default is the consciousness model, named.
            page.click('.circle-fold[data-circle="home"] > summary')
            page.click('[data-place-open="gamma"]')
            page.wait_for_selector("dialog[open] .place-more", timeout=10_000)
            page.click("dialog[open] .place-more > summary")
            assert page.locator('dialog[open] [data-place-draft="model"]').get_attribute("placeholder") == "Uses the consciousness model: gpt-6-astra"
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_long_circle_and_model_names_hold_on_a_phone(direct_server_with_data, engine, tmp_path):  # noqa: F811
    """Real model names are long and so are circle names: at 390 px the head's count goes under the name and wraps
    there, and a place row that shows its overriding model wraps its facts; nothing is wider than the screen."""
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    shots = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(tmp_path)))
    shots.mkdir(parents=True, exist_ok=True)
    kimi, argon, opus = "moonshotai/kimi-k3-thinking-preview", "google/gemini-4-argon-high", "anthropic::claude-opus-5.5"
    circles = [_circle("team", "Customer research and partner support desk", kimi, 3), _circle("home", "Home and family errands", argon, 4)]
    places = [
        _place("alpha", "Chat · the partners' long-named working channel", "team", "", {"value": kimi, "layer": "circle"}),
        _place("beta", "Chat · beta", "team", argon, {"value": argon, "layer": "place"}, state="paused"),
        _place("delta", "Chat · delta", "team", opus, {"value": opus, "layer": "place"}),
        _place("gamma", "Chat · gamma", "home", "", {"value": argon, "layer": "circle"}),
    ]
    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 390, "height": 844})
        try:
            page.route("**/api/places", lambda route: route.fulfill(json={
                "ok": True, "places": places, "circles": circles, "migration_problems": [],
                "connectors": [{"connector": "chat-bridge", "label": "Chat", "destination": "vendor:chat",
                                "readiness": {"text": "Connector on", "tone": "ok"}}]}) if route.request.method == "GET" else route.continue_())
            page.route("**/api/model-catalog*", lambda route: route.fulfill(json=_catalog()))
            page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            page.wait_for_selector("#chat-input", timeout=30_000)
            page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-circles', {detail: {circle: 'team'}}))")
            page.wait_for_selector('.circle-fold[data-circle="team"][open] [data-place-open="delta"]', timeout=30_000)
            page.wait_for_timeout(400)
            seen = page.evaluate(_HOLDS)
            assert seen["wide"] <= 0 and not seen["out"] and seen["head"] <= 0, seen
            assert seen["count"] == "3 places · 1 paused · model kimi-k3-thinking-preview", seen
            assert seen["name"] == "Customer research and partner support desk" and seen["nameBox"]["width"] >= 150, \
                ("the count went under the name: the name keeps its line", seen)
            assert seen["countBox"]["right"] <= 390 and seen["countBox"]["left"] >= 0, seen
            assert seen["rows"]["beta"]["facts"].endswith("· model gemini-4-argon-high"), seen
            assert seen["rows"]["delta"]["facts"].endswith("· model claude-opus-5.5") and "model" not in seen["rows"]["alpha"]["facts"], seen
            assert all(row["cut"] <= 0 and row["over"] <= 0 for row in seen["rows"].values()), ("a row's facts wrap, never cut", seen)
            page.screenshot(path=str(shots / f"{engine}-circles-long-names.png"), animations="disabled")
            # Closed heads too: the other circle's count beside or under its name.
            page.click('.circle-fold[data-circle="team"] > summary')
            page.wait_for_timeout(300)
            closed = page.evaluate(_HOLDS)
            assert closed["wide"] <= 0 and not closed["out"] and closed["head"] <= 0, closed
            page.screenshot(path=str(shots / f"{engine}-circles-long-names-closed.png"), animations="disabled")
        finally:
            browser.close()


# An open circle's words: their box, the line box, the shared fade (the mask the clipped words wear), More, and where
# the first place starts.
_WORDS = """() => {
    const facts = (id) => {
        const words = document.querySelector(`[data-circle-words="${id}"]`);
        if (!words || !words.getClientRects().length) return null;
        const style = getComputedStyle(words), more = words.parentElement.querySelector('[data-circles-act="more"]');
        return { height: words.getBoundingClientRect().height, line: parseFloat(style.lineHeight),
            clipped: words.hasAttribute('data-fold-clipped'), mask: style.webkitMaskImage || style.maskImage || 'none',
            more: { text: more.textContent, shown: more.getClientRects().length > 0, expanded: more.getAttribute('aria-expanded') },
            chip: words.parentElement.querySelector('.ui-chip')?.textContent || null };
    };
    const place = document.querySelector('.circle-fold[open] [data-place-open]');
    return { team: facts('team'), home: facts('home'), firstPlace: place ? place.getBoundingClientRect().top : null,
        wide: document.documentElement.scrollWidth - window.innerWidth };
}"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_long_circle_words_fold_to_three_lines_and_more_reads_them_whole(direct_server_with_data, engine, tmp_path):  # noqa: F811
    """Owner decision 27.11.2026: an open circle's long words fold to three lines that fade on the shared edge, with a quiet
    More beside them, so a phone shows the circle's places on its first screen; More reads them whole in place and Less
    folds them again, a repaint keeps either, short words get neither, and Edit holds the words whole."""
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    shots = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(tmp_path)))
    shots.mkdir(parents=True, exist_ok=True)
    words = " ".join(["Who is here: the team, its partners and their questions; answer by the facts, keep money out."] * 6)
    circles = [{**_circle("team", "Team", "", 3), "text": words},
               {**_circle("home", "Home", "", 4), "text": "Family errands.", "text_author": "ouroboros"}]
    places = [_place("alpha", "Chat · alpha", "team", "", {"value": ASTRA, "layer": "consciousness"}),
              _place("gamma", "Chat · gamma", "home", "", {"value": ASTRA, "layer": "consciousness"})]
    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 390, "height": 844})
        try:
            page.route("**/api/places", lambda route: route.fulfill(json={
                "ok": True, "places": places, "circles": circles, "migration_problems": [],
                "connectors": [{"connector": "chat-bridge", "label": "Chat", "destination": "vendor:chat",
                                "readiness": {"text": "Connector on", "tone": "ok"}}]}) if route.request.method == "GET" else route.continue_())
            page.route("**/api/model-catalog*", lambda route: route.fulfill(json=_catalog()))
            page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            page.wait_for_selector("#chat-input", timeout=30_000)
            page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-circles', {detail: {circle: 'team'}}))")
            page.wait_for_selector('.circle-fold[data-circle="team"][open] [data-circle-words="team"][data-fold-clipped]', timeout=30_000)
            folded = page.evaluate(_WORDS)["team"]
            assert abs(folded["height"] - 3 * folded["line"]) <= 1, ("three line boxes", folded)
            assert folded["mask"] != "none", ("the last line fades on the shared edge", folded)
            assert folded["more"] == {"text": "More", "shown": True, "expanded": "false"}, folded
            seen = page.evaluate(_WORDS)
            assert seen["firstPlace"] is not None and seen["firstPlace"] < 844 and seen["wide"] <= 0, \
                ("the circle's first place is on the phone's first screen", seen)
            page.screenshot(path=str(shots / f"{engine}-circle-words-folded.png"), animations="disabled")

            # From the keyboard (WebKit gives a pressed button no focus): the repaint keeps focus on the door it pressed.
            page.focus('[data-circles-act="more"][data-circle="team"]')
            page.keyboard.press("Enter")
            page.wait_for_selector('[data-circle-words="team"][data-unfolded]', timeout=10_000)
            whole = page.evaluate(_WORDS)["team"]
            assert whole["height"] > 3 * whole["line"] + 1 and not whole["clipped"] and whole["mask"] == "none", whole
            assert whole["more"] == {"text": "Less", "shown": True, "expanded": "true"}, whole
            assert page.evaluate("() => document.activeElement?.dataset?.circlesAct") == "more", "focus stays on its door"
            page.screenshot(path=str(shots / f"{engine}-circle-words-whole.png"), animations="disabled")
            # A repaint (another surface opens the circle again) keeps the words whole.
            page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-circles', {detail: {circle: 'team'}}))")
            page.wait_for_timeout(300)
            again = page.evaluate(_WORDS)["team"]
            assert again["more"]["text"] == "Less" and not again["clipped"], again
            page.click('[data-circles-act="more"][data-circle="team"]')
            page.wait_for_selector('[data-circle-words="team"][data-fold-clipped]', timeout=10_000)

            # Short words: no fold, no More; Ouroboros's words keep their author's chip.
            page.click('.circle-fold[data-circle="home"] > summary')
            page.wait_for_selector('.circle-fold[data-circle="home"][open] [data-circle-words="home"]', timeout=10_000)
            page.wait_for_timeout(300)
            home = page.evaluate(_WORDS)["home"]
            assert not home["clipped"] and home["mask"] == "none" and not home["more"]["shown"], home
            assert home["chip"] == "written by Ouroboros", home

            # Edit holds the words whole in its field.
            page.click('.circle-fold[data-circle="team"] > summary')
            page.click('.circle-fold[data-circle="team"] [data-circles-act="edit"]')
            assert page.locator('[data-circles-draft="team:text"]').input_value() == words
        finally:
            browser.close()


@pytest.fixture(params=["chromium", "webkit"])
def spa_ui(request, monkeypatch):
    """The real SPA over a static server, no app boot: the test answers the reads its case needs, and any page error
    fails it (tests/ui_console_errors.py)."""
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    ui = request.getfixturevalue("subscription_ui")
    ui["engine"] = request.param
    return ui


def _open_circles(ui, circles, viewport, places=(), telegram=False):
    page = ui["new_page"](viewport=viewport)
    # Window `error` events from before any page script runs: `pageerror` does not carry a ResizeObserver loop in every
    # engine (tests/test_composer_resize_loop_browser.py records them the same way).
    page.add_init_script("window.__windowErrors = []; addEventListener('error', (e) => window.__windowErrors.push(String(e.message)));")
    if telegram:  # the repository's Telegram WebApp stand-in, bound by the app's own host adapter (host_telegram.js)
        page.add_init_script(telegram_sdk())
    page.route("**/api/places", lambda route: route.fulfill(json={
        "ok": True, "places": list(places), "circles": circles, "migration_problems": [], "connectors": []})
        if route.request.method == "GET" else route.continue_())
    page.route("**/api/model-catalog*", lambda route: route.fulfill(json=_catalog()))
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#chat-input", timeout=30_000)
    return page


def test_an_open_circles_fold_is_drawn_without_a_resize_observer_loop(spa_ui):
    """An open circle's long words (owner decision 27.11.2026, #4372 item 1) fold to three lines with More, measured by the
    page's observer of their box. What it decides is drawn on the next frame, never inside the observer's delivery where
    the door's foot grows the page other observers watch: neither engine reports a ResizeObserver loop (WebKit did as
    the owner's long words gained their foot), and the fold, More and Less still work."""
    words = " ".join(["Who is here: the team, its partners and their questions; answer by the facts, keep money out."] * 6)
    page = _open_circles(spa_ui, [{**_circle("team", "Team", "", 3), "text": words},
                                  {**_circle("home", "Home", "", 4), "text": "Family errands."}], {"width": 390, "height": 844})
    more = '[data-circles-act="more"][data-circle="team"]'
    page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-circles', {detail: {circle: 'team'}}))")
    page.wait_for_selector(f'[data-circle-words="team"][data-fold-clipped] ~ .place-note-foot {more}', timeout=30_000)
    page.click(more)
    page.wait_for_selector('[data-circle-words="team"][data-unfolded]', timeout=10_000)
    page.click(more)
    page.wait_for_selector('[data-circle-words="team"][data-fold-clipped]', timeout=10_000)
    page.click('.circle-fold[data-circle="home"] > summary')
    page.wait_for_selector('.circle-fold[data-circle="home"][open] [data-circle-words="home"]', timeout=10_000)
    page.click('.circle-fold[data-circle="team"] > summary')
    page.wait_for_selector('.circle-fold[data-circle="team"][open] [data-circle-words="team"][data-fold-clipped]', timeout=10_000)
    page.evaluate("() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    assert page.is_visible(more) and page.inner_text(more) == "More"
    errors = page.evaluate("() => window.__windowErrors")
    assert not [error for error in errors if "ResizeObserver loop" in error], errors


# One open circle's words: their box against their whole height, their own line box, the fold mark and whether More shows.
_LINES = """(id) => { const words = document.querySelector(`.circle-fold[open] [data-circle-words="${id}"]`);
    const more = words.parentElement.querySelector('[data-circles-act="more"]');
    return {height: words.clientHeight, whole: words.scrollHeight, line: parseFloat(getComputedStyle(words).lineHeight),
            clipped: words.hasAttribute('data-fold-clipped'), more: more.getClientRects().length > 0}; }"""


def test_a_readers_own_line_spacing_folds_three_whole_lines(spa_ui):
    """The fold of an open circle's words (owner decision 27.11.2026, #4372 item 1: three lines, More only while they run
    longer) is three of the words' own line boxes, as the page measures them: with a reader's own spacing (a user style
    of 2) three lines read whole with no More and a fourth folds them with More. The review's double-spaced reader lost
    the third line with no More to read it."""
    lines = ["First instruction", "Second instruction", "Third instruction", "Fourth instruction"]
    page = _open_circles(spa_ui, [{**_circle("team", "Team", "", 3), "text": "\n".join(lines[:3])},
                                  {**_circle("home", "Home", "", 4), "text": "\n".join(lines)}], {"width": 1280, "height": 900})
    page.add_style_tag(content=".circle-words-text > p { line-height: 2 !important; }")
    page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-circles', {detail: {circle: 'team'}}))")
    page.wait_for_selector('.circle-fold[data-circle="team"][open] [data-circle-words="team"]', timeout=30_000)
    page.evaluate("() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    three = page.evaluate(_LINES, "team")
    assert three["line"] >= 27 and abs(three["height"] - 3 * three["line"]) <= 1, ("the reader's own spacing", three)
    assert three["whole"] <= three["height"] + 1 and not three["clipped"] and not three["more"], ("three lines whole", three)
    page.click('.circle-fold[data-circle="home"] > summary')
    page.wait_for_selector('.circle-fold[data-circle="home"][open] [data-circle-words="home"][data-fold-clipped]', timeout=10_000)
    four = page.evaluate(_LINES, "home")
    assert abs(four["height"] - 3 * four["line"]) <= 1 and four["whole"] > four["height"] + 1 and four["more"], ("a fourth folds", four)


# The place sheet's Disconnect question in a real engine (owner decision 27.11.2026, #4373 item 2). The sheet is a native
# modal: whatever lies outside it is painted under it and inert, so a question mounted in the page's body could be seen
# through its veil and pressed by nothing. What the question shows, which control a press at each button's centre reaches,
# where the focus is, whether the sheet under it is inert, and what was written.
_OPEN_SHEET = """async (raw) => {
    const [{ openPlaceSheet }, { normalizePlace }] = await Promise.all([import('/static/modules/place_sheet.js'), import('/static/modules/consciousness_api.js')]);
    window.__deletes = [];
    window.__sheet = openPlaceSheet(normalizePlace(raw), { circles: [], readRooms: async () => ({ rooms: [] }),
        disconnect: async (id, revision) => { window.__deletes.push([id, revision]); return true; } });
    return document.querySelectorAll('dialog[open]').length;
}"""
_QUESTION = """() => {
    const sheet = document.querySelector('dialog[open].place-sheet'), question = document.querySelector('.confirm-dialog');
    const hit = (selector) => { const el = question?.querySelector(selector); if (!el) return null; const r = el.getBoundingClientRect();
        const at = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2); return Boolean(at && el.contains(at)); };
    const active = document.activeElement;
    return { sheets: document.querySelectorAll('dialog[open]').length, question: Boolean(question), inside: Boolean(sheet?.contains(question)),
        title: question?.querySelector('h3')?.textContent || null, name: sheet?.querySelector('[data-place-label]')?.textContent || null,
        hit: { keep: hit('[data-confirm-cancel]'), disconnect: hit('[data-confirm-ok]') },
        focus: active?.closest?.('.confirm-dialog') ? active.textContent.trim() : (active?.dataset?.placeAct || active?.tagName || null),
        inert: Boolean(sheet?.querySelector('.document-reader-panel')?.inert), deletes: window.__deletes || [] };
}"""
# A point of the dimmed area around the question (its veil), outside the question's box.
_VEIL = """() => { const x = 6, y = innerHeight - 6;
    return { x, y, veil: document.elementFromPoint(x, y) === document.querySelector('.confirm-dialog-backdrop') }; }"""
_SHEET_CANCEL = "() => document.querySelector('dialog[open].place-sheet').dispatchEvent(new Event('cancel', {cancelable: true}))"


@pytest.mark.parametrize("viewport", [{"width": 1280, "height": 900}, {"width": 390, "height": 844}], ids=["desk", "phone"])
def test_disconnect_asks_over_the_place_sheet_and_back_or_escape_closes_only_the_question(spa_ui, viewport):
    """Disconnect asks in the shared confirmation, inside the place sheet's own top layer: both its buttons take a press at
    their centre, Keep it has the first focus, Tab stays in the question, the sheet under it is inert. One Escape, the
    browser's Back (the sheet a layer, the question one more over it), Keep it, a press on the dimmed area, a right-click
    there then Escape, and the sheet's own native cancel (the system's Back) each close only the question, write nothing
    and give the focus back to Disconnect (review A2, N1); with no question open the sheet's cancel closes the sheet as
    before. Disconnect writes once, with the revision shown, and the sheet closes. Telegram's own Back is the next test's."""
    page = _open_circles(spa_ui, [], viewport)
    raw = _place("design", "Design room", "team", "", {"value": "", "layer": "consciousness"}, revision=5)
    assert page.evaluate(_OPEN_SHEET, raw) == 1
    ask = 'dialog[open].place-sheet [data-place-act="disconnect"]'
    question = '.confirm-dialog'

    def asked():
        page.click(ask)
        page.wait_for_selector(question, timeout=10_000)
        state = page.evaluate(_QUESTION)
        print(json.dumps({"disconnect_question": state, "engine": spa_ui["engine"], "viewport": viewport}))
        assert state["question"] and state["sheets"] == 1, state
        assert state["hit"] == {"keep": True, "disconnect": True}, ("both answers take a press over the native modal", state)
        assert state["inside"] and state["focus"] == "Keep it" and state["inert"], state
        assert state["title"] == f"Disconnect {state['name']}?", state

    def closed_only_the_question(how):
        page.wait_for_selector(question, state="detached", timeout=10_000)
        state = page.evaluate(_QUESTION)
        print(json.dumps({how: state}))
        assert state["sheets"] == 1 and not state["question"], (how, "only the question closes", state)
        assert state["focus"] == "disconnect" and not state["inert"] and state["deletes"] == [], (how, state)

    asked()
    # Safari's Tab reaches only fields unless "Press Tab to highlight each item" is on; Option+Tab reaches every control.
    tab = "Alt+Tab" if spa_ui["engine"] == "webkit" else "Tab"
    for _ in range(3):
        page.keyboard.press(tab)
        assert page.evaluate("() => Boolean(document.activeElement?.closest('.confirm-dialog'))"), "Tab stays in the question"
    page.keyboard.press("Escape")
    closed_only_the_question("escape")
    asked()
    page.evaluate("() => history.back()")  # the browser's Back: the open sheet is a layer, the question one more over it
    closed_only_the_question("back")
    asked()
    page.click(f"{question} [data-confirm-cancel]")
    closed_only_the_question("keep")
    # The dimmed area takes a press as Cancel and keeps the focus in the question until then; a right-click there and the
    # sheet's own cancel (Android's Back, a close watcher) reach the question, never the sheet (review A2, N1).
    asked()
    veil = page.evaluate(_VEIL)
    assert veil["veil"], ("the point lies on the dimmed area", veil)
    page.mouse.click(veil["x"], veil["y"])
    page.wait_for_selector(question, state="detached", timeout=10_000)
    shot(page, f"veil-{spa_ui['engine']}-{viewport['width']}")
    closed_only_the_question("dimmed area")
    asked()
    page.mouse.click(veil["x"], veil["y"], button="right")
    assert page.evaluate("() => Boolean(document.activeElement?.closest('.confirm-dialog'))"), "a right-click there keeps the focus in it"
    page.keyboard.press("Escape")
    closed_only_the_question("right-click, then Escape")
    asked()
    page.evaluate(_SHEET_CANCEL)
    closed_only_the_question("the sheet's cancel")
    # With no question open, the sheet's own ways out are its own again: its cancel closes it.
    page.evaluate(_SHEET_CANCEL)
    page.wait_for_function("() => !document.querySelector('dialog[open].place-sheet')", timeout=10_000)
    assert page.evaluate(_OPEN_SHEET, raw) == 1
    asked()
    page.click(f"{question} [data-confirm-ok]")
    page.wait_for_function("() => !document.querySelector('dialog[open].place-sheet')", timeout=10_000)
    done = page.evaluate("() => ({ sheets: document.querySelectorAll('dialog[open]').length, deletes: window.__deletes })")
    assert done == {"sheets": 0, "deletes": [["design", 5]]}, done


# Telegram's host control as the adapter drives it (host_telegram.js, on the repository's WebApp stand-in): whether
# Telegram draws its Back (else its Close), and what is open under it.
_TELEGRAM = """() => ({ back: Telegram.WebApp.BackButton.isVisible, host: document.documentElement.dataset.telegramBack || null,
    sheet: Boolean(document.querySelector('dialog[open].place-sheet')), question: Boolean(document.querySelector('.confirm-dialog')),
    focus: document.activeElement?.dataset?.placeAct || document.activeElement?.tagName || null })"""


def test_telegram_shows_back_over_a_place_sheet_opened_from_circles_and_each_press_closes_one_thing(spa_ui):
    """In Telegram's fullscreen (owner decision 27.11.2026, #4373 item 2; review A1) Circles from the navigation lies over
    the room, so Telegram shows its Back; the open sheet of a place's row is a layer over Circles, and asking Disconnect
    adds the question over it. A press on Telegram's own Back (the adapter's control, not the app's Back called directly)
    closes the question alone and writes nothing, the next one the sheet, the last one Circles, and Telegram shows Close."""
    raw = _place("design", "Design room", "team", "", {"value": "", "layer": "consciousness"}, revision=5)
    page = _open_circles(spa_ui, [_circle("team", "Team", "", 3)], {"width": 390, "height": 844}, places=[raw], telegram=True)
    writes = []
    page.route("**/api/places/*/rooms", lambda route: route.fulfill(json={
        "place_id": "design", "rooms": [], "coverage": {"discovery": "arrivals", "importing": False, "gaps": False}}))
    page.route("**/api/places/design", lambda route: (writes.append(route.request.method), route.fulfill(json={"ok": True})))
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'", timeout=10_000)
    # Circles from the navigation (a sidebar or drawer choice: no jump stays under it), then the place's row.
    page.evaluate("() => document.querySelector('[data-nav-page=\"circles\"]').click()")
    fold = '.circle-fold[data-circle="team"]'
    page.wait_for_selector(f"#page-circles.active {fold}", timeout=30_000)
    if not page.evaluate(f"() => document.querySelector('{fold}').open"):
        page.click(f"{fold} > summary")
    page.wait_for_selector(f'{fold}[open] [data-place-open="design"]', timeout=10_000)
    entry = page.evaluate(_TELEGRAM)
    assert entry["back"] is True and entry["host"] == "back", ("Circles lies over the room: Telegram's Back closes it", entry)
    page.click(f'{fold} [data-place-open="design"]')
    page.wait_for_selector("dialog[open].place-sheet", timeout=10_000)
    page.click('dialog[open] [data-place-act="disconnect"]')
    page.wait_for_selector(".confirm-dialog", timeout=10_000)
    asked = page.evaluate(_TELEGRAM)
    facts(f"tg-direct-{spa_ui['engine']}", asked)
    shot(page, f"tg-direct-{spa_ui['engine']}")
    assert asked["back"] is True and asked["host"] == "back" and asked["sheet"] and asked["question"], (
        "over the sheet and its question Telegram shows its Back", asked)
    page.evaluate("() => Telegram.WebApp.BackButton.callback()")  # a press on Telegram's Back
    page.wait_for_selector(".confirm-dialog", state="detached", timeout=10_000)
    first = page.evaluate(_TELEGRAM)
    assert first["sheet"] and not first["question"] and first["back"] is True, ("the first press closes the question alone", first)
    assert first["focus"] == "disconnect" and writes == [], (first, writes)
    page.evaluate("() => Telegram.WebApp.BackButton.callback()")
    page.wait_for_function("() => !document.querySelector('dialog[open].place-sheet')", timeout=10_000)
    second = page.evaluate(_TELEGRAM)
    assert second["back"] is True and page.locator(f"#page-circles.active {fold}[open]").is_visible(), (
        "the next press closes the sheet alone, over Circles as they stood", second)
    page.evaluate("() => Telegram.WebApp.BackButton.callback()")
    page.wait_for_function("() => !Telegram.WebApp.BackButton.isVisible", timeout=10_000)
    last = page.evaluate(_TELEGRAM)
    assert last["host"] == "close" and not page.locator("html").get_attribute("data-place-open") and writes == [], (
        "the last press closes Circles; Telegram shows Close", last, writes)


# What a long name leaves the question under it: the body's height against its words, the sentence's own height, and
# whether a press at a part's centre (once scrolled into view, as a person scrolls the veil) reaches it.
_READ = """() => { const q = document.querySelector('.confirm-dialog'), body = q.querySelector('.ui-modal-body');
    const sentence = q.querySelector('[data-confirm-body]');
    return { title: q.querySelector('h3').textContent.length, body: body.clientHeight, whole: body.scrollHeight,
        sentence: sentence.getBoundingClientRect().height, box: Math.round(q.getBoundingClientRect().height), window: innerHeight }; }"""
_REACHED = """(selector) => { const el = document.querySelector(`.confirm-dialog ${selector}`), r = el.getBoundingClientRect();
    const at = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2); return Boolean(at && el.contains(at)); }"""
# A wide-script name of 160 characters (a group chat named in Chinese: "Northern studio planning: partners, suppliers
# and the weekly review of every site's open orders, deliveries and invoices", said again).
LONG_NAME = "北方工作室规划：合作伙伴、供应商以及每周审查所有站点的未结订单、交付和发票。北方工作室规划：合作伙伴、供应商以及每周审查所有站点的未结订单、交付和发票。北方工作室规划：合作伙伴、供应商以及每周审查所有站点的未结订单、交付和发票。北方工作室规划：合作伙伴、供应商以及每周审查所有站点的未结订单、交付和发票。北方工作室规划："


@pytest.mark.parametrize("viewport", [{"width": 844, "height": 235}, {"width": 422, "height": 195}], ids=["landscape", "zoomed"])
def test_a_long_name_never_takes_the_height_of_what_disconnect_does(spa_ui, viewport):
    """A place's long name in Disconnect's title (owner decision 27.11.2026, #4373 item 2; review A3) wraps over several
    lines in a short landscape window (and at a larger interface size). The question grows to its words and the veil
    scrolls: the sentence that says what stops and what stays keeps its whole height, and each answer and the sentence,
    scrolled into view, take a press at their centre. The capped box gave that sentence a scrollport of no height."""
    page = _open_circles(spa_ui, [], viewport)
    raw = _place("design", LONG_NAME, "team", "", {"value": "", "layer": "consciousness"}, revision=5)
    assert page.evaluate(_OPEN_SHEET, raw) == 1
    page.click('dialog[open].place-sheet [data-place-act="disconnect"]')
    page.wait_for_selector(".confirm-dialog", timeout=10_000)
    read = page.evaluate(_READ)
    facts(f"long-{spa_ui['engine']}-{viewport['width']}", read)
    shot(page, f"long-{spa_ui['engine']}-{viewport['width']}")
    assert read["title"] > 160, ("a long title", read)
    assert read["body"] >= read["whole"] - 1 and read["sentence"] >= 16, ("the sentence keeps its whole height", read)
    assert read["box"] > read["window"], ("the question grows past the short window, and the veil scrolls", read)
    for part in ("[data-confirm-body]", "[data-confirm-cancel]", "[data-confirm-ok]"):
        page.locator(f".confirm-dialog {part}").scroll_into_view_if_needed()
        assert page.evaluate(_REACHED, part), (part, "reached once scrolled into view")
    page.click(".confirm-dialog [data-confirm-cancel]")
    page.wait_for_selector(".confirm-dialog", state="detached", timeout=10_000)
    assert page.evaluate("() => window.__deletes") == []


# The sheet over a place whose first Disconnect the server refuses as changed elsewhere (its 409 with the place as it
# stands), the next one answered.
_OPEN_REFUSED = """async (raw) => {
    const [{ openPlaceSheet }, { normalizePlace }] = await Promise.all([import('/static/modules/place_sheet.js'), import('/static/modules/consciousness_api.js')]);
    window.__deletes = [];
    window.__sheet = openPlaceSheet(normalizePlace(raw), { circles: [], readRooms: async () => ({ rooms: [] }),
        disconnect: async (id, revision) => {
            window.__deletes.push([id, revision]);
            if (window.__deletes.length > 1) return true;
            const error = new Error('Changed elsewhere');
            error.status = 409;
            error.body = { code: 'place_revision_conflict', place: { ...raw, revision: revision + 1, state: 'paused' } };
            throw error;
        } });
    return document.querySelectorAll('dialog[open]').length;
}"""


def test_disconnect_refused_as_changed_asks_again_saying_why(spa_ui):
    """The server refuses a Disconnect because the place changed elsewhere (owner decision 27.11.2026, #4373 item 2;
    review A4, N2): the question asked again about the place as it stands says, in its own words, that it changed and
    nothing was disconnected, before what Disconnect does; Keep it has the first focus. On a phone the sheet's own
    warning lies far above, under the question."""
    page = _open_circles(spa_ui, [], {"width": 390, "height": 844})
    raw = _place("design", "Design room", "team", "", {"value": "", "layer": "consciousness"}, revision=4)
    assert page.evaluate(_OPEN_REFUSED, raw) == 1
    page.click('dialog[open].place-sheet [data-place-act="disconnect"]')
    page.wait_for_selector(".confirm-dialog", timeout=10_000)
    first = page.inner_text(".confirm-dialog [data-confirm-body]")
    assert "changed" not in first and first.startswith("It stops hearing and acting here."), first
    page.click(".confirm-dialog [data-confirm-ok]")
    page.wait_for_function("() => window.__deletes.length === 1 && Boolean(document.querySelector('.confirm-dialog'))", timeout=10_000)
    again = page.evaluate("""() => ({ words: document.querySelector('.confirm-dialog [data-confirm-body]').innerText,
        focus: document.activeElement?.closest('.confirm-dialog') ? document.activeElement.textContent.trim() : null })""")
    facts(f"again-{spa_ui['engine']}", again)
    shot(page, f"again-{spa_ui['engine']}")
    assert again["words"].startswith("This place changed elsewhere while you were deciding; nothing was disconnected."), again
    assert "It stops hearing and acting here." in again["words"] and again["focus"] == "Keep it", again
    page.click(".confirm-dialog [data-confirm-cancel]")
    page.wait_for_selector(".confirm-dialog", state="detached", timeout=10_000)
    assert page.evaluate("() => window.__deletes") == [["design", 4]]
    assert "Changed elsewhere; your text is kept." in page.inner_text("dialog[open].place-sheet [data-place-body]")


def test_a_place_removed_while_disconnect_asks_ends_the_question_on_the_sheets_close(spa_ui):
    """A place removed while Disconnect asks (another client's Disconnect, or this window's earlier one answered at last;
    owner decision 27.11.2026, #4373 item 2; review A5, N4) ends the question as a cancel: the sheet stays to say the place
    is disconnected, nothing is written, and the focus is on the sheet's Close, since Disconnect left with the place."""
    page = _open_circles(spa_ui, [], {"width": 390, "height": 844})
    raw = _place("design", "Design room", "team", "", {"value": "", "layer": "consciousness"}, revision=5)
    assert page.evaluate(_OPEN_SHEET, raw) == 1
    page.click('dialog[open].place-sheet [data-place-act="disconnect"]')
    page.wait_for_selector(".confirm-dialog", timeout=10_000)
    # The notice of its removal is handled as it arrives: the question has ended by the time it has been dispatched.
    page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:places-changed', {detail: {removed: true, placeId: 'design'}}))")
    gone = page.evaluate("""() => ({ question: Boolean(document.querySelector('.confirm-dialog')),
        sheets: document.querySelectorAll('dialog[open]').length, deletes: window.__deletes,
        said: document.querySelector('dialog[open].place-sheet [data-place-body]').innerText.includes('This place is disconnected.'),
        focus: document.activeElement?.hasAttribute('data-place-close') ? 'close' : document.activeElement?.tagName || null })""")
    assert gone == {"question": False, "sheets": 1, "deletes": [], "said": True, "focus": "close"}, gone
