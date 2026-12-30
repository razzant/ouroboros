"""The Costs limits save themselves: each is a setting row (settings_controls.js; DESIGN §4 "Status and chips").

The real SPA and the shared HTTP client in Chromium and WebKit, the Dashboard's Costs tab, with the settings endpoint
answered per scenario: typing a limit sends nothing, leaving its field (Tab or Enter) posts exactly that key, and the
row's result line, on a line of its own under the row's words and field, says what happened. No timer ends it (the browser clock moves
past any acknowledgement time). A refusal keeps the typed text and says the server's sentence; a value below the setup
contract's floor is refused in the row and never sent. Undo re-posts the old value with its token. Escape puts the saved
value back into a field typed in or refused and posts nothing. A refresh of the tab
writes a fresh value only into a field the owner is not in. A limit for each month is set and removed where it stands, and
the first card follows it, every date in the month's own zone. Light and dark, phone and window, and the 320 x 640 floor
without sideways scrolling.

LANE A: the save's `changes` receipt and `_meta.effects` are what the server answers once lane A lands; until then the
route below answers them. The assertions that need them ("was 200", Undo and its token) are marked LANE A; today's
server answers without a receipt, which a row says as "Saved" (checked too).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.test_subscription_setup_browser import subscription_ui as subscription_ui

pytestmark = [pytest.mark.ui_browser]
TOTAL, PER_TASK, ALLOWANCE = "TOTAL_BUDGET", "OUROBOROS_PER_TASK_COST_USD", "OUROBOROS_CONSCIOUSNESS_DAILY_USD"
ROUNDS, LIFETIME = "OUROBOROS_MAX_ROUNDS", "OUROBOROS_TASK_ABS_CEILING_SEC"
MONTH, ZONE = "OUROBOROS_MONTHLY_BUDGET_USD", "OUROBOROS_BUDGET_TIMEZONE"
# LANE A: when each key's change applies, as GET /api/settings `_meta.effects` says it.
EFFECTS = {TOTAL: "now", MONTH: "now", PER_TASK: "next_task", ALLOWANCE: "next_wake", ROUNDS: "next_task", LIFETIME: "next_task"}


@pytest.fixture(params=["chromium", "webkit"])
def costs_ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    ui = request.getfixturevalue("subscription_ui")
    ui["engine"] = request.param
    return ui


def _december(limit):
    """``accounting.month`` of a state body (``usage_days.month_facts``): December in Moscow, $27,799.996 spent, for the
    monthly sum the settings hold."""
    ruled = isinstance(limit, (int, float))
    return {"key": "2026-12", "zone": "Europe/Moscow", "limit_usd": limit if ruled else None, "counting": False,
            "spent_usd": 27799.996, "left_usd": limit - 27799.996 if ruled else None, "unpriced": 2,
            "lasts_until": "2026-12-31T02:24:00+00:00" if ruled else None, "starts_at": "2026-11-30T21:00:00+00:00",
            "resets_at": "2026-12-31T21:00:00+00:00", "since": "2026-11", "waiting": int(ruled and limit < 27799.996)}


def _open_costs(ui, *, width, theme, answers, height=844, mind=None, **context):
    """The Costs tab with a settings endpoint that answers each save from ``answers`` in order; a saved value is
    stored, so a later read shows it, and the state's month follows a stored monthly sum. ``mind``: what the state says
    of Consciousness beside its daily sum."""
    # This fixture's route serves a sparse settings dict; the real endpoint includes effective defaults.
    ui["settings"].update({TOTAL: 200, PER_TASK: 50, ALLOWANCE: 20, ROUNDS: "unlimited", LIFETIME: 3600})
    ui["settings"]["_meta"] = {**ui["settings"]["_meta"], "effects": EFFECTS}
    page = ui["new_page"](viewport={"width": width, "height": height}, color_scheme=theme, **context)
    saves = []
    if MONTH in ui["settings"]:
        page.route("**/api/state*", lambda route: route.fulfill(content_type="application/json", body=json.dumps({
            "sha": "", "supervisor_ready": True, "active_chat_activities": [], "projects": [],
            **({"bg_consciousness_state": {**mind, "daily_usd": ui["settings"][ALLOWANCE]}} if mind else {}),
            "accounting": {"available": True, "month": _december(ui["settings"][MONTH])}})))

    def settings(route):
        request = route.request
        if request.method != "POST":
            route.fallback()
            return
        body = request.post_data_json
        saves.append(body)
        status, answer = answers.pop(0)
        if status < 400:
            ui["settings"].update({key: value for key, value in body.items() if key != "if_unchanged"})
            ui["settings"]["_meta"]["tokens"] = {**ui["settings"]["_meta"].get("tokens", {}),
                                                 **{key: change["token"] for key, change in answer.get("changes", {}).items()}}
        route.fulfill(status=status, content_type="application/json", body=json.dumps(answer))

    page.route("**/api/settings", settings)
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)})")
    page.clock.install()
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    if width < 720:
        page.locator(".page.active [data-mobile-nav-toggle]:visible").click()
    page.click('[data-nav-page="dashboard"]')
    page.click('[data-dashboard-tab="costs"]')
    page.wait_for_function(f"document.getElementById('setting-{TOTAL}').value === '200'")
    page.wait_for_function("document.getElementById('costs-budget-help').textContent.includes('confirmed and estimated prices count')")
    return page, saves


def _line(page, key):
    """A row's result: its words (Undo included, the raw-text disclosure left out) and its tone."""
    return page.evaluate("""(key) => { const el = document.getElementById(`setting-${key}-result`);
        const said = [...el.childNodes].filter((node) => !node.classList?.contains('ui-result-details'))
            .map((node) => node.textContent).join('');
        return [said, el.dataset.tone || '']; }""", key)


def _says(page, key, words, tone):
    page.wait_for_function("([key, words]) => document.getElementById(`setting-${key}-result`).textContent.startsWith(words)",
                           arg=[key, words])
    assert _line(page, key) == [words, tone]


def _type(page, key, text, *, leave="Tab"):
    page.fill(f"#setting-{key}", text)
    page.press(f"#setting-{key}", leave)


def _beside_field(page, key):
    """The result is the row's own: a line of the row that holds the field, under its words and its field, never
    over them and never under the card (settings.css `.settings-row > .settings-row-result`, PR #3391)."""
    return page.evaluate("""(key) => { const result = document.getElementById(`setting-${key}-result`);
        const row = result.closest('[data-setting-row]'), field = document.getElementById(`setting-${key}`);
        const line = result.getBoundingClientRect(), words = row.querySelector(':scope > .ui-row-meta').getBoundingClientRect();
        return row.dataset.settingRow === key && row.contains(field) && result.parentElement === row && line.height > 0
            && line.top >= field.getBoundingClientRect().bottom - 1 && line.top >= words.bottom - 1; }""", key)


def _fits(page):
    return page.evaluate("""() => { const card = document.querySelector('.costs-budget');
        const box = card.getBoundingClientRect();
        const inside = [...card.querySelectorAll('[data-setting-row], [data-setting-control], [data-setting-no-limit], [data-setting-result]')]
            .filter((el) => el.getClientRects().length)
            .every((el) => { const r = el.getBoundingClientRect(); return r.left >= box.left - 1 && r.right <= box.right + 1; });
        return { page: document.documentElement.scrollWidth <= innerWidth, card: card.scrollWidth <= card.clientWidth + 1, inside }; }""")


def _presses(page, key):
    """The row's presses inside its lines (its own act, Undo), each with whether it answers along every line of its own
    words. They stand on neighbouring lines, and under a finger each reaches past its words (ui.css .ui-hit-area)."""
    return page.evaluate("""(key) => { const row = document.querySelector(`[data-setting-row="${key}"]`);
        row.scrollIntoView({ block: 'center' });
        return [...row.querySelectorAll('.ui-hit-area')].filter((el) => el.getClientRects().length).map((el) => [el.textContent,
            [...el.getClientRects()].every((line) => [.05, .5, .95].every((part) => document
                .elementFromPoint(line.left + line.width * part, line.top + line.height / 2)?.closest('.ui-hit-area') === el))]); }""", key)


def _shot(page, ui, name):
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")
    if root:
        Path(root).mkdir(parents=True, exist_ok=True)
        page.locator(".costs-budget").screenshot(path=str(Path(root) / f"costs-{name}-{ui['engine']}.png"))


@pytest.mark.parametrize("theme,width", [("dark", 1100), ("light", 390)])
def test_leaving_a_limit_saves_it_and_its_row_says_what_happened(costs_ui, theme, width):
    answers = [(200, {"status": "saved", "changes": {TOTAL: {"old": 200, "new": 250, "token": "b@1"}}}),  # LANE A
               (200, {"status": "saved", "changes": {TOTAL: {"old": 250, "new": 200, "token": "b@2"}}}),  # LANE A
               (200, {"status": "saved", "next_task_changed": True}),  # today's server: no receipt
               (400, {"error": "OUROBOROS_MAX_ROUNDS must be a positive integer or 'unlimited'.", "saved": False})]
    page, saves = _open_costs(costs_ui, width=width, theme=theme, answers=answers)
    tag = f"{width}-{theme}"
    page.fill(f"#setting-{TOTAL}", "250")
    assert saves == [], "typing saves nothing"
    page.press(f"#setting-{TOTAL}", "Tab")
    _says(page, TOTAL, "Saved · was 200 · Undo", "ok")  # LANE A: the receipt's old value and token
    assert saves == [{TOTAL: 250}], saves
    assert _beside_field(page, TOTAL), "the result is the row's own line, under its words and field"
    page.clock.fast_forward(10_000)
    assert _line(page, TOTAL) == ["Saved · was 200 · Undo", "ok"], "no timer ends a result"
    _shot(page, costs_ui, f"saved-{tag}")
    # Undo re-posts the old value with the installed value's token (LANE A).
    page.click(f"#setting-{TOTAL}-result [data-setting-undo]")
    _says(page, TOTAL, "Saved · was 250 · Undo", "ok")
    assert saves[-1] == {TOTAL: 200, "if_unchanged": {TOTAL: "b@1"}}, saves
    assert page.input_value(f"#setting-{TOTAL}") == "200"
    # Without a receipt (today's server) a save says only "Saved"; Enter leaves the field as Tab does.
    _type(page, PER_TASK, "51", leave="Enter")
    _says(page, PER_TASK, "Saved", "ok")
    assert saves[-1] == {PER_TASK: 51}, saves
    # Below the setup contract's floor: refused in the row, never sent, the typed text kept.
    _type(page, TOTAL, "0")
    _says(page, TOTAL, "Not saved. Enter a number, 0.01 or more.", "danger")
    assert len(saves) == 3, saves
    assert page.input_value(f"#setting-{TOTAL}") == "0"
    # The server refuses a bound it does not take: its own sentence, and the text stays.
    page.locator(".costs-budget summary", has_text="More limits").click()
    _type(page, ROUNDS, "0")
    _says(page, ROUNDS, "Not saved. OUROBOROS_MAX_ROUNDS must be a positive integer or 'unlimited'.", "danger")
    assert saves[-1] == {ROUNDS: 0}, saves
    assert page.input_value(f"#setting-{ROUNDS}") == "0"
    page.clock.fast_forward(10_000)
    assert _line(page, ROUNDS)[1] == "danger", "a refusal stays"
    _shot(page, costs_ui, f"refused-{tag}")
    # An edit of the row is a new subject: its last result goes.
    page.fill(f"#setting-{TOTAL}", "20")
    assert _line(page, TOTAL) == ["", ""]
    assert _fits(page) == {"page": True, "card": True, "inside": True}
    # Escape gives the typed field and the refused one their saved values back, and leaving them then sends nothing.
    for key, saved in ((TOTAL, "200"), (ROUNDS, "")):
        page.press(f"#setting-{key}", "Escape")
        assert page.input_value(f"#setting-{key}") == saved, key
        page.press(f"#setting-{key}", "Tab")
        assert _line(page, key) == ["", ""], key
    assert len(saves) == 4 and not answers


def test_a_refresh_never_rewrites_the_field_the_owner_is_in(costs_ui):
    page, saves = _open_costs(costs_ui, width=1100, theme="light", answers=[(200, {"status": "saved"})])
    refresh = "window.dispatchEvent(new CustomEvent('ouro:settings-updated', { detail: { source: 'settings' } }))"
    page.fill(f"#setting-{PER_TASK}", "")
    page.keyboard.type("75")
    costs_ui["settings"].update({TOTAL: 400, PER_TASK: 60, ALLOWANCE: 30})
    page.evaluate(refresh)  # what Settings' own save says to the other pages
    page.wait_for_function(f"document.getElementById('setting-{TOTAL}').value === '400'")
    assert page.input_value(f"#setting-{PER_TASK}") == "75", "the field the owner is typing in keeps its text"
    assert page.evaluate("document.activeElement.id") == f"setting-{PER_TASK}"
    assert page.input_value(f"#setting-{ALLOWANCE}") == "30"
    page.press(f"#setting-{PER_TASK}", "Tab")
    _says(page, PER_TASK, "Saved", "ok")
    assert saves == [{PER_TASK: 75}], saves
    # A field the owner is in but has not typed into is left alone too; once left, it takes the fresh value.
    page.focus(f"#setting-{ALLOWANCE}")
    costs_ui["settings"].update({ALLOWANCE: 35, TOTAL: 410})
    page.evaluate(refresh)
    page.wait_for_function(f"document.getElementById('setting-{TOTAL}').value === '410'")
    assert page.input_value(f"#setting-{ALLOWANCE}") == "30"
    page.focus(f"#setting-{TOTAL}")
    page.evaluate(refresh)
    page.wait_for_function(f"document.getElementById('setting-{ALLOWANCE}').value === '35'")
    assert saves == [{PER_TASK: 75}], "nothing was sent by a refresh"


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_limits_card_fits_a_320_by_640_screen(costs_ui, theme):
    answers = [(400, {"error": "OUROBOROS_TASK_ABS_CEILING_SEC must be a positive integer or 'unlimited'.", "saved": False})]
    page, saves = _open_costs(costs_ui, width=320, height=640, theme=theme, answers=answers)
    page.locator(".costs-budget summary", has_text="More limits").click()
    _type(page, LIFETIME, "0")
    _says(page, LIFETIME, "Not saved. OUROBOROS_TASK_ABS_CEILING_SEC must be a positive integer or 'unlimited'.", "danger")
    _type(page, TOTAL, "abc")
    _says(page, TOTAL, "Not saved. Enter a number, 0.01 or more.", "danger")
    assert saves == [{LIFETIME: 0}], saves
    assert _fits(page) == {"page": True, "card": True, "inside": True}
    _shot(page, costs_ui, f"320-{theme}")


@pytest.mark.parametrize("theme,width,height,zone", [("dark", 1100, 844, "America/New_York"), ("light", 320, 640, "Asia/Tokyo")])
def test_a_limit_for_each_month_is_set_and_removed_where_it_stands(costs_ui, theme, width, height, zone):
    """The reader's own zone goes with the sum, and no date on the page follows it: in New York this month of Moscow
    begins on November 30 and turns on December 31."""
    costs_ui["settings"][MONTH] = "unlimited"
    answers = [(200, {"status": "saved", "changes": {MONTH: {"old": "unlimited", "new": 40000, "token": "m@1"}}}),
               (200, {"status": "saved", "changes": {MONTH: {"old": 40000, "new": "unlimited", "token": "m@2"}}})]
    page, saves = _open_costs(costs_ui, width=width, height=height, theme=theme, answers=answers, timezone_id=zone,
                              has_touch=width == 320)
    said = "(words) => document.getElementById(words[0]).textContent === words[1]"
    remove = page.locator(f'.costs-budget [data-setting-row="{MONTH}"] [data-setting-no-limit]')
    page.wait_for_function("() => document.getElementById('cost-spent').textContent !== 'Reading\u2026'")
    assert page.text_content("#costs-meter-total") == "Total budget", "the state has said that no month rules"
    # A first sum from this zone would count from another midnight than the days are cut at: no amount is offered.
    assert page.text_content(f"#setting-{MONTH}-meta") == "Paid work stops when the month\N{RIGHT SINGLE QUOTATION MARK}s known spend reaches it."
    assert not remove.is_visible(), "nothing to remove yet"
    _type(page, MONTH, "40000", leave="Enter")
    _says(page, MONTH, "Saved · was no limit · Undo", "ok")
    assert saves == [{MONTH: 40000, ZONE: zone}], saves
    page.locator('[data-costs-view="month"] >> text=Full breakdown').click()  # the page opens on the month now; the card is a level further
    page.wait_for_function(said, arg=["costs-meter-total", "This month"])
    assert [page.text_content(f"#{name}") for name in ("cost-spent", "cost-of", "cost-left", "cost-when")] == [
        "$27,800", "of $40,000", "$12,200 left", "Lasts until about Dec\N{NO-BREAK SPACE}31. Starts over on January\N{NO-BREAK SPACE}1 (Europe/Moscow)."]
    assert page.text_content(f"#setting-{TOTAL}-meta") == "Used when no monthly limit is set."
    assert _presses(page, MONTH) == [["Remove the monthly limit", True], ["Undo", True]]
    assert _fits(page) == {"page": True, "card": True, "inside": True}
    _shot(page, costs_ui, f"month-{width}-{theme}")
    remove.click()
    _says(page, MONTH, "Saved · was 40000 · Undo", "ok")
    assert saves[-1] == {MONTH: "unlimited", "if_unchanged": {MONTH: "m@1"}}, saves  # over the sum its row showed
    page.wait_for_function(said, arg=["costs-meter-total", "Total budget"])
    assert [page.input_value(f"#setting-{MONTH}"), remove.is_visible(), page.locator("#cost-when").is_visible()] == ["", False, False]
    assert _fits(page) == {"page": True, "card": True, "inside": True}


HEAD = '[data-costs-view="month"] .costs-month-head'
DAY = '[data-costs-view="month"] .costs-day[data-day="2026-12-08"]'
# How far under the lead's own top the row of Consciousness and the calendar stand, in whole pixels.
UNDER = """() => { const [head, ...under] = ['.costs-month-head', '.costs-mind', '.costs-calendar']
    .map((name) => document.querySelector(`[data-costs-view="month"] ${name}`).getBoundingClientRect().top); return under.map((top) => Math.round(top - head)); }"""
# Whether the focus is in the day's sheet, and whether it draws a ring there.
RING = """() => { const at = document.activeElement; return [Boolean(at.closest('.costs-day-sheet')), getComputedStyle(at).outlineStyle !== 'none']; }"""


def _on_the_month(ui, width, *, limit=40000, answers=(), mind=None):
    """Costs as it opens under a monthly limit, over canned days: the eighth of December can be pressed whenever this runs."""
    ui["settings"][MONTH] = limit
    day = {"day": "2026-12-08", "spent_usd": 3530.0, "unpriced": 0, "pending_usd": 0}
    work = {"task_id": "w1", "name": "One work", "chat_id": 1, "spent_usd": 3530.0, "unpriced": 0}
    views = {"month": {"cost_month": {"available": True, "month": "2026-12", "today": "2026-12-22", "now": _december(limit), "spent_usd": 27799.996,
                                      "unpriced": 2, "days": [day], "no_days": None, "earlier_usd": 0}},
             "day": {"cost_day": {**day, "available": True, "zone": "Europe/Moscow", "works": [work], "consciousness": None, "outside": None, "more": None}}}

    def with_days(**context):
        page = ui["new_page"](**context)
        page.route("**/api/cost-breakdown?view=*", lambda route: route.fulfill(content_type="application/json", body=json.dumps(
            views["day" if "view=day" in route.request.url else "month"])))
        return page

    page, saves = _open_costs({**ui, "new_page": with_days}, width=width, theme="light", answers=list(answers), mind=mind, has_touch=width < 720)
    page.locator(DAY).wait_for()
    return page, saves


@pytest.mark.parametrize("width", [1100, 390])
def test_what_the_months_lead_says_moves_nothing_under_it(costs_ui, monkeypatch, width):
    """It keeps the room of its lines from the start: a refusal, a receipt, a sum nobody confirmed and the longer sentence of a
    passed limit stand in it, and so does the act beside an open field."""
    monkeypatch.setitem(EFFECTS, MONTH, "next_task")  # the longest receipt of this row
    receipt = {"status": "saved", "changes": {MONTH: {"old": 40000, "new": 50000, "token": "m@1"}}}
    page, saves = _on_the_month(costs_ui, width, answers=[(200, receipt), (502, {"error": "The reply was lost.", "saved": None})])
    rest = page.evaluate(UNDER)

    def typed(text, words):
        (page.tap if width < 720 else page.click)(f"{HEAD} [data-costs-number]")
        assert page.evaluate(UNDER) == rest, f"the open field before {text!r}, with Remove beside it"
        page.keyboard.type(text)
        page.keyboard.press("Enter")
        page.wait_for_function("([where, words]) => document.querySelector(where).textContent === words", arg=[f"{HEAD} [data-setting-result]", words])
        assert page.evaluate(UNDER) == rest, words

    typed("40k", "Not saved. Enter a number, 0.01 or more.")
    page.keyboard.press("Escape")
    typed("50000", "Saved · applies to new tasks · was $40,000 · Undo")
    typed("60000", "$60,000 is not confirmed yet")
    assert [save[MONTH] for save in saves] == [50000, 60000]
    over, _ = _on_the_month(costs_ui, width, limit=27799)
    over.wait_for_function("(where) => document.querySelector(where).textContent.startsWith('Over the limit by less than $1.')",
                           arg=f"{HEAD} [data-costs-line]")
    assert over.evaluate(UNDER)[0] == rest[0], "the longest sentence of a passed limit"


@pytest.mark.parametrize("width", [1440, 1100, 390])
def test_the_answer_to_a_changed_day_of_consciousness_stands_where_its_share_did(costs_ui, width):
    """Under the row nothing moves, not even as its field opens; only in a narrow row the longest answer takes a second line."""
    receipt = {"status": "saved", "changes": {ALLOWANCE: {"old": 20, "new": 300, "token": "a@1"}}}
    page, saves = _on_the_month(costs_ui, width, answers=[(200, receipt), (502, {"error": "The reply was lost.", "saved": None})],
                                mind={"enabled": True, "status": "sleeping", "spent_24h_usd": 3, "allowance_status": "available"})
    row = f'[data-costs-view="month"] [data-setting-row="{ALLOWANCE}"]'
    share, answer = page.locator(f"{row} [data-costs-mind-share]"), page.locator(f"{row} [data-setting-result]")
    page.wait_for_function("(where) => document.querySelector(where).textContent === 'At most $620 of the $40,000 in a full month'", arg=f"{row} [data-costs-mind-share]")
    rest, line = page.evaluate(UNDER)[1], share.bounding_box()["height"]
    room = 0 if width > 1100 else round(line) + 1

    def typed(text, words):
        before = page.evaluate(UNDER)[1]
        (page.tap if width < 720 else page.click)(f"{row} [data-costs-number]")
        assert page.evaluate(UNDER)[1] == before, f"the open field before {text!r}"
        page.keyboard.type(text)
        page.keyboard.press("Enter")
        page.wait_for_function("([where, words]) => document.querySelector(where).textContent === words", arg=[f"{row} [data-setting-result]", words])
        assert 0 <= page.evaluate(UNDER)[1] - rest <= room, words
        assert answer.is_visible() and not share.is_visible(), "one line at a time"

    typed("3h", "Not saved. Enter a number, 0 or more.")
    page.keyboard.press("Escape")
    typed("300", "Saved · applies from the next wake · was $20 · Undo")
    typed("400", "$400 is not confirmed yet")
    assert [save[ALLOWANCE] for save in saves] == [300, 400]


@pytest.mark.parametrize("width", [1100, 390])
def test_a_day_pressed_by_hand_opens_a_sheet_without_the_keyboards_ring(costs_ui, width):
    """WebKit gives a pressed button no focus and hands the sheet the ring of what held it: here the level around the day, where the
    app puts the focus as it lands on one (cost_levels.js `stand`), after a key was the last to move it."""
    page, _ = _on_the_month(costs_ui, width)
    press = page.tap if width < 720 else page.click
    press(f"{HEAD} [data-costs-number]")
    page.keyboard.press("Escape")
    page.evaluate("""() => { const level = document.querySelector('[data-costs-view="month"]'); level.tabIndex = -1; level.focus({ preventScroll: true }); }""")
    press(DAY)
    page.locator(".costs-day-sheet .costs-day-rows").wait_for()
    assert page.evaluate(RING) == [True, False], "a finger or a mouse"
    page.keyboard.press("Escape")
    page.locator(".costs-day-sheet").wait_for(state="detached")
    page.keyboard.press("Enter")  # the focus is on the day again
    page.locator(".costs-day-sheet .costs-day-rows").wait_for()
    assert page.evaluate(RING) == [True, True], "a key"
