"""The Dashboard tabs' own settings: Consciousness, Evolution, Updates and Storage each carry cards of rows that save
themselves (settings_controls.js), drawn once outside every region the tab repaints (dashboard.js mountTabSettings),
and Costs carries the subscriptions block from the passive quota read.

The real SPA in headless Chromium and WebKit over the shared fixture's endpoints, the settings endpoint answered here: on each
tab a field the owner is in keeps its text and caret through the tab's own periodic refresh and a settings read, and
leaving it shows the row's result line; the Updates channel keeps its focused choice through a status read; the
Evolution choice "Every N tasks" posts both keys in one body and says itself in its own sentence; the doors of
Consciousness and Costs lead where they say. Consciousness, Costs, Updates, Storage and Evolution are also rows of
Settings: each opens the same page under Settings' list (one body, moved, with its reads, its Refresh and its place
under each list), and in one column Escape, Back and the system's Back return to the list where it was. At the 320 x 640 floor
each page's own Back reaches the list, and every tab and three-way choice fits. In two panes the open page's pane
is the same flex column, its panel the same box, whether the page stands beside the list on its own or was chosen.

The settings endpoint is answered here the way the server answers it: `_meta.effects` on a read, the receipt
(`changes`: old, new, token) on a save. Undo's precondition and its refusal are the node test's
(web/tests/dashboard_settings.test.js).
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import pytest

from tests.settings_browser_helpers import HOME, SETTLED, open_settings
from tests.test_segmented_layout_browser import _MEASURE as STRIP_MEASURE
from tests.test_subscription_setup_browser import PROFILE_FRAME, capture, subscription_ui as subscription_ui
from tests.ui_chat_viewport_smoke import wait_drawer_closed

pytestmark = [pytest.mark.ui_browser]
MAX_TASKS, ALLOWANCE = "OUROBOROS_CONSCIOUSNESS_MAX_TASKS", "OUROBOROS_CONSCIOUSNESS_DAILY_USD"
ON, CADENCE, BUDGET = "OUROBOROS_POST_TASK_EVOLUTION", "OUROBOROS_POST_TASK_EVOLUTION_CADENCE", "OUROBOROS_POST_TASK_EVOLUTION_BUDGET_USD"
CHANNEL, RETENTION = "OUROBOROS_UPDATE_CHANNEL", "OUROBOROS_GC_RETENTION_DAYS"
STORED = {"OUROBOROS_CONSCIOUSNESS_AUTONOMY": "act", "OUROBOROS_BG_WAKEUP_MIN": 300, "OUROBOROS_BG_WAKEUP_MAX": 7200, MAX_TASKS: 2,
          "OUROBOROS_PRESENCE_MAX_ACTIVE": 3, ALLOWANCE: 20, ON: False, CADENCE: "llm", BUDGET: 5,
          "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "light",
          "OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE": "", CHANNEL: "stable", RETENTION: 7}
# When each key's change applies, as GET /api/settings `_meta.effects` says it.
EFFECTS = {MAX_TASKS: "next_wake", "OUROBOROS_BG_WAKEUP_MIN": "next_wake", "OUROBOROS_BG_WAKEUP_MAX": "next_wake",
           ON: "next_task", CADENCE: "next_task", BUDGET: "next_task", CHANNEL: "now", RETENTION: "now"}
VOLUME = {"free_bytes": 170e9, "total_bytes": 4e12, "observed_at": "2026-11-11T10:00:00Z"}
# A count that runs: Storage reads itself every second while it does.
COUNTING = {"started_at": "2026-11-11T10:59:00Z", "place": "engine", "current": "projects", "places_done": 1,
            "places_total": 12, "bytes": 1e9, "files": 10, "done": []}
NOW = "window.dispatchEvent(new CustomEvent('ouro:settings-updated', { detail: { source: 'settings' } }))"
TABS = ("consciousness", "costs", "updates", "storage", "evolution")


@pytest.fixture(params=["chromium", "webkit"])
def ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    return request.getfixturevalue("subscription_ui")


def _nav(page, place, width):
    if width < 720:
        page.locator(".page.active [data-mobile-nav-toggle]:visible").click()
    page.click(f'[data-nav-page="{place}"]')
    page.wait_for_selector(f"#page-{place}.active")


def _quota():
    """The passive quota view: two Codex accounts in rotation (one at its limit), one out of it."""
    ahead = lambda hours: (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()
    profile = lambda name, on=True: {"profile": {"harness_id": "codex", "profile_id": name, "display_name": name, "enabled": on},
                                     "status": {}, "identity": {}}
    window = lambda name, used, hours: {"subject": {"harness": "codex", "subject_id": name}, "freshness": "fresh",
                                        "constraints": [{"id": "w", "used_ratio": used, "resets_at": ahead(hours)}]}
    return {"view": "quota", "reads": {"catalog": "not_read", "accounts": "ok", "quota": "ok"}, "read_errors": {}, "quota_absences": [],
            "profiles": {"profiles": [profile("work"), profile("home"), profile("old", False)]},
            "quota": [window("work", 0.2, 2), window("home", 1, 5)]}


def _open(ui, *, tab=None, width=1087, height=740, consciousness=None, touch=False):
    """The app with the stored settings above; a save stores its body and answers the receipt. ``consciousness`` is
    what ``GET /api/consciousness`` answers where a test reads its facts; ``touch`` makes the window a finger's."""
    ui["settings"].update(STORED)
    ui["settings"]["_meta"] = {**ui["settings"]["_meta"], "effects": EFFECTS}
    page = ui["new_page"](viewport={"width": width, "height": height}, **({"has_touch": True} if touch else {}))
    saves, quota_reads = [], []

    def settings(route):
        if route.request.method != "POST":
            route.fallback()
            return
        body = route.request.post_data_json
        saves.append(body)
        changes = {key: {"old": ui["settings"].get(key), "new": value, "token": f"{key}@{len(saves)}"} for key, value in body.items()}
        ui["settings"].update(body)
        route.fulfill(content_type="application/json", body=json.dumps({"status": "saved", "changes": changes}))

    def quota(route):
        quota_reads.append(route.request.url)
        route.fulfill(content_type="application/json", body=json.dumps(_quota()))

    page.route("**/api/settings", settings)
    page.route("**/api/storage", lambda route: route.fulfill(content_type="application/json", body=json.dumps(
        {"count": None, "counting": COUNTING, "error": None, "volume": VOLUME, "retention_days": 7})))
    page.route("**/api/claudexor/status?view=quota", quota)
    if consciousness is not None:
        page.route("**/api/consciousness", lambda route: route.fulfill(
            content_type="application/json", body=json.dumps(consciousness)) if route.request.method == "GET" else route.fallback())
    page.clock.install()
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    if tab:
        _nav(page, "dashboard", width)
        page.click(f'[data-dashboard-tab="{tab}"]')
    page.quota_reads = quota_reads
    return page, saves


def _scale_word(page, value):
    """The Safety scale's own word for a stored level, from the one list the page uses (consciousness_words.js)."""
    return page.evaluate("""async (value) => { const app = [...document.scripts].find((script) => /app\\.js/.test(script.src)).src;
        const words = await import(new URL('modules/consciousness_words.js', app).href);
        return words.SAFETY_LEVELS.find((level) => level.value === value).label; }""", value)


def _serve(page, prefix):
    """Settings opens a level only for a path some page registered; any other lands on its home with a search
    (settings.js `go`). Where the lane that owns `prefix` has not registered its page yet, a stand-in does, so a door
    and its way back are checked here without waiting for that lane."""
    page.evaluate("""async (prefix) => { const app = [...document.scripts].find((script) => /app\\.js/.test(script.src)).src;
        const pages = await import(new URL('modules/settings_pages.js', app).href);
        if (!pages.settingsPageFor(prefix)) pages.registerSettingsPage(prefix, { title: prefix, mount() {} }); }""", prefix)


def _reads(path, method="GET"):
    return lambda request: urlparse(request.url).path == path and request.method == method


def _answers(path, method="GET"):
    return lambda response: urlparse(response.url).path == path and response.request.method == method


def _applied(page, answer):
    """The page has read `answer` whole and painted what it does with it: a request merely sent proves no repaint."""
    answer.value.finished()
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")


def _sideways(page):
    """What scrolls sideways: the page, or a settings card or row wider than its box."""
    return page.evaluate("""() => [document.documentElement.scrollWidth > innerWidth ? 'page' : '',
        ...[...document.querySelectorAll('.page.active .dashboard-body, .page.active .dashboard-settings, .page.active [data-setting-row]')]
            .filter((el) => el.getClientRects().length && el.scrollWidth > el.clientWidth + 1)
            .map((el) => el.dataset.settingRow || el.getAttribute('aria-label') || el.id || el.className)].filter(Boolean)""")


FIELDS = [
    # The tab, its field, the read its own refresh makes and that refresh's period, the line leaving the field shows.
    ("consciousness", MAX_TASKS, "/api/consciousness", 21_000, "Saved · applies from the next wake · was 2 · Undo"),
    ("evolution", BUDGET, "/api/state", 21_000, "Saved · applies to new tasks · was 5 · Undo"),
    ("storage", RETENTION, "/api/storage", 1_500, "Saved · was 7 · Undo"),
]


@pytest.mark.parametrize("under", ["dashboard", "settings"])
@pytest.mark.parametrize("tab,key,read,period,line", FIELDS, ids=[field[0] for field in FIELDS])
def test_a_field_keeps_its_text_and_caret_through_the_tab_refresh_and_leaving_it_says_what_happened(ui, tab, key, read, period, line, under):
    # The same page under either list (live_pages.js): its own refresh runs, and its field behaves, exactly alike.
    page, saves = _open(ui, tab=tab if under == "dashboard" else None)
    if under == "settings":
        open_settings(page, tab)
    field = f"setting-{key}"
    page.wait_for_function("([id, value]) => document.getElementById(id)?.value === value", arg=[field, str(STORED[key])])
    page.fill(f"#{field}", "12")
    page.keyboard.press("ArrowLeft")
    page.evaluate("(id) => { document.getElementById(id).typedHere = true; }", field)
    with page.expect_response(_answers(read)) as refreshed:
        page.clock.fast_forward(period)
    _applied(page, refreshed)
    with page.expect_response(_answers("/api/settings")) as reread:
        page.evaluate(NOW)
    _applied(page, reread)
    caret = page.evaluate("""(id) => { const el = document.getElementById(id);
        return [document.activeElement === el, el.typedHere === true, el.value, el.selectionStart, el.selectionEnd]; }""", field)
    assert caret == [True, True, "12", 1, 1], "the same field keeps the focus, the text and the caret"
    assert saves == [], "typing saves nothing"
    page.keyboard.press("Tab")
    page.wait_for_function("([id, words]) => document.getElementById(id)?.textContent === words", arg=[f"{field}-result", line])
    assert saves == [{key: 12}], saves
    assert _sideways(page) == []


def test_the_update_channel_is_three_choices_and_keeps_its_focused_one_through_a_status_read(ui):
    page, saves = _open(ui, tab="updates")
    row = f'#page-dashboard [data-setting-row="{CHANNEL}"]'
    page.wait_for_selector(f'{row} [data-setting-value="stable"][aria-pressed="true"]')
    assert page.locator("#page-dashboard [data-open-settings-advanced]").count() == 0, "no link to Settings for the channel"
    assert page.locator(f"{row} .ui-row-title").inner_text() == "Which updates"
    choices = page.locator(f"{row} .dashboard-choice")
    assert [" ".join(text.split()) for text in choices.all_inner_texts()] == [
        "Stable Released versions. The main branch.", "QA Release candidates. The ouroboros-stable branch.",
        "Development Every change as it lands. The ouroboros branch."]
    boxes = [choice.bounding_box() for choice in choices.all()]
    assert all(a["y"] + a["height"] <= b["y"] and a["x"] == b["x"] and a["width"] == b["width"] for a, b in zip(boxes, boxes[1:])), \
        "the choices are cards of one width, one under another"
    page.focus(f'{row} [data-setting-value="qa"]')
    page.evaluate("() => { document.activeElement.typedHere = true; }")
    with page.expect_response(_answers("/api/settings")) as reread:
        page.evaluate("window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }))")
    _applied(page, reread)
    assert page.evaluate("() => document.activeElement.typedHere === true && document.activeElement.dataset.settingValue") == "qa"
    page.keyboard.press("Enter")
    page.wait_for_selector(f'{row} [data-setting-value="qa"][aria-pressed="true"]')
    assert saves == [{CHANNEL: "qa"}], saves
    assert page.locator(f'{row} [data-setting-value="stable"]').get_attribute("aria-pressed") == "false"
    assert page.locator(f"#setting-{CHANNEL}-result").inner_text() == "", "a choice that acts now is its own confirmation"


def test_every_n_tasks_shows_its_count_and_saves_both_keys_in_one_body(ui):
    page, saves = _open(ui, tab="evolution")
    card = "#page-dashboard [data-evo-settings]"
    result = f"setting-{ON}-result"
    caption = f'{card} [data-setting-row="{ON}"] [data-row-caption]'
    page.wait_for_selector(f'{card} [data-evo-when="off"][aria-pressed="true"]')
    assert page.locator(caption).inner_text() == "It starts no cycle by itself."
    assert page.locator(f"{card} [data-evo-n]").is_hidden(), "no count while it is off"
    page.click(f'{card} [data-evo-when="every_n"]')
    page.wait_for_selector(f'{card} [data-evo-when="every_n"][aria-pressed="true"]')
    assert saves == [{ON: True, CADENCE: "every_n:3"}], saves
    page.wait_for_function("(id) => document.getElementById(id)?.textContent === 'Saved · applies to new tasks · was Never · Undo'", arg=result)
    page.wait_for_function("(s) => document.querySelector(s)?.textContent.startsWith('After every 3 tasks, chats included,')", arg=caption)
    page.fill(f"{card} [data-evo-n]", "5")
    assert len(saves) == 1, "typing the count saves nothing"
    page.keyboard.press("Tab")
    page.wait_for_function("(id) => document.getElementById(id)?.textContent === 'Saved · applies to new tasks · was Every 3 tasks · Undo'", arg=result)
    assert saves[-1] == {ON: True, CADENCE: "every_n:5"}, saves
    page.fill(f"{card} [data-evo-n]", "0")
    page.keyboard.press("Tab")
    page.wait_for_function("(id) => document.getElementById(id)?.textContent === 'Not saved. Enter a whole number of tasks, 1 or more.'", arg=result)
    assert len(saves) == 2, "a count of 0 is never sent"
    page.click(f'{card} [data-evo-when="off"]')
    page.wait_for_selector(f'{card} [data-evo-when="off"][aria-pressed="true"]')
    assert saves[-1] == {ON: False, CADENCE: "llm"}, saves
    assert page.locator(f"{card} [data-evo-n]").is_hidden()
    # The standing direction is a card of its own: its field spans the card.
    field = page.locator("#setting-OUROBOROS_EVOLUTION_PERSISTENT_OBJECTIVE")
    solo = page.locator(f"{card} > section[data-solo]")
    assert solo.locator(".ui-row-title").inner_text() == "What to work on"
    assert field.bounding_box()["width"] > solo.bounding_box()["width"] * 0.8


def test_the_wake_range_is_typed_in_minutes_sent_in_seconds_and_keeps_its_unit_while_a_field_is_in_use(ui):
    """Owner decision 27.11.2026: the stored 300 to 7200 s read 5 to 120 min; 1.5 minutes goes out as 90 s and, the range
    left, a pair no longer in whole minutes reads in seconds; a read while a field of the range has the focus keeps the
    unit that field reads in, so its number goes out as it read; Undo puts the exact seconds back. Real typing, Tab and
    focus in both engines (a row is disabled while it saves, so Tab from a field leaves the range)."""
    page, saves = _open(ui, tab="consciousness")
    row = '#page-dashboard [data-setting-row="OUROBOROS_BG_WAKEUP"]'
    shortest, longest = f"{row} input >> nth=0", f"{row} input >> nth=1"
    shown = lambda: page.locator(row).evaluate(
        "(el) => [...el.querySelectorAll('.settings-row-field > *')].map((n) => n.tagName === 'INPUT' ? n.value : n.textContent)")
    said = lambda words: page.wait_for_function(
        "([id, words]) => document.getElementById(id)?.textContent === words", arg=["setting-OUROBOROS_BG_WAKEUP-result", words])
    page.wait_for_function("(s) => document.querySelector(s)?.querySelector('input')?.value === '5'", arg=row)
    assert shown() == ["5", "to", "120", "min"]
    page.fill(shortest, "1.5")
    page.keyboard.press("Tab")
    said("Saved · applies from the next wake · was 5 to 120 min · Undo")
    assert saves == [{"OUROBOROS_BG_WAKEUP_MIN": 90, "OUROBOROS_BG_WAKEUP_MAX": 7200}], saves
    assert shown() == ["90", "to", "7200", "s"], "left, 90 s is not a whole minute: the range reads in seconds"
    # The longest has the focus when another device makes the pair whole minutes: the read keeps seconds.
    page.focus(longest)
    ui["settings"]["OUROBOROS_BG_WAKEUP_MIN"] = 120
    with page.expect_response(_answers("/api/settings")) as reread:
        page.evaluate(NOW)
    _applied(page, reread)
    assert shown() == ["120", "to", "7200", "s"], "a read keeps the unit of the field in use"
    page.fill(longest, "600")
    page.keyboard.press("Tab")
    said("Saved · applies from the next wake · was 2 to 120 min · Undo")
    assert saves[-1] == {"OUROBOROS_BG_WAKEUP_MIN": 120, "OUROBOROS_BG_WAKEUP_MAX": 600}, "its 600 went out as the seconds it read"
    assert shown() == ["2", "to", "10", "min"]
    page.click(f"{row} [data-setting-undo]")
    said("Saved · applies from the next wake · was 2 to 10 min · Undo")
    assert {key: value for key, value in saves[-1].items() if key != "if_unchanged"} == {
        "OUROBOROS_BG_WAKEUP_MIN": 120, "OUROBOROS_BG_WAKEUP_MAX": 7200}, saves[-1]
    assert shown() == ["2", "to", "120", "min"], "Undo put the exact seconds back"


# Another language's overlay (i18n.js) for the wake range: its unit words and its fields' names.
WAKE_RU = {"min": "мин", "s": "с", "Shortest wait, in minutes": "Самое короткое ожидание, в минутах",
           "Longest wait, in minutes": "Самое долгое ожидание, в минутах",
           "Shortest wait, in seconds": "Самое короткое ожидание, в секундах", "Longest wait, in seconds": "Самое долгое ожидание, в секундах"}
# The overlay on, then a log of every English name or word the row writes (the overlay's own writes are translations,
# and it changes a word's text node in place, never through the word's textContent).
TRANSLATE_WAKE = """async ([row, words]) => {
    const app = [...document.scripts].find((script) => /app\\.js/.test(script.src)).src;
    const i18n = await import(new URL('modules/i18n.js', app).href);
    i18n.applyPayload({ language: 'ru', english: false, revision: 1,
        entries: Object.fromEntries(Object.entries(words).map(([english, text]) => [english, { text }])) });
    const node = document.querySelector(row), word = node.querySelector('[data-setting-unit]');
    window.wakeWrites = [];
    node.querySelectorAll('[data-setting-control]').forEach((input) => {
        const set = input.setAttribute;
        input.setAttribute = function (key, value) { if (key === 'aria-label' && value in words) window.wakeWrites.push(value); return set.call(this, key, value); };
    });
    const text = Object.getOwnPropertyDescriptor(Node.prototype, 'textContent');
    Object.defineProperty(word, 'textContent', { configurable: true, get() { return text.get.call(this); },
        set(value) { window.wakeWrites.push(value); text.set.call(this, value); } });
}"""
WAKE_WORDS = """(row) => { const node = document.querySelector(row);
    return [...node.querySelectorAll('[data-setting-control]')].map((input) => input.getAttribute('aria-label'))
        .concat(node.querySelector('[data-setting-unit]').textContent); }"""


def test_a_translated_wake_range_keeps_its_words_while_in_use_and_writes_them_once_when_its_unit_changes(ui):
    """Under another language's overlay the wake range's unit word and its fields' names stay translated while it is
    typed in, refreshed and read again; a change of unit writes each once, in English, and the overlay translates them.
    Review of 02.12.2026: every keystroke and every refresh wrote the English back, a one-frame flash of "min" and a
    screen reader's announcement each time."""
    page, saves = _open(ui, tab="consciousness")
    row = '#page-dashboard [data-setting-row="OUROBOROS_BG_WAKEUP"]'
    shortest = f"{row} input >> nth=0"
    word_is = lambda word: page.wait_for_function(
        "([row, word]) => document.querySelector(row + ' [data-setting-unit]')?.textContent === word", arg=[row, word])
    page.wait_for_function("(s) => document.querySelector(s)?.querySelector('input')?.value === '5'", arg=row)
    page.evaluate(TRANSLATE_WAKE, [row, WAKE_RU])
    word_is("мин")
    in_minutes = [WAKE_RU["Shortest wait, in minutes"], WAKE_RU["Longest wait, in minutes"], "мин"]
    assert page.evaluate(WAKE_WORDS, row) == in_minutes
    # Typed in, refreshed by its tab and read again with its unit unchanged: nothing is written back.
    page.locator(shortest).select_text()
    page.keyboard.type("105")
    with page.expect_response(_answers("/api/consciousness")) as refreshed:
        page.clock.fast_forward(21_000)
    _applied(page, refreshed)
    with page.expect_response(_answers("/api/settings")) as reread:
        page.evaluate(NOW)
    _applied(page, reread)
    assert page.evaluate("() => window.wakeWrites") == [], "typing, a refresh and a read write no name and no word"
    assert page.evaluate(WAKE_WORDS, row) == in_minutes
    # 1.5 minutes is 90 s, no whole minute: once saved and left the range reads in seconds, each word written once.
    page.locator(shortest).select_text()
    page.keyboard.type("1.5")
    page.keyboard.press("Tab")
    word_is("с")
    assert saves == [{"OUROBOROS_BG_WAKEUP_MIN": 90, "OUROBOROS_BG_WAKEUP_MAX": 7200}], saves
    assert sorted(page.evaluate("() => window.wakeWrites")) == ["Longest wait, in seconds", "Shortest wait, in seconds", "s"]
    with page.expect_response(_answers("/api/settings")) as reread:
        page.evaluate(NOW)
    _applied(page, reread)
    assert len(page.evaluate("() => window.wakeWrites")) == 3, "and nothing again"
    assert page.evaluate(WAKE_WORDS, row) == [WAKE_RU["Shortest wait, in seconds"], WAKE_RU["Longest wait, in seconds"], "с"]


def test_leaving_an_untouched_wake_range_after_a_read_shows_the_unit_its_values_call_for(ui):
    """A field of the wake range has the focus and nothing is typed: another device makes the pair whole minutes and the
    page reads it meanwhile, so the range keeps seconds; Tab to its other field keeps them, Tab out of the range shows
    minutes with the minutes names, and nothing is saved. Review of 02.12.2026: this leave was pinned in node alone."""
    page, saves = _open(ui, tab="consciousness")
    row = '#page-dashboard [data-setting-row="OUROBOROS_BG_WAKEUP"]'
    shown = lambda: page.locator(row).evaluate(
        "(el) => [...el.querySelectorAll('.settings-row-field > *')].map((n) => n.tagName === 'INPUT' ? n.value : n.textContent)")
    names = lambda: page.locator(row).evaluate("(el) => [...el.querySelectorAll('input')].map((input) => input.getAttribute('aria-label'))")
    focus_at = lambda: page.evaluate("""(s) => { const inputs = [...document.querySelector(s).querySelectorAll('input')];
        return inputs.includes(document.activeElement) ? inputs.indexOf(document.activeElement) : 'outside'; }""", row)

    def read(shortest):
        ui["settings"]["OUROBOROS_BG_WAKEUP_MIN"] = shortest
        with page.expect_response(_answers("/api/settings")) as reread:
            page.evaluate(NOW)
        _applied(page, reread)

    page.wait_for_function("(s) => document.querySelector(s)?.querySelector('input')?.value === '5'", arg=row)
    read(90)
    assert shown() == ["90", "to", "7200", "s"], "another device's 90 s is no whole minute"
    page.focus(f"{row} input >> nth=0")
    read(120)
    assert shown()[3] == "s", "a read keeps the unit while a field of the range has the focus"
    page.keyboard.press("Tab")
    assert [focus_at(), shown()[3]] == [1, "s"], "its other field is still the range"
    page.keyboard.press("Tab")
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
    assert focus_at() == "outside"
    assert [shown(), names()] == [["2", "to", "120", "min"], ["Shortest wait, in minutes", "Longest wait, in minutes"]]
    assert saves == [], "an untouched range saves nothing"


def test_the_doors_of_consciousness_lead_where_they_say_and_settings_leads_back(ui):
    # The Model door says the route the server publishes (an empty slot follows Main), never a guess from the slot.
    page, _ = _open(ui, tab="consciousness", consciousness={
        "model_route": {"value": "claudexor::codex=gpt-6-astra", "layer": "main", "local": False}})
    row = lambda name: f'#page-dashboard [data-setting-row="{name}"]'
    # The allowance door carries the name its limit has on Costs (a rolling 24 hours, never "a day") and the sum alone.
    page.wait_for_function("(s) => document.querySelector(s)?.querySelector('[data-row-value]')?.textContent === '$20'", arg=row("consciousness-allowance"))
    assert page.locator(row("consciousness-allowance") + " .ui-row-title").inner_text() == "Consciousness per 24 hours"
    assert page.locator("#page-dashboard [data-cx-summary] :is([data-cx-act='settings'], [data-cx-act='costs'], [data-cx-act='circles'])").count() == 0
    assert page.locator(row("OUROBOROS_CONSCIOUSNESS_AUTONOMY") + " [data-row-caption]").inner_text().startswith("Also acts on its own")
    assert page.locator(row("OUROBOROS_BG_WAKEUP") + " [data-row-caption]").inner_text() == "It picks a moment between 5 minutes and 2 hours."
    # Both bounds are whole minutes, so the range reads and is typed in minutes (owner decision 27.11.2026).
    assert page.locator(row("OUROBOROS_BG_WAKEUP")).evaluate(
        "(el) => [...el.querySelectorAll('.settings-row-field > *')].map((n) => n.tagName === 'INPUT' ? n.value : n.textContent)") == ["5", "to", "120", "min"]
    # The model door opens its role in Models, whose Back names this tab and returns to it.
    _serve(page, "models")
    _serve(page, "permissions")
    page.click(row("consciousness-model"))
    page.locator('#page-settings [data-settings-page="models/role/consciousness"]').wait_for(state="visible")
    back = page.locator('#page-settings > .app-page-header [data-shell-back]')
    back.wait_for()
    assert back.get_attribute("aria-label") == "Back to Dashboard › Consciousness" and back.get_attribute("title") == "Back to Dashboard › Consciousness"
    parent = page.locator('#page-settings [data-shell-level]')
    assert parent.count() == 0, 'the jump is the only back control until spent'
    assert page.locator('#page-settings [data-settings-lead-name]').inner_text() == "Consciousness model"
    back.click()
    page.wait_for_selector("#dashboard-panel-consciousness.active")
    model_row = page.locator(row("consciousness-model"))
    focus = model_row.evaluate("""el => ({focused: el === document.activeElement, ring: getComputedStyle(el).outlineStyle,
        input: el.dataset.returnFocus, active: document.activeElement?.outerHTML.slice(0,500)})""")
    assert focus['focused'] and focus['ring'] == 'none', focus
    model_row.click()
    page.locator('[data-settings-page="models/role/consciousness"]:visible').wait_for()
    page.keyboard.press("Escape")
    page.wait_for_selector("#dashboard-panel-consciousness.active")
    assert model_row.evaluate("""el => el === document.activeElement && el.dataset.returnFocus === 'keyboard'
        && getComputedStyle(el).outlineStyle === 'solid'""")
    # Spending a jump through the map keeps the child named and its own parent reachable.
    page.click(row("consciousness-model"))
    page.locator('[data-settings-page="models/role/consciousness"]:visible').wait_for()
    page.evaluate("document.querySelector('[data-nav-page=widgets]').click()")
    page.wait_for_selector('#page-widgets.active')
    page.evaluate("document.querySelector('[data-nav-page=settings]').click()")
    page.wait_for_selector('#page-settings.active')
    assert back.get_attribute("aria-label") == back.get_attribute("title") == "Back to Models" and parent.count() == 0
    back.click()
    page.locator('[data-settings-page="models"]:visible').wait_for()
    page.evaluate("document.querySelector('[data-nav-page=dashboard]').click()")
    page.wait_for_selector('#page-dashboard.active')
    # The four doors of "Around it" stand in the picture's order, each with its value before its chevron.
    around = page.locator('#page-dashboard [data-cx-settings] > section[aria-label="Around it"] [data-setting-door]')
    assert [" ".join(text.split()) for text in around.evaluate_all(
        "(doors) => doors.map((door) => [door.querySelector('.ui-row-title').textContent, door.querySelector('[data-row-value]')?.textContent ?? ''].join(' | '))")] == [
        "Model | gpt-6-astra (Main model)", f"Safety checks | {_scale_word(page, 'light')}", "Where it lives |", "Improving itself | Never"]
    # The Safety door opens its row's page in Settings, whose Back names this tab and returns to it.
    page.click(row("consciousness-safety"))
    page.locator('#page-settings [data-settings-page="permissions"]').wait_for(state="visible")
    back = page.locator('#page-settings > .app-page-header [data-shell-back]')
    back.wait_for()
    assert back.get_attribute("aria-label") == "Back to Dashboard › Consciousness" and back.get_attribute("title") == "Back to Dashboard › Consciousness"
    back.click()
    page.wait_for_selector("#dashboard-panel-consciousness.active")
    # The evolution door opens its row on the Evolution tab, and the allowance door its row in Costs: a door inside
    # the Dashboard leaves its named return in the same slot.
    page.click(row("consciousness-evolution"))
    page.wait_for_selector("#dashboard-panel-evolution.active")
    page.wait_for_function("() => document.activeElement?.dataset.evoWhen === 'off'")
    assert page.locator("#page-dashboard [data-shell-back]").get_attribute("aria-label") == "Back to Dashboard › Consciousness"
    page.click('[data-dashboard-tab="consciousness"]')
    page.click(row("consciousness-allowance"))
    page.wait_for_selector("#dashboard-panel-costs.active")
    page.wait_for_function("(id) => document.activeElement?.id === id", arg=f"setting-{ALLOWANCE}")
    assert page.locator("#page-dashboard [data-shell-back]").get_attribute("aria-label") == "Back to Dashboard › Consciousness"


def test_costs_shows_subscriptions_from_the_passive_view_alone_and_its_doors_open_accounts(ui):
    page, _ = _open(ui, tab="costs")
    door = page.locator('#page-costs .costs-subscriptions [data-costs-account="accounts/codex"]')
    door.wait_for()
    assert " ".join(door.inner_text().split()) == "Codex 2 in rotation · 1 at the limit · next reset in 5h · 1 out of rotation 1 of 2 have room"
    # It leaves for Settings: its words end, and the drawn ↗ follows them, never read aloud (#4373 item 8).
    assert door.locator('.ui-door-sign[data-out][aria-hidden="true"] > svg').count() == 1
    assert door.locator(".dashboard-settings-glyph svg").count() == 1
    assert page.quota_reads and all(urlparse(url).query == "view=quota" for url in page.quota_reads)
    assert not [url for url in ui["reads"] if "/api/claudexor/" in url and "view=quota" not in url], "no other account read from this tab"
    assert not [path for path, _ in ui["posts"] if "/api/claudexor/" in path], "nothing is woken or refreshed"
    _serve(page, "accounts")
    door.click()
    page.locator('#page-settings [data-settings-page="accounts/codex"]').wait_for(state="visible")
    back = page.locator('#page-settings > .app-page-header [data-shell-back]')
    back.wait_for()
    assert back.get_attribute("aria-label") == "Back to Dashboard › Costs" and back.get_attribute("title") == "Back to Dashboard › Costs"
    back.click()
    page.wait_for_selector("#dashboard-panel-costs.active")


def test_leaving_costs_by_one_columns_back_ends_its_pending_read_and_opening_it_again_reads_anew(ui):
    """On a phone Back from Costs shows the Dashboard's list and no tab or page event says Costs was left. The quota read
    Costs has out is released then, as when another tab is chosen, and opening Costs again reads anew."""
    page, _ = _open(ui, width=390, height=844)
    held = []
    page.route("**/api/claudexor/status?view=quota", lambda route: held.append(route))  # a read that stays out
    page.evaluate("""() => { const real = window.fetch; window.__quotaSignals = [];
        window.fetch = function (input, init) {
            if (String((input && input.url) || input).includes('view=quota')) window.__quotaSignals.push(init && init.signal);
            return real.apply(this, arguments); }; }""")
    read = lambda: page.evaluate("window.__quotaSignals.length")
    released = lambda at: page.evaluate("(at) => window.__quotaSignals[at].aborted", at)

    def until(check, what):
        for _ in range(100):
            if check():
                return
            page.wait_for_timeout(50)
        raise AssertionError(what)

    base = read()
    _nav(page, "dashboard", 390)
    page.click('[data-dashboard-tab="costs"]')
    page.wait_for_selector("#dashboard-panel-costs.active")
    until(lambda: read() == base + 1, "opening Costs reads once")
    assert not released(base)
    page.locator("#page-dashboard [data-shell-back]").click()
    assert page.locator("#page-dashboard").get_attribute("data-section-view") == "auto", "the list is back"
    until(lambda: released(base), "Costs is hidden under the list, so its read is released")
    page.click('[data-dashboard-tab="costs"]')
    # The page's fetch and the route's callback are two reports of one request: answer only once both have come, so the
    # callback cannot lag the read count and leave `held[-1]` the request that was released.
    until(lambda: read() == base + 2 and len(held) == read(), "opening Costs again reads anew and its request reaches the route")
    assert not released(base + 1)
    held[-1].fulfill(content_type="application/json", body=json.dumps(_quota()))
    page.locator('#page-costs .costs-subscriptions [data-costs-account="accounts/codex"]').wait_for()


# What Costs asks for, by the address and the way its page's fetch is called (`window.__reads` is filled where each is
# made: a read starts inside the handler that shows the page, so nothing is left to wait for before counting it). The
# totals, the 24 hours and the quota are Costs' alone; the limits and the allowance are told from the neighbours' by
# the signal only Costs gives them.
_READ = {
    "totals": "(url) => url.pathname === '/api/cost-breakdown' && url.search === ''",
    "period": "(url) => url.pathname === '/api/cost-breakdown' && url.search === '?period=24h'",
    "quota": "(url) => url.pathname === '/api/claudexor/status' && url.search === '?view=quota'",
    "limits": "(url, read) => url.pathname === '/api/settings' && read.method === 'GET' && read.signal !== null",
    "allowance": "(url, read) => url.pathname === '/api/consciousness' && read.signal !== null",
}


def _record_reads(page):
    page.evaluate("""() => { const real = window.fetch; window.__reads = [];
        window.fetch = function (input, init) {
            const url = String((input && input.url) || input);
            window.__reads.push({ url, method: (init && init.method) || 'GET', signal: (init && init.signal) || null });
            return real.apply(this, arguments); }; }""")


def _asked(page, name):
    return page.evaluate(f"() => window.__reads.filter((read) => ({_READ[name]})(new URL(read.url, location.href), read)).length")


def _ended(page, name):
    return page.evaluate(f"""() => window.__reads.filter((read) => ({_READ[name]})(new URL(read.url, location.href), read))
        .map((read) => read.signal.aborted)""")


def test_one_columns_arrow_keys_select_costs_without_any_of_its_reads_and_the_press_that_opens_it_reads_each_once(ui):
    """On a phone the Dashboard's list hides every page: its arrow keys move the selection onto Costs and open nothing. The
    sheets say the page has no box, so none of its reads (the totals, the 24 hours, the quota) starts; the press that opens
    the page starts each once."""
    from playwright.sync_api import expect

    page, _ = _open(ui, width=390, height=844)
    _record_reads(page)
    _nav(page, "dashboard", 390)
    # The drawer is still leaving under the place it handed over, and the room stays inert until its close motion ends
    # (app.js): a focus now lands nowhere. Wait for the state the shell settles into (the drawer closed, the list live),
    # then say where the keys start: the list's first row, Activity, holds the focus before the first arrow.
    wait_drawer_closed(page)
    page.wait_for_function("() => { const row = document.querySelector('[data-dashboard-tab=\"activity\"]'); return Boolean(row) && !row.closest('[inert]'); }")
    page.focus('[data-dashboard-tab="activity"]')
    assert page.evaluate("() => document.activeElement === document.querySelector('[data-dashboard-tab=\"activity\"]')"), \
        "the arrow keys start from the list's Activity row"
    for _ in range(3):
        page.keyboard.press("ArrowDown")
    page.wait_for_function("() => document.querySelector('#dashboard-tab-costs').getAttribute('aria-selected') === 'true'")
    assert page.locator("#page-dashboard").get_attribute("data-section-view") == "auto", "the list is still the page"
    expect(page.locator("#page-costs")).not_to_be_visible()
    assert [_asked(page, name) for name in ("totals", "period", "quota")] == [0, 0, 0], "a page that is not drawn reads nothing"
    page.click('[data-dashboard-tab="costs"]')
    expect(page.locator("#page-costs")).to_be_visible()
    for name in ("totals", "period", "quota"):
        page.wait_for_function(f"() => window.__reads.filter((read) => ({_READ[name]})(new URL(read.url, location.href), read)).length >= 1")
    assert [_asked(page, name) for name in ("totals", "period", "quota")] == [1, 1, 1], "the press that opens the page reads each once"


def test_costs_back_ends_every_read_it_has_out_not_the_quota_alone_and_opening_it_again_reads_anew(ui):
    """The companion of the quota case above for the whole page: Back from Costs on a phone ends the totals, the 24 hours,
    the quota, the limits and the allowance it has out in one stroke. They are held, so that an answer could still come;
    none can, for each transport is ended. Opening Costs again reads each anew with a transport that is not."""
    page, _ = _open(ui, width=390, height=844)
    held = []
    for pattern in ("**/api/cost-breakdown*", "**/api/claudexor/status?view=quota", "**/api/consciousness"):
        page.route(pattern, lambda route: held.append(route))
    page.route("**/api/settings", lambda route: held.append(route) if route.request.method == "GET" else route.fallback())
    _record_reads(page)
    names = ("totals", "period", "quota", "limits", "allowance")
    _nav(page, "dashboard", 390)
    page.click('[data-dashboard-tab="costs"]')
    page.wait_for_selector("#dashboard-panel-costs.active")
    for name in names:
        page.wait_for_function(f"() => window.__reads.filter((read) => ({_READ[name]})(new URL(read.url, location.href), read)).length >= 1")
    assert [_ended(page, name)[-1] for name in names] == [False] * 5, "opened, the page has all five out, each with a transport to end"
    page.locator("#page-dashboard [data-shell-back]").click()
    assert page.locator("#page-dashboard").get_attribute("data-section-view") == "auto", "the list is back"
    for name in names:
        page.wait_for_function(f"() => window.__reads.filter((read) => ({_READ[name]})(new URL(read.url, location.href), read)).at(-1).signal.aborted")
    first = {name: _asked(page, name) for name in names}
    page.click('[data-dashboard-tab="costs"]')
    for name in names:
        page.wait_for_function(f"(was) => window.__reads.filter((read) => ({_READ[name]})(new URL(read.url, location.href), read)).length === was + 1", arg=first[name])
    assert [_ended(page, name)[-1] for name in names] == [False] * 5, "opened again, each reads anew and none of the new transports is ended"


# Consciousness, Costs, Updates, Storage and Evolution are one page each that both lists show (live_pages.js; owner
# 07.12.2026: a Settings row opens its page under Settings' list). Where a page's one body stands, and whether a copy does.
WHERE = """(tab) => { const bodies = [...document.querySelectorAll('.dashboard-body')].filter((body) =>
        body.closest(`[data-settings-page="${tab}"], #dashboard-panel-${tab}`));
    return { count: bodies.length, place: bodies[0]?.closest('.page')?.id, drawn: bodies.filter((body) => body.getClientRects().length).length,
        active: document.querySelector('.page.active').id, jump: Boolean(window.__ouroLayers.returnPage()) }; }"""


@pytest.mark.parametrize("width,height", [(1087, 740), (320, 640)])
def test_a_page_both_lists_show_opens_under_settings_where_its_row_was_pressed(ui, width, height):
    page, _ = _open(ui, width=width, height=height)
    open_settings(page)
    assert page.evaluate("(s) => { const el = document.querySelector(s); return el.scrollHeight > el.clientHeight + 100; }", HOME), \
        "the home scrolls at this size"
    two = width >= 640
    back = page.locator("#page-settings > .app-page-header [data-shell-back]")

    def press(tab):
        """Press the home row of a page where it stands (no scroll of the test's own) and say where the home was."""
        assert page.locator(f'{HOME} [data-settings-open="dashboard:{tab}"]').count() == 0, "no door to the Dashboard"
        row = page.locator(f'{HOME} [data-settings-open="{tab}"]')
        # A row like any other: it leaves for no other place, so no ↗ and no destination in its name.
        assert row.evaluate("(el) => [el.hasAttribute('data-section-out'), el.getAttribute('aria-label')]") == [False, None], tab
        row.evaluate("(el) => el.scrollIntoView({ block: 'center' })")
        page.wait_for_timeout(120)
        top = page.evaluate("(s) => document.querySelector(s).scrollTop", HOME)
        row.evaluate("(el) => el.click()")
        page.locator(f'#page-settings [data-settings-page="{tab}"] > .dashboard-body').wait_for(state="visible")
        return row, top

    for tab, leave in zip(TABS, ("Escape", "Back", "system Back", "Escape", "Back")):
        row, top = press(tab)
        assert page.evaluate(WHERE, tab) == {"count": 1, "place": "page-settings", "drawn": 1, "active": "page-settings", "jump": False}, tab
        assert _sideways(page) == [], tab
        if two:
            # Beside its list: the row is the chosen one, the list keeps its place, and nothing leads back anywhere.
            assert row.get_attribute("aria-current") == "page" and page.locator(HOME).is_visible()
            assert page.evaluate("(s) => document.querySelector(s).scrollTop", HOME) == top, tab
            assert back.count() == 0, tab
            assert page.evaluate("() => document.activeElement?.dataset.settingsPage") == tab, "the keyboard is in the page at once"
            continue
        # One column: the page is a level over the list, with the ordinary Back to it.
        assert not page.locator(HOME).is_visible()
        back.wait_for(state="visible")
        assert back.get_attribute("aria-label") == back.get_attribute("title") == "Back to Settings"
        if leave == "Escape":
            page.keyboard.press("Escape")
        elif leave == "Back":
            back.click()
        else:
            page.go_back()
        page.locator(HOME).wait_for(state="visible")
        assert page.evaluate("(s) => document.querySelector(s).scrollTop", HOME) == top, f"{leave} from {tab} returns where the list was"
        assert page.evaluate("() => document.activeElement?.dataset.settingsOpen") == tab, f"{leave} from {tab} returns to its row"
        assert page.evaluate(WHERE, tab)["drawn"] == 0 and back.count() == 0
    # The last page is this device's: Settings comes back on it.
    assert page.evaluate("() => localStorage.getItem('ouroboros.settings.last-page')") == TABS[-1]
    # Search finds a row of such a page and opens the page here, on that row.
    open_settings(page)
    page.fill("#settings-search", "Total budget")
    result = page.locator('#page-settings [data-settings-result="TOTAL_BUDGET"]')
    result.wait_for(state="visible")
    assert result.evaluate("(el) => [el.dataset.settingsOpen, el.hasAttribute('data-section-out'), el.getAttribute('aria-label')]") == ["costs", False, None]
    result.click()
    page.wait_for_function("() => document.activeElement?.id === 'setting-TOTAL_BUDGET'")
    assert page.evaluate(WHERE, "costs") == {"count": 1, "place": "page-settings", "drawn": 1, "active": "page-settings", "jump": False}
    assert page.evaluate("""() => { const field = document.activeElement.getBoundingClientRect(), box = document.querySelector('#page-costs').getBoundingClientRect();
        return field.top >= box.top && field.bottom <= box.bottom; }"""), "the matched row is in view"


# Whether a node lies wholly inside the visible box of Costs' one body (the page's own scroller).
SEEN = """(node) => { const at = node.getBoundingClientRect(), box = document.querySelector('#page-costs').getBoundingClientRect();
    return at.height > 0 && at.top >= box.top && at.bottom <= box.bottom; }"""


def test_a_row_found_on_a_page_settings_showed_before_is_on_screen_and_a_return_without_a_row_keeps_the_place(ui):
    """Settings showed Costs before, so its level still holds the page's body where Settings left it. A jump that names
    a row puts the page back there first and reveals the row last: the field under the focus is inside the page's
    visible box, for a folded row found from the page's top and for a row near the top found after the page was
    scrolled away from it. A return that names no row keeps the place."""
    page, _ = _open(ui, width=1087, height=600)
    costs = page.locator('#page-settings [data-settings-page="costs"] > .dashboard-body')
    top = lambda: page.evaluate("() => document.querySelector('#page-costs').scrollTop")
    scroll = lambda to: page.evaluate("""(to) => new Promise((done) => { const body = document.querySelector('#page-costs');
        body.addEventListener('scroll', () => done(body.scrollTop), { once: true }); body.scrollTop = to; })""", to)
    seen = lambda selector: page.locator(selector).evaluate(SEEN)

    def away():
        """Another page of Settings: Costs' level is put away with its body in it."""
        page.fill("#settings-search", "")
        page.locator(f'{HOME} [data-settings-open="models"]').click()
        page.locator('#page-settings [data-settings-page="models"]').wait_for(state="visible")

    def found(words, row):
        """Search for a row of Costs from that other page and open its result; whether the focused field is on screen."""
        away()
        page.fill("#settings-search", words)
        result = page.locator(f'#page-settings [data-settings-result="{row}"]')
        result.wait_for(state="visible")
        result.click()
        costs.wait_for(state="visible")
        page.wait_for_function("(id) => document.activeElement?.id === id", arg=f"setting-{row}")
        page.evaluate(SETTLED)
        return page.evaluate(f"() => ({SEEN})(document.activeElement)")

    open_settings(page, "costs")
    costs.wait_for(state="visible")
    fold = "#page-costs details:has(#setting-OUROBOROS_MAX_ROUNDS)"
    page.locator(fold).wait_for(state="attached")
    assert top() == 0 and not seen(f"{fold} > summary"), "the fold starts below the first screen at this size"
    assert found("Max rounds per task", "OUROBOROS_MAX_ROUNDS"), "a folded row found from the page's top is on screen"
    assert page.locator(fold).evaluate("(el) => el.open")
    low = page.evaluate("() => { const body = document.querySelector('#page-costs'); return body.scrollHeight - body.clientHeight; }")
    assert scroll(low) == low and not seen("#setting-TOTAL_BUDGET"), "scrolled away from the row near the top"
    assert found("Total budget", "TOTAL_BUDGET"), "a row near the top found after the page was scrolled away is on screen"
    # No row named: the page comes back where Settings left it.
    assert scroll(low) == low
    away()
    page.locator(f'{HOME} [data-settings-open="costs"]').click()
    costs.wait_for(state="visible")
    page.evaluate(SETTLED)
    assert top() == low, "a return without a row restores the page's place"


def test_one_body_serves_both_lists_with_its_reads_its_refresh_and_its_place_under_each(ui):
    """Settings › Costs, Dashboard › Costs and back: the same node moves, each showing reads the page once, one press of
    Refresh reads once (a second mount or a second set of listeners would double it), Refresh stands in the band of the
    list that shows the page and in neither otherwise, and the page stands where it was scrolled under each list."""
    page, _ = _open(ui, width=1087, height=740)
    _record_reads(page)
    # Costs' own reads: the totals, the 24 hours, its limits and the allowance (the passive quota view is also the
    # Settings list's, read beside the page, so it tells nothing of Costs alone here).
    names = ("totals", "period", "limits", "allowance")
    asked = lambda: [_asked(page, name) for name in names]

    def reads(expected, what):
        for name, count in zip(names, expected):
            page.wait_for_function(f"(n) => window.__reads.filter((read) => ({_READ[name]})(new URL(read.url, location.href), read)).length >= n", arg=count)
        page.wait_for_timeout(150)
        assert asked() == expected, what

    band = lambda: page.evaluate("""() => { const refresh = document.querySelector('#btn-refresh-costs');
        return [refresh.closest('.page').id, refresh.getClientRects().length > 0,
            ...['settings', 'dashboard'].map((place) => document.querySelector(`#page-${place} > .app-page-header`).hasAttribute('data-controls'))]; }""")
    scroll = lambda top: page.evaluate("""(top) => new Promise((done) => { const body = document.querySelector('#page-costs');
        body.addEventListener('scroll', () => done(body.scrollTop), { once: true }); body.scrollTop = top; })""", top)
    place = lambda: page.evaluate("() => [window.__costs === document.querySelector('#page-costs'), document.querySelectorAll('#page-costs').length, "
                                  "document.querySelector('#page-costs').closest('.page').id, document.querySelector('#page-costs').scrollTop]")

    open_settings(page, "costs")
    reads([1, 1, 1, 1], "opened under Settings, the page reads each of its facts once")
    page.evaluate("() => { window.__costs = document.querySelector('#page-costs'); }")
    assert band() == ["page-settings", True, True, False], "Refresh stands in Settings' band over the page"
    assert scroll(300) == 300
    # The Dashboard shows the same page: the one body moves there, and that showing reads once.
    _nav(page, "dashboard", 1087)
    page.click('[data-dashboard-tab="costs"]')
    page.wait_for_selector("#dashboard-panel-costs.active #page-costs")
    reads([2, 2, 2, 2], "shown under the Dashboard, it reads each once more")
    assert place() == [True, 1, "page-dashboard", 0], "the same node, at its top the first time under this list"
    assert band() == ["page-dashboard", True, False, True], "Refresh moved with its page"
    assert scroll(150) == 150
    page.click("#btn-refresh-costs")
    reads([3, 3, 2, 3], "one press of Refresh reads the totals, the period and the allowance once each")
    # Settings still holds Costs as its open page: returning there takes the body back, where Settings left it.
    _nav(page, "settings", 1087)
    page.wait_for_selector('#page-settings [data-settings-page="costs"] #page-costs')
    reads([4, 4, 3, 4], "and that showing reads once")
    assert place() == [True, 1, "page-settings", 300]
    assert band() == ["page-settings", True, True, False]
    page.click("#btn-refresh-costs")
    reads([5, 5, 3, 5], "Refresh works from Settings' band too")
    # Another page of Settings: Costs is on screen nowhere, its Refresh is in no band, and nothing reads.
    page.locator(f'{HOME} [data-settings-open="models"]').click()
    page.locator('#page-settings [data-settings-page="models"]').wait_for(state="visible")
    assert band() == ["page-settings", False, False, False], "no Refresh of Costs over Models"
    page.evaluate(NOW)
    page.wait_for_timeout(300)
    assert asked() == [5, 5, 3, 5], "a save elsewhere reads nothing for a page no list shows"
    _nav(page, "dashboard", 1087)
    page.wait_for_selector("#dashboard-panel-costs.active #page-costs")
    assert place() == [True, 1, "page-dashboard", 150], "the Dashboard has it where the Dashboard left it"


def test_a_field_typed_under_one_list_is_left_and_saved_once_when_the_other_list_takes_its_page(ui):
    page, saves = _open(ui, tab="evolution")
    open_settings(page, "evolution")
    field = f"setting-{BUDGET}"
    page.wait_for_function("([id, value]) => document.querySelector(`#page-settings #${id}`)?.value === value", arg=[field, str(STORED[BUDGET])])
    page.fill(f"#{field}", "12")
    page.evaluate("(id) => { window.__field = document.getElementById(id); }", field)
    assert saves == [], "typing saves nothing"
    # The rail's Dashboard, pressed without moving the focus (as WebKit's own press of a button does): the Dashboard's
    # open page is Evolution, so its list takes the body while the field still holds the focus.
    page.evaluate("document.querySelector('[data-nav-page=dashboard]').click()")
    page.wait_for_selector(f"#dashboard-panel-evolution.active #{field}")
    page.wait_for_function("([id, words]) => document.getElementById(id)?.textContent === words",
                           arg=[f"{field}-result", "Saved · applies to new tasks · was 5 · Undo"])
    assert page.evaluate("(id) => [window.__field === document.getElementById(id), window.__field.value]", field) == [True, "12"], \
        "the same field, with what was typed"
    assert saves == [{BUDGET: 12}], "left before its page moved, so it was written once"


@pytest.mark.parametrize("tab,read,period", [("consciousness", "/api/consciousness", 21_000), ("storage", "/api/storage", 1_500)])
def test_a_page_refreshes_while_either_list_shows_it_and_stops_when_neither_does(ui, tab, read, period):
    """One column, where a list alone holds its page undrawn: the page's own refresh runs while Settings shows it as it
    does under the Dashboard, ends when its level closes, and neither list alone (Settings', then the Dashboard's with
    the page still its selected one) starts a read; opening the page under the Dashboard reads again."""
    page, _ = _open(ui, width=390, height=844, consciousness={} if tab == "consciousness" else None)
    count = lambda: page.evaluate("(path) => window.__reads.filter((read) => new URL(read.url, location.href).pathname === path).length", read)
    _nav(page, "dashboard", 390)
    page.click(f'[data-dashboard-tab="{tab}"]')
    page.wait_for_selector(f"#dashboard-panel-{tab}.active")
    _record_reads(page)
    open_settings(page, tab)
    page.wait_for_function("(path) => window.__reads.some((read) => new URL(read.url, location.href).pathname === path)", arg=read)
    with page.expect_response(_answers(read)) as refreshed:
        page.clock.fast_forward(period)
    _applied(page, refreshed)
    page.locator("#page-settings > .app-page-header [data-shell-back]").click()
    page.locator(HOME).wait_for(state="visible")
    page.wait_for_timeout(100)
    shown = count()
    page.clock.fast_forward(period * 3)
    page.wait_for_timeout(200)
    assert count() == shown, "Settings' list alone: the page's refresh ended and nothing read"
    _nav(page, "dashboard", 390)
    assert page.locator("#page-dashboard").get_attribute("data-section-view") == "auto", "the Dashboard returns as its list"
    assert page.locator(f"#dashboard-tab-{tab}").get_attribute("aria-selected") == "true"
    page.clock.fast_forward(period * 3)
    page.wait_for_timeout(200)
    assert count() == shown, "the Dashboard's list alone, the page its selected one: still nothing read"
    page.click(f'[data-dashboard-tab="{tab}"]')
    page.wait_for_function("([path, n]) => window.__reads.filter((read) => new URL(read.url, location.href).pathname === path).length > n", arg=[read, shown])


def test_doors_between_these_pages_stay_under_the_list_the_person_is_in_and_doors_from_outside_open_the_dashboard(ui):
    page, _ = _open(ui, consciousness={})
    open_settings(page, "consciousness")
    settings_back = page.locator("#page-settings > .app-page-header [data-shell-back]")
    # Under Settings, Consciousness' allowance door opens Costs on its row under Settings, with the way back.
    page.click('#page-settings [data-setting-row="consciousness-allowance"]')
    page.locator('#page-settings [data-settings-page="costs"] > .dashboard-body').wait_for(state="visible")
    page.wait_for_function("(id) => document.activeElement?.id === id", arg=f"setting-{ALLOWANCE}")
    assert page.evaluate(WHERE, "costs")["active"] == "page-settings"
    assert settings_back.get_attribute("aria-label") == "Back to Settings › Consciousness"
    settings_back.click()
    page.locator('#page-settings [data-settings-page="consciousness"] > .dashboard-body').wait_for(state="visible")
    # And Costs' own door to Consciousness stays under Settings too.
    open_settings(page, "costs")
    page.click("#page-costs [data-costs-consciousness]")
    page.locator('#page-settings [data-settings-page="consciousness"] > .dashboard-body').wait_for(state="visible")
    assert page.evaluate(WHERE, "consciousness")["active"] == "page-settings"
    # A row of another Settings page that names such a page by its Dashboard door opens it here.
    page.evaluate("""async () => { const app = [...document.scripts].find((script) => /app\\.js/.test(script.src)).src;
        const pages = await import(new URL('modules/settings_pages.js', app).href);
        pages.registerSettingsPage('test-door', { title: 'Door', mount(_body, { ctx }) { window.__door = ctx.openSettings; } }); }""")
    open_settings(page, "test-door")
    page.evaluate("() => window.__door('dashboard:storage')")
    page.locator('#page-settings [data-settings-page="storage"] > .dashboard-body').wait_for(state="visible")
    assert page.evaluate(WHERE, "storage") == {"count": 1, "place": "page-settings", "drawn": 1, "active": "page-settings", "jump": False}
    # From outside these pages every door opens the Dashboard and takes the body back: the opener other callers use
    # (a skill's `dashboard:costs`), Main's budget sum, and the event a place's sheet raises.
    open_settings(page, "costs")
    assert page.evaluate(WHERE, "costs")["place"] == "page-settings"
    page.evaluate("() => window.__ouroSettings.open('dashboard:costs', { row: 'TOTAL_BUDGET' })")
    page.wait_for_selector("#dashboard-panel-costs.active #page-costs")
    page.wait_for_function("() => document.activeElement?.id === 'setting-TOTAL_BUDGET'")
    assert page.evaluate(WHERE, "costs") == {"count": 1, "place": "page-dashboard", "drawn": 1, "active": "page-dashboard", "jump": True}
    assert page.locator("#page-dashboard > .app-page-header [data-shell-back]").get_attribute("aria-label") == "Back to Settings › Costs"
    open_settings(page, "costs")
    _nav(page, "chat", 1087)
    page.evaluate("() => document.querySelector('#chat-budget-pill').click()")
    page.wait_for_selector("#dashboard-panel-costs.active #page-costs")
    assert page.evaluate(WHERE, "costs")["place"] == "page-dashboard"
    open_settings(page, "consciousness")
    page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-dashboard', { detail: { tab: 'consciousness' } }))")
    page.wait_for_selector("#dashboard-panel-consciousness.active .dashboard-body")
    assert page.evaluate(WHERE, "consciousness")["place"] == "page-dashboard"


# A skill's framed widget on Costs whose own stop takes a moment, answered here (no skill is installed). The page's one
# body may not move while that frame stops (live_pages.js), so the list a door opens gets the page a moment later.
SLOW_STOP = {"ui_tabs": [{"key": "slowstop:main", "skill": "slowstop", "tab_id": "main", "title": "Slow stop", "revision": "r1",
                          "generation": "g1", "render": {"kind": "module", "entry": "widget.js", "start": "auto", "page": "costs"}}]}
SLOW_STOP_SOURCE = "window.__ouroWidgetOnDispose(() => new Promise((resolve) => setTimeout(resolve, 650)));"
# Costs' body: the list that holds it and its frame's state; and the frame the test remembered: whether it is still in
# the page, and every list it stood under while it was (a frame moved while it runs would stand under two).
FRAME = """() => { const body = document.querySelector('#page-costs'), frame = body.querySelector('iframe');
    return { place: body.closest('.page').id, running: body.querySelector('[data-widget-status]')?.textContent === 'Running' && Boolean(frame),
        kept: Boolean(window.__frame?.isConnected), stood: [...(window.__stood || [])] }; }"""
REMEMBER = """() => { const frame = document.querySelector('#page-costs iframe');
    window.__watch?.disconnect();
    Object.assign(window, { __frame: frame, __stood: new Set([frame.closest('.page').id]),
        __watch: new MutationObserver(() => { if (frame.isConnected) window.__stood.add(frame.closest('.page').id); }) });
    window.__watch.observe(document.body, { childList: true, subtree: true }); }"""


@pytest.mark.parametrize("to", ["dashboard", "settings"])
def test_a_door_still_lands_on_its_row_or_at_the_top_when_its_page_arrives_after_a_frame_stopped(ui, to):
    """One list shows Costs with a skill's frame running, and a door from outside opens Costs under the other. The frame
    is told to stop and the body waits for it, so the list the door opened is on screen before its page: the row the door
    named is still opened and focused when the page arrives, a door that names none still lands at the top, and the
    frame is never moved while it runs. A door the person left before the page arrived lands nothing later."""
    page, _ = _open(ui, width=1087, height=600)
    page.route("**/api/widgets", lambda route: route.fulfill(content_type="application/json", body=json.dumps(SLOW_STOP)))
    page.route("**/api/extensions/slowstop/module/widget.js*",
               lambda route: route.fulfill(content_type="application/javascript", body=SLOW_STOP_SOURCE))
    # The saved launch choices, read with the placements: none overridden, so a widget that starts by itself does.
    page.route("**/api/ui/preferences", lambda route: route.fulfill(content_type="application/json", body=json.dumps(
        {"widget_start_mode": {}})) if route.request.method == "GET" else route.fallback())
    origin = "settings" if to == "dashboard" else "dashboard"
    top = lambda: page.evaluate("() => document.querySelector('#page-costs').scrollTop")
    focused = lambda: page.evaluate("() => document.activeElement?.id || ''")

    def show(place):
        """Costs under a list as its own navigation shows it: the sidebar's row, the list's own row, Settings' level."""
        if place == "settings":
            open_settings(page, "costs")
        else:
            _nav(page, "dashboard", 1087)
            page.click('[data-dashboard-tab="costs"]')
        page.wait_for_function(f"(place) => {{ const at = ({FRAME})(); return at.place === place && at.running; }}", arg=f"page-{place}")

    def door(row=""):
        """The opener other callers use, from the list that shows the page now. The other list is on screen at once, its
        page still on its way; the frame that runs is remembered first."""
        page.evaluate(REMEMBER)
        waits = page.evaluate("""async ([path, row]) => { await window.__ouroSettings.open(path, row ? { row } : {});
            return [document.querySelector('.page.active').id, document.querySelector('#page-costs').closest('.page').id]; }""",
                              ["dashboard:costs" if to == "dashboard" else "costs", row])
        assert waits == [f"page-{to}", f"page-{origin}"], "the list the door opened shows, and the body waits for its frame to stop"

    def arrived():
        page.wait_for_function(f"(place) => {{ const at = ({FRAME})(); return at.place === place && at.running; }}", arg=f"page-{to}")
        assert page.evaluate(FRAME) == {"place": f"page-{to}", "running": True, "kept": False, "stood": [f"page-{origin}"]}, \
            "the frame that ran was stopped where it stood and a new one started: it never moved"
        page.evaluate(SETTLED)

    # The list the doors will open has Costs scrolled down, so its place for the page is not the top.
    show(to)
    low = page.evaluate("""() => new Promise((done) => { const body = document.querySelector('#page-costs');
        body.addEventListener('scroll', () => done(body.scrollTop), { once: true }); body.scrollTop = body.scrollHeight; })""")
    assert low > 0
    # A door that names no row: the page arrives at its top, as a forward jump lands.
    show(origin)
    door()
    arrived()
    assert top() == 0, "a door without a row lands at the top"
    # A door that names a folded row below the first screen: the row is opened, on screen and under the focus.
    show(origin)
    door("OUROBOROS_MAX_ROUNDS")
    arrived()
    assert focused() == "setting-OUROBOROS_MAX_ROUNDS", "the row the door named is under the focus when its page has arrived"
    assert page.evaluate(f"() => [document.activeElement.closest('details').open, ({SEEN})(document.activeElement)]") == [True, True]
    # A door the person leaves before its page arrives: when that list is shown again later, nothing takes the focus to
    # the row.
    show(origin)
    page.evaluate(REMEMBER)
    page.evaluate("""async (path) => { await window.__ouroSettings.open(path, { row: 'TOTAL_BUDGET' });
        document.querySelector('[data-nav-page="chat"]').click(); }""", "dashboard:costs" if to == "dashboard" else "costs")
    page.wait_for_selector("#page-chat.active")
    page.wait_for_function("() => !window.__frame.isConnected")
    _nav(page, to, 1087)
    arrived()
    assert focused() != "setting-TOTAL_BUDGET", "a landing never comes late"


@pytest.mark.parametrize("width,height", [(390, 844), (844, 390), (820, 1180), (1180, 820)])
def test_on_a_phone_and_a_tablet_either_way_up_settings_shows_the_page_as_one_level_with_back_where_the_list_gives_way(ui, width, height):
    page, _ = _open(ui, width=width, height=height, touch=True)
    open_settings(page, "costs")
    page.locator('#page-settings [data-settings-page="costs"] > .dashboard-body').wait_for(state="visible")
    # The section's own box decides (ui.css @container sectionplace): from 40rem the list stands beside the page.
    two = page.evaluate("() => document.querySelector('#page-settings').getBoundingClientRect().width >= 40 * parseFloat(getComputedStyle(document.documentElement).fontSize)")
    assert two == {(390, 844): False, (1180, 820): True}.get((width, height), two), "a phone upright stacks; a tablet on its side holds two panes"
    back = page.locator("#page-settings > .app-page-header [data-shell-back]")
    refresh = page.locator("#btn-refresh-costs")
    assert page.locator(HOME).is_visible() == two, "one level at a time where the list gives way"
    assert refresh.is_visible(), "Refresh is reachable in Settings' band"
    box = refresh.bounding_box()
    assert box["x"] >= 0 and box["x"] + box["width"] <= width and box["y"] >= 0, box
    assert _sideways(page) == []
    if two:
        assert back.count() == 0
        return
    back.wait_for(state="visible")
    assert back.get_attribute("aria-label") == "Back to Settings"
    line = back.bounding_box()
    assert abs((line["y"] + line["height"] / 2) - (box["y"] + box["height"] / 2)) <= 2, "Back and Refresh share the band's one row"
    back.click()
    page.locator(HOME).wait_for(state="visible")
    assert not refresh.is_visible(), "no Refresh over the list"


# The open page's pane and its shown panel: how the pane lays the panel out, and the panel's box.
PANE = """() => { const place = document.querySelector('#page-dashboard');
    const pane = place.querySelector('.dashboard-panels'), panel = pane.querySelector('.dashboard-panel.active');
    const style = getComputedStyle(pane), r = panel.getBoundingClientRect();
    return { view: place.dataset.sectionView, tab: panel.dataset.dashboardPanel, display: style.display,
        direction: style.flexDirection, panel: [r.left, r.top, r.width, r.height] }; }"""


def test_a_wide_dashboard_lays_out_its_page_alike_whether_it_stands_beside_the_list_on_its_own_or_was_chosen(ui):
    # Two panes show an automatic view's pane through ui.css's shared rule, which draws a pane as a grid; the
    # Dashboard's pane stays the flex column its panels fill (style.css), so the shown panel keeps one box in both views.
    page, _ = _open(ui, width=1087, height=740)
    _nav(page, "dashboard", 1087)
    page.wait_for_selector("#page-dashboard .dashboard-panel.active")
    settle = "() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))"
    page.evaluate(settle)
    automatic = page.evaluate(PANE)
    page.click(f'[data-dashboard-tab="{automatic["tab"]}"]')  # the same row: now a chosen page
    page.wait_for_function("() => document.querySelector('#page-dashboard').dataset.sectionView === 'page'")
    page.evaluate(settle)
    chosen = page.evaluate(PANE)
    assert (automatic["view"], chosen["view"], chosen["tab"]) == ("auto", "page", automatic["tab"]), (automatic, chosen)
    assert [automatic["display"], automatic["direction"]] == [chosen["display"], chosen["direction"]] == ["flex", "column"], \
        (automatic, chosen)
    assert automatic["panel"] == chosen["panel"], (automatic, chosen)


def test_no_tab_scrolls_sideways_at_the_floor_and_a_three_way_choice_keeps_one_line(ui):
    page, _ = _open(ui, tab="consciousness", width=320, height=640)
    for tab in TABS:
        if not page.locator(f'[data-dashboard-tab="{tab}"]').is_visible():
            page.locator('#page-dashboard [data-shell-back]').click()
        page.click(f'[data-dashboard-tab="{tab}"]')
        page.wait_for_selector(f"#dashboard-panel-{tab}.active")
        page.wait_for_timeout(200)
        assert _sideways(page) == [], tab
    page.locator('#page-dashboard [data-shell-back]').click()
    page.click('[data-dashboard-tab="consciousness"]')
    # DESIGN:432–437: one line when its words fit; otherwise the strip wraps inside its row, never sideways.
    strip = page.evaluate(STRIP_MEASURE, ['OUROBOROS_CONSCIOUSNESS_AUTONOMY',
        '#page-dashboard [data-setting-row="OUROBOROS_CONSCIOUSNESS_AUTONOMY"] .ui-segment-group'])
    assert [button['label'] for button in strip['buttons']] == ['Advises', 'Acts', 'Changes itself']
    if strip['needed'] <= strip['row']['right'] - strip['row']['left'] + 0.5:
        assert len({round(button['top']) for button in strip['buttons']}) == 1, strip
    assert all(button['lines'] == 1 and button['left'] >= strip['left']
               and button['right'] <= strip['right'] + 0.5 for button in strip['buttons']), strip
    assert not strip['spills'] and strip['left'] >= strip['row']['left'] - 0.5 and strip['right'] <= strip['row']['right'] + 0.5, strip
    # A number and a door keep their place at the row's end; a range goes under its words. "At the row's end" is
    # beside the words: right of the name and no lower than the last line under it. (The control is centred against
    # the name and its line of meaning, so beside three such lines a 34 px number starts a pixel under the name's own
    # line: its top against the name's bottom said nothing about where it stands.)
    ends = page.evaluate("""() => Object.fromEntries(['OUROBOROS_CONSCIOUSNESS_MAX_TASKS', 'consciousness-allowance', 'OUROBOROS_BG_WAKEUP'].map((id) => {
        const row = document.querySelector(`#page-dashboard [data-setting-row="${id}"]`);
        const box = (selector) => row.querySelector(selector).getBoundingClientRect();
        const [title, meta, actions] = [box('.ui-row-title'), box('.ui-row-meta'), box('.ui-row-actions')];
        return [id, actions.left >= title.right - 1 && actions.top < Math.max(title.bottom, meta.bottom)]; }))""")
    assert ends == {"OUROBOROS_CONSCIOUSNESS_MAX_TASKS": True, "consciousness-allowance": True, "OUROBOROS_BG_WAKEUP": False}, ends


@pytest.mark.parametrize("width,height", [(1087, 740), (390, 844)])
def test_a_door_shares_its_row_with_a_long_value_and_keeps_its_chevron_beside_it(ui, width, height):
    page, _ = _open(ui, width=width, height=height)
    route = {"value": "anthropic/claude-opus-5.5", "layer": "main", "local": False}
    page.route("**/api/consciousness*", lambda served: served.fulfill(
        content_type="application/json", body=json.dumps({"model_route": route})))
    _nav(page, "dashboard", width)
    page.click('[data-dashboard-tab="consciousness"]')
    model_row = '#page-dashboard [data-setting-row="consciousness-model"]'
    page.wait_for_function("(s) => document.querySelector(s)?.querySelector('[data-row-value]')?.textContent === '$20'",
                           arg='#page-dashboard [data-setting-row="consciousness-allowance"]')

    def measure(expected):
        page.wait_for_function("([s, words]) => document.querySelector(s)?.querySelector('[data-row-value]')?.textContent === words",
                               arg=[model_row, expected])
        return page.evaluate("""() => {
            const ids = ['consciousness-allowance', 'consciousness-model', 'consciousness-safety', 'consciousness-places', 'consciousness-evolution'];
            const lines = (el) => el ? Math.round(el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).lineHeight)) : 0;
            return Object.fromEntries(ids.map((id) => {
                const row = document.querySelector(`#page-dashboard [data-setting-row="${id}"]`);
                const r = row.getBoundingClientRect();
                const [title, meta, actions, value, chevron] = ['.ui-row-title', '.ui-row-meta', '.ui-row-actions', '[data-row-value]', '.ui-door-sign']
                    .map((s) => row.querySelector(s));
                const [t, m, a, c] = [title, meta, actions, chevron].map((el) => el.getBoundingClientRect());
                const v = value && value.getClientRects().length ? value.getBoundingClientRect() : null;
                return [id, {
                    rowWidth: r.width,
                    titleLines: lines(title),
                    valueWidth: v ? v.width : 0,
                    valueLines: v ? lines(value) : 0,
                    valueAlign: value ? getComputedStyle(value).textAlign : null,
                    actionsBeside: a.left >= t.right - 1 && a.top < Math.max(t.bottom, m.bottom),
                    chevronBeside: !v || (c.left >= v.right - 1 && c.top < v.bottom - 0.5),
                    chevronEndGap: r.right - c.right,
                }];
            }));
        }""")

    medium = measure("anthropic/claude-opus-5.5 (Main model)")
    assert all(d["actionsBeside"] and d["chevronBeside"] and d["chevronEndGap"] <= 16 for d in medium.values()), medium
    assert medium["consciousness-model"]["titleLines"] == 1
    assert medium["consciousness-model"]["valueLines"] <= (1 if width >= 1000 else 2), medium["consciousness-model"]

    # A known provider kind is stripped from the shown route; an unknown head is one OpenRouter id shown whole (#3943).
    route["value"] = "openrouter::meta-llama/llama-4-maverick-17b-128e-instruct"
    with page.expect_response(_answers("/api/consciousness")) as refreshed:
        page.clock.fast_forward(21_000)
    _applied(page, refreshed)
    long_route = measure("meta-llama/llama-4-maverick-17b-128e-instruct (Main model)")
    assert all(d["actionsBeside"] and d["chevronBeside"] and d["chevronEndGap"] <= 16 for d in long_route.values()), long_route
    model = long_route["consciousness-model"]
    assert model["titleLines"] == 1 and model["valueAlign"] == "end", model
    assert model["valueWidth"] > model["rowWidth"] * 0.55 and model["valueLines"] <= 3, model
    assert _sideways(page) == []

    # The shared sign, a chevron or ↗ (Circles leaves), is drawn for left to right and turns with the reading direction.
    turns = """() => [...document.querySelectorAll('#page-dashboard [data-setting-row] .ui-door-sign > svg')]
        .map((glyph) => [glyph.parentElement.hasAttribute('data-out'), getComputedStyle(glyph).scale])"""
    ltr = page.evaluate(turns)
    page.evaluate("document.documentElement.dir = 'rtl'")
    rtl = page.evaluate(turns)
    page.evaluate("document.documentElement.removeAttribute('dir')")
    assert {out for out, _ in ltr} == {True, False}, ltr
    assert {scale for _, scale in ltr} == {"none"} and {scale for _, scale in rtl} == {"-1 1"}, (ltr, rtl)


# The channel row as it rests: its line's words, the choices' top and the card's height, against the row's own top.
CHANNEL_REST = """(row) => {
    const node = document.querySelector(row);
    const card = node.closest('section.ui-card');
    const top = node.getBoundingClientRect().top;
    const choices = node.querySelector('.settings-choices').getBoundingClientRect();
    return { words: node.querySelector('[data-setting-meta]').textContent, choices: Math.round((choices.top - top) * 10) / 10,
             card: Math.round(card.getBoundingClientRect().height * 10) / 10,
             pressed: [...node.querySelectorAll('[aria-pressed="true"]')].map((choice) => choice.dataset.settingValue) };
}"""
AT_REST = """() => !document.querySelector('[data-leaving]') && document.getAnimations().every((animation) =>
    animation.playState !== 'running' || animation.effect?.getComputedTiming?.().iterations === Infinity)"""


def _held_settings(ui, width, height, document):
    """The app whose reads of the settings document wait here until `page.release(how)` settles them and every later
    one ('fail', or 'answer' with `document`)."""
    ui["settings"].update(STORED)
    page = ui["new_page"](viewport={"width": width, "height": height}, has_touch=width < 720)
    held, fate = [], ["hold"]

    def settle(route, how):
        if how == "fail":
            route.fulfill(status=500, content_type="application/json", body=json.dumps({"error": "refused"}))
        else:
            route.fulfill(content_type="application/json", body=json.dumps(document))

    def read(route):
        if route.request.method != "GET":
            route.fallback()
        elif fate[0] == "hold":
            held.append(route)
        else:
            settle(route, fate[0])

    def release(how):
        fate[0] = how
        while held:
            settle(held.pop(0), how)

    page.route(lambda url: urlparse(url).path == "/api/settings" and not urlparse(url).query, read)
    page.release = release
    return page


@pytest.mark.parametrize("width,height", [(1360, 900), (390, 844)])
def test_the_channel_choices_stay_put_while_its_line_says_reading_could_not_be_read_and_its_words(ui, width, height):
    """Issue #3469: a row with no line of its own said "Reading…" until the first read landed and then gave the line
    back, moving the choices under the pointer by 25 px. "Reading…", a failed read's "Could not be read" and what the
    row shows once read stand in one place: the choices under them do not move and the card keeps its height."""
    document = {**ui["settings"], **STORED, CHANNEL: "stable", "_meta": {**ui["settings"]["_meta"], "effects": EFFECTS}}
    page = _held_settings(ui, width, height, document)
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    _nav(page, "dashboard", width)
    page.click('[data-dashboard-tab="updates"]')
    row = f'#page-dashboard [data-setting-row="{CHANNEL}"]'
    page.wait_for_function("(row) => document.querySelector(row)?.querySelector('[data-setting-meta]')?.textContent === 'Reading…'", arg=row)
    page.wait_for_function(AT_REST)
    reading = page.evaluate(CHANNEL_REST, row)
    shot = f"3469-channel-{page.context.browser.browser_type.name}-{width}"
    capture(page, f"{shot}-reading")
    page.release("fail")
    page.wait_for_function("(row) => document.querySelector(row).querySelector('[data-setting-meta]').textContent === 'Could not be read'", arg=row)
    page.wait_for_function(AT_REST)
    failed = page.evaluate(CHANNEL_REST, row)
    capture(page, f"{shot}-failed")
    page.release("answer")
    page.evaluate("window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'updates' } }))")
    page.wait_for_selector(f'{row} [data-setting-value="stable"][aria-pressed="true"]')
    page.wait_for_function(AT_REST)
    landed = page.evaluate(CHANNEL_REST, row)
    capture(page, f"{shot}-landed")
    assert reading["choices"] == failed["choices"] == landed["choices"], ("the choices moved", reading, failed, landed)
    assert reading["card"] == failed["card"] == landed["card"], ("the card changed its height", reading, failed, landed)
    assert [reading["words"], failed["words"]] == ["Reading…", "Could not be read"], (reading, failed)
    assert landed["words"] not in ("Reading…", "Could not be read") and landed["pressed"] == ["stable"], landed
    page.close()


def test_a_card_whose_rows_are_all_left_out_hides_after_a_reconnect_read_as_after_its_own(ui):
    """Issue #3469: on a managed deployment whose first read failed, the socket reconnects and the Dashboard reads on
    its `open`: the channel row is left out and its card goes too, as when the tab reads the same document itself (a
    card with a row shown stays: the node test's other direction, and every other test of this tab)."""
    managed = {**ui["settings"], **STORED, "_meta": {**ui["settings"]["_meta"], "effects": EFFECTS,
                                                     "policy_state": {"deployment": {"source": "deployment_policy", "version": 1}}}}
    page = _held_settings(ui, 1360, 900, managed)
    sockets = []

    def socket(ws):
        sockets.append(ws)
        ws.send(PROFILE_FRAME)  # the serving socket proves the document's profile first
        ws.send(json.dumps({"type": "heartbeat"}))

    page.route_web_socket("**/ws", socket)
    # One served SHA: a reconnect keeps the page (ws.js `decide`), where an answer without it reloads.
    page.route(lambda url: urlparse(url).path == "/api/state", lambda route: route.fulfill(content_type="application/json", body=json.dumps(
        {"supervisor_ready": True, "active_chat_activities": [], "projects": [], "sha": "guard-3469"})))
    page.release("fail")
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    _nav(page, "dashboard", 1360)
    page.click('[data-dashboard-tab="updates"]')
    row = f'#page-dashboard [data-setting-row="{CHANNEL}"]'
    page.wait_for_function("(row) => document.querySelector(row)?.querySelector('[data-setting-meta]')?.textContent === 'Could not be read'", arg=row)
    state = f"""() => {{ const node = document.querySelector('{row}'); const card = node.closest('section.ui-card');
        return [node.hidden, card.hidden, Math.round(card.getBoundingClientRect().height)]; }}"""
    assert page.evaluate(state)[:2] == [False, False], "the failed read leaves the row saying so in its card"
    with page.expect_response(lambda response: urlparse(response.url).path == "/api/settings" and response.request.method == "GET"
                              and response.status == 200) as reread:
        page.release("answer")
        count = len(sockets)
        sockets[-1].close()
    reread.value.finished()
    assert len(sockets) > count, "the page opened a new socket"
    page.wait_for_function(f"() => document.querySelector('{row}').hidden")
    page.wait_for_function(AT_REST)
    capture(page, f"3469-card-{page.context.browser.browser_type.name}-after-reconnect")
    assert page.evaluate(state) == [True, True, 0], ("the reconnect read left the row out and its card stood", page.evaluate(state))
    page.close()
