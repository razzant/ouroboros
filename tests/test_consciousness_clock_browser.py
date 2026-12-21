"""Own-clock deadlines and separate wake lists on the shared desktop/touch UI."""
import pytest

from tests.test_subscription_setup_browser import subscription_ui as subscription_ui

pytestmark = [pytest.mark.ui_browser]


@pytest.mark.parametrize("width,zone,telegram", [(1280, "UTC", False), (390, "Europe/Moscow", False),
                                               (390, "Europe/Moscow", True)])
def test_deadline_and_both_lists_refresh_without_reload_or_hover(subscription_ui, width, zone, telegram):
    ui = subscription_ui
    page = ui["new_page"](viewport={"width": width, "height": 844}, has_touch=width < 980, timezone_id=zone)
    page.route("**/own-clock", lambda route: route.fulfill(content_type="text/html", body="""
        <!doctype html><html data-theme="light"><head><meta charset="UTF-8">
        <meta name="viewport" content="width=device-width,initial-scale=1">
        <link rel="stylesheet" href="/static/ui.css"><link rel="stylesheet" href="/static/style.css">
        <link rel="stylesheet" href="/static/settings.css"><link rel="stylesheet" href="/static/cards.css">
        <link rel="stylesheet" href="/static/room_work.css"><link rel="stylesheet" href="/static/consciousness.css">
        <style>body{display:block;margin:0}#bar{position:relative}#mount{height:70dvh;padding:16px}</style>
        </head><body><header id="bar" class="chat-page-header app-page-bar">
        <div class="app-page-title-block">Main</div></header><main id="mount"></main></body></html>
    """))
    page.goto(ui["url"] + "/own-clock")
    page.evaluate("""async ({ width, telegram }) => {
        document.documentElement.dataset.layout = width < 980 ? 'stack' : 'docked';
        if (telegram) {
            document.documentElement.dataset.host = 'telegram';
            window.Telegram = { WebApp: { platform: 'ios' } };
        }
        const { normalizeConsciousness } = await import('/static/modules/consciousness_api.js');
        const { initConsciousnessDashboard } = await import('/static/modules/consciousness_dashboard.js');
        const { createConsciousnessStatus } = await import('/static/modules/consciousness_status.js');
        Date.now = () => Date.parse('2027-01-15T12:00:00Z');
        window.raw = { enabled: true, status: 'due', detail: 'Due since 11:30; the wake-up has not started yet.',
            next_wake_at: '2027-01-15T11:50:00Z', appointment_at: '2027-01-15T11:30:00Z',
            recent_wakes_coverage: 'wakes that reached a model call in the last 48 h',
            recent_wakes: ['own', 'focus'].flatMap(cause => Array.from({ length: 4 }, (_, n) => ({
                task_id: `${cause}-${n}`, cause, summary: `${cause} note ${n}`, phase: 'done',
                note: `The whole ${cause} note ${n}.`, started_at: '2027-01-15T11:00:00Z',
                ...(cause === 'focus' && n === 0 ? { checks: [{ chip: 'sent_despite', tool: 'place_reply' }] } : {})
            }))) };
        window.snapshot = () => normalizeConsciousness(raw);
        window.cx = createConsciousnessStatus({ bar: document.querySelector('#bar'), read: async () => snapshot() });
        window.dash = initConsciousnessDashboard({ mount: document.querySelector('#mount'),
            read: async () => snapshot(), readPlacesFn: async () => ({ places: [] }),
            markdown: { mount() {}, enhance() {}, destroy() {} } });
        window.repaint = async () => {
            cx.update({ bg_consciousness_enabled: true, bg_consciousness_state: raw });
            await dash.refresh();
        };
        await repaint();
    }""", {"width": width, "telegram": telegram})
    chip = page.locator(".cx-chip")
    since = "since 11:30" if zone == "UTC" else "since 14:30"
    detail = "Due since 11:30; the wake-up has not started yet."
    assert chip.get_attribute("aria-label") == "Consciousness: " + detail
    assert page.locator(".cx-chip-word").inner_text() == since
    assert page.locator(".cx-chip-word").is_visible()
    if width >= 980:
        assert page.locator(".cx-chip-word").inner_text() == since
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.locator(".cx-chip-word").is_visible()
        assert chip.get_attribute("aria-label") == "Consciousness: " + detail
        page.set_viewport_size({"width": width, "height": 844})
        page.wait_for_function("!document.querySelector('.cx-chip-word').hidden")
    chip.tap() if width < 980 else chip.click()
    assert page.locator(".cx-state").inner_text() == detail
    summary = page.locator("[data-cx-summary]").inner_text()
    assert summary.count(detail) == 1 and "since" not in summary.replace(detail, "")
    coverage = "wakes that reached a model call in the last 48 h"
    for selector in [".cx-shade", "[data-cx-wakes]"]:
        assert page.locator(selector).inner_text().count(coverage) == 1
    for group, title in [("own", "Its own wakes"), ("places", "Wakes in places")]:
        assert page.locator(f'.cx-shade [data-wakes="{group}"] li').count() == 3
        region = page.locator(f'[data-cx-wake-group="{group}"]')
        assert region.get_attribute("aria-label") == title
        assert region.locator("[data-wake]").count() == 4
    box = page.locator(".cx-shade").bounding_box()
    assert 0 <= box["x"] and box["x"] + box["width"] <= width + 1
    assert box["y"] + box["height"] <= 844
    page.locator(".cx-shade .cx-door").first.scroll_into_view_if_needed()
    assert page.locator(".cx-shade .cx-door").first.is_visible()
    page.evaluate("cx.close()")
    wake = page.locator('[data-wake="focus-0"]')
    assert wake.locator(".consciousness-wake-checks").inner_text() == "The reply was allowed despite the check"
    uncertain = wake.get_by_text("This does not confirm that the action happened.", exact=False)
    assert wake.locator("details").evaluate("el => el.open") is False
    wake.locator("summary").click()
    assert wake.locator("details").evaluate("el => el.open") is True and uncertain.is_visible()
    own_note = page.locator('[data-cx-wake-group="own"] summary').first
    own_note.tap() if width < 980 else own_note.click()
    page.wait_for_function("document.querySelector('[data-cx-wake-group=own] details').open")
    page.evaluate("async () => { raw.recent_wakes = raw.recent_wakes.filter(row => row.cause === 'own'); await repaint(); }")
    assert page.locator('[data-cx-wake-group="own"] details').first.evaluate("el => el.open")
    # The reader keeps the open note across a refresh until they close it.
    assert wake.locator("details").evaluate("el => el.open") and uncertain.is_visible()
    wake.locator("summary").click()
    wake.wait_for(state="detached")
    assert "No wakes in places in the last 48 h." in page.locator('[data-cx-wake-group="places"]').inner_text()
    own_note.tap() if width < 980 else own_note.click()
    page.wait_for_function("!document.querySelector('[data-cx-wake-group=own] details').open")
    page.evaluate("async () => { raw.recent_wakes = []; await repaint(); }")
    chip.tap() if width < 980 else chip.click()
    for text in ["No own wakes with a recorded model call in the last 48 h.", "No wakes in places in the last 48 h."]:
        assert text in page.locator(".cx-shade").inner_text()
        assert text in page.locator("[data-cx-wakes]").inner_text()
    page.evaluate("async () => { raw.status = 'sleeping'; raw.detail = 'Sleeping until 14:20.'; raw.next_wake_at = '2027-01-15T14:20:00Z'; await repaint(); }")
    assert page.locator(".cx-chip-word").inner_text() == ("14:20" if zone == "UTC" else "17:20")
    assert chip.get_attribute("aria-label") == "Consciousness: Sleeping until 14:20."
    assert page.locator(".cx-state").inner_text() == "Sleeping until 14:20."
    assert "17:20" not in page.locator("[data-cx-summary]").inner_text()
    # The production shape (describe_consciousness_state always names the position): the switch keeps the header and
    # the held wake's sentence is its own block's, in the Shade and on the Dashboard alike.
    page.evaluate("async () => { raw.position = 'Also on its own and in places'; raw.live_wake_task_id = 'held'; raw.live_wake_held = true; raw.status = 'wake_paused'; raw.detail = 'Its own wake-up is paused or waiting in the queue; its card shows why.'; await repaint(); }")
    assert "since" not in chip.get_attribute("aria-label")
    assert page.locator(".cx-chip-word").is_hidden()
    assert page.locator(".cx-shade .cx-state").inner_text() == "Also on its own and in places"
    assert page.locator(".cx-shade .cx-state-note").is_hidden()
    assert "paused" in page.locator(".cx-shade .cx-held-text").inner_text()
    assert "paused" in page.locator("[data-cx-held] .cx-held-text").inner_text()
    assert "paused" not in page.locator("[data-cx-summary]").inner_text(), "the headline does not say it again"
    assert "Due since" not in page.locator("[data-cx-summary]").inner_text()
    page.evaluate("cx.close(); dash.destroy(); cx.destroy()")


# The Shade's wake lists (its own, the places') as laid out: each list's box and each row's time, words, result, the gap
# between its lines and whether it is a door (a button to its card in Main or to its place); the scale's first step.
_WAKE_ROWS = """() => {
    const lists = [...document.querySelectorAll('.cx-shade .cx-wakes')];
    const box = (n) => { const r = n.getBoundingClientRect(); return {x: r.left, r: r.right, y: r.top, b: r.bottom, w: r.width}; };
    return {dir: getComputedStyle(lists[0]).direction, step: getComputedStyle(lists[0]).getPropertyValue('--space-1').trim(),
        lists: lists.map((list) => ({key: list.dataset.wakes, list: box(list), rows: [...list.querySelectorAll('.cx-wake')].map((row) => ({
            door: row.tagName === 'BUTTON', time: box(row.querySelector('.cx-wake-time')), text: box(row.querySelector('.cx-wake-text')),
            outcome: box(row.querySelector('.cx-wake-outcome')), row: box(row), gap: getComputedStyle(row).rowGap,
            overflow: row.scrollWidth - row.clientWidth}))}))};
}"""


@pytest.mark.parametrize("width,direction", [(390, "ltr"), (390, "rtl"), (1280, "ltr")])
def test_a_narrow_wake_list_puts_the_time_and_result_over_the_whole_words(subscription_ui, width, direction):
    """In a narrow list (a phone; owner 27.11.2026, #4371 item 9) each of the Shade's wakes, its own and those in places,
    a plain row or a door alike, says its time and its result on the first line, at its two ends in the writing
    direction, and its words take the list's whole width under them, so the next wake shows; a long result wraps at its
    end inside the row. A wide list keeps one line a wake. The rows follow the list's width, not the window's: in a desk
    window a narrower list stacks them, a wider one not."""
    ui = subscription_ui
    page = ui["new_page"](viewport={"width": width, "height": 844}, has_touch=width < 980)
    try:
        page.route("**/wake-rows", lambda route: route.fulfill(content_type="text/html", body=f"""
            <!doctype html><html data-theme="dark" dir="{direction}"><head><meta charset="UTF-8">
            <meta name="viewport" content="width=device-width,initial-scale=1">
            <link rel="stylesheet" href="/static/ui.css"><link rel="stylesheet" href="/static/style.css">
            <link rel="stylesheet" href="/static/room_work.css"><link rel="stylesheet" href="/static/consciousness.css">
            <style>body{{display:block;margin:0}}#bar{{position:relative}}</style>
            </head><body><header id="bar" class="chat-page-header app-page-bar">
            <div class="app-page-title-block">Main</div></header></body></html>"""))
        page.goto(ui["url"] + "/wake-rows")
        page.evaluate("""async (width) => {
            document.documentElement.dataset.layout = width < 980 ? 'stack' : 'docked';
            const { normalizeConsciousness } = await import('/static/modules/consciousness_api.js');
            const { createConsciousnessStatus } = await import('/static/modules/consciousness_status.js');
            const raw = { enabled: true, status: 'sleeping', detail: 'Sleeping until 14:20.',
                recent_wakes: [...Array.from({ length: 3 }, (_, n) => ({ task_id: `own-${n}`, cause: 'own', phase: 'done',
                    summary: `Read the weekly report, kept the notes that matter and wrote down what to check next ${n}.`,
                    started_at: `2027-01-15T1${n}:00:00Z`, ...(n ? {} : { chat_id: 1 }) })),  // its card is in Main
                    { task_id: 'place-0', cause: 'focus', phase: 'done', place_id: 'team', place_label: 'Team chat',
                      summary: 'Answered the question in the team chat and noted what stays open for tomorrow.',
                      started_at: '2027-01-15T13:00:00Z' }] };
            window.cx = createConsciousnessStatus({ bar: document.querySelector('#bar'), read: async () => normalizeConsciousness(raw) });
            cx.update({ bg_consciousness_enabled: true, bg_consciousness_state: raw });
        }""", width)
        chip = page.locator(".cx-chip")
        chip.tap() if width < 980 else chip.click()
        page.wait_for_function("() => document.querySelectorAll('.cx-shade [data-wakes=own] .cx-wake').length === 3"
                               " && document.querySelectorAll('.cx-shade [data-wakes=places] .cx-wake').length === 1")
        # A long result, as a translation may make it.
        page.evaluate("() => { document.querySelector('.cx-shade .cx-wake-outcome').textContent = "
                      "'Erledigt, ohne Nachricht an jemanden und ohne weitere Schritte'; }")

        def laid_out(narrow):
            page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
            facts = page.evaluate(_WAKE_ROWS)
            rtl = facts["dir"] == "rtl"
            assert facts["dir"] == direction, facts
            # Its own wakes: one a door to its card in Main, two plain rows; the places': a door to its place.
            assert {group["key"]: sorted(row["door"] for row in group["rows"]) for group in facts["lists"]} == {
                "own": [False, False, True], "places": [True]}, facts
            for listed, row in [(group["list"], row) for group in facts["lists"] for row in group["rows"]]:
                time, text, outcome, box = row["time"], row["text"], row["outcome"], row["row"]
                assert row["overflow"] <= 0 and outcome["r"] <= box["r"] + 0.5 and outcome["x"] >= box["x"] - 0.5, (row, facts)
                if narrow:
                    assert abs(time["y"] - outcome["y"]) <= 4 and text["y"] >= max(time["b"], outcome["b"]) - 1, ("over the words", row)
                    assert text["w"] >= listed["w"] - 2, ("the words take the whole width", row, listed)
                    start, end = (time["r"], outcome["x"]) if not rtl else (outcome["r"], time["x"])
                    assert start <= end + 0.5, ("the time at the start, the result at the end", row)
                    assert (time["x"] <= box["x"] + 0.5) if not rtl else (time["r"] >= box["r"] - 0.5), ("the time leads", row)
                    # A short result too ends where the row ends, never beside the time with the line's room behind it.
                    trail = abs(outcome["r"] - box["r"]) if not rtl else abs(outcome["x"] - box["x"])
                    assert trail <= 0.5, ("the result at the row's far end", row)
                    assert row["gap"] == facts["step"], ("the first line and the words one spacing step apart", row, facts["step"])
                else:
                    assert abs(time["y"] - text["y"]) <= 4 and abs(text["y"] - outcome["y"]) <= 4, ("one line a wake", row)
                    assert text["w"] < listed["w"] - 40, ("the words between the time and the result", row)

        laid_out(narrow=width < 980)
        if width >= 980:
            # The same window, the lists narrowed and widened again: the rows follow the list.
            for size, narrow in (("320px", True), ("", False)):
                page.evaluate("(size) => document.querySelectorAll('.cx-shade .cx-wakes')"
                              ".forEach((list) => { list.style.inlineSize = size; })", size)
                laid_out(narrow)
    finally:
        page.close()
