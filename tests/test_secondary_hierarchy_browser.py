"""The hierarchy of the secondary pages, measured on the real SPA the way the owner sees it (finding #9).

Chromium and WebKit, light and dark, a phone and a window, over fixture answers on the shapes the modules read:

* Costs names the known spend of the limit first, in the Dashboard's headline figure, with one line of what is left
  and what is still open under it; the accounting facts are the record's, behind that card's Details; then the
  budget form, then the tables. An unavailable ledger says so and invents no zero.
* Activity rows name their work whole (no ellipsis), in the primary ink above their quieter facts, say how long a task
  has run in words, and never put a control over the words.
* Storage's saved groups keep a group's name its room on a narrow card: the long size that carries a qualifier goes
  under the name.
* The Widgets card head keeps the menu and the move handle visible at rest, quiet, the same box and side by side on
  every card, and a framed card's lifecycle controls never push the pair below them.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urlparse

import pytest

from tests.test_subscription_setup_browser import subscription_ui as subscription_ui

pytestmark = [pytest.mark.ui_browser]


@pytest.fixture(params=["chromium", "webkit"])
def ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    ui = request.getfixturevalue("subscription_ui")
    ui["engine"] = request.param
    return ui


def _json(body, status=200, *, path=None):
    """A route handler answering one path (any path when None) with ``body``; other requests fall through."""
    def handler(route):
        if path is not None and urlparse(route.request.url).path != path:
            route.fallback()
            return
        route.fulfill(status=status, content_type="application/json", body=json.dumps(body))
    return handler


def _open(ui, *, width, theme, place, tab=None, routes=()):
    page = ui["new_page"](viewport={"width": width, "height": 844}, color_scheme=theme)
    for pattern, handler in routes:
        page.route(pattern, handler)
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)})")
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    if width < 720:
        page.locator(".page.active [data-mobile-nav-toggle]:visible").click()
    page.click(f'[data-nav-page="{place}"]')
    if tab:
        page.click(f'[data-dashboard-tab="{tab}"]')
    return page


def _shot(page, ui, name, width, theme):
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")
    if root:
        Path(root).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(root) / f"{name}-{width}-{theme}-{ui['engine']}.png"))


# ---------------------------------------------------------------------------------------------------------- Costs
def _bucket(cost, calls, **extra):
    return {"cost": cost, "calls": calls, **extra}


def _ledger(**accounting):
    base = {"available": True, "settled_usd": 63.42, "confirmed_usd": 61.1, "estimated_usd": 2.32, "reserved_usd": 0.0,
            "unresolved_upper_bound_usd": 0.0, "unknown_unmetered": 0, "limit_usd": 200, "cost_final": True}
    return {"total_calls": 214, "total_cost": 63.42, "accounting": {**base, **accounting},
            "by_model": {"anthropic::claude-opus-5-5": _bucket(38.2, 71), "openai::gpt-5.6-sol": _bucket(15.9, 48)},
            "by_api_key": {"sk-or-…a91f": _bucket(41.6, 97)}, "by_model_category": {"task": _bucket(51.0, 150)},
            "by_task_category": {"task": _bucket(49.1, 139)}}


COST_CASES = [
    # width, theme, ledger, status, figure, meta line, the coverage line, {facts in Details}. Money beside
    # a limit is written at the limit's own precision: a whole-dollar limit reads the spend rounded up and what is
    # left rounded down (docs/DESIGN.md "A limit's card", PR #3369); Details keep cents.
    (390, "light", _ledger(confirmed_usd=58.1, estimated_usd=5.32, reserved_usd=4.3, unresolved_upper_bound_usd=1.25,
                           unknown_unmetered=3, cost_final=False, non_final_rows=2),
     200, "$64 of $200", "$136 left", "For 3 usage records without a complete price, only known amounts count. "
     "Not counted: up to $2 in tracked unresolved charges",
     {"Final": "No (2 open)", "Unresolved upper bound": "$1.25", "Usage records without a complete price": "3", "Reserved": "$4.30"}),
    (1100, "dark", _ledger(), 200, "$64 of $200", "$136 left", "",
     {"Final": "Yes", "Unresolved upper bound": "$0.00", "Usage records without a complete price": "0", "Reserved": "$0.00"}),
    (390, "dark", {"error": "Spend records could not be read"}, 500, "Unavailable", "", "", {}),
]


@pytest.mark.parametrize("width,theme,ledger,status,figure,meta,open_line,facts", COST_CASES,
                         ids=["open-phone-light", "closed-window-dark", "unavailable-phone-dark"])
def test_costs_names_the_known_spend_with_what_is_still_open_before_anything_else(
        ui, width, theme, ledger, status, figure, meta, open_line, facts):
    page = _open(ui, width=width, theme=theme, place="dashboard", tab="costs",
                 routes=[("**/api/cost-breakdown", _json(ledger, status))])
    page.wait_for_function("document.querySelector('#cost-known-limit').textContent !== 'Reading…'")  # both sums wait in one word
    seen = page.evaluate("""() => {
        const el = (sel) => document.querySelector(sel);
        const top = (sel) => el(sel).getBoundingClientRect().top;
        const size = (sel) => parseFloat(getComputedStyle(el(sel)).fontSize);
        const card = el('#cost-known-limit').closest('.ui-card');
        const details = el('#cost-details');
        const body = el('#page-costs');
        const facts = {};
        for (const dt of details.querySelectorAll('dt')) facts[dt.textContent] = dt.nextElementSibling.textContent;
        return {
            figure: ['#cost-spent', '#cost-of'].map((sel) => el(sel).textContent.trim()).filter(Boolean).join(' '),
            meta: el('#cost-left').textContent.trim(), facts,
            open: el('#cost-open').hidden ? '' : el('#cost-open').textContent.trim(),
            body: body.classList.contains('dashboard-body') && body.parentElement.classList.contains('dashboard-panel'),
            detailsInCard: card.contains(details) && !details.open,
            lead: top('#cost-known-limit'), metaTop: top('#cost-left'),
            budget: top('#setting-TOTAL_BUDGET'), tables: top('#cost-by-model'),
            sizes: [size('#cost-known-limit'), size('#cost-left')],
            leadBottom: el('#cost-left').getBoundingClientRect().bottom,
            viewport: innerHeight,
            visibleText: card.innerText,
            sideways: body.scrollWidth > body.clientWidth + 1,
        };
    }""")
    assert seen["figure"] == figure and seen["meta"] == meta and seen["open"] == open_line, seen
    assert {key: seen["facts"].get(key) for key in facts} == facts, seen["facts"]
    # One tab body is the panel's root and scroller; the open facts are the hero card's own Details, closed.
    assert seen["body"] and (seen["detailsInCard"] or status != 200), seen
    assert seen["lead"] < seen["budget"] < seen["tables"], seen
    if meta:  # an empty meta line takes no room (an unavailable ledger has nothing to say under its word)
        assert seen["lead"] < seen["metaTop"] < seen["budget"], seen
    # The known spend is the one headline figure; its line steps down to the meta size.
    assert seen["sizes"][0] > seen["sizes"][1], seen["sizes"]
    # On the first screen of a phone: the number and what is open about it, without a scroll.
    assert seen["leadBottom"] < seen["viewport"], seen
    if status != 200:
        assert "$" not in seen["visibleText"], "an unavailable ledger invents no zero"
    assert not seen["sideways"], "the page never scrolls sideways"
    _shot(page, ui, "costs", width, theme)


@pytest.mark.parametrize("width,theme,unpriced,attempts,word", [
    pytest.param(390, "dark", 14, 10, "14 usage records", id="mixed-usage-phone"),
    pytest.param(1100, "light", 1, 0, "1 usage record", id="session-only-window"),
])
def test_costs_shows_unpriced_usage_beside_zero_known_spend(ui, width, theme, unpriced, attempts, word):
    ledger = _ledger(settled_usd=0, confirmed_usd=0, estimated_usd=0, cost_final=False,
                     unknown_unmetered=unpriced, non_final_rows=unpriced, accounting_open_rows=int(attempts > 0))
    ledger.update(total_calls=attempts, total_cost=0, by_model={}, by_api_key={}, by_model_category={}, by_task_category={})
    page = _open(ui, width=width, theme=theme, place="dashboard", tab="costs",
                 routes=[("**/api/cost-breakdown", _json(ledger))])
    details = page.locator("#cost-details")
    details.wait_for(state="visible")
    assert details.get_attribute("open") is None
    assert [page.locator(f"#cost-{part}").inner_text() for part in ("spent", "of", "left")] == [
        "$0", "of $200", "$200 left",
    ]
    note = page.locator("#cost-open")
    assert note.is_visible()
    assert note.inner_text() == f"For {word} without a complete price, only known amounts count."
    box = note.bounding_box()
    assert box and 0 <= box["x"] < box["x"] + box["width"] <= width
    assert 0 <= box["y"] < box["y"] + box["height"] <= 844
    _shot(page, ui, "costs-unpriced", width, theme)
    details.locator("summary").click()
    facts = details.locator("#cost-facts")
    for label, value in (("Usage records without a complete price", str(unpriced)),
                         ("Physical attempts", str(attempts)), ("Unresolved upper bound", "$0.00")):
        assert facts.locator("dt", has_text=label).locator("xpath=following-sibling::dd[1]").inner_text() == value
    explanation = details.locator(".costs-copy")
    assert "only tracked reservations" in explanation.inner_text()
    assert "excludes unpriced usage without a reservation" in explanation.inner_text()
    explanation.scroll_into_view_if_needed()
    _shot(page, ui, "costs-unpriced-details", width, theme)


# ------------------------------------------------------------------------------------------------------- Activity
LONG_TITLES = ["Install Ouroboros on the second Mac through Homebrew and explain what the working folders mean",
               "Telegram completion notifications after 7.7: find why only root tasks send a final message"]


def _queue(titles, runtime=1700):
    row = lambda i, title, **extra: {"id": f"t-{i}", "type": "task", **extra, "task": {"id": f"t-{i}", "title": title}}
    return {"queue": {"running": [row(i, title, runtime_sec=runtime) for i, title in enumerate(titles)], "pending": []}}


STATE = {"supervisor_ready": True, "active_chat_activities": [], "projects": [], "bg_consciousness_enabled": True,
         "bg_consciousness_state": {"enabled": True, "status": "sleeping", "detail": "Sleeping until 18:40.", "level": "act",
                                    "next_wake_at": "2026-10-27T15:40:00Z", "last_wake_at": "2026-10-27T14:40:00Z",
                                    "last_wake_outcome": "done", "spent_24h_usd": 1.84, "daily_usd": 5.0,
                                    "tasks_running": 0, "max_tasks": 2, "unknown_unmetered": 0}}


@pytest.mark.parametrize("width,theme", [(390, "light"), (1100, "dark"), (1500, "dark")],
                         ids=["phone-light", "window-dark", "wide-window-dark"])
def test_activity_rows_keep_each_name_whole_and_say_how_long_in_words(ui, width, theme):
    page = _open(ui, width=width, theme=theme, place="dashboard", tab="activity", routes=[
        ("**/api/tasks*", _json(_queue(LONG_TITLES), path="/api/tasks")),
        ("**/api/state", _json(STATE, path="/api/state")),
        ("**/api/schedules", _json({"tasks": []}, path="/api/schedules"))])
    page.wait_for_selector('[data-activity-section="queue"] .activity-row')
    page.wait_for_selector('[data-activity-section="background"] .activity-row')
    rows = page.evaluate("""() => [...document.querySelectorAll('.activity-row')].map((row) => {
        const name = row.querySelector('.activity-name'), sub = row.querySelector('.activity-sub');
        const control = row.querySelector('[data-act]').getBoundingClientRect();
        const box = row.getBoundingClientRect();
        const range = document.createRange();
        range.setStartBefore(name); range.setEndAfter(sub);
        const lines = [...range.getClientRects()].filter((r) => r.width > 0);
        const style = (el) => getComputedStyle(el);
        return {
            name: name.textContent, sub: sub.textContent,
            clipped: [name, sub].some((el) => el.scrollWidth > el.clientWidth + 1 || style(el).textOverflow === 'ellipsis'),
            wraps: [name, sub].every((el) => style(el).whiteSpace === 'normal'),
            nameSize: parseFloat(style(name).fontSize), subSize: parseFloat(style(sub).fontSize),
            nameInk: style(name).color, subInk: style(sub).color,
            controlInside: control.left >= box.left - 0.5 && control.right <= box.right + 0.5 && control.width > 0,
            overControl: lines.some((r) => r.right > control.left && r.left < control.right
                && r.bottom > control.top && r.top < control.bottom),
        };
    })""")
    queue = [row for row in rows if row["name"] in LONG_TITLES]
    assert [row["name"] for row in queue] == LONG_TITLES, "every name is there whole"
    for row in rows:
        assert not row["clipped"], row
        assert row["wraps"], row
        assert row["controlInside"] and not row["overControl"], row
        assert row["nameSize"] > row["subSize"] and row["nameInk"] != row["subInk"], row
    # 1700 s is said as 28 minutes, never as a raw number of seconds.
    assert all(row["sub"].endswith(" · 28 min") for row in queue), [row["sub"] for row in queue]
    assert not any("1700s" in row["sub"] for row in rows)
    # The Consciousness row keeps its last fact (it was cut by an ellipsis).
    background = next(row for row in rows if row["name"] == "Consciousness")
    assert "tasks 0/2" in background["sub"], background
    assert not page.evaluate("""() => { const e = document.querySelector('#dashboard-panel-activity .dashboard-body');
        return e.scrollWidth > e.clientWidth + 1; }""")
    _shot(page, ui, "activity", width, theme)


# -------------------------------------------------------------------------------------------------------- Storage
GB = 1024 ** 3


def _storage():
    volume = {"free_bytes": 90 * GB, "total_bytes": 531 * GB, "observed_at": "2026-10-27T15:12:00Z"}
    place = lambda pid, group, gb: {"id": pid, "group": group, "roots": [pid], "present": True, "same_volume": True,
                                    "bytes": int(gb * GB), "logical_bytes": int(gb * GB), "files": 100, "unreadable": 0,
                                    "parts": [], "rest": {"count": 0, "bytes": 0}}
    places = [place("model_calls", "records", 3.3), place("work_folders", "temporary", 2.2)]
    count = {"started_at": "2026-10-27T13:20:00Z", "finished_at": "2026-10-27T13:22:00Z", "duration_seconds": 96,
             "io_priority": "low", "basis": "allocated", "bytes": sum(p["bytes"] for p in places),
             "logical_bytes": sum(p["bytes"] for p in places), "files": 200, "unreadable": 0, "volume": volume,
             "places": places, "growth_bytes": 0, "growth_since": "2026-10-24T15:20:00Z"}
    group = lambda gid, size, **extra: {"id": gid, "count": 9, "inside_wait": 0, "in_use": 0, "unreadable": 0, "bytes": size,
                                        "bytes_complete": True, "items": [], **extra}
    return {"count": count, "counting": None, "error": None, "volume": volume, "retention_days": 7, "free": {
        "state": "ready", "plan": "plan-7", "started_at": "2026-10-27T15:10:00Z", "finished_at": "2026-10-27T15:11:00Z",
        "done": 3, "total": 3, "run": None, "error": None, "groups": [
            group("review_checkouts", 2 * GB), group("lost_copies", int(1.3 * GB)),
            group("review_evidence", int(3.7 * GB), bytes_complete=False, unreadable=2)],
        "pool": {"count": 0, "bytes": 0, "bytes_complete": True, "kinds": {}, "excluded": []}}}


@pytest.mark.parametrize("width,theme", [(390, "light"), (1100, "dark"), (1500, "dark")],
                         ids=["phone-light", "window-dark", "wide-window-dark"])
def test_temporary_space_keeps_a_groups_name_its_room_on_a_narrow_card(ui, width, theme):
    page = _open(ui, width=width, theme=theme, place="dashboard", tab="storage",
                 routes=[("**/api/storage", _json(_storage(), path="/api/storage"))])
    # The saved groups are one Cleanup decision row (DESIGN "Storage"); their checklist opens only on purpose.
    page.locator("[data-free-saved]").click()
    page.wait_for_selector("[data-free-group]")
    # The size drops under the name by the Dashboard's own container width (style.css `@container dashboard`), not the
    # window's: the sidebar takes part of it (498 px of a 1100 px window).
    content = page.evaluate("""() => {
        let node = document.querySelector('.storage-free-group');
        while (node && getComputedStyle(node).containerName !== 'dashboard') node = node.parentElement;
        const style = getComputedStyle(node);
        return node.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    }""")
    assert content > 0, content
    assert (content <= 520) == (width < 1200), (width, content)  # the three cases cover both sides of the container rule
    groups = page.evaluate("""() => [...document.querySelectorAll('.storage-free-group')].map((group) => {
        const label = group.querySelector('.storage-free-label'), size = group.querySelector('.storage-free-size');
        const l = label.getBoundingClientRect(), s = size.getBoundingClientRect();
        const range = document.createRange();
        range.selectNodeContents(label);
        return {name: label.textContent, qualified: /could not be read/.test(size.textContent), width: l.width,
                lines: new Set([...range.getClientRects()].map((r) => Math.round(r.top))).size,
                sizeBelowName: s.top >= l.bottom - 1, sameLine: Math.abs(s.top - l.top) < 12};
    })""")
    evidence = next(group for group in groups if group["qualified"])
    assert evidence["name"] == "Reviewers’ saved files of finished tasks"
    assert evidence["lines"] <= 2, evidence
    if content <= 520:
        # The name keeps the card's width; the size that carries its qualifier stands under it.
        assert evidence["width"] > 200 and evidence["sizeBelowName"], evidence
        # A plain size stays on the name's line, where sizes are scanned.
        assert all(group["sameLine"] for group in groups if not group["qualified"]), groups
    else:
        assert evidence["sameLine"], evidence
    _shot(page, ui, "storage-tray", width, theme)


# -------------------------------------------------------------------------------------------------------- Widgets
def _declarative(skill, title, text):
    return {"skill": skill, "tab_id": "main", "key": f"{skill}:main", "title": title, "span": 1,
            "render": {"kind": "declarative", "schema_version": 1, "components": [{"type": "markdown", "text": text}]}}


def _framed(skill, title):
    return {"skill": skill, "tab_id": "main", "key": f"{skill}:main", "title": title, "span": 1,
            "render": {"kind": "module", "entry": "main.js", "entry_type": "classic", "start": "manual", "height": 160}}


WIDGET_TABS = [
    _declarative("weather", "Weather", "**7 °C** now, light rain after 18:00."),
    _declarative("release_health", "Release health: production pipeline, error budget and rollback readiness",
                 "All checks are passing."),
    _declarative("infra_spend", "Quarterly infrastructure spending and reliability overview for the platform",
                 "Within budget."),
    _framed("parked", "Nightly export"),
]


@pytest.mark.parametrize("width,theme", [(390, "light"), (1100, "dark"), (1500, "dark")],
                         ids=["phone-light", "window-dark", "wide-window-dark"])
def test_widget_heads_keep_the_menu_and_the_move_handle_as_one_visible_quiet_pair(ui, width, theme):
    page = _open(ui, width=width, theme=theme, place="widgets",
                 routes=[("**/api/widgets", _json({"ui_tabs": WIDGET_TABS}, path="/api/widgets"))])
    page.wait_for_selector(".widgets-card [data-widget-power]")
    # A fault line under a narrow framed card: the lifecycle controls may drop, the pair never does.
    page.evaluate("""() => { const s = document.querySelector('[data-widget-status]'); s.hidden = false;
        s.dataset.tone = 'error'; s.textContent = 'Widget script error: Script error.'; }""")
    page.wait_for_timeout(300)
    cards = page.evaluate("""() => [...document.querySelectorAll('.widgets-card')].map((card) => {
        const rect = (el) => el.getBoundingClientRect();
        const menu = card.querySelector('[data-widget-menu-trigger]'), drag = card.querySelector('[data-widget-reorder-handle]');
        const power = card.querySelector('[data-widget-power]');
        const [m, d, c] = [rect(menu), rect(drag), rect(card)];
        // The title's own line boxes, never one under the pair (a wrapping title once ran its ink under the ⋮).
        const words = document.createRange();
        words.selectNodeContents(card.querySelector('.widgets-card-title strong'));
        const under = [...words.getClientRects()].filter((line) => [m, d].some((r) =>
            Math.min(line.right, r.right) - Math.max(line.left, r.left) > 0.5
            && Math.min(line.bottom, r.bottom) - Math.max(line.top, r.top) > 0.5)).length;
        const shown = (el, r) => r.width > 0 && r.height > 0 && getComputedStyle(el).opacity === '1'
            && getComputedStyle(el).visibility === 'visible' && getComputedStyle(el).display !== 'none';
        // Quiet: no body and no visible edge (the shared capsule's 1px border is transparent).
        const quiet = (el) => (getComputedStyle(el).borderTopWidth === '0px' || getComputedStyle(el).borderTopColor === 'rgba(0, 0, 0, 0)')
            && getComputedStyle(el).backgroundColor === 'rgba(0, 0, 0, 0)';
        return {title: card.querySelector('.widgets-card-title strong').textContent,
                visible: shown(menu, m) && shown(drag, d), quiet: quiet(menu) && quiet(drag),
                sameBox: Math.abs(m.width - d.width) <= 1 && Math.abs(m.height - d.height) <= 1,
                sideBySide: Math.abs(m.top - d.top) <= 1 && m.right <= d.left + 1 && d.left - m.right <= 12,
                inHead: d.top - c.top < 40 && c.right - d.right >= 8,
                pairFirst: power ? d.top <= rect(power).top + 1 : true, titleUnderPair: under};
    })""")
    assert [card["title"] for card in cards] == [tab["title"] for tab in WIDGET_TABS]
    for card in cards:
        assert card["visible"] and card["quiet"] and card["sameBox"] and card["sideBySide"], card
        assert card["inHead"] and card["pairFirst"] and card["titleUnderPair"] == 0, card
    _shot(page, ui, "widgets", width, theme)
