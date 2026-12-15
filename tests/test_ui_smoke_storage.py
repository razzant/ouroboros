"""A real browser consumer for Dashboard -> Storage over the candidate server.

The isolated server owns the synthetic data folder, so the gauge assertions cover the
HTTP contract, the count child, the SPA's lifecycle wiring and the rendered gauge together.
A separate Stop journey supplies unfinished/settled reads so timing cannot hide either screen.
"""

from __future__ import annotations

import json
from io import BytesIO

import pytest
from PIL import Image, ImageChops

from tests.test_emoji_free_browser import _browser, _open, _server
from tests.ui_chat_viewport_smoke import wait_drawer_closed

direct_server_with_data = _server
pytestmark = [pytest.mark.ui_browser]

AVOIDED = ("At least", "Excluded", "System data", "Junk", "Clean ", "Prune", "%")


def _file_snapshots(paths):
    return {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in paths}


def _assert_bar_fills_its_card(page):
    """The five group shares sum to the headline: the segments fill the bar, none is clipped."""
    bar = page.locator(".storage-bar").bounding_box()
    segments = page.locator(".storage-bar-seg")
    assert bar and segments.count() >= 1, bar
    boxes = [segments.nth(index).bounding_box() for index in range(segments.count())]
    assert all(box and bar["x"] - 0.5 <= box["x"] and box["x"] + box["width"] <= bar["x"] + bar["width"] + 0.5 for box in boxes), boxes
    assert sum(box["width"] for box in boxes) >= bar["width"] * 0.9, boxes


_FOLDER_ROWS = """() => [...document.querySelectorAll('.storage-folder')].filter((li) => li.getClientRects().length).map((li) => {
    const summary = li.querySelector(':scope > details > summary');
    const rtl = getComputedStyle(summary).direction === 'rtl';
    const row = summary.getBoundingClientRect();
    const cells = ['.storage-key', '.storage-place-label', '.storage-place-size', '.storage-place-delta']
        .map((selector) => summary.querySelector(selector).getBoundingClientRect());
    const after = getComputedStyle(summary, '::after');
    return {
        id: li.dataset.storagePlace,
        list: [...li.parentElement.parentElement.children].indexOf(li.parentElement),
        open: li.firstElementChild.open,
        height: row.height,
        keyInset: rtl ? row.right - cells[0].right : cells[0].left - row.left,
        centres: cells.map((cell) => cell.top + cell.height / 2),
        sizeEnd: rtl ? cells[2].left : cells[2].right,
        caretAfter: !['none', 'normal'].includes(after.content) && after.borderRightStyle !== 'none',
        tray: getComputedStyle(li).backgroundColor,
        card: getComputedStyle(li.closest('.ui-card')).backgroundColor,
        edge: ['Style', 'Width', 'Color'].map((part) => getComputedStyle(li)[`borderTop${part}`]),
    };
})"""


def _assert_folders_are_trays_led_by_the_shared_caret(page):
    """A folder is a tray whose one line is the shared disclosure's caret, the key, the name, the size and the change:
    the caret's track leads (no caret drawn after the numbers), the four cells share one line, and every size in a
    list ends on one edge because the change has a fixed track."""
    rows = page.evaluate(_FOLDER_ROWS)
    assert len(rows) >= 2, rows
    for row in rows:
        assert row["keyInset"] >= 12, f"the caret's track leads the row: {row}"
        assert not row["caretAfter"], f"no caret of the page's own after the numbers: {row}"
        assert max(row["centres"]) - min(row["centres"]) <= 1, f"caret, key, name, size and change share one line: {row}"
        assert row["tray"] not in ("rgba(0, 0, 0, 0)", "transparent", row["card"]), f"a folder lies on a tray: {row}"
        assert row["edge"] == ["solid", "1px", "rgba(0, 0, 0, 0)"], f"its edge is transparent, drawn in forced colours: {row}"
    for index in {row["list"] for row in rows}:
        ends = [row["sizeEnd"] for row in rows if row["list"] == index]
        assert max(ends) - min(ends) <= 1, f"sizes end on one edge whatever the change beside them: {rows}"
    return rows


# The whole painted tray is the folder's summary: points 4 px inside its start and end edges.
_TRAY_EDGES = """(place) => {
    const li = document.querySelector(`[data-storage-place="${place}"]`);
    li.scrollIntoView({block: 'center'});
    const box = li.getBoundingClientRect(), rtl = getComputedStyle(li).direction === 'rtl';
    return {start: rtl ? box.right - 4 : box.left + 4, end: rtl ? box.left + 4 : box.right - 4, y: box.top + box.height / 2};
}"""
# The focused summary's ring: how far it stands outside the tray on each side, and what it leaves of the gaps around.
_FOCUS_RING = """(place) => {
    const li = document.querySelector(`[data-storage-place="${place}"]`), summary = li.querySelector(':scope > details > summary');
    const look = getComputedStyle(summary), reach = parseFloat(look.outlineOffset) + parseFloat(look.outlineWidth);
    const box = (node) => node.getBoundingClientRect(), tray = box(li), own = box(summary);
    const ring = {top: own.top - reach, right: own.right + reach, bottom: own.bottom + reach, left: own.left - reach};
    const before = li.previousElementSibling, after = li.nextElementSibling;
    return {drawn: summary.matches(':focus-visible') && look.outlineStyle !== 'none',
            around: [tray.top - ring.top, ring.right - tray.right, ring.bottom - tray.bottom, tray.left - ring.left],
            clear: [before ? ring.top - box(before).bottom : null, after ? box(after).top - ring.bottom : null]};
}"""
# The disclosure's indicator as drawn: whatever its glyph (#3372's), it is there, and the way it points is the rotation
# and scale of its transforms only (rotate, scale, transform): a move, by translate or in the matrix, turns nothing.
_CARET = """(place) => {
    const caret = getComputedStyle(document.querySelector(`[data-storage-place="${place}"] > details > summary`), '::before');
    const part = (value, make) => (value && value !== 'none' ? make(value.split(' ').filter(Boolean)) : '');
    const turn = new DOMMatrix([
        part(caret.rotate, (v) => v.length === 1 ? `rotate(${v[0]})`
            : v.length === 2 ? `rotate${v[0].toUpperCase()}(${v[1]})` : `rotate3d(${v.slice(0, 3)},${v[3]})`),
        part(caret.scale, (v) => `scale3d(${v[0]},${v[1] ?? v[0]},${v[2] ?? 1})`),
        caret.transform === 'none' ? '' : caret.transform,
    ].join(' ').trim() || 'none');
    return {content: caret.content, display: caret.display, visibility: caret.visibility, opacity: parseFloat(caret.opacity),
            size: [parseFloat(caret.width) || 0, parseFloat(caret.height) || 0],
            turn: [turn.a, turn.b, turn.c, turn.d].map((value) => Math.round(value * 1000) / 1000)};
}"""
# The caret's own crop: its track, from half the summary's start padding to the key, over the summary's content height.
_CARET_CLIP = """(place) => {
    const summary = document.querySelector(`[data-storage-place="${place}"] > details > summary`);
    summary.scrollIntoView({block: 'nearest'});
    const look = getComputedStyle(summary), px = (name) => parseFloat(look[name]) || 0, rtl = look.direction === 'rtl';
    const row = summary.getBoundingClientRect(), key = summary.querySelector('.storage-key').getBoundingClientRect();
    const left = rtl ? key.right : row.left + px('borderLeftWidth') + px('paddingLeft') / 2;
    const right = rtl ? row.right - px('borderRightWidth') - px('paddingRight') / 2 : key.left;
    const top = row.top + px('borderTopWidth') + px('paddingTop');
    const bottom = row.bottom - px('borderBottomWidth') - px('paddingBottom');
    return {x: left, y: top, width: right - left, height: bottom - top};
}"""
_CARET_MOTION = "(selector) => getComputedStyle(document.querySelector(selector), '::before').transitionDuration"
# Finite motions only: the status marks loop.
_SETTLE = """async () => { await Promise.all(document.getAnimations()
    .filter((motion) => Number.isFinite(motion.effect?.getComputedTiming().endTime)).map((motion) => motion.finished.catch(() => {}))); }"""
# Folders of deleted projects: its step below the trays, where its name starts against the card's content edge, its lines.
_DELETED_FOLD = """() => {
    const fold = document.querySelector('[data-storage-deleted]');
    if (!fold || !fold.getClientRects().length) return null;
    const box = (node) => node.getBoundingClientRect(), card = fold.closest('.ui-card'), look = getComputedStyle(card);
    const label = fold.querySelector('.storage-deleted-label'), name = box(label), frame = box(card);
    const rtl = getComputedStyle(fold).direction === 'rtl';
    const edge = rtl ? frame.right - parseFloat(look.borderRightWidth) - parseFloat(look.paddingRight)
        : frame.left + parseFloat(look.borderLeftWidth) + parseFloat(look.paddingLeft);
    return {gap: box(fold).top - box(fold.previousElementSibling).bottom, rtl, card: frame.width,
            step: parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--space-3')),
            start: rtl ? edge - name.right : name.left - edge,
            lines: Math.round(name.height / parseFloat(getComputedStyle(label).lineHeight))};
}"""
# A wide card under a finger: two columns, every folder the touch minimum tall, the card's commands the normal height.
_WIDE_TOUCH = """() => {
    const root = getComputedStyle(document.documentElement), px = (name) => parseFloat(root.getPropertyValue(name));
    const lists = [...document.querySelectorAll('.storage-folders > ul')].map((node) => node.getBoundingClientRect());
    const heights = [...document.querySelectorAll('.storage-folder > details > summary')].filter((node) => node.getClientRects().length)
        .map((node) => node.getBoundingClientRect().height);
    const height = (selector) => { const node = document.querySelector(selector); return node && node.getClientRects().length
        ? node.getBoundingClientRect().height : null; };
    return {coarse: matchMedia('(pointer: coarse)').matches, columns: lists.length === 2 && Math.abs(lists[0].left - lists[1].left) > 1,
            reach: px('--touch-target-min'), shortest: Math.min(...heights), normal: px('--control-h'),
            measure: height('[data-storage-action="measure"]'), door: height('[data-storage-door]')};
}"""


def _check_deleted_fold(fold, problems, where):
    """Folders of deleted projects is not a folder and not a tray: it starts at the card's own edge (as Folders and This
    disk: do), a step below the last tray (review D2)."""
    if fold is None:
        problems.append(f"{where}: no Folders of deleted projects under the folders")
        return
    if fold["gap"] < fold["step"] - 0.5:
        problems.append(f"{where}: Folders of deleted projects stands {fold['gap']:.1f}px under the trays, less than a step: {fold}")
    if abs(fold["start"]) > 1:
        problems.append(f"{where}: its name starts {fold['start']:.1f}px off the card's edge: {fold}")


def _caret_paint(page, place):
    """How many pixels the caret paints in its crop: the crop as drawn against the same crop with only the caret hidden
    (review D7). Whatever glyph #3372 draws, a drawn caret makes a difference; an empty or hidden box makes none."""
    clip = page.evaluate(_CARET_CLIP, place)
    shown = page.screenshot(clip=clip, animations="disabled")
    hiding = page.add_style_tag(
        content=f'[data-storage-place="{place}"] > details > summary::before {{ visibility: hidden !important; }}')
    hidden = page.screenshot(clip=clip, animations="disabled")
    hiding.evaluate("node => node.remove()")
    difference = ImageChops.difference(*(Image.open(BytesIO(png)).convert("RGB") for png in (shown, hidden)))
    return sum(1 for pixel in difference.getdata() if any(pixel))


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_storage_dashboard_real_server_consumer(direct_server_with_data, request, engine):
    """GET is passive; an explicit click counts in a child and renders the grouped gauge."""
    from playwright.sync_api import expect

    server = direct_server_with_data
    data_dir = server["data_dir"]
    # Distinct known markers; the server writes runtime files of its own, so a place only has to
    # include its marker, while the response arithmetic must still reconcile exactly.
    markers = {
        "model_calls": (data_dir / "observability" / "storage-consumer-call.json", 127),
        "work_folders": (data_dir / "state" / "headless_tasks" / "storage-consumer-task.bin", 223),
        "task_results": (data_dir / "task_results" / "storage-consumer-result.bin", 347),
        "archives": (data_dir / "archive" / "storage-consumer-archive.bin", 431),
        "memory_skills": (data_dir / "memory" / "storage-consumer-memory.bin", 509),
        "app_state": (data_dir / "state" / "storage-consumer-state.bin", 613),
        "data_other": (data_dir / "storage-consumer-other.bin", 751),
    }
    for path, size in markers.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes([size % 251]) * size)
    posts: list[str] = []
    problems: list[str] = []  # the review's guards (DISP_w2-d1 D1-D6) say every miss at once

    def storage_get(response):
        return response.url.split("?")[0].endswith("/api/storage") and response.request.method == "GET"

    with _browser(server, request, engine) as (page, evidence, errors):
        page.on("request", lambda req: posts.append(req.url.rsplit("/", 1)[-1])
                if "/api/storage/" in req.url and req.method == "POST" else None)
        page.set_viewport_size({"width": 1100, "height": 750})
        _open(page, server["url"])
        page.locator('[data-nav-page="dashboard"]').click()
        page.wait_for_selector("#page-dashboard")
        with page.expect_response(storage_get, timeout=10_000) as first_read:
            page.locator('[data-dashboard-tab="storage"]').click()
        expect(page.get_by_role("region", name="Space used by Ouroboros", exact=True)).to_contain_text("Not measured yet", timeout=10_000)
        expect(page.get_by_role("region", name="Space used by Ouroboros", exact=True)).to_contain_text("Space used by Ouroboros")
        expect(page.get_by_role("region", name="Space used by Ouroboros", exact=True)).to_contain_text("Not measured yet")
        assert posts == [], "opening the tab must not start a count"
        first = first_read.value.json()
        assert first["count"] is None and first["counting"] is None and first["error"] is None
        assert isinstance(first["retention_days"], int)
        assert page.locator(".storage-bar").count() == 0, "no bar before a finished count"

        measure = page.locator('[data-storage-action="measure"]')
        expect(measure).to_have_text("Measure sizes")
        with page.expect_response(lambda response: response.url.endswith("/api/storage/measure"),
                                  timeout=10_000) as posted:
            measure.click()
        started = posted.value.json()
        assert posted.value.status == 202 and started["started"] is True
        # The child counts a folder this small in moments; the finished count or the running one are
        # both legitimate answers to the POST, and the gauge settles on the finished one.
        assert started["counting"] or started["count"], started
        page.wait_for_selector('[data-storage-place="model_calls"]', timeout=60_000)
        expect(measure).to_have_text("Refresh sizes", timeout=60_000)
        expect(measure).to_have_attribute("aria-disabled", "false")
        expect(page.locator('[data-storage-action="stop"]')).to_be_hidden()

        report = page.evaluate("async () => (await fetch('/api/storage', {cache: 'no-store'})).json()")
        count = report["count"]
        places = {row["id"]: row for row in count["places"]}
        for place_id, (_path, size) in markers.items():
            assert places[place_id]["logical_bytes"] >= size, (place_id, places[place_id])
        assert count["bytes"] == sum(row["bytes"] for row in count["places"] if row["bytes"] is not None)
        assert count["io_priority"] and report["counting"] is None and report["error"] is None
        assert (data_dir / "state" / "storage_measurement.json").is_file()
        assert posts == ["measure"]

        # Every group with a present place, a bar of their shares, the places with their words.
        for group in ("records", "work", "temporary", "other"):
            expect(page.locator(f'.storage-legend [data-group="{group}"]')).to_be_visible()
        expect(page.get_by_role("region", name="Space used by Ouroboros", exact=True)).to_contain_text("Space used by Ouroboros")
        expect(page.get_by_role("region", name="Space used by Ouroboros", exact=True)).to_contain_text("Counted ")
        expect(page.locator('[data-storage-place="model_calls"]')).to_contain_text("Model call records")
        # Each group folds under its head; opening one shows its places with their words.
        expect(page.locator('[data-storage-place="data_other"]')).to_be_visible()
        for place in ("model_calls", "data_other"):
            page.locator(f'[data-storage-place="{place}"] > .storage-folder-fold > summary').click()
        expect(page.locator('[data-storage-place="data_other"]')).to_contain_text("Everything else in the data folder")
        expect(page.locator('[data-storage-place="program"]')).to_contain_text("Ouroboros program")
        rows = _assert_folders_are_trays_led_by_the_shared_caret(page)
        assert {row["id"] for row in rows if row["open"]} == {"model_calls", "data_other"}, rows
        # The whole painted tray opens and closes its folder: a press 4 px inside its start edge, then its end edge (D1).
        edges, state = page.evaluate(_TRAY_EDGES, "app_state"), page.locator('[data-storage-place="app_state"] > .storage-folder-fold')
        for x, opened in ((edges["start"], True), (edges["end"], False)):
            page.mouse.click(x, edges["y"])
            if state.evaluate("node => node.open") is not opened:
                problems.append(f"a press 4 px inside app_state's tray at x={x:.0f} left it {'closed' if opened else 'open'}")
        # The keyboard opens and closes a folder from its name, as a pointer does; in both states the caret is drawn and
        # paints its crop, and open it points another way, a move aside (D4, D7); the focus ring keeps an even margin
        # round the tray inside its gaps (D1).
        program = page.locator('[data-storage-place="program"] > .storage-folder-fold')
        program.locator(":scope > summary").focus()
        carets = {"closed": {**page.evaluate(_CARET, "program"), "paint": _caret_paint(page, "program")}}
        page.keyboard.press("Enter")
        expect(program).to_have_attribute("open", "")
        page.evaluate(_SETTLE)
        carets["open"] = {**page.evaluate(_CARET, "program"), "paint": _caret_paint(page, "program")}
        page.keyboard.press("Space")
        expect(program).not_to_have_attribute("open", "")
        page.evaluate(_SETTLE)
        for state_name, caret in carets.items():
            if (caret["content"] in ("none", "normal") or caret["display"] == "none" or caret["visibility"] != "visible"
                    or caret["opacity"] <= 0 or min(caret["size"]) <= 0 or not caret["paint"]):
                problems.append(f"no visible caret on a {state_name} folder: {caret}")
        if carets["open"]["turn"] == carets["closed"]["turn"]:
            problems.append(f"the caret points the same way open and closed: {carets}")
        ring = page.evaluate(_FOCUS_RING, "program")
        gaps = [gap for gap in ring["clear"] if gap is not None]
        if not ring["drawn"] or min(ring["around"]) < 0 or max(ring["around"]) - min(ring["around"]) > 1 or not gaps or min(gaps) < 0:
            problems.append(f"the focus ring does not follow the folder's tray inside its gaps: {ring}")
        # Under reduced motion the shared caret turns at once for every consumer, Storage's folders and Costs' Budget
        # limits; allowed motion keeps its turn (D3).
        page.emulate_media(reduced_motion="reduce")
        turns = {"Storage": page.evaluate(_CARET_MOTION, ".storage-folder > details > summary")}
        page.locator('[data-dashboard-tab="costs"]').click()
        budget = ".costs-budget details.ui-disclosure > summary"
        page.locator(budget).first.wait_for()
        turns["Budget limits"] = page.evaluate(_CARET_MOTION, budget)
        page.emulate_media(reduced_motion="no-preference")
        if page.evaluate(_CARET_MOTION, budget) == "0s":
            problems.append("the caret no longer turns when motion is allowed")
        problems.extend(f"the {where} caret turns under reduced motion ({duration})" for where, duration in turns.items() if duration != "0s")
        page.locator('[data-dashboard-tab="storage"]').click()
        expect(page.locator('[data-storage-place="model_calls"] > .storage-folder-fold')).to_have_attribute("open", "")
        # Folders of deleted projects starts at the card's edge a step under the trays, in either direction (D2).
        _check_deleted_fold(page.evaluate(_DELETED_FOLD), problems, "1100 left to right")
        was = page.evaluate("() => document.documentElement.getAttribute('dir')")
        page.evaluate("() => { document.documentElement.dir = 'rtl'; }")
        _check_deleted_fold(page.evaluate(_DELETED_FOLD), problems, "1100 right to left")
        page.evaluate("(was) => was === null ? document.documentElement.removeAttribute('dir') : document.documentElement.setAttribute('dir', was)", was)
        rendered = page.locator("#page-storage").inner_text()
        assert not any(word in rendered for word in AVOIDED), rendered
        assert page.locator(".storage-bar-seg").count() <= 5
        assert page.locator("#page-storage [title]").count() == 0, "no hover-only meaning"
        _assert_bar_fills_its_card(page)
        page.locator('[data-storage-place="model_calls"] .storage-parts > summary').click()
        expect(page.locator('[data-storage-place="model_calls"] .storage-parts-list')).to_be_visible()

        # A tablet and a wide card under a finger, in a touch context of their own: on the narrow tablet card (820 x 1180)
        # Folders of deleted projects keeps its name on one or two lines (D2); on a wide card (two columns) every folder keeps
        # the touch minimum, which beats the folder's own 32 px only by being the stronger rule, and the card's commands
        # stand at the normal height (D6).
        fingers = page.context.browser.new_context(viewport={"width": 820, "height": 1180}, has_touch=True, color_scheme="dark")
        try:
            touch = fingers.new_page()
            # The owner's tablet keeps a widened sidebar (466 px), which leaves the Storage card about 314 px wide.
            touch.route("**/api/ui/preferences", lambda route: route.continue_() if route.request.method != "GET"
                        else route.fulfill(response=(answer := route.fetch()), json={**answer.json(), "sidebar_width": 466}))
            touch.goto(server["url"], wait_until="domcontentloaded")
            touch.locator('[data-nav-page="dashboard"]').click()
            touch.locator('[data-dashboard-tab="storage"]').click()
            touch.locator("[data-storage-deleted]").wait_for(state="visible", timeout=30_000)
            tablet = touch.evaluate(_DELETED_FOLD)
            touch.set_viewport_size({"width": 1538, "height": 1048})
            touch.locator("[data-storage-door]").wait_for(state="visible", timeout=30_000)
            card = touch.evaluate(_WIDE_TOUCH)
            touch.screenshot(path=str(evidence / "storage-wide-touch.png"))
        finally:
            fingers.close()
        _check_deleted_fold(tablet, problems, "820 touch")
        if tablet and tablet["lines"] > 2:
            problems.append(f"820 touch: Folders of deleted projects stacks into {tablet['lines']} lines: {tablet}")
        if not card["coarse"] or not card["columns"]:
            problems.append(f"the wide touch case is not two columns under a coarse pointer: {card}")
        if card["shortest"] < card["reach"] - 0.5:
            problems.append(f"a folder under a finger is {card['shortest']:.1f}px tall, under the {card['reach']:.0f}px touch minimum: {card}")
        for command in ("measure", "door"):
            if card[command] is None or abs(card[command] - card["normal"]) > 0.5:
                problems.append(f"the card's {command} command is {card[command]}px, not the normal {card['normal']:.0f}px: {card}")

        # Free temporary space: the door previews without side effects over the real server; with no
        # finished work in this install the list is empty and the door stays.
        # The server and its worker write housekeeping even while idle (including memory bootstrap).
        # Compare the test-owned data and saved count here. test_preview_is_pure separately checks the
        # entire isolated tree and spies on every settlement/write seam without concurrent writers.
        protected = [path for path, _size in markers.values()] + [data_dir / "state" / "storage_measurement.json"]
        before = _file_snapshots(protected)
        tray = page.locator("[data-storage-tray]")
        assert page.locator("[data-storage-tray] .btn-danger").count() == 0
        with page.expect_response(lambda response: response.url.endswith("/api/storage/free/preview"), timeout=10_000) as previewed:
            page.locator("[data-storage-door]").click()
        assert previewed.value.status == 202 and previewed.value.json()["started"] is True
        expect(tray).to_contain_text("No files of finished work are waiting.", timeout=30_000)
        expect(page.locator("[data-storage-door]")).to_be_visible()
        after = _file_snapshots(protected)
        assert after == before, "the preview changed no task data or saved count"
        supervisor_rows = [json.loads(line) for line in (data_dir / "logs" / "supervisor.jsonl").read_text().splitlines()]
        assert not any(row.get("type") == "storage_free" for row in supervisor_rows), "preview must not record a free run"
        assert posts == ["measure", "preview"]

        # A transient read failure keeps the last count beside the failure.
        failed = {"remaining": 1}

        def fail_one_read(route):
            if route.request.method == "GET" and failed["remaining"]:
                failed["remaining"] -= 1
                route.fulfill(status=503, content_type="application/json",
                              body=json.dumps({"error": "synthetic storage read refusal"}))
                return
            route.continue_()

        page.route("**/api/storage*", fail_one_read)
        page.locator('[data-dashboard-tab="logs"]').click()
        page.locator('[data-dashboard-tab="storage"]').click()
        expect(page.locator(".storage-status")).to_contain_text("could not be read", timeout=10_000)
        expect(page.get_by_role("region", name="Space used by Ouroboros", exact=True)).to_contain_text("Counted ")
        expect(page.locator('[data-storage-place="model_calls"]')).to_be_visible()
        page.unroute("**/api/storage*", fail_one_read)
        for theme in ("dark", "light"):
            page.emulate_media(color_scheme=theme)
            page.wait_for_function("theme => document.documentElement.dataset.theme === theme", arg=theme)
            page.screenshot(path=str(evidence / f"storage-desktop-{theme}.png"))

        # Every guard of the review has measured by now: say all it found before the phone's own checks.
        assert not problems, "\n".join(problems)

        page.set_viewport_size({"width": 390, "height": 844})
        if page.locator("body").evaluate("node => node.classList.contains('nav-drawer-open')"):
            if page.locator("#nav-drawer-backdrop").is_visible():
                page.locator("#nav-drawer-backdrop").click()  # the room's quarter, all the scrim covers
            page.wait_for_timeout(300)
        wait_drawer_closed(page)
        for theme in ("dark", "light"):
            page.emulate_media(color_scheme=theme)
            page.wait_for_function("theme => document.documentElement.dataset.theme === theme", arg=theme)
            page.screenshot(path=str(evidence / f"storage-narrow-{theme}.png"))
        body = page.locator("#page-storage")  # the tab body is its own scroller
        overflow = body.evaluate("node => node.scrollWidth - node.clientWidth")
        assert overflow <= 2, f"storage dashboard overflows the narrow viewport by {overflow}px"
        _assert_bar_fills_its_card(page)
        # One column: the folders' second half follows the first as one list's rows follow each other, and a narrow
        # card keeps a finger's height on every folder.
        stacked = page.evaluate("""() => { const [first, second] = [...document.querySelectorAll('.storage-folders > ul')];
            const box = (node) => node.getBoundingClientRect(), rows = [...first.children].map(box);
            return { within: rows[1].top - rows[0].bottom, between: box(second).top - box(first).bottom,
                     column: Math.abs(box(first).left - box(second).left),
                     heights: [...document.querySelectorAll('.storage-folder > details > summary')].map((node) => box(node).height) }; }""")
        assert stacked["column"] < 1 and stacked["between"] > 0 and abs(stacked["between"] - stacked["within"]) <= 1, stacked
        assert min(stacked["heights"]) >= 44, stacked

        # The narrowest phone with working copies whose default folder could not be chosen: the server's
        # reason names unbroken absolute paths. Negative control on the staged CSS (review R3): at 360 px
        # the line overflowed its row and widened the Storage panel in both engines.
        lab = "/Users/ouroboros_owner/Library/Application_Support/Ouroboros_lab_installation_2026"
        reason = ("the default subagent_worktrees folder is undecided: this data root's work-root basis is unknown "
                  "(state/state.initialized.json is unreadable) and the candidates differ: "
                  "/Users/ouroboros_owner/Ouroboros/subagent_worktrees (earlier releases) and "
                  f"{lab}/subagent_worktrees (OUROBOROS_APP_ROOT). Set OUROBOROS_SUBAGENT_WORKTREE_ROOT to the "
                  "folder to use; nothing was created or moved.")
        copies = places["working_copies"]
        # Changes of different widths beside the sizes ("", "+7.3 GB", "+15 GB"): every size still ends on one edge.
        grown = [{**row, "growth_bytes": (index % 3) * 7_340_032_000} if row["bytes"] is not None else row
                 for index, row in enumerate(count["places"])]
        undecided = {**report, "count": {
            **count, "bytes": count["bytes"] - (copies["bytes"] or 0), "unreadable": count["unreadable"] + 1,
            "places": [{**row, "present": True, "bytes": None, "unreadable": row["unreadable"] + 1, "undecided": reason}
                       if row["id"] == "working_copies" else row for row in grown]}}
        page.route("**/api/storage*", lambda route: route.fulfill(
            status=200, content_type="application/json", body=json.dumps(undecided))
            if route.request.method == "GET" else route.continue_())
        page.set_viewport_size({"width": 360, "height": 780})
        page.locator('#page-dashboard [data-shell-back]').click()
        page.locator('[data-dashboard-tab="logs"]').click()
        page.locator('#page-dashboard [data-shell-back]').click()
        page.locator('[data-dashboard-tab="storage"]').click()
        page.locator('[data-storage-place="working_copies"] > .storage-folder-fold > summary').click()
        why = page.locator('[data-storage-place="working_copies"] .storage-place-why')
        expect(why).to_contain_text(f"Not counted: {reason[:40]}", timeout=10_000)
        why.scroll_into_view_if_needed()
        page.screenshot(path=str(evidence / "storage-undecided-360.png"))
        widths = why.evaluate("node => [node.scrollWidth, node.clientWidth]")
        assert widths[0] <= widths[1] + 1, f"the undecided reason overflows its row: {widths}"
        overflow = body.evaluate("node => node.scrollWidth - node.clientWidth")
        assert overflow <= 2, f"the undecided reason widens the storage dashboard by {overflow}px"
        _assert_folders_are_trays_led_by_the_shared_caret(page)
        assert not errors, errors


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_storage_stop_stays_visible_until_that_listing_settles(direct_server_with_data, request, engine):
    from playwright.sync_api import expect

    server = direct_server_with_data
    operation = "synthetic-active-list"
    phase, posts = {"state": "idle"}, []
    with _browser(server, request, engine) as (page, evidence, errors):
        _open(page, server["url"])
        base = page.request.get(server["url"] + "/api/storage").json()

        def storage_read(route):
            method, url = route.request.method, route.request.url.split("?")[0]
            if method == "POST":
                posts.append((url.rsplit("/", 1)[-1], route.request.post_data_json))
                if url.endswith("/preview"):
                    phase.update(state="listing", operation=operation, stage="working_copies", done=520, total=1200)
                elif url.endswith("/cancel"):
                    phase["stop"] = {"operation": operation, "phase": "listing", "state": "requested"}
                else:
                    pytest.fail(f"Unexpected Storage effect: {url}")
            route.fulfill(status=202 if method == "POST" else 200, content_type="application/json",
                          body=json.dumps({**base, "free": {**base["free"], **phase}}))

        page.route("**/api/storage**", storage_read)
        page.locator('[data-nav-page="dashboard"]').click()
        page.locator('[data-dashboard-tab="storage"]').click()
        tray = page.locator("[data-storage-tray]")
        stop = tray.locator("[data-free-stop]")
        page.locator("[data-storage-door]").click()
        expect(tray).to_contain_text("Checking worktrees · 520 of 1,200")
        assert not tray.locator("[data-free-go]").count()

        stop.click()
        expect(tray).to_contain_text("Stopping the check")
        expect(stop).to_have_attribute("aria-disabled", "true")
        assert posts == [("preview", {}), ("cancel", {"operation": operation})]
        assert not tray.locator("[data-free-go]").count()
        page.screenshot(path=str(evidence / "storage-listing-stop-pending.png"))

        phase.update(state="idle", operation=None, stop={"operation": operation, "phase": "listing", "state": "stopped"})
        expect(tray).to_contain_text("Check stopped. Nothing was removed.", timeout=10_000)
        expect(page.locator("[data-storage-door]")).to_be_visible()
        assert not tray.locator("[data-free-go]").count() and not errors, errors


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("phase", ["listing", "running"])
def test_storage_warns_when_a_stopped_cleanup_command_may_still_run(direct_server_with_data, request, engine, phase):
    from playwright.sync_api import expect

    server = direct_server_with_data
    operation, posts = "synthetic-stop", []
    run = {"selected": 3, "done": 1, "removed": 1, "not_started": 2, "kept": [], "groups": ["working_copies"]}
    view = {"state": phase, "operation": operation, "plan": "p" if phase == "running" else None,
            "run": run if phase == "running" else None, "stop": None}
    with _browser(server, request, engine) as (page, evidence, errors):
        _open(page, server["url"])
        base = page.request.get(server["url"] + "/api/storage").json()

        def answer(route):
            method = route.request.method
            if method == "POST":
                assert route.request.url.endswith("/api/storage/free/cancel"), "the fixture never sends removal"
                posts.append(route.request.post_data_json)
                view["stop"] = {"operation": operation, "phase": phase, "state": "requested"}
            route.fulfill(status=202 if method == "POST" else 200, content_type="application/json",
                          body=json.dumps({**base, "free": {**base["free"], **view}}))

        page.route("**/api/storage**", answer)
        page.locator('[data-nav-page="dashboard"]').click()
        page.locator('[data-dashboard-tab="storage"]').click()
        tray = page.locator("[data-storage-tray]")
        stop = tray.locator("[data-free-stop]")
        stop.click()
        expect(stop).to_have_attribute("aria-disabled", "true")
        view.update(state="stopped" if phase == "running" else "idle", operation=None,
                    stop={"operation": operation, "phase": phase, "state": "exit_unconfirmed"})
        if phase == "running":
            run["stopped"] = True
        warning = tray.locator('[data-tone="warn"]')
        expected = ("A cleanup command may still be running after Stop. Check what was removed before trying again."
                    if phase == "running" else "The check may still be running after Stop. Check again before removing anything.")
        expect(warning).to_contain_text(expected, timeout=10_000)
        expect(tray).not_to_contain_text("Nothing was removed")
        expect(stop).to_have_count(0)
        if phase == "running":
            expect(tray).to_contain_text("Removed 1 item before Stop.")
        assert posts == [{"operation": operation}] and not errors, errors
        page.screenshot(path=str(evidence / f"storage-{phase}-stop-unconfirmed.png"))
