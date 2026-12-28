"""A helper read on its task's card (docs/DESIGN.md §5 "The subagent map"), in the real shell and chat module over static
gateway data: its own card takes the place of the task's words and the graph stands still.

A press moves no token, row, name or curve by a pixel on a wide card and leaves the pressed row under the finger on a
narrow one, and the card is never lower for it. `‹`, Escape, the same row and the centre bring the task's own words back
in one step, after several siblings too; a pick made in the list goes back to that list with its words. A lead pressed
moves nothing either: its own team opens from `Team N` on its card, and out of that team `‹` leads to the lead, Escape
and the centre home. What the reader held in the words put away, their selection and the line of the open Details, is
there again on the return; a quote of the task brings its words back first. The last helper's end folds nothing under its
reader. Time, tokens and price stand beside the state, so the facts line leaves them to Details."""
from __future__ import annotations

import json

import pytest

import tests.test_task_map_browser as maps
from tests._work_projection_shared import with_work_fields
from tests.test_task_card_b_browser import _at, _done, _evidence, _say, _settle, _skip_without_smoke, card_room

pytestmark = pytest.mark.ui_browser

ROOT = "p-root"
WIDE, NARROW = ("chromium", 1100, 750, False), ("webkit", 390, 844, True)
ENGINES = [WIDE, ("webkit", 1100, 750, False), NARROW, ("chromium", 390, 844, True)]
CARD = f'#chat-messages > .chat-live-card[data-task-id="{ROOT}"]'
FACE = f"{CARD} .chat-live-card.subagent[data-task-map]"
BACK = f"{FACE} > .chat-live-summary-button > .chat-live-summary > [data-back]"

# What stands on the task's card: every drawn part of the graph and the card in page pixels, whose words the card shows,
# whether any of the task's own parts is drawn, and where the graph stands among the shown card's parts.
STANDS = """root => {
    const card = document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${root}"]`);
    const map = card.querySelector(`.task-map[data-map-for="${root}"]`), n = (v) => Math.round(v * 100) / 100;
    const at = (el) => { const b = el.getBoundingClientRect(); return [n(b.left), n(b.top), n(b.width), n(b.height)]; };
    const drawn = (el) => el.getClientRects().length > 0, graph = {};
    for (const row of [...map.querySelectorAll('.task-map-hub, .task-map-row')].filter(drawn)) {
        const key = row.matches('.task-map-hub') ? 'hub' : row.dataset.member || row.dataset.kind;
        graph[key] = at(row);
        for (const part of ['token', 'name', 'line']) { const el = row.querySelector(`.task-map-${part}`); if (el) graph[`${key} ${part}`] = at(el); }
    }
    for (const p of map.querySelectorAll('.task-map-wires path')) if (drawn(p)) graph[`${p.dataset.for} curve`] = at(p);
    const face = card.querySelector('.chat-live-card.subagent[data-task-map]'), shown = face || card;
    const head = shown.querySelector(':scope > .chat-live-summary-button'), title = head.querySelector('[data-live-title]');
    const own = [...card.children].filter((el) => !el.matches('.chat-subagents') && drawn(el)).map((el) => el.className);
    const row = title.parentElement.matches('.chat-live-summary');
    return {graph, card: at(card), says: title.textContent, nameInRow: row, own: face ? own : [], taskShown: drawn(card.querySelector(':scope > .chat-live-summary-button')),
        face: face?.dataset.taskId || '', reading: card.dataset.readingHelper || '', lit: [...map.querySelectorAll('.task-map-wires [data-lit]')].map((p) => p.dataset.for),
        current: map.querySelector('.task-map-hub').hasAttribute('data-current'), pressed: map.querySelector('.task-map-row[aria-pressed="true"]')?.dataset.member || '',
        left: [...card.querySelectorAll('.chat-live-card.subagent')].filter((el) => el !== face && (el.dataset.taskMap || el.dataset.band
            || el.querySelector(':scope > .chat-live-summary-button .shell-back'))).length,
        overflow: card.scrollWidth - card.clientWidth};
}"""

# From now on: how many of the graph's parts any gesture sets in motion.
FLYING = """root => { const map = document.querySelector(`.task-map[data-map-for="${root}"]`), animate = Element.prototype.animate;
    window.flown = 0;
    Element.prototype.animate = function (...how) { if (map.contains(this)) window.flown += 1; return animate.apply(this, how); }; }"""


def _stands(page):
    maps._at_rest(page, ROOT)
    return page.evaluate(STANDS, ROOT)


def _moved(was, now):
    """How far the graph's parts moved, and the parts that came or went."""
    far = max(abs(a - b) for key in was["graph"].keys() & now["graph"].keys() for a, b in zip(was["graph"][key], now["graph"][key]))
    return far, sorted(was["graph"].keys() ^ now["graph"].keys())


def _row(page, member):
    return maps._row(page, ROOT, member)


def _press(page, at, coarse):
    at.tap() if coarse else at.click()


def _open_room(room, n=6, extra=()):
    """The root and its first `n` readers at work, `extra` frames after them."""
    page = room["page"]
    frames, state = maps._readers(n)
    room["state"].update(state)
    room["emit"]([*frames, *extra])
    page.evaluate("giveState", with_work_fields(room["state"], room["raw"], **room["reads"]))
    drawn = min(n, 4) + 1
    page.wait_for_function("([root, n]) => (" + maps.MAP + ")(root)?.drawn.length === n", arg=[ROOT, drawn])
    page.evaluate("() => { const f = document.querySelector('#chat-messages'); f.scrollTop = f.scrollHeight; }")
    maps._at_rest(page, ROOT)
    return page


@pytest.mark.parametrize("engine,width,height,coarse", ENGINES)
def test_a_helper_pressed_moves_nothing_and_every_way_home_brings_the_task_back(engine, width, height, coarse):
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=coarse) as room:
        page = _open_room(room)
        homes = {"back": lambda: _press(page, page.locator(BACK), coarse), "escape": lambda: page.keyboard.press("Escape"),
                 "row": lambda: _press(page, _row(page, "p-b"), coarse),
                 "centre": lambda: _press(page, page.locator(f"{CARD} .task-map-hub"), coarse)}
        for way, home in homes.items():
            rest = _stands(page)
            assert rest["current"] and not rest["pressed"] and rest["taskShown"] and rest["says"] == "Shores of Lake Orla", (way, rest)
            page.evaluate(FLYING, ROOT)
            _press(page, _row(page, "p-b"), coarse)
            read = _stands(page)
            assert page.evaluate("() => window.flown") == 0, way   # no token travels, and none starts elsewhere
            far, changed = _moved(rest, read)
            assert far <= (1 if coarse else 0.01) and not changed, (way, far, changed)
            assert read["card"][3] >= rest["card"][3] - 0.1 and read["overflow"] <= 0, (way, rest["card"], read["card"])
            assert read["face"] == read["pressed"] == "p-b" and read["reading"] and not read["taskShown"] and not read["own"], (way, read)
            assert not read["current"] and read["lit"] == ["p-b"] and not read["nameInRow"] and read["left"] == 0, (way, read)
            if way == "back":
                if shot := _evidence(f"task-map/{engine}-{width}-helper-face.png"):
                    page.locator(CARD).screenshot(path=shot)
                # Another helper takes the place of the first, and is no step on the way back.
                for sibling in ("p-c", "p-a"):
                    _press(page, _row(page, sibling), coarse)
                    other = _stands(page)
                    assert other["face"] == sibling and other["left"] == 0, other
                    assert _moved(read, other)[0] <= (1 if coarse else 0.01), _moved(read, other)
            home()
            back = _stands(page)
            assert back["current"] and not back["reading"] and not back["face"] and back["taskShown"] and back["left"] == 0, (way, back)
            assert back["card"][3] == pytest.approx(rest["card"][3], abs=0.1), (way, rest["card"], back["card"])
            assert back["nameInRow"] is False and page.locator(f"{CARD} .chat-live-card.subagent[data-task-id='p-b'] .chat-live-summary > .chat-live-title").count() == 1
            assert _moved(rest, back)[0] <= (1 if coarse else 0.01), (way, _moved(rest, back))
            assert page.evaluate(maps.KEYS_AT) == {"back": "row p-a", "centre": f"centre {ROOT}"}.get(way, "row p-b"), way
            # The row keeps the focus for the next key, yet no curve stays red for it: neither the pointer nor a key is on it.
            assert back["lit"] == [] or way in ("escape", "row"), (way, back["lit"])


def test_heights_that_no_written_style_says_exactly_settle_in_one_paint():
    """The room kept over a narrow card's graph is a fraction of a pixel no style reads back as written (a text size of the
    reader's own): the press lands at once and the graph stands still, up and home again."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 390, 844, coarse=True) as room:
        page = _open_room(room, n=4)
        page.add_style_tag(content=".chat-live-activity { font-size: 13.37px !important; } .chat-live-foot { line-height: 1.2345 !important; }")
        rest = _stands(page)
        for member in ("p-a", "p-c"):
            _press(page, _row(page, member), True)
            read = _stands(page)
            assert read["face"] == member and _moved(rest, read)[0] <= 1, _moved(rest, read)


RANGE = "() => { const f = document.querySelector('#chat-messages'); return f.scrollHeight - f.clientHeight; }"
LONG = "The ledger of this shore disagrees with its page in three places, so I read both again line by line. "


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("notes", [0, 30])
def test_on_a_phone_a_helper_with_more_words_than_the_task_grows_upwards_from_the_graph(engine, notes):
    """The words stand over the graph there. A helper that has more of them, or its open Details, moves the graph at no press and
    on no way home, in a room that scrolls and in one with nothing to scroll, which gets just that way while it is read. A
    message that comes meanwhile moves nothing either and is read at the feed's end as ever."""
    playwright = _skip_without_smoke()
    near = 1 if engine == "chromium" else 2   # Safari cuts every scroll down to whole pixels
    before = [("chat", {"role": "assistant", "text": f"An older answer {i}.", "content": f"An older answer {i}.", "ts": _at(f"21:{i:02d}"), "chat_id": 1}) for i in range(notes)]
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 390, 844 if notes else 1300, coarse=True) as room:
        room["emit"](before)
        page = _open_room(room, n=3, extra=[maps._reader(1, LONG * 2, "22:43")])
        if notes:   # not at the feed's end, whose edge would hold the card by itself
            room["emit"]([("chat", {"role": "assistant", "content": f"A later answer {i}.", "ts": _at(f"22:50:{i:02d}"), "chat_id": 1}) for i in range(12)])
            page.evaluate("sel => document.querySelector(sel).scrollIntoView({ block: 'center' })", f"{CARD} .task-map-hub")
        rest = _stands(page)
        assert (page.evaluate(RANGE) > 200) is bool(notes) and (notes or page.evaluate(RANGE) == 0)
        homes = [lambda: page.locator(BACK).tap(), lambda: page.keyboard.press("Escape"), lambda: _row(page, "p-b").tap(),
                 lambda: page.locator(f"{CARD} .task-map-hub").tap()]
        now = rest

        def still(press):
            nonlocal now
            was, _ = now, press()
            now = _stands(page)
            assert _moved(was, now)[0] <= near, _moved(was, now)

        for details in (False, True):
            for home in homes:
                still(_row(page, "p-b").tap)
                assert now["face"] == "p-b" and now["card"][3] > rest["card"][3] + 15, now
                if details and page.locator(f"{FACE} > .chat-live-timeline:visible").count() == 0:
                    still(page.locator(f"{FACE} [data-live-disclosure]").tap)
                still(_row(page, "p-a").tap)
                still(_row(page, "p-b").tap)
                still(home)
                assert now["current"] and (notes or page.evaluate(RANGE) == 0 and _moved(rest, now)[0] <= near), _moved(rest, now)
        _row(page, "p-b").tap()
        read = _stands(page)
        room["emit"]([("chat", {"role": "assistant", "content": "A word beside the work.", "ts": _at("22:59"), "chat_id": 1})])
        said = page.locator(".chat-bubble", has_text="A word beside the work.")
        said.wait_for()
        assert _moved(read, _stands(page))[0] <= near
        page.evaluate("() => { const f = document.querySelector('#chat-messages'); f.scrollTop = f.scrollHeight; }")
        _settle(page)
        at, floor = said.bounding_box(), page.locator("#chat-input-area").bounding_box()
        assert at["y"] > 0 and at["y"] + at["height"] <= floor["y"] + 1, (at, floor)


@pytest.mark.parametrize("engine,width,height,coarse", [WIDE, NARROW])
def test_a_pick_in_the_list_goes_back_to_that_list_and_then_to_the_task(engine, width, height, coarse):
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, card_room(pw, engine, "dark", width, height, coarse=coarse) as room:
        page = _open_room(room)
        rest = _stands(page)
        _press(page, _row(page, "p-b"), coarse)
        page.wait_for_selector(BACK)
        # The last row opens the list at the card's whole width, under the task's own words.
        _press(page, page.locator(f'{CARD} .task-map-row[data-kind="more"]'), coarse)
        listed = _stands(page)
        roster = page.locator(f"{CARD} .task-map-roster")
        assert roster.is_visible() and listed["taskShown"] and not listed["reading"], listed
        roster.locator("input").fill("reader")
        page.wait_for_timeout(100)
        wanted = roster.locator(".task-map-member").nth(3)
        member = wanted.get_attribute("data-member")
        _press(page, wanted, coarse)
        read = _stands(page)
        assert read["face"] == read["pressed"] == member and read["card"][3] >= rest["card"][3] - 0.1, (rest["card"], read)
        # Its card comes into view, whatever the list had scrolled away.
        feed = page.evaluate(maps.FEED)
        assert page.locator(BACK).bounding_box()["y"] >= feed["t"], feed
        _press(page, page.locator(BACK), coarse)
        again = _stands(page)
        assert roster.is_visible() and roster.locator("input").input_value() == "reader" and not again["reading"], again
        assert page.evaluate(maps.KEYS_AT) == f"row {member}"
        _press(page, roster.locator("[data-back]"), coarse)
        assert _stands(page)["face"] == "p-b"   # where the list was opened from
        page.keyboard.press("Escape")
        assert _stands(page)["current"]


@pytest.mark.parametrize("engine,width,height,coarse", [WIDE, NARROW])
def test_a_lead_pressed_moves_nothing_and_its_own_team_opens_from_its_card(engine, width, height, coarse):
    playwright = _skip_without_smoke()
    team = [maps._kid(f"p-b{i}", "p-b", ROOT, f"Page reader {i}", "running", f"Reading page {i}.", _at(f"22:42:0{i}"), model="glm-5.3")
            for i in range(3)]
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=coarse) as room:
        page = _open_room(room, n=3, extra=team)
        page.wait_for_function("root => (" + maps.MAP + ")(root).nodes['p-b'].buds === 3", arg=ROOT)
        rest = _stands(page)
        _press(page, _row(page, "p-b"), coarse)
        lead = _stands(page)
        far, changed = _moved(rest, lead)
        assert lead["face"] == "p-b" and far <= (1 if coarse else 0.01) and not changed, (far, changed)
        door = page.locator(f"{FACE} > .chat-live-foot [data-team]")
        assert door.get_attribute("aria-label") == "Team, 3 subagents" and door.get_attribute("data-kind") == "team"
        _press(page, door, coarse)
        roster = page.locator(f"{CARD} .task-map-roster")
        roster.wait_for()
        assert roster.locator(".task-map-member").count() == 3 and roster.locator("[data-all]").text_content() == "All 6"
        _press(page, roster.locator('.task-map-member[data-member="p-b1"]'), coarse)
        deep = _stands(page)
        assert deep["face"] == "p-b1" and {"p-b0", "p-b1", "p-b2"} <= deep["graph"].keys() and "p-a" not in deep["graph"], deep
        assert page.locator(f"{CARD} .task-map-lead").text_content().startswith(maps.READERS[1][1]), deep
        # The lead's name over its team's fork opens the lead's card, with a finger's whole target; its row has the keyboard.
        name = page.locator(f"{CARD} .task-map-lead")
        reach = name.evaluate("el => Math.max(el.getBoundingClientRect().height, parseFloat(getComputedStyle(el, '::after').height) || 0)")
        assert name.get_attribute("aria-label") == f"Go to {maps.READERS[1][1]}" and (not coarse or reach >= 44), reach
        _press(page, name, coarse)
        led = _stands(page)
        assert led["face"] == "p-b" and "p-a" in led["graph"] and page.evaluate(maps.KEYS_AT) == "row p-b", led
        _press(page, door, coarse)
        # Picked from the whole list too, where `‹` goes back to that list.
        _press(page, roster.locator("[data-all]"), coarse)
        _press(page, roster.locator('.task-map-member[data-member="p-b1"]'), coarse)
        assert _stands(page)["face"] == "p-b1"
        name.focus()
        page.keyboard.press("Enter")
        assert _stands(page)["face"] == "p-b" and page.evaluate(maps.KEYS_AT) == "row p-b"
        page.keyboard.press("Escape")   # back to the list it was picked from, then to the lead, then home
        while not _stands(page)["current"]:
            page.keyboard.press("Escape")
        _press(page, _row(page, "p-b"), coarse)
        _press(page, door, coarse)
        _press(page, roster.locator('.task-map-member[data-member="p-b1"]'), coarse)
        # The centre is the task's own token, and it says so.
        assert page.locator(f"{CARD} .task-map-hub").get_attribute("aria-label").startswith("Root: Shores of Lake Orla")
        _press(page, page.locator(BACK), coarse)
        up = _stands(page)
        assert up["face"] == "p-b" and "p-a" in up["graph"] and page.evaluate(maps.KEYS_AT) == "row p-b", up
        _press(page, page.locator(BACK), coarse)
        assert _stands(page)["current"]
        # Escape and the centre pass the lead.
        for home in (lambda: page.keyboard.press("Escape"), lambda: _press(page, page.locator(f"{CARD} .task-map-hub"), coarse)):
            _press(page, _row(page, "p-b"), coarse)
            _stands(page)
            _press(page, door, coarse)
            _press(page, roster.locator('.task-map-member[data-member="p-b2"]'), coarse)
            assert _stands(page)["face"] == "p-b2"
            home()
            assert _stands(page)["current"]


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_coordinator_read_by_its_own_door_keeps_its_form_when_a_late_parent_takes_it_in(engine):
    """The coordinator's own map stands on its card, the keyboard on its Details, when its lineage arrives: the task's map reads
    that very card, and the map that let go of it leaves the form it has there alone."""
    playwright = _skip_without_smoke()
    state = maps._live(ROOT)
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](maps.LATE)
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        page.locator('.chat-live-card[data-task-id="p-lead"] > .chat-live-summary-button [data-live-disclosure]').focus()
        room["emit"](maps.LINEAGE)
        page.wait_for_function("sel => document.querySelector(sel)", arg=f'{CARD} .chat-live-card.subagent[data-task-id="p-lead"]')
        read = _stands(page)
        assert read["face"] == read["pressed"] == "p-lead" and read["reading"] and not read["taskShown"] and not read["nameInRow"], read
        assert page.locator(f"{FACE} > .chat-live-summary-button > .task-map").count() == 1 and page.evaluate(maps.KEYS_AT) == "Details p-lead"


SCROLLED = """([sel, by]) => { const t = document.querySelector(sel); if (by != null) t.scrollTop = by;
    const top = t.getBoundingClientRect().top, line = [...t.children].find((c) => c.getBoundingClientRect().bottom > top + 1);
    return [Math.round(t.scrollTop), line?.dataset.liveLineKey || '', Math.round(line.getBoundingClientRect().top - top)]; }"""
SELECT = """sel => { const n = document.createTreeWalker(document.querySelector(sel), NodeFilter.SHOW_TEXT).nextNode();
    getSelection().setBaseAndExtent(n, 2, n, 12); return String(getSelection()); }"""


@pytest.mark.parametrize("engine,width,height,coarse", [WIDE, NARROW])
def test_the_words_put_away_keep_their_readers_line_and_selection(engine, width, height, coarse):
    """The task's Details stand open and scrolled, some of its words selected. A finger or the keyboard reads a helper
    meanwhile, more notes come to the task, and on the way back the same line and the same words are there."""
    playwright = _skip_without_smoke()
    notes = [_say(ROOT, f"Note {i}: the ledger of shore {i} agrees with its page in full, line by line.", _at(f"22:43:{i:02d}")) for i in range(24)]
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=coarse) as room:
        page = _open_room(room, n=4, extra=notes)
        page.locator(f"{CARD} > .chat-live-summary-button [data-live-disclosure]").click()
        timeline = f"{CARD} > .chat-live-timeline"
        page.wait_for_selector(timeline)
        _settle(page)
        held = page.evaluate(SCROLLED, [timeline, 200])
        assert held[0] == 200 and held[1], held
        picked = page.evaluate(SELECT, f"{CARD} > .chat-live-summary-button > .chat-live-title")
        assert len(picked) == 10, picked
        if coarse:
            _row(page, "p-b").tap()
        else:
            _row(page, "p-b").focus()
            page.keyboard.press("Enter")
        assert _stands(page)["face"] == "p-b" and not page.locator(timeline).is_visible()
        room["emit"]([_say(ROOT, f"A later note {i}.", _at(f"22:44:{i:02d}")) for i in range(3)])
        _settle(page)
        page.keyboard.press("Escape")
        assert _stands(page)["taskShown"]
        now = page.evaluate(SCROLLED, [timeline, None])
        assert now[1:] == held[1:], (held, now)
        assert page.evaluate("() => String(getSelection())") == picked


@pytest.mark.parametrize("engine,width,height,coarse", [WIDE, NARROW])
def test_a_quote_of_the_task_brings_its_words_back_while_a_helper_is_read(engine, width, height, coarse):
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=coarse) as room:
        page = _open_room(room, n=3)
        page.locator(f"{CARD} > .chat-live-summary-button [data-live-title]").click(button="right", position={"x": 20, "y": 8})
        page.locator('.chat-row-menu [data-row-action="reply"]').click()
        quote = page.locator(".chat-quote-main").first
        quote.wait_for()
        assert "Shores of Lake Orla" in quote.text_content()
        _press(page, _row(page, "p-c"), coarse)
        read = _stands(page)
        assert read["face"] == "p-c" and quote.is_visible(), read   # the staged Reply stays the task's
        # A long press or a right press on `‹` offers nothing about the helper: it is the way back.
        page.locator(BACK).click(button="right")
        page.wait_for_timeout(150)
        assert page.locator(".chat-row-menu").count() == 0
        _press(page, quote, coarse)
        back = _stands(page)
        assert back["taskShown"] and not back["reading"] and back["current"], back
        # Home by a quotation is home: once all has ended the settled team waits behind its door, as after any other way.
        room["emit"]([maps._reader(i, "Every page agrees.", "22:50", "completed", status="completed", result="Every page agrees.") for i in range(3)]
                     + [_done(kid, _at("22:50")) for kid in ("p-a", "p-b", "p-c")] + [_done(ROOT, _at("22:51"))])
        room["state"].update(maps._ferry_state(root="none"))
        page.evaluate("giveState", with_work_fields(room["state"]))
        page.wait_for_function("sel => document.querySelector(sel)?.dataset.finished === '1'", arg=CARD)
        _settle(page)
        assert page.evaluate(maps.MAP, ROOT)["open"] is False


@pytest.mark.parametrize("engine,width,height,coarse", [WIDE, NARROW])
def test_the_last_end_folds_nothing_under_its_reader_and_the_face_says_each_fact_once(engine, width, height, coarse):
    """Two readers, one read. Both end, then the task: the reader keeps the ended helper, its open Details and the graph;
    home, the settled team waits behind its door. The helper's time and price stand once, by its state or in its Details,
    never on its facts line; its Details say its tool calls and effort."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=coarse) as room:
        page = _open_room(room, n=2)
        _press(page, _row(page, "p-a"), coarse)
        page.locator(f"{FACE} > .chat-live-summary-button [data-live-disclosure]").click()
        cost = maps._cost(1.07)
        room["emit"]([maps._reader(i, "Every page agrees.", "22:50", "completed", status="completed", result="Every page agrees.",
                                   effort_level="high") for i in range(2)]
                     + [_done(kid, _at("22:50"), tool_calls=12, duration_sec=240, effort_level="high", **cost) for kid in ("p-a", "p-b")]
                     + [_done(ROOT, _at("22:51"))])
        room["state"].update(maps._ferry_state(root="none"))
        page.evaluate("giveState", with_work_fields(room["state"]))
        page.wait_for_function("sel => document.querySelector(sel)?.dataset.finished === '1'", arg=CARD)
        read = _stands(page)
        assert read["face"] == read["pressed"] == "p-a" and page.locator(f"{FACE} > .chat-live-timeline").is_visible(), read
        meta = page.locator(f"{FACE} > .chat-live-foot > .chat-live-meta").text_content()
        facts = page.locator(f"{FACE} > .chat-live-details").text_content()
        assert "glm-5.3" in meta and "$" not in meta and "tool calls" not in meta and "Effort" not in meta and "4m" not in meta, meta
        assert "$1.07" in facts and "Tool calls12" in facts.replace("\n", "").replace(" 12", "12"), facts
        page.keyboard.press("Escape") if page.evaluate("sel => document.querySelector(sel).contains(document.activeElement)", FACE) else page.locator(BACK).click()
        home = _stands(page)
        assert home["taskShown"] and page.evaluate(maps.MAP, ROOT)["open"] is False, home


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_escape_on_the_helpers_card_is_the_way_back_and_no_ones_else(engine):
    """The helper's own Details pressed with a mouse, which in Safari takes the keyboard nowhere: Escape is the way back to
    the task, taken, so a Project's panel around the card stays open (layers.js leaves a taken key alone). At home the card
    takes no Escape."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750) as room:
        page = _open_room(room, n=3)
        _row(page, "p-b").click()
        _stands(page)
        page.evaluate("""() => { window.heard = []; document.addEventListener('keydown', (e) => window.heard.push([e.key, e.defaultPrevented])); }""")
        page.locator(f"{FACE} > .chat-live-summary-button [data-live-disclosure]").click()
        page.keyboard.press("Escape")
        assert page.evaluate("() => window.heard") == [["Escape", True]]
        assert _stands(page)["current"]
        page.locator(f"{CARD} > .chat-live-summary-button [data-live-disclosure]").focus()
        page.keyboard.press("Escape")
        assert page.evaluate("() => window.heard.at(-1)") == ["Escape", False], json.dumps(page.evaluate("() => window.heard"))


def _spent(amount, tokens=None):
    return {"cost_presentation": {"scope": "own", **maps._cost(amount)["cost_presentation"]}, **({"total_tokens": tokens} if tokens else {})}


def _call(task_id, tool, args, second, **extra):
    """A call of a helper's own that has ended, as its live frame and as its row of the tool log."""
    return {"type": "tool_call", "task_id": task_id, "tool": tool, "args": args, "status": "ok", "is_error": False, "task_attempt": 1,
            "ts": _at(f"22:45:{second:02d}"), "invocation_id": f"{task_id}-{second}", **extra}


HEAD = f"{FACE} > .chat-live-summary-button > .chat-live-summary .chat-live-run"


def _run(page):
    return " ".join(page.locator(HEAD).inner_text().split())


STEPS = f"{FACE} > .chat-live-summary-button > .chat-live-steps > div"


@pytest.mark.parametrize("engine,width,height,coarse", [WIDE, NARROW])
def test_the_face_says_time_tokens_price_and_two_steps_of_the_helper_read_and_moves_nothing(engine, width, height, coarse):
    """A page opened in the middle of the work asks a helper's own tool log once, when it is read and says fewer than two
    steps; a live call takes its place there without another read. A lead is not asked, its log holds its helpers' calls.
    What a state body then tells changes the words at the card's head and nothing on the graph."""
    playwright = _skip_without_smoke()
    lead = [maps._kid("p-c0", "p-c", ROOT, "Page reader", "running", "Reading page 1.", _at("22:42"), model="glm-5.3")]
    asked, spent = [], {"p-a": _spent(4.1, 1_200_000), "p-b": {"cost_presentation": {
        "scope": "own", "has_rows": True, "tracked_amount": 0.04, "has_unpriced": True, "tracked_final": True, "accounting_open": True}}}
    log = {"p-a": [_call("p-a", "read_file", {"path": "ouroboros/queue.py"}, 1), _call("p-c0", "read_file", {"path": "other.py"}, 2)]}

    def tools(route):
        task_id = route.request.url.split("task_id=")[1].split("&")[0]
        asked.append(task_id)
        route.fulfill(content_type="application/json", body=json.dumps({"entries": log.get(task_id, [])}))

    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=coarse, reads={"usage": spent},
                                                   raw={kid: {"running": True} for kid in ("p-a", "p-b", "p-c")}) as room:
        room["page"].route("**/api/logs/tools?*", tools)
        page = _open_room(room, n=4, extra=lead)
        give = lambda: page.evaluate("giveState", with_work_fields(room["state"], room["raw"], **room["reads"]))
        give()
        _press(page, _row(page, "p-a"), coarse)
        page.wait_for_function("sel => document.querySelector(sel)", arg=STEPS)
        read = _stands(page)
        assert _run(page) == "46 min · 1.2M tokens · $4.10"
        # They stand in the row of its state, and `Details` at the end of the row of its name.
        rows = page.evaluate("""sel => { const mid = (s) => { const b = document.querySelector(`${sel} > .chat-live-summary-button ${s}`).getBoundingClientRect();
            return b.top + b.height / 2; }; return [mid('[data-live-phase]'), mid('.chat-live-run'), mid('[data-live-title]'), mid('[data-live-disclosure]')]; }""", FACE)
        assert abs(rows[2] - rows[3]) < 6 and rows[0] < rows[2] and (not coarse or abs(rows[0] - rows[1]) < 3), rows
        assert page.locator(STEPS).all_inner_texts() == ["Read queue.py"]
        assert page.locator(STEPS).first.get_attribute("aria-label") == "Read ouroboros/queue.py" and asked == ["p-a"]
        room["emit"]([("log", {"chat_id": 1, "data": _call("p-a", "run_command", {"cmd": "npm test"}, 5, status="non_zero_exit", is_error=True, exit_code=1)})])
        room["reads"]["usage"] = {**spent, "p-a": _spent(5.2, 1_300_000)}
        give()
        page.wait_for_function("sel => document.querySelectorAll(sel).length === 2", arg=STEPS)
        now = _stands(page)
        assert page.locator(STEPS).all_inner_texts() == ["Read queue.py", "Ran npm test, exit 1"]
        assert _run(page) == "46 min · 1.3M tokens · $5.20"
        assert _moved(read, now)[0] <= (1 if coarse else 0.01), _moved(read, now)
        # Its model and its Stop share the last row, so with two steps the card is as high as it stood.
        foot = page.evaluate("""sel => ['.card-model-fact, .chat-live-meta-text', '[data-cancel-run]'].map((s) => {
            const b = document.querySelector(`${sel} > .chat-live-foot`).querySelector(s).getBoundingClientRect(); return b.top + b.height / 2; })""", FACE)
        assert abs(foot[0] - foot[1]) < 6, foot
        # A session of Claude Code or Codex still open: a tracked part, and no tokens. A lead's log is not read.
        _press(page, _row(page, "p-b"), coarse)
        assert _stands(page)["face"] == "p-b" and _run(page) == "46 min · Tracked: $0.04"
        _press(page, _row(page, "p-c"), coarse)
        assert _stands(page)["face"] == "p-c" and _run(page) == "46 min"
        _press(page, _row(page, "p-a"), coarse)
        assert _stands(page)["face"] == "p-a" and asked == ["p-a", "p-b"]   # two steps known: nothing to ask


@pytest.mark.parametrize("engine,width,height,coarse", [WIDE, NARROW])
def test_the_face_stops_its_own_helper_and_escape_closes_its_menu_first(engine, width, height, coarse):
    """`Stop this one…` stands on the helper's card alone and sends the Stop of that helper; the task's own Stop comes back with
    the task's words. Escape closes the open menu before it is the way home. The press takes the button from the keyboard,
    which stands on `‹` then: Escape goes home and leaves the Project's panel around the card open."""
    playwright = _skip_without_smoke()
    sent = []

    def cancel(route):
        sent.append((route.request.url.split("/api/tasks/")[1], json.loads(route.request.post_data).get("stop_policy", "")))
        route.fulfill(status=202, content_type="application/json", body=json.dumps({"ok": True, "cancel_state": "pending"}))

    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=coarse) as room:
        page = _open_room(room, n=4)
        page.route("**/api/tasks/*/cancel", cancel)
        _press(page, _row(page, "p-b"), coarse)
        read = _stands(page)
        button = page.locator(f"{FACE} > .chat-live-foot .chat-live-actions > [data-cancel-run]")
        assert button.inner_text() == "Stop this one…" and page.locator(f"{CARD} [data-cancel-run]:visible").count() == 1
        _press(page, button, coarse)
        menu = page.locator(".task-control-menu")
        assert menu.locator("[data-task-control]").all_inner_texts() == ["Wrap up", "Stop now"]
        page.keyboard.press("Escape")
        assert menu.count() == 0 and _stands(page)["face"] == "p-b"
        _press(page, button, coarse)
        menu.locator("[data-task-control]", has_text="Stop now").click()
        page.wait_for_function("sel => /Cancelling/.test(document.querySelector(sel).textContent)", arg=f"{FACE} [data-live-phase]")
        after = _stands(page)
        assert sent == [("p-b/cancel", "")] and after["face"] == "p-b", sent
        assert _moved(read, after)[0] <= (1 if coarse else 0.01), _moved(read, after)
        assert page.evaluate(maps.KEYS_AT) == "Back"
        page.evaluate("""async () => { const { createLayerStack } = await import('/static/modules/layers.js');
            window.left = 0; createLayerStack({ shell: true }).push({ id: 'a-project', el: document.body.firstElementChild, modal: false, focus: false, onClose: () => { window.left += 1; } }); }""")
        page.keyboard.press("Escape")
        assert _stands(page)["taskShown"] and "Cancelling" not in page.locator(f"{CARD} > .chat-live-summary-button [data-live-phase]").inner_text()
        assert page.evaluate("() => window.left") == 0
        # What withdraws a control the keyboard is on, an outage or the end, leaves it on the way home too.
        _press(page, _row(page, "p-c"), coarse)
        _stands(page)
        button.focus()
        room["emit"]([maps._reader(2, "Done here.", "22:51", "completed", status="completed", result="Done here."), _done("p-c", _at("22:51"))])
        page.wait_for_function("sel => !document.querySelector(sel)", arg=f"{FACE} > .chat-live-foot [data-cancel-run]")
        assert page.evaluate(maps.KEYS_AT) == "Back" and _stands(page)["face"] == "p-c"
        page.keyboard.press("Escape")
        assert _stands(page)["taskShown"] and page.evaluate("() => window.left") == 0


@pytest.mark.parametrize("engine,width,height,coarse", [WIDE, NARROW])
def test_the_tasks_own_access_wait_is_reached_while_a_helper_is_read(engine, width, height, coarse):
    """The task waits for an access and a helper is read in the place of its words: what waits for the owner stands in those
    words, so going to it from the composer brings them back with its controls."""
    playwright = _skip_without_smoke()
    wait = {"wait_id": "w-own", "revision": 1, "task_attempt": 1, "role": "main", "reason": "quota", "model": "claudexor::source-a=same-model",
            "source": "source-a", "credential_harness": "codex", "credential_profile_id": "personal", "auto_continue": False,
            "state": "waiting", "worker_slot_held": True}
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=coarse) as room:
        page = _open_room(room, n=3)
        room["state"]["active_chat_activities"][0]["model_waits"] = {"w-own": wait}
        room["state"].update(main_attention_complete=True, main_attention=[{
            "task_id": ROOT, "activity_id": ROOT, "task_name": "Shores of Lake Orla", "project_id": "", "chat_id": 1, "phase": "working",
            "attention_reason": "model_access", "can_resume": False, "cancelable": True, "model_waits": {"w-own": wait}}])
        page.evaluate("giveState", with_work_fields(room["state"], room["raw"], **room["reads"]))
        own = page.locator(f"{CARD} .model-waits").first
        own.wait_for()
        assert not page.locator(".chat-question-nav").is_visible()
        _press(page, _row(page, "p-b"), coarse)
        read = _stands(page)
        assert read["face"] == "p-b" and not own.is_visible(), read
        _press(page, page.locator(".chat-question-nav"), coarse)
        own.wait_for()
        back = _stands(page)
        assert back["current"] and back["taskShown"] and not back["face"], back
        assert not page.locator(".chat-question-nav").is_visible()   # it is on the screen now
