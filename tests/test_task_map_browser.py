"""The subagent map in the real shell and chat module (docs/DESIGN.md §5 "The subagent map"), over static gateway data:
synthetic frames only, no runtime and no account.

A reader reaches any member, the last of a wide team and a grandchild included, by the map's Team list and its Last,
and comes back by the tokens on the trunk, with a mouse and with a finger. The member read under the map keeps its
place through its own ending, a background arrival, a Reply and another pick; a quote brings it back. A settled team
folds behind its capsule unless its reader holds it; a live grandchild keeps it open. A quote of a line or a card in
an earlier episode opens that episode and selects the member that holds it, never its ancestor. Each member keeps its
own Details through other picks and a late answer of the nested-cards setting. A member's token only picks, never the
root's row menu or its swipe to Reply; a pick holds the reading place even at the live edge, and focus follows it when
its token leaves, but never over words its reader selected before the map landed; a late parent takes in the read
grandchild and the keyboard its token had; the map's own words follow the language, a state's phrase whole as its
language words it, while members' names stay their authors', and a map that changed while hidden draws its present
once shown. A tenth-generation member read on a phone keeps all but 40px of its root's reading width, with its trunk
inside the map.

Every mark on the map is its card's own (status_mark.js), a bead at rest included; "+N" and "…" answer where they are
drawn and their own button closes their list, as the Team door does; system colours keep the beads and the member read.
A press on the token already read, at the live edge too, holds the reading place; quick keys go on from the pick still in
flight; a member's token picks that member whatever arrived under it, and the arrivals' count names the token it stands
on. Back to reading after a later pick, or after a read let its page go, shows again the line its reader left, in the
member that holds it. An earlier episode's member lands from another room's read with its successor opened, its hidden
shell's quote lands on that successor, and its container stays where it stands through later frames. In Main, read
afresh and with nothing picked, quotes of an earlier attempt, of its helper and of a grandchild's line land on the
successor shown, that helper under its map and that line, with no read; later frames keep the line where its reader
reads it, its member picked, the keyboard and the words selected on it. A token says what its card says:
the acting model after a fallback, at once when that model alone changes, the card's own word where two routes share a
short name, a twin's short id and the owner's move a screen reader hears on the chip; once its run ends, a root names its
own last solve response, never a session it started. A late parent, its card shown before or first brought by the
lineage, keeps the keyboard and the selection inside the cards it takes in, its map reading the card that holds them;
a newer place of the reader's stays theirs, a member either map still reads that its reader came back to (its Details
door or its selected words) is read on whatever the other map picked later, and a keyboard outside both stays where it
is. A Team list its reader holds open keeps a settling tree open
until it closes, the keyboard then on the capsule; a coordinator's Team door opens no row menu of its root. The keyboard
its reader takes while the map flies (to the composer, a card's Details or the Team door) stays there when it lands. In
Main a portal is its work's one card: a quote of it or of the earlier attempt folded into it lands on it shut, and one of
that attempt's helper or line goes to its room, opening nothing on the way. Back to a helper's line whose work went on in
a next attempt that moved to a Project lands on that portal shut too, whether that attempt came before or after its
reader left, and after the team's page was let go (the server then refuses its old cursor), also when that attempt
began only after the page went, found by the work facts alone; with nothing tying that attempt to the work, Back says
the earlier place is no longer loaded and lands nowhere.
"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from ouroboros.terminal_time import terminal_time_patch
import tests.test_task_card_b_browser as card_b
from tests._phone_touch import touch
from tests._task_map_shared import pick_on_map
from tests._work_projection_shared import with_work_fields
from tests.test_task_card_b_browser import (
    _at,
    _done,
    _epoch,
    _evidence,
    _history,
    _say,
    _settle,
    _skip_without_smoke,
    card_room,
)

pytestmark = pytest.mark.ui_browser


def _kid(cid, parent, root, role, event, text, ts, **extra):
    return ("chat", {"chat_id": 1, "task_id": cid, "subagent_task_id": cid, "parent_task_id": parent, "root_task_id": root,
                     "delegation_role": "subagent", "subagent_event": event, "subagent_role": role, "role": "assistant",
                     "is_progress": True, "narration": True, "content": text, "text": text, "ts": ts, **extra})


def _cost(amount):
    return {"cost_presentation": {"has_rows": True, "tracked_amount": amount, "has_unpriced": False, "tracked_final": True}}


def _live(*roots):
    return {"supervisor_ready": True, "active_chat_activities_complete": True, "active_chat_activities": [
        {"activity_id": root, "chat_id": 1, "kind": "managed_task", "phase": "working", "started_at": _epoch("22:00"),
         "cancelable": True} for root in roots]}


# What one root's map shows: its counts, door and canvas, the member read under it, every member's place, what the
# drawn tokens say and where the keyboard is.
MAP = """id => {
    // A root's map rides its own container, wherever that stands (an earlier episode's lives in its successor's card).
    const box = document.querySelector(`.chat-subagents[data-map][data-subagents-for="${id}"]`);
    const map = box?.querySelector(':scope > .task-map');
    if (!map) return null;
    const canvas = map.querySelector('.task-map-canvas'), door = map.querySelector('.task-map-door');
    const team = map.querySelector('.task-map-team');
    const r = (el) => { if (!el || !el.getClientRects().length) return null; const b = el.getBoundingClientRect();
        return {l: b.left, t: b.top, r: b.right, b: b.bottom, w: b.width, h: b.height}; };
    const members = [...box.querySelectorAll('.chat-live-card.subagent')];
    const plate = members.find((m) => m.dataset.mapPlace === 'plate');
    const nodes = {};
    for (const n of map.querySelectorAll('.task-map-node:not(.ghost)')) {
        const name = n.querySelector('.task-map-name'), model = n.querySelector('.task-map-model');
        const cut = (el) => Boolean(el) && el.scrollWidth > el.clientWidth + 1;
        nodes[n.dataset.id] = {name: name?.textContent || '', model: model?.textContent || '', label: n.getAttribute('aria-label') || '',
            nameCut: cut(name), modelCut: cut(model),
            harness: Boolean(n.querySelector('.task-map-token > svg.task-map-mark > path')),
            basis: n.querySelector('.task-map-token')?.dataset.model || ''};
    }
    const head = plate?.querySelector(':scope > .chat-live-summary-button');
    return {
        open: !canvas.hidden && canvas.getClientRects().length > 0, canvas: r(canvas),
        team: team?.textContent.trim() || '', capsule: team?.tagName === 'BUTTON', box: r(box),
        door: door && !door.hidden ? door.getAttribute('aria-label') : '',
        sel: map.querySelector('.task-map-node[aria-pressed="true"]')?.dataset.id || '',
        plate: plate?.dataset.taskId || '', plateExpanded: plate?.dataset.expanded === '1',
        head: r(head), title: r(head?.querySelector('[data-live-title]')), chip: r(head?.querySelector('[data-live-phase]')),
        places: Object.fromEntries(members.map((m) => [m.dataset.taskId, m.dataset.mapPlace || ''])),
        drawn: [...map.querySelectorAll('.task-map-els [data-id], .task-map-pip[data-new]')].map((el) => el.dataset.id || el.dataset.new),
        focus: document.activeElement?.closest?.('.task-map-node')?.dataset.id || '',
        nodes,
    };
}"""
FEED = """() => { const f = document.querySelector('#chat-messages').getBoundingClientRect(); return {t: f.top, b: f.bottom}; }"""
LIST_END = """() => { const b = document.querySelector('.task-map-list .ui-popup-body');
    return Boolean(b) && b.scrollHeight > b.clientHeight + 1 && b.scrollTop + b.clientHeight >= b.scrollHeight - 2; }"""
LIST_TOP = """() => { const b = document.querySelector('.task-map-list .ui-popup-body'); return Boolean(b) && b.scrollTop <= 1; }"""


def _map(page, root):
    return page.evaluate(MAP, root)


def _plate_is(page, root, member):
    """Waits for `member` under `root`'s map and for the pick's motion to end, when the keyboard lands on its token."""
    page.wait_for_function("([root, id]) => { const f = (" + MAP + ")(root); return f && f.plate === id; }", arg=[root, member])
    page.wait_for_function("root => !document.querySelector(`.chat-subagents[data-subagents-for=\"${root}\"] .task-map :is(.fly, .ghost)`)",
                           arg=root)
    page.wait_for_timeout(300)   # the thread's regrowth outlasts the flight by a fade
    _settle(page)
    return _map(page, root)


# ---- 1. A wide team: the Team list, its Last and a grandchild, by mouse and by finger --------------------------------
MODELS = ["deepseek-4.1", "qwen4-max", "kimi-k3.1", "glm-5.3", "claude-opus-5-5", "gpt-6.2-astra"]
LEAD = "Lead C · intake triage and review"


def _team():
    frames = [_say("m-root", "Cataloging mountain trails into a hiking guide and a map.", _at("22:30"),
                   suggested_name="Mountain trail catalog: a guide and a map", model="model-bravo-5.5", cancelable=True)]
    for i in range(38):
        cid, live = f"h{i:02d}", i < 12
        clock = _at(f"22:{31 + i // 3:02d}:{(i * 7) % 60:02d}")
        frames.append(_kid(cid, "m-root", "m-root", LEAD if i == 2 else f"pack{i:02d} {'AB'[i % 2]}",
                           "running" if live else "completed",
                           "Working through the assigned packet." if live else "Packet sorted; notes saved.", clock,
                           model=MODELS[i % len(MODELS)], **({} if live else {"status": "completed", "result": "Packet sorted."})))
        if not live:
            frames.append(_done(cid, clock, tool_calls=3, duration_sec=60, **_cost([8.42, 0.12, 1.07, 12.5][i % 4])))
    for j in range(25):
        live = j < 4
        frames.append(_kid(f"g{j:02d}", "h02", "m-root", f"packet {j:02d}", "running" if live else "completed",
                           "Checking one packet." if live else "Checked.", _at(f"22:{47 + j // 5:02d}:{(j * 11) % 60:02d}"),
                           model="claude-opus-5-5", executor_route="claude=claude-opus-5-5",
                           **({} if live else {"status": "completed", "result": "Checked."})))
    return frames


def _whole_amounts(facts):
    """Every caption here reads whole (DESIGN §5): its name fitted to its room, an amount whole or none, and its model in
    the card line's words or their shorter form beside the executor's mark, neither cut nor elided; the token's
    accessible name says the model whole."""
    for member, node in facts["nodes"].items():
        assert "…" not in node["model"] and not node["nameCut"] and not node["modelCut"], (member, node)
        if node["model"]:
            assert node["model"].split(" ")[-1] in node["label"], (member, node)


@pytest.mark.parametrize("engine,theme,width,height,coarse", [
    ("chromium", "dark", 1100, 900, False), ("webkit", "light", 390, 844, True)])
def test_the_team_list_reaches_the_last_helper_and_a_grandchild_and_back(engine, theme, width, height, coarse):
    playwright = _skip_without_smoke()
    state = _live("m-root")
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, width, height, coarse=coarse, state=state) as room:
        page = room["page"]
        room["emit"](_team())
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        press = (lambda target: target.tap()) if coarse else (lambda target: target.click())
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="m-root"]')
        door, menu = card.locator(".task-map-door"), page.locator(".task-map-list")
        token = lambda member: card.locator(f'.task-map-node[data-id="{member}"]:not(.ghost) .task-map-token')  # noqa: E731
        facts = _map(page, "m-root")
        # The count is the whole tree (its 38 helpers and 25 grandchildren); the door, the root's own team.
        assert facts["open"] and facts["team"] == "63 subagents" and facts["door"] == "Team: 38 subagents", facts
        assert facts["plate"] == "" and facts["sel"] == "m-root", facts
        _whole_amounts(facts)

        # The root's team by name: its list opens at its first member; Last takes it to the end and Back home again.
        press(door)
        menu.wait_for()
        rows = menu.locator(".task-map-row")
        assert rows.count() == 38 and rows.first.get_attribute("data-id") == "h00"
        jump = menu.locator(".task-map-jump")
        press(jump)
        page.wait_for_function(LIST_END)
        assert jump.text_content() == "Back"
        press(jump)
        page.wait_for_function(LIST_TOP)
        assert jump.text_content() == "Last"
        press(jump)
        page.wait_for_function(LIST_END)
        if shot := _evidence(f"task-map/{engine}-{width}-team-list.png"):
            page.screenshot(path=shot)
        press(menu.locator('.task-map-row[data-id="h37"]'))
        facts = _plate_is(page, "m-root", "h37")
        assert menu.count() == 0 and facts["sel"] == "h37" and facts["focus"] == "h37", facts

        # Back to the overview by the root's token, then the coordinator: its own team behind the same door.
        press(token("m-root"))
        page.wait_for_function("() => !document.querySelector('[data-map-place=\"plate\"]')")
        _settle(page)
        press(token("h02"))
        facts = _plate_is(page, "m-root", "h02")
        assert facts["door"] == f"Team of {LEAD}: 25 subagents", facts
        # The selected coordinator keeps its name and its model (never an emblem alone), at every width.
        lead = facts["nodes"]["h02"]
        assert lead["name"] and lead["model"] and lead["harness"], lead
        _whole_amounts(facts)
        # Read under the map, a child keeps its identity row at every width (DESIGN §5, nested child cards).
        assert abs(facts["title"]["t"] - facts["chip"]["t"]) <= 4 and facts["title"]["r"] <= facts["head"]["r"] + 0.5, facts
        if shot := _evidence(f"task-map/{engine}-{width}-lead.png"):
            card.screenshot(path=shot)

        press(door)
        menu.wait_for()
        assert menu.locator(".task-map-row").count() == 25
        press(menu.locator(".task-map-jump"))
        page.wait_for_function(LIST_END)
        press(menu.locator('.task-map-row[data-id="g24"]'))
        facts = _plate_is(page, "m-root", "g24")
        assert facts["places"]["h02"] == "path" and facts["sel"] == "g24" and facts["focus"] == "g24", facts
        # Only its request names a grandchild's executor so far: its token says so, unlit, beside its harness.
        assert facts["nodes"]["g24"]["basis"] == "requested" and facts["nodes"]["g24"]["harness"], facts["nodes"]["g24"]
        assert facts["nodes"]["g24"]["model"].startswith(("requested", "req.")), facts["nodes"]["g24"]
        if shot := _evidence(f"task-map/{engine}-{width}-grandchild.png"):
            card.screenshot(path=shot)

        # And back up the trunk: the coordinator's token, then the root's.
        press(token("h02"))
        facts = _plate_is(page, "m-root", "h02")
        assert facts["places"]["g24"] == "off", facts
        press(token("m-root"))
        page.wait_for_function("() => !document.querySelector('[data-map-place=\"plate\"]')")
        _settle(page)
        facts = _map(page, "m-root")
        assert facts["sel"] == "m-root" and set(facts["places"].values()) == {"off"}, facts


# ---- 2. The member read under the map keeps its place ----------------------------------------------------------------
READER_A = "Count reader A"


def _read_scene():
    frames = [_say("r-root", "Comparing three stock exports and their totals.", _at("22:40"),
                   suggested_name="Stock exports: three counts compared", model="model-bravo-5.5", cancelable=True),
              _kid("r-a", "r-root", "r-root", READER_A, "running", "Reading the first export.", _at("22:41"), model="kimi-k3.1"),
              _kid("r-b", "r-root", "r-root", "Count reader B", "running", "Reading the second export.", _at("22:41:10"), model="glm-5.3"),
              _kid("r-c", "r-root", "r-root", "Count reader C", "completed", "Third export read.", _at("22:41:20"),
                   model="deepseek-4.1", status="completed", result="Third export read.")]
    frames += [_kid("r-a", "r-root", "r-root", READER_A, "progress", f"Row block {i}: its totals match the ledger.",
                    _at(f"22:42:{i:02d}"), model="kimi-k3.1") for i in range(10)]
    frames += [_say(f"r-later-{i}", "Checking a later and unrelated delivery note in full. " * 4, _at(f"22:50:{i:02d}"),
                    model="model-bravo-5.5") for i in range(6)]
    return frames


HEAD = """id => document.querySelector(`.chat-live-card[data-task-id="${id}"] > .chat-live-summary-button`).getBoundingClientRect().top"""


@pytest.mark.parametrize("engine,theme,width,height,coarse", [
    ("chromium", "light", 1100, 750, False), ("webkit", "dark", 390, 844, True)])
def test_the_read_helper_keeps_its_place_through_its_end_an_arrival_a_reply_and_a_quote(engine, theme, width, height, coarse):
    playwright = _skip_without_smoke()
    state = _live("r-root", *(f"r-later-{i}" for i in range(6)))
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, width, height, coarse=coarse, state=state) as room:
        page = room["page"]
        room["emit"](_read_scene())
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        a = page.locator('.chat-live-card[data-task-id="r-a"]')
        pick_on_map(page, "r-a")
        a.locator(":scope > .chat-live-summary-button [data-live-disclosure]").click()
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"r-a\"]').dataset.expanded === '1'")
        # The reader reads A's report with the map's top scrolled away above.
        page.evaluate("""() => { const f = document.querySelector('#chat-messages');
            const head = document.querySelector('.chat-live-card[data-task-id="r-a"] > .chat-live-summary-button');
            f.scrollTop += head.getBoundingClientRect().top - f.getBoundingClientRect().top - 40; }""")
        _settle(page)
        feed, facts = page.evaluate(FEED), _map(page, "r-root")
        assert facts["plate"] == "r-a" and facts["canvas"]["t"] < feed["t"], (feed, facts)
        canvas, head = facts["canvas"]["h"], page.evaluate(HEAD, "r-a")

        # A ends: its card says so where it stands; the map, the pick and the reading row stay.
        room["emit"]([_kid("r-a", "r-root", "r-root", READER_A, "completed", "All blocks match.", _at("22:45"),
                           model="kimi-k3.1", status="completed", result="All ten blocks match the ledger."),
                      _done("r-a", _at("22:45"), tool_calls=12, duration_sec=240, **_cost(1.07))])
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"r-a\"]').dataset.finished === '1'")
        _settle(page)
        facts = _map(page, "r-root")
        assert facts["plate"] == "r-a" and facts["plateExpanded"] and facts["canvas"]["h"] == canvas, facts
        assert abs(page.evaluate(HEAD, "r-a") - head) <= 6

        # Three helpers arrive in the background: they take free room on the map, which does not grow above the reader.
        room["emit"]([_kid(f"r-n{i}", "r-root", "r-root", f"Late reader {i}", "running", "Starting.", _at(f"22:46:0{i}"),
                           model="glm-5.3") for i in range(3)])
        page.wait_for_function("() => (" + MAP + ")('r-root').team === '6 subagents'")
        _settle(page)
        facts = _map(page, "r-root")
        assert facts["canvas"]["h"] == canvas and {"r-n0", "r-n1", "r-n2"} & set(facts["drawn"]), facts
        assert facts["plate"] == "r-a" and abs(page.evaluate(HEAD, "r-a") - head) <= 6, facts

        # An ordinary Reply quotes A; the reader then reads B; pressing the quote brings A back under the map.
        a.locator(":scope > .chat-live-summary-button [data-live-title]").click(button="right")
        page.locator('.chat-row-menu [data-row-action="reply"]').click()
        quote = page.locator(".chat-quote-main").first
        quote.wait_for()
        assert READER_A in quote.text_content()
        pick_on_map(page, "r-b")
        facts = _plate_is(page, "r-root", "r-b")
        assert facts["places"]["r-a"] == "off", facts
        (quote.tap if coarse else quote.click)()
        facts = _plate_is(page, "r-root", "r-a")
        feed = page.evaluate(FEED)
        assert facts["sel"] == "r-a" and facts["plateExpanded"], facts  # its own Details stayed open
        assert feed["t"] <= facts["head"]["t"] < feed["b"], (feed, facts)
        if shot := _evidence(f"task-map/{engine}-{width}-quote-back.png"):
            page.screenshot(path=shot)


# ---- 3. A settled team folds behind its capsule, unless its reader holds it ------------------------------------------
FOLD = [_say("f-root", "Checking two delivery notes.", _at("22:50"), suggested_name="Two delivery notes checked",
             model="model-bravo-5.5"),
        _kid("f-x", "f-root", "f-root", "Note reader X", "completed", "First note fine.", _at("22:51"), model="glm-5.3",
             status="completed", result="First note fine."),
        _kid("f-y", "f-root", "f-root", "Note reader Y", "running", "Reading the second note.", _at("22:51:30"), model="qwen4-max")]
FOLD_ROOT_END = [_done("f-root", _at("22:55"))]
FOLD_Y_END = [_kid("f-y", "f-root", "f-root", "Note reader Y", "completed", "Second note fine.", _at("22:56"),
                   model="qwen4-max", status="completed", result="Second note fine."), _done("f-y", _at("22:56"))]
GRAND = [_kid("f-g", "f-x", "f-root", "Note detail reader", "running", "Reading one detail.", _at("22:57"), model="glm-5.3")]
GRAND_END = [_kid("f-g", "f-x", "f-root", "Note detail reader", "completed", "Detail fine.", _at("22:58"), model="glm-5.3",
                  status="completed", result="Detail fine."), _done("f-g", _at("22:58"))]


@pytest.mark.parametrize("engine,theme,width,height,coarse", [
    ("chromium", "dark", 1100, 750, False), ("webkit", "light", 390, 844, True)])
def test_a_settled_team_folds_behind_its_capsule_unless_its_reader_holds_it(engine, theme, width, height, coarse):
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, width, height, coarse=coarse) as room:
        page = room["page"]
        room["emit"](FOLD + FOLD_ROOT_END)
        _settle(page)
        facts = _map(page, "f-root")
        assert facts["open"] and not facts["capsule"] and facts["team"] == "2 subagents", facts  # Y still works

        # The reader holds the last live helper: its ending does not fold what they read, nor move their focus.
        pick_on_map(page, "f-y")
        assert _plate_is(page, "f-root", "f-y")["focus"] == "f-y"
        room["emit"](FOLD_Y_END)
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"f-y\"]').dataset.finished === '1'")
        _settle(page)
        facts = _map(page, "f-root")
        assert facts["open"] and facts["capsule"] and facts["plate"] == "f-y" and facts["focus"] == "f-y", facts
        capsule = page.locator('.chat-live-card[data-task-id="f-root"] button.task-map-team')
        capsule.click()  # the reader's own gesture folds it
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"f-root\"] .task-map-canvas').hidden")
        assert _map(page, "f-root")["plate"] == ""

        # Read again, the settled tree is its capsule: a compact entry that does not inflate the feed.
        room["rows"][:] = _history(FOLD + FOLD_ROOT_END + FOLD_Y_END)
        room["load"]()
        page.locator('#chat-messages > .chat-live-card[data-task-id="f-root"]').wait_for()
        _settle(page)
        facts = _map(page, "f-root")
        assert facts["capsule"] and not facts["open"] and facts["plate"] == "" and facts["team"] == "2 subagents", facts
        assert facts["box"]["h"] <= 48, facts
        if shot := _evidence(f"task-map/{engine}-{width}-capsule.png"):
            page.locator('#chat-messages > .chat-live-card[data-task-id="f-root"]').screenshot(path=shot)

        # A grandchild that still works keeps its branch in view; once it settles the team folds again.
        room["emit"](GRAND)
        page.wait_for_function("() => (" + MAP + ")('f-root')?.open")
        _settle(page)
        facts = _map(page, "f-root")
        assert facts["team"] == "3 subagents" and "f-g" in facts["drawn"] and not facts["capsule"], facts
        room["emit"](GRAND_END)
        page.wait_for_function("() => (" + MAP + ")('f-root')?.capsule && !(" + MAP + ")('f-root').open")
        # Its capsule opens the whole map.
        capsule = page.locator('.chat-live-card[data-task-id="f-root"] button.task-map-team')
        (capsule.tap if coarse else capsule.click)()
        page.wait_for_function("() => (" + MAP + ")('f-root')?.open")
        _settle(page)
        facts = _map(page, "f-root")
        assert {"f-x", "f-y"} <= set(facts["nodes"]) and facts["plate"] == "", facts


# ---- 4. Quotes into an earlier episode select the member they name ---------------------------------------------------
LINE = "row:1@2026-01-15T19:22:30Z#a1b2c3d4e5f6"
EPISODES = [
    _say("e-one", "Sorting the intake list.", _at("22:20"), suggested_name="Intake list sorted", model="model-bravo-5.5"),
    _kid("e-lead", "e-one", "e-one", "Intake lead", "running", "Splitting the list.", _at("22:21"), model="claude-opus-5-5"),
    _kid("e-g1", "e-lead", "e-one", "Detail checker", "running", "Checking one detail.", _at("22:22"), model="glm-5.3"),
    _kid("e-g1", "e-lead", "e-one", "Detail checker", "progress", "The third detail differs from the list.", _at("22:22:30"),
         model="glm-5.3", row_address=LINE),
    _kid("e-g1", "e-lead", "e-one", "Detail checker", "completed", "Detail checked.", _at("22:23"), model="glm-5.3",
         status="completed", result="Detail checked."),
    _kid("e-lead", "e-one", "e-one", "Intake lead", "completed", "List split.", _at("22:24"), model="claude-opus-5-5",
         status="completed", result="List split."),
    ("chat", {"chat_id": 1, "task_id": "e-one", "role": "system", "system_type": "task_summary", "text": "", "ts": _at("22:25"),
              "status": "completed", "task_terminal_status": "completed",
              "outcome_axes": {"lifecycle": {"status": "completed"}, "execution": {"status": "ok"}},
              "continued_by": {"state": "admitted", "successor_task_id": "e-two"}}),
    _say("e-two", "Continuing with the corrected list.", _at("22:30"), model="model-bravo-5.5"),
]
EPISODE_ONE = '[data-episode-task="e-one"]'


def _reply_from_menu(page, target):
    target.click(button="right")
    page.locator('.chat-row-menu [data-row-action="reply"]').click()
    page.locator(".chat-quote-main").first.wait_for()


@pytest.mark.parametrize("engine,width,height", [("chromium", 1100, 750), ("webkit", 390, 844)])
def test_a_quote_into_an_earlier_episode_selects_the_member_it_names(engine, width, height):
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=width < 500) as room:
        page = room["page"]
        room["emit"](EPISODES)
        _settle(page)
        episode = page.locator(EPISODE_ONE)
        assert episode.evaluate("d => d.tagName === 'DETAILS' && !d.open")
        # A reader quotes the grandchild's line once: the earlier episode (under its successor's Details), its pick and its
        # open card are theirs.
        page.locator('.chat-live-card[data-task-id="e-two"] > [data-live-summary-button] [data-live-toggle]').click()
        episode.locator(":scope > summary").click()
        pick_on_map(page, "e-g1")
        page.locator('.chat-live-card[data-task-id="e-g1"] > .chat-live-summary-button [data-live-disclosure]').click()
        line = page.locator(f'[data-row-address="{LINE}"]')
        line.wait_for()
        _reply_from_menu(page, line)

        # Read again: the episode is closed and the grandchild's timeline was never built. The quote opens the episode,
        # builds that line and selects the grandchild, not the coordinator its walk passed through.
        room["rows"][:] = _history(EPISODES)
        room["load"]()
        _settle(page)
        assert page.locator(f'[data-row-address="{LINE}"]').count() == 0
        assert page.locator(EPISODE_ONE).evaluate("d => !d.open")
        page.locator(".chat-quote-main").first.click()
        page.wait_for_function(f"""() => {{ const line = document.querySelector('[data-row-address="{LINE}"]');
            return Boolean(line && line.getClientRects().length); }}""")
        facts = _plate_is(page, "e-one", "e-g1")
        assert facts["places"]["e-lead"] == "path" and facts["sel"] == "e-g1", facts
        feed = page.evaluate(FEED)
        box = page.locator(f'[data-row-address="{LINE}"]').bounding_box()
        assert feed["t"] <= box["y"] < feed["b"], (feed, box)
        if shot := _evidence(f"task-map/{engine}-{width}-earlier-line.png"):
            page.screenshot(path=shot)

        # A card's quote (`task:`) lands on its member the same way.
        _reply_from_menu(page, page.locator('.chat-live-card[data-task-id="e-g1"] > .chat-live-summary-button [data-live-title]'))
        assert "Detail checker" in page.locator(".chat-quote-main").first.text_content()
        room["load"]()
        _settle(page)
        page.locator(".chat-quote-main").first.click()
        facts = _plate_is(page, "e-one", "e-g1")
        assert facts["places"]["e-lead"] == "path" and page.locator(EPISODE_ONE).evaluate("d => d.open"), facts


# ---- 5. Each member's own Details, through other picks and a late nested-cards setting -------------------------------
def test_each_member_keeps_its_own_details_through_other_picks_and_a_late_setting():
    playwright = _skip_without_smoke()
    held = []
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=_live("r-root")) as room:
        page = room["page"]
        page.route("**/api/ui/preferences", lambda route: held.append(route))
        room["load"]()  # this read of the setting is answered late
        room["emit"](_read_scene()[:4])
        _settle(page)
        expanded = "id => document.querySelector(`.chat-live-card[data-task-id=\"${id}\"]`).dataset.expanded === '1'"
        pick_on_map(page, "r-a")
        assert not page.evaluate(expanded, "r-a")
        page.locator('.chat-live-card[data-task-id="r-a"] > .chat-live-summary-button [data-live-disclosure]').click()
        page.wait_for_function(expanded, arg="r-a")
        pick_on_map(page, "r-b")
        assert not page.evaluate(expanded, "r-b")
        pick_on_map(page, "r-a")
        assert page.evaluate(expanded, "r-a")
        assert held, "the page asks for the nested-cards setting"
        for route in held:
            route.fulfill(content_type="application/json", body=json.dumps({"nested_subagents_expanded": True}))
        page.wait_for_function(expanded, arg="r-b")  # the setting opens the members nobody opened or closed by hand
        assert page.evaluate(expanded, "r-a") and page.evaluate(expanded, "r-c")
        pick_on_map(page, "r-b")
        page.locator('.chat-live-card[data-task-id="r-b"] > .chat-live-summary-button [data-live-disclosure]').click()
        page.wait_for_function(f"id => !({expanded})(id)", arg="r-b")
        pick_on_map(page, "r-a")
        pick_on_map(page, "r-b")
        assert not page.evaluate(expanded, "r-b") and page.evaluate(expanded, "r-a")


# ---- 6. A gesture's flight runs its frames; newcomers above the reader keep the map's height --------------------------
def _atlas():
    frames = [_say("w-root", "Sorting field notes into a short atlas.", _at("22:30"), suggested_name="Field notes atlas",
                   model="model-bravo-5.5", cancelable=True)]
    frames += [_kid(f"l{i}", "w-root", "w-root", f"Lead {'ABC'[i]}", "running", "Splitting.", _at(f"22:31:0{i}"), model=MODELS[i])
               for i in range(3)]
    for j in range(12):
        live = j % 2 == 0
        frames.append(_kid(f"c{j:02d}", "l2", "w-root", f"packet {j:02d}", "running" if live else "completed",
                           "Working." if live else "Done.", _at(f"22:{40 + j // 6:02d}:{(j * 7) % 60:02d}"), model=MODELS[j % 6],
                           **({} if live else {"status": "completed", "result": "Done."})))
    return frames


def _trail():
    frames = [_say("t-root", "Checking hiking directions.", _at("22:48"), suggested_name="Hiking directions", model="model-bravo-5.5"),
              *(_kid(f"t{i}", "t-root", "t-root", f"Trail section {i}", "running", "Looking at the route.", _at(f"22:48:1{i}"),
                     model="glm-5.3") for i in range(2))]
    return frames + [_say(f"w-later-{i}", "Checking a later and unrelated delivery note in full. " * 4, _at(f"22:50:{i:02d}"),
                          model="model-bravo-5.5") for i in range(8)]


# Where the map's root draws: the x of each visible, captioned member of Lead C's team (one per rank); the positions of
# the stem's knot and Lead C's token over `n` frames and the frames still in flight; the map at rest.
MAP_EL = "root => document.querySelector(`.chat-subagents[data-subagents-for=\"${root}\"] > .task-map`)"
RANKS = """root => [...new Set([...(""" + MAP_EL + """)(root).querySelectorAll('.task-map-node[data-id^="c"]:not(.ghost)')]
    .filter((n) => n.querySelector('.task-map-name')?.textContent.trim() && n.checkVisibility())
    .map((n) => Math.round(n.getBoundingClientRect().left)))].sort((a, b) => a - b)"""
FLIGHT = """([root, n]) => new Promise((done) => { const map = (""" + MAP_EL + """)(root), seen = new Set();
    let fly = 0;
    const step = () => { const t = map.querySelector('.task-map-node[data-id="l2"]:not(.ghost)');
        fly += map.querySelector('.fly') ? 1 : 0;
        seen.add(`${map.querySelector('.task-map-knot').getAttribute('cx')}|${t ? t.style.transform : ''}`);
        if (--n > 0) requestAnimationFrame(step); else done({positions: seen.size, fly}); };
    requestAnimationFrame(step); })"""
# Picks `to` in the first frame that still flies, whatever the browser's wait for a stable element.
MID_FLIGHT = """([root, to]) => new Promise((done) => { const map = (""" + MAP_EL + """)(root);
    let wait = 60;
    const step = () => { if (!map.querySelector('.fly') && --wait > 0) { requestAnimationFrame(step); return; }
        const token = map.querySelector(`.task-map-node[data-id="${to}"]:not(.ghost) .task-map-token`);
        const seen = {flying: Boolean(map.querySelector('.fly')), target: token?.closest('.task-map-node').dataset.id || ''};
        token?.click(); done(seen); };
    requestAnimationFrame(step); })"""
MAP_LANDED = """root => { const m = (""" + MAP_EL + """)(root);
    const lead = m.querySelector('.task-map-wire.node[data-k="l:l2"]');
    const d = lead?.getAttribute('d');
    const length = d && !/NaN|Infinity/.test(d) ? lead.getTotalLength() : 0;
    return {moving: m.querySelectorAll('.fly, .ghost').length,
        broken: [...m.querySelectorAll('.task-map-wire')].filter((p) => /NaN/.test(p.getAttribute('d') || 'NaN')).length,
        leadWire: Number.isFinite(length) && length > 0,
        sel: m.querySelector('.task-map-node[aria-pressed="true"]')?.dataset.id || ''}; }"""
ROW_TOP = """id => document.querySelector(`.chat-live-card[data-task-id="${id}"] [data-live-title]`).getBoundingClientRect().top"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_flight_runs_its_frames_and_newcomers_above_the_reader_keep_the_map(engine):
    playwright = _skip_without_smoke()
    state = _live("w-root", "t-root", *(f"w-later-{i}" for i in range(8)))
    with playwright.sync_playwright() as pw, card_room(pw, engine, "dark", 390, 844, coarse=True, state=state) as room:
        page = room["page"]
        room["emit"](_atlas())
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)

        # Lead C's team of twelve takes two ranks exactly at a map 340px wide (LOUPE's lanes and columns sum to 340) and
        # one a pixel narrower: the map lays out in its whole width, and gives the rank back when the width returns.
        pick_on_map(page, "l2")
        _plate_is(page, "w-root", "l2")
        ranks = []
        for w in (340, 339, 340):
            page.evaluate(f"root => {{ ({MAP_EL})(root).style.width = '{w}px'; }}", "w-root")
            _settle(page)
            ranks.append(len(page.evaluate(RANKS, "w-root")))
        assert ranks == [2, 1, 2], ranks
        page.evaluate(f"root => {{ ({MAP_EL})(root).style.width = ''; }}", "w-root")
        _settle(page)

        # A gesture's flight moves the token and the stem through many frames, though the map's height changes and the
        # room's scrollbar lane may change under it; a pick made while it still flies lands whole; reduced motion jumps.
        page.locator('.task-map-node[data-id="w-root"]:not(.ghost) .task-map-token').tap()
        flight = page.evaluate(FLIGHT, ["w-root", 45])
        assert flight["positions"] >= 6 and flight["fly"] >= 6, flight
        page.wait_for_function(f"() => ({MAP_LANDED})('w-root').sel === 'w-root' && !({MAP_LANDED})('w-root').moving")
        page.locator('.task-map-node[data-id="l2"]:not(.ghost) .task-map-token').tap()
        assert page.evaluate(MID_FLIGHT, ["w-root", "w-root"]) == {"flying": True, "target": "w-root"}
        page.wait_for_function(f"() => !({MAP_LANDED})('w-root').moving")
        assert page.evaluate(MAP_LANDED, "w-root") == {"moving": 0, "broken": 0, "leadWire": True, "sel": "w-root"}
        page.emulate_media(reduced_motion="reduce")
        page.locator('.task-map-node[data-id="l2"]:not(.ghost) .task-map-token').tap()
        flight = page.evaluate(FLIGHT, ["w-root", 12])
        assert flight["positions"] <= 2 and not flight["fly"], flight
        assert page.evaluate(MAP_LANDED, "w-root") == {"moving": 0, "broken": 0, "leadWire": True, "sel": "l2"}

        # Read below another root's untouched overview: helpers arriving under it change neither its height nor the read
        # line, and each stays reachable behind the Team door. Back in view, it lays itself out at its next change.
        room["emit"](_trail())
        page.evaluate("""() => document.querySelector('.chat-live-card[data-task-id="w-later-6"] [data-live-title]')
            .scrollIntoView({block: 'center', behavior: 'instant'})""")
        _settle(page)
        facts, line = _map(page, "t-root"), page.evaluate(ROW_TOP, "w-later-6")
        assert facts["canvas"]["b"] <= page.evaluate(FEED)["t"], facts
        for i in range(2, 6):
            room["emit"]([_kid(f"t{i}", "t-root", "t-root", f"Trail section {i}", "running", "Looking at the route.",
                               _at(f"22:52:0{i}"), model="glm-5.3")])
            page.wait_for_function("n => (" + MAP + ")('t-root').team === `${n} subagents`", arg=i + 1)
            _settle(page)
            now = _map(page, "t-root")
            assert now["canvas"]["h"] == facts["canvas"]["h"], (i, now["canvas"], facts["canvas"])
            assert abs(page.evaluate(ROW_TOP, "w-later-6") - line) <= 0.5, i
        assert now["door"] == "Team: 6 subagents", now
        page.evaluate("() => document.querySelector('.chat-live-card[data-task-id=\"t-root\"]').scrollIntoView({block: 'start'})")
        room["emit"]([_kid("t5", "t-root", "t-root", "Trail section 5", "completed", "Route read.", _at("22:53"), model="glm-5.3",
                           status="completed", result="Route read.")])
        page.wait_for_function("() => (" + MAP + ")('t-root').nodes.t5")


# ---- 7. A member's token only picks, and a pick holds the reading place ----------------------------------------------
def _edge_scene():
    frames = [_say(f"k-early-{i}", "An earlier and unrelated delivery note, checked in full. " * 4, _at(f"22:2{i}"),
                   model="model-bravo-5.5") for i in range(6)]
    frames += [_done(f"k-early-{i}", _at(f"22:2{i}:30")) for i in range(6)]
    return frames + [
        _say("k-root", "Comparing two stock exports and their totals.", _at("22:40"),
             suggested_name="Stock exports: two counts compared", model="model-bravo-5.5", cancelable=True),
        _kid("k-a", "k-root", "k-root", READER_A, "running", "Reading the first export.", _at("22:41"), model="kimi-k3.1"),
        _kid("k-b", "k-root", "k-root", "Count reader B", "running", "Reading the second export.", _at("22:41:10"), model="glm-5.3")]


AT_END = "() => { const f = document.querySelector('#chat-messages'); return f.scrollTop + f.clientHeight >= f.scrollHeight - 2; }"
ROW_MENU = "() => Boolean(document.querySelector('.chat-row-menu')?.getClientRects().length)"
# A finger held on `el` for longer than a long press (chat_row_menu.js), then lifted: whether a row menu stood open.
HOLD = """el => new Promise((done) => { const r = el.getBoundingClientRect();
    const ev = (type) => new PointerEvent(type, {pointerType: 'touch', isPrimary: true, pointerId: 41, bubbles: true,
        cancelable: true, composed: true, clientX: r.left + r.width / 2, clientY: r.top + r.height / 2});
    el.dispatchEvent(ev('pointerdown'));
    setTimeout(() => { const open = Boolean(document.querySelector('.chat-row-menu')?.getClientRects().length);
        el.dispatchEvent(ev('pointerup')); done(open); }, 700); })"""


@pytest.mark.parametrize("engine,width,height,coarse", [("chromium", 1100, 750, False), ("webkit", 390, 844, True)])
def test_a_members_token_only_picks_and_the_pick_holds_the_reading_place(engine, width, height, coarse):
    playwright = _skip_without_smoke()
    state = _live("k-root")
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=coarse, state=state) as room:
        page = room["page"]
        room["emit"](_edge_scene())
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="k-root"]')
        token = lambda member: card.locator(f'.task-map-node[data-id="{member}"]:not(.ghost) .task-map-token')  # noqa: E731

        # The root's own token keeps the root's row menu; a member's opens none, by its button, a long press or the
        # menu key, so no Reply or Stop of the root is offered while a member is pointed at.
        for member, opens in (("k-root", True), ("k-b", False)):
            if coarse:
                assert page.evaluate(HOLD, token(member).element_handle()) is opens, member
            else:
                token(member).click(button="right")
                page.wait_for_timeout(400)
                assert page.evaluate(ROW_MENU) is opens, member
            page.keyboard.press("Escape")
            page.wait_for_function(f"() => !({ROW_MENU})()")
            card.locator(f'.task-map-node[data-id="{member}"]:not(.ghost)').focus()
            page.keyboard.press("Shift+F10")
            page.wait_for_timeout(300)
            assert page.evaluate(ROW_MENU) is opens, member
            page.keyboard.press("Escape")
            page.wait_for_function(f"() => !({ROW_MENU})()")

        # At the live edge, a pick keeps the map where it was pressed while the member's card opens under it; a new
        # neighbour does not take it away; ↓ follows the edge again.
        page.locator("#chat-scroll-bottom").evaluate("b => b.classList.contains('visible') && b.click()")
        page.wait_for_function(AT_END)
        _settle(page)
        top = _map(page, "k-root")["canvas"]["t"]
        (token("k-a").tap if coarse else token("k-a").click)()
        facts = _plate_is(page, "k-root", "k-a")
        assert abs(facts["canvas"]["t"] - top) <= 2, (top, facts["canvas"])
        room["emit"]([_say("k-next", "A later and unrelated delivery note.", _at("22:58"), model="model-bravo-5.5")])
        page.locator('.chat-live-card[data-task-id="k-next"]').wait_for(state="attached")
        _settle(page)
        assert abs(_map(page, "k-root")["canvas"]["t"] - top) <= 2 and not page.evaluate(AT_END)
        page.locator("#chat-scroll-bottom").click()
        page.wait_for_function(AT_END)
        room["emit"]([_say("k-last", "One more unrelated delivery note, read in full. " * 3, _at("22:59"), model="model-bravo-5.5")])
        page.locator('.chat-live-card[data-task-id="k-last"]').wait_for(state="attached")
        _settle(page)
        assert page.evaluate(AT_END)


# The rows that answer a finger (the hold's sink and the swipe's pull are written on the row, chat_row_menu.js) and the
# presses that reach the page around the feed, as an open popup hears them to close.
WATCH = """() => { window.finger = {rows: [], presses: []};
    new MutationObserver((all) => all.forEach((m) => finger.rows.push(m.target.dataset.taskId))).observe(
        document.querySelector('#chat-messages'), {subtree: true, attributeFilter: ['data-row-swipe', 'data-row-press']});
    document.addEventListener('pointerdown', (e) => finger.presses.push(e.target.closest('[data-kind]')?.dataset.id || '')); }"""
ANSWERED = """() => ({rows: [...new Set(finger.rows.splice(0))], menu: Boolean(document.querySelector('.chat-row-menu')),
    quote: document.querySelector('#chat-input-reply')?.textContent || ''})"""


def test_a_finger_on_a_member_never_answers_for_its_root():
    """A phone's real finger, pulled left past the reply point from a member's token or held on it, quotes nothing, moves
    no card and opens no menu; the page hears its press like any other and a tap still picks. The same pull on the root and
    on its neighbour quotes each of them."""
    playwright = _skip_without_smoke()
    state = _live("k-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 390, 844, coarse=True, state=state) as room:
        page = room["page"]
        room["emit"](_edge_scene())
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        page.evaluate(WATCH)

        def finger(target, hold_ms=40, move=None):
            target.scroll_into_view_if_needed()
            _settle(page)
            box = target.bounding_box()
            touch(page, box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, hold_ms, move)
            page.wait_for_timeout(400)   # a pulled row is back at rest (chat_row_swipe.js)
            return page.evaluate(ANSWERED)

        left, member = (-110, 0), page.locator('.task-map-node[data-id="k-b"]:not(.ghost) .task-map-token')
        for gesture in ({"move": left}, {"hold_ms": 700}):
            assert finger(member, **gesture) == {"rows": [], "menu": False, "quote": ""}, gesture
        assert page.evaluate("() => finger.presses") == ["k-b", "k-b"]
        member.tap()
        assert _plate_is(page, "k-root", "k-b")["sel"] == "k-b"
        for row, words in (("k-root", "Stock exports: two counts compared"), ("k-early-5", "An earlier and unrelated delivery note")):
            title = page.locator(f'#chat-messages > .chat-live-card[data-task-id="{row}"] > .chat-live-summary-button [data-live-title]')
            answer = finger(title, move=left)
            assert answer["rows"] == [row] and words in answer["quote"], answer


# ---- 8. Focus follows a pick whose old token becomes a bead, and never takes the words selected meanwhile --------------
def test_focus_follows_a_keyboard_pick_when_its_old_token_becomes_a_bead():
    playwright = _skip_without_smoke()
    state = _live("m-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 390, 844, state=state) as room:
        page = room["page"]
        room["emit"](_team())
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        pick_on_map(page, "h07")
        _plate_is(page, "m-root", "h07")
        page.locator('.task-map-node[data-id="h07"]:not(.ghost)').focus()
        page.keyboard.press("ArrowDown")
        facts = _plate_is(page, "m-root", "h08")
        assert "h07" not in facts["nodes"], facts            # its token left the map: the case the handover answers
        assert facts["sel"] == "h08" and facts["focus"] == "h08", facts
        page.keyboard.press("ArrowDown")
        facts = _plate_is(page, "m-root", "h09")
        assert facts["focus"] == "h09", facts


# Whether `root`'s map still flies (its lit path not yet drawn) and the words selected now.
HELD = """root => ({flying: parseFloat((""" + MAP_EL + """)(root).querySelector('.task-map-trace').style.strokeDashoffset) > 0,
    words: getSelection().toString()})"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_words_selected_while_the_map_moves_to_a_pick_stay_selected_when_it_lands(engine):
    """The keyboard lands on a pointer's pick; but words its reader drags over in the picked card before the map has
    landed leave the keyboard on the page, and the landing takes it to no token: a focus moved there clears them in
    WebKit. The page's clock holds the map's motion while the pointer drags, so the drag comes first on any machine."""
    playwright = _skip_without_smoke()
    state = _live("k-root")
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](_edge_scene())
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        token = lambda member: page.locator(f'.task-map-node[data-id="{member}"]:not(.ghost) .task-map-token')  # noqa: E731
        token("k-b").click()
        assert _plate_is(page, "k-root", "k-b")["focus"] == "k-b"
        page.clock.pause_at(page.evaluate("() => Date.now()"))
        token("k-a").click()
        title = page.locator('.chat-live-card.subagent[data-task-id="k-a"][data-map-place="plate"] > .chat-live-summary-button '
                             '[data-live-title]')
        box = title.bounding_box()
        page.mouse.move(box["x"] + 4, box["y"] + box["height"] / 2)
        page.mouse.down()
        page.mouse.move(box["x"] + min(90, box["width"] - 4), box["y"] + box["height"] / 2, steps=8)
        page.mouse.up()
        held = page.evaluate(HELD, "k-root")
        assert held["flying"] and held["words"], held
        page.clock.run_for(3000)   # past the motion's end and its guard (runMotion)
        page.clock.resume()
        facts = _plate_is(page, "k-root", "k-a")
        seen = [facts["sel"], facts["focus"], page.evaluate("() => getSelection().toString()")]
        assert seen == ["k-a", "", held["words"]], (seen, held)


# ---- 9. A late parent takes in the grandchild its reader reads ---------------------------------------------------------
LATE = [_say("p-root", "Sorting the intake list.", _at("22:20"), suggested_name="Intake list sorted", model="model-bravo-5.5",
              cancelable=True),
        _say("p-lead", "Splitting the list.", _at("22:21"), model="claude-opus-5-5"),   # its lineage not known yet
        _kid("p-g", "p-lead", "p-root", "Detail checker", "running", "Checking one detail.", _at("22:22"), model="glm-5.3")]
LINEAGE = [_kid("p-lead", "p-root", "p-root", "Intake lead", "running", "Splitting the list.", _at("22:23"),
                model="claude-opus-5-5")]


def test_a_late_parent_takes_in_the_read_grandchild_and_its_map_keeps_it():
    playwright = _skip_without_smoke()
    state = _live("p-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](LATE)
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        assert page.locator('#chat-messages > .chat-live-card[data-task-id="p-lead"]').count() == 1
        pick_on_map(page, "p-g")
        facts = _plate_is(page, "p-lead", "p-g")
        assert facts["sel"] == "p-g" and facts["focus"] == "p-g", facts
        # The coordinator's lineage arrives in the background: its card moves under its root, whose map now reads the
        # grandchild its reader picked, the coordinator on its path, and the keyboard its token had; the coordinator's
        # own map is gone.
        room["emit"](LINEAGE)
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"p-lead\"]')"
                               ".parentElement.dataset.subagentsFor === 'p-root'")
        facts = _plate_is(page, "p-root", "p-g")
        assert facts["sel"] == "p-g" and facts["places"]["p-lead"] == "path" and facts["focus"] == "p-g", facts
        assert page.locator('.chat-subagents[data-map][data-subagents-for="p-lead"]').count() == 0


# ---- 10. The map's own words follow the language; names stay their authors'; a hidden change is drawn when shown -----
WORDS = [_say("l-root", "Checking two settings exports.", _at("22:40"), suggested_name="Two settings exports",
              model="model-bravo-5.5", cancelable=True),
         _kid("l-a", "l-root", "l-root", "Settings", "running", "Reading the first export.", _at("22:41"), model="kimi-k3.1"),
         _kid("l-b", "l-root", "l-root", "Survey ledger reader", "running", "Reading the second export.", _at("22:41:10"),
              model="claude-opus-5-5", executor_route="claude=claude-opus-5-5")]
RU = {"language": "ru", "english": False, "revision": 7, "entries": {
    "code:task.map.team": {"text": "Команда"}, "code:task.map.label": {"text": "Карта субагентов"},
    "Settings": {"text": "Настройки"}, "{n} unconfirmed": {"text": "не подтверждены: {n}"}}}


def test_the_maps_words_follow_the_language_and_a_hidden_change_is_drawn_once_shown():
    playwright = _skip_without_smoke()
    state = _live("l-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](WORDS)
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        pick_on_map(page, "l-a")
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="l-root"]')
        card.locator(".task-map-door").click()
        menu = page.locator(".task-map-list")
        menu.wait_for()
        # A row says its member's state, executor and model; its name is its author's, never chrome to translate.
        assert menu.get_attribute("data-i18n-authored") is not None
        assert "Claude Code" in menu.locator('.task-map-row[data-id="l-b"] .task-map-row-line').text_content()
        page.evaluate("async (p) => (await import('/static/modules/i18n.js')).applyPayload(p)", RU)
        page.wait_for_function("() => document.querySelector('.task-map-door')?.textContent.includes('Команда')")
        assert menu.locator('.task-map-row[data-id="l-a"] .task-map-row-name').text_content() == "Settings"
        # A state's count reads as its language words it, its number where the phrase puts it.
        page.wait_for_function("() => document.querySelector('.task-map-groups')?.innerText.includes('не подтверждены: 2')",
                               timeout=5000)
        misses = page.evaluate("async () => (await import('/static/modules/i18n.js')).pendingMisses()")
        assert not any("Survey ledger reader" in m or m == "Settings" for m in misses), misses
        page.keyboard.press("Escape")
        menu.wait_for(state="detached")
        facts = _map(page, "l-root")
        assert facts["sel"] == "l-a" and facts["plate"] == "l-a", facts          # said again, nothing picked anew
        assert card.locator(".task-map-canvas").get_attribute("aria-label") == "Карта субагентов"

        # A helper arrives while the room is hidden (another page): shown again, the map draws it.
        page.evaluate("() => { document.querySelector('#content').style.display = 'none'; }")
        room["emit"]([_kid("l-c", "l-root", "l-root", "Late ledger reader", "running", "Starting.", _at("22:42"), model="glm-5.3")])
        page.wait_for_function("() => (" + MAP + ")('l-root').team.includes('3')")
        _settle(page)
        page.evaluate("() => { document.querySelector('#content').style.display = ''; }")
        page.wait_for_function("() => (" + MAP + ")('l-root').drawn.includes('l-c')", timeout=5000)
        assert _map(page, "l-root")["plate"] == "l-a"


# ---- 11. A depth-ten member read on a phone keeps the reading width of its root ----------------------------------------
DEEP_ROLE = "accessibility-and-localization-reviewer"
DEEP_URL = "https://example.com/" + "nested-segment-without-breaks-" * 18 + "final"


def _deep():
    frames, parent = [_say("d-root", "Root task started.", _at("22:10"), suggested_name="Deep nested layout regression",
                           model="model-bravo-5.5", cancelable=True)], "d-root"
    for depth in range(1, 11):
        cid = f"d-{depth:02d}"
        frames.append(_kid(cid, parent, "d-root", DEEP_ROLE if depth == 1 else "pty-tests", "completed",
                           f"Depth {depth} subagent completed", _at(f"22:11:{depth:02d}"), model="google/gemini-3.6-flash",
                           status="completed", result=f"Depth {depth} complete. Full evidence: {DEEP_URL}"))
        parent = cid
    return frames


# The same boxes the depth contract measures (tests/test_ui_smoke_playwright.py): the feed's usable width, the root card
# and the deepest card, here the member read under the map; and every drawn part of the map against the map's own box.
DEPTH = """() => {
    const feed = document.querySelector('#chat-messages'), fs = getComputedStyle(feed);
    const r = (el) => { const b = el.getBoundingClientRect(); return {l: b.left, r: b.right, w: b.width}; };
    const root = feed.querySelector(':scope > .chat-live-card[data-task-id="d-root"]');
    const deep = feed.querySelector('.chat-live-card[data-task-id="d-10"]');
    const box = root.querySelector('.chat-subagents[data-map] > .task-map');
    const title = deep.querySelector(':scope > .chat-live-summary-button [data-live-title]');
    const out = [...box.querySelectorAll('.task-map-els > *, .task-map-canvas > :not(.task-map-wires)')].filter((el) => el.getClientRects().length)
        .map((el) => [el.className.baseVal ?? el.className, r(el)]).filter(([, b]) => b.l < r(box).l - 0.5 || b.r > r(box).r + 0.5);
    return {messageWidth: feed.clientWidth - parseFloat(fs.paddingInlineStart || '0') - parseFloat(fs.paddingInlineEnd || '0'),
        root: r(root), deep: r(deep), map: r(box), title: r(title), titleCut: title.scrollWidth > title.clientWidth + 1,
        place: deep.dataset.mapPlace,
        rootWidth: root.getBoundingClientRect().width, deepestWidth: deep.getBoundingClientRect().width,
        overflow: deep.scrollWidth - deep.clientWidth, out,
        seen: [...box.querySelectorAll('.task-map-node:not(.ghost)')].map((n) => n.dataset.id),
        fold: box.querySelector('.task-map-fold')?.getAttribute('aria-label') || ''};
}"""


@pytest.mark.parametrize("engine,width,height", [("chromium", 320, 700), ("webkit", 390, 844)])
def test_a_depth_ten_member_read_on_a_phone_keeps_its_roots_reading_width(engine, width, height):
    playwright = _skip_without_smoke()
    state = _live("d-root")
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=True, state=state) as room:
        page = room["page"]
        room["emit"](_deep())
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        pick_on_map(page, "d-10")
        _plate_is(page, "d-root", "d-10")
        facts = page.evaluate(DEPTH)
        print("DEPTH", engine, width, json.dumps(facts))
        assert facts["place"] == "plate", facts
        # The depth contract, unchanged: the root reads at the feed's width and the tenth level keeps all but 40px of it.
        assert facts["rootWidth"] >= facts["messageWidth"] * 0.95, facts
        assert facts["rootWidth"] - facts["deepestWidth"] <= 40, facts
        assert facts["overflow"] <= 1 and not facts["titleCut"], facts
        # The map holds the tenth generation and its trunk inside its own box: the pick is drawn, never past the edge.
        assert "d-10" in facts["seen"] and not facts["out"], facts


def _at_rest(page, root):
    """The map of `root` once a pick's flight has landed (whatever it landed on)."""
    page.wait_for_function("root => !document.querySelector(`.chat-subagents[data-subagents-for=\"${root}\"] .task-map :is(.fly, .ghost)`)",
                           arg=root)
    page.wait_for_timeout(300)
    _settle(page)
    return _map(page, root)


# ---- 12. Every mark is its card's own; "+N", "…" and the Team door answer where drawn and close their own list ---------
# Each drawn token's mark and each bead against its card's chip (status_mark.js paints them all), and whatever else on the
# map would paint a state of its own.
MARKS = """root => {
    const map = (""" + MAP_EL + """)(root);
    const chip = (id) => { const p = document.querySelector(`.chat-live-card[data-task-id="${id}"] > .chat-live-summary-button [data-live-phase]`);
        const m = p?.querySelector(':scope > .status-mark');
        return p && !p.hidden && m && !m.hidden ? `${m.dataset.shape}/${m.dataset.hue}` : ''; };
    const wrong = [];
    for (const n of map.querySelectorAll('.task-map-node:not(.ghost)')) {
        const m = n.querySelector('.task-map-token > .task-map-badge > .status-mark'), own = m ? `${m.dataset.shape}/${m.dataset.hue}` : '';
        if (own !== chip(n.dataset.id)) wrong.push([n.dataset.id, own, chip(n.dataset.id)]);
    }
    const beads = [...map.querySelectorAll('.task-map-bead:not(.ghost)')];
    for (const b of beads) {
        const own = `${b.dataset.shape}/${b.dataset.hue}`, card = chip(b.dataset.id) || 'none/ink';
        if (own !== card || b.hidden || !b.getClientRects().length) wrong.push([b.dataset.id, own, card]);
    }
    const stray = [...map.querySelectorAll('[data-shape], [data-hue]')].filter((el) => !el.matches('.status-mark, .task-map-bead'));
    return {beads: beads.length, off: [...wrong.slice(0, 4), ...stray.slice(0, 4).map((el) => el.className)]};
}"""
# Each "+N" and "…" drawn, and what a press at its centre meets.
TARGETS = """root => [...(""" + MAP_EL + """)(root).querySelectorAll('.task-map-more:not(.ghost), .task-map-fold:not(.ghost)')]
    .filter((el) => el.getClientRects().length).map((el) => { const r = el.getBoundingClientRect();
        const x = r.left + r.width / 2, y = r.top + r.height / 2, at = document.elementFromPoint(x, y);
        return {k: el.dataset.k, x, y, mine: Boolean(at) && (at === el || el.contains(at)),
            at: at ? `${at.tagName}.${at.className?.baseVal ?? at.className}` : ''}; })"""
# The first bead drawn of members `ids`: its member and where a pointer meets it; and the words the map's tag says now.
BEAD = """([root, ids]) => { const b = [...(""" + MAP_EL + """)(root).querySelectorAll('.task-map-bead:not(.ghost)')]
    .find((el) => ids.includes(el.dataset.id)), r = b?.getBoundingClientRect();
    return b ? {id: b.dataset.id, x: r.left + r.width / 2, y: r.top + r.height / 2} : null; }"""
TAG = """root => { const t = (""" + MAP_EL + """)(root).querySelector('.task-map-tag'); return t.hidden ? '' : t.textContent; }"""
# Picks `to` and, in the first frame its flight leaves something behind: what leaves, what of it a pointer still hits,
# and whether a press on a leaving "+N" or "…" still opens a list.
LEAVING = """([root, to]) => new Promise((done) => { const map = (""" + MAP_EL + """)(root);
    map.querySelector(`.task-map-node[data-id="${to}"]:not(.ghost) .task-map-token`).click();
    let wait = 60;
    const step = () => { const ghosts = [...map.querySelectorAll('.task-map-els > .ghost')];
        if (!ghosts.length && --wait > 0) { requestAnimationFrame(step); return; }
        const hit = ghosts.filter((g) => getComputedStyle(g).pointerEvents !== 'none').map((g) => g.dataset.kind);
        ghosts.find((g) => g.matches('.task-map-more, .task-map-fold'))?.click();
        done({kinds: [...new Set(ghosts.map((g) => g.dataset.kind))].sort(), hit,
              list: Boolean(document.querySelector('.task-map-list'))}); };
    requestAnimationFrame(step); })"""
# In system colours: whether every filled bead is drawn in the text colour, and whether the member read is marked.
FORCED = """root => { const map = (""" + MAP_EL + """)(root), probe = document.createElement('span');
    probe.style.color = 'CanvasText'; document.body.append(probe);
    const ink = getComputedStyle(probe).color; probe.remove();
    const beads = [...map.querySelectorAll('.task-map-bead:not(.ghost)')].filter((b) => b.dataset.shape !== 'ring');
    const name = map.querySelector('.task-map-node[aria-pressed="true"] .task-map-name');
    return {fills: [...new Set(beads.map((b) => getComputedStyle(b).backgroundColor === ink))],
        underline: Boolean(name) && getComputedStyle(name).textDecorationLine.includes('underline')}; }"""


def test_every_mark_is_its_cards_and_a_lists_own_button_closes_it():
    playwright = _skip_without_smoke()
    state = _live("m-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "dark", 1100, 900, state=state) as room:
        page = room["page"]
        room["emit"](_team())
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="m-root"]')
        menu, door = page.locator(".task-map-list"), card.locator(".task-map-door")
        marks = page.evaluate(MARKS, "m-root")
        seen = {"marks": marks["off"]}
        page.evaluate(f"root => ({MAP_EL})(root).scrollIntoView({{block: 'center'}})", "m-root")
        _settle(page)
        targets = page.evaluate(TARGETS, "m-root")
        assert targets and marks["beads"], (targets, marks)
        seen["targets"] = [t for t in targets if not t["mine"]]
        # A bead under the pointer names its member in the tag, which says that member's present state when it ends.
        bead = page.evaluate(BEAD, ["m-root", ["g00", "g01", "g02", "g03"]])   # working members of Lead C (_team)
        page.mouse.move(bead["x"], bead["y"])
        page.wait_for_function(f"root => ({TAG})(root).startsWith('packet')", arg="m-root")
        told = page.evaluate(TAG, "m-root")
        room["emit"]([_kid(bead["id"], "h02", "m-root", f"packet {bead['id'][1:]}", "completed", "Checked.", _at("22:58"),
                           model="claude-opus-5-5", executor_route="claude=claude-opus-5-5", status="completed", result="Checked."),
                      _done(bead["id"], _at("22:58"))])
        _settle(page)
        seen["tag"] = [page.evaluate(TAG, "m-root") != told, page.evaluate(TAG, "m-root").split(" · ")[0] == told.split(" · ")[0]]
        # A number opens its team's list where it is pressed, picking nobody; pressed again, it closes the list.
        page.mouse.click(targets[0]["x"], targets[0]["y"])
        page.wait_for_timeout(300)
        seen["number"] = [menu.count(), _map(page, "m-root")["sel"]]
        page.mouse.click(targets[0]["x"], targets[0]["y"])
        page.wait_for_timeout(300)
        seen["number"] += [menu.count(), _map(page, "m-root")["sel"]]
        door.click()
        menu.wait_for()
        seen["door"] = [door.get_attribute("aria-expanded")]
        door.click()
        page.wait_for_timeout(300)
        seen["door"] += [menu.count(), door.get_attribute("aria-expanded")]
        # Lead C's pick leaves the overview's "+N" behind as it fades: nothing leaving is hit or acts, so a member landing
        # where it stood takes the press.
        leaving = page.evaluate(LEAVING, ["m-root", "h02"])
        seen["leaving"] = ["more" in leaving["kinds"], leaving["hit"], leaving["list"]]
        _plate_is(page, "m-root", "h02")
        seen["lead"] = page.evaluate(MARKS, "m-root")["off"]
        page.emulate_media(forced_colors="active")
        _settle(page)
        seen["forced"] = page.evaluate(FORCED, "m-root")
        assert seen == {"marks": [], "targets": [], "tag": [True, True], "number": [1, "m-root", 0, "m-root"], "door": ["true", 0, "false"],
                        "leaving": [True, [], False], "lead": [], "forced": {"fills": [True], "underline": True}}, seen


# ---- 13. A press or a key goes on from the reader's pick; arrivals are named under the token they stand on -------------
PIPS = """root => [...(""" + MAP_EL + """)(root).querySelectorAll('.task-map-pip')].map((p) => p.getAttribute('aria-label'))"""


def test_a_press_or_a_key_goes_on_from_the_pick_and_arrivals_name_their_token():
    playwright = _skip_without_smoke()
    state = _live("k-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](_edge_scene())
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="k-root"]')
        token = lambda member: card.locator(f'.task-map-node[data-id="{member}"]:not(.ghost) .task-map-token')  # noqa: E731
        # At the live edge, a press on the root's token, already the one read, holds the reading place as any pick does.
        page.locator("#chat-scroll-bottom").evaluate("b => b.classList.contains('visible') && b.click()")
        page.wait_for_function(AT_END)
        _settle(page)
        top = _map(page, "k-root")["canvas"]["t"]
        token("k-root").click()
        room["emit"]([_say("k-next", "A later and unrelated delivery note.", _at("22:58"), model="model-bravo-5.5")])
        page.locator('.chat-live-card[data-task-id="k-next"]').wait_for(state="attached")
        _settle(page)
        seen = {"held": [abs(_map(page, "k-root")["canvas"]["t"] - top) <= 2, page.evaluate(AT_END)]}
        # Two quick keys: the second goes on from the pick the first made, while it still flies.
        card.locator('.task-map-node[data-id="k-root"]:not(.ghost)').focus()
        page.keyboard.press("ArrowRight")
        page.keyboard.press("ArrowDown")
        facts = _at_rest(page, "k-root")
        seen["keys"] = [facts["sel"], facts["focus"]]
        # A child and then a grandchild arrive under the member read: the count on its token names that member, and the
        # token itself still picks it.
        pick_on_map(page, "k-b")
        _plate_is(page, "k-root", "k-b")
        room["emit"]([_kid("k-b1", "k-b", "k-root", "Row checker", "running", "Checking the rows.", _at("22:59"), model="glm-5.3")])
        page.wait_for_function("() => (" + MAP + ")('k-root').team === '3 subagents'")
        room["emit"]([_kid("k-b1x", "k-b1", "k-root", "Cell checker", "running", "Checking one cell.", _at("22:59:30"),
                           model="glm-5.3")])
        page.wait_for_function("() => (" + MAP + ")('k-root').team === '4 subagents'")
        _settle(page)
        seen["pips"] = page.evaluate(PIPS, "k-root")
        token("k-b").click()
        facts = _at_rest(page, "k-root")
        seen["token"] = [facts["sel"], facts["plate"]]
        # That press is a pick like any other: the member read now leads a team of its own (one helper, so no Team door),
        # which the map draws.
        seen["team"] = [facts["door"], "k-b1" in facts["nodes"]]
        assert seen == {"held": [True, False], "keys": ["k-b", "k-b"], "pips": ["2 new under Count reader B"],
                        "token": ["k-b", "k-b"], "team": ["", True]}, seen


# ---- 14. Back to reading after a later pick, or after its page was let go, shows again the line left ------------------
# Puts the line of `id` that says `words` just under the room's bar, where its reader reads it.
UNDER_BAR = """([id, words]) => { const f = document.querySelector('#chat-messages'), bar = document.querySelector('#page-chat .chat-page-header');
    const top = Math.max(f.getBoundingClientRect().top, bar ? bar.getBoundingClientRect().bottom : 0);
    const line = [...document.querySelectorAll(`.chat-live-card[data-task-id="${id}"] > .chat-live-timeline .chat-live-line`)]
        .find((l) => l.textContent.includes(words));
    f.scrollTop += line.getBoundingClientRect().top - top - 2; }"""
# The lines of `id` its reader sees (inside the feed below the bar and inside the card's own scrolling notes): their
# words and where they stand.
LINES = """id => { const f = document.querySelector('#chat-messages').getBoundingClientRect();
    const bar = document.querySelector('#page-chat .chat-page-header');
    const box = document.querySelector(`.chat-live-card[data-task-id="${id}"] > .chat-live-timeline`);
    if (!box || !box.getClientRects().length) return {};
    const clip = box.getBoundingClientRect(), top = Math.max(f.top, bar ? bar.getBoundingClientRect().bottom : 0, clip.top);
    return Object.fromEntries([...box.querySelectorAll('.chat-live-line')].filter((l) => l.getClientRects().length)
        .map((l) => [(l.querySelector('.chat-live-line-body') || l).textContent.trim().slice(0, 40), l.getBoundingClientRect()])
        .filter(([, r]) => r.bottom > top && r.top < Math.min(f.bottom, clip.bottom)).map(([k, r]) => [k, Math.round(r.top)])); }"""
EXPANDED = "id => document.querySelector(`.chat-live-card[data-task-id=\"${id}\"]`)?.dataset.expanded === '1'"


def _words(hour, minute):
    """Eight later words of the room, from `hour`:`minute` on."""
    return [{"chat_id": 1, "role": "user" if i % 2 == 0 else "assistant", "ts": _at(f"{hour}:{minute + i:02d}"),
             "text": f"A later word about something else, number {i}. " * 5} for i in range(8)]


def _team_rows():
    """The read team as a page around it holds it, the room's words after it: its members settled (a settled member's
    card leaves with the page that drew it), its root still at work; each row with its own id."""
    frames = [f for f in _read_scene() if not f[1]["task_id"].startswith("r-later")]
    frames += [_done(cid, _at("22:49")) for cid in ("r-a", "r-b", "r-c")]
    return [{**row, "history_id": f"rh-{i:02d}"} for i, row in enumerate(_history(frames) + _words(22, 50))]


def _work_rows(task, minute):
    """Another work's page from 23:`minute`: its card, then later words of the room below it."""
    frames = [_say(task, f"Checking an unrelated delivery note, part {i}. " * 6, _at(f"23:{minute:02d}:{i:02d}"),
                   model="model-bravo-5.5") for i in range(8)]
    return [{**row, "history_id": f"rh-{task}-{i:02d}"} for i, row in enumerate(_history(frames) + _words(23, minute + 1))]


def _reads_a_line(page):
    """The reader reads A's notes, one of its middle lines just under the bar: the lines they see, where they stand."""
    pick_on_map(page, "r-a")
    if not page.evaluate(EXPANDED, "r-a"):
        page.locator('.chat-live-card[data-task-id="r-a"] > .chat-live-summary-button [data-live-disclosure]').click()
        page.wait_for_function(EXPANDED, arg="r-a")
    page.evaluate(UNDER_BAR, ["r-a", "Row block 3"])
    _settle(page)
    return page.evaluate(LINES, "r-a")


def _to_work(page, room, task, rows=None):
    """From the room's work list to `task`; a work its pages do not hold is read around it (`rows`)."""
    if rows is not None:
        room["rows"][:] = rows
    page.locator("#page-chat .rw-trigger").click()
    page.locator(f'#page-chat .rw-row[data-id="{task}"] .rw-main').click()
    page.locator(f'#chat-messages > .chat-live-card[data-task-id="{task}"]').wait_for()
    page.locator("#page-chat .rw-back").wait_for()


def _back_to(page, lines):
    """Back: the member read again under the map, and the line left just under the bar seen there again, every line
    seen then and now where it stood."""
    page.locator("#page-chat .rw-back").click()
    page.wait_for_function("() => document.querySelector('#page-chat .rw-back').hidden", timeout=6000)
    facts = _at_rest(page, "r-root")
    now = page.evaluate(LINES, "r-a")
    left = next((k for k in lines if k.startswith("Row block 3")), None)
    return [facts["plate"], left in now and all(abs(now[k] - lines[k]) <= 4 for k in lines.keys() & now.keys())], now


def test_back_to_reading_shows_again_the_line_its_reader_left():
    playwright = _skip_without_smoke()
    state = _live("r-root", "r-near", "r-far")
    team, near = _team_rows(), _work_rows("r-near", 0)
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, rows=near, state=state) as room:
        page = room["page"]
        page.locator('#chat-messages > .chat-live-card[data-task-id="r-near"]').wait_for()
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        _to_work(page, room, "r-root", team)  # the team, read around its root: a page of the reader's chain
        lines, seen = _reads_a_line(page), {}
        # To a work already drawn (the room's present); B is picked on the map up there; Back.
        _to_work(page, room, "r-near", team)
        pick_on_map(page, "r-b")
        _plate_is(page, "r-root", "r-b")
        seen["same page"], after = _back_to(page, lines)
        # To a work no page holds, read around it; the team ends meanwhile, and as the reader reads on below that work
        # the team's page, off the screen now, is let go with every card of it. Back reads that page again and the map,
        # drawn anew, shows the member whose line it was, its notes open at that line.
        lines = _reads_a_line(page)
        _to_work(page, room, "r-far", _work_rows("r-far", 30))
        room["emit"]([_done("r-root", _at("23:29"))])
        room["state"].update(_live("r-near", "r-far"))
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(room["state"]))
        page.mouse.move(550, 400)
        for _ in range(3):
            page.mouse.wheel(0, 200)
            page.wait_for_timeout(300)
        gone = "() => !document.querySelector('.chat-live-card:is([data-task-id=\"r-a\"], [data-task-id=\"r-root\"])')"
        for _ in range(20):
            if page.evaluate(gone):
                break
            page.wait_for_timeout(150)
        seen["let go"] = page.evaluate(gone)
        room["rows"][:] = team + [{**row, "history_id": "rh-end"} for row in _history([_done("r-root", _at("23:29"))])]
        seen["read again"], again = _back_to(page, lines)
        assert seen == {"same page": ["r-a", True], "let go": True, "read again": ["r-a", True]}, (seen, lines, after, again)


# A helper's line read, then another work; meanwhile the root moves to a Project (its binding in the census only, as a
# page read again holds no row of the move). Back lands on the portal, seen under the bar, and opens, picks or reads
# nothing it holds: the helper's card, its map place and its task detail are its room's.
PORTAL_ALPHA = {"task_bindings": {"r-root": {"project_id": "alpha", "chat_id": 7}},
                "projects": [{"id": "alpha", "name": "Project Alpha", "chat_id": 7}]}
UNDER_MOVED = """() => { window.openings = []; new MutationObserver((all) => all.forEach((m) => {
        if (m.target.closest('.chat-live-card[data-task-id="r-root"] .chat-subagents')) openings.push(
            `${m.target.dataset.taskId || m.target.tagName} ${m.attributeName}=${m.target.getAttribute(m.attributeName)}`); }))
    .observe(document.querySelector('#chat-messages'), {subtree: true, attributes: true,
        attributeFilter: ['data-expanded', 'open', 'data-map-place']}); }"""
AT_PORTAL = """() => { const f = document.querySelector('#chat-messages').getBoundingClientRect();
    const bar = document.querySelector('#page-chat .chat-page-header'), card = document.querySelector('.chat-live-card[data-task-id="r-root"]');
    const p = card.getBoundingClientRect();
    return {portal: card.dataset.portal === '1',
        seen: p.top >= Math.max(f.top, bar ? bar.getBoundingClientRect().bottom : 0) - 2 && p.bottom <= f.bottom,
        said: [...document.querySelectorAll('#page-chat .rw-sr')].map((n) => n.textContent).filter(Boolean)}; }"""


@pytest.mark.parametrize("left", ["same page", "let go"])
def test_back_to_a_helpers_line_whose_root_moved_to_a_project_lands_on_its_portal_shut(left):
    playwright = _skip_without_smoke()
    state = _live("r-root", "r-near", "r-far")
    team = _team_rows()
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, rows=_work_rows("r-near", 0),
                                                       state=state) as room:
        page, reads = room["page"], []
        page.on("request", lambda r: reads.append(urlparse(r.url).path) if "/api/tasks/" in r.url else None)
        page.locator('#chat-messages > .chat-live-card[data-task-id="r-near"]').wait_for()
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        _to_work(page, room, "r-root", team)
        _reads_a_line(page)
        moved = {**_live("r-near", "r-far"), **PORTAL_ALPHA}
        if left == "same page":
            _to_work(page, room, "r-near", team)
        else:   # the team ends, and its page, off the screen, is let go with every card of it
            _to_work(page, room, "r-far", _work_rows("r-far", 30))
            room["emit"]([_done("r-root", _at("23:29"))])
        room["state"].clear()
        room["state"].update(moved)
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(moved))
        if left == "let go":
            page.mouse.move(550, 400)
            for _ in range(3):
                page.mouse.wheel(0, 200)
                page.wait_for_timeout(300)
            page.wait_for_function("() => !document.querySelector('.chat-live-card[data-task-id=\"r-root\"]')")
            room["rows"][:] = team + [{**row, "history_id": "rh-end"} for row in _history([_done("r-root", _at("23:29"))])]
        _settle(page)
        page.evaluate(UNDER_MOVED)
        del reads[:]
        page.locator("#page-chat .rw-back").click()
        page.wait_for_function("() => document.querySelector('#page-chat .rw-back').hidden", timeout=6000)
        page.wait_for_timeout(600)
        _settle(page)
        seen = {**page.evaluate(AT_PORTAL), "openings": page.evaluate("() => openings"), "reads": reads}
        if shot := _evidence(f"task-map/back-to-a-moved-root-{left.replace(' ', '-')}.png"):
            page.screenshot(path=shot)
        assert seen == {"portal": True, "seen": True, "said": ["Returned to the nearest loaded place."],
                        "openings": [], "reads": []}, seen


# A helper's line read; the work goes on in a next attempt (Continue), and that attempt moves to a Project, where its
# census row now stands. The reader left before the next attempt came or after it (and picked another helper up there);
# or the attempt ended while they read, they left for a work no page held and read on below it, so its team's page was
# let go with every card of it before the next attempt spoke ("let go"), or before the work went on at all, so this chat
# never saw the Continue ("went on later"). The move changed the room's view, so the server refuses that page's cursor
# (`_refused_after_move`); the census ties the attempt to its work (its continuation edge). Back lands on the work's
# portal, seen under the bar (as the nearest place, at the top of the band read): the earlier attempt's Details stand
# shut, nothing under its map is read, no task detail and no page is read. With nothing tying the attempt to the work
# ("no address": the ended attempt named no successor and the census calls the attempt a work of its own), Back reads
# its page, is refused and says the earlier place is no longer loaded, landing nowhere. ", ended": the next attempt then
# ends in its room before Back (the census lists it no more, so no work of the room's snapshot names it; its record holds
# the end), and Back still lands on its portal: the Continue its chat saw, or the work's census tie it already proved.
WENT_ON = [_done("r-root", _at("23:15"), continued_by={"state": "admitted", "successor_task_id": "r-next"}),
           _say("r-next", "Reading the updated list.", _at("23:20"), model="model-bravo-5.5")]
WENT_ON_MOVED = {**_live("r-near", "r-far"), "task_bindings": {"r-next": {"project_id": "alpha", "chat_id": 7}},
                 "projects": PORTAL_ALPHA["projects"]}
WENT_ON_MOVED["active_chat_activities"].append({**_live("r-next")["active_chat_activities"][0], "chat_id": 7, "project_id": "alpha"})
# The next attempt's record once it ended in its Project.
WENT_ON_ENDED = {"task_id": "r-next", "status": "completed", "started_at": _at("23:20"), "chat_id": 7, "project_id": "alpha",
                 "outcome_axes": {"lifecycle": {"status": "completed"}, "execution": {"status": "ok"}}}
WENT_ON_ENDED.update(terminal_time_patch({}, WENT_ON_ENDED, status="completed", task_id="r-next", observed_at=_at("23:26")))
# Inside the work's card: its own disclosure, the earlier attempt's Details opened, a member read under its map or moved
# off it (a map's first paint of a page read again places its members, which is no pick).
INSIDE = """id => { window.openings = [];
    new MutationObserver((all) => all.forEach((m) => { const v = m.target.getAttribute(m.attributeName), name = m.attributeName;
        if (name === 'open' ? m.target.open : name === 'data-expanded' ? v === '1' : v === 'plate' || m.oldValue !== null)
            openings.push(`${m.target.dataset.taskId || m.target.dataset.episodeTask || m.target.tagName} ${name}=${v}`); }))
    .observe(document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]`), {subtree: true, attributes: true,
        attributeOldValue: true, attributeFilter: ['data-expanded', 'open', 'data-map-place']}); }"""
TEAM_GONE = "() => !document.querySelector('.chat-live-card:is([data-task-id=\"r-a\"], [data-task-id=\"r-root\"])')"


def _read_work_around(page, room, task, rows):
    """Only an explicit history read around this work sees its page; a newest refresh cannot mount it."""
    respond = card_b._respond({"rows": rows})

    def addressed(request):
        url = urlparse(request.url)
        return url.path == "/api/chat/history" and parse_qs(url.query).get("around") == [f"task:{task}"]

    def around_work(route):
        if addressed(route.request):
            respond(route)
        else:
            route.fallback()

    assert page.locator(f'#chat-messages > .chat-live-card[data-task-id="{task}"]').count() == 0
    page.route("**/api/chat/history**", around_work)
    with page.expect_request(addressed):
        _to_work(page, room, task)


def _read_on_past_team(page, room):
    """Leave the team's old page to the real pager, with room to scroll past it even at phone width."""
    tail = [{**row, "history_id": f"rh-r-far-tail-{i}"} for i, row in enumerate(_words(23, 39))]
    _read_work_around(page, room, "r-far", _work_rows("r-far", 30) + tail)
    # Back can already be visible from the previous jump. Wait for the new landing to hand focus to r-far before
    # scrolling the feed to a later message. A wheel at a fixed point can hit a nested scroller or an already-clamped feed.
    page.wait_for_function("""() => !!document.activeElement?.closest('#chat-messages > .chat-live-card[data-task-id="r-far"]')""",
                           timeout=6000)
    page.locator(f'#chat-messages > [data-history-id="{tail[-1]["history_id"]}"]').evaluate(
        "row => row.scrollIntoView({block: 'center', behavior: 'instant'})")
    page.wait_for_function(TEAM_GONE, timeout=6000)


# A card's distance below the top of the band read (project_read_state.js readBand: the bar's bottom plus its edge).
BAND_GAP = """id => { const bar = document.querySelector('#page-chat .chat-page-header');
    const tint = bar.querySelector(':scope > .room-edge[data-edge="tint"]');
    const edge = tint ? Math.max(0, parseFloat(getComputedStyle(tint).height) - bar.clientHeight) : 0;
    const top = Math.max(document.querySelector('#chat-messages').getBoundingClientRect().top, bar.getBoundingClientRect().bottom + edge);
    return document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]`).getBoundingClientRect().top - top; }"""


def _set_state(page, room, state):
    room["state"].clear()
    room["state"].update(json.loads(json.dumps(state)))
    page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(room["state"], room["raw"]))


def _refused_after_move(page):
    """From the move on, a cursor read gets what the server answers once a binding changed the room's view
    (history_paging.room_view_fingerprint hashes every task binding; decode_cursor then raises `history_view_changed`, as
    tests/test_chat_history_paging.py::test_membership_drift_and_foreign_room_cursor_are_explicit shows): its own typed
    409 refusal (history_response.assemble). Returns each refused read's cursor, status and body."""
    from ouroboros.gateway.history_paging import HistoryCursorError
    from ouroboros.gateway.history_response import assemble

    def changed(*_args, **_kwargs):
        raise HistoryCursorError("history_view_changed")

    refused = []

    def stale(route):
        cursor = parse_qs(urlparse(route.request.url).query).get("cursor", [None])[0]
        if not cursor:
            route.fallback()
            return
        status, body, _kind = assemble(changed, "/nonexistent", 1, 0, 0, cursor, None, "")
        refused.append({"cursor": cursor, "status": status, "body": json.loads(body)})
        route.fulfill(status=status, content_type="application/json", body=body)

    page.route("**/api/chat/history**", stale)
    return refused


LET_GO = ("let go", "went on later", "no address")
FEED_TOP = "() => document.querySelector('#chat-messages').scrollTop"


@pytest.mark.parametrize("engine,order", [("chromium", "after leaving"), ("webkit", "after leaving"), ("chromium", "before leaving"),
                                          ("webkit", "before leaving"), ("chromium", "let go"), ("webkit", "let go"),
                                          ("chromium", "let go, ended"), ("webkit", "let go, ended"), ("chromium", "went on later"),
                                          ("webkit", "went on later"), ("chromium", "went on later, ended"),
                                          ("webkit", "went on later, ended"), ("chromium", "no address"), ("webkit", "no address")])
def test_back_to_a_helpers_line_whose_work_went_on_in_a_project_lands_on_its_portal_shut(engine, order):
    playwright = _skip_without_smoke()
    name, ended, order = order.replace(",", "").replace(" ", "-"), order.endswith(", ended"), order.removesuffix(", ended")
    team, width, height = _team_rows(), *((1100, 750) if engine == "chromium" else (390, 844))
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=width < 500,
                                                       rows=_work_rows("r-near", 0)) as room:
        page, reads = room["page"], []
        page.on("request", lambda r: reads.append(r.url) if "/api/tasks/" in r.url or "/api/chat/history" in r.url else None)
        page.locator('#chat-messages > .chat-live-card[data-task-id="r-near"]').wait_for()
        _set_state(page, room, _live("r-root", "r-near", "r-far"))
        _settle(page)
        if order in LET_GO:
            _read_work_around(page, room, "r-root", team)
        else:
            _to_work(page, room, "r-root", team)
        _reads_a_line(page)
        if order == "before leaving":
            room["emit"](WENT_ON)
            page.locator('[data-episode-task="r-root"]').wait_for(state="attached")
            _settle(page)
        if order in LET_GO:   # nothing holds the ended team once its page goes, so nothing of it stays to fold
            room["emit"](WENT_ON[:1] if order == "let go" else [_done("r-root", _at("23:15"))])
            page.locator('#chat-messages > .chat-live-card[data-task-id="r-root"][data-finished="1"]').wait_for()
            _set_state(page, room, _live("r-near", "r-far"))
            _read_on_past_team(page, room)
            room["emit"](WENT_ON[1:])
        else:
            _to_work(page, room, "r-near", team)
        if order == "after leaving":
            pick_on_map(page, "r-b")
            room["emit"](WENT_ON)
        if order in ("let go", "went on later"):   # its continuation edge: the census makes it the work's episode
            room["raw"]["r-next"] = {"continuation": {"work_id": "r-root", "predecessor_task_id": "r-root"}}
        refused = _refused_after_move(page) if order in LET_GO else []
        _set_state(page, room, WENT_ON_MOVED)
        page.locator('#chat-messages > .chat-live-card[data-task-id="r-next"][data-portal="1"]').wait_for(state="attached")
        if ended:   # it ends in its room: the census lists it no more, its record (read once, before Back) holds the end
            room["details"]["r-next"] = WENT_ON_ENDED
            _set_state(page, room, {**WENT_ON_MOVED, "active_chat_activities": WENT_ON_MOVED["active_chat_activities"][:-1]})
            page.locator('#chat-messages > .chat-live-card[data-task-id="r-next"][data-portal="1"][data-finished="1"]').wait_for(
                state="attached")
        if order not in LET_GO:   # the reader reads the work they went to again, the portal far above
            page.locator('#chat-messages > .chat-live-card[data-task-id="r-near"]').evaluate("card => card.scrollIntoView()")
        _settle(page)
        page.evaluate(INSIDE, "r-next")
        del reads[:], refused[:]
        top = page.evaluate(FEED_TOP)
        page.locator("#page-chat .rw-back").click()
        if order == "no address":   # Back says so a moment, where the reader is, then goes
            page.wait_for_function("() => document.querySelector('#page-chat .rw-back-label').textContent !== 'Back to reading'")
            _settle(page)
            moved = page.evaluate(FEED_TOP) - top
        page.wait_for_function("() => document.querySelector('#page-chat .rw-back').hidden", timeout=6000)
        page.wait_for_timeout(600)
        _settle(page)
        seen = {**page.evaluate(AT_PORTAL.replace('[data-task-id="r-root"]', '[data-task-id="r-next"]')),
                "earlier": page.evaluate("() => document.querySelector('[data-episode-task=\"r-root\"]')?.open"),
                "openings": page.evaluate("() => openings"), "reads": [urlparse(u).path for u in reads if "/api/tasks/" in u],
                # Back's page read: none while the page stays; once it went, only the refused one when nothing else leads
                "page read": [f"{r['status']} {r['body']['reason_code']}" for r in refused] if order in LET_GO
                else any("reason=navigate" in u for u in reads)}
        gap = page.evaluate(BAND_GAP, "r-next")
        if order == "no address":
            del seen["seen"]
            seen.update(label=page.locator("#page-chat .rw-back-label").text_content(), stayed=abs(moved) <= 1)
        elif order != "before leaving":   # the nearest place left is the portal itself, not the rows that followed it
            seen["at the band's top"] = abs(gap) <= 2
        if shot := _evidence(f"task-map/back-to-a-continued-work-in-a-project-{engine}-{name}.png"):
            page.screenshot(path=shot)
        if refused_log := _evidence(f"task-map/back-to-a-continued-work-in-a-project-{engine}-{name}.json"):
            Path(refused_log).write_text(json.dumps({"seen": seen, "gap": gap, "refused": refused}, indent=1), encoding="utf-8")
        said = {"before leaving": "Returned to where you were reading.",
                "no address": "The earlier reading place is no longer loaded."}.get(order, "Returned to the nearest loaded place.")
        expected = {"portal": True, "seen": True, "said": [said], "earlier": False, "openings": [], "reads": [], "page read": False}
        if order == "after leaving":
            expected["at the band's top"] = True
        elif order in ("let go", "went on later"):
            expected.update({"earlier": None, "page read": [], "at the band's top": True})
        elif order == "no address":
            del expected["seen"]
            expected.update({"earlier": None, "page read": ["409 history_view_changed"],
                             "label": "Earlier place is no longer loaded", "stayed": True})
        assert seen == expected, {**seen, "gap": gap, "refused": refused}


# ---- 15. An earlier episode's member lands from another room's read; its shell names its successor; its container stays --
SHOWN = """() => { const member = document.querySelector('.chat-live-card[data-task-id="e-g1"]');
    return [document.querySelector('.chat-live-card[data-task-id="e-two"]').dataset.expanded === '1',
        document.querySelector('[data-episode-task="e-one"]').open, Boolean(member?.getClientRects().length)]; }"""
# Counts each time the earlier episode's container leaves its place.
LEAVES = """root => { const box = document.querySelector(`.chat-subagents[data-subagents-for="${root}"]`);
    window.leaves = 0;
    new MutationObserver((all) => all.forEach((m) => { if ([...m.removedNodes].includes(box)) window.leaves += 1; }))
        .observe(box.parentNode, {childList: true}); }"""


def test_an_earlier_episodes_member_lands_from_a_read_and_its_container_stays():
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, rows=_history(EPISODES)) as room:
        page = room["page"]
        page.locator('#chat-messages > .chat-live-card[data-task-id="e-two"]').wait_for()
        _settle(page)
        # Without a read, Main draws both: the earlier episode's quote lands on its shown successor (#5096), the member's on
        # its card in that successor.
        seen = {"draws": page.evaluate("() => [chat.drawsSource('task:e-one'), chat.drawsSource('task:e-g1')]")}
        # Another room's read around the member (app.js hands its page over) lands on it: its successor and its episode
        # open, and the member is read under its map.
        found = page.evaluate("""async () => {
            const read = await (await fetch('/api/chat/history?around=task%3Ae-g1')).json();
            read.anchor = {state: 'found', task_id: 'e-g1', chat_id: 1};
            return (await chat.revealSource('task:e-g1', undefined, read))?.state || ''; }""")
        facts = _at_rest(page, "e-one")
        seen["landing"] = [found, *page.evaluate(SHOWN), facts["sel"], facts["plate"]]
        # A later frame of the episode's team keeps its container, and the keyboard in it, where they stand.
        page.evaluate("() => document.querySelector('.task-map-node[data-id=\"e-g1\"]:not(.ghost)')?.focus()")
        page.evaluate(LEAVES, "e-one")
        room["emit"]([_kid("e-lead", "e-one", "e-one", "Intake lead", "progress", "A late note on the split.", _at("22:31"),
                           model="claude-opus-5-5")])
        page.wait_for_timeout(400)
        _settle(page)
        seen["stays"] = [page.evaluate("() => window.leaves"), _map(page, "e-one")["focus"]]
        assert seen == {"draws": [True, True], "landing": ["found", True, True, True, "e-g1", "e-g1"], "stays": [0, "e-g1"]}, seen


# ---- 16. A token says what its card says ------------------------------------------------------------------------------
FELL = {"model": "anthropic::claude-opus-5.5", "use_local": False, "basis": "fallback", "role": "fallback:0",
        "primary": {"model": "claudexor::codex=gpt-6-astra", "use_local": False, "basis": "main"},
        "cause": "subscription_window_exhausted"}
SAYS = [_say("s-root", "Checking two delivery ledgers.", _at("22:40"), suggested_name="Two delivery ledgers",
             model="model-bravo-5.5", cancelable=True),
        _kid("11112222", "s-root", "s-root", "planner", "running", "Planning the first ledger.", _at("22:41"), model="glm-5.3"),
        _kid("33334444", "s-root", "s-root", "planner", "running", "Planning the second ledger.", _at("22:41:10"), model="glm-5.3"),
        _kid("s-c", "s-root", "s-root", "Ledger reader", "running", "Reading the ledger.", _at("22:41:20"), model="kimi-k3.1")]
# The chip's own painter says the owner's move on a member's card, as a question to the owner does.
OWNER = """async (id) => { const chip = await import('/static/modules/task_phase_chip.js');
    const el = document.querySelector(`.chat-live-card[data-task-id="${id}"] > .chat-live-summary-button [data-live-phase]`);
    chip.paintTaskPhase(el, {phase: el.dataset.phase, text: el.textContent.trim(), className: el.className,
        tone: el.dataset.chipTone, mark: 'moving', owner: true}, null, true); }"""
ROWS = """() => Object.fromEntries([...document.querySelectorAll('.task-map-list .task-map-row')].map((r) => [r.dataset.id,
    [r.querySelector('.task-map-row-name').textContent, (r.getAttribute('aria-label') || '').includes('Something here waits for you')]]))"""
# The next fallback: the acting model alone changes.
NEXT = {**FELL, "model": "anthropic::claude-fable-5.2", "role": "fallback:1"}
# What else of the root's card its map read before its model fact had a row of its own (its chip, its name, its line and
# its team's box), from now on: none of it moves when the model alone changes.
STILL = """id => { const card = document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]`);
    window.moved = [];
    const mo = new MutationObserver((list) => { for (const m of list) {
        const el = m.target.nodeType === 1 ? m.target : m.target.parentElement;
        if (!el.closest('[data-card-model], .task-map')) window.moved.push(`${m.type} ${el.getAttribute('class') || el.tagName}`); } });
    for (const part of [card.querySelector('[data-live-phase]'), card.querySelector('[data-live-title]'),
        card.querySelector(':scope > .chat-live-foot > [data-live-meta]'), card.querySelector(`[data-subagents-for="${id}"]`)]) {
        mo.observe(part, {childList: true, subtree: true, characterData: true, attributes: true});
    } }"""
# Whether the root card's model fact names the next model, the session's own facts on its line (its executor's chip and
# model), and what moved since STILL.
MODEL_LINE_FACTS = """id => { const card = document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]`);
    const line = card.querySelector(':scope > .chat-live-foot > [data-live-meta]');
    return {card: Boolean(card.querySelector(':scope > .chat-live-foot [data-card-model]')?.textContent.includes('claude-fable-5.2')),
        line: [Boolean(line.querySelector('.chat-live-executor-chip')), line.textContent.includes('gpt-6.2-astra')], moved: window.moved}; }"""
# The acting route and the next step's share a source and a short name (card_model.js names the acting one by its id).
SHARED = {"model": "openrouter::a/shared-model", "use_local": False, "basis": "owner",
          "pending": {"model": "openrouter::b/shared-model", "use_local": False, "basis": "owner"}}
# The model word the root card's fact says ('' once its fact is gone).
CARD_MODEL = """id => (document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"] .card-model-id`)?.textContent || '')
    .replace(/[\\s·]+$/, '')"""
SOLVED = {"source": "usable_solve_response", "requested_model": "anthropic::claude-fable-5.2", "requested_use_local": False,
          "used_model": "anthropic::claude-fable-5.2", "used_local": False, "provider": "anthropic", "llm_call_id": "call-root"}


def test_a_token_says_what_its_card_says():
    playwright = _skip_without_smoke()
    state = _live("s-root")
    state["active_chat_activities"][0]["lead"] = FELL
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](SAYS)
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        nodes = _map(page, "s-root")["nodes"]
        # After a fallback the root's token names the model that acts, as its card's model fact does; twins their short ids.
        seen = {"root": [m in nodes["s-root"]["label"] for m in ("claude-opus-5.5", "model-bravo-5.5")],
                "twins": [nodes[i]["label"].split(" — ")[0] for i in ("11112222", "33334444")]}
        # A session its own run starts brings a harness route to the root's frames, and a chip to its line: the root's
        # model is still its card's model fact, so its token keeps naming it.
        room["emit"]([_say("s-root", "Asking a session for a second reading.", _at("22:42"), executor_route="codex=gpt-6.2-astra")])
        _settle(page)
        label = _map(page, "s-root")["nodes"]["s-root"]["label"]
        seen["session"] = ["claude-opus-5.5" in label, "Codex" in label]
        # The next fallback changes the model alone: the card's model fact says it, the root's token at once with it, while
        # the line keeps the session's own chip and model.
        page.evaluate(STILL, "s-root")
        state["active_chat_activities"][0]["lead"] = NEXT
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        label = _map(page, "s-root")["nodes"]["s-root"]["label"]
        seen["alone"] = {"token": [m in label for m in ("claude-fable-5.2", "claude-opus-5.5")], **page.evaluate(MODEL_LINE_FACTS, "s-root")}
        page.evaluate(OWNER, "s-c")
        page.wait_for_timeout(400)
        _settle(page)
        seen["owner"] = "Something here waits for you" in _map(page, "s-root")["nodes"]["s-c"]["label"]
        page.locator('#chat-messages > .chat-live-card[data-task-id="s-root"] .task-map-door').click()
        page.locator(".task-map-list").wait_for()
        seen["rows"] = page.evaluate(ROWS)
        page.keyboard.press("Escape")
        # Two routes of one source share a short name: the token names the acting one in its card's own word for it.
        state["active_chat_activities"][0]["lead"] = SHARED
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        word = page.evaluate(CARD_MODEL, "s-root")
        seen["shared"] = _map(page, "s-root")["nodes"]["s-root"]["label"].endswith(f", {word}")
        # Its run ends with its own last solve response recorded: the token names its card's fact while the card keeps
        # one, else that response, never the session its run started.
        room["emit"]([_done("s-root", _at("22:50"), model_execution=SOLVED)])
        page.wait_for_function("() => document.querySelector('#chat-messages > .chat-live-card[data-task-id=\"s-root\"]').dataset.finished === '1'")
        _settle(page)
        label, word = _map(page, "s-root")["nodes"]["s-root"]["label"], page.evaluate(CARD_MODEL, "s-root")
        seen["settled"] = [label.endswith(f", {word or 'claude-fable-5.2'}"), "Codex" in label, "gpt-6.2-astra" in label]
        assert seen == {"root": [True, False], "twins": ["planner (11112222)", "planner (33334444)"], "session": [True, False],
                        "alone": {"token": [True, False], "card": True, "line": [True, True], "moved": []}, "owner": True,
                        "rows": {"11112222": ["planner (11112222)", False], "33334444": ["planner (33334444)", False],
                                 "s-c": ["Ledger reader", True]}, "shared": True, "settled": [True, False, False]}, (seen, nodes, label)


# ---- 17. A late parent keeps the reading place inside the cards it takes in ----------------------------------------------
DETAIL = "Checking one detail."
# Selects `words` in the first shown text of a card that holds them.
SELECT = """([id, words]) => { const card = document.querySelector(`.chat-live-card[data-task-id="${id}"]`);
    const walk = document.createTreeWalker(card, NodeFilter.SHOW_TEXT);
    for (let t = walk.nextNode(); t; t = walk.nextNode()) { const at = t.data.indexOf(words);
        if (at >= 0 && t.parentElement.getClientRects().length) { getSelection().setBaseAndExtent(t, at, t, at + words.length); return true; } }
    return false; }"""
# Where the keyboard is (the card and whether it is that card's own Details door, shown) and the words still selected.
PLACE = """() => { const a = document.activeElement, card = a?.closest?.('.chat-live-card');
    return {card: card?.dataset.taskId || '', door: Boolean(a?.matches?.('[data-live-disclosure]')) && a.closest('.chat-live-summary-button')?.parentElement === card,
        shown: Boolean(a?.getClientRects?.().length), words: getSelection().toString()}; }"""
APPENDIX = [_say("q-lead", "Reading the appendix.", _at("22:24"), model="claude-opus-5-5")]   # its lineage not known yet
APPENDIX_LINEAGE = [_kid("q-lead", "p-root", "p-root", "Appendix reader", "running", "Reading the appendix.", _at("22:25"),
                         model="claude-opus-5-5")]


def _landed(page, root):
    """`root`'s map once what it took in has landed, whichever member it reads then (_plate_is waits for one)."""
    _settle(page)
    page.wait_for_function("root => !document.querySelector(`.chat-subagents[data-subagents-for=\"${root}\"] .task-map :is(.fly, .ghost)`)",
                           arg=root)
    page.wait_for_timeout(300)
    _settle(page)
    return _map(page, root)


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("root_shown", [True, False], ids=["root-shown", "root-new"])
def test_a_late_parent_keeps_the_keyboard_and_selection_inside_the_cards_it_takes_in(root_shown, engine):
    playwright = _skip_without_smoke()
    state = _live("p-root")
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, state=state) as room:
        page = room["page"]
        # The root's card stands in the feed before its coordinator's lineage arrives, or that lineage first brings it.
        room["emit"]((LATE if root_shown else LATE[1:]) + APPENDIX)
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        # The reader opens the read grandchild's report, keeps its Details door and selects its line.
        pick_on_map(page, "p-g")
        _plate_is(page, "p-lead", "p-g")
        door = page.locator('.chat-live-card[data-task-id="p-g"] > .chat-live-summary-button [data-live-disclosure]')
        door.click()
        door.focus()
        assert page.evaluate(SELECT, ["p-g", DETAIL])
        seen = {"root": page.locator('#chat-messages .chat-live-card[data-task-id="p-root"]').count()}
        room["emit"](LINEAGE)
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"p-lead\"]')"
                               ".parentElement.dataset.subagentsFor === 'p-root'")
        seen["grandchild"] = [_landed(page, "p-root")["plate"], page.evaluate(PLACE)]
        # A card with no team of its own, the keyboard on its Details door, taken in the same way: the map reads it, and
        # the reader's newer place stays theirs, never the line selected before.
        appendix = page.locator('#chat-messages > .chat-live-card[data-task-id="q-lead"] > .chat-live-summary-button [data-live-disclosure]')
        appendix.click()
        appendix.focus()
        room["emit"](APPENDIX_LINEAGE)
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"q-lead\"]')"
                               ".parentElement.dataset.subagentsFor === 'p-root'")
        seen["card"] = [_landed(page, "p-root")["plate"], page.evaluate(PLACE)]
        assert seen == {"root": int(root_shown),
                        "grandchild": ["p-g", {"card": "p-g", "door": True, "shown": True, "words": DETAIL}],
                        "card": ["q-lead", {"card": "q-lead", "door": True, "shown": True, "words": ""}]}, seen


APPENDIX_LINE = "Reading the appendix."


@pytest.mark.parametrize("engine,place", [("chromium", "door"), ("webkit", "door"), ("chromium", "words"), ("webkit", "words"),
                                          ("chromium", "moving"), ("webkit", "moving"), ("chromium", "composer")])
def test_a_late_parent_reads_on_where_its_reader_came_back_to_in_either_map(engine, place):
    playwright = _skip_without_smoke()
    state = _live("p-root")
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, state=state) as room:
        page = room["page"]
        # Two maps stand apart: the root's, with the appendix reader, and its coordinator's own, whose lineage is not
        # known yet. The reader picks in one, then in the other.
        room["emit"](LATE + APPENDIX + APPENDIX_LINEAGE)
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        for member in (("p-g", "q-lead") if place == "moving" else ("q-lead", "p-g")):
            pick_on_map(page, member)
            _plate_is(page, "p-lead" if member == "p-g" else "p-root", member)
        # Then, with no new pick, they come back to the member a map still reads: the appendix reader under the map that
        # takes the coordinator in, by its Details door with its line selected or by its line selected alone; or the
        # grandchild in the moving map, its line selected. Or they write in the composer, outside both maps.
        if place == "door":
            door = page.locator('.chat-live-card[data-task-id="q-lead"] > .chat-live-summary-button [data-live-disclosure]')
            door.click()
            door.focus()
        elif place == "composer":
            page.locator("#chat-input").focus()
        else:
            page.evaluate("() => document.activeElement?.blur()")
        if place != "composer":
            assert page.evaluate(SELECT, ["p-g", DETAIL] if place == "moving" else ["q-lead", APPENDIX_LINE])
        room["emit"](LINEAGE)
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"p-lead\"]')"
                               ".parentElement.dataset.subagentsFor === 'p-root'")
        # The joined map reads on where its reader is, whichever map picked later; the composer keeps the keyboard and
        # the newest pick is read.
        seen = [_landed(page, "p-root")["plate"], page.evaluate(PLACE), page.evaluate("() => document.activeElement.id")]
        assert seen == {"door": ["q-lead", {"card": "q-lead", "door": True, "shown": True, "words": APPENDIX_LINE}, ""],
                        "words": ["q-lead", {"card": "", "door": False, "shown": True, "words": APPENDIX_LINE}, ""],
                        "moving": ["p-g", {"card": "", "door": False, "shown": True, "words": DETAIL}, ""],
                        "composer": ["p-g", {"card": "", "door": False, "shown": True, "words": ""}, "chat-input"]}[place], seen


# The coordinator's lineage known already, its root unseen here: no record, census row or row of its own (A5), so its card
# stands alone in the feed until a page brings the root's own row.
UNSEEN = [LINEAGE[0], LATE[2]]
# Selects `words` in the card's own shown report line that holds them (not the summary above its Details) and keeps that
# line; its key, or null.
SELECT_LINE = """([id, words]) => { const card = document.querySelector(`.chat-live-card[data-task-id="${id}"]`);
    const line = [...card.querySelectorAll('.chat-live-line')].find((l) => l.closest('.chat-live-card') === card
        && l.getClientRects().length && l.textContent.includes(words));
    const walk = line && document.createTreeWalker(line, NodeFilter.SHOW_TEXT);
    for (let t = walk?.nextNode(); t; t = walk.nextNode()) { const at = t.data.indexOf(words);
        if (at >= 0) { getSelection().setBaseAndExtent(t, at, t, at + words.length); window.readLine = line; return line.dataset.liveLineKey; } }
    return null; }"""
# The report line both ends of the selection stand in: its card, its key, whether it is the line selected before, shown.
IN_LINE = """() => { const s = getSelection(), at = (n) => (n?.nodeType === 3 ? n.parentElement : n)?.closest?.('.chat-live-line');
    const line = at(s.anchorNode);
    return {card: line?.closest('.chat-live-card')?.dataset.taskId || '', key: line?.dataset.liveLineKey ?? null,
        both: Boolean(line) && line === at(s.focusNode), same: Boolean(line) && line === window.readLine,
        shown: Boolean(line?.getClientRects().length)}; }"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("parent", ["shown", "new", "unseen"])
def test_a_late_parent_a_page_read_again_brings_keeps_the_keyboard_and_selection_inside_the_cards_it_takes_in(parent, engine):
    """As above, the root brought by the room's history read again (chat.refreshHistory: a replay whose first pass builds
    cards without mounting them, its second mounts them), not by a live frame: the reader's keyboard on the grandchild's
    Details door and the words selected in it stay, in the browser's own focus and selection. The root was shown, or new
    with its coordinator's lineage in that page, or `unseen`: that lineage came live before any evidence of the root."""
    playwright = _skip_without_smoke()
    state = _live("p-root") if parent != "unseen" else _live()
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"]({"shown": LATE, "new": LATE[1:], "unseen": UNSEEN}[parent])
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        if parent != "unseen":
            pick_on_map(page, "p-g")
            _plate_is(page, "p-lead", "p-g")
        door = page.locator('.chat-live-card[data-task-id="p-g"] > .chat-live-summary-button [data-live-disclosure]')
        if not door.is_visible():
            page.locator('.chat-live-card[data-task-id="p-lead"] > .chat-live-summary-button [data-live-disclosure]').click()
        door.click()
        door.focus()
        key = page.evaluate(SELECT_LINE, ["p-g", DETAIL])
        assert key is not None, "the grandchild's own report line holds the words"
        room["rows"][:] = _history(LATE + LINEAGE)
        page.evaluate("() => chat.refreshHistory({revision: 1})")
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"p-lead\"]')"
                               "?.parentElement.dataset.subagentsFor === 'p-root'")
        seen = [_landed(page, "p-root")["plate"], page.evaluate(PLACE), page.evaluate(IN_LINE)]
        if shot := _evidence(f"task-map/late-parent-from-history-{engine}-{parent}.png"):
            page.screenshot(path=shot)
        assert seen == ["p-g", {"card": "p-g", "door": True, "shown": True, "words": DETAIL},
                        {"card": "p-g", "key": key, "both": True, "same": True, "shown": True}], json.dumps(seen)


# ---- 18. A coordinator's Team door is not its root's row; an open Team list holds a settling tree open --------------------
TEAMS = [_say("d-root", "Sorting two intake piles.", _at("22:30"), suggested_name="Two intake piles", model="model-bravo-5.5",
              cancelable=True),
         _kid("d-lead", "d-root", "d-root", "Intake lead", "running", "Splitting the piles.", _at("22:31"), model="glm-5.3"),
         _kid("d-other", "d-root", "d-root", "Ledger reader", "running", "Reading the ledger.", _at("22:31:10"), model="kimi-k3.1"),
         _kid("d-a", "d-lead", "d-root", "Pile reader A", "running", "Reading pile A.", _at("22:32"), model="qwen4-max"),
         _kid("d-b", "d-lead", "d-root", "Pile reader B", "running", "Reading pile B.", _at("22:32:10"), model="qwen4-max")]


def _kid_done(cid, parent, role, ts):
    return [_kid(cid, parent, "d-root", role, "completed", "Done.", ts, model="glm-5.3", status="completed", result="Done."),
            _done(cid, ts)]


ALL_BUT_B = [_done("d-root", _at("22:40")), *_kid_done("d-lead", "d-root", "Intake lead", _at("22:40:10")),
             *_kid_done("d-other", "d-root", "Ledger reader", _at("22:40:20")), *_kid_done("d-a", "d-lead", "Pile reader A", _at("22:40:30"))]
LIST_OPEN = """() => { const l = document.querySelector('.task-map-list:not([data-leaving])');
    return {open: Boolean(l?.getClientRects().length), keyboard: Boolean(l?.contains(document.activeElement)),
        rows: l ? [...l.querySelectorAll('.task-map-row')].map((r) => r.dataset.id) : []}; }"""
KEYBOARD = "() => document.activeElement?.matches?.('button.task-map-team') ? 'capsule' : document.activeElement?.tagName || ''"


def test_an_open_team_list_holds_its_settling_tree_and_a_coordinators_door_is_no_row_of_the_root():
    playwright = _skip_without_smoke()
    state = _live("d-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](TEAMS + ALL_BUT_B)
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="d-root"]')
        door = card.locator(".task-map-door")
        # Untouched, its last helper still working: the reader opens the Team list, and that helper ends under it.
        assert _map(page, "d-root")["door"] == "Team: 2 subagents"
        door.click()
        page.wait_for_function(f"() => ({LIST_OPEN})().keyboard")
        room["emit"](_kid_done("d-b", "d-lead", "Pile reader B", _at("22:41")))
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"d-b\"]').dataset.finished === '1'")
        _settle(page)
        facts = _map(page, "d-root")
        seen = {"held": [page.evaluate(LIST_OPEN), facts["open"], facts["capsule"]]}
        # Closed, the list lets the settled tree fold, the keyboard on its capsule.
        page.keyboard.press("Escape")
        page.wait_for_function("() => !(" + MAP + ")('d-root').open")
        seen["folded"] = [_map(page, "d-root")["capsule"], page.evaluate(KEYBOARD)]
        # A coordinator's Team door lists its team, never the root's row menu; the root's own door and the read member's
        # card keep theirs.
        card.locator("button.task-map-team").click()
        pick_on_map(page, "d-lead")
        assert _plate_is(page, "d-root", "d-lead")["door"] == "Team of Intake lead: 2 subagents"
        menus = []
        for target in (door, card.locator('.chat-live-card[data-task-id="d-lead"] > .chat-live-summary-button [data-live-title]')):
            target.click(button="right")
            page.wait_for_timeout(300)
            menus.append(page.evaluate(ROW_MENU))
            page.keyboard.press("Escape")
            page.wait_for_function(f"() => !({ROW_MENU})()")
        door.focus()
        page.keyboard.press("Shift+F10")
        page.wait_for_timeout(300)
        menus.append(page.evaluate(ROW_MENU))
        page.keyboard.press("Escape")
        card.locator('.task-map-node[data-id="d-root"]:not(.ghost) .task-map-token').click()
        page.wait_for_function("() => (" + MAP + ")('d-root').sel === 'd-root'")
        _settle(page)
        assert _map(page, "d-root")["door"] == "Team: 2 subagents"
        door.click(button="right")
        page.wait_for_timeout(300)
        menus.append(page.evaluate(ROW_MENU))
        seen["menus"] = menus
        assert seen == {"held": [{"open": True, "keyboard": True, "rows": ["d-lead", "d-other"]}, True, True],
                        "folded": [True, "capsule"], "menus": [False, True, False, True]}, seen


# ---- 19. In Main, read afresh: an earlier attempt, its helper and a grandchild's line; later frames keep the reader ----
# The owner's quotes of the earlier attempt's card, of its helper's card and of a line of the grandchild under that
# helper, read back with the room.
QUOTED = [("task:e-one", "work_card", "Sorting the intake list."), ("task:e-lead", "work_card", "Splitting the list."),
          (LINE, "message", "The third detail differs from the list.")]
QUOTES = [{"chat_id": 1, "role": "user", "source": "web", "text": f"About this: {words}", "ts": _at(f"22:4{i}"),
           "history_id": f"q-{i}", "reply_to": {"address": address, "chat_id": 1, "role": "assistant", "kind": kind,
                                                "snippet": words}} for i, (address, kind, words) in enumerate(QUOTED)]
# Where the keyboard is (a line's address, else its card's id), whether its reader sees it below the room's bar and
# where, the successor's Details, the earlier episode's, and the words selected.
LANDED = """() => { const a = document.activeElement, f = document.querySelector('#chat-messages').getBoundingClientRect();
    const bar = document.querySelector('#page-chat .chat-page-header'), top = Math.max(f.top, bar ? bar.getBoundingClientRect().bottom : 0);
    const r = a?.getClientRects().length ? a.getBoundingClientRect() : null;
    return {at: a?.matches?.('.chat-live-card') ? a.dataset.taskId : a?.dataset?.rowAddress || a?.tagName || '',
        seen: Boolean(r) && r.bottom > top && r.top < f.bottom, top: r ? r.top : null,
        successor: document.querySelector('.chat-live-card[data-task-id="e-two"]').dataset.expanded === '1',
        episode: document.querySelector('[data-episode-task="e-one"]').open, words: String(getSelection())}; }"""
LATER = [_say("e-two", "Comparing the corrected list.", _at("22:31"), model="model-bravo-5.5"),
         _kid("e-lead", "e-one", "e-one", "Intake lead", "progress", "A late note on the split.", _at("22:31:30"),
              model="claude-opus-5-5")]


@pytest.mark.parametrize("engine,width,height", [("chromium", 1100, 750), ("webkit", 390, 844)])
def test_main_quotes_of_an_earlier_attempt_its_helper_and_a_line_land_without_a_read(engine, width, height):
    playwright = _skip_without_smoke()
    rows = _history(EPISODES) + QUOTES
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=width < 500, rows=rows) as room:
        page, reads = room["page"], []

        def around(route):
            asked = parse_qs(urlparse(route.request.url).query).get("around")
            if not asked:
                return route.fallback()
            reads.extend(asked)
            route.fulfill(status=503, json={"error": "history temporarily unavailable"})

        page.route("**/api/chat/history*", around)
        page.locator('#chat-messages > .chat-live-card[data-task-id="e-two"]').wait_for()
        _settle(page)
        # Asking whether Main draws them opens, builds and picks nothing.
        seen = {"draws": page.evaluate("a => a.map((x) => chat.drawsSource(x))", ["task:e-one", "task:e-lead"])}
        look = page.evaluate(LANDED)
        seen["look"] = [look["successor"], look["episode"], (_map(page, "e-one") or {}).get("plate", "")]
        for i, (address, _, words) in enumerate(QUOTED):
            if i:
                room["load"]()  # read afresh: nothing its reader opened or picked before this press
                _settle(page)
            page.locator(".chat-bubble.user", has_text=f"About this: {words}").locator(".chat-quote-main").press("Enter")
            want = address.removeprefix("task:").replace("e-one", "e-two")
            page.wait_for_function("want => { const a = document.activeElement;"
                                   " return (a?.matches?.('.chat-live-card') ? a.dataset.taskId : a?.dataset?.rowAddress) === want; }",
                                   arg=want)
            facts = _at_rest(page, "e-one") or {}
            now = page.evaluate(LANDED)
            seen[address] = [now["at"], now["seen"], now["successor"], now["episode"], facts.get("sel", ""), facts.get("plate", ""),
                             facts.get("places", {}).get("e-lead", "")]
            if shot := _evidence(f"task-map/{engine}-{width}-main-quote-{i}.png"):
                page.screenshot(path=shot)
        # On that line its reader selects its words; the current attempt and the earlier team then speak again.
        page.evaluate(f"""() => {{ const line = document.querySelector('[data-row-address="{LINE}"]');
            getSelection().selectAllChildren(line.querySelector('.chat-live-line-body') || line); }}""")
        before = page.evaluate(LANDED)
        seen["later"] = []
        for frame in LATER:
            room["emit"]([frame])
            page.wait_for_timeout(400)
            facts = _at_rest(page, "e-one")
            now = page.evaluate(LANDED)
            seen["later"].append([now["at"], now["seen"], abs(now["top"] - before["top"]) <= 2,
                                  "third detail differs" in now["words"], facts["sel"], facts["plate"]])
        seen["reads"] = reads
        # The earlier attempt lands on the successor shown, folded: its settled team stays folded and nothing is picked.
        assert seen == {"draws": [True, True], "look": [False, False, ""],
                        "task:e-one": ["e-two", True, False, False, "", "", "off"],
                        "task:e-lead": ["e-lead", True, True, True, "e-lead", "e-lead", "plate"],
                        LINE: [LINE, True, True, True, "e-g1", "e-g1", "path"],
                        "later": [[LINE, True, True, True, "e-g1", "e-g1"]] * 2, "reads": []}, (seen, before)


# ---- 20. Where its reader takes the keyboard while the map flies, it stays -----------------------------------------------
# Picks `to` on `root`'s map by a press that leaves the keyboard where it is (a WebKit press need not focus; `own`: the
# map's own control pressed, focused first as a pointer's press focuses it), then, before any frame of the flight, takes
# the keyboard to `where` as its reader does: whether the map flew then, and whether the keyboard went there.
FLY = """([root, to, own, where]) => { const map = (""" + MAP_EL + """)(root);
    const press = map.querySelector(own || `.task-map-node[data-id="${to}"]:not(.ghost) .task-map-token`);
    if (own) press.focus();
    press.click();
    const trace = parseFloat(map.querySelector('.task-map-trace').style.strokeDashoffset) || 0;
    const flying = Boolean(map.querySelector('.fly, .ghost')) || trace > 0;
    const there = where ? document.querySelector(where) : null;
    there?.focus();
    return [flying, !there || document.activeElement === there]; }"""
# Where the keyboard is: the page, a token by its member, the composer, the Team door or a card's Details by its card.
KEYS_AT = """() => { const a = document.activeElement;
    if (!a || a === document.body) return 'page';
    if (a.matches('.task-map-node')) return `token ${a.dataset.id}`;
    if (a.matches('.task-map-door')) return 'Team door';
    if (a.matches('#chat-input')) return 'composer';
    if (a.matches('[data-live-disclosure]')) return `Details ${a.closest('.chat-live-card').dataset.taskId}`;
    return a.tagName; }"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_the_keyboard_its_reader_takes_elsewhere_while_the_map_flies_stays_there(engine):
    """Before a pick lands, its reader takes the keyboard to the composer, to the picked member's Details or to the Team
    door: it stays there, whether the press left the keyboard outside the map (the root's Details, the composer) or on a
    control of the map that is no token (a pip). A press after which the keyboard went nowhere else lands it on the token
    picked."""
    playwright = _skip_without_smoke()
    state = _live("k-root")
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](_edge_scene())
        page.evaluate("s => chat.hydrateStateSnapshot(s)", with_work_fields(state))
        _settle(page)
        details = lambda task: f'.chat-live-card[data-task-id="{task}"] > .chat-live-summary-button [data-live-disclosure]'  # noqa: E731
        door = '.chat-subagents[data-subagents-for="k-root"] > .task-map .task-map-door'

        def fly(to, where, start=None, own=None):
            if start:
                page.locator(start).focus()
            began = page.evaluate(KEYS_AT)
            flew = page.evaluate(FLY, ["k-root", to, own, where])
            _plate_is(page, "k-root", to)
            return [began, *flew, page.evaluate(KEYS_AT)]

        seen = {"composer": fly("k-a", "#chat-input", start=details("k-root")),
                "Details": fly("k-b", details("k-b"), start="#chat-input"),
                "token": fly("k-a", None, start="#chat-input")}
        # Two helpers arrive under k-b, read again: the pip on its token picks the newest, whose team has a Team door.
        fly("k-b", None)
        room["emit"]([_kid("k-b1", "k-b", "k-root", "Row checker", "running", "Checking the rows.", _at("22:59"), model="glm-5.3"),
                      _kid("k-b2", "k-b", "k-root", "Cell checker", "running", "Checking the cells.", _at("22:59:30"),
                           model="glm-5.3")])
        page.wait_for_function("() => (" + MAP + ")('k-root').team === '4 subagents'")
        _settle(page)
        seen["pips"] = page.evaluate(PIPS, "k-root")
        seen["Team door"] = fly("k-b2", door, own=".task-map-pip")
        if shot := _evidence(f"task-map/{engine}-keyboard-kept-on-team-door.png"):
            page.screenshot(path=shot)
        assert seen == {"composer": ["Details k-root", True, True, "composer"], "Details": ["composer", True, True, "Details k-b"],
                        "token": ["composer", True, True, "token k-a"], "pips": ["2 new under Count reader B"],
                        "Team door": ["token k-b", True, True, "Team door"]}, seen


# ---- 21. In Main, a portal is its work's one card: what it holds is its room's ----------------------------------------
# The current attempt has moved to a Project: Main draws its card as a portal, the earlier attempt folded into it. The
# owner's quotes of the portal, of the earlier attempt, of that attempt's helper and of its grandchild's line.
PORTAL = {"role": "system", "system_type": "project_started", "chat_id": 1, "task_id": "e-two", "project_id": "alpha",
          "project_name": "Project Alpha", "task_name": "Intake list sorted", "text": "Project Alpha › Intake list sorted · Started",
          "ts": _at("22:31"), "history_id": "ps-e-two"}
PORTAL_STATE = {"supervisor_ready": True, "active_chat_activities_complete": True, "active_chat_activities": [],
                "task_bindings": {"e-two": {"project_id": "alpha", "chat_id": 7}},
                "projects": [{"id": "alpha", "name": "Project Alpha", "chat_id": 7}]}
IN_PORTAL = [("task:e-two", "work_card", "Continuing with the corrected list."), ("task:e-one", "work_card", "Sorting the intake list."),
        ("task:e-lead", "work_card", "Splitting the list."), (LINE, "message", "The third detail differs from the list.")]
IN_PORTAL_QUOTES = [{"chat_id": 1, "role": "user", "source": "web", "text": f"On this: {words}", "ts": _at(f"22:5{i}"),
                "history_id": f"pq-{i}", "reply_to": {"address": address, "chat_id": 1, "role": "assistant", "kind": kind,
                                                      "snippet": words}} for i, (address, kind, words) in enumerate(IN_PORTAL)]
# Every opening a press makes inside the portal: its own disclosure, the earlier episode's Details, a member opened or
# placed under its map.
OPENINGS = """() => { window.openings = [];
    const portal = document.querySelector('.chat-live-card[data-task-id="e-two"]');
    new MutationObserver((all) => all.forEach((m) => { const v = m.target.getAttribute(m.attributeName);
        if (m.attributeName === 'open' ? m.target.open : m.attributeName !== 'data-expanded' || v === '1')
            openings.push(`${m.target.dataset.taskId || m.target.dataset.episodeTask || m.target.tagName} ${m.attributeName}=${v}`); }))
        .observe(portal, {subtree: true, attributes: true, attributeFilter: ['data-expanded', 'open', 'data-map-place']}); }"""
# Where the keyboard is (a card's id, else a line's address, else its tag), whether it stands inside the portal's history,
# whether the portal opened, and the earlier episode's Details.
WHERE = """() => { const a = document.activeElement, portal = document.querySelector('.chat-live-card[data-task-id="e-two"]');
    return {at: a?.matches?.('.chat-live-card') ? a.dataset.taskId : a?.dataset?.rowAddress || a?.tagName || '',
        inside: Boolean(a && a !== portal && portal.contains(a)), opened: portal.dataset.expanded === '1',
        episode: Boolean(document.querySelector('[data-episode-task="e-one"]')?.open)}; }"""
# The shell's door to another room (app.js revealQuotedSource), which this fixture's boot leaves out: it notes the room a
# press is sent to.
DOOR = ("window.doors=[];window.door=Object.assign(async(address,chatId)=>{doors.push([address,chatId]);return {state:'found'};},"
        "{claim:()=>({navigation:0,layer:null}),current:()=>true});\n")


@pytest.mark.parametrize("engine,width,height", [("chromium", 1100, 750), ("webkit", 390, 844)])
def test_main_quotes_into_a_portal_land_on_it_or_go_to_its_room_without_opening_it(engine, width, height, monkeypatch):
    """In Main a portal's quote and its earlier attempt's land on the portal without a read. Its earlier attempt's helper
    and that helper's grandchild's line are its room's: their quotes open, read or pick nothing in Main, and the portal
    stays shut throughout. The read answers as the host does (docs/CLIENT_CONTRACT.md "Around a task", "Around an exact
    row"): a moved task names no room (`{state: moved, task_id}`), so the helper's quote says so in a toast and goes
    nowhere; a moved row names its room (`chat_id`), so the line's quote goes there."""
    playwright = _skip_without_smoke()
    rows = _history(EPISODES) + [PORTAL] + IN_PORTAL_QUOTES
    monkeypatch.setattr(card_b, "BOOT", card_b.BOOT.replace("const handlers", DOOR + "const handlers", 1)
                        .replace("openDashboardTab(){},", "openDashboardTab(){},revealQuotedSource:window.door,", 1))
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=width < 500, rows=rows,
                                                       state=json.loads(json.dumps(PORTAL_STATE))) as room:
        page, reads = room["page"], []

        def around(route):
            asked = parse_qs(urlparse(route.request.url).query).get("around")
            if not asked:
                return route.fallback()
            reads.extend(asked)
            anchor = ({"state": "moved", "task_id": asked[0][5:]} if asked[0].startswith("task:")
                      else {"state": "moved", "row_address": asked[0], "chat_id": 7})
            route.fulfill(content_type="application/json", body=json.dumps(
                {"messages": [], "progress": [], "has_more": False, "anchor": anchor}))

        page.route("**/api/chat/history*", around)
        page.locator('#chat-messages > .chat-live-card[data-task-id="e-two"][data-portal="1"]').wait_for()
        _settle(page)
        seen = {"held": page.evaluate("""() => { const p = document.querySelector('.chat-live-card[data-task-id="e-two"]');
            return [Boolean(p.querySelector('[data-episode-task="e-one"] .chat-subagents[data-subagents-for="e-one"] '
                + '.chat-live-card[data-task-id="e-lead"]')), p.contains(document.querySelector('[data-row-address="task:e-one"]'))]; }"""),
                "draws": page.evaluate("a => a.map((x) => chat.drawsSource(x))", [address for address, _, _ in IN_PORTAL])}
        for i, (address, _, words) in enumerate(IN_PORTAL):
            if i:
                room["load"]()  # read afresh: nothing a press before opened or picked
                _settle(page)
            page.evaluate(OPENINGS)
            page.evaluate("() => document.querySelectorAll('.toast').forEach((t) => t.remove())")
            del reads[:]
            page.locator(".chat-bubble.user", has_text=f"On this: {words}").locator(".chat-quote-main").press("Enter")
            if address in ("task:e-two", "task:e-one"):
                page.wait_for_function("() => document.activeElement?.dataset?.taskId === 'e-two'")
            elif address == LINE:
                page.wait_for_function("() => doors.length")  # the row's room is named: the shell is sent there
            else:
                page.wait_for_selector(".toast-words")  # the task's room is not named: only the words say so
            page.wait_for_timeout(400)
            seen[address] = {**page.evaluate(WHERE), "openings": page.evaluate("() => openings"), "reads": list(reads),
                             "rooms": page.evaluate("() => doors"),
                             "toasts": page.evaluate("() => [...document.querySelectorAll('.toast-words')].map((t) => t.textContent.trim())")}
            if shot := _evidence(f"task-map/{engine}-{width}-portal-quote-{i}.png"):
                page.screenshot(path=shot)
        shut = {"inside": False, "opened": False, "episode": False, "openings": [], "toasts": []}
        assert seen == {"held": [True, False], "draws": [True, True, False, False],
                        "task:e-two": {"at": "e-two", **shut, "reads": [], "rooms": []},
                        "task:e-one": {"at": "e-two", **shut, "reads": [], "rooms": []},
                        "task:e-lead": {"at": seen["task:e-lead"]["at"], **{**shut, "toasts": ["This work is in another room."]},
                                        "reads": ["task:e-lead"], "rooms": []},
                        LINE: {"at": seen[LINE]["at"], **shut, "reads": [LINE], "rooms": [[LINE, 7]]}}, seen


# Whether a bubble stands inside the feed's box.
ON_SCREEN = """(b) => { const r = b.getBoundingClientRect(), f = document.getElementById('chat-messages').getBoundingClientRect();
    return r.bottom > f.top && r.top < f.bottom; }"""


@pytest.mark.parametrize("engine,width,height", [("chromium", 1100, 750), ("webkit", 390, 844)])
def test_main_quotes_into_an_earlier_attempt_whose_successor_moved_alone(engine, width, height, monkeypatch):
    """The scene above, read as the host answers it: only the next attempt is bound to its Project, so the earlier
    attempt's helper and its grandchild's line are Main's, found here (tests/test_history_reply_navigation.py
    ::test_a_next_attempt_moved_alone_leaves_its_earlier_attempts_helper_line_found_in_main), while the portal holds them
    shut. Neither can be shown: one read, and the reader is told so where they pressed, the quote still before them.
    Nothing opens and no room is entered."""
    playwright = _skip_without_smoke()
    rows = _history(EPISODES) + [PORTAL] + IN_PORTAL_QUOTES
    monkeypatch.setattr(card_b, "BOOT", card_b.BOOT.replace("const handlers", DOOR + "const handlers", 1)
                        .replace("openDashboardTab(){},", "openDashboardTab(){},revealQuotedSource:window.door,", 1))
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=width < 500, rows=rows,
                                                       state=json.loads(json.dumps(PORTAL_STATE))) as room:
        page, reads = room["page"], []

        def around(route):
            asked = parse_qs(urlparse(route.request.url).query).get("around")
            if not asked:
                return route.fallback()
            reads.extend(asked)
            anchor = ({"state": "found", "task_id": asked[0][5:], "history_id": "h-task"} if asked[0].startswith("task:")
                      else {"state": "found", "row_address": asked[0], "chat_id": 1, "history_id": "h-line"})
            route.fulfill(content_type="application/json", body=json.dumps({
                "messages": rows, "progress": [], "has_more": False, "page_cursor": "around", "next_cursor": None,
                "window": {"complete": True}, "anchor": anchor, "coverage": {
                    "v": 1, "view": "cards-b", "upper": {"chat": len(rows), "progress": 0},
                    "spans": {"chat": {"from": 0, "to": len(rows), "chain": "around", "gaps": []}, "progress": None}}}))

        page.route("**/api/chat/history*", around)
        page.locator('#chat-messages > .chat-live-card[data-task-id="e-two"][data-portal="1"]').wait_for()
        _settle(page)
        seen = {}
        for i, (address, _, words) in enumerate(IN_PORTAL[2:], start=2):
            if i > 2:
                room["load"]()
                _settle(page)
            page.evaluate(OPENINGS)
            page.evaluate("() => document.querySelectorAll('.toast').forEach((t) => t.remove())")
            del reads[:]
            quote = page.locator(".chat-bubble.user", has_text=f"On this: {words}")
            quote.scroll_into_view_if_needed()
            quote.locator(".chat-quote-main").press("Enter")
            page.wait_for_selector(".toast-words")
            page.wait_for_timeout(400)
            seen[address] = {**page.evaluate(WHERE), "openings": page.evaluate("() => openings"), "reads": list(reads),
                             "rooms": page.evaluate("() => doors"),
                             "toasts": page.evaluate("() => [...document.querySelectorAll('.toast-words')].map((t) => t.textContent.trim())"),
                             "quote": quote.evaluate(ON_SCREEN)}
            if shot := _evidence(f"task-map/{engine}-{width}-earlier-attempt-quote-{i}.png"):
                page.screenshot(path=shot)
        still = {"at": "BUTTON", "inside": False, "opened": False, "episode": False, "openings": [], "rooms": [], "quote": True,
                 "toasts": ["The quoted message cannot be shown in an available room."]}
        assert seen == {"task:e-lead": {**still, "reads": ["task:e-lead"]}, LINE: {**still, "reads": [LINE]}}, json.dumps(seen)
