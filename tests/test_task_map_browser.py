"""The subagent map in the real shell and chat module (docs/DESIGN.md §5 "The subagent map", the owner's A2 "Развилка"),
over static gateway data: synthetic frames only, no runtime and no account.

A reader reaches any member, the last of a wide team and a grandchild included, by the fork's rows and the Team list,
its field and its Last, and comes back by Back, Root and the fork's centre, with a mouse, a finger and the keyboard; Back
gives the list back with its words, its scroll and its keyboard. The member read in the root's place keeps its place
through its own ending, a background arrival, a Reply and another pick; a quote brings it back. A settled team waits
behind its Team door unless its reader holds it; a live grandchild brings the fork back. The root's words flow around
the fork (stand above it on a narrow card), its commands in the band under both, its money in its Details while the map
stands; its words growing move no row of the fork, and a member picked under its open Details comes into view. Beside
its standing map its chip's line leaves the team to the map, its telemetry counts its external runs and Turn into
project is a named glyph; Team and Back keep its card where its reader holds it. Under its name a row says what its
member said last, and fifty phrases, a wait and an ending move no row and make none anew; a team larger than four names
three and leaves the last row to the rest, whose number and names make the door's and which opens the same list. After a
reload the rows say what the real server's own page and state say of every helper; a lost connection takes a row's reason. A
background arrival keeps the fork its reader reads and fills only a free row, the line read below it staying where it is;
a member read that came to lead a team opens it from its own card. A quote of a line or a card in an earlier episode opens that episode and
selects the member that holds it, never its ancestor. Each member keeps its own Details through other picks and a late
answer of the nested-cards setting. A row only picks, never the root's row menu or its swipe to Reply; a pick holds the
reading place even at the live edge; the arrows only move the keyboard, which a pick takes along at once and which never
takes over words its reader selected before the map landed; a late parent takes in the read grandchild and the keyboard
its row had; the map's own words follow the language while members' names stay their authors', and a map that changed
while hidden draws its present once shown. A tenth-generation member read on a phone keeps all but 40px of its root's
reading width, with its way up inside the map.

Every mark on the map is its card's own (status_mark.js), a bud included; system colours keep the buds and the member
read; the door closes the list it opened. Back to reading after a later pick, or after a read let its page go, shows
again the line its reader left, in the member that holds it. An earlier episode's member lands from another room's read
with its successor opened, its hidden shell's quote lands on that successor, and its container stays where it stands
through later frames. In Main, read afresh and with nothing picked, quotes of an earlier attempt, of its helper and of a
grandchild's line land on the successor shown, that helper under its map and that line, with no read; later frames keep
the line where its reader reads it, its member picked, the keyboard and the words selected on it. A row says what its
card says: the acting model after a fallback, at once when that model alone changes, the card's own word where two routes
share a short name, a twin's short id and the owner's move a screen reader hears on the chip; once its run ends, a root
names its own last solve response, never a session it started. A late parent, its card shown before or first brought by
the lineage, keeps the keyboard and the selection inside the cards it takes in, its map reading the card that holds
them; a newer place of the reader's stays theirs, a member either map still reads that its reader came back to (its
Details door or its selected words) is read on whatever the other map picked later, and a keyboard outside both stays
where it is. A Team list its reader holds open keeps a settling tree open until it closes, the keyboard then on its door;
a lead's Team door opens no row menu of its root. The keyboard its reader takes while the map moves (to the composer, a
card's Details or the Team door) stays there when it lands. In Main a portal is its work's one card: a quote of it or of
the earlier attempt folded into it lands on it shut, and one of that attempt's helper or line goes to its room, opening
nothing on the way. Back to a helper's line whose work went on in a next attempt that moved to a Project lands on that
portal shut too, whether that attempt came before or after its reader left, and after the team's page was let go (the
server then refuses its old cursor), also when that attempt began only after the page went, found by the work facts
alone; with nothing tying that attempt to the work, Back says the earlier place is no longer loaded and lands nowhere.
A settled member's row says Done with warnings or a failure, and the Team door marks beside its count who waits for the
owner, else a failure, live and folded; the Team list keeps the member its reader reads and the keyboard through endings,
an input method's keys and Back, and a map mounted again draws its curves and its list anew.
"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from ouroboros import dialogue_store
from ouroboros.project_dialogue import build_owner_message_ref
from ouroboros.task_results import write_task_result
from ouroboros.terminal_time import terminal_time_patch
from supervisor import message_bus
import tests.test_task_card_b_browser as card_b
from tests._phone_touch import touch
from tests._queue_state import gateway, make_queue_ready  # noqa: F401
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


# What one root's map shows: its Team door, whether its fork or its Team list stands (else it waits behind the door), the
# member read under the map, every member's place, what the fork's rows and centre say, and where the keyboard is. The map
# stands in its root's card, or in the card of the member read there in its place, its open fork in the head on a wide card
# and after its foot otherwise; an earlier episode's heads its own container in its successor's history.
MAP = """id => {
    const box = document.querySelector(`.chat-subagents[data-map][data-subagents-for="${id}"]`);
    const map = box?.parentElement.querySelector(`.task-map[data-map-for="${id}"]`);
    if (!map) return null;
    const card = box.parentElement.matches('.chat-live-card') && box.parentElement.dataset.taskId === id ? box.parentElement : null;
    const page = map.querySelector('.task-map-page'), roster = map.querySelector('.task-map-roster');
    const hub = page.querySelector('.task-map-hub'), door = (card || map).querySelector(`[data-team="${id}"]`);
    const r = (el) => { if (!el || !el.getClientRects().length) return null; const b = el.getBoundingClientRect();
        return {l: b.left, t: b.top, r: b.right, b: b.bottom, w: b.width, h: b.height}; };
    const shown = !map.hidden && !page.hidden, listed = !map.hidden && !roster.hidden;
    const members = [...box.querySelectorAll('.chat-live-card.subagent')];
    const plate = members.find((m) => m.dataset.mapPlace === 'plate');
    const rows = shown ? [...page.querySelectorAll('.task-map-rows > .task-map-row')] : [];
    const centre = shown ? hub.dataset.hub || hub.dataset.member || '' : '';
    const cut = (el) => Boolean(el) && (el.scrollWidth > el.clientWidth + 1 || el.scrollHeight > el.clientHeight + 1);
    const lines = (el) => Math.round(el.clientHeight / parseFloat(getComputedStyle(el).lineHeight) * 100) / 100;
    const key = (n) => n.dataset.member || n.dataset.kind;   // a member's row by its id, a larger team's last one `more`
    const nodes = {};
    for (const n of rows) {
        const [name, tail, line, said, model] = ['name', 'tail', 'line', 'said', 'model'].map((part) => n.querySelector(`.task-map-${part}`));
        const m = r(model);
        // `shown`: the model where it stands on the row's line (one that does not fit beside the words is under it).
        nodes[key(n)] = {name: name.textContent + tail.textContent, tail: tail.textContent, said: said.textContent, model: model.textContent,
            shown: m && m.t < r(line).b - 1 ? model.textContent : '', label: n.getAttribute('aria-label') || '', cut: cut(name),
            nameLines: lines(name), lines: lines(line), buds: n.querySelectorAll('.task-map-bud').length,
            out: [tail, said, m && m.t < r(line).b - 1 ? model : null].some((el) => r(el) && r(el).r > r(n).r + 0.5) || (tail.textContent && cut(tail)),
            harness: Boolean(n.querySelector('.task-map-token > svg.task-map-mark > path')),
            basis: n.querySelector('.task-map-token')?.dataset.model || ''};
    }
    if (centre) nodes[centre] = {centre: true, current: hub.hasAttribute('data-current'), label: hub.getAttribute('aria-label') || '',
        harness: Boolean(hub.querySelector('.task-map-token > svg.task-map-mark > path')),
        basis: hub.querySelector('.task-map-token')?.dataset.model || ''};
    const own = (a) => !('animationName' in a) && !('transitionProperty' in a);   // the map's own motion, no CSS loop
    const head = plate?.querySelector(':scope > .chat-live-summary-button'), lead = page.querySelector('.task-map-lead');
    const at = document.activeElement, mine = at && map.contains(at) ? at.closest('[data-member], [data-hub]') : null;
    return {
        state: card?.dataset.taskMap || '', open: shown && page.getClientRects().length > 0,
        list: listed && roster.getClientRects().length > 0,
        door: door?.getAttribute('aria-label') || '', expanded: door?.getAttribute('aria-expanded') === 'true',
        sel: listed ? roster.querySelector('.task-map-member[aria-pressed="true"]')?.dataset.member || ''
            : shown ? rows.find((n) => n.getAttribute('aria-pressed') === 'true')?.dataset.member
                || (hub.hasAttribute('data-current') ? centre : '') : '',
        plate: plate?.dataset.taskId || '', plateExpanded: plate?.dataset.expanded === '1',
        head: r(head), title: r(head?.querySelector('[data-live-title]')), chip: r(head?.querySelector('[data-live-phase]')),
        places: Object.fromEntries(members.map((m) => [m.dataset.taskId, m.dataset.mapPlace || ''])),
        drawn: centre ? [centre, ...rows.map(key)] : [],
        listed: listed ? [...roster.querySelectorAll('.task-map-member')].map((n) => n.dataset.member) : [],
        lead: shown && !lead.hidden ? lead.textContent : '',
        focus: mine ? mine.dataset.member || mine.dataset.hub || '' : '',
        moving: (map.getAnimations ? map.getAnimations({subtree: true}) : []).filter(own).length,
        box: r(box), map: r(map), fork: r(page.querySelector('.task-map-fork')), card: r(card), nodes,
    };
}"""
FEED = """() => { const f = document.querySelector('#chat-messages').getBoundingClientRect(); return {t: f.top, b: f.bottom}; }"""
# The feed's reading floor: its bottom less the composer floating over it (its scroll padding).
FLOOR = """() => { const f = document.querySelector('#chat-messages');
    return f.getBoundingClientRect().bottom - (parseFloat(getComputedStyle(f).scrollPaddingBottom) || 0); }"""
# The Team list's own scroll: at its end, at its top.
LIST = "document.querySelector('.task-map-roster:not([hidden]) > .task-map-list')"
LIST_END = "() => { const b = " + LIST + "; return Boolean(b) && b.scrollHeight > b.clientHeight + 1 && b.scrollTop + b.clientHeight >= b.scrollHeight - 1; }"
LIST_TOP = "() => { const b = " + LIST + "; return Boolean(b) && b.scrollTop <= 1; }"
# What the list's jump says (Last or Top), for where its scroll stands.
JUMP_SAYS = "w => document.querySelector('.task-map-roster:not([hidden]) [data-last]:not([hidden])')?.textContent.trim() === w"
TAB_STOPS = """() => [...(""" + LIST + """).querySelectorAll('.task-map-member[tabindex="0"]')].map(b => b.dataset.member)"""
# Where the keyboard is: the page, the composer, a Team door, the map's Back, the fork's centre or a row by its member (the
# rest's by `more`), a card's Details by its card, the Team list's field.
KEYS_AT = """() => { const a = document.activeElement;
    if (!a || a === document.body) return 'page';
    if (a.matches('#chat-input')) return 'composer';
    if (a.matches('[data-team]')) return 'Team door';
    if (a.matches('.task-map-hub')) return `centre ${a.dataset.hub || a.dataset.member}`;
    if (a.matches('.task-map-row, .task-map-member')) return `row ${a.dataset.member || a.dataset.kind}`;
    if (a.matches('.task-map-find input')) return 'field';
    if (a.matches('.task-map-jump')) return 'list jump';
    if (a.closest('.task-map [data-back], .chat-live-summary > [data-back]')) return 'Back';
    if (a.matches('[data-live-disclosure]')) return `Details ${a.closest('.chat-live-card').dataset.taskId}`;
    return a.tagName; }"""
# From the reader's next `kind` event on (once the map has answered it), the map's own motion holds until RESUME.
HOLD_NEXT = """([root, kind]) => document.addEventListener(kind, () => {
    const map = document.querySelector(`.task-map[data-map-for="${root}"]`);
    window.held = map.getAnimations({subtree: true}).filter((a) => !('animationName' in a) && !('transitionProperty' in a));
    window.held.forEach((a) => a.pause()); }, {once: true})"""
RESUME = "() => { const n = (window.held || []).length; (window.held || []).forEach((a) => a.play()); window.held = []; return n; }"
# Resolves once the feed's scroll has stood still for six frames (a smooth scroll that brings a card into view has ended).
SCROLL_REST = """() => new Promise((done) => { const f = document.querySelector('#chat-messages');
    let last = f.scrollTop, same = 0;
    const step = () => { same = f.scrollTop === last ? same + 1 : 0; last = f.scrollTop;
        if (same >= 6) done(true); else requestAnimationFrame(step); };
    requestAnimationFrame(step); })"""


def _map(page, root):
    return page.evaluate(MAP, root)


# `‹` on the card of the member read, first in its status row; the fork's centre brings the root back.
WAY_BACK = ".chat-live-summary > [data-back]:visible"


def _centre(page, root):
    return page.locator(f'.task-map[data-map-for="{root}"] .task-map-hub')


def _row(page, root, member):
    """The fork's row of `member` on `root`'s map."""
    return page.locator(f'.task-map[data-map-for="{root}"] .task-map-rows > .task-map-row[data-member="{member}"]')


def _door(page, root):
    return page.locator(f'[data-team="{root}"]')


def _at_rest(page, root):
    """The map of `root` once a gesture's motion has landed (whatever it landed on)."""
    page.wait_for_function("root => { const f = (" + MAP + ")(root); return !f || !f.moving; }", arg=root)
    page.wait_for_timeout(200)   # the keyboard and a member's card brought into view follow the landing
    page.evaluate(SCROLL_REST)
    _settle(page)
    return _map(page, root)


def _plate_is(page, root, member):
    """Waits for `member` read under `root`'s map and for the pick's motion to end, when the keyboard lands."""
    page.wait_for_function("([root, id]) => { const f = (" + MAP + ")(root); return f && f.plate === id; }", arg=[root, member])
    return _at_rest(page, root)


def _landed(page, root):
    """`root`'s map once what it took in has landed, whichever member it reads then (_plate_is waits for one)."""
    _settle(page)
    return _at_rest(page, root)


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


def _named(facts, long=()):
    """Every row says its member (DESIGN §5): its name in at most two lines, which a long name (each of `long`) fills,
    under it one line, always one high, nothing past the row's own edge; its model, where it stands there, whole and the
    one its accessible name says, which says its name and its words whole too and never calls a request less."""
    for member, node in facts["nodes"].items():
        if node.get("centre"):
            continue
        assert node["nameLines"] == 2 if member in long else node["nameLines"] in (1, 2), (member, node)
        assert node["lines"] == 1 and not node["out"] and "req." not in node["said"] + node["model"], (member, node)
        assert node["label"].startswith(node["name"]) and node["shown"] in node["label"], (member, node)
        assert node["basis"] != "requested" or "requested" in node["label"], (member, node)


def _team_at_work():
    """The census that confirms the wide team's root and everyone in it still at work: whoever arrives first, the first of
    them and their lead come before the others."""
    state = _live("m-root")
    state["active_chat_activities"] += [
        {"activity_id": kid, "chat_id": 1, "kind": "managed_task", "phase": "working", "started_at": _epoch("22:31"),
         "parent_task_id": parent, "root_task_id": "m-root"}
        for kid, parent in [(f"h{i:02d}", "m-root") for i in range(12)] + [(f"g{j:02d}", "h02") for j in range(4)]]
    return state


def _whole(facts):
    """Every row says its member (_named), its name whole in its lines."""
    _named(facts)
    assert not [member for member, node in facts["nodes"].items() if not node.get("centre") and node["cut"]], facts["nodes"]


WATCH_MAP_WRITES = """root => {
    const writes = [], observer = new MutationObserver(records => writes.push(...records));
    const opts = {attributes: true, childList: true, characterData: true, subtree: true};
    observer.observe(document.querySelector(`.task-map[data-map-for="${root}"]`), opts);
    observer.observe(document.querySelector(`[data-team="${root}"]`), opts);
    window.readMapWrites = () => {
        const records = [...writes, ...observer.takeRecords()];
        observer.disconnect();
        return records.map(r => [r.type, r.target.nodeName, r.attributeName]);
    };
}"""


def test_a_clipped_team_ancestor_leaves_room_for_its_path_sign():
    playwright = _skip_without_smoke()
    state = _live("m-root")
    lead = "Outer lead for reviewing the route descriptions across the northern and southern survey groups"
    with playwright.sync_playwright() as pw, card_room(pw, "webkit", "light", 390, 844, coarse=True, state=state) as room:
        page = room["page"]
        room["emit"]([_say("m-root", "Reviewing trail descriptions.", _at("22:30"), cancelable=True),
                      _kid("m-a", "m-root", "m-root", lead, "running", "Splitting the routes.", _at("22:31")),
                      _kid("m-b", "m-a", "m-root", "Trail lead", "running", "Picking a trail.", _at("22:32")),
                      _kid("m-c", "m-b", "m-root", "Reader", "running", "Reading the route.", _at("22:33"))])
        page.evaluate("giveState", with_work_fields(state))
        _door(page, "m-root").tap()
        row = page.locator('.task-map[data-map-for="m-root"] .task-map-member[data-member="m-c"]')
        row.wait_for()
        steps = row.locator('.task-map-from > span')
        assert steps.all_text_contents() == [lead, "Trail lead"]
        assert f"under {lead} › Trail lead" in row.get_attribute("aria-label")
        # The CSS content was already present: distinguish a sign laid out beyond the clipped name from the same sign
        # painted inside the clipped box. The reserved strip and the next step both have to fit within the path.
        facts = steps.first.evaluate("""step => {
            const name = step.firstElementChild || step;
            const edge = step.getBoundingClientRect().right;
            const next = step.nextElementSibling.getBoundingClientRect();
            return { cut: name.scrollWidth > name.clientWidth + 1, mark: getComputedStyle(step, '::after').content,
                reserved: edge - name.getBoundingClientRect().right, fits: step.scrollWidth <= step.clientWidth + 1
                    && edge <= next.left + 1 && next.right <= step.parentElement.getBoundingClientRect().right + 1 };
        }""")
        assert facts["cut"] and facts["mark"] == '" ›"' and facts["reserved"] > 1 and facts["fits"], facts


@pytest.mark.parametrize("engine,theme,width,height,coarse", [
    ("chromium", "dark", 1100, 900, False), ("webkit", "light", 390, 844, True)])
def test_the_team_list_reaches_the_last_helper_and_a_grandchild_and_back(engine, theme, width, height, coarse):
    playwright = _skip_without_smoke()
    later = [f"m-later-{i}" for i in range(6)]
    state = _team_at_work()
    state["active_chat_activities"] += _live(*later)["active_chat_activities"]
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, width, height, coarse=coarse, state=state) as room:
        page = room["page"]
        frames = _team()
        room["emit"](frames[:5])   # the root and its first four helpers, before a reader sees the larger team
        page.evaluate("giveState", with_work_fields(state))
        press = (lambda target: target.tap()) if coarse else (lambda target: target.click())
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="m-root"]')
        door, roster = _door(page, "m-root"), page.locator('.task-map[data-map-for="m-root"] .task-map-roster')
        listed = lambda member: roster.locator(f'.task-map-member[data-member="{member}"]')  # noqa: E731
        back = page.locator(WAY_BACK)

        def repeat_unchanged():
            page.evaluate(WATCH_MAP_WRITES, "m-root")
            room["emit"]([frames[-1]])  # g24, already completed
            # Force the normal observer/render path even if chat deduplicates the replay at ingress. Its facts are unchanged.
            page.locator('.chat-live-card[data-task-id="g24"]').evaluate(
                "c => c.setAttribute('data-subagent', c.getAttribute('data-subagent'))")
            _settle(page)
            writes = page.evaluate("() => window.readMapWrites()")
            assert not writes, writes

        second = _row(page, "m-root", "h01")
        second.scroll_into_view_if_needed()
        first = _map(page, "m-root")
        assert first["drawn"] == ["m-root", "h00", "h01", "h02", "h03"], first
        row = second.element_handle()
        # The team grows past four: the fork names three of the root's own team in its order, the lead whose team still
        # works among them, and its last row stands for the rest.
        room["emit"](frames[5:])
        page.wait_for_function("() => (" + MAP + ")('m-root')?.door === 'Team, 63 subagents'")
        assert _map(page, "m-root")["drawn"] == ["m-root", "h00", "h01", "h02", "more"], _map(page, "m-root")
        page.evaluate(WATCH_MAP_WRITES, "m-root")
        # The second row's member now finishes: a fresh ranking would prefer another working helper.
        room["emit"]([_done("h01", _at("22:53"))])
        second.locator('.task-map-badge [data-hue="ok"]').wait_for(state="attached", timeout=5000)
        assert ["attributes", "BUTTON", "aria-label"] in page.evaluate("() => window.readMapWrites()")
        facts = _map(page, "m-root")
        # The door counts the whole tree (its 38 helpers and 25 grandchildren), and so do the three names and the number
        # of the rest; the lead's buds are the first of its team.
        assert facts["open"] and facts["state"] == "fork" and facts["door"] == "Team, 63 subagents", facts
        assert facts["drawn"] == ["m-root", "h00", "h01", "h02", "more"] and facts["sel"] == "m-root", facts
        assert facts["nodes"]["more"]["label"].startswith("More subagents, 60 — "), facts["nodes"]["more"]
        assert second.evaluate("(current, first) => current === first", row), facts
        assert facts["plate"] == "" and facts["nodes"]["h02"]["buds"] == 4, facts
        _named(facts)
        if shot := _evidence(f"task-map/{engine}-{width}-held-fork.png"):
            page.screenshot(path=shot)
        # A repeat away from the fork, then the same repeat with the reader back on its second row.
        room["emit"]([_say(task, f"Later note {i}, about another part of the work. " * 8,
                           _at(f"23:0{i}"), cancelable=True) for i, task in enumerate(later)])
        page.locator(f'.chat-live-card[data-task-id="{later[-1]}"]').scroll_into_view_if_needed()
        page.wait_for_function("() => (" + MAP + ")('m-root').map?.b <= (" + FEED + ")().t")
        repeat_unchanged()
        second.scroll_into_view_if_needed()
        second.focus()
        repeat_unchanged()
        assert second.evaluate("(current, first) => current === first && current === document.activeElement", row)

        # The whole team by name, in the card's width: it opens at its first member, a grandchild saying the one place
        # it hangs from; Last takes it to the end and Top back again.
        press(door)
        roster.wait_for()
        facts = _map(page, "m-root")
        assert facts["state"] == "team" and facts["expanded"] and len(facts["listed"]) == 63, facts
        assert facts["listed"][0] == "h00" and facts["listed"][-1] == "h37", facts["listed"]
        # Its way down is its leads' words alone; style.css draws each step's › (no typed sign, #4373 item 8).
        assert listed("g00").locator(".task-map-from").text_content() == LEAD
        assert listed("g00").locator(".task-map-from > span").evaluate("s => getComputedStyle(s, '::after').content") == '" ›"'
        _at_rest(page, "m-root")
        repeat_unchanged()
        jump = roster.locator("[data-last]")
        press(jump)
        page.wait_for_function(LIST_END)
        page.wait_for_function(JUMP_SAYS, arg="Top")
        press(jump)
        page.wait_for_function(LIST_TOP)
        page.wait_for_function(JUMP_SAYS, arg="Last")
        # The reader's own scroll says itself too: Top at the end, Last once it leaves it.
        page.evaluate("() => { const b = " + LIST + "; b.scrollTop = b.scrollHeight; }")
        page.wait_for_function(JUMP_SAYS, arg="Top")
        page.evaluate("() => { " + LIST + ".scrollTop -= 80; }")
        page.wait_for_function(JUMP_SAYS, arg="Last")
        press(jump)
        page.wait_for_function(LIST_END)
        page.wait_for_function(JUMP_SAYS, arg="Top")
        if shot := _evidence(f"task-map/{engine}-{width}-team-list.png"):
            page.screenshot(path=shot)
        # A finger in Safari leaves the keyboard where it was, where Playwright's WebKit takes it to the row: the phone
        # presses the row without moving it, so the way back has to know the row the pick came from.
        if coarse:
            listed("h37").dispatch_event("click")
        else:
            press(listed("h37"))
        facts = _plate_is(page, "m-root", "h37")
        assert facts["state"] == "fork" and facts["sel"] == "h37" and facts["focus"] == "h37", facts
        assert facts["drawn"] == ["m-root", "h00", "h02", "h37", "more"], facts   # in the place of the one that ended

        # Back gives the list back at its end, Top said, the keyboard on the row it was picked from.
        press(back)
        page.wait_for_function(LIST_END)
        facts = _at_rest(page, "m-root")
        assert facts["state"] == "team" and facts["plate"] == "", facts
        end = page.evaluate("() => { const b = " + LIST + "; return [b.scrollTop, b.clientHeight, b.scrollHeight, "
                            "(" + JUMP_SAYS + ")('Top'), (" + KEYS_AT + ")()]; }")
        assert end[2] > end[1] + 1 and end[0] + end[1] >= end[2] - 1 and end[3:] == [True, "row h37"], end
        assert jump.is_visible()
        if shot := _evidence(f"task-map/{engine}-{width}-return-end.png"):
            page.screenshot(path=shot)
        page.wait_for_function("() => !(" + LIST + ").hasAttribute('data-scroll-below')")
        assert page.evaluate(TAB_STOPS) == ["h37"]
        repeat_unchanged()

        # Back keeps the Tab stop even after focus moves to Find and a live repaint arrives.
        field = roster.locator(".task-map-find input")
        field.focus()
        repeat_unchanged()
        assert page.evaluate(TAB_STOPS) == ["h37"]
        page.keyboard.press("ArrowDown")
        assert page.evaluate(KEYS_AT) == "row h37"
        # Find by name, Enter picks the first match; Back restores the query and the keyboard.
        press(field)
        page.keyboard.type("packet 2")
        page.wait_for_function("() => (" + MAP + ")('m-root').listed.length === 5")
        assert _map(page, "m-root")["listed"] == ["g20", "g21", "g22", "g23", "g24"]
        page.keyboard.press("Enter")
        facts = _plate_is(page, "m-root", "g20")
        assert facts["places"]["h02"] == "path" and facts["drawn"][:2] == ["m-root", "g00"] and facts["lead"] == LEAD, facts
        press(back)
        page.wait_for_function("() => (" + MAP + ")('m-root').list")
        facts = _at_rest(page, "m-root")
        assert field.input_value() == "packet 2" and facts["listed"] == ["g20", "g21", "g22", "g23", "g24"], facts
        assert page.evaluate(KEYS_AT) == "field"
        # Escape clears the field first, then goes home.
        page.keyboard.press("Escape")
        page.wait_for_function("() => (" + MAP + ")('m-root').listed.length === 63")
        page.keyboard.press("Escape")
        page.wait_for_function("() => (" + MAP + ")('m-root').open")
        facts = _at_rest(page, "m-root")
        assert facts["sel"] == "m-root" and facts["plate"] == "", facts

        # The lead: its card in the root's place, its door its own team's; the fork it stands in stays, its row pressed.
        before = _map(page, "m-root")["drawn"]
        press(_row(page, "m-root", "h02"))
        facts = _plate_is(page, "m-root", "h02")
        assert facts["door"] == "Team, 25 subagents" and facts["lead"] == "" and facts["sel"] == "h02", facts
        assert facts["drawn"] == before and facts["nodes"]["h02"]["buds"] == 4, (before, facts)
        repeat_unchanged()
        # Read in the root's place, its name stands on a line of its own under its state, as the root's does.
        assert facts["title"]["t"] >= facts["chip"]["b"] and facts["title"]["r"] <= facts["head"]["r"] + 0.5, facts
        if shot := _evidence(f"task-map/{engine}-{width}-lead.png"):
            card.screenshot(path=shot)

        press(door)
        roster.wait_for()
        facts = _map(page, "m-root")
        assert len(facts["listed"]) == 25 and roster.locator("[data-all]").is_visible(), facts
        assert roster.locator(".task-map-owner").text_content() == LEAD
        press(jump)
        page.wait_for_function(LIST_END)
        press(listed("g24"))
        facts = _plate_is(page, "m-root", "g24")
        assert facts["places"]["h02"] == "path" and facts["sel"] == "g24" and facts["focus"] == "g24", facts
        # Only its request names a grandchild's executor so far: its token stands unlit and its accessible name says so.
        node = facts["nodes"]["g24"]
        assert node["basis"] == "requested" and node["harness"] and node["model"] == "opus-5-5" \
            and "requested claude-opus-5-5" in node["label"], node
        if shot := _evidence(f"task-map/{engine}-{width}-grandchild.png"):
            card.screenshot(path=shot)

        # Up again: `‹` leads to the lead, whose own team the fork draws, in the fork it stands in; the centre goes home.
        assert facts["drawn"] == ["m-root", "g00", "g01", "g24", "more"] and facts["lead"] == LEAD, facts
        assert facts["nodes"]["more"]["label"].startswith("More subagents, 22 — "), facts["nodes"]["more"]   # its own team's
        _named(facts)
        press(back)
        facts = _plate_is(page, "m-root", "h02")
        assert facts["places"]["g24"] == "off" and facts["drawn"] == before and facts["lead"] == "", facts
        press(_centre(page, "m-root"))
        page.wait_for_function("() => !document.querySelector('[data-map-place=\"plate\"]')")
        facts = _at_rest(page, "m-root")
        assert facts["sel"] == "m-root" and set(facts["places"].values()) == {"off"}, facts

        # Leave the long list by a task reference while Top has the keyboard. An intervening short Team hides that
        # control and resets scroll; two keyboard returns must land on the original Top, even with reduced motion.
        page.emulate_media(reduced_motion="reduce")
        room["emit"]([_kid("h03-tail", "h03", "m-root", "One follow-up", "running", "Checking a route.", _at("23:06"))])
        page.wait_for_function("() => (" + MAP + ")('m-root').door === 'Team, 64 subagents'")
        press(door)
        jump.press("Enter")
        page.wait_for_function(LIST_END)
        assert page.evaluate(KEYS_AT) == "list jump"
        assert page.evaluate("async () => (await chat.revealSource('task:h03'))?.state") == "found"
        _plate_is(page, "m-root", "h03")
        press(door)
        assert _at_rest(page, "m-root")["listed"] == ["h03-tail"]
        assert not jump.is_visible()
        page.keyboard.press("Escape")
        _plate_is(page, "m-root", "h03")
        back.press("Enter")
        page.wait_for_function(LIST_END)
        page.wait_for_function(JUMP_SAYS, arg="Top")
        assert page.evaluate(KEYS_AT) == "list jump"
        page.wait_for_function("() => !(" + LIST + ").hasAttribute('data-scroll-below')")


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


@pytest.mark.parametrize("engine,theme,width,height,coarse,reading_line", [
    pytest.param("chromium", "light", 1100, 750, False, False, id="chromium-light-1100-750-False"),
    pytest.param("webkit", "dark", 390, 844, True, False, id="webkit-dark-390-844-True"),
    pytest.param("chromium", "light", 1100, 750, False, True, id="chromium-line"),
    pytest.param("webkit", "dark", 390, 844, True, True, id="webkit-line"),
])
def test_the_read_helper_keeps_its_place_through_its_end_an_arrival_a_reply_and_a_quote(engine, theme, width, height, coarse, reading_line):
    playwright = _skip_without_smoke()
    state = _live("r-root", *(f"r-later-{i}" for i in range(6)))
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, width, height, coarse=coarse, state=state) as room:
        page = room["page"]
        room["emit"](_read_scene())
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        a = page.locator('.chat-live-card[data-task-id="r-a"]')
        pick_on_map(page, "r-a")
        a.locator(":scope > .chat-live-summary-button [data-live-disclosure]").click()
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"r-a\"]').dataset.expanded === '1'")
        # The reader reads A's report, its card's head near the feed's top.
        page.evaluate("""() => { const f = document.querySelector('#chat-messages');
            const head = document.querySelector('.chat-live-card[data-task-id="r-a"] > .chat-live-summary-button');
            f.scrollTop += head.getBoundingClientRect().top - f.getBoundingClientRect().top - 40; }""")
        _settle(page)
        feed, facts = page.evaluate(FEED), _map(page, "r-root")
        head, drawn = page.evaluate(HEAD, "r-a"), facts["drawn"]
        assert facts["plate"] == "r-a" and feed["t"] < head < page.evaluate(FLOOR), (feed, facts)
        # The feed holds its first readable block. If that's the heading, new facts below it may move the notes.
        # Separately read a note at the edge: its position, not the heading above, must then survive the reflow.
        if reading_line:
            page.evaluate(UNDER_BAR, ["r-a", "Row block 9"])
            _settle(page)
            lines = page.evaluate(LINES, "r-a")
            report_line = next((k for k in lines if k.startswith("Row block 9")), None)
            assert report_line and page.evaluate(HEAD, "r-a") < feed["t"], lines

        def assert_reader():
            if reading_line:
                current = page.evaluate(LINES, "r-a")
                assert report_line in current and abs(current[report_line] - lines[report_line]) <= 1, (lines, current)
            else:
                assert abs(page.evaluate(HEAD, "r-a") - head) <= 1

        # A ends: the same members stay and the reader's line holds.
        room["emit"]([_kid("r-a", "r-root", "r-root", READER_A, "completed", "All blocks match.", _at("22:45"),
                           model="kimi-k3.1", status="completed", result="All ten blocks match the ledger."),
                      _done("r-a", _at("22:45"), tool_calls=12, duration_sec=240, **_cost(1.07))])
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"r-a\"]').dataset.finished === '1'")
        _row(page, "r-root", "r-a").locator('.task-map-badge [data-hue="ok"]').wait_for(state="attached")
        _settle(page)
        facts = _map(page, "r-root")
        assert facts["plate"] == "r-a" and facts["plateExpanded"] and facts["drawn"] == drawn, facts
        # Its row says its report, as its card does; the model has no room beside it here, and the row's name says it.
        node = facts["nodes"]["r-a"]
        assert node["said"] == "All ten blocks match the ledger." and node["shown"] == "" and "kimi-k3.1" in node["label"], node
        assert_reader()
        ended_fork = facts["fork"]["h"]

        # Three helpers arrive in the background: the door counts them, the fork keeps the member read and gives its free
        # row above the reader to the rest, and the reader's line stays where it is.
        page.evaluate(AT_ONCE, [_kid(f"r-n{i}", "r-root", "r-root", f"Late reader {i}", "running", "Starting.",
                                     _at(f"22:46:0{i}"), model="glm-5.3") for i in range(3)])
        page.wait_for_function("() => (" + MAP + ")('r-root').door === 'Team, 6 subagents'")
        _settle(page)
        facts = _map(page, "r-root")
        assert "r-a" in facts["drawn"] and len(facts["drawn"]) == 5 and facts["plate"] == "r-a", facts
        # While the reader may see the fork its rows stay; out of view it names the ones at work (forkAway).
        assert facts["drawn"][-1] == "more" and (reading_line or facts["drawn"][:-1] == drawn), (drawn, facts)
        assert facts["nodes"]["more"]["label"].startswith("More subagents, 3 — "), facts["nodes"]["more"]
        assert facts["fork"]["h"] > ended_fork, facts
        assert_reader()

        # An ordinary Reply quotes A; the reader then reads B; pressing the quote brings A back under the map.
        a.locator(":scope > .chat-live-summary-button [data-live-title]").click(button="right", position={"x": 20, "y": 8})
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


# ---- 3. A settled team waits behind its Team door, unless its reader holds it ----------------------------------------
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
def test_a_settled_team_waits_behind_its_door_unless_its_reader_holds_it(engine, theme, width, height, coarse):
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, width, height, coarse=coarse) as room:
        page = room["page"]
        press = (lambda target: target.tap()) if coarse else (lambda target: target.click())
        room["emit"](FOLD + FOLD_ROOT_END)
        _settle(page)
        facts = _map(page, "f-root")
        assert facts["open"] and facts["state"] == "fork" and facts["door"] == "Team, 2 subagents", facts  # Y still works

        # The reader holds the last live helper: its ending neither folds what they read nor moves their keyboard.
        pick_on_map(page, "f-y")
        assert _plate_is(page, "f-root", "f-y")["focus"] == "f-y"
        room["emit"](FOLD_Y_END)
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"f-y\"]').dataset.finished === '1'")
        _settle(page)
        facts = _map(page, "f-root")
        assert facts["open"] and facts["plate"] == "f-y" and facts["focus"] == "f-y", facts
        # Their own way back lets it wait behind its door, the keyboard on that door.
        press(page.locator(WAY_BACK))
        page.wait_for_function("() => (" + MAP + ")('f-root').state === 'fold'")
        facts = _at_rest(page, "f-root")
        assert not facts["open"] and facts["plate"] == "" and page.evaluate(KEYS_AT) == "Team door", facts

        # Read again, the settled tree waits behind its door: no fork, no member's card, no room taken.
        room["rows"][:] = _history(FOLD + FOLD_ROOT_END + FOLD_Y_END)
        room["load"]()
        page.locator('#chat-messages > .chat-live-card[data-task-id="f-root"]').wait_for()
        _settle(page)
        facts = _map(page, "f-root")
        assert facts["state"] == "fold" and not facts["open"] and facts["plate"] == "" and facts["box"] is None, facts
        assert facts["door"] == "Team, 2 subagents" and not facts["expanded"], facts
        if shot := _evidence(f"task-map/{engine}-{width}-fold.png"):
            page.locator('#chat-messages > .chat-live-card[data-task-id="f-root"]').screenshot(path=shot)

        # A grandchild that still works brings the fork back, a bud on its lead's row; once it settles the team waits again.
        room["emit"](GRAND)
        page.wait_for_function("() => (" + MAP + ")('f-root')?.open")
        _settle(page)
        facts = _map(page, "f-root")
        assert facts["door"] == "Team, 3 subagents" and facts["nodes"]["f-x"]["buds"] == 1, facts
        room["emit"](GRAND_END)
        page.wait_for_function("() => (" + MAP + ")('f-root')?.state === 'fold'")
        # Its door opens the whole list in the card; pressed again, the team waits behind it again.
        press(_door(page, "f-root"))
        page.wait_for_function("() => (" + MAP + ")('f-root')?.list")
        facts = _at_rest(page, "f-root")
        assert facts["listed"] == ["f-x", "f-g", "f-y"] and facts["expanded"] and facts["plate"] == "", facts
        press(_door(page, "f-root"))
        page.wait_for_function("() => (" + MAP + ")('f-root')?.state === 'fold'")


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


# ---- 6. A gesture moves the fork in frames; arrivals above the reader keep its line ----------------------------------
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


# The map's own motion over `n` frames: how many frames it moved in, and how many different sets of curves it drew.
FLIGHT = """([root, n]) => new Promise((done) => { const map = document.querySelector(`.task-map[data-map-for="${root}"]`);
    const own = (a) => !('animationName' in a) && !('transitionProperty' in a), seen = new Set();
    let fly = 0;
    const step = () => { fly += map.getAnimations({subtree: true}).some(own) ? 1 : 0;
        seen.add(map.querySelector('.task-map-wires').innerHTML);
        if (--n > 0) requestAnimationFrame(step); else done({curves: seen.size, fly}); };
    requestAnimationFrame(step); })"""
# Presses `to` (a control of the map) in the first frame the map still moves: whether it moved then.
MID_FLIGHT = """([root, to]) => new Promise((done) => { const map = document.querySelector(`.task-map[data-map-for="${root}"]`);
    const own = (a) => !('animationName' in a) && !('transitionProperty' in a);
    let wait = 60;
    const step = () => { const moving = map.getAnimations({subtree: true}).some(own);
        if (!moving && --wait > 0) { requestAnimationFrame(step); return; }
        map.querySelector(to)?.click(); done(moving); };
    requestAnimationFrame(step); })"""
# The map at rest: what still moves, a curve broken or missing for a row, and the member read.
AT_REST = """root => { const map = document.querySelector(`.task-map[data-map-for="${root}"]`);
    const own = (a) => !('animationName' in a) && !('transitionProperty' in a);
    const rows = [...map.querySelectorAll('.task-map-rows > .task-map-row')].map((b) => b.dataset.member || b.dataset.kind);
    const paths = [...map.querySelectorAll('.task-map-wires > path')];
    return {moving: map.getAnimations({subtree: true}).filter(own).length,
        broken: paths.filter((p) => /NaN|Infinity/.test(p.getAttribute('d') || 'NaN') || !(p.getTotalLength() > 0)).length,
        curves: paths.map((p) => p.dataset.for).join() === rows.join(),
        sel: map.querySelector('.task-map-row[aria-pressed="true"]')?.dataset.member
            || map.querySelector('.task-map-hub[data-current]')?.dataset.hub || ''}; }"""
ROW_TOP = """id => document.querySelector(`.chat-live-card[data-task-id="${id}"] [data-live-title]`).getBoundingClientRect().top"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_gesture_moves_the_fork_in_frames_and_arrivals_above_the_reader_keep_its_line(engine):
    playwright = _skip_without_smoke()
    state = _live("w-root", "t-root", *(f"w-later-{i}" for i in range(8)))
    with playwright.sync_playwright() as pw, card_room(pw, engine, "dark", 390, 844, coarse=True, state=state) as room:
        page = room["page"]
        room["emit"](_atlas())
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        back = page.locator(WAY_BACK)
        at_rest = f"() => !({AT_REST})('w-root').moving"

        # A lead picked moves nothing. A member of its team picked in its list: the fork draws that team, whose members
        # enter beside their curves, through many frames; a press while the fork still moves lands whole; reduced motion
        # lands at once.
        _row(page, "w-root", "l2").tap()
        flight = page.evaluate(FLIGHT, ["w-root", 12])
        assert not flight["fly"] and flight["curves"] <= 2, flight
        page.wait_for_function(at_rest)
        assert page.evaluate(AT_REST, "w-root") == {"moving": 0, "broken": 0, "curves": True, "sel": "l2"}
        _door(page, "w-root").tap()
        page.locator('.task-map[data-map-for="w-root"] .task-map-member[data-member="c00"]').tap()
        flight = page.evaluate(FLIGHT, ["w-root", 30])
        assert flight["fly"] >= 6 and flight["curves"] >= 6, flight
        page.wait_for_function(at_rest)
        assert page.evaluate(AT_REST, "w-root") == {"moving": 0, "broken": 0, "curves": True, "sel": "c00"}
        back.tap()
        assert page.evaluate(MID_FLIGHT, ["w-root", '.task-map-row[data-member="l1"]']) is True
        page.wait_for_function(at_rest)
        assert page.evaluate(AT_REST, "w-root") == {"moving": 0, "broken": 0, "curves": True, "sel": "l1"}
        page.emulate_media(reduced_motion="reduce")
        back.tap()
        flight = page.evaluate(FLIGHT, ["w-root", 12])
        assert not flight["fly"] and flight["curves"] <= 2, flight
        assert page.evaluate(AT_REST, "w-root") == {"moving": 0, "broken": 0, "curves": True, "sel": "w-root"}
        page.emulate_media(reduced_motion="no-preference")

        # Read below another root's fork: helpers arriving under it fill its free rows, the last of them then the rest's,
        # and its door counts them all, while the line its reader reads stays where it is; its list names every one.
        room["emit"](_trail())
        page.evaluate("""() => document.querySelector('.chat-live-card[data-task-id="w-later-6"] [data-live-title]')
            .scrollIntoView({block: 'center', behavior: 'instant'})""")
        _settle(page)
        facts, line = _map(page, "t-root"), page.evaluate(ROW_TOP, "w-later-6")
        assert facts["map"]["b"] <= page.evaluate(FEED)["t"], facts
        for i in range(2, 6):
            room["emit"]([_kid(f"t{i}", "t-root", "t-root", f"Trail section {i}", "running", "Looking at the route.",
                               _at(f"22:52:0{i}"), model="glm-5.3")])
            page.wait_for_function("n => (" + MAP + ")('t-root').door === `Team, ${n} subagents`", arg=i + 1)
            _settle(page)
            assert abs(page.evaluate(ROW_TOP, "w-later-6") - line) <= 0.5, i
        assert _map(page, "t-root")["drawn"] == ["t-root", "t0", "t1", "t2", "more"]
        _door(page, "t-root").scroll_into_view_if_needed()
        _door(page, "t-root").tap()
        page.wait_for_function("() => (" + MAP + ")('t-root').list")
        assert _map(page, "t-root")["listed"] == [f"t{i}" for i in range(6)]


# ---- 7. A member's row only picks, and a pick holds the reading place ------------------------------------------------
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
def test_a_members_row_only_picks_and_the_pick_holds_the_reading_place(engine, width, height, coarse):
    playwright = _skip_without_smoke()
    state = _live("k-root")
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=coarse, state=state) as room:
        page = room["page"]
        room["emit"](_edge_scene())
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        targets = {"k-root": page.locator('.task-map[data-map-for="k-root"] .task-map-hub'), "k-b": _row(page, "k-root", "k-b")}

        # The fork's centre is the root's own token and keeps the root's row menu; a member's row opens none, by its
        # button, a long press or the menu key, so no Reply or Stop of the root is offered while a member is pointed at.
        for member, opens in (("k-root", True), ("k-b", False)):
            target = targets[member]
            if coarse:
                assert page.evaluate(HOLD, target.element_handle()) is opens, member
            else:
                target.click(button="right")
                page.wait_for_timeout(400)
                assert page.evaluate(ROW_MENU) is opens, member
            page.keyboard.press("Escape")
            page.wait_for_function(f"() => !({ROW_MENU})()")
            target.focus()
            page.keyboard.press("Shift+F10")
            page.wait_for_timeout(300)
            assert page.evaluate(ROW_MENU) is opens, member
            page.keyboard.press("Escape")
            page.wait_for_function(f"() => !({ROW_MENU})()")

        # At the live edge, a pick keeps the map where it was pressed, the member's card standing over it or beside it;
        # a new neighbour does not take it away; ↓ follows the edge again.
        page.locator("#chat-scroll-bottom").evaluate("b => b.classList.contains('visible') && b.click()")
        page.wait_for_function(AT_END)
        _settle(page)
        top = _map(page, "k-root")["fork"]["t"]
        (_row(page, "k-root", "k-a").tap if coarse else _row(page, "k-root", "k-a").click)()
        facts = _plate_is(page, "k-root", "k-a")
        assert page.evaluate(FEED)["t"] <= facts["head"]["t"] <= facts["fork"]["t"] and abs(facts["fork"]["t"] - top) <= 1, (top, facts)
        top = facts["fork"]["t"]
        room["emit"]([_say("k-next", "A later and unrelated delivery note.", _at("22:58"), model="model-bravo-5.5")])
        page.locator('.chat-live-card[data-task-id="k-next"]').wait_for(state="attached")
        _settle(page)
        assert abs(_map(page, "k-root")["fork"]["t"] - top) <= 2 and not page.evaluate(AT_END)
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
    document.addEventListener('pointerdown', (e) => { const t = e.target.closest('[data-member], [data-hub]');
        finger.presses.push(t ? t.dataset.member || t.dataset.hub : ''); }); }"""
ANSWERED = """() => ({rows: [...new Set(finger.rows.splice(0))], menu: Boolean(document.querySelector('.chat-row-menu')),
    quote: document.querySelector('#chat-input-reply')?.textContent || ''})"""


def test_a_finger_on_a_member_never_answers_for_its_root():
    """A phone's real finger, pulled left past the reply point from a member's row or held on it, quotes nothing, moves
    no card and opens no menu; the page hears its press like any other and a tap still picks. The same pull on the root and
    on its neighbour quotes each of them."""
    playwright = _skip_without_smoke()
    state = _live("k-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 390, 844, coarse=True, state=state) as room:
        page = room["page"]
        room["emit"](_edge_scene())
        page.evaluate("giveState", with_work_fields(state))
        page.evaluate(WATCH)

        def finger(target, hold_ms=40, move=None):
            target.scroll_into_view_if_needed()
            _settle(page)
            box = target.bounding_box()
            touch(page, box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, hold_ms, move)
            page.wait_for_timeout(400)   # a pulled row is back at rest (chat_row_swipe.js)
            return page.evaluate(ANSWERED)

        left, member = (-110, 0), _row(page, "k-root", "k-b")
        for gesture in ({"move": left}, {"hold_ms": 700}):
            assert finger(member, **gesture) == {"rows": [], "menu": False, "quote": ""}, gesture
        assert page.evaluate("() => finger.presses") == ["k-b", "k-b"]
        # Headless Chromium ends a still hold as a tap, which picks; pressed again, the read leaf's row goes back home
        # (A2), so the tap below picks it from home.
        if _map(page, "k-root")["sel"] == "k-b":
            _at_rest(page, "k-root")
            member.tap()
            page.wait_for_function("root => (" + MAP + ")(root)?.sel === root", arg="k-root")
            _at_rest(page, "k-root")
        member.tap()
        assert _plate_is(page, "k-root", "k-b")["sel"] == "k-b"
        _centre(page, "k-root").tap()
        _at_rest(page, "k-root")
        for row, words in (("k-root", "Stock exports: two counts compared"), ("k-early-5", "An earlier and unrelated delivery note")):
            title = page.locator(f'#chat-messages > .chat-live-card[data-task-id="{row}"] > .chat-live-summary-button [data-live-title]')
            answer = finger(title, move=left)
            assert answer["rows"] == [row] and words in answer["quote"], answer


# ---- 8. The arrows only move the keyboard; a pick takes it along, never over words selected meanwhile ----------------
KIDS = [_kid("k-a1", "k-a", "k-root", "Row checker", "running", "Checking the rows.", _at("22:42"), model="glm-5.3"),
        _kid("k-b1", "k-b", "k-root", "Cell checker", "running", "Checking the cells.", _at("22:42:10"), model="glm-5.3")]


def test_the_arrows_only_move_the_keyboard_and_a_pick_takes_it_along_at_once():
    """The arrows walk the fork's rows and its centre without picking; Enter picks, and the keyboard stays on the row
    pressed, where an arrow goes on at once. A lead's list picks a member of its own team: while that fork still comes in,
    the keyboard stands on the member picked. Escape goes home past the lead, the keyboard on the centre."""
    playwright = _skip_without_smoke()
    state = _team_at_work()
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 900, state=state) as room:
        page = room["page"]
        room["emit"](_team())
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        page.locator('.task-map[data-map-for="m-root"] .task-map-hub').focus()
        page.keyboard.press("ArrowRight")
        page.keyboard.press("ArrowDown")
        facts = _map(page, "m-root")
        seen = {"walk": [facts["sel"], page.evaluate(KEYS_AT), facts["plate"]]}
        page.keyboard.press("Enter")
        facts = _plate_is(page, "m-root", "h01")
        seen["leaf"] = [facts["sel"], page.evaluate(KEYS_AT)]
        page.keyboard.press("ArrowDown")
        page.keyboard.press("Enter")
        facts = _plate_is(page, "m-root", "h02")
        seen["lead"] = [facts["sel"], page.evaluate(KEYS_AT), facts["lead"]]
        _door(page, "m-root").press("Enter")
        page.locator('.task-map[data-map-for="m-root"] .task-map-member[data-member="g01"]').focus()
        page.evaluate(HOLD_NEXT, ["m-root", "click"])
        page.keyboard.press("Enter")
        seen["moving"] = [bool(_map(page, "m-root")["moving"]), page.evaluate(KEYS_AT)]
        page.keyboard.press("ArrowUp")
        seen["moving"].append(page.evaluate(KEYS_AT))
        seen["moving"].append(page.evaluate(RESUME) > 0)
        facts = _plate_is(page, "m-root", "g01")
        seen["deep"] = [facts["sel"], page.evaluate(KEYS_AT), facts["lead"]]
        page.keyboard.press("Escape")
        facts = _at_rest(page, "m-root")
        seen["home"] = [facts["sel"], page.evaluate(KEYS_AT)]
        assert seen == {"walk": ["m-root", "row h01", ""], "leaf": ["h01", "row h01"], "lead": ["h02", "row h02", ""],
                        "moving": [True, "row g01", "row g00", True], "deep": ["g01", "row g00", LEAD],
                        "home": ["m-root", "centre m-root"]}, seen


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_words_selected_while_the_map_moves_to_a_pick_stay_selected_when_it_lands(engine):
    """The keyboard lands on a pointer's pick; but words its reader drags over in the picked card before the map has
    landed leave the keyboard on the page, and the landing takes it to no control of the map: a focus moved there clears
    them in WebKit. The map's motion (a team picked into from its lead's list comes in) is held while the pointer drags, so
    the drag comes first on any machine."""
    playwright = _skip_without_smoke()
    state = _live("k-root")
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](_edge_scene() + KIDS)
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        _row(page, "k-root", "k-a").click()
        _plate_is(page, "k-root", "k-a")
        _door(page, "k-root").click()
        page.wait_for_function("() => (" + MAP + ")('k-root').list")
        page.evaluate(HOLD_NEXT, ["k-root", "click"])
        page.locator('.task-map[data-map-for="k-root"] .task-map-member[data-member="k-a1"]').click()
        title = page.locator('.chat-live-card.subagent[data-task-id="k-a1"][data-map-place="plate"] > .chat-live-summary-button '
                             '[data-live-title]')
        box = title.bounding_box()
        page.mouse.move(box["x"] + 4, box["y"] + box["height"] / 2)
        page.mouse.down()
        page.mouse.move(box["x"] + min(90, box["width"] - 4), box["y"] + box["height"] / 2, steps=8)
        page.mouse.up()
        held = {"moving": bool(_map(page, "k-root")["moving"]), "words": page.evaluate("() => getSelection().toString()")}
        assert held["moving"] and held["words"], held
        assert page.evaluate(RESUME) > 0
        facts = _plate_is(page, "k-root", "k-a1")
        seen = [facts["sel"], facts["focus"], page.evaluate("() => getSelection().toString()")]
        assert seen == ["k-a1", "", held["words"]], (seen, held)


# ---- 9. A late parent takes in the grandchild its reader reads ---------------------------------------------------------
LATE = [_say("p-root", "Sorting the intake list.", _at("22:20"), suggested_name="Intake list sorted", model="model-bravo-5.5",
              cancelable=True),
        _say("p-lead", "Splitting the list.", _at("22:21"), model="claude-opus-5-5"),   # its lineage not known yet
        _kid("p-g", "p-lead", "p-root", "Detail checker", "running", "Checking one detail.", _at("22:22"), model="glm-5.3")]
LINEAGE = [_kid("p-lead", "p-root", "p-root", "Intake lead", "running", "Splitting the list.", _at("22:23"),
                model="claude-opus-5-5")]


@pytest.mark.parametrize("detour", [False, True], ids=["home", "team-detour"])
def test_a_late_parent_takes_in_the_read_grandchild_and_its_map_keeps_it(detour):
    playwright = _skip_without_smoke()
    state = _live("p-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](LATE)
        page.evaluate("giveState", with_work_fields(state))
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
        # The tree settles while it is read and stays open; home, with no earlier place kept (it was taken in), it waits
        # behind its door again.
        room["emit"]([_kid("p-g", "p-lead", "p-root", "Detail checker", "completed", "Detail fine.", _at("22:30"),
                           model="glm-5.3", status="completed", result="Detail fine."), _done("p-g", _at("22:30")),
                      _kid("p-lead", "p-root", "p-root", "Intake lead", "completed", "List split.", _at("22:31"),
                           model="claude-opus-5-5", status="completed", result="List split."), _done("p-lead", _at("22:31")),
                      _done("p-root", _at("22:32"))])
        state["active_chat_activities"] = []
        page.evaluate("giveState", with_work_fields(state))
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"p-root\"]').dataset.finished === '1'")
        _settle(page)
        facts = _map(page, "p-root")
        assert facts["open"] and facts["plate"] == "p-g", facts
        if detour:
            # Up to its lead, that lead's Team list and back to the grandchild first: home still lets the settled tree wait
            # behind its door.
            page.locator(WAY_BACK).click()
            _plate_is(page, "p-root", "p-lead")
            _door(page, "p-root").click()
            page.wait_for_function("() => (" + MAP + ")('p-root').list")
            page.locator('.task-map[data-map-for="p-root"] .task-map-member[data-member="p-g"]').click()
            _plate_is(page, "p-root", "p-g")
        _centre(page, "p-root").click()
        page.wait_for_function("() => (" + MAP + ")('p-root').state === 'fold'")
        facts = _at_rest(page, "p-root")
        assert not facts["open"] and facts["plate"] == "" and page.evaluate(KEYS_AT) == "Team door", facts


# ---- 10. The map's own words follow the language; names stay their authors'; a hidden change is drawn when shown -----
WORDS = [_say("l-root", "Checking two settings exports.", _at("22:40"), suggested_name="Two settings exports",
              model="model-bravo-5.5", cancelable=True),
         _kid("l-a", "l-root", "l-root", "Settings", "running", "Reading the first export.", _at("22:41"), model="kimi-k3.1"),
         _kid("l-b", "l-root", "l-root", "Survey ledger reader", "running", "Reading the second export.", _at("22:41:10"),
              model="claude-opus-5-5", executor_route="claude=claude-opus-5-5")]
RU = {"language": "ru", "english": False, "revision": 7, "entries": {
    "code:task.map.back": {"text": "Назад"}, "code:task.map.team": {"text": "Команда"}, "code:task.map.label": {"text": "Карта субагентов"},
    "code:task.card.turn_into_project": {"text": "Сделать проектом"},
    "Settings": {"text": "Настройки"}, "{n} unconfirmed": {"text": "не подтверждены: {n}"}}}


# Whether the curve to `id` on `root`'s fork is drawn in the fork's present layout.
CURVE = """([root, id]) => { const p = document.querySelector(`.task-map[data-map-for="${root}"] .task-map-wires > path[data-for="${id}"]`);
    return Boolean(p) && !/NaN/.test(p.getAttribute('d')) && p.getTotalLength() > 0; }"""


def test_the_maps_words_follow_the_language_and_a_hidden_change_is_drawn_once_shown():
    playwright = _skip_without_smoke()
    state, asked = _live("l-root"), _asked("l-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state, raw=asked) as room:
        page = room["page"]
        room["emit"](WORDS)
        page.evaluate("giveState", with_work_fields(state, asked))
        _settle(page)
        _door(page, "l-root").click()
        roster = page.locator('.task-map[data-map-for="l-root"] .task-map-roster')
        roster.wait_for()
        # A row says its member's state, executor and model; its name is its author's, never chrome to translate.
        assert "Claude Code" in roster.locator('.task-map-member[data-member="l-b"] .task-map-meta').text_content()
        page.evaluate("async (p) => (await import('/static/modules/i18n.js')).applyPayload(p)", RU)
        page.wait_for_function("() => document.querySelector('[data-team=\"l-root\"]')?.textContent.includes('Команда')")
        assert roster.locator('.task-map-member[data-member="l-a"] .task-map-name').text_content() == "Settings"
        # The root's Turn into project, the Projects glyph beside its map, is named and titled in the new words too.
        glyph = page.locator('#chat-messages > .chat-live-card[data-task-id="l-root"] [data-turn-into-project]')
        assert [glyph.get_attribute(name) for name in ("aria-label", "title")] == ["Сделать проектом"] * 2
        # A state's count reads as its language words it, its number where the phrase puts it.
        page.wait_for_function("() => document.querySelector('.task-map-roster:not([hidden]) .task-map-states')"
                               "?.innerText.includes('не подтверждены: 2')", timeout=5000)
        misses = page.evaluate("async () => (await import('/static/modules/i18n.js')).pendingMisses()")
        assert not any("Survey ledger reader" in m or m == "Settings" for m in misses), misses
        page.keyboard.press("Escape")
        page.wait_for_function("() => !(" + MAP + ")('l-root').list")
        facts = _at_rest(page, "l-root")
        assert facts["sel"] == "l-root" and facts["plate"] == "", facts          # said again, nothing picked
        # The way back on a helper's card is named in the new words too.
        pick_on_map(page, "l-a")
        assert page.locator(WAY_BACK).get_attribute("aria-label") == page.locator(WAY_BACK).get_attribute("title") == "Назад"
        assert page.locator('.task-map[data-map-for="l-root"] .task-map-fork').get_attribute("aria-label") == "Карта субагентов"

        # A helper arrives while the room is hidden (another page): shown again, the fork draws it and its curve.
        page.evaluate("() => { document.querySelector('#content').style.display = 'none'; }")
        room["emit"]([_kid("l-c", "l-root", "l-root", "Late ledger reader", "running", "Starting.", _at("22:42"), model="glm-5.3")])
        page.wait_for_function("() => (" + MAP + ")('l-root').door.includes('3')")   # its door, though its words are put away
        _settle(page)
        page.evaluate("() => { document.querySelector('#content').style.display = ''; }")
        page.wait_for_function(CURVE, arg=["l-root", "l-c"], timeout=5000)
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
    const map = root.querySelector('.task-map[data-map-for="d-root"]');
    const title = deep.querySelector(':scope > .chat-live-summary-button [data-live-title]');
    const out = [...map.querySelectorAll('.task-map-head > *, .task-map-lead, .task-map-fork > *, .task-map-rows > *')]
        .filter((el) => el.getClientRects().length).map((el) => [el.className.baseVal ?? el.className, r(el)])
        .filter(([, b]) => b.l < r(map).l - 0.5 || b.r > r(map).r + 0.5);
    return {messageWidth: feed.clientWidth - parseFloat(fs.paddingInlineStart || '0') - parseFloat(fs.paddingInlineEnd || '0'),
        root: r(root), deep: r(deep), map: r(map), title: r(title), titleCut: title.scrollWidth > title.clientWidth + 1,
        place: deep.dataset.mapPlace,
        rootWidth: root.getBoundingClientRect().width, deepestWidth: deep.getBoundingClientRect().width,
        overflow: deep.scrollWidth - deep.clientWidth, out,
        seen: [...map.querySelectorAll('.task-map-hub, .task-map-row')].map((n) => n.dataset.hub || n.dataset.member),
        lead: map.querySelector('.task-map-lead:not([hidden])')?.textContent || '',
        way: [...root.querySelectorAll('[data-back], [data-root], [data-parent]')].filter((el) => el.getClientRects().length).length};
}"""


@pytest.mark.parametrize("engine,width,height", [("chromium", 320, 700), ("webkit", 390, 844)])
def test_a_depth_ten_member_read_on_a_phone_keeps_its_roots_reading_width(engine, width, height):
    playwright = _skip_without_smoke()
    state = _live("d-root")
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=True, state=state) as room:
        page = room["page"]
        room["emit"](_deep())
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        pick_on_map(page, "d-10")
        _plate_is(page, "d-root", "d-10")
        facts = page.evaluate(DEPTH)
        print("DEPTH", engine, width, json.dumps(facts))
        assert facts["place"] == "plate", facts
        # The depth contract: the root reads at the feed's width and the tenth level, in its place, keeps all but 40px of it.
        assert facts["rootWidth"] >= facts["messageWidth"] * 0.95, facts
        assert facts["rootWidth"] - facts["deepestWidth"] <= 40, facts
        assert facts["overflow"] <= 1 and not facts["titleCut"], facts
        # The map draws the tenth generation under its lead's name, inside its box, and its card has the one way up.
        assert facts["seen"] == ["d-root", "d-10"] and facts["lead"] and facts["way"] == 1 and not facts["out"], facts


# ---- 12. Every mark is its card's own; the door closes the list it opened ---------------------------------------------
# Each row's mark against its card's chip (status_mark.js paints them all), each bud against the chips of its member's own
# team, and whatever else on the map would paint a state of its own.
MARKS = """root => {
    const map = document.querySelector(`.task-map[data-map-for="${root}"]`);
    const chip = (id) => { const p = document.querySelector(`.chat-live-card[data-task-id="${id}"] > .chat-live-summary-button [data-live-phase]`);
        const m = p?.querySelector(':scope > .status-mark');
        return p && !p.hidden && m && !m.hidden ? `${m.dataset.shape}/${m.dataset.hue}` : ''; };
    const mark = (el) => (el ? `${el.dataset.shape}/${el.dataset.hue}` : '');
    const wrong = [];
    for (const n of map.querySelectorAll('.task-map-rows > .task-map-row[data-member]')) {
        const id = n.dataset.member, own = mark(n.querySelector('.task-map-token > .task-map-badge > .status-mark'));
        if (own !== chip(id)) wrong.push([id, own, chip(id)]);
        const team = [...document.querySelectorAll(`.chat-subagents[data-subagents-for="${id}"] > .chat-live-card.subagent`)]
            .map((k) => chip(k.dataset.taskId) || 'none/ink');
        const buds = [...n.querySelectorAll('.task-map-bud')];
        if (buds.length !== Math.min(4, team.length)) wrong.push([id, 'buds', buds.length, team.length]);
        for (const b of buds) {
            const at = team.indexOf(mark(b));
            if (at < 0 || b.hidden || !b.getClientRects().length) wrong.push([id, mark(b)]); else team.splice(at, 1);
        }
    }
    const stray = [...map.querySelectorAll('[data-shape], [data-hue]')].filter((el) => !el.matches('.status-mark, .task-map-bud'));
    return {buds: map.querySelectorAll('.task-map-bud').length, off: [...wrong.slice(0, 4), ...stray.slice(0, 4).map((el) => el.className)]};
}"""
# In system colours: whether every filled bud is drawn in the text colour, and whether the member read is marked.
FORCED = """root => { const map = document.querySelector(`.task-map[data-map-for="${root}"]`), probe = document.createElement('span');
    probe.style.color = 'CanvasText'; document.body.append(probe);
    const ink = getComputedStyle(probe).color; probe.remove();
    const buds = [...map.querySelectorAll('.task-map-bud')].filter((b) => b.dataset.shape !== 'ring');
    const name = map.querySelector('.task-map-row[aria-pressed="true"] .task-map-name');
    return {fills: [...new Set(buds.map((b) => getComputedStyle(b).backgroundColor === ink))],
        underline: Boolean(name) && getComputedStyle(name).textDecorationLine.includes('underline')}; }"""


def test_every_mark_is_its_cards_and_the_door_closes_its_own_list():
    playwright = _skip_without_smoke()
    state = _team_at_work()
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "dark", 1100, 900, state=state) as room:
        page = room["page"]
        room["emit"](_team())
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        door = _door(page, "m-root")
        marks = page.evaluate(MARKS, "m-root")
        seen = {"home": [marks["buds"], marks["off"]]}
        # The door opens the team's list in place of the fork; pressed again, it closes it.
        door.click()
        page.wait_for_function("() => (" + MAP + ")('m-root').list")
        seen["door"] = [door.get_attribute("aria-expanded")]
        door.click()
        page.wait_for_function("() => (" + MAP + ")('m-root').open")
        seen["door"] += [_map(page, "m-root")["list"], door.get_attribute("aria-expanded")]
        # A bud follows its member's card: one of Lead C's working members ends.
        room["emit"]([_kid("g00", "h02", "m-root", "packet 00", "completed", "Checked.", _at("22:58"), model="claude-opus-5-5",
                           executor_route="claude=claude-opus-5-5", status="completed", result="Checked."), _done("g00", _at("22:58"))])
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"g00\"]').dataset.finished === '1'")
        _settle(page)
        seen["ended"] = page.evaluate(MARKS, "m-root")["off"]
        # The lead's own fork; then a leaf read beside it, in system colours.
        _row(page, "m-root", "h02").click()
        _plate_is(page, "m-root", "h02")
        seen["lead"] = page.evaluate(MARKS, "m-root")["off"]
        page.locator(WAY_BACK).click()
        _at_rest(page, "m-root")
        _row(page, "m-root", "h00").click()
        _plate_is(page, "m-root", "h00")
        page.emulate_media(forced_colors="active")
        _settle(page)
        seen["forced"] = page.evaluate(FORCED, "m-root")
        assert seen == {"home": [4, []], "door": ["true", False, "false"], "ended": [], "lead": [],
                        "forced": {"fills": [True], "underline": True}}, seen


# ---- 13. A background arrival keeps the fork its reader reads; the member read gets the door of its new team ----------
def test_an_arrival_under_the_member_read_keeps_the_fork_and_its_card_opens_its_team():
    """A pick at the live edge holds the reading place, a press on the fork's centre too: the team's list it opens under
    the root stays where it stands while a card arrives below. A child and then a grandchild arrive under the member read: the fork stays the one its reader reads, that member's row
    saying its new team by a bud and its accessible name; that team opens from the member's own card, `‹` leads from it to
    the member, and a press on its row goes home."""
    playwright = _skip_without_smoke()
    state = _live("k-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](_edge_scene())
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        page.locator("#chat-scroll-bottom").evaluate("b => b.classList.contains('visible') && b.click()")
        page.wait_for_function(AT_END)
        _settle(page)
        page.locator('.task-map[data-map-for="k-root"] .task-map-hub').click()
        page.wait_for_function("() => (" + MAP + ")('k-root').list")
        top = _at_rest(page, "k-root")["map"]["t"]   # the list under its root, where its reader now reads
        room["emit"]([_say("k-next", "A later and unrelated delivery note.", _at("22:58"), model="model-bravo-5.5")])
        page.locator('.chat-live-card[data-task-id="k-next"]').wait_for(state="attached")
        _settle(page)
        seen = {"held": [abs(_map(page, "k-root")["map"]["t"] - top) <= 2, page.evaluate(AT_END)]}
        page.keyboard.press("Escape")
        page.wait_for_function("() => (" + MAP + ")('k-root').open")

        _row(page, "k-root", "k-b").click()
        _plate_is(page, "k-root", "k-b")
        room["emit"]([_kid("k-b1", "k-b", "k-root", "Row checker", "running", "Checking the rows.", _at("22:59"), model="glm-5.3")])
        page.wait_for_function("() => (" + MAP + ")('k-root').door === 'Team, 1 subagent'")
        room["emit"]([_kid("k-b1x", "k-b1", "k-root", "Cell checker", "running", "Checking one cell.", _at("22:59:30"),
                           model="glm-5.3")])
        page.wait_for_selector('.chat-live-card[data-task-id="k-b1x"]', state="attached")
        _settle(page)
        facts = _map(page, "k-root")
        node = facts["nodes"]["k-b"]
        seen["kept"] = [facts["drawn"], facts["sel"], node["buds"], node["label"].endswith(" · 1 subagent")]
        _door(page, "k-root").click()
        page.locator('.task-map[data-map-for="k-root"] .task-map-member[data-member="k-b1"]').click()
        facts = _at_rest(page, "k-root")
        seen["opened"] = [facts["drawn"], facts["sel"], facts["lead"], facts["door"]]
        page.locator(WAY_BACK).click()
        facts = _at_rest(page, "k-root")
        seen["back"] = [facts["drawn"], facts["sel"], page.evaluate(KEYS_AT)]
        _row(page, "k-root", "k-b").click()
        facts = _at_rest(page, "k-root")
        seen["home"] = [facts["sel"], facts["door"]]
        assert seen == {"held": [True, False], "kept": [["k-root", "k-a", "k-b"], "k-b", 1, True],
                        "opened": [["k-root", "k-b1"], "k-b1", "Count reader B", "Team, 1 subagent"],
                        "back": [["k-root", "k-a", "k-b"], "k-b", "row k-b"], "home": ["k-root", "Team, 4 subagents"]}, seen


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
        page.evaluate("giveState", with_work_fields(state))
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
        page.evaluate("giveState", with_work_fields(room["state"]))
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
        page.evaluate("giveState", with_work_fields(state))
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
        page.evaluate("giveState", with_work_fields(moved))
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
    # Like a state read on the page, this snapshot supersedes a pending answer from before the move.
    page.evaluate("giveState", with_work_fields(room["state"], room["raw"]))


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
        page.evaluate("() => document.querySelector('.task-map-row[data-member=\"e-g1\"]')?.focus()")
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
# The Team list's rows: each member's name and whether its accessible words carry the owner's move its chip says.
ROWS = """() => Object.fromEntries([...document.querySelectorAll('.task-map-roster:not([hidden]) .task-map-member')].map((r) => [
    r.dataset.member, [r.querySelector('.task-map-name').textContent,
    (r.getAttribute('aria-label') || '').includes('Something here waits for you')]]))"""
# The next fallback: the acting model alone changes.
NEXT = {**FELL, "model": "anthropic::claude-fable-5.2", "role": "fallback:1"}
# What else of the root's card its map reads (its chip, its name, its line and its team's box), from now on: none of it
# moves when the model alone changes.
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
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        # While a member of its team is read, the fork's centre is the root's own token, said with its card's facts: after a
        # fallback it names the model that acts, as its card's model fact does; twins their short ids.
        _row(page, "s-root", "s-c").click()
        nodes = _plate_is(page, "s-root", "s-c")["nodes"]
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
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        label = _map(page, "s-root")["nodes"]["s-root"]["label"]
        seen["alone"] = {"token": [m in label for m in ("claude-fable-5.2", "claude-opus-5.5")], **page.evaluate(MODEL_LINE_FACTS, "s-root")}
        page.evaluate(OWNER, "s-c")
        page.wait_for_timeout(400)
        _settle(page)
        seen["owner"] = "Something here waits for you" in _map(page, "s-root")["nodes"]["s-c"]["label"]
        _centre(page, "s-root").click()
        _door(page, "s-root").click()
        page.locator('.task-map[data-map-for="s-root"] .task-map-roster:not([hidden])').wait_for()
        seen["rows"] = page.evaluate(ROWS)
        page.keyboard.press("Escape")
        page.wait_for_function("() => (" + MAP + ")('s-root').open")
        _row(page, "s-root", "s-c").click()
        _plate_is(page, "s-root", "s-c")
        # Two routes of one source share a short name: the root names the acting one in its card's own word for it.
        state["active_chat_activities"][0]["lead"] = SHARED
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        word = page.evaluate(CARD_MODEL, "s-root")
        seen["shared"] = word in _map(page, "s-root")["nodes"]["s-root"]["label"].split(" — ")[-1].split(" · ")
        # Its run ends with its own last solve response recorded: the root names its card's fact while the card keeps one,
        # else that response, never the session its run started.
        room["emit"]([_done("s-root", _at("22:50"), model_execution=SOLVED)])
        page.wait_for_function("() => document.querySelector('#chat-messages > .chat-live-card[data-task-id=\"s-root\"]').dataset.finished === '1'")
        _settle(page)
        label, word = _map(page, "s-root")["nodes"]["s-root"]["label"], page.evaluate(CARD_MODEL, "s-root")
        seen["settled"] = [(word or "claude-fable-5.2") in label.split(" — ")[-1].split(" · "), "Codex" in label,
                           "gpt-6.2-astra" in label]
        assert seen == {"root": [True, False], "twins": ["planner (11112222)", "planner (33334444)"], "session": [True, False],
                        "alone": {"token": [True, False], "card": True, "line": [True, True], "moved": []}, "owner": True,
                        "rows": {"11112222": ["planner (11112222)", False], "33334444": ["planner (33334444)", False],
                                 "s-c": ["Ledger reader", True]}, "shared": True, "settled": [True, False, False]}, (seen, nodes, label)


# ---- 17. A late parent keeps the reading place inside the cards it takes in ----------------------------------------------
DETAIL = "Checking one detail."
# Selects `words` in the first shown text of a card's own that holds them (a map standing in it says them too).
SELECT = """([id, words]) => { const card = document.querySelector(`.chat-live-card[data-task-id="${id}"]`);
    const walk = document.createTreeWalker(card, NodeFilter.SHOW_TEXT);
    for (let t = walk.nextNode(); t; t = walk.nextNode()) { const at = t.data.indexOf(words);
        if (at >= 0 && t.parentElement.getClientRects().length && !t.parentElement.closest('.task-map')) { getSelection().setBaseAndExtent(t, at, t, at + words.length); return true; } }
    return false; }"""
# Where the keyboard is (the card and whether it is that card's own Details door, shown) and the words still selected.
PLACE = """() => { const a = document.activeElement, card = a?.closest?.('.chat-live-card');
    return {card: card?.dataset.taskId || '', door: Boolean(a?.matches?.('[data-live-disclosure]')) && a.closest('.chat-live-summary-button')?.parentElement === card,
        shown: Boolean(a?.getClientRects?.().length), words: getSelection().toString()}; }"""
APPENDIX = [_say("q-lead", "Reading the appendix.", _at("22:24"), model="claude-opus-5-5")]   # its lineage not known yet
APPENDIX_LINEAGE = [_kid("q-lead", "p-root", "p-root", "Appendix reader", "running", "Reading the appendix.", _at("22:25"),
                         model="claude-opus-5-5")]
# Selects the whole name of a card and returns it.
TITLE = """id => { const t = document.querySelector(`.chat-live-card[data-task-id="${id}"] [data-live-title]`);
    getSelection().selectAllChildren(t); return t.textContent; }"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("root_shown", [True, False], ids=["root-shown", "root-new"])
def test_a_late_parent_keeps_the_keyboard_and_selection_inside_the_cards_it_takes_in(root_shown, engine):
    playwright = _skip_without_smoke()
    state = _live("p-root")
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, state=state) as room:
        page = room["page"]
        # The root's card stands in the feed before its coordinator's lineage arrives, or that lineage first brings it.
        # The appendix reader's name is already its role, so it reads the same as a member: only its place changes.
        named = [_say("q-lead", "Reading the appendix.", _at("22:24"), model="claude-opus-5-5", suggested_name="Appendix reader")]
        room["emit"]((LATE if root_shown else LATE[1:]) + named)
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        # The reader opens the read grandchild's report, keeps its Details door and selects its line, then presses that
        # door again and holds it while the lineage comes: a press holds helpers' paint, never the cards a parent takes
        # in, so the door, its keyboard and the words stand at once. A context menu then takes the press over.
        pick_on_map(page, "p-g")
        _plate_is(page, "p-lead", "p-g")
        door = page.locator('.chat-live-card[data-task-id="p-g"] > .chat-live-summary-button [data-live-disclosure]')
        door.click()
        page.mouse.down()
        door.focus()
        assert page.evaluate(SELECT, ["p-g", DETAIL])
        seen = {"root": page.locator('#chat-messages .chat-live-card[data-task-id="p-root"]').count()}
        room["emit"](LINEAGE)
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"p-lead\"]')"
                               ".parentElement.dataset.subagentsFor === 'p-root'")
        seen["held"] = page.evaluate(PLACE)
        if shot := _evidence(f"task-map/{engine}-1100-late-parent-held-{'shown' if root_shown else 'new'}-root.png"):
            page.screenshot(path=shot)
        page.evaluate("() => window.dispatchEvent(new MouseEvent('contextmenu'))")
        seen["grandchild"] = [_landed(page, "p-root")["plate"], page.evaluate(PLACE)]
        page.mouse.move(5, 5)   # released away from the door, so that release clicks nothing the reader holds
        page.mouse.up()
        # A card with no team of its own, its whole name selected, the keyboard on its Details door (or nowhere), taken in
        # the same way: the map reads it, and the reader's newer place stays theirs, never the line selected before. Its
        # name moves into its identity row, the words selected and the keyboard with it.
        appendix = page.locator('#chat-messages > .chat-live-card[data-task-id="q-lead"] > .chat-live-summary-button [data-live-disclosure]')
        appendix.click()
        appendix.focus()
        if not root_shown:
            page.evaluate("() => document.activeElement?.blur()")
        title = page.evaluate(TITLE, "q-lead")
        assert title, title
        room["emit"](APPENDIX_LINEAGE)
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"q-lead\"]')"
                               ".parentElement.dataset.subagentsFor === 'p-root'")
        seen["card"] = [_landed(page, "p-root")["plate"], page.evaluate(PLACE)]
        assert seen == {"root": int(root_shown), "held": {"card": "p-g", "door": True, "shown": True, "words": DETAIL},
                        "grandchild": ["p-g", {"card": "p-g", "door": True, "shown": True, "words": DETAIL}],
                        "card": ["q-lead", {"card": "q-lead" if root_shown else "", "door": root_shown, "shown": True,
                                            "words": title}]}, seen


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
        page.evaluate("giveState", with_work_fields(state))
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


def test_a_late_parent_keeps_the_team_list_its_reader_came_back_to():
    """The map that takes a coordinator in reads on where its reader is in its own Team list (under its root's foot,
    outside its cards' box), though the coordinator's own map picked later: the list stays open, the keyboard on its row."""
    playwright = _skip_without_smoke()
    state = _live("p-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](LATE + APPENDIX + APPENDIX_LINEAGE)
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        _door(page, "p-root").click()
        page.wait_for_function("() => (" + MAP + ")('p-root').list")
        pick_on_map(page, "p-g")   # the newer pick, in the coordinator's own map
        _plate_is(page, "p-lead", "p-g")
        page.locator('.task-map[data-map-for="p-root"] .task-map-member[data-member="q-lead"]').focus()
        room["emit"](LINEAGE)
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"p-lead\"]')"
                               ".parentElement.dataset.subagentsFor === 'p-root'")
        facts = _landed(page, "p-root")
        assert facts["list"] and sorted(facts["listed"]) == ["p-g", "p-lead", "q-lead"] and facts["plate"] == "", facts
        assert page.evaluate(KEYS_AT) == "row q-lead"


@pytest.mark.parametrize("selected,grows", [("p-lead", False), ("p-g", False), ("p-g", True)],
                         ids=["centre-becomes-row", "centre-stays-centre", "centre-stays-after-child-arrives"])
def test_a_late_parent_keeps_the_focused_centres_member_for_the_next_enter(selected, grows):
    playwright = _skip_without_smoke()
    state = _live("p-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](LATE + APPENDIX + APPENDIX_LINEAGE)
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        pick_on_map(page, "q-lead")
        _plate_is(page, "p-root", "q-lead")
        if selected == "p-lead":
            page.locator('.task-map[data-map-for="p-lead"] .task-map-hub').focus()
            page.keyboard.press("Enter")
            page.wait_for_function("() => (" + MAP + ")('p-lead').list")
            page.keyboard.press("Escape")
        else:
            pick_on_map(page, "p-g")
            _plate_is(page, "p-lead", "p-g")
            if grows:
                room["emit"]([_kid("p-gc", "p-g", "p-root", "Second checker", "running", "Checking the detail again.",
                                   _at("22:22:50"), model="glm-5.3")])
                _row(page, "p-lead", "p-g").locator(".task-map-buds").wait_for()
            _row(page, "p-lead", "p-g").focus()
            page.keyboard.press("ArrowLeft")
        page.wait_for_function("() => (" + KEYS_AT + ")() === 'centre p-lead'")
        source_fork = _map(page, "p-lead")["drawn"]

        room["emit"](LINEAGE)
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"p-lead\"]')"
                               ".parentElement.dataset.subagentsFor === 'p-root'")
        facts = _landed(page, "p-root")
        received_fork = facts["drawn"]
        before = (facts["plate"], facts["drawn"][0], page.evaluate(KEYS_AT))
        # Press the key where the browser left it, without focusing a locator.
        page.keyboard.press("Enter")
        facts = _at_rest(page, "p-root")
        assert facts["drawn"] and not facts["list"], (before, facts["listed"], page.evaluate(KEYS_AT))
        after = (facts["plate"], facts["drawn"][0], page.evaluate(KEYS_AT))
        # The centre is the receiving root's own now. Read there, the coordinator is a row; its grandchild's card has `‹`,
        # the way to the coordinator, which is where the keyboard on its centre goes on.
        if selected == "p-lead":
            assert (before, after) == (("p-lead", "p-root", "row p-lead"), ("", "p-root", "row p-lead"))
        else:
            assert (before, after) == (("p-g", "p-root", "Back"), ("p-lead", "p-root", "row p-lead"))
        if grows:
            assert received_fork[1:] == source_fork[1:]


@pytest.mark.parametrize("later_pick,away,jump", [(False, False, False), (True, False, False), (False, True, False),
                                               (False, False, True)],
                         ids=["only-pick", "returned-after-other-pick", "scrolled-away-from-keyboard", "jump-focused"])
def test_a_late_parent_carries_the_coordinators_open_team_list_its_words_and_keyboard(later_pick, away, jump):
    """The coordinator's own Team list (every helper under it, each with its way down) stands open when its lineage
    arrives, its words finding one of its eight helpers and that helper's own helper, the keyboard on the nested one's
    row: the map that takes the coordinator in opens its whole tree, which holds them now, with the same words, the same
    rows found and the keyboard on the same row (task_map.js listOf, adopt), never its reader dropped back on a fork or
    on the coordinator's direct helpers alone. That remains the reader's place if they picked in the receiving map in
    between and returned to this list without making another pick. A reader who scrolled away from the focused row
    keeps that row's keyboard focus and the reading position independently."""
    playwright = _skip_without_smoke()
    state = _live("p-root")
    crew = [_kid(f"p-h{i}", "p-lead", "p-root", f"Helper {i}", "running", "Checking its part.", _at(f"22:22:{i * 3:02d}"),
                 model="glm-5.3") for i in range(14 if away or jump else 8)]
    crew.append(_kid("p-h6c", "p-h6", "p-root", "Helper 6 checker", "running", "Checking its part again.", _at("22:22:40"),
                     model="glm-5.3"))
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]

        def way(root):   # the nested helper's way down in `root`'s list, its leads' names
            return page.locator(f'.task-map[data-map-for="{root}"] .task-map-member[data-member="p-h6c"] .task-map-from > span'
                                ).all_text_contents()

        room["emit"](LATE[:2] + crew + (APPENDIX + APPENDIX_LINEAGE if later_pick else []))
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        _door(page, "p-lead").click()
        page.wait_for_function("() => (" + MAP + ")('p-lead').list")
        if later_pick:
            pick_on_map(page, "q-lead")
            _plate_is(page, "p-root", "q-lead")
        roster = page.locator('.task-map[data-map-for="p-lead"] .task-map-roster')
        field = roster.get_by_role("searchbox")
        if jump:
            roster.locator("[data-last]").press("Enter")
            page.wait_for_function(JUMP_SAYS, arg="Top")
            assert page.evaluate(KEYS_AT) == "list jump"
        elif away:
            field.focus()
            page.keyboard.press("ArrowDown")
            assert roster.locator('[data-member="p-h0"]').evaluate("b => b.matches(':focus-visible')")
            page.evaluate(TO_EDGE, ["p-h6", -12])
            _settle(page)
            at = page.evaluate(ROW_AT, "p-h6")
            assert abs(at + 12) <= 1 and page.evaluate(KEYS_AT) == "row p-h0", at
        else:
            field.fill("Helper 6")
            page.wait_for_function("() => (" + MAP + ")('p-lead').listed.join() === 'p-h6,p-h6c'")
            assert way("p-lead") == ["Helper 6"]
            roster.locator('[data-member="p-h6c"]').focus()
        room["emit"](LINEAGE)
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"p-lead\"]')"
                               ".parentElement.dataset.subagentsFor === 'p-root'")
        facts = _landed(page, "p-root")
        if jump:
            received = page.locator('.task-map[data-map-for="p-root"] .task-map-roster [data-last]')
            assert facts["list"] and facts["listed"][0] == "p-lead", facts
            assert received.is_visible() and received.evaluate("b => b === document.activeElement"), page.evaluate(KEYS_AT)
            # New ancestry can change row heights. The name agrees with the end actually reached in the receiving list.
            page.wait_for_function("() => (" + LIST + ").hasAttribute('data-scroll-below') === "
                                   "(" + LIST + ").scrollHeight - (" + LIST + ").clientHeight - (" + LIST + ").scrollTop > 1")
            assert page.evaluate(JUMP_SAYS, "Top" if page.evaluate(LIST_END) else "Last")
            return
        if away:
            assert facts["list"] and facts["listed"][0] == "p-lead", facts
            moved = page.evaluate(ROW_AT, "p-h6")
            assert abs(moved - at) <= 1 and page.evaluate(KEYS_AT) == "row p-h0", (at, moved, page.evaluate(KEYS_AT))
            return
        words = page.locator('.task-map[data-map-for="p-root"] .task-map-find input').input_value()
        assert facts["list"] and facts["listed"] == ["p-h6", "p-h6c"] and words == "Helper 6", (facts, words)
        result = page.locator('.task-map[data-map-for="p-root"] .task-map-member[data-member="p-h6c"]')
        assert result.is_visible() and result.evaluate("row => row === document.activeElement"), page.evaluate(KEYS_AT)
        # Its way down now starts under the root that took the coordinator in: the coordinator, then its helper.
        assert len(way("p-root")) == 2 and way("p-root")[-1] == "Helper 6", way("p-root")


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
        page.evaluate("giveState", with_work_fields(state))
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


# ---- 18. A lead's Team door is not its root's row; an open Team list holds a settling tree open ----------------------
TEAMS = [_say("d-root", "Sorting two intake piles.", _at("22:30"), suggested_name="Two intake piles", model="model-bravo-5.5",
              cancelable=True),
         _kid("d-lead", "d-root", "d-root", "Intake lead", "running", "Splitting the piles.", _at("22:31"), model="glm-5.3"),
         _kid("d-other", "d-root", "d-root", "Ledger reader", "running", "Reading the ledger.", _at("22:31:10"), model="kimi-k3.1"),
         _kid("d-a", "d-lead", "d-root", "Pile reader A", "running", "Reading pile A.", _at("22:32"), model="qwen4-max"),
         _kid("d-b", "d-lead", "d-root", "Pile reader B", "running", "Reading pile B.", _at("22:32:10"), model="qwen4-max")]


def _kid_done(cid, parent, role, ts, root="d-root"):
    return [_kid(cid, parent, root, role, "completed", "Done.", ts, model="glm-5.3", status="completed", result="Done."),
            _done(cid, ts)]


ALL_BUT_B = [_done("d-root", _at("22:40")), *_kid_done("d-lead", "d-root", "Intake lead", _at("22:40:10")),
             *_kid_done("d-other", "d-root", "Ledger reader", _at("22:40:20")), *_kid_done("d-a", "d-lead", "Pile reader A", _at("22:40:30"))]
# Whether the root's Team list stands open, whether the keyboard is in it, and its rows by member.
LIST_OPEN = """() => { const l = document.querySelector('.task-map[data-map-for="d-root"] .task-map-roster:not([hidden])');
    return {open: Boolean(l?.getClientRects().length), keyboard: Boolean(l?.contains(document.activeElement)),
        rows: l ? [...l.querySelectorAll('.task-map-member')].map((r) => r.dataset.member) : []}; }"""


def test_an_open_team_list_holds_its_settling_tree_and_a_leads_door_is_no_row_of_the_root():
    playwright = _skip_without_smoke()
    state = _live("d-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](TEAMS + ALL_BUT_B)
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        door = _door(page, "d-root")
        # Untouched, its last helper still working: the reader opens the Team list, and that helper ends under it.
        assert _map(page, "d-root")["door"] == "Team, 4 subagents"
        door.click()
        page.wait_for_function(f"() => ({LIST_OPEN})().keyboard")
        room["emit"](_kid_done("d-b", "d-lead", "Pile reader B", _at("22:41")))
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"d-b\"]').dataset.finished === '1'")
        _settle(page)
        facts = _map(page, "d-root")
        seen = {"held": [page.evaluate(LIST_OPEN), facts["state"], facts["expanded"]]}
        # Closed, the list lets the settled tree wait behind its door, the keyboard on that door.
        page.keyboard.press("Escape")
        page.wait_for_function("() => (" + MAP + ")('d-root').state === 'fold'")
        _settle(page)
        seen["folded"] = [_map(page, "d-root")["expanded"], page.evaluate(KEYS_AT)]
        # A lead's Team door lists its team, never the root's row menu; the root's own door and the read member's card
        # keep theirs.
        pick_on_map(page, "d-lead")
        assert _plate_is(page, "d-root", "d-lead")["door"] == "Team, 2 subagents"
        menus = []
        for target in (door, page.locator('.chat-live-card[data-task-id="d-lead"] > .chat-live-summary-button [data-live-title]')):
            target.click(button="right", position={"x": 20, "y": 8})
            page.wait_for_timeout(300)
            menus.append(page.evaluate(ROW_MENU))
            if menus[-1]:
                page.keyboard.press("Escape")
                page.wait_for_function(f"() => !({ROW_MENU})()")
            page.evaluate("() => getSelection().removeAllRanges()")   # macOS leaves the word under a right press selected
        door.focus()
        page.keyboard.press("Shift+F10")
        page.wait_for_timeout(300)
        menus.append(page.evaluate(ROW_MENU))
        page.evaluate("() => getSelection().removeAllRanges()")
        _centre(page, "d-root").click()
        page.wait_for_function("() => (" + MAP + ")('d-root').state === 'fold'")
        _settle(page)
        assert _map(page, "d-root")["door"] == "Team, 4 subagents"
        door.click(button="right")
        page.wait_for_timeout(300)
        menus.append(page.evaluate(ROW_MENU))
        seen["menus"] = menus
        assert seen == {"held": [{"open": True, "keyboard": True, "rows": ["d-lead", "d-a", "d-b", "d-other"]}, "team", True],
                        "folded": [False, "Team door"], "menus": [False, True, False, True]}, seen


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


# ---- 20. Where its reader takes the keyboard while the map moves, it stays ------------------------------------------------
# Presses `press` on `root`'s map in a way that leaves the keyboard where it is (a WebKit press need not focus; `own`: the
# map's own control, focused first as a pointer's press focuses it), then, before any frame of the motion, takes the
# keyboard to `where` as its reader does: whether the map moved then, and whether the keyboard went there.
FLY = """([root, press, own, where]) => { const map = document.querySelector(`.task-map[data-map-for="${root}"]`);
    const el = map.querySelector(press);
    if (own) el.focus();
    el.click();
    const moving = map.getAnimations({subtree: true}).some((a) => !('animationName' in a) && !('transitionProperty' in a));
    const there = where ? document.querySelector(where) : null;
    there?.focus();
    return [moving, !there || document.activeElement === there]; }"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_the_keyboard_its_reader_takes_elsewhere_while_the_map_moves_stays_there(engine):
    """Before a pick out of a list lands, its reader takes the keyboard to the composer or to the picked member's Details:
    it stays there, whether the press left the keyboard outside the map (the composer) or on the row it came from. A press
    after which the keyboard went nowhere else lands it on the member picked."""
    playwright = _skip_without_smoke()
    state = _live("k-root")
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](_edge_scene() + KIDS)
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        details = lambda task: f'.chat-live-card[data-task-id="{task}"] > .chat-live-summary-button [data-live-disclosure]'  # noqa: E731
        row = lambda member: f'.task-map-rows > .task-map-row[data-member="{member}"]'  # noqa: E731

        def fly(to, press, where, start=None, own=False):
            if start:
                page.locator(start).focus()
            began = page.evaluate(KEYS_AT)
            moved = page.evaluate(FLY, ["k-root", press, own, where])
            _plate_is(page, "k-root", to)
            return [began, *moved, page.evaluate(KEYS_AT)]

        # Out of the lead's own list its team comes in as the fork; `‹` leads back to the lead, whose door opens it again.
        def from_list(member, where, start=None):
            _door(page, "k-root").click()
            page.wait_for_function("() => (" + MAP + ")('k-root').list")
            flown = fly(member, f'.task-map-member[data-member="{member}"]', where, start=start)
            page.locator(WAY_BACK).click()
            _plate_is(page, "k-root", "k-a")
            return flown

        page.locator(row("k-a")).click()
        _plate_is(page, "k-root", "k-a")
        seen = {"composer": from_list("k-a1", "#chat-input", start='.task-map-member[data-member="k-a1"]'),
                "Details": from_list("k-a1", details("k-a1"), start="#chat-input"),
                "member": from_list("k-a1", None, start="#chat-input")}
        if shot := _evidence(f"task-map/{engine}-keyboard-kept.png"):
            page.screenshot(path=shot)
        assert seen == {"composer": ["row k-a1", True, True, "composer"], "Details": ["composer", True, True, "Details k-a1"],
                        "member": ["composer", True, True, "row k-a1"]}, seen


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


# ---- 22. The root's card beside its fork: its words, its money in its Details, its notes, its team's list ----------------
LONG = ("Two delivery ledgers from the northern and the southern warehouses, compared line by line with every correction "
        "their clerks made")
LEDGERS = [*[_say("c-root", f"Comparing the two delivery ledgers, pass {i + 1}: totals first, then each corrected line.",
                  _at(f"22:4{i}"), suggested_name="Two delivery ledgers", model="model-bravo-5.5", cancelable=True)
             for i in range(3)],
           _kid("c-a", "c-root", "c-root", "Ledger reader A", "running", "Reading the northern ledger.", _at("22:44"),
                model="kimi-k3.1"),
           _kid("c-b", "c-root", "c-root", "Ledger reader B", "running", "Reading the southern ledger.", _at("22:44:10"),
                model="glm-5.3"),
           _done("c-root", _at("22:45"), **_cost(3.25))]
# The root's card around its map: its layout state, its head (with its status row, its title, the words of its Details
# door, seen and heard) and its foot, its line, its Details facts, where the map stands, the fork's rows where they stand,
# and its team's list.
CARD = """id => { const card = document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]`);
    const r = (el) => { if (!el || !el.getClientRects().length) return null; const b = el.getBoundingClientRect();
        return {l: b.left, t: b.top, r: b.right, b: b.bottom, w: b.width, h: b.height}; };
    const head = card.querySelector(':scope > .chat-live-summary-button');
    const map = card.querySelector(`.task-map[data-map-for="${id}"]`);
    const door = head.querySelector('[data-live-disclosure]'), owner = map?.querySelector('.task-map-owner');
    const seen = (el) => Boolean(el.getClientRects().length) && el.getBoundingClientRect().width > 2;
    return {state: card.dataset.taskMap || '', band: card.dataset.band || '', expanded: card.dataset.expanded === '1',
        card: r(card), head: r(head),
        row: r(head.querySelector(':scope > .chat-live-summary')), seat: !map ? '' : map.parentElement === head ? 'head' : 'card',
        title: r(head.querySelector('[data-live-title]')), foot: r(card.querySelector(':scope > .chat-live-foot')), map: r(map),
        line: card.querySelector(':scope > .chat-live-foot > [data-live-meta]').textContent,
        door: [[...door.children].filter((el) => el.tagName === 'SPAN' && seen(el)).map((el) => el.textContent.trim()).join(' '),
            door.textContent.replace(/\\s+/g, ' ').trim()],
        facts: Object.fromEntries([...card.querySelectorAll(':scope > .chat-live-details [data-live-facts] > .chat-live-fact')]
            .map((f) => [f.querySelector('dt').textContent, f.querySelector('dd').textContent])),
        rows: [...(map?.querySelectorAll('.task-map-rows > .task-map-row') || [])].map((b) => [b.dataset.member || b.dataset.kind, r(b)]),
        owner: Boolean(owner?.getClientRects().length),
        listed: [...(map?.querySelectorAll('.task-map-roster:not([hidden]) .task-map-member') || [])].map((b) => b.dataset.member)}; }"""


def _rows_stay(before, after):
    """Whether the fork's rows stand where they stood in their root's card (the feed may scroll around it)."""
    def at(facts):
        return [(member, box["t"] - facts["card"]["t"], box["l"] - facts["card"]["l"]) for member, box in facts["rows"]]
    was, now = at(before), at(after)
    return [m for m, *_ in was] == [m for m, *_ in now] and all(
        abs(a[1] - b[1]) <= 0.5 and abs(a[2] - b[2]) <= 0.5 for a, b in zip(was, now))


@pytest.mark.parametrize("engine,theme,width,height,coarse", [("chromium", "dark", 1100, 750, False),
                                                             ("webkit", "light", 390, 844, True)])
def test_the_roots_card_keeps_its_words_and_money_beside_its_fork(engine, theme, width, height, coarse):
    """The root's words flow around its fork on a wide card, its commands in the band under both (or beside the fork in
    the words' column, where the fork overhangs them by more than a command), and stand over the fork on a narrow one.
    While the fork stands, its money says itself in its Details, never on its line, and its Details door says that word
    alone, its count of notes only heard. Its Details opening and its words growing move no row of the fork beside them;
    a member picked takes the place of its words and its open Details. Its team's list opens across the card
    under the root, which names it, so the list names no owner of its own."""
    playwright = _skip_without_smoke()
    wide = width > 600
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, width, height, coarse=coarse) as room:
        page = room["page"]
        room["emit"](LEDGERS)
        page.wait_for_function("() => (" + MAP + ")('c-root')?.open")
        _settle(page)
        card = '#chat-messages > .chat-live-card[data-task-id="c-root"]'

        def press(target):
            (target.tap if coarse else target.click)()

        first = page.evaluate(CARD, "c-root")
        beside = (first["seat"] == "head" and first["map"]["l"] >= first["row"]["r"] - 1
                  and (first["foot"]["r"] <= first["map"]["l"] if first["band"] == "beside"
                       else first["foot"]["t"] >= first["map"]["b"]) if wide
                  else first["seat"] == "card" and first["map"]["t"] >= first["foot"]["b"] - 1)
        seen = {"first": [first["state"], beside, "3.25" in first["line"], first["door"], [m for m, _ in first["rows"]]]}
        # Its Details open: its money stands there; the rows beside its words stay where they were.
        press(page.locator(f"{card} > .chat-live-summary-button [data-live-disclosure]"))
        page.wait_for_function(f"() => document.querySelector('{card}').dataset.expanded === '1'")
        _settle(page)
        opened = page.evaluate(CARD, "c-root")
        seen["details"] = ["3.25" in opened["facts"].get("Cost", ""), "3.25" in opened["line"]]
        # Its words grow (a longer name): no row beside them moves.
        room["emit"]([("task_named", {"task_id": "c-root", "suggested_name": LONG})])
        page.wait_for_function(f"() => document.querySelector('{card} [data-live-title]').textContent.startsWith('Two delivery ledgers from')")
        _settle(page)
        named = page.evaluate(CARD, "c-root")
        if wide:
            seen["still"] = [_rows_stay(first, opened), _rows_stay(first, named), named["title"]["h"] > first["title"]["h"] + 4]
        # A member picked while the root's Details stand open, its card read from its top: the member's card is there, in
        # view above the composer, the Details put away with the root's words.
        page.evaluate(f"() => document.querySelector('{card}').scrollIntoView({{block: 'start'}})")
        _settle(page)
        press(_row(page, "c-root", "c-b"))
        facts = _plate_is(page, "c-root", "c-b")
        seen["picked"] = [facts["sel"], page.evaluate(FEED)["t"] - 1 <= facts["head"]["t"], facts["head"]["b"] <= page.evaluate(FLOOR) + 1]
        if shot := _evidence(f"task-map/{engine}-{width}-root-card-picked-under-details.png"):
            page.screenshot(path=shot)
        # Its team's list opens across the card, under the root's own words.
        press(_centre(page, "c-root"))
        press(_door(page, "c-root"))
        page.wait_for_function("() => (" + MAP + ")('c-root').list")
        _settle(page)
        listed = page.evaluate(CARD, "c-root")
        seen["team"] = [listed["state"], listed["head"]["w"] >= listed["card"]["w"] - 60, listed["owner"], listed["listed"],
                        "3.25" in listed["line"]]
        if shot := _evidence(f"task-map/{engine}-{width}-root-card-team.png"):
            page.screenshot(path=shot)
        want = {"first": ["fork", True, False, ["Details", "4 notes · 2 children Details"], ["c-a", "c-b"]], "details": [True, False],
                "picked": ["c-b", True, True], "team": ["team", True, False, ["c-a", "c-b"], False]}
        if wide:
            want["still"] = [True, True, True]
        assert seen == want, (seen, first, opened, named)


# ---- 23. The root's face beside its map says each fact once; Team and Back keep its card where its reader holds it ----
FERRY = "Ranking of ferries and harbour cafés around Lake Orla"
FERRY_TEAM = (("f-a", "Tide gauge series"), ("f-b", "Ferry timetable studies"), ("f-c", "Records of earlier days"))


def _asked(root):
    """The owner's saved message the work answers, so the server's own rule offers Turn into project."""
    return {root: {"origin_message_ref": build_owner_message_ref(
        chat_id=1, client_message_id=f"ask-{root}", ts=_at("22:39"), text="Rank the ferries, please.")}}


def _runs(root):
    """Two external runs of the root that a live observer confirms (work_projection.observe_member_runs keys them so)."""
    return {"held": {root: ["run-1", "run-2"]}, "activities": {(root, run, ""): True for run in ("run-1", "run-2")}}


def _ferry(root="f-root", title=FERRY, team=FERRY_TEAM):
    early = [_say(f"f-early-{i}", "An earlier and unrelated delivery note, checked in full. " * 4, _at(f"22:2{i}"),
                  model="model-bravo-5.5") for i in range(4)]
    later = [_say(f"f-later-{i}", "A later and unrelated delivery note, checked in full. " * 4, _at(f"22:5{i}"),
                  model="model-bravo-5.5") for i in range(6)]
    return [*early, *(_done(f"f-early-{i}", _at(f"22:2{i}:30")) for i in range(4)),
            _say(root, "Ranking the ferries: a tide series, a timetable study and earlier days.", _at("22:40"),
                 suggested_name=title, model=card_b.MODEL, cancelable=True),
            card_b._log(root, "task_metrics_event", _at("22:41"), tool_calls=14, duration_sec=60, **card_b.UNKNOWN),
            *(_kid(kid, root, root, role, "running", "Working through its part.", _at(f"22:{44 + i // 6}:{i % 6}0"),
                   model="glm-5.3") for i, (kid, role) in enumerate(team)),
            *later, *(_done(f"f-later-{i}", _at(f"22:5{i}:30")) for i in range(6))]


def _ferry_state(*helpers, phases=None, root="f-root", lead="claudexor::codex=model-alpha"):
    """The root's census, its model published as its lead, with its helpers' rows, each working unless `phases` names
    its own (an owner's Pause, which a helper still ending its work is live in)."""
    state = _live(root)
    state["active_chat_activities"][0]["lead"] = {"model": lead, "use_local": False, "basis": "main"}
    state["active_chat_activities"] += [
        {"activity_id": kid, "chat_id": 1, "kind": "managed_task", "phase": phase, "started_at": _epoch("22:44"),
         "parent_task_id": root, "root_task_id": root,
         **({"pause_cause": "owner", "live": phase == "budget_pausing"} if phase != "working" else {})}
        for kid, phase in ((kid, (phases or {}).get(kid, "working")) for kid in helpers)]
    return state


# The root's face: its chip's line as drawn, and its card's top in the window.
FACE = """id => { const card = document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]`);
    const line = card.querySelector(':scope > .chat-live-summary-button [data-live-phase-secondary]');
    return {line: line && line.getClientRects().length ? line.textContent.trim() : '', top: card.getBoundingClientRect().top}; }"""
# What the open Team list counts, each state's words in its order; whether a member's chip says `word`.
TALLY = "() => [...document.querySelectorAll('.task-map-roster:not([hidden]) .task-map-states > .task-map-state')].map((s) => s.textContent.trim())"
CHIP_SAYS = """([id, word]) => document.querySelector(`.chat-live-card[data-task-id="${id}"] > .chat-live-summary-button [data-live-phase]`)
    ?.textContent.trim() === word"""
PHASE_IS = CHIP_SAYS.replace("textContent.trim() === word", "dataset.phase === word")  # its typed phase, whatever its word
# Scrolls the feed so `id`'s card stands `dy` below the feed's top (above it when negative).
PLACE_CARD = """([id, dy]) => { const f = document.querySelector('#chat-messages');
    const card = document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]`);
    f.scrollTop += card.getBoundingClientRect().top - f.getBoundingClientRect().top - dy; }"""


@pytest.mark.parametrize("engine,theme,width,height,coarse,form", [("webkit", "light", 1000, 681, False, "beside"),
                                                                   ("webkit", "light", 820, 681, False, "band"),
                                                                   ("webkit", "dark", 390, 844, True, "rows")])
def test_the_roots_face_beside_its_map_says_each_fact_once_and_team_and_back_keep_its_place(engine, theme, width, height,
                                                                                         coarse, form):
    """Beside its standing map (its fork, its Team list) a root's chip line leaves the team to the map: the fork and the
    Team door name its helpers, its telemetry line counts its external runs, and Turn into project is the named
    Projects glyph, so its commands keep one row (beside the facts from 29rem of the card's own width, under it `Team N`
    ends its model's row and the others the telemetry line's), also once its helpers settled; when the root ends and its
    tree waits behind its door, the door says its words again. Team keeps the root's card where its reader holds it,
    whether its top stands in view or above the feed's edge (chat_reading_position.js keeps the card, never the map
    moving inside it), and Back returns it to where Team was pressed, though the reader scrolled meanwhile. The list
    counts a helper still ending its work under a Pause as pausing, never working (its chip's typed phase, not its word)."""
    playwright = _skip_without_smoke()
    state = _ferry_state(*(kid for kid, _ in FERRY_TEAM))
    team = f"Team, {len(FERRY_TEAM)} subagents"
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, width, height, coarse=coarse, state=state,
                                                      raw=_asked("f-root"), reads=_runs("f-root")) as room:
        page = room["page"]
        press = (lambda target: target.tap()) if coarse else (lambda target: target.click())
        room["emit"](_ferry())
        page.evaluate("giveState", with_work_fields(state, _asked("f-root"), **_runs("f-root")))
        page.wait_for_function("() => (" + MAP + ")('f-root')?.open")
        _settle(page)
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="f-root"]')
        card.scroll_into_view_if_needed()
        _settle(page)

        heights = {}

        def face(state):
            facts, drawn = room["facts"]("f-root"), page.evaluate(FACE, "f-root")
            assert _map(page, "f-root")["state"] == state, facts["map"]
            # Each fact once: no team tail on the chip's line, the runs on the telemetry line after its time, the glyph
            # named.
            parts = facts["meta"].split(" · ")
            assert drawn["line"] == "" and parts[parts.index("1m 0s") + 1:][:2] == ["2 external runs", "14 tool calls"], \
                (drawn, facts["meta"])
            assert "subagent" not in facts["meta"], facts["meta"]
            convert = facts["buttons"][1]
            assert "btn-glyph" in convert["cls"] and convert["tip"] == "Turn into project", facts["buttons"]
            # The commands' row by the card's own width (never the window's), the Team list stands the band as one row
            # wherever the card is 29rem wide: under it `Team N` ends its model's row and the others the next
            # (card_b._assert_b_root), and no row of a second line stands under the facts.
            standing = card_b._band_form(facts)
            assert standing == ("beside" if facts["footBeside"] else form.replace("beside", "band")), (standing, facts["card"])
            assert not facts["footBeside"] or (form, state) == ("beside", "fork"), facts
            row = facts["buttons"][1:] if standing == "rows" else facts["buttons"]
            assert facts["modelBox"] and all(abs(button["t"] - row[0]["t"]) <= 1 for button in row), facts["buttons"]
            if standing == "band":   # the card's closing inset under a wide fork's band aside
                assert facts["footInnerBottom"] - facts["footBox"]["t"] <= facts["modelBox"]["h"] + facts["metaBox"]["h"] + 1, \
                    ("a second row", facts)
            heights.setdefault(state, {"card": facts["card"]["h"], "foot": facts["footBox"]["h"], "width": facts["card"]["w"]})
            return facts

        facts = face("fork")
        card_b._assert_b_root(facts, buttons=(team, "Turn into project", "Stop…"))
        assert facts["beside"] is (form == "beside"), facts
        # Its clock beside the chip, or under it where the root's column beside the fork is too narrow for the chip, the
        # clock and Details (style.css: the clock wraps under the chip before a door leaves the row), never a door.
        chip, when = facts["chipBox"], facts["whenBox"]
        beside = abs((when["t"] + when["b"]) / 2 - (chip["t"] + chip["b"]) / 2) <= 2
        assert facts["when"] == "updated 22:40" and (beside or form == "beside" and when["t"] >= chip["b"] - 1
                                                     and abs(when["l"] - chip["l"]) <= 1), facts
        if shot := _evidence(f"task-map/{engine}-{width}-root-face.png"):
            card.screenshot(path=shot)

        # Team and Back, the card's top in view and then above the feed's edge: the card stays where its reader holds it.
        for dy in (24, -40):
            page.evaluate(PLACE_CARD, ["f-root", dy])
            _settle(page)
            top = page.evaluate(FACE, "f-root")["top"]
            assert abs(top - page.evaluate(FEED)["t"] - dy) <= 1, (top, dy)
            press(_door(page, "f-root"))
            page.wait_for_function("() => (" + MAP + ")('f-root').list")
            _at_rest(page, "f-root")
            listed = face("team")
            assert abs(page.evaluate(FACE, "f-root")["top"] - top) <= 1, (dy, "Team", page.evaluate(FACE, "f-root"), top)
            assert listed["buttons"][0]["name"] == team, listed["buttons"]
            # The reader scrolls while the list is open; Back takes them back to where they pressed Team.
            page.evaluate(PLACE_CARD, ["f-root", dy + 30])
            _settle(page)
            press(page.locator('.task-map[data-map-for="f-root"] .task-map-roster [data-back]'))
            page.wait_for_function("() => (" + MAP + ")('f-root').open")
            _at_rest(page, "f-root")
            face("fork")
            assert abs(page.evaluate(FACE, "f-root")["top"] - top) <= 1, (dy, "Back", page.evaluate(FACE, "f-root"), top)

        # One helper works and two end their work under the owner's Pause: the open list counts each as its chip's typed
        # phase says (a Pause still ending moves as work does, and is no work), and again once one settles its Pause.
        press(_door(page, "f-root"))
        page.wait_for_function("() => (" + MAP + ")('f-root').list")
        _at_rest(page, "f-root")
        tally = [page.evaluate(TALLY)]
        for phases, word in (({"f-b": "budget_pausing", "f-c": "budget_pausing"}, "Pausing…"),
                             ({"f-b": "budget_pausing", "f-c": "budget_paused"}, "Paused")):
            room["state"].update(_ferry_state(*(kid for kid, _ in FERRY_TEAM), phases=phases))
            page.evaluate("giveState", with_work_fields(room["state"], _asked("f-root"), **_runs("f-root")))
            page.wait_for_function(CHIP_SAYS, arg=["f-c", word])
            _settle(page)
            tally.append(page.evaluate(TALLY))
        assert tally == [["3 working"], ["1 working", "2 pausing"], ["1 working", "1 pausing", "1 paused"]], tally
        press(page.locator('.task-map[data-map-for="f-root"] .task-map-roster [data-back]'))
        page.wait_for_function("() => (" + MAP + ")('f-root').open")
        _at_rest(page, "f-root")

        # The team settles while the root's runs still work: its fork stands, and the face still says each fact once.
        room["state"].update(_ferry_state())
        room["emit"]([frame for kid, role in FERRY_TEAM for frame in (
            _kid(kid, "f-root", "f-root", role, "completed", "Its part is done.", _at("22:49"), model="glm-5.3",
                 status="completed", result="Its part is done."), _done(kid, _at("22:49")))])
        page.evaluate("giveState", with_work_fields(room["state"], _asked("f-root"), **_runs("f-root")))
        page.wait_for_function("""() => [...document.querySelectorAll('.chat-live-card.subagent')]
            .filter((kid) => kid.dataset.finished === '1').length === 3""")
        _settle(page)
        face("fork")

        # The root ends: its settled tree waits behind its door, and Turn into project says its words again, untitled; its
        # line counts no run.
        room["state"].update({"active_chat_activities": []})
        room["reads"].clear()
        room["emit"]([_done("f-root", _at("22:50"))])
        page.evaluate("giveState", with_work_fields(room["state"], _asked("f-root")))
        page.wait_for_function("() => (" + MAP + ")('f-root')?.state === 'fold'")
        _settle(page)
        folded = room["facts"]("f-root")
        assert "external run" not in folded["meta"] and [b["name"] for b in folded["buttons"]] == [team, "Turn into project"], folded
        assert "btn-glyph" not in folded["buttons"][1]["cls"] and not folded["buttons"][1]["tip"], folded["buttons"]
        if path := _evidence(f"task-map/{engine}-{width}-heights.json"):
            Path(path).write_text(json.dumps(heights))


def test_a_roots_line_keeps_the_servers_helpers_until_its_map_holds_them_all():
    """Beside its map a root's chip line leaves its helpers to the fork and the Team door only once the map holds a card
    for each helper the server counts: with the first of three helpers' frames here, the line says the server's three;
    once the other two arrive it says nothing of them (task_phase_chip.js mappedLine)."""
    playwright = _skip_without_smoke()
    state, later = _ferry_state(*(kid for kid, _ in FERRY_TEAM)), {"f-b", "f-c"}
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"]([frame for frame in _ferry() if frame[1].get("subagent_task_id") not in later])
        page.evaluate("giveState", with_work_fields(state))
        page.wait_for_function("() => (" + MAP + ")('f-root')?.open")
        _settle(page)
        assert "3 subagents" in page.evaluate(FACE, "f-root")["line"], page.evaluate(FACE, "f-root")
        room["emit"]([frame for frame in _ferry() if frame[1].get("subagent_task_id") in later])
        page.wait_for_function("() => (" + MAP + ")('f-root').drawn.length === 4")
        _settle(page)
        assert page.evaluate(FACE, "f-root")["line"] == "", page.evaluate(FACE, "f-root")


def test_a_roots_telemetry_loses_its_runs_with_the_connection_and_counts_the_same_two_on_its_return():
    """Beside its map a root's telemetry line counts its external runs while its chip says its work's word: when the
    socket closes (chat.js showOutage) its chip says Activity unconfirmed and the line counts none; when it opens again
    (a reconnect: the room reads its state again, the same census and the same two runs) the line counts them again in
    their place (task_phase_chip.js mappedRuns, by the chip's typed phase, never its word)."""
    playwright = _skip_without_smoke()
    state = _ferry_state(*(kid for kid, _ in FERRY_TEAM))
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state,
                                                      raw=_asked("f-root"), reads=_runs("f-root")) as room:
        page = room["page"]

        def telemetry():
            parts = room["facts"]("f-root")["meta"].split(" · ")
            return parts[parts.index("1m 0s") + 1:]

        def after_time(phase):
            page.wait_for_function(PHASE_IS, arg=["f-root", phase])
            _settle(page)
            return telemetry()

        room["emit"](_ferry())
        page.evaluate("giveState", with_work_fields(state, _asked("f-root"), **_runs("f-root")))
        page.wait_for_function("() => (" + MAP + ")('f-root')?.open")
        assert after_time("working")[:2] == ["2 external runs", "14 tool calls"]
        root = page.locator('.chat-live-card[data-task-id="f-root"]').element_handle()
        page.evaluate("() => window.emit('close')")
        lost = after_time("unknown")
        assert page.evaluate(CHIP_SAYS, ["f-root", "Activity unconfirmed"]) and lost[0] == "14 tool calls" \
            and not any("external run" in part for part in lost), lost
        page.evaluate("() => window.emit('open', {previouslyConnected: true})")   # its /api/state is card_room's own
        assert after_time("working")[:2] == ["2 external runs", "≥14 tool calls"]

        # The census restores the runs. Only a fresh read covering the missing calls proves the total here.
        calls = [{"key": f"tool:f-root:{i}", "tool": "read_file", "fact": "settled", "status": "ok",
                  "live": False, "receipt": False, "hostError": False, "ts": _at(f"22:40:{i:02d}")} for i in range(14)]
        room["rows"].append({"role": "system", "system_type": "task_evidence", "task_id": "f-root",
                             "chat_id": 1, "ts": _at("22:41"), "text": "", "tool_calls": 14,
                             "tool_evidence": {"observations": calls, "coverage": {
                                 "task_id": "f-root", "source": "logs/tools.jsonl", "matched": 14, "shown": 14,
                                 "archives_bounded": False, "archives": 0, "archives_available": 0,
                                 "live_size": 4096, "live_window": 4096, "gaps": []}}})
        page.evaluate("() => chat.refreshHistory({revision: 1, why: {whole: true}})")
        assert root.evaluate("el => el.isConnected")
        assert telemetry()[:2] == ["2 external runs", "14 tool calls"]


# ---- 23b. What a move opens comes up from under the composer; a way back keeps the place it gives back ---------------
LEDGER_TEAM = tuple((f"f-{i}", f"Harbour ledger {i + 1}") for i in range(6))   # not 22's LEDGERS, its feed
# Scrolls the feed so the bottom of the element `sel` stands `dy` above the reading floor (below it when negative).
OVER_FLOOR = """([sel, dy]) => { const f = document.querySelector('#chat-messages'), el = document.querySelector(sel);
    const floor = f.getBoundingClientRect().bottom - (parseFloat(getComputedStyle(f).scrollPaddingBottom) || 0);
    f.scrollTop += el.getBoundingClientRect().bottom - floor + dy; }"""
BOTTOM = "sel => document.querySelector(sel).getBoundingClientRect().bottom"


@pytest.mark.parametrize("motion", ["reduce", "no-preference"])
def test_what_team_opens_under_the_composer_comes_up_and_a_way_back_keeps_its_place(motion):
    """Team pressed just above the composer floating over the feed, at the band's width (an 820px window): the list's
    first row comes up to the reading floor, the feed moving the least it can, and so does a row the arrows walk to
    under it; Back gives the card back where Team was pressed. A member picked on the fork leaves its row where it was
    pressed, and so does a sibling's picked next. A member picked in the list, whose card had scrolled up out of view,
    brings its card's head down into view; Team and Back leave a card where it was (task_map.js arrive, bringUp)."""
    playwright = _skip_without_smoke()
    state = _ferry_state(*(kid for kid, _ in LEDGER_TEAM))
    with playwright.sync_playwright() as pw, card_room(pw, "webkit", "light", 820, 681, state=state) as room:
        page = room["page"]
        page.emulate_media(reduced_motion=motion)
        room["emit"](_ferry(team=LEDGER_TEAM))
        page.evaluate("giveState", with_work_fields(state))
        page.wait_for_function("() => (" + MAP + ")('f-root')?.open")
        _settle(page)
        first = '.task-map[data-map-for="f-root"] .task-map-roster .task-map-member'
        back = page.locator('.task-map[data-map-for="f-root"] .task-map-roster [data-back]')
        page.evaluate(OVER_FLOOR, ['[data-team="f-root"]', 8])
        _settle(page)
        top = page.evaluate(FACE, "f-root")["top"]
        _door(page, "f-root").click()
        page.wait_for_function("() => (" + MAP + ")('f-root').list")
        _at_rest(page, "f-root")
        seen = [page.evaluate(BOTTOM, first), page.evaluate(FLOOR), page.evaluate(KEYS_AT)]
        assert seen[1] - 2 <= seen[0] <= seen[1] + 1 and seen[2] == "field", seen
        for _ in range(3):
            page.keyboard.press("ArrowDown")
        _at_rest(page, "f-root")
        seen = [page.evaluate(KEYS_AT), page.evaluate("() => document.activeElement.getBoundingClientRect().bottom"),
                page.evaluate(FLOOR)]
        assert seen[0] == "row f-2" and seen[1] <= seen[2] + 1, seen
        back.click()
        page.wait_for_function("() => (" + MAP + ")('f-root').open")
        _at_rest(page, "f-root")
        assert abs(page.evaluate(FACE, "f-root")["top"] - top) <= 1, (page.evaluate(FACE, "f-root"), top)

        card = '#chat-messages > .chat-live-card[data-task-id="f-root"]'
        page.locator(f"{card} > .chat-live-summary-button [data-live-disclosure]").click()
        page.wait_for_function(f"() => document.querySelector('{card}').dataset.expanded === '1'")
        _settle(page)
        for member in ("f-1", "f-2"):
            page.evaluate(OVER_FLOOR, [f'.task-map[data-map-for="f-root"] .task-map-row[data-member="{member}"]', 8])
            _settle(page)
            row = _row(page, "f-root", member)
            at = row.bounding_box()["y"]
            row.click()
            _plate_is(page, "f-root", member)
            assert abs(row.bounding_box()["y"] - at) <= 1, (member, at, row.bounding_box())
        _centre(page, "f-root").click()
        top = page.evaluate(FACE, "f-root")["top"]
        _door(page, "f-root").click()
        page.wait_for_function("() => (" + MAP + ")('f-root').list")
        listed = page.locator(first).nth(3)
        page.evaluate(OVER_FLOOR, [first + ':nth-child(4)', 200])
        _settle(page)
        assert page.evaluate(FACE, "f-root")["top"] < page.evaluate(FEED)["t"], page.evaluate(FACE, "f-root")
        member = listed.get_attribute("data-member")
        listed.click()
        head = _plate_is(page, "f-root", member)["head"]
        assert head["t"] >= page.evaluate(FEED)["t"] - 1, (member, head)
        page.locator(WAY_BACK).click()
        page.wait_for_function("() => (" + MAP + ")('f-root').list")
        back.click()
        page.wait_for_function("() => (" + MAP + ")('f-root').open")
        _at_rest(page, "f-root")
        assert abs(page.evaluate(FACE, "f-root")["top"] - top) <= 1, (page.evaluate(FACE, "f-root"), top)


# A scene the band was not drawn for: a name of three lines, a model id no column holds and nine helpers with long names.
HARBOUR = ("Ranking of the harbour cafés, ferry timetables and fares along the northern and the southern shores of Lake "
           "Orla, season by season, with the corrections of every earlier year")
HARBOUR_MODEL = "claudexor::codex=model-alpha-with-a-deliberately-long-synthetic-identifier-0123456789"
HARBOUR_CREW = tuple((f"h-{i}", f"Reader {i + 1} of the northern and southern harbour timetables, their fares and corrections")
                     for i in range(9))
HARBOUR_INSIDE = """() => { const list = document.querySelector('.task-map-roster:not([hidden]) > .task-map-list');
    const card = document.querySelector('#chat-messages > .chat-live-card[data-task-id="h-root"]').getBoundingClientRect();
    const out = [...list.querySelectorAll('.task-map-member')].filter((m) => { const b = m.getBoundingClientRect();
        return b.left < card.left - 1 || b.right > card.right + 1 || m.scrollWidth > m.clientWidth + 1; });
    const total = document.querySelector('.task-map-roster:not([hidden]) .task-map-total');
    return {scrolls: list.scrollHeight > list.clientHeight + 1, sideways: list.scrollWidth > list.clientWidth + 1,
        out: out.map((m) => m.dataset.member), total: getComputedStyle(total).display}; }"""


def test_a_long_name_model_and_team_keep_the_band_one_row_and_the_list_inside_the_card():
    """A counterexample to the band's measure: a three-line name, a model id no column holds and nine helpers with long
    names, on a card 474px wide (an 820px window, which a test of the window's width would take for a wide card). The
    commands still stand on one row at the band's end with no fact beside or under them, the fork draws its centre and
    four rows, and the open Team list keeps its Back, says its helpers once (the card's door counts them), scrolls
    itself and lets no name push a row out of the card."""
    playwright = _skip_without_smoke()
    ids = [kid for kid, _ in HARBOUR_CREW]
    state = _ferry_state(*ids, root="h-root", lead=HARBOUR_MODEL)
    team = f"Team, {len(ids)} subagents"
    with playwright.sync_playwright() as pw, card_room(pw, "webkit", "light", 820, 681, state=state,
                                                      raw=_asked("h-root"), reads=_runs("h-root")) as room:
        page = room["page"]
        room["emit"](_ferry("h-root", HARBOUR, HARBOUR_CREW))
        page.evaluate("giveState", with_work_fields(state, _asked("h-root"), **_runs("h-root")))
        page.wait_for_function("() => (" + MAP + ")('h-root')?.open")
        _settle(page)
        page.locator('#chat-messages > .chat-live-card[data-task-id="h-root"]').scroll_into_view_if_needed()
        _settle(page)
        seen = {}
        for form in ("fork", "team"):
            if form == "team":
                _door(page, "h-root").click()
                page.wait_for_function("() => (" + MAP + ")('h-root').list")
                _at_rest(page, "h-root")
            facts = room["facts"]("h-root")
            assert facts["map"]["state"] == form and card_b._band_form(facts) == "band", facts
            card_b._assert_b_root(facts, buttons=(team, "Turn into project", "Stop…"))
            assert facts["footBox"]["h"] <= facts["modelBox"]["h"] + facts["metaBox"]["h"] + 9, ("a second row", facts)
            seen[form] = {"card": facts["card"]["h"], "foot": facts["footBox"]["h"], "width": facts["card"]["w"],
                          "title": facts["titleBox"]["h"]}
            if shot := _evidence(f"task-map/webkit-820-long-{form}.png"):
                page.locator('#chat-messages > .chat-live-card[data-task-id="h-root"]').screenshot(path=shot)
            if form == "fork":
                assert len(facts["map"]["nodes"]) == 5 and facts["map"]["team"] == team, facts["map"]
        inside = page.evaluate(HARBOUR_INSIDE)
        assert inside == {"scrolls": True, "sideways": False, "out": [], "total": "none"} and page.evaluate(TALLY) == ["9 working"], inside
        assert page.locator('.task-map[data-map-for="h-root"] .task-map-roster [data-back]').is_visible() and page.evaluate(JUMP_SAYS, "Last")
        if path := _evidence("task-map/webkit-820-long-heights.json"):
            Path(path).write_text(json.dumps(seen))


# ---- 23c. Whichever side is longer, the root's words flow around its fork and its targets stay ----------------------
ORLA = ("Ranking of the ferries, harbour cafés and timetables along the northern and southern shores of Lake Orla, with "
        "the corrections of every earlier season")
ORLA_LINE = ("Comparing the tide gauge series with the ferry timetables season by season, then each harbour café against "
             "the corrections the earlier days recorded.")
ORLA_CREW = (("o-a", "Tides"), ("o-b", "Reader of the northern harbour timetables and their corrections"),
             ("o-c", "Reader of the southern harbour timetables and their corrections"),
             ("o-d", "Reader of the earlier seasons' fares, cafés and their corrections"))
# The root's card in its own coordinates: where its map is seated (`head` while its words flow around the fork, else
# `card`, after the foot), the head's shown parts in order, each line its words take (a text range's boxes: a block
# beside a float spans under it, its lines never do), the fork's centre and rows, its commands' starts and ends, its foot,
# its head, its card, and its band's form (`beside` the words' column beside the fork, '' the band under both).
FLOW = """id => { const card = document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]`);
    const c = card.getBoundingClientRect(), head = card.querySelector(':scope > .chat-live-summary-button');
    const at = (b) => ({l: b.left - c.left, t: b.top - c.top, r: b.right - c.left, b: b.bottom - c.top});
    const map = card.querySelector(':scope > .task-map, :scope > .chat-live-summary-button > .task-map');
    const lines = (el) => { const out = [], walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), range = document.createRange();
        for (let n = walk.nextNode(); n; n = walk.nextNode()) { range.selectNodeContents(n);
            out.push(...[...range.getClientRects()].filter((b) => b.width > 0.5).map(at)); }
        return out; };
    return {seat: !map ? '' : map.parentElement === head ? 'head' : 'card',
        order: [...head.children].filter((el) => el.getClientRects().length).map((el) => el.classList[0]),
        map: map && at(map.getBoundingClientRect()), foot: at(card.querySelector(':scope > .chat-live-foot').getBoundingClientRect()),
        words: [...lines(head.querySelector('[data-live-title]')), ...lines(head.querySelector('[data-live-activity]'))],
        rows: [...(map?.querySelectorAll('.task-map-hub, .task-map-rows > .task-map-row') || [])]
            .map((b) => [b.dataset.member || b.dataset.hub, at(b.getBoundingClientRect())]),
        ends: [...card.querySelectorAll(':scope > .chat-live-foot .chat-live-actions > *')].filter((b) => b.getClientRects().length)
            .map((b) => at(b.getBoundingClientRect()).r),
        starts: [...card.querySelectorAll(':scope > .chat-live-foot .chat-live-actions > *')].filter((b) => b.getClientRects().length)
            .map((b) => at(b.getBoundingClientRect()).l),
        head: at(head.getBoundingClientRect()), card: at(c), band: card.dataset.band || ''}; }"""


def _under_float(flow):
    """The lines of the root's words standing neither beside its fork nor under it (subpixel-safe): none may."""
    m = flow["map"]
    return [w for w in flow["words"] if not (w["r"] <= m["l"] + 0.5 or w["t"] >= m["b"] - 0.5)]


def _still(was, now, key="rows"):
    """Whether the fork's rows (`ends`, `starts`: the commands' ends, starts) stand where they stood in their card."""
    if key in ("ends", "starts"):
        return len(was[key]) == len(now[key]) and all(abs(a - b) <= 0.5 for a, b in zip(was[key], now[key]))
    return [m for m, _ in was[key]] == [m for m, _ in now[key]] and all(
        abs(a[k] - b[k]) <= 0.5 for (_, a), (_, b) in zip(was[key], now[key]) for k in ("l", "t"))


@pytest.mark.parametrize("engine,theme", [("webkit", "dark"), ("chromium", "light")])
def test_the_roots_words_flow_around_its_fork_whichever_is_longer_and_its_targets_stay(engine, theme):
    """The owner's A2 on a wide card at both extremes, swapped: short words beside one helper, the same helper beside
    words grown long, four helpers with long names (each row's name in its two lines, whole in its accessible name),
    then short words beside those four. Every line of the root's words stands beside the fork or under it, there at
    the card's whole width; the band closes the card under whichever side ends lower, unless the fork overhangs the
    words by more than the Team door: then it is the words' column beside the fork, and the fork closes the card on its
    inset, no hole between the words and the facts (card_b._assert_b_root; the owner's A2 again for short words beside
    four helpers). The words growing or shrinking move no row, the helpers coming no command of a band under both
    sideways. The fork stands in the head right after the status row, so the keyboard walks it where it is seen: Tab
    from Details lands on its centre, its rows before the foot (Chromium's Tab reaches every button). A card narrowed
    under the wide width, and Team's list, seat the map after the foot, the keyboard kept on its row; a wide card again
    and Back seat it in the head, the commands where they stood before Team (and unmoved by it under a band)."""
    playwright = _skip_without_smoke()
    state = _ferry_state("o-a", root="o-root")
    card = '#chat-messages > .chat-live-card[data-task-id="o-root"]'
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, 1100, 750, state=state,
                                                      raw=_asked("o-root")) as room:
        page = room["page"]
        room["emit"]([_say("o-root", "Ranking.", _at("22:40"), suggested_name="Ferries", model=card_b.MODEL, cancelable=True),
                      card_b._log("o-root", "task_metrics_event", _at("22:41"), tool_calls=14, duration_sec=60, **card_b.UNKNOWN),
                      _kid("o-a", "o-root", "o-root", "Tides", "running", "Working through its part.", _at("22:44"),
                           model="glm-5.3")])
        page.evaluate("giveState", with_work_fields(state, _asked("o-root")))
        page.wait_for_function("() => (" + MAP + ")('o-root')?.open")
        _settle(page)
        page.locator(card).scroll_into_view_if_needed()
        _settle(page)

        def scene(name, helpers, words=None):
            if words:
                title, line = words
                page.wait_for_function("""([sel, title, line]) => { const head = document.querySelector(sel);
                    return head.querySelector('[data-live-title]').textContent === title
                        && head.querySelector('[data-live-activity]').textContent.includes(line); }""",
                                       arg=[f"{card} > .chat-live-summary-button", title, line])
            _at_rest(page, "o-root")
            facts, flow = room["facts"]("o-root"), page.evaluate(FLOW, "o-root")
            card_b._assert_b_root(facts, buttons=(f"Team, {helpers} subagent{'s' if helpers > 1 else ''}",
                                                  "Turn into project", "Stop…"))
            assert facts["beside"] and flow["seat"] == "head", (name, flow)
            assert flow["order"][:3] == ["chat-live-summary", "task-map", "chat-live-title"], (name, flow["order"])
            assert not _under_float(flow), (name, _under_float(flow), flow["map"])
            # The band beside the fork stands in the words' column, from its start, the fork closing the card under it.
            if flow["band"] == "beside":
                foot, m = flow["foot"], flow["map"]
                assert foot["r"] <= m["l"] + 0.5 and foot["t"] < m["b"] and abs(flow["starts"][0] - flow["head"]["l"] - 20) <= 1.5 \
                    and abs(flow["card"]["b"] - flow["card"]["t"] - 1 - max(foot["b"], m["b"] + 16)) <= 1.5, \
                    (name, flow)
            facts = _map(page, "o-root")
            # A short name says itself whole; the crew's long names fill their two lines (their rows' own contract).
            if helpers == 1:
                _whole(facts)
            _named(facts, long={kid for kid, _ in ORLA_CREW[1:]})
            if shot := _evidence(f"task-map/{engine}-1100-flow-{name}.png"):
                page.locator(card).screenshot(path=shot)
            return flow

        short = scene("short", 1)
        # Its words grow long: the lines under the fork take the card's width, and no row moves.
        room["emit"]([("task_named", {"task_id": "o-root", "suggested_name": ORLA}),
                      _say("o-root", ORLA_LINE, _at("22:45"), model=card_b.MODEL, cancelable=True)])
        grown = scene("long", 1, (ORLA, ORLA_LINE))
        under = [w for w in grown["words"] if w["t"] >= grown["map"]["b"] - 0.5]
        assert _still(short, grown) and any(w["r"] > grown["map"]["l"] + 1 for w in under), (short, grown)
        assert grown["band"] == "", ("long words beside one helper keep the band under both", grown)
        # Narrowed under the wide width, the long words beside one helper take the card's width over the map seated
        # after the foot; wide again, they flow around the fork as before (each form shot).
        for width, seat in ((820, "card"), (1100, "head")):
            page.set_viewport_size({"width": width, "height": 750})
            page.wait_for_function("([id, seat]) => (" + FLOW + ")(id).seat === seat", arg=["o-root", seat])
            _at_rest(page, "o-root")
            if shot := _evidence(f"task-map/{engine}-{width}-flow-long-one.png"):
                page.locator(card).screenshot(path=shot)
        page.locator(card).scroll_into_view_if_needed()
        _at_rest(page, "o-root")
        assert _still(grown, page.evaluate(FLOW, "o-root")), ("the switch and back move no row", grown)
        # Three more helpers with long names come: the commands keep their ends.
        room["state"].update(_ferry_state(*(kid for kid, _ in ORLA_CREW), root="o-root"))
        room["emit"]([_kid(kid, "o-root", "o-root", role, "running", "Working through its part.", _at(f"22:46:{i}0"),
                           model="glm-5.3") for i, (kid, role) in enumerate(ORLA_CREW[1:])])
        page.evaluate("giveState", with_work_fields(room["state"], _asked("o-root")))
        page.wait_for_function("() => (" + MAP + ")('o-root').drawn.length === 5")
        crew = scene("crew", 4)
        assert crew["band"] == "beside" or _still(grown, crew, "ends"), (grown["ends"], crew["ends"])
        # Its words short again beside the four: no row moves, the band closes the card under the fork.
        room["emit"]([("task_named", {"task_id": "o-root", "suggested_name": "Ferry ranks"}),
                      _say("o-root", "Ranked.", _at("22:47"), model=card_b.MODEL, cancelable=True)])
        tall = scene("tall", 4, ("Ferry ranks", "Ranked."))
        assert _still(crew, tall) and tall["map"]["b"] > max(w["b"] for w in tall["words"]), tall
        # The owner's case (reverse-a2): short words beside four long names keep the A2's column, no hole under the words.
        assert tall["band"] == "beside" and tall["foot"]["t"] < tall["map"]["b"], ("a hole under the words", tall)

        details = page.locator(f"{card} > .chat-live-summary-button [data-live-disclosure]")
        if engine == "chromium":
            details.focus()
            page.keyboard.press("Tab")
            first = page.evaluate(KEYS_AT)
            page.keyboard.press("Shift+Tab")
            stops = [first, page.evaluate(KEYS_AT)]
            page.keyboard.press("Tab")
            for _ in range(10):
                page.keyboard.press("Tab")
                stops.append(page.evaluate(KEYS_AT))
                if stops[-1] == "Team door":
                    break
            mapped = [stop for stop in stops[2:] if stop.startswith("row ")]
            assert stops[:2] == ["centre o-root", "Details o-root"] and len(mapped) == 4 \
                and stops[2:2 + len(mapped)] == mapped and stops[-1] == "Team door", stops

        # A card narrowed under the wide width seats the map after its foot, the keyboard kept on its row; wide again, in
        # the head.
        _row(page, "o-root", "o-b").focus()
        for width, seat in ((820, "card"), (1100, "head")):
            page.set_viewport_size({"width": width, "height": 750})
            page.wait_for_function("([id, seat]) => (" + FLOW + ")(id).seat === seat", arg=["o-root", seat])
            _at_rest(page, "o-root")
            flow = page.evaluate(FLOW, "o-root")
            placed = (flow["order"][:3] == ["chat-live-summary", "task-map", "chat-live-title"] and not _under_float(flow)
                      if seat == "head" else "task-map" not in flow["order"] and flow["map"]["t"] >= flow["foot"]["b"] - 1)
            assert placed and page.evaluate(KEYS_AT) == "row o-b", (width, flow, page.evaluate(KEYS_AT))
            # The inverse of the long words beside one: short words beside four, in each form.
            if shot := _evidence(f"task-map/{engine}-{width}-flow-short-four.png"):
                page.locator(card).screenshot(path=shot)
        # Team's list stands after the foot, the commands where they were; Back seats the fork in the head again.
        page.locator(card).scroll_into_view_if_needed()
        _settle(page)
        fork = page.evaluate(FLOW, "o-root")
        _door(page, "o-root").click()
        page.wait_for_function("() => (" + MAP + ")('o-root').list")
        _at_rest(page, "o-root")
        listed = page.evaluate(FLOW, "o-root")
        assert listed["seat"] == "card" and listed["band"] == "" and (fork["band"] == "beside" or _still(fork, listed, "ends")), \
            (fork, listed)
        page.locator('.task-map[data-map-for="o-root"] .task-map-roster [data-back]').click()
        page.wait_for_function("() => (" + MAP + ")('o-root').open")
        _at_rest(page, "o-root")
        back = page.evaluate(FLOW, "o-root")
        assert back["seat"] == "head" and back["band"] == fork["band"] and _still(fork, back) and _still(fork, back, "ends") \
            and _still(fork, back, "starts"), (fork, back)


# ---- 23d. A command held while the team grows stays under the pointer ------------------------------------------
# The trusted presses the page sees, each by the button it reached (Team by its door, the model fact as Model, else its
# words), and how many task control menus (Stop…'s) opened.
NAMED = "(b) => b.dataset.team ? 'Team' : b.classList.contains('card-model-fact') ? 'Model' : b.textContent.trim()"
PRESSES = """() => { const named = """ + NAMED + """; window.presses = []; window.menus = 0;
    for (const type of ['pointerdown', 'pointerup', 'click']) {
        document.addEventListener(type, (e) => { const b = e.target.closest?.('button');
            window.presses.push([type, e.isTrusted, b ? named(b) : '']); }, true); }
    new MutationObserver((records) => { for (const r of records) for (const n of r.addedNodes) {
        if (n.classList?.contains('task-control-menu')) window.menus += 1; } })
        .observe(document.body, {childList: true}); }"""
# The root's commands and model fact (each by its name, whether it is a button, and where it stands in its card's own
# pixels), what the point `at` reaches, whether it lies outside the card, and Stop…'s menu: its box and whether its first
# command takes a press.
HELD = """([id, at]) => { const named = """ + NAMED + """;
    const card = document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]`);
    const c = card.getBoundingClientRect(), hit = at && document.elementFromPoint(at[0], at[1]);
    const b = hit?.closest('button'), menu = document.querySelector('.task-control-menu'), first = menu?.querySelector('button:enabled');
    const r = (el) => { const x = el.getBoundingClientRect(); return {l: x.left, t: x.top, r: x.right, b: x.bottom}; };
    return {commands: [...card.querySelectorAll(':scope > .chat-live-foot .chat-live-actions > button, :scope > .chat-live-foot .card-model-fact')]
            .filter((el) => el.getClientRects().length).map((el) => { const x = el.getBoundingClientRect();
                return [named(el), el.matches('button'), x.left - c.left, x.top - c.top]; }),
        hit: b ? named(b) : '', outside: Boolean(hit) && !card.contains(hit), menu: Boolean(menu),
        menuBox: menu ? r(menu) : null, reaches: Boolean(first) && (() => { const x = first.getBoundingClientRect();
            return first.contains(document.elementFromPoint(x.left + x.width / 2, x.top + x.height / 2)); })()}; }"""
STOP_BOX = """id => { const b = [...document.querySelectorAll(`#chat-messages > .chat-live-card[data-task-id="${id}"] > .chat-live-foot .chat-live-actions > button`)]
    .find((el) => el.textContent.trim() === 'Stop…').getBoundingClientRect(); return {l: b.left, t: b.top, r: b.right, b: b.bottom}; }"""
OVERFLOWS = "() => { const f = document.querySelector('#chat-messages'); return f.scrollHeight > f.clientHeight + 200; }"


@pytest.mark.parametrize("engine,theme", [("webkit", "dark"), ("chromium", "light")])
def test_a_command_held_while_helpers_arrive_takes_its_press(engine, theme):
    """The root's words flow around its fork, so a fork that grows moves the commands under them. A reader holding a
    command of the root's card (Stop…, its model, Team) with a still pointer while helpers arrive, the first included,
    keeps it under the pointer: the map's background paint waits for the press to end, then comes at once. In a feed
    followed at its end, that paint keeps the end before the click, so Stop…'s menu opens at the command where it then
    stands and stays open, holding the card as its trigger says until a deliberate scroll closes it. The model's press
    opens its sheet; Team let go opens its
    list with every helper come meanwhile, and Back draws them on the fork. A context menu taking a press over (WebKit
    then sends no release) ends the wait, and so does a pointer leaving the command while its button is still down; its
    release elsewhere presses nothing."""
    playwright = _skip_without_smoke()
    crew = (*ORLA_CREW, ("o-e", "Fares"), ("o-f", "Cafés"))
    card = '#chat-messages > .chat-live-card[data-task-id="o-root"]'
    state = _ferry_state(root="o-root")

    def given():
        """What /api/state answers now: the root's stored record has the server offer its model control there too."""
        return with_work_fields(room["state"], room["raw"], **room["reads"])

    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, 1100, 750, state=state, raw=_asked("o-root"),
                                                      reads=card_b._stored_running(_asked("o-root"))) as room:
        page = room["page"]
        # Earlier notes fill the feed; the reader follows its end, where the root is the newest card, with no helper yet.
        early = [_say(f"o-early-{i}", "An earlier and unrelated delivery note, checked in full. " * 4, _at(f"22:2{i}"),
                      model="model-bravo-5.5") for i in range(6)]
        room["emit"]([*early, *(_done(f"o-early-{i}", _at(f"22:2{i}:30")) for i in range(6)),
                      _say("o-root", ORLA_LINE, _at("22:40"), suggested_name=ORLA, model=card_b.MODEL, cancelable=True)])
        page.evaluate("giveState", given())
        _settle(page)
        page.locator("#chat-messages").evaluate("f => { f.scrollTop = f.scrollHeight; }")
        _settle(page)
        assert page.evaluate(OVERFLOWS) and page.evaluate(AT_END) and _map(page, "o-root") is None
        page.evaluate(PRESSES)

        come = [0]   # how many helpers have come

        def arrive(n):
            """Helpers up to the `n`th come, their cards in the page."""
            room["state"].update(_ferry_state(*(kid for kid, _ in crew[:n]), root="o-root"))
            line = "Working through its part."
            room["emit"]([_kid(kid, "o-root", "o-root", role, "running", line, _at(f"22:46:{i}0"), model="glm-5.3")
                          for i, (kid, role) in enumerate(crew) if come[0] <= i < n])
            come[0] = n
            page.evaluate("giveState", given())
            page.wait_for_function("id => document.querySelector(`.chat-live-card[data-task-id=\"${id}\"]`)",
                                   arg=crew[n - 1][0])
            _settle(page)

        def hold(name, n):
            """Presses `name` and holds it, still, while helpers up to the `n`th arrive: nothing it reads moves. Returns
            the commands as they stood before the press."""
            before = page.evaluate(HELD, ["o-root", None])
            command = (_door(page, "o-root") if name == "Team" else page.locator(f"{card} > .chat-live-foot .card-model-fact")
                       if name == "Model" else page.locator(f"{card} > .chat-live-foot .chat-live-actions > button", has_text=name))
            box = command.bounding_box()
            at = [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]
            page.mouse.move(*at)
            page.mouse.down()
            was = _map(page, "o-root") or {}
            arrive(n)
            held, facts = page.evaluate(HELD, ["o-root", at]), _map(page, "o-root") or {}
            assert held["hit"] == name and held["commands"] == before["commands"], (name, before, held)
            assert facts.get("drawn") == was.get("drawn") and facts.get("door") == was.get("door"), (name, was, facts)
            if shot := _evidence(f"task-map/{engine}-1100-held-{name.rstrip('…')}-{n}.png"):
                page.screenshot(path=shot)   # the window, not the card: an element's capture would scroll it
            return before["commands"]

        def clicks():
            return [p for p in page.evaluate("window.presses") if p[0] == "click" and p[2]]

        def outside():
            c = page.locator(card).bounding_box()
            return next(at for at in ([c["x"] - 8, c["y"] + 24], [c["x"] + c["width"] + 12, c["y"] + 24])
                        if page.evaluate(HELD, ["o-root", at])["outside"])

        # Stop… held while the first helper comes, the feed followed at its end. Let go, the fork comes and the end is
        # kept before the click: Stop… stands elsewhere in its card (in the window it may not move, the end being kept),
        # its menu opens once at the command where it now stands and stays open, its first command taking a press; the
        # end is still followed. A scroll of the feed by the reader closes it.
        commands = page.evaluate(HELD, ["o-root", None])["commands"]
        assert ["Model", True] in [command[:2] for command in commands], ("the model's control is offered", commands)
        start = hold("Stop…", 1)
        page.mouse.up()
        page.wait_for_function("() => (" + MAP + ")('o-root')?.open")
        _at_rest(page, "o-root")
        moved, after = page.evaluate(STOP_BOX, "o-root"), page.evaluate(HELD, ["o-root", None])
        assert clicks() == [["click", True, "Stop…"]] and page.evaluate("window.menus") == 1, page.evaluate("window.presses")
        was, now = (next(command for command in commands if command[0] == "Stop…") for commands in (start, after["commands"]))
        assert max(abs(now[2] - was[2]), abs(now[3] - was[3])) > 4 and page.evaluate(AT_END), (was, now)
        menu = after["menuBox"]
        assert after["menu"] and after["reaches"] and abs(menu["r"] - moved["r"]) <= 2 \
            and min(abs(menu["t"] - moved["b"]), abs(moved["t"] - menu["b"])) <= 12, (moved, after)
        if shot := _evidence(f"task-map/{engine}-1100-held-Stop-menu.png"):
            page.screenshot(path=shot)
        feed = page.locator("#chat-messages").bounding_box()
        page.mouse.move(feed["x"] + 40, feed["y"] + feed["height"] / 2)
        page.mouse.wheel(0, -160)
        page.wait_for_function("() => !document.querySelector('.task-control-menu')")

        # The model fact held while two more come; let go, its press opens this card's Model sheet (its head drawn without
        # the catalogue, card_model.js), the one sheet open and its own fact expanded. Escape closes it.
        page.locator(card).scroll_into_view_if_needed()
        _at_rest(page, "o-root")
        page.evaluate("window.presses = []")
        hold("Model", 3)
        page.mouse.up()
        page.wait_for_selector(".ui-popup.model-sheet .card-model-head", timeout=10_000)
        assert clicks() == [["click", True, "Model"]], page.evaluate("window.presses")
        assert _model_sheet(page) == ONE_SHEET, ("the press opens this card's Model", _model_sheet(page))
        page.keyboard.press("Escape")
        page.wait_for_function("() => !document.querySelector('.ui-popup.model-sheet')")
        assert _command(page, "Model").get_attribute("aria-expanded") == "false"
        _at_rest(page, "o-root")

        # Team held while a fourth comes; let go, it opens its list with all four, and Back draws them on the fork.
        page.locator(card).scroll_into_view_if_needed()
        _at_rest(page, "o-root")
        page.evaluate("window.presses = []")
        hold("Team", 4)
        page.mouse.up()
        page.wait_for_function("() => (" + MAP + ")('o-root').list")
        listed = _at_rest(page, "o-root")
        assert sorted(listed["listed"]) == ["o-a", "o-b", "o-c", "o-d"] and listed["door"] == "Team, 4 subagents", listed
        assert clicks() == [["click", True, "Team"]]
        page.locator('.task-map[data-map-for="o-root"] .task-map-roster [data-back]').click()
        page.wait_for_function("() => (" + MAP + ")('o-root').open")
        drawn = _at_rest(page, "o-root")["drawn"]
        assert drawn[0] == "o-root" and sorted(drawn[1:]) == ["o-a", "o-b", "o-c", "o-d"], drawn

        # Team held while a fifth comes, then a context menu takes the press over: the door counts five with the button
        # still down; the pointer leaves the card and its release out there presses nothing.
        page.locator(card).scroll_into_view_if_needed()
        _at_rest(page, "o-root")
        page.evaluate("window.presses = []")
        hold("Team", 5)
        page.evaluate("() => window.dispatchEvent(new MouseEvent('contextmenu'))")
        page.wait_for_function("() => (" + MAP + ")('o-root').door === 'Team, 5 subagents'")
        page.mouse.move(*outside(), steps=4)
        page.mouse.up()
        _settle(page)
        assert not _map(page, "o-root")["list"] and not clicks(), clicks()

        # Team held while a sixth comes, then the pointer leaves the card: its door counts six with the button still down,
        # and the release out there presses nothing.
        page.locator(card).scroll_into_view_if_needed()
        _at_rest(page, "o-root")
        page.evaluate("window.presses = []")
        hold("Team", 6)
        page.mouse.move(*outside(), steps=4)
        page.wait_for_function("() => (" + MAP + ")('o-root').door === 'Team, 6 subagents'")
        page.mouse.up()
        _settle(page)
        assert not _map(page, "o-root")["list"] and not clicks(), clicks()



# The 23d room's helpers, the census counting the first `n` (its ids before or after their cards), their cards from the
# `first` to the `last`, and the room a reader follows at its end, its root the newest card with no helper yet after
# `notes` earlier ones (none: a room as short as a new one's, with nothing to scroll).
CREW = (*ORLA_CREW, ("o-e", "Fares"), ("o-f", "Cafés"))
ROOT = '#chat-messages > .chat-live-card[data-task-id="o-root"]'


def _census(room, n):
    room["state"].update(_ferry_state(*(kid for kid, _ in CREW[:n]), root="o-root"))
    room["page"].evaluate("giveState", with_work_fields(room["state"], room["raw"], **room["reads"]))


def _cards(room, first, last):
    frames = [_kid(kid, "o-root", "o-root", role, "running", "Working through its part.", _at(f"22:46:{i}0"), model="glm-5.3")
              for i, (kid, role) in enumerate(CREW) if first <= i < last]
    room["emit"](frames)
    room["page"].wait_for_function("id => document.querySelector(`.chat-live-card[data-task-id=\"${id}\"]`)",
                                   arg=CREW[last - 1][0])
    return frames


def _followed_root(pw, engine, theme, **room):
    state = _ferry_state(root="o-root")
    return card_room(pw, engine, theme, 1100, 750, state=state, raw=_asked("o-root"),
                     reads=card_b._stored_running(_asked("o-root")), **room)


def _follow(room, notes=6):
    page = room["page"]
    early = [_say(f"o-early-{i}", "An earlier and unrelated delivery note, checked in full. " * 4, _at(f"22:2{i}"),
                  model="model-bravo-5.5") for i in range(notes)]
    frames = [*early, *(_done(f"o-early-{i}", _at(f"22:2{i}:30")) for i in range(notes)),
              _say("o-root", ORLA_LINE, _at("22:40"), suggested_name=ORLA, model=card_b.MODEL, cancelable=True)]
    room["emit"](frames)
    _census(room, 0)
    _settle(page)
    page.locator("#chat-messages").evaluate("f => { f.scrollTop = f.scrollHeight; }")
    _settle(page)
    assert page.evaluate(OVERFLOWS) is bool(notes) and page.evaluate(AT_END) and _map(page, "o-root") is None
    page.evaluate(PRESSES)
    return frames


def _clicks(page):
    return [p for p in page.evaluate("window.presses") if p[0] == "click" and p[2]]


def _command(page, name):
    return (_door(page, "o-root") if name == "Team" else page.locator(f"{ROOT} > .chat-live-foot .card-model-fact")
            if name == "Model" else page.locator(f"{ROOT} > .chat-live-foot .chat-live-actions > button", has_text=name))


def _near(a, b):
    return all(abs(a[k] - b[k]) <= 0.5 for k in ("l", "t", "r", "b"))


# The Model sheets open, the cards whose model fact is expanded and the root's own: one sheet, the root's, opened.
ONE_SHEET = {"sheets": 1, "expanded": ["o-root"], "mine": "true"}


def _model_sheet(page):
    return page.evaluate("""(fact) => ({ sheets: document.querySelectorAll('.ui-popup.model-sheet').length,
        expanded: [...document.querySelectorAll('.card-model-fact[aria-expanded="true"]')]
            .map((node) => node.closest('.chat-live-card')?.dataset.taskId),
        mine: document.querySelector(fact)?.getAttribute('aria-expanded') })""", f"{ROOT} > .chat-live-foot .card-model-fact")


def _line_says(page, words):
    """Waits for the root's visible line to say `words` (FACE reads only a line that is shown)."""
    page.wait_for_function("words => (" + FACE + ")('o-root').line.includes(words)", arg=words)


@pytest.mark.parametrize("engine,theme", [("webkit", "dark"), ("chromium", "light")])
def test_an_open_popup_holds_its_card_while_helpers_arrive_until_it_closes(engine, theme):
    """Stop…'s menu opened by a click (no press held any more) on the root of a feed followed at its end. Helpers arrive,
    the first and then two more, each census before its cards: the map's paint and the root's line wait for the menu
    (its trigger expanded), so Stop… and the menu stand where they stood and the end is still followed. A deliberate
    scroll still closes the menu; then the fork draws all three at once. The Model's sheet opened the same way holds a
    fourth the same, and Escape closing it, with no press anywhere, paints it."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, _followed_root(pw, engine, theme) as room:
        page = room["page"]
        _follow(room)
        _command(page, "Stop…").click()
        page.wait_for_selector(".task-control-menu")
        before, face, stop = page.evaluate(HELD, ["o-root", None]), page.evaluate(FACE, "o-root"), page.evaluate(STOP_BOX, "o-root")
        for first, last in ((0, 1), (1, 3)):
            _census(room, last)
            _cards(room, first, last)
            _settle(page)
            now = page.evaluate(HELD, ["o-root", None])
            assert now["menu"] and now["reaches"] and _near(now["menuBox"], before["menuBox"]) \
                and now["commands"] == before["commands"] and _near(page.evaluate(STOP_BOX, "o-root"), stop), (last, before, now)
            assert page.evaluate(FACE, "o-root")["line"] == face["line"] and page.evaluate(AT_END) \
                and _map(page, "o-root") is None, (last, face, page.evaluate(FACE, "o-root"))
        if shot := _evidence(f"task-map/{engine}-1100-open-Stop-menu-3.png"):
            page.screenshot(path=shot)
        feed = page.locator("#chat-messages").bounding_box()
        page.mouse.move(feed["x"] + 40, feed["y"] + feed["height"] / 2)
        page.mouse.wheel(0, -160)
        page.wait_for_function("() => !document.querySelector('.task-control-menu')")
        page.wait_for_function("() => (" + MAP + ")('o-root')?.drawn.length === 4")
        assert page.evaluate("window.menus") == 1 and _clicks(page) == [["click", True, "Stop…"]], page.evaluate("window.presses")

        page.locator(ROOT).scroll_into_view_if_needed()
        drawn = _at_rest(page, "o-root")
        model = _command(page, "Model")
        model.click()
        page.wait_for_selector(".ui-popup.model-sheet .card-model-head", timeout=10_000)
        place = model.bounding_box()
        _census(room, 4)
        _cards(room, 3, 4)
        _settle(page)
        held = _map(page, "o-root")
        assert held["drawn"] == drawn["drawn"] and held["door"] == drawn["door"] == "Team, 3 subagents" \
            and model.bounding_box() == place, (drawn, held)
        page.keyboard.press("Escape")
        page.wait_for_function("() => !document.querySelector('.ui-popup.model-sheet')")
        page.wait_for_function("() => (" + MAP + ")('o-root')?.door === 'Team, 4 subagents'")
        assert len(_at_rest(page, "o-root")["drawn"]) == 5


@pytest.mark.parametrize("engine,theme", [("webkit", "dark"), ("chromium", "light")])
def test_a_count_of_helpers_before_their_cards_moves_nothing_under_a_held_command(engine, theme):
    """The census may count helpers before their cards come (their first frames on their way), and the root's line then
    keeps that count until the map holds them; their cards may as well come first. The Model's sheet opened by a click
    before any helper holds the line while the census counts the first two; Escape, with no card come and so no map
    watching the card, lets it say that count. Either order then, under a held command of the root's card, moves nothing:
    the Model held while their cards come; Team held while the census counts two more, then their cards; Team held while
    two more cards come, then their census. The line keeps the form it shows, the commands where they stood and the map
    as drawn. Let go, the map paints at the click's capture, before the click opens the Model's sheet from where its fact
    then stands, or Team's list with every helper come meanwhile; the fork drawn again names the first four, the list
    every one, and the line says no count the map already shows."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, _followed_root(pw, engine, theme) as room:
        page = room["page"]
        _follow(room)

        def held_through(name, *steps):
            box = _command(page, name).bounding_box()
            at = [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]
            before, line, was = page.evaluate(HELD, ["o-root", None]), page.evaluate(FACE, "o-root")["line"], _map(page, "o-root") or {}
            page.mouse.move(*at)
            page.mouse.down()
            for i, step in enumerate(steps):
                step()
                _settle(page)
                now, facts = page.evaluate(HELD, ["o-root", at]), _map(page, "o-root") or {}
                assert now["hit"] == name and now["commands"] == before["commands"] \
                    and page.evaluate(FACE, "o-root")["line"] == line, (name, i, before, now, line, page.evaluate(FACE, "o-root"))
                assert facts.get("drawn") == was.get("drawn") and facts.get("door") == was.get("door"), (name, i, was, facts)
            page.mouse.up()
            return line

        _command(page, "Model").click()
        page.wait_for_selector(".ui-popup.model-sheet .card-model-head", timeout=10_000)
        line = page.evaluate(FACE, "o-root")["line"]
        _census(room, 2)
        _settle(page)
        assert page.evaluate(FACE, "o-root")["line"] == line and "still working" not in line and _map(page, "o-root") is None
        page.keyboard.press("Escape")
        page.wait_for_function("() => !document.querySelector('.ui-popup.model-sheet')")
        _line_says(page, "2 subagents still working")
        assert _map(page, "o-root") is None

        page.evaluate("window.presses = []")
        held_through("Model", lambda: _cards(room, 0, 2))
        page.wait_for_selector(".ui-popup.model-sheet .card-model-head", timeout=10_000)
        drawn = _at_rest(page, "o-root")["drawn"]
        assert drawn[0] == "o-root" and sorted(drawn[1:]) == ["o-a", "o-b"] and _model_sheet(page) == ONE_SHEET \
            and _clicks(page) == [["click", True, "Model"]], (drawn, _model_sheet(page), page.evaluate("window.presses"))
        assert "still working" not in page.evaluate(FACE, "o-root")["line"], page.evaluate(FACE, "o-root")
        page.keyboard.press("Escape")
        page.wait_for_function("() => !document.querySelector('.ui-popup.model-sheet')")
        assert _at_rest(page, "o-root")["drawn"] == drawn

        for n, steps in ((4, (lambda: _census(room, 4), lambda: _cards(room, 2, 4))),
                         (6, (lambda: _cards(room, 4, 6), lambda: _census(room, 6)))):
            page.locator(ROOT).scroll_into_view_if_needed()
            _at_rest(page, "o-root")
            page.evaluate("window.presses = []")
            held_through("Team", *steps)
            page.wait_for_function("() => (" + MAP + ")('o-root').list")
            listed = _at_rest(page, "o-root")
            crew = sorted(kid for kid, _ in CREW[:n])
            assert sorted(listed["listed"]) == crew and listed["door"] == f"Team, {n} subagents" \
                and _clicks(page) == [["click", True, "Team"]], (n, listed, page.evaluate("window.presses"))
            page.locator('.task-map[data-map-for="o-root"] .task-map-roster [data-back]').click()
            page.wait_for_function("() => (" + MAP + ")('o-root')?.open")
            fork = _at_rest(page, "o-root")
            # The fork names the whole crew while four rows hold it, else three of them and the rest (task_map_layout.js
            # rowsFor); Team counts and lists them all.
            named = fork["drawn"][1:] if n <= 4 else fork["drawn"][1:-1]
            assert fork["drawn"][0] == "o-root" and set(named) <= set(crew) and len(named) == (n if n <= 4 else 3) \
                and (n <= 4 or fork["drawn"][-1] == "more") and fork["door"] == f"Team, {n} subagents", (n, fork)
            assert "still working" not in page.evaluate(FACE, "o-root")["line"], (n, page.evaluate(FACE, "o-root"))


def test_a_finger_on_a_command_while_helpers_arrive_mid_tap_opens_it_where_it_stands():
    """Chromium under a real finger (trusted touchStart and touchEnd apart, sent over CDP): it sends the release's
    pointerup before touchend and hit-tests the tap's click after it. Stop… touched in a feed followed at its end, the
    first helper's census and card arrive between touchStart and touchEnd: nothing moves under the finger; the tap's
    click opens Stop…'s menu once, at the command where the fork's paint then put it, the end still followed. Team
    touched while a second helper arrives, then the touch cancelled (no click): the hold lets go, the fork draws the
    second, and nothing is pressed."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, _followed_root(pw, "chromium", "light", coarse=True) as room:
        page = room["page"]
        _follow(room)
        cdp = page.context.new_cdp_session(page)

        def finger(kind, at=None):
            cdp.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": at[0], "y": at[1], "id": 1}] if at else []})

        try:
            box = _command(page, "Stop…").bounding_box()
            at = [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]
            start = page.evaluate(HELD, ["o-root", None])
            finger("touchStart", at)
            _census(room, 1)
            _cards(room, 0, 1)
            now = page.evaluate(HELD, ["o-root", at])
            assert now["hit"] == "Stop…" and now["commands"] == start["commands"] and _map(page, "o-root") is None, (start, now)
            finger("touchEnd")
            page.wait_for_selector(".task-control-menu")
            page.wait_for_function("() => (" + MAP + ")('o-root')?.open")
            moved, after = page.evaluate(STOP_BOX, "o-root"), page.evaluate(HELD, ["o-root", None])
            assert _clicks(page) == [["click", True, "Stop…"]] and page.evaluate("window.menus") == 1, page.evaluate("window.presses")
            was, came = (next(c for c in commands if c[0] == "Stop…") for commands in (start["commands"], after["commands"]))
            menu = after["menuBox"]
            assert max(abs(came[2] - was[2]), abs(came[3] - was[3])) > 4 and page.evaluate(AT_END) and after["reaches"] \
                and min(abs(menu["t"] - moved["b"]), abs(moved["t"] - menu["b"])) <= 12, (was, came, moved, after)
            feed = page.locator("#chat-messages").bounding_box()
            page.mouse.move(feed["x"] + 40, feed["y"] + feed["height"] / 2)
            page.mouse.wheel(0, -160)
            page.wait_for_function("() => !document.querySelector('.task-control-menu')")

            page.locator(ROOT).scroll_into_view_if_needed()
            drawn = _at_rest(page, "o-root")
            page.evaluate("window.presses = []")
            box = _door(page, "o-root").bounding_box()
            finger("touchStart", [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2])
            _census(room, 2)
            _cards(room, 1, 2)
            assert _map(page, "o-root")["drawn"] == drawn["drawn"]
            finger("touchCancel")
            page.wait_for_function("() => (" + MAP + ")('o-root')?.drawn.length === 3")
            _settle(page)
            assert not _map(page, "o-root")["list"] and not _clicks(page), page.evaluate("window.presses")
        finally:
            cdp.detach()


# What a pen's first hover after its lift finds: the root's map drawn yet, and the command under it.
PEN_HOVER = """() => { window.hover = null; addEventListener('pointermove', (e) => {
    if (e.pointerType !== 'pen' || window.hover) return;
    window.hover = [Boolean(document.querySelector('.task-map[data-map-for="o-root"]')),
        document.elementFromPoint(e.clientX, e.clientY)?.closest('button')?.textContent.trim() || '']; }); }"""


def test_a_pen_lifted_with_no_click_keeps_its_command_held_through_its_hover_for_a_taps_time():
    """Chromium under a pen (CDP `pointerType: "pen"`, as test_project_pin_browser.py presses one). Stop… pressed in a
    feed followed at its end while the first helper's census and card arrive; the pen lifts with no click (a tap whose
    click comes late, if at all) and hovers in range: its hover leaves the hold standing, Stop… under it and the fork
    not drawn. The tap's time lets go: the fork draws the helper, and nothing is pressed."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, _followed_root(pw, "chromium", "light") as room:
        page = room["page"]
        _follow(room)
        cdp = page.context.new_cdp_session(page)
        try:
            box = _command(page, "Stop…").bounding_box()
            pen = {"x": box["x"] + box["width"] / 2, "y": box["y"] + box["height"] / 2, "pointerType": "pen"}
            cdp.send("Input.dispatchMouseEvent", {"type": "mousePressed", "button": "left", **pen})   # clickCount 0
            _census(room, 1)
            _cards(room, 0, 1)
            _settle(page)
            if shot := _evidence("task-map/chromium-1100-pen-held-Stop.png"):
                page.screenshot(path=shot)
            page.evaluate(PEN_HOVER)
            cdp.send("Input.dispatchMouseEvent", {"type": "mouseReleased", "button": "left", **pen})
            cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", **pen, "x": pen["x"] + 3})
            page.wait_for_function("() => window.hover")
            assert page.evaluate("window.hover") == [False, "Stop…"], page.evaluate("window.presses")
            page.wait_for_function("() => (" + MAP + ")('o-root')?.open")
            _settle(page)
            assert not _clicks(page) and page.evaluate("window.menus") == 0, page.evaluate("window.presses")
        finally:
            cdp.detach()


# Children keep a card's opened notes short (style.css), and the notes lie under its commands: at a followed end, notes
# that shorten send every line above them down. The root's notes as drawn, whether its card holds children, and the
# count its Details names.
NOTES_HEIGHT = f"() => document.querySelector('{ROOT} > .chat-live-timeline').getBoundingClientRect().height"
CHILDREN = f"() => document.querySelector('{ROOT}').hasAttribute('data-children')"
COUNT = f"() => document.querySelector('{ROOT} > .chat-live-summary-button [data-live-count]').textContent"
# The same of any card (`sel`): its opened notes' height and whether it holds children.
OPEN_NOTES = """sel => { const card = document.querySelector(sel);
    return {height: card.querySelector(':scope > .chat-live-timeline').getBoundingClientRect().height,
            children: card.hasAttribute('data-children')}; }"""
ROOT_NOTES = [_say("o-root", f"Step {i}: one more harbour café checked against the ferry timetable. " * 2, _at(f"22:41:{i:02d}"))
              for i in range(1, 15)]
# How many of the opened notes of a card (`sel`) say `words`, each its own line.
SAID_LINES = """([sel, words]) => [...document.querySelectorAll(`${sel} > .chat-live-timeline .chat-live-line`)]
    .filter((line) => !line.hidden && line.textContent.includes(words)).length"""


def _open_notes(room, card=ROOT, height=900, said=("harbour café checked", 14)):
    """Opens the Details of `card` on its long notes at the end of the followed feed, in a window `height` tall (its
    commands well inside the feed above the notes), once they show each of their `said` lines (words, how many); returns
    the notes' height, no child held yet."""
    page = room["page"]
    page.set_viewport_size({"width": 1100, "height": height})
    page.locator(f"{card} > .chat-live-summary-button [data-live-disclosure]").click()
    page.wait_for_function(f"([sel, words]) => ({SAID_LINES})([sel, words]) === {said[1]}", arg=[card, said[0]])
    _settle(page)
    page.locator("#chat-messages").evaluate("f => { f.scrollTop = f.scrollHeight; }")
    _settle(page)
    notes = page.evaluate(OPEN_NOTES, card)
    assert notes["height"] > 300 and not notes["children"] and page.evaluate(OVERFLOWS) and page.evaluate(AT_END), notes
    page.evaluate("window.presses = []")
    return notes["height"]


@pytest.mark.parametrize("engine,theme,hold", [("webkit", "dark", "press"), ("chromium", "light", "menu")])
def test_a_first_helper_shortens_the_open_notes_only_once_a_held_command_lets_go(engine, theme, hold):
    """The root at the end of a followed feed reads fifteen notes with Details open. Stop… pressed and held (WebKit), or
    its menu open (Chromium), while the first helper's census and card come: the notes keep their height, so Stop…, its
    menu and the end stand. Let go, the notes shorten before the click opens the menu once at Stop… where it then
    stands, the end followed; a scroll of the feed closing the menu shortens them the same."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, _followed_root(pw, engine, theme) as room:
        page = room["page"]
        _follow(room)
        room["emit"](ROOT_NOTES)
        tall = _open_notes(room)
        box = _command(page, "Stop…").bounding_box()
        at = [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]
        assert page.evaluate(HELD, ["o-root", at])["hit"] == "Stop…", box
        if hold == "press":
            page.mouse.move(*at)
            page.mouse.down()
        else:
            page.mouse.click(*at)
            page.wait_for_selector(".task-control-menu")
        before, stop = page.evaluate(HELD, ["o-root", at]), page.evaluate(STOP_BOX, "o-root")
        line = page.evaluate(FACE, "o-root")["line"]
        _census(room, 1)
        _cards(room, 0, 1)
        _settle(page)
        now = page.evaluate(HELD, ["o-root", at])
        assert page.evaluate(NOTES_HEIGHT) == tall and not page.evaluate(CHILDREN) and page.evaluate(AT_END) \
            and _map(page, "o-root") is None and "1 child" in page.evaluate(COUNT), (tall, page.evaluate(NOTES_HEIGHT))
        kept = now["hit"] == "Stop…" if hold == "press" \
            else now["menu"] and now["reaches"] and _near(now["menuBox"], before["menuBox"])
        assert kept and _near(page.evaluate(STOP_BOX, "o-root"), stop) and now["commands"] == before["commands"] \
            and page.evaluate(FACE, "o-root")["line"] == line, (stop, before, now)
        if hold == "press":
            page.mouse.up()
            page.wait_for_selector(".task-control-menu")
            page.wait_for_function("() => (" + MAP + ")('o-root')?.open")
        else:   # in the feed's own gutter: a wheel over the notes scrolls their own box, which leaves Stop… where it is
            feed = page.locator("#chat-messages").bounding_box()
            page.mouse.move(feed["x"] + feed["width"] - 40, feed["y"] + feed["height"] / 2)
            page.mouse.wheel(0, -160)
            page.wait_for_function("() => !document.querySelector('.task-control-menu')")
            page.wait_for_function("() => (" + MAP + ")('o-root')?.drawn.length === 2")
        _at_rest(page, "o-root")
        assert page.evaluate(CHILDREN) and page.evaluate(NOTES_HEIGHT) < tall - 100 and page.evaluate("window.menus") == 1 \
            and _clicks(page) == [["click", True, "Stop…"]], (tall, page.evaluate(NOTES_HEIGHT), page.evaluate("window.presses"))
        if hold == "press":
            moved, after = page.evaluate(STOP_BOX, "o-root"), page.evaluate(HELD, ["o-root", None])
            menu = after["menuBox"]
            assert after["menu"] and after["reaches"] and page.evaluate(AT_END) and abs(menu["r"] - moved["r"]) <= 2 \
                and min(abs(menu["t"] - moved["b"]), abs(moved["t"] - menu["b"])) <= 12, (moved, after)


@pytest.mark.parametrize("engine,theme", [("webkit", "light"), ("chromium", "dark")])
def test_a_press_on_the_model_closing_stops_menu_keeps_the_open_notes_until_its_one_click(engine, theme):
    """Stop…'s menu stands open on the root reading fifteen notes at the end of a followed feed while the first helper
    comes, so the notes keep their height. A press straight on the model fact closes the menu before the feed takes that
    press, and the press then holds the card: the notes, the fact, the line and the end stand while it does. Let go, the
    notes shorten at the click's capture, and that one click opens the root's Model sheet where its fact then stands."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, _followed_root(pw, engine, theme) as room:
        page = room["page"]
        _follow(room)
        room["emit"](ROOT_NOTES)
        tall = _open_notes(room)
        _command(page, "Stop…").click()
        page.wait_for_selector(".task-control-menu")
        _census(room, 1)
        _cards(room, 0, 1)
        _settle(page)
        model, line = _command(page, "Model"), page.evaluate(FACE, "o-root")["line"]
        box = model.bounding_box()
        at = [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]
        assert page.evaluate(NOTES_HEIGHT) == tall and page.evaluate(HELD, ["o-root", at])["hit"] == "Model", box
        page.mouse.move(*at)
        page.mouse.down()
        page.wait_for_function("() => !document.querySelector('.task-control-menu')")
        _settle(page)
        held = page.evaluate(HELD, ["o-root", at])
        assert page.evaluate(NOTES_HEIGHT) == tall and not page.evaluate(CHILDREN) and page.evaluate(AT_END) \
            and held["hit"] == "Model" and model.bounding_box() == box and page.evaluate(FACE, "o-root")["line"] == line \
            and _map(page, "o-root") is None, (tall, page.evaluate(NOTES_HEIGHT), box, model.bounding_box(), held)
        if shot := _evidence(f"task-map/{engine}-1100-held-notes-Stop-Model.png"):
            page.screenshot(path=shot)
        page.mouse.up()
        page.wait_for_selector(".ui-popup.model-sheet .card-model-head", timeout=10_000)
        _at_rest(page, "o-root")
        assert page.evaluate(CHILDREN) and page.evaluate(NOTES_HEIGHT) < tall - 100 and page.evaluate(AT_END) \
            and _model_sheet(page) == ONE_SHEET and page.evaluate("window.menus") == 1 \
            and _clicks(page) == [["click", True, "Stop…"], ["click", True, "Model"]], \
            (page.evaluate(NOTES_HEIGHT), _model_sheet(page), page.evaluate("window.presses"))
        if shot := _evidence(f"task-map/{engine}-1100-released-notes-Stop-Model.png"):
            page.screenshot(path=shot)


def test_team_held_while_unplaced_helpers_are_counted_keeps_their_count_and_one_click_opens_them_all():
    """A 620px card whose fork draws the one helper come of the two the server counts, its line saying that count. Team
    held while the missing helper's card and a third's come, then the census counts three: those cards wait unplaced
    for the press, so the line keeps the server's count, now three, and Team stays under the pointer throughout. Let go,
    one click opens Team's list with all three; Back draws them on the fork, and the line leaves the count to the map."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, _followed_root(pw, "webkit", "light") as room:
        page = room["page"]
        _follow(room)
        assert abs(card_b._size_card(page, "o-root", 620) - 620) <= 1, page.viewport_size
        _census(room, 2)
        _cards(room, 0, 1)
        page.wait_for_function("() => (" + MAP + ")('o-root')?.drawn.length === 2")
        _line_says(page, "2 subagents still working")
        page.locator(ROOT).scroll_into_view_if_needed()
        was = _at_rest(page, "o-root")
        box = _door(page, "o-root").bounding_box()
        at = [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]
        before = page.evaluate(HELD, ["o-root", at])
        assert before["hit"] == "Team" and was["door"] == "Team, 1 subagent", (before, was)
        page.evaluate("window.presses = []")
        page.mouse.move(*at)
        page.mouse.down()
        for step, count in ((lambda: _cards(room, 1, 3), "2 subagents still working"),
                            (lambda: _census(room, 3), "3 subagents still working")):
            step()
            _settle(page)
            now, facts, face = page.evaluate(HELD, ["o-root", at]), _map(page, "o-root"), page.evaluate(FACE, "o-root")
            assert now["hit"] == "Team" and now["commands"] == before["commands"] and count in face["line"], \
                (count, before, now, face)
            assert facts["drawn"] == was["drawn"] and facts["door"] == was["door"], (count, was, facts)
        page.mouse.up()
        page.wait_for_function("() => (" + MAP + ")('o-root').list")
        listed = _at_rest(page, "o-root")
        assert sorted(listed["listed"]) == ["o-a", "o-b", "o-c"] and listed["door"] == "Team, 3 subagents" \
            and _clicks(page) == [["click", True, "Team"]], (listed, page.evaluate("window.presses"))
        page.locator('.task-map[data-map-for="o-root"] .task-map-roster [data-back]').click()
        page.wait_for_function("() => (" + MAP + ")('o-root')?.open")
        drawn = _at_rest(page, "o-root")["drawn"]
        assert drawn[0] == "o-root" and sorted(drawn[1:]) == ["o-a", "o-b", "o-c"] \
            and "still working" not in page.evaluate(FACE, "o-root")["line"], (drawn, page.evaluate(FACE, "o-root"))


@pytest.mark.parametrize("engine,theme,hold", [("webkit", "light", "press"), ("chromium", "dark", "menu")])
def test_the_member_read_keeps_its_open_notes_while_its_first_child_comes_under_a_hold_of_its_card(engine, theme, hold):
    """The root and the member its fork reads are one layout. Tides, read in the root's place at the end of a followed feed,
    has its Details open on fourteen saved notes of its own (the room's history read again: a live note replaces the one
    before it) when its own first child comes, under a press on those Details (WebKit) or under the menu of its own Stop
    (Chromium): its notes keep their height, so the pressed Details, or the menu and the end, stand. The pointer leaving
    Details lets that press go with no click, Escape closes the menu: then its notes shorten."""
    playwright = _skip_without_smoke()
    member = '.chat-live-card.subagent[data-task-id="o-a"]'
    disclosure = f"{member} > .chat-live-summary-button [data-live-disclosure]"
    with playwright.sync_playwright() as pw, _followed_root(pw, engine, theme) as room:
        page = room["page"]
        frames = _follow(room)
        _census(room, 1)
        frames += _cards(room, 0, 1)
        gauges = [_kid("o-a", "o-root", "o-root", "Tides", "progress", f"Gauge {i}: one more tide series checked. " * 3,
                       _at(f"22:47:{i:02d}"), model="glm-5.3") for i in range(1, 15)]
        room["rows"][:] = [{**row, "history_id": f"oh-{i:02d}"} for i, row in enumerate(_history(frames + gauges))]
        page.evaluate("() => chat.refreshHistory({revision: 1})")
        _settle(page)
        pick_on_map(page, "o-a")
        _plate_is(page, "o-root", "o-a")
        tall = _open_notes(room, member, 1200, ("one more tide series", 14))
        target = page.locator(disclosure if hold == "press" else f"{member} > .chat-live-foot [data-cancel-run]")
        box, feed = target.bounding_box(), page.locator("#chat-messages").bounding_box()
        at = [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]
        assert feed["y"] <= box["y"] and box["y"] + box["height"] <= feed["y"] + feed["height"], (box, feed)
        if hold == "press":
            page.mouse.move(*at)
            page.mouse.down()
        else:
            page.mouse.click(*at)
            page.wait_for_selector(".task-control-menu")
        before = page.evaluate(HELD, ["o-root", None])
        state = _ferry_state("o-a", "o-a1", root="o-root")
        state["active_chat_activities"][-1]["parent_task_id"] = "o-a"
        room["state"].update(state)
        page.evaluate("giveState", with_work_fields(room["state"], room["raw"], **room["reads"]))
        room["emit"]([_kid("o-a1", "o-a", "o-root", "Gauge reader", "running", "Reading one gauge.", _at("22:48"),
                           model="glm-5.3")])
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"o-a1\"]')")
        _settle(page)
        now = page.evaluate(HELD, ["o-root", None])
        if hold == "press":
            kept = target.bounding_box() == box and page.evaluate(
                "([x, y, sel]) => document.querySelector(sel).contains(document.elementFromPoint(x, y))", [*at, disclosure])
        else:
            kept = now["menu"] and now["reaches"] and _near(now["menuBox"], before["menuBox"]) and page.evaluate(AT_END)
        assert kept and page.evaluate(OPEN_NOTES, member) == {"height": tall, "children": False}, \
            (box, target.bounding_box(), before, now, page.evaluate(OPEN_NOTES, member))
        if hold == "press":
            page.mouse.move(5, 5)   # off Details and every card: the press lets go, and its release presses nothing
        else:
            page.keyboard.press("Escape")
        page.wait_for_function("sel => document.querySelector(sel).hasAttribute('data-children')", arg=member)
        if hold == "press":
            page.mouse.up()
        _settle(page)
        assert page.evaluate(OPEN_NOTES, member)["height"] < tall - 100 \
            and _clicks(page) == ([] if hold == "press" else [["click", True, "Stop this one…"]]), \
            (tall, page.evaluate(OPEN_NOTES, member), page.evaluate("window.presses"))


# The work moved to a Project: its census and its helpers' rows in that Project's chat.
ORLA_PORTAL = {"task_bindings": {"o-root": {"project_id": "alpha", "chat_id": 7}}, "projects": PORTAL_ALPHA["projects"]}
# Whether the point `at` reaches the fork's centre as the root's own team token.
ON_CENTRE = "at => Boolean(document.elementFromPoint(at[0], at[1])?.closest('.task-map-hub[data-hub=\"o-root\"]'))"


def _fork_of_one(room, notes=6):
    """The followed root whose fork draws its first helper, at rest in the window, after `notes` earlier notes."""
    page = room["page"]
    _follow(room, notes)
    _census(room, 1)
    _cards(room, 0, 1)
    page.wait_for_function("() => (" + MAP + ")('o-root')?.drawn.length === 2")
    page.locator(ROOT).scroll_into_view_if_needed()
    _at_rest(page, "o-root")


@pytest.mark.parametrize("engine,theme", [("webkit", "dark"), ("chromium", "light")])
def test_a_root_moved_to_a_project_under_a_held_command_lets_its_map_go_at_once(engine, theme):
    """Main's root whose fork draws its first helper. Stop… pressed and held while two more come keeps the fork as it
    was; the census then moves the work to a Project: the card turns into its portal, and its map, its Team door and its
    fork go at once with the press still down (a map whose root ended is no map a hold keeps). The pointer leaving Stop…
    lets the press go with no click."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, _followed_root(pw, engine, theme) as room:
        page = room["page"]
        _fork_of_one(room)
        box = _command(page, "Stop…").bounding_box()
        at = [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]
        assert page.evaluate(HELD, ["o-root", at])["hit"] == "Stop…", box
        page.mouse.move(*at)
        page.mouse.down()
        _census(room, 3)
        _cards(room, 1, 3)
        _settle(page)
        assert _map(page, "o-root")["drawn"] == ["o-root", "o-a"], _map(page, "o-root")
        moved = _ferry_state(*(kid for kid, _ in CREW[:3]), root="o-root")
        for activity in moved["active_chat_activities"]:
            activity.update(chat_id=7, project_id="alpha")
        room["state"].clear()
        room["state"].update({**moved, **ORLA_PORTAL})
        page.evaluate("giveState", with_work_fields(room["state"], room["raw"], **room["reads"]))
        page.wait_for_function(f"() => document.querySelector('{ROOT}')?.dataset.portal === '1'")
        page.wait_for_function("() => !document.querySelector('.task-map[data-map-for=\"o-root\"], [data-team=\"o-root\"]')")
        assert _map(page, "o-root") is None
        page.mouse.move(5, 5)
        page.mouse.up()
        _settle(page)
        assert not page.query_selector(".task-control-menu") and _clicks(page) == [], page.evaluate("window.presses")


@pytest.mark.parametrize("engine,theme", [("webkit", "light"), ("chromium", "dark")])
def test_a_still_press_on_the_forks_centre_closing_stops_menu_holds_it_until_its_one_click_opens_the_team(engine, theme):
    """Stop…'s menu stands open on the root whose fork draws its first helper while two more come, so the fork keeps
    them off. A still press on the fork's centre (the root's own token: its team) closes the menu before the feed takes
    that press, and the press then holds the fork, the map's own control as any other of the card: the centre stays
    under the pointer while it does. Let go, its one click reaches the centre, whose token the paint draws again only
    after it, and opens Team's list with all three; Back draws the three on the fork."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, _followed_root(pw, engine, theme) as room:
        page = room["page"]
        _fork_of_one(room)
        _command(page, "Stop…").click()
        page.wait_for_selector(".task-control-menu")
        _census(room, 3)
        _cards(room, 1, 3)
        _settle(page)
        hub = page.locator('.task-map[data-map-for="o-root"] .task-map-hub')
        box = hub.bounding_box()
        at = [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]
        assert _map(page, "o-root")["drawn"] == ["o-root", "o-a"] and page.evaluate(ON_CENTRE, at), (box, _map(page, "o-root"))
        page.mouse.move(*at)
        page.mouse.down()
        page.wait_for_function("() => !document.querySelector('.task-control-menu')")
        _settle(page)
        assert hub.bounding_box() == box and page.evaluate(ON_CENTRE, at) \
            and _map(page, "o-root")["drawn"] == ["o-root", "o-a"], (box, hub.bounding_box(), _map(page, "o-root"))
        page.mouse.up()
        page.wait_for_function("() => (" + MAP + ")('o-root')?.list")
        listed = _at_rest(page, "o-root")
        assert sorted(listed["listed"]) == ["o-a", "o-b", "o-c"] and listed["door"] == "Team, 3 subagents", listed
        page.locator('.task-map[data-map-for="o-root"] .task-map-roster [data-back]').click()
        page.wait_for_function("() => (" + MAP + ")('o-root')?.open")
        drawn = _at_rest(page, "o-root")["drawn"]
        assert drawn[0] == "o-root" and sorted(drawn[1:]) == ["o-a", "o-b", "o-c"], drawn


@pytest.mark.parametrize("engine,theme,census_first", [("webkit", "dark", True), ("chromium", "light", False)])
def test_a_count_falling_to_the_helpers_drawn_under_held_details_still_says_a_count(engine, theme, census_first):
    """A 620px card whose fork draws the one helper come of the two the server counts, its line saying that count, the
    census come before the cards or after them. Details held while the census falls to the helper the fork draws: the
    line still says a count, now one, so its words wrap as they did, and Details, the commands and the card stand. Let
    go, the one click opens Details and the line leaves the team to the map. Two counted again and Details held again,
    the census then counting none takes the count off the line at once, under the press; that press, taken over by a
    context menu, presses nothing."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, _followed_root(pw, engine, theme) as room:
        page = room["page"]
        _follow(room)
        assert abs(card_b._size_card(page, "o-root", 620) - 620) <= 1, page.viewport_size
        arrive = (lambda: _census(room, 2), lambda: _cards(room, 0, 1))
        for step in arrive if census_first else arrive[::-1]:
            step()
            _settle(page)
        page.wait_for_function("() => (" + MAP + ")('o-root')?.drawn.length === 2")
        _line_says(page, "2 subagents still working")
        page.locator(ROOT).scroll_into_view_if_needed()
        _at_rest(page, "o-root")
        details = page.locator(f"{ROOT} > .chat-live-summary-button [data-live-disclosure]")
        box, face = details.bounding_box(), page.evaluate(FACE, "o-root")
        at = [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]
        before = page.evaluate(HELD, ["o-root", at])
        page.evaluate("window.presses = []")
        page.mouse.move(*at)
        page.mouse.down()
        _census(room, 1)
        _settle(page)
        now, held = page.evaluate(HELD, ["o-root", at]), page.evaluate(FACE, "o-root")
        assert "1 subagent still working" in held["line"] and held["top"] == face["top"] and details.bounding_box() == box \
            and now["commands"] == before["commands"], (face, held, box, details.bounding_box(), before, now)
        if shot := _evidence(f"task-map/{engine}-620-held-partial-census.png"):
            page.screenshot(path=shot)   # the page as it stands: an element's shot would scroll under the press
        page.mouse.up()
        page.wait_for_function("() => !(" + FACE + ")('o-root').line.includes('still working')")
        _at_rest(page, "o-root")
        details_once = ["Details"]   # the one click, by its button's last word (its count of notes before it)
        assert [c[2].split()[-1] for c in _clicks(page)] == details_once \
            and details.get_attribute("aria-expanded") == "true", page.evaluate("window.presses")
        if shot := _evidence(f"task-map/{engine}-620-released-partial-census.png"):
            page.locator(ROOT).screenshot(path=shot)
        _census(room, 2)
        _line_says(page, "2 subagents still working")
        _at_rest(page, "o-root")
        details.scroll_into_view_if_needed()
        box = details.bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.mouse.down()
        _census(room, 0)
        page.wait_for_function("() => !(" + FACE + ")('o-root').line.includes('still working')", timeout=5_000)
        page.evaluate("() => window.dispatchEvent(new MouseEvent('contextmenu'))")
        page.mouse.move(5, 5)
        page.mouse.up()
        _settle(page)
        assert [c[2].split()[-1] for c in _clicks(page)] == details_once, page.evaluate("window.presses")


@pytest.mark.parametrize("engine,theme", [("webkit", "light"), ("chromium", "dark")])
def test_a_count_gone_under_held_details_keeps_its_row_until_their_one_click(engine, theme):
    """A 620px card at the end of a followed feed, its line counting two helpers on a row of its own under the chip.
    Details held while the census comes to count none: the line and the chip's name count nobody at once, and the row
    those words took stays, so Details and the commands stand where they stood and the feed's end is still followed. Let
    go, the one click opens Details and the row goes."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, _followed_root(pw, engine, theme) as room:
        page = room["page"]
        _follow(room)
        assert abs(card_b._size_card(page, "o-root", 620) - 620) <= 1, page.viewport_size
        _census(room, 2)
        _cards(room, 0, 1)
        page.wait_for_function("() => (" + MAP + ")('o-root')?.drawn.length === 2")
        _line_says(page, "2 subagents still working")
        _at_rest(page, "o-root")
        page.locator("#chat-messages").evaluate("f => { f.scrollTop = f.scrollHeight; }")
        _at_rest(page, "o-root")
        details, chip, line = (page.locator(f"{ROOT} > .chat-live-summary-button [data-live-{part}]")
                               for part in ("disclosure", "phase", "phase-secondary"))
        box, word, row = (part.bounding_box() for part in (details, chip, line))
        assert row["y"] >= word["y"] + word["height"] and page.evaluate(OVERFLOWS) and page.evaluate(AT_END), (word, row)
        before = page.evaluate(HELD, ["o-root", None])["commands"]
        page.evaluate("window.presses = []")
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.mouse.down()
        _census(room, 0)
        page.wait_for_function("() => !(" + FACE + ")('o-root').line.includes('still working')", timeout=5_000)
        _settle(page)
        assert "still working" not in chip.get_attribute("aria-label"), chip.get_attribute("aria-label")
        held = page.evaluate(HELD, ["o-root", None])["commands"]
        assert details.bounding_box() == box and held == before and page.evaluate(AT_END), \
            (box, details.bounding_box(), before, held)
        if shot := _evidence(f"task-map/{engine}-620-held-count-gone.png"):
            page.screenshot(path=shot)   # the page as it stands: an element's shot would scroll under the press
        page.mouse.up()
        _at_rest(page, "o-root")
        assert [c[2].split()[-1] for c in _clicks(page)] == ["Details"] \
            and details.get_attribute("aria-expanded") == "true" and line.is_hidden(), page.evaluate("window.presses")
        if shot := _evidence(f"task-map/{engine}-620-released-count-gone.png"):
            page.locator(ROOT).screenshot(path=shot)


# The root's Stop… (and the one its menu opened from, `window.heldStop`, read even once the card has dropped it), the
# menu, the map and the feed, in numbers and truths: what the hold keeps, and a failure's whole payload.
STOP_FACTS = """([id, stop]) => { const f = document.querySelector('#chat-messages'), now = document.querySelector(stop);
    const held = window.heldStop || null, map = (""" + MAP + """)(id), menu = document.querySelector('.task-control-menu');
    const box = (el) => { if (!el?.isConnected) return null; const x = el.getBoundingClientRect(), n = (v) => Math.round(v * 10) / 10;
        return {l: n(x.left), t: n(x.top), r: n(x.right), b: n(x.bottom)}; };
    const typing = f.querySelector(':scope > .typing-bubble');
    return {state: map?.state ?? null, folded: map?.state === 'fold', open: Boolean(map?.open), drawn: map?.drawn ?? null,
        door: map?.door ?? null, stop: Boolean(now), same: Boolean(now) && now === held,
        expanded: held ? held.getAttribute('aria-expanded') : null, stopBox: box(now), menu: Boolean(menu), closed: !menu,
        menuBox: box(menu), menus: window.menus ?? null, feedTop: f.scrollTop, scrolls: f.scrollHeight - f.clientHeight,
        typing: Boolean(typing) && getComputedStyle(typing).display !== 'none',
        finished: [...f.querySelectorAll('.chat-live-card[data-finished="1"]')].map((c) => c.dataset.taskId)}; }"""
# The same once their `until` holds, or as they stand five seconds on, with the frames and milliseconds that took: it
# looks once a frame and presses nothing.
STOP_FACTS_UNTIL = """([id, stop, until]) => new Promise((done) => { const facts = """ + STOP_FACTS + """;
    const t0 = performance.now(); let frames = 0;
    const look = () => { const f = facts([id, stop]), waited = performance.now() - t0;
        if (f[until] || waited > 5000) done({...f, frames, waited: Math.round(waited)});
        else { frames += 1; requestAnimationFrame(look); } };
    look(); })"""


@pytest.mark.parametrize("engine,theme", [("webkit", "dark"), ("chromium", "light")])
def test_a_finished_roots_stop_withdrawn_under_its_open_menu_lets_its_settled_team_wait_behind_its_door(engine, theme):
    """A root that ended while its one helper still works keeps its work's Stop…, whose open menu holds the fork when that
    helper ends too: its row stays in the census to the last state, so the room still works while no card speaks for it,
    and the transcript's typing bubble comes under the root. In a room as short as a new one's, that bubble moves nothing
    and the menu stays; a feed followed at its end would carry the card up after the bubble, the menu's scroll rule would
    close it first and the map would paint at once, with no hold left to end. The next state then lists no work: Stop…
    goes in that very delivery, its menu after it, and with no press, key or later frame the settled team waits behind
    its door (the paint the hold kept asks again at its control's removal: task_map.js `relevant`)."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, _followed_root(pw, engine, theme) as room:
        page = room["page"]
        stop = f"{ROOT} > .chat-live-foot [data-cancel-run]"
        _fork_of_one(room, notes=0)

        def given():
            return with_work_fields(room["state"], room["raw"], **room["reads"])

        def ends(member, frames):
            """`member` ends live; the map once the room is still, its history read again (700ms after a live end)."""
            room["emit"](frames)
            page.evaluate("giveState", given())
            page.wait_for_function("id => document.querySelector(`.chat-live-card[data-task-id=\"${id}\"]`).dataset.finished === '1'",
                                   arg=member)
            page.wait_for_timeout(1_000)
            return _at_rest(page, "o-root")

        # The root's row and queue facts go and its stored record says it ended; its helper's row stays to the last state.
        room["state"].update(active_chat_activities=_ferry_state("o-a", root="o-root")["active_chat_activities"][1:])
        room["raw"].clear()
        room["reads"]["results"]["o-root"].update(status="completed", chat_id=1)
        facts = ends("o-root", [_done("o-root", _at("22:50"))])
        assert facts["state"] == "fork", facts
        page.evaluate("window.presses = []")
        _command(page, "Stop…").click()
        page.wait_for_selector(".task-control-menu")
        opened = page.evaluate("([id, stop]) => { window.heldStop = document.querySelector(stop); return ("
                               + STOP_FACTS + ")([id, stop]); }", ["o-root", stop])
        assert opened["scrolls"] == 0, f"short room has something to scroll\n{opened}"
        ends("o-a", _kid_done("o-a", "o-root", CREW[0][1], _at("22:51"), root="o-root"))
        if shot := _evidence(f"task-map/{engine}-1100-held-Stop-before-withdrawal.png"):
            page.screenshot(path=shot)   # the page as it stands, before the hold is read: an element's shot could scroll
        held = page.evaluate(STOP_FACTS, ["o-root", stop])
        assert held["state"] == "fork" and held["menu"] and held["same"] and held["expanded"] == "true", \
            f"open Stop… menu did not hold the settled fork\nopened {opened}\nheld {held}"

        # The next state lists no work: the trigger goes in that very delivery; its menu and the kept paint follow by frames.
        room["state"].update(active_chat_activities=[])
        withdrawn = page.evaluate("([state, id, stop]) => { giveState(state); return (" + STOP_FACTS + ")([id, stop]); }",
                                  [given(), "o-root", stop])
        assert not withdrawn["stop"], f"Stop… was not withdrawn in the delivery that ended its work\n{withdrawn}"
        closed = page.evaluate(STOP_FACTS_UNTIL, ["o-root", stop, "closed"])
        assert closed["closed"], f"Stop… menu did not close after Stop withdrawal\nwithdrawn {withdrawn}\nclosed {closed}"
        folded = page.evaluate(STOP_FACTS_UNTIL, ["o-root", stop, "folded"])
        assert folded["folded"], f"settled team did not fold after Stop withdrawal\n{folded}"
        facts = _at_rest(page, "o-root")
        assert facts["door"] == "Team, 1 subagent" and not facts["open"] and page.evaluate("window.menus") == 1 \
            and _clicks(page) == [["click", True, "Stop…"]], (facts, page.evaluate("window.presses"))
        if shot := _evidence(f"task-map/{engine}-1100-withdrawn-Stop-fold.png"):
            page.locator(ROOT).screenshot(path=shot)


# ---- 24. What a row and the door say of the team's outcomes; the list holds its reader through live changes and Back ----
NOTES = (("w-a", "Note reader A"), ("w-b", "Note reader B"), ("w-c", "Note reader C"), ("w-d", "Note reader D"),
         ("w-e", "Note reader E"))
WARNED = [_say("w-root", "Checking five delivery notes.", _at("22:00"), suggested_name="Five delivery notes",
               model="model-bravo-5.5", cancelable=True),
          *(_kid(kid, "w-root", "w-root", role, "running", "Reading one note.", _at(f"22:0{i + 1}"), model="glm-5.3")
            for i, (kid, role) in enumerate(NOTES[:4]))]


def _note_end(i, clock, status="completed", **extra):
    kid, role = NOTES[i]
    return [_kid(kid, "w-root", "w-root", role, "completed" if status == "completed" else "failed", "Note read.", _at(clock),
                 model="glm-5.3", status=status, result="Note read."), _done(kid, _at(clock), status=status, **extra)]


# The Team door's mark beside its count (its hue, '' while it stands unshown), its description and its accessible name.
DOOR_MARK = """id => { const d = document.querySelector(`[data-team="${id}"]`), m = d.querySelector(':scope > .status-mark');
    const n = d.querySelector(':scope > b').getBoundingClientRect(), b = m.getClientRects().length ? m.getBoundingClientRect() : null;
    return {hue: b ? m.dataset.hue : '', title: d.title, label: d.getAttribute('aria-label'),
        beside: !b || (b.left >= n.right - 0.5 && Math.abs(b.top + b.bottom - n.top - n.bottom) <= 6)}; }"""
JUMP_SHOWN = """() => { const j = document.querySelector('.task-map-roster:not([hidden]) [data-last]');
    return Boolean(j && !j.hidden && j.getClientRects().length); }"""


def test_a_rows_outcome_says_its_warnings_and_the_door_marks_who_needs_attention_live_and_folded():
    """A settled member's row says its report, its outcome before it unless it is a plain Done: Done with warnings, whose mark
    is Done's, a failure and a cut-off (Stopped, which the door leaves unmarked) say themselves. The Team door marks beside its count who waits for the owner, else a failure, live and
    folded, its description the team's states. An open list's Last comes and goes as its height follows the window."""
    playwright = _skip_without_smoke()
    state = _live("w-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 900, state=state) as room:
        page = room["page"]
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]')
        room["emit"](WARNED)
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        room["emit"]([*_note_end(0, "22:10"), *_note_end(1, "22:11", delegated_runs_unreconciled=["run-x"]),
                      *_note_end(2, "22:12", axes={"review": {"status": "fail"}})])  # a rejected result: Failed
        page.wait_for_function("() => ['w-a', 'w-b', 'w-c'].every((id) => document.querySelector("
                               "`.chat-live-card[data-task-id=\"${id}\"]`)?.dataset.finished === '1')")
        _settle(page)
        nodes = {kid: node for kid, node in _map(page, "w-root")["nodes"].items() if not node.get("centre")}
        said = {kid: node["said"].split(" · ")[0] for kid, node in nodes.items()}
        assert said == {"w-a": "Note read.", "w-b": "Done with warnings", "w-c": "Failed",
                        "w-d": "Activity unconfirmed"}, nodes   # no census row confirms D's run yet
        assert nodes["w-d"]["said"].endswith(" · Reading one note.") \
            and {node["model"] for node in nodes.values()} == {"glm-5.3"}, nodes
        assert page.evaluate(DOOR_MARK, "w-root") == {"hue": "failed", "title": "1 unconfirmed, 1 failed, 2 done",
                                                      "label": "Team, 4 subagents", "beside": True}
        if shot := _evidence("task-map/chromium-1100-door-failed.png"):
            card.screenshot(path=shot)
        # The owner's move outranks a failure.
        page.evaluate(OWNER, "w-d")
        page.wait_for_function("id => (" + DOOR_MARK + ")(id).hue === 'owner'", arg="w-root")
        assert page.evaluate(DOOR_MARK, "w-root")["title"] == "1 waiting for you, 1 failed, 2 done"

        # A fifth helper gives the list its field; its five rows fit this window's height, not a shorter one's.
        room["emit"]([_kid("w-e", "w-root", "w-root", "Note reader E", "running", "Reading one note.", _at("22:13"),
                           model="glm-5.3")])
        page.wait_for_function("() => (" + MAP + ")('w-root').door === 'Team, 5 subagents'")
        _door(page, "w-root").click()
        page.wait_for_function("() => (" + MAP + ")('w-root').list")
        _at_rest(page, "w-root")
        assert not page.evaluate(JUMP_SHOWN)
        page.set_viewport_size({"width": 1100, "height": 560})
        page.wait_for_function(JUMP_SHOWN)
        assert page.evaluate(JUMP_SAYS, "Last")
        page.set_viewport_size({"width": 1100, "height": 900})
        page.wait_for_function("() => !(" + JUMP_SHOWN + ")()")

        # Settled behind its door, the team's failure still stands beside its count.
        _door(page, "w-root").click()
        page.wait_for_function("() => !(" + MAP + ")('w-root').list")
        room["emit"]([*_note_end(3, "22:14"), *_note_end(4, "22:15", status="failed"), _done("w-root", _at("22:16"))])
        state["active_chat_activities"] = []
        page.evaluate("giveState", with_work_fields(state))
        page.wait_for_function("() => (" + MAP + ")('w-root')?.state === 'fold'")
        _settle(page)
        assert page.evaluate(DOOR_MARK, "w-root") == {"hue": "failed", "title": "1 failed, 3 done, 1 stopped",
                                                      "label": "Team, 5 subagents", "beside": True}
        if shot := _evidence("task-map/chromium-1100-door-folded.png"):
            card.screenshot(path=shot)


# Scrolls the open list so `id`'s row stands `dy` below its top edge; where that row stands from that edge.
TO_EDGE = """([id, dy]) => { const b = """ + LIST + """, r = b.querySelector(`.task-map-member[data-member="${id}"]`);
    b.scrollTop += r.getBoundingClientRect().top - b.getBoundingClientRect().top - dy; }"""
ROW_AT = """id => { const b = """ + LIST + """;
    return b.querySelector(`.task-map-member[data-member="${id}"]`).getBoundingClientRect().top - b.getBoundingClientRect().top; }"""
# A key an input method's composition sends to the field it writes in (confirming or dismissing a candidate).
COMPOSING = """key => document.activeElement.dispatchEvent(new KeyboardEvent('keydown', {key, isComposing: true, bubbles: true,
    cancelable: true}))"""
# How far the open list's scroll stands from its end, and the height `ids`' rows take in it.
LEFT_BELOW = """ids => { const b = """ + LIST + """, gone = ids.map((id) => b.querySelector(`.task-map-member[data-member="${id}"]`));
    return {left: b.scrollHeight - b.clientHeight - b.scrollTop, gone: gone.reduce((h, r) => h + r.getBoundingClientRect().height, 0)}; }"""
# Frames that arrive in one task, which the map paints in one live frame.
AT_ONCE = "rows => rows.forEach(([type, row]) => window.emit(type, row))"


def _grand(first, last):
    """More of the lead's team, working: in the whole list they stand above every later helper of the root."""
    return [_kid(f"g{j:02d}", "h02", "m-root", f"packet {j:02d}", "running", "Checking one packet.", _at(f"22:52:{j:02d}"),
                 model="claude-opus-5-5", executor_route="claude=claude-opus-5-5") for j in range(first, last)]


def test_the_team_list_keeps_its_readers_member_and_keyboard_through_arrivals_endings_and_back():
    """The member at the list's top edge stays where it stands while helpers join a lead above it. An animated Back
    returns the keyboard to its visible row through further batches, until the reader scrolls elsewhere. Keys that
    confirm or dismiss an input method's composition stay the field's. A focused row stays focused while a match
    before it ends and leaves the found rows. Near the
    list's end, matches above the member read that end in one live frame leave it where it stood, though the browser cut
    the scroll to the shorter list's end. A row whose own member ends leaves with it, the keyboard on the next match."""
    playwright = _skip_without_smoke()
    state = _live("m-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "dark", 1100, 900, state=state) as room:
        page = room["page"]
        page.emulate_media(reduced_motion="reduce")
        room["emit"](_team())
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        roster = page.locator('.task-map[data-map-for="m-root"] .task-map-roster')
        _door(page, "m-root").click()
        roster.wait_for()
        page.evaluate(TO_EDGE, ["h20", 12])
        _settle(page)
        at = page.evaluate(ROW_AT, "h20")
        room["emit"](_grand(25, 30))
        page.wait_for_function("() => (" + MAP + ")('m-root').listed.length === 68")
        _settle(page)
        listed = _map(page, "m-root")["listed"]
        assert listed.index("g29") < listed.index("h20") and abs(page.evaluate(ROW_AT, "h20") - at) <= 1, (at, listed)
        roster.locator('.task-map-member[data-member="h20"]').click()
        _plate_is(page, "m-root", "h20")
        room["emit"](_grand(30, 32))
        page.wait_for_function("() => (" + MAP + ")('m-root').door === 'Team, 70 subagents'")
        page.locator(WAY_BACK).click()
        page.wait_for_function("() => (" + MAP + ")('m-root').list")
        _at_rest(page, "m-root")
        assert abs(page.evaluate(ROW_AT, "h20") - at) <= 1 and page.evaluate(KEYS_AT) == "row h20"

        # At Back the visible keyboard row is the bookmark. Later arrivals must keep it even after the browser
        # reports the restoration's own scroll. Hold the actual transition so the first batch lands during it.
        roster.get_by_role("searchbox").press("ArrowDown")
        member = roster.locator('.task-map-member[data-member="h03"]')
        team_list = roster.locator(".task-map-list")
        member.focus()
        member.evaluate("""row => {
            const list = row.parentElement;
            list.scrollTop += row.getBoundingClientRect().bottom - list.getBoundingClientRect().bottom + 2.5;
        }""")
        _settle(page)
        before = page.evaluate(ROW_AT, "h03")
        scroll_before = team_list.evaluate("list => list.scrollTop")
        assert member.evaluate("b => b.matches(':focus-visible')") and before > 0
        assert page.evaluate(JUMP_SAYS, "Last") and not page.evaluate(LIST_TOP)
        page.keyboard.press("Enter")
        _plate_is(page, "m-root", "h03")
        room["emit"](_grand(32, 33))
        page.wait_for_function("() => (" + MAP + ")('m-root').door === 'Team, 71 subagents'")

        page.emulate_media(reduced_motion="no-preference")
        team_list.evaluate("""(list, before) => {
            window.teamBackScrolled = false;
            const returned = event => {
                if (!event.isTrusted || list.scrollTop <= before + 1) return;
                list.removeEventListener('scroll', returned);
                window.teamBackScrolled = true;
            };
            list.addEventListener('scroll', returned);
        }""", scroll_before)
        page.evaluate(HOLD_NEXT, ["m-root", "click"])
        page.locator(WAY_BACK).press("Enter")
        page.wait_for_function("() => window.teamBackScrolled")
        assert abs(page.evaluate(ROW_AT, "h03") - before) <= 1
        counted = "n => (" + MAP + ")('m-root').listed.length === n"
        page.evaluate(AT_ONCE, _grand(33, 36))
        page.wait_for_function(counted, arg=74)
        assert page.evaluate(RESUME) > 0
        _at_rest(page, "m-root")

        page.evaluate(AT_ONCE, _grand(36, 38))
        page.wait_for_function(counted, arg=76)
        _settle(page)
        assert page.evaluate(KEYS_AT) == "row h03" and page.evaluate(TAB_STOPS) == ["h03"]
        after = page.evaluate(ROW_AT, "h03")
        assert 0 < after < team_list.evaluate("list => list.clientHeight") and abs(after - before) <= 1, (before, after)
        assert page.evaluate(JUMP_SAYS, "Last")
        if shot := _evidence("task-map/return-mid.png"):
            page.screenshot(path=shot)

        # Moving the list without moving focus gives it a new reading anchor.
        page.evaluate(TO_EDGE, ["h20", 12])
        _settle(page)
        manual = page.evaluate(ROW_AT, "h20")
        assert abs(manual - 12) <= 1
        page.evaluate(AT_ONCE, _grand(38, 39))
        page.wait_for_function(counted, arg=77)
        _settle(page)
        assert abs(page.evaluate(ROW_AT, "h20") - manual) <= 1 and page.evaluate(KEYS_AT) == "row h03"
        page.emulate_media(reduced_motion="reduce")

        field = roster.locator(".task-map-find input")
        field.click()
        page.keyboard.type("unconfirmed")   # the working helpers, whose runs no census row confirms here
        page.wait_for_function("() => (" + MAP + ")('m-root').listed.length < 77")
        assert _map(page, "m-root")["listed"][:2] == ["h00", "h01"]
        for key in ("Enter", "Escape", "ArrowDown"):
            page.evaluate(COMPOSING, key)
            _settle(page)
            facts = _map(page, "m-root")
            assert facts["list"] and facts["plate"] == "" and field.input_value() == "unconfirmed", (key, facts)
            assert page.evaluate(KEYS_AT) == "field", key

        roster.locator('.task-map-member[data-member="h01"]').focus()
        room["emit"]([_kid("h00", "m-root", "m-root", "pack00 A", "completed", "Packet sorted; notes saved.", _at("22:59"),
                           model=MODELS[0], status="completed", result="Packet sorted."), _done("h00", _at("22:59"))])
        page.wait_for_function("() => !(" + MAP + ")('m-root').listed.includes('h00')")
        _settle(page)
        assert page.evaluate(KEYS_AT) == "row h01"

        # The member at the list's top edge (its row across that edge, the three matches above it all past it) read near
        # the list's end, not at it, with less left below than those three take.
        page.evaluate(TO_EDGE, ["h06", -12])
        _settle(page)
        at, lie = page.evaluate(ROW_AT, "h06"), page.evaluate(LEFT_BELOW, ["h03", "h04", "h05"])
        assert 1 < lie["left"] < lie["gone"] - 1, lie
        page.evaluate(AT_ONCE, [frame for i in (3, 4, 5) for frame in (
            _kid(f"h{i:02d}", "m-root", "m-root", f"pack{i:02d} {'AB'[i % 2]}", "completed", "Packet sorted; notes saved.",
                 _at("23:00"), model=MODELS[i], status="completed", result="Packet sorted."), _done(f"h{i:02d}", _at("23:00")))])
        page.wait_for_function("() => !(" + MAP + ")('m-root').listed.some((id) => ['h03', 'h04', 'h05'].includes(id))")
        _settle(page)
        assert abs(page.evaluate(ROW_AT, "h06") - at) <= 1, (at, page.evaluate(ROW_AT, "h06"), lie)

        # The member under the keyboard itself ends and leaves the found rows: its row goes with it, the keyboard on the
        # nearest match after it.
        listed = _map(page, "m-root")["listed"]
        after = listed[listed.index("h06") + 1]
        roster.locator('.task-map-member[data-member="h06"]').focus()
        room["emit"]([_kid("h06", "m-root", "m-root", "pack06 A", "completed", "Packet sorted; notes saved.", _at("23:01"),
                           model=MODELS[0], status="completed", result="Packet sorted."), _done("h06", _at("23:01"))])
        page.wait_for_function("() => !(" + MAP + ")('m-root').listed.includes('h06')")
        _settle(page)
        assert page.evaluate(KEYS_AT) == f"row {after}", (after, _map(page, "m-root")["listed"])


def test_a_filtered_team_hands_off_keyboard_focus_without_scrolling_away_from_its_reader():
    playwright = _skip_without_smoke()
    state = _live("m-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "dark", 1100, 900, state=state) as room:
        page = room["page"]
        page.emulate_media(reduced_motion="reduce")
        room["emit"](_team())
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        _door(page, "m-root").click()
        roster = page.locator('.task-map[data-map-for="m-root"] .task-map-roster')
        field = roster.get_by_role("searchbox")
        field.fill("unconfirmed")
        _at_rest(page, "m-root")
        assert _map(page, "m-root")["listed"][:2] == ["h00", "h01"]
        page.keyboard.press("ArrowDown")
        assert page.evaluate(KEYS_AT) == "row h00"
        assert roster.locator('[data-member="h00"]').evaluate("b => b.matches(':focus-visible')")
        page.evaluate(TO_EDGE, ["h06", -12])
        _settle(page)
        at = page.evaluate(ROW_AT, "h06")
        assert abs(at + 12) <= 1 and page.evaluate(KEYS_AT) == "row h00", at

        room["emit"]([_kid("h00", "m-root", "m-root", "pack00 A", "completed", "Packet sorted; notes saved.", _at("22:59"),
                           model=MODELS[0], status="completed", result="Packet sorted."), _done("h00", _at("22:59"))])
        page.wait_for_function("() => { const f = (" + MAP + ")('m-root'); return f.list && !f.listed.includes('h00'); }")
        _settle(page)
        moved = page.evaluate(ROW_AT, "h06")
        assert abs(moved - at) <= 1 and page.evaluate(KEYS_AT) == "row h01", (at, moved, page.evaluate(KEYS_AT))
        page.keyboard.press("ArrowDown")
        assert page.evaluate(KEYS_AT) == "row h02"


@pytest.mark.parametrize("start", ["member", "all", "anchor"])
def test_a_leads_team_keeps_a_live_anchor_or_hands_off_to_the_whole_list(start):
    """The open Team follows retained rows, or starts at the top when the entire team leaves the history window."""
    playwright = _skip_without_smoke()
    state = _team_at_work()
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "dark", 1100, 900, state=state) as room:
        page = room["page"]
        page.emulate_media(reduced_motion="reduce")
        room["emit"](_team())
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        _row(page, "m-root", "h02").click()
        _plate_is(page, "m-root", "h02")
        _door(page, "m-root").click()
        roster = page.locator('.task-map[data-map-for="m-root"] .task-map-roster')
        all_button = roster.locator("[data-all]")
        all_button.wait_for()
        assert _at_rest(page, "m-root")["listed"] == [f"g{i:02d}" for i in range(25)]
        focused = all_button if start == "all" else roster.locator('[data-member="g00"]')
        focused.focus()
        assert focused.evaluate("b => b === document.activeElement")
        page.evaluate(TO_EDGE, ["g06", -12])
        _settle(page)
        at = page.evaluate(ROW_AT, "g06")
        assert abs(at + 12) <= 1 and not page.evaluate(LIST_TOP), at
        cards = page.locator('.chat-subagents[data-subagents-for="h02"] > .chat-live-card.subagent')

        if start == "anchor":
            cards.locator('xpath=self::*[@data-task-id="g06"]').evaluate("card => card.remove()")
            page.wait_for_function("() => !(" + MAP + ")('m-root').listed.includes('g06')")
            _settle(page)
            assert abs(page.evaluate(ROW_AT, "g07") - at) <= 1
            cards.locator('xpath=self::*[@data-task-id="g05"]').evaluate("card => card.remove()")
            page.wait_for_function("() => !(" + MAP + ")('m-root').listed.includes('g05')")
            _settle(page)
            assert abs(page.evaluate(ROW_AT, "g07") - at) <= 1
            return

        cards.evaluate_all("nodes => nodes.forEach(card => card.remove())")
        all_button.wait_for(state="hidden")
        facts = _at_rest(page, "m-root")
        assert facts["list"] and facts["listed"] == [f"h{i:02d}" for i in range(38)], facts
        assert page.evaluate(LIST_TOP)
        assert page.evaluate(KEYS_AT) == "row h00"
        page.keyboard.press("ArrowDown")
        assert page.evaluate(KEYS_AT) == "row h01"


def test_back_to_a_shortened_team_puts_the_keyboard_on_its_visible_back_control():
    """Enter in an empty Find opens the first report. Returning after a fifth helper left must not focus hidden Find."""
    playwright = _skip_without_smoke()
    state = _live("d-root")
    extra = _kid("d-c", "d-lead", "d-root", "Pile reader C", "running", "Reading pile C.", _at("22:32:20"), model="glm-5.3")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        page.emulate_media(reduced_motion="reduce")
        room["emit"](TEAMS + [extra])
        page.evaluate("giveState", with_work_fields(state))
        _settle(page)
        task_map = page.locator('.task-map[data-map-for="d-root"]')
        roster = task_map.locator('.task-map-roster')
        field = roster.locator('input[type="search"]')
        _door(page, "d-root").click()
        field.wait_for()
        before = _map(page, "d-root")["listed"]
        assert len(before) == 5 and before[0] != "d-other" and field.input_value() == "", before
        field.press("Enter")
        _plate_is(page, "d-root", before[0])
        # Model one history card leaving at the map's DOM boundary, as in the remount test below.
        page.locator('.chat-live-card[data-task-id="d-other"]').evaluate("card => card.remove()")
        _settle(page)
        task_map.locator('.task-map-head > [data-back]').press("Enter")
        roster.wait_for()
        _at_rest(page, "d-root")
        assert _map(page, "d-root")["listed"] == [member for member in before if member != "d-other"]
        assert not field.is_visible()
        back = roster.locator('[data-back]')
        assert back.is_visible() and back.evaluate("button => button === document.activeElement"), page.evaluate(KEYS_AT)


# The nodes of a root's helpers leave its box and come back while the root's card stays.
WIRES = "id => document.querySelectorAll(`.task-map[data-map-for=\"${id}\"] .task-map-wires > path`).length"
LEAVE = """id => { const box = document.querySelector(`.chat-subagents[data-subagents-for="${id}"]`);
    const gone = [...box.querySelectorAll(':scope > .chat-live-card.subagent')]; gone.forEach((c) => c.remove());
    return gone.length; }"""


def test_a_map_mounted_again_draws_its_curves_and_its_list_anew():
    """A root whose helpers' cards all leave while it stays (a history window letting their rows go, chat.js
    releaseHistoryIds) takes its map down; their next frames bring them back and the map stands again with its fork's
    curves and its open Team list drawn anew, never skipped as already drawn by the nodes that left (task_map.js
    unmount). The test lets the cards go itself; their return is the room's own."""
    playwright = _skip_without_smoke()
    state = _live("m-root")
    team = (("m-a", "Reader A"), ("m-b", "Reader B"))

    def back(clock):
        return [_kid(kid, "m-root", "m-root", role, "running", "Back at its part.", _at(clock), model="glm-5.3")
                for kid, role in team]

    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 900, state=state) as room:
        page = room["page"]
        room["emit"]([_say("m-root", "Comparing two readings.", _at("22:40"), suggested_name="Two readings",
                           model=card_b.MODEL, cancelable=True), *back("22:41")])
        page.wait_for_function("() => (" + MAP + ")('m-root')?.open")
        _settle(page)
        drawn = page.evaluate(WIRES, "m-root")
        assert drawn == 2, drawn
        for view, clock in (("fork", "22:42"), ("team", "22:43")):
            if view == "team":
                _door(page, "m-root").click()
                page.wait_for_function("() => (" + MAP + ")('m-root')?.list")
            assert page.evaluate(LEAVE, "m-root") == 2
            page.wait_for_function("() => !(" + MAP + ")('m-root')")
            room["emit"](back(clock))
            page.wait_for_function("view => (" + MAP + ")('m-root')?.state === view", arg=view)
            _settle(page)
            facts = _map(page, "m-root")
            if view == "fork":
                assert facts["open"] and page.evaluate(WIRES, "m-root") == drawn, facts
            else:
                assert facts["list"] and sorted(facts["listed"]) == ["m-a", "m-b"], facts


# ---- 25. A row says its member's last words in the row it has; a larger team's last row stands for the rest -------------
READERS = (("p-a", "Ledger reader"), ("p-b", "Harbour clerk"), ("p-c", "Timetable checker"), ("p-d", "Fare reader"),
           ("p-e", "Café reader"), ("p-f", "Season reader"), ("p-g", "Shore reader"),
           *((f"p-{i}", f"Reader {i}") for i in range(8, 54)))


def _reader(i, text, clock, event="running", **extra):
    kid, role = READERS[i]
    return _kid(kid, "p-root", "p-root", role, event, text, _at(clock), model="glm-5.3", **extra)


def _readers(n, phases=None, root=True):
    """The root and its first `n` readers at work, and the census that says so (each working, or its phase in `phases`)."""
    frames = [_say("p-root", "Asked every reader for one shore.", _at("22:40"), suggested_name="Shores of Lake Orla",
                   model=card_b.MODEL, cancelable=True)] if root else []
    return frames + [_reader(i, f"Reading page 1 of shore {i + 1}.", f"22:41:{i:02d}") for i in range(n)], \
        _ferry_state(*(kid for kid, _ in READERS[:n]), phases=phases, root="p-root")


# From now on: every place a row and what it says stands at, frame by frame, and every element put into the rows.
WATCH_ROWS = """root => { const rows = document.querySelector(`.task-map[data-map-for="${root}"] .task-map-rows`);
    const n = (v) => Math.round(v * 100) / 100, at = (el) => { const b = el.getClientRects().length && el.getBoundingClientRect();
        return b ? [n(b.left), n(b.top), n(b.width), n(b.height)] : null; };   // null: not drawn (a narrow card's model)
    const card = document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${root}"]`);
    const places = () => JSON.stringify([at(card), ...[...rows.children].map((b) => [b.dataset.member || b.dataset.kind, ...[b,
        ...['token', 'name', 'line', 'model'].map((part) => b.querySelector(`.task-map-${part}`))].map(at)])]);
    const w = window.rowsWatch = {places: new Set([places()]), made: [], first: [...rows.children], look: () => w.places.add(places())};
    new MutationObserver((list) => list.forEach((m) => m.addedNodes.forEach((el) => {
        if (el.nodeType === 1) w.made.push(el.className); }))).observe(rows, {childList: true, subtree: true}); }"""
# Those facts, and whether the rows are the very ones that stood when the watch began.
ROWS_WATCHED = """root => { const rows = document.querySelector(`.task-map[data-map-for="${root}"] .task-map-rows`), w = window.rowsWatch;
    w.look();
    return {places: [...w.places], made: w.made, same: w.first.length === rows.children.length && w.first.every((b, i) => b === rows.children[i])}; }"""
# Emits `rows` one after another, two frames apart. After each: what the row of its member says at once, before any frame,
# and whether the map measured any part of itself for it.
SAY_EACH = """async ([root, rows]) => { const out = [], map = document.querySelector(`.task-map[data-map-for="${root}"]`);
    const frame = () => new Promise((done) => requestAnimationFrame(done)), measure = Element.prototype.getBoundingClientRect;
    let measured = 0;
    Element.prototype.getBoundingClientRect = function () { if (map.contains(this)) measured += 1; return measure.call(this); };
    for (const row of rows) {
        measured = 0;
        window.emit('chat', row);
        await null;
        const said = map.querySelector(`.task-map-row[data-member="${row.task_id}"] .task-map-said`).textContent;
        await frame(); await frame();
        const read = measured;
        window.rowsWatch.look();
        out.push([said === row.text, read]);
    }
    Element.prototype.getBoundingClientRect = measure;
    return out; }"""


@pytest.mark.parametrize("engine,width,height,coarse", [("chromium", 1100, 750, False), ("webkit", 390, 844, True)])
def test_fifty_phrases_a_wait_and_an_ending_move_no_row_and_make_none_anew(engine, width, height, coarse):
    """Fifty phrases of two readers, short, long and in another script: each stands in its row at once, before a frame is
    drawn, and in all that time no row, token, name, line or model moves by a hundredth of a pixel, no element is put into
    the rows and the card keeps its box. Where nothing but the words changed (the minute their card's clock says is the same)
    the map measures nothing of itself. A Pause and an ending then say themselves in the same row: its box, its name and
    its line stand, and only the token that marks the state is drawn again. The accessible name says the words too."""
    playwright = _skip_without_smoke()
    frames, state = _readers(4)
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height, coarse=coarse, state=state) as room:
        page = room["page"]
        room["emit"](frames)
        page.evaluate("giveState", with_work_fields(state))
        page.wait_for_function("() => (" + MAP + ")('p-root')?.drawn.length === 5")
        _at_rest(page, "p-root")
        words = ("Page {i} read.", "Page {i}: the corrections of the northern shore agree with the ledger in every line but two, "
                 "and those two are the clerk's own.", "Страница {i}: сверяю поправки южного берега с книгой тарифов", "{i}")
        # Ten phrases a minute from the readers in turn: most change the words alone, five the clock of their cards too.
        phrases = [_reader(i % 2, words[i % 4].format(i=i), f"22:{42 + i // 10}:{(i % 10) * 6:02d}", "progress")[1] for i in range(50)]
        page.evaluate(WATCH_ROWS, "p-root")
        told = page.evaluate(SAY_EACH, ["p-root", phrases])
        seen = page.evaluate(ROWS_WATCHED, "p-root")
        assert all(said for said, _ in told), told
        assert len(seen["places"]) == 1 and seen["made"] == [] and seen["same"], seen
        same_minute = [i for i in range(50) if i % 10 > 1]   # each reader has already spoken in it
        assert not [i for i in same_minute if told[i][1]], told
        node = _map(page, "p-root")["nodes"]["p-b"]
        assert node["said"] == phrases[49]["text"] and f" · {node['said']} · " in node["label"], node

        # B is paused, its state and why it stands said before its words, then goes on; A ends. No row leaves its place.
        for phases in ({"p-b": "budget_paused"}, {}):
            room["state"].update(_readers(4, phases)[1])
            page.evaluate("giveState", with_work_fields(room["state"]))
            page.wait_for_function(CHIP_SAYS, arg=["p-b", "Paused" if phases else "Working"])
            _settle(page)
            why = page.locator('.chat-live-card[data-task-id="p-b"] > .chat-live-summary-button [data-live-phase-secondary]').text_content()
            assert _map(page, "p-root")["nodes"]["p-b"]["said"] == (f"Paused · {why} · {node['said']}" if phases else node["said"]) \
                and bool(why) is bool(phases), (why, _map(page, "p-root")["nodes"]["p-b"])
            page.evaluate("() => window.rowsWatch.look()")
        room["emit"]([_reader(0, "All pages read.", "22:50", "completed", status="completed", result="All pages read."),
                      _done("p-a", _at("22:50"))])
        page.wait_for_function("() => (" + MAP + ")('p-root').nodes['p-a'].said === 'All pages read.'")
        _at_rest(page, "p-root")
        seen = page.evaluate(ROWS_WATCHED, "p-root")
        # The card itself may change its height with its own line; the rows keep their places in it.
        inside = {json.dumps([[row[0], *(box and [box[0] - card[0], box[1] - card[1], *box[2:]] for box in row[1:])] for row in rows])
                  for card, *rows in map(json.loads, seen["places"])}
        assert len(inside) == 1 and seen["same"], seen
        assert {part.split()[0] for part in seen["made"]} <= {"task-map-token"}, seen["made"]
        if shot := _evidence(f"task-map/{engine}-{width}-rows-speak.png"):
            page.locator('#chat-messages > .chat-live-card[data-task-id="p-root"]').screenshot(path=shot)


@pytest.mark.parametrize("n", [1, 2, 4, 5, 7, 53])
def test_the_names_and_the_last_rows_number_make_the_doors_and_it_opens_the_same_list(n):
    """One to four readers stand by name. From five on three do, and the last row, `More subagents`, says how many more
    and in what states, marked where one of them failed or waits for the owner as the door is; the names and its number
    make the door's. Its curve is drawn and lit as any row's. Pressed, by the pointer or by a key, it opens the list the
    door opens, everyone in it, and Back puts the keyboard on it again. It is no row of its root's card: a right click on
    it opens no menu of the root."""
    playwright = _skip_without_smoke()
    frames, state = _readers(n)
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        page.evaluate(AT_ONCE, frames)
        page.evaluate("giveState", with_work_fields(state))
        kids = [kid for kid, _ in READERS[:n]]
        page.wait_for_function("n => (" + MAP + ")('p-root')?.door === `Team, ${n} subagent${n > 1 ? 's' : ''}`", arg=n)
        facts = _at_rest(page, "p-root")
        _whole(facts)
        if n <= 4:
            assert facts["drawn"] == ["p-root", *kids], facts
            return
        rest = n - 3
        assert facts["drawn"] == ["p-root", *kids[:3], "more"], facts
        more = page.locator('.task-map[data-map-for="p-root"] .task-map-row[data-kind="more"]')
        node = facts["nodes"]["more"]
        assert (node["name"], node["said"], node["model"], node["label"]) == (
            "More subagents", f"{rest} working", "", f"More subagents, {rest} — {rest} working"), node
        assert more.locator(".task-map-token").text_content() == f"+{rest}" and page.evaluate(CURVE, ["p-root", "more"])
        # A number of three digits, in a team of over a hundred, widens its ground and leaves the name beside it its column.
        spare, moved = more.evaluate("""row => { const n = row.querySelector('.task-map-rest > :first-child'), said = n.textContent, words = document.createRange();
            const left = () => row.querySelector('.task-map-name').getBoundingClientRect().left, was = left();
            n.textContent = '+108'; words.selectNodeContents(n);
            const out = [n.getBoundingClientRect().width - words.getBoundingClientRect().width, left() - was];
            n.textContent = said;
            return out; }""")
        assert spare > 1 and moved == 0, (spare, moved)
        # The last of the hidden ones fails: the row and the door say so with the same mark, and nothing else moves.
        page.evaluate(WATCH_ROWS, "p-root")
        failed = [_reader(n - 1, "The pages are torn.", "22:50", "failed", status="failed", error="The pages are torn."),
                  _done(kids[-1], _at("22:50"), status="failed", axes={"review": {"status": "fail"}})]
        room["emit"](failed)
        more.locator('.task-map-badge [data-hue="failed"]').wait_for(state="attached")
        _settle(page)
        assert _map(page, "p-root")["nodes"]["more"]["said"] == (f"{rest - 1} working · 1 failed" if rest > 1 else "1 failed")
        assert page.evaluate(DOOR_MARK, "p-root")["hue"] == "failed" and page.evaluate(ROWS_WATCHED, "p-root")["same"]

        more.click(button="right")
        page.wait_for_timeout(400)
        assert not page.evaluate(ROW_MENU)
        for press in (more.click, lambda: more.press("Enter")):
            press()
            page.wait_for_function("() => (" + MAP + ")('p-root').list")
            assert _at_rest(page, "p-root")["listed"] == kids and _door(page, "p-root").get_attribute("aria-expanded") == "true"
            page.keyboard.press("Escape")
            page.wait_for_function("() => (" + MAP + ")('p-root').open")
            _at_rest(page, "p-root")
            assert page.evaluate(KEYS_AT) == "row more", page.evaluate(KEYS_AT)
        lit = page.evaluate("() => [...document.querySelectorAll('.task-map-wires > path[data-lit]')].map((p) => p.dataset.for)")
        assert lit == ["more"], lit
        # The arrows walk to it and past nothing.
        page.keyboard.press("ArrowUp")
        assert page.evaluate(KEYS_AT) == f"row {kids[2]}"
        page.keyboard.press("End")
        page.keyboard.press("ArrowDown")
        assert page.evaluate(KEYS_AT) == "row more"


# What stands under a finger once `frames` and a state came while it rests there: the row at the point, the watched rows and
# what each row says. One call, well within a tap's time.
UNDER_FINGER = """async ([root, frames, state, at]) => { frames.forEach(([type, row]) => window.emit(type, row)); window.giveState(state);
    for (let i = 0; i < 3; i += 1) await new Promise((done) => requestAnimationFrame(done));
    return [document.elementFromPoint(at[0], at[1])?.closest('.task-map-row')?.dataset.member || '', (""" + ROWS_WATCHED + """)(root),
        (""" + MAP + """)(root).nodes]; }"""


@pytest.mark.parametrize("held", ["finger", "read", "keyboard", "nothing"])
def test_a_fifth_helper_gives_the_last_row_to_the_rest_and_keeps_what_its_reader_holds(held):
    """Four readers stand by name and a fifth arrives, so the fourth row becomes the rest's. A finger down on that row: no
    row moves under it, its tap reads that reader, who then stands among the three. That reader already read: it keeps a
    row, another gives way. The keyboard on that row, nobody read: it goes on on the last row, never to the page. Nothing
    held and the first reader done: the three names are chosen anew, so its row goes to one at work."""
    playwright = _skip_without_smoke()
    frames, state = _readers(4)
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 390, 844, coarse=True, state=state) as room:
        page = room["page"]
        room["emit"](frames)
        page.evaluate("giveState", with_work_fields(state))
        page.wait_for_function("() => (" + MAP + ")('p-root')?.drawn.length === 5")
        _at_rest(page, "p-root")
        fourth = _row(page, "p-root", "p-d")
        fourth.scroll_into_view_if_needed()
        _settle(page)

        arrival = _reader(4, "Reading page 1 of shore 5.", "22:42")

        def fifth(first=0):
            room["state"].update(_ferry_state(*(kid for kid, _ in READERS[first:5]), root="p-root"))
            room["emit"]([arrival])
            page.evaluate("giveState", with_work_fields(room["state"]))

        five = "() => (" + MAP + ")('p-root').door === 'Team, 5 subagents'"
        if held == "finger":
            box, cdp = fourth.bounding_box(), page.context.new_cdp_session(page)
            at = [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]
            # Its own words go on meanwhile and move nothing; another reader's ending waits, so its report never stands
            # beside a token that says it works.
            frames = [arrival, _reader(3, "Page 2 read.", "22:42:10", "progress"),
                      _reader(1, "Torn pages.", "22:42:20", "failed", status="failed", error="Torn pages.")]
            room["state"].update(_readers(5)[1])
            state = with_work_fields(room["state"])
            page.evaluate(WATCH_ROWS, "p-root")
            try:
                cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": at[0], "y": at[1], "id": 1}]})
                under, watched, nodes = page.evaluate(UNDER_FINGER, ["p-root", frames, state, at])
                cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
            finally:
                cdp.detach()
            assert under == "p-d" and len(watched["places"]) == 1 and watched["same"], watched
            assert (nodes["p-d"]["said"], nodes["p-b"]["said"]) == ("Page 2 read.", "Reading page 1 of shore 2."), nodes
            page.wait_for_function(five)
            facts = _plate_is(page, "p-root", "p-d")
            # B's ending leaves no work to name, so its place is C's and the rest are the fifth, at work, and B.
            assert facts["drawn"] == ["p-root", "p-a", "p-c", "p-d", "more"], facts
            assert facts["sel"] == "p-d" and facts["nodes"]["more"]["said"] == "1 working · 1 stopped", facts
            return
        elif held == "read":
            fourth.tap()
            _plate_is(page, "p-root", "p-d")
            fifth()
            page.wait_for_function(five)
            facts = _at_rest(page, "p-root")
        elif held == "nothing":
            room["emit"](_kid_done("p-a", "p-root", "Ledger reader", _at("22:41:50"), "p-root"))
            page.wait_for_function("() => (" + MAP + ")('p-root').nodes['p-a'].said === 'Done.'")
            assert _at_rest(page, "p-root")["drawn"] == ["p-root", "p-a", "p-b", "p-c", "p-d"]
            fifth(first=1)
            page.wait_for_function(five)
            facts = _at_rest(page, "p-root")
            assert facts["drawn"] == ["p-root", "p-b", "p-c", "p-d", "more"], facts
            assert facts["nodes"]["more"]["said"] == "1 working · 1 done", facts
            return
        else:
            fourth.focus()
            fifth()
            page.wait_for_function(five)
            facts = _at_rest(page, "p-root")
            assert facts["drawn"] == ["p-root", "p-a", "p-b", "p-c", "more"], facts
            assert page.evaluate(KEYS_AT) == "row more" and facts["sel"] == "p-root", page.evaluate(KEYS_AT)
            return
        assert facts["drawn"] == ["p-root", "p-a", "p-b", "p-d", "more"], facts
        assert facts["sel"] == facts["plate"] == "p-d" and facts["nodes"]["more"]["said"] == "2 working", facts
        # Words, waits and endings of the others reorder nothing while the fork is in view.
        room["emit"]([_reader(2, "Page 3 read.", "22:43", "progress"), *_kid_done("p-a", "p-root", "Ledger reader", _at("22:44"), "p-root")])
        page.wait_for_function("() => (" + MAP + ")('p-root').nodes['p-a'].said === 'Done.'")
        assert _at_rest(page, "p-root")["drawn"] == facts["drawn"]


TWIN = "Проверяющий списки заявок северных и южных складов вместе с исправлениями прошлых лет"


@pytest.mark.parametrize("engine,width,height,coarse", [("chromium", 1100, 750, False), ("webkit", 320, 700, True)])
def test_long_namesakes_keep_the_end_that_tells_them_apart(engine, width, height, coarse):
    """Two helpers of one long Russian name: the name is cut in its two lines, and the short id that tells the two apart
    stands whole after it inside the row, on a wide card and on the narrowest phone; the row says the whole name to a
    screen reader. A short name keeps its id right after it."""
    playwright = _skip_without_smoke()
    crew = (("11112222", TWIN), ("33334444", TWIN), ("55556666", "Сводка"), ("77778888", "Сводка"))
    state = _ferry_state(*(kid for kid, _ in crew), root="p-root")
    with playwright.sync_playwright() as pw, card_room(pw, engine, "dark", width, height, coarse=coarse, state=state) as room:
        page = room["page"]
        room["emit"]([*_readers(0)[0], *(_kid(kid, "p-root", "p-root", role, "running", "Читаю список.", _at(f"22:41:0{i}"), model="glm-5.3")
                                         for i, (kid, role) in enumerate(crew))])
        page.evaluate("giveState", with_work_fields(state))
        page.wait_for_function("() => (" + MAP + ")('p-root')?.drawn.length === 5")
        facts = _at_rest(page, "p-root")
        _named(facts, long={"11112222", "33334444"})
        for kid, role in crew:
            node = facts["nodes"][kid]
            assert node["name"] == f"{role} ({kid})" and node["tail"] == f" ({kid})" and node["cut"] == (role == TWIN), node
            assert node["label"].startswith(f"{role} ({kid}) — "), node
        gap = page.evaluate("""() => { const row = document.querySelector('.task-map-row[data-member="55556666"]');
            const words = document.createRange(); words.selectNodeContents(row.querySelector('.task-map-name'));
            return row.querySelector('.task-map-tail').getBoundingClientRect().left - words.getBoundingClientRect().right; }""")
        assert abs(gap) <= 1, gap
        if shot := _evidence(f"task-map/{engine}-{width}-namesakes.png"):
            page.locator('#chat-messages > .chat-live-card[data-task-id="p-root"]').screenshot(path=shot)


def test_a_rows_line_keeps_its_height_without_words_and_its_model_leaves_it_first():
    """On a card 740px wide a row's line ends with its member's model, whole. The words have their 12.5em of the line before
    the model has any, so where the two do not fit, on a card of 561px as at the app window's own size, the line is all
    words, and so it is on one of 560px, whatever room its longer line has. A model too long to stand whole beside those
    words is not drawn there at all, never cut. A row with nothing to say yet keeps the line's height, and the state's word
    is what it says."""
    playwright = _skip_without_smoke()
    long_model = "openrouter::deepseek/deepseek-v4.1-flash-experimental-1017"
    state = _ferry_state("p-a", "p-b", "p-c", root="p-root")
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"]([*_readers(1)[0],
                      _kid("p-b", "p-root", "p-root", "Harbour clerk", "running", "", _at("22:41:10"), model="glm-5.3"),
                      _kid("p-c", "p-root", "p-root", "Timetable checker", "running", "Reading the timetable.", _at("22:41:20"), model=long_model)])
        page.evaluate("giveState", with_work_fields(state))
        page.wait_for_function("() => (" + MAP + ")('p-root')?.drawn.length === 4")
        seen, room_for_words = {}, {}
        for width in (740, 561, 560):   # inside the card's hairline, where the stylesheet measures it
            assert abs(card_b._size_card(page, "p-root", width + 2) - width - 2) < 0.51, page.viewport_size
            facts = _at_rest(page, "p-root")
            _whole(facts)
            nodes = facts["nodes"]
            seen[width] = [nodes[kid]["shown"] for kid in ("p-a", "p-b", "p-c")]
            room_for_words[width] = page.evaluate("""() => { const said = document.querySelector('.task-map-row[data-member="p-a"] .task-map-said');
                return [said.getBoundingClientRect().width / parseFloat(getComputedStyle(said).fontSize), said.scrollWidth > said.clientWidth + 1]; }""")
            assert nodes["p-b"]["said"] == "Working" and nodes["p-c"]["model"] == "deepseek-v4.1-flash-experimental-1017", nodes
            boxes = page.evaluate("""() => [...document.querySelectorAll('.task-map-row')].map((b) => b.getBoundingClientRect().height)""")
            assert len(set(boxes)) == 1, boxes
            # Nothing brings the model that has no room there to light: not the browser's own search either, which scrolls to it.
            assert page.evaluate("""() => { const line = document.querySelector('.task-map-row[data-member="p-c"] .task-map-line');
                line.scrollTop = 99; return line.scrollTop; }""") == 0
        assert seen == {740: ["glm-5.3", "glm-5.3", ""], 561: ["", "", ""], 560: ["", "", ""]}, seen
        assert all(ems >= 12.5 and not cut for ems, cut in room_for_words.values()), room_for_words
        # With no words at all the line still holds its place.
        height = page.evaluate("""() => { const said = document.querySelector('.task-map-row[data-member="p-b"] .task-map-said');
            const line = said.parentElement, was = line.getBoundingClientRect().height;
            said.textContent = '';
            return [was, line.getBoundingClientRect().height]; }""")
        assert height[0] == height[1] > 10, height


def _carrier(kid, role, words, **extra):
    """What a newest page tells of a helper none of its rows does (docs/CLIENT_CONTRACT.md §5): a row with no time and no
    place of its own."""
    return {"chat_id": 1, "task_id": kid, "ts": "", "role": "system", "system_type": "task_evidence", "text": "", "is_progress": False,
            "narration": False, "delegation_role": "subagent", "subagent_task_id": kid, "parent_task_id": "p-root", "root_task_id": "p-root",
            "subagent_role": role, "model": "glm-5.3", "task_attempt": 1, "last_line": words, "last_line_at": _at("22:41:30"), **extra}


def test_a_reload_names_the_same_helpers_in_the_same_order_and_the_rest_is_as_many():
    """Seven readers, two of one name. The page read again holds rows of two of them only, the later one first; the other
    five come as carriers in no order of the team's, two of them ended. The fork names the same three in the same places
    with the same words and names, the rest are as many and in the same states, and the list names all seven in the
    team's own order: the server's list of it (`window.teams`) says the order, the rows' order says nothing."""
    playwright = _skip_without_smoke()
    crew = [*READERS[:4], ("p-e1111111", "Harbour clerk"), *READERS[5:7]]
    crew[1] = ("p-b1111111", "Harbour clerk")
    ids, words = [kid for kid, _ in crew], [f"Page {i + 1} of its shore read." for i in range(7)]
    done = {ids[2], ids[5]}
    state = _ferry_state(*(kid for kid in ids if kid not in done), root="p-root")
    frames = [*_readers(0)[0], *(_kid(kid, "p-root", "p-root", role, "running", words[i], _at("22:41:30"), model="glm-5.3")
                                 for i, (kid, role) in enumerate(crew))]
    frames += [frame for i, (kid, role) in enumerate(crew) if kid in done for frame in (
        _kid(kid, "p-root", "p-root", role, "completed", words[i], _at("22:42"), model="glm-5.3", status="completed", result=words[i]),
        _done(kid, _at("22:42")))]

    def page_again(route):
        ended = {"task_terminal_status": "completed", "outcome_phase": "done", "outcome_final": True}
        rows = [{**row, "history_id": f"progress:{i}"} for i, row in enumerate(_history([frames[0], frames[7], frames[2]]))]
        rows += [_carrier(kid, role, "" if kid in done else words[i], **(ended if kid in done else {"task_phase": "unfinished"}))
                 for i, (kid, role) in reversed(list(enumerate(crew))) if kid not in (ids[6], ids[1])]
        route.fulfill(content_type="application/json", body=json.dumps({
            "messages": rows, "progress": [], "has_more": False, "page_cursor": "again", "next_cursor": None,
            "window": {"complete": True, "teams": {"p-root": ids}}, "coverage": {
                "v": 1, "view": "again", "upper": {"chat": 0, "progress": 3},
                "spans": {"chat": None, "progress": {"from": 0, "to": 3, "chain": "again", "gaps": []}}}}))

    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]
        page.evaluate(AT_ONCE, frames)
        page.evaluate("giveState", with_work_fields(state))
        page.wait_for_function("() => (" + MAP + ")('p-root')?.door === 'Team, 7 subagents'")
        said = lambda facts: {key: [node["name"], node["said"], node["model"], node["label"]]  # noqa: E731
                              for key, node in facts["nodes"].items() if not node.get("centre")}

        def listed():
            _door(page, "p-root").click()
            page.wait_for_function("() => (" + MAP + ")('p-root').list")
            names = _at_rest(page, "p-root")["listed"]
            page.keyboard.press("Escape")
            page.wait_for_function("() => (" + MAP + ")('p-root').open")
            return names

        before = _at_rest(page, "p-root")
        assert before["drawn"] == ["p-root", ids[0], ids[1], ids[3], "more"] and listed() == ids, before
        assert before["nodes"]["more"]["said"] == "2 working · 2 done", before["nodes"]["more"]
        page.route("**/api/chat/history*", page_again)
        room["load"]()
        page.wait_for_function("() => (" + MAP + ")('p-root')?.door === 'Team, 7 subagents'")
        after = _at_rest(page, "p-root")
        assert after["drawn"] == before["drawn"] and said(after) == said(before), (said(before), said(after))
        assert listed() == ids
        if shot := _evidence("task-map/chromium-1100-reloaded.png"):
            page.locator('#chat-messages > .chat-live-card[data-task-id="p-root"]').screenshot(path=shot)


def test_a_lost_connection_leaves_each_row_its_words_and_no_old_reason():
    """One reader at work, one paused. The socket closes: nobody confirms either, so both rows say that and then what each
    said last, and the reason the second stood for is not said beside it (chat.js showOutage). The connection back, each
    row says what it said before."""
    playwright = _skip_without_smoke()
    frames, state = _readers(2, {"p-b": "budget_paused"})
    words = {kid: row["text"] for kind, row in frames if (kid := row.get("subagent_task_id"))}
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750, state=state) as room:
        page = room["page"]

        def rows(chip):
            page.wait_for_function(CHIP_SAYS, arg=["p-b", chip])
            _settle(page)
            return {kid: node["said"] for kid, node in _map(page, "p-root")["nodes"].items() if not node.get("centre")}

        room["emit"](frames)
        page.evaluate("giveState", with_work_fields(state))
        page.wait_for_function("() => (" + MAP + ")('p-root')?.drawn.length === 3")
        before = rows("Paused")
        reason = before["p-b"].removeprefix("Paused · ").removesuffix(f" · {words['p-b']}")
        assert before == {"p-a": words["p-a"], "p-b": f"Paused · {reason} · {words['p-b']}"} and reason not in ("", words["p-b"]), before
        page.evaluate("() => window.emit('close')")
        assert rows("Activity unconfirmed") == {kid: f"Activity unconfirmed · {said}" for kid, said in words.items()}
        page.evaluate("() => window.emit('open', {previouslyConnected: true})")   # its /api/state is card_room's own
        assert rows("Paused") == before


def test_after_a_reload_the_map_says_what_the_real_server_knows_of_every_helper(gateway, monkeypatch):  # noqa: F811
    """The two halves by their own shapes: the store, the send door, the newest page and the state are the server's, the
    room is the page's. Two of seven helpers talk so much that no row of the other five is on the page. After a load all
    seven stand on the map in the order they were made, each with the last words it said, the one whose Codex speaks for
    it too; the ended ones wear their endings, and nobody's result is read for it. That Codex's next words, as the socket
    carries them, stand in its helper's row at once; words whose frame never came stand there with the next state."""
    from ouroboros.gateway import history as history_page
    from tests.test_census_card_facts import _delivery
    from tests.test_chat_history_paging import imported, write

    playwright = _skip_without_smoke()
    crew = [("k-labels", "Label checker"), ("k-queue", "Queue reader"), ("k-cards", "Card reader"), ("k-memory", "Memory reader"),
            ("k-topics", "Topic reader"), ("k-paths", "Path reader"), ("k-books", "Book reader")]
    root = gateway.root
    kin = {"delegation_role": "subagent", "parent_task_id": "k-root", "root_task_id": "k-root", "subagent_event": "progress", "task_attempt": 1}

    def _words(kid, role, text, clock):
        return {"ts": _at(clock), "chat_id": 1, "task_id": kid, "content": text, "narration": True, "is_progress": True, "subagent_role": role, **kin}

    model = {"executor_route": "codex=gpt-6.3-astra", "requested_executor_route": {"kind": "agent_session", "target_id": "codex=gpt-6.3-astra"}}
    write(root / "logs" / "progress.jsonl", [
        {"ts": _at("22:40"), "chat_id": 1, "task_id": "k-root", "content": "Handed out seven checks.", "narration": True},
        *(_words(kid, role, f"I begin as the {role}.", f"22:41:{i:02d}") for i, (kid, role) in enumerate(crew))])
    imported(root)
    sent = _delivery(monkeypatch, root)
    make_queue_ready(gateway, monkeypatch)
    said = {"k-queue": "Page 22 read.", "k-cards": "Page 23 read.", "k-labels": "Found six labels.", "k-memory": "Three requests closed.",
            "k-topics": "A topic is lost on forwarding.", "k-paths": "Two paths hold a space.", "k-books": "The model never answered."}

    def last(kid, minute):
        return {"last_line": said[kid], "last_line_at": _at(f"22:{minute}")}

    write_task_result(root, "k-root", "running", chat_id=1, root_task_id="k-root", suggested_name="Seven checks")
    gateway.running["k-root"] = {"attempt": 1, "started_at": _epoch("22:40"), "task": {
        "id": "k-root", "type": "task", "root_task_id": "k-root", "chat_id": 1, "delegation_role": "root"}}
    for i, (kid, role) in enumerate(crew):
        ending = {"k-memory": ("completed", {"result": "All three requests are closed."}),
                  "k-books": ("failed", {"error": "The model never answered."})}.get(kid)
        write_task_result(root, kid, "running", chat_id=1, subagent_role=role, created_at=_at(f"22:40:{i:02d}"),
                          delegation_admission={"status": "accepted"}, **kin, **model, **(last(kid, "42:30" if i < 3 else "41:30") if i else {}))
        row = {"id": kid, "type": "task", "chat_id": 1, "role": role, "_attempt": 1, **kin}
        if ending:
            write_task_result(root, kid, ending[0], **ending[1])
        elif kid == "k-topics":
            gateway.pending.append({**row, "queued_at": _epoch("22:41"), "_budget_pause": {"status": "paused_before_dispatch", "reason": "budget"}})
        else:
            gateway.running[kid] = {"attempt": 1, "started_at": _epoch("22:41"), "task": row}

    def codex(text, clock, seq):
        """The Codex the label checker watches says `text`: the server's own frame of it."""
        sent.clear()
        message_bus.send_with_budget(1, f"\U0001f4ac delegated run run-1 @seq {seq}", is_progress=True, task_id="k-labels", narration=False,
            role="system", system_type="host_progress", ts=_at(clock), progress_meta={**kin, "subagent_role": "Label checker",
                "delegated_activity": {"v": 1, "task_id": "k-labels", "run_id": "run-1", "after_seq": seq - 1, "through_seq": seq,
                    "source": {"kind": "run_events", "read_through": seq}, "parts": [{"kind": "message", "actor": "codex/a01", "text": text, "seq": seq}]}})
        [frame] = [frame for frame in sent if frame["type"] == "chat"]
        return frame

    codex(said["k-labels"], "22:41:30", 3)
    monkeypatch.setattr(history_page, "_LINEAGE_CAP", 20)   # three hundred in the product: as many more rows to write here
    for i in range(24):
        dialogue_store.append(root, "progress", _words(*crew[1 + i % 2], f"Page {i} read.", f"22:42:{i:02d}"))
    read = lambda path: {**gateway.client.get(path).json(), "profile_scope": "card-fixture"}  # noqa: E731
    history, state = read("/api/chat/history"), read("/api/state")
    own_rows = {row["task_id"] for row in history["messages"] if row.get("delegation_role") == "subagent" and row["ts"]}
    assert own_rows == {"k-queue", "k-cards"}, own_rows
    results = []
    with playwright.sync_playwright() as pw, card_room(pw, "chromium", "light", 1100, 750) as room:
        page = room["page"]
        page.route("**/api/chat/history*", lambda route: route.fulfill(content_type="application/json", body=json.dumps(history)))
        page.route("**/api/state*", lambda route: route.fulfill(content_type="application/json", body=json.dumps(state)))
        page.on("request", lambda request: results.append(request.url) if "/api/tasks/k-" in request.url and "k-root" not in request.url else None)
        page.reload()   # its first state is the server's too: a body that names no helper would have the page read each one's result
        page.wait_for_function("() => window.chat?.hasPaintedHistory()")
        page.evaluate("giveState", state)
        page.wait_for_function("() => (" + MAP + ")('k-root')?.nodes['k-queue']?.said === 'Page 22 read.'")
        facts = _at_rest(page, "k-root")
        # The money that holds the topic reader is the owner's to give, so it stands by name before the others at work.
        assert facts["door"] == "Team, 7 subagents" and facts["drawn"] == ["k-root", "k-labels", "k-queue", "k-topics", "more"], facts
        assert {key: node["said"] for key, node in facts["nodes"].items() if not node.get("centre")} == {
            "k-labels": said["k-labels"], "k-queue": said["k-queue"], "k-topics": f"Paused · Spending limit reached · {said['k-topics']}",
            "more": "2 working · 1 done · 1 stopped"}, facts["nodes"]
        cards = page.evaluate("""() => Object.fromEntries([...document.querySelectorAll('.chat-live-card.subagent')].map((card) => [card.dataset.taskId,
            ['title', 'phase', 'activity'].map((part) => card.querySelector(`:scope > .chat-live-summary-button [data-live-${part}]`).textContent.trim())]))""")
        assert {kid: [title, words] for kid, (title, _, words) in cards.items()} == {
            kid: [role, "" if kid == "k-memory" else said[kid]] for kid, role in crew}, "one that is done has a report to say, read on its card alone"
        assert {kid: chip.split(" · ")[0] for kid, (_, chip, _) in cards.items() if kid in ("k-memory", "k-topics", "k-books")} == {
            "k-memory": "Done", "k-topics": "Paused", "k-books": "Stopped"}, cards
        _door(page, "k-root").click()
        page.wait_for_function("() => (" + MAP + ")('k-root').list")
        assert _at_rest(page, "k-root")["listed"] == [kid for kid, _ in crew]
        page.keyboard.press("Escape")
        page.wait_for_function("() => (" + MAP + ")('k-root').open")
        assert results == [], "what each said and how it ended came with the page and the state"

        def rows():
            nodes = _map(page, "k-root")["nodes"]
            return nodes["k-queue"]["said"], nodes["k-labels"]["said"]

        room["emit"]([("chat", codex("All six are corrected.", "22:48", 4))])
        assert rows() == (said["k-queue"], "All six are corrected.")
        message_bus.send_with_budget(1, "All pages read.", is_progress=True, task_id="k-queue", narration=True, ts=_at("22:49"),
                                     progress_meta={**kin, "subagent_role": "Queue reader"})
        page.evaluate("giveState", read("/api/state"))
        _settle(page)
        assert rows() == ("All pages read.", "All six are corrected.")
