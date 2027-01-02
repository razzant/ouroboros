"""Ordinary root task cards in the approved B composition (owner 30.10, B), in the real shell, chat module and
stylesheets over static gateway data (no runtime, no account).

A root card's head holds its status, the existing clock (`updated`, else `started` from an observed start, else `since`
its first row; none once finished) and the quiet `Reviews N` and `Details` doors; its name (16px) and latest authored
line (14px) wrap whole below; its foot is one band, the facts at its left and the host's commands at its right end, the
command cluster wrapping whole under the facts on a narrow card. What Reviews and Details open lies after the foot and
before the children. Children keep their identity row and docked Reviews door; a Main portal keeps its Project-reference
row and its two-line line. Every word here is synthetic: the quiet scene has a real feed's geometry (summaries of two
and three lines, short meta lines, unknown costs), the work scene is illustrative.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from threading import Thread
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import pytest

from ouroboros.project_dialogue import build_owner_message_ref
from tests._task_map_shared import pick_on_map, read_root
from tests._work_projection_shared import with_work_fields
from tests.ui_console_errors import PageErrors

pytestmark = pytest.mark.ui_browser
WEB = Path(__file__).resolve().parents[1] / "web"
BOOT = """<script type="module">
import {createChatInstance} from '/static/modules/chat.js';
import {roomSocket} from '/static/modules/room_retire.js';
import {createStateSnapshotSequencer} from '/static/modules/state_snapshots.js';
const handlers=new Map();
const ws={ws:{readyState:1},on(type,fn){const rows=handlers.get(type)||new Set();rows.add(fn);handlers.set(type,rows);return()=>rows.delete(fn);},
    isConnected:()=>true,servingProfileScope:()=> 'card-fixture',send(frame){return {status:'sent',clientMessageId:frame.client_message_id||'cm'};}};
window.emit=(type,row)=>[...handlers.get(type)||[]].forEach(fn=>fn(row));
// The fixture fixes the display clock. Order replies by generation and keep the default
// snapshot barrier so a later census can still retire a card that spoke at the same clock time.
const stateSnapshots=createStateSnapshotSequencer(data=>window.chat.hydrateStateSnapshot(data));
window.giveState=data=>stateSnapshots.apply(stateSnapshots.begin(),data);
window.chat=createChatInstance({ws:ws,state:{activePage:'chat',projectChatIds:new Set([7]),unreadCount:0},
    updateUnreadBadge(){},openSettings(){},openDashboardTab(){},chatId:1,
    mountEl:document.getElementById('content'),stateSnapshots});
</script>"""

# The feed's timestamps and the page's clock must not drift a day apart when collection and execution span midnight.
# set_fixed_time leaves browser timers running. The next-day case checks both the longer clock label and its layout.
MSK = ZoneInfo("Europe/Moscow")
NOW = datetime(2026, 1, 15, 23, 30, tzinfo=MSK)
NOW_NEXT_DAY = datetime(2026, 1, 16, 0, 20, tzinfo=MSK)
DAY = NOW.date()


def _at(clock):
    """`HH:MM[:SS]` on the pinned DAY in Moscow, as the host's UTC ISO stamp."""
    parts = [int(part) for part in clock.split(":")] + [0]
    local = datetime(DAY.year, DAY.month, DAY.day, parts[0], parts[1], parts[2], tzinfo=MSK)
    return local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _epoch(clock):
    return int(datetime.fromisoformat(_at(clock).replace("Z", "+00:00")).timestamp())


Q1 = "Проверил черновик плана поездки: все даты уже согласованы с участниками, новых вопросов нет, напоминание отправлять не стал."
Q2 = ("Просмотрел итоговую таблицу расходов за квартал: бухгалтер объяснил выбранную категорию вместо отдельной статьи; "
      "новых замечаний нет, обсуждение закрыто.")
Q3 = "Сверил обновлённый список покупок: все позиции уже отмечены купленными, поэтому повторное уведомление не понадобилось."
MODEL = "codex=model-alpha"
UNKNOWN = {"cost_presentation": None}
TRACKED = {"cost_presentation": {"has_rows": True, "tracked_amount": 0.42, "has_unpriced": True, "tracked_final": True}}
WORK_TITLE = "Отчёт — сводка остатков по складу"
WORK_LINE = "Сравниваю остатки трёх складов на одной выборке; проверяю пересчёт и длинные названия."
LONG_ROLE = "Аналитик складских остатков и связанных поставок клиентов"


def _say(task_id, text, ts, **extra):
    return ("chat", {"chat_id": 1, "task_id": task_id, "role": "assistant", "is_progress": True, "narration": True,
                     "content": text, "text": text, "ts": ts, **extra})


def _log(task_id, kind, ts, **extra):
    return ("log", {"chat_id": 1, "data": {"type": kind, "task_id": task_id, "ts": ts, **extra}})


def _done(task_id, ts, status="completed", axes=None, **extra):
    return _log(task_id, "task_done", ts, status=status, task_terminal_status=status,
                outcome_axes={"lifecycle": {"status": status},
                              "execution": {"status": "ok" if status == "completed" else "failed"}, **(axes or {})}, **extra)


def _ended(task_id, ts, **extra):
    """A settled ending as a Project room's history keeps it."""
    return {"chat_id": 7, "task_id": task_id, "role": "system", "system_type": "task_summary", "text": "",
            "status": "failed", "task_terminal_status": "failed", "ts": ts, "history_id": f"end-{task_id}",
            "outcome_axes": {"lifecycle": {"status": "failed"}, "execution": {"status": "failed"}}, **extra}


def _child(child_id, role, event, text, ts, **extra):
    return ("chat", {"chat_id": 1, "task_id": child_id, "subagent_task_id": child_id, "parent_task_id": "w-root",
                     "root_task_id": "w-root", "delegation_role": "subagent", "subagent_event": event,
                     "subagent_role": role, "role": "assistant", "is_progress": True, "narration": True,
                     "content": text, "text": text, "ts": ts, **extra})


QUIET = [
    _say("q1", Q1, _at("22:42:20"), model=MODEL, cancelable=True),
    _log("q1", "task_metrics_event", _at("22:45:23"), tool_calls=4, duration_sec=183, **UNKNOWN),
    _say("q2", Q2, _at("22:42:30"), model=MODEL),
    _done("q2", _at("22:45:18"), tool_calls=4, duration_sec=168, **UNKNOWN),
    # Named by its admission, with a host note and no narration or observed start yet (no census row dates one): its
    # clock is its first row's time, `since`. The host offers no Stop for it (it grants Stop on the first card alone).
    _say("q3", "Context ready", _at("22:43"), narration=False, model=MODEL),
    ("task_named", {"task_id": "q3", "suggested_name": Q3}),
    _log("q3", "task_metrics_event", _at("22:45:59"), tool_calls=4, duration_sec=169, **UNKNOWN),
]
# Illustrative, as the reference's work scene: two reviews, two children and the host's two commands.
WORK = [
    _say("w-root", WORK_LINE, _at("22:47"), suggested_name=WORK_TITLE, model="model-bravo-5.5", cancelable=True),
    _log("w-root", "task_metrics_event", _at("22:48"), tool_calls=18, duration_sec=720, **TRACKED,
         review_projection={"panels": [{"panel_id": "scenario-2", "surface": "task_acceptance", "aggregate_signal": "FAIL",
                                        "reason": "Итог не совпадает с выгрузкой за прошлый месяц.", "actors": []}]}),
    ("chat", {"chat_id": 1, "role": "system", "system_type": "skill_review", "task_id": "w-root", "ts": _at("22:48:10"),
              "review_group": {"surface": "skill", "id": "task:w-root:ledger", "presentation_owner_task_id": "w-root",
                               "skill": "ledger", "status": "clean",
                               "attempts": [{"job_id": "job-ledger", "skill": "ledger", "status": "clean"}]}}),
    _child("w-kid-7c2e", LONG_ROLE, "completed", "Два отчёта готовы; подробные таблицы сохранены.",
           _at("22:47:30"), model="model-charlie-5.5", status="completed",
           result="Два отчёта готовы; подробные таблицы сохранены."),
    _child("w-kid-9b41", "Независимая проверка расчётов", "running", "Продолжение ждёт решения родителя.",
           _at("22:47:40"), model="model-delta"),
]
CENSUS = [
    {"activity_id": "q1", "chat_id": 1, "kind": "managed_task", "phase": "working", "started_at": _epoch("22:42"),
     "cancelable": True},
    {"activity_id": "w-root", "chat_id": 1, "kind": "managed_task", "phase": "working", "started_at": _epoch("22:46"),
     "cancelable": True},
]
# What the host's queue holds of those works beside their census rows: the owner's saved message each answers, which a
# Project is named from, so the server's own rule offers Turn into project (project_placement.convertible_to_project).
ASKED = {task_id: {"origin_message_ref": build_owner_message_ref(
    chat_id=1, client_message_id=f"ask-{task_id}", ts=_at("22:41"), text="Посмотри, пожалуйста, эти записи.")}
    for task_id in ("q1", "w-root")}


def _stored_running(asked):
    """`card_room`'s `reads` for these running roots: each one's stored record (task_results), with the owner's message it
    answers. A live root with its record is one whose model its owner may change, so the server's own rule offers its
    `model` control (work_projection; CLIENT_CONTRACT §5) on every `/api/state` and every pushed state alike."""
    return {"results": {task_id: {"task_id": task_id, "status": "running", **fact} for task_id, fact in asked.items()}}


# The work root's Team door (task_map.js teamDoor): the first of its commands, named by its accessible name.
TEAM_2 = "Team, 2 subagents"

ROOT_FACTS = """id => {
    const card = document.querySelector(`.chat-live-card[data-task-id="${id}"]:not(.subagent)`);
    if (!card) return null;
    const head = card.querySelector(':scope > .chat-live-summary-button'), headBox = head.getBoundingClientRect();
    const own = (sel) => head.querySelector(sel);
    const box = (el) => { if (!el || !el.getClientRects().length) return null;
        const r = el.getBoundingClientRect(); return {l: r.left, t: r.top, r: r.right, b: r.bottom, h: r.height, w: r.width}; };
    const title = own('[data-live-title]'), line = own('[data-live-activity]'), when = own('[data-live-when]');
    const reviews = own('[data-live-review-summary]'), details = own('[data-live-disclosure]');
    const words = (el) => { if (!el) return null; const range = document.createRange(); range.selectNodeContents(el);
        const r = range.getBoundingClientRect(); return {l: r.left, r: r.right}; };
    const foot = card.querySelector(':scope > .chat-live-foot'), meta = card.querySelector(':scope > .chat-live-foot > .chat-live-meta');
    const receipt = card.querySelector(':scope > .chat-live-foot > .chat-live-swarm-receipt');
    const buttons = [...card.querySelectorAll(':scope > .chat-live-foot > .chat-live-foot-end > .chat-live-actions > *')];
    const style = (el, key) => el ? getComputedStyle(el)[key] : null;
    const inner = card.getBoundingClientRect();
    const kids = [...card.querySelectorAll(':scope > .chat-subagents > .chat-live-card.subagent')];
    const parts = [...card.children].map((el) => el.className.split(' ')[0] || el.getAttribute('data-live-reviews-host') !== null && 'reviews-host');
    // The root's subagent map (task_map.js): on a wide card its open fork stands in the head beside the status row, the
    // words flowing around it, else under the foot; its Team door is the first of the root's commands. Its band stands
    // beside the fork as the words' column (`footBeside`) where the fork overhangs the head by more than that door.
    const map = card.querySelector(`.task-map[data-map-for="${id}"]`);
    const door = card.querySelector(`[data-team="${id}"]`), row = head.querySelector(':scope > .chat-live-summary').getBoundingClientRect();
    const beside = card.dataset.taskMap === 'fork' && Boolean(map?.getClientRects().length) && map.parentElement === head
        && map.getBoundingClientRect().left >= row.right - 1;
    return {
        chip: own('[data-live-phase]').textContent.trim(), chipBox: box(own('[data-live-phase]')),
        when: when && !when.hidden ? when.textContent : '', whenBox: box(when),
        title: title.textContent, titleBox: box(title), titleFont: style(title, 'fontSize'), titleWeight: style(title, 'fontWeight'),
        titleClamp: style(title, 'webkitLineClamp'), titleCut: title.scrollHeight > title.clientHeight + 1,
        titleLineHeight: style(title, 'lineHeight'),
        line: line.textContent, lineBox: box(line), lineFont: style(line, 'fontSize'), lineClamp: style(line, 'webkitLineClamp'),
        lineCut: line.scrollHeight > line.clientHeight + 1,
        reviews: reviews && !reviews.hidden ? reviews.textContent.trim() : '', reviewsBox: box(reviews), reviewsWords: words(reviews),
        reviewsColor: style(reviews, 'color'), detailsColor: style(own('[data-live-toggle]'), 'color'),
        reviewsFont: style(reviews, 'fontSize'), detailsFont: style(own('[data-live-toggle]'), 'fontSize'),
        detailsBox: box(details), detailsWords: words(own('[data-live-toggle]')), chevronBox: box(details?.querySelector('.chat-live-chevron')),
        reviewsInHead: Boolean(reviews && reviews.closest('.chat-live-summary-button')),
        footShown: Boolean(foot && foot.getClientRects().length), footBox: box(foot),
        footInnerBottom: foot ? foot.getBoundingClientRect().bottom - parseFloat(getComputedStyle(foot).paddingBottom) : null,
        cardInnerBottom: inner.bottom - (parseFloat(getComputedStyle(card).borderBottomWidth) || 0),
        expanded: card.dataset.expanded === '1',
        receipt: box(receipt), receiptText: receipt ? receipt.textContent : '', receiptFirst: Boolean(receipt) && foot.firstElementChild === receipt,
        footWidth: foot ? foot.clientWidth - parseFloat(getComputedStyle(foot).paddingLeft) - parseFloat(getComputedStyle(foot).paddingRight) : 0,
        meta: meta ? meta.textContent.replace(/\u00a0/g, ' ') : '', metaBox: box(meta), metaParts: [...(meta?.querySelectorAll('.chat-live-meta-part') || [])].map(box),
        modelBox: box(card.querySelector(':scope > .chat-live-foot > .chat-live-model')),
        // A door drawn as a glyph (the Team door's count aside) is named by its accessible name, also its tooltip.
        buttons: buttons.map((el) => ({name: el.dataset.team || el.classList.contains('btn-glyph') ? el.getAttribute('aria-label')
            : el.textContent.trim(), tip: el.title, cls: el.className, ...box(el)})),
        card: box(card), beside, rowRight: row.right, mapBox: box(map), headBox: box(head), doorBox: box(door),
        footBeside: card.dataset.band === 'beside',
        contentRight: headBox.right - parseFloat(getComputedStyle(head).paddingRight), contentLeft: headBox.left + parseFloat(getComputedStyle(head).paddingLeft),
        hscroll: card.scrollWidth > card.clientWidth + 1, order: parts,
        map: map ? {state: card.dataset.taskMap || '', open: Boolean(map.querySelector(':scope > .task-map-page:not([hidden])')?.getClientRects().length),
            team: door?.getAttribute('aria-label') || '', door: Boolean(door?.getClientRects().length),
            nodes: [...map.querySelectorAll('.task-map-hub, .task-map-rows > .task-map-row')].map((node) => node.dataset.member || node.dataset.hub)} : null,
        kids: kids.map((kid) => ({id: kid.dataset.taskId, role: kid.querySelector('[data-live-title]').textContent, place: kid.dataset.mapPlace || '',
            box: box(kid), finished: kid.dataset.finished === '1', titleBox: box(kid.querySelector(':scope > .chat-live-summary-button [data-live-title]')),
            chipBox: box(kid.querySelector(':scope > .chat-live-summary-button [data-live-phase]')),
            sideBox: box(kid.querySelector(':scope > .chat-live-summary-button .chat-live-summary-side')),
            when: kid.querySelector('[data-live-when]')?.hidden === false,
            reviewsInFoot: Boolean(kid.querySelector(':scope > .chat-live-foot > .chat-live-foot-end > [data-live-review-summary]')),
            controls: [...kid.querySelectorAll(':scope > .chat-live-foot .chat-live-actions > *')].map((el) => el.textContent.trim())})),
    };
}"""


def _respond(chat):
    def respond(route):
        path = urlparse(route.request.url).path
        data = {}
        if path == "/api/chat/history":
            rows = chat["rows"]
            data = {"messages": rows, "progress": [], "has_more": False, "page_cursor": "cards-b", "next_cursor": None,
                    "window": {"complete": True}, "coverage": {
                        "v": 1, "view": "cards-b", "upper": {"chat": len(rows), "progress": 0}, "spans": {
                            "chat": {"from": 0, "to": len(rows), "chain": "cards-b", "gaps": []}, "progress": None}}}
        elif path == "/api/state":
            data = with_work_fields(chat["state"], chat["raw"], **chat["reads"])
        elif path.startswith("/api/tasks/"):
            task_id = path.split("/")[3]
            data = chat["details"].get(task_id, {"task_id": task_id, "status": "running"})
            if task_id in chat["hold"]:  # answered when the test releases it, after the card painted without it
                chat["held"].append((route, data))
                return
        route.fulfill(content_type="application/json", body=json.dumps(data))
    return respond


@contextmanager
def card_room(pw, engine, theme, width, height, *, coarse=False, web=WEB, rows=None, state=None, raw=None, details=None,
              now=NOW, timezone="Europe/Moscow", chat_id=1, held_socket=False, reads=None):
    """A real chat instance in the real shell (`web`'s index.html and stylesheets), Main or the Project room `chat_id`:
    `rows` is the history it reads, `state` the census its `/api/state` answers, `raw` the queue facts the server projects
    that census with (`reads` its stored reads, `_work_projection_shared.work_fields`), `details` its task reads; all
    stay mutable. A read of a task in `hold` waits in `held` until the test answers it. The page's clock is pinned to
    `now` for dated feeds; pass None for a producer emitting real timestamps. Use `held_socket=True` to exercise the
    room's real hold and release over the synthetic socket."""
    chat = {"rows": list(rows or []), "details": dict(details or {}), "hold": set(), "held": [], "raw": dict(raw or {}),
            "reads": dict(reads or {}),
            "state": state or {"supervisor_ready": True, "active_chat_activities_complete": True, "active_chat_activities": []}}
    boot = BOOT.replace("chatId:1,", f"chatId:{chat_id},asPanel:{str(chat_id != 1).lower()},")
    if held_socket:
        boot = boot.replace("ws:ws,state:", "ws:roomSocket(ws),state:")
    html = (Path(web) / "index.html").read_text(encoding="utf-8").replace(
        '<script type="module" src="/static/app.js"></script>', boot)

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(html.encode("utf-8"))
                return
            self.path = self.path.removeprefix("/static")
            super().do_GET()

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(web)))
    Thread(target=server.serve_forever, daemon=True).start()
    browser = getattr(pw, engine).launch(headless=True)
    try:
        page = browser.new_page(viewport={"width": width, "height": height}, has_touch=coarse,
                                timezone_id=timezone, device_scale_factor=2)
        # Before any script runs: the page reads the fixtures' day, whichever day (and hour) the run itself falls on.
        if now is not None:
            page.clock.set_fixed_time(now)
        page.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)});")
        page.route("**/api/**", _respond(chat))
        errors = PageErrors(page, engine)

        def emit(frames):
            for channel, row in frames:
                page.evaluate("([type, row]) => window.emit(type, row)", [channel, row])

        def load():
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            page.wait_for_function("() => window.chat?.hasPaintedHistory()")
            page.evaluate("giveState", with_work_fields(chat["state"], chat["raw"], **chat["reads"]))

        load()
        yield {**chat, "page": page, "emit": emit, "load": load, "errors": errors, "engine": engine, "theme": theme,
               "width": width, "coarse": coarse, "facts": lambda task_id: page.evaluate(ROOT_FACTS, task_id)}
        assert not errors.unexpected(), errors
    finally:
        browser.close()
        server.shutdown()
        server.server_close()


def _settle(page):
    page.wait_for_timeout(250)
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")


def _pick(page, task_id):
    pick_on_map(page, task_id)
    _settle(page)


def _evidence(name, *, selected=False):
    root = os.environ.get("OUROBOROS_BROWSER_EVIDENCE_OUT", "").strip()
    if not root and selected:
        root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", "").strip()
    if not root:
        return None
    path = Path(root) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


ONE_ROW = 29 * 16   # style.css: from 29rem the band over an open map stands on one row, under it on the A2's two


def _band_form(facts):
    """How a root's foot stands while its map is open, by its card's own width (never the window's): `beside` the wide
    fork's words' column, `band` one row (the facts a column at its start, the commands at its end), `rows` the A2's two."""
    return "beside" if facts["footBeside"] else "band" if facts["card"]["w"] >= ONE_ROW else "rows"


def _assert_b_root(facts, *, clock=None, reviews="", buttons=()):
    """The B composition of one ordinary root card, as measured on its own render."""
    chip, title, line = facts["chipBox"], facts["titleBox"], facts["lineBox"]
    details = facts["detailsBox"]
    # Head: the chip, its clock and the doors share one row; the doors stand at its right end, the last door's
    # chevron on the card's content edge (each door pays its padding back), beside an open fork the status row's.
    assert details and abs((details["t"] + details["b"]) / 2 - (chip["t"] + chip["b"]) / 2) <= 2, facts
    assert abs(facts["chevronBox"]["r"] - (facts["rowRight"] if facts["beside"] else facts["contentRight"])) <= 2, facts
    if clock is not None:
        assert facts["when"] == clock, facts
        if clock:
            # Beside the chip; on a card too narrow for chip, clock and both doors, under the chip (never a door).
            when = facts["whenBox"]
            beside = abs((when["t"] + when["b"]) / 2 - (chip["t"] + chip["b"]) / 2) <= 2
            under = when["t"] >= chip["b"] - 1 and abs(when["l"] - chip["l"]) <= 1 and bool(reviews)
            assert beside or under, facts
            if reviews:
                assert when["r"] <= facts["reviewsBox"]["l"] + 1, ("clock overlaps a disclosure", facts)
    assert not any(word in facts["meta"] for word in ("updated", "started", "since")), facts  # the clock moved once, whole
    assert facts["reviews"] == reviews, facts
    if reviews:
        r = facts["reviewsBox"]
        assert facts["reviewsInHead"] and abs(r["t"] - details["t"]) <= 1 and r["r"] <= details["l"], facts
        assert facts["reviewsColor"] == facts["detailsColor"] and facts["reviewsFont"] == facts["detailsFont"], facts
    # The name and the line wrap whole: no clamp and no cut, at 16px and 14px, the line close under the name.
    head = max(box["b"] for box in (chip, facts["whenBox"], details) if box)
    assert title is None or (title["t"] >= head + 4 and facts["titleFont"] == "16px" and facts["titleWeight"] == "600"), facts
    assert facts["titleClamp"] in ("none", None, "") and not facts["titleCut"], facts
    if facts["line"]:
        assert facts["lineFont"] == "14px" and facts["lineClamp"] in ("none", None, "") and not facts["lineCut"], facts
        assert not facts["line"].endswith("…") and 2 <= line["t"] - title["b"] <= 6, facts
    # The foot: one band, facts left and the host's commands right, never a fact under a button; beside an open fork
    # (DESIGN §5 "The subagent map") it closes the card under the words and the fork, whichever ends lower, unless the
    # fork overhangs the head by more than the Team door: then it is the words' column beside the fork, which closes the
    # card on its own inset, no hole under either. A column stands while the fork overhangs the head at all.
    names = [button["name"] for button in facts["buttons"]]
    assert names == list(buttons), facts
    if facts["beside"] and facts["doorBox"]:
        overhang = facts["mapBox"]["b"] - facts["headBox"]["b"] - facts["doorBox"]["h"]
        assert overhang > -facts["doorBox"]["h"] - 1 if facts["footBeside"] else overhang < 1, \
            ("the band's form by the overhang", facts)
    else:
        assert not facts["footBeside"], facts
    if facts["footShown"]:
        words = (facts["lineBox"] or facts["titleBox"] or chip)["b"]
        last = words if facts["footBeside"] else max(words, facts["mapBox"]["b"] if facts["beside"] else 0)
        assert 10 <= facts["footBox"]["t"] - last <= 14, facts
        if facts["footBeside"]:
            assert facts["footBox"]["r"] <= facts["mapBox"]["l"] + 0.5, ("the column beside the fork", facts)
        alone = not facts["expanded"] and not any(kid["place"] == "plate" for kid in facts["kids"])
        if alone and (facts["footBeside"] or not facts["kids"]):
            closes = max(facts["footInnerBottom"], facts["mapBox"]["b"] if facts["footBeside"] else 0) + 16
            assert abs(facts["cardInnerBottom"] - closes) <= 1.5, ("the card closes on its lower side's inset", facts)
    # Over an open map, its model shown, the band stands on one row from 29rem (the facts a column at its start, the model
    # over its telemetry line, the commands at its end) and under it on the A2's two rows: `Team N` ends the model's row,
    # the other commands the telemetry line's under it. No fact stands under a command either way.
    over = bool(facts["map"] and facts["map"]["state"] in ("fork", "team") and not facts["footBeside"] and facts["modelBox"]
                and facts["buttons"] and facts["buttons"][0]["name"].startswith("Team"))
    a2, band = over and _band_form(facts) == "rows", over and _band_form(facts) == "band"
    # In a shared band a wrapping fact can be taller than a button. Check the two columns directly below.
    for button in [] if over else facts["buttons"]:
        for part in facts["metaParts"]:
            assert part["b"] <= button["t"] + button["h"], ("a fact under a button", facts)
    for button in facts["buttons"]:
        assert button["r"] <= facts["contentRight"] + 1 and "btn-sm" in button["cls"] and "ui-hit-area" in button["cls"], facts
    if a2:
        team, model, rest = facts["buttons"][0], facts["modelBox"], facts["buttons"][1:]
        assert abs((team["t"] + team["b"]) / 2 - (model["t"] + model["b"]) / 2) <= 2, ("Team off the model's row", facts)
        assert team["r"] >= facts["contentRight"] - 1 and team["l"] >= model["r"], facts
        meta, parts = facts["metaBox"], facts["metaParts"]
        assert meta and meta["t"] >= model["b"] - 1, ("telemetry off its own row", facts)
        assert all(part["t"] >= meta["t"] and part["b"] <= meta["b"]
                   and part["l"] >= meta["l"] and part["r"] <= meta["r"] for part in parts), ("telemetry overflow", facts)
        assert all(abs(button["t"] - rest[0]["t"]) <= 1 and button["t"] >= team["b"] - 1 for button in rest), facts
        if rest:
            assert rest[-1]["r"] >= facts["contentRight"] - 1 and meta["r"] <= rest[0]["l"], ("a fact under a button", facts)
            assert abs((rest[0]["t"] + rest[0]["b"] - meta["t"] - meta["b"]) / 2) <= 1, ("commands off the telemetry row", facts)
    elif band:
        model, row, parts = facts["modelBox"], facts["buttons"], facts["metaParts"]
        assert all(abs(button["t"] - row[0]["t"]) <= 1 for button in row) and row[-1]["r"] >= facts["contentRight"] - 1, \
            ("the commands on one row at the end", facts)
        assert model["r"] <= row[0]["l"] and all(part["t"] >= model["b"] - 1 and part["r"] <= row[0]["l"] for part in parts), \
            ("a fact beside them", facts)
        column = (model["t"], max([model["b"], *(part["b"] for part in parts)]))
        assert abs((row[0]["t"] + row[0]["b"]) / 2 - sum(column) / 2) <= 2, ("the commands centred on the facts", facts)
    elif facts["buttons"] and facts["footBeside"]:
        assert abs(facts["buttons"][0]["l"] - facts["contentLeft"]) <= 1, ("the commands from the column's start", facts)
        assert all(button["t"] >= part["b"] - 1 for button in facts["buttons"]
                   for part in [facts["modelBox"], *facts["metaParts"]] if part), ("a command beside a fact", facts)
    elif facts["buttons"]:
        assert facts["buttons"][-1]["r"] >= facts["contentRight"] - 1, facts
    assert not facts["hscroll"], facts


# One leg's day: the page's pinned clock, its timezone, and the three clocks the cards then read (q1 updated, q3
# since its first row, w-root updated). `NEXT_DAY` is the flake's own scene, pinned: across Moscow midnight every
# fixture clock reads `Yesterday, HH:MM` and the head keeps its composition with the longer word (#3535).
SAME_DAY = (NOW, "Europe/Moscow", ("updated 22:42", "since 22:43", "updated 22:47"))
NEXT_DAY = (NOW_NEXT_DAY, "Europe/Moscow",
            ("updated Yesterday, 22:42", "since Yesterday, 22:43", "updated Yesterday, 22:47"))


@pytest.mark.parametrize("engine,theme,width,height,coarse,day", [
    ("webkit", "light", 1100, 750, False, SAME_DAY), ("webkit", "dark", 1100, 750, False, SAME_DAY),
    ("webkit", "dark", 390, 844, True, SAME_DAY), ("webkit", "light", 390, 844, True, SAME_DAY),
    ("chromium", "dark", 1100, 750, False, SAME_DAY), ("chromium", "light", 390, 844, True, SAME_DAY),
    ("webkit", "light", 1100, 750, False, NEXT_DAY),
], ids=["webkit-light-1100", "webkit-dark-1100", "webkit-dark-390", "webkit-light-390", "chromium-dark-1100",
        "chromium-light-390", "webkit-light-1100-next-day"])
def test_root_cards_compose_head_whole_text_and_one_foot_band(engine, theme, width, height, coarse, day):
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("Set OUROBOROS_RUN_UI_SMOKE=1 to run the browser flow")
    playwright = pytest.importorskip("playwright.sync_api")
    now, timezone, (q1_clock, q3_clock, work_clock) = day
    scene = f"{engine}-{theme}-{width}" + ("-next-day" if day == NEXT_DAY else "")
    state = {"supervisor_ready": True, "active_chat_activities_complete": True, "active_chat_activities": CENSUS}
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, width, height, coarse=coarse, state=state,
                                                      raw=ASKED, now=now, timezone=timezone) as room:
        page = room["page"]
        room["emit"](QUIET)
        page.evaluate("giveState", with_work_fields(state, ASKED))
        _settle(page)
        shot = _evidence(f"quiet-{scene}.png")
        if shot:
            page.screenshot(path=shot)
        q1, q2, q3 = (room["facts"](task_id) for task_id in ("q1", "q2", "q3"))
        _assert_b_root(q1, clock=q1_clock, buttons=("Turn into project", "Stop…"))
        # With no map beside its words, Turn into project says its words (work_portal.js paintConvertDoor).
        assert "btn-glyph" not in q1["buttons"][0]["cls"] and not q1["buttons"][0]["tip"], q1["buttons"]
        _assert_b_root(q2, clock="", buttons=("Turn into project",))
        _assert_b_root(q3, clock=q3_clock, buttons=("Turn into project",))
        # The words stand whole as the card's text; the facts keep their meta line.
        assert (q1["title"], q2["title"], q3["title"]) == (Q1, Q2, Q3)
        for facts, duration in ((q1, "3m 3s"), (q2, "2m 48s"), (q3, "2m 49s")):
            assert facts["meta"].split(" · ")[1:] == [duration, "4 tool calls", "Cost unknown"], facts

        room["emit"](WORK)
        _settle(page)
        page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]').scroll_into_view_if_needed()
        _settle(page)
        work = room["facts"]("w-root")
        _assert_b_root(work, clock=work_clock, reviews="Reviews 2", buttons=(TEAM_2, "Turn into project", "Stop…"))
        # Beside its standing map it is the shared Projects glyph, named and titled by those words, so the commands keep
        # one row (DESIGN §5 "The subagent map").
        convert = work["buttons"][1]
        assert "btn-glyph" in convert["cls"] and convert["tip"] == "Turn into project", work["buttons"]
        assert all(abs(button["t"] - work["buttons"][0]["t"]) <= 1 for button in work["buttons"]), work["buttons"]
        assert work["title"] == WORK_TITLE and work["line"] == WORK_LINE, work
        # Beside its open map the root's line keeps the work's facts; its money stands in its Details (below).
        assert work["meta"] == "model-bravo-5.5 · 12m 0s · 18 tool calls" and work["beside"] == (width > 600), work
        # Children stand on the root's map and carry no root control and no clock of a root. Picked, a child is read in
        # its own card in the root's place, its name on its own line under its state, never past the card's edge (DESIGN §5).
        assert [kid["role"] for kid in work["kids"]] == [LONG_ROLE, "Независимая проверка расчётов"], work
        assert work["map"]["open"] and set(work["map"]["nodes"]) >= {kid["id"] for kid in work["kids"]}, work["map"]
        for kid in work["kids"]:
            assert not kid["when"] and "Turn into project" not in kid["controls"] and "Stop…" not in kid["controls"], kid
            _pick(page, kid["id"])
            read = {each["id"]: each for each in room["facts"]("w-root")["kids"]}[kid["id"]]
            assert read["place"] == "plate" and read["sideBox"]["r"] <= read["box"]["r"] + 0.5, read
            assert read["titleBox"]["t"] >= read["chipBox"]["b"] and read["titleBox"]["r"] <= read["box"]["r"], read
        page.keyboard.press("Escape")   # the root's own words again
        _settle(page)
        if coarse:  # before any screenshot: Chromium's element capture resets the touch emulation
            hits = page.evaluate(FINGER_TARGETS, "w-root")
            assert hits["coarse"] and hits["overlaps"] == [], hits
        shot = _evidence(f"work-{scene}.png")
        if shot:
            page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]').screenshot(path=shot)

        # Reviews and Details open independently, after the foot, moving no node; at home no child's card takes room.
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]')
        page.evaluate("""() => { const card = document.querySelector('#chat-messages > .chat-live-card[data-task-id="w-root"]');
            [...card.querySelectorAll('*')].forEach((node, index) => { node.__b = index; }); }""")
        card.locator(":scope > .chat-live-summary-button [data-live-review-summary]").click()
        card.locator(":scope > .chat-live-summary-button [data-live-disclosure]").click()
        _settle(page)
        opened = page.evaluate("""() => { const card = document.querySelector('#chat-messages > .chat-live-card[data-task-id="w-root"]');
            const r = (sel) => card.querySelector(sel)?.getBoundingClientRect();
            return {foot: r(':scope > .chat-live-foot').bottom, reviews: r(':scope > [data-live-reviews-host] [data-review-section]')?.top,
                details: r(':scope > .chat-live-details')?.top, kids: r(':scope > .chat-subagents')?.top,
                reviewsBottom: r(':scope > [data-live-reviews-host]')?.bottom,
                cost: [...card.querySelectorAll(':scope > .chat-live-details [data-live-facts] > .chat-live-fact')]
                    .find((fact) => fact.querySelector('dt')?.textContent === 'Cost')?.querySelector('dd')?.textContent || '',
                // A fork standing in the head paints its own rows and curves.
                kept: [...card.querySelectorAll(':scope > .chat-live-summary-button *, :scope > .chat-live-foot *')]
                    .every((node) => node.__b !== undefined || node.closest('.task-map'))}; }""")
        assert opened["reviews"] >= opened["foot"] - 1 and opened["details"] >= opened["reviewsBottom"] - 1, opened
        assert opened["kids"] == 0 and opened["kept"] and opened["cost"] == "Tracked: $0.42", opened
        assert card.locator(":scope > .chat-live-summary-button [data-live-review-summary]").get_attribute("aria-expanded") == "true"
        assert card.get_attribute("data-expanded") == "1"
        shot = _evidence(f"work-open-{scene}.png")
        if shot:
            card.screenshot(path=shot)


def test_a_narrow_root_over_its_map_keeps_its_two_rows_before_any_telemetry():
    """Under 29rem over an open map `Team N` ends the model's row and the other commands stand under it on the
    telemetry's row, also while that row says nothing yet (no duration, tool call or run): its empty line still parts
    the two rows (DESIGN §5 "Conversation activity block"). The root's model is its published lead, in its own slot."""
    playwright = _skip_without_smoke()
    root = {**CENSUS[-1], "lead": {"model": "claudexor::codex=model-bravo-5.5", "use_local": False, "basis": "main"}}
    state = {"supervisor_ready": True, "active_chat_activities_complete": True, "active_chat_activities": [root]}
    with playwright.sync_playwright() as pw, card_room(pw, "webkit", "dark", 390, 844, coarse=True, state=state,
                                                      raw=ASKED) as room:
        page = room["page"]
        room["emit"]([WORK[0], *WORK[2:]])
        page.evaluate("giveState", with_work_fields(state, ASKED))
        _settle(page)
        page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]').scroll_into_view_if_needed()
        _settle(page)
        facts = room["facts"]("w-root")
        assert _band_form(facts) == "rows" and facts["modelBox"] and facts["meta"] == "" and facts["map"]["open"], facts
        _assert_b_root(facts, reviews="Reviews 1", buttons=(TEAM_2, "Turn into project", "Stop…"))
        if shot := _evidence("work-no-telemetry-webkit-dark-390.png"):
            page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]').screenshot(path=shot)


@pytest.mark.parametrize("engine,theme", [("webkit", "dark"), ("chromium", "light")])
def test_a_wide_root_beside_its_fork_keeps_its_commands_in_reach_before_any_telemetry(engine, theme):
    """On a wide card whose fork overhangs its few words, the band stands beside the fork as their column: the model the
    owner may change (a real control on every state the page reads) over the commands, with no telemetry line between
    them. The column stays beside the fork, and under a finger the model's reach and Team's never overlap: the model
    alone on its row, then with the owner's long choice waiting for the next step on its own line under it, each at the
    window's width, at the card's 620px (the feed's measure over a range of windows) and at 564px (its inside just over
    the 561px from which the column stands beside the fork). Both engines: the column sizes the model to its own width,
    never to its one-line width past the fork."""
    playwright = _skip_without_smoke()
    bravo = {"model": "claudexor::codex=model-bravo-5.5", "use_local": False}
    leads = ({**bravo, "basis": "main"},
             {**bravo, "basis": "owner", "pending": {"model": "moonshotai/kimi-k3-thinking-preview", "use_local": False}})
    state = {"supervisor_ready": True, "active_chat_activities_complete": True,
             "active_chat_activities": [{**CENSUS[-1], "lead": leads[0]}]}
    asked = {"w-root": ASKED["w-root"]}
    frames = [_say("w-root", "Сверяю остатки.", _at("22:47"), suggested_name="Остатки", model="model-bravo-5.5", cancelable=True),
              *WORK[3:], *(_child(f"w-kid-{i}", f"Проверка склада {i}", "running", "Сверяю один склад.", _at(f"22:47:5{i}"),
                                  model="model-delta") for i in range(2))]
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, 1100, 844, coarse=True, state=state,
                                                      raw=asked, reads=_stored_running(asked)) as room:
        page = room["page"]
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]')
        room["emit"](frames)
        for lead in leads:
            # The census row publishes the lead, so the page's own reads of /api/state carry it too.
            state["active_chat_activities"][0]["lead"] = lead
            page.evaluate("giveState", with_work_fields(state, asked, **room["reads"]))
            for width in (None, 620, 564):
                if width is None:
                    page.set_viewport_size({"width": 1100, "height": 844})
                    _settle(page)
                else:
                    assert abs(_size_card(page, "w-root", width) - width) <= 1, (width, page.viewport_size)
                card.scroll_into_view_if_needed()
                _settle(page)
                facts, where = room["facts"]("w-root"), (lead["basis"], width)
                model, fork, pending = facts["modelBox"], facts["mapBox"], page.evaluate(PENDING, "w-root")
                assert _band_form(facts) == "beside" and model and facts["meta"] == "" and facts["map"]["open"], (where, facts)
                assert card.locator(":scope > .chat-live-foot .card-model-fact.btn").count() == 1, where
                assert ("kimi-k3-thinking-preview" in pending["text"]) == ("pending" in lead), (where, pending)
                assert model["r"] <= fork["l"] + 0.5 and model["t"] < fork["b"] and not facts["hscroll"], (where, model, fork)
                assert pending["r"] is None or pending["r"] <= fork["l"] + 0.5, (where, pending, fork)
                hits = page.evaluate(FINGER_TARGETS, "w-root")
                assert hits["coarse"] and hits["overlaps"] == [] and len(hits["names"]) >= 3, (where, hits)
                # Chromium's element capture resets the touch emulation: there only the last state is shot.
                last = lead is leads[-1] and width == 564
                if (engine == "webkit" or last) and (shot := _evidence(
                        f"work-no-telemetry-{engine}-{theme}-{width or 1100}-{lead['basis']}-coarse.png")):
                    card.screenshot(path=shot)


@pytest.mark.parametrize("engine,theme", [("webkit", "light"), ("chromium", "dark")])
def test_a_remote_sessions_check_keeps_its_reach_from_the_commands_under_it_over_an_open_map(engine, theme):
    """A wide card whose words outgrow its fork keeps its band under both, the facts and the commands side by side, as it
    does over the Team's list. A helper session on another computer that stopped answering says so on its own line right
    above them: under a finger its Check status and the commands never share a point, over the fork or the list."""
    playwright = _skip_without_smoke()
    root = {**CENSUS[-1], "lead": {"model": "claudexor::codex=model-bravo-5.5", "use_local": False, "basis": "main"}}
    state = {"supervisor_ready": True, "active_chat_activities_complete": True, "active_chat_activities": [root]}
    listing = {"stop_ledger_read": True, "this_computer": "This Mac", "connections": [], "panic": [], "places": [],
               "sessions": [{"run_id": "run-1", "invocation_id": "inv-1", "computer": "vps", "policy": "stop",
                             "confirmed": False, "unreachable_since": _epoch("22:50"), "files_waiting": []}]}
    run = {"run_id": "run-1", "after_seq": 0, "through_seq": 2, "source": {"kind": "run_events", "read_through": 2},
           "parts": [], "technical": {"count": 2, "labels": [["Read", 2]], "seqs": [[1, 2]]}, "gaps": []}
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, 1100, 844, coarse=True, state=state,
                                                      raw=ASKED) as room:
        page = room["page"]
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]')
        page.route("**/api/engine-connections*",
                   lambda route: route.fulfill(content_type="application/json", body=json.dumps(listing)))
        room["load"]()  # the page asks for its sessions as its first room opens
        room["emit"]([_say("w-root", Q2, _at("22:47"), suggested_name=WORK_TITLE, model="model-bravo-5.5", cancelable=True),
                      *WORK[3:], _say("w-root", "Read 2 files.", _at("22:48"), narration=False, delegated_activity=run)])
        page.evaluate("giveState", with_work_fields(state, ASKED))
        card.locator("[data-remote-check]").wait_for()
        for form in ("fork", "team"):
            if form == "team":
                card.locator('[data-team="w-root"]').click()
            card.scroll_into_view_if_needed()
            _settle(page)
            facts, hits = room["facts"]("w-root"), page.evaluate(FINGER_TARGETS, "w-root")
            assert facts["map"]["state"] == form and _band_form(facts) == "band" and facts["modelBox"], (form, facts)
            assert hits["coarse"] and "Check status" in hits["names"] and hits["overlaps"] == [], (form, hits)
            # Chromium's element capture resets the touch emulation: there only the last form is shot.
            if (engine == "webkit" or form == "team") and (shot := _evidence(f"work-check-status-{engine}-{form}-coarse.png")):
                card.screenshot(path=shot)


# A root card's border box width (style.css --feed-measure sizes it), and its model's waiting choice: its words, its end.
CARD_WIDTH = """id => document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]`).getBoundingClientRect().width"""
PENDING = """id => { const p = document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"] > .chat-live-foot .card-model-pending`);
    const shown = Boolean(p && !p.hidden && p.getClientRects().length);
    return {text: shown ? p.textContent : '', r: shown ? p.getBoundingClientRect().right : null}; }"""


def _size_card(page, task_id, width):
    """Sizes the window until the card stands `width` wide (the measure holds 620px over a range of windows, so a step
    can take several); returns the width it reached."""
    for _ in range(12):
        step = round(width - page.evaluate(CARD_WIDTH, task_id))
        if not step:
            break
        size = page.viewport_size
        page.set_viewport_size({"width": size["width"] + step, "height": size["height"]})
        _settle(page)
    return page.evaluate(CARD_WIDTH, task_id)


# Every finger target of one card's head and foot (ui.css Touch reach: .ui-hit-area and .btn, centred, at least the
# touch minimum each way).
FINGER_TARGETS = """id => {
    const card = document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]`);
    const min = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--touch-target-min'));
    const hits = [...card.querySelectorAll(':scope > .chat-live-summary-button :is(.ui-hit-area, .btn), :scope > .chat-live-foot :is(.ui-hit-area, .btn)')]
        .filter((el) => el.getClientRects().length).map((el) => { const r = el.getBoundingClientRect();
            const dx = Math.max(0, (min - r.width) / 2), dy = Math.max(0, (min - r.height) / 2);
            return {name: el.textContent.trim(), l: r.left - dx, t: r.top - dy, r: r.right + dx, b: r.bottom + dy}; });
    const overlaps = [];
    hits.forEach((a, i) => hits.slice(i + 1).forEach((b) => {
        const w = Math.min(a.r, b.r) - Math.max(a.l, b.l), h = Math.min(a.b, b.b) - Math.max(a.t, b.t);
        if (w > 0.5 && h > 0.5) overlaps.push([a.name, b.name, w, h]);
    }));
    return {coarse: matchMedia('(pointer: coarse)').matches, names: hits.map((hit) => hit.name), overlaps};
}"""


def _history(frames):
    """The rows a reload reads back for these live frames: chat rows as they were, and each task's log facts on its
    saved summary row (the history carries no log stream)."""
    rows, facts = [], {}
    for channel, row in frames:
        if channel == "chat":
            rows.append(dict(row))
        elif channel == "log":
            data = {key: value for key, value in row["data"].items() if key != "type"}
            facts.setdefault(data["task_id"], {}).update(data)
    for task_id, data in facts.items():
        if data.get("task_terminal_status"):
            rows.append({**data, "chat_id": 1, "role": "system", "system_type": "task_summary", "text": ""})
    return rows


def _skip_without_smoke():
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("Set OUROBOROS_RUN_UI_SMOKE=1 to run the browser flow")
    return pytest.importorskip("playwright.sync_api")


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_root_card_live_terminal_and_reload_keep_one_composition(engine):
    """Live, ended and read back after a reload, the same card keeps its head, whole text and one foot band; the clock
    leaves when the work ends, and Stop leaves with it."""
    playwright = _skip_without_smoke()
    state = {"supervisor_ready": True, "active_chat_activities_complete": True, "active_chat_activities": CENSUS[-1:]}
    idle = {"supervisor_ready": True, "active_chat_activities_complete": True, "active_chat_activities": []}
    end = [_done("w-root", _at("22:59"), tool_calls=18, duration_sec=720, **TRACKED)]
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, state=state, raw=ASKED) as room:
        page = room["page"]
        room["emit"](WORK)
        _settle(page)
        live = room["facts"]("w-root")
        _assert_b_root(live, clock="updated 22:47", reviews="Reviews 2", buttons=(TEAM_2, "Turn into project", "Stop…"))
        room["state"].update(idle)
        page.evaluate("giveState", with_work_fields(idle, ASKED))
        room["emit"](end)
        page.wait_for_function("""() => document.querySelector('#chat-messages > .chat-live-card[data-task-id="w-root"]')
            ?.dataset.finished === '1'""")
        _settle(page)
        ended = room["facts"]("w-root")
        _assert_b_root(ended, clock="", reviews="Reviews 2", buttons=(TEAM_2, "Turn into project"))
        assert ended["chip"] == "Done" and (ended["title"], ended["line"]) == (WORK_TITLE, WORK_LINE), ended
        # Helpers stand on the root's map (DESIGN §5 "The subagent map"): while one still runs its fork stays open with
        # every helper on it, and no helper's card is read until the reader picks one.
        assert {kid["finished"] for kid in ended["kids"]} == {True, False}, ended["kids"]
        assert ended["map"]["open"] and set(ended["map"]["nodes"]) >= {"w-kid-7c2e", "w-kid-9b41"}, ended["map"]
        assert not any(kid["box"] for kid in ended["kids"]), ended["kids"]
        # A finished helper's own running helper joins the team under it: the root's door counts it.
        room["emit"]([("chat", {"chat_id": 1, "task_id": "w-grand-3d1f", "subagent_task_id": "w-grand-3d1f",
                                "parent_task_id": "w-kid-7c2e", "root_task_id": "w-root", "delegation_role": "subagent",
                                "subagent_event": "running", "subagent_role": "Сверка таблиц", "role": "assistant",
                                "is_progress": True, "narration": True, "content": "Сверяю таблицы.",
                                "text": "Сверяю таблицы.", "ts": _at("22:59:30")})])
        _settle(page)
        held = room["facts"]("w-root")["map"]
        assert held["open"] and held["team"] == "Team, 3 subagents", held
        room["rows"][:] = _history(WORK + end)
        room["load"]()
        page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]').wait_for()
        _settle(page)
        replayed = room["facts"]("w-root")
        _assert_b_root(replayed, clock="", reviews="Reviews 2", buttons=(TEAM_2, "Turn into project"))
        for key in ("chip", "title", "line", "meta"):
            assert replayed[key] == ended[key], (key, ended, replayed)
        assert [kid["role"] for kid in replayed["kids"]] == [kid["role"] for kid in ended["kids"]], replayed
        assert replayed["map"]["open"] and replayed["map"]["team"] == ended["map"]["team"], replayed["map"]
        # Once every helper has settled, the closed root's map waits behind its Team door; the root's Details opens it.
        room["emit"]([_done("w-kid-9b41", _at("23:01"))])
        page.wait_for_function("() => document.querySelector('#chat-messages > .chat-live-card[data-task-id=\"w-root\"]')?.dataset.taskMap === 'fold'")
        folded = room["facts"]("w-root")["map"]
        assert folded["door"] and folded["team"] == ended["map"]["team"] == TEAM_2 and not folded["open"], folded
        page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"] > .chat-live-summary-button [data-live-disclosure]').click()
        _settle(page)
        opened = room["facts"]("w-root")
        assert opened["expanded"] and opened["map"]["open"], opened["map"]  # an open root shows its whole map


FOOT = """id => { const card = document.querySelector(`.chat-live-card[data-task-id="${id}"]:not(.subagent)`);
    const foot = card.querySelector(':scope > .chat-live-foot'), s = card.querySelector(':scope > .chat-live-summary-button');
    const shown = foot.getClientRects().length > 0, last = shown ? foot : s, style = getComputedStyle(last);
    return {shown, buttons: [...foot.querySelectorAll('.chat-live-actions > *')].map((b) => b.textContent.trim()),
        inset: card.getBoundingClientRect().bottom - (parseFloat(getComputedStyle(card).borderBottomWidth) || 0)
            - (last.getBoundingClientRect().bottom - parseFloat(style.paddingBottom))}; }"""


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_a_late_command_paints_a_bare_or_meta_only_foot_in_a_room(engine):
    """In a Project room a card offers no conversion, so its foot can hold nothing or only its facts. A foot with
    nothing to say closes the card on its summary; a command that lands after the first paint (the Continue a settled
    record offers after a reload, a Stop the host grants) paints its band at once, in WebKit too (`:has()`, never
    `:empty`, re-matched). A card that exists for its reviews shows its door in its head, never an empty foot."""
    playwright = _skip_without_smoke()
    offer = {"status": "failed", "task_terminal_status": "failed",
             "continuation_offer": {"eligible": True, "cause": "technical_interruption"}}
    rows = [_ended("nw", _at("22:41")), _ended("mo", _at("22:42"), **UNKNOWN)]
    details = {"nw": {"task_id": "nw", **offer}, "mo": {"task_id": "mo", **offer}}
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, rows=rows, details=details,
                                                        chat_id=7) as room:
        page = room["page"]
        foot = lambda task_id: page.evaluate(FOOT, task_id)  # noqa: E731
        # The record reads that offer Continue wait until the cards painted without it.
        room["hold"].update({"nw", "mo"})
        room["load"]()
        page.wait_for_function("() => document.querySelectorAll('.chat-live-card[data-finished=\"1\"]').length >= 2")
        _settle(page)
        assert not foot("nw")["shown"] and abs(foot("nw")["inset"] - 16) <= 1.5, foot("nw")
        meta_only = room["facts"]("mo")
        assert meta_only["footShown"] and meta_only["meta"] == "Cost unknown" and not meta_only["buttons"], meta_only
        for _ in range(100):
            if len(room["held"]) >= 2:
                break
            page.wait_for_timeout(50)
        assert len(room["held"]) >= 2, room["held"]
        room["hold"].clear()
        held, room["held"][:] = list(room["held"]), []
        for route, data in held:
            route.fulfill(content_type="application/json", body=json.dumps(data))
        for task_id in ("nw", "mo"):
            page.locator(f'.chat-live-card[data-task-id="{task_id}"] [data-continue-task]').wait_for()
        _settle(page)
        bare = foot("nw")
        assert bare["shown"] and bare["buttons"] == ["Continue"] and abs(bare["inset"] - 16) <= 1.5, bare
        meta_only = room["facts"]("mo")
        assert meta_only["meta"] == "Cost unknown" and [b["name"] for b in meta_only["buttons"]] == ["Continue"], meta_only
        assert abs((meta_only["buttons"][0]["t"] + meta_only["buttons"][0]["b"]) / 2
                   - (meta_only["metaBox"]["t"] + meta_only["metaBox"]["b"]) / 2) <= 2, meta_only
        # A card that exists for its reviews: the door in its head, no empty foot; a Stop granted later paints the band.
        room["emit"]([("log", {"chat_id": 7, "data": {"type": "task_metrics_event", "task_id": "rv", "ts": _at("22:43"),
                                                      "review_projection": {"panels": [{"panel_id": "rv-1", "surface": "task_acceptance",
                                                                                         "aggregate_signal": "PASS", "reason": "ok", "actors": []}]}}})])
        page.locator('.chat-live-card[data-task-id="rv"]').wait_for()
        page.evaluate("giveState", with_work_fields(room["state"]))  # full census without rv revokes Stop
        _settle(page)
        reviewed = room["facts"]("rv")
        assert reviewed["reviews"] == "Reviews 1" and reviewed["reviewsInHead"], reviewed
        assert not foot("rv")["shown"] and abs(foot("rv")["inset"] - 16) <= 1.5, foot("rv")
        room["emit"]([("log", {"chat_id": 7, "data": {"type": "task_metrics_event", "task_id": "rv", "ts": _at("22:44"),
                                                      "cancelable": True}})])
        assert not foot("rv")["shown"], "an old unnumbered echo cannot restore Stop"
        room["state"]["active_chat_activities"] = [
            {**CENSUS[-1], "activity_id": "rv", "chat_id": 7, "started_at": _epoch("22:43")}]
        page.evaluate("giveState", with_work_fields(room["state"]))
        page.locator('.chat-live-card[data-task-id="rv"] [data-cancel-run]').wait_for()
        _settle(page)
        granted = foot("rv")
        assert room["facts"]("rv")["reviews"] == "Reviews 1"
        assert granted["shown"] and granted["buttons"] == ["Stop…"] and abs(granted["inset"] - 16) <= 1.5, granted
        shot = _evidence(f"room-late-commands-{engine}-light-1100.png")
        if shot:
            page.screenshot(path=shot)


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_a_main_portal_keeps_its_own_composition(engine):
    """A Main portal is not an ordinary card: its Project reference leads its row under the meta line, its clock ends
    that line, its Reviews and Details doors stay hidden and its latest line keeps two lines cut on a word."""
    playwright = _skip_without_smoke()
    state = {"supervisor_ready": True, "active_chat_activities_complete": True, "task_bindings": {"pt": {"project_id": "alpha"}},
             "projects": [{"id": "alpha", "name": "Project Alpha", "chat_id": 7}],
             "active_chat_activities": [{"activity_id": "pt", "project_id": "alpha", "project_name": "Project Alpha",
                                         "chat_id": 7, "kind": "managed_task", "phase": "working", "started_at": _epoch("22:40"),
                                         "last_line": "Comparing the reviewer verdicts across the last three runs. " * 4,
                                         "last_line_at": _at("22:44"), "tool_calls": 41, "cancelable": True}]}
    rows = [{"chat_id": 1, "role": "system", "system_type": "project_started", "task_id": "pt", "project_id": "alpha",
             "project_name": "Project Alpha", "task_name": WORK_TITLE, "text": "Project Alpha › Started", "ts": _at("22:40"),
             "history_id": "start-pt"}]
    with playwright.sync_playwright() as pw, card_room(pw, engine, "dark", 390, 844, coarse=True, rows=rows, state=state) as room:
        page = room["page"]
        page.locator('#chat-messages > .chat-live-card[data-task-id="pt"][data-portal="1"]').wait_for()
        _settle(page)
        portal = page.evaluate("""() => { const card = document.querySelector('#chat-messages > .chat-live-card[data-task-id="pt"]');
            const meta = card.querySelector(':scope > .chat-live-foot > .chat-live-meta');
            const row = card.querySelector(':scope > .chat-live-foot > .chat-live-foot-end');
            const line = card.querySelector(':scope > .chat-live-summary-button [data-live-activity]');
            const lh = parseFloat(getComputedStyle(line).lineHeight);
            return {leads: row.firstElementChild?.classList.contains('chat-live-bound-pointer'),
                under: row.getBoundingClientRect().top >= meta.getBoundingClientRect().bottom - 1, meta: meta.textContent,
                when: card.querySelector('[data-live-when]').hidden, doors: getComputedStyle(card.querySelector('[data-live-review-summary]')).display,
                group: getComputedStyle(card.querySelector('.chat-live-doors')).display,
                status: card.querySelector('.chat-live-summary-main').getBoundingClientRect().width,
                chip: card.querySelector('[data-live-phase]').getBoundingClientRect().width,
                details: getComputedStyle(card.querySelector('[data-live-disclosure]')).display,
                lines: Math.round(line.getBoundingClientRect().height / lh), cut: line.textContent.endsWith('…'),
                buttons: [...row.querySelectorAll('.chat-live-actions > *')].map((b) => b.textContent.trim())}; }""")
        assert portal["leads"] and portal["under"] and portal["buttons"] == ["Stop…"], portal
        assert "updated 22:44" in portal["meta"] and portal["when"] and portal["doors"] == "none", portal
        assert portal["details"] == "none" and portal["group"] == "none" and portal["lines"] <= 2 and portal["cut"], portal
        assert abs(portal["status"] - portal["chip"]) <= 1, portal  # no door to make room for: the status keeps its chip's box
        shot = _evidence(f"portal-{engine}-dark-390.png")
        if shot:
            page.locator('#chat-messages > .chat-live-card[data-task-id="pt"]').screenshot(path=shot)


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_a_root_card_growing_above_the_reader_keeps_the_reading_position(engine):
    """A root's whole line grows (a longer narration lands) while the reader reads below it: the passage under the
    reader's eyes stays where it was."""
    playwright = _skip_without_smoke()
    rows = [_say("grow-root", "Short start.", _at("21:00"), suggested_name="Card above the reader")[1]]
    for index in range(36):
        rows.append({"chat_id": 1, "role": "user" if index % 2 == 0 else "assistant", "ts": _at(f"21:{index + 1:02d}"),
                     "text": f"Message {index}: " + "a passage long enough to take two lines of the column. " * 2,
                     "history_id": f"h-{index}"})
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, rows=rows) as room:
        page = room["page"]
        page.locator('#chat-messages > .chat-live-card[data-task-id="grow-root"]').wait_for(state="attached")
        _settle(page)
        anchor = page.locator("#chat-messages .chat-bubble", has_text="Message 18:").first
        anchor.evaluate("el => el.scrollIntoView({block: 'start'})")
        anchor.hover()
        page.mouse.wheel(0, -40)  # the reader's own gesture: off the live edge, reading
        _settle(page)
        before = anchor.evaluate("el => el.getBoundingClientRect().top")
        card_bottom = page.evaluate("""() => document.querySelector('#chat-messages > .chat-live-card[data-task-id="grow-root"]')
            .getBoundingClientRect().bottom""")
        assert card_bottom < 0, "the card is above the reader"
        grown = "A longer narration: " + "the whole line wraps and grows the card above. " * 4  # under the preview bound
        room["emit"]([_say("grow-root", grown, _at("21:40"))])
        page.wait_for_function("""text => document.querySelector('#chat-messages > .chat-live-card[data-task-id="grow-root"] [data-live-activity]')
            ?.textContent === text""", arg=grown.strip())
        _settle(page)
        after = anchor.evaluate("el => el.getBoundingClientRect().top")
        assert abs(after - before) <= 1, (before, after)
        height = page.evaluate("""() => document.querySelector('#chat-messages > .chat-live-card[data-task-id="grow-root"] [data-live-activity]')
            .getBoundingClientRect().height""")
        assert height > 40, height  # it really grew by lines, unclamped


# Each door as [says open (`aria-expanded`), chevron turned]: a root's two doors and its first child's Details.
DOORS = """id => { const card = document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]`);
    const door = (owner, sel) => { const el = owner.querySelector(`:scope > .chat-live-summary-button ${sel}`);
        const turn = getComputedStyle(el.querySelector('.chat-live-chevron')).transform;
        return [el.getAttribute('aria-expanded') === 'true', turn !== 'none' && new DOMMatrix(turn).a < 0]; };
    return {reviews: door(card, '[data-live-review-summary]'), details: door(card, '[data-live-disclosure]'),
        kid: door(card.querySelector(':scope > .chat-subagents > .chat-live-card.subagent'), '[data-live-disclosure]')}; }"""


# A chevron turns by a 0.18s CSS transition; a fixed wait can end mid-turn on a loaded runner (WebKit, run
# 44786693905). Wait for the turns themselves: getAnimations() flushes style, so a turn not yet started is included.
CHEVRONS_STILL = """() => Promise.all([...document.querySelectorAll('#chat-messages .chat-live-chevron')]
    .flatMap(el => el.getAnimations()).map(a => a.finished.catch(() => null))).then(() => true)"""


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_each_door_chevron_says_its_own_door_in_every_state(engine):
    """Reviews and Details open independently, so each chevron turns with its own door's `aria-expanded` alone, whichever
    door opened first; a child's Details, read in its parent's place, keeps its own state whatever its parent's is."""
    playwright = _skip_without_smoke()
    state = {"supervisor_ready": True, "active_chat_activities_complete": True, "active_chat_activities": CENSUS[-1:]}
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](WORK)
        _settle(page)
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]')
        reviews = card.locator(":scope > .chat-live-summary-button [data-live-review-summary]")
        details = card.locator(":scope > .chat-live-summary-button [data-live-disclosure]")
        kid = card.locator(":scope > .chat-subagents > .chat-live-card.subagent").first.locator(
            ":scope > .chat-live-summary-button [data-live-disclosure]")
        for door, reviews_open, details_open, kid_open in (
                (None, False, False, False), (details, False, True, False), (kid, False, True, True), (kid, False, True, False),
                (reviews, True, True, False), (details, True, False, False), (reviews, False, False, False)):
            if door is kid:
                _pick(page, "w-kid-7c2e")  # the first child
            elif door:
                read_root(card)
            if door:
                door.click()
                _settle(page)
                page.evaluate(CHEVRONS_STILL)
            facts, reads = page.evaluate(DOORS, "w-root"), card.get_attribute("data-reading-helper")
            want = {"kid": [kid_open] * 2} if reads else {"reviews": [reviews_open] * 2, "details": [details_open] * 2}
            assert {door: facts[door] for door in want} == want, facts   # the doors of the card that shows
            if details_open and not reviews_open and not kid_open:
                shot = _evidence(f"doors-details-open-reviews-closed-{engine}-light-1100.png")
                if shot:
                    card.screenshot(path=shot)



# A line inside the card that unfolds in place: the card's word with the card's chevron after it, at the inline end in either
# direction, turned by the line's own state alone and still under reduced motion (the owner's choice of 27.11.2026, #4373
# item 9). The reasoning row holds the whole thought behind its preview, so it unfolds in place.
THINKING = ("Сверяю остатки трёх складов по одной выборке, затем пересчитываю итог и длинные названия позиций. " * 6).strip()
LINE_DOOR = """id => { const card = document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]`);
    const toggle = [...card.querySelectorAll(':scope > .chat-live-timeline [data-live-line-toggle]')]
        .find((el) => el.querySelector('.chat-live-line-title')?.textContent.trim() === 'Thinking');
    if (!toggle) return null;
    const label = toggle.querySelector('.chat-live-line-expand-label'), chevron = label.querySelector(':scope > .chat-live-chevron');
    const words = document.createRange();
    words.selectNodeContents(label.firstChild);
    const w = words.getBoundingClientRect(), c = chevron?.getBoundingClientRect(), turn = chevron && getComputedStyle(chevron).transform;
    return {text: label.textContent.trim(), open: toggle.getAttribute('aria-expanded') === 'true',
        after: c ? (getComputedStyle(label).direction === 'rtl' ? c.right <= w.left + 0.5 : c.left >= w.right - 0.5) : null,
        turned: Boolean(turn && turn !== 'none' && new DOMMatrix(turn).a < 0),
        motion: chevron ? getComputedStyle(chevron).transitionDuration : null}; }"""
# The turn of the card's own Details chevron, whatever the shared speed is: the line's chevron turns as it does.
CARD_TURN = """id => getComputedStyle(document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]
    > .chat-live-summary-button [data-live-disclosure] > .chat-live-chevron`)).transitionDuration"""


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_a_line_unfolds_under_the_cards_details_and_chevron(engine):
    """A line's local unfold says Details with the card's chevron after the word, in both directions; its chevron turns
    as the card's does, with the line alone, open and closed again, by pointer or by Enter and Space, while the card's own
    Details keeps the card's state; under reduced motion both chevrons turn without moving."""
    playwright = _skip_without_smoke()
    state = {"supervisor_ready": True, "active_chat_activities_complete": True, "active_chat_activities": CENSUS[-1:]}
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](WORK + [_say("w-root", THINKING, _at("22:48:30"), reasoning=True)])
        _settle(page)
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]')
        card.locator(":scope > .chat-live-summary-button [data-live-disclosure]").click()
        _settle(page)
        page.evaluate(CHEVRONS_STILL)
        turn = page.evaluate(CARD_TURN, "w-root")
        assert turn not in ("", "0s"), turn
        closed = page.evaluate(LINE_DOOR, "w-root")
        assert closed == {"text": "Details", "open": False, "after": True, "turned": False, "motion": turn}, closed
        line = card.locator(":scope > .chat-live-timeline [data-live-line-toggle]").filter(has_text="Thinking")

        def press(act):
            act()
            _settle(page)
            page.evaluate(CHEVRONS_STILL)
            return page.evaluate(LINE_DOOR, "w-root")

        opened = press(line.click)
        assert opened == {"text": "Details", "open": True, "after": True, "turned": True, "motion": turn}, opened
        assert page.evaluate(DOORS, "w-root")["details"] == [True, True], "the card's Details keeps the card's own state"
        shot = _evidence(f"line-details-open-{engine}-light-1100.png")
        if shot:
            card.screenshot(path=shot)
        assert press(line.click) == closed, "pressed again it closes, its chevron back"
        line.focus()
        assert press(lambda: page.keyboard.press("Enter")) == opened, "Enter opens it"
        assert press(lambda: page.keyboard.press("Space")) == closed, "Space closes it"
        assert line.evaluate("el => el === document.activeElement"), "focus stays on the line"
        page.evaluate("() => { document.documentElement.dir = 'rtl'; }")
        _settle(page)
        assert page.evaluate(LINE_DOOR, "w-root")["after"] is True, "right to left, the chevron still follows the word"
        page.emulate_media(reduced_motion="reduce")
        _settle(page)
        assert (page.evaluate(LINE_DOOR, "w-root")["motion"], page.evaluate(CARD_TURN, "w-root")) == ("0s", "0s"), \
            "reduced motion: the line's chevron and the card's turn without moving"

# The open line's arrow and what is drawn behind it, each composited down to the page as the eye sees them: the tray, the
# card and the page under it (review W4).
LINE_ARROW_INK = """id => { const card = document.querySelector(`#chat-messages > .chat-live-card[data-task-id="${id}"]`);
    const toggle = [...card.querySelectorAll(':scope > .chat-live-timeline [data-live-line-toggle]')]
        .find((el) => el.querySelector('.chat-live-line-title')?.textContent.trim() === 'Thinking');
    const arrow = toggle.querySelector('.chat-live-line-expand-label > .chat-live-chevron');
    const rgba = (color) => { const n = color.match(/[\\d.]+/g).map(Number); return [n[0], n[1], n[2], n.length > 3 ? n[3] : 1]; };
    const over = (top, under) => [0, 1, 2].map((i) => top[i] * top[3] + under[i] * (1 - top[3])).concat(1);
    const layers = [];
    for (let node = arrow.parentElement; node; node = node.parentElement) layers.push(rgba(getComputedStyle(node).backgroundColor));
    const fill = layers.reverse().reduce((under, layer) => over(layer, under), [255, 255, 255, 1]);
    const css = (c) => `rgb(${c.slice(0, 3).map((v) => v.toFixed(3)).join(', ')})`;
    return {open: toggle.getAttribute('aria-expanded') === 'true', ink: css(over(rgba(getComputedStyle(arrow).color), fill)),
        fill: css(fill)}; }"""


@pytest.mark.parametrize("engine,theme", [(engine, theme) for engine in ("webkit", "chromium") for theme in ("light", "dark")])
def test_an_open_lines_arrow_reads_on_its_tray(engine, theme):
    """The open line's arrow alone says it is open, beside the same word: it reads at 4.5:1 or more on the open line's
    tray in either theme (the word's secondary ink, not the card's quiet chevron ink)."""
    playwright = _skip_without_smoke()
    state = {"supervisor_ready": True, "active_chat_activities_complete": True, "active_chat_activities": CENSUS[-1:]}
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, 1100, 750, state=state) as room:
        page = room["page"]
        room["emit"](WORK + [_say("w-root", THINKING, _at("22:48:30"), reasoning=True)])
        _settle(page)
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]')
        card.locator(":scope > .chat-live-summary-button [data-live-disclosure]").click()
        card.locator(":scope > .chat-live-timeline [data-live-line-toggle]").filter(has_text="Thinking").click()
        _settle(page)
        seen = page.evaluate(LINE_ARROW_INK, "w-root")
        ratio = _contrast(seen["ink"], seen["fill"])
        assert seen["open"] and ratio is not None and ratio >= 4.5, (theme, seen, ratio)


# A child's saved report, capped on the wire: its line reads the rest on demand (Show full) and keeps what it read.
REPORT = "REPORT_HEAD\n" + "The saved report reconciles the three weekly stock counts.\n" * 110 + "REPORT_TAIL"
REPORT_TRACE = "Checked the dated records.\n" * 180 + "TRACE_TAIL"
REPORT_DETAIL = {"type": "send_message", "is_progress": True, "chat_id": 7, "task_id": "child-1", "delegation_role": "subagent",
                 "parent_task_id": "root-1", "root_task_id": "root-1", "subagent_task_id": "child-1", "subagent_role": "",
                 "subagent_event": "completed", "status": "completed", "result": REPORT, "trace_summary": REPORT_TRACE,
                 "ts": _at("22:40")}
REPORT_ROWS = [{"chat_id": 7, "role": "system", "is_progress": True, "content": "Reconciling the report.", "narration": True,
                "ts": _at("22:30"), "task_id": "root-1"},
               {**REPORT_DETAIL, "role": "system", "content": "", "text": "", "result": REPORT[:4000], "result_truncated": True,
                "trace_summary": REPORT_TRACE[:4000], "trace_summary_truncated": True}]


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_a_line_closed_while_its_report_is_read_says_details_once_read(engine):
    """Show full opens the line and reads the capped report; closed before the read answers, the line still owes it.
    Once the answer is in, the closed line says Details with its chevron at once, before any press, and opens from what
    was read without a second read (the owner's choice of 27.11.2026, #4373 item 9)."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 900, 650, chat_id=7, rows=REPORT_ROWS,
                                                       details={"child-1": REPORT_DETAIL}) as room:
        page = room["page"]
        _pick(page, "child-1")
        card = page.locator('.chat-live-card[data-task-id="child-1"]')
        card.locator(":scope > .chat-live-summary-button [data-live-disclosure]").click()
        owed = card.locator(":scope > .chat-live-timeline [data-live-line-toggle]").filter(has_text="Show full").first
        owed.wait_for()
        row = card.locator(f'[data-live-line-toggle={json.dumps(owed.get_attribute("data-live-line-toggle"))}]')
        label = row.locator(".chat-live-line-expand-label")
        room["hold"].add("child-1")
        row.click()
        _settle(page)
        assert len(room["held"]) == 1, "the press opens the line and reads its report"
        row.click()
        _settle(page)
        assert (row.get_attribute("aria-expanded"), label.inner_text()) == ("false", "Show full"), "closed while reading"
        route, data = room["held"].pop()
        with page.expect_response(lambda response: "/api/tasks/child-1" in response.url):
            route.fulfill(content_type="application/json", body=json.dumps(data))
        _settle(page)
        assert label.inner_text() == "Details" and label.locator(".chat-live-chevron").count() == 1, label.inner_html()
        row.click()
        _settle(page)
        assert "REPORT_TAIL" in card.locator(":scope > .chat-live-timeline").inner_text()
        assert not room["held"], "opened from what was read, with no second read"


# A translated install, its memory held in the page (no read of the gateway): the card's word and its line's are the
# install's, as the overlay never walks the card.
FRENCH = """async () => { const i18n = await import('/static/modules/i18n.js'); i18n.setMissTransport(() => Promise.resolve(null));
    i18n.applyPayload({language: 'fr', english: false, entries: {'code:chat.live.details': {text: 'Détails'},
        'code:chat.live.show_full': {text: 'Tout afficher'}}}); }"""


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_a_translated_install_says_its_own_details_on_the_card_and_its_lines(engine):
    """With a translation installed, the card's Details and a line's Details read the same translated word, the line's
    with the card's chevron after it (review W3)."""
    playwright = _skip_without_smoke()
    state = {"supervisor_ready": True, "active_chat_activities_complete": True, "active_chat_activities": CENSUS[-1:]}
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, state=state) as room:
        page = room["page"]
        page.evaluate(FRENCH)
        room["emit"](WORK + [_say("w-root", THINKING, _at("22:48:30"), reasoning=True)])
        _settle(page)
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]')
        card.locator(":scope > .chat-live-summary-button [data-live-disclosure]").click()
        _settle(page)
        line = card.locator(":scope > .chat-live-timeline [data-live-line-toggle]").filter(has_text="Thinking")
        words = [card.locator(":scope > .chat-live-summary-button [data-live-toggle]").inner_text(),
                 line.locator(".chat-live-line-expand-label").inner_text()]
        assert words == ["Détails", "Détails"], words
        assert line.locator(".chat-live-line-expand-label > .chat-live-chevron").count() == 1


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_a_dictionary_that_arrives_later_resays_the_mounted_cards_words(engine):
    """A card already open in English says its Details and its line's in the install's language as soon as a dictionary
    arrives, before any press; a line whose report still waits says its Show full there too (review W10)."""
    playwright = _skip_without_smoke()
    state = {"supervisor_ready": True, "active_chat_activities_complete": True, "active_chat_activities": CENSUS[-1:]}
    with playwright.sync_playwright() as pw:
        with card_room(pw, engine, "light", 1100, 750, state=state) as room:
            page = room["page"]
            room["emit"](WORK + [_say("w-root", THINKING, _at("22:48:30"), reasoning=True)])
            _settle(page)
            card = page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]')
            card.locator(":scope > .chat-live-summary-button [data-live-disclosure]").click()
            _settle(page)
            line = card.locator(":scope > .chat-live-timeline [data-live-line-toggle]").filter(has_text="Thinking")
            words = lambda: [card.locator(":scope > .chat-live-summary-button [data-live-toggle]").inner_text(),  # noqa: E731
                             line.locator(".chat-live-line-expand-label").inner_text()]
            assert words() == ["Details", "Details"], words()
            page.evaluate(FRENCH)
            _settle(page)
            assert words() == ["Détails", "Détails"], words()
            assert line.locator(".chat-live-line-expand-label > .chat-live-chevron").count() == 1
        with card_room(pw, engine, "light", 900, 650, chat_id=7, rows=REPORT_ROWS, details={"child-1": REPORT_DETAIL}) as room:
            page = room["page"]
            _pick(page, "child-1")
            card = page.locator('.chat-live-card[data-task-id="child-1"]')
            card.locator(":scope > .chat-live-summary-button [data-live-disclosure]").click()
            owed = card.locator(":scope > .chat-live-timeline [data-live-line-toggle]").filter(has_text="Show full").first
            owed.wait_for()
            key = owed.get_attribute("data-live-line-toggle")
            page.evaluate(FRENCH)
            _settle(page)
            label = card.locator(f'[data-live-line-toggle={json.dumps(key)}] .chat-live-line-expand-label')
            assert label.inner_text() == "Tout afficher", label.inner_text()


# A Swarm root's stored detail in the host's receipt facts. Details reads it, the way the line reaches a card.
SWARM = {"status": "failed", "metadata": {"subagents_mode": "swarm"}, "swarm_efficiency": {"subagent_count": 2}}
SWARM_SHORT = "Swarm · 2 subagents requested"
SWARM_LONG_TEXT = "Swarm · 12 subagents requested · 3 models · $12.34 known + 3 not final · 2 subscription sessions"


def _running_swarm(requested):
    """The provisional receipt knows the requests, but has no recorded helper start times."""
    from ouroboros.swarm_receipt import fold_tree

    helpers = ["w-kid-7c2e", "w-kid-9b41", *(f"other-{i}" for i in range(requested - 2))]
    actors = [{"id": "task:w-root", "kind": "supervisor", "task_id": "w-root", "start": _at("22:46")}]
    actors.extend({"id": f"task:{kid}", "kind": "task", "task_id": kid, "parent_task_id": "w-root"} for kid in helpers)
    usage = [] if requested == 2 else [
        {"attempt_id": "a1", "task_id": "w-root", "model": "model-bravo-5.5", "cost_usd": 12.34, "cost_final": True},
        {"attempt_id": "a2", "task_id": "w-root", "model": "model-bravo-5.5"},
        {"attempt_id": "a3", "task_id": helpers[0], "model": "model-charlie-5.5", "kind": "subscription_session"},
        {"attempt_id": "a4", "task_id": helpers[1], "model": "model-delta", "kind": "subscription_session"}]
    receipt = fold_tree("w-root", actors, usage=usage, coverage={"tree": "unknown", "usage": "unknown"})
    return {"task_id": "w-root", "status": "running", "metadata": {"subagents_mode": "swarm"}, "swarm_receipt": receipt}


# Measure geometry after the door's transform has stopped, then judge its endpoint separately (#4733).
CHEVRON = ':scope > .chat-live-chevron'
DOOR = f"""([door, originalChevron, selector]) => {{ const chevron = door.querySelector('{CHEVRON}');
    const transform = chevron ? getComputedStyle(chevron).transform : null;
    const matrix = transform && new DOMMatrix(transform === 'none' ? undefined : transform);
    const card = door.closest('.chat-live-card'), details = card?.querySelector(':scope > .chat-live-details');
    const rotated = matrix?.is2D && Math.abs(matrix.a + 1) < 0.002 && Math.abs(matrix.d + 1) < 0.002
        && [matrix.b, matrix.c, matrix.e, matrix.f].every(n => Math.abs(n) < 0.002);
    return {{open: door.getAttribute('aria-expanded'), connected: door.isConnected, hasCard: Boolean(card),
        sameDoor: document.querySelector(selector) === door, sameChevron: chevron === originalChevron,
        rotated, straight: matrix?.isIdentity,
        expanded: card?.dataset.expanded === '1', detailsShown: Boolean(details?.getClientRects().length),
        transform, turns: chevron?.getAnimations().filter(a => a.transitionProperty === 'transform'
            && (a.pending || a.playState === 'running')).length}}; }}"""
DOOR_RESTS = f"""([door, chevron, selector, open]) => {{ const d = ({DOOR})([door, chevron, selector]);
    if (!d.connected || !d.sameDoor || !d.sameChevron) return 'replaced';
    return d.open === open && d.turns === 0 && 'rest'; }}"""


@contextmanager
def _receipt_evidence(label):
    report = {}
    try:
        yield report, _evidence(f"{label}.png", selected=True)
    finally:
        if path := _evidence(f"{label}.json", selected=True):
            Path(path).write_text(json.dumps(report, indent=1), encoding="utf-8")


def _read_receipt(room, task_id, report):
    """Read the foot of the same Details door after it genuinely opened and then turned back."""
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import expect

    page = room["page"]
    card = f'.chat-live-card[data-task-id="{task_id}"]'
    sel = f'{card} > .chat-live-summary-button [data-live-disclosure]'
    door = page.locator(sel).element_handle()
    chevron = door.query_selector(CHEVRON)
    seen = report[task_id] = {"hasChevron": chevron is not None}
    assert chevron is not None, f"{task_id}: Details has no chevron of its own"
    watched = [door, chevron, sel]
    for open_, state in ((True, "open"), (False, "closed")):
        try:
            door.click(timeout=10_000)
            rest = page.wait_for_function(DOOR_RESTS, arg=[*watched, str(open_).lower()], timeout=10_000).json_value()
        except PlaywrightError as error:
            seen[state] = {"error": str(error)}
            try:
                seen[state]["last"] = page.evaluate(DOOR, watched)
            except PlaywrightError:
                seen[state]["last"] = None  # the page itself went away; keep the input/wait error
            raise AssertionError(f"{task_id}: Details never stood {state} with its chevron at rest: {seen[state]}") from error
        facts = seen[state] = {"wait": rest, **page.evaluate(DOOR, watched)}
        assert rest == "rest" and facts["connected"] and facts["sameDoor"] and facts["sameChevron"], \
            f"{task_id}: the Details door or chevron was replaced while going {state}: {facts}"
        assert facts["rotated" if open_ else "straight"], f"{task_id}: Details {state} at rest, wrong chevron position: {facts}"
        assert facts["turns"] == 0 and facts["open"] == str(open_).lower(), facts
        assert facts["expanded"] is open_ and facts["detailsShown"] is open_, \
            f"{task_id}: Details {state} but the card did not follow: {facts}"
        if open_:
            expect(page.locator(f'{card} > .chat-live-foot > .chat-live-swarm-receipt')).to_be_visible()
    return room["facts"](task_id)


def _assert_receipt_line(facts, text):
    """The receipt stands first in the foot on a full-width line of its own; no fact and no command shares that line."""
    receipt = facts["receipt"]
    assert receipt and facts["receiptFirst"] and facts["receiptText"] == text, facts
    assert abs(receipt["w"] - facts["footWidth"]) <= 1, facts
    assert all(other["t"] >= receipt["b"] for other in ([facts["metaBox"]] if facts["meta"] else []) + facts["buttons"]), facts


@pytest.mark.parametrize("engine,theme,width,height,coarse,requested,text", [
    ("webkit", "light", 1100, 750, False, 2, SWARM_SHORT), ("chromium", "light", 1100, 750, False, 2, SWARM_SHORT),
    ("webkit", "dark", 1100, 750, False, 12, SWARM_LONG_TEXT), ("webkit", "dark", 390, 844, True, 12, SWARM_LONG_TEXT),
    ("chromium", "light", 390, 844, True, 2, SWARM_SHORT),
], ids=["webkit-light-1100-short", "chromium-light-1100-short", "webkit-dark-1100-long", "webkit-dark-390-long", "chromium-light-390-short"])
def test_a_swarm_receipt_stands_on_its_own_line_above_the_foot_band(engine, theme, width, height, coarse, requested, text):
    """A short receipt never joins the facts' row: it stays its own line, first in the foot, a long one wrapping inside
    that line, and the facts and commands keep their one band under it."""
    playwright = _skip_without_smoke()
    state = {"supervisor_ready": True, "active_chat_activities_complete": True, "active_chat_activities": CENSUS[-1:]}
    # The host's queue facts for this managed work. Its shown name alone names no Project: the server's rule offers Turn
    # into project once they hold the owner's saved message it answers (project_placement.convertible_to_project).
    named = {"suggested_name": WORK_TITLE}
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, width, height, coarse=coarse, state=state,
                                                        raw={"w-root": named},
                                                        details={"w-root": _running_swarm(requested)}) as room:
        room["emit"](WORK)
        _settle(room["page"])
        unasked = room["facts"]("w-root")
        room["raw"]["w-root"] = {**named, **ASKED["w-root"]}
        snapshot = with_work_fields(room["state"], room["raw"])
        work, = snapshot["works"]
        assert work["confirmed"] and work["convertible_to_project"], work
        assert {"action": "stop", "target": "w-root", "scope": "cascade"} in work["controls"], work
        room["page"].evaluate("giveState", snapshot)
        _settle(room["page"])
        label = f"swarm-{engine}-{theme}-{width}-{'long' if requested == 12 else 'short'}"
        with _receipt_evidence(label) as (report, shot):
            facts = _read_receipt(room, "w-root", report)
            report["geometry"] = {key: facts[key] for key in (
                "chevronBox", "detailsBox", "contentRight", "footWidth", "footBox", "buttons", "metaBox", "beside")}
        _assert_b_root(facts, clock="updated 22:47", reviews="Reviews 2", buttons=(TEAM_2, "Turn into project", "Stop…"))
        _assert_receipt_line(facts, text)
        if width > 600:  # its words flow around its open fork; the band, under both or beside it, keeps its parts apart
            button, meta = facts["buttons"][0], facts["metaBox"]
            apart = button["t"] >= meta["b"] - 1 if facts["footBeside"] else (
                button["l"] >= meta["r"] and facts["buttons"][-1]["r"] >= facts["contentRight"] - 1)
            assert facts["beside"] and apart, facts
        if shot:
            room["page"].locator('#chat-messages > .chat-live-card[data-task-id="w-root"]').screenshot(path=shot)
        expected_unasked = [button["name"] for button in facts["buttons"]]
        expected_unasked.remove("Turn into project")
        assert [button["name"] for button in unasked["buttons"]] == expected_unasked, unasked


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_a_receipt_alone_keeps_its_foot_and_takes_one_line(engine):
    """A foot holding only a receipt stands: its `:has()` re-matches when the line lands late, WebKit too. The card closes
    16px under that band, with no empty facts line under it and no second inset on the summary above it."""
    playwright = _skip_without_smoke()
    rows = [_ended("sw-bare", _at("22:41")), _ended("sw-meta", _at("22:42"), **UNKNOWN)]
    details = {task_id: {"task_id": task_id, **SWARM} for task_id in ("sw-bare", "sw-meta")}
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, rows=rows, details=details, chat_id=7) as room, \
            _receipt_evidence(f"swarm-receipt-alone-{engine}-light-1100") as (report, shot):
        page = room["page"]
        page.wait_for_function("() => document.querySelectorAll('.chat-live-card[data-finished=\"1\"]').length >= 2")
        _settle(page)
        bare = report["footBefore"] = page.evaluate(FOOT, "sw-bare")
        assert not bare["shown"] and abs(bare["inset"] - 16) <= 1.5, bare  # nothing to say yet: no foot
        facts, bare = _read_receipt(room, "sw-bare", report), page.evaluate(FOOT, "sw-bare")
        report["footAfter"] = bare
        assert bare["shown"] and abs(bare["inset"] - 16) <= 1.5, bare
        _assert_receipt_line(facts, SWARM_SHORT)
        assert facts["metaBox"] is None and not facts["buttons"], facts  # the empty facts take no line of their own
        above = max(box["b"] for box in (facts["chipBox"], facts["titleBox"], facts["lineBox"]) if box)
        assert 10 <= facts["footBox"]["t"] - above <= 14 and facts["footBox"]["h"] <= 28 + 16 + 1, facts
        with_meta = _read_receipt(room, "sw-meta", report)
        _assert_receipt_line(with_meta, SWARM_SHORT)
        assert with_meta["meta"] == "Cost unknown" and with_meta["metaBox"]["t"] >= with_meta["receipt"]["b"], with_meta
        if shot:
            page.screenshot(path=shot)


# Past the 240-character preview, with Markdown the line's projection removes and a tail only whole text keeps.
LONG = ("**Reading** the `ledger` rows\n\n" + "Comparing every saved row with the ledger, one source at a time. " * 6
        + "UNIQUE_ROOT_TAIL")
LONG_WHOLE = "Reading the ledger rows " + "Comparing every saved row with the ledger, one source at a time. " * 6 + "UNIQUE_ROOT_TAIL"
LONG_TEXT = """id => { const card = document.querySelector(`.chat-live-card[data-task-id="${id}"]`);
    const get = (sel) => card.querySelector(`:scope > .chat-live-summary-button ${sel}`);
    const lines = (el) => Math.round(el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).lineHeight));
    const title = get('[data-live-title]'), line = get('[data-live-activity]');
    return {title: title.textContent, line: line.textContent, lineLines: line.textContent ? lines(line) : 0,
        titleCut: title.scrollHeight > title.clientHeight + 1, lineCut: line.scrollHeight > line.clientHeight + 1}; }"""


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_long_root_title_and_line_are_whole_live_and_after_reload(engine):
    """An ordinary root's chosen title (an unnamed root: its newest authored words) and its latest authored line (a
    named root) stay whole past the 240-character preview, live and read back after a reload; a child keeps one fitted
    line of its bounded preview and a Main portal its two lines cut on a word."""
    playwright = _skip_without_smoke()
    assert len(LONG_WHOLE) > 380
    frames = [_say("long-unnamed", LONG, _at("22:50")), _say("long-named", LONG, _at("22:51"), suggested_name="Data Analysis"),
              ("chat", {"chat_id": 1, "task_id": "long-kid", "subagent_task_id": "long-kid", "parent_task_id": "long-named",
                        "root_task_id": "long-named", "delegation_role": "subagent", "subagent_event": "running",
                        "subagent_role": "Reader", "role": "assistant", "is_progress": True, "narration": True,
                        "content": LONG, "text": LONG, "ts": _at("22:52")})]
    state = {"supervisor_ready": True, "active_chat_activities_complete": True, "task_bindings": {"long-portal": {"project_id": "alpha"}},
             "projects": [{"id": "alpha", "name": "Project Alpha", "chat_id": 7}],
             "active_chat_activities": [{"activity_id": "long-portal", "project_id": "alpha", "project_name": "Project Alpha",
                                         "chat_id": 7, "kind": "managed_task", "phase": "working", "started_at": _epoch("22:40"),
                                         "last_line": LONG_WHOLE, "last_line_at": _at("22:44"), "tool_calls": 3}]}
    portal_row = {"chat_id": 1, "role": "system", "system_type": "project_started", "task_id": "long-portal", "project_id": "alpha",
                  "project_name": "Project Alpha", "task_name": "Long portal", "text": "Project Alpha › Started",
                  "ts": _at("22:40"), "history_id": "start-long-portal"}

    def check(room, when):
        page = room["page"]
        unnamed, named = page.evaluate(LONG_TEXT, "long-unnamed"), page.evaluate(LONG_TEXT, "long-named")
        assert unnamed["title"] == LONG_WHOLE and not unnamed["titleCut"] and unnamed["line"] == "", (when, unnamed)
        assert named["title"] == "Data Analysis" and named["line"] == LONG_WHOLE and not named["lineCut"], (when, named)
        assert named["lineLines"] >= 3, (when, named)
        portal = page.evaluate(LONG_TEXT, "long-portal")
        assert portal["lineLines"] <= 2 and portal["line"].endswith("…") and "UNIQUE_ROOT_TAIL" not in portal["line"], (when, portal)

    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, rows=[portal_row], state=state) as room:
        page = room["page"]
        page.locator('#chat-messages > .chat-live-card[data-task-id="long-portal"][data-portal="1"]').wait_for()
        room["emit"](frames)
        _settle(page)
        check(room, "live")
        _pick(page, "long-kid")
        # Read in its root's place, a helper's line is as whole as a root's, its own cut to a card's words apart.
        kid = page.evaluate(LONG_TEXT, "long-kid")
        assert kid["lineLines"] >= 2 and not kid["lineCut"] and "UNIQUE_ROOT_TAIL" not in kid["line"], kid
        shot = _evidence(f"long-text-live-{engine}-light-1100.png")
        if shot:
            page.screenshot(path=shot, full_page=True)
        room["rows"][:] = [portal_row] + [dict(row, history_id=f"long-{index}") for index, (channel, row) in enumerate(frames[:2])]
        room["load"]()
        page.locator('#chat-messages > .chat-live-card[data-task-id="long-named"]').wait_for()
        _settle(page)
        check(room, "reload")


# A Swarm root that tried no helper, in the fields the host's receipt holds (ouroboros/swarm_receipt_sources.py).
SOLO_ROOT = {"id": "task:sw-solo", "task_id": "sw-solo", "kind": "supervisor", "start": _at("22:40")}
SOLO_COST = {"known_final_usd": 0.12, "unknown_attempts": 0, "attempts": [{"attempt_id": "a1", "task_id": "sw-solo", "model": "model-alpha"}]}
SOLO_RECEIPT = {"root_task_id": "sw-solo", "state": "closed", "coverage": {"tree": "complete", "gaps": []}, "refused_starts": [],
                "actor_intervals": [SOLO_ROOT], "cost": SOLO_COST}
SOLO_NONE = {"intent_source": "swarm", "planned": None, "observed_started": 0, "status": "no_fanout_observed"}
SOLO_BASE = {"task_id": "sw-solo", "status": "failed", "metadata": {"subagents_mode": "swarm"}}


@pytest.mark.parametrize("engine,theme,width,height,coarse", [
    ("webkit", "light", 1100, 750, False), ("chromium", "light", 1100, 750, False),
    ("webkit", "dark", 390, 844, True),
], ids=["webkit-light-1100", "chromium-light-1100", "webkit-dark-390"])
def test_a_root_proven_solo_closes_its_foot_and_an_open_fact_reopens_it(engine, theme, width, height, coarse):
    """Unknown keeps a line; proof of no helper takes it away and the foot closes as if it never was; a refused start the
    record later holds brings it back. The real card, stylesheet and `:has()`, in one card's life."""
    playwright = _skip_without_smoke()
    details = {"sw-solo": {**SOLO_BASE, "swarm_receipt": {**SOLO_RECEIPT, "state": "provisional"}}}
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, width, height, coarse=coarse, rows=[_ended("sw-solo", _at("22:41"))],
                                                        details=details, chat_id=7) as room:
        page = room["page"]
        page.wait_for_function("() => document.querySelector('.chat-live-card[data-task-id=\"sw-solo\"][data-finished=\"1\"]')")
        _settle(page)
        untouched = page.evaluate(FOOT, "sw-solo")
        assert not untouched["shown"], untouched
        card = page.locator('.chat-live-card[data-task-id="sw-solo"]')
        door = page.locator('.chat-live-card[data-task-id="sw-solo"] > .chat-live-summary-button [data-live-disclosure]')
        line = page.locator('.chat-live-card[data-task-id="sw-solo"] > .chat-live-foot > .chat-live-swarm-receipt')

        def read(detail, text):
            """Details asks the host again; the card shows what this read says, without a repaint elsewhere."""
            room["details"]["sw-solo"] = detail
            if door.get_attribute("aria-expanded") == "true":
                door.click()
            door.click()
            page.wait_for_function("""([id, text]) => { const el = document.querySelector(
                `.chat-live-card[data-task-id="${id}"] > .chat-live-foot > .chat-live-swarm-receipt`);
                return text ? el?.textContent === text : !el; }""", arg=["sw-solo", text])
            door.click()
            _settle(page)

        def snap(name):
            shot = _evidence(f"swarm-transition-{engine}-{theme}-{width}-{name}.png")
            if shot:
                card.screenshot(path=shot)

        read(details["sw-solo"], "Swarm · subagents unknown · 1 model · $0.12 known")
        unknown = page.evaluate(FOOT, "sw-solo")
        assert unknown["shown"] and abs(unknown["inset"] - 16) <= 1.5, unknown
        snap("1-unknown")
        # The same tree from a receipt that never read the refusals: no proof, so the line stays rather than going.
        older = {key: value for key, value in SOLO_RECEIPT.items() if key != "refused_starts"}
        read({**SOLO_BASE, "swarm_efficiency": SOLO_NONE, "swarm_receipt": older}, "Swarm · subagents unknown · 1 model · $0.12 known")
        snap("1b-older-receipt-stays")
        read({**SOLO_BASE, "swarm_efficiency": SOLO_NONE, "swarm_receipt": SOLO_RECEIPT}, "")
        assert line.count() == 0
        proven = page.evaluate(FOOT, "sw-solo")
        assert not proven["shown"] and abs(proven["inset"] - untouched["inset"]) <= 1, (proven, untouched)
        snap("2-proven-solo")
        refused = {**SOLO_RECEIPT, "refused_starts": [{"invocation_id": "i1", "task_id": "sw-solo", "reason": "engine_refused"}]}
        read({**SOLO_BASE, "swarm_efficiency": SOLO_NONE, "swarm_receipt": refused}, "Swarm · 1 subagent start failed · 1 model · $0.12 known")
        reopened = page.evaluate(FOOT, "sw-solo")
        assert reopened["shown"] and abs(reopened["inset"] - 16) <= 1.5, reopened
        snap("3-refused-start")
        # A run that started beside a start still open: both stand, the open one never folded into the started one.
        mixed = {**SOLO_RECEIPT, "state": "provisional", "actor_intervals": [SOLO_ROOT,
            {"id": "run:r1", "task_id": "sw-solo", "kind": "delegated_run", "start": _at("22:41")},
            {"id": "invocation:i2", "task_id": "sw-solo", "kind": "delegated_start", "start": None, "state": "pending"}]}
        read({**SOLO_BASE, "swarm_efficiency": {"subagent_count": 1}, "swarm_receipt": mixed},
             "Swarm · 1 subagent started · 1 subagent start unconfirmed · 1 model · $0.12 known")
        snap("4-started-and-open")


# --- where a place's work came from: one meta line under the name, its Details rows and its Main portal ----------------
# DESIGN "Conversation activity block"; `task_origin.js` reads the host's `place_origin` (CLIENT_CONTRACT). Every place,
# account and line is invented.

ORIGIN_SEP = chr(0xA0) + chr(0xB7) + " "  # a part's own separator (task_origin.js): a no-break space, the dot, a space
ORIGIN_MATRIX = [(engine, width, height, theme) for engine in ("chromium", "webkit")
                 for width, height in ((1100, 750), (390, 844)) for theme in ("light", "dark")]


def _origin(**fields):
    return {"place_id": "github:example-org/lanternworks", "place_label": "GitHub · Lanternworks", "provider": "github",
            "actor": {"id": "4242", "label": "pike-meadow"}, "wakes": ["new_issue"], **fields}


def _born(task_id, text, **fields):
    return {"chat_id": 1, "task_id": task_id, "role": "assistant", "is_progress": True, "narration": True,
            "text": f"💬 {text}", "content": f"💬 {text}", "initiator": "consciousness", "ts": _at("22:40"), **fields}


def _born_end(task_id, **fields):
    return {"chat_id": 1, "task_id": task_id, "role": "system", "system_type": "task_summary",
            "summary_kind": "terminal_root_projection", "text": "Done", "status": "completed", "outcome_phase": "done",
            "outcome_final": True, "outcome_authority": "canonical_task_result_after_finalization",
            "initiator": "consciousness", "ts": _at("22:41"), **fields}


# The longest shapes a line must hold: a label its connector stored doubled, two matched kinds, a long account name.
LONG_ORIGIN = _origin(place_id="github:notifications", place_label="GitHub · GitHub · оповещения тестового стенда",
                      actor={"id": "99887766", "label": "a-contributor-with-a-rather-long-login"},
                      wakes=["mention", "review_requested"])
TIDEPOOL = _origin(place_id="github:example-org/tidepool", place_label="GitHub · Tidepool",
                   actor={"id": "7", "label": "tern-walker"}, wakes=["my_thread"])
DIRECT = {"place_id": "telegram:dm", "place_label": "Telegram · Direct messages", "provider": "telegram",
          "actor": {"id": "1", "label": "Rowan", "owner": True}, "wakes": ["direct_message"]}
REVIEWED = "Checked the pull request the review asked about: the tests it adds pass and one comment is left for its author."
FILED = "The export button stays disabled after an upload; I filed what I found."
ORIGIN_HISTORY = [
    _born("named", "Reading the issue and the upload code", suggested_name="Look at the export button report",
          place_origin=_origin()),
    _born_end("named", suggested_name="Look at the export button report", place_origin=_origin(), wake_summary=FILED),
    # The host's admission title is the place's label: the line must not say the place again.
    _born("titled", "Reading the thread", suggested_name="GitHub · Tidepool", place_origin=TIDEPOOL),
    _born_end("titled", suggested_name="GitHub · Tidepool", place_origin=TIDEPOOL),
    _born("long", "Reading the review request", suggested_name=REVIEWED, place_origin=LONG_ORIGIN),
    _born_end("long", suggested_name=REVIEWED, wake_summary=REVIEWED, place_origin=LONG_ORIGIN),
    # Work no place called: the card it always was.
    {"chat_id": 1, "task_id": "owner", "role": "assistant", "is_progress": True, "narration": True, "ts": _at("22:40"),
     "text": "💬 Comparing the two drafts", "content": "💬 Comparing the two drafts", "suggested_name": "Compare the two drafts"},
    {"chat_id": 1, "task_id": "owner", "role": "system", "system_type": "task_summary",
     "summary_kind": "terminal_root_projection", "text": "Done", "status": "completed", "outcome_phase": "done",
     "outcome_final": True, "outcome_authority": "canonical_task_result_after_finalization", "ts": _at("22:41"),
     "suggested_name": "Compare the two drafts"},
]

# One card's origin line beside its neighbours: words, box, type, ink over the card's own fill, and overflow.
ORIGIN_CARD = """(id) => {
    const card = document.querySelector(`.chat-live-card[data-task-id="${id}"]`);
    const part = (name) => card.querySelector(`:scope > [data-live-summary-button] .${name}`);
    const box = (node) => { if (!node || !node.getClientRects().length) return null; const r = node.getBoundingClientRect();
        return { left: r.left, right: r.right, top: r.top, bottom: r.bottom }; };
    const line = part('chat-live-origin'), title = part('chat-live-title'), activity = part('chat-live-activity');
    const style = line ? getComputedStyle(line) : null;
    return { lines: card.querySelectorAll(':scope > [data-live-summary-button] .chat-live-origin').length,
        text: line && !line.hidden ? line.textContent : '', title: title.textContent, activity: activity.textContent,
        spans: line ? [...line.children].map((span) => [span.textContent, span.hasAttribute('data-i18n-authored')]) : [],
        line: box(line), titleBox: box(title), activityBox: box(activity), card: box(card),
        size: style && style.fontSize, ink: style && style.color, fill: getComputedStyle(card).backgroundColor,
        cut: line ? line.scrollWidth - line.clientWidth : 0, wide: document.documentElement.scrollWidth - innerWidth };
}"""
# The first Details value of a card, and each row as [label, value words, [each child span's words and whether authored]].
ORIGIN_FIRST_FACT = "document.querySelector('.chat-live-card[data-task-id=\"%s\"] [data-live-facts] dd')"
ORIGIN_FACTS = """(id) => [...document.querySelectorAll(`.chat-live-card[data-task-id="${id}"] > .chat-live-details [data-live-facts] > .chat-live-fact`)]
    .map((row) => { const value = row.querySelector('dd');
        return [row.querySelector('dt').textContent, value.textContent,
            [...value.children].map((span) => [span.textContent, span.hasAttribute('data-i18n-authored')])]; })"""


def _contrast(ink, fill):
    """WCAG contrast of two computed colours; None over a translucent fill, where the screenshot is the evidence."""
    import re

    def channels(color):
        numbers = [float(value) for value in re.findall(r"[\d.]+", color)]
        return numbers[:3], (numbers[3] if len(numbers) > 3 else 1.0)

    def luminance(rgb):
        linear = [(c / 255) / 12.92 if c / 255 <= 0.03928 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    (front, _), (back, alpha) = channels(ink), channels(fill)
    if alpha < 1:
        return None
    high, low = sorted((luminance(front), luminance(back)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _open_origin_details(page, task):
    card = page.locator(f'.chat-live-card[data-task-id="{task}"]')
    card.locator(":scope > [data-live-summary-button] [data-live-toggle]").click()
    card.locator(":scope > .chat-live-details [data-live-facts]").wait_for(state="visible")
    return card


def _shoot_card(page, name, task):
    shot = _evidence(name)
    if shot:  # centred first: a card at the feed's edge is photographed under the room's floating bar
        card = page.locator(f'.chat-live-card[data-task-id="{task}"]')
        card.evaluate('el => el.scrollIntoView({ block: "center" })')
        card.screenshot(path=shot, animations="disabled")


@pytest.mark.parametrize("engine,width,height,theme", ORIGIN_MATRIX)
def test_a_place_born_card_says_the_place_what_called_it_and_who_under_its_name(engine, width, height, theme):
    """Work a place started says under its name where it came from, what called it and whose event it was, from its
    first live frame and after a reload; a name that already is the place does not repeat it; Details keep every fact
    whole and a repeated frame rebuilds none of them; turned into a Project, its Main portal keeps the line. Work no
    place started keeps the card it always was."""
    playwright = _skip_without_smoke()
    prefix = f"origin-{engine}-{width}-{theme}"
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, width, height, rows=ORIGIN_HISTORY) as room:
        page = room["page"]
        writes = []
        page.on("request", lambda request: writes.append(request.url) if request.method != "GET" else None)
        page.locator('.chat-live-card[data-task-id="long"]').wait_for()
        # A live frame of work the owner's own account called: the card names its origin from that first frame.
        room["emit"]([("chat", _born("live", "Reading your message", suggested_name="Answer the direct message",
                                     place_origin=DIRECT))])
        page.locator('.chat-live-card[data-task-id="live"] .chat-live-origin').wait_for()
        seen = {task: page.evaluate(ORIGIN_CARD, task) for task in ("named", "titled", "long", "owner", "live")}
        assert seen["named"]["text"] == ORIGIN_SEP.join(["GitHub · Lanternworks", "new issue", "pike-meadow"]), seen["named"]
        assert seen["titled"]["title"] == "GitHub · Tidepool"
        assert seen["titled"]["text"] == ORIGIN_SEP.join(["in its thread", "tern-walker"]), "the name already says the place"
        assert seen["long"]["text"] == ORIGIN_SEP.join(["GitHub · оповещения тестового стенда", "mentions it and review requested",
                                                        "a-contributor-with-a-rather-long-login"]), seen["long"]
        assert seen["live"]["text"] == ORIGIN_SEP.join(["Telegram · Direct messages", "addressed to it", "you"]), seen["live"]
        assert seen["owner"]["lines"] == 0 and seen["owner"]["text"] == "", "work no place called keeps its card"
        # What someone outside wrote carries its boundary; the reason and «you» are the host's own words.
        assert [authored for _, authored in seen["named"]["spans"]] == [True, False, True], seen["named"]["spans"]
        assert [authored for _, authored in seen["live"]["spans"]] == [True, False, False], seen["live"]["spans"]
        for task in ("named", "titled", "long", "live"):
            card = seen[task]
            assert card["lines"] == 1 and card["size"] == "12px", (task, card)
            # Under the name, on its left edge, above the latest line, inside the card, never clipped.
            assert card["line"]["top"] >= card["titleBox"]["bottom"] - 0.5, (task, card)
            assert abs(card["line"]["left"] - card["titleBox"]["left"]) <= 0.5, (task, card)
            if card["activityBox"]:
                assert card["activityBox"]["top"] >= card["line"]["bottom"] - 0.5, (task, card)
            assert card["line"]["right"] <= card["card"]["right"] + 0.5 and card["cut"] <= 0, (task, card)
            assert card["wide"] <= 0, (task, card["wide"])
            ratio = _contrast(card["ink"], card["fill"])
            assert ratio is None or ratio >= 4.5, (task, card["ink"], card["fill"], ratio)
        shot = _evidence(f"{prefix}-cards.png")
        if shot:
            page.screenshot(path=shot)
        _shoot_card(page, f"{prefix}-card-long.png", "long")
        _shoot_card(page, f"{prefix}-card-titled.png", "titled")
        # Details keep every fact whole.
        _open_origin_details(page, "named")
        rows = {label: (words, spans) for label, words, spans in page.evaluate(ORIGIN_FACTS, "named")}
        assert rows["Started by"][0] == "Consciousness", rows
        assert rows["Place"] == ("GitHub · Lanternworks", [["GitHub · Lanternworks", True]]), rows
        assert rows["What called it"] == ("New issues", []), rows
        assert rows["From"] == ("pike-meadow · 4242", [["pike-meadow", True], ["4242", True]]), rows
        # The origin rows equal their own serialization, so a repeated frame rebuilds nothing under a reader.
        live = _open_origin_details(page, "live")
        held = ORIGIN_FIRST_FACT % "live"
        page.evaluate(f"window.heldFact = {held}")
        room["emit"]([("chat", _born("live", "Writing the answer", suggested_name="Answer the direct message",
                                     place_origin=DIRECT))])
        assert page.evaluate(f"window.heldFact === {held}"), "the facts list was rebuilt"
        assert live.locator(".chat-live-origin").count() == 1
        _shoot_card(page, f"{prefix}-card-details.png", "named")
        # Turned into a Project, the same card is its Main portal and keeps saying where its work came from.
        page.evaluate("giveState", with_work_fields({
            "supervisor_ready": True, "active_chat_activities_complete": True,
            "task_bindings": {"live": {"project_id": "alpha", "chat_id": 7}},
            "projects": [{"id": "alpha", "name": "Project Alpha", "chat_id": 7}],
            "active_chat_activities": [{"activity_id": "live", "project_id": "alpha", "project_name": "Project Alpha",
                                        "chat_id": 7, "kind": "managed_task", "phase": "working", "started_at": _epoch("22:40"),
                                        "last_line": "Writing the answer", "last_line_at": _at("22:42"), "tool_calls": 3,
                                        "place_origin": DIRECT}]}))
        page.locator('.chat-live-card[data-task-id="live"][data-portal="1"]').wait_for()
        card = page.evaluate(ORIGIN_CARD, "live")
        assert card["text"] == ORIGIN_SEP.join(["Telegram · Direct messages", "addressed to it", "you"]), card
        assert card["lines"] == 1 and card["line"]["top"] >= card["titleBox"]["bottom"] - 0.5, card
        assert card["line"]["right"] <= card["card"]["right"] + 0.5 and card["cut"] <= 0 and card["wide"] <= 0, card
        _shoot_card(page, f"{prefix}-card-portal.png", "live")
        assert not writes, writes


# A memory in which the very words of the place, the service and the account below are translatable chrome.
ORIGIN_FRENCH = {"language": "fr", "english": False, "entries": {
    "code:places.heard.my_thread": {"text": "dans son fil"}, "code:places.wake.my_thread": {"text": "réponses dans ses fils"},
    "code:task.fact.place": {"text": "Lieu"}, "code:task.fact.called_by": {"text": "Ce qui l’a appelé"},
    "code:task.fact.from": {"text": "De"}, "code:task.origin.bot": {"text": "robot"},
    "Settings": {"text": "Réglages"}, "Files": {"text": "Fichiers"}, "Settings-7": {"text": "Réglages-7"}}}
ORIGIN_WORDS = {"place_id": "chat:words", "place_label": "Settings", "provider": "Files",
                "actor": {"id": "Settings-7", "label": "Settings", "bot": True}, "wakes": ["my_thread"]}


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_the_translator_leaves_a_place_an_account_and_an_id_as_written_and_translates_the_hosts_words(engine):
    """A place's label, its service and an account's name and id stay as written under any translation overlay; the
    host's words beside them (the reason, the Details labels, «robot») translate, and an unchanged origin keeps its
    Details nodes either way."""
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750) as room:
        page = room["page"]
        writes = []
        page.on("request", lambda request: writes.append(request.url) if request.method != "GET" else None)
        # The page's own translation module, with a memory and no miss reports (nothing is written).
        page.evaluate("""async (payload) => {
            window.i18n = await import('/static/modules/i18n.js');
            window.i18n.setMissTransport(() => Promise.resolve(null));
            window.i18n.applyPayload(payload);
            const control = document.createElement('p');
            control.id = 'plain-control';
            control.textContent = 'Settings';
            document.body.append(control);
        }""", ORIGIN_FRENCH)
        room["emit"]([("chat", _born("words", "Reading the thread", suggested_name="Compare the two drafts",
                                     place_origin=ORIGIN_WORDS))])
        page.locator('.chat-live-card[data-task-id="words"] .chat-live-origin').wait_for()
        _open_origin_details(page, "words")
        held = ORIGIN_FIRST_FACT % "words"
        page.evaluate(f"window.heldFact = {held}")
        facts = "document.querySelector('.chat-live-card[data-task-id=\"words\"] [data-live-facts]').innerHTML"
        markup = page.evaluate(facts)
        assert '<span data-i18n-authored="">Settings</span>' in markup, markup

        def read():
            rows = {label: (words, spans) for label, words, spans in page.evaluate(ORIGIN_FACTS, "words")}
            return page.evaluate(ORIGIN_CARD, "words")["spans"], rows

        expected_line = [["Settings" + ORIGIN_SEP, True], ["dans son fil" + ORIGIN_SEP, False], ["Settings", True]]
        expected_rows = {"Lieu": ("Settings · Files", [["Settings", True], ["Files", True]]),
                         "Ce qui l’a appelé": ("Réponses dans ses fils", []),
                         "De": ("Settings · robot · Settings-7", [["Settings", True], ["Settings-7", True]])}
        line, rows = read()
        assert line == expected_line, line
        assert {label: rows[label] for label in expected_rows} == expected_rows, rows
        # The overlay as the app runs it never enters a card; one that enters everything but an authored boundary
        # still leaves the three names alone. Both translate the same word outside a boundary.
        page.evaluate("window.i18n.createTranslator().applyTo(document.body)")
        assert page.locator("#plain-control").inner_text() == "Réglages"
        assert read() == (line, rows)
        page.evaluate("""() => window.i18n.createTranslator(
            { skipRoots: '[data-i18n-authored]', userContent: '', excludeSelector: '' }).applyTo(document.body)""")
        line, rows = read()
        assert line == expected_line, line
        assert {label: rows[label] for label in expected_rows} == expected_rows, rows
        # Translated or not, an unchanged origin keeps its Details nodes: the markup equals its serialization.
        room["emit"]([("chat", _born("words", "Writing the answer", suggested_name="Compare the two drafts",
                                     place_origin=ORIGIN_WORDS))])
        assert page.evaluate(f"window.heldFact === {held}"), "the facts list was rebuilt"
        assert page.evaluate(facts) == markup
        _shoot_card(page, f"origin-{engine}-1100-light-words.png", "words")
        assert not writes, writes


# A connector's own kind, as its declaration words it (`place_origin.labels`, frozen with the focus).
DECLARED = _origin(wakes=["signal.new_discussion"], labels={"signal.new_discussion": "New discussion"})
DECLARED_FRENCH = {"language": "fr", "english": False, "entries": {
    "code:task.fact.called_by": {"text": "Ce qui l’a appelé"}, "New discussion": {"text": "Nouvelle discussion"}}}


@pytest.mark.parametrize("engine,width,height,theme", [("chromium", 1100, 750, "light"), ("webkit", 390, 844, "dark")])
def test_a_kind_its_connector_declared_reads_in_its_words_on_the_card_and_in_details_after_a_reload(engine, width, height, theme):
    """Work a connector's own kind called says that kind in the words its declaration gave it, never its id: on the line
    under the name and in Details, from history and again after a reload, kept as written under translation while the
    host's words beside it translate."""
    playwright = _skip_without_smoke()
    prefix = f"declared-{engine}-{width}-{theme}"
    rows = [_born("declared", "Reading the new discussion", suggested_name="Answer the new discussion", place_origin=DECLARED),
            _born_end("declared", suggested_name="Answer the new discussion", place_origin=DECLARED, wake_summary=FILED)]
    with playwright.sync_playwright() as pw, card_room(pw, engine, theme, width, height, rows=rows) as room:
        page = room["page"]
        writes = []
        page.on("request", lambda request: writes.append(request.url) if request.method != "GET" else None)
        for phase in ("history", "reload"):
            if phase == "reload":
                room["load"]()
            page.locator('.chat-live-card[data-task-id="declared"] .chat-live-origin').wait_for()
            _settle(page)
            card = page.evaluate(ORIGIN_CARD, "declared")
            assert card["text"] == ORIGIN_SEP.join(["GitHub · Lanternworks", "New discussion", "pike-meadow"]), (phase, card)
            assert [authored for _, authored in card["spans"]] == [True, True, True], (phase, card["spans"])
            assert card["lines"] == 1 and card["line"]["top"] >= card["titleBox"]["bottom"] - 0.5, (phase, card)
            assert card["line"]["right"] <= card["card"]["right"] + 0.5 and card["cut"] <= 0 and card["wide"] <= 0, card
            ratio = _contrast(card["ink"], card["fill"])
            assert ratio is None or ratio >= 4.5, (phase, card["ink"], card["fill"], ratio)
            _shoot_card(page, f"{prefix}-{phase}.png", "declared")
            _open_origin_details(page, "declared")
            facts = {label: (words, spans) for label, words, spans in page.evaluate(ORIGIN_FACTS, "declared")}
            assert facts["What called it"] == ("New discussion", [["New discussion", True]]), (phase, facts)
            assert "signal" not in page.locator('.chat-live-card[data-task-id="declared"]').inner_text()
            _shoot_card(page, f"{prefix}-{phase}-details.png", "declared")
        # Under translation the host's words change and the connector's words stay as written.
        page.evaluate("""async (payload) => { window.i18n = await import('/static/modules/i18n.js');
            window.i18n.setMissTransport(() => Promise.resolve(null)); window.i18n.applyPayload(payload); }""", DECLARED_FRENCH)
        room["emit"]([("chat", _born("declared-fr", "Reading the new discussion", suggested_name="Answer it",
                                     place_origin=DECLARED))])
        page.locator('.chat-live-card[data-task-id="declared-fr"] .chat-live-origin').wait_for()
        _open_origin_details(page, "declared-fr")
        page.evaluate("""() => window.i18n.createTranslator(
            { skipRoots: '[data-i18n-authored]', userContent: '', excludeSelector: '' }).applyTo(document.body)""")
        facts = {label: (words, spans) for label, words, spans in page.evaluate(ORIGIN_FACTS, "declared-fr")}
        assert facts["Ce qui l’a appelé"] == ("New discussion", [["New discussion", True]]), facts
        assert page.evaluate(ORIGIN_CARD, "declared-fr")["spans"][1] == ["New discussion" + ORIGIN_SEP, True]
        assert not writes, writes
