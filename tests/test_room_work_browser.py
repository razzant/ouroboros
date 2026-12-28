"""The room's work status (DESIGN "Room work status") over controlled transport.

The real SPA (index.html, app.js, chat.js, room_work.js, chat_decision.js, task_control_menu.js and
their CSS) runs in Chromium and WebKit against the ``subscription_ui`` static server. The census
(``/api/state``), history, task detail and the WebSocket are answered here, so states a live backend
reaches only by chance are exact: unknown, a partial census, an access wait, Pausing, an outcome
beside Finalizing…, a Project hold, a new attempt of the same id, a question outside the loaded
history and a read that lands after a gesture or after the room was left. Task-control POSTs are
answered with acknowledgements and recorded; no decision may ever be posted from the list.

Screenshots (1100x722 and 390x844, light and dark, closed and open over scrolling content) and the
facts read in the page go to ``OUROBOROS_UI_EVIDENCE_DIR`` when it is set.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
import os
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from ouroboros.consciousness_view import describe_consciousness_state
from tests import test_subscription_setup_browser as setup_browser
from tests._phone_room_shared import telegram_sdk
from tests._queue_state import gateway, make_queue_ready, read_state  # noqa: F401
from tests._room_work_browser import HELD_READ, _SETTLE_FRAMES, Transport, open_app, open_project, settle_frames
from tests._task_map_shared import pick_on_map
from tests._work_projection_shared import work_fields

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

# The facts one room's control and list expose to the owner, read in one frame.
ROOM_FACTS = """(scope) => {
    const root = scope === 'main' ? document.querySelector('#page-chat') : document.querySelector('#project-panel');
    // A room left stays whole with its own hidden control; the shown room's control is the visible one.
    const trigger = root?.querySelector('.rw-trigger:not([hidden])') || root?.querySelector('.rw-trigger');
    // In Telegram the capsule also names the folded chip's Shade, after the work list.
    const surface = trigger ? document.getElementById(trigger.getAttribute('aria-controls')?.split(' ')[0]) : null;
    const text = (el) => (el?.textContent || '').replace(/\\s+/g, ' ').trim();
    const shown = (el) => Boolean(el) && !el.hidden, markOf = (el) => (shown(el) ? `${el.dataset.shape} ${el.dataset.hue}` : '');
    const rows = [...(surface?.querySelectorAll('.rw-row') || [])].map((row) => {
        const main = row.querySelector('.rw-main');
        const detail = row.querySelector('.rw-detail');
        const secondary = row.querySelector('.rw-secondary');
        return {
            id: row.dataset.id, kind: row.dataset.kind, tone: row.dataset.tone, slot: row.dataset.slot,
            settled: row.dataset.settled === '1', open: row.dataset.open === '1',
            reading: row.dataset.reading || '', name: text(row.querySelector('.rw-name')),
            word: text(row.querySelector('.rw-word')), secondary: shown(secondary) ? text(secondary) : '',
            target: main?.dataset.target || '', state: text(row.querySelector('.rw-state')),
            label: main?.getAttribute('aria-label') || '', expanded: main?.getAttribute('aria-expanded'),
            question: Boolean(row.querySelector('.rw-pill-question')), resume: Boolean(row.querySelector('.rw-pill-resume')),
            more: Boolean(row.querySelector('.rw-more')), moreId: row.querySelector('.rw-more')?.dataset.id || '',
            moreLabel: row.querySelector('.rw-more')?.getAttribute('aria-label') || '',
            mark: markOf(row.querySelector('.status-mark')), detail: shown(detail) ? text(detail) : '',
        };
    });
    const back = root?.querySelector('.rw-back');
    const note = surface?.querySelector('.rw-note');
    const active = document.activeElement;
    const menu = document.querySelector('body > .task-control-menu');
    return {
        exists: Boolean(trigger), tone: trigger?.dataset.tone || '', disabled: Boolean(trigger?.disabled),
        hidden: Boolean(trigger?.hidden), expanded: trigger?.getAttribute('aria-expanded') || '',
        badge: text(trigger?.querySelector('.status-badge')), mark: markOf(trigger?.querySelector('.status-mark')),
        markColor: trigger ? getComputedStyle(trigger.querySelector('.status-mark')).color : '', ownerColor: (() => {
            const probe = document.body.appendChild(document.createElement('i')); probe.style.color = 'var(--mark-owner)';
            const color = getComputedStyle(probe).color; probe.remove(); return color; })(),
        waitNote: shown(trigger?.querySelector('.rw-sr')), surfaceHidden: surface ? surface.hidden : null,
        rows, groups: [...(surface?.querySelectorAll('.rw-group') || [])].map(text),
        note: shown(note) ? text(note) : '', back: shown(back) ? text(back) : '',
        menu: menu ? [...menu.querySelectorAll('.task-control-item')].map((item) => item.dataset.taskControl) : null,
        active: active ? { tag: active.tagName, cls: String(active.className || ''), id: active.id || '',
            inSurface: Boolean(surface?.contains(active)), isTrigger: active === trigger,
            row: active.closest?.('.rw-row')?.dataset.id || '' } : null,
    };
}"""

# A row's ⋯: its rectangle at the next click, and a reader of its rectangle now.
_ANCHOR_AT_CLICK = """(id) => {
    const more = document.querySelector(`#page-chat .rw-row[data-id="${id}"] .rw-more`);
    const rect = () => { const r = more.getBoundingClientRect(); return [Math.round(r.top), Math.round(r.bottom)]; };
    window.__rwAnchor = { now: rect };
    document.addEventListener('click', () => { window.__rwAnchor.click = rect(); }, { capture: true, once: true });
}"""

# Rows' rectangles at a press and at the click its release makes.
_PRESS_RECORDER = """(ids) => {
    const rects = () => ids.map((id) => { const r = document.querySelector(`#page-chat .rw-row[data-id="${id}"] .rw-main`)
        .getBoundingClientRect(); return [Math.round(r.top), Math.round(r.bottom)]; });
    window.__rwPress = {};
    for (const type of ['pointerdown', 'click'])
        document.addEventListener(type, () => { window.__rwPress[type] = rects(); }, { capture: true, once: true });
}"""

# Every frame of one row from the call on, read after the app's own work of the frame and before its paint (an
# observer made in a frame's animation callback is delivered after the app's, as in test_feed_session_replay_browser.py
# KEY_FRAMES): its word, the reason beside it, tone and settledness, its ⋯, the list's note and any open shared menu,
# whether that menu is drawn and whether it is this row's own (its ⋯ says it is open). The call returns the row as it
# stands then. `first` is the first frame whose row differs from the row at the call. That frame and each `stop()` end
# the run `rest` frames later; a held read ends only `rest` frames past a `stop()`. With `quizId` the observation is the
# reading place instead of the work row: whether that exact question appeared, took focus or offered Back.
_FRAME_RECORDER = """([selector, rest, untilStop, quizId]) => {
    const read = quizId ? () => {
        const back = document.querySelector('#page-chat .rw-back');
        return { scroll: document.getElementById('chat-messages').scrollTop, back: Boolean(back && !back.hidden),
            questionFocused: document.activeElement?.classList.contains('chat-quiz-question'),
            cards: document.querySelectorAll(`.chat-quiz-card[data-quiz-id="${CSS.escape(quizId)}"]`).length };
    } : () => {
        const row = document.querySelector(selector);
        const note = row?.closest('.rw-surface')?.querySelector('.rw-note');
        const menu = document.querySelector('body > .task-control-menu');
        const box = menu?.getBoundingClientRect();
        return { word: row?.querySelector('.rw-word')?.textContent || '',
            secondary: row?.querySelector('.rw-secondary')?.textContent || '', tone: row?.dataset.tone || '',
            settled: row?.dataset.settled || '', more: Boolean(row?.querySelector('.rw-more')),
            note: note && !note.hidden ? note.textContent : '',
            menu: menu ? [...menu.querySelectorAll('.task-control-item')].map((item) => item.dataset.taskControl) : null,
            menuShown: Boolean(box?.width && box?.height) && getComputedStyle(menu).visibility !== 'hidden',
            owned: row?.querySelector('.rw-more')?.getAttribute('aria-expanded') === 'true' };
    };
    const base = read(), start = performance.now();
    const changed = (frame) => ['word', 'secondary', 'tone', 'settled', 'more'].some((key) => frame[key] !== base[key]);
    const run = window.__rwFrames = { base, frames: [], first: null, end: null, done: false };
    run.stop = () => { run.end = run.frames.length + rest; };
    const probe = document.body.appendChild(document.createElement('div'));
    probe.style.cssText = 'position:fixed;left:0;top:0;width:1px;height:1px;opacity:0;pointer-events:none';
    const sample = () => {
        const frame = { t: Math.round(performance.now() - start), ...read() };
        run.frames.push(frame);
        if (run.first === null && changed(frame)) {
            run.first = run.frames.length - 1;
            if (!untilStop) run.stop();
        }
        if (run.end !== null && run.frames.length >= run.end) { run.done = true; probe.remove(); }
    };
    const tick = () => {
        if (run.done) return;
        const seen = new ResizeObserver(() => { seen.disconnect(); sample(); });
        seen.observe(probe);
        requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
    return base;
}"""
# The frames a recording keeps after its row first differs (or after its last stop): the 1.2 s the fixed windows
# watched, at 60 Hz. A menu that goes a frame late or comes back within them fails; a slower engine only watches longer.
_FRAMES_AFTER = 72

# Observe the product's own Response.json() call on that exact reply, without changing its returned promise. Its
# successfully decoded fixture starts the tail of the recording before the caller's next paint. A failed or wrong
# reply cannot make an absent menu/card count as protection against a valid late reply.
_HELD_READ = """([header, taskId, quizId]) => {
    const json = Response.prototype.json;
    const read = window.__rwRead = { taskId, quizId, frame: null, error: null };
    Response.prototype.json = function () {
        const body = json.call(this);
        if (this.headers.get(header) !== taskId) return body;
        Response.prototype.json = json;
        body.then(detail => {
            if (!this.ok) { read.error = `task detail HTTP ${this.status}`; return; }
            if (detail?.task_id !== taskId || detail.status !== 'running') {
                read.error = `expected running ${taskId}, got ${detail?.task_id} (${detail?.status})`;
                return;
            }
            if (quizId) {
                const quiz = detail.owner_quiz?.[quizId], room = detail.question_rooms?.[quizId];
                if (quiz?.quiz_id !== quizId || quiz.state !== 'open' || !quiz.question || !quiz.options?.length
                    || room?.state !== 'known' || room.chat_id !== 1 || room.project_id !== '') {
                    read.error = `expected open question ${quizId} with text, choices and Main as its resolved room`;
                    return;
                }
            }
            read.frame = window.__rwFrames.frames.length;
            window.__rwFrames.stop();
        }, error => { read.error = `task detail JSON rejected: ${error}`; });
        return body;
    };
}"""

# Long names in the languages the product is used in; a row shows two lines, focus shows all.
LONG_NAME = ("Сверить итоговые ссылки отчёта с первоисточниками и собрать таблицу расхождений для приложения Б "
             "— einschließlich der Übersetzungsvarianten aller Zitate, Quellenangaben und Anmerkungen")
LONGER_NAME = f"{LONG_NAME} — {LONG_NAME}"  # clamps at two lines even in a Shade as wide as the bar
ASK_TEXT = "Please check which evidence the weekly summary should cite, and ask me before you choose."
PROJECT = {"id": "rw-proj", "name": "Archive evidence review", "chat_id": 42, "lifecycle": "active", "visible_revision": 0}
OTHER_PROJECT = {"id": "rw-proj-two", "name": "Release notes", "chat_id": 43, "lifecycle": "active",
                 "visible_revision": 0}


def wait_for_reading(page, at, *, tolerance=2, back_hidden=False):
    return page.wait_for_function("""([at, tolerance, backHidden]) => {
        const feed = document.getElementById('chat-messages');
        const placed = !feed.closest('[hidden], [inert]') && feed.clientHeight > 0
            && feed.scrollTop > 0 && feed.scrollTop < feed.scrollHeight - feed.clientHeight
            && Math.abs(feed.scrollTop - at) <= tolerance
            && document.getElementById('chat-scroll-bottom').classList.contains('visible')
            && (!backHidden || document.querySelector('#page-chat .rw-back')?.hidden);
        if (!placed) { delete feed.__rwReadingSample; return false; }
        // A visible feed is not necessarily laid out at rest. The same interior position and bounds
        // must hold across consecutive painted frames, even if the first scroll already hit its target.
        const sample = `${feed.scrollTop}:${feed.scrollHeight}:${feed.clientHeight}`;
        if (feed.__rwReadingSample !== sample) { feed.__rwReadingSample = sample; return false; }
        delete feed.__rwReadingSample;
        return feed.scrollTop;
    }""", arg=[at, tolerance, back_hidden], polling="raf").json_value()


def place_main_reader(page, fraction):
    # Hydration opens at the latest message in two frames; place the reader after that work, away from either edge.
    feed = page.locator('#chat-messages[data-history-hydrated="true"]')
    feed.wait_for(state="visible")
    settle_frames(page)
    at = feed.evaluate("(el, fraction) => { const at = Math.round(el.scrollHeight * fraction); el.scrollTop = at; return at; }",
                       fraction)
    return wait_for_reading(page, at)


def recorded_frames(page, what):
    """The run `_FRAME_RECORDER` took, once it ended; twenty seconds without its end is a failure, not a wait."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

    try:
        page.wait_for_function("() => window.__rwFrames.done || window.__rwRead?.error", timeout=20_000)
    except PlaywrightTimeoutError:
        state = page.evaluate("() => ({ first: window.__rwFrames.first, last: window.__rwFrames.frames.slice(-3),"
                              " read: window.__rwRead ?? null })")
        raise AssertionError(f"the recording never ended ({what}): {state}") from None
    run = page.evaluate("() => ({ frames: window.__rwFrames.frames, first: window.__rwFrames.first,"
                        " read: window.__rwRead ?? null })")
    assert not (run["read"] and run["read"]["error"]), (what, run["read"])
    return run


def release_and_record(transport, held, task_id, selector, *, quiz_id=None):
    """Record from before release through the first frame after valid JSON and the 72 following frames."""
    page = transport.page
    page.evaluate(_FRAME_RECORDER, [selector, _FRAMES_AFTER + 1, True, quiz_id])
    page.evaluate(_HELD_READ, [HELD_READ, task_id, quiz_id])
    transport.hold.discard(task_id)
    transport.release(task_id, tagged=held)
    run = recorded_frames(page, f"after the page parsed the held {task_id} detail")
    read, frames = run["read"], run["frames"]
    assert read and read["frame"] is not None and len(frames) - read["frame"] == _FRAMES_AFTER + 1, read
    return read, frames


def _ts(minute, second=0):
    return f"2026-10-14T09:{minute:02d}:{second:02d}Z"


def owner(text, cmid, minute):
    return {"role": "user", "text": text, "content": text, "ts": _ts(minute), "client_message_id": cmid}


def assistant(text, minute, second=0):
    return {"role": "assistant", "text": text, "content": text, "ts": _ts(minute, second)}


def progress(task_id, text, minute, **extra):
    return {"role": "assistant", "direction": "out", "is_progress": True, "task_id": task_id, "text": text,
            "content": text, "ts": _ts(minute), "cancelable": True, **extra}


def reading(count, minute=0, room="Main"):
    rows = []
    for index in range(count):
        rows.append(owner(f"{room} question {index}: what changed in section {index}?", f"{room}-read-{index}", minute))
        rows.append(assistant(f"{room} answer {index}. " + "The reading notes continue with ordinary context. " * 5,
                              minute, 30))
    return rows


def activity(task_id, phase="working", *, kind="managed_task", chat_id=1, attempt=1, **extra):
    return {"activity_id": task_id, "kind": kind, "phase": phase, "chat_id": chat_id, "task_attempt": attempt,
            "started_at": 1792000000, **extra}


def waited(quiz_id):
    return {"owner_wait": {"quiz_id": quiz_id, "owner_wait_state": "waiting", "quiz_state": "open"}}


def quiz_detail(task_id, quiz_id, question, **stamp):
    room = stamp.pop("question_room", {"state": "known", "chat_id": stamp["chat_id"],
                     "project_id": stamp.get("project_id", "")} if "chat_id" in stamp else {"state": "unknown"})
    return {"task_id": task_id, "status": "running", **stamp,
            "question_rooms": {quiz_id: room},
            "owner_quiz": {quiz_id: {"quiz_id": quiz_id, "state": "open", "question": question,
                                     "options": ["The primary notes", "The replication"], "wait_for_answer": True,
                                     "asked_at": _ts(40)}},
            "owner_wait": {"quiz_id": quiz_id, "state": "waiting"}}


@pytest.fixture(params=["chromium", "webkit"])
def room_ui(request, monkeypatch):
    """``subscription_ui`` in each engine; evidence per engine under ``room-work``."""
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")
    if root:
        monkeypatch.setenv("OUROBOROS_UI_EVIDENCE_DIR", str(Path(root) / "room-work" / request.param))
    ui = request.getfixturevalue("subscription_ui")
    return {**ui, "engine": request.param}


def evidence(name, value):
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")
    if root:
        Path(root).mkdir(parents=True, exist_ok=True)
        (Path(root) / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str),
                                                 encoding="utf-8")


def facts(page, scope="main"):
    return page.evaluate(ROOM_FACTS, scope)


def wait_facts(page, scope, predicate, what, timeout=20):
    deadline = time.monotonic() + timeout
    current = None
    while time.monotonic() < deadline:
        current = facts(page, scope)
        if predicate(current):
            return current
        page.wait_for_timeout(100)
    raise AssertionError(f"timed out waiting for {what}: {json.dumps(current, ensure_ascii=False, indent=1)}")


def row(current, task_id):
    return next((item for item in current["rows"] if item["id"] == task_id), None)


def trigger(page, scope="main"):
    return page.locator("#page-chat .rw-trigger" if scope == "main" else "#project-panel .project-panel-bar .rw-trigger:not([hidden])")


def row_main(page, task_id, scope="main"):
    root = "#page-chat" if scope == "main" else "#project-panel"
    return page.locator(f"{root} .rw-row[data-id='{task_id}'] .rw-main")


def toasts(page):
    return page.locator(".toast").all_inner_texts()


def capture(page, name):
    setup_browser.capture(page, name)


@pytest.mark.parametrize("width", [1240, 390])
def test_first_project_web_echo_with_a_cold_main(subscription_ui, tmp_path, monkeypatch, width):
    from playwright.sync_api import expect
    from ouroboros import projects_registry
    from supervisor import message_bus
    from tests._room_browser_shared import recording_chat_bridge, serve_chat_history
    from tests._shared import producer_evidence_dir

    project = projects_registry.create_project(tmp_path, "garden-notes", name="Garden notes")
    bridge, frames = recording_chat_bridge(tmp_path, monkeypatch)
    main, writer = subscription_ui["page"], subscription_ui["new_page"]()
    viewport = {"width": width, "height": 844}
    viewer = Transport(main)

    def missing_state(route):
        viewer.state_reads += 1
        route.fulfill(status=503, json={"error": "state unavailable"})

    main.route("**/api/state*", missing_state)
    open_app(subscription_ui, viewer, viewport=viewport)
    nav = main.locator('.nav-project-row[data-project-id="garden-notes"]')
    assert viewer.state_reads and nav.count() == 0

    sender = Transport(writer, projects=[project])
    open_app({**subscription_ui, "page": writer}, sender, viewport=viewport)
    open_project(writer, project)
    project_text, external_text = "Add sage to the map.", "The library is open today."
    prefix = "#pchat-garden-notes"

    def accept(raw):
        frame = json.loads(raw)
        if frame.get("type") == "chat":
            assert (frame["chat_id"], frame["project_id"]) == (project["chat_id"], project["id"])
            bridge.ui_send(frame["content"], chat_id=frame["chat_id"], project_id=frame["project_id"],
                           client_message_id=frame["client_message_id"], sender_session_id=frame["sender_session_id"])
            sender.send(frames[-1])
            viewer.send(frames[-1])

    sender.sockets[-1].on_message(accept)
    with monkeypatch.context() as unavailable:
        unavailable.setattr(projects_registry, "project_thread_chat_ids", lambda root: frozenset())
        writer.locator(f"{prefix}-input").fill(project_text)
        writer.locator(f"{prefix}-send").click()
        project_rows = writer.locator(f"{prefix}-messages .chat-bubble.user")
        expect(project_rows.locator('[data-ingress-saved=""], [data-ingress-saved="pending"]')).to_have_count(1)
    [accepted] = frames
    assert accepted["chat_id"] == project["chat_id"] and accepted["kind"] == "room_echo"
    assert "project_thread" not in accepted and 1 not in accepted.get("also_rooms", [])

    message_bus.record_inbound_message(bridge, {"source": "skill:telegram", "text": external_text},
                                       chat_id=987654, user_id=7, client_message_id="library-note",
                                       text=external_text, ts=accepted["ts"])
    external = frames[-1]
    assert "kind" not in external and external["chat_id"] == 987654
    viewer.send(external)
    viewer.send(external)  # A repeated external frame still names the same saved row.
    sender.send(external)
    main_rows = main.locator("#chat-messages .chat-bubble.user")
    expect(main_rows.locator(".message")).to_have_text([external_text])
    expect(project_rows.locator(".message")).to_have_text([project_text])
    out = producer_evidence_dir(tmp_path, "room-echo", env="OUROBOROS_UI_EVIDENCE_DIR")
    for page, rows, room in [(main, main_rows, "main"), (writer, project_rows, "project")]:
        expect(rows).to_be_in_viewport()
        page.screenshot(path=str(out / f"web-echo-{room}-{width}.png"), animations="disabled")

    serve_chat_history(main, tmp_path, scope=setup_browser.PREVIEW_SCOPE)  # the profile this document proves
    viewer.projects = [project]
    main.unroute("**/api/state*", missing_state)
    viewer.refresh()
    expect(nav).to_have_count(1)
    expect(main_rows.locator(".message")).to_have_text([external_text])
    subscription_ui["errors"].watch(main)
    main.reload(wait_until="domcontentloaded")
    expect(nav).to_have_count(1)
    expect(main.locator("#chat-messages .chat-bubble.user[data-history-id] .message")).to_have_text([external_text])
    expect(main_rows.locator(".message")).to_have_text([external_text])
    open_project(main, project)
    expect(main.locator(f"{prefix}-messages .chat-bubble.user[data-history-id] .message")).to_have_text([project_text])


@pytest.mark.parametrize(("width", "mode"), [(1240, "warm"), (390, "cold")])
def test_nested_cards_show_their_own_current_work(subscription_ui, tmp_path, monkeypatch, width, mode):
    from types import SimpleNamespace
    from playwright.sync_api import expect
    from tests._shared import producer_evidence_dir

    parent, reader, queued, run = "garden-map", "map-reader", "map-index", "map-proof"
    lineage = {"parent_task_id": parent, "root_task_id": parent}
    sleep = {"mode": mode, "runs": [run]}
    if mode == "warm":
        member = activity(reader, **lineage)
        raw = {"running": True, "owner_wait": {"reason": "sleep", "state": "waiting", "task_attempt": 1, "sleep": sleep}}
    else:
        member = activity(reader, "budget_paused", pause_cause="sleep", **lineage)
        raw = {"_budget_pause": {"rail": "model_sleep", "reason": "sleep", "exact_continuation": True, "sleep": sleep}}
    rows = [activity(parent), member, activity(queued, "queued", **lineage)]
    history = [progress(parent, "Drawing the garden map.", 1, suggested_name="Garden map")]
    for child, event, title in [(reader, "running", "Read the map"), (queued, "scheduled", "Index the beds")]:
        history.append(progress(child, title, 2, **lineage, delegation_role="subagent", subagent_task_id=child,
                                subagent_event=event, subagent_role=title))
    page = subscription_ui["page"]
    transport = Transport(page, activities=rows[:1], history={1: history})
    body = transport.body()
    fact = {"task_id": reader, "run_id": run, "run_state": "running", "answered": True, "at": time.monotonic()}
    observer = SimpleNamespace(observation=lambda rid: fact if rid == run else {})
    monkeypatch.setattr("ouroboros.delegate_collection.body_runtime", lambda _root: observer)
    body.update(work_fields(rows, {parent: {"running": True}, reader: raw},
                            held={parent: [{"task_id": reader, "run_id": run}]}))
    monkeypatch.setattr(transport, "body", lambda: body)
    open_app(subscription_ui, transport, viewport={"width": width, "height": 844})

    root = page.locator(f'#chat-messages .chat-live-card[data-task-id="{parent}"]')
    summary = ":scope > [data-live-summary-button]"
    sleeper = root.locator(f'.subagent[data-task-id="{reader}"]').locator(summary)
    sibling = root.locator(f'.subagent[data-task-id="{queued}"]').locator(summary)
    root.scroll_into_view_if_needed()
    # The team's map stands one helper under it at a time: the reader picks each member, then reads its head where it stands.
    for head, word, member in [(root.locator(summary), "Working", None), (sleeper, "Waiting", reader),
                               (sibling, "Queued", queued)]:
        if member:
            pick_on_map(page, member, within="#chat-messages")
            head.scroll_into_view_if_needed()
        chip = head.locator("[data-live-phase]")
        expect(chip).to_have_text(word)
        expect(chip).to_be_in_viewport()
        if member == reader:
            cause = head.locator("[data-live-phase-secondary]")
            expect(cause).to_have_text("Sleeping until its external run finishes · 1 external run still working")
            expect(cause).to_be_in_viewport()
        if member == queued:
            # Its own status row: the map beside its words names its sibling with that run.
            expect(head.locator(":scope > .chat-live-summary")).not_to_contain_text("external run")
    out = producer_evidence_dir(tmp_path, "room-work", env="OUROBOROS_UI_EVIDENCE_DIR")
    page.screenshot(path=str(out / f"nested-members-{width}.png"), animations="disabled")


def test_only_the_nested_waiter_shows_that_its_selected_helper_needs_owner_resume(subscription_ui, monkeypatch):
    from playwright.sync_api import expect

    root, waiter, held, other = "map-root", "map-reader", "map-index", "map-notes"
    members = [(waiter, root, "running"), (held, waiter, "running"), (other, root, "running")]
    rows = [activity(root), activity(waiter, parent_task_id=root, root_task_id=root),
            activity(held, "budget_paused", parent_task_id=waiter, root_task_id=root),
            activity(other, parent_task_id=root, root_task_id=root)]
    history = [progress(root, "Drawing the map.", 1)]
    for child, parent, event in members:
        history.append(progress(child, "Working on the map", 2, parent_task_id=parent, root_task_id=root,
                                delegation_role="subagent", subagent_task_id=child, subagent_event=event))

    def sleep(target):
        return {"running": True, "owner_wait": {"reason": "sleep", "state": "waiting", "task_attempt": 1,
                "sleep": {"mode": "warm", "tasks": [target]}}}

    raw = {root: {"running": True}, waiter: sleep(held), other: sleep("unknown-target"),
           held: {"_budget_pause_hold": {"reason": "panic_hold", "release": "owner"}}}
    page = subscription_ui["page"]
    transport = Transport(page, activities=rows[:1], history={1: history})
    body = {**transport.body(), **work_fields(rows, raw)}
    monkeypatch.setattr(transport, "body", lambda: body)
    open_app(subscription_ui, transport, viewport={"width": 1240, "height": 844})
    assert len(body["works"]) == 1 and body["works"][0]["episode"]["task_id"] == root

    def head(task_id):
        return page.locator(f'.chat-live-card[data-task-id="{task_id}"] > [data-live-summary-button]')

    # A nested helper is read where the reader has picked it on its team's map.
    pick_on_map(page, waiter)
    expect(head(waiter)).to_be_visible()
    expect(head(waiter).locator("[data-live-phase]")).to_have_text("Waiting")
    phrase = "1 subagent it waits for is paused until you resume it"
    expect(head(waiter)).to_contain_text(phrase)
    expect(head(root)).not_to_contain_text(phrase)
    pick_on_map(page, other)
    expect(head(other)).to_be_visible()
    expect(head(other).locator("[data-live-phase]")).to_have_text("Waiting")
    expect(head(other)).not_to_contain_text(phrase)


# ------------------------------------------------------------------------------------------------
# A queued row says behind which work it stands (owner 21.11.2026, «5A»), at the owner's widths.

_ROW_OVERFLOW = """(id) => {
    const row = document.querySelector(`#page-chat .rw-row[data-id="${id}"]`);
    const shade = row.closest('.rw-shade'), list = row.closest('.rw-list');
    const over = (el) => el.scrollWidth - el.clientWidth;
    const right = (el) => el.getBoundingClientRect().right;
    const inside = [...row.querySelectorAll('.rw-secondary, .rw-state, .rw-detail, .rw-detail-line')]
        .filter((el) => el.getClientRects().length);
    return { row: over(row), shade: over(shade), list: over(list),
             parts: Math.max(0, ...inside.map(over)), past: Math.max(...inside.map(right)) - right(row),
             page: document.documentElement.scrollWidth - window.innerWidth };
}"""


@pytest.mark.parametrize("width", [581, 282])
def test_a_queued_row_says_behind_which_work_it_stands_and_never_overflows(room_ui, width):
    """Owner 21.11.2026 («5A»), review round 1 (S5): the line and the details wrap a long unbroken name and folder path
    inside the row; the list's own scroll width is measured, since an overflow inside it never reaches the page's."""
    holder = "Rebuild_the_release_candidate_" * 4
    folder = "/Users/someone/work/" + "a" * 130 + "/a-very-long-folder-name-without-any-space"  # one unbroken part
    queued_name = "Измерить старт чата и проверить ускорение на старых цитатах"
    transport = Transport(room_ui["page"], activities=[
        activity("rw-holder", suggested_name=holder), activity("rw-behind", "queued", suggested_name=queued_name)])
    transport.raw["rw-holder"] = {"running": True, "suggested_name": holder}
    transport.raw["rw-behind"] = {"suggested_name": queued_name, "lane_wait": {
        "lane": "folder", "task_id": "rw-holder", "project_id": "other", "folder": folder}}
    page = open_app(room_ui, transport, viewport={"width": width, "height": 844})
    trigger(page).click()
    opened = wait_facts(page, "main", lambda f: row(f, "rw-behind") and row(f, "rw-behind")["secondary"],
                        "the queued row's line")
    queued = row(opened, "rw-behind")
    assert (queued["word"], queued["secondary"]) == ("Queued", f"behind \u201c\u2068{holder}\u2069\u201d"), queued
    assert "rw-holder" not in queued["state"], "the line names the work, never its id"
    fits = lambda m: m["row"] <= 1 and m["shade"] <= 1 and m["list"] <= 1 and m["parts"] <= 1 and m["past"] <= 1 \
        and m["page"] <= 0  # noqa: E731
    overflow = page.evaluate(_ROW_OVERFLOW, "rw-behind")
    assert fits(overflow), overflow
    capture(page, f"queued-behind-{width}")
    row_main(page, "rw-behind").click()
    detail = wait_facts(page, "main", lambda f: "Behind" in row(f, "rw-behind")["detail"], "the queued row's details")
    assert f"Behindrw-holder keeps the folder {folder}" in row(detail, "rw-behind")["detail"], row(detail, "rw-behind")
    overflow = page.evaluate(_ROW_OVERFLOW, "rw-behind")
    assert fits(overflow), overflow
    capture(page, f"queued-behind-{width}-details")


# ------------------------------------------------------------------------------------------------
# Main: each census state in its own words, tone and controls.

NATIVE_NAMES = {"atlas": "Index the atlas", "symbols": "Check map symbols", "catalog": "Read the catalog"}
CATALOG_CARD = ".chat-live-card[data-task-id=catalog]"
SIGN_IN = ".model-wait-row[data-wait-id=sign-in]"


def native_main(room_ui, gateway, monkeypatch):  # noqa: F811
    """Main with three owner actions from the real census: atlas and symbols hold an explicit Resume, catalog
    waits on a sign-in only. Two System rows and one wait on its own task card share the pill. The core is ready as a
    started host's is, so the census says Panic's list is whole (and empty): a core still starting says it is not,
    and Main then adds a System message of its own (DESIGN "Project question mirror")."""
    from playwright.sync_api import expect

    from ouroboros.model_wait import mutate_wait
    from ouroboros.task_results import write_task_result

    names = NATIVE_NAMES
    write_task_result(gateway.root, "maps", "completed", chat_id=1, root_task_id="maps")
    gateway.pending.extend([
        {"id": "atlas", "chat_id": 1, "suggested_name": names["atlas"],
         "_budget_pause": {"status": "paused_before_dispatch", "replay_safe": True, "physical_calls": 0}},
        {"id": "symbols", "chat_id": 1, "suggested_name": names["symbols"], "delegation_role": "subagent",
         "parent_task_id": "maps", "root_task_id": "maps",
         "_budget_pause_hold": {"reason": "root_fence_lifted_pending_selection", "release": "resume"}},
    ])
    task = {"id": "catalog", "chat_id": 1, "suggested_name": names["catalog"], "_attempt": 3}
    write_task_result(gateway.root, "catalog", "running", chat_id=1)
    wait = {"wait_id": "sign-in", "task_attempt": 3, "revision": 2, "state": "waiting",
            "requires_owner_action": True, "reason": "auth", "role": "main", "source": "codex",
            "model": "claudexor::codex=test-model", "credential_harness": "codex", "credential_profile_id": "fixture"}
    mutate_wait(gateway.root, "catalog", "sign-in", lambda _: wait)
    gateway.running["catalog"] = {"task": task, "attempt": 3, "started_at": 1.0}

    make_queue_ready(gateway, monkeypatch)
    state = read_state(gateway)
    assert state["supervisor_ready"] and state["panic_recovery_complete"] and not state["panic_recovery"], state["boot"]
    assert state["main_attention_complete"] and {a["task_id"] for a in state["main_attention"]} == set(names)
    assert {a["activity_id"] for a in state["active_chat_activities"]} == {"atlas", "catalog"}
    resumes = [c for work in state["works"] for c in work["controls"] if c["action"] == "resume"]
    assert sorted(resumes, key=lambda c: c["target"]) == [
        {"action": "resume", "target": "atlas"}, {"action": "resume", "target": "symbols", "scope": "single"}]

    page = room_ui["page"]
    details = {row["task_id"]: {**row, "status": "running" if row["task_id"] == "catalog" else "scheduled"}
               for row in state["main_attention"]}
    details["maps"] = {"task_id": "maps", "chat_id": 1, "status": "completed"}
    transport = Transport(page, history={1: reading(24)}, details=details)
    monkeypatch.setattr(transport, "body", lambda: state)
    open_app(room_ui, transport)
    feed = page.locator("#chat-messages")
    expect(feed.locator('.chat-bubble.system[data-owner-action], .chat-live-card .model-wait-row[data-owner="1"]')).to_have_count(3)
    expect(feed.locator(".chat-bubble.system[data-owner-action]")).to_have_count(2)
    expect(feed.locator("[data-owner-action=catalog]")).to_have_count(0)
    expect(feed.locator(SIGN_IN)).to_have_count(1)
    expect(feed.locator(f"{CATALOG_CARD} {SIGN_IN}:not([inert])")).to_be_visible()
    return page, transport


def reach_from_pill(page, passage, work, *, offline=False, keyboard=False):
    """Check where focus lands after the pill's list, opened from history, leads to one work's row, including while the
    connection is down."""
    from playwright.sync_api import expect

    pill = page.locator("#page-chat .chat-question-nav")
    passage.evaluate("el => el.scrollIntoView({block:'center'})")
    settle_frames(page)
    expect(pill.locator(".chat-question-nav-count")).to_have_text("3")
    sheet = page.locator(".waiting-sheet")
    named = sheet.locator(".waiting-row", has_text=NATIVE_NAMES[work])
    if keyboard:
        pill.press("Enter")
        expect(sheet.locator(".waiting-row").first).to_be_focused()
        for _ in range(sheet.locator(".waiting-row").count()):
            if named.evaluate("el => el === document.activeElement"):
                break
            page.keyboard.press("ArrowDown")
        page.keyboard.press("Enter")
    else:
        pill.click()
        named.click()
    expect(sheet).to_have_count(0)
    row = page.locator(f"#chat-messages :is(.owner-action, {CATALOG_CARD}):focus-within")
    task_id = row.evaluate("el => el.dataset.ownerAction || el.dataset.taskId")
    if task_id == "catalog":
        wait = row.locator(SIGN_IN)
        expect(wait).to_be_in_viewport()
        if offline:
            expect(wait).to_have_attribute("inert", "")
            section = row.locator(".model-waits")
            expect(section).to_be_focused()
            expect(section).to_have_attribute("aria-label", "Model access")
            if keyboard:
                capture(page, "native-wait-disconnected")
                expect(section).to_have_css("outline-style", "solid")
                expect(section).to_have_css("outline-width", "2px")
                expect(section).to_have_css("outline-offset", "2px")
        else:
            expect(wait).not_to_have_attribute("inert", "")
            expect(wait).to_be_focused()
        return task_id, "row", row
    focused = page.evaluate("() => document.activeElement.matches('[data-resume-run]') ? 'resume' : "
                            "document.activeElement.matches('.owner-action') ? 'row' : 'other'")
    return task_id, focused, row


def test_native_pill_reaches_each_source_without_acting(room_ui, gateway, monkeypatch):  # noqa: F811
    from playwright.sync_api import expect

    names = NATIVE_NAMES
    page, transport = native_main(room_ui, gateway, monkeypatch)
    passage = page.locator('#chat-messages [data-client-message-id="Main-read-3"]')
    # No work or naming frame yet. The census names the task in the room's work list.
    trigger(page).click()
    expect(row_main(page, "catalog").locator(".rw-name")).to_have_text(names["catalog"])
    expect(row_main(page, "catalog")).to_have_attribute("data-target", "card")
    page.keyboard.press("Escape")
    visited = {}
    for work in names:
        task_id, focused, target = reach_from_pill(page, passage, work)
        assert task_id == work, "each row leads to its own source"
        visited[task_id] = focused
        expect(target.locator('[data-intent="open-project"]')).to_have_count(0)
        if task_id == "catalog":
            expect(target.locator("[data-live-title]")).to_have_text("")
            expect(target.locator('[data-wait-id="sign-in"] [data-wait-login]')).to_be_visible()
            expect(target.locator("[data-resume-run]")).to_have_count(0)
        else:
            expect(target.locator(".owner-action-body > .model-wait-heading strong")).to_have_text(names[task_id])
            expect(target.locator("[data-resume-run]")).to_be_enabled()
            expect(target.locator("[data-resume-run]")).to_be_focused()  # the existing door, which the pill never presses
            reason = "spending limit" if task_id == "atlas" else "Waiting for Ouroboros or you to resume it"
            expect(target.locator(".owner-action-reason")).to_contain_text(reason)
    assert visited == {"atlas": "resume", "symbols": "resume", "catalog": "row"}
    assert not transport.posts and not transport.around_reads

    for task_id in ("symbols", "atlas"):
        path = f"/api/tasks/{task_id}/resume"
        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith(path)) as reply:
            page.locator(f'[data-owner-action="{task_id}"] [data-resume-run]').click()
        assert reply.value.ok and reply.value.request.post_data is None
    assert transport.posts == [("/api/tasks/symbols/resume", {}), ("/api/tasks/atlas/resume", {})]


def test_native_pill_lands_on_the_row_when_a_press_settles_after_the_connection_dropped(room_ui, gateway, monkeypatch):  # noqa: F811
    """The owner's own Resume is still out when the socket drops, and its answer lands afterwards. The settled
    button keeps no authority the disconnect took: the pill leads to the inactive rows, whether or not
    the socket has come back, since only a census restores authority. Once one is read, the same pill leads to the
    existing Resume doors again. Only the owner's press ever sends."""
    from contextlib import suppress

    from playwright.sync_api import expect

    page, transport = native_main(room_ui, gateway, monkeypatch)
    held, census, offline = [], [], {"on": False, "hold": False}

    def reconnect(ws):  # the page may be back at any time; no census it asks for may answer while the test looks
        offline["hold"] = offline["hold"] or offline["on"]
        transport._connect(ws)

    page.route("**/api/tasks/atlas/resume", lambda route: held.append(route))  # unanswered until the test says
    page.route("**/api/state*", lambda route: census.append(route) if offline["hold"] else transport._state(route))
    page.route_web_socket("**/ws", reconnect)
    door = page.locator('#chat-messages [data-owner-action="atlas"] [data-resume-run]')
    door.click()
    expect(door).to_be_disabled()
    deadline = time.monotonic() + 15
    while not held and time.monotonic() < deadline:
        page.wait_for_timeout(50)
    assert len(held) == 1, "the press reached the network"
    offline["on"] = True
    count = transport.disconnect()
    for task_id in NATIVE_NAMES:
        host = CATALOG_CARD if task_id == "catalog" else f"[data-owner-action={task_id}]"
        expect(page.locator(f"#chat-messages {host} .chat-live-phase")).to_contain_text("Activity unconfirmed")
    reads = transport.state_reads
    held.pop().fulfill(json={"ok": True, "task_id": "atlas", "state": "resumed"})  # both end at once
    deadline = time.monotonic() + 15
    while transport.state_reads == reads and time.monotonic() < deadline:  # the settled press reads the census once
        page.wait_for_timeout(50)
    page.wait_for_timeout(100)
    # Read at once, not awaited: the socket's return repaints the door whatever settling left (the eligibility of the
    # moment is what the check is for), so a waiting expectation would pass on its own a second later.
    assert door.is_disabled(), "settling restores the door's current eligibility, not an enabled mark"
    passage = page.locator('#chat-messages [data-client-message-id="Main-read-3"]')
    for keyboard in (False, True):
        lands = [reach_from_pill(page, passage, work, offline=True, keyboard=keyboard)[:2] for work in NATIVE_NAMES]
        assert sorted(task_id for task_id, _ in lands) == sorted(NATIVE_NAMES)
        assert {focused for _, focused in lands} == {"row"}, lands
    offline.update(on=False, hold=False)
    for route in census:
        with suppress(Exception):  # a read the page gave up on has nothing left to answer
            transport._state(route)
    transport.await_reconnect(count)
    transport.refresh()
    expect(door).to_be_enabled()
    lands = dict(reach_from_pill(page, passage, work)[:2] for work in NATIVE_NAMES)
    assert lands == {"atlas": "resume", "symbols": "resume", "catalog": "row"}, lands
    assert transport.posts == [] and not transport.around_reads and not held, "no landing sent anything"


def test_native_pill_lands_on_the_row_while_a_confirmed_press_awaits_its_census_read(room_ui, gateway, monkeypatch):  # noqa: F811
    """The owner's Resume is confirmed and the census read its press then awaits is still out. The press keeps
    its button disabled, and a browser gives a disabled button no focus: the pill leads to the System row, not to a
    door that cannot take it. Once the read settles it leads to the door again. Only the owner's press ever sends."""
    from contextlib import suppress

    from playwright.sync_api import expect

    page, transport = native_main(room_ui, gateway, monkeypatch)
    page.set_default_timeout(5000)
    census, hold = [], {"on": True}
    page.route("**/api/state*", lambda route: census.append(route) if hold["on"] else transport._state(route))
    door = page.locator('#chat-messages [data-owner-action="atlas"] [data-resume-run]')
    door.click()
    deadline = time.monotonic() + 15
    while not (census and transport.posts) and time.monotonic() < deadline:  # the POST is confirmed; the read after it is held
        page.wait_for_timeout(50)
    assert transport.posts == [("/api/tasks/atlas/resume", {})] and census, "the press awaits its census read"
    assert door.is_disabled()
    passage = page.locator('#chat-messages [data-client-message-id="Main-read-3"]')
    lands = dict(reach_from_pill(page, passage, work)[:2] for work in NATIVE_NAMES)
    assert lands == {"atlas": "row", "symbols": "resume", "catalog": "row"}, lands
    hold["on"] = False
    for route in census:
        with suppress(Exception):  # a read the page gave up on has nothing left to answer
            transport._state(route)
    expect(door).to_be_enabled()
    lands = dict(reach_from_pill(page, passage, work)[:2] for work in NATIVE_NAMES)
    assert lands == {"atlas": "resume", "symbols": "resume", "catalog": "row"}, lands
    assert transport.posts == [("/api/tasks/atlas/resume", {})] and not transport.around_reads, "no landing sent anything"


def test_main_rows_say_each_census_state_with_its_own_tone_and_controls(room_ui):
    history = {1: [*reading(10), owner(ASK_TEXT, "cm-ask", 30),
                   progress("rw-live", "Comparing the cited pages.", 31, suggested_name=LONGER_NAME),
                   progress("rw-access", "Preparing the quota check.", 32, suggested_name="Check the subscription quota"),
                   progress("rw-pausing", "Collecting appendix evidence.", 33, suggested_name="Collect appendix evidence"),
                   progress("rw-failfin", "Rebuilding the index.", 34, suggested_name="Rebuild the citation index"),
                   *reading(3, 35, "Later")]}
    # The model-wait owner's own row shape (web/tests/model_wait.test.js): a quota wait, not an answer wait.
    wait = {"wait_id": "w-access", "revision": 1, "task_attempt": 1, "role": "main", "reason": "quota",
            "model": "claudexor::source-a=same-model", "source": "source-a", "credential_harness": "codex",
            "credential_profile_id": "personal", "auto_continue": True, "state": "waiting", "worker_slot_held": True}
    transport = Transport(room_ui["page"], history=history, details={
        "rw-unknown": {"task_id": "rw-unknown", "status": "running", "suggested_name": "Reconcile the import ledger"}},
        activities=[
            activity("rw-live"),
            activity("rw-access", model_waits={"w-access": wait}),
            activity("rw-pausing", "budget_pausing", pause_cause="owner"),
            activity("rw-failfin", "finalizing", status="failed",
                     root_phase_checkpoint={"post_task_synthesis": "running"},
                     outcome_axes={"lifecycle": {"status": "failed"}, "execution": {"status": "infra_failed"}}),
            activity("rw-unknown", "unknown"),
            activity("rw-queued", "queued"),
            activity("rw-ask", kind="direct_chat", client_message_id="cm-ask", **waited("q-main")),
        ])
    # The live work's own focus line (update_focus), which the row shows quieter under its state.
    focus_text = "Cited pages · 3 of 5 compared · two left"
    transport.raw["rw-live"] = {"focus": {"text": focus_text, "at": "2026-10-19T09:00:00Z"}}
    page = open_app(room_ui, transport)
    closed = wait_facts(page, "main", lambda f: f["tone"] == "live" and not f["disabled"], "a live control")
    # Moving work with something waiting keeps its live word and its moving dots, in the owner's hue, in words too.
    assert closed["mark"] == "moving owner" and closed["waitNote"], closed
    assert closed["markColor"] == closed["ownerColor"], closed  # the one mark is painted in the owner's token
    assert closed["surfaceHidden"] and closed["expanded"] == "false"
    trigger(page).click()
    opened = wait_facts(page, "main", lambda f: len(f["rows"]) == 7 and row(f, "rw-unknown")["name"]
                        == "Reconcile the import ledger", "seven named rows")
    evidence("main-states", opened)
    capture(page, "main-states-open")
    ids = [item["id"] for item in opened["rows"]]
    assert ids[:2] == ["rw-ask", "rw-live"], "the owner's turn first, then moving work"
    assert ids[-1] == "rw-unknown", "unknown work goes last"
    by = {item["id"]: item for item in opened["rows"]}
    # Each row says its work's word and the reason beside it, from the server's projection of these rows.
    expect = {
        "rw-live": ("Working", "", "live"),
        # A model wait no one has to act on continues by itself: Waiting, with its reason, and nothing amber.
        "rw-access": ("Waiting", "Waiting for the model to become available", "held"),
        # A Pause still settling: neutral ink. Its press declared nobody (this transport records no author), so its
        # line names nobody either; the word never carries a who.
        "rw-pausing": ("Pausing…", "", "held"),
        "rw-failfin": ("Stopped", "Finalizing…", "stopped"),
        "rw-unknown": ("Activity unconfirmed", "", "unknown"),
        "rw-queued": ("Queued", "", "queued"),
        "rw-ask": ("Waiting for your answer", "", "wait"),
    }
    for task_id, (word, secondary, tone) in expect.items():
        assert (by[task_id]["word"], by[task_id]["secondary"], by[task_id]["tone"]) == (word, secondary, tone), by[task_id]
    focus_lines = page.evaluate("""() => Object.fromEntries([...document.querySelectorAll('#page-chat .rw-row')]
        .map(r => [r.dataset.id, (r.querySelector('.rw-focus:not([hidden])')?.textContent || '').trim()]))""")
    assert focus_text in focus_lines["rw-live"] and focus_lines["rw-queued"] == "", focus_lines
    # An access wait is not an answer wait: only the waited question offers View question.
    assert [item["id"] for item in opened["rows"] if item["question"]] == ["rw-ask"]
    assert by["rw-ask"]["name"].startswith("Reply to “Please check which evidence"), by["rw-ask"]
    assert by["rw-ask"]["target"] == "card", "the owner's own message is the row's place"
    # Names: the card's coined name whole in the DOM; census-only work reads its detail; else a neutral name.
    assert by["rw-live"]["name"] == LONGER_NAME and by["rw-live"]["target"] == "card"
    assert by["rw-live"]["label"].startswith(f"Go to task: {LONGER_NAME}, Working")
    # A row whose card is not loaded claims nothing about where its message is until a press asks the room's
    # history (DESIGN "Room work status"); every row's second line is its state (5A).
    assert by["rw-unknown"]["target"] == "history" and by["rw-unknown"]["label"].startswith("Open: "), by["rw-unknown"]
    assert "loaded" not in by["rw-unknown"]["label"] and "loaded" not in by["rw-unknown"]["state"]
    assert by["rw-unknown"]["state"].startswith("Activity unconfirmed")
    assert page.locator("#page-chat .rw-place").count() == 0
    assert by["rw-queued"]["name"].startswith("Task"), by["rw-queued"]
    # One mark per row, its work's shape; an outcome's dot beside its word; the owner's amber dot where a question waits.
    assert [by[key]["mark"] for key in ("rw-live", "rw-pausing", "rw-queued", "rw-access", "rw-unknown", "rw-failfin",
            "rw-ask")] == ["moving ink", "moving ink", "still ink", "still ink", "ring ink", "dot neutral", "dot owner"], by
    for task_id in ("rw-live", "rw-unknown", "rw-queued", "rw-ask"):
        assert by[task_id]["more"] and by[task_id]["moreId"] == task_id, by[task_id]

    # Two lines at rest; keyboard focus shows the whole name; the row's ⋯ never grows it under the pointer.
    heights = page.evaluate("""() => { const name = document.querySelector('#page-chat .rw-row[data-id="rw-live"] .rw-name');
        return { rest: name.getBoundingClientRect().height, line: parseFloat(getComputedStyle(name).lineHeight) }; }""")
    assert heights["rest"] <= heights["line"] * 2 + 1, heights
    row_main(page, "rw-ask").focus()
    page.keyboard.press("ArrowDown")
    focused = wait_facts(page, "main", lambda f: f["active"]["row"] == "rw-live", "keyboard focus on the long row")
    grown = page.evaluate("""() => document.querySelector('#page-chat .rw-row[data-id="rw-live"] .rw-name')
        .getBoundingClientRect().height""")
    if room_ui["engine"] == "chromium":  # WebKit's :focus-visible after a programmatic focus is engine-specific
        assert row(focused, "rw-live")["reading"] == "1" and grown > heights["rest"] + 1, (focused, grown, heights)
    capture(page, "main-states-long-name-focus")

    # A card-less row asks the room's history on an explicit press, never a hover, and says what it found:
    # here the saved history holds no message of it, so it opens its details (finished work included later).
    # The press comes while the long row above holds keyboard focus and its whole name, and blurs it. Nothing may
    # move under the pointer: a fold at mouse-down moved the pressed row up from under it (36 px with wider fonts)
    # and the click landed on the list. A press folds nothing.
    page.evaluate(_PRESS_RECORDER, ["rw-live", "rw-unknown"])
    row_main(page, "rw-unknown").click()
    detail = wait_facts(page, "main", lambda f: "No message" in row(f, "rw-unknown")["detail"], "an unloaded row's lookup")
    press = page.evaluate("() => window.__rwPress")
    assert press["pointerdown"] == press["click"], press
    assert row(detail, "rw-live")["reading"] == row(focused, "rw-live")["reading"], "a press leaves the long row as it was"
    assert transport.around_reads == ["task:rw-unknown"]
    assert row(detail, "rw-unknown")["expanded"] == "true" and row(detail, "rw-unknown")["open"]
    assert row(detail, "rw-unknown")["detail"].startswith("WhereNo message yet.")
    assert row(detail, "rw-unknown")["label"].startswith("Details: ")
    assert "Not in loaded messages" not in json.dumps(detail) and "cannot take you to it" not in json.dumps(detail)
    assert row(detail, "rw-unknown")["detail"].endswith("WhatA task"), "label and words (textContent joins them)"
    assert not detail["surfaceHidden"]
    assert transport.decision_posts() == [] and transport.posts == []
    if room_ui["engine"] == "chromium":  # keyboard reading needs :focus-visible, engine-specific after a focus()
        # Keyboard focus reading another row folds the long one; the list never holds two grown names.
        page.keyboard.press("ArrowUp")
        moved = wait_facts(page, "main", lambda f: f["active"]["row"] not in ("rw-unknown", "rw-live"),
                           "keyboard focus on the row above")
        assert row(moved, "rw-live")["reading"] == "0", moved
        # A ⋯ pressed while a name is grown opens its menu on a button that stays where it was pressed.
        row_main(page, "rw-ask").focus()
        page.keyboard.press("ArrowDown")
        wait_facts(page, "main", lambda f: row(f, "rw-live")["reading"] == "1", "the long row grown again")
        page.evaluate(_ANCHOR_AT_CLICK, "rw-unknown")
        page.locator("#page-chat .rw-row[data-id='rw-unknown'] .rw-more").click()
        menu = page.locator("body > .task-control-menu")
        menu.wait_for(state="visible")
        page.evaluate(_SETTLE_FRAMES)
        anchor = page.evaluate("() => ({ click: window.__rwAnchor.click, now: window.__rwAnchor.now() })")
        assert anchor["click"] == anchor["now"] and menu.is_visible(), anchor
        # Pressing the grown row itself near its bottom edge, with that menu still open: the menu closes and hands
        # focus back to its ⋯ a moment later, inside a press a person holds; the row stays whole until the click
        # goes to its card.
        page.evaluate(_PRESS_RECORDER, ["rw-live"])
        box = row_main(page, "rw-live").bounding_box()
        page.mouse.move(box["x"] + 12, box["y"] + box["height"] - 4)
        page.mouse.down()
        page.wait_for_timeout(150)
        page.mouse.up()
        wait_facts(page, "main", lambda f: f["surfaceHidden"], "the grown row's press went to its card")
        press = page.evaluate("() => window.__rwPress")
        assert press["pointerdown"] == press["click"], press
    evidence("main-states-console", transport.console)


# ------------------------------------------------------------------------------------------------
# Exact id and attempt; the shared controls; partial census; disconnect; finish while open.

def test_controls_follow_the_exact_attempt_partial_census_disconnect_and_finish(room_ui):
    history = {1: [*reading(8), progress("rw-live", "Comparing the cited pages.", 30, suggested_name="Compare the cited pages")]}
    transport = Transport(room_ui["page"], history=history, details={
        "rw-other": {"task_id": "rw-other", "status": "running", "suggested_name": "Index the archived notes"}},
        activities=[activity("rw-live"), activity("rw-other")])
    page = open_app(room_ui, transport)
    trigger(page).click()
    wait_facts(page, "main", lambda f: len(f["rows"]) == 2 and row(f, "rw-other")["name"] == "Index the archived notes",
               "two named rows")
    more = page.locator("#page-chat .rw-row[data-id='rw-live'] .rw-more")

    # A new attempt of the same id never inherits the menu opened for the previous one.
    more.click()
    page.locator("body > .task-control-menu").wait_for(state="visible")
    assert more.get_attribute("aria-expanded") == "true"
    transport.set("rw-live", task_attempt=2)
    transport.refresh()
    attempt = wait_facts(page, "main", lambda f: f["menu"] is None, "the old attempt's menu closed")
    assert row(attempt, "rw-live")["more"], "the new attempt keeps its own controls"

    # Pause from the row reaches the exact id; Resume is the row's own button for that id.
    more.click()
    menu = page.locator("body > .task-control-menu")
    menu.wait_for(state="visible")
    assert menu.evaluate("n => [...n.querySelectorAll('.task-control-item')].map(i => i.dataset.taskControl)") == [
        "finalize", "hurry", "pause", "stop_now"]
    menu.locator('[data-task-control="pause"]').click()
    page.wait_for_function("() => [...document.querySelectorAll('.toast')].some(t => t.textContent.includes('Pausing'))")
    assert [path for path, _ in transport.posts] == ["/api/tasks/rw-live/pause"], transport.posts
    assert transport.posts[0][1].get("request_id"), transport.posts
    transport.set("rw-live", phase="budget_pausing", pause_cause="owner")
    transport.refresh()
    # The row says the work's word; a press this transport records no author for names nobody beside it, and a
    # Pause is never amber.
    wait_facts(page, "main", lambda f: (row(f, "rw-live")["word"], row(f, "rw-live")["secondary"]) == ("Pausing…", ""),
               "Pausing in place")
    transport.set("rw-live", phase="budget_paused")
    transport.refresh()
    paused = wait_facts(page, "main", lambda f: row(f, "rw-live")["resume"], "Resume on the paused row")
    assert (row(paused, "rw-live")["word"], row(paused, "rw-live")["secondary"], row(paused, "rw-live")["tone"]) == (
        "Paused", "", "held"), row(paused, "rw-live")
    page.locator("#page-chat .rw-row[data-id='rw-live'] .rw-pill-resume").click()
    page.wait_for_function("() => [...document.querySelectorAll('.toast')].some(t => t.textContent.includes('Resuming'))")
    assert [path for path, _ in transport.posts] == ["/api/tasks/rw-live/pause", "/api/tasks/rw-live/resume"]
    transport.set("rw-live", phase="working", pause_cause=None)
    transport.refresh()
    wait_facts(page, "main", lambda f: row(f, "rw-live")["word"] == "Working" and not row(f, "rw-live")["resume"],
               "working again without Resume")

    # A partial census confirms only what it lists: the rest stays, unconfirmed and without controls.
    row_main(page, "rw-other").click()
    transport.complete = False
    transport.drop("rw-other")
    transport.refresh()
    partial = wait_facts(page, "main", lambda f: row(f, "rw-other")["tone"] == "unknown", "an unconfirmed row")
    evidence("partial", partial)
    assert partial["note"] == "Not all current work could be confirmed; this list may be incomplete."
    assert not row(partial, "rw-other")["more"] and "Why no controls" in row(partial, "rw-other")["detail"]
    assert row(partial, "rw-live")["more"], "a listed row stays confirmed"
    capture(page, "partial-census")

    # A socket interruption: the last known rows stay, unconfirmed, without controls, and say so.
    transport.complete = True
    transport.activities.append(activity("rw-other"))
    transport.refresh()
    wait_facts(page, "main", lambda f: row(f, "rw-other")["more"], "both confirmed again")
    count = transport.disconnect(hold_reconnect=True)
    offline = wait_facts(page, "main", lambda f: f["tone"] == "offline" and f["note"].startswith("Reconnecting"),
                         "the reconnecting note while the socket is closed")
    evidence("offline", offline)
    assert offline["note"] == "Reconnecting — showing the last known state."
    assert all(item["tone"] == "unknown" and not item["more"] and not item["resume"] for item in offline["rows"]), offline
    assert [item["id"] for item in offline["rows"]] == ["rw-live", "rw-other"], "order holds while open"
    capture(page, "offline-open")
    transport.await_reconnect(count, release_held=True)
    transport.refresh()
    online = wait_facts(page, "main", lambda f: not f["note"] and all(item["more"] for item in f["rows"]),
                        "controls back after reconnect")
    assert [item["tone"] for item in online["rows"]] == ["live", "live"], online

    # Finish while open: names and opened details survive; controls go; outcome only where known.
    transport.details["rw-live"] = {"task_id": "rw-live", "status": "completed", "task_attempt": 2, "suggested_name": "Compare the cited pages"}
    transport.details["rw-other"] = {"task_id": "rw-other", "status": "completed", "suggested_name": "Index the archived notes"}
    transport.activities = []
    transport.refresh()
    done = wait_facts(page, "main", lambda f: all(item["settled"] for item in f["rows"])
                      and row(f, "rw-live")["word"] == "Done", "both rows settled", timeout=30)
    evidence("finished-open", done)
    capture(page, "finished-open")
    live, other = row(done, "rw-live"), row(done, "rw-other")
    assert live["name"] == "Compare the cited pages" and live["tone"] == "done" and live["target"] == "card", live
    assert other["name"] == "Index the archived notes" and other["word"] == "No longer listed as active", other
    assert other["open"] and "no longer listed as active; its outcome is not known here" in other["detail"].lower(), other
    assert not any(item["more"] or item["resume"] or item["question"] for item in done["rows"]), done
    # Closed by Escape from inside, Main keeps no finished list, and the keyboard reader keeps a focus: the status,
    # which still opens the list for the room's commands (Search this chat), never for those rows.
    row_main(page, "rw-live").focus()
    page.keyboard.press("Escape")
    gone = wait_facts(page, "main", lambda f: f["surfaceHidden"], "no finished list in Main")
    assert not gone["disabled"] and gone["active"]["isTrigger"], gone
    assert gone["rows"] == [] or all(item["settled"] for item in gone["rows"])
    assert transport.decision_posts() == []
    focus = page.evaluate("() => document.activeElement === document.body || !document.activeElement ? 'body'"
                          " : `${document.activeElement.tagName}.${document.activeElement.className}`")
    evidence("focus-after-escape-on-finished-list", focus)
    assert focus != "body", "Escape on a list of finished work dropped focus to the document"
    trigger(page).click()
    again = wait_facts(page, "main", lambda f: not f["surfaceHidden"], "the list for its commands")
    assert again["rows"] == [] and again["note"] == "Nothing running or queued.", again
    assert again["groups"] == ["Room commands"], again
    page.keyboard.press("Escape")


# ------------------------------------------------------------------------------------------------
# Parent hypothesis 1: an open shared menu never outlives the census state it was opened for.

FULL_MENU = ["finalize", "hurry", "pause", "stop_now"]
# The row a dropped socket leaves until a census answers again: kept, unconfirmed, without a reason or controls.
UNCONFIRMED = {"word": "Activity unconfirmed", "secondary": "", "tone": "unknown", "more": False}
RECONNECTING = "Reconnecting — showing the last known state."


@pytest.mark.parametrize("ending", ["finished", "offline"])
@pytest.mark.parametrize("subject", ["card", "cardless"])
def test_open_task_menu_never_outlives_its_census_state(room_ui, subject, ending):
    """The shared menu opened from a row is for that row's state when it opened. Pausing keeps a retry of Pause;
    Paused offers only Stop now (Resume is the row's own button); a finished or offline row offers nothing.
    A stale menu must go (or match) by the frame the row first says its new state and in every frame after it, and a
    withdrawn Pause or Hurry pressed in it must post nothing (the menu calls them before any caller guard)."""
    task_id = "rw-live" if subject == "card" else "rw-far"
    history = {1: [*reading(6), *([progress("rw-live", "Comparing the cited pages.", 30,
                                            suggested_name="Compare the cited pages")] if subject == "card" else [])]}
    transport = Transport(room_ui["page"], history=history, activities=[activity(task_id)], details={
        "rw-far": {"task_id": "rw-far", "status": "running", "suggested_name": "Index the archived notes"}})
    page = open_app(room_ui, transport)
    trigger(page).click()
    # Each subject's own row, shown with its controls, before any menu opens: a loaded card's row goes to that card,
    # under the card's name; a card-less row can only look its message up in the room's history, named by its detail.
    target, name = ("card", "Compare the cited pages") if subject == "card" else ("history", "Index the archived notes")
    wait_facts(page, "main", lambda f: not f["surfaceHidden"] and row(f, task_id) and row(f, task_id)["more"]
               and (row(f, task_id)["target"], row(f, task_id)["name"]) == (target, name), f"the {subject} row")
    selector = f"#page-chat .rw-row[data-id='{task_id}']"
    more = page.locator(f"{selector} .rw-more")
    observed: dict = {}
    problems = []
    count = None
    withheld = None  # from the offline drop until the reopened socket's census is judged

    def census_read(route):
        if withheld is None:
            transport._state(route)
        else:
            withheld.append(route)

    def open_menu():
        if facts(page)["menu"] is None:
            more.click()
            page.locator("body > .task-control-menu").wait_for(state="visible")
        return facts(page)["menu"]

    def transition(label, change, *, opened, holds, menus):
        """The row from before `change` to `_FRAMES_AFTER` frames past the first frame in which it differs. As the
        recording starts, the menu `opened` stands drawn on this row's own ⋯ (a menu already gone proves nothing); the
        first frame that differs and every one after it (returned) must have `holds` and show one of `menus`, and the
        change posts nothing."""
        posted = len(transport.posts)
        base = page.evaluate(_FRAME_RECORDER, [selector, _FRAMES_AFTER])
        observed[label] = {"base": base}
        assert (base["menu"], base["menuShown"], base["owned"]) == (opened, True, True), (
            f"{label}: the row's own menu {opened} was not open and drawn as the change began", base)
        change()
        run = recorded_frames(page, label)
        shown = run["frames"][run["first"]:]
        broken = [frame for frame in shown
                  if frame["menu"] not in menus or any(frame[key] != value for key, value in holds.items())]
        observed[label].update({"before": run["frames"][:run["first"]][-3:], "frames": shown,
                                "posts": transport.posts[posted:]})
        if broken:
            problems.append(f"{label}: {len(broken)} of the {len(shown)} frames from the first that says it do not "
                            f"hold it (a stale line, ⋯ or menu): {broken[:3]}")
        if transport.posts[posted:]:
            problems.append(f"{label}: the change posted {transport.posts[posted:]}")
        return shown

    def census(**fields):
        def change():
            transport.set(task_id, **fields)
            transport.refresh()
        return change

    def press_stale(stage, menu_items):
        """A stale menu's consequence: its Hurry/Pause run before any caller guard and post."""
        forbidden = ("hurry",) if stage == "pausing" else ("hurry", "pause")
        action = next((name for name in forbidden if name in (menu_items or [])), "")
        if not action:
            return
        posted = len(transport.posts)
        page.locator(f'body > .task-control-menu [data-task-control="{action}"]').click(force=True)
        page.wait_for_timeout(600)
        observed[f"pressed_{stage}"] = {"action": action, "posts": transport.posts[posted:]}
        if transport.posts[posted:]:
            problems.append(f"{stage}: a stale menu's {action} posted {transport.posts[posted:]}")

    try:
        assert open_menu() == FULL_MENU
        # Pausing retains the coalescing Pause retry, but withdraws Hurry and Wrap up.
        transition("pausing", census(phase="budget_pausing", pause_cause="owner"), opened=FULL_MENU,
                   holds={"word": "Pausing…", "secondary": ""}, menus=(None, ["pause", "stop_now"]))
        press_stale("pausing", facts(page)["menu"])
        assert open_menu() == ["pause", "stop_now"], "a fresh menu keeps the accepted Pause retry"
        posted = len(transport.posts)
        page.locator('body > .task-control-menu [data-task-control="pause"]').click()
        page.wait_for_function("() => [...document.querySelectorAll('.toast')].some(t => t.textContent.includes('Pausing'))")
        assert [path for path, _ in transport.posts[posted:]] == [f"/api/tasks/{task_id}/pause"]
        assert transport.posts[-1][1].get("request_id"), transport.posts[-1]
        # Hover pauses a toast's lifetime (#2193); move away so it expires while the Work list stays open.
        notice = page.locator('#toast-stack .toast').filter(has_text="Pausing:")
        page.mouse.move(0, 0)
        notice.wait_for(state="detached")
        assert open_menu() == ["pause", "stop_now"]
        # Paused: a fresh open offers only Stop now (Resume is the row's own button); the old menu must go or match.
        transition("paused", census(phase="budget_paused"), opened=["pause", "stop_now"],
                   holds={"word": "Paused", "secondary": ""}, menus=(None, ["stop_now"]))
        press_stale("paused", facts(page)["menu"])
        assert open_menu() == ["stop_now"]
        if facts(page)["menu"]:
            page.keyboard.press("Escape")

        # Working again, a fresh menu; then the row ends while it is open.
        transport.set(task_id, phase="working", pause_cause=None)
        transport.refresh()
        wait_facts(page, "main", lambda f: row(f, task_id)["word"] == "Working" and row(f, task_id)["more"], "working")
        assert open_menu() == FULL_MENU
        if ending == "finished":
            def end():
                transport.details[task_id] = {"task_id": task_id, "status": "completed"}
                transport.drop(task_id)
                transport.refresh()
            transition("ended", end, opened=FULL_MENU, holds={"settled": "1", "more": False}, menus=(None,))
        else:
            page.route("**/api/state*", census_read)

            def end():
                # Keep the socket closed through every recorded offline frame, even on a slow runner.
                nonlocal count, withheld
                withheld = []
                count = transport.disconnect(hold_reconnect=True)
            shown = transition("ended", end, opened=FULL_MENU, holds=UNCONFIRMED, menus=(None,))
            assert len(shown) == 1 + _FRAMES_AFTER
            if shown[0]["note"] != RECONNECTING:
                problems.append(f"offline: the row changed without the list saying it reconnects: {shown[0]}")
            assert not page.evaluate("window.__ouroWs.isConnected()") and len(transport.sockets) == count
        stale = facts(page)["menu"]
        observed["stale_menu_after_end"] = stale
        if stale is not None:
            problems.append(f"{ending}: a menu outlived its row (now {stale})")
        press_stale(ending, stale)
        assert not problems, problems
        capture(page, f"menu-lifetime-{subject}-{ending}")
        if count is not None:  # answered, a census confirms the row again, with its controls and no menu
            posted = len(transport.posts)
            with page.expect_request(lambda request: request.method == "GET" and urlparse(request.url).path == "/api/state"
                                     and len(transport.sockets) > count) as request:
                transport.await_reconnect(count, release_held=True)
            setup_browser.held_route(page, lambda: withheld, request.value, "GET")
            awaiting = wait_facts(page, "main", lambda f: f["note"] != RECONNECTING,
                                  "the open socket, with its census still held")
            observed["awaiting_census"] = awaiting
            pending_row = row(awaiting, task_id)
            assert not awaiting["surfaceHidden"] and awaiting["menu"] is None and pending_row, awaiting
            assert all(pending_row[key] == expected for key, expected in UNCONFIRMED.items()), pending_row
            assert not transport.posts[posted:], transport.posts[posted:]
            capture(page, f"menu-lifetime-{subject}-awaiting-census")

            reads, withheld = withheld, None
            for route in reads:
                transport._state(route)
            again = wait_facts(page, "main", lambda f: row(f, task_id) and row(f, task_id)["word"] == "Working"
                               and row(f, task_id)["more"], "the row confirmed again")
            observed["confirmed"] = again
            assert not again["surfaceHidden"] and again["menu"] is None and row(again, task_id)["tone"] == "live", again
            assert not transport.posts[posted:], transport.posts[posted:]
    finally:
        observed["problems"] = problems
        observed["posts"] = list(transport.posts)
        evidence(f"menu-lifetime-{subject}-{ending}", observed)


# ------------------------------------------------------------------------------------------------
# Parent hypothesis 2: a card-less row's controls never open after close, leaving or going offline.

@pytest.mark.parametrize("leave", ["escape", "outside", "project", "offline"])
def test_cardless_controls_never_open_after_close_leave_or_offline(room_ui, leave):
    """The ⋯ of a card-less row first reads the durable record. When that read lands after the list
    closed (Escape, an outside press), the room was left or the connection went offline, no menu may
    open: not a visible one and not one hung on a hidden anchor (whose Pause would still post)."""
    transport = Transport(room_ui["page"], history={1: reading(6), 42: reading(2, 0, "Project")},
                          projects=[PROJECT], details={"rw-far": {"task_id": "rw-far", "status": "running",
                                                                  "suggested_name": "Index the archived notes"}},
                          activities=[activity("rw-far")])
    page = open_app(room_ui, transport)
    trigger(page).click()
    wait_facts(page, "main", lambda f: row(f, "rw-far") and row(f, "rw-far")["name"] == "Index the archived notes",
               "the card-less row")
    transport.hold.add("rw-far")
    with page.expect_request(lambda request: urlparse(request.url).path == "/api/tasks/rw-far") as read:
        page.locator("#page-chat .rw-row[data-id='rw-far'] .rw-more").click()
    # The press's strict detail read is held before anything leaves.
    held = setup_browser.held_route(page, lambda: [route for _, route in transport.held], read.value, "GET")
    assert facts(page)["menu"] is None
    count = None
    if leave == "escape":
        page.keyboard.press("Escape")
        wait_facts(page, "main", lambda f: f["surfaceHidden"], "the list closed")
    elif leave == "outside":
        box = page.locator("#chat-messages").bounding_box()
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] - 40)
        wait_facts(page, "main", lambda f: f["surfaceHidden"], "the list closed by an outside press")
    elif leave == "project":
        open_project(page, PROJECT)
        wait_facts(page, "main", lambda f: f["surfaceHidden"], "the list closed by leaving")
    else:
        count = transport.disconnect(hold_reconnect=True)
        wait_facts(page, "main", lambda f: f["tone"] == "offline" and (f["note"] == RECONNECTING or f["surfaceHidden"]),
                   "offline before the held detail is released")
    # Only a valid held detail ends the recording. In the offline case it arrives while the socket is still closed.
    parsed, frames = release_and_record(transport, held, "rw-far", "#page-chat .rw-row[data-id='rw-far']")
    expanded = page.evaluate("() => document.querySelector(\"#page-chat .rw-row[data-id='rw-far'] .rw-more\")"
                             "?.getAttribute('aria-expanded') ?? null")
    evidence(f"cardless-{leave}", {"frames": frames, "read": parsed, "facts": facts(page), "expanded": expanded})
    assert all(frame["menu"] is None for frame in frames), (
        "a menu opened after " + leave, [f for f in frames if f["menu"]][:3])
    assert page.locator(".task-control-menu").count() == 0
    assert expanded in (None, "false"), ("the ⋯ claims an open menu", expanded)
    assert transport.posts == []
    if count is not None:
        transport.await_reconnect(count, release_held=True)


# ------------------------------------------------------------------------------------------------
# View question: the exact question, never an answer; Main proves its room; Project still matches.

def test_view_question_reaches_the_exact_question_and_proves_its_room(room_ui):
    rows = [owner(ASK_TEXT, "cm-ask", 0), *reading(12, 1)]
    stamped = {"rw-nostamp": {}, "rw-elsewhere": {"chat_id": 2}, "rw-project-stamp": {"chat_id": 1, "project_id": "x",
               "question_room": {"state": "known", "chat_id": 99, "project_id": "x"}}}  # converted, not contextual
    transport = Transport(room_ui["page"], history={1: rows, 42: reading(4, 0, "Project")}, projects=[PROJECT], details={
        "rw-ask": quiz_detail("rw-ask", "q-main", "Which evidence should the weekly summary cite first?", chat_id=1),
        **{task_id: quiz_detail(task_id, f"q-{task_id}", f"Question of {task_id}", **stamp)
           for task_id, stamp in stamped.items()},
        "p-ask": quiz_detail("p-ask", "q-proj", "Which archive goes first?", project_id=PROJECT["id"], chat_id=42),
        "p-wrong": quiz_detail("p-wrong", "q-wrong", "A question of another Project", project_id="other", chat_id=42),
    }, activities=[
        activity("rw-ask", kind="direct_chat", client_message_id="cm-ask", **waited("q-main")),
        *[activity(task_id, **waited(f"q-{task_id}")) for task_id in stamped],
        activity("p-ask", chat_id=42, project_id=PROJECT["id"], **waited("q-proj")),
        activity("p-wrong", chat_id=42, project_id=PROJECT["id"], **waited("q-wrong")),
    ])
    page = open_app(room_ui, transport, viewport={"width": 1100, "height": 722})
    reading_at = place_main_reader(page, 0.45)
    assert page.locator("#chat-messages .chat-quiz-card").count() == 0, "the question is outside the loaded history"
    page.locator("#chat-input").fill("Draft stays for Main")
    trigger(page).click()
    wait_facts(page, "main", lambda f: row(f, "rw-ask") and row(f, "rw-ask")["question"], "View question")
    capture(page, "question-open")
    page.locator("#page-chat .rw-row[data-id='rw-ask'] .rw-pill-question").click()
    card = page.locator('#chat-messages .chat-quiz-card[data-task-id="rw-ask"][data-quiz-id="q-main"]')
    card.wait_for(state="visible")
    page.wait_for_function("() => document.activeElement?.classList.contains('chat-quiz-question')")
    landed = page.evaluate("""() => { const card = document.querySelector('.chat-quiz-card[data-quiz-id="q-main"]');
        const feed = document.querySelector('#chat-messages'); const box = card.getBoundingClientRect(), view = feed.getBoundingClientRect();
        return { focusInCard: card.contains(document.activeElement), focusClass: document.activeElement.className,
            comment: card.querySelector('.chat-quiz-comment')?.value ?? null,
            selected: [...card.querySelectorAll('.chat-quiz-option')].filter(b => b.getAttribute('aria-pressed') === 'true'
                || b.classList.contains('selected')).length,
            enabled: [...card.querySelectorAll('.chat-quiz-option')].filter(b => !b.disabled).length,
            visible: box.bottom > view.top && box.top < view.bottom }; }""")
    evidence("question-landed", landed)
    assert landed["focusInCard"] and "chat-quiz-question" in landed["focusClass"], landed
    assert landed["comment"] in ("", None) and landed["selected"] == 0 and landed["enabled"] == 2, landed
    assert landed["visible"], landed
    # The list is closed at once and folds away (the Shade's own motion) before it is hidden.
    after = wait_facts(page, "main", lambda f: f["surfaceHidden"], "the list folded away")
    assert after["back"] == "Back to reading", after
    assert page.locator("#chat-input").input_value() == "Draft stays for Main"
    assert transport.decision_posts() == [], "View question answers nothing"
    capture(page, "question-landed")
    page.locator("#page-chat .rw-back").click()
    wait_for_reading(page, reading_at, tolerance=40, back_hidden=True)

    # A Main question whose detail does not prove Main's exact chat is not rendered.
    for task_id in stamped:
        trigger(page).click()
        wait_facts(page, "main", lambda f, t=task_id: row(f, t) and row(f, t)["question"], f"View question of {task_id}")
        page.locator(f"#page-chat .rw-row[data-id='{task_id}'] .rw-pill-question").click()
        page.wait_for_function("() => [...document.querySelectorAll('.toast')].some(t => t.textContent.includes('Question unavailable'))")
        page.wait_for_timeout(200)
        assert page.locator(f'.chat-quiz-card[data-task-id="{task_id}"]').count() == 0, task_id
        assert facts(page)["back"] == "", f"no Back to reading after a refused reveal ({task_id})"
        page.evaluate("() => document.querySelectorAll('.toast').forEach(t => t.remove())")

    # A Project question still proves its Project.
    open_project(page, PROJECT)
    trigger(page, "project").click()
    wait_facts(page, "project", lambda f: row(f, "p-ask") and row(f, "p-ask")["question"], "the Project's View question")
    assert {item["id"] for item in facts(page, "project")["rows"]} == {"p-ask", "p-wrong"}
    page.locator("#project-panel .rw-row[data-id='p-ask'] .rw-pill-question").click()
    page.locator('#project-panel .chat-quiz-card[data-task-id="p-ask"][data-quiz-id="q-proj"]').wait_for(state="visible")
    page.wait_for_function("() => document.activeElement?.classList.contains('chat-quiz-question')")
    trigger(page, "project").click()
    wait_facts(page, "project", lambda f: row(f, "p-wrong") and row(f, "p-wrong")["question"], "the other question")
    page.locator("#project-panel .rw-row[data-id='p-wrong'] .rw-pill-question").click()
    page.wait_for_function("() => [...document.querySelectorAll('.toast')].some(t => t.textContent.includes('Question unavailable'))")
    assert page.locator('.chat-quiz-card[data-task-id="p-wrong"]').count() == 0
    assert transport.decision_posts() == []


# ------------------------------------------------------------------------------------------------
# A late question read: after a gesture it never steals reading; after leaving it never reveals or
# offers Back to reading (parent hypothesis 3).

# The reader's wheel, observed on the feed: a point where the feed itself is hit (the open list floats over its top,
# the composer over its foot), then whether the feed got the wheel, where it stood and stands, and whether the motion is
# over by the reading module's own measure (chat_reading_position.js HELD_FRAMES: after a wheel's glide, that many
# frames without a scroll, the last scroll's own frame not one of them).
_WHEEL_REST_FRAMES = 12
_WHEEL_WATCH = """(restFrames) => {
    const feed = document.getElementById('chat-messages'), box = feed.getBoundingClientRect();
    const x = Math.round(box.left + box.width / 2), middle = Math.round(box.top + box.height / 2), ys = [];
    for (let step = 0; step < box.height / 2; step += 8) ys.push(middle + step, middle - step);
    const y = ys.find((at) => feed.contains(document.elementFromPoint(x, at)));
    if (y === undefined) return null;
    const watch = window.__rwWheel = { from: feed.scrollTop, at: feed.scrollTop, wheels: 0, scrolls: 0, rested: false };
    const wheel = () => { watch.wheels += 1; }, scroll = () => { watch.scrolls += 1; };
    feed.addEventListener('wheel', wheel, { passive: true });
    feed.addEventListener('scroll', scroll, { passive: true });
    let seen = watch.scrolls, quiet = 0;
    const frame = () => {
        quiet = watch.scrolls === seen ? quiet + 1 : 0;
        seen = watch.scrolls;
        watch.at = feed.scrollTop;
        if (watch.wheels && watch.scrolls && quiet >= restFrames) {
            watch.rested = true;
            feed.removeEventListener('wheel', wheel);
            feed.removeEventListener('scroll', scroll);
            return;
        }
        requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
    return [x, y];
}"""


@pytest.mark.parametrize("interrupt", ["wheel", "project", "project-and-back", "socket-reopen"])
def test_late_question_read_never_steals_reading_or_offers_back(room_ui, interrupt):
    rows = [owner(ASK_TEXT, "cm-ask", 0), *reading(14, 1)]
    transport = Transport(room_ui["page"], history={1: rows, 42: reading(3, 0, "Project")}, projects=[PROJECT], details={
        "rw-ask": quiz_detail("rw-ask", "q-main", "Which evidence should the weekly summary cite first?", chat_id=1)},
        activities=[activity("rw-ask", kind="direct_chat", client_message_id="cm-ask", **waited("q-main"))])
    page = open_app(room_ui, transport, viewport={"width": 1100, "height": 722})
    feed = page.locator("#chat-messages")

    reading_at = place_main_reader(page, 0.4)
    trigger(page).click()
    wait_facts(page, "main", lambda f: row(f, "rw-ask") and row(f, "rw-ask")["question"], "View question")
    transport.hold.add("rw-ask")
    with page.expect_request(lambda request: urlparse(request.url).path == "/api/tasks/rw-ask") as read:
        page.locator("#page-chat .rw-row[data-id='rw-ask'] .rw-pill-question").click()
    # The question's read is held before the gesture.
    held = setup_browser.held_route(page, lambda: [route for _, route in transport.held], read.value, "GET")
    wheeled = None
    if interrupt == "socket-reopen":
        assert abs(feed.evaluate("el => el.scrollTop") - reading_at) <= 2, "the held read has not moved the reader"
        count = transport.disconnect(hold_reconnect=True)
        wait_facts(page, "main", lambda f: f["tone"] == "offline", "the prior connection withdrawn")

        def reconnect_history(request):
            url = urlparse(request.url)
            query = parse_qs(url.query)
            return url.path == "/api/chat/history" and "chat_id" not in query and query.get("reason") == ["reconnect"]

        reconnect_routes = []
        page.route("**/api/chat/history*", lambda route: reconnect_routes.append(route)
                   if reconnect_history(route.request) else route.fallback())
        with page.expect_request(reconnect_history) as recent:
            transport.await_reconnect(count, release_held=True)
        history = setup_browser.held_route(page, lambda: reconnect_routes, recent.value, "GET")
        wait_facts(page, "main", lambda f: f["tone"] == "updating", "the room catching up with the history still held")

        # A later census asks with this binding revision only after the page sequencer applied the fresh body.
        # The empty map marks the read without changing any work, question, message or selection.
        revision = "test-post-reconnect-census"

        def reconnect_state(route):
            body = transport.body()
            turn = body["rooms"]["1"]["turn"]
            assert any(item.get("task_id") == "rw-ask" and item.get("quiz_id") == "q-main" for item in turn), turn
            route.fulfill(json={**body, "task_bindings": {}, "task_bindings_revision": revision})

        def applied_census(request):
            url = urlparse(request.url)
            return url.path == "/api/state" and parse_qs(url.query).get("bindings_since") == [revision]

        with page.expect_request(applied_census):
            page.route("**/api/state*", reconnect_state)
            with page.expect_response(lambda response: response.request is recent.value) as answered:
                transport._history(history)
            assert answered.value.ok and answered.value.finished() is None
        wait_facts(page, "main", lambda f: f["tone"] == "wait", "the question after the reconnect history settled")
        assert "Retry" not in page.locator("#chat-scroll-bottom").get_attribute("aria-label")
        assert abs(feed.evaluate("el => el.scrollTop") - reading_at) <= 2, "reconnect kept the original place"
    elif interrupt == "wheel":
        # The reader's own wheel reaches the feed and moves it, and that motion is over before the held read answers.
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

        point = page.evaluate(_WHEEL_WATCH, _WHEEL_REST_FRAMES)
        assert point, "no point of the feed takes a wheel: the open list and the composer cover it"
        page.mouse.move(*point)
        page.mouse.wheel(0, -500)
        try:
            page.wait_for_function("() => window.__rwWheel.rested", timeout=20_000)
        except PlaywrightTimeoutError:
            state = page.evaluate("() => window.__rwWheel")
            raise AssertionError(f"the wheel never moved the feed to rest: {state}") from None
        wheeled = page.evaluate("() => window.__rwWheel")
        assert wheeled["at"] < wheeled["from"], ("the wheel did not move the reader up the feed", wheeled)
    else:
        before_project = feed.evaluate("el => el.scrollTop")
        open_project(page, PROJECT)
        if interrupt == "project-and-back":
            page.locator("#project-panel-close").click()
            page.wait_for_function("() => document.getElementById('project-panel').hidden")
            settle_frames(page)  # the panel finished leaving; let Main put its saved reading position back
            wait_for_reading(page, before_project)
    position = feed.evaluate("el => el.scrollTop")
    active = page.evaluate("() => document.activeElement?.className || ''")
    parsed, frames = release_and_record(transport, held, "rw-ask", None, quiz_id="q-main")
    result = {"before": position, "after": feed.evaluate("el => el.scrollTop"),
              "active_before": active, "active_after": page.evaluate("() => document.activeElement?.className || ''"),
              "facts": facts(page), "cards": page.locator('.chat-quiz-card[data-quiz-id="q-main"]').count(),
              "read": parsed, "frames": frames, "wheel": wheeled}
    evidence(f"late-question-{interrupt}", result)
    # The wheel has come to rest before the recording. The superseded read must not insert a form even off screen.
    shown = frames if interrupt == "wheel" else frames[parsed["frame"]:]
    wrong = [frame for frame in shown if frame["back"] or frame["questionFocused"]
             or abs(frame["scroll"] - position) > 2 or frame["cards"]]
    assert not wrong, ("a late question disturbed the reading in a painted frame", wrong[:3])
    assert result["facts"]["back"] == "", ("a late read offered Back to reading", result)
    assert "chat-quiz-question" not in result["active_after"], ("a late read took focus", result)
    assert abs(result["after"] - result["before"]) <= 2, ("a late read moved the reader", result)
    assert result["cards"] == 0, ("an interrupted attempt's late read created an answer form", interrupt, result)
    if interrupt == "socket-reopen":
        if facts(page)["surfaceHidden"]:
            trigger(page).click()
        page.locator("#page-chat .rw-row[data-id='rw-ask'] .rw-pill-question").click()
        question = '#chat-messages .chat-quiz-card[data-task-id="rw-ask"][data-quiz-id="q-main"] .chat-quiz-question'
        page.locator(question).wait_for(state="visible")
        page.wait_for_function("selector => document.activeElement?.matches(selector)", arg=question)
        assert page.locator('.chat-quiz-card[data-quiz-id="q-main"]').count() == 1
        capture(page, "header-fresh-question-after-reopen")
    assert transport.decision_posts() == []


def test_a_late_question_lands_and_leaves_the_cursor_where_the_owner_went_on_typing(room_ui):
    """View question while its read is held, then the message field: the question lands, and the next letters go on in
    the message. With the focus left alone the landing takes it (`test_view_question_reaches_the_exact_question…`)."""
    transport = Transport(room_ui["page"], history={1: [owner(ASK_TEXT, "cm-ask", 0), *reading(14, 1)]}, details={
        "rw-ask": quiz_detail("rw-ask", "q-main", "Which evidence should the weekly summary cite first?", chat_id=1)},
        activities=[activity("rw-ask", kind="direct_chat", client_message_id="cm-ask", **waited("q-main"))])
    page = open_app(room_ui, transport, viewport={"width": 1100, "height": 722})
    place_main_reader(page, 0.4)
    trigger(page).click()
    wait_facts(page, "main", lambda f: row(f, "rw-ask") and row(f, "rw-ask")["question"], "View question")
    transport.hold.add("rw-ask")
    with page.expect_request(lambda request: urlparse(request.url).path == "/api/tasks/rw-ask") as read:
        page.locator("#page-chat .rw-row[data-id='rw-ask'] .rw-pill-question").click()
    held = setup_browser.held_route(page, lambda: [route for _, route in transport.held], read.value, "GET")
    page.locator("#chat-input").click()
    page.keyboard.type("Half a ")
    release_and_record(transport, held, "rw-ask", None, quiz_id="q-main")
    page.locator('#chat-messages .chat-quiz-card[data-task-id="rw-ask"][data-quiz-id="q-main"]').wait_for(state="visible")
    page.keyboard.type("message")
    typed = page.locator("#chat-input").evaluate("field => [field.value, field === document.activeElement]")
    assert typed == ["Half a message", True], typed
    assert transport.decision_posts() == []


# ------------------------------------------------------------------------------------------------
# Project: its Shade lists only its room; holds, outside press, close, switch and its latest root.

# The Project bar's one row: its fit, the name's start (its first three letters and an ellipsis in the title's own font),
# the chip with its word shown or yielded, its accessible name and hover text, the room's own status (the one control
# shown: a room left keeps its own, hidden, earlier in the bar) inside its capsule, Panic with its word, and ×.
_PROJECT_BAR_READING = """() => {
    const panel = document.getElementById('project-panel');
    const bar = panel.querySelector('.project-panel-bar');
    const box = (el) => { const r = el.getBoundingClientRect();
        return { x: r.x, right: r.right, top: r.top, bottom: r.bottom, w: r.width, h: r.height }; };
    const whole = (el) => ({ ...box(el), whole: el.scrollWidth <= el.clientWidth + 0.5 });
    const title = bar.querySelector('.app-page-title');
    const style = getComputedStyle(title);
    const pen = document.createElement('canvas').getContext('2d');
    pen.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    const back = bar.querySelector('.shell-back');
    const chip = bar.querySelector('.cx-chip');
    const panic = bar.querySelector('[data-chat-command="panic"]');
    const shown = bar.querySelectorAll('.rw-trigger:not([hidden])');
    return { fit: bar.dataset.fit || '', panel: box(panel), bar: box(bar), capsule: box(bar.querySelector('.app-page-title-row')),
             title: whole(title), start: pen.measureText(`${Array.from(title.textContent.trim()).slice(0, 3).join('')}\\u2026`).width,
             back: back && back.getClientRects().length > 0 ? box(back) : null, triggers: shown.length,
             status: shown.length ? box(shown[0]) : null,
             chip: { ...whole(chip), fit: chip.dataset.fit || '', word: chip.querySelector('.cx-chip-word').getClientRects().length > 0,
                     text: chip.querySelector('.cx-chip-word').textContent, label: chip.getAttribute('aria-label') || '',
                     tip: chip.getAttribute('title') || '' },
             panic: { ...whole(panic), text: panic.textContent.trim() }, close: box(bar.querySelector('#project-panel-close')) };
}"""


def assert_project_bar(bar, first, what):
    """One row of one height (#5001): the name's start, the room's own status with a real box inside the capsule, the
    chip whole with its word shown unless yielded, the chip yielding before the bar tightens, Panic whole with its word
    before ×, all inside the bar."""
    status, capsule, chip = bar["status"], bar["capsule"], bar["chip"]
    assert bar["triggers"] == 1 and status and status["w"] > 0 and status["h"] > 0, ("the room's own status", what, bar)
    assert capsule["x"] - 0.5 <= status["x"] and status["right"] <= capsule["right"] + 0.5, ("inside its capsule", what, bar)
    assert capsule["top"] - 0.5 <= status["top"] and status["bottom"] <= capsule["bottom"] + 0.5, ("inside its capsule", what, bar)
    assert bar["title"]["w"] >= bar["start"], ("the name shows its start", what, bar)
    assert chip["word"] == (chip["fit"] != "mark") and bar["fit"] in ("", "tight"), (what, bar)
    assert bar["fit"] != "tight" or chip["fit"] == "mark", ("the chip yields its word before the bar tightens", what, bar)
    assert capsule["right"] + 0.5 <= chip["x"] and chip["whole"], (what, bar)
    assert bar["panic"]["whole"] and bar["panic"]["text"] == "Panic" and bar["panic"]["right"] <= bar["close"]["x"], (what, bar)
    assert bar["close"]["right"] <= bar["bar"]["right"] and abs(bar["bar"]["h"] - first["bar"]["h"]) < 0.5, (what, first, bar)
    assert {round(bar[part]["h"]) for part in ("capsule", "chip", "panic")} == {round(capsule["h"])}, (what, bar)


def test_project_shade_hold_outside_press_switch_and_latest_root(room_ui):
    history = {1: reading(6), 42: [*reading(8, 0, "Project"), progress("p-done", "Finished the archive pass.", 20,
                                                                      suggested_name="Archive pass")],
               43: reading(3, 0, "Release")}
    transport = Transport(room_ui["page"], history=history, projects=[PROJECT, OTHER_PROJECT], details={
        "p-done": {"task_id": "p-done", "status": "completed", "suggested_name": "Archive pass"},
        "p-hold": {"task_id": "p-hold", "status": "scheduled", "suggested_name": "Verify the archive folder"}},
        activities=[activity("p-hold", "queued", chat_id=42, project_id=PROJECT["id"],
                             project_admission_hold={"label": "Waiting for Project access"})])
    # Consciousness wakes tomorrow morning: the chip's word says a date and a time in the viewer's zone, and the host's
    # sentence, the chip's accessible name, says them in the server's zone, which it names; a Project's hover text has both.
    # Stay clear of the real host's midnight; for the viewer the wake is tomorrow.
    wake = (datetime.now() + timedelta(days=2)).replace(hour=9, minute=41, second=0, microsecond=0).astimezone()
    room_ui["page"].clock.set_fixed_time(wake - timedelta(hours=12))
    transport.next_wake = wake.isoformat()
    said = describe_consciousness_state({"next_wake_at": transport.next_wake}, True)["detail"]
    page = open_app(room_ui, transport, viewport={"width": 1100, "height": 722})
    main = wait_facts(page, "main", lambda f: f["exists"], "Main's control")
    assert main["rows"] == [] and not main["disabled"], "Main never lists a Project's work; its status opens for its commands"
    open_project(page, PROJECT)
    first = page.evaluate(_PROJECT_BAR_READING)
    closed = wait_facts(page, "project", lambda f: f["tone"] == "held" and not f["disabled"], "the Project's control")
    capture(page, "project-closed")
    trigger(page, "project").click()
    shade = wait_facts(page, "project", lambda f: [item["id"] for item in f["rows"]] == ["p-hold"]
                       and row(f, "p-hold")["name"] == "Verify the archive folder", "the held row")
    evidence("project-shade", {"closed": closed, "open": shade})
    held = row(shade, "p-hold")
    # The room waits for the host's verification: the row says Waiting, and the hold's own label beside it.
    assert (held["word"], held["secondary"], held["tone"]) == ("Waiting", "Waiting for Project access", "held"), held
    settle_unfold(page, "project")
    geometry = page.evaluate(_BAR_GEOMETRY, "project")
    shade, panel = geometry["shade"], page.locator("#project-panel").bounding_box()
    assert_hangs_under_capsule(shade, geometry["capsule"], "the held Project's list")
    assert shade["x"] >= panel["x"] - 0.5 and shade["x"] + shade["w"] <= panel["x"] + panel["width"] + 0.5, (shade, panel)
    assert shade["bottom"] <= geometry["vh"], geometry
    capture(page, "project-open")
    # The first outside press on the dimmed Main only dismisses the Shade, never the room.
    backdrop = page.locator("#project-panel-backdrop")
    if backdrop.is_visible():
        backdrop.click(position={"x": 20, "y": 300})
        wait_facts(page, "project", lambda f: f["surfaceHidden"], "the Shade dismissed")
        assert page.evaluate("() => !document.getElementById('project-panel').hidden"), "the room stayed open"
        trigger(page, "project").click()
        wait_facts(page, "project", lambda f: not f["surfaceHidden"], "the Shade again")
    # The panel's own close takes the Shade along.
    page.locator("#project-panel-close").click()
    page.wait_for_function("() => document.getElementById('project-panel').hidden")
    assert page.locator("#project-panel .rw-shade:not([hidden])").count() == 0
    # Its latest represented root stays reachable when nothing else is listed.
    transport.drop("p-hold")
    transport.details["p-hold"] = {"task_id": "p-hold", "status": "completed"}
    open_project(page, PROJECT)
    transport.refresh()
    trigger(page, "project").click()
    latest = wait_facts(page, "project", lambda f: f["groups"] == ["Latest task", "Room commands"] and len(f["rows"]) == 1,
                        "the latest root", timeout=30)
    evidence("project-latest", latest)
    capture(page, "project-latest")
    done = latest["rows"][0]
    assert done["id"] == "p-done" and done["word"] == "Done" and done["target"] == "card", done
    assert not (done["more"] or done["resume"] or done["question"]), done
    # Switching rooms takes the control along; the new room shows only its own.
    open_project(page, OTHER_PROJECT)
    switched = wait_facts(page, "project", lambda f: f["exists"], "the other Project's control")
    assert switched["rows"] == [], switched
    # The room left is kept whole and hidden with its own control (DESIGN: every visited room is retained).
    assert page.locator("#panel-pchat-rw-proj").count() == 1 and page.locator("#panel-pchat-rw-proj").is_hidden()
    assert page.locator("#project-panel .rw-trigger:not([hidden])").count() == 1
    # Beside Back, the narrow desk bar (36 % of this window) would leave the name no recognizable start: the chip gives
    # up its word for its brain and mark, and only if that is not enough the bar takes the scale's smaller gaps and
    # insets. The word, tomorrow's date and time, stays in the chip's hover text after the host's sentence. One row of
    # one height keeps Back, the name's start, the room's own status (the room left keeps its hidden one first in the
    # bar), the chip, Panic and × (#5001).
    bar = page.evaluate(_PROJECT_BAR_READING)
    for _ in range(50):
        if bar["triggers"] == 1 and bar["title"]["w"] >= bar["start"]:
            break
        page.wait_for_timeout(100)
        bar = page.evaluate(_PROJECT_BAR_READING)
    evidence("project-switched-bar", {"first": first, "switched": bar, "said": said})
    capture(page, "project-switched-bar")
    assert bar["back"], bar
    assert_project_bar(bar, first, "after the switch")
    assert said in bar["chip"]["label"] and bar["chip"]["text"], (said, bar["chip"])
    assert bar["chip"]["tip"] == f'{bar["chip"]["label"]} · {bar["chip"]["text"]}', bar["chip"]
    # With nothing listed the title still opens the list: the room's whole name heads it and it says so (DESIGN
    # "Room work status"; the name's one line in the bar may be cut).
    assert not switched["disabled"], switched
    page.locator("#project-panel .app-page-title").click()
    empty = wait_facts(page, "project", lambda f: not f["surfaceHidden"], "the empty Project's list")
    assert empty["rows"] == [] and empty["note"] == "Nothing running or queued.", empty
    # The room left folds its own list away (inert until its motion ends); the list shown is the new room's.
    assert page.locator("#project-panel .rw-shade:not(.cx-shade):not([hidden]):not([inert]) .rw-title").inner_text() == OTHER_PROJECT["name"]
    assert page.locator("#project-panel .app-page-title").get_attribute("title") == OTHER_PROJECT["name"]
    page.keyboard.press("Escape")
    wait_facts(page, "project", lambda f: f["surfaceHidden"], "the empty list closed")
    page.locator("#project-panel-close").click()
    main = wait_facts(page, "main", lambda f: f["exists"], "Main's control")
    assert main["rows"] == [] and not main["disabled"], "Main keeps no finished list; its status opens for its commands"
    assert transport.decision_posts() == [] and transport.posts == []


# Each write of a fit in the Project bar (the chip's mark, the bar's tight): a refit that yields writes them again.
_FIT_WRITES = """() => { window.__fitWrites = 0; window.__fitWatch?.disconnect();
    window.__fitWatch = new MutationObserver((records) => { window.__fitWrites += records.length; });
    window.__fitWatch.observe(document.querySelector('#project-panel .project-panel-bar'),
                              { attributes: true, attributeFilter: ['data-fit'], subtree: true }); }"""
_LISTS_FOLDED = """() => [...document.querySelectorAll('#project-panel .rw-shade')].every((s) => s.hidden
    && !(s.getAnimations?.() || []).some((a) => a.playState === 'running'))"""


def drag_project_panel(page, asked):
    """The standard handle at the panel's edge, dragged by a pointer to `asked` px (it stops at its minimum, 320)."""
    box = page.locator("#project-panel > .resize-handle").bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    current = page.evaluate("() => document.getElementById('project-panel').getBoundingClientRect().width")
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + current - asked, y, steps=8)
    page.mouse.up()
    page.wait_for_timeout(500)  # the width is saved 400 ms after the drag
    settle_frames(page)


def project_bar_when(page, predicate, what):
    for _ in range(60):
        settle_frames(page)
        bar = page.evaluate(_PROJECT_BAR_READING)
        if predicate(bar):
            return bar
        page.wait_for_timeout(100)
    raise AssertionError(f"timed out waiting for {what}: {json.dumps(bar, ensure_ascii=False)}")


def test_a_project_bar_keeps_the_names_start_and_brings_the_chips_clock_back_at_the_same_width(room_ui):
    """#5001 on a desk: at the handle's minimum, the panel's own minimum and 395 px the row keeps the name's start, the
    shown room's status and every control whole and pressable; at one width the viewer's midnight (the wake's word losing
    its date) brings the hidden clock back with one refit, and none while nothing changes. The chip's hover text keeps
    the clock only while it sleeps; Main and the phone keep their own rules."""
    transport = Transport(room_ui["page"], history={1: reading(4), 42: reading(3, 0, "Project"), 43: reading(3, 0, "Release")},
                          projects=[PROJECT, OTHER_PROJECT])
    # One wake tomorrow at 09:41; the viewer's clock (Playwright's fixed time, its timers running) stands this evening,
    # then just after midnight, both long before the wake: the host's sentence stays, the word loses its date.
    day = (datetime.now().astimezone() + timedelta(days=2)).date()  # The real host can cross midnight too.
    transport.next_wake = datetime(day.year, day.month, day.day, 9, 41).astimezone().isoformat()
    eve = datetime(day.year, day.month, day.day, 0, 10).astimezone() - timedelta(minutes=20)
    midnight = eve + timedelta(minutes=20)
    room_ui["page"].clock.set_fixed_time(eve)
    page = open_app(room_ui, transport, viewport={"width": 1100, "height": 722})
    open_project(page, PROJECT)
    open_project(page, OTHER_PROJECT)  # the room left keeps its own hidden status first in the bar
    first = project_bar_when(page, lambda b: b["triggers"] == 1 and b["chip"]["text"], "the switched bar")
    main_chip = "#page-chat .cx-chip"
    assert page.locator(f"{main_chip}[data-fit], #page-chat .chat-page-header[data-fit]").count() == 0
    readings = {}
    for width, asked in ((320, 200), (340, 340), (395, 395)):
        drag_project_panel(page, asked)
        bar = project_bar_when(page, lambda b: b["title"]["w"] >= b["start"], f"the bar at {width}")
        readings[width] = bar
        capture(page, f"project-bar-{width}")
        assert abs(bar["panel"]["w"] - width) <= 2, (width, bar["panel"])
        assert_project_bar(bar, first, f"{width} px")
        if width == 320:
            assert bar["fit"] == "tight" and bar["chip"]["fit"] == "mark", bar
        # Real presses: the room's status and its name open its list, the chip its Shade; Escape closes each.
        for target in ("#project-panel .project-panel-bar .rw-trigger:not([hidden])", "#project-panel .app-page-title"):
            page.locator(target).click()
            wait_facts(page, "project", lambda f: not f["surfaceHidden"], f"the list from {target} at {width}")
            page.keyboard.press("Escape")
            page.wait_for_function(_LISTS_FOLDED)
        page.locator("#project-panel .project-panel-bar .cx-chip").click()
        page.wait_for_selector("#project-panel .cx-shade:not([hidden])")
        page.keyboard.press("Escape")
        page.wait_for_function("() => document.querySelector('#project-panel .cx-chip').getAttribute('aria-expanded') === 'false'"
                               " && document.querySelector('#project-panel .cx-shade').hidden")
    evidence("project-bar-widths", readings)
    # The narrowest width where the clock shows after midnight beside the name's start (the handle's restore:
    # --project-panel-width).
    dated = readings[395]["chip"]["text"]
    page.clock.set_fixed_time(midnight)
    transport.refresh()
    short = project_bar_when(page, lambda b: b["chip"]["text"] != dated and dated.endswith(b["chip"]["text"]),
                             "the word after midnight")["chip"]["text"]
    width = 316
    while width < 720:
        width += 4
        page.evaluate("w => document.documentElement.style.setProperty('--project-panel-width', `${w}px`)", width)
        bar = project_bar_when(page, lambda b: abs(b["panel"]["w"] - width) <= 2, f"the panel at {width}")
        if bar["chip"]["fit"] != "mark":
            break
    assert bar["chip"]["word"] and bar["fit"] == "", bar
    # The evening's dated word at that width: the chip yields its word (it grows in sight, a resize sees it).
    page.clock.set_fixed_time(eve)
    transport.refresh()
    long = project_bar_when(page, lambda b: b["chip"]["text"] == dated and b["chip"]["fit"] == "mark", "the dated word yielded")
    assert_project_bar(long, first, f"the evening at {width}")
    page.evaluate(_FIT_WRITES)
    transport.refresh()  # the same facts: nothing to fit again
    assert page.evaluate("() => window.__fitWrites") == 0
    # Midnight: the hidden word loses its date in place, with no box moved; the clock comes back at the same width.
    page.clock.set_fixed_time(midnight)
    transport.refresh()
    back = project_bar_when(page, lambda b: b["chip"]["text"] == short and b["chip"]["word"], "the clock back after midnight")
    writes = page.evaluate("() => window.__fitWrites")
    capture(page, "project-bar-clock-back")
    assert writes > 0 and abs(back["panel"]["w"] - width) <= 2 and back["fit"] == "", (writes, back)
    assert back["chip"]["label"] == long["chip"]["label"], (long["chip"], back["chip"])
    assert_project_bar(back, first, f"after midnight at {width}")
    page.wait_for_timeout(1500)
    assert page.evaluate("() => window.__fitWrites") == writes, "no measuring while nothing changes"
    # Its hover text: the clock after the host's sentence while it sleeps; Off and Evolving are said by the sentence.
    assert back["chip"]["tip"] == f'{back["chip"]["label"]} · {short}', back["chip"]
    states = {"sleeping": back["chip"]}
    for state, (on, evolving, word) in {"off": (False, False, "Off"), "evolving": (True, True, "Evolving")}.items():
        transport.consciousness_on, transport.evolving = on, evolving
        transport.refresh()
        seen = project_bar_when(page, lambda b: b["chip"]["text"] == word, f"the chip {state}")
        states[state] = seen["chip"]
        assert seen["chip"]["tip"] == seen["chip"]["label"], seen["chip"]
        assert_project_bar(seen, first, state)
    transport.consciousness_on, transport.evolving = True, False
    transport.refresh()
    evidence("project-bar-clock", {"width": width, "short": short, "long": long, "back": back, "writes": writes,
                                   "states": states})
    # Main's chip neither yields nor carries a clock in its hover text.
    assert page.locator(f"{main_chip}[data-fit], #page-chat .chat-page-header[data-fit]").count() == 0
    assert page.locator(main_chip).get_attribute("title") == page.locator(main_chip).get_attribute("aria-label")
    # On a phone the room covers Main: a cut name takes the chip's word for either word, and the bar never tightens.
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_function("() => document.documentElement.dataset.layout === 'stack'")
    if page.evaluate("() => document.getElementById('project-panel').hidden"):
        open_project(page, OTHER_PROJECT)
    phone = {}
    for when, word in ((eve, dated), (midnight, short)):
        page.clock.set_fixed_time(when)
        transport.refresh()
        seen = project_bar_when(page, lambda b: b["chip"]["text"] == word and b["triggers"] == 1, f"the phone bar with {word}")
        phone[word] = seen
        assert seen["fit"] == "" and (seen["chip"]["fit"] == "mark" or seen["title"]["whole"]), seen
        assert seen["triggers"] == 1 and seen["chip"]["whole"] and seen["panic"]["whole"], seen
    capture(page, "project-bar-phone")
    evidence("project-bar-phone", phone)
    assert transport.decision_posts() == [], transport.decision_posts()


def test_a_live_episode_with_no_saved_row_falls_back_to_the_works_first_message(room_ui):
    """One work-list press reaches an earlier saved page when the current episode has no saved rows yet."""
    from ouroboros.owner_continue import binding_sha

    predecessor, successor = "rw-first", "rw-next"
    binding = {"predecessor_task_id": predecessor, "successor_task_id": successor, "action_nonce": "n-1",
               "chat_id": PROJECT["chat_id"], "project_id": PROJECT["id"]}
    claim_sha = binding_sha(binding)
    stored = {
        predecessor: {"task_id": predecessor, "status": "failed",
                      "continued_by": {"state": "admitted", "successor_task_id": successor,
                                       "binding": binding, "binding_sha256": claim_sha}},
        successor: {"task_id": successor, "status": "running",
                    "continuation": {"predecessor_task_id": predecessor},
                    "continuation_admission": {"binding": binding, "binding_sha256": claim_sha}},
    }
    # The room's newest page: only words said after the work's beginning; its older history holds the work itself.
    beginning = [owner("Please index the archive evidence cited this week.", "cm-rw-first", 0),
                 progress(predecessor, "Reading the archive folders for the cited evidence.", 1,
                          suggested_name="Index the archive evidence")]
    transport = Transport(room_ui["page"], history={1: reading(4), 42: reading(4, 10, "Project")},
                          projects=[PROJECT], details=stored,
                          activities=[activity(successor, chat_id=42, project_id=PROJECT["id"])])
    transport.results = stored  # the predecessor's admitted claim and the successor's own admission, as the server reads them
    page = open_app(room_ui, transport, viewport={"width": 1100, "height": 722})

    def history_answer(route):
        query = parse_qs(urlparse(route.request.url).query)
        chat_id, around = int(query.get("chat_id", ["1"])[0]), query.get("around", [""])[0]
        if chat_id != PROJECT["chat_id"] or around != f"task:{predecessor}":
            return route.fallback()  # Transport handles ordinary reads and absent anchors.
        transport.around_reads.append(around)
        route.fulfill(json={"profile_scope": setup_browser.PREVIEW_SCOPE, "messages": beginning, "progress": [],
                            "has_more": False, "next_cursor": None, "page_cursor": "page:42-beginning",
                            "window": {"complete": True, "truncated_by": []},
                            "anchor": {"state": "found", "task_id": predecessor},
                            "coverage": {"v": 1, "view": "chat:room-42", "upper": {"chat": len(beginning), "progress": 0},
                                         "spans": {"chat": {"from": 0, "to": len(beginning), "chain": "chat:room-42",
                                                           "gaps": []}, "progress": None}}})

    page.route("**/api/chat/history*", history_answer)  # the later route answers; the Transport serves all else
    open_project(page, PROJECT)
    wait_facts(page, "project", lambda f: f["tone"] == "live", "the Project's control")
    trigger(page, "project").click()
    shade = wait_facts(page, "project", lambda f: [item["id"] for item in f["rows"]] == [predecessor]
                       and row(f, predecessor)["target"] == "history", "the work's one row, its card drawn nowhere")
    evidence("absent-fallback-open", shade)
    row_main(page, predecessor, "project").click()
    # The same press read the current episode — confirmed absent — then the work's own first message, and lands there:
    # the list closes (the reader came to read), the work's beginning shows, and the row is never told "no message".
    landed = wait_facts(page, "project", lambda f: f["surfaceHidden"], "the list closed by the landing", timeout=30)
    assert transport.around_reads == [f"task:{successor}", f"task:{predecessor}"], transport.around_reads
    assert "No message" not in json.dumps(landed), landed
    from playwright.sync_api import expect
    expect(page.locator("#project-panel .chat-live-card").first).to_be_in_viewport(timeout=15000)
    expect(page.locator("#project-panel .chat-messages .chat-bubble.user",
                        has_text="Please index the archive evidence cited this week")).to_be_visible()
    capture(page, "absent-fallback-landed")
    focus = page.evaluate("""() => { const el = document.activeElement;
        return {card: el?.closest('#project-panel .chat-live-card')?.dataset.taskId,
            disclosure: el?.hasAttribute('data-live-disclosure')}; }""")
    evidence("absent-fallback-landed", {"around": transport.around_reads, "focus": focus})
    assert focus == {"card": predecessor, "disclosure": True}, focus
    assert transport.posts == [] and transport.decision_posts() == []
    assert not [line for line in transport.console if "error" in line], transport.console


# ------------------------------------------------------------------------------------------------
# Keyboard and focus; Files, Copy and the composer stay independent of the list.

def test_keyboard_focus_escape_and_independent_controls(room_ui):
    history = {1: [*reading(8), progress("rw-live", "Comparing the cited pages.", 30, suggested_name="Compare the cited pages"),
                   assistant("The copyable answer stays independent of the list.", 31)]}
    transport = Transport(room_ui["page"], history=history, details={
        "rw-other": {"task_id": "rw-other", "status": "running", "suggested_name": "Index the archived notes"}},
        activities=[activity("rw-live"), activity("rw-other", "queued")])
    page = open_app(room_ui, transport)
    control = trigger(page)
    wait_facts(page, "main", lambda f: not f["disabled"], "an enabled control")
    control.focus()
    page.keyboard.press("Enter")
    entered = wait_facts(page, "main", lambda f: not f["surfaceHidden"] and f["active"]["inSurface"], "a keyboard open")
    assert entered["active"]["row"] == "rw-live" and "rw-main" in entered["active"]["cls"], entered
    page.keyboard.press("ArrowDown")
    assert wait_facts(page, "main", lambda f: f["active"]["row"] == "rw-other", "ArrowDown")["active"]["row"] == "rw-other"
    page.keyboard.press("ArrowUp")
    wait_facts(page, "main", lambda f: f["active"]["row"] == "rw-live", "ArrowUp")
    page.keyboard.press("Escape")
    closed = wait_facts(page, "main", lambda f: f["surfaceHidden"], "Escape")
    assert closed["active"]["isTrigger"], closed
    page.keyboard.press("ArrowDown")
    wait_facts(page, "main", lambda f: not f["surfaceHidden"] and f["active"]["inSurface"], "ArrowDown opens")
    # Escape in the shared menu closes only the menu; the next Escape closes the list.
    page.locator("#page-chat .rw-row[data-id='rw-live'] .rw-more").focus()
    page.keyboard.press("Enter")
    page.locator("body > .task-control-menu").wait_for(state="visible")
    page.keyboard.press("Escape")
    menu_closed = wait_facts(page, "main", lambda f: f["menu"] is None, "the menu closed")
    assert not menu_closed["surfaceHidden"], "Escape in the menu leaves the list open"
    page.keyboard.press("Escape")
    wait_facts(page, "main", lambda f: f["surfaceHidden"], "the list closed by its own Escape")
    # Tabbing out of the list dismisses it.
    control.focus()
    page.keyboard.press("Enter")
    wait_facts(page, "main", lambda f: not f["surfaceHidden"], "open again")
    for _ in range(12):
        page.keyboard.press("Tab")
        if facts(page)["expanded"] == "false":
            break
    wait_facts(page, "main", lambda f: f["surfaceHidden"], "Tab out of the list closes it")
    # Copy: one press both dismisses the list and copies; nothing is swallowed in Main.
    control.click()
    wait_facts(page, "main", lambda f: not f["surfaceHidden"], "open for Copy")
    bubble = page.locator("#chat-messages .chat-bubble.assistant", has_text="The copyable answer").last
    bubble.hover()
    bubble.locator(".chat-message-copy").click()
    assert page.evaluate("() => window.__copied") == ["The copyable answer stays independent of the list."]
    wait_facts(page, "main", lambda f: f["surfaceHidden"], "the press that copied dismissed the list")
    # Files: the composer's "+" → Attach file opens its chooser with the list open.
    control.click()
    wait_facts(page, "main", lambda f: not f["surfaceHidden"], "open for Files")
    with page.expect_file_chooser(timeout=5_000):
        page.locator("#chat-plus").click()
        page.locator(".chat-plus-menu:not([data-leaving]) [data-plus-item='attach']").click()
    wait_facts(page, "main", lambda f: f["surfaceHidden"], "Attach file dismissed the list")
    assert transport.posts == []


# The room's status as drawn: the question glyph and the mark beside its word, and anything else it draws (nothing does);
# the commands its list shows; colours compared with the token they resolve to.
_BAR_SIGNS = """(root) => {
    const trigger = document.querySelector(`${root} .rw-trigger:not([hidden])`);
    const shown = (el) => Boolean(el) && el.getClientRects().length > 0 && getComputedStyle(el).display !== 'none';
    const [glyph, mark] = ['.rw-question', '.status-mark'].map((s) => trigger.querySelector(s));
    const probe = document.body.appendChild(document.createElement('i'));
    probe.style.color = 'var(--mark-owner)';
    const owner = getComputedStyle(probe).color;
    probe.remove();
    const shade = document.getElementById(trigger.getAttribute('aria-controls').split(' ')[0]);
    return { layout: document.documentElement.dataset.layout, word: trigger.querySelector('.status-badge').textContent.trim(),
        glyph: shown(glyph), glyphColor: shown(glyph) ? getComputedStyle(glyph).color : '', owner,
        glyphWidth: shown(glyph) ? glyph.getBoundingClientRect().width : 0,
        markWidth: shown(mark) ? mark.getBoundingClientRect().width : 0,
        mark: shown(mark) ? `${mark.dataset.shape} ${mark.dataset.hue}` : '',
        extra: [...trigger.children].filter((el) => shown(el) && !el.matches('.status-badge, .status-mark, .rw-question, .rw-sr'))
            .map((el) => el.className),
        // The list's commands whether or not it is open: each one its own display says is there.
        commands: [...(shade?.querySelectorAll('.rw-extras > *') || [])].filter((el) => getComputedStyle(el).display !== 'none')
            .map((el) => el.dataset.roomCommand || el.dataset.chatCommand || el.textContent.trim().split(/\\s/)[0]) };
}"""


# The open list's controls and the composer's own (never the feed's ↓), each where it is drawn and seen (inside the
# list's scrollport, scrolled from its end back to its start until one of its controls passes over one of the
# composer's): that place's centre, its size, and what a press there hits.
_SHORT_ROOM_OVERLAP = """() => {
    const bar = document.querySelector('#page-chat .chat-page-header');
    const body = bar.querySelector('.rw-shade:not(.cx-shade) .rw-shade-body');
    const name = (el) => el ? (el.dataset.roomCommand || el.dataset.chatCommand || el.id || String(el.className).split(' ')[0]) : '';
    const seen = (el) => el.getClientRects().length > 0 && getComputedStyle(el).visibility !== 'hidden';
    const clip = body.getBoundingClientRect();
    const box = (el, within) => { const r = el.getBoundingClientRect();
        return { l: Math.max(r.left, within?.left ?? -Infinity), t: Math.max(r.top, within?.top ?? -Infinity),
                 r: Math.min(r.right, within?.right ?? Infinity), b: Math.min(r.bottom, within?.bottom ?? Infinity) }; };
    const listed = [...body.querySelectorAll('button, [role="button"], .chat-budget-pill')].filter(seen);
    // The composer's own controls, not the ↓ that comes and goes with the feed's scroll.
    const composed = [...document.querySelectorAll('#chat-input-area :is(button, textarea, [role="button"]):not(.chat-scroll-bottom)')]
        .filter((el) => seen(el) && getComputedStyle(el).pointerEvents !== 'none');
    for (let top = body.scrollHeight; top >= 0; top -= 2) {
        body.scrollTop = top;
        for (const own of listed) for (const other of composed) {
            const a = box(own, clip), c = box(other);
            const l = Math.max(a.l, c.l), t = Math.max(a.t, c.t), r = Math.min(a.r, c.r), b = Math.min(a.b, c.b);
            if (r - l < 4 || b - t < 4) continue;
            const point = [(l + r) / 2, (t + b) / 2];
            const hit = document.elementFromPoint(...point);
            const owner = listed.find((el) => el.contains(hit)) || composed.find((el) => el.contains(hit));
            return { over: true, point, size: [r - l, b - t], scrollTop: body.scrollTop, list: name(own), under: name(other),
                     hit: name(owner) };
        }
    }
    return { over: false, clip: [clip.top, clip.bottom], listed: listed.map(name), composed: composed.map(name) };
}"""
# What a press at this point hits, named as the overlap names it.
_HIT_AT = """([x, y]) => { const hit = document.elementFromPoint(x, y);
    const el = hit?.closest('button, textarea, [role="button"], .chat-budget-pill');
    return el ? (el.dataset.roomCommand || el.dataset.chatCommand || el.id || String(el.className).split(' ')[0]) : ''; }"""

# While the closed list still folds: whether it is drawn and folding, whether its host keeps the open sheet's layer, and
# what a press at this point would meet if the folding list took presses (its inertness lifted for this one look).
_FADING_AT = """([x, y]) => {
    const host = document.querySelector('#page-chat .chat-page-header');
    const surface = document.querySelector('#page-chat .rw-shade:not(.cx-shade)');
    const folding = !surface.hidden && (surface.getAnimations?.() || []).some((a) => a.playState === 'running');
    const inert = surface.inert;
    surface.inert = false;
    const el = document.elementFromPoint(x, y)?.closest('button, textarea, [role="button"], .chat-budget-pill');
    surface.inert = inert;
    return { folding, inert, layer: host.hasAttribute('data-rw-open'),
             hit: el ? (el.dataset.roomCommand || el.dataset.chatCommand || el.id || String(el.className).split(' ')[0]) : '' };
}"""

# A control under a pointer held down on it: whether it is pressed, the filter it is drawn with, and the shared press
# filter's value where it stands.
_PRESSED = """(selector) => { const el = document.querySelector(selector);
    return { active: el.matches(':active'), filter: getComputedStyle(el).filter,
             press: getComputedStyle(el).getPropertyValue('--press').trim() }; }"""


def bar_signs(page, root="#page-chat"):
    return page.evaluate(_BAR_SIGNS, root)


def test_room_commands_open_the_rooms_search_and_a_narrow_bar_asks_with_the_question_glyph(room_ui):
    """One status button (DESIGN "Room work status", owner 27.11.2026): a room at rest opens its list for Room
    commands, whose first is Search this chat in Main and in a Project, at every width. It closes the list and opens
    that room's own search; the search's Escape gives the keyboard back to the room's status, and the next Escape is
    the room's own again (it closes a Project). The status draws its word and one mark, no caret and no ⋯ (owner
    25.12.2026), also where a narrow Main folded its Restart and budget into the list; a narrow bar draws a question
    waiting for the owner as the question glyph in the owner's hue, the dot's width kept; moving work keeps its amber
    dots, and a wide bar the owner's dot."""
    transport = Transport(room_ui["page"], history={1: reading(6), 42: reading(4, 0, "Project")}, projects=[PROJECT])
    page = open_app(room_ui, transport, viewport={"width": 1240, "height": 800})
    control = trigger(page)
    idle = wait_facts(page, "main", lambda f: f["tone"] == "online", "an idle Main")
    assert not idle["disabled"] and idle["rows"] == [], idle
    wide = bar_signs(page)
    assert (wide["extra"], wide["glyph"], wide["commands"]) == ([], False, ["search"]), wide
    # A keyboard reader opens the idle list onto its first command, takes it, and lands in Main's search.
    control.focus()
    page.keyboard.press("Enter")
    opened = wait_facts(page, "main", lambda f: not f["surfaceHidden"] and f["active"]["inSurface"], "a keyboard open")
    assert opened["groups"] == ["Room commands"] and opened["note"] == "Nothing running or queued.", opened
    assert page.evaluate("() => document.activeElement.dataset.roomCommand") == "search"
    capture(page, "room-commands-idle-wide")
    page.keyboard.press("Enter")
    page.wait_for_selector("#page-chat .chat-find:not([hidden])")
    assert facts(page)["expanded"] == "false", "taking Search this chat ends the list"
    wait_facts(page, "main", lambda f: f["surfaceHidden"], "the list folded away")
    assert page.evaluate("() => Boolean(document.activeElement?.closest('#page-chat .chat-find'))"), "the keyboard is in the search"
    page.keyboard.press("Escape")
    page.wait_for_selector("#page-chat .chat-find", state="hidden")
    back = wait_facts(page, "main", lambda f: f["active"]["isTrigger"], "Escape back to the status")
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    after = facts(page)
    assert after["surfaceHidden"] and after["active"]["isTrigger"], (back, after)
    assert page.locator("#page-chat .chat-find:not([hidden])").count() == 0
    # Work comes and goes: the list keeps one Search this chat.
    transport.activities = [activity("rw-live")]
    transport.refresh()
    control.click()
    wait_facts(page, "main", lambda f: [item["id"] for item in f["rows"]] == ["rw-live"], "the work's row")
    assert bar_signs(page)["commands"] == ["search"]
    page.keyboard.press("Escape")
    transport.activities = []
    transport.refresh()
    control.click()
    wait_facts(page, "main", lambda f: not f["surfaceHidden"] and f["note"] == "Nothing running or queued.", "idle again")
    assert bar_signs(page)["commands"] == ["search"]
    page.keyboard.press("Escape")
    # A Project's list has its own Search, for that room's search only; its next Escape closes the Project. Its status
    # draws its word and mark alone too, idle and working.
    open_project(page, PROJECT)
    for when, works in (("idle", []), ("working", [activity("p-live", chat_id=PROJECT["chat_id"], project_id=PROJECT["id"])])):
        transport.activities = works
        transport.refresh()
        wait_facts(page, "project", lambda f: f["tone"] == ("online" if when == "idle" else "live"), f"a {when} Project")
        signs = bar_signs(page, "#project-panel")
        assert signs["mark"] and signs["extra"] == [], (when, signs)
    transport.activities = []
    transport.refresh()
    trigger(page, "project").click()
    wait_facts(page, "project", lambda f: not f["surfaceHidden"], "the Project's list")
    assert bar_signs(page, "#project-panel")["commands"] == ["search"]
    page.locator("#project-panel .rw-extras [data-room-command='search']").click()
    page.wait_for_selector("#project-panel .chat-find:not([hidden])")
    assert page.locator("#page-chat .chat-find:not([hidden])").count() == 0, "never Main's search"
    page.keyboard.press("Escape")
    page.wait_for_selector("#project-panel .chat-find", state="hidden")
    wait_facts(page, "project", lambda f: f["active"]["isTrigger"], "Escape back to the Project's status")
    page.keyboard.press("Escape")
    page.wait_for_function("() => document.getElementById('project-panel').hidden")
    # A narrow Main: its Restart and budget folded after Search, and the question glyph for a question waiting.
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_function("() => document.documentElement.dataset.layout === 'stack'")
    states = dict(header_states("main"))
    transport.activities = states["answer"]
    transport.refresh()
    page.wait_for_function("() => !document.querySelector('#page-chat .rw-question').hidden")
    settle_frames(page)
    asks = bar_signs(page)
    assert (asks["layout"], asks["extra"], asks["glyph"], asks["mark"]) == ("stack", [], True, ""), asks
    assert asks["glyphColor"] == asks["owner"] and asks["glyphWidth"] > 0, asks
    assert asks["commands"] == ["search", "restart", "Budget"], asks
    capture(page, "room-question-glyph-narrow")
    control.click()
    wait_facts(page, "main", lambda f: not f["surfaceHidden"], "the narrow list")
    settle_unfold(page, "main")
    capture(page, "room-commands-narrow-open")
    # Held down, Search this chat is drawn pressed as Restart and the budget beside it are: the shared press filter
    # (review P10). Released, it opens the search, whose Escape gives the keyboard back.
    search_row = "#page-chat .rw-extras [data-room-command='search']"
    box = page.locator(search_row).bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    pressed = page.evaluate(_PRESSED, search_row)
    page.mouse.up()
    assert pressed["active"] and pressed["press"] and pressed["filter"] == pressed["press"], pressed
    page.wait_for_selector("#page-chat .chat-find:not([hidden])")
    page.keyboard.press("Escape")
    page.wait_for_selector("#page-chat .chat-find", state="hidden")
    transport.activities = states["live+answer"]
    transport.refresh()
    page.wait_for_function("() => document.querySelector('#page-chat .rw-question').hidden")
    moving = bar_signs(page)
    assert (moving["glyph"], moving["mark"]) == (False, "moving owner"), moving
    # The glyph keeps the mark's slot: its box is as wide as the moving mark drawn in its place (review P10: the slot as
    # rendered, not a pixel count).
    assert abs(asks["glyphWidth"] - moving["markWidth"]) < 0.5, (asks, moving)
    transport.activities = states["answer"]
    transport.refresh()
    page.wait_for_function("() => !document.querySelector('#page-chat .rw-question').hidden")
    # In Telegram's fullscreen row and out of it the status draws its glyph and nothing more.
    for mode in ("active", "expanded"):
        page.evaluate("""(mode) => { document.documentElement.dataset.telegramFullscreen = mode;
            window.dispatchEvent(new Event('ouro:host-chrome')); }""", mode)
        settle_frames(page)
        row = bar_signs(page)
        assert (row["extra"], row["glyph"]) == ([], True), (mode, row)
    page.evaluate("""() => { delete document.documentElement.dataset.telegramFullscreen;
        window.dispatchEvent(new Event('ouro:host-chrome')); }""")
    settle_frames(page)
    # A short room (a phone on its side, its browser's bars taking their share) with its work row open: the list
    # reaches the composer, and where a control of the list lies over one of the composer's, a press there is the
    # list's; closed, the same point is the composer's again (the open sheet covers what lies under it, owner
    # 30.11.2026). Each state is awaited.
    page.set_viewport_size({"width": 844, "height": 360})
    control.click()
    wait_facts(page, "main", lambda f: not f["surfaceHidden"] and len(f["rows"]) > 0, "the short room's list with its work")
    settle_unfold(page, "main")
    short = page.evaluate(_SHORT_ROOM_OVERLAP)
    evidence(f"room-commands-short-room-{room_ui['engine']}", short)
    assert short["over"] and short["hit"] == short["list"], short
    capture(page, "room-commands-short-room")
    # Closed, it fades out over the composer, never under it (review P7). Its fade slowed for the look: while the list is
    # still drawn its host keeps the open sheet's layer and the list is what lies on top at that point; when the fade
    # has ended the layer is gone and the point is the composer's.
    page.evaluate("() => document.documentElement.style.setProperty('--motion-fade', '1500ms')")
    page.keyboard.press("Escape")
    fading = page.evaluate(_FADING_AT, short["point"])
    page.evaluate("() => document.documentElement.style.removeProperty('--motion-fade')")
    evidence(f"room-commands-short-room-fading-{room_ui['engine']}", fading)
    assert fading["folding"] and fading["inert"] and fading["layer"] and fading["hit"] == short["list"], (short, fading)
    wait_facts(page, "main", lambda f: f["surfaceHidden"], "the short room's list closed")
    page.wait_for_function("""() => { const s = document.querySelector('#page-chat .rw-shade:not(.cx-shade)');
        return s.hidden && !(s.getAnimations?.() || []).some((a) => a.playState === 'running'); }""")
    settle_frames(page)
    assert not page.evaluate("() => document.querySelector('#page-chat .chat-page-header').hasAttribute('data-rw-open')")
    under = page.evaluate(_HIT_AT, short["point"])
    assert under == short["under"], (short, under)
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_function("() => document.documentElement.dataset.layout === 'stack'")
    page.wait_for_function("() => !document.querySelector('#page-chat .rw-question').hidden")
    # Wide again: the owner's dot.
    page.set_viewport_size({"width": 1240, "height": 800})
    page.wait_for_function("() => document.documentElement.dataset.layout === 'docked'")
    page.wait_for_function("() => document.querySelector('#page-chat .rw-question').hidden")
    settle_frames(page)
    dotted = bar_signs(page)
    assert (dotted["extra"], dotted["glyph"], dotted["mark"], dotted["commands"]) == ([], False, "dot owner", ["search"]), dotted
    assert transport.posts == [] and transport.decision_posts() == []


# Leaving Project A with its list open (its fade slowed so the next list opens inside it) for Project B, whose list is
# opened as soon as its status is there; every value the panel's cover marker takes from then on (a MutationObserver's
# records, removals included), whose list it names, and the panel bar's layer, at B's opening and after A's fade.
_PROJECT_HANDOFF = """async ([other, slow]) => {
    const panel = document.getElementById('project-panel');
    const bar = panel.querySelector('.project-panel-bar');
    const first = bar.querySelector('.rw-trigger:not([hidden])');
    const surfaceOf = (trigger) => document.getElementById(trigger.getAttribute('aria-controls').split(' ')[0]);
    const surfaceA = surfaceOf(first);
    const fading = () => !surfaceA.hidden && surfaceA.getAnimations().some((a) => a.playState === 'running');
    const values = [];
    const keep = (records) => records.forEach((r, i) => values.push(i + 1 < records.length ? records[i + 1].oldValue
        : panel.getAttribute('data-rw-open')));
    const watch = new MutationObserver(keep);
    watch.observe(panel, { attributes: true, attributeFilter: ['data-rw-open'], attributeOldValue: true });
    document.documentElement.style.setProperty('--motion-fade', slow);
    window.dispatchEvent(new CustomEvent('ouro:open-project', { detail: { project: other } }));
    let next = null;
    for (let i = 0; i < 240 && !next; i += 1) {
        await new Promise(requestAnimationFrame);
        next = [...bar.querySelectorAll('.rw-trigger')].find((t) => t !== first && !t.hidden && t.getClientRects().length);
    }
    if (!next) return { missing: true };
    const state = () => ({ open: next.getAttribute('aria-expanded'), value: panel.getAttribute('data-rw-open'),
                           z: getComputedStyle(bar).zIndex });
    const foldingA = fading();
    next.click();
    const opened = { ...state(), foldingA, surfaceA: surfaceA.id, surfaceB: surfaceOf(next).id };
    for (let i = 0; i < 600 && fading(); i += 1) await new Promise(requestAnimationFrame);
    await new Promise(requestAnimationFrame);
    await new Promise(requestAnimationFrame);
    keep(watch.takeRecords());
    watch.disconnect();
    document.documentElement.style.removeProperty('--motion-fade');
    return { opened, endedA: surfaceA.hidden && !fading(), after: state(), values };
}"""


# Main's status as the room painted it, drawn or not: whether its question glyph is on, and its mark's shape and hue.
_MAIN_MARK = """() => { const trigger = document.querySelector('#page-chat .rw-trigger');
    const [glyph, mark] = ['.rw-question', '.status-mark'].map((s) => trigger.querySelector(s));
    return { glyph: !glyph.hidden, mark: mark.hidden ? '' : `${mark.dataset.shape} ${mark.dataset.hue}`,
             width: document.querySelector('#page-chat .chat-page-header').clientWidth }; }"""


def test_a_room_out_of_sight_keeps_its_bars_last_answer(room_ui):
    """A bar out of sight has no width and decides nothing (review P9): a desk window's Main, its bar narrower than a
    full row, draws a waiting question as the question glyph; behind another page its bar has no width, and the room,
    painted again as its bar leaves the screen (its resize), keeps the bar's last answer, so Main comes back as it
    left."""
    transport = Transport(room_ui["page"], history={1: reading(6)})
    page = open_app(room_ui, transport, viewport={"width": 820, "height": 800})
    page.wait_for_function("() => document.documentElement.dataset.layout === 'docked'")
    transport.activities = dict(header_states("main"))["answer"]
    transport.refresh()
    page.wait_for_function("() => !document.querySelector('#page-chat .rw-question').hidden")
    seen = page.evaluate(_MAIN_MARK)
    assert seen["glyph"] and 0 < seen["width"] < 640, seen
    page.locator('[data-nav-page="settings"]').evaluate("el => el.click()")
    page.locator("#page-settings").wait_for(state="visible")
    page.wait_for_function("() => document.querySelector('#page-chat .chat-page-header').clientWidth === 0")
    settle_frames(page)
    away = page.evaluate(_MAIN_MARK)
    assert away == {"glyph": True, "mark": "", "width": 0}, away
    page.locator('[data-nav-page="chat"]').evaluate("el => el.click()")
    page.locator("#page-chat").wait_for(state="visible")
    settle_frames(page)
    back = page.evaluate(_MAIN_MARK)
    assert back["glyph"] and 0 < back["width"] < 640, back
    assert transport.posts == [] and transport.decision_posts() == []


def test_a_project_switch_hands_the_panels_cover_to_the_next_list(room_ui):
    """Every Project's room shares the panel that says its list is open (review P12): Project A left with its list open
    folds it away, and Project B's list opened before that fade ends keeps the panel's cover from its opening, through
    the end of A's fade and after it; the marker names B's list and the bar stays on the open sheet's layer. Closed,
    B's own fade takes the cover away."""
    transport = Transport(room_ui["page"], history={1: reading(6), 42: reading(4, 0, "Project"), 43: reading(3, 0, "Other")},
                          projects=[PROJECT, OTHER_PROJECT])
    page = open_app(room_ui, transport, viewport={"width": 1240, "height": 800})
    open_project(page, PROJECT)
    trigger(page, "project").click()
    wait_facts(page, "project", lambda f: not f["surfaceHidden"], "Project A's list")
    settle_unfold(page, "project")
    handoff = page.evaluate(_PROJECT_HANDOFF, [OTHER_PROJECT, "2500ms"])
    evidence(f"project-cover-handoff-{room_ui['engine']}", handoff)
    assert not handoff.get("missing"), handoff
    opened, after = handoff["opened"], handoff["after"]
    assert opened["foldingA"], ("B opened inside A's fade", handoff)
    assert opened["surfaceB"] != opened["surfaceA"], handoff
    assert (opened["open"], opened["value"]) == ("true", opened["surfaceB"]), handoff
    assert handoff["endedA"] and (after["open"], after["value"], after["z"]) == ("true", opened["surfaceB"], opened["z"]), handoff
    assert handoff["values"] and None not in handoff["values"] and handoff["values"][-1] == opened["surfaceB"], handoff
    page.keyboard.press("Escape")
    wait_facts(page, "project", lambda f: f["surfaceHidden"], "B's list closed")
    page.wait_for_function("() => !document.getElementById('project-panel').hasAttribute('data-rw-open')")
    assert transport.posts == [] and transport.decision_posts() == []


# The list's question rows as drawn, on a page of their own with the product's stylesheets: a question no listed work
# holds (no ⋯), a work's question (its ⋯) and a running work; each row's box, its View question's and its ⋯'s, and what
# a press at the ⋯'s centre hits.
_QUESTION_ROWS = """async (width) => {
    const { createRoomWork } = await import('/static/modules/room_work.js');
    const { emptyWorkState, reconcileWorkState } = await import('/static/modules/work_status.js');
    const work = (id, extra) => ({ work_id: id, room: 1, name: '', kind: 'task', project_id: '', episode: { task_id: id, live: true },
        activity: 'working', transition: 'none', call: '', because: [], tails: [], turn: [], release: 'self',
        members: { ids: [id] }, controls: [], since: 0, confirmed: true, mark: 'moving', live: true, ...extra });
    const asking = work('t-ask', { activity: 'waiting', live: false, mark: 'still', release: 'owner',
        because: [{ code: 'owner_answer', text: 'Waiting for your answer' }], turn: [{ kind: 'question', task_id: 't-ask', quiz_id: 'q-ask' }],
        controls: [{ action: 'stop', target: 't-ask' }] });
    const running = work('t-run', { controls: [{ action: 'pause', target: 't-run' }, { action: 'stop', target: 't-run', scope: 'cascade' }] });
    const room = { activity: 'waiting', transition: 'none', call: '', amber: true, mark: 'still', confirmed: true,
        turn: [{ kind: 'open_question', task_id: 't-old', quiz_id: 'q-old' }], works: ['t-ask', 't-run'] };
    const state = reconcileWorkState(emptyWorkState(), { supervisor_ready: true, works: [asking, running], works_complete: true,
        works_gaps: [], work_summary: { counts: {}, turn: 0, confirmed: true }, rooms: { 1: room } }, 1);
    const page = document.querySelector('.page'), header = document.querySelector('.chat-page-header');
    const badge = document.querySelector('.status-badge');
    Object.assign(badge.dataset, { tone: 'wait', mark: 'still', owner: '1', amber: 'question' });
    window.rooms = createRoomWork({ page, statusBadge: badge, messagesDiv: document.querySelector('.chat-messages'),
        ws: { isConnected: () => true }, reading: { cancel() {}, scroll() {} }, works: () => state,
        stateSnapshots: { latest: () => ({ supervisor_ready: true, works: [], works_complete: true }) },
        liveCardRecords: new Map(), pendingSubmissions: new Map() });
    header.querySelector('.rw-trigger').click();
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    return true;
}"""
_QUESTION_GEOMETRY = """(size) => {
    const list = document.querySelector('.chat-page-header .rw-list');
    list.style.inlineSize = size;
    const box = (el) => { if (!el) return null; const r = el.getBoundingClientRect(); return { l: r.left, r: r.right, t: r.top, b: r.bottom }; };
    return [...list.querySelectorAll('.rw-row')].map((row) => {
        const more = row.querySelector('.rw-more'), view = row.querySelector('.rw-pill-question');
        const centre = more ? (() => { const r = more.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })() : null;
        return { id: row.dataset.id, more: row.dataset.more, row: box(row), main: box(row.querySelector('.rw-main')), view: box(view),
            end: parseFloat(getComputedStyle(row).paddingInlineEnd), moreHit: centre ? more.contains(document.elementFromPoint(...centre)) : null };
    });
}"""


def test_a_question_row_without_its_more_gives_view_question_the_rows_end(room_ui):
    """A question's row with no ⋯ gives View question the row's end; a row with its ⋯ keeps that ⋯ whole and pressable;
    in a narrow list each View question goes under its row's words, and back beside them when the list widens (DESIGN
    "Room work status", review P5, owner 27.11.2026)."""
    page = room_ui["page"]
    page.set_viewport_size({"width": 1240, "height": 800})
    page.route("**/question-rows", lambda route: route.fulfill(content_type="text/html", body="""
        <!doctype html><html data-theme="dark" data-layout="docked"><head><meta charset="UTF-8">
        <link rel="stylesheet" href="/static/ui.css"><link rel="stylesheet" href="/static/style.css">
        <link rel="stylesheet" href="/static/room_work.css">
        <style>body{display:block;margin:0}.page{position:relative;width:560px;height:760px}</style></head>
        <body><div class="page active"><header class="chat-page-header app-page-header"><div class="app-page-title-block">
        <div class="app-page-title-row"><span class="app-page-title">Main</span></div></div>
        <div class="app-page-actions ui-chrome-group"><span class="status-badge">Waiting for your answer</span></div>
        </header><div class="chat-messages"></div></div></body></html>"""))
    page.goto(room_ui["url"] + "/question-rows")
    page.evaluate(_QUESTION_ROWS, 560)
    page.wait_for_selector(".chat-page-header .rw-row", state="attached")
    wide = {row["id"]: row for row in page.evaluate(_QUESTION_GEOMETRY, "")}
    assert [(key, wide[key]["more"]) for key in ("question:t-old:q-old", "t-ask", "t-run")] == [
        ("question:t-old:q-old", "0"), ("t-ask", "1"), ("t-run", "1")], wide
    bare = wide["question:t-old:q-old"]
    assert abs(bare["row"]["r"] - bare["end"] - bare["view"]["r"]) <= 1, ("View question at the row's end", bare)
    for key in ("t-ask", "t-run"):
        assert wide[key]["moreHit"] is True, ("the row's ⋯ whole and pressable", wide[key])
    asked = wide["t-ask"]
    assert asked["view"]["r"] <= asked["row"]["r"] - asked["end"] - 20, ("its ⋯ keeps the row's end", asked)
    for key in ("question:t-old:q-old", "t-ask"):
        assert abs(wide[key]["view"]["t"] - wide[key]["main"]["t"]) < wide[key]["main"]["b"] - wide[key]["main"]["t"], (
            "beside the row's words in a wide list", wide[key])
    narrow = {row["id"]: row for row in page.evaluate(_QUESTION_GEOMETRY, "300px")}
    for key in ("question:t-old:q-old", "t-ask"):
        assert narrow[key]["view"]["t"] >= narrow[key]["main"]["b"] - 0.5, ("under the row's words in a narrow list", narrow[key])
    assert narrow["t-ask"]["moreHit"] is True, narrow["t-ask"]
    again = {row["id"]: row for row in page.evaluate(_QUESTION_GEOMETRY, "")}
    assert again["question:t-old:q-old"]["view"]["t"] < again["question:t-old:q-old"]["main"]["b"], again
    page.evaluate("rooms.destroy()")


def test_search_taken_from_the_status_returns_there_also_when_already_open(room_ui):
    """Search opened from the draft with the keyboard, then taken again from the room's status while it is open: its
    Escape gives the keyboard back to the status, the door it was last taken from, and the query stays (review P3,
    owner 27.11.2026)."""
    transport = Transport(room_ui["page"], history={1: reading(6)}, projects=[PROJECT])
    page = open_app(room_ui, transport, viewport={"width": 1240, "height": 800})
    wait_facts(page, "main", lambda f: f["tone"] == "online", "an idle Main")
    page.locator("#chat-input").focus()
    page.keyboard.press("ControlOrMeta+f")
    page.wait_for_selector("#page-chat .chat-find:not([hidden])")
    page.keyboard.type("evidence")
    trigger(page).click()
    wait_facts(page, "main", lambda f: not f["surfaceHidden"], "the room's list over the open search")
    page.locator("#page-chat .rw-extras [data-room-command='search']").click()
    wait_facts(page, "main", lambda f: f["surfaceHidden"], "the list closed")
    field = page.locator("#page-chat .chat-find-input")
    assert field.input_value() == "evidence" and field.evaluate("(el) => el === document.activeElement")
    page.keyboard.press("Escape")
    page.wait_for_selector("#page-chat .chat-find", state="hidden")
    wait_facts(page, "main", lambda f: f["active"]["isTrigger"], "Escape back to the status")
    assert transport.posts == []


def test_both_search_doors_read_the_installed_translation(room_ui):
    """Search this chat in the room's list and in the composer's "+" read the install's one translation of those words,
    a memory that holds only the composer's source text serving both (review P2, owner 27.11.2026)."""
    transport = Transport(room_ui["page"], history={1: reading(6)}, projects=[PROJECT])
    page = open_app(room_ui, transport, viewport={"width": 1240, "height": 800})
    wait_facts(page, "main", lambda f: f["tone"] == "online", "an idle Main")
    page.evaluate("""async () => { const i18n = await import('/static/modules/i18n.js');
        i18n.setMissTransport(() => Promise.resolve(null));
        i18n.applyPayload({ language: 'de', english: false, entries: { 'Search this chat': { text: 'Diesen Chat durchsuchen' } } }); }""")
    trigger(page).click()
    wait_facts(page, "main", lambda f: not f["surfaceHidden"], "the room's list")
    room_door = page.locator("#page-chat .rw-extras [data-room-command='search']").inner_text().strip()
    page.keyboard.press("Escape")
    wait_facts(page, "main", lambda f: f["surfaceHidden"], "the list closed")
    page.locator("#chat-plus").click()
    composer_door = page.locator(".chat-plus-menu [data-plus-item='search']")
    composer_door.wait_for()
    page.wait_for_function("() => document.querySelector('.chat-plus-menu [data-plus-item=\"search\"]').textContent.includes('Diesen')")
    assert [room_door, composer_door.inner_text().strip()] == ["Diesen Chat durchsuchen"] * 2
    page.keyboard.press("Escape")
    assert transport.posts == []


# ------------------------------------------------------------------------------------------------
# Responsive light/dark geometry and screenshots over real scrolling content.

_BAR_GEOMETRY = """(scope) => {
    const bar = scope === 'main' ? document.querySelector('#page-chat .chat-page-header')
        : document.querySelector('#project-panel .project-panel-bar');
    const box = (el) => { const r = el.getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height, bottom: r.bottom }; };
    const visible = (el) => el.getClientRects().length > 0 && getComputedStyle(el).visibility !== 'hidden';
    const trigger = bar.querySelector('.rw-trigger');
    const badge = trigger.querySelector('.status-badge');
    const title = bar.querySelector('.app-page-title');
    const neighbours = [...bar.querySelectorAll('button, .chat-budget-pill')]
        .filter((el) => visible(el) && el !== trigger && !trigger.contains(el) && !el.closest('.rw-shade-anchor'))
        .map((el) => ({ name: el.id || el.dataset.chatCommand || String(el.className).split(' ')[0], ...box(el) }));
    const shade = document.getElementById(trigger.getAttribute('aria-controls'));  // the work Shade, not the chip's
    const alpha = (color) => { const m = color.match(/rgba?\\(([^)]+)\\)/); if (!m) return color === 'transparent' ? 0 : 1;
        const parts = m[1].split(/[ ,/]+/).filter(Boolean); return parts.length > 3 ? parseFloat(parts[3]) : 1; };
    const reachable = [...(shade?.querySelectorAll('.rw-more, .rw-main') || [])].filter(visible).every((el) => {
        const r = el.getBoundingClientRect(); const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
        return Boolean(hit) && (hit === el || el.contains(hit)); });
    return { bar: box(bar), capsule: box(bar.querySelector('.app-page-title-row')), title: box(title), trigger: box(trigger),
             neighbours, word: badge.textContent.trim(),
             clipped: badge.scrollWidth > badge.clientWidth + 0.5, wordShown: visible(badge), markShown: Boolean([...trigger
                 .querySelectorAll('.status-mark, .rw-question')].find(visible)), label: trigger.getAttribute('aria-label'), note: !trigger.querySelector('.rw-sr').hidden,
             shade: shade && !shade.hidden ? box(shade) : null, shadeAlpha: shade ? alpha(getComputedStyle(shade).backgroundColor) : null,
             reachable, vw: innerWidth, vh: innerHeight, overflow: document.documentElement.scrollWidth - innerWidth };
}"""

# The model-wait owner's own row shape (web/tests/model_wait.test.js), for the access-wait word.
_ACCESS_WAIT = {"wait_id": "w-geo", "revision": 1, "task_attempt": 1, "role": "main", "reason": "quota",
                "model": "claudexor::source-a=same-model", "source": "source-a", "credential_harness": "codex",
                "credential_profile_id": "personal", "auto_continue": True, "state": "waiting", "worker_slot_held": True}


def header_states(room):
    """Named census states that give the room's header its different words, one after another."""
    where = {} if room == "main" else {"chat_id": PROJECT["chat_id"], "project_id": PROJECT["id"]}
    ask = activity("g-ask", kind="direct_chat", client_message_id="cm-geo", **waited("q-geo"), **where)
    states = [
        ("idle", []),
        ("live", [activity("g-live", **where)]),
        ("queued", [activity("g-queued", "queued", **where)]),
        ("finalizing", [activity("g-fin", "finalizing", **where)]),
        ("access", [activity("g-access", model_waits={"w-geo": _ACCESS_WAIT}, **where)]),
        ("answer", [ask]),
        ("pausing", [activity("g-pausing", "budget_pausing", pause_cause="owner", **where)]),
        ("paused", [activity("g-paused", "budget_paused", pause_cause="owner", **where)]),
        ("unknown", [activity("g-unknown", "unknown", **where)]),
        # A fresh question (its own id and quiz): the client remembers a question that left the census.
        ("live+answer", [activity("g-live", **where), activity("g-ask2", kind="direct_chat", client_message_id="cm-geo2",
                                                             **waited("q-geo2"), **where)]),
    ]
    if room == "project":
        # A Project hold (ouroboros/project_admission.py): the room waits; the hold's label is its row's reason.
        states.append(("hold", [activity("g-hold", "queued", project_admission_hold={
            "label": "Waiting for task scope verification"}, **where)]))
    return states


# The room words the header says for each named state; a reason is said on the room's rows, never here.
HEADER_WORDS = {"idle": "Online", "live": "Working", "queued": "Queued", "finalizing": "Finalizing…", "access": "Waiting",
                "answer": "Waiting for your answer", "pausing": "Pausing…", "paused": "Paused",
                "unknown": "Activity unconfirmed", "live+answer": "Working", "hold": "Waiting"}


def settle_unfold(page, room):
    """Wait until the room's Shade has finished unfolding (its 170 ms entrance slides it 6px), so geometry reads its
    resting place rather than a frame of the animation."""
    root = "#page-chat" if room == "main" else "#project-panel"
    page.wait_for_function("""(root) => { const s = document.querySelector(`${root} .rw-shade:not(.cx-shade)`);
        return Boolean(s) && !s.hidden && !(s.getAnimations?.() || []).some((a) => a.playState === 'running'); }""",
                           arg=root, timeout=10_000)
    settle_frames(page)


def settled_bar(page, room, expected, previous, timeout=15):
    """The bar once the census has repainted it: the expected word when known, else a word that changed from the
    previous state's and held still for a moment (a census read lands asynchronously, more so under load)."""
    deadline, last, stable = time.monotonic() + timeout, None, 0
    while time.monotonic() < deadline:
        sample = page.evaluate(_BAR_GEOMETRY, room)
        if expected is not None and sample["word"] == expected:
            settle_frames(page)
            return page.evaluate(_BAR_GEOMETRY, room)
        if expected is None and (previous is None or sample["word"] != previous["word"]):
            stable = stable + 1 if last and last["word"] == sample["word"] else 0
            if stable >= 3:
                return sample
        last = sample
        page.wait_for_timeout(100)
    raise AssertionError(("the header never settled", room, expected, last))


def assert_word_never_moves_the_bar(page, transport, room, tag, *, phone=False):
    """Every word the header can say leaves the bar's height and every other control's box where they were,
    keeps the word whole (the title yields first) and overflows nothing; on a phone (a finger) the capsule shows the name
    and the mark in every state, so it keeps its width, while a mouse keeps the word wherever it fits. The control's computed name says the status and what waits either way."""
    from playwright.sync_api import expect

    samples, previous = {}, None
    for name, activities in header_states(room):
        transport.activities = activities
        transport.refresh()
        samples[name] = previous = settled_bar(page, room, HEADER_WORDS.get(name), previous)
        said = {"live+answer": "Working · A question waits for your answer"}.get(name, previous["word"])
        expect(trigger(page, room)).to_have_accessible_name(said)
    evidence(f"bar-words-{room}-{tag}", samples)
    words = [sample["word"] for sample in samples.values()]
    assert len(set(words)) >= 7, ("the census states reached the header as different words", words)
    first = samples["idle"]
    for name, sample in samples.items():
        assert abs(sample["bar"]["h"] - first["bar"]["h"]) <= 0.5, ("a word never resizes the bar", name, sample, first)
        assert abs(sample["trigger"]["h"] - first["trigger"]["h"]) <= 0.5, ("the status never wraps", name, sample)
        assert abs(sample["title"]["x"] - first["title"]["x"]) <= 0.5, ("the title keeps its place", name, sample)
        assert [n["name"] for n in sample["neighbours"]] == [n["name"] for n in first["neighbours"]], (name, sample)
        moved = [(a, b) for a, b in zip(first["neighbours"], sample["neighbours"])
                 if any(abs(a[k] - b[k]) > 0.5 for k in ("x", "y", "w", "h"))]
        assert not moved, ("a word never moves a neighbouring control", name, sample["word"], moved)
        assert not sample["clipped"], ("the status word stays whole; the title ellipsizes first", name, sample)
        assert sample["overflow"] <= 0, (name, sample)
        assert sample["markShown"], (name, sample)
        if room == "main" and not phone:
            assert sample["wordShown"], ("a mouse keeps the word that fits, in a narrow window too", name, sample)
        if phone:
            assert not sample["wordShown"] and abs(sample["capsule"]["w"] - first["capsule"]["w"]) <= 0.5, (name, sample, first)
    # What waits for the owner is said in words beside another word only, never beside its own (the marks of every
    # state: tests/test_status_marks_room_browser.py).
    assert [name for name, sample in samples.items() if sample["note"]] == ["live+answer"], samples
    assert samples["live+answer"]["word"] == samples["live"]["word"], samples
    if room == "project":
        assert samples["hold"]["word"] == "Waiting", samples["hold"]


@pytest.mark.parametrize("width,height", [(390, 844), (700, 800), (1040, 720), (1440, 860)])
def test_header_words_never_move_a_neighbour_or_resize_the_bar(room_ui, width, height):
    long_project = {**PROJECT, "name": "Archive evidence review — cross-checking every cited page against its source"}
    page = room_ui["new_page"](viewport={"width": width, "height": height}, has_touch=width == 390)
    transport = Transport(page, history={1: reading(8), 42: reading(6, 0, "Project")}, projects=[long_project])
    open_app({**room_ui, "page": page}, transport, theme="light")
    facts = page.evaluate("() => [document.documentElement.dataset.layout, document.documentElement.dataset.pointer]")
    assert facts == ["stack" if width < 720 else "docked", "coarse" if width == 390 else "fine"], facts
    tag = f"{width}x{height}"
    assert_word_never_moves_the_bar(page, transport, "main", tag, phone=width == 390)
    capture(page, f"bar-words-main-{tag}")
    transport.activities = []
    transport.refresh()
    open_project(page, long_project)
    assert_word_never_moves_the_bar(page, transport, "project", tag, phone=width == 390)
    capture(page, f"bar-words-project-{tag}")
    evidence(f"bar-words-console-{tag}", transport.console)


def test_a_phone_capsule_is_never_empty_and_keeps_a_fingers_reach(room_ui):
    """A state that draws no mark (`Starting…`) keeps its word on a phone, in Main, in a Project whose long name leaves
    it little room, and in Telegram's shared row; its start still reads. Once a mark is drawn the small control reaches
    a finger's 44 px all the same, over none of its neighbours."""
    long_project = {**PROJECT, "name": "Archive evidence review — cross-checking every cited page against its source"}
    page = room_ui["new_page"](viewport={"width": 390, "height": 844}, has_touch=True)
    transport = Transport(page, history={1: reading(4), 42: reading(3, 0, "Project")}, projects=[long_project])
    ready = transport.body
    transport.body = lambda **_: ready(ready=False)
    open_app({**room_ui, "page": page}, transport)
    drawn = """(root) => { const t = document.querySelector(`${root} .rw-trigger:not([hidden])`), b = t.querySelector('.status-badge');
        return { word: b.textContent, width: b.getBoundingClientRect().width, start: (() => { const r = document.createRange();
            r.setStart(b.firstChild, 0); r.setEnd(b.firstChild, 3); return r.getBoundingClientRect().width; })(),
            mark: Boolean([...t.querySelectorAll('.status-mark, .rw-question')].find((el) => el.getClientRects().length)),
            label: t.getAttribute('aria-label') }; }"""
    seen = {}
    for place, root in (("main", "#page-chat"), ("telegram", "#page-chat"), ("project", "#project-panel")):
        if place == "project":
            open_project(page, long_project)
        page.evaluate("""(mode) => { document.documentElement.dataset.telegramFullscreen = mode;
            window.dispatchEvent(new Event('ouro:host-chrome')); }""", "active" if place == "telegram" else "expanded")
        settle_frames(page)
        page.wait_for_timeout(100)
        seen[place] = page.evaluate(drawn, root)
        capture(page, f"phone-markless-{place}")
    evidence(f"phone-markless-{room_ui['engine']}", seen)
    for place, one in seen.items():
        assert one["word"] == "Starting…" and not one["mark"], ("the case: a state with no mark", place, one)
        assert one["width"] > one["start"] > 0 and one["label"].startswith("Starting…"), (place, one)
    transport.body = ready
    transport.refresh()
    page.wait_for_function("() => document.querySelector('#project-panel .rw-trigger:not([hidden])').dataset.word === 'off'")
    settle_frames(page)
    reach = page.evaluate("""() => { const t = document.querySelector('#project-panel .rw-trigger:not([hidden])');
        const r = t.getBoundingClientRect(), x = r.x + r.width / 2, y = r.y + r.height / 2, bar = t.closest('.project-panel-bar');
        const own = ([px, py]) => t.contains(document.elementFromPoint(px, py));
        return { width: r.width, min: getComputedStyle(document.documentElement).getPropertyValue('--touch-target-min').trim(),
            hit: [[x - 21, y], [x + 21, y], [x, y - 21], [x, y + 21]].map(own),
            covered: [...bar.querySelectorAll('button')].filter((b) => b !== t && b.getClientRects().length && !b.closest('.rw-shade-anchor'))
                .filter((b) => { const n = b.getBoundingClientRect();
                    return [[n.left + 1, n.y + n.height / 2], [n.right - 1, n.y + n.height / 2]].some(own); }).length }; }""")
    assert reach["min"] == "44px" and reach["width"] < 44, ("the case: a small control under a finger", reach)
    assert all(reach["hit"]) and reach["covered"] == 0, reach


# A markless status in a tight bar: the word's box and the name's, each beside what its own font needs for a start (three
# letters and an ellipsis, or a shorter whole), and Panic whole, its letters' own width, inside the bar's own content box
# and the one a press reaches. `panel`: the Project panel inside its border. `lane`: the scrollbar the room's feed draws.
# `reach`: the status and Panic answer a finger's 44 px across. `rows`: the start inset of Main's folded Restart and of the
# list's own command beside it.
_TIGHT_START = """(root) => {
    const bar = document.querySelector(`${root} :is(.chat-page-header, .project-panel-bar)`);
    const pen = document.createElement('canvas').getContext('2d');
    const start = (el) => { const s = getComputedStyle(el), r = el.getBoundingClientRect();
        pen.font = `${s.fontWeight} ${s.fontSize} ${s.fontFamily}`;
        const letters = Array.from(el.textContent.trim()), wide = (text) => pen.measureText(text).width;
        return { text: el.textContent, x: r.x, w: r.width, shown: el.getClientRects().length > 0, whole: el.scrollWidth <= el.clientWidth,
            start: Math.min(wide(letters.join('')), wide(`${letters.slice(0, 3).join('')}\u2026`)) }; };
    const box = (el) => { const r = el.getBoundingClientRect(); return { x: r.x, right: r.right, w: r.width, h: r.height }; };
    const trigger = bar.querySelector('.rw-trigger:not([hidden])'), panic = bar.querySelector('[data-chat-command="panic"]');
    const p = panic.getBoundingClientRect(), hit = document.elementFromPoint(p.x + p.width / 2, p.y + p.height / 2);
    const edge = bar.getBoundingClientRect(), style = getComputedStyle(bar), ink = document.createRange();
    ink.selectNodeContents(panic);
    const reach = (el) => { const r = el.getBoundingClientRect(), y = r.y + r.height / 2;
        return [-21, 21].map((dx) => el.contains(document.elementFromPoint(r.x + r.width / 2 + dx, y))); };
    const inset = (el) => el && getComputedStyle(el).paddingInlineStart;
    const panel = bar.closest('.project-panel'), sheet = panel?.getBoundingClientRect();
    const feed = [...document.querySelectorAll(`${root} [id$="-messages"]`)].find((el) => el.getClientRects().length);
    return { reach: { trigger: reach(trigger), panic: reach(panic) }, gaveName: bar.querySelector('.app-page-title-row').dataset.title === 'off',
        rows: [inset(bar.querySelector('.rw-extras > [data-chat-command="restart"]')), inset(bar.querySelector('.rw-extras > .rw-command'))],
        fit: bar.dataset.fit || '', chip: bar.querySelector('.cx-chip')?.dataset.fit || '', triggers: bar.querySelectorAll('.rw-trigger:not([hidden])').length,
        word: trigger.dataset.word || '', badge: start(trigger.querySelector('.status-badge')),
        title: start(bar.querySelector('.app-page-title')), capsule: box(bar.querySelector('.app-page-title-row')), trigger: box(trigger),
        mark: [...trigger.querySelectorAll('.status-mark, .rw-question')].some((el) => el.getClientRects().length > 0),
        label: trigger.getAttribute('aria-label'),
        panic: { ...box(panic), whole: panic.scrollWidth <= panic.clientWidth, hit: panic.contains(hit), letters: ink.getBoundingClientRect().width },
        back: bar.querySelector('.shell-back')?.getBoundingClientRect().width || 0, close: box(document.getElementById('project-panel-close')),
        panel: sheet && { x: sheet.x + panel.clientLeft, right: sheet.right, w: sheet.width }, lane: feed.offsetWidth - feed.clientWidth,
        content: [edge.left + parseFloat(style.paddingLeft), edge.right - parseFloat(style.paddingRight)] }; }"""


# What the tightest bars draw besides letters, in px whatever the font; the rest of the bar is the letters' room.
# Telegram (style.css "Telegram's shared row"): the capsule's insets 4, the cut word's 4 and border 2, gap 8, Panic's insets
# 16 and border 2 = 36. Main has one more: its commands are a .ui-chrome-group, whose transparent 1 px border stays at the
# start where the row takes the group's padding and margin back; a Project's end group has no border.
# A desk's panel (room_work.css `data-fit="tight"`): Back 30, gap 8, the capsule's insets 12, the cut word's 8 and border 2,
# three gaps of 4, the chip's mark 30, Panic's insets 16 and border 2, and × 30 = 150.
_TIGHT_FURNITURE = {"telegram-main": 37, "telegram-project": 36, "docked-project": 150}


def assert_starts_read(seen, place):
    """By the page's own widths: the word shows its start, or takes all the room there is; the name gets the rest, up to its
    start, and Telegram's row gives a name with no room for one up whole."""
    word, name, inside = seen["badge"], seen["title"], seen["content"][1] - seen["content"][0]
    letters, furniture = seen["panic"]["letters"], _TIGHT_FURNITURE[place]
    room = inside - letters - furniture
    # One text: pytest shortens a tuple and would drop the numbers.
    sums = (f"\n{place}: {inside:.2f} px inside the bar - {letters:.2f} Panic's letters - {furniture} furniture = {room:.2f} px of room; "
            f"the word draws {word['w']:.2f} of its start's {word['start']:.2f}, the name {name['w']:.2f} of {name['start']:.2f}\n{seen}")
    if place == "docked-project":
        assert abs(seen["back"] - 30) <= 0.5, "the furniture counts Back" + sums
    # A start that fits is owed whole: a fraction short drops a letter. Half a pixel is for the rounding of a room too small.
    due = lambda start, space: start if start <= space else space - 0.5
    assert word["shown"] and (word["whole"] or word["w"] >= due(word["start"], room)), "the word's start, or all the room" + sums
    if place.startswith("telegram") and word["start"] + name["start"] > room:
        assert not name["shown"], "a name given up is not drawn at all" + sums
        return
    assert name["shown"] and (name["whole"] or name["w"] >= due(name["start"], room - word["w"])), "the name gets the rest" + sums
    # A desk's cut word keeps one least width in every font, 34 px (room_work.css `data-word="cut"`: 44 less its insets 8
    # and border 2), so the bar fits alike in every state; past that and its own start, the room is the name's.
    assert name["w"] >= name["start"] or word["w"] <= max(34, word["start"]) + 0.5, "the word takes no more than its start from a cut name" + sums


def assert_outer_insets(seen, place):
    """What the bar leaves outside its content box, by what is not the bar: a bar that pads itself more has less room and
    would excuse the starts it cuts. Telegram's row at 360 px: the device's insets 20 and 12 and the reserves for Telegram's
    controls, 124 beside its Close (Main), 104 beside its Back, 102 at the end. A desk's panel: 16 px and, on both sides, the
    lane of the scrollbar its feed draws; its last control, ×, ends where the content does, so none of the room goes unused."""
    if place == "docked-project":
        inset = 16 + seen["lane"]
        want = [seen["panel"]["x"] + inset, seen["panel"]["right"] - inset]
    else:
        want = [20 + (124 if place == "telegram-main" else 104), 360 - 12 - 102]
    assert all(abs(got - edge) <= 0.5 for got, edge in zip(seen["content"], want)), ("the bar's outer insets", place, seen["content"], want, seen)
    if place == "docked-project":
        assert abs(seen["close"]["right"] - want[1]) <= 0.5, ("× ends the bar", seen["close"], want, seen)


def assert_panic_whole(seen):
    panic = seen["panic"]
    assert panic["whole"] and panic["hit"] and panic["right"] <= seen["content"][1] + 0.5, ("Panic whole, in the bar and pressable", seen)


def with_wide(places, wide):
    """The places in the machine's own font, then on macOS `wide` ones in Verdana, so a Mac meets the widths Linux meets.
    Linux adds none (WebKit's own font there is a wide one, and Verdana is not installed), nor does Windows, never tried."""
    return [pytest.param(place, False, id=place) for place in places] + [
        pytest.param(place, True, id=f"{place}-wide") for place in wide if sys.platform == "darwin"]


def widen_type(page):
    """Every letter of the page in Verdana. Buttons name no font of their own, so the rule names every element."""
    def widened(route):
        sheet = route.fetch()
        route.fulfill(response=sheet, body=sheet.text() + "\n*, *::before, *::after { font-family: Verdana, sans-serif !important; }\n")
    page.route("**/static/style.css", widened)


def assert_wide_type(page, seen):
    """The wide case is one: Panic's letters really are drawn wider than the narrow fonts draw them."""
    narrow = page.evaluate("""() => { const s = getComputedStyle(document.querySelector('[data-chat-command="panic"]'));
        const pen = document.createElement('canvas').getContext('2d'); pen.font = `${s.fontWeight} ${s.fontSize} Arial`;
        return pen.measureText('Panic').width; }""")
    assert seen["panic"]["letters"] > narrow * 1.1, ("this machine drew no wide font", narrow, seen["panic"])


def steady_bar(page, width=None):
    """The shown Project's bar at rest, its panel `width` wide if asked: three readings in a row alike, two frames apart. The
    bar refits a frame after its size changes, so the wait counts frames: a slow machine passes no fit of the width before."""
    seen = []
    for _ in range(60):
        settle_frames(page)
        seen.append(page.evaluate(_TIGHT_START, "#project-panel"))
        applied = width is None or abs(seen[-1]["panel"]["w"] - width) <= 0.5
        if applied and len(seen) > 2 and seen[-1] == seen[-2] == seen[-3]:
            return seen[-1]
    assert applied, f"the panel did not take the width asked, {width} px\n{seen[-1]}"
    raise AssertionError(("the bar never came to rest", width, seen[-3:]))


def loosening_widths(read):
    """Where this font lets a desk's Project bar loosen, by widening the panel from its minimum: the last width that keeps
    the gaps tight, and 4 px on the first with the gaps whole and the chip still yielded."""
    narrowest, step, widest = 320, 4, 600
    for width in range(narrowest, widest + 1, step):
        seen = read(width)
        if seen["fit"] != "tight":
            break
    assert seen["fit"] == "", f"in this font the bar is still tight at {widest} px\n{seen}"
    assert width > narrowest, f"in this font the bar is not tight even at the panel's minimum, {narrowest} px\n{seen}"
    assert seen["chip"] == "mark", f"at {width} px the bar loosens, but the chip has not yielded\n{seen}"
    slack = seen["title"]["w"] - seen["title"]["start"]
    assert 0 <= slack < step, f"the bar loosens as soon as the name's start fits, yet at {width} px it has {slack:.2f} px over\n{seen}"
    return width - step, width


@pytest.mark.parametrize("place,wide", with_wide(["telegram-main", "telegram-project", "docked-project"], ["telegram-main", "docked-project"]))
def test_a_start_with_no_mark_still_reads_in_the_tightest_bars(room_ui, place, wide):
    """`Starting…` draws no mark, so its word is all the status shows: the tightest bars keep its start and the Project
    name's (Telegram's row may give a whole name up for the word) wherever the font leaves room for them, the word's first
    where it does not, and Panic whole; in Telegram Panic stays put once ready. Telegram's shared row at 360 px (its
    Close or Back, side insets 20 and 12), and a desk's Project at the panel's own minimum, 320 px, beside Main with a
    feed that scrolls (#5001)."""
    telegram = place.startswith("telegram")
    root = "#page-chat" if place == "telegram-main" else "#project-panel"
    room, tag = {**PROJECT, "name": "WWW dashboard"}, f"{place}-wide" if wide else place
    page = room_ui["new_page"](viewport={"width": 360, "height": 780} if telegram else {"width": 1100, "height": 722}, has_touch=telegram)
    if wide:
        widen_type(page)
    if telegram:
        page.add_init_script(telegram_sdk(insets={"top": 47, "bottom": 34, "left": 20, "right": 12}, content={"top": 46}))
    transport = Transport(page, history={1: reading(30), 42: reading(30, 0, "Project")}, projects=[room])
    ready = transport.body
    transport.body = lambda **_: ready(ready=False)
    open_app({**room_ui, "page": page}, transport)
    if telegram:
        page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    if place != "telegram-main":
        open_project(page, room)
    if not telegram:
        drag_project_panel(page, 200)
    page.wait_for_function("root => document.querySelector(`${root} .rw-trigger:not([hidden]) .status-badge`).textContent === 'Starting…'", arg=root)
    page.wait_for_timeout(300)
    settle_frames(page)
    seen = page.evaluate(_TIGHT_START, root)
    evidence(f"tight-start-{tag}", seen)
    capture(page, f"tight-start-{tag}")
    if wide:
        assert_wide_type(page, seen)
    assert not seen["mark"], ("the case: a state with no mark", seen)
    assert telegram or abs(seen["panel"]["w"] - 320) <= 0.5, ("the case: the panel's own minimum", seen)
    assert_outer_insets(seen, place)
    assert_starts_read(seen, place)
    assert seen["label"].startswith("Starting…"), seen
    assert_panic_whole(seen)
    assert seen["capsule"]["x"] >= seen["content"][0] - 0.5 and seen["capsule"]["right"] < seen["panic"]["x"], seen
    transport.body = ready
    transport.refresh()
    page.wait_for_function("""root => { const t = document.querySelector(`${root} .rw-trigger:not([hidden])`);
        return t.querySelector('.status-badge').textContent !== 'Starting…' && t.querySelector('.status-mark').getClientRects().length > 0; }""", arg=root)
    page.wait_for_timeout(300)
    settle_frames(page)
    then = page.evaluate(_TIGHT_START, root)
    evidence(f"tight-ready-{tag}", then)
    capture(page, f"tight-ready-{tag}")
    assert then["mark"] and then["panic"]["whole"] and then["panic"]["hit"], then
    assert_outer_insets(then, place)
    if telegram:
        assert all(abs(then["panic"][k] - seen["panic"][k]) <= 0.01 for k in ("x", "right", "w", "h")), ("Panic never moves", seen, then)
        assert all(all(one["reach"][k]) for one in (seen, then) for k in ("trigger", "panic")), ("a finger's reach", seen, then)
    if place == "telegram-main":
        assert seen["rows"] == then["rows"] and seen["rows"][0] == seen["rows"][1] == "12px", ("Restart keeps its row's inset", seen, then)


@pytest.mark.parametrize("place,wide", with_wide(["docked", "telegram"], ["docked"]))
def test_a_projects_bar_fits_alike_in_every_state_and_on_every_return(room_ui, place, wide):
    """Every Project shares one bar, and only the room shown fits it: A, then B, then A again (and the phone's insets
    said anew) reads as the first visit did. On a desk the bar's fit holds from `Starting…` through every status, so
    neither the chip nor Panic moves, on both sides of the width where the font lets the bar loosen: the last with its
    gaps tightened, and the first with the gaps whole and the chip still yielded. In Telegram's row Panic keeps its 8 px
    gap and both controls a finger's reach."""
    docked, tag = place == "docked", f"{place}-wide" if wide else place
    room = {**PROJECT, "name": "Телефония — звонки агента" if docked else "WWW dashboard"}
    other = {**OTHER_PROJECT, "name": "WWW dashboard" if docked else "Телефония — звонки агента"}
    page = room_ui["new_page"](viewport={"width": 915, "height": 643} if docked else {"width": 360, "height": 780}, has_touch=not docked)
    if wide:
        widen_type(page)
    if not docked:
        page.add_init_script(telegram_sdk(insets={"top": 47, "bottom": 34, "left": 20, "right": 12}, content={"top": 46}))
    page.route("**/api/ui/preferences*", lambda route: route.fulfill(json={"sidebar_width": 280}))
    transport = Transport(page, history={1: reading(30), 42: reading(30, 0, "Project"), 43: reading(30, 0, "Release")}, projects=[room, other])
    ready = transport.body
    transport.body = lambda **_: ready(ready=False)
    open_app({**room_ui, "page": page}, transport)
    if not docked:
        page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")

    def read(width=None, rest=300):
        if width:
            page.evaluate("w => document.documentElement.style.setProperty('--project-panel-width', `${w}px`)", width)
        page.wait_for_timeout(rest)
        return steady_bar(page, width)

    def fits(seen, *more):
        return {k: seen[k] for k in ("fit", "chip", "triggers", "panic", *more)}
    drawn = ("word", "gaveName", "badge", "title", "capsule")
    open_project(page, room)
    tight, loose = loosening_widths(lambda width: read(width, rest=0)) if docked else (None, None)
    first = read(loose)
    if wide:
        assert_wide_type(page, first)
    assert_outer_insets(first, f"{place}-project")
    assert_panic_whole(first)
    open_project(page, other)
    read()
    open_project(page, room)
    seen = {"first": first, "return": read()}
    if not docked:
        page.evaluate("() => window.__tg.insets({ left: 20 }, {})")
        seen["insets"] = read()
        for one in seen.values():
            assert abs(one["panic"]["x"] - one["capsule"]["right"] - 8) <= 0.5, ("the row's own gap", one)
            assert all(one["reach"]["trigger"] + one["reach"]["panic"]), ("a finger's reach", one)
    evidence(f"project-return-{tag}", seen)
    capture(page, f"project-return-{tag}")
    for when, one in seen.items():
        assert fits(one, *drawn) == fits(first, *drawn), (when, one, first)
    if not docked:
        return
    # The loose width first: there a bar that is fitted state by state moves Panic.
    states = {w: {"starting": read(w)} for w in (loose, tight)}
    transport.body = ready
    for name, rows in (("online", []), ("queued", [activity("fit-queued", "queued", chat_id=42, project_id=room["id"])]),
                       ("working", [activity("fit-working", "thinking", chat_id=42, project_id=room["id"])])):
        transport.activities = rows
        transport.refresh()
        page.wait_for_function("t => document.querySelector('#project-panel .rw-trigger:not([hidden]) .status-badge').textContent.startsWith(t)",
                               arg={"online": "Online", "queued": "Queued", "working": "Thinking"}[name])
        for w, got in states.items():
            got[name] = read(w)
            capture(page, f"project-fit-{tag}-{w}-{name}")
    evidence(f"project-fit-states-{tag}", states)
    assert states[tight]["starting"]["fit"] == "tight" and states[loose]["starting"]["fit"] == "", states
    for w, got in states.items():
        for name, one in got.items():
            assert_outer_insets(one, "docked-project")
            assert fits(one) == fits(got["starting"]), (w, name, one, got["starting"])
            assert one["title"]["w"] >= one["title"]["start"], ("the name's start", w, name, one)
        word = got["starting"]["badge"]
        assert word["shown"] and word["w"] >= word["start"], ("the word's start beside the name's", w, got["starting"])


def assert_hangs_under_capsule(shade, capsule, what):
    """The work list is a sheet of its own under the bar's capsules: from the status capsule's left edge, a gap
    (``--space-2``, 8px) below it (DESIGN "Room work status")."""
    assert abs((shade["y"] - capsule["bottom"]) - 8) <= 1.5, (what, "a gap below the status capsule", shade, capsule)
    assert abs(shade["x"] - capsule["x"]) <= 1.5, (what, "from the status capsule's left edge", shade, capsule)


def assert_project_backing(page):
    facts = page.locator("#project-panel").evaluate("""el => {
        const s = getComputedStyle(el);
        const m = s.backgroundColor.match(/rgba?\\(([^)]+)\\)/);
        const parts = m ? m[1].split(/[ ,/]+/).filter(Boolean) : [];
        return { color: s.backgroundColor, opacity: Number(s.opacity),
                 alpha: parts.length === 3 ? 1 : Number(parts[3] || 0) };
    }""")
    assert facts["alpha"] == 1 and facts["opacity"] == 1, ("Project reading backing", facts)


@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("width,height", [(1100, 722), (390, 844)])
def test_shade_geometry_light_dark_and_screenshots(room_ui, width, height, theme):
    history = {1: [*reading(14), progress("rw-live", "Comparing the cited pages.", 30, suggested_name=LONG_NAME),
                   progress("rw-pausing", "Collecting appendix evidence.", 31, suggested_name="Collect appendix evidence"),
                   *reading(6, 32, "Later")],
               42: [*reading(12, 0, "Project"), progress("p-live", "Reading the archive.", 30,
                                                          suggested_name="Read the archive folder")]}
    transport = Transport(room_ui["page"], history=history, projects=[PROJECT], details={
        "rw-far": {"task_id": "rw-far", "status": "running", "suggested_name": "Index the archived notes"}},
        activities=[activity("rw-live"), activity("rw-pausing", "budget_paused", pause_cause="owner"),
                    activity("rw-far", "queued"),
                    activity("p-live", chat_id=42, project_id=PROJECT["id"]),
                    activity("p-hold", "queued", chat_id=42, project_id=PROJECT["id"],
                             project_admission_hold={"label": "Waiting for Project access"})])
    page = open_app(room_ui, transport, theme=theme, viewport={"width": width, "height": height})
    tag = f"{width}x{height}-{theme}"
    for room in ("main", "project"):
        if room == "project":
            open_project(page, PROJECT)
            page.locator("#panel-pchat-rw-proj .chat-messages, #pchat-rw-proj-messages").first.evaluate(
                "el => { el.scrollTop = Math.round(el.scrollHeight * 0.5); }")
            # Wait for the panel's opening transition before judging its settled material.
            page.wait_for_function("getComputedStyle(document.querySelector('#project-panel')).opacity === '1'")
            assert_project_backing(page)
        else:
            page.locator("#chat-messages").evaluate("el => { el.scrollTop = Math.round(el.scrollHeight * 0.5); }")
        wait_facts(page, room, lambda f: f["tone"] == "live", f"the {room} live control")
        page.wait_for_timeout(250)
        closed = page.evaluate(_BAR_GEOMETRY, room)
        capture(page, f"{room}-closed-{tag}")
        trigger(page, room).click()
        wait_facts(page, room, lambda f: len(f["rows"]) == (3 if room == "main" else 2), f"the {room} rows")
        settle_unfold(page, room)
        opened = page.evaluate(_BAR_GEOMETRY, room)
        capture(page, f"{room}-open-{tag}")
        evidence(f"geometry-{room}-{tag}", {"closed": closed, "open": opened})
        moved = [(a, b) for a, b in zip(closed["neighbours"], opened["neighbours"])
                 if any(abs(a[k] - b[k]) > 0.5 for k in ("x", "y", "w", "h"))]
        assert not moved, ("opening moves no neighbouring control", moved)
        assert abs(opened["bar"]["h"] - closed["bar"]["h"]) <= 0.5, ("opening never resizes the bar", closed, opened)
        shade, bar = opened["shade"], opened["bar"]
        assert shade, opened
        assert_hangs_under_capsule(shade, opened["capsule"], f"{room} {tag}")
        assert shade["x"] >= bar["x"] - 0.5 and shade["x"] + shade["w"] <= bar["x"] + bar["w"] + 0.5, (shade, bar)
        assert shade["x"] >= 0 and shade["x"] + shade["w"] <= opened["vw"] and shade["bottom"] <= opened["vh"], opened
        assert opened["shadeAlpha"] == 1, "content never shows through the Shade"
        assert opened["reachable"], "every row target is the element hit at its centre"
        assert opened["overflow"] <= 0, opened
        if room == "project":
            assert_project_backing(page)
        page.keyboard.press("Escape") if facts(page, room)["active"]["inSurface"] else trigger(page, room).click()
        wait_facts(page, room, lambda f: f["surfaceHidden"], f"the {room} Shade closed")
    # Falsify the same consumer oracle, rather than accepting a new source spelling.
    panel = page.locator("#project-panel")
    original_style = panel.get_attribute("style")
    panel.evaluate("el => el.style.setProperty('background', 'transparent', 'important')")
    try:
        with pytest.raises(AssertionError, match="Project reading backing"):
            assert_project_backing(page)
    finally:
        panel.evaluate("(el, value) => value === null ? el.removeAttribute('style') : el.setAttribute('style', value)", original_style)
    assert_project_backing(page)
    evidence(f"console-{tag}", transport.console)


def test_tool_count_tracks_the_open_journal_and_forgets_only_the_old_estimate(room_ui):
    page = room_ui['page']
    transport = Transport(page, activities=[activity('calls')], details={'calls': {'task_id': 'calls', 'status': 'running'}})
    open_app(room_ui, transport)

    def log(kind, attempt=1, **fields):
        transport.send({'type': 'log', 'chat_id': 1, 'data': {'task_id': 'calls', 'type': kind,
                        'ts': '2026-10-14T12:00:00Z', 'task_attempt': attempt, **fields}})

    card = page.locator('.chat-live-card[data-task-id="calls"]')
    meta = card.locator('[data-live-meta]')
    row = card.locator('[data-live-timeline] .chat-live-line-head').filter(has_text='tool call')
    log('task_started')
    log('task_metrics_event', tool_calls=1, tool_call_counts={'read_file': 1})
    log('tool_call_started', tool='read_file', invocation_id='first', tool_call_id='a')
    log('tool_call_started', tool='web_search', invocation_id='second', tool_call_id='b')
    card.locator('[data-live-disclosure]').click()
    row.filter(has_text='2 tool calls').wait_for()
    assert '2 tool calls' in meta.inner_text()
    row.click()
    assert 'web_search' in card.locator('.chat-live-line-body:visible').inner_text()
    log('task_metrics_event', tool_calls=7)
    row.filter(has_text='7 tool calls').wait_for()
    assert '7 tool calls' in meta.inner_text()
    partial = card.locator('.chat-live-line-body:visible').inner_text()
    assert 'web_search' in partial and 'incomplete' in partial, partial
    transport.set('calls', task_attempt=2)
    log('task_started', attempt=2)
    meta.filter(has_text='2 tool calls').wait_for()
    assert '2 tool calls' in row.inner_text()
    assert 'web_search' in card.locator('.chat-live-line-body:visible').inner_text()


def test_reply_in_the_same_frame_as_a_wheel_at_the_live_edge(room_ui):
    page = room_ui['page']
    transport = Transport(page, history={1: reading(10)})
    open_app(room_ui, transport)
    feed = page.locator('#chat-messages')
    gap = 'f => f.scrollHeight - f.clientHeight - f.scrollTop'
    assert feed.evaluate('f => f.scrollTop') > 0 and abs(feed.evaluate(gap)) <= 2
    for direction in (1, -1):
        feed.evaluate('''(f, direction) => {
            f.dispatchEvent(new WheelEvent('wheel', {deltaY: direction * 80, bubbles: true}));
            window.__ouroWs.emit('chat', {type: 'chat', chat_id: 1, role: 'assistant',
                content: `Arrival ${direction}. ` + 'The answer continues. '.repeat(24),
                ts: direction > 0 ? '2026-10-14T12:01:00Z' : '2026-10-14T12:02:00Z'});
        }''', direction)
        reply = feed.locator('.chat-bubble.assistant').filter(has_text=f'Arrival {direction}.')
        reply.wait_for(state='attached')
        settle_frames(page)
        if direction > 0:
            assert abs(feed.evaluate(gap)) <= 2
            assert reply.evaluate('''n => n.getBoundingClientRect().bottom <=
                document.querySelector('.chat-field').getBoundingClientRect().top''')
        else:
            assert feed.evaluate(gap) > 48, 'a gesture away keeps the older passage'


# One read of the "calls" card's Notes box: its scroll metrics, its single tool-fold toggle with the row around
# it and, when `needle` names a row by its words, that row's edges relative to the box's top edge.
# `disclosureFocused` shows where focus went when the toggle no longer holds it.
_TOOLFOLD_NOTES = r"""(needle) => {
    const card = document.querySelector('.chat-live-card[data-task-id="calls"]');
    const box = card?.querySelector('[data-live-timeline]');
    const toggle = box?.querySelector('[role="button"][aria-expanded]');
    const controls = toggle?.getAttribute('aria-controls');
    const body = controls ? document.getElementById(controls) : null;
    const boxTop = box?.getBoundingClientRect().top ?? 0;
    const rows = box ? [...box.children] : [];
    const fold = toggle ? rows.find((node) => node.contains(toggle)) : null;
    const read = needle ? rows.find((node) => node.textContent.includes(needle)) : null;
    const edge = (node, side) => (node ? node.getBoundingClientRect()[side] - boxTop : null);
    return {
        rows: rows.length, scroll: box?.scrollTop ?? 0, content: box?.scrollHeight ?? 0,
        toEnd: box ? box.scrollHeight - box.scrollTop - box.clientHeight : 0,
        view: box?.clientHeight ?? 0, overflowY: box ? getComputedStyle(box).overflowY : '',
        toggles: box ? box.querySelectorAll('[role="button"][aria-expanded]').length : 0,
        head: toggle ? toggle.textContent.replace(/\s+/g, ' ').trim() : '',
        open: toggle?.getAttribute('aria-expanded') === 'true',
        focused: Boolean(toggle) && document.activeElement === toggle,
        disclosureFocused: Boolean(card) && document.activeElement === card.querySelector('[data-live-disclosure]'),
        body: body ? body.textContent : '', bodyHeight: body ? body.getBoundingClientRect().height : 0,
        lineHeight: body ? parseFloat(getComputedStyle(body).lineHeight) || 16 : 16,
        foldHeight: fold ? fold.getBoundingClientRect().height : 0, foldBottom: edge(fold, 'bottom'),
        line: edge(read, 'top'), lineBottom: edge(read, 'bottom'),
    };
}"""

# Scrolls that box so the row matching `needle` sits `offset` px under the box's own top edge.
_READ_AT_NOTE = """([needle, offset]) => {
    const box = document.querySelector('.chat-live-card[data-task-id="calls"] [data-live-timeline]');
    const row = [...box.children].find((node) => node.textContent.includes(needle));
    box.scrollTop += row.getBoundingClientRect().top - box.getBoundingClientRect().top - offset;
}"""


def wait_toolfold_notes(page, needle, predicate, what, timeout=20):
    deadline = time.monotonic() + timeout
    current = None
    while time.monotonic() < deadline:
        current = page.evaluate(_TOOLFOLD_NOTES, needle)
        if predicate(current):
            return current
        page.wait_for_timeout(100)
    raise AssertionError(f"timed out waiting for {what}: {json.dumps(current, ensure_ascii=False, indent=1)}")


def test_open_calls_row_growing_above_the_read_line_keeps_that_line_in_place(room_ui):
    """A reader opens the tool-call row in the Notes list, scrolls that list to a later note and stops there. More
    calls arrive for the open row and make it taller above the note: the note stays where the reader left it and
    the row stays open (DESIGN principle 6: fresh data holds the reading place)."""
    page = room_ui['page']
    transport = Transport(page, activities=[activity('calls')], details={'calls': {'task_id': 'calls', 'status': 'running'}})
    open_app(room_ui, transport, viewport={'width': 390, 'height': 844})

    def log(kind, **fields):
        transport.send({'type': 'log', 'chat_id': 1, 'data': {'task_id': 'calls', 'type': kind,
                        'ts': _ts(9, 0), 'task_attempt': 1, **fields}})

    def say(index):
        text = f'Note {index}: the delivery kept moving and nothing here needed a decision.'
        transport.send({'type': 'chat', 'chat_id': 1, 'task_id': 'calls', 'role': 'assistant', 'is_progress': True,
                        'narration': True, 'text': text, 'content': text, 'ts': _ts(9, index)})

    card = page.locator('.chat-live-card[data-task-id="calls"]')
    log('task_started')
    say(0)
    # The one call a reader will later open and watch grow: made first, so every later note lands below it.
    log('tool_call_started', tool='inspect_ledger', invocation_id='open-0', tool_call_id='open-0')
    for index in range(1, 30):
        say(index)
    wait_toolfold_notes(page, '', lambda s: s['rows'] == 31, 'all thirty-one rows painted')

    card.locator('[data-live-disclosure]').click()
    card.locator('[data-live-timeline] [role="button"][aria-expanded]').click()
    wait_toolfold_notes(page, '', lambda s: s['open'], 'the calls row open')
    page.evaluate(_READ_AT_NOTE, ['Note 10:', 40])
    settle_frames(page)

    before = wait_toolfold_notes(page, 'Note 10:', lambda s: s['line'] is not None, 'the read line placed')
    assert before['overflowY'] in ('auto', 'scroll'), before
    assert before['scroll'] > 0 and before['toEnd'] >= 100, before
    assert before['open'] and before['toggles'] == 1, before
    # The growing row lies wholly above the visible part of the list, the read line wholly inside it.
    assert before['foldBottom'] <= 0 < before['line'], before
    assert before['lineBottom'] <= before['view'], before

    # Plain call frames with long names: at 390 px the open row needs several more text lines.
    names = ['reconcile_vendor_invoices', 'cross_check_shipping_manifests', 'summarize_contract_amendments']
    for index, name in enumerate(names, start=1):
        log('tool_call_started', tool=name, invocation_id=f'open-{index}', tool_call_id=f'open-{index}')
    wait_toolfold_notes(page, 'Note 10:', lambda s: names[-1] in s['body'], 'the new calls named in the open body')
    settle_frames(page)
    after = page.evaluate(_TOOLFOLD_NOTES, 'Note 10:')

    assert after['open'] and after['toggles'] == 1 and after['rows'] == before['rows'], (before, after)
    assert all(name in after['body'] for name in ['inspect_ledger', *names]), after
    one_line = before['lineHeight'] - 1
    assert after['bodyHeight'] - before['bodyHeight'] >= one_line, (before, after)
    assert after['foldHeight'] - before['foldHeight'] >= one_line, (before, after)
    assert after['content'] - before['content'] >= one_line, (before, after)
    assert after['foldBottom'] <= 0, after
    assert abs(after['line'] - before['line']) <= 2, (before, after)
    assert abs(after['lineBottom'] - before['lineBottom']) <= 2, (before, after)


@pytest.mark.parametrize('arrival', ['state-first', 'history-first', 'no-evidence', 'focus-moved'])
def test_open_calls_row_with_only_a_summary_keeps_focus_through_reconnect_and_a_new_run(room_ui, arrival):
    """A reader opens the Notes row that so far holds only the host's own total and focuses it from the keyboard.
    Reconnect reads state and history independently: the new attempt's census ends the old count even while
    history is still out. Its real calls adopt the open node in either order. If no calls arrive, the row leaves
    and only a reader who remained on it is focused on its parent (DESIGN principle 6)."""
    page = room_ui['page']
    transport = Transport(page, activities=[activity('calls')], details={'calls': {'task_id': 'calls', 'status': 'running'}})
    open_app(room_ui, transport, viewport={'width': 390, 'height': 844})

    def log(kind, **fields):
        transport.send({'type': 'log', 'chat_id': 1, 'data': {'task_id': 'calls', 'type': kind,
                        'ts': _ts(11, 0), 'task_attempt': 1, **fields}})

    note = 'Reading the delivery notes before anything else moved.'
    card = page.locator('.chat-live-card[data-task-id="calls"]')
    toggle = card.locator('[data-live-timeline] [role="button"][aria-expanded]')
    log('task_started')
    # An independent row, so the card stays visible whatever happens to the tool row.
    transport.send({'type': 'chat', 'chat_id': 1, 'task_id': 'calls', 'role': 'assistant', 'is_progress': True,
                    'narration': True, 'text': note, 'content': note, 'ts': _ts(11, 1)})
    log('task_metrics_event', tool_calls=3, tool_call_counts={'read_file': 2, 'web_search': 1})
    card.locator('[data-live-disclosure]').click()
    toggle.wait_for(state='visible')
    # Keyboard activation, not a click: WebKit does not reliably hand the browser's own focus to a clicked element.
    toggle.focus()
    page.keyboard.press('Enter')
    opened = wait_toolfold_notes(page, '', lambda s: s['open'] and s['focused'], 'the summary row open and focused')
    assert '3 tool calls' in opened['head'] and 'read_file' in opened['body'] and opened['toggles'] == 1, opened
    toggle.evaluate('node => { window.__rwOpenCalls = node; }')

    # While the socket is closed the room's history gains the second attempt with its two settled calls.
    observations = [{'key': f'tool:calls:retry-{index}', 'tool': tool, 'receipt': False, 'fact': 'settled',
                     'live': False, 'hostError': False, 'ts': _ts(11, 6 + index), 'status': 'ok'}
                    for index, tool in enumerate(['fetch_ledger', 'notify_owner'])]
    evidence = {'task_id': 'calls', 'ts': _ts(11, 9), 'role': 'system', 'system_type': 'task_evidence', 'text': '',
                'is_progress': False, 'narration': False, 'task_attempt': 2, 'tool_calls': 2,
                'tool_evidence': {
                    'observations': observations,
                    'legacy': {'calls': 0, 'errors': 0, 'wait_ended': False, 'unknown': False},
                    'coverage': {'task_id': 'calls', 'source': 'logs/tools.jsonl', 'shown': 2, 'matched': 2,
                                 'quota_met': False, 'gaps': [], 'archives_bounded': False, 'archives': 0,
                                 'archives_available': 0, 'live_size': 2048, 'live_window': 2048}}}
    has_calls = arrival in ('state-first', 'history-first')
    count = transport.disconnect(hold_reconnect=True)
    wait_facts(page, 'main', lambda f: f['tone'] == 'offline', 'the dropped connection')
    transport.history[1] = [progress('calls', note, 11, ts=_ts(11, 1), narration=True)]
    if has_calls:
        transport.history[1].append(evidence)
    transport.set('calls', task_attempt=2)
    # The member projection reads its physical attempt from these raw facts. Its Standard badge also proves
    # the page applied A2; merely seeing the response in Playwright would not establish that order.
    transport.raw['calls'] = {'task_attempt': 2, 'standard_retry': True}

    def reconnect_history(request):
        url = urlparse(request.url)
        return url.path == '/api/chat/history' and parse_qs(url.query).get('reason') == ['reconnect']

    routes = []
    state_first = arrival != 'history-first'
    pattern = '**/api/chat/history*' if state_first else '**/api/state*'

    def hold(route):
        if not state_first or reconnect_history(route.request):
            routes.append(route)
        else:
            route.fallback()

    page.route(pattern, hold)
    held_request = reconnect_history if state_first else lambda r: urlparse(r.url).path == '/api/state'
    with page.expect_request(held_request) as requested:
        transport.await_reconnect(count, release_held=True)
    held = setup_browser.held_route(page, lambda: routes, requested.value, 'GET')

    new_state = page.locator('.chat-live-card[data-task-id="calls"][data-standard-retry="1"]')
    if state_first:
        new_state.wait_for(state='attached')
        settle_frames(page)
        pending = page.evaluate(_TOOLFOLD_NOTES, '')
        assert pending['toggles'] == 1 and pending['open'] and pending['focused'], pending
        assert '3 tool calls' not in pending['head'] and 'read_file' not in pending['body'], pending
        assert toggle.evaluate('node => node === window.__rwOpenCalls')
        if arrival == 'focus-moved':
            page.locator('#chat-input').focus()
        page.unroute(pattern, hold)
        transport._history(held)
    else:
        wait_toolfold_notes(page, '', lambda s: '2 tool calls' in s['head'], 'history painted before the census')
        assert new_state.count() == 0
        assert toggle.evaluate('node => node === window.__rwOpenCalls && document.activeElement === node')
        page.unroute(pattern, hold)
        for route in routes:
            transport._state(route)
        new_state.wait_for(state='attached')

    if not has_calls:
        after = wait_toolfold_notes(page, '', lambda s: s['toggles'] == 0, 'the empty calls row retired')
        assert after['rows'] == opened['rows'] - 1, after
        if arrival == 'focus-moved':
            assert page.locator('#chat-input').evaluate('node => node === document.activeElement')
        else:
            assert after['disclosureFocused'], after
        return

    wait_toolfold_notes(page, '', lambda s: '2 tool calls' in s['head'], 'the two calls in the row header')
    settle_frames(page)
    after = page.evaluate(_TOOLFOLD_NOTES, '')
    assert after['toggles'] == 1 and after['open'] and after['focused'], after
    assert toggle.evaluate('node => node === window.__rwOpenCalls')
    assert 'fetch_ledger' in after['body'] and 'notify_owner' in after['body'], after
