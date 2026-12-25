"""Reading continuity through quiz confirmation and Main-copy retirement.

The served SPA uses its Telegram Mini App shell (stub SDK), not a separate demo.
Touch events and per-frame scroll steps control the gesture; they do not emulate
Telegram's native inertia. Confirmation is a wire event; retirement uses real time.
"""
import json
import socket
from urllib.parse import urlsplit

import pytest

from tests.test_chat_history_paging_browser import _FRAMES, MAIN, _append, _evidence_dir, _open, _screenshot
from tests.test_design_system_gate_browser import TG_STUB
from tests.test_main_shared_state_browser import _REAL_SOCKET_DROP
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data
from tests.ui_chat_viewport_smoke import _OBSERVE_STATE_READS, _emit_ws_frame

pytestmark = [pytest.mark.ui_browser]

QUESTION = """**Which layout do we ship for the reading pane?**

The current pane keeps the header fixed and the list under it. Two variants were measured on a phone and on a
laptop: the first keeps the composer folded until the reader reaches the end, the second always shows it.

- Variant A keeps more of the conversation on screen.
- Variant B keeps the composer one tap closer.

Pick one, or answer in your own words."""
WINNER = 'Variant B'
COMMENT = 'Keep the keyboard close.'
LONG_COMMENT = '\n'.join(f'{n:02d}. Preserve a full sentence where the reader left it.' for n in range(1, 19))

# Shared by the existing quiz journeys: deliberately leave a settled copy on
# the other side of the reading area before expecting the SPA to retire it.
# The test must provide real transcript content to scroll through.
SCROLL_QUIZ_OUT_OF_VIEW = """card => {
    const feed = card.closest('#chat-messages');
    const bubble = card.closest('.chat-bubble') || card;
    const viewport = feed.getBoundingClientRect(), box = bubble.getBoundingClientRect();
    if (box.bottom <= viewport.top || box.top >= viewport.bottom) return true;
    const beyond = feed.scrollTop + box.bottom - viewport.top + 24;
    const before = feed.scrollTop + box.top - viewport.bottom - 24;
    const target = beyond <= feed.scrollHeight - feed.clientHeight ? beyond : before;
    feed.dispatchEvent(new WheelEvent('wheel', {deltaY: target - feed.scrollTop, bubbles: true}));
    feed.scrollTop = target;
    const moved = bubble.getBoundingClientRect();
    return moved.bottom <= viewport.top || moved.top >= viewport.bottom;
}"""


def seed_reading_above_quiz(root):
    from supervisor.message_bus import log_chat

    for index in range(24):
        log_chat('in', 1, 1, f'Earlier Main note {index}. ' + 'Context for the reading pane. ' * 5, drive_root=root)

# The measured laboratory's stepped touch, now keyed to an exact retained row.
# No timer interception, product helper call, or callback-source inspection.
BAND = """feed => {
    const box = feed.getBoundingClientRect();
    const room = feed.closest('#page-chat');
    const header = room.querySelector('.chat-page-header').getBoundingClientRect();
    const composer = room.querySelector('#chat-input-area').getBoundingClientRect();
    return {top: Math.max(box.top, header.bottom), bottom: Math.min(box.bottom, composer.top)};
}"""
# A settled card's held box in one frame, on the document's timeline (`clock`): its height and bottom margin, the run of
# the record it holds, measured from the record's own drawn parts (0 with none), and the height transition it runs, if
# one does (its eased progress, its time run, its timing and the heights it runs between), from the engine's animation.
SLOT_MOTION = """slot => {
    const run = slot && slot.getAnimations().find(a => a.transitionProperty === 'height' && a.playState === 'running');
    const keys = run && run.effect.getKeyframes(), timing = run && run.effect.getTiming();
    const parts = slot ? [...slot.children].filter(n => n.getClientRects().length) : [], last = parts[parts.length - 1];
    return {clock: document.timeline.currentTime, slot: slot ? slot.getBoundingClientRect().height : null,
        margin: slot ? parseFloat(getComputedStyle(slot).marginBottom) : null,
        record: !slot ? null : last ? last.getBoundingClientRect().bottom - slot.getBoundingClientRect().top + slot.scrollTop
            + parseFloat(getComputedStyle(last).marginBottom) : 0,
        curve: run ? {progress: run.effect.getComputedTiming().progress, elapsed: run.currentTime, duration: timing.duration,
            easing: timing.easing, from: parseFloat(keys[0].height), to: parseFloat(keys[keys.length - 1].height)} : null};
}"""
# The stylesheet's motion for a closing box, its time in milliseconds however the token spells it (`280ms`, `0.28s`).
CLOSE_MOTION = """() => {
    const root = getComputedStyle(document.documentElement), time = root.getPropertyValue('--motion-close').trim();
    return {duration: parseFloat(time) * (/ms$/.test(time) ? 1 : 1000), easing: root.getPropertyValue('--ease-sheet')};
}"""
# The close motion the design book publishes (docs/DESIGN.md "Motion": `--motion-close`, 280 ms going out).
CLOSE_MS = 280

GESTURE = """([id, quiz, delta, steps, frame, inertia = 0, observed = null]) => new Promise(done => {
    const feed = document.querySelector('#chat-messages');
    const row = feed.querySelector(`[data-client-message-id="${id}"]`);
    const card = () => feed.querySelector(`[data-quiz-id="${quiz}"]`);
    const composer = document.querySelector('#chat-input-area .chat-input-wrap');
    const band = () => (""" + BAND + """)(feed);
    let phase = 'held';
    const fire = (type, y) => {
        const event = new Event(type, {bubbles: true});
        const touch = {identifier: 1, target: row, clientX: 180, clientY: y};
        Object.defineProperty(event, 'touches', {value: type === 'touchend' ? [] : [touch]});
        Object.defineProperty(event, 'changedTouches', {value: [touch]});
        row.dispatchEvent(event);
    };
    const trace = [];
    const sample = () => {
        const view = band(), box = row.getBoundingClientRect();
        const mirror = card()?.closest('.chat-bubble')?.getBoundingClientRect();
        const passage = observed && feed.querySelector(observed)?.getBoundingClientRect();
        trace.push({at: performance.now(), phase, st: feed.scrollTop, top: box.top,
            height: feed.scrollHeight, end: feed.scrollHeight - feed.clientHeight - feed.scrollTop, band: view,
            folded: composer.hasAttribute('data-folded'),
            passage: passage?.top, passageVisible: !!passage && passage.bottom > view.top && passage.top < view.bottom,
            rowVisible: row.isConnected && box.bottom > view.top && box.top < view.bottom,
            mirror: !!mirror, mirrorTop: mirror?.top, mirrorHeight: mirror?.height,
            mirrorVisible: !!mirror && mirror.bottom > view.top && mirror.top < view.bottom,
            chosen: card()?.querySelector('.chat-quiz-option.chosen .chat-quiz-option-label')?.textContent.trim(),
            ...(""" + SLOT_MOTION + """)(card()?.querySelector('.chat-settle-slot'))});
    };
    let i = 0;
    sample();
    fire('touchstart', 400);
    const send = () => {
        const socket = [...window.__testSockets].reverse().find(s => s.readyState === WebSocket.OPEN);
        socket.dispatchEvent(new MessageEvent('message', {data: JSON.stringify(frame)}));
    };
    const step = () => {
        if (i === 2 && frame) {
            // A leg that records the answer only now (`__ouroRevealAnswer`, exposed by the test) sends its frame once
            // the host's reads tell it, as the host records an answer before it says so.
            if (window.__ouroRevealAnswer) { window.__ouroRevealAnswer().then(() => { send(); move(); }); return; }
            send();
        }
        move();
    };
    const move = () => {
        if (i < steps) {
            fire('touchmove', 400 - (i + 1) * delta);
            feed.scrollTop += delta;
        }
        requestAnimationFrame(() => {
            sample();
            ++i;
            if (i < steps + 8) { step(); return; }
            fire('touchend', 400);
            // Explicit scroll samples after release model the geometry of inertia,
            // not the velocity or event cadence of a native Telegram swipe.
            phase = 'after-release';
            let left = inertia;
            const glide = () => {
                if (!left--) {
                    if (!observed) { feed.dispatchEvent(new Event('scrollend')); done(trace); return; }
                    // No explicit scrollend, writes or test restore after the last input step.
                    let rest = 12;
                    const finish = () => {
                        sample();
                        if (--rest) requestAnimationFrame(finish);
                        else done(trace);
                    };
                    requestAnimationFrame(finish);
                    return;
                }
                feed.scrollTop += delta;
                requestAnimationFrame(() => { sample(); glide(); });
            };
            glide();
        });
    };
    requestAnimationFrame(step);
})"""


@pytest.fixture()
def quiz_lab(direct_server_with_data, browser_engine, request):
    from playwright.sync_api import sync_playwright

    root = direct_server_with_data['data_dir']
    rows = getattr(request, 'param', 38)  # indirect: 0 makes a genuinely short feed the reader cannot scroll
    if rows:
        _append(root, 'chat', [
            {'direction': 'in', 'chat_id': 1, 'ts': f'2026-09-01T11:{index + 1:02d}:00Z',
             'client_message_id': f'reading-{index}', 'text': f'Reading {index:02d}: ' + 'A line in the reading pane. ' * 5}
            for index in range(rows)])
    with sync_playwright() as playwright:
        browser = getattr(playwright, browser_engine).launch(headless=True)

        def open_quiz(quiz, ts, comment=COMMENT, question=QUESTION, assumption='', details=None):
            context = browser.new_context(viewport={'width': 390, 'height': 844}, device_scale_factor=3,
                                          is_mobile=True, has_touch=True)
            census = {'current_questions': [], 'current_questions_complete': True}
            context.add_init_script(TG_STUB)
            page = context.new_page()
            page.add_init_script(f'({_OBSERVE_STATE_READS})()')

            def read_state(route):
                response = route.fetch()
                route.fulfill(response=response, json={**response.json(), **census})

            page.route(lambda url: urlsplit(url).path == '/api/state', read_state)
            _open(page, direct_server_with_data['url'])
            assert page.evaluate("""() => {
                const {telegramFullscreen, layout} = document.documentElement.dataset;
                return telegramFullscreen === 'expanded' && layout === 'stack';
            }""")
            page.add_style_tag(content=f'{MAIN} {{ overflow-anchor: none !important; }}')

            source = {'task_id': f'reading-{quiz}', 'quiz_id': quiz, 'quiz_state': 'open',
                      'project_id': 'reading-room', 'project_name': 'Reading room', 'project_chat_id': 12,
                      'question': question, 'options': ['Variant A', WINNER, 'Neither yet'], 'ts': ts,
                      **({'assumption': assumption} if assumption else {}),
                      **({'option_details': details} if details else {})}
            census['current_questions'] = [source]
            frame = {'type': 'quiz_state', 'task_id': source['task_id'], 'quiz_id': quiz, 'state': 'answered',
                     'answered_index': 1, 'comment': comment}
            page.route(f'**/api/tasks/{source["task_id"]}*', lambda route: route.fulfill(json={
                'task_id': source['task_id'], 'project_id': 'reading-room',
                'question_rooms': {quiz: {'state': 'known', 'chat_id': 12, 'project_id': 'reading-room'}},
                'owner_quiz': {quiz: {**source, 'state': source['quiz_state'], 'asked_at': ts}}}))
            _emit_ws_frame(page, {**source, 'type': 'chat', 'chat_id': 1, 'role': 'system',
                                  'system_type': 'project_question_pointer'})
            card = page.locator(f'{MAIN} .project-question-card[data-quiz-id="{quiz}"]')
            card.wait_for(state='attached')
            return page, source, frame, card

        try:
            yield open_quiz
        finally:
            browser.close()


def _place(card, where):
    card.evaluate("""(card, where) => {
        const feed = card.closest('#chat-messages'), bubble = card.closest('.chat-bubble');
        feed.scrollTop = where === 'end' ? feed.scrollHeight : feed.scrollTop
            + bubble.getBoundingClientRect().bottom - feed.getBoundingClientRect().top - where;
        feed.dispatchEvent(new Event('scroll'));
    }""", where)
    card.page.evaluate(_FRAMES)
    card.page.evaluate(_FRAMES)


def _receipt(card, comment=COMMENT):
    from playwright.sync_api import expect

    expect(card.locator('.chat-quiz-status-text')).to_have_text('You answered')
    expect(card.locator('.chat-quiz-option.chosen')).to_contain_text(WINNER)
    expect(card.locator('.chat-quiz-answer')).to_have_text("Owner's answer: " + comment)
    assert card.locator('.chat-quiz-comment').count() == 0
    for option in card.locator('.chat-quiz-option').all():
        assert option.is_disabled()


def _settle_composer(page, *, folded):
    page.wait_for_function("""folded => {
        const wrap = document.querySelector('#chat-input-area .chat-input-wrap');
        if (wrap.hasAttribute('data-folded') !== folded) return false;
        return folded ? !wrap.getAnimations({subtree: true}).some(a =>
            a.playState === 'running' && Number.isFinite(a.effect.getTiming().iterations))
            : !wrap.hasAttribute('data-fold');
    }""", arg=folded)
    page.evaluate(_FRAMES)


def _start_confirmation_leg(page, card, delta):
    # A fresh page avoids treating a rewind of scrollTop after the preceding
    # leg as a new reading direction. Prime an upwards reader's toolbar from
    # a slightly later passage, then finish the approach in the same direction.
    if delta < 0:
        _place(card, 20)
        page.evaluate(GESTURE, ['reading-8', 'confirm', -20, 6, None])
    _settle_composer(page, folded=delta < 0)
    _place(card, 140)
    _settle_composer(page, folded=delta < 0)


@pytest.mark.parametrize('browser_engine,delta,comment', [
    pytest.param('webkit', 20, COMMENT, id='down-webkit'),
    pytest.param('chromium', 20, COMMENT, id='down-chromium'),
    pytest.param('webkit', -20, COMMENT, id='up-webkit'),
    pytest.param('chromium', -20, COMMENT, id='up-chromium'),
    pytest.param('webkit', 20, LONG_COMMENT, id='down-long-webkit'),
])
def test_confirming_a_quiz_keeps_the_same_visible_row_during_scroll(quiz_lab, browser_engine, delta, comment, tmp_path):
    args = ['reading-8', 'confirm', delta, 6]
    name = f'{browser_engine}-{delta}' + ('-long' if comment == LONG_COMMENT else '')
    traces = []
    for confirming in (False, False, True):
        page, source, frame, card = quiz_lab('confirm', '2026-09-01T11:08:30Z', comment)
        _start_confirmation_leg(page, card, delta)
        if confirming:
            _screenshot(page, tmp_path, f'quiz-before-{name}')
            # The host's reads (the census, the task) learn the answer only as its frame is sent mid-gesture: the room's
            # own state poll, landing earlier, would settle the card before the gesture (seen once on hosted WebKit).
            page.expose_function('__ouroRevealAnswer', lambda: source.update(
                quiz_state='answered', answered_index=1, comment=comment))
        traces.append(page.evaluate(GESTURE, [*args, frame if confirming else None]))
        if confirming:
            _screenshot(page, tmp_path, f'quiz-after-{name}')
        else:
            page.context.close()
    control, repeated, answered = traces
    (_evidence_dir(tmp_path) / f'quiz-trace-{name}.json').write_text(
        json.dumps({'control': control, 'repeated': repeated, 'answered': answered}, indent=1), encoding='utf-8')
    assert len(control) == len(repeated) == len(answered) == 15
    for leg in (repeated, answered):
        assert {k: leg[0][k] for k in ('st', 'height', 'band', 'folded')} == {
            k: control[0][k] for k in ('st', 'height', 'band', 'folded')}
    assert control[2]['mirrorVisible'] and answered[2]['mirrorVisible'], (control[2], answered[2])
    assert all(step['rowVisible'] for step in control), control
    # A touch step is an input, not a guarantee of exactly delta painted
    # pixels on either engine; prove a real move and use its measured control.
    travelled = control[0]['top'] - control[-1]['top']
    assert travelled * (1 if delta > 0 else -1) >= 40, control
    assert max(abs(b['top'] - a['top']) for a, b in zip(control, repeated)) <= 2, (control, repeated)
    difference = [round(b['top'] - a['top'], 2) for a, b in zip(control, answered)]
    assert max(map(abs, difference)) <= 2, ('same Reading 08 moved against the gesture control', difference)
    assert all(step['rowVisible'] for step in answered), answered
    # Don't hide a geometric failure behind an exact paint-frame assumption.
    assert not any(step.get('chosen') for step in control + repeated + answered[:3])
    assert any(step.get('chosen') == WINNER for step in answered[3:]), answered
    _receipt(card, comment)


# Moves the feed by a plain scroll (no gesture: a pill's landing does the same) so that the settled card's slot passes
# `edge` px beyond the read band ('above' or 'below'), then samples the row read every frame while the feed rests.
OPEN_SLOT = """([quiz, where, observed]) => new Promise(done => {
    const feed = document.querySelector('#chat-messages');
    const slot = feed.querySelector(`[data-quiz-id="${quiz}"] .chat-settle-slot`);
    const row = feed.querySelector(observed);
    const band = (""" + BAND + """)(feed), box = slot.getBoundingClientRect();
    feed.scrollTop += where === 'above' ? box.bottom - (band.top - 24) : box.top - (band.bottom + 24);
    const height = feed.scrollHeight, tops = [row.getBoundingClientRect().top];
    const sample = () => {
        tops.push(row.getBoundingClientRect().top);
        if (tops.length < 20) requestAnimationFrame(sample);
        else done({tops, held: slot.isConnected, height, opened: feed.scrollHeight});
    };
    requestAnimationFrame(sample);
})"""


@pytest.mark.parametrize('browser_engine,placement,selector,reading_copy', [
    pytest.param('webkit', 260, '[data-client-message-id="reading-8"]', False, id='following-message'),
    pytest.param('webkit', 470, '.project-question-card .chat-quiz-options', True, id='inside-question'),
])
def test_a_quiz_receipt_holds_the_field_box_while_shown_and_opens_unseen(
    quiz_lab, browser_engine, placement, selector, reading_copy, tmp_path,
):
    page, source, frame, card = quiz_lab('release', '2026-09-01T11:08:30Z', LONG_COMMENT)
    _start_confirmation_leg(page, card, 20)
    _place(card, placement)
    # Observe the actual same passage every frame from touchend on. No second scroll or synthetic restoration follows.
    page.evaluate("""selector => {
        const feed = document.querySelector('#chat-messages');
        const anchor = feed.querySelector(selector);
        const row = feed.querySelector('[data-client-message-id="reading-8"]');
        const box = node => {
            const {top, bottom} = node.getBoundingClientRect();
            return {top, bottom};
        };
        window.__quizReleaseFrames = new Promise(done => row.addEventListener('touchend', () => {
            const frames = [];
            const observe = () => {
                const band = (""" + BAND + """)(feed);
                const receipt = feed.querySelector('.project-question-card .chat-quiz-answer');
                frames.push({height: feed.scrollHeight, band, anchor: box(anchor), receipt: box(receipt)});
                if (frames.length < 12) requestAnimationFrame(observe);
                else done(frames);
            };
            observe();
        }, {capture: true, once: true}));
    }""", selector)
    source.update(quiz_state='answered', answered_index=1, comment=LONG_COMMENT)
    during = page.evaluate(GESTURE, ['reading-8', 'release', 20, 6, frame])
    released = page.evaluate('window.__quizReleaseFrames')
    name = f'quiz-release-{placement}'
    _screenshot(page, tmp_path, name)
    start = released[0]
    # Shown, the record keeps the field's box at rest too: nothing after it moves, and its long words fade at the edge.
    assert {step['height'] for step in during + released} == {start['height']}, (during, released)
    assert max(abs(step['anchor']['top'] - start['anchor']['top']) for step in released) <= 2, released
    assert start['anchor']['top'] < start['band']['bottom'], start
    if reading_copy:
        assert start['anchor']['top'] <= start['band']['top'] < start['anchor']['bottom'], start
    else:
        assert start['band']['top'] < start['anchor']['top'], start
    card.locator('.chat-settle-slot[data-scroll-below][role="region"]').wait_for()  # it scrolls, with the shared fade
    # Read on: once the field's box has passed above the read band, the record opens at the next rest, keeping the row
    # read where it is and the whole answer readable.
    opened = page.evaluate(OPEN_SLOT, ['release', 'above', '[data-client-message-id="reading-8"]'])
    (_evidence_dir(tmp_path) / f'{name}.json').write_text(
        json.dumps({'during': during, 'released': released, 'opened': opened}, indent=1), encoding='utf-8')
    assert not opened['held'] and opened['opened'] > opened['height'], opened
    assert max(abs(top - opened['tops'][0]) for top in opened['tops']) <= 2, opened
    assert card.locator('.chat-quiz-answer').evaluate('answer => answer.scrollHeight <= answer.clientHeight + 1')
    _receipt(card, LONG_COMMENT)


@pytest.mark.parametrize('browser_engine', ['webkit', 'chromium'])
def test_confirmation_keeps_the_signature_line_read_under_the_header(quiz_lab, browser_engine, tmp_path):
    page, source, frame, card = quiz_lab('signature', '2026-09-01T11:08:30Z', COMMENT,
                                         assumption='variant A ships, the composer folds as today')
    _settle_composer(page, folded=False)
    # The question, its options and its answer field have passed under the header: the line read is the card's own
    # `Continuing meanwhile`, just below the read band's top. A still finger is on the page as the answer lands.
    card.evaluate("""card => {
        const feed = card.closest('#chat-messages'), band = (""" + BAND + """)(feed);
        feed.scrollTop += card.querySelector('.chat-quiz-assumption').getBoundingClientRect().top - band.top - 6;
    }""")
    page.evaluate(_FRAMES)
    _screenshot(page, tmp_path, f'signature-before-{browser_engine}')
    source.update(quiz_state='answered', answered_index=1, comment=COMMENT)
    trace = page.evaluate(GESTURE, ['reading-8', 'signature', 0, 0, frame, 0,
                                   '[data-quiz-id="signature"] .chat-quiz-assumption'])
    (_evidence_dir(tmp_path) / f'signature-{browser_engine}.json').write_text(json.dumps(trace, indent=1), encoding='utf-8')
    _screenshot(page, tmp_path, f'signature-after-{browser_engine}')
    assert trace[-1].get('chosen') == WINNER and all(step['passageVisible'] for step in trace), trace
    assert max(abs(step['passage'] - trace[0]['passage']) for step in trace) <= 2, trace
    _receipt(card)


# What a settled card leaves between its last drawn part and its time line (the held box, when one still stands, is no
# part), beside what always lies there: the card's own bottom edge (padding, border, margin) and the time line's margin.
# No empty chin is a gap of those alone.
CHIN = """card => {
    const time = card.closest('.chat-bubble').querySelector('.msg-time'), edge = getComputedStyle(card);
    const parts = [...card.children].filter(n => n.getClientRects().length && !n.classList.contains('chat-settle-slot'));
    return {slot: !!card.querySelector('.chat-settle-slot'), margin: parseFloat(getComputedStyle(time).marginTop)
            + parseFloat(edge.paddingBottom) + parseFloat(edge.borderBottomWidth) + parseFloat(edge.marginBottom),
        gap: time.getBoundingClientRect().top - parts[parts.length - 1].getBoundingClientRect().bottom};
}"""
# Until the card's held box is gone, each frame: the top of `observed`, the box's height and its running transitions.
CLOSING = """([quiz, observed]) => new Promise(done => {
    const feed = document.querySelector('#chat-messages'), card = feed.querySelector(`[data-quiz-id="${quiz}"]`);
    const steps = [], node = feed.querySelector(observed);
    const look = () => {
        const slot = card.querySelector('.chat-settle-slot');
        steps.push({top: node.getBoundingClientRect().top, ...(""" + SLOT_MOTION + """)(slot),
            moving: slot ? slot.getAnimations().filter(a => a.playState === 'running').map(a => a.transitionProperty) : [],
            end: feed.scrollHeight - feed.clientHeight - feed.scrollTop});
        if ((slot || steps.length < 3) && steps.length < 240) requestAnimationFrame(look); else done(steps);
    };
    look();
})"""


def _closes_on_its_curve(steps, motion, above, rest):
    """The held box closes by one height transition from the box it held to the run of the record it holds (measured
    from the record, not the box's target), on the published close motion, and in every frame from the last one before
    it until the box is gone the box stands on that transition's curve and the observed `line` has moved by exactly what
    the box gave up: a line below the box rises into it; a line `above` it comes down as the feed's end comes down to
    meet the shorter card, once the end has taken up the distance the reader kept from it (`end` in the held frame). The
    box goes only once its own transition's time has run out (judged by that transition alone: another element's end
    proves nothing), and on the first frame without it the line stands at `rest`, the travel the test knows from the
    geometry before the close.
    The engine's own animation and clock say where the motion is, so this holds however few frames an engine draws,
    and a jump still fails: no transition, one that starts short of the held box, stops short of the record or runs
    another motion, a box off its curve or past its end, a box taken away before its motion ends, a line that moves by
    more or less than the box."""
    first = next((index for index, step in enumerate(steps) if step['curve']), None)
    assert first, ('the box closes by its height transition, after a frame that holds it', steps)
    held, curve = steps[first - 1], steps[first]['curve']
    assert held['slot'] is not None and abs(curve['from'] - held['slot']) <= 1, ('it starts at the held box', held, curve)
    assert abs(curve['to'] - held['record']) <= 1, ('it closes to the run of the record it holds', held, curve)
    assert curve['duration'] == motion['duration'] == CLOSE_MS and ''.join(curve['easing'].split()) == ''.join(motion['easing'].split()), \
        ('on the close motion, the published 280 ms', curve, motion)
    for index, step in enumerate(steps[first - 1:], start=first - 1):
        if step['slot'] is None:
            break
        if step['curve']:
            assert (step['curve']['from'], step['curve']['to']) == (curve['from'], curve['to']), ('one transition', step)
            on = curve['from'] + (curve['to'] - curve['from']) * step['curve']['progress']
            assert abs(step['slot'] - on) <= 1, ('the box stands on its curve', step)
        else:
            assert abs(step['slot'] - (curve['to'] if index >= first else held['slot'])) <= 1, ('nothing past the curve', step)
        given = (held['slot'] - step['slot']) + (held['margin'] - step['margin'])
        moved = step['line'] - held['line'] if above else held['line'] - step['line']
        assert abs(moved - (max(0.0, given - held['end']) if above else given)) <= 1, ('the line moves by what the box gives up', held, step)
    gone = next((index for index in range(first, len(steps)) if steps[index]['slot'] is None), None)
    assert gone is not None, ('the box is gone at rest', steps[-3:])
    # When the transition began on the timeline: once it runs, a frame's clock less its time run (the latest is exact).
    began = max(step['clock'] - step['curve']['elapsed'] for step in steps[first:gone] if step['curve'])
    away = steps[gone]
    assert away['clock'] - began >= curve['duration'] - 1, ('the box goes only once its transition has run to its end', began, away)
    moved = away['line'] - held['line'] if above else held['line'] - away['line']
    assert abs(moved - rest) <= 1, ('the first frame without the box shows the line at rest', held, away, rest)


@pytest.mark.parametrize('browser_engine', ['webkit', 'chromium'])
def test_a_short_answer_at_the_tail_closes_its_box_smoothly_after_release(quiz_lab, browser_engine, tmp_path):
    page, source, frame, card = quiz_lab('short-tail', '2026-09-01T12:30:00Z', '', 'Which layout ships?')
    # Keep the composer geometry constant across the confirmation. Headless
    # focus does not bring up a real keyboard; the pane keeps its actual field.
    page.locator('#chat-input').focus()
    _settle_composer(page, folded=False)
    _place(card, 'end')
    source.update(quiz_state='answered', answered_index=1, comment='')
    passage = '[data-client-message-id="reading-37"] .message'
    gap = card.evaluate('n => parseFloat(getComputedStyle(n).rowGap)')
    trace = page.evaluate(GESTURE, ['reading-37', 'short-tail', -8, 3, frame, 0, passage])
    closing = page.evaluate(CLOSING, ['short-tail', passage])
    rested = card.evaluate(CHIN)
    (_evidence_dir(tmp_path) / f'short-tail-{browser_engine}.json').write_text(
        json.dumps({'touch': trace, 'closing': closing, 'rested': rested}, indent=1), encoding='utf-8')
    last_held = [step for step in trace if step['phase'] == 'held'][-1]
    assert last_held['passageVisible'] and last_held.get('chosen') == WINNER, trace
    assert trace[0]['st'] - last_held['st'] >= 12, trace
    assert all(step['band'] == trace[0]['band'] for step in trace), trace
    # The release moves nothing at once: the first frame after it still shows the passage where the finger left it.
    assert abs(next(step for step in trace if step['phase'] == 'after-release')['passage'] - last_held['passage']) <= 2, trace
    # At rest the box closes on the sheet curve, frame by frame. The feed's end comes down to meet the shorter card, so
    # the passage above it only moves down, never back, by what the box gives up, and the card keeps no empty chin.
    tops = [step['passage'] for step in trace if step['phase'] == 'after-release'] + [step['top'] for step in closing]
    assert all(b >= a - 0.5 for a, b in zip(tops, tops[1:])), tops
    # With no comment the record draws nothing: the box closes to nothing and gives up the card's gap with it, and the
    # passage comes down by that, less the distance the reader kept from the feed's end.
    assert last_held['record'] == 0, last_held
    _closes_on_its_curve([{**step, 'line': step['passage']} for step in trace]
                         + [{**step, 'line': step['top']} for step in closing], page.evaluate(CLOSE_MOTION), above=True,
                         rest=max(0.0, last_held['slot'] + gap - last_held['end']))
    assert not rested['slot'] and abs(rested['gap'] - rested['margin']) <= 1 and closing[-1]['end'] <= 2, (rested, closing)
    _screenshot(page, tmp_path, f'short-tail-{browser_engine}')


@pytest.mark.parametrize('browser_engine', ['webkit'])
def test_dark_answer_keeps_the_next_option_where_it_was_during_the_touch(quiz_lab, browser_engine, tmp_path):
    page, source, frame, card = quiz_lab('dark-choice', '2026-09-01T11:08:30Z', '')
    page.evaluate("document.documentElement.dataset.theme = 'dark'")
    selector = '[data-quiz-id="dark-choice"] .chat-quiz-option:nth-child(3) .chat-quiz-option-label'
    _settle_composer(page, folded=False)
    _place(card, 560)
    source.update(quiz_state='answered', answered_index=1, comment='')
    trace = page.evaluate(GESTURE, ['reading-8', 'dark-choice', 5, 1, frame, 0, selector])
    held = [step for step in trace if step['phase'] == 'held'][1:]
    assert all(step['passageVisible'] and step['st'] == held[0]['st'] for step in held), held
    assert held[-1].get('chosen') == WINNER, held
    assert max(abs(step['passage'] - held[0]['passage']) for step in trace[1:]) <= 2, trace
    from playwright.sync_api import expect

    # The record names itself at once, `Your choice` drawn as the chosen card's tab, which moved nothing above.
    expect(card.locator('.chat-quiz-option.chosen')).to_have_accessible_name(f'{WINNER} Your choice')
    expect(card.locator('.chat-quiz-option-chosen-cue')).to_be_visible()
    # At rest the answer field's box, shown below the options, closes to the record: what follows the card rises into
    # it, the options read above it stay, and no empty chin is left.
    closing = page.evaluate(CLOSING, ['dark-choice', selector])
    rested = card.evaluate(CHIN)
    (_evidence_dir(tmp_path) / 'dark-choice.json').write_text(
        json.dumps({'touch': trace, 'closing': closing, 'rested': rested}, indent=1), encoding='utf-8')
    assert max(abs(step['top'] - held[0]['passage']) for step in closing) <= 2, closing
    assert not rested['slot'] and abs(rested['gap'] - rested['margin']) <= 1, rested
    card.evaluate("card => card.closest('.chat-bubble').scrollIntoView({block: 'center'})")
    expect(card.locator('.chat-quiz-option-chosen-cue')).to_be_visible()
    expect(card.locator('.chat-quiz-option.chosen')).to_have_accessible_name(f'{WINNER} Your choice')
    _screenshot(page, tmp_path, 'dark-choice-rested')


@pytest.mark.parametrize('browser_engine', ['webkit', 'chromium'])
def test_readable_quiz_copy_retires_only_after_the_reader_moves_away(quiz_lab, browser_engine, tmp_path):
    page, source, frame, card = quiz_lab('retire', '2026-09-01T12:30:00Z')
    feed = page.locator(MAIN)
    gap = 'n => n.scrollHeight - n.clientHeight - n.scrollTop'
    _place(card, 'end')
    source.update(quiz_state='answered', answered_index=1, comment=COMMENT)
    _emit_ws_frame(page, frame)
    _receipt(card)
    _place(card, 'end')
    assert feed.evaluate(gap) <= 2
    _screenshot(page, tmp_path, f'quiz-receipt-at-end-{browser_engine}')
    # A genuine visible receipt survives expiry even when it is the last row,
    # where removing it would clamp scrollTop and move everything above it.
    page.wait_for_timeout(5500)
    _screenshot(page, tmp_path, f'quiz-receipt-after-grace-{browser_engine}')
    assert card.count() == 1, 'expiry removed the newest copy while it was still on screen'
    _receipt(card)
    assert feed.evaluate(gap) <= 2

    # Scroll up while the copy is already eligible. The feed is below the
    # copy's old max but still moving as it first passes out of the viewport.
    card.evaluate("""card => {
        const feed = card.closest('#chat-messages'), bubble = card.closest('.chat-bubble');
        // Begin with ample overlap: let the toolbar fold before walking the
        // boundary, but don't allow the already eligible copy to vanish here.
        feed.scrollTop += bubble.getBoundingClientRect().top - feed.getBoundingClientRect().top - 280;
    }""")
    page.evaluate(_FRAMES)
    page.evaluate(GESTURE, ['reading-36', 'retire', -20, 6, None])
    _settle_composer(page, folded=True)
    card.evaluate("""card => {
        const feed = card.closest('#chat-messages'), bubble = card.closest('.chat-bubble');
        const band = (""" + BAND + """)(feed);
        feed.scrollTop += bubble.getBoundingClientRect().top - (band.bottom - 32);
    }""")
    page.evaluate(_FRAMES)
    moving = page.evaluate(GESTURE, ['reading-36', 'retire', -12, 4, None, 8])
    (_evidence_dir(tmp_path) / f'quiz-retirement-{browser_engine}.json').write_text(
        json.dumps(moving, indent=1), encoding='utf-8')
    held = [step for step in moving if step['phase'] == 'held']
    assert held[0]['mirrorVisible'] and not held[-1]['mirrorVisible'], moving
    assert all(step['mirror'] for step in moving), moving
    assert moving[-1]['top'] - held[-1]['top'] >= 64, moving
    assert moving[-1]['rowVisible'], moving[-1]
    card.wait_for(state='detached', timeout=10000)
    offset = page.locator(f'{MAIN} [data-client-message-id="reading-36"]').evaluate(
        'row => row.getBoundingClientRect().top')
    assert abs(offset - moving[-1]['top']) <= 2, ('retirement moved the same surviving row', offset, moving[-1])
    assert feed.evaluate(gap) > 20, 'retirement turned an away reader into an end follower'
    latest = page.locator('#chat-scroll-bottom')
    latest.click()
    page.wait_for_function("""() => {
        const feed = document.querySelector('#chat-messages');
        return feed.scrollHeight - feed.scrollTop - feed.clientHeight <= 2;
    }""")
    _emit_ws_frame(page, {'type': 'chat', 'role': 'user', 'chat_id': 1, 'content': 'A new note after the decision.',
                          'ts': '2026-09-01T12:31:00Z', 'client_message_id': 'reading-new',
                          'sender_session_id': 'other-tab'})
    page.get_by_text('A new note after the decision.', exact=True).wait_for()
    page.evaluate(_FRAMES)
    assert feed.evaluate(gap) <= 2, '↓ restored the end but did not keep following it'


# The newest question answered, a move toward older messages at once: page touch events with one scripted scroll write
# a frame (no native inertia; Playwright's WebKit, not iOS), the host's confirmation sent before step `confirm`
# (`revealedAt`: as the host's reads are told the answer). With `px`, the reading row wholly above the read band's top
# grows by px after step `grow` (a picture arriving there). Each frame, before its step, samples the question's first
# words (one Range, found again should the card draw them anew) and what the steps scrolled; after the lift, until 30
# frames move nothing.
ANSWER_THEN_MOVE = """([quiz, frame, delta, steps, grow, confirm, px]) => new Promise(done => {
    const feed = document.querySelector('#chat-messages'), band = () => (""" + BAND + """)(feed);
    const card = () => feed.querySelector(`[data-quiz-id="${quiz}"]`), bubble = card().closest('.chat-bubble');
    const words = window.__answerWords = document.createRange();
    const find = () => {
        const walk = document.createTreeWalker(card().querySelector('.chat-quiz-question'), NodeFilter.SHOW_TEXT);
        let text = walk.nextNode();
        while (text.data.trim().length < 12) text = walk.nextNode();
        const at = text.data.search(/\\S/);
        words.setStart(text, at); words.setEnd(text, at + 24);
        return words.toString();
    };
    const out = {words: find(), relocated: 0, grown: null, trace: []};
    const fire = (type, y) => {
        const event = new Event(type, {bubbles: true});
        const touch = {identifier: 1, target: bubble, clientX: 180, clientY: y};
        Object.defineProperty(event, 'touches', {value: type === 'touchend' ? [] : [touch]});
        Object.defineProperty(event, 'changedTouches', {value: [touch]});
        bubble.dispatchEvent(event);
    };
    let step = 0, written = 0, phase = 'held', still = 0;
    const sample = () => {
        if (words.toString() !== out.words && find() === out.words) out.relocated += 1;
        const last = out.trace[out.trace.length - 1], view = band(), box = card()?.closest('.chat-bubble');
        const seen = box?.getBoundingClientRect();
        const now = {step, phase, written, top: words.getBoundingClientRect().top, words: words.toString(),
            st: feed.scrollTop, height: feed.scrollHeight, owed: feed.style.getPropertyValue('--feed-owed'),
            seen: !!seen && seen.bottom > view.top && seen.top < view.bottom};
        still = last && ['top', 'st', 'height', 'owed'].every(k => last[k] === now[k]) ? still + 1 : 0;
        out.trace.push(now);
    };
    const growAbove = () => {
        const top = band().top, rows = [...feed.querySelectorAll('[data-client-message-id^="reading-"]')];
        const row = rows.reverse().find(r => r.getBoundingClientRect().bottom <= top);
        out.grown = {row: row.dataset.clientMessageId, bottom: row.getBoundingClientRect().bottom, bandTop: top};
        const block = document.createElement('div');
        block.style.height = `${px}px`;
        (row.querySelector('.chat-bubble') || row).appendChild(block);
    };
    const go = () => {
        fire('touchmove', 400 - (step + 1) * delta);
        const before = feed.scrollTop;
        feed.scrollTop += delta;
        written += feed.scrollTop - before;
        if (step === grow && px) growAbove();
        step += 1;
        requestAnimationFrame(tick);
    };
    const tick = () => {
        sample();
        if (phase === 'held' && step === steps) { fire('touchend', 400); phase = 'released'; }
        if (phase === 'held' && step === confirm) {
            // The host's reads learn the answer as its frame is sent (see test_confirming_a_quiz_keeps_...).
            out.revealedAt = performance.now();
            window.__ouroRevealAnswer().then(() => {
                const socket = [...window.__testSockets].reverse().find(s => s.readyState === WebSocket.OPEN);
                socket.dispatchEvent(new MessageEvent('message', {data: JSON.stringify(frame)}));
                go();
            });
        } else if (phase === 'held') go();
        else if (still < 30 && out.trace.length < 400) requestAnimationFrame(tick);
        else done(out);
    };
    fire('touchstart', 400);
    requestAnimationFrame(tick);
})"""
# From the answer on, every frame until the copy has gone and 3 frames more (at most 6000): whether it is attached and
# seen in the read band, whether a finger is down (the touches the page hears), and the first reading label in that band
# with where it stands; `answeredAt`: the first frame the copy shows the answer recorded (its `data-state`), no earlier
# than its grace began (chat_decision.js setCardState -> settleMirror). `window.__retiring.done` resolves to the frames.
WATCH_RETIRING = """quiz => {
    const feed = document.querySelector('#chat-messages'), band = () => (""" + BAND + """)(feed);
    const labels = [...feed.querySelectorAll('[data-client-message-id^="reading-"]')].map(row => {
        const walk = document.createTreeWalker(row, NodeFilter.SHOW_TEXT);
        for (let text = walk.nextNode(); text; text = walk.nextNode()) {
            const at = text.data.indexOf('Reading ');
            if (at < 0) continue;
            const range = document.createRange();
            range.setStart(text, at); range.setEnd(text, at + 11);
            return range;
        }
        return null;
    }).filter(Boolean);
    const watch = window.__retiring = {frames: [], finger: false, answeredAt: null};
    document.addEventListener('touchstart', () => { watch.finger = true; }, true);
    document.addEventListener('touchend', () => { watch.finger = false; }, true);
    let after = 0;
    watch.done = new Promise(done => {
        const tick = () => {
            const card = feed.querySelector(`[data-quiz-id="${quiz}"]`), view = band(), at = performance.now();
            const box = card?.closest('.chat-bubble')?.getBoundingClientRect();
            const label = labels.find(range => range.getBoundingClientRect().top >= view.top + 8);
            if (watch.answeredAt === null && card?.dataset.state === 'answered') watch.answeredAt = at;
            watch.frames.push({at, attached: !!card, finger: watch.finger, st: feed.scrollTop,
                seen: !!box && box.bottom > view.top && box.top < view.bottom,
                words: label?.toString() ?? null, top: label?.getBoundingClientRect().top ?? null});
            if ((!card && ++after > 3) || watch.frames.length >= 6000) done(watch.frames);
            else requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
    });
}"""
# A finger down on a reading row carries the feed toward older messages a step a frame until the copy lies 24 px below
# the read band and the feed, then stays still until the copy has shown its answer for 5.5 s (WATCH_RETIRING's
# `answeredAt`) and 40 frames more, and lifts: the copy's grace (chat_decision.js MIRROR_SETTLE_MS) has run out
# under it, whatever the run's speed (WATCH_RETIRING may sample a frame before or after this script in it). It lifts
# after 20 s in any case.
HOLD_AWAY = """([id, quiz, delta]) => new Promise(done => {
    const feed = document.querySelector('#chat-messages'), band = () => (""" + BAND + """)(feed);
    const row = feed.querySelector(`[data-client-message-id="${id}"]`), watch = window.__retiring;
    const fire = (type, y) => {
        const event = new Event(type, {bubbles: true});
        const touch = {identifier: 1, target: row, clientX: 180, clientY: y};
        Object.defineProperty(event, 'touches', {value: type === 'touchend' ? [] : [touch]});
        Object.defineProperty(event, 'changedTouches', {value: [touch]});
        row.dispatchEvent(event);
    };
    const from = performance.now();
    let y = 400, steps = 0, past = 0;
    fire('touchstart', y);
    const tick = () => {
        const bubble = feed.querySelector(`[data-quiz-id="${quiz}"]`)?.closest('.chat-bubble');
        const below = Math.max(band().bottom, feed.getBoundingClientRect().bottom) + 24;
        if (bubble && bubble.getBoundingClientRect().top < below && steps < 200) {
            y -= delta; fire('touchmove', y); feed.scrollTop += delta; steps += 1;
        } else if ((watch.answeredAt !== null && performance.now() >= watch.answeredAt + 5500 && ++past >= 40)
            || performance.now() - from > 20000) {
            fire('touchend', y);
            done({steps, liftedAt: performance.now(), answeredAt: watch.answeredAt});
            return;
        }
        requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
})"""


@pytest.mark.parametrize('browser_engine', ['webkit', 'chromium'])
def test_answering_then_moving_at_once_keeps_the_words_read_while_a_row_above_grows(quiz_lab, browser_engine, tmp_path):
    from playwright.sync_api import expect

    legs, steps, grow = {}, 18, 5
    for px in (0, 160):  # the same answer and motion, without and with the growth above
        quiz = f'answer-move-{px}'
        page, source, frame, card = quiz_lab(quiz, '2026-09-01T12:30:00Z', '')
        pending = []
        page.route('**/api/decisions', lambda route: pending.append(route))
        page.expose_function('__ouroRevealAnswer', lambda: source.update(
            quiz_state='answered', answered_index=1, comment=''))
        _settle_composer(page, folded=False)
        _place(card, 'end')
        box = card.get_by_role('button', name=WINNER, exact=True).bounding_box()
        point = (box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
        page.touchscreen.tap(*point)
        expect(card.locator('.chat-quiz-status-text')).to_have_text('Sending…')
        page.touchscreen.tap(*point)  # an impatient second tap while it is sent
        page.evaluate(WATCH_RETIRING, quiz)
        leg = legs[px] = page.evaluate(ANSWER_THEN_MOVE, [quiz, frame, -24, steps, grow, 9, px])
        expect(card.locator('.chat-quiz-option.chosen')).to_contain_text(WINNER)
        pending[0].fulfill(json={**frame, 'ok': True})
        page.evaluate(_FRAMES)
        leg['answered'] = page.evaluate('() => window.__answerWords.getBoundingClientRect().top')
        leg['browser'] = page.context.browser.version
        _screenshot(page, tmp_path, f'quiz-answer-then-move-{browser_engine}-{px}')
        if px:  # read on under a finger past the copy's grace, the copy below the feed; once it lifts the copy goes
            leg['hold'] = page.evaluate(HOLD_AWAY, ['reading-36', quiz, -24])
            leg['retired'] = page.evaluate('() => window.__retiring.done')
            _screenshot(page, tmp_path, f'quiz-answer-then-move-{browser_engine}-retired')
        leg['posts'] = [(route.request.method, route.request.post_data_json) for route in pending]
        page.unroute_all(behavior='ignoreErrors')
        page.context.close()
    (_evidence_dir(tmp_path) / f'quiz-answer-then-move-{browser_engine}.json').write_text(
        json.dumps(legs, indent=1), encoding='utf-8')
    control, grown = legs[0], legs[160]
    assert grown['grown']['bottom'] <= grown['grown']['bandTop'], grown['grown']  # wholly above the band as it grew
    last = [leg['trace'][-1] for leg in (control, grown)]
    assert last[1]['height'] - last[0]['height'] == 160, last  # and still grown at rest
    # The same words where the control without growth has them: as it grows, before the lift and at rest.
    moments = {'before': lambda t: t[0], 'growth': lambda t: next(s for s in t if s['step'] == grow + 1),
               'release': lambda t: [s for s in t if s['phase'] == 'held'][-1], 'rest': lambda t: t[-1]}
    for moment, at in moments.items():
        a, b = at(control['trace']), at(grown['trace'])
        moved = [s['top'] - leg['trace'][0]['top'] for s, leg in ((a, control), (b, grown))]
        assert abs(moved[1] - moved[0]) <= 1, (moment, a, b)
    for leg in (control, grown):
        trace, top = leg['trace'], leg['trace'][0]['top']
        assert [post for post, _ in leg['posts']] == ['POST'] and leg['posts'][0][1]['option_index'] == 1, leg['posts']
        assert {s['words'] for s in trace} == {leg['words']} and trace[-1]['written'] == -24 * steps, trace
        # In every frame the words moved as the finger scrolled them, the confirmation landing meanwhile, and stay.
        assert max(abs(s['top'] - top + s['written']) for s in trace) <= 1, trace
        assert abs(leg['answered'] - trace[-1]['top']) <= 1, (leg['answered'], trace[-1])
    # The copy, watched every frame from the answer on, was there until it went for good (`gone`: its first frame away).
    frames, hold = grown['retired'], grown['hold']
    gone = next((i for i, f in enumerate(frames) if not f['attached']), None)
    assert gone and not any(f['attached'] for f in frames[gone:]), (hold, frames[-6:])
    # It stayed under the finger once its grace had run out, out of view: 30 frames and more.
    assert hold['answeredAt'] is not None, hold
    kept = [f for f in frames[:gone] if f['finger'] and not f['seen'] and f['at'] >= hold['answeredAt'] + 5500]
    assert len(kept) >= 30, (hold, frames[gone - 3:gone + 1])
    # It went at least 5 s after the answer was told, out of view, the finger lifted and the feed still, moving no word
    # read: the first reading label in the band the same, where it was, from its last frame to the watch's end.
    last, went = frames[gone - 1], frames[gone]
    assert went['at'] - grown['revealedAt'] >= 5000 and not last['seen'] and not went['finger'], (last, went)
    assert len({f['st'] for f in frames[gone - 3:]}) == 1, frames[gone - 3:]
    after = frames[gone - 1:]
    tops = [f['top'] for f in after]
    assert None not in tops and max(tops) - min(tops) <= 1 and len({f['words'] for f in after}) == 1, after


DETAIL = ('Keeps the composer one tap closer: the field stands under the last message, so a reply needs no scroll '
          'back to the end, at the price of a slightly shorter conversation above it.')
# Samples one node's top every frame while the socket delivers `frame` again (a repeated canonical delivery).
REDELIVER = """([frame, selector]) => new Promise(done => {
    const node = () => document.querySelector(selector), tops = [node().getBoundingClientRect().top];
    const socket = [...window.__testSockets].reverse().find(s => s.readyState === WebSocket.OPEN);
    socket.dispatchEvent(new MessageEvent('message', {data: JSON.stringify(frame)}));
    const sample = () => { tops.push(node().getBoundingClientRect().top); if (tops.length < 16) requestAnimationFrame(sample); else done(tops); };
    requestAnimationFrame(sample);
})"""


@pytest.mark.parametrize('browser_engine', ['webkit'])
def test_dark_choice_keeps_its_multiline_detail_still_from_confirmation_to_reveal(quiz_lab, browser_engine, tmp_path):
    page, source, frame, card = quiz_lab('dark-detail', '2026-09-01T11:08:30Z', '', details=['', DETAIL, ''])
    page.evaluate("document.documentElement.dataset.theme = 'dark'")
    _settle_composer(page, folded=False)
    detail = '[data-quiz-id="dark-detail"] .chat-quiz-option:nth-child(2) .chat-quiz-option-detail'
    # The chosen option's several detail lines are read; the answer field has just passed below the read band, so
    # its box opens at the first rest after the touch, with the chosen option still on screen.
    card.evaluate("""card => {
        const feed = card.closest('#chat-messages'), band = (""" + BAND + """)(feed);
        feed.scrollTop += card.querySelector('.chat-quiz-comment-box').getBoundingClientRect().top - band.bottom - 8;
    }""")
    page.evaluate(_FRAMES)
    assert page.locator(detail).evaluate('n => n.getBoundingClientRect().height / parseFloat(getComputedStyle(n).lineHeight)') >= 2.5, \
        'the detail takes several lines'
    _screenshot(page, tmp_path, 'dark-detail-before')
    source.update(quiz_state='answered', answered_index=1, comment='')
    trace = page.evaluate(GESTURE, ['reading-8', 'dark-detail', 0, 0, frame, 0, detail])
    opened = card.locator('.chat-settle-slot').count() == 0
    again = page.evaluate(REDELIVER, [frame, detail])
    (_evidence_dir(tmp_path) / 'dark-detail.json').write_text(
        json.dumps({'touch': trace, 'opened': opened, 'redelivered': again}, indent=1), encoding='utf-8')
    _screenshot(page, tmp_path, 'dark-detail-after')
    tops = [step['passage'] for step in trace] + again
    assert opened and all(step['passageVisible'] for step in trace), trace
    assert max(abs(top - tops[0]) for top in tops) <= 2, tops
    from playwright.sync_api import expect

    expect(card.locator('.chat-quiz-option.chosen')).to_have_accessible_name(f'{WINNER} Your choice {DETAIL}')
    expect(card.locator('.chat-quiz-option-chosen-cue')).to_be_visible()


# What of the recorded answer a reader actually sees: each line of it whose box lies inside the slot's and the read band.
SEEN = """card => {
    const feed = card.closest('#chat-messages'), band = (""" + BAND + """)(feed);
    const answer = card.querySelector('.chat-quiz-answer'), box = (card.querySelector('.chat-settle-slot') || answer).getBoundingClientRect();
    const range = document.createRange(); range.selectNodeContents(answer);
    const top = Math.max(box.top, band.top), bottom = Math.min(box.bottom, band.bottom);
    const lines = [...range.getClientRects()].filter(r => r.width > 1 && r.top >= top - 1 && r.bottom <= bottom + 1);
    const words = answer.textContent.split('\\n');
    return {seen: lines.length, last: lines.length ? Math.max(...lines.map(r => r.bottom)) : null,
        lastLine: words[words.length - 1], scroll: feed.scrollTop, scrolls: feed.scrollHeight > feed.clientHeight + 1,
        question: card.querySelector('.chat-quiz-question').getBoundingClientRect().top,
        slot: !!card.querySelector('.chat-settle-slot'), focused: document.activeElement?.className || ''};
}"""
# Whether the answer's last line lies inside the box that shows it, waiting out an animated scroll (60 frames at most).
LAST_LINE_SEEN = """card => new Promise(done => {
    let frames = 0;
    const look = () => {
        const answer = card.querySelector('.chat-quiz-answer'), slot = card.querySelector('.chat-settle-slot');
        const box = (slot || answer).getBoundingClientRect(), node = answer.lastChild;
        const range = document.createRange(); range.setStart(node, Math.max(0, node.length - 3)); range.setEnd(node, node.length);
        const r = range.getBoundingClientRect();
        if (r.height > 0 && r.top >= box.top - 1 && r.bottom <= box.bottom + 1) done(true);
        else if (++frames > 60) done(false); else requestAnimationFrame(look);
    };
    look();
})"""
LAST_LINE_NOW = LAST_LINE_SEEN.replace('++frames > 60', 'true')
# Long enough for the rest a gesture arms (two quiet frames) and a whole closing motion after it (--motion-close).
QUIET = """() => new Promise(done => {
    const close = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--motion-close')) || 280;
    const start = performance.now();
    let frames = 0;
    const tick = () => (++frames >= 12 && performance.now() - start >= 2 * close) ? done() : requestAnimationFrame(tick);
    requestAnimationFrame(tick);
})"""


@pytest.mark.parametrize('quiz_lab', [0], indirect=True)
@pytest.mark.parametrize('browser_engine', ['webkit', 'chromium'])
def test_a_long_receipt_on_a_feed_too_short_to_scroll_reads_to_its_end_by_keyboard_and_pointer(
    quiz_lab, browser_engine, tmp_path,
):
    page, source, frame, card = quiz_lab('short-receipt', '2026-09-01T12:30:00Z', LONG_COMMENT, 'Which layout ships?')
    feed = page.locator(MAIN)
    assert not feed.evaluate('f => f.scrollHeight > f.clientHeight + 1'), 'the feed is too short to scroll'
    source.update(quiz_state='answered', answered_index=1, comment=LONG_COMMENT)
    _emit_ws_frame(page, frame)
    _receipt(card, LONG_COMMENT)
    page.evaluate(_FRAMES)
    page.evaluate(_FRAMES)
    before = card.evaluate(SEEN)
    _screenshot(page, tmp_path, f'short-receipt-before-{browser_engine}')
    assert before['slot'] and not before['scrolls'] and not card.evaluate(LAST_LINE_NOW), before
    # The keyboard reaches the record from the Project reference before it, and reads it to its last line.
    page.locator(f'{MAIN} .project-question .chat-quiz-project').focus()
    page.keyboard.press('Tab')
    assert page.evaluate("document.activeElement?.classList.contains('chat-settle-slot')"), card.evaluate(SEEN)
    page.keyboard.press('End')
    reached = card.evaluate(LAST_LINE_SEEN)
    keyed = card.evaluate(SEEN)
    _screenshot(page, tmp_path, f'short-receipt-keyboard-{browser_engine}')
    assert reached, keyed
    page.keyboard.press('Home')
    card.locator('.chat-settle-slot').evaluate('s => new Promise(done => { const t = () => s.scrollTop ? requestAnimationFrame(t) : done(); t(); })')
    assert not card.evaluate(LAST_LINE_NOW)
    # A pointer's own scroll over the record reads it too. Playwright's mobile WebKit has no wheel and no native
    # touch scroll: there the record's own scroller is scrolled, which is what a finger on it moves.
    slot = card.locator('.chat-settle-slot')
    if browser_engine == 'webkit':
        assert slot.evaluate("s => getComputedStyle(s).overflowY === 'auto' && s.scrollHeight > s.clientHeight + 1")
        slot.evaluate('s => { s.scrollTop = s.scrollHeight; }')
    else:
        box = slot.bounding_box()
        page.mouse.move(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
        page.mouse.wheel(0, 2000)
    reached = card.evaluate(LAST_LINE_SEEN)
    wheeled = card.evaluate(SEEN)
    _screenshot(page, tmp_path, f'short-receipt-pointer-{browser_engine}')
    (_evidence_dir(tmp_path) / f'short-receipt-{browser_engine}.json').write_text(
        json.dumps({'before': before, 'keyboard': keyed, 'wheel': wheeled}, indent=1), encoding='utf-8')
    assert reached, wheeled
    # Read to its very end, the record is still longer than its box: a key pressed there (a rest follows it) and the
    # closing motion's length after that rest leave the box holding it, its last line in view.
    slot.evaluate('s => { s.scrollTop = s.scrollHeight; s.focus(); }')
    page.keyboard.press('ArrowDown')
    page.evaluate(QUIET)
    rested = card.evaluate(SEEN)
    (_evidence_dir(tmp_path) / f'short-receipt-{browser_engine}.json').write_text(
        json.dumps({'before': before, 'keyboard': keyed, 'wheel': wheeled, 'rested': rested}, indent=1), encoding='utf-8')
    assert rested['slot'] and card.evaluate(LAST_LINE_NOW), rested
    # Reading the record moves nothing around it: the question stands, the feed never scrolls.
    steps = (before, keyed, wheeled, rested)
    assert {round(step['question']) for step in steps} == {round(before['question'])}, steps
    assert {step['scroll'] for step in steps} == {before['scroll']}


# Sends `frame` on the page's socket and, from that same task on (the settlement's own write first), takes each frame's
# top of the card's time line, its held box and that box's running transitions, until four frames after the box is gone.
SETTLING = """([frame, quiz]) => new Promise(done => {
    const card = document.querySelector(`#chat-messages [data-quiz-id="${quiz}"]`);
    const time = card.closest('.chat-bubble').querySelector('.msg-time'), steps = [];
    const look = () => {
        const slot = card.querySelector('.chat-settle-slot');
        steps.push({state: card.dataset.state, time: time.getBoundingClientRect().top, ...(""" + SLOT_MOTION + """)(slot),
            moving: slot ? slot.getAnimations().filter(a => a.playState === 'running').map(a => a.transitionProperty) : []});
    };
    const socket = [...window.__testSockets].reverse().find(s => s.readyState === WebSocket.OPEN);
    socket.dispatchEvent(new MessageEvent('message', {data: JSON.stringify(frame)}));
    look();
    let gone = 0;
    const next = () => { look(); gone += steps.at(-1).slot === null ? 1 : 0; if (gone < 4 && steps.length < 240) requestAnimationFrame(next); else done(steps); };
    requestAnimationFrame(next);
})"""


@pytest.mark.parametrize('quiz_lab', [0], indirect=True)
@pytest.mark.parametrize('browser_engine,motion', [('webkit', 'smooth'), ('chromium', 'smooth'), ('webkit', 'reduce')])
def test_a_no_comment_receipt_closes_the_field_box_at_rest_and_keeps_no_empty_chin(quiz_lab, browser_engine, motion, tmp_path):
    page, source, frame, card = quiz_lab('short-plain', '2026-09-01T12:30:00Z', '', 'Which layout ships?')
    if motion == 'reduce':
        page.emulate_media(reduced_motion='reduce')
    feed = page.locator(MAIN)
    assert not feed.evaluate('f => f.scrollHeight > f.clientHeight + 1'), 'the feed is too short to scroll'
    start = card.evaluate('n => n.closest(".chat-bubble").querySelector(".msg-time").getBoundingClientRect().top')
    field = card.locator('.chat-quiz-comment-box').evaluate('n => n.getBoundingClientRect().height')
    gap = card.evaluate('n => parseFloat(getComputedStyle(n).rowGap)')
    source.update(quiz_state='answered', answered_index=1, comment='')
    steps = page.evaluate(SETTLING, [frame, 'short-plain'])
    rested = card.evaluate(CHIN)
    (_evidence_dir(tmp_path) / f'short-plain-{browser_engine}-{motion}.json').write_text(
        json.dumps({'start': start, 'field': field, 'gap': gap, 'steps': steps, 'rested': rested}, indent=1),
        encoding='utf-8')
    _screenshot(page, tmp_path, f'short-plain-{browser_engine}-{motion}')
    # Confirmed, the record takes the field's box at once: the settlement moves nothing.
    confirmed = next(step for step in steps if step['state'] == 'answered')
    assert abs(confirmed['time'] - start) <= 1 and abs(confirmed['slot'] - field) <= 1, steps[:3]
    # At rest the box closes to the record (here none): what follows rises by the box and the gap it held, never back,
    # and no empty chin stays.
    times = [step['time'] for step in steps]
    assert all(b <= a + 0.5 for a, b in zip(times, times[1:])), times
    assert abs((start - times[-1]) - (field + gap)) <= 1 and not rested['slot'] and abs(rested['gap'] - rested['margin']) <= 1, \
        (start, field, gap, steps[-1], rested)
    if motion == 'smooth':  # on the sheet curve, frame by frame, to the record's own run (none here)
        assert confirmed['record'] == 0, confirmed
        _closes_on_its_curve([{**step, 'line': step['time']} for step in steps], page.evaluate(CLOSE_MOTION), above=False,
                             rest=field + gap)
    else:  # reduced motion: at once, with no transition
        between = {round(top) for top in times if times[-1] + 1 < top < start - 1}
        assert not between and not any(step['moving'] for step in steps), steps


# One short, newest question: keep its own line in view from the trusted tap onwards.
TAIL_SAMPLE = """card => {
    const feed = card.closest('#chat-messages'), band = (""" + BAND + """)(feed);
    const line = card.querySelector('.chat-quiz-question p') || card.querySelector('.chat-quiz-question');
    const {top, bottom} = line.getBoundingClientRect();
    const slot = card.querySelector('.chat-settle-slot'), box = slot?.getBoundingClientRect();
    const pick = card.querySelector('.chat-quiz-option.chosen')?.getBoundingClientRect();
    return {top, bottom, band, st: feed.scrollTop, height: feed.scrollHeight,
        gap: feed.scrollHeight - feed.clientHeight - feed.scrollTop,
        state: card.dataset.state, phase: card.dataset.submission,
        feedback: card.querySelector('.chat-quiz-feedback')?.getBoundingClientRect().height || 0,
        visible: top >= band.top && bottom <= band.bottom,
        chosenVisible: !!pick && pick.top >= band.top && pick.bottom <= band.bottom,
        slot: box && {top: box.top, bottom: box.bottom, height: box.height,
            gap: parseFloat(getComputedStyle(card).rowGap)},
        focus: document.activeElement?.className || ''};
}"""
# Arms one TAIL_SAMPLE taken when the card's state turns answered: in the settlement's own task, before any rest.
CONFIRMED_SAMPLE = """quiz => {
    const card = document.querySelector(`#chat-messages [data-quiz-id="${quiz}"]`);
    window.__quizConfirmed = new Promise(done => {
        const seen = new MutationObserver(() => {
            if (card.dataset.state !== 'answered') return;
            seen.disconnect();
            done((""" + TAIL_SAMPLE + """)(card));
        });
        seen.observe(card, {attributes: true, attributeFilter: ['data-state']});
    });
}"""


@pytest.mark.parametrize('browser_engine', ['webkit', 'chromium'])
def test_tapping_the_latest_quiz_preserves_the_reading_line_through_confirmation(quiz_lab, browser_engine, tmp_path):
    from playwright.sync_api import expect

    page, source, frame, card = quiz_lab('tap-tail', '2026-09-01T12:30:00Z', '', 'Which layout ships?')
    pending = []
    page.route('**/api/decisions', lambda route: pending.append(route))
    _settle_composer(page, folded=False)
    _place(card, 'end')  # starting position only; no test restore after the tap
    name = f'quiz-tap-tail-{browser_engine}'
    evidence = {'browserVersion': page.context.browser.version, 'before': card.evaluate(TAIL_SAMPLE)}
    _screenshot(page, tmp_path, f'{name}-before')
    option = card.get_by_role('button', name=WINNER, exact=True)
    box = option.bounding_box()
    band = evidence['before']['band']
    assert band['top'] <= box['y'] and box['y'] + box['height'] <= band['bottom'], box
    # Tap a visible point directly: locator.tap's scroll-into-view must not move the experiment.
    page.touchscreen.tap(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
    expect(card.locator('.chat-quiz-status-text')).to_have_text('Sending…')
    expect(card.get_by_role('status').filter(has_text='Waiting for confirmation.')).to_have_text(
        'Your choice is being sent. Waiting for confirmation.')
    expect(card.locator('.chat-quiz-feedback')).to_be_hidden()
    page.evaluate(_FRAMES)
    evidence['waiting'] = card.evaluate(TAIL_SAMPLE)
    _screenshot(page, tmp_path, f'{name}-waiting')
    output = _evidence_dir(tmp_path) / f'{name}.json'

    def save():
        output.write_text(json.dumps(evidence, indent=1), encoding='utf-8')

    save()
    assert len(pending) == 1 and pending[0].request.method == 'POST'
    assert pending[0].request.post_data_json['option_index'] == 1
    args = ['reading-37', 'tap-tail']
    line = '[data-quiz-id="tap-tail"] .chat-quiz-question'
    evidence['awayMotion'] = page.evaluate(GESTURE, [*args, -24, 4, None, 0, line])
    evidence['awayWhileWaiting'] = card.evaluate(TAIL_SAMPLE)
    save()
    assert evidence['awayWhileWaiting']['gap'] > 20, evidence
    evidence['returnMotion'] = page.evaluate(GESTURE, [*args, 24, 10, None, 0, line])
    page.evaluate(_FRAMES)
    evidence['beforeConfirmation'] = card.evaluate(TAIL_SAMPLE)
    save()
    assert evidence['beforeConfirmation']['gap'] <= 2 and evidence['beforeConfirmation']['phase'] == 'sending', evidence
    source.update(quiz_state='answered', answered_index=1, comment='')
    page.evaluate(CONFIRMED_SAMPLE, 'tap-tail')  # the settlement's own write, sampled as it lands (before any rest)
    pending[0].fulfill(json={**frame, 'ok': True})
    expect(card.locator('.chat-quiz-option.chosen')).to_contain_text(WINNER)
    evidence['confirmed'] = page.evaluate('window.__quizConfirmed')
    evidence['closing'] = page.evaluate(CLOSING, ['tap-tail', line])
    evidence['rested'] = card.evaluate(TAIL_SAMPLE)
    evidence['restedChin'] = card.evaluate(CHIN)
    _screenshot(page, tmp_path, f'{name}-rested')
    save()

    # Close the real socket, require a subsequent OPEN and fresh successful history read in this same tab.
    reads = page.evaluate('() => window.__historyReads.length')
    sockets = page.evaluate('() => window.__testSockets.length')
    page.evaluate('() => window.__testSockets.at(-1).close()')
    page.wait_for_function("""([reads, sockets]) => window.__testSockets.length > sockets
        && window.__testSockets.at(-1)?.readyState === WebSocket.OPEN
        && window.__historyReads.slice(reads).some(r => !r.cursor && r.done && r.status === 200)""", arg=[reads, sockets])
    evidence['reconnected'] = card.evaluate(TAIL_SAMPLE)
    _screenshot(page, tmp_path, f'{name}-reconnected')
    save()
    expect(card.locator('.chat-quiz-option.chosen')).to_have_accessible_name(f'{WINNER} Your choice')

    # Exercise the real control while the copy is still shown. An arrival must follow only after the return.
    page.evaluate(GESTURE, [*args, -24, 3, None, 0, line])
    latest = page.locator('#chat-scroll-bottom')
    expect(latest).to_be_visible()
    latest.tap()
    page.wait_for_function("""() => {
        const f = document.querySelector('#chat-messages');
        return f.scrollHeight - f.clientHeight - f.scrollTop <= 2;
    }""")
    evidence['latest'] = card.evaluate(TAIL_SAMPLE)
    _emit_ws_frame(page, {'type': 'chat', 'role': 'user', 'chat_id': 1, 'content': 'A new note after reconnect.',
                          'ts': '2026-09-01T12:31:00Z', 'client_message_id': 'tap-tail-new',
                          'sender_session_id': 'other-tab'})
    page.get_by_text('A new note after reconnect.', exact=True).wait_for()
    page.evaluate(_FRAMES)
    evidence['arrival'] = card.evaluate(TAIL_SAMPLE)
    save()
    assert evidence['arrival']['gap'] <= 2 and len(pending) == 1
    for step in ('waiting', 'beforeConfirmation', 'confirmed'):
        got = evidence[step]
        assert got['visible'] and abs(got['top'] - evidence['before']['top']) <= 2, (step, got, evidence['before'])
    # At rest the answer field's box closes. The newest message keeps the feed's end, so the card's head comes down by
    # the box and the gap it held, frame by frame and never back; no empty chin stays, and a reconnect moves nothing.
    confirmed, rested, chin = evidence['confirmed'], evidence['rested'], evidence['restedChin']
    tops = [step['top'] for step in evidence['closing']]
    assert all(b >= a - 0.5 for a, b in zip(tops, tops[1:])), tops
    closed = confirmed['slot']['height'] + confirmed['slot']['gap']
    assert rested.get('slot') is None and rested['gap'] <= 2 and abs(rested['top'] - evidence['before']['top'] - closed) <= 2, \
        (confirmed, rested)
    assert not chin['slot'] and abs(chin['gap'] - chin['margin']) <= 1, chin
    assert rested['visible'] and abs(evidence['reconnected']['top'] - rested['top']) <= 2, (rested, evidence['reconnected'])
    assert evidence['reconnected']['chosenVisible']


_OFFLINE_SAMPLE = """card => {
    const feed = card.closest('#chat-messages'), band = (""" + BAND + """)(feed);
    const assumption = card.querySelector('.chat-quiz-assumption');
    const rect = assumption.getBoundingClientRect();
    const prompt = card.querySelector('.chat-quiz-question p') || card.querySelector('.chat-quiz-question');
    const answer = card.querySelector('.chat-quiz-answer');
    const answerRect = answer?.getBoundingClientRect(), slot = answer?.closest('.chat-settle-slot')?.getBoundingClientRect();
    return {band, assumption: rect.top, assumptionBottom: rect.bottom, words: assumption.textContent,
        prompt: prompt.getBoundingClientRect().top, promptBottom: prompt.getBoundingClientRect().bottom,
        answer: answer?.textContent,
        answerSeen: !!answerRect && Math.max(band.top, slot?.top ?? -Infinity, answerRect.top)
            < Math.min(band.bottom, slot?.bottom ?? Infinity, answerRect.bottom),
        gap: feed.scrollHeight - feed.clientHeight - feed.scrollTop, scroll: feed.scrollTop,
        height: feed.scrollHeight, state: card.dataset.state};
}"""


@pytest.mark.parametrize('browser_engine', ['webkit', 'chromium'])
@pytest.mark.parametrize('winner', ['open', 'answered', 'unseen'])
def test_first_full_mirror_read_during_socket_break_keeps_its_reading_place(
    direct_server_with_data, browser_engine, winner, tmp_path,
):
    from playwright.sync_api import expect, sync_playwright

    data = direct_server_with_data
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        refused = f'ws://127.0.0.1:{probe.getsockname()[1]}/ws'
    _append(data['data_dir'], 'chat', [
        {'direction': 'in', 'chat_id': 1, 'ts': f'2026-09-01T10:{i // 60:02d}:{i % 60:02d}Z',
         'text': f'Main context {i}', 'client_message_id': f'offline-context-{i}'}
        for i in range(180)
    ])
    question = dict(role='system', system_type='project_question_pointer', chat_id=1,
                    task_id='offline-task', quiz_id='offline-quiz', quiz_state='open', project_id='reading-room',
                    project_chat_id=12, project_name='Reading room', question='Which layout ships?',
                    options=['Variant A', WINNER], assumption='Keep the original for now.',
                    ts='2026-09-01T10:00:00.500Z' if winner == 'unseen' else '2026-09-01T12:00:00Z')
    answer = {'type': 'quiz_state', 'task_id': 'offline-task', 'quiz_id': 'offline-quiz',
              'state': 'answered', 'answered_index': 1, 'comment': COMMENT}
    truth = {'state': 'open'}
    offline_reads, detail_reads, posts, held = [], [], [], []
    serve_pointer = False
    measure = {}

    def history(route):
        response = route.fetch()
        body = response.json()
        if serve_pointer and response.ok and 'cursor=' in urlsplit(route.request.url).query:
            body['messages'].append(question)
            offline_reads.append(route.request.url)
        route.fulfill(response=response, json=body)

    def release_details(route):
        detail_reads.append(truth['state'])
        route.fulfill(json={'task_id': 'offline-task', 'project_id': 'reading-room',
                            'question_rooms': {'offline-quiz': {'state': 'known', 'chat_id': 12, 'project_id': 'reading-room'}},
                            'owner_quiz': {'offline-quiz': {**question, **truth, 'asked_at': question['ts']}}})

    def submit(route):
        posts.append(route.request.post_data_json)
        truth.update(state='answered', answered_index=1, comment=COMMENT)
        route.fulfill(json={**answer, 'ok': True})

    name = f'offline-first-{browser_engine}-{winner}'
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch()
        try:
            page = browser.new_page(viewport={'width': 390, 'height': 844}, device_scale_factor=3,
                                    is_mobile=True, has_touch=True)
            page.add_init_script(TG_STUB)
            page.add_init_script(f'({_REAL_SOCKET_DROP})({json.dumps(refused)})')
            page.route(lambda url: urlsplit(url).path == '/api/chat/history', history)
            page.route('**/api/tasks/offline-task*', lambda route: held.append(route) if winner == 'unseen' else release_details(route))
            page.route('**/api/decisions', submit)
            _open(page, data['url'])
            assert page.locator('html').get_attribute('data-telegram-fullscreen') == 'expanded'
            page.add_style_tag(content=f'{MAIN} {{ overflow-anchor: none !important; }}')
            card = page.locator(f'{MAIN} [data-quiz-id="offline-quiz"]')
            assert not card.count()
            sha = page.request.get(data['url'] + '/api/state').json().get('sha')
            if sha:
                page.wait_for_function('sha => window.__ouroWs?._lastSha === sha', arg=sha)
            page.evaluate('window.__refuseSockets = true; window.__ouroWs.ws.close()')
            page.wait_for_function('() => window.__socketRefusals > 0 && !window.__ouroWs.isConnected()')
            serve_pointer = True
            older = page.locator(f'{MAIN} .chat-load-older button')
            older.click()
            expect(card).to_have_attribute('data-state', 'unknown')
            serve_pointer = False
            assert offline_reads and not detail_reads
            assert not page.evaluate('window.__ouroWs.isConnected()')
            for button in card.get_by_role('button').all():
                assert button.is_disabled(), button.inner_text()
                button.dispatch_event('click')  # even synthetic activation must not dispatch an answer
            assert not posts

            page.locator('#chat-input').focus()
            _settle_composer(page, folded=False)
            _place(card, 'end')
            if winner == 'unseen':
                truth.update(state='answered', answered_index=1, comment=COMMENT)
                page.evaluate('window.__refuseSockets = false')
                for _ in range(80):
                    if held:
                        break
                    page.wait_for_timeout(100)
                assert len(held) == 1
                # Start a real feed displacement toward newer rows, then hold that input while the detail arrives.
                # Only this setup writes scrollTop; the observed transition runs by itself.
                feed = page.locator(MAIN)
                anchor = page.locator('[data-client-message-id="offline-context-177"]')
                feed.evaluate("""feed => {
                    const row = feed.querySelector('[data-client-message-id="offline-context-177"]');
                    feed.scrollTop -= 130;
                    feed.dispatchEvent(new Event('scroll'));
                    window.__endQuizTouch = () => row.dispatchEvent(new Event('touchend', {bubbles: true}));
                    const touch = {identifier: 1, target: row, clientX: 180, clientY: 360};
                    for (const [type, y] of [['touchstart', 400], ['touchmove', 360]]) {
                        const event = new Event(type, {bubbles: true});
                        Object.defineProperty(event, 'touches', {value: [{...touch, clientY: y}]});
                        row.dispatchEvent(event);
                    }
                    feed.scrollTop += 20;
                }""")
                page.evaluate(_FRAMES)
                assert card.evaluate('n => n.getBoundingClientRect().bottom < 56')
                measure['before'] = anchor.evaluate('n => n.getBoundingClientRect().top')
                _screenshot(page, tmp_path, f'{name}-before')
                with page.expect_response(lambda response: '/api/tasks/offline-task' in response.url) as read:
                    release_details(held.pop())
                read.value.finished()
                page.evaluate(_FRAMES)
                measure['held'] = anchor.evaluate('n => n.getBoundingClientRect().top')
                measure['heldCopy'] = card.count()
                _screenshot(page, tmp_path, f'{name}-held')
                page.evaluate('window.__endQuizTouch()')
                expect(card).to_have_count(0)
                page.evaluate(_FRAMES)
                measure['rested'] = anchor.evaluate('n => n.getBoundingClientRect().top')
                assert not posts and measure['heldCopy'] == 1, measure
                assert measure['before'] <= 700, measure
                assert all(abs(measure[key] - measure['before']) <= 2 for key in ('held', 'rested')), measure
                return
            measure['before'] = card.evaluate(_OFFLINE_SAMPLE)
            _screenshot(page, tmp_path, f'{name}-before')
            if winner == 'answered':
                truth.update(state='answered', answered_index=1, comment=COMMENT)
            page.evaluate('window.__refuseSockets = false')
            expect(card).to_have_attribute('data-state', winner, timeout=20_000)
            assert detail_reads and detail_reads[-1] == winner, detail_reads
            page.evaluate(_FRAMES)
            measure['confirmed'] = card.evaluate(_OFFLINE_SAMPLE)
            _screenshot(page, tmp_path, f'{name}-confirmed')
            if winner == 'answered':
                _receipt(card)
                assert measure['confirmed']['answerSeen'], measure
                page.wait_for_timeout(5350)
                expect(card).to_have_count(1)
                measure['afterTimer'] = card.evaluate(_OFFLINE_SAMPLE)
                assert not posts
            else:
                expect(card.locator('.chat-quiz-comment')).to_be_enabled()
                card.locator('.chat-quiz-comment').fill(COMMENT)
                card.get_by_role('button', name=WINNER, exact=True).click()
                _receipt(card)
                assert len(posts) == 1 and posts[0]['comment'] == COMMENT
        finally:
            (_evidence_dir(tmp_path) / f'{name}.json').write_text(
                json.dumps({**measure, 'offlineReads': offline_reads, 'detailReads': detail_reads, 'posts': posts}, indent=2))
            browser.close()
    before = measure['before']
    assert before['band']['top'] <= before['assumption'] and before['assumptionBottom'] <= before['band']['bottom'], before
    for phase in ('confirmed', 'afterTimer'):
        if phase in measure:
            after = measure[phase]
            assert after['words'] == before['words'] and abs(after['assumption'] - before['assumption']) <= 2, measure


_ROUTING_SAMPLE = """row => {
    const feed = row.closest('#chat-messages'), band = (""" + BAND + """)(feed);
    const time = row.querySelector('.msg-time'), line = row.querySelector('.message');
    const style = getComputedStyle(time), tr = time.getBoundingClientRect(), lr = line.getBoundingClientRect();
    return {band, time: tr.top, timeBottom: tr.bottom, margin: style.marginTop, lineHeight: style.lineHeight,
        line: lr.top, lineBottom: lr.bottom, words: line.textContent,
        slot: !!row.querySelector('.chat-settle-slot'), scroll: feed.scrollTop,
        receipt: row.querySelector('.msg-routing-annotation')?.getBoundingClientRect().bottom ?? null};
}"""
# Sends `frame` on the page's socket and samples the row in the settlement's own task, as soon as a held box or the
# receipt stands in it (a receipt without a box samples `slot: false`), into `window.__routed` for a bounded wait.
_ROUTED = """([frame, id]) => {
    const row = document.querySelector(`[data-client-message-id="${id}"]`);
    window.__routed = null;
    const seen = new MutationObserver(() => {
        if (!row.querySelector('.chat-settle-slot, .msg-routing-annotation')) return;
        seen.disconnect();
        window.__routed = (""" + _ROUTING_SAMPLE + """)(row);
    });
    seen.observe(row, {childList: true, subtree: true});
    const socket = [...window.__testSockets].reverse().find(s => s.readyState === WebSocket.OPEN);
    socket.dispatchEvent(new MessageEvent('message', {data: JSON.stringify(frame)}));
}"""


@pytest.mark.parametrize('browser_engine', ['webkit', 'chromium'])
def test_routing_receipt_keeps_its_message_time_while_the_visible_picker_settles(quiz_lab, browser_engine, tmp_path):
    from playwright.sync_api import expect

    page, _, _, _ = quiz_lab('routing-lab', '2026-09-01T11:20:30Z', '')
    frame = {'type': 'message_annotation', 'annotation_type': 'routing_ack', 'chat_id': 1,
             'client_message_id': 'routing-time'}
    _emit_ws_frame(page, {'type': 'chat', 'role': 'user', 'chat_id': 1, 'ts': '2026-09-01T12:32:00Z',
                          'content': 'Keep this routed line visible.', 'client_message_id': 'routing-time',
                          'sender_session_id': 'other-tab'})
    _emit_ws_frame(page, {**frame, 'status': 'needs_manual_target', 'routing_token': 'test-token',
                          'options': [{'action': 'steer_task', 'task_id': 't1', 'title': 'Fix the pane'},
                                      {'action': 'new_task_in_project', 'project_id': 'reading-room',
                                       'project_name': 'Reading room'}]})
    row = page.locator('[data-client-message-id="routing-time"]')
    picker = row.locator('.chat-routing-card')
    picker.wait_for(state='visible')
    page.locator('#chat-input').focus()
    _settle_composer(page, folded=False)
    _place(picker, 'end')
    samples = {'before': row.evaluate(_ROUTING_SAMPLE)}
    _screenshot(page, tmp_path, f'routing-time-{browser_engine}-before')
    page.evaluate(_ROUTED, [{**frame, 'status': 'delivered', 'action': 'steer_task', 'target': 't1',
                             'target_label': 'Fix the pane'}, 'routing-time'])
    page.wait_for_function('() => window.__routed')
    samples['confirmed'] = page.evaluate('() => window.__routed')
    expect(row.locator('.msg-routing-annotation')).to_contain_text('Fix the pane')
    # At rest the picker's box closes to the receipt: the newest row keeps the feed's end and its time line, so its own
    # line comes down by the box's empty rest and no empty chin stays above the time.
    expect(row.locator('.chat-settle-slot')).to_have_count(0)
    page.evaluate(_FRAMES)
    samples['rested'] = row.evaluate(_ROUTING_SAMPLE)
    _screenshot(page, tmp_path, f'routing-time-{browser_engine}-rested')
    # Leave the whole receipt below the read band in one deliberate move: it stays open, as it is.
    assert row.evaluate(SCROLL_QUIZ_OUT_OF_VIEW)
    expect(row.locator('.chat-settle-slot')).to_have_count(0)
    samples['released'] = row.evaluate(_ROUTING_SAMPLE)
    expect(row.locator('.msg-routing-annotation')).to_contain_text('Fix the pane')
    (_evidence_dir(tmp_path) / f'routing-time-{browser_engine}.json').write_text(json.dumps(samples, indent=2))
    before, after, rested = samples['before'], samples['confirmed'], samples['rested']
    assert before['band']['top'] <= min(before['line'], before['time'])
    assert max(before['lineBottom'], before['timeBottom']) <= before['band']['bottom']
    assert after['slot'] and abs(after['time'] - before['time']) <= 2 and abs(after['line'] - before['line']) <= 2, samples
    assert not rested['slot'] and abs(rested['time'] - before['time']) <= 2 and rested['line'] > before['line'] + 8, samples
    assert abs(rested['time'] - rested['receipt'] - float(rested['margin'].removesuffix('px'))) <= 1, samples
    assert len({(step['margin'], step['lineHeight']) for step in samples.values()}) == 1, samples


LATE_ANSWER = '\n'.join(f'{n:02d}. A later line of the full answer, read after the choice.' for n in range(1, 41))
# Sends the settlement `frame` on the page's socket and answers, in the settlement's own task, the held box's block
# (null once the card shows answered with no box held), so the box's later closing is not mistaken for it.
SETTLE_HOLDING = """([frame, quiz]) => new Promise(done => {
    const card = document.querySelector(`#chat-messages [data-quiz-id="${quiz}"]`);
    const seen = new MutationObserver(() => {
        const slot = card.querySelector('.chat-settle-slot');
        if (!slot && card.dataset.state !== 'answered') return;
        seen.disconnect();
        done(slot ? slot.style.getPropertyValue('--settle-slot-block') : null);
    });
    seen.observe(card, {childList: true, subtree: true, attributes: true, attributeFilter: ['data-state']});
    const socket = [...window.__testSockets].reverse().find(s => s.readyState === WebSocket.OPEN);
    socket.dispatchEvent(new MessageEvent('message', {data: JSON.stringify(frame)}));
})"""
# In the first frame the card's held box is seen closing (a running height transition): with `by`, the reader scrolls
# on that far (a wheel), and the full answer `late` arrives on the page's socket. Answers the box's height then.
LATE_IN_CLOSE = """([quiz, late, by]) => new Promise(done => {
    const feed = document.querySelector('#chat-messages'), card = feed.querySelector(`[data-quiz-id="${quiz}"]`);
    let frames = 0;
    const look = () => {
        const slot = card.querySelector('.chat-settle-slot');
        if (slot?.getAnimations().some(a => a.transitionProperty === 'height' && a.playState === 'running')) {
            if (by) {
                feed.dispatchEvent(new WheelEvent('wheel', {deltaY: by, bubbles: true}));
                feed.scrollTop += by;
            }
            const socket = [...window.__testSockets].reverse().find(s => s.readyState === WebSocket.OPEN);
            socket.dispatchEvent(new MessageEvent('message', {data: JSON.stringify(late)}));
            done(slot.getBoundingClientRect().height);
        } else if (++frames < 240) requestAnimationFrame(look); else done(null);
    };
    look();
})"""
# Each frame until the box has grown back to `block` and rested (or is gone) for four frames: the feed's distance from
# its end. With `away`, the reader turns back up (a wheel, 240px) in the first frame the box is seen growing back.
REGROWING = """([quiz, block, away]) => new Promise(done => {
    const feed = document.querySelector('#chat-messages'), card = feed.querySelector(`[data-quiz-id="${quiz}"]`);
    const steps = [];
    let turned = !away, still = 0;
    const look = () => {
        const slot = card.querySelector('.chat-settle-slot');
        const back = !!slot && slot.style.getPropertyValue('--settle-slot-block') === block;
        const running = !!slot?.getAnimations().some(a => a.playState === 'running');
        steps.push({height: slot ? slot.getBoundingClientRect().height : null, back, running,
            end: feed.scrollHeight - feed.clientHeight - feed.scrollTop});
        if (!turned && back && running) {
            turned = true;
            feed.dispatchEvent(new WheelEvent('wheel', {deltaY: -240, bubbles: true}));
            feed.scrollTop -= 240;
        }
        still = (back || !slot) && !running ? still + 1 : 0;
        if (still < 4 && steps.length < 360) requestAnimationFrame(look); else done(steps);
    };
    look();
})"""
# The newest message's place: the feed's distance from its end, the composer's top and the given row's box.
NEXT_ROW = """id => {
    const feed = document.querySelector('#chat-messages'), room = feed.closest('#page-chat');
    const row = feed.querySelector(`[data-client-message-id="${id}"]`)?.getBoundingClientRect();
    return {end: feed.scrollHeight - feed.clientHeight - feed.scrollTop, scroll: feed.scrollTop,
        composer: room.querySelector('#chat-input-area').getBoundingClientRect().top,
        row: row ? {top: row.top, bottom: row.bottom} : null};
}"""


@pytest.mark.parametrize('browser_engine', ['webkit', 'chromium'])
@pytest.mark.parametrize('reader', ['follows', 'turns-back'])
def test_a_full_answer_outgrowing_the_closing_box_keeps_the_newest_message_followed(quiz_lab, browser_engine, reader, tmp_path):
    page, source, frame, card = quiz_lab('late-tail', '2026-09-01T12:30:00Z', '', 'Which layout ships?')
    _settle_composer(page, folded=False)
    _place(card, 'end')
    source.update(quiz_state='answered', answered_index=1)  # no words in the census: only the live frames carry them
    held = page.evaluate(SETTLE_HOLDING, [frame, 'late-tail'])
    assert held, 'the answer field gave its box to the record'
    # While the empty box closes, the full answer arrives: longer than the box, it takes the held box back.
    caught = page.evaluate(LATE_IN_CLOSE, ['late-tail', {**frame, 'comment': LATE_ANSWER}, 0])
    steps = page.evaluate(REGROWING, ['late-tail', held, reader == 'turns-back'])
    before = page.evaluate(NEXT_ROW, 'late-tail-next')
    question = card.locator('.chat-quiz-question').evaluate('n => n.getBoundingClientRect().top')
    _emit_ws_frame(page, {'type': 'chat', 'role': 'user', 'chat_id': 1, 'content': 'The next note in Main.',
                          'ts': '2026-09-01T12:31:00Z', 'client_message_id': 'late-tail-next',
                          'sender_session_id': 'other-tab'})
    page.get_by_text('The next note in Main.', exact=True).wait_for()
    page.evaluate(_FRAMES)
    after = page.evaluate(NEXT_ROW, 'late-tail-next')
    moved = card.locator('.chat-quiz-question').evaluate('n => n.getBoundingClientRect().top') - question
    _screenshot(page, tmp_path, f'late-tail-{reader}-{browser_engine}')
    (_evidence_dir(tmp_path) / f'late-tail-{reader}-{browser_engine}.json').write_text(json.dumps(
        {'held': held, 'caught': caught, 'steps': steps, 'before': before, 'after': after, 'moved': moved}, indent=1),
        encoding='utf-8')
    assert caught is not None and any(step['back'] and step['running'] for step in steps), (caught, steps[:8])
    if reader == 'follows':
        # The reader never left the newest message: the box grew back at the feed's end, the end followed it, and the
        # next message lands in view above the composer.
        assert steps[-1]['end'] <= 2 and before['end'] <= 2, (steps[-6:], before)
        assert after['end'] <= 2 and after['row']['bottom'] <= after['composer'] + 1, after
    else:
        # The reader turned back up while it grew: the follow is his to end, so the next message changes nothing read.
        assert before['end'] > 48 and after['end'] > 48 and abs(moved) <= 2, (before, after, moved)


# Each frame until the card's held box is gone (and eight frames more): the top of the first bubble after the card that
# stands in the read band, the box's height and whether it is moving.
READ_PAST = """quiz => new Promise(done => {
    const feed = document.querySelector('#chat-messages'), card = feed.querySelector(`[data-quiz-id="${quiz}"]`);
    const band = (""" + BAND + """)(feed), steps = [];
    const row = [...feed.querySelectorAll('.chat-bubble')].find(b => !b.contains(card) && b.getBoundingClientRect().top >= band.top);
    let gone = 0;
    // An animation frame can see the new box height before the feed restores the passage.
    // Sample each frame after its resize handlers, including the first frame at zero height.
    const sample = () => {
        const seen = new ResizeObserver(() => { seen.disconnect(); look(); });
        seen.observe(feed);
    };
    const look = () => {
        const slot = card.querySelector('.chat-settle-slot');
        steps.push({top: row.getBoundingClientRect().top, height: slot ? slot.getBoundingClientRect().height : null,
            running: !!slot?.getAnimations().some(a => a.playState === 'running')});
        gone += slot ? 0 : 1;
        if (gone < 8 && steps.length < 360) requestAnimationFrame(sample); else done(steps);
    };
    sample();
})"""


@pytest.mark.parametrize('browser_engine', ['webkit', 'chromium'])
def test_a_box_whose_answer_grows_while_it_closes_opens_unseen_once_read_past(quiz_lab, browser_engine, tmp_path):
    page, source, frame, card = quiz_lab('late-above', '2026-09-01T11:20:30Z', '', 'Which layout ships?')
    _settle_composer(page, folded=False)
    _place(card, 360)  # the card shows in the read band, the rows after it below
    source.update(quiz_state='answered', answered_index=1)  # no words in the census: only the live frames carry them
    held = page.evaluate(SETTLE_HOLDING, [frame, 'late-above'])
    assert held, 'the answer field gave its box to the record'
    # While the empty box closes, the reader reads on until the card has left the band above, and the full answer
    # arrives: longer than the box, the record no longer fits what the box closed to.
    by = card.evaluate("""card => { const feed = card.closest('#chat-messages'), band = (""" + BAND + """)(feed);
        return Math.ceil(card.closest('.chat-bubble').getBoundingClientRect().bottom - band.top + 40); }""")
    caught = page.evaluate(LATE_IN_CLOSE, ['late-above', {**frame, 'comment': LATE_ANSWER}, by])
    steps = page.evaluate(READ_PAST, 'late-above')
    _screenshot(page, tmp_path, f'late-above-{browser_engine}')
    (_evidence_dir(tmp_path) / f'late-above-{browser_engine}.json').write_text(
        json.dumps({'held': held, 'by': by, 'caught': caught, 'steps': steps}, indent=1), encoding='utf-8')
    assert caught is not None, steps[:4]
    # From the frame the closing has ended above the band, what the reader reads stays where it is: the box never grows
    # back up there, and it opens there unseen.
    start = next(i for i, step in enumerate(steps) if step['height'] is None or (step['height'] <= 1 and not step['running']))
    after = steps[start:]
    assert all(abs(step['top'] - after[0]['top']) <= 2 for step in after), (start, after)
    assert all(step['height'] is None or step['height'] <= 1 for step in after) and after[-1]['height'] is None, after
