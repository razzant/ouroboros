"""The composer's field (docs/DESIGN.md "The composer field"; owner 20.10, 1C and 2A; web/modules/send_flight.js).

In WebKit and Chromium, on a phone and a desk: the field is one object whose corner is the sheet radius and never grows
with the words, so a one-line field is a capsule and a paragraph a card with the same corner; "+" and Send ride on the
words' last line, never their middle; the text row inside the field has no surface of its own; a staged reply is the
field's first line, a concentric panel inside it. An accepted Send lifts a copy of the new bubble from the draft to its
place in the feed and leaves the bubble shown, landing on the bubble even when a phone's tap on Send takes the keyboard
down under the flight; asked for reduced motion, nothing flies. A screenshot pasted in Linux WebKitGTK passes through
a hidden target inside the field (web/modules/composer_paste.js). Uses the static-server/API fixture.
"""
from __future__ import annotations

import json
import re

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests._call_ui_helper import open_call_ui
from tests._phone_room_shared import shot
from tests._shell_navigation import rest
from tests.test_design_system_gate_browser import seed_page, settle
from tests.test_shell_interactions_browser import boot, evidence, shell_ui

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]
__all__ = ['shell_ui', 'subscription_ui']

# A staged reply as chat_reply.js keeps it for the room (Main's key), restored when the room opens.
REPLY = {'address': 'row:1@2026-10-20T19:17:10+00:00#a1', 'chat_id': 0, 'role': 'assistant', 'kind': 'message',
         'author_label': 'Ouroboros', 'snippet': 'Сейчас реально работают две задачи.', 'ts': '2026-10-20T19:17:10+00:00'}
PARAGRAPH = 'Первая строка черновика\nвторая\nтретья\nчетвёртая\nпятая'
FACTS = """() => {
    const page = document.querySelector('#page-chat');
    const field = page.querySelector('.chat-field'), row = field.querySelector('.chat-text-row');
    const input = page.querySelector('#chat-input'), strip = page.querySelector('.chat-quote--composer');
    const box = (el) => { const r = el.getBoundingClientRect();
        return { top: r.top, bottom: r.bottom, left: r.left, right: r.right, height: r.height }; };
    const mid = (el) => { const r = el.getBoundingClientRect(); return r.top + r.height / 2; };
    const words = getComputedStyle(input);
    return {
        radius: getComputedStyle(field).borderTopLeftRadius, field: box(field), fieldMid: mid(field),
        plusMid: mid(page.querySelector('#chat-plus')), sendMid: mid(page.querySelector('.chat-send-group')),
        // The middle of the words' last visible line.
        lastLine: input.getBoundingClientRect().bottom - parseFloat(words.paddingBottom) - parseFloat(words.lineHeight) / 2,
        rowBg: getComputedStyle(row).backgroundColor, rowShadow: getComputedStyle(row).boxShadow,
        rowRadius: getComputedStyle(row).borderTopLeftRadius,
        strip: strip ? { inField: field.contains(strip), box: box(strip), radius: getComputedStyle(strip).borderTopLeftRadius,
            border: getComputedStyle(strip).borderTopWidth } : null,
    };
}"""
# From the press of Send: whether a copy of the bubble flew, where it stood first and a few frames later, and, once it
# should have landed, whether it left and the sent bubble shows.
# The copy's place from the moment it appears, every frame until it leaves (or 5 s). The acceptance and the
# two frames before the flight starts can take long on a loaded runner, so nothing is sampled at a fixed time.
FLIGHT = """() => new Promise((resolve) => {
    const seen = [];
    const observer = new MutationObserver(() => {
        const copy = document.querySelector('.chat-send-flight');
        if (copy && !seen.length) seen.push(copy.getBoundingClientRect().top);
    });
    observer.observe(document.body, { childList: true });
    const field = document.querySelector('#page-chat .chat-field').getBoundingClientRect();
    const userRows = () => document.querySelectorAll('#chat-messages .chat-bubble.user');
    const before = userRows().length;
    document.querySelector('#page-chat #chat-send').click();
    const started = performance.now();
    let quiet = 0;
    const finish = () => {
        observer.disconnect();
        const rows = userRows();
        const sent = rows[rows.length - 1];
        resolve({ seen, fieldTop: field.top, left: Boolean(document.querySelector('.chat-send-flight')),
            sentTop: sent ? sent.getBoundingClientRect().top : null,
            sentOpacity: sent ? getComputedStyle(sent).opacity : null, sentText: sent ? sent.textContent : '' });
    };
    const step = () => {
        const copy = document.querySelector('.chat-send-flight');
        if (copy && seen.length) seen.push(copy.getBoundingClientRect().top);
        // The send is accepted once its bubble is in the feed; a flight's copy comes in the same task.
        quiet = !copy && userRows().length > before ? quiet + 1 : 0;
        if (quiet >= 3 || performance.now() - started > 5000) { finish(); return; }
        requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
})"""


# Every frame from now until the flight's copy is gone: where the copy and the newest sent row stand as that frame is
# painted, where the copy is flying to (`aim`, its motion's last keyframe) and how far along it is (`progress`).
# The product re-aims the copy in its own frame callback (send_flight.js `follow`), which runs after this one, so a
# sample read inside this callback shows the copy still aimed at where the row stood a frame ago; a task queued from
# it runs once every callback of the frame has run, and reads what the frame paints. `frame` counts the frames, so a
# sample whose task ran only after a later frame says so (`lag` > 0). The copy leaves as its motion ends, so the last
# painted frame shows it short of its aim by however much of the motion that frame missed: on a slow machine whose
# frames come 100+ ms apart that is 20 px and more, which says nothing about where it lands. Where it lands is its aim.
TRACK = """() => { const t = window.__flight = { samples: [], seen: false, done: false, frames: 0 };
    const sample = (frame) => {
        if (t.done) return;
        const copy = document.querySelector('.chat-send-flight');
        const rows = document.querySelectorAll('#chat-messages .chat-bubble.user');
        const row = rows[rows.length - 1];
        if (copy && row) {
            t.seen = true;
            const motion = copy.getAnimations().find((a) => 'top' in (a.effect.getKeyframes().at(-1) || {}));
            t.samples.push({ copy: copy.getBoundingClientRect().top, row: row.getBoundingClientRect().top,
                aim: motion ? parseFloat(motion.effect.getKeyframes().at(-1).top) : null,
                progress: motion ? motion.effect.getComputedTiming().progress : null, frame, lag: t.frames - frame });
        } else if (t.seen) t.done = true;
    };
    const step = () => {
        if (t.done) return;
        t.frames += 1;
        setTimeout(sample, 0, t.frames);
        requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
    setTimeout(() => { t.done = true; }, 3000);
}"""


def _open(ui, width, reply=False):
    page = seed_page(ui, width, 844 if width < 720 else 900)
    if reply:
        # Main's reply slot under the profile the document proves (chat_preview.js `roomStoreKey`).
        key = f"ouro_chat_reply:{setup_browser.PREVIEW_SCOPE}"
        page.add_init_script(f"sessionStorage.setItem({json.dumps(key)}, {json.dumps(json.dumps(REPLY))})")
    boot(page, ui)
    return page


@pytest.mark.parametrize('width', [390, 1280])
def test_the_field_keeps_its_corner_and_its_controls_ride_on_the_last_line(shell_ui, tmp_path, width):
    page = _open(shell_ui, width)
    facts = {'engine': shell_ui['engine'], 'width': width}
    try:
        page.locator('#chat-input').fill('Одна строка')
        settle(page)
        facts['one'] = page.evaluate(FACTS)
        page.locator('#chat-input').fill(PARAGRAPH)
        settle(page)
        facts['paragraph'] = page.evaluate(FACTS)
    finally:
        evidence(tmp_path, f'composer-field-{width}-{shell_ui["engine"]}', facts)
        page.close()
    one, para = facts['one'], facts['paragraph']
    assert one['radius'] == para['radius'] == '24px', ('the corner is the sheet radius, never growing with the words', facts)
    assert one['field']['height'] <= 2 * 24 + 2, ('one line is a capsule: no taller than its corner rounds', one)
    assert abs(one['plusMid'] - one['fieldMid']) <= 1.5 and abs(one['sendMid'] - one['fieldMid']) <= 1.5, one
    assert para['field']['height'] >= one['field']['height'] + 80, ('setup: a paragraph', facts)
    for control in ('plusMid', 'sendMid'):
        assert abs(para[control] - para['lastLine']) <= 1.5, (f'{control} rides on the words\' last line', para)
    assert para['plusMid'] - para['fieldMid'] >= 30, ('never on the middle of the paragraph', para)
    assert (para['rowBg'], para['rowShadow'], para['rowRadius']) == ('rgba(0, 0, 0, 0)', 'none', '0px'), (
        'the text row inside the field has no surface of its own', para)


@pytest.mark.parametrize('width', [390, 1280])
def test_a_staged_reply_is_the_fields_first_line(shell_ui, tmp_path, width):
    page = _open(shell_ui, width, reply=True)
    facts = {'engine': shell_ui['engine'], 'width': width}
    try:
        page.wait_for_selector('#page-chat .chat-quote--composer', state='attached')
        # The strip opens by its fold (chat_reply.js, the sheet curve): measure where it rests.
        page.evaluate("""() => Promise.all(document.querySelector('#page-chat .chat-quote--composer')
            .getAnimations().map((a) => a.finished))""")
        settle(page)
        facts['reply'] = page.evaluate(FACTS)
    finally:
        evidence(tmp_path, f'composer-field-reply-{width}-{shell_ui["engine"]}', facts)
        page.close()
    reply = facts['reply']
    strip, field = reply['strip'], reply['field']
    assert strip and strip['inField'], ('the staged reply lives inside the field', reply)
    assert strip['radius'] == '16px' and strip['border'] == '0px', (
        'concentric with the field (its corner less the 8 px inset), no hairline of its own', reply)
    insets = (strip['box']['top'] - field['top'], strip['box']['left'] - field['left'], field['right'] - strip['box']['right'])
    assert all(abs(inset - 8) <= 1 for inset in insets), ('8 px in from the field\'s top and sides', insets, reply)
    assert reply['radius'] == '24px' and field['height'] > 2 * 24 + 20, ('the field with its reply is a card', reply)


@pytest.mark.parametrize('motion', ['no-preference', 'reduce'])
def test_an_accepted_send_rises_from_the_draft_into_the_feed(shell_ui, tmp_path, motion):
    page = _open(shell_ui, 390)
    page.emulate_media(reduced_motion=motion)
    facts = {'engine': shell_ui['engine'], 'motion': motion}
    try:
        page.locator('#chat-input').fill('Проверка полёта: черновик поднимается в ленту')
        settle(page)
        facts['flight'] = page.evaluate(FLIGHT)
        facts['field'] = page.evaluate(FACTS)
    finally:
        evidence(tmp_path, f'composer-send-flight-{motion}-{shell_ui["engine"]}', facts)
        page.close()
    flight = facts['flight']
    assert 'Проверка полёта' in flight['sentText'], ('setup: the send shows in the feed', flight)
    assert flight['left'] is False and flight['sentOpacity'] == '1', ('no copy is left; the sent bubble shows', flight)
    if motion == 'reduce':
        assert flight['seen'] == [], ('reduced motion: nothing flies, the bubble simply appears', flight)
    else:
        assert len(flight['seen']) >= 2, ('a copy of the bubble flew', flight)
        assert abs(flight['seen'][0] - flight['fieldTop']) <= 2, ('it starts where the draft stood', flight)
        assert flight['seen'][-1] < flight['seen'][0] - 20, ('and rises toward the bubble\'s place', flight)


def test_a_tap_on_send_with_the_keyboard_up_lands_on_the_bubble(shell_ui, tmp_path):
    """A phone's tap on Send takes the focus off the field, so the keyboard goes down during the flight and the feed's
    newest end moves under it; the copy follows the bubble and lands on it (it used to land where the bubble first was,
    300 px off, and the bubble faded in elsewhere)."""
    page = _open(shell_ui, 390)
    facts = {'engine': shell_ui['engine']}
    try:
        # A room with history: its newest row stands at the feed's end, right above the composer.
        page.evaluate("""() => { const f = document.querySelector('#chat-messages');
            for (let i = 0; i < 30; i += 1) { const r = document.createElement('div'); r.style.minHeight = '90px';
                r.textContent = 'row ' + i; f.prepend(r); }
            f.scrollTop = f.scrollHeight; }""")
        page.locator('#chat-input').fill('Проверка полёта с клавиатурой: черновик в две строки на телефоне')
        page.locator('#chat-input').focus()
        page.set_viewport_size({'width': 390, 'height': 500})  # the keyboard comes up
        page.wait_for_function("() => document.body.classList.contains('keyboard-open')", timeout=3000)
        page.evaluate(TRACK)
        page.tap('#page-chat #chat-send')
        page.wait_for_timeout(150)
        page.set_viewport_size({'width': 390, 'height': 844})  # and goes down under the flight
        page.wait_for_function('() => window.__flight.done', timeout=5000)
        facts['flight'] = page.evaluate('() => window.__flight')
        facts['after'] = page.evaluate("""() => { const rows = document.querySelectorAll('#chat-messages .chat-bubble.user');
            const row = rows[rows.length - 1];
            return { copies: document.querySelectorAll('.chat-send-flight').length,
                     opacity: row ? getComputedStyle(row).opacity : null }; }""")
    finally:
        evidence(tmp_path, f'composer-send-flight-keyboard-{shell_ui["engine"]}', facts)
        page.close()
    samples = facts['flight']['samples']
    assert samples, ('a copy flew', facts)
    moved = max(s['row'] for s in samples) - min(s['row'] for s in samples)
    assert moved > 40, ('setup: the bubble moved under the flight as the keyboard went down', facts)
    last = samples[-1]
    assert last['aim'] is not None and abs(last['aim'] - last['row']) <= 3, (
        'the copy lands on the bubble where it is now', samples)
    assert min(samples[0]['copy'], last['aim']) - 3 <= last['copy'] <= max(samples[0]['copy'], last['aim']) + 3, (
        'and its last frame is on its way there from the draft', samples)
    assert facts['after'] == {'copies': 0, 'opacity': '1'}, ('no copy left; the bubble shows', facts)


# The paste of a Linux WebKitGTK window, played in the engines at hand. A page cannot make a trusted event and a real one
# would use the machine's clipboard, so the field's own paste listener is called with the event that engine gives for a
# screenshot; the engine's own edit then puts the image, and any keys as fast, into whatever has the focus. The page's
# read of that image waits for `__readPasted()`.
PASTE_HOOKS = r"""(() => {
    const listen = EventTarget.prototype.addEventListener, read = window.fetch;
    EventTarget.prototype.addEventListener = function (type, fn, options) {
        if (type === 'paste' && this.id === 'chat-input') window.__onPaste = fn;
        return listen.call(this, type, fn, options);
    };
    window.fetch = (url, init) => (!String(url).startsWith('blob:') ? read(url, init) : new Promise((resolve) => {
        window.__readPasted = () => { window.__readPasted = null; resolve(read(url, init)); };
    }));
})();"""
GTK_WINDOW = "() => { window.pywebview = { platform: 'gtkwebkit2' }; dispatchEvent(new Event('pywebviewready')); }"
PASTE = r"""({ image = '', listed = '', keys = [] }) => {
    const field = document.querySelector('#page-chat .chat-field'), input = field.querySelector('#chat-input');
    const height = field.getBoundingClientRect().height, png = Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCA'
        + 'QAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII='), (char) => char.charCodeAt(0));
    let cancelled = false;
    window.__onPaste({ isTrusted: true, preventDefault() { cancelled = true; }, clipboardData: { types: ['Files'],
        items: listed ? [{ kind: 'file', type: listed, getAsFile: () => new File([png], 'x', { type: listed }) }] : [],
        getData: () => '' } });
    const target = document.activeElement, look = getComputedStyle(target);
    if (target === input) return { led: false, cancelled };
    if (image) document.execCommand('insertImage', false, URL.createObjectURL(new Blob([png], { type: image })));
    keys.forEach((line, n) => {
        if (n) document.execCommand('insertParagraph');
        document.execCommand('insertText', false, line);
    });
    return { led: true, cancelled, seen: [target.parentElement === field, field.matches(':focus-within'), look.position,
        look.opacity, look.pointerEvents, target.offsetWidth, target.offsetHeight, field.getBoundingClientRect().height - height] };
}"""
DRAFT = """() => { const page = document.querySelector('#page-chat'), input = page.querySelector('#chat-input');
    const send = page.querySelector('#chat-send'), box = send.getBoundingClientRect();
    return { word: send.innerText.trim(), disabled: send.disabled, focused: document.activeElement === input,
        // Whether a press on the button's padding meets it.
        pressable: send.contains(document.elementFromPoint(box.right - 4, box.top + box.height / 2)),
        targets: document.querySelectorAll('.composer-native-paste').length, value: input.value,
        place: [input.selectionStart, input.selectionEnd, input.selectionDirection, input.scrollTop],
        failure: page.querySelector('#chat-send-failure').textContent,
        boxes: ['#chat-send', '#chat-input', '#chat-plus'].map((at) => {
            const r = page.querySelector(at).getBoundingClientRect(); return [r.left, r.width, r.top, r.height]; }),
        badges: [...page.querySelectorAll('.attach-badge')].map((badge) => badge.innerText.trim()) }; }"""
# How Send and its group are painted.
LOOK = """() => ['#chat-send', '.chat-send-group'].map((at) => { const css = getComputedStyle(document.querySelector(at));
    return [css.paddingLeft, css.backgroundColor, css.color, css.opacity]; })"""
# The contrast of Send's word as painted: every fill and group opacity from the page up to the button.
CONTRAST = r"""() => {
    const rgba = (value) => { const [r, g, b, a = 1] = value.match(/[\d.]+/g).map(Number); return [r, g, b, a]; };
    const over = (top, under, alpha) => under.map((c, i) => top[i] * alpha + c * (1 - alpha));
    const chain = [];
    for (let el = document.querySelector('#chat-send'); el; el = el.parentElement) chain.unshift(getComputedStyle(el));
    const paint = (under, [css, ...inner], word) => {
        const fill = rgba(css.backgroundColor), ink = rgba(css.color);
        let drawn = over(fill, under, fill[3]);
        if (inner.length) drawn = paint(drawn, inner, word);
        else if (word) drawn = over(ink, drawn, ink[3]);
        return over(drawn, under, Number(css.opacity));
    };
    const light = (word) => 0.05 + paint([255, 255, 255], chain, word).map((c) => c / 255)
        .map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4))
        .reduce((sum, c, i) => sum + c * [0.2126, 0.7152, 0.0722][i], 0);
    const pair = [light(true), light(false)];
    return Math.max(...pair) / Math.min(...pair);
}"""


def _open_gtk_paste(ui, monkeypatch, **options):
    ui['page'].add_init_script(PASTE_HOOKS)
    page, posts = open_call_ui(ui, monkeypatch, **options)
    # WebKit shows the fixture's network fence the page's own blob reads too, and the fence would end them.
    page.route(re.compile('^blob:'), lambda route: route.continue_())
    return page, posts


def test_a_screenshot_pasted_in_linux_webkitgtk_is_staged_and_holds_talk_until_then(shell_ui, monkeypatch, tmp_path):
    page, posts = _open_gtk_paste(shell_ui, monkeypatch, width=1280, scheme='light')
    page.evaluate(GTK_WINDOW)
    talk, field = page.locator("#page-chat [data-call-entry='talk']"), page.locator('#chat-input')
    badges, sent = page.locator('#page-chat .attach-badge'), page.locator('#chat-messages .chat-bubble.user')
    talk.wait_for()
    kept, facts, uploads = sent.count(), {'engine': shell_ui['engine']}, []

    def refuse(route):
        uploads.append(route.request.url)
        route.fulfill(json={'ok': False, 'error': 'fixture'})  # a send begun by mistake ends by itself
    page.route('**/api/chat/upload', refuse)

    def started():
        return {'calls': len(posts), 'microphones': page.evaluate('window.__callFixture.microphones'),
                'uploads': len(uploads), 'sent': sent.count() - kept}

    def paste(name, **event):
        """One paste into the field; with an image, also the composer while that image is read."""
        field.focus()
        facts[name] = page.evaluate(PASTE, event)
        if event.get('image'):
            page.wait_for_function('() => window.__readPasted')
            facts[f'{name}_held'] = page.evaluate(DRAFT)

    def staged(name, count):
        page.evaluate('() => window.__readPasted()')
        page.wait_for_function("n => document.querySelectorAll('#page-chat .attach-badge').length === n", arg=count)
        settle(page)
        facts[f'{name}_after'] = page.evaluate(DRAFT)
        while badges.count():
            badges.first.locator('button').click()

    try:
        box = talk.bounding_box()
        paste('nothing')
        talk.wait_for()
        facts['nothing_after'] = page.evaluate(DRAFT)
        paste('unreadable', image='text/plain')
        page.evaluate('() => window.__readPasted()')
        talk.wait_for()
        facts['unreadable_after'] = page.evaluate(DRAFT)
        # Until the screenshot is read, presses where Talk stood start no call and select no word, and Enter sends
        # nothing; an image the event does list waits its turn behind it.
        paste('image', image='image/png')
        page.mouse.dblclick(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
        facts['selected'] = page.evaluate('String(getSelection())')
        field.press('Enter')
        settle(page)
        facts['done'] = started()
        paste('listed', listed='image/gif')
        facts['listed_held'] = page.evaluate(DRAFT)
        staged('image', 2)
        talk.wait_for()
        # A middle click pastes the selection into the focused field wherever it lands, while the event shows the clipboard.
        page.locator('#chat-plus').click(button='middle')
        paste('selection')
        page.keyboard.press('Control')
        field.fill('до  после')
        field.evaluate('(input) => input.setSelectionRange(3, 3)')
        paste('keys', image='image/png', keys=['раз', 'два'])
        staged('keys', 1)
        # A long draft read back to its middle, with words selected out of sight: neither moves.
        field.fill('\n'.join(f'строка {n}' for n in range(80)))
        field.evaluate("""(input) => { input.setSelectionRange(20, 26, 'backward');
            input.scrollTop = Math.round(input.scrollHeight / 2); }""")
        settle(page)
        facts['draft'] = page.evaluate(DRAFT)
        paste('into_draft', image='image/png')
        staged('into_draft', 1)
        # A press begun on the held button and let go once the read is over is no press on the Send or Talk it became; the
        # next whole press is. On its padding: the word under any other point is replaced meanwhile.
        field.fill('')
        talk.wait_for()
        box = talk.bounding_box()
        edge = box['x'] + box['width'] - 4, box['y'] + box['height'] / 2
        for entry, image in (('send', 'image/png'), ('talk', 'text/plain')):
            paste(f'{entry}_pressed', image=image)
            page.mouse.move(*edge)
            page.mouse.down()
            page.evaluate('() => window.__readPasted()')
            page.locator(f'#chat-send[data-call-entry={entry}]:enabled').wait_for()
            page.mouse.up()
            settle(page)
            facts[f'{entry}_let_go'] = {**page.evaluate(DRAFT), 'started': started()}
            while badges.count():
                badges.first.locator('button').click()
        page.mouse.click(*edge)
        page.wait_for_function('() => window.__callFixture.sockets.length')
        facts['pressed_again'] = started()
    finally:
        evidence(tmp_path, f'composer-gtk-paste-{shell_ui["engine"]}', facts)
        page.close()
    for name in ('nothing', 'unreadable', 'image', 'keys', 'into_draft'):
        assert facts[name] == {'led': True, 'cancelled': False, 'seen': [True, True, 'fixed', '0', 'none', 1, 1, 0]}, (
            'the native edit goes on, into a target inside the field that nobody sees and that takes no room', name, facts)
    assert facts['selection'] == {'led': False, 'cancelled': False}, ('the selection stays the field\'s own paste', facts)
    assert facts['listed'] == {'led': False, 'cancelled': True}, facts
    for name in ('unreadable_held', 'image_held', 'listed_held', 'keys_held', 'into_draft_held', 'send_pressed_held',
                 'talk_pressed_held'):
        held = facts[name]
        assert (held['word'], held['disabled'], held['targets'], held['badges']) == ('Pasting', True, 0, []), (name, facts)
        assert held['focused'], ('the field has its focus back', name, facts)
    nothing = {'calls': 0, 'microphones': 0, 'uploads': 0, 'sent': 0}
    assert (facts['done'], facts['selected']) == (nothing, ''), facts
    for name, word, files in (('send_let_go', 'Send', 1), ('talk_let_go', 'Talk', 0)):
        free = facts[name]
        assert (free['word'], free['disabled'], free['pressable'], len(free['badges'])) == (word, False, True, files), (name, facts)
        assert free['started'] == nothing, ('a press begun while the button was held starts nothing', name, facts)
    assert not any(state['pressable'] for name, state in facts.items() if name.endswith('_held')), (
        'whatever click an engine makes of such a press, the held button never had it', facts)
    assert facts['pressed_again'] == {**nothing, 'calls': 1, 'microphones': 1}, ('the next press is Talk\'s own', facts)
    assert (facts['nothing_after']['word'], facts['nothing_after']['failure']) == ('Talk', ''), facts
    assert facts['unreadable_after']['word'] == 'Talk' and facts['unreadable_after']['failure'], ('said by the field', facts)
    after = facts['image_after']
    assert (after['word'], after['disabled'], after['failure']) == ('Send', False, ''), facts
    assert [re.sub(r'\d+', '', name) for name in after['badges']] == ['clipboard-.png', 'clipboard-.gif'], facts
    assert facts['keys_after']['value'] == 'до раз\nдва после', ('keys as fast as the paste land at the caret', facts)
    before = facts['draft']
    assert before['place'][:2] == [20, 26] and before['place'][3] > 100, ('setup: scrolled past the selection', facts)
    for name in ('into_draft_held', 'into_draft_after'):
        assert (facts[name]['place'], facts[name]['value']) == (before['place'], before['value']), (name, facts)


@pytest.mark.parametrize('width,scheme,calls', [(1280, 'light', True), (390, 'dark', False)])
def test_send_held_for_a_paste_moves_nothing_and_reads_in_any_language(
        shell_ui, monkeypatch, tmp_path, width, scheme, calls):
    page, _posts = _open_gtk_paste(shell_ui, monkeypatch, width=width, scheme=scheme, enabled=calls)
    page.route('**/api/ui/i18n/missing', lambda route: route.fulfill(json={'ok': True}))
    name, word = f'composer-gtk-held-{width}-{scheme}-{shell_ui["engine"]}', 'Изображение вставляется из буфера обмена'
    facts = {'engine': shell_ui['engine']}

    def paste():
        page.locator('#chat-input').focus()
        page.evaluate(PASTE, {'image': 'image/png'})
        page.wait_for_function('() => window.__readPasted')

    def sending(step, said):
        page.locator('#chat-send', has_text=said).wait_for()
        rest(page)
        facts[step] = {**page.evaluate(DRAFT), 'look': page.evaluate(LOOK)}

    try:
        page.evaluate("async value => (await import('/static/modules/i18n.js')).setLanguage(value.language, value)",
                      {'language': 'ru', 'english': False, 'revision': 1, 'entries': {'Pasting': {'text': word}}})
        page.locator(f"#chat-send{'[data-call-entry=talk]' if calls else ''}").wait_for()
        rest(page)
        facts['browser'] = page.evaluate(DRAFT)
        page.evaluate(GTK_WINDOW)
        # Every size the button takes from here on.
        page.evaluate("""() => { window.__sizes = []; new ResizeObserver(([entry]) => __sizes.push(
            entry.borderBoxSize[0].inlineSize)).observe(document.querySelector('#chat-send'), { box: 'border-box' }); }""")
        rest(page)
        facts['window'] = page.evaluate(DRAFT)
        paste()
        rest(page)
        facts['held'] = {**page.evaluate(DRAFT), 'contrast': page.evaluate(CONTRAST)}
        shot(page, name)
        page.evaluate('() => window.__readPasted()')
        page.wait_for_selector('#page-chat .attach-badge')
        rest(page)
        facts['after'] = {**page.evaluate(DRAFT), 'sizes': page.evaluate('() => __sizes')}
        # The send waits for the room's settings, then uploads; an image pasted meanwhile is still being read all along.
        saves = []
        page.route('**/api/owner/effort-range', lambda route: saves.append(route))
        page.route('**/api/chat/upload', lambda _route: None)
        with page.expect_request('**/api/owner/effort-range'):
            page.locator('#page-chat .chat-effort-rec').dispatch_event('keydown', {'key': 'ArrowRight'})
        page.locator('#chat-send').click()
        sending('saving', 'Saving')
        paste()
        sending('saving_pasted', 'Saving')
        saves[0].fulfill(json={'ok': True})
        sending('uploading_pasted', 'Uploading')
        shot(page, f'{name}-uploading')
    finally:
        evidence(tmp_path, name, facts)
        page.close()
    assert facts['window']['boxes'] == facts['browser']['boxes'], ('a GTK window at rest is laid out as any other', facts)
    assert (facts['held']['word'], facts['held']['disabled']) == (word, True), facts
    assert facts['held']['boxes'] == facts['window']['boxes'], ('nothing moves for the word', facts)
    assert facts['held']['contrast'] >= 4.5, facts
    assert facts['after']['word'] == 'Send' and len(facts['after']['sizes']) == 1, ('one size all along', facts)
    assert facts['saving_pasted']['boxes'] == facts['saving']['boxes'], facts
    for step, said in (('saving', 'Saving'), ('saving_pasted', 'Saving'), ('uploading_pasted', 'Uploading')):
        state = facts[step]
        assert (state['word'], state['look']) == (said, facts['saving']['look']), ('a send keeps its own look', step, facts)
        assert (state['disabled'], state['pressable']) == (True, False), (step, facts)
