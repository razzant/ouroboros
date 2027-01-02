"""An open place is one window over everything (web/modules/place_window.js, docs/DESIGN.md "Shell").

The owner, 2026-12-26: while the window is open nothing outside it can be used, and once it closes everything that was
open stands as it stood, an open Project too. Each case runs over Main and over a Project, on a computer, where the rooms
go on living under the window, and on a phone, where they rest under a sheet. Uses the static-server/API fixture
(test_subscription_setup_browser); never starts the runtime or reads live data."""
from __future__ import annotations

import json
import sys

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests._phone_room_shared import history
from tests.test_design_system_gate_browser import seed_page
from tests.test_shell_interactions_browser import boot, evidence, open_project, shell_ui
from tests.test_status_marks_nav_browser import PROJECTS, open_app, snapshot

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]
__all__ = ['shell_ui', 'subscription_ui']

DESK, PHONE = (1280, 860), (390, 844)
ROOMS = {'main': '#page-chat', 'project': '#project-panel .chat-instance-panel'}
FEED = ':is(#chat-messages, .chat-messages)'
WAYS = {DESK: ['cross', 'escape', 'back', 'outside'], PHONE: ['cross', 'back', 'outside']}

# What a person had in front: the room, one letter of the text and its height, the draft with its caret, the list.
SNAP = """(room) => {
    const page = document.querySelector(room), feed = page.querySelector(':is(#chat-messages, .chat-messages)'), field = page.querySelector('.chat-field textarea');
    const word = window.__word?.isConnected ? (() => { const range = document.createRange(); range.setStart(window.__word, 2); range.setEnd(window.__word, 3);
        return Math.round(range.getBoundingClientRect().top); })() : null;
    return {project: document.body.classList.contains('project-panel-open'), word, scroll: Math.round(feed.scrollTop), draft: field.value,
        caret: [field.selectionStart, field.selectionEnd], list: document.getElementById('nav-projects-list').scrollTop,
        chosen: [...document.querySelectorAll('#primary-sidebar [aria-current]')].map((row) => row.dataset.projectId || row.dataset.navPage)};
}"""
# Read back a little and mark a letter near the top of what is read.
MARK = """(room) => {
    const feed = document.querySelector(room).querySelector(':is(#chat-messages, .chat-messages)'), top = feed.getBoundingClientRect().top + 120;
    const walk = document.createTreeWalker(feed, NodeFilter.SHOW_TEXT);
    for (let text = walk.nextNode(); text; text = walk.nextNode()) {
        if (!text.data.startsWith('Answer')) continue;
        const range = document.createRange(); range.selectNodeContents(text);
        if (range.getBoundingClientRect().top > top) { window.__word = text; return text.data.slice(0, 12); }
    }
    return null;
}"""
SHOWN = """() => {
    const box = document.getElementById('place-window'), away = (id) => document.getElementById(id).inert;
    return {place: document.documentElement.dataset.placeOpen || '', name: box.getAttribute('aria-label'), drawn: getComputedStyle(box).visibility === 'visible',
        list: away('primary-sidebar'), room: away('content'), layers: window.__ouroLayers.ids()};
}"""
CLOSED = "() => !document.querySelector('.place-window.open, .place-window[data-leaving], [data-covered]:not(#page-chat)') && !window.__ouroLayers.has('place')"


def rows(page):
    page.route('**/api/chat/history*', lambda route: route.fulfill(
        json=history([f'Answer {i}. ' + 'Ordinary words of one saved message. ' * 6 for i in range(40)])))


def enter(page, ui, size, over):
    """The app with a room read back a little and an unfinished message in it; answers the room's selector."""
    boot(page, ui)
    if over == 'project':
        if size == PHONE:
            page.locator('#page-chat .composer-menu').click()
        page.locator('#nav-projects-list [data-nav-project-id]').first.click()
        page.wait_for_function("() => window.__ouroLayers.top() === 'project'")
    room = ROOMS[over]
    page.wait_for_function('(feed) => document.querySelector(feed)?.textContent.includes("Answer 39")', arg=f'{room} {FEED}')
    page.wait_for_timeout(400)
    box = page.locator(f'{room} {FEED}').bounding_box()
    page.mouse.move(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
    page.mouse.wheel(0, -500)
    field = page.locator(f'{room} .chat-field textarea')
    field.fill('an unfinished message')
    if size == DESK:
        field.evaluate('(field) => { field.focus(); field.setSelectionRange(3, 13); }')
    page.wait_for_timeout(500)
    assert page.evaluate(MARK, room), 'a word to look at'
    return room


def press_icon(page, size, place, room=ROOMS['main']):
    if size == PHONE:
        page.locator(f'{room} .composer-menu').click()
        page.wait_for_function("() => window.__ouroLayers.top() === 'drawer'")
    page.locator(f'.nav-rail [data-nav-page="{place}"]').click()
    page.wait_for_function("""(place) => document.documentElement.dataset.placeOpen === place
        && document.getElementById('content').hasAttribute('data-still')""", arg=place)  # it stands, and the room rests


def close(page, size, how):
    if how == 'cross':
        page.locator('.place-close').click()
    elif how == 'escape':
        page.keyboard.press('Escape')
    elif how == 'back':
        page.evaluate('history.back()')
    else:
        page.mouse.click(size[0] / 2, 20 if size == PHONE else size[1] - 12)
    page.wait_for_function(CLOSED)
    page.wait_for_timeout(200)


@pytest.mark.parametrize('over', ROOMS)
@pytest.mark.parametrize('size', [DESK, PHONE], ids=['computer', 'phone'])
def test_a_place_opens_over_everything_and_closed_everything_is_as_it_was(shell_ui, tmp_path, size, over):
    page = seed_page(shell_ui, *size)
    rows(page)
    before, facts = None, {}
    try:
        room = enter(page, shell_ui, size, over)
        before = page.evaluate(SNAP, room)
        for place, how in zip(('settings', 'files', 'circles', 'dashboard'), WAYS[size] * 2):
            press_icon(page, size, place, room)
            shown = page.evaluate(SHOWN)
            covered = page.evaluate(SNAP, room)
            for _ in range(4):  # a level the place opened by itself goes first, one a press
                if how in ('escape', 'back') and page.evaluate('window.__ouroLayers.top()') != 'place':
                    page.evaluate('history.back()')
                    page.wait_for_timeout(200)
            close(page, size, how)
            facts[place] = {'how': how, 'shown': shown, 'chosen': covered['chosen'], 'after': page.evaluate(SNAP, room), 'inert': page.evaluate(SHOWN)['room']}
            facts[place]['focus'] = page.evaluate("document.activeElement?.closest('.chat-field') !== null")
    finally:
        evidence(tmp_path, f'place-window-{over}-{size[0]}-{shell_ui["engine"]}', {'before': before, **facts})
        page.close()
    for place, seen in facts.items():
        assert seen['shown']['place'] == place and seen['shown']['drawn'] and 'place' in seen['shown']['layers'], (place, seen)
        assert seen['shown']['list'] and seen['shown']['room'], ('nothing outside the window can be used', place, seen)
        assert seen['chosen'] == before['chosen'], ('nothing in the list repaints', place, seen)
        assert not seen['inert'] or (size == PHONE and over == 'project'), (place, seen)
        near = {key: seen['after'][key] - before[key] for key in ('word', 'scroll')}
        assert max(map(abs, near.values())) <= 2, ('the same word stands at the same height', place, near)
        assert {**seen['after'], 'word': 0, 'scroll': 0} == {**before, 'word': 0, 'scroll': 0}, (place, seen['how'])
        assert seen['focus'] == (size == DESK), ('the message has its caret again, never under a finger', place, seen)


def test_a_key_a_menu_and_a_reload_meet_the_window_as_it_stands(shell_ui, tmp_path):
    """Tab does not wait for the motion and never walks into what is leaving; the press on × that closed a menu closed the menu;
    a page loaded anew owes no Back that does nothing."""
    page, facts = seed_page(shell_ui, *DESK), {}
    rows(page)
    at = """() => { const node = document.activeElement; return {inside: Boolean(node.closest('#place-window')), room: Boolean(node.closest('#page-chat')),
        name: node.id || node.className, moving: Boolean(document.querySelector('.place-window[data-leaving]')), free: !document.querySelector('#content').inert}; }"""
    try:
        enter(page, shell_ui, DESK, 'main')
        press_icon(page, DESK, 'files')
        page.keyboard.press('Escape')
        page.keyboard.press('Tab')
        facts['closing'] = page.evaluate(at)
        page.locator('.nav-rail [data-nav-page="files"]').click()
        page.keyboard.press('Tab')
        facts['opening'] = page.evaluate(at)
        page.wait_for_timeout(500)
        page.locator('#files-list .files-entry').first.click(button='right')
        page.locator('.files-context-menu:visible').wait_for()
        page.locator('.place-close').click()
        page.wait_for_timeout(500)
        facts['menu'] = [page.evaluate("document.documentElement.dataset.placeOpen"), page.locator('.files-context-menu:visible').count()]
        page.locator('.place-close').click()
        page.wait_for_function(CLOSED)
        press_icon(page, DESK, 'files')
        assert page.evaluate('history.state')
        page.reload()
        page.wait_for_function("() => window.__ouroLayers && document.querySelector('#chat-input')")
        page.wait_for_function("() => !history.state && !window.__ouroLayers.historyArmed()", timeout=10_000)
        page.wait_for_timeout(500)
        facts['again'] = page.evaluate(SHOWN)
    finally:
        evidence(tmp_path, f'place-meets-{shell_ui["engine"]}', facts)
        page.close()
    assert [facts['closing'][name] for name in ('inside', 'moving', 'free')] == [False, False, True], facts
    # To its Send; on a Mac WebKit's Tab goes from field to field, and none comes after the message.
    fields_only = (shell_ui['engine'], sys.platform) == ('webkit', 'darwin')
    assert facts['closing']['room'] != fields_only, facts
    assert facts['closing']['name'] != 'chat-input', ('the key went on from the message, which had the focus', facts)
    assert [facts['opening'][name] for name in ('inside', 'free')] == [True, False], facts
    assert facts['menu'] == ['files', 0], facts
    assert facts['again']['layers'] == [], facts


def test_a_press_outside_only_closes(shell_ui, tmp_path):
    """Not the second click of a double one, whose first opened the window under it; and what lies under the veil hears nothing."""
    page = seed_page(shell_ui, *DESK)
    rows(page)
    try:
        enter(page, shell_ui, DESK, 'main')
        icon = page.locator('.nav-rail [data-nav-page="files"]')
        box = icon.bounding_box()
        icon.dblclick()
        page.wait_for_timeout(400)
        double = page.evaluate(SHOWN)
        page.mouse.click(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
        page.wait_for_function(CLOSED)
        page.wait_for_timeout(300)
        after = page.evaluate(SHOWN)
    finally:
        page.close()
    assert double['place'] == 'files', double
    assert after['place'] == '' and after['layers'] == [], ('the icon under the veil opened nothing', after)


# The motion held still at its two ends and let go, with a key pressed in its middle; what of the room is written meanwhile.
TURN = """(place) => {
    const box = document.getElementById('place-window'), paper = document.querySelector('.place-window:not(#place-window)'), veil = document.getElementById('place-scrim');
    const facts = window.__turn = {writes: 0, sizes: [], finished: []};
    const failed = (error) => { facts.error = String(error); };
    const visible = () => getComputedStyle(paper).visibility === 'visible' && Number(getComputedStyle(paper).opacity) > 0;
    const tracks = () => [paper, box, veil].flatMap((node) => node.getAnimations());
    const round = (node) => { const b = node.getBoundingClientRect(); return [b.left, b.top, b.width, b.height].map(Math.round); };
    const room = new MutationObserver((all) => { facts.writes += all.length; });
    room.observe(document.getElementById('content'), {attributes: true, attributeFilter: ['inert', 'data-still']});
    window.addEventListener('ouro:page-shown', () => requestAnimationFrame(() => {
        const moving = tracks(), times = () => moving.map((one) => one.currentTime);
        const at = (time) => { moving.forEach((one) => { one.currentTime = time; }); return {paper: round(paper), page: getComputedStyle(box).opacity, veil: getComputedStyle(veil).opacity}; };
        moving.forEach((one) => one.pause());
        Object.assign(facts, {moving: moving.length, box: round(box), start: at(0), middle: at(170), end: at(340)});
        at(170);
        moving.forEach((one) => { one.updatePlaybackRate(0.1); one.play(); });  // the key comes on the way on a slow computer too
        Promise.all(moving.map((one) => one.ready)).then(() => requestAnimationFrame(() => {
            // The whole return can fit between frames. See the turn at the write and each end before move() cancels the tracks.
            const leaving = () => box.hasAttribute('data-leaving'), since = document.timeline.currentTime;
            new MutationObserver((_, watch) => {
                if (leaving()) {
                    const now = tracks();
                    facts.same = now.length === moving.length && moving.every((one, i) => one === now[i]);
                    facts.turn = times();
                    facts.visible = visible();
                    facts.width = round(paper)[2];
                } else {
                    watch.disconnect();
                    facts.closed = true;
                }
            }).observe(box, {attributes: true, attributeFilter: ['data-leaving']});
            moving.forEach((one, i) => one.finished.then(() => {
                facts.finished[i] = {rate: one.playbackRate, time: one.currentTime, took: document.timeline.currentTime - since,
                    drawn: leaving() && paper.classList.contains('open') && visible()};
                if (one.effect.target === paper) facts.returned = round(paper);
            }).catch(failed));
            facts.key = times();
            window.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}));
            requestAnimationFrame(function step() {
                if (facts.closed) {
                    room.disconnect();
                    facts.left = tracks().length;
                    return;
                }
                if (leaving()) facts.sizes.push(round(paper)[2]);
                requestAnimationFrame(step);
            });
        })).catch(failed);
    }), {once: true});
    const icon = document.querySelector(`.nav-rail [data-nav-page="${place}"]`);
    icon.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true}));
    icon.click();
}"""


@pytest.mark.parametrize('place', ['files', 'widgets'])  # Widgets opens wider than the rest: its paper grows to that width too
def test_it_grows_out_of_its_icon_and_a_key_on_the_way_turns_it_round(shell_ui, tmp_path, place):
    from playwright.sync_api import Error, TimeoutError

    page = seed_page(shell_ui, *DESK)
    rows(page)
    facts = {}
    try:
        room = enter(page, shell_ui, DESK, 'main')
        before = page.evaluate(SNAP, room)
        icon = page.locator(f'.nav-rail [data-nav-page="{place}"]').bounding_box()
        facts['icon'] = [round(icon[key]) for key in ('x', 'y', 'width', 'height')]
        page.evaluate(TURN, place)
        try:
            result = page.wait_for_function('() => { const t = window.__turn; return (t.left != null || t.error) && t; }')
        except TimeoutError:
            try:
                facts.update(page.wait_for_function('() => window.__turn', polling=100, timeout=1_000).json_value())
            except Error as error:
                facts['read_error'] = str(error)
            raise
        facts.update(result.json_value())
        assert 'error' not in facts, facts
        page.wait_for_function(CLOSED)
        page.wait_for_timeout(200)
        after = page.evaluate(SNAP, room)
        caret = page.evaluate("document.activeElement?.closest('.chat-field') !== null")
    finally:
        facts['page_errors'] = shell_ui['errors'].report()
        evidence(tmp_path, f'place-window-turned-{place}-{shell_ui["engine"]}', facts)
        page.close()
    assert facts['moving'] == 3, facts
    assert all(abs(a - b) <= 1 for a, b in zip(facts['start']['paper'], facts['icon'])), ('from the very icon', facts)
    assert facts['end']['paper'] == facts['box'], ('to the window', facts)
    assert (facts['start']['page'], facts['end']['page'], facts['start']['veil'], facts['end']['veil']) == ('0', '1', '0', '1'), facts
    assert all(0 < time < 340 for time in facts['key'] + facts['turn']), ('the key came on the way', facts)
    assert facts['same'] and facts['turn'] == pytest.approx(facts['key'], abs=2), ('the same motion turns where it was', facts)
    assert len(facts['finished']) == 3 and all(facts['finished']), facts
    for time, end in zip(facts['key'], facts['finished']):
        # At -1 the way back takes at least the remaining distance in ms (allow for clock rounding), even with no frames sampled.
        assert end['drawn'] and end['rate'] == -1 and abs(end['time']) <= 0.001 and end['took'] >= time - 2, ('all the way back', facts)
    assert facts['returned'] == facts['start']['paper'], ('back into the icon', facts)
    assert facts['visible'] and facts['width'] > facts['returned'][2], ('the window shrank', facts)
    assert facts['sizes'] == sorted(facts['sizes'], reverse=True), ('from where it was it only shrinks', facts)
    assert facts['left'] == 0 and facts['writes'] == 0, ('nothing is left of it, and the room was never written', facts)
    assert after == before and caret, ('everything as it was', before, after)


@pytest.mark.parametrize('size', [DESK, PHONE], ids=['computer', 'phone'])
def test_a_place_leads_on_in_its_window_and_a_conversation_closes_it_with_a_way_back(shell_ui, tmp_path, size):
    page = seed_page(shell_ui, *size)
    rows(page)
    facts = {}
    try:
        enter(page, shell_ui, size, 'main')
        press_icon(page, size, 'settings')
        if size == PHONE:
            while page.evaluate('window.__ouroLayers.top()') != 'place':
                page.evaluate('history.back()')
                page.wait_for_timeout(200)
        page.locator('#page-settings [data-settings-open="page:circles"]').first.click()
        page.wait_for_function("() => document.documentElement.dataset.placeOpen === 'circles'")
        facts['circles'] = page.evaluate(SHOWN)['layers']
        page.locator('#page-circles [data-shell-back]').click()
        page.wait_for_function("() => document.documentElement.dataset.placeOpen === 'settings'")
        facts['settings'] = page.evaluate(SHOWN)['layers']
        page.evaluate("(project) => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project}}))",
                      page.evaluate("() => ({id: document.querySelector('#nav-projects-list [data-nav-project-id]').dataset.navProjectId, name: 'A project'})"))
        page.wait_for_function("() => window.__ouroLayers.top() === 'project' && !document.documentElement.dataset.placeOpen")
        page.wait_for_function(CLOSED)
        back = page.locator('.project-panel-bar [data-shell-back]')
        facts['back'] = back.get_attribute('title')
        back.click()
        page.wait_for_function("() => document.documentElement.dataset.placeOpen === 'settings'")
        page.wait_for_timeout(300)
        facts['returned'] = [page.evaluate(SHOWN)['layers'], page.evaluate("document.body.classList.contains('project-panel-open')")]
    finally:
        evidence(tmp_path, f'place-window-leads-{size[0]}-{shell_ui["engine"]}', facts)
        page.close()
    assert [layer for layer in facts['circles'] if layer == 'place' or layer.startswith('page-return')] == ['place', facts['circles'][-1]], facts
    assert not any(layer.startswith('page-return') for layer in facts['settings']), facts
    assert 'Settings' in facts['back'], json.dumps(facts)
    assert 'place' in facts['returned'][0] and facts['returned'][1] is False, ('the place is back over the room it lay over', facts)


@pytest.mark.parametrize('over', ROOMS)
@pytest.mark.parametrize('size', [DESK, PHONE], ids=['computer', 'phone'])
def test_new_words_under_an_open_place_are_read_once_when_it_has_gone(shell_ui, tmp_path, size, over):
    """The read cursor both rooms share with the server: nothing moves it while a place lies over them."""
    page, sync = open_app(shell_ui, *size, snapshot(main_revision=0))
    project = PROJECTS[0]['id']
    news = snapshot(unread=(project,), main_revision=0) if over == 'project' else snapshot(main_revision=1)
    reads, facts = [], {}
    held = {'main_seen_revision': 0, 'project_seen_revision': {}}

    def cursors(route):  # kept as the server keeps them, or a read answered with an old cursor would be written again
        asked = route.request.post_data_json if route.request.method == 'POST' else None
        if asked:
            reads.append(asked)
            held['project_seen_revision'].update(asked.get('project_seen_revision') or {})
            held['main_seen_revision'] = asked.get('main_seen_revision', held['main_seen_revision'])
        route.fulfill(json=held)
    page.route('**/api/ui/preferences', cursors)
    try:
        if over == 'project':
            open_project(page)
            page.wait_for_timeout(500)
        press_icon(page, size, 'files', ROOMS[over])
        sync(news)
        page.wait_for_timeout(900)  # a read offered now would have been written by here
        facts['under the place'] = list(reads)
        page.locator('.place-close').click()
        page.wait_for_function(CLOSED)
        page.wait_for_timeout(1500)
        facts['closed'] = list(reads)
    finally:
        evidence(tmp_path, f'place-window-reads-{over}-{size[0]}-{shell_ui["engine"]}', facts)
        page.close()
    assert facts['under the place'] == [], facts
    assert facts['closed'] == [{'project_seen_revision': {project: 3}} if over == 'project' else {'main_seen_revision': 1}], facts
