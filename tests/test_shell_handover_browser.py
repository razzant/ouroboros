"""A place picked in the phone drawer: Main's words fade under a cover (owner 20.10, 4A; room-build lane R4, P4a).

Animating the opacity of Main's page restyles every row of a long history in WebKit (R4: ~190 ms leaving Main for a
Project, ~335 ms arriving from Settings, at 34 k elements), so shell_motion.js fades Main's words under a cover of the
room's own background inside it and Main's own opacity never moves. A room that lies over Main (the Project panel, a
page leaving over it) fades by its own opacity: the room under it must show through. No cover is left once the beat
is over, and under reduced motion (no beat, only the arriving room's short fade) the cover lifts and goes the same way.
Uses the static-server fixture; never starts the runtime or reads live data."""
from __future__ import annotations

import json

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests.test_design_system_gate_browser import rest, save_evidence, seed_page, settle

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

# A place picked in the drawer, read from the engine's own animations: a runner that drops frames joins several into
# one sample, and the cover's 100 ms rise can fall between two of them (the toast glide had the same lesson, #4656).
# The beat starts in the task that closes the drawer, so when the body loses `nav-drawer-open` every fade it runs
# already exists: what fades Main, its cover and the other room is read there (time, delay, curve, keyframes). The
# fades are then held at times of the beat's own and the opacities read with no clock in between, let run, and must
# finish. Main's own opacity is still read every frame, and when the cover goes it says whether its beat was over.
BEAT = """([other, times]) => { window.__beat = new Promise((resolve) => {
    const main = document.getElementById('page-chat'), frames = [];
    let live = true;
    const watch = () => { frames.push(getComputedStyle(main).opacity); if (live) requestAnimationFrame(watch); };
    requestAnimationFrame(watch);
    const fades = (el) => (el ? el.getAnimations().filter((a) => a.effect?.getKeyframes().some((k) => 'opacity' in k)) : []);
    const describe = (a) => { const t = a.effect.getTiming();
        return { duration: t.duration, delay: t.delay, easing: t.easing, fill: t.fill, state: a.playState, rate: a.playbackRate,
            keyframes: a.effect.getKeyframes().map((k) => Number(k.opacity)) }; };
    window.__coverGone = null;
    const closed = new MutationObserver(async () => {
        if (document.body.classList.contains('nav-drawer-open')) return;
        closed.disconnect();
        const cover = main.querySelector(':scope > .shell-cover'), room = document.querySelector(other);
        const runs = { main: fades(main), cover: fades(cover), other: fades(room) };
        const motion = Object.fromEntries(Object.entries(runs).map(([name, list]) => [name, list.map(describe)]));
        const beat = [...runs.cover, ...runs.other], held = [];
        let over = false;
        Promise.all(beat.map((a) => a.finished)).then(() => { over = true; }, () => {});
        if (cover) new MutationObserver((records, gone) => {
            if (cover.isConnected) return;
            gone.disconnect();
            window.__coverGone = { beatOver: over };
        }).observe(main, { childList: true });
        beat.forEach((a) => a.pause());
        for (const at of times) {
            beat.forEach((a) => { a.currentTime = at; });
            held.push({ at, main: getComputedStyle(main).opacity, cover: cover ? Number(getComputedStyle(cover).opacity) : null,
                other: room ? Number(getComputedStyle(room).opacity) : null, covering: Boolean(cover?.isConnected) });
        }
        beat.forEach((a) => { a.currentTime = 0; a.play(); });
        const ended = await Promise.race([Promise.all(beat.map((a) => a.finished.then(() => 'finished', () => 'cancelled'))),
            new Promise((done) => setTimeout(() => done(['still running after 3 s']), 3000))]);
        live = false;
        resolve({ motion, held, ended, frames });
    });
    closed.observe(document.body, { attributes: true, attributeFilter: ['class'] });
}); }"""
COVERS = "document.querySelectorAll('.shell-cover').length"
# The beat shell_motion.js plays (MOTION; owner 20.10, 4A): the leaving room's words fade out at once over 100 ms on
# ease-in; 60 ms in, the arriving room fades in over 220 ms on ease. Reduced motion: only the arriving room's fade.
OUT = {'duration': 100, 'delay': 0, 'easing': 'ease-in', 'fill': 'forwards'}
IN = {'duration': 220, 'delay': 60, 'easing': 'ease', 'fill': 'both'}
REDUCED_IN = {'duration': 160, 'delay': 0, 'easing': 'ease-out', 'fill': 'backwards'}
TIMES = [0, 25, 50, 75, 100, 150, 200, 250, 280]


def bezier(x1, y1, x2, y2):
    """A CSS cubic-bezier as a function of the time fraction, to say where a fade held at a time must stand."""
    def at(x):
        lo, hi = 0.0, 1.0
        for _ in range(50):
            t = (lo + hi) / 2
            lo, hi = (t, hi) if 3 * (1 - t) ** 2 * t * x1 + 3 * (1 - t) * t * t * x2 + t ** 3 < x else (lo, t)
        t = (lo + hi) / 2
        return 3 * (1 - t) ** 2 * t * y1 + 3 * (1 - t) * t * t * y2 + t ** 3
    return at


CURVES = {'ease-in': bezier(0.42, 0, 1, 1), 'ease': bezier(0.25, 0.1, 0.25, 1), 'ease-out': bezier(0, 0, 0.58, 1)}


def one_fade(beat, name, timing, keyframes):
    """The one opacity fade the engine runs on `name`, on its published time, curve and keyframes."""
    runs = beat['motion'][name]
    assert len(runs) == 1, (f'one opacity fade on {name}', beat['motion'])
    run = runs[0]
    assert {key: run[key] for key in timing} == timing and run['keyframes'] == keyframes, (f'{name} on its beat', run, timing)
    # Read before the test holds it: the test's own play() below would start a fade the product left paused or sped up.
    assert (run['state'], run['rate']) == ('running', 1), (f'{name} runs by itself at its own pace', run)
    return run


def on_its_curve(beat, name, run):
    """Held at each time of the beat, `name` shows the opacity its fade stands at there."""
    first, last = run['keyframes']
    for held in beat['held']:
        x = min(max((held['at'] - run['delay']) / run['duration'], 0), 1)
        want = first + (last - first) * CURVES[run['easing']](x)
        assert held[name] is not None and abs(held[name] - want) <= 0.02, (f'held, {name} stands on its curve', held, want, run)


@pytest.fixture(params=['webkit', 'chromium'])
def handover_ui(request, monkeypatch):
    monkeypatch.setenv('OUROBOROS_UI_BROWSER_ENGINE', request.param)
    ui = request.getfixturevalue('subscription_ui')
    ui['engine'] = request.param
    return ui


def open_drawer(page, room):
    """The ☰ of the room on screen (a Project room covers Main's own)."""
    page.locator(f'{room} [data-mobile-nav-toggle]:visible').first.click()
    page.wait_for_function("() => window.__ouroLayers.top() === 'drawer'")
    page.wait_for_timeout(250)


def go(page, row):
    page.locator(row).first.click()
    rest(page)


def pick(page, row, other):
    """Tap a drawer row and read the beat it starts from the engine; once the shell rests, how its cover went."""
    page.evaluate(BEAT, [other, TIMES])
    page.locator(row).first.click()
    beat = page.evaluate('window.__beat')
    rest(page)
    beat['cover_gone'] = page.evaluate('window.__coverGone')
    beat['covers_after'] = page.evaluate(COVERS)
    return beat


def main_never_moves(beat):
    return not beat['motion']['main'] and {held['main'] for held in beat['held']} | set(beat['frames']) == {'1'}


def test_main_s_words_fade_under_a_cover_and_the_rooms_over_it_fade_themselves(handover_ui, tmp_path):
    page = seed_page(handover_ui, 390, 844)
    facts = {'engine': handover_ui['engine']}
    try:
        page.goto(handover_ui['url'] + '/')
        page.wait_for_selector('#chat-input', state='attached')
        page.wait_for_selector('#nav-projects-list [data-project-id]', state='attached')
        settle(page)
        open_drawer(page, '#page-chat')
        facts['to_project'] = pick(page, '#nav-projects-list [data-project-id]', '#project-panel')
        open_drawer(page, '#project-panel')
        go(page, '#primary-sidebar [data-nav-page="settings"]')
        open_drawer(page, '#page-settings')
        facts['to_main'] = pick(page, '#primary-sidebar [data-nav-page="chat"]', '#page-settings')
    finally:
        save_evidence(tmp_path, f'shell-cover-{handover_ui["engine"]}', facts)
        print(json.dumps(facts))
        page.close()
    for step in ('to_project', 'to_main'):
        assert main_never_moves(facts[step]), (f"{step}: Main's own opacity never moves", facts)
    leaving = facts['to_project']
    # Leaving, the cover rises over Main's words at once and holds there while the Project room, lying over Main, fades
    # in by its own opacity.
    on_its_curve(leaving, 'cover', one_fade(leaving, 'cover', OUT, [0, 1]))
    on_its_curve(leaving, 'other', one_fade(leaving, 'other', IN, [0, 1]))
    assert leaving['held'][0]['cover'] < 0.05 and all(held['cover'] > 0.99 for held in leaving['held'] if held['at'] >= 100), \
        ("leaving, the cover rises over Main's words", facts)
    arriving = facts['to_main']
    # Arriving, the room that lay over Main fades out by its own opacity and the cover lifts off Main's words.
    on_its_curve(arriving, 'other', one_fade(arriving, 'other', OUT, [1, 0]))
    on_its_curve(arriving, 'cover', one_fade(arriving, 'cover', IN, [1, 0]))
    assert arriving['held'][0]['cover'] > 0.99 and arriving['held'][-1]['cover'] < 0.01, \
        ("arriving, the cover lifts off Main's words", facts)
    for step in ('to_project', 'to_main'):
        beat = facts[step]
        assert all(held['covering'] for held in beat['held']), (f'{step}: the cover lies in Main through the beat', facts)
        assert beat['ended'] == ['finished', 'finished'], (f'{step}: the beat runs to its end', facts)
        assert beat['cover_gone'] == {'beatOver': True} and beat['covers_after'] == 0, \
            (f'{step}: the beat takes its cover away, not before it is over', facts)


def test_with_reduced_motion_main_picked_in_the_drawer_is_uncovered_and_its_cover_goes(handover_ui, tmp_path):
    page = seed_page(handover_ui, 390, 844)
    page.emulate_media(reduced_motion='reduce')
    facts = {'engine': handover_ui['engine']}
    try:
        page.goto(handover_ui['url'] + '/')
        page.wait_for_selector('#chat-input', state='attached')
        settle(page)
        open_drawer(page, '#page-chat')
        go(page, '#primary-sidebar [data-nav-page="settings"]')
        open_drawer(page, '#page-settings')
        facts['to_main'] = pick(page, '#primary-sidebar [data-nav-page="chat"]', '#page-settings')
        page.wait_for_timeout(300)
        facts['covers'] = page.evaluate(COVERS)
    finally:
        save_evidence(tmp_path, f'shell-cover-reduced-{handover_ui["engine"]}', facts)
        print(json.dumps(facts))
        page.close()
    beat = facts['to_main']
    # No beat with reduced motion, by the engine's own answer: the room that leaves does not fade; only the arriving
    # room's short fade runs, and it lifts a cover off Main.
    assert not beat['motion']['other'], ('no fade of the leaving room with reduced motion', facts)
    on_its_curve(beat, 'cover', one_fade(beat, 'cover', REDUCED_IN, [1, 0]))
    assert beat['held'][0]['cover'] > 0.99, ('the short fade lifts a cover off Main', facts)
    assert beat['ended'] == ['finished'] and beat['cover_gone'] == {'beatOver': True}, ('the fade runs to its end', facts)
    assert beat['covers_after'] == 0 and facts['covers'] == 0, ('then the cover goes: Main is seen', facts)
    assert main_never_moves(beat), ("Main's own opacity never moves", facts)
