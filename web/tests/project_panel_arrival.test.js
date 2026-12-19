// Real shell ownership with a controllable clock and transition end.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createShellMotion } from '../modules/shell_motion.js';

function shell(t) {
    let now = 0, seq = 0;
    const frames = new Map(), classes = new Set(), opened = [], listeners = new Map();
    const panel = {
        hidden: false,
        classList: { contains: (name) => classes.has(name), add(name) { classes.add(name); opened.push(now); } },
        addEventListener: (kind, fn) => listeners.set(kind, fn),
        removeEventListener: (kind, fn) => { if (listeners.get(kind) === fn) listeners.delete(kind); },
    };
    const win = {
        performance: { now: () => now },
        requestAnimationFrame(fn) { frames.set(++seq, fn); return seq; },
        cancelAnimationFrame: (id) => frames.delete(id),
        getComputedStyle: () => ({ transitionProperty: 'transform', transitionDuration: '340ms' }),
        // This fixture sends the shell's real transitionend; its fallback must not be needed.
        setTimeout: () => ++seq, clearTimeout() {},
    };
    const motion = createShellMotion({ doc: {}, win, isStack: () => false });
    t.after(() => motion.destroy());
    return { motion, panel, opened,
        frame() {
            now += 16;
            for (const id of [...frames.keys()]) {
                const run = frames.get(id);
                frames.delete(id);
                run?.(now);
            }
        },
        end: () => listeners.get('transitionend')?.({ target: panel, propertyName: 'transform' }),
    };
}

for (const saved of [true, false]) {
    test(`docked Project with ${saved ? 'saved words' : 'a held read'} is exposed only after its own arrival`, async t => {
        const s = shell(t);
        const arrived = s.motion.arrivePanel(s.panel, 'one', () => saved);
        let offers = 0;
        s.motion.afterExposure([arrived], () => { offers += 1; });
        assert.equal(s.motion.panelExposed(s.panel), false, 'mounted behind the edge looks unread');
        for (let i = 0; i < 19 && !s.opened.length; i += 1) s.frame();
        assert.equal(s.opened[0], saved ? 16 : 304, 'saved words set off at once; a held read waits 300 ms');
        assert.equal(s.motion.panelExposed(s.panel), false, '`open` means moving, not arrived');
        assert.equal(offers, 0);
        s.end();
        await arrived;
        await Promise.resolve();
        assert.equal(s.motion.panelExposed(s.panel), true);
        s.frame();
        assert.equal(offers, 0, 'the first frame after arrival is not a completed paint');
        s.frame();
        assert.equal(offers, 1, 'arrival itself reoffers the read');
    });
}

test('a replaced wait makes no old offer and a room selected mid-slide joins the existing entrance', async t => {
    const s = shell(t);
    const offers = [];
    const first = s.motion.arrivePanel(s.panel, 'one', () => true);
    s.motion.afterExposure([first], () => offers.push('one'));
    const current = s.motion.arrivePanel(s.panel, 'two', () => false);
    s.motion.afterExposure([current], () => offers.push('two'));
    await first;
    s.frame();
    assert.deepEqual(s.opened, [], 'the cancelled first room cannot start the second room’s slide');
    for (let i = 0; i < 19 && !s.opened.length; i += 1) s.frame();
    assert.deepEqual(s.opened, [304]);
    const next = s.motion.arrivePanel(s.panel, 'three', () => true);
    assert.equal(next, current, 'a room replaces content, not the already-running panel motion');
    s.motion.afterExposure([next], () => offers.push('three'));
    assert.equal(s.motion.panelExposed(s.panel), false);
    assert.deepEqual(offers, []);
    s.end();
    await next;
    await Promise.resolve();
    s.frame(); s.frame();
    assert.deepEqual(offers, ['three'], 'only the current room gets the release');
});
