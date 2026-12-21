// What lies over the rooms (shell_motion.js `coversReading`: a finger on the drawer, the open drawer, the card's own
// settle, a blocking surface) and the read offered once it lifts, with a frame clock and the card's real transition end.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createShellMotion } from '../modules/shell_motion.js';

function shell(t) {
    let seq = 0;
    const frames = new Map(), observers = [], modals = [], offers = [], listeners = new Map();
    const drawer = new Set(), seen = { looks: 0 };
    const content = {
        addEventListener: (kind, fn) => listeners.set(kind, fn),
        removeEventListener: (kind, fn) => { if (listeners.get(kind) === fn) listeners.delete(kind); },
    };
    class Watch {
        constructor(fn) { this.fn = fn; this.targets = []; this.gone = false; observers.push(this); }
        observe(target, options) { this.targets.push(options); }
        disconnect() { this.gone = true; }
    }
    const win = {
        requestAnimationFrame(fn) { frames.set(++seq, fn); return seq; },
        cancelAnimationFrame: (id) => frames.delete(id),
        getComputedStyle: () => ({ transitionProperty: 'transform', transitionDuration: '300ms', transitionDelay: '0s' }),
        // The card's transition end is sent here; its fallback must not be needed.
        setTimeout: () => ++seq, clearTimeout() {},
        MutationObserver: Watch,
    };
    const doc = { body: { classList: { contains: (name) => drawer.has(name) } }, documentElement: {} };
    const motion = createShellMotion({ doc, win, content, isStack: () => true,
        modals: () => { seen.looks += 1; return modals; }, offerRead: () => offers.push('read') });
    t.after(() => motion.destroy());
    const settle = async () => { for (let i = 0; i < 6; i += 1) await Promise.resolve(); };
    return { motion, offers, drawer, observers, modals, looks: () => seen.looks,
        async frame(count = 1) {
            for (let n = 0; n < count; n += 1) {
                await settle();
                for (const id of [...frames.keys()]) {
                    const run = frames.get(id);
                    frames.delete(id);
                    run?.();
                }
                await settle();
            }
        },
        end: () => listeners.get('transitionend')?.({ target: content, propertyName: 'transform', type: 'transitionend' }),
        mutate: () => observers.filter((watch) => !watch.gone).forEach((watch) => watch.fn([])),
    };
}

test('a finger on the drawer covers the room until its spring back has settled home, then offers its read once', async t => {
    const s = shell(t);
    assert.equal(s.motion.coversReading(), false, 'nothing over the room');
    s.motion.hold(true);
    assert.equal(s.motion.coversReading(), true, 'the finger pushes the room aside before any commit');
    s.motion.hold(false);  // let go where it started: closed
    assert.equal(s.motion.coversReading(), true, 'the card is still on its way home');
    await s.frame(3);
    assert.deepEqual(s.offers, [], 'no read before the card is home');
    s.end();
    await s.frame();
    assert.equal(s.motion.coversReading(), false, 'home');
    assert.deepEqual(s.offers, [], 'the first frame after the settle is not a completed paint');
    await s.frame();
    assert.deepEqual(s.offers, ['read'], 'the room it uncovered is offered its read again');
    await s.frame(4);
    assert.deepEqual(s.offers, ['read'], 'once');
});

test('a commit is the navigation\'s: the finger offers nothing itself, and a drawer left open still covers', async t => {
    const s = shell(t);
    s.motion.hold(true);
    s.drawer.add('nav-drawer-open');  // released open: the navigation's sync paints the drawer
    s.motion.settled();
    s.motion.hold(false);
    s.end();
    await s.frame(3);
    assert.equal(s.motion.coversReading(), true, 'the open drawer covers the room');
    s.motion.hold(true);
    s.motion.hold(false);  // the open drawer taken back and let go where it was
    await s.frame(3);
    assert.deepEqual(s.offers, []);
    s.motion.hold(true);
    s.drawer.delete('nav-drawer-open');  // released closed: the sync waits for the card and offers the read
    s.motion.afterExposure([s.motion.settled()]);
    s.motion.hold(false);
    await s.frame(3);
    assert.deepEqual(s.offers, [], 'the card is still coming home');
    s.end();
    await s.frame(4);
    assert.deepEqual(s.offers, ['read'], 'one read, the sync\'s');
});

test('a release joins an offer still pending: what that offer waits for is not spent early', async t => {
    const s = shell(t);
    let arrive;
    s.motion.afterExposure([new Promise((resolve) => { arrive = resolve; })]);  // a Project still arriving or leaving
    s.motion.hold(true);
    s.motion.hold(false);
    s.end();
    await s.frame(3);
    assert.deepEqual(s.offers, [], 'the card is home, the panel not yet');
    arrive();
    await s.frame(2);
    assert.deepEqual(s.offers, ['read']);
    await s.frame(3);
    assert.deepEqual(s.offers, ['read'], 'one offer for both');
});

test('a blocking surface covers every room; once the last one is gone the read it withheld is offered again, once', async t => {
    const s = shell(t);
    assert.equal(s.motion.coversReading(), false);
    assert.equal(s.observers.length, 1, 'one watch, from the first reading moment');
    assert.deepEqual(s.observers[0].targets, [{ subtree: true, attributes: true, attributeFilter: ['open', 'aria-modal', 'hidden'] },
        { childList: true }], 'what makes or conceals a surface, and the portals mounted on <body>');
    assert.equal(s.motion.coversReading(), false);
    assert.equal(s.motion.coversReading(), false);
    assert.equal(s.looks(), 1, 'none is not looked up again until something that makes one changes: a scroll\'s frames ask');
    s.modals.push('a modal dialog');
    s.mutate();  // its `open`
    assert.equal(s.motion.coversReading(), true, 'its top layer makes the page inert without an inert attribute');
    assert.equal(s.motion.coversReading(), true);
    assert.equal(s.looks(), 3, 'one that is up is looked at every time');
    s.modals.splice(0, 1, 'its confirmation');  // the sheet asks a confirmation over itself
    s.mutate();
    await s.frame(3);
    assert.deepEqual(s.offers, [], 'still blocked');
    s.modals.length = 0;
    s.mutate();
    assert.equal(s.motion.coversReading(), false);
    await s.frame(2);
    assert.deepEqual(s.offers, ['read']);
    s.mutate();
    await s.frame(3);
    assert.deepEqual(s.offers, ['read'], 'once');
    s.modals.push('a dialog opened and closed between reading moments');
    s.mutate();
    s.modals.length = 0;
    s.mutate();
    await s.frame(3);
    assert.deepEqual(s.offers, ['read'], 'it withheld nothing');
    assert.equal(s.observers.length, 1, 'the same watch');
});

test('destroy lets go of a finger and of the watch', async t => {
    const s = shell(t);
    s.modals.push('a modal dialog');
    s.motion.coversReading();
    s.motion.hold(true);
    s.motion.destroy();
    assert.equal(s.observers[0].gone, true);
    s.modals.length = 0;
    assert.equal(s.motion.coversReading(), false, 'no finger outlives the shell');
    assert.equal(s.observers.length, 1, 'nor a new watch');
    s.motion.hold(false);
    s.mutate();
    await s.frame(3);
    assert.deepEqual(s.offers, []);
});
