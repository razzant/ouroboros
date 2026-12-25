// Card frames (card_frames.js): an app runs in an opaque frame built from its text — sandbox allow-scripts only, a
// policy with no network, the host's head first — and talks only through a nonce-bound bridge whose submit fills the
// owner's draft. Frames in a message follow the inline size policy: 120 px up to 70 % of the viewport, Expand beyond.
import assert from 'node:assert/strict';
import test from 'node:test';

import {
    CARD_APP_CSP, CARD_APP_SANDBOX, CARD_STATE_MAX_BYTES, INLINE_FRAME_FLOOR, cardAppSrcdoc, cardSubmitLine,
    cardThemeTokens, cardThemeValues, createCardAppBridge, createInlineFit, inlineFrameHeight, mountCardApp,
} from '../modules/card_frames.js';
import { WIDGET_FRAME_MAX_HEIGHT } from '../modules/widget_module.js';
import { applyPayload, currentPayload } from '../modules/i18n.js';
import { installCardDom } from './helpers/card_dom.js';

const THEME = { name: 'light', css: ':root { color-scheme: light; }' };

test('the app document puts the host head first: the no-network policy, the theme, the bridge, then the app', () => {
    const doc = cardAppSrcdoc('<!doctype html><html><head><script>go()</script></head><body>App</body></html>',
        { nonce: 'n-1', theme: THEME, saved: '{"note":"</script><b>"}' });
    assert.equal(CARD_APP_SANDBOX, 'allow-scripts');
    assert.equal(CARD_APP_CSP, "default-src 'none'; script-src 'unsafe-inline' blob: data:; style-src 'unsafe-inline'; img-src data: blob:; media-src data: blob:; font-src data:");
    assert.doesNotMatch(CARD_APP_CSP, /connect-src|https?:|'self'/, 'no network and no origin at all');
    const head = doc.slice(0, doc.indexOf('</head>'));
    assert.ok(head.startsWith(`<!doctype html><html data-theme="light"><head><meta http-equiv="Content-Security-Policy" content="${CARD_APP_CSP}">`));
    assert.ok(head.includes('<style id="ouro-card-theme">:root { color-scheme: light; }</style>'));
    assert.ok(head.indexOf('window.OuroborosCard') > 0, 'the bridge is in the head');
    assert.ok(doc.indexOf('go()') > doc.indexOf('</head>'), 'the app comes after the host head');
    assert.equal(head.match(/<\/script/gi).length, 1, 'saved state cannot close the bridge script');
    assert.ok(head.includes('"n-1"'));
});

test('the bridge acts only on this frame\'s messages carrying this mount\'s nonce, within its bounds', () => {
    const frame = {};
    const calls = [];
    const handle = createCardAppBridge({
        nonce: 'n-2', source: () => frame,
        resize: (h) => calls.push(['resize', h]), save: (text) => calls.push(['save', text]), submit: (v, s) => calls.push(['submit', v, s]),
        fault: (text) => calls.push(['fault', text]),
    });
    const from = (data, source = frame) => handle({ source, data });
    assert.equal(from({ type: 'ouro-card-resize', height: 300, nonce: 'n-2' }, {}), false, 'another window');
    assert.equal(from({ type: 'ouro-card-resize', height: 300, nonce: 'other' }), false, 'a foreign nonce');
    assert.equal(from({ type: 'ouro-card-resize', height: 300 }), false, 'no nonce');
    assert.equal(from({ type: 'ouro-card-resize', height: -4, nonce: 'n-2' }), false);
    assert.equal(from({ type: 'ouro-card-resize', height: 'tall', nonce: 'n-2' }), false);
    assert.equal(from({ type: 'ouro-card-resize', height: 300, nonce: 'n-2' }), true);
    assert.equal(from({ type: 'ouro-card-state', state: JSON.stringify('x'.repeat(CARD_STATE_MAX_BYTES)), nonce: 'n-2' }), false, 'over 32 KiB');
    assert.equal(from({ type: 'ouro-card-state', state: '{broken', nonce: 'n-2' }), false, 'not JSON');
    assert.equal(from({ type: 'ouro-card-state', state: '{"step":2}', nonce: 'n-2' }), true);
    assert.equal(from({ type: 'ouro-card-submit', value: { total: 42 }, summary: 'Total 42', nonce: 'n-2' }), true);
    assert.equal(from({ type: 'ouro-card-error', kind: 'error', message: 'x is not defined', nonce: 'n-2' }), true);
    assert.equal(from({ type: 'ouro-card-error', kind: 'csp', message: 'connect-src', nonce: 'n-2' }), true);
    assert.equal(from({ type: 'ouro-card-error', kind: 'error', message: 'forged', nonce: 'n-2' }, {}), false, 'another window');
    assert.equal(from({ type: 'ouro-card-fetch', url: '/api/state', nonce: 'n-2' }), false, 'its messages, nothing else');
    assert.deepEqual(calls, [['resize', 300], ['save', '{"step":2}'], ['submit', { total: 42 }, 'Total 42'],
        ['fault', 'App error: x is not defined'], ['fault', "Blocked by the card's policy: connect-src"]]);
});

test('a submit becomes one draft line: the title, the summary and the value as compact JSON when it is small', () => {
    assert.equal(cardSubmitLine('Loan', { rate: 4.5, years: 30 }, 'Monthly payment\n 1 520'), 'From «Loan»: Monthly payment 1 520 {"rate":4.5,"years":30}');
    assert.equal(cardSubmitLine('Loan', 'Plan B', 'Plan B'), 'From «Loan»: Plan B', 'a value that repeats the summary is not said twice');
    assert.equal(cardSubmitLine('Loan', { rows: 'x'.repeat(400) }, 'Big table'), 'From «Loan»: Big table', 'a large value stays out');
    assert.equal(cardSubmitLine('Loan', null, ''), 'From «Loan»: (no summary)');
    assert.doesNotMatch(cardSubmitLine('A\nB', { a: 'line\nbreak' }, 'x'), /\n/, 'one line');
});

test('a frame in a message is at least 120 px, at most 70 % of the viewport until Expand, then the frame ceiling', () => {
    assert.equal(inlineFrameHeight(10, { viewport: 800 }), INLINE_FRAME_FLOOR);
    assert.equal(inlineFrameHeight(400, { viewport: 800 }), 400);
    assert.equal(inlineFrameHeight(2000, { viewport: 800 }), 560);
    assert.equal(inlineFrameHeight(2000, { viewport: 800, expanded: true }), 2000);
    assert.equal(inlineFrameHeight(99999, { viewport: 800, expanded: true }), WIDGET_FRAME_MAX_HEIGHT);
    assert.equal(inlineFrameHeight(Number.NaN, { viewport: 800 }), INLINE_FRAME_FLOOR);
    assert.equal(inlineFrameHeight(150, { viewport: 100 }), INLINE_FRAME_FLOOR, 'a tiny window still keeps the floor');
});

test('Expand shows only while the frame would cut its content and switches the height both ways', () => {
    const dom = installCardDom({ innerHeight: 800 });
    try {
        const host = document.createElement('div');
        const toggle = document.createElement('button');
        const fit = createInlineFit(host, toggle);
        fit.fit(300);
        assert.equal(host.style.getPropertyValue('--widget-frame-height'), '300px');
        assert.equal(toggle.hidden, true);
        fit.fit(1500);
        assert.equal(host.style.getPropertyValue('--widget-frame-height'), '560px');
        assert.equal(toggle.hidden, false);
        assert.equal(toggle.textContent, 'Expand');
        toggle.click();
        assert.equal(host.style.getPropertyValue('--widget-frame-height'), '1500px');
        assert.equal(toggle.textContent, 'Collapse');
        assert.equal(toggle.getAttribute('aria-expanded'), 'true');
        toggle.click();
        assert.equal(host.style.getPropertyValue('--widget-frame-height'), '560px');
        fit.dispose();
        toggle.click();
        assert.equal(host.style.getPropertyValue('--widget-frame-height'), '560px', 'disposed: the toggle no longer acts');
    } finally {
        dom.restore();
    }
});

test('frame refits retain the translated label and expanded dimensions', () => {
    const dom = installCardDom({ innerHeight: 800 }), prior = currentPayload();
    const host = document.createElement('div'), toggle = document.createElement('button');
    applyPayload({ language: 'ru', entries: { Expand: { text: 'Развернуть' }, Collapse: { text: 'Свернуть' } } });
    const fit = createInlineFit(host, toggle);
    try {
        fit.fit(1500);
        assert.equal(toggle.textContent, 'Развернуть');
        toggle.click();
        fit.fit(1600);
        assert.deepEqual([toggle.textContent, toggle.getAttribute('aria-expanded'), host.style.getPropertyValue('--widget-frame-height')],
            ['Свернуть', 'true', '1600px']);
    } finally { fit.dispose(); dom.restore(); applyPayload(prior); }
});

test('a host that draws its own content fades where its box cuts it; a frame host never does', () => {
    const dom = installCardDom({ innerHeight: 800 });
    try {
        const host = document.createElement('div');
        const toggle = document.createElement('button');
        const fit = createInlineFit(host, toggle, { fade: true });
        const faded = () => host.hasAttribute('data-fold-clipped');
        fit.fit(300);
        assert.equal(faded(), false, 'the content fits: nothing is cut');
        fit.fit(1500);
        assert.equal(faded(), true, 'the 70 % cap cuts it: the shared fade says more waits');
        assert.equal(toggle.hidden, false);
        toggle.click();
        assert.equal(faded(), false, 'Expand lifts the cap: nothing is cut');
        toggle.click();
        assert.equal(faded(), true, 'Collapse cuts it again');
        fit.fit(560);
        assert.equal(faded(), false, 'the content shrank to the cap: it fits again');
        fit.fit(WIDGET_FRAME_MAX_HEIGHT + 400);
        toggle.click();
        assert.equal(toggle.textContent, 'Collapse');
        assert.equal(faded(), false, 'past the ceiling the static fold gives way to a real scrollport');
        assert.equal(host.hasAttribute('data-fold-scroll'), true, 'the expanded overflow is a scrollport, not a cut');
        assert.equal(host.classList.contains('scroll-fade-y'), true, 'the live shared fade names its edges');
        toggle.click();
        assert.equal(faded(), true, 'Collapse cuts it again');
        assert.equal(host.hasAttribute('data-fold-scroll'), false, 'a collapsed box is no scrollport');
        assert.equal(host.classList.contains('scroll-fade-y'), false);
        fit.dispose();
        assert.equal(host.hasAttribute('data-fold-scroll'), false, 'dispose leaves no scrollport behind');
        const frame = document.createElement('div');
        const frameFit = createInlineFit(frame, document.createElement('button'));
        frameFit.fit(1500);
        assert.equal(frame.hasAttribute('data-fold-clipped'), false, 'an app or module frame is no body of ours: untouched');
        frameFit.fit(WIDGET_FRAME_MAX_HEIGHT + 400);
        frameFit.dispose();
        assert.equal(frame.hasAttribute('data-fold-scroll'), false, 'a frame host never becomes our scrollport');
    } finally {
        dom.restore();
    }
});

test('a folded declarative host holds only its fully hidden stops out of Tab order; Expand and dispose give them back', () => {
    const dom = installCardDom({ innerHeight: 800 });
    try {
        const host = document.createElement('div');
        const near = document.createElement('button');
        const far = document.createElement('button');
        host.append(near, far);
        host.scrollTop = 0;
        // The double has no layout: give these boxes the rects a 560 px collapsed cap shows, shifted by host.scrollTop.
        host.getBoundingClientRect = () => ({ top: 0, bottom: 560 });
        near.getBoundingClientRect = () => ({ top: 10 - host.scrollTop, bottom: 50 - host.scrollTop });
        far.getBoundingClientRect = () => ({ top: 700 - host.scrollTop, bottom: 740 - host.scrollTop });
        const toggle = document.createElement('button');
        const fit = createInlineFit(host, toggle, { fade: true, region: 'Cache health content' });
        const stopped = (el) => el.hasAttribute('data-fold-stop');
        fit.fit(1500);
        assert.equal(stopped(near), false, 'a stop the cap still shows keeps its place in Tab order');
        assert.equal(near.hasAttribute('tabindex'), false, 'its authored order is untouched');
        assert.equal(stopped(far), true, 'a stop wholly under the fold leaves sequential Tab order');
        assert.equal(far.getAttribute('tabindex'), '-1');
        toggle.click();
        assert.equal(stopped(far), false, 'Expand lifts the cap: the stop comes back');
        assert.equal(far.hasAttribute('tabindex'), false, 'in its original order, no authored tabindex invented');
        fit.fit(WIDGET_FRAME_MAX_HEIGHT + 400);
        assert.equal(host.hasAttribute('data-fold-scroll'), true, 'past the ceiling it scrolls instead of folding');
        assert.equal(stopped(far), false, 'a scrollport reaches every stop: none held');
        host.scrollTop = 650;
        toggle.click();
        assert.equal(host.scrollTop, 0, 'Collapse returns a scrolled box to its top before folding');
        assert.equal(stopped(far), true, 'Collapse folds it away again');
        assert.equal(stopped(near), false);
        fit.dispose();
        assert.equal(stopped(far), false, 'dispose releases every held stop');
        assert.equal(far.hasAttribute('tabindex'), false);
    } finally {
        dom.restore();
    }
});

test('a mounted app: an opaque frame, its state kept per card and app, its submit a draft line, never a send', () => {
    const dom = installCardDom();
    try {
        const host = document.createElement('div');
        const lines = [];
        const fitted = [];
        const fit = { fit: (h) => fitted.push(h) };
        sessionStorage.setItem('ouro_card_state:card_e:abc', '{"step":3}');
        const dispose = mountCardApp(host, { cardId: 'card_e', title: 'Quiz', sha256: 'abc', html: '<p>Hi</p>', fit, onSubmit: (line) => lines.push(line) });
        const frame = host.querySelector('iframe');
        assert.equal(frame.getAttribute('sandbox'), 'allow-scripts');
        assert.equal(frame.hasAttribute('allow'), false);
        assert.equal(frame.getAttribute('title'), 'Quiz');
        assert.match(frame.srcdoc, /let saved = "\{\\"step\\":3\}";/, 'the saved state is handed back at mount');
        const nonce = frame.srcdoc.match(/const nonce = "([^"]+)"/)[1];
        frame.contentWindow = {};
        const post = (data) => window.emit('message', { source: frame.contentWindow, data: { ...data, nonce } });
        post({ type: 'ouro-card-resize', height: 333 });
        post({ type: 'ouro-card-state', state: '{"step":4}' });
        post({ type: 'ouro-card-submit', value: 7, summary: 'Score' });
        window.emit('message', { source: {}, data: { type: 'ouro-card-submit', value: 1, summary: 'forged', nonce } });
        assert.deepEqual(fitted, [333]);
        assert.equal(sessionStorage.getItem('ouro_card_state:card_e:abc'), '{"step":4}');
        assert.deepEqual(lines, ['From «Quiz»: Score 7']);
        dispose();
        assert.equal(host.querySelector('iframe'), null);
        assert.equal(window.listeners('message'), 0, 'the bridge listener goes with the frame');
    } finally {
        dom.restore();
    }
});

test('an app that navigates its frame away is removed at its second document', () => {
    const dom = installCardDom();
    try {
        const host = document.createElement('div');
        let left = 0;
        mountCardApp(host, { cardId: 'card_n', title: 'Nav', sha256: 'n', html: '', fit: { fit() {} }, onSubmit() {}, onLeave: () => { left += 1; } });
        const frame = host.querySelector('iframe');
        frame.dispatch('load');
        assert.equal(host.querySelector('iframe'), frame, 'its own document loading is fine');
        assert.equal(left, 0);
        frame.dispatch('load');
        assert.equal(host.querySelector('iframe'), null, 'a second document: the frame is gone');
        assert.equal(left, 1);
        assert.equal(window.listeners('message'), 0);
    } finally {
        dom.restore();
    }
});

// What getComputedStyle reads, per element and theme: the room's root values, and the darker voice's own material on
// a card's host (ui.css "voice materials"); light has no voice material, so its host reads the root's values.
const MATERIALS = {
    dark: { root: { '--text-primary': '#efeff2', '--surface-tray': 'rgba(255, 255, 255, 0.045)', '--status-error-fg': '#fe9498' },
        host: { '--text-primary': '#fcf9f9', '--surface-tray': '#832336', '--status-error-fg': '#ffc2c6' } },
    light: { root: { '--text-primary': '#20232b', '--surface-tray': 'rgba(32, 35, 43, 0.03)', '--status-error-fg': '#b42332' },
        host: { '--text-primary': '#20232b', '--surface-tray': 'rgba(32, 35, 43, 0.03)', '--status-error-fg': '#b42332' } },
};
const packetValues = (css) => Object.fromEntries([...css.matchAll(/(--ouro-(?:text|tray|error)): ([^;]+);/g)].map((m) => [m[1], m[2]]));

test('an app reads the material its frame lies on: the connected host at mount and at every theme change', () => {
    const dom = installCardDom();
    const prior = Object.getOwnPropertyDescriptor(globalThis, 'ouroTheme');
    try {
        let theme = 'dark';
        const host = document.createElement('div');
        globalThis.getComputedStyle = (element) => ({
            getPropertyValue: (name) => MATERIALS[theme][element === host ? 'host' : 'root'][name] || '' });
        Object.defineProperty(globalThis, 'ouroTheme', { configurable: true, value: { get theme() { return theme; } } });
        const mount = () => mountCardApp(host, { cardId: 'card_t', title: 'Tray', sha256: 't', html: '', fit: { fit() {} }, onSubmit() {} });
        const srcdocPacket = () => packetValues(host.querySelector('iframe').srcdoc.match(/<style id="ouro-card-theme">(.*?)<\/style>/)[1]);
        // A host outside the document has no material yet: the root's values stand in.
        const detached = mount();
        assert.deepEqual(srcdocPacket(), { '--ouro-text': '#efeff2', '--ouro-tray': 'rgba(255, 255, 255, 0.045)', '--ouro-error': '#fe9498' });
        detached();
        host.isConnected = true;
        const dispose = mount();
        const frame = host.querySelector('iframe');
        assert.deepEqual(srcdocPacket(), { '--ouro-text': '#fcf9f9', '--ouro-tray': '#832336', '--ouro-error': '#ffc2c6' },
            'inside the dark voice the error ink is the voice\'s readable word on its own tray');
        const nonce = frame.srcdoc.match(/const nonce = "([^"]+)"/)[1];
        const posted = [];
        frame.contentWindow = { postMessage: (message, origin) => posted.push([message, origin]) };
        for (const next of ['light', 'dark']) {
            theme = next;
            window.emit('ouro:theme-changed');
        }
        assert.equal(host.querySelector('iframe'), frame, 'a theme change repaints the same frame');
        assert.deepEqual(posted.map(([message, origin]) => [message.type, message.nonce, origin, message.theme.name, packetValues(message.theme.css)]), [
            ['ouro-card-theme', nonce, '*', 'light', { '--ouro-text': '#20232b', '--ouro-tray': 'rgba(32, 35, 43, 0.03)', '--ouro-error': '#b42332' }],
            ['ouro-card-theme', nonce, '*', 'dark', { '--ouro-text': '#fcf9f9', '--ouro-tray': '#832336', '--ouro-error': '#ffc2c6' }],
        ]);
        dispose();
        window.emit('ouro:theme-changed');
        assert.equal(posted.length, 2, 'a disposed frame hears no theme');
        assert.equal(window.listeners('ouro:theme-changed'), 0);
        // Without a material the packet is the document root's, as before.
        assert.deepEqual(packetValues(cardThemeTokens().css), { '--ouro-text': '#efeff2', '--ouro-tray': 'rgba(255, 255, 255, 0.045)', '--ouro-error': '#fe9498' });
        // The same palette as values, for a frame that applies them itself.
        assert.deepEqual(cardThemeValues(), { name: 'dark', tokens: { '--ouro-text': '#efeff2', '--ouro-tray': 'rgba(255, 255, 255, 0.045)', '--ouro-error': '#fe9498' } });
    } finally {
        if (prior) Object.defineProperty(globalThis, 'ouroTheme', prior); else delete globalThis.ouroTheme;
        dom.restore();
    }
});
