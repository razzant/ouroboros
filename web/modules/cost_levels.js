/** Costs with its two levels (docs/DESIGN.md "Dashboard"): the month, seen first, and Full breakdown over it. costs.js
 * draws both in its one body and shows the one it is told to (`showLevel`); this module decides which, under either list
 * that shows the page (live_pages.js) and at every width alike:
 *   - the month's own door, and any door or search row that names a row of Costs, open Full breakdown;
 *   - a door that names Costs alone, or a press on its row of the list, opens the month;
 *   - Back, Escape and the host's Back close Full breakdown over the month. One that a jump opened belongs to that jump:
 *     its Back returns where the jump was made, as it does from a page of Settings.
 * Without a monthly limit the page has one level (`hasLevels`) and nothing lies over it; what a door asked for before the
 * limit was read is kept until it is. Closed and opened again, the window shows the level it was left on. */

import { initCosts } from './costs.js';
import { LIVE_LEVEL, livePageShown, partLivePage, turnedLivePage, watchLivePage } from './live_pages.js';

const NAME = 'costs';
const TITLE = 'Full breakdown';
const FIRST = 'month', OVER = 'breakdown';

/** `costs` is the page's handle, `body` its scroller; `known()` says whether the limit has been read at all. */
export function createCostLevels({ costs, body, layers = null, known = () => true }) {
    const win = globalThis.window;
    let want = FIRST;
    let top = 0;          // where the month stood as Full breakdown opened
    let opener = null;    // what opened it, where the focus returns
    let jump = null;      // the return owed by the jump that opened it
    let levels = costs.hasLevels();
    let drawing = false;
    const drawn = (node) => Boolean(node?.isConnected && node.getClientRects().length);
    const open = () => costs.hasLevels() && want === OVER;

    function layer() {
        if (!layers) return;
        // One column's Dashboard comes back as its list and holds the page undrawn: nothing lies over that list.
        if (!open() || !livePageShown(NAME) || !drawn(body)) { layers.remove(LIVE_LEVEL); return; }
        if (layers.has(LIVE_LEVEL)) return;
        layers.push({ id: LIVE_LEVEL, el: body, page: true, modal: false, focus: false, opener: null,
            before: jump && layers.has(jump) ? jump : undefined, back: { label: 'Costs' }, onClose: back });
    }
    /** The page shows the level wanted. `at` is where it then stands; unsaid, the words on screen stay where they are. */
    function draw(at) {
        drawing = true;
        try { if (costs.hasLevels() && costs.level() !== want) costs.showLevel(want); } finally { drawing = false; }
        turnedLivePage(NAME, at);
        layer();
    }
    function turn(name, from = null) {
        if (name === want) return;
        if (name === OVER) top = drawn(body) ? body.scrollTop : 0;
        want = name;
        opener = from;
        if (costs.hasLevels()) draw(name === OVER ? 0 : top);
    }
    // The keyboard reads on in the level now shown. A level is no control: it draws no ring (`data-layer-landing`).
    function stand() {
        const el = body.querySelector(`[data-costs-view="${want}"]`);
        if (!el) return;
        el.tabIndex = -1;
        el.setAttribute('data-layer-landing', '');
        el.focus({ preventScroll: true });
    }
    function openBreakdown(from = body.ownerDocument.activeElement) {
        if (!costs.hasLevels()) return;
        jump = null;
        turn(OVER, from);
        stand();
    }
    function back() {
        const to = opener;
        turn(FIRST);
        if (to !== body && drawn(to)) to.focus({ preventScroll: true }); else stand();
    }

    partLivePage(NAME, {
        door(row) {
            if (!row) { top = 0; turn(FIRST); return; }
            // The limit was read and there is none: no wish is kept, so a limit set later opens the month.
            if (!costs.hasLevels() && known()) return;
            const owed = layers?.returnPage?.();
            jump = String(owed?.destination || '').split(':')[1] === NAME ? owed.id : null;
            turn(OVER);
        },
        title: () => (open() ? TITLE : ''),
        bare: () => costs.hasLevels() && want === FIRST,
        capture() {
            const was = [want, top, opener, jump];
            return () => { [want, top, opener, jump] = was; draw(); };
        },
    });
    const off = watchLivePage(NAME, null, { shown: layer, hidden: layer });
    // The limit was read, set or removed: the page has two levels now, or one.
    const onLevel = () => {
        if (drawing) return;
        const two = costs.hasLevels(), came = two && !levels;
        levels = two;
        draw(came && want === FIRST ? 0 : undefined);
    };
    win.addEventListener('ouro:costs-level', onLevel);
    draw();
    return { openBreakdown, dispose() {
        off();
        win.removeEventListener('ouro:costs-level', onLevel);
        partLivePage(NAME, null);
        layers?.remove(LIVE_LEVEL);
    } };
}

/** The page mounted with its levels, as the app shows it. */
export function initCostsPage({ layers, ...options }) {
    let levels = null;
    const costs = initCosts({ ...options, openBreakdown: (from) => levels?.openBreakdown(from) });
    levels = createCostLevels({ costs, body: options.mount.querySelector('#page-costs'), layers,
        known: () => Boolean(options.stateSnapshots?.latest?.()) });
    return { destroy() { levels.dispose(); costs.destroy(); } };
}
