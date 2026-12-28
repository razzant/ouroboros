// The sheet first-run setup is drawn on: on the left the sign, asleep, a line of its mood and the steps with what is
// chosen under each; on the right the step's own body over one footer. On a phone the steps are a strip on top and the
// sign stands big over the first face, small in the corner after it (onboarding_sheet.css).
//
// The sheet holds no draft and decides nothing. The wizard's core gives it a view (`paint`) after every change, and it
// writes only what differs, so a late read never takes a press or the focus away. A body is set by `show`; its markup
// and its bindings are the step's own.
import { bindLanguageChip } from './onboarding_language_chip.js';
import { play, reducedMotion } from './motion.js';
import { BODY } from './ouroboros_face.js';
import { fluentIcon } from './page_icons.js';
import { bindScrollFade } from './scroll_fade.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

// The sign's ink runs along the ring from the tail to the head, in degrees clockwise from the top.
const [CX, CY, RING] = [512, 534, 262];
const [TAIL, HEAD, END] = [40, 262, 382];
const at = (deg, r = RING) => {
    const a = deg * Math.PI / 180;
    return `${(CX + r * Math.sin(a)).toFixed(1)} ${(CY - r * Math.cos(a)).toFixed(1)}`;
};
const arc = (from, to) => `M${at(from)}A${RING} ${RING} 0 0 1 ${at((from + to) / 2)}A${RING} ${RING} 0 0 1 ${at(to)}`;
// Past the head the ring runs over its own tail: a second stroke covers it, and the first is kept off it by a clip.
const OFF_THE_TAIL = `M${CX} ${CY}L${at(15.6, 700)}A700 700 0 1 1 ${at(319, 700)}Z`;
const LID = 'M304 266Q354 320 404 266';

/** Where the ink stands and what the sign says, by its mood: the first step's three, then a step's id, then awake. */
export const MOODS = Object.freeze({
    home: [58, 'Still asleep.'], wait: [58, 'I hear you.'], in: [141, 'I can think now.'],
    skills: [203, 'Waking up.'], budget: [262, 'Almost there.'], summary: [336, 'One press left.'], awake: [END, 'I’m awake.'],
});
const WAKING_MS = 1100;  // the ink closes the ring and the eye opens; then the sheet leaves

const SIGN = `<svg class="sheet-snake" viewBox="118 156 748 748" aria-hidden="true" focusable="false">
    <defs><clipPath id="sheet-off-tail"><path d="${OFF_THE_TAIL}"/></clipPath>
        <mask id="sheet-ink" maskUnits="userSpaceOnUse" x="0" y="0" width="1024" height="1024">
            <g clip-path="url(#sheet-off-tail)"><path class="sheet-ring" data-ring="tail" d="${arc(TAIL, END)}" pathLength="${END - TAIL}"/></g>
            <path class="sheet-ring" data-ring="head" d="${arc(HEAD, END)}" pathLength="${END - HEAD}"/></mask></defs>
    <path class="sheet-ghost" d="${BODY}"/><path class="sheet-lid" d="${LID}"/>
    <g mask="url(#sheet-ink)"><path class="sheet-ink" d="${BODY}"/><path class="sheet-lid sheet-lid-paper" d="${LID}"/></g>
    <circle class="sheet-eye" cx="354.2" cy="276.1" r="58"/></svg>`;

const railHtml = (steps) => steps.map(({ id, title }, index) => `<li><button type="button" class="wizard-step" data-step="${escapeHtml(id)}">
    <span class="wizard-step-index" aria-hidden="true"><i>${index + 1}</i>${fluentIcon('checkmark', 12, 'regular')}</span>
    <span class="wizard-step-words"><b class="wizard-step-title">${escapeHtml(title)}</b><small class="wizard-step-fact" hidden></small></span></button></li>`).join('');

// The footer's buttons in the order they stand: Back at the left edge, the ways forward at the right one.
const FOOT = `<div class="wizard-footer">
    <div class="wizard-error scroll-fade-y" hidden><div role="status"></div></div>
    <button type="button" class="btn btn-ghost" id="back-btn" hidden>Back</button><span class="sheet-gap"></span>
    <button type="button" class="btn btn-default" id="skip-presets-btn" hidden>Go on without helpers</button>
    <button type="button" class="btn btn-default" id="reload-agents-btn" hidden>Reload saved agents</button>
    <button type="button" class="btn btn-ghost" id="skip-btn" hidden>Skip to review</button>
    <button type="button" class="btn btn-primary sheet-go" id="next-btn" hidden>Continue</button>
    <button type="button" class="btn btn-primary sheet-go" id="check-save-btn" hidden>Check status</button></div>`;

// A write that says what was last written is none: a screen reader hears only what is new, a press under the hand stays,
// and words the interface language has replaced since are not turned back into English.
const written = new WeakMap();
function set(node, values) {
    if (!node) return;
    const last = written.get(node) || {};
    for (const [key, value] of Object.entries(values)) {
        if (last[key] === value) continue;
        if (key.startsWith('aria-')) node.setAttribute(key, value); else node[key] = value;
        last[key] = value;
    }
    written.set(node, last);
}

/**
 * Draw the sheet into `root`. `steps`: `[{ id, title }]` in order; `press(name, id)` hears every press of the sheet's own
 * controls: `step` with its id, `back`, `skip`, `next`, `check`, `skipDefaults`, `reloadAgents`; `language` binds the
 * corner's chip (`{ staged(), stage(value) }`).
 */
export function createSheet({ root, steps, press, language }) {
    root.innerHTML = `<div class="wizard-shell">
        <aside class="sheet-side">
            <div class="sheet-sign">${SIGN}</div>
            <p class="sheet-mood" aria-live="polite"></p>
            <nav class="sheet-rail" aria-label="Setup steps"><i class="sheet-pill" aria-hidden="true"></i><ol class="wizard-steps">${railHtml(steps)}</ol></nav>
        </aside>
        <div class="sheet-lang"></div>
        <section class="wizard-content"><div class="sheet-body scroll-fade-y"></div>${FOOT}</section>
    </div>`;
    const shell = root.querySelector('.wizard-shell');
    const [body, sign, mood, rail, pill, foot, said] = ['.sheet-body', '.sheet-snake', '.sheet-mood', '.sheet-rail', '.sheet-pill',
        '.wizard-footer', '.wizard-error'].map((selector) => root.querySelector(selector));
    const rows = steps.map(({ id }) => ({ id, row: root.querySelector(`.wizard-step[data-step="${id}"]`) }));
    const button = Object.fromEntries([['back', 'back-btn'], ['skipDefaults', 'skip-presets-btn'], ['reloadAgents', 'reload-agents-btn'],
        ['skip', 'skip-btn'], ['next', 'next-btn'], ['check', 'check-save-btn']].map(([name, id]) => [name, document.getElementById(id)]));
    for (const { id, row } of rows) row?.addEventListener('click', () => press('step', id));
    for (const [name, node] of Object.entries(button)) node?.addEventListener('click', () => press(name));
    const chip = bindLanguageChip(root.querySelector('.sheet-lang'), language);
    let disposeFades = [bindScrollFade(body, { region: 'Setup step' }), bindScrollFade(said, { region: 'Setup status' })];
    let current = '';
    let awake = false;  // once awake it says nothing else, whatever read still comes in

    // The white pill under the current step travels to the next one; its first place and a resize move it at once.
    function placePill(slide) {
        const row = rows.find(({ id }) => id === current)?.row;
        if (!row || !pill) return;
        pill.style.transition = slide ? '' : 'none';
        Object.assign(pill.style, { width: `${row.offsetWidth}px`, height: `${row.offsetHeight}px`,
            transform: `translate(${row.offsetLeft}px, ${row.offsetTop}px)` });
    }
    const resized = new ResizeObserver(() => placePill(false));
    resized.observe(rail);

    function drawSign(name) {
        if (awake && name !== 'awake') return;
        awake = name === 'awake';
        const [ink, words] = MOODS[name] || MOODS.home;
        sign?.style.setProperty('--ink-tail', String(ink - TAIL));
        sign?.style.setProperty('--ink-head', String(Math.max(0, ink - HEAD)));
        set(mood, { textContent: words });
        if (shell) shell.dataset.mood = name;
    }

    // The sign takes its new place in one travel: on a phone between the middle and its corner, and when it wakes.
    function travel(from) {
        const to = from && sign.getBoundingClientRect();
        if (!to?.width || (to.width === from.width && to.left === from.left)) return;
        play(sign, [{ transformOrigin: '0 0', transform: `translate(${from.left - to.left}px, ${from.top - to.top}px) scale(${from.width / to.width})` },
            { transformOrigin: '0 0', transform: 'none' }], 520);
    }

    return {
        body,
        /** The step's markup in the body. `move`: 'step' slides it in from where the walk goes, 'rise' lifts a new face, ''
         *  stands still and keeps the scroll; `top` is where a step left by Back is shown again. */
        show(html, { hero = false, move = '', back = false, top = 0, mount = () => {} } = {}) {
            const kept = move ? top : body.scrollTop;
            const from = move && sign?.getBoundingClientRect?.();
            const was = shell.hasAttribute('data-hero');
            shell.toggleAttribute('data-hero', hero);
            body.innerHTML = html;
            mount();  // what the step paints itself gives the body its height
            body.scrollTop = kept;
            if (was !== hero) travel(from);
            const offset = move === 'step' ? `translateX(${back ? -26 : 26}px)` : 'translateY(12px)';
            if (move) [...body.children].forEach((part, index) => play(part, [{ opacity: 0, transform: offset }, { opacity: 1, transform: 'none' }], 340, { delay: index * 40 }));
        },
        /** What stands around the body now. `facts`: each step's words by id; `open`: the ids a press may go to; `done`: the
         *  ids already behind; `foot`: the buttons shown, `{ [name]: { label, disabled, primary } }`; `said`: `{ text, server, waits }`. */
        paint(view) {
            const moved = view.current !== current;
            current = view.current;
            for (const [index, { id, row }] of rows.entries()) {
                if (!row) continue;
                const on = id === current;
                if (on) row.setAttribute('aria-current', 'step'); else row.removeAttribute('aria-current');
                set(row, { disabled: !on && !view.open.includes(id) });
                row.toggleAttribute('data-done', !on && view.done.includes(id));
                const fact = row.querySelector('.wizard-step-fact'), words = view.facts[id] || '';
                set(fact, { hidden: !words, textContent: words });
                set(row, { 'aria-label': [`${index + 1}. ${steps[index].title}`, words].filter(Boolean).join(', ') });
            }
            if (moved) placePill(true);
            drawSign(view.mood);
            const { text = '', server = false, waits = false } = view.said || {};
            const words = said?.firstElementChild;
            set(words, { textContent: text });
            words?.toggleAttribute('data-i18n-server', server);
            said?.toggleAttribute('data-waits', waits);
            set(said, { hidden: !text });
            for (const [name, node] of Object.entries(button)) {
                const shown = view.foot[name];
                set(node, { hidden: !shown, disabled: Boolean(shown?.disabled) });
                if (!shown) continue;
                if (shown.label) set(node, { textContent: shown.label });
                if (shown.primary !== undefined) { node.classList.toggle('btn-primary', shown.primary); node.classList.toggle('btn-default', !shown.primary); }
            }
            set(foot, { hidden: !text && !Object.values(view.foot).some(Boolean) });
            chip.paint();
        },
        /** The confirmed receipt of Start: the ring closes, the eye opens and only the sign is left on the sheet. */
        async wake() {
            const from = sign?.getBoundingClientRect?.();
            shell.setAttribute('data-awake', '');
            shell.inert = true;
            travel(from);
            drawSign('awake');
            if (!reducedMotion()) await new Promise((resolve) => { setTimeout(resolve, WAKING_MS); });
        },
        destroy() {
            resized.disconnect();
            disposeFades.forEach((dispose) => dispose?.());
            disposeFades = [];
            chip.destroy();
        },
    };
}
