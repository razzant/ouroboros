import { FLUENT } from './fluent_glyphs.js';
import { escapeHtmlAttr } from './ui_primitives.js';
import { graphemes } from './utils.js';

// The house glyphs are Fluent System Icons on a 20×20 canvas, filled with `currentColor` (fluent_glyphs.js): a place
// or a thing wears a solid mark (Filled), an action inside a control a line glyph (Regular, drawn as a thin filled
// outline). Nav rows at 18px and header controls at 20px (style.css sizes them), controls and inline marks smaller.
// Its meaning is said in words beside it or by the accessible name of the control that holds it. The sidebar's rows
// are rendered from the page registry (pages.js), so no copy of these lives in index.html.
// `strokeIcon` stays for the hand-drawn Lucide marks elsewhere (24×24 stroke geometry).
export const strokeIcon = (body, size = 20) => `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`;

/** The question waiting for the owner, drawn once (Lucide's bubble with "?"): Main's question pill (main_waiting.js)
 *  and a narrow room bar's status (room_work.js). Decorative: the word or the control's name says it. */
export const QUESTION_ICON = strokeIcon('<path d="M7.9 20A9 9 0 1 0 4 16.1L2 22Z"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><path d="M12 17h.01"/>', 14)
    .replace('<svg ', '<svg aria-hidden="true" ');

/** Filled geometry on the 20×20 Fluent canvas; `data-glyph="fluent"` lets CSS keep it filled (ui.css). */
export const fillIcon = (body, size = 20) => `<svg width="${size}" height="${size}" viewBox="0 0 20 20" fill="currentColor" data-glyph="fluent" aria-hidden="true" focusable="false">${body}</svg>`;

/** A Fluent glyph by its name in the set and its style ('filled' for places and things, 'regular' for actions). */
export const fluentIcon = (name, size = 20, style = 'filled') => fillIcon(FLUENT[`${name}-20-${style}`] || '', size);

const filled = (name) => FLUENT[`${name}-20-filled`];
const regular = (name) => FLUENT[`${name}-20-regular`];
// The copied set has no server: two stacked racks with a light each, drawn here on the set's 20×20 filled canvas
// (its 2px corners and weight); evenodd cuts the lights out of the racks.
const SERVER_BODY = '<path fill-rule="evenodd" d="M5 3h10a2 2 0 0 1 2 2v2a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2m1.5 2.25a.75.75 0 1 0 0 1.5a.75.75 0 0 0 0-1.5M9.25 5.5a.5.5 0 0 0 0 1h4.25a.5.5 0 0 0 0-1zM5 11h10a2 2 0 0 1 2 2v2a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-2a2 2 0 0 1 2-2m1.5 2.25a.75.75 0 1 0 0 1.5a.75.75 0 0 0 0-1.5M9.25 13.5a.5.5 0 0 0 0 1h4.25a.5.5 0 0 0 0-1z"/>';

const PAGE_BODIES = {
    chat: filled('chat'),
    // Projects: "layer" — distinct from the Files folder glyph (a reference to a Project renders it:
    // project_reference.js).
    projects: filled('layer'),
    // Circles: the people a circle gathers; its places wear their connectors' marks.
    circles: filled('people-community'),
    files: filled('folder'),
    skills: filled('hat-graduation'),
    widgets: filled('grid'),
    dashboard: filled('data-histogram'),
    settings: filled('settings'),
};

export const PAGE_ICONS = Object.fromEntries(Object.entries(PAGE_BODIES).map(([page, body]) => [page, fillIcon(body)]));

// The control glyphs a skill may name for a contributed control (`icon`, the catalog in
// ouroboros/extension_ui_validation.py CONTRIBUTION_ICONS, published as the projection's `icons`), plus the
// host's own state glyphs; names the page heads share draw those heads. The names are the contract; the
// pictures are Fluent. `sparkle` is kept as a name but draws the cube: no sparkle, wand or star marks a model.
const CONTROL_BODIES = {
    ...PAGE_BODIES,
    sparkle: filled('cube'),
    mic: filled('mic'),
    volume: filled('speaker-2'),
    list: filled('text-bullet-list-ltr'),
    plus: regular('add'),
    template: filled('board'),
    gauge: PAGE_BODIES.dashboard,
    check: regular('checkmark'),
    book: filled('book'),
    stop: filled('stop'),
    share: filled('share'),
    // Consciousness, its own time: the header's chip and the Dashboard's wakes.
    brain: filled('brain-circuit'),
    // This computer (MacBook Pro), wherever a computer is named: Settings › Claudexor engines, a card's Runs on (Fluent desktop).
    monitor: filled('desktop'),
    // Another computer a Claudexor serves (computers.js): the one server glyph, only beside such a computer's name and
    // on Settings' Claudexor engines row.
    server: SERVER_BODY,
    close: regular('dismiss'),
    chevron: regular('chevron-down'),
    'message-circle': filled('comment'),
    hash: filled('number-symbol'),
    mail: filled('mail'),
    network: filled('people-team'),
    inbox: filled('mail-inbox'),
    plug: filled('plug-connected'),
    globe: filled('globe'),
    bot: filled('bot'),
    webhook: filled('link'),
};

/** A control glyph by name at `size` px; a name outside the set draws the Skills glyph (a skill's control). */
export const controlIcon = (name, size = 14) => fillIcon(CONTROL_BODIES[name] || CONTROL_BODIES.skills, size);

/** Host-projected geometry or a named glyph. Keep the skill/place label visible beside it. */
export function renderSkillIcon(spec, { size = 16, className = '' } = {}) {
    const pixels = Number.isFinite(size) && size > 0 ? size : 16;
    const name = typeof spec === 'string' ? spec : spec?.name;
    // fillIcon already says aria-hidden; the shared prefix below adds the class only once.
    let svg = fillIcon(CONTROL_BODIES[name] || CONTROL_BODIES.plug, pixels).replace(' aria-hidden="true"', '');
    // icon_spec rebuilt this geometry on the server; do not fetch or sanitize it again.
    if (spec?.kind === 'svg' && typeof spec.svg === 'string' && spec.svg.startsWith('<svg ') && spec.svg.endsWith('</svg>')) {
        svg = spec.svg.replace('<svg ', `<svg width="${pixels}" height="${pixels}" `);
    }
    const css = String(className).replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]));
    return svg.replace('<svg ', `<svg aria-hidden="true"${css ? ` class="${css}"` : ''} `);
}

// Fluent "pin" (Regular, 20×20 filled outline): a Project row's Pin, and the mark of a pinned effort level
// (effort_chip.js wraps it in its own 20×20 filled svg).
export const PIN_BODY = regular('pin');

// Compact 14px work-log category glyphs (one per action family, decorative beside the real tool/target words).
const worklogSvg = (body) => strokeIcon(body, 14).replace('<svg ', '<svg aria-hidden="true" focusable="false" ');
export const WORKLOG_ICONS = {
    note: fillIcon(filled('brain-circuit'), 14),
    read: worklogSvg('<path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6Z"/><circle cx="12" cy="12" r="2.75"/>'),
    terminal: worklogSvg('<polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/>'),
    edit: worklogSvg('<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/>'),
    search: worklogSvg('<circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>'),
    web: worklogSvg('<circle cx="12" cy="12" r="9"/><path d="M3 12h18"/><path d="M12 3a14 14 0 0 1 0 18"/><path d="M12 3a14 14 0 0 0 0 18"/>'),
    tool: worklogSvg('<path d="M14.7 6.3a4 4 0 0 0-5.4 5.4l-5.3 5.3a1.5 1.5 0 0 0 2.1 2.1l5.3-5.3a4 4 0 0 0 5.4-5.4l-2.3 2.3-2.1-2.1 2.3-2.3Z"/>'),
    chevronRight: fillIcon(regular('chevron-right'), 14),
};

// The shell's control glyphs, each once: back (‹), the one close (×), the one more (⋯), the
// chevron, the magnifier of Find a project, the plus and the minus beside it (the reader's zoom), a Project row's Pin
// and its slashed Unpin, and the move grip (⠿) of a Widgets card. Fluent Regular (actions inside controls); a control's
// accessible name says what the glyph does.
export const SHELL_ICONS = {
    search: fillIcon(regular('search'), 18),
    back: fillIcon(regular('chevron-left')),
    close: fillIcon(regular('dismiss')),
    more: fillIcon(regular('more-horizontal')),
    chevron: fillIcon(regular('chevron-right'), 16),
    plus: fillIcon(regular('add'), 16),
    minus: fillIcon(regular('subtract'), 16),
    pin: fillIcon(PIN_BODY, 16),
    unpin: fillIcon(regular('pin-off'), 16),
    grip: fillIcon(regular('re-order-dots-vertical'), 16),
};

// A door's sign after its words (ui.css .ui-door-sign, DESIGN "A navigation row"): the chevron for a move inside its
// place, ↗ (`out`) for a door out to another section. The door's producer says which, never its words, which carry no
// mark of their own; the sign is decorative, the words name the door.
const DOOR_OUT = fillIcon(regular('arrow-up-right'), 16);
export const doorSignHtml = (out = false) =>
    `<span class="ui-door-sign"${out ? ' data-out' : ''} aria-hidden="true">${out ? DOOR_OUT : SHELL_ICONS.chevron}</span>`;
/** An entity's own name as its door's words (a skill's, an agent's, a key's, a server's: authored, never translated),
 *  the sign after it: its last character and the sign one run that does not break (ui.css .ui-door-end), so a wrapped
 *  name never leaves the sign alone on a line and a name that fits keeps one. */
export function doorNameHtml(name, out = false) {
    const characters = graphemes(String(name ?? '')), last = characters.pop() || '';
    const words = (part) => `<span data-i18n-authored>${escapeHtmlAttr(part)}</span>`;
    return `${words(characters.join(''))}<span class="ui-door-end">${words(last)}${doorSignHtml(out)}</span>`;
}
/** The same sign as an element, for a door built by DOM calls. */
export function doorSignNode(doc, out = false) {
    const sign = doc.createElement('span');
    sign.className = 'ui-door-sign';
    sign.setAttribute('aria-hidden', 'true');
    if (out) sign.setAttribute('data-out', '');
    sign.innerHTML = out ? DOOR_OUT : SHELL_ICONS.chevron;
    return sign;
}
