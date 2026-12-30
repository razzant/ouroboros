/**
 * Consciousness in a room's bar (docs/DESIGN.md "Page header"): one compact chip at the head of the bar's end group,
 * and its Shade. The chip says the state at a glance — the house brain and the next wake (`14:20`, `since 14:20`, `due`), `Off`, or `Evolving`
 * while an Evolve campaign runs, even with consciousness off — and carries one status mark (status_mark.js, DESIGN
 * "Status marks"): the moving dots while it is awake, the amber dot only for the owner's move (a spending limit that
 * stopped it, a first conversation it waits for, a campaign that waits for the owner), a failure's red dot, a faint
 * ring while unconfirmed, two bars for a paused wake, a still mark when due. Its accessible name says the state and time.
 *
 * Pressing the chip opens the Shade and switches nothing: the host's state line (consciousness_dashboard.headlineView),
 * Start or Stop (the `/bg` command the Dashboard sends), the money of the last 24 hours, the held own wake's block
 * (consciousness_held_wake.js: its cause, its own Resume, Stop now or Close and its doors, from the same answer's work
 * projection), three own wakes and three wakes in places in the Dashboard's phase words (one `GET /api/consciousness`
 * per opening), the doors `Dashboard`, `Costs` while the allowance is the next step and no held wake's block says so,
 * and, while evolving, `Evolution`. A wake in a place is a door to that place's sheet (its Active · Silent · Paused one
 * press away), read from `/api/places` at the press; an own wake is a door to its card in Main. The Shade is the room's work
 * list material and gestures (room_work.js): it hangs under the bar's capsules; an outside press, Escape or focus leaving
 * it close it. The facts are the `/api/state` snapshot the room already reads.
 */
import { coverageText, headlineView, wakeGroupEmpty, wakeGroupTitle, composedDetail } from './consciousness_dashboard.js';
import { switchActionWords, switchReadingWords, turnConsciousness } from './consciousness_switch.js';
import { failureText, normalizeConsciousness, readConsciousness, readPlaces } from './consciousness_api.js';
import { allowanceText, clockText, consciousnessMark, costsMove, deadlineWords, splitWakes, wakePhaseText } from './consciousness_words.js';
import { createHeldWake, heldWakeView } from './consciousness_held_wake.js';
import { openTask } from './task_reference.js';
import { fmt, tr } from './i18n.js';
import { escapeHtmlAttr as esc } from './ui_primitives.js';
import { writeTextInPlace } from './selection_lifecycle.js';
import { whenLabel } from './storage_format.js';
import { autonomyOf } from './consciousness_autonomy.js';
import { openPlaceSheet } from './place_sheet.js';
import { controlIcon, doorSignNode } from './page_icons.js';
import { createStatusMark, paintStatusMark } from './status_mark.js';
import { hangUnderCapsules } from './room_work.js';
import { motionMs, reducedMotion } from './motion.js';
import { bindScrollFade } from './scroll_fade.js';
import { noticesBelow } from './toast.js';

export { allowanceText };
// A campaign stopped by its limit or waiting for the owner's chat is the owner's move too (the state's own marks are
// consciousness_words.consciousnessMark, shared with the Dashboard's headline).
const CAMPAIGN_OWNER_MOVE = new Set(['waiting_for_first_conversation', 'waiting_for_owner_chat', 'budget_blocked', 'budget_stopped']);
const WAKES_SHOWN = 3;
// A command waits this long for the runtime before the room's state clock is asked again (the Dashboard's beat).
const COMMAND_SETTLE_MS = 400;
let sequence = 0;
// The Shade folds back under the bar as it fades, like the room's (room_work.js).
const FOLDS = [{ opacity: 1, transform: 'none' }, { opacity: 0, transform: 'translateY(-6px)' }];

/** Whether a state answer carries consciousness facts at all (a failed read keeps the last chip). */
const carriesFacts = (data) => Boolean(data) && ('bg_consciousness_enabled' in data || 'bg_consciousness_state' in data);

/** The chip's view of one `/api/state` answer: its word, its one mark, and the words that say it all. */
export function chipView(data = {}) {
    const snapshot = normalizeConsciousness(data.bg_consciousness_state || {}, { enabled: data.bg_consciousness_enabled });
    const headline = headlineView(snapshot);
    const evolving = data.evolution_enabled === true;
    const off = snapshot.enabled === false;
    const unknown = snapshot.enabled === null;
    const word = evolving ? fmt('Evolving') : off ? fmt('Off') : headline.moving || unknown ? '' : deadlineWords(snapshot);
    const mark = consciousnessMark(snapshot,
        { owner: evolving && CAMPAIGN_OWNER_MOVE.has(String(data.evolution_state?.status || '')) });
    const said = [fmt('Consciousness: {state}', { state: [headline.position, headline.text].filter(Boolean).join('. ') }),
        evolving ? fmt('evolution campaign running') : '', mark.hue === 'owner' ? fmt('waits for you') : '']
        .filter(Boolean).join(' · ');
    return { word, mark, off, evolving, said, headline, snapshot };
}

/** The Activity row uses the same effective observation and switch as the chip and Shade. */
export function activityConsciousnessHtml(data, { canTurn = false, canOpen = false, reading = false } = {}) {
    if (!carriesFacts(data)) throw new Error('Background state unavailable');
    const bg = normalizeConsciousness(data?.bg_consciousness_state, { enabled: data?.bg_consciousness_enabled });
    const on = bg.enabled;
    const position = bg.position || (on === null ? 'Consciousness state unavailable' : on ? 'enabled' : 'disabled');
    const outcome = composedDetail(bg);
    const detail = (outcome?.text ?? bg.detail).replace(/\.$/, '');
    const inert = (value) => `<span data-i18n-skip>${esc(value)}</span>`;
    const label = (value) => value ? `<span>${esc(value)}</span>` : '';
    const facts = [label(position), detail ? (outcome ? inert(detail) : label(detail)) : '',
        on && bg.level ? label(autonomyOf(bg.level)?.label || bg.level) : '',
        bg.lastWakeAt ? inert(`${fmt('last wake {time}', { time: whenLabel(bg.lastWakeAt) })}${bg.lastWakeOutcome ? ` (${bg.lastWakeOutcome})` : ''}`) : '',
        label(allowanceText(bg)),
        bg.maxTasks !== null ? inert(fmt('own tasks {running}/{max}', { running: bg.tasksRunning ?? '—', max: bg.maxTasks })) : '',
    ].filter(Boolean).join(' · ');
    return `<div class="ui-row activity-row" data-row-key="consciousness">
        <span class="ui-row-title activity-name">Consciousness</span>
        <span class="ui-row-meta activity-sub">${facts}</span>
        <div class="ui-row-actions activity-row-actions">
            ${on === null ? '' : `<button type="button" class="btn btn-sm btn-default" data-act="bg-toggle" data-enabled="${on ? '1' : '0'}"${canTurn && !reading ? '' : ' disabled'}>${esc(reading ? switchReadingWords() : switchActionWords(on))}</button>`}
            <button type="button" class="btn btn-sm btn-ghost" data-act="bg-open" aria-label="Open Dashboard › Consciousness"${canOpen ? '' : ' hidden'}>Details</button>
        </div>
    </div>`;
}

/** The three last wakes, newest first: time, its one short line, and its phase in the Dashboard's words; a wake in a
 *  place also names that place (`placeId`, `place`), whose sheet its row opens, and an own wake whose card Main shows its
 *  task (`taskId`), whose card in Main its row opens: one written in Main, or in an owner chat no Project holds
 *  (`projectChatIds`, the same state's list; room_membership shows such a task's rows in Main too). */
export function wakeRows(wakes, projectChatIds = null) {
    const inMain = (chat) => chat === 1
        || (Number.isSafeInteger(chat) && chat > 1 && Array.isArray(projectChatIds) && !projectChatIds.includes(chat));
    return (Array.isArray(wakes) ? wakes : []).slice(0, WAKES_SHOWN).map((wake) => ({
        time: clockText(wake.startedAt) || '—',
        text: wake.summary || (wake.cause === 'focus' ? wake.placeLabel || tr('consciousness.wake.place', 'A place')
            : tr('task.title.own_time', 'Own time')),
        outcome: wakePhaseText(wake),
        ...(wake.cause === 'focus' && wake.placeId ? { placeId: wake.placeId, place: wake.placeLabel || tr('consciousness.wake.place', 'A place') } : {}),
        ...(wake.cause !== 'focus' && wake.taskId && inMain(wake.chatId) ? { taskId: wake.taskId } : {}),
    }));
}

/**
 * Mount the chip after `bar`'s title block and its Shade under `bar`. `ws` sends Start/Stop, `openDashboardTab` opens
 * the doors, `refreshState()` asks the room's state clock for a fresh answer after a command. `update(data)` takes
 * every `/api/state` answer the room reads. `confirmStop` is the held wake's Stop now confirmation (the shared dialog).
 */
export function createConsciousnessStatus({ bar, ws = null, openDashboardTab = null, refreshState = () => {},
    read = readConsciousness, readPlacesFn = readPlaces, openSheet = openPlaceSheet, turn = turnConsciousness,
    confirmStop = undefined } = {}) {
    const doc = bar?.ownerDocument;
    if (!doc) return null;
    const element = (tag, className = '', text = '') => {
        const node = doc.createElement(tag);
        if (className) node.className = className;
        if (text) node.textContent = text;
        return node;
    };
    const uid = `cx-${(sequence += 1)}`;
    // A Project's chip may give up its word to the name (room_work.js fitWord): its hover text keeps that word, the
    // viewer's clock, after the host's sentence, which names the server's zone (#5001).
    const keepsWordInTitle = bar.classList?.contains?.('project-panel-bar') === true;

    // ---- the chip: a neutral capsule of the bar, like Panic
    const chip = element('button', 'chat-header-btn ui-chrome-control cx-chip');
    chip.type = 'button';
    chip.hidden = true;  // until the first answer that carries the facts
    chip.setAttribute('aria-haspopup', 'dialog');
    chip.setAttribute('aria-expanded', 'false');
    chip.setAttribute('aria-controls', `${uid}-shade`);
    chip.setAttribute('data-i18n-authored', '');  // the producer translates its word, label and composed attributes
    const glyph = element('span', 'cx-chip-glyph');
    glyph.setAttribute('aria-hidden', 'true');
    glyph.innerHTML = controlIcon('brain', 18);
    const word = element('span', 'cx-chip-word');
    const mark = createStatusMark(doc, 'cx-chip-mark');
    // Its name, shown where the chip lies as a row of the room's work list (Telegram's shared row, room_work.js), whose
    // authored subtree the language overlay skips: the name is translated here.
    const label = element('span', 'cx-chip-label', tr('consciousness.row', 'Consciousness'));
    chip.append(glyph, label, word, mark);
    const titleBlock = bar.querySelector('.app-page-title-block');
    if (titleBlock) titleBlock.after(chip);
    else bar.append(chip);

    // ---- the Shade: the room Shade's anchor and material under the bar
    const anchor = element('div', 'rw-shade-anchor cx-anchor');
    const shade = element('div', 'rw-surface rw-shade cx-shade');
    shade.id = `${uid}-shade`;
    shade.hidden = true;
    shade.tabIndex = -1;
    shade.setAttribute('role', 'dialog');
    shade.setAttribute('aria-label', 'Consciousness');
    const scroll = element('div', 'rw-shade-body scroll-fade-y');
    scroll.tabIndex = -1;  // where a pointer open lands: the inner scrollport, never a control
    const body = element('div', 'cx-body');
    const head = element('div', 'cx-head');
    const headWords = element('div', 'cx-head-words');
    const kicker = element('p', 'cx-kicker', 'Consciousness');
    const stateLine = element('p', 'cx-state');
    const stateNote = element('p', 'cx-state-note');
    const money = element('p', 'cx-money');
    headWords.append(kicker, stateLine, stateNote, money);
    const headActions = element('div', 'cx-head-actions');
    const panicChoice = element('button', 'btn btn-default btn-sm cx-panic-choice');
    panicChoice.type = 'button';
    panicChoice.hidden = true;
    const toggle = element('button', 'btn btn-default btn-sm cx-toggle');
    toggle.type = 'button';
    headActions.append(panicChoice, toggle);
    head.append(headWords, headActions);
    const coverageNote = element('p', 'cx-wakes-coverage');
    // This producer says every version of the line, keeping a place's diagnostic a literal value.
    coverageNote.setAttribute('data-i18n-authored', '');
    const groups = ['own', 'places'].map((key) => {
        const title = wakeGroupTitle(key);
        const heading = element('p', 'cx-wakes-title', title);
        const wakes = element('ol', 'cx-wakes');
        const note = element('p', 'cx-wakes-note');
        wakes.dataset.wakes = key;
        wakes.setAttribute('aria-label', title);
        for (const node of [heading, wakes, note]) node.setAttribute('data-i18n-authored', '');
        return { key, heading, wakes, note };
    });
    // The held own wake's block, right under the switch's header (owner 27.11, «Блок с кнопками»).
    const held = createHeldWake(doc, {
        current: () => (view && standing ? heldWakeView(view.snapshot, lastData) : null), connected: () => connected(),
        confirmed: () => standing, refresh: () => refreshState(true), confirmStop,
        openCosts: (row) => { close({ restoreFocus: false }); openDashboardTab?.('costs', row ? { row } : undefined); }, costsOut: true,
        leave: () => close({ restoreFocus: false }),
    });
    const doors = element('div', 'cx-doors');
    const door = (label, tab) => {
        const button = element('button', 'cx-door ui-hit-area', label);
        button.type = 'button';
        button.dataset.tab = tab;
        button.append(doorSignNode(doc, true));  // out of the Shade, to a page of Dashboard
        return button;
    };
    const dashboardDoor = door('Dashboard', 'consciousness');
    const costsDoor = door('Costs', 'costs');
    const evolutionDoor = door('Evolution', 'evolution');
    doors.append(dashboardDoor, costsDoor, evolutionDoor);
    body.append(head, held.element, coverageNote, ...groups.flatMap((group) => [group.heading, group.wakes, group.note]), doors);
    scroll.append(body);
    shade.append(scroll);
    anchor.append(shade);
    bar.append(anchor);
    const disposeShadeFade = bindScrollFade(scroll);

    let view = null;
    let lastFacts = null;
    let lastData = null;  // the newest `/api/state` answer: its work projection holds the held wake's controls
    let standing = true;  // whether the newest state read stands; a failed one leaves the last controls, disabled
    let open = false;
    let destroyed = false;
    let readSeq = 0;
    let wakeCoverageSource = undefined;  // a resolved read, or undefined while reading
    let placeNotice = null;  // words and literal value of the place result, until a new read lands
    // A language change uses the Project chats that made these rows doors when drawn, not a newer state read.
    let drawn = { list: null, chats: null };
    // The command sent and when: its button waits for the first state answer read after it (a readback, never a guess).
    let pending = '';
    let pendingAt = 0;
    let folding = null;
    const connected = () => ws?.isConnected?.() !== false;

    function paintChip() {
        if (!view) return;
        chip.hidden = false;
        if (word.textContent !== view.word) word.textContent = view.word;
        word.hidden = !view.word;
        chip.dataset.off = view.off ? 'true' : 'false';
        chip.dataset.evolving = view.evolving ? 'true' : 'false';
        paintStatusMark(mark, view.mark);
        chip.setAttribute('aria-label', view.said);
        const clock = keepsWordInTitle && !view.evolving && !view.off ? view.word : '';
        chip.setAttribute('title', clock ? `${view.said} · ${clock}` : view.said);
    }

    function paintShade({ languageOnly = false } = {}) {
        if (!view) return;
        const { snapshot, headline } = view;
        const heldView = heldWakeView(snapshot, lastData);
        // Its position by meaning, then the host's state line and what follows from it (owner 15.11, 5A); a held own
        // wake's state is its block's, said there once.
        const [composed, other] = headline.position ? [stateNote, stateLine] : [stateLine, stateNote];
        if (headline.composed) composed.setAttribute('data-i18n-skip', '');
        else composed.removeAttribute('data-i18n-skip');
        other.removeAttribute('data-i18n-skip');
        // A repaint keeps the reading place: the same words are not written again, and changed ones are written into
        // the same text, a selected literal reason or amount keeping its words.
        writeTextInPlace(stateLine, headline.position || headline.text);
        writeTextInPlace(stateNote, heldView && headline.position ? ''
            : [headline.position ? headline.text : '', headline.note].filter(Boolean).join(' '));
        stateNote.hidden = !stateNote.textContent;
        if (languageOnly) held.sayAgain(heldView);
        else held.paint(heldView);
        const allowance = allowanceText(snapshot);
        writeTextInPlace(money, allowance);
        money.hidden = !allowance;
        const on = snapshot.enabled === true;
        const offerPanic = on && snapshot.panicChoiceAvailable === true;
        panicChoice.hidden = !offerPanic;
        if (offerPanic) {
            panicChoice.textContent = pending === 'read-panic' ? switchReadingWords()
                : tr('consciousness.switch.allow_panic_resume', 'Allow Panic resume');
            panicChoice.disabled = Boolean(pending) || !ws?.send || !connected();
        }
        toggle.hidden = snapshot.enabled === null;
        toggle.textContent = pending === 'read' ? switchReadingWords() : switchActionWords(on);
        toggle.disabled = Boolean(pending) || !ws?.send || !connected();
        costsDoor.hidden = !costsMove(snapshot) || Boolean(heldView);
        evolutionDoor.hidden = !view.evolving;
    }

    function paintCoverage() {
        const list = wakeCoverageSource?.recentWakes;
        const words = placeNotice ? placeNotice() : coverageText(wakeCoverageSource) || (Array.isArray(list) ? ''
            : fmt(wakeCoverageSource === undefined ? 'Reading recent wakes…' : 'Recent wakes could not be read.'));
        if (coverageNote.textContent !== words) coverageNote.textContent = words;
        coverageNote.hidden = !words;
    }

    const doorName = (row) => (row.taskId
        ? fmt('Open in Main: {facts}', { facts: [row.time, row.text, row.outcome].filter(Boolean).join(' · ') })
        : fmt('Open {place}: {facts}', { place: row.place,
            facts: [row.time, row.text === row.place ? '' : row.text, row.outcome].filter(Boolean).join(' · ') }));
    const emptyNote = (group, list, rows) => (Array.isArray(list) && !rows.length ? wakeGroupEmpty(group.key) : '');

    function paintWakes(list) {
        paintCoverage();
        drawn = { list, chats: lastData?.project_chat_ids };
        const split = splitWakes(list);
        for (const group of groups) {
            const rows = wakeRows(split[group.key], drawn.chats);
            group.wakes.replaceChildren(...rows.map((row) => {
                const item = element('li', row.placeId || row.taskId ? 'cx-wake-item' : 'cx-wake');
                const time = element('span', 'cx-wake-time', row.time);
                const text = element('span', 'cx-wake-text', row.text);
                const outcome = element('span', 'cx-wake-outcome', row.outcome);
                outcome.hidden = !row.outcome;
                if (row.taskId) {
                    // An own wake is a door to its card in Main, as a place's wake is to its sheet.
                    const door = element('button', 'cx-wake cx-wake-door');
                    door.type = 'button';
                    door.setAttribute('aria-label', doorName(row));
                    door.append(time, text, outcome);
                    door.addEventListener('click', () => { close({ restoreFocus: false }); openTask(row.taskId, undefined, door); });
                    item.append(door);
                    return item;
                }
                if (!row.placeId) {
                    item.append(time, text, outcome);
                    return item;
                }
                // A wake in a place is a door to that place's sheet; the row keeps its words, and its name says them.
                const door = element('button', 'cx-wake cx-wake-door');
                door.type = 'button';
                door.setAttribute('aria-label', doorName(row));
                door.append(time, text, outcome);
                door.addEventListener('click', () => { void openPlace(door, row.placeId); });
                item.append(door);
                return item;
            }));
            group.wakes.hidden = !rows.length;
            const note = emptyNote(group, list, rows);
            group.note.textContent = note;
            group.note.hidden = !note;
        }
    }

    function sayWakesAgain() {
        const split = splitWakes(drawn.list);
        for (const group of groups) {
            const title = wakeGroupTitle(group.key);
            if (group.heading.textContent !== title) group.heading.textContent = title;
            if (group.wakes.getAttribute('aria-label') !== title) group.wakes.setAttribute('aria-label', title);
            const rows = wakeRows(split[group.key], drawn.chats);
            const note = emptyNote(group, drawn.list, rows);
            if (group.note.textContent !== note) group.note.textContent = note;
            group.note.hidden = !note;
            rows.forEach((row, at) => {
                const item = group.wakes.children[at];
                if (!item) return;
                for (const [name, value] of [['time', row.time], ['text', row.text], ['outcome', row.outcome]]) {
                    const span = item.querySelector(`.cx-wake-${name}`);
                    if (span && span.textContent !== value) span.textContent = value;
                    if (span && name === 'outcome') span.hidden = !value;
                }
                const door = item.querySelector('.cx-wake-door');
                if (door) {
                    const name = doorName(row);
                    if (door.getAttribute('aria-label') !== name) door.setAttribute('aria-label', name);
                }
            });
        }
    }

    async function readWakes() {
        const seq = ++readSeq;
        wakeCoverageSource = undefined;
        placeNotice = null;  // this new read now owns the notice, including its Reading state
        paintWakes(null);
        let snapshot = null;
        try { snapshot = await read(); } catch { snapshot = null; }
        if (destroyed || seq !== readSeq || !open) return;
        wakeCoverageSource = snapshot ?? null;
        paintWakes(snapshot?.recentWakes);
    }

    // A place wake's door reads the places at the press (the place as it stands now), one press at a time. A failed
    // read says so in the Shade's one note line and keeps the door for another try; a place gone since disables it.
    async function openPlace(door, placeId) {
        if (door.dataset.pending) return;
        door.dataset.pending = '1';
        const seq = readSeq;
        let place = null, reason = null;
        try { place = (await readPlacesFn()).places.find((entry) => entry.id === placeId) || null; }
        catch (error) { reason = failureText(error); }
        finally { delete door.dataset.pending; }
        if (destroyed || seq !== readSeq || !open) return;
        if (place) {
            close({ restoreFocus: false });
            openSheet(place, { returnFocus: returnTarget() });
            return;
        }
        const disconnected = reason === null;
        placeNotice = disconnected ? () => tr('places.disconnected', 'This place is disconnected.')
            : () => fmt('Places could not be read: {reason}', { reason });
        paintCoverage();
        if (disconnected && doc.activeElement === door) {
            if (coverageNote.hidden) scroll.focus();
            else { coverageNote.tabIndex = -1; coverageNote.focus(); }
        }
        door.disabled = disconnected;
    }

    function foldAway() {
        const ms = motionMs('--motion-fade');
        if (!ms || reducedMotion() || typeof shade.animate !== 'function') { shade.hidden = true; return; }
        shade.inert = true;
        const fold = shade.animate(FOLDS, { duration: ms, easing: 'ease-in', fill: 'forwards' });
        folding = fold;
        fold.finished.then(() => { if (folding === fold && !open) shade.hidden = true; }, () => {}).finally(() => {
            if (folding !== fold) return;
            folding = null;
            shade.inert = false;
            fold.cancel();
        });
    }

    function openShade(viaKeyboard = false) {
        if (open || destroyed || !view) return;
        open = true;
        if (folding) { const fold = folding; folding = null; shade.inert = false; fold.cancel(); }
        paintShade();
        hangUnderCapsules(bar, anchor);
        shade.hidden = false;
        chip.setAttribute('aria-expanded', 'true');
        chip.dataset.open = '1';
        bar.setAttribute('data-cx-shade', '');  // the room is covered: its history notice leaves (chat.js)
        void readWakes();
        // A pointer open lands on the (ring-less) inner scrollport so PageDown scrolls it at once;
        // a keyboard open enters its first enabled control.
        // The held wake's own controls come first: they are what the owner came for (Turn off is the switch's).
        const first = viaKeyboard ? [...held.focusable(), panicChoice, toggle, dashboardDoor]
            .find((node) => !node.hidden && !node.disabled) : null;
        (first || scroll).focus({ preventScroll: true });
    }

    function close({ restoreFocus = true } = {}) {
        if (!open) return;
        open = false;
        readSeq += 1;
        chip.setAttribute('aria-expanded', 'false');
        delete chip.dataset.open;
        bar.removeAttribute('data-cx-shade');
        foldAway();
        if (restoreFocus && chip.isConnected && !chip.hidden) returnTarget().focus({ preventScroll: true });
    }
    // Where a return to the chip lands: the chip, or, while it is a row of the room's work list that is folded or still
    // folding (Telegram's shared row; a folding list is inert already), the room's capsule that opened that list.
    function returnTarget() {
        const away = !chip.getClientRects().length || Boolean(chip.closest('[inert], [hidden]'));
        return (away && bar.querySelector('.rw-trigger:not([hidden])')) || chip;
    }

    const disposers = [disposeShadeFade, noticesBelow(shade)];  // the page's notices stand below the open Shade
    const listen = (target, type, fn, options) => {
        target.addEventListener(type, fn, options);
        disposers.push(() => target.removeEventListener(type, fn, options));
    };
    // The row's name is translated here, so a language change says it again.
    if (globalThis.window) listen(globalThis.window, 'ouro:language-changed', () => {
        label.textContent = tr('consciousness.row', 'Consciousness');
        if (view) { view = chipView(lastFacts); paintChip(); }
        if (open && view) paintShade({ languageOnly: true });
        if (open) paintCoverage();
        sayWakesAgain();
    });
    // A click with detail 0 is Enter or Space on the focused chip: a keyboard open lands in the Shade.
    listen(chip, 'click', (event) => (open ? close() : openShade(event.detail === 0)));
    listen(chip, 'keydown', (event) => {
        if ((event.key === 'ArrowDown' || event.key === 'ArrowUp') && !open) { event.preventDefault(); openShade(true); }
    });
    listen(panicChoice, 'click', async () => {
        if (panicChoice.disabled || !view || pending) return;
        pending = 'read-panic';
        pendingAt = Number.POSITIVE_INFINITY;
        paintShade();
        const onRead = () => { pending = 'panic'; if (!destroyed) paintShade(); };
        if (!(await turn('on', { ws, onRead }))) { pending = ''; if (!destroyed) paintShade(); return; }
        pendingAt = Date.now();
        paintShade();
        setTimeout(() => { if (!destroyed) refreshState(true); }, COMMAND_SETTLE_MS);
    });
    listen(toggle, 'click', async () => {
        if (toggle.disabled || !view || pending) return;
        // The one switch: it names what changes first (consciousness_switch.js), then sends the Dashboard's /bg.
        const to = view.snapshot.enabled ? 'off' : 'on';
        pending = 'read';  // «Reading…» while the preview is read
        pendingAt = Number.POSITIVE_INFINITY;  // a state answer during the read or the question keeps the button waiting
        paintShade();
        const onRead = () => { pending = to === 'off' ? 'stop' : 'start'; if (!destroyed) paintShade(); };
        if (!(await turn(to, { ws, onRead }))) { pending = ''; if (!destroyed) paintShade(); return; }
        pendingAt = Date.now();
        paintShade();
        // The runtime applies the command on its own clock: the room's next state answer shows it.
        setTimeout(() => { if (!destroyed) refreshState(true); }, COMMAND_SETTLE_MS);
    });
    listen(doors, 'click', (event) => {
        const target = event.target.closest?.('.cx-door');
        if (!target) return;
        close({ restoreFocus: false });
        openDashboardTab?.(target.dataset.tab);
    });
    // The room Shade's dismissal: an outside press, Escape, focus leaving the chip and the Shade. A modal confirmation
    // opened from inside it (the block's Stop now) is part of it meanwhile: its Cancel returns to the open Shade.
    const modal = (node) => Boolean(node?.closest?.('.ui-modal-backdrop, [aria-modal="true"]'));
    listen(doc, 'pointerdown', (event) => {
        if (open && !shade.contains(event.target) && !chip.contains(event.target) && !modal(event.target)) close({ restoreFocus: false });
    }, true);
    listen(doc, 'keydown', (event) => {
        if (event.key !== 'Escape' || !open || event.defaultPrevented) return;
        const active = doc.activeElement;
        if (active && active !== doc.body && !shade.contains(active) && active !== chip) return;
        event.preventDefault();
        close();
    });
    // The open list follows the bar's capsules when the window changes the bar.
    if (doc.defaultView) listen(doc.defaultView, 'resize', () => { if (open) hangUnderCapsules(bar, anchor); });
    listen(shade, 'focusout', (event) => {
        const next = event.relatedTarget;
        if (open && next && !shade.contains(next) && next !== chip && !modal(next)) close({ restoreFocus: false });
    });

    return {
        chip,
        shade,
        /** One `/api/state` answer. A failed read (neither consciousness facts nor a work projection) keeps the last chip
         *  and leaves the held wake's last controls in place, disabled; a body with works alone still renews them. */
        update(data) {
            if (destroyed) return;
            const facts = carriesFacts(data);
            standing = facts || Array.isArray(data?.works);
            if (!standing) { if (open && view) paintShade(); return; }
            if (facts) view = chipView(lastFacts = data);
            lastData = data;
            if (!view) return;
            if (pending && Date.now() - pendingAt >= COMMAND_SETTLE_MS) pending = '';
            paintChip();
            if (open) paintShade();
        },
        isOpen: () => open,
        close: () => close({ restoreFocus: false }),
        destroy() {
            if (destroyed) return;
            destroyed = true;
            readSeq += 1;
            for (const dispose of disposers.splice(0)) dispose();
            folding?.cancel();
            held.destroy();
            bar.removeAttribute('data-cx-shade');
            chip.remove();
            anchor.remove();
        },
    };
}
