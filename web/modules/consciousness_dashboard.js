// Dashboard › Consciousness: what Ouroboros does when nobody asked, now and lately. The status with Stop
// (the same /bg command the Activity row and the chat header send), where its money went by cause (each place's
// included), the own tasks MAX_TASKS counts, its settings card (rows of settings_rows.js that save themselves) and the
// recent wakes with their cause, where, how fast it answered, what the Safety Supervisor did and what each cost. The
// places themselves live on the Circles page; this tab reads `/api/places` only to open a wake's captured conversation
// in its place sheet. Facts come from `GET /api/consciousness`, with `/api/state` as the status fallback; a held own
// wake's block (consciousness_held_wake.js) takes that wake's controls from the page's latest `/api/state` snapshot.
// Wakes say when they are not reported; unknown money is never zero.
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';
import { statusMarkHtml } from './status_mark.js';
import { controlIcon } from './page_icons.js';
import { chipHtml } from './skill_presentation.js';
import { tr, tx, fmt, fmtInto, isEnglish } from './i18n.js';
import { failureText, normalizeConsciousness, readConsciousness, readConsciousnessFromState, readPlaces } from './consciousness_api.js';
import { autonomyOf } from './consciousness_autonomy.js';
import { CHECK_CHIPS, allowanceText, clockText, consciousnessMark, heldWake, modelRouteWords, safetyLevelOf, splitWakes, durationText, sendsAsHtml, usdText, wakePhaseText, wakeFactsText, wakeCheckChip, wakeCheckText, wakeCostText } from './consciousness_words.js';
import { createHeldWake, heldWakeView } from './consciousness_held_wake.js';
import { readStateSnapshot } from './state_snapshots.js';
import { mountChatMarkdown, enhanceChatMarkdown, destroyChatMarkdown } from './chat_markdown.js';
import { confirmAndSendRestart, costPresentationDetail } from './chat_activity.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { switchActionWords, switchReadingWords, turnConsciousness } from './consciousness_switch.js';
import { openCircles, openPlaceSheet } from './place_sheet.js';
import { openTaskReference, taskReferenceHtml } from './task_reference.js';
import { writeTextInPlace, writeTextNodeInPlace } from './selection_lifecycle.js';
import { CODECS, GUARDED_WRITERS, WRITERS, settingsSnapshot } from './settings_controls.js';
import { installedPackage } from './settings_policy.js';
import { mountTabSettings } from './dashboard.js';
import { liveDoor, livePageShown, mountLivePage, watchLivePage } from './live_pages.js';
import { whenName } from './evolution.js';

const SEP = ' · ';
const REFRESH_MS = 20000;
// A command waits this long for the runtime before the state is read again (the chip's Shade keeps the same beat).
const COMMAND_SETTLE_MS = 400;
// Its own time: the house brain glyph, beside the words that say it.
const OWN_GLYPH = controlIcon('brain', 14);
// Work running now: the house status mark's moving dots, in the surface's own ink.
const dots = () => statusMarkHtml('consciousness-mark', { shape: 'moving', hue: 'ink' });

// The wake range is refused before anything is sent when its shortest wait is above its longest, unless that is empty (no
// limit): the server would take it and wake at the shortest (runtime_limits.get_bg_wakeup_max_sec).
WRITERS.wakeRange = (row, value, options) => {
    const settings = settingsSnapshot();
    const range = options.only ? row.keys.map((key, i) => options.only.includes(key) ? value[i] : settings?.[key]) : value;
    if (range?.[1] !== '' && Number(range?.[0]) > Number(range?.[1])) {
        return { state: 'refused', effect: '', withheld: '', message: tx('The shortest wait is above the longest.'), code: 'invalid_value' };
    }
    // The untouched value participates in validation, not persistence. Its token still protects that comparison.
    const guards = Object.fromEntries(row.keys.filter((key) => settings?._meta?.tokens?.[key]).map((key) => [key, settings._meta.tokens[key]]));
    return WRITERS.generic(row, range, options.only && Object.keys(guards).length
        ? { ...options, ifUnchanged: { ...guards, ...options.ifUnchanged } } : options);
};
GUARDED_WRITERS.add('wakeRange');  // Undo's token and unset keys go to the generic write with the rest

/** Seconds as the words a person reads: minutes below an hour, hours from there. */
export function waitWords(seconds) {
    const value = Number(seconds);
    if (!Number.isFinite(value) || value <= 0) return '';
    const [amount, unit] = value < 3600 ? [+(value / 60).toFixed(1), 'minute'] : [+(value / 3600).toFixed(1), 'hour'];
    return `${amount} ${unit}${amount === 1 ? '' : 's'}`;
}

/** What the settings cards say from the last settings read besides their rows (dashboard.js `words`): the chosen level
 *  in its own sentence, the wake range in minutes or hours, and the values behind the doors: the allowance,
 *  the Safety level of its own life in the scale's words (consciousness_words.js SAFETY_LEVELS) and the evolution
 *  choice by its name. A key the document does not carry is not said. The model is the route its next wake takes
 *  (`route`: the consciousness read's `modelRoute`), in Costs' words; a slot's text alone does not say its lane. */
export function cardWords(settings, route = null) {
    const [min, max] = [waitWords(settings.OUROBOROS_BG_WAKEUP_MIN), waitWords(settings.OUROBOROS_BG_WAKEUP_MAX)];
    const stored = settings.OUROBOROS_CONSCIOUSNESS_DAILY_USD;
    const allowance = stored === undefined || stored === null || stored === '' ? NaN : Number(stored);
    const safety = safetyLevelOf(settings.OUROBOROS_CONSCIOUSNESS_SAFETY_MODE);
    return {
        OUROBOROS_CONSCIOUSNESS_AUTONOMY: { caption: autonomyOf(settings.OUROBOROS_CONSCIOUSNESS_AUTONOMY)?.note || '' },
        OUROBOROS_BG_WAKEUP: { caption: !min ? '' : settings.OUROBOROS_BG_WAKEUP_MAX === '' ? `It picks a moment at least ${min} ahead.`
            : !max ? '' : min === max ? `It wakes every ${min}.` : `It picks a moment between ${min} and ${max}.` },
        // The row names the limit as Costs does (a rolling 24 hours, never a calendar day), so its value is the sum alone.
        'consciousness-allowance': { value: !Number.isFinite(allowance) ? '' : Number.isInteger(allowance) ? `$${allowance}` : usdText(allowance) },
        'consciousness-model': { value: modelRouteWords(route), authored: true },  // the model's name, or words said there
        'consciousness-safety': { value: safety?.label || '',
            ...(safety?.value === 'full' ? { caption: 'Checks selected commands and edits. It does not inspect files a command loads or restrict program access.' } : {}) },
        'consciousness-evolution': { value: 'OUROBOROS_POST_TASK_EVOLUTION' in settings
            ? whenName(installedPackage(settings) ? [false] : CODECS.evolutionWhen.read(settings)) : '' },
    };
}

/** Active rows are explicitly marked by the producer; their phase may still be waiting. */
export function liveWake(snapshot) {
    return (snapshot.recentWakes || []).find((wake) => wake.live) || null;
}

// Translate the closed host template before inserting its inert values. Old composed sentences remain display-only; the
// words saved for this very sentence while it was keyed as a code still answer.
const phraseText = (text, notice) => !notice ? text
    : (!isEnglish() && tr(text, text, null, { passive: true })) || fmt(notice.template, notice.values);
export const coverageText = (snapshot) => phraseText(snapshot?.coverage || '', snapshot?.coverageNotice);

/** A headline the host fills with values (a time, an amount, a wake, a reason), rendered from its template; literal
 *  English where an older server sent a reason without one. Its values are not translation input. */
export function composedDetail(snapshot) {
    return snapshot.detailNotice || ['wake_rejected', 'wake_failed', 'allowance_unknown', 'owner_chat_unknown'].includes(snapshot.status)
        ? { text: phraseText(snapshot.detail, snapshot.detailNotice), composed: true } : null;
}

/** The alarm clock owns the headline, independently of the recent-wake list; `note` only when the host says what
 *  follows from its state (a held wake's allowance). */
export function headlineView(snapshot) {
    const outcome = composedDetail(snapshot);
    const composed = outcome?.composed === true;
    const text = outcome?.text ?? (snapshot.detail ? tx(snapshot.detail, snapshot.detail) : tr('task.phase.unknown', 'State unknown'));
    return { text, ...(composed ? { composed } : {}),
        position: snapshot.position ? tx(snapshot.position, snapshot.position) : '',
        ...(snapshot.detailNote ? { note: tx(snapshot.detailNote, snapshot.detailNote) } : {}), moving: snapshot.status === 'thinking' };
}

/** What its row says in either list, `{ text, owner }`: its position by meaning (owner 15.11, 5A), in the short words
 *  when a linked Ouroboros makes the whole longer than one line; the host's line while the next move is the owner's. */
export function consciousnessAnswer(snapshot) {
    const headline = headlineView(snapshot);
    const owner = consciousnessMark(snapshot).hue === 'owner';
    const position = snapshot.positionShort ? tx(snapshot.positionShort, snapshot.positionShort) : headline.position;
    const detail = owner || !position;
    return { text: detail ? headline.text : position, owner, ...(detail && headline.composed ? { composed: true } : {}) };
}

const causeWord = (row) => (row.cause === 'own' ? tr('task.title.own_time', 'Own time') : row.cause === 'started' ? tr('consciousness.started_work', 'Started work') : row.label || row.cause.replace(/^place:/, ''));
// The causes the host names in its own words; any other is a place, named as written.
const HOST_CAUSES = new Set(['own', 'started']);

/** Where the money of the rolling 24 hours went, for the headline card's Details: each cause that spent something,
 *  every place included (`host` when the words are the host's by its cause, never by what they say); and whether some
 *  calls have no price. */
export function spendDetails(snapshot) {
    const rows = snapshot.spendByCause.filter((row) => row.usd !== null && row.usd > 0)
        .map((row) => ({ words: causeWord(row), amount: usdText(row.usd), host: HOST_CAUSES.has(row.cause) }));
    const unpriced = snapshot.spendByCause.some((row) => row.unmeteredCalls > 0);
    return { rows, unpriced };
}

/** The own tasks MAX_TASKS counts, each with its cause; work the owner asked for never counts. */
export function countedRootsParts(snapshot) {
    if (snapshot.maxTasks === null && !snapshot.countedRoots.length) return null;
    const running = snapshot.countedRoots.length || snapshot.tasksRunning || 0;
    const head = snapshot.maxTasks !== null ? fmt('Its own tasks: {running} of {max}', { running, max: snapshot.maxTasks })
        : fmt('Its own tasks: {running}', { running });
    const names = snapshot.countedRoots.map((root) => `${root.title || root.taskId}${root.causeLabel ? ` (${root.causeLabel})` : ''}`);
    return { head, names };
}

export function countedRootsText(snapshot) {
    const parts = countedRootsParts(snapshot);
    return parts ? [parts.head, ...parts.names].join(' · ') : '';
}

/** The tab's headline card on the Dashboard tab body: the state in the host's words with its one status mark, the money
 *  of the last 24 hours and the own-task count as its meta, Start/Stop (and Restart when it cannot wake) beside them,
 *  and while it is on, that Stop also ends a running wake. A held own wake's state is its block's, under this head
 *  (consciousness_held_wake.js), so the head does not say it again; the card's Details follow (`summaryDetailsHtml`).
 *  Its doors (Costs, Models, Circles) are rows of the settings cards under it. `toggling` is the command just sent (its
 *  button says so until the next read). */
export function summaryHtml(snapshot, { hasSocket = true, toggling = '' } = {}) {
    const headline = headlineView(snapshot);
    const state = !headline.position ? '' : heldWake(snapshot) ? '' : headline.text;
    const note = headline.position && heldWake(snapshot) ? '' : headline.note;
    // The switch's gloss over its position by meaning; the host's state line beneath (owner 15.11, 5A).
    const kicker = snapshot.gloss ? `Consciousness · ${snapshot.gloss[0].toLowerCase()}${snapshot.gloss.slice(1)}` : 'Consciousness';
    const money = allowanceText(snapshot);
    const roots = countedRootsParts(snapshot);
    const mark = consciousnessMark(snapshot);
    const markHtml = mark.shape === 'none' ? '' : statusMarkHtml('consciousness-mark', mark);
    const busy = { read: switchReadingWords(), stop: 'Turning off…', start: 'Turning on…' }[toggling] || '';
    const toggle = snapshot.enabled === null ? '' : `<button type="button" class="btn btn-default btn-sm" data-cx-act="toggle" data-enabled="${snapshot.enabled ? '1' : '0'}"${hasSocket && !toggling ? '' : ' disabled'}>${busy || escapeHtml(switchActionWords(snapshot.enabled))}</button>`;
    const panicChoice = snapshot.enabled === true && snapshot.panicChoiceAvailable
        ? `<button type="button" class="btn btn-default btn-sm" data-cx-act="panic-choice"${hasSocket && !toggling ? '' : ' disabled'}>${toggling === 'read-panic' ? switchReadingWords() : escapeHtml(tr('consciousness.switch.allow_panic_resume', 'Allow Panic resume'))}</button>` : '';
    // It cannot wake until Ouroboros starts again: the next step is beside the words that say so.
    const restart = (snapshot.enabled || snapshot.savedOn) && snapshot.status === 'stopped'
        ? `<button type="button" class="btn btn-default btn-sm" data-cx-act="restart"${hasSocket ? '' : ' disabled'}>Restart</button>` : '';
    const skip = headline.composed ? ' data-i18n-skip' : '';
    return `<div class="dashboard-hero">
            <p class="dashboard-hero-kicker">${escapeHtml(kicker)}</p>
            <p class="dashboard-hero-figure consciousness-headline"${headline.position ? '' : skip}>${escapeHtml(headline.position || headline.text)}${markHtml}</p>
            ${state ? `<p class="dashboard-hero-meta consciousness-headline-state"${skip}>${escapeHtml(state)}</p>` : ''}
            ${note ? `<p class="dashboard-hero-meta consciousness-headline-note">${escapeHtml(note)}</p>` : ''}
            ${money ? `<p class="dashboard-hero-meta">${escapeHtml(money)}</p>` : ''}
            ${roots ? `<p class="dashboard-hero-meta">${escapeHtml(roots.head)}</p>` : ''}
            ${toggle || panicChoice || restart ? `<div class="dashboard-hero-actions">${restart}${panicChoice}${toggle}</div>` : ''}
        </div>`;
}

/** The headline card's Details, after the held wake's block: where the money went, the unpriced caveat and the own
 *  tasks' names. The host's words are its producer's (`data-i18n-skip`, said again on a language change), a place's
 *  and a task's names are written as they are (`data-i18n-authored`); the overlay says only the disclosure's label. */
export function summaryDetailsHtml(snapshot, { detailsOpen = false } = {}) {
    const spend = spendDetails(snapshot);
    const roots = countedRootsParts(snapshot);
    const details = [
        spend.rows.length ? `<dl class="dashboard-facts">${spend.rows.map((row) => `<dt ${row.host ? 'data-i18n-skip' : 'data-i18n-authored'}>${escapeHtml(row.words)}</dt><dd>${escapeHtml(row.amount)}</dd>`).join('')}</dl>` : '',
        spend.unpriced ? `<p class="consciousness-foot" data-i18n-skip>${escapeHtml(tr('consciousness.unpriced', 'Some calls have no price'))}.</p>` : '',
        roots?.names.length ? `<p class="consciousness-foot" data-i18n-authored>${escapeHtml(roots.names.join(' · '))}</p>` : '',
    ].join('');
    return details ? `<details class="ui-disclosure consciousness-details"${detailsOpen ? ' open' : ''}><summary>Details</summary>${details}</details>` : '';
}

/** One view of the card: authored line, whole note on request, factual phase and cost. */
export function wakeRowHtml(wake, { open = false } = {}) {
    const working = wake.phase === 'running' || wake.phase === 'working';
    const where = wake.cause === 'focus'
        ? `<span class="consciousness-wake-where" data-i18n-authored>${escapeHtml(wake.placeLabel)}</span>`
        : `<span class="consciousness-wake-own"><span class="place-glyph" aria-hidden="true">${OWN_GLYPH}</span>${escapeHtml(tr('task.title.own_time', 'Own time'))}</span>`;
    const duration = durationText(wake.startedAt, wake.endedAt);
    const sender = sendsAsHtml(wake.as);
    const counts = escapeHtml(wakeFactsText(wake));
    const checks = wake.checks.map(wakeCheckText).filter(Boolean);
    const flags = wake.checks.filter((check) => CHECK_CHIPS[check.chip]?.tone === 'warn')
        .map((check) => chipHtml(wakeCheckChip(check), 'warn')).join(' ');
    const cost = wakeCostText(wake);
    const note = wake.note ? `<p class="consciousness-wake-note-label">${escapeHtml(tr('consciousness.own_note', 'Its own note'))}</p>
        <div class="consciousness-wake-note ui-rich-content" data-i18n-authored>${escapeHtml(wake.note)}</div>` : '';
    const costDetail = costPresentationDetail(wake.cost.cost_presentation, wake.cost);
    // Main cards open in Main; a focus opens its captured conversation in the place sheet.
    const door = wake.chatId === 1 && wake.taskId ? taskReferenceHtml(wake.taskId)
        : wake.cause === 'focus' && wake.chatId ? `<button type="button" class="consciousness-inline-link ui-hit-area" data-cx-open-room="${wake.chatId}">${escapeHtml(tr('consciousness.open_room', 'Open the conversation'))} ↗</button>` : '';
    const line = wake.summary ? `<p class="consciousness-wake-summary" data-i18n-authored>${escapeHtml(wake.summary)}</p>`
        : wake.note ? `<p class="consciousness-wake-lead" data-i18n-authored>${escapeHtml(String(wake.note ?? '').trim())}</p>`
            : counts ? `<p class="consciousness-wake-facts is-line">${counts}</p>` : '';
    // Every word of the row is its producer's: translated here and said again on a language change (`sayWakeRowAgain`).
    return `<li class="consciousness-wake${wake.live ? ' is-live' : ''}" data-wake="${escapeHtml(wake.taskId)}" data-i18n-skip>
        <time class="consciousness-wake-time"${wake.startedAt ? ` datetime="${escapeHtml(wake.startedAt)}"` : ''}>${escapeHtml(clockText(wake.startedAt) || '—')}</time>
        <div class="consciousness-wake-main">
            <div class="consciousness-wake-head">${where}${sender ? SEP + sender : ''}${SEP}${escapeHtml(wakePhaseText(wake))}${working ? dots() : ''}${duration ? SEP + escapeHtml(duration) : ''}</div>
            ${line}${flags ? `<div class="consciousness-wake-checks">${flags}</div>` : ''}
            <details class="ui-disclosure consciousness-wake-more"${open ? ' open' : ''}><summary>${escapeHtml(tr('consciousness.details', 'Details'))}</summary>
                ${note}${counts ? `<p class="consciousness-wake-facts">${counts}</p>` : ''}
                ${checks.map((words) => `<p class="consciousness-wake-facts">${escapeHtml(words)}</p>`).join('')}
                ${costDetail ? `<p class="consciousness-wake-facts">${escapeHtml(tx(costDetail, costDetail))}</p>` : ''}
                ${cost ? '' : `<p class="consciousness-wake-facts">${escapeHtml(tr('consciousness.cost_unknown', 'Cost unknown'))}</p>`}${door}
            </details>
        </div>
        <span class="consciousness-wake-cost">${escapeHtml(cost)}</span>
    </li>`;
}

// A read that failed says so first, where the lists would be (the card owns the warning); the lists' scope is their
// caption, after them.
const wakesNoticeHtml = (wakes, coverage) => Array.isArray(wakes) ? ''
    : coverage ? `<p class="consciousness-foot ui-status" role="status" data-tone="warn" data-i18n-authored>${escapeHtml(coverage)}</p>`
        : `<p class="consciousness-copy">${escapeHtml(tr('consciousness.wakes_unavailable', 'This server does not report its recent wakes yet.'))}</p>`;
const wakesCaptionHtml = (wakes, coverage) => Array.isArray(wakes) && coverage
    ? `<p class="consciousness-foot" data-i18n-authored>${escapeHtml(coverage)}</p>` : '';

export const wakeGroupTitle = (group) => group === 'places' ? tr('consciousness.place_wakes', 'Wakes in places')
    : tr('consciousness.own_wakes', 'Its own wakes');
export const wakeGroupEmpty = (group) => group === 'places'
    ? tr('consciousness.no_place_wakes', 'No wakes in places in the last 48 h.')
    : tr('consciousness.no_own_wakes', 'No own wakes with a recorded model call in the last 48 h.');

export function wakesCardHtml(wakes, coverage = '', group = '') {
    if (!group) {
        const split = splitWakes(wakes);
        return `<div data-cx-wake-notice>${wakesNoticeHtml(wakes, coverage)}</div>`
            + ['own', 'places'].map((key) => `<section class="consciousness-wake-group" aria-label="${escapeHtml(wakeGroupTitle(key))}" data-cx-wake-group="${key}">${
            wakesCardHtml(Array.isArray(wakes) ? split[key] : null, coverage, key)}</section>`).join('')
            + `<div data-cx-wake-coverage>${wakesCaptionHtml(wakes, coverage)}</div>`;
    }
    const body = !Array.isArray(wakes) ? ''
        : !wakes.length ? `<p class="consciousness-copy" data-i18n-skip>${escapeHtml(wakeGroupEmpty(group))}</p>`
            : `<ol class="consciousness-wakes">${wakes.map((wake) => wakeRowHtml(wake)).join('')}</ol>`;
    return `<h3 class="dashboard-card-title" data-i18n-skip>${escapeHtml(wakeGroupTitle(group))}</h3>${body}`;
}

const roomUnavailable = () => tr('consciousness.room_unavailable', 'Conversation unavailable');
const drawnFrom = (doc, html) => {
    const template = doc.createElement('template');
    template.innerHTML = html;
    return template.content.firstElementChild;
};
// Each drawn row keeps the wake and the markup it was drawn from, so a language change says the facts the row shows,
// never those of a newer read an open row has not taken in yet.
const drawnRows = new WeakMap();
function noteDrawn(region, wakes) {
    const byId = new Map((Array.isArray(wakes) ? wakes : []).map((wake) => [wake.taskId, wake]));
    for (const row of region.querySelectorAll('[data-wake]')) {
        const wake = byId.get(row.dataset.wake);
        if (wake) drawnRows.set(row, { wake, html: wakeRowHtml(wake) });
    }
}

// Said again by kept_rows.js's rule for Activity's rows: what was drawn is compared with what is drawn now, never with
// the document, where the reader opened a fold, a note shows as Markdown or a press found a door unavailable. A part
// whose parts keep their shells is said part by part, and of the words between its parts only those that changed are
// written, in their own text nodes: a place, a name or a mark beside them stays the node it was, with a selection in
// it, whichever side of them a template puts its words. Unlike there, a part without parts takes its words in place,
// so a focused door or a fold's label stays the same node; a part whose parts changed is put in whole unless it holds
// a fold or the focus. Authored words are never said again.
const partsOf = (node) => [...node.children];
const sameShell = (a, b) => a.tagName === b.tagName && a.getAttributeNames().length === b.getAttributeNames().length
    && a.getAttributeNames().every((name) => b.getAttribute(name) === a.getAttribute(name));
// A node's text nodes between its parts: before the first, between each two, after the last.
function textsBetween(node) {
    const parts = partsOf(node), gaps = [[]];
    for (const child of node.childNodes) {
        if (child === parts[gaps.length - 1]) gaps.push([]);
        else if (child.nodeType === 3) gaps.at(-1).push(child);
    }
    return gaps;
}
const wordsOf = (texts) => texts.map((text) => text.data).join('');
function sayWordsBetween(live, was, now) {
    const [lives, wases, nows] = [live, was, now].map(textsBetween);
    nows.forEach((texts, at) => {
        const words = wordsOf(texts);
        if (words === wordsOf(wases[at])) return;
        const [kept, ...rest] = lives[at];
        rest.forEach((text) => text.remove());
        if (kept) writeTextNodeInPlace(kept, words, live.ownerDocument);
        else if (words) live.insertBefore(live.ownerDocument.createTextNode(words), partsOf(live)[at] || null);
    });
}
function sayAgain(live, was, now) {
    if (was.isEqualNode(now) || live.hasAttribute('data-i18n-authored')) return;
    const [lives, wases, nows] = [live, was, now].map(partsOf);
    if (!wases.length && !nows.length) { writeTextInPlace(live, now.textContent); return; }
    if (lives.length === nows.length && wases.length === nows.length
        && nows.every((part, at) => sameShell(wases[at], part))) {
        // The words between first: a part put in whole leaves `now` for the document.
        sayWordsBetween(live, was, now);
        nows.forEach((part, at) => sayAgain(lives[at], wases[at], part));
    } else if (!live.querySelector('details') && !live.contains(live.ownerDocument.activeElement)) {
        live.parentElement.insertBefore(now, live);
        live.remove();
    }
}

/** Say a drawn wake row's facts again in the current words: the signature its painter would now compare, or '' when the
 *  row says the same. */
function sayWakeRowAgain(row) {
    const drawn = drawnRows.get(row);
    const html = drawn ? wakeRowHtml(drawn.wake) : '';
    let signature = '';
    if (drawn && html !== drawn.html) {
        const now = drawnFrom(row.ownerDocument, html);
        signature = now.innerHTML;
        sayAgain(row, drawnFrom(row.ownerDocument, drawn.html), now);
        drawnRows.set(row, { wake: drawn.wake, html });
    }
    // A door its press found without a place keeps saying so.
    const unavailable = roomUnavailable();
    for (const door of row.querySelectorAll('[data-cx-open-room]')) {
        if (door.disabled && door.textContent !== unavailable) door.textContent = unavailable;
    }
    return signature;
}

/** Keyed rows: an open disclosure is a reading surface, retained until its reader closes it. */
export function paintWakeRows(region, wakes, coverage, opened, put, release = destroyChatMarkdown) {
    const group = region.dataset.cxWakeGroup || 'own';
    const list = region.querySelector('.consciousness-wakes');
    // Native toggle is queued: read the open property too when a refresh wins that race.
    for (const row of list?.children || []) if (row.querySelector('details')?.open) opened.add(row.dataset.wake);
    const scroller = region.closest('.dashboard-body');
    const reading = [...(list?.children || [])].find((row) => opened.has(row.dataset.wake));
    const top = reading?.getBoundingClientRect().top;
    const keepPosition = () => { if (scroller && reading?.isConnected) scroller.scrollTop += reading.getBoundingClientRect().top - top; };
    if (list && (wakes === null && coverage || reading && (!Array.isArray(wakes) || !wakes.length))) { keepPosition(); return; }
    if (!list || !Array.isArray(wakes) || !wakes.length) { put(region, wakesCardHtml(wakes, coverage, group)); noteDrawn(region, wakes); return; }
    const rows = new Map([...list.children].map((row) => [row.dataset.wake, row]));
    let before = list.firstElementChild;
    for (const wake of wakes) {
        let row = rows.get(wake.taskId);
        if (!row) {
            const html = wakeRowHtml(wake);
            row = drawnFrom(region.ownerDocument, html);
            drawnRows.set(row, { wake, html });
        } else if (!opened.has(wake.taskId)) {
            const html = wakeRowHtml(wake), drawn = drawnFrom(region.ownerDocument, html);
            put(row, drawn.innerHTML);
            row.className = drawn.className;
            drawnRows.set(row, { wake, html });
        }
        // Defer reordering existing rows while reading; moving a focused node drops its selection.
        if (row !== before && (!reading || !row.isConnected)) list.insertBefore(row, before);
        before = row.nextElementSibling;
        rows.delete(wake.taskId);
    }
    for (const [id, row] of rows) if (!opened.has(id)) { release(row); row.remove(); }
    keepPosition();
}

/** The tab's settings (dashboard.js mountTabSettings): the card "On its own" with what it does as rows that save
 *  themselves and its fold, then the doors of "Around it", so what concerns consciousness is reached from here. The
 *  allowance door opens its row in Costs and the evolution door its row on the Evolution tab; the model door opens its
 *  role in Models and the Safety door its row in Permissions and checks, both leading back here; its places are the
 *  Circles page. */
function mountSettingsCards(host, { state, openSettings, openDashboardTab, route }) {
    if (!host) return { paint() {}, dispose() {} };
    const doors = {
        'consciousness-allowance': () => openDashboardTab?.('costs', { row: 'OUROBOROS_CONSCIOUSNESS_DAILY_USD' }),
        'consciousness-model': () => openSettings?.('models/role/consciousness'),
        'consciousness-safety': () => openSettings?.('permissions', { row: 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE' }),
        'consciousness-places': () => openCircles(),
        'consciousness-evolution': () => openDashboardTab?.('evolution', { row: 'OUROBOROS_POST_TASK_EVOLUTION' }),
    };
    // The wake range reads "[shortest] to [longest] min" as its row draws a pair (settings_controls.js), unit included.
    return mountTabSettings(host, 'consciousness', { state, words: (settings) => cardWords(settings, route()), openDoor: (row) => doors[row.id]?.(),
        cards: [{ title: 'On its own', fold: 'More: conversations at once' },
            { title: 'Around it', rows: ['consciousness-model', 'consciousness-safety', 'consciousness-places', 'consciousness-evolution'] }] });
}

/** Mount the tab into its Dashboard panel: the one body both lists show (live_pages.js), which takes its own presses.
 *  `onTabAnswer` takes what its row says while the page is on screen, and null when it leaves. */
export function initConsciousnessDashboard({ mount, ws, state, openSettings, openDashboardTab: openTab, stateSnapshots = null, onTabAnswer = null,
    read = readConsciousness, readFallback = readConsciousnessFromState, readPlacesFn = readPlaces, openSheet = openPlaceSheet,
    markdown = { mount: mountChatMarkdown, enhance: enhanceChatMarkdown, destroy: destroyChatMarkdown } } = {}) {
    if (!mount) return { refresh: () => {}, destroy() {} };
    const openDashboardTab = liveDoor({ state, openSettings, openDashboardTab: openTab });  // Costs and Evolution, under this list
    // The tab's one root and scroller (style.css "The Dashboard tab body"); the settings cards are drawn once, and a
    // repaint of the tab only paints their rows' words again (the Model door reads the route this read published).
    mount.innerHTML = `<div class="dashboard-body scroll-fade-y consciousness-root">
            <p class="ui-status consciousness-read-status" role="status" data-cx-status></p>
            <section class="ui-card" aria-label="Consciousness"><div data-cx-summary><p class="consciousness-copy">Reading…</p></div>
                <div class="consciousness-held" data-cx-held></div><div data-cx-summary-details></div></section>
            <div class="dashboard-settings-cards" data-cx-settings></div>
            <section class="ui-card consciousness-card" aria-label="Recent wakes" data-cx-wakes></section>
        </div>`;
    const body = mount.firstElementChild;
    const unmount = mountLivePage('consciousness', { state, body });
    const regions = {
        status: mount.querySelector('[data-cx-status]'), summary: mount.querySelector('[data-cx-summary]'),
        held: mount.querySelector('[data-cx-held]'), details: mount.querySelector('[data-cx-summary-details]'),
        wakes: mount.querySelector('[data-cx-wakes]'),
    };
    let snapshot = null;
    const cards = mountSettingsCards(mount.querySelector('[data-cx-settings]'), { state, openSettings, openDashboardTab,
        route: () => snapshot?.modelRoute || null });
    // The page binds every `.scroll-fade-y` scroller once, after the panels mount (app.js).
    let generation = 0;
    let timer = 0;
    let destroyed = false;
    let automatic = null;  // the read the page made by itself, while it is out (refresh)
    const shown = () => !document.hidden && Boolean(livePageShown('consciousness'));

    // A refresh that found nothing new leaves a region's nodes alone, so focus and reading position stay.
    const opened = new Set();
    const notes = new Map();
    function releaseNotes(region) {
        for (const [note, text] of notes) if (region.contains(note)) {
            markdown.destroy(note);
            note.textContent = text;
            notes.delete(note);
        }
    }
    const painted = new WeakMap();
    const put = (region, html) => {
        if (painted.get(region) === html || region.innerHTML === html) return;
        painted.set(region, html);
        releaseNotes(region);
        region.innerHTML = html;
    };
    // The Start/Stop just sent: its button says so until a read made after the runtime's beat paints the state it reached
    // (the chip's Shade keeps the same rule, consciousness_status.js).
    let toggling = '';
    let toggledAt = 0;
    let detailsOpen = false;  // the headline card's Details stays as its reader left it across repaints
    // The held own wake's block, made at the first held wake: its words are this read's, its controls and the budget it
    // reads the work and accounting of the page's newest `/api/state` body. A failed or retired state read keeps the last
    // body's controls, disabled; while the two disagree on which wake is held, no block, and (shown) both are read again;
    // a block for a new task first asks the page for one fresh state read. A press re-checks its facts and reads both
    // again once it settles.
    let held = null;
    let stateBody = stateSnapshots?.latest?.() || null;  // the newest body that stood
    let standing = Boolean(stateBody);
    let heldTask = '';
    let rereading = false;
    const agrees = () => {
        if (!stateBody || !('bg_consciousness_state' in stateBody || 'bg_consciousness_enabled' in stateBody)) return true;
        const newest = normalizeConsciousness(stateBody.bg_consciousness_state || {}, { enabled: stateBody.bg_consciousness_enabled });
        return heldWake(newest) === heldWake(snapshot);
    };
    const heldNow = () => (snapshot && standing && agrees() ? heldWakeView(snapshot, stateBody) : null);
    async function readState() {
        const request = await stateSnapshots?.gate?.(true);
        if (request) await readStateSnapshot(stateSnapshots, request);
    }
    function paintHeld() {
        let view = snapshot ? heldWakeView(snapshot, stateBody) : null;
        const disagrees = Boolean(view) && !agrees();
        // While the panel is shown, a block for a new task asks the page for one fresh state read, and a held wake the
        // newest state does not name so asks for the state and this tab's read again, once, under one guard (a state
        // read already asked may land disagreeing: that still reconciles).
        if (view && shown()) {
            if (disagrees && !rereading) {
                rereading = true;
                void Promise.all([readState(), refresh({ auto: true })]).finally(() => { rereading = false; });
            } else if (!disagrees && view.taskId !== heldTask) void readState();
            heldTask = view.taskId;
        }
        if (!view) heldTask = '';
        if (disagrees) view = null;  // the newest state says otherwise: its words would describe a wake no longer held
        if (!view && !held) return;
        if (!held) {
            held = createHeldWake(regions.held.ownerDocument || document, { current: heldNow,
                connected: () => ws?.isConnected?.() !== false, confirmed: () => standing,
                refresh: () => Promise.all([readState(), refresh()]),
                openCosts: (row) => openDashboardTab?.('costs', row ? { row } : undefined) });
            regions.held.append(held.element);
        }
        held.paint(view);
    }
    const onState = () => {
        if (destroyed) return;
        const latest = stateSnapshots.latest?.() || null;
        standing = Boolean(latest);
        if (latest) stateBody = latest;
        paintHeld();
    };
    const unwatchState = stateSnapshots?.watch?.(onState) || (() => {});
    // On screen the row beside the page says this read, as the headline does; away, the lists read the app's state.
    const sayRow = () => { if (snapshot && shown()) onTabAnswer?.(consciousnessAnswer(snapshot)); };
    function paint() {
        cards.paint();  // the Model door says the route this read published
        if (snapshot) {
            put(regions.summary, summaryHtml(snapshot, { hasSocket: Boolean(ws?.send), toggling }));
            put(regions.details, summaryDetailsHtml(snapshot, { detailsOpen }));
            sayRow();
        }
        paintHeld();
        const wakes = snapshot?.recentWakes ?? null;
        const coverage = coverageText(snapshot);
        if (!regions.wakes.querySelector('[data-cx-wake-group]')) { put(regions.wakes, wakesCardHtml(wakes, coverage)); noteDrawn(regions.wakes, wakes); return; }
        put(regions.wakes.querySelector('[data-cx-wake-notice]'), wakesNoticeHtml(wakes, coverage));
        put(regions.wakes.querySelector('[data-cx-wake-coverage]'), wakesCaptionHtml(wakes, coverage));
        const split = splitWakes(wakes);
        for (const region of regions.wakes.querySelectorAll('[data-cx-wake-group]')) {
            paintWakeRows(region, wakes === null ? null : split[region.dataset.cxWakeGroup], coverage, opened, put, releaseNotes);
        }
    }

    // Say the headline from the held read. A language change leaves controls and unchanged
    // paragraphs mounted; it never runs the row painter or held-wake reconciliation.
    function sayHeadAgain() {
        const html = summaryHtml(snapshot, { hasSocket: Boolean(ws?.send), toggling });
        if (painted.get(regions.summary) === html) return;
        const live = regions.summary.querySelector('.dashboard-hero');
        if (!live) { put(regions.summary, html); return; }
        const template = live.ownerDocument.createElement('template');
        template.innerHTML = html;
        const next = template.content.firstElementChild;
        const actions = live.querySelector('.dashboard-hero-actions');
        const nextActions = next.querySelector('.dashboard-hero-actions');
        for (const button of actions?.querySelectorAll('[data-cx-act]') || []) {
            const word = nextActions?.querySelector(`[data-cx-act="${button.dataset.cxAct}"]`)?.textContent;
            if (typeof word === 'string' && button.textContent !== word) button.textContent = word;
        }
        const before = [...live.children].filter((node) => node !== actions);
        const after = [...next.children].filter((node) => node !== nextActions);
        after.forEach((node, at) => {
            const old = before[at];
            // Reword a compatible paragraph in place, including text beside the status mark. The reason inside a
            // composed sentence is literal; its selection survives even when the template on either side changes.
            if (old && sameShell(old, node)) { sayAgain(old, old, node); return; }
            live.insertBefore(node, old || actions);
            old?.remove();
        });
        for (const node of before.slice(after.length)) node.remove();
        painted.set(regions.summary, html);
    }

    // The card's Details from the held read, its host words said again where they stand: the fold, its label (the
    // overlay's) and the places' names keep their nodes.
    function sayDetailsAgain() {
        const html = summaryDetailsHtml(snapshot, { detailsOpen });
        const was = painted.get(regions.details), live = regions.details.firstElementChild;
        if (was === html) return;
        if (!was || !html || !live) { put(regions.details, html); return; }
        const doc = live.ownerDocument;
        sayAgain(live, drawnFrom(doc, was), drawnFrom(doc, html));
        painted.set(regions.details, html);
    }

    // The tab's read status: a failure is the host's template around its literal reason, kept so a language change says
    // it again (`fmtInto` keeps the overlay off the reason); "Reading…" is the overlay's. A sentence the status already
    // says is not written again: words written into a live status can be announced again.
    let statusPhrase = null;
    function sayStatus(phrase, words = '') {
        statusPhrase = phrase;
        if (phrase) {
            const { status } = regions;
            if (status.dataset.i18nFmt !== phrase.template || status.textContent !== fmt(phrase.template, phrase.values)) {
                fmtInto(status, phrase.template, phrase.values);
            }
            return;
        }
        delete regions.status.dataset.i18nFmt;
        regions.status.textContent = words;
    }

    const onLanguage = () => {
        if (destroyed) return;
        if (snapshot) {
            sayHeadAgain(); sayDetailsAgain(); sayRow();
            if (held && !held.element.hidden) held.sayAgain(heldWakeView(snapshot, stateBody));
        }
        if (statusPhrase) sayStatus(statusPhrase);
        for (const row of regions.wakes.querySelectorAll('[data-wake]')) {
            const signature = sayWakeRowAgain(row);
            if (signature) painted.set(row, signature);  // the next identical read leaves the row as said
        }
        const wakes = snapshot?.recentWakes ?? null, coverage = coverageText(snapshot);
        const notice = regions.wakes.querySelector('[data-cx-wake-notice]');
        const caption = regions.wakes.querySelector('[data-cx-wake-coverage]');
        if (notice) put(notice, wakesNoticeHtml(wakes, coverage));
        if (caption) put(caption, wakesCaptionHtml(wakes, coverage));
        for (const region of regions.wakes.querySelectorAll('[data-cx-wake-group]')) {
            const group = region.dataset.cxWakeGroup;
            const title = wakeGroupTitle(group);
            if (region.getAttribute('aria-label') !== title) region.setAttribute('aria-label', title);
            const heading = region.querySelector('.dashboard-card-title');
            if (heading && heading.textContent !== title) heading.textContent = title;
            const empty = region.querySelector('.consciousness-copy');
            if (empty) {
                const words = wakeGroupEmpty(group);
                if (empty.textContent !== words) empty.textContent = words;
            }
        }
    };

    // A read the page makes by itself (`auto`: its period, its return, a held wake the state disagrees on) ends when the
    // page or its window is put away (from when the page's state says so, before that is heard), before its fallback, its
    // words and its period; a read someone asked for (the page opened, even behind a hidden window, a press, a command's
    // settle) finishes behind them (#5037).
    async function refresh({ auto = false } = {}) {
        if (destroyed) return;
        const current = ++generation;
        automatic?.abort();  // a newer read stands
        const own = automatic = auto ? new AbortController() : null;
        const init = own ? { signal: own.signal } : {};
        const ended = () => destroyed || current !== generation || Boolean(own) && (own.signal.aborted || !shown());
        const earlier = Boolean(snapshot);
        sayStatus(null, earlier ? '' : 'Reading…');
        let next = null;
        let readError = '';
        try { next = await read(init); } catch (error) {
            if (ended()) return;  // a newer read stands, or this one ended: none reads the fallback for it
            // A server without the panel (404) is read from its state; any other failure keeps the painted rows and says so.
            const served = error?.status !== 404;
            if (served) readError = failureText(error);
            try {
                const state = await readFallback(init);
                // Without earlier rows, the failure is the lists' notice: the host's template, the error its literal value.
                next = served ? { ...state, recentWakes: snapshot?.recentWakes ?? null,
                    coverageNotice: snapshot?.recentWakes ? snapshot.coverageNotice
                        : { template: 'Recent wakes could not be read: {error}', values: { error: readError } },
                    coverage: snapshot?.recentWakes ? snapshot.coverage : `Recent wakes could not be read: ${readError}` } : state;
            } catch (fallbackError) { readError = failureText(fallbackError); }
        }
        if (ended()) return;
        if (next) snapshot = next;
        if (toggling && Date.now() - toggledAt >= COMMAND_SETTLE_MS) toggling = '';
        // One sentence per fact, each ending once: a reason that already ends its sentence gets no second full stop.
        const reason = /[.!?]$/.test(readError) ? readError : `${readError}.`;
        sayStatus(readError ? { template: earlier ? 'Could not read consciousness: {reason} Earlier values are shown.'
            : 'Could not read consciousness: {reason}', values: { reason } } : null);
        regions.status.dataset.tone = readError ? 'error' : '';
        paint();
        schedule();
    }

    // The period runs while the page is on screen in a window in view, and asks again when it fires: a window put away or
    // a page left reads nothing until the page is shown again, which reads once and resumes the period (#5037).
    function schedule() {
        clearTimeout(timer);
        if (!destroyed && shown()) timer = setTimeout(() => { if (shown()) void refresh({ auto: true }); }, REFRESH_MS);
    }
    const rest = () => { clearTimeout(timer); automatic?.abort(); };  // put away: the period stops, its read ends
    // After the runtime's beat a command is read where it shows: here, and in the page's state, which the lists' rows,
    // the chip and Activity speak from (the chip's Shade reads it so too, consciousness_status.js).
    async function readSettled() {
        await new Promise((resolve) => setTimeout(resolve, COMMAND_SETTLE_MS));
        if (!destroyed) await Promise.all([readState(), refresh()]);
    }

    const onToggle = (event) => {
        if (event.target.matches?.('.consciousness-details')) { detailsOpen = event.target.open; return; }
        if (!event.target.matches?.('.consciousness-wake-more')) return;
        const id = event.target.closest('[data-wake]').dataset.wake;
        if (event.target.open) {
            opened.add(id);
            const note = event.target.querySelector('.consciousness-wake-note');
            if (note && !notes.has(note)) {
                notes.set(note, note.textContent);
                markdown.mount(note, note.textContent);
                if (note.querySelector('.md-code-block, .md-mermaid, .md-chart, .md-table-wrap')) markdown.enhance(note);
            }
        } else { releaseNotes(event.target); opened.delete(id); paint(); }
    };
    const onClick = async (event) => {
        if (openTaskReference(event)) return;
        const roomDoor = event.target.closest('[data-cx-open-room]');
        if (roomDoor) {
            if (roomDoor.dataset.pending) return;  // one press at a time while the places are read
            // The places are read at the press: the conversation's place as it stands now, never an older list's.
            const chatId = Number(roomDoor.dataset.cxOpenRoom);
            roomDoor.dataset.pending = '1';
            let place = null, failed = null;
            try { place = (await readPlacesFn()).places.find((entry) => entry.rooms.some((room) => room.chatId === chatId)) || null; }
            catch (error) { failed = { template: 'Places could not be read: {reason}', values: { reason: failureText(error) } }; }
            finally { delete roomDoor.dataset.pending; }
            if (destroyed) return;
            if (failed) {  // the tab's status says so; the door stays for another try
                sayStatus(failed);
                regions.status.dataset.tone = 'error';
                return;
            }
            if (place) openSheet(place, { returnFocus: roomDoor, openRoomChatId: chatId });
            else if (roomDoor.isConnected !== false) { roomDoor.disabled = true; roomDoor.textContent = roomUnavailable(); }
            return;
        }
        const button = event.target.closest('[data-cx-act]');
        if (!button || button.disabled) return;
        const act = button.dataset.cxAct;
        if (act === 'restart') {
            // The house Restart (the chat header's): it confirms first and names the work it would interrupt.
            await confirmAndSendRestart({ openConfirmDialog, ws });
            return;
        }
        if (act === 'panic-choice') {
            toggling = 'read-panic';
            toggledAt = Number.POSITIVE_INFINITY;
            paint();
            const sent = await turnConsciousness('on', { ws, onRead: () => { toggling = ''; paint(); } });
            if (!sent) { toggling = ''; paint(); return; }
            toggling = 'panic';
            toggledAt = Date.now();
            paint();
            await readSettled();
            return;
        }
        if (act === 'toggle') {
            // The one switch (consciousness_switch.js: it names what changes first, then sends the same /bg as the
            // Activity row and the chip's Shade); the button says it is on its way until the read after the runtime's
            // beat paints the state it reached.
            const to = button.dataset.enabled === '1' ? 'off' : 'on';
            toggling = 'read';  // «Reading…» while the preview is read; a poll meanwhile keeps it
            toggledAt = Number.POSITIVE_INFINITY;
            paint();
            const sent = await turnConsciousness(to, { ws, onRead: () => { toggling = ''; paint(); } });
            if (!sent) { toggling = ''; paint(); return; }
            toggling = to === 'off' ? 'stop' : 'start';
            toggledAt = Date.now();
            paint();
            await readSettled();
        }
    };
    body.addEventListener('click', onClick);
    body.addEventListener('toggle', onToggle, true);
    // Shown by its tab or its Settings row (it reads), or by returning to the list that shows it (it reads in a window in view).
    const offShown = watchLivePage('consciousness', state, { hidden() { rest(); onTabAnswer?.(null); }, shown(how) {
        held?.sayAgain();  // the mounted body may have moved to another translation scope
        if (how === 'opened') void refresh(); else if (shown()) void refresh({ auto: true });
    } });
    // The window put away rests the page; brought back with the page on screen under either list, the page reads once.
    const onVisibility = () => { if (document.hidden) rest(); else if (livePageShown('consciousness')) void refresh({ auto: true }); };
    document.addEventListener('visibilitychange', onVisibility);
    window.addEventListener('ouro:language-changed', onLanguage);
    // The card's frame at once, before any read: the wake rows then always arrive through the keyed per-group painter.
    paint();
    if (shown()) void refresh({ auto: true });
    return {
        refresh,
        destroy() {
            destroyed = true;
            unwatchState();
            held?.destroy();
            cards.dispose();
            releaseNotes(body);
            rest();
            body.removeEventListener('click', onClick);
            body.removeEventListener('toggle', onToggle, true);
            offShown();
            document.removeEventListener('visibilitychange', onVisibility);
            unmount();
            window.removeEventListener('ouro:language-changed', onLanguage);
        },
    };
}
