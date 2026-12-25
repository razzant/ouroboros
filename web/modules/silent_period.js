/** The silence interval of a computer, and what it means for one running session there (docs/DESIGN.md §5 "Room work
 * status" › "A session on another computer"; Settings › Claudexor engines › a computer's page).
 *
 * - The owner chooses it per trusted computer BEFORE a session starts: how long a session there may keep running, and
 *   costing, after this Mac stops answering, and after a Panic or a Stop that is not confirmed. It applies to new
 *   sessions and continuations; a running session keeps the interval it started with, counted from its last renewal
 *   (`period_sec` of its facts).
 * - `policyView` and `sessionPolicyPresentation`: a running session's confirmed permission, its two choices and
 *   what to say about a press, from the session's own facts and its answer. No DOM or read ordering here.
 * - `createSilentPeriod`: the strip on a computer's page. A press writes at once (no Save, no dialog, no Undo: the
 *   endpoint answers the interval alone, never a receipt to undo against) through
 *   `POST /api/engine-connections/{name}/silent-period` with the three tokens of the settings read that is on screen,
 *   sent once and never retried. The choice shown is the one the next read confirms, never the one pressed, and the
 *   strip is its own confirmation: only a refusal, an unknown outcome or a warning speaks. */
import { MAC_NAME } from './computers.js';
import { fmt, tx } from './i18n.js';
import { intervalWrite, pendingIntervalChoices, settleIntervalWrite, writeInterval } from './settings_controls.js';
import { errorWords, setResult } from './ui_primitives.js';
import { escapeHtmlAttr as esc } from './utils.js';

export const SILENT_PERIOD_KEY = 'OUROBOROS_ENGINE_SILENT_PERIODS';
/** What a computer's new sessions get until the owner chooses: the first of the four. */
export const SILENT_PERIOD_DEFAULT_SEC = 900;
export const SILENT_PERIODS = Object.freeze([SILENT_PERIOD_DEFAULT_SEC, 3600, 7200, 14400]);
// A write is conditional on all three settings it reads: the computers, the trust bound to one of them, the intervals.
const TOKEN_KEYS = Object.freeze(['OUROBOROS_ENGINE_CONNECTIONS', 'OUROBOROS_ENGINE_TRUST', SILENT_PERIOD_KEY]);
const HALF_HOUR = 1800;
const finite = (value) => (value === null || value === undefined || value === '' || !Number.isFinite(Number(value)) ? null : Number(value));

/* ---- Words and times ------------------------------------------------------------------------------------------------ */

/** `{ n, unit }` of an interval: whole hours say hours, anything else minutes. */
export function periodParts(sec) {
    const total = finite(sec) > 0 ? finite(sec) : SILENT_PERIOD_DEFAULT_SEC;
    return total % 3600 === 0 ? { n: total / 3600, unit: 'h' } : { n: Math.round(total / 60), unit: 'min' };
}
export const periodLabel = (sec) => { const { n, unit } = periodParts(sec); return `${n} ${unit}`; };
/** The interval a running session started with; an older answer without one ran the default. */
export const sessionPeriod = (session) => (finite(session?.period_sec) > 0 ? finite(session.period_sec) : SILENT_PERIOD_DEFAULT_SEC);
/** The next whole half hour at or after `epochSec`. */
export const halfHourAfter = (epochSec) => Math.ceil(epochSec / HALF_HOUR) * HALF_HOUR;

/** "18:53" in this Mac's clock from epoch seconds; '' when unknown. */
export function hhmm(epochSec) {
    if (!Number.isFinite(Number(epochSec)) || epochSec === null) return '';
    const at = new Date(Number(epochSec) * 1000);
    return `${String(at.getHours()).padStart(2, '0')}:${String(at.getMinutes()).padStart(2, '0')}`;
}
/** "18:53:07": a confirmed deadline is said to its second (the contract's "stops no later than"). */
export function hhmmss(epochSec) {
    const minutes = hhmm(epochSec);
    return minutes && `${minutes}:${String(new Date(Number(epochSec) * 1000).getSeconds()).padStart(2, '0')}`;
}

const recordedEnd = (session) => (session?.confirmed && session.deadline_state !== 'unknown' ? session.ends_at ?? null : null);
export const confirmedEnd = (session) => (session?.pending_change?.state === 'unconfirmed' ? null : recordedEnd(session));
/** A Stop recorded here, including one owed by Panic, does not attest to delivery or exit there. */
export const stopAsked = (session) => Boolean(session?.stop_owed || session?.stop_requested);
export const lastKnownEnd = (session, panicked = false) => session?.listingStale || panicked || stopAsked(session)
    || ['unconfirmed', 'unknown'].includes(session?.change?.state);
export const lastDeadlineWords = (time) => fmt('Last confirmed deadline: {time}', { time });
export const STOP_PRICE = 'Remote work and charges may continue while the stop is unconfirmed.';
export const enforcingWords = (where) => fmt('{where} is stopping it: its deadline came', { where });

/** What ends this session by itself, conditionally: the engine's confirmed deadline and what it stops then, or that
 *  none is confirmed yet. */
export function endWords(session, where, { sentenceStart = false, panicked = false } = {}) {
    const end = confirmedEnd(session);
    if (!session?.listingStale && session?.engine_not_running) return fmt(sentenceStart ? 'Engine not running on {where} — work there may continue, not confirmed'
        : 'engine not running on {where} — work there may continue, not confirmed', { where });
    if (!session?.listingStale && session?.deadline_state === 'enforcing') return enforcingWords(where);
    if (end === null) return tx(sentenceStart ? 'Its end is not confirmed yet' : 'its end is not confirmed yet');
    const time = hhmm(end);
    if (lastKnownEnd(session, panicked)) return lastDeadlineWords(time);
    if (session.boundary === 'cgroup') return fmt('Permission ends at {time}; if the {where} engine is running, it stops this work', { time, where });
    return fmt(session.boundary === 'marker'
        ? 'Permission ends at {time}; the {where} engine then stops only its marked processes, and work started through other services may go on'
        : 'Permission ends at {time}; whether the {where} engine then stops all of this work is not confirmed', { time, where });
}

/** What a running session's two controls offer now. `chosen`: the policy its engine confirmed, else null (nothing
 *  confirmed selects nothing). `offer`: where "Finish on its own" would end, the next half hour at least `max(2 h,
 *  interval + 1 h)` from now, rounded up BEFORE the session's own bound (`bound_at`) caps it. `capped`: that bound
 *  shortened the offer. `shared`: the bound falls within one more interval, so Stop and Finish would both end there and
 *  finishing could never reach further than stopping. `inherited`: its deadline belongs to the session that started
 *  it, which no press here changes. */
export function policyView(session, nowSec = Date.now() / 1000) {
    const period = sessionPeriod(session);
    const bound = finite(session?.bound_at);
    const open = halfHourAfter(nowSec + Math.max(2 * 3600, period + 3600));
    return {
        period, bound, offer: bound === null ? open : Math.floor(Math.min(open, bound)),
        chosen: session?.confirmed === true && (session.policy === 'stop' || session.policy === 'finish_until') ? session.policy : null,
        capped: bound !== null && bound < open, shared: bound !== null && bound <= nowSec + period,
        inherited: session?.deadline_origin === 'inherited',
    };
}

const titleWords = () => fmt('If {computer} goes silent', { computer: MAC_NAME });

/** "Stop after 15 min", "Stop after 2 h": the interval is the session's own. `capped` names an upper bound when the
 *  task ends it no later than this interval would. */
function stopWords(period, capped) {
    const { n, unit } = periodParts(period);
    return fmt(capped ? (unit === 'h' ? 'Stop within {n} h' : 'Stop within {n} min') : (unit === 'h' ? 'Stop after {n} h' : 'Stop after {n} min'), { n });
}
/** An offered or confirmed end in minutes; a press keeping Finish names its own proposed cutoff to the second. */
function finishWords(until, { seconds = false } = {}) {
    return until ? fmt('Finish on its own until {time}', { time: seconds ? hhmmss(until) : hhmm(until) }) : tx('Finish on its own');
}
const parenthetical = (value) => (value ? ` (${value})` : '');
/** Sentences said one after another in one line: each but the last closed, none closed twice. */
const sentences = (...parts) => parts.filter(Boolean)
    .map((text, at, all) => (at < all.length - 1 && !/[.!?…]$/.test(text) ? `${text}.` : text)).join(' ');

/** The recorded press: kept for the next renewal or sent without an answer (never claim sent), unknown, or refused. A
 *  session whose end is inherited takes no renewal of its own, and copies of its record that nothing orders
 *  (`unordered`) cannot say whether a press is still held, so neither says a press may still apply. */
function changeWords(change, period, { capped = false, inherited = false, unordered = false, stopped = false } = {}) {
    if (!change || typeof change !== 'object' || !change.state) return unordered ? tx('What holds there is not known yet; the next read says.') : '';
    const what = change.policy === 'finish_until' ? finishWords(change.finish_until) : stopWords(period, capped);
    const at = change.at ? ` ${fmt('at {time}', { time: hhmm(change.at) })}` : '';
    if (change.state === 'unknown') return fmt('{what}, asked{at}: whether it applied there is not known; the deadline there has moved on since.', { what, at });
    if (change.state === 'not_applied') return fmt('{what}, asked{at}: not applied there{detail}.', { what, at, detail: parenthetical(change.code) });
    if (unordered || change.state !== 'unconfirmed') return fmt('{what}, asked{at}: what became of it there is not known yet; the next read says.', { what, at });
    return fmt(inherited ? '{what}, asked{at}: not confirmed there.'
        : stopped ? '{what}, asked{at}: not confirmed there yet; if already sent, it may still take effect.'
            : '{what}, asked{at}: not confirmed there yet; it may still take effect.', { what, at });
}

// Outcomes that did not move the deadline (remote_deadline.change_policy). A settled one never will by itself;
// after the others the session's record may still hold the press for its next renewal.
const PRESS_REASONS = {
    terminal: 'it has ended there',
    stopping: 'its Stop was asked',
    unbound: 'this computer cannot prove which engine and store it runs on',
    inherited: 'its end is inherited from the session that started it',
    unreachable: 'its computer did not answer',
    conflict: 'the deadline there changed meanwhile',
    enforcing: 'its deadline came, and it is being stopped there',
    unknown: 'its deadline there is in a state this computer does not know',
    record_unavailable: 'its engine could not save it',
    pending: 'an earlier change there is still unconfirmed',
    clock_unknown: "its engine's clock is not measured yet",
    refused: 'its engine refused it',
};
const SETTLED = new Set(['terminal', 'stopping', 'unbound', 'inherited']);

function localWriteRefusal(error) {
    const status = Number(error?.status);
    // A 408 can come from an intermediary without proving the write was refused.
    return status >= 400 && status < 500 && status !== 408;
}

/** Without an answer's `view`, whether a press can have changed the confirmed choice or deadline already on screen.
 * `record_busy` spans both registration and failures after registration; it cannot vouch for the older record. */
export function pressMayHaveMoved(note) {
    return 'error' in note ? !localWriteRefusal(note.error) : !Object.hasOwn(PRESS_REASONS, note.answer?.outcome);
}

/** A confirmed result or an answer with `view` lets the record speak. Otherwise only a settled outcome is said as
 *  "not applied", and only a result that proves it left is said as sent. */
function pressWords(answer) {
    const outcome = answer?.outcome;
    if (!answer || answer.view || outcome === 'set') return '';
    const detail = parenthetical(answer.message || answer.code);
    if (outcome === 'record_busy') {
        return fmt('Not confirmed: the change may already have applied or may still take effect{detail}. The next read says what holds there.', { detail });
    }
    if (outcome === 'unconfirmed') {
        return fmt('Not confirmed: whether it reached its computer is not known{detail}; the next read says what holds there.', { detail });
    }
    if (outcome === 'moved') {
        return fmt('Sent, not confirmed: the deadline there moved on before this computer read it back{detail}; whether it applied is not known.', { detail });
    }
    const reason = PRESS_REASONS[outcome];
    if (typeof reason !== 'string') return '';
    return fmt(SETTLED.has(outcome) ? 'Not applied: {reason}{detail}.' : 'Not applied yet: {reason}{detail}; the next read says what holds there.',
        { reason: tx(reason), detail });
}

/** A press's `{ text, tone, alone }`: danger for a local or settled refusal, warn while it may still be held or may
 *  have reached its engine. Say it alone unless the local refusal proves it registered nothing: any other answer
 *  without the record may have replaced the earlier press. */
export function pressNote(note) {
    if (!note) return { text: '', tone: '', alone: true };
    if ('error' in note) {
        const why = String(note.error?.message || note.error || '');
        return localWriteRefusal(note.error) ? { text: fmt('Not applied: {why}', { why }), tone: 'danger', alone: false }
            : { text: fmt('Not confirmed: its answer did not come{detail}; the next read says what holds there.', { detail: parenthetical(why) }),
                tone: 'warn', alone: true };
    }
    const text = pressWords(note.answer);
    return { text, tone: !text ? '' : SETTLED.has(note.answer?.outcome) ? 'danger' : 'warn', alone: true };
}

const OPPOSITE = { stop: 'finish_until', finish_until: 'stop' };
/** Press the confirmed choice to supersede a still-held opposite one: Stop as such, Finish with the saved cutoff,
 *  capped by the recorded end and the task's bound (whole seconds, still to come). Even an end too old to show may
 *  tighten the press. Never use the rolling offer. */
function keepOffer(session, policy, end, nowSec, pending) {
    if (!policy.chosen || session.unordered || ![session.change, pending].some((change) =>
        change?.state === 'unconfirmed' && change.policy === OPPOSITE[policy.chosen])) return null;
    if (policy.chosen === 'stop') return { policy: 'stop' };
    const saved = session.finish_until;
    if (typeof saved !== 'number' || !Number.isFinite(saved)) return null;
    const until = Math.floor(Math.min(saved, ...[end, policy.bound].filter(Number.isFinite)));
    return until > nowSec ? { policy: 'finish_until', finish_until: until } : null;
}

/** Project the two controls, current permission and press feedback. A pending press, a Stop asked, a deadline being
 * enforced or an end inherited from the session that started it rests both controls; Finish also rests when it cannot
 * reach further than Stop, unless it is already chosen. The confirmed choice owns the label and selection; a request to
 * keep it carries its own cutoff. An inherited end is said as what it is, never as this session's own interval. Over a
 * confirmed Finish, the guidance says that Stop, renewed while this Mac answers, can run past its cutoff (up to the task's
 * bound when one is known). */
export function sessionPolicyPresentation(session, { where, nowSec, asking = false, panicked = false, note }) {
    const policy = policyView(session, nowSec);
    const end = confirmedEnd(session);
    const stopped = stopAsked(session);
    const enforcing = session?.deadline_state === 'enforcing';
    const fixed = stopped || panicked || enforcing || policy.inherited;
    const blocked = asking || fixed;
    const showChange = !asking && !enforcing && !(note?.text && note.alone);
    const pending = showChange && !session.unordered && session.pending_change?.state === 'unconfirmed' ? session.pending_change : null;
    const keep = blocked || !showChange ? null : keepOffer(session, policy, recordedEnd(session), nowSec, pending);
    const stopLabel = policy.inherited ? tx('Stop at the deadline of the session that started it') : stopWords(policy.period, policy.shared);
    // A confirmed inherited end is the first control's, whatever policy the record keeps: no press here reaches it.
    const chosen = policy.inherited ? (session.confirmed === true ? 'stop' : null) : policy.chosen;
    const finishSelected = chosen === 'finish_until';
    const choices = [
        { name: 'stop', label: stopLabel },
        fixed ? { name: 'finish_until', label: finishWords(null) }
            : { name: 'finish_until', label: finishWords(finishSelected ? end : policy.offer), until: finishSelected ? keep?.finish_until : policy.offer },
    ].map((choice) => {
        const selected = chosen === choice.name;
        return { ...choice, selected, keep: selected && Boolean(keep),
            disabled: blocked || (choice.name === 'finish_until' && policy.shared && !selected) };
    });
    // Stop is renewed while this Mac answers, up to the task's bound: over a confirmed Finish cutoff it can run longer.
    const cutoff = finishSelected ? finite(session.finish_until) ?? end : null;
    const lengthens = !blocked && cutoff !== null && (policy.bound === null || policy.bound > cutoff);
    const clock = policy.bound !== null && hhmm(cutoff) === hhmm(policy.bound) ? hhmmss : hhmm;
    const longer = lengthens ? fmt('Choosing Stop renews its permission while {mac} answers, so it can run past {time}.',
        { mac: MAC_NAME, time: clock(cutoff) }) : '';
    const limit = policy.inherited ? tx('Its end is inherited from the session that started it; these choices do not change it.')
        : policy.bound !== null && (lengthens || policy.capped) ? fmt("This task's time limit is {time}.", { time: clock(policy.bound) }) : '';
    const ends = endWords(session, where, { sentenceStart: true, panicked });
    const scope = session.listingStale ? tx('The current permission could not be checked.') : fixed ? '' : tx('Applies to this running session now.');
    const guidance = sentences(scope, `${ends}.`, longer, limit);

    // The latest press and an earlier still-live command can both matter after a definitive refusal.
    const say = (change) => changeWords(change, policy.period, { capped: policy.shared, inherited: policy.inherited, unordered: session.unordered === true, stopped });
    const held = showChange ? say(session.change) : '';
    const earlier = pending ? fmt('Earlier choice: {change}', { change: say(pending) }) : '';
    const kept = keep ? fmt('To keep {choice} instead, press it.', {
        choice: keep.policy === 'stop' ? stopLabel : finishWords(keep.finish_until, { seconds: true }),
    }) : '';
    const stop = stopped ? tx('Stop recorded here. An extension already sent can still take effect.')
        : panicked ? tx('Panic pressed; receipt unconfirmed.') : '';
    const text = asking ? sentences(stop, tx(stop ? 'Permission change awaiting its reply.' : 'Applying…'))
        : sentences(stop, note?.text, held, earlier, kept);
    const tone = asking ? '' : note?.text ? note.tone : !(held || earlier) ? '' : session.change?.state === 'not_applied' ? 'danger' : 'warn';
    return { title: titleWords(), choices, guidance, result: { text, tone } };
}

/** What a computer's page says about the price of a long interval, before it is chosen. */
export const silentPriceWords = (label) => `${fmt('Work and charges on {computer} can continue for this long from the last renewal, even after an unconfirmed Stop or Panic.',
    { computer: label })} ${fmt('Applies to new sessions and continuations. Running sessions keep their own interval.')}`;
const choiceLabel = (sec) => (sec === SILENT_PERIOD_DEFAULT_SEC ? `${periodLabel(sec)} (default)` : periodLabel(sec));

/* ---- The strip on a computer's page --------------------------------------------------------------------------------- */

const saveMayLand = (choices) => choices.length === 1
    ? fmt('The {interval} save timed out and may still take effect after a read. Reopen this page to check the interval before relying on it.',
        { interval: { own: periodLabel(choices[0]) } })
    : tx('A timed-out save may still take effect after a read. Reopen this page to check the interval before relying on it.');

/**
 * `page` is the computer's page: `id` (its element-id prefix), `root()`, `name()`, `label()`, `subject()` (the saved
 * destination and trust), `settings()` (the read on screen), `trusted()`, `busy()`, `gone()`, `paint()` and `reread()` (reads the
 * settings again, repaints and answers whether it read). The page rests its own actions while `pending()` is true.
 * Also answers `rowHtml()` for the card, `paint()` after any change of the page, `press(control)` for a click.
 * The write is the shared Settings writer's (settings_controls.js `writeInterval`), kept by the saved subject and never
 * by this page: a page opened again while it is out holds still the same way, reads the settings again once it is
 * answered and says how it ended; nothing is sent again.
 * The title and the meta line are composed with the computers' names, so they are said by `fmt` and the overlay leaves
 * them alone (`data-i18n-fmt`); every paint says them again in the language of the moment.
 */
export function createSilentPeriod({ page, api }) {
    const find = (selector) => page.root()?.querySelector(selector);
    const say = (node, text) => { if (node && node.textContent !== text) node.textContent = text; };
    let shown = { value: null, ready: false };  // the read on screen: its recipient, value and their write tokens
    let held = null;      // a press ended and its reread did not: the older snapshot, and the value only a 200 answer can vouch for (else null)
    let pressing = 0;     // the value this page is about to hand to the shared writer
    let watched = null;   // the shared write of this page's subject that it holds still for, until its reread is done
    let line = null;      // what the last press said, kept across repaints: { text, tone, details, authored, snapshot (the read it spoke on) }

    const rowHtml = () => `<div class="ui-row settings-row" data-kind="strip" data-wide data-silent-row>
        <p class="ui-row-title" id="${esc(page.id)}-silent" data-silent-title data-i18n-fmt>${esc(titleWords())}</p>
        <div class="ui-row-meta"><span id="${esc(page.id)}-silent-meta" data-silent-meta data-i18n-fmt></span></div>
        <div class="ui-row-actions"><div class="ui-segment-group" role="radiogroup" data-silent-group aria-labelledby="${esc(page.id)}-silent" aria-describedby="${esc(page.id)}-silent-meta">${
    SILENT_PERIODS.map((sec) => `<button type="button" class="ui-segment" role="radio" aria-checked="false" data-silent-period="${sec}" disabled>${esc(choiceLabel(sec))}</button>`).join('')}</div></div>
        <span class="ui-result settings-row-result" data-silent-result role="status" aria-live="polite"></span></div>`;

    // A throw while this page painted: the strip says so in its own slot, and nothing is sent again.
    const report = (error) => {
        if (page.gone()) return;
        line = { text: 'Could not update this view. Reopen this page.', tone: 'warn', details: String(error), snapshot: page.settings() };
        paintLine(pendingIntervalChoices(page.subject()));
    };

    // Ordinary replies speak on one snapshot. A save that can still land is carried by the writer, across Back too.
    function paintLine(choices) {
        const result = find('[data-silent-result]');
        if (!result) return;
        if (line?.snapshot && line.snapshot !== page.settings()) line = null;
        const warning = choices.length ? saveMayLand(choices) : '';
        const signature = line ? `${line.tone}|${line.text}|${line.details || ''}|${line.authored ? 1 : 0}|${warning}` : warning;
        if ((result.dataset.silentLine || '') === signature) return;
        result.toggleAttribute('data-i18n-fmt', Boolean(warning && !line));
        setResult(result, line || { text: warning, tone: 'warn' });
        if (line && warning) {
            const note = result.ownerDocument.createElement('span');
            note.setAttribute('data-i18n-fmt', '');
            note.textContent = ` ${warning}`;
            result.insertBefore(note, result.querySelector('details'));
        }
        result.dataset.silentLine = signature;
    }

    function paint() {
        shown.ready = false;
        const group = find('[data-silent-group]');
        if (!group) return;
        const settings = page.settings();
        const name = page.name();
        const subject = page.subject();
        if (shown.subject !== subject) pendingIntervalChoices(shown.subject, null);
        const write = intervalWrite(subject);
        follow(write);
        const writing = pressing || watched?.sec || 0;
        const tokens = settings?._meta?.tokens;
        const periods = settings?._meta?.engine_silent_periods;
        const listed = periods && Object.hasOwn(periods, name) ? finite(periods[name]) : null;
        const stale = Boolean(held) && held.snapshot === settings;
        const trusted = page.trusted();
        const value = !trusted ? null : stale ? held.value : listed > 0 ? listed : null;
        const complete = Boolean(tokens) && TOKEN_KEYS.every((key) => Object.hasOwn(tokens, key) && typeof tokens[key] === 'string' && tokens[key]);
        const ready = !writing && !stale && subject !== null && value !== null && complete && !page.busy();
        // Hold the confirmed choice while a write waits; keep the focused radio mounted and focusable.
        for (const button of group.querySelectorAll('[data-silent-period]')) {
            const sec = Number(button.dataset.silentPeriod);
            button.disabled = !ready && !writing;
            if (writing) button.setAttribute('aria-disabled', 'true'); else button.removeAttribute('aria-disabled');
            button.setAttribute('aria-checked', String(value === sec));
            button.classList.toggle('active', value === sec);
            if (writing === sec) button.setAttribute('aria-busy', 'true'); else button.removeAttribute('aria-busy');
        }
        if (writing) group.setAttribute('aria-busy', 'true'); else group.removeAttribute('aria-busy');
        const label = page.label();
        say(find('[data-silent-title]'), titleWords());
        say(find('[data-silent-meta]'), !trusted
            ? fmt('Choose it once {computer} is trusted. Until then no session starts there.', { computer: label })
            : periods && listed === null && !stale ? fmt('Changing the interval requires trust saved in Settings. Reopen this page to check again.')
            : value === null || !complete ? fmt('Not offered: the saved interval could not be read. Reopen this page to try again.')
                : stripPriceWords(label, value));
        paintLine(pendingIntervalChoices(subject, { value: listed, tokens }));
        shown = { settings, name, subject, value, ready, tokens: ready ? Object.fromEntries(TOKEN_KEYS.map((key) => [key, tokens[key]])) : null };
    }

    // A write of this subject that no page has said yet, pressed here or before this page opened: hold still while it
    // is out, then read the settings again and say how it ended. A page gone first says nothing; the next one says it.
    function follow(write) {
        if (!write || write.seen || watched || pressing) return null;
        watched = write;
        line = { text: 'Saving…', tone: 'muted' };
        return settle(write).catch(report);
    }

    async function settle(write) {
        let read = false;
        try {
            await write.done;
            if (!page.gone()) read = await page.reread();
        } catch {
            // The page threw while it drew that read: it counts as none, and the strip rests until a read says what holds.
        } finally {
            watched = null;
            shown.ready = false;
            if (!page.gone()) {
                const outcome = outcomeOf(write);
                write.seen = true;
                settleIntervalWrite(write, outcome === 'timeout' && write.subject === page.subject());
                finish(write.subject, write.sec, outcome, read);
            }
        }
    }

    // One press: handed once to the shared writer with the tokens of the read on screen. A refusal or a lost answer is
    // never retried; the page reads the settings again and the strip shows only what that read confirms.
    async function write(sec) {
        if (pressing || watched || !shown.ready || shown.settings !== page.settings() || !SILENT_PERIODS.includes(sec) || sec === shown.value) return;
        const before = shown;
        pressing = sec;
        line = { text: 'Saving…', tone: 'muted' };
        try {
            page.paint();
        } catch (error) {
            pressing = 0;
            shown.ready = false;
            if (!page.gone()) finish(before.subject, sec, { refused: { text: 'Could not show the saved connection. Reopen this page.', tone: 'warn', details: String(error) } }, false);
            return;
        }
        const sent = writeInterval({ subject: before.subject, name: before.name, sec, tokens: before.tokens }, api);
        pressing = 0;
        await follow(sent || intervalWrite(before.subject));
    }

    function finish(subject, sec, outcome, read) {
        const snapshot = page.settings();
        const replaced = subject !== page.subject();
        // Even an exact 200 vouches only for the recipient of that POST, never a replacement with the same name.
        if (!read) held = { snapshot, value: !replaced && outcome === 'saved' ? sec : null };
        const reopen = 'Settings could not be read again; reopen this page.';
        const unclear = 'Not confirmed: no clear answer came.';
        const said = replaced ? { text: `${outcome === 'saved' ? 'Saved for the previous connection. ' : ''}The saved connection or its trust changed. Review the current connection before choosing again.`, tone: 'warn' }
            : outcome === 'saved' ? (!read ? { text: 'Saved, but Settings could not be read again. Reopen this page to change it.', tone: 'warn' }
            : shown.value === sec ? null : { text: 'Saved. The strip now shows a different choice.', tone: 'warn' })
            : outcome === 'changed' ? { text: read ? 'Changed on another device. This is the current value.' : `Changed on another device. ${reopen}`, tone: 'warn' }
                : outcome === 'timeout' ? null  // the shared write carries the warning until the read settles it
                : outcome === 'unknown' ? (read && shown.value === sec ? null  // the read itself confirms it
                    : { text: read ? `${unclear} The strip shows what is saved.` : `${unclear} ${reopen}`, tone: 'warn' })
                    : outcome.refused;
        line = said && { ...said, snapshot };  // a newer read than this one clears it
        page.paint();
    }

    return { rowHtml, paint, pending: () => Boolean(pressing || watched),
        press: (control) => write(Number(control?.dataset?.silentPeriod)).catch(report) };
}

/** How the write answered: `saved`, `changed` (another device's write came first), `{ refused }` (nothing was saved),
 *  `timeout` (the server left the write running, so it may land even after the next read) or `unknown`. */
function outcomeOf(write) {
    if (!('error' in write)) return write.answer?.period_sec === write.sec ? 'saved' : 'unknown';
    const { error } = write;
    const body = error?.body && typeof error.body === 'object' ? error.body : {};
    const status = Number(error?.status);
    return status === 409 && body.code === 'settings_changed_elsewhere' ? 'changed'
        : status === 503 && body.code === 'settings_save_timeout' && body.saved === null ? 'timeout'
        : body.saved === false || localWriteRefusal(error) ? { refused: errorWords(error, { authored: 'server' }) } : 'unknown';
}

/** If only the page is cut off, the Mac may still be renewing. */
const stripPriceWords = (label, value) => [silentPriceWords(label),
    SILENT_PERIODS.includes(value) ? '' : fmt('It is {interval} now.', { interval: { own: periodLabel(value) } }),
    fmt('If only this page loses its connection, {mac} may still renew permission.', { mac: MAC_NAME })].filter(Boolean).join(' ');
