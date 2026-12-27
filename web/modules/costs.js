import { formatLimitUsd, formatUsd, number } from './storage_format.js';
import { coverageLine, leftLine, limitFigures, monthPresentation, optionalFiniteNumber } from './limit_words.js';
import { apiFetch, withinRequestLifetime } from './api_client.js';
import { sendingTimeZone } from './client_surface.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { escapeHtmlAttr } from './ui_primitives.js';
import { fmt, translateString } from './i18n.js';
import { CODECS, GUARDED_WRITERS, HIDDEN_WHEN, WRITERS, bindSettingRows, paintWithRow, readSettings, settingsRow, settingsSnapshot, shownToken } from './settings_controls.js';
import { rowById, rowsOf } from './settings_rows.js';
import { readStateSnapshot } from './state_snapshots.js';
import { statusMarkHtml } from './status_mark.js';
import { API_PROVIDER_LABELS, harnessPresentation } from './harness_presentation.js';
import { readConsciousness, readConsciousnessFromState } from './consciousness_api.js';
import { allowanceCoverage, allowanceHold, allowanceText, heldWake, modelRouteWords, monthRules, mountedAdvice,
    wakeResumeRoomWords } from './consciousness_words.js';
import { openTaskReference, sayTaskReferenceAgain, taskReferenceHtml } from './task_reference.js';
import { mountCostMonth } from './cost_month.js';
import { mountCostPeriod } from './cost_period.js';
import { purposeWord } from './cost_breakdown_presentation.js';
import { mountCostProjectDays } from './cost_project_days.js';
import { mountCostsWidgets } from './costs_widgets.js';
import { READ_OK, STATUS_READ_LIFETIME_MS, accountRows, facetReadState } from './claudexor_status_store.js';
import { humanizeResetAt, needsSignIn, quotaSummary } from './harness_accounts.js';
import { liveDoor, livePageShown, mountLivePage, watchLivePage } from './live_pages.js';
import { controlIcon, doorSignHtml } from './page_icons.js';
import { spendGapsWords } from './route_editor_primitives.js';
import { patchMarkupRows, patchRows, writeHtml, writeText as write } from './kept_rows.js';
import { writeTextInPlace } from './selection_lifecycle.js';

// The limits card is rows of settings_rows.js (their home is this tab), drawn and written by settings_controls.js: each
// saves itself and says what happened. The consciousness allowance has its one editor here (owner, 10 Nov 2026: moved
// from Settings with the spend it counts); its 0 is a real choice (it may not spend).
const LIMITS_PAGE = 'costs';
const TOTAL_KEY = 'TOTAL_BUDGET';
const MONTH_KEY = 'OUROBOROS_MONTHLY_BUDGET_USD';
const ALLOWANCE_KEY = 'OUROBOROS_CONSCIOUSNESS_DAILY_USD';
// What else describes a limit's field: the note of how its limit counts, and for the allowance its spend and state.
const LIMIT_NOTES = Object.freeze({
    [TOTAL_KEY]: 'costs-budget-help', [MONTH_KEY]: 'costs-budget-help', OUROBOROS_PER_TASK_COST_USD: 'costs-budget-help',
    [ALLOWANCE_KEY]: 'costs-allowance-spend costs-allowance-state costs-allowance-help',
});
// A monthly sum goes with the zone of the page that saves it: the server keeps the first one's, and the months turn at its
// midnight for every reader. Lifting the limit carries none.
CODECS.monthlySum = { body(value, { keys: [key] }) {
    const zone = Number(value) > 0 ? sendingTimeZone() : '';
    return { [key]: value, ...(zone ? { OUROBOROS_BUDGET_TIMEZONE: zone } : {}) };
} };
// A sum goes over the one its field showed, never over another window's newer one.
WRITERS.monthlySum = (row, value, options) => WRITERS.generic(row, value,
    { ...options, ifUnchanged: options.ifUnchanged || (Number(value) > 0 ? shownToken(row) : '') });
GUARDED_WRITERS.add('monthlySum');
/** The monthly sum of the settings document the rows hold: null for none, undefined before one is read or from a server without it. */
function savedSum() {
    const settings = settingsSnapshot();
    return settings && Object.hasOwn(settings, MONTH_KEY) ? optionalFiniteNumber(settings[MONTH_KEY]) : undefined;
}
// A server that knows no monthly limit names none in its settings, and would skip one sent to it.
HIDDEN_WHEN.noMonthlySum = (settings) => Boolean(settings) && !Object.hasOwn(settings, MONTH_KEY);
const limitRows = (fold) => rowsOf(LIMITS_PAGE, { fold }).map((row) => settingsRow(row, { describedBy: ({ id }) => LIMIT_NOTES[id] || '' })).join('');
// What Full breakdown alone shows is read only while it is on screen.
const FULL_READS = new Set(['totals', 'subscriptions']);
// A breakdown table shows its largest rows; the rest wait behind its "Show all (N)" (the list's one length control).
const TABLE_ROWS = 8;
// Each table says what it groups by (owner, Track09 A, 9 Nov 2026). The ledger's `by_api_key` groups by provider; a
// model's row is its total over every provider; the role table reads the roles in today's Settings, not the call's.
export const TABLES = [
    ['cost-by-model', 'By model', 'Model', 'by_model', 'Each model\u2019s total over every provider and connection.'],
    ['cost-by-key', 'By provider', 'Provider', 'by_api_key', ''],
    ['cost-by-model-cat', 'By current role', 'Role', 'by_model_category', 'Calls matched to the roles set in Settings now, not when each call ran.'],
    ['cost-by-task-cat', 'By task category', 'Category', 'by_task_category', ''],
];
const ROLE_WORDS = Object.freeze({ main: 'Main', heavy: 'Heavy', light: 'Light', fallback: 'Fallback', other: 'No current role' });
const providerWord = (key) => API_PROVIDER_LABELS[key] || (harnessPresentation(key).known ? harnessPresentation(key).label : key);
const NAME_WORDS = Object.freeze({
    'cost-by-key': providerWord, 'cost-by-model-cat': (key) => ROLE_WORDS[key] || key, 'cost-by-task-cat': purposeWord,
});
// The tables whose rows are names, a model's or a provider's, and never words of the page.
const NAMED_ROWS = new Set(['cost-by-model', 'cost-by-key']);
/** A breakdown row's name as the owner reads it: a provider's or a current role's word, else the recorded key. */
export const breakdownRowName = (tableId, key) => (NAME_WORDS[tableId] ? NAME_WORDS[tableId](key) : key);

// The setup contract is authoritative once /api/settings answers. Keep a useful
// non-empty explanation during the request and on a failed read so aria-describedby
// never points at an empty node; the fallback is deliberately shorter than the
// canonical note and is replaced whenever the contract is available.
const BUDGET_NOTE_FALLBACK =
    'Budget limits use known spend: Total Budget applies globally, while Per-task Cost Cap applies to one root task tree. '
    + 'Unpriced calls remain unknown and are not counted as $0; reservations and unresolved charges are not counted as spending.';

/** One breakdown cell in the task card's words: `Cost pending` while a call of it is still open and nothing is
 *  priced, `Cost not priced` once its calls settled without a price (subscription work among them: no price will
 *  arrive), `Tracked:` before a priced subtotal beside unpriced calls. The face is that amount alone, an open bucket
 *  marked; the whole sentence (`(pending)` after an amount more may join, the count of calls without a price — a
 *  subscription row may have no physical call) is the cell's `note`. Never an unpriced or open zero as free, never a
 *  positive amount as $0.00. `{ text, open, note }`. */
export function costBucketPresentation(info) {
    const cost = optionalFiniteNumber(info?.cost);
    if (cost === null) return { text: 'unknown', open: false, detail: '' };
    const unknown = Math.trunc(optionalFiniteNumber(info?.unknown_unmetered) || 0);
    const nonFinal = optionalFiniteNumber(info?.non_final_rows) || 0;
    // Rows that can still settle; an older payload without the count has its non-final rows past the unpriced ones.
    const open = (optionalFiniteNumber(info?.accounting_open_rows) ?? nonFinal - unknown) > 0;
    const word = cost === 0 && (open || unknown > 0);
    const text = word ? (open ? 'Cost pending' : 'Cost not priced') : `${unknown > 0 ? 'Tracked: ' : ''}${formatUsd(cost)}`;
    // What the amount leaves out is said on the face under it, never in a tooltip alone (DESIGN principle 7): more may
    // still join an open amount, and the calls that ended without a price are counted.
    const detail = [open && !word ? 'pending' : '', unknown > 0 ? `${number(unknown)} without a price` : '']
        .filter(Boolean).join(' · ');
    return { text, open, detail };
}

/** Pure cost-dashboard projection: null/unavailable never renders as $0.
 * The limit is set against KNOWN spend (settled: confirmed + estimated), the number that refuses new paid calls
 * (#1487), so the headline is known spend of the limit and what is left of it; reservations and unresolved upper
 * bounds are open holds, said beside it and never added in. The accounting facts are the record's (Details). */
export function costDashboardPresentation(data) {
    if (!data) return { state: 'loading' };
    const accounting = data.accounting || {};
    if (accounting.available === false) return { state: 'unavailable' };
    const known = optionalFiniteNumber(accounting.settled_usd);
    const confirmed = optionalFiniteNumber(accounting.confirmed_usd);
    const estimated = optionalFiniteNumber(accounting.estimated_usd);
    const reserved = optionalFiniteNumber(accounting.reserved_usd);
    const unresolved = optionalFiniteNumber(accounting.unresolved_upper_bound_usd);
    const unknown = optionalFiniteNumber(accounting.unknown_unmetered);
    const calls = optionalFiniteNumber(data.total_calls);
    if ([known, confirmed, estimated, reserved, unresolved, unknown, calls].some(value => value === null)) {
        return { state: 'unavailable' };
    }
    const rawLimit = optionalFiniteNumber(accounting.limit_usd);
    const limit = rawLimit !== null && rawLimit > 0 ? rawLimit : 0;
    // The admission rule's own room above known spend when the server says it; else the same subtraction.
    const remaining = limit > 0 ? (optionalFiniteNumber(accounting.remaining_known_usd) ?? Math.max(0, limit - known)) : null;
    // A flag without its cause is not reconstructible. `cost_final: false` holds with every
    // dollar bucket at $0.00 and `unknown` at 0 — an ESTIMATED zero, or a dispatched row
    // whose reservation is exactly zero — so the count of open rows rides beside the flag
    // it explains rather than in a new tile nobody correlates. Open rows are the ledger's
    // `accounting_open_rows`; `non_final_rows` also counts calls that will never get a price
    // (subscription work), which "open" would misname. Absent on an older payload, the
    // older count stands in; with neither this says only what it knows.
    const openRows = optionalFiniteNumber(accounting.accounting_open_rows ?? accounting.non_final_rows);
    const openCause = openRows !== null && openRows > 0 ? ` (${number(Math.trunc(openRows))} open)` : '';
    // Partly priced rows can contribute to known spend. Only the unresolved amount is wholly outside that number.
    const unpriced = Math.trunc(unknown);
    return {
        state: 'available',
        // The card says the spend of its limit in the limit's money, what is left, and what the total covers.
        ...limitFigures(known, limit, remaining),
        open: coverageLine(unpriced, unresolved, limit),
        known: formatUsd(known),
        facts: [
            ['Final', accounting.cost_final === true ? 'Yes' : `No${openCause}`],
            ['Confirmed', formatUsd(confirmed)],
            ['Estimated', formatUsd(estimated)],
            ['Reserved', formatUsd(reserved)],
            ['Unresolved upper bound', formatUsd(unresolved)],
            ['Usage records without a complete price', number(unpriced)],
            ['Physical attempts', number(Math.trunc(calls))],
        ],
    };
}

/** `21:41 GMT+3` (a date first when not today), the whole minute by which room is back after ``iso``, the instant after
 *  which it returns: rounded up past it, so the words are never early. The zone is named: the host sentences of the
 *  Consciousness tab keep the server's clock, this one the viewer's; `named` off leaves the zone to a page that says no other
 *  clock. '' for an unreadable or past instant. */
export function roomTimeText(iso, { now = Date.now(), timeZone, named = true } = {}) {
    const after = Date.parse(String(iso || ''));
    if (!Number.isFinite(after) || after < now) return '';
    const at = new Date(Math.floor(after / 60000) * 60000 + 60000);
    const zone = timeZone ? { timeZone } : {};
    const day = (date) => date.toLocaleDateString('en-CA', zone);  // YYYY-MM-DD in that zone
    const date = day(at) === day(new Date(now)) ? '' : `${at.toLocaleDateString([], { month: 'short', day: 'numeric', ...zone })}, `;
    return date + at.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false, ...(named && { timeZoneName: 'short' }), ...zone });
}

const NEW_STARTS = 'new wake-ups, replies in places and its own tasks';

/** The consciousness allowance under its field, from the consciousness snapshot (consciousness_api.js): the spend line
 *  is the clock's own window (`allowanceText`, the Shade's and the Dashboard's words), never a sum of the tables, and
 *  says what it leaves out; `lines` at most three: the window (its limit reached, with a conditional time when room
 *  returns), a held wake (its proven cause, with its card's door) and the
 *  model its wake-ups think with when the host could read it, each its fact (`text`, in the line's tone) and what
 *  follows from it (`note`, quieter). Off, a $0 limit and an unreadable ledger say so instead. No time is guessed: a
 *  withheld or stale forecast says so. `monthly`: a monthly sum is the limit all work shares, so a held wake's advice names it. */
export function allowancePresentation(snapshot, { now = Date.now(), timeZone, renderAdvice, monthly = false } = {}) {
    const meter = allowanceMeter(snapshot);
    if (!snapshot) return { spend: 'What it spent in the last 24 hours could not be read.', lines: [], meter };
    const spend = allowanceText(snapshot) || 'What it spent in the last 24 hours is unknown.';
    const lines = [];
    if (snapshot.enabled === false) {
        lines.push({ text: 'Consciousness is off: it starts nothing that counts here until it is started again.', tone: 'muted' });
        return { spend, lines, meter };
    }
    const exhausted = snapshot.allowanceStatus ? snapshot.allowanceStatus === 'exhausted' : snapshot.status === 'allowance_exhausted';
    if (snapshot.dailyUsd === 0) {
        lines.push({ text: `At $0 consciousness may not spend: ${NEW_STARTS} do not start.`, tone: 'muted' });
    } else if (exhausted) {
        const time = roomTimeText(snapshot.allowanceRoomAfter, { now, timeZone });
        lines.push({ text: `Consciousness limit reached: ${NEW_STARTS} wait.`, tone: 'warn',
            note: time ? fmt('If its charges stay as they are, there is room again by {time}.', { time }) : 'When there is room again cannot be said now.' });
    } else if (snapshot.allowanceStatus === 'allowance_unknown' || snapshot.status === 'allowance_unknown') {
        lines.push({ text: 'The usage ledger could not be read, so whether consciousness has room is unknown.', tone: 'muted' });
    }
    // The month's money refused its own next wake, whatever these 24 hours have left: the host's sentence says until when.
    if (snapshot.status === 'month_exhausted' && snapshot.detail) {
        const said = snapshot.detailNotice;
        lines.push({ text: said ? fmt(said.template, said.values) : snapshot.detail, tone: 'muted' });
    }
    const wake = snapshot.liveWakeTaskId;
    if (allowanceHold(snapshot)) {
        // Its ceiling is where the wake stopped, which an earlier Resume may have moved; the room estimate's absence
        // (an older host, or a pause still settling) does not make it what the wake had left when it started.
        const facts = [snapshot.holdCeilingUsd !== null ? formatUsd(snapshot.holdCeilingUsd) : '',
            snapshot.holdCause === 'allowance_and_cap' ? 'the per-task cap too' : ''].filter(Boolean);
        lines.push({ wake, tone: 'warn', text: `The consciousness wake-up is paused at its allowance${facts.length ? ` (${facts.join(', ')})` : ''}.`,
            note: wakeResumeRoomWords(snapshot, { costs: true, render: renderAdvice, month: monthly }) });
    } else if (snapshot.liveWakeHeld && snapshot.holdCause === 'per_task_cap') {
        lines.push({ wake, tone: 'muted', text: 'The consciousness wake-up is paused at the per-task cost cap it started with; its card shows why.' });
    } else if (snapshot.liveWakeHeld && snapshot.holdCause === 'launch_ceiling') {
        lines.push({ wake, tone: 'muted', text: 'The consciousness wake-up is paused at the spending limit it started with; its card shows why.' });
    } else if (snapshot.liveWakeHeld && snapshot.holdCause === 'per_task_fence') {
        lines.push({ wake, tone: 'muted', text: 'The consciousness wake-up is paused at a spending limit of its own work; its card shows which.' });
    } else if (snapshot.liveWakeHeld && snapshot.holdCause === 'owner') {
        lines.push({ wake, tone: 'muted', text: 'The consciousness wake-up is on an explicit pause; its card shows who paused it and how to continue.' });
    }
    const model = modelRouteWords(snapshot.modelRoute);  // the words of the Consciousness tab's Model row
    if (model) lines.push({ tone: 'muted', text: fmt('Model: {model}.', { model }) });
    return { spend, lines, meter };
}

/** The first card's line about its own wake held by the money all work shares (its proven cause,
 *  consciousness_hold.hold_cause), with its card's door, or null: raising the limit alone does not resume a paused wake, so
 *  the line says what does. One neutral sentence, true whatever the limit holds now: the meter above it says what is left, and
 *  whether Resume can continue it is said by the block and Main's card, from one state body. While a monthly sum is the limit
 *  (`monthly`) neither is named: either may have stopped it; a wake the month's own money stopped goes on by itself
 *  and says so. Read-only: Resume and Stop now stay on its card and its block
 *  (consciousness_held_wake.js). */
export function totalBudgetHoldLine(snapshot, { monthly = false } = {}) {
    const wake = snapshot ? heldWake(snapshot) : '';
    if (!wake || snapshot.holdCause !== 'total_budget') return null;
    if (snapshot.holdReturnsOn) return { wake, tone: 'muted', text: 'The consciousness wake-up stopped when the monthly limit was reached.',
        note: 'It goes on by itself when the month starts over, or as soon as you raise the limit above what is spent.' };
    return { wake, tone: 'warn',
        text: monthly ? 'The consciousness wake-up stopped when the spending limit was reached.'
            : 'The consciousness wake-up stopped when the total budget was spent.',
        note: monthly ? 'Raising the limit alone does not resume it; Resume or Stop now on its card.'
            : 'Raising Total budget alone does not resume it; Resume or Stop now on its card.' };
}

/** The consciousness limit as a meter: its spend of the 24-hour limit in the limit's money, the share, what is left,
 *  and the coverage of the total. Empty where the snapshot does not say; allowancePresentation then says why. */
export function allowanceMeter(snapshot) {
    const spent = snapshot?.spentUsd;
    const limit = snapshot?.dailyUsd;
    if (spent === null || spent === undefined || limit === null || limit === undefined) {
        return { spent: '', of: '', share: null, left: '', reached: false, note: '' };
    }
    const exhausted = snapshot.allowanceStatus ? snapshot.allowanceStatus === 'exhausted' : snapshot.status === 'allowance_exhausted';
    const reached = limit > 0 && (exhausted || spent >= limit);
    return {
        spent: formatLimitUsd(spent, limit),
        of: `of ${formatLimitUsd(limit, limit, 'limit')}`,
        share: limit > 0 ? Math.min(100, Math.max(0, (spent / limit) * 100)) : null,
        left: limit === 0 ? 'May not spend' : reached ? 'Limit reached' : leftLine(Math.max(0, limit - spent), limit),
        reached,
        note: allowanceCoverage(snapshot),
    };
}

// What the allowance counts, in this card's own note: the shared note of the setup contract speaks of the total budget
// and the per-task cap alone (settings_setup_contract._BUDGET_NOTE).
const ALLOWANCE_NOTE = 'Known spend of its wake-ups, its replies in places and the work they start, over the last 24 hours: '
    + 'confirmed and estimated amounts count. '
    + `When it is reached, ${NEW_STARTS} wait until older spending leaves the 24 hours. A wake-up may spend at most `
    + 'what was left of this limit when it started (and no more than the per-task cap); there it pauses. A higher limit '
    + 'alone neither raises what it was given nor resumes it; what Resume on its card would do is said beside the paused '
    + 'wake-up. Stop now on its card ends it, and the clock\'s next check starts a new wake-up if there is room. At $0 '
    + 'consciousness may not spend.';

/** The Subscriptions block's doors, from the passive quota read (`GET /api/claudexor/status?view=quota`: the roster and
 *  the windows the engine last observed; it starts and refreshes nothing). One per kind of account, in counted facts
 *  and never an average of several accounts: how many are in rotation, how many of them have room, how many are at
 *  their limit and when the first of those returns, how many were not checked, how many wait for a sign-in, are
 *  refused where they run or failed verification. An account has room only when its window says a share used and nothing else
 *  (harness_accounts.js quotaSummary); any other answer, "availability not proven" included, is not checked. Then
 *  Accounts and keys, which also says when the roster could not be read.
 *  `{ path, name, meta, value, tone, harness }`, `path` a Settings path. */
export function subscriptionDoors(payload, { transportError = '', nowMs = Date.now() } = {}) {
    const accountsRead = facetReadState(payload, 'accounts', { transportError });
    const quotaRead = facetReadState(payload, 'quota', { transportError });
    const accounts = accountsRead === READ_OK ? accountRows(payload) : [];
    const count = (n, words) => (n ? `${n} ${words}` : '');
    const doors = [...new Set(accounts.map((row) => row.harness))].map((harness) => {
        const own = accounts.filter((row) => row.harness === harness);
        // Match Accounts' rotation count (`takesTurns`): an old quota window cannot put a failed or refused
        // account back in rotation. For the advice here, only config_dir_login supports native sign-in.
        // Keep the legacy wording if the engine omits the kind; a rejected key or token failed verification.
        const failed = own.filter((row) => needsSignIn(row));
        const need = failed.filter((row) => !row.credential_kind || row.credential_kind === 'config_dir_login').length;
        const away = own.filter((row) => row.enabled && row.location_refusal).length;
        const rotation = own.filter((row) => row.enabled && !row.location_refusal && !needsSignIn(row));
        const windows = rotation.map((row) => quotaSummary(payload?.quota || [], harness, row.profile_id,
            { quotaRead, nowMs, absences: payload?.quota_absences, availabilityScope: payload?.availability_scope }));
        const spent = windows.filter((window) => window.exhausted);
        const open = windows.filter((window) => !window.exhausted && /^\d+% used( · resets [^·]+)?$/.test(window.label)).length;
        const checked = spent.length + open;
        const returns = spent.map((window) => window.resetsAt).filter((at) => Number.isFinite(Date.parse(at))).sort((a, b) => Date.parse(a) - Date.parse(b))[0];
        const value = !rotation.length ? 'None in rotation' : quotaRead !== READ_OK ? 'Limits not checked' : !checked ? 'Usage not checked'
            : rotation.length === 1 ? (open ? 'Has room' : 'At its limit') : `${open} of ${rotation.length} have room`;
        return { path: `accounts/${harness}`, name: harnessPresentation(harness).label, harness, value, tone: checked && !open ? 'warn' : '',
            meta: [count(rotation.length, 'in rotation'), rotation.length > 1 ? count(spent.length, 'at the limit') : '',
                returns ? `next reset ${humanizeResetAt(returns, nowMs)}` : '', checked ? count(rotation.length - checked, 'not checked') : '',
                count(away, 'unavailable in this location'), count(need, need === 1 ? 'needs sign-in' : 'need sign-in'),
                count(failed.length - need, 'failed verification'),
                count(own.length - rotation.length - away - failed.length, 'out of rotation')].filter(Boolean).join(' · ') };
    });
    const meta = accountsRead !== READ_OK ? 'The accounts could not be read now.'
        : doors.length ? 'Sign in, add an account or take one out of rotation.' : 'No subscription account yet.';
    return [...doors, { path: 'accounts', name: 'Accounts and keys', meta, value: '', tone: '', harness: '' }];
}
function subscriptionDoorHtml({ path, name, meta, value, tone, harness }) {
    const mark = harness ? harnessPresentation(harness) : null;
    const glyph = mark ? `<svg viewBox="${mark.viewBox}" width="1em" height="1em" fill="currentColor" focusable="false"><path d="${mark.path}"></path></svg>` : controlIcon('globe', 16);
    return `<button type="button" class="ui-row settings-row" data-kind="door" data-lead data-costs-account="${escapeHtmlAttr(path)}">`
        + `<span class="settings-head-glyph dashboard-settings-glyph" aria-hidden="true">${glyph}</span>`
        + `<span class="ui-row-title"${harness ? ' data-i18n-authored' : ''}>${escapeHtmlAttr(name)}</span><span class="ui-row-meta"><span>${escapeHtmlAttr(meta)}</span></span><span class="ui-row-actions">`
        + `${value ? `<span class="settings-row-value"${tone ? ` data-tone="${tone}"` : ''}>${escapeHtmlAttr(value)}</span>` : ''}`
        + `${doorSignHtml()}</span></button>`;
}

// A flat definition list keeps its grid: each fact's English label keys its own two direct cells, not the overlay's words.
const factCell = {
    key: ([tag, label]) => `${tag}:${label}`,
    make: ([tag]) => document.createElement(tag),
    write: (cell, [, , text]) => write(cell, text),
};

const tableCardHtml = ([id, title, column, , note]) => `<section class="ui-card costs-table-card" aria-labelledby="${id}-title">
        <h3 class="dashboard-card-title" id="${id}-title">${title}</h3>${note ? `<p class="costs-table-note">${note}</p>` : ''}
        <table class="cost-table" id="${id}"><thead><tr><th>${column}</th><th class="cost-cell-right">Calls</th><th class="cost-cell-right">Cost</th></tr></thead><tbody></tbody></table>
        <button type="button" class="btn btn-ghost btn-sm ui-list-more" data-costs-more hidden></button>
    </section>`;

const formatPreferenceOptions = (options) => {
    if (!options || typeof options !== 'object') return '';
    return Object.entries(options).map(([key, value]) => {
        if (Array.isArray(value)) return `${key}: ${value.join(', ')}`;
        if (value && typeof value === 'object') return `${key}: ${Object.entries(value).map(([k, v]) => `${k}=${v}`).join(', ')}`;
        return `${key}: ${String(value)}`;
    }).join(' · ');
};

/** Pure projection for saved per-route provider preferences: empty list stays hidden on Costs. */
export function routePreferencesPresentation(rows, unread = '') {
    // Saved and not read: one row says why nothing goes through OpenRouter, with the act that starts them anew.
    if (unread) return [{ route: '*', label: 'Can’t be read', summary: String(unread), meta: '', clear: 'Clear all' }];
    if (!Array.isArray(rows) || !rows.length) return [];
    return rows.filter((row) => row && typeof row.route === 'string' && row.route.trim()).map((row) => {
        const byLabel = { owner_words: 'From your instruction', mind: 'Saved by Ouroboros' }[row.by] || '';
        const updated = String(row.updated_at || '').slice(0, 10);
        const meta = [byLabel, String(row.why || '').trim(), updated].filter(Boolean).join(' · ');
        const refusal = row.observed_refusal && typeof row.observed_refusal === 'object' ? row.observed_refusal : null;
        const refusalStatus = refusal
            ? (Number.isInteger(refusal.status) ? `Yielding · HTTP ${refusal.status}` : 'Yielding')
            : '';
        const refusalWords = refusal ? String(refusal.words || '').trim() : '';
        if (row.unusable) return { route: row.route.trim(), meta: '', ours: true, summary: 'This version can’t use what is saved here, so it doesn’t ask this model through OpenRouter.' };
        return {
            route: row.route.trim(),
            summary: formatPreferenceOptions(row.options),
            meta,
            byLabel,
            ...(refusalStatus ? { refusalStatus, refusalWords } : {}),
        };
    });
}

/** A saved preference as its row: the route, its options, the reason it was saved for and the provider's own refusal are
 *  their author's words (`data-i18n-authored`); only who saved it, that the route yields and Clear are the page's. */
export const routePreferenceRowHtml = (item) => `<li class="costs-pref-row" data-row-key="${escapeHtmlAttr(item.route)}" data-pref-route="${escapeHtmlAttr(item.route)}">
        <div class="costs-pref-body">
            <span class="costs-pref-route"${item.label ? '' : ' data-i18n-authored'}>${escapeHtmlAttr(item.label || item.route)}</span>
            <span class="costs-pref-summary"${item.ours ? '' : ' data-i18n-authored'}${item.summary ? '' : ' hidden'}>${escapeHtmlAttr(item.summary)}</span>
            <span class="costs-pref-meta">${escapeHtmlAttr(item.byLabel || '')}<span data-i18n-authored>${escapeHtmlAttr(item.meta.slice((item.byLabel || '').length))}</span></span>
            ${item.refusalStatus ? `<span class="costs-pref-refusal ui-status" data-tone="warn">${escapeHtmlAttr(item.refusalStatus)}${item.refusalWords ? `<span data-i18n-authored> · ${escapeHtmlAttr(item.refusalWords)}</span>` : ''}</span>` : ''}
            <p class="costs-pref-error ui-status" data-tone="warn" role="alert" hidden></p>
        </div>
        <button type="button" class="btn btn-default btn-sm costs-pref-clear" data-clear-route="${escapeHtmlAttr(item.route)}">${item.clear || 'Clear'}</button>
    </li>`;

export function initCosts({ state, mount, openDashboardTab = null, openSettings = null, ws = null, setControls = null, onTabAnswer = null, stateSnapshots = null, openBreakdown = null }) {
    // The tab's one root and scroller (style.css "The Dashboard tab body"): the known spend of the limit leads, the
    // budget it is set against follows as the tab's action row, then where the money went. Refresh reads the whole page
    // again, so the page's band holds it (setControls), as it holds Logs' Clear, and it goes with the page to the band of
    // the list that shows it (live_pages.js); a card keeps only its own door. While a monthly limit rules all of it is the
    // second level, Full breakdown, and the month's calendar (cost_month.js) stands first. The month's section is the later of
    // the two in the page: a search that lands on a limit's row finds the row of the limits card, not the number above.
    const page = document.createElement('div');
    page.id = 'page-costs';
    page.className = 'dashboard-body scroll-fade-y';  // the page binds every .scroll-fade-y scroller once (app.js)
    page.innerHTML = `
        <button type="button" class="btn btn-default costs-refresh" id="btn-refresh-costs">Refresh</button>
        <div class="costs-level" data-costs-view="breakdown">
        <div class="costs-meters">
        <section class="ui-card costs-meter" aria-labelledby="costs-meter-total">
            <div class="costs-meter-head">
                <h3 class="costs-meter-title" id="costs-meter-total">Total budget</h3>
            </div>
            <div class="costs-meter-line">
                <p class="costs-meter-figure" id="cost-known-limit"><b id="cost-spent">Reading…</b><span id="cost-of"></span></p>
                <p class="costs-meter-left ui-status" id="cost-left"></p>
            </div>
            <div class="costs-spend-bar" id="cost-spend-bar" hidden><i></i></div>
            <p class="costs-meter-note" id="cost-when" data-i18n-fmt="costs.when" hidden></p>
            <p class="costs-meter-note" id="cost-open" hidden></p>
            <details class="ui-disclosure costs-details" id="cost-details" hidden>
                <summary>Details</summary>
                <dl class="dashboard-facts" id="cost-facts"></dl>
                <p class="costs-copy">The unresolved upper bound covers only tracked reservations. It excludes unpriced usage without a reservation and does not count as spending.</p>
            </details>
            <div class="costs-allowance-state" id="cost-total-state" aria-live="polite"></div>
            <button type="button" class="btn btn-default costs-set-month" data-costs-set-month hidden>Set a limit for each month</button>
        </section>
        <section class="ui-card costs-meter" aria-labelledby="costs-meter-consciousness">
            <div class="costs-meter-head">
                <h3 class="costs-meter-title" id="costs-meter-consciousness">Consciousness, last 24 hours</h3>
                <button type="button" class="costs-meter-action" data-costs-consciousness aria-label="Open Consciousness" title="Open Consciousness">${controlIcon('chevron', 18)}</button>
            </div>
            <div class="costs-meter-line">
                <p class="costs-meter-figure"><b id="costs-allowance-spent">Reading…</b><span id="costs-allowance-of"></span></p>
                <p class="costs-meter-left ui-status" id="costs-allowance-left"></p>
            </div>
            <div class="costs-spend-bar" id="costs-allowance-bar" hidden><i></i></div>
            <p class="costs-meter-note" id="costs-allowance-spend" hidden></p>
            <div class="costs-allowance-state" id="costs-allowance-state" aria-live="polite"></div>
        </section>
        </div>
        <section class="ui-card costs-budget" aria-labelledby="costs-budget-title">
            <h3 class="dashboard-card-title" id="costs-budget-title">Budget limits</h3>
            <div class="costs-limits dashboard-settings">${limitRows(false)}</div>
            <p class="ui-field-help costs-gaps" id="costs-gaps" hidden></p>
            <details class="ui-disclosure">
                <summary data-costs-how>How the total and per-task limits count</summary>
                <p class="costs-copy" id="costs-budget-help" role="note">${BUDGET_NOTE_FALLBACK}</p>
            </details>
            <details class="ui-disclosure">
                <summary>How the consciousness limit counts</summary>
                <p class="costs-copy" id="costs-allowance-help" role="note">${ALLOWANCE_NOTE}</p>
            </details>
            <details class="ui-disclosure">
                <summary>More limits</summary>
                <div class="costs-limits dashboard-settings">${limitRows(true)}</div>
            </details>
        </section>
        <section class="ui-card dashboard-settings costs-subscriptions" aria-labelledby="costs-subscriptions-title">
            <h3 class="dashboard-card-title" id="costs-subscriptions-title">Subscriptions</h3>
            <p class="dashboard-settings-lead">Quotas of your accounts. They are not dollars, and no limit above counts them.</p>
            <div data-costs-subscriptions><p class="dashboard-settings-lead">Reading…</p></div>
        </section>
        <div class="costs-widgets" data-costs-widgets></div>
        <section class="ui-card costs-route-prefs" id="costs-route-prefs" aria-labelledby="costs-route-prefs-title" hidden>
            <div class="costs-route-prefs-head">
                <h3 class="dashboard-card-title" id="costs-route-prefs-title">Provider preferences</h3>
                <button type="button" class="btn btn-ghost btn-sm costs-pref-settings" data-costs-open-settings="accounts">Settings</button>
            </div>
            <p class="costs-table-note">Saved per model route. Clearing one removes Ouroboros’s saved preference without changing your Settings.</p>
            <ul class="costs-pref-list" data-costs-route-prefs></ul>
        </section>
        <div id="costs-rooms"></div>
        <div id="costs-period"></div>
        <div class="costs-tables">${TABLES.map(tableCardHtml).join('')}</div>
        </div>
        <div class="costs-level costs-month" data-costs-view="month" hidden></div>
    `;
    mount.appendChild(page);
    const [fullView, monthView] = page.querySelectorAll('[data-costs-view]');
    const calendar = mountCostMonth(monthView, { onFull: (opener) => { if (openBreakdown) openBreakdown(opener); else showLevel('breakdown'); } });
    const periodCard = mountCostPeriod(page.querySelector('#costs-period'));  // its own read: the period governs that card alone
    const roomsCard = mountCostProjectDays(page.querySelector('#costs-rooms'));  // its own read: one room, day by day
    // The widgets their authors place on Costs (the Quotas widget's bars, history and pace), each the board's own frame.
    const placed = mountCostsWidgets(page.querySelector('[data-costs-widgets]'), { ws });
    const budgetCard = page.querySelector('.costs-budget');
    // The rows are drawn once and never redrawn: a refresh of the tab repaints the spend, the tables and the allowance's
    // facts around them, and `limits.paint()` only writes a fresh value into a field the owner is not in. Two of them say
    // what this month's money makes of them (`paintMonth`), on this page's own copies.
    const [totalRow, monthRow] = [TOTAL_KEY, MONTH_KEY].map((id) => ({ ...rowById(id) }));
    const limits = bindSettingRows(budgetCard, { rows: [totalRow, monthRow] });
    budgetCard.addEventListener('focusout', limits.paint);  // left, a field shows what stands: a limit may have moved elsewhere meanwhile
    // Which limit rules, and a month's money, is the word of the state alone (`accounting.month`): undefined while none has
    // said it, null from a server that knows no month. A failed or retired read brings no word, and the last one stands while
    // the settings say the same sum (`askAnew`).
    let month = stateSnapshots ? undefined : null;
    let unresolved = 0;  // the bound of that limit's charges that have not settled, from the same body
    let monthSaid = null;  // that word as the page says it (`monthPresentation`)
    let monthlySum;  // the sum the page's amounts were read for, null for none: another one is read about anew
    let heard = null, doubted;  // the newest settings document compared with it, and the sum one was asked about
    let unread = false;  // the read that should have brought the word brought none
    let monthWords = '';  // what the two rows last said of it
    let allTime = { state: 'loading' };  // the totals as last read: the first card itself, or what it keeps for `All time`
    const expanded = new Set();
    let lastBreakdown = null;
    let allowanceExpiry = null;
    let allowanceKnown = false;  // the 24 hours' figure on screen is an amount: a read again keeps it until its answer
    // The sheets decide whether the page is drawn: one column's list holds it undrawn, also while its arrow keys select the
    // row, until a press opens the page. Every read of the page starts here, at its ingress, and only while it is drawn.
    const pageDrawn = () => page.getClientRects().length > 0;
    // The level asked for, and whether a monthly limit rules, so that there are two: the state's word, or while none stands
    // the sum the amounts are being read for. Without one the page is Full breakdown alone, whatever was asked for.
    let level = 'month';
    let levelSaid = null;  // the last `${hasLevels}:${level}` told
    let lastMonth = null;  // the last month a state brought: what was spent stands while a new sum waits for its own word
    const hasLevels = () => (month !== undefined ? Boolean(monthPresentation(month)?.lead) : optionalFiniteNumber(monthlySum !== undefined ? monthlySum : savedSum()) !== null);
    const fullShown = () => level === 'breakdown' || !hasLevels();
    // What the page has out, one read of each kind. A newer read of its kind and the page's leaving end it: its transport is
    // aborted and its answer dropped.
    const reads = new Map();
    function startRead(kind) {
        if (!pageDrawn() || (FULL_READS.has(kind) && !fullShown())) return null;
        reads.get(kind)?.abort();
        const control = new AbortController();
        reads.set(kind, control);
        return { signal: control.signal, current: () => reads.get(kind) === control,
            end() { if (reads.get(kind) === control) reads.delete(kind); } };
    }

    const rowCosts = new WeakMap();  // the raw cost the ledger orders a row by, which its cents may not show
    const NO_ROWS = Symbol('no rows');

    // A breakdown row is kept by its bucket; its raw cost changing is a change of it too, as it may move the row.
    const breakdownRow = {
        key: (row) => row.key,
        make({ key }) {
            const tr = document.createElement('tr');
            for (const className of key === NO_ROWS ? ['cost-empty-cell'] : ['cost-cell-name', 'cost-cell-right', 'cost-cell-right']) {
                tr.appendChild(document.createElement('td')).className = className;
            }
            if (key === NO_ROWS) tr.children[0].setAttribute('colspan', '3');
            return tr;
        },
        write(tr, row) {
            const [name, calls, cost] = tr.children;
            const named = write(name, row.name);
            name.toggleAttribute('data-i18n-authored', Boolean(row.authored));  // its title too
            if (row.key === NO_ROWS) return named;
            if (named) name.setAttribute('title', row.name);
            const moved = rowCosts.get(tr) !== row.raw;
            rowCosts.set(tr, row.raw);
            return [named, moved, write(calls, row.calls), writeHtml(cost, row.cost)].some(Boolean);
        },
    };
    function renderBreakdownTable(tableId, data, emptyLabel = 'No data') {
        const table = page.querySelector('#' + tableId);
        const more = table.parentElement.querySelector('[data-costs-more]');
        const rows = Object.entries(data || {});
        const shown = (expanded.has(tableId) ? rows : rows.slice(0, TABLE_ROWS)).map(([key, info]) => {
            const cost = costBucketPresentation(info);
            return { key, name: breakdownRowName(tableId, key), authored: NAMED_ROWS.has(tableId), calls: number(info?.calls), raw: info?.cost,
                cost: `${escapeHtmlAttr(cost.text)}${cost.open ? statusMarkHtml('cost-open', { shape: 'ring', hue: 'ink' }) : ''}`
                    + (cost.detail ? `<span class="cost-cell-note">${escapeHtmlAttr(cost.detail)}</span>` : '') };
        });
        patchRows(table.querySelector('tbody'), rows.length ? shown : [{ key: NO_ROWS, name: emptyLabel }], breakdownRow);
        more.hidden = rows.length <= TABLE_ROWS;
        write(more, expanded.has(tableId) ? 'Show fewer' : `Show all (${number(rows.length)})`);
        more.dataset.costsMore = tableId;
    }

    function renderTables(data, emptyLabel) {
        TABLES.forEach(([id, , , key]) => renderBreakdownTable(id, data?.[key] || {}, emptyLabel));
    }

    // The first card is the limit in force: this month's money while a monthly sum is set, else the total budget's, and no
    // amount before the state has said which. The totals the breakdown carries are of all time, so beside anything but the
    // total budget they stand in their fold by that name.
    function renderLead(totals = allTime) {
        allTime = totals;
        const lead = month === undefined ? { state: unread ? 'unavailable' : 'loading' } : monthSaid?.lead;
        const view = lead || totals;
        const bar = page.querySelector('#cost-spend-bar');
        const details = page.querySelector('#cost-details');
        const facts = page.querySelector('#cost-facts');
        const left = page.querySelector('#cost-left');
        const available = view.state === 'available';
        const open = page.querySelector('#cost-open');
        const when = page.querySelector('#cost-when');
        const headline = available ? view.spent : view.state === 'loading' ? 'Reading…' : 'Unavailable';
        write(page.querySelector('#costs-meter-total'), month === undefined ? 'Spent' : lead ? 'This month' : 'Total budget');
        write(when, lead?.when || '');
        when.hidden = !lead?.when;
        write(page.querySelector('#cost-spent'), headline);
        write(page.querySelector('#cost-of'), available ? view.of : '');
        write(left, available ? view.left : '');
        write(open, available ? view.open : '');
        open.hidden = !(available && view.open);
        if (available && view.reached) left.dataset.tone = 'warn'; else delete left.dataset.tone;
        bar.hidden = !available || view.share === null;
        bar.dataset.reached = available && view.reached ? '1' : '0';
        bar.setAttribute('style', `--spend-share: ${available && view.share !== null ? view.share.toFixed(1) : 0}%`);
        details.hidden = totals.state !== 'available';
        write(details.querySelector('summary'), lead ? 'All time' : 'Details');
        patchRows(facts, details.hidden ? [] : [...(lead ? [['Spent', totals.known]] : []), ...totals.facts]
            .flatMap(([label, value]) => [['dt', label, label], ['dd', label, value]]), factCell);
        // The page's line for its row, under either list. The row says it in the dictionary of the moment, as the overlay
        // says the headline above (`say`: a row of Settings is kept out of the overlay's walk, and a held line is said
        // again when the dictionary changes, with no read).
        const text = available && view.of ? `${headline} ${view.of}` : headline;
        onTabAnswer?.({ text, say: (node) => translateString(text, node) });
    }

    let sayAdvice = null;
    let heldLine = '';  // the wake the line under the first card names, and whose limit it speaks of
    const allowanceState = page.querySelector('#costs-allowance-state');
    const totalState = page.querySelector('#cost-total-state');
    function sayHeldWakeAgain() {
        const note = allowanceState.querySelector('[data-costs-wake-advice]');
        if (note && sayAdvice) writeTextInPlace(note, sayAdvice(note));
        for (const host of [allowanceState, totalState]) sayTaskReferenceAgain(host.querySelector('[data-open-task]'));
    }

    // The allowance's facts under its field: the consciousness snapshot read when the tab is shown, refreshed and
    // saved, from `/api/consciousness` (its window read within the last minute), else `/api/state` (as last read); no
    // polling of its own. A room time it gave is read once more when it passes, so an old time never stands as current.
    function renderAllowance(snapshot) {
        clearTimeout(allowanceExpiry);
        const wait = Date.parse(String(snapshot?.allowanceRoomAfter || '')) - Date.now();
        if (wait > 0 && wait < 2 ** 31 - 1000) {
            allowanceExpiry = setTimeout(loadAllowance, wait + 1000);
            allowanceExpiry?.unref?.();  // a test runner's clock is never kept alive by it
        }
        const monthly = monthRules({ month });
        calendar.paint({ snapshot, room: roomTimeText(snapshot?.allowanceRoomAfter, { named: false }) });
        const view = allowancePresentation(snapshot, { renderAdvice: mountedAdvice, monthly });
        const meter = view.meter;
        // The meter card of the 24 hours: the figure, its bar, what is left, what it leaves out.
        allowanceKnown = Boolean(meter.spent);
        write(page.querySelector('#costs-allowance-spent'), meter.spent || 'Unknown');
        write(page.querySelector('#costs-allowance-of'), meter.of);
        const bar = page.querySelector('#costs-allowance-bar');
        bar.hidden = meter.share === null;
        bar.dataset.reached = meter.reached ? '1' : '0';
        bar.setAttribute('style', `--spend-share: ${meter.share !== null ? meter.share.toFixed(1) : 0}%`);
        const left = page.querySelector('#costs-allowance-left');
        write(left, meter.left);
        if (meter.reached) left.dataset.tone = 'warn'; else delete left.dataset.tone;
        const note = page.querySelector('#costs-allowance-spend');
        write(note, meter.spent ? meter.note : view.spend);  // unreadable or unknown: the sentence that says so
        note.hidden = !note.textContent;
        // The row key must not depend on the language or the changing estimate: the focused task link survives both.
        const lineHtml = (line, composed = false) => `<p class="ui-status costs-allowance-line" data-tone="${line.tone}">${escapeHtmlAttr(line.text)}`
            + (composed ? ' <span class="costs-allowance-note" data-costs-wake-advice data-i18n-fmt></span>'
                : line.note ? ` <span class="costs-allowance-note">${escapeHtmlAttr(line.note)}</span>` : '')
            + (line.wake ? ` ${taskReferenceHtml(line.wake, undefined, { sourceOnly: true })}` : '') + '</p>';
        const wakeLine = allowanceHold(snapshot) && view.lines.find(line => line.wake);
        patchMarkupRows(allowanceState, view.lines.map(line => lineHtml(line, line === wakeLine)));
        sayAdvice = wakeLine?.note || null;
        // Its own wake held by the money all work shares is said under the first card, from this same snapshot. Its words are
        // one sentence, so the same wake said again keeps the line and its door (a reader's focus stays on it).
        const total = totalBudgetHoldLine(snapshot, { monthly });
        const line = total ? `${total.wake} ${total.note}` : '';
        if (line !== heldLine) totalState.innerHTML = total ? lineHtml(total) : '';
        heldLine = line;
        sayHeldWakeAgain();
    }

    async function loadAllowance() {
        const read = startRead('allowance');
        if (!read) return;
        // Both sums say the one waiting word while they are read, a retry included; an amount already known stays (as
        // the total's does, `loadCosts`), and the sentence of why the figure was unknown waits for the new answer.
        if (!allowanceKnown) {
            write(page.querySelector('#costs-allowance-spent'), 'Reading…');
            page.querySelector('#costs-allowance-spend').hidden = true;
        }
        let snapshot = null;
        try { snapshot = await readConsciousness({ signal: read.signal }); } catch {
            try { snapshot = await readConsciousnessFromState({ signal: read.signal }); } catch { snapshot = null; }
        }
        if (read.current()) renderAllowance(snapshot);
        read.end();
    }

    function renderRoutePreferences(rows, unread = '') {
        const card = page.querySelector('#costs-route-prefs');
        const list = page.querySelector('[data-costs-route-prefs]');
        if (!card || !list) return;
        const items = routePreferencesPresentation(rows, unread);
        card.hidden = items.length === 0;
        patchMarkupRows(list, items.map(routePreferenceRowHtml));
    }

    async function loadCosts() {
        const read = startRead('totals');
        if (!read) return;
        if (!lastBreakdown) renderLead({ state: 'loading' });
        try {
            const resp = await apiFetch('/api/cost-breakdown', { signal: read.signal });
            const d = await resp.json();
            if (read.current()) {
                if (d?.route_preferences_error || Array.isArray(d?.route_preferences)) renderRoutePreferences(d.route_preferences, d.route_preferences_error);
                else if (d && typeof d === 'object' && d.accounting?.error_code === 'ledger_unavailable') renderRoutePreferences([]);
            }
            const presentation = costDashboardPresentation(d);
            if (!resp.ok || presentation.state !== 'available') throw new Error('accounting unavailable');
            if (!read.current()) return;  // a later read or the page's leaving owns the card
            lastBreakdown = d;
            renderLead(presentation);
            renderTables(d);
        } catch {
            if (!read.current()) return;
            lastBreakdown = null;
            renderLead({ state: 'unavailable' });
            renderTables(null, 'Unavailable');
        } finally { read.end(); }
    }

    // The subscription doors, each to a page of Settings; painted again, a row and its focus are kept.
    // Read on show and Refresh, never on a settings save. A read and its body expire together. Refresh or leaving
    // Costs cancels quietly; an expiry of the current read is a read failure, never an engine that stopped.
    async function loadSubscriptions() {
        const read = startRead('subscriptions');
        if (!read) return;
        let payload = null;
        let transportError = '';
        try {
            payload = await withinRequestLifetime(async (signal) => {
                const resp = await apiFetch('/api/claudexor/status?view=quota', { cache: 'no-store', signal });
                if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
                return resp.json();
            }, { signal: read.signal, lifetimeMs: STATUS_READ_LIFETIME_MS });
        } catch (error) { transportError = String(error?.message || error || 'unreachable'); }
        if (!read.current()) return;
        read.end();
        paintDoors(subscriptionDoors(payload, { transportError }));
    }
    function paintDoors(doors) {
        const host = page.querySelector('[data-costs-subscriptions]');
        const focused = host.contains(document.activeElement) ? document.activeElement : null;
        const kept = new Map([...host.children].map((row) => [row.dataset.costsAccount, row]));
        const desired = document.createElement('div');
        desired.innerHTML = doors.map(subscriptionDoorHtml).join('');
        for (const [index, next] of [...desired.children].entries()) {
            const row = kept.get(next.dataset.costsAccount) || next;
            kept.delete(next.dataset.costsAccount);
            if (row !== next && row.innerHTML !== next.innerHTML) row.replaceChildren(...next.children);
            if (host.children[index] !== row) host.insertBefore(row, host.children[index] || null);
        }
        for (const row of kept.values()) row.remove();
        if (focused) (host.contains(focused) ? focused : host.querySelector('[data-costs-account="accounts"]'))?.focus({ preventScroll: true });
    }

    // What the limits cannot count, one line under them (pricing.spend_coverage), and the note of how the limits count are
    // words of the settings document the rows hold (`settingsSnapshot`: the newest accepted read or a landed write), painted
    // whenever the rows are (`paintWithRow`, which must not throw), never from a read of this page's own that another
    // overtook: rows and notes cannot stand on two documents, and nothing is asked for them. The gap words are composed
    // (spendGapsWords), so the overlay leaves them alone and a language change says them again; the note is plain text the
    // overlay translates, written when it changes.
    let paintedNote = '';
    function paintGaps() {
        const line = page.querySelector('#costs-gaps');
        if (!line) return;
        const settings = settingsSnapshot();
        const gaps = Array.isArray(settings?._meta?.known_spend_gaps) ? settings._meta.known_spend_gaps.map(String) : [];
        const partly = Array.isArray(settings?._meta?.partly_counted_spend) ? settings._meta.partly_counted_spend : [];
        line.textContent = spendGapsWords(gaps, partly);
        line.hidden = !line.textContent;
        if (line.textContent) line.dataset.i18nFmt = 'spend gaps'; else delete line.dataset.i18nFmt;
    }
    function paintLimitNotes() {
        paintGaps();
        heedSum();
        const settings = settingsSnapshot();
        const fields = settings?._meta?.setup_contract?.budgetFields;
        const note = (Array.isArray(fields) ? fields : []).map((field) => String(field?.note || '').trim()).find(Boolean) || '';
        const noteEl = page.querySelector('#costs-budget-help');
        if (noteEl && note && note !== paintedNote) { noteEl.textContent = note; paintedNote = note; }
    }
    // The budget limits' own row is where the notes stand (LIMIT_NOTES): they follow it.
    const offNotes = paintWithRow('TOTAL_BUDGET', paintLimitNotes);
    paintLimitNotes();  // a document another page read before this one was drawn

    /** This month's money, as the page's state reads bring it (state_snapshots.js: the app makes one every few seconds). */
    function paintMonth() {
        monthSaid = month ? monthPresentation(month, unresolved) : null;
        renderLead();
        // A sum just saved is said over what the month has spent already; how long it lasts waits for the state.
        calendar.paint({ facts: month || (monthlySum && lastMonth ? { ...lastMonth, limit_usd: monthlySum, left_usd: null, lasts_until: null, waiting: 0 } : null) });
        paintLevel();
        if (month === undefined) return;  // the rows keep what they last said
        const { lead = null, line = '', counting = false } = monthSaid || {};
        totalRow.meta = lead ? 'Used when no monthly limit is set.' : rowById(TOTAL_KEY).meta;
        Object.assign(monthRow, { meta: line || rowById(MONTH_KEY).meta, locked: counting });
        write(page.querySelector('[data-costs-how]'), lead ? 'How the monthly and per-task limits count' : 'How the total and per-task limits count');
        Object.assign(setMonth, { hidden: !month || Boolean(lead), disabled: counting });
        const words = JSON.stringify([totalRow.meta, monthRow.meta, monthRow.locked]);
        if (words !== monthWords) limits.paint();
        monthWords = words;
    }
    const setMonth = page.querySelector('[data-costs-set-month]');
    setMonth.addEventListener('click', () => toMonthRow({ reveal: true }));
    /** The monthly limit's own row in the limits card, where its first sum is typed and a removed one is brought back. */
    function toMonthRow({ reveal = false } = {}) {
        const field = budgetCard.querySelector(`#setting-${MONTH_KEY}`);
        if (reveal || field.getClientRects().length) field.closest('[data-setting-row]').scrollIntoView?.({ block: 'center' });
        field.focus({ preventScroll: true });
    }
    /** Shows the level that stands now and reads what it needs. One page becoming two, or two one, takes a keyboard left in what
     *  went to the same limit in what came; a level turned by its door leaves focus and scroll to that door (cost_levels.js). */
    function paintLevel() {
        const full = fullShown(), said = `${hasLevels()}:${level}`;
        page.dataset.costsLevel = level;
        if (fullView.hidden === full || monthView.hidden !== full) {
            const at = document.activeElement, lost = Boolean(at) && (full ? monthView : fullView).contains(at);
            fullView.hidden = !full;
            monthView.hidden = full;
            if (full) calendar.leave(); else leaveFull();
            if (lost && level === 'month') { if (full) toMonthRow(); else calendar.focusLimit(); }
            if (pageDrawn()) { if (full) showFull(); else void calendar.show({ again: true }); }
        }
        if (said === levelSaid) return;
        levelSaid = said;
        window.dispatchEvent(new CustomEvent('ouro:costs-level', { detail: { level } }));
    }
    function showLevel(name) {
        if (name === level) return;
        level = name;
        paintLevel();
    }
    function takeMonth() {
        const body = stateSnapshots?.latest?.();
        if (body) {
            month = body.accounting?.month || null;
            if (month) lastMonth = month;
            unresolved = optionalFiniteNumber(body.accounting?.unresolved_upper_bound_usd) || 0;
            const sum = month?.limit_usd ?? null;
            // A sum set, raised or removed, in this window or another: its row and the server's note of how the limits count,
            // the totals and the held wake's sentence are read again. The total budget never leads with money read before it ruled.
            const readFor = monthlySum === undefined ? savedSum() : monthlySum;
            [monthlySum, heard] = [sum, settingsSnapshot()];
            if (readFor !== undefined && sum !== readFor) {
                if (sum === null) allTime = { state: 'loading' };
                loadLimits(); loadCosts(); loadAllowance();
            }
        }
        if (livePageShown('costs')) paintMonth();
    }
    /** The settings hold another sum than the amounts here were read for: none is shown until a state confirms one, and what
     *  depends on it is read again. */
    function askAnew(sum) {
        [month, monthlySum] = [undefined, sum];
        if (sum === null) allTime = { state: 'loading' };
        stateSnapshots.retire();  // a state read before speaks of the limit that is gone
        loadCosts(); loadAllowance(); void readMonth();
    }
    /** A settings document just read, against the last state. A state that keeps to its own sum after that is the word:
     *  the limit in force may be another than the saved one (a run's own cap), so one saved sum is asked about once. */
    function heedSum() {
        const settings = settingsSnapshot(), saved = savedSum();
        if (!stateSnapshots || !month || settings === heard || saved === undefined || !pageDrawn()) return;
        heard = settings;
        if (saved === (month.limit_usd ?? null)) doubted = undefined;
        else if (saved !== doubted) { doubted = saved; askAnew(saved); }
    }
    /** A sum just saved and Refresh do not wait for the app's next state read. */
    async function readMonth() {
        if (month === undefined) { unread = false; paintMonth(); }
        const request = await stateSnapshots?.gate?.(true);
        if (request) await readStateSnapshot(stateSnapshots, request);
    }

    let limitsOwed = false;  // the last read of them brought none: Refresh asks again
    async function loadLimits() {
        const read = startRead('limits');
        if (!read) return;
        try {
            await readSettings({ signal: read.signal });  // an accepted read paints the rows and the notes; an ended or overtaken read rejects
            limitsOwed = false;
        } catch { limitsOwed = true; }  // the rows keep the last values they read
        if (read.current()) limits.paint();
        read.end();
    }

    // The period card reads through the same gate; `ifIdle` leaves a read it has out alone.
    const loadPeriod = (options) => { if (pageDrawn() && fullShown()) { periodCard.reload(options); roomsCard.reload(options); } };
    // Full breakdown comes on screen, with the page or over the month: what it alone reads, unless that is out already.
    function showFull() {
        for (const [kind, load] of [['totals', loadCosts], ['subscriptions', loadSubscriptions]]) if (!reads.has(kind)) load();
        loadPeriod({ ifIdle: true });
        if (pageDrawn() && fullShown()) placed.show();
    }
    function leaveFull() {
        for (const kind of FULL_READS) { reads.get(kind)?.abort(); reads.delete(kind); }
        periodCard.leave();
        roomsCard.leave();
        placed.leave();
    }
    const refresh = page.querySelector('#btn-refresh-costs');
    refresh.addEventListener('click', () => {
        loadCosts(); if (limitsOwed) loadLimits(); loadAllowance(); loadSubscriptions(); loadPeriod();
        if (pageDrawn()) { if (fullShown()) placed.refresh(); else void calendar.show({ again: true }); void readMonth(); }
    });
    setControls?.('costs', refresh);
    // Each door opens its Settings page, which leads back here.
    page.querySelector('.costs-subscriptions').addEventListener('click', (event) => {
        const path = event.target.closest?.('[data-costs-account]')?.dataset.costsAccount;
        if (path !== undefined) void openSettings?.(path);
    });
    // The allowance's doors: a held wake's card in Main, and Consciousness under the list this page stands in.
    page.querySelector('.costs-meters').addEventListener('click', (event) => {
        if (openTaskReference(event)) return;
        if (event.target.closest?.('[data-costs-consciousness]')) void liveDoor({ state, openSettings, openDashboardTab })('consciousness');
    });
    page.querySelector('.costs-tables').addEventListener('click', (event) => {
        const more = event.target.closest?.('[data-costs-more]');
        if (!more) return;
        const id = more.dataset.costsMore;
        if (expanded.has(id)) expanded.delete(id); else expanded.add(id);
        const key = TABLES.find(([tableId]) => tableId === id)?.[3];
        renderBreakdownTable(id, lastBreakdown?.[key] || {});
    });
    page.querySelector('#costs-route-prefs')?.addEventListener('click', async (event) => {
        const openBtn = event.target.closest?.('[data-costs-open-settings]');
        if (openBtn) { void openSettings?.(openBtn.dataset.costsOpenSettings || 'accounts'); return; }
        const clearBtn = event.target.closest?.('[data-clear-route]');
        if (!clearBtn || clearBtn.disabled) return;
        const route = clearBtn.dataset.clearRoute || '';
        if (route === '*' && await openConfirmDialog({
            title: 'Clear all saved provider preferences?',
            body: 'They are deleted, and until you set them again, messages through OpenRouter may go to any provider. If you still need them, copy state/serving_preferences.json from the data folder first.',
            confirmLabel: 'Clear all', danger: true,
        }) !== true) return;
        const rowEl = clearBtn.closest?.('[data-pref-route]');
        const errEl = rowEl?.querySelector?.('.costs-pref-error');
        if (errEl) { errEl.textContent = ''; errEl.hidden = true; }
        clearBtn.disabled = true;
        try {
            const resp = await apiFetch(`/api/route-preferences?route=${encodeURIComponent(route)}`, { method: 'DELETE' });
            const body = await resp.json().catch(() => ({}));
            if (!resp.ok) throw Object.assign(new Error(body?.error || `Could not clear preference (HTTP ${resp.status}).`), { authored: Boolean(body?.error) });
            if (Array.isArray(body?.route_preferences)) renderRoutePreferences(body.route_preferences, body.route_preferences_error);
            else loadCosts();
        } catch (error) {
            errEl?.toggleAttribute('data-i18n-server', Boolean(error?.authored));
            if (errEl) { errEl.textContent = String(error?.message || error || 'Could not clear preference.'); errEl.hidden = false; }
        } finally { clearBtn.disabled = false; }
    });

    function refreshCostsPanel() {
        loadCosts();
        loadLimits();
        loadAllowance();
    }

    // A return to its list is told twice in one transition (commitPage: the place, then the page its `enter` restores, as
    // a deep link or "Back to Dashboard › Costs" does): the second tells the visit that began with the first nothing new,
    // and only until that transition ends.
    let returned = false;
    // A result the owner saw ends when the page leaves the screen: its tab or its list is left, the other list takes it,
    // or it is hidden under a list (one column's Back). What the page has out ends, quietly, and what it painted stays.
    const leaveCosts = () => {
        limits.leave();
        calendar.leave();
        const out = [...reads.values()];
        reads.clear();
        out.forEach((control) => control.abort());
        leaveFull();
        returned = false;
    };
    // A showing: the page is drawn anew (opened under either list, the window widened, its list returned to: `byPage`), so
    // it reads each of its facts, none of which is out already. What the last showing painted stays until the new answers
    // come. The period is read when the page is looked at.
    function showing(byPage = false) {
        if (!byPage && returned) { returned = false; return; }
        returned = byPage && pageDrawn();
        if (returned) queueMicrotask(() => { returned = false; });
        const stood = !monthView.hidden;
        takeMonth();
        for (const [kind, load] of [['limits', loadLimits], ['allowance', loadAllowance]]) if (!reads.has(kind)) load();
        if (fullShown()) showFull(); else if (stood && pageDrawn()) void calendar.show({ again: true });  // else `takeMonth` has just turned to it
    }
    // The one body both lists show (live_pages.js), the control a band took from it (`setControls`), which goes with it,
    // and what must end before the body may move: a frame told to stop stays in its card until it has answered
    // (costs_widgets.js), and a moved frame would reload. A return beside its list has no tab event and is a new visit all
    // the same (the list's own page event, which ran first, has chosen list or page); one column's list holds Costs
    // undrawn, and nothing is read then (`startRead`).
    const unmount = mountLivePage('costs', { state, body: page, control: setControls ? refresh : null, settle: placed.settled });
    const offShown = watchLivePage('costs', state, { hidden: leaveCosts, shown(how) {
        sayHeldWakeAgain();  // use the new scope before the visit's reads return
        showing(how === 'returned');
    } });
    const listeners = [];
    const listen = (type, handler) => { window.addEventListener(type, handler); listeners.push([type, handler]); };
    // A reconnect reads the limits again, as the page's own read and only while it is drawn (`startRead`): the Dashboard asks
    // nothing for Costs. A read still out was asked on the connection that dropped and may never answer or answer for the
    // time before it; the new one replaces it (`startRead` ends it), so the visible limits are read once after every reconnect.
    const offReconnect = ws?.on?.('open', (event) => {
        if (event?.previouslyConnected && livePageShown('costs') && !document.hidden) { loadLimits(); loadCosts(); }
    });
    const offFinished = ws?.on?.('conversation_finished', () => {
        if (!reads.has('totals')) loadCosts();
    });
    const offMonth = stateSnapshots?.watch?.(() => { unread = !stateSnapshots.latest(); takeMonth(); });
    const offPrefsChanged = ws?.on?.('ui_preferences_changed', (msg) => {
        if (!Array.isArray(msg?.keys) || msg.keys.includes('route_preferences')) {
            if (pageDrawn()) loadCosts();
        }
    });
    listen('ouro:language-changed', () => {
        paintGaps(); paintMonth(); roomsCard.repaint();
        sayHeldWakeAgain();
    });
    listen('ouro:settings-updated', (event) => {
        const { source, page: home, row } = event.detail || {};
        if (source !== 'settings-row' || home !== LIMITS_PAGE) { refreshCostsPanel(); return; }
        // One of this card's own rows was saved: read again only what that limit moves. The total budget moves the held
        // wake's line too (a raise resumes nothing, so the line stays while the wake waits, read afresh).
        if (row === TOTAL_KEY) loadCosts();
        if (row === TOTAL_KEY || row === ALLOWANCE_KEY) loadAllowance();
        if (row === MONTH_KEY && stateSnapshots) { askAnew(savedSum() ?? null); loadLimits(); }
    });
    return { level: () => level, hasLevels, showLevel, destroy() { offShown(); unmount(); offMonth?.(); offReconnect?.(); offFinished?.(); offPrefsChanged?.(); offNotes(); listeners.forEach(([type, handler]) => window.removeEventListener(type, handler)); clearTimeout(allowanceExpiry); leaveCosts(); calendar.destroy(); placed.destroy(); } };
}
