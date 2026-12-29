/** Dashboard › Costs while a monthly limit rules: the month as a calendar (docs/DESIGN.md "A limit's card").
 *
 *  First what is left and until when, then Consciousness in one row, then every day of the month with its sum. Both limits
 *  are the rows of settings_rows.js drawn as numbers in the text: a press turns the number into its field, and what is
 *  typed is saved, refused and undone by settings_controls.js, as in Full breakdown. A pressed day opens a sheet with its
 *  largest works.
 *
 *  The running month's amounts, its limit and Consciousness are one word of the app's state (costs.js hands it over); the days are
 *  this module's own read (`GET /api/cost-breakdown?view=month`, one day `?view=day`), asked when the page is shown, when
 *  another month is turned to and once when a new day has begun (`heed`). Nothing is polled, and painting never reads. Every
 *  date is said in the zone the month turns in, and an amount nobody knows is never $0. Every sentence is composed here, so a
 *  language change says the same facts again without a read (`paint`). */
import { apiFetch } from './api_client.js';
import { heldWake, heldWakeState } from './consciousness_words.js';
import { fmt, tr, tx } from './i18n.js';
import { patchMarkupRows, writeText } from './kept_rows.js';
import { isCoarsePointer, isStackLayout } from './layout.js';
import { DATE_SPACE, datesIn, optionalFiniteNumber, overLimit, turnsHere } from './limit_words.js';
import { openSheet } from './model_sheet.js';
import { controlIcon, fluentIcon } from './page_icons.js';
import { bindSettingRows, rowRefused, settingsFailed, settingsSnapshot } from './settings_controls.js';
import { rowById } from './settings_rows.js';
import { formatLimitUsd, limitUsdParts, number, plural } from './storage_format.js';
import { openTask } from './task_reference.js';
import { bindPopoverPosition } from './ui_interactions.js';
import { escapeHtmlAttr as esc } from './ui_primitives.js';

const MONTH_KEY = 'OUROBOROS_MONTHLY_BUDGET_USD';
const MIND_KEY = 'OUROBOROS_CONSCIOUSNESS_DAILY_USD';
const WEEK = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
const LAST_DAYS = 7;
const sentence = (...parts) => parts.filter(Boolean).join(' ').replace(DATE_SPACE, '$1$2\u00a0');

/* ---- Months and days as `2026-12` and `2026-12-08`: names on a calendar, so read in UTC wherever the reader is. One outside
        the running `year` carries its own. ----------------------------------------------------------------------------------- */
const sayDay = datesIn('UTC');
const instant = (day) => `${day}T00:00:00Z`;
const dated = (day, year, parts) => sayDay(instant(day), day.startsWith(year) ? parts : { ...parts, year: 'numeric' });
const monthName = (key, year) => dated(`${key}-01`, year, { month: 'long' });
const dayName = (day, year) => dated(day, year, { month: 'long', day: 'numeric' });
const daysIn = (key) => new Date(Date.UTC(Number(key.slice(0, 4)), Number(key.slice(5)), 0)).getUTCDate();
const weekday = (day) => (new Date(instant(day)).getUTCDay() + 6) % 7;  // Monday first
const monthAfter = (key, step) => new Date(Date.UTC(Number(key.slice(0, 4)), Number(key.slice(5)) - 1 + step, 1)).toISOString().slice(0, 7);
/** The calendar day an instant falls on in the zone the month turns in; '' for no instant or a zone this engine lacks. */
export function dayIn(zone, at = Date.now()) {
    if (!at || !zone) return '';
    try { return new Date(at).toLocaleDateString('en-CA', { timeZone: zone }); } catch { return ''; }
}

/** The unit a month's days are said in: whole dollars once a day of it costs a hundred, else cents. */
const unitFor = (values) => (Math.max(0, ...values) >= 100 ? 1 : 0.01);
function inUnits(steps, unit) {
    const digits = unit === 1 ? 0 : 2;
    return `$${(steps * unit).toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })}`;
}
const lessThan = (unit) => (unit === 1 ? '<$1' : '<$0.01');
const money = (value, unit) => (value === null ? '—' : value > 0 && Math.round(value / unit) === 0 ? lessThan(unit) : inUnits(Math.round(value / unit), unit));
/** Known amounts together; null when all that is known is that some have no price. */
function together(values) {
    const sum = values.reduce((all, value) => all + (value || 0), 0);
    return sum || !values.includes(null) ? sum : null;
}
/** The words of a total's parts, rounded so that they add up to the total's own: what rounding down leaves goes to the parts it
 *  cut most, and a part left with nothing says that it is less than one unit. null for an amount nobody knows. */
export function partWords(values, total, unit) {
    const steps = values.map((value) => (value || 0) / unit), whole = steps.map((step) => Math.floor(step + 1e-9));
    let owed = Math.round(total / unit) - whole.reduce((sum, step) => sum + step, 0);
    const byLoss = steps.map((step, at) => [step - whole[at], at]).filter(([loss]) => loss > 1e-9).sort((a, b) => b[0] - a[0]);
    for (const [, at] of byLoss) if (owed > 0) { whole[at] += 1; owed -= 1; }
    return values.map((value, at) => (value === null ? null : value > 0 && !whole[at] ? lessThan(unit) : inUnits(whole[at], unit)));
}

/** The running month's first lines, from the state's `accounting.month`: `{ state, figure, of, line, tone, side, ends, out,
 *  covered }`. `ends` is the day its money runs out ('' while that is not foreseen), `out` that nothing is left now, `covered`
 *  that the days to come before that are foreseen to have money. The zone is named where the month turns at another midnight
 *  than this device's. */
export function monthLead(facts) {
    const none = { of: '', line: '', tone: '', side: '', ends: '', out: false, covered: false };
    if (!facts) return { ...none, state: 'loading', figure: tx('Reading…') };
    const { zone, starts_at: starts, resets_at: resets, lasts_until: lasts } = facts, date = datesIn(zone);
    const [limit, spent] = [facts.limit_usd, facts.spent_usd].map(optionalFiniteNumber);
    const again = date(resets);
    const over = !again ? '' : turnsHere(starts) ? fmt('Starts over on {date}.', { date: { own: again } })
        : fmt('Starts over on {date} ({zone}).', { date: { own: again }, zone });
    if (spent === null || limit === null) return { ...none, state: 'unavailable', figure: tx('Unavailable'), line: sentence(over).replace(/\.$/, '') };
    const left = Math.max(0, optionalFiniteNumber(facts.left_usd) ?? limit - spent), out = spent >= limit, beyond = overLimit(spent, limit);
    const n = Math.trunc(optionalFiniteNumber(facts.waiting) || 0);
    const short = Boolean(lasts) && Date.parse(lasts) < Date.parse(resets);
    const lasting = !lasts || !again ? '' : short ? fmt('Lasts until about {date}.', { date: { own: date(lasts, { month: 'short', day: 'numeric' }) } })
        : fmt('Enough for all of {month}.', { month: { own: date(starts, { month: 'long' }) } });
    const waits = n <= 0 ? '' : out ? plural(n, '{n} paid task waits until then.', '{count} paid tasks wait until then.')
        : plural(n, '{n} stopped task goes on by itself.', '{count} stopped tasks go on by themselves.');
    const passed = beyond ? fmt('Over the limit by {amount}.', { amount: formatLimitUsd(beyond, limit) }) : '';
    const { amount, lessThan } = limitUsdParts(left, limit, 'left'), whole = limitUsdParts(spent, limit);
    const line = sentence(out ? passed : lasting, over, waits);
    return { state: 'available', figure: lessThan ? fmt('Less than {amount}', { amount }) : amount, of: tx('left of'), out, tone: out ? 'warn' : '',
        line: waits ? line : line.replace(/\.$/, ''), ends: out || !short ? '' : dayIn(zone, lasts), covered: Boolean(lasting) && !out,
        side: fmt(whole.lessThan ? 'Less than {amount} spent so far' : 'Spent {amount} so far', { amount: whole.amount }) };
}

/** Consciousness in one row, from the snapshot the same state body carries (consciousness_api.js): its state `{ text, tone }` as the
 *  host has it, the spend of its last 24 hours, and what a full month of such days could take. `out`: the month is not known to have
 *  anything left, so a stop the host put on its money is this month's; `room` is the time its allowance has room again, by costs.js.
 *  Of a month to come (`ahead`) only its day is said: what it spent and does is today's. */
export function mindRow(snapshot, { out = false, facts = null, key = '', room = '', ahead = false } = {}) {
    const daily = snapshot?.dailyUsd ?? null, limit = optionalFiniteNumber(facts?.limit_usd);
    const spent = ahead ? '' : fmt('{amount} of', { amount: snapshot && snapshot.spentUsd !== null ? formatLimitUsd(snapshot.spentUsd, daily) : '—' });
    const most = daily && limit && key ? daily * daysIn(key) : 0, of = formatLimitUsd(limit, limit, 'limit');
    const share = !most || snapshot.enabled === false ? '' : most >= limit ? fmt('Could take all of the {limit} a month', { limit: of })
        : fmt('At most {most} of the {limit} in a full month', { most: formatLimitUsd(most, daily, 'limit'), limit: of });
    const say = (text, tone = '') => ({ spent, share, text, tone });
    if (ahead) return say('');
    if (!snapshot) return say(tx('Not checked'));
    if (snapshot.enabled === false) return say(tx('Off'));
    if (snapshot.enabled === null) return say(tr('task.phase.unknown', 'State unknown'));
    if (heldWake(snapshot)) { const { word, mark } = heldWakeState(snapshot); return say(word, mark.hue === 'owner' ? 'warn' : ''); }
    const verdict = snapshot.allowanceStatus || snapshot.status;  // what the last wake met speaks only where nothing is said of now
    if (snapshot.status !== 'thinking') {
        if (daily === 0) return say(tx('Does not wake by itself'));
        if (out && snapshot.status === 'month_exhausted') return say(facts ? fmt('Rests with the month until {date}',
            { date: { own: datesIn(facts.zone)(facts.resets_at) } }).replace(DATE_SPACE, '$1$2\u00a0') : tx('Rests with the month'), 'warn');
        if (['exhausted', 'allowance_exhausted'].includes(verdict)) return say(room ? fmt('Resting until about {time}', { time: room }) : tx('Resting: its 24 hours are spent'), 'warn');
    }
    if (daily === null || snapshot.spentUsd === null || verdict === 'allowance_unknown') return say(tx('Not known now'));
    return say(fmt('Awake, {amount} left now', { amount: formatLimitUsd(Math.max(0, daily - snapshot.spentUsd), daily, 'left') }));
}

/** The days of a month to draw: `{ day, n, kind, value, unit, share, words, pending }`. `kind` is spent (or still being counted, or not
 *  known), none (nothing that day), today, out (today with nothing left), open (to come), ends (the money runs out) or dry (after
 *  that). A day that is over and missing in the answer was not read: that is not a day without spending. */
export function monthDays(key, { days = null, today = '', lead = null } = {}) {
    const known = new Map((days || []).map((row) => [row.day, row]));
    const values = [...known.values()].map((row) => optionalFiniteNumber(row.spent_usd) || 0);
    const peak = Math.max(0, ...values), unit = unitFor(values);
    const kindOf = (day, row, value) => {
        if (day === today) return lead?.out ? 'out' : 'today';
        if (today && day < today) return (row ? value !== 0 || row.pending_usd > 0 || row.pressed : days) ? 'spent' : 'none';
        return lead?.out || (lead?.ends && day > lead.ends) ? 'dry' : day === lead?.ends ? 'ends' : 'open';
    };
    return Array.from({ length: daysIn(key) }, (_, at) => {
        const day = `${key}-${String(at + 1).padStart(2, '0')}`, row = known.get(day), value = row ? optionalFiniteNumber(row.spent_usd) : null;
        const kind = kindOf(day, row, value);
        const words = { spent: money(value, unit), today: day === lead?.ends ? tx('Runs out') : tx('Today'), out: tx('Out'), ends: tx('Runs out') }[kind] || '';
        return { day, n: at + 1, kind, value, unit, words, share: peak > 0 ? (value || 0) / peak : 0, pending: row?.pending_usd > 0 };
    });
}

function cellHtml({ day, n, kind, words, share, value, unit, pending }, year) {
    const start = n === 1 ? `--day-start:${weekday(day) + 1};` : '', date = { own: dayName(day, year) };
    const inside = `<b>${n}</b><span>${esc(words)}</span>`;
    if (!['spent', 'today', 'out'].includes(kind)) return `<div class="costs-day" data-row-key="${day}" data-kind="${kind}" style="${start}">${inside}</div>`;
    const label = kind !== 'spent' ? fmt('{date}, today', { date }) : value === null ? fmt('{date}, no price known', { date })
        : fmt(pending ? '{date}, {amount}, still being counted' : '{date}, {amount}', { date, amount: money(value, unit) });
    // A day that begins to be pressed is another element, not the same one with a button's attributes: its key says so.
    return `<button type="button" class="costs-day" data-row-key="press:${day}" data-day="${day}" data-kind="${kind}"${kind === 'spent' && share < 0.42 ? ' data-low' : ''}`
        + ` style="${start}--share:${share.toFixed(3)}" aria-haspopup="dialog" aria-label="${esc(label)}">${kind === 'spent' ? '<i aria-hidden="true"></i>' : ''}${inside}</button>`;
}
const lastDayHtml = ({ day, n, value, unit, share }) => `<button type="button" class="costs-last-day" data-row-key="${day}" data-day="${day}" aria-haspopup="dialog">`
    + `<span class="costs-last-date"><b>${esc(tx(WEEK[weekday(day)]))}</b> ${n}</span><span class="costs-last-bar" aria-hidden="true"><i style="--share:${share.toFixed(3)}"></i></span>`
    + `<span class="costs-last-sum">${esc(money(value, unit))}</span></button>`;

const BRAIN = controlIcon('brain', 20), WORK = controlIcon('chat', 20), REST = controlIcon('list', 20);
/** What a pressed day says, from the server's `cost_day`: rows whose words add up to the day's own. */
export function dayRows(view, unit) {
    const amount = (part) => optionalFiniteNumber(part?.spent_usd);
    const rows = [...(view.works || []).map((part) => ({ part, icon: WORK, name: part.name || '', say: part.name ? '' : tx('A task without a name'), chat: part.chat_id, task: part.chat_id ? part.task_id : '' })),
        ...(view.consciousness ? [{ part: view.consciousness, icon: BRAIN, say: tx('Consciousness') }] : []),
        ...(view.outside ? [{ part: view.outside, icon: REST, say: tx('Outside any task') }] : [])]
        .sort((a, b) => (amount(b.part) ?? -1) - (amount(a.part) ?? -1));
    if (view.more) rows.push({ part: view.more, icon: '', more: true, say: fmt('and {count} more', { n: view.more.works, count: number(view.more.works) }) });
    const sums = partWords(rows.map(({ part }) => amount(part)), amount(view) || 0, unit);
    return rows.map((row, at) => ({ ...row, sum: sums[at] ?? tx('No price') }));
}
function dayRowHtml({ icon, name, say, task, chat, more, sum }) {
    const words = `<span class="costs-day-glyph" aria-hidden="true">${icon}</span><span class="costs-day-name"${say ? '' : ' data-i18n-authored'}>${esc(say || name)}</span><b>${esc(sum)}</b>`;
    return task ? `<li><button type="button" class="costs-day-row" data-day-work="${esc(task)}" data-day-chat="${esc(chat)}">${words}</button></li>`
        : `<li class="costs-day-row"${more ? ' data-more' : ''}>${words}</li>`;
}
/** The most that calls without a final outcome may still add to a day or to the month. */
const mayAdd = (pending, unit) => inUnits(Math.ceil(pending / unit - 1e-9), unit);
const DAY_REFUSED = Object.freeze({ not_counted: 'This day is not counted yet.', ledger_unavailable: 'The usage ledger could not be read, so this day is unknown.' });

// A limit as a number in the text: the number, and its field, which stands in its place while it is being changed.
const numberHtml = (key, label, name) => `<span class="costs-number"><button type="button" class="btn btn-default costs-number-now" data-costs-number title="${label}">—</button>`
    + `<span class="costs-number-field" data-costs-field hidden><span aria-hidden="true">$</span><input id="costs-month-${key}" data-setting-control inputmode="decimal" autocomplete="off" type="text" aria-label="${name}" aria-describedby="costs-month-${key}-result"></span></span>`;
const resultHtml = (key) => `<span class="ui-result costs-number-result" id="costs-month-${key}-result" data-setting-result role="status" aria-live="polite"></span>`;
const turnHtml = (step, label) => `<button type="button" class="btn btn-default costs-month-turn" data-costs-turn="${step}" aria-label="${label}">${fluentIcon(step < 0 ? 'chevron-left' : 'chevron-right', 16, 'regular')}</button>`;
const PAGE = `
        <header class="costs-month-head" data-setting-row="${MONTH_KEY}">
            <p class="costs-month-sum"><b class="costs-month-figure" data-costs-figure data-i18n-fmt=""></b> <span class="costs-month-of" data-costs-of data-i18n-fmt=""></span> ${numberHtml(MONTH_KEY, 'Change the monthly limit', 'Limit for each month')}</p>
            <div class="costs-month-line">
                <span data-costs-lift hidden><button type="button" class="consciousness-inline-link ui-hit-area" data-setting-no-limit>Remove the monthly limit</button></span>${resultHtml(MONTH_KEY)}
                <p class="ui-status" data-costs-line data-i18n-fmt=""></p><p class="costs-month-side" data-costs-side data-i18n-fmt=""></p>
            </div>
            <div class="costs-month-turns">${turnHtml(-1, 'Previous month')}<h3 class="costs-month-name" data-costs-name data-i18n-fmt="" aria-live="polite"></h3>${turnHtml(1, 'Next month')}</div>
        </header>
        <section class="costs-mind" data-setting-row="${MIND_KEY}" aria-label="Consciousness, limit for a day">
            <span class="costs-mind-glyph" aria-hidden="true">${BRAIN}</span>
            <p class="costs-mind-name"><b>Consciousness</b> <span class="ui-status" data-costs-mind data-i18n-fmt=""></span></p>
            <p class="costs-mind-sum"><span data-costs-mind-spent data-i18n-fmt=""></span> ${numberHtml(MIND_KEY, 'Change the daily limit', 'Consciousness limit for a day')} <span>a day</span></p>
            <div class="costs-mind-line"><p data-costs-mind-share data-i18n-fmt=""></p>${resultHtml(MIND_KEY)}</div>
        </section>
        <p class="ui-status costs-month-status" role="status" hidden><span data-costs-status data-i18n-fmt=""></span> <button type="button" class="consciousness-inline-link ui-hit-area" data-costs-again>Try again</button></p>
        <div class="costs-calendar">
            <div class="costs-week" aria-hidden="true">${WEEK.map((name) => `<span data-letter="${name[0]}">${name}</span>`).join('')}</div>
            <div class="costs-days" data-costs-days data-i18n-fmt=""></div>
            <p class="costs-key" aria-hidden="true"><span data-key="spent">spent</span><span data-key="today">today</span><span data-key="covered">covered</span><span data-key="ends">runs out</span><span data-key="out">limit reached</span></p>
        </div>
        <section class="ui-card costs-last" data-costs-last hidden>
            <div class="costs-last-head"><h3 data-costs-last-name data-i18n-fmt=""></h3><span data-costs-last-sum data-i18n-fmt=""></span></div>
            <div data-costs-last-days data-i18n-fmt=""></div>
        </section>
        <div class="costs-month-foot"><button type="button" class="costs-full" data-costs-full>Full breakdown${fluentIcon('chevron-right', 16, 'regular')}</button><p><span data-costs-note data-i18n-fmt=""></span> <span>Subscriptions are not counted here</span></p></div>`;

const readView = async (query, signal) => (await apiFetch(`/api/cost-breakdown?${query}`, { signal })).json();

/**
 * Draws the page into `host` (one level of costs.js). `onFull(opener)` opens Full breakdown, `onAgain()` reads again what of
 * the page's other facts failed. Answers `{ paint, show, heed, close, leave, capture, focusLimit, lifted, destroy }`: `paint(word)`
 * takes the state's month (`facts`) and Consciousness (`snapshot`, `room`) and says the page again; `show()` reads the days, the page
 * being shown; `heed()` asks for them once more when the state's word finds another day begun; `close()` closes the sheet and the
 * fields, for Full breakdown; `leave()` ends the visit to Costs: its receipts, its read and, unless a return brings it back
 * (`capture()` answers what does), the month turned to.
 */
export function mountCostMonth(host, { onFull = () => {}, onAgain = () => {}, read = readView } = {}) {
    host.innerHTML = PAGE;
    const parts = Object.fromEntries(['figure', 'of', 'name', 'line', 'side', 'mind', 'mind-spent', 'mind-share', 'status', 'again', 'days', 'last', 'last-name',
        'last-sum', 'last-days', 'note'].map((name) => [name, host.querySelector(`[data-costs-${name}]`)]));
    const [monthNode, mindNode] = [MONTH_KEY, MIND_KEY].map((key) => host.querySelector(`[data-setting-row="${key}"]`));
    const [back, on] = host.querySelectorAll('[data-costs-turn]');
    let word = { facts: null, snapshot: null, room: '' };
    let chosen = '';          // the month turned to, '' for the running one
    let left = false;         // Costs was left since: its next visit begins on the running month
    // What is known of a month by its key: `view` its last answer, null for none; `failed` that a later read brought none; `on`
    // the day it was asked for on, by this device's clock or the server's, whichever is later.
    const known = new Map();
    let newest = null;        // the server's last answer of all: its today, and its month while no state has said one
    let out = null;           // the read under way, of the month `key`
    let cells = [];           // the days as they are drawn
    let sheet = null;         // a pressed day's (`day`)
    const facts = () => word.facts || newest?.now || null;
    const running = () => facts()?.key || '';
    const shown = () => chosen || running();
    const current = () => shown() === running();
    const later = (a, b) => (a > b ? a : b || '');
    /** This device's day in the zone the month turns in; '' outside the month that runs, which the server's word alone turns. */
    const clock = () => { const day = dayIn(facts()?.zone); return day.startsWith(running()) ? day : ''; };
    /** Whether the month on screen is to be asked for: it is not on its way, and was never read or on a day that has ended. */
    const due = () => { const key = shown(), held = known.get(key); return out?.key !== key && key <= running() && (!held || clock() > held.on); };

    /* The two numbers. A field is open while it is typed in or holds a refused text, else its number stands: the limit in force
       by the same word as the amount beside it. What was typed and is not confirmed stays in the field and in the row's line. */
    const rows = [MONTH_KEY, MIND_KEY].map((key) => ({ ...rowById(key), inText: true }));
    const refused = (node) => rowRefused(node.dataset.settingRow);
    let lifting = false;  // Remove was the last thing pressed here
    const pieces = (node) => ({ now: node.querySelector('[data-costs-number]'), field: node.querySelector('[data-costs-field]'),
        input: node.querySelector('[data-setting-control]'), lift: node.querySelector('[data-costs-lift]') });
    function sayNumber(node) {
        const { now, input } = pieces(node), limit = node === monthNode ? facts()?.limit_usd : word.snapshot?.dailyUsd ?? settingsSnapshot()?.[MIND_KEY];
        writeText(now, formatLimitUsd(limit, limit, 'limit'));
        // Not to be pressed before the settings are read, nor beside another month: what would change is today. Under a save it keeps the focus.
        now.disabled = !current() || Boolean(input.disabled && !input.dataset.settingBusy);
        node.querySelector('[data-setting-result]').hidden = !current();  // so an answer with its Undo waits for the return
    }
    function turnField(node, open) {
        const { now, field, input, lift } = pieces(node), at = document.activeElement;
        // WebKit gives a pressed button no focus: the page around it holds the keyboard then.
        const free = !at || at === document.body || node.contains(at) || Boolean(at.contains?.(node));
        now.hidden = open;
        field.hidden = !open;
        if (lift) lift.hidden = !open;
        node.toggleAttribute('data-editing', open);
        if (open && free) { input.focus({ preventScroll: true }); input.select?.(); }
    }
    // Remove stands beside the field, so the editor is both: what was typed is saved, and the number comes back, as both are left.
    const editorOf = (at) => (at?.matches?.('[data-setting-control], [data-setting-no-limit]') ? at.closest('[data-setting-row]') : null);
    const limits = bindSettingRows(host, { rows, saves: true, onPaint: (_settings, _row, node) => sayNumber(node), onTyped(row, outcome) {
        // The text stands in its field again, with why it was not saved beside it.
        if (outcome?.state === 'refused' && current()) turnField(row.id === MONTH_KEY ? monthNode : mindNode, true);
    } });
    host.addEventListener('input', () => { lifting = false; });
    function closeField(node) {
        pieces(node).now.hidden = false;
        pieces(node).now.focus({ preventScroll: true });
        turnField(node, false);
    }
    // After settings_controls.js, which takes an unsaved text back at Escape in its field: that press is spent on the number.
    host.addEventListener('keydown', (event) => {
        const node = editorOf(event.target), onRemove = event.target?.matches?.('[data-setting-no-limit]');
        if (!node || event.isComposing || (event.key !== 'Escape' && (onRemove || event.key !== 'Enter'))) return;
        event.preventDefault();
        if (onRemove) limits.takeBack(pieces(node).input);
        if (refused(node)) pieces(node).input.dataset.settingDirty = '1';  // Enter sends a refused text once more: the connection may be back
        closeField(node);
    });
    host.addEventListener('focusout', (event) => {
        const node = editorOf(event.target);
        if (!node || editorOf(event.relatedTarget) === node) return;
        if (document.activeElement === event.target) return;  // another window came in front: half a sum is no sum, and the field waits
        const { input } = pieces(node);
        if (input.dataset.settingDirty === '1') limits.save(input);
        if (refused(node)) return;
        limits.paint();  // left, a field shows what stands: the limit may have moved elsewhere meanwhile
        turnField(node, false);
    });
    // The act beside an open field is pressed before the field is left, which would take it away under the press.
    host.addEventListener('mousedown', (event) => { if (event.target?.closest?.('[data-costs-lift]')) event.preventDefault(); });

    /* The month. */
    function paint(next = {}) {
        word = { ...word, ...next };
        if (chosen === running()) chosen = '';  // the month to come has begun
        if (sheet && sheet.day.slice(0, 7) !== shown()) sheet.close({ focus: false });  // and this one is over, with its days
        for (const [old, { on }] of known) if (old < running() && on.startsWith(old)) known.delete(old);  // read while it ran: its last charges came later
        const month = facts(), key = shown(), held = known.get(key), view = held?.view, lead = monthLead(month), limit = optionalFiniteNumber(month?.limit_usd);
        const past = key < running(), ahead = key > running(), here = current();
        // An answer read before midnight, or by a server a minute behind, calls no old day today.
        const today = later(newest?.today, clock()), year = running().slice(0, 4), name = key ? { own: monthName(key, year) } : '';
        cells = key ? monthDays(key, { days: view?.days, today, lead: here ? lead : null }) : [];
        const sum = (days) => money(together(days.map(({ value }) => value)), cells[0].unit);
        const tone = (node, value) => { if (value) node.dataset.tone = value; else delete node.dataset.tone; };
        host.dataset.lead = lead.state;
        if (here) host.removeAttribute('data-elsewhere'); else host.setAttribute('data-elsewhere', past ? 'past' : 'ahead');
        mindNode.hidden = past;
        [monthNode, mindNode].forEach(sayNumber);
        writeText(parts.name, name && tx(name.own));
        writeText(parts.figure, here ? lead.figure : ahead ? formatLimitUsd(limit, limit, 'limit') : !held ? tx('Reading…') : view?.days ? sum(cells) : '—');
        writeText(parts.of, here ? lead.of : ahead ? fmt('for {month}', { month: name }) : fmt('spent in {month}', { month: name }));
        writeText(parts.line, here ? lead.line : ahead ? fmt('Starts over on {date}, whatever is left before it', { date: { own: dayName(`${key}-01`, year) } }) : '');
        tone(parts.line, here && lead.tone);
        writeText(parts.side, here ? lead.side : '');
        const since = month?.since || '';
        back.disabled = !key || !since || key <= since;
        on.disabled = !key || ahead;
        mindNode.toggleAttribute('data-unread', word.snapshot === null);  // the line of its share comes with the first answer
        const mind = mindRow(word.snapshot, { out: lead.out || lead.state !== 'available', facts: month, key, room: word.room, ahead });
        writeText(parts.mind, mind.text);
        tone(parts.mind, mind.tone);
        writeText(parts['mind-spent'], mind.spent);
        writeText(parts['mind-share'], mind.share);
        // The days, and on a phone the last of them again with their sums.
        patchMarkupRows(parts.days, cells.map((cell) => cellHtml(cell, year)));
        const keyed = { spent: true, today: here && !lead.out, covered: here && lead.covered, ends: here && Boolean(lead.ends), out: here && lead.out };
        host.querySelectorAll('[data-key]').forEach((node) => { node.hidden = !keyed[node.dataset.key]; });
        const last = view?.days ? cells.filter(({ kind }) => kind === 'spent' || kind === 'none').slice(-LAST_DAYS).reverse() : [];
        const most = Math.max(0, ...last.map(({ value }) => value || 0));
        parts.last.hidden = !last.length;
        writeText(parts['last-name'], !last.length ? '' : past ? fmt('Last days of {month}', { month: name }) : tx(last.length === LAST_DAYS ? 'Last 7 days' : 'Days before today'));
        writeText(parts['last-sum'], last.length ? sum(last) : '');
        patchMarkupRows(parts['last-days'], last.map((row) => lastDayHtml({ ...row, share: most ? (row.value || 0) / most : 0 })));
        if (sheet) {
            sheet.anchor.setAttribute('aria-expanded', 'true');  // its row was written over
            sheet.follow();  // in the unit the days have now
        }
        // What the sums leave out, and where the days begin.
        const all = (part) => (view?.days || []).reduce((total, row) => total + (optionalFiniteNumber(row[part]) || 0), 0), pending = ahead ? 0 : (here ? word.pending : null) ?? all('pending_usd');
        const unpriced = past ? all('unpriced') : ahead ? 0 : Math.trunc(optionalFiniteNumber(month?.unpriced) || 0);
        const earlier = optionalFiniteNumber(view?.earlier_usd), first = view?.days && key === since, begins = first && { own: dayName(`${since}-01`, year) };
        const note = sentence(unpriced > 0 && plural(unpriced, '{n} call without a price.', '{count} calls without a price.'),
            pending > 0 && fmt('Up to {amount} unconfirmed.', { amount: mayAdd(pending, cells[0].unit) }),
            first && (earlier > 0 ? fmt('Counted by day from {date}, {amount} before.', { date: begins, amount: formatLimitUsd(earlier, 0) })
                : fmt('Counted by day from {date}.', { date: begins })));
        writeText(parts.note, note);
        const asked = !held && out?.key === key, failed = held?.failed === true, locked = here && settingsFailed();
        const status = asked ? 'Reading the days…' : failed ? 'The days could not be read.' : locked ? 'Settings could not be read.'
            : view?.no_days === 'counting' ? 'Counting this month…' : view?.no_days ? 'This month is not counted by day yet.' : '';
        writeText(parts.status, status && tx(status));
        parts.status.parentElement.hidden = !status;
        parts.status.parentElement.toggleAttribute('data-reading', asked);
        parts.again.hidden = !(failed || locked);
    }

    /** Read the days of the month on screen. What stands stays until the answer, and past a read that fails: it was spent. */
    async function ask() {
        const key = shown(), day = clock() || (running() && `${running()}-01`), mine = Object.assign(new AbortController(), { key });
        out?.abort();
        out = mine;
        paint();
        const view = await read(`view=month${chosen ? `&month=${encodeURIComponent(chosen)}` : ''}`, mine.signal).then((said) => said?.cost_month || null, () => null);
        if (out !== mine) return;
        out = null;
        if (view?.available === true) {
            newest = view;
            known.set(view.month, { view, failed: false, on: later(view.today, day) });
            view.days?.forEach((row) => { row.pressed = row.day === sheet?.day; });  // an open sheet's day keeps the button it stands on
            sheet?.read();  // and its works add up to what the day has now
        } else known.set(key, { view: known.get(key)?.view || null, failed: true, on: day });
        paint();
    }
    /** The page is shown: its month is read anew, another one when it is turned to. A month to come has nothing to ask for. */
    function show() {
        if (left) chosen = '';
        left = false;
        for (const key of known.keys()) if (key !== shown()) known.delete(key);
        if (shown() > running()) paint(); else void ask();
    }
    /** The state's word on a page that is on screen: a new day, or a new month, is noticed here and nowhere else, once. */
    function heed() { if (running() && current() && due()) void ask(); }

    function turn(step) {
        close();
        if (current()) [monthNode, mindNode].forEach((node) => limits.takeBack(pieces(node).input));  // typed and not saved; a refusal that came since is still to be read
        chosen = monthAfter(shown(), step);
        paint();
        if (due()) void ask();
    }

    /* A pressed day. It was just added up from its own calls, so its answer is its cell too, until the month is read again. */
    function openDay(day, anchor, pointer) {
        if (sheet?.anchor === anchor) { sheet.close({ focus: true }); return; }
        const [head, body] = ['costs-day-head', 'costs-day-body'].map((name) => Object.assign(document.createElement('div'), { className: name }));
        const control = new AbortController();
        head.tabIndex = -1;
        [head, body].forEach((node) => node.setAttribute('data-i18n-fmt', ''));
        const say = (words) => `<p class="costs-day-note" role="status">${esc(words)}</p>`;
        const write = (node, html) => { if (node.drawn !== html) node.innerHTML = node.drawn = html; };  // unchanged, it keeps the focus in it
        let answer;
        const date = dayName(day, running().slice(0, 4));
        const paintDay = () => {
            const view = answer?.available === true ? answer : null, { value, unit } = cells.find((each) => each.day === day);
            write(head, `<h3>${esc(`${tx(sayDay(instant(day), { weekday: 'long' }))}, ${tx(date)}`)}</h3><b>${esc(money(value ?? optionalFiniteNumber(view?.spent_usd), unit))}</b>`);
            if (!view) { write(body, say(tx(answer === undefined ? 'Reading this day…' : DAY_REFUSED[answer?.error_code] || 'This day could not be read.'))); return; }
            const unpriced = Math.trunc(view.unpriced || 0), pending = optionalFiniteNumber(view.pending_usd) || 0;
            const notes = sentence(unpriced > 0 && plural(unpriced, '{n} call without a price.', '{count} calls without a price.'),
                pending > 0 && fmt('Still being counted: up to {amount} more.', { amount: mayAdd(pending, unit) }));
            const listed = dayRows(view, unit);
            write(body, (listed.length ? `<ul class="costs-day-rows">${listed.map(dayRowHtml).join('')}</ul>` : notes ? '' : say(tx('Nothing was spent.'))) + (notes ? say(notes) : ''));
        };
        const mine = sheet = openSheet({ anchor, label: date, name: 'costs-day-sheet', parts: [head, body], returnFocus: anchor, paint: paintDay,
            start: () => head, stack: isStackLayout, coarse: isCoarsePointer, place: (el, by) => bindPopoverPosition(el, { anchor: by }),
            onClose() {
                control.abort();
                anchor.removeAttribute('aria-expanded');
                sheet = null;  // a sheet opened over this one closes it first, before it is this module's own
                host.toggleAttribute('data-day-open', false);
            } });
        Object.assign(mine, { day, follow: paintDay, read: () => void read(`view=day&day=${encodeURIComponent(day)}`, control.signal).then((said) => said?.cost_day || null, () => null).then((view) => {
            if (!mine.isOpen() || (answer?.available && !view?.available)) return;  // what was read stands past a read that fails
            answer = view;
            const month = known.get(day.slice(0, 7))?.view;
            if (view?.available && month?.days) month.days = [...month.days.filter((row) => row.day !== day), { ...view, pressed: true }];
            if (view?.available) paint(); else paintDay();
            mine.reposition();
        }) });
        if (pointer) {  // WebKit gives the sheet the ring of whatever held the focus before the press; a key brings it back
            mine.el.dataset.pointerFocus = '';
            mine.el.addEventListener('keydown', () => { delete mine.el.dataset.pointerFocus; }, { once: true });
        }
        anchor.setAttribute('aria-expanded', 'true');
        host.toggleAttribute('data-day-open', true);
        body.addEventListener('click', (event) => {
            const door = event.target.closest?.('[data-day-work]');
            if (!door) return;
            mine.close({ focus: false });
            openTask(door.dataset.dayWork, door.dataset.dayChat, anchor);
        });
        mine.read();
    }

    host.addEventListener('click', (event) => {
        const hit = (selector) => event.target?.closest?.(selector);
        if (hit('[data-costs-number]')) turnField(hit('[data-setting-row]'), true);
        else if (hit('[data-setting-no-limit]')) { lifting = true; closeField(monthNode); }
        else if (hit('[data-costs-turn]')) turn(Number(hit('[data-costs-turn]').dataset.costsTurn));
        else if (hit('[data-costs-again]')) { onAgain(); if (known.get(shown())?.failed) void ask(); }
        else if (hit('[data-day]')) openDay(hit('[data-day]').dataset.day, hit('[data-day]'), event.detail > 0);  // a key's click counts none
        else if (hit('[data-costs-full]')) onFull(hit('[data-costs-full]'));
    });

    function close() {
        [monthNode, mindNode].forEach((node) => turnField(node, false));
        sheet?.close({ focus: false });
    }
    function leave() {
        limits.leave();
        close();
        out?.abort();
        out = null;
        left = true;
    }
    // A work's chat comes back to the month and the day it was opened from: the day is still drawn, so it has its focus again.
    const capture = () => { const month = chosen; return () => { chosen = month; left = false; paint(); }; };
    paint();
    // `lifted`: Remove was the last thing done here; an engine may have let the focus go with its field by then.
    return { paint, show, heed, close, leave, capture, lifted: () => lifting, focusLimit: () => pieces(monthNode).now.focus({ preventScroll: true }),
        destroy() { leave(); limits.dispose(); } };
}
