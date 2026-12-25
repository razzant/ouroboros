// The words of a watch schedule (`trigger.type` 'watch') in Activity › Scheduled: what is watched, how often it is
// checked, how many tasks it may start and what the last check said. Only the public fields named here are read,
// never a tool's arguments, a binding or a value it read. Activity does not poll, so every time is an instant
// rather than "now", and a failed check says when the source was last read well.
import { elapsedWords, scheduleInstantHtml } from './activity_clock.js';
import { fmt } from './i18n.js';
import { escapeHtmlAttr as esc } from './ui_primitives.js';

export const isWatch = (s) => String(s?.trigger?.type || '') === 'watch';

// What makes the watch trigger (`trigger.mode`); a mode this page does not know is not guessed.
const CONDITIONS = {
    change: 'when the field changes',
    equals: 'when it reaches the chosen value',
    key: 'for new items',
    windows: 'when a window opens',
};
const HISTORY = new Set(['ended', 'limit-reached']);

// Free text (a reason, a tool, a field) only fills a template, so it never becomes a translation key.
const words = (template, params) => esc(fmt(template, params));
const skip = (html) => `<span data-i18n-skip>${html}</span>`;

// One instant inside translated words: the words are escaped, the instant stays the row's own <time> element.
function when(template, value, timeZone) {
    if (!value) return '';
    const slot = '\u0001';
    return words(template, { time: slot }).replace(slot, () => scheduleInstantHtml(value, { timeZone }));
}

// Whole hours read as a span; any other interval keeps its exact minutes.
const intervalWords = (minutes) => (minutes % 60 ? fmt('{n} min', { n: minutes }) : elapsedWords(minutes * 60));

// `trigger.path` lists the keys and indexes into the tool's answer, written as one access path with a key that is not a
// plain name quoted, so two paths never read alike. An empty list, or anything else, is not drawn.
function fieldPath(path) {
    if (!Array.isArray(path) || !path.every((key) => typeof key === 'string' || Number.isInteger(key))) return '';
    return path.map((key) => (Number.isInteger(key) ? `[${key}]`
        : /^[A-Za-z_][A-Za-z0-9_-]*$/.test(key) ? `.${key}` : `[${JSON.stringify(key)}]`)).join('').replace(/^\./, '');
}

// `max_runs` 0 is no limit, else a cap; `runs` counts the tasks admitted, which says nothing of a start or a
// delivery. A count of 0 is a count; a missing one is left out.
function capWords(max, runs, windows) {
    const cap = !Number.isInteger(max) || max < 0 ? words('task limit not reported')
        : max === 0 ? (windows ? words('until the window limit') : words('no task limit'))
            : max === 1 ? words('1 task max')
                : words('{n} tasks max', { n: max });
    return [cap, Number.isInteger(runs) && runs >= 0 ? words('{n} triggered', { n: runs }) : ''];
}

// The last check and what comes next. Only a `live` watch has a first check pending, a next check or a current task
// time; after a failed check, or in a state this page does not know, the task time is only the last one known. A
// pending state with a previous check is a fresh read owed after an edit, a switch or a restart: the previous check
// time is only the last one known, and neither the old cadence's next check nor a task time from the observation it
// replaced is promised.
function checkHtml(s, { live, viewerZone }) {
    const status = s.watch_status || {};
    const state = String(status.state || '');
    const reason = String(status.reason || '').trim();
    const zone = String(s.timezone || '').trim();
    const timeZone = zone || undefined;
    const failed = state === 'unavailable';
    const read = status.last_success_at || status.last_checked_at;
    const recheck = live && state === 'pending' && !!read;  // pending after a change: the check is due at once
    const atoms = [];
    if (failed) {
        atoms.push(reason ? words('last check failed: {reason}', { reason }) : words('last check failed'));
        atoms.push(status.last_success_at ? when('last good check {time}', status.last_success_at, timeZone)
            : words('no successful check yet'));
    } else if (state === 'ready') {
        atoms.push(when('checked {time}', read, timeZone));
    } else {
        const first = HISTORY.has(state) ? '' : state !== 'pending' ? words('check state not reported')
            : live ? (recheck ? words('check pending') : words('first check pending')) : '';
        atoms.push(first, reason ? esc(reason) : '', when(recheck ? 'last known check {time}' : 'checked {time}', read, timeZone));
    }
    // A settled run's own line carries its time; otherwise say when the watch last triggered.
    if (!s.outcome?.ended_at) atoms.push(when('last triggered {time}', status.last_triggered_at, timeZone));
    if (live) {
        if (recheck) {
            // The check is due at once, not at the old cadence's time, and a task time from the rejected
            // observation is only the last one known.
            atoms.push(when('last known task time {time}', status.due_at, timeZone));
        } else {
            const past = Date.parse(status.next_check_at) <= Date.now();
            atoms.push(when(past ? 'check due {time}' : failed ? 'next try {time}' : 'next check {time}', status.next_check_at, timeZone));
            const current = state === 'ready' || state === 'pending';
            atoms.push(when(!current ? 'last known task time {time}' : 'task due {time}', status.due_at, timeZone));
        }
    }
    const said = atoms.filter(Boolean);
    if (!said.length) return '';
    const zoned = zone && zone !== viewerZone && said.some((atom) => atom.includes('<time '));
    const warn = failed && live;
    return `<span class="activity-sub${warn ? ' ui-status' : ''}"${warn ? ' data-tone="warn"' : ''} data-i18n-skip>`
        + `${said.join(' · ')}${zoned ? ` (${esc(zone)})` : ''}</span>`;
}

// Time windows (`mode` 'windows'): every window a task has started is remembered for good, so one is never started
// twice; a task may carry several, so this is a count of windows beside the count of tasks. When that memory is full
// the watch ends, whatever `max_runs` says. Both numbers come from the host; one without the other says nothing.
function windowWords(status) {
    const { window_limit: limit, windows_used: used } = status || {};
    if (!Number.isInteger(limit) || limit <= 0 || !Number.isInteger(used) || used < 0) return '';
    return words('{used} of {limit} windows used · the watch ends at this limit', { used, limit: String(limit) });
}

/** A watch row's own words for `scheduleRowHtml`: `running` says the schedule is active and waits for nothing, `label`
 * is the authored condition, `reason` the failure or end the host summarised. A watch always starts a task; the count
 * of a check's changes, new items or windows goes into that one task. */
export function watchRow(s, { own, running, viewerZone }) {
    const trigger = s.trigger || {};
    const status = s.watch_status || {};
    const state = String(status.state || '');
    const live = running && !HISTORY.has(state);
    const windows = trigger.mode === 'windows';
    const minutes = Number(trigger.interval_minutes);
    const interval = minutes > 0 ? intervalWords(minutes) : '';
    // A window can shorten the normal cadence; the Details explain when and how often.
    const cadence = windows ? 'regular interval {interval}' : live ? 'checks every {interval}' : 'every {interval}';
    const path = fieldPath(trigger.path);
    const summary = [
        words(own ? "Ouroboros's watch" : 'Watch'),
        interval ? words(cadence, { interval }) : words('check interval not reported'),
        CONDITIONS[trigger.mode] ? words(CONDITIONS[trigger.mode]) : '',
        words('matches grouped'),
        ...capWords(trigger.max_runs, status.runs, windows),
    ].filter(Boolean).join(' · ');
    // A limit-reached watch ended at its task cap or at the memory of started windows ('windows' mode): the two say
    // different things, and the numbers are already in the Details.
    const windowFull = windows && Number.isInteger(status.window_limit) && status.window_limit > 0
        && Number.isInteger(status.windows_used) && status.windows_used >= status.window_limit;
    const facts = [
        trigger.tool ? words('source tool {tool}', { tool: String(trigger.tool) }) : '',
        path ? words('field {path}', { path }) : '',
        windows ? windowWords(status) : '',
        windows ? words('Extra checks near a window’s opening or expiry, or when the last reading expires, may be as close as 30 seconds apart.') : '',
        !live ? '' : words('Disable pauses this watch; Delete removes it. A task already started keeps its own Stop.'),
    ].filter(Boolean).join(' · ');
    return {
        label: String(trigger.label || '').trim(),
        reason: String(status.reason || '').trim(),
        summary: skip(summary),
        check: checkHtml(s, { live, viewerZone }),
        facts: facts ? skip(facts) : '',
        // A status word in the row's line, like its `active` or `withdrawn`: English here, translated by the overlay.
        finished: state === 'ended' ? 'ended' : state === 'limit-reached' ? (windowFull ? 'window limit reached' : 'task limit reached') : 'finished',
        history: skip(words('finished · history')),
    };
}
