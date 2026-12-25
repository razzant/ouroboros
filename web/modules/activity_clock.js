// How Activity says time. How long a task has run, in words, a queue row's two clocks said as one while they read the
// same (the queue read's wall time since its start and counted execution time, whether or not a limit is set,
// CLIENT_CONTRACT); and a schedule's stored instant for the owner.
import { fmt } from './i18n.js';
import { escapeHtmlAttr as esc } from './ui_primitives.js';

/** How long a task has run, in words (DESIGN §2): «45s», «9 min», «1 h 30 min», from a whole day «3 d 18 h»; never
 * «1700s» or «90 h 28 min». A duration the row does not carry is '' — unknown is never «0s». */
export function elapsedWords(seconds) {
    const value = Number(seconds);
    if (seconds === null || seconds === '' || !Number.isFinite(value)) return '';
    const total = Math.max(0, Math.round(value));
    if (total < 60) return fmt('{n}s', { n: total });
    const days = Math.floor(total / 86400), dayHours = Math.floor(total % 86400 / 3600);
    if (days) return dayHours ? fmt('{days} d {hours} h', { days, hours: dayHours }) : fmt('{n} d', { n: days });
    const minutes = Math.round(total / 60);
    if (minutes < 60) return fmt('{n} min', { n: minutes });
    const hours = Math.floor(minutes / 60), rest = minutes % 60;
    return rest ? fmt('{hours} h {minutes} min', { hours, minutes: rest }) : fmt('{n} h', { n: hours });
}

// A duration's own number and unit, kept on one line with a non-breaking space in place of the ordinary one between
// them, so a narrow row never strands the bare number («8» alone, its unit starting the next line). A line may still
// break after a unit, between the two clocks or before the words that follow. Only the caption below carries this: the
// single bare duration elsewhere (DESIGN §2) keeps every ordinary space, free to wrap anywhere it must.
const NUMBER_UNIT_SPACE = /(\d)\s+(?=\p{L})/gu;
const keepNumberWithUnit = (words) => words.replace(NUMBER_UNIT_SPACE, '$1\u00a0');

/** A running queue row's time: its elapsed duration alone while the counted execution time is not carried (`execution`
 * null, or not a finite nonnegative number) or reads the same; otherwise both, named, and execution past the elapsed time
 * says it includes earlier runs (work carried from before this clock's origin); a smaller one does not prove nothing was carried.
 * The execution clock exists with or without a limit; it leaves out recorded quota waits, budget pauses, sleep and owner
 * Pause, while an ordinary wait for a tool or an answer counts. It is not CPU or model time, and the difference is no wait. The
 * two compare at the hundredths the wall clock arrives in: 59.50 s elapsed and 59.496 s execution read one «1 min». */
export function queueClockWords(elapsed, execution = null) {
    // Number.isFinite never coerces, so a malformed clock (an object, a string) is absent rather than thrown on.
    const [wall, budget] = [elapsed, execution].map((value) => (Number.isFinite(value) && value >= 0 ? Number(value.toFixed(2)) : null));
    const spent = elapsedWords(wall), charged = elapsedWords(budget);
    if (!spent || !charged || charged === spent) return spent;
    const [tightSpent, tightCharged] = [spent, charged].map(keepNumberWithUnit);
    return budget > wall
        ? fmt('{elapsed} elapsed · {execution} counted as execution, including earlier runs', { elapsed: tightSpent, execution: tightCharged })
        : fmt('{elapsed} elapsed · {execution} counted as execution', { elapsed: tightSpent, execution: tightCharged });
}

/** A stored UTC schedule instant for the owner in ONE zone: the schedule's own (`timeZone`, the zone its cadence is
 * said in), else this viewer's. One fixed English format inside the English line (never the browser's locale, which
 * mixed two languages in one line); the exact UTC instant stays in `datetime`/`title`. Records stay UTC; an
 * unparseable value is shown raw rather than guessed. */
export function scheduleInstantHtml(value, { timeZone, includeYear = false, disambiguate = false } = {}) {
    const raw = String(value || '');
    const parsed = new Date(raw);
    if (!raw || Number.isNaN(parsed.getTime())) return esc(raw);
    // Storage's sentence shape ("16 Oct at 18:10", storage_format.whenLabel), in the given zone.
    const date = parsed.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', ...(includeYear ? { year: 'numeric' } : {}), timeZone });
    const clock = parsed.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', timeZone });
    const offset = disambiguate ? repeatedTimeOffset(parsed, timeZone) : '';
    const time = offset ? `${clock} (${offset})` : clock;
    const exact = parsed.toISOString().replace('.000Z', 'Z');
    return `<time datetime="${esc(exact)}" title="${esc(exact)}">${esc(fmt('{date} at {time}', { date, time }))}</time>`;
}

// The fractional digits of an ISO instant as the server wrote them («.250000» in «…:00.250000+00:00»); a Date keeps
// milliseconds only, so the exact boundary is read from the source text. Absent or all zeros is ''.
const sourceFraction = (raw) => (/\d:\d\d[.,](\d+)\s*(?:Z|[+-]\d\d(?::?\d\d)?)?$/i.exec(raw)?.[1] || '').replace(/0+$/, '');

/** «UTC+2» when the zone's clock shows this instant's wall time twice (it was put back), else ''. */
function repeatedTimeOffset(instant, timeZone) {
    const format = new Intl.DateTimeFormat('en-GB', { timeZone, hourCycle: 'h23', year: 'numeric', month: 'numeric',
        day: 'numeric', hour: 'numeric', minute: 'numeric', second: 'numeric' });
    const at = Math.floor(instant.getTime() / 1000) * 1000;
    const offset = (moment) => {
        const wall = Object.fromEntries(format.formatToParts(moment).map((part) => [part.type, Number(part.value)]));
        return Date.UTC(wall.year, wall.month - 1, wall.day, wall.hour, wall.minute, wall.second) - moment;
    };
    const own = offset(at);
    // A twin instant exists when the offset of a neighbouring day reads the same wall time back.
    const twice = [-864e5, 864e5].some((day) => {
        const other = offset(at + day);
        return other !== own && offset(at + own - other) === other;
    });
    if (!twice) return '';
    const minutes = Math.abs(own) / 60000, rest = minutes % 60;
    return `UTC${own < 0 ? '-' : '+'}${Math.floor(minutes / 60)}${rest ? `:${String(rest).padStart(2, '0')}` : ''}`;
}

/** A recurring schedule's end (`until`, exclusive: nothing starts at or after it) for the owner in ONE zone, the
 * schedule's own like every time on its row. The end is a boundary, so it never hides its precision: the minute alone
 * while the seconds and fraction are zero, else the seconds, and the server's fractional digits when it has them
 * («13:00:00.25»). The exact source text, not a rounded Date, stays in `datetime`/`title`. The year is named when it
 * differs from today's year in that same zone (so a viewer elsewhere never decides it), never read from the viewer's.
 * A wall time the zone's clock shows twice also names its offset, since the two are an hour apart. */
export function scheduleEndHtml(value, { timeZone, now = Date.now() } = {}) {
    const raw = String(value || '').trim();
    const parsed = new Date(raw.replace(/([.,]\d{3})\d+/, '$1').replace(',', '.'));  // engines differ past milliseconds
    if (!raw || Number.isNaN(parsed.getTime())) return esc(String(value || ''));
    const yearIn = (instant) => instant.toLocaleDateString('en-GB', { year: 'numeric', timeZone });
    const date = parsed.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', ...(yearIn(parsed) !== yearIn(new Date(now)) ? { year: 'numeric' } : {}), timeZone });
    const clock = parsed.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit', timeZone });
    const fraction = sourceFraction(raw);
    const offset = repeatedTimeOffset(parsed, timeZone);
    const time = (fraction ? `${clock}.${fraction}` : clock.endsWith(':00') ? clock.slice(0, -3) : clock)
        + (offset ? ` (${offset})` : '');
    return `<time datetime="${esc(raw)}" title="${esc(raw)}">${esc(fmt('{date} at {time}', { date, time }))}</time>`;
}

// The row decides whether a next run is visible. This formatter keeps cadence, end, next and audit times on their
// stated clocks: an unnamed bounded cron keeps the server's cadence, with end and next in the viewer's zone.
export function scheduleTiming(s, { once, recurring, viewerZone }) {
    const trigger = s.trigger || {};
    const zone = String(s.timezone || '').trim();
    const timeZone = zone || viewerZone || undefined;
    const cadence = once ? `Once on ${scheduleInstantHtml(trigger.run_at, { timeZone })}` : esc(s.cadence || trigger.expr || s.cron || '');
    const unreadable = s.until_unreadable === true;  // the host could not read the stored end: never «no end»
    const serverClock = recurring && !unreadable && Boolean(s.until) && !zone;
    const cadenceZone = zone && zone !== viewerZone ? `<span data-i18n-authored> (${esc(zone)})</span>` : serverClock ? ' (server time)' : '';
    const viewerClock = serverClock ? ' (your time)' : '';
    const end = !recurring ? '' : unreadable ? ' · until unreadable' : s.until ? ` · until ${scheduleEndHtml(s.until, { timeZone })}${viewerClock}` : ' · no end';
    const next = s.next_run_at ? scheduleInstantHtml(s.next_run_at, { timeZone, disambiguate: recurring && !unreadable && Boolean(s.until) }) : '';
    return { zone, timeZone, timing: cadence + cadenceZone + end, next: next && next + viewerClock };
}
