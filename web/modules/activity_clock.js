// How long Activity says a task has run, in words; a queue row's two clocks said as one while they read the same.
// The clocks are the queue read's wall time since its start and counted execution time, whether or not a limit is set (CLIENT_CONTRACT).
import { fmt } from './i18n.js';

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
