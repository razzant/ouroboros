/** The money limits in words: a limit card's figures and what its spend leaves out (Costs, the consciousness allowance),
 *  the month's money with its dates, and when the work it stopped goes on by itself (the work's line). */
import { fmt, tr } from './i18n.js';
import { formatLimitUsd, limitUsdParts, number } from './storage_format.js';

export function optionalFiniteNumber(value) {
    if (value === null || value === undefined || value === '') return null;
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
}

/** A limit card's "… left" line in the limit's money (`formatLimitUsd`), its first letter raised. */
export const leftLine = (remaining, limit) => {
    const money = formatLimitUsd(remaining, limit, 'left');
    return `${money.charAt(0).toUpperCase()}${money.slice(1)} left`;
};

/** By how much a limit is passed, 0 while it is not: the one comparison of every place that says so. To the millionth of a dollar
 *  the ledger keeps, so a call that goes a hair over is said and an error of the arithmetic is not. */
export const overLimit = (spent, limit) => Math.max(0, Math.round((spent - limit) * 1e6) / 1e6);

/** A limit card's figures: the known spend beside its limit (0: none), what is left of it and the share its bar fills. */
export function limitFigures(known, limit, remaining) {
    const reached = limit > 0 && known >= limit;
    return {
        spent: formatLimitUsd(known, limit),
        of: limit > 0 ? `of ${formatLimitUsd(limit, limit, 'limit')}` : '',
        left: reached ? 'Limit reached: new paid work is refused' : limit > 0 ? leftLine(remaining, limit) : 'No limit set',
        reached,
        share: limit > 0 ? Math.min(100, Math.max(0, (known / limit) * 100)) : null,
    };
}

export const incompletePriceCoverage = count => count > 0
    ? `For ${number(count)} usage ${count === 1 ? 'record' : 'records'} without a complete price, only known amounts count.` : '';

/** What a card's spend leaves out: calls without a price, and the bound of charges that have not settled. */
export const coverageLine = (unpriced, unresolved, limit) => [incompletePriceCoverage(unpriced),
    unresolved > 0 ? `Not counted: up to ${formatLimitUsd(unresolved, limit)} in tracked unresolved charges` : ''].filter(Boolean).join(' ');

/** Dates in the zone a month's money turns in, wherever they are read: `January 1`, or the parts asked for. '' when this
 *  engine does not know the zone: a date of another one could be a day off. */
export const datesIn = (timeZone) => (iso, parts = { month: 'long', day: 'numeric' }) => {
    try { return new Date(iso).toLocaleDateString('en-US', { ...parts, timeZone }); } catch { return ''; }
};

/** Whether the month that starts at this instant starts at this device's midnight too, so its dates need no zone beside them. */
export const turnsHere = (starts) => { const at = new Date(starts); return at.getDate() === 1 && !at.getHours() && !at.getMinutes(); };

// A narrow card breaks the sentence between words, never a date between its month and its day.
export const DATE_SPACE = /(\p{L}) (?=\d)|(\d) (?=\p{L})/gu;

/** This month's money from the page's state body (`accounting.month`); null from a server that sends none. `lead` is the first
 *  card's view while a monthly sum is the limit, null while none is; `line` is what the monthly row says before there is one,
 *  and `counting` that the month's days are not counted yet, so it takes no sum. An amount that is not known is never $0.
 *  `unresolved` is the bound of the month's charges that have not settled, from the same body. The stopped work that goes on
 *  by itself is counted under the dates: with nothing left it waits for one of two things, else for its turn alone. */
export function monthPresentation(facts, unresolved = 0) {
    if (!facts) return null;
    const { zone, starts_at: starts, resets_at: resets, lasts_until: lasts } = facts;
    const [limit, spent] = [facts.limit_usd, facts.spent_usd].map(optionalFiniteNumber);
    const date = datesIn(zone), since = date(starts);
    if (limit === null) {
        const counting = spent === null && facts.counting === true;
        const { amount, lessThan } = limitUsdParts(spent, limit);
        // The first sum turns the month at this device's midnight: money counted from another one is not what it would count.
        return { counting, lead: null, line: counting ? 'Counting this month…' : spent === null || !since || !turnsHere(starts) ? ''
            : fmt(lessThan ? 'Less than {amount} spent since {date}' : '{amount} spent since {date}', { amount, date: { own: since } }) };
    }
    // The server's forecast never passes the reset: standing there, the rest is enough.
    const lasting = !lasts ? '' : Date.parse(lasts) >= Date.parse(resets)
        ? fmt('Enough for all of {month}.', { month: { own: date(starts, { month: 'long' }) } })
        : fmt('Lasts until about {date}.', { date: { own: date(lasts, { month: 'short', day: 'numeric' }) } });
    const n = Math.trunc(optionalFiniteNumber(facts.waiting) || 0), count = number(n);
    const waiting = n <= 0 ? '' : spent !== null && spent >= limit
        ? fmt(n === 1 ? '{count} stopped task goes on by itself then, or as soon as you raise the limit above what is spent.'
            : '{count} stopped tasks go on by themselves then, or as soon as you raise the limit above what is spent.', { count, n })
        : fmt(n === 1 ? '{count} stopped task goes on by itself.' : '{count} stopped tasks go on by themselves.', { count, n });
    const when = since && [lasting, fmt('Starts over on {date} ({zone}).', { date: { own: date(resets) }, zone }), waiting].filter(Boolean).join(' ')
        .replace(DATE_SPACE, '$1$2\u00a0');
    return { counting: false, line: '', lead: spent === null ? { state: 'unavailable', when }
        : { state: 'available', ...limitFigures(spent, limit, optionalFiniteNumber(facts.left_usd) ?? Math.max(0, limit - spent)),
            open: coverageLine(facts.unpriced, unresolved, limit), when } };
}

/** When work the month's money stopped goes on (`returns_on` of its member, an instant: supervisor/month_return.py), as a
 *  clause of its line: `goes on by itself on January 1`; '' for work that waits for a person. The instant is always the first
 *  midnight of a month, and a day later is inside that month in every zone, so the date needs neither the limit's zone nor
 *  the reader's. One that has passed leaves only the work's turn in the queue. */
export function returnClause(on, now = Date.now()) {
    const at = Date.parse(String(on || ''));
    if (!Number.isFinite(at)) return '';
    if (at <= now) return tr('work.returns.soon', 'goes on by itself soon');
    const month = new Date(at + 864e5).toLocaleDateString('en-US', { month: 'long', timeZone: 'UTC' });
    return fmt('goes on by itself on {date}', { date: { own: `${month} 1` } });
}

/** The month's money in the one short line a list says beside `Costs`: until when it lasts, else what is left of it or by
 *  how much it is over. '' while no monthly sum is the limit or its spend is not known: the list then says what it said. */
export function monthAnswer(facts) {
    const [limit, spent] = [facts?.limit_usd, facts?.spent_usd].map(optionalFiniteNumber);
    if (limit === null || spent === null) return '';
    const over = overLimit(spent, limit);
    if (over) return fmt('Over the limit by {amount}', { amount: formatLimitUsd(over, limit) });
    const { zone, starts_at: starts, resets_at: resets, lasts_until: lasts } = facts, date = datesIn(zone);
    const enough = Boolean(lasts) && Date.parse(lasts) >= Date.parse(resets);
    const day = lasts && spent < limit && date(enough ? starts : lasts, enough ? { month: 'long' } : { month: 'short', day: 'numeric' });
    if (day) return enough ? fmt('Enough for all of {month}', { month: { own: day } })
        : fmt('Lasts until about {date}', { date: { own: day } }).replace(DATE_SPACE, '$1$2\u00a0');
    const left = optionalFiniteNumber(facts.left_usd) ?? Math.max(0, limit - spent);
    return fmt('{left} left of {limit}', { left: formatLimitUsd(left, limit, 'left'), limit: formatLimitUsd(limit, limit, 'limit') });
}
