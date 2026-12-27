/** The money limits in words: a limit card's figures and what its spend leaves out (Costs, the consciousness allowance),
 *  and the month's money with its dates. */
import { fmt } from './i18n.js';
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
const datesIn = (timeZone) => (iso, parts = { month: 'long', day: 'numeric' }) => {
    try { return new Date(iso).toLocaleDateString('en-US', { ...parts, timeZone }); } catch { return ''; }
};

// A narrow card breaks the sentence between words, never a date between its month and its day.
const DATE_SPACE = /(\p{L}) (?=\d)|(\d) (?=\p{L})/gu;

/** This month's money from the page's state body (`accounting.month`); null from a server that sends none. `lead` is the first
 *  card's view while a monthly sum is the limit, null while none is; `line` is what the monthly row says before there is one,
 *  and `counting` that the month's days are not counted yet, so it takes no sum. An amount that is not known is never $0.
 *  `unresolved` is the bound of the month's charges that have not settled, from the same body. */
export function monthPresentation(facts, unresolved = 0) {
    if (!facts) return null;
    const { zone, starts_at: starts, resets_at: resets, lasts_until: lasts } = facts;
    const [limit, spent] = [facts.limit_usd, facts.spent_usd].map(optionalFiniteNumber);
    const date = datesIn(zone), since = date(starts);
    if (limit === null) {
        const counting = spent === null && facts.counting === true;
        const { amount, lessThan } = limitUsdParts(spent, limit);
        // The first sum turns the month at this device's midnight: money counted from another one is not what it would count.
        const own = new Date(starts), ownMonth = own.getDate() === 1 && !own.getHours() && !own.getMinutes();
        return { counting, lead: null, line: counting ? 'Counting this month…' : spent === null || !since || !ownMonth ? ''
            : fmt(lessThan ? 'Less than {amount} spent since {date}' : '{amount} spent since {date}', { amount, date: { own: since } }) };
    }
    // The server's forecast never passes the reset: standing there, the rest is enough.
    const lasting = !lasts ? '' : Date.parse(lasts) >= Date.parse(resets)
        ? fmt('Enough for all of {month}.', { month: { own: date(starts, { month: 'long' }) } })
        : fmt('Lasts until about {date}.', { date: { own: date(lasts, { month: 'short', day: 'numeric' }) } });
    const when = since && [lasting, fmt('Starts over on {date} ({zone}).', { date: { own: date(resets) }, zone })].filter(Boolean).join(' ')
        .replace(DATE_SPACE, '$1$2\u00a0');
    return { counting: false, line: '', lead: spent === null ? { state: 'unavailable', when }
        : { state: 'available', ...limitFigures(spent, limit, optionalFiniteNumber(facts.left_usd) ?? Math.max(0, limit - spent)),
            open: coverageLine(facts.unpriced, unresolved, limit), when } };
}
