import assert from 'node:assert/strict';
import test from 'node:test';

// The DOM-free helper; the rendered Activity page is exercised by the browser lane.
globalThis.document = globalThis.document || { createElement: () => ({}) };
const { scheduleEndHtml, scheduleInstantHtml } = await import('../modules/activity_clock.js');

function expectedTime(iso, zone, includeYear = false) {
    // Native Intl supplies the date's and the time's grammar; the instant, its zone and "<date> at <time>" (Storage's
    // sentence shape) are the contract.
    const instant = new Date(iso);
    const date = instant.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', ...(includeYear ? { year: 'numeric' } : {}), timeZone: zone });
    const time = instant.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', timeZone: zone });
    return `<time datetime="${iso}" title="${iso}">${date} at ${time}</time>`;
}

test('a stored UTC instant renders in the one zone it is given, the exact UTC instant kept in its attributes', () => {
    assert.equal(
        scheduleInstantHtml('2027-01-15T09:00:00+00:00', { timeZone: 'Asia/Tokyo' }),
        expectedTime('2027-01-15T09:00:00Z', 'Asia/Tokyo'),
    );
    assert.equal(scheduleInstantHtml('2027-01-15T09:00:00Z', { timeZone: 'Asia/Tokyo' }),
        '<time datetime="2027-01-15T09:00:00Z" title="2027-01-15T09:00:00Z">15 Jan at 18:00</time>');
    assert.equal(
        scheduleInstantHtml('2027-07-15T09:00:00Z', { timeZone: 'America/New_York' }),
        expectedTime('2027-07-15T09:00:00Z', 'America/New_York'),
    );
    assert.doesNotMatch(scheduleInstantHtml('2027-07-15T09:00:00Z', { timeZone: 'America/New_York' }), /UTC|GMT|EDT/,
        'one zone, never a second one beside it');
});

test('an unparseable or absent value is shown raw, never guessed', () => {
    assert.equal(scheduleInstantHtml('tomorrow <9am>'), 'tomorrow &lt;9am&gt;');
    assert.equal(scheduleInstantHtml(''), '');
    assert.equal(scheduleInstantHtml(undefined), '');
});

test('a hard deadline includes its year in its zone', () => {
    // January 1 in UTC is still the preceding local year in New York.
    for (const timeZone of ['Asia/Tokyo', 'America/New_York']) {
        assert.equal(
            scheduleInstantHtml('2099-01-01T00:00:00Z', { timeZone, includeYear: true }),
            expectedTime('2099-01-01T00:00:00Z', timeZone, true),
        );
    }
    assert.match(scheduleInstantHtml('2099-01-01T00:00:00Z', { timeZone: 'America/New_York', includeYear: true }), />31 Dec 2098 at 19:00</);
});

test('a recurring end says its precision: the minute alone, else the seconds, else the server\'s fraction', () => {
    const now = Date.parse('2026-07-01T00:00:00Z'), timeZone = 'Europe/Moscow';
    const end = (value) => scheduleEndHtml(value, { timeZone, now });
    const shown = (raw, words) => `<time datetime="${raw}" title="${raw}">${words}</time>`;
    // The exact source text stays in the attributes: a Date would round «…59.999999» down to milliseconds.
    for (const [raw, words] of [
        ['2026-07-15T10:00:00+00:00', '15 Jul at 13:00'],
        ['2026-07-15T10:00:00Z', '15 Jul at 13:00'],
        ['2026-07-15T10:00:00.000000+00:00', '15 Jul at 13:00'],
        ['2026-07-15T10:00:30+00:00', '15 Jul at 13:00:30'],
        ['2026-07-15T10:00:00.250000+00:00', '15 Jul at 13:00:00.25'],
        ['2026-07-15T10:00:30.5+00:00', '15 Jul at 13:00:30.5'],
        ['2026-07-15T09:59:59.999999+00:00', '15 Jul at 12:59:59.999999'],
        ['2026-07-15T10:00:00.1234567+00:00', '15 Jul at 13:00:00.1234567'],
        ['2026-07-15T13:00:00.000001+03:00', '15 Jul at 13:00:00.000001'],
    ]) assert.equal(end(raw), shown(raw, words), raw);
    // A minute with nothing after it looks exactly like every other time on the row.
});

test('a recurring end names its year by today\'s year in the zone it is displayed in, not the viewer\'s', () => {
    const wording = (raw, timeZone, now) => scheduleEndHtml(raw, { timeZone, now: Date.parse(now) }).replace(/<[^>]+>/g, '');
    // 22:00 UTC on 31 Dec is already 1 Jan in Moscow: the end is next year there, whatever zone the viewer is in.
    assert.equal(wording('2026-12-31T22:00:00+00:00', 'Europe/Moscow', '2026-06-01T00:00:00Z'), '1 Jan 2027 at 01:00');
    assert.equal(wording('2026-12-31T22:00:00+00:00', 'America/New_York', '2026-06-01T00:00:00Z'), '31 Dec at 17:00');
    // The same future end gains or loses its printed year at midnight in its own zone; UTC and New York have not switched yet.
    const newYear = '2026-12-31T21:30:00Z';
    assert.equal(wording('2027-06-01T09:00:00+00:00', 'Europe/Moscow', '2026-12-31T20:59:59Z'), '1 Jun 2027 at 12:00');
    assert.equal(wording('2027-06-01T09:00:00+00:00', 'Europe/Moscow', newYear), '1 Jun at 12:00');
    assert.equal(wording('2027-06-01T09:00:00+00:00', 'America/New_York', newYear), '1 Jun 2027 at 05:00');
    assert.equal(wording('2027-01-01T03:00:00+00:00', 'America/New_York', newYear), '31 Dec at 22:00');
    // Ended long ago, or far ahead: the year is always there.
    assert.equal(wording('2025-03-10T10:00:00+00:00', 'Europe/Moscow', newYear), '10 Mar 2025 at 13:00');
    assert.equal(wording('2099-01-15T06:30:00+00:00', 'Asia/Tokyo', newYear), '15 Jan 2099 at 15:30');
    // No schedule zone: the viewer's own is the one displayed, so it is the one compared.
    assert.equal(scheduleEndHtml('2099-06-01T09:00:00Z', { now: Date.parse(newYear) }),
        expectedTime('2099-06-01T09:00:00Z', Intl.DateTimeFormat().resolvedOptions().timeZone, true));
    assert.equal(wording('2099-06-01T09:00:00Z', 'Asia/Kolkata', newYear), '1 Jun 2099 at 14:30');
});

test('a wall time the zone shows twice names its offset; every other end stays plain', () => {
    const wording = (raw, timeZone) => scheduleEndHtml(raw, { timeZone, now: Date.parse('2026-06-01T00:00:00Z') }).replace(/<[^>]+>/g, '');
    // Berlin puts 03:00 back to 02:00 on 25 Oct 2026: 00:30 UTC and 01:30 UTC both read 02:30.
    assert.equal(wording('2026-10-25T00:30:00+00:00', 'Europe/Berlin'), '25 Oct at 02:30 (UTC+2)');
    assert.equal(wording('2026-10-25T01:30:00+00:00', 'Europe/Berlin'), '25 Oct at 02:30 (UTC+1)');
    assert.equal(wording('2026-10-25T01:30:00.250000+00:00', 'Europe/Berlin'), '25 Oct at 02:30:00.25 (UTC+1)');
    assert.equal(wording('2026-11-01T05:30:00+00:00', 'America/New_York'), '1 Nov at 01:30 (UTC-4)');
    // Lord Howe puts back only half an hour.
    assert.equal(wording('2026-04-04T14:45:00+00:00', 'Australia/Lord_Howe'), '5 Apr at 01:45 (UTC+11)');
    assert.equal(wording('2026-04-04T15:15:00+00:00', 'Australia/Lord_Howe'), '5 Apr at 01:45 (UTC+10:30)');
    for (const [raw, zone, words] of [
        ['2026-10-25T02:30:00+00:00', 'Europe/Berlin', '25 Oct at 03:30'],
        ['2026-03-29T01:30:00+00:00', 'Europe/Berlin', '29 Mar at 03:30'],
        ['2026-07-15T10:00:00+00:00', 'Europe/Berlin', '15 Jul at 12:00'],
        ['2026-10-25T00:30:00+00:00', 'Asia/Tokyo', '25 Oct at 09:30'],
    ]) assert.equal(wording(raw, zone), words, `${raw} ${zone}`);
});

test('an unparseable or absent end is shown raw, never guessed', () => {
    assert.equal(scheduleEndHtml('after <lunch>'), 'after &lt;lunch&gt;');
    assert.equal(scheduleEndHtml(''), '');
    assert.equal(scheduleEndHtml(undefined), '');
});
