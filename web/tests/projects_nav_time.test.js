// The time beside a Project row's name and the named moments elsewhere (docs/DESIGN.md "Navigation", owner 28.11:
// T1, T2, T3, R5): the viewer's calendar days in the interface language, said from the one primitive the chat's clock,
// the list and the named moments share; what the list's time stands for in words only from the row's own fact.
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { applyPayload, CODE_PREFIX, setMissTransport } from '../modules/i18n.js';
import { rowLine, whenWords } from '../modules/projects_nav.js';
import { absoluteTime, clockTime, dayHeading, dayTime, formatMsgTime, listTime, sinceLocalTime, terminalTimeNote } from '../modules/utils.js';

setMissTransport(() => Promise.resolve(null));
const EN = { language: '', english: true, revision: 0, entries: {} };
const RU = { language: 'ru', english: false, revision: 1, entries: {
    [CODE_PREFIX + 'time.yesterday']: { text: 'Вчера' }, [CODE_PREFIX + 'time.at']: { text: 'в' },
    'Last message {time}': { text: 'Последнее сообщение {time}' } } };
// The stand's clock: Sunday, 29 November 2026, 00:20 in Moscow.
const NOW = Date.parse('2026-11-28T21:20:00Z');

function inZone(t, zone) {
    const prior = process.env.TZ;
    t.after(() => { if (prior === undefined) delete process.env.TZ; else process.env.TZ = prior; });
    process.env.TZ = zone;
}
function inLanguage(t, payload) {
    t.after(() => applyPayload(EN));
    applyPayload(payload);
}

test('a row says its time by the calendar: the clock today, Yesterday, a weekday, the day, its year off this one', (t) => {
    inZone(t, 'Europe/Moscow');
    inLanguage(t, EN);
    const say = (at) => listTime(at, NOW);
    assert.equal(say('2026-11-28T21:12:00Z'), '00:12', 'today: its clock');
    assert.equal(say('2026-11-28T20:40:00Z'), 'Yesterday', '23:40 before midnight is yesterday, though only 40 minutes ago');
    assert.equal(say('2026-11-28T06:05:00Z'), 'Yesterday');
    assert.equal(say('2026-11-26T15:02:00Z'), 'Thu', 'within the week: its weekday');
    assert.equal(say('2026-11-22T21:30:00Z'), 'Mon', 'six calendar days back is still its weekday');
    assert.equal(say('2026-11-22T20:30:00Z'), 'Nov 22', 'a week back: its day');
    assert.equal(say('2026-11-20T12:00:00Z'), 'Nov 20');
    assert.equal(say('2025-12-03T10:00:00Z'), 'Dec 3, 2025', 'another calendar year: with its year');
    assert.equal(say('2026-11-29T10:00:00Z'), '13:00', 'a clock ahead of this one stays a clock');
    for (const unreadable of ['', null, undefined, 'nope']) assert.equal(say(unreadable), '', String(unreadable));
});

test('the day over a list\'s rows is Today, Yesterday, then the day itself, in the interface language', (t) => {
    inZone(t, 'Europe/Moscow');
    inLanguage(t, EN);
    const said = ['2026-11-28T21:12:00Z', '2026-11-28T20:40:00Z', '2026-11-26T15:02:00Z', '2025-12-03T10:00:00Z', '2026-11-29T10:00:00Z', ''];
    const over = () => said.map((at) => dayHeading(at, NOW));
    assert.deepEqual(over(), ['Today', 'Yesterday', 'Nov 26', 'Dec 3, 2025', 'Today', ''], 'a named day never shrinks to a weekday');
    assert.equal(dayHeading(Date.parse('2026-11-26T15:02:00Z'), NOW), 'Nov 26', 'the feed\'s own milliseconds read alike');
    assert.equal(dayHeading(0, NOW), '', 'no time is no day');
    applyPayload({ ...RU, entries: { ...RU.entries, [CODE_PREFIX + 'time.today']: { text: 'Сегодня' } } });
    assert.deepEqual(over().slice(0, 2), ['Сегодня', 'Вчера']);
});

test('midnight turns today into Yesterday with no read of its own', (t) => {
    inZone(t, 'Europe/Moscow');
    inLanguage(t, EN);
    const at = '2026-11-28T20:40:00Z';  // 23:40 in Moscow
    assert.equal(listTime(at, Date.parse('2026-11-28T20:59:00Z')), '23:40', 'at 23:59');
    assert.equal(listTime(at, Date.parse('2026-11-28T21:01:00Z')), 'Yesterday', 'at 00:01');
});

test('a day with a DST change is one calendar day, and the repeated hour keeps its own clock', (t) => {
    inZone(t, 'America/New_York');
    inLanguage(t, EN);
    // Spring forward (8 March 2026): 00:30 EST to 00:30 EDT the next night is 23 hours, one day.
    assert.equal(listTime('2026-03-08T05:30:00Z', Date.parse('2026-03-09T04:30:00Z')), 'Yesterday');
    // Fall back (1 November 2026): 00:30 EDT to 00:30 EST the next night is 25 hours, one day.
    assert.equal(listTime('2026-11-01T04:30:00Z', Date.parse('2026-11-02T05:30:00Z')), 'Yesterday');
    // Inside the repeated hour: 01:30 EDT read at 01:10 EST is today's clock.
    assert.equal(listTime('2026-11-01T05:30:00Z', Date.parse('2026-11-01T06:10:00Z')), '01:30');
    // Six days across the change are still a weekday, seven the day.
    assert.equal(listTime('2026-10-27T15:00:00Z', Date.parse('2026-11-02T15:00:00Z')), 'Tue');
    assert.equal(listTime('2026-10-26T15:00:00Z', Date.parse('2026-11-02T15:00:00Z')), 'Oct 26');
});

test('what the time is, in words, comes only from the row\'s own fact', (t) => {
    inZone(t, 'Europe/Moscow');
    inLanguage(t, EN);
    const at = '2026-11-28T20:40:00Z';
    assert.equal(dayTime(at, NOW), 'Sat, Nov 28, 23:40');
    assert.equal(dayTime('2025-12-03T10:00:00Z', NOW), 'Wed, Dec 3, 2025, 13:00');
    assert.equal(whenWords({ last_message_at: at, last_message_source: 'message' }, NOW), 'Last message Sat, Nov 28, 23:40');
    assert.equal(whenWords({ last_message_at: at, last_message_source: 'created' }, NOW), 'Created Sat, Nov 28, 23:40');
    assert.equal(whenWords({ last_message_at: at, created_at: at }, NOW), 'Sat, Nov 28, 23:40',
        'an older host names no source: the moment alone, never a meaning read from equal times');
    assert.equal(whenWords({ last_message_at: at, created_at: at, last_message_source: 'message' }, NOW),
        'Last message Sat, Nov 28, 23:40', 'a first message stamped in its room\'s creation minute is a message');
    for (const undated of [{ last_message_source: 'created' }, { last_message_at: '', last_message_source: 'message' }, null]) {
        assert.equal(whenWords(undated, NOW), '', JSON.stringify(undated));
    }
});

test('named moments say their day and clock in the interface language, whatever the device speaks', (t) => {
    inZone(t, 'Europe/Moscow');
    inLanguage(t, EN);
    assert.equal(absoluteTime('2026-11-27T20:50:00Z'), 'Nov 27, 2026, 23:50');
    assert.equal(absoluteTime('2026-11-27T20:50:00Z', true), 'Nov 27, 2026, 23:50 GMT+3');
    assert.equal(absoluteTime('nope'), '');
    assert.equal(sinceLocalTime('2026-11-28T21:05:00Z', NOW), ' · since 00:05');
    assert.equal(sinceLocalTime('2026-11-27T20:50:00Z', NOW), ' · since Nov 27 23:50');
    assert.equal(sinceLocalTime('2025-12-03T10:00:00Z', NOW), ' · since Dec 3, 2025 13:00');
    applyPayload(RU);
    const ru = (options, at) => new Intl.DateTimeFormat('ru', options).format(new Date(at));
    const day = { day: 'numeric', month: 'short' };
    assert.equal(sinceLocalTime('2026-11-27T20:50:00Z', NOW), ` · since ${ru(day, '2026-11-27T20:50:00Z')} 23:50`,
        'the language names and orders its day; the clock stays the 24-hour one');
    assert.equal(absoluteTime('2026-11-27T20:50:00Z'), `${ru({ ...day, year: 'numeric' }, '2026-11-27T20:50:00Z')}, 23:50`);
    assert.equal(listTime('2026-11-28T20:40:00Z', NOW), 'Вчера');
    assert.equal(listTime('2026-11-26T15:02:00Z', NOW), ru({ weekday: 'short' }, '2026-11-26T15:02:00Z'));
    assert.equal(listTime('2026-11-20T12:00:00Z', NOW), ru(day, '2026-11-20T12:00:00Z'));
    assert.equal(listTime('2025-12-03T10:00:00Z', NOW), ru({ ...day, year: 'numeric' }, '2025-12-03T10:00:00Z'));
    assert.equal(whenWords({ last_message_at: '2026-11-28T20:40:00Z', last_message_source: 'message' }, NOW),
        `Последнее сообщение ${ru({ weekday: 'short' }, '2026-11-28T20:40:00Z')}, ${ru(day, '2026-11-28T20:40:00Z')}, 23:40`);
});

test('a zone changed under an open page renames its days as a reload would, from formatters made once', async (t) => {
    inZone(t, 'Europe/Moscow');
    inLanguage(t, RU);
    const now = Date.parse('2026-11-29T12:00:00Z');
    const at = '2026-11-19T22:30:00Z';  // Friday 01:30 in Moscow; Thursday 17:30, the evening before, in New York
    const rows = Array.from({ length: 300 }, (_, k) => new Date(now - k * 31 * 36e5).toISOString());  // 387 days back
    const say = (u) => [u.listTime(at, now), u.dayTime(at, now), u.absoluteTime(at), u.sinceLocalTime(at, now),
        ...rows.map((row) => u.listTime(row, now))];
    const page = { absoluteTime, dayTime, listTime, sinceLocalTime };
    const moscow = say(page);
    process.env.TZ = 'America/New_York';  // the system zone changes under the open page
    const Real = Intl.DateTimeFormat;
    let made = 0;
    Intl.DateTimeFormat = new Proxy(Real, { construct: (target, args) => { made += 1; return new target(...args); } });
    let newYork;
    try { newYork = say(page); } finally { Intl.DateTimeFormat = Real; }
    assert.ok(made <= 3, `hundreds of rows still take at most one formatter per form, not ${made}`);
    assert.deepEqual(newYork, say(await import('../modules/utils.js?reload')), 'as the page loaded fresh there says');
    const ru = (options) => new Intl.DateTimeFormat('ru', options).format(new Date(at));
    assert.equal(newYork[1], `${ru({ weekday: 'short' })}, ${ru({ day: 'numeric', month: 'short' })}, 17:30`);
    assert.notEqual(newYork[0], moscow[0], 'the moment is on another local day there');
});

test('the chat\'s clock carries the year of a day off this calendar year; search and Logs read the same clock', (t) => {
    inZone(t, 'Europe/Moscow');
    inLanguage(t, EN);
    t.mock.timers.enable({ apis: ['Date'], now: NOW });
    assert.equal(formatMsgTime('2026-11-28T21:12:00Z').short, '00:12');
    assert.equal(formatMsgTime('2026-11-28T20:40:00Z').short, 'Yesterday, 23:40');
    assert.equal(formatMsgTime('2026-11-20T12:00:00Z').short, 'Nov 20, 15:00');
    assert.deepEqual(formatMsgTime('2025-12-03T10:00:00Z'),
        { short: 'Dec 3, 2025, 13:00', full: 'Dec 3, 2025 at 13:00', exact: 'Dec 3, 2025 at 13:00:00' });
});

test('a paused row says what its work was doing; its bars and its name say Paused (R5)', () => {
    const paused = { mark: 'pause', owner: false, word: 'Paused', line: 'You paused it', name: 'Send large files', focus: '',
        note: '', label: 'Paused · You paused it' };
    assert.deepEqual(rowLine(paused), { kind: 'rest', text: 'Send large files' });
    assert.deepEqual(rowLine({ ...paused, name: '' }), { kind: 'rest', text: 'You paused it' });
    assert.deepEqual(rowLine({ ...paused, name: '', line: '' }), { kind: 'rest', text: 'Paused' }, 'nothing else: the word itself');
    assert.deepEqual(rowLine({ ...paused, mark: 'moving' }), { kind: 'live', text: 'Send large files' },
        'paused while a review still runs: the moving shape and the work\'s line, as before');
    assert.deepEqual(rowLine({ ...paused, owner: true, ask: { words: 'Ship it?' } }), { kind: 'ask', text: 'Ship it?' },
        'the owner\'s question outranks the work');
});

// A language this engine holds no calendar for (an invented one, or a tag its date data lacks though its plural rules
// hold it, as Aragonese in Chromium and Node): Intl would name its days in the device's language, so the interface says
// them in the English hand format with the catalog's own words. Run where the device speaks French, in a process of its
// own: an engine reads its default language once, as it starts.
test('a language with no calendar in this engine says days in English, never the device\'s language', (t) => {
    const at = (name) => JSON.stringify(new URL(`../modules/${name}`, import.meta.url).href);
    const script = `
        const { applyPayload, CODE_PREFIX, setMissTransport } = await import(${at('i18n.js')});
        const u = await import(${at('utils.js')});
        setMissTransport(() => Promise.resolve(null));
        const now = Date.parse('2026-11-28T21:20:00Z');
        const said = (language) => {
            applyPayload({ language, english: false, revision: 1, entries: {
                [CODE_PREFIX + 'time.yesterday']: { text: 'Vaelday' }, 'since {time}': { text: 'vael {time}' } } });
            return { calendar: Intl.DateTimeFormat.supportedLocalesOf([language]).length > 0,
                plurals: Intl.PluralRules.supportedLocalesOf([language]).length > 0,
                list: ['2026-11-28T20:40:00Z', '2026-11-26T15:02:00Z', '2026-11-20T12:00:00Z', '2025-12-03T10:00:00Z']
                    .map((value) => u.listTime(value, now)),
                day: u.dayTime('2026-11-28T20:40:00Z', now), full: u.absoluteTime('2026-11-27T20:50:00Z', true),
                since: u.sinceLocalTime('2026-11-27T20:50:00Z', now), clock: u.clockTime('2026-11-27T20:50:00Z', now) };
        };
        console.log(JSON.stringify({ device: new Intl.DateTimeFormat().resolvedOptions().locale,
            invented: said('art-x-vael'), aragonese: said('an') }));`;
    const out = JSON.parse(execFileSync(process.execPath, ['--input-type=module', '-e', script], { encoding: 'utf8',
        env: { ...process.env, LC_ALL: 'fr_FR.UTF-8', LANG: 'fr_FR.UTF-8', TZ: 'Europe/Moscow' } }));
    if (!out.device.startsWith('fr')) {
        t.skip(`this platform does not take the device language from LC_ALL (${out.device})`);
        return;
    }
    const english = { list: ['Vaelday', 'Thu', 'Nov 20', 'Dec 3, 2025'], day: 'Sat, Nov 28, 23:40',
        full: 'Nov 27, 2026, 23:50 GMT+3', since: ' · vael Nov 27 23:50', clock: 'Nov 27, 23:50' };
    const { calendar, plurals, ...invented } = out.invented;
    assert.equal(calendar, false);
    assert.deepEqual(invented, english, 'Yesterday is the catalog\'s, the rest English, the zone\'s name too');
    const { calendar: held, plurals: counted, ...aragonese } = out.aragonese;
    if (held || !counted) {
        t.diagnostic(`this engine's tables no longer differ for Aragonese (calendar ${held}, plural rules ${counted})`);
        return;
    }
    assert.deepEqual(aragonese, english, 'its plural rules do not make its days the device\'s French');
});

// The year a day stands in is its calendar's own (fa: the Persian year turns at Nowruz, not on 1 January): a day of
// last Persian year carries that year though the Gregorian years agree, and a day of this one none though they differ.
test('a day carries its year by the calendar the interface language says it in', (t) => {
    inZone(t, 'Asia/Tehran');
    inLanguage(t, { language: 'fa-IR', english: false, revision: 3, entries: {} });
    const fa = (options, at) => new Intl.DateTimeFormat('fa-IR', { ...options, timeZone: 'UTC' })
        .format(Date.UTC(...at.split('-').map((part, at) => Number(part) - (at === 1 ? 1 : 0))));
    const day = { day: 'numeric', month: 'short' };
    const dated = { ...day, year: 'numeric' };
    const autumn = Date.parse('2026-11-29T10:00:00Z');  // 8 Azar 1405
    const year = { year: 'numeric' };
    assert.notEqual(fa(year, '2026-03-18'), fa(year, '2026-11-29'), 'the stand: two Persian years');
    assert.equal(listTime('2026-03-18T10:00:00Z', autumn), fa(dated, '2026-03-18'), '27 Esfand 1404: last year, said');
    assert.equal(listTime('2026-03-22T10:00:00Z', autumn), fa(day, '2026-03-22'), '2 Farvardin 1405: this year, none');
    assert.equal(dayTime('2026-03-18T10:00:00Z', autumn).includes(fa(year, '2026-03-18')), true);
    const winter = Date.parse('2026-01-10T10:00:00Z');  // 20 Dey 1404
    assert.equal(listTime('2025-12-03T10:00:00Z', winter), fa(day, '2025-12-03'), '12 Azar 1404: this year, none');
    inLanguage(t, EN);
    assert.equal(listTime('2025-12-03T10:00:00Z', winter), 'Dec 3, 2025', 'in English the Gregorian year turns');
});

// What a review's wait, a task's end and its notification say around their times (DESIGN §4 Reviews, #1347): the
// interface language's words from its own templates, the day in its names, the 24-hour clock; two minutes a DST
// fallback writes alike still carry their zones' names, in that language.
test('since, an unknown end and a notification\'s time speak the interface language; a DST pair keeps its zones', (t) => {
    inZone(t, 'America/New_York');
    inLanguage(t, { language: 'ru', english: false, revision: 2, entries: {
        'since {time}': { text: 'с {time}' }, 'Task ended {time}': { text: 'Задача закончилась {time}' },
        'Task end time not recorded': { text: 'Время конца задачи не записано' },
        'Notification added {time}': { text: 'Уведомление добавлено {time}' } } });
    const now = new Date('2026-11-01T12:00:00Z');
    const ru = (options, value) => new Intl.DateTimeFormat('ru', options).format(new Date(value));
    assert.equal(sinceLocalTime('2026-11-01T05:30:10Z', now), ' · с 01:30');
    assert.equal(sinceLocalTime('2026-10-30T20:15:00Z', now), ` · с ${ru({ day: 'numeric', month: 'short' }, '2026-10-30T20:15:00Z')} 16:15`);
    const [end, added] = ['2026-11-01T05:30:10Z', '2026-11-01T06:30:40Z'];  // both 01:30 on the local clock
    const zone = (value) => new Intl.DateTimeFormat('ru', { timeZoneName: 'short' }).formatToParts(new Date(value))
        .find((part) => part.type === 'timeZoneName').value;
    assert.notEqual(zone(end), zone(added), 'the two minutes are told apart by their zones');
    const day = ru({ day: 'numeric', month: 'short', year: 'numeric' }, end);
    assert.equal(terminalTimeNote({ v: 1, source: 'executor_terminal', occurred_at: end, attempt: {} }, added, now).full,
        `Задача закончилась ${day}, 01:30 ${zone(end)} · Уведомление добавлено ${day}, 01:30 ${zone(added)}`);
    assert.equal(terminalTimeNote({ source: 'unknown', occurred_at: null }, added, now).full,
        `Время конца задачи не записано · Уведомление добавлено ${day}, 01:30`, 'an unknown end is never the notification\'s time');
    assert.equal(clockTime(Date.parse(added), now), '01:30', 'when a list was read: the clock today');
    assert.equal(clockTime(Date.parse('2026-10-30T20:15:00Z'), now), `${ru({ day: 'numeric', month: 'short' }, '2026-10-30T20:15:00Z')}, 16:15`);
    assert.equal(clockTime(null, now), '');
});
