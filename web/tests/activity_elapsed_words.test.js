import assert from 'node:assert/strict';
import test from 'node:test';

// The DOM-free helper; the rendered rows are exercised by dashboard_read_states.test.js and the browser lane.
globalThis.document = globalThis.document || { createElement: () => ({}) };
const { elapsedWords, queueClockWords } = await import('../modules/activity_clock.js');
const { liveActivityRowHtml } = await import('../modules/activity.js');

test('a running time reads in words: seconds below a minute, then minutes, then hours and minutes', () => {
    for (const [seconds, words] of [
        [0, '0s'], [9, '9s'], [45, '45s'], [59.4, '59s'],
        [59.6, '1 min'], [60, '1 min'], [89, '1 min'], [90, '2 min'], [560, '9 min'], [1700, '28 min'],
        [3599, '1 h'], [3600, '1 h'], [5400, '1 h 30 min'], [7200, '2 h'], [7260, '2 h 1 min'],
    ]) assert.equal(elapsedWords(seconds), words, `${seconds} s`);
    assert.equal(elapsedWords('1700'), '28 min', 'a numeric string is a number');
    assert.equal(elapsedWords(-5), '0s', 'a clock that ran backwards is not a negative duration');
});

test('from a whole day a running time reads in days and whole hours, never 90 h 28 min', () => {
    const day = 86400;
    for (const [seconds, words] of [
        [day - 1, '24 h'], [day, '1 d'], [day + 59 * 60, '1 d'], [day + 3600, '1 d 1 h'],
        [325680, '3 d 18 h'], [324472.34, '3 d 18 h'], [601267.8, '6 d 23 h'], [755964.04, '8 d 17 h'], [2 * day, '2 d'],
    ]) assert.equal(elapsedWords(seconds), words, `${seconds} s`);
    // A day is a whole one: just under it the clock still reads in hours, as its minutes round.
    assert.notEqual(elapsedWords(day - 1), '1 d');
});

test('a whole day\'s count chooses its plural form in a translation, as an hour\'s does, and names no hours', async () => {
    const { applyPayload, flushMisses, setMissTransport } = await import('../modules/i18n.js');
    const forms = (unit) => ({ forms: { one: `{n} ${unit}-ONE`, few: `{n} ${unit}-FEW`, many: `{n} ${unit}-MANY`, other: `{n} ${unit}-OTHER` } });
    const plural = { map: { 1: 'one', 2: 'few', 5: 'many' }, period: 100 };
    const reported = [];
    setMissTransport((payload) => { reported.push(...payload.items); });
    try {
        applyPayload({ language: 'ru', english: false, revision: 1, plural_select: plural, entries: { '{n} d': forms('d'), '{n} h': forms('h') } });
        assert.deepEqual([1, 2, 5].map((n) => elapsedWords(n * 86400)), ['1 d-ONE', '2 d-FEW', '5 d-MANY']);
        assert.deepEqual([1, 2, 5].map((n) => elapsedWords(n * 3600)), ['1 h-ONE', '2 h-FEW', '5 h-MANY'], 'the hour already did');
        // A key the memory lacks is reported with the parameters its words use: a whole day has no hours.
        applyPayload({ language: 'ru', english: false, revision: 2, entries: {} });
        elapsedWords(2 * 86400);
        elapsedWords(2 * 86400 + 7200);
        await flushMisses();
        assert.deepEqual(reported.map((item) => [item.key, item.context.params]), [['{n} d', ['n']], ['{days} d {hours} h', ['days', 'hours']]]);
    } finally {
        applyPayload({ language: '', english: true, revision: 3, entries: {} });
        setMissTransport(() => null);
    }
});

test('a duration the row does not carry is no words, never 0s', () => {
    for (const missing of [null, undefined, '', 'abc', NaN, Infinity]) assert.equal(elapsedWords(missing), '', String(missing));
});

test('a queue row says one duration while its two clocks read the same, both named only when they differ', () => {
    // Elapsed alone, or execution equal in words: the bare duration (#4368).
    assert.equal(queueClockWords(1700), '28 min');
    assert.equal(queueClockWords(1700, null), '28 min');
    assert.equal(queueClockWords(1700, 1690), '28 min', 'equal at display precision');
    // The wall clock arrives at hundredths, execution unrounded: both compare as the wall clock does.
    assert.equal(queueClockWords(59.5, 59.496), '1 min');
    assert.equal(queueClockWords(59.49, 59.494), '59s');
    // An overnight sleep charges little of its wall time; a resumed run carries earlier runs past it. Each shown
    // duration keeps its number and unit on one line (a no-break space, never a hyphen or a rewritten word), so a
    // narrow row never strands a bare number; a line may still break after a unit (#5506).
    assert.equal(queueClockWords(8 * 3600, 20 * 60), '8\u00a0h elapsed · 20\u00a0min counted as execution');
    assert.equal(queueClockWords(4 * 60, 2 * 3600), '4\u00a0min elapsed · 2\u00a0h counted as execution, including earlier runs');
    assert.equal(queueClockWords(120, 0), '2\u00a0min elapsed · 0s counted as execution', 'a lone digit+letter unit (0s) has no inner space to keep');
    // No usable elapsed clock says nothing, even beside an execution time.
    for (const missing of [null, undefined, NaN, Infinity]) assert.equal(queueClockWords(missing, 600), '', String(missing));
    assert.equal(queueClockWords(600, '600'), '10 min', 'a non-number execution is not carried');
});

test('translated clock words are escaped as said text in live and queue rows', async () => {
    const { applyPayload } = await import('../modules/i18n.js');
    try {
        applyPayload({ language: 'ru', english: false, revision: 10, entries: {
            '{n}s': { text: '<b>{n}</b> сек' },
            '{elapsed} elapsed · {execution} counted as execution': { text: 'прошло {elapsed} · засчитано как выполнение {execution}' },
            '{n} h': { text: '{n} ч' }, '{n} min': { text: '{n} мин' },
        } });
        // The no-break space travels with the translated number too: it sits inside the substituted duration,
        // not the template, so a translation keeps its own words around it on either side.
        assert.equal(queueClockWords(8 * 3600, 20 * 60), 'прошло 8\u00a0ч · засчитано как выполнение 20\u00a0мин');
        const now = 1_700_000_000_000 + 9_000;
        const live = liveActivityRowHtml({ activity_id: 'turn', kind: 'direct_chat', phase: 'working', started_at: 1_700_000_000 }, now);
        assert.match(live, /<span data-i18n-skip> · &lt;b&gt;9&lt;\/b&gt; сек<\/span>/);
        assert.doesNotMatch(live, /<b>/, 'translated words never become markup');
    } finally {
        applyPayload({ language: '', english: true, revision: 11, entries: {} });
    }
});

test('a live turn row says its time in words and says nothing when it has no start', () => {
    const now = 1_700_000_000_000 + 5_400_000;
    assert.match(liveActivityRowHtml({ activity_id: 'turn', kind: 'direct_chat', phase: 'working', started_at: 1_700_000_000 }, now),
        /<span data-i18n-skip>Working<\/span><span data-i18n-skip> · 1 h 30 min<\/span><\/span>/);
    const unstarted = liveActivityRowHtml({ activity_id: 'turn', kind: 'direct_chat', phase: 'working' }, now);
    assert.doesNotMatch(unstarted, /· \d|0s/, 'no start time, no invented duration');
});

test('a live inline Presence row says its work, a recorded Stop among it, and offers a control only from its first durable write', () => {
    const now = 1_700_000_000_000;
    const running = { activity_id: 'turn', kind: 'presence', phase: 'working', cancelable: true, started_at: 1_700_000_000 };
    const work = { name: 'Community <research>', activity: 'working', confirmed: true };
    const named = liveActivityRowHtml(running, now, null, false, work);
    assert.match(named, /<span class="ui-row-title activity-name" data-i18n-authored>Community &lt;research&gt;<\/span>/);
    assert.match(named, /data-act="task-control" data-id="turn"/);
    assert.match(named, /<span data-i18n-skip>Working<\/span><span data-i18n-skip> · 0s<\/span><\/span>/, 'nothing beside the word while no Stop is recorded');
    const stopping = liveActivityRowHtml(running, now, null, false, { ...work,
        because: [{ code: 'stop_requested', text: 'Stop requested: it ends at its next step' }] });
    assert.match(stopping, /<span data-i18n-skip>Working · Stop requested: it ends at its next step<\/span><span data-i18n-skip> · 0s<\/span><\/span>/);
    assert.match(liveActivityRowHtml(running, now), /<span class="ui-row-title activity-name">Live turn<\/span>/);
    // Before its first write no door takes it: the row says it is preparing and offers nothing.
    const preparing = liveActivityRowHtml({ activity_id: 'turn', kind: 'presence', phase: 'preparing', cancelable: false }, now);
    assert.match(preparing, /<span data-i18n-skip>Preparing<\/span>/);
    assert.doesNotMatch(preparing, /data-act="task-control"/);
    // Another kind keeps its own label and control, whatever it is called or whichever way its flag reads.
    const direct = liveActivityRowHtml({ activity_id: 'd', kind: 'direct_chat', phase: 'working', cancelable: false }, now, null, false, { name: 'A name',
        because: [{ code: 'held', text: 'Held' }] });
    assert.match(direct, /<span class="ui-row-title activity-name">Direct turn<\/span>/);
    assert.doesNotMatch(direct, /Held/);
    assert.match(direct, /data-act="task-control" data-id="d"/);
});
