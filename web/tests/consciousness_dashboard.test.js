import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { setup, NodeStub, orderedText } from './dashboard_dom_fixture.js';
import { installDom, restoreDom } from './chat_dom_fixture.js';
import { clock, observe } from './state_read_fixture.js';
import * as api from '../modules/api_client.js';

import { normalizeConsciousness, normalizePlacesResponse, normalizeWake } from '../modules/consciousness_api.js';
import { createContributionsStore } from '../modules/contributions.js';
import {
    countedRootsText, coverageText, headlineView, initConsciousnessDashboard, liveWake,
    paintWakeRows, spendDetails, summaryDetailsHtml, summaryHtml, wakeRowHtml, wakesCardHtml,
} from '../modules/consciousness_dashboard.js';
import { consciousnessMark, wakeCheckChip, wakeCheckText, wakeCostText } from '../modules/consciousness_words.js';
import { applyPayload, createTranslator, flushMisses, pendingMisses, SCOPE_SEPARATOR, setMissTransport } from '../modules/i18n.js';
import { hostLivePage, settingsShows } from '../modules/live_pages.js';
import { createStateSnapshotSequencer } from '../modules/state_snapshots.js';

const FIXTURE = JSON.parse(fs.readFileSync(new URL('./fixtures/consciousness_contract.json', import.meta.url), 'utf8'));
const STATE_LIFETIME = api.STATE_READ_LIFETIME_MS ?? 60_000;  // a namespace read keeps base trees loadable
const full = () => normalizeConsciousness(FIXTURE.consciousness);
const fromState = () => normalizeConsciousness(FIXTURE.state.bg_consciousness_state, { enabled: true });
const wake = (id) => full().recentWakes.find((row) => row.taskId === id);
const strip = (html) => html.replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim();

test('Dashboard keeps two titled wake lists and their separate empty sentences', () => {
    for (const rows of [full().recentWakes, [], [wake('214a31b6')], [wake('w-focus-user')]]) {
        const html = wakesCardHtml(rows, full().coverage);
        assert.equal(html.split(full().coverage).length - 1, 1);
        assert.ok(html.indexOf(full().coverage) > html.lastIndexOf('</section>'), 'the lists come first, their scope is their caption');
        const groups = html.split('<section ').slice(1);
        assert.deepEqual(groups.map((group) => group.match(/<h3[^>]*>([^<]+)</)[1]), ['Its own wakes', 'Wakes in places']);
        for (const [n, cause, empty] of [[0, 'own', 'No own wakes with a recorded model call in the last 48 h.'],
            [1, 'focus', 'No wakes in places in the last 48 h.']]) {
            const expected = rows.filter((row) => row.cause === cause).map((row) => row.taskId);
            assert.deepEqual([...groups[n].matchAll(/data-wake="([^"]+)"/g)].map((match) => match[1]), expected);
            assert.equal(groups[n].includes(empty), expected.length === 0);
        }
    }
});

test('Dashboard keeps the host headline as its only clock', (t) => {
    t.mock.method(Date, 'now', () => Date.parse('2027-01-15T12:00:00Z'));
    // A clock in any script's digits (`١١:٣٠` in Arabic), and the device's own clock for each moment the facts carry.
    const anyClock = /\p{Nd}{2}:\p{Nd}{2}|[Dd]ue|since|[Nn]ext wake/u;
    const deviceClock = (iso) => new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
    for (const [status, detail, next_wake_at] of [
        ['due', 'Due since 11:00; the wake-up has not started yet.', '2027-01-15T11:30:00Z'],
        ['sleeping', 'Sleeping until 13:00.', '2027-01-15T13:00:00Z'],
        ['wake_paused', 'Wake-up own is paused or waiting in the queue; its card shows why. The next wake-up follows it.', '2027-01-15T11:30:00Z'],
    ]) {
        const snapshot = normalizeConsciousness({ enabled: true, status, detail, next_wake_at,
            appointment_at: '2027-01-15T11:00:00Z' });
        const text = strip(summaryHtml(snapshot));
        assert.equal(text.split(detail).length - 1, 1);
        const rest = text.replace(detail, '');
        assert.doesNotMatch(rest, anyClock);
        for (const iso of [next_wake_at, '2027-01-15T11:00:00Z']) {
            assert.equal(rest.includes(deviceClock(iso)), false, `no second clock for ${iso}`);
        }
        assert.deepEqual(headlineView(snapshot), { text: detail, position: '', moving: false });
    }
});

test('focus account stamps cross normalization and preserve the wake anatomy and authored note lead', () => {
    const raw = { ...FIXTURE.consciousness.recent_wakes.find((row) => row.task_id === '214a31b6'),
        cause: 'focus', place_label: 'Mailbox', chat_id: 1099511627777 };
    const before = wakeRowHtml(normalizeWake(raw));
    for (const owner of [false, true]) {
        const html = wakeRowHtml(normalizeWake({ ...raw, as: { label: '<Mail> & account', owner } }));
        const stamp = owner ? 'as you' : 'as <span data-i18n-authored>&lt;Mail&gt; &amp; account</span>';
        assert.ok(html.includes(`Mailbox</span> · ${stamp} · Done · no message`));
        assert.equal(html.replace(` · ${stamp}`, ''), before, 'time, phase, duration, cost, note lead and disclosure are unchanged');
        if (owner) assert.ok(!html.includes('&lt;Mail&gt;'));
        else assert.ok(html.includes('data-i18n-authored>&lt;Mail&gt; &amp; account'));
        assert.ok(html.includes('class="consciousness-wake-lead" data-i18n-authored'));
        assert.ok(html.includes(raw.note));
    }
    assert.equal(wakeRowHtml(normalizeWake({ ...raw, as: null })), before);
    assert.doesNotMatch(before, /as you|as <span/);
});

test('wake account words use translations without translating the authored label', (t) => {
    setMissTransport(() => Promise.resolve(null));
    applyPayload({ language: 'ru', english: false, entries: {
        'as {label}': { text: 'как {label}' }, 'code:places.identity.as_you': { text: 'как вы' },
    } });
    t.after(() => applyPayload({ language: '', english: true, entries: {} }));
    const row = wake('214a31b6');
    assert.match(wakeRowHtml({ ...row, as: { label: 'Settings', owner: false } }), /как <span data-i18n-authored>Settings<\/span>/);
    assert.match(wakeRowHtml({ ...row, as: { label: 'Settings', owner: true } }), /как вы/);
    assert.doesNotMatch(wakeRowHtml(row), /как вы|как <span/);
});

test('server status alone owns the headline even with finished or active rows in the list', () => {
    assert.equal(headlineView(full()).text, FIXTURE.consciousness.detail);
    assert.match(headlineView(full()).text, /^Sleeping until/);
    assert.equal(headlineView(full()).moving, false);
    assert.ok(liveWake(full()).live);
    assert.equal(liveWake({ recentWakes: [wake('214a31b6')] }), null);
    for (const [status, detail] of [['due', 'Due; the wake-up has not started yet.'],
        ['wake_failed', 'The last wake-up failed.'], ['wake_rejected', 'The last wake-up was refused.'],
        ['wake_paused', 'The last wake-up returned while paused.'], ['disabled', '2 places are heard, not answered.'],
        ['owner_chat_unknown', 'The owner chat could not be read (runtime state unavailable); retry at 14:20.']]) {
        const composed = ['wake_failed', 'wake_rejected', 'owner_chat_unknown'].includes(status) ? { composed: true } : {};
        assert.deepEqual(headlineView({ ...full(), status, detail, detailNotice: null, position: '' }),
            { text: detail, position: '', moving: false, ...composed });
    }
    assert.equal(headlineView({ ...full(), status: 'thinking' }).moving, true);
});

test('wake outcomes and coverage translate templates and keep inert values out of the dictionary', (t) => {
    setMissTransport(() => Promise.resolve(null));
    applyPayload({ language: 'ru', english: false, entries: {
        'Read {count} wakes.': { text: 'Прочитано: {count}.' },
        'Wake failed ({reason}); retry {time}.': { text: 'Сбой ({reason}); снова в {time}.' },
        'Wake refused ({reason}); retry {time}.': { text: 'Отказ ({reason}); снова в {time}.' },
        'The owner chat could not be read ({reason}); retry at {time}.': { text: 'Чат владельца не прочитан ({reason}); снова в {time}.' },
        'The usage ledger could not be read ({reason}); retry at {time}.': { text: 'Журнал расходов не прочитан ({reason}); снова в {time}.' },
    } });
    t.after(() => applyPayload({ language: '', english: true, entries: {} }));
    const reason = 'E_DEMO "paper" & <literal>', time = '14:27';
    const coverage = normalizeConsciousness({ recent_wakes: [], recent_wakes_coverage: 'Read 37 wakes.',
        recent_wakes_coverage_notice: { code: 'demo_coverage', template: 'Read {count} wakes.', values: { count: '37' } } });
    assert.equal(coverageText(coverage), 'Прочитано: 37.');
    for (const [status, word, translated] of [['wake_failed', 'failed', 'Сбой'], ['wake_rejected', 'refused', 'Отказ']]) {
        const detail = `Wake ${word} (${reason}); retry ${time}.`;
        const detail_notice = { code: status, template: `Wake ${word} ({reason}); retry {time}.`, values: { reason, time } };
        assert.equal(headlineView(normalizeConsciousness({ status, detail, detail_notice })).text,
            `${translated} (${reason}); снова в ${time}.`);
        assert.equal(headlineView(normalizeConsciousness({ status, detail })).text, detail,
            'without proof of a template, display the exact fallback');
    }
    // An unread owner chat or usage ledger: the reader's own error is a value too, its fallback shown, never offered.
    for (const [status, template, translated] of [
        ['owner_chat_unknown', 'The owner chat could not be read ({reason}); retry at {time}.', 'Чат владельца не прочитан'],
        ['allowance_unknown', 'The usage ledger could not be read ({reason}); retry at {time}.', 'Журнал расходов не прочитан']]) {
        const detail = template.replace('{reason}', reason).replace('{time}', time);
        const detail_notice = { code: status, template, values: { reason, time } };
        assert.deepEqual(headlineView(normalizeConsciousness({ status, detail, detail_notice })),
            { text: `${translated} (${reason}); снова в ${time}.`, composed: true, position: '', moving: false });
        assert.equal(headlineView(normalizeConsciousness({ status, detail })).text, detail);
    }
    assert.ok(pendingMisses().every((key) => !/E_DEMO|14:27|<literal>|Read 37 wakes/.test(key)));
    // The owner's words for one very sentence, saved while a sentence was its own code, still answer it.
    const detail = 'Sleeping until 07:00.', detail_notice = { code: 'sleeping', template: 'Sleeping until {time}.', values: { time: '07:00' } };
    applyPayload({ language: 'ru', english: false, entries: { [`code:${detail}`]: { text: 'Подъём в семь.', provenance: 'owner' }, 'Sleeping until {time}.': { text: 'Спит до {time}.' } } });
    assert.equal(headlineView(normalizeConsciousness({ status: 'sleeping', detail, detail_notice })).text, 'Подъём в семь.');
    assert.equal(headlineView(normalizeConsciousness({ status: 'sleeping', detail: 'Sleeping until 08:00.', detail_notice: { ...detail_notice, values: { time: '08:00' } } })).text, 'Спит до 08:00.');
});

test('the headline card says the money of the last 24 hours alone; where it went is the card\'s Details', () => {
    const snapshot = fromState();
    const html = summaryHtml(snapshot) + summaryDetailsHtml(snapshot);
    const [main, details] = [summaryHtml(snapshot), summaryDetailsHtml(snapshot)];
    assert.doesNotMatch(main, /<details/, 'the Details follow the held wake\'s block, apart from the head');
    // The fixture's $2.32 of a $20 limit: whole dollars, the spend rounded up, like the limit cards of Costs.
    assert.match(strip(main), /\$3 of \$20 in the last 24 hours/, 'one money line, written like Costs');
    assert.doesNotMatch(main, /Slack · Acme \$|Started work|Some calls have no price|on its own clock/, 'no run-on of causes on the card');
    assert.match(main, /class="dashboard-hero"/);
    // Each cause that spent something, every place's included (no place row shows its own spend any more); the
    // caveat once, at the end.
    assert.deepEqual(spendDetails(snapshot).rows.map((row) => `${row.words} ${row.amount}`),
        ['Own time $0.62', 'Slack · Acme $0.88', 'Started work $0.48']);
    assert.equal(spendDetails(snapshot).unpriced, true);
    assert.deepEqual(spendDetails({ ...snapshot, spendByCause: [{ cause: 'own', label: '', usd: 0, unmeteredCalls: 0 }] }),
        { rows: [], unpriced: false }, 'a zero is not listed');
    // The allowance, its own tasks, its conversations, its model and its places are rows of the settings cards
    // (dashboard_settings.test.js), so no line here leads to Costs, Settings or Circles.
    assert.doesNotMatch(html, /data-cx-act="(costs|settings|circles)"|Costs ›|Settings ›|Circles ›/);
    // What a turn off ends at once is said in the dialog before it, only when something runs (consciousness_switch.js),
    // never as a standing line on the card (owner 15.11, 5A).
    assert.doesNotMatch(strip(main), /ends a wake|Stop also ends/);
    assert.match(details, /^<details class="ui-disclosure consciousness-details"><summary>Details<\/summary>/);
    assert.match(strip(details), /Own time\s*\$0\.62.*Some calls have no price\..*Release notes draft \(Slack · Acme\)/);
    assert.equal(countedRootsText(snapshot), 'Its own tasks: 1 of 2 · Release notes draft (Slack · Acme)');
    assert.match(strip(main), /Its own tasks: 1 of 2/);
    assert.match(summaryHtml(snapshot), /data-cx-act="toggle" data-enabled="1">Turn off</);
    assert.match(summaryHtml({ ...snapshot, enabled: false }), /data-cx-act="toggle" data-enabled="0">Turn on</);
    assert.doesNotMatch(summaryHtml(normalizeConsciousness({})), /data-cx-act="toggle"/);
    assert.match(summaryDetailsHtml(snapshot, { detailsOpen: true }), /consciousness-details" open>/, 'an opened Details stays open');
    assert.equal(summaryDetailsHtml(normalizeConsciousness({})), '', 'nothing to detail, no Details');
});

test('a state that cannot wake wears its failure mark and offers Restart; starting is said without alarm', () => {
    const stopped = normalizeConsciousness({ enabled: null, saved_enabled: true, status: 'stopped',
        position: 'Saved switch: On', detail: 'Cannot wake: Ouroboros did not finish starting. Restart Ouroboros.' });
    const html = summaryHtml(stopped);
    assert.match(html, /Saved switch: On/);
    assert.match(html, /Cannot wake: Ouroboros did not finish starting/);
    assert.match(html, /data-shape="dot" data-hue="failed"/);
    assert.match(html, /data-cx-act="restart">Restart</);
    assert.doesNotMatch(html, /data-cx-act="toggle"/);
    const legacy = summaryHtml(normalizeConsciousness({ enabled: true, status: 'stopped',
        position: 'Also on its own', detail: stopped.detail }));
    assert.match(legacy, /Saved switch: On/);
    assert.match(legacy, /data-cx-act="restart">Restart</);
    assert.doesNotMatch(legacy, /Also on its own|data-cx-act="toggle"/);
    const starting = summaryHtml(normalizeConsciousness({ enabled: null, saved_enabled: true, status: 'starting',
        position: 'Saved switch: On', detail: 'Waits for Ouroboros to finish starting.' }));
    assert.match(starting, /Waits for Ouroboros to finish starting/);
    assert.doesNotMatch(starting, /data-hue="failed"|data-cx-act="restart"|data-cx-act="toggle"/);
    assert.doesNotMatch(summaryHtml(normalizeConsciousness({ enabled: false, status: 'stopped', detail: 'Off.' })), /data-cx-act="restart"/);
    // One mark per state for the bar's chip and this headline (consciousness_words.consciousnessMark).
    assert.deepEqual(consciousnessMark(stopped), { shape: 'dot', hue: 'failed' });
    assert.deepEqual(consciousnessMark(normalizeConsciousness({ enabled: true, status: 'allowance_exhausted' })), { shape: 'dot', hue: 'owner' });
    assert.deepEqual(consciousnessMark(normalizeConsciousness({ enabled: true, status: 'thinking' })), { shape: 'moving', hue: 'ink' });
    assert.deepEqual(consciousnessMark({ ...stopped, enabled: false }), { shape: 'none', hue: 'ink' });
    // A held wake keeps the word `wake_paused`; its mark follows the cause its records prove: every spending limit is
    // the owner's move (amber), an explicit Pause two bars, a sleep or a wake only queued the still mark, and an
    // unreadable or unproven hold a ring (owner 27.11: honest marks per cause).
    const held = normalizeConsciousness({ enabled: true, status: 'wake_paused', live_wake_task_id: 'w1', live_wake_held: true,
        detail: 'Its own wake-up stopped at its allowance ($2.99).', live_wake_hold: { cause: 'allowance', ceiling_usd: 2.99 } });
    for (const [causes, mark] of [
        [['allowance', 'allowance_and_cap', 'per_task_cap', 'launch_ceiling', 'per_task_fence', 'total_budget'], { shape: 'dot', hue: 'owner' }],
        // A stop of the app or Panic waits for the owner's Resume (DESIGN §4): amber too.
        [['restart', 'panic'], { shape: 'dot', hue: 'owner' }],
        [['owner'], { shape: 'pause', hue: 'ink' }], [['sleep', 'queued'], { shape: 'still', hue: 'ink' }],
        [['technical', 'technical_resume', '', 'a cause of a newer host'], { shape: 'ring', hue: 'ink' }]]) {
        for (const cause of causes) assert.deepEqual(consciousnessMark({ ...held, holdCause: cause }), mark, cause);
    }
    assert.deepEqual(consciousnessMark({ ...held, enabled: false }), { shape: 'none', hue: 'ink' }, 'Off wins');
    // A wake that returned while paused (none held now) keeps the two bars.
    assert.deepEqual(consciousnessMark({ ...held, liveWakeHeld: false }), { shape: 'pause', hue: 'ink' }, 'a hold needs the held wake');
    assert.match(summaryHtml(held), /consciousness-headline">Its own wake-up stopped at its allowance.*data-hue="owner"/);
    // With the switch's position as its figure, the head leaves a held wake's state to that wake's block below it; any
    // other state keeps its line.
    const placed = { ...held, position: 'Also on its own and in places', detailNote: 'Resume keeps that limit.' };
    assert.doesNotMatch(summaryHtml(placed), /consciousness-headline-(state|note)|Its own wake-up/);
    assert.match(summaryHtml({ ...placed, liveWakeHeld: false }), /consciousness-headline-state">Its own wake-up stopped/);
    // What follows from the hold is said beneath the headline, quieter; no other state has a note.
    const noted = normalizeConsciousness({ ...held, detail_note: 'Resume keeps that limit.' });
    assert.match(summaryHtml(noted), /<p class="dashboard-hero-meta consciousness-headline-note">Resume keeps that limit\.<\/p>/);
    assert.doesNotMatch(summaryHtml(held), /consciousness-headline-note/);
    assert.equal(headlineView(noted).note, 'Resume keeps that limit.');
    assert.ok(!('note' in headlineView(held)), 'a state without a note keeps the headline shape it had');
    // A Start/Stop on its way says so and waits; nothing else on the card changes.
    assert.match(summaryHtml(fromState(), { toggling: 'stop' }), /data-cx-act="toggle" data-enabled="1" disabled>Turning off…</);
    assert.match(summaryHtml({ ...fromState(), enabled: false }, { toggling: 'start' }), /disabled>Turning on…</);
    // While the turn's preview is read (seconds on a large install) the button says so, never a silent pause.
    assert.match(summaryHtml(fromState(), { toggling: 'read' }), /data-cx-act="toggle" data-enabled="1" disabled>Reading…</);
    assert.match(summaryHtml(fromState()), /class="btn btn-default btn-sm" data-cx-act="toggle"/, 'the neutral small capsule');
});

test('producer rows retain terminal truth and all five active phases', () => {
    assert.match(strip(wakeRowHtml(wake('214a31b6'))), /Done · no message/);
    assert.doesNotMatch(wakeRowHtml(wake('214a31b6')), /Working|is-live|data-shape="moving"/);
    assert.doesNotMatch(wakeRowHtml(wake('w-spoke')), /no message/);
    for (const [id, word] of [['running', 'Working'], ['waiting', 'Waiting'], ['queued', 'Queued'], ['paused', 'Paused'], ['unknown', 'State unknown']]) {
        const html = wakeRowHtml(wake('w-' + id));
        assert.ok(strip(html).includes(word));
        assert.equal(html.includes('data-shape="moving"'), id === 'running');
        if (id !== 'running') assert.doesNotMatch(html, /Working/);
    }
    assert.doesNotMatch(wakeRowHtml({ ...wake('214a31b6'), endedAt: '' }), /Working/);
});

test('summary is authored, note is whole and disclosed, only flagged checks get chips', () => {
    const old = wake('214a31b6'), named = wake('w-summary');
    const oldHtml = wakeRowHtml(old), namedHtml = wakeRowHtml(named);
    assert.doesNotMatch(oldHtml, /class="consciousness-wake-summary"/);
    const collapsed = oldHtml.split('<details')[0];
    assert.match(collapsed, /class="consciousness-wake-lead" data-i18n-authored>В 07:46 UTC сделал короткую сверку/);
    assert.doesNotMatch(collapsed, /9 rounds/);
    assert.ok(oldHtml.slice(oldHtml.indexOf('<details')).includes(old.note));
    assert.match(wakeRowHtml({ ...old, note: '' }).split('<details')[0], /9 rounds/);
    assert.ok(namedHtml.includes(`class="consciousness-wake-summary" data-i18n-authored>${named.summary}</p>`));
    assert.ok(namedHtml.indexOf(named.summary) < namedHtml.indexOf('<details'));
    assert.ok(namedHtml.includes(named.note));
    assert.match(namedHtml, /Its own note/);
    assert.doesNotMatch(oldHtml, /ui-chip/);
    assert.equal((namedHtml.match(/ui-chip/g) || []).length, 3);
    assert.match(oldHtml, /Safety Supervisor checked run_command/);
    assert.match(namedHtml, /Not checked \(update_memory\)/);
    assert.doesNotMatch(namedHtml, /Safety Supervisor checked update_memory|unmetered|omitted/);
    assert.match(namedHtml, /data-open-task="w-summary">Open in Main ↗/);
    assert.doesNotMatch(wakeRowHtml({ ...named, cause: 'focus', chatId: 1099511627777, placeLabel: 'Slack' }), /data-open-task/);
    const focusRow = wakeRowHtml({ ...named, cause: 'focus', chatId: 1099511627777, placeLabel: 'Slack' });
    assert.match(focusRow, /data-cx-open-room="1099511627777"/, 'a focus row opens its captured conversation');
    assert.match(focusRow, /Open the conversation/);
    assert.doesNotMatch(wakeRowHtml({ ...named, cause: 'focus', chatId: 0, placeLabel: 'Slack' }), /data-cx-open-room/, 'no room, no door');
    assert.match(wakesCardHtml(full().recentWakes, full().coverage), /Wakes that reached a model call in the last 48 h/);
    // The details of a row are the one shared disclosure, its words "Details", no own marker and no indent.
    assert.match(oldHtml, /<details class="ui-disclosure consciousness-wake-more"><summary>Details<\/summary>/);
});

test('a warning chip says what the Safety Supervisor did; a raw tool id waits in the row\'s Details', () => {
    assert.equal(wakeCheckChip({ chip: 'warned', tool: 'ext_8_r_github_github_place_message' }), 'Safety Supervisor warned about a step');
    assert.equal(wakeCheckChip({ chip: 'held', tool: 'run_command' }), 'Safety Supervisor held a step');
    assert.equal(wakeCheckChip({ chip: 'sent_despite', tool: 'slack_send' }), 'A step was allowed despite the check');
    assert.equal(wakeCheckChip({ chip: 'sent_despite', tool: 'run_command' }), 'A step was allowed despite the check');
    assert.equal(wakeCheckChip({ chip: 'sent_despite', tool: 'place_reply' }), 'The reply was allowed despite the check');
    assert.equal(wakeCheckChip({ chip: 'warned', tool: 'place_reply' }), 'Safety Supervisor warned about the reply', 'a tool it names in words stays');
    const row = wakeRowHtml({ ...wake('w-summary'), checks: [{ chip: 'warned', tool: 'ext_8_r_github_github_place_message' }] });
    const [main, details] = [row.split('<details')[0], row.slice(row.indexOf('<details'))];
    assert.doesNotMatch(main, /ext_8_r_github/, 'no raw id on the row');
    assert.match(main, /Safety Supervisor warned about a step/);
    assert.match(details, /Safety Supervisor warned about ext_8_r_github_github_place_message/, 'the exact tool is one click away');
});

test('unknown, zero, known, open and mixed costs stay distinct in visible and accessible words', () => {
    // An unknown cost leaves the row's money column empty and is said in the row's Details, never as a zero.
    assert.equal(wakeCostText(wake('214a31b6')), '');
    assert.match(wakeRowHtml(wake('214a31b6')), /<span class="consciousness-wake-cost"><\/span>/);
    assert.match(wakeRowHtml(wake('214a31b6')).slice(wakeRowHtml(wake('214a31b6')).indexOf('<details')), /Cost unknown/);
    assert.doesNotMatch(wakeRowHtml(wake('w-running')), /Cost unknown/);
    assert.equal(wakeCostText(wake('w-running')), 'up to $0.02 so far');
    const priced = (amount, extra = {}) => normalizeWake({ cost_presentation: {
        has_rows: true, tracked_amount: amount, tracked_final: true, has_unpriced: false, accounting_open: false, ...extra } });
    assert.equal(wakeCostText(priced(0)), '$0.00');
    assert.equal(wakeCostText(priced(1.23)), '$1.23');
    // No amount — unknown, still pending, or settled without a price — leaves the column empty for the row's Details.
    assert.equal(wakeCostText(priced(null)), '');
    assert.equal(wakeCostText(priced(null, { has_unpriced: true })), '');
    assert.equal(wakeCostText(priced(null, { has_unpriced: true, accounting_open: true, tracked_final: false })), '');
    assert.equal(wakeCostText(priced(1.23, { tracked_final: false, accounting_open: true })), 'up to $1.23 so far');
    assert.equal(wakeCostText(priced(1.23, { has_unpriced: true })), 'Tracked: $1.23');
    // Custody facts ride with the wake: an unreadable view without a known amount says
    // unknown and gives no pending explanation; a known subtotal keeps its qualified money.
    const custody = (amount) => normalizeWake({ task_id: `w-custody-${amount}`, cost_custody: { status: 'unavailable' },
        cost_presentation: { has_rows: true, tracked_amount: amount, tracked_final: false, has_unpriced: true, accounting_open: true } });
    assert.equal(custody(null).cost.cost_custody.status, 'unavailable');
    assert.equal(wakeCostText(custody(null)), '');
    assert.doesNotMatch(wakeRowHtml(custody(null), { open: true }), /accounting is still open/);
    assert.equal(wakeCostText(custody(2)), 'Tracked: up to $2.00 so far');
    assert.match(wakeRowHtml(custody(2), { open: true }), /Tracked counts only the priced steps/);
});

test('the Dashboard lists no places: no card and no place read at mount, show, poll, change or lifecycle', async (t) => {
    const { window } = setup(t);
    const mount = fakeMount();
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'consciousness' };
    let reads = 0;
    const controller = initConsciousnessDashboard({ mount, state, read: async () => full(),
        readPlacesFn: async () => { ++reads; return normalizePlacesResponse(FIXTURE.places); } });
    const settled = () => new Promise((resolve) => setImmediate(resolve));
    await settled();
    await controller.refresh();
    window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'consciousness' } })); await settled();
    window.dispatchEvent(new CustomEvent('ouro:places-changed')); await settled();
    window.dispatchEvent(new Event('ouro:skill-lifecycle')); await settled();
    assert.equal(reads, 0, 'the places are listed on Circles; a wake\'s door reads them when pressed');
    assert.equal(mount.regions.has('[data-cx-places]'), false, 'no Places card region');
    assert.match(mount.regions.get('[data-cx-summary]').innerHTML, /class="dashboard-hero"/);
    controller.destroy();
});

test('returned to, the page reads once in a window in view and nothing behind a hidden one; its tab chosen reads either way', (t) => {
    const { window, document } = setup(t);
    const state = { activePage: 'chat', dashboardActiveSubtab: 'consciousness' };
    let reads = 0;
    const controller = initConsciousnessDashboard({ mount: fakeMount(), state, read: () => { reads += 1; return new Promise(() => {}); } });
    const place = (page) => { state.activePage = page; window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page } })); };
    const asked = () => { const count = reads; reads = 0; return count; };
    assert.equal(asked(), 0, 'another place is on screen');
    place('dashboard');
    assert.equal(asked(), 1, 'the Dashboard returned to on this page, the window in view: one read');
    place('chat');
    document.hidden = true;
    place('dashboard');
    assert.equal(asked(), 0, 'the same return behind a hidden window: nothing is read');
    // The page named (its tab, its Settings row) reads whatever the window, as it did before it had two lists.
    window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'consciousness' } }));
    assert.equal(asked(), 1, 'its tab chosen: one read');
    document.hidden = false;
    controller.destroy();
});

// A window the test puts away and brings back as a browser does: `hidden` changes, then `visibilitychange` is heard.
// The settings rows a shown page reads are asked of no server.
function windowInView(t) {
    const prior = { window: globalThis.window, document: globalThis.document, fetch: globalThis.fetch };
    const window = new EventTarget();
    const document = Object.assign(new EventTarget(), { hidden: false });
    Object.assign(globalThis, { window, document, fetch: async (url) => { throw new Error(`No server for ${url}`); } });
    t.after(() => Object.assign(globalThis, prior));
    const turn = (hidden) => { document.hidden = hidden; document.dispatchEvent(new Event('visibilitychange')); };
    return { window, document, turn };
}

// The page's two lists (live_pages.js): the Dashboard shows it mounted on its tab; Settings opens it as one of its levels.
const LISTS = {
    dashboard: {
        state: () => ({ activePage: 'dashboard', dashboardActiveSubtab: 'consciousness', settingsPath: '' }),
        open() {},
        leave: (state, window) => { state.activePage = 'chat'; window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'chat' } })); },
        back: (state, window) => { state.activePage = 'dashboard'; window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'dashboard' } })); },
    },
    settings: {
        state: () => ({ activePage: 'settings', dashboardActiveSubtab: 'activity', settingsPath: 'consciousness' }),
        open: () => { hostLivePage('consciousness', { append(node) { node.parentElement = this; }, closest: () => null }); settingsShows('consciousness', 'opened'); },
        leave: (state) => { state.settingsPath = 'models'; settingsShows('models', 'opened'); },
        back: (state) => { state.settingsPath = 'consciousness'; settingsShows('consciousness', 'returned'); },
    },
};

for (const [list, entry] of Object.entries(LISTS)) {
    test(`under ${list}, a window put away stops the page's reads; brought back, it reads once and the period resumes (#5037)`, async (t) => {
        const advance = clock(t);
        const { window, document, turn } = windowInView(t);
        const state = entry.state();
        const mount = fakeMount();
        let reads = 0;
        let fallbacks = 0;
        let answer = null;  // a read the test answers itself
        const signals = [];  // what each read may be ended by
        const controller = initConsciousnessDashboard({ mount, state,
            read: (init) => { reads += 1; signals.push(init?.signal); return answer ? answer.promise : Promise.resolve(full()); },
            readFallback: async () => { fallbacks += 1; throw new Error('offline'); } });
        const asked = async (ms = 0) => { await advance(ms); const count = reads; reads = 0; return count; };
        const hold = () => {  // the next reads wait for the test's answer
            let settle;
            answer = { promise: new Promise((resolve, reject) => { settle = { resolve, reject }; }) };
            return settle;
        };
        const status = () => mount.regions.get('[data-cx-status]').textContent;
        entry.open();
        assert.equal(await asked(), 1, 'opened: one read');
        assert.equal(await asked(20_000), 1, 'in view, the period reads');
        turn(true);
        assert.equal(await asked(60_000), 0, 'the window put away: nothing is read');
        turn(false);
        assert.equal(await asked(), 1, 'brought back: one read at once');
        assert.equal(await asked(20_000), 1, 'and the period resumes');
        document.hidden = true;  // already away when the period's turn comes, before its event is heard
        assert.equal(await asked(20_000), 0, 'the period asks again when it fires');
        turn(false);
        assert.equal(await asked(), 1);
        for (let round = 0; round < 2; round += 1) { turn(true); turn(false); }
        assert.equal(await asked(), 2, 'each return reads once');
        assert.equal(await asked(20_000), 1, 'one period follows them, not two');
        // The period's read still out when the window is put away ends there: its request is cancelled, and its late
        // failure reads no fallback, says nothing and starts no period.
        let settle = hold();
        assert.equal(await asked(20_000), 1);
        turn(true);
        assert.equal(signals.at(-1)?.aborted, true, 'its request is cancelled');
        settle.reject(new Error('offline'));
        assert.equal(await asked(60_000), 0);
        assert.deepEqual([fallbacks, status()], [0, ''], 'no fallback and no failure said behind the window');
        answer = null;
        turn(false);
        assert.equal(await asked(), 1, 'brought back: one read');
        assert.equal(await asked(20_000), 1);
        // So does one out when the page is left, even one refused by a server without the panel: its fallback is not read.
        settle = hold();
        assert.equal(await asked(20_000), 1);
        entry.leave(state, window);
        assert.equal(signals.at(-1)?.aborted, true);
        settle.reject(Object.assign(new Error('HTTP 404'), { status: 404 }));
        answer = null;
        turn(true); turn(false);
        assert.equal(await asked(60_000), 0, 'the page left: the window brought back reads nothing, and no period runs');
        assert.deepEqual([fallbacks, status()], [0, '']);
        entry.back(state, window);
        assert.equal(await asked(), 1, 'returned to: one read');
        assert.equal(await asked(20_000), 1);
        entry.leave(state, window);
        turn(true);
        entry.back(state, window);
        assert.equal(await asked(), 0, 'returned to behind a hidden window: nothing yet');
        turn(false);
        assert.equal(await asked(), 1, 'the window brought back reads once');
        assert.equal(await asked(20_000), 1, 'and the period resumes');
        controller.destroy();
        turn(true); turn(false);
        assert.equal(await asked(60_000), 0, 'torn down: nothing reads');
    });

    test(`under ${list}, the page's own read failing once its state names another page, before that is heard, reads no fallback (#5037)`, async (t) => {
        const advance = clock(t);
        const { window } = windowInView(t);
        const state = entry.state();
        const mount = fakeMount();
        const answers = [];
        let fallbacks = 0;
        const controller = initConsciousnessDashboard({ mount, state,
            read: () => new Promise((resolve, reject) => { answers.push({ resolve, reject }); }),
            readFallback: async () => { fallbacks += 1; return fromState(); } });
        entry.open();
        answers[0].resolve(full());
        await advance(20_000);
        assert.equal(answers.length, 2, 'the period reads');
        Object.assign(state, list === 'dashboard' ? { activePage: 'chat' } : { settingsPath: 'models' });  // its event not heard yet
        answers[1].reject(Object.assign(new Error('HTTP 404'), { status: 404 }));
        await advance(0);
        assert.deepEqual([fallbacks, mount.regions.get('[data-cx-status]').textContent], [0, ''], 'no fallback and nothing said');
        entry.leave(state, window);
        await advance(60_000);
        assert.equal(answers.length, 2, 'and no period follows');
        controller.destroy();
    });
}

for (const [list, entry] of Object.entries(LISTS)) {
    test(`under ${list}, the page says its row while it is on screen, and its switch is read once after the beat, here and in the page's state`, async (t) => {
        const { mount, window, routes, calls } = setup(t);
        const advance = clock(t, 100);
        const state = entry.state();
        let on = true;
        const served = () => (on ? { ...full(), recentWakes: [] } : normalizeConsciousness({ enabled: false, status: 'disabled', detail: 'Off.', position_short: 'Off' }));
        let reads = 0;
        const said = [], sent = [];
        routes.set('/api/state', async () => ({ ok: true, status: 200, json: async () => ({ bg_consciousness_enabled: on }) }));
        routes.set('/api/consciousness?switch=off', async () => ({ ok: true, status: 200, json: async () => ({ lines: [], places: [] }) }));
        const controller = initConsciousnessDashboard({ mount, state, ws: { send: (frame) => sent.push(frame.cmd) }, stateSnapshots: createStateSnapshotSequencer(() => {}),
            read: async () => { reads += 1; return served(); }, onTabAnswer: (answer) => said.push(answer) });
        const asked = async (ms = 0) => { await advance(ms); const seen = [reads, calls.filter((url) => url === '/api/state').length]; reads = 0; calls.length = 0; return seen; };
        const press = () => mount.firstElementChild.fire('click', { target: mount.querySelector('[data-cx-act="toggle"]') });
        const ON = { text: 'Also on its own and in places', owner: false };
        entry.open();
        assert.deepEqual(await asked(), [1, 0]);
        assert.deepEqual(said.at(-1), ON, 'what the page read');
        said.length = 0;
        window.dispatchEvent({ type: 'ouro:language-changed' });
        assert.deepEqual(said, [ON], 'said again in another dictionary');
        entry.leave(state, window);
        assert.equal(said.at(-1), null, 'left: the list says its own fact');
        said.length = 0;
        await controller.refresh();  // a read someone asked for, finished after the page was left
        assert.deepEqual(said, []);
        entry.back(state, window);
        await asked();
        assert.deepEqual(said.at(-1), ON);
        const pressed = press();
        assert.deepEqual(await asked(300), [0, 0], 'sent: the runtime has its beat');
        assert.deepEqual(sent, ['/bg stop']);
        on = false;
        assert.deepEqual(await asked(100), [1, 1], 'then one read of each');
        await pressed;
        assert.deepEqual(said.at(-1), { text: 'Off', owner: false });
        controller.destroy();
    });
}

test('a failed read a newer read replaced, or one out when the page is torn down, reads no fallback (#5037)', async (t) => {
    windowInView(t);
    const mount = fakeMount();
    const answers = [];
    let fallbacks = 0;
    const controller = initConsciousnessDashboard({ mount, state: { activePage: 'chat' },
        read: () => new Promise((resolve, reject) => { answers.push({ resolve, reject }); }),
        readFallback: async () => { fallbacks += 1; return fromState(); } });
    const notServed = () => Object.assign(new Error('HTTP 404'), { status: 404 });
    const replaced = controller.refresh();
    const newer = controller.refresh();
    answers[0].reject(notServed());
    await replaced;
    assert.equal(fallbacks, 0, 'the newer read stands: the one it replaced reads nothing more');
    answers[1].resolve(full());
    await newer;
    assert.match(mount.regions.get('[data-cx-summary]').innerHTML, /Sleeping until/, 'the newer read paints');
    const out = controller.refresh();
    controller.destroy();
    answers[2].reject(notServed());
    await out;
    assert.equal(fallbacks, 0, 'torn down while its read was out: nothing more is read');
});

// The page opened behind a hidden window, a press or a command's settle (a plain refresh) asked for their read: putting
// the window or the page away ends none of them, a server without the panel still has its state read, and nothing
// starts a period behind them.
test('a read someone asked for finishes behind a hidden window or a page left, its fallback too, and starts no period there (#5037)', async (t) => {
    const advance = clock(t);
    const { window, turn } = windowInView(t);
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'activity', settingsPath: '' };
    const mount = fakeMount();
    const answers = [];
    let fallbacks = 0;
    const controller = initConsciousnessDashboard({ mount, state,
        read: (init) => new Promise((resolve, reject) => { answers.push({ resolve, reject, signal: init?.signal }); }),
        readFallback: async () => { fallbacks += 1; return fromState(); } });
    const summary = () => mount.regions.get('[data-cx-summary]').innerHTML;
    turn(true);
    state.dashboardActiveSubtab = 'consciousness';
    window.dispatchEvent(new CustomEvent('ouro:dashboard-subtab-shown', { detail: { tab: 'consciousness' } }));
    assert.deepEqual(answers.map((read) => read.signal), [undefined], 'its tab chosen behind the hidden window: one read');
    answers[0].reject(Object.assign(new Error('HTTP 404'), { status: 404 }));
    await advance(0);
    assert.equal(fallbacks, 1, "a server without the panel: the page's state is read instead");
    assert.match(summary(), /dashboard-hero-kicker">Consciousness · when Ouroboros acts</);
    const settled = controller.refresh();
    state.activePage = 'chat';
    window.dispatchEvent(new CustomEvent('ouro:page-shown', { detail: { page: 'chat' } }));
    assert.equal(answers[1].signal, undefined, 'the page left ends no read someone asked for');
    answers[1].resolve(full());
    await settled;
    assert.match(summary(), /Sleeping until/, 'it lands behind them');
    await advance(60_000);
    assert.equal(answers.length, 2, 'and no period reads behind them');
    controller.destroy();
});

// The panel and, in it, the page's one body, which takes the page's presses (live_pages.js moves it between two lists).
function fakeMount() {
    const regions = new Map();
    const body = { scrollTop: 0, addEventListener() {}, removeEventListener() {}, dispatchEvent() {}, getClientRects: () => [{}],
        contains: () => false, closest: () => null };
    const mount = {
        innerHTML: '',
        regions,
        firstElementChild: body,
        querySelector(selector) {
            if (!regions.has(selector)) regions.set(selector, { innerHTML: '', textContent: '', dataset: {}, querySelector: () => null, querySelectorAll: () => [], closest: () => null,
                children: [], addEventListener() {}, removeEventListener() {} });
            return regions.get(selector);
        },
        addEventListener() {}, removeEventListener() {},
    };
    body.parentElement = mount;
    return mount;
}

test('while the full snapshot is not served, /api/state still gives the status; no place list is painted', async () => {
    const priorWindow = globalThis.window;
    const priorDocument = globalThis.document;
    globalThis.window = { addEventListener() {}, removeEventListener() {}, dispatchEvent() {} };
    globalThis.document = { hidden: false, addEventListener() {}, removeEventListener() {} };
    const mount = fakeMount();
    const notServed = Object.assign(new Error('HTTP 404'), { status: 404 });
    let reads = 0;
    const controller = initConsciousnessDashboard({
        mount, ws: { send() {} }, state: { activePage: 'dashboard', dashboardActiveSubtab: 'other' },
        read: async () => { throw notServed; },
        readFallback: async () => fromState(),
        readPlacesFn: async () => { ++reads; return normalizePlacesResponse(FIXTURE.places); },
    });
    try {
        await controller.refresh();
        assert.match(mount.regions.get('[data-cx-summary]').innerHTML, /dashboard-hero-kicker">Consciousness · when Ouroboros acts</);
        assert.equal(reads, 0);
        assert.equal(mount.regions.has('[data-cx-places]'), false);
        assert.match(mount.regions.get('[data-cx-wakes]').innerHTML, /does not report its recent wakes yet/);
        assert.equal(mount.regions.get('[data-cx-status]').textContent, '');
    } finally {
        controller.destroy();
        globalThis.window = priorWindow;
        globalThis.document = priorDocument;
    }
});

for (const hang of ['fetch', 'body']) {
    test(`a /api/state fallback whose ${hang} never answers ends the Dashboard's read at its lifetime and says so`, async (t) => {
        const advance = clock(t);
        const priorWindow = globalThis.window;
        const priorDocument = globalThis.document;
        const priorFetch = globalThis.fetch;
        const signals = [];
        globalThis.window = { addEventListener() {}, removeEventListener() {}, dispatchEvent() {} };
        globalThis.document = { hidden: false, addEventListener() {}, removeEventListener() {} };
        globalThis.fetch = async (_url, init = {}) => {  // the real fallback reads /api/state; it never answers here
            signals.push(init.signal);
            return hang === 'fetch' ? new Promise(() => {}) : { ok: true, status: 200, json: () => new Promise(() => {}) };
        };
        const mount = fakeMount();
        const controller = initConsciousnessDashboard({
            mount, ws: { send() {} }, state: { activePage: 'dashboard', dashboardActiveSubtab: 'other' },
            read: async () => { throw Object.assign(new Error('HTTP 404'), { status: 404 }); },
            readPlacesFn: async () => normalizePlacesResponse(FIXTURE.places),
        });
        try {
            const refreshed = observe(controller.refresh());
            await advance(STATE_LIFETIME - 1000);
            assert.equal(refreshed.settled, false);
            assert.equal(mount.regions.get('[data-cx-status]').textContent, 'Reading…');
            await advance(1000);
            assert.equal(refreshed.settled, true, 'the expired fallback ends the read');
            assert.match(mount.regions.get('[data-cx-status]').textContent, /^Could not read consciousness: state read expired\./);
            assert.equal(signals[0].aborted, true);
        } finally {
            controller.destroy();
            Object.assign(globalThis, { window: priorWindow, document: priorDocument, fetch: priorFetch });
        }
    });
}

test('a failed read keeps the earlier values and says so', async () => {
    const priorWindow = globalThis.window;
    const priorDocument = globalThis.document;
    globalThis.window = { addEventListener() {}, removeEventListener() {}, dispatchEvent() {} };
    globalThis.document = { hidden: false, addEventListener() {}, removeEventListener() {} };
    const mount = fakeMount();
    let fail = false;
    const controller = initConsciousnessDashboard({
        mount, state: { activePage: 'chat' },
        read: async () => { if (fail) throw new Error('offline'); return full(); },
        readFallback: async () => { throw new Error('offline'); },
        readPlacesFn: async () => normalizePlacesResponse(FIXTURE.places),
    });
    try {
        await controller.refresh();
        assert.match(mount.regions.get('[data-cx-summary]').innerHTML, /Sleeping until/);
        fail = true;
        await controller.refresh();
        assert.match(mount.regions.get('[data-cx-status]').textContent, /Could not read consciousness: offline\. Earlier values are shown\./);
        assert.match(mount.regions.get('[data-cx-summary]').innerHTML, /Sleeping until/);
        assert.match(mount.regions.get('[data-cx-summary]').innerHTML, /data-enabled="1" disabled>Turn off</, 'no socket, no toggle press');
    } finally {
        controller.destroy();
        globalThis.window = priorWindow;
        globalThis.document = priorDocument;
    }
});

test('a wake without a summary leads with its whole note, edges trimmed; a summary leads instead; more holds the note', () => {
    // A short first paragraph, then the part that matters: the lead holds every word; CSS alone cuts it to one line.
    const note = '\n  Swept the stale ports.\n\nThe tail that matters: the Slack token expires on Friday.  \n';
    const lead = wakeRowHtml({ ...wake('214a31b6'), note });
    const [collapsed, disclosed] = [lead.split('<details')[0], lead.slice(lead.indexOf('<details'))];
    assert.ok(collapsed.includes(`<p class="consciousness-wake-lead" data-i18n-authored>${note.trim()}</p>`), collapsed);
    assert.ok(disclosed.includes(`data-i18n-authored>${note}</div>`), 'more holds the note as stored');
    const named = wakeRowHtml({ ...wake('214a31b6'), note, summary: 'Ports swept; one token to renew.' });
    const summary = '<p class="consciousness-wake-summary" data-i18n-authored>Ports swept; one token to renew.</p>';
    assert.ok(named.split('<details')[0].includes(summary), 'the summary leads, whole');
    assert.doesNotMatch(named, /consciousness-wake-lead/, 'a summary leads instead of the note');
    assert.ok(named.includes(`data-i18n-authored>${note}</div>`), 'and more still holds the whole note');
});

test('unavailable wakes keep the authored reason and painted rows, unlike an absent key or empty window', (t) => {
    const { document } = setup(t);
    document.documentElement = new NodeStub('html');
    document.createTreeWalker = () => ({ nextNode: () => null });
    setMissTransport(() => Promise.resolve(null));
    const reason = 'Recent wakes could not be read: storage is busy.';
    const snapshot = normalizeConsciousness({ recent_wakes: null, recent_wakes_coverage: reason });
    assert.equal(snapshot.recentWakes, null);
    assert.equal(snapshot.coverage, reason);
    const legacy = normalizeConsciousness({ recent_wakes_coverage: reason });
    assert.equal(legacy.recentWakes, null);
    assert.equal(legacy.coverage, '');
    applyPayload({ language: 'ru', english: false, revision: 1, entries: {
        ['code:' + reason]: { text: 'Must not translate authored text' },
        'code:consciousness.no_own_wakes': { text: 'За последние 48 ч пробуждений нет.' },
    } });
    t.after(() => applyPayload({ language: '', english: true, revision: 0, entries: {} }));
    const unavailable = wakesCardHtml(snapshot.recentWakes, snapshot.coverage);
    assert.match(unavailable, /role="status" data-tone="warn" data-i18n-authored/);
    assert.equal(unavailable.split(reason).length - 1, 1);
    assert.equal((unavailable.match(/role="status"/g) || []).length, 1);
    assert.ok(unavailable.indexOf(reason) < unavailable.indexOf('<section '));
    assert.doesNotMatch(unavailable, /Must not translate|does not report|No wakes/);
    assert.match(wakesCardHtml(legacy.recentWakes, legacy.coverage), /does not report its recent wakes yet/);
    assert.match(wakesCardHtml([]), /За последние 48 ч пробуждений нет/);
    const region = new NodeStub();
    region.innerHTML = wakesCardHtml([wake('214a31b6')], full().coverage, 'own');
    const row = region.querySelector('[data-wake]');
    const put = (node, html) => { node.innerHTML = html; };
    paintWakeRows(region, null, reason, new Set(), put);
    assert.equal(region.querySelector('[data-wake]'), row, 'closed rows survive a failed read too');
    assert.equal(region.querySelector('[role="status"]'), null, 'the card owns the warning, not either list');
    paintWakeRows(region, [], full().coverage, new Set(), put);
    assert.equal(region.querySelector('[data-wake]'), null);
    assert.equal(region.querySelector('[role="status"]'), null, 'success clears the warning');
    applyPayload({ language: '', english: true, revision: 0, entries: {} });
    assert.match(wakesCardHtml([]), /No own wakes with a recorded model call in the last 48 h\./);
    assert.doesNotMatch(wakesCardHtml([]), /No wakes yet/);
});

for (const rich of [true, false]) test(`opened ${rich ? 'fenced code' : 'plain'} notes mount once and release on close and removal`, async (t) => {
    const cleanups = [];
    const { mount } = setup({ after: cleanup => cleanups.push(cleanup) });
    let controller;
    t.after(() => { controller?.destroy(); cleanups.forEach(cleanup => cleanup()); });
    // Only the HTML template API missing from this bookkeeping fixture; no layout is simulated.
    Object.defineProperty(NodeStub.prototype, 'content', { configurable: true, get() { return this; } });
    t.after(() => { delete NodeStub.prototype.content; });
    NodeStub.prototype.getBoundingClientRect = () => ({ top: 0 });
    t.after(() => { delete NodeStub.prototype.getBoundingClientRect; });
    let next = { ...full(), recentWakes: [{ ...wake('214a31b6'), note: rich ? '~~~js\nanswer();\n~~~' : 'The whole plain note.' }] };
    const mounted = [], enhanced = [], destroyed = [];
    const markdown = {
        mount: (node, text) => { mounted.push([node, text]); node.innerHTML = rich ? '<div class="md-code-block"><pre>answer();</pre></div>' : `<p>${text}</p>`; },
        enhance: node => enhanced.push(node), destroy: node => destroyed.push(node),
    };
    controller = initConsciousnessDashboard({ mount, state: { activePage: 'chat' }, markdown,
        read: async () => next, readPlacesFn: async () => normalizePlacesResponse(FIXTURE.places) });
    await controller.refresh();
    assert.equal(mounted.length, 0, 'closed notes do not acquire Markdown resources');
    const row = mount.querySelector('[data-wake]'), details = row.querySelector('details'), note = row.querySelector('.consciousness-wake-note');
    details.open = true;
    await mount.firstElementChild.fire('toggle', { target: details });
    assert.equal(mounted[0][0], note, 'mount into the actual note element');
    assert.equal(mounted[0][1], next.recentWakes[0].note);
    assert.equal(enhanced.length, rich ? 1 : 0);
    await controller.refresh();
    assert.equal(mount.querySelector('[data-wake]'), row);
    assert.equal(row.querySelector('details').open, true);
    assert.equal(row.querySelector('.consciousness-wake-note'), note);
    assert.equal(mounted.length, 1);
    details.open = false;
    await mount.firstElementChild.fire('toggle', { target: details });
    assert.equal(destroyed[0], note);
    const reopened = row.querySelector('details');
    reopened.open = true;
    await mount.firstElementChild.fire('toggle', { target: reopened });
    assert.equal(mounted.length, 2);
    // A queued close can race a refresh removing its row; cleanup belongs to removal too.
    reopened.open = false;
    next = { ...next, recentWakes: [] };
    await controller.refresh();
    await mount.firstElementChild.fire('toggle', { target: reopened });
    assert.equal(destroyed.length, 2);
    assert.equal(mount.querySelector('[data-wake]'), null);
    next = { ...next, recentWakes: [wake('214a31b6')] };
    await controller.refresh();
    const last = mount.querySelector('[data-wake]').querySelector('details');
    last.open = true;
    await mount.firstElementChild.fire('toggle', { target: last });
    controller.destroy(); controller = null;
    assert.equal(destroyed.length, 3, 'teardown releases an open note too');
});


test('the committed wake document uses only the neutral home path', () => {
    const document = fs.readFileSync(new URL('../../tests/fixtures/wake_document_214a31b6.json', import.meta.url), 'utf8');
    assert.match(document, /\/Users\/owner\//);
    assert.deepEqual([...new Set([...document.matchAll(/\/Users\/([A-Za-z0-9_-]+)/g)].map(match => match[1]))], ['owner']);
});

test('a focus row door opens the place sheet on that conversation; an unknown room says so', async (t) => {
    const cleanups = [];
    const { mount } = setup({ after: cleanup => cleanups.push(cleanup) });
    let controller;
    t.after(() => { controller?.destroy(); cleanups.forEach(cleanup => cleanup()); });
    Object.defineProperty(NodeStub.prototype, 'content', { configurable: true, get() { return this; } });
    t.after(() => { delete NodeStub.prototype.content; });
    NodeStub.prototype.getBoundingClientRect = () => ({ top: 0 });
    t.after(() => { delete NodeStub.prototype.getBoundingClientRect; });
    const slack = { ...normalizePlacesResponse(FIXTURE.places).places[0], rooms: [{ chatId: 1099511627777 }] };
    const snapshot = { ...full(), recentWakes: [
        { ...wake('214a31b6'), taskId: 'focus-known', cause: 'focus', chatId: 1099511627777, placeLabel: 'Slack' },
        { ...wake('214a31b6'), taskId: 'focus-lost', cause: 'focus', chatId: 1099511627778, placeLabel: 'Gone' }] };
    const opened = [];
    let reads = 0;
    controller = initConsciousnessDashboard({ mount, state: { activePage: 'chat' },
        read: async () => snapshot,
        // Each press reads the places as they stand: the second press's read already holds the later room.
        readPlacesFn: async () => ({ places: [++reads === 1 ? slack : { ...slack, rooms: [...slack.rooms, { chatId: 1099511627778 }] }], connectors: [], migrationProblems: [] }),
        openSheet: (place, options) => opened.push([place.id, options.openRoomChatId]) });
    await controller.refresh();
    const [known, later] = mount.querySelectorAll('[data-cx-open-room]');
    await mount.firstElementChild.fire('click', { target: known });
    assert.deepEqual(opened, [[slack.id, 1099511627777]], 'the sheet opens on the row\'s conversation');
    assert.equal(reads, 1, 'nothing is read before a press; one read for it');
    await mount.firstElementChild.fire('click', { target: later });
    assert.equal(reads, 2, 'each press reads the places as they stand');
    assert.deepEqual(opened[1], [slack.id, 1099511627778], 'a room captured after an earlier press opens');
    assert.equal(later.disabled, false);
    const orphan = { ...wake('214a31b6'), taskId: 'focus-orphan', cause: 'focus', chatId: 1099511627779, placeLabel: 'Gone' };
    snapshot.recentWakes = [...snapshot.recentWakes, orphan];
    await controller.refresh();
    const lost = mount.querySelectorAll('[data-cx-open-room]')[2];
    await mount.firstElementChild.fire('click', { target: lost });
    assert.equal(reads, 3);
    assert.equal(opened.length, 2, 'a room no place owns even after a fresh read opens nothing');
    assert.equal(lost.disabled, true);
    assert.match(lost.textContent, /Conversation unavailable/);
});

test('a served panel failure keeps the painted rows and says so; only a 404 reads the state as the panel', async (t) => {
    const cleanups = [];
    const { mount } = setup({ after: cleanup => cleanups.push(cleanup) });
    let controller;
    t.after(() => { controller?.destroy(); cleanups.forEach(cleanup => cleanup()); });
    Object.defineProperty(NodeStub.prototype, 'content', { configurable: true, get() { return this; } });
    t.after(() => { delete NodeStub.prototype.content; });
    NodeStub.prototype.getBoundingClientRect = () => ({ top: 0 });
    t.after(() => { delete NodeStub.prototype.getBoundingClientRect; });
    let failure = null;
    controller = initConsciousnessDashboard({ mount, state: { activePage: 'chat' },
        read: async () => { if (failure) throw failure; return full(); },
        readFallback: async () => fromState(),
        readPlacesFn: async () => normalizePlacesResponse(FIXTURE.places) });
    await controller.refresh();
    const rows = mount.querySelectorAll('[data-wake]').length;
    assert.ok(rows > 0, 'the fixture paints wake rows');
    failure = Object.assign(new Error('HTTP 500'), { status: 500 });
    await controller.refresh();
    assert.equal(mount.querySelectorAll('[data-wake]').length, rows, 'a served failure keeps the rows');
    assert.match(mount.querySelector('[data-cx-status]').textContent, /Could not read consciousness: HTTP 500/);
    assert.doesNotMatch(mount.querySelector('[data-cx-wakes]').innerHTML, /does not report its recent wakes yet/);
    failure = Object.assign(new Error('HTTP 404'), { status: 404 });
    await controller.refresh();
    assert.match(mount.querySelector('[data-cx-wakes]').innerHTML, /does not report its recent wakes yet/, 'a server without the panel');
    assert.equal(mount.querySelector('[data-cx-status]').textContent, '');
});

test('a second press during the door\'s read is ignored; a failed read leaves the door and says so in the tab', async (t) => {
    const cleanups = [];
    const { mount } = setup({ after: cleanup => cleanups.push(cleanup) });
    let controller;
    t.after(() => { controller?.destroy(); cleanups.forEach(cleanup => cleanup()); });
    Object.defineProperty(NodeStub.prototype, 'content', { configurable: true, get() { return this; } });
    t.after(() => { delete NodeStub.prototype.content; });
    NodeStub.prototype.getBoundingClientRect = () => ({ top: 0 });
    t.after(() => { delete NodeStub.prototype.getBoundingClientRect; });
    const slack = { ...normalizePlacesResponse(FIXTURE.places).places[0], rooms: [{ chatId: 1099511627778 }] };
    const snapshot = { ...full(), recentWakes: [
        { ...wake('214a31b6'), taskId: 'focus-late', cause: 'focus', chatId: 1099511627778, placeLabel: 'Slack' },
        { ...wake('214a31b6'), taskId: 'focus-lost', cause: 'focus', chatId: 1099511627779, placeLabel: 'Slack' }] };
    const opened = [];
    let reads = 0, settle = null, fail = false;
    controller = initConsciousnessDashboard({ mount, state: { activePage: 'chat' },
        read: async () => snapshot,
        readPlacesFn: () => {
            reads += 1;
            if (fail) return Promise.reject(new Error('HTTP 503'));
            return new Promise((resolve) => { settle = resolve; });
        },
        openSheet: (place, options) => opened.push([place.id, options.openRoomChatId]) });
    await controller.refresh();
    const [late, lost] = mount.querySelectorAll('[data-cx-open-room]');
    const first = mount.firstElementChild.fire('click', { target: late });
    await new Promise((resolve) => setImmediate(resolve));
    await mount.firstElementChild.fire('click', { target: late });
    assert.equal(reads, 1, 'the second press starts no second read');
    settle({ places: [slack], connectors: [], migrationProblems: [] });
    await first;
    assert.deepEqual(opened, [[slack.id, 1099511627778]], 'one sheet for two presses');
    assert.equal(late.disabled, false);
    fail = true;
    await mount.firstElementChild.fire('click', { target: lost });
    assert.equal(opened.length, 1);
    assert.equal(lost.disabled, false, 'a failed read is not absence: the door stays');
    assert.match(mount.querySelector('[data-cx-status]').textContent, /Places could not be read: HTTP 503/, 'the tab names the failed read');
});

test('a first read that fails names the error without claiming earlier values', async (t) => {
    const cleanups = [];
    const { mount } = setup({ after: cleanup => cleanups.push(cleanup) });
    let controller;
    t.after(() => { controller?.destroy(); cleanups.forEach(cleanup => cleanup()); });
    controller = initConsciousnessDashboard({ mount, state: { activePage: 'chat' },
        read: async () => { throw Object.assign(new Error('HTTP 500'), { status: 500 }); },
        readFallback: async () => fromState(),
        readPlacesFn: async () => normalizePlacesResponse(FIXTURE.places) });
    await controller.refresh();
    const status = mount.querySelector('[data-cx-status]').textContent;
    assert.match(status, /Could not read consciousness: HTTP 500/);
    assert.doesNotMatch(status, /Earlier values are shown/);
    assert.match(mount.querySelector('[data-cx-wakes]').innerHTML, /Recent wakes could not be read: HTTP 500/);
});

test('a read that never reached Ouroboros says so in owner words; a server answer keeps its own', async (t) => {
    const cleanups = [];
    const { mount } = setup({ after: cleanup => cleanups.push(cleanup) });
    let controller;
    t.after(() => { controller?.destroy(); cleanups.forEach(cleanup => cleanup()); });
    controller = initConsciousnessDashboard({ mount, state: { activePage: 'chat' },
        read: async () => { throw new TypeError('Load failed'); },
        readFallback: async () => { throw new TypeError('Load failed'); },
        readPlacesFn: async () => { throw new TypeError('Load failed'); } });
    await controller.refresh();
    const said = mount.querySelector('[data-cx-status]').textContent;
    assert.match(said, /Could not read consciousness: Couldn't reach Ouroboros\.(?!\.)/, 'one full stop, never two');
    assert.doesNotMatch(said, /Load failed/, "the browser's transport text is never the sentence");
    controller.destroy();
    // The places are read at a wake's door: a read that never reached Ouroboros is said in owner words there too.
    Object.defineProperty(NodeStub.prototype, 'content', { configurable: true, get() { return this; } });
    t.after(() => { delete NodeStub.prototype.content; });
    NodeStub.prototype.getBoundingClientRect = () => ({ top: 0 });
    t.after(() => { delete NodeStub.prototype.getBoundingClientRect; });
    const snapshot = { ...full(), recentWakes: [{ ...wake('214a31b6'), taskId: 'focus-x', cause: 'focus', chatId: 1099511627777, placeLabel: 'Slack' }] };
    controller = initConsciousnessDashboard({ mount, state: { activePage: 'chat' }, read: async () => snapshot,
        readPlacesFn: async () => { throw new TypeError('Load failed'); } });
    await controller.refresh();
    await mount.firstElementChild.fire('click', { target: mount.querySelector('[data-cx-open-room]') });
    const door = mount.querySelector('[data-cx-status]').textContent;
    assert.match(door, /Places could not be read: Couldn(?:'|&#39;)t reach Ouroboros\./);
    assert.doesNotMatch(door, /Load failed/);
});

test('Safety chips name what they checked in sentence case, keeping raw tool ids as they are', () => {
    assert.equal(wakeCheckText({ chip: 'warned', tool: 'place_reply' }), 'Safety Supervisor warned about the reply');
    assert.equal(wakeCheckText({ chip: 'sent_despite', tool: 'place_reply' }),
        'The reply was allowed despite the check. This does not confirm that the action happened.');
    assert.equal(wakeCheckText({ chip: 'held', tool: 'send_user_message' }), 'Safety Supervisor held the message');
    assert.equal(wakeCheckText({ chip: 'sent_despite', tool: 'slack_send' }), 'slack_send was allowed despite the check. This does not confirm that the action happened.');
    assert.equal(wakeCheckText({ chip: 'sent_despite', tool: 'run_command' }), 'run_command was allowed despite the check. This does not confirm that the action happened.');
    assert.equal(wakeCheckText({ chip: 'not_checked', tool: 'update_memory' }), 'Not checked (update_memory)');
    assert.equal(wakeCheckText({ chip: 'not_checked', tool: '' }), 'Not checked');
    assert.equal(wakeCheckText({ chip: 'unknown', tool: 'x' }), '');
});

test('the headline names the switch by meaning: the gloss over the position, the host\'s state line beneath', () => {
    // Owner 15.11 (5A): one switch, named Consciousness, glossed and its positions named by what they mean, in the host's
    // words (consciousness_view): the card adds none of its own.
    const off = normalizeConsciousness({ enabled: false, status: 'disabled', detail: '31 places are heard, not answered.',
        position: 'Only when you write to it', gloss: 'When Ouroboros acts' });
    const html = summaryHtml(off);
    assert.match(html, /dashboard-hero-kicker">Consciousness · when Ouroboros acts</);
    assert.match(html, /consciousness-headline">Only when you write to it</);
    assert.match(html, /consciousness-headline-state">31 places are heard, not answered\.</);
    assert.deepEqual(headlineView(off), { text: '31 places are heard, not answered.', position: 'Only when you write to it', moving: false });
    // A server that names no position keeps the host's line as the headline, with no second line.
    const plain = summaryHtml(normalizeConsciousness({ enabled: true, status: 'sleeping', detail: 'Sleeping until 13:00.' }));
    assert.match(plain, /consciousness-headline">Sleeping until 13:00\.</);
    assert.doesNotMatch(plain, /consciousness-headline-state/);
});

test('already-on consciousness offers Allow Panic resume only when unchosen Panic-stopped tasks wait', () => {
    const waiting = normalizeConsciousness({
        enabled: true, status: 'sleeping', detail: 'Sleeping until 13:00.', panic_choice_available: true,
    });
    assert.equal(waiting.panicChoiceAvailable, true);
    const html = summaryHtml(waiting);
    assert.match(html, /data-cx-act="panic-choice">Allow Panic resume</);
    assert.match(html, /data-cx-act="toggle" data-enabled="1">Turn off</);
    assert.match(summaryHtml(waiting, { toggling: 'read-panic' }), /data-cx-act="panic-choice" disabled>Reading…</);
    assert.match(summaryHtml(waiting, { toggling: 'read-panic' }), /data-cx-act="toggle" data-enabled="1" disabled>Turn off</);

    const off = normalizeConsciousness({
        enabled: false, status: 'disabled', detail: 'Off.', panic_choice_available: true,
    });
    assert.equal(off.panicChoiceAvailable, false);
    assert.doesNotMatch(summaryHtml(off), /data-cx-act="panic-choice"/);
    assert.doesNotMatch(summaryHtml(fromState()), /data-cx-act="panic-choice"/);
});

test('a held own wake is its own block under the headline, its controls those of the page\'s latest state', async () => {
    // The same block as the chip's Shade (consciousness_held_wake.js): its words are this tab's read, its controls the
    // work the page's latest /api/state projects, repainted when that snapshot changes.
    const env = installDom();
    const mount = fakeMount();
    const holder = document.createElement('div');
    mount.regions.set('[data-cx-held]', holder);
    const work = (controls) => ({ work_id: 'e629aa8e', room: 1, episode: { task_id: 'e629aa8e', live: true }, confirmed: true, controls });
    let latest = { works: [work([{ action: 'resume', target: 'e629aa8e' }, { action: 'stop', target: 'e629aa8e', scope: 'cascade' }])] };
    const watchers = new Set();
    const stateSnapshots = { latest: () => latest, gate: async () => null,
        watch: (watcher) => { watchers.add(watcher); return () => watchers.delete(watcher); } };
    const tabs = [];
    const held = normalizeConsciousness({ enabled: true, status: 'wake_paused', position: 'Also on its own and in places',
        live_wake_task_id: 'e629aa8e', live_wake_held: true, detail: 'Its own wake-up is paused: the total budget was spent.',
        detail_note: 'Raising Total budget in Costs alone resumes nothing: raise it, then Resume.',
        live_wake_hold: { cause: 'total_budget', ceiling_usd: null, started_at: new Date(2026, 10, 27, 20, 20, 16).toISOString() } });
    // Its start on the viewer's clock, in the device locale's digits (`20:20` in English).
    const started = new Date(Date.UTC(2026, 10, 27, 20, 20))
        .toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false, timeZone: 'UTC' });
    let snapshot = held;
    const controller = initConsciousnessDashboard({ mount, ws: { send() {}, isConnected: () => true },
        state: { activePage: 'chat' }, stateSnapshots, read: async () => snapshot,
        openDashboardTab: (tab, options) => tabs.push([tab, options?.row || '']) });
    try {
        await controller.refresh();
        const block = holder.querySelector('.cx-held');
        assert.equal(block.hidden, false);
        assert.equal(block.querySelector('.cx-held-name').textContent, `Own time · ${started}`);
        assert.equal(block.querySelector('.cx-held-text').textContent, held.detail);
        const summary = mount.regions.get('[data-cx-summary]').innerHTML;
        assert.doesNotMatch(summary, /total budget|consciousness-headline-(state|note)/, 'the head says the hold no second time');
        assert.match(summary, /consciousness-headline">Also on its own and in places.*data-hue="owner"/);
        const labels = () => block.querySelector('.cx-held-actions').children
            .map((node) => (node.classList.contains('cx-held-door') ? 'door' : node.textContent));
        assert.deepEqual(labels(), ['Costs', 'Resume', 'Stop now', 'door']);
        assert.equal(block.querySelector('.cx-held-costs .ui-door-sign')?.hasAttribute('data-out'), false,
            'on Dashboard, Costs is a page beside this one: its sign is the chevron, drawn after its word');
        // The page's snapshot changes (its Resume or Stop pressed elsewhere): the block follows it, no read of its own.
        latest = { works: [work([])] };
        watchers.forEach((watcher) => watcher());
        assert.deepEqual(labels(), ['Costs', 'door']);
        block.querySelector('.cx-held-actions').children[0].click();
        assert.deepEqual(tabs, [['costs', 'TOTAL_BUDGET']], 'Costs at the total budget\'s row');
        // No held wake: no block, and the head says the state again.
        snapshot = normalizeConsciousness({ enabled: true, status: 'sleeping', position: 'Also on its own and in places',
            detail: 'Sleeping until 13:00.' });
        await controller.refresh();
        assert.equal(block.hidden, true);
        assert.match(mount.regions.get('[data-cx-summary]').innerHTML, /consciousness-headline-state">Sleeping until 13:00\.</);
    } finally {
        controller.destroy();
        restoreDom(env.prior);
    }
    assert.equal(watchers.size, 0, 'its watch ends with the tab');
    assert.equal(holder.children.length, 0);
});

test('the Dashboard block keeps the last confirmed controls, disabled, across a retired read, and follows a newer state', async () => {
    const env = installDom();
    let reword = () => {};
    window.addEventListener = (type, listener) => { if (type === 'ouro:language-changed') reword = listener; };
    const mount = fakeMount();
    const holder = document.createElement('div');
    mount.regions.set('[data-cx-held]', holder);
    const WAKE = 'e629aa8e';
    const work = (controls) => ({ work_id: WAKE, room: 1, episode: { task_id: WAKE, live: true }, confirmed: true, controls });
    const RESUME = { action: 'resume', target: WAKE };
    const STOP = { action: 'stop', target: WAKE, scope: 'cascade' };
    const held = { enabled: true, status: 'wake_paused', position: 'Also on its own and in places', live_wake_task_id: WAKE,
        live_wake_held: true, detail: 'Its own wake-up stopped at its allowance ($2.99).',
        live_wake_hold: { cause: 'allowance', ceiling_usd: 2.99, resume_additional_usd: 7 } };
    const body = (bg, controls) => ({ bg_consciousness_enabled: true, bg_consciousness_state: bg, works: [work(controls)] });
    let latest = body(held, [RESUME, STOP]);
    let gates = 0;
    const watchers = new Set();
    const stateSnapshots = { latest: () => latest, gate: async () => { gates += 1; return null; },
        watch: (watcher) => { watchers.add(watcher); return () => watchers.delete(watcher); } };
    const tell = () => watchers.forEach((watcher) => watcher());
    let reads = 0;
    // Reconciling reads happen only while the panel is shown.
    const controller = initConsciousnessDashboard({ mount, ws: { send() {}, isConnected: () => true },
        state: { activePage: 'dashboard', dashboardActiveSubtab: 'consciousness' }, stateSnapshots,
        read: async () => { reads += 1; return normalizeConsciousness(held); } });
    try {
        await controller.refresh();
        const block = holder.querySelector('.cx-held');
        const controls = () => block.querySelector('.cx-held-actions').children
            .filter((node) => !node.classList.contains('cx-held-door')).map((node) => `${node.textContent}${node.disabled ? ' (disabled)' : ''}`);
        assert.deepEqual(controls(), ['Resume', 'Stop now', 'Costs']);
        assert.equal(gates, 1, 'a block for a new task first asks the page for one fresh state read');
        // A retired or failed read empties the page's snapshot: the last controls stay, disabled, never vanish.
        latest = null;
        tell();
        assert.deepEqual(controls(), ['Resume (disabled)', 'Stop now (disabled)', 'Costs']);
        const advice = block.querySelector('.cx-held-advice');
        const resume = block.querySelector('[data-resume-run]');
        const door = block.querySelector('[data-open-task]');
        const readsAtHold = reads;
        assert.equal(advice.textContent, 'Estimated room on Resume: $7.00');
        door.focus();
        applyPayload({ language: 'fr', english: false, entries: {
            'Estimated room on Resume: {amount}': { text: 'Estimation : {amount}' },
            'code:consciousness.open_main': { text: 'Ouvrir dans Main' },
        } });
        reword();
        assert.equal(advice.textContent, 'Estimation : $7.00');
        assert.ok(advice.hasAttribute('data-i18n-fmt'));
        assert.equal(door.textContent, 'Ouvrir dans Main ↗');
        assert.equal(block.querySelector('[data-open-task]'), door);
        assert.equal(document.activeElement, door);
        assert.equal(block.querySelector('[data-resume-run]'), resume);
        assert.equal(resume.disabled, true);
        assert.deepEqual([reads, gates], [readsAtHold, 1]);
        // A newer body that no longer offers Resume removes it.
        latest = body(held, [STOP]);
        tell();
        assert.deepEqual(controls(), ['Stop now', 'Costs']);
        assert.equal(gates, 1, 'the same task asks for no second read');
        // The same wake resumed elsewhere: the newest state says it runs, its Stop still offered. The block's old reason
        // never stands beside the running work's Stop; the tab reads its own facts again.
        const before = reads;
        latest = body({ ...held, status: 'thinking', live_wake_held: false, detail: 'Wake-up runs.' }, [STOP]);
        tell();
        assert.equal(block.hidden, true);
        reword();
        assert.equal(block.hidden, true, 'a dictionary cannot revive the stale wake');
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.deepEqual([reads, gates], [before + 1, 2], 'the tab re-reads consciousness and asks for the state once');
    } finally {
        controller.destroy();
        restoreDom(env.prior);
        applyPayload({ language: '', english: true, entries: {} });
    }
});

test('a held wake the page\'s older state does not name yet asks for a fresh state at once, only while the panel is shown', async () => {
    const WAKE = 'e629aa8e';
    const STOP = { action: 'stop', target: WAKE, scope: 'cascade' };
    const RESUME = { action: 'resume', target: WAKE };
    const held = { enabled: true, status: 'wake_paused', position: 'Also on its own and in places', live_wake_task_id: WAKE,
        live_wake_held: true, detail: 'Its own wake-up is paused.', live_wake_hold: { cause: 'owner', ceiling_usd: null } };
    const body = (bg, controls) => ({ bg_consciousness_enabled: true, bg_consciousness_state: bg,
        works: [{ work_id: WAKE, room: 1, episode: { task_id: WAKE, live: true }, confirmed: true, controls }] });
    for (const shownTab of [true, false]) {
        const env = installDom();
        const mount = fakeMount();
        const holder = document.createElement('div');
        mount.regions.set('[data-cx-held]', holder);
        // The page's newest state was read before the hold: the wake still runs there.
        let latest = body({ ...held, status: 'thinking', live_wake_held: false, detail: 'Wake-up runs.' }, [STOP]);
        let gates = 0;
        const watchers = new Set();
        const stateSnapshots = { latest: () => latest, gate: async () => { gates += 1; return null; },
            watch: (watcher) => { watchers.add(watcher); return () => watchers.delete(watcher); } };
        let reads = 0;
        const controller = initConsciousnessDashboard({ mount, ws: { send() {}, isConnected: () => true },
            state: shownTab ? { activePage: 'dashboard', dashboardActiveSubtab: 'consciousness' } : { activePage: 'chat' },
            stateSnapshots, read: async () => { reads += 1; return normalizeConsciousness(held); } });
        try {
            await controller.refresh();
            for (let turn = 0; turn < 4; turn += 1) await new Promise((resolve) => setTimeout(resolve, 0));
            const block = holder.querySelector('.cx-held');
            assert.equal(!block || block.hidden, true, 'no controls on a state that does not name the wake held');
            if (!shownTab) {
                assert.deepEqual([gates, reads], [0, 1], 'hidden, the panel reads nothing more');
                continue;
            }
            assert.equal(gates, 1, 'the state is asked at once, not at the next poll');
            // The fresh state lands: the block and its controls appear, with no further read.
            latest = body(held, [RESUME, STOP]);
            watchers.forEach((watcher) => watcher());
            const controls = holder.querySelector('.cx-held-actions').children
                .filter((node) => !node.classList.contains('cx-held-door')).map((node) => `${node.textContent}${node.disabled ? ' (disabled)' : ''}`);
            assert.deepEqual([holder.querySelector('.cx-held').hidden, controls], [false, ['Resume', 'Stop now']]);
            assert.equal(gates, 1);
        } finally {
            controller.destroy();
            restoreDom(env.prior);
        }
    }
});

test('a language change says the headline, coverage and list names again in place: no read, the same controls, rows and Details', async (t) => {
    const cleanups = [];
    const { mount, window, document } = setup({ after: (fn) => cleanups.push(fn) });
    let controller;
    t.after(() => { controller?.destroy(); setMissTransport(() => Promise.resolve(null)); cleanups.forEach((fn) => fn());
        applyPayload({ language: '', english: true, revision: 0, entries: {} }); });
    Object.defineProperty(NodeStub.prototype, 'content', { configurable: true, get() { return this; } });
    t.after(() => { delete NodeStub.prototype.content; });
    NodeStub.prototype.getBoundingClientRect = () => ({ top: 0 });
    t.after(() => { delete NodeStub.prototype.getBoundingClientRect; });
    document.documentElement = new NodeStub('html');
    document.createTreeWalker = () => ({ nextNode: () => null });
    setMissTransport(() => Promise.resolve(null));
    const snapshot = { ...full(), enabled: true, status: 'wake_failed', detail: 'Wake failed (E_DEMO_17); retry 14:27.',
        detailNotice: { code: 'wake_failed', template: 'Wake failed ({reason}); retry {time}.', values: { reason: 'E_DEMO_17', time: '14:27' } },
        coverage: 'Read 37 wakes.', coverageNotice: { code: 'demo', template: 'Read {count} wakes.', values: { count: '37' } },
        spendByCause: [{ cause: 'own', usd: 0.42, unmeteredCalls: 0 }],
        recentWakes: [{ ...wake('214a31b6'), cause: 'own', summary: 'Ports swept; one token to renew.' }] };
    let reads = 0, places = 0;
    controller = initConsciousnessDashboard({ mount, ws: { send() {}, isConnected: () => true }, state: { activePage: 'chat' },
        read: async () => { reads += 1; return snapshot; }, readPlacesFn: async () => { places += 1; return { places: [] }; } });
    await controller.refresh();
    const toggle = mount.querySelector('[data-cx-act="toggle"]');
    const details = mount.querySelector('.consciousness-details');
    details.open = true;
    await mount.firstElementChild.fire('toggle', { target: details });
    const row = mount.querySelector('[data-wake]'), line = row.querySelector('.consciousness-wake-summary');
    const more = row.querySelector('.consciousness-wake-more');
    more.open = true;
    await mount.firstElementChild.fire('toggle', { target: more });
    const heading = mount.querySelector('.consciousness-headline');
    toggle.focus();
    applyPayload({ language: 'ru', english: false, revision: 2, entries: {
        'Wake failed ({reason}); retry {time}.': { text: 'Сбой ({reason}); снова в {time}.' }, 'E_DEMO_17': { text: 'НЕЛЬЗЯ' },
        'Read {count} wakes.': { text: 'Прочитано: {count}.' }, 'code:task.title.own_time': { text: 'Своё время' },
        'code:consciousness.place_wakes': { text: 'Пробуждения в местах' },
        'code:consciousness.switch.off': { text: 'Выключить' },
        'code:consciousness.no_place_wakes': { text: 'В местах пробуждений нет.' } } });
    window.dispatchEvent({ type: 'ouro:language-changed' });
    const summary = mount.querySelector('[data-cx-summary]').textContent;
    assert.ok(summary.includes('Сбой (E_DEMO_17); снова в 14:27') && !summary.includes('НЕЛЬЗЯ'), 'template translated, values as written');
    assert.match(mount.querySelector('[data-cx-wakes]').textContent, /Прочитано: 37\./);
    const placesGroup = mount.querySelector('[data-cx-wake-group="places"]');
    assert.equal(placesGroup.getAttribute('aria-label'), 'Пробуждения в местах');
    assert.match(placesGroup.textContent, /В местах пробуждений нет\./);
    assert.ok(mount.querySelector('[data-cx-act="toggle"]') === toggle, 'the switch is the same node');
    assert.ok(mount.querySelector('.consciousness-details') === details);
    assert.equal(details.open, true);
    assert.ok(document.activeElement === toggle, 'the focused control stays focused');
    assert.equal(toggle.textContent, 'Выключить', 'the original switch gets the new words');
    assert.ok(mount.querySelector('.consciousness-headline') === heading, 'a neighboring unchanged paragraph stays mounted');
    assert.ok(row.querySelector('.consciousness-wake-more') === more);
    assert.equal(more.open, true);
    assert.ok(mount.querySelector('[data-wake]') === row);
    assert.ok(row.querySelector('.consciousness-wake-summary') === line, 'the host\'s own line is not drawn again');
    assert.deepEqual([reads, places], [1, 0], 'no read');
    controller.destroy();
    assert.deepEqual(window.events.get('ouro:language-changed'), [], 'the tab owns the listener');
});

// A tab mounted on the bookkeeping DOM for a language change, its words in text nodes (`orderedText`). The overlay's
// automatic walk finds nothing here, so new words come from the tab's producers; `sent` collects the translation misses.
async function languageTab(t, options) {
    orderedText(t);
    const cleanups = [];
    const env = setup({ after: (fn) => cleanups.push(fn) });
    const sent = [];
    let controller;
    t.after(() => { controller?.destroy(); setMissTransport(() => Promise.resolve(null)); cleanups.forEach((fn) => fn());
        applyPayload({ language: '', english: true, revision: 0, entries: {} }); });
    Object.defineProperty(NodeStub.prototype, 'content', { configurable: true, get() { return this; } });
    t.after(() => { delete NodeStub.prototype.content; });
    NodeStub.prototype.getBoundingClientRect = () => ({ top: 0 });
    t.after(() => { delete NodeStub.prototype.getBoundingClientRect; });
    env.document.documentElement = new NodeStub('html');
    env.document.createTreeWalker = () => ({ nextNode: () => null });
    setMissTransport((payload) => { sent.push(...payload.items); return Promise.resolve(null); });
    controller = initConsciousnessDashboard({ mount: env.mount, state: { activePage: 'chat' },
        readPlacesFn: async () => ({ places: [] }), ...options });
    await controller.refresh();
    const speak = (revision, entries, language = revision ? 'ru' : '') => {
        applyPayload({ language, english: !revision, revision,
            entries: Object.fromEntries(Object.entries(entries).map(([key, text]) => [key, { text }])) });
        env.window.dispatchEvent({ type: 'ouro:language-changed' });
    };
    return { ...env, controller, speak, sent, keys: () => [...sent.map((item) => item.key), ...pendingMisses()] };
}

test('Resume repaints the held wake advice in the current language before its read returns', async (t) => {
    const taskId = 'held-language', key = 'Estimated room on Resume: {additional} from the allowance, {available} available now because the total budget has less left';
    const snapshot = normalizeConsciousness({ enabled: true, status: 'wake_paused', live_wake_task_id: taskId,
        live_wake_held: true, live_wake_hold: { cause: 'allowance', resume_additional_usd: 7.25, resume_available_usd: 3.5 } });
    const latest = { works: [{ work_id: taskId, room: 1, episode: { task_id: taskId, live: true }, confirmed: true,
        controls: [{ action: 'resume', target: taskId }] }] };
    let reads = 0, resolveRead;
    const reply = new Promise((resolve) => { resolveRead = resolve; });
    const { mount, routes, calls, speak, sent, keys } = await languageTab(t, { ws: { send() {}, isConnected: () => true },
        stateSnapshots: { latest: () => latest }, read: () => ++reads === 1 ? Promise.resolve(snapshot) : reply });
    const advice = mount.querySelector('.cx-held-advice');
    const resume = mount.querySelector('.cx-held-actions').children.find((node) => node.dataset.resumeRun);
    const path = `/api/tasks/${taskId}/resume`;
    routes.set(path, { ok: true, status: 200, json: async () => ({ ok: true }) });
    const overlay = createTranslator();
    const isAdvice = (key) => /Estimated room on Resume|Оценка:|Geschätzt:/.test(key);
    const see = (text) => {
        const leaf = advice.firstChild;
        // The text double exposes `data`; the browser's overlay reads the same value through `nodeValue`.
        Object.defineProperty(leaf, 'nodeValue', { configurable: true, get: () => leaf.data, set: (value) => { leaf.data = value; } });
        overlay.applyTo(leaf);
        assert.ok(mount.querySelector('.cx-held-advice') === advice);
        assert.equal(advice.textContent, text);
    };
    try {
        speak(1, { [key]: 'Оценка: сейчас {available} из {additional}' });
        assert.equal(reads, 1, 'changing language reads nothing');
        assert.equal(advice.textContent, 'Оценка: сейчас $3.50 из $7.25');
        assert.equal(resume.disabled, false);
        resume.dispatchEvent({ type: 'click', target: resume, stopPropagation() {} });
        assert.equal(resume.disabled, true, 'the press repaints before the read returns');
        see('Оценка: сейчас $3.50 из $7.25');
        await new Promise((resolve) => setImmediate(resolve));
        assert.deepEqual([calls.filter((url) => url === path).length, reads], [1, 2], 'one Resume, with its second read still pending');
        assert.deepEqual(keys().filter(isAdvice), [], 'the translated advice never becomes a key');

        speak(2, {}, 'de');
        see('Estimated room on Resume: $7.25 from the allowance, $3.50 available now because the total budget has less left');
        await flushMisses();
        assert.deepEqual(sent.filter(({ key }) => isAdvice(key)).map(({ key, context }) => [key, context.source, context.params]),
            [[key, key, ['additional', 'available']]], 'only the English advice template and its parameter names are reported');
        speak(3, { [key]: 'Geschätzt: {additional}; verfügbar: {available}' }, 'de');
        see('Geschätzt: $7.25; verfügbar: $3.50');
        assert.deepEqual(keys().filter(isAdvice), [key]);
    } finally {
        resolveRead(snapshot);
        await new Promise((resolve) => setImmediate(resolve));
    }
});

test('the held wake\'s task door moves with its body to Settings and says that list\'s scoped label before the read answers', async (t) => {
    const snapshot = normalizeConsciousness({ enabled: true, status: 'wake_paused', live_wake_task_id: 'held-moving',
        live_wake_held: true, live_wake_hold: { cause: 'owner' } });
    const state = { activePage: 'dashboard', dashboardActiveSubtab: 'consciousness' };
    const level = new NodeStub('section');
    level.className = 'settings-live-page';  // the class of Settings' own host (settings.js `liveLevel`)
    let reads = 0, out = null, answer;  // `out`: the read the move starts, answered when the test says
    const { mount, speak } = await languageTab(t, { state,
        read: () => { reads += 1; return out ?? Promise.resolve(snapshot); } });
    mount.className = 'dashboard-panel';
    hostLivePage('consciousness', level);
    // The one body stands under whichever list shows it: look where it is.
    const door = () => [mount, level].map((host) => host.querySelector('.cx-held-door')).find(Boolean).querySelector('[data-open-task]');
    speak(1, { [`Open in Main ↗${SCOPE_SEPARATOR}.dashboard-panel`]: 'Ici ↗',
        [`Open in Main ↗${SCOPE_SEPARATOR}.settings-live-page`]: 'Là ↗' }, 'fr');
    const first = door();
    assert.equal(first.textContent, 'Ici ↗', 'said under the Dashboard');
    out = new Promise((resolve) => { answer = resolve; });
    try {
        const before = reads;
        Object.assign(state, { activePage: 'settings', settingsPath: 'consciousness' });
        settingsShows('consciousness', 'opened');
        await new Promise((resolve) => setImmediate(resolve));
        assert.equal(reads, before + 1, 'its read is out');
        assert.ok(door() === first && level.contains(first), 'the same door, in the hosted body');
        assert.equal(first.textContent, 'Là ↗', 'said in the new list\'s scope while the read is still out');
        answer(snapshot);
        await new Promise((resolve) => setImmediate(resolve));
        assert.ok(door() === first && first.textContent === 'Là ↗', 'and after the answer');
    } finally {
        answer(snapshot);
        await new Promise((resolve) => setImmediate(resolve));
    }
});

test('the Dashboard headline keeps a selected literal reason when the wording changes', async (t) => {
    const reason = 'E_DEMO "paper" & <literal>', key = 'Wake failed ({reason}); retry later.', picked = 'pape';
    let snapshot = { ...full(), status: 'wake_failed', detailNotice: { template: key, values: { reason } } };
    let reads = 0;
    const { mount, document, controller, speak, keys } = await languageTab(t,
        { read: async () => { reads += 1; return snapshot; } });
    for (const withPosition of [true, false]) {
        snapshot = { ...snapshot, position: withPosition ? 'Also on its own' : '' };
        await controller.refresh();
        const at = withPosition ? '.consciousness-headline-state' : '.consciousness-headline';
        const paragraph = mount.querySelector(at), leaf = paragraph.firstChild;
        const from = leaf.data.indexOf(picked), to = from + picked.length;
        const selection = { rangeCount: 1, anchorNode: leaf, anchorOffset: to, focusNode: leaf, focusOffset: from,
            setBaseAndExtent(anchorNode, anchorOffset, focusNode, focusOffset) {
                Object.assign(selection, { anchorNode, anchorOffset, focusNode, focusOffset });
            } };
        document.getSelection = () => selection;
        speak(12, { [key]: 'Сбой из-за {reason}; попробуем позже.', [reason]: 'НЕЛЬЗЯ' });
        assert.ok(mount.querySelector(at) === paragraph && paragraph.firstChild === leaf, 'paragraph and Text survive');
        assert.equal(leaf.data, `Сбой из-за ${reason}; попробуем позже.`);
        assert.deepEqual([selection.anchorNode === leaf, selection.focusNode === leaf,
            selection.anchorOffset > selection.focusOffset, leaf.data.slice(selection.focusOffset, selection.anchorOffset)],
        [true, true, true, picked]);
        speak(0, {});
    }
    assert.equal(reads, 3, 'changing the dictionary does not read again');
    assert.ok(!keys().some((key) => key.includes(reason)), 'only the template is offered for translation');
});

test('a language change says populated wake rows again in place, from the facts each row shows', async (t) => {
    // A place whose name reads like host words keeps its name: a row's words are the host's by its cause.
    const place = { ...wake('w-focus-bot'), chatId: 1099511627777, placeLabel: 'Own time' };
    let next = { ...full(), recentWakes: [wake('214a31b6'), wake('w-summary'), place] };
    let reads = 0;
    const markdown = { mount: (node, text) => { node.innerHTML = `<p>${text}</p>`; }, enhance() {}, destroy() {} };
    const { mount, document, controller, speak, keys } = await languageTab(t, { markdown,
        read: async () => { reads += 1; return next; } });
    const row = (id) => mount.querySelector(`[data-wake="${id}"]`);
    const [closed, open, focus] = ['214a31b6', 'w-summary', 'w-focus-bot'].map(row);
    const more = open.querySelector('.consciousness-wake-more');
    more.open = true;
    await mount.firstElementChild.fire('toggle', { target: more });
    const label = more.querySelector('summary'), note = open.querySelector('.consciousness-wake-note');
    const line = open.querySelector('.consciousness-wake-summary');
    label.focus();
    // A newer read changes the open row's facts: its reader keeps reading the ones shown until the row is closed.
    next = { ...next, recentWakes: [wake('214a31b6'), { ...wake('w-summary'), toolCalls: 20, rounds: 12 }, place] };
    await controller.refresh();
    speak(5, {
        'code:task.title.own_time': 'Своё время', 'code:task.headline.quiet': 'Готово · без сообщения',
        'code:consciousness.details': 'Подробности', 'code:consciousness.own_note': 'Её заметка',
        '{n} tool calls': '{n} вызовов', '{n} rounds': '{n} раундов', '{n} min': '{n} мин', 'as {label}': 'как {label}',
        'Safety Supervisor checked {tool}': 'Надзор проверил {tool}', 'code:consciousness.cost_unknown': 'Цена неизвестна',
        'code:consciousness.open_room': 'Открыть разговор', 'code:consciousness.open_main': 'Открыть в Main',
        'Own time': 'НЕЛЬЗЯ', 'Ouroboros bot': 'НЕЛЬЗЯ', [wake('w-summary').summary]: 'НЕЛЬЗЯ',
    });
    const facts = (node) => node.querySelectorAll('.consciousness-wake-facts').map((part) => part.textContent);
    assert.equal(label.textContent, 'Подробности', 'the open row\'s fold label is said in the new words');
    assert.ok(facts(open).includes('16 вызовов · 9 раундов'), 'the facts the open row shows, in the new words');
    assert.ok(facts(open).includes('Надзор проверил run_command'), 'a raw tool id stays as written');
    assert.ok([closed, open, focus].every((node) => row(node.dataset.wake) === node), 'the same rows');
    assert.ok(open.querySelector('.consciousness-wake-more') === more);
    assert.equal(more.open, true);
    assert.ok(more.querySelector('summary') === label);
    assert.ok(document.activeElement === label, 'the focused label stays focused');
    assert.ok(open.querySelector('.consciousness-wake-note') === note);
    assert.ok(note.querySelector('p'), 'the note stays shown as Markdown');
    assert.ok(open.querySelector('.consciousness-wake-summary') === line);
    assert.equal(line.textContent, wake('w-summary').summary, 'authored words as written');
    const head = closed.querySelector('.consciousness-wake-head').textContent;
    assert.ok(['Своё время', 'Готово · без сообщения', '5 мин'].every((words) => head.includes(words)), head);
    assert.equal(closed.querySelector('summary').textContent, 'Подробности');
    assert.ok(facts(closed).includes('Цена неизвестна'));
    assert.equal(closed.querySelector('.consciousness-wake-note-label').textContent, 'Её заметка');
    assert.equal(closed.querySelector('[data-open-task]').textContent, 'Открыть в Main ↗');
    assert.equal(focus.querySelector('.consciousness-wake-where').textContent, 'Own time', 'a place keeps its name');
    assert.ok(focus.querySelector('.consciousness-wake-head').textContent.includes('как '));
    assert.equal(focus.querySelector('[data-cx-open-room]').textContent, 'Открыть разговор ↗');
    assert.equal(reads, 2, 'a language change reads nothing');
    // An identical read after the dictionary changed leaves rows said in the new words alone.
    const [said, saidLabel] = [closed.querySelector('.consciousness-wake-head'), closed.querySelector('summary')];
    await controller.refresh();
    assert.ok(closed.querySelector('.consciousness-wake-head') === said);
    assert.ok(closed.querySelector('summary') === saidLabel);
    // Closed, the row takes in the newer read, in the new words.
    more.open = false;
    await mount.firstElementChild.fire('toggle', { target: more });
    assert.match(row('w-summary').textContent, /20 вызовов · 12 раундов/);
    // The overlay never walks a row; neither an authored name nor a filled sentence is offered for translation.
    assert.equal(closed.hasAttribute('data-i18n-skip'), true);
    assert.ok(!keys().some((key) => /НЕЛЬЗЯ|Ouroboros bot|run_command|\d+ (?:tool calls|rounds|вызовов)/.test(key)
        || key === 'Own time' || key.includes(wake('w-summary').summary)), keys().join('\n'));
});

test('a refused full read with a standing state says its sentences again on a language change, the reason as written', async (t) => {
    let fail = true, reads = 0;
    const { mount, controller, speak, keys } = await languageTab(t, { readFallback: async () => fromState(),
        read: async () => { reads += 1; if (fail) throw Object.assign(new Error('HTTP 500'), { status: 500 }); return full(); } });
    const status = mount.querySelector('[data-cx-status]');
    const notice = () => mount.querySelector('[data-cx-wake-notice]').textContent.trim();
    assert.equal(status.textContent, 'Could not read consciousness: HTTP 500.');
    assert.equal(notice(), 'Recent wakes could not be read: HTTP 500');
    speak(7, {
        'Could not read consciousness: {reason}': 'Сознание не прочитано: {reason}',
        'Could not read consciousness: {reason} Earlier values are shown.': 'Сознание не прочитано: {reason} Показаны прежние значения.',
        'Recent wakes could not be read: {error}': 'Недавние пробуждения не прочитаны: {error}',
        'HTTP 500': 'НЕЛЬЗЯ', 'HTTP 500.': 'НЕЛЬЗЯ',
    });
    assert.equal(status.textContent, 'Сознание не прочитано: HTTP 500.', 'the template in the new words, the reason as written');
    assert.equal(notice(), 'Недавние пробуждения не прочитаны: HTTP 500');
    assert.equal(status.dataset.i18nFmt, 'Could not read consciousness: {reason}', 'the overlay leaves the sentence to its producer');
    assert.equal(reads, 1, 'a language change reads nothing');
    // A good read clears the sentence; a later failure keeps that read's rows and scope and says they are earlier.
    fail = false;
    await controller.refresh();
    assert.equal(status.textContent, '');
    assert.equal(status.dataset.i18nFmt, undefined, '"Reading…" and the empty line are the overlay\'s again');
    const rows = mount.querySelectorAll('[data-wake]').length;
    fail = true;
    await controller.refresh();
    assert.equal(status.textContent, 'Сознание не прочитано: HTTP 500. Показаны прежние значения.');
    assert.equal(mount.querySelectorAll('[data-wake]').length, rows);
    assert.equal(notice(), '');
    assert.equal(mount.querySelector('[data-cx-wake-coverage]').textContent.trim(), full().coverage);
    speak(0, {});
    assert.equal(status.textContent, 'Could not read consciousness: HTTP 500. Earlier values are shown.');
    assert.ok(!keys().some((key) => key.includes('HTTP 500') || key.includes('НЕЛЬЗЯ')), keys().join('\n'));
});

test('the open spending Details say the host\'s causes again in place; a place keeps its name, by its cause', async (t) => {
    const snapshot = { ...full(), spendByCause: [{ cause: 'own', label: 'own thoughts', usd: 0.62, unmeteredCalls: 0 },
        { cause: 'place:own-time', label: 'Own time', usd: 0.88, unmeteredCalls: 0 },
        { cause: 'started', label: 'started work', usd: 0.48, unmeteredCalls: 3 }] };
    const { mount, document, controller, speak } = await languageTab(t, { read: async () => snapshot });
    const details = mount.querySelector('.consciousness-details');
    details.open = true;
    await mount.firstElementChild.fire('toggle', { target: details });
    const label = details.querySelector('summary');
    label.focus();
    const causes = details.querySelectorAll('dt'), [unpriced, names] = details.querySelectorAll('.consciousness-foot');
    speak(9, { 'code:task.title.own_time': 'Своё время', 'code:consciousness.started_work': 'Начатая работа',
        'code:consciousness.unpriced': 'У части вызовов нет цены', 'Own time': 'НЕЛЬЗЯ' });
    assert.deepEqual(details.querySelectorAll('dt').map((node) => node.textContent), ['Своё время', 'Own time', 'Начатая работа']);
    assert.equal(unpriced.textContent, 'У части вызовов нет цены.');
    assert.equal(names.textContent, 'Release notes draft (Slack · Acme)', 'task names as written');
    assert.ok(mount.querySelector('.consciousness-details') === details);
    assert.equal(details.open, true);
    const same = (now, was) => now.length === was.length && now.every((node, at) => node === was[at]);
    assert.ok(same(details.querySelectorAll('dt'), causes), 'the same terms');
    assert.ok(same(details.querySelectorAll('.consciousness-foot'), [unpriced, names]));
    assert.ok(details.querySelector('summary') === label);
    assert.equal(label.textContent, 'Details', 'the fold\'s label is the overlay\'s');
    assert.ok(document.activeElement === label);
    await controller.refresh();
    assert.ok(mount.querySelector('.consciousness-details') === details, 'an identical read keeps the Details as said');
    assert.ok(same(details.querySelectorAll('dt'), causes));
    assert.deepEqual(causes.map((node) => node.hasAttribute('data-i18n-skip')), [true, false, true]);
    assert.equal(causes[1].hasAttribute('data-i18n-authored'), true);
    assert.equal(unpriced.hasAttribute('data-i18n-skip'), true);
});

test('a language change says an open focus wake\'s head again around its place and sender: the same nodes, whichever side the name stands', async (t) => {
    const focus = { ...wake('w-focus-bot'), chatId: 1099511627777, phase: 'working' };
    const { mount, document, speak, keys } = await languageTab(t, { read: async () => ({ ...full(), recentWakes: [focus] }) });
    const row = mount.querySelector('[data-wake="w-focus-bot"]'), head = row.querySelector('.consciousness-wake-head');
    const more = row.querySelector('.consciousness-wake-more');
    more.open = true;
    await mount.firstElementChild.fire('toggle', { target: more });
    const door = more.querySelector('[data-cx-open-room]');
    door.focus();
    const nodes = [...head.childNodes], [where, , name] = nodes;
    // A text node written again loses a selection in it, even with the same words: the place's, the sender's and each
    // run of words between the parts count their writes.
    const writes = [where.firstChild, name.firstChild, ...nodes.filter((node) => node.nodeType === 3)].map((text) => {
        let data = text.data;
        const count = { n: 0 };
        Object.defineProperty(text, 'data', { configurable: true, get: () => data, set: (value) => { count.n += 1; data = value; } });
        return count;
    });
    const said = () => [...head.childNodes].map((node) => node.textContent);
    const dot = '\u00a0· ', english = ['mail', `${dot}as `, 'Ouroboros bot', `${dot}Working`, '', `${dot}5 min`];
    assert.deepEqual(said(), english);
    const kept = (counts) => {
        assert.ok(row.querySelector('.consciousness-wake-head') === head, 'the same head');
        assert.ok(head.childNodes.length === nodes.length && nodes.every((node, at) => head.childNodes[at] === node),
            'the place, the sender, the mark and the words between them keep their nodes');
        assert.deepEqual(writes.map((count) => count.n), counts, 'writes: place, sender, then each run of words');
        assert.ok(row.querySelector('.consciousness-wake-more') === more && more.open, 'the same fold, open');
        assert.ok(document.activeElement === door, 'the focused door stays focused');
    };
    const ru = { 'code:task.headline.working': 'Работает', '{n} min': '{n} мин',
        'code:consciousness.open_room': 'Открыть разговор', mail: 'НЕЛЬЗЯ', 'Ouroboros bot': 'НЕЛЬЗЯ' };
    speak(5, { ...ru, 'as {label}': 'как {label}' });
    kept([0, 0, 1, 1, 1]);
    assert.deepEqual(said(), ['mail', `${dot}как `, 'Ouroboros bot', `${dot}Работает`, '', `${dot}5 мин`]);
    assert.equal(door.textContent, 'Открыть разговор ↗');
    // A template that puts the name first: the words on both sides of it change, the duration's stay unwritten.
    speak(6, { ...ru, 'as {label}': '{label} пишет' });
    kept([0, 0, 2, 2, 1]);
    assert.deepEqual(said(), ['mail', dot, 'Ouroboros bot', ` пишет${dot}Работает`, '', `${dot}5 мин`]);
    speak(0, {});
    kept([0, 0, 3, 3, 2]);
    assert.deepEqual(said(), english);
    assert.ok(!keys().some((key) => key === 'mail' || key.includes('Ouroboros bot') || key.includes('НЕЛЬЗЯ')), keys().join('\n'));
});

test('a language change that leaves the fallback sentences as they were writes neither again', async (t) => {
    const { mount, speak } = await languageTab(t, { readFallback: async () => fromState(),
        read: async () => { throw Object.assign(new Error('HTTP 500'), { status: 500 }); } });
    const status = mount.querySelector('[data-cx-status]'), notice = mount.querySelector('[data-cx-wake-notice]');
    const sentence = notice.firstElementChild, words = sentence.firstChild, said = status.firstChild;
    assert.equal(status.textContent, 'Could not read consciousness: HTTP 500.');
    let writes = 0;
    const { get, set } = Object.getOwnPropertyDescriptor(NodeStub.prototype, 'textContent');
    Object.defineProperty(status, 'textContent', { configurable: true, get, set(text) { writes += 1; set.call(this, text); } });
    // The same language again, then a dictionary that does not name either sentence.
    for (const [revision, entries] of [[0, {}], [3, { 'code:consciousness.details': 'Подробности' }]]) {
        speak(revision, entries);
        assert.equal(writes, 0, 'a sentence the status already says is not written again');
        assert.ok(status.firstChild === said, 'the status keeps its text node');
        assert.equal(status.textContent, 'Could not read consciousness: HTTP 500.');
        assert.ok(notice.firstElementChild === sentence, 'the notice stays mounted');
        assert.ok(sentence.firstChild === words, 'the notice keeps its text node');
        assert.equal(words.data, 'Recent wakes could not be read: HTTP 500');
    }
    speak(4, { 'Could not read consciousness: {reason}': 'Сознание не прочитано: {reason}' });
    assert.equal(status.textContent, 'Сознание не прочитано: HTTP 500.');
    assert.equal(writes, 1, 'a sentence that changed is written once');
});
