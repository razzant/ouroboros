// v6.90.3 dialog-class migration (owner decision Б2-2): pure decision helpers
// behind the openConfirmDialog sites, node-tested with injected dialogs. The
// class-wide ban on native prompt/confirm/alert lives in the python static
// test (tests/test_web_dialogs_static.py) so quick CI enforces it.

import assert from 'node:assert/strict';
import test from 'node:test';

import { promptCampaignObjective } from '../modules/evolution.js';
import { sendPanic } from '../modules/chat_activity.js';
import { openConfirmDialog } from '../modules/confirm_dialog.js';
import { chooseAndSendReview } from '../modules/review_command.js';
import { currentPayload } from '../modules/i18n.js';
import { ENGLISH, RUSSIAN, overlaid, speak } from './helpers/overlay_page.js';
import { shouldPollStatus } from '../modules/claudexor_status_store.js';
import {
    JOB_POLL_GIVE_UP_FAILURES,
    JOB_POLL_MAX_DELAY_MS,
    nextJobPollDelay,
} from '../modules/harness_login_cards.js';
import { ALLOW_EMPTY_REVIEW_POOL, availableSubagentsSavePayload } from '../modules/subagents_settings.js';
import { setup } from './dashboard_dom_fixture.js';

// ---------------------------------------------------------------------------
// evolution: campaign objective (cancel = do NOT start, owner-approved Б1-8).
// ---------------------------------------------------------------------------

test('promptCampaignObjective: cancel starts nothing, confirmed-empty starts the default objective', async () => {
    // The old `window.prompt(...) || ''` flow started a PAID campaign even on
    // Cancel (null coerced to ''). Cancel is now a real decision.
    const cancelled = await promptCampaignObjective({
        dialogImpl: async () => ({ confirmed: false, value: 'ignored' }),
    });
    assert.deepEqual(cancelled, { confirmed: false, objective: '', entered: '' });

    // Confirmed-empty preserves the contract: /evolve on with no text lets the
    // backend pick its default autonomous objective.
    const empty = await promptCampaignObjective({
        dialogImpl: async () => ({ confirmed: true, value: '   ' }),
    });
    assert.deepEqual(empty, { confirmed: true, objective: '', entered: '   ' });

    const typed = await promptCampaignObjective({
        dialogImpl: async () => ({ confirmed: true, value: '  improve review latency  ' }),
    });
    assert.deepEqual(typed, { confirmed: true, objective: 'improve review latency', entered: '  improve review latency  ' });

    // A dialog that never resolves a shape (glitch) reads as cancel, not start.
    const glitch = await promptCampaignObjective({ dialogImpl: async () => undefined });
    assert.deepEqual(glitch, { confirmed: false, objective: '', entered: '' });

    // A running campaign is asked for a new objective in place; its words say an empty one keeps the current one.
    const asked = [];
    const said = [];
    for (const waits of [false, true]) await promptCampaignObjective({ paused: true, waits, dialogImpl: async ({ body }) => { said.push(body); } });
    assert.deepEqual(said, ['The paused campaign continues with this objective. Leave it empty to keep the current one.',
        'The paused campaign continues with this objective. Leave it empty to keep the current one. Its next cycle waits for a restart of Ouroboros.']);
    const retarget = await promptCampaignObjective({ running: true,
        dialogImpl: async (options) => { asked.push(options); return { confirmed: true, value: ' faster history ' }; } });
    assert.deepEqual(retarget, { confirmed: true, objective: 'faster history', entered: ' faster history ' });
    assert.deepEqual([asked[0].title, asked[0].confirmLabel, asked[0].input], ['New campaign objective', 'Set objective', true]);
    assert.match(asked[0].body, /continues with this objective\. Leave it empty to keep the current one\.$/);
});

// ---------------------------------------------------------------------------
// Panic is immediate; ordinary confirmations keep their own tests below.
// ---------------------------------------------------------------------------

test('/panic sends once without a confirmation and then stops page work', () => {
    const order = [];
    const prior = Object.getOwnPropertyDescriptor(globalThis, 'dispatchEvent');
    globalThis.dispatchEvent = (event) => { order.push(`event:${event.type}`); return true; };
    try {
        sendPanic({ ws: { send: (msg) => order.push(msg) },
            openConfirmDialog: () => { throw Error('Panic must not ask'); } });
    } finally {
        if (prior) Object.defineProperty(globalThis, 'dispatchEvent', prior);
        else delete globalThis.dispatchEvent;
    }
    assert.deepEqual(order, [{ type: 'command', cmd: '/panic' }, 'event:ouro:panic']);
});

// ---------------------------------------------------------------------------
// chat: /review names its executor (decision 3A): one enabled catalog row, else Main.
// ---------------------------------------------------------------------------

const REVIEW_ROSTER = { enabled: true, items: [
    { subagent_id: 'sol', name: 'stale label', effort: 'high', processing_preference: 'fast', route: { kind: 'api_model', target_id: 'openai/gpt-5.6-sol' } },
    { subagent_id: 'off', enabled: false, route: { kind: 'agent_session', target_id: 'claude=claude-fable-5-1' } },
    { subagent_id: 'r1', effort: 'xhigh', processing_preference: 'fast', route: { kind: 'agent_session', target_id: 'codex=gpt-6-astra' } },
    { subagent_id: 'r2', effort: 'xhigh', processing_preference: 'fast', route: { kind: 'agent_session', target_id: 'codex=gpt-6-astra' } },
] };
const REVIEW_SETTINGS = { OUROBOROS_SUBAGENTS: JSON.stringify(REVIEW_ROSTER) };
const REVIEW_CHOICES = [
    { value: '', label: 'Main model (default)' },
    { value: 'sol', label: 'Subagent 1 — openai/gpt-5.6-sol/high/fast' },
    { value: 'r1', label: 'Subagent 3 — codex=gpt-6-astra/xhigh/fast~r1' },
    { value: 'r2', label: 'Subagent 4 — codex=gpt-6-astra/xhigh/fast~r2' },
];
const UNREAD_CATALOG = 'could not be read, so only Main is available';

test('/review labels each enabled row the way Settings and the model name it, and sends the stored id', async () => {
    const sent = [];
    const seen = [];
    const fired = await chooseAndSendReview({
        openConfirmDialog: async (options) => { seen.push(options); return { confirmed: true, value: 'r2' }; },
        ws: { send: (msg) => sent.push(msg) },
        readSettings: async () => REVIEW_SETTINGS,
    });
    assert.equal(fired, true);
    assert.deepEqual(sent, [{ type: 'command', cmd: '/review r2', ui_control: { name: 'deep_review' } }]);
    assert.equal(seen[0].input, true);
    assert.equal(seen[0].body, 'Who reviews the whole system?');
    // The ordinal is the card's ("Subagent N" counts switched-off rows too); twins
    // carry the roster's ~<stored id>; a stale `name` never labels a row.
    assert.deepEqual(seen[0].choices, REVIEW_CHOICES);
});

test('/review tells an unreadable catalog apart from an empty one; Main stays offered either way', async () => {
    const realFetch = globalThis.fetch;
    const open = async (readSettings) => {
        const seen = [];
        await chooseAndSendReview({
            ws: { send() {} }, readSettings,
            openConfirmDialog: async (options) => { seen.push(options); return false; },
        });
        return seen[0];
    };
    try {
        // The last two run the handler's real reader (no injected readSettings).
        for (const [why, readSettings, fetchImpl] of [
            ['a thrown read', async () => { throw new Error('offline'); }],
            ['an unparseable catalog', async () => ({ OUROBOROS_SUBAGENTS: '{"items": [' })],
            ['a catalog without rows', async () => ({ OUROBOROS_SUBAGENTS: { enabled: true } })],
            ['a refused /api/settings', undefined, async () => ({ ok: false, status: 503, json: async () => ({ error: 'down' }) })],
            ['a failed fetch', undefined, async () => { throw new TypeError('Failed to fetch'); }],
        ]) {
            globalThis.fetch = fetchImpl || realFetch;
            const dialog = await open(readSettings);
            assert.deepEqual(dialog.choices, [{ value: '', label: 'Main model (default)' }], why);
            assert.match(dialog.body, new RegExp(UNREAD_CATALOG), why);
        }
        for (const settings of [{}, { OUROBOROS_SUBAGENTS: '' }, { OUROBOROS_SUBAGENTS: { enabled: true, items: [] } }]) {
            const dialog = await open(async () => settings);
            assert.deepEqual(dialog.choices, [{ value: '', label: 'Main model (default)' }]);
            assert.equal(dialog.body, 'Who reviews the whole system?');
        }
        globalThis.fetch = async (url) => ({ ok: url === '/api/settings', status: 200, json: async () => REVIEW_SETTINGS });
        assert.deepEqual((await open(undefined)).choices, REVIEW_CHOICES);
    } finally {
        globalThis.fetch = realFetch;
    }
});

test('/review default sends the bare command (Main); cancel sends nothing', async () => {
    const sent = [];
    const ws = { send: (msg) => sent.push(msg) };
    const readSettings = async () => ({ OUROBOROS_SUBAGENTS: REVIEW_ROSTER });
    assert.equal(await chooseAndSendReview({
        ws, readSettings, openConfirmDialog: async () => ({ confirmed: true, value: '' }),
    }), true);
    assert.deepEqual(sent, [{ type: 'command', cmd: '/review', ui_control: { name: 'deep_review' } }]);
    for (const resolution of [false, null, { confirmed: false, value: 'sol' }]) {
        assert.equal(await chooseAndSendReview({ ws, readSettings, openConfirmDialog: async () => resolution }), false);
    }
    assert.equal(sent.length, 1);
});

// The settings are read before the question. Enter in its list of reviewers confirms, so over a field of the page typed in
// meanwhile it opens on Cancel; with nothing new it opens on the list, as ever.
test('/review whose settings are read late leaves a newer question on screen and takes no key meant for a field', async (t) => {
    const { document } = setup(t);
    const sent = [], shown = () => document.body.querySelector('[role="dialog"]');
    const cancel = () => shown().parentElement.fire('click', { target: shown().querySelector('[data-confirm-cancel]') });
    const late = async (begin) => {
        let read;
        const review = chooseAndSendReview({ openConfirmDialog, ws: { send: (msg) => sent.push(msg) },
            readSettings: () => new Promise((resolve) => { read = resolve; }) });
        begin();
        read(REVIEW_SETTINGS);
        await new Promise((resolve) => setImmediate(resolve));
        return { review };
    };
    let newer, question;
    const passed = await late(() => { newer = openConfirmDialog({ title: 'Delete the note?' }); question = shown(); });
    assert.deepEqual([await passed.review, shown() === question], [false, true]);
    await cancel();
    assert.equal(await newer, false);
    for (const [begin, first] of [
        [() => {}, '[data-confirm-input]'],
        [() => document.body.appendChild(document.createElement('textarea')).focus(), '[data-confirm-cancel]'],
    ]) {
        const asked = await late(begin);
        assert.equal(document.activeElement === shown().querySelector(first), true, first);
        await cancel();
        assert.equal(await asked.review, false);
    }
    assert.deepEqual(sent, []);
});

// ---------------------------------------------------------------------------
// claudexor status store (#125, phase 2): polling gate + job-poll pacing.
// ---------------------------------------------------------------------------

test('the status POLL gate needs a subscriber, a visible page, and a reason', () => {
    // Visible surface, tab shown, someone listening: polls.
    assert.equal(shouldPollStatus({ hasSubscribers: true, surfaceVisible: true }), true);
    // Nobody listening: never — the old app-lifetime interval ran on every page.
    assert.equal(shouldPollStatus({ hasSubscribers: false, surfaceVisible: true }), false);
    // Listening but the surface is on another page/subtab: no reason to poll.
    assert.equal(shouldPollStatus({ hasSubscribers: true, surfaceVisible: false }), false);
    // A live login job HOLDS the poll open even off-surface…
    assert.equal(shouldPollStatus({ hasSubscribers: true, held: true }), true);
    // …but a hidden browser tab pauses every reason, the hold included.
    assert.equal(shouldPollStatus({ hasSubscribers: true, surfaceVisible: true, hidden: true }), false);
    assert.equal(shouldPollStatus({ hasSubscribers: true, held: true, hidden: true }), false);
    assert.equal(shouldPollStatus({}), false);
});

test('job polling backs off on consecutive failures and gives up at the bound', () => {
    // Healthy: the plain 3s cadence.
    assert.deepEqual(nextJobPollDelay(0), { delayMs: 3000, giveUp: false });
    // Failures: 6/12/24/30…s, capped.
    assert.deepEqual(nextJobPollDelay(1), { delayMs: 6000, giveUp: false });
    assert.deepEqual(nextJobPollDelay(2), { delayMs: 12000, giveUp: false });
    assert.deepEqual(nextJobPollDelay(3), { delayMs: 24000, giveUp: false });
    assert.deepEqual(nextJobPollDelay(4), { delayMs: JOB_POLL_MAX_DELAY_MS, giveUp: false });
    assert.deepEqual(nextJobPollDelay(9), { delayMs: JOB_POLL_MAX_DELAY_MS, giveUp: false });
    // The 10th consecutive failure stops the chain (honest "unconfirmed"
    // verdict — the sign-in may still have completed; never active.error,
    // whose Try-again would start a second login beside a live jobId).
    assert.deepEqual(nextJobPollDelay(JOB_POLL_GIVE_UP_FAILURES), { delayMs: 0, giveUp: true });
    assert.deepEqual(nextJobPollDelay(JOB_POLL_GIVE_UP_FAILURES + 5), { delayMs: 0, giveUp: true });
    // Junk input degrades to the healthy cadence, never to give-up.
    assert.deepEqual(nextJobPollDelay(-3), { delayMs: 3000, giveUp: false });
    assert.deepEqual(nextJobPollDelay(NaN), { delayMs: 3000, giveUp: false });
});

// ---------------------------------------------------------------------------
// Review pool (#126 lineage): the save payload is honest about an empty pool.
// ---------------------------------------------------------------------------

const ROW = { subagent_id: 'r1', name: 'Reviewer one', recommended_use: '',
    route: { kind: 'api_model', target_id: 'openai::gpt-5.6-sol' } };

test('an unloaded or unparseable catalog never authors the subagent setting', () => {
    assert.deepEqual(availableSubagentsSavePayload({ loaded: false, setting: { enabled: true, items: [ROW] } }), {});
    assert.deepEqual(availableSubagentsSavePayload({ loaded: true, parseError: 'bad JSON',
        setting: { enabled: true, items: [ROW] } }), {});
});

test('a catalog with no reviewer SENDS the rows, so the server refusal surfaces instead of a silent success', () => {
    const payload = availableSubagentsSavePayload({ loaded: true, setting: { enabled: true, items: [ROW] } });
    assert.deepEqual(payload.OUROBOROS_SUBAGENTS.items.map((row) => row.subagent_id), ['r1']);
    assert.ok(!(ALLOW_EMPTY_REVIEW_POOL in payload));
    // Only the owner's explicit confirmation rides as a request flag, never inside the stored setting.
    const confirmed = availableSubagentsSavePayload({ loaded: true, allowEmptyReviewPool: true,
        setting: { enabled: true, items: [ROW] } });
    assert.equal(confirmed[ALLOW_EMPTY_REVIEW_POOL], true);
    assert.ok(!(ALLOW_EMPTY_REVIEW_POOL in confirmed.OUROBOROS_SUBAGENTS));
    const paused = availableSubagentsSavePayload({ loaded: true, allowEmptyReviewPool: true,
        setting: { enabled: true, items: [{ ...ROW, review_eligible: true, enabled: false }] } });
    assert.equal(paused[ALLOW_EMPTY_REVIEW_POOL], true, 'a pool of switched-off reviewers is empty too');
});

test('a stale confirmation never rides once a row is marked, nor on an empty catalog', () => {
    const marked = availableSubagentsSavePayload({ loaded: true, allowEmptyReviewPool: true,
        setting: { enabled: true, items: [{ ...ROW, review_eligible: true }] } });
    assert.equal(marked.OUROBOROS_SUBAGENTS.items[0].review_eligible, true);
    assert.ok(!(ALLOW_EMPTY_REVIEW_POOL in marked));
    const empty = availableSubagentsSavePayload({ loaded: true, allowEmptyReviewPool: true,
        setting: { enabled: true, items: [] } });
    assert.ok(!(ALLOW_EMPTY_REVIEW_POOL in empty));
});

test('/review asks the translator for the words of a choice, never for the agent it names', async (t) => {
    speak({ ...RUSSIAN, entries: { ...RUSSIAN.entries, 'Subagent {number} — {name}': { text: 'Субагент {number}: {name}' } } });
    t.after(() => speak(ENGLISH));
    let choices = null;
    await chooseAndSendReview({ openConfirmDialog: async (options) => { choices = options.choices; return false; }, ws: { send() {} },
        readSettings: async () => ({ OUROBOROS_SUBAGENTS: { enabled: true, items: [{ subagent_id: 'quill', route: { kind: 'api_model', target_id: 'Settings' } }] } }) });
    assert.match(choices[1].label, /^Субагент 1: Settings/);
    const { page, asked } = overlaid(() => `<select>${choices.map(({ label }) => `<option>${label}</option>`).join('')}</select>`, currentPayload());
    assert.match(page.textContent, /Субагент 1: Settings/);
    assert.ok(asked.includes('Main model (default)'));
    assert.deepEqual(asked.filter((said) => /quill|субагент/i.test(said)), []);
});
