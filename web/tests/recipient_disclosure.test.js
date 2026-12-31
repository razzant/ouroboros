// What a change would newly send to a server engine (recipient_disclosure.js; the rules: ouroboros/remote_recipients.py):
// the server's preview said as it came (each recipient: the engine as this Mac reaches it and the provider there, its
// store whole on request), the owner's answer bound to that preview, Safety's two answers only where they are open, and
// a save that asks, then sends the same change once more with the answer; Cancel sends nothing. The wait card and the
// first-run Start use the same dialog. Synthetic previews of invented engines; no server is reached.
import assert from 'node:assert/strict';
import test from 'node:test';
import {
    CONFIRMATION_FIELD, PREVIEWED, UNCONFIRMED, blockedChecker, confirmRecipients, mountDisclosure, recipientsOf,
    mediaSharingChange, mediaSharingWords, readMediaSharing, withRecipients,
} from '../modules/recipient_disclosure.js';
import { sendDecision } from '../modules/model_wait.js';
import { readCompletionAnswer } from '../modules/onboarding_agents_step.js';
import { ElementStub } from './chat_dom_fixture.js';
import { receipt, signedIn } from './helpers/setup_page.js';

const doc = { createElement: (tag) => new ElementStub(tag, doc), byId: new Map() };
const words = (node) => [node.textContent, ...(node.children || []).map(words)].join(' ');
const FINGERPRINT = 'f'.repeat(32);
const STORE = 'store-orchard-0123456789abcdef';
const sends = [
    { scope: 'main', role: 'main', model: 'claudexor@orchard::nimbus=nimbus-large', carries: 'Main\'s conversations',
        rooms_following: ['Garden Room'] },
    { scope: 'safety', role: 'safety', model: 'claudexor@orchard::nimbus=nimbus-large', carries: 'Safety checks',
        follows: 'main' },
];
const recipient = { engine: 'orchard', label: 'Orchard box', ssh_host: 'gardener@orchard.invalid',
    engine_home: '~/.claudexor/v3', store: STORE, source: 'nimbus', sends };
const previous = { model: 'claudexor::nimbus=nimbus-small', use_local: false, follows: 'main', readiness: 'unknown' };
const PREVIEW = { needed: true, fingerprint: FINGERPRINT, recipients: [recipient],
    checker: { previous, keep: true, send: false, send_reason: 'Safety\'s checker moves only where it is chosen.' } };
const refusal = (preview, code = UNCONFIRMED) => Object.assign(new Error('Not confirmed there. Nothing was saved.'),
    { status: 409, body: { saved: false, code, recipients: preview } });

test('a refusal, a preview answer or a failure carrying its own code holds the server\'s preview; any other error none', () => {
    assert.equal(recipientsOf(refusal(PREVIEW)), PREVIEW);
    assert.equal(recipientsOf(refusal(PREVIEW, PREVIEWED)), PREVIEW);
    assert.equal(recipientsOf(Object.assign(new Error('x'), { code: UNCONFIRMED, recipients: PREVIEW })), PREVIEW);
    assert.equal(recipientsOf(Object.assign(new Error('locked'), { body: { code: 'settings_locked' } })), null);
    assert.equal(recipientsOf(null), null);
});

test('each recipient is said whole: engine, address, home, the provider there, and its store in full on request', () => {
    const container = new ElementStub('section', doc);
    const view = mountDisclosure(container, PREVIEW, { doc });
    const said = words(container);
    for (const expected of ['Orchard box', 'gardener@orchard.invalid', '~/.claudexor/v3', 'Provider there:', 'nimbus',
        'Engine store …abcdef', STORE, 'Main', 'Safety checks', 'nimbus-large', 'Rooms that follow Main now: Garden Room.',
        'It has no model of its own and follows Main.', 'Where Safety checks actions', 'Keep the checker it has now',
        'claudexor::nimbus=nimbus-small', 'whether it can answer is unknown here', 'moves only where it is chosen']) {
        assert.ok(said.includes(expected), expected);
    }
    // The model span carries its own prefix; the data and note that follow it have separate text delimiters.
    assert.deepEqual([...container.querySelector('.recipient-send').childNodes].map((part) => part.textContent),
        ['Main', ' · nimbus-large', ' · ', "Main's conversations", ' · ', 'Rooms that follow Main now: Garden Room.']);
    const store = container.querySelector('.recipient-engine-store');
    assert.equal(store.tagName.toLowerCase(), 'details', 'the full store ID is a native disclosure: keyboard and reader reach it');
    assert.equal(container.querySelector('.recipient-engine-store-id').textContent, STORE);
    assert.equal(container.querySelector('[data-source]').dataset.source, 'nimbus');
    // Send is not open here and stays disabled with its reason shown; Keep is not chosen for the owner.
    assert.ok(container.querySelector('[data-checker="send"]').hasAttribute('disabled'));
    assert.deepEqual(view.answer(), { fingerprint: FINGERPRINT, checker: '' });
    container.querySelector('[data-checker="keep"]').checked = true;
    assert.deepEqual(view.answer(), { fingerprint: FINGERPRINT, checker: 'keep' });
    assert.equal(view.blocked, false);
});

test('plugin requests are grouped by destination, separated by role and keep the host’s exact data categories', () => {
    // The rules' preview as routing_policy.py sends it: one row per model, its connection named in a label and a source.
    const container = new ElementStub('section', doc);
    const api = { label: 'openai-compatible', source: 'https://orchard.invalid' };
    const lead = 'The full ordinary context for new work selected for this model.';
    const rules = { needed: true, fingerprint: FINGERPRINT, recipients: [
        { ...api, sends: [{ scope: 'router', role: 'Routing evaluator', model: 'openai-compatible::cirrus-small',
            carries: 'The routing rules and the new request.', skill: 'tide:choose' }] },
        { ...api, sends: [{ scope: 'lead', role: 'Lead model', model: 'openai-compatible::cirrus-large', carries: lead, option: 'large' }] },
        { ...api, sends: [{ scope: 'lead', role: 'Lead model', model: 'openai-compatible::nimbus-large', carries: lead, option: 'nimbus' }] },
        { label: 'This computer', source: 'Built-in local runtime', sends: [{ scope: 'plugin_tool', role: 'Plugin tool',
            model: 'meadow-8b', carries: 'Messages prepared by this extension\'s tool.', skill: 'notes' }] },
    ] };
    const view = mountDisclosure(container, rules, { doc });
    const parts = (node) => [...node.childNodes].map((part) => part.textContent);
    const blocks = [...container.querySelectorAll('.recipient-engine')];
    assert.deepEqual(blocks.map((block) => parts(block.querySelector('.recipient-engine-head'))),
        [['OpenAI-compatible endpoint', '\u00a0·\u00a0https://orchard.invalid'], ['This computer', '\u00a0·\u00a0Built-in local runtime']]);
    assert.deepEqual(blocks.map((block) => [...block.querySelectorAll('.recipient-send')].map(parts)), [
        [['Router model', '\u00a0·\u00a0cirrus-small', ' ', 'The routing rules and the new request.'],
            ['May lead new tasks', '\u00a0·\u00a0cirrus-large, nimbus-large', ' ', lead]],
        [['Skill · notes', '\u00a0·\u00a0meadow-8b', ' ', 'Messages prepared by this extension\'s tool.']]]);
    assert.deepEqual(blocks.map((block) => block.querySelector('.recipient-model-sends')?.tagName.toLowerCase()), ['ul', 'ul']);
    // Only an engine has a provider behind it and a store: no empty part of one stands here.
    const said = words(container);
    assert.match(said, /Routing can use code, one or more model requests, or both/);
    assert.match(said, /The tool can make several model requests\. The task pays for them/);
    for (const absent of ['Provider there', 'Engine store', 'Where Safety checks actions']) assert.ok(!said.includes(absent), absent);
    assert.deepEqual([view.answer(), view.blocked], [{ fingerprint: FINGERPRINT }, false]);
});

test('one labelled server host can contain distinct stores; each shows its own full store and model roles', () => {
    const container = new ElementStub('section', doc);
    const engine = { ...recipient, source: 'codex', principal: 'verified-principal' };
    const send = (scope, model, carries) => ({ scope, model: `claudexor@orchard::codex=${model}`, carries });
    const view = mountDisclosure(container, { fingerprint: FINGERPRINT, recipients: [
        { ...engine, sends: [send('router', 'orchard-small', 'The routing rules and request.')] },
        { ...engine, sends: [send('lead', 'orchard-large', 'The work’s ordinary context.')] },
        { ...engine, store: 'store-orchard-1123456789bbbbbb', sends: [send('lead', 'orchard-other', 'The work’s ordinary context.')] },
    ] }, { doc });
    const blocks = [...container.querySelectorAll('.recipient-engine')];
    assert.deepEqual(blocks.map((node) => [...node.querySelectorAll('.recipient-send')].map((row) => row.dataset.scope)),
        [['router', 'lead'], ['lead']], 'share only the exact first recipient');
    assert.deepEqual(blocks.map((node) => node.querySelector('.recipient-engine-store-id').textContent),
        [STORE, 'store-orchard-1123456789bbbbbb']);
    assert.doesNotMatch(words(blocks[0]), /orchard-other/);
    assert.doesNotMatch(words(blocks[1]), /orchard-large|orchard-small/);
    for (const node of blocks) {
        assert.match(words(node), /Orchard box.*gardener@orchard\.invalid.*~\/\.claudexor\/v3.*Provider there:.*Codex/);
        assert.equal(node.querySelector('.recipient-engine-store').tagName.toLowerCase(), 'details');
    }
    assert.deepEqual(view.answer(), { fingerprint: FINGERPRINT });
});

test('a checker that cannot stay is never preselected, and with neither answer open the dialog only explains', async () => {
    const container = new ElementStub('section', doc);
    const onServer = { ...PREVIEW, checker: { previous: { ...previous, model: 'claudexor@meadow::cirrus=cirrus-small' },
        keep: false, send: true, keep_reason: 'It runs on the server engine \'meadow\'.' } };
    const view = mountDisclosure(container, onServer, { doc });
    assert.ok(container.querySelector('[data-checker="keep"]').hasAttribute('disabled'));
    assert.ok(words(container).includes('It runs on the server engine'));
    assert.deepEqual(view.answer(), { fingerprint: FINGERPRINT, checker: '' }, 'the only open answer is not chosen either');
    container.querySelector('[data-checker="send"]').checked = true;
    assert.deepEqual(view.answer(), { fingerprint: FINGERPRINT, checker: 'send' });
    const neither = { ...PREVIEW, checker: { previous, keep: false, send: false, keep_reason: 'a', send_reason: 'b' } };
    assert.equal(blockedChecker(neither), true);
    const asked = [];
    const answer = await confirmRecipients({ preview: neither, doc, dialog: async (options) => {
        asked.push(options);
        options.content.mount(new ElementStub('section', doc));
        return true;
    } });
    assert.equal(answer, false, 'OK on an explaining dialog confirms nothing');
    assert.equal(asked[0].alert, true);
});

test('a room\'s own model confirms that room alone, with no Safety choice', () => {
    const room = new ElementStub('section', doc);
    const own = { scope: 'room', role: 'lead', model: 'claudexor@orchard::nimbus=nimbus-large', room: 'garden',
        room_name: 'Garden Room', carries: 'This room\'s work on its own model' };
    const view = mountDisclosure(room, { needed: true, fingerprint: FINGERPRINT, recipients: [{ ...recipient, sends: [own] }] }, { doc });
    assert.ok(words(room).includes('Garden Room') && words(room).includes('Only this room is confirmed'));
    assert.deepEqual(view.answer(), { fingerprint: FINGERPRINT });
});

test('the Main chat\'s own model confirms that chat alone: named the Main chat, never Main, and a new room does not take the answer', () => {
    const chat = new ElementStub('section', doc);
    const own = { scope: 'main_chat', role: 'lead', model: 'claudexor@orchard::nimbus=nimbus-large', carries: 'New work in the Main chat' };
    const view = mountDisclosure(chat, { needed: true, fingerprint: FINGERPRINT, recipients: [{ ...recipient, sends: [own] }] }, { doc });
    assert.equal(chat.querySelector('.recipient-send-name').textContent, 'Main chat');
    assert.ok(words(chat).includes('Only the Main chat is confirmed'), 'its own limits');
    assert.ok(words(chat).includes('A new room copies this model but not this answer'));
    assert.ok(!words(chat).includes('Only this room is confirmed'), 'never a room\'s words');
    assert.deepEqual(view.answer(), { fingerprint: FINGERPRINT });
});

test('the confirm dialog resolves the answer, Cancel resolves false, and nothing to confirm asks nothing', async () => {
    const asked = [];
    const dialog = (result, choice = '') => async (options) => {
        asked.push(options);
        const shown = new ElementStub('section', doc);
        options.content.mount(shown);
        if (choice) shown.querySelector(`[data-checker="${choice}"]`).checked = true;
        return result;
    };
    assert.deepEqual(await confirmRecipients({ preview: PREVIEW, dialog: dialog(true, 'keep'), doc }), { fingerprint: FINGERPRINT, checker: 'keep' });
    assert.equal(await confirmRecipients({ preview: PREVIEW, dialog: dialog(false), doc }), false);
    assert.equal(asked.length, 2);
    assert.equal(await confirmRecipients({ preview: { ...PREVIEW, fingerprint: '' }, dialog: dialog(true), doc }), false);
    assert.equal(asked.length, 2, 'a preview with nothing to answer opens no dialog');
});

test('a save asks once with the server\'s preview and sends the same change again with the answer', async () => {
    const sent = [];
    const reply = { ok: true };
    const answer = { fingerprint: FINGERPRINT, checker: 'keep' };
    const once = async (given) => { sent.push(given); if (!given) throw refusal(PREVIEW); return reply; };
    assert.equal(await withRecipients(once, { ask: async (preview) => (preview === PREVIEW ? answer : false) }), reply);
    assert.deepEqual(sent, [null, answer]);
    sent.length = 0;  // Cancel: nothing more is sent, and the caller learns nothing was saved.
    await assert.rejects(withRecipients(once, { ask: async () => false }), (error) => error.declined === true);
    assert.deepEqual(sent, [null]);
    let rounds = 0;  // What goes there changed while it was asked: shown once more, then the save stops.
    await assert.rejects(withRecipients(async () => { rounds += 1; throw refusal({ ...PREVIEW, fingerprint: String(rounds).repeat(32) }); },
        { ask: async (preview) => ({ fingerprint: preview.fingerprint }) }), (error) => error.status === 409);
    assert.equal(rounds, 3);
    assert.equal(CONFIRMATION_FIELD, 'recipient_confirmation');
});

test('the wait card sends its switch, shows what goes there, and goes again with the answer; declined, nothing more', async () => {
    const body = { request_id: 'r1', decision_id: 'model_wait:task-a:wait-1', revision: 2, action: 'switch',
        model: 'claudexor@orchard::nimbus=nimbus-large', credential_profile_id: '', use_local: false, persist_role: false };
    const work = { ...PREVIEW, checker: undefined, recipients: [{ ...recipient, sends: [{ scope: 'work', role: 'main',
        model: body.model, carries: 'This work\'s calls in this role until it ends' }] }] };
    const posted = [];
    const remembered = [];
    const send = async (given) => {
        posted.push(given);
        if (!given[CONFIRMATION_FIELD]) throw Object.assign(new Error('409'), { body: { ok: false, reason_code: UNCONFIRMED, recipients: work } });
        return { ok: true, wait: { wait_id: 'wait-1' } };
    };
    const shown = [];
    const reply = await sendDecision(body, { send, remember: (sent) => remembered.push(sent),
        confirm: async (preview) => { shown.push(preview); return { fingerprint: preview.fingerprint }; } });
    assert.equal(reply.ok, true);
    assert.deepEqual(shown, [work], 'the card shows the server\'s own preview before anything is claimed');
    assert.deepEqual(posted.map((given) => given[CONFIRMATION_FIELD] || null), [null, { fingerprint: FINGERPRINT }]);
    assert.deepEqual({ ...posted[1], [CONFIRMATION_FIELD]: undefined }, { ...body, [CONFIRMATION_FIELD]: undefined },
        'the same decision, its answer beside it');
    assert.equal(remembered.at(-1), posted[1], 'a retry repeats the request actually sent');
    posted.length = 0;
    await assert.rejects(sendDecision(body, { send, confirm: async () => false }), (error) => error.declined === true);
    assert.equal(posted.length, 1, 'declined: the switch is not sent again');
});

test('the first-run Start keeps the server\'s preview on its failure, and goes again with the answer', async (t) => {
    const failure = readCompletionAnswer({ status: 409, ok: false, parsed: true,
        data: { ok: false, saved: false, code: UNCONFIRMED, error: 'Not confirmed there.', recipients: PREVIEW } }).failure;
    assert.equal(failure.code, UNCONFIRMED);
    assert.equal(failure.recipients, PREVIEW);
    assert.equal(recipientsOf(Object.assign(new Error(failure.message), failure)), PREVIEW, 'as the wizard throws it');
    assert.equal(readCompletionAnswer({ status: 400, ok: false, parsed: true, data: { error: 'x' } }).failure.recipients, undefined);
    // The real Start: its refusal is asked in the shared dialog, and the same request goes again with the answer.
    const mainOnly = { needed: true, fingerprint: FINGERPRINT, recipients: [{ ...recipient, sends: [sends[0]] }] };
    const answers = [{ status: 409, body: { ok: false, saved: false, code: UNCONFIRMED, error: 'Not confirmed there.', recipients: mainOnly } },
        { body: receipt() }];
    const shown = [];
    const page = await signedIn({ server: (call) => (call === 'POST /api/onboarding/complete' ? answers.shift() : undefined),
        ask: async (question) => { shown.push(question.title); question.content.mount(page.doc.createElement('section')); return true; } });
    t.after(() => page.close());
    await page.press('skip-btn');
    await page.press('next-btn');
    assert.deepEqual(shown, ['What goes to a server engine']);
    assert.equal(page.posted.length, 2);
    assert.deepEqual(page.posted[1], { ...page.posted[0], [CONFIRMATION_FIELD]: { fingerprint: FINGERPRINT } });
});

test('an engine\'s page reviews what routes there with no consent and confirms it with nothing else in the save', async () => {
    const { reviewEngineSends } = await import('../modules/settings_engine_connections.js');
    const mainOnly = { needed: true, fingerprint: FINGERPRINT, recipients: [{ ...recipient, sends: [sends[0]] }] };
    const saved = [];
    const save = async (body) => {
        saved.push(body);
        if (body[CONFIRMATION_FIELD].preview) throw refusal(mainOnly, PREVIEWED);
        return { ok: true };
    };
    const dialog = async (options) => { options.content.mount(new ElementStub('section', doc)); return true; };
    const said = await reviewEngineSends('orchard', 'Orchard box', { save, ask: dialog, doc });
    assert.equal(said.tone, 'ok');
    assert.deepEqual(saved, [{ [CONFIRMATION_FIELD]: { preview: true, engine: 'orchard' } },
        { [CONFIRMATION_FIELD]: { fingerprint: FINGERPRINT, engine: 'orchard' } }], 'no setting rides the confirmation');
    saved.length = 0;
    const nothing = await reviewEngineSends('orchard', 'Orchard box', { save: async (body) => { saved.push(body);
        throw refusal({ needed: false, fingerprint: '', recipients: [] }, PREVIEWED); }, ask: dialog, doc });
    assert.equal(nothing.tone, 'muted');
    assert.equal(saved.length, 1, 'nothing to confirm: nothing is written');
    saved.length = 0;
    const elsewhere = await reviewEngineSends('orchard', 'Orchard box', { mediaScope: 'vision', save: async (body) => {
        saved.push(body);
        throw refusal({ needed: false, fingerprint: '', recipients: [] }, PREVIEWED);
    }, ask: dialog, doc });
    assert.deepEqual(elsewhere, { text: 'Vision has no model of its own on this engine.', tone: 'muted' });
    assert.deepEqual(saved, [{ [CONFIRMATION_FIELD]: { preview: true, engine: 'orchard', media_scope: 'vision' } }],
        'a press asks again and writes nothing');
    const unread = await reviewEngineSends('orchard', 'Orchard box', { mediaScope: 'main',
        save: async () => { throw refusal(PREVIEW, PREVIEWED); }, ask: dialog, doc });
    assert.equal(unread.tone, 'warn', 'a preview that says neither way is still a failed check');
    saved.length = 0;
    const cancelled = await reviewEngineSends('orchard', 'Orchard box', { save, ask: async () => false, doc });
    assert.equal(cancelled.text, 'Nothing was changed.');
    assert.equal(saved.length, 1, 'Cancel writes nothing');
});

test('an answer the server refused because the composition changed is never sent on unasked, even when none is needed now', async () => {
    const sent = [];
    const answer = { fingerprint: FINGERPRINT, checker: 'keep' };
    const changed = refusal({ needed: false, fingerprint: '', recipients: [] });
    const twice = async (given) => { sent.push(given); throw given ? changed : refusal(PREVIEW); };
    await assert.rejects(withRecipients(twice, { ask: async () => answer }), (error) => error === changed);
    assert.deepEqual(sent, [null, answer], 'the owner chooses again; nothing repeats the change');
});

test('the work card sends a server model\'s act with the owner\'s answer, declined sends nothing more, other acts go as they are', async () => {
    const { sendAct } = await import('../modules/card_model.js');
    const work = { needed: true, fingerprint: FINGERPRINT, recipients: [{ ...recipient, sends: [{ scope: 'work', role: 'lead',
        model: 'claudexor@orchard::nimbus=nimbus-large', carries: 'This work\'s calls in this role until it ends' }] }] };
    const posted = [];
    const act = async (target, requestId, body) => {
        posted.push({ target, requestId, body });
        if (body.action === 'set' && !body[CONFIRMATION_FIELD]) throw Object.assign(new Error('409'), { body: { reason_code: UNCONFIRMED, recipients: work } });
        return { ok: true, applied: 'next_step' };
    };
    const set = { action: 'set', model: 'claudexor@orchard::nimbus=nimbus-large', use_local: false };
    const reply = await sendAct(act, 'task-a', 'r1', set, { ask: async (preview) => ({ fingerprint: preview.fingerprint }) });
    assert.equal(reply.ok, true);
    assert.deepEqual(posted.map((sent) => [sent.requestId, sent.body[CONFIRMATION_FIELD] || null]), [['r1', null], ['r1', { fingerprint: FINGERPRINT }]],
        'the same act, its request id kept, with the answer beside it');
    posted.length = 0;
    await assert.rejects(sendAct(act, 'task-a', 'r2', set, { ask: async () => false }), (error) => error.declined === true);
    assert.equal(posted.length, 1, 'declined: no act is sent again');
    posted.length = 0;
    await sendAct(act, 'task-a', 'r3', { action: 'follow' }, { ask: async () => { throw new Error('never asked'); } });
    assert.deepEqual(posted.map((sent) => sent.body), [{ action: 'follow' }]);
});

test('a role on Light\'s own model and this work\'s checks are named as what they are', () => {
    const container = new ElementStub('section', doc);
    const followsLight = { scope: 'safety', role: 'safety', model: 'claudexor@orchard::nimbus=nimbus-large', follows: 'light', carries: 'Safety checks' };
    const checks = { scope: 'work_safety', role: 'safety', model: 'claudexor@orchard::nimbus=nimbus-large', carries: 'This work\'s Safety checks' };
    mountDisclosure(container, { needed: true, fingerprint: FINGERPRINT, recipients: [{ ...recipient, sends: [followsLight, checks] }] }, { doc });
    const said = words(container);
    assert.ok(said.includes('It has no model of its own and uses Light\'s model.'));
    assert.ok(!said.includes('which follows Main'));
    assert.ok(said.includes('This work · Safety checks'));
});

test('confirming without choosing where Safety checks asks again, and only the chosen answer is sent', async () => {
    const bodies = [];
    const answer = await confirmRecipients({ preview: PREVIEW, doc, dialog: async (options) => {
        bodies.push(options.body);
        const shown = new ElementStub('section', doc);
        options.content.mount(shown);
        if (bodies.length === 2) shown.querySelector('[data-checker="keep"]').checked = true;
        return true;
    } });
    assert.deepEqual(answer, { fingerprint: FINGERPRINT, checker: 'keep' });
    assert.equal(bodies.length, 2);
    assert.match(bodies[1], /Choose where Safety checks actions/);
    let opened = 0;
    const cancelled = await confirmRecipients({ preview: PREVIEW, doc, dialog: async (options) => {
        opened += 1;
        options.content.mount(new ElementStub('section', doc));
        return opened === 1;
    } });
    assert.equal(cancelled, false, 'Cancel after the hint saves nothing');
});

test('a checker moving only to another model of a confirmed provider names that model and nothing is chosen', () => {
    const container = new ElementStub('section', doc);
    const moving = { needed: false, fingerprint: FINGERPRINT, recipients: [], checker: {
        previous: { ...previous, model: 'claudexor@orchard::nimbus=nimbus-large' },
        next: { model: 'claudexor@orchard::nimbus=nimbus-medium', use_local: false }, keep: true, send: true } };
    const view = mountDisclosure(container, moving, { doc });
    const said = words(container);
    for (const expected of ['Where Safety checks actions', 'Keep the checker it has now', 'nimbus-large',
        'Move its checks with this change', 'claudexor@orchard::nimbus=nimbus-medium']) {
        assert.ok(said.includes(expected), expected);
    }
    assert.ok(!said.includes('Send its checks there too'));
    assert.deepEqual(view.answer(), { fingerprint: FINGERPRINT, checker: '' });
});

test('media status comes from its scoped preview, and the same disclosure names the opposite action', async () => {
    const media = (change) => ({ needed: true, fingerprint: FINGERPRINT, recipients: [
        { ...recipient, sends: [{ ...sends[0], media: change }] },
    ] });
    for (const [change, status, title, action] of [
        [true, 'Off', 'Allow media sharing', 'Allow sharing'],
        [false, 'On', 'Withdraw media sharing', 'Withdraw permission'],
    ]) {
        const preview = media(change);
        const requests = [];
        assert.equal(mediaSharingWords(await readMediaSharing(async (body) => {
            requests.push(body);
            throw refusal(preview, PREVIEWED);
        }, 'main', 'orchard')), `Media sharing · ${status}`);
        assert.deepEqual(requests, [{ preview: true, engine: 'orchard', media_scope: 'main' }]);
        assert.equal(mediaSharingChange(preview, 'vision', 'orchard'), null);
        assert.equal(mediaSharingChange(preview, 'main', 'elsewhere'), null);
        await confirmRecipients({ preview, doc, dialog: async (options) => {
            assert.equal(options.title, title);
            assert.equal(options.confirmLabel, action);
            // The heading and button already name the act: the line under them says only what Cancel leaves.
            assert.equal(options.body, 'Nothing is saved until you confirm. Cancel changes nothing.');
            options.content.mount(new ElementStub('section', doc));
            return false;
        } });
    }
    for (const bad of [PREVIEW, media('false'), { ...media(false), fingerprint: '' }]) {
        assert.equal(mediaSharingWords(await readMediaSharing(async () => { throw refusal(bad, PREVIEWED); }, 'main')),
            'Media sharing · Status unavailable');
    }
    // A named engine's empty preview says the choice's model runs elsewhere. Without an engine, as a refusal, in another
    // shape or as a failed request it stays an unread status.
    const empty = { needed: false, recipients: [], fingerprint: '' };
    const read = (preview, code, engine = 'orchard') => readMediaSharing(async () => { throw refusal(preview, code); },
        'main', engine);
    assert.equal(mediaSharingWords(await read(empty, PREVIEWED)), 'Media sharing · Not used there');
    for (const [preview, code, engine] of [[empty, UNCONFIRMED], [empty, PREVIEWED, ''], [{ ...empty, needed: true }, PREVIEWED],
        [{ ...empty, fingerprint: FINGERPRINT }, PREVIEWED], [{ needed: false, fingerprint: '' }, PREVIEWED]]) {
        assert.equal(await read(preview, code, engine), null, JSON.stringify([preview, code, engine]));
    }
    assert.equal(await readMediaSharing(async () => { throw new TypeError('Failed to fetch'); }, 'main', 'orchard'), null);
    const refused = refusal(media(false));
    assert.equal(await readMediaSharing(async () => { throw refused; }, 'main'), null);
    assert.equal(await readMediaSharing(async () => ({ ok: true }), 'main'), null);
    await assert.rejects(withRecipients(async () => ({ ok: true }), { mediaScope: 'main' }), /could not be checked/);
    const receipt = { ok: true, task_id: 'test' };
    assert.equal(await withRecipients(async () => receipt, { mediaScope: 'work', replay: true }), receipt);
    let asked = 0;
    await assert.rejects(withRecipients(async () => { throw refusal(media(true), PREVIEWED); },
        { mediaScope: 'vision', ask: () => { asked += 1; } }));
    assert.equal(asked, 0, 'a different scope cannot reach the confirmation button');
});
