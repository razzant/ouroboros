// A save held back while an update is unfinished (processing_recovery.js): the server's 409
// `processing_recovery_confirmation_required` is asked as its own question, and only an explicit yes sends the same
// request once more with its token. Synthetic tokens and documents; no server is reached.
import assert from 'node:assert/strict';
import test from 'node:test';

import { readCompletionAnswer } from '../modules/onboarding_agents_step.js';
import { withRecovery } from '../modules/processing_recovery.js';
import { CONFIRMATION_FIELD, UNCONFIRMED } from '../modules/recipient_disclosure.js';
import { setKeyEnabled } from '../modules/settings_connections.js';
import { WRITERS, forgetSettingRows } from '../modules/settings_controls.js';
import { installCardDom } from './helpers/card_dom.js';
import { receipt, settle, signedIn } from './helpers/setup_page.js';

const MESSAGE = 'The key for this connection changed. Rolling the update back could use legacy Fast on it and cost more.';
const CODE = 'processing_recovery_confirmation_required';
const held = (over = {}) => ({ saved: false, code: CODE, error: MESSAGE, message: MESSAGE, processing_recovery_token: 'token-1', ...over });
const refusal = (body = held(), status = 409) => Object.assign(new Error(body.error || 'refused'), { status, body });
/** `send` that answers each call with the next of `answers` (an Error is thrown) and keeps what it was sent. */
function scripted(...answers) {
    const sent = [];
    const send = async (body) => {
        sent.push(structuredClone(body));
        const next = answers.shift();
        if (next instanceof Error) throw next;
        return next;
    };
    return { sent, send };
}
const asked = (answer) => { const questions = []; return { questions, ask: async (question) => { questions.push(question); return answer; } }; };
const PREVIEW = { needed: true, fingerprint: 'f'.repeat(32), recipients: [] };
const ANSWER = { fingerprint: PREVIEW.fingerprint };
const unconfirmed = () => refusal({ saved: false, code: UNCONFIRMED, error: 'Not confirmed there.', recipients: PREVIEW });
/** The owner at the shared dialog: each question is kept, its content mounted into `doc` as the dialog does, then
 *  answered with the next of `answers` (a function is called for it), yes once they run out. */
function owner(doc, ...answers) {
    const questions = [];
    const ask = async (question) => {
        questions.push(question);
        question.content?.mount(doc.createElement('section'));
        const next = answers.length ? answers.shift() : true;
        return typeof next === 'function' ? next() : next;
    };
    return { questions, ask };
}
/** A document for the recipient dialog's words, one per test; answers the owner who reads it. */
function dialogs(t) {
    const dom = installCardDom();
    t.after(() => dom.restore());
    return (...answers) => owner(dom.doc, ...answers);
}

test('a yes sends the same request once more with the token; earlier answers and the attempt stay', async () => {
    const body = { attempt_id: 'a1', [CONFIRMATION_FIELD]: { fingerprint: 'f' }, OPENAI_BASE_URL: 'https://example.invalid/v1' };
    const { sent, send } = scripted(refusal(), { status: 'saved' });
    const { questions, ask } = asked(true);
    assert.deepEqual(await withRecovery(send, body, { ask }), { status: 'saved' });
    assert.deepEqual(sent, [body, { ...body, processing_recovery_token: 'token-1' }]);
    assert.equal(questions.length, 1);
    assert.equal(questions[0].confirmLabel, 'Save with this risk');
    assert.equal(questions[0].focusCancel, true);
    assert.equal(questions[0].danger, true);
    assert.deepEqual(questions[0].bodyParams, { message: { own: MESSAGE, said: 'server' } });
});

test('a no, or a closed dialog, sends nothing more and keeps what was typed', async () => {
    const { sent, send } = scripted(refusal());
    await assert.rejects(withRecovery(send, { A: 1 }, { ask: asked(false).ask }),
        (error) => error.declined === true && error.keepDraft === true && error.body.saved === false);
    assert.equal(sent.length, 1);
});

test('only that refusal, whole, is asked about', async () => {
    const others = [
        refusal(held(), 400),
        refusal(held({ code: 'processing_update_pending' })),
        refusal(held({ saved: undefined })),
        refusal(held({ message: '' })),
        refusal(held({ message: '   ' })),
        refusal(held({ processing_recovery_token: '' })),
        refusal(held({ processing_recovery_token: ' \n' })),
        refusal(held({ processing_recovery_token: 7 })),
    ];
    for (const other of others) {
        const { sent, send } = scripted(other);
        const { questions, ask } = asked(true);
        await assert.rejects(withRecovery(send, { A: 1 }, { ask }), (error) => error === other);
        assert.equal(sent.length, 1);
        assert.equal(questions.length, 0);
    }
});

test('a form that moved, before the question or under it, is not sent again', async () => {
    const early = refusal();
    const before = scripted(early), never = asked(true);
    await assert.rejects(withRecovery(before.send, { A: 1 }, { ask: never.ask, current: () => false }), (error) => error === early);
    assert.equal(never.questions.length, 0);
    let stands = true;
    const late = refusal();
    const during = scripted(late);
    await assert.rejects(withRecovery(during.send, { A: 1 }, { current: () => stands, ask: async () => { stands = false; return true; } }),
        (error) => error === late);
    assert.equal(during.sent.length, 1);
});

test('a refused token is an ordinary refusal: one question, no third request', async () => {
    const again = refusal(held({ processing_recovery_token: 'token-2' }));
    const { sent, send } = scripted(refusal(), again);
    const { questions, ask } = asked(true);
    await assert.rejects(withRecovery(send, { A: 1 }, { ask }), (error) => error === again);
    assert.equal(sent.length, 2);
    assert.equal(questions.length, 1);
});

test('a value changed in place while the question is open is not sent with the token', async () => {
    const body = { rows: [{ name: 'spare', enabled: true }], map: { main: 'a' } };
    for (const change of [() => { body.rows[0].enabled = false; }, () => { body.map.light = 'b'; }]) {
        const first = refusal();
        const { sent, send } = scripted(first);
        await assert.rejects(withRecovery(send, body, { ask: async () => { change(); return true; } }), (error) => error === first);
        assert.equal(sent.length, 1);
    }
});

test('each question has its own yes, on the request as pressed, and the later one opens on no', async (t) => {
    const atDialog = dialogs(t);
    const after = scripted(unconfirmed(), refusal(), { status: 'saved' });
    const first = atDialog();
    assert.deepEqual(await withRecovery(after.send, { A: 1 }, { ask: first.ask }), { status: 'saved' });
    assert.deepEqual(after.sent, [{ A: 1 }, { A: 1, [CONFIRMATION_FIELD]: ANSWER },
        { A: 1, [CONFIRMATION_FIELD]: ANSWER, processing_recovery_token: 'token-1' }]);
    assert.deepEqual(first.questions.map((question) => Boolean(question.focusCancel)), [false, true]);
    // The other order: the recipient question follows a yes to the risk, and a key held from it confirms nothing.
    // The token went with the request it was given for; a changed request asks for its own.
    const before = scripted(refusal(), unconfirmed(), { status: 'saved' });
    const second = atDialog();
    await withRecovery(before.send, { A: 1 }, { ask: second.ask });
    assert.deepEqual(second.questions.map((question) => question.focusCancel), [true, true]);
    assert.deepEqual(before.sent[2], { A: 1, [CONFIRMATION_FIELD]: ANSWER });
});

test('a recipient answer for a form that moved is not sent', async (t) => {
    const atDialog = dialogs(t);
    for (const [answers, risk] of [[[unconfirmed()], false], [[refusal(), unconfirmed()], true]]) {
        let stands = true;
        const { sent, send } = scripted(...answers);
        const { ask } = atDialog(...(risk ? [true] : []), () => { stands = false; return true; });
        await assert.rejects(withRecovery(send, { A: 1 }, { ask, current: () => stands }),
            (error) => error.body.saved === false && Boolean(error.riskAsked) === risk);
        assert.equal(sent.length, risk ? 2 : 1);
    }
});

const reply = (data, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(data) });
/** A settings server for `fetch`: GET answers `document`, each POST takes the next of `answers`. */
function server(t, answers, document = {}) {
    forgetSettingRows();
    const posts = [], prior = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {
        if ((init.method || 'GET') === 'GET') return reply({ _meta: {}, ...document });
        posts.push(JSON.parse(init.body));
        return reply(...answers.shift());
    };
    t.after(() => { globalThis.fetch = prior; forgetSettingRows(); });
    return posts;
}
const ROW = { id: 'test:recovery', keys: ['OPENAI_BASE_URL'], page: 'accounts', name: 'Base URL', control: { kind: 'custom' } };

test('the writer asks only for a row that opted in', async (t) => {
    const posts = server(t, [[held(), 409], [{ status: 'saved' }], [held(), 409]]);
    const { questions, ask } = asked(true);
    const url = 'https://example.invalid/v1';
    const saved = await WRITERS.generic({ ...ROW, processingRecovery: {} }, url, { ask, ifUnchanged: 't1' });
    assert.equal(saved.state, 'saved');
    assert.deepEqual(posts[1], { ...posts[0], processing_recovery_token: 'token-1' });
    assert.deepEqual(posts[0], { OPENAI_BASE_URL: url, if_unchanged: { OPENAI_BASE_URL: 't1' } });
    const other = await WRITERS.generic({ ...ROW, id: 'test:other' }, url, { ask });
    assert.equal(other.state, 'refused');
    assert.equal(questions.length, 1);
    assert.equal(posts.length, 3);
});

test('the writer reports a no as a declined save, so the typed value is not retired', async (t) => {
    const posts = server(t, [[held(), 409]]);
    const outcome = await WRITERS.generic({ ...ROW, processingRecovery: {} }, 'https://example.invalid/v1', { ask: asked(false).ask });
    assert.equal(outcome.state, 'refused');
    assert.equal(outcome.code, 'confirmation_declined');
    assert.equal(posts.length, 1);
});

test('a moved-settings refusal of the token send is not one a page may send again by itself', async (t) => {
    const moved = [{ saved: false, code: 'settings_changed_elsewhere', error: 'OPENAI_BASE_URL changed' }, 409];
    server(t, [[held(), 409], moved, moved]);
    const row = { ...ROW, processingRecovery: {} };
    const after = await WRITERS.generic(row, 'https://example.invalid/v1', { ask: asked(true).ask });
    assert.deepEqual([after.state, after.refusedBeforeWrite], ['changed_elsewhere', false]);
    const unasked = await WRITERS.generic(row, 'https://example.invalid/v1', { ask: asked(true).ask });
    assert.deepEqual([unasked.state, unasked.refusedBeforeWrite], ['changed_elsewhere', true]);
});

test('a switch of the keys list resends the same list write after a yes', async (t) => {
    const posts = server(t, [[held(), 409], [{ status: 'saved' }]],
        { OUROBOROS_CONNECTIONS: [], _meta: { tokens: { OUROBOROS_CONNECTIONS: 'list-1' } } });
    const { questions, ask } = asked(true);
    assert.equal((await setKeyEnabled({ kind: 'openrouter' }, false, { ask })).state, 'saved');
    assert.equal(questions.length, 1);
    assert.equal(posts.length, 2);
    assert.deepEqual(posts[1], { ...posts[0], processing_recovery_token: 'token-1' });
});

test('a held-back Start keeps the refusal body for the same question; other refusals keep none', () => {
    const { failure } = readCompletionAnswer({ status: 409, parsed: true, data: held() });
    assert.equal(failure.status, 409);
    assert.equal(failure.saved, false);
    assert.equal(failure.body.processing_recovery_token, 'token-1');
    assert.equal('body' in readCompletionAnswer({ status: 409, parsed: true, data: { saved: false, error: 'x' } }).failure, false);
});

// The first setup's Start, pressed for real: the wizard, its harness and the dialog's double.
const TITLE = 'A rollback could cost more';
const startRefusal = (over) => ({ status: 409, body: { ok: false, ...held(over) } });
const startPreview = { status: 409, body: { ok: false, saved: false, code: UNCONFIRMED, error: 'Not confirmed there.', recipients: PREVIEW } };
/** A new install at Review, its Start answered by `answers` in turn; `answer` is what the dialog's double says next. */
async function review(t, answers, ...answer) {
    const shared = { ask: null };
    const page = await signedIn({ server: (call) => (call === 'POST /api/onboarding/complete' ? answers.shift() : undefined),
        ask: (question) => shared.ask(question) });
    let open = true;
    const close = () => { if (open) { open = false; page.close(); } };
    t.after(close);
    const { ask, questions } = owner(page.doc, ...answer.map((next) => (typeof next === 'function' ? () => next(page) : next)));
    shared.ask = ask;
    await page.press('skip-btn');
    assert.equal(page.step(), 'summary');
    return { page, questions, close };
}

test('Start held back: no keeps the draft and sends nothing more', async (t) => {
    const { page, questions } = await review(t, [startRefusal()], false);
    await page.press('next-btn');
    assert.deepEqual(questions.map((question) => question.title), [TITLE]);
    assert.equal(page.posted.length, 1);
    assert.match(page.said(), /Nothing was saved\./);
    assert.equal(page.env.state.openrouterKey, 'sk-or-v1-fixture');
    assert.equal(page.button('next-btn').disabled, false);
});

test('Start held back: yes sends the same attempt again, its recipient answer kept and only the token added', async (t) => {
    const { page, questions } = await review(t, [startPreview, startRefusal(), { body: receipt() }]);
    await page.press('next-btn');
    assert.equal(questions.length, 2);
    assert.deepEqual([questions[1].title, questions[1].focusCancel], [TITLE, true]);
    const [first, second, third] = page.posted;
    assert.equal(page.posted.length, 3);
    assert.deepEqual(second, { ...first, [CONFIRMATION_FIELD]: ANSWER });
    assert.deepEqual(third, { ...second, processing_recovery_token: 'token-1' });
});

test('Start held back: an answer that comes after setup changed asks nothing and sends nothing', async (t) => {
    // Late changes of the helpers' read, of the helpers themselves and of a connection, with no press of the owner's.
    for (const change of [
        (page) => { page.agents.assignmentGuard = { assignments_if_unchanged: { read: 'later' } }; },
        (page) => { page.agents.connected = ['codex']; },
        (page) => { page.env.state.openrouterKey = 'sk-or-v1-other'; },
    ]) {
        let answer;
        const pending = new Promise((resolve) => { answer = resolve; });
        const { page, questions, close } = await review(t, [pending]);
        await page.press('next-btn');
        change(page);
        answer(startRefusal());
        await settle();
        assert.equal(questions.length, 0);
        assert.equal(page.posted.length, 1);
        close();
    }
});

test('Start held back: a yes given after setup changed sends nothing', async (t) => {
    const { page, questions } = await review(t, [startRefusal()], (shown) => { shown.env.state.openrouterKey = 'sk-or-v1-other'; return true; });
    await page.press('next-btn');
    assert.equal(questions.length, 1);
    assert.equal(page.posted.length, 1);
    assert.equal(page.button('next-btn').disabled, false);
});
