// Your Ouroboroses over SSH (peer_intro.js, own_ouroboroses.js, peer_links_api.js; DESIGN "Circles and Add"): a link
// made from this Mac with an SSH name (`ssh_auto`) is checked against both computers' codes, read again whenever its
// sheet opens; They match confirms both only when the two agree, and an unread code holds confirmation;
// a link accepted by hand stays confirmed on each side by hand. The Channel row and its Reconnect say what happened in
// the owner's words, and Circles repaints a row when the host says its place changed.
import assert from 'node:assert/strict';
import test from 'node:test';

import { initCircles } from '../modules/circles.js';
import { normalizePlacesResponse, readPlaces } from '../modules/consciousness_api.js';
import { createContributionsStore } from '../modules/contributions.js';
import { channelStatusWords, createOwnOuroboroses, ownRowHtml, reconnectAnswer } from '../modules/own_ouroboroses.js';
import { introFailure, introView, openCodeCheck, openIntroduction, ruleSuggestion } from '../modules/peer_intro.js';
import { confirmLink, connectSsh, normalizeChannel, normalizeLink, readLink, readRemoteCode, reconnectLink, revokeLink } from '../modules/peer_links_api.js';
import { NodeStub, setup } from './dashboard_dom_fixture.js';
import { overlayPage } from './helpers/overlay_page.js';
import { shellStack } from './helpers/shell_stack.js';

const strip = (html) => html.replace(/<[^>]+>/g, ' ').replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, '&').replace(/\s+/g, ' ').trim();
const settled = async (rounds = 6) => { for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const UI = { open: '', editing: '', drafts: {}, busy: '', pending: null };
const AT = '2026-11-27T08:00:00+00:00';
const channel = (fields = {}) => ({ state: 'up', since: AT, reason: '', subreason: '', detail: '', next_retry_at: null,
    ...(!fields.subreason && (!fields.state || fields.state === 'up') ? { remote_code_check: 'confirmed', subreason: 'return_check_verified' } : {}),
    ...fields });
const linkRaw = (fields = {}) => ({ link_id: 'lnk-velm', code: '418207', code_check: 'confirmed', peer_install_id: 'install-velm',
    created_at: AT, revoked_at: '', remote_may_start: true, remote_unknown_at: '', transport: 'channel', channel_role: 'opener',
    ssh_alias: 'box-dev', channel: channel(), ...fields });
const placeRaw = (fields = {}) => ({ place_id: 'p-velm', connector: 'ouroboros', provider: 'ouroboros', label: 'Velm', state: 'active',
    account_id: 'install-velm', revision: 3, notes: [{ note_id: 'n1', text: 'Velm is my linked Ouroboros.', author: 'owner', at: AT }],
    wakes: [], owner_accounts: [], peer: { mine: true, may_start: true }, peer_facts: '',
    peer_effective: { messages: true, assignments: true, reason: '' }, rooms: [], last_activity_at: '', link: linkRaw(), ...fields });
const placeOf = (fields) => normalizePlacesResponse({ connectors: [], circles: [], places: [placeRaw(fields)] }).places[0];
const pending = (fields = {}) => placeOf({ state: 'paused', peer_effective: { messages: false, assignments: false, reason: 'code_check_pending' },
    link: linkRaw({ code_check: 'pending', channel: channel({ state: 'stopped', reason: 'code_check_pending' }), ...fields }) });
const refusal = (status, code, extra = {}) => Object.assign(new Error(code), { status, body: { error: code, refusal_code: code, ...extra } });
/** This link's record here as the host reads it now (`GET /api/peer-links/{id}`): waiting, no confirmation in flight. An
 *  automatic check reads it before the code there. */
const hereRaw = (fields = {}) => ({ ...linkRaw({ code_check: 'pending', ssh_auto: true, ssh_pending_step: '' }), place_id: 'p-velm', peer_label: 'Velm', ...fields });
const readHere = (fields = {}) => async (id) => normalizeLink(hereRaw({ link_id: id, ...fields }));

test('Connected and Reconnected require positive proof separately from code confirmation', () => {
    for (const subreason of ['', 'return_check_unreported', 'channel_check_unsupported']) {
        const snapshot = normalizeLink(linkRaw({ channel: channel({ subreason, remote_code_check: 'confirmed' }) }));
        const place = { ...placeOf({}), link: snapshot };
        assert.match(channelStatusWords(place).word, /return path not verified/);
        assert.equal(channelStatusWords(place).reconnect, true);
        assert.match(reconnectAnswer({ check: 'completed', link: snapshot }).text, /return path not verified/);
    }
    const verified = normalizeLink(linkRaw());
    assert.match(channelStatusWords({ ...placeOf({}), link: verified }).word, /^Connected/);
    assert.equal(reconnectAnswer({ check: 'completed', link: verified }).text, 'Reconnected.');
    assert.equal(reconnectAnswer({ check: 'pending', link: verified }).text, 'Checking…');
    const failed = normalizeLink(linkRaw({ channel: channel({ state: 'failed', reason: 'session_closed', subreason: 'channel_reverse_unavailable' }) }));
    assert.equal(channelStatusWords({ ...placeOf({}), link: failed }).word, 'Return path unavailable');
    assert.equal(reconnectAnswer({ check: 'completed', link: failed }).text, 'Return path unavailable');
});

/** A drawn node's words in document order, one space between elements (the fixture's textContent joins them bare). */
const wordsOf = (node) => (node ? [node._text || '', ...(node.children || []).map(wordsOf)].join(' ').replace(/\s+/g, ' ').trim() : '');

/** The real sheet in the fixture's DOM: its title, body and actions as drawn, and a press on a drawn button. */
function sheetPage(t) {
    const env = setup(t);
    const sheet = () => env.document.body.querySelector('.peer-intro-backdrop');
    const html = () => wordsOf(sheet()?.querySelector('[data-intro-body]'));
    const control = (selector) => sheet()?.querySelector(selector) || null;
    const press = async (selector) => {
        const node = control(selector);
        assert.ok(node, `${selector} is drawn`);
        await sheet().fire('click', { target: node });
        await settled();
    };
    return { env, sheet, html, control, press };
}

test('a link names whether it was made from this Mac with an SSH name: only `ssh_auto` says so, never an opener with an alias', () => {
    assert.equal(normalizeLink(linkRaw({ ssh_auto: true })).sshAuto, true);
    assert.equal(normalizeLink(linkRaw()).sshAuto, false, 'a hand-accepted opener keeps its alias and is not automatic');
    assert.equal(placeOf({ link: linkRaw({ ssh_auto: true }) }).link.sshAuto, true, 'the place\'s link carries it for Check the code');
    assert.equal(placeOf({}).link.sshAuto, false);
});

test('reopening a hand-accepted link\'s check reads no code over SSH and confirms and removes only on this side', async (t) => {
    const view = sheetPage(t);
    const calls = [];
    const api = { readRemoteCode: async (id) => { calls.push(['read', id]); return { remoteCode: '418207' }; },
        confirmLink: async (id, options) => { calls.push(['confirm', id, options]); return {}; },
        revokeLink: async (id, options) => { calls.push(['revoke', id, options]); return { revokedAt: AT }; } };
    const manual = pending();  // opener with ssh_alias, accepted by hand: no ssh_auto
    let sheet = openCodeCheck(manual, { api, askConfirm: async () => true });
    await settled();
    assert.match(view.html(), /Confirm there with ouroboros link confirm lnk-velm and confirm here once both show 418 207\./);
    await view.press('[data-intro-match]');
    assert.deepEqual(calls, [['confirm', 'lnk-velm', { confirmRemote: false }]]);
    sheet.close();
    calls.length = 0;
    sheet = openCodeCheck(manual, { api, askConfirm: async () => true });
    await settled();
    await view.press('[data-intro-differ]');
    assert.deepEqual(calls, [['revoke', 'lnk-velm', { revokeRemote: false, expectPending: true }]]);
    sheet.close();
});

test('reopening an SSH-made link\'s check reads the other computer\'s code again; They match waits for it and confirms both', async (t) => {
    const view = sheetPage(t);
    const calls = [];
    let answer;
    const read = new Promise((resolve) => { answer = resolve; });
    const api = { readLink: async (id) => { calls.push(['here', id]); return readHere()(id); },
        readRemoteCode: async (id) => { calls.push(['read', id]); return read; },
        confirmLink: async (id, options) => { calls.push(['confirm', id, options]); return {}; } };
    openCodeCheck(pending({ ssh_auto: true }), { api });
    await settled();
    assert.deepEqual(calls, [['here', 'lnk-velm'], ['read', 'lnk-velm']], 'this link here, then the code there, are read when the sheet opens');
    assert.match(view.html(), /Reading the code on box-dev…/);
    assert.ok(view.control('[data-intro-match]').disabled, 'nothing to compare yet: They match waits');
    await view.press('[data-intro-match]');
    assert.equal(calls.length, 2, 'a press while it reads sends nothing');
    answer({ linkId: 'lnk-velm', remoteCode: '418207', sshAlias: 'box-dev', remoteCodeCheck: 'pending' });
    await settled();
    assert.match(view.html(), /Code here 418 207 Code on box-dev 418 207/);
    assert.ok(!view.control('[data-intro-match]').disabled);
    await view.press('[data-intro-match]');
    assert.deepEqual(calls.at(-1), ['confirm', 'lnk-velm', { confirmRemote: true }]);
});

test('the sheet is one layer over the page: Back waits with it while a confirmation is out, then closes it', async (t) => {
    const layers = shellStack(t);
    const view = sheetPage(t);
    let refuse;
    const sheet = openCodeCheck(pending(), { api: { confirmLink: () => new Promise((_done, fail) => { refuse = fail; }) } });
    await settled();
    await view.press('[data-intro-match]');
    assert.equal(view.control('[role="dialog"]').getAttribute('aria-busy'), 'true');
    layers.back('host-back');
    assert.deepEqual([sheet.closed, layers.size()], [false, 1], 'a held sheet keeps its layer, so Telegram keeps its Back');
    refuse(refusal(409, 'remote_code_mismatch'));
    await settled();
    layers.back('host-back');
    assert.deepEqual([sheet.closed, layers.size()], [true, 0]);
});

test('two codes that differ: They match stays off and the sheet says not to confirm', async (t) => {
    const view = sheetPage(t);
    const calls = [];
    const api = { readLink: readHere(), readRemoteCode: async () => ({ remoteCode: '999000', remoteCodeCheck: 'pending' }), confirmLink: async (id, options) => { calls.push([id, options]); return {}; } };
    openCodeCheck(pending({ ssh_auto: true }), { api });
    await settled();
    assert.match(view.html(), /Code here 418 207 Code on box-dev 999 000/);
    assert.match(view.html(), /The codes differ\. Do not confirm: choose They differ to remove the link\./);
    assert.ok(view.control('[data-intro-match]').disabled);
    await view.press('[data-intro-match]');
    assert.deepEqual(calls, []);
});

test('an unread automatic code keeps its diagnostic and offers Retry before confirmation', async (t) => {
    const view = sheetPage(t);
    const calls = [];
    let reads = 0;
    const api = {
        readLink: readHere(),
        readRemoteCode: async () => {
            reads += 1;
            if (reads === 1) throw refusal(502, 'remote_code_unreadable', { detail: 'box-dev answered without a code', ssh_detail: 'usage: ouroboros link …' });
            return { remoteCode: '418207', remoteCodeCheck: 'pending' };
        },
        confirmLink: async (id, options) => { calls.push([id, options]); return {}; },
    };
    const sheet = openCodeCheck(pending({ ssh_auto: true }), { api });
    await settled();
    const text = view.html();
    assert.match(text, /Could not read the code on box-dev\./);
    assert.ok(view.control('[data-intro-retry]'), 'Retry beside the reason');
    assert.match(view.sheet().querySelector('[data-intro-body]').querySelector('.ui-result-details').textContent, /usage: ouroboros link/,
        'the raw reply only behind Details');
    assert.doesNotMatch(text, /both sides|both computers/, 'one code shown: no claim about both');
    assert.doesNotMatch(text, /Confirm there with/);
    assert.equal(wordsOf(view.control('[data-intro-differ]')), 'Remove here');
    assert.equal(view.control('[data-intro-match]').disabled, true);
    await view.press('[data-intro-match]');
    assert.deepEqual(calls, []);
    await view.press('[data-intro-retry]');
    assert.equal(reads, 2);
    assert.match(view.html(), /Code here 418 207 Code on box-dev 418 207/);
    await view.press('[data-intro-match]');
    assert.deepEqual(calls, [['lnk-velm', { confirmRemote: true }]]);
    sheet.close();
});

test('Connect that brought no code from there never says both; the code step offers Retry for it', async (t) => {
    const view = sheetPage(t);
    let reads = 0;
    const api = {
        connectSsh: async () => ({ link: normalizeLink(linkRaw({ code_check: 'pending', ssh_auto: true, channel: channel({ state: 'starting' }) })), remoteCode: '', sshAlias: 'box-dev' }),
        // Retry reads the link here first: the record Connect made (no place in this reply), no confirmation in flight.
        readLink: async () => normalizeLink(linkRaw({ code_check: 'pending', ssh_auto: true, ssh_pending_step: '' })),
        readRemoteCode: async () => { reads += 1; return { remoteCode: '418207', remoteCodeCheck: 'pending' }; },
    };
    // The rule's field measures its height (a style) and keeps the caret (a range): the fixture's nodes lack both.
    Object.defineProperty(NodeStub.prototype, 'style', { configurable: true, get() { return (this._style ||= { setProperty() {} }); } });
    NodeStub.prototype.setSelectionRange = function () {};
    t.after(() => { delete NodeStub.prototype.style; delete NodeStub.prototype.setSelectionRange; });
    openIntroduction({ api });
    const form = view.sheet();
    // Compose by the sheet's own handlers: the SSH name and the one choice, then Connect.
    const typed = (selector, value) => { const field = form.querySelector(selector); field.value = value; field.selectionStart = field.selectionEnd = value.length; return form.fire('input', { target: field }); };
    await typed('[data-intro-ssh]', 'box-dev');
    await view.press('[data-effort-value="private"]');
    await view.press('[data-intro-go]');
    const text = view.html();
    assert.match(text, /Code here 418 207/);
    assert.doesNotMatch(text, /both sides|both computers/);
    assert.match(text, /Could not read the code on box-dev\./);
    await view.press('[data-intro-retry]');
    assert.equal(reads, 1);
    assert.match(view.html(), /Code here 418 207 Code on box-dev 418 207/);
});

test('two matching codes: each is shown once, and one sentence says They match starts the link on both computers', () => {
    const link = { linkId: 'lnk-velm', name: 'Velm', code: '418207', remoteCode: '418207', remoteCodeCheck: 'pending', sshAlias: 'box-dev', autoSsh: true, seed: 'install-velm' };
    const view = introView({ step: 'code', link, form: {} });
    const text = strip(view.body);
    assert.equal((text.match(/418 207/g) || []).length, 2, text);
    const sentences = [...view.body.matchAll(/<p[^>]*>([^<]*)<\/p>/g)].flatMap((paragraph) => paragraph[1].split(/(?<=\.)\s+/));
    const starts = sentences.filter((sentence) => /\bstarts?\b/.test(sentence) && /\blink\b/.test(sentence));
    assert.deepEqual(starts, ['Choosing They match starts the link on both computers.'], text);
});

test('the SSH path says before Connect that this Ouroboros can then ask the other for work there; without it, the other side decides', () => {
    const form = { mode: 'invite', name: 'Velm', sshAlias: '', rule: ruleSuggestion({ name: 'Velm' }), ruleEdited: false, mayStart: true, invite: '', preview: null, previewError: '' };
    assert.match(strip(introView({ step: 'compose', form }).body), /The other side decides whether you can ask for work there\./);
    const ssh = strip(introView({ step: 'compose', form: { ...form, sshAlias: 'box-dev' } }).body);
    assert.match(ssh, /Connect also lets this Ouroboros ask Velm for work there; you can turn that off in Circles on box-dev\./);
    assert.doesNotMatch(ssh, /The other side decides/);
});

test('the rule becomes the place\'s first note, so its field keeps to a note\'s 2000 characters on both paths', () => {
    const form = { mode: 'invite', name: 'Velm', sshAlias: '', rule: ruleSuggestion({ name: 'Velm' }), ruleEdited: false, mayStart: true, invite: '', preview: null, previewError: '' };
    for (const sshAlias of ['', 'box-dev']) {
        assert.match(introView({ step: 'compose', form: { ...form, sshAlias } }).body, /<textarea [^>]*maxlength="2000"[^>]*data-intro-rule/, sshAlias || 'this computer');
    }
});

test('a receiver\'s closed row says its letters door is listening, never Connected; a quiet cause still says why', () => {
    const receiver = placeOf({ label: 'Mac', link: linkRaw({ channel_role: 'receiver', ssh_alias: '', channel: channel({ state: 'listening' }) }) });
    const row = ownRowHtml(receiver, UI);
    assert.match(row, /data-tone="ok">Letters door listening</);
    assert.doesNotMatch(row, />Connected</);
    const quiet = placeOf({ label: 'Mac', quiet: { cause: 'off', word: 'Hears only · consciousness off', note: '' },
        link: linkRaw({ channel_role: 'receiver', ssh_alias: '', channel: channel({ state: 'listening' }) }) });
    assert.match(ownRowHtml(quiet, UI), /data-tone="muted">Hears only · consciousness off</);
});

test('a channel whose reachability is unknown says so, never Connected; with no SSH name there is no Reconnect', () => {
    const unchecked = placeOf({ link: linkRaw({ ssh_alias: '', channel: channel({ state: 'unknown', reason: 'not_checked' }) }) });
    const words = channelStatusWords(unchecked);
    assert.equal(words.word, 'Reachability unknown');
    assert.equal(words.reconnect, false);
    assert.doesNotMatch(ownRowHtml(unchecked, UI), />Connected</);
    assert.match(ownRowHtml(unchecked, UI), /data-tone="muted">Reachability unknown</);
    assert.doesNotMatch(ownRowHtml(unchecked, { ...UI, open: 'p-velm' }), /data-own-act="reconnect"/);
    const elsewhere = placeOf({ link: linkRaw({ channel: channel({ state: 'unknown', reason: 'not_owner_process' }) }) });
    assert.equal(channelStatusWords(elsewhere).word, 'Reachability unknown');
    assert.match(ownRowHtml(elsewhere, { ...UI, open: 'p-velm' }), /data-own-act="reconnect"/, 'with an SSH name the host can try');
});

test('Pause holds letters, shows the observed channel separately and never reports a Stop receipt; Reconnect only where the channel needs it', () => {
    const cases = [
        [channel({ state: 'up', remote_code_check: 'confirmed', subreason: 'return_check_verified' }), 'Channel open', false],
        [channel({ state: 'up', last_check: 'failed' }), 'Last check failed', true],
        [channel({ state: 'waiting_owner', reason: 'auth_required', detail: 'Permission denied (publickey).' }), 'SSH to box-dev needs sign-in', true],
        [channel({ state: 'stopped', reason: 'not_started' }), 'Channel stopped', true],
        [channel({ state: 'stopped', reason: 'switch_unreadable' }), 'Channel stopped', true],
        [channel({ state: 'stopped', reason: 'panic' }), 'Stopped by Panic', false],
    ];
    for (const [observed, word, retry] of cases) {
        const paused = placeOf({ state: 'paused', link: linkRaw({ channel: observed }) });
        assert.equal(channelStatusWords(paused).word, word);
        const row = ownRowHtml(paused, { ...UI, open: 'p-velm' });
        assert.match(row, /Letters are paused\. If the channel is reachable, you can still stop work you sent and check whether it stopped\./);
        assert.doesNotMatch(row, />Work stopped</);
        assert.equal(/data-own-act="reconnect"/.test(row), retry, word);
    }
});

test('the new refusals of the SSH doors in the owner\'s words: the other computer by its name, never «local»', () => {
    const on = { alias: 'box-dev' };
    const words = (code, extra = {}) => introFailure(refusal(extra.status || 502, code, extra), on);
    assert.match(words('remote_door_not_running'), /box-dev/);
    assert.doesNotMatch(words('remote_door_not_running'), /local/i);
    assert.equal(words('remote_cli_failed'), 'The ouroboros command on box-dev failed.');
    assert.equal(words('remote_cli_output_too_large'), 'The reply from box-dev was too long to read.');
    assert.equal(words('remote_code_mismatch', { status: 409 }), 'The codes differ, so this computer did not confirm the link.');
    assert.equal(words('remote_code_unreadable'), 'Could not read the code on box-dev.');
    assert.equal(words('remote_link_missing', { status: 409 }), 'The introduction was withdrawn on box-dev.');
    assert.equal(words('not_ssh_auto', { status: 409 }), 'This link does not have an automatic code check on this computer.');
    assert.equal(words('link_not_pending', { status: 409 }), 'This link is no longer waiting for its code check.');
    assert.equal(introFailure(refusal(503, 'peer_door_not_running')), 'The local letters door is not running.', 'only this computer\'s own door is local');
});

/** The block on a page of the fixture: its rows drawn by its own html(), its results written after each paint. */
function blockPage(t, places, writes) {
    const env = setup(t);
    globalThis.CSS = { escape: String };
    const body = new NodeStub();
    env.mount.appendChild(body);
    let own = null;
    const paint = () => { body.innerHTML = own.html(places()); own.painted(); };
    own = createOwnOuroboroses(body, { places, paint, refresh: async () => {}, openIntro: () => {}, openCodeCheck: () => {},
        openConversation: () => {}, writes });
    t.after(() => own.dispose());
    own.reveal('p-velm');
    paint();
    const press = async (selector) => { await body.fire('click', { target: body.querySelector(selector) }); await settled(); };
    const said = (slot) => body.querySelector(`[data-own-result="${slot}"]`);
    return { body, own, press, said, paint };
}

test('Reconnect refused: Panic, an unreadable switch, a removed link and one the other side forgot each say so; none reads as an edit conflict', async (t) => {
    const broken = placeOf({ link: linkRaw({ channel: channel({ state: 'failed', reason: 'host_unreachable', detail: 'No route to host' }) }) });
    const cases = [
        [refusal(409, 'panic_active'), /Panic/],
        [refusal(401, 'link_unknown'), /removed/i],
        [refusal(409, 'link_remote_unknown'), /no longer knows this link/],
        [refusal(409, 'peer_channel_refused'), /already starting or stopping/],
        [refusal(503, 'switch_unreadable'), /Could not read whether Panic holds here/],
        [refusal(409, 'place_gone'), /disconnected here/],
    ];
    for (const [error, words] of cases) {
        const page = blockPage(t, () => [broken], { reconnectLink: async () => { throw error; } });
        await page.press('[data-own-act="reconnect"]');
        const line = page.said('p-velm:channel');
        assert.match(line.textContent, words, error.body.refusal_code);
        assert.doesNotMatch(line.textContent, /Changed elsewhere/, error.body.refusal_code);
        assert.equal(line.dataset.tone, 'warn', `${error.body.refusal_code}: the owner's own next step, not a failure`);
        page.own.dispose();
    }
    // An answer in the server's own sentence stays its words, whoever it names (setResult's authored span).
    const page = blockPage(t, () => [broken], { reconnectLink: async () => { throw refusal(502, 'other', { error: 'Quill 7 did not answer' }); } });
    await page.press('[data-own-act="reconnect"]');
    const [said] = page.said('p-velm:channel').children;
    assert.deepEqual([said.textContent, said.dataset.i18nAuthored], ['Quill 7 did not answer.', '']);
});

test('the translator is asked for a linked row\'s and the introduction\'s words, never for a name, an SSH name or an answer', (t) => {
    const named = placeOf({ label: 'Settings', link: linkRaw({ ssh_alias: 'quill-7', channel: channel({ state: 'failed', reason: 'host_unreachable', detail: 'Quill 7: no route' }) }) });
    const page = overlayPage(t);
    const row = page.draw(ownRowHtml(named, { ...UI, open: 'p-velm' }));
    assert.equal(row.querySelector('.own-name').textContent, 'Settings');
    assert.match(row.querySelector('summary').getAttribute('aria-label'), /^Settings: Cannot reach quill-7/);
    // A check held after an answer that named someone in the server's own words.
    page.draw(introView({ step: 'code', link: { ...named.link, name: 'Settings', seed: 'x', autoSsh: true, sshPendingStep: 'confirm' },
        form: {}, remoteRead: 'failed', remoteError: 'Quill 7 did not answer' }).body);
    assert.deepEqual(page.asked().filter((key) => /quill/i.test(key)), []);
    for (const key of ['Requests from {name}', 'Cannot reach {alias}', 'Open conversation', 'Check again']) assert.ok(page.asked().includes(key), key);
});

test('on Pause, Reconnect after SSH asked for a sign-in retries only the channel: no place edit, the link stays paused', async (t) => {
    const signin = placeOf({ state: 'paused', link: linkRaw({ channel: channel({ state: 'waiting_owner', reason: 'auth_required',
        detail: 'velm@box-dev: Permission denied (publickey).' }) }) });
    const asked = [], edits = [];
    const page = blockPage(t, () => [signin], {
        reconnectLink: async (id) => { asked.push(id); return { ok: true, check: 'completed', link: normalizeLink(linkRaw({ channel: channel() })) }; },
        updatePlace: async (...args) => { edits.push(args); return {}; },
    });
    assert.match(wordsOf(page.body), /Letters are paused\./);
    await page.press('[data-own-act="reconnect"]');
    assert.deepEqual([asked, edits], [['lnk-velm'], []]);
    assert.equal(page.said('p-velm:channel').textContent, 'Reconnected.');
});

test('on Pause, an unreadable switch refuses Reconnect in words; a channel without an SSH name offers none', async (t) => {
    const stopped = placeOf({ state: 'paused', link: linkRaw({ channel: channel({ state: 'stopped', reason: 'switch_unreadable' }) }) });
    const asked = [], edits = [];
    const page = blockPage(t, () => [stopped], { reconnectLink: async (id) => { asked.push(id); throw refusal(503, 'switch_unreadable'); },
        updatePlace: async (...args) => { edits.push(args); return {}; } });
    await page.press('[data-own-act="reconnect"]');
    assert.deepEqual([asked, edits], [['lnk-velm'], []]);
    const line = page.said('p-velm:channel');
    assert.match(line.textContent, /Could not read whether Panic holds here\. Try Reconnect again\./);
    assert.equal(line.dataset.tone, 'warn');
    assert.match(wordsOf(page.body), /Letters are paused\./);
    const noAlias = placeOf({ state: 'paused', link: linkRaw({ ssh_alias: '',
        channel: channel({ state: 'stopped', reason: 'not_started' }) }) });
    assert.doesNotMatch(ownRowHtml(noAlias, { ...UI, open: 'p-velm' }), /data-own-act="reconnect"/, 'no SSH name, no Reconnect');
});

test('a rule saved over a newer revision still says Changed elsewhere and keeps the draft', async (t) => {
    let observed = placeOf({});
    const page = blockPage(t, () => [observed], { updatePlace: async () => {
        throw Object.assign(new Error('place_revision_conflict'), { status: 409, body: { ok: false, code: 'place_revision_conflict',
            place: { revision: 4, notes: [{ note_id: 'n2', text: 'Rule from elsewhere', author: 'owner' }] } } });
    } });
    await page.press('[data-own-act="edit-rule"]');
    const field = page.body.querySelector('[data-own-draft="p-velm"]');
    field.value = 'My draft';
    await page.body.fire('input', { target: field });
    observed = placeOf({ revision: 3 });
    await page.press('[data-own-act="save-rule"]');
    assert.match(page.said('p-velm:rule').textContent, /^Changed elsewhere; your text is kept\./);
});

test('Reconnect answered: the result says the channel\'s state as the host left it, never a blanket Checked', async (t) => {
    const broken = placeOf({ link: linkRaw({ channel: channel({ state: 'failed', reason: 'host_unreachable' }) }) });
    const after = (state, fields = {}) => ({ ok: true, link: normalizeLink(linkRaw({ channel: channel({ state, ...fields }) })) });
    const cases = [
        [after('up', { remote_code_check: 'confirmed', subreason: 'return_check_verified' }), 'Reconnected.', 'ok'],
        [after('starting'), 'Still connecting.', 'muted'],
        [after('stopped', { reason: 'panic' }), 'Stopped by Panic.', 'muted'],
        [after('stopped', { reason: 'paused' }), 'Channel stopped.', 'muted'],
        [after('waiting_owner', { reason: 'auth_required' }), 'Needs SSH sign-in.', 'warn'],
        [after('failed', { reason: 'host_unreachable' }), 'Still offline.', 'danger'],
        [{ ok: true, link: null }, 'The channel state could not be read.', 'warn'],
    ];
    for (const [answer, words, tone] of cases) {
        const page = blockPage(t, () => [broken], { reconnectLink: async () => answer });
        await page.press('[data-own-act="reconnect"]');
        const line = page.said('p-velm:channel');
        assert.equal(line.textContent, words, words);
        assert.equal(line.dataset.tone, tone, words);
        page.own.dispose();
    }
});

test('an open Circles page repaints a row when the host says its place changed (extension_lifecycle place_changed)', async (t) => {
    const env = setup(t);
    NodeStub.prototype.scrollIntoView = function () {};
    t.after(() => { delete NodeStub.prototype.scrollIntoView; });
    globalThis.CSS = { escape: String };
    env.mount.innerHTML = '<div id="content"></div>';
    let current = { connectors: [], circles: [], places: [placeRaw()] };
    let reads = 0;
    const store = createContributionsStore({ client: { uiContributions: async () => ({}) } });
    const detach = store.attach({ ws: env.ws, target: null });
    const circles = initCircles({ state: { activePage: 'circles' }, showPage: async () => true,
        read: async () => { reads += 1; return normalizePlacesResponse(current); }, readStatus: async () => ({}), readModels: async () => ({ items: [] }),
        contributions: store });
    t.after(() => { circles.destroy(); detach(); store.destroy(); });
    await settled();
    const row = () => wordsOf(env.mount.querySelector('[data-own-row="p-velm"]'));
    assert.match(row(), /Connected/);
    const before = reads;
    current = { ...current, places: [placeRaw({ link: linkRaw({ channel: channel({ state: 'failed', reason: 'host_unreachable' }) }) })] };
    env.ws.emit('extension_lifecycle', { skill: 'ouroboros', action: 'place_changed', data: { place_id: 'p-velm' } });
    await settled();
    assert.equal(reads, before + 1, 'one read of the places');
    assert.match(row(), /Cannot reach box-dev/);
    assert.doesNotMatch(row(), /Connected/);
});

test('an unreachable letters door there is named as that door, never as Ouroboros there not running', () => {
    const place = placeOf({ link: linkRaw({ channel: channel({ state: 'failed', reason: 'remote_door_unreachable', subreason: 'probe_failed',
        detail: 'connect to door.sock: No such file or directory' }) }) });
    const words = channelStatusWords(place);
    assert.equal(words.word, 'Letters door on box-dev unreachable');
    assert.equal(words.next, 'Restart Ouroboros on box-dev, then Reconnect.');
    const closed = ownRowHtml(place, UI), open = ownRowHtml(place, { ...UI, open: 'p-velm' });
    assert.match(closed, /data-tone="warn">Letters door on box-dev unreachable</);
    for (const html of [closed, open]) assert.doesNotMatch(strip(html), /not running/i);
    assert.match(open, /data-own-act="reconnect"/, 'Reconnect stays for when it is back');
});

test('a forward list the Windows audit could not confirm is not called the SSH config adding forwards', () => {
    const failed = (subreason, detail) => channelStatusWords(placeOf({ link: linkRaw({ channel: channel({ state: 'failed',
        reason: 'ssh_config_forwards', subreason, detail }) }) }));
    const unconfirmed = failed('forwards_unconfirmed', 'could not confirm the forward list: debug1: Local forwarding listening on 127.0.0.1 port 50111 (IPv4)');
    assert.equal(unconfirmed.word, 'SSH forwards unconfirmed');
    assert.match(unconfirmed.detail, /^could not confirm the forward list/);
    assert.equal(failed('verbose_audit', 'debug1: Local connections to LOCALHOST:1080 forwarded to remote address socks:0').word,
        'SSH config adds forwards');
});

test('a link to a Windows computer: its refusals in the owner\'s words, in the sheet and on its row', () => {
    for (const [code, status, own] of [
        ['remote_shell_unsupported', 422, /^SSH on win-pc opens Git Bash.*cmd\.exe or PowerShell/],
        ['peer_cert_mismatch', 502, /^The letters door on win-pc has another certificate.*Introduce that Ouroboros again\.$/],
        ['peer_door_tls_invalid', 503, /letters door/],
        ['forwarding_refused', 502, /AllowTcpForwarding or AllowStreamLocalForwarding/],
        ['peer_door_unsupported', 501, /another computer/],
    ]) {
        const words = (extra = {}) => introFailure(refusal(status, code, extra), { alias: 'win-pc' });
        assert.match(words(), own, code);
        assert.equal(words({ detail: 'What the server found.' }), 'What the server found.', `${code}: the server\'s own sentence first`);
        assert.doesNotMatch(words(), /macOS or Linux|Unix-socket|start Connect from/, code);
    }
    const failed = (reason, subreason = '', detail = '') => channelStatusWords(placeOf({ link: linkRaw({ channel: channel({ state: 'failed',
        reason, subreason, detail }) }) }));
    assert.equal(failed('forwarding_refused', 'return_port_refused').word, 'SSH forwarding refused');
    const changed = failed('peer_cert_mismatch', '', 'raw');
    assert.deepEqual([changed.word, changed.next, changed.tone, changed.detail],
        ['Letters door on box-dev has another certificate', 'Introduce that Ouroboros again.', 'error', 'raw']);
    const exposed = failed('session_closed', 'gateway_ports_exposed', 'port 40123 is not proven to listen on loopback only');
    assert.equal(exposed.word, 'Return port may be open to the network');
    assert.match(exposed.next, /GatewayPorts no.*box-dev/);
    assert.equal(failed('session_closed', 'channel_return_unverified').word, 'Return path not verified');
    assert.equal(failed('session_closed', 'peer_door_tls_invalid').word, 'The key of this computer’s letters door cannot be used');
    assert.equal(failed('session_closed', 'peer_door_bind_failed').word, 'Letters door not running');
    // The host's door took another port and could not be asked for it: what to do is the server's sentence.
    const unasked = failed('remote_door_unreachable', 'remote_shell_unsupported', 'SSH on box-dev opens Git Bash.');
    assert.deepEqual([unasked.word, unasked.next, unasked.detail], ['Letters door on box-dev unreachable', 'SSH on box-dev opens Git Bash.', '']);
});

for (const [status, code] of [[502, 'peer_cert_mismatch'], [503, 'peer_door_tls_invalid'], [503, 'peer_door_bind_failed'],
    [422, 'remote_shell_unsupported']]) {
    test(`Connect refused with ${code} created nothing: the entered form and Connect stay`, async (t) => {
        const view = sheetPage(t), url = '/api/peer-links/connect-ssh';
        view.env.routes.set(url, json(status, { error: code, refusal_code: code }));
        await readyToConnect(t, view, { api: { connectSsh } });
        await view.press('[data-intro-go]');
        assert.equal(view.control('[data-intro-ssh]').getAttribute('value'), 'box-dev');
        assert.equal(view.control('[data-intro-go]').disabled, false);
        assert.doesNotMatch(view.html(), /Could not confirm whether the link was created/);
        assert.deepEqual(view.env.calls, [url]);
    });
}

test('this computer\'s letters door that did not start says so with the host\'s error behind Details, never Reachability unknown', () => {
    for (const role of ['opener', 'receiver']) {
        const place = placeOf({ link: linkRaw({ channel_role: role, ssh_alias: role === 'opener' ? 'box-dev' : '',
            channel: channel({ state: 'stopped', reason: 'door_not_running', error_code: 'peer_door_bind_failed', detail: 'Address already in use' }) }) });
        const words = channelStatusWords(place);
        assert.deepEqual([words.word, words.tone, words.reconnect], ['Letters door not running', 'error', false], role);
        assert.equal(words.next, 'Restart Ouroboros to open it again.', role);
        assert.match(ownRowHtml(place, UI), /data-tone="error">Letters door not running</, role);
        const open = ownRowHtml(place, { ...UI, open: 'p-velm' });
        assert.match(open, /<pre class="ui-result-details" data-i18n-skip>peer_door_bind_failed: Address already in use<\/pre>/, role);
        assert.doesNotMatch(strip(open), /Reachability unknown|Channel stopped|Connected/, role);
        assert.doesNotMatch(open, /data-own-act="reconnect"/, `${role}: its own door refuses Reconnect`);
    }
    // Outside the process that owns the door nothing is known: that stays Reachability unknown.
    const elsewhere = placeOf({ link: linkRaw({ channel: channel({ state: 'unknown', reason: 'not_owner_process' }) }) });
    assert.equal(channelStatusWords(elsewhere).word, 'Reachability unknown');
});

test('waiting for its code check, the introduction\'s live tunnel shows as it stands and never reads Connected', () => {
    const open = (place) => ownRowHtml(place, { ...UI, open: 'p-velm' });
    const up = pending({ ssh_auto: true, channel: channel({ state: 'up', reason: 'code_check_pending' }) });
    assert.equal(channelStatusWords(up).word, 'Channel open');
    assert.match(ownRowHtml(up, UI), /data-tone="warn">Waiting for your check</);
    assert.match(strip(open(up)), /starts after you check the code on both sides\. Channel Channel open/);
    for (const html of [ownRowHtml(up, UI), open(up)]) assert.doesNotMatch(strip(html), /Connected/);
    assert.doesNotMatch(open(up), /data-own-act="reconnect"/, 'Reconnect waits for the check');
    const signin = pending({ ssh_auto: true, channel: channel({ state: 'waiting_owner', reason: 'code_check_pending', detail: 'Permission denied (publickey).' }) });
    assert.match(strip(open(signin)), /Channel SSH to box-dev needs sign-in SSH needs your sign-in\./);
    assert.doesNotMatch(strip(open(pending({ ssh_auto: true }))), /Channel (Channel|Waiting)/, 'a stopped tunnel adds no row to the sentence');
});

test('a refused Reconnect leaves one Details in the Channel row, the shared part, with the refusal\'s raw reply and the channel\'s', async (t) => {
    const waiting = placeOf({ link: linkRaw({ channel: channel({ state: 'waiting_owner', reason: 'auth_required', detail: 'velm@box-dev: Permission denied (publickey).' }) }) });
    const page = blockPage(t, () => [waiting], { reconnectLink: async () => { throw refusal(409, 'panic_active', { detail: 'Panic stop is still in progress' }); } });
    const details = () => page.body.querySelectorAll('summary').filter((summary) => summary.textContent === 'Details');
    assert.equal(details().length, 1, 'the channel\'s own');
    await page.press('[data-own-act="reconnect"]');
    assert.match(page.said('p-velm:channel').textContent, /^Panic is still in effect here\./);
    assert.equal(details().length, 1, 'one Details after the refusal');
    const raw = page.body.querySelectorAll('.ui-result-details');
    assert.equal(raw.length, 1);
    assert.ok(page.said('p-velm:channel').contains(raw[0]), 'under the refusal it explains');
    assert.match(raw[0].textContent, /panic_active: Panic stop is still in progress/);
    assert.match(raw[0].textContent, /velm@box-dev: Permission denied \(publickey\)\./, 'the channel\'s raw reply stays reachable');
});

test('a legacy code refusal cannot prove confirmation on an automatic link', async (t) => {
    for (const where of ['read', 'confirm']) {
        const view = sheetPage(t);
        const calls = [];
        const already = refusal(409, 'remote_link_confirmed', { detail: 'This link was already confirmed on box-dev.' });
        const api = {
            readLink: readHere(),
            readRemoteCode: async () => { if (where === 'read') throw already; return { remoteCode: '418207', remoteCodeCheck: 'pending' }; },
            confirmLink: async (id, options) => { calls.push([id, options]); if (options.confirmRemote) throw already; return {}; },
        };
        const sheet = openCodeCheck(pending({ ssh_auto: true }), { api });
        await settled();
        if (where === 'confirm') await view.press('[data-intro-match]');  // both codes read: confirm both
        const text = view.html();
        assert.match(text, /Code here 418 207/, where);
        assert.match(text, /reported confirmation without a readable code\./, where);
        assert.doesNotMatch(text, /Confirm here|Confirm there/, where);
        assert.ok(view.control('[data-intro-retry]'), where);
        assert.equal(view.control('[data-intro-match]').disabled, true, where);
        await view.press('[data-intro-match]');
        assert.deepEqual(calls, where === 'read' ? [] : [['lnk-velm', { confirmRemote: true }]], where);
        assert.equal(sheet.closed, false, where);
        sheet.close();
    }
});

test('withdrawn on the other computer: the sheet says so and offers Remove link here and Introduce again with its names', async (t) => {
    for (const code of ['remote_link_missing', 'remote_link_revoked']) {
        const view = sheetPage(t);
        const calls = [], asked = [];
        const api = { readLink: readHere(), readRemoteCode: async () => { throw refusal(409, code); },
            revokeLink: async (id, options) => { calls.push([id, options]); return { revokedAt: AT }; } };
        const sheet = openCodeCheck(pending({ ssh_auto: true }), { api, askConfirm: async (dialog) => { asked.push(dialog.body); return true; } });
        await settled();
        assert.match(view.html(), /The introduction was withdrawn on box-dev\. Remove this link here, then introduce Velm again\./, code);
        assert.equal(view.control('[data-intro-match]'), null, `${code}: nothing to confirm`);
        assert.equal(view.control('[data-intro-retry]'), null, `${code}: reading again cannot bring it back`);
        await view.press('[data-intro-remove]');
        assert.match(asked[0], /withdrawn on box-dev/, code);
        assert.deepEqual(calls, [['lnk-velm', { revokeRemote: false, expectPending: true }]], `${code}: removed here only`);
        assert.ok(sheet.closed, code);
    }
    const view = sheetPage(t), removed = [];
    Object.defineProperty(NodeStub.prototype, 'style', { configurable: true, get() { return (this._style ||= { setProperty() {} }); } });
    t.after(() => { delete NodeStub.prototype.style; });
    openCodeCheck(pending({ ssh_auto: true }), { api: { readLink: readHere(), readRemoteCode: async () => { throw refusal(409, 'remote_link_revoked'); },
        revokeLink: async (id, options) => { removed.push([id, options]); return { revokedAt: AT }; } } });
    await settled();
    await view.press('[data-intro-again]');
    assert.deepEqual(removed, [['lnk-velm', { revokeRemote: false, expectPending: true }]], 'the withdrawn introduction\'s record on this side goes first, and only here');
    assert.equal(view.control('[data-intro-name]').getAttribute('value'), 'Velm');
    assert.equal(view.control('[data-intro-ssh]').getAttribute('value'), 'box-dev');
    assert.equal(wordsOf(view.control('[data-intro-go]')), 'Connect');
});

test('They differ confirmed local removal, not remote removal: the sheet offers to check there and keeps the refusal in Details', async (t) => {
    const view = sheetPage(t);
    view.env.routes.set('/api/peer-links/lnk-velm/revoke', { ok: true, status: 200,
        json: async () => ({ ...linkRaw({ code_check: 'pending', revoked_at: AT }), place_id: 'p-velm', remote_revoked: false, remote_refusal_code: 'host_unreachable' }) });
    const changed = [];
    const sheet = openCodeCheck(pending({ ssh_auto: true }), { api: { readLink: readHere(), readRemoteCode: async () => ({ remoteCode: '999000' }), revokeLink },
        askConfirm: async () => true, onChanged: (id) => changed.push(id) });
    await settled();
    await view.press('[data-intro-differ]');
    assert.ok(!sheet.closed, 'the sheet stays to say what happened');
    assert.equal(wordsOf(view.sheet().querySelector('#peer-intro-title')), 'Link removed here');
    assert.match(view.html(), /Removal on box-dev wasn’t confirmed\. Check Circles on box-dev and remove the link if it is still listed\./);
    assert.match(view.control('.ui-result-details').textContent, /host_unreachable/);
    assert.deepEqual(changed, ['p-velm'], 'its row reads again');
    await view.press('[data-intro-close]');
    assert.ok(sheet.closed);
    // Removed on both: nothing to say, the sheet closes.
    const both = sheetPage(t);
    const done = openCodeCheck(pending({ ssh_auto: true }), { api: { readLink: readHere(), readRemoteCode: async () => ({ remoteCode: '999000' }),
        revokeLink: async () => ({ revokedAt: AT, remoteRevoked: true, remoteRefusalCode: '' }) }, askConfirm: async () => true });
    await settled();
    await both.press('[data-intro-differ]');
    assert.ok(done.closed);
});

const json = (status, value) => ({ ok: status < 400, status, json: async () => value });
const NEWER = '2026-11-27T08:00:01+00:00';
const RECOVERED = '2026-11-27T08:00:02+00:00';
const pendingRaw = (id = 'lnk-velm') => linkRaw({ link_id: id, place_id: 'p-velm', peer_label: 'Velm', code_check: 'pending', ssh_auto: true });

async function readyToConnect(t, view, options) {
    Object.defineProperty(NodeStub.prototype, 'style', { configurable: true, get() { return (this._style ||= { setProperty() {} }); } });
    NodeStub.prototype.setSelectionRange = function () {};
    t.after(() => { delete NodeStub.prototype.style; delete NodeStub.prototype.setSelectionRange; });
    const sheet = openIntroduction(options);
    const field = view.control('[data-intro-ssh]');
    field.value = 'box-dev'; field.selectionStart = field.selectionEnd = field.value.length;
    await view.sheet().fire('input', { target: field });
    await view.press('[data-effort-value="private"]');
    return sheet;
}

for (const reply of ['lost reply', 'unreadable success', 'explicit unconfirmed remote removal']) {
    test(`D2-A2: local removal alone leaves a peer check after ${reply}`, async (t) => {
        const view = sheetPage(t), routes = view.env.routes, changed = [];
        const removed = { ...pendingRaw(), revoked_at: NEWER, state: 'paused' };
        const url = '/api/peer-links/lnk-velm';
        const replies = { 'lost reply': new TypeError('Failed to fetch'), 'unreadable success': json(200, {}),
            'explicit unconfirmed remote removal': json(200, { ...removed, remote_revoked: false, remote_refusal_code: 'response_interrupted' }) };
        routes.set(`${url}/revoke`, replies[reply]);
        let reads = 0;  // the sheet opens on the waiting link; the reads after the removal find it removed
        routes.set(url, () => json(200, { link: reads++ === 0 ? hereRaw() : removed }));
        const sheet = openCodeCheck(pending({ ssh_auto: true }), {
            api: { readRemoteCode: async () => ({ remoteCode: '999000' }), revokeLink, readLink },
            askConfirm: async () => true, onChanged: (id) => changed.push(id),
        });
        await settled();
        await view.press('[data-intro-differ]');
        assert.deepEqual(view.env.calls, reply === 'explicit unconfirmed remote removal' ? [url, `${url}/revoke`] : [url, `${url}/revoke`, url]);
        assert.deepEqual(changed, ['p-velm']);
        assert.equal(sheet.closed, false, 'only the local result is certain');
        assert.equal(wordsOf(view.control('#peer-intro-title')), 'Link removed here');
        assert.match(view.html(), /Check Circles on box-dev/);
        assert.doesNotMatch(view.html(), /but not on box-dev/);
        assert.equal(view.control('[data-intro-differ]'), null, 'no redundant second revoke');
    });
}

test('D2-A3: Reconnect failure survives unchanged reads but leaves the row after a newer connected observation', async (t) => {
    const failure = channel({ state: 'failed', since: NEWER, reason: 'host_unreachable', detail: 'No route to host' });
    let observed = placeOf({ link: linkRaw({ channel: channel({ ...failure, since: AT }) }) });
    const page = blockPage(t, () => [observed], {
        reconnectLink: async () => ({ ok: true, check: 'completed', link: normalizeLink(linkRaw({ channel: failure })) }),
    });
    await page.press('[data-own-act="reconnect"]');
    assert.match(page.said('p-velm:channel').textContent, /Still offline/);
    observed = placeOf({ revision: 4, link: linkRaw({ channel: channel({ since: '2026-11-27T07:59:59+00:00' }) }) });
    page.paint();
    assert.match(page.said('p-velm:channel').textContent, /Still offline/, 'a different but older projection does not erase the outcome');
    assert.doesNotMatch(wordsOf(page.body), /Connected via box-dev/, 'an older projected up must not contradict the check');
    observed = placeOf({ revision: 4, link: linkRaw({ channel: failure }) });
    page.paint();
    assert.match(page.said('p-velm:channel').textContent, /Still offline/, 'matching observation is not supersession');
    observed = placeOf({ revision: 4, link: linkRaw({ channel: channel({ since: RECOVERED }) }) });
    page.paint();
    assert.match(wordsOf(page.body), /Connected via box-dev/);
    assert.doesNotMatch(wordsOf(page.body), /Still offline/);
    assert.equal(page.body.querySelector('[data-own-act="reconnect"]'), null);
});

for (const failure of ['response_interrupted', 'network', 'unreadable', 'missing-link']) {
    test(`D2-A4: ${failure} Connect reply points to the pending check instead of another Connect`, async (t) => {
        const view = sheetPage(t), url = '/api/peer-links/connect-ssh';
        const replies = {
            response_interrupted: json(502, { error: 'response_interrupted', refusal_code: 'response_interrupted' }),
            network: new TypeError('Failed to fetch'),
            unreadable: { ok: true, status: 200, json: async () => { throw new SyntaxError('Incomplete body'); } },
            'missing-link': json(200, { ssh_alias: 'box-dev' }),
        };
        view.env.routes.set(url, replies[failure]);
        await readyToConnect(t, view, { api: { connectSsh } });
        await view.press('[data-intro-go]');
        assert.match(view.html(), /Could not confirm whether the link was created/);
        assert.match(view.html(), /Check the code.*Circles/);
        assert.equal(view.control('[data-intro-go]'), null);
        assert.deepEqual(view.env.calls, [url]);
    });
}

/** The places as the earlier introduction's place keeps its terms: who may start work here, and the owner's rule. */
const earlierPlaces = (fields = {}) => json(200, { connectors: [], circles: [], places: [placeRaw({ peer: { mine: true, may_start: true },
    notes: [{ note_id: 'n1', text: ruleSuggestion({ name: '' }), author: 'owner', at: AT }], ...fields })] });

test('Connect recovery checks the same attempt twice and never sends a second invitation', async (t) => {
    const view = sheetPage(t), url = '/api/peer-links/connect-ssh', id = 'lnk-paired';
    let attempt, reads = 0;
    view.env.routes.set(url, (_url, init) => {
        attempt = JSON.parse(init.body).attempt_id;
        assert.match(attempt, /^connect-[a-f0-9]{32}$/);
        view.env.routes.set(`/api/peer-links/${attempt}`, (_address, init) => {
            assert.equal(init?.method || 'GET', 'GET');
            return json(200, { link: ++reads === 1 ? null : pendingRaw(id) });
        });
        return json(504, { error: 'response_interrupted' });
    });
    view.env.routes.set('/api/places', earlierPlaces());
    view.env.routes.set(`/api/peer-links/${id}`, json(200, { link: { ...pendingRaw(id), ssh_pending_step: '' } }));
    const codeRead = `/api/peer-links/${id}/remote-code`;
    view.env.routes.set(codeRead, json(200, { link_id: id, ssh_alias: 'box-dev', remote_code: '418207', code_check: 'pending' }));
    await readyToConnect(t, view, { api: { connectSsh, readLink, readRemoteCode, readPlaces } });
    await view.press('[data-intro-go]');
    assert.equal(view.control('[data-intro-go]'), null);
    await view.press('[data-intro-check]');
    const read = `/api/peer-links/${attempt}`;
    assert.deepEqual(view.env.calls, [url, read, read, '/api/places', `/api/peer-links/${id}`, codeRead]);
    assert.match(view.html(), /Code here 418 207 Code on box-dev 418 207/);
});

test('D2-A4: typed existing pending link opens that exact code check without another Connect, when it was made on the same terms', async (t) => {
    const view = sheetPage(t), changed = [], posts = [];
    const id = 'lnk-earlier', existing = `/api/peer-links/${id}`, url = '/api/peer-links/connect-ssh';
    view.env.routes.set(url, json(409, { error: 'link_already_pending', refusal_code: 'link_already_pending', link_id: id }));
    view.env.routes.set(existing, json(200, { link: { ...pendingRaw(id), ssh_pending_step: '' } }));
    view.env.routes.set('/api/places', earlierPlaces());
    view.env.routes.set(`${existing}/remote-code`, (_url, init) => {
        posts.push([init.method, JSON.parse(init.body)]);
        return json(200, { link_id: id, ssh_alias: 'box-dev', remote_code: '418207', code_check: 'pending' });
    });
    await readyToConnect(t, view, { api: { connectSsh, readLink, readRemoteCode, readPlaces }, onChanged: (placeId) => changed.push(placeId) });
    await view.press('[data-intro-go]');
    assert.match(view.html(), /Code here 418 207 Code on box-dev 418 207/);
    assert.equal(view.control('[data-intro-go]'), null);
    assert.deepEqual(view.env.calls, [url, existing, '/api/places', existing, `${existing}/remote-code`]);
    assert.deepEqual(posts, [['POST', {}]]);
    assert.deepEqual(changed, ['p-velm']);
});

test('D2-A4 control: typed definite SSH refusal preserves the entered form and ordinary Connect', async (t) => {
    const view = sheetPage(t), url = '/api/peer-links/connect-ssh';
    view.env.routes.set(url, json(502, { error: 'host_unreachable', refusal_code: 'host_unreachable' }));
    let refreshes = 0;
    await readyToConnect(t, view, { api: { connectSsh }, refresh: () => { refreshes++; } });
    await view.press('[data-intro-go]');
    assert.equal(view.control('[data-intro-ssh]').getAttribute('value'), 'box-dev');
    assert.equal(view.control('[data-intro-go]').disabled, false);
    assert.match(view.html(), /Cannot reach that computer over SSH/);
    assert.deepEqual(view.env.calls, [url]);
    assert.equal(refreshes, 0);
});

for (const [label, extra] of [['legacy metadata', { ssh_auto: undefined, transport: undefined }],
    ['non-boolean metadata', { ssh_auto: 'false' }], ['different identity', { link_id: 'lnk-other' }],
    ['confirmed now', { code_check: 'confirmed' }]]) {
    test(`D2-A4 control: ${label} goes to Circles, not a guessed automatic check`, async (t) => {
        const view = sheetPage(t), id = 'lnk-earlier', url = '/api/peer-links/connect-ssh', existing = `/api/peer-links/${id}`;
        let refreshes = 0;
        view.env.routes.set(url, json(409, { refusal_code: 'link_already_pending', link_id: id }));
        view.env.routes.set(existing, json(200, { link: { ...pendingRaw(id), ...extra } }));
        await readyToConnect(t, view, { api: { connectSsh, readLink, readRemoteCode }, refresh: () => { refreshes++; } });
        await view.press('[data-intro-go]');
        assert.match(view.html(), /Check the code.*Circles/);
        assert.equal(view.control('[data-intro-go]'), null);
        assert.equal(view.control('[data-intro-match]'), null);
        assert.deepEqual(view.env.calls, [url, existing]);
        assert.equal(refreshes, 1);
    });
}

for (const code of ['418207', '999000']) {
    test(`D2-A5: a confirmed far side still shows both codes and ${code === '418207' ? 'offers Confirm here' : 'holds a mismatch'}`, async (t) => {
        const view = sheetPage(t), calls = [], url = '/api/peer-links/lnk-velm/remote-code';
        view.env.routes.set(url, json(200, { link_id: 'lnk-velm', ssh_alias: 'box-dev', remote_code: code, code_check: 'confirmed' }));
        view.env.routes.set('/api/peer-links/lnk-velm', json(200, { link: hereRaw() }));
        const sheet = openCodeCheck(pending({ ssh_auto: true }), { api: {
            readLink, readRemoteCode, confirmLink: async (id, options) => { calls.push([id, options]); },
        } });
        await settled();
        assert.equal(view.sheet().querySelectorAll('.peer-code').length, 2);
        if (code === '418207') {
            assert.match(view.html(), /Code here 418 207 Code on box-dev 418 207/);
            assert.equal(wordsOf(view.control('[data-intro-match]')), 'Confirm here');
            assert.doesNotMatch(view.html(), /starts the link on both computers/);
            await view.press('[data-intro-match]');
            assert.deepEqual(calls, [['lnk-velm', { confirmRemote: true }]], 'the server rechecks the current pair but need not confirm there again');
            assert.ok(sheet.closed);
        } else {
            assert.match(view.html(), /Code here 418 207 Code on box-dev 999 000/);
            assert.match(view.html(), /The codes differ/);
            assert.equal(view.control('[data-intro-match]').disabled, true);
            await view.press('[data-intro-match]');
            assert.deepEqual(calls, []);
        }
    });
}

test('an old reply with a code but no confirmation report holds automatic confirmation', async (t) => {
    const view = sheetPage(t), url = '/api/peer-links/lnk-velm/remote-code', here = '/api/peer-links/lnk-velm';
    view.env.routes.set(here, json(200, { link: hereRaw() }));
    view.env.routes.set(url, json(200, { link_id: 'lnk-velm', ssh_alias: 'box-dev', remote_code: '418207' }));
    openCodeCheck(pending({ ssh_auto: true }), { api: { readLink, readRemoteCode } });
    await settled();
    assert.equal(view.sheet().querySelectorAll('.peer-code').length, 2);
    assert.match(view.html(), /did not report its code check/);
    assert.doesNotMatch(view.html(), /already confirmed|starts the link on both computers/);
    assert.equal(view.control('[data-intro-match]').disabled, true);
    await view.press('[data-intro-match]');
    assert.deepEqual(view.env.calls, [here, url]);
});

test('D2-A7: a socket reopen catches up Circles exactly once when visible and defers while hidden', async (t) => {
    const env = setup(t);
    globalThis.CSS = { escape: String };
    env.mount.innerHTML = '<div id="content"></div>';
    let latest = placeRaw(), reads = 0;
    const open = new Set();
    const ws = { on(event, listener) { if (event !== 'open') return () => {}; open.add(listener); return () => open.delete(listener); } };
    const state = { activePage: 'circles' }, store = createContributionsStore();
    const circles = initCircles({ ws, state, showPage: async () => true, contributions: store,
        read: async () => { reads += 1; return normalizePlacesResponse({ places: [latest], connectors: [], circles: [] }); },
        readStatus: async () => ({}), readModels: async () => ({ items: [] }),
    });
    const socketOpened = (previouslyConnected) => { for (const notify of open) notify({ previouslyConnected }); };
    const row = () => wordsOf(env.mount.querySelector('[data-own-row="p-velm"]'));
    t.after(() => { circles.destroy(); store.destroy(); });
    await settled();
    assert.match(row(), /Connected/);
    socketOpened(false);  // the first opening (R5-A6 below): this page had already read the places
    await settled();
    const before = reads;
    latest = placeRaw({ link: linkRaw({ channel: channel({ state: 'failed', since: NEWER, reason: 'host_unreachable' }) }) });
    socketOpened(true);  // no extension_lifecycle/place_changed was delivered
    await settled();
    assert.equal(reads, before + 1);
    assert.match(row(), /Cannot reach box-dev/);
    assert.doesNotMatch(row(), /Connected/);
    env.document.hidden = true;
    latest = placeRaw({ link: linkRaw({ channel: channel({ since: RECOVERED }) }) });
    socketOpened(true);
    await settled();
    assert.equal(reads, before + 1);
    env.document.hidden = false;
    env.document.dispatchEvent({ type: 'visibilitychange' });
    await settled();
    assert.equal(reads, before + 2);
    assert.match(row(), /Connected/);
    circles.destroy();
    assert.equal(open.size, 0, 'the page releases its subscription');
});

test('D2-A8: unreported remote confirmation is neither Connected nor known pending, including the Reconnect result', async (t) => {
    const unreported = channel({ remote_code_check: 'unreported', since: NEWER });
    const waiting = placeOf({ link: linkRaw({ channel: channel({ subreason: 'awaiting_remote_confirm' }) }) });
    const place = placeOf({ link: linkRaw({ channel: unreported }) });
    assert.match(channelStatusWords(waiting).word, /awaiting confirmation there/);
    assert.match(channelStatusWords(placeOf({ link: linkRaw({ channel: channel({ remote_code_check: 'unreported',
        subreason: 'awaiting_remote_confirm' }) }) })).word, /confirmation there unknown/, 'the explicit field wins');
    assert.match(channelStatusWords(placeOf({ link: linkRaw({ channel: channel({ subreason: 'remote_confirm_unreported' }) }) })).word,
        /confirmation there unknown/, 'the explicit older subreason does not assert pending');
    assert.match(channelStatusWords(placeOf({ link: linkRaw({ channel: channel({ remote_code_check: undefined }) }) })).word,
        /confirmation there unknown/, 'an absent report is not a confirmation');
    for (const ui of [UI, { ...UI, open: 'p-velm' }]) {
        const row = ownRowHtml(place, ui);
        assert.match(strip(row), /Channel open · confirmation there unknown/);
        assert.doesNotMatch(strip(row), /Connected|awaiting confirmation/i);
    }
    const page = blockPage(t, () => [waiting], {
        reconnectLink: async () => ({ ok: true, check: 'completed', link: normalizeLink(linkRaw({ channel: unreported })) }),
    });
    await page.press('[data-own-act="reconnect"]');
    assert.match(page.said('p-velm:channel').textContent, /Channel open; confirmation there is unknown/);
    assert.doesNotMatch(page.said('p-velm:channel').textContent, /Reconnected|awaiting confirmation/i);
});

test('D2-A10: Reconnect pending beats a stale up response; only a newer observation clears Checking', async (t) => {
    const old = placeOf({ link: linkRaw({ channel: channel({ state: 'failed', since: AT, reason: 'host_unreachable' }) }) });
    let observed = old;
    const page = blockPage(t, () => [observed], { reconnectLink });
    const requestUrl = '/api/peer-links/lnk-velm/reconnect';
    // The route sits at the real client boundary; the UI cannot infer completion from link state or HTTP OK.
    globalThis.fetch = async (url, init) => {
        assert.equal(url, requestUrl); assert.equal(init.method, 'POST');
        return json(200, { ok: true, check: 'pending', link: linkRaw({ channel: channel() }) });
    };
    await page.press('[data-own-act="reconnect"]');
    assert.match(page.said('p-velm:channel').textContent, /^Checking…$/);
    page.paint();
    assert.match(page.said('p-velm:channel').textContent, /^Checking…$/);
    observed = placeOf({ link: linkRaw({ channel: channel({ since: RECOVERED }) }) });
    page.paint();
    assert.match(wordsOf(page.body), /Connected via box-dev/);
    assert.doesNotMatch(wordsOf(page.body), /Checking…|Reconnected/);
});

// ---- Round 5 (R5-xx): the host's answer may be lost, an introduction may be withdrawn, a check may end unchanged -------------

const CHECK = '/api/peer-links/lnk-velm';
const peerCode = () => json(200, { link_id: 'lnk-velm', ssh_alias: 'box-dev', remote_code: '418207', code_check: 'pending' });
const unreadable = () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError('Incomplete body'); } });
const stubRuleField = (t) => {  // the rule's field measures its height (a style) and keeps the caret (a range): the fixture's nodes lack both
    Object.defineProperty(NodeStub.prototype, 'style', { configurable: true, get() { return (this._style ||= { setProperty() {} }); } });
    NodeStub.prototype.setSelectionRange = function () {};
    t.after(() => { delete NodeStub.prototype.style; delete NodeStub.prototype.setSelectionRange; });
};
test('an initial code-read refusal and the same refusal on reopening present identical check choices', async (t) => {
    stubRuleField(t);
    const view = sheetPage(t), connect = '/api/peer-links/connect-ssh', read = `${CHECK}/remote-code`;
    const diagnostic = { error: 'pairing_terms_unconfirmed', refusal_code: 'pairing_terms_unconfirmed',
        detail: 'Could not verify this link and both permissions.' };
    view.env.routes.set(connect, json(200, { link: pendingRaw(), ssh_alias: 'box-dev', remote_code: '', code_check: 'unreported',
        remote_withdrawal: '', remote_read_refusal: diagnostic }));
    view.env.routes.set(read, json(503, diagnostic));
    const first = openIntroduction({ api: { connectSsh } });
    const field = view.control('[data-intro-ssh]');
    field.value = 'box-dev';
    field.selectionStart = field.selectionEnd = field.value.length;
    await view.sheet().fire('input', { target: field });
    await view.press('[data-effort-value="private"]');
    await view.press('[data-intro-go]');
    const body = view.html();
    assert.match(body, /Could not verify this link and both permissions/);
    assert.equal(view.control('[data-intro-match]').disabled, true);
    assert.equal(wordsOf(view.control('[data-intro-differ]')), 'Remove here');
    first.close();
    view.env.routes.set(CHECK, json(200, { link: hereRaw() }));
    openCodeCheck(pending({ ssh_auto: true }), { api: { readLink, readRemoteCode } });
    await settled();
    assert.equal(view.html(), body);
    assert.equal(view.control('[data-intro-match]').disabled, true);
    assert.equal(wordsOf(view.control('[data-intro-differ]')), 'Remove here');
    await view.press('[data-intro-match]');
    assert.deepEqual(view.env.calls, [connect, CHECK, read]);
});
/** A check sheet on the real client for the doors it uses, the link's remote code answered. It opens on this link as the
 *  host reads it then (waiting, no confirmation in flight); `link` answers every later read of it. */
function checkSheet(t, { confirm, link, ...options } = {}) {
    const view = sheetPage(t);
    view.env.routes.set(`${CHECK}/remote-code`, peerCode());
    if (confirm) view.env.routes.set(`${CHECK}/confirm`, confirm);
    let opened = false;
    view.env.routes.set(CHECK, (...request) => {
        if (!opened) { opened = true; return json(200, { link: hereRaw() }); }
        if (!link) throw new Error(`Unexpected request ${CHECK}`);
        return typeof link === 'function' ? link(...request) : link;
    });
    const sheet = openCodeCheck(pending({ ssh_auto: true }), { api: { readRemoteCode, confirmLink, readLink, revokeLink }, ...options });
    return { view, sheet };
}

for (const [reply, answer] of Object.entries({
    'lost reply': () => new TypeError('Failed to fetch'),
    'unreadable success': unreadable,
    'receipt of another link': () => json(200, { ...linkRaw(), link_id: 'lnk-other' }),
    'receipt that is not confirmed': () => json(200, linkRaw({ code_check: 'pending' })),
    'gateway timeout': () => json(504, { error: 'non-json response (HTTP 504)' }),
})) {
    test(`R5-A2: ${reply} of They match: that link is read once here, and a link that started closes the sheet`, async (t) => {
        const changed = [];
        const { view, sheet } = checkSheet(t, { confirm: answer(), link: json(200, { link: { ...pendingRaw(), code_check: 'confirmed' } }),
            onChanged: (id) => changed.push(id) });
        await settled();
        await view.press('[data-intro-match]');
        assert.deepEqual(view.env.calls, [CHECK, `${CHECK}/remote-code`, `${CHECK}/confirm`, CHECK], 'opened on this link and the code there, then one confirmation and one read of that exact link');
        assert.equal(sheet.closed, true, 'started on this side: no check is waiting, so nothing is offered again');
        assert.deepEqual(changed, ['p-velm']);
    });
}

test('A pending local and remote look-up after a lost confirmation, its step not reported, does not authorize a second write', async (t) => {
    const { view, sheet } = checkSheet(t, { confirm: new TypeError('Failed to fetch'), link: json(200, { link: pendingRaw() }) });
    await settled();
    await view.press('[data-intro-match]');
    assert.deepEqual(view.env.calls, [CHECK, `${CHECK}/remote-code`, `${CHECK}/confirm`, CHECK, `${CHECK}/remote-code`]);
    assert.equal(sheet.closed, false);
    assert.match(view.html(), /Check this link again without sending a new confirmation/);
    assert.doesNotMatch(view.html(), /has not confirmed the result/, 'no persisted submission was observed');
    assert.equal(wordsOf(view.control('[data-intro-retry]')), 'Check again');
    assert.equal(view.control('[data-intro-match]').disabled, true);
    await view.press('[data-intro-retry]');
    assert.equal(view.env.calls.filter((url) => url === `${CHECK}/confirm`).length, 1);
});

test('a lost confirmation whose link reports no step in flight offers what the reopened sheet offers', async (t) => {
    // The host records a remote confirmation before sending it (peer_links.reserve_remote_confirmation): a reported
    // empty step means none is in flight, so the open sheet holds nothing a reopened one would not.
    const read = json(200, { link: { ...pendingRaw(), ssh_pending_step: '' } });
    const { view, sheet } = checkSheet(t, { confirm: new TypeError('Failed to fetch'), link: read });
    await settled();
    await view.press('[data-intro-match]');
    assert.deepEqual(view.env.calls, [CHECK, `${CHECK}/remote-code`, `${CHECK}/confirm`, CHECK, `${CHECK}/remote-code`], 'one write, then only reads');
    const choice = () => [view.html(), view.control('[data-intro-match]')?.disabled, wordsOf(view.control('[data-intro-differ]'))];
    const kept = choice();
    assert.deepEqual(kept.slice(1), [false, 'They differ']);
    sheet.close();
    openCodeCheck(pending({ ssh_auto: true, ssh_pending_step: '' }), { api: { readRemoteCode, confirmLink, readLink, revokeLink } });
    await settled();
    assert.deepEqual(choice(), kept, 'the same fresh facts give the same choice, kept open or reopened');
});

test('Check again on a held confirmation reads this link here again: a step cleared since gives the reopened sheet\'s choice', async (t) => {
    // The first read finds the submission recorded; before Check again the host clears it (a definite refusal there).
    let reads = 0;
    const local = () => json(200, { link: { ...pendingRaw(), ssh_pending_step: reads++ === 0 ? 'confirm' : '' } });
    const { view, sheet } = checkSheet(t, { confirm: new TypeError('Failed to fetch'), link: local });
    await settled();
    await view.press('[data-intro-match]');
    assert.match(view.html(), /has not confirmed the result/, 'the recorded submission holds the sheet');
    assert.equal(view.control('[data-intro-match]').disabled, true);
    await view.press('[data-intro-retry]');
    assert.deepEqual(view.env.calls, [CHECK, `${CHECK}/remote-code`, `${CHECK}/confirm`, CHECK, `${CHECK}/remote-code`, CHECK, `${CHECK}/remote-code`],
        'Check again reads here, then there, and sends no second confirmation');
    const choice = () => [view.html(), view.control('[data-intro-match]')?.disabled, wordsOf(view.control('[data-intro-differ]'))];
    const kept = choice();
    assert.deepEqual(kept.slice(1), [false, 'They differ']);
    sheet.close();
    openCodeCheck(pending({ ssh_auto: true, ssh_pending_step: '' }), { api: { readRemoteCode, confirmLink, readLink, revokeLink } });
    await settled();
    assert.deepEqual(choice(), kept, 'the open sheet and a reopened one agree');
});

test('a lost confirmation whose read reports a step this client does not know keeps the hold and sends no second write', async (t) => {
    // A newer host may record a step outside this client's alphabet (peer_links._ssh_pending_step). An unknown word is
    // not the host's explicit '' (no step waiting): it proves nothing about the submission already in flight.
    const read = json(200, { link: { ...pendingRaw(), ssh_pending_step: 'revalidate' } });
    const { view } = checkSheet(t, { confirm: new TypeError('Failed to fetch'), link: read });
    await settled();
    await view.press('[data-intro-match]');
    assert.deepEqual(view.env.calls, [CHECK, `${CHECK}/remote-code`, `${CHECK}/confirm`, CHECK, `${CHECK}/remote-code`], 'one write, then only reads');
    assert.equal(view.control('[data-intro-match]').disabled, true, 'the unknown word does not clear the held confirmation');
    assert.equal(wordsOf(view.control('[data-intro-retry]')), 'Check again');
    await view.press('[data-intro-retry]');
    assert.equal(view.env.calls.filter((url) => url === `${CHECK}/confirm`).length, 1, 'Check again sends no second confirmation');
});

test('R5-A2: a lost confirmation whose link cannot be read offers only Check again or Close', async (t) => {
    let refreshed = 0;
    const { view, sheet } = checkSheet(t, { confirm: new TypeError('Failed to fetch'), link: json(503, { error: 'peer_links_unreadable' }),
        refresh: () => { refreshed += 1; } });
    await settled();
    await view.press('[data-intro-match]');
    assert.equal(wordsOf(view.control('#peer-intro-title')), 'Check the code');
    assert.match(view.html(), /Could not confirm whether the link started\. Check this link again without sending a new confirmation\./);
    await view.press('[data-intro-check]');
    assert.equal(view.env.calls.filter((url) => url === `${CHECK}/confirm`).length, 1);
    for (const hook of ['[data-intro-match]', '[data-intro-differ]', '[data-intro-retry]']) assert.equal(view.control(hook), null, `${hook}: nothing to offer before the link is known`);
    assert.equal(refreshed, 2, 'Circles can catch up after each unknown read');
    await view.press('[data-intro-close]');
    assert.equal(sheet.closed, true);
});

test('R5-A2: a lost confirmation of a link that was removed meanwhile closes the sheet and tells Circles', async (t) => {
    const changed = [];
    const { view, sheet } = checkSheet(t, { confirm: new TypeError('Failed to fetch'),
        link: json(200, { link: { ...pendingRaw(), revoked_at: NEWER } }), onChanged: (id) => changed.push(id) });
    await settled();
    await view.press('[data-intro-match]');
    assert.equal(sheet.closed, true);
    assert.deepEqual(changed, ['p-velm']);
});

test('R5-A2: a confirmation receipt is this exact link, confirmed and not removed; anything else is no answer, a typed refusal stays one', async (t) => {
    const env = setup(t), url = `${CHECK}/confirm`;
    env.routes.set(url, json(200, { ...linkRaw(), place_id: 'p-velm' }));
    assert.equal((await confirmLink('lnk-velm')).codeCheck, 'confirmed');
    for (const [label, answer] of [['unreadable body', unreadable()], ['another link', json(200, { ...linkRaw(), link_id: 'lnk-other' })],
        ['not confirmed', json(200, linkRaw({ code_check: 'pending' }))], ['removed', json(200, linkRaw({ revoked_at: NEWER }))], ['no receipt', json(200, {})]]) {
        env.routes.set(url, answer);
        await assert.rejects(() => confirmLink('lnk-velm'), (error) => error.status === undefined, label);
    }
    env.routes.set(url, json(409, { error: 'remote_code_mismatch', refusal_code: 'remote_code_mismatch' }));
    await assert.rejects(() => confirmLink('lnk-velm', { confirmRemote: true }), (error) => error.status === 409 && error.body.refusal_code === 'remote_code_mismatch');
});

test('R5-A2: a registry that cannot be read after the confirm write settles the sheet from one read of that exact link', async (t) => {
    for (const [label, link, started] of [
        ['started meanwhile', json(200, { link: { ...pendingRaw(), code_check: 'confirmed' } }), true],
        ['submission recorded', json(200, { link: { ...pendingRaw(), ssh_pending_step: 'confirm' } }), false],
    ]) {
        const changed = [];
        const { view, sheet } = checkSheet(t, { confirm: json(503, { error: 'peer_links_unreadable', refusal_code: 'peer_links_unreadable' }),
            link, onChanged: (id) => changed.push(id) });
        await settled();
        await view.press('[data-intro-match]');
        assert.deepEqual(view.env.calls, [CHECK, `${CHECK}/remote-code`, `${CHECK}/confirm`, CHECK, ...(!started ? [`${CHECK}/remote-code`] : [])],
            `${label}: one write, then only reads`);
        assert.doesNotMatch(view.html(), /Could not read the code/, `${label}: never a failed read while the local outcome is unknown`);
        if (started) {
            assert.equal(sheet.closed, true, `${label}: the sheet settles from the read`);
            assert.deepEqual(changed, ['p-velm']);
        } else {
            assert.equal(sheet.closed, false);
            assert.match(view.html(), /has not confirmed the result/);
            assert.equal(view.control('[data-intro-match]').disabled, true);
            assert.deepEqual(changed, []);
        }
        sheet.close();
    }
});

test('R5-A3/K1: Introduce again removes the withdrawn introduction\'s record first, so Connect starts a new link instead of reopening the dead check', async (t) => {
    stubRuleField(t);
    const view = sheetPage(t), sent = [], links = { 'lnk-old': pendingRaw('lnk-old') };
    const serve = (id) => view.env.routes.set(`/api/peer-links/${id}`, () => json(200, { link: links[id] }));
    serve('lnk-old');
    view.env.routes.set('/api/peer-links/lnk-old/remote-code', json(409, { error: 'remote_link_revoked', refusal_code: 'remote_link_revoked' }));
    view.env.routes.set('/api/peer-links/lnk-old/revoke', (_url, init) => {
        sent.push(['revoke', JSON.parse(init.body)]);
        links['lnk-old'] = { ...links['lnk-old'], revoked_at: NEWER };
        return json(200, links['lnk-old']);
    });
    // The host's own rule: a pending automatic introduction to this SSH name is found again by Connect (peer_channel.pending_automatic_opener).
    view.env.routes.set('/api/peer-links/connect-ssh', () => {
        const waiting = Object.values(links).find((link) => !link.revoked_at && link.code_check === 'pending' && link.ssh_alias === 'box-dev');
        sent.push(['connect', waiting?.link_id || '']);
        if (waiting) return json(409, { error: 'link_already_pending', refusal_code: 'link_already_pending', link_id: waiting.link_id });
        links['lnk-new'] = { ...pendingRaw('lnk-new'), code: '555123' };
        serve('lnk-new');
        return json(200, { link: links['lnk-new'], remote_code: '555123', ssh_alias: 'box-dev', code_check: 'pending' });
    });
    view.env.routes.set('/api/places', earlierPlaces());
    openCodeCheck(pending({ ssh_auto: true, link_id: 'lnk-old' }), { api: { readRemoteCode, readLink, revokeLink, connectSsh, readPlaces } });
    await settled();
    assert.match(view.html(), /The introduction was withdrawn on box-dev\./);
    await view.press('[data-intro-again]');
    assert.equal(view.control('[data-intro-ssh]').getAttribute('value'), 'box-dev');
    await view.press('[data-effort-value="private"]');
    await view.press('[data-intro-go]');
    assert.match(view.html(), /Code here 555 123 Code on box-dev 555 123/, 'the new introduction, not the dead check opened again');
    assert.doesNotMatch(view.html(), /withdrawn/);
    assert.deepEqual(sent, [['revoke', { expect_pending: true }], ['connect', '']], 'this side\'s record went first, and only here, so Connect found no pending record');
});

test('R5-A3: Introduce again after a lost removal reply reads that link: a removal that landed goes on, one that did not stays put', async (t) => {
    stubRuleField(t);
    const landed = sheetPage(t);
    landed.env.routes.set(`${CHECK}/remote-code`, json(409, { error: 'remote_link_revoked', refusal_code: 'remote_link_revoked' }));
    landed.env.routes.set(`${CHECK}/revoke`, new TypeError('Failed to fetch'));
    let landedReads = 0;  // opened on the waiting link; after the lost reply the removal has landed
    landed.env.routes.set(CHECK, () => json(200, { link: landedReads++ === 0 ? hereRaw() : { ...pendingRaw(), revoked_at: NEWER } }));
    const first = openCodeCheck(pending({ ssh_auto: true }), { api: { readRemoteCode, readLink, revokeLink } });
    await settled();
    await landed.press('[data-intro-again]');
    assert.deepEqual(landed.env.calls, [CHECK, `${CHECK}/remote-code`, `${CHECK}/revoke`, CHECK]);
    assert.equal(landed.control('[data-intro-ssh]').getAttribute('value'), 'box-dev', 'removed: the form for the new introduction');
    first.close();
    const lost = sheetPage(t);
    lost.env.routes.set(`${CHECK}/remote-code`, json(409, { error: 'remote_link_revoked', refusal_code: 'remote_link_revoked' }));
    lost.env.routes.set(`${CHECK}/revoke`, new TypeError('Failed to fetch'));
    let lostReads = 0;  // opened on the waiting link; after the lost reply the registry cannot be read
    lost.env.routes.set(CHECK, () => (lostReads++ === 0 ? json(200, { link: hereRaw() }) : json(503, { error: 'peer_links_unreadable' })));
    const second = openCodeCheck(pending({ ssh_auto: true }), { api: { readRemoteCode, readLink, revokeLink } });
    await settled();
    await lost.press('[data-intro-again]');
    assert.equal(lost.control('[data-intro-name]'), null, 'not removed for certain: no new introduction yet');
    assert.match(lost.html(), /Removal was not confirmed\. Choose Remove link to check or try again\./);
    assert.ok(lost.control('[data-intro-again]') && lost.control('[data-intro-remove]'), 'both ways on stay');
    second.close();
});

for (const action of ['differ', 'again']) {
    test(`F4: ${action} recovers its own local removal on a guarded retry after the reply and first read were lost`, async (t) => {
        stubRuleField(t);
        const view = sheetPage(t), there = `${CHECK}/remote-code`, revoke = `${CHECK}/revoke`;
        const changed = [], bodies = [];
        view.env.routes.set(there, action === 'again' ? json(409, { refusal_code: 'remote_link_revoked' })
            : json(200, { link_id: 'lnk-velm', ssh_alias: 'box-dev', remote_code: '999000', code_check: 'pending' }));
        let reads = 0;
        view.env.routes.set(CHECK, () => {
            reads += 1;
            if (reads === 2) return json(503, { refusal_code: 'peer_links_unreadable' });
            return json(200, { link: hereRaw(reads === 1 ? {} : { revoked_at: NEWER }) });
        });
        view.env.routes.set(revoke, (_url, init) => {
            bodies.push(JSON.parse(init.body));
            return bodies.length === 1 ? new TypeError('Failed to fetch') : json(409, { refusal_code: 'link_not_pending' });
        });
        const sheet = openCodeCheck(pending({ ssh_auto: true }), { api: { readRemoteCode, readLink, revokeLink },
            askConfirm: async () => true, onChanged: (id) => changed.push(id) });
        await settled();
        const atOpen = changed.length;
        await view.press(`[data-intro-${action}]`);
        assert.match(view.html(), /Removal was not confirmed\./);
        await view.press(`[data-intro-${action}]`);
        assert.equal(sheet.closed, false, 'the settled local result is shown, not discarded as a stale sheet');
        if (action === 'differ') {
            assert.equal(wordsOf(view.control('#peer-intro-title')), 'Link removed here');
            assert.match(view.html(), /Removal on box-dev wasn’t confirmed\. Check Circles on box-dev/);
        } else {
            assert.equal(view.control('[data-intro-name]').getAttribute('value'), 'Velm');
            assert.equal(view.control('[data-intro-ssh]').getAttribute('value'), 'box-dev');
            assert.equal(wordsOf(view.control('[data-intro-go]')), 'Connect');
        }
        const guarded = action === 'differ' ? { revoke_remote: true, expect_pending: true } : { expect_pending: true };
        assert.deepEqual(bodies, [guarded, guarded]);
        assert.deepEqual(view.env.calls, [CHECK, there, revoke, CHECK, revoke, CHECK], 'the read recovers the outcome without another write');
        assert.deepEqual(changed.slice(atOpen), ['p-velm']);
        sheet.close();
    });
}

test('R5-K1: a withdrawal found when the sheet opens tells Circles to read the link again', async (t) => {
    const changed = [];
    const view = sheetPage(t);
    view.env.routes.set(`${CHECK}/remote-code`, json(409, { error: 'remote_link_missing', refusal_code: 'remote_link_missing' }));
    openCodeCheck(pending({ ssh_auto: true }), { api: { readLink: readHere(), readRemoteCode }, onChanged: (id) => changed.push(id) });
    await settled();
    assert.match(view.html(), /The introduction was withdrawn on box-dev\./);
    assert.deepEqual(changed, ['p-velm']);
});

test('R5-K1: a withdrawal found at They match tells Circles to read the link again, as one found at open does', async (t) => {
    const changed = [];
    const { view } = checkSheet(t, { confirm: json(409, { error: 'remote_link_revoked', refusal_code: 'remote_link_revoked' }),
        onChanged: (id) => changed.push(id) });
    await settled();
    assert.deepEqual(changed, []);
    await view.press('[data-intro-match]');
    assert.match(view.html(), /The introduction was withdrawn on box-dev\./);
    assert.deepEqual(changed, ['p-velm']);
});

/** An earlier introduction to this SSH name is waiting; Connect is pressed again with the owner's choices of the moment. */
async function connectAgain(t, { places = earlierPlaces(), choice = 'private', storedLink = null } = {}) {
    const view = sheetPage(t), id = 'lnk-earlier', existing = `/api/peer-links/${id}`, changed = [];
    view.env.routes.set('/api/peer-links/connect-ssh', json(409, { error: 'link_already_pending', refusal_code: 'link_already_pending', link_id: id }));
    view.env.routes.set(existing, json(200, { link: storedLink ?? { ...pendingRaw(id), ssh_pending_step: '' } }));
    view.env.routes.set('/api/places', places);
    view.env.routes.set(`${existing}/remote-code`, json(200, { link_id: id, ssh_alias: 'box-dev', remote_code: '418207', code_check: 'pending' }));
    view.env.routes.set(`${existing}/confirm`, json(200, { ...linkRaw({ link_id: id }), place_id: 'p-velm' }));
    let refreshes = 0;
    const sheet = await readyToConnect(t, view, { api: { connectSsh, readLink, readRemoteCode, readPlaces, confirmLink },
        onChanged: (placeId) => changed.push(placeId), refresh: () => { refreshes += 1; } });
    if (choice !== 'private') await view.press(`[data-effort-value="${choice}"]`);
    await view.press('[data-intro-go]');
    return { view, sheet, changed, existing, refreshes: () => refreshes };
}

test('R5-C7: an earlier introduction made on other terms is shown with them and resumed only by the owner\'s own choice', async (t) => {
    const page = await connectAgain(t, { choice: 'shared' });
    const { view, changed, existing } = page;
    assert.match(view.html(), /An introduction to box-dev is already waiting for its code check\./);
    assert.match(view.html(), /Velm can write and ask for work here\./, 'its terms, not the "Other people too" just chosen');
    assert.match(view.html(), /Your rule for Velm It is my linked Ouroboros\./);
    assert.match(view.html(), /It keeps the terms it was made with\. To use the ones you entered now, remove it in Circles first\./);
    assert.deepEqual(view.env.calls, ['/api/peer-links/connect-ssh', existing, '/api/places'], 'nothing was read from there, nothing confirmed');
    assert.equal(view.control('[data-intro-match]'), null);
    assert.deepEqual(changed, [], 'not resumed yet');
    assert.deepEqual([view.control('[data-intro-back]') !== null, wordsOf(view.control('[data-intro-resume]'))], [true, 'Resume']);
    // Back is the form as the owner left it, SSH name and choice kept.
    await view.press('[data-intro-back]');
    assert.equal(view.control('[data-intro-ssh]').getAttribute('value'), 'box-dev');
    assert.match(wordsOf(view.control('[data-intro-then]')), /can write but cannot start work here\./);
    await view.press('[data-intro-go]');
    await view.press('[data-intro-resume]');
    assert.match(view.html(), /Code here 418 207 Code on box-dev 418 207/);
    assert.deepEqual(changed, ['p-velm']);
    await view.press('[data-intro-match]');
    assert.equal(view.env.calls.at(-1), `${existing}/confirm`, 'the earlier link, on its own terms');
});

test('R5-C7: another rule is another term, and terms that cannot be read resume nothing silently', async (t) => {
    const rule = await connectAgain(t, { places: earlierPlaces({ notes: [{ note_id: 'n1', text: 'Only for research.', author: 'owner', at: AT }] }) });
    assert.match(rule.view.html(), /already waiting for its code check/);
    assert.match(rule.view.html(), /Your rule for Velm Only for research\./);
    assert.equal(rule.view.control('[data-intro-match]'), null);
    rule.sheet.close();
    const unread = await connectAgain(t, { places: json(503, { error: 'places_unreadable' }) });
    assert.match(unread.view.html(), /An introduction to box-dev is already waiting for its code check\. Its terms could not be read now\./);
    assert.doesNotMatch(unread.view.html(), /Could not confirm whether the link was created/, 'a pending introduction is known to exist');
    assert.equal(unread.view.control('[data-intro-match]'), null);
    assert.ok(unread.view.control('[data-intro-resume]') && unread.view.control('[data-intro-back]'), 'the owner chooses, knowing the terms are not known');
    assert.deepEqual(unread.changed, [], 'not resumed yet');
    await unread.view.press('[data-intro-resume]');
    assert.match(unread.view.html(), /Code here 418 207 Code on box-dev 418 207/);
});

test('R5-C7: an earlier introduction that does not let this Ouroboros ask for work there is never silently resumed', async (t) => {
    const page = await connectAgain(t, { storedLink: { ...pendingRaw('lnk-earlier'), remote_may_start: false, ssh_pending_step: '' } });
    const { view, changed, existing } = page;
    assert.match(view.html(), /An introduction to box-dev is already waiting for its code check\./);
    assert.match(view.html(), /It was made so this Ouroboros cannot ask Velm for work there\./, 'its remote direction is one of its terms');
    assert.deepEqual(view.env.calls, ['/api/peer-links/connect-ssh', existing, '/api/places'], 'nothing was read from there, nothing confirmed');
    assert.deepEqual(changed, [], 'not resumed by a silent match');
    await view.press('[data-intro-resume]');
    assert.match(view.html(), /Code here 418 207 Code on box-dev 418 207/);
    assert.deepEqual(changed, ['p-velm']);
    page.sheet.close();
});

test('R5-C8: a channel whose last health check failed never reads Connected; an answered check clears it', async (t) => {
    const up = (fields = {}) => placeOf({ link: linkRaw({ channel: channel(fields) }) });
    assert.equal(normalizeChannel(channel({ last_check: 'failed' })).lastCheck, 'failed');
    assert.equal(normalizeChannel(channel()).lastCheck, '', 'a host that does not say');
    assert.equal(normalizeChannel(channel({ last_check: 'ok' })).lastCheck, '');
    const failed = up({ last_check: 'failed', detail: 'No answer in 10 s' });
    const words = channelStatusWords(failed);
    assert.deepEqual([words.word, words.tone, words.reconnect, words.detail], ['Last check failed', 'warn', true, 'No answer in 10 s']);
    assert.match(ownRowHtml(failed, UI), /data-tone="warn">Last check failed</);
    assert.doesNotMatch(ownRowHtml(failed, UI), />Connected</);
    const open = strip(ownRowHtml(failed, { ...UI, open: 'p-velm' }));
    assert.match(open, /Channel Last check failed Details No answer in 10 s Reconnect/, 'the host\'s note behind Details, Reconnect beside the word');
    assert.doesNotMatch(open, /Connected via/);
    for (const answered of [up(), up({ last_check: 'ok' })]) assert.match(ownRowHtml(answered, UI), /data-tone="ok">Connected</);
    assert.equal(channelStatusWords(up({ last_check: 'failed', remote_code_check: 'pending' })).word, 'Last check failed', 'what it last observed no longer stands');
    // The Reconnect that settled on a failed check says so; a later read of a failed check ends an earlier outcome.
    const stale = up({ remote_code_check: 'unreported' });
    const page = blockPage(t, () => [stale], { reconnectLink: async () => ({ ok: true, check: 'completed',
        link: normalizeLink(linkRaw({ channel: channel({ since: NEWER, last_check: 'failed' }) })) }) });
    await page.press('[data-own-act="reconnect"]');
    assert.equal(page.said('p-velm:channel').textContent, 'Last check failed.');
    const waiting = blockPage(t, () => [stale], { reconnectLink: async () => ({ ok: true, check: 'completed',
        link: normalizeLink(linkRaw({ channel: channel({ since: NEWER, remote_code_check: 'pending' }) })) }) });
    await waiting.press('[data-own-act="reconnect"]');
    assert.match(waiting.said('p-velm:channel').textContent, /awaiting confirmation there/);
});

test('R5-C8: a failed check that arrives after a Reconnect outcome ends that outcome', async (t) => {
    let observed = placeOf({ link: linkRaw({ channel: channel({ remote_code_check: 'unreported' }) }) });
    const reply = channel({ since: NEWER, remote_code_check: 'pending' });
    const page = blockPage(t, () => [observed], { reconnectLink: async () => ({ ok: true, check: 'completed', link: normalizeLink(linkRaw({ channel: reply })) }) });
    await page.press('[data-own-act="reconnect"]');
    assert.match(page.said('p-velm:channel').textContent, /awaiting confirmation there/);
    observed = placeOf({ link: linkRaw({ channel: { ...reply, last_check: 'failed' } }) });
    page.paint();
    assert.match(wordsOf(page.body), /Channel Last check failed/);
    assert.equal(page.said('p-velm:channel').textContent, '', 'the earlier outcome is over');
});

test('R5-K2: Panic, a Reconnect that settles on an open channel, then Panic again reads Stopped by Panic, not the old outcome', async (t) => {
    const stopped = { state: 'stopped', since: '', reason: 'panic', subreason: '', detail: '', next_retry_at: null };  // no time of its own
    const open = channel({ since: NEWER, remote_code_check: 'pending' });
    let observed = placeOf({ link: linkRaw({ channel: stopped }) });
    const page = blockPage(t, () => [observed], { reconnectLink: async () => ({ ok: true, check: 'completed', link: normalizeLink(linkRaw({ channel: open })) }) });
    assert.match(strip(wordsOf(page.body)), /Channel Stopped by Panic Reconnect/);
    await page.press('[data-own-act="reconnect"]');
    assert.equal(page.said('p-velm:channel').textContent, 'Channel open; awaiting confirmation there.');
    page.paint();
    assert.match(wordsOf(page.body), /Channel Channel open · awaiting confirmation there/, 'a stale read still shows the completed check');
    observed = placeOf({ revision: 4, link: linkRaw({ channel: open }) });  // the places read has caught up with it
    page.paint();
    assert.match(wordsOf(page.body), /Channel Channel open · awaiting confirmation there/);
    observed = placeOf({ revision: 5, link: linkRaw({ channel: stopped }) });  // Panic again: the channel is as it was before the press
    page.paint();
    assert.match(wordsOf(page.body), /Channel Stopped by Panic/);
    assert.doesNotMatch(wordsOf(page.body), /awaiting confirmation/);
    assert.equal(page.said('p-velm:channel').textContent, '', 'the Reconnect outcome is over');
});

test('R5-A6: the first socket open reads the places once more when the page had already begun reading them', async (t) => {
    const env = setup(t);
    globalThis.CSS = { escape: String };
    env.mount.innerHTML = '<div id="content"></div>';
    let latest = placeRaw(), reads = 0;
    const open = new Set();
    const ws = { on(event, listener) { if (event !== 'open') return () => {}; open.add(listener); return () => open.delete(listener); } };
    const store = createContributionsStore();
    const opened = (previouslyConnected) => { for (const notify of open) notify({ previouslyConnected }); };
    const row = () => wordsOf(env.mount.querySelector('[data-own-row="p-velm"]'));
    const circles = initCircles({ ws, state: { activePage: 'circles' }, showPage: async () => true, contributions: store,
        read: async () => { reads += 1; return normalizePlacesResponse({ places: [latest], connectors: [], circles: [] }); },
        readStatus: async () => ({}), readModels: async () => ({ items: [] }) });
    t.after(() => { circles.destroy(); store.destroy(); });
    await settled();
    assert.equal(reads, 1);
    assert.match(row(), /Connected/);
    // The channel changed after that read and before the socket listened: its place notice went nowhere.
    latest = placeRaw({ link: linkRaw({ channel: channel({ state: 'failed', since: NEWER, reason: 'host_unreachable' }) }) });
    opened(false);
    await settled();
    assert.equal(reads, 2, 'one more read at the first open');
    assert.match(row(), /Cannot reach box-dev/);
    assert.doesNotMatch(row(), /Connected/);
    // A page not yet shown has read nothing: its first read comes after the socket listens.
    const idle = setup(t);
    idle.mount.innerHTML = '<div id="content"></div>';
    let idleReads = 0;
    const listeners = new Set();
    const idlePage = initCircles({ ws: { on: (_event, listener) => { listeners.add(listener); return () => listeners.delete(listener); } },
        state: { activePage: 'chat' }, showPage: async () => true, contributions: createContributionsStore(),
        read: async () => { idleReads += 1; return normalizePlacesResponse({ places: [latest], connectors: [], circles: [] }); },
        readStatus: async () => ({}), readModels: async () => ({ items: [] }) });
    t.after(() => idlePage.destroy());
    for (const notify of listeners) notify({ previouslyConnected: false });
    await settled();
    assert.equal(idleReads, 0);
});

test('R5-C10: a Reconnect still Checking… is over at the host\'s notice of that place even when its channel stayed as it was; another place\'s notice leaves it', async (t) => {
    const env = setup(t);
    NodeStub.prototype.scrollIntoView = function () {};
    t.after(() => { delete NodeStub.prototype.scrollIntoView; });
    globalThis.CSS = { escape: String };
    env.mount.innerHTML = '<div id="content"></div>';
    // The page's one socket: every listener of a frame type hears it, the contributions store and Circles alike.
    const heard = new Map();
    const ws = { on(type, listener) { heard.set(type, [...(heard.get(type) || []), listener]); return () => {}; },
        emit(type, frame) { for (const listener of heard.get(type) || []) listener(frame); } };
    const notice = (placeId) => ws.emit('extension_lifecycle', { skill: 'ouroboros', action: 'place_changed', ...(placeId ? { data: { place_id: placeId } } : {}) });
    // A channel open with the confirmation there unknown: Reconnect is offered, and its check changes nothing the page can compare.
    const stalled = channel({ remote_code_check: 'unreported' });
    const places = [placeRaw({ link: linkRaw({ channel: stalled }) }),
        placeRaw({ place_id: 'p-other', label: 'Other', account_id: 'install-other', link: linkRaw({ link_id: 'lnk-other', channel: stalled }) })];
    let reads = 0;
    env.routes.set('/api/peer-links/lnk-velm/reconnect', json(200, { ok: true, check: 'pending', link: linkRaw({ channel: stalled }) }));
    const store = createContributionsStore({ client: { uiContributions: async () => ({}) } });
    const detach = store.attach({ ws, target: null });
    const circles = initCircles({ ws, state: { activePage: 'circles' }, showPage: async () => true, contributions: store,
        read: async () => { reads += 1; return normalizePlacesResponse({ connectors: [], circles: [], places }); },
        readStatus: async () => ({}), readModels: async () => ({ items: [] }) });
    t.after(() => { circles.destroy(); detach(); store.destroy(); });
    await settled();
    const body = env.mount.querySelector('[data-circles-body]');
    const fold = body.querySelector('[data-own-row="p-velm"]');
    fold.open = true;
    await body.fire('toggle', { target: fold });
    const line = () => env.mount.querySelector('[data-own-result="p-velm:channel"]').textContent;
    const reconnect = async () => { await body.fire('click', { target: body.querySelector('[data-own-act="reconnect"]') }); await settled(); };
    await reconnect();
    assert.equal(line(), 'Checking…');
    await circles.refresh();
    await settled();
    assert.equal(line(), 'Checking…', 'a read that shows what stood before says nothing of the check');
    notice('p-other');
    await settled();
    assert.equal(line(), 'Checking…', 'another place\'s notice does not end this check');
    const before = reads;
    notice('p-velm');
    await settled();
    assert.equal(reads, before + 1, 'the notice reads the places once');
    assert.equal(line(), '', 'the check is over; the row says the channel as the host reads it');
    assert.match(wordsOf(env.mount.querySelector('[data-own-row="p-velm"]')), /Channel open · confirmation there unknown/);
    await reconnect();
    assert.equal(line(), 'Checking…');
    notice();  // a notice that names no place ends every check that was still going
    await settled();
    assert.equal(line(), '');
});

test('R5-C10: a completion notice that arrives before the pending response stores no ticket, whatever their order', async (t) => {
    const env = setup(t);
    NodeStub.prototype.scrollIntoView = function () {};
    t.after(() => { delete NodeStub.prototype.scrollIntoView; });
    globalThis.CSS = { escape: String };
    env.mount.innerHTML = '<div id="content"></div>';
    const heard = new Map();
    const ws = { on(type, listener) { heard.set(type, [...(heard.get(type) || []), listener]); return () => {}; },
        emit(type, frame) { for (const listener of heard.get(type) || []) listener(frame); } };
    const notice = (placeId) => ws.emit('extension_lifecycle', { skill: 'ouroboros', action: 'place_changed', data: { place_id: placeId } });
    const stalled = channel({ remote_code_check: 'unreported' });
    const places = [placeRaw({ link: linkRaw({ channel: stalled }) })];
    let reply = null;
    env.routes.set('/api/peer-links/lnk-velm/reconnect', () => new Promise((resolve) => { reply = resolve; }));
    const store = createContributionsStore({ client: { uiContributions: async () => ({}) } });
    const detach = store.attach({ ws, target: null });
    const circles = initCircles({ ws, state: { activePage: 'circles' }, showPage: async () => true, contributions: store,
        read: async () => normalizePlacesResponse({ connectors: [], circles: [], places }),
        readStatus: async () => ({}), readModels: async () => ({ items: [] }) });
    t.after(() => { circles.destroy(); detach(); store.destroy(); });
    await settled();
    const body = env.mount.querySelector('[data-circles-body]');
    const fold = body.querySelector('[data-own-row="p-velm"]');
    fold.open = true;
    await body.fire('toggle', { target: fold });
    const line = () => env.mount.querySelector('[data-own-result="p-velm:channel"]').textContent;
    await body.fire('click', { target: body.querySelector('[data-own-act="reconnect"]') });
    await settled();
    assert.equal(line(), '', 'no ticket stands while the response is out');
    notice('p-velm');  // the check completes before its own response comes back
    await settled();
    assert.ok(reply, 'the response is still out');
    reply({ ok: true, check: 'pending', link: linkRaw({ channel: stalled }) });
    await settled();
    assert.equal(line(), '', 'the stale pending answer stored no Checking…');
    assert.match(wordsOf(env.mount.querySelector('[data-own-row="p-velm"]')), /Channel open · confirmation there unknown/);
});

for (const withdrawal of ['revoked', 'missing']) {
    test(`S9 (web half of R5-A4): a Connect whose first read there found the introduction ${withdrawal} opens the withdrawn sheet, not an unread code`, async (t) => {
        const view = sheetPage(t), changed = [], url = '/api/peer-links/connect-ssh';
        view.env.routes.set(url, json(200, { link: pendingRaw(), remote_code: '', ssh_alias: 'box-dev', code_check: 'unreported', remote_withdrawal: withdrawal }));
        await readyToConnect(t, view, { api: { connectSsh, readRemoteCode }, onChanged: (id) => changed.push(id) });
        await view.press('[data-intro-go]');
        assert.match(view.html(), /The introduction was withdrawn on box-dev\. Remove this link here, then introduce Velm again\./);
        assert.doesNotMatch(view.html(), /Could not read the code/);
        assert.ok(view.control('[data-intro-remove]') && view.control('[data-intro-again]'));
        for (const hook of ['[data-intro-retry]', '[data-intro-match]']) assert.equal(view.control(hook), null, `${hook}: reading again cannot bring it back`);
        assert.deepEqual(view.env.calls, [url], 'nothing is read there again');
        assert.deepEqual(changed, ['p-velm'], 'Circles reads the new link');
    });
}

test('S9: a host that does not say (an older one) leaves the unread-code case with Retry; a remote-code answer that does say opens the withdrawn sheet', async (t) => {
    const view = sheetPage(t), url = '/api/peer-links/connect-ssh';
    view.env.routes.set(url, json(200, { link: pendingRaw(), remote_code: '', ssh_alias: 'box-dev', code_check: 'unreported' }));
    await readyToConnect(t, view, { api: { connectSsh, readLink, readRemoteCode } });
    await view.press('[data-intro-go]');
    assert.match(view.html(), /Could not read the code on box-dev\./);
    assert.ok(view.control('[data-intro-retry]'));
    assert.doesNotMatch(view.html(), /withdrawn/);
    view.env.routes.set(CHECK, json(200, { link: hereRaw() }));  // Retry reads this link here first
    view.env.routes.set(`${CHECK}/remote-code`, json(200, { link_id: 'lnk-velm', ssh_alias: 'box-dev', remote_code: '', code_check: 'unreported', remote_withdrawal: 'missing' }));
    await view.press('[data-intro-retry]');
    assert.match(view.html(), /The introduction was withdrawn on box-dev\./);
    assert.equal(view.control('[data-intro-retry]'), null);
});

test('R5-A2: the line after a lost confirmation names the button the sheet really has: Confirm here when the other computer already confirmed', async (t) => {
    const view = sheetPage(t);
    view.env.routes.set(`${CHECK}/remote-code`, json(200, { link_id: 'lnk-velm', ssh_alias: 'box-dev', remote_code: '418207', code_check: 'confirmed' }));
    view.env.routes.set(`${CHECK}/confirm`, new TypeError('Failed to fetch'));
    view.env.routes.set(CHECK, json(200, { link: pendingRaw() }));
    openCodeCheck(pending({ ssh_auto: true }), { api: { readRemoteCode, confirmLink, readLink } });
    await settled();
    assert.equal(wordsOf(view.control('[data-intro-match]')), 'Confirm here');
    await view.press('[data-intro-match]');
    assert.match(view.html(), /already confirmed this link\. Confirm here to start it\./);
    assert.equal(wordsOf(view.control('[data-intro-match]')), 'Confirm here');
});

test('R5-A6: a first socket open while the first read is still out reads once more, and the older answer never paints', async (t) => {
    const env = setup(t);
    globalThis.CSS = { escape: String };
    env.mount.innerHTML = '<div id="content"></div>';
    const answers = [], open = new Set(), store = createContributionsStore();
    let reads = 0;
    const circles = initCircles({ ws: { on: (event, listener) => { if (event === 'open') open.add(listener); return () => open.delete(listener); } },
        state: { activePage: 'circles' }, showPage: async () => true, contributions: store,
        read: () => { reads += 1; return new Promise((resolve) => answers.push(resolve)); },
        readStatus: async () => ({}), readModels: async () => ({ items: [] }) });
    t.after(() => { circles.destroy(); store.destroy(); });
    await settled();
    assert.equal(reads, 1, 'the page began reading when it was shown');
    for (const notify of open) notify({ previouslyConnected: false });  // the socket opens while that read is out
    await settled();
    assert.equal(reads, 2, 'a change between that read\'s start and the subscription would be in neither answer');
    const view = (fields) => normalizePlacesResponse({ places: [placeRaw(fields)], connectors: [], circles: [] });
    answers[1](view({ link: linkRaw({ channel: channel({ state: 'failed', since: NEWER, reason: 'host_unreachable' }) }) }));
    await settled();
    answers[0](view({}));  // the older read answers last
    await settled();
    assert.match(wordsOf(env.mount.querySelector('[data-own-row="p-velm"]')), /Cannot reach box-dev/);
});

test('R5-A2: a typed link_not_pending at They match (a first confirmation committed meanwhile) reads that link and closes the sheet', async (t) => {
    const changed = [];
    const { view, sheet } = checkSheet(t, { confirm: json(409, { error: 'link_not_pending', refusal_code: 'link_not_pending' }),
        link: json(200, { link: { ...pendingRaw(), code_check: 'confirmed' } }), onChanged: (id) => changed.push(id) });
    await settled();
    await view.press('[data-intro-match]');
    assert.deepEqual(view.env.calls, [CHECK, `${CHECK}/remote-code`, `${CHECK}/confirm`, CHECK]);
    assert.equal(sheet.closed, true, 'no check is waiting any more');
    assert.deepEqual(changed, ['p-velm']);
});

test('D3: a pairing read that cannot carry the reverse direction never auto-resumes on "same terms"', async (t) => {
    // The server's own GET /api/peer-links/{id} before the contract fix sent exactly these fields:
    // the sheet read the local terms fine, but the reverse may-start direction never arrived, so
    // the same-terms resume was dead in production no matter what the stored link held. The owner
    // chooses with the terms shown; only a read that carries both directions can resume alone.
    const preFixRead = { link_id: 'lnk-earlier', place_id: 'p-velm', peer_label: 'Velm',
        peer_install_id: 'install-velm', code: '418207', code_check: 'pending', revoked_at: '',
        ssh_auto: true, ssh_alias: 'box-dev', transport: 'channel' };
    const page = await connectAgain(t, { storedLink: preFixRead });
    const { view, changed } = page;
    assert.match(view.html(), /An introduction to box-dev is already waiting for its code check\./);
    assert.match(view.html(), /Velm can write and ask for work here\./, 'its terms, not the ones just chosen');
    assert.deepEqual(changed, [], 'not resumed: the reverse direction was never read');
    assert.deepEqual([view.control('[data-intro-back]') !== null, wordsOf(view.control('[data-intro-resume]'))], [true, 'Resume'],
        'the owner\'s own choice carries it');
    page.sheet.close();
});

test('D6: the Channel row names the check\'s own error, and an older host\'s note still speaks', () => {
    assert.equal(normalizeChannel(channel({ last_check: 'failed', last_check_detail: 'store_unavailable: the link registry could not be read now' })).lastCheckDetail,
        'store_unavailable: the link registry could not be read now');
    assert.equal(normalizeChannel(channel()).lastCheckDetail, '', 'a host that does not say');
    const failed = channelStatusWords(placeOf({ link: linkRaw({ channel: channel({ last_check: 'failed',
        detail: 'Confirm the six-digit code on the other Ouroboros.',
        last_check_detail: 'store_unavailable: the link registry could not be read now' }) }) }));
    assert.deepEqual([failed.word, failed.tone, failed.reconnect, failed.detail],
        ['Last check failed', 'warn', true, 'store_unavailable: the link registry could not be read now'],
        'the specific error the check returned, not the confirmation note');
    const older = channelStatusWords(placeOf({ link: linkRaw({ channel: channel({ last_check: 'failed', detail: 'No answer in 10 s' }) }) }));
    assert.equal(older.detail, 'No answer in 10 s', 'a host without the field keeps its channel note');
    const open = strip(ownRowHtml(placeOf({ link: linkRaw({ channel: channel({ last_check: 'failed',
        last_check_detail: 'store_unavailable: registry locked' }) }) }), { ...UI, open: 'p-velm' }));
    assert.match(open, /Channel Last check failed Details store_unavailable: registry locked Reconnect/);
    assert.doesNotMatch(open, /Connected/);
});

test('a reopened automatic check takes the confirmation in flight from this link\'s record now, not from the Circles row it opened from', async (t) => {
    // In-memory doors only: nothing is requested and nothing changes on either computer.
    const calls = [];
    let step = 'confirm';  // They match was pressed in another sheet after Circles drew the row; its answer never came
    const api = {
        readLink: async (id) => { calls.push(['here', id]); return normalizeLink(hereRaw({ ssh_pending_step: step })); },
        readRemoteCode: async (id) => { calls.push(['there', id]); return { linkId: id, remoteCode: '418207', remoteCodeCheck: 'pending', sshAlias: 'box-dev' }; },
        confirmLink: async (id, options) => { calls.push(['confirm', id, options]); return {}; },
        revokeLink: async (id, options) => { calls.push(['revoke', id, options]); return { revokedAt: AT, remoteRevoked: null }; },
    };
    const held = sheetPage(t), asked = [];
    const first = openCodeCheck(pending({ ssh_auto: true, ssh_pending_step: '' }),
        { api, askConfirm: async (dialog) => { asked.push(dialog.body); return true; } });
    await settled();
    assert.deepEqual(calls, [['here', 'lnk-velm'], ['there', 'lnk-velm']], 'this link here, then the code there');
    assert.match(held.html(), /The other computer has not confirmed the result\./);
    assert.equal(held.control('[data-intro-match]').disabled, true, 'two equal codes do not send a second confirmation');
    await held.press('[data-intro-match]');
    await held.press('[data-intro-retry]');
    assert.deepEqual(calls.slice(2), [['here', 'lnk-velm'], ['there', 'lnk-velm']], 'Check again reads both again and writes nothing');
    assert.equal(wordsOf(held.control('[data-intro-differ]')), 'Remove here');
    await held.press('[data-intro-differ]');
    assert.deepEqual(asked, ['This removes the link on this computer only.']);
    assert.deepEqual(calls.slice(4), [['revoke', 'lnk-velm', { revokeRemote: false, expectPending: true }]], 'removed here only, nothing sent there');
    assert.ok(first.closed);

    // The other way round: the row still shows a confirmation the host has since cleared; the record alone gives the ordinary choice.
    step = '';
    calls.length = 0;
    const fresh = sheetPage(t);
    const second = openCodeCheck(pending({ ssh_auto: true, ssh_pending_step: 'confirm' }), { api });
    await settled();
    assert.match(fresh.html(), /Code here 418 207 Code on box-dev 418 207/);
    assert.equal(wordsOf(fresh.control('[data-intro-differ]')), 'They differ');
    await fresh.press('[data-intro-match]');
    assert.deepEqual(calls, [['here', 'lnk-velm'], ['there', 'lnk-velm'], ['confirm', 'lnk-velm', { confirmRemote: true }]]);
    assert.ok(second.closed);

    // A record that cannot be read here holds everything: nothing is read there or sent; Check again or Close.
    calls.length = 0;
    const unread = sheetPage(t);
    const third = openCodeCheck(pending({ ssh_auto: true, ssh_pending_step: '' }), { api: { ...api,
        readLink: async (id) => { calls.push(['here', id]); throw new Error('The link could not be read.'); } } });
    await settled();
    assert.match(unread.html(), /Could not confirm whether the link started\./);
    for (const hook of ['[data-intro-match]', '[data-intro-differ]', '[data-intro-retry]']) assert.equal(unread.control(hook), null, hook);
    await unread.press('[data-intro-check]');
    assert.deepEqual(calls, [['here', 'lnk-velm'], ['here', 'lnk-velm']]);
    third.close();
});

test('Resume of an earlier automatic introduction, Retry and a reopened check offer one choice from a fresh read of that pair; nothing is offered while it reads', async (t) => {
    // Inert fixture doors only. The terms screen of the earlier introduction stayed open; meanwhile a confirmation was recorded
    // for that link here (another sheet), and the code there answers late.
    const page = await connectAgain(t, { choice: 'shared' });
    const { view, existing } = page;
    assert.match(view.html(), /already waiting for its code check/);
    const here = json(200, { link: { ...pendingRaw('lnk-earlier'), ssh_pending_step: 'confirm' } });
    const late = json(200, { link_id: 'lnk-earlier', ssh_alias: 'box-dev', remote_code: '418207', code_check: 'pending' });
    let hereAnswer, answer;
    view.env.routes.set(existing, () => new Promise((resolve) => { hereAnswer = () => resolve(here); }));
    view.env.routes.set(`${existing}/remote-code`, () => new Promise((resolve) => { answer = () => resolve(late); }));
    const before = view.env.calls.length;
    const held = (phase) => {
        for (const hook of ['[data-intro-match]', '[data-intro-differ]']) assert.equal(view.control(hook)?.disabled, true, `${hook} waits for ${phase}`);
    };
    await view.press('[data-intro-resume]');
    assert.deepEqual(view.env.calls.slice(before), [existing], 'do not ask there before the local record answers');
    held('the local GET');
    assert.equal(view.control('[data-intro-resume]'), null, 'the earlier choice is not actionable during the local GET');
    hereAnswer();
    await settled();
    assert.deepEqual(view.env.calls.slice(before), [existing, `${existing}/remote-code`], 'this link here, then the code there');
    assert.match(view.html(), /Reading the code on box-dev…/);
    held('remote-code');
    answer();
    await settled();
    const choice = () => [view.html(), view.control('[data-intro-match]')?.disabled, wordsOf(view.control('[data-intro-differ]'))];
    const resumed = choice();
    assert.match(resumed[0], /The other computer has not confirmed the result\./, 'the record read now, not the earlier screen');
    assert.deepEqual(resumed.slice(1), [true, 'Remove here']);
    view.env.routes.set(existing, here);
    view.env.routes.set(`${existing}/remote-code`, late);
    await view.press('[data-intro-retry]');
    assert.deepEqual(choice(), resumed, 'Retry gives the same choice');
    page.sheet.close();
    openCodeCheck(pending({ ssh_auto: true, link_id: 'lnk-earlier' }), { api: { readLink, readRemoteCode } });
    await settled();
    assert.deepEqual(choice(), resumed, 'a reopened row gives the same choice');
    assert.equal(view.env.calls.filter((call) => call.endsWith('/confirm')).length, 0, 'nothing confirmed, nothing sent a second time');
});

test('Resume closes and notifies Circles when remote-code says the local introduction settled after its GET', async (t) => {
    const { view, sheet, existing, changed } = await connectAgain(t, { choice: 'shared' });
    view.env.routes.set(`${existing}/remote-code`, json(409, { refusal_code: 'link_not_pending' }));
    const before = view.env.calls.length;
    await view.press('[data-intro-resume]');
    assert.equal(sheet.closed, true, 'a settled local link must not still offer Remove here');
    assert.deepEqual(changed, ['p-velm', 'p-velm'], 'Resume selects the row; the settled result updates it');
    assert.deepEqual(view.env.calls.slice(before), [existing, `${existing}/remote-code`], 'no extra request or write');
});

test('Check again after a typed confirmation refusal and a failed local read makes a fresh automatic observation', async (t) => {
    const there = `${CHECK}/remote-code`, confirm = `${CHECK}/confirm`;
    const { view, sheet } = checkSheet(t, { confirm: json(503, { refusal_code: 'pairing_terms_unconfirmed' }),
        link: json(503, { refusal_code: 'peer_links_unreadable' }) });
    await settled();
    await view.press('[data-intro-match]');
    assert.match(view.html(), /Could not confirm whether the link started/);
    assert.match(view.html(), /Could not verify/);
    assert.deepEqual(view.env.calls, [CHECK, there, confirm, CHECK]);
    view.env.routes.set(CHECK, json(200, { link: hereRaw() }));
    await view.press('[data-intro-check]');
    assert.deepEqual(view.env.calls.slice(4), [CHECK, there], 'Check again reads here and there, without confirming again');
    const choice = () => [view.html(), view.control('[data-intro-match]')?.disabled, wordsOf(view.control('[data-intro-differ]'))];
    const kept = choice();
    assert.doesNotMatch(kept[0], /Could not verify/, 'the old alert is not a result of the new read');
    assert.deepEqual(kept.slice(1), [false, 'They differ']);
    sheet.close();
    openCodeCheck(pending({ ssh_auto: true }), { api: { readLink, readRemoteCode } });
    await settled();
    assert.deepEqual(choice(), kept, 'reopening does not offer a different choice');
});

test('a local confirmation reserved between the two reads holds They match and makes removal local only', async (t) => {
    const view = sheetPage(t), there = `${CHECK}/remote-code`;
    let step = '';
    view.env.routes.set(CHECK, () => json(200, { link: hereRaw({ ssh_pending_step: step }) }));
    for (const code of ['418207', '999000']) {
        step = '';
        view.env.routes.set(there, () => {
            step = 'confirm';  // a newer observation from the same owner door, not from the remote peer
            return json(200, { link_id: 'lnk-velm', ssh_alias: 'box-dev', remote_code: code, code_check: 'pending', ssh_pending_step: step });
        });
        const before = view.env.calls.length;
        const open = () => openCodeCheck(pending({ ssh_auto: true }), { api: { readLink, readRemoteCode } });
        const sheet = open();
        await settled();
        assert.equal(view.control('[data-intro-match]')?.disabled, true, `the newer reservation holds confirmation (${code})`);
        assert.equal(wordsOf(view.control('[data-intro-differ]')), 'Remove here', 'the newer reservation also limits removal');
        await view.press('[data-intro-match]');
        const kept = view.html();
        sheet.close();
        const reopened = open();
        await settled();
        assert.equal(view.html(), kept, 'reopening shows the same confirmation and removal scope');
        assert.deepEqual(view.env.calls.slice(before), [CHECK, there, CHECK, there], 'no second confirm, revoke or extra GET');
        reopened.close();
    }
});

test('Escape closes an automatic same-terms Resume while the local GET waits and ignores its late reply', async (t) => {
    const view = sheetPage(t), id = 'lnk-earlier', existing = `/api/peer-links/${id}`, connect = '/api/peer-links/connect-ssh';
    const here = json(200, { link: hereRaw({ link_id: id }) });
    let first = true, answer;
    view.env.routes.set(connect, json(409, { refusal_code: 'link_already_pending', link_id: id }));
    view.env.routes.set('/api/places', earlierPlaces());
    view.env.routes.set(existing, () => {
        if (first) { first = false; return here; }
        return new Promise((resolve) => { answer = () => resolve(here); });
    });
    const sheet = await readyToConnect(t, view, { api: { connectSsh, readLink, readRemoteCode, readPlaces } });
    await view.press('[data-intro-go]');
    const calls = [connect, existing, '/api/places', existing];
    assert.deepEqual(view.env.calls, calls, 'the automatic Resume reached only its local observation');
    await view.sheet().querySelector('[role="dialog"]').fire('keydown', { key: 'Escape', target: view.control('[data-intro-body]'),
        preventDefault() {}, stopPropagation() {} });
    const closedOnEscape = sheet.closed;
    answer();
    await settled();
    assert.equal(closedOnEscape, true, 'Escape closes during the read-only observation');
    assert.deepEqual(view.env.calls, calls, 'a late reply must not send remote-code or reopen the sheet');
    assert.equal(view.sheet(), null);
});

test('a stale They-differ removal refused by the settled link closes the sheet and tells Circles, without a re-read', async (t) => {
    const view = sheetPage(t), id = 'lnk-velm', url = `/api/peer-links/${id}`;
    let reads = 0;
    view.env.routes.set(url, () => json(200, { link: reads++ === 0 ? hereRaw() : hereRaw({ code_check: 'confirmed' }) }));
    view.env.routes.set(`${url}/remote-code`, json(200, { link_id: id, ssh_alias: 'box-dev', remote_code: '999000', code_check: 'pending' }));
    let revokes = 0;
    view.env.routes.set(`${url}/revoke`, () => { revokes += 1; return json(409, { error: 'link_not_pending', refusal_code: 'link_not_pending' }); });
    const changed = [];
    const sheet = openCodeCheck(pending({ ssh_auto: true }), { api: { readLink, readRemoteCode, revokeLink },
        askConfirm: async () => true, onChanged: (placeId) => changed.push(placeId) });
    await settled();
    await view.press('[data-intro-differ]');
    assert.equal(sheet.closed, true, 'the stale removal ends at the settled introduction');
    assert.deepEqual(changed, ['p-velm'], 'Circles reads the row again');
    assert.equal(revokes, 1);
    assert.deepEqual(view.env.calls, [url, `${url}/remote-code`, `${url}/revoke`], 'the refusal is the answer: no second request');
    assert.equal(view.sheet(), null);
});

test('F3: a changed removal scope reobserves the pending link and offers Remove here without another removal', async (t) => {
    const there = `${CHECK}/remote-code`, revoke = `${CHECK}/revoke`, sent = [], changed = [];
    const { view, sheet } = checkSheet(t, { link: json(200, { link: hereRaw({ ssh_pending_step: 'confirm' }) }),
        askConfirm: async () => true, onChanged: (id) => changed.push(id) });
    view.env.routes.set(there, json(200, { link_id: 'lnk-velm', ssh_alias: 'box-dev', remote_code: '999000', code_check: 'pending' }));
    view.env.routes.set(revoke, (_url, init) => {
        sent.push(JSON.parse(init.body));
        return json(409, { refusal_code: 'revoke_scope_changed' });
    });
    await settled();
    assert.equal(wordsOf(view.control('[data-intro-differ]')), 'They differ');
    await view.press('[data-intro-differ]');
    assert.equal(sheet.closed, false);
    assert.equal(wordsOf(view.control('[data-intro-differ]')), 'Remove here');
    assert.equal(view.control('[data-intro-match]').disabled, true);
    assert.deepEqual(view.env.calls, [CHECK, there, revoke, CHECK, there]);
    assert.deepEqual(sent, [{ revoke_remote: true, expect_pending: true }]);
    assert.deepEqual(changed, [], 'the refusal is not a removal');
    sheet.close();
});

test('C5: a lost Connect reply recovered by its attempt ID ends with no Circles refresh after Escape', async (t) => {
    const view = sheetPage(t), url = '/api/peer-links/connect-ssh', id = 'lnk-paired';
    let attempt, answer;
    view.env.routes.set(url, (_address, init) => {
        attempt = JSON.parse(init.body).attempt_id;
        view.env.routes.set(`/api/peer-links/${attempt}`, () => json(200, { link: pendingRaw(id) }));
        return json(504, { error: 'response_interrupted' });
    });
    view.env.routes.set('/api/places', earlierPlaces());
    view.env.routes.set(`/api/peer-links/${id}`, () => new Promise((resolve) => { answer = () => resolve(json(200, { link: { ...pendingRaw(id), ssh_pending_step: '' } })); }));
    let refreshes = 0;
    const changed = [];
    const sheet = await readyToConnect(t, view, { api: { connectSsh, readLink, readRemoteCode, readPlaces },
        onChanged: (placeId) => changed.push(placeId), refresh: () => { refreshes += 1; } });
    await view.press('[data-intro-go]');
    // The same terms resume automatically; the resumed link's observation (this link here) is still reading.
    assert.deepEqual(view.env.calls, [url, `/api/peer-links/${attempt}`, '/api/places', `/api/peer-links/${id}`]);
    assert.deepEqual(changed, ['p-velm']);
    await view.sheet().querySelector('[role="dialog"]').fire('keydown', { key: 'Escape', target: view.control('[data-intro-body]'),
        preventDefault() {}, stopPropagation() {} });
    const callsOnEscape = view.env.calls.slice();
    assert.equal(sheet.closed, true, 'Escape closes during the same-link observation');
    answer();
    await settled();
    assert.deepEqual(view.env.calls, callsOnEscape, 'the late same-link reply sends no remote-code and reopens nothing');
    assert.deepEqual(changed, ['p-velm']);
    assert.equal(refreshes, 0, 'a closed sheet does not refresh Circles');
    assert.equal(view.sheet(), null);
});

test('gateway_ports_exposed on Connect stays on the form with the refusal and refreshes Circles for the pending row', async (t) => {
    const view = sheetPage(t), url = '/api/peer-links/connect-ssh';
    view.env.routes.set(url, json(409, {
        error: 'gateway_ports_exposed',
        refusal_code: 'gateway_ports_exposed',
        detail: 'The return port on box-dev may be open to the network, so SSH was stopped. Set GatewayPorts no for the SSH server on box-dev, then try again.',
        ssh_detail: 'port 40123 is not proven to listen on loopback only; nothing was dialled',
    }));
    let refreshes = 0;
    const sheet = await readyToConnect(t, view, { api: { connectSsh }, refresh: () => { refreshes += 1; } });
    await view.press('[data-intro-go]');
    assert.equal(sheet.closed, false);
    assert.equal(view.sheet().querySelector('[role="dialog"]').dataset.step, 'compose');
    assert.match(view.html(), /GatewayPorts no for the SSH server on box-dev/);
    assert.match(view.sheet().querySelector('[data-intro-error-detail]').querySelector('.ui-result-details').textContent, /40123/);
    assert.equal(refreshes, 1);
    assert.match(introFailure(refusal(409, 'gateway_ports_exposed'), { alias: 'win-pc' }), /GatewayPorts no.*win-pc/);
    sheet.close();
});
