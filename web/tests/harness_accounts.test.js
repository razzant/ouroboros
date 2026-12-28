import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import test from 'node:test';

import {
    LOCATION_REFUSAL_SENTENCE,
    READ_FAILED,
    READ_OK,
    accountLoginOutcome,
    accountRows,
    createClaudexorStatusStore,
    statusUnavailableNote,
} from '../modules/claudexor_status_store.js';
import {
    accountMetaLine,
    accountMetaParts,
    accountRowFacts,
    bareRowStatusText,
    daemonAnswered,
    daemonStatusLine,
    destroyHarnessAccounts,
    familyAction,
    familyStatus,
    initHarnessAccounts,
    needsSignIn,
    normalizeProfileName,
    promptProfileName,
    quotaSummary,
    removeAccountConfirmBody,
    refreshActionKind,
    refreshActionLabel,
    runtimeActionLabel,
    serviceBannerLine,
    renderAgentsServiceBanner,
    startLogin,
    unreadFacets,
    harnessFamilyMarkup,
    refreshHarnessStatus,
    vendorCredentialRetainedNotice,
    verificationBadge,
    wakeDaemon,
} from '../modules/harness_accounts.js';
// The login machinery moved to the shared controller module (phase 2) so the
// onboarding wizard can mount the same flow; the assertions below are
// unchanged, which is what makes the extraction behavior-preserving.
import {
    ATTACH_FALLBACK_MS,
    UNCONFIRMED_TEXT,
    attachFallbackDue,
    cancelLoginJob,
    confirmLoginLive,
    createLoginCardController,
    deviceCodeDisclosure,
    failureText,
    jobDetail,
    jobStateSummary,
    loginCardFace,
    loginCardHtml,
    loginInputSupport,
    loginReleaseProven,
    loginStatusLine,
    loginVerdict,
    pollResponseApplies,
    preserveCardFocus,
    submitLoginInput,
} from '../modules/harness_login_cards.js';
import { applyPayload, currentPayload, pendingMisses } from '../modules/i18n.js';
import { escapeHtmlAttr } from '../modules/utils.js';
import { setup } from './dashboard_dom_fixture.js';
import { Stub, settle } from './helpers/settings_dom.js';
import { overlaid } from './helpers/overlay_page.js';

test('account actions stack at the app shell compact breakpoint', () => {
    const css = readFileSync(new URL('../style.css', import.meta.url), 'utf8')
        .replace(/\r\n?/g, '\n');
    // In Settings the row stands in a pane beside the list (79fac1cf4): the narrow box it is drawn in decides, never the
    // window.
    assert.ok(css.includes(`@container (max-width: 34rem) {
    :where(#page-settings) .harness-account-row {
        grid-template-columns: minmax(0, 1fr);
        grid-template-areas: "main" "meta" "actions";`),
    'in Settings account actions must drop below status before the pane squeezes the row');
    // Everywhere else (the first-run wizard, a place's sheet) no pane measures the row: the window rule keeps it.
    assert.ok(css.includes(`@media (max-width: 980px) {
    .harness-account-row:where(:not(#page-settings *)) {
        grid-template-columns: minmax(0, 1fr);
        grid-template-areas: "main" "meta" "actions";`),
    'account actions must drop below status before the persistent sidebar squeezes the row');
});

test('service Diagnostics shares the touch hit area and token keyboard focus', () => {
    assert.match(renderAgentsServiceBanner(), /class="settings-disclosure ui-hit-area"/);
    const css = readFileSync(new URL('../style.css', import.meta.url), 'utf8');
    assert.match(css, /\.settings-disclosure:focus-visible\s*\{\s*outline: 2px solid var\(--focus-accent-border\);\s*outline-offset: 2px;/);
});

test('managed runtime keeps one contextual Connect intent across install, repair, and update', () => {
    const payload = (runtime, daemon = {}) => ({ daemon: { state: 'not_provisioned', runtime, ...daemon } });

    // The owner-locked dictionary is exactly four labels, independent of the
    // connected state: Connect | Install & connect | Update & connect | Fix & connect.
    assert.equal(runtimeActionLabel(payload({ state: 'missing' })), 'Install & connect');
    assert.equal(runtimeActionLabel(payload({ state: 'error' })), 'Fix & connect');
    assert.equal(runtimeActionLabel(payload({ state: 'update_available' })), 'Update & connect');
    assert.equal(runtimeActionLabel(payload({ state: 'ready' })), 'Connect');

    assert.ok(daemonStatusLine(payload({ state: 'missing' })).text.includes('installs Claudexor'));
    assert.ok(daemonStatusLine(payload({ state: 'ready', version: '3.3.7' })).text.includes('3.3.7 is ready'));
    assert.ok(daemonStatusLine(payload({ state: 'installing', target_version: '3.3.7' })).text.includes('Claudexor 3.3.7'));
    const staged = daemonStatusLine(payload(
        { state: 'update_staged', staged_version: '3.3.7' },
        { state: 'running', engine_version: '3.2.1' },
    ));
    assert.equal(staged.tone, 'warn');
    assert.ok(staged.text.includes('3.3.7 is ready'));
    assert.ok(staged.text.includes('Engine 3.2.1 keeps running'));
    const repair = daemonStatusLine(payload({ state: 'error', last_error: 'checksum mismatch' }));
    assert.equal(repair.tone, 'error');
    assert.ok(repair.text.includes('Connect retries automatically'));
});

test('a slow first read says it is checking, and an idle daemon is not dressed as a fault', () => {
    // Owner report (2026-08-08): the panel sat silent for tens of seconds and then
    // showed a WARN line about the daemon "not answering" — indistinguishable from
    // breakage. Both faces are pinned: the in-flight first read announces itself
    // with its real cost, and the ordinary idle daemon reads as installed-and-lazy.
    const checking = daemonStatusLine({}, { checking: true });
    assert.equal(checking.tone, 'muted');
    assert.ok(checking.text.includes('Checking Claudexor'));
    assert.ok(/minute/.test(checking.text), 'the honest cost of the first read is stated');

    // Once ANY daemon state is known the checking line steps aside — a stable
    // line beats a flicker on every 5s poll.
    const known = daemonStatusLine(
        { daemon: { state: 'running', engine_version: '3.3.13', runtime: {} } },
        { checking: true },
    );
    assert.equal(known.tone, 'ok');
    // The verdict leads; the engine version is the quiet fact beside it.
    assert.equal(known.text, 'Claudexor ready');
    assert.equal(known.version, 'engine 3.3.13');

    const idle = daemonStatusLine({ daemon: { state: 'stale', runtime: { state: 'ready', version: '3.3.13' } } });
    assert.equal(idle.tone, 'muted', 'a lazy daemon is not a warning');
    assert.ok(idle.text.includes('3.3.13 is installed'));
    assert.ok(/starts automatically/.test(idle.text), 'the line says what happens next');
    assert.ok(!/not answering/.test(idle.text), 'no fault language for the ordinary idle state');
});

test('the login card explains foreground runtime preparation and retries the same intent', () => {
    // No status snapshot: the card IS mid-check but has no phase evidence —
    // the honest generic, never the old "Installing or checking" hedge.
    const preparing = loginCardHtml({
        harness: 'claude', profile: '', envelope: null, preparingRuntime: true,
        error: '', verdict: null, confirming: false,
    });
    assert.ok(preparing.includes('Checking Claudexor…'));
    assert.ok(!preparing.includes('Installing or checking'));
    assert.ok(!preparing.includes('data-login-retry'));

    // The status snapshot names the phase: a minutes-long install says so.
    const installing = loginCardHtml({
        harness: 'claude', profile: '', envelope: null, preparingRuntime: true,
        error: '', verdict: null, confirming: false,
    }, Date.now(), { statusPayload: {
        daemon: { state: 'unreachable', runtime: { state: 'installing', target_version: '3.3.14' } },
    } });
    assert.ok(installing.includes('Installing Claudexor 3.3.14…'));

    const starting = loginCardHtml({
        harness: 'claude', profile: '', envelope: null, preparingRuntime: true,
        error: '', verdict: null, confirming: false,
    }, Date.now(), { statusPayload: {
        daemon: { state: 'stale', runtime: { state: 'ready' } },
    } });
    assert.ok(starting.includes('Starting the Claudexor daemon…'));

    const failed = loginCardHtml({
        harness: 'claude', profile: '', envelope: null, preparingRuntime: false,
        error: 'checksum mismatch', verdict: null, confirming: false,
    });
    assert.ok(failed.includes('checksum mismatch'));
    assert.ok(failed.includes('data-login-retry'));
    assert.ok(!failed.includes('Checking Claudexor…'));
});

// GOLDEN fixture: the real /v2/credential-profiles body, produced by PARSING a
// sample through Claudexor's own Zod ControlCredentialProfilesResponse schema
// (packages/schema/src/credential-profile.ts) — not a hand-written flat map.
// If the upstream shape drifts, regenerate this file from the schema; the JS
// must consume whatever the schema emits.
const CREDENTIAL_PROFILES_RESPONSE = JSON.parse(readFileSync(
    fileURLToPath(new URL('./fixtures/credential_profiles_response_unified.json', import.meta.url)),
    'utf-8',
));

test('both verification statuses are honest: vendor is trusted, local is neutral, never a permanent alarm', () => {
    // Q2-а: the local status has lied before (verification: passed a minute
    // before a 401), so it must never render as trusted. Finding #2: some
    // harnesses (cursor) have NO vendor probe in the engine, so a warn-toned
    // "not verified" there is an alarm nothing can ever clear — the local
    // state stays labeled unverified in WORDS, in a neutral tone.
    const vendor = verificationBadge({ status: {
        verification: 'passed', verification_source: 'vendor', last_verified_at: '2099-08-03T10:00:00Z',
    } });
    assert.equal(vendor.tone, 'ok');
    assert.equal(vendor.label, 'Login verified');
    // The raw ISO instant left the badge entirely (owner: a row must never lead
    // with a timestamp); accountMetaLine humanizes it on line 2 instead.
    assert.doesNotMatch(vendor.label, /\d{4}-\d{2}-\d{2}/);

    const local = verificationBadge({ status: { verification: 'passed', verification_source: 'local_store' } });
    assert.equal(local.tone, 'muted');
    // Narrower claim, narrower words — shorter, but "not verified live" stays.
    assert.equal(local.label, 'Signed in — not verified live');

    assert.equal(verificationBadge({ status: {} }).label, 'Not signed in');
    assert.deepEqual(verificationBadge({ status: { verification: 'not_run' } }),
        { tone: 'muted', label: 'Not verified' });
    assert.deepEqual(verificationBadge({ status: {
        availability: 'unknown', verification: 'not_run',
    } }), { tone: 'muted', label: 'Login status unknown' });
    assert.equal(verificationBadge({ status: { verification: 'failed', verification_source: 'vendor' } }).tone, 'error');
});

// `freshness` is a REQUIRED member of the daemon's quota snapshot
// (@claudexor/schema quota.ts, `z.enum(['fresh','stale','unknown'])`), so every
// fixture here carries it exactly as the wire does.
test('an exhausted window is shown with its reset time, never hidden', () => {
    const snapshots = [{
        subject: { harness: 'codex', subject_id: 'lagoon' }, freshness: 'fresh',
        constraints: [{ used_ratio: 1.0, resets_at: '2099-08-04T00:00:00Z' }],
    }];
    // Owner ask: the limit text compact and understandable. The RESET is
    // humanized against a fixed now, and the raw instant stays on `resetsAt`.
    const now = Date.parse('2099-08-03T22:00:00Z');
    const summary = quotaSummary(snapshots, 'codex', 'lagoon', { nowMs: now });
    assert.equal(summary.exhausted, true);
    assert.equal(summary.resetsAt, '2099-08-04T00:00:00Z');
    assert.equal(summary.label, 'Limit reached · resets in 2h');
    assert.doesNotMatch(summary.label, /\d{4}-\d{2}-\d{2}/);

    const healthy = quotaSummary([{
        subject: { harness: 'codex' }, freshness: 'fresh', constraints: [{ used_ratio: 0.42 }],
    }], 'codex');
    assert.equal(healthy.exhausted, false);
    assert.equal(healthy.label, '42% used');
    // Read, and nothing to say about THIS account: absence stated as absence.
    assert.deepEqual(quotaSummary([], 'codex'),
        { label: 'Usage unavailable', exhausted: false, resetsAt: '', tone: 'muted' });
    // A REFUSED quota read licenses no usage claim at all, while the catalogue
    // and account facets beside it stay authoritative.
    assert.equal(quotaSummary([{
        subject: { harness: 'codex' }, freshness: 'fresh', constraints: [{ used_ratio: 0.42 }],
    }], 'codex', '', { quotaRead: 'failed' }).label, 'Limits not checked');
});

test('the card reads a window on the same bar the runtime dispatches on', () => {
    // Two ways the card and the runtime disagreed about the SAME snapshot.
    //
    // 1. STALENESS. `harness_window_wait_hint` skips any snapshot that is not
    //    `fresh` ("an old reading must not block a lane"), so a stale spent window
    //    still dispatches — while the card painted it red and named a reset time,
    //    telling the owner a lane was down that was in fact serving.
    const stale = [{
        subject: { harness: 'codex', subject_id: 'lagoon' }, freshness: 'stale',
        constraints: [{ used_ratio: 1.0, resets_at: '2099-08-04T00:00:00Z' }],
    }];
    assert.deepEqual(quotaSummary(stale, 'codex', 'lagoon'),
        { label: 'Usage unavailable', exhausted: false, resetsAt: '', tone: 'muted' });
    assert.equal(quotaSummary([{ ...stale[0], freshness: 'unknown' }], 'codex', 'lagoon').exhausted, false);
    assert.equal(quotaSummary([{ ...stale[0], freshness: 'fresh' }], 'codex', 'lagoon').exhausted, true);

    // 2. WHICH CONSTRAINT. The runtime spends a profile when ANY of its constraints
    //    is cooling down or full; the card read exhaustion off the single highest
    //    used_ratio, so a cooling 5-hour window hid behind a busier weekly one...
    const cooling = [{
        subject: { harness: 'codex', subject_id: 'lagoon' }, freshness: 'fresh',
        constraints: [
            { used_ratio: 0.20, cooldown_until: '2099-08-04T00:00:00Z' },
            { used_ratio: 0.80 },
        ],
    }];
    const summary = quotaSummary(cooling, 'codex', 'lagoon');
    assert.equal(summary.exhausted, true);
    assert.equal(summary.resetsAt, '2099-08-04T00:00:00Z');

    // ...and vanished entirely when the cooling constraint reported no ratio at all,
    // because a non-finite used_ratio was skipped before it could be read.
    const ratioless = [{
        subject: { harness: 'codex', subject_id: 'lagoon' }, freshness: 'fresh',
        constraints: [{ cooldown_until: '2099-08-04T00:00:00Z' }],
    }];
    assert.equal(quotaSummary(ratioless, 'codex', 'lagoon').exhausted, true);
});

test('a named profile\'s exhausted window is never reported as the default account\'s', () => {
    // The daemon stamps the DEFAULT subject with subject_id null and scopes every
    // cooldown to its own subject ("a profiled limit must never cool the default
    // subject down"). The row that names ONE account has to honour that: the old
    // `!subjectId ||` wildcard made the default row match every subject on the
    // harness and paint itself red off someone else's spent window.
    const snapshots = [
        { subject: { harness: 'codex', subject_id: null }, freshness: 'fresh',
          constraints: [{ used_ratio: 0.05 }] },
        { subject: { harness: 'codex', subject_id: 'lagoon' }, freshness: 'fresh',
          constraints: [{ used_ratio: 1.0, resets_at: '2099-08-04T00:00:00Z' }] },
    ];
    const defaultRow = quotaSummary(snapshots, 'codex', '');
    assert.equal(defaultRow.exhausted, false);
    assert.equal(defaultRow.label, '5% used');
    const namedRow = quotaSummary(snapshots, 'codex', 'lagoon');
    assert.equal(namedRow.exhausted, true);
    assert.equal(namedRow.resetsAt, '2099-08-04T00:00:00Z');
});

test('typed quota gaps are exact-subject, neutral, and distinct in words', () => {
    const absences = [
        { subject: { harness: 'claude', subject_id: 'pool-4' }, reason: 'refresh_failed', detail: 'secret-like prose is not parsed' },
        { subject: { harness: 'claude', subject_id: 'pool-3' }, reason: 'rate_limited' },
    ];
    const waiting = quotaSummary([], 'claude', 'pool-4', { absences });
    assert.equal(waiting.label, 'Usage refresh failed · secret-like prose is not parsed');
    assert.equal(waiting.tone, 'muted');
    assert.equal(quotaSummary([], 'claude', 'pool-3', { absences }).label,
        'Usage check rate-limited');
    for (const [reason, label] of [
        ['probe_skipped_rate_limited', 'Usage check paused after a rate limit'],
        ['poll_paced', 'Usage check paced'],
        ['not_logged_in', 'Usage unavailable · not signed in'],
    ]) {
        assert.equal(quotaSummary([], 'claude', 'pool-4', { absences: [{
            subject: { harness: 'claude', subject_id: 'pool-4' }, reason,
        }] }).label, label, reason);
    }
    assert.equal(quotaSummary([], 'claude', 'pool-2', { absences }).label,
        'Usage unavailable', 'a sibling absence must not color this subject');
    const future = quotaSummary([], 'claude', 'pool-4', { absences: [
        { subject: { harness: 'claude', subject_id: 'pool-4' }, reason: 'future_reason', detail: 'auth_revoked' },
    ] });
    assert.equal(future.tone, 'muted', 'unknown reason and detail prose stay neutral');
    assert.equal(future.label, 'Usage unavailable · auth_revoked',
        'detail is displayed as text but cannot select the warning tone');
    assert.equal(quotaSummary([], 'claude', 'pool-4', { absences: [
        { subject: { harness: 'claude', subject_id: 'pool-4' }, reason: 'auth_revoked' },
    ] }).tone, 'muted');

    assert.deepEqual(quotaSummary([], 'claude', 'claude-default', {
        absences: [{
            subject: { harness: 'claude', subject_id: '' }, reason: 'auth_revoked',
        }],
    }), { label: 'Usage unavailable', exhausted: false, resetsAt: '', tone: 'muted' },
    'an unprofiled subject\'s auth absence is never `<harness>-default`\'s');

    const exactGapBesideUnprofiled = quotaSummary([{
        subject: { harness: 'claude', subject_id: '' }, freshness: 'fresh',
        constraints: [{ used_ratio: 0.5 }],
    }, {
        subject: { harness: 'claude', subject_id: 'claude-default' }, freshness: 'fresh',
        constraints: [{ used_ratio: 0.25 }],
    }], 'claude', 'claude-default', {
        absences: [{
            subject: { harness: 'claude', subject_id: 'claude-default' },
            reason: 'auth_revoked',
        }],
    });
    assert.equal(exactGapBesideUnprofiled.label, '25% used · Usage unavailable · sign-in revoked');
    assert.equal(exactGapBesideUnprofiled.tone, 'muted',
        'the exact auth verdict remains explicit in words without a second warning state');

    assert.equal(quotaSummary([], 'claude', 'pool-4', { absences: [{
        subject: { harness: 'claude', subject_id: 'pool-4' },
        reason: 'refresh_failed', detail: { nested: 'bad' },
    }] }).label, 'Usage refresh failed', 'malformed detail is ignored');
    assert.equal(quotaSummary([], 'claude', 'pool-4', { absences: [{
        subject: { harness: 'claude', subject_id: 'pool-4' },
        reason: { nested: 'bad' }, detail: 'must not survive a malformed reason',
    }] }).label, 'Usage unavailable', 'malformed reason and its detail are ignored');
});

test('a contradictory same-subject absence stays visible and fail-open', () => {
    const summary = quotaSummary([{
        subject: { harness: 'claude', subject_id: 'pool-4' }, freshness: 'fresh',
        constraints: [{ used_ratio: 0.25 }],
    }], 'claude', 'pool-4', { absences: [{
        subject: { harness: 'claude', subject_id: 'pool-4' }, reason: 'auth_revoked',
    }] });
    assert.equal(summary.label, '25% used · Usage unavailable · sign-in revoked');
    assert.equal(summary.tone, 'muted');

    const emptyButFresh = quotaSummary([{
        subject: { harness: 'claude', subject_id: 'pool-4' }, freshness: 'fresh',
        constraints: [],
    }], 'claude', 'pool-4', { absences: [{
        subject: { harness: 'claude', subject_id: 'pool-4' }, reason: 'auth_revoked',
    }] });
    assert.deepEqual(emptyButFresh,
        { label: 'Usage unavailable · sign-in revoked', exhausted: false, resetsAt: '', tone: 'muted' });
});

test('stale quota does not become a current percentage beside its typed gap', () => {
    const summary = quotaSummary([{
        subject: { harness: 'claude', subject_id: 'pool-4' }, freshness: 'stale',
        constraints: [{ used_ratio: 0.65, resets_at: '2099-08-31T00:00:00Z' }],
    }], 'claude', 'pool-4', { absences: [{
        subject: { harness: 'claude', subject_id: 'pool-4' }, reason: 'poll_paced',
        detail: 'next poll is paced',
    }] });
    assert.deepEqual(summary, {
        label: 'Usage check paced · next poll is paced',
        exhausted: false,
        resetsAt: '',
        tone: 'muted',
        quoted: 'next poll is paced',
    });
});

test('a model-scoped window never paints the whole account exhausted — it is a compact note', () => {
    // The daemon schema's own words (@claudexor/schema quota.ts): a non-null
    // applies_to_models is a per-model cap, and "a model-specific cap never
    // cools a different model on the same subject". Painting the whole account
    // "window exhausted" off one is the same class of misreport as the
    // wildcard-subject bug above — a block reported that will not happen.
    const subject = { harness: 'claude', subject_id: 'abstractdl' };
    const mixed = quotaSummary([{
        subject, freshness: 'fresh',
        constraints: [
            { id: 'fable-window', label: 'Fable window', applies_to_models: ['claude-fable-5'],
              used_ratio: 1.0, resets_at: '2099-08-08T00:00:00Z' },
            { applies_to_models: null, used_ratio: 0.4 },
        ],
    }], 'claude', 'abstractdl');
    assert.equal(mixed.exhausted, false);
    // The account bar stays the GLOBAL window's; the spent scope is still said.
    assert.equal(mixed.label, '40% used · Fable window spent');

    // Scoped-only spent (cooldown, no ratio): the note IS the label, no red.
    const scopedOnly = quotaSummary([{
        subject, freshness: 'fresh',
        constraints: [{ id: 'fable-window', label: 'Fable window',
            applies_to_models: ['claude-fable-5'], cooldown_until: '2099-08-08T00:00:00Z', used_ratio: null }],
    }], 'claude', 'abstractdl');
    assert.equal(scopedOnly.exhausted, false);
    assert.equal(scopedOnly.label, 'Fable window spent');

    // A scoped window that is merely busy says nothing at account level.
    assert.deepEqual(quotaSummary([{
        subject, freshness: 'fresh',
        constraints: [{ label: 'Fable window', applies_to_models: ['claude-fable-5'], used_ratio: 0.8 }],
    }], 'claude', 'abstractdl'),
    { label: 'Usage unavailable', exhausted: false, resetsAt: '', tone: 'muted' });

    // A GLOBAL window (applies_to_models null/omitted = every model) keeps the
    // account-level exhausted behavior exactly as before.
    const global = quotaSummary([{
        subject, freshness: 'fresh',
        constraints: [{ applies_to_models: null, used_ratio: 1.0, resets_at: '2099-08-08T00:00:00Z' }],
    }], 'claude', 'abstractdl');
    assert.equal(global.exhausted, true);
    assert.ok(global.label.startsWith('Limit reached'));

    // Without a label, the note falls back to the constraint id, then models.
    assert.equal(quotaSummary([{
        subject, freshness: 'fresh',
        constraints: [{ id: 'fable_5h', applies_to_models: ['claude-fable-5'], used_ratio: 1.0 }],
    }], 'claude', 'abstractdl').label, 'fable_5h availability not proven');
});

// ---------------------------------------------------------------------------
// Add account: pywebview's WKWebView implements no window.prompt (it answers
// null silently), so the flow runs on the in-house input dialog.
// ---------------------------------------------------------------------------

test('Add account never touches window.prompt and asks through the in-house dialog', async () => {
    // REGRESSION guard for the dead desktop button: the module must not call
    // window.prompt at all — under pywebview it is a silent no-op. (The call
    // form, so a comment may still name the hazard.)
    const source = readFileSync(new URL('../modules/harness_accounts.js', import.meta.url), 'utf8');
    assert.ok(!/window\s*\.\s*prompt\s*\(/.test(source));
    assert.ok(source.includes("from './confirm_dialog.js'"));

    // An already-valid name asks exactly once, for TEXT input.
    const calls = [];
    const name = await promptProfileName({ dialogImpl: async (options) => {
        calls.push(options);
        return { confirmed: true, value: 'backup' };
    } });
    assert.equal(name, 'backup');
    assert.equal(calls.length, 1);
    assert.equal(calls[0].input, true);
    // The alphabet is stated up front, so normalization is never a surprise.
    assert.ok(calls[0].body.includes('anything else becomes "-"'));

    // Cancel, and a name that normalizes to nothing, are quiet no-ops.
    assert.equal(await promptProfileName({ dialogImpl: async () => ({ confirmed: false, value: 'x' }) }), '');
    assert.equal(await promptProfileName({ dialogImpl: async () => ({ confirmed: true, value: '   ' }) }), '');
});

test('a name normalization would change is shown back, editable, BEFORE any login starts', async () => {
    // The owner types "Работа": nothing slug-legal survives (engine contract
    // ^[a-z0-9][a-z0-9_-]{0,63}$), and starting a login under a silently
    // rewritten name is exactly the trap the prompt() flow had. The dialog re-opens with the normalized name visible
    // AND editable; only an explicit confirm of a stable name proceeds.
    const rounds = [];
    const answers = [
        { confirmed: true, value: 'Работа' },
        { confirmed: true, value: 'work-2' },
    ];
    const name = await promptProfileName({ dialogImpl: async (options) => {
        rounds.push(options);
        return answers[rounds.length - 1];
    } });
    assert.equal(name, 'work-2');
    assert.equal(rounds.length, 2);
    // Under the engine slug contract (^[a-z0-9][a-z0-9_-]{0,63}$) nothing of
    // "Работа" survives normalization: the dialog re-asks with the contract
    // spelled out instead of offering an illegal all-separator name.
    assert.doesNotMatch(rounds[1].body, /Работа/);
    assert.deepEqual(rounds[1].bodyParams, { raw: 'Работа' });
    assert.equal(rounds[1].initialValue, '');

    // Accepting the shown normalized name as-is also works (one extra round).
    const folds = [];
    const folded = await promptProfileName({ dialogImpl: async (options) => {
        folds.push(options);
        return { confirmed: true, value: folds.length === 1 ? 'Work' : options.initialValue };
    } });
    assert.equal(folded, 'work');
    assert.equal(folds.length, 2);
    assert.equal(folds[1].initialValue, 'work');

    // The normalization itself, pinned to the ENGINE slug contract
    // (^[a-z0-9][a-z0-9_-]{0,63}$): nothing slug-legal survives of "Работа",
    // so it maps to '' and the dialog re-asks instead of offering '------'.
    assert.equal(normalizeProfileName(' Work '), 'work');
    assert.equal(normalizeProfileName('Работа'), '');
    assert.equal(normalizeProfileName('a b/c'), 'a-b-c');
    assert.equal(normalizeProfileName('ok_name-1'), 'ok_name-1');
    assert.equal(normalizeProfileName(''), '');
});

test('the device-code disclosure is read only from the canonical envelope level', () => {
    const envelope = { job: { state: 'waiting_for_input' }, deviceCode: {
        flow: 'chatgptDeviceCode', verificationUrl: 'https://auth.example/device', userCode: 'ABCD-1234',
    } };
    assert.deepEqual(deviceCodeDisclosure(envelope),
        { url: 'https://auth.example/device', code: 'ABCD-1234', flow: 'chatgptDeviceCode' });
    // Mutation guard: the accidental legacy double-wrap is deliberately dead.
    assert.equal(deviceCodeDisclosure({ job: { state: 'running', deviceCode: envelope.deviceCode } }), null);
    assert.equal(deviceCodeDisclosure({ job: { state: 'running' } }), null);
    assert.equal(deviceCodeDisclosure(null), null);
});

test('a URL-ONLY disclosure renders: the flow discriminates, not the code field', () => {
    // Claudexor's SetupDeviceCodeDisclosure (packages/schema/src/setup.ts):
    // `userCode` is EMPTY for the browser-callback (`chatgpt`) and `oauth_url`
    // flows — the latter is the sign-in link a TERMINAL-mode claude/cursor login
    // prints. Requiring both fields matched neither, so a published link showed
    // nothing at all; the login card is the whole point of D30's structural face.
    for (const flow of ['oauth_url', 'chatgpt', 'oauth_url_input']) {
        const envelope = { job: { state: 'waiting_for_input' }, deviceCode: {
            flow, verificationUrl: 'https://claude.ai/oauth/authorize?x=1', userCode: '',
        } };
        assert.deepEqual(deviceCodeDisclosure(envelope),
            { url: 'https://claude.ai/oauth/authorize?x=1', code: '', flow }, flow);
        // …and the card must actually pick the structural face for it.
        assert.equal(loginCardFace({ mode: 'attach', attachCommand: 'cmd', envelope }), 'device', flow);
    }
    // A node carrying neither is still not a disclosure.
    assert.equal(deviceCodeDisclosure({ job: {}, verificationUrl: 'https://a/b' }), null);
});

test('job terminal states are read from the canonical envelope only', () => {
    assert.deepEqual(jobStateSummary({ job: { state: 'succeeded' } }),
        { state: 'succeeded', phase: '', terminal: true, succeeded: true });
    for (const bad of ['failed', 'cancelled', 'timed_out', 'not_supported', 'interrupted_unknown']) {
        const summary = jobStateSummary({ job: { state: bad } });
        assert.equal(summary.terminal, true, bad);
        assert.equal(summary.succeeded, false, bad);
    }
    assert.equal(jobStateSummary({ job: { state: 'waiting_for_input', phase: 'awaiting_user' } }).terminal, false);
    assert.equal(jobStateSummary({ state: 'succeeded' }).terminal, false,
        'the old bare job shape must not regain compatibility');
});

test('the POLLED snapshot ENVELOPE is read, so the login poll can actually terminate', () => {
    // GET /v2/setup/jobs/:id/snapshot answers ControlSetupJobSnapshot —
    // {job, cursor, sequence, deviceCode?}. Every Ouroboros operation now wraps
    // its one bare job the same way, so the controller keeps one reader.
    const envelope = {
        job: { jobId: 'j1', state: 'succeeded', phase: 'completed' },
        cursor: 'c1', sequence: 7,
    };
    assert.deepEqual(jobStateSummary(envelope),
        { state: 'succeeded', phase: 'completed', terminal: true, succeeded: true });
    assert.equal(jobStateSummary({ job: { state: 'failed', phase: 'login' } }).terminal, true);
    assert.equal(jobStateSummary({ job: { state: 'waiting_for_input' } }).terminal, false);
    // An accidental second envelope never passes as canonical.
    assert.equal(jobStateSummary({ job: envelope }).terminal, false);
});

test('account rows consume the REAL schema shape: array of {profile,status,identity} wrappers', () => {
    // The status endpoint nests the daemon body under payload.profiles.
    const rows = accountRows({ profiles: CREDENTIAL_PROFILES_RESPONSE });
    assert.equal(rows.length, 2);  // the migrated default login + one registered profile

    const migrated = rows.find((row) => row.profile_id === 'codex-default');
    assert.equal(migrated.harness, 'codex');  // read from harness_id (snake_case), not harnessId
    // A login detected locally is still only local_store evidence.
    assert.equal(verificationBadge(migrated).label, 'Signed in — not verified live');

    const profile = rows.find((row) => row.profile_id === 'lagoon');
    // Read from the NESTED wrapper.profile.* snake_case fields, not a flat map.
    assert.equal(profile.harness, 'codex');
    assert.equal(profile.profile_id, 'lagoon');
    assert.equal(profile.display_name, 'Lagoon');
    assert.equal(profile.identity.email, 'lagoon@example.com');
    // The vendor-verified status flows straight through from wrapper.status.
    assert.equal(verificationBadge(profile).tone, 'ok');
    assert.equal(verificationBadge(profile).label, 'Login verified');
});

test('the invented flat camelCase shape yields NOTHING (guards against the regression)', () => {
    // The exact shape an earlier draft consumed — a flat map with camelCase
    // keys and harnessAccounts-as-object. The real schema never emits it, so
    // reading it must produce zero rows, not silently-empty harness fields.
    const rows = accountRows({ profiles: {
        harnessAccounts: { codex: { native_login_detected: true } },
        profiles: [{ harnessId: 'codex', profileId: 'backup' }],
    } });
    assert.equal(rows.length, 0);
});

test('DTO end-to-end: EMPTY and MULTI-ACCOUNT schema-parsed bodies', () => {
    // Both fixtures came through Claudexor's own Zod schema. Empty body:
    // zero rows, no invented natives, no crash.
    assert.deepEqual(accountRows({ profiles: { profiles: [], harnessAccounts: [] } }), []);
    assert.deepEqual(accountRows({ profiles: {} }), []);
    assert.deepEqual(accountRows({}), []);

    const MULTI = JSON.parse(readFileSync(
        fileURLToPath(new URL('./fixtures/credential_profiles_multi.json', import.meta.url)),
        'utf-8',
    ));
    const rows = accountRows({ profiles: MULTI });
    // The 3 named profiles; its 2 pre-unified native rows are never projected (#244).
    assert.deepEqual(rows.map((r) => `${r.kind}:${r.harness}:${r.profile_id}`),
        ['profile:codex:lagoon', 'profile:codex:backup', 'profile:claude:main']);
    // Mixed verification renders each truth on its own row.
    const byId = Object.fromEntries(rows.map((r) => [r.profile_id, verificationBadge(r)]));
    assert.equal(byId.lagoon.tone, 'ok');                       // vendor-verified
    assert.equal(byId.backup.label, 'Signed in — not verified live');
    assert.equal(byId.main.tone, 'error');                      // vendor said failed
});

test('the attach command is DEMOTED: never a card face, only a due fallback', () => {
    // The owner rejected terminal-first login ("Via your terminal" buttons and
    // an attach-command card body). A job with a command but nothing
    // structured renders the WAITING face; the command surfaces only through
    // attachFallbackDue as a collapsed Advanced affordance.
    const attachOnly = { attachCommand: 'CLAUDEXOR_CONFIG_DIR=/d claudexor setup attach j1', startedAtMs: 1000, envelope: { job: { state: 'waiting_for_input' } } };
    assert.equal(loginCardFace(attachOnly), 'progress');
    // The SAME job once the engine surfaces a structured OAuth disclosure:
    // the structural card wins — no terminal needed.
    assert.equal(loginCardFace({ ...attachOnly, envelope: {
        job: { state: 'waiting_for_input' },
        deviceCode: { flow: 'chatgptDeviceCode', verificationUrl: 'https://a/b', userCode: 'XY-12' },
    } }), 'device');
    // Errors outrank everything; nothing at all = progress; no job = none.
    assert.equal(loginCardFace({ error: 'nope', attachCommand: 'cmd', envelope: { job: {} } }), 'error');
    assert.equal(loginCardFace({ envelope: { job: { state: 'running' } } }), 'progress');
    assert.equal(loginCardFace(null), 'none');
});

test('card shape 2 keys on the disclosure FLOW string — the typed enum decides, no harness branching', () => {
    // The engine's 3.3.7 FINAL contract: `oauth_url_input` is the disclosure
    // flow for a job that also accepts a pasted code (claude's
    // manual-callback path); `oauth_url`/`chatgpt` stay link-only. The enum
    // decides for ANY harness — no boolean sidecar, no name fallback.
    const withInput = { job: { state: 'waiting_for_input' }, deviceCode: {
        flow: 'oauth_url_input', verificationUrl: 'https://platform.claude.com/oauth/authorize?x=1', userCode: '' } };
    assert.equal(loginInputSupport(withInput), true);
    // A URL-only disclosure: shape 1, no input — even when the harness that
    // produced it happens to be claude (the flow is the truth, not the name).
    for (const flow of ['oauth_url', 'chatgpt', 'chatgptDeviceCode']) {
        const envelope = { job: { state: 'waiting_for_input' }, deviceCode: {
            flow, verificationUrl: 'https://cursor.com/loginDeepControl?x=1', userCode: '' } };
        assert.equal(loginInputSupport(envelope), false, flow);
    }
    // No disclosure at all: no input field.
    assert.equal(loginInputSupport({ job: { state: 'running' } }), false);
    assert.equal(loginInputSupport(null), false);
});

test('the verdict never contradicts the state, and never fails off a verification-race read', () => {
    // The owner's live finding: a codex login SUCCEEDED while the card said
    // "Login failed · completed" — the engine's post-login probe read the
    // auth store codex clears at login start. Verification-flavored failures
    // are 'recheck' (judged by live account status), not final failures.
    assert.equal(loginVerdict({ job: { state: 'running', phase: 'awaiting_user' } }).kind, 'pending');
    assert.equal(loginVerdict({ job: { state: 'succeeded', phase: 'completed' } }).kind, 'success');
    for (const reason of ['capability_verification_failed', 'auth_not_ready']) {
        const verdict = loginVerdict({ job: { state: 'failed', phase: 'completed', outcome: { reason } } });
        assert.equal(verdict.kind, 'recheck', reason);
        assert.equal(verdict.reason, reason);
    }
    // A failure with NO typed reason is also unproven — recheck.
    assert.equal(loginVerdict({ job: { state: 'failed', phase: 'completed' } }).kind, 'recheck');
    // Genuine failures stay final, with their typed reason carried.
    const launch = loginVerdict({ job: { state: 'failed', outcome: { reason: 'launch_failed' } } });
    assert.deepEqual(launch, { kind: 'failure', reason: 'launch_failed' });
    assert.equal(loginVerdict({ job: { state: 'timed_out', outcome: { reason: 'timed_out' } } }).kind, 'failure');
    assert.equal(loginVerdict({ job: { state: 'cancelled', outcome: { reason: 'cancelled_by_user' } } }).kind, 'failure');
    const termination = { state: 'interrupted_unknown',
        outcome: { reason: 'termination_unconfirmed' } };
    assert.equal(loginVerdict({ job: termination }).kind, 'recovery');
    assert.equal(loginVerdict({ job: { ...termination,
        terminationReconciliation: { status: 'empty' } } }).kind, 'reconciled');
    // Wording: a real failure names its reason in words, no enum glue.
    assert.equal(failureText('launch_failed'), 'Sign-in failed — launch failed.');
});

test('the live state line renders plain words and NOTHING on a terminal job', () => {
    // "Login failed · completed" is structurally impossible: terminal jobs
    // render a verdict, and this line answers '' for them.
    assert.equal(loginStatusLine({ job: { state: 'failed', phase: 'completed' } }), '');
    assert.equal(loginStatusLine({ job: { state: 'succeeded', phase: 'completed' } }), '');
    assert.equal(loginStatusLine({ job: { state: 'queued', phase: 'preparing' } }), 'Starting the sign-in…');
    assert.equal(loginStatusLine({ job: { state: 'waiting_for_input', phase: 'launching' } }), 'Waiting for the sign-in link…');
    assert.equal(loginStatusLine({ job: { state: 'running', phase: 'verifying' } }), 'Checking the sign-in…');
    const disclosed = { job: { state: 'waiting_for_input', phase: 'awaiting_user' },
        deviceCode: { flow: 'oauth_url', verificationUrl: 'https://a/b', userCode: '' } };
    assert.equal(loginStatusLine(disclosed), 'Waiting for you to finish signing in in the browser…');
});

test('accountLoginOutcome reads the exact harness+profile row from live status', () => {
    const payload = { profiles: {
        harnessAccounts: [{ harness_id: 'claude', native_login_detected: true, identity: {} }],
        profiles: [
            { profile: { harness_id: 'codex', profile_id: 'codex-default' },
              status: { verification: 'passed', verification_source: 'local_store' }, identity: {} },
            { profile: { harness_id: 'codex', profile_id: 'lagoon' },
              status: { verification: 'passed', verification_source: 'vendor' }, identity: {} },
        ],
    } };
    // A migrated default login is its own named row, confirmed by the daemon's
    // local-store verdict — the same evidence the row badge renders.
    assert.equal(accountLoginOutcome(payload, 'codex', 'codex-default'), 'passed');
    // No empty-id row exists, whatever an old client's carrier says.
    assert.equal(accountLoginOutcome(payload, 'codex', ''), '');
    assert.equal(accountLoginOutcome(payload, 'claude', ''), '');
    // A named profile is judged by ITS row, never a sibling.
    assert.equal(accountLoginOutcome(payload, 'codex', 'lagoon'), 'passed');
    assert.equal(accountLoginOutcome(payload, 'codex', 'other'), '');
    assert.equal(accountLoginOutcome({}, 'codex', ''), '');
});

function fakeResponse(status, body) {
    return { ok: status >= 200 && status < 300, status, json: async () => body };
}

test('submitLoginInput posts the code once and types the 404 capability gap (mock fetch)', async () => {
    const calls = [];
    const ok = await submitLoginInput('j 1', 'ABCD-1234', { fetchImpl: async (url, init) => {
        calls.push({ url, init });
        return fakeResponse(200, { ok: true, job: {} });
    } });
    assert.deepEqual(ok, { ok: true, degraded: false, conflict: '', error: '' });
    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, '/api/claudexor/login/j%201/input');
    assert.equal(calls[0].init.method, 'POST');
    assert.deepEqual(JSON.parse(calls[0].init.body), { value: 'ABCD-1234' });

    // DEGRADED-ENGINE PATH: the gateway's typed 404 (input_not_supported —
    // the engine predates the route or reaped the job) is `degraded`, so the
    // card falls back to Advanced instead of dead-ending on a raw error.
    const degraded = await submitLoginInput('j1', 'X', {
        fetchImpl: async () => fakeResponse(404, { error: 'input route not available', code: 'input_not_supported' }),
    });
    assert.equal(degraded.ok, false);
    assert.equal(degraded.degraded, true);
    // Any other failure is an ordinary error, NOT a capability degrade.
    const busy = await submitLoginInput('j1', 'X', { fetchImpl: async () => fakeResponse(503, { error: 'daemon down' }) });
    assert.deepEqual(busy, { ok: false, degraded: false, conflict: '', error: 'daemon down' });
    const dead = await submitLoginInput('j1', 'X', { fetchImpl: async () => { throw new Error('network gone'); } });
    assert.equal(dead.degraded, false);
    assert.ok(dead.error.includes('network gone'));
});

test('a 409 input conflict carries the engine code: the callback already completed', async () => {
    // Typed by the engine (final contract): setup_input_not_applicable means
    // the flow moved past the code step — e.g. claude's localhost callback
    // completed on its own. An ANSWER, not an error: the card shows a quiet
    // "no code needed" note and lets the job poll land the verdict.
    const result = await submitLoginInput('j1', 'ABCD', {
        fetchImpl: async () => fakeResponse(409, {
            error: 'input is not applicable to this flow/phase',
            code: 'setup_input_not_applicable',
        }),
    });
    assert.deepEqual(result, {
        ok: false, degraded: false, conflict: 'setup_input_not_applicable',
        error: 'input is not applicable to this flow/phase',
    });
});

test('a 409 repeat is typed too: the server is authoritative over the double-submit guard', async () => {
    // setup_input_already_submitted: our busy/sent guard prevents UI repeats,
    // but the server owns the truth (e.g. a second tab already sent a code).
    // The card treats it as already-sent, never as a failure.
    const result = await submitLoginInput('j1', 'ABCD', {
        fetchImpl: async () => fakeResponse(409, {
            error: 'a code was already submitted for this job',
            code: 'setup_input_already_submitted',
        }),
    });
    assert.equal(result.conflict, 'setup_input_already_submitted');
    assert.equal(result.degraded, false);
    assert.equal(result.ok, false);
    // A 409 with no code still classifies as a conflict, never a raw error.
    const untyped = await submitLoginInput('j1', 'ABCD', {
        fetchImpl: async () => fakeResponse(409, { error: 'conflict' }),
    });
    assert.equal(untyped.conflict, 'conflict');
});

test('confirmLoginLive re-polls live account status briefly instead of trusting one stale read', async () => {
    // First poll: the account still looks logged out (the stale window).
    // Second poll: the login shows up — confirmed, loop ends early.
    const row = (verification) => ({ profiles: { profiles: [{ profile: { harness_id: 'codex', profile_id: 'codex-default' },
        status: { verification } }] } });
    const cold = row('not_run');
    const warm = row('passed');
    let polls = 0;
    const slept = [];
    const confirmed = await confirmLoginLive('codex', 'codex-default', {
        readStatus: async () => (++polls >= 2 ? warm : cold),
        attempts: 4, delayMs: 7, sleepImpl: async (ms) => { slept.push(ms); },
    });
    assert.equal(confirmed.confirmed, true);
    assert.equal(polls, 2);
    assert.deepEqual(slept, [7]);   // no sleep before the first poll
    assert.deepEqual(confirmed.payload, warm);

    // Still cold after every attempt: unconfirmed, with the last payload so
    // the caller can render the rows it actually saw.
    let coldPolls = 0;
    const unconfirmed = await confirmLoginLive('codex', 'codex-default', {
        readStatus: async () => { coldPolls += 1; return cold; },
        attempts: 3, delayMs: 1, sleepImpl: async () => {},
    });
    assert.equal(unconfirmed.confirmed, false);
    assert.equal(coldPolls, 3);   // bounded — it does not poll forever
    assert.deepEqual(unconfirmed.payload, cold);

    // A card closed mid-check aborts without a verdict.
    const stale = await confirmLoginLive('codex', 'codex-default', {
        readStatus: async () => cold,
        attempts: 3, delayMs: 1, sleepImpl: async () => {}, isStale: () => true,
    });
    assert.equal(stale.stale, true);
});

// Claudexor #793, synthetic: Google refuses a signed-in Antigravity account where the engine runs, typed on the
// account's own status (the reason the gateway asks for); an expired login beside it still needs its owner.
const agyStatus = (id, over = {}) => ({ profile_id: id, harness_id: 'agy', availability: 'available', verification: 'failed',
    verification_source: 'vendor', verification_reason: 'unsupported_location', detail: LOCATION_REFUSAL_SENTENCE,
    last_verified_at: null, ...over });
const agyPayload = (statuses, { absences = [{ subject: { harness: 'agy', credential_route: 'vendor_native', subject_id: 'abroad' },
    reason: 'refresh_failed', detail: LOCATION_REFUSAL_SENTENCE }] } = {}) => ({
    daemon: { state: 'running', engine_version: '3.8.0', runtime: {} }, harnesses: [{ id: 'agy' }], quota: [],
    reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' }, quota_absences: absences,
    profiles: { profiles: statuses.map((status) => ({ profile: { harness_id: 'agy', profile_id: status.profile_id,
        display_name: status.profile_id, enabled: true }, status })) },
});

test('Google\'s refusal where an account runs is said on its row, warns without asking for a sign-in (#793)', () => {
    const payload = agyPayload([agyStatus('abroad'),
        agyStatus('expired', { availability: 'unavailable', verification_reason: undefined, detail: 'Session expired.' })]);
    const [abroad, expired] = accountRows(payload);
    assert.deepEqual(verificationBadge(abroad), { tone: 'warn', label: 'Signed in · Unavailable in this location' });
    assert.deepEqual(verificationBadge(abroad, { known: false }),
        { tone: 'muted', label: 'Signed in · Unavailable in this location — last known' });
    assert.equal(verificationBadge(expired).tone, 'error', 'an expired login still asks for sign-in');
    assert.deepEqual([needsSignIn(abroad), needsSignIn(expired)], [false, true]);
    // Google's words once, whole, on the meta line: the failed limits read quoting them keeps its label alone there,
    // while the read's own summary keeps its detail.
    assert.equal(accountMetaLine(abroad, payload), `${LOCATION_REFUSAL_SENTENCE} · Usage refresh failed`);
    assert.equal(quotaSummary([], 'agy', 'abroad', { absences: payload.quota_absences }).label,
        `Usage refresh failed · ${LOCATION_REFUSAL_SENTENCE}`);
    // Counted signed in, it warns: never "need attention", and an expired neighbour still does.
    assert.deepEqual(familyStatus([abroad]), { tone: 'warn', label: 'Signed in · 1 unavailable in this location' });
    assert.deepEqual(familyStatus([abroad], { accountsRead: READ_FAILED }),
        { tone: 'muted', label: 'Signed in · 1 unavailable in this location — last known' });
    assert.deepEqual(familyStatus([abroad, expired]), { tone: 'error', label: '1 of 2 need attention' });
    assert.deepEqual(familyStatus([{ ...abroad, enabled: false }]), { tone: 'muted', label: 'Signed in · all disabled' });
    // Dated when Google was asked: the same warning, its time a check of the refusal, never a verified login.
    const [dated] = accountRows(agyPayload([agyStatus('abroad', { last_verified_at: new Date(Date.now() - 3_600_000).toISOString() })]));
    assert.deepEqual(verificationBadge(dated), verificationBadge(abroad));
    const facts = accountMetaParts(dated, payload).map((part) => part.text);
    assert.equal(facts[0], LOCATION_REFUSAL_SENTENCE);
    assert.match(facts.at(-1), /^checked /);
    assert.doesNotMatch(facts.join(' · '), /verified/i);
    // No Sign in, Check status or repair for it, live or last known; its switch, More and Remove and the family's Add
    // stay, the expired row keeps its Sign in, and the refused row takes no sign-in tint.
    for (const accountsRead of [READ_OK, READ_FAILED]) {
        const html = harnessFamilyMarkup({ harness: 'agy', label: 'Antigravity', rows: [abroad, expired],
            status: familyStatus([abroad, expired], { accountsRead }) }, payload, { accountsRead });
        const rowOf = (id) => html.split('<div class="ui-row harness-account-row').find((chunk) => chunk.includes(`data-profile="${id}"`)) || '';
        assert.doesNotMatch(rowOf('abroad'), /data-harness-login/, accountsRead);
        assert.match(rowOf('expired'), /data-harness-login/, accountsRead);
        for (const control of ['data-harness-toggle', 'data-resources', 'data-harness-remove']) assert.match(rowOf('abroad'), new RegExp(control));
        assert.match(html, /data-family-add/);
        assert.doesNotMatch(html.match(/<div class="ui-row harness-account-row[^>]*data-profile="abroad"[^>]*>/)[0], /data-tone/);
    }
    // Google's sentence is a statement on lines of its own above the facts: where they wrap, no separator trails it.
    const meta = harnessFamilyMarkup({ harness: 'agy', label: 'Antigravity', rows: [abroad], status: familyStatus([abroad]) },
        payload).match(/<div class="harness-account-meta muted">([\s\S]*?)<\/div>/)[1];
    assert.deepEqual([...meta.matchAll(/<span class="meta-fact"([^>]*)>([^<]*)<\/span>/g)]
        .map(([, attrs, text]) => [text, attrs.includes('data-statement')]),
    [[LOCATION_REFUSAL_SENTENCE, true], ['Usage refresh failed', false]]);
});

test('accountRowFacts drops a matching refresh_failed refusal quote in quota.label while keeping gap, unequal detail, and measurements (#793)', () => {
    const now = Date.now();
    const abroad = accountRows(agyPayload([agyStatus('abroad')]))[0];
    // Exact match on refresh_failed: badge carries the refusal; quota.label drops only the verbatim repeat.
    const exact = accountRowFacts(abroad, agyPayload([agyStatus('abroad')]), { nowMs: now });
    assert.equal(exact.badge.label, 'Signed in · Unavailable in this location');
    assert.equal(exact.quota.label, 'Usage refresh failed');
    // Other absence reasons and untyped rows (e.g. legacy payload without location_refusal) keep their detail untouched.
    const rateLimited = accountRowFacts(abroad, agyPayload([agyStatus('abroad')], {
        absences: [{ subject: { harness: 'agy', subject_id: 'abroad' }, reason: 'rate_limited', detail: LOCATION_REFUSAL_SENTENCE }],
    }), { nowMs: now });
    assert.equal(rateLimited.quota.label, `Usage check rate-limited · ${LOCATION_REFUSAL_SENTENCE}`);
    const untyped = accountRows(agyPayload([agyStatus('abroad', { verification_reason: undefined })]))[0];
    assert.equal(accountRowFacts(untyped, agyPayload([agyStatus('abroad', { verification_reason: undefined })]),
        { nowMs: now }).quota.label, `Usage refresh failed · ${LOCATION_REFUSAL_SENTENCE}`);
    // Unequal refresh_failed detail stays in quota.label.
    const unequal = accountRowFacts(abroad, agyPayload([agyStatus('abroad')], {
        absences: [{ subject: { harness: 'agy', subject_id: 'abroad' }, reason: 'refresh_failed', detail: 'Quota probe timed out.' }],
    }), { nowMs: now });
    assert.equal(unequal.quota.label, 'Usage refresh failed · Quota probe timed out.');
    // Independent fresh measurements stay intact beside the deduplicated refresh_failed gap.
    const measuredPayload = {
        ...agyPayload([agyStatus('abroad')]),
        quota: [{
            subject: { harness: 'agy', subject_id: 'abroad' },
            freshness: 'fresh',
            constraints: [{ used_ratio: 0.4, resets_at: new Date(now + 2 * 3_600_000).toISOString() }],
        }],
    };
    const measured = accountRowFacts(abroad, measuredPayload, { nowMs: now });
    assert.equal(measured.quota.label, '40% used · resets in 2h · Usage refresh failed');
    assert.equal(measured.quota.exhausted, false);
});

test('a usage check\'s sign-in rejection asked before Google\'s refusal is no sign-in claim on the row; a later one stands (#793)', () => {
    // Claudexor #793's race (agy-quota-account-card.test.ts), synthetic: the usage check asked at 10:00:00 is rejected
    // for the sign-in, the card's own question at 10:00:01 is refused where the engine runs, and that rejection arrives
    // last. The engine dates the gap by its question and keeps the refusal, the newer answer about the same sign-in.
    const nowMs = Date.parse('2026-12-01T10:05:00.000Z');
    const read = (asked, at) => {
        const payload = agyPayload([agyStatus('abroad', { last_verified_at: asked })], { absences: [{ reason: 'auth_revoked',
            subject: { harness: 'agy', credential_route: 'vendor_native', subject_id: 'abroad' },
            detail: 'authentication required. Run agy to log in', observed_at: at }] });
        const [row] = accountRows(payload);
        return { quota: accountRowFacts(row, payload, { nowMs }).quota.label, meta: accountMetaLine(row, payload, { nowMs }) };
    };
    const earlier = read('2026-12-01T10:00:01.000Z', '2026-12-01T10:00:00.000Z');
    assert.equal(earlier.quota, 'Usage unavailable');
    assert.doesNotMatch(earlier.meta, /revoked|authentication required/);
    // Asked after the refusal, at the same instant, or beside a refusal with no date: said as the engine said it.
    for (const [asked, at] of [['2026-12-01T10:00:01.000Z', '2026-12-01T10:00:02.000Z'],
        ['2026-12-01T10:00:01.000Z', '2026-12-01T10:00:01.000Z'], [null, '2026-12-01T10:00:00.000Z']]) {
        assert.equal(read(asked, at).quota, 'Usage unavailable · sign-in revoked · authentication required. Run agy to log in', `${asked} / ${at}`);
    }
});

test('the sign-in re-check names Google\'s refusal of the addressed account as its own outcome (#793)', async () => {
    const quick = { attempts: 3, delayMs: 1, sleepImpl: async () => {} };
    const refused = agyPayload([agyStatus('abroad')]);
    let polls = 0;
    const check = await confirmLoginLive('agy', 'abroad', { ...quick, readStatus: async () => { polls += 1; return refused; } });
    assert.deepEqual([check.confirmed, check.outcome, polls], [false, 'refused', 1], 'the refusal answers at once');
    // Another account's refusal, or an engine that sends no reason, decides nothing: the window runs out unconfirmed.
    const legacy = agyPayload([agyStatus('abroad', { verification_reason: undefined })]);
    for (const [address, payload] of [['home', refused], ['abroad', legacy]]) {
        const unknown = await confirmLoginLive('agy', address, { ...quick, readStatus: async () => payload });
        assert.deepEqual([unknown.confirmed, unknown.outcome], [false, ''], address);
    }
});

test('the re-check reads only a roster begun after the job was seen settled, never a held or older one (#793)', async () => {
    // A pre-login "passed" held by the store, its read stamped ok and answered 200, is no evidence of this sign-in.
    const passed = agyPayload([agyStatus('abroad', { verification: 'passed', verification_reason: undefined })]);
    const asked = [];
    let fresh = false;
    const store = { accountsKnown: true, snapshot: passed, refresh: async (options) => { asked.push(options); },
        newer: (name, stamp) => fresh && name === 'accounts' && stamp === 7 };
    const quick = { attempts: 2, delayMs: 1, sleepImpl: async () => {}, store, since: 7 };
    const held = await confirmLoginLive('agy', 'abroad', quick);
    assert.deepEqual([held.confirmed, held.outcome, held.payload], [false, '', null]);
    assert.deepEqual(asked, [{ afterCurrent: true }, { afterCurrent: true }], 'each attempt asks for a read after the current one');
    fresh = true;
    assert.equal((await confirmLoginLive('agy', 'abroad', quick)).outcome, 'passed');
});

test('the Advanced fallback is due on a disclosure that never comes, or an engine that predates the modes', () => {
    const base = { attachCommand: 'CLAUDEXOR_CONFIG_DIR=/d claudexor setup attach j1', startedAtMs: 100000, engineDegraded: false, envelope: { job: { state: 'waiting_for_input' } } };
    // Inside the grace window: not due — the card just says it is waiting.
    assert.equal(attachFallbackDue(base, 100000 + ATTACH_FALLBACK_MS - 1), false);
    // Window elapsed with no disclosure: due.
    assert.equal(attachFallbackDue(base, 100000 + ATTACH_FALLBACK_MS), true);
    // An engine the create answer flagged as pre-disclosure: due immediately.
    assert.equal(attachFallbackDue({ ...base, engineDegraded: true }, 100001), true);
    // A rendered disclosure keeps the fallback hidden (link-first, always)…
    const disclosed = { ...base, envelope: { job: { state: 'waiting_for_input' }, deviceCode: {
        flow: 'oauth_url', verificationUrl: 'https://a/b', userCode: '' } } };
    assert.equal(attachFallbackDue(disclosed, 100000 + ATTACH_FALLBACK_MS * 2), false);
    // …unless the engine is degraded (the input route 404'd mid-flow).
    assert.equal(attachFallbackDue({ ...disclosed, engineDegraded: true }, 100001), true);
    // No command = nothing to fall back to (the daemon-hosted codex flow).
    assert.equal(attachFallbackDue({ ...base, attachCommand: '' }, 100000 + ATTACH_FALLBACK_MS * 2), false);
    assert.equal(attachFallbackDue(null, 999999), false);
});

// ---------------------------------------------------------------------------
// Card rendering: the sign-in link is a PRIMARY click target, the verdict owns
// the card once it lands, and a re-check that ran out is not a failure.
// ---------------------------------------------------------------------------

function cardWithUrl(url, extra = {}) {
    return {
        harness: 'claude', profile: '', jobId: 'j1', attachCommand: '', startedAtMs: 0,
        envelope: { job: { state: 'waiting_for_input', phase: 'awaiting_user' },
            deviceCode: { flow: 'oauth_url', verificationUrl: url, userCode: '' } },
        ...extra,
    };
}

test('the disclosed sign-in URL is rendered only for http/https, through the house helper', () => {
    // The link is the card's primary action now — one click, engine-supplied
    // text. utils.safeExternalHrefAttr is the single house gate for that
    // (http/https only, escaped by the helper), and everything else must
    // render NO clickable link rather than a scheme the browser will execute.
    const safe = loginCardHtml(cardWithUrl('https://platform.claude.com/oauth/authorize?x=1&y=2'), 0);
    assert.ok(safe.includes('href="https://platform.claude.com/oauth/authorize?x=1&amp;y=2"'));
    assert.ok(safe.includes('data-open-signin'));
    assert.ok(loginCardHtml(cardWithUrl('http://127.0.0.1:1455/callback'), 0).includes('data-open-signin'));

    for (const hostile of [
        'javascript:alert(document.cookie)',
        'JavaScript:alert(1)',
        'data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==',
        'vbscript:msgbox(1)',
        'file:///etc/passwd',
        'not a url at all',
        '//evil.example/oauth',
    ]) {
        const html = loginCardHtml(cardWithUrl(hostile), 0);
        assert.ok(!html.includes('data-open-signin'), hostile);
        assert.ok(!html.includes('href='), hostile);
        assert.ok(html.includes('data-unsafe-signin-link'), hostile);
        // …and the raw scheme never reaches the DOM as an attribute value.
        assert.ok(!html.includes(hostile), hostile);
    }
});

test('a settled verdict silences the live status line, so the card never says both', () => {
    // The owner hit a card reading "Waiting for the sign-in link…" beside a
    // verdict: an overlapping poll tick applied a snapshot captured before the
    // job settled. Two guards, and this is the rendering half.
    const pending = cardWithUrl('https://a.example/b');
    assert.ok(loginCardHtml(pending, 0).includes('data-login-state'));

    const settled = { ...pending, verdict: { kind: 'success', reason: '' } };
    const html = loginCardHtml(settled, 0);
    assert.ok(!html.includes('data-login-state'));
    assert.ok(html.includes('Signed in.'));
    // Same while the live re-check is deciding.
    assert.ok(!loginCardHtml({ ...pending, confirming: true }, 0).includes('data-login-state'));
});

test('an exhausted re-check says the sign-in is UNCONFIRMED, never that it failed', () => {
    // The row it waits for routinely lands a tick after the bounded re-poll
    // gives up, so a hard "Sign-in failed" there is a lie about a login that
    // may have succeeded. A genuine typed failure keeps its own wording.
    const unconfirmed = loginCardHtml(cardWithUrl('https://a.example/b', {
        verdict: { kind: 'unconfirmed', reason: 'auth_not_ready' } }), 0);
    assert.ok(unconfirmed.includes(UNCONFIRMED_TEXT));
    assert.ok(!unconfirmed.includes('Sign-in failed'));
    assert.ok(UNCONFIRMED_TEXT.includes('Refresh'));

    const failed = loginCardHtml(cardWithUrl('https://a.example/b', {
        verdict: { kind: 'failure', reason: 'launch_failed' } }), 0);
    assert.ok(failed.includes(failureText('launch_failed')));
    assert.ok(!failed.includes(UNCONFIRMED_TEXT));
});

test("a settled non-success verdict carries the engine's own explanation", () => {
    // The masking bug the owner hit: a codex login ended `auth_not_ready` and
    // the card showed only the fixed UNCONFIRMED_TEXT ("check the account row
    // above"), which reads as "wait a moment" — while the daemon had already
    // settled it terminally and said why. That sentence was in the snapshot
    // the card was holding and reached no reader; the two verdict texts are
    // fixed constants, so nothing else could ever carry it.
    const message = 'codex native session was not ready before the verification'
        + ' deadline: native Codex session is not logged in';
    // The canonical envelope carries the bare job exactly once.
    const nested = cardWithUrl('https://a.example/b', {
        envelope: { job: { state: 'failed', phase: 'completed', message } },
        verdict: { kind: 'unconfirmed', reason: 'auth_not_ready' },
    });
    const unconfirmed = loginCardHtml(nested, 0);
    assert.ok(unconfirmed.includes('data-login-detail'));
    assert.ok(unconfirmed.includes(message));
    // The verdict wording itself is unchanged — this is additive.
    assert.ok(unconfirmed.includes(UNCONFIRMED_TEXT));

    // A typed failure gets it too: its reason is a category, not a sentence.
    assert.ok(loginCardHtml({ ...nested, verdict: { kind: 'failure', reason: 'launch_failed' } }, 0)
        .includes('data-login-detail'));

    // Never beside "Signed in." (a stale message must not contradict success),
    // and never while the job is unsettled (the status line owns the card).
    assert.ok(!loginCardHtml({ ...nested, verdict: { kind: 'success', reason: '' } }, 0)
        .includes('data-login-detail'));
    assert.ok(!loginCardHtml({ ...nested, verdict: null }, 0).includes('data-login-detail'));
    assert.ok(!loginCardHtml({ ...nested, confirming: true, verdict: null }, 0)
        .includes('data-login-detail'));

    // Engine-supplied text is escaped like every other disclosure on this card.
    const hostile = loginCardHtml(cardWithUrl('https://a.example/b', {
        envelope: { job: { state: 'failed', message: '<img src=x onerror=alert(1)>' } },
        verdict: { kind: 'unconfirmed', reason: 'auth_not_ready' },
    }), 0);
    assert.ok(!hostile.includes('<img'));
    assert.ok(hostile.includes('&lt;img'));

    // jobDetail itself: both levels, trimmed, and total over junk.
    assert.equal(jobDetail({ job: { message: '  hi  ' } }), 'hi');
    assert.equal(jobDetail({ job: { message: 'deep' } }), 'deep');
    assert.equal(jobDetail({ message: 'legacy' }), '', 'the old bare shape is rejected');
    assert.equal(jobDetail({ job: { message: 42 } }), '');
    assert.equal(jobDetail({ job: {} }), '');
    assert.equal(jobDetail(null), '');
});

test("the engine explanation reaches the card only through the canonical envelope", () => {
    const message = 'native Codex session is not logged in';
    const levels = {
        canonical: { job: { state: 'failed', phase: 'completed', message } },
        accidental_double_wrap: { job: { job: { state: 'failed', phase: 'completed', message } } },
    };
    for (const [label, envelope] of Object.entries(levels)) {
        const html = loginCardHtml(cardWithUrl('https://a.example/b', {
            envelope, verdict: { kind: 'unconfirmed', reason: 'auth_not_ready' },
        }), 0);
        assert.equal(html.includes(message), label === 'canonical', label);
    }
    assert.equal(jobDetail({ message: 'outer', job: { message: 'inner' } }), 'inner');
});

test("the engine explanation is escaped in full and never truncated", () => {
    // Untrusted external text on an owner-facing surface, so two separate
    // properties. ESCAPING: the existing suite asserts `<img …>` only, while the
    // house helper escapes six characters — an unescaped `&` or quote is the same
    // class of defect one character over, and this line sits inside an element
    // whose attributes are built by the same interpolation.
    const hostile = `Tom & Jerry's "quoted" <b>bold</b> \`tick\``;
    const html = loginCardHtml(cardWithUrl('https://a.example/b', {
        envelope: { job: { state: 'failed', message: hostile } },
        verdict: { kind: 'failure', reason: 'launch_failed' },
    }), 0);
    for (const raw of ['&', '<', '>', '"', "'", '`']) {
        // Each hostile character reaches the DOM only in escaped form: the raw
        // one may still appear as HTML the card itself wrote (its own tags), so
        // the assertion is on the escaped entity being present…
        assert.ok(html.includes({
            '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;', '`': '&#96;',
        }[raw]), raw);
    }
    // …and on no fragment of the payload surviving as live markup.
    assert.ok(!html.includes('<b>bold</b>'));
    assert.ok(html.includes('&lt;b&gt;bold&lt;/b&gt;'));

    // NO TRUNCATION (BIBLE P1): this is the only place a settled login says WHY,
    // so a long engine sentence must arrive whole. The daemon's real ones already
    // chain a cause onto a summary; nothing bounds their length.
    const long = `${'the daemon explained at length: '.repeat(80)}end.`;
    const longHtml = loginCardHtml(cardWithUrl('https://a.example/b', {
        envelope: { job: { state: 'failed', message: long } },
        verdict: { kind: 'unconfirmed', reason: 'auth_not_ready' },
    }), 0);
    assert.ok(longHtml.includes(long));
    assert.ok(!longHtml.includes('…]'));   // no omission marker of any house shape
});

test('a settled failure with NO engine sentence renders the verdict alone', () => {
    // The absence path, in the render surface rather than only on jobDetail():
    // most settled jobs carry no `message` at all, so the common case must add
    // no empty element and — the specific hazard of interpolating an optional
    // field — no stringified `undefined`/`null` where a sentence would go.
    for (const envelope of [
        { job: { state: 'failed', phase: 'completed' } },          // absent
        { job: { state: 'failed', message: '' } },                 // empty
        { job: { state: 'failed', message: '   ' } },              // whitespace
        { job: { state: 'failed', message: null } },               // explicit null
    ]) {
        const html = loginCardHtml(cardWithUrl('https://a.example/b', {
            envelope, verdict: { kind: 'unconfirmed', reason: 'auth_not_ready' },
        }), 0);
        assert.ok(!html.includes('data-login-detail'), JSON.stringify(envelope));
        assert.ok(!html.includes('undefined'), JSON.stringify(envelope));
        assert.ok(!html.includes('null'), JSON.stringify(envelope));
        // The verdict itself is untouched by the missing detail.
        assert.ok(html.includes(UNCONFIRMED_TEXT), JSON.stringify(envelope));
    }
});

test('the verify-race incident, composed end to end: recheck runs out and the card still says why', async () => {
    // The owner's actual incident shape. Its three steps are each asserted
    // above in isolation, which is exactly how the defect survived: every part
    // worked and the composition still rendered only a fixed constant. This
    // walks the same steps the settle path walks, in order, on one job.
    //
    // (settleVerdict itself is not exported — it re-renders the live DOM — so
    // this composes the exported steps rather than executing that function. It
    // pins the CHAIN, not settleVerdict's own wiring; that remains untested.)
    const message = 'codex native session was not ready before the verification'
        + ' deadline: native Codex session is not logged in';
    const envelope = { job: { state: 'failed', phase: 'completed', message, outcome: { reason: 'auth_not_ready' } } };

    // 1. The job settled failed, but on a reason a verification race fabricates.
    const verdict = loginVerdict(envelope);
    assert.equal(verdict.kind, 'recheck');
    assert.equal(verdict.reason, 'auth_not_ready');

    // 2. The bounded live re-check never sees the row appear.
    const cold = { profiles: { profiles: [{ profile: { harness_id: 'codex', profile_id: 'codex-default' },
        status: { verification: 'not_run' } }] } };
    const check = await confirmLoginLive('codex', 'codex-default', {
        fetchImpl: async () => fakeResponse(200, cold),
        attempts: 2, delayMs: 1, sleepImpl: async () => {},
    });
    assert.equal(check.confirmed, false);

    // 3. So the card takes the unconfirmed verdict — and BOTH halves land: the
    //    honest "unknown" wording AND the daemon's own sentence. Before the fix
    //    step 3 produced the constant alone, which reads as "wait a moment" for
    //    a job the daemon had already settled terminally.
    const html = loginCardHtml(cardWithUrl('https://a.example/b', {
        envelope, verdict: check.confirmed ? { kind: 'success', reason: '' } : { kind: 'unconfirmed', reason: verdict.reason },
    }), 0);
    assert.ok(html.includes(UNCONFIRMED_TEXT));
    assert.ok(html.includes(message));
    assert.ok(!html.includes('Sign-in failed'));
});

test('a poll answer applies only to the job it was captured for, and only while unsettled', () => {
    // The ordering rule behind the contradictory card: two overlapping async
    // ticks can land out of order, so an OLDER snapshot must never be written
    // over a job that has already settled — or onto a card that has since been
    // closed or reopened for another account.
    const active = { jobId: 'j1' };
    assert.equal(pollResponseApplies(active, active), true);
    assert.equal(pollResponseApplies(active, { jobId: 'j2' }), false);   // reopened
    assert.equal(pollResponseApplies(active, null), false);              // closed
    assert.equal(pollResponseApplies(null, null), false);
    for (const kind of ['success', 'recovery', 'reconciled', 'unavailable']) {
        const owned = { ...active, verdict: { kind } };
        assert.equal(pollResponseApplies(owned, owned), false, kind);
    }
    const confirming = { jobId: 'j1', confirming: true };
    assert.equal(pollResponseApplies(confirming, confirming), false);
});

// ---------------------------------------------------------------------------
// The 3-second poll re-render must not eat the caret. Minimal element stubs
// (the repo's house idiom — no jsdom) plus node's fake timers, so the re-render
// cadence itself is what the assertion runs through.
// ---------------------------------------------------------------------------

function fakeCodeInput({ disabled = false, start = 3, end = 5 } = {}) {
    const calls = { focus: 0, range: null };
    return {
        disabled, value: 'ABCD-1234', selectionStart: start, selectionEnd: end,
        getAttributeNames: () => ['class', 'data-login-code-input'],
        focus() { calls.focus += 1; },
        setSelectionRange(from, to) { calls.range = [from, to]; },
        calls,
    };
}

function fakeCardHost(replacement, focused) {
    return {
        swaps: 0,
        contains: (node) => node === focused,
        querySelector: () => replacement,
    };
}

test('the paste-code field survives every poll re-render, caret and selection intact', (t) => {
    t.mock.timers.enable({ apis: ['setInterval'] });
    const typing = fakeCodeInput({ start: 3, end: 5 });
    const replacement = fakeCodeInput({ start: 0, end: 0 });
    const host = fakeCardHost(replacement, typing);
    const doc = { activeElement: typing };
    // Exactly what the job poll does: swap the card's DOM on every tick.
    setInterval(() => preserveCardFocus(host, () => { host.swaps += 1; }, doc), 3000);

    t.mock.timers.tick(3000);
    assert.equal(host.swaps, 1);
    assert.equal(replacement.calls.focus, 1);
    assert.deepEqual(replacement.calls.range, [3, 5]);
    t.mock.timers.tick(3000);
    assert.equal(host.swaps, 2);
    assert.equal(replacement.calls.focus, 2, 'every tick restores focus, not just the first');
    t.mock.timers.reset();
});

test('a re-render never STEALS focus, and never focuses a field the code already left', () => {
    // Nothing in the card focused: the swap happens, the caret stays wherever
    // the owner actually put it (another field, another section).
    const elsewhere = { hasAttribute: () => false };
    const replacement = fakeCodeInput();
    const host = fakeCardHost(replacement, null);
    preserveCardFocus(host, () => { host.swaps += 1; }, { activeElement: elsewhere });
    assert.equal(host.swaps, 1);
    assert.equal(replacement.calls.focus, 0);

    // Focused, but the code was accepted meanwhile: the replacement renders
    // disabled and must not be focused (nor asked for a selection range).
    const typing = fakeCodeInput();
    const sent = fakeCodeInput({ disabled: true });
    const host2 = fakeCardHost(sent, typing);
    preserveCardFocus(host2, () => { host2.swaps += 1; }, { activeElement: typing });
    assert.equal(host2.swaps, 1);
    assert.equal(sent.calls.focus, 0);
    assert.equal(sent.calls.range, null);

    // No document at all (module imported in node): the swap still runs.
    const host3 = fakeCardHost(replacement, null);
    preserveCardFocus(host3, () => { host3.swaps += 1; }, null);
    assert.equal(host3.swaps, 1);
});


// ---------------------------------------------------------------------------
// C7: login-job serialization — a new login only after the old one is gone.
// ---------------------------------------------------------------------------

test('cancelLoginJob parses canonical custody evidence instead of treating any 2xx as gone', async () => {
    const mk = (status, body) => async () => fakeResponse(status, body);
    assert.equal((await cancelLoginJob('job-1', mk(200, { job: { state: 'cancelled' } }))).status,
        'released');
    assert.equal((await cancelLoginJob('job-1', mk(200, { job: { state: 'interrupted_unknown',
        outcome: { reason: 'termination_unconfirmed' } } }))).status, 'retained');
    assert.equal((await cancelLoginJob('job-1', mk(200, { job: { state: 'cancelling' } }))).status,
        'retained');
    assert.equal((await cancelLoginJob('job-1', mk(200, {}))).status, 'unknown');
    assert.equal((await cancelLoginJob('job-1', mk(200, { job: {} }))).status, 'unknown');
    assert.equal((await cancelLoginJob('job-1', mk(404, {}))).status, 'released');
    assert.equal((await cancelLoginJob('job-1', mk(410, {}))).status, 'released');
    assert.equal((await cancelLoginJob('job-1', mk(503, { error: 'down' }))).status, 'unknown');
    assert.equal((await cancelLoginJob('job-1', async () => { throw new Error('net'); })).status, 'unknown');
    assert.equal((await cancelLoginJob('', async () => { throw new Error('must not be called'); })).status,
        'released');
});

test('startLogin centralizes the C7 guard: cancel-or-refuse BEFORE the new login POST', () => {
    // ESM keeps the controller's internal state untestable directly; pin the
    // control flow at the source level (same source-based technique as the HTML
    // pins in this file): the guard must sit inside the locked start ahead of
    // the POST, and a failed cancellation must return without starting a second
    // job. The flow moved to harness_login_cards.js in phase 2; the RULE did not.
    const src = readFileSync(fileURLToPath(new URL('../modules/harness_login_cards.js', import.meta.url)), 'utf8');
    const fn = src.slice(src.indexOf('async function _startLocked'));
    const guardAt = fn.indexOf('cancelUnreleased(prev');
    const postAt = fn.indexOf("fetchImpl('/api/claudexor/login'");
    assert.ok(guardAt > -1, 'startLogin must cancel a live previous job');
    assert.match(src.slice(src.indexOf('async function cancelUnreleased')), /^[^]*?cancelLoginJob\(active\.jobId/);
    assert.ok(postAt > -1);
    assert.ok(guardAt < postAt, 'the C7 guard must run before the new login POST');
    const guarded = fn.slice(guardAt, postAt);
    assert.match(guarded, /result\.status === LOGIN_CUSTODY_UNKNOWN[\s\S]*?return;/,
        'unknown cancellation evidence must refuse the new login');
});


test('the one release predicate rejects unconfirmed termination until reconciliation proves empty', () => {
    assert.equal(loginReleaseProven(null), false);
    assert.equal(loginReleaseProven({ job: { state: 'running' } }), false);
    assert.equal(loginReleaseProven({ job: { state: 'cancelled' } }), true);
    const retained = { job: { state: 'interrupted_unknown',
        outcome: { reason: 'termination_unconfirmed' } } };
    assert.equal(loginReleaseProven(retained), false);
    assert.equal(loginReleaseProven({ job: { ...retained.job,
        terminationReconciliation: { status: 'empty' } } }), true);
    assert.equal(loginReleaseProven(null, { absent: true }), true);
    assert.equal(loginReleaseProven({ state: 'cancelled' }), false,
        'old bare jobs do not regain release authority');
});

test('a harness with no row only says "no account connected" once the store was READ', () => {
    // BIBLE P1 at the pixel: the owner's panel declared three harnesses empty
    // while two claude profiles, a cursor profile and two native sessions sat
    // in the agent home — a lazy daemon had simply never been asked.
    assert.equal(bareRowStatusText('ok'), 'No account connected');
    assert.match(bareRowStatusText('not_read'), /Not checked/);
    // NOT READ says nobody asked. It may not name a CAUSE the row cannot
    // see: a runtime awaiting repair and a foreign daemon on the stale port
    // arrive here as the same unread facet, and the tab's banner owns the why.
    assert.equal(bareRowStatusText('not_read'), 'Not checked yet', 'only that it has not happened yet');
    assert.doesNotMatch(bareRowStatusText('not_read'), /is not running/);
    assert.match(bareRowStatusText('failed'), /did not answer/);
    assert.match(bareRowStatusText('transport'), /request did not complete/);
    assert.equal(bareRowStatusText('unread'), 'Checking…');
    // The coarse state claims nothing beyond "the answer did not complete" —
    // it does not know which read failed, so it may not blame this one.
    assert.match(bareRowStatusText('indeterminate'), /answer did not complete/);
    assert.doesNotMatch(bareRowStatusText('indeterminate'), /not running/);
    assert.doesNotMatch(bareRowStatusText('indeterminate'), /never asked/);
    // Each gap is its OWN sentence — collapsing them would re-create the lie.
    const gaps = ['not_read', 'failed', 'transport', 'indeterminate'].map(bareRowStatusText);
    assert.equal(new Set(gaps).size, 4);
});

test('the ONE service banner reports a REFUSED read instead of "Claudexor ready"', () => {
    // A running daemon whose account read died would otherwise print the green
    // lifecycle line over a list that was never delivered.
    // The fake wraps the REAL sentence factory: a fake that invents its own
    // wording pins the fake, so a copy regression in the product passes green.
    const fakeStore = (reads, error = '') => ({
        reads,
        facet: (name) => reads[name],
        error,
        snapshot: { daemon: { state: 'running', engine_version: '3.3.13', runtime: {} } },
        loading: false,
        everSettled: true,
        unavailableNote: (facet, { subject = '' } = {}) =>
            statusUnavailableNote(reads[facet], { error, facet, subject }),
    });
    const all = (v) => ({ catalog: v, accounts: v, quota: v });
    // Every facet gone the same way: ONE sentence, with the subject widened to
    // the whole tab — naming only the accounts would under-report the gap.
    assert.match(serviceBannerLine(fakeStore(all('failed'))).text, /could not be read/);
    assert.match(serviceBannerLine(fakeStore(all('failed'))).text, /agents, accounts and limits/);
    // A read that was ATTEMPTED and did not land is never dressed as a read
    // nobody made: the calm never-asked sentence belongs to the stopped states.
    assert.doesNotMatch(serviceBannerLine(fakeStore(all('failed'))).text, /was not asked/);
    assert.match(serviceBannerLine(fakeStore(all('transport'), 'net')).text, /Could not read/);
    // …and so does the COARSE state, which is what a legacy `unreachable`
    // answer becomes: the green lifecycle line over an undelivered list is the
    // lie, and the coarse sentence may name no facet as the culprit.
    const coarse = serviceBannerLine(fakeStore(all('indeterminate')));
    assert.match(coarse.text, /did not finish answering/);
    assert.doesNotMatch(coarse.text, /Claudexor ready/);
    assert.doesNotMatch(coarse.text, /was not asked/);
    assert.doesNotMatch(coarse.text, /agent accounts could not be read/);
    // A healthy read keeps the existing lifecycle sentence, unchanged.
    assert.match(serviceBannerLine(fakeStore(all('ok'))).text, /Claudexor ready/);

    // PER FACET, never one global verdict: a refused QUOTA read must not
    // withdraw the catalogue's and the accounts' authority.
    const partial = serviceBannerLine(fakeStore({ catalog: 'ok', accounts: 'ok', quota: 'failed' }));
    assert.match(partial.text, /Your subscription limits could not be read/);
    // The reassurance covers the facets that GENUINELY read, named one by one —
    // "everything else" was written for a single failure and stayed true only
    // by accident.
    assert.match(partial.text, /Your agents and agent accounts were read normally/);
});

// ---------------------------------------------------------------------------
// Per-facet provenance has to reach the PIXELS, not just the banner. This panel
// renders three reads at once — the rows come from the accounts read, the
// windows from the quota read, the bare Connect rows from the catalog — and it
// used to render all three off the retained snapshot while consulting one facet
// for the sentence above them. After a refused read it said nothing could be
// listed while a stale row sat below it, still labeled "verified live".
// ---------------------------------------------------------------------------

function storeWithReads(reads, extra = {}) {
    // A REAL store over a payload that carries per-facet stamps, so the whole
    // chain (wire → facets → copy) is exercised, not a hand-built double of it.
    // FUTURE-COMPATIBILITY: the live producer does not emit `reads` yet (see
    // the golden test in claudexor_status_store.test.js) — these cases pin what
    // the store does the day the stamp lands, and the coarse legacy behaviour
    // is pinned separately below.
    return createClaudexorStatusStore({
        fetchImpl: async () => ({
            ok: true,
            status: 200,
            json: async () => ({
                daemon: { state: 'running', engine_version: '3.3.13', runtime: {} },
                config_dir: '/home/agent',
                harnesses: [{ id: 'codex' }],
                profiles: { profiles: [], harnessAccounts: [], accountPools: [] },
                quota: [],
                reads,
                ...extra,
            }),
        }),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
}

test('the ONE banner names the SECOND gap, instead of dropping it silently', async () => {
    // Written against the per-section status line, and kept against the tab's
    // ONE banner that replaced it: the sections moved onto the Agents tab and
    // the three scattered service sentences became one. The guarantee is the
    // same and is what this pins — a surface renders several facets, and none
    // of them may fail unmentioned. Driven through a REAL store over a stamped
    // payload, so the whole chain (wire → facets → copy) runs.
    const quotaDied = storeWithReads({ catalog: 'ok', accounts: 'ok', quota: 'failed' });
    await quotaDied.refresh();
    const line = serviceBannerLine(quotaDied);
    assert.match(line.text, /Your subscription limits could not be read/, 'the refused read is NAMED');
    assert.match(line.text, /Your agents and agent accounts were read normally/,
        'and the two facets that landed keep their authority, one by one');
    assert.equal(line.tone, 'warn');
    quotaDied.dispose();

    const catalogDied = storeWithReads({ catalog: 'failed', accounts: 'ok', quota: 'ok' });
    await catalogDied.refresh();
    assert.match(serviceBannerLine(catalogDied).text, /Your agents could not be read/);
    catalogDied.dispose();

    const accountsDied = storeWithReads({ catalog: 'ok', accounts: 'failed', quota: 'ok' });
    await accountsDied.refresh();
    const accountsLine = serviceBannerLine(accountsDied);
    assert.match(accountsLine.text, /Your agent accounts could not be read/);
    assert.doesNotMatch(accountsLine.text, /Claudexor ready/, 'never the green line over an undelivered list');
    // A daemon that could not be read is NEVER reported as a daemon nobody
    // asked — the live endpoint answers `unreachable` for a single refused
    // read, and the panel used to print "the agent daemon is not running".
    assert.doesNotMatch(accountsLine.text, /was not asked/);
    assert.doesNotMatch(accountsLine.text, /not running/);
    accountsDied.dispose();

    // On the first status answer, a startup CA refusal is not a verdict on the accounts read.
    const daemon = { state: 'running', extra_ca: { refused: 'file_unreadable' } };
    for (const [accounts, expected] of [
        ['not_read', /agent accounts were not read for this view/],
        ['failed', /agent accounts could not be read \(account probe failed\)/],
    ]) {
        const store = storeWithReads({ catalog: 'ok', accounts, quota: 'ok' }, {
            daemon,
            ...(accounts === 'failed' ? { facets: { accounts: { error: 'account probe failed' } } } : {}),
        });
        try {
            await store.refresh();
            assert.equal(store.reads.accounts, accounts);
            const banner = serviceBannerLine(store);
            assert.match(banner.text, expected);
            assert.doesNotMatch(banner.text, /was not asked|never checked/, 'not_read can also be a superseded answer');
            assert.match(banner.text, /Your agents and subscription limits were read normally/);
            assert.equal(banner.text.match(/Extra certificate bundle not used at startup/g)?.length, 1);
            assert.match(Object.fromEntries(banner.facts)['Extra certificates'], /readable|permissions?/i);
            assert.equal(banner.tone, 'warn');
        } finally { store.dispose(); }
    }

    // All three read: the ordinary lifecycle sentence, nothing appended.
    const healthy = storeWithReads({ catalog: 'ok', accounts: 'ok', quota: 'ok' });
    await healthy.refresh();
    assert.match(serviceBannerLine(healthy).text, /Claudexor ready/);
    assert.doesNotMatch(serviceBannerLine(healthy).text, /could not be read/);
    healthy.dispose();

    // All three in the SAME gap: ONE sentence covering all of them, never one
    // per facet — and never the refused-read wording over a read nobody made.
    const allDown = storeWithReads({ catalog: 'not_read', accounts: 'not_read', quota: 'not_read' });
    await allDown.refresh();
    const down = serviceBannerLine(allDown);
    assert.match(down.text, /agents, accounts and limits/);
    assert.equal(down.text.match(/could not be read/g), null, 'one sentence covers all three');
    assert.doesNotMatch(down.text, /were read normally/, 'nothing left to reassure about');
    allDown.dispose();

    const allFailed = storeWithReads({ catalog: 'failed', accounts: 'failed', quota: 'failed' });
    await allFailed.refresh();
    // The banner leads with no facet, so every failed subject rides ONE
    // sentence. The rule the section line encoded — a secondary subject is
    // never dropped because its STATE matched the primary's — survives as
    // "all three subjects are named, once".
    const failedLine = serviceBannerLine(allFailed).text;
    assert.match(failedLine, /could not be read/);
    assert.match(failedLine, /agents, accounts and limits/);
    assert.doesNotMatch(failedLine, /were read normally/, 'nothing landed to reassure about');
    allFailed.dispose();
});

test("the LEGACY wire's global refusal blames no facet and quotes no facet's error", async () => {
    // An older producer: no `reads` stamp, one global `unreachable`, and the
    // successful catalog + account data sitting in the very same payload. The
    // round-one fix turned that into three per-facet failures and hung the
    // QUOTA probe's error off the ACCOUNTS sentence — an accusation aimed at a
    // read that had succeeded. (Today's producer stamps every facet instead:
    // fixtures/status_quota_refused.)
    const legacy = createClaudexorStatusStore({
        fetchImpl: async () => ({
            ok: true,
            status: 200,
            json: async () => ({
                daemon: {
                    state: 'unreachable', engine_version: '3.3.11', runtime: {},
                    last_error: 'quota_probe_failed: quota read refused by the daemon',
                },
                config_dir: '/home/agent',
                harnesses: [{ id: 'claude' }],
                profiles: { profiles: [], harnessAccounts: [], accountPools: [] },
                quota: [],
            }),
        }),
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    await legacy.refresh();
    const text = serviceBannerLine(legacy).text;
    assert.doesNotMatch(text, /Your agent accounts could not be read/,
        'the ACCOUNTS read succeeded — its data is in this very payload');
    assert.doesNotMatch(text, /Agents .*were not read/,
        'and so did the CATALOG read: no per-facet verdict may be minted here');
    assert.doesNotMatch(text, /not running/);
    assert.match(text, /did not finish answering/, 'one coarse, global sentence');
    assert.match(text, /quota_probe_failed/, "with the daemon's own global reason");
    assert.equal(legacy.accountsKnown, false, 'and nothing is claimed as discovered');
    legacy.dispose();
});

test('each row projection is gated by ITS OWN facet, and a stale value says it is last known', () => {
    const row = {
        harness: 'codex', profile_id: 'codex-default', kind: 'profile', identity: {},
        status: { verification: 'passed', verification_source: 'vendor', last_verified_at: '2099-08-09' },
    };
    const payload = { quota: [{
        subject: { harness: 'codex', subject_id: 'codex-default' },
        freshness: 'fresh',
        constraints: [{ used_ratio: 1.0, resets_at: '2099-08-09T12:00:00Z' }],
    }] };

    // Both facets read: exactly today's row, in the two-line anatomy — line 1
    // the account and its status, line 2 the humanized metadata (D-10).
    const fresh = accountRowFacts(row, payload, { accountsRead: 'ok', quotaRead: 'ok' });
    assert.equal(fresh.badge.tone, 'ok');
    assert.equal(fresh.badge.label, 'Login verified');
    // Honest naming: the retired "Default CLI login" claimed a separate
    // account TYPE; an identity-less migrated default row is named by its id.
    assert.equal(fresh.name, 'codex-default');
    assert.equal(fresh.quota.exhausted, true);
    assert.match(fresh.quota.label, /^Limit reached/);
    assert.match(fresh.meta, /Limit reached/);
    // Line 2 is facts: only the spent window takes the warning's hue; a plan id is said in the owner's words (U094, U102).
    const planned = accountRowFacts({ ...row, identity: { plan: 'self_serve_business_usage_based', email: 'a@b.c' } }, payload,
        { accountsRead: 'ok', quotaRead: 'ok' });
    assert.deepEqual(planned.metaParts.filter((part) => part.tone).map((part) => part.tone), ['warn']);
    assert.match(planned.metaParts.find((part) => part.tone).text, /^Limit reached/);
    assert.ok(planned.metaParts.some((part) => part.text === 'Business usage-based' && !part.tone));
    assert.doesNotMatch(planned.meta, /self_serve/);
    assert.equal(planned.meta, planned.metaParts.map((part) => part.text).join(' · '));

    // The QUOTA read refused: nothing may be claimed about the window, so the
    // remembered percentage is not re-shown as current — and the row stops
    // being painted red, because the exhausted styling is a claim about RIGHT
    // NOW and the reset it promises may already have come.
    const staleQuota = accountRowFacts(row, payload, { accountsRead: 'ok', quotaRead: 'failed' });
    assert.equal(staleQuota.badge.tone, 'ok', 'the accounts facet is untouched by the quota gap');
    assert.equal(staleQuota.quota.exhausted, false);
    assert.equal(staleQuota.quota.label, 'Limits not checked');
    assert.match(staleQuota.meta, /Limits not checked/);
    assert.ok(staleQuota.metaParts.every((part) => !part.tone), 'an unread window paints nothing');

    // The ACCOUNTS read refused: the row is memory of an account, so its
    // verification claim is dated — and the window, read fine, is not.
    const staleAccount = accountRowFacts(row, payload, { accountsRead: 'failed', quotaRead: 'ok' });
    assert.match(staleAccount.badge.label, /last known/);
    assert.equal(staleAccount.badge.tone, 'muted', 'no green "Login verified" over a read that never landed');
    assert.equal(staleAccount.quota.exhausted, true);
    assert.doesNotMatch(staleAccount.quota.label, /last known/);

    // The default is the fresh reading, so nothing else changes shape.
    assert.deepEqual(accountRowFacts(row, payload), fresh);
    assert.deepEqual(verificationBadge(row), fresh.badge);
});

// ---------------------------------------------------------------------------
// The custody verdict has a CONSUMER. `dispose()` answers asynchronously
// whether the daemon still runs the login, and the section used to drop that
// answer and rebuild immediately — so the advertised "one live login" held only
// inside one controller instance, and a remount created a second one.
// ---------------------------------------------------------------------------

function fakeElement(id) {
    const el = {
        id,
        innerHTML: '',
        textContent: '',
        dataset: {},
        offsetParent: {},
        listeners: [],
        addEventListener(type, fn) { el.listeners.push([type, fn]); },
        removeEventListener() {},
        querySelector: () => null,
        querySelectorAll: () => [],
        contains: () => false,
        closest: () => null,
    };
    return el;
}

function mountSection() {
    const elements = {};
    // The ids the Agents tab REALLY renders. `harness-accounts-rows` and
    // `harness-daemon-status` were the pre-tab markup; building them here let
    // the refusal below "reach the owner" through a node production no longer
    // has, so an empty, silently unmounted panel passed as a warning shown.
    for (const id of ['agents-service-banner', 'agents-service-version', 'harness-login-card',
        'btn-harness-refresh']) elements[id] = fakeElement(id);
    const doc = {
        hidden: false,
        activeElement: null,
        getElementById: (id) => elements[id] || null,
        addEventListener() {}, removeEventListener() {},
    };
    const win = { addEventListener() {}, removeEventListener() {} };
    return { elements, doc, win };
}

function mountInteractiveAccountsSection() {
    const mounted = mountSection();
    const loginButton = {
        dataset: { get loginCommand() { return groups.innerHTML.match(/data-login-command="([^"]+)"/)?.[1]; } },
        addEventListener() {},
    };
    const row = {
        dataset: { harness: 'claude', profile: 'work' },
    };
    loginButton.closest = () => row;
    const groups = {
        _html: '',
        set innerHTML(value) { groups._html = String(value); },
        get innerHTML() { return groups._html; },
        querySelectorAll(selector) {
            return selector === '[data-harness-login]' ? [loginButton] : [];
        },
    };
    mounted.elements['harness-accounts-groups'] = groups;
    return { ...mounted, loginButton };
}

function captureCardControls(element) {
    const controls = new Map();
    element.querySelector = (selector) => {
        const marker = selector.match(/\[([^\]]+)\]/)?.[1] || '';
        if (!marker || !element.innerHTML.includes(marker)) return null;
        const control = {
            listeners: [],
            addEventListener(type, fn) { control.listeners.push([type, fn]); },
        };
        controls.set(selector, control);
        return control;
    };
    return (selector, type = 'click') => controls.get(selector)?.listeners
        .filter(([kind]) => kind === type).map(([, fn]) => fn).at(-1);
}

test('Settings destroy detaches locally, and explicit Connect recreates the disposed controller', async () => {
    const { elements, doc, win } = mountSection();
    const priorDoc = globalThis.document;
    const priorWin = globalThis.window;
    const priorFetch = globalThis.fetch;
    globalThis.document = doc;
    globalThis.window = win;

    const calls = [];
    let creates = 0;
    // The login controller talks through the app's own apiFetch (global fetch);
    // the status store is injected below, so only login traffic lands here.
    globalThis.fetch = async (url, init = {}) => {
        calls.push(`${init.method || 'GET'} ${url}`);
        if (url === '/api/claudexor/login' && init.method === 'POST') {
            creates += 1;
            return creates === 1
                ? fakeResponse(200, { job_id: 'fenced-job', job: { state: 'running' } })
                : fakeResponse(200, { job_id: 'fenced-job', job: {
                    state: 'interrupted_unknown',
                    outcome: { reason: 'termination_unconfirmed' },
                } });
        }
        if (init.method === 'DELETE') return fakeResponse(200, { job: { state: 'cancelled' } });
        return fakeResponse(200, { job: { state: 'running' } });
    };
    const store = createClaudexorStatusStore({
        fetchImpl: async () => fakeResponse(200, {
            daemon: { state: 'running', engine_version: '3.3.13', runtime: {} },
            config_dir: '/home/agent',
            harnesses: [{ id: 'codex' }],
            profiles: { profiles: [], harnessAccounts: [], accountPools: [] },
            quota: [],
        }),
        doc,
    });

    try {
        assert.equal(await initHarnessAccounts({ store }), true, 'a clean mount succeeds');
        await startLogin('codex', '');
        assert.equal(creates, 1);

        const mountedCard = elements['harness-login-card'].innerHTML;
        const mountedLifecycle = calls.filter((c) => /\/api\/claudexor\/login/.test(c)).length;
        await store.refresh();
        assert.equal(elements['harness-login-card'].innerHTML, mountedCard,
            'ordinary mounted Settings refresh/hide-show does not tear down the card');
        assert.equal(calls.filter((c) => /\/api\/claudexor\/login/.test(c)).length,
            mountedLifecycle, 'ordinary mounted Settings activity starts no lifecycle request');

        const lifecycleBefore = calls.filter((c) => /\/api\/claudexor\/login/.test(c)).length;
        assert.equal(destroyHarnessAccounts(), true);
        assert.equal(calls.filter((c) => /\/api\/claudexor\/login/.test(c)).length, lifecycleBefore,
            'exported destroy initiates zero create/DELETE/reconcile requests');
        assert.equal(elements['harness-login-card'].innerHTML, '');
        assert.doesNotMatch(elements['agents-service-banner'].textContent, /holding off|could not be cancelled/);

        // A detached old handler/exported call cannot recreate outside a mount.
        await startLogin('codex', '');
        assert.equal(creates, 1);

        // Re-init owns no hidden lifecycle mutation. The next explicit Connect
        // creates exactly once and re-adopts the daemon's same fenced job.
        assert.equal(await initHarnessAccounts({ store }), true);
        const beforeConnect = creates;
        await startLogin('codex', '');
        assert.equal(creates, beforeConnect + 1);
        assert.match(elements['harness-login-card'].innerHTML, /data-login-reconcile/,
            'the recreated controller adopted the fence into recovery');
    } finally {
        destroyHarnessAccounts();
        store.dispose();
        globalThis.document = priorDoc;
        globalThis.window = priorWin;
        globalThis.fetch = priorFetch;
    }
});

test('Settings explicit Connect recreates a cached controller disposed by recovery-face Close', async () => {
    const { elements, doc, win } = mountSection();
    const control = captureCardControls(elements['harness-login-card']);
    const priorDoc = globalThis.document;
    const priorWin = globalThis.window;
    const priorFetch = globalThis.fetch;
    globalThis.document = doc;
    globalThis.window = win;
    let creates = 0;
    let deletes = 0;
    const retainedJob = { state: 'interrupted_unknown',
        outcome: { reason: 'termination_unconfirmed' } };
    globalThis.fetch = async (url, init = {}) => {
        if (url === '/api/claudexor/login' && init.method === 'POST') {
            creates += 1;
            return fakeResponse(200, { job_id: 'same-fenced-job',
                job: creates === 1 ? { state: 'running' } : retainedJob });
        }
        if (init.method === 'DELETE') {
            deletes += 1;
            return fakeResponse(200, { job: retainedJob });
        }
        return fakeResponse(200, { job: { state: 'running' } });
    };
    const store = createClaudexorStatusStore({
        fetchImpl: async () => fakeResponse(200, {
            daemon: { state: 'running', engine_version: '3.3.13', runtime: {} },
            config_dir: '/home/agent', harnesses: [{ id: 'codex' }],
            profiles: { harnessAccounts: [], profiles: [] }, quota: [],
        }),
        doc,
    });
    try {
        await initHarnessAccounts({ store });
        await startLogin('codex', '');
        assert.equal(creates, 1);

        await control('[data-login-dismiss]')();
        assert.equal(deletes, 1);
        assert.match(elements['harness-login-card'].innerHTML, /data-login-reconcile/);

        const secondClose = control('[data-login-dismiss]')();
        assert.equal(elements['harness-login-card'].innerHTML, '', 'second Close detaches synchronously');
        await secondClose;
        assert.equal(deletes, 1, 'recovery-face Close does not repeat cancel');

        await startLogin('codex', '');
        assert.equal(creates, 2, 'explicit Connect built a fresh controller and created once');
        assert.match(elements['harness-login-card'].innerHTML, /data-login-reconcile/);
    } finally {
        destroyHarnessAccounts();
        store.dispose();
        globalThis.document = priorDoc;
        globalThis.window = priorWin;
        globalThis.fetch = priorFetch;
    }
});

test('Settings signs ChatGPT in as setup does: its ordinary page in the desktop app, a code in a browser, the other way beside once the engine has said which it is', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const prior = { document: globalThis.document, window: globalThis.window, fetch: globalThis.fetch };
    for (const [bridge, way, flow, other] of [[{ pywebview: { api: {} } }, 'browser_callback', 'chatgpt', 'Sign in with a code'],
        [{}, 'device_auth', 'chatgptDeviceCode', 'Sign in without a code']]) {
        const { elements, doc, win } = mountSection();
        const asked = [];
        Object.assign(globalThis, { document: doc, window: Object.assign(doc.defaultView = win, bridge), fetch: async (url, init = {}) => {
            if (init.method === 'POST') asked.push([url, JSON.parse(init.body)]);
            return fakeResponse(200, { job_id: 'invented-job', job: { state: 'waiting_for_input' },
                ...(init.method === 'POST' ? {} : { deviceCode: { flow, verificationUrl: 'https://auth.example/', userCode: '' } }) });
        } });
        const store = createClaudexorStatusStore({ doc, fetchImpl: async () => fakeResponse(200, {
            daemon: { state: 'running', runtime: {} }, harnesses: [{ id: 'codex' }], profiles: { profiles: [] }, quota: [] }) });
        try {
            await initHarnessAccounts({ store });
            await startLogin('codex', '');
            assert.deepEqual(asked, [['/api/claudexor/login', { harness: 'codex', login_flow: way }]]);
            assert.doesNotMatch(elements['harness-login-card'].innerHTML, /data-login-other-way/, way);
            t.mock.timers.tick(3000);
            for (let i = 0; i < 60; i += 1) await Promise.resolve();
            assert.ok(elements['harness-login-card'].innerHTML.includes(`data-login-other-way>${other}<`), way);
        } finally {
            destroyHarnessAccounts();
            store.dispose();
            Object.assign(globalThis, prior);
        }
    }
});

// ---------------------------------------------------------------------------
// Provenance invariants carried over from the pre-store panel (9 review
// rounds), re-bound to the store-oriented structure: daemonAnswered /
// unreadFacets are pure helpers OVER the store's one facet reader, the wake is
// a STORE method (single writer), and the wake error's lifecycle lives in the
// panel. The serialization pins got simpler on purpose — one store means the
// generation bookkeeping the old panel needed is now structural.
// ---------------------------------------------------------------------------

test('a daemon that answered some reads is not called dead by the aggregate', () => {
    // The partial refusal this whole surface exists for: quota times out while
    // the catalog and the account store both land, and the backend still
    // reports the aggregate as `unreachable`. A predicate written on that
    // aggregate kept a failed wake's error standing above accounts that were
    // genuinely read, and made Refresh promise to start a daemon already
    // answering — the coarse-signal mistake, committed inside the fix for it.
    const partial = { daemon: { state: 'unreachable', engine_version: '3.3.13', runtime: {} },
                      reads: { catalog: 'ok', accounts: 'ok', quota: 'failed' } };
    assert.equal(daemonAnswered(partial), true, 'two landed reads read as no answer at all');
    assert.deepEqual(unreadFacets(partial), ['quota']);
    // The ACCOUNTS facet is not privileged: a catalog that landed alone still
    // proves the daemon answered.
    assert.equal(daemonAnswered({ daemon: { state: 'unreachable' },
        reads: { catalog: 'ok', accounts: 'failed', quota: 'failed' } }), true);
    assert.equal(daemonAnswered({ daemon: { state: 'unreachable' },
        reads: { catalog: 'failed', accounts: 'failed', quota: 'ok' } }), true);
    // A read block that is not a facet MAP answers for nothing — an array is
    // `typeof 'object'`, and a SECOND parse of the block here once disagreed
    // with the store's reader about exactly this. The helpers go through
    // `facetReadState`, so the two can no longer split.
    assert.equal(daemonAnswered({ daemon: { state: 'unreachable' }, reads: ['ok'] }), false);
    assert.equal(refreshActionKind({ daemon: { state: 'unreachable' }, reads: ['ok'] }), 'wake');
    assert.equal(refreshActionKind(partial), 'refresh',
        'the button offered to start a daemon that is answering');

    // Nothing read at all — a pre-fan-out discovery/handshake failure — still
    // means the daemon never spoke, and there the button must start it.
    const silent = { daemon: { state: 'unreachable' },
                     reads: { catalog: 'not_read', accounts: 'not_read', quota: 'not_read' } };
    assert.equal(daemonAnswered(silent), false);
    assert.equal(refreshActionKind(silent), 'wake');
    // The aggregate is never the NEGATIVE answer, but with no facet evidence
    // either (a legacy unreachable payload) nothing is proven answered.
    assert.equal(daemonAnswered({ daemon: { state: 'unreachable' } }), false);
    assert.equal(daemonAnswered({ daemon: { state: 'running' } }), true, 'a literal running is positive evidence');
});

test('the refresh button says exactly what pressing it does', () => {
    // Label and handler were written apart once and drifted: on an
    // `unreachable` daemon the label promised a plain re-read while the click
    // called wake. One predicate now feeds both, so the button cannot promise
    // less than it does.
    assert.equal(refreshActionKind({ daemon: { state: 'running' } }), 'refresh');
    assert.equal(refreshActionLabel({ daemon: { state: 'running' } }), 'Refresh');
    for (const state of ['unreachable', 'stale', 'not_provisioned', 'foreign_daemon', '']) {
        assert.equal(refreshActionKind({ daemon: { state } }), 'wake', `state ${state}`);
        assert.match(refreshActionLabel({ daemon: { state } }), /starts the agent daemon/i,
            `the label hides the start on state ${state}`);
    }
});

test('a staged update does not claim the engine is serving when nothing answered', () => {
    // The runtime branches used to return ABOVE the facet logic, and
    // update_staged did worse than hide the gaps: "Engine X keeps running
    // until then" is a positive claim about a daemon that, in this window,
    // answered nothing — printed over a button offering to START it.
    const silentStaged = { daemon: { state: 'unreachable', engine_version: '3.3.13',
                                     runtime: { state: 'update_staged', staged_version: '3.3.14' } },
                           reads: { catalog: 'not_read', accounts: 'not_read', quota: 'not_read' } };
    const line = daemonStatusLine(silentStaged, {});
    assert.ok(!/keeps running/.test(line.text), 'claimed the engine is serving on a reading that saw nothing');
    assert.match(line.text, /were not read/);
    assert.match(line.text, /staged/, 'the staged update is still disclosed');

    // Everything read: the staged-update line is earned and keeps its wording.
    const servingStaged = { daemon: { state: 'running', engine_version: '3.3.13',
                                      runtime: { state: 'update_staged', staged_version: '3.3.14' } },
                            reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' } };
    assert.match(daemonStatusLine(servingStaged, {}).text, /keeps running/);

    // installing / error keep their own wording but stop hiding the facets —
    // named in the store's own subjects, never by raw facet id.
    const installing = { daemon: { state: 'unreachable', runtime: { state: 'installing', target_version: '3.3.14' } },
                         reads: { catalog: 'ok', accounts: 'failed', quota: 'failed' } };
    assert.match(daemonStatusLine(installing, {}).text,
        /[Aa]gent accounts and subscription limits were not read/);
    const broken = { daemon: { state: 'unreachable', runtime: { state: 'error', last_error: 'exit 1' } },
                     reads: { catalog: 'ok', accounts: 'failed', quota: 'ok' } };
    assert.match(daemonStatusLine(broken, {}).text, /[Aa]gent accounts were not read/);
});

test('a lower pin under a newer engine is never promised to activate', () => {
    // Planned restarts keep a newer engine on a lower pin (server_restart), so
    // "will activate after the daemon next restarts" would be false: the line
    // names what serves, what is pinned, and which stops expose the older pin.
    const runtime = { state: 'newer_serving', target_version: '4.3.0', staged_version: '' };
    const read = { daemon: { state: 'running', engine_version: '4.3.1', runtime },
                   reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' } };
    const line = daemonStatusLine(read, {});
    assert.equal(line.tone, 'warn');
    assert.match(line.text, /^Engine 4\.3\.1 keeps serving; this Ouroboros version pins older Claudexor 4\.3\.0\./);
    assert.match(line.text, /After Quit, Restart Claudexor, Panic or an engine exit, 4\.3\.0 may refuse data a newer engine served\./);
    assert.ok(!/activate|staged|ready/.test(line.text), line.text);
    // A facet gap: the serving claim yields to the facets; the pin fact stays.
    const gap = daemonStatusLine({ ...read, reads: { catalog: 'ok', accounts: 'failed', quota: 'ok' } }, {});
    assert.ok(!/keeps serving/.test(gap.text), gap.text);
    assert.match(gap.text, /[Aa]gent accounts were not read/);
    assert.match(gap.text, /pins older Claudexor 4\.3\.0/);
    // A recovery still rides the line, which never turns green; the action stays plain Connect.
    const recovering = daemonStatusLine({ ...read, daemon: { ...read.daemon, servingMode: 'recovery_only' } }, {});
    assert.equal(recovering.tone, 'warn');
    assert.match(recovering.text, /Claudexor is recovering after its start and takes no new work until it is ready\. This page updates by itself\.$/);
    assert.equal(runtimeActionLabel(read), 'Connect');
});

test('the server says where the engine stands after going back, in place of the local guesses', () => {
    // Item 28 (PR D): `daemon.engine_standing` is the server's one sentence (ouroboros/engine_pin_policy.py
    // standing_lines). It replaces the local "may refuse" guess beside a newer engine and the automatic-start promise
    // of a stopped one; a payload without it keeps today's words.
    const said = "Claudexor 4.3.1 served this computer's engine data (recorded 2026-12-08T10:00:00+00:00). This version "
        + 'pins the older 4.3.0; a stopped engine starts again on the kept copy of 4.3.1, a pairing not tested in CI. An '
        + 'update to a version that pins 4.3.1 or newer returns to the tested one.';
    const reads = { catalog: 'ok', accounts: 'ok', quota: 'ok' };
    const serving = { daemon: { state: 'running', engine_version: '4.3.1', engine_standing: said,
        runtime: { state: 'newer_serving', target_version: '4.3.0' } }, reads };
    const line = daemonStatusLine(serving, {});
    // The sentence names both releases itself: beside it the line names only the engine it saw serve, once.
    assert.equal(line.text, `Engine 4.3.1 keeps serving. ${said}`);
    assert.equal(line.text.match(/4\.3\.0/g).length, 1, line.text);
    const gap = daemonStatusLine({ ...serving, reads: { catalog: 'ok', accounts: 'failed', quota: 'ok' } }, {});
    assert.ok(gap.pinNote === `Last observed engine 4.3.1. ${said}` && gap.text.endsWith(gap.pinNote), gap.text);
    // Stopped with the kept copy here, the server projects `ready` naming that build: Connect starts it.
    const stopped = { daemon: { state: 'stale', engine_standing: said,
        runtime: { state: 'ready', version: '4.3.1', target_version: '4.3.0' } } };
    const stoppedLine = daemonStatusLine(stopped, {});
    assert.ok(stoppedLine.text.startsWith('Claudexor 4.3.1 is installed; the agent daemon is not running. ')
        && stoppedLine.text.includes(said), stoppedLine.text);
    assert.doesNotMatch(stoppedLine.text, /starts automatically on the next login/);
    assert.equal(runtimeActionLabel(stopped), 'Connect');
    const plain = { daemon: { state: 'stale', runtime: { state: 'ready', version: '4.3.0' } } };
    assert.match(daemonStatusLine(plain, {}).text, /It starts automatically on the next login or delegated run\.$/);
    assert.equal(runtimeActionLabel({ daemon: { runtime: { state: 'update_available' } } }), 'Update & connect');
});

test('a live agent daemon that does not answer is not called stopped; a stopped one keeps its words', () => {
    const line = (daemon) => {
        const snapshot = { daemon: { state: 'stale', runtime: { state: 'ready', version: '4.3.0' }, ...daemon } };
        const { tone, text } = serviceBannerLine({ snapshot, reads: { catalog: 'not_read', accounts: 'not_read', quota: 'not_read' },
            error: '', loading: false, everSettled: true, unavailableNote: () => ({ tone: 'muted', text: 'a general gap' }) });
        return [tone, text];
    };
    const silent = 'Claudexor 4.3.0 is installed; the agent daemon is running but not answering yet.';
    const stopped = 'Claudexor 4.3.0 is installed; the agent daemon is not running.';
    assert.deepEqual(line({ self_started: true }), ['muted', `${silent} Ouroboros checks again by itself.`]);
    assert.deepEqual(line({ self_started: true, engine_standing: 'It stands.' }), ['muted', `${silent} It stands.`]);
    // Nobody here can see the process of an engine that something else started: the line claims no running engine.
    for (const state of ['stale', 'unreachable']) {
        assert.deepEqual(line({ state, self_started: false, silent: true }),
            ['muted', 'Claudexor 4.3.0 is not answering. Ouroboros checks again by itself.'], state);
    }
    assert.equal(line({ state: 'unreachable', silent: false })[0], 'error');
    assert.deepEqual(line({ state: 'unreachable', self_started: true, silent: false }),
        ['muted', `${silent} Ouroboros checks again by itself.`]);
    assert.equal(line({ state: 'foreign_daemon', self_started: true, silent: false })[0], 'warn');
    for (const daemon of [{ self_started: false, silent: false }, {}]) {
        assert.deepEqual(line(daemon), ['muted', `${stopped} It starts automatically on the next login or delegated run.`]);
    }
});

test('every stopped line says the server standing in place of its local guess, and keeps its words without one', () => {
    // A missing descriptor (a partial restore) and a failed lower-pin preparation
    // still carry the standing; first-install copy and "Connect retries automatically" are said only without it.
    const said = "Claudexor 4.3.1 served this computer's engine data (recorded 2026-12-08T10:00:00+00:00). This version "
        + 'pins the older 4.3.0. Once the engine stops, 4.3.0 cannot start with the data 4.3.1 used and no copy of 4.3.1 '
        + 'is on this computer: nothing runs on this engine until an update to a version that pins 4.3.1 or newer.';
    const cases = [
        { daemon: { state: 'stale', runtime: { state: 'error', last_error: 'runtime_download_failed: offline' } },
            standing: `Claudexor needs repair: runtime_download_failed: offline. ${said}`,
            plain: 'Claudexor needs repair: runtime_download_failed: offline. Connect retries automatically.' },
        { daemon: { state: 'not_provisioned', runtime: { state: 'ready', version: '4.3.1' } },
            standing: `Claudexor 4.3.1 is ready. ${said}`,
            plain: 'Claudexor 4.3.1 is ready. Connect an account to start Ouroboros’s own agent daemon.' },
        { daemon: { state: 'not_provisioned', runtime: { state: 'missing', version: '' } }, standing: said,
            plain: 'No accounts connected yet. Connect installs Claudexor and starts Ouroboros’s own agent daemon '
                + 'automatically.' },
    ];
    const reads = { catalog: 'ok', accounts: 'ok', quota: 'ok' };
    for (const { daemon, standing, plain } of cases) {
        assert.equal(daemonStatusLine({ daemon: { ...daemon, engine_standing: said }, reads }, {}).text, standing);
        assert.equal(daemonStatusLine({ daemon, reads }, {}).text, plain);
    }
});

test('the displayed lower-pin banner keeps the warning beside failed facets', async () => {
    const daemon = { state: 'running', engine_version: '4.3.1',
        runtime: { state: 'newer_serving', target_version: '4.3.0' } };
    const cases = [
        { catalog: 'ok', accounts: 'failed', quota: 'ok' },
        { catalog: 'failed', accounts: 'failed', quota: 'failed' },
        { catalog: 'not_read', accounts: 'not_read', quota: 'not_read' },
    ];
    for (const reads of cases) {
        const store = storeWithReads(reads, { daemon });
        await store.refresh();
        try {
            const line = serviceBannerLine(store);
            assert.match(line.text, /pins older Claudexor 4\.3\.0/);
            assert.match(line.text, /4\.3\.0 may refuse data a newer engine served/);
            assert.match(line.text, /Last observed engine 4\.3\.1/);
            assert.doesNotMatch(line.text, /keeps serving|activate|Claudexor ready/);
            assert.equal(line.text.match(/pins older Claudexor/g)?.length, 1);
            if (Object.values(reads).includes('failed')) assert.match(line.text, /could not be read/);
            assert.notEqual(line.tone, 'ok');
        } finally { store.dispose(); }
    }
});

test('a failed request keeps the last observed lower-pin warning without claiming service', async () => {
    let reject = false;
    const store = createClaudexorStatusStore({
        fetchImpl: async () => {
            if (reject) throw new Error('network unavailable');
            return { ok: true, status: 200, json: async () => ({
                daemon: { state: 'running', engine_version: '4.3.1',
                    runtime: { state: 'newer_serving', target_version: '4.3.0' } },
                reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' },
                harnesses: [{ id: 'codex' }],
                profiles: { harnessAccounts: [], profiles: [] }, quota: [],
            }) };
        },
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    try {
        await store.refresh();
        assert.match(serviceBannerLine(store).text, /keeps serving/);
        reject = true;
        await store.refresh();
        const line = serviceBannerLine(store);
        assert.match(line.text, /Could not read/);
        assert.match(line.text, /network unavailable/);
        assert.match(line.text, /Last observed engine 4\.3\.1/);
        assert.match(line.text, /pins older Claudexor 4\.3\.0/);
        assert.match(line.text, /may refuse data a newer engine served/);
        assert.doesNotMatch(line.text, /keeps serving|activate|Claudexor ready/);
        assert.equal(line.tone, 'error');
    } finally { store.dispose(); }
});

test('a facet that failed without the aggregate hearing it is still reported', () => {
    // An envelope in the wrong shape is a FAILED read, not an exception, so the
    // daemon goes on reporting `running`. A status line that trusted the
    // literal printed green "Claudexor ready" directly above a row saying the
    // accounts were not checked: one screen, two contradictory claims, the
    // reassuring one on top.
    const drifted = { daemon: { state: 'running', engine_version: '3.3.13', runtime: {} },
                      config_dir: '/x', reads: { catalog: 'failed', accounts: 'failed', quota: 'ok' } };
    const line = daemonStatusLine(drifted, {});
    assert.equal(line.tone, 'warn', 'a running daemon with two dead reads was called ready');
    assert.ok(!/Claudexor ready/.test(line.text));
    assert.match(line.text, /agents and agent accounts were not read/);

    // Everything read: the green claim is earned and must still be made.
    const whole = { daemon: { state: 'running', engine_version: '3.3.13', runtime: {} },
                    config_dir: '/x', reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' } };
    assert.equal(daemonStatusLine(whole, {}).tone, 'ok');
    assert.match(daemonStatusLine(whole, {}).text, /Claudexor ready/);

    // A legacy payload with no read block at all keeps the old meaning.
    const legacy = { daemon: { state: 'running', engine_version: '3.3.13', runtime: {} }, config_dir: '/x' };
    assert.equal(daemonStatusLine(legacy, {}).tone, 'ok');

    // Division of labor with the banner: a gap that is merely `not_read`
    // (nobody asked) keeps the daemon's own ready line — the daemon IS proven
    // up — and the banner's muted note explains the unasked reads (pinned in
    // the serviceBannerLine tests above). Only a REAL refusal demotes the line.
    const neverAsked = { daemon: { state: 'running', engine_version: '3.3.13', runtime: {} },
                         reads: { catalog: 'not_read', accounts: 'not_read', quota: 'not_read' } };
    assert.equal(daemonStatusLine(neverAsked, {}).tone, 'ok');
});

test('an account keeps its name, its e-mail and the engine\'s words as written, and none is asked of the translator', () => {
    const wrapper = (profile_id, display_name) => ({ profile: { harness_id: 'codex', profile_id, display_name },
        identity: { email: 'quill@private.test', plan: 'pro' }, status: { verification: 'passed', verification_source: 'vendor',
            last_verified_at: new Date(Date.now() - 5 * 60_000).toISOString() } });
    const payload = { quota: [], quota_absences: [{ subject: { harness: 'codex', subject_id: 'first' }, reason: 'refresh_failed', detail: 'Settings' },
        { subject: { harness: 'codex', subject_id: 'second' }, reason: 'rate_limited', detail: 'Quill: HTTP 429' }],
    profiles: { profiles: [wrapper('first', 'Settings'), wrapper('second', 'Quill')],
        accountPools: [{ harness_id: 'codex', next_up: { kind: 'profile', profileId: 'quill-second' } }] } };
    const rows = accountRows(payload);
    const { page, asked } = overlaid(() => harnessFamilyMarkup({ harness: 'codex', label: 'Codex', rows, status: familyStatus(rows) }, payload));
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    assert.deepEqual(page.querySelectorAll('strong').map((node) => node.textContent), ['Settings', 'Quill']);
    assert.equal(page.querySelector('[data-harness-toggle]').getAttribute('aria-label'), 'Use Settings in rotation');
    assert.deepEqual(page.querySelectorAll('.meta-fact').slice(0, 4).map((node) => node.textContent),
        ['Usage refresh failed · Settings', 'Pro', 'quill@private.test', 'checked 5m ago'], 'the English line is as it was');
    for (const key of ['Use {name} in rotation', 'Next up: {name}', 'Usage refresh failed', 'Usage check rate-limited', 'Pro', 'checked {n}m ago']) {
        assert.ok(asked.includes(key), `${key} is asked for`);
    }
});

test('an error the engine gives rides in the service line and the account notices as a value: only their own words are asked for', () => {
    const reads = { catalog: 'failed', accounts: 'ok', quota: 'ok' }, error = 'quill: /Users/quill/broken';
    const daemon = (state, extra = {}) => daemonStatusLine({ daemon: { state, ...extra }, reads }).text;
    const said = () => [
        daemon('running', { last_error: error }), daemon('unreachable', { last_error: error }), daemon('running', { ownership_problem: error }),
        daemon('stale', { runtime: { state: 'error', last_error: error } }),
        daemon('unreachable', { last_error: error, runtime: { state: 'update_staged', staged_version: '6.10.0' } }),
        daemon('unreachable', { last_error: error, engine_version: '6.10.0', runtime: { state: 'newer_serving', target_version: '6.9.0' } }),
        serviceBannerLine({}, { wakeError: error }).text,
        daemon('running', { servingMode: 'recovery_only', store: { migration: { phase: 'importing', currentPartition: 'quill-room', completedPartitions: 1, totalPartitions: 2, processedBytes: 1, totalBytes: 2 } } }),
        removeAccountConfirmBody('Quill', 'Codex'),
        vendorCredentialRetainedNotice({ vendorCredentialDisposition: { owner: 'vendor', state: 'left_unchanged', scope: 'os_user' } }, 'Quill', 'Codex'),
    ];
    const { page, asked } = overlaid(() => said().map((line) => `<p>${escapeHtmlAttr(line)}</p>`).join(''));
    assert.deepEqual(page.children.map((node) => node.textContent), said(), 'each sentence reads as it did');
    assert.deepEqual(asked.filter((key) => /quill/i.test(key)), []);
    for (const key of ['Claudexor is running, but {names} were not read{failure}. What those cover is unknown.', 'agents',
        'This daemon home is not managed from here: {problem}', 'Claudexor needs repair: {error}. {next}',
        'Connect retries automatically. Agents were not read.', 'Could not start the agent daemon: {error}',
        'Claudexor is moving its saved data to a new format after its start: {done} of {all} parts, {read} of {size} MiB. It takes no new work until it is ready. This page updates by itself.']) assert.ok(asked.includes(key), `${key} is asked for`);
});

test('a partial refusal is not announced as a dead daemon', () => {
    // The aggregate reports `unreachable` whenever ANY read refused, so the
    // status line printed red "Daemon unreachable" directly above the account
    // rows the same poll had just delivered — the panel contradicting itself,
    // with the false half on top.
    const partial = { daemon: { state: 'unreachable', last_error: 'daemon_unreachable: quota refused', runtime: {} },
                      reads: { catalog: 'ok', accounts: 'ok', quota: 'failed' } };
    const line = daemonStatusLine(partial, {});
    assert.equal(line.tone, 'warn', 'a daemon that answered two reads was called dead');
    assert.ok(!/Daemon unreachable/.test(line.text));
    assert.match(line.text, /[Ss]ubscription limits were not read/,
        'the line must name WHICH facet is missing, not claim everything visible was read');
    assert.match(line.text, /quota refused/, 'the reason the owner needs was dropped');

    // Total silence keeps the hard verdict.
    const silent = { daemon: { state: 'unreachable', last_error: 'handshake failed', runtime: {} },
                     reads: { catalog: 'not_read', accounts: 'not_read', quota: 'not_read' } };
    assert.equal(daemonStatusLine(silent, {}).tone, 'error');
    assert.match(daemonStatusLine(silent, {}).text, /Daemon unreachable/);
});

test('a payload with no unread facets never renders an empty list', () => {
    // The contract declares `daemon` optional, and a payload carrying only a
    // reads block used to take the partial-refusal branch with an EMPTY
    // complement — a sentence that starts with a space and names nothing.
    const noDaemon = { reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' } };
    const line = daemonStatusLine(noDaemon, {});
    assert.ok(!/^\s/.test(line.text), 'the line begins with an empty facet list');
    assert.ok(!/were not read/.test(line.text));
});

const WAKE_STILL_DOWN = {
    daemon: { state: 'stale', engine_version: '3.3.13', runtime: {} },
    config_dir: '/home/agent', harnesses: [], profiles: {}, quota: [],
    reads: { catalog: 'not_read', accounts: 'not_read', quota: 'not_read' },
};
const WAKE_UP = {
    daemon: { state: 'running', engine_version: '3.3.14', runtime: {} },
    config_dir: '/home/agent', harnesses: [], profiles: {}, quota: [],
    reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' },
};

test('a press whose recovery outlasted the wait reads as a recovery, never as a failed start', async () => {
    const { elements, doc, win } = mountSection();
    const priorDoc = globalThis.document;
    const priorWin = globalThis.window;
    globalThis.document = doc;
    globalThis.window = win;
    let statusBody = WAKE_STILL_DOWN;
    const store = createClaudexorStatusStore({
        fetchImpl: async (url, init = {}) => {
            if ((init.method || 'GET') !== 'POST') return fakeResponse(200, statusBody);
            statusBody = { ...WAKE_UP, daemon: { ...WAKE_UP.daemon, servingMode: 'recovery_only' },
                reads: { catalog: 'failed', accounts: 'failed', quota: 'failed' },
                facets: Object.fromEntries(['catalog', 'accounts', 'quota'].map((name) => [name, { error: 'daemon_recovery_only' }])) };
            return fakeResponse(503, { error: 'daemon_recovery_only: still recovering', code: 'daemon_recovery_only' });
        },
        doc,
    });
    const banner = () => elements['agents-service-banner'].textContent;
    try {
        assert.equal(await initHarnessAccounts({ store }), true);
        await store.refresh();
        await wakeDaemon();
        assert.match(banner(), /^Claudexor is recovering after its start/);
        assert.doesNotMatch(banner(), /Could not start the agent daemon|daemon_recovery_only/);
    } finally {
        await destroyHarnessAccounts();
        store.dispose();
        globalThis.document = priorDoc;
        globalThis.window = priorWin;
    }
});

test('the wake is a store method: single-flighted and serialized against the poll in both orders', async () => {
    // Two writers, two orders — now both inside the ONE store, which is what
    // makes the old generation bookkeeping unnecessary. A refresh started
    // during a wake JOINS it (no second GET runs); a wake pressed during a
    // read waits that read out before POSTing, so the wake's daemon-side read
    // causally follows the poll's commit and can never resurrect an older
    // snapshot.
    const events = [];
    let wakeGate = null;
    let readGate = null;
    const store = createClaudexorStatusStore({
        fetchImpl: async (url, init = {}) => {
            if ((init.method || 'GET') === 'POST') {
                events.push('wake-posted');
                if (wakeGate) await wakeGate;
                return fakeResponse(200, WAKE_UP);
            }
            events.push('read');
            if (readGate) await readGate;
            return fakeResponse(200, WAKE_STILL_DOWN);
        },
        doc: { hidden: false, addEventListener() {}, removeEventListener() {} },
    });
    try {
        // Order 1: wake first — a second wake and a refresh both JOIN it.
        let releaseWake;
        wakeGate = new Promise((resolve) => { releaseWake = resolve; });
        const first = store.wake();
        const second = store.wake();
        const joined = store.refresh();
        assert.equal(events.filter((e) => e === 'wake-posted').length, 1, 'the wake is single-flighted');
        assert.equal(events.filter((e) => e === 'read').length, 0,
            'a second reader was started while the wake was in flight');
        releaseWake();
        const [a, b] = await Promise.all([first, second]);
        await joined;
        assert.equal(a.ok, true);
        assert.equal(b.ok, true);
        assert.equal(store.snapshot.daemon.engine_version, '3.3.14', 'the wake reading was committed');
        assert.equal(store.error, '', 'a committed wake reading retires staleness like every read');

        // Order 2: poll first — the wake waits it out before POSTing, and the
        // causally-later wake reading wins.
        events.length = 0;
        wakeGate = null;
        let releaseRead;
        readGate = new Promise((resolve) => { releaseRead = resolve; });
        const slow = store.refresh();
        const late = store.wake();
        assert.deepEqual(events, ['read'], 'the wake POSTed before the in-flight poll finished');
        releaseRead();
        await Promise.all([slow, late]);
        assert.deepEqual(events, ['read', 'wake-posted']);
        assert.equal(store.snapshot.daemon.engine_version, '3.3.14',
            'the wake reading (causally later) did not win');
    } finally {
        store.dispose();
    }
});

test('a wake error reaches the banner and expires only when the daemon is proven up', async () => {
    // Both edges of the same lie. The error must not outlive the daemon coming
    // up on its own (login, delegated run) — but it must also not be wiped by a
    // 200 that REPORTS the daemon still down: the reason the owner asked for
    // then vanishes within one 5s tick, before it can be read. The POST is the
    // store's; the LIFECYCLE (shown, kept, expired on `daemonAnswered`) is the
    // panel's and is what this exercises end to end.
    const { elements, doc, win } = mountSection();
    const priorDoc = globalThis.document;
    const priorWin = globalThis.window;
    globalThis.document = doc;
    globalThis.window = win;
    let statusBody = WAKE_STILL_DOWN;
    let wakeStatus = 503;
    const store = createClaudexorStatusStore({
        fetchImpl: async (url, init = {}) => ((init.method || 'GET') === 'POST'
            ? fakeResponse(wakeStatus, { error: 'claudexord_not_installed: no binary' })
            : fakeResponse(200, statusBody)),
        doc,
    });
    const banner = () => elements['agents-service-banner'].textContent;
    try {
        assert.equal(await initHarnessAccounts({ store }), true);
        await store.refresh();

        // The refusal reaches the owner, verbatim.
        await wakeDaemon();
        assert.match(banner(), /Could not start the agent daemon/i);
        assert.match(banner(), /claudexord_not_installed/);

        // A 200 that says the daemon is STILL down must not erase the reason.
        await store.refresh();
        assert.match(banner(), /Could not start the agent daemon/i,
            'a still-down reading erased the reason the wake failed');

        // The daemon comes up on its own: the error has stopped mattering.
        statusBody = WAKE_UP;
        await store.refresh();
        assert.ok(!/Could not start the agent daemon/i.test(banner()),
            'the stale wake error outlived the daemon that came up anyway');
        assert.equal(banner(), 'Claudexor ready');
        assert.equal(elements['agents-service-version'].textContent, 'engine 3.3.14');
        assert.equal(elements['agents-service-version'].hidden, false);

        // …and a refusal that lands while the daemon is ALREADY answering is
        // moot and never shown (the failure is real; it stopped mattering).
        await wakeDaemon();
        assert.ok(!/Could not start the agent daemon/i.test(banner()),
            'a moot refusal was printed over a daemon that is answering');
    } finally {
        await destroyHarnessAccounts();
        store.dispose();
        globalThis.document = priorDoc;
        globalThis.window = priorWin;
    }
});

test('the refresh button routes the click through the same predicate as its label', async () => {
    // Pinning the predicate alone does not stop the handler from ignoring it —
    // replacing its body with an unconditional wake would leave every pure
    // test green. Drive the real click listener both ways.
    const { elements, doc, win } = mountSection();
    const priorDoc = globalThis.document;
    const priorWin = globalThis.window;
    globalThis.document = doc;
    globalThis.window = win;
    const requests = [];
    let statusBody = WAKE_STILL_DOWN;
    const store = createClaudexorStatusStore({
        fetchImpl: async (url, init = {}) => {
            requests.push(`${init.method || 'GET'} ${url}`);
            if (url.endsWith('/quota/refresh')) return fakeResponse(200, { snapshots: [], absences: [], refreshed_at: null });
            if ((init.method || 'GET') === 'POST') return fakeResponse(200, WAKE_UP);
            return fakeResponse(200, statusBody);
        },
        doc,
    });
    try {
        assert.equal(await initHarnessAccounts({ store }), true);
        await store.refresh();
        const click = elements['btn-harness-refresh'].listeners
            .filter(([type]) => type === 'click').map(([, fn]) => fn).at(-1);
        assert.ok(click, 'the refresh button lost its listener');

        // Daemon asleep -> the press must START it (and the label says so).
        assert.match(elements['btn-harness-refresh'].textContent, /starts the agent daemon/i);
        requests.length = 0;
        await click();
        assert.ok(requests.some((r) => r.startsWith('POST /api/claudexor/wake')),
            'a sleeping daemon was only re-read, so the button could not help');

        // Daemon live (the wake committed an answering reading) -> the press
        // refreshes quota and re-reads status, and the label agrees.
        statusBody = WAKE_UP;
        requests.length = 0;
        await click();
        assert.ok(requests.every((r) => !r.includes('/api/claudexor/wake')),
            'a live daemon was provisioned by a button that says Refresh');
        assert.ok(requests.includes('POST /api/claudexor/quota/refresh'));
        assert.ok(requests.some((r) => r.startsWith('GET ')), 'the live press did not re-read');
        assert.equal(elements['btn-harness-refresh'].textContent, 'Refresh');
    } finally {
        await destroyHarnessAccounts();
        store.dispose();
        globalThis.document = priorDoc;
        globalThis.window = priorWin;
    }
});

test('an unknown auth row refreshes status on the real click, never starts login', async () => {
    const { elements, doc, win, loginButton } = mountInteractiveAccountsSection();
    const priorDoc = globalThis.document;
    const priorWin = globalThis.window;
    const priorFetch = globalThis.fetch;
    globalThis.document = doc;
    globalThis.window = win;
    const requests = [];
    const snapshot = {
        daemon: { state: 'running', engine_version: '3.3.13', runtime: { state: 'ready' } },
        harnesses: [{ id: 'claude', display_name: 'Claude Code' }],
        profiles: {
            profiles: [{
                profile: { harness_id: 'claude', profile_id: 'work', display_name: 'Work', enabled: true },
                status: { availability: 'unknown', verification: 'not_run' },
                identity: {},
            }],
            harnessAccounts: [],
        },
        quota: [],
    };
    // Login uses apiClient/global fetch, not the status store's injected
    // transport. Observe both so a mistaken OAuth launch cannot escape this
    // assertion by taking the other HTTP path.
    globalThis.fetch = async (url, init = {}) => {
        requests.push(`${init.method || 'GET'} ${url}`);
        return fakeResponse(200, { job_id: 'unexpected-login', job: { state: 'failed' } });
    };
    const store = createClaudexorStatusStore({
        fetchImpl: async (url, init = {}) => {
            requests.push(`${init.method || 'GET'} ${url}`);
            return fakeResponse(200, url.includes('?view=quota') ? {
                view: 'quota', profiles: snapshot.profiles, quota: [], quota_absences: [],
                reads: { accounts: 'ok', quota: 'ok' },
            } : snapshot);
        },
        doc,
    });
    const originalRefresh = store.refresh.bind(store);
    let refreshCalls = 0;
    let refreshPromise;
    store.refresh = (...args) => {
        refreshCalls += 1;
        refreshPromise = originalRefresh(...args);
        return refreshPromise;
    };
    try {
        assert.equal(await initHarnessAccounts({ store }), true);
        // Mount starts snapshot-first discovery through the store's internal
        // lazy path, not its public refresh wrapper. Wait for its real reads
        // before finding the row listener rather than awaiting an unset spy.
        await store.refresh();
        await store.observe();
        assert.equal(store.facet('accounts'), 'ok', 'unknown auth is not a failed roster read');
        refreshCalls = 0;
        requests.length = 0;
        const click = loginButton.onclick;
        assert.ok(click, 'the account row lost its login listener');
        click({ defaultPrevented: false });
        await refreshPromise;
        assert.equal(refreshCalls, 1, 'unknown status did not use the shared Refresh path');
        assert.ok(requests.some((request) => request.startsWith('GET ')),
            'Refresh did not re-read status');
        assert.ok(requests.every((request) => !request.startsWith('POST /api/claudexor/login')),
            'unknown status incorrectly started OAuth login');
        assert.match(elements['harness-accounts-groups'].innerHTML, /Login status unknown/);
    } finally {
        destroyHarnessAccounts();
        store.dispose();
        globalThis.document = priorDoc;
        globalThis.window = priorWin;
        globalThis.fetch = priorFetch;
    }
});

test('a login seen online is not un-seen by the re-check running out', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const passed = agyPayload([agyStatus('abroad', { verification: 'passed', verification_reason: undefined })]);
    const unknown = agyPayload([agyStatus('abroad', { verification: 'not_run', verification_reason: undefined })]);
    for (const outcome of ['late accepted', 'late discarded', 'confirmed then unknown']) {
        const confirmed = outcome === 'confirmed then unknown';
        let reads = 0, accounted = 7;
        const store = { accountsKnown: true, snapshot: passed, ticket: () => accounted,
            newer: (name, ticket) => name === 'accounts' && accounted > ticket,
            refresh: () => {
                reads += 1;
                if (confirmed) accounted = 8;
                if (confirmed || reads === 4) {
                    // The last read gives its answer first; an independent roster publication lands while the
                    // check returns its answer to the controller. A discarded roster never advances its ticket.
                    queueMicrotask(() => queueMicrotask(() => {
                        if (outcome !== 'late discarded') accounted += 1;
                        if (confirmed) store.snapshot = unknown;
                    }));
                }
                return Promise.resolve();
            } };
        const host = { innerHTML: '', querySelector: () => null };
        const ctl = createLoginCardController({ host, store, fetchImpl: async () => fakeResponse(200, {
            job_id: 'setup-recheck-abroad', job: { state: 'failed', profileId: 'abroad', outcome: { reason: 'auth_not_ready' } },
        }) });
        try {
            const done = ctl.start('agy', 'abroad');
            await settle();
            for (let attempt = 1; !confirmed && attempt < 4; attempt += 1) {
                assert.match(host.innerHTML, /Confirming the sign-in/);
                t.mock.timers.tick(2500);
                await settle();
            }
            assert.equal(reads, confirmed ? 1 : 4);
            await done;
            assert.match(host.innerHTML, outcome === 'late discarded' ? /Could not confirm the sign-in/ : /Signed in\./, outcome);
        } finally { ctl.detach(); }
    }
});

test('Settings gives its status overlay English, while the login card translates its preparation template', () => {
    const before = currentPayload();
    const version = '3.3.14-fixture';
    const payload = { daemon: { runtime: { state: 'installing', target_version: version } } };
    const key = 'Installing Claudexor {version}…';
    try {
        applyPayload({ language: 'fr', entries: { [key]: { text: 'Installation de Claudexor {version}…' } } });
        assert.ok(daemonStatusLine(payload).text.startsWith(`Installing Claudexor ${version}…`));
        assert.match(loginCardHtml({ harness: 'codex', preparingRuntime: true }, 0, { statusPayload: payload }),
            /data-login-state data-i18n-fmt>Installation de Claudexor 3\.3\.14-fixture…/);
        assert.ok(!pendingMisses().some((miss) => miss.includes(version)));
    } finally { applyPayload(before); }
});

test('the family markup mounts a per-family login host under its header (3=A)', () => {
    const html = harnessFamilyMarkup(
        { harness: 'codex', label: 'Codex CLI', rows: [], status: { tone: 'muted', label: 'x' } },
        {}, { accountsRead: 1 },
    );
    const headIdx = html.indexOf('agent-family-head');
    const loginIdx = html.indexOf('data-family-login="codex"');
    const rowsIdx = html.indexOf('agent-family-rows');
    assert.ok(headIdx > -1 && loginIdx > -1 && rowsIdx > -1);
    // The login card appears where the owner clicked: directly under the
    // family header, above the account rows — not after every family.
    assert.ok(headIdx < loginIdx && loginIdx < rowsIdx);
});

test('a refused facet read keeps the engine stop and heap facts in the service banner', () => {
    const reads = { catalog: 'ok', accounts: 'ok', quota: 'failed' };
    const store = {
        reads,
        facet: (name) => reads[name],
        error: '',
        snapshot: { daemon: { state: 'running', engine_version: '3.22.1', runtime: {},
            last_exit: { classification: 'heap_exhausted', phase: 'serving', exit_signal: 6 },
            memory: { heapUsedBytes: 3 * 2 ** 30, heapLimitBytes: 16 * 2 ** 30 } } },
        loading: false,
        everSettled: true,
        unavailableNote: (facet, { subject = '' } = {}) =>
            statusUnavailableNote(reads[facet], { error: '', facet, subject }),
    };
    const line = serviceBannerLine(store);
    const facts = (view) => Object.fromEntries(view.facts || []);
    assert.match(line.text, /Your subscription limits could not be read/);
    // A refused quota read beside a serving engine is no stop: the stop it recovered from and the heap are
    // Diagnostics, never words of the line (the engine's own state decides, not the line's tone).
    assert.doesNotMatch(line.text, /Last stop|Heap/);
    assert.equal(facts(line)['Last stop'], 'heap exhausted while serving (signal 6)');
    assert.match(facts(line).Heap, /headroom 13\.0 GiB/);
    // A healthy read is ready: the stop it recovered from moves to Diagnostics, once, never twice.
    reads.quota = 'ok';
    const healthy = serviceBannerLine(store);
    assert.equal(healthy.text, 'Claudexor ready');
    assert.equal(facts(healthy)['Last stop'], 'heap exhausted while serving (signal 6)');
    assert.equal(healthy.facts.filter(([label]) => label === 'Last stop').length, 1);
    // Without recorded facts the banner and its Diagnostics carry none.
    reads.quota = 'failed';
    store.snapshot.daemon.last_exit = null;
    store.snapshot.daemon.memory = null;
    const bare = serviceBannerLine(store);
    assert.doesNotMatch(bare.text, /Last stop|Heap/);
    assert.deepEqual(bare.facts.map(([label]) => label).filter((label) => /Last stop|Heap/.test(label)), []);
});

test('daemon status appends observed stop and measured heap without changing readiness', () => {
    const payload = { daemon: { state: 'running', engine_version: '3.22.1',
        last_exit: { classification: 'heap_exhausted', phase: 'serving', exit_signal: 6 },
        memory: { heapUsedBytes: 3 * 2 ** 30, heapLimitBytes: 16 * 2 ** 30 },
    } };
    const line = daemonStatusLine(payload);
    const facts = (view) => Object.fromEntries(view.facts || []);
    assert.equal(line.tone, 'ok');
    // Ready: the stop it recovered from and the heap are Diagnostics, not the verdict's words.
    assert.equal(line.text, 'Claudexor ready');
    assert.equal(facts(line)['Last stop'], 'heap exhausted while serving (signal 6)');
    assert.equal(facts(line).Heap, '3.0 of 16.0 GiB; headroom 13.0 GiB');
    payload.daemon.memory.heapUsedBytes = null;
    assert.equal(facts(daemonStatusLine(payload)).Heap, 'limit 16.0 GiB; use unknown');
    assert.doesNotMatch(JSON.stringify(daemonStatusLine(payload).facts), /headroom|0\.0 of/);
    payload.daemon.memory = null;
    payload.daemon.last_exit = null;
    assert.deepEqual(daemonStatusLine(payload), { tone: 'ok', text: 'Claudexor ready', version: 'engine 3.22.1', facts: [] });
    payload.daemon.state = 'stale';
    payload.daemon.last_exit = { classification: 'unclassified', phase: 'startup', exit_code: 1 };
    assert.match(daemonStatusLine(payload).text, /Last stop: unclassified during startup \(exit code 1\)/);
    // The stop names its own engine and time, so an old engine's crash is not read as the current one's.
    payload.daemon.last_exit = { classification: 'heap_exhausted', phase: 'serving', exit_signal: 6,
        engine_version: '3.22.0', observed_at: '2026-10-07T19:34:11Z' };
    assert.match(daemonStatusLine(payload).text,
        /Last stop: heap exhausted while serving \(signal 6\) · engine 3\.22\.0, seen 2026-10-07 19:34 UTC/);
    // The host writes utc_now_iso(), i.e. an explicit +00:00 offset.
    payload.daemon.last_exit.observed_at = '2026-10-08T13:55:07.625130+00:00';
    assert.match(daemonStatusLine(payload).text, /seen 2026-10-08 13:55 UTC/);
});

// ---------------------------------------------------------------------------
// A provider's page as Settings mounts it (settings_accounts.js draws this frame): the family's rows through their keyed
// repaint (harness_account_rows.js). Where the engine cannot install the program a current read finds absent, a saved
// account's Sign in leaves its row and the family's Add with it (docs/DESIGN.md §7: Check status, the switch and Remove
// stay); once the program is read installed again the same row gets its Sign in back, and the press starts that account.
// ---------------------------------------------------------------------------

test('a provider\'s page drops Sign in while its program cannot be installed, and gives it back wired once it is installed', async (t) => {
    // Put away while the fixture's document still stands: its own teardown, registered next, restores the globals.
    let store = null;
    t.after(() => { destroyHarnessAccounts(); store?.dispose(); });
    const env = setup(t);
    env.document.createElement = (tag) => new Stub(tag);
    env.document.querySelector = (selector) => env.document.body.querySelector(selector);
    const page = new Stub('div');
    page.innerHTML = `<div id="agents-service-banner"></div>
        <div class="settings-toolbar"><button type="button" id="btn-harness-refresh">Refresh</button></div>
        <div id="harness-accounts-error" hidden></div><div id="harness-model-marks-note" hidden></div>
        <div id="harness-accounts-groups" class="agent-family-list"></div><div id="harness-login-card"></div>`;
    env.document.body.appendChild(page);
    page.querySelector('#harness-accounts-groups').offsetParent = page;  // shown: this text-only DOM has no layout
    let installed = true;
    const logins = [];
    const reply = (body) => ({ ok: true, status: 200, json: async () => structuredClone(body) });
    const status = {
        daemon: { state: 'running', engine_version: '3.8.0', runtime: {} }, config_dir: '/tmp/fixture',
        harnesses: [{ id: 'agy', display_name: 'Antigravity' }], quota: [],
        reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' },
        profiles: { profiles: [
            { profile: { harness_id: 'agy', profile_id: 'work', display_name: 'work' }, status: { verification: 'failed' } },
            { profile: { harness_id: 'agy', profile_id: 'home', display_name: 'home' },
                status: { availability: 'unknown', verification: 'not_run' } },
        ] },
    };
    globalThis.fetch = async (url, init = {}) => {
        const path = String(url).split('?')[0];
        if (path === '/api/claudexor/maintenance/harnesses') {
            return reply({ harnesses: [{ harness: 'agy', updateAvailable: 'cannot_tell', newest: { status: 'not_read' },
                operation: null, selection: installed ? { path: '/vendor/agy', version: '1.2.0' } : { path: null, version: null },
                actions: { install: { available: false, reason: 'agy has no installer for this system.', commands: [] } } }] });
        }
        if (path === '/api/claudexor/login' && init.method === 'POST') {
            logins.push(JSON.parse(init.body));
            return reply({ job_id: 'agy-job', job: { state: 'running', phase: 'awaiting_user' } });
        }
        if (path.startsWith('/api/claudexor/login/')) return reply({ job: { state: 'running', phase: 'awaiting_user' } });
        throw new Error(`Unexpected request ${init.method || 'GET'} ${url}`);
    };
    store = createClaudexorStatusStore({ fetchImpl: async () => reply(status), doc: env.document });
    const row = (profile) => page.querySelector(`[data-profile="${profile}"]`);
    const press = (profile) => row(profile)?.querySelector('[data-harness-login]') || null;
    const reread = async () => { await refreshHarnessStatus(); await settle(); };

    await initHarnessAccounts({ store, family: 'agy', path: 'accounts/agy' });
    await reread();
    const work = row('work');
    assert.equal(press('work')?.textContent, 'Sign in', 'a saved account that needs it offers Sign in');
    assert.equal(press('home')?.textContent, 'Check status');
    assert.equal(page.querySelector('[data-family-add]')?.textContent, 'Add account');

    installed = false;
    await reread();
    assert.equal(row('work'), work, 'the keyed repaint keeps the row the owner reads');
    assert.equal(press('work'), null, 'no new Sign in for a program the engine cannot install here');
    assert.ok(work.querySelector('[data-harness-toggle]') && work.querySelector('[data-harness-remove]'), 'its switch and Remove stay');
    assert.equal(press('home')?.textContent, 'Check status', 'Check status stays: it is the shared Refresh path');
    assert.equal(page.querySelector('[data-family-add]'), null, 'nor does the family promise a new account');
    // A press that raced the repaint is the card's to refuse: nothing is sent, and its reason is said where it stands.
    await startLogin('agy', 'work');
    assert.deepEqual(logins, []);
    assert.match(page.querySelector('[data-family-login="agy"]').textContent, /cannot be installed here/);

    installed = true;
    await reread();
    const restored = press('work');
    assert.equal(restored?.textContent, 'Sign in', 'the program read installed gives the same row its Sign in back');
    assert.equal(row('work'), work);
    assert.equal(work.querySelector('.harness-account-extra').children[0], restored, 'in its place, before Remove');
    assert.equal(page.querySelector('[data-family-add]')?.textContent, 'Add account');
    restored.onclick({});
    await settle();
    assert.deepEqual(logins.map((body) => [body.harness, body.profile_id]), [['agy', 'work']], 'and its press signs that account in');
});

test('an open row Google comes to refuse where it runs drops Sign in in place and hands its focus to More, sending nothing (#793)', async (t) => {
    // Put away while the fixture's document still stands: its own teardown, registered next, restores the globals.
    let store = null;
    t.after(() => { destroyHarnessAccounts(); store?.dispose(); });
    const env = setup(t);
    env.document.createElement = (tag) => new Stub(tag);
    env.document.querySelector = (selector) => env.document.body.querySelector(selector);
    const page = new Stub('div');
    page.innerHTML = `<div id="agents-service-banner"></div>
        <div class="settings-toolbar"><button type="button" id="btn-harness-refresh">Refresh</button></div>
        <div id="harness-accounts-error" hidden></div><div id="harness-model-marks-note" hidden></div>
        <div id="harness-accounts-groups" class="agent-family-list"></div><div id="harness-login-card"></div>`;
    env.document.body.appendChild(page);
    page.querySelector('#harness-accounts-groups').offsetParent = page;  // shown: this text-only DOM has no layout
    const sent = [];
    const reply = (body) => ({ ok: true, status: 200, json: async () => structuredClone(body) });
    let current = agyStatus('abroad', { availability: 'unavailable', verification_reason: undefined, detail: 'Session expired.' });
    globalThis.fetch = async (url, init = {}) => {
        const path = String(url).split('?')[0];
        if (init.method && init.method !== 'GET') sent.push(`${init.method} ${path}`);
        if (path === '/api/claudexor/maintenance/harnesses') {
            return reply({ harnesses: [{ harness: 'agy', updateAvailable: 'cannot_tell', newest: { status: 'not_read' }, operation: null,
                selection: { path: '/vendor/agy', version: '1.2.0' },
                actions: { install: { available: false, reason: 'agy has no installer for this system.', commands: [] } } }] });
        }
        throw new Error(`Unexpected request ${init.method || 'GET'} ${url}`);
    };
    store = createClaudexorStatusStore({ fetchImpl: async () => reply(agyPayload([current], { absences: [] })), doc: env.document });
    const reread = async () => { await refreshHarnessStatus(); await settle(); };
    await initHarnessAccounts({ store, family: 'agy', path: 'accounts/agy' });
    await reread();
    const open = page.querySelector('[data-profile="abroad"]');
    const more = open.querySelector('[data-resources]');
    const signIn = open.querySelector('[data-harness-login]');
    assert.equal(signIn?.textContent, 'Sign in', 'an expired login asks for its owner');
    signIn.focus();

    current = agyStatus('abroad');  // the next poll brings Google's refusal
    await reread();
    assert.equal(page.querySelector('[data-profile="abroad"]'), open, 'the keyed repaint keeps the row the owner reads');
    assert.equal(open.querySelector('[data-harness-login]'), null, 'no sign-in changes Google\'s answer');
    assert.equal(env.document.activeElement, more, 'the keyboard lands on that row\'s More, in place');
    assert.match(open.querySelector('.harness-account-main').textContent, /Signed in · Unavailable in this location/);
    assert.ok(open.querySelector('.harness-account-meta').textContent.includes(LOCATION_REFUSAL_SENTENCE), 'Google\'s words, whole');
    assert.equal(open.getAttribute('data-tone'), null, 'a warning in words, not the sign-in tint');
    assert.ok(open.querySelector('[data-harness-toggle]') && open.querySelector('[data-harness-remove]'), 'its switch and Remove stay');
    assert.equal(page.querySelector('[data-family-add]')?.textContent, 'Add account', 'and the family\'s Add');
    // Space still held from the dropped button repeats on More: no press of it. A new press is More's own.
    const key = (repeat) => ({ type: 'keydown', key: ' ', repeat, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } });
    const held = key(true), fresh = key(false);
    more.dispatchEvent(held);
    more.dispatchEvent(fresh);
    assert.deepEqual([held.defaultPrevented, fresh.defaultPrevented], [true, false]);

    current = agyStatus('abroad', { verification: 'passed', verification_reason: undefined, detail: '' });  // recovered
    await reread();
    assert.equal(open.querySelector('[data-harness-login]')?.textContent, 'Sign in again', 'the rare sign-in is back in its place');
    assert.equal(open.querySelector('.harness-account-meta').textContent.includes(LOCATION_REFUSAL_SENTENCE), false);
    assert.equal(env.document.activeElement, more, 'and the keyboard stays where it is');
    assert.deepEqual(sent, [], 'nothing was sent');
});

test('a provider whose own install is already under way starts no second one, and signs in as before once the program is installed', async (t) => {
    // Put away while the fixture's document still stands: its own teardown, registered next, restores the globals.
    let store = null;
    t.after(() => { destroyHarnessAccounts(); store?.dispose(); });
    const env = setup(t);
    env.document.createElement = (tag) => new Stub(tag);
    env.document.querySelector = (selector) => env.document.body.querySelector(selector);
    const page = new Stub('div');
    page.innerHTML = `<div id="agents-service-banner"></div>
        <div class="settings-toolbar"><button type="button" id="btn-harness-refresh">Refresh</button></div>
        <div id="harness-accounts-error" hidden></div><div id="harness-model-marks-note" hidden></div>
        <div id="harness-accounts-groups" class="agent-family-list"></div><div id="harness-login-card"></div>`;
    env.document.body.appendChild(page);
    page.querySelector('#harness-accounts-groups').offsetParent = page;  // shown: this text-only DOM has no layout
    let installed = false;
    let underway = true;
    let refuseRead = false;
    const logins = [];
    const reply = (body) => ({ ok: true, status: 200, json: async () => structuredClone(body) });
    const status = {
        daemon: { state: 'running', engine_version: '3.8.0', runtime: {} }, config_dir: '/tmp/fixture',
        harnesses: [{ id: 'agy', display_name: 'Antigravity' }], quota: [],
        reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' },
        profiles: { profiles: [
            { profile: { harness_id: 'agy', profile_id: 'work', display_name: 'work' }, status: { verification: 'failed' } },
        ] },
    };
    globalThis.fetch = async (url, init = {}) => {
        const path = String(url).split('?')[0];
        if (path === '/api/claudexor/maintenance/harnesses') {
            if (refuseRead) return { ok: false, status: 503, json: async () => ({ error: { code: 'daemon_unreachable', message: 'The engine is not running.' } }) };
            return reply({ harnesses: [{ harness: 'agy', updateAvailable: 'cannot_tell', newest: { status: 'not_read' },
                operation: underway ? { id: 'op-1', state: 'running' } : null,
                selection: installed ? { path: '/vendor/agy', version: '1.2.0' } : { path: null, version: null },
                actions: { install: { available: true, commands: [] } } }] });
        }
        if (path === '/api/claudexor/login' && init.method === 'POST') {
            logins.push(JSON.parse(init.body));
            return reply({ job_id: 'agy-job', job: { state: 'running', phase: 'awaiting_user' } });
        }
        if (path.startsWith('/api/claudexor/login/')) return reply({ job: { state: 'running', phase: 'awaiting_user' } });
        throw new Error(`Unexpected request ${init.method || 'GET'} ${url}`);
    };
    store = createClaudexorStatusStore({ fetchImpl: async () => reply(status), doc: env.document });
    const row = (profile) => page.querySelector(`[data-profile="${profile}"]`);
    const press = (profile) => row(profile)?.querySelector('[data-harness-login]') || null;
    const reread = async () => { await refreshHarnessStatus(); await settle(); };

    await initHarnessAccounts({ store, family: 'agy', path: 'accounts/agy' });
    await reread();
    // The install of this very program is already under way: nothing here may start a second one.
    assert.equal(press('work'), null, 'no Sign in while the program is still being installed');
    assert.equal(page.querySelector('[data-family-add]'), null, 'nor does the family promise a new account');
    assert.ok(row('work').querySelector('[data-harness-toggle]') && row('work').querySelector('[data-harness-remove]'),
        'the row keeps its switch and Remove');
    // A press that raced the repaint is the card's to refuse: nothing is sent, and its reason names the receipt.
    await startLogin('agy', 'work');
    assert.deepEqual(logins, [], 'the sign-in starts no install of its own');
    assert.match(page.querySelector('[data-family-login="agy"]').textContent, /An installation for .* is unresolved/,
        'and it names the unresolved install, not an installer it cannot see');
    assert.doesNotMatch(page.querySelector('[data-family-login="agy"]').textContent, /cannot be installed here/,
        'an install under way is not a platform that cannot install');

    // A refused inventory proves no current absence to install by, and this program's install is still unresolved:
    // the page may not start a second one, and its sentence promises no installer it cannot see.
    refuseRead = true;
    await reread();
    assert.equal(press('work'), null, 'a refused read does not re-open the sign-in');
    assert.equal(page.querySelector('[data-family-add]'), null, 'nor does the family promise a new account');
    assert.ok(row('work').querySelector('[data-harness-toggle]') && row('work').querySelector('[data-harness-remove]'),
        'the row keeps its switch and Remove through the refusal');
    await startLogin('agy', 'work');
    assert.deepEqual(logins, [], 'a press raced into a refused read starts no second install');
    assert.match(page.querySelector('[data-family-login="agy"]').textContent, /An installation for .* is unresolved/,
        'and the refusal names the unresolved install');
    assert.match(page.querySelector('[data-family-login="agy"]').textContent, /program row/,
        'with the program row as where its result is read');
    assert.doesNotMatch(page.querySelector('[data-family-login="agy"]').textContent, /still being installed/,
        'the sentence claims no installer this page cannot see');

    // The program is installed and the read answers again: an ordinary sign-in is still allowed.
    refuseRead = false;
    installed = true;
    await reread();
    const restored = press('work');
    assert.equal(restored?.textContent, 'Sign in', 'an installed program keeps its Sign in');
    restored.onclick({});
    await settle();
    assert.deepEqual(logins.map((body) => [body.harness, body.profile_id]), [['agy', 'work']],
        'and its press signs that account in');
});

test('Settings Connect again follows the local install request before its POST answers', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let store;
    t.after(() => { destroyHarnessAccounts(); store?.dispose(); });
    const env = setup(t);
    env.document.createElement = (tag) => new Stub(tag);
    env.document.querySelector = (selector) => env.document.body.querySelector(selector);
    const page = new Stub('div');
    page.innerHTML = '<div id="harness-accounts-groups"></div><div id="harness-login-card"></div>';
    env.document.body.appendChild(page);
    const reply = (status, body) => ({ ok: status < 300, status, json: async () => structuredClone(body) });
    const job = { jobId: 'setup-followed-001', harness: 'codex', action: 'login', profileId: 'home', transport: 'daemon' };
    const calls = [];
    let answerInstall;
    const install = new Promise(resolve => { answerInstall = resolve; });
    globalThis.fetch = async (url, init = {}) => {
        const path = String(url).split('?')[0], method = init.method || 'GET';
        calls.push(`${method} ${path}`);
        if (path === '/api/claudexor/maintenance/harnesses') return reply(200, { harnesses: [{ harness: 'codex',
            observedAt: '2026-12-16T04:01:00Z', selection: { path: null }, actions: { install: { available: true } } }] });
        if (path === '/api/claudexor/maintenance/operations') return install;
        if (path === '/api/claudexor/login') return reply(409, { error: 'Another sign-in is active', code: 'internal_error',
            context: { active_login: { job_id: job.jobId, profile_id: 'home', transport: 'daemon', state: 'waiting_for_input' } } });
        if (path === `/api/claudexor/login/${job.jobId}`) return reply(200, method === 'DELETE'
            ? { job: { ...job, state: 'cancelled', outcome: { reason: 'cancelled' } } }
            : { job: { ...job, state: 'waiting_for_input' }, deviceCode: { flow: 'chatgpt',
                verificationUrl: 'https://auth.openai.com/codex/device', userCode: 'TEST-1234' } });
        throw new Error(`Unexpected request ${method} ${path}`);
    };
    store = createClaudexorStatusStore({ doc: env.document, fetchImpl: async (url) => {
        calls.push(`GET ${url}`);
        return reply(200, { daemon: { state: 'running' }, harnesses: [{ id: 'codex' }], quota: [], quota_absences: [],
            ...(url.includes('view=quota') ? { view: 'quota' } : {}),
            reads: { catalog: 'ok', accounts: 'ok', quota: 'ok' }, profiles: { profiles: [
                { profile: { harness_id: 'codex', profile_id: 'work' }, status: { verification: 'failed' } },
            ] } });
    } });
    const card = () => page.querySelector('[data-family-login="codex"]');
    const control = (marker) => card().querySelector(`[${marker}]`);
    await initHarnessAccounts({ store, family: 'codex', path: 'accounts/codex' });
    await refreshHarnessStatus();
    await settle();
    await startLogin('codex', 'work');
    t.mock.timers.tick(0);
    await settle();
    assert.ok(control('data-open-signin'), 'the existing job has its own sign-in link');
    await control('data-login-cancel').fire('click');
    await settle();
    const retry = control('data-login-retry');
    assert.equal(retry?.textContent, 'Connect again');

    const before = calls.length;
    assert.equal(familyAction('codex', 'install'), true);
    await settle();
    const expected = ['GET /api/claudexor/maintenance/harnesses', 'POST /api/claudexor/maintenance/operations'];
    assert.deepEqual(calls.slice(before), expected, 'only the install press reads and sends; repaint reads nothing');
    assert.match(control('data-login-refusal-reason')?.textContent || '', /installation .* is unresolved/i);
    assert.equal(control('data-login-retry'), null);
    await retry.fire('click');
    assert.deepEqual(calls.slice(before), expected, 'an old retry cannot start another sign-in');

    answerInstall(reply(400, { error: { code: 'install_refused', message: 'Not started.' } }));
    await settle();
    assert.deepEqual(calls.slice(before), expected);
    assert.equal(control('data-login-refusal-reason'), null);
    assert.equal(control('data-login-retry')?.textContent, 'Connect again', 'a definite refusal releases the local request');
});

test('Accounts puts the certificate refusal and kept environment names together in Diagnostics, without paths or values', () => {
    const status = (extra_ca, other = {}) => daemonStatusLine({ daemon: { state: 'running', engine_version: '3.22.1', extra_ca, ...other } });
    const detailOf = (line) => Object.fromEntries(line.facts)['Extra certificates'];
    const noObservation = status(null);
    assert.equal(detailOf(noObservation), undefined, 'no claim at an attach, after a stop or without a setting');
    const envNames = ['NODE_EXTRA_CA_CERTS', 'CODEX_CA_CERTIFICATE'];
    const given = status({ given: envNames });
    const keptOnly = status({ kept: envNames });
    const givenAndKept = status({ given: [envNames[1]], kept: [envNames[0]] });
    assert.equal(given.tone, 'ok');
    assert.equal(given.text, noObservation.text, 'a successful startup detail stays off the banner');
    for (const line of [given, keptOnly, givenAndKept]) {
        for (const name of envNames) assert.ok(detailOf(line).includes(name), name);
    }
    assert.equal(new Set([given, keptOnly, givenAndKept].map(detailOf)).size, 3, 'pass-through and inherited variables are distinct');

    const raw = '/tmp/synthetic-ca.pem: arbitrary error';
    const unknown = detailOf(status({ refused: raw, given: {}, kept: raw }));
    assert.ok(unknown);
    assert.ok(!unknown.includes(raw));
    assert.equal(detailOf(status({ refused: 'toString' })), unknown, 'unknown codes always get the same fixed fallback');
    const reasons = new Set();
    for (const [code, clue] of [
        ['not_a_full_path', /\b(relative|absolute)\b/i], ['file_unreadable', /\b(readable|permissions?)\b/i],
        ['not_a_certificate_file', /\bPEM\b/], ['unsupported_block', /\bCERTIFICATE\b/], ['byte_order_mark', /\bBOM\b/],
        ['not_plain_certificate', /\b(missing|malformed)\b/i], ['check_unavailable', /\b(check|verify)\b/i],
    ]) {
        const refused = status({ refused: code });
        const detail = detailOf(refused);
        assert.equal(refused.tone, 'warn', code);
        assert.notEqual(refused.text, noObservation.text);
        for (const label of ['Extra certificate bundle', 'Subscriptions', 'Diagnostics', 'Restart Claudexor']) {
            assert.ok(refused.text.includes(label), label);
        }
        assert.match(detail, clue, code);
        assert.notEqual(detail, unknown, code);
        assert.ok(!refused.text.includes(detail) && !detail.includes(code) && !refused.text.includes(code), code);
        reasons.add(detail);
    }
    assert.equal(reasons.size, 7, 'each supported refusal gives its own explanation');

    const refused = 'file_unreadable';
    const path = '/tmp/kept-private-ca.pem';
    const mixed = status({ refused, kept: ['SSL_CERT_FILE', `SSL_CERT_FILE=${path}`], given: [] });
    const mixedDetail = detailOf(mixed);
    assert.ok(mixedDetail.includes(detailOf(status({ refused }))), 'keeping an override cannot hide the refusal');
    assert.match(mixedDetail, /\bSSL_CERT_FILE\b/);
    const untrusted = status({ refused: raw, kept: ['NODE_EXTRA_CA_CERTS', path] });
    assert.ok(detailOf(untrusted).includes(unknown));
    assert.match(detailOf(untrusted), /\bNODE_EXTRA_CA_CERTS\b/);
    for (const line of [mixed, untrusted]) {
        assert.equal(line.tone, 'warn');
        assert.doesNotMatch(line.text, /SSL_CERT_FILE|NODE_EXTRA_CA_CERTS/);
        assert.ok(!detailOf(line).includes(path) && !line.text.includes(path) && !line.text.includes(raw));
    }
    const repair = status({ refused }, { runtime: { state: 'error', last_error: 'engine installation failed' } });
    assert.equal(repair.tone, 'error');
    assert.ok(repair.text.includes('engine installation failed'));
    assert.ok(repair.text.includes('Extra certificate bundle'));
    assert.equal(detailOf(repair), detailOf(status({ refused })));
});
