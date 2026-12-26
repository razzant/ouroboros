// Restart Claudexor (Accounts): the owner's one deliberate way to replace the engine process.
//
// The engine belongs to the installation: every program that uses it has its runs on it, so
// the header Restart leaves it alone and this action says, before anything stops, how many
// runs it ends and whose. The flow is preview -> the shared in-app dialog -> restart:
//
//  * the PREVIEW (GET) is passive and typed (`management_contracts.py::ClaudexorRestartPreview`); a count the server
//    could not read is said as unknown, never as zero;
//  * the dialog's body names the runs, the effect on model requests and the pin warning when there is one.
//    The model request count can change before confirmation. The engine versions and runs open under Details;
//  * the RESTART (POST) carries the preview's `token`. When what would end changed in between,
//    the server refuses with the fresh preview and the dialog asks again with those facts;
//  * the status the answer carries is committed by the SHARED store (its single writer).
//
// Pure helpers up top are node-tested without a DOM.

import { writeText } from './kept_rows.js';
import { apiFetch, withinRequestLifetime } from './api_client.js';
import { RESTART_ENDPOINT, STATUS_READ_LIFETIME_MS, enginePhase, restartRefused } from './claudexor_status_store.js';
import { captureQuestionTurn, openConfirmDialog } from './confirm_dialog.js';
import { fmt, tx } from './i18n.js';
import { absoluteTime } from './utils.js';

export const RESTART_LABEL = 'Restart Claudexor';
export const RESTART_BUSY_LABEL = 'Restarting Claudexor…';
const STALE = 'restart_preview_stale';
const DETAIL_RUNS = 12; // the runs a dialog names one by one; the rest are counted

const count = (value) => (Number.isSafeInteger(value) && value >= 0 ? value : null);
const runs = (n) => `${n} run${n === 1 ? '' : 's'}`;

/** Offered once this page has read a daemon that is ours to manage and was ever started. */
export function restartOffered(payload) {
    const daemon = payload?.daemon || {};
    return Boolean(daemon.state) && daemon.state !== 'not_provisioned' && !daemon.ownership_problem;
}

/** The one sentence of fact: how many runs a restart ends and whose they are.
 *  @param {Object} preview — Python contract: `ouroboros/gateway/management_contracts.py::ClaudexorRestartPreview`. */
export function restartFactSentence(preview) {
    const facts = preview?.runs || {};
    const total = count(facts.total);
    const own = count(facts.ouroboros);
    const other = count(facts.other);
    if (preview?.engine?.state === 'not_started') {
        return 'Claudexor has not been started yet, so no runs end. This starts it.';
    }
    if (facts.status === 'known' && total !== null && own !== null && other !== null) {
        return total === 0
            ? 'Claudexor has no runs right now, so restarting it ends none.'
            : `Restarting Claudexor ends ${runs(total)}: ${own} of Ouroboros, ${other} of other programs.`;
    }
    if (facts.status === 'unattributed' && total !== null) {
        return `Restarting Claudexor ends ${runs(total)}. Ouroboros could not read its own run records, `
            + 'so it cannot say whose they are.';
    }
    const reason = preview?.engine?.state === 'serving'
        ? 'Claudexor did not list its runs' : 'Claudexor is not answering, so its runs could not be counted';
    const mine = own === null ? '' : ` Ouroboros's own records hold ${runs(own)} open.`;
    return `${reason}. If it is running, restarting ends every run on it, other programs' included.${mine}`;
}

/** What a restart cuts off besides runs: model requests, from their active and queued counts (anything but a number
 *  is not counted). Silent only when both are known to be none; a count nobody read is no zero. The card of a model
 *  source says the same sentence beside its own Restart (claude_model_source.js). */
export function interruptedRequestsSentence(active, queued) {
    if (active === 0 && queued === 0) return '';
    return count(active) || count(queued) ? 'Restarting stops active and queued model requests.'
        : 'Restarting stops active and queued model requests. The total is unknown.';
}

const engineName = (engine) => (engine?.version
    ? `${engine.version}${engine.build_sha ? ` (${String(engine.build_sha).slice(0, 12)})` : ''}` : '');

// A row that shows an engine, a run or its reason as written (`authored`): the page's own words in it are said here.
const engineRow = (label, engine, otherwise) => (engineName(engine) ? { label, value: engineName(engine), authored: true } : { label, value: otherwise });

function runRow(item) {
    const mine = item.owner === 'ouroboros';
    const since = absoluteTime(item.started_at), state = tx(item.state);
    return {
        label: mine ? 'Ouroboros run' : 'Other program’s run', authored: true,
        value: [item.harness, item.project, since ? fmt('{state} since {time}', { state, time: since }) : state,
            mine && tx(item.kind), mine && item.task_id && fmt('task {id}', { id: item.task_id }), item.run_id]
            .filter(Boolean).join(' · '),
    };
}

/** Everything the dialog shows for one preview. `changed`: the server refused the last one as stale.
 *  @param {Object} preview — Python contract: `ouroboros/gateway/management_contracts.py::ClaudexorRestartPreview`. */
export function restartConfirmCopy(preview, { changed = false } = {}) {
    const engine = preview?.engine || {};
    const facts = preview?.runs || {};
    const calls = preview?.model_calls || {};
    const warnings = (preview?.warnings || []).map((warning) => String(warning?.message || '')).filter(Boolean);
    const items = Array.isArray(facts.items) ? facts.items : [];
    const unlisted = Math.max(0, items.length - DETAIL_RUNS) + (count(facts.items_omitted) || 0);
    // Starting an engine that never ran cuts nothing off.
    const cut = engine.state === 'not_started' ? ''
        : interruptedRequestsSentence(calls.status === 'known' ? calls.active : null, calls.queued);
    // Model-call counts are snapshots, outside the confirmation token.
    const consequence = cut || (engine.state === 'serving'
        ? 'Any model requests active or queued at restart will end.' : '');
    const rows = [
        engine.state === 'serving' ? engineRow('Serving engine', engine.serving, 'version unknown')
            : { label: 'Serving engine', value: engine.state === 'not_started' ? 'not started' : 'not answering' },
        engineRow('Engine this Ouroboros starts', engine.pin, 'unknown'),
        ...(calls.status === 'known' && cut ? [{ label: 'Model calls in flight',
            value: `${calls.active} active, ${count(calls.queued) ?? 'unknown'} queued; they end too` }] : []),
        ...(facts.error ? [{ label: 'Why the runs are not counted', value: String(facts.error), authored: true }] : []),
        ...items.slice(0, DETAIL_RUNS).map(runRow),
        ...(unlisted ? [{ label: 'More runs', value: `${runs(unlisted)} not listed here` }] : []),
    ];
    const ends = facts.status !== 'known' || (count(facts.total) || 0) > 0;
    return {
        title: 'Restart Claudexor?',
        body: [changed ? 'This changed while the question was open.' : '', restartFactSentence(preview),
            consequence, ...warnings].filter(Boolean).join(' '),
        details: { summary: 'Engine and runs', rows },
        confirmLabel: RESTART_LABEL,
        danger: ends || Boolean(cut) || warnings.length > 0,
    };
}

// The phases of a start still on its way, by the engine's typed facts, and what the note adds for each: of a recovery
// nothing, as the status line says it.
const UNDER_WAY = { recovers: '', silent: ' It does not answer yet.' };

/** What the panel says after the restart answered: the stop and the start are separate facts. The server waits a few
 *  seconds for an engine that takes work, so `serving: false` alone is no failed start: `status`, read after the
 *  restart, tells one still on its way from one that is not there; where it does not say, that is not known.
 *  @param {Object} receipt — Python contract: `ouroboros/gateway/management_contracts.py::ClaudexorRestartReceipt`. */
export function restartOutcomeNote(receipt, status = null) {
    const error = receipt?.error ? ': {error}' : '';  // the engine's words, a value of the sentence
    const said = (tone, template) => ({ tone, text: fmt(template, { error: receipt?.error }) });
    const ended = count(receipt?.runs?.total), again = receipt?.stop === 'stopped';
    const phase = receipt?.serving ? 'serves' : enginePhase(status);
    if (receipt?.stop === 'unconfirmed') {
        return ['serves', 'recovers'].includes(phase)
            ? { tone: 'warn', text: 'Claudexor did not confirm that it stopped. An engine is answering; it may be the same process.' }
            : said('error', `Claudexor did not confirm that it stopped${phase ? ', and no engine answers now' : ''}${error}.`);
    }
    if (!phase) {
        return said('warn', `${again ? 'Claudexor stopped.' : 'Claudexor was not running.'} Its new start is not confirmed yet${error}.`);
    }
    if (phase === 'stopped') {
        return said('error', again ? `Claudexor stopped and did not start again${error}.` : `Claudexor did not start${error}.`);
    }
    const started = !again ? 'Claudexor was not running. It is started now.'
        : ended ? `Claudexor restarted. ${runs(ended)} ended.` : 'Claudexor restarted.';
    return phase in UNDER_WAY ? { tone: 'muted', text: `${started}${UNDER_WAY[phase]}` } : { tone: 'ok', text: started };
}

async function readPreview(fetchImpl) {
    return withinRequestLifetime(async (signal) => {
        const resp = await fetchImpl(RESTART_ENDPOINT, { cache: 'no-store', signal });
        const data = await resp.json().catch(() => null);
        if (!resp.ok || typeof data?.token !== 'string' || !data.token) {
            throw new Error(String(data?.error || (resp.ok ? tx('the answer could not be understood') : `HTTP ${resp.status}`)));
        }
        return data;
    }, { lifetimeMs: STATUS_READ_LIFETIME_MS });
}

/**
 * The whole owner flow behind the button. Resolves the note the panel shows (`null` when the
 * owner cancelled): nothing is sent without a confirmation of the preview on screen, and a
 * refused stale preview asks again with the fresh one instead of acting on the old consent.
 * `onBusy(true|false)` brackets the request that actually restarts.
 */
export async function restartClaudexor({ store, fetchImpl = apiFetch, dialogImpl = openConfirmDialog,
    onBusy = () => {} } = {}) {
    let newest = captureQuestionTurn();  // either preview may answer late: what is opened or typed meanwhile is kept
    let preview;
    try {
        preview = await readPreview(fetchImpl);
    } catch (error) {
        const reason = error?.name === 'StateReadEnded' && error.reason === 'expired' ? tx('timed out') : (error.message || error);
        return { tone: 'error', text: fmt('Could not check what a restart would end: {reason}. Nothing was stopped.', { reason }) };
    }
    let asks = newest();
    for (let changed = false; ; changed = true) {
        if (!asks || await dialogImpl({ ...restartConfirmCopy(preview, { changed }), ...asks }) !== true) return null;
        newest = captureQuestionTurn();  // the owner's own yes is the newest press
        onBusy(true);
        let outcome;
        try {
            outcome = await store.restart(preview.token);
        } finally {
            onBusy(false);
        }
        const answer = outcome?.data, receipt = answer?.restart;
        if (receipt) {
            const note = restartOutcomeNote(receipt, answer.status);
            // The former engine is gone, so one that does not serve yet is the new start: its receipt stays to be followed.
            return receipt.serving || receipt.stop === 'unconfirmed' ? note : { ...note, receipt };
        }
        if (outcome?.httpStatus === 409 && answer?.code === STALE && typeof answer.preview?.token === 'string') {
            preview = answer.preview;
            asks = newest();
            if (asks) continue;  // a newer action keeps its own window; the refusal is said below
        }
        const refused = restartRefused(outcome?.httpStatus, answer);
        return { tone: 'error', text: refused
            ? fmt('Claudexor was not restarted: {error}', { error: outcome.error })
            : fmt('The restart did not answer: {error}. Claudexor may have stopped; its status is above.', { error: outcome?.error || { own: 'request failed' } }) };
    }
}

/**
 * The panel's controller: one question and one restart at a time, the button's state and the
 * note of the last outcome (`null` until one exists, when the owner cancels, and once the
 * owner's next action in the section retires it through `clear`). `paint` takes the status the
 * page shows, which also tells how a start its answer left open went on.
 */
export function createRestartController({ store, render = () => {}, onStart = () => {}, onSettled = () => {} } = {}) {
    const view = { asking: false, busy: false, note: null };
    async function run(deps = {}) {
        if (view.asking) return;
        view.asking = true;
        view.note = null;
        onStart();
        render();
        try {
            view.note = await restartClaudexor({ store, ...deps,
                onBusy: (busy) => { view.busy = busy; render(); } });
        } finally {
            view.asking = view.busy = false;
        }
        render();
        onSettled();
    }
    // The note follows the engine's phase through the status reads made anyway; nothing is sent again. A status that
    // failed or does not say keeps the note as it is.
    function follow(payload) {
        const { receipt, tone } = view.note || {};
        const phase = receipt && !store?.error ? enginePhase(payload) : '';
        if (!phase) return;
        view.note = phase === 'stopped' && tone === 'muted'  // the start this note already told of
            ? { tone: 'error', text: 'Claudexor started, then stopped before it was ready. Its status is above.' }
            : restartOutcomeNote(receipt, payload);
        if (phase in UNDER_WAY) view.note.receipt = receipt;
    }
    function paint(button, payload, blocked = false) {
        follow(payload);
        if (!button) return;
        button.hidden = !restartOffered(payload);
        writeText(button, view.busy ? RESTART_BUSY_LABEL : RESTART_LABEL);
        button.disabled = Boolean(view.busy || blocked);
    }
    return { run, paint, clear() { view.note = null; },
        get busy() { return view.busy; }, get note() { return view.note; } };
}
