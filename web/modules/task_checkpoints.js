import { asSent, causeOf } from './context_observation.js';
import { fmt, tr, tx } from './i18n.js';
import { taskArtifactDownloadUrl } from './api_client.js';
import { escapeHtml, escapeHtmlAttr } from './utils.js';
import { statusMarkHtml } from './status_mark.js';

// One row per kind the host writes, in words for a person; a new `checkpoint_kind` without a row here fails
// `web/tests/reason_detail.test.js`. Kinds that only older versions wrote stay for their saved rows.
export const CHECKPOINT_LABELS = {
    context_fit_low_retry: 'Body map shown as its parts and addresses during context-size recovery',
    context_fit_refused: 'Context-size check found no room for results',
    context_fit_route_rebound: 'Context fitted to the model now in use',
    context_fit_physical_mode: 'Context starts in a smaller mode',
    context_view: 'Context inspected',
    context_reclaim_emergency: 'Context shrunk during context-size recovery (no model)',
    context_memory_coarsened: 'Memory shown coarser during context-size recovery',
    context_view_renewed: 'Working view renewed: same task, fresh window',
    context_reclaim_manual: 'Context reclaimed on request',
    context_reclaim_automatic: 'Context reclaimed automatically',
    prompt_prefix_break: 'The request no longer continues the one before: the model reads it again from where they part',
    cost_budget_milestone: 'Cost budget milestone',
    cost_budget_wrapup: 'Cost budget wrap-up',
    time_budget_milestone: 'Time budget milestone',
    intrinsic_pacing: 'Pacing check',
    nanny_economics_reminder: 'Economics reminder',
    nanny_finalization_nudge: 'Finalization nudge',
    budget_scope_paused: 'A spending limit stopped this work',
    service_stop: 'Background service stop',
    services_stopped: 'Background services stopped',
    services_kept: 'Background services kept',
    service_finalization_error: 'Background service cleanup unconfirmed',
    forced_candidate_drift: 'The request for a final answer changed after its price was checked: Ouroboros tries to send it at its new price',
    forced_candidate_unaffordable: 'Not enough budget left to ask for a final answer',
    completion_held: 'Not finished yet: something has to be settled first',
    budget_pause_hold: 'The state of this work cannot be saved or read yet; Ouroboros tries again',
    continuation_tools_changed: 'Tools changed since this work last ran',
    host_state_retired: 'Outdated status notes removed from the context',
    focus_recovery: 'Repeated focus-only rounds replaced by a factual host record (original retained)',
    image_refusal_retry: 'A request with images did not go through',
    media_refusal_retry: 'A request with files did not go through',
    task_input_by_source: 'The task text did not fit whole: Ouroboros has a saved copy to read',
    wake_input_by_source: 'The wake-up overview did not fit whole: Ouroboros has a saved copy to read',
    wake_input_inline: 'The wake-up overview fits whole now',
};

// Why a work stands still before a pause, a sleep or a Resume (`budget_pause._publish_hold`), by its `hold_reason`.
// Every other reason is a record that cannot be saved or read yet, which the kind's own words above say.
const HOLD_LABELS = {
    local_producers_unsettled: 'Waiting until nothing of this work would run unwatched',
    cold_sleep_writers_unsettled: 'Waiting until nothing of this work would run unwatched',
    owner_pause_warm_hold: 'Paused until Resume: its state could not be saved, so it waits as it is',
    ended: 'A stop or a limit interrupted pausing or resuming this work',
};
/** What a `budget_pause_hold` says; '' for any other kind. */
function holdWords(evt) {
    if (evt.checkpoint_kind !== 'budget_pause_hold') return '';
    const reason = evt.ended_by ? 'ended' : evt.hold_reason;
    return Object.hasOwn(HOLD_LABELS, reason) ? HOLD_LABELS[reason] : CHECKPOINT_LABELS.budget_pause_hold;
}

const WAIT_LABELS = {
    launch_lock_wait: ['Waiting for launch.lock', 'launch.lock wait ended', 'launch.lock waits'],
    model_control_wait: ['Waiting for model controls', 'Model control wait ended', 'Model control waits'],
    actor_decision_wait: ['Waiting for the delegated start lock', 'Delegated start wait ended', 'Delegated start waits'],
    usage_lock_wait: ['Waiting for accounting access', 'Accounting wait ended', 'Accounting waits'],
    control_store_wait: ['Waiting for control storage', 'Control storage wait ended', 'Control storage waits'],
    // The Safety Supervisor's check of one tool call; an open one also shows on the closed card's face (chat.js).
    safety_check_wait: ['Checking safety', 'Safety check ended', 'Safety checks'],
};

function waitSeconds(s) {
    if (s < 10) return `${s.toFixed(1)} s`;
    const whole = Math.round(s);
    return whole < 60 ? `${whole} s` : `${Math.floor(whole / 60)} min${whole % 60 ? ` ${whole % 60} s` : ''}`;
}

/** A host wait (admission or a Safety check) is how the host ran, not the turn's work. Its episode
 *  facts, or null for any other checkpoint; the producer still writes both phases of every episode.
 *  Python twin: ``ouroboros/checkpoint_waits.py`` (cases in ``web/tests/fixtures/wait_fold_parity.json``). */
export function waitEpisode(evt = {}) {
    if (!Object.hasOwn(WAIT_LABELS, evt.checkpoint_kind) || !evt.episode_id) return null;
    const elapsed = evt.elapsed_sec;
    return { kind: evt.checkpoint_kind, id: String(evt.episode_id), ended: evt.phase === 'ended',
        elapsed: typeof elapsed === 'number' && Number.isFinite(elapsed) && elapsed >= 0 ? elapsed : null };
}

/** One line for a kind's episodes (id -> {ended, elapsed}): live while one is open, then how many
 *  ended and the longest measured one. */
export function waitFoldLine(kind, episodes) {
    const closed = [...episodes.values()].filter((episode) => episode.ended);
    const [waiting, ended, plural] = WAIT_LABELS[kind];
    const known = closed.map((episode) => episode.elapsed).filter((elapsed) => elapsed !== null);
    const longest = known.length ? waitSeconds(Math.max(...known)) : '';
    const done = closed.length === 1 ? [tx(ended), longest].filter(Boolean).join(' · ')
        : closed.length ? `${tx(plural)} ×${closed.length}${longest ? ` · ${fmt('longest {time}', { time: longest })}` : ''}` : '';
    return [closed.length < episodes.size ? tx(waiting) : '', done].filter(Boolean).join(' · ');
}

/** All of a block's episodes of one kind are ONE receipt row (it never makes a block on its own):
 *  live while an episode is open, then the count and the longest closed one, as measured. Live
 *  frames and history replay land in the same row; an episode seen twice counts once. ``earliest``
 *  (replay) moves the row to an older episode a later-loaded page brings, where live placed it. */
export function foldWaitRow(record, summary, { ts = '', sourceTs = '', earliest = false } = {}) {
    const { kind, id, ended, elapsed } = summary.waitEpisode;
    const folds = record.waitFolds || (record.waitFolds = {});
    const episodes = folds[kind] || (folds[kind] = new Map());
    const seen = episodes.get(id);
    episodes.set(id, { ended: Boolean(seen?.ended) || ended, elapsed: ended ? elapsed : seen?.elapsed ?? null });
    const headline = waitFoldLine(kind, episodes);
    const phase = [...episodes.values()].every((episode) => episode.ended) ? 'result' : 'thinking';
    syncWaitFace(record);
    const index = record.items.findIndex((item) => item.dedupeKey === summary.dedupeKey);
    if (index !== -1) {
        const item = record.items[index];
        const moved = earliest && Date.parse(sourceTs) < Date.parse(item.sourceTs);
        if (item.headline === headline && item.phase === phase && !moved) return { changed: false, index, moved };
        Object.assign(item, { headline, fullHeadline: headline, phase }, moved ? { ts, sourceTs } : {});
        return { changed: true, index, moved };
    }
    record.items.push({ phase, headline, fullHeadline: headline, body: '', fullBody: '', fullRef: '', truncated: false,
        evidenceRef: null, receipt: true, ts, sourceTs, count: 1, dedupeKey: summary.dedupeKey, waitKind: kind,
        lineKey: `wait-${String(summary.dedupeKey).replace(/[^A-Za-z0-9_-]/g, '-')}` });
    return { changed: true, index: -1, moved: false };
}

// Only a Safety check names its wait on a closed card's face: the tool the card shows is waiting on it (owner,
// Track09 A, 9 Nov 2026). Accounting and storage waits stay in Details.
const FACE_WAITS = ['safety_check_wait'];

/** The quiet line under a live card's current action while one of its calls' Safety checks is open: the still mark of
 *  a wait (DESIGN "Subscription waits": no animation or counter), gone once every episode ended or the card finished.
 *  Concurrent checks are one line; the folded Details row keeps each check and the longest. Returns whether it changed. */
export function syncWaitFace(record) {
    const anchor = record?.activityEl;
    if (!anchor?.ownerDocument) return false;
    const open = !record.finished && FACE_WAITS.some((kind) =>
        [...(record.waitFolds?.[kind]?.values?.() || [])].some((episode) => !episode.ended));
    let el = record.waitFaceEl;
    if (!el && !open) return false;
    if (!el) {
        el = record.waitFaceEl = anchor.ownerDocument.createElement('div');
        el.className = 'chat-live-hostwait';
        el.dataset.liveHostwait = '';
        el.setAttribute('role', 'status');
        anchor.after(el);
    }
    const html = open ? `${statusMarkHtml('', { shape: 'still', hue: 'ink' })}<span>${escapeHtml(tx(WAIT_LABELS.safety_check_wait[0]))}</span>` : '';
    if (el.innerHTML === html && el.hidden === !open) return false;
    el.innerHTML = html;
    el.hidden = !open;
    return true;
}

// What a cost crossing measured (the producer's typed `budget_axis`). A row without one comes
// from a historical producer, whose notice was advice: it keeps its kind's label below.
const BUDGET_BOUNDS = {
    in_task_cost_ceiling: 'Cost ceiling',
    whole_work_allowance: 'Whole-work cost allowance',
    hard_tree_cap: 'Task tree cost cap',
    shared_wallet: 'Shared wallet',
};
const usd = (value) => (typeof value === 'number' && Number.isFinite(value) ? value : null);

// The share of the bound spent when the ~80% notice fired, from the numbers the notice itself
// rendered (`deciding_spend_usd` of `base_usd`; the wallet against the headroom it started with).
function spentPercent(evt, wallet) {
    const whole = usd(wallet ? evt.wallet_baseline_usd : evt.base_usd);
    const left = usd(evt.wallet_remaining_known_usd);
    const spent = wallet ? (whole !== null && left !== null ? whole - left : null) : usd(evt.deciding_spend_usd);
    return whole > 0 && spent !== null && spent >= 0 ? Math.round(100 * spent / whole) : null;
}

/** A threshold notice is a fact, so its row states the fact: the bound and the share that
 *  remained or was spent (`''` when the payload does not carry them). */
function budgetCrossingLabel(kind, evt) {
    const milestone = String(evt.milestone || '');
    if (kind === 'time_budget_milestone') return milestone ? fmt('Time budget: {milestone} remaining', { milestone }) : '';
    const label = BUDGET_BOUNDS[evt.budget_axis];
    if (typeof label !== 'string') return '';
    const bound = tx(label);
    const wallet = evt.budget_axis === 'shared_wallet';
    if (kind === 'cost_budget_milestone') return milestone ? fmt(wallet
        ? '{bound}: {milestone} of starting headroom remaining' : '{bound}: {milestone} remaining', { bound, milestone }) : '';
    if (kind !== 'cost_budget_wrapup') return '';
    const spent = spentPercent(evt, wallet);
    if (spent === null) return fmt('{bound}: spend threshold crossed', { bound });
    // An own-calls-only reading is a lower bound against the tree, as the notice itself says.
    const share = evt.spend_basis === 'own_fallback_tree_unknown' ? fmt('at least {share}', { share: `${spent}%` }) : `${spent}%`;
    return fmt(wallet ? '{bound}: {share} of starting headroom spent' : '{bound}: {share} spent', { bound, share });
}

/** Whether this page knows the kind. One it does not know reads "Task checkpoint"; Logs keep its code beside that. */
export const checkpointHasWords = (kind) => Object.hasOwn(CHECKPOINT_LABELS, kind) || Object.hasOwn(WAIT_LABELS, kind);

// Retain only what the timeline's label reads, not the original event.
export function checkpointLabelFacts(evt) {
    return Object.fromEntries(Object.entries({
        checkpoint_kind: evt.checkpoint_kind, checkpoint_number: evt.checkpoint_number, phase: evt.phase,
        cause: evt.cause, book_map: evt.book_map, books: evt.books, effective_mode: evt.effective_mode,
        preferred_mode: evt.preferred_mode, reclaimed_tokens: evt.reclaimed_tokens, status: evt.status,
        reasoning_retired: evt.reasoning_retired && { turns: evt.reasoning_retired.turns },
        milestone: evt.milestone, budget_axis: evt.budget_axis, base_usd: evt.base_usd,
        wallet_baseline_usd: evt.wallet_baseline_usd, wallet_remaining_known_usd: evt.wallet_remaining_known_usd,
        deciding_spend_usd: evt.deciding_spend_usd, spend_basis: evt.spend_basis,
        hold_reason: evt.hold_reason, ended_by: evt.ended_by,
    }).filter(([, value]) => value !== undefined));
}

export function taskCheckpointLabel(evt = {}) {
    const kind = String(evt.checkpoint_kind || '');
    if (Object.hasOwn(WAIT_LABELS, kind)) return tx(WAIT_LABELS[kind][evt.phase === 'ended' ? 1 : 0]);
    if (!kind && Number(evt.checkpoint_number) > 0) {
        return fmt('Checkpoint {number} — periodic self-check', { number: evt.checkpoint_number });
    }
    if (kind === 'context_reclaim_emergency' && evt.cause === 'output_exhaustion') {
        return tx('Source-address recovery after empty length-limited replies (no model)');
    }
    if (kind === 'context_fit_low_retry' && evt.book_map) {  // written while the retry is prepared, before any send
        const shortened = { body_map: 'Body map shortened to its parts and addresses',
            development_map: 'Development map shortened to its chapter list',  // a row from before the resident Body Map
            architecture_map: 'Architecture map shortened to its chapter list',
            design_bible: 'Design bible shortened to its map' }[evt.book_map] || 'A map shortened';
        return fmt('Preparing a smaller request: {shortened}', { shortened: tx(shortened) });
    }
    if (kind === 'context_fit_low_retry' && evt.books !== 'body_map') {  // a row from when whole books rode Max, or older
        return tx('Books shown as chapter navigation during context-size recovery');
    }
    if (kind === 'context_fit_physical_mode') {  // the start's recorded reason, in the Context capsule's words
        // A row of 17-22 Nov named Low under the owner's Max as Max with chapter maps: it reads as Low (`asSent`).
        const { applied } = asSent({ applied: evt.effective_mode, books: evt.books });
        const why = causeOf({ preferred_at_send: evt.preferred_mode, applied, books: evt.books, cause: evt.cause }, evt.preferred_mode);
        if (why && evt.cause === 'after_start') return why;  // a route change after the start: not how it started
        const label = fmt(CHECKPOINT_LABELS[kind]);  // in the language of the capsule's sentence beside it
        return why ? `${label}. ${why}` : label;
    }
    const folded = Number(evt.reclaimed_tokens);
    if (kind === 'prompt_prefix_break' && evt.reasoning_retired) {
        const turns = evt.reasoning_retired.turns;
        return fmt(turns === 1 ? 'Earlier reasoning not replayed ({n} turn)' : 'Earlier reasoning not replayed ({n} turns)', { n: turns });
    }
    if (kind === 'context_view' && evt.status === 'applied' && folded > 0) {
        return fmt('Ouroboros folded its context (−{count} tokens)', { count: folded.toLocaleString('en-US') });
    }
    return budgetCrossingLabel(kind, evt) || tx(holdWords(evt) || (checkpointHasWords(kind) ? CHECKPOINT_LABELS[kind] : 'Task checkpoint'));
}

/** Same typed receipt for Details (live and replay) and Logs. No process control or diagnostic text. */
export function serviceCheckpointFacts(evt = {}) {
    const stop = evt.service_stop;
    if (evt.checkpoint_kind !== 'service_stop' || !/^launch-[0-9a-f]+$/.test(stop?.launch_id || '')) return null;
    const process = stop.process?.state === 'stopped' ? tr('service.stop.stopped', 'Stopped')
        : tr('service.stop.unconfirmed', 'Stop unconfirmed');
    const code = Number.isInteger(stop.process?.returncode)
        ? fmt('service.stop.exit_code', { code: stop.process.returncode }, 'exit {code}') : '';
    const states = { saved: 'saved', retained: 'retained', unavailable: 'unavailable', unknown: 'unknown',
        failed: 'not saved', partial: 'partially saved', pending: 'not captured yet' };
    const word = (state) => tr(`service.stop.state.${state}`, Object.hasOwn(states, state) ? states[state] : 'unknown');
    const outputs = Array.isArray(stop.outputs) ? stop.outputs : [];
    const lines = [[process, code].filter(Boolean).join(' · '),
        fmt('service.stop.journal', { state: word(stop.journal?.state) }, 'Journal: {state}'),
        ...outputs.map((row) => `${row.name}: ${word(row.state)}`)];
    const links = outputs.flatMap((row) => Array.isArray(row.files) ? row.files : []).filter((file) => {
        const known = taskArtifactDownloadUrl(evt.task_id, file.path);
        return known && file.download_url === known;
    });
    const full = lines.join('\n');
    return { launchId: stop.launch_id, headline: `${taskCheckpointLabel(evt)} · ${stop.name}`,
        body: full.length > 400 ? `${full.slice(0, 399)}…` : full, full, links };
}

/** The chat card's row for a launch's service-stop checkpoint: the typed receipt above as the
 *  timeline renders it — info phase, body and full text, one dedupe key per launch, the
 *  card-row revision it orders by, the stop facts with the launch's own links — or null for
 *  any other checkpoint, which keeps the generic view (log_events.summarizeChatLiveEventView). */
export function serviceStopCardRow(evt = {}) {
    const stop = serviceCheckpointFacts(evt);
    if (!stop) return null;
    return {
        phase: 'info', headline: stop.headline, body: stop.body, fullBody: stop.full,
        visible: true, promote: false, terminal: false, human: false, receipt: true,
        dedupeKey: `cardrow|service-stop:${stop.launchId}`,
        cardRowRevision: evt.card_row_revision, serviceStop: stop,
        hostProjection: { checkpoint: { checkpoint_kind: 'service_stop', task_id: evt.task_id, service_stop: evt.service_stop } },
    };
}

export function serviceOutputLinksHtml(links = []) {
    return links.map(({ name, download_url: href }) => `<p class="chat-live-line-evidence service-stop-output"><a class="md-link" href="${escapeHtmlAttr(href)}" download="${escapeHtmlAttr(name)}">${escapeHtml(name)}</a></p>`).join('');
}

/** Threshold crossings key by bound; waits by episode and phase; a pause's holds by their words; other checkpoints by number or round. */
export function taskCheckpointIdentity(evt = {}) {
    if (Object.hasOwn(WAIT_LABELS, evt.checkpoint_kind)) return `${evt.episode_id || evt.ts || ''}:${evt.phase}`;
    if (holdWords(evt)) return `${evt.pause_id || ''}:${holdWords(evt)}`;
    if (evt.milestone || evt.budget_axis) return `${evt.budget_axis || ''}:${evt.milestone || ''}`;
    if (evt.book_map) return `${evt.round || ''}:${evt.book_map}`;  // two maps of one round stay two rows
    return evt.checkpoint_number || evt.round || '';
}

export function checkpointHasProgressRow(evt = {}) {
    // These exact producer paths already emit a visible host progress note.
    return (!evt.checkpoint_kind && Number(evt.checkpoint_number) > 0)
        || (['image_refusal_retry', 'media_refusal_retry'].includes(evt.checkpoint_kind) && ['answered', 'failed'].includes(evt.outcome))
        || (evt.checkpoint_kind === 'context_reclaim_manual'
            && ['checkpoint_failed', 'summarizer_failed', 'binding_mismatch'].includes(evt.status));
}
