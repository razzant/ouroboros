import { machineWords, plainCauseText } from './utils.js';
import { fmt, tr } from './i18n.js';

// Twin of supervisor.cancel_publication.cancel_cause_clauses. IDs stay in
// cancel_origin/lineage details; a compact sentence never guesses an actor.
export const CANCEL_SOURCE_PHRASES = {
    "server_shutdown": "Server shutdown",
    http_single: 'Stopped from the app (Stop now)',
    http_cascade: 'Stopped from the app (Stop now)',
    http_graceful: 'Stopped from the app (Wrap up)',
    cascade_descendant: 'Stopped with the task tree it belongs to',
    owner_restart: 'Stopped by the Restart command',
    snapshot_restore: 'The server stopped while this task was still running',
    agent_tool: 'Stopped by Ouroboros',
    peer_letter_cancel: 'Stopped by the Ouroboros that sent this letter',
    silence_resolved: 'Silence check withdrawn: the observed work no longer needed it',
    work_finished: 'Closed with the work it helped',
    deadline_close: 'Closed after deadline expired',
};
// The English control word each app-stop phrase names (owner decision: these five words stay English).
export const CANCEL_CONTROL_WORDS = { http_single: 'Stop now', http_cascade: 'Stop now', http_graceful: 'Wrap up' };
// Twin of CANCEL_SOURCE_LABELS: a producer's own fixed label restates its phrase.
export const CANCEL_SOURCE_LABELS = {
    http_graceful: 'owner requested finalize-then-stop',
    owner_restart: 'Owner restart',
    snapshot_restore: 'server_shutdown',
    work_finished: 'the work it helped has ended',
    deadline_close: 'the deadline expired',
};
// Twin of CANCEL_REASON_MAX_CHARS / CANCEL_REASON_PREVIEW_NOTE: the record keeps
// the whole reason, so a shortened clause names itself a preview.
export const CANCEL_REASON_MAX_CHARS = 160;
export const CANCEL_REASON_PREVIEW_NOTE = ' (preview; the full reason is kept with the task)';

function reasonPreview(value) {
    const whole = plainCauseText(value, 0);
    const shown = plainCauseText(value, CANCEL_REASON_MAX_CHARS);
    return shown === whole ? shown : `${shown} ${tr('cancel.reason_preview_note', CANCEL_REASON_PREVIEW_NOTE.trim())}`;
}

export function cancelCauseClauses(origin, record = {}) {
    const source = String(origin.source || '');
    const asked = String(origin.requested_by || '');
    const self = String(record.task_id || record.id || record.subagent_task_id || '');
    const parent = String(record.parent_task_id || '');
    const root = String(record.root_task_id || '');
    const actor = origin.request_origin?.kind === 'agent_task' ? String(origin.request_origin.task_id || '') : '';
    // Ouroboros's own cancel_task stamps the run that asked, not a swept root, so there the relation is
    // the asker's. A deadline Close is never "with" its parent or ancestor: only its typed actor — the
    // record's own direct parent — proves "Requested by its parent task"; otherwise it states no
    // relation, and an actor that is not the parent still names a task without claiming lineage.
    const closed = source === 'deadline_close';
    const asker = source === 'agent_tool' || (closed && Boolean(actor) && actor === asked && asked === parent);
    const relation = asked && asked !== self && asked === parent
        ? (asker ? tr('cancel.relation.requested_by_parent', 'Requested by its parent task')
            : closed ? '' : tr('cancel.relation.stopped_with_parent', 'Stopped with its parent task'))
        : asked && asked !== self && parent && asked === root
            ? (asker ? tr('cancel.relation.requested_by_ancestor', 'Requested by an ancestor task')
                : closed ? '' : tr('cancel.relation.stopped_with_ancestor', 'Stopped with an ancestor task'))
            : '';
    const stated = String(origin.reason || '');
    const label = Object.hasOwn(CANCEL_SOURCE_LABELS, source) ? CANCEL_SOURCE_LABELS[source] : null;
    const control = origin.stop_policy === 'immediate' ? 'Stop now'
        : origin.stop_policy === 'finalize_then_cancel' ? 'Wrap up' : CANCEL_CONTROL_WORDS[source];
    // The English phrases stay the source (twin of the Python table); an install language reads
    // them by code (web/modules/i18n.js). The five task-control words stay English by decision:
    // a phrase that names one carries it as an operand the translation cannot touch. A source
    // with no phrase stays raw in every language.
    return [
        Object.hasOwn(CANCEL_CONTROL_WORDS, source)
            ? fmt('Stopped from the app ({control})', { control })
            : Object.hasOwn(CANCEL_SOURCE_PHRASES, source) ? tr(`cancel.source.${source}`, CANCEL_SOURCE_PHRASES[source]) : source,
        stated.split(/\s+/).filter(Boolean).join(' ') === label ? '' : reasonPreview(stated),
        origin.scope === 'cascade' ? tr('cancel.scope_cascade', 'this task and its sub-tasks') : '',
        relation,
        actor && !(asker && relation && actor === asked) ? tr('cancel.relation.requested_by_task', 'Requested by a task') : '',
    ];
}

// [command, ending] of a record of the owner-stop rail; twin of owner_stop.owner_stop_ending. The
// command is the typed stop its terminal carries (cancel_origin.stop_policy); the ending is 'stop'
// for Stop now and for a Wrap up without a final answer, 'summary' otherwise (older records too).
export function ownerStopEnding(record = {}) {
    const policy = String(record.cancel_origin?.stop_policy || '');
    const command = policy === 'immediate' ? 'stop_now' : policy === 'finalize_then_cancel' ? 'wrap_up' : '';
    const reason = String(record?.reason_code || '');
    if (reason === 'provider_unavailable' && command === 'stop_now'
        && record.cancel_origin?.control_reason === 'owner_stopped_direct_chat_turn') return [command, 'stop'];
    if (reason !== 'owner_requested_finalization') return ['', ''];
    const unanswered = command === 'wrap_up' && String(record.outcome_axes?.execution?.status || '') === 'failed';
    return [command, command === 'stop_now' || unanswered ? 'stop' : 'summary'];
}

// What became of a stop, one record of the cancel ledger at a time (ouroboros/cancel_intents.py `event`, its row in the
// supervisor log): each in its own words, never one label for all; a refusal says what was refused. [phase, English,
// diagnosed: its `error` is the host's own diagnostic, ids inside, for its opened row]; a record this client does not
// know keeps its own name. The control words stay English operands, as above.
const STOP_RECORDS = {
    requested: ['info', 'Stop requested'],
    already_settled: ['info', 'Stop requested after the task had ended'],
    claimed: ['info', 'Stop picked up'],
    claim_refused: ['warn', 'Stop not picked up: refused'],
    claim_released: ['warn', 'Stop handed back'],
    claim_release_refused: ['warn', 'Stop not handed back: refused'],
    cascade_settle_deferred: ['info', 'Stop pending until everything it covers has stopped'],
    settle_refused: ['warn', 'Stop not completed: refused'],
    finalize_control_drained: ['info', 'The task got the request to wrap up'],
    scope_narrow_refused: ['warn', 'Narrower stop refused: its subagents stop too'],
    retry_lineage_refused: ['warn', 'Stop refused: which attempt to stop could not be read', true],
    projection_corrupt_refused: ['warn', 'Stop refused: the stop records could not be read', true],
};
// A settled record says its outcome (cancel_intents.py SETTLED_*, and withdraw_intent's own): only a cancellation
// completed the stop. A withdrawn closure stopped nothing; an outcome this client does not know is said by its name.
const SETTLED_OUTCOMES = {
    cancelled: ['ok', 'Stop completed'],
    already_settled: ['info', 'Stop closed: the task had already ended'],
    not_found: ['info', 'Stop closed: nothing to stop was found'],
    withdrawn: ['info', 'Stop withdrawn: the task was not stopped'],
};
// The watchdog's own read of the stop records (cancel_intents.active_intents, its `op`) refuses no stop: it failed.
const STOP_RECORD_READS = new Set(['active_intents', 'active_intents_row']);
const UNREAD_STOP_RECORDS = ['warn', 'The stop records could not be read', true];
const own = (table, key) => (Object.hasOwn(table, key) ? table[key] : null);

/** A stop record's row in Logs, `{ phase, headline, meta, subject, diagnosed }`: `subject` is the task it is about (a
 *  subtree snapshot's is its root, `root_task_id`, read for this row alone); `diagnosed`, whether its `error` is the
 *  host's diagnostic, said where the row opens. Its ids stay in its record. */
export function stopRecordView(evt = {}) {
    if ((evt.type || evt.event) === 'task_cancel_subtree_snapshot') {
        const n = Number.isSafeInteger(evt.descendant_count) ? evt.descendant_count
            : Array.isArray(evt.descendant_task_ids) ? evt.descendant_task_ids.length : 0;
        return { phase: 'info', subject: String(evt.root_task_id || ''),
            headline: n === 0 ? tr('logs.stop.snapshot', 'Stop recorded for a task')
                : n === 1 ? tr('logs.stop.snapshot_one', 'Stop recorded for a task and its subagent')
                    : fmt('Stop recorded for a task and its {count} subagents', { count: n, n }),
            meta: [evt.resweep ? tr('logs.stop.snapshot_again', 'some were already stopping') : ''] };
    }
    const event = String(evt.event || ''), outcome = String(evt.outcome || '');
    const read = event === 'projection_corrupt_refused' && STOP_RECORD_READS.has(String(evt.op || ''));
    const known = event === 'settled' ? own(SETTLED_OUTCOMES, outcome) : read ? UNREAD_STOP_RECORDS : own(STOP_RECORDS, event);
    const code = event === 'settled' ? `settled_${outcome}` : read ? 'records_unread' : event;
    const headline = event === 'stop_policy_hardened' ? fmt('{wrap} turned into {stop}', { wrap: 'Wrap up', stop: 'Stop now' })
        : event === 'scope_recorded' ? (evt.scope === 'cascade' ? tr('logs.stop.scope_cascade', 'Stop covers its subagents too')
            : tr('logs.stop.scope_single', 'Stop covers this task alone'))
            : known ? tr(`logs.stop.${code}`, known[1])
                : event === 'settled' ? fmt('Stop closed: {outcome}', { outcome: machineWords(outcome || 'unknown') })
                    : fmt('Stop record: {event}', { event: machineWords(event || 'unknown') });
    return { phase: known?.[0] || 'info', subject: String(evt.task_id || ''), headline, meta: [], diagnosed: Boolean(known?.[2]) };
}
