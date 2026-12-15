// Dashboard -> Storage -> Free: the heavy files of finished work the mind proposed to release, the owner's choice
// alone (`ouroboros.payload_release`). One row per proposal, nothing chosen to begin with; a finished task can have
// several, each under the task's title: its own words on what can no longer be checked again, every file that goes
// with its role, loss and both sizes, and every ref that stays (report, method, result). The shared confirm dialog is
// the one acknowledgement; only the exact ids chosen here are sent, with `accept_loss`. Pure rendering over
// `view=manual` rows the controller (storage.js) read, and the labelled size of a proposal's result row.

import { fmt } from './i18n.js';
import { escapeHtmlAttr, escapeHtmlText } from './utils.js';
import { formatBytes, isSize, number, plural, whenLabel } from './storage_format.js';

const text = escapeHtmlText;
const attr = escapeHtmlAttr;

/** A proposal row of `view=manual` (anything else belongs to the copies-and-scratch form). */
export const payloadOf = (item) => item?.manual?.payload_release === true;

/** Whether a run's sizes may hold a proposal's logical bytes beside counted ones, so no removal or counted total is
 *  claimed for it: the server says so of a run by hand (`run.includes_payloads`, false for copies alone); a server
 *  without the field keeps the old rule, any run by hand of a plan that offered proposals. */
export const mayIncludePayloads = (free, run) => (typeof run?.includes_payloads === 'boolean' ? run.includes_payloads
    : Array.isArray(run?.groups) && !run.groups.length && free?.pool?.manual?.payloads > 0);

/** A proposal the owner may choose: offered by hand, its files and the refs that stay all named. */
export const payloadKnown = (item) => payloadOf(item) && item.availability === 'manual_discard'
    && typeof item.manual.consequence === 'string' && item.manual.consequence.length > 0
    && Array.isArray(item.manual.files) && item.manual.files.length > 0
    && item.manual.files.every((row) => typeof row?.path === 'string' && isSize(row.bytes))
    && Array.isArray(item.manual.retained) && item.manual.retained.length > 0;

const ROLES = { report: 'Report', method: 'Method', result: 'Result' };
const STAYS = 'History, model requests and answers, reviews, memory, manifests, summaries and patches stay.';
// Why a size is not the space a release frees, said beside the sizes and in the dialog, never as a forecast: blocks a
// file shares with other files stay in use, and two chosen files sharing blocks are each counted in full.
const SHARED = 'Space shared with other files stays in use, so less may be freed.';
export const filesWord = (n) => plural(n, '{n} file', '{count} files');

const hasAllocation = (size) => isSize(size) && size >= 0;

// The on-disk total needs a reading of every file (zero is one); no files, as from a list not read whole, have no size.
function fileSizes(files) {
    if (!files.length) return { bytes: null, allocated_bytes: null };
    return {
        bytes: files.reduce((sum, file) => sum + file.bytes, 0),
        allocated_bytes: files.every((file) => hasAllocation(file.allocated_bytes))
            ? files.reduce((sum, file) => sum + file.allocated_bytes, 0) : null,
    };
}

function sizeWords({ bytes, allocated_bytes }) {
    const size = formatBytes(bytes);
    return hasAllocation(allocated_bytes)
        ? fmt('File size {size} · On disk {allocated}', { size, allocated: formatBytes(allocated_bytes) })
        : fmt('File size {size} · On-disk size unknown', { size });
}

/** What is chosen, over the whole list read: proposals, files and both sizes. */
export function payloadFacts(list, picked) {
    const rows = (list?.complete ? list.items : []).filter((item) => picked?.has(item.id) && payloadKnown(item));
    const files = rows.flatMap((row) => row.manual.files);
    return { rows, count: rows.length, files: files.length, ...fileSizes(files) };
}

// A row's focus and open disclosures are keyed by its id, never its place: a list read again holds them on the same proposal.
function filesList(item, complete) {
    const files = item.manual.files;
    return `<details class="activity-history storage-largest storage-free-paths" data-key="payload-files-${attr(item.id)}">
        <summary data-key="payload-files-${attr(item.id)}-open" data-i18n-fmt="storage.free.payload.files"><span class="ui-caret" aria-hidden="true"></span>${text(plural(files.length, 'Show the file that goes', 'Show the {count} files that go'))}</summary>
        <ul class="storage-largest-list">${files.map((row) => `<li class="storage-largest-item">
            <span class="storage-largest-name storage-free-path" data-i18n-authored>${text(row.path)}</span>
            ${complete ? `<span class="storage-free-why" data-i18n-fmt="storage.free.payload.size">${text(sizeWords(row))}</span>` : ''}
            <span class="storage-free-why" data-i18n-authored>${text(`${row.role} · ${row.loss}`)}</span>
        </li>`).join('')}</ul></details>`;
}

function staysList(item) {
    const refs = item.manual.retained;
    return `<details class="activity-history storage-largest storage-free-paths" data-key="payload-stays-${attr(item.id)}">
        <summary data-key="payload-stays-${attr(item.id)}-open" data-i18n-fmt="storage.free.payload.stays"><span class="ui-caret" aria-hidden="true"></span>${text(fmt('What stays'))}</summary>
        <ul class="storage-largest-list">${refs.map((ref) => `<li class="storage-largest-item">
            <span class="storage-largest-name storage-free-path" data-i18n-authored>${text(ref.path === 'task_result' ? fmt('the task’s own answer') : ref.path)}</span>
            <span class="storage-largest-size" data-i18n-fmt="storage.free.payload.ref">${text(fmt(ROLES[ref.role] || ref.role))}</span>
        </li>`).join('')}</ul>
        <p class="storage-meta" data-i18n-fmt="storage.free.payload.always">${text(fmt(STAYS))}</p></details>`;
}

/** One proposal: the task's title, its size, the author's consequence, then its files and what stays on request. */
export function payloadRow(item, index, picked, held, complete) {
    const choosable = payloadKnown(item);
    const files = choosable ? item.manual.files.length : 0;
    const when = item.manual?.proposed_at ? whenLabel(item.manual.proposed_at) : '';
    return `<li class="storage-free-group" data-free-payload-item="${attr(item.id)}">
        <input type="checkbox" class="ui-checkbox" id="storage-payload-${index}" data-free-manual-pick="${index}" data-key="payload-${attr(item.id)}"${picked.has(item.id) && choosable ? ' checked' : ''}${held || !choosable ? ' disabled' : ''}>
        <label class="storage-free-label" for="storage-payload-${index}" data-i18n-authored>${text(item.name)}</label>
        <p class="storage-free-why" data-i18n-fmt="storage.free.payload.item">${text([
            files && complete ? sizeWords(fileSizes(item.manual.files)) : '',
            files ? filesWord(files) : '', when ? fmt('proposed {when}', { when }) : '',
        ].filter(Boolean).join(' · '))}</p>
        <p class="storage-free-why storage-free-risk" data-i18n-authored>${text(choosable ? item.manual.consequence : fmt('What it would lose could not be read, so it cannot be chosen here.'))}</p>
        ${choosable ? filesList(item, complete) + staysList(item) : ''}
    </li>`;
}

/** The by-hand screen for proposals; `parts` are the copies form's own pieces (head, list status, buttons) and `rows`, the
 *  list's rows: while a count's sizes are read again, those read before it, unsized, so nothing is summed or sent from them. */
export function payloadHtml(free, ui, parts) {
    const list = ui.manual;
    const picked = ui.payloadChosen || new Set();
    const facts = payloadFacts(list, picked);
    const held = parts.held;
    const rows = parts.rows.map((item, index) => [item, index]).filter(([item]) => payloadOf(item));
    const count = rows.filter(([item]) => picked.has(item.id) && payloadKnown(item)).length;
    const pickedWords = fmt('{chosen} of {total} chosen', { chosen: number(count), total: number(rows.length) });
    const sized = list.complete && rows.some(([item]) => payloadKnown(item));  // sizes are drawn: say what they do not promise
    const body = list.complete || parts.rows.length ? `<div class="storage-free-picks">
            <p class="storage-meta" data-i18n-fmt="storage.free.picked">${text(facts.count ? `${pickedWords} · ${sizeWords(facts)}` : pickedWords)}</p>
            ${count ? parts.button('Choose none', 'data-free-manual-none', 'btn-ghost', '', parts.inert(held)) : ''}
        </div>
        <ul class="storage-free-groups storage-free-list">${rows.map(([item, index]) => payloadRow(item, index, picked, held, list.complete)).join('')}</ul>
        ${sized ? `<p class="storage-meta" data-i18n-fmt="storage.free.payload.disk">${text(fmt(SHARED))}</p>` : ''}` : '';
    const go = parts.go(facts.count ? parts.button(plural(facts.files, 'Release {n} file', 'Release {count} files'), 'data-free-payload-go', ui.sending || ui.waiting ? 'btn-default' : 'btn-danger', 'storage.free.payload.go', parts.inert(ui.sending || ui.waiting)) : '');
    return `${parts.head(fmt('Heavy files of finished work'))}
        ${parts.attempt}
        <p class="storage-tray-text">Files finished tasks kept as evidence, such as database snapshots, disks and run data, that the mind proposed releasing. Nothing here starts chosen.</p>
        <p class="ui-status storage-status" data-tone="warn">Releasing deletes exactly the listed files for good: what each could still prove is said beside it. Their reports, methods, results and every task’s history stay.</p>
        ${parts.status}${ui.outdated || ui.postUnknown ? '' : body}
        <div class="storage-actions">${parts.back}${go}</div>`;
}

/** The confirm dialog for the chosen proposals: its confirmation is the owner's acceptance of exactly these losses. It
 *  speaks of the files chosen, never of a number of tasks: two proposals of one task are two rows under one title. */
export function payloadConfirmCopy(list, picked) {
    const facts = payloadFacts(list, picked);
    // A dictionary change must not pick up a later list or selection while the dialog is open.
    const recompose = () => releaseWords(facts);
    return { ...recompose(), danger: true, composed: true, recompose };
}

function releaseWords(facts) {
    const goes = plural(facts.files, 'This deletes the chosen file for good; it cannot be checked again.',
        'This deletes the {count} chosen files for good; they cannot be checked again.');
    return {
        title: 'Release these files?',
        body: `${goes} ${fmt('Reports, methods, results and history stay.')}\n${sizeWords(facts)}. ${fmt(SHARED)}`,
        details: {
            summary: 'Show what goes',
            stacked: true,  // its paths take the dialog's whole measure, on a phone too
            // The label is the host's count and sizes. The value keeps the task's title and its author's consequence as
            // written, then each file that goes on its own line: its exact path and its own two sizes, so a zero reading
            // and a missing one stay apart, and two proposals of one title and equal size differ by what they delete.
            rows: facts.rows.map((item) => ({
                label: `${filesWord(item.manual.files.length)} · ${sizeWords(fileSizes(item.manual.files))}`,
                value: [item.name, item.manual.consequence, ...item.manual.files.map((file) => `${file.path} · ${sizeWords(file)}`)].join('\n'),
                authored: true,
            })),
        },
        confirmLabel: plural(facts.files, 'Release {n} file', 'Release {count} files'),
    };
}

// A result names a proposal by its task's title, which another proposal of that task bears too: its labelled file size
// tells them apart. An outcome row has no `manual` (`kind` names it). Where files went, its `bytes` are theirs, a partial
// release's too (`ouroboros.storage_free._settled`); where none went, the proposal's own. A release still being handed
// over or a record not read may hold either, so that row says none. No size here is space freed.
const WENT = new Set(['removed', 'deleting', 'stuck']);
const STAYED = new Set(['kept', 'failed', 'not_started']);
const UNSETTLED = new Set(['release_pending', 'record_unreadable']);

/** A proposal's result row's size, labelled; `''` where the row cannot say which size its bytes are. */
export function payloadOutcomeSize(item) {
    if (!isSize(item?.bytes) || UNSETTLED.has(item.cause) || !(WENT.has(item.outcome) || STAYED.has(item.outcome))) return '';
    const words = fmt(WENT.has(item.outcome) ? 'Size of moved files: {size}' : 'File size {size}', { size: formatBytes(item.bytes) });
    return `<span class="storage-free-size is-qualified" data-i18n-fmt="storage.free.payload.result">${text(words)}</span>`;
}
