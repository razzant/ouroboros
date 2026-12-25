// A task card's Files row: one entry per root file or folder, with exact file addresses
// for earlier captures even when the folder's aggregate ZIP cannot be built.
import { taskArtifactArchiveUrl, taskArtifactDownloadUrl, taskWrapUpDocumentUrl } from './api_client.js';
import { isTerminalTaskDetail } from './log_events.js';
import { fmt, tx } from './i18n.js';
import { escapeHtmlAttr, escapeHtmlText as escapeHtml } from './utils.js';
import { formatBytes, number } from './storage_format.js';

const RESULT_FILE_ROWS = 8;
const FOLDER_LIST_PATHS = 20;
const EARLIER_CAPTURE_GAP = 'The earlier capture could not be linked to this run. The shared folder was not captured again. Earlier files may be incomplete.';
const TYPED_CAPTURE_GAPS = { retired_source: 'The workspace capture is unavailable.',
    not_saved_at_stop: 'The changes in the task\'s folder could not be saved when it was stopped.' };
const CAPTURE_GAPS = new Set([EARLIER_CAPTURE_GAP, ...Object.values(TYPED_CAPTURE_GAPS),
    'The task\'s execution files are no longer available. The shared folder was not captured again.',
    'The shared folder was not captured again.',
    'The task was stopped while a session could still be writing in its folder, so the changes are not in the result. They are still in the folder.']);
const FILE_NOTES = new Set(['ready', 'missing', 'failed', 'unavailable', 'download unavailable', 'released', 'checked on download', 'unverified']);

// Display the original bytes as \xNN, not the renderer's replacement glyph.
// Quote literal backslashes so a spelled-out escape can't look like the byte.
export function artifactNameText(name) {
    return name.replace(/[\\\uD800-\uDFFF]/gu, (char) => {
        if (char === '\\') return '\\\\';
        const code = char.charCodeAt(0);
        return code >= 0xDC80 && code <= 0xDCFF
            ? `\\x${(code - 0xDC00).toString(16)}` : `\\u${code.toString(16)}`;
    });
}

function artifactBytes(value) {
    const bytes = Number(value);
    return value === null || value === undefined || value === '' || !Number.isFinite(bytes) || bytes < 0
        ? '' : formatBytes(bytes);
}

// The host's word on one folder's archive (`artifact_archives[name]`): null when it says
// nothing, `{available: false}` when it refuses or no address can be built, else the address
// with the HOST's member count/size and the rows it leaves out.
function folderArchive(taskId, name, archives) {
    const fact = archives && typeof archives === 'object' && Object.hasOwn(archives, name) ? archives[name] : null;
    if (!fact || typeof fact !== 'object') return null;
    const fileCount = Number(fact.files);
    const url = fact.available === true && Number.isInteger(fileCount) && fileCount > 0
        ? taskArtifactArchiveUrl(taskId, name) : '';
    if (!url) return { available: false };
    const size = Number(fact.size);
    const excluded = Number(fact.excluded);
    return {
        available: true, url, fileCount,
        name: typeof fact.name === 'string' && fact.name ? fact.name : `${name}.zip`,
        bytes: fact.size !== null && fact.size !== '' && Number.isFinite(size) && size >= 0 ? size : null,
        excluded: Number.isInteger(excluded) && excluded > 0 ? excluded : 0,
    };
}

/**
 * A root file stays one row; every nested tree is one folder record (name, file count,
 * size, member paths that open under its row). Files from earlier captures open by their exact
 * recorded address in a list of their own, and only there. A stat-only listing says `unverified`. A folder
 * offers its `.zip` only where the host's `artifact_archives` calls it available, with the
 * host's member count/size and `excluded` rows; a folder the host refuses says `no
 * archive`. Wrap up's saved work (`wrap_up_document`) is its own entry, written when downloaded:
 * no file of the count, no size. Reads only host-written fields. null when nothing is named.
 */
export function projectResultArtifacts(taskId, records, archives = null, wrapUp = null) {
    const files = [];
    const folders = new Map();
    for (const row of Array.isArray(records) ? records : []) {
        if (!row || typeof row !== 'object' || row.kind === 'service_output_version') continue;
        const relpath = String(row.relpath || '');
        const parts = relpath.split('/').filter((part) => part && part !== '.');
        const size = Number(row.size);
        const bytes = row.size !== null && row.size !== '' && Number.isFinite(size) && size >= 0 ? size : null;
        const status = String(row.status || '').trim().toLowerCase();
        const historical = row.kind === 'workspace_capture_history';
        const serving = (status === '' || status === 'ready') && !(Array.isArray(row.errors) && row.errors.length)
            && !row.copy_status && !row.released;  // released by the owner in Storage: no download is offered
        let folder;
        if (parts.length > 1) {
            folder = folders.get(parts[0])
                || { name: parts[0], fileCount: 0, bytes: 0, unavailableCount: 0, relpaths: [], archive: null };
            folder.fileCount += 1;
            folder.bytes = folder.bytes === null || bytes === null ? null : folder.bytes + bytes;
            if (!serving) folder.unavailableCount += 1;
            folders.set(parts[0], folder);
            if (!historical) {
                folder.relpaths.push(parts.join('/'));
                continue;
            }
        }
        const name = String(row.name || parts.at(-1) || '');
        if (!name) continue;
        const url = serving && !(folder && (row.release_pending || row.release_unavailable))
            ? taskArtifactDownloadUrl(taskId, name, folder ? relpath : '') : '';
        const unavailable = row.released ? 'released' : serving ? 'download unavailable' : (status || 'unavailable');
        const note = !url ? (historical && unavailable === 'ready' ? 'unavailable' : unavailable)
            : historical ? (row.measured !== false && row.sha256 ? 'checked on download' : 'unverified')
                : (row.measured === false ? 'unverified' : '');
        const file = {
            name, bytes,
            ...(historical ? { historical } : {}),
            note,
            url,
        };
        if (folder) (folder.earlierFiles ??= []).push({ ...file, relpath });
        else files.push(file);
    }
    const dirs = [...folders.values()].sort((a, b) => a.name.localeCompare(b.name));
    for (const folder of dirs) folder.archive = folderArchive(taskId, folder.name, archives);
    const fileCount = files.length + dirs.reduce((sum, folder) => sum + folder.fileCount, 0);
    const wrapUpUrl = taskWrapUpDocumentUrl(taskId, wrapUp);
    const saved = wrapUpUrl ? { wrapUp: { name: wrapUp.name, url: wrapUpUrl } } : {};
    return fileCount || wrapUpUrl ? { files, folders: dirs, fileCount, ...saved } : null;
}

/**
 * Keep one Files row for settled files, saved work or a recorded capture gap. A detail without
 * those facts preserves the row; an explicitly empty list without a gap removes it.
 */
export function syncResultFilesItem(record, detail) {
    if (!record || !isTerminalTaskDetail(detail)) return false;
    const records = Array.isArray(detail.artifacts) ? detail.artifacts : null;
    const captureStatus = detail.workspace_capture?.status || detail.artifact_status;
    const typedGap = TYPED_CAPTURE_GAPS[detail.workspace_capture_gap];
    const gap = detail.workspace_capture_gap === 'not_saved_at_stop'
        || (captureStatus === 'missing' && !detail.workspace_capture?.manifest
            && (typedGap || records?.some((row) => row?.kind === 'workspace_capture_history')));
    if (!records && !detail.wrap_up_document && !gap) return false;
    let view = projectResultArtifacts(record.groupId, records, detail.artifact_archives, detail.wrap_up_document);
    if (gap) {
        view ??= { files: [], folders: [], fileCount: 0 };
        view.captureGap = (typeof detail.artifact_error === 'string' && detail.artifact_error.trim())
            || typedGap || EARLIER_CAPTURE_GAP;
    }
    const manifest = view && records?.find((row) => row?.kind === 'workspace_patch_manifest');
    if (Array.isArray(manifest?.left_out) && manifest.left_out.length) {
        view.leftOut = { rows: manifest.left_out, total: Number(manifest.left_out_total) || manifest.left_out.length };
    }
    const key = `files|${record.groupId}`;
    const index = record.items.findIndex((item) => item.dedupeKey === key);
    const current = record.items[index];
    if (JSON.stringify(current?.resultArtifacts ?? null) === JSON.stringify(view)) return false;
    if (!view) record.items.splice(index, 1);
    else if (current) current.resultArtifacts = view;
    else {
        record.items.push({
            phase: 'result', body: '', fullBody: '', fullRef: '', // resultFilesItemHtml owns its visible label.
            truncated: false, receipt: false, ts: '', sourceTs: String(detail.ts || ''), count: 1,
            dedupeKey: key, lineKey: `files-${String(record.groupId).replace(/[^A-Za-z0-9_-]/g, '-')}`,
            resultArtifacts: view,
        });
    }
    return true;
}

function fileCountText(count, more = false) {
    const words = more ? (count === 1 ? '+{count} more file' : '+{count} more files')
        : (count === 1 ? '{count} file' : '{count} files');
    return fmt(words, { count: number(count), n: count });
}
const metaTail = (parts) => parts.filter(Boolean).map((part) => ` · ${escapeHtml(part)}`).join('');


function fileHtml(file) {
    const label = escapeHtml(artifactNameText(file.relpath || file.name));
    const status = FILE_NOTES.has(file.note) ? tx(file.note) : file.note;
    const note = file.historical ? fmt('earlier capture, {status}', { status }) : status;
    return (file.url ? `<a class="md-link" href="${escapeHtmlAttr(file.url)}" download="${escapeHtmlAttr(file.name)}">${label}</a>` : label)
        + metaTail([artifactBytes(file.bytes), note]);
}

const fileRow = (html) => `<span class="md-li">• ${html}</span>`;

// A folder's row opens the list of its files with a tap, on a phone too. One with nothing but earlier captures is a plain
// row: the list below it names the same files, with their links.
function folderHtml(folder, line) {
    if (!folder.relpaths.length) return fileRow(line);
    const shown = folder.relpaths.slice(0, FOLDER_LIST_PATHS).map((path) => fileRow(escapeHtml(artifactNameText(path))));
    const more = folder.relpaths.length - shown.length;
    if (more > 0) shown.push(`<span class="md-li">${escapeHtml(fmt('… {count} more', { count: number(more) }))}</span>`);
    return `<details class="ui-disclosure md-li"><summary><span>${line}</span></summary><div>${shown.join('')}</div></details>`;
}

function earlierFilesHtml(files) {
    if (!files) return '';
    return `<details class="ui-disclosure md-li"><summary>${escapeHtml(tx('Files from earlier captures'))}</summary>`
        + `<div>${files.map((file) => fileRow(fileHtml(file))).join('')}</div></details>`;
}

// The capture's own names of its kinds, in a person's words; any other reason is shown as the host wrote it.
const LEFT_OUT_REASONS = new Map([
    ['dotenv secret', 'may hold passwords or keys'],
    ['private key material (PEM private-key header)', 'holds a private key'],
    ['junk artifact', 'named like a temporary or system file'],
    ['incidental lockfile: no matching changed manifest found', 'a lock file, and no change of its project file was found'],
    ['a folder with a Git repository of its own: no patch carries it', 'a folder with a Git repository of its own'],
    ['a link to a folder: this patch does not carry it', 'a link to a folder'],
    ['gone or unreadable when the patch was made', 'gone or unreadable when the result was saved'],
    ['same workspace entry as a recovery-only path', 'another name of a file that was kept separately'],
]);

// Files of this task that the host left out of its result by its rules; a tap opens the reasons, on a phone too.
function leftOutHtml({ rows, total }) {
    const name = (row) => artifactNameText(String(row.path)) + (row.files ? ` (${fileCountText(row.files)})` : '');
    const names = rows.slice(0, RESULT_FILE_ROWS).map(name);
    const more = total - names.length;
    if (more > 0) names.push(fmt('… {count} more', { count: number(more) }));
    const why = (reason) => (LEFT_OUT_REASONS.has(reason) ? tx(LEFT_OUT_REASONS.get(reason)) : reason);
    const reasons = rows.map((row) => fileRow(escapeHtml(`${name(row)}: ${why(row.reason)}`)));
    return `<details class="ui-disclosure md-li"><summary>${escapeHtml(
        fmt('Not included in the result: {names}', { names: names.join(', ') }))}</summary><div>${reasons.join('')}`
        + `<span class="md-li">${escapeHtml(tx('Leaving a file out of the result does not delete it from the folder.'))}</span></div></details>`;
}

// Saved work and earlier captures that explain a gap stay reachable ahead of the ordinary file preview.
function resultArtifactsHtml(view, limit = RESULT_FILE_ROWS) {
    const reason = CAPTURE_GAPS.has(view.captureGap) ? tx(view.captureGap) : view.captureGap;
    const gap = reason ? `<span class="md-li">${escapeHtml(reason)}</span>` : '';
    const saved = view.wrapUp
        ? `<span class="md-li">• <a class="md-link" href="${escapeHtmlAttr(view.wrapUp.url)}" download="${escapeHtmlAttr(view.wrapUp.name)}">${escapeHtml(tx('Work saved at Wrap up'))}</a>${metaTail([tx('every saved text')])}</span>`
        : '';
    const rows = [
        ...view.files.map((file) => ({
            files: 1,
            historical: file.historical,
            html: fileRow(fileHtml(file)),
        })),
        ...view.folders.map((folder) => ({
            files: folder.fileCount,
            historical: Boolean(folder.earlierFiles),
            html: folderHtml(folder, (folder.archive?.available
                    ? `<a class="md-link" href="${escapeHtmlAttr(folder.archive.url)}" download="${escapeHtmlAttr(folder.archive.name)}">${escapeHtml(artifactNameText(folder.name))}/</a>`
                    : `${escapeHtml(artifactNameText(folder.name))}/`)
                + metaTail(folder.archive?.available
                    ? [tx('folder'), fileCountText(folder.archive.fileCount), artifactBytes(folder.archive.bytes),
                        folder.archive.excluded ? fmt('{count} not archived', { count: number(folder.archive.excluded), n: folder.archive.excluded }) : '']
                    : [tx('folder'), fileCountText(folder.fileCount), artifactBytes(folder.bytes),
                        folder.unavailableCount ? fmt('{count} unavailable', { count: number(folder.unavailableCount), n: folder.unavailableCount }) : '',
                        folder.archive ? tx('no archive') : ''])) + earlierFilesHtml(folder.earlierFiles),
        })),
    ];
    const earlier = view.captureGap ? rows.filter((row) => row.historical) : [];
    const ordinary = view.captureGap ? rows.filter((row) => !row.historical) : rows;
    const hidden = ordinary.slice(limit).reduce((sum, row) => sum + row.files, 0);
    return gap + saved + [...earlier, ...ordinary.slice(0, limit)].map((row) => row.html).join('')
        + (hidden ? `<span class="md-li">${escapeHtml(fileCountText(hidden, true))}</span>` : '')
        + (view.leftOut ? leftOutHtml(view.leftOut) : '');
}

/** The timeline markup of a Files item (`item.resultArtifacts`, see `syncResultFilesItem`). */
export function resultFilesItemHtml(item) {
    const count = item.resultArtifacts.fileCount;
    return `
        <div class="chat-live-line ${item.phase || 'result'}" data-live-line-key="${escapeHtmlAttr(item.lineKey || '')}" data-result-files data-expanded="0">
            <div class="chat-live-line-head">
                <span class="chat-live-line-title">${escapeHtml(tx('Files'))}</span>
                <span class="chat-live-line-time">${count ? escapeHtml(fileCountText(count)) : ''}</span>
            </div>
            <div class="chat-live-line-body">${resultArtifactsHtml(item.resultArtifacts)}</div>
        </div>
    `;
}

/** Explicit question materials share the retained result artifact address authority. */
export function syncQuestionMaterials(card, records, render = null) {
    if (!records.length || card.querySelector('.chat-quiz-materials')) return;
    const materials = document.createElement('div');
    materials.className = 'chat-quiz-materials';
    for (const item of records) {
        if (!item?.task_id || !item.name || !item.sha256) continue;
        const url = taskArtifactDownloadUrl(item.task_id, item.name);
        if (!url) continue;
        // `label` is the host's finished display text, its backslashes the host's own escapes: shown as stored, never
        // quoted again. Only one still holding a raw surrogate (an older row) takes the file rows' spelling.
        const text = String(item.label || item.name);
        const label = /[\uD800-\uDFFF]/u.test(text) ? artifactNameText(text) : text;
        // Reuse the ordinary file reader and photo preview with only a canonical custody URL.
        const extension = String(item.name).split('.').at(-1).toLowerCase();
        const image = ({ png: 'png', jpg: 'jpeg', jpeg: 'jpeg', gif: 'gif', webp: 'webp', avif: 'avif' })[extension];
        // The retained copy keeps its own name: `msg.filename` below is that name, whose extension selects the
        // reader's type. `saveAs` is the only name offered to save under — the label when nothing in it was escaped
        // or is a path, `item.name` for any other label; an ordinary question keeps the original filename.
        const saveAs = item.label && label === text && !/[\\/\u0000-\u001f\u007f\uD800-\uDFFF]/u.test(text)
            && text.trim() === text && text !== '.' && text !== '..' ? text : item.name;
        const rendered = render?.({ task_id: item.task_id, filename: item.name, size_bytes: item.size,
            download_url: url, mime: image ? `image/${image}` : 'application/octet-stream' }, { displayName: label, saveAs });
        const content = rendered?.querySelector('.message');
        if (content) { materials.append(content); continue; }
        const link = document.createElement('a');
        link.className = 'md-link';
        link.textContent = label;
        link.href = url;
        link.download = saveAs;
        materials.append(link);
    }
    if (materials.children.length) card.append(materials);
}
