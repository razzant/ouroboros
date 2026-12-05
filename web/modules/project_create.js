// New Project dialog + project row actions (v6.59.0, Phase 3).
//
// One modal, four sources (quiz-approved UX): file-less | genesis (fresh managed
// folder) | attach an existing folder (server-side directory browser — works in
// web/Docker where no native picker exists; optional init_git attach-snapshot)
// | clone a git URL (server-side, typed auth_required). The dialog carries the
// honest trust line: attaching gives the agent write+shell in that folder
// (notification model — attaching IS the grant; no second confirmation).
// "No folder" is sent as the owner's recorded choice (`no_folder`): the project keeps none until one is chosen in
// its Working folder… dialog (project_folder.js), whose folder browser this dialog shares.
import { openConfirmDialog } from './confirm_dialog.js';
import { fmt, translateNow } from './i18n.js';
import { fluentIcon } from './page_icons.js';
import { SERVER_HELP_EXTERNAL, createNewProjectDestinations } from './project_create_destinations.js';
import { mountFolderBrowser, openProjectFolderDialog } from './project_folder.js';
import { copyProjectPermalink, openServerDestination } from './server_projects.js';
import { createStatusMark, paintStatusMark } from './status_mark.js';
import { errorWords, setResult } from './ui_primitives.js';
import { bindDialogFocus, bindMenu } from './ui_interactions.js';

// Mirrored from the frozen backend PROJECT_NAME_MAX contract.
const PROJECT_NAME_MAX = 80;
// A working folder's short name in the choice, and the line said under the choice for the chosen one only (U025).
const SOURCES = [
    ['fileless', 'No folder', 'A chat and research project with no folder of its own: tasks work in their own temporary area.'],
    ['genesis', 'New folder', 'A new folder with a fresh Git repository, under the projects folder.'],
    ['attach', 'Existing folder…', 'A folder on this computer; Git is optional.'],
    ['clone', 'Clone from Git…', 'A copy of a repository, cloned from its Git URL.'],
];
// A failure's owner words: a typed refusal says what to do; anything else is errorWords' (the raw text in Details).
const failureWords = (e) => (e?.body?.error_code === 'auth_required'
    ? { text: 'This repository needs credentials. Set up Git access on this computer, then try again.', tone: 'danger',
        details: errorWords(e).details }
    : errorWords(e));

export function openNewProjectDialog({
    apiClient,
    onCreated,
    storage,
    openDestination = openServerDestination,
    serverHost = '',
    inAppServerView = null,
    initialLocation = 'local',
    computers = null,
    subscribeComputers = null,
    refreshComputers = null,
    stateSnapshots = null,
    readComputers = null,
    refreshState = null,
    openEngineSettings = null,
    win = globalThis.window,
}) {
    const maxNameLength = PROJECT_NAME_MAX;
    const hostLabel = String(serverHost || '').trim();
    return new Promise((resolve) => {
        const backdrop = document.createElement('div');
        backdrop.className = 'ui-modal-backdrop new-project-backdrop';
        const openGlyph = fluentIcon('open', 14, 'regular');
        backdrop.innerHTML = `
            <div class="ui-modal new-project-dialog" role="dialog" aria-modal="true" aria-labelledby="new-project-title">
                <div class="ui-modal-head">
                    <h3 id="new-project-title" data-np-title>New project</h3>
                </div>
                <div class="ui-modal-body">
                    <div class="new-project-location ui-field">
                        <span id="new-project-location-label">Where</span>
                        <div class="ui-segment-group" role="radiogroup" aria-labelledby="new-project-location-label" data-np-location></div>
                    </div>
                    <div class="new-project-local" data-np-local>
                        ${hostLabel ? '<p class="ui-field-help" data-np-server-context></p>' : ''}
                        <label class="new-project-field ui-field">
                            <span>Name</span>
                            <input class="files-modal-input ui-control" data-np-name name="project-name" type="text" placeholder="My project" maxlength="${maxNameLength}">
                        </label>
                        <fieldset class="new-project-sources new-project-field">
                            <legend>Working folder</legend>
                            <div class="new-project-source-choices">${SOURCES.map(([value, label], index) => `
                                <label><input class="ui-radio" type="radio" name="np-source" value="${value}"${index ? '' : ' checked'}> ${label}</label>`).join('')}
                            </div>
                            <p class="ui-field-help" data-np-help>${SOURCES[0][2]}</p>
                        </fieldset>
                        <div class="new-project-attach" data-np-attach hidden>
                            <div data-np-browser></div>
                            <div class="ui-field">
                                <label class="local-toggle ui-field-inline">
                                    <input class="ui-checkbox" type="checkbox" name="project-init-git" data-np-initgit aria-describedby="new-project-init-git-help">
                                    Initialize Git and commit current files
                                </label>
                                <p class="ui-field-help" id="new-project-init-git-help">If this folder is not a Git repository yet, creates one and saves a snapshot of the current files using a local author identity. An existing repository is left as it is.</p>
                            </div>
                        </div>
                        <div data-np-clone hidden>
                            <label class="new-project-field ui-field">
                                <span>Git URL</span>
                                <input class="files-modal-input ui-control" data-np-giturl name="project-git-url" type="text" placeholder="https://github.com/user/repo.git or git@github.com:user/repo.git">
                            </label>
                        </div>
                        <p class="new-project-trust-note" data-np-trust hidden>
                            The agent gets <strong>read, write and shell</strong> in this folder when working on this project's tasks.
                        </p>
                        <div class="new-project-error ui-result" data-np-error role="alert"></div>
                    </div>
                    <div class="new-project-engine" data-np-engine hidden></div>
                    <div class="new-project-server" data-np-server hidden>
                        <label class="new-project-field ui-field">
                            <span>Server address or project link</span>
                            <input class="files-modal-input ui-control" data-sp-input name="server-destination" type="url" placeholder="https://server.example or copied project link">
                        </label>
                        <label class="new-project-field ui-field">
                            <span>Label (optional)</span>
                            <input class="files-modal-input ui-control" data-sp-label name="server-destination-label" type="text" placeholder="Name on this device" maxlength="${maxNameLength}">
                        </label>
                        <p class="ui-field-help" data-sp-help>${SERVER_HELP_EXTERNAL}</p>
                        <div class="server-project-list-wrap" data-sp-saved-wrap hidden>
                            <span class="server-project-section-title">Saved on this device</span>
                            <div class="server-project-list" data-sp-saved-list></div>
                        </div>
                        <div class="new-project-error ui-result" data-sp-error role="alert"></div>
                    </div>
                </div>
                <div class="ui-modal-actions">
                    <button type="button" class="btn btn-default" data-np-cancel>Cancel</button>
                    <button type="button" class="btn btn-default" data-sp-secondary hidden><span>New project on server</span> ${openGlyph}</button>
                    <button type="button" class="btn btn-default" data-sp-primary hidden><span>Open server</span> ${openGlyph}</button>
                    <button type="button" class="btn btn-default" data-primary data-np-create>Create project</button>
                </div>
            </div>
        `;
        const q = (sel) => backdrop.querySelector(sel);
        let settled = false;
        let disposeFocus = () => {};

        const setError = (result, { formatted = false } = {}) => {
            const el = q('[data-np-error]');
            if (el) {
                if (formatted) el.dataset.i18nFmt = '1';
                else el.removeAttribute?.('data-i18n-fmt');
            }
            setResult(el, typeof result === 'string' ? { text: result, tone: 'danger' } : result || {});
        };
        const browser = mountFolderBrowser(q('[data-np-browser]'), {
            apiClient,
            onSelect: () => { q('[data-np-trust]').hidden = false; },
            onError: (e) => setError(failureWords(e)),
        });

        let destinations = null;
        const finish = (value) => {
            if (settled) return;
            settled = true;
            destinations?.dispose();
            browser.dispose();
            disposeFocus();
            backdrop.remove();
            resolve(value);
        };

        destinations = createNewProjectDestinations({
            backdrop,
            q,
            hostLabel,
            storage,
            openDestination,
            inAppServerView,
            initialLocation,
            computers,
            subscribeComputers,
            refreshComputers,
            stateSnapshots,
            readComputers,
            refreshState,
            openEngineSettings,
            win,
            setError,
            isSettled: () => settled,
            finish,
        });

        function syncSource() {
            const source = backdrop.querySelector('input[name="np-source"]:checked')?.value || 'fileless';
            q('[data-np-help]').textContent = SOURCES.find(([value]) => value === source)?.[2] || '';
            q('[data-np-attach]').hidden = source !== 'attach';
            q('[data-np-clone]').hidden = source !== 'clone';
            q('[data-np-trust]').hidden = !(
                (source === 'attach' && browser.selected()) || source === 'clone' || source === 'genesis'
            );
            if (destinations.isLocal() && source === 'attach' && !browser.current()) browser.open('');
        }
        backdrop.querySelectorAll('input[name="np-source"]').forEach((radio) => {
            radio.addEventListener('change', syncSource);
        });

        async function create() {
            if (settled || !destinations.isLocal() || q('[data-np-create]').disabled) return;
            setError('');
            const name = (q('[data-np-name]').value || '').trim();
            const source = backdrop.querySelector('input[name="np-source"]:checked')?.value || 'fileless';
            if (!name) { setError('Give the project a name.'); return; }
            const payload = { name };
            if (source === 'fileless') payload.no_folder = true;  // the choice the dialog shows, never a default behind it
            if (source === 'genesis') payload.with_workspace = true;
            if (source === 'attach') {
                if (!browser.selected()) { setError('Pick a folder to attach (Select this folder).'); return; }
                payload.path = browser.selected();
                payload.init_git = Boolean(q('[data-np-initgit]').checked);
            }
            if (source === 'clone') {
                const url = (q('[data-np-giturl]').value || '').trim();
                if (!url) { setError('Enter the Git URL to clone.'); return; }
                payload.git_url = url;
            }
            const btn = q('[data-np-create]');
            btn.disabled = true;
            btn.textContent = source === 'clone' ? 'Cloning…' : 'Creating…';
            try {
                const data = await apiClient.projectCreate(payload);
                if (data?.error) throw Object.assign(new Error(data.error), { body: data });
                finish(data?.project || null);
                onCreated?.(data?.project || null);
            } catch (e) {
                if (settled) return;
                setError(failureWords(e));
                btn.disabled = false;
                btn.textContent = 'Create project';
            }
        }
        backdrop.addEventListener('click', (event) => {
            const target = event.target;
            if (target === backdrop || target.closest('[data-np-cancel]')) { finish(null); return; }
            if (target.closest('[data-np-create]')) { void create(); return; }
            destinations.handleClick(target);
        });
        destinations.mount();
        document.body.appendChild(backdrop);
        translateNow(backdrop);
        disposeFocus = bindDialogFocus(q('[role="dialog"]'), {
            initialFocus: destinations.initialFocusTarget(),
            onEscape: () => finish(null),
        });
    });
}

let closeOpenProjectRowMenu = null;
let repositionOpenProjectRowMenu = null;

/** The open row menu follows its row (projects_nav.js calls this as the list settles, at every state read): its place
 *  by the anchor, closing once the anchor is gone or hidden or a pin's save it showed ended, and its head's words. */
export function repositionProjectRowMenu() {
    repositionOpenProjectRowMenu?.();
}

const shown = (node) => Boolean(node?.isConnected && node.getClientRects().length);

// The open menu's name, one hidden line it is labelled by (only one row menu is open at a time).
const MENU_NAME = 'project-row-menu-name';
// A line of the menu that is no item: the arrows and the first focus pass it by, and the menu's name says the same words.
// Its words come said in the interface language (project_activity.js, projects_nav.js whenWords), so the overlay
// leaves them alone.
function infoLine(className) {
    const line = document.createElement('div');
    line.className = className;
    line.setAttribute('role', 'none');
    line.dataset.i18nSkip = '';
    return line;
}
// The menu's head, written in place while it is open (the row's facts move under it: work starts, a first message
// comes, another interface language), so its node and the keyboard on its item stay: first the row's mark painted with
// the row's view and what it says in words (owner 19.10, 5A), so the row's state reads in words where a finger opened
// the menu; under it what the row's time stands for; the menu's name says both after the row's name, from words of its
// own the overlay never reads, since they hold the name. Once open, its lines are in its scroll body
// (ui_interactions.js popupScrollBody).
function paintHead(menu, name, { status = null, when = '' } = {}) {
    const body = menu.querySelector(':scope > .ui-popup-body') || menu;
    let line = body.querySelector(':scope > .project-row-menu-status');
    if (status?.text) {
        if (!line) {
            line = infoLine('project-row-menu-status');
            line.append(createStatusMark(document, 'project-row-menu-mark'));
            body.prepend(line);
        }
        const mark = line.firstElementChild;
        paintStatusMark(mark, status.view);
        const said = status.text.charAt(0).toLocaleUpperCase() + status.text.slice(1);
        if (line.textContent !== said) {
            // The mark keeps its node (and its motion's phase); only the words after it are written again.
            while (mark.nextSibling) mark.nextSibling.remove();
            const lead = document.createElement('span');
            lead.className = 'project-row-menu-word';
            lead.textContent = status.word && said.startsWith(status.word) ? status.word : said;
            line.append(lead);
            if (lead.textContent !== said) line.append(document.createTextNode(said.slice(lead.textContent.length)));
        }
    } else line?.remove();
    let under = body.querySelector(':scope > .project-row-menu-when');
    if (when) {
        if (!under) {
            under = infoLine('project-row-menu-when');
            if (line) line.after(under);
            else body.prepend(under);
        }
        if (under.textContent !== when) under.textContent = when;
    } else under?.remove();
    const label = [fmt('Actions for {name}', { name }), status?.text, when].filter(Boolean).join(' · ');
    const named = menu.querySelector(`#${MENU_NAME}`);
    if (named.textContent !== label) named.textContent = label;
}

/** A row's Pin or Unpin in words, for the state it shows: this menu's item and the row's own glyph (projects_nav.js)
 *  say it alike, and each asks for the state its words name. A pin still being saved reads as such. */
export const pinWords = (pinned, pending = false) => (pending ? (pinned ? 'Unpinning…' : 'Pinning…')
    : (pinned ? 'Unpin' : 'Pin'));

// Accessible row menu: Pin/Unpin, Rename, Working folder, Delete. `project` is a sidebar read model;
// callbacks refresh the authoritative registry projection. `onPin` receives the state
// the label named; a pin still being saved reads as such and cannot be pressed again.
// The menu opens under `anchorEl` (the row's ⋯, or the focused row) or at a pointer's `point` (a right-click or a
// long press on the row), whose focus returns to `anchorEl`. Only `menuButton`, the ⋯ that opened it, says it has a
// popup. `status` ({ view, word, text }) is the row's mark and its words, the menu's first line, and `when` what the
// row's time stands for (projects_nav.js whenWords), the line under it; `follow` reads them again with the row's name
// from the row as it is now ({ name, status, when }, or null once no read names it), each time the open menu follows
// its row (the list's paint follows it at every state read and, app.js, every new interface language or dictionary)
// and as an item is pressed: a name another window gave the same id meanwhile is the one its head and dialogs say,
// and no item changes under the pointer. When the anchor is gone or
// hidden (a delete, an archive, a find that no longer lists it), the menu closes and the keyboard goes to
// `fallbackFocus`. Its items are the interface's chrome: the overlay translates them as the menu opens and again, in
// place, as the language or its dictionary changes; its head and its name, which hold the row's name and time, it never
// reads (`paintHead`).
// Returns true: the menu is open.
export function openProjectRowMenu(project, {
    apiClient, anchorEl, point = null, menuButton = null, status = null, when = '', follow = null, fallbackFocus = null,
    onChanged, onPin, onCopyLink = null, isPinPending = () => false,
}) {
    const pinPending = isPinPending();
    const maxNameLength = PROJECT_NAME_MAX;
    const pinned = project.pinned === true;
    closeOpenProjectRowMenu?.();
    const menu = document.createElement('div');
    menu.className = 'project-row-menu ui-popup';
    menu.setAttribute('role', 'menu');
    menu.setAttribute('aria-labelledby', MENU_NAME);
    // The row's name as last read (`follow`): another window may rename the same id while the menu is open, so its head
    // and the dialogs its items open name it as it is now; what they act on stays `project.id`.
    let named = String(project.name || '');
    const nameOf = () => named || project.id;
    const reread = () => {
        const now = follow?.();
        if (typeof now?.name === 'string') named = now.name;
        return now;
    };
    menu.innerHTML = `
        <button type="button" role="menuitem" data-prm="pin"${pinPending ? ' aria-disabled="true"' : ''}>${
            pinWords(pinned, pinPending)}</button>
        <button type="button" role="menuitem" data-prm="rename">Rename…</button>
        <button type="button" role="menuitem" data-prm="folder">Working folder…</button>
        <button type="button" role="menuitem" data-prm="copy-link">Copy project link</button>
        <button type="button" role="menuitem" class="danger" data-prm="delete">Delete project…</button>
        <span id="${MENU_NAME}" hidden data-i18n-skip></span>
    `;
    paintHead(menu, nameOf(), { status, when });
    // After a dialog the keyboard returns to the row, or to the fallback when the row has gone or hidden meanwhile.
    const focusBack = () => (shown(anchorEl) ? anchorEl : fallbackFocus)?.focus();
    let binding;
    const close = (options) => binding?.close(options);
    menu.addEventListener('click', async (event) => {
        const item = event.target.closest('[data-prm]');
        const action = item?.dataset?.prm;
        if (!action || item.getAttribute('aria-disabled') === 'true') return;
        close({ restoreFocus: true });
        reread();
        if (action === 'pin') onPin?.(!pinned);
        else if (action === 'rename') {
            const res = await openConfirmDialog({
                title: 'Rename project',
                body: 'New name for “{name}”:', bodyParams: { name: nameOf() },
                input: true,
                initialValue: nameOf(),
                confirmLabel: 'Rename',
            });
            const newName = res?.confirmed ? String(res.value || '').trim() : '';
            if (newName.length > maxNameLength) {
                await openConfirmDialog({
                    title: 'Rename project',
                    body: `Project names are limited to ${maxNameLength} characters.`,
                    alert: true,
                });
            } else if (newName && newName !== named) {
                try { await apiClient.projectUpdate(project.id, newName); onChanged?.(); }
                catch (e) {
                    await openConfirmDialog({
                        title: 'Rename failed',
                        body: errorWords(e).text, details: { summary: 'Details', rows: [{ label: 'Error', value: errorWords(e).details }] },
                        alert: true,
                    });
                }
            }
            focusBack();
        } else if (action === 'folder') {
            if (await openProjectFolderDialog({ apiClient, project })) onChanged?.();
            focusBack();
        } else if (action === 'copy-link') {
            await (onCopyLink ? onCopyLink(project) : copyProjectPermalink(project, { apiClient }));
            focusBack();
        } else if (action === 'delete') {
            const ok = await openConfirmDialog({
                title: 'Delete project',
                body: 'Delete “{name}”? Running work will be cancelled. The Project will be removed from the active UI; its id, chat history, task bindings, memory, and working folder are preserved.',
                bodyParams: { name: nameOf() },
                confirmLabel: 'Delete',
                danger: true,
            });
            if (ok === true) {
                onChanged?.({ projectId: project.id, lifecycle: 'deleting', optimistic: true });
                // Its answer is the registry's own word: the Project was fenced `deleting` before the reply came.
                let fenced = false;
                try { await apiClient.projectDelete(project.id); fenced = true; }
                catch (e) {
                    await openConfirmDialog({
                        title: 'Delete did not finish',
                        body: errorWords(e).text, details: { summary: 'Details', rows: [{ label: 'Error', value: errorWords(e).details }] },
                        alert: true,
                    });
                }
                finally { onChanged?.({ authoritative: true, ...(fenced && { projectId: project.id, lifecycle: 'deleting' }) }); }
            }
            focusBack();
        }
    });
    document.body.appendChild(menu);
    translateNow(menu);  // its words before it is measured against its anchor, not at the overlay's next frame
    menuButton?.setAttribute('aria-haspopup', 'menu');
    menuButton?.setAttribute('aria-expanded', 'true');
    binding = bindMenu(menu, {
        anchor: anchorEl,
        point,
        onClose: () => {
            menu.remove();
            menuButton?.setAttribute('aria-expanded', 'false');
            if (closeOpenProjectRowMenu === close) {
                closeOpenProjectRowMenu = repositionOpenProjectRowMenu = null;
            }
        },
    });
    closeOpenProjectRowMenu = close;
    repositionOpenProjectRowMenu = () => {
        if (!shown(anchorEl)) close({ restoreFocus: true, focusTarget: fallbackFocus || anchorEl, reason: 'hidden' });
        // A menu opened during a save must not retain its disabled snapshot afterwards.
        else if (pinPending && !isPinPending()) close({ restoreFocus: true });
        else {
            const now = reread();
            if (now) paintHead(menu, nameOf(), now);
            binding.reposition();
        }
    };
    return true;
}
