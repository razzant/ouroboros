// New Project dialog + project row actions (v6.59.0, Phase 3).
//
// One modal, four sources (quiz-approved UX): file-less | genesis (fresh managed
// folder) | attach an existing folder (shared picker; optional init_git attach-snapshot)
// | clone a git URL (server-side, typed auth_required). The dialog carries the
// honest trust line: attaching gives the agent write+shell in that folder
// (notification model — attaching IS the grant; no second confirmation).
// "No folder" is sent as the owner's recorded choice (`no_folder`): the project keeps none until one is chosen in
// its Working folder… dialog (project_folder.js), whose folder browser this dialog shares.
import { openConfirmDialog } from './confirm_dialog.js';
import { fmt, translateNow } from './i18n.js';
import { EXISTING_FOLDER_HELP, isProjectFolderUnsettled, mountFolderBrowser, openProjectFolderDialog } from './project_folder.js';
import { revealPastFade } from './scroll_fade.js';
import { createStatusMark, paintStatusMark } from './status_mark.js';
import { errorWords, setResult } from './ui_primitives.js';
import { bindDialogFocus, bindMenu } from './ui_interactions.js';
import { bindDialogLayer } from './layers.js';

// Mirrored from the frozen backend PROJECT_NAME_MAX contract.
const PROJECT_NAME_MAX = 80;
// A working folder's short name in the choice, and the line said under the choice for the chosen one only (U025).
const SOURCES = [
    ['fileless', 'No folder', 'A chat and research project with no folder of its own: tasks work in their own temporary area.'],
    ['genesis', 'New folder', 'A new folder with a fresh Git repository, under the projects folder.'],
    ['attach', 'Existing folder…', EXISTING_FOLDER_HELP],
    ['clone', 'Clone from Git…', 'A copy of a repository, cloned from its Git URL.'],
];
// A failure's owner words: a typed refusal says what to do; anything else is errorWords' (the raw text in Details).
const failureWords = (e) => (e?.body?.error_code === 'auth_required'
    ? { text: 'Set up Git access where Ouroboros runs the clone. For a managed work container, ask the operator.', tone: 'danger',
        details: errorWords(e).details }
    : errorWords(e, { authored: 'server' }));
// A refused write as its dialog says it: the server's sentence, and the raw error as written.
const failureCopy = (e) => {
    const { text, details, authored } = errorWords(e, { authored: 'server' });
    return { ...(authored ? { body: '{reason}', bodyParams: { reason: { own: text, said: authored } } } : { body: text }),
        details: { summary: 'Details', rows: [{ label: 'Error', value: details, authored: true }] } };
};

export function openNewProjectDialog({ apiClient, onCreated }) {
    const maxNameLength = PROJECT_NAME_MAX;
    return new Promise((resolve) => {
        const backdrop = document.createElement('div');
        backdrop.className = 'ui-modal-backdrop new-project-backdrop';
        backdrop.innerHTML = `
            <div class="ui-modal new-project-dialog" role="dialog" aria-modal="true" aria-labelledby="new-project-title">
                <div class="ui-modal-head">
                    <h3 id="new-project-title">New project</h3>
                </div>
                <div class="ui-modal-body">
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
                                Initialize Git and commit files, including subfolders
                            </label>
                            <p class="ui-field-help" id="new-project-init-git-help">Commits files in the selected folder and its subfolders locally as Ouroboros. Git ignores apply. Check for secrets: Cyber Pro can include them; other modes filter only some. Existing repositories stay unchanged and must have a commit.</p>
                        </div>
                    </div>
                    <div data-np-clone hidden>
                        <label class="new-project-field ui-field">
                            <span>Git URL</span>
                            <input class="files-modal-input ui-control" data-np-giturl name="project-git-url" type="text" placeholder="https://github.com/user/repo.git or git@github.com:user/repo.git">
                        </label>
                    </div>
                    <div class="new-project-error ui-result" data-np-error role="alert"></div>
                </div>
                <div class="ui-modal-actions">
                    <p class="new-project-trust-note" data-np-trust hidden>
                        The agent gets <strong>read, write and shell</strong> in this folder when working on this project's tasks.
                    </p>
                    <button type="button" class="btn btn-default" data-np-cancel>Cancel</button>
                    <button type="button" class="btn" data-primary data-np-create>Create project</button>
                </div>
            </div>
        `;
        const q = (sel) => backdrop.querySelector(sel);
        let settled = false;
        let disposeFocus = () => {}, disposeLayer = () => {};

        const resultNode = q('[data-np-error]');
        const setError = (result) => setResult(resultNode, typeof result === 'string' ? { text: result, tone: 'danger' } : result || {});
        const browser = mountFolderBrowser(q('[data-np-browser]'), {
            apiClient,
            grant: q('[data-np-trust]'),
            onSelect: () => { q('[data-np-initgit]').checked = false; setError(''); syncSource(); },
        });

        function syncSource() {
            const source = backdrop.querySelector('input[name="np-source"]:checked')?.value || 'fileless';
            q('[data-np-help]').textContent = SOURCES.find(([value]) => value === source)?.[2] || '';
            q('[data-np-attach]').hidden = source !== 'attach';
            q('[data-np-selected]').hidden = source !== 'attach';
            q('[data-np-clone]').hidden = source !== 'clone';
            q('[data-np-trust]').hidden = !(
                (source === 'attach' && browser.selected()) || source === 'clone' || source === 'genesis'
            );
            if (source === 'attach') browser.show();
        }
        backdrop.querySelectorAll('input[name="np-source"]').forEach((radio) => {
            radio.addEventListener('change', syncSource);
        });
        // The Git choice's field comes clear of the body's real fade, then the box itself, as the shared focus reveal
        // does, so a field taller than the clear part keeps the box in view and its help reads before the choice is made.
        // The keyboard reveals it on arrival; a pointer's press focuses the box too, and a body that moves under it
        // before the release would miss, so a press moves nothing and ticking still reveals it. Nothing moves while a
        // folder is only viewed or selected, and the focus stays on the box.
        const revealGit = (box) => {
            const body = q('.ui-modal-body');
            revealPastFade(body, box.closest('.ui-field'));
            revealPastFade(body, box);
        };
        q('[data-np-initgit]').addEventListener('focus', (event) => {
            if (event.target.matches?.(':focus-visible')) revealGit(event.target);
        });
        q('[data-np-initgit]').addEventListener('change', (event) => {
            if (event.target.checked) revealGit(event.target);
        });

        const finish = (value) => {
            if (settled) return;
            settled = true;
            browser.dispose();
            disposeLayer();
            disposeFocus();
            backdrop.remove();
            resolve(value);
        };

        async function create() {
            if (settled || q('[data-np-create]').disabled) return;
            setError('');
            const name = (q('[data-np-name]').value || '').trim();
            const source = backdrop.querySelector('input[name="np-source"]:checked')?.value || 'fileless';
            if (!name) { setError('Give the project a name.'); return; }
            const payload = { name };
            if (source === 'fileless') payload.no_folder = true;  // the choice the dialog shows, never a default behind it
            if (source === 'genesis') payload.with_workspace = true;
            if (source === 'attach') {
                if (!browser.selected()) { setError('Choose a folder to attach.'); return; }
                payload.path = browser.selected();
                payload.from_picker = true;  // the server refuses a path that resolved elsewhere than the one the picker showed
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
                if (isProjectFolderUnsettled(e)) revealPastFade(q('.ui-modal-body'), resultNode);
                btn.disabled = false;
                btn.textContent = 'Create project';
            }
        }
        backdrop.addEventListener('click', (event) => {
            if (event.target === backdrop || event.target.closest('[data-np-cancel]')) finish(null);
            else if (event.target.closest('[data-np-create]')) create();
        });
        document.body.appendChild(backdrop);
        disposeFocus = bindDialogFocus(q('[role="dialog"]'), {
            initialFocus: q('[data-np-name]'),
            onEscape: () => finish(null),
        });
        disposeLayer = bindDialogLayer(q('[role="dialog"]'), () => finish(null));
    });
}

let closeOpenProjectRowMenu = null;
let repositionOpenProjectRowMenu = null;

/** The open row menu follows its row (projects_nav.js calls this as the list settles, at every state read): its place
 *  by the anchor, closing once the anchor is gone or hidden or a pin's save it showed ended, and its head's words. */
export function repositionProjectRowMenu() {
    repositionOpenProjectRowMenu?.();
}

/** Say that a change of a row failed. A row menu opened since it was sent closes first, the keyboard back on its row: the
 *  menu would be drawn over the alert, while Back would take the alert from under it. */
function sayFailure(title, err) {
    closeOpenProjectRowMenu?.({ restoreFocus: true });
    return openConfirmDialog({
        title,
        ...failureCopy(err),
        alert: true,
    });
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
    onChanged, onPin, isPinPending = () => false,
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
    let nameIsFallback = project.name_is_fallback === true;
    const nameOf = () => named || project.id;
    const reread = () => {
        const now = follow?.();
        if (typeof now?.name === 'string') {
            named = now.name;
            nameIsFallback = now.name_is_fallback === true;
        }
        return now;
    };
    menu.innerHTML = `
        <button type="button" role="menuitem" data-prm="pin"${pinPending ? ' aria-disabled="true"' : ''}>${
            pinWords(pinned, pinPending)}</button>
        <button type="button" role="menuitem" data-prm="rename">Rename…</button>
        <button type="button" role="menuitem" data-prm="folder">Working folder…</button>
        <button type="button" role="menuitem" class="danger" data-prm="delete">Delete project…</button>
        <span id="${MENU_NAME}" hidden data-i18n-skip></span>
    `;
    paintHead(menu, nameOf(), { status, when });
    // After a dialog the keyboard returns to the row, or to the fallback when the row has gone or hidden meanwhile. Once
    // the owner has moved it elsewhere (a form opened while the change was sent), it stays there.
    const focusBack = () => {
        const at = document.activeElement;
        if (at === document.body || !shown(at)) (shown(anchorEl) ? anchorEl : fallbackFocus)?.focus();
    };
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
            if ([...newName].length > maxNameLength) {
                await openConfirmDialog({
                    title: 'Rename project',
                    body: `Project names are limited to ${maxNameLength} characters.`,
                    alert: true,
                });
            } else if (newName && (newName !== named || nameIsFallback)) {
                try { await apiClient.projectUpdate(project.id, newName); onChanged?.(); }
                catch (e) { await sayFailure('Rename failed', e); }
            }
            focusBack();
        } else if (action === 'folder') {
            if (await openProjectFolderDialog({ apiClient, project })) onChanged?.();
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
                catch (e) { await sayFailure('Delete did not finish', e); }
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
