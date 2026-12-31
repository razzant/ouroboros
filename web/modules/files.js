import { bindPageHeader, renderPageHeader, revealStripChoice } from './page_header.js';
import { PAGE_ICONS, SHELL_ICONS, fileIcon } from './page_icons.js';
import { isShown } from './layout.js';
import { placeMount } from './place_window.js';
import { bindScrollFade } from './scroll_fade.js';
import { escapeHtmlAttr, escapeHtmlText as escapeHtml, keepLineBreaks } from './utils.js';
import { fetchJson, jsonPost, withinRequestLifetime } from './api_client.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { downloadViaHostBridge, openListedFile, shellBridgeApi } from './ui_helpers.js';
import { bindMenu } from './ui_interactions.js';
import { noticesBelow, placeNoticesSoon } from './toast.js';
import { FILE_CHANGED, bindFilesWords, markField, markNote, refreshFailed, requestFailed, say, sizeLine } from './files_say.js';
import { whileWorking } from './state_snapshots.js';

// A row is its folder or file glyph in the secondary ink (the folder is the Files page's own icon, the file the one
// every attachment wears), the name, a file's size, and a folder's quiet chevron: what a row does is the row itself.
const entryIcon = (type) => `<span class="files-entry-icon" aria-hidden="true">${type === 'dir' ? PAGE_ICONS.files : fileIcon(16)}</span>`;
const CHOOSE_A_FILE = 'Choose a file to preview it.';
// Why a text is only shown (the host's `read_only`), never saved back over the file.
const READ_ONLY_WHY = { size: 'preview truncated', encoding: 'part of it is not readable as text' };
const readOnlyWhy = (data) => data.read_only ?? (data.truncated ? ['size'] : []);  // an older host names no reason
// A hidden (dot) entry follows the folder's own ones, in the meta ink (style.css), and Hidden files off leaves it out.
const hiddenEntry = (entry) => entry.name.startsWith('.');

// The page's own sentences are the shared empty state (ui.css), the empty pane's one standing in its middle, where no
// notice covers it; a file read only in part reads as Source does in the chat reader (style.css).
// The preview is not read by the overlay: a sentence of the page's own is said from the English it carries (files_say.js).
const previewNote = (text) => markNote(Object.assign(document.createElement('p'), { className: 'ui-empty' }), text);
const chooseNote = () => Object.assign(previewNote(CHOOSE_A_FILE), { className: 'ui-empty files-choose' });
function sourceText(text) {
    const source = Object.assign(document.createElement('pre'), { className: 'document-reader-source', textContent: text });
    source.dataset.i18nAuthored = '';  // the file's own words, never interface text
    return source;
}

export function filesPageTemplate() {
    return `
        ${renderPageHeader({
            page: 'files',
            toolbarClass: 'scroll-fade-x',
            actionsHtml: `<button class="btn btn-default" id="files-paste" title="Paste copied or moved item" hidden>Paste</button>
                <button class="btn btn-default" id="files-new-file" title="Create file">+ File</button>
                <button class="btn btn-default" id="files-new-dir" title="Create folder">+ Folder</button>
                <button class="btn btn-default" id="files-refresh">Refresh</button>`,
        })}
        <div class="app-page-tabs files-band">
                <div class="files-browser-header"><div id="files-breadcrumb" class="files-breadcrumb scroll-fade-x"></div></div>
        </div>
        <div class="files-layout" data-files-view="list">
            <section class="files-sidebar scroll-fade-y">
                <div class="files-toolbar">
                    <label class="ui-search">${SHELL_ICONS.search}<input id="files-search" name="files-filter" type="search" aria-label="Filter current folder" placeholder="Filter current folder..."></label>
                    <label class="ui-switch-field"><span class="ui-switch"><input type="checkbox" role="switch" id="files-hidden" checked><span class="ui-switch-track" aria-hidden="true"><span class="ui-switch-thumb"></span></span></span><span>Hidden files</span></label>
                </div>
                <div id="files-list" class="files-list" tabindex="0" aria-label="Files in current folder"></div>
            </section>
            <section class="files-preview" tabindex="-1">
                <div class="files-preview-header" hidden>
                    <div>
                        <div id="files-preview-path" class="files-preview-path"></div>
                        <div id="files-preview-meta" class="files-preview-meta"></div>
                    </div>
                    <div class="files-preview-actions">
                        <button class="btn btn-default" id="files-download" hidden>Download</button>
                        <button class="btn btn-default" id="files-open-external" hidden>Open externally</button>
                        <button class="btn btn-ghost" id="files-discard" hidden>Discard</button>
                        <button class="btn btn-save" id="files-save" hidden disabled>Save</button>
                    </div>
                </div>
                <div id="files-preview-status" class="ui-status files-preview-status" role="status" aria-live="polite" hidden></div>
                <div id="files-preview-content" class="files-preview-content scroll-fade-y"><p class="ui-empty files-choose" data-files-note="${CHOOSE_A_FILE}">${CHOOSE_A_FILE}</p></div>
            </section>
            <div class="files-drop-overlay" aria-hidden="true">
                <div class="files-drop-card">Drop files to upload into the current folder</div>
            </div>
            <div id="files-context-menu" class="files-context-menu ui-popup" role="menu" aria-label="File actions" hidden>
                <button type="button" role="menuitem" class="files-context-item" data-action="download">Download</button>
                <button type="button" role="menuitem" class="files-context-item" data-action="copy">Copy</button>
                <button type="button" role="menuitem" class="files-context-item" data-action="move">Move</button>
                <button type="button" role="menuitem" class="files-context-item" data-action="paste">Paste here</button>
                <button type="button" role="menuitem" class="files-context-item files-context-item-danger" data-action="delete">Delete</button>
            </div>
        </div>
    `;
}

export function initFiles({ state: appState, setBeforePageLeave, layers = null, stateSnapshots = null } = {}) {
    const page = document.createElement('div');
    page.id = 'page-files';
    page.className = 'page app-page-glass';
    page.innerHTML = filesPageTemplate();
    placeMount().appendChild(page);
    // What outlives this page's elements (window and document listeners, observers) is released by the returned disposer,
    // which the shell runs when the document is really leaving (app.js `pagehide`, not a bfcache one); it paints nothing.
    const disposers = [];
    const listen = (target, type, handler) => { target.addEventListener(type, handler); disposers.push(() => target.removeEventListener(type, handler)); };
    const observe = (observer) => { disposers.push(() => observer.disconnect()); return observer; };

    const layoutEl = page.querySelector('.files-layout');
    const listEl = page.querySelector('#files-list');
    const breadcrumbEl = page.querySelector('#files-breadcrumb');
    const previewHeaderEl = page.querySelector('.files-preview-header');
    const previewPathEl = page.querySelector('#files-preview-path');
    const previewMetaEl = page.querySelector('#files-preview-meta');
    const previewContentEl = page.querySelector('#files-preview-content');
    // A read-only text is a scrollport with nothing to focus, which WebKit gives no keyboard entry: while it overflows
    // it is a named region (the shared binder). The editor is its own stop; an image, a PDF and a note keep theirs.
    let previewFade = bindScrollFade(previewContentEl);
    const previewStatusEl = page.querySelector('#files-preview-status');
    const words = bindFilesWords({ page, statusEl: previewStatusEl, pathEl: previewPathEl, metaEl: previewMetaEl, listEl, notesEl: previewContentEl, entries: () => state.entries });  // facts and row sizes: a language change says them again in place
    listen(window, 'ouro:language-changed', words.repaint);
    words.preview();
    const contextMenuEl = page.querySelector('#files-context-menu');
    let contextMenuBinding = null;
    let contextAnchor = null;
    const saveBtn = page.querySelector('#files-save');
    const discardBtn = page.querySelector('#files-discard');
    const downloadBtn = page.querySelector('#files-download');
    const openExternalBtn = page.querySelector('#files-open-external');
    const pasteBtn = page.querySelector('#files-paste');
    const newFileBtn = page.querySelector('#files-new-file');
    const newDirBtn = page.querySelector('#files-new-dir');
    const searchEl = page.querySelector('#files-search');
    const sidebarEl = page.querySelector('.files-sidebar');
    const previewEl = page.querySelector('.files-preview');
    const header = page.querySelector('.app-page-header'), band = page.querySelector('.files-band');
    const toolbar = header.querySelector('.app-page-toolbar');
    const folderFilters = [searchEl.closest('.ui-search'), page.querySelector('#files-hidden').closest('.ui-switch-field')];
    // A desk's bar starts with the location and ends with the actions; the filter and Hidden files head the list. On a
    // phone the actions and the switch end the header's row (scrolling sideways), the location and the filter share the
    // band (owner decision 27.11.2026). The same nodes move, keeping listeners, words and focus; a location shows its end.
    disposers.push(bindPageHeader(header, { lead: breadcrumbEl, stack: [[folderFilters[0], breadcrumbEl.parentElement], [folderFilters[1], toolbar]] }));
    disposers.push(bindScrollFade(toolbar, { axis: 'x', sideways: true }));  // a drawer's drag leaves it only while it scrolls
    disposers.push(...[...folderFilters, page.querySelector('.files-preview-actions')].map((row) => noticesBelow(row, { flow: true })));  // the page's notices stand below them
    const revealCurrentFolder = () => {
        page.style.setProperty('--files-band-h', `${header.offsetHeight + band.offsetHeight}px`);
        placeNoticesSoon();  // the filter moves with the band at an unchanged size, which no watch of the notices sees
        revealStripChoice(breadcrumbEl, breadcrumbEl.lastElementChild);
    };
    disposers.push(bindScrollFade(breadcrumbEl, { axis: 'x', sideways: true }));
    if (typeof ResizeObserver === 'function') {
        const bandSize = observe(new ResizeObserver(revealCurrentFolder));
        for (const node of [breadcrumbEl, header, band]) bandSize.observe(node);
    }
    listen(window, 'ouro:language-changed', revealCurrentFolder);  // another direction puts its end elsewhere
    breadcrumbEl.addEventListener('focusin', (event) => revealStripChoice(breadcrumbEl, event.target.closest?.('.files-crumb')));

    const state = {
        path: '.',
        parentPath: '.',
        entries: [],
        selectedPath: '',
        selectedType: '',
        filter: '',
        showHidden: true,
        listing: null,  // the host's last answer: the filter it matched and whether its cap cut the list
        rootPath: '',
        dragDepth: 0,
        contextPath: '',
        editorPath: '',
        editorOriginalFilename: '',
        editorOriginal: '',
        editorValue: '',
        editorDirty: false,
        editorWritable: false,
        editorIsNew: false,
        editorFilename: '',
        editorSaving: false,
        clipboard: null,
        contextEntryType: '',
        contextDestinationPath: '.',
    };
    let viewRequest = 0;
    let draftRevision = 0;
    let reading = 0;  // the folder read out now (its request): while still the current one, its answer meets a filter typed

    // A page too narrow for both (style.css, the `files` container) shows the folder's list first and the chosen file
    // once one is chosen, never both: `data-files-view` says which. Back to folder returns to the list and keeps an
    // unsaved draft, which the file's row (or a new file's own row) reopens and which leaving the file still asks
    // about. Side by side the view changes nothing on screen; focus moves there only off a control a resize hid.
    // The file shown alone is one layer of the shell's stack (layers.js, DESIGN "Layers and dismissal"), so Escape,
    // the system Back and Telegram's Back close it exactly as Back to folder does; beside the list it is no layer.
    const FILE_LAYER = 'files-file';
    let listScroll = 0;
    let unsavedMark = '';
    const panesShown = () => [sidebarEl, previewEl].filter(isShown).length;
    const singlePane = () => panesShown() === 1;
    const unsavedPath = () => (state.editorDirty && !state.editorIsNew ? state.selectedPath : '');

    // On the list alone, the folder's status (a failed read, a copy waiting for Paste, an upload) stands over the list
    // it is about; beside the file it stays under the file's header.
    function placeStatus() {
        const home = singlePane() && layoutEl.dataset.filesView !== 'file' ? listEl : previewContentEl;
        if (previewStatusEl.nextElementSibling !== home) home.before(previewStatusEl);
    }

    // What the person last focused inside Files: by the time a resize is observed an engine may already have moved
    // focus from a control the new layout hid to the page's body.
    let lastFocus = null;
    layoutEl.addEventListener('focusin', (event) => { lastFocus = event.target; });

    function showPane(view, focusTarget = null) {
        const focused = document.activeElement;
        const active = focused === document.body && lastFocus?.isConnected ? lastFocus : focused;
        const inFiles = page.contains(active);  // Back is the shell's, in the header: asked before its layer goes
        const changed = layoutEl.dataset.filesView !== view;
        layoutEl.dataset.filesView = view;
        placeStatus();
        const single = singlePane();
        syncLayer(single && view === 'file');
        for (const control of folderFilters) control.hidden = single && view === 'file';  // no folder filter over a file
        if (single && changed && view === 'list') sidebarEl.scrollTop = listScroll;
        // Focus never stays on what just left the screen (the pane put away, or Back once both panes fit): it goes
        // to Back on a file shown alone, otherwise to the file's row. A control the caller names (a new file's name)
        // keeps it.
        const lost = inFiles && panesShown() > 0 && !active.getClientRects().length;
        if (!(single && focusTarget) && !lost) return;
        const row = [...listEl.querySelectorAll('.files-entry.selected')].find((node) => node.getClientRects().length);
        const back = page.querySelector('[data-shell-back]');
        const named = focusTarget && focusTarget !== previewEl ? focusTarget : null;
        const target = named || (single && view === 'file' && back?.getClientRects().length ? back : focusTarget || row || listEl);
        target.focus({ preventScroll: true });
    }

    // The row of the file whose edits are not saved says so while only the list is in sight (style.css).
    function markUnsaved() {
        const path = unsavedPath();
        if (path === unsavedMark) return;
        unsavedMark = path;
        listEl.querySelectorAll('.files-entry[data-path]').forEach((row) => {
            row.toggleAttribute('data-unsaved', Boolean(path) && row.dataset.path === path);
        });
    }

    function updateEditorActions() {
        const visible = state.editorWritable && state.selectedType === 'file';
        const canSave = visible && (
            state.editorIsNew
                ? Boolean(state.editorFilename.trim())
                : Boolean(state.editorPath)
        ) && (state.editorDirty || state.editorIsNew);
        saveBtn.hidden = !visible;
        discardBtn.hidden = !state.editorIsNew;
        discardBtn.disabled = state.editorSaving;
        saveBtn.disabled = !canSave || state.editorSaving;
        saveBtn.textContent = state.editorSaving ? 'Saving…' : 'Save';
        const fileSelected = state.selectedType === 'file' && Boolean(state.selectedPath);
        downloadBtn.hidden = !fileSelected;
        openExternalBtn.hidden = !fileSelected || !shellBridgeApi(window);  // elsewhere it would only download again
        markUnsaved();
    }

    function resetEditorState() {
        state.editorPath = '';
        state.editorOriginalFilename = '';
        state.editorOriginal = '';
        state.editorValue = '';
        state.editorDirty = false;
        state.editorWritable = false;
        state.editorIsNew = false;
        state.editorFilename = '';
        updateEditorActions();
    }

    function updateClipboardActions() {
        pasteBtn.hidden = !state.clipboard;
        pasteBtn.disabled = !state.clipboard;
        pasteBtn.textContent = state.clipboard
            ? `Paste ${state.clipboard.mode === 'move' ? 'Move' : 'Copy'}`
            : 'Paste';
    }

    function setPreview({ path, meta, html, node, readOnly = false, keepStatus = false }) {
        previewFade();
        previewFade = bindScrollFade(previewContentEl, readOnly ? { region: 'File contents' } : undefined);
        if (!keepStatus) showStatus('');
        words.path(path || '');
        words.meta(meta || '');
        // Nothing chosen: the header has nothing to say and takes no room.
        previewHeaderEl.hidden = !path && !meta;
        if (node) previewContentEl.replaceChildren(node);
        else if (typeof html === 'string') previewContentEl.innerHTML = html;
        else previewContentEl.replaceChildren();
        words.preview();
    }

    function renderEditor(content, options = {}) {
        const wrapper = document.createElement('div');
        wrapper.className = 'files-editor-shell';

        if (options.isNew) {
            const nameInput = document.createElement('input');
            nameInput.className = 'files-editor-name ui-control';
            nameInput.type = 'text';
            nameInput.name = 'filename';
            markField(nameInput, 'aria-label', 'File name');
            nameInput.placeholder = 'new-file.txt';
            nameInput.value = state.editorFilename || '';
            nameInput.autocomplete = 'off';
            nameInput.spellcheck = false;
            nameInput.addEventListener('input', () => {
                draftRevision += 1;
                state.editorFilename = nameInput.value;
                state.editorDirty = state.editorValue !== state.editorOriginal || state.editorFilename !== state.editorOriginalFilename;
                words.path(nameInput.value.trim() || say('New file'));
                showStatus('');
                updateEditorActions();
            });
            wrapper.appendChild(nameInput);
        }

        const textarea = document.createElement('textarea');
        textarea.className = 'files-editor ui-control ui-control-code';
        textarea.name = 'file-content';
        markField(textarea, 'aria-label', 'File contents');
        textarea.setAttribute('aria-describedby', 'files-preview-path files-preview-meta');
        const mark = content.startsWith('\ufeff') ? '\ufeff' : '';  // kept out of the field: words typed first would stand before it
        textarea.value = content.slice(mark.length);
        textarea.spellcheck = false;
        markField(textarea, 'placeholder', options.isNew ? 'Start typing file contents...' : '');
        const cut = [];
        textarea.addEventListener('input', (event) => {
            draftRevision += 1;
            state.editorValue = mark + keepLineBreaks(state.editorValue.slice(mark.length), textarea.value, state.editorOriginal.slice(mark.length),
                { cut, undone: event.inputType === 'historyUndo' });
            state.editorDirty = state.editorValue !== state.editorOriginal || state.editorFilename !== state.editorOriginalFilename;
            showStatus('');
            updateEditorActions();
        });
        wrapper.appendChild(textarea);
        return wrapper;
    }

    async function showModal({ message: body, messageParams: bodyParams = null, danger = false, ...options }) {
        const result = await openConfirmDialog({ body, bodyParams, danger, ...options });
        return typeof result === 'boolean' ? { confirmed: result, value: '' } : result;
    }

    async function canLeaveEditor() {
        if (!state.editorDirty) return true;
        const result = await showModal({
            title: 'Discard changes?',
            message: 'You have unsaved edits in the current file. Leave without saving?',
            confirmLabel: 'Discard', danger: true,
            cancelLabel: 'Stay',
        });
        return Boolean(result?.confirmed);
    }

    function showContextMenu(x, y, path, type, destinationPath = '.', anchor = listEl) {
        hideContextMenu();
        state.contextPath = path || '';
        state.contextEntryType = type || '';
        state.contextDestinationPath = destinationPath || '.';
        const downloadItem = contextMenuEl.querySelector('[data-action="download"]');
        const pasteItem = contextMenuEl.querySelector('[data-action="paste"]');
        const deleteItem = contextMenuEl.querySelector('[data-action="delete"]');
        if (downloadItem) downloadItem.hidden = type !== 'file';
        if (pasteItem) pasteItem.hidden = pasteBtn.disabled || (type === 'file');  // off while nothing is copied, or a paste runs
        if (deleteItem) deleteItem.hidden = !path;
        contextMenuEl.querySelectorAll('[data-action="copy"], [data-action="move"]').forEach((item) => {
            item.hidden = !path;
        });
        contextAnchor = anchor;
        contextAnchor.setAttribute('aria-expanded', 'true');
        contextAnchor.setAttribute('aria-haspopup', 'menu');
        document.body.appendChild(contextMenuEl);
        contextMenuEl.hidden = false;
        contextMenuBinding = bindMenu(contextMenuEl, {
            anchor,
            point: Number.isFinite(x) && Number.isFinite(y) ? { x, y } : undefined,
            onClose: resetContextMenu,
        });
    }

    function resetContextMenu() {
        state.contextPath = '';
        state.contextEntryType = '';
        state.contextDestinationPath = '.';
        contextAnchor?.setAttribute('aria-expanded', 'false');
        contextAnchor = null;
        contextMenuBinding = null;
        contextMenuEl.hidden = true;
        layoutEl.appendChild(contextMenuEl);
    }

    function hideContextMenu(options) {
        contextMenuBinding?.close(options);
    }

    // The entries the filter matches: the folder's own first, then the hidden ones, each in the host's order.
    function filteredEntries(withHidden = state.showHidden) {
        const needle = state.filter.trim().toLowerCase();
        const matching = needle ? state.entries.filter((entry) => entry.name.toLowerCase().includes(needle)) : state.entries;
        return [...matching.filter((entry) => !hiddenEntry(entry)), ...(withHidden ? matching.filter(hiddenEntry) : [])];
    }

    function renderBreadcrumb(items) {
        breadcrumbEl.innerHTML = '';
        items.forEach((item, idx) => {
            const btn = document.createElement('button');
            btn.className = 'files-crumb ui-hit-area';
            btn.dir = 'auto';  // a name runs as its letters do, whichever way the interface reads
            btn.textContent = item.name;
            btn.addEventListener('click', () => {
                loadDirectory(item.path).catch(showError);
            });
            breadcrumbEl.appendChild(btn);
            if (idx < items.length - 1) {
                const sep = document.createElement('span');
                sep.className = 'files-crumb-sep';
                sep.textContent = '/';
                breadcrumbEl.appendChild(sep);
            }
        });
        revealCurrentFolder();
    }

    // A new file's unsaved draft has no row in the folder yet: on the list alone it gets one, at the top, to reopen it.
    function draftRow() {
        const name = state.editorFilename.trim();
        const label = name ? `<span class="files-entry-name">${escapeHtml(name)}</span>`
            : '<span class="files-entry-untitled">New file</span>';
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'files-entry is-draft selected';
        button.innerHTML = `${entryIcon('file')}${label}<span class="files-entry-meta"><span class="files-entry-unsaved">unsaved</span></span>`;
        button.addEventListener('click', () => showPane('file', previewEl));
        return button;
    }

    function renderList() {
        listEl.innerHTML = '';
        if (state.editorIsNew) listEl.appendChild(draftRow());
        unsavedMark = unsavedPath();
        const entries = filteredEntries();
        const parent = state.parentPath && state.path !== '.' ? [{ name: '..', path: state.parentPath, type: 'dir', isParentLink: true }] : [];
        const listEntries = [...parent, ...entries];

        listEntries.forEach((entry) => {
            const button = document.createElement('button');
            const selected = state.selectedPath === entry.path;
            button.type = 'button';
            if (!entry.isParentLink) {
                button.setAttribute('aria-haspopup', 'menu');
                button.setAttribute('aria-expanded', 'false');
            }
            button.className = `files-entry ${entry.isParentLink ? 'parent-link' : ''} ${selected ? 'selected' : ''}`;
            if (!entry.isParentLink) button.dataset.path = entry.path;
            button.toggleAttribute('data-unsaved', Boolean(unsavedMark) && entry.path === unsavedMark);
            button.toggleAttribute('data-hidden-entry', !entry.isParentLink && hiddenEntry(entry));
            const file = entry.type === 'file';
            const chevron = entry.type === 'dir' && !entry.isParentLink
                ? `<span class="files-entry-chevron" aria-hidden="true">${SHELL_ICONS.chevron}</span>` : '';
            button.innerHTML = `
                ${entryIcon(entry.type)}
                <span class="files-entry-name">${escapeHtml(entry.name)}</span>
                <span class="files-entry-meta"><span class="files-entry-size" data-i18n-fmt="files.size"></span>${file ? '<span class="files-entry-unsaved">unsaved</span>' : ''}</span>
                ${chevron}
            `;
            button.addEventListener('contextmenu', (event) => {
                if (entry.isParentLink) return;
                event.preventDefault();
                showContextMenu(
                    event.clientX,
                    event.clientY,
                    entry.path,
                    entry.type,
                    entry.type === 'dir' ? entry.path : state.path || '.',
                    button,
                );
            });
            button.addEventListener('keydown', (event) => {
                if (entry.isParentLink || (event.key !== 'ContextMenu' && !(event.shiftKey && event.key === 'F10'))) return;
                event.preventDefault();
                showContextMenu(undefined, undefined, entry.path, entry.type, entry.type === 'dir' ? entry.path : state.path, button);
            });
            button.addEventListener('click', () => {
                hideContextMenu();
                if (entry.type === 'dir') {
                    loadDirectory(entry.path).catch(showError);
                } else {
                    loadFile(entry.path).catch(showError);
                }
            });
            listEl.appendChild(button);
        });
        words.sizes();  // each file's size, said now that its cell stands in the list (a scoped entry reads the cell where it is)
        // Nothing to list, under the way up when there is one: what Hidden files leaves out is said, never an empty folder.
        // Before any folder was listed (its first read failed, which the status says) the list concludes nothing.
        if (entries.length || !state.listing) return;
        const hidden = !state.showHidden && filteredEntries(true).length > 0;
        const empty = document.createElement('div');
        empty.className = 'ui-empty';
        empty.textContent = hidden ? (state.filter ? 'Only hidden files match.' : 'Only hidden files here.')
            : state.filter ? 'No matches in this folder.' : 'Folder is empty.';
        listEl.appendChild(empty);
    }

    // The list's place survives the file shown in front of it: a list out of sight forgets its scroll.
    sidebarEl.addEventListener('scroll', () => {
        if (sidebarEl.getClientRects().length) listScroll = sidebarEl.scrollTop;
    }, { passive: true });
    // Back to folder, and the layer's own close (Escape, the system Back, Telegram's Back): the list again, the draft
    // kept for its row, focus on that row.
    function closeFile() {
        renderList();
        showPane('list', listEl.querySelector('.files-entry.selected') || listEl);
    }

    // Focus stays this module's (showPane), so the layer neither takes it nor hands it back.
    function syncLayer(open) {
        if (!layers) return;
        if (open) layers.push({ id: FILE_LAYER, el: previewEl, page: true, modal: false, focus: false, opener: null,
            back: { label: state.path === '.' ? 'Files' : state.path.split('/').filter(Boolean).at(-1) || 'Files',
                steps: state.path === '.' ? ['Files'] : ['Files', { literal: state.path }] }, onClose: closeFile });
        else layers.remove(FILE_LAYER);
    }

    // A width that changes how many panes fit (a turned phone, a resized window) keeps focus in sight and the status
    // beside what it is about. The watch lives while Files is the page shown (app.js `showPage`, `ouro:page-shown`):
    // put away, the page drops its watch and its layer; shown again, the first observation re-reads its panes.
    let panes = 0;
    const panesWatch = typeof ResizeObserver === 'function' ? observe(new ResizeObserver(() => {
        const shown = panesShown();
        if (shown === panes) return;
        panes = shown;
        if (shown) showPane(layoutEl.dataset.filesView);
        else syncLayer(false);
    })) : null;
    function watchPanes(shown) {
        if (shown) {
            words.returned();  // a language that changed while the page was away: its words, said once from the facts it holds
            panesWatch?.observe(layoutEl);
            void noticeChangedElsewhere();
            return;
        }
        panesWatch?.disconnect();
        panes = 0;
        syncLayer(false);
    }
    listen(window, 'ouro:page-shown', (event) => watchPanes(event?.detail?.page === 'files'));
    let checking = false, more = false;  // one look at the open file at a time, and one more for all that asked meanwhile
    const lookAgain = () => { if (panesShown()) void noticeChangedElsewhere(); };
    listen(window, 'focus', lookAgain);
    if (stateSnapshots) disposers.push(whileWorking(stateSnapshots, lookAgain));
    if (appState?.activePage === 'files') watchPanes(true);

    // Shown again or back in front, Files reads the open file anew: another program may have saved it meanwhile (Open
    // externally hands over the file itself). So it does while something works, which may write it. Its new text takes
    // the old one's place, unless another view was asked for meanwhile; a draft kept (owner 2026-11-03) stays, and the
    // page says that the file changed under it.
    async function noticeChangedElsewhere() {
        if (checking) { more = true; return; }
        checking = true;
        try {
            do { more = false; await compareWithDisk(); } while (more);
        } finally { checking = false; }
    }
    async function compareWithDisk() {
        const { editorPath: path, editorOriginal: original, editorWritable: writable } = state, request = viewRequest;
        if (state.editorSaving || !path) return;
        const read = (from) => withinRequestLifetime((signal) => fetchJson(`/api/files/read?${new URLSearchParams({ path: from })}`, { signal }));
        let data = await read(path).catch(() => null);
        if (!data || state.editorPath !== path || state.editorOriginal !== original) return;
        const content = data.content || '', why = readOnlyWhy(data);
        // A text that grew here past what the host returns: its beginning and its length are compared, all of it when it is saved.
        const grown = writable && why.includes('size') && content !== original && original.startsWith(content) && data.size === new Blob([original]).size;
        if (data.is_text && (grown || (content === original && writable === !why.length))) return;
        const free = () => !state.editorDirty && request === viewRequest, { selectedPath } = state;
        // A link may lead to another file by now.
        if (free() && selectedPath !== path) data = await read(selectedPath).catch((error) => { if (free()) showError(error); });
        if (data && free()) samePlace(() => showFile(data, selectedPath));
        if (state.editorDirty && state.editorPath === path) showStatus('{name} was changed elsewhere; your draft does not have those changes.', 'warn', { name: state.editorFilename });
    }

    // `text` is an English template (or a fact, or several) and `params` its values: names, paths and diagnostics stay as given.
    function showStatus(text, tone = 'muted', params = {}) { words.status(text, tone, params); }

    const showError = (err, collision = '') => words.status(requestFailed(err, collision), 'error');  // collision: the 409 template (upload's differs)
    const showPathError = (err) => showError(err, 'Path already exists: {name}');
    const showUploadError = (err) => showError(err, 'File already exists: {name}');

    // `aside` reads the folder on screen again and leaves alone what is being opened meanwhile: that still opens.
    async function loadDirectory(path = '.', options = {}) {
        const { aside } = options, request = aside ? viewRequest : ++viewRequest;
        const preserveEditor = options.skipEditorReset || (!options.useBackendDefault && path === state.path);
        if (!preserveEditor && !options.skipLeaveCheck && !(await canLeaveEditor())) return;
        if (request !== viewRequest) return;
        const revision = draftRevision;
        hideContextMenu();
        const filter = state.filter.trim();  // matched by the host before its cap: a folder longer than its list is searched whole
        const query = String(new URLSearchParams({ ...(options.useBackendDefault === true ? {} : { path }), ...(filter ? { filter } : {}) }));
        reading = request;
        const data = await fetchJson(`/api/files/list${query && `?${query}`}`).finally(() => { if (reading === request) reading = 0; });
        if (aside ? path !== state.path : request !== viewRequest) return;
        if (!preserveEditor && revision !== draftRevision) {
            showStatus('New edits kept. Choose the folder again when ready to leave.');
            return;
        }
        // An answer holding part of the folder answers only the filter it was asked with: typed on meanwhile, it never
        // paints the list or its sentence, and the same folder is read again with the filter as it is now.
        if (filter !== state.filter.trim() && (filter || data.truncated)) return loadDirectory(path, { ...options, skipLeaveCheck: true });

        if (!options.keepStatus) showStatus('');
        if (!preserveEditor) {
            state.selectedPath = '';
            state.selectedType = 'dir';
            resetEditorState();
            showPane('list');
        }
        state.rootPath = data.root_path || state.rootPath;
        if ((data.path || '.') !== state.path) sidebarEl.scrollTop = listScroll = 0;  // another folder: from its first row
        state.path = data.path || '.';
        state.parentPath = data.parent_path || '.';
        state.entries = Array.isArray(data.entries) ? data.entries : [];
        state.listing = { filter: data.filter || '', cut: Boolean(data.truncated) };
        renderBreadcrumb(Array.isArray(data.breadcrumb) ? data.breadcrumb : []);
        renderList();

        if (!preserveEditor || (!state.selectedPath && !state.editorWritable)) {
            setPreview({ path: '', meta: data.truncated ? say('Only part of this folder is listed.') : '', node: chooseNote(), keepStatus: options.keepStatus });
        }
    }

    async function loadFile(path) {
        // The file already in the editor, its draft as it was (on the list alone, its row reopens it).
        if (state.selectedPath === path && state.editorPath) {
            showPane('file', previewEl);
            return;
        }
        const request = ++viewRequest;
        if (!(await canLeaveEditor()) || request !== viewRequest) return;
        const revision = draftRevision;
        hideContextMenu();
        const params = new URLSearchParams({ path });
        const data = await fetchJson(`/api/files/read?${params.toString()}`);
        if (request !== viewRequest) return;
        if (revision !== draftRevision) {
            showStatus('New edits kept. Choose the file again when ready to leave.');
            return;
        }

        state.selectedPath = path;  // the row pressed: a link's own, never the file it leads to
        state.selectedType = 'file';
        renderList();
        showFile(data, path);
        showPane('file', previewEl);  // every kind of file is shown the same way: alone on a narrow page, with Back to folder focused
    }

    // The open file drawn again leaves its reader where they were: the scroll, and a caret beside the words it stood in,
    // which lines written above them have moved.
    function samePlace(draw) {
        const box = () => previewContentEl.querySelector('.files-editor') || previewContentEl;
        const was = box(), { scrollTop, value, selectionStart: from, selectionEnd: to } = was, held = was === document.activeElement;
        draw();
        const now = box();
        if (held) {
            const moved = now.value?.endsWith(value?.slice(from)) ? now.value.length - value.length : 0;
            now.focus({ preventScroll: true });
            now.setSelectionRange?.(from + moved, to + moved);
        }
        now.scrollTop = scrollTop;
    }

    // What one read answered, in the preview.
    function showFile(data, path) {
        resetEditorState();
        const shown = { path: data.display_path || state.rootPath || 'Files', meta: sizeLine(data.size) };
        if (data.is_image && data.content_url) {
            shown.meta = sizeLine(data.size, data.media_type || say('image'));
            shown.html = `<img class="files-preview-image" src="${escapeHtmlAttr(data.content_url)}" alt="${escapeHtmlAttr(data.name || data.path || 'image')}">`;
        } else if (data.is_pdf && data.content_url) {
            shown.meta = sizeLine(data.size, say('PDF preview'));
            shown.html = `<iframe class="files-preview-frame" sandbox="allow-same-origin" src="${escapeHtmlAttr(data.content_url)}" title="${escapeHtmlAttr(data.name || 'PDF preview')}"></iframe>`;
        } else if (!data.is_text) {
            shown.node = previewNote(`This kind of file has no preview here. Download it ${shellBridgeApi(window) ? 'or open it externally' : 'to open it'}.`);
        } else {
            const content = data.content || '', name = data.name || '';
            const why = readOnlyWhy(data);
            // Save goes to the file this text was read from, wherever a link pressed leads by then.
            Object.assign(state, { editorPath: data.path || path, editorOriginalFilename: name, editorFilename: name,
                editorOriginal: content, editorValue: content, editorWritable: !why.length });
            updateEditorActions();
            const notes = why.length ? [...why.map((one) => READ_ONLY_WHY[one]).filter(Boolean), 'read-only'] : ['editable'];
            shown.meta = sizeLine(data.size, ...notes.map((note) => say(note)));
            shown.node = why.length ? sourceText(content) : renderEditor(content, { isNew: false });
            shown.readOnly = why.length > 0;
        }
        setPreview(shown);
    }

    async function downloadFile(path, { openExternal = false } = {}) {
        if (!path) return;
        const url = `/api/files/download?${new URLSearchParams({ path })}`;
        const filename = path.split('/').filter(Boolean).pop() || 'download';
        if (openExternal && await openListedFile(path)) return void showStatus('Opened {name} externally.', 'success', { name: filename });
        const result = await downloadViaHostBridge(url, filename, { openExternal });
        if (!result.native) return;
        const saved = { name: filename, path: result.path || say('Downloads') };  // the host's real path as it came
        showStatus(openExternal ? 'Opened a copy of {name}, saved to {path}. Changes made there stay in that copy.' : '{name} saved to {path}.', 'success', saved);
    }

    async function createDirectory() {
        const result = await showModal({
            title: 'New folder',
            message: 'Name',
            input: true,
            confirmLabel: 'Create',
        });
        const name = (result?.value || '').trim();
        if (!result?.confirmed || !name) return;
        await jsonPost('/api/files/mkdir', { path: state.path || '.', name });
        await loadDirectory(state.path || '.');
        showStatus('Folder {name} created.', 'success', { name });
    }

    // `but`: what the same action could not do. It stands in the status line with what was done: a narrow page shows no other.
    async function finishFileOperation(view, { directory, path = '', type = 'dir', message, but = [] }) {
        const said = [message, ...but], tone = but.length ? 'error' : 'success';
        const currentView = view.request === viewRequest;
        const replacePreview = currentView && view.revision === draftRevision;
        if (replacePreview) {
            resetEditorState();
            state.selectedPath = path;
            state.selectedType = type;
            updateEditorActions();
            setPreview({ path: path || state.rootPath, meta: but.length ? '' : message });
            // What changed is in the folder: its list says so, with the message over it on a narrow page.
            showPane('list');
        }
        showStatus(said, tone);
        // A completed write remains real, but it cannot take over newer work: what was opened meanwhile stays.
        if (!replacePreview && directory !== state.path) return;
        try {
            await loadDirectory(directory, { skipLeaveCheck: true, skipEditorReset: true, keepStatus: true, aside: !replacePreview });
            showStatus(said, tone);
        } catch (err) {
            showStatus(refreshFailed(said, err), 'error');
        }
    }

    async function pasteClipboard(destinationPath = state.path || '.') {
        const clipboard = state.clipboard;
        if (!clipboard) return;
        if (!(await canLeaveEditor())) return;
        const view = { request: viewRequest, revision: draftRevision };
        showStatus(clipboard.mode === 'move' ? 'Moving {name}…' : 'Copying {name}…', 'muted', { name: clipboard.name });
        pasteBtn.disabled = true;  // until the answer: a second press would only meet the name that this one is taking
        const data = await jsonPost('/api/files/transfer', {
            source_path: clipboard.path,
            destination_dir: destinationPath || '.',
            mode: clipboard.mode,
        }).finally(updateClipboardActions);

        if (state.clipboard === clipboard) state.clipboard = null;
        updateClipboardActions();
        await finishFileOperation(view, {
            directory: destinationPath || '.', path: data.path || '', type: data.type || '',
            message: say(clipboard.mode === 'move' ? 'Moved {path}.' : 'Copied {path}.', { path: data.display_path || data.path || clipboard.name }),
        });
    }

    async function deleteSelectedEntry(path = state.selectedPath) {
        if (!path) return;
        const entry = state.entries.find((item) => item.path === path);
        if (!entry) return;
        if (!(await canLeaveEditor())) return;

        const type = entry.is_symlink ? 'symlink' : entry.type, { name } = entry;
        const [title, message, done] = type === 'symlink'
            ? ['Delete link?', 'Delete the link "{name}"? What it leads to stays.', say('Link deleted: {name}.', { name })]
            : type === 'dir' ? ['Delete folder?', 'Delete "{name}" and all its contents? This cannot be undone.', say('Folder deleted: {name}.', { name })]
                : ['Delete file?', 'Delete "{name}"? This cannot be undone.', say('File deleted: {name}.', { name })];
        const result = await showModal({
            title, message, messageParams: { name },
            confirmLabel: 'Delete', danger: true,
        });
        if (!result?.confirmed) return;
        const view = { request: viewRequest, revision: draftRevision };
        const directory = state.path || '.';
        showStatus('Deleting {name}…', 'muted', { name });
        try {
            await jsonPost('/api/files/delete', { path, type });
        } catch (err) {  // refused: the list it was chosen from is old, so it is read again under the reason
            if (directory === (state.path || '.')) await loadDirectory(directory, { skipLeaveCheck: true, keepStatus: true }).catch(() => {});
            throw err;
        }
        await finishFileOperation(view, { directory, message: done });
    }

    // Bytes under a name nobody has: the host, an older one too, refuses a taken one (409) and replaces nothing.
    function putNew(path, file) {
        const form = new FormData();
        form.set('path', path);
        form.set('name', file.name);  // as it is: a browser writes a quote in the part's own name as %22
        form.set('file', file);
        return fetchJson('/api/files/upload', { method: 'POST', body: form });
    }

    async function uploadFiles(fileList) {
        const files = Array.from(fileList || []);
        if (!files.length) return;
        if (!(await canLeaveEditor())) return;
        const uploadPath = state.path || '.';
        const view = { request: viewRequest, revision: draftRevision };
        const landed = [], reasons = new Map();  // why a file could not land: the names it held back
        let uploaded = null, why = null;

        for (const file of files) {  // one that cannot land, a taken name, leaves the others their turn
            showStatus('Uploading {name} into {path}…', 'muted', { name: file.name, path: uploadPath });
            try {
                uploaded = await putNew(uploadPath, file);
                landed.push(file.name);
            } catch (error) {
                why ??= error;
                const { detail } = requestFailed(error, 'File already exists: {name}').params;
                reasons.set(detail, [...(reasons.get(detail) || []), file.name]);
            }
        }

        // What landed is in the folder: its list says so, with every reason beside the names it held back, the taken ones last.
        const but = [...reasons].sort(([a], [b]) => (a === undefined) - (b === undefined)).flatMap(([detail, names]) => (detail === undefined
            ? [say('File already exists: {name}', { name: names.join(', ') })]
            : [say('Not uploaded: {names}.', { names: names.join(', ') }), say('Request failed: {detail}', { detail: detail.replace(/[^.!?]$/, '$&.') })]));
        if (landed.length) await finishFileOperation(view, { directory: uploadPath, path: uploaded.path || '', type: 'file', but,
            message: why ? say('Uploaded {done} of {all}.', { done: landed.length, all: files.length })
                : say('Upload complete: {names} in {path}.', { names: landed.join(', '), path: uploadPath }) });
        else if (files.length === 1) throw why;
        else showStatus(but, 'error');
    }

    async function saveCurrentFile() {
        if (!state.editorWritable || state.editorSaving || (!state.editorDirty && !state.editorIsNew)) return;
        const relName = state.editorFilename.trim();
        if (!(state.editorIsNew ? relName : state.editorPath)) return;
        const editor = previewContentEl.querySelector('.files-editor');
        const nameInput = previewContentEl.querySelector('.files-editor-name');
        const content = state.editorValue;
        state.editorSaving = true;
        if (nameInput) nameInput.disabled = true;
        updateEditorActions();
        showStatus('Saving…');
        try {
            let data;
            if (state.editorIsNew) {  // the name may lead into a folder below this one
                const steps = `${state.path || '.'}/${relName.replace(/\\/g, '/')}`.split('/');
                const name = steps.pop();
                data = await putNew(steps.join('/'), new File([content], name));
            } else {
                const text = { path: state.editorPath, content };
                data = await jsonPost('/api/files/write', { ...text, expected: state.editorOriginal }).catch(async (err) => {
                    if (err?.body?.code !== FILE_CHANGED) throw err;
                    // Another program, or Ouroboros, saved the file since. Cancel holds the focus: the next space of whoever types on presses it.
                    const { confirmed } = await showModal({ title: 'Replace what was saved elsewhere?', confirmLabel: 'Replace', danger: true, focusCancel: true, returnFocus: editor,
                        message: '{name} was changed after it was read here. Your text will take the place of those changes.', messageParams: { name: relName } });
                    return confirmed && jsonPost('/api/files/write', text);
                });
                if (!data) return showStatus('Not saved: {name} was changed elsewhere.', 'warn', { name: relName });
            }
            if (editor !== previewContentEl.querySelector('.files-editor')) return;
            state.editorPath = data.path || state.editorPath;
            if (state.editorIsNew) Object.assign(state, { selectedPath: state.editorPath, selectedType: 'file' });
            state.editorFilename = data.name || relName;
            state.editorOriginalFilename = state.editorFilename;
            state.editorIsNew = false;
            state.editorOriginal = content;
            state.editorDirty = state.editorValue !== content;
            if (nameInput === document.activeElement) editor?.focus();
            nameInput?.remove();
            words.path(data.display_path || state.editorPath);
            words.meta(sizeLine(data.size, say('editable')));
            showStatus(state.editorDirty ? 'Saved. Newer edits are still unsaved.' : 'Saved.', 'success');
        } finally {
            state.editorSaving = false;
            if (nameInput) nameInput.disabled = false;
            updateEditorActions();
        }
        try {
            await loadDirectory(state.path || '.', { skipEditorReset: true, keepStatus: true });
        } catch (err) {
            if (editor === previewContentEl.querySelector('.files-editor')) {
                showStatus(refreshFailed(say('Saved.'), err), 'error');
            }
        }
    }

    function createNewFile(options = {}) {
        if (state.editorDirty && !options.force) return;
        hideContextMenu();
        viewRequest += 1;
        resetEditorState();  // an empty editor, then what makes it a new file's draft
        Object.assign(state, { selectedPath: '', selectedType: 'file', editorDirty: true, editorWritable: true, editorIsNew: true });
        renderList();
        updateEditorActions();
        setPreview({ path: say('New file'), meta: say('Not saved yet'), node: renderEditor('', { isNew: true }) });
        showPane('file', previewContentEl.querySelector('.files-editor-name'));
    }

    // A list the host cut at its cap or filtered itself holds part of the folder: the host filters it again (the current read,
    // if out, does so when it answers, so a folder being opened stays the one opened; one a file opened since was dropped,
    // so the filter is read now); a whole list is filtered here.
    searchEl.addEventListener('input', () => {
        state.filter = searchEl.value || '';
        if (!state.listing?.cut && !state.listing?.filter) renderList();
        else if (reading !== viewRequest) loadDirectory(state.path, { keepStatus: true }).catch(showError);
    });
    page.querySelector('#files-hidden').addEventListener('change', (event) => {
        state.showHidden = event.target.checked;
        renderList();
    });

    newFileBtn.addEventListener('click', async () => { if (await canLeaveEditor()) createNewFile({ force: true }); });
    newDirBtn.addEventListener('click', () => createDirectory().catch(showPathError));

    // A new file's draft is dropped whole: nothing was written, so nothing is asked.
    discardBtn.addEventListener('click', () => {
        if (!state.editorIsNew || state.editorSaving) return;
        state.selectedPath = '';
        state.selectedType = 'dir';
        resetEditorState();
        renderList();
        setPreview({ path: '', meta: '', node: chooseNote() });
        showPane('list', listEl);
    });

    pasteBtn.addEventListener('click', () => pasteClipboard().catch(showPathError));
    saveBtn.addEventListener('click', () => saveCurrentFile().catch(showUploadError));
    downloadBtn.addEventListener('click', () => downloadFile(state.selectedPath).catch(showError));
    openExternalBtn.addEventListener('click', () => downloadFile(state.selectedPath, { openExternal: true }).catch(showError));

    // A drag that carries files uploads here, the band's filter and location included, the overlay on the layout; any
    // other drag (words, a link) stays the browser's, so words dropped on the filter edit it as in any field.
    const onFileDrag = (type, take) => page.addEventListener(type, (event) => {
        if (!Array.from(event.dataTransfer?.types || []).includes('Files')) return;
        event.preventDefault();
        take(event);
    });

    // The overlay shows exactly while a file drag is over the page: the count of its enters not yet left.
    const dragDepth = (depth) => {
        state.dragDepth = Math.max(0, depth);
        layoutEl.classList.toggle('drag-active', state.dragDepth > 0);
    };
    onFileDrag('dragenter', () => dragDepth(state.dragDepth + 1));
    onFileDrag('dragover', (event) => {
        event.dataTransfer.dropEffect = 'copy';
    });
    onFileDrag('dragleave', () => dragDepth(state.dragDepth - 1));
    onFileDrag('drop', (event) => {
        dragDepth(0);
        hideContextMenu();
        uploadFiles(event.dataTransfer.files).catch(showUploadError);
    });

    contextMenuEl.addEventListener('click', (event) => {
        const action = event.target.closest('[data-action]')?.dataset.action;
        if (!action) return;
        const path = state.contextPath;
        const destinationPath = state.contextDestinationPath;
        hideContextMenu({ restoreFocus: true });
        if (action === 'download') {
            downloadFile(path).catch(showError);
        } else if (action === 'copy' || action === 'move') {
            const entry = state.entries.find((item) => item.path === path);
            if (entry) {
                state.clipboard = {
                    mode: action,
                    path: entry.path,
                    name: entry.name,
                    type: entry.type,
                };
                updateClipboardActions();
                showStatus(action === 'move' ? 'Move ready: {name} will be moved into the next folder where you press Paste.'
                    : 'Copy ready: {name} will be copied into the next folder where you press Paste.', 'muted', { name: entry.name });
            }
        } else if (action === 'paste') {
            pasteClipboard(destinationPath).catch(showPathError);
        } else if (action === 'delete') {
            deleteSelectedEntry(path).catch(showError);
        }
    });

    listEl.addEventListener('contextmenu', (event) => {
        if (event.target === listEl && state.clipboard) {
            event.preventDefault();
            showContextMenu(event.clientX, event.clientY, '', 'dir', state.path || '.');
        }
    });

    listEl.addEventListener('keydown', (event) => {
        if (event.target !== listEl || !state.clipboard || (event.key !== 'ContextMenu' && !(event.shiftKey && event.key === 'F10'))) return;
        event.preventDefault();
        showContextMenu(undefined, undefined, '', 'dir', state.path || '.');
    });

    page.querySelector('#files-refresh').addEventListener('click', () => {
        const request = viewRequest + 1;  // a file or folder pressed before the list came is what the person wants now
        loadDirectory(state.path || '.').then(() => request === viewRequest && noticeChangedElsewhere()).catch(showError);
    });

    listen(window, 'beforeunload', (event) => {
        if (!state.editorDirty) return;
        event.preventDefault();
        event.returnValue = '';
    });

    listen(document, 'keydown', (event) => {
        const active = document.activeElement;
        const inEditor = active && (
            active.classList?.contains('files-editor') ||
            active.classList?.contains('files-editor-name')
        );
        const dialogOpen = Boolean(document.querySelector('[aria-modal="true"]'));
        if (!page.classList.contains('active')) return;
        if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 's') {
            if (!inEditor || dialogOpen) return;
            event.preventDefault();
            if (event.repeat) return;
            saveCurrentFile().catch(showUploadError);
            return;
        }
        if (event.key === 'Delete') {
            if (inEditor || active === searchEl || dialogOpen || contextMenuBinding) return;
            event.preventDefault();
            deleteSelectedEntry().catch(showError);
        }
    });

    // Another page keeps an unsaved draft for its return (owner 2026-11-03); another file or folder still asks.
    if (typeof setBeforePageLeave === 'function') setBeforePageLeave(async ({ from }) => { if (from === 'files') hideContextMenu(); return true; });
    if (appState) appState.filesState = state;

    updateClipboardActions();
    loadDirectory('.', { useBackendDefault: true }).catch(showError);
    return () => { while (disposers.length) disposers.pop()(); };
}
