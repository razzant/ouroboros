/** Dashboard › Logs opens one sheet. Switching books ends the previous private visit. */
import { fetchJson, withinRequestLifetime } from './api_client.js';
import { bindDialogLayer } from './layers.js';
import { mountLibraryReader } from './library_reader.js';
import { SHELL_ICONS } from './page_icons.js';
import { bindDialogFocus } from './ui_interactions.js';

// Only the route goes into the URL; neither an id nor a private search belongs there.
function requestFor(kind) {
    return ({ signal, ...selection }) => withinRequestLifetime(transport => fetchJson('/api/library', {
        method: 'POST', cache: 'no-store', signal: transport, redirect: 'error',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...selection, kind, acknowledged: true }),
    }, { requireBody: true }), { signal });
}

function openSheet(opener, onClosed) {
    const sheet = document.createElement('dialog');
    sheet.className = 'document-reader library-sheet';
    sheet.setAttribute('aria-modal', 'true');
    sheet.setAttribute('aria-label', 'Private library');
    sheet.innerHTML = `<div class="document-reader-panel">
        <header class="library-head">
            <button type="button" class="btn btn-default btn-glyph" data-library-back aria-label="Back to list" hidden>${SHELL_ICONS.back}</button>
            <div class="ui-segment-group" role="group" aria-label="Library">
                <button type="button" class="ui-segment" data-library-kind="context">Context</button>
                <button type="button" class="ui-segment" data-library-kind="memory">Memory</button>
            </div>
            <button type="button" class="btn btn-default btn-glyph" data-library-exit aria-label="Close library">${SHELL_ICONS.close}</button>
        </header>
        <div class="library-body"></div></div>`;
    const root = sheet.querySelector('.library-body');
    const back = sheet.querySelector('[data-library-back]');
    const books = sheet.querySelectorAll('[data-library-kind]');
    let dispose, stepBack, current;
    function visit(kind) {
        if (kind === current) return;
        dispose?.();
        current = kind;
        stepBack = null;
        back.hidden = true;
        for (const book of books) {
            const chosen = book.dataset.libraryKind === kind;
            book.classList.toggle('active', chosen);
            book.setAttribute('aria-pressed', String(chosen));
        }
        const request = requestFor(kind);
        dispose = mountLibraryReader(root, kind, {
            list: request, read: request, onCancel: close,
            onBack(fn) { stepBack = fn; back.hidden = !fn; },
        });
    }
    function previous() {
        if (stepBack) stepBack();
        else close();
    }
    function close() {
        if (!sheet.isConnected) return;
        dispose();
        release();
        sheet.close();
        offFocus();
        sheet.remove();
        onClosed();
        for (const name of leaveEvents) window.removeEventListener(name, close);
    }
    const leaveEvents = ['pagehide', 'ouro:page-shown', 'ouro:dashboard-subtab-shown', 'ouro:dashboard-subtab-hidden'];
    for (const name of leaveEvents) window.addEventListener(name, close);
    for (const book of books) book.onclick = () => visit(book.dataset.libraryKind);
    back.onclick = previous;
    sheet.querySelector('[data-library-exit]').onclick = close;
    sheet.onclick = event => { if (event.target === sheet) close(); };
    sheet.oncancel = event => { event.preventDefault(); previous(); };
    sheet.onclose = close;
    visit('context');
    document.body.append(sheet);
    sheet.showModal();
    const release = bindDialogLayer(sheet, previous);
    const offFocus = bindDialogFocus(sheet, { initialFocus: sheet.querySelector('[data-library-cancel]'),
        returnFocus: opener, preventScroll: true, onEscape: previous });
    return close;
}

export function bindLibrary(button) {
    let close;
    button.onclick = () => { close?.(); close = openSheet(button, () => { close = null; }); };
    return () => { close?.(); button.onclick = null; };
}
