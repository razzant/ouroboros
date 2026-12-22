/** One private visit lasts only while that page is open. Never preload a shelf. */
import { fetchJson, withinRequestLifetime } from './api_client.js';
import { bindPageHeader, renderPageHeader } from './page_header.js';
import { mountLibraryReader } from './library_reader.js';

export function initContext(ctx) {
    return libraryPage(ctx, 'page-context', { page: 'context', named: false });
}

export function initMemory(ctx) {
    return libraryPage(ctx, 'page-memory', { page: 'memory', named: false });
}

function libraryPage({ state, showPage }, id, header) {
    const section = document.createElement('div');
    section.id = id;
    section.className = 'page app-page-glass';
    section.innerHTML = renderPageHeader(header);
    const root = document.createElement('div');
    root.className = 'library-body';
    section.append(root);
    document.getElementById('content').append(section);
    const releaseHeader = bindPageHeader(section.querySelector('.app-page-header'));
    const kind = header.page;
    // Keep searches and private identifiers out of browser history and access logs.
    const request = ({ signal, ...selection }) => withinRequestLifetime(transport => fetchJson('/api/library', {
        method: 'POST', cache: 'no-store', signal: transport, redirect: 'error',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...selection, kind, acknowledged: true }),
    }, { requireBody: true }), { signal });
    let dispose;
    function leave() {
        dispose?.();
        dispose = null;
        root.replaceChildren();
    }
    function sync() {
        if (state.activePage !== kind) return leave();
        // A retained shell may predate the two libraries' stylesheet.
        if (!document.querySelector('link[href^="/static/library_reader.css"]')) {
            const sheet = document.createElement('link');
            sheet.rel = 'stylesheet';
            sheet.href = '/static/library_reader.css';
            document.head.append(sheet);
        }
        dispose ??= mountLibraryReader(root, kind, {
            list: request, read: request, onCancel: () => showPage('chat', { map: true }),
        });
    }
    window.addEventListener('ouro:page-shown', sync);
    window.addEventListener('pagehide', leave);
    window.addEventListener('pageshow', sync);
    sync();
    return () => {
        window.removeEventListener('ouro:page-shown', sync);
        window.removeEventListener('pagehide', leave);
        window.removeEventListener('pageshow', sync);
        leave();
        releaseHeader?.();
    };
}
