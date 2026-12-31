/** Context and Memory share one session. The interstitial comes before even a
 * catalogue read. No private query, text, item id or consent goes to storage. */
import { bindDocumentFind, presentText } from './library_reader_text.js';
import { isFindShortcut } from './chat_search.js';
import { compactModel } from './harness_presentation.js';
import { sectionHoldsTwoPanes } from './layout.js';
import { fluentIcon, SHELL_ICONS } from './page_icons.js';
import { bindScrollFade, restoreFocusWithoutReveal } from './scroll_fade.js';

const MAXIMIZE = fluentIcon('full-screen-maximize', 20, 'regular');
const SIZE_KEY = 'ouroboros.library.textSize';
const SIZES = [14, 16, 18, 20, 22, 24];
let readingSize;
const FORBIDDEN = 'Open this library directly on the computer running Ouroboros. A direct loopback connection is required, without a proxy or container bridge.';

function searchField(name, key) {
    return `<label class="ui-search">${SHELL_ICONS.search}<input type="search" data-library-${key} data-i18n-authored
        aria-label="${name}" placeholder="${name}" autocomplete="off" autocapitalize="off" spellcheck="false" enterkeyhint="search"></label>`;
}
function iconButton(key, label, icon) {
    return `<button type="button" class="btn btn-default btn-glyph" data-library-${key} title="${label}" aria-label="${label}">${icon}</button>`;
}

const READER = `
    <div class="library-panel">
        <div class="library-tools" hidden>
            <div class="library-bar">
                <div class="ui-segment-group" role="group" aria-label="View">
                    <button type="button" class="ui-segment active" data-library-view="formatted" aria-pressed="true">Formatted</button>
                    <button type="button" class="ui-segment" data-library-view="source" aria-pressed="false">Source</button>
                </div>
                <div class="library-actions">
                    <select class="ui-control library-size" data-library-size aria-label="Text size" title="Text size">
                        ${SIZES.map(size => `<option value="${size}">Aa ${size}</option>`).join('')}
                    </select>
                    ${iconButton('find', 'Find in document', SHELL_ICONS.search)}
                    ${iconButton('expand', 'Full screen', MAXIMIZE)}
                </div>
            </div>
            <div class="library-find" hidden>
                ${searchField('Find in document', 'query')}
                <span data-library-count data-i18n-authored role="status"></span>
                <div class="library-actions">
                    ${iconButton('prev', 'Previous match', SHELL_ICONS.orderUp)}
                    ${iconButton('next', 'Next match', SHELL_ICONS.orderDown)}
                    ${iconButton('close', 'Close find', SHELL_ICONS.close)}
                </div>
            </div>
        </div>
        <div class="document-reader-body-frame scroll-fade-focus-frame">
            <div class="document-reader-body library-scroll scroll-fade-y" tabindex="0" role="region" aria-label="Document text">
                <header class="library-heading" data-i18n-authored hidden>
                    <h2 dir="auto"></h2><p class="library-meta" dir="auto"></p><p class="library-note" role="note" dir="auto"></p>
                </header>
                <article class="library-article" data-i18n-authored></article>
                <div class="library-status" role="status"></div>
            </div>
        </div>
    </div>`;

/** A paragraph rewraps as the reader fills the window. Keep the line under the
 * upper margin, not its old pixel offset. */
function readingPlace(scroll, article) {
    const doc = scroll.ownerDocument;
    const top = scroll.scrollTop;
    if (!top) return () => { scroll.scrollTop = 0; };
    const box = scroll.getBoundingClientRect();
    const x = article.getBoundingClientRect().left + 12, y = box.top + 44;
    const point = doc.caretPositionFromPoint?.(x, y) || doc.caretRangeFromPoint?.(x, y);
    const node = point?.offsetNode || point?.startContainer;
    const range = doc.createRange();
    if (node?.nodeType !== 3 || !article.contains(node)) return () => { scroll.scrollTop = top; };
    const offset = point.offset ?? point.startOffset;
    const distance = () => {
        range.setStart(node, Math.max(0, Math.min(offset, node.length - 1)));
        range.setEnd(node, Math.min(offset + 1, node.length));
        return range.getBoundingClientRect().top - scroll.getBoundingClientRect().top;
    };
    const before = distance();
    return () => { scroll.scrollTop += distance() - before; };
}

// Keep the same panel and the same DOM selection. Only its available measure changes.
function fullScreen(panel, scroll, article, finder, resize) {
    const sheet = panel.closest('.library-sheet');
    const expand = panel.querySelector('[data-library-expand]');
    function toggle() {
        const restore = readingPlace(scroll, article);
        const follow = finder.visible();
        const on = sheet.classList.toggle('library-full');
        const name = on ? 'Exit full screen' : 'Full screen';
        expand.title = name;
        expand.setAttribute('aria-label', name);
        expand.innerHTML = on ? SHELL_ICONS.close : MAXIMIZE;
        resize();
        restore();
        if (follow) finder.restore();
    }
    expand.onclick = toggle;
    return { exit: toggle, active: () => Boolean(sheet?.classList.contains('library-full')) };
}

function createReader(pane, kind, read, resize) {
    const doc = pane.ownerDocument;
    const panel = pane.querySelector('.library-panel');
    const tools = panel.querySelector('.library-tools');
    const scroll = panel.querySelector('.library-scroll');
    const article = panel.querySelector('.library-article');
    const heading = panel.querySelector('.library-heading');
    const status = panel.querySelector('.library-status');
    const finder = bindDocumentFind(panel, article, scroll);
    const full = fullScreen(panel, scroll, article, finder, resize);
    const size = panel.querySelector('[data-library-size]');
    if (readingSize == null) {
        let saved;
        try { saved = Number(doc.defaultView?.localStorage.getItem(SIZE_KEY)); }
        catch { /* Private browsing can deny storage. */ }
        readingSize = SIZES.includes(saved) ? saved : 16;
    }
    function setSize() {
        size.value = String(readingSize);
        article.style?.setProperty?.('--library-text-size', `${readingSize}px`);
    }
    setSize();
    size.onchange = () => {
        const restore = readingPlace(scroll, article);
        const follow = finder.visible();
        const value = Number(size.value);
        if (!SIZES.includes(value)) return;
        readingSize = value;
        setSize();
        restore();
        if (follow) finder.restore();
        try { doc.defaultView.localStorage.setItem(SIZE_KEY, size.value); }
        catch { /* Storage is optional; the two pages still share this window's choice. */ }
    };
    const offFade = bindScrollFade(scroll);
    const buttons = panel.querySelectorAll('[data-library-view]');
    let request, stopText, current, data;
    const shortcut = event => {
        if (!isFindShortcut(event, doc.defaultView) || tools.hidden || !panel.getClientRects().length || panel.closest('[inert]')) return;
        if (doc.querySelector('dialog[open]:last-of-type')?.contains(panel) === false) return;
        event.preventDefault();
        finder.reveal();
    };
    doc.addEventListener('keydown', shortcut);
    function draw(view) {
        stopText?.();
        for (const button of buttons) {
            const chosen = button.dataset.libraryView === view;
            button.setAttribute('aria-pressed', String(chosen));
            button.classList.toggle('active', chosen);
        }
        finder.reset();
        scroll.scrollTop = 0;
        article.setAttribute('aria-busy', 'true');
        status.textContent = 'Formatting…';
        // A knowledge header is YAML, not a Markdown heading. Source always
        // keeps it, as does a note with no separate body.
        const source = view === 'source';
        const body = !source && data.header_units ? data.text.slice(data.header_units) : data.text;
        const shown = body !== data.text && !body.trim() ? data.text : body;
        heading.querySelector('.library-note').textContent = [data.notice,
            shown !== data.text && 'Note metadata is available in Source.'].filter(Boolean).join(' ');
        stopText = presentText(article, shown, source, () => {
            article.setAttribute('aria-busy', 'false');
            status.textContent = data.text || data.notice ? '' : 'This document is empty.';
            finder.ready();
        });
    }
    for (const button of buttons) button.onclick = () => {
        if (!button.classList.contains('active')) draw(button.dataset.libraryView);
    };
    function reset() {
        request?.abort();
        current = null;
        data = null;
        stopText?.();
        stopText = null;
        finder.close(false);
        finder.reset();
        tools.hidden = true;
        heading.hidden = true;
        for (const node of heading.children) node.textContent = '';
        article.replaceChildren();
        article.setAttribute('aria-busy', 'false');
        status.textContent = kind === 'context' ? 'Choose a call to read its request.' : 'Choose a document to read it here.';
    }
    async function show(item, retry = false) {
        scroll.focus({ preventScroll: true });
        if (!retry && current === item) return;
        reset();
        request = new AbortController();
        const { signal } = request;
        current = item;
        heading.hidden = false;
        heading.querySelector('h2').textContent = item.title;
        // A note's summary or status can have changed since the catalogue was loaded.
        heading.querySelector('.library-meta').textContent = kind === 'context'
            ? ['List snapshot', dateOf(item.ts)?.toLocaleString(), item.subtitle, item.detail, item.id].filter(Boolean).join(' · ')
            : item.id.startsWith('note:') ? item.subtitle : [dateOf(item.ts)?.toLocaleString(), item.subtitle].filter(Boolean).join(' · ');
        heading.querySelector('.library-note').textContent = '';
        article.setAttribute('aria-busy', 'true');
        status.textContent = 'Loading document…';
        scroll.scrollTop = 0;
        let answer;
        try {
            answer = await read({ id: item.id, signal });
        } catch (error) {
            if (signal.aborted) return;
            article.setAttribute('aria-busy', 'false');
            status.textContent = error?.status === 403 ? FORBIDDEN : 'Could not open this document.';
            if (error?.status === 403) return;
            const retryButton = doc.createElement('button');
            retryButton.type = 'button';
            retryButton.className = 'btn btn-default';
            retryButton.textContent = 'Retry';
            retryButton.onclick = () => show(item, true);
            status.append(retryButton);
            return;
        }
        if (signal.aborted) return;
        data = answer;
        heading.querySelector('h2').textContent = answer.title || item.title;
        tools.hidden = false;
        draw('formatted');
    }
    reset();
    return { show, reset, full, destroy() {
        doc.removeEventListener('keydown', shortcut);
        reset();
        offFade();
    } };
}

function dateOf(ts) {
    if (!ts) return null;
    const date = new Date(ts);
    return Number.isNaN(date.getTime()) ? null : date;
}

function rowFor(doc, item, calls) {
    const button = doc.createElement('button');
    button.className = 'section-row';
    button.type = 'button';
    button.dataset.libraryItem = item.id;
    button.innerHTML = `<span class="section-row-words library-words">
        <span class="library-line"><span class="section-row-title" dir="auto"></span><time class="section-row-answer"></time></span>
        <span class="section-row-answer library-sub" dir="auto"></span><span class="section-row-answer library-detail" dir="auto"></span>
        </span><span class="section-row-end" aria-hidden="true">${SHELL_ICONS.chevron}</span>`;
    button.querySelector('.section-row-title').textContent = calls ? compactModel(item.title) : item.title;
    if (calls) button.title = `${item.title}\n${item.id}`;
    const date = dateOf(item.ts);
    if (date) {
        const time = button.querySelector('time');
        time.dateTime = item.ts;
        time.textContent = date.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', second: calls ? '2-digit' : undefined });
        time.title = date.toLocaleString();
    }
    button.querySelector('.library-sub').textContent = item.subtitle || '';
    button.querySelector('.library-detail').textContent = item.detail || '';
    return button;
}

/** Each cursor appends to this query only. A changed search retires even an
 * uncooperative pending page before the debounce starts. */
function bindCatalogue(shell, kind, list, select, clearSelection) {
    const doc = shell.ownerDocument;
    const search = shell.querySelector('[data-library-search]');
    const groups = shell.querySelector('.section-list');
    const collection = shell.querySelector('[data-library-group]');
    search.maxLength = 512;
    const status = shell.querySelector('.library-list-status');
    const notice = shell.querySelector('.library-note');
    const more = shell.querySelector('[data-library-more]');
    const rail = shell.querySelector('.library-list');
    const sections = new Map();
    let timer, request, chosenId, cursor = '', stale = false;
    const today = new Date().toDateString();
    function append(item) {
        const date = dateOf(item.ts);
        const key = item.group || (date?.toDateString() === today ? 'Today' : date?.toLocaleDateString(undefined, { dateStyle: 'medium' })) || '';
        let rows = sections.get(key);
        if (!rows) {
            const section = doc.createElement('section');
            section.className = 'section-group';
            if (key) {
                const title = doc.createElement('h3');
                title.className = 'section-group-title';
                title.textContent = key;
                section.append(title);
            }
            rows = doc.createElement('div');
            rows.className = 'ui-card section-rows';
            section.append(rows);
            groups.append(section);
            sections.set(key, rows);
        }
        const row = rowFor(doc, item, kind === 'context');
        if (item.id === chosenId) row.setAttribute('aria-current', 'page');
        row.onclick = () => {
            groups.querySelector('[aria-current="page"]')?.removeAttribute('aria-current');
            chosenId = item.id;
            row.setAttribute('aria-current', 'page');
            select(item, row);
        };
        rows.append(row);
        return row;
    }
    async function load() {
        request = new AbortController();
        const { signal } = request;
        more.disabled = true;
        status.textContent = 'Loading…';
        let page;
        try {
            const group = collection?.value;
            page = await list({ query: search.value.trim(), cursor, signal, ...(group ? { group } : {}) });
        } catch (error) {
            if (signal.aborted) return;
            status.textContent = error?.status === 403 ? FORBIDDEN : 'Could not load the list.';
            if (error?.status === 403) { more.hidden = true; return; }
            stale = Boolean(cursor && error?.status === 400);
            if (stale) status.textContent = 'The list has changed.';
            more.textContent = stale ? 'Refresh list' : 'Retry';
            more.disabled = more.hidden = false;
            return;
        }
        if (signal.aborted) return;
        let first;
        for (const item of page.items) {
            const row = append(item);
            first ??= row;
        }
        if (page.notice && !notice.textContent.includes(page.notice)) {
            notice.textContent = [notice.textContent, page.notice].filter(Boolean).join(' ');
        }
        cursor = page.next_cursor || '';
        status.textContent = cursor && !first ? 'No matches in this batch.' : sections.size ? '' : search.value.trim() ? 'No matches.'
            : kind === 'context' ? 'No saved calls.' : 'No documents available.';
        more.textContent = 'Show more';
        more.disabled = false;
        more.hidden = !cursor;
        return first;
    }
    function refresh(immediate) {
        clearTimeout(timer);
        request?.abort();
        cursor = '';
        stale = false;
        sections.clear();
        chosenId = null;
        clearSelection();
        groups.replaceChildren();
        notice.textContent = '';
        status.textContent = 'Loading…';
        more.hidden = true;
        rail.scrollTop = 0;
        if (immediate) void load();
        else timer = setTimeout(load, 220);
    }
    if (collection) collection.onchange = () => refresh(true);
    search.oninput = () => refresh(false);
    search.onkeydown = event => {
        if (event.key === 'Escape' && search.value) { event.preventDefault(); search.value = ''; refresh(true); }
        if (event.key === 'Enter' && !event.isComposing) { event.preventDefault(); refresh(true); }
    };
    more.onclick = async event => {
        if (stale) { refresh(true); return; }
        const keyboard = !event.detail;
        const first = await load();
        if (first?.isConnected && keyboard && doc.activeElement === doc.body) first.focus();
    };
    refresh(true);
    return () => { clearTimeout(timer); request?.abort(); };
}

function openLibrary(root, kind, { list, read, onBack }) {
    const calls = kind === 'context';
    root.innerHTML = `<div class="section-shell" data-section-view="auto">
        <div class="section-rail scroll-fade-y library-list">
            ${calls ? '' : `<select class="ui-control" data-library-group aria-label="Collection">
                <option value="">All memory</option><option value="Core">Core</option><option value="People">People</option>
                <option value="Knowledge">Knowledge</option><option value="Chronicle">Chronicle</option></select>`}
            ${searchField(calls ? 'Model, task or call ID' : 'Search titles and summaries', 'search')}
            <p class="library-note" role="note" data-i18n-authored></p>
            <div class="section-list" data-i18n-authored></div>
            <div class="library-list-status" role="status"></div>
            <button type="button" class="btn btn-default" data-library-more hidden>Show more</button>
        </div>
        <div class="section-pane">${READER}</div>
    </div>`;
    root.classList.add('section-place');
    const shell = root.querySelector('.section-shell');
    const rail = shell.querySelector('.library-list');
    const pane = shell.querySelector('.section-pane');
    const scroll = pane.querySelector('.library-scroll');
    const reader = createReader(pane, kind, read, resize);
    const offFade = bindScrollFade(rail);
    let chosen, listTop = 0, pageTop = 0;
    function back() {
        pageTop = scroll.scrollTop;
        shell.dataset.sectionView = 'auto';
        resize();
        rail.scrollTop = listTop;
        restoreFocusWithoutReveal(chosen?.isConnected ? chosen : rail.querySelector('input'));
    }
    function resize() {
        if (reader.full.active()) shell.dataset.sectionView = 'page';
        const alone = shell.dataset.sectionView === 'page' && !sectionHoldsTwoPanes(root);
        onBack?.(reader.full.active() ? reader.full.exit : alone ? back : null);
    }
    const observer = new ResizeObserver(resize);
    observer.observe(root);
    const offList = bindCatalogue(shell, kind, list, (item, button) => {
        listTop = rail.scrollTop;
        const reopen = shell.dataset.sectionView === 'auto' && chosen === button;
        chosen = button;
        shell.dataset.sectionView = 'page';
        resize();
        void reader.show(item);
        if (reopen) scroll.scrollTop = pageTop;
    }, () => {
        chosen = null;
        reader.reset();
        shell.dataset.sectionView = 'auto';
        resize();
    });
    rail.querySelector('input').focus({ preventScroll: true });
    return () => {
        observer.disconnect();
        offList();
        reader.destroy();
        offFade();
        root.closest('.library-sheet')?.classList.remove('library-full');
        root.classList.remove('section-place');
    };
}

/** Mount only while this place is shown. Leaving drops the entire private view. */
export function mountLibraryReader(root, kind, options) {
    const memory = kind === 'memory';
    root.innerHTML = `<div class="library-gate scroll-fade-y">
        <section class="ui-card library-permission">
            <h2>${memory ? 'This is private memory' : 'These are private requests'}</h2>
            <p>${memory ? 'These records may contain personal information, private conversations and Ouroboros’s own interpretations of people and events. Some observations may be incomplete or mistaken.'
        : 'Saved model requests may contain private conversations, files and personal information. Only continue if you can read them privately.'}</p>
            <p>Open directly on this computer. Masking cannot catch every secret.</p>
            <div class="ui-section-actions">
                <button type="button" class="btn btn-default" data-library-cancel>Cancel</button>
                <button type="button" class="btn btn-default" data-primary data-library-continue>Continue</button>
            </div>
        </section>
    </div>`;
    let dispose = bindScrollFade(root.querySelector('.library-gate'));
    root.querySelector('[data-library-cancel]').onclick = () => options.onCancel();
    root.querySelector('[data-library-continue]').onclick = () => {
        dispose();
        dispose = openLibrary(root, kind, options);
    };
    return () => { dispose(); root.replaceChildren(); };
}
