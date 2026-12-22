/** Long private documents: give the page back between Markdown runs. The exact
 * text always remains the Source; neither view hydrates links, images or diagrams. */
import { bindRenderedMarkdown, mountChatMarkdown } from './chat_markdown.js';

// A rendering quantum, not a document limit. Keep a paragraph, table or fenced
// block together. An oversized unit reads literally instead of sending an
// unbounded sentence (or JSON line) through a Markdown parser on the UI thread.
const RUN = 12 * 1024;
export function* readingRuns(text) {
    let start = 0, cut = 0, fence = '';
    for (let at = 0; at < text.length;) {
        const lf = text.indexOf('\n', at);
        const end = lf < 0 ? text.length : lf + 1;
        const line = text.slice(at, end);
        const mark = /^ {0,3}(`{3,}|~{3,})/.exec(line)?.[1];
        if (fence) {
            if (mark?.[0] === fence[0] && mark.length >= fence.length && line.trim() === mark) fence = '';
        } else if (mark) {
            cut = at;
            fence = mark;
        }
        if (end - start > RUN && cut > start) {
            yield text.slice(start, cut);
            start = cut;
        }
        if (!fence && (mark || !line.trim())) cut = end;
        at = end;
    }
    if (start < text.length) yield text.slice(start);
}

function readingBlock(doc, text) {
    const block = doc.createElement('div');
    if (text.length > RUN) {
        block.className = 'document-reader-source';
        block.textContent = text;
        return block;
    }
    mountChatMarkdown(block, text, { softBreaks: true });
    // Use the room's sanitised reading, deliberately not its interactive pass.
    // Strip even sanctioned outgoing links before attaching to the live page.
    for (const link of block.querySelectorAll('a')) link.replaceWith(...link.childNodes);
    for (const button of block.querySelectorAll('button')) button.remove();
    for (const diagram of block.querySelectorAll('.md-chart, .md-mermaid')) {
        const pre = doc.createElement('pre');
        pre.className = 'document-reader-source';
        pre.textContent = diagram.textContent;
        diagram.replaceWith(pre);
    }
    return block;
}

/** Each replacement owns its pending frame, the bound overflow readers and
 * completion. A cancelled view cannot announce or paint a later document. */
export function presentText(article, text, source, onReady) {
    article.replaceChildren();
    article.className = `library-article ${source ? 'document-reader-source' : 'document-reader-markdown'}`;
    if (source) {
        article.textContent = text;
        onReady();
        return () => {};
    }
    const runs = readingRuns(text);
    let frame, unbind;
    const paint = () => {
        const until = performance.now() + 8;
        do {
            const run = runs.next();
            if (run.done) {
                frame = null;
                unbind = bindRenderedMarkdown(article);
                onReady();
                return;
            }
            article.append(readingBlock(article.ownerDocument, run.value));
        } while (performance.now() < until);
        frame = requestAnimationFrame(paint);
    };
    paint();
    return () => {
        if (frame != null) cancelAnimationFrame(frame);
        unbind?.();
    };
}

/** Literal, case-insensitive matches. Store only starts; even a one-letter
 * query in a giant request creates just one live DOM Range. */
export function findOffsets(text, query) {
    if (!query) return [];
    const needle = new RegExp(query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'giu');
    const starts = [];
    for (let hit; (hit = needle.exec(text));) starts.push(hit.index);
    return starts;
}

// One index per view, not per keystroke. A run of inline nodes (plain words,
// emphasis, inline code) is searchable as one sentence without markup.
function indexText(article) {
    const walker = article.ownerDocument.createTreeWalker(article, 4); // SHOW_TEXT
    const nodes = [], parts = [];
    let length = 0;
    for (let node; (node = walker.nextNode());) {
        if (!node.length) continue;
        nodes.push({ node, start: length });
        parts.push(node.data);
        length += node.length;
    }
    const locate = (offset) => {
        let lo = 0, hi = nodes.length;
        while (lo + 1 < hi) {
            const mid = (lo + hi) >>> 1;
            if (nodes[mid].start > offset) hi = mid;
            else lo = mid;
        }
        const { node, start } = nodes[lo];
        return [node, offset - start];
    };
    function rangeAt(start, width) {
        const range = article.ownerDocument.createRange();
        range.setStart(...locate(start));
        const [node, last] = locate(start + width - 1);
        range.setEnd(node, last + 1);
        return range;
    }
    return { text: parts.join(''), rangeAt };
}

function showHit(range, scroll) {
    const rect = range.getClientRects()[0];
    if (!rect) return;
    const horizontal = range.startContainer.parentElement.closest('.scroll-fade-x');
    if (horizontal) {
        const box = horizontal.getBoundingClientRect();
        horizontal.scrollLeft += rect.left - box.left - box.width / 2;
    }
    scroll.scrollTop += rect.top - scroll.getBoundingClientRect().top - scroll.clientHeight / 3;
}

/** Find owns a single highlight. On older engines use a native selection,
 * removing it only while it is still our range. The owner's selection stays. */
export function bindDocumentFind(panel, article, scroll) {
    const doc = article.ownerDocument;
    const win = doc.defaultView;
    const bar = panel.querySelector('.library-find');
    const query = panel.querySelector('[data-library-query]');
    const count = panel.querySelector('[data-library-count]');
    const open = panel.querySelector('[data-library-find]');
    const prev = panel.querySelector('[data-library-prev]');
    const next = panel.querySelector('[data-library-next]');
    let index, active, found = [], at = 0, pending = false;
    function clear() {
        if (!active) return;
        win.CSS?.highlights?.delete('library-match');
        const selection = doc.getSelection();
        if (selection?.rangeCount && selection.getRangeAt(0) === active) selection.removeAllRanges();
        active = null;
    }
    function move(step, revealHit = true) {
        clear();
        prev.disabled = next.disabled = !found.length;
        if (!found.length) {
            count.textContent = query.value ? (pending ? '…' : '0 / 0') : '';
            return;
        }
        at = (at + step + found.length) % found.length;
        count.textContent = `${at + 1} / ${found.length}`;
        active = index.rangeAt(found[at], query.value.length);
        if (win.CSS?.highlights && win.Highlight) {
            win.CSS.highlights.set('library-match', new win.Highlight(active));
        } else {
            const selection = doc.getSelection();
            selection.removeAllRanges();
            selection.addRange(active);
        }
        if (revealHit) showHit(active, scroll);
    }
    function search() {
        found = [];
        at = 0;
        if (!pending && query.value) {
            index ??= indexText(article);
            found = findOffsets(index.text, query.value);
        }
        move(0);
    }
    function reveal() {
        if (open.disabled || open.closest('[hidden]')) return;
        bar.hidden = false;
        open.setAttribute('aria-expanded', 'true');
        query.focus();
        query.select();
    }
    function close(refocus = true) {
        clear();
        found = [];
        bar.hidden = true;
        query.value = count.textContent = '';
        prev.disabled = next.disabled = true;
        open.setAttribute('aria-expanded', 'false');
        if (refocus) open.focus({ preventScroll: true });
    }
    open.onclick = reveal;
    query.maxLength = 4096;
    panel.querySelector('[data-library-close]').onclick = () => close();
    prev.onclick = () => move(-1);
    next.onclick = () => move(1);
    query.oninput = search;
    query.onkeydown = event => {
        if (event.key === 'Enter' && !event.isComposing) {
            event.preventDefault();
            move(event.shiftKey ? -1 : 1);
        }
    };
    panel.addEventListener('keydown', event => {
        if (event.isComposing || event.defaultPrevented || event.key !== 'Escape' || bar.hidden) return;
        event.preventDefault();
        if (query.value) { query.value = ''; search(); }
        else close();
    });
    return {
        reveal, close,
        restore() { if (active) move(0, false); },
        reset() { clear(); index = null; pending = true; search(); },
        ready() { pending = false; search(); },
    };
}
