// The skill detail sheet (UX §3, board B2c): everything needed to decide to
// install, or to understand an installed skill, on the delivered-document
// reader's geometry — a dialog over the page, a full sheet on a phone. The head
// comes from the card at once; the body reads the source's full entry and says
// so while it does. Close, Escape, Back and the backdrop return focus to the opener.
import { bindDialogFocus } from './ui_interactions.js';
import { bindDialogLayer } from './layers.js';
import { bindScrollFade } from './scroll_fade.js';
import { SHELL_ICONS } from './page_icons.js';
import { disposeNotices } from './toast.js';
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';
import { bindRenderedMarkdown, mountChatMarkdown, destroyChatMarkdown } from './chat_markdown.js';
import { mountConnectorPlaces } from './connector_places.js';
import { mountSkillSignIn } from './skill_sign_in.js';
import { fmt, tx } from './i18n.js';
import { reviewSentence } from './skill_card_renderer.js';
import {
    authored, catalogWhoHtml, connectsServices, declaredPermissionWords, displayAddress, externalLinkHtml, grantItemLabel, officialMarkHtml, permissionWords, popularityText,
    relativeAge, repoLabel, routeExternalLink, skillOfferChanged, skillTitle, sourceWords, trustSentence, versionText,
} from './skill_presentation.js';

function section(title, html) {
    return html ? `<section class="skills-sheet-section"><h3>${escapeHtml(title)}</h3>${html}</section>` : '';
}

const note = (html) => (html ? `<p class="skills-sheet-note">${html}</p>` : '');

function versionsHtml(detail, item, installed) {
    const rows = Array.isArray(detail?.versions) && detail.versions.length
        ? detail.versions
        : (item.version ? [{ version: item.version, date: item.updated_at, current: true }] : []);
    const lines = rows.map((row) => [...[versionText(row.version), relativeAge(row.date), row.current ? 'current' : ''].filter(Boolean).map(escapeHtml),
        ...(row.note ? [authored(row.note)] : [])].join(' · '));
    if (installed?.version) lines.unshift(`You have ${escapeHtml(versionText(installed.version))}.`);
    if (item.withdrawn) lines.push(`${escapeHtml(versionText(item.version))} was withdrawn${item.withdrawn.reason ? `: ${authored(item.withdrawn.reason)}` : '.'}`);
    return lines.length ? `<p>${lines.join('<br>')}</p>` : '';
}

function usesHtml(detail, item, declared = false) {
    if (!Array.isArray(detail?.uses) && !Array.isArray(item.permissions) && !Array.isArray(item.needs_keys)) return '';
    // The entry's own words come from its permission ids (the cards say the same);
    // an id this page has no word for keeps the source's label. An installed skill's own declaration (`declared`) is
    // never dropped: an id with no word stands as declared, like the card's Can use.
    const uses = Array.isArray(detail?.uses) ? detail.uses.filter((use) => use && typeof use === 'object') : null;
    const permissions = uses ? uses.filter((use) => use.kind !== 'key') : (item.permissions || []).map((id) => ({ id }));
    const words = [];
    for (const use of permissions) {
        const word = declared ? declaredPermissionWords([use.id])[0] : permissionWords([use.id])[0] || String(use.label || '');
        if (word && !words.includes(word)) words.push(word);
    }
    const keys = uses ? uses.filter((use) => use.kind === 'key').map((use) => String(use.id || '')).filter(Boolean) : (item.needs_keys || []);
    const named = keys.map((id) => (grantItemLabel(id) === id ? authored(id) : `<span>${escapeHtml(grantItemLabel(id))}</span>`));
    return `<p>${words.length ? words.map(escapeHtml).join(' · ') : 'Nothing beyond its own folder'}</p>${note(`Your keys: ${named.join(', ') || 'none'}`)}`;
}

function authorRepoHtml(item) {
    if (!item.author_repo) return '';
    const parts = [externalLinkHtml(item.author_repo, repoLabel(item.author_repo), true)];
    const stars = item.signals?.author_repo_stars;
    if (typeof stars === 'number') parts.push(`★ ${escapeHtml(String(stars))} ${stars === 1 ? 'star' : 'stars'} on ${authored(repoLabel(item.author_repo))}`);
    return `<p>${parts.join(' · ')}</p>${note('The source keeps a pointer to this repository; the author keeps the stars, issues and releases.')}`;
}

function linksHtml(detail, item) {
    const links = detail?.links && typeof detail.links === 'object' && !Array.isArray(detail.links) ? detail.links : {};
    const comments = item.signals?.comments;
    const rows = [
        [links.author_repo || item.author_repo, 'Author’s repository'],
        [links.discussion || item.signals?.discussion_url, `Discussion${typeof comments === 'number' ? ` (${comments})` : ''}`],
        item.source_name ? [links.repo || item.repo_url, fmt('{source} repository', { source: sourceWords(item.source_name) }), true] : [links.repo || item.repo_url, 'Source repository'],
    ].filter(([url]) => url);
    return rows.length ? `<p>${rows.map((row) => externalLinkHtml(...row)).join(' · ')}</p>` : '';
}

// The sheet is named as the card that opened it (`item` carries that card's title: a Browse card's catalog title, a
// Skills card's own); the id stays in Details. The name is authored, so no view translates it differently.
const sheetTitle = (item) => skillTitle(item);

function detailsHtml(item, installed) {
    const rows = [
        ['ID', sheetTitle(item) !== item.name ? item.name : ''],
        ['Source', [sourceWords(item.source_name), displayAddress(item.repo_url)].filter(Boolean).join(' · ')],
        ['Exact version', [versionText(item.version), item.digest || ''].filter(Boolean).join(' · ')],
        ['Installed folder', installed?.payload_root || ''],
        ['Ouroboros’s check', installed?.install?.check?.notes || ''],
    ].filter(([, value]) => value);
    if (!rows.length) return '';
    return `<details class="ui-disclosure skills-details skills-sheet-details"><summary>Details</summary><dl class="skills-sheet-facts">${rows.map(([label, value]) =>
        `<div><dt>${escapeHtml(label)}</dt><dd data-i18n-authored>${escapeHtml(value)}</dd></div>`).join('')}</dl></details>`;
}

/**
 * Open the sheet. `item` is the catalog entry (or the installed skill seen as
 * one); `actionsHtml` mirrors the card's action row; `onAction(action, node)`
 * receives presses on `[data-sheet-action]`. `readDetail()` fetches the full
 * entry; without it the sheet shows what the card had. `acceptDetail` can require that it describe installed bytes.
 * Review says one thing, as the sheet opened: an installed
 * copy's own recorded review, else how a new install goes while its source's setting holds (`policy`).
 */
export function openSkillDetailSheet({ item, installed = null, policy = null, actionsHtml = '', onAction = () => {}, readDetail = null,
    acceptDetail = (detail) => !skillOfferChanged(item, detail?.item), returnFocus = document.activeElement, access, signIn = null }) {
    // `access`: undefined in Browse, where the catalog's entry says what a skill can use. The Installed sheet passes the
    // loaded row's own `{permissions, needs_keys}` (its parsed manifest and grants), or null when none was read: the
    // catalog entry, cached or fetched, is then never its access.
    const before = document.activeElement;
    const dialog = document.createElement('dialog');
    dialog.className = 'document-reader skills-detail-sheet';
    dialog.setAttribute('aria-labelledby', 'skills-sheet-title');
    dialog.setAttribute('aria-modal', 'true');
    const popularity = item.source_id === 'builtin' ? '' : popularityText(item);
    dialog.innerHTML = `<div class="document-reader-panel">
        <div class="document-reader-head">
            <div class="document-reader-identity">
                <h2 class="document-reader-title" id="skills-sheet-title"><span data-i18n-authored>${escapeHtml(sheetTitle(item))}</span>${item.official ? ` ${officialMarkHtml({ control: false })}` : ''}</h2>
                <div class="document-reader-meta">${catalogWhoHtml(item, { version: true })}${popularity ? ` · ${escapeHtml(popularity)}` : ''}</div>
            </div>
            <div class="document-reader-actions" data-sheet-actions>${actionsHtml}</div>
            <button type="button" class="btn btn-default btn-glyph document-reader-close" data-sheet-close aria-label="Close" title="Close">${SHELL_ICONS.close}</button>
        </div>
        <div class="document-reader-body skills-sheet-body scroll-fade-y is-quiet-focus" tabindex="-1" data-sheet-body><section class="skills-sheet-section" data-sheet-places hidden></section><section class="skills-sheet-section" data-sheet-sign-ins hidden></section><div class="skills-sheet-content" data-sheet-content></div></div>
    </div>`;
    const body = dialog.querySelector('[data-sheet-body]');
    const content = dialog.querySelector('[data-sheet-content]');
    const actions = dialog.querySelector('[data-sheet-actions]');
    let disposePlaces = null, disposeSignIn = null;
    let closed = false;
    let disposeFocus = null, disposeLayer = null;
    const disposeFade = bindScrollFade(body);
    let controller = null;
    let readGeneration = 0;
    let offerChanged = false;
    const close = () => {
        if (closed) return;
        closed = true;
        disposeLayer?.();
        controller?.abort();
        disposePlaces?.();
        disposeSignIn?.();
        disposeNotices(dialog);  // what a press in the sheet answered (toast.js `modalNotice`) leaves with it
        destroyChatMarkdown(content.querySelector('.skills-sheet-about'));
        // Close the modal first: WebKit's own close moves focus to what was focused before it opened
        // (a pressed button is not focused there), and the restore below then returns it to the opener.
        if (dialog.open && typeof dialog.close === 'function') dialog.close();
        // That is the page region around the pressed card where one takes focus (Extensions' views): the browser
        // put focus there, not the owner, so it is released for the restore.
        const opener = typeof returnFocus === 'function' ? returnFocus() : returnFocus;
        if (before !== opener && before !== document.body && document.activeElement === before && before?.contains?.(opener)) before.blur();
        disposeFade();
        disposeFocus?.();
        dialog.remove();
    };
    const paint = (detail, { reading = false, error = '' } = {}) => {
        const about = String(detail?.about || item.description || '');
        // A queue-only job has no installed review; a new install says how it goes while its source's setting holds.
        const review = installed ? (installed.lifecycle_virtual ? '' : reviewSentence(installed)) : trustSentence(policy, { detail: true });
        const aboutError = detail && !detail.about && detail.about_error
            ? note(escapeHtml(fmt('Its SKILL.md couldn’t be read ({error}); this is the catalog’s description.', { error: detail.about_error }))) : '';
        const source = item.source_name ? sourceWords(item.source_name) : tx('its source');
        destroyChatMarkdown(content.querySelector('.skills-sheet-about'));
        content.innerHTML = [
            reading ? `<p class="skills-sheet-status" role="status">${escapeHtml(fmt('Reading {name} from {source}…', { name: sheetTitle(item), source }))}</p>` : '',
            error ? `<div class="skills-sheet-status is-error" role="alert"><p>${escapeHtml(fmt('Couldn’t read the full description from {source}: {error}.', { source, error }))}</p><button type="button" class="btn btn-default btn-sm" data-sheet-retry>Try again</button></div>` : '',
            offerChanged ? `<p class="skills-sheet-status" role="status">${access === undefined
                ? 'This offer changed. Close this sheet, refresh Browse, and open the card again.'
                : 'The catalog could not confirm details for these installed files. Showing the installed description.'}</p>` : '',
            `<section class="skills-sheet-section"><h3>About</h3><div class="skills-sheet-about" data-i18n-authored></div>${aboutError}</section>`,
            section('What it can use', access === undefined ? usesHtml(detail, item) : usesHtml(null, access || {}, true)),
            section('Review', review && `<p>${escapeHtml(review)}</p>`),
            section('Author’s repository', authorRepoHtml(item)),
            section('Versions', versionsHtml(detail, item, installed)),
            section('Links', linksHtml(detail, item)),
            detailsHtml(item, installed),
        ].join('');
        const aboutEl = body.querySelector('.skills-sheet-about');
        mountChatMarkdown(aboutEl, about, { softBreaks: true });
        bindRenderedMarkdown(aboutEl);
    };
    const rejectOffer = () => {
        if (closed || offerChanged) return;
        offerChanged = true;
        controller?.abort();
        if (actions.contains(document.activeElement)) body.focus({ preventScroll: true });
        actions.innerHTML = '';
        paint(null);
    };
    const read = async () => {
        if (!readDetail) { paint(null); return; }
        controller?.abort();
        controller = typeof AbortController === 'function' ? new AbortController() : null;
        const generation = ++readGeneration;
        paint(null, { reading: true });
        try {
            const detail = await readDetail({ signal: controller?.signal });
            if (closed || offerChanged || generation !== readGeneration) return;
            if (acceptDetail(detail)) paint(detail);
            else rejectOffer();
        } catch (err) {
            if (!closed && !offerChanged && generation === readGeneration && err?.name !== 'AbortError') paint(null, { error: err?.message || String(err) });
        }
    };
    dialog.addEventListener('click', (event) => {
        if (routeExternalLink(event)) return;
        if (event.target === dialog || event.target.closest('[data-sheet-close]')) { close(); return; }
        if (event.target.closest('[data-sheet-retry]')) { read(); return; }
        const action = event.target.closest('[data-sheet-action]');
        if (action && !offerChanged) onAction(action.dataset.sheetAction, action);
    });
    dialog.addEventListener('close', close);
    dialog.addEventListener('cancel', (event) => { event.preventDefault(); close(); });
    // Opened by a pointer, the reading region shows its focus ring from the first key, not before.
    dialog.addEventListener('keydown', () => body.classList.remove('is-quiet-focus'), { once: true });
    document.body.appendChild(dialog);
    if (typeof dialog.showModal === 'function') dialog.showModal(); else dialog.setAttribute('open', '');
    disposeFocus = bindDialogFocus(dialog, { initialFocus: body, returnFocus, onEscape: close });
    disposeLayer = bindDialogLayer(dialog, close);
    if (installed && connectsServices(installed).length) {
        const places = dialog.querySelector('[data-sheet-places]'); places.hidden = false;
        disposePlaces = mountConnectorPlaces(places, installed.name, { leave: close });
    }
    if (installed && signIn) disposeSignIn = mountSkillSignIn(dialog.querySelector('[data-sheet-sign-ins]'), installed.name, signIn);
    read();
    return {
        close,
        get closed() { return closed; },
        get offerChanged() { return offerChanged; },
        rejectOffer,
        /** Repaint the head's action row from the card's current state. */
        setActions(html) {
            if (closed || offerChanged || html === actionsHtml) return;  // the same action keeps its button, and the keyboard its place
            actionsHtml = html;
            actions.innerHTML = html;
        },
    };
}
