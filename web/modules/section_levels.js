/** The levels of Settings (docs/DESIGN.md §10 "A section with pages"), apart from the shell that opens them (settings.js).
 * A level is a page of the page registry (settings_pages.js) drawn in the pane, or a page another module keeps mounted
 * (`own(path)` answers `{ el }`: the pages both lists show, the skill views). The first level stands beside the list from
 * 40rem, alone below; every later one lies over the one under it.
 *
 * Here is only what a level does: opening one (unsaved or jump-retained pages come back as left), drawing it, letting it
 * go, the arrival on --motion-fade, the shell's layers (`layer`), the row a level was opened for (`revealRow`), the
 * signal that a page is shown (`announce`: `ouro:settings-page-shown`, `detail.path`) and whether a page is the one on
 * screen (`onScreen(path)`, what a mounted page asks before a late read repaints it). The shell keeps the list, the
 * band's words, the landing, search and the doors. */

import { fmt, patchChromeAttribute, translateNow } from './i18n.js';
import { LIVE_LEVEL } from './live_pages.js';
import { bindScrollFade } from './scroll_fade.js';
import { focusWaits } from './selection_lifecycle.js';
import { settingsPageFor } from './settings_pages.js';
import { resetSecretReveals } from './settings_secrets.js';
import { setResult } from './ui_primitives.js';

const quoted = (value) => String(value).replace(/["\\]/g, '\\$&');

/**
 * `pane` is the column levels stand in; `shown()` says Settings is the place on screen; `ctx` is what a registered page
 * is mounted with; `title` names a path; `onTitled(level)` hears that a page learned its name while it drew,
 * also one that lies under the open page: Back over it says that name.
 */
export function createSectionLevels({ pane, layers = null, shown = () => false, ctx = {}, title = (path) => path,
    own = () => null, onTitled = () => {} } = {}) {
    const levels = [];
    const aside = new Map();  // path → a level with unsaved words or owned by a jump's return
    const layered = new Set();
    let serial = 0;
    const top = () => levels[levels.length - 1] || null;

    function pageElement(path) {
        const el = document.createElement('section');
        el.className = 'settings-page scroll-fade-y';
        el.dataset.settingsPage = path;
        el.tabIndex = -1;
        el.setAttribute('aria-label', title(path));
        el.innerHTML = '<div class="settings-column"><div class="settings-page-body"></div></div>';
        return el;
    }

    // `opener` is the control that opened the level, where focus returns: WebKit does not focus a pressed button. What
    // holds the levels (the window that took the focus as it opened) has opened none of them.
    // A level put aside with unsaved words comes back as it was left, its fixed words in the language now; any other
    // is drawn anew.
    function open(path, { row = '', jump = null, under = levels.length, opener = null, view = '' } = {}) {
        while (levels.length > under) close(levels.pop());
        const focused = document.activeElement?.contains(pane) ? null : document.activeElement;
        const kept = aside.get(path);
        aside.delete(path);
        const level = Object.assign(kept || { path, id: `settings-level-${++serial}`, view }, { opener: opener || focused });
        if (jump) level.jump = jump;
        const mine = kept ? null : own(path);
        if (mine) Object.assign(level, { el: mine.el, own: mine });
        else if (!kept) {
            level.el = pageElement(path);
            level.disposeFade = bindScrollFade(level.el);
        }
        // Only the arriving page moves (settings.css): the one that leaves is gone at once.
        arrive(level.el);
        if (level.el.parentElement !== pane) {
            pane.append(level.el);
            // A kept level stood outside the document while the language changed, and the overlay reaches only the
            // document: its fixed words are said again now that they are seen (a miss is then a word somebody reads).
            // A returning root also takes back what an English switch missed. Draft, focus and the mounted page stay.
            if (kept && level.el.isConnected) translateNow(level.el, { returning: true });
        }
        levels.push(level);
        if (!kept && !mine) mount(level, row);
        return level;
    }

    function mount(level, row) {
        const found = settingsPageFor(level.path);
        const body = level.el.querySelector('.settings-page-body');
        const failed = (err) => {
            console.error('settings: a page failed to draw', level.path, err);
            const line = document.createElement('p');
            line.className = 'ui-result';
            body.replaceChildren(line);
            setResult(line, { text: fmt('This page could not be shown: {error}', { error: err?.message || err }), tone: 'danger' });
        };
        if (!found) { failed(new Error('no page serves this address')); return; }
        const retitle = () => {
            if (level.literalTitle === undefined) level.el.setAttribute('aria-label', title(level.path));
            else patchChromeAttribute(level.el, 'aria-label', null, level.literalTitle);
            if (levels.includes(level)) onTitled(level);
        };
        const setLiteralTitle = (label) => {
            if (level.closed || level.literalTitle === label) return;
            level.literalTitle = label;
            retitle();
        };
        try {
            Promise.resolve(found.mount(body, { path: level.path, row, view: level.view || '', ctx: { ...ctx, setLiteralTitle } })).then((handle) => {
                if (level.closed) { handle?.unmount?.(); return; }
                level.handle = handle;
                // A page that learns its name while it draws (a skill's form) is named again.
                retitle();
            }, failed);
        } catch (err) { failed(err); }
    }

    const heldByJump = level => layers?.ids().some(id => layers.get(id)?.returnTo?.retains?.(level.el));
    function disposeLevel(level) {
        level.closed = true;
        if (level.own) return;  // its module keeps it mounted
        level.disposeFade?.();
        try { level.handle?.unmount?.(); } catch (err) { console.error('settings: a page failed to let go', level.path, err); }
    }
    // Back may park a page for a Save that finishes later. Release only when both reasons for keeping it are gone.
    function releasePage(path) {
        const level = aside.get(path);
        if (!level || level.handle?.unsaved?.() || heldByJump(level)) return;
        aside.delete(path);
        disposeLevel(level);
    }
    const releaseAside = () => { for (const path of aside.keys()) releasePage(path); };

    // Closing a clean page releases its bindings. Unsaved words or an actual jump keep the same nodes; a page another
    // module keeps is only hidden. Return custody is read from the shell, never another history here.
    function close(level) {
        resetSecretReveals(level.el);
        const at = document.activeElement;
        if (at && level.el.contains(at)) at.blur?.();
        level.watch?.disconnect();
        if (layered.delete(level.id)) layers?.remove(level.id);
        if (level.own) level.el.hidden = true; else level.el.remove();
        if (level.handle?.unsaved?.() || heldByJump(level)) aside.set(level.path, level);
        else disposeLevel(level);
    }

    /** Close every level above `keep`; answers the one just above it (where focus may return from). */
    function closeLevels(keep) {
        const left = levels.length > keep ? levels[keep] : null;
        while (levels.length > keep) close(levels.pop());
        return left;
    }

    // The arriving page: held at its start state for its first paint, then it comes in (opacity and 8 px from the
    // right on --motion-fade, settings.css; reduced motion keeps the fade alone). Nothing waits on it.
    function arrive(el) {
        el.dataset.settingsArrive = 'wait';
        const run = () => {
            if (el.dataset.settingsArrive !== 'wait') return;
            el.dataset.settingsArrive = 'in';
            el.addEventListener('animationend', () => { delete el.dataset.settingsArrive; }, { once: true });
            setTimeout(() => { delete el.dataset.settingsArrive; }, 600);
        };
        if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => requestAnimationFrame(run));
        else delete el.dataset.settingsArrive;
    }

    /** Only the top level is shown. */
    function showTop() {
        const level = top();
        for (const each of levels) {
            if (each !== level) each.watch?.disconnect();
            if (each !== level && !each.el.hidden) resetSecretReveals(each.el);
            each.el.hidden = each !== level;
        }
        return level;
    }

    // A jump's landing stays under its return; the first level IS that return. A child opened afterwards goes above
    // it. Crossing 40rem changes only which local levels hide their parent, never the owed jump or its return;
    // reinstating a lower level keeps it below any already placed higher level and its owed jump.
    function layer(beside, onClose) {
        const back = (under) => (!under ? { label: 'Settings' } : under.literalTitle === undefined ? { label: title(under.path) }
            : { label: under.literalTitle, steps: [{ literal: under.literalTitle }] });  // a name a person gave stays as written
        if (!layers) return;
        const owed = level => level.jump && layers.has(level.jump) ? level.jump : undefined;
        const wanted = !shown() ? [] : levels.filter((level, at) => at > 0 || !(beside || owed(level)));
        layers.batch(() => {
            for (const id of [...layered]) {
                if (wanted.some((level) => level.id === id)) continue;
                layers.remove(id);
                layered.delete(id);
            }
            const beforeOf = (level, at) => {
                const targets = new Set([owed(level), LIVE_LEVEL]);  // the shown page's own level lies over them all
                for (const higher of wanted.slice(at + 1)) {
                    targets.add(higher.id);
                    targets.add(owed(higher));
                }
                targets.delete(undefined);
                // So does what stands open inside this page (the sign-in on the sheet of Extensions).
                const inside = ({ el }) => el && el !== level.el && level.el.contains(el);
                return layers.ids().find((id) => targets.has(id) || inside(layers.get(id)));
            };
            wanted.forEach((level, at) => {
                layers.push({ id: level.id, el: level.el, page: true, modal: false, focus: false, opener: null,
                    before: beforeOf(level, at),
                    back: back(levels[levels.indexOf(level) - 1]),
                    onClose: () => onClose(level) });
                layered.add(level.id);
            });
        });
    }

    // The row a page was opened for: its fold opens, it scrolls into view, its control takes focus. A page drawn after
    // a read gets it when the row appears; the focus only while it is `free` to go there.
    function revealRow(level, id, free = focusWaits()) {
        level.watch?.disconnect();
        if (!id || !onScreen(level.path)) return;
        const find = () => level.el.querySelector(`[data-setting-row="${quoted(id)}"]`);
        const reveal = (node) => {
            if (settingsPageFor(level.path)?.revealRow?.(node, { focus: free() })) return;
            for (let fold = node.closest('details'); fold; fold = fold.parentElement?.closest('details')) fold.open = true;
            node.scrollIntoView?.({ block: 'center' });
            const control = node.querySelector('[data-setting-control], [data-setting-value]') || node.querySelector('button, input, select, textarea');
            if (free()) (control || node).focus?.({ preventScroll: true });
        };
        const node = find();
        if (node || typeof MutationObserver !== 'function') { if (node) reveal(node); return; }
        level.watch = new MutationObserver(() => {
            if (level !== top() || !onScreen(level.path)) { level.watch.disconnect(); return; }
            const hit = find();
            if (!hit) return;
            level.watch.disconnect();
            reveal(hit);
        });
        level.watch.observe(level.el, { childList: true, subtree: true });
    }

    /** Says which page is visible (`detail.path`, '' for the list): a page reads and repaints on it for its own path.
     *  `passive` reads the same visit again. Nothing is said while Settings is put away. */
    function announce(passive = false) {
        if (!shown()) return;
        window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: top()?.path || '', passive } }));
    }

    // The route owns its visit even while the tab is hidden; only its visible page may paint or open a provider.
    const ownsRoute = (path) => shown() && top()?.path === String(path || '');
    const onScreen = (path) => ownsRoute(path) && !globalThis.document?.hidden;
    const cancelReveal = () => top()?.watch?.disconnect();

    // The page-navigation owner holds this snapshot. Restoring the levels neither makes a jump nor captures a new
    // return. Its reading owner restores the actual opener after the section has painted.
    function capture() {
        const kept = levels.map(level => ({ level, opener: level.opener, jump: level.jump }));
        return { retains: el => kept.some(({ level }) => level.el === el), release: releaseAside,
            restore() {
                let shared = 0;
                while (shared < kept.length && levels[shared] === kept[shared].level) shared++;
                closeLevels(shared);
                kept.forEach(({ level, opener, jump }, under) => {
                    const restored = under < shared ? levels[under] : open(level.path, { under, view: level.view });
                    // The outer return has its own opener; a later local Back still owes this level's original one.
                    Object.assign(restored, { opener, jump });
                });
            } };
    }

    function destroy() {
        for (const id of layered) layers?.remove(id);
        layered.clear();
        for (const level of new Set([...levels, ...aside.values()])) {
            level.watch?.disconnect();
            disposeLevel(level);
        }
        levels.length = 0;
        aside.clear();
    }

    return { levels, top, open, closeLevels, arrive, showTop, layer, revealRow, cancelReveal, announce, ownsRoute, onScreen, capture, destroy, releasePage,
        handleFor: (path) => (levels.find((level) => level.path === path) ?? aside.get(path))?.handle,
        indexOf: (path) => levels.findIndex((level) => level.path === path) };
}
