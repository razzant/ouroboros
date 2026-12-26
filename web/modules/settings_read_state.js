// The line and Retry over a Settings page's rows while the shared settings read that fills them is out or has failed.
// settings_controls.js owns that read and its words; the page owns the rows and places this over them.
import { restoreFocusWithoutReveal } from './scroll_fade.js';
import { onSettingsRead, paintWithRow, settingsReadMessage, settingsSnapshot } from './settings_controls.js';
import { focusable } from './ui_interactions.js';
import { setResult } from './ui_primitives.js';

/** The state of the settings' read over the rows it fills; Accounts and keys has one over each of its two key lists. */
export const READ_STATE = `<div class="ui-action-row" data-models-reading hidden>
    <span class="ui-result" role="status" aria-live="polite"></span><button type="button" class="btn btn-default btn-sm" hidden>Retry</button></div>`;

/**
 * Paint a page's `READ_STATE`s, all from the one shared read: a press of any Retry is one read. `kept`: what a failed
 * read says over rows that stay as last read. A Retry once offered keeps its place, and the focus, through the read it
 * starts: it is `aria-busy` then, never disabled. When the state goes away under the focus, the first control of what was
 * read takes it.
 */
export function bindReadState(container, path, read, needsRead = () => false, pendingWrite = () => false, kept = '') {
    const rows = [...container.querySelectorAll('[data-models-reading]')], doc = container.ownerDocument;
    let shown, asked = null;  // `asked`: the read a Retry here started, while it is out
    const paint = () => {
        const message = asked ? 'Reading…' : settingsReadMessage(needsRead(), pendingWrite());
        const failed = message === 'Could not be read';
        const text = failed && kept && settingsSnapshot() ? kept : message;
        if (text === shown) return;
        shown = text;
        rows.forEach((row) => {
            const [line, retry] = row.children, held = !text && doc?.activeElement === retry;
            row.hidden = !text;
            retry.hidden = !text || (retry.hidden && !failed);
            setResult(line, { text, tone: !failed ? 'neutral' : text === kept ? 'warn' : 'danger' });
            // The rows are drawn right after the state; what takes the focus there by itself (a key just added) keeps it.
            if (held) queueMicrotask(() => {
                if (![retry, doc.body, null].includes(doc.activeElement)) return;
                restoreFocusWithoutReveal(focusable(row.nextElementSibling)[0] || focusable(row.parentElement)[0]);
            });
        });
    };
    const wait = (mine) => {
        asked = mine;
        rows.forEach(({ children: [, retry] }) => (mine ? retry.setAttribute('aria-busy', 'true') : retry.removeAttribute('aria-busy')));
        paint();
    };
    const settled = () => wait(null);
    const off = paintWithRow(`read:${path}`, paint);
    const offRead = onSettingsRead(settled, settled);
    const retryRead = () => {
        if (asked) return;
        const mine = {};
        wait(mine);
        // An overtaken read answers no listener: it ends its own wait here, never that of a Retry pressed since.
        void read({ fresh: true }).finally(() => { if (asked === mine) settled(); });
    };
    rows.forEach((row) => row.children[1].addEventListener('click', retryRead));
    globalThis.window?.addEventListener('ouro:settings-updated', paint);
    paint();
    return () => { off(); offRead(); rows.forEach((row) => row.children[1].removeEventListener('click', retryRead));
        globalThis.window?.removeEventListener('ouro:settings-updated', paint); };
}
