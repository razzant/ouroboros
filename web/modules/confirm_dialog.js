import { fmtInto, tr, withPassiveLookups } from './i18n.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { openModalDialogs } from './ui_helpers.js';
import { bindDialogFocus } from './ui_interactions.js';
import { bindScrollFade } from './scroll_fade.js';
import { shellLayers } from './layers.js';

let activeDialog = null;
let activeClose = null;
let questionsAsked = 0;

const detailRows = (details) => (details && typeof details === 'object' && Array.isArray(details.rows)
    ? details.rows.filter((row) => row && typeof row === 'object') : []);

/**
 * Render one caller-supplied typed detail disclosure. Values are always text;
 * callers cannot inject markup into the shared dialog.
 * @param {{summary?: string, summaryParams?: object, open?: boolean, stacked?: boolean, rows?: Array<{label?: string, value?: string, authored?: boolean}>}|null} details
 *   `authored`: the value is someone's own words (a place's name), which the page's translator leaves as written.
 *   `stacked`: each label stands over its value, which takes the whole measure (long paths).
 * @param {boolean} composed every label is already said (`openConfirmDialog`'s `composed`).
 */
export function renderConfirmDialogDetails(details, composed = false) {
    const rows = detailRows(details);
    if (!rows.length) return '';
    const renderedRows = rows.map((row) => `
        <div class="confirm-dialog-detail-row">
            <dt${composed ? ' data-i18n-fmt="confirm.detail"' : ''}>${escapeHtml(String(row.label ?? 'Detail'))}</dt>
            <dd${row.authored ? ' data-i18n-authored' : ''}>${escapeHtml(String(row.value ?? ''))}</dd>
        </div>`).join('');
    return `<details class="confirm-dialog-details ui-disclosure"${details.open === true ? ' open' : ''}>
        <summary>${escapeHtml(String(details.summary ?? 'Show details'))}</summary>
        <dl class="confirm-dialog-detail-list${details.stacked === true ? ' is-stacked' : ''}">${renderedRows}
        </dl>
    </details>`;
}

export function openConfirmDialog({
    title,
    body,
    // With `bodyParams`, `body` is a template `fmt` fills (`Delete “{name}”?`): the translation memory is asked for the
    // template, and the values (a name someone gave) stand in it as written. `titleParams` does the same for the title.
    bodyParams = null,
    titleParams = null,
    // `composed`: the words it opens with in the body, the details' labels and the confirming button are already said,
    // put together from several `fmt` templates with counts and sizes in them, so the overlay leaves them as given and
    // never asks the translation memory for them. The title, the summary, an authored value and Cancel keep their rule.
    composed = false,
    // With `composed`, `recompose()` returns the same `{body, details, confirmLabel}` said again from the caller's own
    // facts: another interface language rewrites those words in place, rows by position, so the open disclosure and the
    // focus stay. Without it composed words keep the language they were said in.
    recompose = null,
    details = null,
    // Caller-rendered rich content above the body: `mount(container, dialog)` fills the
    // container (the caller's own sanitizing renderer) and may return a disposer,
    // run when the dialog closes. `label` names the region for assistive tech.
    // `dialog.setConfirmLabel(words, params)` renames the confirming button while the
    // dialog is open, where what confirming does depends on what the content holds
    // (ticks, a choice): plain words, or with `params` a template `fmt` fills.
    content = null,
    input = false,
    initialValue = '',
    // [{value, label}] makes the input a <select>; the result shape is unchanged.
    choices = null,
    // Alert mode (v6.90.3): one OK-style button, no cancel button. Escape and
    // the backdrop still resolve the promise (false), same as a cancelled
    // confirm — callers treat any resolution as "seen". The head carries no
    // Close: the foot's Cancel (or OK) is the dialog's one way out (U024).
    alert = false,
    confirmLabel = alert ? 'OK' : 'Continue',
    cancelLabel = 'Cancel',
    danger = false,
    // A question over a sheet: `host` is the sheet's own modal (a native modal paints whatever is outside it under it,
    // inert), where the question mounts, by default the one open now; the rest of the host is inert until it is
    // answered, and a host that closes ends it. `signal` ends the question with its owner, as a cancel. `returnFocus` is
    // where focus goes back (a function is read at close, for a control a repaint may replace), by default the control
    // that asked; `focusCancel` puts the first focus on the safe answer.
    // `layers`: the stack a question over a sheet joins as one more layer over its sheet's (layers.js), so Back closes
    // the question first; a question over the page is no layer, Back finds it as the dialog on top.
    host = openModalDialogs(globalThis.document).at(-1) || null,
    layers = host ? shellLayers() : null,
    signal = null,
    returnFocus = undefined,
    focusCancel = false,
} = {}) {
    // An owner already gone (its signal aborted before it asks) is answered no at once: nothing mounts, nothing else closes.
    if (signal?.aborted) return Promise.resolve(input ? { confirmed: false, value: '' } : false);
    if (activeClose) activeClose(false);
    return new Promise((resolve) => {
        const backdrop = document.createElement('div');
        backdrop.className = 'ui-modal-backdrop confirm-dialog-backdrop';
        backdrop.innerHTML = `
            <div class="ui-modal confirm-dialog${content?.mount ? ' has-content' : !details && !input ? ' is-simple' : ''}" role="dialog" aria-modal="true" aria-labelledby="confirm-dialog-title" aria-describedby="confirm-dialog-body">
                <div class="ui-modal-head">
                    <h3 id="confirm-dialog-title">${titleParams ? '' : escapeHtml(title || 'Confirm action')}</h3>
                </div>
                <div class="ui-modal-body">
                    ${content?.mount ? `<div class="confirm-dialog-content-frame"><section class="confirm-dialog-content" data-confirm-content tabindex="0" aria-label="${escapeHtml(String(content.label || 'Details'))}"></section></div>` : ''}
                    <p id="confirm-dialog-body" data-confirm-body${composed ? ' data-i18n-fmt="confirm.body"' : ''}>${bodyParams ? '' : escapeHtml(body || 'Continue?')}</p>
                    ${renderConfirmDialogDetails(details, composed)}
                    ${!input ? '' : Array.isArray(choices)
                        ? `<select class="ui-control files-modal-input confirm-dialog-input" data-confirm-input aria-labelledby="confirm-dialog-title">${choices.map((choice) => `<option value="${escapeHtml(String(choice?.value ?? ''))}">${escapeHtml(String(choice?.label ?? choice?.value ?? ''))}</option>`).join('')}</select>`
                        : `<input class="ui-control files-modal-input confirm-dialog-input" data-confirm-input type="text" aria-labelledby="confirm-dialog-title" value="${escapeHtml(initialValue)}">`}
                </div>
                <div class="ui-modal-actions">
                    ${alert ? '' : `<button type="button" class="btn btn-default" data-confirm-cancel>${escapeHtml(cancelLabel)}</button>`}
                    <button type="button" class="btn${danger ? ' btn-danger' : ''}"${danger ? '' : ' data-primary'} data-confirm-ok${composed ? ' data-i18n-fmt="confirm.ok"' : ''}>${escapeHtml(confirmLabel)}</button>
                </div>
            </div>
        `;
        // Words filled from a template (`bodyParams`, a content's label with `params`) are the dialog's own: the overlay
        // never reads them, since they hold what someone named. Another interface language or dictionary says them
        // again in place from the template and its values: only their text is written, so a field's words, its
        // selection and the keyboard stay, and the translation memory is asked for the template, never the name.
        // The template is asked for once, when the dialog opens (`fill`); saying it again reports nothing to the
        // generator, as every mounted surface says its words again (`withPassiveLookups`).
        const filled = new Map();  // element → [template, params]
        const fill = (element, key, params) => { filled.set(element, [key, params]); fmtInto(element, key, params); };
        const sayAgain = (copy) => {
            if (!bodyParams && typeof copy?.body === 'string') backdrop.querySelector('[data-confirm-body]').textContent = copy.body;
            const rows = detailRows(copy?.details);
            backdrop.querySelectorAll('.confirm-dialog-detail-row').forEach((node, index) => {
                if (!rows[index]) return;
                node.querySelector('dt').textContent = String(rows[index].label ?? 'Detail');
                node.querySelector('dd').textContent = String(rows[index].value ?? '');
            });
            if (typeof copy?.confirmLabel === 'string') backdrop.querySelector('[data-confirm-ok]').textContent = copy.confirmLabel;
        };
        const resay = () => withPassiveLookups(() => {
            for (const [element, [key, params]] of filled) fmtInto(element, key, params);
            if (composed && typeof recompose === 'function') sayAgain(recompose());
        });
        if (bodyParams) fill(backdrop.querySelector('[data-confirm-body]'), body, bodyParams);
        if (titleParams) fill(backdrop.querySelector('#confirm-dialog-title'), title, titleParams);
        if (details?.summaryParams && detailRows(details).length) fill(backdrop.querySelector('.confirm-dialog-details summary'), details.summary, details.summaryParams);
        let settled = false;
        const question = backdrop.querySelector('[role="dialog"]');
        const layer = `question:${++questionsAsked}`;
        const under = host ? [...host.children].filter((node) => !node.inert) : [];
        let disposeFocus = null;
        let disposeContent = null;
        let disposeContentFade = null;
        // A question in a host keeps the host's own ways out to itself while it asks: the host's `cancel` (the system's
        // Back, a close watcher) and an Escape that reaches the host outside the question end the question, never the
        // host; a press on the veil, which gives the focus to the host, has it handed back to the question, so a cancel
        // returns it where Keep it would. Released before the focus returns: then they close the host as before.
        let held = null;  // the question's control that last had the focus
        const hostWays = host ? [
            ['close', (event) => { if (event.target === host) cancel(); }],
            ['cancel', (event) => { event.preventDefault(); event.stopImmediatePropagation(); cancel(); }],
            ['keydown', (event) => {
                if (event.key !== 'Escape' || event.isComposing || question.contains(event.target)) return;
                event.preventDefault();
                event.stopImmediatePropagation();
                cancel();
            }],
            ['focusin', (event) => {
                if (question.contains(event.target)) held = event.target;
                else (held?.isConnected ? held : question).focus({ preventScroll: true });
            }],
        ] : [];
        const finish = (value) => {
            if (settled) return;
            settled = true;
            hostWays.forEach(([type, listener]) => host.removeEventListener(type, listener, true));
            document.removeEventListener('keydown', onKey);
            globalThis.window?.removeEventListener?.('ouro:language-changed', resay);
            if (activeDialog === backdrop) activeDialog = null;
            if (activeClose === cancel) activeClose = null;
            signal?.removeEventListener?.('abort', cancel);
            layers?.remove(layer);
            under.forEach((node) => { node.inert = false; });  // first: focus returns to no inert control
            disposeFocus?.();
            disposeContentFade?.();
            try { disposeContent?.(); } catch { /* the dialog closes either way */ }
            backdrop.remove();
            resolve(value);
        };
        const result = (confirmed) => input
            ? { confirmed, value: confirmed ? (backdrop.querySelector('[data-confirm-input]')?.value || '') : '' }
            : confirmed;
        // Supersession must honor the MODE's contract: a newer dialog cancelling
        // this one resolves the same shape a user cancel would ({confirmed:false,
        // value:''} in input mode), never a bare false the docs do not promise.
        const cancel = () => finish(result(false));
        backdrop.addEventListener('click', (event) => {
            if (event.target === backdrop || event.target.closest('[data-confirm-cancel]')) {
                finish(result(false));
            } else if (event.target.closest('[data-confirm-ok]')) {
                finish(result(true));
            }
        });
        const onKey = (event) => {
            if (activeDialog !== backdrop || event.defaultPrevented || event.isComposing) return;
            if (event.key === 'Escape') {
                event.preventDefault();
                finish(result(false));
            } else if (input && event.key === 'Enter' && event.target?.matches?.('[data-confirm-input]')) {
                event.preventDefault();
                finish(result(true));
            }
        };
        document.addEventListener('keydown', onKey);
        globalThis.window?.addEventListener?.('ouro:language-changed', resay);
        (host || document.body).appendChild(backdrop);
        under.forEach((node) => { node.inert = true; });
        if (content?.mount) {
            const ok = backdrop.querySelector('[data-confirm-ok]');
            const disposer = content.mount(backdrop.querySelector('[data-confirm-content]'), {
                setConfirmLabel(words, params = null) {
                    if (params) { fill(ok, words, params); return; }
                    filled.delete(ok);
                    delete ok.dataset.i18nFmt;  // plain words again: the overlay's, as the first label was
                    ok.textContent = String(words || confirmLabel);
                },
            });
            if (typeof disposer === 'function') disposeContent = disposer;
            // The rendered prose scrolls inside its own bounded region (style.css .confirm-dialog-content); the cue
            // follows its hidden words. The section keeps its own tabindex and label.
            const contentEl = backdrop.querySelector('[data-confirm-content]');
            if (contentEl) {
                contentEl.classList.add('scroll-fade-y');
                disposeContentFade = bindScrollFade(contentEl);
            }
        }
        activeDialog = backdrop;
        activeClose = cancel;
        hostWays.forEach(([type, listener]) => host.addEventListener(type, listener, true));
        disposeFocus = bindDialogFocus(question, {
            initialFocus: backdrop.querySelector(input ? '[data-confirm-input]' : focusCancel && !alert ? '[data-confirm-cancel]' : '[data-confirm-ok]'),
            bodyRegion: !input && !details && !content?.mount ? tr('confirm.body_region', 'Confirmation text') : '',
            onEscape: cancel,
            returnFocus,
        });
        backdrop.querySelector('[data-confirm-input]')?.select?.();
        // Its host's native modal holds the page and the focus: the layer is for Back alone (layers.js).
        if (host) layers?.push({ id: layer, el: question, modal: false, focus: false, opener: null, onClose: cancel });
        signal?.addEventListener?.('abort', cancel);
        if (signal?.aborted) cancel();
    });
}
