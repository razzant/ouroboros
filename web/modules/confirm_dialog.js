import { catalogLabel, fmt, fmtInto, withPassiveLookups } from './i18n.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { bindDialogFocus } from './ui_interactions.js';
import { bindScrollFade } from './scroll_fade.js';
import { writeTextInPlace } from './selection_lifecycle.js';
import { bindDialogLayer, shellLayers } from './layers.js';
import { openModalDialogs } from './ui_helpers.js';

// What is open now, one of a kind: the question asked, and the form being filled (a dialog of Skills).
const standing = { question: null, form: null };
let questionRevision = 0;

// The menus and explanations Back would close now; a hidden one, or the picture of one leaving, is closed already.
const openMenus = (doc, selector = '.ui-popup') => Array.from(doc?.querySelectorAll?.(selector) || [])
    .filter((el) => el.getClientRects?.().length && !el.closest?.('[inert], [hidden], [aria-hidden="true"]'));

/** A deferred question belongs to the surface that asked for it, while no menu was opened over it. Capture that surface,
 *  not a button a repaint can replace. */
export function captureQuestionPlace(readPage = () => null) {
    const place = () => [readPage(), shellLayers()?.top(), openModalDialogs(globalThis.document).at(-1), openMenus(globalThis.document).at(-1), questionRevision];
    const expected = place();
    return () => place().every((value, index) => value === expected[index]);
}

const MENUS = '.ui-popup, .task-control-menu';
const WINDOWS = 'dialog, [aria-modal="true"]';
/** A field of a window has the keyboard: the next key is meant for it. */
const filling = (el) => Boolean((el?.isContentEditable || el?.matches?.('input, select, textarea')) && el.closest(WINDOWS));

/** A request that reads before it asks takes its turn at the press. Called as its read ends, before anything is drawn or
 *  focused again, the turn answers with the options its question opens with, or null: ask nothing. Null once a newer
 *  question or form was opened, even one already closed, while a menu opened since is open, or while a field of a window
 *  opened since has the keyboard. Another page or the archive takes no turn; once the keyboard has moved to another
 *  control, the question opens on the safe answer. A pressed control that is gone leaves it at the body: nobody moved it. */
export function captureQuestionTurn() {
    const doc = globalThis.document, turn = questionRevision;
    const from = doc?.activeElement, within = from?.closest?.(WINDOWS), menus = openMenus(doc, MENUS);
    return () => {
        const at = doc?.activeElement, newMenu = openMenus(doc, MENUS).some((menu) => !menus.includes(menu));
        if (turn !== questionRevision || newMenu || (filling(at) && at.closest(WINDOWS) !== within)) return null;
        return at && at !== doc.body && at !== from ? { focusCancel: true } : {};
    };
}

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

/**
 * Mount a question's veil over the window it is asked from: `host`, by default the native modal open over the page (it
 * paints whatever lies outside it under it, inert); with none open, the page itself. While the question asks, the rest of
 * the host is inert and the host's own ways out are the question's: the host's `cancel` (the system's Back, a close
 * watcher) and an Escape that reaches the host outside the question end the question, never the host; a press on the
 * veil, which gives the focus to the host, has it handed back to the question, so a cancel returns it where Keep it
 * would. Disposing the host cancels its question before it leaves, without restoring the question's focus to that host.
 *
 * A newer question takes the place of an older one, and a newer `form` (a dialog of Skills) of an older form. A native
 * window has one owner, so there a newer one replaces either. Over the page a question leaves the form under it whole, its
 * words and its requests, inert until the question is answered; Back takes the question first.
 *
 * A question that finds a form there, or the keyboard in a field of a window or in the older question whose place it takes,
 * `interrupts`: the next key was meant for what was open. It opens on its own words, where no key confirms it, and
 * `returnFocus` gives the keyboard back.
 */
export function mountQuestion(backdrop, cancel, { host, layers = shellLayers(), form = false } = {}) {
    const doc = backdrop.ownerDocument, [kind, other] = form ? ['form', 'question'] : ['question', 'form'];
    const atOlder = standing[kind]?.question.contains(doc.activeElement);  // read before the older one closes
    standing[kind]?.cancel();
    if (host === undefined) host = openModalDialogs(doc).at(-1);
    const met = standing[other]?.host === host ? standing[other] : null;  // the other kind, in the same window or page
    if (host) met?.cancel();
    const beneath = host ? null : met;
    const opener = doc.activeElement;
    const under = host ? [...host.children].filter((node) => !node.inert) : beneath ? [beneath.backdrop] : [];
    (host || doc.body).appendChild(backdrop);
    under.forEach((node) => { node.inert = true; });
    const question = backdrop.querySelector('[role="dialog"]');
    question.setAttribute('data-layer-landing', '');  // the keyboard may land on it: no control, so no ring (style.css)
    const interrupts = !form && (Boolean(met || atOlder) || filling(opener));
    // Back to the control that had the keyboard; in a form drawn anew meanwhile, to the form; once that form has closed
    // too, to where it would have given the keyboard itself.
    const returnFocus = () => (!beneath ? opener
        : standing[other] !== beneath ? beneath.returnFocus()
        : beneath.backdrop.contains(opener) && !opener.disabled ? opener : beneath.question);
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
    hostWays.forEach(([type, listener]) => host.addEventListener(type, listener, true));
    standing[kind] = { cancel, host, backdrop, question, returnFocus };
    ++questionRevision;  // A newer question supersedes pending ones even if it closes before their reads finish.
    const leave = bindDialogLayer(question, cancel, layers, { host, onHostClose: () => cancel({ restoreFocus: false }) });
    return { host, interrupts, returnFocus, dispose() {
        standing[kind] = null;
        ++questionRevision;
        hostWays.forEach(([type, listener]) => host.removeEventListener(type, listener, true));
        under.forEach((node) => { node.inert = false; });
        leave();
    } };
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
    // With `composed`, `recompose(nodes)` supplies `{body, details, confirmLabel}` on a language change. The rows
    // keep their position, disclosure and focus. Omit `body` to supply the words on mount too, including an omitted
    // title. `nodes` holds the actual title, body and confirming button for scoped lookups.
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
    // A dialog of Skills that is filled in: a later question of the page stands over it and leaves its words whole
    // (`mountQuestion`), where it would take the place of any other question.
    form = false,
    // [{value, label}] makes the input a <select>; the result shape is unchanged.
    choices = null,
    // Alert mode (v6.90.3): one OK-style button, no cancel button. Escape and
    // the backdrop still resolve the promise (false), same as a cancelled
    // confirm — callers treat any resolution as "seen". The head carries no
    // Close: the foot's Cancel (or OK) is the dialog's one way out (U024).
    alert = false,
    confirmLabel = alert ? 'OK' : 'Continue',
    cancelLabel = 'Cancel',
    // A neutral exit to a different question. Dismiss this one as Cancel before handing over the press.
    alternative = null,  // { label, choose }
    // Keep the next question's confirmation out of the alternative's reach, even if its label wraps.
    fromAlternative = false,
    // Receives a function to suspend both choices during a recheck. Cancel stays available.
    onActionsReady = null,
    danger = false,
    // A question over a sheet: `host` is the window it mounts in, by default the native modal open over the page
    // (`mountQuestion`). `signal` ends the question with its owner, as a cancel. `returnFocus` is where focus goes back (a
    // function is read at close, for a control a repaint may replace), by default the control that asked; `focusCancel`
    // puts the first focus on the safe answer, before `input` too (Enter there confirms). Both give way where the question
    // `interrupts` what was open (`mountQuestion`). `layers`: the stack the question joins while it asks (layers.js
    // bindDialogLayer), over its sheet's if it has one.
    host = undefined,
    layers = shellLayers(),
    signal = null,
    returnFocus = undefined,
    focusCancel = false,
} = {}) {
    // An owner already gone (its signal aborted before it asks) is answered no at once: nothing mounts, nothing else closes.
    if (signal?.aborted) return Promise.resolve(input ? { confirmed: false, value: '' } : false);
    return new Promise((resolve) => {
        // One question and one form can share the page (`mountQuestion`), so a form's title and words have their own ids.
        const titleId = form ? 'confirm-form-title' : 'confirm-dialog-title';
        const bodyId = form ? 'confirm-form-body' : 'confirm-dialog-body';
        const backdrop = document.createElement('div');
        backdrop.className = 'ui-modal-backdrop confirm-dialog-backdrop';
        backdrop.innerHTML = `
            <div class="ui-modal confirm-dialog${content?.mount ? ' has-content' : !details && !input ? ' is-simple' : ''}" role="dialog" aria-modal="true" aria-labelledby="${titleId}" aria-describedby="${bodyId}">
                <div class="ui-modal-head">
                    <h3 id="${titleId}">${titleParams ? '' : escapeHtml(title || 'Confirm action')}</h3>
                </div>
                <div class="ui-modal-body">
                    ${content?.mount ? `<div class="confirm-dialog-content-frame"><section class="confirm-dialog-content" data-confirm-content tabindex="0" aria-label="${escapeHtml(String(content.label || 'Details'))}"></section></div>` : ''}
                    <p id="${bodyId}" data-confirm-body${composed ? ' data-i18n-fmt="confirm.body"' : ''}>${bodyParams ? '' : escapeHtml(body || 'Continue?')}</p>
                    ${renderConfirmDialogDetails(details, composed)}
                    ${!input ? '' : Array.isArray(choices)
                        ? `<select class="ui-control files-modal-input confirm-dialog-input" data-confirm-input aria-labelledby="${titleId}">${choices.map((choice) => `<option value="${escapeHtml(String(choice?.value ?? ''))}">${escapeHtml(String(choice?.label ?? choice?.value ?? ''))}</option>`).join('')}</select>`
                        : `<input class="ui-control files-modal-input confirm-dialog-input" data-confirm-input type="text" aria-labelledby="${titleId}" value="${escapeHtml(initialValue)}">`}
                </div>
                <div class="ui-modal-actions${alternative || fromAlternative ? ' is-choice' : ''}">
                    ${alternative ? `<button type="button" class="btn btn-default" data-confirm-alternative>${escapeHtml(alternative.label)}</button>` : ''}
                    ${alert ? '' : `<button type="button" class="btn btn-default" data-confirm-cancel>${escapeHtml(cancelLabel)}</button>`}
                    <button type="button" class="btn${danger ? ' btn-danger' : ''}"${danger ? '' : ' data-primary'} data-confirm-ok${composed ? ' data-i18n-fmt="confirm.ok"' : ''}>${escapeHtml(confirmLabel)}</button>
                </div>
            </div>
        `;
        // Words filled from a template (`bodyParams`, a content's label with `params`) are the dialog's own: the overlay
        // never reads them, since they hold what someone named. Another interface language or dictionary says them
        // again in place from the template and its values: only their text is written, inside the Text that stands
        // (`writeTextInPlace`), so a selected name, a field's words, its selection and the keyboard stay, and the
        // translation memory is asked for the template, never the name.
        // The template is asked for once, when the dialog opens (`fill`); saying it again reports nothing to the
        // generator, as every mounted surface says its words again (`withPassiveLookups`).
        const filled = new Map();  // element → [template, params]
        const fill = (element, key, params) => { filled.set(element, [key, params]); fmtInto(element, key, params); };
        const labels = composed && typeof recompose === 'function' && {
            title: backdrop.querySelector('h3'), body: backdrop.querySelector('[data-confirm-body]'),
            confirmLabel: backdrop.querySelector('[data-confirm-ok]') };
        const sayAgain = () => {
            const copy = recompose(labels);
            if (title === undefined && !titleParams && typeof copy?.title === 'string') {
                labels.title.setAttribute('data-i18n-skip', '');
                writeTextInPlace(labels.title, copy.title);
            }
            if (!bodyParams && typeof copy?.body === 'string') writeTextInPlace(labels.body, copy.body);
            const rows = detailRows(copy?.details);
            backdrop.querySelectorAll('.confirm-dialog-detail-row').forEach((node, index) => {
                if (!rows[index]) return;
                writeTextInPlace(node.querySelector('dt'), String(rows[index].label ?? 'Detail'));
                writeTextInPlace(node.querySelector('dd'), String(rows[index].value ?? ''));
            });
            if (typeof copy?.confirmLabel === 'string') writeTextInPlace(labels.confirmLabel, copy.confirmLabel);
        };
        // The name the body is lent while it scrolls (`bindScrollFade`), asked for once, as the dialog opens. A new
        // language renames a body that carries it; one that starts to scroll later takes the name as it is then.
        const region = !input && !details && !content?.mount ? backdrop.querySelector('.ui-modal-body') : null;
        region?.setAttribute('data-i18n-skip-attrs', '');  // its translated name never becomes an overlay source
        const sayRegion = () => region ? catalogLabel(region, 'confirm.body_region', 'Confirmation text') : '';
        let regionName;
        const resay = () => withPassiveLookups(() => {
            for (const [element, [key, params]] of filled) writeTextInPlace(element, fmt(key, params));
            if (labels) sayAgain();
            const name = sayRegion();
            if (name === regionName) return;
            regionName = name;
            if (region?.hasAttribute('aria-label')) region.setAttribute('aria-label', name);
        });
        if (bodyParams) fill(backdrop.querySelector('[data-confirm-body]'), body, bodyParams);
        if (titleParams) fill(backdrop.querySelector(`#${titleId}`), title, titleParams);
        if (details?.summaryParams && detailRows(details).length) fill(backdrop.querySelector('.confirm-dialog-details summary'), details.summary, details.summaryParams);
        let settled = false;
        const question = backdrop.querySelector('[role="dialog"]');
        let disposeFocus = null;
        let disposeContent = null;
        let disposeContentFade = null;
        const finish = (value, focus) => {
            if (settled) return;
            settled = true;
            document.removeEventListener('keydown', onKey);
            globalThis.window?.removeEventListener?.('ouro:language-changed', resay);
            signal?.removeEventListener?.('abort', cancel);
            mounted.dispose();
            disposeFocus?.(focus);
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
        const cancel = (focus) => finish(result(false), focus);
        const ok = backdrop.querySelector('[data-confirm-ok]');
        const other = alternative && backdrop.querySelector('[data-confirm-alternative]');
        let heldFocus;
        onActionsReady?.((suspend) => {
            if (settled) return;
            // Disabling a focused button would drop the keyboard out of the modal. Hold it on
            // the question and only return it if the reader didn't move to Cancel or the text.
            if (suspend && (document.activeElement === ok || document.activeElement === other)) {
                heldFocus = document.activeElement;
                question.focus({ preventScroll: true });
            }
            ok.disabled = suspend;
            if (other) other.disabled = suspend;
            if (!suspend && heldFocus) {
                if (document.activeElement === question) heldFocus.focus({ preventScroll: true });
                heldFocus = null;
            }
        });
        backdrop.addEventListener('click', (event) => {
            if (settled || backdrop.inert) return;
            if (event.target === backdrop || event.target.closest('[data-confirm-cancel]')) {
                finish(result(false));
            } else if (other && !other.disabled && event.target.closest('[data-confirm-alternative]')) {
                cancel();
                alternative.choose();
            } else if (!ok.disabled && event.target.closest('[data-confirm-ok]')) {
                finish(result(true));
            }
        });
        const onKey = (event) => {
            if (event.defaultPrevented || event.isComposing || backdrop.inert) return;  // inert: a newer one stands over it
            if (event.key === 'Escape') {
                if (!question.contains(event.target) && (mounted.host ?? undefined) !== openModalDialogs(document).at(-1)) return;
                event.preventDefault();
                cancel();
            } else if (input && event.key === 'Enter' && event.target === backdrop.querySelector('[data-confirm-input]')) {
                event.preventDefault();
                // An Enter held down on another control (the OK of an alert over this form) only repeats here: no new press.
                if (!event.repeat && !ok.disabled) finish(result(true));
            }
        };
        const mounted = mountQuestion(backdrop, cancel, { host, layers, form });
        if (labels && body === undefined) sayAgain();
        regionName = sayRegion();
        document.addEventListener('keydown', onKey);
        globalThis.window?.addEventListener?.('ouro:language-changed', resay);
        if (content?.mount) {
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
        // In a window its caller did not name, the next key may be meant for that window's own control (an open file's Open, a
        // sheet's Close): there too the question opens on its own words, unless the caller chose Cancel.
        const unnamed = host === undefined && Boolean(mounted.host), onCancel = focusCancel && !alert;
        const first = mounted.interrupts || (unnamed && !onCancel) ? question
            : backdrop.querySelector(onCancel ? '[data-confirm-cancel]' : input ? '[data-confirm-input]' : '[data-confirm-ok]');
        disposeFocus = bindDialogFocus(question, {
            initialFocus: first,
            bodyRegion: region && (() => regionName),
            onEscape: cancel,
            returnFocus: mounted.interrupts || returnFocus === undefined ? mounted.returnFocus : returnFocus,
        });
        first?.select?.();
        signal?.addEventListener?.('abort', cancel);
        if (signal?.aborted) cancel();
    });
}
