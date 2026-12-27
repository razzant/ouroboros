// The steps a sign-in card shows for finishing a sign-in, as markup: the account name a family asks for first, the
// engine's disclosed link and one-time code, the press to ChatGPT's other way, the optional paste-code entry, and the
// copy-paste command for the owner's own terminal, shown directly for an external-terminal sign-in or collapsed under
// Advanced as the fallback.
// harness_login_cards.js decides which steps a job offers and owns the card around them; pure, so node tests read
// every step without a DOM.

import {
    attachFallbackDue, attachShellLabel, deviceCodeDisclosure, externalTerminalActionAvailable, jobStateSummary, linkComesBack, loginByCode,
    loginCardFace, loginFailureText, loginInputSupport, loginRetryAvailable, loginWaitWords, loginWay, otherWayOffered,
} from './harness_login_facts.js';
import { fmt } from './i18n.js';
import { fluentIcon } from './page_icons.js';
import { statusMarkHtml } from './status_mark.js';
import { escapeHtmlAttr as escapeHtml, safeExternalHrefAttr } from './utils.js';

/** The engine's verbatim reason, behind the same disclosure on both card faces. */
export const loginEngineDetails = text => text ? '<details class="ui-disclosure" data-login-engine-said>'
    + '<summary data-login-engine-toggle>Details</summary>'
    + `<p data-i18n-skip>${escapeHtml(text)}</p></details>` : '';

/** The name for a family that keeps each account under its own (the Add-account dialog's rules), with its note. */
export function profileNameEntryHtml(note) {
    return `
            <div class="harness-code-entry" data-profile-name-entry>
                <label for="harness-profile-name-input">Account name</label>
                <div class="harness-code-entry-row">
                    <input class="ui-control" type="text" id="harness-profile-name-input" data-profile-name-input autocomplete="off" spellcheck="false"
                        placeholder="e.g. work">
                    <button type="button" class="btn btn-primary" data-profile-name-submit>Add account &amp; connect</button>
                </div>
                ${note ? `<div class="settings-inline-status" data-tone="muted" data-profile-name-note data-i18n-fmt>${escapeHtml(note)}</div>` : ''}
            </div>`;
}

/**
 * The disclosed sign-in link, opened only through the house helper (http/https, escaped by the helper itself; anything
 * else renders no link at all), with an explicit Copy. `code` is the device flow's one-time code as markup (escaped
 * text, or the card's volatile-slot mask), shown big and selectable with its own Copy, never auto-copied. A link that ends
 * on the computer where Ouroboros runs says so outside the desktop app, where nothing tells that this page is open there.
 */
export function signInLinkHtml(disclosure, code, inApp = false) {
    const href = safeExternalHrefAttr(disclosure.url);
    const link = href ? `
        <div class="harness-signin-actions">
            <a class="btn btn-primary" data-open-signin href="${href}" target="_blank" rel="noopener">Open sign-in link</a>
            <button type="button" class="btn btn-default" data-copy-signin-link>Copy link</button>
        </div>${linkComesBack(disclosure) && !inApp ? `
        <div class="settings-inline-note" data-login-elsewhere>Open the link on the computer where Ouroboros runs; in Docker this way does not work.</div>` : ''}` : `
        <div class="settings-inline-note" data-tone="error" data-unsafe-signin-link>
            The engine disclosed a sign-in link this app will not open (only http and https links are opened).
        </div>`;
    return link + (code ? `
        <div class="harness-device-code">
            <p>Enter this one-time code on that page:</p>
            <div class="harness-code" data-device-code data-i18n-skip>${code}</div>
            <button type="button" class="btn btn-default" data-copy-device-code>Copy code</button>
        </div>` : '');
}

/**
 * ChatGPT's two ways stand one press apart: the one this sign-in does not go and, beside its failure, the same one once more.
 * The press ends the sign-in on the card, so where the page may not come back the press itself says where it works.
 */
export function loginWaysHtml(active, inApp = false) {
    const byCode = loginByCode(active);
    return `
        <div class="harness-signin-actions">
            ${active.verdict ? '<button type="button" class="btn btn-primary" data-login-retry>Try again</button>' : ''}
            <button type="button" class="btn btn-default" data-login-other-way>${byCode ? 'Sign in without a code' : 'Sign in with a code'}</button>
        </div>${byCode && !inApp ? `
        <div class="settings-inline-note" data-login-other-way-where>Without a code, signing in works only in a browser on the computer where Ouroboros runs, not in Docker.</div>` : ''}`;
}

/** The paste-code entry: optional by design, so its label carries both the "if" and the "otherwise". */
export function codeEntryHtml(active, busy) {
    return `
        <div class="harness-code-entry" data-code-entry>
            <label for="harness-code-input">If the browser shows a code instead of finishing, paste it here (otherwise the sign-in completes on its own):</label>
            <div class="harness-code-entry-row">
                <input class="ui-control ui-control-code" type="text" id="harness-code-input" data-login-code-input autocomplete="off" spellcheck="false"
                    placeholder="sign-in code"${active.inputSent ? ' disabled' : ''}>
                <button type="button" class="btn btn-default" data-login-code-submit${busy ? ' disabled' : ''}>${active.inputBusy ? 'Sending…' : (active.inputSent ? 'Code sent' : 'Submit code')}</button>
            </div>
            ${active.inputError ? `<div class="settings-inline-note" data-tone="error" data-i18n-skip>${escapeHtml(active.inputError)}</div>` : ''}
            ${active.inputSent ? `<div class="settings-inline-status" data-tone="muted">${escapeHtml(active.inputNote || 'Code sent — finishing the sign-in…')}</div>` : ''}
        </div>`;
}

// One command for both places: inert copy-paste text for the labelled shell, never an embedded terminal.
const commandHtml = (command, shellLabel) => `
            <p><strong data-i18n-fmt>${escapeHtml(fmt('Command for {shell}:', { shell: shellLabel }))}</strong></p>
            <pre class="harness-attach-command" data-attach-command data-i18n-skip>${escapeHtml(command)}</pre>
            <button type="button" class="btn btn-default" data-copy-attach>Copy command</button>`;

/** An external-terminal sign-in's command, shown directly. */
export function externalCommandHtml(command, shellLabel) {
    return `
        <div class="harness-external-terminal" data-login-external-command>
            <p>Continue this sign-in in your own terminal (outside Ouroboros).</p>${commandHtml(command, shellLabel)}
        </div>`;
}

/** The demoted fallback: the same command collapsed under Advanced, saying why it is offered. */
export function attachFallbackHtml(active, shellLabel) {
    const why = !active.engineDegraded
        ? 'No sign-in link arrived yet. You can run this in your own terminal (outside Ouroboros) instead; the card follows the progress automatically:'
        : (active.setupLoginSource === 'legacy_global_operation'
            ? 'This older agent service exposes only a global sign-in capability, not a per-agent host guarantee. Run this in your own terminal (outside Ouroboros); the card follows the progress automatically:'
            : 'This agent uses an external terminal for sign-in on this host. Run this outside Ouroboros; the card follows the progress automatically:');
    return `
        <details class="harness-advanced" data-login-advanced>
            <summary data-login-advanced-toggle>Advanced: sign in from your own terminal</summary>
            <p>${why}</p>${commandHtml(active.attachCommand, shellLabel)}
        </details>`;
}

/* ---- The sign-in on setup's sheet -----------------------------------------------------------------------------------
   One thing at a time, in the words of someone who has met neither the engine nor its accounts: the page to open, the code
   it asks for, what is awaited, and what to do when it did not work. The controls carry the card's own data attributes, so
   harness_login_cards.js drives them as it drives its card. */

/** Red dots and what is awaited. */
export const waitHtml = (words) => `<div class="signin-wait sheet-dots" role="status">${statusMarkHtml('', { shape: 'moving' })}<span data-i18n-fmt>${escapeHtml(words)}</span></div>`;

// One tile for each letter; the text stays the code whole, for a selection and for the card's own in-place writes.
const codeTilesHtml = (code) => `<div class="signin-code" role="group" data-device-code data-i18n-skip aria-label="${escapeHtml(fmt('One-time code: {code}', { code }))}">${
    [...code].map((letter) => (/[\s-]/.test(letter) ? `<i>${escapeHtml(letter)}</i>` : `<b>${escapeHtml(letter)}</b>`)).join('')}</div>`;

/**
 * The sign-in's markup, or '' for a state the ordinary card says better: an account to name, another sign-in found open, a
 * stop nobody confirmed, a refused place, the person's own terminal. `inline`: under a helper's row, which says the name and
 * the wait itself. `opened` on the job (set by the host): the page was opened from here, 'copied' with its code.
 */
export function sheetLoginHtml(active, { name, inApp = false, inline = false, refused = false, statusPayload = null, nowMs = Date.now() } = {}) {
    const kind = active.verdict?.kind || '', face = loginCardFace(active), { terminal } = jobStateSummary(active.envelope);
    if (active.observed || refused || active.transport === 'client_pty' || externalTerminalActionAvailable(active)
        || !['progress', 'device', 'error'].includes(face) || !['', 'failure', 'unconfirmed', 'success'].includes(kind)) return '';
    const card = ({ title = '', copy = '', skip = false, alert = false, act = '' }) => `<div class="signin-card" data-login-card${alert ? ' role="alert"' : ''}>${
        alert && !inline ? `<span class="signin-alert">${fluentIcon('warning', 22)}</span>` : ''}${
        inline ? '' : `<h2 class="step-title" tabindex="-1" data-i18n-fmt>${escapeHtml(title)}</h2>`}${
        copy ? `<p class="step-copy"${skip ? ' data-i18n-skip' : ' data-i18n-fmt'}>${escapeHtml(copy)}</p>` : ''}<div class="sheet-act">${act}</div></div>`;
    const big = inline ? '' : ' sheet-big';
    const press = (words, attribute, { primary = false, icon = '' } = {}) => `<button type="button" class="btn ${primary ? 'btn-primary' : 'btn-default'}${big}" ${attribute}>${icon}<span>${words}</span></button>`;
    const byCode = loginByCode(active);
    const quietWay = `<button type="button" class="btn btn-ghost" data-login-other-way>${byCode ? 'Sign in without a code' : 'Sign in with a code'}</button>`;
    const where = byCode && !inApp ? `<p class="sheet-note" data-login-other-way-where>Without a code, signing in works only in a browser on the computer where Ouroboros runs, not in Docker.</p>` : '';

    if (face === 'error' || kind === 'failure' || kind === 'unconfirmed') {
        const late = kind === 'failure' && byCode && active.verdict.reason === 'timed_out';
        const [title, copy] = face === 'error' ? [fmt('The sign-in didn’t start'), active.error]
            : kind === 'unconfirmed' ? [fmt('I can’t tell yet if it worked'), fmt('{name} has not confirmed the sign-in. If you finished it, wait a moment: I’ll notice.', { name })]
                : late ? [fmt('The code ran out of time'), fmt('Some ChatGPT accounts do not allow codes until they are turned on under Security in ChatGPT’s settings.')]
                    : [fmt('The sign-in didn’t go through'), loginFailureText(active)];
        const retry = loginRetryAvailable(active);
        const said = String(active.envelope?.job?.message || '').trim();
        return card({ title, copy, skip: face === 'error', alert: true, act: `
            ${active.maintenanceProblem ? (active.requiredActions || []).map((action) => `<p class="sheet-note" data-login-required-action data-i18n-skip>${escapeHtml(action)}</p>`).join('') : ''}
            <p class="sheet-note">Nothing is lost.</p>
            ${retry ? press(late ? 'Get a new code' : 'Try again', 'data-login-retry', { primary: true, icon: fluentIcon('arrow-clockwise', 18, 'regular') }) : ''}
            ${press(inline ? 'Not now' : 'Pick another way', 'data-login-dismiss')}
            ${kind === 'failure' && otherWayOffered(active, retry) ? quietWay + where : ''}
            ${kind ? loginEngineDetails(said) : ''}` });
    }
    const words = loginWaitWords(active, { name, statusPayload }), title = fmt('Sign in to {name}', { name });
    const disclosure = !kind && !active.switching && !active.confirming && !terminal ? deviceCodeDisclosure(active.envelope || {}) : null;
    const fallback = attachFallbackDue(active, nowMs) && !kind && !terminal ? attachFallbackHtml(active, attachShellLabel(active.attachShell)) : '';
    if (!disclosure) return inline && !fallback ? '<div class="signin-card" data-login-card hidden></div>' : card({ title, act: (inline ? '' : waitHtml(words)) + fallback });

    const href = safeExternalHrefAttr(disclosure.url), { opened = '' } = active, code = disclosure.code;
    const paste = loginInputSupport(active.envelope);
    const open = !href ? '' : `<a class="btn ${opened ? 'btn-default' : 'btn-primary'}${big}" data-open-signin${code ? ' data-with-code' : ''} href="${href}" target="_blank" rel="noopener">${
        fluentIcon(opened || !code ? 'arrow-up-right' : 'copy', 18, 'regular')}<span data-i18n-fmt>${escapeHtml(!loginWay(active) ? (opened ? fmt('Open the page again') : fmt('Open the sign-in page'))
        : opened ? fmt('Open {name} again', { name }) : code ? fmt('Copy code and open {name}', { name }) : fmt('Open {name}', { name }))}</span></a>`;
    const copy = code ? fmt('The page that opens will ask for this code.')
        : opened ? fmt('Allow access there and come back. I’ll notice.') : fmt('Its page opens in your browser. Allow access there and come back: I’ll notice.');
    const checking = jobStateSummary(active.envelope).phase === 'verifying';
    return card({ title: opened && !code ? fmt('Finish in the browser') : title, copy, act: `
        ${code ? codeTilesHtml(code) : ''}
        ${open || `<p class="sheet-note" data-tone="error" data-unsafe-signin-link>The engine disclosed a sign-in link this app will not open (only http and https links are opened).</p>`}
        ${!inline && (opened || checking) ? waitHtml(opened === 'copied' && !checking ? fmt('Code copied. Waiting for {name}', { name }) : words) : ''}
        ${code && href ? `<p class="sheet-note" data-i18n-fmt>${escapeHtml(fmt('No browser here? Type the code on any other device at {address}.', { address: disclosure.url.replace(/^https?:\/\//, '') }))}</p>` : ''}
        ${linkComesBack(disclosure) && !inApp ? `<p class="sheet-note" data-login-elsewhere>Open the page on the computer where Ouroboros runs; in Docker this way does not work.</p>` : ''}
        ${paste ? `<div class="signin-paste" data-code-entry><label for="harness-code-input">The page shows a code? Paste it here.</label><div>
            <input class="ui-control" type="text" id="harness-code-input" data-login-code-input autocomplete="off" spellcheck="false" placeholder="Sign-in code"${active.inputSent ? ' disabled' : ''}${active.inputError ? ' aria-invalid="true"' : ''}>
            <button type="button" class="btn btn-default" data-login-code-submit${active.inputBusy || active.inputSent ? ' disabled' : ''}>${active.inputBusy ? 'Sending…' : active.inputSent ? 'Sent' : 'Send'}</button></div>
            ${active.inputError ? `<p class="sheet-note" data-tone="error" role="alert" data-i18n-skip>${escapeHtml(active.inputError)}</p>` : ''}</div>` : ''}
        ${otherWayOffered(active, true) || !code ? `<div class="signin-quiet">${otherWayOffered(active, true) ? quietWay : ''}${href && !code ? '<button type="button" class="btn btn-ghost" data-copy-signin-link>Copy link</button>' : ''}</div>${
        otherWayOffered(active, true) ? where : ''}` : ''}
        ${fallback}` });
}
