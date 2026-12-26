// The steps a sign-in card shows for finishing a sign-in, as markup: the account name a family asks for first, the
// engine's disclosed link and one-time code, the press to ChatGPT's other way, the optional paste-code entry, and the
// copy-paste command for the owner's own terminal, shown directly for an external-terminal sign-in or collapsed under
// Advanced as the fallback.
// harness_login_cards.js decides which steps a job offers and owns the card around them; pure, so node tests read
// every step without a DOM.

import { linkComesBack, loginByCode } from './harness_login_facts.js';
import { fmt } from './i18n.js';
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
