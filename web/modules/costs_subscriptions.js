/** Dashboard › Costs, the Subscriptions block: one door per kind of account with what its quota says, and the door to
 *  Accounts and keys. costs.js reads and shows it; nothing here asks for anything. */
import { READ_OK, accountRows, facetReadState } from './claudexor_status_store.js';
import { humanizeResetAt, needsSignIn, quotaSummary } from './harness_accounts.js';
import { harnessPresentation } from './harness_presentation.js';
import { controlIcon, doorSignHtml } from './page_icons.js';
import { escapeHtmlAttr } from './ui_primitives.js';

/** The Subscriptions block's doors, from the passive quota read (`GET /api/claudexor/status?view=quota`: the roster and
 *  the windows the engine last observed; it starts and refreshes nothing). One per kind of account, in counted facts
 *  and never an average of several accounts: how many are in rotation, how many of them have room, how many are at
 *  their limit and when the first of those returns, how many were not checked, how many wait for a sign-in, are
 *  refused where they run or failed verification. An account has room only when its window says a share used and nothing else
 *  (harness_accounts.js quotaSummary); any other answer, "availability not proven" included, is not checked. Then
 *  Accounts and keys, which also says when the roster could not be read.
 *  `{ path, name, meta, value, tone, harness }`, `path` a Settings path. */
export function subscriptionDoors(payload, { transportError = '', nowMs = Date.now() } = {}) {
    const accountsRead = facetReadState(payload, 'accounts', { transportError });
    const quotaRead = facetReadState(payload, 'quota', { transportError });
    const accounts = accountsRead === READ_OK ? accountRows(payload) : [];
    const count = (n, words) => (n ? `${n} ${words}` : '');
    const doors = [...new Set(accounts.map((row) => row.harness))].map((harness) => {
        const own = accounts.filter((row) => row.harness === harness);
        // Match Accounts' rotation count (`takesTurns`): an old quota window cannot put a failed or refused
        // account back in rotation. For the advice here, only config_dir_login supports native sign-in.
        // Keep the legacy wording if the engine omits the kind; a rejected key or token failed verification.
        const failed = own.filter((row) => needsSignIn(row));
        const need = failed.filter((row) => !row.credential_kind || row.credential_kind === 'config_dir_login').length;
        const away = own.filter((row) => row.enabled && row.location_refusal).length;
        const rotation = own.filter((row) => row.enabled && !row.location_refusal && !needsSignIn(row));
        const windows = rotation.map((row) => quotaSummary(payload?.quota || [], harness, row.profile_id,
            { quotaRead, nowMs, absences: payload?.quota_absences, availabilityScope: payload?.availability_scope }));
        const spent = windows.filter((window) => window.exhausted);
        const open = windows.filter((window) => !window.exhausted && /^\d+% used( · resets [^·]+)?$/.test(window.label)).length;
        const checked = spent.length + open;
        const returns = spent.map((window) => window.resetsAt).filter((at) => Number.isFinite(Date.parse(at))).sort((a, b) => Date.parse(a) - Date.parse(b))[0];
        const value = !rotation.length ? 'None in rotation' : quotaRead !== READ_OK ? 'Limits not checked' : !checked ? 'Usage not checked'
            : rotation.length === 1 ? (open ? 'Has room' : 'At its limit') : `${open} of ${rotation.length} have room`;
        return { path: `accounts/${harness}`, name: harnessPresentation(harness).label, harness, value, tone: checked && !open ? 'warn' : '',
            meta: [count(rotation.length, 'in rotation'), rotation.length > 1 ? count(spent.length, 'at the limit') : '',
                returns ? `next reset ${humanizeResetAt(returns, nowMs)}` : '', checked ? count(rotation.length - checked, 'not checked') : '',
                count(away, 'unavailable in this location'), count(need, need === 1 ? 'needs sign-in' : 'need sign-in'),
                count(failed.length - need, 'failed verification'),
                count(own.length - rotation.length - away - failed.length, 'out of rotation')].filter(Boolean).join(' · ') };
    });
    const meta = accountsRead !== READ_OK ? 'The accounts could not be read now.'
        : doors.length ? 'Sign in, add an account or take one out of rotation.' : 'No subscription account yet.';
    return [...doors, { path: 'accounts', name: 'Accounts and keys', meta, value: '', tone: '', harness: '' }];
}
function subscriptionDoorHtml({ path, name, meta, value, tone, harness }) {
    const mark = harness ? harnessPresentation(harness) : null;
    const glyph = mark ? `<svg viewBox="${mark.viewBox}" width="1em" height="1em" fill="currentColor" focusable="false"><path d="${mark.path}"></path></svg>` : controlIcon('globe', 16);
    return `<button type="button" class="ui-row settings-row" data-kind="door" data-lead data-costs-account="${escapeHtmlAttr(path)}">`
        + `<span class="settings-head-glyph dashboard-settings-glyph" aria-hidden="true">${glyph}</span>`
        + `<span class="ui-row-title"${harness ? ' data-i18n-authored' : ''}>${escapeHtmlAttr(name)}</span><span class="ui-row-meta"><span>${escapeHtmlAttr(meta)}</span></span><span class="ui-row-actions">`
        + `${value ? `<span class="settings-row-value"${tone ? ` data-tone="${tone}"` : ''}>${escapeHtmlAttr(value)}</span>` : ''}`
        + `${doorSignHtml()}</span></button>`;
}

/** Paint the doors into `host`: a row that stays keeps its node and its focus. */
export function paintSubscriptionDoors(host, doors) {
    const focused = host.contains(document.activeElement) ? document.activeElement : null;
    const kept = new Map([...host.children].map((row) => [row.dataset.costsAccount, row]));
    const desired = document.createElement('div');
    desired.innerHTML = doors.map(subscriptionDoorHtml).join('');
    for (const [index, next] of [...desired.children].entries()) {
        const row = kept.get(next.dataset.costsAccount) || next;
        kept.delete(next.dataset.costsAccount);
        if (row !== next && row.innerHTML !== next.innerHTML) row.replaceChildren(...next.children);
        if (host.children[index] !== row) host.insertBefore(row, host.children[index] || null);
    }
    for (const row of kept.values()) row.remove();
    if (focused) (host.contains(focused) ? focused : host.querySelector('[data-costs-account="accounts"]'))?.focus({ preventScroll: true });
}
