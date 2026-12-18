// Account Resources owns placement. The local gateway owns the client and the engine owns consent;
// this view holds exact displayed revisions and reconciles an unconfirmed action by reading, never by resending.
import { APP_SETTINGS_ORIGIN, fetchJson, withinRequestLifetime } from './api_client.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { accountName } from './claudexor_status_store.js';
import { EXTERNAL_LINK_MARK } from './page_icons.js';
import { escapeHtmlAttr as esc } from './utils.js';

const ENDPOINT = '/api/owner/claudexor/account-credits';
export const CLAUDE_USAGE_URL = 'https://claude.ai/settings/usage';
const NATIVE = 'native_credits';
const MANAGED = 'provider_managed';
const keyOf = (harness, profile) => JSON.stringify([harness, profile]);
const key = account => keyOf(account.harnessId, account.profileId);
const text = value => typeof value === 'string' && value.trim() !== '';
const nullable = value => value === null || text(value);
const oldPayer = account => ['payer_changed', 'payer_unconfirmed'].includes(account.reason);

/** Malformed or ambiguous lists are not a current settings read. Opaque ids are never normalized. */
function creditSnapshot(body) {
    if (typeof body?.client !== 'string' || body.client !== body.client.trim() || !/^[a-z0-9][a-z0-9_-]{0,63}$/.test(body.client)
        || !Array.isArray(body.accounts)) return null;
    const seen = new Set();
    for (const item of body.accounts) {
        if (!text(item?.harnessId) || !text(item.profileId) || ![NATIVE, MANAGED].includes(item.mode)
            || ![item.payerId, item.payerLabel, item.revision, item.reason].every(nullable)
            || typeof item.enabled !== 'boolean' || typeof item.eligible !== 'boolean'
            || (item.mode === MANAGED && (item.enabled || item.revision !== null))
            || (item.payerId === null) !== (item.revision === null)
            || (item.enabled && !item.revision) || item.eligible !== (item.reason === null)
            || (item.eligible && !item.enabled) || seen.has(key(item))) return null;
        seen.add(key(item));
    }
    return { client: body.client, accounts: body.accounts };
}

export const creditAccounts = body => creditSnapshot(body)?.accounts ?? null;
export const creditAccountFor = (list, row) => (list || []).find(item => item.harnessId === row?.harness
    && item.profileId === row?.profile_id) || null;
const creditsSwitchable = account => account?.mode === NATIVE && account.harnessId !== 'claude'
    && Boolean(account.payerId && account.revision);
const sameSetting = (a, b) => Boolean(a && b && a.payerId === b.payerId && a.revision === b.revision && a.enabled === b.enabled);
const isTurnOn = account => creditsSwitchable(account) && account.harnessId === 'codex' && !account.enabled
    && account.reason === 'consent_disabled' && text(account.payerLabel);

/** `onChanged`: what this window showed is no longer the setting, so another window showing the same must read again.
 *  It follows a confirmed save, or a read after an unconfirmed write that shows a changed setting. */
export function createAccountCreditsStore({ fetchImpl, onChange = () => {}, onChanged = () => {}, isOpen = () => true,
    lifetimeMs = 30_000 } = {}) {
    const state = { read: 'unread', client: '', accounts: [], error: null, loading: null, actions: new Map(), writing: false,
        refreshingResources: false };
    let readAfterResources = false;
    const aborter = new AbortController();
    const disposed = () => aborter.signal.aborted;
    const notify = () => { if (!disposed()) onChange(); };
    const request = init => withinRequestLifetime(signal => fetchJson(ENDPOINT, { ...init, signal },
        { fetchImpl, requireBody: true }), { signal: aborter.signal, lifetimeMs });
    // A current snapshot resolves pending checks without confirming the earlier writes. Return whether
    // it shows a changed or missing setting so a successful save adopting the same snapshot tells peers just once.
    function adopt(snapshot) {
        Object.assign(state, snapshot, { read: 'ok', error: null });
        let changed = false;
        for (const [id, entry] of state.actions) {
            if (entry.needsRead && entry.shown
                && !sameSetting(entry.shown, state.accounts.find(item => key(item) === id))) changed = true;
            entry.needsRead = false;
        }
        return changed;
    }
    const action = (harness, profile) => state.actions.get(keyOf(harness, profile)) || {};

    function load() {
        if (disposed() || state.loading) return state.loading;
        if (state.refreshingResources) { readAfterResources = true; return null; }
        const current = () => !disposed() && state.loading === loading;
        const loading = (async () => {
            try {
                const snapshot = creditSnapshot(await request({ cache: 'no-store' }));
                if (!snapshot) throw Object.assign(new Error(), { unreadable: true });
                if (!current()) return;
                if (state.client && snapshot.client !== state.client) state.actions.clear();
                if (adopt(snapshot)) onChanged();
                readAfterResources = false;
            } catch (error) {
                if (!current()) return;
                readAfterResources = false;
                state.read = [404, 501].includes(error?.status) ? 'unsupported' : 'failed';
                state.error = error?.unreadable ? { unreadable: true } : { detail: String(error?.message || error) };
            } finally {
                if (current()) {
                    state.loading = null;
                    notify();
                }
            }
        })();
        state.loading = loading;
        notify();
        return loading;
    }

    const readIfOpen = () => {
        if (readAfterResources && !state.writing && !state.refreshingResources && isOpen()) void load();
    };

    // A return asks for a passive read, but is not evidence that a pending answer is obsolete.
    function refreshOnReturn() {
        if (disposed() || state.loading || !isOpen()) return;
        readAfterResources = true;
        if (state.read === 'ok') state.read = 'stale';
        queueMicrotask(readIfOpen);
    }

    // New evidence does make a pending answer obsolete. The promise's identity already fences late replies.
    function invalidate() {
        if (disposed()) return;
        state.loading = null;
        readAfterResources = true;
        if (state.read === 'ok') state.read = 'stale';
        queueMicrotask(readIfOpen);
    }

    function setResourceRefresh(active, bindingChanged = false) {
        if (disposed() || (active === state.refreshingResources && !bindingChanged)) return;
        state.refreshingResources = active;
        if (bindingChanged || (active && (state.read !== 'unread' || state.loading))) invalidate();
        else if (!active) {
            // Repaint in the resource owner's existing write, then read once after its settlement.
            queueMicrotask(readIfOpen);
        }
    }

    function canSet(account, enabled, client = state.client) {
        if (disposed() || state.writing || state.read === 'unsupported' || !client || client !== state.client
            || !creditsSwitchable(account) || typeof enabled !== 'boolean' || account.enabled === enabled) return false;
        const current = state.accounts.find(item => key(item) === key(account));
        return creditsSwitchable(current) && sameSetting(current, account) && !state.actions.get(key(account))?.needsRead
            && (!enabled || (state.read === 'ok' && !state.loading && !state.refreshingResources
                && isTurnOn(current) && current.payerLabel === account.payerLabel));
    }

    async function set(account, enabled, client = state.client) {
        if (!canSet(account, enabled, client)) return null;
        const { harnessId, profileId, payerId, revision } = account;
        const entry = { busy: true };
        state.actions.set(key(account), entry);
        state.loading = null; // the pre-write GET can update neither the snapshot nor its read error
        state.writing = true; // this endpoint returns a whole list, so serialize writes even on different rows
        notify();
        try {
            const snapshot = creditSnapshot(await request({ method: 'PATCH', headers: {
                'Content-Type': 'application/json', ...APP_SETTINGS_ORIGIN,
            }, body: JSON.stringify({ harnessId, profileId, payerId, revision, enabled }) }));
            if (disposed()) return null;
            const changed = snapshot?.accounts.find(item => key(item) === key(account));
            if (snapshot?.client !== client || !changed || changed.mode !== NATIVE
                || changed.enabled !== enabled || changed.revision === revision
                || (enabled && (changed.payerId !== payerId || oldPayer(changed) || !text(changed.payerLabel)))) {
                entry.outcome = 'unconfirmed';
            } else {
                adopt(snapshot);
                if (readAfterResources) state.read = 'stale';
                entry.outcome = 'saved';
                onChanged();
            }
        } catch (error) {
            if (disposed()) return null;
            const status = error?.status;
            entry.outcome = [404, 409].includes(status) ? 'changed' : status === 501 ? 'unsupported'
                : [400, 401, 403].includes(status) ? 'refused' : 'unconfirmed';
            if (status === 501) state.read = 'unsupported';
            if (status === 403) entry.message = 'Your administrator or the engine does not allow this change.';
            else if (status === 401) entry.message = 'Access to this setting was denied.';
        }
        if (entry.outcome === 'changed' || entry.outcome === 'unconfirmed') {
            entry.needsRead = true;
            entry.shown = { payerId: account.payerId, revision: account.revision, enabled: account.enabled };
            await load(); // starts after the PATCH settled, even if an older GET is still in flight
        }
        if (disposed()) return null;
        entry.busy = state.writing = false;
        notify();
        readIfOpen();
        return entry.outcome;
    }

    // A PATCH may have landed even if this page leaves before its reply or readback.
    // Ask the remaining windows to read for themselves, once, before closing the channel.
    function dispose() {
        if (disposed()) return;
        const unsettled = [...state.actions.values()].some(entry => (entry.busy && !entry.outcome) || entry.needsRead);
        aborter.abort();
        if (unsettled) onChanged();
    }

    return { state, action, canSet, set, refreshOnReturn, invalidate, setResourceRefresh,
        read: () => state.writing ? state.loading : load(),
        signal: aborter.signal, dispose };
}

const note = words => `<div class="resource-age">${esc(words)}</div>`;
const recheck = busy => `<button type="button" class="btn btn-default" data-credit-recheck aria-disabled="${busy}" aria-busy="${busy}">Check again</button>`;
const message = (title, body, tone = 'warn') => `<div class="resource-message" data-tone="${tone}" role="status" data-resource-reading="credit-result">
    <strong>${esc(title)}</strong><small>${esc(body)}</small></div>`;

const availabilityNote = account => account.reason === 'included_usage_remaining' ? 'Included usage is still available.'
    : account.reason === 'provider_spending_blocked' ? 'The provider has blocked extra spending.'
        : account.reason === 'paid_fallback_disabled' ? 'Paid fallback is disabled.'
            : account.reason === 'owner_reserve' ? 'Your included usage reserve prevents credit spending.'
                : account.reason === 'paired_poll_unavailable' ? 'No usable credit balance is confirmed.'
                    : account.reason === 'credits_unavailable' ? 'New requests cannot use credits right now.'
                        : 'Credits are not available right now.';

function resultMarkup(account, action) {
    switch (action.outcome) {
        case 'changed': return message('This setting changed', action.needsRead
            ? 'Check the setting again before making another change.' : 'Review the current setting before making another change.');
        case 'unconfirmed': return message('Change not confirmed', action.needsRead
            ? 'The setting could not be checked again. No change was resent.' : account
                ? 'The current setting does not confirm what this request did.' : 'The account did not appear in the latest check.');
        case 'unsupported': return message('This engine cannot change credit settings', 'The request was not repeated.');
        case 'refused': return message('Change not allowed', action.message || 'The engine refused this change.');
        default: return '';
    }
}

/** Claude's own usage page does not depend on the engine's support for the local credit setting. */
export function accountCreditsMarkup(row, credits, { panelId = '' } = {}) {
    const account = creditAccountFor(credits?.accounts, row);
    const read = credits?.read || 'unread';
    const action = credits?.actions?.get(keyOf(row.harness, row.profile_id)) || {};
    const id = `${panelId}-credits`;
    const wrap = body => `<section class="resource-reset-section resource-credits" aria-labelledby="${esc(id)}" data-credits-section>
        <h6 id="${esc(id)}" data-resource-reading="credits">Credits after included usage</h6>${body}</section>`;
    if (row.harness === 'claude') {
        return wrap(`<div class="resource-offer-copy">Claude manages extra usage. <a href="${CLAUDE_USAGE_URL}" target="_blank" rel="noopener noreferrer" data-credits-provider-link>Open Claude usage settings ${EXTERNAL_LINK_MARK}</a></div>`);
    }
    const checking = Boolean(credits?.loading || credits?.refreshingResources);
    const lastKnown = read !== 'ok' || checking;
    const readNote = checking || read === 'stale' ? 'Checking credit settings…'
        : read === 'failed' ? 'Credit settings could not be read.' : '';
    const check = recheck(Boolean(checking || credits?.writing));
    const outcome = resultMarkup(account, action);
    if (account?.mode !== NATIVE || read === 'unsupported') {
        if (readNote && row.harness === 'codex') return wrap(`${note(readNote)}${read === 'failed' ? check : ''}${outcome}`);
        if (outcome) return wrap(outcome);
        return '';
    }
    const on = account.enabled;
    const disabled = row.enabled === false || account.reason === 'profile_disabled';
    const payerKnown = text(account.payerLabel) && !oldPayer(account);
    // A cached or unverified grant can only supply the exact binding for a revoke.
    const prior = on && (lastKnown || !payerKnown);
    const label = prior ? 'Previous permission' : lastKnown ? 'Unknown' : on ? (disabled ? 'Account disabled' : 'On') : 'Off';
    const copy = prior ? 'You can still turn off the last saved permission.'
        : disabled ? 'This account cannot use credits while disabled.'
            : lastKnown ? '' : !payerKnown ? 'The billing account could not be confirmed.'
                : on ? 'Turning this off applies to new requests. Work already started can still use credits.'
                    : isTurnOn(account) ? '' : availabilityNote(account);
    const busy = Boolean(action.busy);
    const blocked = Boolean(credits?.writing || action.needsRead);
    const button = on && creditsSwitchable(account)
        ? `<button type="button" class="btn btn-default" data-credit-revoke aria-disabled="${blocked}" aria-busy="${busy}">Turn off credits</button>`
        : isTurnOn(account) && !disabled && !lastKnown ? `<button type="button" class="btn btn-default" data-credit-allow aria-disabled="${blocked}" aria-busy="${busy}">Allow credits…</button>` : '';
    return wrap(`<div class="resource-offer"><div><div class="resource-offer-title"><span class="ui-status" data-tone="${label === 'On' ? 'ok' : 'neutral'}" data-credits-state>${label}</span></div>
        ${text(account.payerLabel) ? `<div class="resource-age" data-i18n-authored>${esc(account.payerLabel)}</div>` : ''}
        ${copy ? `<div class="resource-offer-copy">${esc(copy)}</div>` : ''}
        ${on && !prior && !disabled && !account.eligible ? note(availabilityNote(account)) : ''}</div>${button}</div>
        ${readNote ? note(readNote) : ''}${read === 'failed' || action.needsRead ? check : ''}${outcome}`);
}

/** Returns false without a write, or the store's outcome. The server still compares the displayed revision. */
export async function confirmAllowCredits(row, account, { store, dialogImpl = openConfirmDialog,
    stillHere = () => true, returnFocus } = {}) {
    const client = store.state.client;
    // Do not wait through a stale click: the owner must see the current binding before choosing it.
    if (row.enabled === false || !stillHere() || !store.canSet(account, true, client)) return false;
    const answer = await dialogImpl({
        title: 'Allow credits on {account}?', titleParams: { account: accountName(row) },
        body: 'This installation may use purchased credits for Codex text requests in tasks, including subagents, reviews and background work, until you turn it off.',
        confirmLabel: 'Allow credits', focusCancel: true, signal: store.signal, returnFocus,
        details: { summary: 'What this allows', open: true, rows: [
            { label: 'Billed to', value: account.payerLabel, authored: true },
            { label: 'Order', value: 'Included usage for the same model, then its credits, then any configured fallback.' },
            { label: 'Account', value: 'Auto can try other accounts. A pin keeps that model on the selected account.' },
            { label: 'Budget', value: 'Limits count only known costs. More requests can use credits while charges are unknown.' },
            { label: 'Reset and refill', value: 'Ouroboros uses no reset and buys no credits. The provider may refill them automatically.' },
        ] },
    });
    if (answer !== true || !stillHere()) return false;
    return (await store.set(account, true, client)) || false;
}

/** A display label and copy, with an optional verbatim diagnostic beside them. */
export function creditSourceFacts(row, credits) {
    const account = creditAccountFor(credits?.accounts, row);
    const facts = [];
    if (credits?.read === 'unsupported') facts.push(['Credit settings', 'This engine does not expose them.']);
    else if (credits?.read === 'failed') {
        const detail = credits.error?.detail;
        const copy = credits.error?.unreadable ? 'Last read failed: Unreadable list of credit settings.'
            : detail ? 'Last read failed: ' : 'Last read failed';
        facts.push(['Credit settings', copy, detail]);
    }
    if (account) facts.push(['Credit mode', '', [account.mode, account.reason].filter(Boolean).join(' · ')]);
    return facts;
}
