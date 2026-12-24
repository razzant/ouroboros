/** The result lines of Extensions › MCP servers (mcp_settings.js): whose words a line holds and what of them still stands.
 *  `lines` belongs to one visit of a page, one entry per place. A place belongs to its newest press: an answer to an older
 *  one never comes back to it, not even as an earlier request. An answer's words stand while what they rest on is what the
 *  page shows; after that only its fact stays, without its advice. What the owner left in Sign-in options, its fold and a
 *  typed client ID, crosses a redraw here too. Nothing here sends a request. */
import { fmt } from './i18n.js';
import { setResult } from './ui_primitives.js';
import { returnAddressHtml } from './mcp_recovery.js';

/** A browser can still hold a provider link when the owner comes back. Drop retired entries on a settings read;
 *  a matching status read also ends a link whose pending attempt is gone. Keep the lock on a step in flight. */
export function retainSignIns(steps, servers, targetOf, saved, statusOf) {
    if (!steps.size) return;
    const current = new Map(servers.map(server => [targetOf(server), server]));
    for (const [target, step] of steps) {
        const server = current.get(target);
        if (!server || saved.get(server)?.read !== step.read) steps.delete(target);
        else if (statusOf && step.url) {
            const signIn = statusOf(server)?.sign_in;
            if (!signIn?.pending || step.id !== signIn.pending_id) step.url = '';
        }
    }
}

// The page still owns its results in a hidden tab; it paints them only when shown. Outside a section it is taken as shown.
export const listShown = (ctx, path) => typeof ctx?.onScreen !== 'function' || ctx.onScreen(path);
export const editorShown = (view) => Boolean(view?.host.isConnected && listShown(view.ctx, view.path));
export const routeOwns = (ctx, path) => ctx?.ownsRoute?.(path) ?? listShown(ctx, path);
export const editorOwns = (view) => Boolean(view?.host.isConnected && routeOwns(view.ctx, view.path));

let presses = 0;
/** One press, taken before its request leaves. `asked`: what it was made for, read back by the page's `rests` (readLine);
 *  null for words that stand by themselves. */
export const pressFor = (asked = null) => ({ press: ++presses, asked });

/** Which status facts a line of advice relies on. */
export function receiptBasis(row, envelope, dirty) {
    return JSON.stringify([row?.sign_in, row?.enabled, row?.code, row?.listed_at, row?.latest_attempt, row?.publication_error,
        row?.latest_call, row?.sign_in_supported, envelope?.enabled, envelope?.sdk_available, dirty]);
}

/** Test follows the form as pressed, including a typed draft, not just a saved address. Only a probe that uses
 *  hidden saved values needs to track which list revisions can still vouch for them. */
export function testPress(entry, draft, token) {
    const asked = { ...entry, target: '' };
    if (draft) asked.read = '';
    if (token) Object.assign(asked, { lists: new Set([token]), unconfirmed: new Set() });
    return pressFor(asked);
}

/** What a press says: its words [text, tone, details], and in `extra` its `fact` (the same shape, true wherever it is read)
 *  and its `basis` (what the words rest on: undefined while it is on its way, null for words the connection alone carries). */
export const receiptOf = (press, [text, tone, details], extra = {}) => ({ ...press, text, tone, details, ...extra });

/** Whether a press still owns its place: no newer one was made there, whether or not that one is answered. */
export const holdsLine = (lines, kind, { press }) => !(lines[kind]?.press > press);

export function takeLine(lines, kind, said) {
    if (holdsLine(lines, kind, said)) lines[kind] = said;
}

/** This window's own write took the saved list from one revision to the next and changed no value a press used: what was
 *  true of the first (`asked.lists`) is true of the next. */
export function followList(said, from, to, drafts, tested) {
    if (!from || !to) return;
    const asked = said?.asked;
    if (asked?.lists?.has(from)) {
        asked.lists.add(to);
        asked.unconfirmed.delete(to); // the read of this write can beat its acknowledgement
    } else if (asked === tested) observeTestList(asked, to); // the conditional write confirms its basis, not a later Test's
    // Only the switch changed, so sibling drafts of that exact revision keep their masked inputs too.
    for (const draft of drafts) if (draft?.token === from && !draft.submitted) draft.token = to;
}

/** Only a read for this Test can cast doubt on its hidden inputs. A failed retry cannot retract an observed change,
 *  and our own switch can account for its exact revision only, never another window's write. */
export function observeTestList(asked, token, afterEdit) {
    if (!asked?.lists || typeof token !== 'string') return;
    if (afterEdit && asked.edit === afterEdit) delete asked.edit;
    if (!asked.lists.has(token)) asked.unconfirmed.add(token);
}

/** Even a refused edit read the list, but its snapshot may fall on either side of Test. The revisions are opaque.
 *  Keep this evidence separate until a read begun after it answers. A conflict on the POST disputes only the
 *  revision it named: that revision was no longer current, but we do not know its replacement (null). */
export function editObservation(asked, token, { conflict = false } = {}) {
    if (!asked?.lists || typeof token !== 'string' || (conflict && !asked.lists.has(token))) return false;
    asked.edit = { token: conflict ? null : token };
    return true;
}

/** Only this edit's snapshot calls a finished Test earlier. A Test still on its way does its own read;
 *  no confirming read can take back a change already seen by the Test itself. */
export const editDoubts = said => Boolean(said?.attests && said.asked?.edit && !said.asked.unconfirmed.size
    && !said.asked.lists.has(said.asked.edit.token));

/** Nothing is said there any more; the order of its presses stays. */
export function hushLine(lines, kind) {
    if (lines[kind]) lines[kind] = { press: lines[kind].press };
}

// A fact said again under a connection it no longer describes: it may name a server or quote one, so its own words are said first.
const earlierWords = (text) => fmt('Earlier request: {text}', { text: { own: text } });

/** What a line says now, or null. `rests(said)`: whether the page still holds what the press was made for (`same`), and
 *  whether its words stand there (`stands`). Words once reduced to their fact stay so: old advice never returns. */
export function readLine(lines, kind, rests) {
    const said = lines[kind];
    if (!said?.text) return null;
    const { same, stands } = said.asked ? rests(said) : { same: true, stands: true };
    if (stands) return said;
    if (!said.fact) {
        hushLine(lines, kind);
        return null;
    }
    const [text, tone, details] = said.fact;
    const { press, asked, fact, at, open } = said;
    lines[kind] = same ? { press, asked, fact, at, open, basis: null, text, tone, details }
        : { press, asked: null, fact, open, text: earlierWords(text), tone: 'warn', details };
    return lines[kind];
}

const shown = new WeakMap();  // a line's node -> what it shows
/** Paint a line. The same words are not written again, so a selection in them stays; Details the owner opened stay open when
 *  a redraw makes the line anew. A line drawn where nothing is pressed (`data-mcp-quiet`) hides while it has no words. */
export function paintReceipt(node, said) {
    if (!node) return;
    // A revision seen before the switch receipt is provisional. Keep the Test, including its Details state,
    // while showing only the historical fact. A real change of target still retires the line in readLine.
    const earlier = Boolean(said?.attests && said.asked?.unconfirmed?.size) || editDoubts(said);
    const previous = shown.get(node);
    if (previous ? previous.said === said && previous.earlier === earlier : !said) return;
    shown.set(node, { said, earlier });
    setResult(node, earlier ? { text: earlierWords(said.fact[0]), tone: 'warn', details: said.fact[2] } : said || {});
    if (said || node.hasAttribute('data-mcp-quiet')) node.hidden = !said;
    const details = said?.details ? node.querySelector('details') : null;
    if (!details) return;
    details.open = Boolean(said.open);
    details.addEventListener('toggle', () => { said.open = details.open; });
}

/** On a replacement form (even an explanation without a form), use the visible line for each result. */
export function paintCardReceipts(card, { signIn, refresh, toggle, test }) {
    const complete = signIn?.at === 'complete' && Boolean(card.querySelector('[data-mcp-sign-in-result="complete"]'));
    for (const [selector, said] of [['[data-mcp-sign-in-result="begin"]', complete ? null : signIn],
        ['[data-mcp-sign-in-result="complete"]', complete ? signIn : null], ['[data-mcp-refresh-result]', refresh],
        ['[data-entry-result]', toggle], ['[data-mcp-message]', test]]) paintReceipt(card.querySelector(selector), said);
    const [register, address] = [card.querySelector('[data-mcp-sign-in-register]'), signIn?.register || ''];
    if (register && register.dataset.address !== address) {
        Object.assign(register, { innerHTML: address ? returnAddressHtml(address) : '', hidden: !address }).dataset.address = address;
    }
    // A refusal that names an address opens Sign-in options once; from then on the fold is the owner's, through reads and redraws.
    if (address && register && register.dataset.press !== String(signIn.press)) {
        register.dataset.press = String(signIn.press);
        const fold = register.closest('details');
        if (!signIn.folded) fold.setAttribute('open', '');
        fold.addEventListener('toggle', () => { signIn.folded = !fold.hasAttribute('open'); });
    }
    const slot = signIn?.fact && card.querySelector('[data-mcp-sign-in]');
    if (slot) slot.hidden = false;
}

// A redraw binds all actions to the current entry and slot. Only the public client ID crosses that redraw.
export function clientIdDraft(host) {
    const signIn = host.querySelector('[data-mcp-sign-in]');
    const input = signIn?.querySelector('[data-mcp-sign-in-client-id]');
    if (!input || signIn.querySelector('[data-mcp-sign-in-link]')) return null;
    const key = signIn.dataset.signInKey;
    const { value, selectionStart, selectionEnd, selectionDirection } = input;
    const open = input.closest('details').open;
    const focused = host.ownerDocument?.activeElement === input;
    return () => {
        const current = host.querySelector('[data-mcp-sign-in]');
        const field = current?.querySelector('[data-mcp-sign-in-client-id]');
        if (!field || current.dataset.signInKey !== key) return;
        field.value = value || '';
        field.closest('details').open = open;
        if (!focused || !open) return;
        field.focus({ preventScroll: true });
        if (typeof selectionStart === 'number') field.setSelectionRange(selectionStart, selectionEnd, selectionDirection);
    };
}
