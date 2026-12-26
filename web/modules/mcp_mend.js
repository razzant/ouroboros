/** One saved MCP server asked for its tool list again, and what its line says meanwhile (docs/DESIGN.md "Settings"). Three
 *  buttons are this one act: Refresh beside the tools a server offers and Reconnect on its page and on its line of the list
 *  (mcp_settings.js), and Reconnect on Ouroboros's card (settings_home.js). Nothing is asked by itself or a second time. A
 *  place keeps its Reconnects of one visit in a Map by the server's id (`mends`): `{ asking }` with what the server waited
 *  for, then what `mendSaid` made of the answer and what the status read after it said of the server (`seen`, seenOf). */
import { jsonPost } from './api_client.js';
import { fmt } from './i18n.js';
import { writeHtml, writeText } from './kept_rows.js';
import { receiptBasis } from './mcp_receipts.js';
import { LIST_CHANGED, LIST_CHANGED_FACT, listChanged, listingOutcome, refreshOutcome, toolCountLabel } from './mcp_recovery.js';
import { errorWords, escapeHtmlAttr as escapeHtml } from './ui_primitives.js';

/** Ask, then read the status the words rest on. `list`: the revision of the saved list the server was drawn from, where the
 *  host names one (a list changed since refuses the question); `changed`: the server asked is not the saved one any more.
 *  The answer and a failed request stay apart: only an answer says something of the server. */
export async function askForTools(serverId, { list = '', read } = {}) {
    let answer, failure = null;
    try { answer = await jsonPost('/api/mcp/refresh', { server_id: serverId, ...(list ? { if_unchanged: { MCP_SERVERS: list } } : {}) }); }
    catch (error) { failure = error; }
    const changed = listChanged(failure) || answer?.code === 'MCP_REFRESH_STALE';
    await read?.(changed);
    return { answer, failure, changed };
}

/** What a place shows of one server: the revision of the saved list and what the status `row` says of it. The words of a
 *  press belong to this and to nothing read later that says something else. */
export const seenOf = (list, row, envelope, unsaved = false) => [list || '', receiptBasis(row, envelope, unsaved)];

/** Refresh's result line: its words, [text, tone, details], with the step they leave (`button`: the sign-in its page offers
 *  now), and their `fact`, the part that is true wherever it is read later. */
export function refreshSaid({ answer, failure }, { button = '' } = {}) {
    const { text, tone, details, next, kind } = listChanged(failure)
        ? { text: LIST_CHANGED_FACT, tone: 'warn', next: 'Check the current settings, then try again.' }
        : failure ? { text: 'Refresh failed.', tone: 'danger', details: String(failure.message || failure), next: '' }
            : refreshOutcome(answer, { button });
    return { words: [[text, kind === 'auth' && !button ? '' : next].filter(Boolean).join(' '), tone, details], fact: [text, tone, details] };
}

/** What came of a Reconnect: `answers` only where the server itself gave its list, then with the count that list returned;
 *  otherwise what did not happen: a list that failed again in the words of that cause (mcpMove), the rest in the words every
 *  listing uses. `details` is the raw text, for Details. */
export function mendSaid({ answer, failure }) {
    if (failure) return { answers: false, ...(listChanged(failure) ? { text: LIST_CHANGED, tone: 'warn' } : errorWords(failure)) };
    const { kind, text, tone, details, count } = listingOutcome(answer);
    const said = { listed: toolCountLabel(count), failed: 'its tools still could not be listed' }[kind] || text;
    return { answers: ['listed', 'partial', 'unpublished'].includes(kind), text: said, tone, details };
}

/** One press of Reconnect in one place: `line` is what stands there (mendLine), `ask` puts the question (askForTools),
 *  `paint` draws the place, at the press and at the answer, and `seen` says what it shows (seenOf). Of a list saved meanwhile
 *  the answer says nothing, unless that is what it says. A second press waits for the first. */
export async function reconnect(id, line, { mends, ask, paint, seen }) {
    if (line?.act !== 'reconnect' || mends.get(id)?.asking) return;
    const [list] = seen();
    mends.set(id, { asking: line });
    paint();
    const answer = await ask(), now = seen();
    if (answer.changed || now[0] === list) mends.set(id, { ...mendSaid(answer), seen: now }); else mends.delete(id);
    paint();
}

/** What a server's line says: what it waits for (`move`), with what this visit's Reconnect is doing about it or what came of
 *  it, unless that was its whole list (then something failed since, which the status says); that it answers again; or null,
 *  where its ordinary state stands. The status decides: a server that still waits is never said to answer, and the words of
 *  a press end with the first status that says something else of the server than the one read after it (`seen`, seenOf).
 *  `name` is for a place where the server's name does not already stand. Beside `unsaved` changes there is no Reconnect: it
 *  would ask the saved server, while a Save has every server asked again by itself. */
export function mendLine(move, mend, seen, { name = '', unsaved = false } = {}) {
    if (mend?.asking) return { ...mend.asking, why: 'asking again...', asking: true };
    if (unsaved && move?.act === 'reconnect') return { fact: move.fact, why: `${move.why} · save your changes first, then it is asked again` };
    const told = mend && String(mend.seen) === String(seen);
    if (move) return told && mend.tone !== 'ok' && move.act === 'reconnect' ? { ...move, why: mend.text, details: mend.details } : move;
    return told && mend.answers ? { said: fmt('{name} answers again', { name }), fact: 'Answers again', why: mend.text, details: mend.details, tone: mend.tone } : null;
}

/** The raw text behind one Details, as markup (ui_primitives.js rawDetails makes the element). */
export const detailsHtml = (raw) => `<details class="ui-disclosure"><summary>Details</summary><pre class="ui-result-details" data-i18n-skip>${escapeHtml(raw)}</pre></details>`;

/** The one button on a server's line of the list; '' where no single press mends it (its page then says how). */
export function mendButtonHtml(line) {
    const act = { reconnect: 'data-entry-mend', sign_in: 'data-entry-sign-in' }[line?.act];
    return act ? `<button type="button" class="btn btn-default btn-sm" ${act} aria-label="${escapeHtml(line.label)}"${line.asking ? ' aria-disabled="true"' : ''}>${line.button}</button>` : '';
}

/** The lead of a server's page, filled by paintServerLead; `retry` is the page's own way to read the status again. */
export const serverLeadHtml = (retry) => `<div class="settings-page-lead ui-action-row" data-mcp-lead><span data-mcp-state></span>`
    + `<button type="button" class="btn btn-default btn-sm" data-mcp-lead-act hidden></button>${retry}<span data-mcp-lead-raw hidden></span></div>`;

/** Its `text` and `tone`: the server's ordinary state, or its `line` with the one button that mends it, or `issue`, that nothing
 *  could be read, with Retry in the button's place. What has to be corrected is corrected on this page, so an Open is not
 *  offered; a sign-in waits while the page is `checking`. Painted in place: the button keeps the focus while the server is
 *  asked, and a reader hears what came of the press. */
export function paintServerLead(lead, { text, tone, line, issue = '', checking = false }) {
    const [words, button, raw] = ['[data-mcp-state]', '[data-mcp-lead-act]', '[data-mcp-lead-raw]'].map((part) => lead.querySelector(part));
    const marked = Boolean(line) || ['danger', 'warn'].includes(tone);
    if (line?.asking) words.setAttribute('role', 'status');
    writeText(words, text);
    words.classList.toggle('ui-status', marked);
    if (marked) words.dataset.tone = tone; else delete words.dataset.tone;
    if (!issue) {
        const set = (name, on, value = '') => (on ? button.setAttribute(name, value) : button.removeAttribute(name));
        writeText(button, line?.button || '');
        set('data-mcp-mend', line?.act === 'reconnect');
        set('data-mcp-sign-in-action', line?.act === 'sign_in', 'begin');
        set('aria-disabled', line?.asking, 'true');
    }
    button.hidden = Boolean(issue) || !['reconnect', 'sign_in'].includes(line?.act) || (line.act === 'sign_in' && checking);
    lead.querySelector('[data-mcp-status-retry]').hidden = !issue;
    writeHtml(raw, line?.details ? detailsHtml(line.details) : '');
    raw.hidden = !line?.details;
}
