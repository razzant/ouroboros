/** Add engine's "Run a test session · <agent>" (docs/DESIGN.md §6 "Claudexor engines"): one tiny read-only session on
 * the engine being added, through the ordinary remote start (its engine keeps a deadline; the owner's trust is said with
 * the request), then its answer or why there is none. It spends that account's quota; Connect opens once it answered.
 * POST /api/engine-connections/{name}/test-session (`gateway/engine_connections.test_session`). */
import { apiClient } from './api_client.js';
import { fmt, tx } from './i18n.js';
import { escapeHtmlAttr as esc } from './utils.js';

export const TEST_NOTE = "Uses that account's quota. Add engine opens once it has answered.";

/** A listed, enabled account is enough to offer a probe; the engine decides whether it can answer. */
export const testable = (rows = []) => rows.filter((row) => row?.enabled);

/** The button, the agent choice, the result and the quota note; '' when there is no enabled account. */
export function testSessionHtml(rows = [], chosen = '', action = 'Add engine') {
    const enabled = testable(rows);
    if (!enabled.length) return '';
    const pick = enabled.find((row) => row.harness === chosen) || enabled[0];
    const choice = enabled.length > 1 ? `<select class="ui-control" data-computer-test-harness aria-label="Agent for the test session">${
        enabled.map((row) => `<option value="${esc(row.harness)}"${row.harness === pick.harness ? ' selected' : ''}>${esc(row.label)}</option>`).join('')}</select>` : '';
    return `<div class="ui-action-row" data-computer-test>
        <button type="button" class="btn btn-primary" data-computer-test-run data-harness="${esc(pick.harness)}">Run a test session · ${esc(pick.label)}</button>
        ${choice}<span class="ui-result" data-computer-test-result role="status" aria-live="polite"></span></div>
        <p class="settings-card-note">${action === 'Add engine' ? TEST_NOTE : 'Uses that account\'s quota. Trust engine opens once it has answered.'}</p>`;
}

/** What became of the test's copy on that computer: removed once it ended there, else where it stays. */
export function hostCopyWords(outcome) {
    if (outcome?.host_copy === 'removed') return ` ${tx('Its copy there was removed.')}`;
    const path = outcome?.host_copy_path;
    return outcome?.host_copy === 'kept' ? ` ${fmt(`Its copy stays there${path ? ' at {path}' : ''}.`, { path })}` : '';
}

/** What the test said, for the result line: its answer, else why it has none, and what became of its copy there. The line
 *  quotes the agent or the engine, so it is shown as written (`authored`) and its own words are said here. */
export function testSessionWords(outcome) {
    if (!outcome) return { text: '', tone: 'muted' };
    if (outcome.ok) {
        return { text: fmt('Answered “{answer}” in {n} s.', { answer: String(outcome.answer || '').slice(0, 80),
            n: Math.round(Number(outcome.seconds) || 0) }) + hostCopyWords(outcome), tone: 'ok', authored: true };
    }
    return { text: String(outcome.message || outcome.code || tx('The test session did not answer.')) + hostCopyWords(outcome),
        tone: 'danger', authored: true };
}

/** Run it: the owner's trust goes with the request, bound to the store and SSH principal its check proved (`store`,
 *  `principal`), never saved by it. */
export async function runTestSession(name, harness, { store = '', principal = '', api = apiClient } = {}) {
    try {
        return await api.engineConnectionTestSession(name, harness, store, principal);
    } catch (error) {
        return { name, harness, ok: false, code: 'request_failed', message: fmt('Not confirmed: {error}', { error: error?.message || error }) };
    }
}
