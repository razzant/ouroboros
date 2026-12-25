/**
 * What a token on the subagent map says (docs/DESIGN.md §5 "The subagent map"), read from the member's own record: its
 * chip's state mark and word, its executor and the model its card names (`requested …` while only the request
 * does), its settled spend; and the states a team's count says. task_map.js draws the tokens.
 */
import { lineModelFact, liveCardModel } from './chat_activity.js';
import { compactModel, harnessPresentation, markedModel, modelWords } from './harness_presentation.js';
import { statusMarkHtml } from './status_mark.js';
import { fmt, tr } from './i18n.js';
import { escapeHtmlAttr, escapeHtmlText } from './utils.js';

const GENERIC = /^(root|subagent)$/i;
const UNKNOWN_MARK = '<svg class="task-map-mark" viewBox="0 0 16 16" aria-hidden="true" focusable="false"><circle cx="8" cy="8" r="5.2" fill="none" stroke="currentColor" stroke-width="1.7" stroke-dasharray="2.4 2.3"></circle></svg>';
const RING = '<svg class="task-map-ring" viewBox="0 0 32 32" aria-hidden="true" focusable="false"><circle cx="16" cy="16" r="15.25"></circle></svg>';

/** What the map shows of one record, from its own parts and facts. `agentModel(record)` is the model the card's own line
 *  reads (chat.js renderLiveCardMeta), so a token and its card never name different models; the line's sentence for an
 *  unobserved execution is no model, and a session's coordinator is not its executor: before its executor reports, a
 *  session child shows the harness and the model its delegation requested. A root names its own model: the route its
 *  card's fact names (card_model.js), the acting one after a fallback and in the card's own word for it, then once that
 *  fact is gone what its own record says; an executor session its run started is its tool, never its model, whatever
 *  chip that session brings to its line. A member is named as its card's
 *  head names it, a twin's short id included (chat.js childTitle). */
export function factsOf(record, agentModel = (r) => r?.agentModel || '', rootName = '') {
    const phase = record?.phaseEl;
    const mark = phase?.querySelector?.(':scope > .status-mark');
    const view = !phase || phase.hidden || !mark || mark.hidden ? { shape: 'none', hue: 'ink' }
        : { shape: mark.dataset.shape || 'none', hue: mark.dataset.hue || 'ink' };
    const word = phase && !phase.hidden ? phase.textContent.trim() : '';
    // A Pause still ending its work: the chip's typed transition (task_phase_chip.js), never its word; its typed phase
    // tells a plain Done from Done with warnings (`warn`), which share their mark.
    const pausing = Boolean(phase && !phase.hidden && phase.dataset?.transition === 'pausing');
    const typed = phase && !phase.hidden ? String(phase.dataset?.phase || '') : '';
    // What the chip says after its word to a screen reader (the owner's move, a second fact: task_phase_chip.js), so a
    // token and its Team row are heard as the card's chip is.
    const said = phase && !phase.hidden ? String(phase.getAttribute('aria-label') || '') : '';
    const at = word ? said.indexOf(word) : -1;
    const heard = at >= 0 ? word + said.slice(at + word.length) : word;
    let model = null;
    try { model = liveCardModel(record, agentModel(record) || ''); } catch { model = null; }
    // A session's chip and request are only a session child's (a root's frames may carry the ones of a session it ran).
    const root = !record?.isSubagent, chip = root ? null : model?.chip || null, asked = root ? null : record?.requestedExecutor;
    const stated = root ? record?.cardModel?.view?.said : null, acting = stated?.said;
    let fact = model?.line || { model: '' }, presentation = null, harnessWords = '';
    if (acting?.short) {
        const own = acting.lane === 'subscription' || acting.lane === 'remote';
        presentation = harnessPresentation(own ? acting.harness : '', { label: acting.sourceLabel, channel: own ? '' : 'api' });
        // The card's full id where its short name would read as another route the card names.
        fact = { model: String(stated.parts?.[1] || '').endsWith(acting.id) ? acting.id : acting.short };
    } else if (chip) presentation = harnessPresentation(chip.harness);
    else if (asked?.kind === 'agent_session' && asked.harness) {
        presentation = harnessPresentation(asked.harness);
        harnessWords = fmt('requested {harness}', { harness: presentation.label });
        const m = compactModel(asked.model || '');
        fact = m ? lineModelFact({ model: m, requested: true }) : { model: '' };
    } else {
        if (model?.execution && !model.execution.observed) {
            const m = compactModel(record.modelExecution?.requested_model || '', record.modelExecution?.requested_use_local);
            fact = m ? lineModelFact({ model: m, requested: true }) : { model: '' };
        } else if (model?.chip) fact = lineModelFact({ model: model.execution?.model || model.coordinator || '' });  // a root's own
        if (fact.model) presentation = harnessPresentation('', { channel: 'api' });
    }
    const cost = record?.costMeta;
    const spend = cost?.final && /^<?\$/.test(String(cost.meta?.[0] || '')) ? String(cost.meta[0]) : '';
    const role = String(record?.subagentRole || '').trim();
    const title = String(record?.titleEl?.textContent || '').trim();
    const name = rootName || (record?.isSubagent ? title || role : role && !GENERIC.test(role) ? role : title)
        || String(record?.groupId || '');
    const basis = !fact.model ? 'unknown' : fact.requested ? 'requested' : 'known';
    const live = record?.root?.dataset?.finished !== '1';
    // The model's words: the card line's own (harness_presentation.modelWords), with its settled spend; what a fork row
    // says beside its executor's mark (markedModel), a request as one (`req. …`) and no spend (the root's Details say it).
    const told = !fact.model
        ? live ? tr('task.map.model_unconfirmed', 'model not confirmed yet') : tr('task.map.model_unrecorded', 'model not recorded')
        : fact.requested ? modelWords({ model: fact.model, requested: true }) : spend ? `${fact.model} · ${spend}` : fact.model;
    const brief = fact.model ? markedModel(fact.model, presentation?.label || '') : '';
    const named = !brief ? '' : fact.requested ? fmt('req. {model}', { model: brief }) : brief;
    const who = harnessWords || presentation?.label || '';
    return {
        name, title, live, view, pausing, phase: typed, word, heard, basis, presentation, spend, modelWords: told, model: named,
        harnessName: presentation?.label || '', harnessWords: who,
        sig: [view.shape, view.hue, pausing ? 1 : 0, heard, basis, presentation?.id || '', who, told, name, title, live ? 1 : 0].join('|'),
    };
}

/** A row's line under its name, its parts (a state, an executor, a model) each kept whole on a line while it fits, so an
 *  identifier breaks inside only where it alone is wider than the row. */
export const metaHtml = (parts) => (parts.length
    ? `<span class="task-map-meta">${parts.map((p) => `<span>${escapeHtmlText(p)}</span>`).join(' · ')}</span>` : '');

/** The states a team's marks say, in order of urgency, each with the mark the counts draw. A still mark is queued work or
 *  a wait that ends by itself (DESIGN "Status marks": access, rejoining, a sleep, a hold): its count says what is true of
 *  all of them. A Pause still ending its work moves as work does and is counted as pausing (its chip's typed fact). */
const STATES = [
    ['owner', { shape: 'dot', hue: 'owner' }, '{n} waiting for you'], ['working', { shape: 'moving', hue: 'ink' }, '{n} working'],
    ['pausing', { shape: 'moving', hue: 'ink' }, '{n} pausing'],
    ['waiting', { shape: 'still', hue: 'ink' }, '{n} waiting'], ['paused', { shape: 'pause', hue: 'ink' }, '{n} paused'],
    ['unconfirmed', { shape: 'ring', hue: 'ink' }, '{n} unconfirmed'], ['failed', { shape: 'dot', hue: 'failed' }, '{n} failed'],
    ['done', { shape: 'dot', hue: 'ok' }, '{n} done'], ['stopped', { shape: 'dot', hue: 'neutral' }, '{n} stopped'],
];
export function stateOf(view, pausing = false) {
    if (view.hue === 'owner') return 'owner';
    if (view.shape === 'dot') return { ok: 'done', failed: 'failed', neutral: 'stopped' }[view.hue] || '';
    if (pausing && view.shape === 'moving') return 'pausing';
    return { moving: 'working', still: 'waiting', pause: 'paused', ring: 'unconfirmed' }[view.shape] || '';
}
export function teamCounts(members) {
    const tally = new Map();
    for (const n of members) { const s = stateOf(n.view, n.pausing); if (s) tally.set(s, (tally.get(s) || 0) + 1); }
    return STATES.filter(([k]) => tally.has(k)).map(([key, view, words]) => ({ key, view, n: tally.get(key), words: fmt(words, { n: tally.get(key) }) }));
}

/** A row of a team's list says what its token says: the state (`heard`: as its chip says it to a screen reader, the
 *  owner's move included), the executor (its logo is decorative) and the model, whole, and how many it leads in `T`. */
export function memberLine(n, T, heard = false) {
    const kids = T.kids(n.id).length;
    return [heard ? n.heard : n.word, n.harnessWords, n.modelWords, kids ? fmt(kids === 1 ? '{n} subagent' : '{n} subagents', { n: kids }) : '']
        .filter(Boolean).join(' · ');
}

/** A token: its executor's mark, the ring of a model not confirmed, and at its corner its card's own status mark
 *  (status_mark.js, drawn by the ui.css recipe) on a socket of the map's ground; a member at rest shows none, nor does
 *  the fork's centre (`badge` false), whose state its card says. `data-key` is its member's, so a gesture's token
 *  travels from where the same member stood. */
export function tokenHtml(n, badge = true) {
    const p = n.presentation;
    const mark = p ? `<svg class="task-map-mark" viewBox="${escapeHtmlAttr(p.viewBox)}" aria-hidden="true" focusable="false"><path d="${escapeHtmlAttr(p.path)}"></path></svg>` : UNKNOWN_MARK;
    const state = !badge || n.view.shape === 'none' ? '' : `<span class="task-map-badge">${statusMarkHtml('', n.view)}</span>`;
    return `<span class="task-map-token" data-key="${escapeHtmlAttr(n.id)}" data-model="${n.basis}">${mark}${RING}${state}</span>`;
}
