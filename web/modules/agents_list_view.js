// Pure projection, markup, and minimal in-place patching for the Settings › Agents list view, with the
// one choice it holds, who reviews (createReviewersChoice), and the stored roster: what a write goes into
// (storedRoster), what it says (rosterResult), what its press holds until it is answered (createRosterPresses) and where the
// reader stands across a redraw (focusSnapshot).
// One projection drives both full list markup and discovery-only patching so the cached HTML
// never claims untouched chrome changed, surviving controls/disclosures keep their elements and
// focus, filtered rows stay in roster order, and inactive zero-count filter chips stay omitted
// (Reviewers stays while there are agents: the first one is chosen there).

import { agentFastStatus, agentRateRow, comparisonRow } from './agent_computer_field.js';
import { observeLayout } from './capsule.js';
import { harnessIdentityMarkup, identityPartsHtml, META_PART_SEPARATOR } from './harness_presentation.js';
import { fmt, tx } from './i18n.js';
import { madeOf } from './i18n_phrases.js';
import { DEFAULT_API_PROVIDER, ROUTE_KIND_AGENT_SESSION, connectionParts, isModelContextSelector, routeModelFields, splitSessionTarget, subagentHandle } from './route_editor_primitives.js';
import { outcomeLine, setButtonBusy } from './settings_controls.js';
import { isRestoringFocus, restoreFocusWithoutReveal } from './scroll_fade.js';
import { modelTariffText, rowIdentity, rowStatus } from './subagent_status_primitives.js';
import { noticesBelow } from './toast.js';
import { revealNewRow } from './ui_helpers.js';
import { setResult } from './ui_primitives.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { doorNameHtml, doorSignHtml } from './page_icons.js';

/** An agent's name where rows carry no number: its model in short, then the facets its handle spells (effort, access, pin). */
export function agentName(row, state = {}) {
    const target = String(row?.route?.target_id || '').trim();
    const model = String(routeModelFields(row?.route || {}, state.modelSources).model || '').trim();
    const { harness, model: named } = splitSessionTarget(target);  // a window is part of the name: `<model>/1m`
    const window = row?.route?.kind === ROUTE_KIND_AGENT_SESSION && isModelContextSelector(harness, named) ? `/${named.trim().split('/')[1]}` : '';
    const short = model.slice(model.lastIndexOf('/') + 1) + window || (row?.route?.kind === ROUTE_KIND_AGENT_SESSION ? target : '');
    if (!short) return 'New agent';
    const seat = comparisonRow(row, state.computers), fast = agentFastStatus(seat, state);
    const suffix = fast === 'saved' ? tx('saved') : ['held', 'unbound', 'stale'].includes(fast) ? tx('inactive') : '';
    return short + subagentHandle(seat, state.processingPreference).slice(target.length) + (suffix ? ` · ${suffix}` : '');
}

export const FILTERS = [
    ['all', 'All'],
    ['reviewers', 'Reviewers'],
    ['off', 'Off'],
    ['unavailable', 'Unavailable'],
];

export function inFilter(row, state, key) {
    if (key === 'all') return true;
    if (key === 'reviewers') return row.review_eligible === true;
    if (key === 'off') return row.enabled === false;
    return rowStatus(row, state).tone === 'warn';
}

const chip = (text, tone = 'neutral') =>
    `<span class="ui-chip settings-chip agent-chip" data-tone="${tone}">${escapeHtml(text)}</span>`;

// An on/off that writes at once is the shared switch; one that is a field of a form with its own Save is a checkbox.
export function toggleHtml(field, label, checked, live, recheckId = '', described = '') {
    const attrs = `type="checkbox" data-subagent-field="${field}"${recheckId ? ` data-recheck-mark="${escapeHtml(recheckId)}"` : ''} aria-label="${escapeHtml(label)}"${described ? ` aria-describedby="${described}"` : ''}${checked ? ' checked' : ''}`;
    return live ? `<label class="ui-switch"><input ${attrs} role="switch" aria-checked="${checked}"${field === 'enabled' ? ' data-entry-switch' : ''}><span class="ui-switch-track" aria-hidden="true"><span class="ui-switch-thumb"></span></span></label>`
        : `<input class="ui-checkbox" ${attrs}>`;
}

/**
 * A list head's published rate (docs/DESIGN.md §6): an OpenRouter key's full figures or `free`,
 * from that key's own catalog while the key is still configured and its last read succeeded (a
 * failed one keeps the old rows for the chooser, never as the price now); nothing for a condition,
 * an unknown price, another tier or a row that pays no per-token rate. Never the measured Review
 * cost, which is the agent page's. The list head shows it in place.
 */
export function listRate(row, state) {
    const { provider } = routeModelFields(row?.route || {});
    const catalog = state.rowCatalog?.(row);
    if (connectionParts(provider).kind !== DEFAULT_API_PROVIDER
        || !(state.providers || []).some((entry) => entry.id === provider)
        || catalog?.read_state !== 'ok') return '';
    return modelTariffText(agentRateRow(row, state), catalog, state.processingPreference, { rate: true });
}

/**
 * A list head's facts a read can change: its name and its marks, the mark of its source, and the
 * identity line with the rate. The list draws them and patches them from here, so the two never
 * disagree. The door's sign follows the name, before its chips: the head's switch alone ends the row.
 * Where no switch stands (the reviewers, at rest and while they are chosen) the name carries no sign, an
 * agent that is off says Off, and the Reviewer mark, which that view is about, is not repeated; spaces part
 * them, since the title there also names the agent's check.
 */
export function listHeadFacts(row, state, name, view = 'agents') {
    const identity = rowIdentity(row, state);
    const rate = listRate(row, state);
    const status = rowStatus(row, state);
    const rateHtml = rate
        ? `<span class="harness-identity-sep" data-i18n-skip>${escapeHtml(META_PART_SEPARATOR)}</span>`
            + `<span data-subagent-rate data-i18n-fmt="model price">${escapeHtml(rate)}</span>`
        : '';
    const warning = status.tone === 'warn' ? chip(status.label, 'warn') : '';
    return {
        name,
        title: view === 'agents'
            ? `<span>${doorNameHtml(name)}</span>${row.review_eligible === true ? chip('Reviewer') : ''}${warning}`
            : [`<span data-i18n-authored>${escapeHtml(name)}</span>`, row.enabled === false ? chip('Off') : '', warning].filter(Boolean).join(' '),
        mark: harnessIdentityMarkup(identity.harnessId, {
            label: identity.label,
            channel: identity.channel,
            className: 'available-subagent-route-identity',
        }),
        line: `${identityPartsHtml(identity.parts)}${rateHtml}`,
    };
}

export function renderListFactsHtml({ readProblem = '', diagnostics = '' } = {}) {
    return `<div class="available-subagents-source" data-subagents-read-problem ${readProblem ? '' : 'hidden'}>${escapeHtml(readProblem)}</div>
            <div data-subagents-diagnostics class="available-subagents-diagnostics" data-i18n-authored ${diagnostics ? '' : 'hidden'}>${escapeHtml(diagnostics)}</div>`;
}

/**
 * A sentence that numbers setup's cards ("Subagents 2 and 3 are copies …"), said with the agents' own names
 * (`nameOf(number)`; setup keeps its numbers). The names, what the sentence quotes and its other numbers are values of
 * one template, so the translation memory is asked for the sentence and never for a name. A sentence that names no card
 * and quotes nothing comes back as it is, and so does a phrase already said.
 */
export function namedSentence(text, nameOf = null) {
    if (madeOf(text)) return text;
    const values = {};
    const slot = (kind, value) => {
        const key = `${kind}${Object.keys(values).length + 1}`;
        values[key] = value;
        return `{${key}}`;
    };
    const template = String(text || '').replace(/Subagents? (\d+(?:(?:, | and )\d+)*)|“([^”]*)”|\d+/g, (part, cards, quoted) => {
        if (quoted !== undefined) return `“${slot('quoted', quoted)}”`;
        if (!cards) return slot('n', part);
        return nameOf ? cards.replace(/\d+/g, (card) => slot('agent', nameOf(Number(card)))) : part.replace(/\d+/g, (card) => slot('n', card));
    });
    return /\{(?:agent|quoted)/.test(template) ? fmt(template, values) : String(text || '');
}

export function renderListAboveHtml(above = {}) {
    return `<div class="available-subagents-source" data-review-pool-stays ${above.stays ? '' : 'hidden'}>${escapeHtml(above.stays || '')}</div>
            <div class="available-subagents-diagnostics" data-review-pool-note ${above.note ? '' : 'hidden'}>${escapeHtml(above.note || '')}</div>
            <details class="model-role-details ui-disclosure" data-review-pool-history ${above.history ? '' : 'hidden'}><summary>Reviewer origin</summary>
                <div class="available-subagents-source" data-review-pool-history-text>${escapeHtml(above.history || '')}</div></details>
            ${renderListFactsHtml(above)}`;
}

// Lines a row edit can toggle (the empty pool, the validation summary) sit below the rows:
// a conditional line never moves the control that caused it (docs/DESIGN.md §6).
export function renderListBelowHtml(below = {}) {
    return `<div class="available-subagents-review-empty" data-review-pool-empty data-tone="warn" ${below.empty ? '' : 'hidden'}>
                <span data-review-pool-empty-text>${escapeHtml(below.empty || '')}</span>
                <label class="local-toggle ui-field-inline" data-review-pool-confirm ${below.confirm ? '' : 'hidden'}><input class="ui-checkbox" type="checkbox" data-review-pool-allow-empty ${below.allowEmpty ? 'checked' : ''}> Save without reviewers</label>
            </div>
            <div class="available-subagents-review-copies" data-review-pool-copies data-tone="warn" ${below.copies ? '' : 'hidden'}>
                <span data-review-pool-copies-text>${escapeHtml(below.copies || '')}</span>
                <button type="button" class="btn btn-default" data-review-pool-keep-one${below.keepOne === false ? ' hidden' : ''}>Keep one per model</button>
            </div>
            <div data-subagents-validation class="available-subagents-diagnostics" data-tone="error" ${below.validation ? '' : 'hidden'}>${escapeHtml(below.validation || '')}</div>`;
}

// A filter's words are its label and its count is the shared small mark beside them (ui.css .filter-chip-label,
// .filter-count): under forced colours only the words of the chosen one are underlined. A count not known (the roster
// was not read) is an empty mark, which takes no room; the space between them is outside both.
const filterChipWords = (filter) => `<span class="filter-chip-label">${escapeHtml(filter.label)}</span> `
    + `<span class="filter-count">${filter.count === null ? '' : escapeHtml(String(filter.count))}</span>`;
function filterChipHtml(filter) {
    return `<button type="button" class="filter-chip${filter.active ? ' active' : ''}" data-agents-filter="${escapeHtml(filter.key)}" aria-pressed="${filter.active}">${filterChipWords(filter)}</button>`;
}

// A head opens its agent's page and ends in its switch; a reviewer's, whose view has no switch, ends in the door's sign.
// While who reviews is chosen it is the label of its check instead: a press anywhere on it presses the check once and
// opens nothing. The check is named by the agent and described by its source and what it is for, which tell two agents
// of one model apart.
function listHeadHtml(item) {
    const { facts, use, view } = item;
    const choice = view === 'choice';
    const attrs = `class="ui-row settings-head" data-subagent-row="${escapeHtml(item.key)}" data-entry-id="${escapeHtml(item.id)}"`;
    const glyph = `<span class="settings-head-glyph" aria-hidden="true" data-i18n-skip>${facts.mark}</span>`;
    const named = `agents-choice-${escapeHtml(item.key)}`;
    const id = (part) => (choice ? ` id="${named}${part}"` : '');
    const words = `<span class="ui-row-title"${id('')}>${facts.title}</span>
                <span class="ui-row-meta" data-subagent-identity${id('-source')}>${facts.line}</span>
                ${use ? `<span class="ui-row-meta agents-head-use" data-i18n-authored${id('-use')}>${escapeHtml(use)}</span>` : ''}`;
    if (choice) {
        return `<label ${attrs}>${glyph}
            <span class="settings-head-open">${words}</span>
            <span class="ui-row-actions"><input class="ui-checkbox" type="checkbox" data-subagent-field="reviews" aria-labelledby="${named}" aria-describedby="${named}-source${use ? ` ${named}-use` : ''}"${item.chosen ? ' checked' : ''}${item.held ? ' disabled' : ''}></span></label>`;
    }
    return `<div ${attrs}>${glyph}
            <button type="button" class="settings-head-open ui-hit-area" data-subagent-field="open">
                ${words}
            </button>
            <div class="ui-row-actions">${view === 'reviewers' ? doorSignHtml() : toggleHtml('enabled', fmt('Available: {name}', { name: facts.name }), item.enabled, true)}</div></div>`;
}

// The owner's setting, said once over the reviewers: the mark and the agent's own switch are two facts, and a review asks
// the agents that have both. The count says how many have both, never that each will answer: whether one can (its
// credentials in this install) is the pool's note. Where none has both, this line is the view's one warning that the main
// model reviews alone. A list that is only suggested (`proposed`: nothing is saved) has nobody reviewing yet: its marks
// are what Save starts.
function reviewersNow(items, proposed) {
    const marked = items.filter((row) => row.review_eligible === true);
    const off = marked.filter((row) => row.enabled === false).length;
    const active = marked.length - off;
    if (!marked.length) return fmt('No agent reviews now, so the main model reviews alone: one model, no second opinion');
    if (proposed) return fmt('{n} suggested, not saved yet: until then the main model reviews alone', { n: marked.length });
    const skipped = active ? (off === 1 ? '{n} is Off, so reviews skip it' : '{n} are Off, so reviews skip them')
        : off === 1 ? '{n} is Off, so the main model reviews alone: one model, no second opinion'
            : '{n} are Off, so the main model reviews alone: one model, no second opinion';
    return [fmt('{active} of {n} enabled for review', { active, n: marked.length }),
        off ? fmt(skipped, { n: off }) : ''].filter(Boolean).join(META_PART_SEPARATOR);
}

/**
 * One canonical desired projection of the Settings › Agents list view. Its `view` is `choice` while who
 * reviews is chosen (every agent: those that stand on top, then from `restKey` the others), `reviewers`
 * at rest in that filter, `agents` in any other.
 */
export function projectAgentsList(state, {
    readProblem = '', diagnostics = [], pool = {}, errors = [], atLimit = false,
    said = (text) => text, unloadedHtml = '',
} = {}) {
    const items = state.setting?.items || [];
    const loaded = Boolean(state.loaded);
    const choice = loaded && state.choice?.open ? state.choice : null;
    const view = choice ? 'choice' : state.filter === 'reviewers' ? 'reviewers' : 'agents';
    // A roster not read (or not readable) has no known size: its counts and title say none, never 0.
    const filters = FILTERS
        .map(([key, label]) => ({
            key,
            label,
            count: loaded ? items.filter((row) => inFilter(row, state, key)).length : null,
            active: key === state.filter,
        }))
        .filter((f) => f.key === 'all' || f.active || f.count > 0 || (f.key === 'reviewers' && loaded && items.length > 0));
    // An agent is named and judged where the view puts it to work: over who reviews by its review seat, else where a task
    // starts it (the filters count by that too).
    const seat = (row) => (view === 'agents' ? row : comparisonRow(row, state.computers, { review: true }));
    const onTop = (row) => choice.first.has(row.subagent_id);
    const shown = !loaded ? [] : choice ? [...items.filter(onTop), ...items.filter((row) => !onTop(row))]
        : items.filter((row) => inFilter(row, state, state.filter));
    const rows = shown.map((row) => ({
        view,
        key: row._uiKey || row.subagent_id,
        id: row.subagent_id,
        enabled: row.enabled !== false,
        chosen: choice ? isChosen(row, choice) : null,
        held: Boolean(choice?.saving),  // a check is not pressed while what it chose is on its way
        use: String(row.recommended_use || '').trim(),
        facts: listHeadFacts(seat(row), state, agentName(seat(row), state), view),
    }));
    const restAt = choice ? shown.findIndex((row) => !onTop(row)) : -1;
    return {
        loaded,
        view,
        title: loaded ? `${items.length} agent${items.length === 1 ? '' : 's'}` : 'Agents',
        addHeld: Boolean(atLimit),
        automatic: state.source === 'undecided' || state.automatic === true,
        filters: choice ? [] : filters,
        reviewers: choice ? fmt('{n} chosen', { n: rows.filter((item) => item.chosen).length })
            : loaded && items.length && view === 'reviewers' ? reviewersNow(items, state.proposed) : '',
        // The main model reviews alone: at rest that line is then the warning (below), in the choice's bar one of its own is.
        alone: choice ? !rows.some((item) => item.chosen && item.enabled) : view === 'reviewers' && (Boolean(pool.empty) || Boolean(state.proposed)),
        saving: Boolean(choice?.saving),  // a bar drawn while its Save is on its way draws it so
        restKey: restAt > 0 ? rows[restAt].key : '',
        rows,
        emptyText: !items.length ? 'No agents yet, so the main model is the one agent. Add one to choose others.'
            : view === 'reviewers' ? '' : 'No agent here.',  // the reviewers' line already says that nobody reviews
        unloadedHtml,
        above: {
            stays: pool.stays || '',
            note: pool.note || '',
            history: pool.history || '',
            readProblem: readProblem || '',
            diagnostics: diagnostics.join(' · '),
        },
        below: {
            // Who reviews is said once in its own view: by the reviewers' line over what is saved, by the choice's bar
            // over what Save would leave, never also by the saved list's warning under the rows.
            empty: view === 'agents' ? pool.empty || '' : '',
            confirm: Boolean(pool.confirm),
            allowEmpty: Boolean(state.allowEmptyReviewPool),
            copies: pool.copies ? said(pool.copies, seat) : '',
            keepOne: pool.keepOne !== false,
            validation: said(errors[0] || ''),
        },
    };
}

// A result stands by what wrote it. The choice's own Save has its slot (`reviewers`): in the bar while the choice is open,
// by Edit reviewers once that Save has closed it. Any other write of the list (`entry`) speaks in the card's head or, where
// who reviews stands over the rows, under them.
const resultHtml = (slot) => `<span class="ui-result settings-row-result" data-${slot}-result role="status" aria-live="polite"></span>`;

// What stands over the rows: the filters, and under them in Reviewers who reviews now with the action that changes it;
// while that is chosen, the bar of the choice in their place. The bar always holds both of its words, the count and the
// warning, and shows one (`data-alone`): a check changes what it says, never its height (settings.css).
function listTopHtml(projection) {
    const said = (attrs) => `<span class="agents-reviewers-said" data-reviewers-said data-i18n-fmt=""${attrs}>${escapeHtml(projection.reviewers)}</span>`;
    if (projection.view === 'choice') {
        const held = projection.saving ? ' disabled' : '';
        return `<div class="agents-choice" role="group" aria-label="Choose who reviews"${projection.alone ? ' data-alone' : ''}>
                    <span class="agents-choice-title">Choose who reviews</span>
                    <div class="ui-section-actions"><button type="button" class="btn btn-default btn-sm" data-subagent-field="reviewers-cancel"${held}>Cancel</button>
                        <button type="button" class="btn btn-save btn-sm" data-subagent-field="reviewers-save"${held}${held && ' aria-busy="true"'}>Save</button></div>
                    ${resultHtml('reviewers')}
                    <span class="agents-choice-said" aria-live="polite">${said('')}<span class="ui-status" data-tone="warn">None is on: the main model will review alone</span></span></div>`;
    }
    const filters = `<div class="agents-filters">${projection.filters.map(filterChipHtml).join('')}</div>`;
    if (!projection.reviewers) return filters;
    return `${filters}
                <div class="agents-reviewers" data-reviewers>${said(projection.alone ? ' data-tone="warn"' : '')}<button type="button" class="btn btn-default btn-sm" data-subagent-field="reviewers-edit">Edit reviewers</button>${resultHtml('reviewers')}</div>`;
}

const emptyHtml = (text) => (text ? `<p class="available-subagents-empty">${escapeHtml(text)}</p>` : '');

export function renderAgentsListHtml(projection) {
    const choice = projection.view === 'choice', inHead = projection.view === 'agents';
    const rest = '<p class="agents-choice-rest">Other agents</p>';
    const heads = projection.rows.map((item) => `${item.key === projection.restKey ? rest : ''}${listHeadHtml(item)}`).join('');
    return `<section class="ui-card settings-card">
                <div class="settings-card-head"><h3 class="settings-card-title agents-card-title">${escapeHtml(projection.title)}</h3>
                    ${inHead ? resultHtml('entry') : ''}
                    <div class="ui-section-actions"><span class="ui-hint-host" data-full-hint><button type="button" class="btn btn-default btn-sm" data-subagent-add ${projection.loaded ? '' : 'disabled'}${projection.addHeld ? ' aria-disabled="true"' : ''}>Add agent</button></span></div></div>
                ${listTopHtml(projection)}
                ${projection.automatic ? '<p class="available-subagents-source" data-agents-automatic>Automatic: this list follows your Main model and accounts. Your first change here saves it as yours.</p>' : ''}
                ${renderListAboveHtml(projection.above)}
                <div class="settings-rows"${choice ? ' role="group" aria-label="Agents to choose from"' : ''}>${!projection.loaded ? projection.unloadedHtml : heads || emptyHtml(projection.emptyText)}</div>
                ${renderListBelowHtml(projection.below)}
                ${inHead ? '' : resultHtml('entry')}
                <p class="available-subagents-source">A change applies to new tasks: a task that is already running keeps the reviewers it started with.</p>
            </section>`;
}

/**
 * Patch every discovery-mutable region of the mounted Settings › Agents list in place, or return
 * false so the caller falls back to a full paint whenever unpatched structure or chrome changed.
 * Unpatched structure is compared against the previous painted canonical projection (never
 * i18n-translated DOM text or live input properties), and surviving elements keep translated
 * text when their canonical source field did not change.
 */
export function patchAgentsList(container, projection, {
    previous = null, doc, onSelectFilter, bindNewRows,
} = {}) {
    if (!projection.loaded || !previous?.loaded || previous.view !== projection.view) return false;
    const choice = projection.view === 'choice';
    const filterRow = container.querySelector('.agents-filters');
    const list = container.querySelector('.settings-rows');
    const addBtn = container.querySelector('[data-subagent-add]');
    if ((!filterRow && !choice) || !list || !addBtn || addBtn.disabled) return false;
    // While who reviews is chosen every agent has its place: one that came or went draws the list again.
    const places = ({ rows, restKey }) => JSON.stringify([restKey, rows.map((item) => item.key)]);
    if (choice && places(previous) !== places(projection)) return false;
    if (previous.title !== projection.title) return false;
    if (previous.addHeld !== projection.addHeld) return false;
    if (previous.automatic !== projection.automatic) return false;
    if (!choice && previous.alone !== projection.alone) return false;
    if (previous.below.allowEmpty !== projection.below.allowEmpty) return false;

    const prevRows = new Map(previous.rows.map((item) => [item.key, item]));
    const existingRows = new Map([...list.children]
        .filter((node) => node.dataset?.subagentRow)
        .map((node) => [node.dataset.subagentRow, node]));
    for (const item of projection.rows) {
        if (!existingRows.has(item.key)) continue;
        const prev = prevRows.get(item.key);
        if (!prev || prev.id !== item.id || prev.use !== item.use || prev.enabled !== item.enabled) {
            return false;
        }
    }

    // Reconcile filter chips in canonical order: omit inactive zero-count chips, preserve survivors.
    const prevFilters = new Map(previous.filters.map((filter) => [filter.key, filter]));
    const wantedFilters = new Set(projection.filters.map((f) => f.key));
    for (const child of [...(filterRow?.children || [])]) {
        if (!wantedFilters.has(child.dataset?.agentsFilter)) child.remove();
    }
    let filterCursor = filterRow?.firstElementChild;
    for (const filter of projection.filters) {
        let btn = filterRow.querySelector(`[data-agents-filter="${filter.key}"]`);
        if (!btn) {
            const tpl = doc.createElement('template');
            tpl.innerHTML = filterChipHtml(filter);
            btn = tpl.content.firstElementChild;
            btn.addEventListener('click', () => onSelectFilter(filter.key));
            filterRow.insertBefore(btn, filterCursor || null);
        } else {
            if (btn !== filterCursor) filterRow.insertBefore(btn, filterCursor || null);
            else filterCursor = btn.nextElementSibling;
            const prevFilter = prevFilters.get(filter.key);
            const text = `${filter.label} ${filter.count}`;
            if (!prevFilter || `${prevFilter.label} ${prevFilter.count}` !== text) btn.innerHTML = filterChipWords(filter);
            if (!prevFilter || prevFilter.active !== filter.active) {
                btn.classList.toggle('active', filter.active);
                btn.setAttribute('aria-pressed', String(filter.active));
            }
        }
    }

    // Patch above/below chrome in place so Keep one per model and open Reviewer origin stay intact.
    const patchLine = (selector, text, prevText, visible = Boolean(text), prevVisible = Boolean(prevText)) => {
        const node = container.querySelector(selector);
        if (!node) return;
        if (text !== null && text !== prevText) node.textContent = text;
        if (visible !== prevVisible) node.hidden = !visible;
    };
    patchLine('[data-reviewers-said]', projection.reviewers, previous.reviewers, true, true);
    if (choice) container.querySelector('.agents-choice').toggleAttribute('data-alone', projection.alone);
    patchLine('[data-review-pool-stays]', projection.above.stays, previous.above.stays);
    patchLine('[data-review-pool-note]', projection.above.note, previous.above.note);
    patchLine('[data-review-pool-history]', null, null, Boolean(projection.above.history), Boolean(previous.above.history));
    patchLine('[data-review-pool-history-text]', projection.above.history, previous.above.history, true, true);
    patchLine('[data-subagents-read-problem]', projection.above.readProblem, previous.above.readProblem);
    patchLine('[data-subagents-diagnostics]', projection.above.diagnostics, previous.above.diagnostics);
    patchLine('[data-review-pool-empty]', null, null, Boolean(projection.below.empty), Boolean(previous.below.empty));
    patchLine('[data-review-pool-empty-text]', projection.below.empty, previous.below.empty, true, true);
    patchLine('[data-review-pool-confirm]', null, null, projection.below.confirm, previous.below.confirm);
    patchLine('[data-review-pool-copies]', null, null, Boolean(projection.below.copies), Boolean(previous.below.copies));
    patchLine('[data-review-pool-copies-text]', projection.below.copies, previous.below.copies, true, true);
    patchLine('[data-review-pool-keep-one]', null, null, projection.below.keepOne, previous.below.keepOne);
    patchLine('[data-subagents-validation]', projection.below.validation, previous.below.validation);

    // Reconcile visible rows in exact roster order while preserving surviving rows and their switches.
    if (!projection.rows.length) {
        const empty = list.firstElementChild;
        if (list.children.length === 1 && empty?.classList?.contains('available-subagents-empty')) {
            if (previous.rows.length || previous.emptyText !== projection.emptyText) {
                empty.textContent = projection.emptyText;
            }
        } else {
            list.innerHTML = emptyHtml(projection.emptyText);
        }
    } else {
        const wantedRows = new Set(projection.rows.map((item) => item.key));
        for (const child of choice ? [] : [...list.children]) {
            if (!wantedRows.has(child.dataset?.subagentRow)) child.remove();
        }
        let rowCursor = list.firstElementChild;
        for (const item of projection.rows) {
            let node = existingRows.get(item.key);
            if (!node) {
                const tpl = doc.createElement('template');
                tpl.innerHTML = listHeadHtml(item);
                node = tpl.content.firstElementChild;
                list.insertBefore(node, rowCursor || null);
            } else {
                const prev = prevRows.get(item.key);
                if (!choice && node !== rowCursor) list.insertBefore(node, rowCursor || null);
                else rowCursor = node.nextElementSibling;
                for (const [selector, field] of [
                    ['.settings-head-glyph', 'mark'],
                    ['[data-subagent-identity]', 'line'],
                    ['.ui-row-title', 'title'],
                ]) {
                    if (!prev || prev.facts[field] !== item.facts[field]) {
                        const live = node.querySelector(selector);
                        if (live) live.innerHTML = item.facts[field];
                    }
                }
                if (!prev || prev.facts.name !== item.facts.name) {
                    const sw = node.querySelector('[data-entry-switch]');
                    if (sw) sw.setAttribute('aria-label', fmt('Available: {name}', { name: item.facts.name }));
                }
                if (choice && prev?.chosen !== item.chosen) node.querySelector('[data-subagent-field="reviews"]').checked = item.chosen;
            }
        }
        bindNewRows(list);
    }
    return true;
}

// Whether an agent is chosen: the owner's own press, else the mark it is read with.
const isChosen = (row, choice) => choice.marks.get(row.subagent_id) ?? row.review_eligible === true;

/** An agent of the stored roster is found by its id as the server reads it, spaces around it trimmed, and keeps it as written. */
export const rosterId = (row) => String(row?.subagent_id ?? '').trim();

/** The stored roster as a write goes into it (writeEntry's `list`), once its parser has accepted it: its agents as
 *  written, each found by `rosterId`, and every other field of the list kept. */
export function storedRoster(value) {
    const stored = typeof value === 'string' ? JSON.parse(value) : value;
    return { list: stored.items, id: rosterId, wrap: (items) => ({ ...stored, items }) };
}

/** What a roster write says, in the one wording of every row; a list that changed elsewhere says so. */
export function rosterResult(outcome) {
    if (outcome?.state === 'changed_elsewhere') return { text: 'The list changed elsewhere. This is how it stands now.', tone: 'warn' };
    const line = outcomeLine({ control: { kind: 'switch' }, writer: 'checker' }, { ...outcome, token: '' });
    return line ? { text: line.note ? fmt('{line}. {message}', { line: { own: line.text }, message: line.note }) : line.text, tone: line.tone, details: line.details } : {};
}

// The row disclosures whose open state outlives a repaint, by kind.
const DISCLOSURES = { details: 'data-subagent-details', processing: 'data-processing-details' };
export const disclosureKind = (node) => Object.keys(DISCLOSURES).find((kind) => node?.hasAttribute?.(DISCLOSURES[kind])) || '';

export function focusSnapshot(host, doc) {
    const active = doc?.activeElement;
    if (!active || !host?.contains?.(active)) return null;
    const row = active.closest?.('[data-subagent-row]');
    return {
        rowId: row?.dataset?.subagentRow || '', field: active.matches?.('[data-source-picker]') ? 'route' : active.dataset?.subagentField || '',
        summary: active.tagName === 'SUMMARY' ? disclosureKind(active.parentElement) : '',
        action: ['data-subagent-remove', 'data-subagent-duplicate', 'data-editor-discard', 'data-editor-save'].find(key => active.hasAttribute?.(key)),
        start: typeof active.selectionStart === 'number' ? active.selectionStart : null, end: typeof active.selectionEnd === 'number' ? active.selectionEnd : null,
    };
}

export function restoreFocus(host, saved) {
    const row = saved.rowId ? host.querySelector?.(`[data-subagent-row="${saved.rowId}"]`) : host;  // a control of the list itself stands in no row
    let field = saved.field ? row?.querySelector?.(`[data-subagent-field="${saved.field}"]`)
        : saved.summary ? row?.querySelector?.(`[${DISCLOSURES[saved.summary]}] > summary`) : saved.action && row?.querySelector?.(`[${saved.action}]`);
    if (saved.action === 'data-editor-discard' && field?.hidden) field = row.querySelector('[data-editor-save]');
    if (field?.focus) restoreFocusWithoutReveal(field);
    if (saved.start !== null && field?.setSelectionRange) field.setSelectionRange(saved.start, saved.end);
}

/** A form that goes on under another address (`go` opens its page and draws it at once) keeps its scroll, its field and its caret. */
export function carryPlace(host, doc, path, go) {
    const held = focusSnapshot(host, doc), top = host?.closest?.('.settings-page')?.scrollTop;
    go(path);
    const opened = doc?.querySelector?.(`[data-settings-page="${path}"]`);
    if (!opened) return;
    opened.scrollTop = top || 0;
    if (held) restoreFocus(opened, { ...held, rowId: '' });
}

// A switch stands on one side in both of its forms, the one seen and the one read aloud.
const stand = (control, on) => { control.checked = on; control.setAttribute('aria-checked', String(on)); };

/**
 * The presses that write the roster, each held until it is answered, for the list and for an agent's page. Those told in
 * the one shared line (`state.result`) leave it to the latest of them: an earlier one says nothing there, however late
 * its answer or the read after it comes. A redraw shows what is stored, so `hold` makes a switch whose write is still out
 * stand as it was pressed, and busy; no other control waits for it. One that is turned down goes back to what is stored,
 * whether or not the read after it came. `begun` hears that the line has a new subject.
 */
export function createRosterPresses({ state, host, begun }) {
    const out = new Set();  // the presses not answered yet
    let latest = null;
    const say = (result) => {
        state.result = result;
        setResult(host()?.querySelector?.('[data-entry-result], [data-editor-result]'), result || {});
        if (!result) begun();
    };
    return {
        say,
        /** `elsewhere` tells a result that has its own place (who reviews, the list's own switch). */
        begin(control, elsewhere) {
            const on = control?.checked, turns = typeof on === 'boolean';  // a switch; a button has no side
            const press = { control, on, stored: !on, field: control?.dataset?.subagentField,
                row: control?.closest?.('[data-subagent-row]')?.dataset.subagentRow };
            const tell = elsewhere || ((result) => { if (press === latest) say(result); });
            if (!elsewhere) latest = press;
            out.add(press);
            if (turns) stand(control, on);
            setButtonBusy(control, true);
            tell(null);  // a new write is a new subject: its result, when it comes, is seen to come
            return { tell, answered: () => out.delete(press), free: (kept) => {
                setButtonBusy(press.control, false);
                if (turns && !kept) stand(press.control, press.stored);
            } };
        },
        hold(container) {
            for (const press of out) {
                const drawn = press.row && press.field && container.querySelector(`[data-subagent-row="${press.row}"]`)
                    ?.querySelector(`[data-subagent-field="${press.field}"]`);
                if (!drawn || drawn === press.control) continue;
                Object.assign(press, { control: drawn, stored: drawn.hasAttribute('checked') });  // drawn as it is stored
                stand(drawn, press.on);
                setButtonBusy(drawn, true);
            }
        },
    };
}

/** The roster with these agents' Reviewer marks changed (`marks`: agent id → mark) and nothing else: every other field,
 *  entry and place stays as it was read, and an agent that is gone is not put back. A roster that already holds every
 *  mark, or holds none of their agents, is returned itself: there is nothing to write. */
export function markReviewers(roster, marks) {
    let changed = false;
    const items = roster.items.map((row) => {
        const on = marks.get(rosterId(row));
        if (on === undefined || on === (row.review_eligible === true)) return row;
        changed = true;
        const { review_eligible: _mark, ...rest } = row;
        return on ? { ...rest, review_eligible: true } : rest;
    });
    return changed ? { ...roster, items } : roster;
}

/**
 * Who reviews, chosen for a moment in the Reviewers view (docs/DESIGN.md "List editors"). The choice, `state.choice`,
 * holds only what the owner pressed (`marks`): changes to a stored roster show through it, but a new suggestion cannot
 * replace the unsaved offer being chosen. Save writes those marks alone, once, into the list read afresh (`write`: the
 * checker's transaction with its own questions); one that does not land leaves them where they are. One that lands shows
 * the list it wrote, or found already holding them (`write` adopts it), until the next read: never the marks over the
 * list on screen, which may be older. A list that is only suggested (`state.proposed`) is saved by Save as it is chosen,
 * pressed or not. `first` holds the agents that reviewed when a choice began in this visit: they stand on top, so one
 * taken out is at hand to be put back. `result` is what its own Save said, never another write of the list. `release` lets
 * a level that stayed aside for this choice go once it holds nothing.
 */
export function createReviewersChoice({ state, host, paint, write, release = () => {} }) {
    const choice = state.choice = { open: false, saving: false, marks: new Map(), first: new Set(), changes: 0, result: null };
    const control = (name) => host()?.querySelector?.(`[data-subagent-field="${name}"]`);
    const focused = () => host()?.ownerDocument?.activeElement;
    // The bar as drawn, for settings.css. Its height, on its level: a check the keyboard reaches stops below the bar's real
    // edge, however its words wrap. On the bar, what an answer adds under the words it always holds, which the air under the
    // bar gives up. And on the level `room`, the height of the tallest answer of this choice: that air is never less, so an
    // answer it did not hold moves the rows as it comes, and neither the press that ends it, a shorter one nor a redraw does.
    let sized = null, room = 0;  // sized: { bar, measure, stop }
    function observeBar(bar) {
        if (sized?.bar === bar) return;
        sized?.stop();
        sized = null;
        const level = bar?.closest?.('.settings-page');
        if (!level?.style) return;
        const box = (part) => bar.querySelector(part).getBoundingClientRect();
        const measure = () => {
            bar.style.setProperty('--agents-choice-over', '0px');  // before it is read: a list at its end never gets shorter
            const answer = choice.result?.text ? box('.ui-result') : null;
            const over = answer ? Math.max(0, answer.bottom - box('.agents-choice-said').bottom) : 0;
            if (answer) room = Math.max(room, answer.height);
            level.style.setProperty('--agents-choice-room', `${room}px`);
            bar.style.setProperty('--agents-choice-over', `${over}px`);
            level.style.setProperty('--agents-choice-h', `${bar.getBoundingClientRect().height}px`);
        };
        const stop = observeLayout(bar.ownerDocument?.defaultView, [bar], measure);
        measure();
        const releaseNotices = noticesBelow(bar, { flow: true });  // pinned under the page's bar, it keeps Cancel and Save clear of a notice
        sized = { bar, measure, stop: () => {
            stop();
            releaseNotices();
            level.style.removeProperty('--agents-choice-h');
            // A redraw puts the scroll back before its new bar has the answer: until then the list stays as long as it was.
            if (!choice.open) level.style.removeProperty('--agents-choice-room');
        } };
    }
    const say = (result) => {
        choice.result = result;
        setResult(host()?.querySelector?.('[data-reviewers-result]'), result || {});
        sized?.measure();
    };
    // Another subject from here on: what this choice, or the list before it, said last goes.
    const setOpen = (open) => {
        if (open) state.setting.items.filter((row) => row.review_eligible === true).forEach((row) => choice.first.add(row.subagent_id));
        choice.marks.clear();
        Object.assign(choice, { open, changes: choice.changes + 1, result: null });
        state.result = null;
        room = 0;
    };
    // A pressed button goes with its line: the keyboard goes on from the control that took its place, and the list brings
    // into view what stands there now.
    const show = (what, name, held) => revealNewRow(host()?.querySelector?.(what), held ? control(name) : null);
    // At rest the list is short again: it shows the reviewers' line however far down the long one the press was made.
    const atRest = (held) => show('[data-reviewers]', 'reviewers-edit', held);
    function begin({ currentTarget: button }) {
        const held = focused() === button;
        setOpen(true);
        paint();
        // In a list scrolled past its filters the bar stands pinned over what comes next: the first thing there, a line over
        // the rows or an agent, comes out from under it to its margin (settings.css).
        show('.agents-choice ~ :not([hidden], .settings-rows), .settings-head', 'reviewers-cancel', held);
    }
    function end({ currentTarget: button }) {
        if (choice.saving) return;
        const held = focused() === button;
        setOpen(false);
        paint();
        atRest(held);
    }
    function press(check) {
        const row = state.setting.items.find((item) => item.subagent_id === check.closest('[data-entry-id]').dataset.entryId);
        const on = Boolean(check.checked);
        if (!row || choice.saving) { check.checked = !on; return; }  // what is on its way stays what was chosen
        if (on === (row.review_eligible === true)) choice.marks.delete(row.subagent_id); else choice.marks.set(row.subagent_id, on);
        choice.changes += 1;
        if (choice.result) say(null);  // an edit in the same subject ends the last result
        paint({ discoveryOnly: true });
    }
    // While a Save is on its way its bar and its checks are held (Save busy, Cancel and the checks off), however often they
    // are drawn (projectAgentsList `saving`); once the answer is in, the controls standing then take presses again.
    const hold = (on) => {
        const cancel = control('reviewers-cancel');
        if (!on) setButtonBusy(control('reviewers-save'), false);  // write() makes the pressed one busy, after its focus
        if (cancel) cancel.disabled = on;
        host()?.querySelectorAll?.('[data-subagent-field="reviews"]')?.forEach((check) => { check.disabled = on; });
    };
    async function save(event) {
        if (choice.saving) return;
        if (!choice.marks.size && !state.proposed) { end(event); return; }
        const button = event.currentTarget, body = host()?.ownerDocument?.body;
        const held = focused() === button;
        choice.saving = true;
        hold(true);
        try {
            // Who reviews reads the roster alone (`dependencies: []`): another agent's Engine saved meanwhile refuses nothing.
            await write(null, null, { busy: button, dependencies: [], tell: say, edit: (roster) => markReviewers(roster, choice.marks), settle: () => setOpen(false) });
        } finally { choice.saving = false; hold(false); }
        paint();  // a list drawn while this was held is drawn free
        release();
        if (!choice.open) atRest(held && [body, button].includes(focused()));
        else if (held && focused() === body) control('reviewers-save')?.focus({ preventScroll: true });  // drawn anew while held
    }
    return {
        /** Whether leaving the page would lose something: a Save on its way, a press not saved, or an offer whose Save has
         *  its answer standing (a first save that failed or was declined, with nothing pressed). */
        get changed() { return choice.saving || (choice.open && (choice.marks.size > 0 || Boolean(choice.result))); },
        /** Another write of the list begins: what stands by Edit reviewers is no longer the last word. */
        ended() { if (!choice.open && choice.result) say(null); },
        bind(container) {
            for (const [name, act] of [['edit', begin], ['cancel', end], ['save', save]]) control(`reviewers-${name}`)?.addEventListener('click', act);
            container.querySelectorAll('[data-subagent-field="reviews"]').forEach((check) => check.addEventListener('change', () => press(check)));
            setResult(container.querySelector?.('[data-reviewers-result]'), choice.result || {});
            const bar = container.querySelector?.('.agents-choice');
            observeBar(bar);
            // What the keyboard reaches under the bar comes out from under it to its own margin (settings.css), a check with
            // its whole head, its name with it (the check's own margin clears the check alone); a pointer's press moves no
            // row, and focus a repaint gives back stays where the owner scrolled (scroll_fade.js).
            if (bar) bar.closest?.('.settings-card')?.addEventListener('focusin', ({ target }) => {
                if (isRestoringFocus(target) || !target.matches?.(':focus-visible') || bar.contains?.(target)) return;
                (target.closest?.('label.settings-head') || target).scrollIntoView?.({ block: 'nearest' });
            });
        },
        dispose() { observeBar(null); },
    };
}
