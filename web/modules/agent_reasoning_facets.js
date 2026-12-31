// An agent row's reasoning facets in Settings › Agents, which follow its model in place: Reasoning effort (a select, or
// the level a model name carries) and, on an agent's page, Context: a window a Cursor account offers for the row's model
// at a level (`modelContexts`, read for that row alone: agent_model_catalog.js). A window is a selector the engine
// offered, saved whole as the model (`cursor=context/<window>/<model>`); this page never composes one.
import { awayEngine, localSeat } from './agent_computer_field.js';
import { agentContextRead } from './agent_model_catalog.js';
import { computerLabel } from './computers.js';
import { effortLabel } from './effort_levels.js';
import { saidMetaParts } from './harness_presentation.js';
import { fmt } from './i18n.js';
import { kimiEffort, kimiPinLabel } from './kimi_code_preset.js';
import { writeHtml, writeText } from './kept_rows.js';
import {
    EFFORT_CHOICES, ROUTE_KIND_AGENT_SESSION, ROUTE_KIND_API_MODEL, parseModelSource, compoundSessionEffort, composeSessionTarget, contextSelectorModel,
    effortSelectHtml, isModelContextSelector, isModelFamilySelector, modelContextSelectorError, optionsOf, selectHtml, splitSessionTarget,
} from './route_editor_primitives.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

// Auto: an ordinary row takes the asking work's effort, a marked row reviews at the top of the chat range.
export function effortDefaultLabel(row) {
    return row.review_eligible === true ? 'Auto (reviews at the top of the chat range)' : 'Auto (work’s effort)';
}

// A level in the model name (`cursor=…-xhigh`, `claudexor::agy=…-high`) is the row's effort: the facet reads it instead
// of offering a select, and the owner's pick of such a model clears a pin.
export const namedRowEffort = (row) => compoundSessionEffort(row?.route?.target_id);

/** The owner picked a model or a source: a pin its named level retires goes, and so does a window still without a level. */
export function modelPicked(row) {
    if (namedRowEffort(row)) delete row.effort;
    delete row._uiContextModelEdit;
    delete row._uiContextWindow;
    delete row._uiContextFamily;
}

/** Setup shows the selector whole; the agent page shows its member under Model and its window under Context. */
export const shownModel = (harness, model, state) => (typeof state?.contextOffers === 'function'
    ? contextSelectorModel(harness, model) : String(model || ''));

/** Typing filters the Model chooser before its selection emits input then change. Keep this edit's context for an exact
 * re-selection, never for a different committed model. `null` leaves ordinary text input to the shared route editor. */
export function editContextModel(row, state, value) {
    const target = row.route.target_id, { harness, model } = splitSessionTarget(target);
    const shown = contextSelectorModel(harness, model).trim();
    if (row.route.kind !== ROUTE_KIND_AGENT_SESSION || harness !== 'cursor' || typeof state?.contextOffers !== 'function'
        || !(row._uiContextModelEdit || row._uiContextWindow || isModelContextSelector(harness, model))) return null;
    const next = String(value || '').trim();
    if (next === shown) return false;
    const edit = row._uiContextModelEdit || { shown, target, family: row._uiContextFamily, window: row._uiContextWindow, effort: row.effort };
    row.route.target_id = next === edit.shown ? edit.target : composeSessionTarget(harness, next);
    modelPicked(row);
    if (next !== edit.shown) row._uiContextModelEdit = edit;
    else {
        if (edit.family) row._uiContextFamily = edit.family;
        if (edit.window) row._uiContextWindow = edit.window;
        if (edit.effort) row.effort = edit.effort;
    }
    return true;
}

/** A window chosen for a model whose name carries no level waits for one: such a draft is not saved. */
export const contextDraftError = (row) => (row?._uiContextWindow
    ? `needs a level for its ${row._uiContextWindow.label} context window, or Default under Context.` : '');

const byLevel = (a, b) => EFFORT_CHOICES.indexOf(a) - EFFORT_CHOICES.indexOf(b);

function contextNote(state, { saved, value, draft, split, canPin, hasOffers, discover, modelsUnread, level, windowLabel, work }) {
    // A marked reviewer whose other work runs elsewhere: its windows are this computer's, for its reviews. That computer's
    // name is a value, so the sentences before it say themselves.
    const seat = split && state !== 'away' ? fmt('Reviews here; {computer} checks its other runs.', { computer: split }) : '';
    const said = (text) => (seat ? saidMetaParts([text, seat], ' ') : text);
    const upgrade = work ? 'For Cursor context windows, update the work engine to Claudexor 6.8.0 or later.'
        : 'Cursor context windows need Claudexor 6.8.0 or later. For the built-in engine, use an Ouroboros update that includes it.';
    const modelReadGap = 'Cursor’s model list could not be read now.';
    const note = ({
        away: saved ? 'This agent runs on another computer, which checks the window when a run starts.'
            : 'This agent runs on another computer: its windows are not read here.',
        model: 'Choose a model to see its context windows.',
        reading: 'Reading the context windows Cursor offers here…',
        not_read: 'Context windows have not been read for the current setup.',
        unsupported: 'This version of Ouroboros does not list Cursor context windows.',
        unread: saved ? 'Cursor’s context windows could not be read now. The saved window is checked when a run starts.'
            : modelsUnread ? modelReadGap : 'Cursor’s context windows could not be read now.',
        undeclared: `${modelsUnread ? `${modelReadGap} ` : ''}${upgrade} Read again after updating.${saved ? ' Or choose Default.' : ''}`,
        no_accounts: 'No verified Cursor account is available for this selection.',
        incomplete: 'Some accounts in rotation have not listed their context windows.',
        stale: 'This window is not offered for the current model and account selection.',
        pair_unavailable: `${windowLabel} is unavailable at ${effortLabel(level)}. Choose another reasoning effort or Default.`,
        none: hasOffers ? 'The accounts in rotation list no common context window for this model.'
            : 'No context window is listed for this model.',
        offered: draft ? 'Choose a level for this window under Reasoning effort.'
            : value ? 'A larger window can cost more. Cursor checks the window when a run starts.'
                : 'Default: the window Cursor gives this model.',
    }[state] || '');
    if (draft && !['offered', 'pair_unavailable'].includes(state)) return said(`${draft.label} still needs a level. ${note} You can choose Default.`);
    return said(note + (state === 'stale' ? ' You can choose Default.' : '') + (canPin && hasOffers && ['none', 'incomplete', 'stale'].includes(state)
        ? ' Choose a Cursor account to see its own windows.' : '') + (discover
        ? ' To see more accounts on the work engine, choose Automatic rotation. Nothing changes until you save.' : ''));
}

/**
 * The Context facet of a Cursor agent-session row on its page, or null where it has none. Only an answer of the read
 * for this row, complete for its account (Auto: EVERY usable account, `sessionModelContexts`) with no read still out,
 * offers a window, and only of the row's model by that account's own lists (a family: its members); otherwise `state`
 * says why and a saved window stays shown, with Default as the way out. Nothing here rewrites the row.
 */
export function contextFacet(row, state) {
    if (typeof state?.contextOffers !== 'function' || row?.route?.kind !== ROUTE_KIND_AGENT_SESSION) return null;
    const { harness, model } = splitSessionTarget(row.route.target_id);
    if (harness !== 'cursor') return null;
    const saved = isModelContextSelector(harness, model) && !modelContextSelectorError(harness, model) ? model : '';
    const seat = localSeat(row, state.computers), answer = seat ? state.contextOffers(row) : null;
    const shown = contextSelectorModel(harness, model).trim(), pin = seat?.pin || '';  // the account its windows are read for
    const split = seat?.split ? computerLabel(awayEngine(row, state.computers), state.computers) : '';
    const read = agentContextRead(answer?.session, pin, state, shown);
    const scoped = state.cursorCatalog?.(row), discover = scoped?.canDiscoverAccounts;
    const offers = shown && !answer?.reading && read.ready ? read.offers : null;
    const group = offers || [];
    const current = saved ? group.find((offer) => offer.selector === saved) || null : null;
    const draft = row._uiContextWindow || null;
    const windows = [];
    for (const offer of group) {
        if (!windows.some((option) => option.value === offer.context)) windows.push({ value: offer.context, label: offer.label });
    }
    const value = draft ? draft.value : current ? current.context : saved.split('/')[1] || '';
    const level = current?.effort || namedRowEffort(row) || row.effort || '';
    const levels = [...new Set(group.filter((offer) => offer.context === value).map((offer) => offer.effort))].sort(byLevel);
    const modelsUnread = !shown && answer?.modelsUnread;
    const undeclared = read.state === 'unsupported';
    const facetState = !answer ? 'away' : answer.reading && (shown || read.work || modelsUnread || undeclared) ? 'reading'
        : undeclared ? 'undeclared'
        : !shown ? (modelsUnread ? 'unread' : 'model')
        : answer.unsupported ? 'unsupported' : read.noAccounts && (read.work || !scoped) ? 'no_accounts' : !answer.session ? 'not_read'
            : read.state === 'unread' || (pin && !offers) ? 'unread' : !offers ? 'incomplete'
                : value && !levels.length ? 'stale'
                    : value && level && !levels.includes(level) ? 'pair_unavailable' : !group.length ? 'none' : 'offered';
    if (value && !windows.some((option) => option.value === value)) {
        windows.push({ value, label: draft?.label || (offers ? `${value} (not offered now)` : value) });
    }
    return {
        state: facetState, saved, shown, group, windows, value, levels, level, discover,
        retry: ['reading', 'not_read', 'unread', 'incomplete', 'undeclared'].includes(facetState)
            || (read.work && ['offered', 'none', 'stale', 'pair_unavailable', 'no_accounts'].includes(facetState)),
        note: contextNote(facetState, { saved, value, draft, split, canPin: !pin && !split && (scoped ? scoped.profiles.length > 0 : read.canPin),
            hasOffers: read.hasOffers, discover, modelsUnread, level, windowLabel: windows.find((option) => option.value === value)?.label, work: read.work }),
    };
}

/** The Default option and the windows, as `selectHtml` draws them. */
const windowGroups = (view) => [{ label: '', options: [{ value: '', label: 'Default' }, ...view.windows] }];
const levelGroups = (row, view) => [{ label: '', options: row._uiContextWindow
    ? [{ value: '', label: 'Choose a level' }, ...view.levels.map((level) => ({ value: level, label: effortLabel(level) }))]
    : [...new Set([...view.levels, view.level])].sort(byLevel).map((level) => (view.state === 'pair_unavailable' && !view.levels.includes(level)
        ? { value: level, label: `${effortLabel(level)} (not offered)`, disabled: true } : { value: level, label: effortLabel(level) })) }];

// No selector without alternatives; the read or its explanation stays in the same field.
const hideContext = (view) => !view.value && view.state === 'model' && !view.discover;

/** Context on an agent's page, beside Reasoning effort; '' where the row has no such facet. */
export function contextFieldHtml(row, ordinal, state) {
    const view = contextFacet(row, state);
    if (!view) return '';
    const note = `actor-${escapeHtml(row._uiKey || row.subagent_id)}-context-note`;
    const control = selectHtml(`data-subagent-field="context" data-testid="agent-model-context" aria-label="Context window for Subagent ${ordinal}" aria-describedby="${note}"${view.windows.length ? '' : ' hidden disabled'}`,
        windowGroups(view), view.value);
    return `<div class="ui-field available-subagent-field" data-subagent-context-facet data-state="${view.state}"${hideContext(view) ? ' hidden' : ''}>
        <label class="ui-field">Context ${control}</label>
        <span class="ui-field-help" id="${note}" data-subagent-context-note>${escapeHtml(view.note)}</span>
        <div class="ui-action-row"${view.retry ? '' : ' hidden'}><button type="button" class="btn btn-default btn-sm" data-subagent-context-read aria-label="Read context windows again" aria-describedby="${note}"${view.state === 'reading' ? ' disabled' : ''}>Read again</button></div></div>`;
}

// The effort facet's mode: the levels of a window (a saved or drafted one), the level a model name carries, or a select.
const effortMode = (row, view) => (view && (row._uiContextWindow || (view.saved && view.level)) ? 'context'
    : namedRowEffort(row) ? 'named' : 'select');
/** The key and model an API row's call goes through (`{ source, model }`), or null: none on the local lane, which a
 *  ` (local)` suffix names on an agent's route (subagent_runtime.configured_actor_route). */
export function apiRowKey(row) {
    const target = String(row?.route?.target_id || '').trim();
    return row?.route?.kind !== ROUTE_KIND_API_MODEL || target.endsWith(' (local)') ? null : parseModelSource(target);
}
/** A Kimi key's rules for an API row's model (kimi_code_preset.js `kimiEffort`); `state.connections`: apiConnections. */
export function kimiRowEffort(row, state) {
    const key = apiRowKey(row);
    return key && kimiEffort(state?.connections?.find((entry) => entry.id === key.source), key.model);
}
function modeKey(row, mode, state) {
    if (mode === 'named') return `named:${namedRowEffort(row)}`;
    const effort = mode === 'select' && kimiRowEffort(row, state);
    return effort ? `kimi:${effort.fixed ? 'fixed' : effort.levels.map((item) => item.tier).join(',')}` : mode;
}

// Kimi's levels as the server maps them, each stored as the tier that sends it; an older pin stays shown until changed.
function kimiLevels(row, effort) {
    const options = [{ value: '', label: effort.fixed ? 'Fixed by the model' : effortDefaultLabel(row) }];
    for (const { value, tier } of effort.levels) options.push({ value: tier, label: effortLabel(value) });
    if (row.effort && !effort.levels.some((item) => item.tier === row.effort)) {
        options.push({ value: row.effort, label: kimiPinLabel(effort, row.effort), disabled: true });
    }
    return [{ label: '', options }];
}

function effortControlHtml(row, ordinal, view, mode, key, effort) {
    const named = namedRowEffort(row);
    if (mode === 'named') {
        return `<span class="ui-control available-subagent-readonly" data-subagent-effort-named="${escapeHtml(named)}" aria-label="Reasoning effort for Subagent ${ordinal}">${escapeHtml(effortLabel(named))} · in the model name</span>`;
    }
    const attrs = `data-subagent-field="effort" data-testid="agent-model-effort" aria-label="Reasoning effort for Subagent ${ordinal}"`;
    if (mode === 'select' && key !== mode) {
        return selectHtml(attrs + (effort.fixed && !row.effort ? ' disabled' : ''), kimiLevels(row, effort), row.effort || '');
    }
    return mode === 'context' ? selectHtml(`${attrs} data-subagent-context-level${view.levels.length ? '' : ' disabled'}`,
        levelGroups(row, view), row._uiContextWindow ? '' : view.level)
        : effortSelectHtml(attrs, row.effort || '', 'within the chat range', effortDefaultLabel(row));
}

/** Reasoning effort, wrapped in `field`: its facet carries the mode it shows so a patch knows when to swap it. */
export function effortFieldHtml(row, ordinal, state, field) {
    const view = contextFacet(row, state), mode = effortMode(row, view);
    const named = mode === 'named' ? ` data-named="${escapeHtml(namedRowEffort(row))}"` : '';
    const key = modeKey(row, mode, state);
    return field('Reasoning effort', `<span class="available-subagent-effort-facet" data-subagent-effort-facet data-facet="${escapeHtml(key)}"${named}>${effortControlHtml(row, ordinal, view, mode, key, kimiRowEffort(row, state))}</span>`);
}

// A window: the offer of this model at it, else at the level the row runs at; with neither, a draft waiting for a level.
function chooseWindow(row, state, value) {
    const view = contextFacet(row, state), draft = row._uiContextWindow;
    // Only a window shown here, and only a change: the window or the Default in force picked again is no edit.
    if (!view || (value ? !view.windows.some((option) => option.value === value) || (value === view.value && !draft)
        : !view.saved && !draft)) return false;
    delete row._uiContextModelEdit;
    delete row._uiContextWindow;
    if (!value) {  // Default: the window goes, the level stays (`leaveWindow`)
        if (view.saved) leaveWindow(row, view);
        delete row._uiContextFamily;
        return true;
    }
    if (isModelFamilySelector(view.shown)) row._uiContextFamily = row.route.target_id;
    const offer = view.group.find((item) => item.context === value && item.modelId === view.shown)
        || (view.level && view.group.find((item) => item.context === value && item.effort === view.level));
    if (offer) {
        row.route.target_id = composeSessionTarget('cursor', offer.selector);
        delete row.effort;  // the level is the selector's own
    } else {
        if (view.saved) leaveWindow(row, view);  // the pending window replaces, never masks, the previous one
        row._uiContextWindow = { value, label: view.windows.find((option) => option.value === value)?.label || value };
    }
    return true;
}

// Another level of the window shown: another ready selector, never an effort beside it.
function chooseLevel(row, state, level) {
    const view = contextFacet(row, state);
    const offer = view && level ? view.group.find((item) => item.context === view.value && item.effort === level) : null;
    if (!offer || (offer.selector === view.saved && !row._uiContextWindow)) return false;
    row.route.target_id = composeSessionTarget('cursor', offer.selector);
    delete row.effort;
    delete row._uiContextWindow;  // a level chosen here is the owner's: Default keeps it (`leaveWindow`)
    return true;
}

// Default keeps the effective level, on the family this form started from or the selected member itself.
function leaveWindow(row, view) {
    if (row._uiContextFamily) {
        row.route.target_id = row._uiContextFamily;
        row.effort = view.level;
    } else row.route.target_id = composeSessionTarget('cursor', view.shown);
}

function bindEffort(rowElement, row, state, { markDirty, paint }) {
    rowElement.querySelector('[data-subagent-effort-facet] [data-subagent-field="effort"]')?.addEventListener?.('change', (event) => {
        const value = String(event.target.value || '');
        if (effortMode(row, contextFacet(row, state)) === 'context') {
            if (chooseLevel(row, state, value)) { markDirty({ structural: true }); paint(); }
            return;
        }
        if (value) row.effort = value; else delete row.effort;
        markDirty();
    });
}

/** Bind both facets of a row drawn whole; `hooks`: the editor's `markDirty` and `paint`. */
export function bindReasoningFacets(rowElement, row, state, hooks) {
    bindEffort(rowElement, row, state, hooks);
    rowElement.querySelector('[data-subagent-context-facet] [data-subagent-field="context"]')?.addEventListener?.('change', (event) => {
        if (chooseWindow(row, state, String(event.target.value || ''))) { hooks.markDirty({ structural: true }); hooks.paint(); }
    });
    rowElement.querySelector('[data-subagent-context-read]')?.addEventListener?.('click', () => state.readContextOffers?.(row));
}

/** Patch both facets in place after a model edit or a read: a control keeps its node (and focus) unless its kind changes. */
export function syncReasoningFacets(el, row, index, state, hooks) {
    const view = contextFacet(row, state);
    const context = el.querySelector('[data-subagent-context-facet]');
    const windows = context?.querySelector('[data-subagent-field="context"]');
    if (view && context) {
        context.dataset.state = view.state;
        context.hidden = hideContext(view);
        if (windows) {
            windows.hidden = !view.windows.length;
            const options = optionsOf(selectHtml('', windowGroups(view), view.value));
            writeHtml(windows, options);
            if (windows.value !== view.value) windows.value = view.value;
            windows.disabled = !view.windows.length;
        }
        const note = context.querySelector('[data-subagent-context-note]');
        if (note) writeText(note, view.note);
        const retry = context.querySelector('[data-subagent-context-read]');
        if (retry) { retry.parentElement.hidden = !view.retry; retry.disabled = view.state === 'reading'; }
    }
    const facet = el.querySelector('[data-subagent-effort-facet]');
    if (!facet) return;
    const mode = effortMode(row, view), key = modeKey(row, mode, state);
    if (facet.dataset.facet !== key) {
        facet.innerHTML = effortControlHtml(row, index + 1, view, mode, key, kimiRowEffort(row, state));
        facet.dataset.facet = key;
        if (mode === 'named') facet.dataset.named = namedRowEffort(row);
        else { delete facet.dataset.named; bindEffort(el, row, state, hooks); }
    }
    // Remember what the new select was given before the translation overlay can change its options.
    if (mode === 'select' && key !== mode) {
        const select = facet.querySelector('[data-subagent-field="effort"]');
        if (!select) return;
        const value = row.effort || '';
        const effort = kimiRowEffort(row, state);
        writeHtml(select, optionsOf(selectHtml('', kimiLevels(row, effort), value)));
        if (select.value !== value) select.value = value;
        select.disabled = effort.fixed && !value;
    } else if (mode === 'select') {
        const effortDefault = el.querySelector('[data-subagent-field="effort"] option[value=""]');
        if (effortDefault) writeText(effortDefault, effortDefaultLabel(row));
    } else if (mode === 'context') {
        const select = el.querySelector('[data-subagent-effort-facet] [data-subagent-field="effort"]');
        if (!select) return;
        const level = row._uiContextWindow ? '' : view.level;
        writeHtml(select, optionsOf(selectHtml('', levelGroups(row, view), level)));
        if (select.value !== level) select.value = level;
        select.disabled = !view.levels.length;
    }
}
