// Component cards (docs/DESIGN.md "Living cards"; docs/CLIENT_CONTRACT.md §5 "Living cards"): the declarative tree
// Ouroboros put into a living card, drawn by widget_render.js in a CARD context — no skill route, the card's `data` as
// what path fields read, only inline `data:` media — in the chat feed (chat_cards.js) and, once kept, on the Widgets
// page (`mountPinnedCard`). Local components (tabs, details) never call the server. A press on an `action` or a `form`
// is the owner's act: it goes to `POST /api/decisions` as `card:<card_id>:<submit.id>` with the card `revision` it was
// drawn from (`createCardPresses`) and comes back to Ouroboros as owner input; a card that changed since answers
// `card_stale`, so a kept copy never presses whatever control now has that id.
import { apiFetch } from './api_client.js';
import { fmt } from './i18n.js';
import { applyChartTheme, onThemeChange } from './theme_palette.js';
import { collectSafeFieldValues } from './ui_helpers.js';
import { createWidgetScrollFades, indexComponentTree, patchWidgetChildren, renderComponent, syncWidgetCharts } from './widget_render.js';

/** Where a card's markup lives: no skill owns it, so there is no route and no extension URL from data. */
export const CARD_RENDER_CONTEXT = Object.freeze({ routePath: () => '', routePrefix: '' });

const COMMIT_TYPES = new Set(['action', 'form']);
const submitId = (component) => COMMIT_TYPES.has(component?.type) ? component.submit?.id : undefined;
const SENT = { status: 'success', message: 'Sent ✓' };
const WAITING = { status: 'success', message: 'Saved · the task reads it when it continues' };
const OWED = { status: 'warning', message: 'Saved. Delivery not confirmed. Press again to retry.' };
const OWED_CHECK = { status: 'warning', message: 'Saved. Delivery not confirmed. Press again to check.' };
const REPEAT_FORM_GUIDANCE = 'Submit the same values you sent before to check or retry it. Different values start a new submission; both could arrive.';
const OWED_FORM_MATCH = { status: 'warning', message: `Saved. Delivery not confirmed. ${REPEAT_FORM_GUIDANCE}` };
const OWED_FORM = { status: 'warning', message: 'Delivery of the saved submission is unconfirmed. Submitting again starts a new submission; both could arrive.' };
const STALE = { status: 'warning', message: 'This card changed since it was drawn. Look at the new version first.' };
const KEPT_STALE = { status: 'warning', message: 'This kept copy is out of date. In the chat, remove it and keep it again.' };

const newRequestId = () => globalThis.crypto?.randomUUID?.() || `card-${Date.now()}-${Math.random().toString(36).slice(2)}`;
const sameValues = (a, b) => a == null || b == null
    ? a == null && b == null
    : Object.keys(a).length === Object.keys(b).length
        && Object.keys(a).every((name) => Object.prototype.hasOwnProperty.call(b, name) && a[name] === b[name]);
// A draft can start while its field is disabled. Only enabled text-entry controls can record or submit entered text.
// Choices are data; passwords stay in their control. The host checks submission eligibility at the accepted revision.
const NON_QUOTABLE_FIELD_TYPES = new Set(['select', 'checkbox', 'number', 'password']);
const fieldType = (field) => String(field?.type || 'text').toLowerCase();
const textDraftField = (field) => Boolean(field?.name) && !NON_QUOTABLE_FIELD_TYPES.has(fieldType(field));
const typedField = (form, field) => textDraftField(field) && !form?.disabled && !field.disabled;
const fieldByName = (form, name) => (form?.fields || []).find((field) => String(field?.name || '') === name);
// A form or field becoming disabled (or enabled) does not replace its draft or change its origin.
const sameFormDraft = (before, after) => after?.type === 'form' && before.submit?.id === after.submit?.id;
// A proposal can change without replacing a draft. The field's prose or vocabulary can change what the value means.
const sameFieldDraft = (before, after) => after && fieldType(before) === fieldType(after)
    && (before.label || before.name) === (after.label || after.name)
    && (fieldType(before) !== 'select' || JSON.stringify(before.options) === JSON.stringify(after.options));
const keepsDraft = (draft, name, value) => Object.prototype.hasOwnProperty.call(draft || {}, name) && draft[name] === value;

/** One press to the decision ingress: `{status, body}`, status 0 when no answer came back. */
export async function postCardDecision(body) {
    try {
        const response = await apiFetch('/api/decisions', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
        });
        return { status: response.status, body: await response.json().catch(() => ({})) };
    } catch (error) {
        return { status: 0, body: { error: error?.message || String(error) } };
    }
}

// A recorded press: owed, waiting in its paused author's mailbox until it reads it, or sent.
const owedFeedback = (entry, repeatableForm = false) => repeatableForm ? OWED_FORM_MATCH
    : entry.reason_code === 'mailbox_write_unconfirmed' ? OWED_CHECK : OWED;
const recordedFeedback = (entry) => (entry.delivery === 'owed' ? owedFeedback(entry) : entry.reason_code === 'awaiting_recipient_read' ? WAITING : SENT);

// What a press's answer means for its control: the feedback it shows, whether the same request id is retried by the
// next press (no answer, a server failure, delivery still owed), whether the control locks (gone, or a `once`
// control that already counted) and whether the card changed since it was drawn (`stale`: its current revision).
function pressOutcome(status, body, repeatableForm) {
    if (status === 200 && body.ok !== false) return { feedback: body.reason_code === 'awaiting_recipient_read' ? WAITING : SENT, sent: true };
    if (status === 202) return { feedback: owedFeedback(body, repeatableForm), retry: true };
    if (status === 409 && body.reason_code === 'card_stale') return { feedback: STALE, stale: Number(body.revision) || 1 };
    if (status === 409 && body.reason_code === 'card_action_once') {
        // Another press of this once control won; while it is still owed, the next press retries that one.
        const winner = body.winner || {};
        if (winner.delivery === 'owed' && winner.request_id) return { feedback: owedFeedback(winner), retryWith: String(winner.request_id) };
        if (winner.reason_code === 'awaiting_recipient_read') return { feedback: WAITING, lock: true };
        return { feedback: { status: 'success', message: 'Already sent ✓' }, lock: true };
    }
    if (status === 404) {
        // A recover whose saved press expired or was dropped is not a gone control: a repeatable form may press anew.
        if (body.reason_code === 'card_press_not_found')
            return { feedback: { status: 'error', message: 'This saved press is no longer available. No new press was sent.' }, release: true };
        const message = body.reason_code === 'card_not_found' ? 'This card is gone.' : 'This control is no longer on the card.';
        return { feedback: { status: 'error', message }, lock: true };
    }
    if (status >= 400 && status < 500) {
        return { feedback: { status: 'error', message: body.error ? fmt('Not sent: {error}', { error: body.error }) : `Not sent: HTTP ${status}` } };
    }
    const reason = body.error ? ': {error}' : (status ? ' (HTTP {n})' : '');
    const next = repeatableForm ? REPEAT_FORM_GUIDANCE : 'Press again to retry.';
    return { feedback: { status: 'warning', message: fmt(`Submission not confirmed${reason}. ${next}`, { error: body.error, n: status }) }, retry: true };
}

/**
 * The presses of one card, by `submit.id`. Each press is its own submission with a fresh `request_id`; a press that
 * got no answer, failed on the server or is still owed is retried by the next press with the SAME id (when its values
 * are the same), so the host records it once. A press the card records as still owed (`adopt`, after a reload too) is
 * retried under its recorded id when it is a `once` control's (the only press left, whatever the form now holds) or an
 * action's; a form's next press with values is a new press. A `once` control's press that lost to another still owed
 * (409 with the winner) retries the winner. A `once` control locks once its press was delivered or forwarded — here,
 * or in the card's recorded presses.
 * `press(actionId, {values, entered, once, revision})` resolves to the control's feedback (with `stale`, the card's
 * current revision, when it changed since it was drawn), or null while that control's earlier press is still in flight.
 * `entered` names independently entered fields of `values` (`[]`: no such fields; absent: not recorded). The same press
 * sent again keeps its original values, entry and revision while this mount's press ledger holds them. A retry or
 * recovery of an earlier submission reports the values that press carries to the `onSettled` listeners, so a surface
 * shows the submission actually sent rather than a later draft the host never received (#7020).
 * Once acceptance is known, recover the saved id only; the host reuses its original body or says the press is unavailable.
 */
export function createCardPresses({ cardId, post = postCardDecision, newId = newRequestId }) {
    // One unresolved press per control. After delivery only a pending read needs an id, never the form body.
    const unsettled = new Map();
    const locked = new Map();
    const inFlight = new Map();
    const settledListeners = new Set();
    return {
        pending: (actionId) => inFlight.has(actionId),
        following(actionId) {
            const press = unsettled.get(actionId);
            return !inFlight.has(actionId) && press?.feedback ? { ...press.feedback, requestId: press.requestId } : null;
        },
        onSettled(listener) {
            settledListeners.add(listener);
            return () => settledListeners.delete(listener);
        },
        locked: (actionId) => locked.has(actionId),
        lockedFeedback: (actionId) => locked.get(actionId) || null,
        retainedFormValues(actionId, requestId) {
            const press = unsettled.get(actionId);
            return press?.requestId === requestId && press?.request?.values != null;
        },
        /** The card's `submissions_summary`: each control's latest press decides — owed is retried, a counted `once` locks. */
        adopt(summary, onceIds) {
            const latest = new Map();
            for (const entry of Array.isArray(summary) ? summary : []) {
                if (!entry?.action_id) continue;
                const local = unsettled.get(entry.action_id);
                const localId = !onceIds.has(entry.action_id) && (local?.request || local?.feedback) && local.requestId;
                if (!localId || entry.request_id === localId || latest.get(entry.action_id)?.request_id !== localId) {
                    latest.set(entry.action_id, entry);
                }
                // The broadcast can arrive before the HTTP answer, and a repeatable control can have newer presses too.
                const flight = inFlight.get(entry.action_id);
                if (!flight || entry.request_id !== flight.requestId) continue;
                if (entry.delivery === 'delivered' || entry.delivery === 'forwarded') {
                    if (!flight.receipt || recordedFeedback(flight.receipt) !== SENT) flight.receipt = entry;
                } else if (entry.delivery === 'owed' && !flight.receipt) {
                    flight.receipt = entry;
                }
            }
            for (const [actionId, entry] of latest) {
                const once = onceIds.has(actionId);
                const prior = unsettled.get(actionId);
                const same = entry.request_id && entry.request_id === prior?.requestId;
                if (entry.delivery === 'delivered' || entry.delivery === 'forwarded') {
                    const feedback = recordedFeedback(entry);
                    if (same && !inFlight.has(actionId)) {
                        if (!once && feedback === WAITING) unsettled.set(actionId, { requestId: entry.request_id, feedback });
                        else unsettled.delete(actionId);
                    }
                    if (once && (!locked.has(actionId) || locked.get(actionId) === WAITING)) locked.set(actionId, feedback);
                } else if (entry.delivery === 'owed' && entry.request_id && !inFlight.has(actionId) && !locked.has(actionId)
                        && prior?.feedback !== WAITING && (once || !prior || same)) {
                    unsettled.set(actionId, { ...(same ? prior : {}), requestId: entry.request_id, anyValues: once, recorded: true,
                        ...(same && prior.feedback ? { feedback: owedFeedback(entry, !once && prior.request?.values != null) } : {}) });
                }
            }
        },
        async press(actionId, { values = null, entered = null, once = false, revision } = {}) {
            if (locked.has(actionId)) return locked.get(actionId);
            if (inFlight.has(actionId)) return null;
            const prior = unsettled.get(actionId);
            // Waiting for the task to read an already delivered press does not make the next press a retry.
            const reuse = prior && prior.feedback !== WAITING && (prior.anyValues || once || sameValues(prior.request?.values, values));
            const decision_id = `card:${cardId}:${actionId}`;
            const request = reuse ? (prior.recorded ? { request_id: prior.requestId, decision_id, recover: true } : prior.request) : {
                request_id: newId(), decision_id,
                ...(Number.isInteger(revision) ? { revision } : {}),
                ...(values !== null ? { values: { ...values } } : {}),
                ...(values !== null && Array.isArray(entered) ? { entered: [...entered] } : {}),
            };
            if (!reuse) unsettled.set(actionId, { requestId: request.request_id, request });
            const flight = { requestId: request.request_id, receipt: null };
            inFlight.set(actionId, flight);
            let answer;
            try {
                answer = await post(request);
            } catch (error) {
                answer = { status: 0, body: { error: error?.message || String(error) } };
            }
            inFlight.delete(actionId);
            const repeatableForm = !once && values !== null;
            let outcome = pressOutcome(answer?.status ?? 0, answer?.body || {}, repeatableForm);
            const receipt = flight.receipt;
            if (once && locked.get(actionId) === SENT) {
                // The winner's read can arrive in this window before our losing HTTP response.
                outcome = { sent: true, feedback: SENT };
            } else if (receipt && receipt.delivery !== 'owed') {
                // A counted press cannot become unsent; a confirmed read also cannot become a wait again.
                outcome = { sent: true, feedback: outcome.feedback === SENT ? SENT : recordedFeedback(receipt) };
            } else if (receipt && (outcome.retry || outcome.retryWith === flight.requestId)) {
                // The original body is no longer needed for recovery, even if HTTP returned no answer.
                outcome = { feedback: owedFeedback(receipt, repeatableForm), retry: true, recorded: true };
            }
            const feedback = outcome.stale ? { ...outcome.feedback, stale: outcome.stale } : outcome.feedback;
            if (outcome.retryWith) unsettled.set(actionId, { requestId: outcome.retryWith, anyValues: true, recorded: true, feedback });
            else if (outcome.retry) {
                const press = unsettled.get(actionId);
                press.feedback = feedback;
                if (outcome.recorded || (answer?.status === 202 && answer.body?.delivery === 'owed')) press.recorded = true;
            } else if (!once && feedback === WAITING) unsettled.set(actionId, { requestId: flight.requestId, feedback });
            else unsettled.delete(actionId);
            if (outcome.lock || (once && (outcome.sent || outcome.release))) locked.set(actionId, feedback);
            const followId = outcome.retryWith || (outcome.retry || feedback === WAITING ? flight.requestId : null);
            // A retry or recovery redelivers the earlier submission, not the draft the form now holds (#7020): name the
            // values that press carries — the ones it kept, or (after a reload) the ones the host rejoined with — so the
            // surface can show the submission that was actually sent.
            const carried = reuse ? (prior.request?.values ?? answer?.body?.values ?? null) : null;
            for (const listener of settledListeners) listener(actionId, feedback, followId, carried);
            return feedback;
        },
    };
}

// The tree as drawn now: a commit control says "Sending…" while its press is in flight (the renderer's busy label)
// and is disabled once locked. A copy: the card's own declaration is never edited.
function drawnTree(components, presses) {
    const visit = (component) => {
        if (!component || typeof component !== 'object') return component;
        const next = { ...component };
        if (COMMIT_TYPES.has(next.type)) {
            next.busy_label = next.busy_label || 'Sending…';
            if (presses.locked(next.submit?.id)) next.disabled = true;
        }
        if (Array.isArray(next.components)) next.components = next.components.map(visit);
        if (Array.isArray(next.tabs)) next.tabs = next.tabs.map((tab) => ({ ...tab, components: Array.isArray(tab?.components) ? tab.components.map(visit) : [] }));
        return next;
    };
    return (Array.isArray(components) ? components : []).map(visit);
}

/**
 * Mount one component card: `card` carries the `CardResponse` fields `{card_id, revision, components, data?,
 * submissions_summary?}`. `presses` is the card's ledger when the caller keeps it across mounts (a feed row released
 * and drawn again keeps its retry ids); `write(fn)` is the place's own DOM write (the feed keeps its reading position
 * through it); `onStale(revision)` reads a card that changed since it was drawn (none: a kept copy says it is out of
 * date). Returns `{update(card), dispose()}`; `update` draws a new revision in place.
 */
export function mountCardComponents(mount, card, { presses = createCardPresses({ cardId: card.card_id }), write = (fn) => fn(), onStale = null } = {}) {
    const componentState = {};
    const formValues = Object.create(null);
    // Only drafts first drawn empty are eligible. null marks that seed; a string is the last value left by input.
    // The mark follows the control or its retained draft, never a later declaration's default (#3769).
    const standaloneDrafts = new Map();
    const charts = new Map();
    const chartShapes = new Map();
    const scrollFades = createWidgetScrollFades(mount);
    const interactions = new AbortController();
    let current = card;
    let index = indexComponentTree(card.components);
    let disposed = false;
    const unsubscribeTheme = onThemeChange(() => charts.forEach((chart) => applyChartTheme(chart)));

    const adoptSubmissions = () => {
        const commits = index.entries.filter(({ component }) => COMMIT_TYPES.has(component.type) && component.submit?.id);
        // A fresh mount has no feedback slots. Bind the local attempt before adopt consumes its matching receipt.
        for (const { component, key } of commits) {
            const followed = presses.following(component.submit.id);
            if (followed) componentState[`feedback:${key}`] = followed;
        }
        presses.adopt(current.submissions_summary, new Set(commits.filter(({ component }) => component.submit.once === true)
            .map(({ component }) => component.submit.id)));
        const summary = Array.isArray(current.submissions_summary) ? current.submissions_summary : [];
        const latest = new Map(summary.map((entry) => [entry?.action_id, entry]));
        for (const { component, key } of commits) {
            const id = component.submit.id;
            const slot = `feedback:${key}`;
            const shown = componentState[slot];
            const recorded = shown?.requestId
                ? summary.find((entry) => entry?.action_id === id && entry.request_id === shown.requestId)
                : latest.get(id);
            const lockedFeedback = presses.lockedFeedback(id);
            if (lockedFeedback) componentState[slot] = lockedFeedback;
            else if (!presses.pending(id) && ['owed', 'delivered', 'forwarded'].includes(recorded?.delivery)) {
                const next = recorded.delivery === 'owed' && component.type === 'form' && component.submit.once !== true
                    ? (presses.retainedFormValues(id, recorded.request_id) ? OWED_FORM_MATCH : OWED_FORM)
                    : recordedFeedback(recorded);
                if (!shown || (shown === WAITING && next === SENT) || (shown.requestId && (shown.status !== 'success' || next === SENT))) {
                    componentState[slot] = next !== SENT && recorded.request_id ? { ...next, requestId: recorded.request_id } : next;
                }
            }
        }
    };
    const mountedForms = () => new Map(Array.from(mount.querySelectorAll('[data-widget-form]'), (form) => [
        form.dataset.widgetForm, { form, controls: new Map(Array.from(form.querySelectorAll('input, textarea, select, output[name]'),
            (node) => [node.getAttribute('name'), node])) },
    ]));
    const rememberFormValues = (forms) => {
        for (const [key, { form }] of forms) {
            const spec = index.byKey.get(key)?.component;
            if (spec?.type !== 'form') continue;
            formValues[key] = collectSafeFieldValues(form, spec.fields || [], { includePasswords: false });
        }
    };
    const forgetLostDrafts = (nextIndex, forms) => {
        for (const { key, component } of index.entries) {
            const next = nextIndex.byKey.get(key)?.component;
            if (submitId(component) !== submitId(next)) delete componentState[`feedback:${key}`];
            if (component.type !== 'form') continue;
            const live = forms.get(key);
            if (!sameFormDraft(component, next)) {
                delete formValues[key];
                standaloneDrafts.delete(key);
                live?.form.remove();
                continue;
            }
            for (const field of component.fields || []) {
                const name = String(field?.name || '');
                if (!name || sameFieldDraft(field, fieldByName(next, name))) continue;
                if (formValues[key]) delete formValues[key][name];
                standaloneDrafts.get(key)?.values.delete(name);
                // The shared widget patch preserves live values/options by design. An incompatible control must be new.
                live?.controls.get(name)?.remove();
            }
        }
    };
    const render = (remember = true) => {
        if (disposed) return;
        const before = mountedForms();
        if (remember) rememberFormValues(before);
        const pendingActions = new Set(index.entries.filter(({ component }) => presses.pending(submitId(component)))
            .map(({ key }) => key));
        const view = { state: { result: current.data || {} }, status: {}, componentState, formValues, pendingActions, visibleKeys: new Set() };
        const desired = document.createElement('template');
        desired.innerHTML = drawnTree(current.components, presses)
            .map((component, idx) => renderComponent(CARD_RENDER_CONTEXT, component, view, `components.${idx}`)).join('');
        patchWidgetChildren(mount, desired.content);
        const after = mountedForms();
        // On a remount the HTML parser can drop a leading newline in a textarea. Restore the draft before checking its mark.
        for (const [key, { controls }] of after) {
            for (const [name, node] of controls) {
                const saved = formValues[key]?.[name];
                if (node.tagName === 'TEXTAREA' && node !== before.get(key)?.controls.get(name) && typeof saved === 'string') {
                    node.value = saved;
                }
            }
        }
        for (const [key, marks] of standaloneDrafts) {
            const spec = index.byKey.get(key)?.component;
            if (spec?.type !== 'form' || spec.submit?.id !== marks.action) {
                standaloneDrafts.delete(key);
                continue;
            }
            for (const [name, entered] of marks.values) {
                const node = after.get(key)?.controls.get(name);
                const value = entered ?? '';
                const kept = node && node === before.get(key)?.controls.get(name)
                    ? node.value === value
                    : keepsDraft(formValues[key], name, value) && (!node || node.value === value);
                if (!kept) marks.values.delete(name);
            }
            if (!marks.values.size) standaloneDrafts.delete(key);
        }
        for (const [key, { controls }] of after) {
            const spec = index.byKey.get(key)?.component;
            if (spec?.type !== 'form') continue;
            let marks = standaloneDrafts.get(key);
            for (const [name, node] of controls) {
                const field = fieldByName(spec, name);
                // A remounted draft can itself be empty. That does not make it a fresh, empty field.
                if (!textDraftField(field) || node.value !== '' || node === before.get(key)?.controls.get(name)
                        || Object.prototype.hasOwnProperty.call(formValues[key] || {}, name)
                        || String(field.default ?? '') !== '') continue;
                if (!marks) standaloneDrafts.set(key, marks = { action: spec.submit?.id, values: new Map() });
                marks.values.set(name, null);
            }
        }
        syncWidgetCharts(mount, charts, chartShapes);
        scrollFades.sync();
    };
    // A retry or recovery redelivers the earlier submission, not the draft the form now holds (#7020): put the values
    // that press carried back into the fields, so the value shown and the value sent agree and "Sent" never labels a
    // draft the host never received. A password is never written back.
    const restoreCarriedValues = (key, carried) => {
        const spec = index.byKey.get(key)?.component;
        if (spec?.type !== 'form' || carried == null || typeof carried !== 'object') return;
        const { controls } = mountedForms().get(key) || {};
        if (!controls) return;
        const saved = { ...(formValues[key] || {}) };
        for (const [name, value] of Object.entries(carried)) {
            const type = fieldType(fieldByName(spec, name));
            if (type === 'password') continue;
            saved[name] = value;
            const node = controls.get(name);
            if (!node) continue;
            if (type === 'checkbox') node.checked = Boolean(value);
            else node.value = value == null ? '' : String(value);
        }
        formValues[key] = saved;
    };
    const unsubscribePresses = presses.onSettled((actionId, feedback, followId, carried) => {
        if (disposed) return;
        const currentEntries = index.entries.filter(({ component }) => submitId(component) === actionId);
        if (!currentEntries.length) return;
        for (const { key } of currentEntries) {
            componentState[`feedback:${key}`] = followId ? { ...feedback, requestId: followId }
                : feedback.stale && !onStale ? KEPT_STALE : feedback;
            if (carried != null) restoreCarriedValues(key, carried);
        }
        write(render);
        if (feedback.stale && onStale) onStale(feedback.stale);
    });
    const send = (key, values) => {
        const spec = index.byKey.get(key)?.component;
        const actionId = submitId(spec);
        if (disposed || !actionId || presses.pending(actionId) || presses.locked(actionId)) return;
        const revision = Number(current.revision) || undefined;
        const draft = standaloneDrafts.get(key);
        const marks = draft?.action === actionId ? draft.values : null;
        const entered = values ? (spec.fields || []).filter((field) => typedField(spec, field)).map((field) => String(field.name))
            .filter((name) => typeof values[name] === 'string' && values[name].trim()
                && keepsDraft(values, name, marks?.get(name))) : null;
        delete componentState[`feedback:${key}`];
        const pressing = presses.press(actionId, { values, entered, once: spec.submit.once === true, revision });
        write(render);
        return pressing;
    };
    const listen = (type, handler) => mount.addEventListener(type, handler, { signal: interactions.signal });
    listen('submit', (event) => {
        const form = event.target.closest('[data-widget-form]');
        if (!form) return;
        event.preventDefault();
        const key = form.dataset.widgetForm || '';
        const spec = index.byKey.get(key)?.component;
        if (spec) send(key, collectSafeFieldValues(form, spec.fields || []));
    });
    listen('click', (event) => {
        const button = event.target.closest('button');
        if (!button || button.disabled) return;
        if (button.dataset.widgetAction) send(button.dataset.widgetAction, null);
        else if (button.dataset.widgetTabKey) {
            componentState[button.dataset.widgetTabKey] = Number(button.dataset.widgetTabIdx || 0);
            write(render);
        }
    });
    // Editing a proposal changes the submitted value, not the provenance of its draft.
    const markTyped = (event) => {
        const field = event.target;
        if (!field?.matches?.('input, textarea') || field.disabled) return;
        const name = field.name || field.getAttribute('name') || '';
        const form = name ? field.closest?.('[data-widget-form]') : null;
        if (!form) return;
        const key = form.dataset.widgetForm || '';
        const spec = index.byKey.get(key)?.component;
        const marks = standaloneDrafts.get(key);
        if (marks?.values.has(name) && marks.action === spec?.submit?.id && typedField(spec, fieldByName(spec, name))) {
            marks.values.set(name, field.value);
        }
    };
    listen('input', markTyped);
    listen('change', markTyped);
    mount.replaceChildren();
    adoptSubmissions();
    render();
    return {
        update(next) {
            if (disposed) return;
            const nextIndex = indexComponentTree(next.components);
            const forms = mountedForms();
            rememberFormValues(forms);
            forgetLostDrafts(nextIndex, forms);
            current = next;
            index = nextIndex;
            adoptSubmissions();
            render(false);
        },
        dispose() {
            if (disposed) return;
            disposed = true;
            unsubscribePresses();
            interactions.abort();
            scrollFades.dispose();
            unsubscribeTheme();
            charts.forEach((chart) => chart.destroy());
            charts.clear();
        },
    };
}

/** Keep a component card on the Widgets page (`POST`) or take it off (`DELETE`): `{ok, error?}`. */
export async function setCardPinned(cardId, pinned) {
    try {
        const response = await apiFetch(`/api/cards/${encodeURIComponent(cardId)}/pin`, { method: pinned ? 'POST' : 'DELETE' });
        const body = await response.json().catch(() => ({}));
        return response.ok ? { ok: true, ...body } : { ok: false, error: body.error || `HTTP ${response.status}`, reason: body.reason_code || '' };
    } catch (error) {
        return { ok: false, error: error?.message || String(error) };
    }
}

/** A kept card on the Widgets page (a `pinned_card` tab of skill `_cards`): the same host, presses to `card:` with the
 *  revision it was kept at (a card replaced since says the copy is out of date). */
export function mountPinnedCard(mount, tab) {
    const render = tab.render || {};
    // A kept copy hears no `card_state`, so it never shows a wait whose end it could not see: `Sent ✓`, as before.
    const post = async (body) => {
        const answer = await postCardDecision(body);
        return answer?.body?.reason_code === 'awaiting_recipient_read' ? { ...answer, body: { ...answer.body, reason_code: '' } } : answer;
    };
    const mounted = mountCardComponents(mount, { card_id: tab.tab_id, revision: Number(tab.revision) || 1,
        components: render.components, data: render.data }, { presses: createCardPresses({ cardId: tab.tab_id, post }) });
    return () => mounted.dispose();
}
