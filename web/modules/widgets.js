import { bindPageHeader, renderPageHeader } from './page_header.js';
import {
    classifyWidgetJobStatus,
    isRetryableWidgetError,
    readWidgetJobStatus,
    boundedNumber,
    withWidgetRequestTimeout,
} from './widget_job.js';
import { getPath } from './widget_chart.js';
import { applyChartTheme, onThemeChange } from './theme_palette.js';
import { boardFrameGeometry, mountModuleWidget, mountRouteIframeWidget, setFrameHeight } from './widget_module.js';
import { SHELL_ICONS } from './page_icons.js';
import { placeMount } from './place_window.js';
import {
    planWidgetListPatch, requestWidgetCards, requestWidgetListPayload, widgetKey,
    widgetListRequests, widgetTabsSignature,
} from './widget_list.js';
import {
    bindWidgetCardMenus,
    effectiveStartMode,
    fitWidgetCardBody,
    isFramedWidget,
    isRetainedWidget,
    renderWidgetCardParts,
    renderWidgetContributionGroup,
    renderWidgetFacade,
    setWidgetCardNote,
    syncWidgetCardControls,
    syncWidgetCardMore,
    WIDGET_START_MODES,
    widgetCodeHoldKey,
    widgetStartsOnShow,
    withWidgetStartMode,
} from './widget_card.js';
import {
    bindWidgetCardReorder, cancelWidgetCardCarry, createWidgetWidths, mergeWidgetOrder, moveWidgetKey, normalizeWidgetOrder,
    sortTabsByWidgetOrder, widgetMoveIndex, widgetPlaceWords,
} from './widget_reorder.js';
import { apiClient, apiFetch, extensionRoutePath, extensionRoutePrefix } from './api_client.js';
import { fmt, tx } from './i18n.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { collectSafeFieldValues, downloadViaHostBridge } from './ui_helpers.js';
import { getContributions, widgetCardOf } from './contributions.js';
import { mountPinnedCard, setCardPinned } from './card_components.js';
import { getHolds, HELD_LINES, settleAfterFrameLoad } from './holds.js';
import { bindScrollFade } from './scroll_fade.js';
import { clearLeft, openCardMemory } from './widget_memory.js';
import {
    actionFeedbackOf, createWidgetScrollFades, filenameFromWidgetUrl, indexComponentTree, patchWidgetChildren, renderComponent, syncWidgetCharts,
} from './widget_render.js';

export {
    WIDGET_BOARD_FRAME_BORDER_RESERVE,
    WIDGET_FRAME_BORDER_RESERVE,
    WIDGET_FRAME_DEFAULT_HEIGHT,
    WIDGET_FRAME_MAX_HEIGHT,
} from './widget_module.js';
export { endReplacedCardSession } from './widget_memory.js';

function pageTemplate() {
    return `
        <section class="page app-page-glass" id="page-widgets">
            ${renderPageHeader({ page: 'widgets', named: false })}
            <div class="widgets-scroll">
                <div id="widgets-list-error" class="skills-load-error" hidden><span data-widget-list-error></span> <button type="button" class="btn btn-default btn-sm" data-widget-list-retry>Retry</button></div>
                <div id="widgets-list" class="widgets-list"></div>
                <div class="widgets-arrange-status ui-status" data-tone="neutral" data-widget-arrange-status role="status" aria-live="polite"></div>
            </div>
        </section>
    `;
}

// One card: its head (title; a framed card's status and Start; the menu and the move grip), its body (the frame or
// the host-drawn components), the line that shows what an owner height keeps out of view (Show all / Back), the foot
// a finger adjusts it from (Done; shown on the one card being adjusted), and its right edge (width), bottom edge
// (height; the foot's grip) and corner (both).
function renderCardHtml(tab, contributionVisibility = null) {
    // The card's own title names it; the skill's id is no owner word, so only a card kept from the chat says where from.
    const title = tab.title || tab.tab_id || tab.skill;
    const subtitle = tab.pinned_card ? '<span class="widgets-card-source">kept from the chat</span>' : '';
    const span = Number(tab.span || tab.grid_span || 1);
    const spanClass = span >= 2 ? ' widgets-card-span-2' : '';
    const framed = isFramedWidget(tab) && !tab.pinned_card ? ' data-widget-framed' : '';
    const { run, menu } = renderWidgetCardParts(tab, { contributionVisibility: contributionVisibility?.(tab.skill) || [] });
    return `
        <article class="ui-card widgets-card${spanClass}" data-widget-key="${escapeHtml(widgetKey(tab))}"${framed}>
            <div class="widgets-card-head">
                <div class="widgets-card-title">
                    <strong data-i18n-authored>${escapeHtml(title)}</strong>
                    ${subtitle}
                </div>
                <div class="widgets-card-controls">
                    ${run ? `<div class="widgets-card-run">${run}</div>` : ''}
                    <div class="widgets-card-tools">
                        ${menu}
                        <button class="btn btn-ghost btn-sm widgets-card-drag" type="button" data-widget-reorder-handle title="Move widget: drag or use arrow keys" aria-label="Move widget: drag or use arrow keys">${SHELL_ICONS.grip}</button>
                    </div>
                </div>
            </div>
            <div class="widgets-card-body" data-widget-mount></div>
            <div class="widgets-card-more" data-widget-more hidden><button type="button" class="btn btn-default btn-sm" data-widget-expand aria-expanded="false"></button></div>
            <div class="widgets-card-adjust"><button type="button" class="btn btn-default btn-sm" data-widget-adjust-done>Done</button></div>
            <button class="widgets-card-resize" type="button" data-widget-resize-handle title="Resize width: drag or use arrow keys" aria-label="Resize width: drag or use arrow keys"></button>
            <button class="widgets-card-edge" type="button" data-widget-height-handle title="Resize widget: drag; arrow keys change height" aria-label="Resize widget: drag; arrow keys change height"></button>
            <span class="widgets-card-corner" data-widget-corner-handle aria-hidden="true" title="Resize width and height: drag"></span>
        </article>
        `;
}

// Full paint — only for a list that has no cards yet.
function renderShell(host, tabs, contributionVisibility = null) {
    if (!tabs.length) {
        host.innerHTML = '<p class="ui-empty">No optional widgets yet. Enable a skill with a widget in Extensions to add one.</p>';
        return;
    }
    host.innerHTML = tabs.map((tab) => renderCardHtml(tab, contributionVisibility)).join('');
}

function createCardElement(tab, contributionVisibility = null) {
    const template = document.createElement('template');
    template.innerHTML = renderCardHtml(tab, contributionVisibility).trim();
    return template.content.firstElementChild;
}

// Why a read or a save of the board failed: the page's own reason translates, a server's answer stays as it said it.
const reasonOf = (error) => (error?.status === undefined ? tx(error?.message || error) : error.message || `HTTP ${error.status}`);
const widgetDisposers = new Map();
// key → settle promise of an ordered stop still waiting for the child's
// acknowledgement (its frame is still in the card until then).
const widgetDisposing = new Map();
// key → the mount in flight for it, `{card, isCurrent, promise}`: one per key;
// a second request for the same card joins it (`mountTrackedTab`).
const widgetMounting = new Map();
const widgetMountControllers = new Set();
const widgetMessageHandlers = new Set();
const widgetSessionState = new Map();
/** A placement that left its page's list keeps no declarative session state for its return (the eviction
 *  `patchWidgetCards` makes for a board card); call it after the mount's disposer wrote its last snapshot. */
export const forgetWidgetSessionState = (key) => { widgetSessionState.delete(key); };
// The start ledger (holds.js) keeps two facts for a framed card on this device:
// the owner's Stop (`board:<key>`, until Start or a launch-policy change to Auto /
// Keep running) and a start of its code the page did not outlive
// (`widgetCodeHoldKey`, at its revision). Either shows the facade instead
// of starting the card by itself.
const holds = getHolds();
const stopHoldKey = (tab) => `board:${widgetKey(tab)}`;
let widgetsWsBridgeBound = false;
// What the page knows of each framed card's geometry in this page session is what its frame's reports said, at the
// card's revision (widget_frame.js): the last content height (`natural`), so a remount — returning to Widgets, Start
// again — stands at it at once; the window it was last measured in (`at`, 0 once said in two more than a pixel apart:
// the content's own, `frameCatch`); the stop made there (`held`, the extra the document keeps asking for); and
// the extra of the echo that height follows (`echoed`). The next document starts from it (`frameRequest`): it stands
// on the stop, goes on from a growth left unfinished, or measures anew. Natural height and Reset forget all of it but
// the content's own height (`fitCard`), a card that leaves the list all of it (`dropCard`). Beside it, the refit of the
// frame mounted now, which re-applies the card's geometry when the owner changes its height or Show all, and alone
// writes that memory: a changed card's frame loses it, so a frame still stopping writes nothing. The frame's own
// memory is not kept: a remount is a new document.
const frameNatural = new Map();
const frameRefits = new Map();
export function frameFitAfter(known, next) {
    if (!known || known.held || next.held || known.natural !== next.natural) return next;
    return { ...next, at: Math.abs(next.at - known.at) > 1 ? 0 : next.at };
}
// What a card's next document starts from (widget_frame.js `asked`), as that memory keeps it.
export function frameRequest(fit) {
    return fit && { height: fit.natural, window: fit.at, echoed: fit.echoed || 0, held: fit.held || 0 };
}
// The content's own height (0: none known): one said in two windows and not a stop. A document that follows its
// window says a new height in every window, so one height said in one window says nothing about any other.
export function frameCatch(fit) {
    return fit && !fit.held && fit.at === 0 ? fit.natural : 0;
}
// The frame policy of one framed card for its mount (`board` of widget_module.js), set by initWidgets; `starting`
// is the ledger write the mount calls as its frame gets its document.
let boardFrameOf = () => null;

async function callWidgetRoute(tab, spec, values, signal) {
    const method = String(spec.method || 'GET').toUpperCase();
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(values || {})) {
        params.set(key, String(value ?? ''));
    }
    const noBody = method === 'GET' || method === 'HEAD';
    const url = extensionRoutePath(tab.skill, spec.route || spec.api_route, noBody ? params : null);
    if (!url) throw new Error('invalid widget route');
    const init = noBody
        ? { method, signal }
        : {
            method,
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(values || {}),
            signal,
        };
    try {
        const resp = await apiFetch(url, init);
        const contentType = resp.headers.get('content-type') || '';
        const data = contentType.includes('application/json')
            ? await resp.json().catch(() => ({}))
            : { text: await resp.text() };
        if (!resp.ok || data?.error || data === null) {
            const error = new Error(data?.error || `HTTP ${resp.status}`);
            error.status = resp.status;
            error.answer = resp.ok ? data : null;
            error.retryable = resp.status === 408 || resp.status === 429 || (resp.status >= 500 && resp.status <= 599);
            throw error;
        }
        return data;
    } catch (error) {
        if (error?.name === 'TypeError' && typeof error.retryable !== 'boolean') error.retryable = true;
        throw error;
    }
}

// A kanban card's drag carries a type of its own, new at each dragstart: an engine shows a drag's types (never its data)
// while it passes over a column, so the type alone proves which gesture it is (#5036).
const KANBAN_CARD_TYPE = 'application/x-ouroboros-kanban-card';
let kanbanGestures = 0;

// `input` (a living card showing this widget in a message: `show_card(widget={..., input})`) gives the
// widget's form fields of the same names their first values; what the owner typed in this page session wins.
// `card` ({ skill, tab_id, revision }: the tab that card names, the revision of the body drawn) gives the mount that
// card's memory (widget_memory.js), which all its open copies share: this one opens with what is there and tells it what
// is typed here and what the requests of its own bring. Without `card` all of a mount is kept under its tab's key.
export async function mountDeclarativeWidget(mount, tab, render, { input = null, card = null } = {}) {
    // A new mount is a real lifecycle boundary, including password lifetime.
    // In-place reconciliation applies only while this mounted owner is alive.
    mount.replaceChildren();
    const components = Array.isArray(render.components) ? render.components : [];
    const { entries: componentEntries, byKey: componentByKey } = indexComponentTree(components);
    const componentSpec = (key) => componentByKey.get(key)?.component || null;
    // Where the declaration renders (widget_render.js): this card's own skill routes.
    const renderContext = { routePath: (route, params) => extensionRoutePath(tab.skill, route, params),
        routePrefix: extensionRoutePrefix(tab.skill) };
    const persistenceKey = widgetKey(tab);
    const memory = card && openCardMemory(tab, { ...card, input }, render, card.revision);
    const saved = memory || widgetSessionState.get(persistenceKey) || {};
    const state = { ...(saved.state || {}) };
    const status = { ...(saved.status || {}) };
    const formValues = { ...(saved.formValues || {}) };
    if (input && typeof input === 'object') componentEntries.forEach(({ component, key }) => {
        if (component.type !== 'form') return;
        const first = (component.fields || []).filter((field) => Object.hasOwn(input, field?.name || ''));
        formValues[key] = { ...Object.fromEntries(first.map(({ name }) => [name, input[name]])), ...formValues[key] };
    });
    const componentState = { ...(saved.componentState || {}) };
    const shown = { state, status, componentState };
    const timers = new Set();
    const controllers = new Set();
    const chartInstances = new Map();
    const chartShapes = new Map();
    const scrollFades = createWidgetScrollFades(mount);
    const eventSources = new Map();
    const activePolls = new Set();
    const activeJobs = new Set();
    const autoStarted = new Set();
    const messageHandlers = new Set();
    const subscribed = new Set();
    const pendingActions = new Set();
    const interactions = new AbortController();
    controllers.add(interactions);
    let disposed = false;

    // Re-tint the charts this mount already owns. They keep their instances, so
    // the plotted data and the reuse shape in chartShapes both survive; only the
    // chrome colours move. Released by dispose(), the same owner that destroys them.
    const unsubscribeTheme = onThemeChange(() => {
        if (disposed) return;
        chartInstances.forEach((chart) => applyChartTheme(chart));
    });

    const runsJobs = (spec) => spec?.job === true || spec?.mode === 'job';
    const actionFeedback = (key, ...said) => { componentState[`feedback:${key}`] = actionFeedbackOf(...said); };

    const downloadWidgetFile = async (url, filename) => {
        const resolvedUrl = new URL(url, window.location.origin);
        const expectedPrefix = extensionRoutePrefix(tab.skill);
        if (resolvedUrl.origin !== window.location.origin || !resolvedUrl.pathname.startsWith(expectedPrefix)) {
            throw new Error('download URL is outside this widget extension');
        }
        const safeName = filenameFromWidgetUrl(resolvedUrl.toString(), filename || 'download');
        return downloadViaHostBridge(resolvedUrl.pathname + resolvedUrl.search, safeName, { fetchOptions: { credentials: 'include' } });
    };

    const schedule = (fn, delay) => {
        if (disposed) return null;
        const timer = setTimeout(() => {
            timers.delete(timer);
            fn();
        }, delay);
        timers.add(timer);
        return timer;
    };
    const dispose = () => {
        if (disposed) return;
        const jobTargets = new Set(componentEntries.filter(({ key }) => componentState[`job:${key}`])
            .map(({ component }) => component.target || 'result'));
        for (const [record, feedback] of Object.entries(componentState)) {
            if (!record.startsWith('feedback:') || feedback.status !== 'loading') continue;
            const key = record.slice('feedback:'.length);
            if (componentState[`job:${key}`]) continue;
            actionFeedback(key, 'error', { error: 'No result received before this widget was closed.' }, true);
            const spec = componentSpec(key);
            const target = spec?.target || 'result';
            const waited = spec && status[target] === 'loading' && !jobTargets.has(target);
            if (waited) status[target] = 'error';
            memory?.said(key, shown, waited ? target : '', null);
        }
        remember();
        memory?.closed();
        disposed = true;
        unsubscribeTheme();
        scrollFades.dispose();
        controllers.forEach((controller) => controller.abort());
        controllers.clear();
        chartInstances.forEach((chart) => chart.destroy());
        chartInstances.clear();
        chartShapes.clear();
        eventSources.forEach((source) => source.close());
        eventSources.clear();
        timers.forEach((timer) => clearTimeout(timer));
        timers.clear();
        activePolls.clear();
        activeJobs.clear();
        pendingActions.clear();
        messageHandlers.forEach((handler) => widgetMessageHandlers.delete(handler));
        messageHandlers.clear();
        subscribed.clear();
    };
    const callRoute = async (spec, values) => {
        if (disposed) throw new Error('widget disposed');
        const controller = new AbortController();
        controllers.add(controller);
        try {
            return await withWidgetRequestTimeout(
                (signal) => callWidgetRoute(tab, spec, values, signal),
                controller,
            );
        } finally {
            controllers.delete(controller);
        }
    };
    const rememberFormValues = () => {
        mount.querySelectorAll('[data-widget-form]').forEach((form) => {
            const key = form.dataset.widgetForm || '';
            const spec = componentSpec(key);
            if (!spec) return;
            formValues[key] = collectSafeFieldValues(form, spec.fields || [], { includePasswords: false });
        });
    };
    const endJob = (key, outcome, answer) => {
        const target = componentSpec(key).target || 'result';
        state[target] = answer;
        status[target] = outcome;
        delete componentState[`job:${key}`];
        activeJobs.delete(key);
        actionFeedback(key, outcome, answer);
    };
    // What the server said last of a job stands on the job itself (`outcome`), one object for the copies of a card and
    // their record, so it ends the job in each of them, whichever asked: also in one whose own asking failed (`left`),
    // unless its error has given way to something newer.
    const settleJobs = () => componentEntries.forEach(({ component, key }) => {
        const left = componentState[`left:${key}`];
        const job = componentState[`job:${key}`] || (left?.error === state[component.target || 'result'] ? left?.job : null);
        if (job?.outcome) endJob(key, ...job.outcome);
    });
    // Without a card the last mount drawn or closed is kept as it is; a card's memory hears of each thing as it comes.
    const remember = () => {
        rememberFormValues();
        settleJobs();
        if (!memory) widgetSessionState.set(persistenceKey, {
            state: { ...state },
            status: { ...status },
            formValues: { ...formValues },
            componentState: { ...componentState },
        });
    };
    // One field as the owner has just left it, a clearing too; never a password.
    const keepTyped = ({ target }) => {
        const form = target.closest('[data-widget-form]');
        if (!form) return;
        const key = form.dataset.widgetForm || '';
        const fields = (componentSpec(key)?.fields || []).filter((field) => field?.name === target.getAttribute('name'));
        memory.typed(key, collectSafeFieldValues(form, fields, { includePasswords: false }));
    };
    // The part `key` has its answer in `target`, or a failure; `fields`: only these of it are new (`said` in widget_memory.js).
    const said = (key, fields, target = componentSpec(key)?.target || 'result') => {
        if (disposed) return;
        memory?.said(key, shown, target, fields, runsJobs(componentSpec(key)));
        renderAll();
    };
    // A person starts something here.
    const started = (key) => {
        memory?.asked(key);
        memory?.turned(componentState, true);
    };
    const startPoll = (key, byHand = false) => {
        if (disposed || activePolls.has(key)) return;
        const spec = componentSpec(key);
        if (!spec) return;
        const target = spec.target || 'result';
        const maxTicks = boundedNumber(spec.max_ticks, 20, 1, 100);
        const intervalMs = boundedNumber(spec.interval_ms, 2000, 1000, 30000);
        let ticks = 0;
        activePolls.add(key);
        if (byHand) started(key);
        const poll = async () => {
            if (disposed) return;
            ticks += 1;
            // SWR (v6.71.0): 'loading' only when there is nothing to show yet;
            // a background refetch keeps the content and shows a thin indicator.
            const hadData = state[target] !== undefined;
            status[target] = hadData ? 'refreshing' : 'loading';
            memory?.asked(key);
            renderAll();
            try {
                state[target] = await callRoute(spec, {});
                if (disposed) return;
                status[target] = 'success';
            } catch (err) {
                // SWR: a failed background refetch keeps the stale content —
                // only the status reports the error; a failed FIRST load still
                // surfaces the error payload (there is nothing else to show).
                if (!hadData) state[target] = { error: err.message || String(err) };
                status[target] = 'error';
            }
            const stopValue = getPath(state[target], spec.stop_path || '', undefined);
            if (ticks < maxTicks && String(stopValue) !== String(spec.stop_value ?? 'done')) {
                schedule(poll, intervalMs);
            } else {
                activePolls.delete(key);
            }
            said(key, status[target] === 'error' ? [] : undefined);
        };
        poll();
    };
    // A job's progress is fed by two writers — the status poll and the WS
    // subscription. Keep the percent monotonic per job so a stale poll tick or an
    // out-of-order WS event can never move the bar backward. Resets when the job id
    // changes. The percent key is whatever the progress component(s) read
    // (`value_key`), so this works regardless of the skill's field name.
    const progressValueKeys = (() => {
        const keys = [];
        for (const { component: c } of componentEntries) {
            if (String(c?.type || '') !== 'progress') continue;
            const k = String(c.path || c.value_key || 'progress');
            if (k && !k.includes('.') && !keys.includes(k)) keys.push(k);
        }
        return keys.length ? keys : ['progress_pct', 'progress'];
    })();
    const clampMonotonicProgress = (target, jobId, nextObj) => {
        if (!nextObj || typeof nextObj !== 'object') return nextObj;
        let pctKey = '';
        let pct;
        for (const k of progressValueKeys) {
            if (typeof nextObj[k] === 'number' && Number.isFinite(nextObj[k])) { pct = nextObj[k]; pctKey = k; break; }
        }
        if (pctKey === '') return nextObj;
        const stateKey = `progress-clamp:${target}`;
        // As far as this copy of a card or another one has seen this job come.
        const seen = [componentState[stateKey], memory?.progress(target)].filter((prev) => prev?.jobId === jobId);
        nextObj[pctKey] = Math.max(pct, ...seen.map((prev) => prev.pct));
        componentState[stateKey] = { jobId, pct: nextObj[pctKey] };
        return nextObj;
    };

    const startJobPoll = (key, job) => {
        if (disposed || activeJobs.has(key)) return;
        const spec = componentSpec(key);
        if (!spec) return;
        const target = spec.target || 'result';
        const statusRoute = spec.status_route || spec.job_status_route || 'status';
        const intervalMs = boundedNumber(spec.interval_ms, 2000, 1000, 30000);
        const maxTicks = boundedNumber(spec.max_ticks, 240, 1, 1000);
        let ticks = 0;
        activeJobs.add(key);
        componentState[`job:${key}`] = job;
        const pollJob = async () => {
            if (disposed) return;
            ticks += 1;
            // An answer another copy got ends the job at the next drawing (`settleJobs`): it is not asked for again, and
            // nothing that comes later, a refusal or an older `running`, undoes it. The card hears of this copy's own.
            let show = renderAll;
            const tell = (fields) => { show = () => said(key, fields); };
            if (!job.outcome) try {
                const data = await callRoute({ route: statusRoute, method: 'GET' }, { job_id: job.job_id });
                if (disposed) return;
                const kind = job.outcome ? '' : classifyWidgetJobStatus(readWidgetJobStatus(data));
                if (kind) tell(kind === 'pending' ? [...Object.keys(data), 'job_id'] : undefined);
                if (kind === 'success') job.outcome = ['success', data.result && typeof data.result === 'object' ? data.result : data];
                if (kind === 'failure') job.outcome = ['error', { error: data.error || 'job failed' }];
                if (kind === 'invalid') throw new Error('invalid job status response');
                if (kind === 'pending') {
                    // Merge the whole flat status payload so the renderer's value_key
                    // (e.g. `progress_pct`) is surfaced — cherry-picking `data.progress`
                    // dropped the percent and broke the poll fallback when WS hiccuped.
                    state[target] = clampMonotonicProgress(target, job.job_id, {
                        ...(state[target] || {}),
                        ...data,
                        job_id: job.job_id,
                    });
                    status[target] = 'loading';
                    actionFeedback(key, 'loading', data);
                    if (ticks >= maxTicks) throw new Error('job timed out waiting for result');
                }
            } catch (err) {
                if (disposed) return;
                const error = { error: err.message || String(err) };
                // A job that ended with an `error` of its own is thrown as well (`callWidgetRoute`): the server's word still.
                const over = ['success', 'failure'].includes(classifyWidgetJobStatus(readWidgetJobStatus(err.answer)));
                if (over && !job.outcome) {
                    job.outcome = ['error', error];
                    tell();
                }
                if (!job.outcome && isRetryableWidgetError(err) && ticks < maxTicks) {
                    // Keep the durable job id and any useful progress while a
                    // transient transport/server failure is retried.
                    status[target] = 'loading';
                    actionFeedback(key, 'loading', componentState[`feedback:${key}`], true);
                } else if (!job.outcome) {
                    componentState[`left:${key}`] = { job, error };
                    endJob(key, 'error', error);
                    tell();
                }
            }
            settleJobs();
            show();
            // Its own job alone keeps it going: the form may be waiting for its next run by now.
            if (componentState[`job:${key}`] === job) schedule(pollJob, intervalMs);
        };
        pollJob();
    };
    const runAction = async (key, values) => {
        const spec = componentSpec(key);
        if (disposed || !spec || spec.disabled || pendingActions.has(key) || activeJobs.has(key)) return;
        const target = spec.target || 'result';
        pendingActions.add(key);
        delete componentState[`left:${key}`];
        started(key);
        status[target] = 'loading';
        actionFeedback(key, 'loading');
        renderAll();
        try {
            const data = await callRoute(spec, values);
            if (disposed) return;
            if (runsJobs(spec)) {
                const jobId = data.job_id || data.id;
                if (!jobId) throw new Error('job response missing job_id');
                state[target] = { job_id: jobId, message: data.message || 'Job started.' };
                status[target] = 'loading';
                actionFeedback(key, 'loading', state[target]);
                startJobPoll(key, { job_id: jobId });
            } else {
                state[target] = data;
                status[target] = 'success';
                actionFeedback(key, 'success', data);
            }
        } catch (err) {
            if (disposed) return;
            state[target] = { error: err.message || String(err) };
            status[target] = 'error';
            actionFeedback(key, 'error', state[target]);
        } finally {
            if (!disposed) {
                pendingActions.delete(key);
                said(key);
            }
        }
    };
    const moveCard = async (board, cardId, columnId) => {
        const key = board.dataset.widgetKanbanKey || '';
        const spec = componentSpec(key);
        const route = board.dataset.widgetKanbanRoute || '';
        const pendingKey = `kanban:${key}`;
        if (disposed || !spec || !route || !cardId || !columnId || pendingActions.has(pendingKey)) return;
        const target = spec.target || 'result';
        pendingActions.add(pendingKey);
        started(key);
        status[target] = 'loading';
        actionFeedback(key, 'loading');
        renderAll();
        try {
            const data = await callRoute({ route, method: spec.on_move?.method || 'POST' }, { card_id: cardId, column_id: columnId });
            if (disposed) return;
            state[target] = data;
            status[target] = 'success';
            actionFeedback(key, 'success', data);
        } catch (err) {
            if (disposed) return;
            state[target] = { error: err.message || String(err) };
            status[target] = 'error';
            actionFeedback(key, 'error', state[target]);
        } finally {
            if (!disposed) {
                pendingActions.delete(pendingKey);
                said(key);
            }
        }
    };
    const renderAll = () => {
        if (disposed) return;
        remember();
        const visibleKeys = new Set();
        const view = { state, status, componentState, formValues, pendingActions, visibleKeys };
        const desired = document.createElement('template');
        desired.innerHTML = components.map((component, idx) => renderComponent(renderContext, component, view, `components.${idx}`)).join('');
        patchWidgetChildren(mount, desired.content);
        syncWidgetCharts(mount, chartInstances, chartShapes);
        scrollFades.sync();
        visibleKeys.forEach((key) => {
            const component = componentSpec(key);
            if (!component) return;
            if (String(component.type || '') === 'poll' && component.auto_start === true && !autoStarted.has(key)) {
                autoStarted.add(key);
                queueMicrotask(() => startPoll(key));
            }
            if (runsJobs(component)) {
                const job = componentState[`job:${key}`];
                // Unless it ends before that turn comes.
                if (job) queueMicrotask(() => {
                    if (componentState[`job:${key}`] === job) startJobPoll(key, memory ? job : { job_id: job.job_id });
                });
            }
            if (String(component.type || '') !== 'stream' || eventSources.has(key)) return;
            const url = extensionRoutePath(tab.skill, component.route || component.api_route, new URLSearchParams());
            if (!url || typeof EventSource === 'undefined') return;
            const target = component.target || 'result';
            const source = new EventSource(url);
            eventSources.set(key, source);
            status[target] = 'loading';
            source.onmessage = (event) => {
                if (disposed) return;
                try {
                    state[target] = JSON.parse(event.data);
                } catch {
                    state[target] = { text: event.data || '' };
                }
                status[target] = 'success';
                said(key);
            };
            source.onerror = () => {
                if (disposed) return;
                status[target] = 'error';
                said(key, []);
            };
        });
        visibleKeys.forEach((key) => {
            const component = componentSpec(key);
            if (!component || String(component.type || '') !== 'subscription' || subscribed.has(key)) return;
            const event = String(component.event || component.message_type || '').trim();
            const prefix = String(tab.ws_prefix || '').trim();
            if (!event || !prefix) return;
            const expectedType = `${prefix}${event}`;
            const target = component.target || 'result';
            const handler = (msg) => {
                if (disposed || msg?.type !== expectedType) return;
                const data = msg.data || {};
                // Same monotonic guard as the poll writer: an out-of-order WS event
                // must not rewind the bar.
                state[target] = clampMonotonicProgress(target, data.job_id || '', { ...data });
                status[target] = 'success';
                said(key);
            };
            subscribed.add(key);
            messageHandlers.add(handler);
            widgetMessageHandlers.add(handler);
        });
    };
    // One binding per mount: preserved nodes must not acquire another handler
    // on every data tick. The mount's disposer aborts all delegated listeners.
    const listen = (event, handler) => mount.addEventListener(event, handler, { signal: interactions.signal });
    if (memory) listen('input', keepTyped);
    listen('submit', (event) => {
        const form = event.target.closest('[data-widget-form]');
        if (!form) return;
        event.preventDefault();
        const key = form.dataset.widgetForm || '';
        const spec = componentSpec(key);
        if (spec) runAction(key, collectSafeFieldValues(form, spec.fields || []));
    });
    listen('click', async (event) => {
        const button = event.target.closest('button');
        if (!button || button.disabled) return;
        if (button.dataset.widgetAction) {
            const key = button.dataset.widgetAction;
            runAction(key, componentSpec(key)?.body || {});
        } else if (button.dataset.widgetPoll) {
            startPoll(button.dataset.widgetPoll, true);
        } else if (button.dataset.widgetTabKey) {
            componentState[button.dataset.widgetTabKey] = Number(button.dataset.widgetTabIdx || 0);
            memory?.turned(componentState);
            renderAll();
        } else if (button.dataset.widgetDownloadUrl) {
            event.preventDefault();
            const key = button.closest('[data-widget-component]')?.dataset.widgetComponent || '';
            const pendingKey = `download:${key}`;
            if (pendingActions.has(pendingKey)) return;
            pendingActions.add(pendingKey);
            clearLeft(shown, key);
            actionFeedback(key, 'loading');
            memory?.asked(key);
            renderAll();
            let target = '';
            try {
                const receipt = await downloadWidgetFile(button.dataset.widgetDownloadUrl, button.dataset.widgetDownloadFilename || 'download');
                if (disposed) return;
                if (receipt?.ok) actionFeedback(key, 'success', { message: 'Download requested.' }, true);
                else if (receipt?.degraded === 'copy-link') actionFeedback(key, 'warning', { message: 'Download unavailable. Link copied.' }, true);
                else actionFeedback(key, 'error', { error: receipt?.error || 'Download failed.' }, !receipt?.error);
            } catch (err) {
                if (disposed) return;
                state.download = { error: err.message || String(err) };
                status.download = 'error';
                target = 'download';
                componentState[`left:${key}`] = { error: state.download, target };
                actionFeedback(key, 'error', state.download);
            } finally {
                if (!disposed) {
                    pendingActions.delete(pendingKey);
                    said(key, undefined, target);
                }
            }
        }
    });
    listen('change', (event) => {
        const select = event.target.closest('[data-widget-kanban-move]');
        const board = select?.closest('[data-widget-kanban-key]');
        if (board) moveCard(board, select.dataset.widgetKanbanCardId || '', select.value || '');
    });
    // A column takes only the drag a card of its own board started here (#5036): that gesture's own type, no file, the
    // card still on the board as it was taken up: its id (it can be its place: widget_render.js), words, column and the
    // board's route. Any other drag (a desktop file, words, a card of another board or widget, or one an update moved or
    // sent elsewhere) is left to whoever takes it, the window a file (window_file_drop.js). The gesture ends at its drop,
    // at its card's own dragend (heard there: an update may take the card out) and with the mount.
    let carried = null;  // { type, board, card, id, as }
    const asTaken = (board, card) => JSON.stringify([card.dataset.widgetKanbanCard || '', card.firstElementChild?.textContent ?? '',
        card.closest('[data-widget-kanban-col]')?.dataset.widgetKanbanCol ?? '', board.dataset.widgetKanbanRoute || '']);
    interactions.signal.addEventListener('abort', () => { carried = null; });
    const carries = (event, board) => {
        const types = Array.from(event.dataTransfer?.types || []);
        return Boolean(carried) && types.includes(carried.type) && !types.includes('Files') && carried.board === board
            && board.contains(carried.card) && asTaken(board, carried.card) === carried.as
            && !pendingActions.has(`kanban:${board.dataset.widgetKanbanKey}`);
    };
    listen('dragstart', (event) => {
        carried = null;
        const card = event.target.closest?.('[data-widget-kanban-card]');
        const board = card?.closest('[data-widget-kanban-key]');
        if (!board) return;
        if (pendingActions.has(`kanban:${board.dataset.widgetKanbanKey}`)) {
            event.preventDefault();
            return;
        }
        const id = card.dataset.widgetKanbanCard || '';
        carried = { type: `${KANBAN_CARD_TYPE}-${++kanbanGestures}`, board, card, id, as: asTaken(board, card) };
        const gesture = carried;
        card.addEventListener('dragend', () => { if (carried === gesture) carried = null; }, { once: true, signal: interactions.signal });
        if (event.dataTransfer) {
            event.dataTransfer.effectAllowed = 'move';
            event.dataTransfer.setData(gesture.type, id);
        }
    });
    for (const type of ['dragover', 'drop']) listen(type, (event) => {
        const at = event.target?.nodeType === 3 ? event.target.parentElement : event.target;  // an engine may name a text node
        const column = at?.closest?.('[data-widget-kanban-col]');
        const board = column?.closest('[data-widget-kanban-key]');
        if (!board?.dataset.widgetKanbanRoute || !carries(event, board)) return;
        const gesture = carried;
        if (type === 'drop') {
            carried = null;
            if (event.dataTransfer.getData(gesture.type) !== gesture.id) return;
        }
        event.preventDefault();
        if (type === 'dragover') event.dataTransfer.dropEffect = 'move';
        else moveCard(board, gesture.id, column.dataset.widgetKanbanCol || '');
    });
    renderAll();
    return dispose;
}

/** The one dispatch of a tab into `mount` by its render kind, for the board's cards and Costs' placements (costs_widgets.js):
 *  its disposer, or nothing. `board` is a framed card's frame policy (widget_module.js), `messageHandlers` the page's
 *  WebSocket handler set, `key` the session key a declarative mount keeps its state under (the tab's own when empty). */
export async function mountTabInto(mount, tab, { signal = null, messageHandlers = widgetMessageHandlers, board = null, key = '' } = {}) {
    const render = tab.render || {};
    if (render.kind === 'iframe' && render.route) {
        return mountRouteIframeWidget(mount, tab, render, signal, null, messageHandlers, board);
    }
    // A kept living card is Ouroboros's, not a skill's: no route, its presses go to the card's decisions.
    if (tab.pinned_card) return mountPinnedCard(mount, tab);
    if (render.kind === 'declarative') {
        return mountDeclarativeWidget(mount, key ? { ...tab, key } : tab, render);
    }
    if (render.kind === 'module' && render.entry) {
        return mountModuleWidget(mount, tab, render, signal, messageHandlers, null, board);
    }
    mount.innerHTML = `<div class="muted">Widget render kind <code data-i18n-authored>${escapeHtml(render.kind || 'unknown')}</code> is not supported yet.</div>`;
    return null;
}

async function mountTab(card, tab, mountSignal = null, board = null) {
    const mount = card.querySelector('[data-widget-mount]');
    if (!mount) return;
    const disposeWidget = await mountTabInto(mount, tab, { signal: mountSignal, board });
    const render = tab.render || {};
    if (typeof disposeWidget === 'function' && !(render.kind === 'iframe' && render.route) && (tab.pinned_card || render.kind === 'declarative')) {
        // The board keeps its crisp edges (DESIGN "Widgets board"): no class, no mask on the card's own body, however
        // far an owner height cuts it. The binding alone names the body while it actually scrolls — the keyboard's
        // stop into the one scroller the host gives a host-drawn card — and drops the name again once it fits.
        mount.setAttribute('data-i18n-skip-attrs', '');  // named as its head is, by the widget's own title
        const disposeFade = bindScrollFade(mount, { region: tab.title || tab.tab_id || tab.skill });
        return () => { disposeFade(); disposeWidget(); };
    }
    return disposeWidget;
}

// A framed disposer settles asynchronously (dispose → child ack, ≤ 1 s); track
// it by key so a remount of the same key waits for it — never two frames per key.
function trackSettling(key, result) {
    if (!result || typeof result.then !== 'function') return null;
    const settling = result
        .catch((err) => console.warn('widgets: dispose failed', err))
        .finally(() => {
            if (widgetDisposing.get(key) === settling) widgetDisposing.delete(key);
        });
    widgetDisposing.set(key, settling);
    return settling;
}

// Returns the settle promise of an ordered stop, or null when nothing is left to
// wait for (declarative disposers, and route pages that never joined the bridge,
// finish synchronously).
function disposeWidgetByKey(key) {
    const dispose = widgetDisposers.get(key);
    if (!dispose) return widgetDisposing.get(key) || null;
    widgetDisposers.delete(key);
    try {
        return trackSettling(key, dispose());
    } catch (err) {
        console.warn('widgets: dispose failed', err);
        return null;
    }
}

// A card whose key left the list: its mounted work stops in order first (a declarative disposer writes its last
// snapshot on its way out), then its session state and its frame's measurement and refit are forgotten. Returns the
// stop's settle promise, as `disposeWidgetByKey`.
function dropCard(key) {
    const settling = disposeWidgetByKey(key);
    widgetSessionState.delete(key);
    frameNatural.delete(key);
    frameRefits.delete(key);
    return settling;
}

// Issue the stop for every mounted card except the keys `keep` answers true for
// (the frames the owner keeps running while Widgets is hidden; a caller that
// passes nothing stops them too); resolves once every ordered stop in flight
// has settled (they run in parallel, each bounded by the ack timeout).
function disposeMountedWidgets(keep = null) {
    widgetMountControllers.forEach((controller) => controller.abort());
    widgetMountControllers.clear();
    Array.from(widgetDisposers.keys()).forEach((key) => {
        if (!keep?.(key)) disposeWidgetByKey(key);
    });
    return Promise.allSettled(Array.from(widgetDisposing.values()));
}

// A card whose skill left the live list: its stop is still the ordered one, so
// the node (and the frame in it) stays until the acknowledgement or the timeout,
// marked so the keyed patch treats it as already gone.
function liveCardFor(list, key) {
    return list.querySelector(`[data-widget-key="${CSS.escape(key)}"]:not([data-widget-removed])`);
}

// A card whose frame is stopping in order stays in the document, marked and in
// the `stopping` state, until the acknowledgement or the timeout — both the
// vanished card and the changed card (a revision or render change while its
// frame runs) leave this way; the frame is never torn down in the same turn as
// the dispose message. The keyed patch treats a marked card as already gone.
function retireCard(card, settling) {
    card.setAttribute('data-widget-removed', '');
    syncWidgetCardControls(card, 'stopping');
    settling.then(() => card.remove());
}

// Keyed patch over the existing <article> nodes: vanished cards go (their mounted
// work disposed first, their session state evicted), cards whose own entry
// changed are replaced — a running one retires first while its fresh card is
// inserted beside it and mounts once the stop settled (`mountTrackedTab` waits
// on the same settle promise) — new cards are appended, every other card keeps
// its DOM node. No node ever moves: the visible order is the masonry key order,
// and a moved <iframe> would reload. The list's masonry relayouts on the mutation.
function patchWidgetCards(list, previousTabs, nextTabs, contributionVisibility = null) {
    const plan = planWidgetListPatch(previousTabs, nextTabs);
    for (const key of plan.removed) {
        const card = liveCardFor(list, key);
        const settling = dropCard(key);
        if (!card) continue;
        if (settling) retireCard(card, settling);
        else card.remove();
    }
    for (const tab of nextTabs) {
        const key = widgetKey(tab);
        const card = liveCardFor(list, key);
        if (card && !plan.changed.includes(key)) continue;
        const settling = disposeWidgetByKey(key);
        frameRefits.delete(key);
        const fresh = createCardElement(tab, contributionVisibility);
        if (!card) list.append(fresh);
        else if (!settling) card.replaceWith(fresh);
        else {
            card.after(fresh);
            retireCard(card, settling);
        }
    }
}

// One mount in flight per key: a second request for the same card while it is
// `starting` (the policy menu's Auto / Keep running) joins the mount under way
// instead of racing it for the body and the disposer. A request for another
// card node (the fresh card of a changed entry) or from a later page generation
// (leave → return inside the ack window) never joins a mount that bails as
// stale: it waits for that mount to finish, then runs its own `mountTabOnce`,
// which re-checks `isCurrent()` and the node's connection before it mounts.
function mountTrackedTab(card, tab, isCurrent = () => true) {
    const key = widgetKey(tab);
    const inFlight = widgetMounting.get(key);
    if (inFlight && inFlight.card === card && inFlight.isCurrent()) return inFlight.promise;
    const started = inFlight
        ? inFlight.promise.catch(() => {}).then(() => mountTabOnce(card, tab, key, isCurrent))
        : mountTabOnce(card, tab, key, isCurrent);
    const mounting = started.finally(() => {
        if (widgetMounting.get(key)?.promise === mounting) widgetMounting.delete(key);
    });
    widgetMounting.set(key, { card, isCurrent, promise: mounting });
    return mounting;
}

async function mountTabOnce(card, tab, key, isCurrent) {
    // One frame per key: a stop still awaiting its acknowledgement finishes first.
    const settling = disposeWidgetByKey(key);
    if (settling) await settling;
    if (!isCurrent() || !card.isConnected) return;
    const mountController = new AbortController();
    widgetMountControllers.add(mountController);
    // A frame's start goes into the ledger before its first byte runs — as the frame gets its document, never
    // during the downloads before it, which run no code (a neighbour's crash meanwhile is not this card's); its
    // load and one host second clear it.
    let settle = () => {};
    const framed = isFramedWidget(tab) && !tab.pinned_card;
    const starting = () => { settle = holds.starting(widgetCodeHoldKey(tab), tab.revision); };
    const board = framed ? boardFrameOf(tab, starting) : null;
    if (framed && !board) starting();
    try {
        const mounted = await mountTab(card, tab, mountController.signal, board);
        if (typeof mounted !== 'function') { settle(); return; }
        const cancelSettle = settleAfterFrameLoad(card.querySelector('[data-widget-mount]'), settle);
        const dispose = () => { cancelSettle(); settle(); return mounted(); };
        // Stale (page left, list rebuilt, card replaced meanwhile): stop it in
        // order instead of registering a frame nobody can reach.
        if (!isCurrent() || !card.isConnected) {
            trackSettling(key, dispose());
            return;
        }
        widgetDisposers.set(key, dispose);
    } catch (err) {
        settle();
        throw err;
    } finally {
        widgetMountControllers.delete(mountController);
    }
}


export function initWidgets(ctx = {}) {
    const page = document.createElement('div');
    page.innerHTML = pageTemplate();
    placeMount().appendChild(page.firstElementChild);
    const disposeBar = bindPageHeader(document.querySelector('#page-widgets > .app-page-header'));  // its name on the desk's band
    const list = document.getElementById('widgets-list');
    const listError = document.getElementById('widgets-list-error');
    const retryButton = listError.querySelector('[data-widget-list-retry]');
    const listRequests = widgetListRequests();
    const contributions = getContributions();
    const contributionVisibility = (skill) => contributions?.visibilityForSkill?.(skill) || [];
    let renderGeneration = 0;
    let widgetsVisible = false;
    let widgetsMounted = false;
    // Last good payload keeps revisits and slow refreshes from blanking the page;
    // its order-independent signature decides whether a fetched list touches the DOM.
    let lastTabs = null;
    let lastSignature = '';
    // Generation of the list sync in flight (0 = none). A reconcile trigger landing
    // mid-sync marks the list dirty and the running sync loops once more.
    let activeSync = 0;
    let listDirty = false;
    let uiPreferences = { widget_order: [], widget_size: {}, widget_start_mode: {}, nested_subagents_expanded: false };
    let stopLifecycleFacts = null;
    if (ctx.ws && !widgetsWsBridgeBound) {
        widgetsWsBridgeBound = true;
        ctx.ws.on('message', (msg) => {
            widgetMessageHandlers.forEach((handler) => handler(msg));
        });
        // List reconcile triggers besides page entry: a skill lifecycle change as the page's one store hears it
        // (contributions.js: `extension_lifecycle`, and the end of any lifecycle job, whoever started it: a Browse
        // install that turns a skill on sends no `extension_lifecycle`), and every (re)connect — events may have been
        // missed while offline, or the server restarted with the same SHA (no SPA reload then). No polling.
        stopLifecycleFacts = contributions?.onLifecycle?.(reconcileWidgetList);
        ctx.ws.on('open', reconcileWidgetList);
    }

    const hasCards = () => Boolean(list.querySelector('[data-widget-key]:not([data-widget-removed])'));
    const isCurrentFor = (generation) => () => widgetsVisible && generation === renderGeneration;
    const tabByKey = (key) => (lastTabs || []).find((tab) => widgetKey(tab) === key) || null;
    // A framed card the owner keeps running (effective policy `retain`) holds
    // its frame while Widgets is hidden; every other mounted card is stopped.
    const retainsWhileHidden = (key) => isRetainedWidget(tabByKey(key), uiPreferences);
    // The complete visible key order (`lastTabs` already carries `widget_order`) and the
    // owner's widths: masonry packs the cards by them; no DOM node is ever moved for it.
    const currentWidgetOrder = () => (lastTabs || []).map(widgetKey);
    const widths = createWidgetWidths(list, {
        tabs: () => lastTabs || [], prefs: () => uiPreferences, save: (payload) => apiClient.saveUiPreferences(payload),
        adopt(widgetSize) { uiPreferences = { ...uiPreferences, widget_size: widgetSize }; },
        resized: (key, picked) => fitCard(key, picked),
        heightInfo: (key) => heightInfo(key),
    });
    const relayout = widths.relayout;

    // A framed card's geometry now (boardFrameGeometry): the owner's height, Show all, and the content height its
    // frame last reported at this revision.
    const isBoardFrame = (tab) => isFramedWidget(tab) && !tab.pinned_card;
    const fitOf = (tab) => {
        const known = frameNatural.get(widgetKey(tab));
        return known && known.revision === String(tab.revision ?? '') ? known : null;
    };
    const naturalOf = (tab) => fitOf(tab)?.natural || 0;
    const geometryOf = (tab, natural = naturalOf(tab)) => {
        const key = widgetKey(tab);
        return boardFrameGeometry(tab.render, { h: widths.heightOf(key), expanded: widths.isExpanded(key), natural });
    };
    // A stopped card's facade is as tall as its frame will be: a card that starts again when Widgets is shown
    // keeps its last height, so the board does not move while it comes back; one waiting for Start stands at the
    // loading height (an owner height is both).
    const facadeHeight = (tab) => geometryOf(tab, startsOnShow(tab) ? naturalOf(tab) : 0).height;
    // The bottom edge's starting point and catch: the content height on screen and the height its content takes, when
    // that is known apart from the height it is shown at (0 otherwise: no catch rather than a guess). A fixed frame has
    // none (a taller one is a bigger working area); nor has a bounded body taller than what it holds (its scroll height
    // is then its own height). A frame's report is the content's own only once two windows said it (`frameCatch`).
    function heightInfo(key) {
        const tab = tabByKey(key);
        const card = liveCardFor(list, key);
        if (!tab || !card) return null;
        if (isBoardFrame(tab)) {
            // A stopped card stands at its facade: an edge starts there, with no catch (no frame measures it now).
            if (!frameRefits.has(key)) return { content: facadeHeight(tab), natural: 0 };
            const geometry = geometryOf(tab);
            const caught = frameCatch(fitOf(tab));
            const whole = caught ? boardFrameGeometry(tab.render, { natural: caught }).height : 0;
            return { content: geometry.height, natural: geometry.auto ? whole : 0 };
        }
        const body = card.querySelector('[data-widget-mount]');
        if (!body) return null;
        const echo = body.hasAttribute('data-widget-bounded') && body.scrollHeight <= body.clientHeight + 1;
        return { content: body.clientHeight, natural: echo ? 0 : body.scrollHeight };
    }
    // Fit one card to its size now: a running frame takes its geometry (its refit), a stopped one's facade
    // its height, a host-drawn body its bound. The line under a frame shows while it runs, and while it waits to
    // start again on show, so the card keeps its whole height until its frame is back. Natural height or Reset size
    // (`picked`) starts its fit over from the loading height, unless the card had no owner height and its content's own
    // height is known (`frameCatch`): a document that fills or follows its window, or was measured in one window only,
    // has no height of its own to return to.
    function fitCard(key, picked = null) {
        const card = liveCardFor(list, key);
        const tab = tabByKey(key);
        if (!card || !tab) return;
        if (!isBoardFrame(tab)) {
            fitWidgetCardBody(card, widths.heightOf(key), widths.isExpanded(key));
            return;
        }
        const fresh = Boolean(picked && (picked.hadHeight || !frameCatch(fitOf(tab))));
        if (fresh) frameNatural.delete(key);
        const refit = frameRefits.get(key);
        if (refit) refit({ fresh });
        const facade = card.querySelector('[data-widget-mount] > [data-widget-facade]');
        if (facade) setFrameHeight(facade, facadeHeight(tab));
        const h = widths.heightOf(key);
        syncWidgetCardMore(card, refit || startsOnShow(tab)
            ? { ...geometryOf(tab), expanded: widths.isExpanded(key) && h > 0, h } : { h: 0 });
    }
    // A host-drawn body's content changes under its bound (a poll, a stream, an image or video that learns its size
    // after it is drawn, or fails, a disclosure such as a JSON value opened): its line is counted again, once a frame.
    // Media loading and a disclosure's toggle change no node or text, so they are heard on the list in the capture phase.
    let bodiesFrame = 0;
    const fitBodies = () => {
        bodiesFrame = 0;
        for (const tab of lastTabs || []) {
            const key = widgetKey(tab);
            if (!isBoardFrame(tab) && widths.heightOf(key)) fitCard(key);
        }
    };
    const refitBodies = () => {
        if (!bodiesFrame) bodiesFrame = requestAnimationFrame(fitBodies);
    };
    const bodiesObserver = new MutationObserver(refitBodies);
    bodiesObserver.observe(list, { childList: true, subtree: true, characterData: true });
    const BODY_SIZED = ['load', 'loadedmetadata', 'error', 'toggle'];
    BODY_SIZED.forEach((type) => list.addEventListener(type, refitBodies, true));
    boardFrameOf = (tab, starting) => {
        const key = widgetKey(tab);
        let mine = null;
        return {
            starting,
            shown: () => widgetsVisible,
            geometry: () => geometryOf(tab),
            asked: () => frameRequest(fitOf(tab)),
            measured(natural, held = 0, at = 0, echoed = 0) {
                if (frameRefits.get(key) !== mine) return;
                frameNatural.set(key, frameFitAfter(fitOf(tab),
                    { natural, held, at, echoed, revision: String(tab.revision ?? '') }));
                const card = liveCardFor(list, key);
                if (card) syncWidgetCardMore(card, { ...geometryOf(tab), expanded: widths.isExpanded(key) && widths.heightOf(key) > 0, h: widths.heightOf(key) });
            },
            attach(refit) {
                mine = refit;
                frameRefits.set(key, refit);
                return () => { if (frameRefits.get(key) === refit) frameRefits.delete(key); };
            },
        };
    };

    function paintShell(tabs) {
        renderShell(list, tabs, contributionVisibility);
        bindWidgetCardReorder(list, currentWidgetOrder, persistWidgetOrder, widths);
        relayout();
        tabs.forEach((tab) => fitCard(widgetKey(tab)));
    }

    // Page entry: the shell is on screen before the first await. Leaving
    // disposed the mounted work but kept the cards, so an entry reuses them and
    // only mounts into them again. A window reload is the only hard reset there
    // is; nothing in the page rebuilds every card behind the owner's back.
    async function render() {
        const generation = ++renderGeneration;
        widgetsVisible = true;
        if (widgetsMounted) return;
        if (!lastTabs) {
            list.innerHTML = '<p class="ui-empty">Loading widgets…</p>';
        } else if (!hasCards()) {
            paintShell(lastTabs);
        } else {
            // At once: the board's width may have changed while it was hidden (a zoom change), and its first frame
            // would paint the cards at the old widths, wider than the board.
            relayout(true);
        }
        // Every frame still mounted was kept running while Widgets was hidden (by the policy it had when the owner left,
        // whatever was read since), may have changed meanwhile, and below the fold nothing in it says the page is
        // back. It hears so (widget_module.js `refit`).
        widgetDisposers.forEach((_, key) => frameRefits.get(key)?.({ shown: true }));
        await syncWidgets(generation);
    }

    // WS-driven reconcile: visible → sync now (or mark dirty while one runs);
    // hidden → dirty flag, consumed by the next entry's unconditional fetch —
    // plus the force-stop of kept-running frames whose skill left the list,
    // whether or not a sync was still in flight when the owner left.
    function reconcileWidgetList() {
        if (widgetsVisible && !activeSync) {
            syncWidgets(renderGeneration);
            return;
        }
        listDirty = true;
        if (!widgetsVisible) stopVanishedRetainedWidgets();
    }

    // Lifecycle event while Widgets is hidden and frames are kept running: a
    // skill that left the live list (disable / unload / delete) must not keep
    // its frame alive until the next visit. Hidden, every frame still mounted is
    // one the owner left running (by the policy it had then, whatever was read
    // since). Stop those whose skill is gone now, in order, and forget what every
    // card gone from that read measured, a stopped one's too (its skill may be
    // back, unchanged, before the next entry, whose sync then sees no change),
    // unless Widgets was shown since the read began (the cards on the page are
    // then the new entry's, whatever their keys, and its own read decides for
    // them); the card itself goes with the next entry's sync (the list is dirty).
    async function stopVanishedRetainedWidgets() {
        const generation = renderGeneration;
        const kept = Array.from(widgetDisposers.keys());
        if (!kept.length) return;
        let data;
        try {
            data = await listRequests.run((controller) => requestWidgetCards(apiClient, controller));
        } catch {
            return;
        }
        const live = new Set((Array.isArray(data.ui_tabs) ? data.ui_tabs : []).map(widgetKey));
        const known = new Set([...kept, ...(lastTabs || []).map(widgetKey)]);
        if (generation === renderGeneration) Array.from(known).filter((key) => !live.has(key)).forEach(dropCard);
    }

    // One list sync: GET /api/widgets (+ preferences), signature compare, keyed
    // patch, then mount. Repeats while a trigger marked the list dirty.
    async function syncWidgets(generation) {
        const isCurrent = isCurrentFor(generation);
        activeSync = generation;
        retryButton.disabled = true;
        retryButton.textContent = 'Retrying…';
        try {
            do {
                listDirty = false;
                const readSizes = widths.beginRead();
                const [data, prefs] = await listRequests.run(
                    (controller) => requestWidgetListPayload(apiClient, controller));
                if (!isCurrent()) return;
                listError.hidden = true;
                if (prefs) {
                    uiPreferences = {
                        widget_order: normalizeWidgetOrder(prefs.widget_order),
                        widget_size: readSizes(prefs.widget_size),
                        widget_start_mode: prefs.widget_start_mode && typeof prefs.widget_start_mode === 'object'
                            ? prefs.widget_start_mode
                            : {},
                        nested_subagents_expanded: prefs.nested_subagents_expanded === true,
                    };
                }
                const tabs = sortTabsByWidgetOrder(
                    Array.isArray(data.ui_tabs) ? data.ui_tabs : [],
                    uiPreferences.widget_order, currentWidgetOrder(),
                );
                const signature = widgetTabsSignature(tabs);
                if (hasCards() && tabs.length) {
                    // Same signature: no card node is added, removed, replaced or
                    // moved (the sync still reconciles controls and layout below).
                    if (signature !== lastSignature) {
                        cardMenus.close();
                        patchWidgetCards(list, lastTabs, tabs, contributionVisibility);
                    }
                } else {
                    cardMenus.close();
                    // Same eviction the keyed patch performs for a vanished card
                    // (`dropCard`), for the transition the patch never sees (the last
                    // card leaving, or the first list arriving): a key that is gone
                    // must not leave its declarative session state or its measurement
                    // behind, or re-enabling the skill would restore values the
                    // owner never re-entered (the owner's Stop stays: it holds until
                    // Start). It is done at once, in the entry that read the list,
                    // with the stops issued (a declarative disposer writes its
                    // snapshot as it is stopped, a frame still stopping writes
                    // nothing); rebuilding the shell destroys frames, so that alone
                    // waits for the ordered stops' acknowledgement window.
                    const live = new Set(tabs.map(widgetKey));
                    const gone = (lastTabs || []).map(widgetKey).filter((key) => !live.has(key));
                    const stopped = disposeMountedWidgets();
                    gone.forEach(dropCard);
                    await stopped;
                    if (!isCurrent()) return;
                    renderShell(list, tabs, contributionVisibility);
                }
                lastTabs = tabs;
                lastSignature = signature;
                bindWidgetCardReorder(list, currentWidgetOrder, persistWidgetOrder, widths);
                relayout();
                widgetsMounted = true;
                // Every card starts on its own and says it is ready (or failed) as its own mount ends: a slow
                // source or lease holds back only its card. The sync — and a reconcile that marked the list dirty
                // meanwhile — waits for all of them before it reads the list again.
                const mounting = [];
                for (const tab of tabs) {
                    if (!isCurrent()) break;
                    const key = widgetKey(tab);
                    const card = liveCardFor(list, key);
                    if (!card) continue;
                    fitCard(key);
                    if (widgetDisposers.has(key)) {
                        if (isFramedWidget(tab)) syncWidgetCardControls(card, 'running', effectiveStartMode(tab, uiPreferences));
                        continue;
                    }
                    mounting.push(isFramedWidget(tab) && !startsOnShow(tab) ? settleStopped(card, tab) : startWidget(card, tab, isCurrent));
                }
                await Promise.allSettled(mounting);
                if (!isCurrent()) return;
            } while (listDirty && isCurrent());
        } catch (err) {
            if (!isCurrent()) return;
            // A deliberate abort (page hide, disposal) is not a list failure;
            // the deadline reports itself as its own typed timeout error.
            if (err && err.name === 'AbortError') return;
            // Error feedback is outside the keyed list. Last good cards and
            // owner Stop choices remain intact while the list can be retried.
            if (!lastTabs) list.textContent = '';
            listError.querySelector('[data-widget-list-error]').textContent = fmt('Failed to load widgets: {error}', { error: reasonOf(err) });
            listError.hidden = false;
            widgetsMounted = false;
        } finally {
            if (activeSync === generation) {
                activeSync = 0;
                retryButton.disabled = false;
                retryButton.textContent = 'Retry';
            }
        }
    }

    // A reorder (handle drag / keys) hands over the next order of the shown cards: merge it
    // into the stored order (a card not on screen keeps its slot), re-sort, relayout, persist.
    function persistWidgetOrder(order) {
        const normalized = mergeWidgetOrder(uiPreferences.widget_order, order);
        uiPreferences = { ...uiPreferences, widget_order: normalized };
        if (lastTabs) lastTabs = sortTabsByWidgetOrder(lastTabs, normalized);
        relayout();
        apiClient.saveUiPreferences({ widget_order: normalized }).catch((err) => {
            console.warn('Failed to save widget order', err);
        });
    }

    // Framed card, effective policy `auto` or `retain` (both start on show; only
    // `retain` survives leaving), and the ledger holds neither the owner's Stop
    // nor a start of this revision the page did not outlive (nor `?hold=all`).
    const startsOnShow = (tab) => widgetStartsOnShow(tab, uiPreferences, holds, stopHoldKey(tab));

    // Mount one card and keep its head controls truthful: the facade stands in
    // while it starts (idempotent — never over a settling frame), a failed mount
    // leaves the error in the body and Start available for a retry, and a card
    // the owner left meanwhile ends stopped with its facade, never a stale Stop.
    async function startWidget(card, tab, isCurrent) {
        const mount = card.querySelector('[data-widget-mount]');
        if (isFramedWidget(tab)) renderWidgetFacade(mount, tab, isBoardFrame(tab) ? geometryOf(tab).height : 0);
        syncWidgetCardControls(card, 'starting', effectiveStartMode(tab, uiPreferences));
        try {
            await mountTrackedTab(card, tab, isCurrent);
        } catch (err) {
            if (isCurrent() && mount) mount.innerHTML = `<div class="skills-load-error">${escapeHtml(fmt('widget failed: {error}', { error: err.message || err }))}</div>`;
        }
        if (isCurrent()) syncWidgetCardControls(card, widgetDisposers.has(widgetKey(tab)) ? 'running' : 'stopped', effectiveStartMode(tab, uiPreferences));
        else if (isFramedWidget(tab)) await settleStopped(card, tab);
        fitCard(widgetKey(tab));
    }

    // A framed card that is not to run now: let an ordered stop still in flight
    // finish (its frame is still in the card), and let a mount under way for
    // the key (another card node, or a stale one about to bail) decide the body
    // first, then show the facade — unless the key ended up running. The card
    // never ends with an empty body behind a mount that bailed.
    async function settleStopped(card, tab) {
        const key = widgetKey(tab);
        const mode = effectiveStartMode(tab, uiPreferences);
        if (widgetDisposing.has(key)) {
            syncWidgetCardControls(card, 'stopping', mode);
            await widgetDisposing.get(key);
        }
        if (widgetMounting.has(key)) await widgetMounting.get(key).promise.catch(() => {});
        if (widgetDisposers.has(key) || !card.isConnected) return;
        renderWidgetFacade(card.querySelector('[data-widget-mount]'), tab, isBoardFrame(tab) ? facadeHeight(tab) : 0);
        fitCard(key);
        syncWidgetCardControls(card, 'stopped', mode);
        setWidgetCardNote(card, HELD_LINES[holds.reason(widgetCodeHoldKey(tab), tab.revision)] || '');
    }

    async function stopWidgetByOwner(card, tab) {
        holds.stop(stopHoldKey(tab));
        syncWidgetCardControls(card, 'stopping', effectiveStartMode(tab, uiPreferences));
        await disposeWidgetByKey(widgetKey(tab));
        await settleStopped(card, tab);
    }

    async function startWidgetByOwner(card, tab) {
        holds.release(stopHoldKey(tab));
        holds.release(widgetCodeHoldKey(tab));
        await startWidget(card, tab, isCurrentFor(renderGeneration));
    }

    // Launch-policy writes are a whole-map replace through the preferences API:
    // read the stored map first (a stale in-memory copy never drops another
    // card's choice), merge, POST. One at a time — two quick changes chain
    // behind each other, so the second reads the first's map and loses nothing.
    let startModeWrites = Promise.resolve();
    async function persistWidgetStartMode(key, mode) {
        let current = uiPreferences.widget_start_mode;
        try {
            const stored = await apiClient.uiPreferences();
            if (stored?.widget_start_mode && typeof stored.widget_start_mode === 'object') current = stored.widget_start_mode;
        } catch { /* fall back to the in-memory map */ }
        const next = withWidgetStartMode(current, key, mode);
        uiPreferences = { ...uiPreferences, widget_start_mode: next };
        await apiClient.saveUiPreferences({ widget_start_mode: next }).catch((err) => {
            console.warn('Failed to save widget start mode', err);
        });
    }

    // Launch-policy change from the card menu, applied once its write landed —
    // Auto / Keep running start a stopped card now, Manual changes nothing until Start.
    async function setWidgetStartMode(key, mode) {
        const tab = tabByKey(key);
        if (!tab || !WIDGET_START_MODES.includes(mode)) return;
        const write = startModeWrites.then(() => persistWidgetStartMode(key, mode));
        startModeWrites = write.catch(() => {});
        await write;
        const card = liveCardFor(list, key);
        if (!card) return;
        syncWidgetCardControls(card, widgetDisposers.has(key) ? 'running' : 'stopped', mode);
        if (mode !== 'manual' && !widgetDisposers.has(key) && widgetsVisible) await startWidgetByOwner(card, tab);
    }

    retryButton.addEventListener('click', reconcileWidgetList);
    const sayBoardFailure = (message) => {
        const status = list.parentElement?.querySelector('[data-widget-arrange-status]');
        if (status) Object.assign(status, { textContent: message }).dataset.tone = 'error';
        else console.warn(message);
    };
    // Remove on a card kept from the chat takes it off the board; the server's `extension_lifecycle` re-reads the list.
    async function removeKeptCard(key) {
        const tab = tabByKey(key);
        if (!tab?.pinned_card) return;
        const { ok, error } = await setCardPinned(tab.tab_id, false);
        if (!ok) sayBoardFailure(fmt('The card was not removed: {error}', { error }));
    }

    const stopFromMenu = (key) => { const tab = tabByKey(key), card = liveCardFor(list, key); if (tab && card) stopWidgetByOwner(card, tab); };
    // Only each card's "Shown in chat" group follows the contributions store; the trigger, the
    // lifecycle items, the launch-policy check and focus stay as they are.
    function refreshContributionMenus() {
        for (const tab of lastTabs || []) {
            // An open menu lives on body (widget_card.js moves it past clipped cards) beside its expanded trigger.
            const card = liveCardFor(list, widgetKey(tab));
            const dialog = card?.querySelector('.skills-card-menu-dialog') || (card?.querySelector('[data-widget-menu-trigger][aria-expanded="true"]')
                ? document.querySelector('body > .skills-card-menu-dialog[open]') : null);
            if (!dialog) continue;
            // Once opened, its groups stand in the menu's scrolling body, not on the shell (ui_interactions.js popupScrollBody).
            const current = dialog.querySelector('[data-widget-contributions]');
            const html = renderWidgetContributionGroup(contributionVisibility(tab.skill));
            if ((current?.outerHTML || '') === html) continue;
            const focusedKey = current?.contains(document.activeElement) ? document.activeElement.dataset.widgetContributionKey : '';
            const fresh = html ? Object.assign(document.createElement('template'), { innerHTML: html }).content.firstElementChild : null;
            if (current && fresh) current.replaceWith(fresh);
            else if (current) current.remove();
            else if (fresh) dialog.querySelector('[role="group"][aria-label="Size"]')?.before(fresh);
            if (focusedKey) fresh?.querySelector(`[data-widget-contribution-key="${CSS.escape(focusedKey)}"]`)?.focus();
        }
    }
    // The store's own refresh repaints the menus (onChange); a refused write keeps the last confirmed state.
    async function toggleContribution(key, hidden) {
        try {
            await contributions.setHidden(key, hidden);
        } catch (err) {
            sayBoardFailure(fmt('Chat visibility was not saved: {error}', { error: reasonOf(err) }));
        }
    }
    // The menu's moves step the card in the shown order, as the move handle's keys do.
    const placeOf = (key) => {
        const order = currentWidgetOrder();
        return order.includes(key) ? { index: order.indexOf(key), count: order.length } : null;
    };
    const moveFromMenu = (key, where) => {
        const order = currentWidgetOrder();
        const index = widgetMoveIndex(order, key, where);
        if (index < 0) return;
        const next = moveWidgetKey(order, key, index);
        persistWidgetOrder(next);
        widths.announce(widgetPlaceWords(key, liveCardFor(list, key), next));
    };
    const cardMenus = bindWidgetCardMenus(list, setWidgetStartMode, widths, removeKeptCard, stopFromMenu, toggleContribution,
        { placeOf, onMove: moveFromMenu });
    const stopContributionFacts = contributions?.onChange?.(refreshContributionMenus);
    // Show all lifts a card's owner height in this window; Back returns to it and keeps the card's top in view.
    list.addEventListener('click', (event) => {
        const card = event.target.closest('[data-widget-expand]')?.closest('[data-widget-key]');
        const key = card?.dataset.widgetKey || '';
        if (!key) return;
        const opening = !widths.isExpanded(key);
        widths.setExpanded(key, opening);
        if (opening) return;
        requestAnimationFrame(() => {
            const scroller = list.closest('.widgets-scroll');
            if (scroller && card.getBoundingClientRect().top < scroller.getBoundingClientRect().top) {
                card.scrollIntoView({ block: 'start' });
            }
        });
    });
    window.addEventListener('pagehide', (event) => {
        listRequests.abortAll();
        if (event.persisted) return;
        cardMenus.destroy();
        widths.dispose();
        disposeBar();
        stopContributionFacts?.();
        stopLifecycleFacts?.();
        for (const tab of lastTabs || []) if (!isBoardFrame(tab)) disposeWidgetByKey(widgetKey(tab));
        bodiesObserver.disconnect();
        BODY_SIZED.forEach((type) => list.removeEventListener(type, refitBodies, true));
        if (bodiesFrame) cancelAnimationFrame(bodiesFrame);
        bodiesFrame = 0;
    });
    // The head's power starts a stopped card and stops a running one, as the card menu's Stop does (widget_card.js).
    list.addEventListener('click', (event) => {
        const card = event.target.closest('[data-widget-power]:not(:disabled)')?.closest('[data-widget-key]');
        const tab = tabByKey(card?.dataset.widgetKey || '');
        if (tab) (widgetDisposers.has(widgetKey(tab)) ? stopWidgetByOwner : startWidgetByOwner)(card, tab);
    });
    // A mount that ended by itself (widget_module.js) settles stopped, its fault and Start again kept (widget_card.js).
    list.addEventListener('ouro-widget-ended', (event) => {
        const card = event.target.closest('[data-widget-key]'), tab = tabByKey(card?.dataset.widgetKey || '');
        if (tab) { disposeWidgetByKey(widgetKey(tab)); settleStopped(card, tab); }
    });

    window.addEventListener('ouro:page-shown', (event) => {
        if (event.detail?.page === 'widgets') {
            render();
        } else {
            // A card carried or an edge dragged when the owner left goes back: the release saves nothing.
            cardMenus.close();
            cancelWidgetCardCarry(list);
            widths.cancel();
            // Leaving Widgets cancels ITS sync; once hidden, an unrelated page change
            // must not cancel a skill-disable retention check (its kept frame would run on).
            if (widgetsVisible) listRequests.abortAll();
            // Leaving disposes the mounted work — except the frames the owner
            // keeps running, which stay mounted in the hidden page — and stops
            // stale paints; the cards stay in the DOM so the next entry mounts
            // into them instead of rebuilding. A stopped framed card ends with
            // its facade and Start once its stop settled, so a hidden or
            // returned card never shows a stale Stop / Running over an empty body.
            widgetsVisible = false;
            widgetsMounted = false;
            const stopping = Array.from(widgetDisposers.keys()).filter((key) => !retainsWhileHidden(key));
            disposeMountedWidgets(retainsWhileHidden);
            for (const key of stopping) {
                const card = liveCardFor(list, key);
                const tab = tabByKey(key);
                if (card && tab && isFramedWidget(tab)) settleStopped(card, tab);
            }
        }
    });

    // A contribution's `open.tab` or a placed card's door (contributions.js) asks for this page, at the card it names once
    // it is drawn (the tab its key names; a skill alone, that skill's first card).
    window.addEventListener('ouro:open-widgets', async (event) => {
        const named = { skill: String(event?.detail?.skill || ''), key: String(event?.detail?.key || '') };
        if (!named.skill || !await ctx.showPage?.('widgets')) return;
        const card = () => widgetCardOf(list, named);
        if (card()) return card().scrollIntoView({ block: 'nearest' });
        const observer = new MutationObserver(() => {
            if (!card()) return;
            observer.disconnect();
            card().scrollIntoView({ block: 'nearest' });
        });
        observer.observe(list, { childList: true, subtree: true });
        setTimeout(() => observer.disconnect(), 10000);  // a card that never comes leaves the page as it is
    });
}
