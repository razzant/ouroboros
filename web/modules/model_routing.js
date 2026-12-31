/**
 * Model rules (docs/DESIGN.md "Model rules"): the owner's own words for which of the models they allow leads a new
 * task, applied before it starts by a skill that asks the router model; and, apart from them, the model a skill's own
 * tools may ask. Here are what `/api/state` says of both (`model_routing`) as data, the words every surface says them
 * in (the Model sheet, Settings › Models, a work's card) and the one write, `POST /api/model-routing`.
 *
 * Only the server's word is known: a body without `model_routing` is a server without rules (`routingOf` is null and
 * nothing of them is shown), a router or a model it no longer lists stays named as it was saved, and a reason with no
 * words here is shown as it came. Two models can lead without a choice by name: the rules' default where they name
 * none, and the chat's own from before the rules when routing fails; none while a model of the rules waits
 * for the owner's answer or they cannot be read (route_rules.py). What the rules did for a work is its opening choice,
 * never the model that answered: the card's other facts say that.
 */
import { APP_SETTINGS_ORIGIN, jsonPost } from './api_client.js';
import { describeRoute, normalizeRoute, routeKey, shortName } from './chat_model_routes.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { failureValue } from './harness_presentation.js';
import { fmt, tr, tx } from './i18n.js';
import { CONFIRMATION_FIELD, PICK_ORIGINAL_MODEL, confirmRecipients, withRecipients } from './recipient_disclosure.js';

/** What the owner may let the router model or a skill's tool read (work_sources.py), in the host's order. */
export const READS = Object.freeze(['conversation', 'decisions', 'attachments', 'memory']);
const READ_WORDS = Object.freeze({
    conversation: { name: 'The conversation', help: 'Earlier messages of the chat, the one you reply to, and what you add before the task starts.' },
    decisions: { name: 'Your decisions', help: 'Ouroboros’s questions in this conversation and your answers to them.' },
    attachments: { name: 'Text of attached files', help: 'What a text file says. Any other file goes by its name, type and size.' },
    memory: { name: 'Project notes', help: 'What memory keeps about the chat’s project. The Main chat has none.' },
});
/** One permitted reading as a setting: its name and what it means. */
export const readWords = (kind) => READ_WORDS[kind] || { name: kind, help: '' };

const isMap = (raw) => Boolean(raw) && typeof raw === 'object' && !Array.isArray(raw);
const rowsBy = (list, key) => (Array.isArray(list) ? list.filter((row) => typeof row?.[key] === 'string' && row[key]) : []);

/** The state body's (or a save's) `model_routing`, or null where the server has none. `rulesWait` and `toolsWait` (the
 *  skills, by name) need the owner's answer again before their models receive anything: a key or an engine behind one
 *  changed, or what is saved cannot be read. The saved choices stay shown. */
export function routingOf(data) {
    const raw = data?.model_routing;
    if (!isMap(raw)) return null;
    return {
        revision: String(raw.revision ?? ''),
        policy: isMap(raw.policy) && Array.isArray(raw.policy.options) && raw.policy.options.length ? raw.policy : null,
        routers: rowsBy(raw.routers, 'id'),
        tools: rowsBy(raw.tools, 'skill'),
        toolModels: isMap(raw.tool_models) ? raw.tool_models : {},
        rulesWait: raw.policy_needs_confirmation === true,
        toolsWait: Array.isArray(raw.tool_needs_confirmation) ? raw.tool_needs_confirmation : [],
    };
}

/** Whether the rules, or the model of the skill `skill`, wait for the owner's answer about what they send. */
export const waits = (routing, skill = '') => Boolean(skill ? routing?.toolsWait.includes(skill) : routing?.rulesWait);

/** The model that leads where the rules name none: the policy's default, as a route; null without one. */
export const defaultRoute = (policy) => normalizeRoute((policy?.options || []).find((row) => row?.id === policy.default));

/** Whether every model that may lead runs on this computer: such a task never moves to one that does not. */
export const leadsHere = (policy) => Boolean(policy?.options?.length && policy.options.every((row) => row.use_local));
/** Whether every model the rules use does, the one that applies them included. */
export const staysHere = (policy) => Boolean(policy?.evaluator?.use_local && leadsHere(policy));

export const LEAD_WITHDRAWAL = 'A running task ends before its next model call if its lead model loses approval. To keep the task running, change the model on its task card before saving.';

/** The approval belongs to the route, so another option on that same route can keep it. */
export const dropsLeadRoute = (saved, draft) => Boolean(saved?.options.some((old) =>
    !draft?.options.some((option) => routeKey(option) === routeKey(old))));

/** Match retained leads by route; the preview addresses the draft option's ID. It can report a new grant for the
 *  same recipient after an ID change, so the warning describes what happens if approval is lost. */
function revisitsLeadGrant(saved, draft, { recipients }) {
    if (!saved || !Array.isArray(recipients)) return false;
    const savedRoutes = new Set(saved.options.map(routeKey));
    const retained = new Set(draft.options.filter((option) => savedRoutes.has(routeKey(option))).map((option) => option.id));
    return recipients.some((row) => Array.isArray(row?.sends) && row.sends.some((send) =>
        send?.scope === 'lead' && retained.has(send.option)));
}

/**
 * Whether the saved rules can choose now. `state` is the first thing in their way: `unset` (none are saved or readable),
 * `unconfirmed` (a model they use waits for the owner's answer about what it receives), `gone` or `off` (their skill),
 * else `ready`. `skill` says what stands in the skill's own way, whatever comes first: `gone` (the server names no such
 * router: the skill is off or not installed), `off` (it is there and cannot run now, `reason`), or ''.
 */
export function rulesState(routing) {
    const policy = routing?.policy;
    if (!policy) return { state: 'unset', skill: '', router: null, reason: '' };
    const router = routing.routers.find((row) => row.id === policy.router) || null;
    const skill = !router ? 'gone' : router.available === false ? 'off' : '';
    return { state: waits(routing) ? 'unconfirmed' : skill || 'ready', skill, router, reason: skill === 'off' ? String(router.reason || '') : '' };
}

const WAITS = ['routing.state.unconfirmed', 'Needs your confirmation'];

/** The rules in one line, for the row that offers them and the one that opens them: how many models they choose among
 *  and the default one, or what stands in their way. */
export function rulesFacts(routing, index = null) {
    const { state } = rulesState(routing);
    if (state === 'unset') return waits(routing) ? tr('routing.state.unreadable', 'Cannot be read') : tr('routing.state.unset', 'Not set up yet');
    if (state === 'unconfirmed') return tr(...WAITS);
    if (state === 'gone') return tr('routing.state.gone', 'Its skill is off or not installed');
    if (state === 'off') return tr('routing.state.off', 'Its skill is not running');
    const model = describeRoute(index, defaultRoute(routing.policy))?.short || '';
    const n = routing.policy.options.length;
    return n === 1 ? fmt('Only {model}', { model }) : fmt('{n} models, {model} by default', { n, model });
}

/** A skill's own model in one line: the model and where it runs, or that it waits or has none. */
export function toolFacts(routing, skill, index = null) {
    return waits(routing, skill) ? tr(...WAITS) : routePlace(normalizeRoute(routing?.toolModels[skill]), index) || tr('routing.tool.unset', 'No model');
}

/**
 * What a chat on the rules says above its models: when they choose, what they never send, and what its new tasks start
 * on when the router picks no model or fails. `before` is the chat's own route from before the rules and `here` whether it runs
 * on this computer, which is all a task may use whose rules allow nothing else. Rules that wait for the owner's answer,
 * or cannot be read, start no task meanwhile: the host ends it (route_rules.py), never moving it to another model.
 */
export function rulesNote(routing, { index = null, before = null, here = false } = {}) {
    const { state } = rulesState(routing);
    const model = describeRoute(index, before)?.short || '';
    const held = leadsHere(routing?.policy) && !here;
    const check = fmt('Select “{rules}” to review.', { rules: tr('model.row.rules', 'By my rules') });
    if (state === 'ready') {
        const defaultModel = routing.policy.options.find((row) => row?.id === routing.policy.default)?.name;
        return [tr('routing.note.ready', 'Your model rules choose which model leads each new task here when it starts; running tasks keep theirs.'),
            defaultModel ? fmt('If the router picks no model, the rules use their default: {model}.', { model: defaultModel }) : '',
            held ? tr('routing.note.local_failure', 'If routing fails or the budget rules out that default, the task won’t start: these rules keep it on this computer.')
                : model ? fmt('If routing fails or the budget rules out that default, the chat falls back to its usual model: {model}.', { model })
                    : tr('routing.note.failure', 'If routing fails or the budget rules out that default, the chat falls back to its usual model.'),
            tr('routing.note.pick_original_model', PICK_ORIGINAL_MODEL)].filter(Boolean).join(' ');
    }
    if (state === 'unset') {
        if (waits(routing)) return `${tr('routing.note.unreadable', 'This chat is set to “By my rules”, but the saved ones cannot be read, so new tasks here do not start.')} ${check}`;
        return [routing && model ? fmt('No rules are saved, so new tasks here start on {model}.', { model }) : '',
            tr('routing.note.pick_original_model', PICK_ORIGINAL_MODEL)].filter(Boolean).join(' ');
    }
    if (state === 'unconfirmed') return `${tr('routing.note.unconfirmed', 'Your model rules wait for your confirmation of what they send. Until then, new tasks here do not start.')} ${check}`;
    return [state === 'gone' ? tr('routing.note.gone', 'The skill that applies your model rules is off or not installed.')
        : tr('routing.note.off', 'The skill that applies your model rules is not running.'),
    held ? tr('routing.note.until_held', 'Until it runs, new tasks here do not start: these rules keep them on this computer.')
        : model ? fmt('Until it runs, new tasks here start on {model}.', { model }) : '', check].filter(Boolean).join(' ');
}

/** A route named with the place it runs in: `glm-5.3-flash · OpenRouter`, or on this computer, or on a server engine. */
export function routePlace(route, index = null) {
    const said = describeRoute(index, route);
    if (!said) return '';
    const where = said.lane === 'local' ? tr('routing.place.local', 'on this computer')
        : said.computer ? fmt('{source} on {computer}', { source: said.sourceLabel, computer: said.computerLabel || said.computer }) : said.sourceLabel;
    return `${said.short} · ${where}`;
}

/** The server's own "somebody saved since" (`settings_changed_elsewhere`): the draft is kept and nothing was written.
 *  Another 409 is a refusal with its own words. */
export const isStale = (error) => Number(error?.status) === 409 && String(error?.body?.code || '') === 'settings_changed_elsewhere';

// A recipient the server could not check, by what it is for (routing_policy.py `complete_save`).
const UNCHECKED = /^(router|lead|plugin_tool) (.+): the model recipient is unavailable or unverified\.$/;
/** Why a save was refused, as a value of a phrase (`fmt`): the model the server could not check, found by its name in
 *  `changes` (`{ policy }` or `{ toolModels }`, as `saveRouting` took them), else the server's own sentence. */
export function refusedWords(error, changes, index = null) {
    const said = String(error?.message || error || '');
    const [, scope, name] = said.match(UNCHECKED) || [];
    const route = normalizeRoute(scope === 'lead' ? changes?.policy?.options?.find((row) => row.id === name)
        : scope === 'router' ? changes?.policy?.evaluator : scope ? changes?.toolModels?.[name] : null);
    return route ? fmt('{model} could not be checked now: its connection or engine does not answer, or it has no saved key.', { model: routePlace(route, index) }) : failureValue(error);
}

// Why a router could not decide, by the code the host names (plugin_api.py HOST_CALL_CODES), as whole sentences; its
// other reasons are the host's own (route_rules.py), and a chosen model's reason is the router's.
const ROUTER_REFUSED = /^The router could not decide \(([a-z_]+)\)\.$/;
const REFUSED = Object.freeze({
    unbound: ['routing.why.missing', 'The skill that applies your model rules is not available.'],
    not_found: ['routing.why.missing', 'The skill that applies your model rules is not available.'],
    not_permitted: ['routing.why.not_permitted', 'The skill that applies your model rules is not allowed to ask its model.'],
    model_unavailable: ['routing.why.model', 'The router model did not answer.'],
    too_large: ['routing.why.too_large', 'The conversation did not fit the router model.'],
    invalid: ['routing.why.invalid', 'The skill that applies your model rules gave an answer that could not be read.'],
    failed: ['routing.why.failed', 'The skill that applies your model rules failed.'],
});
function hostReason(reason) {
    const words = REFUSED[String(reason).match(ROUTER_REFUSED)?.[1]];
    return words ? tr(...words) : tx(reason);
}

/** Keeps what the rules did for a card's work (`model_routing_result`) as a carrier names it; one that omits it takes
 *  nothing away. Returns whether the card holds another. */
export function noteRouting(record, carrier) {
    const result = carrier?.model_routing_result;
    if (!record || !isMap(result) || !result.status || JSON.stringify(result) === JSON.stringify(record.routingResult)) return false;
    record.routingResult = result;
    return true;
}
/** Whether the rules could not be applied to a work that started all the same. */
export const rulesUnapplied = (result) => result?.status === 'unavailable' && Boolean(result.model);
/**
 * What the rules did for one work (`model_routing_result` `{ status, model, reason }`) in the words of its Agent model
 * fact, live and settled, whichever model leads it since (card_model.js, executor_card_facts.js): `selected` (they
 * chose `model`), `default` (they named none) or `unavailable` (they could not be applied). '' for a work not started
 * under them, and for one they could not start, which ends on its own host notice.
 */
export function routingFact(result) {
    const route = isMap(result) ? normalizeRoute(result) : null;
    if (!route) return '';
    const reason = String(result.reason || '').trim(), model = shortName(route);
    if (result.status === 'selected') {  // the router's own sentence, in whatever language it wrote it
        return reason ? fmt('your model rules chose {model}: {why}', { model, why: reason }) : fmt('your model rules chose {model}', { model });
    }
    if (result.status === 'default') return fmt('your model rules named no model, so their default {model} was taken', { model });
    const why = reason ? hostReason(reason) : '';
    return result.status === 'unavailable' ? fmt('your model rules were not applied, so {model} was taken. {why}', { model, why }).trim() : '';
}

/** `route` as one more model of `options`: named by its short name and known by a readable id, each told apart from a
 *  twin's (the same model at another source). */
export function optionOf(route, options, index = null) {
    const said = describeRoute(index, route);
    const names = new Set(options.map((row) => row.name)), ids = new Set(options.map((row) => row.id));
    const free = [said.short, `${said.short} (${said.sourceLabel})`, said.id].find((word) => !names.has(word));
    const stem = said.short.toLowerCase().replace(/[^a-z0-9.]+/g, '-').replace(/^-+|-+$/g, '') || 'model';
    let id = stem;
    for (let n = 2; ids.has(id); n += 1) id = `${stem}-${n}`;
    return { id, name: free || `${said.id} ${id}`, model: said.route.model, use_local: said.route.use_local };
}

/**
 * The one write of the rules and of skills' models: `changes` is `{ policy }` (null removes them) or `{ toolModels }`
 * (the whole map), `revision` the state it was made on. Where a model would newly receive something, the server says what
 * and the owner answers on the same write (recipient_disclosure.js); declining saves nothing. `savedPolicy` is the
 * rules at `revision`; it tells the effect on old leads without treating a new grant as a withdrawal. Resolves the
 * server's `model_routing` after the save.
 */
export async function saveRouting(changes, { revision = '', savedPolicy = null, post = postRouting, dialog = openConfirmDialog,
    doc = globalThis.document } = {}) {
    const body = { if_unchanged: revision, ...(Object.hasOwn(changes, 'policy') ? { policy: changes.policy } : {}),
        ...(Object.hasOwn(changes, 'toolModels') ? { tool_models: changes.toolModels } : {}) };
    const reply = await withRecipients((answer) => post(answer ? { ...body, [CONFIRMATION_FIELD]: answer } : body), {
        ask: (preview) => {
            const warn = changes.policy && (dropsLeadRoute(savedPolicy, changes.policy) || revisitsLeadGrant(savedPolicy, changes.policy, preview));
            const ask = warn ? (question) => dialog(question.alert ? question : { ...question, body: LEAD_WITHDRAWAL }) : dialog;
            return confirmRecipients({ preview, dialog: ask, doc, title: 'What each model will receive' });
        } });
    const routing = routingOf(reply);
    if (!routing) throw new Error('The server did not confirm the change.');
    return routing;
}
/** @returns {Promise<Object>} — Python contract: `ouroboros/gateway/model_routing.py` `POST /api/model-routing`. */
export const postRouting = (body) => jsonPost('/api/model-routing', body, { headers: APP_SETTINGS_ORIGIN });

// What the last door to the rules' page asked of it: `undefined` (nothing since the page took it), null (they were
// opened to be edited) or the chat whose Model sheet sent the owner to set them up, which the page that saves them
// chooses there too, once.
let asked;
/** `request` is `{ main, room, choose }`: the Main chat's (`main`) or a room's by its name, and `choose(routing)` the
 *  chat's own pick of the `routing` profile (the page's own save, else what it shows). The server checks its revision
 *  and answers with a choice token when it confirmed the pick; or null. */
export function askForRules(request) { asked = request; }
/** The door's request, given up to the page that answers it: `undefined` where no door asked since. */
export function takeAsked() {
    const request = asked;
    asked = undefined;
    return request;
}
