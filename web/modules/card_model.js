/**
 * A work's model on its card (docs/DESIGN.md "A work's model on its card", CLIENT_CONTRACT §5).
 * The server's lead has its own slot so telemetry can repaint without disturbing the open Model sheet.
 * Only an offered model control opens it. The Main row follows Main. Fallback exits and tier choices
 * are separate acts. Confirmation and Retry keep the pressed routes and request id.
 * Keep the latest call's receipt in the sheet and Details. Only a proved Standard retry reaches the face.
 */
import { taskModel } from './api_client.js';
import { renderLiveCardMeta } from './chat_activity.js';
import { clampWithToggle, releaseClampFade } from './chat_reply_quote.js';
import { observeLayout } from './capsule.js';
import { computerMarkHtml } from './computers.js';
import { fmt, tr, translateString, tx } from './i18n.js';
import { isCoarsePointer, isStackLayout } from './layout.js';
import { modelCatalog } from './model_catalog_store.js';
import { RULES_MARK } from './model_list.js';
import { closeModelSheet, openModelSheet } from './model_sheet.js';
import { sourceMark } from './model_source_mark.js';
import {
    acceleratedTier, heldTierWords, processingTarget, receiptWords, resolvedTier, routeTiers, tierNamed, tierOnRoute, tierWord,
} from './processing_choice.js';
import { apiKeyRefusalLabel, modelWaitReasonLabel, modelWaitRoleLabel } from './model_wait.js';
import { controlIcon } from './page_icons.js';
import { bindScrollFade } from './scroll_fade.js';
import { writeTextInPlace } from './selection_lifecycle.js';
import { modalNotice, showToast } from './toast.js';
import { routingFact, rulesUnapplied } from './model_routing.js';
import { bindPopoverPosition } from './ui_interactions.js';
import { cardFaceSourcePrefix, describeRoute, normalizeRoute, routeKey, routeSource, sameRoute, shortName, shortSourceLabel } from './chat_model_routes.js';
import { CONFIRMATION_FIELD, confirmRecipients, mediaSharingWords, readMediaSharing, withRecipients } from './recipient_disclosure.js';
import { showMediaSharingSaved } from './room_notice.js';
import { clockTime } from './utils.js';

// When a change of a work's model takes effect, in the answer's own code (`applied`).
export const APPLIED_WORDS = Object.freeze({
    next_step: 'Switches at the next step; the running call finishes.',
    at_start: 'Applies when it starts.',
});
// Return and Wait only ask for another try: their toast names the target of the accepted receipt, never a model that
// has answered, and no target where the receipt says none.
const RETRY_WORDS = Object.freeze({
    return: {
        saved: ['Your request to return to {model} was saved.', 'Your return request was saved.'],
        next_step: ['Will try {model} at the next step; the running call finishes.',
            'Will try again at the next step; the running call finishes.'],
        at_start: ['Will try {model} when it starts.', 'Will try again when it starts.'],
    },
    wait: {
        saved: ['Your request to wait for {model} was saved.', 'Your wait request was saved.'],
        next_step: ['Waits for {model} through quota limits and temporary failures.',
            'Waits through quota limits and temporary failures.'],
    },
});
// Why a work is on its model, by the fact's `basis`; any other basis is a role the work follows.
const BASIS_WORDS = Object.freeze({
    main: ['model.basis.main', 'follows Main'],
    room: ['model.basis.room_at_start', 'this room\'s model when the work started'],
    copied: ['model.basis.initial', 'this room\'s initial model'],  // a room's model nobody chose there (`lead.copied`)
    owner: ['model.basis.owner', 'you chose it'],
    // A different chooser needs new translation keys: old pins describe the owner's action alone.
    owner_words: ['model.basis.cited_words', 'Ouroboros chose it, citing your words'],
    owner_press: ['model.basis.cited_option', 'Ouroboros chose it, citing the option you selected'],
    wait_card: ['model.basis.wait_card', 'your temporary choice'],  // `owner` with cause `wait_card`
    mind: ['model.basis.mind', 'Ouroboros switched to it'],
    own: ['model.basis.own', 'Ouroboros chose it in Cyber Pro'],  // the work's own model by its decision (`lead.own`)
    place: ['model.basis.place', 'its place\'s model'],
    circle: ['model.basis.circle', 'its circle\'s model'],
    presence: ['model.basis.presence', 'started on Light'],
    rules: ['model.basis.rules', 'by your rules'],
});
// Bases shown in full on the face. For cited choices only the chooser stands there. Inherited bases
// and the source of a citation stay in the sheet, the fact's accessible name and Details.
const FACE_BASES = new Set(['owner', 'wait_card', 'mind', 'own', 'rules']);
// Reuse the wait card's words for known failures. Unconfirmed recipients and policy refusals have
// no wait card; name them here. Other causes retain the server's code.
const CAUSE_WAIT_REASONS = Object.freeze({ subscription_window_exhausted: 'quota', quota_exhausted: 'quota',
    auth_error: 'auth', auth_required: 'auth', connection_unavailable: 'connection_unavailable' });
const CAUSE_WORDS = Object.freeze({ remote_scope_unconfirmed: 'Sending to the server engine is not confirmed here',
    codex_content_policy_denied: 'An earlier model declined the request under the Codex content policy' });
// The two causes the fact's own words already say: a fallback with no failure code, and the mind's own switch.
const CAUSES_SAID = new Set(['configured fallback', 'switch_model']);
// Only the three delivery failures at the end confirm that the choice was saved.
const REFUSAL_WORDS = Object.freeze({
    task_model_invalid: 'This model was not accepted.',
    request_id_required: 'The request was incomplete. Try again.',
    task_not_live: 'This work has already ended.',
    presence_model_unsupported: 'A place\'s model is set in its place sheet.',
    live_call_model_unsupported: 'A live call keeps the model it started with.',
    wait_model_unsupported: 'This turn cannot wait for a model.',
    not_a_root_task: 'A subagent keeps the model and tier it started with; a change on its work\'s card reaches only that work\'s next steps and its new subagents.',
    model_control_unavailable: 'This work’s model and tier cannot be changed right now.',
    model_control_busy: 'This work is busy. Wait a moment, then retry the same request.',
    model_request_conflict: 'This request ID belongs to a different change. Check the current model and tier.',
    model_choice_changed: 'This work changed. Check the current model and tier.',
    cancel_intent_projection_corrupt: 'The saved Stop requests could not be read. Repair the record before retrying.',
    cancel_pending: 'This work is stopping; its model stays as it is.',
    model_action_state: 'This work\'s model or fallback changed before your choice landed. Check the current model and try again.',
    model_recents_pending: 'Your choice is saved, but the list of recent models could not be updated yet.',
    model_queue_publish_failed: 'Your choice is saved, but the queue could not be updated yet.',
    model_wake_failed: 'Your choice is saved. Delivery to the work is not confirmed.',
});
// How many recent models the sheet offers under Main and the pinned ones.
const RECENT_ROWS = 3;
// These admitted leads use Auto. A wait-card move is not such a lead, even though it says `owner`.
const EXPLICIT_LEADS = new Set(['room', 'owner', 'owner_words', 'owner_press', 'place', 'circle', 'rules']);
let serial = 0;
let openPopover = null;  // one sheet in the window: opening another closes it

/** Why a work left its primary, for the popover's first line: '' when the fact's own words already say it. */
export function causeWords(cause) {
    const code = String(cause || '').trim();
    if (!code || CAUSES_SAID.has(code)) return '';
    const reason = CAUSE_WAIT_REASONS[code];
    const words = apiKeyRefusalLabel(code) || (reason ? modelWaitReasonLabel(reason) : CAUSE_WORDS[code]);
    return words ? translateString(words) : code;
}

/**
 * One act on a work's model. A `set` or `keep` on a server engine is first refused with what this work's conversation
 * would send there; the owner's answer in the shared dialog sends the same act again with it (recipient_disclosure.js),
 * and a declined one sends nothing more. Every other act is sent as it is.
 */
export function sendAct(act, target, requestId, body, { ask = (preview) => confirmRecipients({ preview,
    confirmLabel: body.action === 'keep' ? 'Confirm and keep' : 'Confirm and switch' }), mediaScope = '', replay = false } = {}) {
    if (body.action !== 'set' && body.action !== 'keep') return act(target, requestId, body);
    return withRecipients((confirmation) => act(target, requestId, confirmation
        ? { ...body, [CONFIRMATION_FIELD]: confirmation } : body), { ask, mediaScope, replay });
}

// A lost reply and a 503 both allow replay with the original id. Neither proves the outcome.
export function refusalWords(error) {
    const code = String(error?.body?.reason_code || '');
    const status = Number(error?.status);
    if (!status || (status === 503 && (!code || code === 'model_control_unavailable'))) {
        return { words: tr('model.choice.unconfirmed', 'Could not confirm whether your choice was saved. Retry sends the same request.'),
            authored: false, retry: true };
    }
    const known = REFUSAL_WORDS[code];
    const key = code === 'model_wake_failed' ? 'model.wake.unconfirmed' : `model.refused.${code}`;
    return { words: known ? tr(key, known) : tx(error?.message || error, '', { said: 'server' }), authored: !known,
        retry: status === 503 };
}
const nodeOf = (doc, tag, className, text) => {
    const made = doc.createElement(tag);
    made.className = className;
    if (tag === 'button') made.setAttribute('type', 'button');
    if (text !== undefined) made.textContent = text;
    return made;
};
const write = (node, text) => { if (node.textContent !== text) node.textContent = text; };
// What the buttons of Return and Wait name, in the view they stand in.
const retryTargetName = ({ said, main }) => said.retryName || (main ? shortName(main) : '');
// What an accepted Return or Wait will try by its own receipt: another window may have moved it since the press.
const receiptTarget = (lead, index) => (lead?.basis === 'fallback' && leadView(lead, { index })?.retryName) || '';

// A published citation, its words untouched.
const citation = (fact) => (typeof fact?.cited?.text === 'string' && fact.cited.text.length
    ? { text: fact.cited.text, clipped: fact.cited.clipped === true } : null);
const sameCitation = (a, b) => Boolean(a && b) && a.text === b.text && a.clipped === b.clipped;

/** Why a work is on its model, in the product's short words; '' for a fact without a basis. */
export function basisWords(basis) {
    const known = BASIS_WORDS[basis];
    if (known) return tr(known[0], known[1]);
    if (basis === 'fallback') return tr('model.basis.fallback', 'a fallback');
    return basis ? fmt('follows {role}', { role: modelWaitRoleLabel(String(basis)) }) : '';
}

const rulesPending = (lead) => lead?.basis === 'rules' && lead.model === '';

/**
 * One published fact in the words the card and the Main sheet say. `since` is the fact's `since` already in the
 * viewer's clock ('' when it has none), `routing` what the owner's model rules did for the work (model_routing.js).
 * An undecided rules fact names the choice of rules without a route; other absent models return null.
 *   name     what the fact shows: the source and the model, or the amber line of a fallback; `parts` is the same
 *            line as the fact lays it out (what leads, the model, what trails), joined by its real separators
 *   why      why this model, or what a fallback left; '' for a work that follows Main (the sheet's head)
 *   faceWhy  the part of `why` the card's face says: a choice (FACE_BASES), rules that could not choose and what a
 *            fallback left, never an inherited basis
 *   pending  the route, binding or cited choice changing at the next step
 *   cited    what was cited for the primary (the acting choice when the fact names no primary)
 *   nextCited  what was cited for the waiting choice: `lead.pending.cited` alone, whatever else the fact lacks
 *   retryName  what Return and Wait will try, which can differ from the primary left (Main only for a follower)
 */
export function leadView(lead, { index = null, since = '', queued = false, routing = null } = {}) {
    const said = describeRoute(index, lead);
    if (!said) {
        if (!rulesPending(lead)) return null;
        const name = tr('model.row.rules', 'By my rules');
        return { said: null, basis: 'rules', name, parts: ['', name, ''], faceWhy: '', pending: '' };
    }
    const basis = String(lead.basis || '');
    const fallback = basis === 'fallback';
    const primary = normalizeRoute(lead.primary);
    const pending = normalizeRoute(lead.pending);
    // A newly accepted primary can be published before the acting call changes (CLIENT_CONTRACT §5).
    const sameModel = sameRoute(pending, said.route);
    // The same route and person, another scope: a wait card's move becomes the work's own choice.
    const workChoice = sameModel && lead.cause === 'wait_card' && lead.pending?.basis === 'owner';
    // A fallback, a switch or a wait card left the `primary`; without any of them it is only named, never "left".
    const departed = fallback || Boolean(lead.cause || lead.since);
    const pendingCited = citation(lead.pending);
    // Cited with words the acting choice does not have, the same model is still a new choice.
    const bindingChanged = workChoice || (pendingCited && !sameCitation(pendingCited, citation(lead)))
        || (lead.pending?.basis && (lead.pending.basis !== basis
            || (basis === 'mind' && Boolean(lead.pending.own) !== Boolean(lead.own))));
    const hasPending = Boolean(pending && (!sameModel || bindingChanged));
    const nextCited = hasPending ? pendingCited : null;
    const primaryCited = citation(primary ? lead.primary : lead);
    // Nothing was left and the waiting choice carries the primary's own quotation: one record, said once.
    const repeated = !departed && sameRoute(primary, pending) && sameCitation(primaryCited, nextCited);
    const pendingSaid = hasPending ? describeRoute(index, pending) : null;
    const primarySaid = primary ? describeRoute(index, primary) : null;
    const pendingCollides = Boolean(!sameModel && pendingSaid && pendingSaid.short === said.short);
    const primaryCollides = Boolean(primarySaid && !sameRoute(primary, said.route) && primarySaid.short === said.short);
    const forceDisambiguate = pendingCollides || primaryCollides;
    const sameSourceCollision = (other) => Boolean(other && shortSourceLabel(said, index) === shortSourceLabel(other, index)
        && said.id !== other.id);
    const useFullId = (pendingCollides && sameSourceCollision(pendingSaid))
        || (primaryCollides && sameSourceCollision(primarySaid));
    const displayModel = useFullId ? said.id : said.short;
    const qualifyShort = (described, qualify, other = null) => {
        if (!described) return '';
        if (!qualify) return described.short;
        const source = shortSourceLabel(described, index);
        const otherSource = other ? shortSourceLabel(other, index) : '';
        const name = other && source === otherSource && described.id !== other.id ? described.id : described.short;
        return source ? `${source} · ${name}` : name;
    };
    // What the acting route left: Main for a work that followed it, else the model that was the work's own.
    const leftMain = primary && lead.primary.basis === 'main';
    const primaryLabel = qualifyShort(primarySaid, primaryCollides, said);
    const leftName = primary ? (leftMain ? tx('Main') : primaryLabel) : '';
    // `primary` is history, `retry_target` the future: its basis `main` follows Main, another names its model. A
    // target without a basis stays named; without a target the primary answers.
    const retryRoute = fallback && normalizeRoute(lead.retry_target);
    const retryBasis = retryRoute ? lead.retry_target.basis : lead.primary?.basis;
    const retryMain = retryBasis === 'main';
    const retry = retryRoute && !retryMain && describeRoute(index, retryRoute);
    const retryPeer = retry && [primarySaid, said].find((other) => other?.short === retry.short && !sameRoute(other.route, retry.route));
    const retryName = retry ? qualifyShort(retry, retryPeer || retry.computer || retry.route.use_local, retryPeer)
        : retryMain ? tx('Main') : leftName;
    const leftWords = primary && departed ? (leftMain ? fmt('left Main ({model})', { model: primaryLabel })
        : fmt('left {model}', { model: leftName })) : '';
    // The waiting route is the primary's own: the card's face names it once, in the pending words.
    const left = hasPending && sameRoute(primary, pending)
        && (!lead.pending.basis || lead.pending.basis === lead.primary.basis) ? '' : leftWords;
    const origin = tr('model.fallback.settings', 'fallback from Settings');
    const facePrefix = cardFaceSourcePrefix(said, index, { forceDisambiguate });
    const modelWord = fallback && facePrefix ? `${facePrefix} · ${displayModel}` : displayModel;
    const parts = [fallback ? origin : facePrefix, modelWord, fallback && since ? fmt('since {time}', { time: since }) : ''];
    // The basis the words name: a room's model nobody chose there is its initial one (`lead.copied`), and a primary
    // Ouroboros chose itself (`lead.own`) is no passing switch.
    const basisKey = basis === 'room' && lead.copied === true ? 'copied' : basis === 'mind' && lead.own === true ? 'own'
        : basis === 'owner' && lead.cause === 'wait_card' ? 'wait_card' : basis;
    // The chat's own model opened a work its rules could not choose for; a model picked since is said as that choice.
    const unruled = rulesUnapplied(routing) && ['main', 'room'].includes(basis) ? tr('model.basis.unruled', 'your model rules were not applied') : '';
    const faceBasis = basisKey === 'owner_words' || basisKey === 'owner_press'
        ? tr('model.basis.cited_choice', 'Ouroboros chose it')
        : FACE_BASES.has(basisKey) ? basisWords(basisKey) : unruled;
    // When the route stays, the fact that changes is who chooses it. Say the choice in place of a second model name.
    const nextBasis = lead.pending?.own ? 'own' : lead.pending?.basis;
    const nextBasisWords = !hasPending || !sameModel ? ''
        : workChoice ? tr('model.pending.work_choice', 'your choice for this work') : basisWords(nextBasis);
    const nextChoice = nextBasis === 'owner' && !workChoice ? tr('model.pending.owner_choice', 'your choice')
        : ['owner_words', 'owner_press', 'mind', 'own'].includes(nextBasis)
            ? tr('model.pending.mind_choice', "Ouroboros's choice") : nextBasisWords;
    const nextStep = (choice) => fmt(queued ? 'At start: {choice}' : 'Next step: {choice}', { choice });
    return {
        said, basis, basisKey, fallback, primary, departed, repeated, primaryLabel, leftName, retryName, retryMain,
        retryFollows: retryMain, retryRoute: retryRoute || primary, retryBasis, since, parts, nextCited,
        cited: repeated ? null : primaryCited,
        pendingWhy: nextBasisWords ? nextStep(nextBasisWords) : '',
        name: parts.filter(Boolean).join(' · '),
        why: fallback ? left : [basis === 'main' ? '' : basisWords(basisKey), unruled, left].filter(Boolean).join(' · '),
        // The sheet names what was left even where the face leaves it to the pending words.
        headWhy: fallback ? '' : [basis === 'main' ? '' : basisWords(basisKey), unruled, leftWords].filter(Boolean).join(' · '),
        faceWhy: fallback ? left : [faceBasis, left].filter(Boolean).join(' · '),
        pending: !hasPending ? '' : sameModel ? nextStep(nextChoice)
            : fmt(queued ? '→ {model} when it starts' : '→ {model} at the next step', { model: qualifyShort(pendingSaid, pendingCollides, said) }),
        cause: causeWords(lead.cause),
    };
}

/* --- the fact's node: built once, written in place, taken away with its work's fact --- */

function buildFact(record, deps) {
    const host = record.modelEl || record.metaEl;
    const doc = host.ownerDocument || globalThis.document;
    const part = nodeOf(doc, 'span', 'chat-live-meta-part card-model');
    part.dataset.cardModel = '';
    const run = nodeOf(doc, 'span', 'card-model-run');
    // The narrow card can place any of these words on a separate line; a gap separates them in either arrangement.
    const piece = (name) => {
        const made = nodeOf(doc, 'span', `chat-live-meta-text card-model-${name}`);
        made.dataset.i18nSkip = '';
        const words = nodeOf(doc, 'span', 'card-model-words');
        made.append(words);
        return [made, words];
    };
    const [tier, tierWords] = piece('tier');
    const [why, whyWords] = piece('why');
    const [pending, pendingWords] = piece('pending');
    part.append(run, why, tier, pending);
    host.append(part);
    if (record.modelEl) record.modelEl.hidden = false;
    const state = { host, ownsSlot: Boolean(record.modelEl), part, run, fact: null, mark: null, name: null,
        pillTier: null, computer: null, why, whyWords, pending, pendingWords, tier, tierWords, doc, deps, view: null,
        markKey: null, computerKey: '', pressable: null, pendingRetry: null, tierSaving: false };
    record.cardModel = state;
    return state;
}

// The fact as a button (the server offers the control) or as text (it does not); swapped only when that changes.
function shapeFact(record, state, pressable) {
    if (state.pressable === pressable) return;
    if (openPopover?.record === record) openPopover.close({ focus: false });  // its anchor goes with the control
    state.pressable = pressable;
    const { doc } = state;
    const fact = nodeOf(doc, pressable ? 'button' : 'span',
        pressable ? 'card-model-fact btn btn-sm btn-ghost' : 'card-model-fact');
    if (pressable) {
        fact.setAttribute('aria-haspopup', 'dialog');
        fact.setAttribute('aria-expanded', 'false');
        fact.addEventListener('click', (event) => {
            event.stopPropagation?.();  // the card's own press opens its Details; this one opens the list
            if (openPopover?.record === record) openPopover.close({ focus: false });
            else openCardModel(record);
        });
    }
    const mark = nodeOf(doc, 'span', 'card-model-mark');
    mark.setAttribute('aria-hidden', 'true');
    // Source, model and fallback time are separate spans: a source can give way without clipping a short model name.
    const name = nodeOf(doc, 'span', 'card-model-name');
    name.append(nodeOf(doc, 'span', 'card-model-lead'), nodeOf(doc, 'span', 'card-model-id'), nodeOf(doc, 'span', 'card-model-tail'));
    const pillTier = nodeOf(doc, 'span', 'card-model-pill-tier');
    const computer = nodeOf(doc, 'span', 'card-model-computer');
    for (const node of [name, pillTier, computer]) node.dataset.i18nSkip = '';
    for (const node of [pillTier, computer]) node.hidden = true;
    fact.append(mark, name, pillTier, computer);
    if (pressable) {
        const caret = nodeOf(doc, 'span', 'card-model-caret');
        caret.setAttribute('aria-hidden', 'true');
        caret.innerHTML = controlIcon('chevron', 11);
        fact.append(caret);
    }
    state.fact?.remove();
    Object.assign(state, { fact, mark, name, pillTier, computer, markKey: null, computerKey: '' });
    state.run.replaceChildren(fact);
}

// A subscription's mark is drawn from the catalog's descriptor (model_source_mark.js), which only a read brings:
// a fact that needs it asks for that read once per store (askCatalog). The repaint when the catalog changes is the
// room's (followCardCatalogue): over its own live record map, through its stable-viewport seam. No timer: the store
// says when it changed, and the composer's chip repaints on the same notify (composer_model.js).
const catalogAsked = new WeakSet();  // the stores this module asked for their first read

function askCatalog(store) {
    // Once per store: a failed read is the store's to say and to retry, never a loop of this one.
    const status = store.status?.();
    if (!catalogAsked.has(store) && status && !status.read && !status.reading) {
        catalogAsked.add(store);
        void store.read?.();
    }
}

function removeFact(record, { teardown = false } = {}) {
    const state = record?.cardModel;
    if (!state) return false;
    if (openPopover?.record === record) openPopover.close({ focus: false });
    Object.assign(record, { cardModel: null, lead: null, leadModelDetail: '', processingDetail: '' });
    if (teardown) return true;  // the card itself goes: its nodes are released with it, its line needs no rewrite
    state.part.remove();
    if (state.ownsSlot) state.host.hidden = true;
    state.deps.rerender(record);  // the line names the model itself again
    return true;
}

/** Releases a card's model fact when the card itself is torn down (chat.js disposeLiveCard): the open popover
 *  stops, and the line is not rewritten — the card's own nodes are released right after. */
export function disposeCardModel(record) {
    return removeFact(record, { teardown: true });
}

/** Repaint mounted cards inside the room's stable viewport on a catalogue or connection change.
 *  A remount keeps its record. Disposal removes it. Reusing the view avoids adopting tiers or starting reads. */
export function followCardCatalogue({ store = modelCatalog, records, viewport = (write) => write() } = {}) {
    if (!records || typeof store?.subscribe !== 'function') return () => {};
    const snapshot = () => [store.catalog?.(), store.remoteEngines?.(), store.connections?.()];
    let last = snapshot();
    return store.subscribe(() => {
        const current = snapshot();
        if (current.every((value, i) => value === last[i])) return;
        last = current;
        const cards = [...records.values()].filter((record) => record?.cardModel?.view?.lead);
        if (!cards.length) return;  // nothing to repaint: the seam is not entered
        viewport(() => {
            for (const record of cards) {
                const state = record.cardModel;
                if (state) paintCardModel(record, state.view);
            }
        });
    });
}

/**
 * The server's call resolver includes authored fallback tiers. Older bodies without that fact retain the
 * primary's resolution: own choice, then Main's while following Main, else the default.
 */
export function workTier(view) {
    const own = String(view?.processing?.choice || '');
    if (rulesPending(view?.lead)) return acceleratedTier(own) ? '' : own;
    if (typeof view?.processing?.resolved === 'string') return view.processing.resolved;
    // Only a legacy card needs to reconstruct inheritance. A new model receipt awaits the server's resolution.
    if (processingTarget(view?.processing) !== undefined) return own;
    const follows = view?.said?.basis === 'main' || Boolean(view?.said?.fallback && view?.said?.retryFollows);
    return resolvedTier({ choice: own, follows, tiers: view?.tiers || null });
}

// The chooser acts on the next call; the card's fact and last receipt stay on the acting/observed route.
function nextChoice({ lead, said, main, processing }) {
    const pending = normalizeRoute(lead.pending);
    const basis = pending ? lead.pending.basis : said.basis;
    const follows = basis === 'main';
    const own = (pending ? lead.pending : lead).own === true;
    // A target belongs to the published lead (including a pending switch), never a separately read Main.
    return { route: pending || (processingTarget(processing) === undefined && follows && main) || said.said?.route || null, follows, pending,
        explicit: (own || EXPLICIT_LEADS.has(basis)) && Boolean(pending || lead.cause !== 'wait_card') };
}

function cardLeadView(record, lead, view, index) {
    return leadView(lead, { index, since: clockTime(view.sinceMs), queued: Boolean(view.queued), routing: record.routingResult });
}

/**
 * Paints one card's model fact. `view` is `{ lead, target, canWait, main, queued, sinceMs, processing, tiers }`: the published
 * fact, the task id the server's `model` control acts on ('' when it offers none), whether the turn's surface allows
 * `Wait`, Main's route, whether the work has not started, the fact's `since` in epoch milliseconds, the work's tier fact
 * (`works[].processing`) and the tiers Main and a lead take (`processing_tiers`); null takes the fact away.
 * Returns whether a fact stands on the card.
 */
export function paintCardModel(record, view, deps = {}) {
    if (!record?.modelEl && !record?.metaEl) return false;
    const lead = view?.lead;
    if (!normalizeRoute(lead) && !rulesPending(lead)) { removeFact(record); return false; }
    const fresh = !record.cardModel;
    const state = record.cardModel || buildFact(record, { store: modelCatalog, act: taskModel, toast: showToast,
        rerender: renderLiveCardMeta, coarse: isCoarsePointer, stack: isStackLayout,
        place: (popup, anchor) => bindPopoverPosition(popup, { anchor, align: 'start' }), ...deps });
    const said = cardLeadView(record, lead, view, state.deps.store.index());
    // A repaint of the view a card already holds brings no new tiers, so it adopts none; only a view from the server does.
    const replay = view === state.view;
    const nextTarget = String(view.target || '');
    if (state.view && state.view.target !== nextTarget) state.pendingRetry = null;
    state.view = { ...view, lead, target: nextTarget, canWait: view.canWait !== false,
        main: normalizeRoute(view.main), said };
    if (view.tiers && !replay) state.deps.store.adoptTiers?.(view.tiers);
    record.lead = lead;
    if (state.ownsSlot && state.host.hidden) state.host.hidden = false;
    const pressable = Boolean(state.view.target);
    shapeFact(record, state, pressable);
    // The mark itself is the identity: what it is drawn from (a subscription's `credentialHarness`) can arrive
    // after the words it stands beside, and a key of hand-picked fields would hide that change.
    const route = said.said;
    const mark = route ? sourceMark(route) : RULES_MARK;
    if (mark !== state.markKey) { state.markKey = mark; state.mark.innerHTML = mark; }
    if (route && (route.lane === 'subscription' || route.lane === 'remote' || route.kind === 'openai')) {
        askCatalog(state.deps.store);
    }
    const computer = route?.computer;
    const where = computer ? (route.computerLabel || computer) : '';
    const computerKey = computer ? `${computer}\0${where}` : '';
    if (computerKey !== state.computerKey) {
        state.computerKey = computerKey;
        state.computer.innerHTML = computer
            ? `·${computerMarkHtml(computer, { engines: [{ name: computer, label: where }] }, { size: 12 })}`
            : '';
    }
    state.computer.hidden = !computer;
    // Whose model this is rides the node as its look: the default is quiet, a choice stronger, a fallback amber.
    state.part.dataset.basis = said.fallback ? 'fallback' : said.basis === 'main' ? 'main' : 'own';
    state.fact.classList.toggle('model-fallback', said.fallback);
    if (pressable) {
        state.fact.classList.toggle('btn-warn', said.fallback);
        state.fact.classList.toggle('btn-ghost', !said.fallback);
    }
    if (sayCardModel(record, state, where) || fresh) state.deps.rerender(record);
    if (openPopover?.record === record) openPopover.sync();
    return true;
}

// A dictionary arrival changes the mounted face and the derived Details, not the offer or its gesture.
// The sheet has separate reads and can rebuild its controls in sync(); a passive repaint must not call it.
export function resayCardModel(record, retained) {
    const state = record?.cardModel, view = state?.view;
    if (!view) return;
    const said = cardLeadView(record, view.lead, view, state.deps.store.index());
    if (!said) return;
    state.view = { ...view, said };  // an in-flight press can still hold the prior snapshot
    sayCardModel(record, state, said.said?.computer ? (said.said.computerLabel || said.said.computer) : '', retained);
    if (openPopover?.record === record) openPopover.paintRefusal();
}

function sayCardModel(record, state, where, retained) {
    const { said } = state.view;
    const route = said.said;
    const show = (node, words, slot = node) => {
        writeTextInPlace(node, words, retained);
        slot.hidden = !words;
    };
    const [leads, id, tail] = state.name.children;
    // The amber line wraps; ordinary source and model words are kept together.
    show(leads, said.parts[0] ? `${said.parts[0]}${said.fallback ? ' ' : '\u00a0· '}` : '');
    writeTextInPlace(id, said.parts[1], retained);
    show(tail, said.parts[2] ? ` ${said.parts[2]}` : '');
    const tier = workTier(state.view);
    const namedTier = tierNamed(tier) ? tierWord(tier) : '';
    // A witnessed pending switch resolves the next step's tier. Keep it beside that model.
    const nextTier = said.pending && processingTarget(state.view.processing) !== undefined ? namedTier : '';
    const inPillTier = route && !said.fallback && !nextTier ? namedTier : '';
    show(state.pillTier, inPillTier ? ` ·\u00a0${inPillTier}` : '');
    show(state.whyWords, said.faceWhy, state.why);
    show(state.pendingWords, nextTier ? `${said.pending} · ${nextTier}` : said.pending, state.pending);
    // A fallback's named tier follows what it left; a gap parts it from the other facts, so a wrap strands no separator.
    // The newest call's receipt is Details' (below), never the face's.
    show(state.tierWords, said.fallback && !nextTier ? namedTier : '', state.tier);
    // Full model/source/basis provenance rides into the existing Agent model row in Details, with what the owner's model
    // rules did for the work, which says their own basis (model_routing.js); receipt rides in Processing.
    const routed = routingFact(record.routingResult);
    const leadDetail = route ? [
        route.sourceLabel,
        route.id,
        where ? fmt('on {where}', { where }) : '',
        routed && said.basisKey === 'rules' ? '' : basisWords(said.basisKey),
        routed,
    ].filter(Boolean).join(' · ') : said.name;
    const leadDetailChanged = (record.leadModelDetail || '') !== leadDetail;
    record.leadModelDetail = leadDetail;
    const receipt = receiptWords(state.view.processing?.last);
    const detail = receipt ? fmt('{tier} · last call: {receipt}', { tier: state.view.processing?.choice || !tier ? tierWord(tier)
        : fmt('Default · {tier}', { tier: tierWord(tier) }), receipt }) : '';
    const detailChanged = (record.processingDetail || '') !== detail;
    record.processingDetail = detail;
    if (state.pressable) {
        // WCAG 2.5.3 Label in Name: begin with every visible word inside the pill in order, then full route, basis & role.
        const visible = [said.fallback ? said.parts.filter(Boolean).join(' ') : said.name, inPillTier, where].filter(Boolean).join(' · ');
        const fullId = route?.id && route.id !== route.short && !visible.includes(route.id) ? route.id : '';
        const extraSource = route?.sourceLabel && said.parts[0] !== route.sourceLabel
            && !said.parts[1].startsWith(`${route.sourceLabel} · `) ? route.sourceLabel : '';
        const extraBasis = !route || said.fallback ? '' : basisWords(said.basisKey);
        const label = [visible, fullId, extraSource, extraBasis, tr('model.card.aria_role', "this work's model")].filter(Boolean).join(', ');
        if (state.fact.getAttribute('aria-label') !== label) state.fact.setAttribute('aria-label', label);
    }
    return detailChanged || leadDetailChanged;
}

const sameFact = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
const sameLead = (now, before) => now?.target === before.target && sameFact(now.lead, before.lead)
    && (!before.said.fallback || !before.said.retryMain || sameFact(now.main, before.main));
const tierChoice = (fact) => [fact?.choice || '', fact?.source, fact?.bound, fact?.withheld, fact?.resolved,
    fact?.task_attempt, processingTarget(fact)];

/**
 * Model and tier describe one destination. Never put an old answer (including a replay) over another window's
 * newer projection. A new call receipt alone can arrive independently of both.
 */
function adoptAnswer(record, state, before, { lead = null, processing = null } = {}) {
    const now = state.view;
    if (record.cardModel !== state || !now?.target || !sameLead(now, before)
        || !sameFact(tierChoice(now.processing), tierChoice(before.processing))) return false;
    const next = { ...now };
    if (normalizeRoute(lead)) {
        Object.assign(next, { lead, sinceMs: lead.since === now.lead.since ? now.sinceMs : null });
    } else if (typeof processing?.choice !== 'string') return false;
    const prior = now.processing;
    // Model-only answers have no evidence that an acceleration follows. The next state read will say.
    next.processing = processing ? { ...processing } : unconfirmedTier(prior);
    if (processingTarget(prior) !== undefined && processingTarget(processing) === undefined) {
        next.processing.processing_target = lead ? '' : processingTarget(prior);
    }
    for (const key of ['last', 'task_attempt', 'standard_retry']) {
        if (prior?.[key] !== undefined) next.processing[key] = prior[key];
        else delete next.processing[key];
    }
    return paintCardModel(record, next);
}

// Keep a portable choice and the way back to Default while the connection is unconfirmed.
function unconfirmedTier(prior) {
    return acceleratedTier(prior?.choice) ? { choice: '', withheld: prior.choice }
        : { choice: prior?.choice || '', source: prior?.source, withheld: prior?.withheld };
}

/* --- the popover: this work's acts, then the capsule's list of models --- */

// A full receipt with the longest tier name; it sizes the slot at this width and language, even before a reply.
const RECEIPT_SIZER = () => receiptWords({ requested: 'ultrafast', submitted: '', observed: '', observedNative: ['auto'] });

/** Opens the Model sheet of a card whose fact is pressable; null when the server offers no control for it. */
export function openCardModel(record) {
    const state = record?.cardModel;
    if (!state?.view?.target) return null;
    openPopover?.close({ focus: false });
    const { doc, deps } = state;
    const { store } = deps;
    // Above the field: whose model this is, a refusal said where it was pressed, and a fallback's own acts.
    const head = nodeOf(doc, 'div', 'card-model-head');
    const title = nodeOf(doc, 'div', 'card-model-pop-title');
    const acts = nodeOf(doc, 'div', 'card-model-acts');
    // The refusal and its Retry label translate together inside this skipped subtree.
    const refusal = nodeOf(doc, 'p', 'card-model-refusal');
    refusal.setAttribute('role', 'status');
    refusal.hidden = true;
    const refusalText = nodeOf(doc, 'span', 'card-model-refusal-words');
    const retry = nodeOf(doc, 'button', 'btn btn-sm btn-default card-model-retry');
    refusal.append(refusalText, retry);
    // The hidden example sizes the slot; the actual receipt can scroll without moving the choices beneath it.
    const servedBox = nodeOf(doc, 'div', 'card-model-servedbox');
    const served = nodeOf(doc, 'div', 'card-model-served scroll-fade-y');
    const servedSizer = nodeOf(doc, 'p', 'card-model-served-sizer');
    for (const node of [title, refusal, served, servedSizer]) node.dataset.i18nSkip = '';
    servedSizer.setAttribute('aria-hidden', 'true');
    servedBox.append(served, servedSizer);
    head.append(title, servedBox, refusal, acts);
    // The attribute overlay keeps this chrome label current when the interface language changes.
    const disposeServedFade = bindScrollFade(served, { region: 'Call receipt' });
    let busy = false;
    let closed = false;
    let actsKey = null, mediaKey = null, mediaRead = null;
    let mediaAllowed;
    let headKey = null;
    const unwatchHead = [];
    let sheet = null;
    // Retry state on the owning card (`state.pendingRetry`), surviving focus dismissal,
    // repeated 503s, and out-of-order completions (`state.actSeq`), and keeping the original press's view
    // (`origin`) so a replayed historical receipt never overwrites newer published server state (`adoptAnswer`).
    let transientRefusal = null;
    function paintRefusal() {
        if (state.pendingRetry && state.pendingRetry.origin.target !== state.view?.target) state.pendingRetry = null;
        const error = state.pendingRetry?.error || transientRefusal;
        if (error) write(refusalText, refusalWords(error).words);
        if (state.pendingRetry) write(retry, tx('Retry'));
        retry.hidden = !state.pendingRetry;
        refusal.hidden = !error;
    }
    paintRefusal();
    let unsubscribe = () => {};
    let detailAsked = null;  // the routed value whose own endpoints this sheet asked for
    const view = () => state.view;
    const next = () => nextChoice(view());
    function readTierDetail() {
        const { route } = next();
        if (!route) return;
        const asking = `${routeKey(route)}|${store.detailEpoch?.() ?? ''}`;  // again after another connection's drop
        if (asking === detailAsked) return;
        detailAsked = asking;
        void store.readDetail?.(route);
    }
    const follows = () => next().follows;
    function sayMedia() {
        const label = acts.querySelector('[data-act="media"] .card-model-act-label');
        if (label) write(label, mediaSharingWords(mediaAllowed));
    }
    // Keep the status on this work's own permission; a broader room's permission isn't changed here.
    function observeMedia(route) {
        const { target } = view();
        const key = route ? JSON.stringify([target, route.model, route.use_local]) : null;
        if (mediaKey === key) return;
        mediaKey = key;
        mediaAllowed = undefined;
        if (!route) return;
        sayMedia();
        const asked = mediaRead = {};
        const requestId = globalThis.crypto?.randomUUID?.() || `card-model-preview-${Date.now()}-${++serial}`;
        void readMediaSharing((confirmation) => deps.act(target, requestId, { action: 'set', model: route.model,
            use_local: route.use_local, [CONFIRMATION_FIELD]: confirmation }), 'work').then((allowed) => {
            if (!closed && mediaKey === key && mediaRead === asked) {
                mediaAllowed = allowed;
                sayMedia();
                sheet?.reposition();
            }
        });
    }

    // Freeze the act at the press. Confirmation can add an answer, but Retry never rebuilds the act from a newer view.
    async function run(body, { origin = view(), requestId = globalThis.crypto?.randomUUID?.() || `card-model-${Date.now()}-${++serial}`,
        mediaScope = '', replay = false } = {}) {
        if (busy || state.tierSaving || closed) return;
        const { action, processing: tier } = body;
        if (!replay && acceleratedTier(tier)) {
            const target = processingTarget(origin.processing);
            if (target === '' || !nextChoice(origin).route) return;
            if (target) body = { ...body, if_target: target };
        }
        busy = true;
        // The tier write outlives this sheet. A reopened one must wait for the same answer.
        if (action === 'processing') state.tierSaving = true;
        const mySeq = (state.actSeq = (state.actSeq || 0) + 1);
        state.pendingRetry = null;
        transientRefusal = null;
        const say = modalNotice(sheet?.el, deps.toast);  // named at the press: a tier's answer stands in the sheet it leaves open
        paintRefusal();
        sheet?.el.setAttribute('aria-busy', 'true');
        sheet?.paint();
        let reply;
        try {
            reply = await sendAct(deps.act, origin.target, requestId, body, { ask: deps.confirm, mediaScope, replay });
            if (state.actSeq !== mySeq) return;
            if (reply?.ok !== true) throw new Error();  // an unreadable 200 also lost its receipt
            const applied = tx(APPLIED_WORDS[reply.applied] || '');
            if (action === 'processing') {
                // Retry returns the original receipt even if another window has since restored the
                // exact tier and connection we started on. Only the new state read can settle it.
                const historical = replay && (acceleratedTier(tier) || processingTarget(origin.processing) !== undefined);
                const took = !historical && adoptAnswer(record, state, origin, { processing: reply.processing });
                if (!took || reply.processing?.withheld) {
                    say('Choice saved. Check the current tier for this work.', 'info');
                    return;
                }
                const words = tier ? fmt('{tier} for this work.', { tier: tierWord(tier) }) : tr('model.tier.default_work', 'Default tier for this work.');
                say(`${words} ${applied}`.trim(), 'ok', { translate: false });
                return;
            }
            if (!mediaScope) {
                const historical = body.if_fallback && !sameLead(view(), origin);
                const retried = RETRY_WORDS[action];
                let words = applied || tx('The model was changed.');
                if (action === 'keep') words = fmt(historical ? 'Your choice to keep {model} was saved.'
                    : 'Stays on {model}: your choice from now on.', { model: origin.said.said.short });
                if (retried) {
                    const model = receiptTarget(reply.lead, store.index());
                    const [named, bare] = historical ? retried.saved : retried[reply.applied] || retried.next_step;
                    words = model ? fmt(named, { model }) : tx(bare);
                }
                deps.toast(words, 'ok', { translate: false });
            }
            // The answer's own fact stands on the card until the next state body says it again.
            adoptAnswer(record, state, origin, reply);
            void store.readRecents();  // the server wrote this act into the recent models
            close({ focus: true });
            if (mediaScope) showMediaSharingSaved(state.fact, deps.toast);
        } catch (error) {
            if (reply?.ok === true) throw error;  // a rendering error cannot reopen a confirmed act
            if (error?.declined || state.actSeq !== mySeq) return;  // declined or superseded: leave newer state untouched
            const said = refusalWords(error);
            if (body.if_target && error?.status === 409) {
                // Retire the stale target only if this is still the view that made the request.
                adoptAnswer(record, state, origin, { processing: { ...unconfirmedTier(origin.processing), processing_target: '' } });
            }
            state.pendingRetry = said.retry ? { body, requestId, mediaScope, error, origin, replay: true } : null;
            if (!closed) transientRefusal = said.retry ? null : error;
            else if (!said.retry || openPopover?.record !== record) {
                deps.toast(said.words, 'error', { translate: false });  // refusalWords already translated it
            }
        } finally {
            busy = false;
            if (action === 'processing') state.tierSaving = false;
            // Card receipts carry no fresh processing target. Re-read even after dismissal or a conflict.
            if (state.actSeq === mySeq && record.cardModel === state) {
                void record.refreshState?.();
                if (mediaScope) mediaKey = null;
                if (openPopover?.record === record) {
                    openPopover.popup.removeAttribute('aria-busy');
                    openPopover.sync();
                }
            }
        }
    }
    // Main's row follows Main; any other row is that route, Main's model now included (a model row is always itself).
    // The route still serving a pending switch is a choice again: it cancels the switch before the next step. So is
    // the route it is on, on a server engine: sent as a set, it is where this work's own answer is given when the
    // server asks for one, and like any set it makes the route this work's own choice.
    const pick = (route) => {
        const choice = next();
        if (!route) return choice.follows ? close({ focus: true }) : run({ action: 'follow' });
        if (!choice.follows && !view().said.fallback && !choice.pending && sameRoute(route, choice.route)
            && !routeSource(route).startsWith('remote:')) return close({ focus: true });
        return run({ action: 'set', model: route.model, use_local: route.use_local });
    };

    // What the sheet's head says, in lines of `[words, citation]`: a quotation stands on the line of the record it was
    // published on, so the waiting choice never shares a line with the primary's.
    function headLines({ lead, said }) {
        const primary = said.repeated ? null : lead.primary;
        const primaryWhy = primary?.own ? basisWords('own') : said.cited && primary ? basisWords(primary.basis) : '';
        const current = said.fallback
            ? [said.cause, said.leftName
                ? fmt(said.since ? 'Left {model} at {time}' : 'Left {model}', { model: said.leftName, time: said.since })
                : said.name]
            : [tr('model.popover.title', 'Model for this work'), said.said ? (said.headWhy || basisWords(said.basisKey)) : said.name];
        // A primary nothing left takes a neutral word, where the sheet has something to say about it.
        if (!said.departed && (primaryWhy || (primary && said.cited))) {
            current.push(fmt('Primary: {model}', { model: said.primaryLabel }));
        }
        current.push(primaryWhy);
        // The waiting choice's words say who made it where its own marker does not.
        const change = [said.pendingWhy || said.pending,
            said.nextCited && !said.pendingWhy ? basisWords(lead.pending.basis) : ''];
        const line = (words, cited) => [words.filter(Boolean).join(' · '), cited];
        return said.cited && change.some(Boolean) ? [line(current, said.cited), line(change, said.nextCited)]
            : [line([...current, ...change], said.cited || said.nextCited)];
    }

    function releaseHead() {
        unwatchHead.splice(0).forEach((unwatch) => unwatch());
        for (const line of title.querySelectorAll('.card-model-pop-line')) releaseClampFade(line);
    }

    function quoteLine(heading, cited) {
        const words = nodeOf(doc, 'span', 'card-model-pop-words', heading);
        if (!cited) { title.append(words); return; }
        const line = nodeOf(doc, 'p', 'card-model-pop-line');
        const quote = nodeOf(doc, 'span', 'card-model-cited', cited.text);
        quote.dataset.i18nAuthored = '';
        line.append(words, nodeOf(doc, 'span', '', ' “'), quote, nodeOf(doc, 'span', '', '”'));
        title.append(line);
        if (cited.clipped) title.append(nodeOf(doc, 'span', 'card-model-cited-note',
            tr('model.cited.excerpt', 'Excerpt; the original quotation is longer.')));
        // The published words stay intact, including whitespace and case. Only CSS clips them.
        const cut = () => line.scrollHeight > line.clientHeight + 1;
        const toggle = clampWithToggle(line, title, {
            scrollRegion: tr('model.cited.source', 'What Ouroboros cited'),
            fit: (_node, _text, _lines, onFit) => onFit(cut()),
            onDomWrite: (write) => {
                const changed = write();
                if (line.dataset.expanded !== '1') line.scrollTop = 0;
                sheet?.reposition();
                return changed;
            },
        });
        unwatchHead.push(observeLayout(doc.defaultView, [line], () => {
            if (line.dataset.expanded !== '1') toggle.hidden = !cut();
            sheet?.reposition();
        }));
    }

    function paintHead() {
        const now = view();
        const said = now.said;
        const lines = headLines(now);
        const nextHead = JSON.stringify(lines);
        if (nextHead !== headKey) {
            headKey = nextHead;
            releaseHead();
            title.replaceChildren();
            for (const [heading, cited] of lines) quoteLine(heading, cited);
        }
        write(served, receiptWords(now.processing?.last));
        write(servedSizer, RECEIPT_SIZER());
        // A fallback's exits (`wait` is omitted when the turn's surface cannot park on a wait card); any other work
        // is moved from the list alone (its Main row follows Main).
        const target = retryTargetName(now);
        const offered = said.fallback ? [
            ['return', fmt('Return to {model}', { model: target }),
                said.retryMain && now.main ? fmt('{model} · at the next step', { model: shortName(now.main) })
                    : tr('model.act.return.sub', 'at the next step')],
            ...(now.canWait === false ? [] : [['wait', fmt('Wait for {model}', { model: target }),
                tr('model.act.wait.sub_temporary', 'through quota and temporary failures')]]),
            ['keep', fmt('Keep on {model}', { model: said.said.short }), tr('model.act.keep.sub', 'your choice from now on')],
        ] : [];
        const { route, explicit, pending } = next();
        const mediaRoute = explicit && !pending && routeSource(route).startsWith('remote:') ? route : null;
        observeMedia(mediaRoute);
        if (mediaRoute) offered.push(['media', '', tr('media.sharing.work', 'for this work only')]);
        const key = JSON.stringify(offered);
        if (key === actsKey) return;
        actsKey = key;
        acts.replaceChildren(...offered.map(([action, words, sub]) => {
            const made = nodeOf(doc, 'button', 'card-model-act ui-hit-area');
            made.dataset.act = action;
            made.dataset.i18nSkip = '';
            made.append(nodeOf(doc, 'span', 'card-model-act-label', action === 'media' ? mediaSharingWords(mediaAllowed) : words),
                nodeOf(doc, 'span', 'card-model-act-sub', sub));
            return made;
        }));
        acts.hidden = !offered.length;
    }
    // The strip's words: this work's own tier from its next call (`Applies when it starts.` for a queued one).
    const tierView = () => {
        const now = view();
        const { route, follows, explicit, pending } = next();
        const own = String(now.processing?.choice || '');
        const tier = !pending || processingTarget(now.processing) !== undefined || typeof now.processing?.resolved === 'string' ? workTier(now)
            : (follows || explicit) ? resolvedTier({ choice: own, follows, tiers: now.tiers || store.tiers?.() }) : own;
        const stated = own || !tier ? tierWord(own || tier) : fmt('Default · {tier}', { tier: tierWord(tier) });
        const withheld = !own && typeof now.processing?.withheld === 'string' ? now.processing.withheld : '';
        const account = follows ? store.mainAccount?.(route) ?? null : explicit ? '' : null;
        const index = store.index();
        const here = routeTiers({ index, route, account,
            detail: store.detail?.(route) || null, sourceLabel: describeRoute(index, route)?.sourceLabel });
        const strip = { choice: own, resolved: tier, withheld, target: route ? processingTarget(now.processing) : '',
            busy: busy || state.tierSaving, ...here };
        // Only a confirmed, bound tier is known to have the Main chat's narrower scope.
        const scope = withheld ? heldTierWords(withheld, strip)
            : own && now.processing?.bound === true ? tr('processing.scope.work_bound', 'from the Main chat, for this work’s own calls where it was confirmed (that model, profile or connection); its subagents and calls elsewhere take Default, and a tier chosen here is this work’s own')
            : acceleratedTier(tier) ? (now.queued
                ? tr('processing.scope.work_queued_connection', 'for this work when it starts and its new subagents without their own tier, only on this connection')
                : tr('processing.scope.work_connection', 'for this work from its next call and its new subagents without their own tier, only on this connection'))
            : now.queued ? tr('processing.scope.work_queued_helpers', 'for this work when it starts, and its new subagents without a tier of their own')
            : tr('processing.scope.work_helpers', 'for this work from its next call and its new subagents without a tier of their own; the running call and started subagents keep theirs');
        return { ...strip, scope: `${stated}${withheld ? '. ' : ' · '}${scope}` };
    };

    const keepFocus = (event) => { if (event.target?.closest?.('button')) event.preventDefault(); };
    const onActs = (event) => {
        const made = event.target?.closest?.('.card-model-act');
        if (made?.dataset.act === 'media') {
            const { route, explicit, pending } = next();
            if (explicit && !pending && routeSource(route).startsWith('remote:')) {
                run({ action: 'set', model: route.model, use_local: route.use_local }, { mediaScope: 'work' });
            }
        } else if (made && view().said.fallback) {
            const { lead, said, main } = view();
            const action = made.dataset.act;
            const shown = { ...said.said.route };
            if (lead.role !== undefined) shown.role = lead.role;
            if (action !== 'keep') {
                shown.primary = { ...((said.retryMain && main) || said.retryRoute || main) };
                if (said.retryBasis !== undefined) shown.primary.basis = said.retryBasis;
            }
            run({ action, if_fallback: shown });
        }
    };
    const onRetry = () => {
        const pending = state.pendingRetry;
        if (pending && pending.origin.target === state.view?.target) run(pending.body, pending);
    };
    function close({ focus = false } = {}) {
        if (closed) return;
        closed = true;
        head.removeEventListener('mousedown', keepFocus);
        acts.removeEventListener('click', onActs);
        retry.removeEventListener('click', onRetry);
        unsubscribe();
        releaseHead();
        disposeServedFade();
        sheet?.close({ focus: false });
        if (openPopover === handle) openPopover = null;
        if (state.pressable) state.fact.setAttribute('aria-expanded', 'false');
        if (focus && state.pressable && state.fact.isConnected) state.fact.focus({ preventScroll: true });
    }
    const handle = {
        record, close, paintRefusal,
        get popup() { return sheet?.el || null; },
        // The work's fact changed under the open sheet: its acts and its chosen row follow, or it closes with the control.
        sync() {
            if (closed) return;
            if (!state.view?.target || record.cardModel !== state) { close({ focus: false }); return; }
            readTierDetail();
            paintHead();
            paintRefusal();
            sheet?.paint();
            if (!refusal.hidden) sheet?.reposition();
        },
    };
    paintHead();
    sheet = openModelSheet({
        anchor: state.fact, label: 'Model for this work', head, doc, place: deps.place,
        stack: deps.stack || (() => false), coarse: deps.coarse, returnFocus: state.fact,
        list: {
            store, main: () => view().main, follows,
            current: () => next().route,
            recents: () => store.recents().slice(0, RECENT_ROWS),
            mainRow: 'follow',
            tierOf: (route, { main = false, current = false } = {}) => current ? workTier(view())
                : view().processing?.withheld || tierOnRoute(view().processing?.choice, next().route, route)
                    || resolvedTier({ follows: main, tiers: view().tiers || store.tiers?.() || null }),
            // The Main row is the way to follow Main: its facts say what a press does, or that the work already does.
            mainFacts: () => (follows() ? tr('model.row.follows_main', 'this work follows Main') : tr('model.row.will_follow_main', 'this work will follow Main')),
            onRoute: pick,
            onPin: (route, pinned) => {
                const pinSay = modalNotice(sheet?.el, deps.toast);
                return store.setPinned(route, pinned).catch((error) => pinSay(error?.message || 'Could not change the pinned models.', 'error',
                    { translate: error?.status === undefined || 'server' }));
            },
        },
        tier: { onChoose: (tier) => run({ action: 'processing', processing: tier }), view: tierView,
            mainRoute: () => { const { follows, route } = next(); return follows ? route : null; } },
        onClose: () => { if (!closed) close({ focus: false }); },
    });
    if (state.tierSaving) sheet.el.setAttribute('aria-busy', 'true');
    void store.read();
    void store.readRecents();
    unsubscribe = store.subscribe(() => { if (!closed) { readTierDetail(); paintHead(); sheet?.paint(); } });
    readTierDetail();
    head.addEventListener('mousedown', keepFocus);
    acts.addEventListener('click', onActs);
    retry.addEventListener('click', onRetry);
    state.fact.setAttribute('aria-expanded', 'true');
    openPopover = handle;
    return handle;
}

/** Closes the open sheet, if any (a room that leaves the screen takes its sheet with it). */
export function closeCardModel() {
    openPopover?.close({ focus: false });
    closeModelSheet();
}
