/**
 * A work's model on its card (docs/DESIGN.md "A work's model on its card"): the first fact of the card's facts row, in
 * its own slot (`data-live-model`) just before the telemetry line, said from the server's published fact
 * (CLIENT_CONTRACT §5: `works[].lead`, and `active_chat_activities[].lead` for a direct turn). Because the slot is
 * separate from `data-live-meta`, a repaint of the telemetry line never touches the model fact, and an open sheet
 * keeps its anchor. A finished card or child names its known model in telemetry. A Main portal omits model details;
 * its work's model is on the card in the Project room.
 *
 * Where the server offers the work's `model` control the fact is the shared quiet control, `.btn.btn-sm.btn-ghost`
 * (`.btn-warn` on an unfinished fallback). It opens the Model sheet the composer's capsule opens (model_sheet.js): its
 * Main row is the one way to follow Main, and its facts say so; while the work runs on a fallback its exits stand above
 * the list: Return, Wait (when the turn's surface allows waits) and Keep; at its foot this work's processing tier, from
 * its next call. Each press is one `POST /api/tasks/{id}/model` (CLIENT_CONTRACT §5) whose answer says when it
 * applies; a tier press is its own act and moves nothing else. A refusal is said in the sheet in the owner's words,
 * and one whose decision the server saved (a 503) offers the same request again. Without the control the fact is plain
 * text: a control is the server's decision and is never guessed here. Inside a non-fallback fact stands the compact
 * tier word when not Standard (and the remote server glyph when on another computer). Beside it the face says only
 * what changes the reader's next step (DESIGN principle 7): a choice that is not inherited, what a fallback left and a
 * pending switch. What the newest call was asked, sent and served as is a receipt, never the face's: it stays whole in
 * the sheet's receipt line and Details' Processing row (`receiptWords`). The one receipt that reaches the face is a
 * repeat on Standard the server proved, a short mark of its own in the facts row (standard_retry.js). The basis of an
 * inherited model is the sheet's head, the fact's accessible name and Details' Agent row.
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
import { receiptWords, resolvedTier, routeTiers, tierNamed, tierWord } from './processing_choice.js';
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
        next_step: ['Will try {model} at the next step; the running call finishes.',
            'Will try again at the next step; the running call finishes.'],
        at_start: ['Will try {model} when it starts.', 'Will try again when it starts.'],
    },
    wait: {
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
// A fallback's cause is the failed call's code (lead_fact.fallback_cause). The codes whose condition the wait card
// already names are said in its words (model_wait.js), an API key's own refusal in its card's title. No card waits for
// a server engine this computer may not send to yet, nor for a model that declined the request under its content
// policy (no wait cures that), so those two conditions have their own words here; any other code is shown as the
// server gave it.
const CAUSE_WAIT_REASONS = Object.freeze({ subscription_window_exhausted: 'quota', quota_exhausted: 'quota',
    auth_error: 'auth', auth_required: 'auth', connection_unavailable: 'connection_unavailable' });
const CAUSE_WORDS = Object.freeze({ remote_scope_unconfirmed: 'Sending to the server engine is not confirmed here',
    codex_content_policy_denied: 'An earlier model declined the request under the Codex content policy' });
// The two causes the fact's own words already say: a fallback with no failure code, and the mind's own switch.
const CAUSES_SAID = new Set(['configured fallback', 'switch_model']);
// A refused act by the server's `reason_code`. The last three are 503s: the decision is saved and only its delivery
// failed, so the same request may be sent again.
const REFUSAL_WORDS = Object.freeze({
    task_model_invalid: 'This model was not accepted.',
    request_id_required: 'The request was incomplete. Try again.',
    task_not_live: 'This work has already ended.',
    presence_model_unsupported: 'A place\'s model is set in its place sheet.',
    live_call_model_unsupported: 'A live call keeps the model it started with.',
    wait_model_unsupported: 'This turn cannot wait for a model.',
    not_a_root_task: 'A subagent keeps the model and tier it started with; a change on its work\'s card reaches only that work\'s next steps and its new subagents.',
    model_control_unavailable: 'This work has no saved record yet, so its model cannot be changed.',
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

/**
 * A refused act in the owner's words: `{ words, authored, retry }`. `retry` is true for a 503, whose decision the server
 * saved: the same request id may be sent again. A code this page does not know keeps the server's sentence (`authored`).
 */
export function refusalWords(error) {
    const code = String(error?.body?.reason_code || '');
    const known = REFUSAL_WORDS[code];
    const key = code === 'model_wake_failed' ? 'model.wake.unconfirmed' : `model.refused.${code}`;
    return { words: known ? tr(key, known) : tx(error?.message || error, '', { said: 'server' }), authored: !known,
        retry: Number(error?.status) === 503 };
}
const nodeOf = (doc, tag, className, text) => {
    const made = doc.createElement(tag);
    made.className = className;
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
    const targeted = fallback && Boolean(normalizeRoute(lead.retry_target));
    const retryBasis = targeted ? String(lead.retry_target.basis || '') : '';
    const retryFollows = targeted ? retryBasis === 'main' : Boolean(leftMain);
    const retry = targeted && retryBasis !== 'main' && describeRoute(index, lead.retry_target);
    const retryMain = retryFollows && !retry;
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
        retryFollows, since, parts, nextCited,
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
        markKey: null, computerKey: '', pressable: null, pendingRetry: null };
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
        fact.setAttribute('type', 'button');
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
    name.dataset.i18nSkip = '';
    name.append(nodeOf(doc, 'span', 'card-model-lead'), nodeOf(doc, 'span', 'card-model-id'), nodeOf(doc, 'span', 'card-model-tail'));
    const pillTier = nodeOf(doc, 'span', 'card-model-pill-tier');
    pillTier.dataset.i18nSkip = '';
    pillTier.hidden = true;
    const computer = nodeOf(doc, 'span', 'card-model-computer');
    computer.dataset.i18nSkip = '';
    computer.hidden = true;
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
    record.cardModel = null;
    record.lead = null;
    record.leadModelDetail = '';
    record.processingDetail = '';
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

/** The room's repaint when its catalogue changes, so a descriptor or cross-lane collision that arrives late reaches
 *  mounted cards: one watch for the room's life, over the room's OWN live record map (`records`), each pass inside
 *  the room's stable-viewport seam (`viewport`, chat.js). Only a new catalogue can move a mark or cross-lane label,
 *  so the store's own watch says when: a pin press or a tier announce enters the seam no time. Only records the room
 *  still holds are repainted — its own teardown (disposeLiveCard: disposeCardModel, then the map's removal) took the
 *  disposed ones, and a card detached only for a remount or a reveal stays on the map and repaints. The same view
 *  object goes back in, so a repaint adopts no tiers (paintCardModel) and asks no read. Returns the disposer. */
export function followCardCatalogue({ store = modelCatalog, records, viewport = (write) => write() } = {}) {
    if (!records || typeof store?.subscribe !== 'function') return () => {};
    const mounted = () => [...records.values()].filter((record) => Boolean(record?.cardModel?.view?.lead));
    let lastCatalog = store.catalog?.();
    let lastRemote = store.remoteEngines?.();
    let lastConnections = store.connections?.();
    return store.subscribe(() => {
        const catalog = store.catalog?.();
        const remote = store.remoteEngines?.();
        const connections = store.connections?.();
        if (catalog === lastCatalog && remote === lastRemote && connections === lastConnections) return;
        lastCatalog = catalog;
        lastRemote = remote;
        lastConnections = connections;
        const cards = mounted();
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
    if (rulesPending(view?.lead)) return own;
    if (typeof view?.processing?.resolved === 'string') return view.processing.resolved;
    const follows = view?.said?.basis === 'main' || Boolean(view?.said?.fallback && view?.said?.retryFollows);
    return resolvedTier({ choice: own, follows, tiers: view?.tiers || null });
}

// The chooser acts on the next call; the card's fact and last receipt stay on the acting/observed route.
function nextChoice({ lead, said, main }) {
    const pending = normalizeRoute(lead.pending);
    const basis = pending ? lead.pending.basis : said.basis;
    const follows = basis === 'main';
    const own = (pending ? lead.pending : lead).own === true;
    return { route: pending || (follows && main) || said.said?.route || null, follows, pending,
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
}

function sayCardModel(record, state, where, retained) {
    const { said } = state.view;
    const route = said.said;
    const say = (node, words) => writeTextInPlace(node, words, retained);
    const [leads, id, tail] = state.name.children;
    // The amber line wraps; ordinary source and model words are kept together.
    say(leads, said.parts[0] ? `${said.parts[0]}${said.fallback ? ' ' : '\u00a0· '}` : '');
    leads.hidden = !said.parts[0];
    say(id, said.parts[1]);
    say(tail, said.parts[2] ? ` ${said.parts[2]}` : '');
    tail.hidden = !said.parts[2];
    const tier = workTier(state.view);
    const namedTier = tierNamed(tier) ? tierWord(tier) : '';
    const inPillTier = route && !said.fallback ? namedTier : '';
    say(state.pillTier, inPillTier ? ` ·\u00a0${inPillTier}` : '');
    state.pillTier.hidden = !inPillTier;
    say(state.whyWords, said.faceWhy);
    say(state.pendingWords, said.pending);
    state.why.hidden = !said.faceWhy;
    state.pending.hidden = !said.pending;
    // A fallback's named tier follows what it left; a gap parts it from the other facts, so a wrap strands no separator.
    // The newest call's receipt is Details' (below), never the face's.
    const outsideTier = said.fallback ? namedTier : '';
    say(state.tierWords, outsideTier);
    state.tier.hidden = !outsideTier;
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
const tierChoice = (processing) => [String(processing?.choice || ''), String(processing?.source || '')];

/**
 * An act's answer (`lead` for a model act, `processing` for a tier act) painted onto the card as it stands now, never
 * over the view the act was pressed in (`before`): a body that arrived meanwhile keeps its model, receipt and control.
 * An answer for a control the card no longer offers (withdrawn, or another work's) is dropped, and each part of it
 * stands only where no body has said that part again since the press. Returns whether the card took it.
 */
function adoptAnswer(record, state, before, { lead = null, processing = null } = {}) {
    const now = state.view;
    if (record.cardModel !== state || !now?.target || now.target !== before.target) return false;
    const next = { ...now };
    let took = false;
    if (normalizeRoute(lead) && sameFact(now.lead, before.lead)) {
        Object.assign(next, { lead, sinceMs: lead.since === now.lead.since ? now.sinceMs : null });
        if (next.processing) {
            next.processing = { ...next.processing };
            delete next.processing.resolved; // the prior acting route's resolution is no longer this route's
        }
        took = true;
    }
    const sameResolution = sameFact(now.lead, before.lead) && now.processing?.resolved === before.processing?.resolved;
    if (processing && typeof processing === 'object' && sameFact(tierChoice(now.processing), tierChoice(before.processing))
        && (processing.choice || sameResolution)) {
        // The receipt is the newest body's own: an answer says the work's tier, never what a call ran as.
        const [choice, source] = tierChoice(processing);
        next.processing = { choice, ...(source ? { source } : {}), ...(now.processing?.last ? { last: now.processing.last } : {}) };
        // A concurrent body owns its resolved route; an act's resolution belongs only to the route it saw.
        if (sameResolution && typeof processing.resolved === 'string') next.processing.resolved = processing.resolved;
        took = true;
    }
    if (took) paintCardModel(record, next);
    return took;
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
    title.dataset.i18nSkip = '';
    const acts = nodeOf(doc, 'div', 'card-model-acts');
    // `Retry` stands beside a refusal only when the server saved the decision.
    const refusal = nodeOf(doc, 'p', 'card-model-refusal');
    refusal.setAttribute('role', 'status');
    refusal.dataset.i18nSkip = '';
    refusal.hidden = true;
    const refusalText = nodeOf(doc, 'span', 'card-model-refusal-words');
    const retry = nodeOf(doc, 'button', 'btn btn-sm btn-default card-model-retry', 'Retry');
    retry.setAttribute('type', 'button');
    refusal.append(refusalText, retry);
    // The hidden example sizes the slot; the actual receipt can scroll without moving the choices beneath it.
    const servedBox = nodeOf(doc, 'div', 'card-model-servedbox');
    const served = nodeOf(doc, 'div', 'card-model-served scroll-fade-y');
    served.dataset.i18nSkip = '';
    const servedSizer = nodeOf(doc, 'p', 'card-model-served-sizer');
    servedSizer.dataset.i18nSkip = '';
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
    // Unified saved-503 retry state on the owning card (`state.pendingRetry`), surviving focus dismissal,
    // repeated 503s, and out-of-order completions (`state.actSeq`), and keeping the original press's view
    // (`origin`) so a replayed historical receipt never overwrites newer published server state (`adoptAnswer`).
    let transientRefusal = null;  // `refusalWords` of an act that is not offered again
    function paintRefusal() {
        if (state.pendingRetry && state.pendingRetry.target !== state.view?.target) state.pendingRetry = null;
        if (state.pendingRetry) {
            write(refusalText, state.pendingRetry.words);
            retry.hidden = false;
            refusal.hidden = false;
        } else if (transientRefusal) {
            write(refusalText, transientRefusal.words);
            retry.hidden = true;
            refusal.hidden = false;
        } else {
            retry.hidden = true;
            refusal.hidden = true;
        }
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

    async function run(action, route = null, requestId = globalThis.crypto?.randomUUID?.() || `card-model-${Date.now()}-${++serial}`,
        tier = undefined, retryOrigin = null, mediaScope = '') {
        if (busy || closed) return;
        busy = true;
        const mySeq = (state.actSeq = (state.actSeq || 0) + 1);
        state.pendingRetry = null;
        transientRefusal = null;
        const say = modalNotice(sheet?.el, deps.toast);  // named at the press: a tier's answer stands in the sheet it leaves open
        paintRefusal();
        sheet?.el.setAttribute('aria-busy', 'true');
        sheet?.paint();
        const origin = retryOrigin || view();
        try {
            const reply = await sendAct(deps.act, origin.target, requestId, { action,
                ...(route ? { model: route.model, use_local: route.use_local } : {}),
                ...(action === 'processing' ? { processing: tier } : {}) }, { ask: deps.confirm, mediaScope, replay: Boolean(retryOrigin) });
            if (state.actSeq !== mySeq) return;
            const kept = origin.said.said?.short;
            if (action === 'processing') {
                const words = tier ? fmt('{tier} for this work.', { tier: tierWord(tier) }) : tr('model.tier.default_work', 'Default tier for this work.');
                say(`${words} ${APPLIED_WORDS[reply?.applied] || ''}`.trim(), 'ok');
                // The answer's own tier stands on the card until the next state body says it again.
                adoptAnswer(record, state, origin, { processing: reply?.processing });
                return;
            }
            const retried = RETRY_WORDS[action]?.[reply?.applied] || RETRY_WORDS[action]?.next_step;
            const target = retried ? receiptTarget(reply?.lead, store.index()) : '';
            const words = target ? fmt(retried[0], { model: target })
                : action === 'keep' ? fmt('Stays on {model}: your choice from now on.', { model: kept }) : '';
            const said = words || retried?.[1] || APPLIED_WORDS[reply?.applied] || 'The model was changed.';
            if (!mediaScope) deps.toast(said, 'ok', { translate: !words });
            // The answer's own fact stands on the card until the next state body says it again.
            adoptAnswer(record, state, origin, { lead: reply?.lead });
            void store.readRecents();  // the server wrote this act into the recent models
            close({ focus: true });
            if (mediaScope) showMediaSharingSaved(state.fact, deps.toast);
        } catch (error) {
            if (error?.declined || state.actSeq !== mySeq) return;  // declined or superseded: leave newer state untouched
            const said = refusalWords(error);
            state.pendingRetry = said.retry
                ? { target: origin.target, action, route, requestId, tier, mediaScope, words: said.words, authored: said.authored, origin } : null;
            if (!closed) {
                transientRefusal = said.retry ? null : said;
                paintRefusal();
                sheet?.reposition();
            } else if (said.retry && openPopover?.record === record) {
                openPopover.sync();  // sheet was already reopened while this saved 503 was in flight
            } else {
                deps.toast(said.words, 'error', { translate: !said.authored || 'server' });  // its sheet went while the answer was on its way
            }
        } finally {
            busy = false;
            if (!closed) {
                if (mediaScope) { mediaKey = null; paintHead(); }
                sheet?.el.removeAttribute('aria-busy');
                sheet?.paint();
            }
        }
    }
    // Main's row follows Main; any other row is that route, Main's model now included (a model row is always itself).
    // The route still serving a pending switch is a choice again: it cancels the switch before the next step. So is
    // the route it is on, on a server engine: sent as a set, it is where this work's own answer is given when the
    // server asks for one, and like any set it makes the route this work's own choice.
    const pick = (route) => {
        const choice = next();
        if (!route) return choice.follows ? close({ focus: true }) : run('follow');
        if (!choice.follows && !view().said.fallback && !choice.pending && sameRoute(route, choice.route)
            && !routeSource(route).startsWith('remote:')) return close({ focus: true });
        return run('set', route);
    };

    // What the sheet's head says, in lines of `[words, citation]`: a quotation stands on the line of the record it was
    // published on, so the waiting choice never shares a line with the primary's.
    function headLines() {
        const now = view();
        const said = now.said;
        const primary = said.repeated ? null : now.lead.primary;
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
            said.nextCited && !said.pendingWhy ? basisWords(now.lead.pending.basis) : ''];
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
        const lines = headLines();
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
            made.setAttribute('type', 'button');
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
        const tier = !pending || typeof now.processing?.resolved === 'string' ? workTier(now)
            : (follows || explicit) ? resolvedTier({ choice: own, follows, tiers: now.tiers || store.tiers?.() }) : own;
        const stated = own || !tier ? tierWord(own || tier) : fmt('Default · {tier}', { tier: tierWord(tier) });
        // A tier the work carries for one confirmed destination (the Main chat's Ultrafast). While its calls go
        // there it is theirs alone (`processing.bound`); while they go to another model or profile, or the work's
        // confirmed API connection is no longer the one its call would use (`processing.withheld`), they take Default.
        // Either way the strip says so and what a press here does.
        const withheld = !own && typeof now.processing?.withheld === 'string' ? now.processing.withheld : '';
        // The tier this work runs on, its own or Default's (Main's included), reaches its new subagents without one.
        const scope = withheld ? fmt('{tier} from the Main chat is not confirmed now for the model, profile and connection this work is on, so its calls take Default; a tier chosen here is this work’s own', { tier: tierWord(withheld) })
            : own && now.processing?.bound === true ? tr('processing.scope.work_bound', 'from the Main chat, for this work’s own calls where it was confirmed (that model, profile or connection); its subagents and calls elsewhere take Default, and a tier chosen here is this work’s own')
            : now.queued ? tr('processing.scope.work_queued_helpers', 'for this work when it starts, and its new subagents without a tier of their own')
            : tr('processing.scope.work_helpers', 'for this work from its next call and its new subagents without a tier of their own; the running call and started subagents keep theirs');
        const account = follows ? store.mainAccount?.(route) ?? null : explicit ? '' : null;
        const index = store.index();
        const here = routeTiers({ index, route, account,
            detail: store.detail?.(route) || null, sourceLabel: describeRoute(index, route)?.sourceLabel });
        return { choice: own, resolved: tier, busy, scope: `${stated} · ${scope}`, ...here };
    };

    const keepFocus = (event) => { if (event.target?.closest?.('button')) event.preventDefault(); };
    const onActs = (event) => {
        const made = event.target?.closest?.('.card-model-act');
        if (made?.dataset.act === 'media') {
            const { route, explicit, pending } = next();
            if (explicit && !pending && routeSource(route).startsWith('remote:')) run('set', route, undefined, undefined, null, 'work');
        } else if (made) run(made.dataset.act);
    };
    const onRetry = () => {
        const pending = state.pendingRetry;
        if (pending && pending.target === state.view?.target) {
            run(pending.action, pending.route, pending.requestId, pending.tier, pending.origin, pending.mediaScope);
        }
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
        record, close,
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
            tierOf: (_route, { main = false } = {}) => String(view().processing?.choice || '')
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
        tier: { onChoose: (tier) => run('processing', null, undefined, tier), view: tierView,
            mainRoute: () => { const { follows, route } = next(); return follows ? route : null; } },
        onClose: () => { if (!closed) close({ focus: false }); },
    });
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
