import { effortLabel } from './effort_levels.js';
import { kimiEffort } from './kimi_code_preset.js';
/**
 * The Model capsule (docs/DESIGN.md "Composer owner controls"): the first capsule of the composer's row, before
 * Subagents, Context and Effort, and one of their family closed. It holds the model the next work in its room starts
 * on and keeps it until its owner changes it; the Main chat's is also what a new room starts with. While it follows
 * Main it says so: the name word is `Main`, the value Main's model. Closed, the capsule shows the room's model and its
 * non-Standard tier, never the model of a running work. No pick here writes Main the role.
 *
 * A press opens the Model sheet (model_sheet.js; never hover): search, the pinned and recent models, all sources, and
 * at its foot the room's processing tier. The sheet lists only the sources that can lead a work, one row per
 * (source, model) (chat_model_routes.js); the catalog suggests and never admits, so any id can still be typed. A row
 * is always that route, and the choice current now changes nothing. Both Project rooms and the Main chat start with
 * Main's row, the one way to follow Main, so the model a following scope runs on, pressed, becomes its own. A pick saves
 * at once through `POST /api/owner/chat-model`, its tier through `POST /api/owner/chat-processing`;
 * Send waits for both. The strip offers what the scope's own route says where it is bound (processing_choice.js): what
 * follows Main runs on Main's account, its pin or Auto, which the settings say (until they do nothing of an account is
 * confirmed: an unread pin is never read as Auto); a room's own model on Auto across its source's accounts.
 *
 * A pick that leaves the room on another model than it was arms this window: its next message is sent as new work on
 * that model (`newWork`), whatever work already runs here. The frame names only the saved choice's token; the host
 * assigns the model and tier from what is saved and says on the echo whether the message was taken so.
 *
 * `By my rules` (model_routing.js) is a choice like the others, offered where the server has rules: each new task here
 * opens on the model they choose when it starts. The capsule then names no model and tells no recipient for an attached
 * original (`shownRoute`), since none is chosen yet. Rules that are not set up, or cannot run, open their page instead
 * of being chosen; that page chooses them here once they are saved (`askForRules`). A chat stays set to them when they
 * are removed: its new tasks then run the ordinary choice kept beside them, so the capsule shows that one without
 * vouching for it as an original's recipient. Rules that wait for the owner's answer, or cannot be read, stay shown,
 * in the owner's attention: no task starts on them meanwhile.
 *
 * A model on a server engine names its computer beside it, and its pick is saved with the owner's answer to what the
 * server says goes there (recipient_disclosure.js): this room's or this chat's own consent, never Main's or a
 * checker's, which stay in Settings. A room holding such a model without its own answer (a new room copies the model,
 * never the answer) gives it by choosing that model again.
 */
import { apiClient } from './api_client.js';
import { fmt, tr, tx } from './i18n.js';
import { haptic } from './haptics.js';
import { isCoarsePointer, isStackLayout } from './layout.js';
import { modelCatalog } from './model_catalog_store.js';
import { RULES_MARK } from './model_list.js';
import { askForRules, routingOf, rulesFacts, rulesNote, rulesState, waits } from './model_routing.js';
import { openModelSheet } from './model_sheet.js';
import { sourceMark } from './model_source_mark.js';
import {
    acceleratedTier, confirmChatUltrafast, heldTierWords, processingTarget, resolvedTier, routeTiers,
    tierExplanation, tierNamed, tierOnRoute, tierWord,
} from './processing_choice.js';
import { modalNotice } from './toast.js';
import { bindPopoverPosition } from './ui_interactions.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { computerMarkHtml, computersOf, connected, engineOf } from './computers.js';
import { apiRouteParts } from './harness_presentation.js';
import { CONFIRMATION_FIELD, confirmRecipients, mediaSharingWords, readMediaSharing, withRecipients } from './recipient_disclosure.js';
import { showMediaSharingSaved } from './room_notice.js';
import {
    MAIN_CHOICE, RULES_CHOICE, catalogLocalRoute, describeRoute, normalizeChoice, normalizeRoute, routeKey, routeSource, sameRoute,
    settingsPlanSource, sourceUnlisted,
} from './chat_model_routes.js';

/** Whether two saved choices are one: both follow Main, both are the rules over one ordinary choice, or both name the
 *  same route. */
export const sameChoice = (one, other) => one?.kind === other?.kind && (one?.kind === 'main'
    || (one?.kind === 'rules' ? sameChoice(one.fallback, other.fallback) : sameRoute(normalizeRoute(one), normalizeRoute(other))));

/** A room's sheet, the Main chat's included, says before the pick what a server engine's model carries for it (the
 *  preview of the pick names the rest). */
export const ROOM_SERVER_NOTE = 'On a server engine, this work\'s context can include other rooms\' memory; '
    + 'checks of other rooms stay where they are.';
/** Said instead while new work here has its own model on a server engine: a new room copies the model, never its
 *  answer, and choosing that model again gives this room's own (`pick`). */
export const ROOM_SERVER_OWN_NOTE = `${ROOM_SERVER_NOTE} Choose the current model again to confirm what goes there for new work here.`;

/** Said instead of saving when this window is newer than the server it reached: nothing is sent there. */
export const SERVER_OLDER = 'Ouroboros is running an older version than this window, so nothing was changed here. Finish the update or restart Ouroboros, then reload.';
export const CHAT_NOT_READ = 'This chat’s model is not read from Ouroboros yet. Try again in a moment.';

/**
 * The capsule in its room's composer row. `save(body)` is the owner write (`apiClient.ownerChatModel`),
 * `saveTier(body)` the room's own processing tier (`apiClient.ownerChatProcessing`), `openSettings(path)` a Settings
 * page (Accounts and keys without one; the model rules'), `askTier(facts)` the question before the Main chat takes Ultrafast
 * (processing_choice.js), `askRecipients(options)` the shared dialog in which the owner answers what a pick of a server
 * engine's model sends there (recipient_disclosure.js), `onNewWork()` follows every change of what the next message
 * would be sent as, `store` the window's catalog store, `place(sheet, anchor)` the sheet's place above the row.
 * Returns `{ el, capsule, syncState(data), hasPendingSave, pendingSave, pick, chooseTier, newWork, open, destroy }`.
 */
export function createModelControl({
    el, row, projectId = '', chatId = projectId ? null : 1, save = apiClient.ownerChatModel,
    saveTier = apiClient.ownerChatProcessing, openSettings = () => {},
    showToast = () => {}, refreshState = () => {}, onLayout, onSettled, onNewWork = () => {},
    askTier = confirmChatUltrafast, askRecipients = openConfirmDialog, store = modelCatalog, onEffortSourceChange = () => {},
    isStack = () => isStackLayout(), isCoarse = () => isCoarsePointer(),
    // Anchored to the row, as the hint is to its capsule: the composer under it never moves.
    place = (sheet) => bindPopoverPosition(sheet, { anchor: row, align: 'start' }),
    win = globalThis.window, doc = globalThis.document,
}) {
    const isMain = !projectId;
    el.classList.add('chat-capsule');
    el.setAttribute('role', 'group');
    el.setAttribute('aria-label', 'Model');
    el.dataset.known = 'false';
    // The head's words are written by render(): the mark, whose model this is, the model, and its tier when not Standard.
    el.innerHTML = '<button type="button" class="chat-capsule-head ui-hit-area chat-model-head" aria-expanded="false" aria-haspopup="dialog"><span class="chat-capsule-glyph" aria-hidden="true"></span><span class="chat-capsule-name"></span><span class="chat-capsule-value" data-i18n-skip></span><span class="chat-capsule-sep chat-capsule-tier-sep" aria-hidden="true" data-i18n-skip hidden></span><span class="chat-capsule-tier" data-i18n-skip hidden></span><span class="chat-capsule-computer" hidden></span></button>';
    const head = el.querySelector('.chat-model-head');
    const glyph = el.querySelector('.chat-capsule-glyph');
    const name = el.querySelector('.chat-capsule-name');
    const value = el.querySelector('.chat-capsule-value');
    const tierSep = el.querySelector('.chat-capsule-tier-sep');
    const tierWordEl = el.querySelector('.chat-capsule-tier');
    const computerEl = el.querySelector('.chat-capsule-computer');  // the computer whose engine answers, beside the model

    // `main` is what Main the role is now (the state body's `main_route`), `choice` the room's own model for new work
    // (`projects[].model_choice`; the Main chat's is `main_chat.model_choice`) and `tier` its own processing tier
    // (`processing_choice`, '' = Default).
    // `withheld`: a saved tier the server could not apply here. `target` witnesses the displayed ordinary destination
    // for a new choice, never the origin of the saved tier. `keepsChat`: whether the running server keeps the Main chat's own model
    // and tier apart from Main the role, which its state body says by carrying `main_chat` (null until one is read).
    // `computers`: the state body's engines (computers.js `computersOf`, null until read), for the sheet's server note.
    // `recipients`: the state body's `media_recipients`, an opaque word per shown route naming where its original goes;
    // `ownRecipients`: the same from an answer about this chat alone (its own read, its model save), since a state body
    // names no recipient of a room it does not list. `mainAccount`: Main's account from the same reading as
    // `recipients`, so the account the window names is the one its file goes to; null from an older host (the settings
    // then say it).
    // `routing`: the model rules as the state body says them (model_routing.js `routingOf`), null for a server without
    // them; `name` is this room's in its owner's words.
    const state = { main: null, choice: { ...MAIN_CHOICE }, tier: '', tierCopied: false, withheld: '', target: undefined, keepsChat: null,
        computers: null, recipients: {}, ownRecipients: {}, mainAccount: null, routing: null, name: '', saving: null, tierSaving: null, lastOk: true, destroyed: false };
    // The scope each save names: a room by its id, the Main chat by `scope` (a body with neither is an older page's
    // write of Main the role, which the host refuses).
    const scoped = (body) => (projectId ? { ...body, project_id: projectId } : { ...body, scope: 'main_chat' });
    // A window newer than its server (an update not finished, or rolled back) never sends the Main chat's choice
    // there: an older server reads a body without a room as Main the role's own and would change that instead.
    // `say` is the press's own notice (a tier's, pressed in the sheet it leaves open); a pick's sheet has closed.
    const serverOlder = (say = showToast) => {
        if (!isMain || state.keepsChat === true) return false;
        say(state.keepsChat === false ? tr('chat.model_server_older', SERVER_OLDER) : tr('chat.model_not_read', CHAT_NOT_READ), 'info');
        return true;
    };
    // This window's pick left the room on another model than it was: `token` names the saved choice, `choice` is it,
    // `baseline` what the room had before. Null: an ordinary message. `flight` is that record once a message went
    // out naming it (`id`), kept until the host says how it took the message; `freed` when the owner gave the
    // message's unconfirmed copy up first. A pick made while it waits is another choice with its own record.
    // `picked`: the record this window's last saved pick made, armed or not. A pick that armed nothing (it ran the same
    // model) is still the room's choice when a message sent before it lands: that message's record never comes back over it.
    // `unanswered`: the pick saving now, by what it read the room as standing on (`baseline`): a message that lands
    // before its answer corrects that too, so either order of the two arms the same (`land`).
    let armed = null, flight = null, picked = null, unanswered = null;
    let sheet = null, markKey = null, nameWords = null;
    let sharing = null;
    let detailAsked = null;  // the routed value whose own endpoints the open sheet asked for
    // The Effort capsule's Kimi words stand on a settings document read for its opening, or for the model that came
    // under it since: another window may have added, replaced or removed that key. `effortAsk` holds the route key
    // and how many documents the store had adopted before the ask. Until a later one stands (a failed read leaves
    // none), the hint claims nothing.
    let effortAsk = null;

    // Whether the rules choose for a saved choice: saved ones, or ones that cannot be read, on which no task starts until
    // the owner answers. Removed, they leave the ordinary choice kept beside them, which runs (route_rules.py).
    const byRules = (choice) => choice.kind === 'rules' && (state.routing?.policy !== null || waits(state.routing));
    const ordinary = (choice) => (choice.kind === 'rules' && !byRules(choice) ? choice.fallback : choice);
    const follows = () => ordinary(state.choice).kind === 'main';
    const ruled = () => byRules(state.choice);
    // The model a saved choice means now: following Main is Main's model, wherever Main went; the rules mean none yet.
    const routeOf = (choice) => (ordinary(choice).kind === 'main' ? state.main : normalizeRoute(ordinary(choice)));
    const shown = () => routeOf(state.choice);
    // Whether new work starts on one model by either choice. Pinning the model a following scope runs on, or returning
    // to Follow Main, moves no model (in both Project rooms and the Main chat). Every local route is the one local lane, which
    // runs the configured model whatever id the route keeps (`llm_local`): Main's route may keep another spelling, or a
    // subscription's id, than a room's own. A route's `use_local` is its lane, since a network id may itself end in
    // ` (local)`; only Main's old unheaded spelling of a local Main (`qwen3 (local)`) keeps its label's lane under an
    // unticked box, as the host reads it for a room it registers (`owner_effort._effective_main_route`).
    const lane = (choice) => {
        const route = routeOf(choice);
        const legacy = ordinary(choice).kind === 'main' && route?.model.endsWith(' (local)') && apiRouteParts(route.model).opaque;
        return route?.use_local || legacy ? { model: '', use_local: true } : route;
    };
    // The row for the model new work here runs on now. Following Main on the local lane it is the configured local
    // model by the catalog's id, as a new room's registration names it (`new_room_choice`), never Main's spelling of
    // the lane: a subscription's id with its Local box is a pair no choice or Pin can save. Null until the catalog lists
    // that model. Pressing it pins it as the room's or Main chat's own model (`pick`).
    const pickable = (route) => (follows() && lane(state.choice)?.use_local
        ? catalogLocalRoute(store.index()) : route);
    const sameModel = (one, other) => sameChoice(one, other) || sameRoute(lane(one), lane(other));
    // A confirmed pick of Rules is a distinct way to start, even if the last state read knew only its fallback.
    const sameStart = (choice, before) => (choice.kind === 'rules' ? sameChoice(choice, before) : sameModel(choice, before));
    const tiers = () => store.tiers?.() || null;
    // Rules keep an ordinary model beside them. Fast can be chosen for its connection before a rule picks a lead.
    const ordinaryChoice = () => state.choice.fallback || state.choice;
    const beside = () => routeOf(ordinaryChoice());
    const snapshot = () => JSON.stringify([state.choice, routeKey(beside()), state.target, state.tier, state.withheld, state.tierCopied]);
    const changed = 'This chat changed. Check the model and processing tier before sending.';
    const matches = (reply) => state.target === processingTarget(reply) && state.tier === reply.processing_choice
        && state.withheld === (reply.processing_withheld || '') && state.tierCopied === Boolean(reply.processing_choice_copied);
    function readTier(room, before = beside(), projectedMain = null) {
        const target = processingTarget(room);
        if (state.target !== undefined && target === undefined) {
            invalidateTarget();
            return;
        }
        // An addressed read can verify the displayed Main, never replace it. Without that
        // evidence keep only the same token on the same route: Rules can switch from a named
        // fallback to Main without changing the token, while the displayed Main is still older.
        const unpaired = target !== undefined && ordinaryChoice().kind === 'main' && (projectedMain
            ? !sameRoute(projectedMain, state.main)
            : target !== state.target || !sameRoute(before, beside()));
        state.target = target;
        state.tier = state.choice.kind === 'rules' && room.processing_choice === 'ultrafast' ? '' : String(room.processing_choice || '');
        state.withheld = !state.tier && acceleratedTier(room.processing_withheld) ? room.processing_withheld : '';
        state.tierCopied = Boolean(room.processing_choice_copied);
        if (unpaired || target === '') holdAcceleration();
    }
    function holdAcceleration() {
        state.target = '';
        if (acceleratedTier(state.tier)) {
            state.withheld = state.tier;
            state.tier = '';
        }
    }
    // A partial read or an older model receipt can move the route without its tier projection. Wait for the pair.
    function invalidateTarget() {
        if (state.target !== undefined) state.target = '';
        if (state.tierCopied || acceleratedTier(state.tier)) state.tier = '';
        state.tierCopied = false;
        state.withheld = '';
    }
    // The tier this room's new work takes: its own, else Main's for what follows Main, else the default one.
    const resolved = () => resolvedTier({ choice: state.tier, follows: follows(), tiers: tiers() });
    // The tier a pick would run on here, for the catalog's price beside it (a catalog price is Standard's). The row
    // current now changes nothing when pressed, so it keeps the tier work here runs on: Main's where that follows.
    // A copied room tier (`state.tierCopied`) drops on picking another model or Main, so other rows price without it.
    const tierOf = (route, { main = false, current = false } = {}) => (current ? resolved()
        // A held acceleration could resume on a different row. Suppress the catalog's Standard price until read.
        : (!state.tierCopied && (state.withheld || tierOnRoute(state.tier, beside(), route)))
            || resolvedTier({ follows: main, tiers: tiers() }));
    const describe = (route) => (route ? describeRoute(store.index(), route, { tier: resolved() }) : null);
    // A server engine's computer by its saved name: as the state body names it now (a rename reaches it first), else as
    // the window's catalog read named it (the list's words), else by its id; '' for a route on no server engine.
    const computerName = (said) => (said?.computer ? engineOf(state.computers, said.computer)?.label || said.computerLabel || said.computer : '');
    // The account `route` runs on here: Main's own for what follows Main (its pin, '' for Auto, null until the state
    // body or the settings say which: then no account's word is taken), Auto for a room's own model (CLIENT_CONTRACT: a carried
    // model has no pinned account).
    const mainAccount = (route) => state.mainAccount ?? store.mainAccount?.(route) ?? null;
    const accountOf = (route) => (follows() ? mainAccount(route) : '');
    const tiersOf = (route, account = accountOf(route)) => routeTiers({ index: store.index(), route, account,
        detail: store.detail?.(route) || null, sourceLabel: describe(route)?.sourceLabel });
    // The open sheet asks once for its route's own endpoints, and again when the route under it changes.
    function syncDetail() {
        const route = beside();
        // Asked again when the held answers were dropped (a connection changed under the same routed value).
        const asking = `${route?.model}|${store.detailEpoch?.() ?? ''}`;
        if (!sheet || !route || asking === detailAsked) return;
        detailAsked = asking;
        void store.readDetail?.(route);
    }
    function arm(next) {
        armed = next;
        if (!state.destroyed) onNewWork();
    }
    // The message in flight landed: `spent` (new work started on its choice), `waits` (the host gave it to a work, or
    // its owner gave its copy up: the choice waits for a message again) or `void` (refused: the choice is not the
    // room's any more). A pick made meanwhile is its own choice, never this message's: it only learns what the room
    // stood on before it, which was read as this message's model while it flew (its choice, or a pick of the same model
    // that moved nothing), the pick still saving too.
    function land(how) {
        const { token, choice, baseline } = flight;
        const read = flight.freed ? baseline : choice, stands = how === 'spent' ? choice : baseline;
        if (how === 'waits') flight = { ...flight, freed: true };  // a copy given up may still prove taken
        else flight = null;
        const learns = (record) => sameModel(record.baseline, read);
        if (unanswered && learns(unanswered)) unanswered.baseline = stands;
        const record = armed || (picked && picked.token !== token && sameChoice(state.choice, picked.choice) ? picked : null);
        if (!record) return void (how === 'waits' && arm({ token, choice, baseline }));
        if (how === 'void' && record.token === token) return void arm(null);
        if (!learns(record) || sameChoice(read, stands)) return;
        arm(sameStart(record.choice, stands) ? null : { ...record, baseline: stands });
    }

    function render() {
        const said = describe(shown());
        el.dataset.known = String(ruled() || Boolean(said));
        el.dataset.own = String(ruled() || (Boolean(said) && !follows()));
        // The rules wait for the owner's answer about what they send, or to be saved again: no task starts on them meanwhile.
        const attention = ruled() && waits(state.routing);
        el.dataset.attention = String(attention);
        // The mark itself is the identity: what it is drawn from (a subscription's descriptor) can arrive
        // after the words it stands beside, and a key of hand-picked fields would hide that change.
        const mark = ruled() ? RULES_MARK : sourceMark(said);
        if (mark !== markKey) { markKey = mark; glyph.innerHTML = mark; }
        // Whose model this is: Main's, or its own source's; under the rules, what they choose.
        const sourceNamed = Boolean(said) && !follows();
        const words = ruled() ? 'Model' : sourceNamed ? said.sourceLabel : 'Main';
        if (words !== nameWords) {  // the overlay may have translated the word it was given
            nameWords = words;
            if (sourceNamed) name.dataset.i18nSkip = ''; else delete name.dataset.i18nSkip;  // a source's name is not chrome
            name.textContent = words;
        }
        const model = ruled() ? tr('model.row.rules', 'By my rules') : said ? said.short : '—';
        if (value.textContent !== model) value.textContent = model;
        // A tier other than Standard is said beside the model, closed too (owner 12.11: the word only when not Standard).
        const tier = ruled() && acceleratedTier(resolved()) ? '' : resolved();
        const tierText = tierNamed(tier) ? tierWord(tier) : '';
        if (tierWordEl.textContent !== tierText) {
            tierWordEl.textContent = tierText;
            tierSep.textContent = tierText ? '·' : '';
        }
        tierSep.hidden = tierWordEl.hidden = !tierText;
        el.dataset.tier = tier || 'default';
        // The computer whose engine answers a server engine's model, by its saved name (a rename too), beside the model
        // and in the head's name: the mark the list draws for it.
        const computer = said?.computer || '';
        const where = computerName(said);
        if ((computerEl.dataset.computer || '') !== computer || (computerEl.dataset.computerLabel || '') !== where) {
            computerEl.dataset.computer = computer;
            computerEl.dataset.computerLabel = where;
            computerEl.innerHTML = computer ? `<span class="chat-capsule-sep" aria-hidden="true">·</span>${computerMarkHtml(computer, { engines: [{ name: computer, label: where }] }, { size: 12 })}` : '';
        }
        computerEl.hidden = !computer;
        const facts = said ? { model: `${said.short}${tierText ? `, ${tierText}` : ''}${where ? `, on ${where}` : ''}`,
            source: said.sourceLabel } : null;
        const byRules = () => (tierText ? fmt('Model for new work here: by your rules, {tier}.', { tier: tierText }) : tr('model.head.rules', 'Model for new work here: by your rules.'));
        head.setAttribute('aria-label', ruled() ? (attention ? fmt('{words} {state}.', { words: byRules(), state: rulesFacts(state.routing) }) : byRules())
            : !facts ? 'Model for new work: not read yet'
            : isMain ? fmt(follows() ? 'Model for new work here and in new rooms: {model}, {source}. Set in Settings › Models.'
                : 'Model for new work here and in new rooms: {model}, {source}.', facts)
                : fmt(follows() ? 'Model for new work here: {model}, {source}. Set in Settings › Models.'
                    : 'Model for new work here: {model}, {source}.', facts));
        syncDetail();
        syncMediaSharing();
        sheet?.paint();
        // The open sheet may already have asked for a fresh document. Otherwise read it only when it changes a word:
        // why an unlisted saved API source cannot send.
        if (said && store.status().read && !store.status().failed && sourceUnlisted(store.index(), shown())) void store.readConnections();
    }

    /* --- the sheet's words: what a pick leaves behind, what the tier strip applies to --- */
    // Said above the rows a pick is made from: new tasks take it as every room's own model runs (Auto across its
    // source's accounts, the model's own window, never Main's binding), and running ones keep theirs. A room's sheet
    // always says it, under Main's row: of the model it started with too, which takes no account or window of Main's.
    // The Main chat's says it while it follows Main, after where that model is set (Settings › Models: "Main" alone
    // reads as the Main chat's own capsule) and on which pinned account.
    function leadNote() {
        if (state.choice.kind === 'rules') {
            // The chat's ordinary choice (`fallback`) is for router failure where permitted, not for abstention.
            // A new room copies the ordinary choice, never the rules.
            const before = routeOf(state.choice.fallback);
            const next = isMain ? describe(before)?.short : '';
            return [rulesNote(state.routing, { index: store.index(), before, here: Boolean(lane(state.choice.fallback)?.use_local) }),
                next ? fmt('A new room starts on {model}.', { model: next }) : ''].filter(Boolean).join(' ');
        }
        if (!isMain) return tr('model.note.room_route', 'A room’s own model runs new tasks on Auto across its source’s accounts and with its own context window, which can be smaller than Main’s; running tasks keep theirs.');
        if (!follows() || !state.main) return '';
        const picks = tr('model.note.own_route', 'New tasks here take the model you pick, on Auto across its source’s accounts and with its own context window; running tasks keep theirs.');
        const pin = accountOf(state.main);
        return `${pin ? fmt('This model is set in Settings › Models, on its pinned account {account}.', { account: pin }) : tr('model.note.follows', 'This model is set in Settings › Models.')} ${picks}`;
    }
    // Main's row in the sheet: where its model is set, and the pinned account work that follows it runs on.
    function mainFacts() {
        const { short: model } = describe(state.main);
        const account = mainAccount(state.main);
        return account ? fmt('Follows Settings › Models · {model} · account {account}', { model, account })
            : fmt('Follows Settings › Models · {model}', { model });
    }
    function scopeWords(view) {
        const tier = resolved();
        const state_ = state.tier || !tier ? tierWord(tier)
            : fmt(follows() ? 'Default · {tier} as Main' : 'Default · {tier}', { tier: tierWord(tier) });
        const scope = state.withheld ? heldTierWords(state.withheld, view)
            : isMain && tier === 'fast'
                ? tr('processing.scope.chat_fast', 'for new work here and its new subagents without their own tier, only on this connection. A new room copies it. Running work keeps its tier.')
            : acceleratedTier(tier) && !(isMain && state.tier === 'ultrafast')
                ? tr('processing.scope.chat_connection', 'for new work here and its new subagents without their own tier, only on this connection. Running work keeps its tier.')
            : !isMain ? tr('processing.scope.room_helpers', 'for new work here and its new subagents without a tier of their own; running work keeps its own')
            : state.tier === 'ultrafast' && profiled() ? tr('processing.scope.chat_ultrafast_profile', 'for new work here, on its own calls to this model and profile from the first one; no new room copies it, running work keeps its own')
            : state.tier === 'ultrafast' ? tr('processing.scope.chat_ultrafast', 'for new work here, on calls to this model through the confirmed destination; no new room copies it, running work keeps its own')
            // A new room copies the Main chat's visible ordinary tier once (never Ultrafast; `new_room_choice`).
            : !state.tier && !(follows() && tier && tier !== 'ultrafast') ? tr('processing.scope.chat_default', 'for new work here and its new subagents without a tier of their own; a new room starts on Default for its own model, running work keeps its own')
                : tr('processing.scope.chat_helpers', 'for new work here and its new subagents without a tier of their own; a new room copies it, running work keeps its own');
        const fallback = ruled() && describe(beside());
        const rule = fallback && view.target !== '' ? fmt('Rules can use Fast on models on the fallback’s connection: {source}.',
            { source: fallback.sourceLabel }) : '';
        const caption = [state_, scope].filter(Boolean).join(' · ');
        return rule ? `${caption}${/[.!?]$/.test(caption) ? ' ' : '. '}${rule}` : caption;
    }
    // Whether a route's accounts are a subscription's own, this computer's or a server engine's (a pin names one of them).
    const subscribed = (route) => /^(subscription|remote):/.test(routeSource(route));
    // Whether new work here has its own model on a server engine (never one it follows Main to).
    const ownRemote = () => !follows() && Boolean(shown()) && routeSource(shown()).startsWith('remote:');
    // The model whose sharing of originals is asked about here: one picked by name. Rules send no original, nor does the
    // ordinary choice that stands in for them once they are removed (`shownRoute`).
    const mediaRoute = () => (state.choice.kind === 'model' && ownRemote() ? shown() : null);
    // Whether new work here runs pinned to a named subscription profile (never while its pin is Auto or not read).
    const profiled = () => { const route = shown(); return Boolean(route && subscribed(route) && accountOf(route)); };
    // Rules may choose any allowed model. Fast is set on the ordinary fallback, even if no rule names it.
    function rulesTiers() {
        const route = beside();
        const fallback = tiersOf(route, ordinaryChoice().kind === 'main' ? mainAccount(route) : '');
        const each = (state.routing?.policy?.options || []).map((option) => tiersOf(normalizeRoute(option), ''));
        const supportOf = (tier) => {
            if (tier === 'fast') return fallback.supportOf(tier);
            const said = new Set(each.map((one) => one.supportOf(tier)));
            return said.size === 1 ? [...said][0] : said.has('listed') || said.has('some') ? 'some' : 'unknown';
        };
        const partly = tr('processing.rules.partly', 'A model your rules choose may run it as Standard.');
        return { supportOf, carries: () => false, priceOf: () => '', accountLabel: '', unsent: () => false,
            ordinaryDefault: each.length > 0 && each.every((one) => one.ordinaryDefault),
            explain: (tier) => [tierExplanation(tier, { support: 'listed' }),
                tier && tier !== 'standard' && (tier === 'fast' || supportOf(tier) !== 'listed') ? partly : ''].filter(Boolean).join(' ') };
    }
    const tierView = () => {
        const view = ruled() ? rulesTiers() : tiersOf(shown());
        const strip = { choice: state.tier, copied: state.tierCopied, withheld: state.withheld, target: beside() ? state.target : '',
            resolved: resolved(), busy: Boolean(state.tierSaving || state.saving), ...view, ...(state.choice.kind === 'rules' && {
                supportOf: (tier) => tier === 'ultrafast' ? 'unlisted' : view.supportOf(tier),
                carries: (tier) => tier !== 'ultrafast' && view.carries(tier),
            }) };
        return { ...strip, scope: scopeWords(strip) };
    };
    // The Main chat's Ultrafast asks first: for the route the sheet shows, with what the tier follows there, what
    // that route says of it and what it is listed at where that is told. The answer is what was asked about, by
    // name: the model, its locality, the subscription profile its new work is pinned to ('' on Auto and where a
    // route has none) and on an API route its connection's revision as read. Nothing identifies the account signed
    // in to a profile: the tier follows its name, and the question says so; Auto is said as its
    // source's pool. The host saves the tier for that route: on another model, profile or connection new work is
    // Default again. A route that moved under the question, or a pin or connection not read yet, was not asked
    // about: nothing is written.
    // `say` is the press's own notice (toast.js `modalNotice`): the sheet's while it stays open, the page's once it has closed.
    async function confirmUltrafast(say) {
        const fromSheet = sheet;
        const route = shown();
        if (!route) return null;
        const subscription = subscribed(route);
        // This source's endpoints, never another's (the price below is theirs), the settings that name Main's account
        // and each connection's revision, and for a server engine's model that computer's own catalog: the accounts
        // and tiers it serves, never this computer's.
        await Promise.all([store.readDetail?.(route), store.readConnections?.(),
            routeSource(route).startsWith('remote:') ? store.readRemoteSources?.() : null]);
        if (state.destroyed || sheet !== fromSheet || !sameRoute(route, shown())) return null;
        const said = describe(route);
        // The profile's name where the route has accounts (null: its pin is not read), '' where it has none.
        const bound = () => ({ account: subscription ? accountOf(route) : '', revision: store.revisionOf?.(route) ?? '' });
        const first = bound();
        if (first.account === null || store.revisionOf?.(route) === null) {
            say('Main’s account or this connection is not read yet, so Ultrafast was not set. Try again.', 'info');
            return null;
        }
        const here = tiersOf(route);
        closeSheet({ focus: true });  // the question opens alone
        // A server engine's model is asked for on that computer, by its name: its accounts are that computer's own.
        const yes = await askTier({ model: said?.short || '', source: [said?.sourceLabel, computerName(said), here.accountLabel].filter(Boolean).join(' · '),
            follows: first.account ? 'profile' : subscription ? 'auto' : first.revision ? 'api' : '', account: first.account,
            explain: here.explain('ultrafast'), priceSaid: Boolean(here.priceOf('ultrafast')), doc });
        if (!yes || state.destroyed) return null;
        const now = bound();
        if (sameRoute(route, shown()) && now.account === first.account && now.revision === first.revision) {
            return { model: route.model, use_local: Boolean(route.use_local), account: first.account,
                ...(first.revision ? { connection: first.revision } : {}) };
        }
        say('The model, profile or connection here changed while you were asked: Ultrafast was not set.', 'info');
        return null;
    }

    /* --- saving: a pick posts at once and answers for itself --- */
    function saveChoice(choice, { rulesFromSettings = null, mediaScope = '' } = {}) {
        if (state.saving || state.destroyed) return state.saving;
        // The room's saved choice now, which every window shares: a pin of the model the room followed is that model
        // since, wherever Main went. A pick still waiting for its message keeps what the room had before it, until
        // another window moves the model or a message goes out on it (the room is read as standing on it until the host
        // says otherwise).
        const before = armed && sameChoice(state.choice, armed.choice) ? armed.baseline : state.choice;
        // The editor is opened to use Rules only from an ordinary or unset choice. A previously unset Rules room
        // already holds the same wire choice: its ordinary fallback was what ran there before this press.
        const pending = { baseline: rulesFromSettings && before.kind === 'rules' ? before.fallback : before };
        const routingBeforePost = state.routing;
        unanswered = pending;  // a message landing before the answer corrects it (`land`)
        el.dataset.disabled = 'true';
        state.saving = (async () => {
            try {
                // A tier tap followed by a model pick (including Rules) is two writes in that order.
                if (state.tierSaving) await state.tierSaving;
                if (state.destroyed) return false;
                const seen = snapshot();
                // A model on a server engine: the server names what goes there and the owner answers on this same write
                // (recipient_disclosure.js), for this room or this chat alone; Cancel saves and arms nothing.
                const sent = scoped(choice);
                const reply = await withRecipients((answer) => save(answer ? { ...sent, [CONFIRMATION_FIELD]: answer } : sent),
                    { ask: (preview) => confirmRecipients({ preview, dialog: askRecipients, doc }), mediaScope });
                if (state.destroyed) return false;
                if ((reply?.project_id || '') !== projectId) throw new Error('The answer belongs to another room.');
                const saved = reply?.model_choice;
                const said = choice.kind === 'rules' || saved?.kind === 'rules' ? saved?.kind === choice.kind : saved?.kind === 'main' || normalizeRoute(saved);
                const token = String(reply?.choice_token || '');
                if (reply?.ok !== true || !said || (choice.kind === 'rules' && !token)) throw new Error('The server did not confirm the model.');
                if (state.target !== undefined && seen !== snapshot()
                    && !(sameChoice(state.choice, normalizeChoice(saved)) && matches(reply))) throw new Error(changed);
                // Settings can confirm this revision while the composer is suspended and takes no state snapshots.
                // The room's positive reply binds it to this pick; keep a more recent observation if one did arrive.
                if (rulesFromSettings && state.routing === routingBeforePost) state.routing = rulesFromSettings;
                const previousRoute = beside();
                state.choice = normalizeChoice(saved);
                state.ownRecipients = { ...reply.media_recipients };
                if (Object.hasOwn(reply, 'processing_choice')) readTier(reply, previousRoute);
                else invalidateTarget();
                state.lastOk = true;
                if (mediaScope) showMediaSharingSaved(el, showToast);  // no pick: what the next message is sent as stands
                else {
                    // Back on the model it was, the room is as it was: the next message is an ordinary one again.
                    const { baseline } = pending;
                    picked = token ? { token, choice: state.choice, baseline } : null;
                    arm(token && !sameStart(state.choice, baseline) ? picked : null);
                }
            } catch (error) {
                if (state.destroyed) return false;
                state.lastOk = false;
                if (!error?.declined) showToast(error?.message || 'Could not change the model.', 'error', { translate: error?.status === undefined || 'server' });
                else if (!mediaScope) showToast('Nothing was changed.', 'info');
            } finally {
                state.saving = null;
                if (unanswered === pending) unanswered = null;
                if (!state.destroyed) {
                    el.dataset.disabled = 'false';
                    render();
                    refreshState(true);
                    if (!mediaScope) void store.readRecents();  // the server wrote this act into the recent models
                }
            }
            return state.lastOk;
        })();
        return state.saving;
    }
    /** One pick from the sheet: a route, or null (Main's row: follow Main, available in both Project rooms and the Main
     *  chat). A row is always that route, Main's model now included, so pressed while following Main it becomes the
     *  room's or chat's own; pressing the choice current now changes nothing. Its own model on a server engine is the
     *  exception: chosen again, the same choice is saved again, so the server asks for this room's own answer when it
     *  has none (a new room copies the model, never the answer); it stays the choice and arms nothing. */
    function pick(route) {
        const own = normalizeRoute(route);
        if (state.saving || state.destroyed || (!own && route !== null)) return undefined;
        const choice = own ? { kind: 'model', ...own } : { ...MAIN_CHOICE };
        const again = sameChoice(choice, state.choice);
        if ((again && !(own && ownRemote())) || serverOlder()) return undefined;
        if (!again) haptic('tick');  // another choice, made by a press (haptics.js)
        return saveChoice(choice);
    }
    /** Choose the Rules the sheet showed, or the exact profile Settings is applying. A stale profile is refused by
     *  the server. An ordinary press on already active Rules does nothing. Resolves on the room's own receipt. */
    function pickRules(rulesFromSettings = null) {
        if (state.destroyed) return false;
        if (state.saving) return state.saving;
        if (!rulesFromSettings && ruled()) return true;
        if (serverOlder()) return false;
        haptic('tick');
        const revision = (rulesFromSettings || state.routing)?.revision;
        return saveChoice({ ...RULES_CHOICE, ...(revision ? { routing_revision: revision } : {}) }, { rulesFromSettings });
    }
    /** The rules' page. `use`: opened to choose them here, so the page that saves them does (`askForRules`). */
    function openRules({ use = false } = {}) {
        closeSheet();
        const choose = async (routing) => {
            await state.saving;  // a pick already out is answered first
            return !state.destroyed && Boolean(routing?.revision) && pickRules(routing);
        };
        askForRules(use ? { main: isMain, room: state.name, choose } : null);
        openSettings('models/rules');
    }
    // The row of the rules: offered where something can apply them or they were set up or chosen. Pressed, rules that
    // can choose are chosen; the rest open their page, which says what is missing.
    function rulesRow() {
        const { routing } = state;
        if (state.choice.kind !== 'rules' && !routing?.routers.length && !routing?.policy) return null;
        return { facts: rulesFacts(routing, store.index()), selected: ruled(), edit: Boolean(routing?.policy) };
    }
    /** The room's own tier ('' = Default) for its new work. It moves nothing else and arms no new work. */
    function chooseTier(tier) {
        if (state.tierSaving || state.destroyed) return state.tierSaving;
        if (state.saving || (tier === 'ultrafast' && state.choice.kind === 'rules')) return Promise.resolve(false);
        const say = modalNotice(sheet?.el, showToast);  // named at the press: the sheet it was pressed in, never a later one
        if (serverOlder(say)) return Promise.resolve(false);
        const target = state.target, seen = snapshot();
        if (acceleratedTier(tier) && (!beside() || target === '')) return Promise.resolve(false);
        let settle = () => {};
        state.tierSaving = new Promise((resolve) => { settle = resolve; });
        sheet?.paint();  // the strip shows the save in flight before it is sent
        const saving = state.tierSaving;
        void (async () => {
            let ok = false;
            try {
                const asked = isMain && tier === 'ultrafast' ? await confirmUltrafast(say) : null;
                if (isMain && tier === 'ultrafast' && !asked) return;
                if (seen !== snapshot()) throw new Error(changed);
                const guarded = acceleratedTier(tier) && Boolean(target);
                const reply = await saveTier(scoped({ processing: tier, ...(guarded ? { if_target: target } : {}),
                    ...(asked ? { confirmed: asked } : {}) }));
                if (state.destroyed) return;
                if ((reply?.project_id || '') !== projectId || reply?.ok !== true) {
                    throw new Error('The server did not confirm the tier.');
                }
                // A concurrent state read may already show this write, or another window's later choice.
                if (seen !== snapshot() && !matches(reply)) throw new Error(changed);
                // Default and portable tiers can be saved while the route is unconfirmed. Their
                // receipt settles the choice, but cannot re-enable acceleration on the old model.
                const saved = state.target === '' ? { ...reply, processing_target: '' } : reply;
                if (typeof saved.processing_choice !== 'string' || (target !== undefined && processingTarget(saved) === undefined)) {
                    invalidateTarget();
                    throw new Error('The server did not confirm the tier.');
                }
                const landedTarget = processingTarget(saved);
                if (landedTarget !== undefined && landedTarget !== state.target) {
                    // A guarded save named the displayed target. Publishing that same payer may
                    // change its token (e.g. the first durable API revision), not the model.
                    if (!guarded || !landedTarget || saved.processing_choice !== tier || seen !== snapshot()) {
                        invalidateTarget();
                        throw new Error(changed);
                    }
                    state.target = landedTarget;
                }
                readTier(saved);
                if (target !== undefined && state.tier !== tier) throw new Error(changed);
                haptic('tick');
                ok = true;
            } catch (error) {
                if (error?.status === 409 && target && seen === snapshot()) holdAcceleration();
                if (!state.destroyed) say(error?.message || 'Could not change the processing tier.', 'error', { translate: error?.status === undefined || 'server' });
            } finally {
                state.tierSaving = null;
                if (!state.destroyed) { render(); refreshState(true); }
                settle(ok);
            }
        })();
        return saving;
    }
    async function setPinned(route, pinned) {
        const say = modalNotice(sheet?.el, showToast);
        try {
            await store.setPinned(route, pinned);
        } catch (error) {
            if (!state.destroyed) say(error?.message || 'Could not change the pinned models.', 'error', { translate: error?.status === undefined || 'server' });
        }
    }

    /* --- the sheet: opened by a press, never hover; one capsule or sheet open at a time --- */
    const mediaScope = isMain ? 'main_chat' : 'room';
    function syncMediaSharing() {
        if (!sheet || !sharing) return;
        const { box, note, button } = sharing;
        const own = ownRemote(), route = mediaRoute();
        box.hidden = !own && !(state.computers?.engines || []).some(connected);
        const words = own ? ROOM_SERVER_OWN_NOTE : ROOM_SERVER_NOTE;
        if (words !== sharing.noteWords) { note.textContent = words; sharing.noteWords = words; }
        button.hidden = !route;
        button.disabled = Boolean(state.saving);
        const key = route?.model || '';
        if (sharing.key === key) return;
        sharing.key = key;
        if (!route) return;
        button.textContent = mediaSharingWords(undefined);
        const observation = sharing.observation = {};
        void readMediaSharing((answer) => save(scoped({ kind: 'model', ...route, [CONFIRMATION_FIELD]: answer })), mediaScope)
            .then((allowed) => {
                if (sharing?.observation === observation && sharing.key === key) {
                    button.textContent = mediaSharingWords(allowed);
                    sheet?.reposition();
                }
            });
    }
    function openSheet() {
        if (sheet || state.destroyed) return;
        control.peers.forEach((peer) => peer.snapClosed());
        head.setAttribute('aria-expanded', 'true');
        el.dataset.sheetOpen = 'true';
        row.dataset.ownerSheet = 'true';
        const serverNote = doc.createElement('div');
        serverNote.className = 'model-sheet-server';
        const note = doc.createElement('p');
        note.className = 'model-sheet-note';
        const button = doc.createElement('button');
        button.type = 'button';
        button.className = 'btn btn-default btn-sm';
        button.addEventListener('click', () => {
            if (!mediaRoute() || serverOlder()) return;
            closeSheet({ focus: true });
            saveChoice(state.choice, { mediaScope });
        });
        serverNote.append(note, button);
        serverNote.hidden = true;
        sharing = { box: serverNote, note, button };
        sheet = openModelSheet({
            anchor: row, label: isMain ? 'Model for new work here and in new rooms' : 'Model for new work here', doc, place, head: serverNote,
            stack: isStack, coarse: isCoarse, returnFocus: head,
            list: {
                store, main: () => state.main, current: () => pickable(shown()), tierOf, lead: leadNote,
                // Main's row stands in both Project rooms and the Main chat so a detached chat can return to Follow Main in one tap.
                mainRow: 'follow', follows: () => follows(), mainFacts, rules: rulesRow,
                onRules: () => {
                    if (rulesState(state.routing).state !== 'ready') { openRules({ use: !ruled() }); return; }
                    closeSheet({ focus: true });
                    void pickRules();
                },
                onEditRules: () => openRules(),
                // The room's model now, then the owner's recent ones: the row it stands on is always in view.
                recents: () => [pickable(shown()), ...store.recents()].filter(Boolean),
                onRoute: (route) => { closeSheet({ focus: true }); pick(route); },
                onPin: setPinned,
                onSettings: () => { closeSheet(); openSettings(); },
            },
            // Main's pin decides what a route that follows Main runs on, and Main's row says its account
            // even while the room or Main chat has its own model: the sheet asks for it whatever the choice.
            tier: { onChoose: chooseTier, view: tierView, mainRoute: () => state.main },
            onClose: () => {
                sheet = null;
                sharing = null;
                head.setAttribute('aria-expanded', 'false');
                delete el.dataset.sheetOpen;
                delete row.dataset.ownerSheet;
                onLayout?.();
                onSettled?.();
            },
        });
        void store.read();
        void store.readRecents();
        detailAsked = null;
        render();  // the open sheet's own reads: its route's endpoints, and Main's account where it decides a tier
        onLayout?.();
    }
    function closeSheet({ focus = false } = {}) {
        sheet?.close({ focus });
    }
    const onHead = () => { if (sheet) closeSheet(); else openSheet(); };
    head.addEventListener('click', onHead);

    // The composer's row treats it as one of its capsules: it fits closed like them, and opening one closes the others.
    const control = {
        el, kind: 'model', hoverCapable: false, peers: [],
        isOpen: () => Boolean(sheet), isPinned: () => Boolean(sheet), isSettled: () => true,
        measureName() {}, sayHint() {}, relayout() { sheet?.reposition(); },
        setOpen(open) { if (open) openSheet(); else closeSheet(); },
        snapClosed() { closeSheet(); },
        destroy() {},
    };
    let observedSettings = store.settingsSeen?.(), observedPlans = store.index()?.connectionPlansKnown;
    const unsubscribe = store.subscribe(() => {
        if (state.destroyed) return;
        const seen = store.settingsSeen?.();
        const plans = store.index()?.connectionPlansKnown;
        if (seen !== observedSettings || plans !== observedPlans) {
            observedSettings = seen;
            observedPlans = plans;
            onEffortSourceChange();  // repaint only; the capsule open/route-change path owns its reads
        }
        render();
    });
    render();

    return {
        el,
        capsule: control,
        /** Effort opened (`opened`), or the room's state was read while it is open. A model on a named OpenAI-compatible
         *  key (a Kimi key's plan and rules are the settings') gets one fresh settings read for that opening, or for that
         *  model coming under the open capsule. Returns true if the hint should be cleared for a new route; an adopted
         *  document repaints it through the store subscription above. */
        readEffortSource(opened = false) {
            const route = shown(), key = routeKey(route);
            if (!opened && effortAsk?.key === key) return false;
            effortAsk = { key, seen: store.settingsSeen?.() ?? 0 };
            if (settingsPlanSource(routeSource(route))) void store.readConnections({ fresh: true });
            return true;
        },
        effortHint(tier) {
            const route = shown(), source = routeSource(route);
            const index = store.index();
            if (!settingsPlanSource(source) || !index?.connectionPlansKnown || effortAsk?.key !== routeKey(route)
                || !((store.settingsSeen?.() ?? 0) > effortAsk.seen)) return '';
            // What a Kimi key sends for this tier by the server's rules, the model as Main names it (never the local lane's).
            const effort = kimiEffort(index.connections.find((entry) => entry.id === source), describe(route)?.id);
            const level = effort?.level(tier);
            return !effort ? '' : effort.fixed ? tx('Kimi: fixed effort.') : level ? fmt('Kimi: {level}.', { level: effortLabel(level) }) : '';
        },
        /** One `/api/state` body (or a room's own read): what Main is now, this room's own model and tier, and the
         *  server engines (`computers`). A partial body keeps the last known model until the room is read. */
        syncState(data) {
            if (state.destroyed || !data) return;
            if (data.computers !== undefined) state.computers = computersOf(data);
            if (data.processing_tiers) store.adoptTiers?.(data.processing_tiers);
            const room = projectId ? data.projects?.find?.((project) => project?.id === projectId) : data.main_chat;
            // An unlisted Project still awaits its own read. Main chat can prove the server
            // supports targets, but its token never belongs to this Project.
            if (state.target === undefined && processingTarget(data.main_chat) !== undefined) state.target = '';
            if (data.main_route && data.media_recipients) {
                state.recipients = { ...data.media_recipients };
                state.mainAccount = typeof data.main_account === 'string' ? data.main_account : null;
            }
            if (room) state.ownRecipients = data.main_route ? {} : { ...data.media_recipients };
            // A whole body names Main's route, and the rules where its server has them: without them it has none.
            if (data.main_route || data.model_routing !== undefined) state.routing = routingOf(data);
            // A whole state body names Main's route; the server that also keeps the Main chat's own choice names it.
            if (isMain && data.main_route) {
                state.keepsChat = Boolean(data.main_chat);
                if (!state.keepsChat && armed) armed = null;  // an older server takes no new task: Send says so again
            }
            // Main moves on its own: a save in flight answers for this room's choice alone, and its answer is judged
            // against Main as it is by then (`saveChoice`), so Main's route is read whatever is saving.
            const before = beside(), main = normalizeRoute(data.main_route);
            if (main) state.main = main;
            if (room && (!state.saving || processingTarget(room) !== undefined)) {
                state.choice = normalizeChoice(room.model_choice);
                if (typeof room.name === 'string') state.name = room.name;
                readTier(room, before, room.processing_main_route || main);
            } else if (before && !sameRoute(before, beside())) {
                if (state.target === undefined) invalidateTarget();
                else holdAcceleration();
            }
            render();
            onNewWork();  // another window's change of this room's model voids a pick made here (`newWork.armed`)
        },
        hasPendingSave: () => Boolean(state.saving || state.tierSaving),
        /** Send owns every write it waits through. A refusal leaves the draft for a later explicit Send. */
        pendingSave: async () => {
            let ok = true;
            while (state.saving || state.tierSaving) {
                if ((await Promise.all([state.saving, state.tierSaving])).includes(false)) ok = false;
            }
            return ok;
        },
        /** The capsule's one save path: a route, null to follow Main, or the rules. */
        pick, pickRules,
        chooseTier,
        /** The model the capsule shows now and the host's word for its recipient, `{model, use_local, witness}` or
         *  null (an attachment's recipient, composer.js). Rules vouch for no recipient, even when removed and the
         *  capsule shows their ordinary fallback. The word is the shown choice's kind's (`main`: following Main;
         *  `model`: its own); `witness` is '' when the host named none, since a typed map's bare word is another
         *  route's. An older host types no word: its one word is the name's. */
        shownRoute: () => {
            if (state.choice.kind === 'rules') return null;
            const route = shown();
            if (!route) return null;
            const local = Boolean(route.use_local);
            const label = `${route.model}|${local ? 1 : 0}`;
            const kind = `${label}|${follows() ? 'main' : 'model'}`;
            const typed = Object.keys(state.recipients).some((key) => /\|(?:main|model)$/.test(key));
            const word = state.ownRecipients[kind] || state.recipients[kind] || (typed ? '' : state.recipients[label]);
            return { model: route.model, use_local: local, witness: String(word || '') };
        },
        /** What this window's next message is sent as (composer.js). */
        newWork: {
            /** Null for an ordinary message; else the saved choice's `token` the frame names, the `model` in the
             *  owner's word ('' with `rules`: they choose it when the task starts) and `changed`: the room's model is
             *  no longer the one picked here (another window's pick), so nothing may be sent on it. */
            armed: () => (armed ? { token: armed.token, model: describe(routeOf(armed.choice))?.short || '',
                ...(byRules(armed.choice) ? { rules: true } : {}), changed: !sameChoice(state.choice, armed.choice) } : null),
            /** The message `id` went out naming the choice `token`: no later message names it too, until the host
             *  says how it took that one. A pick made since (while the message's files were uploading) is another
             *  choice: it stays armed, and this message's word never touches it. */
            sent(id, token) {
                if (!id || !armed || armed.token !== token) return;
                flight = { ...armed, id: String(id), freed: false };
                arm(null);
            },
            /** The host's word on that message, by its live echo or by its saved row in history: taken as new work
             *  (`spent`), the room stands on the choice it named; taken otherwise (a Reply addressed to a work), the
             *  choice waits for a message again. A word on any other message changes nothing. */
            settled(id, spent) {
                if (flight?.id !== String(id || '')) return;
                if (spent) land('spent');
                else if (flight.freed) flight = null;  // already waiting again
                else { land('waits'); flight = null; }
            },
            /** The host refused that message because the choice it named is no longer the room's: nothing started
             *  on it, and it does not wait either. */
            refused(id) { if (flight?.id === String(id || '')) land('void'); },
            /** The owner gave up the unconfirmed copy of message `id` (Discard, or its words went back to the
             *  composer) before the host's word came: the choice it named waits for a message again, as if the
             *  message had not been taken; a later word that it was still settles it. */
            released(id) { if (flight?.id === String(id || '') && !flight.freed) land('waits'); },
            /** The pick made here no longer stands (said to the owner): the next message is an ordinary one. */
            drop() { picked = null; if (armed) arm(null); },
        },
        open: openSheet,
        destroy() {
            state.destroyed = true;
            closeSheet();
            unsubscribe();
            head.removeEventListener('click', onHead);
        },
    };
}
