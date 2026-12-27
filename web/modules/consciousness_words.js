import { tr, fmt, isEnglish, lookupString } from './i18n.js';
import { shortName } from './chat_model_routes.js';
import { parseModelSource } from './route_editor_primitives.js';
import { taskPresentation, toldNobody } from './log_events.js';
import { taskCostMeta } from './chat_activity.js';
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';
import { formatLimitUsd, formatUsd, limitUsdParts, number } from './storage_format.js';
import { incompletePriceCoverage } from './limit_words.js';

/** The same account stamp on wake and delivery rows; account names remain authored. */
export function sendsAsHtml(sender) {
    if (!sender?.label) return '';
    return sender.owner ? escapeHtml(tr('places.identity.as_you', 'as you'))
        : fmt('as {label}', { label: `<span data-i18n-authored>${escapeHtml(sender.label)}</span>` });
}

// The owner's words for consciousness, places and safety (owner's final names, 21.10), in one place.
// Stored values never change: only these words do, so a relabel is one line here. Pure data and pure
// helpers over host facts; nothing here reads the network or the page.

export { AUTONOMY_LEVELS, autonomyOf } from './consciousness_autonomy.js';

/** Place state: stored active / silent / paused. `word` is the row's status word. */
export const PLACE_STATES = Object.freeze([
    { value: 'active', label: 'Active', word: 'active', note: 'Lives here: listens, wakes when its list says so, speaks and acts.' },
    { value: 'silent', label: 'Silent', word: 'silent', note: 'Hears everything here and changes nothing: no messages, reactions, edits or moderation.' },
    { value: 'paused', label: 'Paused', word: 'paused', note: 'Away from this place: no wakes, no actions. Still connected; reported events are saved.' },
]);

/** What Silent enforces, said by the host (verbatim, owner 21.10). */
export const SILENT_CARD = "Writes through this connector's declared tools and delivery queue are blocked. Scripts, browser actions and unintegrated code may still write.";

/** Safety levels, each kind its own row, named by what the Supervisor reads before it runs (owner, 11 Nov 2026:
 *  Off / Outgoing / + Commands); stored off / light / full. The Settings rows restate these words as data
 *  (settings_rows.js); a test holds the two together. */
export const SAFETY_LEVELS = Object.freeze([
    { value: 'off', label: 'Off', note: 'No model checks. What Ouroboros may edit is set by Access.' },
    { value: 'light', label: 'Outgoing', note: 'Messages, posts, skills, connectors and starting work are read first.' },
    { value: 'full', label: '+ Commands', note: 'Also checks selected commands and edits, including some hooks, skill files and agent instructions. Routine reads, test runs and ordinary edits in your workspace or home usually need no model check. It does not inspect files a command loads or restrict program access.' },
]);

/** The typed facts of `places.WAKE_FACTS`: wake choices and observations about one message. */
const FACT_WORDS = Object.freeze({
    direct_message: { wake: 'direct messages', heard: 'addressed to it' },
    group_dm: { wake: 'group messages', heard: 'group message' },
    mention: { wake: 'mentions', heard: 'mentions it' },
    reply_to_me: { wake: 'replies', heard: 'reply to it' },
    my_thread: { wake: 'replies in its threads', heard: 'in its thread' },
    new_issue: { wake: 'new issues', heard: 'new issue' },
    new_pull_request: { wake: 'new pull requests', heard: 'new pull request' },
    review_requested: { wake: 'review requests addressed to me', heard: 'review requested' },
    assigned: { wake: 'assignments addressed to me', heard: 'assigned to it' },
    any_message: { wake: 'every message', heard: '' },
    from_bot: { wake: 'also wakes on bot messages', heard: 'from a bot' },
    legacy_addressed: { wake: 'messages addressed to it', heard: 'addressed to it' },
});
export const WAKE_FACT_WORDS = Object.freeze(Object.fromEntries(Object.entries(FACT_WORDS)
    .map(([fact, words]) => [fact, words.wake])));

/** Who added a wake item or a note. */
export const AUTHOR_WORDS = Object.freeze({
    connector: 'added by connector',
    owner: 'added by you',
    ouroboros: 'added by Ouroboros',
    migration: 'carried over',
});

/** A recent wake's safety facts, as chips: a warning worth reading takes the warn pair, a plain fact stays neutral. */
export const CHECK_CHIPS = Object.freeze({
    checked: { label: 'checked', tone: 'neutral' },
    warned: { label: 'warned', tone: 'warn' },
    sent_despite: { label: 'allowed despite the check', tone: 'warn' },
    held: { label: 'held', tone: 'warn' },
    not_checked: { label: 'not checked', tone: 'neutral' },
});

export const placeStateOf = (value) => PLACE_STATES.find((state) => state.value === value) || null;
/** No kind is checked under "What calls it here". Then no event starts a new conversation at once, yet a conversation
 *  that already has live work can still wake its author (`place_intake.author_hears`, `offer_arrival`): the words of
 *  such a place state the setting and promise neither a wake nor silence. A bot check alone is a checked kind; Paused
 *  and consciousness off say their own. */
export const noKindChecked = (place) => !place?.wakes?.length;
/** Active's note while no kind is checked: what calls it is said once, under "What calls it here". */
export const ACTIVE_UNCHECKED_NOTE = 'Lives here: listens, speaks and acts.';
export const safetyLevelOf = (value) => SAFETY_LEVELS.find((level) => level.value === value) || null;

/** «a», «a and b», «a, b and c». */
export function listWords(words) {
    const list = words.filter(Boolean);
    if (list.length < 2) return list.join('');
    return fmt('{head} and {last}', { head: list.slice(0, -1).join(', '), last: list[list.length - 1] });
}

export const capitalized = (text) => {
    const value = String(text || '');
    return value ? value[0].toUpperCase() + value.slice(1) : value;
};

/** One wake fact in words; a declared label wins; an unknown kind keeps its spelling. */
export const wakeFactWord = (fact, labels = null) => labels?.[fact] || (WAKE_FACT_WORDS[fact]
    ? tr(`places.wake.${fact}`, WAKE_FACT_WORDS[fact]) : String(fact || '').replace(/_/g, ' '));

/** A heard fact names this message; the universal any_message adds no chip, even when labelled. */
export function heardFactWord(fact, labels = null) {
    const word = FACT_WORDS[fact]?.heard;
    return word === '' ? '' : labels?.[fact] || (word
        ? tr(`places.heard.${fact}`, word) : String(fact || '').replace(/_/g, ' '));
}

/** `{id: label}` for declared facts, including signals (`facts` entries that are objects). */
export const signalLabels = (facts) => Object.fromEntries((Array.isArray(facts) ? facts : [])
    .filter((item) => item && typeof item === 'object' && item.id && item.label).map((item) => [item.id, item.label]));

export const authorWord = (author) => AUTHOR_WORDS[author] || (author ? fmt('added by {author}', { author }) : '');

/** The row's status word for a stored state; an unknown state says so instead of guessing. */
export const placeStateWord = (state) => placeStateOf(state)?.word || tr('places.state.unknown', 'state unknown');

/** Who wrote a circle's words or a description, and who placed a place in its circle (the stored author). */
export const writtenByWord = (author) => (author === 'owner' || author === 'migration'
    ? tr('places.written.owner', 'written by you') : tr('places.written.ouroboros', 'written by Ouroboros'));
export const placedByWord = (author) => (author === 'owner' || author === 'migration'
    ? tr('places.placed.owner', 'placed here by you') : tr('places.placed.ouroboros', 'placed here by Ouroboros'));

const TITLE_SEP = ' · ';
/** Two labels that read the same, case and spacing aside: «FRONT/OFFICE» and «Front / Office». */
export const sameWords = (a, b) => String(a || '').toLowerCase().replace(/\s+/g, '') === String(b || '').toLowerCase().replace(/\s+/g, '');
/** The service a place is on, as its row and its sheet name it quietly. */
export const placeService = (place) => String(place.serviceLabel || place.provider || '');

// A model a place or a circle is given, as a row says it: the two aliases by their role's name, a route by the
// model's own short name (`z-ai/glm-5.3` reads `glm-5.3`).
const MODEL_ALIASES = Object.freeze({ main: ['places.model.main', 'Main'], light: ['places.model.light', 'Light'] });
export const isModelAlias = (value) => Object.hasOwn(MODEL_ALIASES, String(value || ''));
export const placeModelWord = (value) => (isModelAlias(value) ? tr(...MODEL_ALIASES[value]) : shortName({ model: String(value || '') }));
/** The model consciousness thinks with, from the route its server publishes (`model_route` of GET /api/consciousness:
 *  `{value, layer, local}`), in the words Costs and the Consciousness tab share: a local route is `Local model`
 *  whatever name its slot holds, a route that follows Main says so; '' when the read does not say. */
export function modelRouteWords(route) {
    if (!route?.value) return '';
    const name = route.local ? tr('consciousness.model.local', 'Local model') : parseModelSource(route.value).model || route.value;
    return route.layer === 'main' ? fmt('{model} (Main model)', { model: name }) : name;
}
/** What an empty Model field of a place uses, from its `model_route` and its circle as last read (a circle's model
 *  edit does not revise its places' rows): `{circle, model}`, `circle` empty for the consciousness model and `model`
 *  empty when this read does not say which one that is. A route on the local runtime is said as `Local model`. */
export function inheritedModel(place, circle = null) {
    const route = place.modelRoute;
    const routed = () => (route.local ? tr('consciousness.model.local', 'Local model') : placeModelWord(route.value));
    if (circle?.model) {
        // An alias is named by what it resolves to now, which only a place that inherits it carries.
        const resolved = isModelAlias(circle.model) && route?.layer === 'circle' && route.value;
        return { circle: circle.name, model: resolved ? routed() : placeModelWord(circle.model) };
    }
    return { circle: '', model: route?.layer === 'consciousness' && route.value ? routed() : '' };
}
/** One title for a place's row and its sheet: its label without the service it is on and without its circle's own
 *  name; a whole-account place with nothing left takes the account's name from its connector's status; the service
 *  itself is the last resort. */
export function placeTitle(place, { circle = null, status = null } = {}) {
    const service = placeService(place);
    let parts = String(place.label || '').split(TITLE_SEP).map((part) => part.trim()).filter(Boolean);
    if (parts.length > 1 && sameWords(parts[0], service)) parts = parts.slice(1);
    if (circle && parts.length > 1 && sameWords(parts[parts.length - 1], circle.name)) parts = parts.slice(0, -1);
    if (circle && parts.length > 1 && sameWords(parts[0], circle.name)) parts = parts.slice(1);
    let title = parts.join(TITLE_SEP);
    if (!title || sameWords(title, service)) title = String(status?.workspace_name || status?.team_name || status?.account_label || '');
    return title || service;
}
/** The instance a place is bound to (its conversation, else its account): what tells two same-titled rows apart. */
export const placeInstance = (place) => String(place.conversationId || place.accountId || '');

// The identifier a service knows its people by, for «Add mine» (from the place's provider).
const ACCOUNT_ID_WORDS = Object.freeze({ slack: 'your member ID (U…)', telegram: 'your numeric user ID' });
const EMAIL_PROVIDERS = new Set(['email', 'e-mail', 'mail', 'gmail', 'imap', 'smtp']);

/** «your member ID (U…)» on Slack, «your numeric user ID» on Telegram, «your email address» for mail; else the plain words. */
export function accountIdText(provider) {
    const key = String(provider || '').trim().toLowerCase();
    if (EMAIL_PROVIDERS.has(key)) return 'your email address';
    return ACCOUNT_ID_WORDS[key] || 'the account ID this service uses';
}

/** How much of the service a place covers, from its record (a connector's own scope word wins). */
export function placeScopeText(place) {
    if (place?.scope === 'conversation' || place?.conversationId) {
        return place?.conversationId ? `one conversation · ${place.conversationId}` : 'one conversation';
    }
    if (place?.accountId) return `whole account · ${place.accountId}`;
    return 'everything this connector serves';
}

/** A dollar amount as Costs writes it (grouped); an absent amount is the dash, never $0.00. */
export const usdText = formatUsd;

export function allowanceCoverage({ unknownUnmetered, allowanceOpenRows }) {
    const open = allowanceOpenRows > 0 ? 'The total may change as accounting settles.' : '';
    return [incompletePriceCoverage(unknownUnmetered), open].filter(Boolean).join(' ');
}

/** The money line of the chip's Shade and the Dashboard's headline card: «$2 of $15 in the last 24 hours», in the
 *  limit's money; the same coverage as the Costs meter, or simply "so far" when only accounting is open. */
export function allowanceText(snapshot) {
    const { spentUsd, dailyUsd } = snapshot;
    if (spentUsd === null || dailyUsd === null) return '';
    const coverage = snapshot.unknownUnmetered > 0 ? allowanceCoverage(snapshot) : '';
    const sofar = !coverage && snapshot.allowanceOpenRows > 0 ? ' so far' : '';
    const degraded = snapshot.integrityDegraded ? ' (ledger integrity degraded)' : '';
    return `${formatLimitUsd(spentUsd, dailyUsd)}${sofar} of ${formatLimitUsd(dailyUsd, dailyUsd, 'limit')} in the last 24 hours${degraded}${coverage ? `. ${coverage}` : ''}`;
}

// The owner's move (DESIGN "Status marks", amber): consciousness stopped by a spending limit (new starts refused by
// its allowance, or its own wake held by a limit its records prove). A failure is an outcome's red dot, an unconfirmed
// outcome or an unreadable owner chat a ring, a due wake the still mark. A held wake's own mark follows its cause.
const OWNER_MOVE = new Set(['allowance_exhausted']);
const FAILED = new Set(['wake_failed', 'wake_rejected', 'stopped']);
const UNCONFIRMED = new Set(['wake_outcome_unknown', 'allowance_unknown', 'owner_chat_unknown']);
const ALLOWANCE_HOLDS = new Set(['allowance', 'allowance_and_cap']);
// Every limit the host proves held the wake: only the owner raises one, or ends the wake.
const SPENDING_HOLDS = new Set([...ALLOWANCE_HOLDS, 'per_task_cap', 'launch_ceiling', 'total_budget', 'per_task_fence']);
// The limits edited in Costs. A running work's own cap (per_task_cap) is raised in chat, and a fence of its own work
// is that work's, so neither is a Costs step.
const COSTS_HOLDS = new Set([...ALLOWANCE_HOLDS, 'launch_ceiling', 'total_budget']);
// A held wake by its cause: a spending limit, or a stop of the app or Panic that only the owner's Resume releases, is
// the owner's amber dot (DESIGN §4: Resume after a restart or Panic); the owner's or Ouroboros's Pause two bars; a
// sleep that ends by itself and a wake only queued for a worker the still mark; a technical, unreadable or unproven
// hold a ring.
const OWNER_HOLDS = new Set([...SPENDING_HOLDS, 'restart', 'panic']);
const HELD_MARKS = Object.freeze({ owner: 'pause', sleep: 'still', queued: 'still' });
const PAUSED = ['task.phase.paused', 'Paused'];
const HELD_WORDS = Object.freeze({ owner: PAUSED, sleep: ['task.phase.waiting', 'Waiting'],
    queued: ['task.phase.queued', 'Queued'], technical: PAUSED, technical_resume: PAUSED, safety_record_unwritable: PAUSED });

/** The task id of its own wake while it is held and consciousness is on, else '': the one wake the clock waits for,
 *  whatever holds it (consciousness_hold.held_sentence says what). */
export const heldWake = (snapshot) => (snapshot?.enabled === true && snapshot.status === 'wake_paused'
    && snapshot.liveWakeHeld === true ? snapshot.liveWakeTaskId : '');

/** Whether its own wake is held, proven, at the allowance it started with (consciousness_hold.hold_cause): the
 *  status word stays `wake_paused`; the cause is its own fact. */
export const allowanceHold = (snapshot) => Boolean(heldWake(snapshot)) && ALLOWANCE_HOLDS.has(snapshot.holdCause);

/** The held wake's one mark (DESIGN "Status marks") and its status word, from the cause its records prove. */
export function heldWakeState(snapshot, translate = tr) {
    const cause = snapshot.holdCause;
    if (snapshot.holdReturnsOn) return { mark: { shape: 'pause', hue: 'ink' }, word: translate(...PAUSED) };  // no move of a person
    if (OWNER_HOLDS.has(cause)) return { mark: { shape: 'dot', hue: 'owner' }, word: translate(...PAUSED) };
    const [key, fallback] = HELD_WORDS[cause] || ['task.phase.unknown', 'State unknown'];
    return { mark: { shape: HELD_MARKS[cause] || 'ring', hue: 'ink' }, word: translate(key, fallback) };
}

/** The block and Costs keep the English advice until its node has a scope. Static advice used to be
 *  overlay text: honour those scoped words. Never look up a sentence with amounts filled in. */
export const mountedAdvice = (template, params) => node => {
    const exact = !params && !isEnglish() && lookupString(template, node);
    return exact?.found ? exact.text : fmt(template, params);
};

/** Whether a monthly sum is the limit all works share (`accounting.month`, usage_days.month_facts), so that a sentence
 *  names the money that decides and its door opens the number that can be raised. */
export const monthRules = (accounting) => typeof accounting?.month?.limit_usd === 'number';

/** Whether the shared limit, the total budget or the month's, has room now, from the accounting one `/api/state` body
 *  carries (`remaining_known_usd`; the Resume door refuses only when nothing is left): `room` true or false with the
 *  line that says the next step, or null with no line when the body does not say. A wake held by that limit keeps its
 *  pause after a raise, so this, not the pause's rail, decides whether raising it is still the step. */
export function totalBudgetNow(accounting, say = fmt) {
    const left = accounting && accounting.available !== false ? accounting.remaining_known_usd : null;
    if (typeof left !== 'number' || !Number.isFinite(left)) return { room: null, words: '' };
    const budget = monthRules(accounting) ? 'The monthly limit' : 'The total budget';
    if (left <= 0) return { room: false, words: say(`${budget} has nothing left now: raise it in Costs, then Resume.`) };
    const { amount, lessThan } = limitUsdParts(left, accounting.limit_usd, 'left');
    return { room: true, words: say(lessThan ? `${budget} has less than {amount} left now: Resume continues it.`
        : `${budget} has {amount} left now: Resume continues it.`, { amount }) };
}

const COSTS_NEXT = 'the limit alone resumes nothing. Stop now on its card ends it and frees the clock for its next check.';

/** What Resume of a wake held at its daily share may add, as the host estimates it now
 *  (`live_wake_hold.resume_additional_usd`, consciousness_api.js `holdAdditionalUsd`), in one action's money (`formatUsd`:
 *  cents, a sub-cent amount in its own digits): an estimate until the press, never a ceiling, for the grant its answer
 *  names may differ; none, or unknown. The total budget is its own limit beside the allowance and binds every send: what
 *  it leaves of the room (`holdAvailableUsd`) is said beside it when that is less, and an empty total budget is not the
 *  allowance spent; `month` says that this shared limit is the month's (`monthRules`). '' when the host gave no
 *  estimate, unless Costs also needs its own next steps. Compose that entire Costs note before translation, so its
 *  estimate and actions fall back together. */
export function wakeResumeRoomWords(snapshot, { costs = false, render = fmt, month = false } = {}) {
    const more = snapshot?.holdAdditionalUsd;
    if (more === undefined) return costs ? render(`No spending estimate is available for Resume. Raising ${COSTS_NEXT}`) : '';
    const now = snapshot.holdAvailableUsd;
    const say = (template, params) => render(costs ? `${template}; raising ${COSTS_NEXT}` : template, params);
    const budget = month ? 'the monthly limit' : 'the total budget';
    if (more === null) return now === 0 ? say(`Estimated room on Resume: none now, ${budget} has nothing left`)
        : say('Estimated room on Resume: unknown now');
    if (more <= 0) return say('Estimated room on Resume: none');
    if (typeof now === 'number' && now < more) {
        return say(`Estimated room on Resume: {additional} from the allowance, {available} available now because ${budget} has less left`, {
            additional: formatUsd(more), available: formatUsd(now),
        });
    }
    return say('Estimated room on Resume: {amount}', { amount: formatUsd(more) });
}

/** Whether a limit edited in Costs is what lets it go on: new starts refused by the allowance or by the month's money (which
 *  it also waits out by itself), or its own wake held by the allowance, the limit it started with or the total budget. */
export const costsMove = (snapshot) => snapshot.enabled === true
    && (['allowance_exhausted', 'month_exhausted'].includes(snapshot.status) || (Boolean(heldWake(snapshot)) && COSTS_HOLDS.has(snapshot.holdCause)));

/** The one status mark of a consciousness state, for the bar's chip and the Dashboard's headline alike; `owner` adds
 *  an owner's move the caller knows of (an Evolution campaign that waits for the owner). */
export function consciousnessMark(snapshot, { owner = false } = {}) {
    const off = snapshot.enabled === false;
    const unknown = snapshot.enabled === null;
    const status = snapshot.status;
    const held = heldWake(snapshot) ? heldWakeState(snapshot).mark : null;
    if (owner || (!off && !unknown && (OWNER_MOVE.has(status) || held?.hue === 'owner'))) return { shape: 'dot', hue: 'owner' };
    if (held) return held;
    if (status === 'thinking') return { shape: 'moving', hue: 'ink' };
    if (off) return { shape: 'none', hue: 'ink' };
    if (FAILED.has(status)) return { shape: 'dot', hue: 'failed' };
    if (unknown || UNCONFIRMED.has(status)) return { shape: 'ring', hue: 'ink' };
    // A wake that returned while paused or pausing (no wake held now) keeps the two bars.
    if (status === 'wake_paused') return { shape: 'pause', hue: 'ink' };
    return status === 'due' ? { shape: 'still', hue: 'ink' } : { shape: 'none', hue: 'ink' };
}

/** «12:40» in the viewer's clock, or '' for an absent or unreadable instant. */
export function clockText(value) {
    const time = Date.parse(String(value || ''));
    if (!Number.isFinite(time)) return '';
    return new Date(time).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
}

/** The chip's clock in the viewer's zone; only an unexplained due wake names its appointment. */
export function deadlineWords(snapshot, now = Date.now()) {
    if (snapshot.liveWakeTaskId || snapshot.liveWakeHeld || snapshot.enabled === false || snapshot.enabled === null) {
        return '';
    }
    const next = Date.parse(snapshot.nextWakeAt);
    if (!Number.isFinite(next)) return '';
    const due = next <= now;
    if (due && snapshot.status !== 'due') return '';
    const value = due ? snapshot.appointmentAt : snapshot.nextWakeAt;
    const at = new Date(value);
    if (!Number.isFinite(at.getTime())) return due ? tr('consciousness.due', 'due') : '';
    const date = at.toDateString() === new Date(now).toDateString() ? ''
        : `${at.toLocaleDateString([], { month: 'short', day: 'numeric' })} `;
    const time = date + clockText(value);
    return due ? fmt('since {time}', { time }) : time;
}

/** Own wakes and all place wakes keep their order within their separate lists. */
export function splitWakes(wakes) {
    const own = [], places = [];
    for (const wake of Array.isArray(wakes) ? wakes : []) (wake.cause === 'focus' ? places : own).push(wake);
    return { own, places };
}

/** A duration between two instants in words: «40 s», «3 min», «2 h»; '' when either is unknown. */
export function durationText(from, to) {
    const start = Date.parse(String(from || ''));
    const end = Date.parse(String(to || ''));
    if (!Number.isFinite(start) || !Number.isFinite(end) || end < start) return '';
    const seconds = Math.round((end - start) / 1000);
    if (seconds < 60) return fmt('{n} s', { n: seconds });
    const minutes = Math.round(seconds / 60);
    if (minutes < 60) return fmt('{n} min', { n: minutes });
    return fmt('{n} h', { n: Math.round(minutes / 60) });
}

/** The card's terminal family and the server's distinct active phases. */
export function wakePhaseText(wake) {
    const active = { waiting: 'Waiting', queued: 'Queued', paused: 'Paused', unknown: 'State unknown' };
    if (wake.phase in active) return tr(`task.phase.${wake.phase}`, active[wake.phase]);
    if (['running', 'working', 'done', 'warn', 'error', 'cancelled'].includes(wake.phase)) {
        return taskPresentation(wake.phase === 'running' ? 'working' : wake.phase,
            !wake.live && toldNobody({ quietEffective: wake.quiet, spokeElsewhere: wake.spokeElsewhere })).headline;
    }
    return tr('task.phase.unknown', 'State unknown');
}

export function wakeFactsText(wake) {
    return [
        wake.toolCalls === null ? '' : fmt(wake.toolCalls === 1 ? '{n} tool call' : '{n} tool calls', { n: wake.toolCalls }),
        wake.rounds === null ? '' : fmt(wake.rounds === 1 ? '{n} round' : '{n} rounds', { n: wake.rounds }),
    ].filter(Boolean).join(' · ');
}

export function wakeCheckText(check, { compact = false } = {}) {
    const words = {
        checked: 'Safety Supervisor checked {tool}', warned: 'Safety Supervisor warned about {tool}',
        held: 'Safety Supervisor held {tool}', not_checked: 'not checked ({tool})',
        sent_despite: '{tool} was allowed despite the check',
    };
    if (check.chip === 'not_checked' && !check.tool) return tr('consciousness.check.not_checked', 'Not checked');
    const named = { place_reply: tr('consciousness.tool.reply', 'the reply'), send_user_message: tr('consciousness.tool.message', 'the message') }[check.tool];
    const text = words[check.chip] ? fmt(words[check.chip], { tool: named || check.tool }) : '';
    // Sentence case for the chip, except when it starts with a raw tool id.
    const line = !named && check.tool && text.startsWith(check.tool) ? text : capitalized(text);
    return check.chip === 'sent_despite' && !compact
        ? `${line}. ${tr('consciousness.check.effect_unconfirmed', 'This does not confirm that the action happened.')}` : line;
}

/** A warning chip on the wake row says what the Safety Supervisor did in words; a tool it names in words stays, a raw
 *  tool id waits in the row's Details (wakeCheckText). */
export function wakeCheckChip(check) {
    if (!check.tool || ['place_reply', 'send_user_message'].includes(check.tool)) return wakeCheckText(check, { compact: true });
    const words = { checked: 'Safety Supervisor checked a step', warned: 'Safety Supervisor warned about a step',
        held: 'Safety Supervisor held a step', sent_despite: 'A step was allowed despite the check', not_checked: 'Not checked' };
    return words[check.chip] ? tr(`consciousness.chip.${check.chip}${check.chip === 'sent_despite' ? '.admission' : ''}`, words[check.chip]) : '';
}

/** Keep the card's scoped cost projection and its words; openness is said, and an unknown cost leaves the row for its
 *  Details ('' here, never a false zero). */
export function wakeCostText(wake) {
    const meta = taskCostMeta(wake.cost)[0];
    if (!meta || meta === 'Cost unknown' || meta === 'Cost pending' || meta === 'Cost not priced' || meta === 'cost unavailable') return '';
    // These are the card's closed presentation templates, never authored text.
    const words = meta.startsWith('Tracked: up to ') ? fmt('Tracked: up to {amount}', { amount: meta.slice(15) })
        : meta.startsWith('Tracked: ') ? fmt('Tracked: {amount}', { amount: meta.slice(9) })
            : meta.startsWith('up to ') ? fmt('up to {amount}', { amount: meta.slice(6) }) : meta;
    return wake.live || wake.cost.cost_presentation?.accounting_open || wake.cost.cost_presentation?.tracked_final === false
        ? fmt('{cost} so far', { cost: words }) : words;
}
