/** Settings › Accounts and keys (docs/DESIGN.md "Settings"): what Ouroboros signs in with. This module only composes:
 * the page family `accounts` out of three sources that stay in their own modules.
 *
 * - `accounts`: the subscriptions as one head per provider (harness_accounts.js says the facts), each program the engine
 *   reads as not installed with the one press that installs it (and signs in, for a provider), the API keys as one
 *   head per key (settings_connections.js), then the other stored keys as rows (settings_secrets.js, the row helper).
 * - `accounts/<harness>`: one provider's page. harness_accounts.js draws and runs it inside the frame drawn here: the
 *   program's row above the accounts, then the accounts, the ones that need sign-in first.
 * - `accounts/key/<provider>[/<name>]`, `accounts/key/new`: one API key's page; `accounts/key/custom`: a key of the
 *   owner's own.
 *
 * What starts a read: showing a provider's page is the owner's act that reads the accounts and the program, and may
 * start an idle agent daemon, as opening the Accounts tab was. The home and the list never do: the list draws the
 * shared accounts store as it stands, says "Not checked" for what nobody read, and offers one Check, which only
 * reads. Its subscriber arms the status poll only while the engine starts and the list is on screen, so that it
 * sees the recovery end; a list returned to then reads the status once. Shown, the list asks the engine's program
 * inventory once as it stands (never fresh; that read never starts the engine), so a program it lacks can be found. */

import { writeText } from './kept_rows.js';
import { RESTART_LABEL } from './claudexor_restart.js';
import { CLAUDE_SOURCE_ID, mountClaudeModelSource } from './claude_model_source.js';
import { quotedHtml, revealAccountResources } from './account_resources.js';
import { FACET_ACCOUNTS, FACET_CATALOG, FACET_QUOTA, READ_OK, accountRows, claudexorStatus, enginePhase, familyLabel,
    quotaWindowCoversText, quotaWindowIsGeneral } from './claudexor_status_store.js';
import { accountGroups, daemonAnswered, destroyHarnessAccounts, familyAction, initHarnessAccounts, needsSignIn, quotaSummary,
    renderAgentsServiceBanner, serviceBannerLine } from './harness_accounts.js';
import { createHarnessMaintenanceController, currentMissing, knownProgram, maintenanceLatestLine, maintenanceOperationLine,
    maintenanceOperationPending, maintenanceProblemText, maintenanceVersionLine, missingProgram, programsUnknownHtml,
    wakeWords } from './harness_maintenance.js';
import { harnessPresentation } from './harness_presentation.js';
import { fmt } from './i18n.js';
import { patchMarkupRows, patchRows, writeHtml } from './kept_rows.js';
import { doorNameHtml, strokeIcon } from './page_icons.js';
import { apiConnections, modelKeyCounts } from './route_editor_primitives.js';
import { restoreFocusWithoutReveal } from './scroll_fade.js';
import { editorLine, keyHeads, keyPath, keyTitle, mountKeyPage, parseKeyPath, referencesLine, setKeyEnabled } from './settings_connections.js';
import { bindSettingRows, doorSign, landed, onSettingsRead, outcomeLine, settingsReadSnapshot, settingsRow, settingsSnapshot } from './settings_controls.js';
import { installedPackage } from './settings_policy.js';
import { GITHUB_CODE_PATH, mountGitHubOrigin } from './settings_github_origin.js';
import { refreshMaintenanceCatalogs } from './settings_catalog.js';
import { installedSkills, onSkillsRead, readSkills } from './settings_extension_forms.js';
import { registerSettingsPage } from './settings_pages.js';
import { PROVIDER_SECRET_KEYS, providerIconHtml } from './settings_provider_cards.js';
import { READ_STATE, bindReadState } from './settings_read_state.js';
import { rowById } from './settings_rows.js';
import { CUSTOM_KEY_PATH, bindSecretRows, mountCustomKeyPage, savedLine, sayAway, secretRowHtml, storedKeyRow } from './settings_secrets.js';
import { skillTitle } from './skill_presentation.js';
import { statusMarkHtml } from './status_mark.js';
import { showToast } from './toast.js';
import { revealNewRow } from './ui_helpers.js';
import { setResult } from './ui_primitives.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

const API_KEYS_LEAD = 'Paid by use. A role or an agent names the key it uses.';
// A membership key draws on its plan, not on a bill by use; at the plan's usage limit a chosen Fallback goes first, else the work waits for the owner's retry.
const MEMBERSHIP_KEYS_LEAD = 'API keys are billed by use; a membership key uses your plan. At its usage limit, a Fallback you chose is tried first; with none, the work waits until you try again after the reset. A role or an agent names the key it uses.';
const KEYS_AS_LAST_READ = 'Could not be read again. This shows the keys as last read.';
const CHEVRON = doorSign();
const chipHtml = (chip) => (chip ? `<span class="ui-chip settings-chip" data-tone="${chip.tone}">${escapeHtml(chip.text)}</span>` : '');
/** Whether this surface may treat the engine as answering: it answered its own status, and the store carries no live
 *  read error behind that row. A `running` an earlier visit left, kept under a refusal, is no proof it still serves
 *  (harness_accounts.js expires a wake's error on this same pair), so the press that follows an error is the labelled
 *  start of Accounts rather than a read that silently waits for a daemon nobody confirmed. */
const engineAnswers = (store, payload) => !store.error && daemonAnswered(payload);
// The key of the home's row for this page (settings_home.js), for a key whose provider has no mark of its own.
const KEY_GLYPH = strokeIcon('<path d="m15.5 7.5 2.3 2.3a1 1 0 0 0 1.4 0l2.1-2.1a1 1 0 0 0 0-1.4L19 4"/><path d="m21 2-9.6 9.6"/><circle cx="7.5" cy="15.5" r="5.5"/>', 16);

/** A provider's mark for a head: its brand mark, else the neutral one (harness_presentation.js). */
function providerMarkHtml(harness) {
    const mark = harnessPresentation(harness);
    return `<svg width="16" height="16" viewBox="${mark.viewBox}" fill="currentColor" aria-hidden="true"><path d="${mark.path}"/></svg>`;
}

/** An account that takes turns now: switched on, with no failed sign-in check (`needsSignIn`), and not refused by
 *  Google where it runs (#793). It does not prove a sign-in: an account whose login was never verified counts too.
 *  A provider's head counts by it, a last known roster included, and so does its page's lead. */
const takesTurns = (row) => row.enabled !== false && !needsSignIn(row) && !row.location_refusal;

/**
 * A provider page's lead: what taking turns gives its accounts, promised to none out of rotation, waiting for a
 * sign-in or refused where it runs. '' where they were not read, or where a program stands alone.
 */
export function providerLead(rows, known = true, agentsOnly = false) {
    if (!known) return '';
    if (!rows.length) return 'No account yet.';
    const turns = rows.filter(takesTurns).length;
    if (agentsOnly) return fmt('Agent accounts: {turns} of {total} in rotation.', { turns, total: rows.length });
    if (turns === rows.length && turns === 1) return 'One account. Add a second one and they take turns.';
    if (turns > 1) {
        const count = turns === rows.length ? `${turns}` : `${turns} of ${rows.length}`;
        return `${count} accounts take turns, so a spent quota does not stop the work.`;
    }
    if (rows.length === 1) return 'One account, not in rotation now.';
    return `${rows.length} accounts, ${turns || 'none'} in rotation now.`;
}

/**
 * What a provider's head says in the list, from what the shared accounts store already holds (`group`: one of
 * `accountGroups`, or `{ programOnly }` for another program the engine lists): how many of its accounts take turns,
 * and, as a chip, whether any needs the owner. `asked`: the store was read at least once, or is being read; `program`:
 * what this session already read about the provider's program, of which the head says a waiting update or its
 * absence. `pending`: the owner's own press of that program that has not resolved — a local request the engine has not
 * confirmed, or an operation it accepted and has not settled — said where the newest read no longer stands as a fact
 * about that program, and in place of the absence it still stands on; with `lastKnown`, the head speaks what was read,
 * in the past tense, instead of a state that refused or shortened reading cannot support.
 * An absent program the engine can install brings the head's one `action`: `Install & connect` for a
 * provider with no account yet (Connect installs the program first), `Install` otherwise. Nothing here reads.
 */
export function providerRowFacts(group, { accountsRead = READ_OK, asked = true, program = null, missing = missingProgram(program),
    pending = null, lastKnown = false } = {}) {
    const total = group.rows.length;
    // The absence is the head's words for a provider with no account or a program alone, a fact beside accounts; where
    // the engine cannot install the program here, its own reason says why (and whether it runs here at all).
    const reason = missing && !missing.installable ? String(program?.actions?.install?.reason || '') : '';
    const absence = !missing ? '' : !missing.installable ? ['Not installed', reason].filter(Boolean).join(' · ')
        : `Not installed where Claudexor runs${missing.failed ? ' · the last install failed' : ''}`;
    // Install & connect only for a provider read without an account: an unread list may hold one a first sign-in would
    // duplicate, and a listed one signs in from its own row; the program alone is installed otherwise.
    const empty = !group.programOnly && !total && accountsRead === READ_OK;
    // The owner's own press that has not resolved is the program's state now: it stands where the newest read would
    // speak of the program, and no new install is offered over it — the head opens the same provider, where that
    // request is rejoined or retried rather than sent again.
    const press = typeof pending === 'string' ? pending : String(pending?.words || '');
    const action = !press && missing?.installable
        ? (empty ? { label: 'Install & connect', connect: true } : { label: 'Install', connect: false }) : null;
    const update = program?.updateAvailable === 'yes' ? `program update: ${maintenanceLatestLine(program)}` : '';
    const say = (words, chip = null) => ({ meta: [words, update].filter(Boolean).join(' · '), chip, action });
    const known = accountsRead === READ_OK;
    const waiting = group.rows.filter((row) => needsSignIn(row, known)).length;
    const turns = group.rows.filter(takesTurns).length;
    const familyLine = () => `${turns} of ${total} in rotation${known ? '' : ' · last known'}`;
    const signInChip = () => (waiting ? { text: `${waiting} ${waiting === 1 ? 'needs' : 'need'} sign-in`, tone: 'warn' } : null);
    // The press speaks first. A family with accounts keeps its own line and the press rides beside it; a program alone,
    // or a family without accounts, says the press itself.
    if (press) return say(total && !group.programOnly && asked ? `${familyLine()} · ${press}` : press,
        total && !group.programOnly && asked ? signInChip() : null);
    if (absence && !total) return { ...say(absence), ...(reason ? { quoted: reason } : {}) };  // the engine's own words, never translated
    // Installed here, the program is found again by its version; where that reading no longer stands, the head
    // speaks what was read, in the past tense, instead of a state that refused or shortened reading cannot support.
    if (group.programOnly) return say(maintenanceVersionLine(program, { inspectionError: lastKnown }));
    if (!asked) return say('Not checked');
    if (!total) return say(group.status.label);
    return say(`${familyLine()}${missing ? ' · program not installed' : ''}`, signInChip());
}

/**
 * What a provider's head says while the owner's own press of that program has not resolved: a local request the
 * engine has not confirmed, or an operation it accepted and has not settled. A newer press outranks any historical
 * receipt — the receipt of an earlier operation says nothing about the press now open — and a request that is on its
 * way is not proof that an installer runs. `null` where nothing of the owner's own is open.
 */
export function providerPending(row) {
    if (!row) return null;
    if (row.request) {
        const verb = String(row.request.verb || (row.entry?.selection?.path ? 'Update' : 'Install'));
        return { words: row.busy ? `${verb} requested` : `${verb} request unconfirmed` };
    }
    const operation = row.operation || row.entry?.operation;
    if (!maintenanceOperationPending(operation)) return null;
    return { words: maintenanceOperationLine(operation, { missing: !row.entry?.selection?.path }) };
}

/** The share of an account's window that is left (0 to 1), by the runtime's own bar: fresh readings of exactly this
 *  account, the window used most, a model's own cap left out. null when no reading says. */
export function quotaLeft(payload, row) {
    let used = null;
    for (const snap of payload?.quota || []) {
        const subject = snap?.subject || {};
        if (String(subject.harness || '') !== String(row.harness) || String(subject.subject_id || '') !== String(row.profile_id)
            || String(snap?.freshness || '') !== 'fresh') continue;
        for (const constraint of snap.constraints || []) {
            if (!quotaWindowCoversText(constraint)) continue; // an image-only counter is no text reading
            if (!quotaWindowIsGeneral(constraint)) continue;
            const ratio = constraint.used_ratio;
            if (typeof ratio === 'number' && Number.isFinite(ratio) && (used === null || ratio > used)) used = ratio;
        }
    }
    return used === null ? null : Math.max(0, Math.min(1, 1 - used));
}

/**
 * A provider's accounts at a glance: one bar each, as tall as the quota it has left, and the line under them. `state`:
 * `ok` (in rotation; `left` null when its window was not read), `spent`, `away` (Google refuses it where it runs,
 * #793), `need` (sign-in), `off` (out of rotation). In the picture's order: the ones that take turns by what they have
 * left, then spent, then the ones that wait.
 */
export function quotaBars(rows, payload, { accountsRead = READ_OK, quotaRead = READ_OK, limitsReadOf = () => quotaRead } = {}) {
    const known = accountsRead === READ_OK;
    const rank = { ok: 0, spent: 1, away: 2, need: 3, off: 4 };
    const bars = rows.map((row) => {
        const limitsRead = limitsReadOf(row);  // this account's own: its last refresh may have failed alone
        const spent = quotaSummary(payload?.quota || [], row.harness, row.profile_id,
            { quotaRead: limitsRead, absences: payload?.quota_absences, availabilityScope: payload?.availability_scope }).exhausted;
        const state = needsSignIn(row, known) ? 'need' : row.enabled === false ? 'off' : row.location_refusal ? 'away' : spent ? 'spent' : 'ok';
        return { state, left: state === 'ok' && limitsRead === READ_OK ? quotaLeft(payload, row) : null };
    }).sort((a, b) => rank[a.state] - rank[b.state] || (b.left ?? -1) - (a.left ?? -1));
    const count = (state) => bars.filter((bar) => bar.state === state).length;
    const words = [`${count('ok') + count('spent')} in rotation`, count('spent') ? `${count('spent')} spent` : '',
        count('away') ? `${count('away')} unavailable in this location` : '',
        count('need') ? `${count('need')} ${count('need') === 1 ? 'needs' : 'need'} sign-in` : '', count('off') ? `${count('off')} out of rotation` : ''];
    return { bars, words: words.filter(Boolean).join(' · ') };
}

/** The lead mark of an account's row: the owner's dot while it needs sign-in, else what is left of its window as a
 *  ring (an empty one when no reading says or the last read of the limits failed, as the row says it, or rotation does
 *  not take it: switched off, or refused by Google where it runs, #793; what was read of its window stays under its
 *  More). */
export function accountMarkHtml({ row, badge }, payload, quotaRead = READ_OK) {
    if (row.enabled !== false && badge.tone === 'error') return statusMarkHtml('', { shape: 'dot', hue: 'owner' });
    const left = row.enabled === false || row.location_refusal || quotaRead !== READ_OK ? null : quotaLeft(payload, row);
    const around = 2 * Math.PI * 9;
    const arc = (share, name) => `<circle class="${name}" cx="12" cy="12" r="9" stroke-dasharray="${(share * around).toFixed(2)} ${around.toFixed(2)}" transform="rotate(-90 12 12)"/>`;
    return `<svg class="settings-gauge" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" aria-hidden="true">`
        + `${arc(1, 'settings-gauge-rail')}${left ? arc(Math.max(0.04, left), 'settings-gauge-lit') : ''}</svg>`;
}

/* ---- The list ------------------------------------------------------------------------------------------------------ */

let list = null;  // the mounted list: a key's page says there what it added or removed
// A head's press, held only while the page it opens is mounted (that page does it once); nothing outlives the opening,
// so no later visit or repaint installs or signs in again.
let pressed = null;

function providerHeadHtml(group, facts) {
    // The press names its program for a reader who meets the button alone; its page does the work (familyAction).
    const act = facts.action ? `<button type="button" class="btn btn-default btn-sm" data-program-install="${escapeHtml(group.harness)}"${facts.action.connect ? ' data-connect' : ''}
            aria-label="${escapeHtml(fmt(`${facts.action.label} {name}`, { name: group.label }))}">${escapeHtml(facts.action.label)}</button>` : '';
    return `<div class="ui-row settings-head" data-row-key="${escapeHtml(group.harness)}" data-entry-id="${escapeHtml(group.harness)}" data-open-path="accounts/${encodeURIComponent(group.harness)}">
        <span class="settings-head-glyph" aria-hidden="true">${providerMarkHtml(group.harness)}</span>
        <button type="button" class="settings-head-open ui-hit-area" data-entry-open>
            <span class="ui-row-title">${escapeHtml(group.label)}${chipHtml(facts.chip)}</span>
            <span class="ui-row-meta">${quotedHtml(facts.meta, facts.quoted)}</span>
        </button>
        <div class="ui-row-actions">${act}${CHEVRON}</div>
    </div>`;
}

// A key with a switch says where its press leads right after its title; a fixed key keeps its sign at the end.
function keyHeadHtml(head) {
    const use = head.fixed ? '' : `<label class="ui-switch"><input type="checkbox" role="switch" data-entry-switch aria-label="${escapeHtml(fmt('Use {name}', { name: head.title }))}">`
        + '<span class="ui-switch-track" aria-hidden="true"><span class="ui-switch-thumb"></span></span></label>';
    return `<div class="ui-row settings-head" data-row-key="${escapeHtml(head.id)}" data-entry-id="${escapeHtml(head.id)}" data-open-path="${escapeHtml(head.path)}" data-edit-revision="${escapeHtml(head.revision || '')}">
        <span class="settings-head-glyph" aria-hidden="true">${providerIconHtml(head.card) || KEY_GLYPH}</span>
        <button type="button" class="settings-head-open ui-hit-area" data-entry-open>
            <span class="ui-row-title" data-i18n-skip><span>${use ? doorNameHtml(head.title) : escapeHtml(head.title)}</span>${chipHtml(head.chip)}</span>
            <span class="ui-row-meta">${escapeHtml(head.meta)}</span>
        </button>
        <div class="ui-row-actions">${use || CHEVRON}</div>
    </div>`;
}

// A switch shows the press while its write is out. Patch the control, not the markup that holds its focus.
function paintKeySwitch(input, checked, busy) {
    if (input.hasAttribute('checked') !== checked) input.toggleAttribute('checked', checked);
    if (input.checked !== checked) input.checked = checked;
    if (input.disabled !== busy) input.disabled = busy;
    if (input.getAttribute('aria-checked') !== String(checked)) input.setAttribute('aria-checked', String(checked));
    if (busy) input.setAttribute('aria-busy', 'true'); else if (input.hasAttribute('aria-busy')) input.removeAttribute('aria-busy');
}

const doorHtml = (card) => `<button type="button" class="ui-row settings-row" data-kind="door" data-open-path="${card.path || keyPath(card.kind)}"${card.hint ? '' : ' data-no-meta'}>
        <span class="ui-row-title">${escapeHtml(card.title)}</span><span class="ui-row-meta"><span>${escapeHtml(card.hint || '')}</span></span>
        <span class="ui-row-actions">${CHEVRON}</span></button>`;

/**
 * The other stored keys of a settings document, as row descriptors in the page's order: the GitHub token and its
 * repository, the keys installed skills asked for (each once, under who asked), then the owner's own keys. A provider's
 * key is never listed here: it has its own head above. Neither is a list a skill asked for (MCP servers, connections):
 * it is no key, and its own page edits it.
 */
export function otherKeyRows(settings = {}, skills = []) {
    const base = new Set(['GITHUB_TOKEN', ...PROVIDER_SECRET_KEYS]);
    const askers = new Map();
    for (const skill of Array.isArray(skills) ? skills : []) {
        for (const raw of skill?.grants?.requested_keys || []) {
            const key = String(raw || '').trim();
            if (key && !base.has(key) && !(settings?.[key] instanceof Object)) askers.set(key, [...(askers.get(key) || []), String(skillTitle(skill) || '')]);
        }
    }
    const asked = [...askers.keys()].sort((a, b) => a.localeCompare(b))
        .map((key) => [key, askers.get(key).filter(Boolean).join(', ')])
        .map(([key, names]) => storedKeyRow(key, names ? fmt('Asked by {names}', { names }) : 'Asked by a skill', true));
    const own = (Array.isArray(settings?._meta?.custom_secret_keys) ? settings._meta.custom_secret_keys : [])
        .filter((key) => !askers.has(key) && !base.has(key)).map((key) => storedKeyRow(key, 'Your own key'));
    return [rowById('GITHUB_TOKEN'), rowById('GITHUB_REPO'), ...asked, ...own];
}

// What a key's page did stands over the rows it changed: a warning with its Details is long, and in the card's head it
// took Add key off the title's line. Empty, a card's note takes no line.
const resultHtml = (hook) => `<div class="ui-result settings-card-note" ${hook} role="status" aria-live="polite"></div>`;

function mountList(container, { ctx = {} }) {
    const store = claudexorStatus;
    container.innerHTML = `<section class="ui-card settings-card">
            <h3 class="settings-card-title">Subscriptions</h3>
            <p class="settings-card-lead">One subscription or one key is enough to work. Several accounts of one kind take turns, so a spent quota does not stop the work.</p>
            <div class="settings-rows" data-provider-rows></div>
            <p class="settings-card-note harness-model-program" data-programs-unknown hidden></p>
            <p class="settings-card-note accounts-engine"><span class="ui-status" data-accounts-engine></span>
                <button type="button" class="btn btn-ghost btn-sm" data-accounts-check hidden>Check</button></p>
        </section>
        <section class="ui-card settings-card" data-setting-row="OUROBOROS_CONNECTIONS">
            <div class="settings-card-head"><h3 class="settings-card-title" data-model-keys-title>API keys</h3>
                <button type="button" class="btn btn-default btn-sm" data-open-path="accounts/key/new">Add key</button></div>
            <p class="settings-card-lead" data-model-keys-lead>Paid by use. A role or an agent names the key it uses.</p>
            ${resultHtml('data-entry-result')}
            ${READ_STATE}<div class="settings-rows" data-key-rows></div>
            <details class="ui-disclosure" data-settings-fold hidden><summary>More providers</summary><div class="settings-rows" data-more-rows></div></details>
        </section>
        <section class="ui-card settings-card">
            <div class="settings-card-head"><h3 class="settings-card-title">Other keys</h3>
                <button type="button" class="btn btn-default btn-sm" data-open-path="${CUSTOM_KEY_PATH}">Add key</button></div>
            <p class="settings-card-lead">Tokens Ouroboros and its skills use to reach your services.</p>
            ${resultHtml('data-other-result')}
            ${READ_STATE}<div class="settings-rows" data-other-rows></div>
        </section>`;
    const find = (selector) => container.querySelector(selector);
    const [providersEl, keysEl, moreEl, otherEl, fold] = ['[data-provider-rows]', '[data-key-rows]', '[data-more-rows]', '[data-other-rows]', '[data-settings-fold]'].map(find);
    const switching = new Map();   // a key whose switch is in flight → the value pressed
    let settings = settingsSnapshot();
    let keyless = false;
    const otherRows = new Map();  // each row keeps its field, caret and result while the skills list arrives
    let reveal = '';
    let gone = false;
    const lifetime = new AbortController();
    // Each head keeps its nodes by its provider or key (kept_rows.js), so a read, a program the inventory adds or a
    // neighbour's new words never take the head a reader is on or pressing (#3345). A control drawn anew in its own
    // head (an Install that became Install & connect) takes the focus back, without scrolling to it; one no longer
    // drawn takes nothing: a read never moves the reader into the navigation or the first row.
    const putHeads = (htmls) => {
        const active = (container.ownerDocument || globalThis.document)?.activeElement;
        const row = active && providersEl.contains(active) ? active.closest?.('[data-entry-id]') : null;
        const held = row && active.hasAttribute?.('data-program-install') ? '[data-program-install]'
            : row && active.hasAttribute?.('data-entry-open') ? '[data-entry-open]' : '';
        patchMarkupRows(providersEl, htmls);
        if (held && !providersEl.contains(active)) restoreFocusWithoutReveal([...providersEl.children]
            .find((node) => node.dataset.entryId === row.dataset.entryId)?.querySelector(held));
    };
    // The engine's programs, as any surface of this session last read them; this list asks once when shown and never
    // polls (a page that installs one reads it and says so here). An absence is said only from a read that answered
    // since this list was shown and that no later read refused (`currentMissing`): an earlier row is no current fact.
    const programs = createHarnessMaintenanceController({ store, onChange: () => paintProviders(), visible: () => false,
        onSettled: refreshMaintenanceCatalogs });  // an install left running on a provider's page settles here: catalogs read again
    let programsRead = false, programsTried = false, programsFailed = false;
    // A refusal of the engine's inventory — the whole read's, or one program row still live — stands in the shared
    // controller and outlives this list's own last answer: a cached success never hides why a program is missing, and
    // the refusal's own words keep beside them the press that reads the programs again. A row the newest answered list
    // left out is no live row, so the refusal an older read left on it says nothing about this list now.
    const standingInventoryError = () => {
        const whole = programs.inventoryError();
        if (whole) return whole;
        for (const harness of programs.harnesses) {
            const row = programs.view(harness);
            if (row.listed === false) continue;
            const error = row.inspectionError;
            if (error) return error;
        }
        return '';
    };
    // What this section repeats of that refusal. The engine's typed observation that a reported executable is gone is
    // explained once, below, on the engine's own line; its raw sentence beside that would be the same fact twice.
    const sectionReason = (error) => {
        const words = maintenanceProblemText(programs.inspectionProblem);
        return error && !(words && String(error).includes(words)) ? error : '';
    };
    const recovers = () => !store.error && enginePhase(store.snapshot) === 'recovers';
    const missingOf = (harness) => (programsRead && !recovers() ? currentMissing(programs.view(harness)) : null);
    // A refused inventory says nothing about the engine's own readiness, and the row an older visit left may
    // promise a daemon that has since stopped. One passive status read — a plain GET that never starts it —
    // makes the words below current; the list keeps its own read either way, and only the owner's own press asks
    // for a fresh one — an answered cache proves nothing current (U106).
    const readPrograms = ({ fresh = false, last = false } = {}) => programs.refresh({ fresh }).then((inventory) => {
        if (gone) return;
        programsRead = Boolean(inventory); programsTried = true; programsFailed = !inventory;
        if (programs.takeOwed() && !last) awaited = true;
        paintProviders();
        if (!programsFailed) return;
        asking += 1;
        void store.refresh({ afterCurrent: true }).catch(() => {}).then(() => { asking -= 1; if (!gone && !readAwaited()) paintProviders(); });
    });
    // What an engine that still starts refused (a start, the list of programs) is read once more, by the first status that
    // says it serves and while this list is on screen. A refusal of that read (`last`) asks for no other. A status begun
    // before the refusal says nothing of it: while one asked after it is on its way (`asking`), the read waits.
    const onScreen = () => ctx.onScreen?.('accounts') ?? true;
    const waits = () => ['recovers', 'silent'].includes(enginePhase(store.snapshot));
    let awaited = waits(), asking = 0;
    function readAwaited() {
        if (waits()) awaited = true;
        if (!awaited || asking || store.error || enginePhase(store.snapshot) !== 'serves' || !onScreen()) return false;
        awaited = false;
        void readPrograms({ fresh: true, last: true });
        return true;
    }
    // The programs are listed by the owner's press: an engine this client sees answering, with no live read error on
    // the store behind it, is only read again, fresh, and wakes nothing; one it cannot prove answers is started first,
    // as Accounts' wake does, with the same fresh read behind it. Either way one press is one fresh read.
    let finding = false, waking = false, findError = '';
    async function findPrograms() {
        if (finding) return;
        finding = true; findError = '';
        waking = !engineAnswers(store, store.snapshot || {});
        paintProviders();
        if (waking) {
            const woke = await store.wake();
            if (gone) return;
            waking = false;
            if (!woke?.ok) {
                if (woke?.recovering) awaited = true;
                else findError = fmt('Could not start the agent daemon: {error}', { error: woke?.error || { own: 'request failed' } });
                finding = false;
                if (!readAwaited()) paintProviders();
                return;
            }
        }
        await readPrograms({ fresh: true });
        if (gone) return;
        finding = false; waking = false; paintProviders();
    }

    function paintProviders(view = { reads: store.reads, snapshot: store.snapshot }) {
        const payload = view.snapshot || store.snapshot || {};
        const accountsRead = store.facet(FACET_ACCOUNTS);
        const asked = Boolean(store.everSettled || store.loading);
        const groups = accountGroups(payload, { accountsRead, catalogKnown: store.catalogKnown, accountsUnsupported: Boolean(store.accountsUnsupported) });
        // Every other program the engine lists follows the providers, in its order: one it lacks with its press, one
        // installed (here or elsewhere) with its version, so a program installed from this list stays on it.
        for (const harness of programs.harnesses) {
            if (groups.some((group) => group.harness === harness)) continue;
            const row = programs.view(harness);
            const standing = programsRead && !row.inspectionError && !row.inventoryError && row.listed !== false;
            // An owner's press that has not resolved keeps its head whatever the newest read did: the head is the route
            // back to the row that rejoins or keeps going with the same request. Its words are the press itself, and no
            // new Install is offered over it.
            const pending = providerPending(row);
            if (!standing && !pending) continue;
            groups.push({ harness, lastKnown: !standing,
                label: familyLabel(harness, payload, { catalogKnown: store.catalogKnown }), rows: [], programOnly: true });
        }
        putHeads(groups.map((group) => providerHeadHtml(group, providerRowFacts(group, { accountsRead, asked,
            program: knownProgram(group.harness), missing: missingOf(group.harness),
            pending: providerPending(programs.view(group.harness)),
            lastKnown: Boolean(group.lastKnown) }))));
        const unknown = find('[data-programs-unknown]');
        // A refused inventory stands though this list's own last answer was a cached success: the refusal's words and
        // the press that reads the programs again stay, so a cache never hides why a program is missing.
        const refused = standingInventoryError();
        unknown.hidden = (!programsTried || programsRead) && !refused && !recovers();
        // An engine this client's own current read sees serving (`daemonAnswered`) keeps its refusal's own words and
        // the press that only reads the programs again; a retained 'running' row behind a request that died promises
        // nothing, so the press that says it starts the daemon stands wherever the store does not answer that it serves.
        writeHtml(unknown, unknown.hidden ? '' : programsUnknownHtml({ recovering: recovers(),
            starts: engineAnswers(store, payload) ? 'reads the programs again' : wakeWords(payload),
            busy: waking, error: findError, reason: sectionReason(refused),
            // While a press that starts nothing is reading the programs, say what it is doing instead of a start.
        }) + (finding && !waking ? '<span role="status">Checking programs…</span>' : ''));
        // The engine in one line, as the store last heard it; a store nobody read says so, and Check reads it once.
        // The engine's typed missing-executable observation is explained here, once, and not repeated above.
        const line = asked ? serviceBannerLine(store, { programProblem: programs.inspectionProblem })
            : { tone: 'muted', text: 'Accounts were not checked yet.' };
        const engine = find('[data-accounts-engine]');
        if (engine.textContent !== line.text) engine.textContent = line.text;
        engine.dataset.tone = line.tone === 'error' ? 'danger' : line.tone;
        // The programs' own refusal keeps the list's one read: Check reads the engine and the programs again, fresh,
        // and it never hides while the programs are unread or refused — a cached success is no proof they are current —
        // but during a recovery, which refuses both reads and which this list follows by itself.
        find('[data-accounts-check]').hidden = (accountsRead === READ_OK && !programsFailed && !refused) || Boolean(store.loading) || recovers();
    }

    function paintKeys() {
        if (!settings) return;
        const counts = modelKeyCounts(settings);
        // A card that offers paid providers beside membership keys never calls itself the membership keys alone.
        writeText(find('[data-model-keys-title]'), counts?.membership ? 'API and membership keys' : 'API keys');
        writeText(find('[data-model-keys-lead]'), counts?.membership ? MEMBERSHIP_KEYS_LEAD : API_KEYS_LEAD);
        const { keys, more } = keyHeads(settings);
        patchMarkupRows(keysEl, keys.length ? keys.map(keyHeadHtml) : ['<p class="settings-card-note">No API key yet.</p>']);
        keys.forEach(({ id, enabled }, i) => {
            const input = keysEl.children[i].querySelector('[data-entry-switch]');
            if (input) paintKeySwitch(input, switching.get(id) ?? enabled, switching.has(id));
        });
        patchMarkupRows(moreEl, more.map(doorHtml));
        fold.hidden = !more.length;
        if (!keys.length && !keyless) fold.open = true;  // offered once; the owner may put it away
        keyless = !keys.length;
        const added = reveal && [...keysEl.querySelectorAll('[data-entry-id]')].find((node) => node.dataset.entryId === reveal);
        if (added) {
            reveal = '';
            // A read may bring it late: the caret comes from where the way back left it (nowhere, this page, the control
            // that opened the key's page) or from a Retry, never from what the owner has gone on to, here or beside.
            const active = container.ownerDocument?.activeElement;
            if (!active || active.contains(container) || (container.contains(active)
                && (active.closest('[data-models-reading]') || active.matches('[data-open-path], [data-entry-open]')))) {
                revealNewRow(added, added.querySelector('[data-entry-open]'));
            }
        }
    }

    function paintOther() {
        if (!settings) return;
        const before = [...otherEl.children].map((node) => otherRows.get(node.firstElementChild.dataset.settingRow));
        // Each listed key, and the rows that stay right after it: a key that left the list while something typed for it
        // stands in its field keeps its row, in its place, until the owner saves or discards that.
        const places = new Map(otherKeyRows(settings, installedSkills()).map((row) => [row.id, [row]]));
        let place = places.values().next().value;
        for (const { row, secrets } of before) {
            if (places.has(row.id)) place = places.get(row.id);
            else if (secrets.unsaved()) place.push({ ...row, meta: '', asked: false });
        }
        const next = [...places.values()].flat(), keep = new Set(next.map((row) => row.id));
        const focused = before.findIndex(({ node }) => node.contains(container.ownerDocument.activeElement));
        for (const [id, mounted] of otherRows) {
            if (keep.has(id)) continue;
            mounted.handle.dispose();
            mounted.secrets.dispose();
            mounted.node.remove();
            otherRows.delete(id);
        }
        next.forEach((row) => {
            let mounted = otherRows.get(row.id);
            if (!mounted) {
                const node = otherEl.ownerDocument.createElement('div');
                node.className = 'settings-rows';
                node.innerHTML = row.control.kind === 'secret' ? secretRowHtml(row)
                    : settingsRow(row, { doorValue: () => '<span class="settings-row-value" data-code-copy></span>' });
                otherEl.append(node);
                mounted = { node, row, handle: bindSettingRows(node, { rows: [row], ask: ctx.ask, over: (id) => mounted.secrets.over(id), onTyped }),
                    secrets: bindSecretRows(node, { rowOf: () => row, ask: ctx.ask, dropped: () => paintOther(), onTyped }) };
                otherRows.set(row.id, mounted);
            } else {
                Object.assign(mounted.row, row);
                mounted.handle.paint();
            }
            mounted.secrets.paint(settings);
        });
        // The others move around the row in focus: a field taken out of the page loses the caret and writes half a key.
        patchRows(otherEl, next, { key: ({ id }) => id, make: ({ id }) => otherRows.get(id).node });
        // The saved choice; which address Git uses now is read on the copy's own page.
        const packaged = installedPackage(settings), repo = packaged ? '' : String(settings.GITHUB_REPO || '');
        const copy = otherEl.querySelector('[data-code-copy]'), said = repo || (packaged ? 'Needs a source checkout' : 'Not chosen');
        if (copy && copy.dataset.codeCopy !== said) {
            copy.dataset.codeCopy = said;
            copy.toggleAttribute('data-i18n-authored', Boolean(repo));
            copy.textContent = said;
        }
        if (focused >= 0 && !keep.has(before[focused].row.id)) {
            const neighbour = [...before.slice(focused + 1), ...before.slice(0, focused).reverse()]
                .find(({ row }) => keep.has(row.id));
            const control = neighbour?.node.querySelector('[data-secret-open]:not([hidden]), [data-setting-control], [data-setting-door]')
                || find(`[data-open-path="${CUSTOM_KEY_PATH}"]`);
            revealNewRow(neighbour?.node, control);
        }
    }
    // A key that was not saved keeps its text and says why in its row; to the owner who has left the page a notice says it.
    const onTyped = (row, outcome) => {
        if (['refused', 'unknown'].includes(outcome.state)) sayAway(ctx, 'accounts', row.verbatim ? row.name : { own: row.name }, outcomeLine(row, outcome));
    };
    const paintStored = () => { paintKeys(); paintOther(); };

    async function read() {
        const before = settingsReadSnapshot();
        const document = await Promise.resolve().then(() => ctx.readSettings()).catch(() => null);
        if (gone) return;
        paintProviders();
        if (settingsReadSnapshot() !== before) return;  // accepted, it has painted the keys already (`onSettingsRead`)
        settings = settingsSnapshot() || document || settings;  // landed switch state can paint, but only a GET issues a new edit revision
        paintStored();
    }

    async function switchKey(input) {
        const { entryId: id, editRevision: revision } = input.closest('[data-entry-id]').dataset;
        const [kind, name = ''] = id.split('@');
        const doc = container.ownerDocument || globalThis.document, held = doc?.activeElement === input;
        const checked = input.checked;
        switching.set(id, checked);
        paintKeySwitch(input, checked, true);
        const outcome = await setKeyEnabled({ kind, name }, checked, {
            ask: ctx.ask, revision, recovery: { current: () => !gone && onScreen(), signal: lifetime.signal },
        });
        switching.delete(id);
        if (gone) return;
        const keys = apiConnections(settings || {});
        setResult(find('[data-entry-result]'), landed(outcome) ? referencesLine(outcome, keys) : editorLine(outcome, 'Saved', keys));
        await read();
        // The switch shows what is stored again, whatever the write answered: one the read left as it was drawn is
        // turned back from a refused press, and the caret the press held stays on its switch while that stands.
        const now = [...keysEl.children].find((node) => node.dataset?.entryId === id)?.querySelector('[data-entry-switch]');
        if (!gone && now && held && [input, doc.body, null].includes(doc.activeElement ?? null)) restoreFocusWithoutReveal(now);
    }

    // A page opens with the button it is opened by, where Back returns the focus: WebKit does not focus a pressed button.
    const onClick = (event) => {
        const hit = (selector) => event.target?.closest?.(selector);
        const copy = hit('[data-setting-row="GITHUB_REPO"]');
        if (copy) { ctx.openSettings?.(GITHUB_CODE_PATH, { opener: copy }); return; }
        if (hit('[data-accounts-check]')) { void store.refresh(); void readPrograms({ fresh: true }); paintProviders(); return; }
        if (hit('[data-program-action="find"]')) { void findPrograms(); return; }
        const install = hit('[data-program-install]');
        if (install && container.contains(install)) {
            const harness = install.dataset.programInstall;
            pressed = { harness, action: install.hasAttribute('data-connect') ? 'connect' : 'install' };
            ctx.openSettings?.(`accounts/${encodeURIComponent(harness)}`, { opener: install });
            if (pressed) familyAction(harness, pressed.action);  // the page stood open: shown again, not mounted anew
            pressed = null;
            return;
        }
        if (hit('.ui-switch')) return;
        const door = hit('[data-open-path]');
        // A head opens from anywhere on it, but only its title is a button.
        if (door && container.contains(door)) ctx.openSettings?.(door.dataset.openPath, { opener: door.querySelector('[data-entry-open]') || door });
    };
    const onChange = (event) => { if (event.target?.matches?.('[data-entry-switch]')) void switchKey(event.target); };
    // The engine line says that this page follows a start by itself: the list on screen keeps the status poll that long.
    const followsStart = () => waits() && onScreen();
    const onShown = (event) => {
        if (event.detail?.path !== 'accounts') return;
        if (followsStart()) void store.refresh();  // a list returned to arms that poll again
        void readSkills().catch(() => {});  // who asks for a key: that read holds up no key
        void read();
        if (!readAwaited()) void readPrograms();
    };
    // One of the keys here was written (a row of this page, a key's page): the document is read again, and a stored
    // key whose own write landed puts its field away. New key's write is not the text its row may still hold.
    const onSaved = (event) => {
        const { source, page, row } = event.detail || {}, own = page === 'accounts';
        if (source !== 'settings-row' || !(own || page === CUSTOM_KEY_PATH)) return;
        otherRows.get(row)?.secrets.close(row, own);
        ctx.releaseAside?.('accounts');  // left while that write was out: nothing keeps the page now
        if (!gone) void read();
    };
    const onPage = (event) => { if (event.detail?.page !== 'settings') otherRows.forEach(({ handle }) => handle.leave()); };
    const offStore = store.subscribe((view) => { readAwaited(); paintProviders(view); }, { visible: followsStart });
    const stopFollowing = onSettingsRead((doc) => { settings = doc; paintStored(); });
    const stopAskers = onSkillsRead(paintOther);  // any surface's read of the skills says who asks for a key
    // A failed read is always said here: over nothing it is why the groups are empty, over rows that they are older.
    const offReading = bindReadState(container, 'accounts', read, () => false, () => true, KEYS_AS_LAST_READ);
    const win = globalThis.window;
    container.addEventListener('click', onClick);
    container.addEventListener('change', onChange);
    win?.addEventListener?.('ouro:settings-page-shown', onShown);
    win?.addEventListener?.('ouro:settings-updated', onSaved);
    win?.addEventListener?.('ouro:page-shown', onPage);
    // From what this session already read; the settings are read when the list is shown, as the shell says it is.
    paintProviders();
    paintStored();
    const mine = list = {
        // What a key's page did, said where it stands (or stood): the head just added takes the caret.
        say(note, { added = '', other = false, warning = '', details = '' } = {}) {
            reveal = added;
            setResult(find(other ? '[data-other-result]' : '[data-entry-result]'), savedLine(note, warning, details));
        },
    };
    // Left while something stands typed in a key's field, the page is kept as it stands (section_levels.js): the row asks
    // about that text, its write is still out, or it was refused.
    const unsaved = () => [...otherRows.values()].some(({ secrets }) => secrets.unsaved());
    return { unsaved, unmount() {
        gone = true;
        lifetime.abort();
        if (list === mine) list = null;
        offStore();
        stopFollowing();
        stopAskers();
        offReading();
        programs.dispose();
        otherRows.forEach(({ handle, secrets }) => { handle.dispose(); secrets.dispose(); });
        container.removeEventListener('click', onClick);
        container.removeEventListener('change', onChange);
        win?.removeEventListener?.('ouro:settings-page-shown', onShown);
        win?.removeEventListener?.('ouro:settings-updated', onSaved);
        win?.removeEventListener?.('ouro:page-shown', onPage);
    } };
}

/* ---- A provider's page ------------------------------------------------------------------------------------------- */

let providerMounts = 0;  // one provider's page is mounted at a time: a page let go late leaves its successor alone

function mountProvider(container, { path, ctx }) {
    const store = claudexorStatus;
    const harness = decodeURIComponent(String(path).split('/')[1] || '');
    container.innerHTML = `<p class="settings-page-lead" data-provider-lead></p>
        <div class="accounts-service">${renderAgentsServiceBanner()}
            <div class="settings-toolbar"><button type="button" class="btn btn-default btn-sm" id="btn-harness-refresh">Refresh</button>
                <button type="button" class="btn btn-default btn-sm" id="btn-claudexor-restart" hidden>${RESTART_LABEL}</button></div></div>
        ${harness === CLAUDE_SOURCE_ID ? '<section class="ui-card settings-card" data-claude-model-source></section>' : ''}
        <section class="ui-card settings-card" data-provider-quota hidden>
            <p class="settings-card-note">Quota left, one bar for each account</p>
            <div class="accounts-bars" aria-hidden="true" data-provider-bars></div>
            <p class="settings-card-note" data-provider-turns></p>
        </section>
        <div id="harness-accounts-error" class="settings-inline-status" data-tone="error" hidden></div>
        <div id="harness-model-marks-note" class="settings-inline-status" data-tone="muted" hidden></div>
        <div id="harness-accounts-groups" class="agent-family-list"></div>
        <div id="harness-login-card"></div>`;
    const find = (selector) => container.querySelector(selector);
    let bars = '';
    const paintOverview = (payload, { accountsUnsupported, ...reads }) => {
        const rows = accountsUnsupported ? [] : accountRows(payload).filter((row) => row.harness === harness);
        // A program installed alone (no account family) has no account to speak of here.
        const known = reads.accountsRead === READ_OK && accountGroups(payload, { accountsUnsupported }).some((group) => group.harness === harness);
        const lead = providerLead(rows, known, harness === CLAUDE_SOURCE_ID);
        writeText(find('[data-provider-lead]'), lead);
        // The glance is for many accounts, over windows that were really read.
        const glance = known && reads.quotaRead === READ_OK && rows.length > 3 ? quotaBars(rows, payload, reads) : null;
        find('[data-provider-quota]').hidden = !glance;
        if (!glance) return;
        const html = glance.bars.map((bar) => `<i class="accounts-bar" data-state="${bar.state}"><b style="--accounts-bar-left:${bar.state === 'ok' && bar.left !== null ? Math.max(6, Math.round(bar.left * 100)) : 0}%"></b></i>`).join('');
        if (bars !== html) find('[data-provider-bars]').innerHTML = bars = html;
        writeText(find('[data-provider-turns]'), glance.words);
    };
    const mine = providerMounts += 1;
    void initHarnessAccounts({ family: harness, path, paintOverview, onScreen: () => ctx.onScreen?.(path) ?? true,
        mark: (facts) => accountMarkHtml(facts, store.snapshot || {}, facts.limitsRead) });
    if (pressed?.harness === harness && familyAction(harness, pressed.action)) pressed = null;
    // Claude Code's page also holds whether the engine offers it as a model source (claude_model_source.js).
    const source = find('[data-claude-model-source]');
    const sourceCard = source ? mountClaudeModelSource(source, { ctx, store }) : null;
    // Refresh asks the engine for its sources again too, whether or not its version changed.
    const refresh = find('#btn-harness-refresh');
    const readSources = () => void sourceCard?.readSources();
    if (sourceCard) refresh?.addEventListener('click', readSources);
    return { unmount() {
        refresh?.removeEventListener('click', readSources);
        sourceCard?.dispose();
        if (mine === providerMounts) destroyHarnessAccounts();
    } };
}

/* ---- The family ---------------------------------------------------------------------------------------------------- */

/** A key's page tells the list what it did and returns there. */
const backToList = (ctx, other = false) => (note, added = '', warning = '', details = '') => {
    ctx.openSettings?.('accounts');
    list?.say(note, { added, other, warning, details });
};

function mount(container, { path, row, ctx = {} }) {
    if (path === 'accounts') return mountList(container, { ctx, row });
    if (path === GITHUB_CODE_PATH) return mountGitHubOrigin(container, ctx);
    // Saved after the owner went elsewhere, a key moves nobody: the list says it where it stands. With no list left, only
    // a notice can still say what was wrong with that save.
    if (path === CUSTOM_KEY_PATH) return mountCustomKeyPage(container, { ctx, left: (note, warning, details) => {
        if (ctx.onScreen?.(path) !== false) backToList(ctx, true)(note, '', warning, details);
        else if (list) list.say(note, { other: true, warning, details });
        else if (warning) showToast(savedLine(note, warning).text, 'warn', { translate: false });
    } });
    if (path.startsWith('accounts/key/') || path === 'accounts/key') {
        const key = parseKeyPath(path);
        if (key) {
            const title = () => { if (key.name) ctx.setLiteralTitle?.(keyTitle(path)); };  // the owner's own label, never translated
            title();
            const handle = mountKeyPage(container, { path, ctx, left: backToList(ctx) });
            return handle.ready.then(() => { title(); return handle; });  // titled again once the read names its key
        }
        container.innerHTML = '<p class="settings-page-lead">No provider has this name.</p>';
        return null;
    }
    return mountProvider(container, { path, ctx });
}

function title(path) {
    if (path === 'accounts') return 'Accounts and keys';
    if (path === GITHUB_CODE_PATH) return 'GitHub code copy';
    if (path === CUSTOM_KEY_PATH) return 'New key';
    if (path.startsWith('accounts/key')) return keyTitle(path);
    return familyLabel(decodeURIComponent(path.split('/')[1] || ''), claudexorStatus.snapshot, { catalogKnown: claudexorStatus.catalogKnown });
}

registerSettingsPage('accounts', { title, mount, revealRow: revealAccountResources });
