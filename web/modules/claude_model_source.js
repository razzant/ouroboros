/** Settings › Accounts and keys › Claude Code: Claude Code as a Main model source (Claudexor #859).
 *
 * One row writes the owner's choice (OUROBOROS_CLAUDE_MODEL_SOURCE, settings_rows.js; the server's
 * claudexor_model_source.py gives it to the engine Ouroboros starts). Under it one line says what the engine offers
 * now, read apart from the choice: the engine's own model sources (`/api/model-catalog?view=sources`) beside the start
 * fact of the engine this Ouroboros started (`daemon.claude_model_source`). A saved choice the running engine does not
 * have yet says so, points at Restart Claudexor on this page and says which model requests that restart cuts off. The
 * start fact alone tells it, so a list not read yet hides no owed Restart, and the Main model's page in Models says the
 * same step in the same words (claudeMainStep). A restart, a new start fact, the end of an engine's recovery or a status
 * that did not read ends the former answer: it is read again, and until it lands the line says so instead of repeating
 * it. The row keeps its result and Undo after that start; only its "applies when Ouroboros next starts Claudexor" goes.
 * The line also says when the Main model's saved route goes to this source, so a switch turned off does not strand it
 * unsaid. The words are the facts read, never a guess: a status or a list not read, an engine recovering, silent, not
 * running or not managed here is said as such; of a recovery the card says only what the switch waits for, as the
 * page's status line says the recovery itself, and the step in Models, which has no such line, names it. Before
 * Claudexor is set up the sources read answers an empty list without asking any engine (gateway/models.py), so an
 * empty list counts as "does not offer" only from an engine the status names running.
 */
import { fetchJson } from './api_client.js';
import { interruptedRequestsSentence } from './claudexor_restart.js';
import { claudexorStatus, enginePhase } from './claudexor_status_store.js';
import { sourcePresentation } from './harness_presentation.js';
import { parseModelSource } from './route_editor_primitives.js';
import { createScopedModelCatalog, engineCatalogKey, refreshModelCatalog } from './settings_catalog.js';
import { bindSettingRows, paintWithRow, readSettings, settingReadbackUnknown, settingsRow, settingsSnapshot, truthy } from './settings_controls.js';
import { rowById } from './settings_rows.js';
import { setResult } from './ui_primitives.js';

export const CLAUDE_SOURCE_KEY = 'OUROBOROS_CLAUDE_MODEL_SOURCE';
export const CLAUDE_SOURCE_ID = 'claude';
const SOURCE_VIEW = 'view=sources';
export const SOURCES_QUERY = `/api/model-catalog?${SOURCE_VIEW}`;

const PAGE = 'accounts/claude';
// Where a reader in Models finds the switch and its Restart; on this page they stand above the line.
const FROM_MODELS = 'in Settings › Accounts and keys › Claude Code';
// The Main model is the role in Models, not the Main chat: a chat may have its own model (chat_model_routes.js).
const MOVE_MAIN = 'The Main model uses Claude Code: choose another source for it in Models';

/** Whether the engine's sources answer lists Claude Code: true, false, or null when it was not read. */
export function sourceOffered(answer) {
    if (!answer || !Array.isArray(answer.model_sources)) return null;
    if (['not_read', 'stale', 'transport', 'failed'].includes(answer.read_state)) return null;
    const offered = answer.model_sources.some((row) => row?.id === CLAUDE_SOURCE_ID);
    if (typeof answer.model_sources_complete === 'boolean') return answer.model_sources_complete ? offered : null;
    return offered ? true : answer.read_state === 'partial' || (answer.errors || []).length ? null : false;
}

/** The saved choice, or undefined while it is unread or a lost write left it unknown. */
const savedChoice = (settings) => (settingReadbackUnknown(CLAUDE_SOURCE_KEY) ? undefined : settings?.[CLAUDE_SOURCE_KEY]);

/** Whether Main's saved route goes to Claude Code on this computer's Claudexor (a local Main does not). */
export function mainUsesClaude(settings) {
    return Boolean(settings) && !truthy(settings.USE_LOCAL_MAIN)
        && parseModelSource(settings.OUROBOROS_MODEL).source === `subscription:${CLAUDE_SOURCE_ID}`;
}

/**
 * The line under the row: `{ tone, text, details }`, or null when there is nothing beyond the row to say (Off, and
 * the engine does not offer it). `desired`: the saved choice (undefined while unread); `daemon`: the status store's
 * engine facts (null while unread); `statusError`: why the last status read failed ('' when it did not: a snapshot
 * held past a failure is not the engine now); `answer`: the sources read (null: none of this engine's yet;
 * `{ error }`: the read failed); `reading`: a sources read is out; `fromEnv`: the server names the choice as an
 * operator's launch variable's, nothing saved here (`_meta.from_environment`); `mainUses`: Main's saved route goes to
 * this source (mainUsesClaude).
 */
export function claudeSourceLine({ desired, daemon = null, statusError = '', answer = null, reading = false,
    fromEnv = false, mainUses = false } = {}) {
    if (desired === undefined) return null;  // the row itself says Reading…
    const said = engineLine({ desired, daemon, statusError, answer, reading, mainUses });
    if (!fromEnv) return said;
    // The variable that set it is a detail; the owner reads that nothing is saved here yet.
    const origin = `${desired ? 'On' : 'Off'} from the launch environment until saved here.`;
    const variable = `Set by ${CLAUDE_SOURCE_KEY}.`;
    return said ? { ...said, text: `${origin} ${said.text}`, details: [variable, said.details].filter(Boolean).join(' ') }
        : { tone: 'muted', text: origin, details: variable };
}

/**
 * The same step beside the Main model in Models: `{ tone, text }` while the saved choice is On and the engine does not
 * offer Claude Code, else null. `sources`: the editor's own sources read, null until one landed. Raw causes stay on the
 * Claude Code page, where the step sends the reader.
 */
export function claudeMainStep({ settings, daemon = null, statusError = '', sources = null } = {}) {
    const offered = sourceOffered(sources);
    if (offered || !truthy(savedChoice(settings))) return null;
    const said = engineLine({ desired: true, daemon, statusError, answer: offered === null ? null : sources, place: FROM_MODELS });
    return said && { tone: said.tone, text: `Claude Code is turned on. ${said.text}` };
}

/** What the engine's facts say of the choice. `place`: where the Claude Code page is, for a reader who is not on it. */
function engineLine({ desired, daemon, statusError, answer, reading = false, mainUses = false, place = '' }) {
    if (statusError) {
        return { tone: 'warn', text: 'Could not read Claudexor’s status. Claude Code availability is unknown.',
            details: statusError };
    }
    // Until the sources answer lands there is no claim about what the engine offers.
    const offered = answer && !answer.error ? sourceOffered(answer) : null;
    const state = String(daemon?.state || '');
    const fact = daemon?.claude_model_source;
    const readError = answer?.error || (answer?.errors || []).map((row) => row?.error).filter(Boolean).join('; ');
    if (daemon?.ownership_problem) {
        const now = !answer ? '' : offered === true ? ' It offers Claude Code now.'
            : offered === false ? ' It does not offer Claude Code.' : ' What it offers could not be read.';
        const move = mainUses && offered === false ? ` ${MOVE_MAIN}.` : '';
        return { tone: 'warn', text: `Ouroboros does not manage this Claudexor, so ${place ? 'that choice' : 'this switch'} `
            + `does not change it.${now}${move}`, details: daemon.ownership_problem };
    }
    if (!state) return null;  // the engine's status is not read yet: nothing is guessed
    if (state === 'not_provisioned') {
        return desired ? { tone: 'muted', text: 'Claudexor has not started yet: it starts with this choice when you add '
            + `a Claude Code account ${place || 'here'}.` } : null;
    }
    const above = place || 'above', phase = enginePhase({ daemon }), lastError = daemon.last_error || '';
    if (phase === 'stopped') {
        return desired ? { tone: 'muted', text: 'Claudexor is not running. To start it with this choice, use Restart '
            + `Claudexor ${above}.`, details: lastError }
            : mainUses ? { tone: 'warn', text: `Claudexor is not running. ${MOVE_MAIN}.`, details: lastError } : null;
    }
    // The start this choice still waits for. The start fact tells it before any list is read; without that fact only a
    // running engine's list does.
    const without = !desired || offered || fact?.given === true ? ''
        : fact?.refused ? 'Claudexor started without Claude Code because this setting could not be read then.'
            : fact?.given === false ? 'The running Claudexor was started without it.'
                : offered === false && state === 'running' ? 'The running Claudexor does not offer it yet.' : '';
    if (phase === 'recovers') {
        if (without) {
            // Beside each sentence of the status line: a restart applies the choice whenever it comes, and none is needed now.
            return { tone: 'warn', text: `${without} Restart Claudexor ${above} to apply this choice; that can wait until it has recovered.` };
        }
        // The switch itself says how its write ended. Models has no status line, so its step names the recovery.
        return { tone: 'muted', text: place ? 'Claudexor is still recovering after its start. What it offers is read here once it is ready.'
            : 'What Claudexor offers is read here once it is ready.' };
    }
    // A restart also cuts off the engine's model requests, counted by the status (`daemon.admission`).
    const cut = place ? '' : interruptedRequestsSentence(daemon.admission?.active?.model, daemon.admission?.queued?.model);
    const apply = [`Restart Claudexor ${above} to apply it.`, cut].filter(Boolean).join(' ');
    if (phase === 'silent') {  // before any Restart advice: nobody can count now what a restart would end
        return desired || mainUses ? { tone: 'muted', text: 'Claudexor is not answering. Its model sources are read here once it does.',
            details: lastError } : null;
    }
    if (without) return { tone: 'warn', text: `${without} ${apply}` };
    if (!answer) {
        // Other clients can use the running engine's source even with this switch Off and Main elsewhere.
        return reading && (state === 'running' || desired || mainUses)
            ? { tone: 'muted', text: 'Reading which model sources Claudexor offers…' } : null;
    }
    if (state !== 'running' || offered === null) {
        const again = state === 'running' ? ' Refresh to read them again.' : '';
        return { tone: 'warn', text: `Could not read which model sources Claudexor offers.${again}`,
            details: readError || lastError };
    }
    if (desired && offered && mainUses) return { tone: 'ok', text: 'Claudexor offers Claude Code, and the Main model uses it.' };
    if (desired && offered) {
        // The entry's words in the Models source list, which takes the engine's own label for its source.
        const entry = `${sourcePresentation(CLAUDE_SOURCE_ID, answer.model_sources).label} (model)`;
        return { tone: 'ok', text: `Claudexor offers Claude Code models now: in Models, set the Main model’s source to “${entry}”.` };
    }
    if (!desired && offered) {
        const still = 'The running Claudexor still offers Claude Code until it starts again.';
        return { tone: 'warn', text: mainUses
            ? [still, `${MOVE_MAIN}, then restart Claudexor above.`, cut].filter(Boolean).join(' ')
            : `${still} ${apply}` };
    }
    if (!desired) {
        return mainUses ? { tone: 'warn', text: 'The Main model still uses Claude Code, which this Claudexor does not offer. '
            + 'Choose another source for it in Models.' } : null;
    }
    return { tone: 'warn', text: 'Claudexor was started with Claude Code on but lists no Claude Code models. '
        + `Check its version ${above}.` };
}

// Safety follows Light, which follows Main (model_slots.ROLE_FOLLOWS).
const ROLES_NOTE = 'Chats and roles without a model of their own use Claude Code when the Main model does: Light, Vision and consciousness follow it, and Safety follows Light.';

/** The card for the Claude Code page. `ctx.openSettings(path, { opener })` opens Models. */
export function mountClaudeModelSource(section, { ctx = {}, store = claudexorStatus, fetchImpl = fetchJson,
    refreshCatalog = refreshModelCatalog } = {}) {
    // A next start is owed only while the running engine's start differs from the saved choice (read at each paint, so a
    // choice moved back owes nothing). An engine Ouroboros did not start, a start not read, or a snapshot held past a
    // failed status read keeps the words.
    const base = rowById(CLAUDE_SOURCE_KEY);
    const row = { ...base, launchOrigin: true, get effectWords() {
        const given = store.error ? undefined : store.snapshot?.daemon?.claude_model_source?.given;
        return given === truthy(settingsSnapshot()?.[CLAUDE_SOURCE_KEY]) ? { next_task_engine: '' } : base.effectWords;
    } };
    section.innerHTML = `<div class="settings-rows">${settingsRow(row)}</div>
        <p class="ui-status settings-card-note" data-claude-source-line hidden></p>
        <p class="settings-card-note" data-claude-source-roles>${ROLES_NOTE}
            <button type="button" class="consciousness-inline-link ui-hit-area" data-claude-source-models>Open Models</button></p>`;
    const line = section.querySelector('[data-claude-source-line]');
    let answer = null, reading = false, disposed = false;
    let signature = engineCatalogKey(store);
    const paint = () => {
        if (disposed) return;
        const settings = settingsSnapshot();
        const stored = savedChoice(settings);
        const fromEnv = (settings?._meta?.from_environment || []).includes(CLAUDE_SOURCE_KEY);
        const said = claudeSourceLine({ desired: stored === undefined ? undefined : truthy(stored),
            daemon: store.snapshot ? store.snapshot.daemon || {} : null, statusError: store.error || '',
            answer: reading && sourceOffered(answer) === null ? null : answer, reading,
            fromEnv, mainUses: mainUsesClaude(settings) });
        line.hidden = !said;
        setResult(line, said ? { text: said.text, tone: said.tone, details: said.details || '' } : {});
    };
    const scoped = createScopedModelCatalog({ fetchCatalog: fetchImpl, onUpdate(_query, _merged, data) {
        const previous = answer;
        answer = data;
        reading = false;
        paint();
        // A same-engine manual read can still learn that its offers changed. Engine changes themselves are
        // handled by the window-wide watcher, whether or not this card is present.
        if (previous && sourceOffered(data) !== sourceOffered(previous)) void refreshCatalog();
    } });
    const readSources = () => {
        if (disposed || store.error || ctx.onScreen?.(PAGE) === false || !store.snapshot?.daemon?.state) return;
        if (enginePhase(store.snapshot) === 'recovers') return;  // it lists nothing yet; its end is a new key below
        if (!reading) {
            reading = true;
            paint();
        }
        return scoped.read(SOURCE_VIEW, { force: true, joinPending: true });
    };
    // Coming back to this page reads the sources again, so a failed or old answer does not stay.
    const onShown = (event) => {
        if (event?.detail?.path !== PAGE) return;
        bound.paint();  // a level kept aside was not painted while away
        if (settingReadbackUnknown(CLAUDE_SOURCE_KEY)) void readSettings({ join: true }).catch(() => {});
        void readSources();
    };
    // As on the other Settings pages, a result the owner saw ends when Settings is left.
    const onPage = (event) => { if (event?.detail?.page !== 'settings') bound.leave(); };
    const bound = bindSettingRows(section, { ask: ctx.ask, rows: [row] });
    const stopReads = paintWithRow(CLAUDE_SOURCE_KEY, paint);  // a read that lands or fails, and the row's own save
    const stopStatus = store.subscribe(() => {
        const next = engineCatalogKey(store);
        if (next !== signature) {
            signature = next;
            scoped.invalidate(SOURCE_VIEW);
            answer = null;
            reading = false;
            void readSources();
        }
        bound.paint();  // the row's words follow the start fact
        paint();
    });
    if (settingsSnapshot() == null || settingReadbackUnknown(CLAUDE_SOURCE_KEY)) void readSettings({ join: true }).catch(() => {});
    void readSources();
    const onClick = (event) => {
        const models = event.target?.closest?.('[data-claude-source-models]');
        if (models) ctx.openSettings?.('models', { opener: models });
    };
    section.addEventListener('click', onClick);
    globalThis.window?.addEventListener?.('ouro:settings-page-shown', onShown);
    globalThis.window?.addEventListener?.('ouro:page-shown', onPage);
    paint();
    return {
        paint,
        readSources,
        dispose() {
            disposed = true;
            section.removeEventListener('click', onClick);
            globalThis.window?.removeEventListener?.('ouro:settings-page-shown', onShown);
            globalThis.window?.removeEventListener?.('ouro:page-shown', onPage);
            stopStatus();
            scoped.dispose();
            stopReads?.();
            bound?.dispose?.();
        },
    };
}
