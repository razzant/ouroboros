/** Add engine's install card (Settings › Claudexor engines › Add engine), drawn from Claudexor's own CLI answers
 * (`claudexor remote preflight|install --json`, through POST /api/engine-connections/{name}/preflight and /install):
 * what its preflight read (address, machine, system user, what it would install), the one explicit Install press for
 * an empty server, "installed, not running", and an install that did not finish said only as far as Claudexor knows
 * it, with a read-only Check again. Pure rendering; mountEnginePage (settings_engine_connections.js) owns the page. */
import { fmt, tx } from './i18n.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

/** A computer's name or a folder inside a sentence that also holds a command: shown as written, never translated. */
const own = (words) => `<span data-i18n-authored>${escapeHtml(words)}</span>`;

/** The default data home in remote_engines.DEFAULT_ENGINE_HOME, not the install folder. */
const DEFAULT_ENGINE_HOME = '~/.claudexor/v3';
/** The installed release's foreground daemon in a delegated systemd user service. */
export const ENGINE_START_COMMAND = 'systemd-run --user --unit=claudexor --collect -p Delegate=yes ~/.claudexor/remote/current/bin/claudexord';

function namesStart(preflight, engineHome = '') {
    const home = String(engineHome ?? '').trim();
    return String(preflight?.server?.target || '').startsWith('linux-') && (!home || home === DEFAULT_ENGINE_HOME);
}

const CHECK_FIRST = 'Then press Check and wait for “Can keep a deadline” before you sign in there as that user, and Check again after.';
const KEEP_FIRST = 'For the engine to keep running after the last SSH session closes, the server must allow this user’s services to run after logout. Start it again after a server restart.';
const START_MORE = '<details class="ui-disclosure"><summary>On logout and restart</summary><p class="settings-card-note">It needs '
    + 'a working systemd user manager with a delegated cgroup v2 for that user; if the server refuses it, ask its administrator. '
    + 'It assumes the standard Claudexor environment, with no CLAUDEXOR_CONFIG_DIR; with a custom one, start it the way that '
    + 'setup does. The server setting for keeping this user’s services running after logout is called linger. Ouroboros does not change it.</p></details>';

/** The caller has made the label markup (`own`); the custom data home remains display text only. */
function startHtml(preflight, label, engineHome) {
    const target = String(preflight?.server?.target || '');
    if (namesStart(preflight, engineHome)) return `Start it there as that user: <code>${escapeHtml(ENGINE_START_COMMAND)}</code>. ${KEEP_FIRST} ${CHECK_FIRST}`;
    if (target.startsWith('linux-')) return `Start the engine Ouroboros reads there (${own(String(engineHome).trim())}) the way its own setup does, as that user, in a service with Delegate=yes. ${CHECK_FIRST}`;
    if (target.startsWith('darwin-')) return `Remote sessions need a Linux server in this version, so no start is named for ${label}.`;
    return `Ouroboros could not tell which system ${label} runs; remote sessions need a Linux server, so no start is named.`;
}

/** The facts Claudexor's own preflight read there, as rows: where it logs in, which machine and system user, and
 *  (for an empty server) exactly what it would install. `beforePress` adds the SSH host keys the install is bound to,
 *  by type and fingerprint (never a raw key): shown where the owner confirms, not again on every later screen. */
export function installFacts(preflight, beforePress = false) {
    const server = preflight?.server || {};
    const install = preflight?.install || {};
    const runtime = preflight?.runtime || {};
    const build = (sha) => (sha ? ` (build ${String(sha).slice(0, 12)})` : '');
    const keys = beforePress && Array.isArray(server.hostKeys)
        ? server.hostKeys.map((key) => `${key?.type || ''} ${key?.fingerprint || ''}`.trim()).filter(Boolean) : [];
    const rows = [
        ['Address', preflight?.destination || ''],
        ['Machine', [server.hostname, server.target].filter(Boolean).join(' · ')],
        [keys.length > 1 ? 'Host keys' : 'Host key', keys.join(' · ')],
        ['System user', server.user ? `${server.user}${server.uid !== undefined ? ` (uid ${server.uid})` : ''}${server.home ? ` · home ${server.home}` : ''}` : ''],
    ];
    if (preflight?.state === 'empty') {
        rows.push(['Installs', install.version ? fmt('Claudexor {version}, signed release', { version: `${install.version}${build(install.buildSha)}` }) : 'Claudexor']);
        rows.push(['Into', fmt('{folder}, as that user, without administrator rights (no sudo)', { folder: install.root || { own: 'its own folder' } })]);
    } else if (preflight?.state === 'installed') {
        rows.push(['Installed', runtime.version ? fmt('Claudexor {version}', { version: `${runtime.version}${build(runtime.buildSha)}` }) : 'Claudexor']);
    }
    return rows.filter(([, value]) => value).map(([title, value]) => ({ title, value }));
}

const THEIR_WORDS = new Set(['Address', 'Machine', 'Host key', 'Host keys', 'System user']);  // names and keys, never translated
const factsHtml = (rows) => rows.map((row) => `<div class="ui-row settings-row" data-kind="custom" data-install-fact>
        <p class="ui-row-title">${escapeHtml(row.title)}</p><div class="ui-row-meta"${THEIR_WORDS.has(row.title) ? ' data-i18n-authored' : ''}>${escapeHtml(row.value)}</div></div>`).join('');

/** What an install that did not finish leaves known, from Claudexor's own answer only (`code`, `context.activated`:
 *  true or false only where Claudexor proved it): a title and the sentences, never more than it said. A lost answer
 *  is no proof that nothing happened. Every case offers the same read-only next step, Check again. */
export function installOutcomeWords(answer, label) {
    const context = answer?.context || {};
    const said = String(answer?.message || '').trim();
    const unknown = answer?.code === 'install_outcome_unknown';
    const lines = [];
    let title = 'The install did not finish';
    if (unknown) {
        title = 'Outcome unknown';
        lines.push(fmt(context.activated === true
            ? 'Claudexor says this install activated its runtime on {name}; the read-only check after that did not confirm it.'
            : 'Whether the install changed {name} is unknown.', { name: label }));
    } else if (answer?.code === 'preflight_changed') {
        title = 'The server changed';
        lines.push(fmt('{name} no longer matches the check you were shown.', { name: label }));
    }
    if (context.activated === false) lines.push(tx('Claudexor says it was not activated.'));
    if (said) lines.push(said);
    if (unknown) lines.push(tx('Only a read that finds exactly the runtime this install was activating, on the same server and account, counts as this install.'));
    lines.push(tx('Check again reads the server without changing it; nothing is installed again unless you press Install again.'));
    return { title, lines };
}

/** What a read after an install whose outcome was unknown shows of it (`read_back`, by Claudexor's own proof: exactly
 *  that install's server, keys and account and its runtime, pointer included). The same version, address or signed
 *  release is never counted as that install, and a read that did not complete says it confirmed nothing. */
function readBackWords(preflight) {
    if (preflight?.read_back === 'completed') return 'This read shows exactly the runtime the last install was activating, on the same server and account: that install completed.';
    if (preflight?.read_back === 'unread') return 'The last install\'s outcome is still unknown: this read did not complete, so nothing confirms it.';
    return 'The last install\'s outcome stays unknown: this read does not show exactly the runtime that install was activating.';
}

/** The read-back note where no Install is offered (a read that did not complete, a blocked server), with Check again. */
const earlierNote = (preflight) => (preflight?.after_unknown ? `<p class="settings-card-note" data-tone="warn" data-install-unknown>${readBackWords(preflight)}</p>
        <div class="ui-action-row"><button type="button" class="btn btn-default" data-engine-preflight>Check again</button></div>` : '');

/** No engine answered there: what Claudexor's own preflight read (`installFacts`) and, only for an empty server, the
 *  one explicit press. Installed but not running, blocked and unread each say so without an Install button (after
 *  an install whose outcome was unknown, with what this read shows of it and a read-only Check again). `last` is the
 *  install answer that did not finish: its known facts and a read-only Check again replace the button. */
export function installHtml(preflight, label, last = null, engineHome = '') {
    if (last && last.ok === false) {
        const { title, lines } = installOutcomeWords(last, label);
        const facts = installFacts(preflight);
        return `<h3 class="settings-card-title">${escapeHtml(title)}</h3>
        <p class="settings-card-lead" data-install-outcome data-tone="warn">${escapeHtml(lines.reduce((text, line) => fmt('{text} {line}', { text, line })))}</p>
        ${facts.length ? `<div class="settings-rows">${factsHtml(facts)}</div>` : ''}
        <div class="ui-action-row"><button type="button" class="btn btn-default" data-engine-preflight>Check again</button>
            <span class="ui-result" data-install-result role="status" aria-live="polite"></span></div>`;
    }
    if (!preflight) return '';
    if (preflight.ok === false) {
        const why = preflight.message || preflight.code;
        return `<h3 class="settings-card-title">The install check did not answer</h3><p class="settings-card-lead"${why ? ' data-i18n-authored' : ''}>${
            escapeHtml(why || 'Claudexor could not check an install there.')}</p>${earlierNote(preflight)}`;
    }
    const facts = installFacts(preflight, preflight.state === 'empty');
    const rows = facts.length ? `<div class="settings-rows">${factsHtml(facts)}</div>` : '';
    if (preflight.state === 'blocked') {
        const why = preflight.problem?.message || preflight.problem?.code;
        return `<h3 class="settings-card-title">Claudexor cannot be installed there</h3><p class="settings-card-lead"${why ? ' data-i18n-authored' : ''}>${
            escapeHtml(why || 'Claudexor named no reason.')}</p>${rows}${earlierNote(preflight)}`;
    }
    if (preflight.state === 'installed') {
        const earlier = preflight.after_unknown ? ` ${tx(readBackWords(preflight))}` : '';
        if (preflight.engine !== 'not_running') {
            // Installed is known; whether its engine runs is not, until an ordinary Check reads it. Nothing installs again.
            const why = preflight.why ? ` ${fmt('The last read did not tell: {reason}.', { reason: preflight.why })}` : '';
            return `<h3 class="settings-card-title">Installed</h3>
        <p class="settings-card-lead" data-install-installed>${escapeHtml(fmt('Claudexor is installed on {name}. Whether its engine runs there is not known yet.{why} Check reads it; nothing is installed again.{earlier}',
        { name: label, why, earlier }))}</p>${rows}
        <div class="ui-action-row"><button type="button" class="btn btn-default" data-engine-recheck>Check</button></div>`;
        }
        return `<h3 class="settings-card-title">Installed, not running</h3>
        <p class="settings-card-lead" data-install-installed>Claudexor is installed on ${own(label)}. Check found no running engine at the selected home for this SSH user. ${startHtml(preflight, own(label), engineHome)} Nothing is installed again.${earlier}</p>${rows}${namesStart(preflight, engineHome) ? START_MORE : ''}
        <div class="ui-action-row"><button type="button" class="btn btn-default" data-engine-recheck>Check</button></div>`;
    }
    if (preflight.state !== 'empty') return '';
    if (!preflight.digest || !preflight.server?.hostname || !preflight.server?.hostKeys?.length || !preflight.server?.user
        || !preflight.install?.version) {
        // The press confirms where (the machine and the host keys the install is bound to), as whom and what: an
        // answer without them offers nothing to press.
        return `<h3 class="settings-card-title">No Claudexor there yet</h3><p class="settings-card-lead">Claudexor's check did not name the machine, its host keys, the system user and the version it would install, so there is nothing to confirm. Check again.</p>${rows}`;
    }
    const unknown = preflight.after_unknown
        ? `<p class="settings-card-note" data-tone="warn" data-install-unknown>The last install's outcome was not known${preflight.after_activated
            ? ', after Claudexor had said it was activated' : ''}. Nothing is installed there now; install again only if you want to.</p>` : '';
    return `<h3 class="settings-card-title">No Claudexor there yet</h3>
        <p class="settings-card-lead" data-install-facts>Claudexor installs its signed runtime there as that user, without sudo, and starts no engine. Ouroboros then checks whether an engine answers there; signing in to a subscription there and allowing this computer to send it context are separate steps after that.</p>
        ${rows}${unknown}
        <div class="ui-action-row"><button type="button" class="btn btn-primary" data-engine-install>Install Claudexor</button>
            <span class="ui-result" data-install-result role="status" aria-live="polite"></span></div>`;
}
