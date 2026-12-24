import { apiClient } from './api_client.js';
import { fmt, tx } from './i18n.js';
import { errorWords, escapeHtmlAttr as escapeHtml, setInlineStatus, setResult } from './ui_primitives.js';
import { shellBridgeApi } from './ui_helpers.js';
import { approveWithPasskey, bindPasskeyBlocks, managedKeysHtml, passkeysApi, passkeysHtml } from './settings_win_hosting_passkeys.js';

/* Host computer › Connections from your other computers (Windows only). One card reads the host's readiness
   (`/api/windows-hosting/status`) and lists only what is still missing or unreadable; with nothing left it says so in
   one line above the hosting switch. Set up asks once in a dialog (what it changes, the network to mark, a key to
   paste), then the host runs one elevated step that Windows shows as Windows PowerShell; the card follows that
   operation until it ends and words its outcome. Copy commands gives the same steps for an administrator PowerShell
   window. Notes are muted, states the owner can change warn, failures danger (docs/DESIGN.md). The card is read again
   whenever the page is shown and lets go of everything on pagehide. Every change (the switch, Set up, Undo, a key added
   or removed, a passkey added) is approved first. In the desktop app on this PC its own dialog shows the host's words
   for exactly that change (a preview, `/api/windows-hosting/preview`) and answers over its private channel; in a
   browser on another device the same words are shown and a passkey the owner added approves them, unless the change
   needs Windows administrator rights (settings_win_hosting_passkeys.js). Reading the card and Copy commands need no
   approval. */

const POLL_MS = 2000;
const APPROVAL_POLL_MS = 150;
const APPROVAL_READS = 40;
const APPROVING = 'Approve this change in the Ouroboros dialog on this computer…';
const OLDER_APP = 'This Ouroboros app window is older than the running version and cannot approve this change. Update the app, then try again; nothing was changed.';
const NOT_APPROVED = 'Not approved, so nothing was changed.';
const LOST_APPROVAL = 'The approval did not reach Ouroboros, so nothing was changed. Try again.';
const MAX_MISSED_READS = 30;
const READY_SUMMARY = 'This computer accepts connections from your other Ouroboros.';
const PENDING_SUMMARY = 'Before your other computers can connect to this one:';
const TOGGLE_NOTE = 'When on, Ouroboros starts when you sign in to Windows and keeps running after its window closes. Turning it off leaves both as they are, and computers already linked keep connecting until you remove them in Circles.';
const MANUAL = 'Still yours to do: bring your other computer’s key here once (Set up has a field for it); at the first connection, confirm on that computer that the fingerprint below matches; after Windows restarts, sign in, since Ouroboros has no system service and runs only while you are signed in.';
const ADOPTED = 'Password login on this SSH server stays as it was; Copy commands includes the lines that turn it off.';
const FOREIGN = 'This SSH server was set up outside Ouroboros, which leaves its service, firewall rule and settings as they are.';
const LEFT_AS_IS = 'Ouroboros leaves this SSH server as it is; Copy commands has the lines to change it yourself.';
const WHERE = 'in a window titled Windows PowerShell (not Ouroboros). If no window appears, look for a flashing shield on the taskbar.';
const KEY_HINT = 'ssh-ed25519 AAAA… (one line, for example from ~/.ssh/id_ed25519.pub on that computer)';
const STAYS_INSTALLED = 'The OpenSSH Server it installed stays installed, stopped and turned off; to remove it, open Windows Settings → System → Optional features.';
const DROPPED = 'The label after the key was left out: it held characters other than plain ASCII.';
const STEP_NAMES = { cli: 'the ouroboros command', starts_at_sign_in: 'start at sign-in', keeps_running: 'keep running', hosting: 'the saved switch', door: 'listening for linked computers' };

// Each item: its title, then per code [what is so, what Set up or the switch does about it]; '' covers other codes.
const NO_KEY = ['No other computer’s key may sign in yet.', 'Paste one in Set up.'];
const BY_SWITCH = 'Turning on the switch below changes that.';
const ITEMS = {
    server_installed: ['OpenSSH Server', { not_installed: ['Not installed.', 'Set up installs the one that comes with Windows.'],
        service_absent: ['Its program is here, but its Windows service is missing.', 'Set up installs it again.'], '': ['Could not read whether it is installed.'] }],
    server_ownership: ['SSH server settings', { '': ['Only an administrator can read how this SSH server is configured, so Ouroboros leaves it as it is.'] }],
    service_running_auto: ['SSH server service', { not_installed: ['Not running yet.', 'Set up starts it and makes it start with Windows.'],
        not_running: ['Not running.', 'Set up starts it and makes it start with Windows.'],
        not_automatic: ['Running, but it does not start with Windows.', 'Set up changes that.'], '': ['Could not read whether it runs.'] }],
    firewall_rule: ['Windows Firewall', { rule_absent: ['No rule lets other computers reach the SSH server.', 'Set up adds one for home and work networks.'],
        rule_disabled: ['The SSH server’s rule is turned off.', 'Set up turns it on for home and work networks.'],
        rule_not_tcp22: ['The SSH server’s rule does not let TCP port 22 in.', 'Set up corrects it.'],
        open_on_public: ['The SSH server’s rule is open on public networks too.', 'Set up keeps it to home and work networks.'],
        private_closed: ['The SSH server’s rule is closed on home and work networks.', 'Set up opens it there.'], '': ['Could not read the SSH server’s firewall rule.'] }],
    network_category: ['Network', { public_network: ['Windows treats {networks} as a public network, where the firewall rule Set up adds does not let SSH in.',
        'Set up can mark it as a home or work network.'], no_network: ['This computer is not connected to a network.'], '': ['Could not read which networks this computer is on.'] }],
    account_allowed: ['Your account', { not_in_openssh_users: ['Not in the OpenSSH Users group, which this SSH server lets sign in.', 'Set up adds it.'],
        group_not_allowed: ['This SSH server’s settings do not let your account sign in.', 'Ouroboros leaves them as they are.'],
        membership_unreadable: ['Could not read whether your account is in the OpenSSH Users group.'], account_unreadable: ['Could not read this Windows account.'],
        config_unreadable: ['Only an administrator can read this SSH server’s settings, so whether your account may sign in is not known.'],
        '': ['This SSH server’s settings use rules Ouroboros does not read; an administrator can check whether your account may sign in.'] }],
    key_authorized: ['Key from your other computer', { admin_keys_absent: NO_KEY, keys_absent: NO_KEY, no_keys: NO_KEY,
        keys_file_custody: ['Your key file can be changed by other accounts, so the SSH server ignores it.', 'Ouroboros adds no key to it: make the file owned by your account and changeable only by you, SYSTEM and Administrators, then add the key.'],
        admin_keys_unreadable: ['Only an administrator can read which keys may sign in to this administrator account.', 'Keys added through Set up show here as allowed.'],
        custom_key_file: ['The SSH server reads this account’s keys from {file}, which Set up does not write.',
            'Copy commands names it and the line to add.'],
        key_file_unknown: ['Only an administrator can read which file the SSH server reads this account’s keys from, so Set up writes no key.'],
        account_unreadable: ['Could not read this Windows account.'], '': ['Could not read your key file.'] }],
    password_login_off: ['Password login', { password_on: ['The SSH server still accepts passwords.', 'Set up turns that off.'],
        after_install: ['Set up turns off password login on the SSH server it installs.'], '': ['Only an administrator can read whether the SSH server accepts passwords.'] }],
    cli_installed: ['The ouroboros command', { not_installed: ['Not installed for your account; other computers use it to connect.', 'Turning on the switch below installs it.'],
        '': ['Could not read whether it is installed.'] }],
    starts_at_sign_in: ['Start at sign-in', { off: ['Ouroboros does not start when you sign in to Windows.', BY_SWITCH], '': ['Could not read whether Ouroboros starts when you sign in.'] }],
    keeps_running: ['Keep running', { off: ['Ouroboros stops when its window closes.', BY_SWITCH], '': ['Could not read whether Ouroboros keeps running after its window closes.'] }],
    hosting_on: ['Accepting connections', { off: ['Turned off.', 'Use the switch below.'], '': ['Could not read the saved switch.'] }],
};

const ACTIONS = {
    install_capability: ['OpenSSH Server', 'Install the SSH server that comes with Windows (from Windows Update).'],
    service: ['SSH server service', 'Start it now and whenever Windows starts.'],
    firewall: ['Windows Firewall', 'Let TCP port 22 in on home and work networks, never on public ones.'],
    network_private: ['Network', 'Mark the network you tick as a home or work network.'],
    add_585: ['Your account', 'Add it to the OpenSSH Users group, which the SSH server lets sign in.'],
    admin_key: ['Key', 'Let the key you paste sign in to every administrator account on this computer (Windows keeps one key list for all of them).'],
    user_key: ['Key', 'Add the key you paste to your account’s own key file (needs no Windows administrator rights).'],
    password_off: ['Password login', 'Turn off password login on the SSH server Ouroboros installs.'],
};

const BY_HAND = 'Copy commands has the same steps to run by hand in PowerShell opened with Run as administrator.';
const OUTCOMES = {
    uac_cancelled: () => ({ tone: 'warn', text: 'The Windows approval was cancelled, so its steps did not run.' }),
    policy_blocked: () => ({ tone: 'danger', copy: true, text: `Windows does not allow the approval prompt on this computer. ${BY_HAND} Or ask its administrator.` }),
    elevation_failed: (op) => ({ tone: 'danger', copy: true, text: `Windows could not show the approval prompt: error ${op.error_code || 'unknown'}. ${BY_HAND}` }),
    capability_install_failed: () => ({ tone: 'danger', copy: true, text: 'Windows could not install the OpenSSH Server. It comes from Windows Update; '
        + `a computer whose updates come from WSUS may not offer it. ${BY_HAND}` }),
    script_tampered: () => ({ tone: 'danger', text: 'The setup files changed before Windows ran them, so nothing ran. Try again; if it repeats, something on this computer is changing Ouroboros’s files.' }),
    changed_since_check: () => ({ tone: 'warn', text: 'The SSH server or its settings changed after this card read them, so Windows changed nothing. Check the card and press Set up again.' }),
    incomplete: (op) => ({ tone: 'warn', copy: true, text: op.error ? fmt('Some steps did not finish: {error}', { error: op.error }) : 'Some steps did not finish.' }),
    undo_incomplete: (op) => ({ tone: 'warn', text: op.differences?.length ? fmt('Undo could not put everything back: {differences}', { differences: op.differences.join(', ') })
        : 'Undo could not put everything back.' }),
    unknown: () => ({ tone: 'danger', text: 'Ouroboros could not read what Windows did. The card shows what it sees now.' }),
};

const networkLabel = (entry) => {
    const name = entry?.name || entry?.alias || tx('this network');
    return entry?.name && entry?.alias && entry.alias !== entry.name ? `“${name}” (${entry.alias})` : `“${name}”`;
};

function networkNames(item) {
    const names = (item?.offer || []).map(networkLabel);
    return names.length ? names.join(', ') : tx('this network');
}

/** What the card lists: each item that is missing, unreadable or needs an administrator to read, in card order, as
 *  `{id, title, text, tone}`. A server set up outside Ouroboros keeps its service and rule: those say so instead. */
export function pendingLines(view) {
    const editable = ['ours', 'adoptable', 'absent'].includes(view?.server?.ownership);
    return (view?.items || []).filter((item) => ['missing', 'unknown', 'unknown_needs_admin'].includes(item.state))
        .map((item) => {
            const [title, codes] = ITEMS[item.id] || [item.id, {}];
            const [fact, fix] = codes[item.code] || codes[''] || ['Not ready.'];
            const own = !editable && ['service_running_auto', 'firewall_rule'].includes(item.id) ? LEFT_AS_IS : fix;
            const words = [fact, item.state === 'missing' && own ? own : ''].filter(Boolean).join(' ');
            const text = /\{(?:networks|file)\}/.test(words)  // what someone named, and a path, stand in the line as they are
                ? fmt(words, { networks: networkNames(item), file: view?.account?.key_file_value || { own: 'another file' } }) : words;
            const tone = item.state !== 'unknown' ? 'warn' : /unreadable$/.test(item.code || '') ? 'danger' : 'muted';
            return { id: item.id, title, text, tone };
        });
}

/** Whether Set up writes a pasted key for this account: only into the file the SSH server reads for it. */
const keyWritable = (view) => view?.account?.key_file === (view?.account?.is_admin_target ? 'administrators' : 'own');

/** The elevated and key steps one Set up press would take for this readiness (the host decides again on its side). */
export function plannedActions(view, { key = false, interfaces = [] } = {}) {
    const items = Object.fromEntries((view?.items || []).map((item) => [item.id, item]));
    const missing = (id) => items[id]?.state === 'missing';
    const ownership = view?.server?.ownership || '';
    const editable = ['ours', 'adoptable', 'absent'].includes(ownership);
    const own = ownership === 'absent' || (ownership === 'ours' && Boolean(view?.server?.own_install));
    const admin = Boolean(view?.account?.is_admin_target);
    return Object.entries({
        install_capability: ownership === 'absent',
        service: ownership === 'absent' || (editable && missing('service_running_auto')),
        firewall: ownership === 'absent' || (editable && missing('firewall_rule')),
        network_private: interfaces.length > 0,
        add_585: missing('account_allowed') && items.account_allowed?.code === 'not_in_openssh_users',
        admin_key: Boolean(key) && admin && keyWritable(view),
        user_key: Boolean(key) && !admin && keyWritable(view),
        password_off: own && (ownership === 'absent' || missing('password_login_off')),
    }).filter(([, wanted]) => wanted).map(([name]) => name);
}

/** The Set up dialog's words: who Windows asks and where (`notice`), what opens (`warning`), the steps as detail rows
 *  (`actions`) and what a server set up elsewhere keeps (`note`). */
export function setupDialogText(view, plan = {}) {
    const admin = Boolean(view?.account?.is_admin_target);
    const steps = plan.actions || [];
    const who = admin ? 'administrator approval' : 'an administrator’s password';
    const elevated = steps.some((name) => name !== 'user_key');
    const notice = elevated || admin ? `Windows will ask for ${who} ${WHERE}`
        : `Adding a key needs no Windows administrator rights. Marking a network as home or work asks Windows for ${who} ${WHERE}`;
    const opens = steps.includes('firewall') || steps.includes('install_capability');
    return {
        notice,
        warning: opens ? 'Port 22 opens for this whole computer, on home and work networks only.' : '',
        actions: steps.filter((name) => ACTIONS[name]).map((name) => ({ label: ACTIONS[name][0], value: ACTIONS[name][1] })),
        note: view?.server?.ownership === 'foreign' ? `${FOREIGN} Set up handles only the key, the group and the network you choose.` : '',
    };
}

/** The owner's words for a key added to this account's own key file (`{written, comment_dropped, needs_setup}`). */
export function keyAddedLine(answer = {}) {
    const text = [answer.written ? 'Key added to your own key file; it needed no Windows administrator rights.'
        : 'This key was already in your own key file, so nothing was changed.'];
    if (answer.needs_setup) text.push('The SSH server is not ready yet: Set up on the Windows computer finishes it.');
    if (answer.comment_dropped) text.push(DROPPED);
    return { tone: 'ok', text: text.join(' ') };
}

/** The owner's words for an operation (`{state, kind, outcome, error, error_code, differences}`): `{tone, text, copy}`,
 *  `copy` when Copy commands is the way on. `ownership` and `installed` are what the card knew when it was pressed. */
export function outcomeLine(op, { ownership = '', installed = false } = {}) {
    if (op?.state === 'running') return { tone: 'muted', text: 'Waiting for Windows… Approve the prompt titled Windows PowerShell.', copy: false };
    if (op?.state === 'done') {
        if (op.kind === 'undo' || op.outcome === 'undone') {
            return { tone: 'ok', copy: false, text: `Undone: what the setup changed is back as it was.${installed ? ` ${STAYS_INSTALLED}` : ''}` };
        }
        if (op.outcome === 'nothing_to_do') {
            return { tone: 'muted', copy: false, text: 'Nothing to change: everything Set up handles is already in place.' };
        }
        return { tone: 'ok', copy: false, text: ownership === 'foreign'
            ? `Done. ${FOREIGN} Only the key, the group and the network you chose were handled.` : 'Done. Windows applied every step.' };
    }
    const line = OUTCOMES[op?.outcome]?.(op || {});
    return { copy: false, ...(line || { tone: 'danger', text: op?.error ? fmt('The step did not finish: {error}', { error: op.error }) : 'The step did not finish.' }) };
}

function firstConnectHtml(first) {
    const name = `${first.user || 'your Windows account'}@${first.computer || 'this computer'}`;
    const prints = (first.fingerprints || []).map((print) => `<code data-i18n-authored>${escapeHtml(print)}</code>`);
    return `<p class="settings-card-lead">On your other computer, introduce this one by the SSH name <code data-i18n-authored>${escapeHtml(name)}</code>`
        + ' (or put this computer’s address after the @).</p>'
        + (prints.length ? `<p class="settings-card-lead">At the first connection, check that the key fingerprint it shows is ${prints.length > 1 ? 'one of ' : ''}${prints.join(' ')}.</p>`
            : '<p class="settings-card-lead">This computer’s key fingerprint is not readable yet (the SSH server makes its keys when it first starts).</p>');
}

/** The card, hidden until a read says this host can accept connections. */
export function windowsHostingCardHtml() {
    const button = (name, words, extra = '') => `<button type="button" class="btn btn-default btn-sm ui-hit-area" data-win-hosting-${name}${extra}>${words}</button>`;
    return '<section class="ui-card settings-card" data-win-hosting hidden><h3 class="settings-card-title">Connections from your other computers</h3>'
        + '<p class="settings-card-lead" data-win-hosting-summary></p><div class="settings-rows" data-win-hosting-list></div>'
        + '<div class="settings-rows"><div class="ui-row settings-row" data-kind="switch">'
        + '<p class="ui-row-title" id="win-hosting-toggle-name">Accept connections from my other computers</p>'
        + `<div class="ui-row-meta"><span class="ui-status" id="win-hosting-toggle-note" data-win-hosting-toggle-note>${escapeHtml(TOGGLE_NOTE)}</span></div>`
        + '<div class="ui-row-actions"><label class="ui-switch"><input type="checkbox" role="switch" data-win-hosting-toggle'
        + ' aria-labelledby="win-hosting-toggle-name" aria-describedby="win-hosting-toggle-note">'
        + '<span class="ui-switch-track" aria-hidden="true"><span class="ui-switch-thumb"></span></span></label></div></div></div>'
        + `<div class="ui-action-row">${button('setup', 'Set up…')}${button('copy', 'Copy commands')}${button('undo', 'Undo setup', ' hidden')}`
        + '<span class="ui-result" data-win-hosting-status role="status" aria-live="polite"></span></div>'
        + '<div class="settings-rows" data-win-hosting-keys></div><div class="settings-rows" data-win-hosting-passkeys></div>'
        + `<div data-win-hosting-first-connect hidden></div><p class="settings-card-note" data-win-hosting-manual>${escapeHtml(MANUAL)}</p></section>`;
}

// The dialog's own controls: a tick per public network offered (none ticked first), the key field, and the list of
// what Set up changes, recomputed from both as they change (Neon N8.4). Networks are named by their profile id.
function setupContent(view, picked) {
    const offer = (view.items || []).find((item) => item.id === 'network_category' && item.state === 'missing')?.offer || [];
    const admin = Boolean(view.account?.is_admin_target);
    const help = !keyWritable(view)
        ? fmt('Set up does not write it: the SSH server reads this account’s keys from {file}. Copy commands then shows the line to add there.',
            { file: view.account?.key_file_value || { own: 'a file Ouroboros could not read' } })
        : admin ? 'A key here can sign in to every administrator account on this computer, since Windows keeps one key list for all of them. Each further key needs one more Windows approval.'
            : 'It is written into your own key file, which needs no Windows administrator rights.';
    return { label: 'Set up choices', mount(container) {
        const doc = container.ownerDocument;
        const make = (tag, className, text = '') => Object.assign(doc.createElement(tag), className ? { className } : {}, text ? { textContent: text } : {});
        const changes = make('div', 'settings-rows');
        const unwritableNote = () => {
            if (keyWritable(view)) return '';
            const why = view.account?.key_file === 'custom' ? 'the SSH server reads this account’s keys from {file}'
                : 'only an administrator can read which key file the SSH server uses for this account';
            return `<p class="settings-card-note">${escapeHtml(fmt(`The key you pasted is not written by Set up: ${why}. Use Copy commands for the line to add there.`,
                { file: view.account?.key_file_value || { own: 'another file' } }))}</p>`;
        };
        const render = () => {
            const rows = setupDialogText(view, { actions: plannedActions(view, { key: Boolean(picked.key), interfaces: [...picked.interfaces] }) }).actions;
            const note = picked.key ? unwritableNote() : '';
            const empty = !keyWritable(view)
                ? (offer.length ? '<p class="settings-card-note">Nothing else is missing here. A network you tick shows here.</p>'
                    : '<p class="settings-card-note">Nothing Set up changes is missing here.</p>')
                : '<p class="settings-card-note">Nothing else is missing here. A key you paste or a network you tick shows here.</p>';
            changes.innerHTML = (rows.length ? '<p class="ui-row-title">What Set up changes</p>' + rows.map((row) => '<div class="ui-row settings-row" data-no-actions>'
                + `<p class="ui-row-title">${escapeHtml(row.label)}</p><div class="ui-row-meta"><span class="ui-status">${escapeHtml(row.value)}</span></div></div>`).join('')
                : (note ? '' : empty)) + note;
        };
        for (const entry of offer) {
            const row = make('label', 'ui-field ui-field-inline');
            const box = Object.assign(make('input', 'ui-checkbox'), { type: 'checkbox' });
            box.addEventListener('change', () => { if (box.checked) picked.interfaces.add(entry.id); else picked.interfaces.delete(entry.id); render(); });
            row.append(box, make('span', '', fmt('Mark {network} as a home or work network', { network: networkLabel(entry) })));
            container.append(row);
        }
        const field = make('label', 'ui-field');
        const area = Object.assign(make('textarea', 'ui-control ui-control-code'), { rows: 3, spellcheck: false, placeholder: KEY_HINT });
        area.addEventListener('input', () => { picked.key = area.value.trim(); render(); });
        field.append(make('span', '', 'Key from your other computer (optional)'), area, make('span', 'ui-field-help', help));
        container.append(field, changes);
        render();
    } };
}

const requestBody = (request) => ({ ...(request.key ? { key: request.key } : {}), ...(request.interfaces?.length ? { interfaces: request.interfaces } : {}) });

/** Bind the card in `page`: one status read now and whenever the Host computer page is shown; `ask` is the shared
 *  confirm dialog, `copy(text, options)` copies with a toast. Returns the disposer (pagehide also disposes). */
export function bindWindowsHosting(page, { ask = async () => false, copy = async () => false } = {}) {
    const section = page?.querySelector?.('[data-win-hosting]');
    if (!section) return () => {};
    const node = Object.fromEntries(['summary', 'list', 'toggle', 'toggle-note', 'setup', 'copy', 'undo', 'status',
        'first-connect', 'manual', 'keys', 'passkeys'].map((name) => [name, section.querySelector(`[data-win-hosting-${name}]`)]));
    const win = globalThis.window;
    const bound = [];
    let destroyed = false, busy = false, switching = false, generation = 0, view = null, timer = null;  // busy: a Setup or Undo is followed
    let request = {};  // the key and networks of the last Set up, which Copy commands repeats

    const show = (line) => setResult(node.status, { text: line?.text || '', tone: line?.tone || 'muted', details: line?.details || '',
        ends: Boolean(line?.ends), authored: Boolean(line?.authored) });
    const failed = (error) => errorWords(error, { authored: true });  // the host's own answer stays as it said it
    const paintBusy = () => { for (const name of ['setup', 'undo']) if (node[name]) node[name].disabled = busy; };
    const paint = (next) => {
        view = next;
        section.hidden = false;
        const lines = pendingLines(next);
        if (node.summary) node.summary.textContent = lines.length ? PENDING_SUMMARY : READY_SUMMARY;
        if (node.list) {
            node.list.innerHTML = lines.map((line) => `<div class="ui-row settings-row" data-no-actions data-win-hosting-item="${escapeHtml(line.id)}">`
                + `<p class="ui-row-title">${escapeHtml(line.title)}</p><div class="ui-row-meta"><span class="ui-status" data-tone="${line.tone}">`
                + `${escapeHtml(line.text)}</span></div></div>`).join('');
        }
        if (node.toggle) Object.assign(node.toggle, { checked: Boolean(next.hosting), disabled: switching });
        const door = next.door;
        const closed = next.hosting && door && !door.listening;
        setInlineStatus(node['toggle-note'], !closed ? TOGGLE_NOTE : door.error ? fmt('On, but Ouroboros is not listening for linked computers yet: {error}', { error: door.error })
            : 'On, but Ouroboros is not listening for linked computers yet.', 'warn');
        if (!closed && node['toggle-note']?.dataset) delete node['toggle-note'].dataset.tone;  // a note, not a status
        if (node.undo) node.undo.hidden = !next.receipt_present;
        if (node['first-connect']) Object.assign(node['first-connect'], { hidden: !next.first_connect, innerHTML: next.first_connect ? firstConnectHtml(next.first_connect) : '' });
        const password = (next.items || []).find((item) => item.id === 'password_login_off');
        const extra = next.server?.ownership === 'foreign' ? FOREIGN : password?.code === 'adopted_server' ? ADOPTED : '';
        if (node.manual) node.manual.textContent = extra ? `${MANUAL} ${extra}` : MANUAL;
        if (node.keys) node.keys.innerHTML = managedKeysHtml(next.managed_keys);
        paintBusy();
    };

    const sleep = (ms) => new Promise((resolve) => { timer = setTimeout(resolve, ms); });
    // Follow one operation by its id until it ends; a restart forgets it, and the card then says so.
    const follow = async (id, context) => {
        busy = true;
        paintBusy();
        try {
            for (let missed = 0; !destroyed && missed <= MAX_MISSED_READS;) {
                await sleep(POLL_MS);
                if (destroyed) return;
                const next = await apiClient.windowsHostingStatus().catch((error) => { missed += 1; show(failed(error)); return null; });
                if (destroyed || !next) continue;
                missed = 0;
                if (next.supported) paint(next);
                const op = next.operation;
                if (!op || op.id !== id) {
                    show({ tone: 'warn', text: 'Ouroboros restarted before Windows answered, so the outcome is not known. The card shows what it sees now.' });
                    return;
                }
                if (op.state === 'running') continue;
                const line = outcomeLine(op, context);
                show(context.dropped ? { ...line, text: fmt('{line} {note}', { line: { own: line.text }, note: { own: DROPPED } }) } : line);
                return;
            }
        } finally {
            busy = false;
            if (!destroyed) paintBusy();
        }
    };

    // The owner's approval of one change, as the preview's id: the desktop app's dialog on this PC, else a passkey in
    // this browser. Throws (nothing changed) when it is not given here.
    const approve = async (operation, fields) => {
        const preview = await apiClient.windowsHostingPreview({ operation, ...fields });
        const api = shellBridgeApi(win);
        if (!api) return approveWithPasskey(preview, { ask, win });
        if (typeof api.request_windows_hosting_approval !== 'function') {
            throw Object.assign(new Error(OLDER_APP), { approval: 'unavailable', lines: preview?.lines || [] });
        }
        show({ tone: 'muted', text: APPROVING });
        let result;
        try {
            result = await api.request_windows_hosting_approval(preview?.preview_id || '');
        } catch (error) {
            result = { submitted: false, error: error?.message || String(error || '') };
        }
        if (result?.cancelled) throw Object.assign(new Error(NOT_APPROVED), { approval: 'cancelled' });
        if (result?.submitted !== true) throw Object.assign(new Error(result?.error || LOST_APPROVAL), { approval: 'failed', authored: Boolean(result?.error) });
        for (let reads = 0; reads < APPROVAL_READS && !destroyed; reads += 1) {  // the host reads it from that channel
            const state = (await apiClient.windowsHostingPreviewState(preview.preview_id))?.state;
            if (state === 'approved') return preview.preview_id;
            if (state !== 'pending') break;
            await sleep(APPROVAL_POLL_MS);
        }
        throw Object.assign(new Error(LOST_APPROVAL), { approval: 'failed' });
    };
    const refusal = (error) => (error?.approval
        ? { tone: error.approval === 'failed' ? 'danger' : 'warn', text: error.message, authored: error.authored, details: (error.lines || []).join('\n') }
        : failed(error));

    const start = async (operation, fields, send, context) => {
        if (busy || destroyed) return;
        busy = true;
        paintBusy();
        try {
            const approval = await approve(operation, fields);
            if (destroyed) return;
            show(outcomeLine({ state: 'running' }));
            const answer = await send(approval);
            if (!destroyed) await follow(answer?.operation_id, { ...context, dropped: Boolean(answer?.comment_dropped) });
        } catch (error) {
            busy = false;
            if (!destroyed) { paintBusy(); show(refusal(error)); }
        }
    };

    // A key alone for a standard account's own key file is the host's `authorize_key` change: no administrator step,
    // and the one a passkey may approve from another device (Set up itself is approved only on that PC).
    const addKey = async (key) => {
        if (busy || destroyed) return;
        busy = true;
        paintBusy();
        try {
            const approval = await approve('authorize_key', { key });
            if (destroyed) return;
            const answer = await apiClient.windowsHostingAuthorizeKey(key, approval);
            if (!destroyed) show(keyAddedLine(answer));
        } catch (error) {
            if (!destroyed) show(refusal(error));
        } finally {
            busy = false;
            if (!destroyed) { paintBusy(); void refresh(); }
        }
    };

    const refresh = async () => {
        if (destroyed || busy) return;
        const current = ++generation;
        try {
            const next = await apiClient.windowsHostingStatus();
            if (destroyed || busy || current !== generation) return;
            if (!next?.supported) { section.hidden = true; return; }
            paint(next);
            const listed = await passkeysApi.view().catch(() => null);
            if (node.passkeys && !destroyed && current === generation) {
                node.passkeys.innerHTML = passkeysHtml(listed, { desktop: Boolean(shellBridgeApi(win)), win });
            }
            if (next.operation?.state === 'running') {  // one pressed before this page was shown is still waiting
                show(outcomeLine(next.operation));
                void follow(next.operation.id, { ownership: next.server?.ownership });
            }
        } catch (error) {
            if (destroyed || current !== generation || !view) return;  // never read: the card stays hidden
            const words = failed(error);
            show({ ...words, authored: false, text: fmt('Could not read this computer’s state. {reason}', { reason: words.authored ? words.text : { own: words.text } }) });
        }
    };

    const onSetup = async () => {
        if (busy || destroyed || !view) return;
        const picked = { key: '', interfaces: new Set() };
        const text = setupDialogText(view, { actions: plannedActions(view) });
        const confirmed = await ask({ title: 'Set up connections to this computer', confirmLabel: 'Set up', content: setupContent(view, picked),
            body: [text.notice, text.warning, text.note].filter(Boolean).join('\n\n'), details: null });
        if (!confirmed || destroyed) return;
        request = { key: picked.key, interfaces: [...picked.interfaces] };  // Copy commands keeps the key in any case
        const actions = plannedActions(view, { key: Boolean(picked.key), interfaces: request.interfaces });
        if (!actions.length) {
            show(picked.key && !keyWritable(view)
                ? { tone: 'warn', text: 'Nothing was changed: Set up does not write a key into this SSH server’s key file. Use Copy commands for the line to add there.' }
                : outcomeLine({ state: 'done', kind: 'setup', outcome: 'nothing_to_do', actions: [] }));
            return;
        }
        if (actions.length === 1 && actions[0] === 'user_key') {  // only a key into this account's own file
            await addKey(request.key);
            return;
        }
        const fields = requestBody(request);
        await start('setup', fields, (approval) => apiClient.windowsHostingSetup({ ...fields, approval }), { ownership: view.server?.ownership });
    };

    const onUndo = async () => {
        if (busy || destroyed || !view?.receipt_present) return;
        const installed = view.server?.ownership === 'ours' && Boolean(view.server?.own_install);
        const who = view.account?.is_admin_target ? 'administrator approval' : 'an administrator’s password';
        const confirmed = await ask({ title: 'Undo the setup by Ouroboros?', confirmLabel: 'Undo setup',
            body: 'Ouroboros puts back what its setup changed: the SSH server’s start, its firewall rule, the network type, the group and the key and settings '
                + `lines it added. Your other computers may then no longer reach this one.\n\nWindows will ask for ${who} ${WHERE}`
                + (installed ? `\n\n${STAYS_INSTALLED}` : '') });
        if (!confirmed || destroyed) return;
        await start('undo', {}, (approval) => apiClient.windowsHostingUndo(approval), { installed });
    };

    const onCopy = async () => {
        try {
            const answer = await apiClient.windowsHostingCommands(requestBody(request));
            if (!destroyed) await copy(answer?.text || '', { okMessage: 'Commands copied for this computer as it is now. Paste them into PowerShell opened with Run as administrator; if the SSH server or its settings change before you run them, they leave it as it is.' });
        } catch (error) {
            if (!destroyed) show(failed(error));
        }
    };

    // The switch writes once its change is approved. A different program installed as `ouroboros` is replaced only
    // after the owner agrees, which is a change of its own.
    const enable = async (wanted) => {
        const approved = async (force) => apiClient.setWindowsHosting(wanted, force,
            await approve('enable', { enabled: wanted, ...(force ? { force: true } : {}) }));
        try {
            return await approved(false);
        } catch (error) {
            if (!wanted || error?.body?.code !== 'cli_foreign' || destroyed) throw error;
            const replace = await ask({ title: 'Replace the ouroboros command?', danger: true, confirmLabel: 'Replace',
                body: '{error}\n\nA different program is installed under the name ouroboros. Your other computers use this command to connect.',
                bodyParams: { error: error.body.error || '' } });
            if (!replace) throw Object.assign(new Error(''), { kept: true });
            return approved(true);
        }
    };
    const onToggle = async () => {
        if (switching || destroyed || !node.toggle) return;
        const wanted = Boolean(node.toggle.checked);
        switching = true;
        node.toggle.disabled = true;
        try {
            const next = await enable(wanted);
            if (destroyed) return;
            switching = false;
            paint({ ...view, ...next });  // its answer carries no door or operation: the reread below brings them
            const steps = Object.entries(next?.steps || {}).filter(([, step]) => step?.state === 'failed')
                .map(([name, step]) => `${tx(STEP_NAMES[name] || name)}: ${step.error || step.code || tx('failed')}`).join('; ');
            // An unread state file is left as it is: neither press saved anything, and the switch it holds counts again
            // once the file reads, so an off press says only that and asks for a repeat.
            const unsaved = next?.steps?.hosting?.state === 'failed';
            show(unsaved && wanted ? { tone: 'warn', text: fmt('Not turned on: {steps}.', { steps }) }
                : unsaved ? { tone: 'warn', text: fmt('Not turned off: {steps}. Turning off was not saved; once that file can be read again, turn this off again.', { steps }) }
                : steps ? { tone: 'warn', text: fmt(`Turned ${wanted ? 'on' : 'off'}, but not every part: {steps}.`, { steps }) }
                : { tone: 'ok', ends: true, text: wanted ? 'Turned on.' : 'Turned off. Computers already linked keep connecting until you remove them in Circles.' });
        } catch (error) {
            if (destroyed) return;
            node.toggle.checked = !wanted;
            show(error?.kept ? { tone: 'warn', text: 'Not turned on: the other program named ouroboros was kept.' } : refusal(error));
        } finally {
            switching = false;
            if (!destroyed) node.toggle.disabled = false;
        }
        void refresh();
    };

    const listen = (target, type, handler) => {
        if (!target?.addEventListener) return;
        target.addEventListener(type, handler);
        bound.push([target, type, handler]);
    };
    const unbindBlocks = bindPasskeyBlocks(section, { approve, show, win, refresh: () => refresh() });
    const dispose = () => {
        destroyed = true;
        clearTimeout(timer);
        unbindBlocks();
        bound.splice(0).forEach(([target, type, handler]) => target.removeEventListener(type, handler));
    };
    [[node.setup, 'click', onSetup], [node.undo, 'click', onUndo], [node.copy, 'click', onCopy], [node.toggle, 'change', onToggle],
        [win, 'ouro:settings-page-shown', (event) => { if (event?.detail?.path === 'computer') void refresh(); }],
        [win, 'pagehide', (event) => { if (!event?.persisted) dispose(); }]].forEach((args) => listen(...args));
    void refresh();
    return dispose;
}
