/** One service of Settings › Extensions (docs/DESIGN.md §10 "A section with pages"): `extensions/skill/<name>` or
 *  `extensions/server/<id>`, whichever of its parts the address names (connections.js). First what it is and does now, with the
 *  one switch for the whole of it; what of it stopped, with the button that mends it; its accounts; its chats by circle, each
 *  with a switch; and what it is made of: its skills' own cards and settings, and Server settings for each MCP server.
 *
 *  Switch off turns every part off (service_switch.js) and says so in one line, which stands while the page does, with Undo.
 *  Later the page offers Switch on, for every part. A turn that began goes on when the page is left.
 *
 *  A press means what stood on the page when it was pressed: the parts it was for, each skill's revision, the revision of the
 *  server list, a chat's own. Try again and Undo are held to the same. */
import { authored, connectionRowHtml, known, mountSignIns, noteOf, paintExtensions, paintLines, pressLine, readConnections, serviceGlyph, skillPages, standPage } from './service_facts.js';
import { needsOwner, partWaits, quietWords, rowOf, stateWords } from './connections.js';
import { groupPlaces } from './circles.js';
import { PLACES_CHANGED_EVENT, failureText, normalizePlace, updatePlace } from './consciousness_api.js';
import { placeInstance, placeStateWord, placeTitle, wholeAccount } from './consciousness_words.js';
import { fmt, tr, tx } from './i18n.js';
import { patchMarkupRows, writeText } from './kept_rows.js';
import { refreshStatus } from './mcp_settings.js';
import { openConnectPlace } from './place_connect.js';
import { openPlaceSheet } from './place_sheet.js';
import { partsHeld, partsToTurn, turnParts } from './service_switch.js';
import { readSettings, settingsSnapshot } from './settings_controls.js';
import { skillForms } from './settings_extension_forms.js';
import { registerSettingsPage } from './settings_pages.js';
import { captureSkillQuestion } from './skill_dialogs.js';
import { showToast } from './toast.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

const list = (value) => (Array.isArray(value) ? value : []);
const partKey = (part) => `${part.kind}:${part.kind === 'server' ? part.id : part.name}`;
const partName = (part) => part.title || part.name || part.id;
const revision = () => String(settingsSnapshot()?._meta?.tokens?.MCP_SERVERS || '');
/** `key` names the button in its row: one that comes to do something else keeps its node, and the focus with it. */
const pillHtml = (key, attr, words, label = '', busy = false, tone = 'default') => `<button type="button" class="btn btn-${tone} btn-sm" data-row-key="${key}" ${attr}${label ? ` aria-label="${escapeHtml(label)}"` : ''}${
    busy ? ' aria-disabled="true"' : ''}>${escapeHtml(words)}</button>`;

/* ---- The whole service's switch ------------------------------------------------------------------------------- */

// The turn of one service, by its page's address, while it is under way and then while its line stands on a page: `{ on, name,
// running, words, failed, warning, held }`, with what it was pressed on: `pressed`, each part's key with the revision its skill
// showed, and `token`, the revision of the server list as the press saw it or has left it. `changed` holds the parts the press
// has moved, by their keys, through every Try again, and is what `undo`, a turn back, takes from.
const turns = new Map(), standing = new Set();

const pressedOn = (parts) => new Map(parts.map((part) => [partKey(part), part.skill?.content_hash || '']));
async function turn(row, on, { parts = row.parts, pressed = pressedOn(parts), token = revision(), ask, changed = new Set(), undo = false } = {}) {
    if (turns.get(row.path)?.running) return;
    const mine = { on, undo, name: row.name, pressed, running: true, words: '', failed: null, warning: '', changed, held: partsHeld(parts, on) };
    turns.set(row.path, mine);
    paintExtensions();
    const { turn: turnSkill, read } = skillPages();
    const { done, ...came } = await turnParts(parts.map((part) => ({ ...part, shown: pressed.get(partKey(part)) })), on,
        { token, ask, turn: turnSkill, read, tell: (words) => { mine.words = words; paintExtensions(); } });
    const { warning, failed } = came;
    done.forEach((part) => (undo ? changed.delete(partKey(part)) : changed.add(partKey(part))));
    // How the parts stand is read before anything is said of them.
    await Promise.all([refreshStatus(), readSettings().catch(() => null), parts.some((part) => part.kind === 'skill') && read()]);
    Object.assign(mine, { running: false, ...came });
    // On says itself; an Off keeps its line, and so does a turn that was stopped or left a part as it was.
    if (!standing.has(row.path) || (on && !failed && !warning && !mine.held.length)) turns.delete(row.path);
    paintExtensions();
}

// The host shows a part as the press asked for it: a stop there is over. Where the answer was only lost, it was the press's
// own doing, and Undo is for that part too.
function settleTurn(turning, row) {
    const { failed, on, undo, changed } = turning, stands = (part) => row.parts.some((each) => partKey(each) === partKey(part) && each.on === on);
    if (turning.running || !failed?.parts.every(stands)) return;
    if (failed.lost) failed.parts.forEach((part) => (undo ? changed.delete(partKey(part)) : changed.add(partKey(part))));
    turning.failed = null;
}

/** The line of a turn: how it goes, what stopped it, or that the service is off. `{ words, tone, undo, again }`. */
export function turnWords(turning, row) {
    if (!turning) return null;
    settleTurn(turning, row);
    const { on, name, running, failed, held, warning, changed } = turning;
    if (running) {
        const doing = fmt(on ? 'Switching {name} on…' : 'Switching {name} off…', { name });
        return { words: turning.words ? `${doing} ${turning.words}` : doing, tone: 'muted' };
    }
    const undo = !turning.undo && changed.size > 0;
    if (failed) {
        return failed.words ? { tone: 'danger', undo, again: !failed.moved, words: fmt(on ? '{part} is still off. {why}' : '{part} is still on. {why}', { part: partName(failed.part), why: failed.words }) }
            : undo ? { tone: 'muted', undo, words: fmt(on ? '{part} is still off.' : '{part} is still on.', { part: partName(failed.part) }) } : null;
    }
    const signed = row.services.some((service) => list(service.accounts).some((account) => account.state === 'signed_in'))
        || row.parts.some((part) => part.kind === 'server' && part.row?.sign_in?.state === 'signed_in');
    const stands = on ? '' : fmt(row.on ? '{name} is partly on.' : signed ? '{name} is off. You stay signed in.' : '{name} is off.', { name });
    return { words: [stands, ...held, warning].filter(Boolean).join(' '), tone: warning ? 'warn' : 'muted', undo: undo && !on };
}

/* ---- What the page says --------------------------------------------------------------------------------------- */

function leadHtml(row, turning) {
    // The switch waits while a skill of the service has a job of its own under way.
    const on = row.on, busy = row.parts.some((part) => part.busy), can = partsToTurn(row.parts.map((part) => ({ ...part, busy: '' })), !on).length > 0;
    const needing = on && needsOwner(row);
    return `<div class="settings-page-lead connection-lead" data-row-key="lead"><div data-row-key="glyph">${serviceGlyph(row.icon)}</div>`
        + `<p class="connection-lead-words" data-row-key="words" data-i18n-fmt="connections.lead">${escapeHtml(stateWords(row))}${
            needing ? ` · <span data-owner>${escapeHtml(fmt('{name} needs you', { name: needing.title }))}</span>` : ''}</p>`
        + `${needing ? pillHtml('needs', `data-skill="${escapeHtml(needing.name)}"`, tx('Open'), fmt('Open {name}', { name: needing.title })) : ''}`
        + `${row.connect?.act === 'place' ? pillHtml('connect', 'data-service-connect', tr('places.choose.where', 'Choose where')) : ''}${can ? pillHtml('switch', `data-service-switch="${on ? 'off' : 'on'}"`, tx(on ? 'Switch off' : 'Switch on'), fmt(on ? 'Switch off {name}' : 'Switch on {name}', { name: row.name }), turning?.running || busy) : ''}</div>`;
}

const lineHtml = (line) => `<div class="connections-note" data-row-key="turn"${line.tone === 'danger' || line.tone === 'warn' ? ` data-tone="${line.tone}"` : ''}><span data-row-key="words" data-i18n-fmt="connections.turn">${escapeHtml(line.words)}</span>${
    line.again ? pillHtml('again', 'data-service-again', tx('Try again')) : ''}${line.undo ? pillHtml('undo', 'data-service-undo', tx('Undo')) : ''}</div>`;

// What a chat did before its switch here paused it, by its id, with the revision that pause made: on puts that back while the
// chat stands at that very revision. Whatever changed it since has the last word, and then on is plainly to answer.
const chosen = new Map();
const before = (place) => { const held = chosen.get(place.id); return held?.revision === place.revision ? held.state : 'active'; };
/** The skill a chat goes through, while it is off: whatever was chosen for the chat, nothing is heard or said there. */
const skillOff = (row, place) => row.parts.find((part) => part.kind === 'skill' && part.name === place.connector && !part.on);
const chatsOffId = (row) => `connection-chats-off-${encodeURIComponent(row.path)}`;

/** One chat: the door to its sheet, what it does when that is not plainly to answer, and its switch beside it: on, the chat is
 *  what was chosen for it, active or silent; off, it is paused. A place that is every chat of an account says so, for its
 *  switch is that wide; `twin`: another row beside it has its name, and its own address tells them apart. `held` is what this
 *  page does to it now: `to`, the state on its way, or `words`, what came of it; `quiet` says that the head of the page has told
 *  why all of them are quiet; `off` is the skill it goes through while that is off, `line` the id of the words over the chats
 *  that say so for all of them, and without them the row says it. */
export function chatRowHtml(place, circle, { held = null, quiet = false, off = null, line = '', twin = false } = {}) {
    const title = placeTitle(place, { circle }), paused = place.state === 'paused', on = (held?.to || place.state) !== 'paused';
    const readiness = !paused && !off && place.readiness && place.readiness.tone !== 'ok' ? tx(place.readiness.text, `places.readiness.${place.readiness.text}`) : '';
    const state = place.state === 'active' ? '' : tr(`places.state.${place.state}`, placeStateWord(place.state));
    const which = [wholeAccount(place) && tx('Whole account'), twin && placeInstance(place)].filter(Boolean);
    const facts = [...which, off && !line && fmt('{name} is off', { name: partName(off) }), place.quiet && !quiet && !paused && !off ? tx(place.quiet.word, place.quiet.word) : state, readiness];
    return connectionRowHtml({ key: `place:${place.id}`, attrs: `data-place="${escapeHtml(place.id)}"`, name: authored(title), quiet: paused || Boolean(off),
        fact: held?.words || facts.filter(Boolean).join(' · '),
        button: `<label class="ui-switch" data-row-key="switch"><input type="checkbox" role="switch" data-row-key="input" data-chat-switch="${escapeHtml(place.id)}" aria-label="${escapeHtml([title, ...which].join(' · '))}" data-i18n-skip-attrs aria-checked="${on}"${
            on ? ' checked' : ''}${held?.to ? ' aria-disabled="true" aria-busy="true"' : ''}${off ? ` disabled${line ? ` aria-describedby="${escapeHtml(line)}"` : ''}` : ''}><span class="ui-switch-track" data-row-key="track" aria-hidden="true"><span class="ui-switch-thumb"></span></span></label>` });
}

/** Why the chats below cannot be switched: one line where one thing keeps them all, the service or the one skill they go through;
 *  '' while any of them can be, and the rows say it. */
export function chatsOffHtml(row) {
    const through = [...new Set(row.places.map((place) => skillOff(row, place)))], off = through.find(Boolean);
    return off && (!row.on || through.length === 1) ? `<p class="connection-chats-off" id="${escapeHtml(chatsOffId(row))}" data-row-key="chats-off" data-i18n-fmt="connections.chats_off">${
        escapeHtml(fmt('While {name} is off, nothing is heard or said here.', { name: row.on ? partName(off) : row.name }))}</p>` : '';
}

/** The chats by circle, in the owner's order, in two columns of nearly one height; those of no circle last. */
export function chatsHtml(row, circles, held = new Map()) {
    const { groups, unassigned } = groupPlaces(circles, row.places);
    const drawn = [...groups.filter((group) => group.places.length), ...(unassigned.length ? [{ circle: null, places: unassigned }] : [])];
    const all = row.places.length, quiet = Boolean(quietWords(row)), line = chatsOffHtml(row) ? chatsOffId(row) : '';
    let above = 0;
    const cards = drawn.map(({ circle, places }) => {
        const names = places.map((place) => placeTitle(place, { circle })), twin = (name) => names.filter((each) => each === name).length > 1;
        const html = `<section class="section-group" data-row-key="circle:${escapeHtml(circle?.id || '')}"><h3 class="section-group-title"${circle ? ` ${authored(circle.name)}` : `>${escapeHtml(tr('circles.none', 'Not in a circle'))}`}</h3>`
            + `<div class="ui-card connections-rows">${places.map((place, at) => chatRowHtml(place, circle, { held: held.get(place.id), quiet, off: skillOff(row, place), line, twin: twin(names[at]) })).join('')}</div></section>`;
        const right = above + places.length / 2 > all / 2 && above > 0;
        above += places.length;
        return { html, right };
    });
    const column = (right) => cards.filter((card) => card.right === right).map((card) => card.html).join('');
    if (!cards.length) return '';
    return `<div class="connection-chats" data-row-key="chats"><div class="connection-chats-column" data-row-key="left">${column(false)}</div>${
        cards.some((card) => card.right) ? `<div class="connection-chats-column" data-row-key="right">${column(true)}</div>` : ''}</div>`;
}

/** What the service is made of: each skill's card and its own settings, each server's settings, with what one of them waits
 *  for or that it is off, and the switch of a part that is off beside working ones. */
export function partsHtml(row, forms = [], turning = null) {
    const servers = row.parts.filter((part) => part.kind === 'server');
    const rows = row.parts.flatMap((part) => {
        const off = !part.on, wake = off && row.on && !part.lock ? pillHtml('act', `data-part-on="${escapeHtml(partKey(part))}"`, tx('Switch on'), fmt('Switch on {name}', { name: partName(part) }), turning?.running || part.busy) : '';
        if (part.kind === 'server') {
            // Its tools, unless the head of the page has just said them: a service that is this server alone.
            const tools = part.answers && (row.parts.length > 1 || row.places.length) ? fmt(part.tools === 1 ? '{n} tool' : '{n} tools', { n: part.tools }) : '';
            const name = servers.length > 1 || part.name !== row.name ? partName(part) : '', waits = partWaits(row, part);
            return [connectionRowHtml({ key: partKey(part), attrs: `data-service-door="${escapeHtml(part.path)}"`, name: `>${escapeHtml(tx('Server settings'))}`, quiet: off, button: wake, owner: Boolean(waits),
                fact: (waits ? [waits, name] : [name, off ? tx('Off') : tools]).filter(Boolean).join(' · ') })];  // the owner's move first: a long name is cut
        }
        const undone = list(part.skill.mcp_servers).some((server) => !server.configured), form = forms.find((each) => each.skill === part.name);
        const connect = part.on && undone ? pillHtml('act', `data-connect-tools="${escapeHtml(part.name)}"`, tx('Connect tools'), fmt('Connect the tools of {name}', { name: part.title })) : '';
        return [connectionRowHtml({ key: partKey(part), attrs: `data-skill="${escapeHtml(part.name)}"`, name: authored(part.title), quiet: off, button: wake || connect, owner: part.on && part.needs && !part.busy,
            fact: [tx('Skill'), part.busy ? tx(part.busy) : off ? tx('Off') : part.needs ? tx('Needs you') : ''].filter(Boolean).join(' · ') }),
        ...(form ? [connectionRowHtml({ key: `form:${part.name}`, attrs: `data-service-door="${escapeHtml(`skill/${encodeURIComponent(part.name)}`)}"`, name: `>${escapeHtml(tx('Skill settings'))}`,
            fact: row.parts.filter((each) => each.kind === 'skill').length > 1 ? part.title : '' })] : [])];
    });
    return rows.length ? `<section data-row-key="parts" aria-label="${escapeHtml(tx('Parts'))}"><div class="ui-card connections-rows">${rows.join('')}</div></section>` : '';
}

function mount(el, { path, ctx }) {
    el.innerHTML = '<div class="connections"><p class="connections-said" role="status" data-connections-said></p><p class="ui-status" data-connections-told role="status" hidden></p><div data-service-head></div><div class="connection-lines" data-connection-lines hidden></div>'
        + '<div data-service-accounts hidden></div><div data-service-body></div></div>';
    const [said, told, head, linesEl, accountsEl, body] = ['[data-connections-said]', '[data-connections-told]', '[data-service-head]', '[data-connection-lines]', '[data-service-accounts]', '[data-service-body]'].map((part) => el.querySelector(part));
    const accounts = new Map(), chats = new Map();  // a skill's sign-ins as they stand, by its name; what this page does to a chat, by its id
    let now = null, row = null, at = '', wanted = null, last = 0;
    let notice = null;  // of the last chat switched off here, with the revision its pause made: `{ toast, id, revision }`
    const visit = {};
    const ask = () => captureSkillQuestion(() => (el.isConnected && ctx.onScreen(path) ? visit : null));
    // The line of a turn stands while its page does; one under way goes on, and speaks on the page opened meanwhile.
    const leave = () => { standing.delete(at); if (!turns.get(at)?.running) turns.delete(at); };

    function paint(facts) {
        now = facts;
        row = rowOf(facts.rows, path);
        if (at !== (row?.path || '')) {  // an address names a part; the turn of its service goes by the row's own
            leave();
            standing.add(at = row?.path || '');
        }
        if (row) ctx.setLiteralTitle?.(row.name);  // what is gone keeps the name it had
        const held = noteOf(facts, row ? [row] : []), read = Array.isArray(facts.skills) && facts.servers !== null;
        const note = held ? `<div class="connections-note" data-row-key="note"><span data-row-key="words">${escapeHtml(held.words)}</span>${
            held.retry ? pillHtml('act', 'data-service-retry', held.button) : pillHtml('act', 'data-service-door="tools"', held.button)}</div>` : '';
        const turning = row && turns.get(row.path), line = row && turnWords(turning, row);
        const gone = !row && read ? `<p class="connection-none" data-row-key="gone">${escapeHtml(tx('Nothing is connected here now.'))}</p>` : '';
        const focused = head.contains(document.activeElement);
        patchMarkupRows(head, [row ? leadHtml(row, turning) : gone, line?.words ? lineHtml(line) : '', note].filter(Boolean));
        if (focused && !head.contains(document.activeElement)) head.querySelector('[data-service-switch]')?.focus({ preventScroll: true });  // its line has gone
        writeText(told, facts.told);
        told.hidden = !facts.told;
        const mended = paintLines(linesEl, row ? facts.lines.filter((each) => each.row === row) : []);
        writeText(said, [line?.words, mended].filter(Boolean).join(' '));  // a reader hears both; they come and go as elements above
        paintAccounts();
        for (const [id, held] of chats) if (held.words && facts.placesHeard > held.until) chats.delete(id);  // a newer read has the word
        patchMarkupRows(body, row ? [chatsOffHtml(row), chatsHtml(row, facts.places?.circles, chats), partsHtml(row, skillForms(), turning)].filter(Boolean) : []);
        body.querySelectorAll('[data-chat-switch]').forEach((node) => { node.checked = node.getAttribute('aria-checked') === 'true'; });  // a press moves it by itself
        // The notice stands for a chat that is as its press left it, in a service that is not being turned.
        const still = notice && row?.places.find((place) => place.id === notice.id);
        if (notice && (still?.revision !== notice.revision || skillOff(row, still) || turning?.running)) dropNotice();
    }

    // The sign-ins of each skill of the service that is on, as its card draws them.
    function paintAccounts() {
        const names = [...new Set((row?.services || []).map((service) => service.skill))].filter((name) => row.parts.some((part) => part.kind === 'skill' && part.name === name && part.on));
        for (const [name, held] of accounts) if (!names.includes(name)) { held.off(); held.host.remove(); accounts.delete(name); }
        for (const name of names) {
            if (accounts.has(name)) continue;
            const host = Object.assign(document.createElement('section'), { className: 'ui-card settings-card' });
            accountsEl.append(host);
            accounts.set(name, { host, off: mountSignIns(host, name, { ask: wanted?.skill === name ? wanted.ask : null }) });
        }
        wanted = null;
        accountsEl.hidden = !names.length;
    }
    // A line of a sign-in: its account's own block on this page begins it.
    function signIn({ part, service, account }) {
        const held = accounts.get(part.name);
        held?.off();
        held?.host.remove();
        accounts.delete(part.name);
        wanted = { skill: part.name, ask: { service: service.service, account: account.key, begin: true } };
        paintAccounts();
        accounts.get(part.name)?.host.scrollIntoView?.({ block: 'nearest' });
    }

    const switchOf = (id) => [...body.querySelectorAll('[data-chat-switch]')].find((node) => node.dataset.chatSwitch === id);
    // The keyboard that stood in a notice goes back to the switch it was said of.
    const giveBack = ({ toast, id }) => { if (toast.contains(document.activeElement)) switchOf(id)?.focus({ preventScroll: true }); };
    function dropNotice() {
        const mine = notice;
        notice = null;
        if (mine) { giveBack(mine); mine.toast.dispose(); }
    }
    // `revision` is the one the press was made on: a chat changed elsewhere since is shown as it stands, not overwritten.
    async function setChat(place, state, revision = place.revision) {
        const { id, state: from } = place, mine = ++last;
        dropNotice();
        chats.set(id, { to: state });
        paint(now);
        let saved = null;
        try { saved = await updatePlace(id, { state, expected_revision: revision }); } catch (error) {
            const newer = error?.status === 409 && error.body?.place;
            if (newer) window.dispatchEvent(new CustomEvent(PLACES_CHANGED_EVENT, { detail: { place: normalizePlace(newer) } }));
            // The words stand until a read begun after them answers.
            chats.set(id, { words: newer ? tx('Changed elsewhere; this is the current choice') : failureText(error), until: known().placesAsked });
        }
        if (saved) {
            chats.delete(id);
            if (state === 'paused') chosen.set(id, { state: from, revision: saved.revision });
            if (state === 'paused' && mine === last) sayOff(place, saved.revision);
        }
        paintExtensions();
    }
    // The last chat switched off is said at the foot of the page, with Undo on the very revision that made it; the others have
    // their switches.
    function sayOff(place, revision) {
        if (!el.isConnected) return;
        const { id } = place, circle = now.places?.circles?.find((each) => each.id === place.circle?.id);  // named as its row names it
        const mine = notice = { id, revision, toast: showToast(fmt('{name} is off', { name: placeTitle(place, { circle }) }), 'info', { host: el.closest('.section-shell'),
            action: { label: 'Undo', run: () => void setChat({ ...place, state: 'paused' }, place.state, revision) }, gone: () => { giveBack(mine); if (notice === mine) notice = null; } }) };
    }

    const page = { path, ctx, paint, signIn };
    // The turn the line speaks of, again or back, on the parts of the service among `keys` and on what it was pressed on.
    const goOn = (on, keys, { pressed, token, changed, undo }) => void turn(row, on, { parts: row.parts.filter((part) => keys.has(partKey(part))), pressed, token, changed, undo, ask: ask() });
    const undoTurn = () => {  // only what the press moved, and of it only what nobody has moved back since (service_switch.js)
        const mine = turns.get(row.path);
        goOn(mine.undo ? mine.on : !mine.on, mine.changed, { ...mine, undo: true });
    };
    const presses = {
        'data-line-act': (node) => pressLine(now.lines.find((line) => line.key === node.closest('[data-connection-line]').dataset.connectionLine), page, node),
        'data-service-switch': () => void turn(row, !row.on, { ask: ask() }),
        'data-service-again': () => { const mine = turns.get(row.path); if (mine.undo) undoTurn(); else goOn(mine.on, mine.pressed, mine); },
        'data-service-undo': undoTurn,
        'data-service-retry': () => readConnections(page),
        'data-service-connect': (node) => openConnectPlace({ returnFocus: node, openSettings: ctx.openSettings, connector: row.connect.connector }),
        'data-part-on': (node) => void turn(row, true, { parts: row.parts.filter((part) => partKey(part) === node.dataset.partOn), ask: ask() }),
        'data-connect-tools': (node) => skillPages().act(node.dataset.connectTools, 'connect_tools', { node }),
        'data-place': (node) => openPlaceSheet(row.places.find((place) => place.id === node.dataset.place), { returnFocus: node, circles: now.places.circles }),
        'data-skill': (node) => skillPages().showSkill(node.dataset.skill, node),
        'data-service-door': (node) => ctx.openSettings(node.dataset.serviceDoor, { opener: node }),
    };
    const onClick = (event) => {
        const node = event.target.closest?.('button'), act = node && el.contains(node) && !node.closest('[data-service-accounts]')
            && Object.keys(presses).find((name) => node.hasAttribute(name));
        if (act && node.getAttribute('aria-disabled') !== 'true') presses[act](node);
    };
    const onChange = (event) => {
        const node = event.target.closest?.('[data-chat-switch]'), id = node?.dataset.chatSwitch, place = node && row?.places.find((each) => each.id === id);
        if (!place) return;
        if (chats.get(id)?.to) { node.checked = !node.checked; return; }  // its last press is still on its way
        void setChat(place, node.checked ? before(place) : 'paused');
    };
    el.addEventListener('click', onClick);
    el.addEventListener('change', onChange);
    const off = standPage(page);
    return { unmount() {
        off();
        leave();
        accounts.forEach((held) => held.off());
        dropNotice();
        el.removeEventListener('click', onClick);
        el.removeEventListener('change', onChange);
    } };
}

// The name of the service; until its parts are read, of the part the address names.
function title(path) {
    const name = rowOf(known().rows, path)?.name;
    if (name) return name;
    try { return decodeURIComponent(String(path).split('/').slice(2).join('/')) || 'Extensions'; } catch { return 'Extensions'; }
}
for (const kind of ['skill', 'server']) registerSettingsPage(`extensions/${kind}`, { title, mount });
