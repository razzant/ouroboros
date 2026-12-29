/** What Ouroboros is connected to, as the rows of one sheet (docs/DESIGN.md §10 "A section with pages"). A service is made of
 *  parts that are read apart from each other: installed skills, saved MCP servers with their status, the skills' sign-ins and
 *  the places that name a skill as their connector. It stands in one row. Facts in, rows out: no DOM, no read, nothing kept.
 *
 *  Only a declaration joins, never a title or a sign-in's label: the service a skill names (its place's `connects`, or its own
 *  `destination`), the skill a saved server is bound to, and a saved server's `destination`. Parts nobody declared to be one
 *  service stay rows of their own, however alike they read. A part stands in exactly one row, so no switch stands twice.
 *
 *  A row says its worst part; the service's page (service_page.js) names the others. The sheet is extensions_sheet.js. */
import { isOwnerBotPair } from './consciousness_api.js';
import { capitalized, placeStateWord, placeTitle, wholeAccount } from './consciousness_words.js';
import { fmt, tr, tx } from './i18n.js';
import { canonicalServerId, serverIdentity, settingFlagOn } from './mcp_header_fields.js';
import { mendLine, seenOf } from './mcp_mend.js';
import { mcpMove, mcpServerPath, signInView } from './mcp_recovery.js';
import { connectsServices, nameMatch, skillNames, skillTitle } from './skill_presentation.js';
import { accountState } from './skill_sign_in.js';

const list = (value) => (Array.isArray(value) ? value : []);
const count = (n, one, many) => fmt(n === 1 ? one : many, { n });
/** Two names as the catalog compares them: case, spaces, `_` and `-` alike. */
const sameName = (a, b) => nameMatch(a, [b]) === 0;

/** The service a declared `destination` names (`vendor:Slack`), '' for `host`, `device`, none, or one longer than the host takes. */
export const serviceNamed = (destination) => (typeof destination === 'string' && destination.length <= 120 && destination.startsWith('vendor:') ? destination.slice(7).trim() : '');

/** The services a skill names, each once in its first spelling: those its places connect, and its own `destination`. */
export function servicesDeclared(skill) {
    const names = [...connectsServices(skill), serviceNamed(skill?.destination)].filter(Boolean);
    return names.filter((name, at) => at === names.findIndex((other) => sameName(name, other)));
}

// A skill that writes into the owner's chat from the service it names: there Ouroboros talks with the owner, though no place
// stands for it (the bundled Telegram bridge).
const bridges = (skill) => Boolean(serviceNamed(skill?.destination)) && list(skill.permissions).some((each) => String(each).split(':')[0] === 'inject_chat');

/** Whether a status speaks of the saved list shown: the two reads name the same revision (an older host names none). A row of
 *  another list may carry the ID of a server that was replaced, so nothing of it is said and nothing pressed from it. */
export const statusPairs = (status, token) => !(typeof status?.server_list_token === 'string' && token && status.server_list_token !== token);

const isEntry = (entry) => Boolean(entry) && typeof entry === 'object' && !Array.isArray(entry);

/** The saved servers as parts, one for each ID, in the order of the list. Entries that share an ID and entries without one
 *  have no switch here (`lock`): their own page corrects them. While the document is not read, the status names the servers:
 *  they are seen and not pressed, for which saved server a press would mean is not known. */
function serverParts(saved, status) {
    const parts = new Map();
    for (const entry of saved ? list(saved) : list(status?.servers)) {
        const id = isEntry(entry) ? canonicalServerId(serverIdentity(entry)) : '', on = isEntry(entry) && settingFlagOn(entry.enabled);
        const known = parts.get(id);
        if (known) { Object.assign(known, { on: known.on || on, lock: 'shared' }); continue; }
        parts.set(id, { kind: 'server', id, name: String((id && (entry.name || entry.label)) || id), owner: String((isEntry(entry) && entry.skill) || ''),
            destination: isEntry(entry) ? entry.destination : '', on, lock: !saved ? 'unread' : id && !(entry.configured_count > 1) ? '' : 'shared', path: id ? mcpServerPath(id) : 'tools' });
    }
    return [...parts.values()];
}

/** What the status says of one server: what it waits for (`move`), whether it works (`answers`) with how many `tools`, and
 *  why nothing is known of it (`waits`). `label` is the name its row gives it. */
function readServer(part, status, label) {
    const row = list(status?.servers).find((each) => String(each?.id || '') === part.id) || null;
    const move = mcpMove(row && { ...row, name: label }, { envelope: status, enabled: part.on });
    const waits = !status ? 'unread' : status.enabled === false ? 'off' : status.sdk_available === false ? 'missing' : '';
    const answers = Boolean(part.on && row && !move && !waits);
    Object.assign(part, { label, row, move, waits, answers, tools: answers ? Number(row.tool_count) || 0 : null });
}

// What a row waits for, the worst first. `stopped` and `ended` worked before; `first` is a sign-in that never was.
const WORST = ['stopped', 'ended', 'access', 'needs', 'first'];

function movesOf(row, status, signInKnown) {
    const servers = row.parts.filter((part) => part.kind === 'server' && part.on && part.move).map((part) => ({ part, move: part.move,
        kind: part.move.stopped ? 'stopped' : signInView(part.row, { envelope: status, enabled: true })?.state === 'more_access' ? 'access' : 'first' }));
    const accounts = row.services.flatMap((service) => {
        const part = row.parts.find((each) => each.kind === 'skill' && each.name === service.skill);
        if (!signInKnown || !part?.on || service.admission) return [];  // nothing to sign in to until the skill may act
        return list(service.accounts).map((account) => ({ part, service, account, view: accountState(service, account) }))
            .filter(({ view }) => view.needs).map((need) => ({ ...need, kind: need.view.tone === 'danger' ? 'ended' : 'access' }));
    });
    const skills = row.parts.filter((part) => part.kind === 'skill' && part.on && part.needs).map((part) => ({ part, kind: 'needs' }));
    return [...servers, ...accounts, ...skills];
}

/** The first step of a service that is on and has nothing working yet: the sign-in its skill declares (one it cannot work
 *  without is owed whatever other accounts there are), the choice of its first chat, or a server's own first sign-in; null
 *  once anything of it works, and while something stands in the way. */
function firstStep(row, places, signInKnown) {
    if (!row.on || row.places.length || row.moves.some(({ kind }) => kind !== 'first')) return null;
    if (row.parts.some((part) => (part.kind === 'server' ? part.answers : part.on && bridges(part.skill)))) return null;
    const [server] = row.moves;
    if (server) return { act: 'server', part: server.part };
    const on = new Set(row.parts.filter((part) => part.kind === 'skill' && part.on).map((part) => part.name));
    const connector = row.connectors.find((each) => on.has(each.connector) && !isOwnerBotPair(each));
    if (row.group === 'talk' && !places) return null;  // unread: whether it has a chat is not known
    if (!signInKnown) return null;  // nor whether it has to be signed in to
    const bare = row.services.filter((each) => on.has(each.skill) && !each.admission && !list(each.accounts).length);
    const service = bare.find((each) => each.optional === false) || (row.services.some((each) => list(each.accounts).length) ? null : bare[0]);
    if (service) return { act: 'sign-in', skill: service.skill, service: service.service };
    return connector && connector.readiness?.tone === 'ok' ? { act: 'place', connector } : null;
}

const GROUPS = ['talk', 'host', 'work'];
function groupOf(row) {
    const skills = row.parts.filter((part) => part.kind === 'skill').map((part) => part.skill);
    if (row.places.length || row.connectors.length || skills.some((skill) => connectsServices(skill).length || bridges(skill))) return 'talk';
    if (skills.some((skill) => skill.destination === 'host') || row.parts.some((part) => part.destination === 'host')) return 'host';
    return row.services.length || row.parts.some((part) => part.kind === 'server') ? 'work' : '';
}

// A row's page, named by one of its parts: the page finds the row by it, so a word declared later breaks no address.
function pathOf(row) {
    const skill = row.parts.find((part) => part.kind === 'skill')?.name ?? row.connector, server = row.parts.find((part) => part.kind === 'server');
    return skill !== undefined ? `extensions/skill/${encodeURIComponent(skill)}` : server.id ? `extensions/server/${server.id}` : server.path;
}

const byName = (a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base', numeric: true });

/**
 * Every service as one row, by its group and its name. `facts` holds what was read; a fact that was not (`null`, undefined)
 * leaves its words out and offers no step from its absence: `skills` (the installed listing's rows), `servers` (the saved
 * `MCP_SERVERS`) with `token`, its revision, `status` (`GET /api/mcp/status`), `signIn` (`GET /api/sign-in/status`), `places`
 * (`readPlaces`), and `look(skill)`, what its card knows of it: `needs`, whether it waits for the owner, `lock`, why its
 * switch does not move, and `busy`, the words of its job under way. Sign-ins that could not be read again (`stale`) keep their
 * accounts and ask for nothing.
 *
 * A row: `name`, `icon`, `group` (talk, host, work), `path` (its page), `parts` (each `{ kind, on, lock }` with its own facts),
 * `services` (its skills' sign-ins), `connectors`, `places`, `on` (one part on, or nothing here to switch), `moves` (what it
 * waits for, the worst first) and `connect` (its first step). A connector that was removed leaves its places a row with no part.
 */
export function serviceRows({ skills, servers, token = '', status, signIn, places, look = () => ({}) } = {}) {
    const rows = [], home = new Map();
    const add = (name, more = {}) => rows[rows.push({ name, declared: false, parts: [], services: [], connectors: [], places: [], ...more }) - 1];
    const service = (name) => rows.find((row) => row.declared && sameName(name, row.name)) || add(name, { declared: true });
    for (const skill of list(skills)) {
        if (skill.identity_collision) continue;  // two folders claim its name: neither speaks for it
        const names = servicesDeclared(skill), row = names.length === 1 ? service(names[0]) : add(skillTitle(skill));
        row.parts.push({ kind: 'skill', name: skill.name, title: skillTitle(skill), on: skill.enabled === true, needs: false, lock: '', skill });
        home.set(skill.name, row);
    }
    for (const part of serverParts(servers, status)) {
        const named = serviceNamed(part.destination);
        // A binding wins over the server's own word, which speaks once that skill is gone, not while the skills are unread.
        const speaks = named && (!part.owner || Array.isArray(skills));
        (home.get(part.owner) || (speaks ? service(named) : add(part.name || tx('An MCP server')))).parts.push(part);
    }
    for (const place of list(places?.places)) {
        if (place.connector === 'ouroboros') continue;  // another Ouroboros of the owner's: Circles has a block for them
        if (!home.has(place.connector)) home.set(place.connector, add(place.serviceLabel || place.provider, { connector: place.connector }));
        home.get(place.connector).places.push(place);
    }
    for (const connector of list(places?.connectors)) home.get(connector.connector)?.connectors.push(connector);
    for (const each of list(signIn?.services)) home.get(each.skill)?.services.push(each);
    const kept = rows.filter((row) => (row.group = groupOf(row))), read = status && statusPairs(status, token) ? status : null, signInKnown = Boolean(signIn) && !signIn.stale;
    for (const row of kept) {
        const own = row.parts.filter((part) => part.kind === 'server');
        for (const part of own) readServer(part, read, own.length === 1 ? row.name : part.name);  // a service's one server goes by its name
        for (const part of row.parts) if (part.kind === 'skill') Object.assign(part, look(part.skill));
        row.path = pathOf(row);
        row.icon = [...row.parts.map((part) => part.skill?.icon), ...row.connectors.map((each) => each.icon), ...row.places.map((each) => each.icon)]
            .find((icon) => icon && Object.keys(icon).length) || null;
        row.on = !row.parts.length || row.parts.some((part) => part.on);
        row.moves = movesOf(row, read, signInKnown).sort((a, b) => WORST.indexOf(a.kind) - WORST.indexOf(b.kind));
        row.connect = firstStep(row, places, signInKnown);
    }
    // One that still has to be connected stands after those that are.
    return kept.sort((a, b) => GROUPS.indexOf(a.group) - GROUPS.indexOf(b.group) || Boolean(a.connect) - Boolean(b.connect) || byName(a, b));
}

/** The row an address names (`extensions/skill/<name>`, `extensions/server/<id>`), whichever part of it is named; else null. */
export function rowOf(rows, path) {
    const [, kind, ...rest] = String(path || '').split('/');
    let name = rest.join('/');
    try { name = decodeURIComponent(name); } catch { /* as written */ }
    const named = (part) => (kind === 'skill' ? part.kind === 'skill' && part.name === name : part.kind === 'server' && part.id === name);
    return rows.find((row) => row.parts.some(named) || (kind === 'skill' && row.connector === name)) || null;
}

// A paused chat is not talked in. A connector that hears direct messages talks in chats, a whole account of it is no one chat;
// any other works in places.
const unpaused = (row) => row.places.filter((place) => place.state !== 'paused');
const talks = (row) => [...row.connectors, ...row.places].flatMap((each) => list(each.facts)).some((fact) => (fact?.id ?? fact) === 'direct_message') && !unpaused(row).some(wholeAccount);
function chatsLabel(row) {
    const n = unpaused(row).length;
    if (!n) return capitalized(tr('places.state.paused', placeStateWord('paused')));
    return talks(row) ? count(n, '{n} chat', '{n} chats') : count(n, '{n} place', '{n} places');
}

/** Why all the chats of a row that are not paused are quiet now, in the host's words (a spent allowance, a Panic), where it is one
 *  cause for them all; '' where they are not, or each has its own. The head of the page says it, whatever else it says. */
export function quietWords(row) {
    const causes = new Set(unpaused(row).map((place) => place.quiet?.word || ''));
    const [cause] = causes;
    return causes.size === 1 && cause ? tx(cause, cause) : '';
}

/** What a service does now, for the head of its page: that it is off or partly off, where it talks, or the fact its row says;
 *  then why all of its chats are quiet. What stopped stands in lines of its own there. */
export function stateWords(row) {
    if (!row.on) return tx('Switched off');
    const does = () => {
        if (row.parts.some((part) => !part.on)) return tx('Partly on');
        if (row.connect) return tx('Nothing connected yet');
        if (row.moves.length) return tx('On');
        const { text } = rowWords(row);
        if (!unpaused(row).length || text !== chatsLabel(row)) return text || tx('On');
        return fmt(talks(row) ? 'Talks in {chats}' : 'Works in {chats}', { chats: text });
    };
    return [does(), quietWords(row)].filter(Boolean).join(' · ');
}
/** The first skill of a service that waits for the owner, for the same head: its card says what for. */
export const needsOwner = (row) => row.moves.find(({ kind }) => kind === 'needs')?.part;

const WAITS = { stopped: 'Stopped', ended: 'Sign-in ended', access: 'Needs more access', needs: 'Needs you', first: 'Needs sign-in' };
/** What one part of a row waits for, in the words its row would say; '' where it waits for nothing. */
export const partWaits = (row, part) => tx(WAITS[row.moves.find((move) => move.part === part)?.kind] || '');

/** The one thing a row says at its end, in the interface's language: `{ text, owner }`, `owner` where the next move is the
 *  owner's. The worst part first, then what is switched off beside working parts or does not run yet, then a fact: its chats,
 *  the words its catalog has for it, its tools, its account. Nothing beside a first step, whose button says it. */
export function rowWords(row) {
    const say = (text, owner = false) => ({ text, owner });
    if (!row.on) return say('');
    const [worst] = row.moves;
    if (worst && !row.connect) return say(tx(WAITS[worst.kind]), true);
    if (row.connect) return say('');
    const off = row.parts.find((part) => !part.on);
    if (off) return say(tx(off.kind === 'server' ? 'Server off' : 'Skill off'));
    // A connector that does not run; the owner's own bot only where a chat goes through it. Chats whose connector was removed
    // say so themselves: no part is left that could.
    const used = (each) => !isOwnerBotPair(each) || unpaused(row).some(isOwnerBotPair);
    const idle = (row.parts.length ? row.connectors.filter(used) : row.places).find((each) => each.readiness && each.readiness.tone !== 'ok');
    if (idle) return say(tx(idle.readiness.text, `places.readiness.${idle.readiness.text}`));
    if (row.places.length) return say(chatsLabel(row));
    const servers = row.parts.filter((part) => part.kind === 'server');
    const pitch = row.parts.map((part) => part.skill?.catalog_pitch).find(Boolean);
    if (pitch) return say(tx(pitch));
    if (servers.some((part) => part.answers)) return say(count(servers.reduce((sum, part) => sum + (part.tools || 0), 0), '{n} tool', '{n} tools'));
    // One account of one provider is one, whichever of the service's skills holds it; two may carry one label.
    const accounts = new Map(row.services.flatMap((service) => list(service.accounts).map((account) => [`${service.service} ${account.key}`, String(account.label || account.subject || account.key || '')])));
    return say(accounts.size > 1 ? count(accounts.size, '{n} account', '{n} accounts') : [...accounts.values()][0] || '');
}

/**
 * The lines above the rows: each part that stopped or whose sign-in ended, then what waits for more access, one line and one
 * button each, however many parts of one service they are. A first sign-in is no line: its row offers it. Of a server the line
 * is mcp_mend.js's own, with what this visit's Reconnect (`mends`) is doing about it; a server that answers again keeps its
 * line, in its place, until its status says something newer. `{ key, row, said, why, whyHtml, details, tone, act, button,
 * label, asking }` with the `part` it is of, and for a sign-in its `service` and `account`.
 */
export function breakLines(rows, { mends = new Map(), status = null, token = '' } = {}) {
    const lines = [];
    for (const row of rows) {
        for (const part of row.parts) {
            if (part.kind !== 'server' || !part.on || !part.row) continue;
            const line = mendLine(part.move, mends.get(part.id), seenOf(token, part.row, status), { name: part.label });
            const kind = row.moves.find((need) => need.part === part)?.kind || 'stopped';
            if (!line || kind === 'first') continue;
            lines.push({ key: `server:${part.id}`, kind, row, part, ...line, tone: line.tone || 'warn', ...(part.lock === 'unread' && line.act === 'reconnect' && { act: '' }) });
        }
        for (const { kind, part, service, account, view } of row.moves.filter((need) => need.account)) {
            lines.push({ key: `account:${part.name}:${service.service}:${account.key}`, kind, row, part, service, account,
                said: fmt(kind === 'ended' ? '{name} needs sign-in again' : '{name} needs more access', { name: row.name }), whyHtml: view.sentence, tone: 'warn',
                act: 'account', button: tr('skills.sign_in.again', 'Sign in again'), label: fmt('{action}: {server}', { action: { own: 'Sign in again' }, server: row.name }) });
        }
    }
    return lines.sort((a, b) => WORST.indexOf(a.kind) - WORST.indexOf(b.kind));
}

const inRows = (rows) => new Set(rows.flatMap((row) => row.parts.filter((part) => part.kind === 'skill').map((part) => part.name)));

/** The installed skills as the sheet's last group counts them, every one of them, as their page does: how many are on and how
 *  many are off, and the first few of each by name, those that have no row of their own. */
export function skillCounts(skills, rows = [], few = 3) {
    const shown = inRows(rows);
    const side = (on) => {
        const all = list(skills).filter((skill) => (skill.enabled === true) === on);
        return { n: all.length, names: all.filter((skill) => !shown.has(skill.name)).slice(0, few).map(skillTitle) };
    };
    return { on: side(true), off: side(false) };
}

/** What the sheet's search finds, best match first: services by every name their parts go by (a server's ID, an account),
 *  chats by theirs, and the skills that have no row. */
export function findConnections(query, { rows = [], places = null, skills = [] } = {}) {
    const best = (items, names) => items.map((item) => ({ item, names: names(item).filter(Boolean).map(String) }))
        .map(({ item, names: all }) => ({ item, rank: nameMatch(query, all), name: all[0] || '' })).filter(({ rank }) => rank < 3)
        .sort((a, b) => a.rank - b.rank || byName(a, b)).map(({ item }) => item);
    const shown = inRows(rows);
    return {
        rows: best(rows, (row) => [row.name, ...row.parts.flatMap((part) => (part.kind === 'skill' ? skillNames(part.skill) : [part.name, part.id])),
            ...row.services.flatMap((service) => [service.label, ...list(service.accounts).map((account) => account.label)])]),
        places: best(list(places?.places).filter((place) => place.connector !== 'ouroboros'), (place) => [placeTitle(place), place.label]),
        skills: best(list(skills).filter((skill) => !shown.has(skill.name)), skillNames),
    };
}
