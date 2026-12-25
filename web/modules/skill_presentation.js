// Words and small markup pieces shared by every Skills surface: the Installed and
// Browse cards, the detail sheet, the Sources rows, the dialogs and the first-run
// wizard row. Pure functions over host facts; they never read the network or the
// page. Copy follows docs/DESIGN.md: facts in words, unknown is said (never 0),
// a status chip is a flat tint, a status sentence is dot + text, and only the
// three-dot loop moves.
import { fmt, tx } from './i18n.js';
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';
import { EXTERNAL_LINK_MARK, doorNameHtml, fluentIcon } from './page_icons.js';
import * as pageIcons from './page_icons.js';
import { formatCompactNumber, safeExternalUrl } from './utils.js';
import { openExternalViaHostBridge } from './ui_helpers.js';
import { statusMarkHtml } from './status_mark.js';

// Marks of a state beside their word (Filled, things): the Official badge and the warning a Skip carries, the
// warning the one Updates draws (update_status.js).
export const OFFICIAL_GLYPH = fluentIcon('checkmark-starburst', 14);
export const WARNING_GLYPH = fluentIcon('warning', 14);

export const plural = (count, one, many = `${one}s`) => `${count} ${count === 1 ? one : many}`;

/** Someone's words (a name, an address, a key, an error) as HTML beside the page's own: shown as written, never asked of the translator. */
export const authored = (text) => `<span data-i18n-authored>${escapeHtml(text)}</span>`;

/** An English line that may quote someone's words (the host's message, a repository): the page's words translate, those stand as written. */
export const quotingWords = (text, quoted = '', slot = 'message') => (quoted && text.includes(quoted)
    ? fmt(text.replace(quoted, () => `{${slot}}`), { [slot]: quoted }) : tx(text));

// The page's own words for where a skill comes from: they translate, while any other source is called by a name someone gave it.
const OWN_SOURCES = new Set(['Built in', 'Made here', 'Your skills folder']);
export const isOwnSource = (name) => OWN_SOURCES.has(name);
/** A source as a phrase (`fmt`) names it. */
export const sourceWords = (name) => (isOwnSource(name) ? tx(name) : String(name || ''));
/** A source's name as HTML. */
export const sourceHtml = (name) => (isOwnSource(name) ? escapeHtml(name) : authored(name));

/**
 * The title opens a sheet for an installed row or an install still queued or running; a failed or name-level attempt
 * names no installation to describe, so its title stays plain text.
 */
export const opensDetail = (skill) => !skill.lifecycle_name_level
    && (!skill.lifecycle_virtual || (skill.lifecycle_kind === 'install' && ['queued', 'running'].includes(skill.lifecycle_status)));

/** A real folder whose manifest the host could not read (`manifest_file: ''`): it declares nothing we may state; an absent field is an older host's row. */
export const manifestUnread = (skill) => !skill.lifecycle_virtual && skill.manifest_file === '';

/** A version label as published; labels are opaque, never ordered as numbers. */
export function versionText(version) {
    const text = String(version ?? '').trim();
    if (!text) return '';
    return /^v\d/i.test(text) ? text : `v${text}`;
}

/** The current catalog reports a different offer. Omitted fields from older hosts are not contradictions. */
export function skillOfferChanged(shown, current) {
    const known = (value) => typeof value === 'string' && value !== '';
    return current != null && ((known(shown.source_key) && Object.hasOwn(current, 'source_key') && shown.source_key !== current.source_key)
        || ['id', 'version', 'digest'].some((key) => known(shown[key]) && known(current[key]) && shown[key] !== current[key]));
}

/** The host's update outcome, shared by the card and exact-release confirmation. */
export function updateRejectionSentence(release) {
    const cause = {
        review_blockers: 'its review found problems',
        preflight_failed: 'its file checks failed',
        review_unfinished: "its review didn't finish",
        landing_failed: "it couldn't be installed",
    }[release.reason] || 'it did not complete';
    return fmt(`Update to {version}${release.author ? ' by {author}' : ''}: ${cause}; the previous version runs.`, { version: release.version, author: release.author || '' });
}

/** With no catalog candidate (including registries), the host pins and checks the rejected release. */
export function canUpdateWithoutReview(install) {
    return Boolean(install?.update_rejected?.digest
        && (!install.update_available || install.update_available.digest === install.update_rejected.digest));
}

/** Saved sources have no visibility fact; only the public hub is known by its address. English, since the publish task quotes
 *  it to the agent; a page says it through `quotingWords`. */
export function publicationDisclosure(privateRepository, repository = '') {
    if (privateRepository === true) return "Everything in the skill's folder goes to your private repository.";
    const target = repositoryName(repository);
    if (privateRepository === false || target.toLowerCase() === 'razzant/ouroboroshub') {
        return "Everything in the skill's folder becomes public.";
    }
    return `Everything in the skill's folder goes to ${target || 'the selected repository'}; whoever can read that repository can see it.`;
}

function timeOf(value) {
    if (typeof value === 'number') return Number.isFinite(value) ? value : 0;
    const parsed = Date.parse(String(value || ''));
    return Number.isFinite(parsed) ? parsed : 0;
}

/** «just now», «12 min ago», «5 h ago», «yesterday», «3 days ago», «7 weeks ago», «4 months ago». */
export function relativeAge(value, now = Date.now()) {
    const time = timeOf(value);
    if (!time) return '';
    const minutes = Math.max(0, (now - time) / 60000);
    if (minutes < 2) return 'just now';
    if (minutes < 60) return `${Math.round(minutes)} min ago`;
    const hours = minutes / 60;
    if (hours < 24) return `${Math.round(hours)} h ago`;
    const startOf = (ms) => new Date(ms).setHours(0, 0, 0, 0);
    const calendarDays = Math.round((startOf(now) - startOf(time)) / 86400000);
    if (calendarDays <= 1) return calendarDays === 1 ? 'yesterday' : `${Math.round(hours)} h ago`;
    const days = hours / 24;
    if (calendarDays < 14) return `${calendarDays} days ago`;
    if (days < 60) return `${Math.round(days / 7)} weeks ago`;
    if (days < 365) return `${Math.round(days / 30.4)} months ago`;
    return plural(Math.round(days / 365), 'year') + ' ago';
}

/** A calendar date for a recorded fact: «12 Oct». */
export function shortDate(value) {
    const time = timeOf(value);
    return time ? new Date(time).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' }) : '';
}

export function buttonHtml(label, { tone = 'default', size = 'sm', attrs = '', disabled = false } = {}) {
    const sizeClass = size ? ` btn-${size}` : '';
    return `<button type="button" class="btn btn-${tone}${sizeClass}"${attrs ? ` ${attrs}` : ''}${disabled ? ' disabled' : ''}>${escapeHtml(label)}</button>`;
}

/** Skip review: a neutral capsule whose glyph is the set's warning; the words say what it does. */
export function skipReviewButtonHtml(attrs = '', label = 'Skip review') {
    return `<button type="button" class="btn btn-default btn-sm skills-skip-btn"${attrs ? ` ${attrs}` : ''}><span class="skills-skip-glyph" aria-hidden="true">${WARNING_GLYPH}</span>${escapeHtml(label)}</button>`;
}

// A job that runs now is the shared moving mark (web/modules/status_mark.js) in its chip's or sentence's ink; a job
// goes on by itself, so its chip and sentence are neutral and amber stays for the owner's move.
const workMarkHtml = () => statusMarkHtml('', { shape: 'moving', hue: 'ink' });

/** A status chip: the chip IS the status (flat tint, never standing). */
export function chipHtml(label, tone = 'neutral', { work = false, attrs = '' } = {}) {
    return `<span class="ui-chip skills-chip" data-tone="${escapeHtml(tone)}"${attrs ? ` ${attrs}` : ''}>${work ? workMarkHtml() : ''}${escapeHtml(label)}</span>`;
}

/** A status sentence (dot + words); live work replaces the dot with the moving mark. */
export function statusHtml(textHtml, tone = 'muted', { work = false } = {}) {
    return `<span class="ui-status skills-status" data-tone="${escapeHtml(tone)}"${work ? ' data-work' : ''}>${work ? workMarkHtml() : ''}<span class="skills-status-text">${textHtml}</span></span>`;
}

/** One attention tray: one sentence (and an optional quiet note) with its actions, visible on touch. */
export function trayHtml({ sentence = '', note = '', actions = '', tone = '', attrs = '' } = {}) {
    if (!sentence) return '';
    return `<div class="skills-tray"${tone ? ` data-tone="${escapeHtml(tone)}"` : ''}${attrs ? ` ${attrs}` : ''}>
        <div class="skills-tray-row">
            <div class="skills-tray-text">${sentence}${note ? `<div class="skills-tray-note">${note}</div>` : ''}</div>
            ${actions ? `<div class="skills-tray-actions">${actions}</div>` : ''}
        </div>
    </div>`;
}

/** The Official mark: identity, quieter than the name; pressing it explains the promise. */
export function officialMarkHtml({ control = true, sourceId = '' } = {}) {
    const inner = `<span class="skills-mark-glyph" aria-hidden="true">${OFFICIAL_GLYPH}</span>Official`;
    return control
        ? `<button type="button" class="skills-mark ui-hit-area" data-mark="official" data-official-mark${sourceId ? ` data-official-source="${escapeHtml(sourceId)}"` : ''} aria-haspopup="dialog">${inner}</button>`
        : `<span class="skills-mark" data-mark="official">${inner}</span>`;
}

/**
 * The condition every sentence about a new install carries. What a card, a sheet or a popup shows is a source's
 * setting as it was read; the host reads the source again when Install is pressed and installs by what it finds
 * then. «You trust» is the owner's confirmed choice only; an unconfirmed setting is said as the suggested one.
 * This and `sourceNamed` are pieces of a template: `fmt` fills the source's name.
 */
function whileSet(policy, named) {
    if (policy.trust === 'trusted' && policy.confirmed === true) return `while you trust ${named}`;
    return `while that is the${policy.confirmed === false ? ' suggested' : ''} setting for ${named}`;
}

/** A source as a sentence names it: bare on a card, whose who line says what it is; else «the X source». */
const sourceNamed = (policy, bare = false) => (!policy.name ? 'its source' : bare ? '{source}' : 'the {source} source');

/**
 * The promise behind the mark. Official vouches for exact bytes; how a new install goes is the setting of the source
 * it comes from, said only for the source this mark is bound to (`{name, url, trust, confirmed}`) and only while that
 * setting holds. A copy already installed keeps the review it was installed with: its own Details say which.
 */
export function officialPromise(source = null) {
    const lead = 'Official — the maintainer of Ouroboros vouches for this exact version.';
    if (source?.trust !== 'trusted' && source?.trust !== 'review') {
        return `${lead} The mark doesn’t decide the review: a new install follows its source’s setting in Sources.`;
    }
    const named = sourceNamed(source);
    const address = displayAddress(source.url || '');
    return fmt(`${lead} It comes from ${named}${address ? ' ({address})' : ''}. A new install ${source.trust === 'trusted' ? 'skips the review' : 'is still reviewed'} ${whileSet(source, named)}.`,
        { source: sourceWords(source.name), address });
}

/** An address as people read it: no scheme, no trailing slash. */
export function displayAddress(value) {
    return String(value || '').trim().replace(/^https?:\/\//i, '').replace(/\/+$/, '');
}

/** Where a source reads: its address, then a repository's revision (`at main`, `at commit 1a2b3c4`) and folder. */
export function sourceAddressText(source = {}) {
    const address = displayAddress(source.url || source.path || '');
    if (!source.url) return address;
    const at = source.commit ? ' at commit {commit}' : source.ref ? ' at {ref}' : '';
    return [fmt(`{address}${at}`, { address, commit: String(source.commit || '').slice(0, 7), ref: source.ref }), source.path ? fmt('folder {path}', { path: source.path }) : ''].filter(Boolean).join(' · ');
}

/** A repository address as its short name: «CrossRead/scholion» for a GitHub address. */
export function repoLabel(value) {
    return displayAddress(value).replace(/^github\.com\//i, '');
}
export const repositoryName = (value) => repoLabel(value).replace(/\.git$/i, '');

/** An external link the page routes through the host bridge (desktop shell, Telegram, browser). `written`: its words are a
 *  name, or a phrase already said with one, which the page's translator leaves as they are. */
export function externalLinkHtml(url, label, written = false) {
    const target = safeExternalUrl(url);
    if (target === '#') return written ? authored(label) : escapeHtml(label);
    return `<a class="skills-link" href="${escapeHtml(target)}" target="_blank" rel="noopener noreferrer" data-skill-external${written ? ' data-i18n-authored' : ''}>${escapeHtml(label)} ${EXTERNAL_LINK_MARK}</a>`;
}

/** Route a press on a `[data-skill-external]` link through the host while the gesture is live; its answer stands where
 * it was pressed. */
export function routeExternalLink(event, openExternal = openExternalViaHostBridge) {
    const link = event?.target?.closest?.('a[data-skill-external]');
    if (!link) return false;
    event.preventDefault();
    Promise.resolve(openExternal(link.getAttribute('href'), { from: link })).catch(() => {});
    return true;
}

// What a manifest permission lets a skill do, in plain words (detail sheet, dialogs).
export const PERMISSION_WORDS = Object.freeze({
    net: 'Internet',
    tool: 'New tools for Ouroboros',
    route: 'Its own pages inside Ouroboros',
    widget: 'A widget and a settings section',
    ws_handler: 'Live updates inside Ouroboros',
    fs: 'Files outside its own folder',
    subprocess: 'Runs programs on this computer',
    companion_process: 'A program that keeps running in the background',
    supervised_task: 'A program that keeps running in the background',
    read_settings: 'Reads the keys you allow',
    subscribe_event: 'Sees app events',
    inject_chat: 'Writes into your chat — with your permission',
    presence: 'Lives in a place for you: hears, speaks and acts there, with your permission',
    notify_owner: 'Sends you short notices — with your permission',
    project_notice: 'Leaves notes in your Projects — with your permission',
    // Model routing: none reaches a model or a task's words until Settings › Models binds it (model_routing.js).
    model_router: 'Chooses the model of each new task by your model rules',
    ask_model: 'Asks the model you choose for it',
    read_sources: 'Reads what you allow of a task',
});

export function permissionWords(permissions = []) {
    const words = [];
    for (const permission of Array.isArray(permissions) ? permissions : []) {
        const base = String(permission || '').split(':')[0];
        const word = PERMISSION_WORDS[base];
        if (word && !words.includes(word)) words.push(word);
    }
    return words;
}

/**
 * What an installed skill's own manifest declares it can use: a known permission's plain word, else the id as declared
 * (callers escape it). Only a non-empty string is an id; a malformed entry says nothing.
 */
export function declaredPermissionWords(permissions = []) {
    const words = [];
    for (const permission of Array.isArray(permissions) ? permissions : []) {
        const id = typeof permission === 'string' ? permission.trim() : '';
        const known = permissionWords([id])[0];
        const word = typeof known === 'string' ? known : id;  // a prototype key (`constructor`) is no word
        if (word && !words.includes(word)) words.push(word);
    }
    return words;
}

// Grantable host permissions as the request a skill makes («Wants your permission to …»).
const GRANT_PHRASES = Object.freeze({
    presence: 'live in a place for you: hear, speak and act there',
    inject_chat: 'write into your chat',
    notify_owner: 'send you short notices',
    project_notice: 'leave notes in your Projects',
    subscribe_event: 'see chat events',
});

export function grantPhrases(permissions = []) {
    const phrases = [];
    for (const permission of permissions) {
        const id = String(permission || '');
        const base = id.split(':')[0];
        const phrase = Object.hasOwn(GRANT_PHRASES, base) ? GRANT_PHRASES[base] : id;
        if (phrase && !phrases.includes(phrase)) phrases.push(phrase);
    }
    return phrases;
}

// Settings that hold keys inside, which their names do not say.
const KEYED_SETTINGS = Object.freeze({
    MCP_SERVERS: 'your MCP servers and any tokens or sign-in headers saved with them',
    OUROBOROS_CONNECTIONS: 'your model connections and any keys saved with them',
});

// A requested name beside its meaning: the card asks for a key in these words, and the confirming list keeps each
// exact name, unlike the card's summary of permissions.
export function grantItemLabel(id) {
    const phrase = Object.hasOwn(KEYED_SETTINGS, id) ? KEYED_SETTINGS[id] : grantPhrases([id])[0];
    return phrase && phrase !== id ? fmt('{meaning} ({name})', { meaning: { own: phrase }, name: id }) : id;
}

/** One popularity fact with its noun; unknown is said, never a bare 0 (UX §2.4). */
export function popularityText(item = {}) {
    const stats = item.registry_stats && typeof item.registry_stats === 'object' ? item.registry_stats : null;
    if (stats && Object.values(stats).some((value) => typeof value === 'number')) {
        // A registry (ClawHub) counts stars and downloads, not votes.
        const parts = [];
        if (typeof stats.stars === 'number') parts.push(stats.stars > 0 ? `★ ${formatCompactNumber(stats.stars)}` : 'No stars yet');
        if (typeof stats.downloads === 'number' && stats.downloads > 0) parts.push(`${formatCompactNumber(stats.downloads)} downloads`);
        if (typeof stats.comments === 'number' && stats.comments > 0) parts.push(plural(stats.comments, 'comment'));
        return parts.join(' · ') || 'No data';
    }
    const signals = item.signals && typeof item.signals === 'object' ? item.signals : null;
    if (!signals) return item.source_id === 'builtin' ? '' : 'No data';
    if (typeof signals.votes !== 'number') return 'Votes not counted yet';
    return signals.votes > 0 ? `▲ ${plural(signals.votes, 'vote')}` : 'No votes yet';
}

/** The catalog's own words for what a skill needs; "" when it says none (`needs: ""`) or says nothing (absent, null). */
export const catalogNeedsText = (item = {}) => (typeof item.needs === 'string' ? item.needs.trim() : '');

/**
 * The facts line: only exceptions and the one popularity number (UX §2.1 ⑤). `needs_keys` names what a skill reads,
 * required or not (CLIENT_CONTRACT), so it is counted as fields, and only where the catalog says nothing of what the
 * skill needs; where it speaks, its own words (`catalogNeedsText`) follow this line's.
 */
export function factsText(item = {}) {
    const parts = [];
    const popularity = popularityText(item);
    if (popularity) parts.push(popularity);
    const keys = typeof item.needs !== 'string' && Array.isArray(item.needs_keys) ? item.needs_keys.length : 0;
    if (keys) parts.push(plural(keys, 'key field'));
    return parts.join(' · ');
}

/** «Ouroboros Community · by l1nkberry · CrossRead/scholion ↗ · updated 2 days ago». */
export function catalogWhoHtml(item = {}, { version = false, now = Date.now() } = {}) {
    if (item.source_id === 'builtin') return 'Comes with the app · updates with Ouroboros';
    const name = item.source_name || item.source_id;
    const parts = [name ? sourceHtml(name) : ''];
    if (item.owner) parts.push(escapeHtml(fmt('by {owner}', { owner: item.owner })));
    // A pointer entry lives in its author's repository (SPEC §3.1): the who line links it.
    if (item.author_repo) parts.push(externalLinkHtml(item.author_repo, repoLabel(item.author_repo), true));
    if (version && item.version) parts.push(escapeHtml(versionText(item.version)));
    const updated = relativeAge(item.updated_at, now);
    if (updated) parts.push(`updated ${escapeHtml(updated)}`);
    return parts.filter(Boolean).join(' · ');
}

/**
 * The consequence of Install, said before it is pressed (UX §0.3 rule 2), from how the entry's source was set when
 * its catalog was read (`{trust, name, confirmed}`): never a bare promise, since the host installs by the setting it
 * finds at the press. Where a skill comes from (built in, a hub) is not its review setting. No trust fact: no promise.
 */
export function trustSentence(policy, { detail = false } = {}) {
    if (policy?.trust !== 'trusted' && policy?.trust !== 'review') {
        return detail ? 'Whether Ouroboros reviews it before it runs is its source’s setting in Sources.' : 'Its source’s setting decides the review';
    }
    const set = whileSet(policy, sourceNamed(policy, !detail));
    const said = policy.trust === 'trusted' ? `Installs without review ${set}${detail ? '.' : ''}`
        : detail ? `Ouroboros reviews it on this computer before it runs ${set}. You can skip the review.` : `Reviewed before it runs ${set}`;
    return fmt(said, { source: sourceWords(policy.name) });
}

/** The one-line «about» of a source row: the source's kind in words. */
export function sourceAboutText(source = {}) {
    if (source.kind === 'builtin') return 'Skills that come with the app and update with Ouroboros.';
    if (source.kind === 'hub' && source.part === 'official') return 'The Ouroboros project’s own skills, marked Official by its maintainer.';
    if (source.kind === 'hub') return 'Skills shared by other people.';
    if (source.kind === 'registry') return 'OpenClaw’s public registry. Thousands of skills; they appear when you search.';
    if (source.kind === 'local') return 'A folder on this computer. Ouroboros reads every skill folder in it.';
    return 'A git repository with skills.';
}

/** The trust value of a source row: a setting, not a status. */
export function trustValueText(source = {}) {
    return source.trust === 'trusted' ? 'Installs without review' : 'Reviews each skill';
}

/**
 * Pass the host's SVG or named glyph spec to `renderSkillIcon`; legacy `{name}` specs also keep their glyph.
 * An absent or unknown icon uses the house plug. The label beside it always says what it is.
 */
export function skillIconHtml(icon, size = 18) {
    const render = pageIcons.renderSkillIcon;
    if (typeof render === 'function') {
        try { return render(icon || {}, { size }); } catch { /* the house glyph below */ }
    }
    return pageIcons.controlIcon(icon?.name || '', size);
}

/** The services a connector connects: the host's `connects` fact, a list of names derived from its place declaration. */
export function connectsServices(item) {
    const value = item?.connects;
    return Array.isArray(value) ? value.map((name) => String(name || '').trim()).filter(Boolean) : [];
}

/** «Connects Slack» for a connector, else ''. */
export function connectsText(item) {
    const services = connectsServices(item);
    return services.length ? fmt('Connects {services}', { services: services.join(', ') }) : '';
}

/** A skill that writes into the owner's chat without a place of its own: what arrives from it is the owner's. */
export function countsAsYoursText(item) {
    const permissions = Array.isArray(item?.permissions) ? item.permissions : [];
    const injects = permissions.some((permission) => String(permission || '').split(':')[0] === 'inject_chat');
    return injects && !connectsServices(item).length ? 'Messages from here count as yours' : '';
}

const placeLabel = (skill) => skill.contributes?.find((row) => row.provides === 'place' && row.label)?.label;
/** The card's name: its own title, a connector's place label, the title of its entry in the source it came from
 *  (`catalog_title`, an installed row's), else its id, which stays canonical. */
export const skillTitle = (skill) => skill.title || placeLabel(skill) || skill.catalog_title || skill.name;
/** A name that opens the skill's sheet: its words, authored, and the door's sign (the shared chevron) joined to their
 *  last character in one run that does not break (page_icons.js doorNameHtml), so a wrapped name never leaves the sign
 *  alone on a line and no line keeps room for it. */
export const skillDoorNameHtml = (skill) => doorNameHtml(skillTitle(skill));
/** Every name a skill is shown by, for search: those, the additional full names its listing already knows it
 *  by (`search_names`), and the title its widget declares. */
export const skillNames = (skill) => [skill?.title, placeLabel(skill), skill?.catalog_title, skill?.widget_title,
    ...(Array.isArray(skill?.search_names) ? skill.search_names.map((name) => String(name || '').trim()) : []),
    skill?.name, skill?.id, skill?.catalog_id,
    skill?.registry_slug ?? (skill && !Object.hasOwn(skill, 'source_key') ? skill.provenance?.slug : undefined)].filter(Boolean);

const nameForm = (text) => String(text || '').toLowerCase().replace(/[\s_-]+/g, ' ').trim();

/** How `query` meets a skill's names, typed in order with space, `_` and `-` alike («Claudexor Quotas» is
 *  `claudexor_quotas`): 0 one of them is it, 1 one starts with it, 2 one holds it, 3 none does. */
export function nameMatch(query, names) {
    const wanted = nameForm(query);
    const forms = wanted ? names.map(nameForm) : [];
    return forms.includes(wanted) ? 0 : forms.some((form) => form.startsWith(wanted)) ? 1 : forms.some((form) => form.includes(wanted)) ? 2 : 3;
}
