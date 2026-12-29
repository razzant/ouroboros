// The skill views of Settings › Extensions: Skills, the installed skills (what Ouroboros can do now), and the skill
// catalog's Browse (what else it could do, from every connected source) and Sources (where skills come from and how much
// each place is trusted) are three pages, never tabs. They are drawn once and stay mounted; Settings holds them as its
// levels (settings.js `hold`) and says which one is on screen (`showView`, `hideViews`). Skills never waits for a source
// or GitHub: it reads the local listing and the serialized lifecycle queue, and every owner action keeps its own words,
// confirmation and refusal. Its two columns (skill_columns.js), a removal that can be undone (skill_removal.js), Browse
// and Sources live in their own modules. What a view opens (`go`: a skill's own form, another view, Accounts,
// Permissions) lies over it, and Back returns to the control that was pressed.
import { extensionsOnScreen, paintExtensions, sayExtensions } from './service_facts.js';
import { bindMenu } from './ui_interactions.js';
import { captureQuestionPlace, openConfirmDialog } from './confirm_dialog.js';
import { showToast } from './toast.js';
import { fmt, tx } from './i18n.js';
import { apiClient, jsonPost, readStateJson, skillSourcesApi, withinRequestLifetime } from './api_client.js';
import {
    continuableReview, fillFindingsOnOpen, installedSkillCardElement, installedSkillModel, installedSkillRowKey, installedSourceLabel,
    observePurposeFolds, paintPageModuleCases, patchInstalledSkillEnrichment, renderInstalledSkillCard, skillReviewRequestKey,
    paintRequirementNotice, revealPublishReason,
} from './skill_card_renderer.js';
import { columnsHtml, createSkillColumns, sideOf, sidesHtml } from './skill_columns.js';
import { createSkillRemoval } from './skill_removal.js';
import { authorUnknown, createSkillBrowse, installedHere, offeredUpdate } from './skill_browse.js';
import { createSkillSources, unconfirmedHubRows } from './skill_sources_view.js';
import { openSkillDetailSheet } from './skill_detail_sheet.js';
import { readSignInStatus, SIGN_IN_STATUS_EVENT } from './skill_sign_in.js';
import { getContributions, isPlaceChange } from './contributions.js';
import { getHostModules } from './host_modules.js';
import {
    captureSkillQuestion, connectSkillTools, explainOfficialMark, openCompareDialog, openOfficialExplanation, openPublishDestinationDialog, openSkipReviewDialog, openUpdateDialog,
    updateWithoutReview,
} from './skill_dialogs.js';
import { grantItemLabel, manifestUnread, opensDetail, plural, popularityText, repoLabel, routeExternalLink, skillOfferChanged, skillTitle, sourceWords, versionText } from './skill_presentation.js';
import { runSkillPublishFlow } from './skill_publish_flow.js';
import { installedTime, modalSurfaces } from './ui_helpers.js';
import { errorWords } from './ui_primitives.js';
import { readConnectedServers } from './mcp_settings.js';
import { onSkillsRead, readSkills } from './settings_extension_forms.js';
import { applyStandingSnapshot, handleStandingToggle } from './skill_standing_tools.js';
import { SHELL_ICONS } from './page_icons.js';
import {
    blockingGrantItems, boundedText, emitSkillLifecycle, escapeHtmlAttr as escapeHtml, grantBlocks, renderSkillRepairPrompt,
    reviewTone, reviewReady,
} from './utils.js';

const LIFECYCLE_VISIBLE_STATUSES = new Set(['queued', 'running', 'failed']);
// What a job's name-level row says of itself while more than one installed folder uses the name, and once the page that
// read the job beside several folders lists fewer (the queue names no directory, so it cannot say which one it was for).
const SHARED_NAME_ATTEMPT = 'Latest attempt on this name. More than one installed folder uses it; this is not one of them.';
const SEEN_SHARED_ATTEMPT = 'Latest attempt on this name. It was seen while more than one installed folder shared the name, so it can’t say which folder it was for.';
const WORK_POLL_MS = 3000;
const REVIEW_POLL_MS = 15000;

// The band's end over a skill view: Update over Skills, Refresh over Browse and Sources, which read other places anew.
export const SKILLS_ACTIONS = '<button id="skills-update-all" class="btn btn-default btn-sm" hidden>Update</button><button id="skills-refresh" class="btn btn-default btn-sm" hidden>Refresh</button>';

// The three skill views, each a page of Settings with its own address: its search row over its own scroller.
const VIEWS = { 'extensions/skills': 'installed', 'extensions/browse': 'browse', 'extensions/sources': 'sources' };
const viewHtml = (path, title, chrome, panel) => `<section class="settings-live-page" data-settings-page="${path}" aria-label="${title}" tabindex="-1" hidden>${chrome}
            <div class="skills-scroll scroll-fade-y"><div class="skills-tab-panel" id="skills-pane-${VIEWS[path]}">${panel}</div></div></section>`;
export function skillsViewsTemplate() {
    return viewHtml('extensions/skills', 'Skills', `
            <div class="skills-search-chrome" data-chrome-pane="installed">
                <label class="ui-search skills-search">${SHELL_ICONS.search}<input type="search" id="skills-installed-search" placeholder="Find a skill" aria-label="Find a skill" autocomplete="off"></label>
                ${sidesHtml()}
            </div>`, `
                    <section id="skills-page-modules" class="ui-card skills-page-modules" aria-label="Needs you" hidden></section>
                    <div class="skills-list-state"><div id="skills-status" class="ui-status" role="status" aria-live="polite"></div>
                        <button type="button" class="btn btn-default btn-sm" id="skills-retry" hidden>Try again</button></div>
                    <div id="skills-org-requirements" hidden></div>
                    <div id="skills-list" class="skills-list" hidden>
                    ${columnsHtml()}</div>
                    <p id="skills-find-missed" class="skills-empty" hidden>No installed skill matches.</p>
                    <div id="skills-empty" class="skills-empty" hidden>
                        <p>No skills yet. Pick one in Browse, or ask Ouroboros: “find a skill for …”.</p>
                        <button type="button" class="btn btn-primary btn-sm" data-skills-goto="browse">Browse skills</button>
                    </div>
                `)
        + viewHtml('extensions/browse', 'Browse', '<div class="skills-search-chrome" data-chrome-pane="browse" id="skills-browse-chrome"></div>', '')
        + viewHtml('extensions/sources', 'Sources', '', '');
}

export function lifecycleEventsFromQueue(queueResp) {
    const events = Array.isArray(queueResp?.events) ? queueResp.events : [];
    const active = queueResp?.active;
    if (!active || typeof active !== 'object') return events;
    const activeId = String(active.id || '');
    const deduped = activeId
        ? events.filter((event) => String(event?.id || '') !== activeId)
        : events;
    return [...deduped, active];
}

/**
 * The listed row is an installed extension that is On and affirmatively ready: the host lists it loaded with the
 * reason `ready` (a recovered restart shows as `ready` too), and nothing waits on it or on a process to exit.
 * A script or instruction, a missing or unfamiliar reason, an Off or still-unhealthy row proves no recovery.
 */
export function listedReadyOn(skill, pageModules = {}) {
    if (!skill || skill.lifecycle_virtual || skill.identity_collision || skill.type !== 'extension') return false;
    if (skill.enabled !== true || skill.load_error || skill.live_loaded !== true || skill.live_reason !== 'ready') return false;
    if (Object.keys(skill.retained_companions || {}).length) return false;
    if ((skill.mcp_servers || []).some((server) => server.configured && (server.error || !server.listed))) return false;
    return !installedSkillModel(skill, { pageModules }).needs;
}

/**
 * Observation marks of the failed jobs of one accepted queue read, by the queue's own job id: an earlier mark carries
 * over, a job first seen failed takes `nextTick()` now. A job the queue no longer lists keeps nothing, and one with no
 * id has no identity to mark, so no later listing can be said to answer it.
 */
export function tickFailures(events, earlier, nextTick) {
    const ticks = new Map();
    for (const event of events) {
        const id = typeof event?.id === 'string' ? event.id : '';
        if (id && event.status === 'failed') ticks.set(id, earlier?.get(id) ?? nextTick());
    }
    return ticks;
}

/**
 * The job ids one accepted queue read lists in any visible status — queued, running or failed. The name-level
 * ambiguity ids are pruned by this, not by the failed marks: a job remembered while its name was listed for more
 * than one folder is still a visible record of the queue while it runs, and dropping it before it fails would
 * hand it to whichever folder is listed next.
 */
export function visibleJobIds(events) {
    const ids = new Set();
    for (const event of events) {
        const id = typeof event?.id === 'string' ? event.id : '';
        if (id && LIFECYCLE_VISIBLE_STATUSES.has(event.status)) ids.add(id);
    }
    return ids;
}

// The failed Enable jobs a listing has answered are kept by the queue's job id and nothing else, in this tab's
// sessionStorage: a reload still knows the answer while the queue lists the job. Every accepted queue read drops the ids it
// no longer lists as failed, so the copy never outgrows the queue (80 jobs). A store that refuses leaves them to this page.
// The jobs this page read while their name was listed for more than one folder — of any visible status, a job still
// queued or running included — are kept the same way, under a key of their own (they are shown, where the answered
// ones are hidden): the queue names no directory, so such a job is never given to a folder listed later, and a reload
// of this tab still knows it. An accepted queue read drops one of these ids once the queue lists it in no visible
// status at all; a job merely not failed yet is still listed, so it is not forgotten before it can fail. A page
// without that memory (a new tab, or storage that refuses) has only the queue and the listing it reads now, which
// cannot say which folder a job was for.
const ANSWERED_FAILURES_KEY = 'ouroboros.skills.answeredFailures';
const NAME_LEVEL_FAILURES_KEY = 'ouroboros.skills.nameLevelFailures';

const tabStore = (storage) => {
    try { return storage === undefined ? globalThis.sessionStorage || null : storage; } catch { return null; }
};

/** The job ids this tab kept under `key` (the answered ones); what is not a non-empty string is no id. */
export function readAnsweredFailures(storage, key = ANSWERED_FAILURES_KEY) {
    try {
        const ids = JSON.parse(tabStore(storage)?.getItem(key) || '[]');
        return new Set(Array.isArray(ids) ? ids.filter((id) => typeof id === 'string' && id) : []);
    } catch { return new Set(); }
}

export function writeAnsweredFailures(ids, storage, key = ANSWERED_FAILURES_KEY) {
    try {
        const store = tabStore(storage);
        if (ids.size) store?.setItem(key, JSON.stringify([...ids]));
        else store?.removeItem(key);
    } catch { /* full or refused: the answers last for this page only */ }
}

export const readNameLevelFailures = (storage) => readAnsweredFailures(storage, NAME_LEVEL_FAILURES_KEY);
export const writeNameLevelFailures = (ids, storage) => writeAnsweredFailures(ids, storage, NAME_LEVEL_FAILURES_KEY);

/**
 * The kept ids that stay: all of them while no queue read has been accepted (`marks` unknown), then only those the
 * accepted queue still marks — its failed-job ticks for the answered ids, its visibly listed job ids (any visible
 * status) for the name-level ones. A queue that could not be read takes none away.
 */
export function carryAnsweredFailures(ids, marks) {
    return new Set(marks ? [...ids].filter((id) => marks.has(id)) : ids);
}

/**
 * `answered(event)` says a failed job was settled earlier. It is asked of each failed job by its queue id alone, before
 * the join by name, so two directories of one name, or their order, never decide which row carries it.
 * `superseded(event, row)` is the caller's proof that a failed job has now been answered by a newer listing; it is asked
 * only of an ordinary failed job of a name listed once, so neither an ambiguous identity nor a name-level attempt ever
 * makes a new answer. The history entry stays in the queue, only the card stops carrying the failure. A job names no
 * directory: while more than one directory carries its name, it stands as its own placeholder row, never on one of them,
 * so the order of the listing decides nothing. `nameLevel(event, shared)` is the caller's memory of that (`shared`: the
 * name is listed more than once now), asked of every visible job, one still in flight included: a job remembered so
 * stays that placeholder when fewer directories are listed later — while it is still queued or running, and after it
 * fails — with words that no longer say two folders exist, and is never given to one of them, so it never sets a
 * listed row's toggle, busy state or error. No listed row can answer it, so it stays until a newer job of its name or
 * the queue's own eviction. With no memory a job is a placeholder only while `shared`.
 */
export function mergeLifecycleEvents(skills, events, { answered = null, superseded = null, nameLevel = null } = {}) {
    const out = skills.map((skill) => ({ ...skill }));
    const byName = new Map();
    // A null entry means there is no unique installed row for that name.
    for (const row of out) byName.set(row.name, byName.has(row.name) ? null : row);
    const processedTargets = new Set();
    for (const event of [...events].reverse()) {
        const name = event.target;
        if (!name) continue;
        const existing = byName.get(name);
        const shared = existing === null;
        const visible = LIFECYCLE_VISIBLE_STATUSES.has(event.status);
        // Remember every visible job, even one shadowed by an active or newer job of the same name.
        const attempt = visible && (Boolean(nameLevel?.(event, shared)) || shared);
        if (processedTargets.has(name)) continue;
        processedTargets.add(name);
        // A settled or answered newest job still takes the name; it does not expose older failures.
        if (!visible || (event.status === 'failed' && answered?.(event))) continue;
        if (existing && !attempt) {
            // The skill already has a real card: annotate it with the in-flight
            // transition so it shows "Turning off…" instead of a stale toggle
            // while the serialized lifecycle lane works through it.
            // Neither a shared name nor an attempt gets here, so neither is answered by a listed row: no row can say which
            // directory the job was for.
            if (event.status === 'failed' && superseded?.(event, existing)) continue;
            existing.lifecycle_status = event.status;
            existing.lifecycle_kind = event.kind || existing.lifecycle_kind || '';
            existing.lifecycle_message = event.message || '';
            existing.lifecycle_job_id = typeof event.id === 'string' ? event.id : '';
            existing.lifecycle_pending = event.status !== 'failed';
            existing.lifecycle_stale = event.stale === true;
            if (event.status === 'failed' && event.error) existing.lifecycle_error = event.error;
            continue;
        }
        // A queue-only record: its action, status and error. The queue's `source` is the caller, never the package's
        // origin, and nothing here is an installed version, review or grant, so none is invented.
        out.unshift({
            name,
            description: shared ? SHARED_NAME_ATTEMPT : attempt ? SEEN_SHARED_ATTEMPT : event.message || event.error || 'Skill lifecycle operation',
            load_error: event.status === 'failed' ? event.error : '',
            lifecycle_kind: event.kind || '',
            lifecycle_status: event.status,
            lifecycle_pending: event.status !== 'failed',
            lifecycle_error: event.error || '',
            lifecycle_virtual: true,
            ...(attempt ? { lifecycle_name_level: true } : {}),
        });
    }
    return out;
}

/** In-flight lifecycle work, newest event per skill (the Installed tab pill). */
export function inFlightCount(events) {
    const latestByTarget = new Map();
    const untargeted = [];
    for (const event of [...events].reverse()) {
        const target = event.target || '';
        if (!target) {
            untargeted.push(event);
            continue;
        }
        if (!latestByTarget.has(target)) latestByTarget.set(target, event);
    }
    return [...latestByTarget.values(), ...untargeted]
        .filter((event) => event.status === 'queued' || event.status === 'running').length;
}

function sortSkillsForDisplay(skills) {
    return [...skills].sort((a, b) => {
        if (a.lifecycle_virtual && !b.lifecycle_virtual) return -1;
        if (!a.lifecycle_virtual && b.lifecycle_virtual) return 1;
        return installedTime(b) - installedTime(a) || String(a.name || '').localeCompare(String(b.name || ''));
    });
}

/** «Update N» covers unmodified skills from trusted rows only (SPEC §7). */
export function updateAllCandidates(skills, sources = null) {
    const trust = new Map((sources || []).map((source) => [source.id, source.trust]));
    return skills.filter((skill) => {
        const install = skill.install;
        if (!install?.update_available?.digest || install.modified || install.base_known === false || install.withdrawn || skill.lifecycle_pending) return false;
        if (!installedSkillModel(skill).update) return false;  // the same change eligibility as its individual card
        if (install.basis !== 'trusted') return false;
        const rowTrust = trust.get(install.source?.id);
        return rowTrust === undefined || rowTrust === 'trusted';
    });
}

/**
 * Where a skill can be published (B10): back to where it came from (a hub entry
 * that points at its author's repository goes there), a git source the owner
 * added, or the public hub — its shared catalog, or, for a skill that came from
 * the hub, a new entry beside the original.
 */
export function publishDestinations(skill, sources = []) {
    const out = [];
    const origin = skill.install?.source;
    const originRow = sources.find((source) => source.id === origin?.id);
    const originKind = originRow?.kind || origin?.kind;
    const authorRepo = String(skill.install?.release?.repo || '');
    // A hub read from a folder of its repository takes no entries; its pointer entries still go to their authors.
    const folderHub = originKind === 'hub' && Boolean(originRow?.path);
    if (origin?.id && ['hub', 'git'].includes(originKind) && (authorRepo || !folderHub)) {
        out.push(authorRepo
            ? { value: `origin:${origin.id}`, repository: repoLabel(authorRepo), label: fmt('Back to {repository} — its author’s repository', { repository: repoLabel(authorRepo) }),
                detail: 'Suggest your changes to its author as a new version. The author decides.' }
            : { value: `origin:${origin.id}`, repository: repoLabel(originRow?.url || origin.url), label: fmt('Back to {source} — where it came from', { source: origin.name || originRow?.name }),
                detail: 'Suggest your changes as a new version. The maintainers decide.' });
    }
    // A view pinned to a commit, or to a tag named in full, never reads a publication (the host refuses both).
    for (const source of sources.filter((row) => row.kind === 'git' && !row.commit && !String(row.ref || '').startsWith('refs/tags/'))) {
        if (source.id === origin?.id) continue;
        out.push({ value: `source:${source.id}`, repository: repoLabel(source.url), label: fmt('{source} — your own source', { source: source.name }),
            detail: origin ? 'Publish your version now, under the same name, for your own installs.' : fmt('Publish now. Every Ouroboros that reads {source} gets it at once.', { source: source.name }) });
    }
    // The hub's two rows are one repository: a skill from it goes back as its origin, or beside it as a new skill.
    const community = sources.find((row) => row.kind === 'hub' && row.part === 'community');
    if (community && originKind === 'hub' && !folderHub) {
        out.push({ value: `new:${community.id}`, repository: repoLabel(community.url), label: fmt('{source} — as a new skill', { source: community.name }),
            detail: 'Ask to list it next to the original under another name.' });
    } else if (community) {
        out.push({ value: `source:${community.id}`, repository: repoLabel(community.url), label: fmt('{source} — share with everyone', { source: community.name }),
            detail: 'Ask to list it in the shared catalog. New skills and new authors are read by the maintainer first.' });
    }
    return out;
}

/** A chosen destination as the publish preflight and task carry it: `{source_id, mode}`. */
export function destinationFromChoice(value) {
    const [mode, sourceId] = String(value || '').split(':');
    if (!sourceId) return null;
    return { source_id: sourceId, mode: mode === 'origin' ? 'origin' : mode === 'new' ? 'new_entry' : 'entry' };
}

export function buildHealPrompt(skill) {
    const findings = Array.isArray(skill.review_findings) ? skill.review_findings : [];
    const diagnostics = {
        name: boundedText(skill.name, 200),
        source: boundedText(skill.source || 'unknown', 80),
        payload_root: boundedText(skill.payload_root || '', 300),
        type: boundedText(skill.type || 'unknown', 80),
        initial_enabled: Boolean(skill.enabled),
        content_hash: skill.content_hash || '',
        review_status: boundedText(skill.review_status || 'pending', 80),
        review_stale: Boolean(skill.review_stale),
        load_error: boundedText(skill.load_error || 'none', 2000),
        review_findings: findings.slice(0, 12).map((finding) => ({
            item: boundedText(finding.item || finding.check || finding.title || 'finding', 200),
            verdict: boundedText(finding.verdict || finding.severity || '', 80),
            reason: boundedText(finding.reason || finding.message || JSON.stringify(finding), 1200),
        })),
    };
    return renderSkillRepairPrompt(
        'Repair and run the installed Ouroboros skill selected in the Skills UI.',
        JSON.stringify(diagnostics, null, 2),
    );
}

// An act names the revision of the skill it was pressed on; where another copy stands by then, nothing is done.
const skillMoved = () => Object.assign(new Error(tx('The skill changed since it was shown here. Here it is as it stands now.')), { moved: true });

/** One act asked of the host: its answer, or its refusal in its words. A reply that never came, or came without a body to
 *  read, refuses nothing (`lost`): whether it was done, the listing says. */
async function postWithFeedback(url, body) {
    try {
        return await jsonPost(url, body || {}, { headers: { Prefer: 'respond-async' }, requireBody: true });
    } catch (error) {
        if (error.body?.code === 'revision_changed') throw skillMoved();
        if (error.status) throw error;
        throw Object.assign(new Error(tx(error.unreadable ? 'Not confirmed yet' : errorWords(error).text)), { lost: true });
    }
}

async function fetchSkills(signal) {
    const extResp = await readSkills({ signal });  // the list, the forms' titles and search hear the same answer
    if (!Array.isArray(extResp?.skills)) throw new Error(tx('Installed skills response is unavailable.'));
    return { skills: extResp.skills, live: extResp.live || {}, deployment: extResp.deployment || null };
}

export function initSkills(ctx = {}) {
    // Settings mounts the views and says which one is on screen; nothing below looks a node up before this.
    const { go, pages } = ctx.hold({ pagesHtml: skillsViewsTemplate(), actionsHtml: SKILLS_ACTIONS, dispose: () => destroy(),
        shows: (path) => (path ? showView(VIEWS[path]) : hideViews()) });
    const container = document.getElementById('skills-list');
    const status = document.getElementById('skills-status');
    const requirementsEl = document.getElementById('skills-org-requirements');
    const emptyEl = document.getElementById('skills-empty');
    const searchInput = document.getElementById('skills-installed-search');
    const retryBtn = document.getElementById('skills-retry');
    const refreshBtn = document.getElementById('skills-refresh');
    const updateAllBtn = document.getElementById('skills-update-all');
    const reviewingSkills = new Set();
    const repairingSkills = new Set();
    let activeTab = 'installed';
    let visible = false;
    let destroyed = false;
    let viewVisit = 0;
    const readView = () => visible && !destroyed ? viewVisit : null;  // a browser tab put away and shown again is the same visit
    let listingReadController = null;
    let requestedSkill = '', requestedService = '';  // a conversation's sign-in button names its service too
    let openRequest = 0;
    let snapshot = null;   // { rawSkills, live, queue, githubTokenConfigured }
    let undrawn = false;   // it was read for another surface, and the columns do not show it yet
    let signIn = null, signInFailed = false, signInRead = 0, signInAccepted = 0;  // read here for every page; `stale`: it could not be read again
    let installedFailed = false;
    let activeMenu = null;
    let sheet = null;
    let sheetPending = null;  // the pending install the open sheet describes: its row key and queue job
    let pollTimer = 0;
    let hintTimer = 0;
    let lastListingRead = 0;
    // The order of observations, not clocks. A snapshot carries the tick at which its queue first showed each failed
    // job (`failureTicks`) and the tick at which its listing request began (`listingTick`): only a listing begun after
    // the failure was seen can answer it. Both commit with the snapshot, so a queue read that is not accepted, or a
    // listing that never lands, leaves the visible snapshot's marks as they were.
    let readTick = 0;
    let listingReadState = 'idle';
    let pendingListingHint = null;
    let firstStartAsked = false;
    const contributions = getContributions();
    // The cases stand first on Skills whatever the listing or its search says (`paintPageModuleCases`).
    const onPageModuleFacts = () => {
        if (!destroyed) paintPageModuleCases(document.getElementById('skills-page-modules'), pageModuleFacts());
        if (destroyed || document.hidden || !snapshot) return;
        if (visible) paintInstalled();
        else paintExtensions();
    };
    const stopContributionFacts = contributions?.onChange?.(onPageModuleFacts);
    const stopHostFacts = getHostModules()?.onFactsChange?.(onPageModuleFacts);

    // ---- shared reads (Browse and Sources reuse them) -------------------------------------------
    const cache = { sources: null, sourcesValue: null, sourcesError: null, sourcesProblem: '', sourceSuggestions: [], catalog: null, catalogValue: null };
    const sourceSnapshot = () => ({ rows: cache.sourcesValue, error: cache.sourcesError, problem: cache.sourcesProblem, unusable: cache.sourcesUnusable });
    // Browse says how an entry installs from the shown catalog, not this list. The list can establish that the
    // source of an open offer was removed, in which case the sheet keeps its identity but withdraws its actions.
    function paintSourceFacts() {
        if (visible && activeTab === 'sources') sourcesView.repaint();
        browse.repaintSheet();
        paintExtensions();
    }
    const store = {
        // Arriving views join the place's read. An explicit refresh or write can supersede it.
        sources({ fresh = false, replace = false } = {}) {
            if (!replace && cache.sources) return cache.sources;
            if (!fresh && !replace && cache.sourcesValue && !cache.sourcesError) return Promise.resolve(cache.sourcesValue);
            const current = () => cache.sources === read && !destroyed;
            const read = skillSourcesApi.list().then((data) => {
                const list = Array.isArray(data) ? data : data?.sources;
                if (!Array.isArray(list)) throw new Error(tx('Skill sources response is unavailable.'));
                return { list, data };
            }).then(({ list, data }) => {
                if (current()) {
                    cache.sourcesValue = list;
                    cache.sourcesError = null;
                    cache.sourcesProblem = String(data?.problem || '');
                    cache.sourcesUnusable = Array.isArray(data?.unusable) ? data.unusable : [];
                    cache.sourceSuggestions = Array.isArray(data?.suggestions) ? data.suggestions : [];
                    paintSourceFacts();
                }
                return list;
            }, (error) => {
                if (current()) {
                    cache.sourcesError = error;
                    paintSourceFacts();
                }
                throw error;
            }).finally(() => { if (cache.sources === read) cache.sources = null; });
            return (cache.sources = read);
        },
        catalog({ refresh = false } = {}) {
            if (refresh || !cache.catalog) {
                cache.catalog = skillSourcesApi.catalog({ refresh }).then((data) => { cache.catalogValue = data; return data; })
                    .finally(() => { setTimeout(() => { cache.catalog = null; }, 0); });
            }
            return cache.catalog;
        },
    };
    const failureTick = (id) => (typeof id === 'string' && id ? snapshot?.failureTicks?.get(id) : undefined);
    const failureAnswered = (event) => event.kind === 'enable' && snapshot?.listingTick > (failureTick(event.id) ?? Infinity);
    // A job a fresh listing has once answered stays answered, by its queue id alone, while the queue still lists it: a
    // later, different fault of the same row (another companion stopping), a second directory taking the name, the order
    // of the two, or a reload of this tab must not bring the resolved Enable's error back. The ids are the snapshot's own,
    // so they live no longer than the failed jobs of the accepted queue read; this tab's sessionStorage keeps a copy.
    const answeredFailure = (event) => typeof event.id === 'string' && Boolean(snapshot?.answeredFailures?.has(event.id));
    // A new answer needs a listing begun after the failure was seen, and that listing's one row of the name ready and On.
    const supersededFailure = (event, row) => {
        if (!failureAnswered(event) || !listedReadyOn(row, pageModuleFacts())) return false;
        snapshot.answeredFailures.add(event.id);
        writeAnsweredFailures(snapshot.answeredFailures);
        return true;
    };
    // A job of any visible status this page reads while its name is listed for more than one folder names none of them,
    // now or later: its queue id is kept (as the answered ones are), so a folder listed afterwards is never given it —
    // neither its toggle and busy state while it runs, nor its error after it fails — and it stays its own row in a
    // later listing as in a reload of this tab. A job with no id has no identity to keep.
    const nameLevelAttempt = (event, shared) => {
        const ids = snapshot?.nameLevelFailures;
        if (!ids || typeof event.id !== 'string' || !event.id) return shared;
        if (shared) ids.add(event.id);
        return ids.has(event.id);
    };
    // What a snapshot keeps of the answered and the name-level ids (a first one starts from this tab's copy); a change
    // reaches the copy too.
    const carryAnswers = (ids, marks, write = writeAnsweredFailures) => {
        const kept = carryAnsweredFailures(ids, marks);
        if (kept.size !== ids.size) write(kept);
        return kept;
    };
    // Every row there is, as the listing has them; one whose removal waits or is on its way is marked: it is on no list and in
    // no count, and only the service it belongs to still holds its place (service_facts.js).
    const everyRow = () => {
        if (!snapshot?.rawSkills) return [];
        const ids = snapshot.nameLevelFailures;
        const size = ids.size;
        const rows = mergeLifecycleEvents(snapshot.rawSkills, lifecycleEventsFromQueue(snapshot.queue), {
            answered: answeredFailure, superseded: supersededFailure, nameLevel: nameLevelAttempt,
        });
        if (ids.size !== size) writeNameLevelFailures(ids);
        return rows.map((row) => (removal.gone(row.name) ? { ...row, leaving: true, lifecycle_kind: 'uninstall', lifecycle_pending: true } : row));
    };
    const projected = () => sortSkillsForDisplay(everyRow().filter((row) => !row.leaving));
    // A card carrying a failed Enable whose row, as listed, is ready, though no listing begun after the failure was
    // seen has answered it yet: one more read settles it. (`listed` is the row as the listing gave it: the card's own
    // failure would make its model ask for the owner.) A name-level attempt is no such card: no listed row answers it.
    const awaitsNewerListing = (card, listed, facts) => card.lifecycle_status === 'failed' && card.lifecycle_kind === 'enable'
        && !card.lifecycle_name_level && snapshot.listingTick <= (failureTick(card.lifecycle_job_id) ?? -Infinity) && listedReadyOn(listed, facts);
    const installedByName = () => (snapshot?.rawSkills ? new Map(projected().map((skill) => [skill.name, skill])) : null);
    // The catalog entry an installed skill came from (its author, full text), when the catalog was read. The
    // listing's `catalog_id` (`<source_id>/<name>`) is its own confirmation: a present id names that entry, null
    // says no entry is confirmed (a source re-bound elsewhere lends no details), and a listing without the field
    // keeps the source-and-name contract.
    const catalogEntry = (skill) => {
        const items = cache.catalogValue?.items || [];
        if (skill && skill.catalog_id !== undefined) return skill.catalog_id ? items.find((item) => item.id === skill.catalog_id) || null : null;
        return items.find((item) => item.source_id === skill?.install?.source?.id && item.name === skill?.name) || null;
    };
    // The full entry's address under the same rule; null reads nothing. A registry install has no entry to read back.
    const catalogDetailAddress = (skill) => {
        const origin = skill?.install?.source;
        if (origin?.kind === 'registry') return null;
        if (skill?.catalog_id === undefined) return origin?.id ? [origin.id, skill.name] : null;
        const [sourceId, ...name] = String(skill.catalog_id || '').split('/');
        return sourceId && name.length ? [sourceId, name.join('/')] : null;
    };
    const pageModuleFacts = () => getHostModules()?.pageModuleFacts?.() || { faults: contributions?.faults?.() || [], held: [] };
    const cardOptions = () => ({ githubTokenConfigured: snapshot?.githubTokenConfigured, pageModules: pageModuleFacts(), signIn,
        contributionVisibility: (name) => contributions?.visibilityForSkill?.(name) || [] });
    // Every page accepts a single status view; a late earlier read cannot replace a newer one. One that could not be read
    // leaves the accounts last known, which then ask for nothing.
    async function reloadSignIn({ signal } = {}) {
        const read = ++signInRead, dropped = () => destroyed || signal?.aborted;
        const heard = (status, failed) => {
            signInAccepted = read;
            [signIn, signInFailed] = [status, failed];
            if (!failed) window.dispatchEvent(new CustomEvent(SIGN_IN_STATUS_EVENT, { detail: status }));
            if (snapshot) paintInstalled(); else paintExtensions();
        };
        let data;
        try { data = await readSignInStatus({ signal }); } catch (error) {
            if (!dropped() && read > signInAccepted) heard(signIn && { ...signIn, stale: true }, true);
            throw error;
        }
        if (dropped()) return null;
        if (read < signInAccepted) return signIn;
        heard(data, false);
        return data;
    }

    // What every other page says of the installed skills (service_facts.js), from reads already made (never a read of its own).
    function sectionFacts() {
        const rows = everyRow(), needs = rows.filter((skill) => !skill.leaving && modelOf(skill).needs);
        return {
            skills: snapshot?.rawSkills ? rows.filter((skill) => !skill.lifecycle_virtual) : null,
            signIn,
            signInFailed,
            catalog: cache.catalogValue?.items?.length ?? null,
            installedFailed,
            needs: needs.length,
            needsOff: needs.filter((skill) => sideOf(skill) === 'off').length,  // of these, in the column of what is off
            working: inFlightCount(lifecycleEventsFromQueue(snapshot?.queue)),
            sources: Array.isArray(cache.sourcesValue) ? cache.sourcesValue.length : null,
            sourcesFailed: Boolean(cache.sourcesError),
        };
    }

    // ---- Installed view -------------------------------------------------------------------------
    const modelOf = (skill) => installedSkillModel(skill, { pageModules: pageModuleFacts(), signIn });
    const columns = createSkillColumns({ list: container, strip: document.getElementById('skills-sides'), search: searchInput,
        missed: document.getElementById('skills-find-missed'), modelOf,
        html: (skill) => renderInstalledSkillCard(skill, reviewingSkills, repairingSkills, snapshot.live, cardOptions()),
        element: (skill) => installedSkillCardElement(document, skill, reviewingSkills, repairingSkills, snapshot.live, cardOptions()),
        patch(card, skill) {
            const menu = activeMenu?.card === card ? activeMenu : null;
            patchInstalledSkillEnrichment(card, skill, reviewingSkills, repairingSkills, snapshot.live, cardOptions(), menu ? menu.popover : card);
            menu?.binding.reposition();  // a reason that came or went
        },
        leaving(card) {
            if (activeMenu?.card !== card) return false;
            const held = activeMenu.popover.contains(document.activeElement);
            closeMenus();
            return held;
        } });
    const removal = createSkillRemoval({ repaint: paintInstalled, read: readRows, foot: container.closest('.section-shell'),
        forget(name) { if (snapshot?.rawSkills) snapshot.rawSkills = snapshot.rawSkills.filter((skill) => skill.name !== name); },
        land(name) {
            const card = columns.card(name) || columns.heir(name), at = document.activeElement;
            card?.scrollIntoView({ block: 'nearest' });
            if (at && at !== document.body && !at.closest('.toast')) return;
            (card?.querySelector('.skills-card-name') || container.closest('[data-settings-page]')).focus({ preventScroll: true });
        } });

    function paintChrome() {
        const count = snapshot?.rawSkills ? updateAllCandidates(projected(), cache.sourcesValue).length : 0;
        refreshBtn.hidden = activeTab === 'installed';  // Skills reads its list as it is shown and after every change
        updateAllBtn.hidden = !(activeTab === 'installed' && count);
        updateAllBtn.textContent = `Update ${count}`;
        updateAllBtn.setAttribute('aria-label', `Update ${plural(count, 'trusted skill')}`);
        // Work in flight and what needs the owner are said by the Skills row of Extensions.
        paintExtensions();
    }

    function paintInstalled({ replace = false } = {}) {
        if (!snapshot?.rawSkills || destroyed) return;
        const skills = projected();
        undrawn = false;
        if (replace) closeMenus();
        emptyEl.hidden = skills.length > 0;
        paintRequirementNotice(requirementsEl, snapshot.deployment);  // a missing required package has no card
        paintChrome();
        columns.paint(skills, { replace });
        retirePendingSheet(skills);
        browse?.repaintStates();
        if (visible && activeTab === 'sources') sourcesView.repaintInstalledCounts();  // Built in counts the installed list
        schedulePoll();
    }

    // The preview of a queue-only install describes one queue job. The repaint whose rows no longer show that same job
    // as a pending install (failed, replaced, gone, or now a listed skill) closes it; focus then follows its binder to the
    // title this row key has now (`titleOf` in openInstalledSheet), if one is shown.
    function newestJobId(name) {
        const id = lifecycleEventsFromQueue(snapshot?.queue).filter((event) => event.target === name).pop()?.id;
        return typeof id === 'string' ? id : '';
    }
    function retirePendingSheet(rows) {
        if (!sheet || sheet.closed || !sheetPending) return;
        const row = rows.find((skill) => installedSkillRowKey(skill) === sheetPending.key);
        if (row?.lifecycle_virtual && opensDetail(row) && newestJobId(row.name) === sheetPending.job) return;
        sheet.close();
    }

    function clearListingTimers() {
        clearTimeout(pollTimer);
        clearTimeout(hintTimer);
        hintTimer = 0;
    }

    // The rows of Extensions and the views share one read. Refresh supersedes an older read; a hint (a change, the tab shown
    // again, the socket reopened) is read once, for both alike, after the read on its way has answered (`scheduleHintRead`).
    let listingOnWay = null;
    // The listing is wanted while a skill view or the page with their rows is on screen.
    const needsListing = () => !destroyed && !document.hidden && (visible || extensionsOnScreen());
    // The line over the list: what a read is doing or could not do, and then the way to read again beside it.
    function sayRead(tone, text, retry = false) {
        const held = !retry && document.activeElement === retryBtn;
        status.dataset.tone = tone;
        status.textContent = text;
        retryBtn.hidden = !retry;
        if (held) container.closest('[data-settings-page]').focus({ preventScroll: true });
    }
    const sayLoading = () => sayRead('muted', 'Loading installed skills…');
    function readInstalled({ quiet = false, join = false } = {}) {
        if (join && listingOnWay) {
            if (!quiet && !snapshot) sayLoading();
            return listingOnWay;
        }
        const read = readListing({ quiet });
        const settled = listed => {
            if (listingOnWay !== read) return;
            listingOnWay = null;
            if (listed) revealRequestedSkill();
            requestedSkill = requestedService = '';  // a failure or an absent skill ends the request too
        };
        listingOnWay = read;
        read.then(settled, () => settled(false));
        return read;
    }

    async function readListing({ quiet = false } = {}) {
        if (destroyed) return;
        clearListingTimers();
        const hint = pendingListingHint;
        // A new listing reads its own optional facts; it does not leave the previous reads in flight.
        listingReadController?.abort();
        const controller = listingReadController = new AbortController();
        listingReadState = 'pending';
        const current = () => controller === listingReadController && !destroyed;
        const earlierTicks = snapshot?.failureTicks;
        const next = { rawSkills: null, live: {}, queue: snapshot?.queue || null, failureTicks: earlierTicks, visibleIds: snapshot?.visibleIds, githubTokenConfigured: snapshot?.githubTokenConfigured };
        const optional = { state: 'loading', queue: 'loading', signIn: 'loading' };
        const showReads = () => {
            // Optional facts describe the new list only after it has been published.
            if (!current() || snapshot !== next) return;
            const notes = Object.entries(optional).filter(([, value]) => value === 'failed')
                .map(([name]) => ({ state: 'Skill settings', queue: 'Lifecycle progress', signIn: 'Sign-ins' })[name]);
            sayRead(notes.length ? 'warn' : 'muted', notes.length ? `${notes.join(' and ')} could not be refreshed; earlier facts are kept.` : '', notes.length > 0);
        };
        readStateJson({ signal: controller.signal }).then((data) => {
            if (!current()) return;
            const ok = typeof data?.github_token_configured === 'boolean';
            optional.state = ok ? 'ready' : 'failed';
            if (ok) next.githubTokenConfigured = data.github_token_configured;
            if (snapshot === next) paintInstalled();
            showReads();
        }, () => { if (current()) { optional.state = 'failed'; showReads(); } });
        // Skills' service sign-ins; unread statuses keep the last known values.
        reloadSignIn({ signal: controller.signal }).then(() => { optional.signIn = 'ready'; }, () => { if (current()) { optional.signIn = 'failed'; showReads(); } });
        apiClient.skillLifecycleQueue({ signal: controller.signal }).then((data) => {
            if (!current()) return;
            const ok = Array.isArray(data?.events) || (data?.active && typeof data.active === 'object');
            optional.queue = ok ? 'ready' : 'failed';
            if (ok) {
                const events = lifecycleEventsFromQueue(data);
                const connected = (job) => job?.kind === 'connect_mcp' && job.status === 'succeeded';
                const previous = lifecycleEventsFromQueue(next.queue).filter(connected);
                const justConnected = events.some((job) => connected(job) && !previous.some((old) => old.id === job.id));
                next.queue = data;
                next.failureTicks = tickFailures(events, earlierTicks, () => ++readTick);
                next.visibleIds = visibleJobIds(events);
                if (next.answeredFailures) next.answeredFailures = carryAnswers(next.answeredFailures, next.failureTicks);
                // The ambiguity ids follow the queue's visible records, not its failed ones: a job still in flight is still listed.
                if (next.nameLevelFailures) next.nameLevelFailures = carryAnswers(next.nameLevelFailures, next.visibleIds, writeNameLevelFailures);
                if (justConnected) readConnectedServers();
            }
            if (snapshot === next) paintInstalled();
            showReads();
        }, () => { if (current()) { optional.queue = 'failed'; showReads(); } });
        if (!quiet && !snapshot) sayLoading();
        try {
            const listingTick = ++readTick;
            const primary = await withinRequestLifetime(fetchSkills, { signal: controller.signal });
            if (!current()) return;
            next.listingTick = listingTick;
            next.rawSkills = primary.skills;
            next.live = primary.live;
            next.deployment = primary.deployment;
            lastListingRead = Date.now();
            listingReadState = 'idle';
            if (pendingListingHint === hint) pendingListingHint = null;
        } catch (err) {
            if (!current()) return;
            listingReadState = 'failed';
            installedFailed = true;
            paintExtensions();
            emptyEl.hidden = true;
            const reason = err?.name === 'StateReadEnded' && err.reason === 'expired' ? tx('the request took too long') : err.message || err;
            sayRead('danger', fmt(snapshot ? 'Couldn’t refresh installed skills: {reason}. Showing the previous list.' : 'Couldn’t refresh installed skills: {reason}.', { reason }), true);
            // New hints get their one trailing read even if the primary stalled. An old, unanswered hint
            // still retries at the slower failure cadence, not in a tight loop.
            if (pendingListingHint !== hint) scheduleHintRead();
            schedulePoll();
            return;
        }
        const firstPaint = !snapshot;
        take(next);
        paintInstalled({ replace: firstPaint });
        showReads();
        scheduleHintRead();
        return true;
    }

    function take(next) {
        // Decisions already made carry over while no accepted queue read has dropped their job — from the failed marks for
        // the answers, from the visible ones for the ambiguity, so a job still in flight is not forgotten before it can
        // fail. A first snapshot starts from this tab's copy: a reload does not bring back a failure a listing once
        // answered, nor move an attempt seen beside two folders onto the one left.
        next.answeredFailures = carryAnswers(snapshot?.answeredFailures ?? readAnsweredFailures(), next.failureTicks);
        next.nameLevelFailures = carryAnswers(snapshot?.nameLevelFailures ?? readNameLevelFailures(), next.visibleIds, writeNameLevelFailures);
        snapshot = next;
        installedFailed = false;
    }

    // There is one list of what is installed: while no page of Extensions reads it, an answer the list of Settings or another
    // page asked for stands here too, and is drawn as Skills comes on screen.
    const stopListing = onSkillsRead((data) => {
        if (destroyed || visible || extensionsOnScreen() || !Array.isArray(data?.skills)) return;
        take({ queue: null, ...snapshot, rawSkills: data.skills, live: data.live || {}, deployment: data.deployment || null });
        undrawn = true;
        paintExtensions();
    });

    function scheduleHintRead() {
        const canRead = () => needsListing() && listingReadState !== 'pending';
        // The first hint owns the deadline; newer hints cannot supersede an active read.
        if (!pendingListingHint || hintTimer || !canRead()) return;
        hintTimer = setTimeout(() => {
            hintTimer = 0;
            if (canRead()) readInstalled({ quiet: true });
        }, 300);
    }

    // Local progress only: pending work or a listing hint not yet covered by a successful read.
    function schedulePoll() {
        clearTimeout(pollTimer);
        if (destroyed || !visible || document.hidden || listingReadState === 'pending' || (!snapshot && !pendingListingHint)) return;
        const working = inFlightCount(lifecycleEventsFromQueue(snapshot?.queue)) > 0;
        const listingTools = snapshot?.rawSkills?.some((skill) => (skill.mcp_servers || [])
            .some((server) => server.configured && !server.listed && !server.error));
        const rows = projected();
        const reviewing = reviewingSkills.size > 0 || rows.some((skill) => {
            const model = installedSkillModel(skill);
            return model.reviewing || model.reviewingEarlier;
        });
        const exiting = snapshot?.rawSkills?.some((skill) => Object.keys(skill.retained_companions || {}).length);
        const listed = new Map((snapshot?.rawSkills || []).map((skill) => [skill.name, skill]));
        const facts = pageModuleFacts();
        const confirming = rows.some((row) => awaitsNewerListing(row, listed.get(row.name), facts));
        if (!pendingListingHint && !working && !reviewing && !listingTools && !exiting && !confirming) return;
        const retrying = listingReadState === 'failed';
        pollTimer = setTimeout(async () => {
            if (destroyed || !visible || document.hidden) return;
            if (retrying || pendingListingHint || working || listingTools || confirming || Date.now() - lastListingRead >= REVIEW_POLL_MS) {
                await readInstalled({ quiet: true });
            } else schedulePoll();
        }, retrying ? REVIEW_POLL_MS : WORK_POLL_MS);
    }

    // ---- menus and the Official mark ------------------------------------------------------------
    function closeMenus(options = {}) { activeMenu?.binding.close(options); }

    function openSkillMenu(trigger) {
        if (activeMenu?.trigger === trigger) { closeMenus({ restoreFocus: true }); return; }
        closeMenus();
        const owner = trigger.closest('.skills-card-menu');
        const popover = owner?.querySelector('.skills-card-menu-dialog');
        if (!popover) return;
        popover.classList.add('ui-popup');
        document.body.appendChild(popover);
        trigger.focus({ preventScroll: true });  // The engine refocuses what was focused at show(); WebKit does not focus a pressed button.
        popover.show();
        trigger.setAttribute('aria-expanded', 'true');
        popover.addEventListener('click', onClick);
        const binding = bindMenu(popover, { anchor: trigger, onClose: () => {
            popover.removeEventListener('click', onClick);
            popover.close();
            if (owner.isConnected) owner.appendChild(popover);
            else popover.remove();
            trigger.setAttribute('aria-expanded', 'false');
            activeMenu = null;
        } });
        activeMenu = { trigger, binding, popover, card: trigger.closest('.skills-card') };
    }

    // ---- owner actions on installed skills ------------------------------------------------------
    async function currentSkill(name, browseItem = null) {
        const { skills } = await fetchSkills();
        const skill = skills.find((item) => item.name === name);
        if (!skill || (browseItem && !installedHere(browseItem, skill) && !authorUnknown(browseItem, skill))) throw new Error(tx('Skill not found in the current list.'));
        return skill;
    }

    async function requestMissingKeyGrants(name, items, expectedContentHash, ask, enableAfterGrant = false) {
        const cleanItems = (items || []).map((k) => String(k || '').trim()).filter(Boolean);
        if (!cleanItems.length) return null;
        const revision = expectedContentHash || (await currentSkill(name)).content_hash;
        if (!revision) throw new Error(tx('Skill revision is unavailable. Try again.'));
        const ok = await ask({
            title: fmt('Grant access to {name}', { name }), composed: true,
            body: [fmt('Let {name} use these keys and permissions?', { name }), cleanItems.map(grantItemLabel).join('\n'), tx('Only grant access to skills you trust.')].join('\n\n'),
            confirmLabel: tx('Grant access'),
        });
        if (!ok) throw Object.assign(new Error(tx('Skill grant cancelled.')), { cancelled: true, stale: ok === null });
        // The desktop shell asks once more in a native dialog it owns.
        const nativeApi = window.pywebview?.api;
        // A named bridge capability opts in; older UI calling the old method still gets a terminal result.
        const result = nativeApi?.request_skill_key_grant_with_job
            ? await nativeApi.request_skill_key_grant_with_job(name, cleanItems, enableAfterGrant)
            : nativeApi?.request_skill_key_grant
                ? await nativeApi.request_skill_key_grant(name, cleanItems)
                : await apiClient.skillGrants(name, cleanItems, revision, enableAfterGrant);
        if (!result?.ok) throw new Error(result?.error || tx('Skill grant was cancelled.'));
        return result;
    }

    // The listing read anew for an act that has to know where a skill stands; null when it could not be read. A read begun
    // meanwhile takes this one's place, and its answer is the one waited for.
    async function readRows() {
        for (let read = readInstalled({ quiet: true }); read; read = listingOnWay) if (await read) return sectionFacts().skills;
        return null;
    }

    // A slow owner action answers its running job: the toast is the job's own message, the card follows the queue.
    // `say` is the press's own notice (toast.js `modalNotice`): a press in Browse's detail sheet is answered in the sheet.
    function stillWorking(name, result, say = showToast) {
        if (!result?.pending) return false;
        say(fmt('{name}: {state} It finishes in the background; you can leave this page.', { name, state: result.message || { own: 'still working…' } }), 'muted');
        readInstalled({ quiet: true });
        return true;
    }

    const missingGrantItems = (grants) => [...(grants.missing_keys || grants.requested_keys || []), ...(grants.missing_permissions || grants.requested_permissions || [])];

    // On names the revision it was pressed on (`shown`). Off names none: it starts nothing, and a skill that writes into its own
    // folder, a new revision every time, is stopped by it all the same.
    async function toggleSkillEnabled(name, wantsEnabled, say = showToast, shown = '') {
        void removal.send();
        const result = await postWithFeedback(`/api/skills/${encodeURIComponent(name)}/toggle`, { enabled: wantsEnabled, ...(shown && { expected_content_hash: shown }) });
        if (stillWorking(name, result, say)) return result;
        const failed = result.extension_action === 'extension_load_error';
        say(fmt(`{name} ${wantsEnabled ? 'is on' : 'is off'}${failed ? ' — it couldn’t start' : ''}`, { name }), failed ? 'warn' : 'ok');
        emitSkillLifecycle(wantsEnabled ? 'enable' : 'disable', name, result);
        return result;
    }

    // The server's typed refusal says why a skill cannot turn on; nothing is pre-judged here but that it is still the one
    // shown (`shown`, its revision): nothing is asked for another.
    async function turnOn(name, browseItem = null, say = showToast, ask = captureSkillQuestion(readView), shown = shownRevision(name)) {
        void removal.send();
        const skill = await currentSkill(name, browseItem);
        if (shown && skill.content_hash !== shown) throw skillMoved();
        if (grantBlocks(skill)) {  // only access the host says stops it asks for a grant first
            const granted = await requestMissingKeyGrants(name, blockingGrantItems(skill.grants || {}), skill.content_hash, ask, true);
            if (stillWorking(name, granted, say)) return granted;  // its single job also owns the requested Enable
            if (granted?.setup_error) throw new Error(fmt('Access granted, but {problem}', { problem: granted.setup_error }));
            if (granted?.enabled === true) {
                say(fmt('{name} is on', { name }), 'ok');
                emitSkillLifecycle('enable', name, granted);
                return granted;
            }
        }
        return toggleSkillEnabled(name, true, say, skill.content_hash);
    }

    /** A new review of the current bytes, or (`body`: `SkillReviewRequest`) the continuation of a stopped one. */
    async function reviewInBackground(name, body = {}) {
        const key = skillReviewRequestKey(name, body.review_reference?.content_hash || shownSkill(name)?.content_hash);
        if (reviewingSkills.has(key)) return null;
        reviewingSkills.add(key);
        paintInstalled();
        try {
            showToast(fmt('Requesting a review of {name}…', { name }), 'muted');
            const result = await postWithFeedback(`/api/skills/${encodeURIComponent(name)}/review`, body);
            const findings = result.findings?.length ?? 0;
            showToast(fmt(`{name}: review ${result.status}${findings ? ` ({n} ${findings === 1 ? 'finding' : 'findings'})` : ''}${result.error ? ' — {error}' : ''}`,
                { name, n: findings, error: result.error }), reviewTone(result.status, result.error));
            emitSkillLifecycle('review', name, result);
            return result;
        } finally {
            reviewingSkills.delete(key);
        }
    }

    async function attest(name, browseItem, say = showToast, ask) {
        const skill = await currentSkill(name, browseItem);
        if (!skill.content_hash) throw new Error(tx('Skill revision is unavailable. Try again.'));
        const blocked = skill.review_status === 'blockers' && !reviewReady(skill);
        // Use the catalog's author from the host's cache.
        if (skill.install?.source?.id && !catalogEntry(skill)) await store.catalog().catch(() => null);
        const ok = await ask({ name, sourceName: installedSourceLabel(skill), owner: catalogEntry(skill)?.owner || '',
            permissions: skill.permissions || [], label: blocked ? 'Turn on anyway' : 'Skip review' }, openSkipReviewDialog);
        if (ok !== true) return false;
        if (browseItem) await currentSkill(name, browseItem);
        // Skip review skips only the model review: the deterministic file check still runs server-side.
        const result = await postWithFeedback(`/api/owner/skills/${encodeURIComponent(name)}/attest-review`, { expected_content_hash: skill.content_hash });
        if (stillWorking(name, result, say)) return true;
        say(fmt(blocked ? '{name}: turned on anyway. Your choice is recorded.' : '{name}: review skipped. Your choice is recorded.', { name }), 'warn');
        emitSkillLifecycle('attest_review', name, result);
        return true;
    }

    async function repair(name, ask) {
        if (repairingSkills.has(name)) return false;
        const skill = await currentSkill(name);
        const ok = await ask({
            title: fmt('Ask Ouroboros to fix {name}?', { name }),
            body: fmt('Ouroboros starts a task to fix {name}, reviews the result, turns it on when it is ready and tests it. The fixed skill counts as changed here. If the task cannot start, chat says why.', { name }),
            confirmLabel: 'Ask Ouroboros',
        });
        if (!ok) return false;
        repairingSkills.add(name);
        paintInstalled();
        try {
            await postWithFeedback('/api/command', {
                cmd: buildHealPrompt(skill),
                task_constraint: { mode: 'normal', skill_name: skill.name || name, payload_root: skill.payload_root || '', allow_enable: false, allow_review: true },
                visible_task_id: `skill_repair_${name}`,
                // The press is my human's request; the prompt above is the host's words, not theirs (#2778).
                ui_control: { name: 'skill_repair' },
            });
            showToast(fmt('{name}: Ouroboros is on it — see chat', { name }), 'ok');
            emitSkillLifecycle('repair', name);
            if (typeof ctx.showPage === 'function') ctx.showPage('chat');
        } finally {
            repairingSkills.delete(name);
        }
        return true;
    }

    async function updateSkill(name, skipReview, browseItem, say = showToast, ask) {
        const skill = await currentSkill(name, browseItem);
        if (skipReview) {
            const result = await updateWithoutReview(skill, { dialog: ask });
            if (!result) return false;
            say(fmt('{name}: updating to {version} without review', { name, version: skill.install.update_rejected.version }), 'warn');
            emitSkillLifecycle('update', name, result);
            return true;
        }
        const update = browseItem ? offeredUpdate(browseItem, skill) : skill.install?.update_available;
        if (update?.digest === undefined) throw new Error(tx('No update is waiting for this skill.'));  // a registry's is ''
        let mode = 'replace';
        // A copy changed here, or one whose original or author is unknown, asks what to keep (SPEC §7, A03).
        if (skill.install?.modified || skill.install?.base_known === false || update.unsigned) {
            mode = await ask({
                name, sourceName: installedSourceLabel(skill), update,
                installedVersion: skill.install.release?.version, currentVersion: skill.version, modified: Boolean(skill.install.modified),
                baseKnown: skill.install.base_known !== false, editedByOwner: skill.review_gate?.blocking_reason === 'owner_edit',
            }, openUpdateDialog);
            if (!mode) return false;
            if (browseItem) {
                const latest = await currentSkill(name, browseItem);
                if (!offeredUpdate(browseItem, latest)) {
                    throw new Error(tx('No update is waiting for this skill.'));
                }
            }
        }
        // The host refuses when the candidate or the local files changed since this card was read.
        const result = await skillSourcesApi.updateSkill(name, mode, update.digest, skill.content_hash || '', { author: update.author, version: update.digest ? '' : update.version });
        const version = versionText(update.version);
        const words = { replace: version ? '{name}: updating to {version}' : '{name}: updating to the newest version', keep: version ? '{name}: you keep your version; {version} isn’t offered again' : '{name}: you keep your version; this version isn’t offered again',
            merge: result?.base_available === false ? '{name}: Ouroboros is merging your changes into the update without the original version — see chat' : '{name}: Ouroboros is updating it and keeping your changes — see chat' };
        say(fmt(words[mode] || '{name}: updated', { name, version }), 'ok');
        emitSkillLifecycle('update', name, result);
        return true;
    }

    async function deleteLocal(name, payloadRoot, ask) {
        const skill = await currentSkill(name);
        if (!skill.content_hash) throw new Error(tx('Skill revision is unavailable. Try again.'));
        const ok = await ask({
            title: fmt('Delete {name}?', { name }),
            body: fmt(skill.published ? '{name} was made on this computer, so deleting it can’t be undone.' : '{name} was made on this computer and isn’t published anywhere, so deleting it can’t be undone.', { name }),
            details: { summary: 'Show the folder', rows: [{ label: 'Folder', value: `data/${payloadRoot || skill.payload_root}`, authored: true }] },
            confirmLabel: 'Delete', danger: true,
        });
        if (!ok) return false;
        const result = await apiClient.deleteSkill(name, payloadRoot || skill.payload_root, skill.content_hash);
        if (stillWorking(name, result)) return true;
        showToast(fmt(result.ok ? '{name} deleted' : '{name}: delete failed — {error}', { name, error: result.error }), result.ok ? 'ok' : 'danger');
        if (result.ok) emitSkillLifecycle('delete', name, result);
        return true;
    }

    async function publish(name, ask) {
        const skill = installedByName()?.get(name) || await currentSkill(name);
        const sources = await store.sources().catch(() => []);
        const choices = publishDestinations(skill, sources);
        const choice = await ask({ name, choices, changed: Boolean(skill.install) }, openPublishDestinationDialog);
        if (!choice) return false;
        const destination = destinationFromChoice(choice.value);
        const outcome = await runSkillPublishFlow(name, { destination, privateRepository: choice.private, dialogImpl: captureSkillQuestion(readView) });
        if (!outcome.started) return false;
        showToast(fmt('{name}: publication task {task} started — see chat', { name, task: outcome.task?.task_id || '' }), 'ok');
        emitSkillLifecycle('submit_hub', name);
        if (typeof ctx.showPage === 'function') ctx.showPage('chat');
        return true;
    }

    // The skill as its card shows it: an act names the revision and the record the owner saw, never a newer one. A name two
    // folders share is no one skill's.
    const shownSkill = (name) => (snapshot?.rawSkills || []).find((item) => item.name === name) || null;
    const shownRevision = (name) => { const skill = shownSkill(name); return (!skill?.identity_collision && skill?.content_hash) || ''; };

    async function forgetPublication(name, ask) {
        const skill = shownSkill(name) || await currentSkill(name);
        const ok = await ask({
            title: fmt('Forget the publication record of {name}?', { name }),
            body: 'This forgets only this computer’s note of what was sent; the request stays on GitHub.',
            confirmLabel: 'Forget the record',
        });
        if (!ok) return false;
        await postWithFeedback(`/api/skills/${encodeURIComponent(name)}/publication/clear`, { expected_published: skill.published || {} });
        showToast(fmt('{name}: publication record forgotten', { name }), 'ok');
        return true;
    }

    function openFindings(name) {
        // An attempt beside the folder of its name has no Details: the folder's card is the one that opens.
        const details = columns.card(name)?.querySelector('.skills-details');
        if (!details) return;
        details.open = true;
        if (installedByName()?.get(name)?.install?.update_rejected) {
            const history = details.querySelector('.skills-review-history');
            if (history) history.open = true;
        }
        const findings = details.querySelector('[data-skill-findings]');
        if (findings) findings.open = true;
        (findings || details).scrollIntoView({ block: 'nearest' });
    }

    function openInstalledSheet(name, opener, ask = null) {
        const card = opener && (opener.closest('.skills-card') || (activeMenu?.popover.contains(opener) && activeMenu.card));
        const key = card ? card.dataset.skillRow || card.dataset.skill : name;
        const skill = projected().find((row) => installedSkillRowKey(row) === key);
        if (!skill || !opensDetail(skill)) return;
        // What it can use is this loaded row's parsed manifest and grants, never the catalog's entry; a pending install, or
        // a folder whose manifest was not read, declares nothing we may state.
        const access = skill.lifecycle_virtual || manifestUnread(skill) ? null
            : { permissions: skill.permissions || [], needs_keys: skill.grants?.requested_keys || [] };
        const entry = catalogDetailAddress(skill);
        const expected = { id: entry?.join('/'), source_key: skill.source_key, version: skill.version,
            digest: skill.content_hash || (skill.install?.modified === false ? skill.install.release?.digest : '') || '' };
        // The catalog address is not a release pin. Borrow its optional prose only for the installed files that were
        // clicked. Legacy listings without a source key or digest can still use matching address and version.
        const matchesRelease = (offer) => Boolean(access && expected.id && offer?.id === expected.id
            && !skillOfferChanged(expected, offer)
            && (expected.source_key === undefined || (expected.source_key && offer.source_key === expected.source_key))
            && (expected.digest ? offer.digest === expected.digest : (expected.source_key === undefined
                && skill.install?.modified !== true && expected.version && offer.version === expected.version)));
        const cached = catalogEntry(skill);
        const item = {
            ...(matchesRelease(cached) ? cached : {}), id: expected.id || `installed/${name}`,
            source_id: entry?.[0] || skill.install?.source?.id || '', source_name: installedSourceLabel(skill),
            name, title: skillTitle(skill), description: skill.description || '', version: skill.version, digest: expected.digest,
            official: Boolean(skill.install?.official), category: skill.category || [],
        };
        sheet?.close();
        // A queue-only install's title may be replaced while its preview is open, so closing returns to the title this row
        // key has then (shown, never a hidden card or another key's); the job's own id says when it stops being this one.
        const pendingKey = skill.lifecycle_virtual ? installedSkillRowKey(skill) : '';
        const job = pendingKey ? newestJobId(name) : '';
        const titleOf = () => { const listed = columns.byKey(pendingKey); return listed && !listed.hidden ? listed.querySelector('.skills-card-name') : null; };
        sheet = openSkillDetailSheet({
            item, installed: skill, returnFocus: pendingKey ? titleOf : opener, access, signIn: { status: signIn, reload: reloadSignIn, open: opener, ask },
            readDetail: entry ? ({ signal } = {}) => skillSourcesApi.item(...entry, { signal }) : null,
            acceptDetail: (detail) => matchesRelease(detail?.item),
        });
        sheetPending = job ? { key: pendingKey, job } : null;
    }

    /** One installed-skill action by name (cards, the menu, Browse and the sheet share it); `options.notice` answers a
     *  press made in a detail sheet there. */
    async function runInstalledAction(name, action, options = {}) {
        if (action === 'toggle_contribution') {
            void removal.send();
            const key = String(options.contributionKey || '');
            if (!key || !contributions?.setHidden) throw new Error(tx('Composer control is unavailable.'));
            const hidden = options.contributionHidden !== 'true';
            await contributions.setHidden(key, hidden);
            showToast(fmt(hidden ? '{control} hidden' : '{control} shown', { control: contributions.byKey(key)?.label || { own: 'Composer control' } }), 'ok');
            return false;
        }
        if (action === 'open_detail') { openInstalledSheet(name, options.node); return false; }
        if (action === 'open_widgets') {
            if (options.opener) void ctx.showPage?.('widgets', { opener: options.opener });
            else void ctx.showPage?.('widgets');
            return false;
        }
        const settingsPage = { open_secrets: 'accounts', open_engines: 'engines', open_reviewers: 'agents' }[action];
        if (settingsPage) {
            // Accounts and keys reveals the row of the first key the button names (a stored key's row is its name). Back
            // returns to the pressed control, or for a menu's item to that menu's ⋯ (WebKit focuses no pressed button).
            const opener = options.node?.closest('.skills-card-menu')?.querySelector('[data-skill-menu-trigger]') || options.node;
            go(settingsPage, { row: String(options.keys || '').split(',')[0].trim(), opener, view: settingsPage === 'agents' ? 'reviewers' : '' });
            return false;
        }
        // Back from the skill's own form returns to its card: to the pressed control while it still stands, else (an item
        // of the card's menu is gone by then) to the menu's button.
        if (action === 'open_settings') {
            const pressed = options.node;
            go(`skill/${encodeURIComponent(name)}`, {
                opener: () => (pressed?.isConnected && pressed.getClientRects().length ? pressed
                    : columns.card(name)?.querySelector('[data-skill-menu-trigger]')),
            });
            return false;
        }
        if (action === 'read_findings') { openFindings(name); return false; }
        if (action === 'find_in_browse') {
            go('extensions/browse', { opener: options.node });
            void browse.searchFor(name);
            return false;
        }
        if (action === 'uninstall') { removal.start(shownSkill(name) || { name }, options); return false; }
        void removal.send();  // the acts above only lead somewhere
        const ask = captureSkillQuestion(readView);
        if (action === 'review' || action === 'rereview') {
            const ok = await ask({
                title: fmt('Review {name}?', { name }),
                body: fmt('Ouroboros reviews {name} on this computer: its files go to your review models. It can take a while and runs in the background.', { name }),
                confirmLabel: 'Review',
            });
            if (!ok) return false;
            await reviewInBackground(name);
            return true;
        }
        if (action === 'continue_review') {
            const saved = continuableReview(await currentSkill(name));
            if (!saved) { showToast(fmt('{name}: no stopped review of these files is left to continue.', { name }), 'warn'); return false; }
            const ok = await ask({
                title: fmt('Continue the review of {name}?', { name }),
                body: 'The reviewer that stopped continues its saved work on the files it was reviewing. It uses your review models again and runs in the background.',
                confirmLabel: 'Continue review',
            });
            if (!ok) return false;
            await reviewInBackground(name, {
                review_reference: { record_id: saved.record_id, content_hash: saved.content_hash },
                continue_seats: saved.continuable_seats.map(({ seat_id, operation_id }) => ({ seat_id, operation_id })),
            });
            return true;
        }
        if (action === 'attest_review') return attest(name, options.browseItem, options.notice, ask);
        if (action === 'repair') return repair(name, ask);
        if (action === 'update' || action === 'update_without_review') return updateSkill(name, action === 'update_without_review', options.browseItem, options.notice, ask);
        if (action === 'delete') return deleteLocal(name, options.payloadRoot, ask);
        if (action === 'submit_hub') return publish(name, ask);
        if (action === 'forget_publication') return forgetPublication(name, ask);
        if (action === 'turn_on') return turnOn(name, options.browseItem, options.notice, ask);
        if (action === 'connect_tools') {
            const result = await connectSkillTools(await currentSkill(name), { dialog: ask });
            if (stillWorking(name, result)) return true;  // not confirmed yet: the card follows its job
            if (result?.ok) {
                readConnectedServers();
                showToast(fmt(result.changed === false ? '{name}: tools already configured. Its own instructions say what else they need.' : '{name}: tools configured. Its own instructions say what else they need.', { name }), 'ok');
            }
            return Boolean(result);
        }
        if (action === 'grant') {
            const skill = await currentSkill(name);
            const keys = String(options.keys || '').split(',').map((k) => k.trim()).filter(Boolean);
            const result = await requestMissingKeyGrants(name, keys.length ? keys : missingGrantItems(skill.grants || {}), skill.content_hash, ask);
            if (result && !stillWorking(name, result)) {
                const loaded = result.extension_action === 'extension_loaded';
                const problem = result.setup_error || result.load_error;
                showToast(fmt(`{name}: access granted${loaded ? ' and it started' : ''}${problem ? ', but it couldn’t start: {problem}' : ''}`, { name, problem }), problem ? 'warn' : 'ok');
                emitSkillLifecycle('grant', name, result);
            }
            return true;
        }
        return false;
    }

    async function updateAll() {
        void removal.send();
        const candidates = updateAllCandidates(projected(), cache.sourcesValue);
        if (!candidates.length) return;
        const lines = candidates.map((skill) => `${skill.name} ${versionText(skill.install.release?.version || skill.version)} → ${versionText(skill.install.update_available.version)}`);
        const ok = await openConfirmDialog({
            title: `Update ${plural(candidates.length, 'skill')}?`,
            body: fmt('{updates}. Not included: skills you changed here and updates from sources that review each skill; each of those updates from its own card.', { updates: lines.join(', ') }),
            confirmLabel: `Update ${candidates.length}`,
        });
        if (!ok) return;
        let failed = 0;
        for (const skill of candidates) {
            try { await skillSourcesApi.updateSkill(skill.name, 'replace', skill.install.update_available.digest, skill.content_hash || ''); }
            catch (err) { failed += 1; showToast(fmt('{name}: {error}', { name: skill.name, error: err.message || err }), 'danger'); }
        }
        showToast(failed ? `${candidates.length - failed} of ${candidates.length} updates started` : `${plural(candidates.length, 'update')} started`, failed ? 'warn' : 'ok');
        emitSkillLifecycle('update_all', '');
        await readInstalled({ quiet: true });
    }

    // ---- event wiring ---------------------------------------------------------------------------
    const onClick = async (event) => {
        if (routeExternalLink(event)) return;
        // A locked row (Publish…) is read, not run: the menu stays open and brings the reason under it into view.
        if (event.target.closest('.skills-menu-item[aria-disabled="true"]')) return void revealPublishReason(event.target);
        if (event.target.closest('.skills-menu-item')) closeMenus({ restoreFocus: true });
        const mark = event.target.closest('[data-official-mark]');
        if (mark) {
            // A Browse card's mark is explained from its own entry. Elsewhere only a mark bound to a source says how
            // that source installs, from its row as read now; an unbound mark borrows no other source's setting.
            const entry = mark.closest('.marketplace-card');  // only Browse draws these
            const bound = entry ? '' : mark.dataset.officialSource;
            if (!bound) openOfficialExplanation(mark, entry ? browse.officialSource(entry.dataset.item) : null);
            else await explainOfficialMark(mark, readView, async () => {
                await store.sources().catch(() => null);
                return (!cache.sourcesError && cache.sourcesValue?.find((row) => row.id === bound)) || null;
            });
            return;
        }
        const goto = event.target.closest('[data-skills-goto]');
        if (goto) { go('extensions/browse', { opener: goto }); return; }
        const reveal = event.target.closest('[data-skills-reveal]');  // a case's Open: its skill's own card
        if (reveal) { requestInstalledSkill(reveal.dataset.skillsReveal, listingReadController, true); return; }
        const side = event.target.closest('[data-skills-side]');
        if (side) { requestedSkill = ''; columns.show(side.dataset.skillsSide); return; }
        const card = event.target.closest('.skills-installed-card');
        if (event.target.closest('[data-skill-fold]')) { columns.fold(card); return; }
        if (card?.hasAttribute('data-folded') && event.target.closest('.skills-card-name')) { columns.open(card); return; }
        const menuTrigger = event.target.closest('[data-skill-menu-trigger]');
        if (menuTrigger) { openSkillMenu(menuTrigger); return; }
        const actionTarget = event.target.closest('[data-skill-action]');
        if (!actionTarget || actionTarget.disabled || actionTarget.closest('#skills-pane-browse, #skills-pane-sources')) return;
        const name = actionTarget.dataset.skill;
        const action = actionTarget.dataset.skillAction;
        // Disabling a focused button drops focus to the page in Chromium; the keyboard owner gets it back below.
        const hadFocus = document.activeElement === actionTarget;
        actionTarget.disabled = true;
        let refresh = true;
        try {
            if (action === 'start_host_module') {
                refresh = getHostModules()?.startHeldModule?.(actionTarget.dataset.hostModuleKey || '', actionTarget.dataset.hostModuleRevision) === true;
            } else {
                refresh = await runInstalledAction(name, action, { keys: actionTarget.dataset.keys || '', payloadRoot: actionTarget.dataset.payloadRoot || '', node: actionTarget, keyboard: event.detail === 0,
                    contributionKey: actionTarget.dataset.contributionKey || '', contributionHidden: actionTarget.dataset.contributionHidden || '' }) !== false;
            }
        } catch (err) {
            if (err.cancelled) refresh = false;
            if (!err.stale) showToast(fmt('{name}: {error}', { name, error: err.message || err }), err.cancelled ? 'warn' : 'danger');
        } finally {
            actionTarget.disabled = false;
            if (hadFocus && actionTarget.isConnected && (!document.activeElement || document.activeElement === document.body)) {
                actionTarget.focus({ preventScroll: true });
            }
            if (refresh) await readInstalled({ quiet: true });
        }
    };

    // The switch: change, so keyboard and pointer activation match.
    const onChange = async (event) => {
        const target = event.target, standing = target?.classList?.contains('skills-standing-toggle');
        if (standing || target?.classList?.contains('skills-toggle')) void removal.send();
        if (standing) return void handleStandingToggle(target, {
            onSaved: (res) => { applyStandingSnapshot(snapshot, res); paintInstalled(); },
            onConflict: () => void readInstalled(), showToast,
        });
        if (!target?.classList?.contains('skills-toggle')) return;
        const name = target.dataset.skill;
        if (!name) return;
        const wantsEnabled = Boolean(target.checked);
        const hadFocus = document.activeElement === target;  // a control that is disabled loses it (see `onClick`)
        let refresh = true;
        target.disabled = true;
        target.dataset.skillPending = 'true';
        try {
            if (wantsEnabled) await turnOn(name);
            else await toggleSkillEnabled(name, false);
            target.setAttribute('aria-checked', wantsEnabled ? 'true' : 'false');
        } catch (err) {
            if (err.cancelled) refresh = false;
            target.checked = !wantsEnabled;
            target.setAttribute('aria-checked', (!wantsEnabled).toString());
            if (!err.stale) showToast(fmt('{name}: {error}', { name, error: err.message || err }), err.cancelled ? 'warn' : 'danger');
        } finally {
            target.disabled = false;
            delete target.dataset.skillPending;
            if (hadFocus && (!document.activeElement || document.activeElement === document.body)) target.focus({ preventScroll: true });
            if (refresh) readInstalled({ quiet: true });
        }
    };
    // A findings block is rendered collapsed; its list is built on first open
    // from the row already in memory (`toggle` does not bubble: capture).
    const onToggle = (event) => fillFindingsOnOpen(event.target, snapshot?.rawSkills);
    const onSearch = () => { requestedSkill = ''; columns.find(); };

    // Answers whether the requested skill's own card was on the page, brought into view and under the keyboard.
    function revealRequestedSkill() {
        if (!requestedSkill || !visible || document.hidden || activeTab !== 'installed') return false;
        // The folder's own card is the skill asked for, and only it ends the owner's search. An attempt of the name alone
        // is a queue record with nothing installed yet: it is brought into view where it stands.
        const card = columns.card(requestedSkill);
        if (!card) return void columns.attempt(requestedSkill)?.scrollIntoView({ block: 'nearest' });
        columns.reveal(card);  // a sign-in sheet below takes the focus on
        if (requestedService) openInstalledSheet(requestedSkill, card, { service: requestedService, account: null, begin: true });
        return true;
    }

    // Opening Skills may already have started a read; one started before this request cannot settle it: the card may
    // just have been installed or changed. (`beforeOpen` is the newest read when the request began: each has its
    // controller.) A card this page has already (`local`) is shown at once, and nothing is read for it.
    function requestInstalledSkill(name, beforeOpen, local = false) {
        requestedSkill = name;
        if (local && revealRequestedSkill()) { if (!listingOnWay) requestedSkill = ''; return; }
        void readInstalled({ quiet: true, join: listingReadController !== beforeOpen });
    }

    // ---- Browse and Sources ---------------------------------------------------------------------
    const host = {
        installedByName,
        installedSkills: () => (snapshot?.rawSkills ? projected() : null),
        live: () => snapshot?.live,
        refreshInstalled: () => readInstalled({ quiet: true }),
        sources: store.sources,
        sourceSnapshot,
        sourceSuggestions: () => cache.sourceSuggestions,
        catalog: (options) => store.catalog(options),
        // A source change moves the listing's source facts too (a re-added name's id, updates): read both again, and
        // the catalog under Browse when it is the page on screen (the first-start choice is made over it).
        reloadAll: async () => {
            await Promise.all([store.sources({ replace: true }).catch(() => null), readInstalled({ quiet: true })]);
            if (visible && activeTab === 'browse') await browse.show();
        },
        runInstalledAction: async (name, action, options) => {
            try {
                const changed = await runInstalledAction(name, action, options);
                if (changed !== false) await readInstalled({ quiet: true });
            } catch (err) {
                if (!err.cancelled) (options?.notice || showToast)(fmt('{name}: {error}', { name, error: err.message || err }), 'danger');
            }
        },
        confirmFirstStart: async (sourceId, canOpen = () => true) => {
            const here = captureQuestionPlace(readView);
            const canAsk = () => !firstStartAsked && here() && canOpen();
            await cache.sources?.catch(() => null);
            const sources = cache.sourcesError ? [] : cache.sourcesValue || [];
            if (!canAsk() || !unconfirmedHubRows(sources).some((row) => !sourceId || row.id === sourceId)) return;
            await sourcesView.confirmFirstStart(() => canAsk() && (firstStartAsked = true));
        },
        compare: (item, installed) => openCompareDialog({
            mine: { name: installed?.name, official: installed?.install?.official, source: installedSourceLabel(installed || {}),
                version: installed?.version, state: installed?.enabled ? 'On' : 'Off', description: installed?.description },
            other: { name: item.name, official: item.official, source: item.source_name, owner: item.owner, version: item.version,
                popularity: popularityText(item), description: item.description },
        }),
        toast: (message, tone, options) => showToast(message, tone, options),
        pageModuleFacts,
        showInstalled: async (name, opener) => {
            const beforeOpen = listingReadController;
            go('extensions/skills', { opener });
            requestInstalledSkill(name, beforeOpen, true);
        },
        showMadeHere: (opener) => { searchInput.value = sourceWords('Made here'); go('extensions/skills', { opener }); },
        settled: removal.settled,
        openSettings: go,
    };
    const browse = createSkillBrowse({ pane: document.getElementById('skills-pane-browse'), chrome: document.getElementById('skills-browse-chrome'), host });
    const sourcesView = createSkillSources({ pane: document.getElementById('skills-pane-sources'), host, readView });

    async function showActive({ refresh = false } = {}) {
        if (activeTab === 'installed') return readInstalled({ quiet: Boolean(snapshot), join: true });
        const visit = readView();
        const stillHere = () => !document.hidden && visit !== null && readView() === visit && !modalSurfaces(document).length;
        // Browse and Sources need the installed listing for every card's state.
        const listing = snapshot && !undrawn && !pendingListingHint ? Promise.resolve() : readInstalled({ quiet: Boolean(snapshot), join: true });
        if (activeTab === 'browse') await Promise.all([browse.show({ refresh }), listing]);
        else await Promise.all([sourcesView.show({ refresh }), listing]);
        if (!firstStartAsked && stillHere()) void host.confirmFirstStart(undefined, stillHere);  // asks by itself, so never in a hidden browser tab
    }

    // Skills, Browse or Sources came on screen, drawn with the source list last read: a slow answer holds up no view. That
    // list, which also supplies the views' trust facts, is read again behind it.
    function showView(view) {
        closeMenus();
        requestedSkill = '';
        ++viewVisit;
        activeTab = view;
        visible = true;
        paintChrome();
        if (view === 'installed') {  // the kept cards, before the new read answers
            if (undrawn) paintInstalled();
            columns.arrive();
        }
        showActive();
        void store.sources({ fresh: true }).catch(() => null);
    }

    // No view is on screen: another page of Settings, a level over a view, or another place.
    function hideViews() {
        closeMenus();
        requestedSkill = '';
        visible = false;
        clearTimeout(pollTimer);
        sheet?.close();
    }

    const onRetry = () => { void readInstalled({ quiet: true }); };
    const onRefresh = async () => {
        refreshBtn.disabled = true;
        refreshBtn.textContent = 'Refreshing';
        try {
            // Browse and Sources say facts of the installed list too (an entry's installed state, Built in's count).
            await Promise.all([activeTab === 'browse' ? browse.refresh() : sourcesView.refresh(), readInstalled({ quiet: true })]);
        } catch (err) {
            if (!destroyed) showToast(fmt('Skills view failed: {error}', { error: err.message || err }), 'danger');
        } finally {
            if (!destroyed) {
                refreshBtn.disabled = false;
                refreshBtn.textContent = 'Refresh';
            }
        }
    };
    const invalidateInstalled = () => {
        if (destroyed) return;
        // A successful read only consumes the hint it started with.
        pendingListingHint = Symbol();
        if (!needsListing()) listingOnWay = null;  // on return, read past the change instead of joining a read started before it
        scheduleHintRead();
    };
    // A lifecycle end reaches this page from the socket and from this window's own actions (contributions.js); health
    // and a reopened socket come from the socket alone.
    const offLifecycle = contributions.onLifecycle(invalidateInstalled);
    const stopSync = typeof ctx.ws?.on === 'function' ? [
        ctx.ws.on('extension_lifecycle', (event) => {
            if (isPlaceChange(event)) return;
            if (event?.action === 'connect_mcp') readConnectedServers();
            invalidateInstalled();
        }),
        ctx.ws.on('extension_health_changed', invalidateInstalled),
        ctx.ws.on('open', invalidateInstalled),  // a lost hint is recovered by re-reading, not replayed
    ] : [];
    const onVisibilityChange = () => {
        if (document.hidden) { ++openRequest; requestedSkill = ''; clearListingTimers(); void removal.send(); }
        else schedulePoll();
        invalidateInstalled();
    };

    refreshBtn.addEventListener('click', onRefresh);
    retryBtn.addEventListener('click', onRetry);
    updateAllBtn.addEventListener('click', updateAll);
    searchInput.addEventListener('input', onSearch);
    pages.forEach((page) => page.addEventListener('click', onClick));
    container.addEventListener('change', onChange);
    container.addEventListener('toggle', onToggle, true);
    document.addEventListener('visibilitychange', onVisibilityChange);
    const stopFolds = observePurposeFolds(container);

    // Another surface asks for one installed skill's entry ({skill}), a Browse search ({query}) or category ({category}), as
    // the dictation chooser's engines (dictation_chooser.js) and a place's connector (place_sheet.js) do, or a page ({path,
    // opener}: a room's MCP server link, chat_media.js).
    const onOpenSkills = async (event) => {
        const { skill = '', service = '', query = '', category = '', path = '', opener = null } = event?.detail || {};
        const request = ++openRequest;
        const beforeOpen = listingReadController;
        requestedSkill = ''; requestedService = skill ? String(service || '') : '';
        closeMenus();
        if (!await ctx.openSettings(path || (skill ? 'extensions/skills' : 'extensions/browse'), opener ? { opener } : {}) || request !== openRequest || destroyed || path) return;
        if (!skill && category) { await browse?.showCategory(category); return; }
        if (!skill) { await browse?.searchFor(query); return; }
        if (!visible || activeTab !== 'installed') return;
        requestInstalledSkill(skill, beforeOpen);
    };
    window.addEventListener('ouro:open-skills', onOpenSkills);
    sayExtensions({ facts: sectionFacts, shown() {
        void readInstalled({ quiet: true, join: true });
        void store.sources({ fresh: true }).catch(() => null);
    },
    read: readRows, readSignIn: reloadSignIn,
    // A skill's own acts, pressed from another page of Extensions: its switch, turned on for the revision `shown` there, which
    // answers what the host answered and throws what the card would say; any other act of its card by its name; its card;
    // Browse with some words searched; and the column a count leads to, whole, whatever was looked for in it before.
    turn: (name, on, { say = showToast, ask = captureSkillQuestion(readView), shown = shownRevision(name) } = {}) => (on ? turnOn(name, null, say, ask, shown) : toggleSkillEnabled(name, false, say)),
    act: host.runInstalledAction, showSkill: host.showInstalled,
    browseFor(words, opener) { go('extensions/browse', { opener }); void browse.searchFor(words); },
    showSide(side) { searchInput.value = ''; columns.show(side); } });
    onPageModuleFacts();

    function destroy() {
        void removal.send();
        destroyed = true;
        clearListingTimers();
        listingReadController?.abort();
        closeMenus();
        sheet?.close();
        browse.destroy();
        sourcesView.destroy();
        stopSync.forEach((off) => off?.());
        offLifecycle();
        stopListing();
        stopContributionFacts?.();
        stopHostFacts?.();
        refreshBtn.removeEventListener('click', onRefresh);
        retryBtn.removeEventListener('click', onRetry);
        updateAllBtn.removeEventListener('click', updateAll);
        searchInput.removeEventListener('input', onSearch);
        pages.forEach((page) => page.removeEventListener('click', onClick));
        container.removeEventListener('change', onChange);
        container.removeEventListener('toggle', onToggle, true);
        document.removeEventListener('visibilitychange', onVisibilityChange);
        window.removeEventListener('ouro:open-skills', onOpenSkills);
        stopFolds();
    }
}
