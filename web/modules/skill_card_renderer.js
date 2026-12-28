import { saidMetaParts } from './harness_presentation.js';
import { fmt, tr, tx } from './i18n.js';
// Installed skill cards (Extensions › Skills): one head shared with Browse and the
// detail sheet (name that opens the sheet, marks, purpose, who line), the switch,
// with a chip beside it only for a state the switch cannot show, Details right
// under the head (a phone keeps the switch above it), and at most two attention trays,
// each one sentence and its actions — the owner's next step is visible text on
// every surface, never a hover title. Review history, findings, access and the
// install record live in Details; a connector's place lives on its sheet, not here.
// The page's list folds a card to one row (skill_columns.js): its name, its source with what waits there, its chip and
// its switch, all in the head's first line, so nothing in it moves as the card opens.
import {
    boundedText,
    escapeHtmlAttr as escapeHtml,
    formatUsdKnown,
    grantBlocks,
    grantReady,
    preflightFailed,
    preflightFailedStale,
    preflightFindingText,
    renderSubmissionHistory,
    reviewReady,
    safeExternalHrefAttr as safeExternalUrl,
} from './utils.js';
import { EXTERNAL_LINK_MARK, SHELL_ICONS } from './page_icons.js';
import { installedTime } from './ui_helpers.js';
import { revealPastFade } from './scroll_fade.js';
import { HELD_LINES } from './holds.js';
import { pageModuleCases } from './host_modules.js';
import { statusMarkHtml } from './status_mark.js';
import { hasSemanticVerdict, lifecycleMeta } from './review_presentation.js';
import { signInMetaHtml, signInTray } from './skill_sign_in.js';
import {
    authored, buttonHtml, canUpdateWithoutReview, chipHtml, connectsServices, connectsText, countsAsYoursText, declaredPermissionWords, grantItemLabel, grantPhrases, officialMarkHtml,
    plural, relativeAge, shortDate, skillIconHtml, skipReviewButtonHtml, sourceHtml, sourceWords, trayHtml, updateRejectionSentence, versionText,
    manifestUnread, opensDetail, skillDoorNameHtml, skillTitle,
} from './skill_presentation.js';

function hasSkillUiTab(skill, live = {}) {
    return (live?.ui_tabs || []).some((tab) => (tab?.skill || tab?.skill_name || tab?.extension || '') === skill.name);
}
/** Whether the skill registered a settings form: its card then opens the skill's page in Settings. */
const hasSkillSettings = (skill, live = {}) => (live?.settings_sections || []).some((section) => section?.skill === skill.name);

const sourceTag = (skill) => String(skill?.source || 'native').toLowerCase();
const installFacts = (skill) => (skill?.install && typeof skill.install === 'object' ? skill.install : null);

/** Who a skill came from, in the owner's words. */
export function installedSourceLabel(skill) {
    if (skill?.lifecycle_virtual) return '';  // a queue event's `source` is its caller, not where the package came from
    const install = installFacts(skill);
    const named = install?.source?.name || install?.source_name;
    if (named) return String(named);
    const tag = sourceTag(skill);
    if (tag === 'native') return 'Built in';
    if (tag === 'clawhub') return 'ClawHub';
    if (tag === 'ouroboroshub') return 'OuroborosHub';
    if (tag === 'user_repo') return 'Your skills folder';
    return 'Made here';
}

export const isBuiltIn = (skill) => !skill?.lifecycle_virtual && (installFacts(skill)?.source?.kind === 'builtin' || sourceTag(skill) === 'native');
/** Created on this computer (by the owner or Ouroboros), not installed from a source. */
export const isMadeHere = (skill) => !skill?.lifecycle_virtual && !installFacts(skill) && ['external', 'self_authored'].includes(sourceTag(skill));

// Host reasons that admit these bytes without a critic PASS (fixture parity tests pin this list).
export const INSTALL_ACCEPTANCE_REASONS = ['trusted_source', 'owner_skip', 'owner_edit', 'self_check'];
const acceptedAs = (skill) => String(skill?.review_gate?.blocking_reason || '');
const RUNS_WITHOUT_PASS = new Set(['blockers_allowed_by_advisory_enforcement', 'author_accepted_advisory', 'cyber_authority']);

// The files differ from the installed release (UX §5.3: a neutral fact). Who changed
// them is known only when the owner's edit is recorded for these exact bytes.
function modifiedFacts(skill) {
    if (!installFacts(skill)?.modified) return null;
    return { by: acceptedAs(skill) === 'owner_edit' ? 'owner' : '' };
}

function statusBadge(status, gate = null, profile = '') {
    // Owner-attested skills are executable but the LLM review was skipped; the
    // verdict word stays distinct from a reviewed one. It was the owner's own
    // choice, so it is a neutral fact, not a move still waiting for the owner.
    if (profile === 'owner_attested') return chipHtml('review skipped by you', 'neutral');
    // No verdict yet is no chip: the sentence says what runs and whether a review is pending.
    if ((status || 'pending') === 'pending') return '';
    const executable = gate && typeof gate.executable_review === 'boolean'
        ? gate.executable_review
        : ['clean', 'warnings'].includes(status);
    const tone = status === 'blockers' ? 'danger' : executable ? 'ok' : status === 'warnings' ? 'warn' : 'neutral';
    return chipHtml(status || 'pending', tone);
}

// Declared secret fields as the listing projects them (configured / missing / unknown; never a value), on an enabled
// skill whose grant covers them. A missing one asks the owner to save it, so the same condition puts the card in Needs
// you; an unreadable one asks nothing. When the skill applies a saved value is its own status.
function secretConfigTray(skill) {
    const fields = Array.isArray(skill?.secret_config?.fields) ? skill.secret_config.fields : [];
    const keys = (state) => fields.filter((field) => field?.state === state).map((field) => String(field.key || ''));
    const missing = keys('missing');
    const unknown = keys('unknown');
    if (!skill.enabled || grantBlocks(skill) || (!missing.length && !unknown.length)) return { tray: '', needs: false };
    const sentence = escapeHtml(missing.length
        ? fmt(missing.length > 1 ? '{keys} are not set.' : '{keys} is not set.', { keys: missing.join(', ') })
        : fmt(`Saved settings can’t be read now, so whether {keys} ${unknown.length > 1 ? 'are' : 'is'} set is unknown.`, { keys: unknown.join(', ') }));
    // An unknown value is not a reason to save again.
    const note = missing.length ? `Save ${missing.length > 1 ? 'them' : 'it'} in Settings › Accounts and keys.` : '';
    // The button names the keys it is about: Accounts and keys opens at the first one's row.
    const tray = trayHtml({ sentence, note, actions: smallButton('Open Accounts and keys', String(skill.name || ''), 'open_secrets',
        `data-keys="${escapeHtml((missing.length ? missing : unknown).join(','))}"`) });
    return { tray, needs: missing.length > 0 };
}

function missingGrantLoadError(skill) {
    return grantBlocks(skill) && String(skill.load_error || '').includes('missing owner grants');
}

// An ON skill whose packages are missing, failed or out of date: Enable installs them (it is
// idempotent); a declaration mismatch (deps_declaration_desync) stays on the repair path.
const PACKAGES_INSTALLABLE = ['deps_missing', 'deps_failed', 'deps_stale'];
const packagesInstallable = (skill) => PACKAGES_INSTALLABLE.includes(String(skill?.live_reason || ''));

// A package the organization requires is its administrator's to change: no removal, update or repair is offered.
const requiredBy = (skill) => (skill?.deployment && typeof skill.deployment === 'object' ? skill.deployment : null);
// An extension under a deployment's execution domain: whether the service runs its code (`trust`), and whether its
// name is the administrator's, so its doors refuse every change but turning it off.
const trustOf = (skill) => (skill?.trust && typeof skill.trust === 'object' ? skill.trust : null);
const untrusted = (skill) => trustOf(skill)?.state === 'untrusted';
const administered = (skill) => Boolean(requiredBy(skill) || trustOf(skill)?.administered);
// An update, review or repair of code the service will not run, or of the administrator's package, leads nowhere.
const offersChanges = (skill) => !administered(skill) && !untrusted(skill);

function repairableSource(skill) {
    if (!offersChanges(skill)) return false;
    const source = sourceTag(skill);
    const payloadRoot = String(skill.payload_root || '');
    // self_authored payloads live under skills/external/, so the payload-root
    // gate already matches them (#335).
    return ['clawhub', 'ouroboroshub', 'external', 'self_authored'].includes(source)
        && /^skills\/(external|clawhub|ouroboroshub)\//.test(payloadRoot);
}

// A start refused for a reason outside the skill's files, in the server's own sentences (extension_companion.py): nothing to
// repair in them, so the switch stays, and the card says each whole and in the page's language, its names as written.
const START_REFUSALS = [
    'Port {port} is in use by the skill {skill}. Turn one of the two off.',
    'Port {port} is in use by {programs}. Ouroboros can’t tell whether it started that program, so it left it running. Close it or ask Ouroboros in chat, then start this skill again.',
    'Port {port} can’t be opened: {reason}.',
    'The process {process} that this skill started before had not ended yet. Turn the skill on again once it has.',
].map((phrase) => [phrase, new RegExp(`^${phrase.replace(/’/g, '\'').replace(/\./g, '\\.').replace(/\{(\w+)\}/g, '(?<$1>.+?)')}`)]);
const programSaid = (program, pid) => fmt('{program} (process {pid})', { program: program || { own: 'a program' }, pid });
const programsSaid = (names) => boundedText(saidMetaParts(names.replace(/(\(process \d+\)) and /g, '$1\n').split('\n').map((one) => {
    const [, program, pid] = /^(.*) \(process (\d+)\)$/.exec(one) || [];
    return pid ? programSaid(program === 'a program' ? '' : program, pid) : one;
}), ', '), 200);

/** The refusal's sentence and what the server added after it; null for any other failure, which is shown as written. */
function startRefusal(skill) {
    const line = String(skill.load_error || '').split('\n')[0];
    for (const [phrase, shape] of START_REFUSALS) {
        const found = shape.exec(line);
        if (!found) continue;
        const { programs, ...names } = found.groups;
        return { sentence: fmt(phrase, { ...names, ...(programs ? { programs: programsSaid(programs) } : {}) }), rest: line.slice(found[0].length).trim() };
    }
    return null;
}

function repairReady(skill) {
    return repairableSource(skill)
        && (skill.review_status === 'blockers'
            || preflightFailed(skill)
            || (Boolean(skill.load_error) && !missingGrantLoadError(skill) && !packagesInstallable(skill) && !startRefusal(skill)));
}

function skillConflictReason(skill) {
    const conflict = skill?.conflict && typeof skill.conflict === 'object' ? skill.conflict : null;
    if (!conflict || conflict.code !== 'skill_conflict') return '';
    const names = Array.isArray(conflict.skills) ? conflict.skills.filter(Boolean) : [];
    if (!names.length) return tx('another skill that is on');
    const omitted = Number(conflict.omitted || 0);
    return omitted > 0 ? fmt('{names} (+{n} more)', { names: names.join(', '), n: omitted }) : names.join(', ');
}

const LIFECYCLE_PENDING_LABELS = {
    disable: 'Turning off…',
    enable: 'Turning on…',
    uninstall: 'Removing…',
    update: 'Updating…',
    install: 'Installing…',
    review: 'Reviewing…',
    deps: 'Installing packages…',
    delete: 'Deleting…',
    connect_mcp: 'Connecting tools…',
};
// A job kind that is not the owner's word for its action.
const LIFECYCLE_ACTION_NAMES = { connect_mcp: 'Connect tools' };
// A loaded skill whose background status is not known yet: the chip and Details → Running say it in these words.
const BACKGROUND_UNKNOWN = { health_unavailable: 'Background status unavailable', companion_refresh_pending: 'Background restart pending' };

function lifecyclePendingLabel(kind) {
    return LIFECYCLE_PENDING_LABELS[String(kind || '')] || 'Working…';
}

function lifecycleFailedLabel(kind) {
    const base = String(kind || '').trim();
    if (!base) return 'Didn’t finish';
    return `${LIFECYCLE_ACTION_NAMES[base] || `${base.charAt(0).toUpperCase()}${base.slice(1)}`} failed`;
}

/** The review job now running or last ended for these bytes, as recorded. */
function reviewJob(skill) {
    const current = skill?.skill_review?.current;
    return current && typeof current === 'object' && Object.keys(current).length ? current : null;
}

function earlierReviewFiles(skill, job) {
    return Boolean(job?.content_hash && skill.content_hash && job.content_hash !== skill.content_hash);
}

function staleReviewNote(seconds, workerHoldsSkill) {
    if (workerHoldsSkill) return 'You can try again when the current review ends or its process stops.';
    if (!(Number.isInteger(seconds) && seconds > 0)) return 'You can try again when its process stops or the review times out.';
    const interval = seconds % 3600 === 0 ? plural(seconds / 3600, 'hour')
        : seconds % 60 === 0 ? plural(seconds / 60, 'minute') : plural(seconds, 'second');
    return `You can try again when its process stops or after ${interval} without progress.`;
}

export function skillReviewRequestKey(name, hash) {
    return hash ? JSON.stringify([name, hash]) : name;
}

function reviewProgressLine(skill) {
    const job = reviewJob(skill);
    if (!job || !['running', 'queued'].includes(job.lifecycle_status)
        || (skill.lifecycle_kind === 'review' && skill.lifecycle_job_id && job.job_id !== skill.lifecycle_job_id)
        || earlierReviewFiles(skill, job)) return '';
    const { rounds, total_tokens: tokens, total_usd: usd } = job.progress || {};
    const age = relativeAge(job.started_at);
    return [Number.isInteger(rounds) ? plural(rounds, 'round') : '',
        Number.isInteger(tokens) ? `${tokens.toLocaleString()} tokens` : '',
        age ? `started ${age}` : '', Number.isFinite(usd) ? formatUsdKnown(usd) : 'cost unknown'].filter(Boolean).join(' · ');
}

function reviewActivity(skill, requested = false) {
    const job = reviewJob(skill);
    const queue = skill.lifecycle_kind === 'review';
    const freshQueue = queue && skill.lifecycle_pending && skill.lifecycle_job_id && skill.lifecycle_job_id !== job?.job_id;
    if (queue && skill.lifecycle_stale) return !freshQueue && earlierReviewFiles(skill, job) ? 'staleEarlier' : 'stale';
    if (!freshQueue && job?.stale && job.lifecycle_status === 'running') return earlierReviewFiles(skill, job) ? 'staleEarlier' : 'stale';
    if (requested) return 'current';
    if (freshQueue) return 'current';
    if ((queue && skill.lifecycle_pending) || ['running', 'queued'].includes(job?.lifecycle_status)) {
        return earlierReviewFiles(skill, job) ? 'earlier' : 'current';
    }
    return '';
}

/** The newest Skills-page review of these bytes whose stopped reviewers can continue (the server lists only the page's own). */
export function continuableReview(skill) {
    const history = Array.isArray(skill?.skill_review?.history) ? skill.skill_review.history : [];
    return [...history].reverse().find((row) => row?.record_id && row.content_hash === skill.content_hash
        && Array.isArray(row.continuable_seats) && row.continuable_seats.length) || null;
}

/** The last review job for the current bytes ended without a verdict (failed, timed out, interrupted). */
function reviewDidNotFinish(skill) {
    const job = reviewJob(skill);
    if (!job || reviewReady(skill)) return '';
    const lifecycle = String(job.lifecycle_status || job.job_status || '').toLowerCase();
    if (!lifecycleMeta(lifecycle)) return '';
    if (earlierReviewFiles(skill, job)) return '';
    return String(job.terminal_reason || lifecycle);
}

function ownerMayAttest(skill) {
    // A hint only: the attestation endpoint repeats the authoritative checks.
    // A deterministic preflight FAIL makes attestation a guaranteed refusal (#335).
    return skill.owner_attestable !== false && !preflightFailed(skill)
        && !(skill.review_profile === 'owner_attested' && !skill.review_stale);
}

function failedFindings(skill) {
    const findings = Array.isArray(skill.review_findings) ? skill.review_findings : [];
    const fails = findings.filter((finding) => String(finding?.verdict || '').toUpperCase() === 'FAIL');
    const critical = fails.filter((finding) => finding?.severity === 'critical');
    return { fails, critical };
}

function firstProblemSentence(skill) {
    const { fails, critical } = failedFindings(skill);
    const first = critical[0] || fails[0] || (skill.review_findings || [])[0] || {};
    const text = preflightFindingText(first) || first.reason || first.message || first.title || first.item || '';
    return boundedText((String(text).match(/^[\s\S]*?[.;](?=\s|$)/) || [String(text)])[0].trim(), 200);
}

function problemCountText(skill) {
    const { fails, critical } = failedFindings(skill);
    if (!fails.length) return 'Review found problems.';
    const problems = critical.length || fails.length;
    const notes = critical.length ? fails.length - critical.length : 0;
    return `Review found ${plural(problems, 'problem')}${notes ? ` and ${plural(notes, 'note')}` : ''}.`;
}

const REQUIRED_LOCK = 'Required by your organization.';
const REQUIRED_WAIT = {
    hold: 'Ordinary work waits until it’s ready. Stop, Panic and Settings stay available.',
    warn: 'Ordinary work can continue.',
};

// Of the host's sentences only these name nothing: any other may hold a name, a key, a path or an error.
const requiredHtml = (row) => (['review', 'dependencies', 'not_extension', 'changed'].includes(row.reason) ? escapeHtml : authored)(boundedText(row.detail || row.reason || '', 240));
/** The organization's requirement that this package does not meet here, in its own words (no value, no secret). */
function requiredTray(required) {
    return trayHtml({ tone: 'warn', attrs: 'data-required-unmet',
        sentence: `Your organization requires it: ${requiredHtml(required)}`,
        note: escapeHtml(REQUIRED_WAIT[required.when_unmet] || '') });
}

/**
 * Required extension skills that aren't ready, above the list (``/api/extensions`` ``deployment``; not MCP servers).
 * A missing package has no card, so its row is said here. '' when all requirements are met or none are required.
 */
export function renderRequirementNotice(deployment) {
    const rows = (deployment?.required || []).filter((row) => row?.state === 'unmet');
    if (!rows.length) return '';
    const items = rows.map((row) => `<li data-required-name="${escapeHtml(row.name)}"><code data-i18n-authored>${escapeHtml(row.name)}</code> · ${requiredHtml(row)}</li>`).join('');
    const subject = rows.length === 1 ? 'an extension skill that isn’t' : `${rows.length} extension skills that aren’t`;
    const process = rows[0]?.process?.role ? `Seen by the ${escapeHtml(rows[0].process.role)} process; each worker checks its own before it starts work.` : '';
    return `<section class="skills-org-requirements" data-tone="warn" aria-label="Required by your organization" data-skills-org-requirements>
        <p class="skills-org-requirements-lead">Your organization requires ${subject} ready here.</p>
        <ul class="skills-org-requirements-list">${items}</ul>
        <p class="skills-org-requirements-note">${escapeHtml(REQUIRED_WAIT[deployment.when_unmet] || '')} ${process}</p>
    </section>`;
}

const painted = new WeakMap();  // an element this module paints -> the markup it was last given
// Compared with the markup the element was last given, never with the browser's serialization of it (which writes an
// escaped apostrophe back as itself and a valueless attribute as `=""`, and holds the words the translator put in):
// unchanged markup keeps its nodes, the focus inside them and their translation. Hidden when there is nothing to say.
function paintMarkup(el, markup) {
    if (painted.get(el) !== markup) {
        el.innerHTML = markup;
        painted.set(el, markup);
    }
    el.hidden = !markup;
}

/** The organization's notice in its place above the list (`#skills-org-requirements`), hidden when nothing is unmet. */
export function paintRequirementNotice(container, deployment) {
    paintMarkup(container, renderRequirementNotice(deployment));
}

/**
 * The card that starts Skills (`#skills-page-modules`): one row per standing page-module case (`pageModuleCases`), in
 * the words Settings says it with, its action beside it — Start it in place, or Open the skill's own card. Hidden
 * when there is no case; it is not a skill's card, so the Installed filter and search leave it alone.
 */
export function paintPageModuleCases(card, facts) {
    if (!card) return;
    const rows = pageModuleCases(facts).map((item) => {
        const words = `skills-page-module-${item.id}`.replace(/[^\w-]/g, '-');
        const attrs = item.action === 'start'
            ? `${actionAttrs(item.skill, 'start_host_module')} ${heldModuleAttrs(item)}`
            : `data-skills-reveal="${escapeHtml(item.skill)}"`;
        return `<div class="ui-row" data-page-module-case="${escapeHtml(item.id)}">`
            + `<p class="ui-row-title" id="${words}" data-i18n-fmt="skills.page_module">${statusMarkHtml('', { shape: 'dot', hue: 'owner' })}${escapeHtml(item.text)}</p>`
            + `<p class="ui-row-meta" data-i18n-fmt="skills.page_module">${escapeHtml(item.note)}</p>`
            + `<div class="ui-row-actions"><button type="button" class="btn btn-default btn-sm" ${attrs} aria-describedby="${words}">${escapeHtml(item.label)}</button></div></div>`;
    }).join('');
    paintMarkup(card, rows);  // an unchanged case keeps its node and the focus on its button
}

// The held module a Start it starts, by key and the revision it was drawn for: a replaced revision starts nothing.
const heldModuleAttrs = (item) => `data-host-module-key="${escapeHtml(item.key)}"`
    + (item.revision === undefined ? '' : ` data-host-module-revision="${escapeHtml(item.revision)}"`);

const actionAttrs = (name, action, extra = '') => `data-skill="${escapeHtml(name)}" data-skill-action="${escapeHtml(action)}"${extra ? ` ${extra}` : ''}`;
const smallButton = (label, name, action, extra = '') => buttonHtml(label, { tone: 'default', attrs: actionAttrs(name, action, extra) });
const skipButton = (name, label = 'Skip review') => skipReviewButtonHtml(actionAttrs(name, 'attest_review'), label);

/**
 * One installed skill as owner-facing facts: its run state chip, the attention trays (one sentence + actions each),
 * whether it needs the owner, whether an update waits, whether its chip says a job under way (`working`), what its folded row
 * says waits on the card where no chip says it (`waits`), whether a review of these files runs (`reviewing`, the fact its
 * Reviewing… chip is drawn from), why the switch is locked and what job it waits for (`busy`). Pure over the listing row.
 */
export function installedSkillModel(skill, { reviewing = false, repairing = false, live = {}, pageModules = {}, signIn = null } = {}) {
    const name = String(skill.name || '');
    const install = installFacts(skill);
    const modified = modifiedFacts(skill);
    const sourceName = sourceWords(installedSourceLabel(skill));
    const update = install?.update_available && typeof install.update_available === 'object' ? install.update_available : null;
    const withdrawn = install?.withdrawn && typeof install.withdrawn === 'object' ? install.withdrawn : null;
    const conflict = skillConflictReason(skill);
    const job = reviewJob(skill);
    const activity = reviewActivity(skill, reviewing);
    const reviewRunning = activity === 'current' || activity === 'stale';
    const earlier = activity === 'earlier';
    const otherFiles = earlier || activity === 'staleEarlier';
    const pending = Boolean(skill.lifecycle_pending && !(otherFiles && skill.lifecycle_kind === 'review'));
    const accessRefusal = job?.content_hash === skill.content_hash ? job?.dispatch_refusal_code : '';
    const progress = reviewRunning ? reviewProgressLine(skill) : '';
    const didNotFinish = reviewDidNotFinish(skill);
    const pageFaults = (pageModules.faults || []).filter((fault) => fault.current !== false && fault.skill === name);
    const pageHolds = (pageModules.held || []).filter((hold) => hold.skill === name);
    const pageRuntimeStopped = Boolean(pageModules.stopped);
    // Continuing saved work is its own choice beside a new review, never folded into Try again.
    const resume = continuableReview(skill) ? smallButton('Continue review', name, 'continue_review') : '';
    const resumeNote = resume ? 'A reviewer stopped with work it can continue from where it stopped.' : '';
    const trays = [];
    let chip = '';
    let needs = false;
    let jobFailed = false;
    let lockReason = '';
    let busy = '';   // the words of a lifecycle job under way: the switch waits for it
    let work = '';   // the chip of a job under way
    let tools = '';  // what a folded row says of the skill's own servers
    const pageTray = (kind, page) => kind === 'fault'
        ? trayHtml({ tone: 'warn', sentence: escapeHtml(fmt('Its page module stopped in this window: {error}.', { error: boundedText(page.reason, 240) || { own: 'unknown error' } })),
            note: 'The skill stays installed; reload or update it to try again.' })
        : trayHtml({ tone: 'warn', sentence: `Its page module is held in this window (${escapeHtml(HELD_LINES[page.reason] || 'Held back in this window.')})`,
            ...(pageRuntimeStopped ? { note: 'Reload this page to restore it.' }
                : { actions: smallButton('Start it', name, 'start_host_module', heldModuleAttrs(page)) }) });

    // An in-flight lifecycle job (serialized lane) takes precedence, so the card
    // shows "Turning off…" instead of the stale persisted state. A job in flight
    // goes on by itself: a neutral chip with the moving mark. Amber is kept for
    // the owner's move (Needs access, Not reviewed yet, Review didn't finish).
    if (pending) {
        // An owner action's job names its work; it remains autonomous, not an owner warning.
        busy = (['enable', 'grant'].includes(String(skill.lifecycle_kind || '')) && skill.lifecycle_message) || lifecyclePendingLabel(skill.lifecycle_kind);
        chip = work = chipHtml(busy, 'neutral', { work: true });
    } else if (skill.lifecycle_status === 'failed') {
        chip = chipHtml(lifecycleFailedLabel(skill.lifecycle_kind), 'danger');
        // The failed job asks for the owner, but it is no readiness fact: what the owner can do next,
        // including the failed action's own retry, comes from the listing below.
        jobFailed = true;
        if (skill.lifecycle_virtual) {
            trays.push(trayHtml({ tone: 'danger', sentence: skill.lifecycle_error ? authored(skill.lifecycle_error) : 'It didn’t finish.',
                note: skill.lifecycle_name_level ? '' : 'Nothing was installed.', actions: smallButton('Find in Browse', name, 'find_in_browse') })); // a name-level attempt cannot say what the folders of its name hold
        }
    }
    if (repairing) chip = work = chipHtml('Asking Ouroboros…', 'neutral', { work: true });

    if (skill.lifecycle_virtual) {
        return { chip, trays, overflow: [], needs: jobFailed, update: false, withdrawn: false, lockReason: '', sourceName, modified, install, pending, reviewing: reviewRunning };
    }

    if (untrusted(skill)) {
        // The organization's choice, not the owner's move: a neutral fact with nothing here that would make it run.
        if (!pending) chip = chipHtml('Doesn’t run here', 'neutral');
        trays.push(trayHtml({ sentence: escapeHtml(boundedText(trustOf(skill).detail || '', 240)),
            note: 'New extension skills and their versions come from your organization’s administrator.' }));
        lockReason = 'Only extension skills your organization delivers run here.';
    } else if (activity === 'stale') {
        chip = chipHtml('Review stopped responding', 'warn');
        trays.push(trayHtml({ sentence: 'This warning clears when progress resumes.',
            note: staleReviewNote(job?.heartbeat_timeout_seconds, skill.lifecycle_kind === 'review' && skill.lifecycle_pending),
            actions: smallButton('Review details', name, 'read_findings') }));
        lockReason = 'The review stopped responding.';
    } else if (install?.pending_update && !otherFiles) {
        chip = work = chipHtml('Reviewing…', 'neutral', { work: true });
        trays.push(trayHtml({ sentence: `Updating to ${escapeHtml(install.pending_update.version)}: it stays off until the review finishes.`,
            note: escapeHtml(progress) }));
        lockReason = 'Can’t turn on until the review finishes.';
    } else if ((!pending || skill.lifecycle_kind === 'review') && !repairing && reviewRunning) {
        chip = work = chipHtml('Reviewing…', 'neutral', { work: true });
        trays.push(trayHtml({
            sentence: reviewReady(skill) ? 'Ouroboros is reviewing these files again.'
                : 'Ouroboros reviews it before it runs or gets your keys.',
            note: escapeHtml(progress),
            actions: ownerMayAttest(skill) ? skipButton(name) : '',
        }));
        lockReason = 'Can’t turn on until the review finishes.';
    } else if (skill.load_error && !missingGrantLoadError(skill)) {
        if (!pending) chip = chipHtml(companionStopped(skill) ? 'Background process stopped' : 'Couldn’t start', 'danger');
        needs = true;
        const refused = startRefusal(skill);
        trays.push(trayHtml({ tone: 'danger',
            sentence: refused ? escapeHtml(refused.sentence) : authored(boundedText(String(skill.load_error).split('\n')[0], 240)),
            note: refused?.rest ? authored(boundedText(refused.rest, 240)) : '',
            actions: repairReady(skill) ? smallButton('Ask Ouroboros to fix', name, 'repair')
                : packagesInstallable(skill) ? smallButton('Install packages', name, 'turn_on') : '' }));
        lockReason = repairReady(skill) ? 'Ask Ouroboros to fix it first.' : '';
    } else if (conflict) {
        if (!pending) chip = chipHtml('Conflicts', 'danger');
        needs = true;
        trays.push(trayHtml({ sentence: escapeHtml(fmt('Uses the same tool names as {skills}. Turn one of them off to use the other.', { skills: conflict })) }));
        lockReason = `Conflicts with ${conflict}.`;
    } else if ((skill.review_status === 'blockers' && !skill.review_stale && !reviewReady(skill)) || preflightFailed(skill)) {
        if (!pending) chip = chipHtml('Review found problems', 'danger');
        needs = true;
        const first = firstProblemSentence(skill);
        trays.push(trayHtml({
            tone: 'danger',
            sentence: escapeHtml(first ? fmt('{problems} First: “{finding}”', { problems: { own: problemCountText(skill) }, finding: first }) : problemCountText(skill)),
            note: 'Installed, but it doesn’t run and gets no keys until you decide.',
            actions: [smallButton('Read findings', name, 'read_findings'),
                repairReady(skill) ? smallButton('Ask Ouroboros to fix', name, 'repair') : '',
                ownerMayAttest(skill) ? skipButton(name) : ''].join(''),
        }));
        lockReason = 'Can’t turn on until the review passes.';
    } else if (!reviewReady(skill) && ['missing_credential', 'connection_unavailable'].includes(accessRefusal)) {
        const connection = accessRefusal === 'connection_unavailable';
        const engine = connection && job.dispatch_refusal_settings === 'engines';
        const page = engine ? 'Claudexor engines' : 'Accounts and keys';
        if (!pending) chip = chipHtml(connection ? 'Reviewer connection unavailable' : 'Reviewer needs access', 'warn');
        needs = true;
        trays.push(trayHtml({ sentence: connection ? `Check the reviewer’s connection in ${page}, then retry the review.`
            : 'Add the reviewer’s API key or sign in, then retry the review.',
            actions: smallButton(`Open ${page}`, name, engine ? 'open_engines' : 'open_secrets') + smallButton('Try again', name, 'review')
                + (ownerMayAttest(skill) ? skipButton(name) : '') }));
        lockReason = connection ? 'The reviewer’s connection is unavailable.' : 'The reviewer needs an API key or sign-in.';
    } else if (!reviewReady(skill) && accessRefusal === 'payload_too_large') {
        if (!pending) chip = chipHtml('Too large for the reviewer', 'warn');
        needs = true;
        trays.push(trayHtml({ sentence: 'Its files don’t fit in one request, and a reviewer set to “Packet” can’t open them itself.',
            note: 'Use only reviewers that read the work themselves, then try again, or skip the review.',
            actions: smallButton('Open Agents', name, 'open_reviewers') + smallButton('Try again', name, 'review')
                + (ownerMayAttest(skill) ? skipButton(name) : '') }));
        lockReason = 'Too few reviewers could read its files.';
    } else if (didNotFinish) {
        if (!pending) chip = chipHtml('Review didn’t finish', 'warn');
        needs = true;
        const sentence = didNotFinish === 'heartbeat_stale' ? 'The reviewer stopped sending progress. Try the review again.'
            : escapeHtml(fmt('The review didn’t finish: {reason}', { reason: boundedText(didNotFinish, 240) }));
        trays.push(trayHtml({ sentence, note: resumeNote,
            actions: `${resume}${smallButton('Try again', name, 'review')}${ownerMayAttest(skill) ? skipButton(name) : ''}` }));
        lockReason = 'Can’t turn on until a review passes.';
    } else if (!reviewReady(skill)) {
        if (!pending) chip = chipHtml('Not reviewed yet', 'warn');
        needs = !otherFiles || ownerMayAttest(skill);
        let sentence = 'Ouroboros hasn’t reviewed it yet. Review it before it runs, or skip the review.';
        if (otherFiles) {
            sentence = 'A review is running on earlier files. Review these files after it ends.';
        } else if (modified) {
            sentence = 'Its files changed here since it was installed, so it waits for a review. Review it, or skip the review.';
        } else if (preflightFailedStale(skill)) {
            sentence = 'The last file check failed on earlier files. Review the current files, or ask Ouroboros to fix it.';
        } else if (isMadeHere(skill)) {
            sentence = `Made ${skill.is_self_authored ? 'by Ouroboros ' : ''}on this computer. Review it before it runs, or skip the review.`;
        } else if (skill.review_stale && (skill.reviewed_content_hash || skill.review_gate?.reviewed_content_hash)) {
            sentence = 'Its files changed since the last review. Review it again before it runs, or skip the review.';
        }
        const reviewActions = otherFiles ? '' : resume + smallButton('Review', name, skill.review_stale ? 'rereview' : 'review');
        trays.push(trayHtml({ sentence, note: otherFiles ? '' : resumeNote,
            actions: reviewActions + (ownerMayAttest(skill) ? skipButton(name) : '') }));
        lockReason = 'Can’t turn on until it is reviewed.';
    } else if (!grantReady(skill)) {
        // A pending key alone does not block; missing host permissions do.
        if (!pending && grantBlocks(skill)) chip = chipHtml('Needs access', 'warn');
        needs = grantBlocks(skill);
        const grants = skill.grants || {};
        const keys = grants.missing_keys || grants.requested_keys || [];
        const permissions = grants.missing_permissions || grants.requested_permissions || [];
        const wants = [keys.length ? 'Wants to use {keys}.' : '', permissions.length ? 'Wants your permission to {permissions}.' : ''].filter(Boolean).join(' ');
        const phrases = grantPhrases(permissions).map((phrase) => (permissions.includes(phrase) ? { raw: phrase } : phrase));
        // The same fact the readiness line carries: the grant exists, for an earlier version of the files.
        const earlier = new Set(grants.earlier_grant ? [...(grants.earlier_grant.keys || []), ...(grants.earlier_grant.permissions || [])] : []);
        const share = [...keys, ...permissions].every((item) => earlier.has(item)) ? 'this' : 'some of this';
        const saved = (grants.pending_keys || []).filter((key) => keys.includes(key));
        const note = fmt([earlier.size ? `You granted ${share} to an earlier version of the skill; its files changed since.` : '',
            saved.length ? `{saved} ${saved.length === 1 ? 'is' : 'are'} saved in Settings but not granted to this skill.` : ''].filter(Boolean).join(' '), { saved: saved.join(', ') });
        trays.push(trayHtml({ sentence: escapeHtml(fmt(wants || 'Wants access you haven’t given yet.', { keys: saidMetaParts(keys.map(grantItemLabel).map((key) => (keys.includes(key) ? { raw: key } : key)), ', '), permissions: phrases.length === 1 && !phrases[0].raw ? { own: phrases[0] } : saidMetaParts(phrases, ', ') })), note: escapeHtml(note),
            actions: smallButton('Grant access', name, 'grant', `data-keys="${escapeHtml([...keys, ...permissions].join(','))}"`) }));
    }

    for (const companion of Object.keys(skill.retained_companions || {})) {
        trays.push(trayHtml({ sentence: escapeHtml(fmt('Waiting for {process} to exit.', { process: companion })) }));
    }
    const left = Object.entries(skill.left_running || {}).map(([pid, program]) => programSaid(program, pid));
    if (left.length) {
        trays.push(trayHtml({ sentence: escapeHtml(fmt('Left running: {programs}.', { programs: saidMetaParts(left, ', ') })),
            note: `This skill started ${left.length === 1 ? 'it' : 'them'} apart from itself. Close ${left.length === 1 ? 'it' : 'them'} yourself if you don’t need ${left.length === 1 ? 'it' : 'them'}.` }));
    }
    const secrets = secretConfigTray(skill);
    if (secrets.tray) trays.push(secrets.tray);
    if (secrets.needs) needs = true;
    const signInNeed = skill.enabled ? signInTray(name, signIn) : '';  // a sign-in the owner owes an enabled skill
    if (signInNeed) { trays.push(signInNeed); needs = true; }

    // Declared MCP servers: Connect is the owner's continuation once the skill itself is ready (DESIGN §4). A running
    // review or a pending update names the state above ahead of the current bytes' gate, access and start facts.
    const servers = Array.isArray(skill.mcp_servers) ? skill.mcp_servers : [];
    const runnable = reviewReady(skill) && !preflightFailed(skill) && !grantBlocks(skill) && !skill.load_error && !conflict;
    if (skill.enabled && !needs && !pending && !untrusted(skill) && runnable && servers.length) {
        const blocked = servers.find((server) => server.conflict);
        const failed = servers.find((server) => server.configured && server.error);
        tools = blocked || failed ? 'Tools unavailable' : servers.every((server) => server.configured) ? ''
            : servers.every((server) => server.bound) ? 'Tools off' : 'Tools not connected';
        if (blocked) {
            trays.push(trayHtml({ sentence: escapeHtml(fmt('Settings already has an MCP server named {server} that isn’t this skill’s, so its tools can’t be connected.', { server: blocked.id })),
                note: 'Remove or rename that server in Extensions → All MCP servers.' }));
        } else if (servers.some((server) => !server.configured)) {
            trays.push(trayHtml({ sentence: servers.every((server) => server.bound)
                ? 'Its tools are off. Connect them to turn them on.'
                : 'It brings tools that tasks can use. Connect them to turn them on.',
                actions: smallButton('Connect tools', name, 'connect_tools') }));
        } else if (failed) {
            // The host's refusal is a diagnostic (codes, ids, readiness tokens): it stays in Details.
            trays.push(trayHtml({ tone: 'danger', sentence: 'Its tools are configured but can’t be used now.', note: 'Details say why.' }));
        }
    }
    if (earlier && reviewReady(skill)) trays.push(trayHtml({ sentence: 'A review is running on earlier files.' }));
    if (jobFailed) needs = true;

    const updateAction = update && !install?.pending_update && offersChanges(skill)
        ? smallButton(modified || install?.base_known === false ? 'Update…' : 'Update', name, 'update') : '';
    if (withdrawn) {
        needs = true;
        const when = shortDate(withdrawn.at);
        trays.push(trayHtml({ tone: 'danger',
            sentence: escapeHtml(fmt(`${withdrawn.version ? 'Version {version} was withdrawn by {source}' : `{source} withdrew {version}${when ? ' on {when}' : ''}`}${withdrawn.reason ? ': {reason}' : '.'}`,
                { version: withdrawn.version || versionText(install?.release?.version) || { own: 'this version' }, source: sourceName, when: { own: when }, reason: withdrawn.reason })),
            note: withdrawn.version && updateAction
                ? `You can update to ${escapeHtml(versionText(update.version))}, or uninstall it.`
                : 'It won’t be installed anew. You can uninstall it.',
            actions: (withdrawn.version ? updateAction : '') + (administered(skill) ? '' : smallButton('Uninstall', name, 'uninstall')) }));
    } else if (install?.update_rejected && offersChanges(skill)) {
        needs = true;
        const rejected = install.update_rejected;
        trays.push(trayHtml({ sentence: escapeHtml(updateRejectionSentence(rejected)),
            note: updateAction ? `${escapeHtml(versionText(update.version) || 'A new version')} is available.` : '',
            actions: updateAction
                + (['review_blockers', 'preflight_failed'].includes(rejected.reason) ? smallButton('See findings', name, 'read_findings') : '')
                + (canUpdateWithoutReview(install) ? smallButton('Update without review', name, 'update_without_review') : '') }));
    } else if (update && !install?.pending_update && offersChanges(skill)) {
        const version = versionText(update.version) || 'A new version';
        trays.push(modified || install?.base_known === false
            ? trayHtml({ sentence: escapeHtml(fmt(`{source} has {version}. ${!modified ? 'Its original files aren’t known' : modified.by === 'owner' ? 'You changed this skill here' : 'This skill was changed here'}, so updating asks what to keep.`, { source: sourceName, version })),
                actions: smallButton('Update…', name, 'update') })
            : trayHtml({ sentence: escapeHtml(update.version && update.version === install?.release?.version
                ? fmt('{source} changed the files of {version} (same version label).', { source: sourceName, version })
                : `${version} is available.`), actions: smallButton('Update', name, 'update') }));
    } else if (install?.left_source) {
        trays.push(trayHtml({ sentence: escapeHtml(fmt('No longer in {source}. It keeps working; it won’t get updates.', { source: sourceName })) }));
    }

    const pageTrays = [];
    if (pageFaults.length) {
        chip = chipHtml('Off in this window', 'warn');
        needs = true;
        pageFaults.forEach((fault) => pageTrays.push(pageTray('fault', fault)));
    }
    if (pageHolds.length) {
        chip = chipHtml('Held in this window', 'warn');
        needs = true;
        pageHolds.forEach((hold) => pageTrays.push(pageTray('hold', hold)));
    }
    if (!chip && skill.enabled && skill.live_loaded && BACKGROUND_UNKNOWN[skill.live_reason]) chip = chipHtml(BACKGROUND_UNKNOWN[skill.live_reason]);
    if (!skill.enabled && !lockReason && conflict) lockReason = `Conflicts with ${conflict}.`;
    const required = requiredBy(skill);
    const requiredTrays = required?.state === 'unmet' ? [requiredTray(required)] : [];
    if (requiredTrays.length) needs = true;
    const allTrays = [...requiredTrays, ...pageTrays, ...trays];
    const updates = offersChanges(skill) && Boolean(update || withdrawn || install?.update_rejected || install?.pending_update);
    return {
        chip, trays: allTrays.slice(0, 2), overflow: allTrays.slice(2), needs, sourceName, modified, install, pending, reviewingEarlier: otherFiles, reviewing: reviewRunning || Boolean(install?.pending_update && !otherFiles),
        // The switch shows what runs; whether it may be off is the organization's (the toggle refuses it too).
        lockReason: required ? REQUIRED_LOCK : (skill.enabled ? '' : lockReason), busy,
        update: updates, withdrawn: Boolean(withdrawn), required: Boolean(required),
        working: Boolean(work) && chip === work, waits: chip ? '' : needs ? 'Needs you' : tools || (updates ? 'Update available' : ''),
        widgets: skill.enabled && skill.type === 'extension' && skill.live_loaded && hasSkillUiTab(skill, live),
        settings: hasSkillSettings(skill, live),
    };
}

/** «Ouroboros Community · installed v2.12.0 3 months ago · edited by you here (now v3.3.0)». */
export function installedWhoHtml(skill, model = installedSkillModel(skill)) {
    const parts = model.sourceName ? [sourceHtml(installedSourceLabel(skill))] : [];
    const installedVersion = model.install?.release?.version;
    const versionMoved = Boolean(model.modified && installedVersion && skill.version && installedVersion !== skill.version);
    const age = relativeAge(model.install?.installed_at || installedTime(skill));
    if (versionMoved) {
        parts.push(`installed ${escapeHtml(versionText(installedVersion))}${age ? ` ${escapeHtml(age)}` : ''}`);
    } else {
        if (skill.version) parts.push(escapeHtml(versionText(skill.version)));
        if (age && isBuiltIn(skill)) parts.push(`came with Ouroboros ${escapeHtml(age)}`);
        else if (age && isMadeHere(skill)) parts.push(`made here ${escapeHtml(age)}`);
        else if (age) parts.push(`installed ${escapeHtml(age)}${model.install?.installed_by === 'ouroboros' ? ' by Ouroboros' : ''}`);
    }
    if (model.modified) {
        const now = versionMoved ? ` (now ${escapeHtml(versionText(skill.version))})` : '';
        parts.push(`${model.modified.by === 'owner' ? 'edited by you here' : 'changed here'}${now}`);
    }
    if (skill.published && typeof skill.published === 'object') {
        const sent = relativeAge(skill.published.submitted_at || skill.published.published_at);
        if (sent) parts.push(`sent ${escapeHtml(sent)}`);
    }
    return parts.join(' · ');
}

/**
 * Build a findings block's list on its first open from the rows already in
 * memory; a built list survives re-opening and card patches untouched.
 */
export function fillFindingsOnOpen(details, skills = []) {
    if (!details?.dataset?.skillFindings || !details.open || details.childElementCount > 1) return false;
    const skill = (skills || []).find((row) => row?.name === details.dataset.skillFindings);
    details.insertAdjacentHTML('beforeend', renderReviewFindingsList(skill));
    return true;
}

/** The findings list a card builds when its block is opened (skills.js), from the row already in memory. */
export function renderReviewFindingsList(skill) {
    const findings = Array.isArray(skill?.review_findings) ? skill.review_findings : [];
    if (!findings.length) return '<div class="muted">Findings are not in the current list. Open this page again to read them.</div>';
    const rows = findings.map((f) => {
        const preflight = preflightFindingText(f);
        const reason = preflight || f.reason || f.message || JSON.stringify(f);
        // An adviser's seat (`additional`) is heard beside the ticked reviewers and never counted.
        const adviser = f.additional === true ? ' (adviser, not counted)' : '';
        return `<li><strong>${escapeHtml(f.verdict || f.severity || '')}</strong>${adviser} ${escapeHtml(f.item || f.check || f.title || 'finding')}: ${escapeHtml(reason)}</li>`;
    }).join('');
    return `<ul>${rows}</ul>`;
}

// Keep the history and summary while their rendered words hold. Only a previously opened list
// needs its own comparison; findings can change without a change in job, hash or count.
function reviewBlockKey(shown) {
    const text = `${shown.length}\0${shown}`;
    let hash = 5381;
    for (let index = 0; index < text.length; index += 1) hash = ((hash << 5) + hash + text.charCodeAt(index)) | 0;
    return (hash >>> 0).toString(36);
}

function reviewFindings(skill) {
    const findings = Array.isArray(skill.review_findings) ? skill.review_findings : [];
    if (!findings.length) return '';
    // Collapsed with its summary only: findings are most of the list payload.
    return `<details class="ui-disclosure skills-review-findings ui-rich-content" data-skill-findings="${escapeHtml(skill.name)}"><summary>${plural(findings.length, 'review finding')}</summary></details>`;
}

function reviewRunTitle(run) {
    const round = Number(run?.review_round || 1);
    const attempt = Number(run?.snapshot_attempt || 1);
    const snapshot = String(run?.content_hash || '').slice(0, 12) || tx('unknown');
    return fmt(run?.snapshot_revised ? 'Skill review round {round} — snapshot {snapshot} (attempt {attempt}) — revised snapshot'
        : 'Skill review round {round} — snapshot {snapshot} (attempt {attempt})', { round, snapshot, attempt });
}

/**
 * A run's job lifecycle and its review verdict are separate recorded facts: a
 * failed, timed-out, cancelled or interrupted job is named beside the verdict
 * with its recorded `terminal_reason`, so it never reads as an open `pending`.
 */
function reviewRunOutcome(run) {
    const lifecycle = String(run.lifecycle_status || run.job_status || run.status || '');
    const verdict = String(run.review_status || run.status || '');
    const failure = lifecycleMeta(lifecycle);
    if (!failure) return { label: verdict || lifecycle || 'unknown', reason: '' };
    const reason = String(run.terminal_reason || '').trim();
    return {
        label: `${hasSemanticVerdict(verdict) ? verdict : 'review verdict unavailable'} · ${failure}`,
        reason: reason.toLowerCase() === lifecycle.toLowerCase() ? '' : reason,
    };
}

// A long recorded reason stays readable by keyboard and touch: a disclosure, never a hover title.
function reviewReasonRow(reason) {
    if (!reason) return '';
    const shown = boundedText(reason, 400);
    const complete = shown === reason ? '' : `<details class="ui-disclosure skills-review-reason"><summary>Full reason</summary><div data-i18n-authored>${escapeHtml(reason)}</div></details>`;
    return `<div class="skills-review-reason">${escapeHtml(fmt('Reason: {reason}', { reason: shown }))}</div>${complete}`;
}

function reviewHistory(skill) {
    const review = skill.skill_review && typeof skill.skill_review === 'object' ? skill.skill_review : {};
    // The backend projection already bounds history to its ten-row window and
    // discloses the exact omitted count; no second client-side slice.
    const history = Array.isArray(review.history) ? review.history : [];
    const current = review.current && Object.keys(review.current).length ? review.current : history[history.length - 1];
    if (!current) return '';
    const rows = history.map((run) => {
        const outcome = reviewRunOutcome(run);
        const source = run.source ? ` · ${run.source}` : '';
        return `<li>${escapeHtml(`${reviewRunTitle(run)} · ${tx(outcome.label)}${source}`)}${reviewReasonRow(outcome.reason)}</li>`;
    }).join('');
    const omitted = Number(review.history_omitted);
    const historyLabel = Number.isFinite(omitted) && omitted > 0 ? `${history.length} of ${history.length + omitted}` : `${history.length}`;
    const currentOutcome = reviewRunOutcome(current);
    // A local replacement can have the same file hashes and a different verdict. These are in-place jobs only.
    const source = earlierReviewFiles(skill, current) ? 'Earlier files' : 'Last in-place review';
    const currentLine = `${tx(source)} · ${reviewRunTitle(current)} · ${tx(currentOutcome.label)}`;
    return `<div class="skills-review-current">${escapeHtml(currentLine)}</div>${reviewReasonRow(currentOutcome.reason)}
        ${rows ? `<details class="ui-disclosure skills-review-history ui-rich-content"><summary>Review history (${historyLabel})</summary><ol>${rows}</ol></details>` : ''}`;
}

// What a ready skill runs over when no review passed its current files (twin of `skill_review_status.runs_over`):
// 'review_problems' (current blocker findings), 'no_review_verdict', or '' when a review passed or another basis runs it.
function runsOver(skill) {
    const current = !skill.review_stale;
    if (!reviewReady(skill) || !RUNS_WITHOUT_PASS.has(acceptedAs(skill)) || (current && ['clean', 'warnings'].includes(skill.review_status))) return '';
    return current && skill.review_status === 'blockers' ? 'review_problems' : 'no_review_verdict';
}

/** Exactly one sentence of review evidence for the current bytes (UX §3.4). */
export function reviewSentence(skill) {
    const install = installFacts(skill);
    const ready = reviewReady(skill);
    // A passed review of these bytes is the strongest evidence; otherwise the host's acceptance basis says why it runs.
    const accepted = ['clean', 'warnings'].includes(skill.review_status) && !skill.review_stale ? '' : acceptedAs(skill);
    if ((skill.review_profile === 'owner_attested' && !skill.review_stale) || (ready && accepted === 'owner_skip')) {
        return 'You skipped the review; it runs unreviewed.';
    }
    if (ready && accepted === 'trusted_source') {
        const when = shortDate(install?.installed_at || skill.installed_at);
        return fmt(when ? 'Installed without review on {when} because you trust {source}.' : 'Installed without review because you trust {source}.', { when: { own: when }, source: sourceWords(installedSourceLabel(skill)) });
    }
    if (ready && accepted === 'owner_edit') return 'Edited by you here; it runs without a new review.';
    if (ready && accepted === 'self_check') {
        const notes = String(install?.check?.notes || '');
        return fmt('Ouroboros read it before accepting it and recorded why: “{notes}”.', { notes: boundedText(notes, 240) });
    }
    if (ready && skill.review_profile === 'native_seed') return 'Comes with the app; it runs without a separate review.';
    // Allowed to run is not a passed review: the gate's own reasons to run a payload over findings, on its author's
    // acceptance or on Cyber Pro's judgment never read as "passed".
    const over = runsOver(skill);
    if (over) return over === 'review_problems' ? 'Review found problems; it may still run.' : 'No review passed its current files; it may still run.';
    // A passed review stays the evidence while a newer round of the same files has no verdict yet.
    const job = ready && reviewJob(skill);
    const again = job && !earlierReviewFiles(skill, job) && (reviewActivity(skill) === 'current' || reviewRunOutcome(job).label === 'pending')
        ? ` · a new review${job.review_round ? ` (round ${Number(job.review_round)})` : ''} is pending` : '';
    if (ready && skill.review_status === 'warnings') return `Reviewed on this computer · passed with notes${again}.`;
    if (ready) return `Reviewed on this computer · passed${again}.`;
    if ((skill.review_status === 'blockers' && !skill.review_stale) || preflightFailed(skill)) return 'Review found problems; it doesn’t run until you decide.';
    if (preflightFailedStale(skill)) return 'The last file check failed on earlier files; review the current files.';
    return 'Not reviewed for its current files.';
}

function accessRows(skill) {
    const grants = skill.grants || {};
    const requested = [...(grants.requested_keys || []), ...(grants.requested_permissions || [])];
    if (!requested.length) return '';
    const granted = [...(grants.granted_keys || []), ...(grants.granted_permissions || [])];
    const missing = [...(grants.missing_keys || []), ...(grants.missing_permissions || [])];
    const status = grants.unsupported_for_skill_type ? 'This skill type cannot receive keys or host permissions.'
        : missing.length ? 'Not allowed yet: {missing}.' : 'Access granted.';
    return detailRow('Access', escapeHtml(fmt(`Asks for {asked}${granted.length ? ' · granted {granted}' : ''}. ${status}`,
        { asked: requested.join(', '), granted: granted.join(', '), missing: missing.join(', ') })));
}

function toolsRow(skill) {
    const servers = Array.isArray(skill.mcp_servers) ? skill.mcp_servers : [];
    const line = (server) => fmt('{server}: {state}', { server: server.title || server.id, state: { own: !server.configured ? (server.bound ? 'off' : 'not connected')
        : server.error ? 'configured · unavailable now' : server.listed ? `configured · ${plural(server.tool_count, 'tool')} listed`
            : 'configured · listing its tools' } });
    const lead = (server) => (servers.length > 1 ? `${authored(server.title || server.id)}: ` : '');
    const why = servers.filter((server) => server.configured && server.error).map((server) => `${lead(server)}${authored(server.error)}`);
    const notes = servers.filter((server) => server.notes).map((server) => `${lead(server)}${escapeHtml(server.notes)}`);
    return servers.length ? detailRow('Tools', escapeHtml(fmt('{servers}. The skill’s own instructions say what else its tools need.', { servers: servers.map(line).join('; ') })))
        + (why.length ? detailRow('Why unavailable', why.join(' ')) : '')
        + (notes.length ? detailRow('Catalog notes', notes.join(' ')) : '') : '';
}

function detailRow(label, valueHtml) {
    return valueHtml ? `<div class="skills-detail-row"><span class="skills-detail-label">${escapeHtml(label)}</span><span class="skills-detail-value">${valueHtml}</span></div>` : '';
}

function installRecordRows(skill) {
    const install = installFacts(skill);
    if (!install) return detailRow('Folder', `<code>${escapeHtml(skill.payload_root || '—')}</code>`);
    const release = install.release || {};
    const basis = {
        trusted: `installed without review — you trusted ${sourceHtml(installedSourceLabel(skill))}`,
        review: 'reviewed before it runs',
        owner_skip: 'you skipped the review',
        owner_edit: 'edited by you',
        self_check: 'Ouroboros read it and recorded why',
        cyber: 'installed by Ouroboros in Cyber Pro',
    }[install.basis] || escapeHtml(install.basis || 'unknown');
    const task = install.task_id ? ` · in task ${authored(install.task_id)}` : '';
    const reason = install.reason ? ` · because: ${authored(install.reason)}` : '';
    return [
        detailRow('Source', `${sourceHtml(installedSourceLabel(skill))}${install.official ? ' · Official' : ''}`),
        detailRow('Installed', `${escapeHtml(versionText(release.version) || 'unknown version')}${release.digest ? ` · <code data-i18n-authored>${escapeHtml(String(release.digest).slice(0, 24))}</code>` : ''} · ${basis}${install.installed_by === 'ouroboros' ? ' · by Ouroboros' : ''}${task}${reason}`),
        install.check?.notes ? detailRow('Ouroboros’s check', authored(install.check.notes)) : '',
        install.turn_on_when_ready && !skill.enabled ? detailRow('Turns on', 'by itself once it is reviewed, has its keys and its packages are ready.') : '',
        detailRow('Folder', `<code>${escapeHtml(skill.payload_root || '—')}</code>`),
    ].join('');
}

function companionStopped(skill) {
    return skill.live_loaded && /^companion_(?:failed|restart_exhausted):/.test(skill.live_reason || '');
}

function companionStoppedText(skill) {
    if (!companionStopped(skill)) return '';
    // The typed reason carries every open name, even when the diagnostic is bounded.
    const names = skill.live_reason.slice(skill.live_reason.indexOf(':') + 1).split(',')
        .map((name) => name.trim()).filter(Boolean);
    return `background process stopped${names.length ? `: ${authored(names.join(', '))}` : ''}`;
}

function liveRow(skill, live) {
    if (skill.type !== 'extension' || !skill.enabled) return '';
    const process = ['server', 'worker'].includes(skill.process) ? ` · ${skill.process}` : '';
    const state = skill.live_loaded && (skill.dispatch_live || hasSkillUiTab(skill, live)) ? 'Loaded'
        : skill.live_loaded ? 'Loaded — UI tab pending' : 'Not loaded yet';
    const stopped = companionStoppedText(skill);
    const unknown = !stopped && skill.live_loaded ? BACKGROUND_UNKNOWN[skill.live_reason] : '';
    return detailRow('Running', `${state}${process}${stopped ? ` · ${stopped}` : ''}${unknown ? ` · ${unknown}` : ''}`);
}

function standingToolsRow(skill, standingSkills) {
    if (skill.type !== 'extension' || skill.lifecycle_virtual) return '';
    const token = String(skill.standing_pin_token || '').trim();
    const hasServerFact = typeof skill.schemas_at_start === 'boolean';
    const hasSetFact = Boolean(standingSkills && typeof standingSkills.has === 'function');
    const known = hasServerFact || hasSetFact;
    const pinned = hasServerFact
        ? skill.schemas_at_start
        : (hasSetFact && (standingSkills.has(skill.name) || (token && standingSkills.has(token))));
    const toolCount = Number(skill.tool_count || 0) || (Array.isArray(skill.tool_surfaces) ? skill.tool_surfaces.length : 0);
    if (!toolCount && !pinned) return '';
    const safeName = escapeHtml(skill.name);
    const safeToken = escapeHtml(token);
    const tokenAttr = safeToken ? ` data-standing-token="${safeToken}"` : '';
    const collidesAttr = skill.standing_name_collides ? ' data-standing-collides="true"' : '';
    const note = !known ? 'Reading…' : pinned ? 'Loaded in Low and Max (next task)' : 'On demand via call_tool';
    return `<div class="skills-detail-row" data-skill-standing-row><span class="skills-detail-label">Schemas from task start</span><span class="skills-detail-value"><label class="ui-switch"><input type="checkbox" class="skills-standing-toggle" role="switch" data-skill="${safeName}"${tokenAttr}${collidesAttr} ${pinned ? 'checked' : ''} ${known ? '' : 'disabled'} aria-checked="${pinned ? 'true' : 'false'}" aria-label="${escapeHtml(fmt('Schemas from task start for {name}', { name: skill.name }))}"><span class="ui-switch-track" aria-hidden="true"><span class="ui-switch-thumb"></span></span></label> <span class="skills-detail-note">${note}</span></span></div>`;
}

function publicationSection(skill) {
    const published = skill.published && typeof skill.published === 'object' ? skill.published : null;
    const submission = published && {
        version: String(published.version || ''),
        pr_number: Number.isInteger(published.pr_number) && published.pr_number > 0 ? published.pr_number : null,
        pr_url: String(published.pr_url || ''),
        local_differs: Boolean(skill.content_hash) && skill.content_hash !== String(published.content_hash || ''),
    };
    const line = renderSubmissionHistory(submission);
    const destination = String(published?.destination || published?.repository || '');
    const row = line && detailRow('Publication', `${line}${destination ? ` · ${authored(destination)}` : ''} <button type="button" class="skills-link-button ui-hit-area" ${actionAttrs(skill.name, 'forget_publication')}>Forget this record</button>`);
    // Compare the facts that rendered this section, not translated text or a temporarily disabled button.
    return `<div class="skills-details-facts" data-skill-detail-publication="${escapeHtml(JSON.stringify([submission, destination]))}">${row}</div>`;
}

function provenanceRows(skill) {
    const prov = sourceTag(skill) === 'clawhub' && skill.provenance && typeof skill.provenance === 'object' ? skill.provenance : null;
    if (!prov) return '';
    const parts = [];
    if (prov.slug) parts.push(`slug <code data-i18n-authored>${escapeHtml(prov.slug)}</code>`);
    if (prov.license) parts.push(`license ${escapeHtml(prov.license)}`);
    const href = safeExternalUrl(prov.homepage);
    if (href) parts.push(`<a href="${href}" target="_blank" rel="noopener noreferrer" data-skill-external>homepage ${EXTERNAL_LINK_MARK}</a>`);
    const warnings = (prov.adapter_warnings || []).map((msg) => `<li data-i18n-authored>${escapeHtml(msg)}</li>`).join('');
    return detailRow('ClawHub', parts.join(' · '))
        + (warnings ? `<details class="ui-disclosure skills-card-warnings"><summary>Adapter warnings</summary><ul>${warnings}</ul></details>` : '');
}

function makeRunnableOffer(skill, repairing) {
    // An instruction skill from a source or made here can become a runnable
    // script skill through the ordinary repair path.
    return skill.type === 'instruction' && !administered(skill)
        && ['clawhub', 'ouroboroshub', 'external', 'self_authored'].includes(sourceTag(skill))
        && /^skills\/(external|clawhub|ouroboroshub)\//.test(String(skill.payload_root || ''))
        && !repairing;
}

function submitHubReady(skill, githubTokenConfigured) {
    // The host's SSOT verdict; task_start_allowed owns admission when present.
    if (skill.submit_hub && typeof skill.submit_hub === 'object') {
        const submit = skill.submit_hub;
        return {
            ...submit,
            disabled: typeof submit.task_start_allowed === 'boolean'
                ? !submit.task_start_allowed
                : (typeof submit.disabled === 'boolean' ? submit.disabled : true),
        };
    }
    const visible = ['external', 'self_authored', 'user_repo', 'ouroboroshub', 'clawhub'].includes(sourceTag(skill));
    if (!visible) return { visible: false, disabled: true, reason: '' };
    if (githubTokenConfigured === false) return { visible: true, disabled: true, needs_key: 'GITHUB_TOKEN',
        reason: 'Publishing needs a GitHub token: Settings › Accounts and keys › GitHub.' };
    if (githubTokenConfigured !== true) return { visible: true, disabled: true, reason: 'GitHub token status unavailable. Try again at the top of the page.' };
    return { visible: true, publication_ready: false, task_start_allowed: true, disabled: false, reason: '' };
}

/** A locked Publish keeps aria-disabled (a later verdict may unlock it in place) and its reason stands under it; Open
 *  Settings follows only where the verdict names the key to set (`needs_key`), never read out of the reason's words. */
function publishHtml(skill, submit, reasonId) {
    const why = submit.disabled && submit.reason;
    const described = why ? ` aria-describedby="${reasonId}"` : '';
    return `<button type="button" role="menuitem" class="skills-menu-item skills-submit-hub" ${actionAttrs(skill.name, 'submit_hub')} data-submit-disabled="${submit.disabled ? 'true' : 'false'}" data-submit-reason="${escapeHtml(submit.reason || '')}" data-submit-state="${escapeHtml(submit.state || '')}" data-publication-ready="${submit.publication_ready === true ? 'true' : 'false'}" aria-disabled="${submit.disabled ? 'true' : 'false'}"${described}>Publish…</button>`
        + (why ? `<p class="ui-menu-note" role="none" id="${reasonId}" data-submit-note>${escapeHtml(submit.reason)}</p>` : '')
        + (why && submit.needs_key ? `<button type="button" role="menuitem" class="skills-menu-item" ${actionAttrs(skill.name, 'open_secrets', `data-keys="${escapeHtml(submit.needs_key)}" data-submit-remedy${described}`)}>Open Settings</button>` : '');
}

/** A press on a locked Publish reads it: the open menu brings its reason, then the Open Settings under it, clear of a
 *  short menu's edge. An explanation already in view stays where it is; where both cannot be clear, the reason wins. */
export function revealPublishReason(target) {
    const note = target.closest('[role="menu"]')?.querySelector('[data-submit-note]');
    for (const row of [note?.parentElement.querySelector('[data-submit-remedy]'), note]) if (row) revealPastFade(note.parentElement, row);
}

function menuHtml(skill, { reviewing, repairing, submit, settings = false, reasonId = '' }) {
    const name = escapeHtml(skill.name), more = escapeHtml(fmt('More actions for {name}', { name: skill.name }));
    const items = [];
    items.push(`<button type="button" role="menuitem" class="skills-menu-item" ${actionAttrs(skill.name, 'open_detail')}>Details…</button>`);
    if (settings) items.push(`<button type="button" role="menuitem" class="skills-menu-item" ${actionAttrs(skill.name, 'open_settings')}>Settings</button>`);
    if (!reviewing && !untrusted(skill) && !(preflightFailed(skill) && repairReady(skill))) {
        const previouslyReviewed = skill.reviewed_content_hash || skill.review_gate?.reviewed_content_hash
            || reviewJob(skill) || skill.skill_review?.history?.length || preflightFailedStale(skill);
        const label = skill.review_status === 'pending' && !previouslyReviewed ? 'Review' : 'Review again';
        items.push(`<button type="button" role="menuitem" class="skills-menu-item skills-review" ${actionAttrs(skill.name, skill.review_stale ? 'rereview' : 'review')}>${label}</button>`);
    }
    if (makeRunnableOffer(skill, repairing)) {
        items.push(`<button type="button" role="menuitem" class="skills-menu-item skills-make-runnable" data-skill="${name}" data-skill-action="repair">Make runnable</button>`);
    }
    if (!repairing && preflightFailedStale(skill) && !preflightFailed(skill) && repairableSource(skill)) {
        items.push(`<button type="button" role="menuitem" class="skills-menu-item skills-repair-stale" data-skill="${name}" data-skill-action="repair">Ask Ouroboros to fix</button>`);
    }
    if (submit.visible) items.push(publishHtml(skill, submit, reasonId));
    // The host names the removal it offers (listing `removal`, the rule both removers admit by); the card renders exactly that,
    // and nothing here removes the administrator's package (required, or delivered for an execution domain).
    const own = !administered(skill);
    if (own && skill.removal === 'uninstall') items.push(`<button type="button" role="menuitem" class="skills-menu-item skills-uninstall" ${actionAttrs(skill.name, 'uninstall')}>Uninstall</button>`);
    else if (own && skill.removal === 'delete') items.push(`<button type="button" role="menuitem" class="skills-menu-item skills-delete-local" ${actionAttrs(skill.name, 'delete', `data-payload-root="${escapeHtml(skill.payload_root || '')}"`)}>Delete</button>`);
    return `<div class="skills-card-menu"><button type="button" class="btn btn-ghost btn-sm skills-card-menu-trigger" aria-label="${more}" title="${more}" aria-haspopup="menu" aria-expanded="false" data-skill-menu-trigger>${SHELL_ICONS.more}</button><dialog class="skills-card-menu-dialog" role="menu">${items.join('')}</dialog></div>`;
}

function contributionVisibilityHtml(skill, options = {}) {
    const source = typeof options.contributionVisibility === 'function'
        ? options.contributionVisibility(skill.name) : options.contributionVisibility;
    const rows = Array.isArray(source) ? source : [];
    if (!rows.length) return '';
    // The Details rows' own layout (label, then value): one row per placed control, its place and Hide/Show.
    const items = rows.map((row) => {
        const key = escapeHtml(row.key || '');
        const unnamed = row.skill_label || row.id, label = row.label || unnamed || tx('Skill control');
        const place = row.place || 'In the chat';
        const hidden = row.hidden === true;
        return `<div class="skills-detail-row" data-contribution-row="${key}"><span class="skills-detail-label"${!row.label && unnamed ? ' data-i18n-authored' : ''}>${escapeHtml(label)}</span><span class="skills-detail-value">${escapeHtml(place)}${hidden ? ' · hidden' : ''} <button type="button" class="btn btn-ghost btn-sm" ${actionAttrs(skill.name, 'toggle_contribution',
            `data-contribution-key="${key}" data-contribution-hidden="${hidden ? 'true' : 'false'}" aria-label="${escapeHtml(fmt(hidden ? 'Show {control}, {place}' : 'Hide {control}, {place}', { control: label, place: { own: place.toLowerCase() } }))}"`)}>${hidden ? 'Show' : 'Hide'}</button></span></div>`;
    }).join('');
    return `<div class="skills-details-facts" data-skill-detail-contributions>${detailRow('Shown in chat', 'Each control can be hidden without turning the skill off.')}${items}</div>`;
}

/** Patch the visibility rows in place, keyed by contribution, so a focused Hide/Show keeps its focus. */
function patchContributionRows(target, source) {
    const rowsOf = (node) => [...node.querySelectorAll(':scope > [data-contribution-row]')].map((row) => row.dataset.contributionRow);
    if (rowsOf(target).join('\n') !== rowsOf(source).join('\n')) {
        const focusedKey = target.contains(document.activeElement) ? document.activeElement.dataset?.contributionKey || '' : '';
        target.innerHTML = source.innerHTML;
        if (focusedKey) [...target.querySelectorAll('[data-contribution-key]')].find((node) => node.dataset.contributionKey === focusedKey)?.focus();
        return;
    }
    const fresh = new Map([...source.querySelectorAll(':scope > [data-contribution-row]')].map((row) => [row.dataset.contributionRow, row]));
    for (const row of target.querySelectorAll(':scope > [data-contribution-row]')) {
        const next = fresh.get(row.dataset.contributionRow);
        if (!next || row.innerHTML === next.innerHTML) continue;
        const button = row.querySelector('[data-contribution-key]'), nextButton = next.querySelector('[data-contribution-key]');
        if (!button || !nextButton) { row.innerHTML = next.innerHTML; continue; }
        // The value's words before the button, then the button's own state: the same node keeps focus.
        const value = row.querySelector('.skills-detail-value'), nextValue = next.querySelector('.skills-detail-value');
        if (value?.firstChild?.nodeType === 3 && nextValue?.firstChild?.nodeType === 3) value.firstChild.textContent = nextValue.firstChild.textContent;
        for (const name of ['data-contribution-hidden', 'aria-label']) button.setAttribute(name, nextButton.getAttribute(name) || '');
        button.textContent = nextButton.textContent;
    }
}

/** Card identity, not an action's skill name: a collision has one row per installed directory, a name-level attempt a row of its own (names hold no colon). */
export function installedSkillRowKey(skill) {
    return skill.collision_row_id ? `collision:${skill.collision_row_id}` : skill.lifecycle_name_level ? `attempt:${skill.name}` : skill.name;
}

// A purpose the app, a hub or a registry publishes translates; a skill made or kept here, and a queued job, are described in someone's words.
const purposeMark = (skill) => ((skill.lifecycle_virtual ? skill.lifecycle_name_level : isBuiltIn(skill) || ['hub', 'registry'].includes(installFacts(skill)?.source?.kind)
    || ['clawhub', 'ouroboroshub'].includes(sourceTag(skill))) ? '' : ' data-i18n-authored');
/** The one fact a card says beside its name while it is a row: its chip where it has one, what waits on it, why its switch is
 *  locked on, and only then where the skill came from. The open card says them all. */
function rowWordsHtml(skill, model) {
    if (skill.lifecycle_virtual || model.chip) return '';
    if (model.needs) return chipHtml(model.waits, 'warn');
    const waits = model.waits || (model.required ? 'Required by your organization' : '');
    return waits ? `<span class="skills-card-waits">${escapeHtml(waits)}</span>` : `<span class="skills-card-source">${sourceHtml(installedSourceLabel(skill))}</span>`;
}

/** One installed card. `options.githubTokenConfigured` gates Publish; `live` names loaded UI tabs. */
export function renderInstalledSkillCard(skill, reviewingSkills = new Set(), repairingSkills = new Set(), live = {}, options = {}) {
    const safeName = escapeHtml(skill.name);
    const safeRowKey = skill.collision_row_id || skill.lifecycle_name_level ? escapeHtml(installedSkillRowKey(skill)) : '';
    const reviewing = reviewingSkills.has(skillReviewRequestKey(skill.name, skill.content_hash));
    const repairing = repairingSkills.has(skill.name);
    const model = installedSkillModel(skill, { reviewing, repairing, live, pageModules: options.pageModules, signIn: options.signIn });
    const description = skill.lifecycle_virtual && [skill.lifecycle_error, skill.load_error].includes(skill.description) ? '' : skill.description;
    const submit = submitHubReady(skill, options.githubTokenConfigured);
    const lockReason = model.lockReason;
    // While a lifecycle job for this skill is queued/running, reflect the
    // in-flight intent and lock the control, so a re-render cannot snap it back.
    const lifecyclePending = model.pending;
    const toggleOn = skill.lifecycle_kind === 'disable' && lifecyclePending ? false
        : (skill.lifecycle_kind === 'enable' && lifecyclePending ? true : skill.enabled);
    const toggleLocked = Boolean(lockReason) || lifecyclePending;
    const idStem = safeRowKey || safeName.replace(/[^A-Za-z0-9_-]/g, '_');
    const trayId = `skill-trays-${idStem}`;
    const toggle = skill.lifecycle_virtual ? '' : `<label class="ui-switch ${toggleLocked ? 'is-locked' : ''}">
        <input type="checkbox" class="skills-toggle" role="switch" data-skill="${safeName}" ${toggleOn ? 'checked' : ''} ${toggleLocked ? 'disabled' : ''} aria-checked="${toggleOn ? 'true' : 'false'}" aria-label="${escapeHtml(`${skill.name}${lifecyclePending ? ` (${tx(lifecyclePendingLabel(skill.lifecycle_kind))})` : ''}`)}" data-i18n-skip-attrs${model.trays.length ? ` aria-describedby="${trayId}"` : ''}>
        <span class="ui-switch-track" aria-hidden="true"><span class="ui-switch-thumb"></span></span>
    </label>`;
    const marks = [
        requiredBy(skill) ? chipHtml('Required by your organization', 'neutral', { attrs: 'data-required-by-organization' })
            : trustOf(skill)?.state === 'trusted' ? chipHtml('Delivered by your organization', 'neutral', { attrs: 'data-delivered-by-organization' }) : '',
        isBuiltIn(skill) ? chipHtml('Built in', 'neutral') : '',
        model.install?.official ? officialMarkHtml({ sourceId: model.install.source?.id }) : '',
        model.modified ? chipHtml(model.modified.by === 'owner' ? 'Modified · edited by you' : 'Modified', 'neutral') : '',
        connectsText(skill) ? chipHtml(connectsText(skill), 'neutral') : '',
    ].join('');
    const quiet = [model.widgets ? buttonHtml('Open widgets', { tone: 'ghost', attrs: actionAttrs(skill.name, 'open_widgets') }) : '',
        model.settings ? buttonHtml('Settings', { tone: 'ghost', attrs: actionAttrs(skill.name, 'open_settings') }) : ''].join('');
    const widgetsButton = quiet && !model.trays.length ? `<div class="skills-card-quiet-actions">${quiet}</div>` : '';
    const errors = [
        skill.lifecycle_status === 'failed' && skill.lifecycle_error && !skill.lifecycle_virtual ? `<div class="skills-load-error" data-i18n-authored>${escapeHtml(skill.lifecycle_error)}</div>` : '',
        skill.health_regressed ? `<div class="skills-load-error">${escapeHtml(fmt('Regression: was live at {version} ({sha}); broken after a code update.', { version: skill.last_known_good?.version || '?', sha: String(skill.last_known_good?.sha || '').slice(0, 12) }))}</div>` : '',
    ].join('');
    const reviewBody = `${reviewHistory(skill)}${reviewFindings(skill)}`;
    // Details: independently updated facts and the review block (kept while its key holds).
    // Its first row holds the whole purpose once the two lines on the card are measured to cut it (foldInstalledPurposes).
    const details = skill.lifecycle_virtual ? '' : `<div class="skills-card-details"><details class="ui-disclosure skills-details"><summary>Details</summary><div class="skills-details-body">
            <div class="skills-detail-row" data-skill-detail-purpose hidden><span class="skills-detail-label">Purpose</span><span class="skills-detail-value"${purposeMark(skill)}></span></div>
            <div class="skills-details-facts" data-skill-detail-review>${detailRow('Review', `${escapeHtml(reviewSentence(skill))} ${statusBadge(runsOver(skill) === 'no_review_verdict' ? '' : skill.review_status, skill.review_gate, skill.review_profile)}`)}</div>
            <div class="skills-review-block" data-review-key="${escapeHtml(reviewBlockKey(reviewBody))}">${reviewBody}</div>
            <div class="skills-details-overflow" data-skill-detail-overflow>${(model.overflow || []).join('')}</div>
            ${contributionVisibilityHtml(skill, options)}
            <div class="skills-details-facts" data-skill-detail-facts>
                ${manifestUnread(skill) ? '' : detailRow('Can use', escapeHtml(declaredPermissionWords(skill.permissions).join(' · ') || 'Nothing beyond its own folder'))}
                ${manifestUnread(skill) ? '' : accessRows(skill)}
                ${toolsRow(skill)}
                ${standingToolsRow(skill, options.standingSkills)}
                ${detailRow(tr('skills.id', 'ID'), `<code data-i18n-authored>${escapeHtml(skill.name)}</code>`)}
                ${installRecordRows(skill)}
                ${liveRow(skill, live)}
            </div>
            ${publicationSection(skill)}
            <div class="skills-details-facts" data-skill-detail-source-notes>
                ${submit.visible && submit.disabled && submit.reason ? detailRow('Publishing', escapeHtml(submit.reason)) : ''}
                ${provenanceRows(skill)}
            </div>
        </div></details><button type="button" class="btn btn-ghost btn-sm skills-card-fold" data-skill-fold aria-expanded="true">Show less</button></div>`;
    const title = `<span data-i18n-authored>${escapeHtml(skillTitle(skill))}</span>`;
    const headName = !opensDetail(skill) ? `<span class="skills-card-name" tabindex="-1">${title}</span>`
        : `<button type="button" class="skills-card-name ui-hit-area" ${actionAttrs(skill.name, 'open_detail')}>${skillDoorNameHtml(skill)}</button>`;
    const controls = skill.lifecycle_virtual ? '' : `${menuHtml(skill, { reviewing: model.reviewing || model.reviewingEarlier, repairing, submit, settings: model.settings, reasonId: `skill-publish-reason-${idStem}` })}${toggle}`;
    return `<article class="skills-card skills-installed-card" data-skill="${safeName}"${safeRowKey ? ` data-skill-row="${safeRowKey}"` : ''}${skill.lifecycle_virtual ? ' data-lifecycle-virtual' : ''}${model.needs ? ' data-needs-you' : ''}${reviewing ? ' data-reviewing="1"' : ''}${repairing ? ' data-repairing="1"' : ''}>
        <header class="skills-card-head">
            <div class="skills-card-title">
                <div class="skills-card-head-row"><div class="skills-card-words"><div class="skills-head-title">${connectsServices(skill).length ? `<span class="skills-card-icon" aria-hidden="true">${skillIconHtml(skill.icon, 18)}</span>` : ''}${headName}<span class="skills-card-marks">${marks}</span></div><span class="skills-card-row">${rowWordsHtml(skill, model)}</span><span class="skills-card-status">${model.chip}</span></div><div class="skills-card-toggle">${controls}</div></div>
                ${description ? `<p class="skills-card-purpose"${purposeMark(skill)}>${escapeHtml(description)}</p>` : ''}
                <div class="skills-card-who">${installedWhoHtml(skill, model)}${signInMetaHtml(skill.name, options.signIn)}</div>
                ${countsAsYoursText(skill) ? `<p class="skills-card-facts">${escapeHtml(countsAsYoursText(skill))}</p>` : ''}
            </div>
        </header>
        ${details}
        <div class="skills-card-trays" id="${trayId}" data-skill-trays>${model.trays.join('')}${widgetsButton}</div>
        <div data-skill-errors>${errors}</div>
    </article>`;
}

/** The installed purposes fold to two lines only where their words overflow (the shared edge, data-fold-clipped), and
 *  only then Details holds the whole purpose (its words are never there twice otherwise); a card whose purpose a later
 *  listing cleared empties that row too. A queued install (no Details) is never folded. Every measure first, then every
 *  mark, so a pass costs one layout. */
export function foldInstalledPurposes(list) {
    const cards = [...list.querySelectorAll('.skills-installed-card')].filter((card) => !card.hasAttribute('data-lifecycle-virtual'));
    const purposes = cards.map((card) => card.querySelector('.skills-card-purpose'));
    const cut = purposes.map((node) => Boolean(node) && node.scrollHeight > node.clientHeight + 1);
    cards.forEach((card, index) => {
        purposes[index]?.toggleAttribute('data-fold-clipped', cut[index]);
        const whole = card.querySelector('[data-skill-detail-purpose]');
        if (!whole) return;
        whole.hidden = !cut[index];
        const words = whole.querySelector('.skills-detail-value'), text = cut[index] ? purposes[index].textContent : '';
        if (words && words.textContent !== text) words.textContent = text;
    });
}

/** Measure again whenever the list takes a new width (the window, the sidebar, its pane coming into view). */
export function observePurposeFolds(list) {
    if (typeof ResizeObserver !== 'function') return () => {};
    let width = -1;
    const observer = new ResizeObserver(([entry]) => {
        if (entry && entry.contentRect.width !== width) { width = entry.contentRect.width; foldInstalledPurposes(list); }
    });
    observer.observe(list);
    return () => observer.disconnect();
}

/** A changed tray keeps a focused action only while that exact action survives in the same tray. */
function patchSkillTrays(target, source) {
    if (target.innerHTML === source.innerHTML) return;
    const focused = target.contains(document.activeElement) ? document.activeElement.closest('[data-skill-action]') : null;
    const skill = focused?.dataset.skill || '', action = focused?.dataset.skillAction || '';
    target.innerHTML = source.innerHTML;
    if (action) [...target.querySelectorAll('[data-skill-action]')].find((node) => node.dataset.skill === skill
        && node.dataset.skillAction === action && node.dataset.hostModuleKey === focused.dataset.hostModuleKey)?.focus({ preventScroll: true });
}

/** The installed card `renderInstalledSkillCard` draws, as an element of `doc`. */
export function installedSkillCardElement(doc, skill, reviewing, repairing, live, options) {
    const template = doc.createElement('template');
    template.innerHTML = renderInstalledSkillCard(skill, reviewing, repairing, live, options);
    return template.content.firstElementChild;
}

/** Patch only state-derived facts; forms, open disclosures and open menus keep their identity. */
export function patchInstalledSkillEnrichment(card, skill, reviewing, repairing, live, options, menu = card) {
    const next = installedSkillCardElement(card.ownerDocument, skill, reviewing, repairing, live, options);
    function attributes(target, source, preserveDisabled = false) {
        for (const attr of [...target.attributes]) {
            if (preserveDisabled && attr.name === 'disabled') continue;
            if (!source.hasAttribute(attr.name)) target.removeAttribute(attr.name);
        }
        for (const attr of source.attributes) {
            if (preserveDisabled && attr.name === 'disabled') continue;
            if (target.getAttribute(attr.name) !== attr.value) target.setAttribute(attr.name, attr.value);
        }
    }
    for (const name of ['data-reviewing', 'data-repairing', 'data-needs-you']) {
        if (next.hasAttribute(name)) card.setAttribute(name, next.getAttribute(name));
        else card.removeAttribute(name);
    }
    // A listing that learned a new title for the skill (its source's entry, a rename) corrects the heading in
    // place: the element (and the focus in it) stays where the reader left it, only its words change.
    const heading = card.querySelector('.skills-card-name'), nextHeading = next.querySelector('.skills-card-name');
    if (heading && nextHeading && heading.innerHTML !== nextHeading.innerHTML) heading.innerHTML = nextHeading.innerHTML;
    const [more, nextMore] = [card, next].map((node) => node.querySelector('[data-skill-menu-trigger]'));  // its phrase follows the interface's language
    if (nextMore && more?.getAttribute('title') !== nextMore.getAttribute('title')) for (const name of ['aria-label', 'title']) more?.setAttribute(name, nextMore.getAttribute(name));
    for (const selector of ['.skills-card-status', '.skills-card-row', '[data-skill-trays]', '[data-skill-errors]', '.skills-card-who', '.skills-card-marks', '.skills-card-purpose',
        '[data-skill-detail-review]', '[data-skill-detail-overflow]', '[data-skill-detail-contributions]', '[data-skill-detail-facts]', '[data-skill-detail-source-notes]']) {
        const target = card.querySelector(selector), source = next.querySelector(selector);
        if (!target && source) {
            if (selector === '.skills-card-purpose') card.querySelector('.skills-card-head-row')?.after(source);
            else if (selector === '[data-skill-detail-contributions]') card.querySelector('[data-skill-detail-overflow]')?.after(source);
        } else if (target && !source) target.remove();
        else if (target && source && selector === '[data-skill-detail-contributions]') patchContributionRows(target, source);
        else if (target && source && target.innerHTML !== source.innerHTML) {
            if (selector === '[data-skill-detail-facts]' && target.querySelector('.skills-standing-toggle[data-skill-pending="true"]')) continue;
            // Returning to a control marks it for keyboard or pointer focus. That local mark alone is not a
            // change in the host's facts: leave the live control (and its blur listener) where it is.
            if (target.querySelector('[data-return-focus]')) {
                const copy = target.cloneNode(true);
                for (const anchor of copy.querySelectorAll('[data-return-focus]')) anchor.removeAttribute('data-return-focus');
                if (copy.innerHTML === source.innerHTML) continue;
            }
            if (selector === '[data-skill-trays]') patchSkillTrays(target, source);  // a changed tray keeps its focused action
            else target.innerHTML = source.innerHTML;
        }
    }
    const publication = card.querySelector('[data-skill-detail-publication]'), nextPublication = next.querySelector('[data-skill-detail-publication]');
    if (publication && nextPublication && publication.dataset.skillDetailPublication !== nextPublication.dataset.skillDetailPublication) {
        publication.replaceWith(nextPublication);
    }
    const block = card.querySelector('.skills-review-block'), nextBlock = next.querySelector('.skills-review-block');
    if (block && nextBlock && block.dataset.reviewKey !== nextBlock.dataset.reviewKey) {
        block.dataset.reviewKey = nextBlock.dataset.reviewKey;
        block.innerHTML = nextBlock.innerHTML;
    } else if (block && nextBlock) {
        const built = block.querySelector('[data-skill-findings]')?.children[1];
        if (built) {
            const template = card.ownerDocument.createElement('template');
            template.innerHTML = renderReviewFindingsList(skill);
            const fresh = template.content.firstElementChild;
            if (!built.isEqualNode(fresh)) built.replaceWith(fresh);
        }
    }
    const control = card.querySelector('.skills-toggle');
    if (control && control.dataset.skillPending !== 'true') {
        const source = next.querySelector('.skills-toggle');
        if (source) {
            attributes(control.closest('.ui-switch'), source.closest('.ui-switch'));
            attributes(control, source);
            control.checked = source.checked;
            control.disabled = source.disabled;
        }
    }
    const review = menu.querySelector('.skills-review'), nextReview = next.querySelector('.skills-review');
    const details = menu.querySelector('[data-skill-action="open_detail"][role="menuitem"]');
    if (review && nextReview) {
        attributes(review, nextReview);
        if (review.textContent !== nextReview.textContent) review.textContent = nextReview.textContent;
    } else if (nextReview) {
        const settings = menu.querySelector('[data-skill-action="open_settings"][role="menuitem"]');
        (settings || details)?.after(nextReview);
    } else if (review) {
        if (review === review.ownerDocument.activeElement) details?.focus();
        review.remove();
    }
    const publish = menu.querySelector('.skills-submit-hub'), nextPublish = next.querySelector('.skills-submit-hub');
    if (!publish || !nextPublish) return;
    attributes(publish, nextPublish, true);
    let after = publish;
    for (const selector of ['[data-submit-note]', '[data-submit-remedy]']) {
        const target = menu.querySelector(selector), source = next.querySelector(selector);
        if (target && source) {
            attributes(target, source);
            if (target.textContent !== source.textContent) target.textContent = source.textContent;
            after = target;
        } else if (source) {
            after.after(source);
            after = source;
        } else if (target) {
            // A focused Open Settings that the verdict no longer offers hands the caret to Publish, unlocked by then.
            if (target.contains(target.ownerDocument.activeElement)) publish.focus();
            target.remove();
        }
    }
}
