// Dialogs of the skill views of Extensions. Plain confirmations go through the shared
// openConfirmDialog; a choice between consequences is drawn as offered-answer
// cards (the question card's recipe), one chosen, the confirm button's words and
// tone following the chosen card. Cancel, Close, the backdrop, Escape and a newer
// dialog never confirm. Add source is the one two-step flow (address, then what
// was found with the one-time trust choice).
import { captureQuestionPlace, mountQuestion, openConfirmDialog } from './confirm_dialog.js';
import { apiClient, skillSourcesApi } from './api_client.js';
import { openModalDialogs } from './ui_helpers.js';
import { bindDialogFocus, bindMenu } from './ui_interactions.js';
import { restoreFocusWithoutReveal } from './scroll_fade.js';
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';
import { saidMetaParts } from './harness_presentation.js';
import { fmt, tx } from './i18n.js';
import { SHELL_ICONS } from './page_icons.js';
import {
    canUpdateWithoutReview, displayAddress, officialPromise, permissionWords, plural, publicationDisclosure, quotingWords, repositoryName, sourceAddressText,
    sourceWords, statusHtml, skillTitle, updateRejectionSentence, versionText,
} from './skill_presentation.js';

/** Mount one modal on the shared dialog chrome, over the skill's sheet where one asked it; `close(value)` settles it once. */
function mountDialog({ title, bodyHtml = '', wide = false, onSettle }) {
    const backdrop = document.createElement('div');
    backdrop.className = 'ui-modal-backdrop confirm-dialog-backdrop';
    backdrop.innerHTML = `
        <div class="ui-modal confirm-dialog skills-dialog${wide ? ' is-wide' : ''}" role="dialog" aria-modal="true" aria-labelledby="skills-dialog-title">
            <div class="ui-modal-head">
                <h3 id="skills-dialog-title">${escapeHtml(title)}</h3>
                <button type="button" class="btn btn-default btn-sm btn-glyph" data-dialog-cancel aria-label="Close" title="Close">${SHELL_ICONS.close}</button>
            </div>
            <div class="ui-modal-body">${bodyHtml}</div>
            <div class="ui-modal-actions"></div>
        </div>`;
    let settled = false;
    let disposeFocus = null;
    const dialog = backdrop.querySelector('[role="dialog"]');
    const close = (value, focus) => {
        if (settled) return;
        settled = true;
        mounted.dispose();
        disposeFocus?.(focus);
        backdrop.remove();
        onSettle(value);
    };
    const cancel = (focus) => close(null, focus);
    backdrop.addEventListener('click', (event) => {
        if (event.target === backdrop || event.target.closest('[data-dialog-cancel]')) cancel();
    });
    const mounted = mountQuestion(backdrop, cancel, { form: true });  // one for all its steps; each step binds its own focus below
    return {
        backdrop, dialog, close, cancel,
        body: dialog.querySelector('.ui-modal-body'),
        actions: dialog.querySelector('.ui-modal-actions'),
        focus(initial) {
            if (settled) return;
            disposeFocus?.({ restoreFocus: false });
            disposeFocus = bindDialogFocus(dialog, { initialFocus: initial, returnFocus: mounted.returnFocus, onEscape: cancel });
        },
    };
}

/** Offered-answer cards as one radiogroup: arrows move the choice, the chosen card takes the green tone. `written`: the
 *  detail already holds someone's words and stands as given. */
export function choiceCardsHtml(choices, selected, { label = 'Choices' } = {}) {
    return `<div class="chat-quiz-options skills-choice-cards" role="radiogroup" aria-label="${escapeHtml(label)}">${choices.map((choice) => {
        const chosen = choice.value === selected;
        return `<button type="button" class="chat-quiz-option${chosen ? ' chosen' : ''}" role="radio" aria-checked="${chosen ? 'true' : 'false'}" tabindex="${chosen ? '0' : '-1'}" data-choice="${escapeHtml(choice.value)}">
            <span class="chat-quiz-option-label">${escapeHtml(choice.label)}</span>${choice.detail ? `<span class="chat-quiz-option-detail"${choice.written ? ' data-i18n-authored' : ''}>${escapeHtml(choice.detail)}</span>` : ''}</button>`;
    }).join('')}</div>`;
}

/** Bind a rendered radiogroup; returns the current value getter. */
export function bindChoiceCards(group, onChange = () => {}) {
    const cards = () => Array.from(group.querySelectorAll('[data-choice]'));
    let value = cards().find((card) => card.getAttribute('aria-checked') === 'true')?.dataset.choice || '';
    const select = (card, focus = false) => {
        if (!card) return;
        value = card.dataset.choice;
        for (const item of cards()) {
            const chosen = item === card;
            item.classList.toggle('chosen', chosen);
            item.setAttribute('aria-checked', chosen ? 'true' : 'false');
            item.tabIndex = chosen ? 0 : -1;
        }
        if (focus) card.focus();
        onChange(value);
    };
    group.addEventListener('click', (event) => select(event.target.closest('[data-choice]')));
    group.addEventListener('keydown', (event) => {
        const list = cards();
        const index = list.indexOf(event.target.closest('[data-choice]'));
        if (index < 0) return;
        const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
        if (step) {
            event.preventDefault();
            select(list[(index + step + list.length) % list.length], true);
        } else if (event.key === 'Home' || event.key === 'End') {
            event.preventDefault();
            select(event.key === 'Home' ? list[0] : list.at(-1), true);
        }
    });
    return () => value;
}

/**
 * A choice between consequences. choices: [{value, label, detail, written, confirmLabel, tone}].
 * Resolves the chosen value, or null when cancelled in any way.
 */
export function openChoiceDialog({ title, lead = '', choices = [], selected = choices[0]?.value, note = '', footHtml = '', cancelLabel = 'Cancel', groupLabel = title }) {
    return new Promise((resolve) => {
        const host = mountDialog({
            title, wide: true, onSettle: resolve,
            bodyHtml: `${lead ? `<p>${escapeHtml(lead)}</p>` : ''}${choiceCardsHtml(choices, selected, { label: groupLabel })}${note ? `<p class="skills-dialog-note">${escapeHtml(note)}</p>` : ''}${footHtml}`,
        });
        host.actions.innerHTML = `<button type="button" class="btn btn-default" data-dialog-cancel>${escapeHtml(cancelLabel)}</button><button type="button" class="btn" data-primary data-dialog-ok></button>`;
        const ok = host.actions.querySelector('[data-dialog-ok]');
        const paint = (value) => {
            const choice = choices.find((item) => item.value === value) || choices[0];
            ok.textContent = choice?.confirmLabel || 'Continue';
            ok.className = `btn btn-${choice?.tone === 'danger' ? 'danger' : choice?.tone === 'default' ? 'default' : 'primary'}`;
        };
        const current = bindChoiceCards(host.body.querySelector('[role="radiogroup"]'), paint);
        paint(current());
        ok.addEventListener('click', () => host.close(current()));
        host.focus(() => host.body.querySelector('[aria-checked="true"]'));
    });
}

/** Capture where an action started, for either a shared confirmation or a Skills choice after a read. */
export function captureSkillQuestion(readPage) {
    const here = captureQuestionPlace(readPage);
    return (options, open = openConfirmDialog) => here() ? open(options) : null;
}

/** Skip review (B5) asks about the exact files the action read. */
export function openSkipReviewDialog({ name, sourceName = '', owner = '', permissions = [], label = 'Skip review' }) {
    const from = sourceName ? ` It comes from {source}${owner ? ', by {owner}' : ''}.` : '';
    const uses = permissionWords(permissions);
    const turnOn = label !== 'Skip review';
    return openConfirmDialog({
        title: fmt(turnOn ? 'Turn on {name} anyway?' : 'Skip review for {name}?', { name }),
        body: fmt(`${turnOn ? 'The review found problems in {name}. It will run with them' : '{name} will run without a review'}.${from}${uses.length ? ' It can use: {uses}, the keys you allow.' : ''} ${turnOn ? 'Turn it on only' : 'Skip only'} if you trust the author. Your choice is recorded.`,
            { name, source: sourceWords(sourceName), owner, uses: uses.map((word) => tx(word)).join(', ').toLowerCase() }),
        confirmLabel: turnOn ? 'Turn on anyway' : 'Skip review',
        cancelLabel: turnOn ? 'Keep it off' : 'Keep reviewing',
        danger: true,
    });
}

/**
 * Update a skill that was changed here, or whose installed original or author is unknown (B6,
 * Astra A03): merge, replace or keep. `editedByOwner`: the host recorded the
 * owner's edit of these files. `update.unsigned`: taking it chooses whose skill the copy is
 * from then on. Resolves the mode or null.
 */
export function openUpdateDialog({ name, sourceName = '', update = {}, installedVersion = '', currentVersion = '', modified = true, baseKnown = true, editedByOwner = false }, { dialog = openConfirmDialog } = {}) {
    const version = versionText(update.version) || { own: 'the new version' };
    const differ = `differ from ${installedVersion ? '{installed}' : 'the version'} you installed${currentVersion && currentVersion !== installedVersion ? ' (your copy says {current})' : ''}`;
    const changed = baseKnown && modified;
    const lead = (changed || !baseKnown) && fmt(!baseKnown ? 'The original files of {name} aren’t known, so Ouroboros can’t tell whether this copy was changed here.'
        : editedByOwner ? `You changed {name} on this computer: its files ${differ}.` : `{name} was changed on this computer: its files ${differ}.`,
        { name, installed: versionText(installedVersion), current: versionText(currentVersion) });
    const whose = update.unsigned && fmt('The author of your copy of {name} isn’t recorded, and several authors can publish a skill of that name.', { name });
    const by = update.author ? ' by {author}' : '', author = update.author || '';
    const title = fmt(`Update {name} to {version}${by}?`, { name, version, author });
    const replaced = fmt(`You get {version} exactly as published${by}${sourceName ? ' in {source}' : ''}${whose ? ', and later updates come from this author' : ''}. Your ${changed ? 'changed version' : 'current copy'} is kept until the next update; ask Ouroboros if you need anything from it.`,
        { version, author, source: sourceWords(sourceName) });
    // A registry's update (it names no digest) is taken whole or not at all: no merge, no release to skip.
    if (update.digest === '') {
        return dialog({ title, body: saidMetaParts([lead, whose, replaced], ' '), confirmLabel: changed ? 'Replace my changes' : 'Replace this copy', danger: true }).then((ok) => (ok === true ? 'replace' : null));
    }
    return openChoiceDialog({
        title,
        lead,
        groupLabel: 'What to keep',
        choices: [
            { value: 'merge', label: 'Ask Ouroboros to update and keep my changes', confirmLabel: 'Ask Ouroboros', tone: 'primary',
                detail: baseKnown
                    ? fmt('Ouroboros installs {version}, re-applies your changes where they still fit and reviews the result. It tells you in chat what it could not keep.', { version })
                    : fmt('Ouroboros compares your copy with {version} and carries over what it can, then reviews the result. It tells you in chat what it could not keep.', { version }) },
            { value: 'replace', label: 'Update and replace my changes', confirmLabel: 'Replace my changes', tone: 'danger',
                detail: replaced },
            // The host records the skipped release: this one is not offered again, a newer one is.
            { value: 'keep', label: 'Keep my version', confirmLabel: 'Keep my version', tone: 'default',
                detail: fmt('Stay on your changed copy. {version} isn’t offered again; a newer version will be.', { version: versionText(update.version) || { own: 'This version' } }) },
        ],
    });
}

/** The rejected release, not a newer catalog candidate, is what the owner confirms. */
export async function updateWithoutReview(skill, { dialog = openConfirmDialog, update = skillSourcesApi.updateSkill } = {}) {
    const release = skill.install?.update_rejected;
    if (!canUpdateWithoutReview(skill.install)) return null;
    const confirmed = await dialog({
        title: fmt(`Update {name} to {version}${release.author ? ' by {author}' : ''} without review?`, { name: skill.name, version: release.version, author: release.author || '' }),
        body: saidMetaParts([updateRejectionSentence(release), 'This replaces your current copy with that exact version and lets it run without review. Your choice is recorded.'], ' '),
        confirmLabel: 'Update without review', cancelLabel: 'Keep the previous version', danger: true,
    });
    if (confirmed !== true) return null;
    return update(skill.name, 'replace', release.digest, '', { skipReview: true });
}

/**
 * Connect tools (owner decision): the host's passive preview, one shared confirmation naming what will run and
 * every other server turning MCP on starts, then the confirm with the preview's settings digest and payload revision.
 * Resolves the confirm's answer, or null when nothing was asked or the owner cancelled.
 */
export async function connectSkillTools(skill, { dialog = openConfirmDialog, api = apiClient } = {}) {
    const preview = await api.skillMcpConnectPreview(skill.name);
    const servers = preview.servers || [];
    const conflict = servers.find((server) => server.change === 'conflict');
    if (!preview.ready || conflict) {
        // The host's blockers are readiness tokens and launch diagnostics: the body says the outcome, Details keep them.
        const blockers = preview.blockers || [];
        await dialog({ title: fmt('{skill} can’t connect its tools yet', { skill: skillTitle(skill) }), alert: true,
            body: conflict ? fmt('{conflict}. Remove or rename that server in Extensions → All MCP servers.', { conflict: conflict.conflict })
                : 'It can’t run them now, so nothing was changed.',
            details: conflict ? null : { summary: 'What stops it', rows: [
                ...(blockers.length ? [{ label: blockers.length > 1 ? 'Reasons' : 'Reason', value: blockers.join('; '), authored: true }] : []),
                ...(preview.next_action ? [{ label: 'Next step', value: preview.next_action }] : []),
            ] } });
        return null;
    }
    if (!preview.changed) return { ok: true, saved: false, changed: false };
    const others = preview.other_servers || [];
    const names = (changes) => servers.filter((server) => changes.includes(server.change)).map((server) => server.title || server.id).join(', ');
    const added = names(['add']), again = names(['enable', 'repair']);
    // Several phrases make this question, some with a server's name: each is said here (`composed`), and a command or a folder stands as written.
    const confirmed = await dialog({
        title: fmt('Connect the tools of {skill}?', { skill: skillTitle(skill) }), composed: true,
        body: [added && fmt('Ouroboros adds {servers} to MCP servers.', { servers: added }), again && fmt('Ouroboros turns {servers} on again in MCP servers.', { servers: again }),
            preview.enables_mcp && tx('It turns MCP on.'), tx('Ouroboros starts the server to list its tools, then uses it for tool calls.'),
            others.length && fmt(`Turning MCP on also starts {n} ${others.length === 1 ? 'server' : 'servers'} previously enabled in Settings: {names}.`,
                { n: others.length, names: others.map((item) => item.name || item.id).join(', ') })].filter(Boolean).join(' '),
        details: { summary: 'What will run', rows: servers.flatMap((server) => [
            { label: server.title || server.id, value: [server.executable?.command, ...(server.executable?.args || [])].filter(Boolean).join(' '), authored: true },
            { label: tx('Folder'), value: server.executable?.cwd || '', authored: true },
            { label: tx('Lifetime'), value: `${server.task_session ? 'one process per task' : 'one process per call'}${server.browser_policy ? '; Ouroboros checks its browser requests' : ''}` },
        ]).concat(preview.grant_note ? [{ label: tx('Access'), value: preview.grant_note, authored: true }] : []) },
        confirmLabel: tx('Connect tools'),
    });
    if (confirmed !== true) return null;
    return api.skillMcpConnect(skill.name, { expected_content_hash: preview.content_hash, settings_digest: preview.settings_digest,
        confirm_other_servers: others.length > 0 });
}

/** Two skills with one name (B5b): keep mine or use the other. Resolves 'keep' | 'replace' | null. */
export function openCompareDialog({ mine = {}, other = {} }) {
    const line = (skill) => [skill.name, skill.official ? tx('Official') : '', sourceWords(skill.source), skill.owner ? fmt('by {owner}', { owner: skill.owner }) : '',
        skill.version ? versionText(skill.version) : '', tx(skill.state || ''), tx(skill.popularity || '')].filter(Boolean).join(' · ');
    return openChoiceDialog({
        title: fmt('Two skills are called “{name}”', { name: mine.name || other.name }),
        lead: 'You can have one skill with this name. Which one should Ouroboros use?',
        groupLabel: 'Which skill',
        choices: [
            { value: 'keep', label: 'Keep yours', detail: `${line(mine)}\n${mine.description || ''}`, written: true, confirmLabel: 'Keep mine', tone: 'primary' },
            { value: 'replace', label: 'Use this one instead', detail: `${line(other)}\n${other.description || ''}`, written: true, confirmLabel: 'Use this one', tone: 'danger' },
        ],
        // The host replaces in one install, by its source's setting as it finds it then, and keeps the replaced copy as its backup.
        note: 'Keeping yours changes nothing. Using the other one replaces yours and keeps a backup of it; its source’s setting in Sources decides whether it is reviewed first.',
    });
}

/** Where a skill is published (B10). Resolves the selected choice, including its visibility, or null. */
export function openPublishDestinationDialog({ name, choices = [], changed = false, createMySkills = () => skillSourcesApi.mySkills() }) {
    return new Promise((resolve) => {
        const host = mountDialog({ title: fmt('Publish {name}', { name }), wide: true, onSettle: resolve });
        const destinations = choices.length ? [...choices] : [{ value: 'default', private: false, label: 'OuroborosHub', detail: 'Share it in the public catalog.' }];
        let selected = destinations[0].value;
        let connected = null;
        const current = () => destinations.find((choice) => choice.value === selected);
        const paint = (error = '') => {
            host.body.innerHTML = `<p>${changed ? 'Where should your changed version go?' : 'Where should it go?'}</p>
                ${choiceCardsHtml(destinations, selected, { label: 'Destination' })}
                ${connected ? `<p class="ui-status" data-tone="ok" role="status" data-my-skills-status>${escapeHtml(connected.status)}</p>` : '<button type="button" class="btn btn-default" data-create-my-skills>Create or connect «My skills» on GitHub</button>'}
                ${error ? `<p class="skills-dialog-note" role="alert">${escapeHtml(error)}</p>` : ''}
                <p class="skills-dialog-note" data-publication-disclosure></p>
                <p class="skills-dialog-note">Ouroboros first checks it for secrets and problems.</p>`;
            host.actions.innerHTML = '<button type="button" class="btn btn-default" data-dialog-cancel>Cancel</button><button type="button" class="btn" data-primary data-dialog-ok>Check and publish</button>';
            const disclose = () => { host.body.querySelector('[data-publication-disclosure]').textContent = quotingWords(publicationDisclosure(current()?.private, current()?.repository), repositoryName(current()?.repository), 'repository'); };
            bindChoiceCards(host.body.querySelector('[role="radiogroup"]'), (value) => { selected = value; disclose(); });
            disclose();
            host.actions.querySelector('[data-dialog-ok]').addEventListener('click', () => host.close(current()));
            host.body.querySelector('[data-create-my-skills]')?.addEventListener('click', async (event) => {
                event.currentTarget.disabled = true;
                event.currentTarget.textContent = 'Connecting My skills…';
                host.actions.querySelector('[data-dialog-ok]').disabled = true;
                try {
                    const choice = await createMySkillsDestination(createMySkills);
                    if (!host.dialog.isConnected) return;
                    const index = destinations.findIndex((item) => item.value === choice.value);
                    if (index < 0) destinations.push(choice); else destinations[index] = choice;
                    selected = choice.value;
                    connected = choice;
                    paint();
                } catch (err) {
                    if (host.dialog.isConnected) paint(err.message);
                }
            });
            host.focus(() => host.body.querySelector('[aria-checked="true"]'));
        };
        paint();
    });
}

/** Translate the route's typed outcome; a successful connect does not publish any files. */
export async function createMySkillsDestination(create) {
    try {
        const answer = await create();
        if (answer?.ok !== true || !answer.source?.id) throw { body: answer };
        const visibility = answer.private === true ? ' (private)' : answer.private === false ? ' (public)' : '';
        return { value: `source:${answer.source.id}`, private: typeof answer.private === 'boolean' ? answer.private : undefined,
            repository: answer.repository, label: fmt(`{source} — {repository}${visibility}`, { source: answer.source.name, repository: answer.repository }),
            status: fmt(`${answer.created ? 'Created' : 'Connected'} {repository}${visibility}.`, { repository: answer.repository }),
            detail: 'Your other Ouroboros installs can read it when you connect this source.' };
    } catch (error) {
        const code = error?.body?.code;
        throw new Error({
            no_token: 'Add GITHUB_TOKEN in Settings › Accounts and keys, then try creating My skills again.',
            cannot_create: 'GitHub couldn’t create or connect My skills; allow repository access for GITHUB_TOKEN in Settings › Accounts and keys, then try again.',
            failed: 'My skills couldn’t be connected; check your GitHub connection and try again.',
        }[code] || 'My skills couldn’t be connected; check your GitHub connection and try again.');
    }
}

/** Change a source's trust later (UX §6.3). Resolves 'trusted' | 'review' | null. */
export function openTrustDialog(source, { installedCount = 0 } = {}) {
    const trusted = source.trust === 'trusted';
    return openChoiceDialog({
        title: fmt('How should skills from {source} install?', { source: sourceWords(source.name) }),
        lead: installedCount
            ? `This applies to new installs and updates. The ${plural(installedCount, 'skill')} you already installed from it keep running as they are.`
            : 'This applies to new installs and updates.',
        groupLabel: 'Trust',
        selected: source.trust === 'trusted' ? 'trusted' : 'review',
        choices: trustChoices(source.name).map((choice) => ({
            ...choice,
            confirmLabel: choice.value === source.trust ? 'Keep it' : (choice.value === 'trusted' ? fmt('Trust {source}', { source: sourceWords(source.name) }) : 'Review from now on'),
            tone: choice.value === 'trusted' && !trusted ? 'danger' : 'primary',
        })),
    });
}

/** The two trust cards shared by Add source, the trust dialog and first start (one intent, one control). */
export function trustChoices(name = '') {
    return [
        { value: 'review', label: 'Review each skill before it runs',
            detail: 'Ouroboros reads each skill and records what it found before the skill runs or gets your keys. You can still skip a review. A review sends the skill’s files to your review models.' },
        { value: 'trusted', label: name ? fmt('Trust {source} — install without review', { source: sourceWords(name) }) : 'Trust this source — install without review',
            detail: 'Skills install at once and run without a review — including future updates and skills added later. Choose this only for a source you or your team control. While automatic keys are on, they get the keys they ask for.' },
    ];
}

/** A form like the others here: an alert that comes late leaves the name being typed whole. */
export function openRenameSourceDialog(source) {
    return openConfirmDialog({ title: fmt('Rename {source}', { source: sourceWords(source.name) }), body: 'The name is shown on its skills’ cards.',
        input: true, initialValue: source.name, confirmLabel: 'Rename', form: true });
}

export function openRemoveSourceDialog(source, installedNames = []) {
    const some = installedNames.length;
    const whole = source.id === '#list';
    return openConfirmDialog({
        title: whole ? 'Go back to the default sources?' : fmt('Remove {source}?', { source: sourceWords(source.name) }),
        // A saved list nobody can read, or one source of it this version cannot use: nothing of it is in Browse now.
        body: whole
            ? 'The default sources come back, and what the saved list says now is deleted. If you still need it, copy it from settings.json first.'
            : source.unusable ? 'It is not in use now. What your settings say about it is deleted.' : some
            ? fmt(`You have {n} ${some === 1 ? 'skill' : 'skills'} from it: {names}. They keep working without updates; uninstall any of them from Installed.${source.kind === 'hub' ? ' You can add this source back any time with Add source.' : ''}`,
                { n: some, names: installedNames.join(', ') })
            : `Its skills disappear from Browse.${source.kind === 'hub' ? ' You can add this source back any time with Add source.' : ''}`,
        confirmLabel: whole ? 'Use the default sources' : 'Remove source', danger: true,
    });
}

export function sourceProbeWarning(probe) {
    return probe?.warning === 'not_encrypted'
        ? 'This address is not encrypted: anyone on the network path could change what you install.' : '';
}

/**
 * What the owner typed as the host reads it: every repository address form git takes (scheme://, user@host:path),
 * else a folder on the computer running Ouroboros. A revision or subfolder goes with either; a folder refuses them.
 */
export function sourceTarget(address, { revision = '', subfolder = '' } = {}) {
    const value = String(address || '').trim();
    const view = Object.fromEntries(Object.entries({ revision, subfolder })
        .map(([key, text]) => [key, String(text || '').trim()]).filter(([, text]) => text));
    const repository = /^(https?|ssh|file):\/\//i.test(value) || /^[A-Za-z0-9._-]+@[A-Za-z0-9.-]+:\S+$/.test(value);
    return { [repository ? 'url' : 'path']: value, ...view };
}

/** What a checked repository source will read: the revision it follows or the commit it stays at, and its folder. */
export function sourceViewSentence({ revision = '', subfolder = '' } = {}, commit = '') {
    const short = String(commit || '').slice(0, 7);
    const pinned = /^[0-9a-f]{40}$/i.test(revision);
    const at = pinned ? 'Stays at commit {commit}: its skills don’t update' : `Follows ${revision ? '{revision}' : 'the default branch'}${short ? ' (now at {commit})' : ''}`;
    return fmt(`${at}${subfolder ? ', reading the folder {folder}' : ''}.`, { commit: pinned ? revision.slice(0, 7) : short, revision, folder: subfolder });
}

/** What a source could not offer, one press away: a warning count that opens to the exact reasons. */
export function sourceProblemsHtml(problems = [], { open = false } = {}) {
    if (!problems.length) return '';
    return `<details class="skills-source-problems"${open ? ' open' : ''}><summary>${statusHtml(escapeHtml(plural(problems.length, 'problem')), 'warn')}</summary>
        <ul>${problems.map((problem) => `<li data-i18n-authored>${escapeHtml(problem)}</li>`).join('')}</ul></details>`;
}

/** The build's suggested repositories as offered cards; choosing one checks it, nothing is added by itself. */
function suggestionsHtml(suggestions) {
    if (!suggestions.length) return '';
    return `<p class="skills-dialog-lead">Suggested sources</p>
        <div class="chat-quiz-options skills-suggestions">${suggestions.map((item, index) => `<button type="button" class="chat-quiz-option" data-source-suggestion="${index}">
            <span class="chat-quiz-option-label" data-i18n-authored>${escapeHtml(item.name)}</span><span class="chat-quiz-option-detail" data-i18n-authored>${escapeHtml([sourceAddressText(item), item.about].filter(Boolean).join('\n'))}</span></button>`).join('')}</div>
        <p class="skills-dialog-note">This build of Ouroboros suggests them. Choosing one checks it; nothing is added until you add it.</p>`;
}

// Why a step of Add source refused, already said in the interface's language: the host's own words stay as it wrote them.
const refusalHtml = (error) => (error ? `<p class="ui-status skills-dialog-error" data-tone="danger" role="alert" data-i18n-authored>${escapeHtml(error)}</p>` : '');

/**
 * Add source, step 1 (address, an optional revision and folder, or a build's suggestion) then step 2 (what
 * was found, its name, the one-time trust choice). `api` = {probe, add}. Resolves the added source or null.
 */
export function openAddSourceDialog({ api, initialAddress = '', suggestions = [] } = {}) {
    return new Promise((resolve) => {
        const host = mountDialog({ title: 'Add a source', wide: true, onSettle: resolve });
        const offered = suggestions.filter((item) => item && !item.connected && item.url);
        let probe = null;
        let address = initialAddress;
        let view = { revision: '', subfolder: '' };
        let picked = null;
        let busy = false;
        const stepOne = (error = '') => {
            host.body.innerHTML = `
                <p>Paste a link to a skills repository or catalog, or a folder.</p>
                <label class="ui-field skills-add-field"><span>Address</span>
                    <input class="ui-control" type="text" data-source-address autocomplete="off" spellcheck="false" value="${escapeHtml(address)}" aria-describedby="skills-add-help">
                </label>
                <p class="skills-dialog-note" id="skills-add-help">Any Git address: https://, ssh://, git@host:path or file://. A private repository uses your Git sign-in on this computer. A folder on the computer running Ouroboros works too.</p>
                <details class="skills-add-more"${view.revision || view.subfolder ? ' open' : ''}><summary>Branch, tag or folder</summary>
                    <div class="skills-add-more-fields">
                        <label class="ui-field skills-add-field"><span>Branch, tag or commit</span>
                            <input class="ui-control" type="text" data-source-revision autocomplete="off" spellcheck="false" placeholder="main, v1.2 or a full commit id" value="${escapeHtml(view.revision)}">
                        </label>
                        <label class="ui-field skills-add-field"><span>Folder in the repository</span>
                            <input class="ui-control" type="text" data-source-subfolder autocomplete="off" spellcheck="false" placeholder="skills/team" value="${escapeHtml(view.subfolder)}">
                        </label>
                        <p class="skills-dialog-note">Empty fields read the default branch from the top folder.</p>
                    </div>
                </details>
                ${refusalHtml(error)}
                ${suggestionsHtml(offered)}`;
            host.actions.innerHTML = '<button type="button" class="btn btn-default" data-dialog-cancel>Cancel</button><button type="button" class="btn" data-primary data-add-check>Check</button>';
            const input = host.body.querySelector('[data-source-address]');
            const field = (name) => host.body.querySelector(`[data-source-${name}]`);
            const controls = [input, field('revision'), field('subfolder')];
            const check = async () => {
                // One check at a time, and what it reads is what step two shows and Add sends: its fields stay
                // read-only until it answers (both answers draw a new step).
                if (busy || !input.value.trim()) return;
                address = input.value.trim();
                view = { revision: field('revision').value.trim(), subfolder: field('subfolder').value.trim() };
                busy = true;
                for (const control of controls) control.readOnly = true;
                const button = host.actions.querySelector('[data-add-check]');
                button.disabled = true;
                button.textContent = 'Checking…';
                try {
                    probe = await api.probe(sourceTarget(address, view));
                    if (probe?.error || !Array.isArray(probe?.found) || !probe.found.length) {
                        busy = false;
                        return stepOne(probe?.error || tx('No skills found here. A source is a repository with skill folders (each with a SKILL.md) or a catalog file.'));
                    }
                    busy = false;
                    stepTwo();
                } catch (err) {
                    busy = false;
                    stepOne(fmt('Couldn’t reach this address: {error}', { error: err?.message || err }));
                }
            };
            host.actions.querySelector('[data-add-check]').addEventListener('click', check);
            for (const control of controls) {
                control.addEventListener('input', () => { picked = null; });
                control.addEventListener('keydown', (event) => { if (event.key === 'Enter' && !event.isComposing) { event.preventDefault(); check(); } });
            }
            host.body.querySelector('.skills-suggestions')?.addEventListener('click', (event) => {
                const item = offered[Number(event.target.closest('[data-source-suggestion]')?.dataset.sourceSuggestion)];
                if (!item || busy) return;
                picked = item;
                input.value = item.url;
                field('revision').value = item.commit || item.ref || '';
                field('subfolder').value = item.path || '';
                check();
            });
            host.focus(input);
        };
        const stepTwo = (error = '') => {
            const found = probe.found.slice(0, 12).join(', ') + (probe.found.length > 12 ? ` … +${probe.found.length - 12}` : '');
            const named = picked?.name || probe.suggested_name || displayAddress(address).split('/').filter(Boolean).at(-1) || 'New source';
            host.body.innerHTML = `
                <p class="ui-status" data-tone="ok">${escapeHtml(fmt(`Found {n} ${probe.found.length === 1 ? 'skill' : 'skills'}${probe.suggested_name ? ' — “{name}”' : ''}${probe.owner ? ' by {owner}' : ''}`,
                    { n: probe.found.length, name: probe.suggested_name, owner: probe.owner }))}</p>
                <p class="skills-dialog-note" data-i18n-authored>${escapeHtml(found)}</p>
                ${probe.commit ? `<p class="skills-dialog-note" data-source-view>${escapeHtml(sourceViewSentence(view, probe.commit))}</p>` : ''}
                ${sourceProblemsHtml(probe.problems || [], { open: true })}
                ${sourceProbeWarning(probe) ? `<p class="skills-dialog-note" data-source-warning>${sourceProbeWarning(probe)}</p>` : ''}
                <label class="ui-field skills-add-field"><span>Name</span>
                    <input class="ui-control" type="text" data-source-name value="${escapeHtml(named)}" aria-describedby="skills-add-name-help">
                </label>
                <p class="skills-dialog-note" id="skills-add-name-help">Shown on its skills’ cards.</p>
                <p class="skills-dialog-lead">How should skills from this source be installed?</p>
                ${choiceCardsHtml(trustChoices(), 'review', { label: 'Trust' })}
                <p class="skills-dialog-note">You choose once. You can change it later in Sources.</p>
                ${refusalHtml(error)}`;
            host.actions.innerHTML = '<button type="button" class="btn btn-default" data-add-back>Back</button><button type="button" class="btn" data-primary data-add-ok>Add source</button>';
            const trust = bindChoiceCards(host.body.querySelector('[role="radiogroup"]'));
            host.actions.querySelector('[data-add-back]').addEventListener('click', () => stepOne());
            host.actions.querySelector('[data-add-ok]').addEventListener('click', async () => {
                const name = host.body.querySelector('[data-source-name]').value.trim();
                if (!name || busy) return;
                busy = true;
                try {
                    const result = await api.add({ ...sourceTarget(address, view), name, trust: trust() });
                    busy = false;
                    host.close(result?.source || result || { name });
                } catch (err) {
                    busy = false;
                    stepTwo(err?.message || String(err));
                }
            });
            host.focus(host.body.querySelector('[data-source-name]'));
        };
        stepOne();
    });
}

/** Suggested trust choices and their consequence, before the owner confirms. */
export function firstStartTrustHtml(rows = []) {
    const choice = (row) => `<div class="skills-first-row" data-row="${escapeHtml(row.id)}">
                <div class="skills-first-name"><strong data-i18n-authored>${escapeHtml(row.name)}</strong>${row.markHtml || ''}<span class="skills-first-about">${escapeHtml(row.about || '')}</span></div>
                <div class="ui-segment-group skills-trust-segments" role="radiogroup" aria-label="${escapeHtml(fmt('How skills from {source} install', { source: row.name }))}">
                    ${[['trusted', 'Install without review'], ['review', 'Review each skill']].map(([value, label]) => `<button type="button" class="ui-segment${row.trust === value ? ' active' : ''}" role="radio" aria-checked="${row.trust === value ? 'true' : 'false'}" data-trust="${value}">${label}</button>`).join('')}
                </div></div>`;
    return `<p>Ouroboros comes connected to its public hub. Confirm how its skills install — you do this once.</p>
        <div class="skills-first-rows">${rows.map(choice).join('')}</div>
        <p class="skills-dialog-note">Suggested choices apply until you choose. Official doesn’t skip the review by itself: if you choose “Review each skill” for Ouroboros, its Official skills are reviewed too. A review sends the skill’s files to your review models.</p>
        <p class="skills-dialog-note">You choose once. You can change it later in Extensions → Browse more → Sources.</p>`;
}

/** First start of the public hub (B3). Resolves {id: trust} or null (Later). */
export function openFirstStartDialog(rows = []) {
    return new Promise((resolve) => {
        const host = mountDialog({
            title: 'How should skills from the Ouroboros hub install?', wide: true, onSettle: resolve,
            bodyHtml: firstStartTrustHtml(rows),
        });
        host.actions.innerHTML = '<button type="button" class="btn btn-default" data-dialog-cancel>Later</button><button type="button" class="btn" data-primary data-first-ok>Confirm</button>';
        host.body.addEventListener('click', (event) => {
            const button = event.target.closest('[data-trust]');
            if (!button) return;
            for (const sibling of button.parentElement.querySelectorAll('[data-trust]')) {
                const on = sibling === button;
                sibling.classList.toggle('active', on);
                sibling.setAttribute('aria-checked', on ? 'true' : 'false');
            }
        });
        host.actions.querySelector('[data-first-ok]').addEventListener('click', () => {
            const out = {};
            for (const row of host.body.querySelectorAll('[data-row]')) {
                out[row.dataset.row] = row.querySelector('[data-trust].active')?.dataset.trust || 'review';
            }
            host.close(out);
        });
        // It opens by itself or after a read, so on a choice, as its siblings do: a key meant for what was open confirms nothing.
        host.focus(() => host.body.querySelector('[aria-checked="true"]'));
    });
}

/**
 * The Official mark's promise, opened by touch or keyboard next to the mark (no hover). `returnFocus` finds the mark
 * again where a late read may draw it anew under the open promise.
 */
export function openOfficialExplanation(anchor, source = null, returnFocus = () => null) {
    const popup = document.createElement('div');
    popup.className = 'ui-popup skills-mark-popup';
    popup.setAttribute('role', 'dialog');
    popup.setAttribute('aria-label', 'Official');
    popup.innerHTML = `<p>${escapeHtml(officialPromise(source))}</p><button type="button" class="btn btn-default btn-sm" role="menuitem" data-popup-close>Close</button>`;
    document.body.appendChild(popup);
    const binding = bindMenu(popup, { anchor, onClose: () => {
        // A repaint took the mark this opened from: focus that went nowhere else returns to the one drawn in its place.
        const { activeElement, body } = document;  // pressing Close in WebKit leaves it on the body
        const orphaned = !anchor.isConnected && (popup.contains(activeElement) || activeElement === body);
        popup.remove();
        if (orphaned) restoreFocusWithoutReveal(returnFocus());
    } });
    popup.querySelector('[data-popup-close]').addEventListener('click', () => binding.close({ restoreFocus: true }));
    return binding;
}

let officialPress = 0;
/**
 * Explain a mark bound to a source from that source's row as `read` answers it (null: the neutral promise). A read may
 * draw the mark again, before the promise opens and under it, so the press holds its source, card and view, not the node:
 * the promise opens beside the mark then drawn and gives focus back to the latest one. The newest press is the one explained.
 */
export async function explainOfficialMark(mark, readPage, read) {
    const press = ++officialPress;
    const here = captureQuestionPlace(readPage);
    const view = mark.closest('.skills-tab-panel');
    const { officialSource } = mark.dataset;
    const { skill, skillRow } = mark.closest('.skills-card').dataset;  // an installed card's own; Sources is one card without them
    const source = await read();
    if (press !== officialPress || !here()) return;
    const drawn = () => [...view.querySelectorAll('[data-official-mark]')].find((node) => {
        const card = node.closest('.skills-card').dataset;
        return node.dataset.officialSource === officialSource && card.skill === skill && card.skillRow === skillRow;
    });
    const anchor = drawn();
    if (anchor) openOfficialExplanation(anchor, source, drawn);
}
