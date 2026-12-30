// The Review step of first-run setup: how Ouroboros will work, one quiet row for each choice, before the one Start saves
// it. A row says what was chosen and, muted under it, what holds it or what is still to come; its Change goes to the
// step it was chosen on. The skills step paints its own two rows (Skills and a connection card's) into the node left
// for them and the limits step hands over its three, so no choice is worded twice. Late reads rewrite only the rows
// whose words moved. What waits for the person stands over the rows, and only then: the question about programs that give
// no helper, and what Start goes on without until it is taken back. Under them stands a way out of a refused Start. What
// the server fills in by itself (models by role, helpers, reviewers) is changed in Settings › Models and Agents.
import { compactModel } from './harness_presentation.js';
import { waitHtml } from './harness_login_steps.js';
import { WITH_HELPERS, familyLabels } from './onboarding_agents_step.js';
import { planName } from './onboarding_way.js';
import { fluentIcon } from './page_icons.js';
import { apiConnections, routeModelFields } from './route_editor_primitives.js';
import { reviewPoolRows } from './subagents_settings.js';
import { fmt, listWords, tx } from './i18n.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

const trim = (value) => String(value ?? '').trim();
// A kind whose key's own note (the setup contract's field) says who routes its requests: said once more before Start
// while a key of it can send.
const ROUTING_NOTES = { aimlapi: 'AIMLAPI_API_KEY' };
// Why signed-in programs give no helper (`OnboardingProgramFailure`), said of one of them or of `several`.
const CAUSES = {
    empty: () => '{names} listed no models.',
    unreadable: () => 'I could not read the models of {names}.',
    incompatible: (several) => (several ? '{names} do not list a model my helpers need.' : '{names} does not list a model my helpers need.'),
};

/** One row: a glyph, what it is about, what was chosen with a quieter line under it, and Change. `value` and `note` are
 *  finished words (`fmt`), or a name to be shown as written (`authored`). `change`: the attributes of its button, ''
 *  for a row that is changed elsewhere. */
export function reviewRowHtml({ icon, title, value, note = '', authored = false, change = '' }) {
    return `<div class="review-row"><span class="review-row-icon">${fluentIcon(icon, 18)}</span>
        <span class="review-row-title">${escapeHtml(title)}</span>
        <span class="review-row-value"><b ${authored ? 'data-i18n-authored' : 'data-i18n-fmt="review"'}>${escapeHtml(value)}</b>${note
            ? `<small data-i18n-fmt="review">${escapeHtml(note)}</small>` : ''}</span>
        ${change ? `<button type="button" class="btn btn-ghost btn-sm" ${change} aria-label="${escapeHtml(`Change ${title}`)}">Change</button>` : ''}</div>`;
}

/**
 * The step over the wizard's `env` (onboarding_wizard.js). `limitsRows()`: the rows of the limits step;
 * `keySaid(stateKey)`: what a provider answered instead of taking its key; `reads()`: what the wizard has read.
 */
export function createSummaryStep({ bootstrap = {}, contract = {}, state, limitsRows, keySaid = () => '', reads, go = () => {},
    recover = {}, failure = () => null }) {
    const meta = (contract.steps || []).find((step) => step.id === 'summary') || {};
    let confirmedFor = '';  // the helpers' list «without reviewers» was ticked for; another list asks again

    const isMain = (id, { thinks }) => thinks?.kind === 'subscription' && id === thinks.source;
    const reviewers = ({ catalog }) => [...new Set(reviewPoolRows(catalog).map((row) => compactModel(routeModelFields(row.route || {}).model) || row.subagent_id))];
    const programs = (ids, { agents }) => familyLabels(ids, agents.snapshot, { catalogKnown: agents.catalogKnown })
        .map((label, index) => (ids[index] === 'codex' ? planName('codex') : label));

    // Helpers are named as the list Start would save has them, so by nobody while there is no such list.
    function signinRow(read) {
        const { thinks, catalog, agents: { without, question, previewError, unchecked, asking } } = read;
        const list = question || previewError || without.skip || catalog?.enabled === false ? [] : (catalog?.items || []).filter((row) => row.enabled !== false);
        const names = programs([...new Set(list.map((row) => routeModelFields(row.route).harness))].filter((id) => id && !isMain(id, read) && !without.leftOut.includes(id)), read);
        const said = (contract.providerFields || []).map(({ stateKey }) => trim(state[stateKey]) && keySaid(stateKey)).find(Boolean);
        // While the list is asked for, the one at hand is not the one Start saves: nobody is named, and the line stays.
        const note = [thinks?.error, said, thinks?.before && fmt('before: {name}', { name: thinks.before.name }),
            !asking && names.length && fmt('helpers: {names}', { names: names.join(', ') }), unchecked && tx('accounts not checked')].filter(Boolean).join(' · ');
        return { icon: 'key', title: 'Sign-in', value: thinks?.name || tx('Not chosen'), authored: Boolean(thinks?.name), step: 'accounts',
            note: note || (asking && names.length ? '\u00a0' : '') };
    }

    const html = ({ step, ...row }) => reviewRowHtml({ ...row, change: step ? `data-review-change="${escapeHtml(step)}"` : '' });
    const above = (read) => html(signinRow(read));
    const below = () => limitsRows().map(html).join('');

    // What keeps the helpers from being ready, each cause once, then Try again and the one way on the host allows, always by
    // the programs' names. While they are asked about again the words stay.
    function questionHtml(read) {
        const { question, asking } = read.agents;
        if (!question) return '';
        const said = Object.entries(CAUSES).map(([reason, words]) => [words, question.programs.filter((row) => row.reason === reason).map(({ harness }) => harness)])
            .filter(([, ids]) => ids.length).map(([words, ids]) => fmt(words(ids.length > 1), { names: listWords(programs(ids, read)) })).join(' ') || tx('I could not get my helpers ready.');
        const ways = `<button type="button" class="btn btn-default" data-review-again>Try again</button>${question.way
            ? `<button type="button" class="btn btn-default" data-review-without data-i18n-fmt="review">${escapeHtml(fmt('Go on without {names}', { names: leftNames(question.way.names, read) }))}</button>` : ''}`;
        return `<div class="review-answer review-ways" data-review-question><span data-i18n-fmt="review">${escapeHtml(said)}</span>${asking ? waitHtml(fmt('Asking again')) : ways}${question.detail
            ? `<details class="ui-disclosure"><summary>Details</summary><pre class="ui-result-details" data-i18n-server>${escapeHtml(question.detail)}</pre></details>` : ''}</div>`;
    }
    // The plan that thinks goes on thinking: only its helper is left out.
    const leftNames = (ids, read) => listWords(programs(ids, read).map((name, index) => (isMain(ids[index], read) ? fmt('{name} as a helper', { name }) : name)));

    // What Start goes on without, that the sign-ins stay where a read says so, and who checks the work, by name and only from
    // the answer Start would save. Each sentence is translated by itself.
    function withoutWords(read) {
        const { without: { leftOut }, asking, ready, previewError } = read.agents, one = leftOut.length === 1, names = reviewers(read);
        const signed = leftOut.every((id) => (state.agentsConnected || []).includes(id));
        return [fmt('I start without {names}.', { names: leftNames(leftOut, read) }),
            signed ? tx(one ? 'It stays signed in; you can add it later in Settings › Agents.' : 'They stay signed in; you can add them later in Settings › Agents.')
                : tx(one ? 'You can add it later in Settings › Agents.' : 'You can add them later in Settings › Agents.'),
            asking ? '' : ready ? (names.length ? fmt('My work is checked by {names}.', { names: listWords(names) }) : tx('My main model checks its own work.'))
                : previewError ? tx('I could not choose who checks my work yet.') : ''].filter(Boolean).join(' ');
    }
    function withoutHtml(read) {
        const { without: { leftOut }, asking, question } = read.agents;
        return leftOut.length ? `<div class="review-answer review-ways" data-review-left><span data-i18n-fmt="review">${escapeHtml(withoutWords(read))}</span>${asking && !question
            ? waitHtml(fmt('Choosing who checks my work')) : ''}<button type="button" class="btn btn-default" data-review-back${state.saving ? ' disabled' : ''}>Take it back</button></div>` : '';
    }
    // Taken back, they are asked about again: the place stays until the answer, and the focus in it.
    const askHtml = (read) => questionHtml(read) + withoutHtml(read)
        || (shown.ask && read.agents.asking ? `<div class="review-answer review-ways">${waitHtml(fmt('Asking again'))}</div>` : '');

    // The routing words of every kind an enabled, configured key of this draft serves, each once.
    const routingWords = (read) => [...new Set(apiConnections(read.draft, contract.providerProfiles || {})
        .filter((entry) => entry.enabled && entry.configured && ROUTING_NOTES[entry.kind])
        .map((entry) => trim((contract.providerFields || []).find((field) => field.settingKey === ROUTING_NOTES[entry.kind])?.note)))]
        .filter(Boolean).join(' ');

    // The answers a refused Start can ask for and nothing else in setup gives (gateway/onboarding.py): a list that
    // leaves nobody to review, and Main on Ultrafast moved to another model or account.
    function wayOutHtml(read) {
        const refused = failure() || {};
        const alone = refused.code === 'empty_review_pool' || state.allowNoReviewers;
        return [alone && `<label class="review-answer"><input type="checkbox" class="ui-checkbox" data-review-alone${state.allowNoReviewers ? ' checked' : ''}>
                <span>Start without reviewers. My main model checks its own work.</span></label>`,
            /\bUltrafast\b/.test(refused.text) && `<div class="review-answer"><span>Main was on Ultrafast, and it now runs somewhere else.</span>
                <button type="button" class="btn btn-default btn-sm" data-review-speed>Use the default speed</button></div>`,
            routingWords(read) && `<p class="sheet-note" data-routing-notice>${escapeHtml(routingWords(read))}</p>`].filter(Boolean).join('');
    }

    const parts = (read) => ({ ask: askHtml(read), above: above(read), below: below(), out: wayOutHtml(read) });
    let shown = {};
    // Where the focus goes when its control is gone: to what waits for the person, else to the step's title.
    const standing = (root) => root.querySelector(shown.ask ? '[data-review-part="ask"]' : '.step-title');

    return {
        html() {
            shown = {};
            shown = parts(reads());
            return `<h2 class="step-title" tabindex="-1">${escapeHtml(meta.title || 'Review')}</h2>
                ${meta.copy ? `<p class="step-copy">${escapeHtml(meta.copy)}${bootstrap.consciousnessOffer?.offered ? ' I’ll write to you first.' : ''}</p>` : ''}
                <div class="review-out" data-review-part="ask" tabindex="-1" aria-live="polite">${shown.ask}</div>
                <div class="review-rows">
                    <div data-review-part="above">${shown.above}</div>
                    <div data-starter-skills="row"></div>
                    <div data-review-part="below">${shown.below}</div>
                </div>
                <div class="review-out" data-review-part="out">${shown.out}</div>`;
        },
        bind(root) {
            const rows = [...root.querySelectorAll('[data-review-part]')];
            rows.forEach((part) => part.addEventListener('click', ({ target }) => {
                const change = target.closest('[data-review-change]');
                if (change) go(change.dataset.reviewChange);
                else if (target.closest('[data-review-speed]')) void recover.mainAtDefaultSpeed?.();
                else if (target.closest('[data-review-again]')) void recover.askAgain();
                else if (target.closest('[data-review-without]')) void recover.goWithout(reads().agents.question.way.change);
                else if (target.closest('[data-review-back]')) void recover.goWithout(WITH_HELPERS);
            }));
            rows.forEach((part) => part.addEventListener('change', ({ target }) => {
                if (!target.closest('[data-review-alone]')) return;
                confirmedFor = JSON.stringify(reads().catalog ?? null);
                recover.allowNoReviewers?.(target.checked);
            }));
            rows.forEach((part) => part.addEventListener('toggle', ({ target }) => target.open && target.scrollIntoView?.({ block: 'nearest' }), true));
        },
        /** The eye and the focus go to what waits for the person, over the rows; without any, to the step's title. */
        lead(root) {
            root.scrollTop = 0;
            standing(root)?.focus?.({ preventScroll: true });
        },
        /** Rewrites only what now reads otherwise, so a late read takes no press and no focus. */
        refresh(root) {
            const read = reads();
            if (state.allowNoReviewers && JSON.stringify(read.catalog ?? null) !== confirmedFor) recover.allowNoReviewers?.(false);
            for (const [name, markup] of Object.entries(parts(read))) {
                const part = root.querySelector(`[data-review-part="${name}"]`);
                if (!part || shown[name] === markup) continue;
                const at = part.ownerDocument.activeElement, held = part.contains(at);
                const press = held && at !== part && at.getAttributeNames().find((attribute) => attribute.startsWith('data-review-'));
                part.innerHTML = shown[name] = markup;
                if (held) (press && part.querySelector(`[${press}="${at.getAttribute(press)}"]`) || standing(root))?.focus({ preventScroll: true });
            }
        },
    };
}
