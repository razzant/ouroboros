// The Review step of first-run setup: how Ouroboros will work, one quiet row for each choice, before the one Start saves
// it. A row says what was chosen and, muted under it, what holds it or what is still to come; its Change goes to the
// step it was chosen on. The skills step paints its own two rows (Skills and a connection card's) into the node left
// for them and the limits step hands over its three, so no choice is worded twice. Late reads rewrite only the rows
// whose words moved. Under the rows stands a way out of a refused Start, only while it is needed, and what Start goes on
// without, until it is taken back. What the server fills in by itself (models by role, helpers, reviewers) is changed in
// Settings › Models and Agents.
import { compactModel } from './harness_presentation.js';
import { waitHtml } from './harness_login_steps.js';
import { familyLabels } from './onboarding_agents_step.js';
import { planName } from './onboarding_way.js';
import { fluentIcon } from './page_icons.js';
import { apiConnections, routeModelFields } from './route_editor_primitives.js';
import { revealPastFade } from './scroll_fade.js';
import { reviewPoolRows } from './subagents_settings.js';
import { fmt, tx } from './i18n.js';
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
    const programs = (ids, { agents }) => familyLabels(ids, agents.snapshot, { catalogKnown: agents.catalogKnown })
        .map((label, index) => (ids[index] === 'codex' ? planName('codex') : label));

    function signinRow(read) {
        const { thinks, agents: { without } } = read;
        const names = programs((state.agentsConnected || []).filter((id) => !isMain(id, read) && !without.skip && !without.leftOut.includes(id)), read);
        const said = (contract.providerFields || []).map(({ stateKey }) => trim(state[stateKey]) && keySaid(stateKey)).find(Boolean);
        return { icon: 'key', title: 'Sign-in', value: thinks?.name || tx('Not chosen'), authored: Boolean(thinks?.name), step: 'accounts',
            note: [thinks?.error, said, thinks?.before && fmt('before: {name}', { name: thinks.before.name }),
                names.length && fmt('helpers: {names}', { names: names.join(', ') })].filter(Boolean).join(' · ') };
    }

    const html = ({ step, ...row }) => reviewRowHtml({ ...row, change: step ? `data-review-change="${escapeHtml(step)}"` : '' });
    const above = (read) => html(signinRow(read));
    const below = () => limitsRows().map(html).join('');

    // The programs that give no helper: each cause once, then the ways on. While they are asked about again the words stay.
    function refusedHtml(read) {
        const { refusal, asking } = read.agents;
        if (!refusal) return '';
        const said = Object.entries(CAUSES).map(([reason, words]) => [words, refusal.programs.filter((row) => row.reason === reason).map(({ harness }) => harness)])
            .filter(([, ids]) => ids.length).map(([words, ids]) => fmt(words(ids.length > 1), { names: programs(ids, read).join(', ') })).join(' ');
        const ways = `<button type="button" class="btn btn-default" data-review-again>Try again</button>${refusal.canExclude
            ? `<button type="button" class="btn btn-default" data-review-without data-i18n-fmt="review">${escapeHtml(fmt('Go on without {names}', { names: leftNames(refusal.programs.map(({ harness }) => harness), read) }))}</button>` : ''}`;
        return `<div class="review-answer review-ways" data-review-refused><span data-i18n-fmt="review">${escapeHtml(said)}</span>${asking ? waitHtml(fmt('Asking again')) : ways}${refusal.detail
            ? `<details class="ui-disclosure"><summary>Details</summary><pre class="ui-result-details" data-i18n-server>${escapeHtml(refusal.detail)}</pre></details>` : ''}</div>`;
    }
    // The plan that thinks goes on thinking: only its helper is left out.
    const leftNames = (ids, read) => programs(ids, read).map((name, index) => (isMain(ids[index], read) ? fmt('{name} as a helper', { name }) : name)).join(', ');

    // What Start goes on without. Who checks the work is named only from the answer Start would save; a `saved` list is
    // not this Start's to change.
    function withoutWords(read) {
        const { without: { skip, leftOut }, ready, saved, previewError } = read.agents;
        if (saved) return tx('My saved helpers stay as they are.');
        if (!skip) return leftOut.length === 1 ? fmt('I start without {names}. It stays signed in; you can add it later in Settings › Agents.', { names: leftNames(leftOut, read) })
            : fmt('I start without {names}. They stay signed in; you can add them later in Settings › Agents.', { names: leftNames(leftOut, read) });
        if (!ready) return `${tx('I start without helpers.')}${previewError ? ` ${tx('I could not choose who checks my work yet.')}` : ''}`;
        const names = [...new Set(reviewPoolRows(read.catalog).map((row) => compactModel(routeModelFields(row.route || {}).model) || row.subagent_id))];
        return `${names.length ? fmt('I start without helpers. My work is checked by {names}.', { names: names.join(', ') })
            : tx('I start without helpers. My main model checks its own work.')} ${tx('Start Ouroboros saves this.')}`;
    }
    function withoutHtml(read) {
        const { without: { skip, leftOut }, asking } = read.agents;
        return (skip || leftOut.length > 0) && `<div class="review-answer review-ways" data-review-left><span data-i18n-fmt="review">${escapeHtml(withoutWords(read))}</span>${skip && asking
            ? waitHtml(fmt('Choosing who checks my work')) : ''}<button type="button" class="btn btn-default" data-review-back>Take it back</button></div>`;
    }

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
        return [refusedHtml(read), withoutHtml(read), alone && `<label class="review-answer"><input type="checkbox" class="ui-checkbox" data-review-alone${state.allowNoReviewers ? ' checked' : ''}>
                <span>Start without reviewers. My main model checks its own work.</span></label>`,
            /\bUltrafast\b/.test(refused.text) && `<div class="review-answer"><span>Main was on Ultrafast, and it now runs somewhere else.</span>
                <button type="button" class="btn btn-default btn-sm" data-review-speed>Use the default speed</button></div>`,
            routingWords(read) && `<p class="sheet-note" data-routing-notice>${escapeHtml(routingWords(read))}</p>`].filter(Boolean).join('');
    }

    const parts = (read) => ({ above: above(read), below: below(), out: wayOutHtml(read) });
    let shown = {}, told = false;  // `told`: the programs it names were brought into sight; six rows alone fill the sheet
    // Where the focus goes when its control is gone: the words under the rows, else the step's title.
    const standing = (root) => root.querySelector(shown.out ? '[data-review-part="out"]' : '.step-title');

    return {
        html() {
            shown = parts(reads());
            told = false;
            return `<h2 class="step-title">${escapeHtml(meta.title || 'Review')}</h2>
                ${meta.copy ? `<p class="step-copy">${escapeHtml(meta.copy)}${bootstrap.consciousnessOffer?.offered ? ' I’ll write to you first.' : ''}</p>` : ''}
                <div class="review-rows">
                    <div data-review-part="above">${shown.above}</div>
                    <div data-starter-skills="row"></div>
                    <div data-review-part="below">${shown.below}</div>
                </div>
                <div class="review-out" data-review-part="out" tabindex="-1">${shown.out}</div>`;
        },
        bind(root) {
            const rows = [...root.querySelectorAll('[data-review-part]')];
            rows.forEach((part) => part.addEventListener('click', ({ target }) => {
                const change = target.closest('[data-review-change]'), { refusal, without } = reads().agents;
                if (change) go(change.dataset.reviewChange);
                else if (target.closest('[data-review-speed]')) void recover.mainAtDefaultSpeed?.();
                else if (target.closest('[data-review-again]')) void recover.askAgain();
                else if (target.closest('[data-review-without]')) recover.goWithout({ leftOut: [...without.leftOut, ...refusal.programs.map(({ harness }) => harness)] });
                else if (target.closest('[data-review-back]')) recover.goWithout(without.skip ? { skip: false } : { leftOut: [] });
            }));
            rows.forEach((part) => part.addEventListener('change', ({ target }) => {
                if (!target.closest('[data-review-alone]')) return;
                confirmedFor = JSON.stringify(reads().catalog ?? null);
                recover.allowNoReviewers?.(target.checked);
            }));
        },
        /** What waits for an answer comes into sight and has the focus. */
        lead(root) {
            if (shown.out) revealPastFade(root, standing(root));
            standing(root)?.focus?.({ preventScroll: true });
        },
        /** Rewrites only what now reads otherwise, so a late read takes no press and no focus. Words under the rows that
         *  stood in sight stay there while a row above them grows; programs that are named now come into it once. */
        refresh(root) {
            const read = reads(), out = root.querySelector('[data-review-part="out"]'), waits = Boolean(read.agents.refusal);
            const seen = shown.out && out.getBoundingClientRect().bottom <= root.getBoundingClientRect().bottom;
            let reveal = waits && !told;
            told = waits;
            if (state.allowNoReviewers && JSON.stringify(read.catalog ?? null) !== confirmedFor) recover.allowNoReviewers?.(false);
            for (const [name, markup] of Object.entries(parts(read))) {
                const part = root.querySelector(`[data-review-part="${name}"]`);
                if (!part || shown[name] === markup) continue;
                const at = part.ownerDocument.activeElement, held = part.contains(at);
                const press = held && at !== part && at.getAttributeNames().find((attribute) => attribute.startsWith('data-review-'));
                part.innerHTML = shown[name] = markup;
                reveal ||= seen;
                if (held) (press && part.querySelector(`[${press}="${at.getAttribute(press)}"]`) || standing(root))?.focus({ preventScroll: true });
            }
            if (reveal) void Promise.resolve().then(() => root.contains(out) && revealPastFade(root, out));  // once the foot has taken its new height
        },
    };
}
