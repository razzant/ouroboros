// The Review step of first-run setup: how Ouroboros will work, one quiet row for each choice, before the one Start saves
// it. A row says what was chosen and, muted under it, what holds it or what is still to come; its Change goes to the
// step it was chosen on. The skills step paints its own two rows (Skills and a connection card's) into the node left
// for them and the limits step hands over its three, so no choice is worded twice. Late reads rewrite only the rows
// whose words moved. Under the rows stands a way out of a refused Start, only while it is needed. What the server
// fills in by itself (models by role, helpers, reviewers) is changed in Settings › Models and Agents.
import { familyLabels } from './onboarding_agents_step.js';
import { planName } from './onboarding_way.js';
import { fluentIcon } from './page_icons.js';
import { apiConnections } from './route_editor_primitives.js';
import { reviewPoolRows } from './subagents_settings.js';
import { fmt, tx } from './i18n.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

const trim = (value) => String(value ?? '').trim();
// A kind whose key's own note (the setup contract's field) says who routes its requests: said once more before Start
// while a key of it can send.
const ROUTING_NOTES = { aimlapi: 'AIMLAPI_API_KEY' };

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
 * The step over the wizard's `env` (onboarding_wizard.js). `consciousness.summaryRows()`: the rows of the limits step;
 * `keySaid(stateKey)`: what a provider answered instead of taking its key; `reads()`: what the wizard has read.
 */
export function createSummaryStep({ contract = {}, state, consciousness, keySaid = () => '', reads, go = () => {},
    recover = {}, failure = () => null }) {
    const meta = (contract.steps || []).find((step) => step.id === 'summary') || {};
    let confirmedFor = '';  // the helpers' list «without reviewers» was ticked for; another list asks again

    function signinRow(read) {
        const { thinks } = read;
        const helpers = (state.agentsConnected || []).filter((id) => thinks?.kind !== 'subscription' || id !== thinks.source);
        const names = familyLabels(helpers, read.agents.snapshot, { catalogKnown: read.agents.catalogKnown })
            .map((label, index) => (helpers[index] === 'codex' ? planName('codex') : label));
        const said = (contract.providerFields || []).map(({ stateKey }) => trim(state[stateKey]) && keySaid(stateKey)).find(Boolean);
        return { icon: 'key', title: 'Sign-in', value: thinks?.name || tx('Not chosen'), authored: Boolean(thinks?.name), step: 'accounts',
            note: [thinks?.error, said, thinks?.before && fmt('before: {name}', { name: thinks.before.name }),
                names.length && fmt('helpers: {names}', { names: names.join(', ') })].filter(Boolean).join(' · ') };
    }

    const html = ({ step, ...row }) => reviewRowHtml({ ...row, change: step ? `data-review-change="${escapeHtml(step)}"` : '' });
    const above = (read) => html(signinRow(read));
    const below = () => consciousness.summaryRows().map(html).join('');

    // Who reviews the work once the usual helpers were skipped: their names, or the main model alone.
    function recoveryWords(read) {
        if (!state.recoveryPrepared) return '';
        const names = [...new Set(reviewPoolRows(read.catalog).map((row) => trim(row.name) || trim(row.route?.target_id) || row.subagent_id))];
        return `${names.length ? fmt('Agent defaults were skipped. Reviewers: {names}.', { names: names.join(', ') })
            : tx('Agent defaults were skipped. My main model reviews its own work.')} ${tx('Start Ouroboros saves this.')}`;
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
        return [alone && `<label class="review-answer"><input type="checkbox" class="ui-checkbox" data-review-alone${state.allowNoReviewers ? ' checked' : ''}>
                <span>Start without reviewers. My main model checks its own work.</span></label>`,
            /\bUltrafast\b/.test(refused.text) && `<div class="review-answer"><span>Main was on Ultrafast, and it now runs somewhere else.</span>
                <button type="button" class="btn btn-default btn-sm" data-review-speed>Use the default speed</button></div>`,
            recoveryWords(read) && `<p class="sheet-note" data-recovery-note data-i18n-fmt="review">${escapeHtml(recoveryWords(read))}</p>`,
            routingWords(read) && `<p class="sheet-note" data-routing-notice>${escapeHtml(routingWords(read))}</p>`].filter(Boolean).join('');
    }

    const parts = (read) => ({ above: above(read), below: below(), out: wayOutHtml(read) });
    let shown = {};

    return {
        html() {
            shown = parts(reads());
            return `<h2 class="step-title">${escapeHtml(meta.title || 'Review')}</h2>
                ${meta.copy ? `<p class="step-copy">${escapeHtml(meta.copy)}</p>` : ''}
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
            }));
            rows.forEach((part) => part.addEventListener('change', ({ target }) => {
                if (!target.closest('[data-review-alone]')) return;
                confirmedFor = JSON.stringify(reads().catalog ?? null);
                recover.allowNoReviewers?.(target.checked);
            }));
        },
        /** Rewrites only what now reads otherwise, so a late read takes no press and no focus. */
        refresh(root) {
            const read = reads();
            if (state.allowNoReviewers && JSON.stringify(read.catalog ?? null) !== confirmedFor) recover.allowNoReviewers?.(false);
            for (const [name, markup] of Object.entries(parts(read))) {
                const part = root.querySelector(`[data-review-part="${name}"]`);
                if (part && shown[name] !== markup) part.innerHTML = shown[name] = markup;
            }
        },
    };
}
