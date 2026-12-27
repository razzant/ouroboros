// The limits step of first-run setup: how far Ouroboros may reach (Access), whether it acts on its own while the person
// is away (Consciousness, only where a first state is still to come) and what it may spend.
import { spendGapsWords } from './route_editor_primitives.js';
import { createConsciousnessStep } from './onboarding_consciousness.js';
import { deploymentNote } from './settings_policy.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

export function createLimitsStep(env) {
    const { bootstrap, contract, state, initial } = env;
    const modes = contract.runtimeModes || [];
    // The setup contract owns the access ladder (a deployment's ceiling included): one column per choice.
    const columns = ['one', 'two', 'three', 'four'][Math.min(modes.length, 4) - 1] || 'four';
    const fields = contract.budgetFields || [];
    const consciousness = createConsciousnessStep(bootstrap.consciousnessOffer);
    const level = () => String(state.runtimeMode || '').trim() || 'advanced';
    const gaps = () => (env.facts().agents.previewError ? '' : spendGapsWords(state.spendGaps, state.partlyCounted));

    return {
        consciousness,
        html() {
            const bound = deploymentNote(bootstrap.deployment, 'access');  // a constraint, kept on compact screens too
            const note = fields.map((field) => String(field.note || '').trim()).find(Boolean) || '';
            return `
                <h2 class="step-title">${escapeHtml((contract.steps || []).find((step) => step.id === 'budget')?.title || 'Limits')}</h2>
                <div class="panel-card runtime-mode-card">
                    <h3>Access level</h3>
                    <p class="field-note">How far Ouroboros reaches into its own code and this computer.</p>
                    ${bound ? `<div class="wizard-inline-note" data-access-bound>${escapeHtml(bound)}</div>` : ''}
                    <div class="wizard-choice-grid ${columns}">${modes.map((mode) => `
                        <button type="button" class="wizard-choice ${escapeHtml(mode.className || mode.value)} ${level() === mode.value ? 'active' : ''}" data-runtime-mode="${escapeHtml(mode.value)}" aria-pressed="${level() === mode.value}">
                            <span class="tone">${escapeHtml(mode.tone)}</span><h3>${escapeHtml(mode.label)}</h3><p>${escapeHtml(mode.copy)}</p></button>`).join('')}
                    </div>
                </div>
                ${consciousness.offered() ? consciousness.html({ subscriptionOnly: env.facts().quota }) : ''}
                <div class="grid two">${fields.map((field) => `
                    <div class="panel-card"><h3>${escapeHtml(field.title)}</h3><div class="field ui-field">
                        <label for="${escapeHtml(field.inputId)}">${escapeHtml(field.label)}</label>
                        <input id="${escapeHtml(field.inputId)}" class="ui-control" type="number" aria-describedby="budget-fields-help" min="${escapeHtml(field.min || '0.01')}" step="${escapeHtml(field.step || 'any')}" value="${escapeHtml(state[field.stateKey])}">
                    </div></div>`).join('')}
                </div>
                <div id="budget-gaps" class="field-note ui-field-help" data-i18n-fmt="spend gaps"${gaps() ? '' : ' hidden'}>${escapeHtml(gaps())}</div>
                ${note ? `<div id="budget-fields-help" class="field-note ui-field-help">${escapeHtml(note)}</div>` : ''}`;
        },
        mount(body) {
            const buttons = [...body.querySelectorAll('[data-runtime-mode]')];
            buttons.forEach((button) => button.addEventListener('click', () => {
                state.runtimeMode = button.getAttribute('data-runtime-mode');
                buttons.forEach((choice) => {
                    const chosen = choice.getAttribute('data-runtime-mode') === state.runtimeMode;
                    choice.classList.toggle('active', chosen);
                    choice.setAttribute('aria-pressed', String(chosen));
                });
                env.edited();
            }));
            consciousness.bind(body);
            fields.forEach(({ inputId, stateKey }) => {
                const input = document.getElementById(inputId);
                input?.addEventListener('input', () => { state[stateKey] = input.value; env.edited(); });
            });
        },
        sync() {
            const line = document.getElementById('budget-gaps');
            if (line) Object.assign(line, { textContent: gaps(), hidden: !gaps() });
        },
        rail: () => [modes.find((mode) => mode.value === level())?.label || 'Advanced',
            consciousness.offered() && `Consciousness ${consciousness.on() ? 'on' : 'off'}`].filter(Boolean).join(', '),
        hold() {
            for (const field of fields) {
                if (env.facts().quota && state[field.stateKey] === '') continue;  // quota alone pays: a blank limit takes the server's default
                const value = Number(state[field.stateKey]);
                if (!Number.isFinite(value) || value < Number(field.min || 0.01)) return `${field.title || field.label || 'Budget'} must be greater than zero.`;
            }
            return '';
        },
        payload: () => ({ ...consciousness.payload(), ...Object.fromEntries(fields.filter(({ stateKey }) => String(state[stateKey]) !== String(initial[stateKey]))
            .map(({ settingKey, stateKey }) => [settingKey, state[stateKey] === '' ? '' : Number(state[stateKey])])) }),
    };
}
