// The Limits step of first-run setup, one screen for three questions: how far Ouroboros may reach (Access), whether it
// works on its own while the person is away (Consciousness) and what it may spend, a day on its own and all together.
//
// Which sums stand open follows how it thinks. A key that bills by use opens both; a plan or a model on this computer
// is not held by dollars, so there they wait folded in one line for a paid key that may come. The switch is drawn only
// where a first state is still to be made (`bootstrap.consciousnessOffer`): elsewhere Dashboard › Consciousness has it
// and setup changes nothing of it. The one limit that rules, a sum for each month or an older total, is the server's
// row (`bootstrap.spendingLimit`). Start sends a sum only when it was moved here, and the month of a new install also
// untouched. All sentences about a sum are finished words (`fmt`): their marked nodes are written in place, so typing
// and a late read move neither the focus nor the button under the hand.
import { parseModelSource, spendGapsWords } from './route_editor_primitives.js';
import { deploymentNote } from './settings_policy.js';
import { here } from './onboarding_way.js';
import { SHELL_ICONS } from './page_icons.js';
import { dictionaryRevision, fmt, tx } from './i18n.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

export const DAILY_KEY = 'OUROBOROS_CONSCIOUSNESS_DAILY_USD';
// What each level may change, in a few words of Ouroboros's own; a level this page does not know speaks the contract's.
const LEVEL_WORDS = () => ({
    light: 'Only your projects',
    advanced: 'Also my own skills and outer code',
    pro: 'Also my core, after a review',
    cyber_pro: here() ? 'This whole computer, myself included' : 'This whole server, myself included',
});
const DAY_STEP = 5, LIMIT_STEP = 50;  // dollars a press of − or + moves to; any other sum is typed
const trim = (value) => String(value ?? '').trim();
// Two places after the dot, as money is written; a saved sum finer than a cent is shown as it is.
const dollars = (value) => (Number.isInteger(value) || Number(value.toFixed(2)) !== value ? String(value) : value.toFixed(2));
/** A typed sum in dollars: a dot or a comma before cents; null for an empty field, NaN for what is no sum. */
export function parseSum(text) {
    const value = trim(text);
    if (!value) return null;
    return /^\d+([.,]\d{1,2})?$/.test(value) ? Number(value.replace(',', '.')) : NaN;
}

export function createLimitsStep(env) {
    const { bootstrap, contract, state } = env;
    const meta = (contract.steps || []).find((step) => step.id === 'budget') || {};
    const modes = contract.runtimeModes || [];
    const level = () => trim(state.runtimeMode) || 'advanced';
    const levelWords = (mode) => LEVEL_WORDS()[mode?.value] || mode?.copy || '';
    const offer = bootstrap.consciousnessOffer || {};
    const offered = offer.offered === true;
    const limit = bootstrap.spendingLimit || {};
    const monthly = limit.period === 'month';
    let on = true;  // offered only before a first state exists: on unless the person turns it off
    let unfolded = false;  // the sums of a paid key that may come, as the person left them
    let root = null, shape = '';

    // The two sums. `opened` is what the server showed, null where nothing rules; `text` what the field holds now. A sum
    // nobody touched is `opened` itself, whatever a person could type there.
    const sum = (value, more) => {
        const opened = value === null || value === undefined || value === '' || !Number.isFinite(Number(value)) ? null : Number(value);
        const text = opened === null ? '' : dollars(opened);
        return { opened, shown: text, text, ...more };
    };
    const sums = {
        day: sum(offer.dailyUsd, { step: DAY_STEP, lowest: 0, least: 0, words: 'Up to ${sum} a day', label: 'Dollars a day for Consciousness' }),
        all: sum(limit.value, { step: LIMIT_STEP, lowest: LIMIT_STEP, least: Number(limit.min) || 0.01,
            words: monthly ? '${sum} a month' : '${sum} in total', label: monthly ? 'Dollars a month' : 'Dollars in total' }),
    };
    const value = (name) => { const { text, shown, opened } = sums[name]; return trim(text) === shown ? opened : parseSum(text); };
    // An empty field is a sum only where none was set: there it goes on meaning «no limit».
    const stands = (name) => { const now = value(name), own = sums[name]; return now === own.opened || (now !== null && now >= own.least); };
    const moved = (name) => value(name) !== sums[name].opened;
    const words = (name) => (value(name) === null ? tx('No limit') : fmt(sums[name].words, { sum: trim(sums[name].text) }));

    // How it thinks when nobody writes to it: as Main does, unless its own role names another source (on Main's own
    // source the host's proposals write that role out).
    function thinks() {
        const facts = env.facts(), way = facts.thinks || {};
        const paid = Boolean(facts.api && !facts.quota);
        const own = trim(state.consciousnessModel) && !env.localSlot('consciousness')
            && parseModelSource(state.consciousnessModel).source !== parseModelSource(state.mainModel).source;
        return { paid, name: way.name || '', kind: own ? 'own' : way.kind === 'key' && facts.quota ? 'membership' : way.kind || '',
            claude: way.kind === 'subscription' && way.source === 'claude' };
    }
    const spare = () => Boolean(trim(state.fallbackModel)) || env.localSlot('fallback');
    const lives = () => (offered ? on : offer.enabled !== false);

    /** What it does while nobody asks, and what holds it: the step says it whole, Review (`short`) in two short sentences. */
    function lifeWords(short = false) {
        if (!offered && offer.enabled === false) return tx('Off now. Dashboard › Consciousness turns it on.');
        if (!lives()) return tx('I do only what you asked for.');
        if (value('day') === 0) return tx('At $0 a day I don’t wake on my own.');
        const studies = offer.autonomy === 'observe' || offer.maxTasks === 0, { paid, kind, name, claude } = thinks();
        if (short) {
            const holds = paid ? '' : kind === 'local' ? tx(here() ? 'It runs on this computer, free.' : 'It runs on this server, free.')
                : ['subscription', 'membership'].includes(kind) && fmt(spare() ? 'Your {name} plan comes first, then the Fallback models.' : 'Your {name} plan is the limit.', { name: claude ? 'Claude' : name });
            return [tx(studies ? 'I study on my own and start no work.' : 'I find work myself while you’re away.'), holds].filter(Boolean).join(' ');
        }
        const doing = { own: studies ? 'While you’re away I study on my own and start no work' : 'While you’re away I find work myself' };
        if (kind === 'local' && !paid) return fmt(here() ? '{doing}, right on this computer. It costs nothing.' : '{doing}, right on this server. It costs nothing.', { doing });
        if (claude) return fmt('{doing}, on your Claude plan. Its limit stops me, unless usage credits are on.', { doing });
        // The Fallback models are asked before any wait, and they can cost money (loop_model_call.py).
        if (kind === 'subscription') return fmt(spare() ? '{doing}, on your {name} plan. When its limit is reached, I try the Fallback models, then wait for the reset.'
            : '{doing}, on your {name} plan. When its limit is reached, I wait for the reset.', { doing, name });
        if (kind === 'membership') return fmt(spare() ? '{doing}, on your {name} quota. When it ends, I try the Fallback models, then wait until you tell me to go on.'
            : '{doing}, on your {name} quota. When it ends, I wait until you tell me to go on.', { doing, name });
        return fmt('{doing}.', { doing });
    }
    function stopWords() {
        if (value('all') === null) return tx('Paid calls never stop by themselves.');
        // What has no known price is not in the sum; the line under the sums names it (`gaps`).
        return stands('all') ? fmt(gaps() ? 'At ${sum} the paid calls I can price stop and I tell you.' : 'At ${sum} paid calls stop and I tell you.', { sum: trim(sums.all.text) }) : tx('Write a sum in dollars, above zero.');
    }
    function foldedWords() {
        const day = lives() ? fmt('Consciousness up to ${sum} a day', { sum: trim(sums.day.text) }) : '';
        const all = value('all') === null ? tx('no limit for all together')
            : fmt(monthly ? 'all together up to ${sum} a month' : 'all together up to ${sum}', { sum: trim(sums.all.text) });
        const said = [day, all].filter(Boolean).join(', ');
        return `${said.charAt(0).toUpperCase()}${said.slice(1)}.`;
    }
    const bothWords = () => (value('all') === null ? tx('The daily limit covers the last 24 hours.')
        : monthly ? tx('Both limits count what your key spends. The daily one covers the last 24 hours and is part of the monthly one.')
            : tx('Both limits count what your key spends. The daily one covers the last 24 hours and is part of the total.'));
    const gaps = () => (env.facts().agents.previewError ? '' : spendGapsWords(state.spendGaps, state.partlyCounted));
    const said = { life: lifeWords, stop: stopWords, folded: foldedWords, both: bothWords, gaps };

    // ---- Drawing: the sums' part is written anew only when its shape changes, else its words and fields in place. ----
    const say = (name, tag = 'small', more = '') => `<${tag} data-limits-say="${name}" data-i18n-fmt="limits"${more}>${escapeHtml(said[name]())}</${tag}>`;
    // The sum itself is the field, in the words around it: a language may put them before it or after.
    function stepper(name) {
        const own = sums[name], [before, after = ''] = fmt(own.words, { sum: '\u0001' }).split('\u0001');
        const press = (up, label) => `<button type="button" class="btn btn-default btn-glyph" data-limits-step="${name}" data-up="${up}" aria-label="${label}">${up ? SHELL_ICONS.plus : SHELL_ICONS.minus}</button>`;
        return `<span class="limits-sum" role="group" aria-label="${escapeHtml(own.label)}">${press('', 'Less')}
            <label class="limits-amount"><span data-i18n-fmt="limits">${escapeHtml(before)}</span><input type="text" inputmode="decimal" autocomplete="off" spellcheck="false" maxlength="12" data-limits-sum="${name}" aria-label="${escapeHtml(own.label)}"><span data-i18n-fmt="limits">${escapeHtml(after)}</span></label>
            ${press('1', 'More')}</span>`;
    }
    const lifeSwitch = () => (offered ? `<label class="ui-switch"><input type="checkbox" role="switch" data-limits-life aria-label="Consciousness"${on ? ' checked' : ''} aria-checked="${on}"><span class="ui-switch-track"><span class="ui-switch-thumb"></span></span></label>` : '');
    const row = (name, title, words_, end, more = '') => `<div class="limits-row" data-limits-row="${name}"${more}><span class="limits-words"><b>${title}</b>${words_}</span>${end}</div>`;
    function sumsHtml({ paid, open }) {
        const day = sums.day.opened !== null;
        if (paid) return `${row('life', 'Consciousness', say('life'), `${day ? stepper('day') : ''}${lifeSwitch()}`, day ? ' data-sum' : '')}
            ${row('all', 'Spending limit', say('stop'), `${stepper('all')}${offered ? '<i class="limits-noswitch" aria-hidden="true"></i>' : ''}`, ' data-sum')}
            ${say('both', 'p', ' class="sheet-note"')}`;
        const line = (title, name) => `<div class="limits-line"><span>${title}</span>${stepper(name)}</div>`;
        return `${row('life', 'Consciousness', say('life'), lifeSwitch())}
            ${row('later', 'If you add a paid key', open ? '' : say('folded'), `<button type="button" class="btn btn-ghost btn-sm" data-limits-fold aria-expanded="${open}">${open ? 'Hide' : 'Change'}</button>
                ${open ? `<div class="limits-lines">${day ? line('Consciousness', 'day') : ''}${line('All together', 'all')}</div>` : ''}`)}`;
    }
    const face = () => { const { paid } = thinks(); return { paid, open: unfolded || (!paid && (!stands('day') || !stands('all'))) }; };

    function draw() {
        if (!root?.isConnected) return;
        const now = face(), next = JSON.stringify([now, dictionaryRevision()]);  // another language may order the words anew
        if (next !== shape) {
            const at = root.ownerDocument.activeElement, held = root.contains(at) && ['limitsFold', 'limitsLife', 'limitsSum'].find((key) => key in at.dataset);
            const from = held && `[data-${held.replace(/[A-Z]/g, (letter) => `-${letter.toLowerCase()}`)}${at.dataset[held] ? `="${at.dataset[held]}"` : ''}]`;
            root.innerHTML = sumsHtml(now);
            shape = next;
            if (from) root.querySelector(from)?.focus({ preventScroll: true });
        }
        for (const node of root.parentNode.querySelectorAll('[data-limits-say]')) {
            const text = said[node.dataset.limitsSay]();
            if (node.textContent !== text) node.textContent = text;
            node.hidden = !text;
        }
        for (const field of root.querySelectorAll('[data-limits-sum]')) {
            const name = field.dataset.limitsSum, own = sums[name];
            if (field.value !== own.text) field.value = own.text;
            field.placeholder = own.opened === null ? '…' : '';
            field.style.width = `${Math.max(2, own.text.length)}ch`;
            field.disabled = name === 'day' && !lives();
            if (stands(name)) field.removeAttribute('aria-invalid'); else field.setAttribute('aria-invalid', 'true');
        }
        for (const button of root.querySelectorAll('[data-limits-step]')) {
            const name = button.dataset.limitsStep, now_ = value(name);
            button.disabled = (name === 'day' && !lives()) || (!button.dataset.up && !(now_ > sums[name].lowest));
        }
    }

    // To the next round sum in that direction; from no sum, to the one a new install starts with.
    function step(name, up) {
        const own = sums[name], now = value(name);
        const next = !(now >= 0) || now === null ? Number(name === 'all' ? limit.default : own.opened) || own.step
            : up ? (Math.floor(now / own.step) + 1) * own.step : Math.max(own.lowest, (Math.ceil(now / own.step) - 1) * own.step);
        own.text = dollars(next);
    }
    const changed = () => { draw(); env.edited(); };

    function press({ target }) {
        const button = target.closest?.('[data-limits-step], [data-limits-fold]');
        if (!button || button.disabled) return;
        if (button.dataset.limitsStep) { step(button.dataset.limitsStep, Boolean(button.dataset.up)); changed(); return; }
        unfolded = !unfolded;
        draw();
    }
    function change({ target }) {
        if (!target.closest?.('[data-limits-life]')) return;
        on = target.checked;
        if (!on && !stands('day')) sums.day.text = sums.day.shown;  // half a sum in a field that is off now holds nobody
        target.setAttribute('aria-checked', String(on));
        changed();
    }
    function type({ target }) {
        const name = target.dataset?.limitsSum;
        if (!name) return;
        sums[name].text = target.value;
        changed();
    }

    /** The rows Review shows of this step. */
    function summaryRows() {
        const { paid } = thinks(), mode = modes.find((entry) => entry.value === level());
        const life = !offered ? null : !on ? { value: tx('Off') } : { value: paid && value('day') !== 0 ? words('day') : tx('On'), note: lifeWords(true) };
        return [{ icon: 'shield-checkmark', title: 'Access', value: tx(mode?.label || 'Advanced'), note: levelWords(mode) && tx(levelWords(mode)), step: 'budget' },
            ...(life || moved('day') ? [{ icon: 'pulse', title: 'Consciousness', step: 'budget', ...(life || { value: words('day') }) }] : []),
            { icon: 'wallet', title: 'Spending limit', value: words('all'), note: [paid ? '' : tx('Only for paid keys, if you add one'), gaps()].filter(Boolean).join(' · '), step: 'budget' }];
    }

    return {
        summaryRows,
        html() {
            const bound = deploymentNote(bootstrap.deployment, 'access');  // a constraint, kept on compact screens too
            return `<h2 class="step-title">${escapeHtml(meta.title || 'Limits')}</h2>
                ${meta.copy ? `<p class="step-copy">${escapeHtml(meta.copy)}</p>` : ''}
                <section class="limits-access"><h3 id="limits-access">Access <small>What I may change</small></h3>
                    ${bound ? `<p class="sheet-note" data-access-bound>${escapeHtml(bound)}</p>` : ''}
                    <div class="limits-levels" role="group" aria-labelledby="limits-access">${modes.map((mode) => `
                        <button type="button" class="limits-level" data-runtime-mode="${escapeHtml(mode.value)}" aria-pressed="${level() === mode.value}"><b>${escapeHtml(mode.label)}</b><small>${escapeHtml(levelWords(mode))}</small></button>`).join('')}
                    </div></section>
                <div class="limits-rows"><div data-limits></div>${say('gaps', 'p', ` class="sheet-note" id="budget-gaps"${gaps() ? '' : ' hidden'}`)}</div>`;
        },
        mount(body) {
            const levels = [...body.querySelectorAll('[data-runtime-mode]')];
            levels.forEach((button) => button.addEventListener('click', () => {
                state.runtimeMode = button.dataset.runtimeMode;
                levels.forEach((choice) => choice.setAttribute('aria-pressed', String(choice === button)));
                env.edited();
            }));
            [root, shape] = [body.querySelector('[data-limits]'), ''];
            root.addEventListener('click', press);
            root.addEventListener('change', change);
            root.addEventListener('input', type);
            draw();
        },
        sync: draw,
        rail() {
            const life = !offered ? '' : !on ? tx('Consciousness off') : thinks().paid && stands('day') ? fmt('${sum} a day', { sum: trim(sums.day.text) }) : tx('Consciousness on');
            return [tx(modes.find((mode) => mode.value === level())?.label || 'Advanced'), life].filter(Boolean).join(', ');
        },
        hold: () => (!stands('all') ? 'The spending limit needs a sum in dollars, above zero.'
            : !stands('day') ? 'The daily limit needs a sum in dollars. At 0 I don’t wake on my own.' : ''),
        /** Start's own fields: the sums by the server's keys and, where it is offered, whether Consciousness begins. */
        payload: () => ({
            ...(offered ? { consciousness: on } : {}),
            ...(moved('day') && value('day') !== null ? { [DAILY_KEY]: value('day') } : {}),
            ...(limit.settingKey && value('all') !== null && (limit.sendUntouched || moved('all')) ? { [limit.settingKey]: value('all') } : {}),
        }),
    };
}
