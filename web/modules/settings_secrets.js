import { apiClient, withinRequestLifetime } from './api_client.js';
import { writeText } from './kept_rows.js';
import { CONFIRMS, SettingsComparisonError, collectCustomSecretDraft, commitSetting, commitTyped, keyInDoubt, keyStands, keyUnread, landed, landedText, onSettingsRead, outcomeLine, paintWithRow, readCustomSecretDraft, readSettings, readSince, sameStand, setButtonBusy, settingsReadMessage, settingsSnapshot } from './settings_controls.js';
import { deploymentOf, organizationSettingOwner } from './settings_policy.js';
import { fmt, tx } from './i18n.js';
import { showToast } from './toast.js';
import { setResult } from './ui_primitives.js';
import { escapeHtmlAttr as escapeHtml } from './utils.js';

// Controllers belong to mounted fields. The disclosed bytes live only in their
// text node, never in a Settings draft, applied snapshot or credential cache.
const reveals = new WeakMap();

export function resetSecretReveals(root) {
    root.querySelectorAll('[data-secret-reveal]').forEach((input) => reveals.get(input)?.reset());
}

// The toggle's words. Settings shows this English and the page overlay translates it; a surface the
// overlay never walks passes its own localized `copy` (secret_hitl.js, through `tr`).
const REVEAL_COPY = Object.freeze({ show: 'Show', hide: 'Hide' });

export function bindSecretReveal(input, button, { savedSelector, savedLabel = () => '', identityInputs = [],
    copy = REVEAL_COPY, saved = null } = {}) {
    const existing = reveals.get(input);
    if (existing) return existing;
    const row = input.closest('.secret-input-row');
    const doc = input.ownerDocument;
    const preview = doc.createElement('div');
    preview.id = `${input.id}-reveal`;
    preview.className = 'settings-secret-value ui-control';
    // Marked before it stands in the page: the overlay neither rewrites a shown value nor reports it as a missing word.
    preview.setAttribute('data-i18n-authored', '');
    preview.tabIndex = 0;
    preview.setAttribute('role', 'region');
    const label = input.labels?.[0];
    if (label) {
        label.id ||= `${input.id}-label`;
        preview.setAttribute('aria-labelledby', label.id);
        button.setAttribute('aria-describedby', label.id);
    } else {
        preview.setAttribute('aria-label', input.getAttribute('aria-label') || 'Secret value');
    }
    const source = doc.createElement('div');
    source.id = `${input.id}-reveal-source`;
    source.className = 'settings-secret-source ui-field-help';
    const status = doc.createElement('div');
    status.className = 'settings-secret-status settings-inline-status';
    status.dataset.secretRevealStatus = '1';
    status.setAttribute('role', 'status');
    // The shown value takes the masked input's own place in its row; the input
    // steps aside untouched, so the draft and its value never change.
    input.after(preview);
    row.append(source, status);
    button.setAttribute('aria-controls', preview.id);
    input.dataset.secretReveal = '1';
    let generation = 0;
    let open = false;

    function reset() {
        const focused = doc.activeElement === preview;
        generation += 1;
        open = false;
        preview.textContent = '';
        preview.hidden = true;
        input.hidden = false;
        source.textContent = '';
        source.hidden = true;
        preview.removeAttribute('aria-describedby');
        status.textContent = '';
        status.hidden = true;
        button.textContent = copy.show;
        button.setAttribute('aria-expanded', 'false');
        button.removeAttribute('aria-busy');
        if (focused) button.focus?.({ preventScroll: true });
    }

    async function toggle() {
        if (open) { reset(); return; }
        reset();
        open = true;
        const request = generation;
        const value = input.value;
        const applied = input.dataset.appliedValue;
        const identities = identityInputs.map((node) => node.value);
        const current = () => open && generation === request && input.isConnected
            && value === input.value && applied === input.dataset.appliedValue
            && identityInputs.every((node, index) => node.value === identities[index]);
        button.textContent = copy.hide;
        try {
            let disclosed = value;
            // The saved value is read when the field shows it untouched (its mask), or, for a field that never holds
            // it, when the caller says a value is saved and nothing was typed over it.
            if (saved ? saved() : value && value === applied && input.dataset.forceClear !== '1') {
                const selector = savedSelector?.();
                if (!selector) throw new Error(tx('The saved value has no lookup identity. Enter a new value.'));
                const sourceLabel = savedLabel();
                button.setAttribute('aria-busy', 'true');
                status.textContent = 'Loading…';
                status.dataset.tone = 'muted';
                status.hidden = false;
                const response = await apiClient.revealSettingsSecret(selector);
                if (!current()) return;
                if (typeof response?.value !== 'string') throw new Error(tx('The server did not return a secret value.'));
                disclosed = response.value;
                source.textContent = sourceLabel;
                source.hidden = !sourceLabel;
                if (sourceLabel) preview.setAttribute('aria-describedby', source.id);
            }
            if (!current()) return;
            preview.textContent = disclosed;
            preview.hidden = false;
            input.hidden = true;
            status.textContent = '';
            status.hidden = true;
            button.setAttribute('aria-expanded', 'true');
        } catch (error) {
            if (!current()) return;
            reset();
            status.textContent = fmt('Could not show this value: {error}', { error: error.message || error });
            status.dataset.tone = 'danger';
            status.hidden = false;
        } finally {
            if (generation === request) button.removeAttribute('aria-busy');
        }
    }

    input.addEventListener('input', reset);
    identityInputs.forEach((node) => node.addEventListener('input', reset));
    button.addEventListener('click', toggle);
    const controller = { reset };
    reveals.set(input, controller);
    reset();
    return controller;
}

export function bindSecretInputs(root) {
    root.querySelectorAll('.secret-toggle, .secret-clear').forEach((button) => {
        const input = root.querySelector(`#${button.dataset.target}`);
        if (!input) return;
        button.setAttribute('aria-controls', input.id);
        const label = input.labels?.[0];
        if (label) {
            label.id ||= `${input.id}-label`;
            button.setAttribute('aria-describedby', label.id);
        }
    });
    root.querySelectorAll('.secret-input').forEach((input) => {
        input.addEventListener('input', () => {
            if (input.value.trim()) delete input.dataset.forceClear;
        });
    });

    root.querySelectorAll('.secret-toggle').forEach((button) => {
        const input = root.querySelector(`#${button.dataset.target}`);
        if (!input) return;
        const customRow = input.closest('[data-custom-secret-row]');
        const keyInput = customRow?.querySelector('[data-custom-secret-key]');
        bindSecretReveal(input, button, {
            savedSelector: () => {
                // A key added in a card is read by its connection and field; a draft has nothing saved.
                const added = input.closest('[data-connection-row][data-uid]');
                if (added) return added.dataset.draft === '1' ? null
                    : { connection: `${added.dataset.kind}@${added.dataset.name}`, field: input.dataset.connectionField };
                const key = customRow?.dataset.originalKey || input.dataset.secretSetting;
                return key ? { key } : null;
            },
            savedLabel: () => keyInput && keyInput.value.trim().toUpperCase() !== customRow.dataset.originalKey
                ? fmt('Saved value for {name}', { name: customRow.dataset.originalKey }) : '',
            identityInputs: keyInput ? [keyInput] : [],
        });
    });

    root.querySelectorAll('.secret-clear').forEach((button) => {
        button.addEventListener('click', () => {
            const target = root.querySelector(`#${button.dataset.target}`);
            if (!target) return;
            target.value = '';
            target.type = 'password';
            target.dataset.forceClear = '1';
            const toggle = root.querySelector(`.secret-toggle[data-target="${button.dataset.target}"]`);
            if (toggle) toggle.textContent = 'Show';
            // Programmatic value changes fire no 'input' event, but a Clear is
            // an edit like any other: the provider-test verdict-expiry listener
            // must see it, or a stale OK keeps vouching for a cleared key.
            target.dispatchEvent(new Event('input', { bubbles: true }));
        });
    });
}

/* ---- Settings › Accounts and keys: stored keys ---------------------------------------------------------------------
   A stored key (the GitHub token, a key a skill asked for, a key of the owner's own) is a settings row of kind
   `secret`: the row helper writes it when its field is left, like every typed row. At rest the row says only whether
   a value is saved, with Replace (or Add): that press opens its field. A saved value is never put into the field and
   never said back: Show reads it on the owner's press, a save says Saved with no "was" and no Undo, and Remove asks
   first and clears only what its press saw. The press that opens a field agrees to what stands then: once a read, or New
   key saving that name, says otherwise (a value came, went or reads another mask, no skill asks for the key any more), or
   while nobody can tell (`keyInDoubt`), leaving the field writes nothing and the row asks about what was typed. That text
   goes only once it is saved itself, by Discard or by the owner's own erasing. settings_accounts.js draws these rows
   among the page's others and binds them here. */

/** A stored key's descriptor (settings_rows.js shape) for a key the page learns of when it reads: one a skill asks for
 *  (`asked`), or the owner's own. */
export const storedKeyRow = (key, meta, asked = false) => ({ id: key, keys: [key], page: 'accounts', fold: false, name: key, meta, more: '',
    control: { kind: 'secret' }, aliases: [], writer: 'generic', codec: '', confirm: '', hiddenWhen: '', verbatim: true, asked });

/** One stored key's row, on the row helper's hooks. A key's own name is shown as written, never translated. */
export function secretRowHtml(row) {
    const id = `setting-${row.id}`;
    return `<div class="ui-row settings-row accounts-secret" data-setting-row="${escapeHtml(row.id)}" data-kind="secret" data-secret-row${row.meta ? '' : ' data-no-meta'}>
        <label class="ui-row-title" for="${id}"${row.verbatim ? ' data-i18n-skip' : ''}>${escapeHtml(row.name)}</label>
        <div class="ui-row-meta"><span id="${id}-meta" data-setting-meta>${escapeHtml(row.meta || '')}</span></div>
        <div class="ui-row-actions">
            <span class="settings-row-value" data-secret-state></span>
            <button type="button" class="btn btn-default btn-sm" data-secret-open aria-expanded="false" aria-controls="${id}-field">Add</button>
        </div>
        <span class="ui-result settings-row-result" id="${id}-result" data-setting-result role="status" aria-live="polite"></span>
        <div class="secret-input-row accounts-secret-field" id="${id}-field" data-secret-field hidden>
            <input id="${id}" class="ui-control secret-input" data-setting-control type="password" autocomplete="off" spellcheck="false" placeholder="New value" aria-describedby="${id}-meta ${id}-result ${id}-question">
            <button type="button" class="btn btn-default btn-sm" data-secret-show>Show</button>
            <button type="button" class="btn btn-danger btn-sm" data-secret-remove hidden>Remove</button>
            <div class="ui-action-row settings-secret-status" data-secret-asks hidden>
                <span class="ui-result" id="${id}-question" data-secret-question data-tone="warn" role="status" aria-live="polite"></span>
                <div class="ui-action-row">
                    <button type="button" class="btn btn-save btn-sm" data-secret-keep>Save</button>
                    <button type="button" class="btn btn-default btn-sm" data-secret-discard>Discard</button>
                </div>
            </div>
        </div>
    </div>`;
}

/**
 * Wire the stored-key rows drawn in `container` (beside `bindSettingRows`, which commits their fields): Replace or
 * Add opens a row's field, Show reads the saved value, Remove asks and clears it. `rowOf(id)` answers a row's
 * descriptor. A page that passes `dropped()`, which hears a Discard, has its rows ask: what was typed for something a
 * read has changed since, or was not saved because no read came, waits for Replace (or Save) or Discard. The network
 * password's page passes none: the opening of the network carries the text that stands in the open field, asked about
 * or not, so a question there would not hold it back. `onTyped(row, outcome)` hears what became of a press, as
 * `bindSettingRows` tells it of a field that was left.
 * Answers `{ paint(settings), over(id), close(id, own), unsaved(), dispose() }`: `paint` says which keys hold a value, from
 * a read (rows that ask go by this window's own later write too: `keyStands`); `over` is what a row's field goes over
 * (`bindSettingRows`); `close` puts a row's field away as a write under its name lands, unless a text that write did not
 * send stands there: the row's own write is then what that text goes over, New key's (`own` false) is asked about;
 * `unsaved` says that something stands typed in an open field.
 */
export function bindSecretRows(container, { rowOf, ask, dropped = null, onTyped = null } = {}) {
    let saved = {};
    // row -> what its opening press agreed to: what stood then (`saved`), whether a skill asked for the key (`asked`), and
    // `moved` once either changed elsewhere.
    const opened = new Map();
    let began = null;  // the press being made of a button whose word can change under it, and what stood as it began
    const nodes = () => [...container.querySelectorAll('[data-secret-row]')];
    const parts = (node) => ({ input: node.querySelector('[data-setting-control]'), field: node.querySelector('[data-secret-field]'),
        opener: node.querySelector('[data-secret-open]'), state: node.querySelector('[data-secret-state]'),
        show: node.querySelector('[data-secret-show]'), remove: node.querySelector('[data-secret-remove]'),
        keep: node.querySelector('[data-secret-keep]') });
    const stands = (node) => saved[node.dataset.settingRow], isSet = (node) => Boolean(stands(node));
    const now = (node) => ({ saved: stands(node), asked: Boolean(rowOf?.(node.dataset.settingRow)?.asked) });
    const unasked = (node, press) => press.asked && !now(node).asked;  // the skill it was typed for wants it no more
    // What a row's write goes over, said as it goes out (`commitSetting`): one of the row's own ahead of it is no change
    // made elsewhere (`close`), and a skill can stop asking while it waits.
    const agreed = (node, press) => () => (unasked(node, press) ? { own: 'No skill asks for this key any more.' } : press.saved);
    const open = (node, on, press = now(node)) => {
        const { field, opener, input } = parts(node);
        if (on) opened.set(node, { ...press, moved: false }); else opened.delete(node);
        if (!on) resetSecretReveals(node);
        field.hidden = !on;
        opener.setAttribute('aria-expanded', String(on));
        if (on) input.focus?.({ preventScroll: true });
    };
    // Put away with nothing left in it: what was typed is saved, discarded or gone with its key.
    const clear = (node) => {
        const { input } = parts(node);
        input.value = '';
        delete input.dataset.settingDirty;
        open(node, false);
    };
    nodes().forEach((node) => {
        const { input, show } = parts(node);
        bindSecretReveal(input, show, { savedSelector: () => ({ key: node.dataset.settingRow }), saved: () => !input.value && isSet(node) });
    });
    // Add, Replace, Save and Remove mean what stood as the press began: a held key, button or finger is let go later. A key
    // that was down before the button had the focus, or that has pressed it already, begins no answer (`repeats`).
    const onPress = (event) => {
        const button = event.target?.closest?.('[data-secret-open], [data-secret-keep], [data-secret-remove]');
        if (!button || (event.type === 'keydown' && ![' ', 'Enter'].includes(event.key))) return;
        if (event.repeat && began?.button === button) return;
        began = { button, press: now(button.closest('[data-secret-row]')), repeats: Boolean(event.repeat) };
    };
    const onClick = async (event) => {
        const hit = (hook) => event.target?.closest?.(hook), node = hit('[data-secret-row]');
        if (!node || !container.contains(node)) return;
        const { input, field, opener } = parts(node);
        const [opens, keep, removes, discard] = ['open', 'keep', 'remove', 'discard'].map((what) => hit(`[data-secret-${what}]`));
        const button = opens || keep || removes || discard, start = began?.button === button ? began : null;
        const press = start ? start.press : now(node);
        began = null;
        if (opens) { open(node, field.hidden, press); paint(); return; }
        // It says something else by now: a new press answers.
        if (keep && (start?.repeats || unasked(node, press) || !sameStand(press.saved, stands(node)))) return;
        const row = button && rowOf?.(node.dataset.settingRow);
        if (!row || (removes && !(await CONFIRMS.removeEntry(row, null, null, ask)))) return;
        const doc = node.ownerDocument, focused = node.contains(doc.activeElement);
        if (discard) {
            clear(node);
            void commitTyped(row, '', { ask });  // an empty field sends nothing; a refused draft is forgotten with it
            if (focused) opener.focus?.({ preventScroll: true });
            dropped?.();
            return;
        }
        setButtonBusy(button, true);
        // An empty value clears the key, and only the one its press saw: another may come while the question stands. Either
        // write goes through the row's own queue, so its result line says what happened.
        const outcome = await (removes ? commitSetting(row, '', { confirmed: true, ask, over: dropped ? press.saved : undefined })
            : commitTyped(row, input.value, { ask, over: agreed(node, press) }));
        setButtonBusy(button, false);
        // Disabling the button can blur it before the saved-key readback removes its row, and a row that asks hides it.
        if (focused && doc.activeElement === doc.body && node.isConnected) {
            [landed(outcome) ? opener : button, opener, parts(node).keep].find((each) => !each.hidden)?.focus?.({ preventScroll: true });
        }
        onTyped?.(row, outcome);
    };
    // What a row asks about the text typed over what `press` agreed to; '' while leaving the field still answers that.
    const questionOf = (node, press) => {
        const stood = stands(node), same = sameStand(press.saved, stood);
        // Its save was refused for want of a read: leaving the field again would send no change.
        if (!press.moved) return !keyUnread(node.dataset.settingRow) ? '' : stood ? 'Replace the saved value with what you typed?' : 'Save what you typed?';
        if (same && unasked(node, press)) return stood ? 'No skill asks for this key any more. Replace the saved value with what you typed?'
            : 'No skill asks for this key any more. Save what you typed?';
        if (!stood) return 'Nothing is saved here now. Save what you typed?';
        return press.saved && !same ? 'The saved value has changed. Replace it with what you typed?' : 'A value is saved here now. Replace it with what you typed?';
    };
    function paint(settings = settingsSnapshot()) {
        const known = settings ?? settingsSnapshot();
        const unread = known ? '' : settingsReadMessage();
        saved = Object.fromEntries(nodes().map(({ dataset: { settingRow: id } }) => [id, (dropped ? keyStands(id, known) : known?.[id]) || '']));
        for (const node of nodes()) {
            const { input, opener, state, remove, keep } = parts(node), id = node.dataset.settingRow;
            // A value the organization fixes is said, never offered for change (settings_policy.js).
            const owner = organizationSettingOwner(deploymentOf(known?._meta), id);
            const words = owner ? fmt('Set by your organization for {name}', { name: owner }) : isSet(node) ? 'Saved' : '';
            if (state.textContent !== words) state.textContent = words;
            const press = opened.get(node);
            // The row's own write on its way may show in a read before its answer: that is no change made elsewhere.
            if (press && dropped && !input.dataset.settingBusy) {
                // An empty field goes over whatever value stands: another mask, or a skill that asks no more, only matters
                // under a typed text, which also waits while nobody can tell what stands.
                const changed = !sameStand(press.saved, stands(node)) && (input.value || !press.saved || !isSet(node));
                if (changed || (input.value && (unasked(node, press) || keyInDoubt(id)))) press.moved = true;
                else if (!press.moved) Object.assign(press, now(node));
            }
            // The mark stands before the field is put away: a browser may take hiding a field for leaving it.
            if (owner || press?.moved) input.dataset.settingHeld = '1'; else delete input.dataset.settingHeld;
            if (owner || unread) open(node, false);
            const question = dropped && opened.has(node) && input.value ? questionOf(node, press) : '';
            if (question) input.dataset.settingDirty = '1';  // no paint of the row takes it back
            // The line stands before its words, so they come as a change in a live region already there.
            node.querySelector('[data-secret-asks]').hidden = !question;
            writeText(node.querySelector('[data-secret-question]'), question);
            writeText(keep, isSet(node) ? 'Replace' : 'Save');
            const label = isSet(node) ? 'Replace' : 'Add';
            if (opener.textContent !== label) opener.textContent = label;
            opener.hidden = Boolean(owner || unread || question);
            opener.disabled = Boolean(unread);
            opener.className = `btn ${isSet(node) ? 'btn-ghost' : 'btn-default'} btn-sm`;
            // Not while the row asks: the text waits for its own answer, and Remove would be none.
            remove.hidden = Boolean(unread || question) || !isSet(node);
            if (question && [opener, remove].includes(node.ownerDocument?.activeElement)) keep.focus?.({ preventScroll: true });
        }
    }
    const repaints = nodes().map((node) => paintWithRow(node.dataset.settingRow, () => paint()));
    const offRead = onSettingsRead(() => resetSecretReveals(container));
    const onInput = (event) => { if (event.target?.closest?.('[data-secret-row]')) paint(); };
    const presses = ['pointerdown', 'keydown'];
    presses.forEach((type) => container.addEventListener(type, onPress));
    container.addEventListener('click', onClick);
    container.addEventListener('input', onInput);
    paint();
    const rowOfKey = (id) => nodes().find((each) => each.dataset.settingRow === id);
    return {
        paint,
        over(id) {
            const node = rowOfKey(id);
            return agreed(node, opened.get(node) || now(node));
        },
        close(id, own = true) {
            const node = rowOfKey(id);
            if (!node || parts(node).field.hidden) return;
            const { input } = parts(node), press = opened.get(node);
            if (input.value && !landedText(id, input.value)) {
                if (own) press.saved = keyStands(id) || '';
                // A text still being typed is written on leaving its field; a refused one gives no change event any more.
                if (dropped && (!own || input.dataset.settingDirty !== '1')) press.moved = true;
                paint();
                return;
            }
            // The caret stays in the row, on the press that would open its field again: also when the write took it from
            // the control it was sent from (paintRow marks that one).
            const doc = node.ownerDocument, active = doc?.activeElement;
            const inside = node.contains(active) || ((!active || active === doc?.body)
                && [...node.querySelectorAll('input, button')].some(({ dataset }) => dataset.settingRefocus));
            clear(node);
            paint();  // a question hid that press: it stands again before it takes the caret
            if (inside) parts(node).opener.focus?.({ preventScroll: true });
        },
        unsaved: () => [...opened.keys()].some((node) => parts(node).input.value !== ''),
        dispose() {
            resetSecretReveals(container);
            repaints.forEach((dispose) => dispose());
            offRead();
            presses.forEach((type) => container.removeEventListener(type, onPress));
            container.removeEventListener('click', onClick);
            container.removeEventListener('input', onInput);
        },
    };
}

/** New key's address, and the `page` its write names: the list tells that write from a row's own. */
export const CUSTOM_KEY_PATH = 'accounts/key/custom';

/** What a key's page did, as a result line: `note` says it, and a `warning` that came with the save stands beside it. */
export const savedLine = (note, warning = '', details = '') => (warning
    ? { text: fmt('{note} {warning}', { note, warning }), tone: 'warn', details } : { text: note, tone: 'ok' });

/** The result line of a write on `path`, also as a notice once the owner has left that page; `name` says what it was of. */
export function sayAway(ctx, path, name, { text = '', tone } = {}) {
    if (text && ctx.onScreen?.(path) === false) showToast(fmt('{name}: {result}', { name, result: { own: text } }), tone, { translate: false });
}

/**
 * Mount New key, the page that adds a key of the owner's own: its name, its value, its own Save. The rules of both are
 * the helper's (`collectCustomSecretDraft`); `left(note, warning, details)` is called once the key is saved. Left with
 * something typed or with its Save out, the page is kept as it stands (`unsaved`, section_levels.js): that Save ends as
 * it would have here, and a refusal is also said as a notice where the owner is by then.
 */
export function mountCustomKeyPage(container, { ctx = {}, left = () => {} } = {}) {
    const read = ctx.readSettings || readSettings;
    let gone = false, saving = false;
    container.innerHTML = `<p class="settings-page-lead">A key of your own that skills may read once you grant it.</p>
        <section class="ui-card settings-card" data-custom-secret-row>
            <div class="accounts-key-form">
                <div class="form-field ui-field"><label for="custom-key-name">Name</label>
                    <input id="custom-key-name" class="ui-control" type="text" data-custom-secret-key placeholder="SLACK_WEBHOOK_URL" autocomplete="off" spellcheck="false" aria-describedby="custom-key-help"></div>
                <div class="form-field ui-field"><label for="custom-key-value">Value</label><div class="secret-input-row">
                    <input id="custom-key-value" class="secret-input ui-control" type="password" data-custom-secret-value placeholder="Secret value" autocomplete="off" spellcheck="false">
                    <button type="button" class="btn btn-default secret-toggle" data-target="custom-key-value">Show</button></div></div>
            </div>
            <p class="settings-card-note" id="custom-key-help">Capital letters, digits and underscores, starting with a letter.</p>
            <div class="ui-action-row"><button type="button" class="btn btn-save" data-editor-save>Save</button>
                <span class="ui-result" data-editor-result role="status" aria-live="polite"></span></div>
        </section>`;
    bindSecretInputs(container);
    const result = container.querySelector('[data-editor-result]');
    const [save, name, value] = ['[data-editor-save]', '[data-custom-secret-key]', '[data-custom-secret-value]'].map((hook) => container.querySelector(hook));
    // Save sends the pair that stood at its press: the fields wait with it, and a refusal gives them back as they were.
    const wait = (busy) => [save, name, value].forEach((control) => setButtonBusy(control, busy));
    // Only an accepted read tells whether the name is taken: with none nothing is sent, and the next Save asks again. The
    // read is Save's own (`signal`): a shared one, though overtaken, is accepted while the session has read nothing yet.
    // What overtook it: a read that went out after it says what it would have, here already or still on its way; one that
    // was out before it may show the name still free, so with no other a new one is made.
    const compare = async () => {
        const newer = readSince();
        try { return await withinRequestLifetime((signal) => read({ signal, acceptedOnly: true })); } catch (error) {
            if (error?.name !== 'AbortError') throw error;
            return newer() || await read({ join: true, acceptedOnly: true });
        }
    };
    const onSave = async () => {
        const doc = container.ownerDocument, held = [save, name, value].find((control) => control === doc.activeElement);
        const draft = readCustomSecretDraft(container);
        saving = true;
        wait(true);
        let settings = null, unread = null;
        try {
            settings = await compare();
            if (!settings) throw new Error('A newer read or write came first');
        } catch (error) { unread = new SettingsComparisonError(error); }
        const custom = Array.isArray(settings?._meta?.custom_secret_keys) ? settings._meta.custom_secret_keys : [];
        // The keys already stored stand beside the new one, so a name that repeats one of them is refused.
        const others = custom.map((key) => ({ key, value: '', appliedValue: '', originalKey: key, clear: false, removed: false }));
        const { values, errors } = collectCustomSecretDraft([...draft, ...others],
            Object.keys(settings || {}).filter((key) => !custom.includes(key)));
        const refused = errors.find((error) => error.index === 0);
        const key = Object.keys(values)[0];
        let outcome = null;
        if (!refused && key) {
            outcome = unread ? { state: 'refused', message: { own: unread.message }, details: unread.details }
                : await commitSetting({ id: key, keys: [key], page: CUSTOM_KEY_PATH, name: key, control: { kind: 'secret' }, writer: 'generic' },
                    values[key], { confirmed: true, over: '', ask: ctx.ask });
        }
        saving = false;
        wait(false);
        if (gone) return;
        const here = ctx.onScreen?.(CUSTOM_KEY_PATH) !== false;
        if (landed(outcome)) {
            const said = [fmt('Added {name}.', { name: key }), outcome.message, outcome.details];
            name.value = value.value = '';
            resetSecretReveals(container);
            setResult(result, savedLine(...said));
            left(...said);
            ctx.releaseAside?.(CUSTOM_KEY_PATH);
            return;
        }
        if (here && refused) (refused.field === 'value' ? value : name).focus?.();
        else if (here && held && [doc.body, null].includes(doc.activeElement)) held.focus?.({ preventScroll: true });
        const line = outcome ? outcomeLine({ keys: [key], control: { kind: 'secret' } }, outcome) : null;
        // The one refusal that names the key says its name as a value; the others are whole sentences.
        const typed = name?.value.trim().toUpperCase() || '';
        const why = refused && fmt(`Not saved. ${refused.message.replace(` ${typed}. `, ' {name}. ')}`, { name: typed });
        const words = refused ? { text: why, tone: 'danger' } : line ? { text: line.text, tone: line.tone, details: line.details } : {};
        setResult(result, words);
        sayAway(ctx, CUSTOM_KEY_PATH, { own: 'New key' }, words);
        ctx.releaseAside?.(CUSTOM_KEY_PATH);
    };
    const onInput = () => setResult(result, {});
    const offRead = onSettingsRead(() => resetSecretReveals(container));
    save.addEventListener('click', onSave);
    container.addEventListener('input', onInput);
    return { unsaved: () => saving || Boolean(name.value || value.value), unmount() {
        gone = true;
        offRead();
        resetSecretReveals(container);
        save.removeEventListener('click', onSave);
        container.removeEventListener('input', onInput);
    } };
}
