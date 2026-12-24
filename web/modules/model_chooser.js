// Editable suggestions shared by the product's model editors. The input is
// the draft authority; catalogs enrich its list and never assign a value.
import { escapeHtmlAttr as escapeHtml } from './utils.js';
import { fmt } from './i18n.js';
import { bindOptionPress, bindPopoverPosition } from './ui_interactions.js';
import { bindScrollFade, revealPastFade } from './scroll_fade.js';
import { bindModelProgramFooter } from './model_program.js';

const choosers = new WeakMap();

/** The one help a typed model id has, under an unlisted id here and under the Model sheet's field (model_sheet.js):
 *  typing is welcome, and nothing promises that the source serves the id. Plain words the page's overlay says in the
 *  interface language wherever they stand, again whenever the language or its dictionary changes. */
export const MODEL_ID_HELP = 'You can enter a model ID your source supports.';

/** `meta` is a fact beside the name (a catalog price): shown apart, never part of the label or the search. */
export function modelOptions(items = []) {
    const seen = new Set();
    return items.map((item) => typeof item === 'string' ? { value: item, label: item }
        : { value: String(item.value ?? item.id ?? ''), label: String(item.label || item.name || item.value || item.id || ''),
            ...(item.custom ? {custom: true} : {}), ...(item.meta ? {meta: String(item.meta)} : {}),
            ...(item.selectionValue ? {selectionValue: String(item.selectionValue)} : {}) })
        .filter((item) => !seen.has(item.value) && seen.add(item.value));
}

export function matchingModelOptions(items, query) {
    const search = String(query || '').trim().toLocaleLowerCase();
    return modelOptions(items).filter(({ value, label, custom }) => !custom && (!search
        || value.toLocaleLowerCase().includes(search) || label.toLocaleLowerCase().includes(search)));
}

// An option names a model or a host: it is shown as written (`data-i18n-authored` on its row), so the page's note beside a
// name is said here. The one without a value ("Engine default model") is the page's own words.
const SHIPPED = ' (shipped list)';
const optionName = ({ value, label }) => (label?.endsWith(SHIPPED) ? fmt(`{model}${SHIPPED}`, { model: label.slice(0, -SHIPPED.length) }) : label || value);
function optionLabel(item) {
    return item.meta ? `<span class="ui-model-option-name">${escapeHtml(optionName(item))}</span> <span class="ui-model-option-meta" data-i18n-skip>${escapeHtml(item.meta)}</span>`
        : escapeHtml(optionName(item));
}

function optionsHtml(items, listId) {
    return modelOptions(items).map((item, index) =>
        `<div class="ui-model-option${item.meta ? ' ui-model-option-priced' : ''}" role="option" id="${escapeHtml(listId)}-${index}"
            data-model-value="${escapeHtml(item.value)}"${item.selectionValue ? ` data-model-selection-value="${escapeHtml(item.selectionValue)}"` : ''}${item.custom ? ' data-model-custom-option' : ''}${item.value ? ' data-i18n-authored' : ''} aria-selected="false">${optionLabel(item)}</div>`).join('');
}

export function modelChooserHtml(attrs, value, listId, items = [], { placeholder = 'Choose a model', labelUnlisted = true, programs = [] } = {}) {
    const options = `<div id="${escapeHtml(listId)}" class="scroll-fade-y" role="listbox">${optionsHtml(items, listId)}</div>`;
    const footer = '<div class="ui-model-footer" data-model-footer role="group" aria-label="Supplying program" aria-live="polite" aria-atomic="true" hidden></div>';
    const popup = `<div class="ui-popup ui-model-options" data-model-popup hidden>${options}${footer}</div>`;
    return `<span class="ui-model-chooser"><input class="ui-control" type="text" ${attrs}
        data-model-chooser data-model-programs="${escapeHtml(JSON.stringify(programs))}" role="combobox" aria-autocomplete="list" aria-expanded="false"
        aria-controls="${escapeHtml(listId)}" value="${escapeHtml(value)}"
        placeholder="${escapeHtml(placeholder)}" autocomplete="off" spellcheck="false">
        ${popup}${labelUnlisted ? `<span class="ui-field-help" data-model-custom role="status" hidden>${MODEL_ID_HELP}</span>` : ''}</span>`;
}

// The name is the name element's text alone: the price beside it never joins the label, the search or a repaint.
function readOptions(list) {
    return [...list.querySelectorAll('[data-model-value]')].map((node) => ({
        value: node.dataset.modelValue, label: (node.querySelector('.ui-model-option-name') || node).textContent,
        custom: node.hasAttribute('data-model-custom-option'), meta: node.querySelector('.ui-model-option-meta')?.textContent || '',
        selectionValue: node.dataset.modelSelectionValue,
    }));
}

export function updateModelChooser(input, items, programs) {
    choosers.get(input)?.update(items, programs);
}

/** Bind once per real input; dispose before its owner replaces or removes it. */
export function bindModelChooser(input) {
    if (!input || choosers.has(input)) return () => {};
    const doc = input.ownerDocument;
    const list = doc.getElementById(input.getAttribute('aria-controls'));
    if (!list) return () => {};
    const popup = list.closest('[data-model-popup]') || list;
    const owner = popup.parentElement;
    const footer = owner.querySelector('[data-model-footer]');
    list.setAttribute('aria-label', input.getAttribute('aria-label') || 'Models');
    let items = readOptions(list);
    const rowNodes = new Map([...list.querySelectorAll('[data-model-value]')].map((node, i) =>
        [node.dataset.modelValue, { node, item: items[i] }]));
    let nextOption = rowNodes.size;
    let visible = [];
    let active = -1;
    let composing = false;
    let opened = false;
    let position = null, unbindPress = null;
    let restoringFocus = false;
    const programs = bindModelProgramFooter(input, footer, (restoreFocus) => {
        if (opened && restoreFocus) focusInput();
        paintPopup();
    });
    programs.update(JSON.parse(input.dataset.modelPrograms || '[]'));
    const disposers = [];
    // The listbox is the popup's one scroller (the popup shell clips, never scrolls); the cue follows its options.
    disposers.push(bindScrollFade(list));
    const listen = (target, type, listener) => {
        target.addEventListener(type, listener);
        disposers.push(() => target.removeEventListener(type, listener));
    };

    function highlight(index) {
        active = index;
        [...list.querySelectorAll('[role="option"]')].forEach((node, ordinal) => {
            node.setAttribute('aria-selected', String(ordinal === active));
            if (ordinal === active) {
                input.setAttribute('aria-activedescendant', node.id);
                if (list.getBoundingClientRect && node.getBoundingClientRect) revealPastFade(list, node);
                else node.scrollIntoView({ block: 'nearest' });
            }
        });
        if (active < 0) input.removeAttribute('aria-activedescendant');
    }

    function customLabel() {
        const label = owner.querySelector('[data-model-custom]');
        if (label) label.hidden = !String(input.value || '').trim() || items.some(item => !item.custom && item.value === String(input.value || '').trim());
    }
    function paintPopup() {
        popup.hidden = !opened || (!visible.length && !list.querySelector('.ui-model-empty') && footer.hidden);
        input.setAttribute('aria-expanded', String(!popup.hidden));
        if (!popup.hidden) position?.reposition();
    }
    customLabel();
    function render() {
        customLabel();
        const selected = visible[active]?.value;
        visible = matchingModelOptions(items, input.value);
        // Catalogs can answer between pointerdown and click. Patch surviving options by model value,
        // keeping the pressed node and the ID referenced by the keyboard even if siblings are inserted.
        const removed = new Set(rowNodes.keys());
        const needsEmpty = !visible.length && owner.querySelector('[data-model-custom]')?.hidden !== false;
        if (!needsEmpty) list.querySelector('.ui-model-empty')?.remove();
        for (const [index, item] of visible.entries()) {
            removed.delete(item.value);
            let record = rowNodes.get(item.value);
            if (!record) {
                const node = doc.createElement('div');
                node.id = `${list.id}-${nextOption++}`;
                node.dataset.modelValue = item.value;
                if (item.value) node.dataset.i18nAuthored = '';
                node.setAttribute('role', 'option');
                record = { node };
                rowNodes.set(item.value, record);
            }
            const { node } = record;
            if (!record.item || record.item.label !== item.label || record.item.meta !== item.meta) {
                node.className = item.meta ? 'ui-model-option ui-model-option-priced' : 'ui-model-option';
                node.innerHTML = optionLabel(item);
            }
            record.item = item;
            if (list.children[index] !== node) list.insertBefore(node, list.children[index] || null);
        }
        for (const value of removed) {
            rowNodes.get(value).node.remove();
            rowNodes.delete(value);
        }
        if (needsEmpty && !list.querySelector('.ui-model-empty')) {
            const empty = doc.createElement('div');
            empty.className = 'ui-model-empty';
            empty.textContent = owner.querySelector('[data-model-custom]') ? MODEL_ID_HELP
                : 'No matching suggestions. You can keep this model ID.';
            list.appendChild(empty);
        }
        highlight(selected === undefined ? -1 : visible.findIndex((item) => item.value === selected));
        paintPopup();
    }

    function close() {
        opened = false;
        programs.close();
        popup.hidden = true;
        input.setAttribute('aria-expanded', 'false');
        input.removeAttribute('aria-activedescendant');
        active = -1;
        position?.destroy(); position = null;
        unbindPress?.(); unbindPress = null;
        if (popup.parentElement !== owner) owner.appendChild(popup);
        doc.removeEventListener('pointerdown', outside);
        doc.defaultView.removeEventListener('blur', close);
    }

    function open() {
        if (input.disabled) return;
        const wasOpen = opened;
        opened = true;
        const portal = input.closest('dialog[open]') || doc.body;
        if (popup.parentElement !== portal) portal.appendChild(popup);
        render();
        if (!position) position = bindPopoverPosition(popup, { anchor: input, field: input.closest('.ui-field') || input });
        doc.addEventListener('pointerdown', outside);
        doc.defaultView.addEventListener('blur', close);
        if (!wasOpen) {
            unbindPress = bindOptionPress(list, '[data-model-value]', option => choose(option.dataset.modelValue));
            programs.open();
            input.dispatchEvent(new Event('model-chooser:opened', { bubbles: true }));
        }
    }

    function outside(event) {
        if (event.target !== input && !popup.contains(event.target)) close();
    }

    function focusInput() {
        restoringFocus = true;
        input.focus({ preventScroll: true });
        restoringFocus = false;
    }

    function tabPastPopup(event) {
        // Resolve from the input, not the portalled footer at the end of body.
        const controls = [...doc.querySelectorAll('a[href], button, input, select, textarea, summary, [tabindex]')]
            .filter(n => !popup.contains(n) && n.tabIndex >= 0 && !n.matches(':disabled')
                && !n.closest('[hidden], [inert]') && n.getClientRects().length
                && doc.defaultView.getComputedStyle(n).visibility !== 'hidden');
        const next = controls[controls.indexOf(input) + 1];
        event.preventDefault();
        close();
        if (next) next.focus({ preventScroll: true });
        else focusInput();
    }

    function choose(value) {
        input.value = value;
        // An editor can keep a picked route distinct from the editable text it displays.
        const selectionValue = rowNodes.get(value)?.item?.selectionValue;
        input.dispatchEvent(selectionValue
            ? new doc.defaultView.CustomEvent('input', { bubbles: true, detail: { selectionValue } })
            : new doc.defaultView.Event('input', { bubbles: true }));
        input.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }));
        close();
        focusInput();
    }

    listen(input, 'focus', () => { if (!restoringFocus) open(); });
    listen(input, 'click', () => { if (!opened) open(); });
    listen(input, 'input', () => { if (!composing) open(); });
    listen(input, 'compositionstart', () => { composing = true; });
    listen(input, 'compositionend', () => { composing = false; open(); });
    listen(input, 'blur', event => { if (!popup.contains(event.relatedTarget)) close(); });
    listen(input, 'keydown', (event) => {
        if (composing || event.isComposing) return;
        if (event.key === 'Escape' && opened) {
            event.preventDefault(); event.stopPropagation(); close();
        } else if (event.key === 'Tab') {
            const action = footer?.querySelector('button:not(:disabled), a[href]');
            if (opened && !event.shiftKey && action) {
                event.preventDefault(); highlight(-1); action.focus({ preventScroll: true });
            } else close();
        }
        else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
            event.preventDefault();
            if (!opened) open();
            const delta = event.key === 'ArrowDown' ? 1 : -1;
            highlight(visible.length ? (active < 0 ? (delta > 0 ? 0 : visible.length - 1)
                : (active + delta + visible.length) % visible.length) : -1);
        } else if (event.key === 'Enter' && opened && active >= 0) {
            event.preventDefault(); choose(visible[active].value);
        }
    });
    // Keep focus/caret in the editable input; a touch scroll is still native.
    listen(popup, 'mousedown', (event) => event.preventDefault());
    listen(popup, 'focusout', () => {
        queueMicrotask(() => {
            if (opened && doc.activeElement !== input && !popup.contains(doc.activeElement)) close();
        });
    });
    listen(popup, 'keydown', event => {
        if (event.key === 'Escape') {
            event.preventDefault(); event.stopPropagation(); close(); focusInput();
        } else if (event.key === 'Tab' && footer?.contains(event.target)) {
            const actions = [...footer.querySelectorAll('button:not(:disabled), a[href]')];
            const next = actions[actions.indexOf(event.target) + (event.shiftKey ? -1 : 1)];
            if (next) { event.preventDefault(); next.focus({preventScroll: true}); }
            else if (event.shiftKey) { event.preventDefault(); focusInput(); }
            else tabPastPopup(event);
        }
    });
    choosers.set(input, { footer, update(next, producers) {
        if (producers !== undefined) {
            input.dataset.modelPrograms = JSON.stringify(producers);
            programs.update(producers);
        }
        items = modelOptions(next);
        customLabel();
        if (opened && !composing) render();
    } });
    return () => {
        close();
        for (const dispose of disposers) dispose();
        programs.dispose();
        choosers.delete(input);
    };
}

export function bindModelChoosers(container) {
    const disposers = [...(container?.querySelectorAll('[data-model-chooser]') || [])].map(bindModelChooser);
    return () => { for (const dispose of disposers) dispose(); };
}

/** Refresh only discovery-owned options; actual editable nodes stay mounted. */
export function updateModelChooserOptions(current, desired) {
    for (const input of current.querySelectorAll('[data-model-chooser]')) {
        const id = input.getAttribute('aria-controls');
        const list = [...desired.querySelectorAll('[role="listbox"]')].find((node) => node.id === id);
        if (list) {
            const next = [...desired.querySelectorAll('[data-model-chooser]')].find((node) => node.getAttribute('aria-controls') === id);
            updateModelChooser(input, readOptions(list), JSON.parse(next?.dataset.modelPrograms || '[]'));
        }
    }
}
