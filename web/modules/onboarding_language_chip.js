// The language chip in the corner of the setup sheet: today's language, and a menu to choose another. Setup only stages
// the choice: a write now would create settings.json ahead of the one transaction that finishes setup, and the
// translations are made by the model being set up here. So the menu says when it takes effect, and the page stays as it is.
import { currentLanguage, currentPayload, fmt, isEnglish, tr } from './i18n.js';
import { controlIcon } from './page_icons.js';
import { ENGLISH_VALUE, OTHER_VALUE, displayName, languageOptions } from './settings_language.js';
import { bindDialogFocus, bindEnterSubmit, bindMenu, bindPopoverPosition } from './ui_interactions.js';

/**
 * Draw the chip into `host`. `staged()` is the choice held for Start, '' for none; `stage(value)` takes a new one: a code,
 * a name, or a description of a language to invent (the words «Other…» asks for, as Settings › Appearance does).
 */
export function bindLanguageChip(host, { staged, stage }) {
    let open = null;
    const now = () => staged() || (isEnglish() ? ENGLISH_VALUE : currentLanguage());
    // A code is said by its name; a name or a description typed in «Other…» stays as it was written.
    const label = (value) => (value === ENGLISH_VALUE ? 'English' : /^[a-z]{2,3}(-|$)/i.test(value) ? displayName(value) : value);
    if (host) {
        host.innerHTML = `<button type="button" class="btn btn-default" id="setup-language" aria-haspopup="menu">${controlIcon('globe', 16)}<span data-i18n-authored></span>${controlIcon('chevron', 14)}</button>`;
    }
    const chip = host?.querySelector('button');

    function paint() {
        const words = chip?.querySelector('span');
        const name = label(now());
        if (!words || words.textContent === name) return;
        words.textContent = name;
        chip.setAttribute('aria-label', fmt('Language: {name}', { name }));
    }

    function choose(value) {
        stage(value);
        paint();
    }

    function mount(className, role) {
        const popup = document.createElement('div');
        popup.className = `ui-popup ${className}`;
        popup.setAttribute('role', role);
        popup.setAttribute('aria-label', tr('setup.language.menu', 'Language'));
        document.body.append(popup);
        chip.setAttribute('aria-expanded', 'true');
        return popup;
    }
    const closed = (popup) => () => { popup.remove(); open = null; chip.setAttribute('aria-expanded', 'false'); };
    const note = () => Object.assign(document.createElement('p'), { className: 'ui-menu-note',
        textContent: tr('setup.language.later', 'I’ll switch once I’m awake.') });

    function openMenu() {
        const menu = mount('sheet-language-menu', 'menu');
        const current = now();
        const rows = languageOptions({ payload: currentPayload(), navigatorLanguages: navigator.languages || [], current });
        for (const row of rows) {
            const item = document.createElement('button');
            item.type = 'button';
            item.setAttribute('role', row.value === OTHER_VALUE ? 'menuitem' : 'menuitemradio');
            if (row.value !== OTHER_VALUE) item.setAttribute('aria-checked', String(row.value === current));
            item.textContent = row.value === OTHER_VALUE ? row.label : label(row.value);
            if (row.value !== OTHER_VALUE) item.setAttribute('data-i18n-skip', '');  // each language says its own name
            item.addEventListener('click', () => {
                open?.close({ restoreFocus: true });
                if (row.value === OTHER_VALUE) openField(); else choose(row.value);
            });
            menu.append(item);
        }
        menu.append(note());
        open = bindMenu(menu, { anchor: chip, onClose: closed(menu) });
    }

    // «Other…»: a code, a name or a language to invent, in the menu's own place.
    function openField() {
        const field = mount('sheet-language-field', 'dialog');
        field.setAttribute('aria-modal', 'true');
        field.innerHTML = `<label class="ui-field-label" for="setup-language-other">Other language</label>
            <div><input id="setup-language-other" class="ui-control" type="text" autocomplete="off" placeholder="Deutsch, pt-BR, Quenya">
            <button type="button" class="btn btn-default">Use</button></div>`;
        field.append(note());
        const [input, use] = [field.querySelector('input'), field.querySelector('button')];
        const position = bindPopoverPosition(field, { anchor: chip, align: 'end' });
        const done = closed(field);
        const outside = (event) => { if (!field.contains(event.target)) close(); };
        const release = bindDialogFocus(field, { initialFocus: input, returnFocus: chip, onEscape: () => close() });
        document.addEventListener('pointerdown', outside, true);
        function close() {
            document.removeEventListener('pointerdown', outside, true);
            position.destroy();
            release();
            done();
        }
        use.addEventListener('click', () => {
            const value = input.value.trim();
            close();
            if (value) choose(value);
        });
        bindEnterSubmit(input, use);
        open = { close };
    }

    chip?.addEventListener('click', () => { if (open) open.close({ restoreFocus: true }); else openMenu(); });
    paint();
    return { paint, destroy: () => open?.close() };
}
