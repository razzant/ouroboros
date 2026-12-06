import test from 'node:test';
import assert from 'node:assert/strict';

import {
    effectiveStartMode,
    isFramedWidget,
    isRetainedWidget,
    renderWidgetCardParts,
    renderWidgetFacade,
    setWidgetCardFault,
    syncWidgetCardControls,
    WIDGET_START_MODE_LABELS,
    WIDGET_START_MODES,
    widgetCodeHoldKey,
    widgetStartsOnShow,
    withWidgetStartMode,
} from '../modules/widget_card.js';
import { WIDGET_WIDTH_STEPS } from '../modules/widget_size.js';
import { drawn, moreTriggerFaults } from './helpers/shared_parts.js';
import { FLUENT } from '../modules/fluent_glyphs.js';

function tab(render, overrides = {}) {
    return { key: 'demo:main', skill: 'demo', tab_id: 'main', title: 'Demo', render, ...overrides };
}

// The head's two parts as widgets.js places them: the lifecycle controls (`run`), then the card menu.
function controlsOf(widget) {
    const { run, menu } = renderWidgetCardParts(widget);
    return `${run}${menu}`;
}

test('effective launch policy: owner override > author render.start > kind default', () => {
    const module = tab({ kind: 'module', entry: 'widget.js', start: 'auto' });
    // Author's validated value.
    assert.equal(effectiveStartMode(module, { widget_start_mode: {} }), 'auto');
    assert.equal(effectiveStartMode(module, null), 'auto');
    // Owner override wins, for every mode the validator allows.
    for (const mode of WIDGET_START_MODES) {
        assert.equal(effectiveStartMode(module, { widget_start_mode: { 'demo:main': mode } }), mode);
    }
    // An override for another card never leaks; a garbage override is ignored.
    assert.equal(effectiveStartMode(module, { widget_start_mode: { 'other:main': 'manual' } }), 'auto');
    assert.equal(effectiveStartMode(module, { widget_start_mode: { 'demo:main': 'always' } }), 'auto');
    // The server key is the lookup key; skill:tab_id is the fallback.
    const unkeyed = tab({ kind: 'module', entry: 'widget.js', start: 'auto' }, { key: undefined });
    assert.equal(effectiveStartMode(unkeyed, { widget_start_mode: { 'demo:main': 'manual' } }), 'manual');
});

test('payloads registered before the validator filled `start` fall back to the kind default', () => {
    assert.equal(effectiveStartMode(tab({ kind: 'module', entry: 'widget.js' }), {}), 'manual');
    assert.equal(effectiveStartMode(tab({ kind: 'iframe', route: 'view' }), {}), 'manual');
    assert.equal(effectiveStartMode(tab({ kind: 'declarative', schema_version: 1, components: [] }), {}), 'auto');
    assert.equal(effectiveStartMode(tab({ kind: 'module', entry: 'widget.js', start: 'bogus' }), {}), 'manual');
    assert.equal(effectiveStartMode({ skill: 's', tab_id: 't' }, {}), 'auto');
});

test('retain is the third policy: it starts like auto and keeps only a FRAMED card running while hidden', () => {
    assert.equal(effectiveStartMode(tab({ kind: 'module', entry: 'widget.js', start: 'retain' }), {}), 'retain');
    assert.deepEqual(WIDGET_START_MODES, ['auto', 'manual', 'retain']);
    const kept = tab({ kind: 'module', entry: 'widget.js', start: 'retain' });
    assert.equal(isRetainedWidget(kept, {}), true);
    assert.equal(isRetainedWidget(tab({ kind: 'iframe', route: 'view' }), { widget_start_mode: { 'demo:main': 'retain' } }), true);
    // The owner's override wins in both directions.
    assert.equal(isRetainedWidget(kept, { widget_start_mode: { 'demo:main': 'auto' } }), false);
    assert.equal(isRetainedWidget(tab({ kind: 'module', entry: 'widget.js' }), { widget_start_mode: { 'demo:main': 'retain' } }), true);
    // A declarative card is host-drawn: it always disposes on leave, whatever the override says.
    assert.equal(isRetainedWidget(tab({ kind: 'declarative', schema_version: 1, components: [] }), { widget_start_mode: { 'demo:main': 'retain' } }), false);
    assert.equal(isRetainedWidget(null, {}), false);
    assert.equal(isRetainedWidget(undefined, null), false);
});

test('a card starts by itself where it is shown only under a launch policy read as not Manual and no hold of it', () => {
    const framed = tab({ kind: 'module', entry: 'widget.js', start: 'auto' }, { revision: 'r2' });
    const holds = (reasons = {}) => ({ reason: (key, rev = '') => reasons[`${key}@${rev}`] || reasons[key] || '' });
    assert.equal(widgetCodeHoldKey(framed), 'widget:demo:main', 'the one key every place holds a widget\'s code by');
    assert.equal(widgetStartsOnShow(framed, {}, holds(), 'costs:demo:main'), true);
    assert.equal(widgetStartsOnShow(framed, null, holds(), 'costs:demo:main'), false, 'unread: the owner\'s Manual is unknown');
    assert.equal(widgetStartsOnShow(framed, { widget_start_mode: { 'demo:main': 'manual' } }, holds(), 'board:demo:main'), false);
    assert.equal(widgetStartsOnShow(framed, {}, holds({ 'costs:demo:main': 'owner' }), 'costs:demo:main'), false, 'that place\'s Stop');
    assert.equal(widgetStartsOnShow(framed, {}, holds({ 'costs:demo:main': 'owner' }), 'board:demo:main'), true, 'another place\'s Stop is its own');
    assert.equal(widgetStartsOnShow(framed, {}, holds({ 'widget:demo:main@r2': 'start' }), 'board:demo:main'), false, 'a start the page did not outlive');
    assert.equal(widgetStartsOnShow(framed, {}, holds({ 'widget:demo:main@r1': 'start' }), 'board:demo:main'), true, 'a new revision starts');
    assert.equal(widgetStartsOnShow(tab({ kind: 'declarative', schema_version: 1, components: [] }), null, holds(), 'x'), true, 'host-drawn');
});

function fakeCard() {
    const tones = new Set(['btn-primary']);
    const marks = new Set();
    const power = { textContent: '', disabled: false, tones, marks,
        classList: { toggle: (name, on) => (on ? tones.add(name) : tones.delete(name)) },
        toggleAttribute: (name, on) => (on ? marks.add(name) : marks.delete(name)) };
    const stop = { hidden: true };
    const status = { hidden: false, dataset: {}, textContent: '' };
    const details = { hidden: true, textContent: '' };
    const items = WIDGET_START_MODES.map((mode) => {
        const attrs = {};
        return { dataset: { widgetStartMode: mode }, attrs, setAttribute: (name, value) => { attrs[name] = value; } };
    });
    return {
        power,
        stop,
        status,
        details,
        items,
        querySelector: (selector) => ({ '[data-widget-power]': power, '[data-widget-stop]': stop, '[data-widget-status]': status,
            '[data-widget-fault-details]': details })[selector] || null,
        querySelectorAll: (selector) => (selector === '[data-widget-start-mode]' ? items : []),
    };
}

test('the status badge is honest about keep-alive: "Keeps running" only for a running retain card', () => {
    const card = fakeCard();
    syncWidgetCardControls(card, 'running', 'retain');
    assert.deepEqual(card.status, { hidden: false, dataset: { tone: 'ok' }, textContent: 'Keeps running' });
    // Running: the power says Stop on a neutral body, marked running (style.css keeps Stop in the menu), and the
    // menu's Stop is offered; crimson is Start's alone.
    assert.deepEqual([card.power.textContent, [...card.power.tones], [...card.power.marks]], ['Stop', ['btn-default'], ['data-running']]);
    assert.equal(card.stop.hidden, false);
    assert.equal(card.power.disabled, false);
    assert.deepEqual(card.items.map((item) => item.attrs['aria-checked']), ['false', 'false', 'true']);
    syncWidgetCardControls(card, 'running', 'auto');
    assert.equal(card.status.textContent, 'Running');
    // Without a mode the caller does not know it: the plain running sentence.
    syncWidgetCardControls(card, 'running');
    assert.equal(card.status.textContent, 'Running');
    syncWidgetCardControls(card, 'stopping', 'retain');
    assert.equal(card.status.textContent, 'Stopping…');
    assert.equal(card.status.dataset.tone, 'neutral');
    assert.equal(card.power.disabled, true);
    assert.deepEqual([card.power.textContent, [...card.power.marks]], ['Stop', ['data-running']]);
    syncWidgetCardControls(card, 'stopped', 'retain');
    assert.equal(card.status.hidden, true);
    assert.deepEqual([card.power.textContent, [...card.power.tones], [...card.power.marks]], ['Start', ['btn-primary'], []]);
    assert.equal(card.stop.hidden, true);
});

test('framed cards carry Start/Stop and the launch policy; every card carries the width steps', () => {
    assert.equal(isFramedWidget(tab({ kind: 'module', entry: 'widget.js' })), true);
    assert.equal(isFramedWidget(tab({ kind: 'iframe', route: 'view' })), true);
    assert.equal(isFramedWidget(tab({ kind: 'declarative', schema_version: 1, components: [] })), false);
    const declarative = controlsOf(tab({ kind: 'declarative', schema_version: 1, components: [] }));
    assert.equal(renderWidgetCardParts(tab({ kind: 'declarative', schema_version: 1, components: [] })).run, '');
    assert.doesNotMatch(renderWidgetCardParts(tab({ kind: 'module', entry: 'widget.js' })).menu, /data-widget-power/);
    assert.doesNotMatch(declarative, /data-widget-power|data-widget-status|data-widget-start-mode|Launch policy/);
    const controls = controlsOf(tab({ kind: 'module', entry: 'widget.js' }));
    // Exactly one primary control; the policy is a secondary menu of radio items.
    assert.equal((controls.match(/btn-primary/g) || []).length, 1);
    assert.match(controls, /data-widget-power>Start</);
    assert.match(controls, /class="ui-status" data-tone="neutral" data-widget-status hidden/);
    for (const markup of [controls, declarative]) {
        assert.match(markup, /<dialog class="skills-card-menu-dialog ui-popup" role="menu" aria-label="Widget options"/);
        // Its More is the shell's one ⋯, its name also its tooltip (owner decision 27.11.2026), read from the drawn button.
        const menu = drawn(markup);
        assert.deepEqual(moreTriggerFaults(menu), []);
        assert.deepEqual(menu.querySelectorAll('.skills-card-menu-trigger').map((trigger) => [trigger.dataset.widgetMenuTrigger,
            trigger.getAttribute('aria-label'), trigger.getAttribute('aria-haspopup'), trigger.getAttribute('aria-expanded')]),
        [['', 'Widget options', 'menu', 'false']]);
        // The width steps are one radio group; Reset is a plain item, never checked.
        assert.match(markup, /<div role="group" aria-label="Size">/);
        for (const { w, label } of WIDGET_WIDTH_STEPS) {
            // A radio's mark is exactly the set's check, its words after it.
            const check = markup.match(new RegExp(`role="menuitemradio"[^>]*data-widget-size="${w}" aria-checked="false"><span class="widgets-menu-check" aria-hidden="true"><svg [^>]*>(.*?)</svg></span>${label}<`));
            assert.equal(check?.[1], FLUENT['checkmark-20-regular'], label);
        }
        assert.match(markup, /role="menuitem" class="skills-menu-item widgets-menu-item" data-widget-size="reset"><span class="widgets-menu-check" aria-hidden="true"><\/span>Reset size</);
        assert.match(markup, /data-widget-size-note hidden>Widths apply when the list is wide\.</);
        // Resize picks the one card a finger adjusts; the menu shows it only under a finger (widths.canAdjust()).
        assert.match(markup, /role="menuitem" class="skills-menu-item widgets-menu-item" data-widget-adjust hidden><span class="widgets-menu-check" aria-hidden="true"><\/span>Resize</);
        assert.doesNotMatch(markup, /aria-checked="true"/);
    }
    assert.match(controls, /<div role="group" aria-label="Launch policy">/);
    assert.match(controls, /data-widget-stop hidden[^>]*>.*Stop</);
    assert.doesNotMatch(declarative, /data-widget-stop/);
    assert.ok(controls.indexOf('data-widget-start-mode') < controls.indexOf('data-widget-size'), 'the launch policy comes first');
    for (const mode of WIDGET_START_MODES) {
        assert.match(controls, new RegExp(`role="menuitemradio"[^>]*data-widget-start-mode="${mode}"`));
    }
});

test('a skill\'s placed controls get one checked item each on its widget card, named by state, not action', () => {
    const menu = renderWidgetCardParts(tab({ kind: 'declarative', schema_version: 1, components: [] }), {
        contributionVisibility: [{ key: 'claudexor_quotas:quota', label: 'Quotas', place: 'Chip above the composer', hidden: false },
            { key: 'claudexor_quotas:save', label: 'Save', place: 'On replies', hidden: true }],
    }).menu;
    assert.match(menu, /role="group" aria-label="Shown in chat" data-widget-contributions/);
    assert.match(menu, /role="menuitemcheckbox"[^>]*data-widget-contribution-key="claudexor_quotas:quota" data-widget-contribution-hidden="false" aria-checked="true" aria-label="Quotas, chip above the composer"/);
    assert.match(menu, /data-widget-contribution-key="claudexor_quotas:save" data-widget-contribution-hidden="true" aria-checked="false"/);
    assert.doesNotMatch(menu, /Hide |Show /, 'the check carries the state; the words name the control');
    assert.ok(menu.indexOf('Shown in chat') < menu.indexOf('aria-label="Size"'), 'the group stands before Size');
    assert.doesNotMatch(renderWidgetCardParts(tab({ kind: 'declarative', schema_version: 1, components: [] })).menu, /Shown in chat/);
});

test('a card menu is the same markup however many widgets the page shows', () => {
    // The scale invariant (docs/DESIGN.md "Widgets board"): nothing in a card's
    // label or menu depends on its neighbours, so 1 card and 18 cards read alike.
    const one = controlsOf(tab({ kind: 'module', entry: 'widget.js' }));
    const many = Array.from({ length: 18 }, (_, i) => controlsOf(
        tab({ kind: 'module', entry: 'widget.js' }, { key: `skill${i}:main`, skill: `skill${i}` }),
    ));
    assert.ok(many.every((markup) => markup === one));
});

test('start-mode payload is a whole-map replace that keeps every other card', () => {
    const current = { 'game:main': 'retain', 'gone:old': 'manual' };
    assert.deepEqual(
        withWidgetStartMode(current, 'demo:main', 'auto'),
        { 'game:main': 'retain', 'gone:old': 'manual', 'demo:main': 'auto' },
    );
    assert.deepEqual(current, { 'game:main': 'retain', 'gone:old': 'manual' });
    assert.deepEqual(withWidgetStartMode(null, 'demo:main', 'manual'), { 'demo:main': 'manual' });
    assert.deepEqual(withWidgetStartMode(['x'], 'demo:main', 'manual'), { 'demo:main': 'manual' });
});

function fakeMount(children = '') {
    const mount = {
        innerHTML: children,
        firstElementChild: { style: { setProperty() {} } },
        // A facade or a frame already in the mount is what `querySelector` finds.
        querySelector: (selector) => (
            (selector.includes('[data-widget-facade]') && mount.innerHTML.includes('data-widget-facade'))
            || (selector.includes('iframe') && mount.innerHTML.includes('<iframe'))
                ? {} : null
        ),
    };
    return mount;
}

test('the facade shows a glyph icon as given and falls back to the page glyph for an icon NAME', () => {
    const framed = { kind: 'module', entry: 'widget.js', height: 360 };
    const emoji = fakeMount();
    renderWidgetFacade(emoji, tab(framed, { icon: '🎮', title: 'Game' }));
    assert.match(emoji.innerHTML, /widgets-facade-icon" aria-hidden="true">🎮</);
    assert.match(emoji.innerHTML, /widgets-facade-title" data-i18n-authored>Game</);
    // `register_ui_tab` stamps the NAME `extension` when the author gives none;
    // any identifier-like name (a named-icon set the host does not have) is not
    // a glyph either — never render the word.
    for (const name of ['extension', 'gamepad', 'cloud', 'my_icon-2']) {
        const mount = fakeMount();
        renderWidgetFacade(mount, tab(framed, { icon: name }));
        assert.equal(mount.innerHTML.includes(`>${name}<`), false, name);
        assert.match(mount.innerHTML, /<svg/);
    }
    const bare = fakeMount();
    renderWidgetFacade(bare, tab(framed, { icon: '' }));
    assert.match(bare.innerHTML, /<svg/);
    // A symbol character is a glyph.
    const star = fakeMount();
    renderWidgetFacade(star, tab(framed, { icon: '★' }));
    assert.match(star.innerHTML, />★</);
});

test('the facade is idempotent and never paints over a frame still settling its stop', () => {
    const framed = { kind: 'module', entry: 'widget.js' };
    const settling = fakeMount('<iframe class="widgets-frame"></iframe>');
    renderWidgetFacade(settling, tab(framed));
    assert.equal(settling.innerHTML, '<iframe class="widgets-frame"></iframe>');
    const done = fakeMount('<div class="widgets-facade" data-widget-facade>kept</div>');
    renderWidgetFacade(done, tab(framed));
    assert.equal(done.innerHTML, '<div class="widgets-facade" data-widget-facade>kept</div>');
    assert.equal(renderWidgetFacade(null, tab(framed)), undefined);
});

test('the launch-policy menu speaks to the owner: "Keep running", never the enum name', () => {
    assert.deepEqual(WIDGET_START_MODE_LABELS, { auto: 'Auto', manual: 'Manual', retain: 'Keep running' });
    const controls = controlsOf(tab({ kind: 'module', entry: 'widget.js' }));
    assert.doesNotMatch(controls, /\(retain\)/);
    assert.match(controls, /Keep running</);
});

test('a widget fault survives unchanged reconciliation and clears on a lifecycle transition', () => {
    const card = fakeCard();
    syncWidgetCardControls(card, 'running', 'retain');
    const power = card.querySelector('[data-widget-power]');
    const status = card.querySelector('[data-widget-status]');

    setWidgetCardFault(card, 'Widget script error: boom');
    assert.equal(status.hidden, false);
    assert.equal(status.dataset.tone, 'error');
    assert.equal(status.textContent, 'Widget script error: boom');
    // The frame is still mounted, so the power keeps saying Stop (offered in the card menu).
    assert.equal(power.textContent, 'Stop');
    assert.equal(power.disabled, false);

    // A reconnect reconciles an unchanged, still-mounted card as running.
    syncWidgetCardControls(card, 'running', 'retain');
    assert.equal(status.dataset.tone, 'error');
    assert.equal(status.textContent, 'Widget script error: boom');

    syncWidgetCardControls(card, 'stopping', 'retain');
    assert.equal(status.dataset.widgetFault, undefined);
    assert.equal(status.dataset.tone, 'neutral');
    assert.equal(status.textContent, 'Stopping…');

});

test('a mount that ended by itself settles stopped with its fault, its cause in the menu, and Start again', () => {
    const card = fakeCard();
    syncWidgetCardControls(card, 'running', 'auto');
    setWidgetCardFault(card, "Stopped — couldn't load its files", { details: 'Widget file access ended', ended: true });
    assert.deepEqual([card.details.hidden, card.details.textContent], [false, 'Widget file access ended']);
    // The page settles it stopped (widgets.js): the fault survives the stop, and Start again is the neutral recovery.
    for (const state of ['stopping', 'stopped']) {
        syncWidgetCardControls(card, state, 'auto');
        assert.deepEqual([card.status.textContent, card.status.dataset.tone], ["Stopped — couldn't load its files", 'error'], state);
    }
    assert.deepEqual([card.power.textContent, [...card.power.marks], [...card.power.tones]], ['Start again', [], ['btn-default']]);
    assert.equal(card.stop.hidden, true);
    assert.equal(card.details.textContent, 'Widget file access ended');
    // The owner's start clears it; the next stopped card offers the crimson Start.
    syncWidgetCardControls(card, 'starting', 'auto');
    assert.equal(card.status.dataset.widgetFault, undefined);
    assert.deepEqual([card.details.hidden, card.details.textContent], [true, '']);
    syncWidgetCardControls(card, 'stopped', 'auto');
    assert.deepEqual([card.power.textContent, [...card.power.marks], [...card.power.tones]], ['Start', [], ['btn-primary']]);
    // A fault of a frame that still runs is no ended mount: a stop clears it (the test above).
    setWidgetCardFault(card, 'Widget script error: boom');
    assert.equal(card.details.hidden, true);
});
