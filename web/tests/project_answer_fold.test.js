import assert from 'node:assert/strict';
import test from 'node:test';
import { ElementStub, installDom, modelChromeOverlay, restoreDom } from './chat_dom_fixture.js';
import { decorateProjectRow, resayProjectAnswerChrome, syncSavedProjectContext } from '../modules/project_answer.js';
import { applyPayload, currentPayload, withPassiveLookups } from '../modules/i18n.js';

test('the Project ending, limitation and saved-context label update in place from their original facts', () => {
    const { prior, mount } = installDom(), previous = currentPayload();
    try {
        mount.className = 'chat-messages';
        // Match the real feed's inherited i18n exclusion before its own language pass.
        const closest = mount.closest.bind(mount);
        mount.closest = selector => mount.matches(selector) ? mount : closest(selector);
        const incident = 'The provider timed out again on retry.', tail = ' (raw: <vendor_code>)';
        const completionNotice = { phase: 'error', cause: incident + tail, provider_incident: incident,
            undescribed: ['example_new_reason'], salvage: 'Preserved findings.' };
        const make = (role, text, notice = completionNotice) => {
            const bubble = document.createElement('div'), body = document.createElement('div');
            bubble.className = 'chat-bubble'; body.className = 'message';
            body.textContent = text;
            bubble.append(body); mount.append(bubble);
            const actions = decorateProjectRow(bubble, { role, projectId: 'test', projectName: 'Test', taskName: 'Ship release',
                fold: false, completion: true, limitation: 'An outcome needs your attention', completionNotice: notice });
            return { bubble, body, actions };
        };
        const system = make('system', 'Stored ending.'), answer = make('assistant', 'The audit is complete.');
        const legacy = make('assistant', 'Legacy answer.', null);
        syncSavedProjectContext(answer.bubble, true, 'original-request');
        const note = answer.bubble.querySelector('.saved-project-context');
        const warning = answer.bubble.querySelector('.project-answer-limitation');
        const outcome = system.body.querySelector('.ui-status'), cause = system.body.querySelector('.project-ending-cause');
        const details = system.body.querySelector('.project-ending-details'), [summary, line] = details.children;
        modelChromeOverlay(document, [], [cause]);
        const causeText = cause.firstChild;
        const retained = [[causeText, incident.length + 1, causeText, incident.length + tail.length]];
        const assertRetainedTail = () => {
            const [start, from, end, to] = retained[0];
            assert.equal(cause.firstChild, causeText);
            assert.equal(start, causeText);
            assert.equal(end, causeText);
            assert.equal(causeText.data.slice(from, to), tail.slice(1), 'the kept range still reads the literal tail');
            assert.equal(to, causeText.data.length, 'the saved endpoint stays in bounds for restoration');
        };
        details.open = true;
        summary.focus();
        assert.equal(outcome.textContent, 'Failed');
        assert.equal(cause.textContent, incident + tail);
        assert.equal(warning.title, incident + tail);
        assert.equal(summary.textContent, 'Recorded details');
        const entries = { 'code:task.headline.error': { text: 'Не удалось' }, [incident]: { text: 'Провайдер не ответил.' },
            'code:project.saved_context_note': { text: 'Сохранённый контекст.' },
            'code:project.ending.recorded_details': { text: 'Записанные сведения' },
            'Recorded reason: {code}': { text: 'Причина в записи: {code}' }, 'The audit is complete.': { text: 'Do not translate' },
            'Ship release': { text: 'Do not translate' }, 'Preserved findings.': { text: 'Do not translate' },
            'An outcome needs your attention': { text: 'Do not translate' }, [incident + tail]: { text: 'Do not translate' } };
        const resay = () => withPassiveLookups(() => resayProjectAnswerChrome(mount, retained));
        applyPayload({ language: 'ru', revision: 1, entries });
        assert.equal(cause.textContent, incident + tail, 'the global overlay leaves mounted chat text for the room repaint');
        resay();
        assert.equal(outcome.textContent, 'Не удалось');
        assert.equal(cause.textContent, 'Провайдер не ответил.' + tail);
        assertRetainedTail();
        assert.equal(warning.textContent, cause.textContent);
        assert.equal(warning.title, warning.textContent);
        assert.equal(note.textContent, 'Сохранённый контекст.');
        assert.equal(system.body.querySelector('.project-ending-title').textContent, 'Ship release');
        assert.equal(system.body.querySelector('.project-ending-salvage').textContent, 'Preserved findings.');
        assert.equal(legacy.bubble.querySelector('.project-answer-limitation').title, 'An outcome needs your attention');
        assert.equal(details.open, true);
        assert.deepEqual(details.children, [summary, line]);
        assert.equal(summary.textContent, 'Записанные сведения');
        assert.equal(line.textContent, 'Причина в записи: example_new_reason');
        const longer = 'Время ожидания повторного ответа провайдера истекло.';
        applyPayload({ language: 'ru', revision: 2, entries: { ...entries, [incident]: { text: longer } } });
        resay();
        assert.equal(cause.textContent, longer + tail);
        assertRetainedTail();
        assert.equal(warning.title, cause.textContent);
        applyPayload({ language: 'en', revision: 3 });
        resay();
        assert.equal(outcome.textContent, 'Failed');
        assert.equal(cause.textContent, incident + tail);
        assertRetainedTail();
        assert.equal(warning.title, incident + tail);
        assert.equal(answer.bubble.dataset.originId, 'original-request');
        assert.equal(answer.bubble.querySelector('.project-answer-limitation'), warning);
        assert.equal(answer.bubble.querySelector('.saved-project-context'), note);
        assert.equal(answer.bubble.querySelector('.system-message-actions'), answer.actions);
        assert.equal(document.activeElement, summary);
        assert.equal(answer.body.textContent, 'The audit is complete.');
    } finally { restoreDom(prior); applyPayload(previous); }
});

// A long Project answer in Main is folded when its text overflows, and a resize re-measures it. While a feed's
// width keeps moving the browser lays out only the rows near the screen (chat_reading_position.js marks the feed
// [data-resizing]); measuring a row it skips would lay that row out again on every frame of the move, so the
// answers in a moving feed wait, and are measured once the reading owner says the width held.
test('answer folds in a feed whose width still moves wait until the width holds', () => {
    const { prior, mount } = installDom();
    const listeners = new Map(), frames = [];
    globalThis.window.addEventListener = (type, fn) => listeners.set(type, [...(listeners.get(type) || []), fn]);
    globalThis.requestAnimationFrame = (fn) => { frames.push(fn); return frames.length; };
    const frame = () => frames.splice(0).forEach((fn) => fn());
    const fire = (type) => { for (const fn of listeners.get(type) || []) fn(); frame(); frame(); };
    try {
        const first = new ElementStub('div', globalThis.document);
        first.className = 'chat-bubble';
        first.append(Object.assign(new ElementStub('div', globalThis.document), { className: 'message' }));
        mount.append(first);
        decorateProjectRow(first, { role: 'assistant', projectId: 'project-1', projectName: 'Build' });
        frame();
        frame();  // a decorated answer is measured with the others two frames after it is laid out
        // Two answers on the page: one in a feed at rest, one in a feed whose width is moving.
        const measured = [];
        const answer = (id, moving, asleep = () => false) => {
            const classes = new Set(['chat-bubble', 'project-answer']);
            const message = { style: { setProperty() {} }, clipped: false, toggleAttribute(name, on) { if (name === 'data-fold-clipped') this.clipped = on; }, clientHeight: 100, get scrollHeight() { measured.push(id); return 300; }, querySelectorAll: () => [] };
            const holds = { '[data-resizing]': moving, '[data-laid]': asleep };
            return { classList: { contains: (name) => classes.has(name),
                toggle: (name, on) => { measured.push(`mark ${id}`); return on ? classes.add(name) : classes.delete(name); } },
                querySelector: (selector) => (selector === '.message' ? message : null),
                closest: (selector) => (selector.split(',').some((part) => holds[part.trim()]?.()) ? {} : null), classes, message };
        };
        let moving = true;
        const rows = [answer('at rest', () => false), answer('moving', () => moving)];
        globalThis.document.querySelectorAll = (selector) => (selector === '.chat-bubble.project-answer' ? rows : []);

        for (const fn of listeners.get('resize')) fn();
        frame();
        assert.deepEqual(measured, [], 'not in the frame of the change: a new width wakes sleeping rows after its frame callbacks');
        frame();
        assert.deepEqual(measured, ['at rest', 'mark at rest'], 'a resize measures only the answers in a feed at rest');
        assert.equal(rows[1].classes.has('is-folded'), false);
        assert.equal(rows[1].message.clipped, false, 'an unmeasured body is not marked');

        moving = false;
        measured.length = 0;
        fire('ouro:feed-width-settled');
        assert.deepEqual(measured, ['at rest', 'moving', 'mark at rest', 'mark moving'],
            'once the width holds every answer is measured, all of them before any is marked');
        assert.equal(rows[1].classes.has('is-folded'), true, 'and the one whose text overflows is folded');
        assert.equal(rows[1].message.clipped, true, 'its body wears the shared clipped-fold mark: the one edge fades it');

        // A row asleep (chat_row_sleep.js) keeps the fold it was measured with at this width: measuring it would lay
        // it out alone. One that fell asleep before it was ever measured has no fold yet: it is measured once (without
        // that, a long answer stayed cut through its letters with no fade), and then sleeps with it.
        let asleep = false;
        rows.push(answer('asleep', () => false, () => asleep));
        measured.length = 0;
        fire('ouro:page-shown');
        assert.deepEqual(measured, ['at rest', 'moving', 'asleep', 'mark at rest', 'mark moving', 'mark asleep']);
        asleep = true;
        rows.push(answer('never measured', () => false, () => true));
        measured.length = 0;
        fire('ouro:page-shown');
        assert.deepEqual(measured, ['at rest', 'moving', 'never measured', 'mark at rest', 'mark moving', 'mark never measured'],
            'Main shown again measures the rows awake and the one that slept before its first measure, not the one measured');
        assert.equal(rows.at(-1).message.clipped, true);
        measured.length = 0;
        fire('ouro:page-shown');
        assert.deepEqual(measured, ['at rest', 'moving', 'mark at rest', 'mark moving'], 'once measured, a sleeping row is left alone');

        // A new answer is measured with the others once it is laid out, with no resize or page change: an answer whose
        // markdown writes nothing late was otherwise never measured and stayed cut through its letters with no fade.
        const late = new ElementStub('div', globalThis.document);
        late.className = 'chat-bubble';
        const body = Object.assign(new ElementStub('div', globalThis.document), { className: 'message', clientHeight: 168,
            scrollHeight: 400, style: { setProperty() {} } });
        body.toggleAttribute = (name, on) => (on ? body.setAttribute(name, '') : body.removeAttribute(name));
        late.append(body);
        rows.push(late);  // the document's query finds it, as it finds every answer on the page
        measured.length = 0;
        decorateProjectRow(late, { role: 'assistant', projectId: 'project-1', projectName: 'Build' });
        frame();
        assert.deepEqual(measured, [], 'not in the frame it is added');
        assert.equal(body.hasAttribute('data-fold-clipped'), false);
        frame();
        assert.deepEqual(measured, ['at rest', 'moving', 'mark at rest', 'mark moving']);
        assert.equal(body.hasAttribute('data-fold-clipped'), true, 'the new answer itself is measured and marked');
        assert.equal(late.classList.contains('is-folded'), true);
    } finally {
        restoreDom(prior);
    }
});
