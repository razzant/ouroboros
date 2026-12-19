import assert from 'node:assert/strict';
import test from 'node:test';
import { createChatPreview } from '../modules/chat_preview.js';
import { totalBudgetNow } from '../modules/consciousness_words.js';
import { applyPayload, currentPayload, pendingMisses } from '../modules/i18n.js';
import { createPanicRecovery } from '../modules/panic_recovery.js';
import { renderOpinionReviews } from '../modules/review_opinions.js';
import { panelPoolHeader, panelPoolLines } from '../modules/review_record_card.js';
import { resaySwarmLabels, syncSwarmReceipt } from '../modules/swarm_presentation.js';
import { resumeAcceptedWords, resumeRefusalWords } from '../modules/task_control_menu.js';
import { installDom, memoryStorage, PREVIEW_SCOPE, restoreDom } from './chat_dom_fixture.js';

function language(t, entries) {
    const prior = currentPayload();
    t.after(() => applyPayload(prior));
    applyPayload({ language: 'ru', english: false, entries: Object.fromEntries(Object.entries(entries).map(([key, text]) => [key, { text }])) });
}

test('budget and Resume use templates; amounts and server explanation never become translation keys', t => {
    language(t, { 'The total budget has {amount} left now: Resume continues it.': 'Осталось {amount}.',
        'The total budget has less than {amount} left now: Resume continues it.': 'Осталось меньше {amount}.',
        'Resume accepted. {hold}': 'Принято. {hold}', 'Server explanation stays visible': 'SHOULD NOT APPEAR' });
    const { words } = totalBudgetNow({ remaining_known_usd: 12.34, limit_usd: 100 });
    assert.match(words, /^Осталось .*12/);
    for (const [limit, left, amount] of [[100, 0.5, '$1'], [100.15, 0.005, '$0.01']]) {
        assert.deepEqual(totalBudgetNow({ remaining_known_usd: left, limit_usd: limit }),
            { room: true, words: `Осталось меньше ${amount}.` });
    }
    const opaque = 'Server explanation stays visible';
    assert.equal(resumeAcceptedWords({ project_admission_hold: { explanation: opaque } }), `Принято. ${opaque}`);
    assert.equal(resumeRefusalWords({ body: { cause: 'unknown', message: opaque } }), opaque);
    assert.deepEqual(pendingMisses(), []);
});

test('mounted preview status and swarm receipt repaint without replacing the saved row', t => {
    const { mount, prior } = installDom();
    t.after(() => restoreDom(prior));
    const storage = memoryStorage();
    const preview = createChatPreview({ feed: mount, room: [1, ''], scope: PREVIEW_SCOPE,
        label: () => 'Swarm', storage: () => storage, mutate: fn => fn() });
    t.after(() => preview.destroy());
    preview.save([{ history_id: 'chat:1', role: 'user', text: 'Swarm' }]);
    assert.equal(preview.show(), true);
    preview.failed({ status: 500 });
    const [banner, message] = mount.firstElementChild.children;
    const footEl = document.createElement('div'); mount.append(footEl);
    const record = { root: mount, footEl };
    syncSwarmReceipt(record, { metadata: { subagents_mode: 'swarm' }, swarm_efficiency: { subagent_count: 2 },
        swarm_receipt: { cost: { known_final_usd: 1.25 } } });
    const receipt = record.swarmReceiptEl;
    language(t, { 'Saved text preview · not current': 'Копия устарела', Swarm: 'Рой', '{n} subagents requested': 'Запрошено: {n}', '{amount} known': 'Известно: {amount}' });
    assert.equal(preview.resayLabel(), true);
    resaySwarmLabels(mount);
    assert.equal(mount.firstElementChild.children[1], message);
    assert.equal(message.querySelector('.message').textContent, 'Swarm');
    assert.equal(banner.textContent, 'Копия устарела');
    assert.equal(record.swarmReceiptEl, receipt);
    assert.equal(receipt.textContent, 'Рой · Запрошено: 2 · Известно: $1.25');
});

test('review headers render via fixed copy while stored facts and the English record keep their words', t => {
    const panel = { surface: 'change', panel_facts: { strictness: 'blocking', seats: 2, chosen_by: 'owner' } };
    const original = panelPoolLines(panel);
    const authorship = 'Author decision';
    const group = { id: 'group', label: 'Plan review', surface: 'plan', attempts: [{ id: 'ask', participants: [] }],
        authorDecisionText: authorship };
    language(t, { Blocking: 'Блокирующее', 'Plan review': 'План', 'Author decision': '<Решение>', 'Record facts': 'Детали' });
    assert.match(panelPoolHeader(panel, { localized: true }), /^Блокирующее/);
    assert.deepEqual(panelPoolLines(panel), original);
    const html = renderOpinionReviews([group], { sectionExpanded: true });
    assert.match(html, /План/);
    assert.match(html, /<dt>&lt;Решение&gt;<\/dt><dd>Author decision<\/dd>/);
});

test('Panic language refresh keeps the selected checkbox and does not submit or refresh', t => {
    const { mount, prior } = installDom();
    t.after(() => restoreDom(prior));
    const panic = createPanicRecovery({ insertMessageNode: node => mount.append(node), stampNodeTimestamp: () => {},
        resume: () => assert.fail('no Resume on a language change'), refresh: () => assert.fail('no census on a language change') });
    t.after(() => panic.destroy());
    panic.snapshot({ panic_recovery_complete: true,
        panic_recovery: [{ task_id: 'work', panic_hold_id: 'hold', task_name: 'Stopped by Panic' }] });
    const bubble = panic.node(), box = bubble.querySelector('input');
    box.checked = true;
    box.listeners.get('change')[0]({ target: box });
    box.focus();
    const button = bubble.querySelector('[data-panic-resume]');
    assert.equal(button.textContent, 'Resume 1 selected');
    language(t, { System: 'Система', 'Stopped by Panic': 'Остановлено', 'Resume {n} selected': 'Возобновить {n}' });
    panic.resayLabels();
    assert.equal(bubble.querySelector('input'), box);
    assert.equal(document.activeElement, box);
    assert.equal(box.checked, true);
    assert.equal(bubble.querySelector('section').getAttribute('aria-label'), 'Остановлено');
    assert.equal(bubble.querySelector('.panic-recovery-name').textContent, 'Stopped by Panic');
    assert.equal(bubble.querySelector('[data-panic-resume]'), button);
    assert.equal(button.textContent, 'Возобновить 1');
});
