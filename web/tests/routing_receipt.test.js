// The owner message's routing receipt (routing_receipt.js) and its portal reconcile (work_portal.js): one line under
// his words — what happened to them, then the Project reference when they went to another room (a relay names the
// target works by title, CONTRACTS K4) — and the line steps aside only for the act its portal already shows.
import assert from 'node:assert/strict';
import test from 'node:test';
import { renderRoutingAnnotation, routingAnnotationText } from '../modules/routing_receipt.js';
import { reconcilePortalNotes } from '../modules/work_portal.js';
import { installDomDouble } from './dom_double.js';

function owner(env) {
    const bubble = env.el('div', { className: 'chat-bubble user' }, env.el('div', { className: 'message', text: 'tell the audit' }),
        env.el('div', { className: 'msg-time', text: '09:37' }));
    env.doc.body.append(bubble);
    return bubble;
}
const note = (bubble) => bubble.querySelector('.msg-routing-annotation');

test('a relay receipt names the work by its title and the room by its reference, on one line', () => {
    const env = installDomDouble();
    try {
        const bubble = owner(env);
        renderRoutingAnnotation(bubble, { action: 'steer_task', status: 'delivered', project_id: 'p-1',
            project_name: 'Audit room', target_task_ids: ['t-1'], target_titles: ['Audit the projects'] }, 1);
        const line = note(bubble);
        assert.ok(line.classList.contains('has-reference'));
        assert.equal(line.children[0].textContent, 'Passed on to «Audit the projects» in');
        assert.equal(line.children[1].getAttribute('aria-label'), 'Open project Audit room');
        assert.equal(line.dataset.destinationKey, 'p-1||t-1', 'the target comes from the typed target list');
        assert.equal(bubble.children.indexOf(line), bubble.children.length - 2, 'right above the time, never a second row');
        renderRoutingAnnotation(bubble, { action: 'tell_task', status: 'delivered', project_id: 'p-1', project_chat_id: 7 }, 1);
        assert.equal(note(bubble).children[0].textContent, 'Passed on to the work in', 'without titles: the work');
        renderRoutingAnnotation(bubble, { action: 'promote_chat_to_task', status: 'scheduled', project_id: 'p-1', project_chat_id: 7,
            target: 't-2', target_label: 'Audit' }, 1);
        assert.equal(note(bubble).children[0].textContent, 'Started as a task in');
    } finally { env.restore(); }
});

test('a stored work name shows compact, any cut said by an ellipsis, and nothing keeps a hidden copy of it', () => {
    const env = installDomDouble();
    try {
        // Shaped like the reported rows: an older host stored a nameless work's whole assignment (6417 characters on
        // 39 lines) and an owner's 824-character one-line message as the work's title.
        const order = ['# Community watch — one six-hourly GitHub pass', '',
            ...Array.from({ length: 37 }, (_, n) => `${n}. Read the current thread and its source before acting.`)].join('\n').padEnd(6417, ' x');
        const message = 'Проверь пожалуйста обработку длинных сообщений и покажи понятный краткий результат '.repeat(12).slice(0, 824);
        // Every word the line carries anywhere: its text, its attributes and data, a tooltip (`title`).
        const everything = (el) => [el.textContent, ...el.attrs.values(), ...Object.values(el.dataset), el.title || '',
            ...el.children.flatMap(everything)].join('\n');
        const lead = (titles) => {
            const bubble = owner(env);
            renderRoutingAnnotation(bubble, { action: 'steer_task', status: 'delivered', project_id: 'p-1', project_name: 'community-watch',
                target_task_ids: titles.map((_, n) => `t-${n}`), target_titles: titles }, 1);
            const line = note(bubble);
            assert.equal(line.children[1].getAttribute('aria-label'), 'Open project community-watch', 'the room reference stays');
            assert.ok(!everything(line).includes('Read the current thread') && !everything(line).includes(message.slice(200, 260)),
                'no tooltip, label or attribute keeps the stored text');
            return line.children[0].textContent;
        };
        assert.equal(lead(['Fix duplicate posts in the RSS import']), 'Passed on to «Fix duplicate posts in the RSS import» in');
        assert.equal(lead([order]), 'Passed on to «Community watch — one six-hourly GitHub pass…» in', 'its heading, then the cut');
        const cut = lead([message]).slice('Passed on to «'.length, -'» in'.length);
        assert.ok(cut.endsWith('…') && cut.length <= 81 && message.startsWith(cut.slice(0, -1)), cut);
        assert.equal(lead(['Fix CI', order]), 'Passed on to «Fix CI», «Community watch — one six-hourly GitHub pass…» in');
        assert.equal(lead([]), 'Passed on to the work in', 'a nameless work keeps the anonymous words');
    } finally { env.restore(); }
});

test('the work reading the relayed words keeps the receipt\'s work title and room reference', () => {
    const env = installDomDouble();
    try {
        const bubble = owner(env);
        const relay = { action: 'steer_task', project_id: 'p-1', project_name: 'Audit room',
            target_task_ids: ['t-1'], target_titles: ['Audit the projects'] };
        renderRoutingAnnotation(bubble, { ...relay, status: 'delivered' }, 1);
        renderRoutingAnnotation(bubble, { ...relay, status: 'read' }, 1);
        const line = note(bubble);
        assert.ok(line.classList.contains('has-reference'), 'read is a stronger receipt, never a weaker line');
        assert.equal(line.children[0].textContent, 'Passed on to «Audit the projects» in');
        assert.equal(line.children[1].getAttribute('aria-label'), 'Open project Audit room');
        assert.equal(line.dataset.annotationStatus, 'read');
        assert.equal(line.dataset.destinationKey, 'p-1||t-1', 'the same work and room as the delivered receipt');
    } finally { env.restore(); }
});

test('in its own room, refused or pending, the receipt is its words alone', () => {
    const env = installDomDouble();
    try {
        const bubble = owner(env);
        renderRoutingAnnotation(bubble, { action: 'steer_task', status: 'delivered', project_id: 'p-1', project_chat_id: 7,
            target: 't-1', target_label: 'Audit' }, 7);
        assert.equal(note(bubble).classList.contains('has-reference'), false);
        assert.equal(note(bubble).textContent, 'Steered task · Audit');
        renderRoutingAnnotation(bubble, { action: 'steer_task', status: 'refused', project_id: 'p-1', project_chat_id: 7,
            cause: 'Not delivered: the work has ended' }, 1);
        assert.equal(note(bubble).textContent, 'Not delivered: the work has ended');
        assert.equal(note(bubble).classList.contains('has-reference'), false, 'a refused act names no destination');
        renderRoutingAnnotation(bubble, { status: 'pending' }, 1);
        assert.equal(note(bubble).textContent, 'Choosing the right destination…');
        assert.equal(renderRoutingAnnotation(bubble, null, 1), true);
        assert.equal(note(bubble), null, 'no annotation, no line');
    } finally { env.restore(); }
});

test('the portal stands for the act that moved its work; words passed on later keep their receipt', () => {
    const env = installDomDouble();
    try {
        const { el, doc } = env;
        const feed = el('div');
        doc.body.append(feed);
        const portal = el('div', { className: 'chat-live-card', dataset: { taskId: 't-1', projectId: 'p-1', portal: '1' } });
        const receipt = (action) => {
            const bubble = owner(env);
            feed.append(bubble);
            renderRoutingAnnotation(bubble, { action, status: 'delivered', project_id: 'p-1', project_chat_id: 7, target: 't-1' }, 1);
            return note(bubble);
        };
        const moved = receipt('promote_chat_to_task');
        const passed = receipt('steer_task');
        const delivered = receipt('mailbox_delivery');
        reconcilePortalNotes(feed);
        assert.deepEqual([moved.hidden, passed.hidden, delivered.hidden], [false, false, false], 'no portal yet: every receipt shows');
        feed.append(portal);
        assert.equal(reconcilePortalNotes(feed), true);
        assert.equal(moved.hidden, true, 'the portal is that receipt\'s whole content');
        assert.equal(passed.hidden, false, 'a message passed on later is its own fact');
        assert.equal(delivered.hidden, false);
        portal.remove();
        reconcilePortalNotes(feed);
        assert.equal(moved.hidden, false, 'the receipt returns when its portal leaves the feed');
    } finally { env.restore(); }
});

test('words saved for Main\'s turn say saved and never its name; a Project room\'s own receipt keeps it', () => {
    const env = installDomDouble();
    try {
        const saved = { action: 'mailbox_delivery', status: 'delivered', target: 't-main' };
        const bubble = owner(env);
        renderRoutingAnnotation(bubble, saved, 1);
        assert.equal(note(bubble).textContent, 'Message saved for task', 'an unnamed turn: saved, nothing more');
        assert.equal(note(bubble).classList.contains('has-reference'), false, 'Main is no other room');
        // The turn's name tells its first request (here an old card's question), never the words that joined it: a
        // stored row from before this rule (live or replayed) says saved and nothing more in Main.
        const joined = { ...saved, project_name: 'Main', target_label: 'Two new blockers from the report…',
            target_titles: ['Two new blockers from the report…'] };
        renderRoutingAnnotation(bubble, joined, 1);
        assert.equal(note(bubble).textContent, 'Message saved for task');
        // A Project room's own receipt from before rows carried their Project address names that room's work.
        const own = owner(env);
        renderRoutingAnnotation(own, { ...saved, target_label: 'Audit room › Audit' }, 7);
        assert.equal(note(own).textContent, 'Message saved for task · Audit room › Audit');
        assert.equal(routingAnnotationText({ action: 'steer_task', status: 'delivered', target: 't-1', target_label: 'Ship' }, 1),
            'Steered task · Ship', 'a steer in Main names the work it chose');
        assert.equal(routingAnnotationText({ action: 'steer_task', status: 'delivered', target: 't-1' }), 'Steered task · Task',
            'other acts keep their generic name');
        const room = owner(env);
        renderRoutingAnnotation(room, { ...saved, project_id: 'p-1', project_chat_id: 7, target_titles: ['Audit'] }, 1);
        assert.equal(note(room).children[0].textContent, 'Passed on to «Audit» in', 'another Project keeps its reference');
    } finally { env.restore(); }
});

test('a follow-up that found no answer keeps the room reference beside its cause', () => {
    const env = installDomDouble();
    try {
        const bubble = owner(env);
        const relay = { action: 'mailbox_delivery', project_id: 'p-1', project_chat_id: 7,
            project_name: 'Audit room', target: 't-1' };
        renderRoutingAnnotation(bubble, { ...relay, status: 'delivered' }, 1);
        assert.ok(note(bubble).classList.contains('has-reference'));
        const cause = 'Not answered: the follow-up found no reply before the turn ended';
        renderRoutingAnnotation(bubble, { ...relay, status: 'unanswered', cause }, 1);
        const line = note(bubble);
        assert.ok(line.classList.contains('has-reference'), 'the words still went there: the room stays');
        assert.equal(line.children[0].textContent, cause, 'the host sentence is the lead, fully carried');
        assert.equal(line.children[1].getAttribute('aria-label'), 'Open project Audit room');
        assert.equal(renderRoutingAnnotation(bubble, { ...relay, status: 'delivered' }, 1), false);
        assert.equal(line.children[0].textContent, cause, 'an older ack of the same intake can arrive out of order');
        // Without a cause the line keeps the destination rows' shared lead, the same as a delivered relay.
        renderRoutingAnnotation(bubble, { ...relay, status: 'unanswered' }, 1);
        assert.ok(note(bubble).classList.contains('has-reference'));
        assert.equal(note(bubble).children[0].textContent, 'Passed on to the work in');
        // In its own room the unanswered line stays its words alone, like every non-destination receipt.
        const own = owner(env);
        renderRoutingAnnotation(own, { ...relay, project_chat_id: 8356723, status: 'unanswered', cause }, 8356723);
        assert.equal(note(own).classList.contains('has-reference'), false);
        assert.equal(note(own).textContent, cause);
    } finally { env.restore(); }
});

test('an unconfirmed write says so; a handled paused/ended fallback is a normal turn, never a refusal', () => {
    const env = installDomDouble();
    try {
        const bubble = owner(env);
        // An unverifiable mailbox write is neither saved nor refused: the line must not claim it landed.
        renderRoutingAnnotation(bubble, { action: 'mailbox_delivery', status: 'unconfirmed', target: 't-1' }, 1);
        assert.equal(note(bubble).textContent, 'Delivery not confirmed');
        assert.equal(note(bubble).classList.contains('has-reference'), false);
        // The host's own cause names what is unknown: the message, never a task start (`mailbox_write_unconfirmed`).
        const cause = 'Not confirmed: the message may not have reached the task';
        renderRoutingAnnotation(bubble, { action: 'mailbox_delivery', status: 'unconfirmed', target: 't-1',
            reason: 'mailbox_write_unconfirmed', cause }, 1);
        assert.equal(note(bubble).textContent, cause, 'the stamped sentence outranks the generic status line');
        assert.ok(!note(bubble).textContent.includes('start'));
        // A known closed/paused work falls back to the room's own admission: an ordinary turn receipt, no "Not delivered".
        renderRoutingAnnotation(bubble, { action: 'promote_chat_to_task', status: 'scheduled', target: 't-2', target_label: 'Audit' }, 1);
        assert.equal(note(bubble).textContent, 'Started task · Audit');
        assert.ok(!note(bubble).textContent.includes('Not delivered'), 'a handled fallback is not a refusal');
        // Only the host's own refused cause may say not delivered; the module never invents one for a delivered write.
        assert.ok(!routingAnnotationText({ action: 'mailbox_delivery', status: 'delivered', target: 't-1' }, 1).includes('Not delivered'));
    } finally { env.restore(); }
});
