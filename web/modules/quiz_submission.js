// Quiz-local draft and one immutable, explicitly submitted attempt. This is not an
// outbox: restoration and recovery only GET; only a new owner press can POST. Drafts
// save as they are typed and an emptied field releases them: no separate control
// clears them (docs/DESIGN.md "Quiz card").
import { ANSWERABLE_QUIZ_STATES, hasAnswerFiles } from './question_presentation.js';
import { fmt, tx, withPassiveLookups } from './i18n.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { attachChatInputSizing } from './chat_input_sizing.js';

const PREFIX = 'ouro_quiz_reply_v1:';
const LOCAL_EVENT = 'ouro:quiz-reply';
const WAIT_MS = 15000;
const keyOf = quiz => `${PREFIX}${JSON.stringify([quiz.taskId, quiz.quizId])}`;
const attemptKey = quiz => `${keyOf(quiz)}:attempt`;
const terminal = state => ['answered', 'closed', 'superseded'].includes(state);
const nonce = () => globalThis.crypto?.randomUUID?.() || `q-${Date.now()}-${Math.random().toString(36).slice(2)}`;
// Each window's words that storage did not take, by question: a history page or a room can take their card away, and the
// next one still holds them. They end with the window, which another data profile loads anew.
const UNSAVED = new WeakMap();

// A stalled transport/body/detail read must release the UI, not declare failure.
// Its late positive answer is still consumed by the caller's original promise.
function bounded(promise, ms, view) {
    let timer, cancel;
    const timeout = new Promise(resolve => {
        cancel = () => { clearTimeout(timer); resolve(null); };
        timer = setTimeout(cancel, ms);
        view.waits.add(cancel);
    });
    return Promise.race([promise, timeout]).finally(() => { clearTimeout(timer); view.waits.delete(cancel); });
}

// `reason`: an earlier page still open in this browser refuses a record without it.
const unsent = (draft = '') => ({ v: 1, draft, reason: '', attempt: null });

function validRecord(value, quiz) {
    if (!value || value.v !== 1 || typeof value.draft !== 'string') return false;
    if (!value.attempt) return true;
    const body = value.attempt;
    return typeof body.request_id === 'string' && body.request_id.length > 0
        && body.decision_id === `quiz:${quiz.taskId}:${quiz.quizId}`
        && (!Object.hasOwn(body, 'option_index') || (Number.isInteger(body.option_index) && body.option_index >= 0
            && body.option_index < quiz.options.length))
        && !Object.hasOwn(body, 'action')
        && (!Object.hasOwn(body, 'comment') || typeof body.comment === 'string');
}

export function createQuizSubmission({ apiFetch, readQuestion, accept, canUse, onDomWrite, showToast = () => {},
    paintHead = () => false, storage = () => globalThis.localStorage, waitMs = WAIT_MS, confirm: confirmLook = () => null,
    foreignProfile = () => false }) {
    const views = new Map(), page = globalThis.window || {}, unsaved = UNSAVED.get(page) || new Map();
    UNSAVED.set(page, unsaved);
    let disposed = false;
    const alive = view => !disposed && views.get(view.card) === view;
    // A failed read can hide a different window's send. A malformed copy, in contrast, holds no usable answer.
    function load(quiz) {
        const empty = unsent();
        let raw;
        try { const store = storage(); raw = store?.getItem(attemptKey(quiz)) || store?.getItem(keyOf(quiz)); }
        catch { return { record: empty, storageFailed: true, unread: true }; }
        if (!raw) return { record: empty, storageFailed: false };
        try {
            const record = JSON.parse(raw);
            if (!validRecord(record, quiz)) throw new Error('Invalid local quiz reply');
            return { record, storageFailed: false, saved: record.attempt?.request_id };
        } catch { return { record: empty, storageFailed: true }; }
    }
    function saveAttempt(view, unread) {
        if (unread) { view.storageFailed = true; save(view); } else save(view, 'attempt');
    }
    // Takes what storage holds or another card of this window says. Another answer, or another send of this one, is news:
    // it ends whatever ran here about the earlier send, a waiting Retry (resend) or a check. A send this view has already
    // gone past is not: storage still shows it when the later one could not be saved, and a card mounted since read it there.
    function adopt(view, stored) {
        const { attempt, dispatch } = stored.record;
        const answer = JSON.stringify(view.record.attempt) !== JSON.stringify(attempt);
        const send = Boolean(attempt) && view.record.dispatch?.id !== dispatch?.id;
        if (!answer && send && view.past.has(dispatch?.id)) return 'past';
        const news = answer || send;
        if (news) { dropResend(view); view.observation += 1; view.past.add(view.record.dispatch?.id); }
        Object.assign(view, stored);
        if (!stored.storageFailed) unsaved.delete(keyOf(view.quiz));  // storage holds what this card now shows
        if (news || (attempt && !view.phase)) { view.note = ''; view.phase = attempt ? 'unknown' : ''; }
        const field = view.record.attempt ? null : view.card.querySelector('.chat-quiz-comment');
        if (field) field.value = view.record.draft;
        view.sizing?.sync();
        return news ? 'news' : 'same';
    }
    // Storage as it is now. What another window did is there before its event gets here, so a card also looks right before
    // it sends its answer or gives it up. An empty or draft-only read cannot retire a press whose own write failed: only a
    // stored attempt, canonical settlement or an explicit Forget does. But had storage held that answer (`saved`), another
    // window has ended it since: the words stay, and a waiting Retry, whose question may have been read before that, ends.
    // A failed read says nothing ('unread'): what stands there may be another window's send, so it is neither written over
    // nor removed.
    function reread(view) {
        const stored = load(view.quiz);
        if (stored.storageFailed) return 'unread';
        if (!view.storageFailed || stored.record.attempt) return adopt(view, stored);
        const ended = Boolean(view.resend) && view.saved === view.record.attempt?.request_id;
        view.saved = '';
        if (ended) { dropResend(view); view.phase = 'unknown'; view.note = ''; }
        return ended ? 'news' : 'same';
    }
    // Draft edits have their own key: typing before a queued storage event cannot
    // overwrite immutable submitted words. Phase publication never writes storage.
    function save(view, operation = 'phase') {
        if (operation !== 'phase') try {
            const store = storage();
            if (!store) throw new Error('Local storage unavailable');
            if (operation === 'attempt') { store.setItem(attemptKey(view.quiz), JSON.stringify(view.record)); view.saved = view.record.attempt.request_id; }
            if (operation === 'settled' || operation === 'forget') {
                store.removeItem(attemptKey(view.quiz)); store.removeItem(keyOf(view.quiz));
            } else if (operation === 'draft' || operation === 'refused') {
                // The caller has just read that only this press stands there; a press that storage never took left nothing
                // to remove. It goes first: if the draft then does not fit, no later read brings the answer back.
                if (operation === 'refused' && !view.storageFailed) store.removeItem(attemptKey(view.quiz));
                const draft = { ...view.record, attempt: null };
                if (!draft.draft) store.removeItem(keyOf(view.quiz));
                else store.setItem(keyOf(view.quiz), JSON.stringify(draft));
            }
            view.storageFailed = false;
        } catch { view.storageFailed = true; }
        const { record, storageFailed, saved, past } = view, key = keyOf(view.quiz);
        if (storageFailed && (record.attempt || record.draft)) unsaved.set(key, { record, storageFailed, saved, past });
        else unsaved.delete(key);
        const publication = JSON.stringify([view.record, view.phase]);
        const changed = view.lastPublished !== publication;
        view.lastPublished = publication;
        if (changed && typeof CustomEvent !== 'undefined') globalThis.window?.dispatchEvent?.(new CustomEvent('ouro:quiz-reply',
            { detail: { key, record, sender: view, phase: view.phase, storageFailed, saved, draft: operation === 'draft' } }));
    }
    // Retain the stable codes so existing quiz translations and pins still apply.
    const recoveryLabels = { check: ['Check status', 'quiz.check_status'], retry: ['Retry same answer', 'quiz.retry_same'],
        cancel: ['Cancel retry', 'quiz.cancel_retry'], forget: ['Forget unconfirmed local answer', 'quiz.forget_unconfirmed'] };
    const sayLabel = (name) => { const [english, code] = recoveryLabels[name]; return tx(english, code); };
    function paintWords(view, held, sending) {
        let changed = false;
        const say = (node, text) => {
            if (!node || node.textContent === text) return;
            node.textContent = text;
            changed = true;
        };
        if (held) say(view.card.querySelector('.chat-quiz-status-text'), tx(sending ? 'Sending…' : 'Not confirmed', sending ? 'quiz.sending' : 'quiz.unconfirmed'));
        say(view.announcement, sending ? tx('Your choice is being sent. Waiting for confirmation.', 'quiz.sending_note') : '');
        say(view.line, held ? (sending ? ''
            : view.resend?.slow ? tx('Still checking the question. Stay here, and the same answer is sent if the question can still be answered. Retry same answer starts the check again.', 'quiz.resend_slow_note')
            : view.resend ? tx('Checking that the question can still be answered, then sending the same answer…', 'quiz.resend_note')
            : view.phase === 'checking' ? tx('Checking the recorded question…', 'quiz.checking_note')
            : view.note ? tx(view.note, view.noteCode)
                : tx('Confirmation unavailable. Your original answer is kept; nothing is resent automatically.', 'quiz.unconfirmed_note')) : tx(view.note, view.noteCode));
        say(view.warning, view.storageFailed && !terminal(view.card.dataset.state)
            ? tx('Local saving is unavailable. Keep this window open or copy your words before closing.', 'quiz.local_unavailable') : '');
        return changed;
    }
    function paint(view) {
        if (!alive(view)) return;
        onDomWrite(() => {
            const { card, record } = view;
            const attempt = record.attempt;
            const held = Boolean(attempt) && !terminal(card.dataset.state);
            const sending = held && view.phase === 'sending';
            card.dataset.submission = held ? view.phase : '';
            paintHead(card);  // the head's mark follows the answer in flight
            // Scope busy to the form: the live announcement must remain readable while that form waits.
            card.querySelector('.chat-quiz-comment-box')?.setAttribute('aria-busy',
                sending || (held && view.phase === 'checking') ? 'true' : 'false');
            const field = card.querySelector('.chat-quiz-comment');
            if (field) {
                field.readOnly = held;
                if (held && field.value !== record.draft) { field.value = record.draft; view.sizing?.sync(); }
            }
            const send = card.querySelector('.chat-quiz-send');
            if (send && field) send.disabled = !ANSWERABLE_QUIZ_STATES.includes(card.dataset.state) || !String(field.value || '').trim();
            const close = card.querySelector('.chat-quiz-close');
            if (close) close.disabled = held || !ANSWERABLE_QUIZ_STATES.includes(card.dataset.state) || Boolean(String(field?.value || '').trim());
            // The recorded choice stays inert (chat_decision.setCardState keeps it focusable for a Reply's landing).
            for (const selector of ['.chat-quiz-option', '.chat-quiz-send', '.chat-quiz-close', '.chat-quiz-dismiss'])
                card.querySelectorAll(selector).forEach(button => button.setAttribute('aria-disabled',
                    held || button.classList.contains('chosen') ? 'true' : 'false'));
            card.querySelectorAll('.chat-quiz-option').forEach((button, index) =>
                { const chosen = held && attempt.option_index === index;
                    if (button.classList.contains('pending-choice') !== chosen) button.classList.toggle('pending-choice', chosen); });
            paintWords(view, held, sending);
            const waiting = held && Boolean(view.resend);  // a waiting Retry keeps the row: Cancel stands in Check's place
            view.check.hidden = !held || view.phase !== 'unknown';
            view.cancel.hidden = !waiting;
            view.retry.hidden = view.forget.hidden = view.check.hidden && !waiting;
            view.check.disabled = !canUse(card) || ['sending', 'checking'].includes(view.phase);
            view.retry.disabled = waiting && view.resend.slow ? !canUse(card) : view.check.disabled;
            view.feedback.hidden = !view.line.textContent && !view.warning.textContent && view.check.hidden;
            return true;
        });
    }
    function settle(view, frame) {
        if (!terminal(frame?.state)) return false;
        view.record = unsent();
        view.phase = ''; view.note = '';
        save(view, 'settled');
        accept(view.card, frame);
        return true;
    }
    async function reconcile(view) {
        if (!alive(view) || !canUse(view.card)) return null;
        const attempt = JSON.stringify(view.record.attempt), observation = view.observation;
        view.phase = 'checking'; paint(view);
        const reading = Promise.resolve().then(() => readQuestion(view.quiz)).then(frame => {
            if (!alive(view)) return null;
            if (settle(view, frame)) return frame;
            return frame;
        }).catch(() => null);
        const frame = await bounded(reading, waitMs, view);
        if (!alive(view) || !view.record.attempt || JSON.stringify(view.record.attempt) !== attempt
            || view.observation !== observation) return frame;
        view.phase = 'unknown';
        [view.note, view.noteCode] = frame && ANSWERABLE_QUIZ_STATES.includes(frame.state)
            ? ['The question is still unanswered. You can explicitly retry the same answer.', 'quiz.still_open']
            : ['Question status could not be confirmed. Your original answer is kept.', 'quiz.read_unavailable'];
        paint(view);
        return frame;
    }
    // Retry, the one press that sends a saved answer again: it waits in view for its own read of the question and room,
    // however slow. An answerable question then takes the same bytes at once and a settled one settles the card. Past the
    // bound the check can be started again. Cancel, Forget, a look away or back, a newer answer or send (`adopt`), the
    // answer's end in another window (`reread`), a late refusal of the only send, a lost card, room or socket ends it, and
    // nothing sends it later.
    async function resend(view) {
        if (!alive(view) || !canUse(view.card)) return;
        dropResend(view);
        const press = view.resend = { controller: new AbortController(), slow: false };
        view.observation += 1; view.phase = 'checking'; paint(view);
        const reading = Promise.resolve().then(() => readQuestion(view.quiz, press.controller.signal)).catch(() => null);
        if (!await bounded(reading.then(() => true), waitMs, view) && view.resend === press) { press.slow = true; paint(view); }
        const frame = await reading;
        if (!alive(view) || settle(view, frame) || view.resend !== press) return;
        if (ANSWERABLE_QUIZ_STATES.includes(frame?.state) && canUse(view.card)) await dispatch(view); else notResent(view);
    }
    function dropResend(view) { view.resend?.controller.abort(); view.resend = null; }
    const notResentNotes = {
        unconfirmed: ['Not sent again: question status could not be confirmed. Your original answer is kept.', 'quiz.not_resent'],
        away: ['Not sent again: you switched away before the question was confirmed. Your original answer is kept.', 'quiz.not_resent_away'],
        cancelled: ['Retry cancelled. Your original answer is kept.', 'quiz.retry_cancelled'] };
    function notResent(view, why = 'unconfirmed') {
        dropResend(view); view.phase = 'unknown'; [view.note, view.noteCode] = notResentNotes[why]; paint(view);
    }
    // A hide, show, blur, focus or cover ends a waiting Retry at once, as a `broken` room or socket does; a first press outlives them.
    function look(broken) { for (const view of views.values()) if (view.resend) notResent(view, broken ? 'unconfirmed' : 'away'); }
    function confirmation(view, body, response) {
        if (!body || !terminal(body.state)) return false;
        if (body.state === 'answered') {
            const index = Number.isInteger(body.answered_index) ? body.answered_index : null;
            if ((index !== null && (index < 0 || index >= view.quiz.options.length))
                || (index === null && !(typeof body.comment === 'string' && body.comment.trim())
                    && !hasAnswerFiles(body.attachments))) return false;
            // 503 explicitly describes a durable answer with owed delivery; 409 names
            // the winner. A success response without ok:true is not confirmation.
            if (!(response?.ok && body.ok === true) && response?.status !== 409
                && !(response?.status === 503 && body.question_delivery?.state === 'owed')) return false;
        } else if (!(response?.status === 409 || (response?.ok && body.ok === true))) return false;
        const settled = settle(view, body);
        if (settled && response?.status === 409) showToast(body.state === 'answered' ? 'Already answered.' : 'This question is no longer open.', 'error');
        if (settled && body.answered_after_terminal === true) showToast(body.forwarded === true
            ? 'Answer recorded. The task had finished, so it was delivered to its chat as your message.'
            : body.question_delivery?.state === 'owed' ? 'Answer recorded; delivery to the chat is pending.'
                : 'Answer recorded. The task had finished; nothing is waiting on it.', 'info');
        return settled;
    }
    // A new press its look has not confirmed (`confirm`, chat_decision `confirmLook`) shows as sending while its question
    // is read: answered or closed elsewhere, the card settles so and nothing is sent. A read that failed, stalled or
    // outlived its room or socket sends nothing; the words return to the editable draft, unless another window has sent them
    // or, the saved copy unreadable, may have.
    // A late result can confirm a new press.
    async function checkFirst(view, check) {
        const pressed = JSON.stringify(view.record);
        view.phase = 'sending'; view.note = ''; paint(view);
        const frame = await check;
        if (!alive(view)) return false;
        const state = terminal(view.card.dataset.state) ? view.card.dataset.state : settle(view, frame) && frame.state;
        if (state) showToast(state === 'answered' ? 'Already answered.' : 'This question is no longer open.', 'error');
        if (state || JSON.stringify(view.record) !== pressed) return false;  // replaced, forgotten or sent elsewhere
        if (ANSWERABLE_QUIZ_STATES.includes(frame?.state) && canUse(view.card)) return true;
        const copy = reread(view), kept = copy === 'unread' && !view.storageFailed;  // saved, so another window may have sent it
        if (kept) view.phase = 'unknown';
        if (kept || copy === 'news') { paint(view); void reconcile(view); return false; }
        view.record = { ...view.record, attempt: null }; view.phase = '';
        [view.note, view.noteCode] = ['Not sent: the question could not be checked. Your words are kept; try again.', 'quiz.unchecked'];
        save(view, 'refused'); accept(view.card, null); paint(view);
        return false;
    }
    async function dispatch(view, first = false, check = null) {
        if (!alive(view) || !canUse(view.card) || !view.record.attempt) return;
        if (check && !await checkFirst(view, check)) return;
        const copy = reread(view);
        if (copy === 'news') { paint(view); void reconcile(view); return; }
        dropResend(view);
        // Persist before I/O: a refusal proves only this physical send. Only the press
        // itself (`first`) can be the sole one; a Retry, even after reload, follows a send
        // of unknown outcome, whether or not its facts could be saved. Over a copy it could not
        // read, this send is not written: it stays unsaved here, so no refusal retires it.
        const dispatch = { id: nonce() };
        view.past.add(view.record.dispatch?.id); view.sent = dispatch.id;
        view.record = { ...view.record, dispatch };
        view.observation += 1;
        view.phase = 'sending'; view.note = '';
        saveAttempt(view, copy === 'unread');
        paint(view);
        const attempt = view.record.attempt;
        const body = JSON.stringify(attempt);
        const ownsAttempt = () => JSON.stringify(view.record.attempt) === body;
        const controller = new AbortController(); view.controllers.add(controller);
        const sending = (async () => {
            const response = await apiFetch('/api/decisions', {
                method: 'POST', headers: { 'Content-Type': 'application/json' }, body, signal: controller.signal,
            });
            let reply = null;
            try { reply = await response?.json?.(); } catch { /* unknown body, never a refusal */ }
            if (!alive(view) || terminal(view.card.dataset.state)) return true;
            if (confirmation(view, reply, response)) return true;
            // Only definite validation/auth refusals permit a changed new attempt.
            // 409 without lifecycle and every 5xx may have followed a saved answer.
            if ([400, 401, 403, 404, 422].includes(response?.status) && ownsAttempt()) {
                if (!first || view.storageFailed || view.record.dispatch?.id !== dispatch.id) return false;
                const current = load(view.quiz);
                if (current.storageFailed) { view.storageFailed = true; paint(view); return false; }
                if (adopt(view, current) !== 'same') { paint(view); return false; }  // storage holds more than this send
                dropResend(view); view.record = { ...view.record, attempt: null }; view.phase = '';
                [view.note, view.noteCode] = ['Answer not accepted. Your draft is kept; check the question before trying again.', 'quiz.refused'];
                save(view, 'refused'); accept(view.card, null); paint(view);
                showToast(fmt('Could not record the answer ({status}).', { status: response.status }), 'error', { translate: false }); return true;
            }
            return false;
        })().catch(() => false).finally(() => view.controllers.delete(controller));
        const confirmed = await bounded(sending, waitMs, view);
        if (!alive(view) || !ownsAttempt() || terminal(view.card.dataset.state)
            || view.record.dispatch?.id !== dispatch.id) return;
        if (!confirmed) {
            view.phase = 'unknown'; save(view); paint(view);
            showToast('Answer not confirmed. Your original answer is kept.', 'info');
            await reconcile(view);
        }
    }
    function attach(card, quiz) {
        if (views.has(card)) return;
        const copy = foreignProfile() ? null : unsaved.get(keyOf(quiz));
        const view = { card, quiz, ...load(quiz), ...copy, phase: 'unknown', observation: 0, note: '', resend: null, sent: '', past: new Set(copy?.past), waits: new Set(), controllers: new Set() };
        if (copy) reread(view);  // what storage took or lost while no card stood here
        const announcement = document.createElement('span');
        announcement.className = 'chat-quiz-sending-announcement'; announcement.setAttribute('role', 'status');
        const feedback = document.createElement('div'); feedback.className = 'chat-quiz-feedback';
        const line = document.createElement('div'); line.className = 'chat-quiz-submission-note'; line.setAttribute('role', 'status');
        const warning = document.createElement('div'); warning.className = 'chat-quiz-storage-note';
        const check = document.createElement('button'); check.type = 'button'; check.className = 'chat-quiz-check btn btn-sm btn-default';
        const cancel = document.createElement('button'); cancel.type = 'button'; cancel.className = 'chat-quiz-cancel btn btn-sm btn-default';
        const retry = document.createElement('button'); retry.type = 'button'; retry.className = 'chat-quiz-retry btn btn-sm btn-default';
        // Forget deletes only the local copy: a quiet control at the row's start, the two server actions at its end.
        const forget = document.createElement('button'); forget.type = 'button'; forget.className = 'chat-quiz-forget btn btn-sm btn-ghost';
        Object.assign(view, { announcement, feedback, line, warning, check, cancel, retry, forget });
        for (const name of Object.keys(recoveryLabels)) view[name].textContent = sayLabel(name);
        views.set(card, view); feedback.append(line, warning, forget, check, cancel, retry);
        (card.querySelector('.chat-quiz-head') || card).append(announcement);
        // The notes and recovery speak of the answer, so they follow it rather than the card's foot.
        const box = card.querySelector('.chat-quiz-comment-box');
        if (box) box.after(feedback); else card.append(feedback);
        // The answer is a message field: it grows with its words to one cap, then scrolls (DESIGN §3).
        const answer = card.querySelector('.chat-quiz-comment');
        view.sizing = answer ? attachChatInputSizing(answer) : null;
        const edited = () => {
            view.sizing?.sync();
            const stored = load(quiz);
            if (stored.record.attempt) {
                const news = adopt(view, stored) === 'news'; paint(view);
                if (news) void reconcile(view);
                return;
            }
            if (view.record.attempt) { paint(view); return; }
            view.record = unsent(card.querySelector('.chat-quiz-comment')?.value || '');
            // Emptying the unsent words also releases a refusal about them; a frozen attempt never gets here.
            if (!view.record.draft) view.note = '';
            save(view, 'draft'); paint(view);
        };
        card.querySelector('.chat-quiz-comment')?.addEventListener('input', edited);
        check.addEventListener('click', () => { if (!check.disabled) void reconcile(view); });
        retry.addEventListener('click', () => { if (!retry.disabled) void resend(view); });
        cancel.addEventListener('click', () => { if (view.resend) notResent(view, 'cancelled'); });
        forget.addEventListener('click', async () => {
            if (forget.hidden || !view.record.attempt) return;
            if (view.resend) notResent(view, 'cancelled');
            const attempt = JSON.stringify(view.record.attempt);
            const confirmed = await openConfirmDialog({ title: tx('Forget this local answer?', 'quiz.forget_title'),
                body: tx('This deletes only the local unconfirmed copy. It does not cancel or retract an answer the server may already have saved. A later confirmation can still show that answer.', 'quiz.forget_warning'),
                confirmLabel: tx('Forget local copy', 'quiz.forget_confirm') });
            if (confirmed !== true || !alive(view) || JSON.stringify(view.record.attempt) !== attempt) return;
            // Storage events are queued: another window may already have replaced
            // the selected answer while this dialog was open. Never delete it.
            const current = load(quiz);
            // If the copy was saved, keep it until readable. Otherwise Forget clears this window's cards only.
            if (current.storageFailed && view.saved === view.record.attempt.request_id) { view.storageFailed = true; paint(view); return; }
            if (JSON.stringify(current.record.attempt) !== attempt) {
                adopt(view, current); save(view); accept(card, null); paint(view);
                return;
            }
            view.record = unsent(); view.phase = ''; view.note = '';
            const field = card.querySelector('.chat-quiz-comment');
            if (field) field.value = '';
            view.sizing?.sync();
            save(view, 'forget'); accept(card, null); paint(view);
        });
        const field = card.querySelector('.chat-quiz-comment');
        if (field) field.value = view.record.draft;
        view.sizing?.sync();
        if (terminal(card.dataset.state)) settled(card);
        else { paint(view); if (view.record.attempt) void reconcile(view); }
    }
    function settled(card) {
        const view = views.get(card);
        if (!view) return;
        if (terminal(card.dataset.state)) {
            dropResend(view);
            view.record = unsent(); view.phase = ''; view.note = ''; save(view, 'settled');
            // A settled card has dropped its answer field; its sizing observers go with it.
            view.sizing?.dispose(); view.sizing = null;
        }
        paint(view);
    }
    function submit(card, quiz, index, text) {
        const view = views.get(card);
        if (!view || !canUse(card) || card.dataset.pending === '1' || view.record.attempt || !ANSWERABLE_QUIZ_STATES.includes(card.dataset.state)) return;
        const stored = load(quiz);
        if (stored.record.attempt) { adopt(view, stored); paint(view); void reconcile(view); return; }
        // Read-only fields retain verbatim bytes. A new deliberate submission gets
        // a new ID; the recovery button alone can reuse this frozen body.
        view.record = { ...view.record,
            dispatch: null,
            draft: card.querySelector('.chat-quiz-comment')?.value || '',
            attempt: { request_id: nonce(),
                decision_id: `quiz:${quiz.taskId}:${quiz.quizId}`,
                ...(Number.isInteger(index) ? { option_index: index } : {}),
                ...(text ? { comment: text } : {}) } };
        view.phase = 'unknown'; saveAttempt(view, stored.unread);  // the other cards can repeat it even before its send
        void dispatch(view, true, confirmLook(card)); // synchronous pending paint precedes the first await/network call
    }
    function localChange(event) {
        for (const view of views.values()) {
            const hadAttempt = Boolean(view.record.attempt);
            if (event.type === LOCAL_EVENT) {
                const { sender, key, record, phase, storageFailed = false, saved, draft } = event.detail || {};
                if (sender === view || key !== keyOf(view.quiz) || (draft && hadAttempt)  // typed where the unsaved answer is unknown
                    || adopt(view, { record, storageFailed, saved }) === 'past') continue;
                if (!view.resend) view.phase = phase;
            } else {
                if (![keyOf(view.quiz), attemptKey(view.quiz)].includes(event.key)) continue;
                reread(view);
            }
            // After another window's send, a second Forget is news here too.
            view.lastPublished = JSON.stringify([view.record, view.phase]);
            paint(view);
            if ((hadAttempt && !view.record.attempt) || (event.type === 'storage' && view.record.attempt && view.phase === 'unknown')) void reconcile(view);
        }
    }
    // A card leaves with its waits, a waiting Retry among them; its words stay in storage or with the window (`unsaved`).
    function release(card) {
        const view = views.get(card);
        if (!view) return;
        views.delete(card);
        // Its own send loses its reader and turns unknown for every copy; of another card's send its leaving says nothing.
        if (view.record.attempt && !terminal(card.dataset.state) && view.phase === 'sending' && view.record.dispatch?.id === view.sent) {
            view.phase = 'unknown'; save(view);
        }
        view.waits.forEach(cancel => cancel()); view.controllers.forEach(controller => controller.abort()); dropResend(view);
        view.sizing?.dispose(); view.sizing = null;
    }
    globalThis.window?.addEventListener?.(LOCAL_EVENT, localChange);
    globalThis.window?.addEventListener?.('storage', localChange);
    // Another interface language: each mounted form says its host words again; a field's words, focus and
    // the recorded attempt stay as they are, and a resay reports no missing entry.
    const resay = () => onDomWrite(() => withPassiveLookups(() => {
        let changed = false;
        for (const view of views.values()) {
            if (!alive(view)) continue;
            const held = Boolean(view.record.attempt) && !terminal(view.card.dataset.state);
            changed = paintWords(view, held, held && view.phase === 'sending') || changed;
            for (const name of Object.keys(recoveryLabels)) {
                const text = sayLabel(name);
                if (view[name].textContent !== text) { view[name].textContent = text; changed = true; }
            }
        }
        return changed;
    }));
    globalThis.window?.addEventListener?.('ouro:language-changed', resay);
    return { attach, submit, settled, paint: card => { const view = views.get(card); if (view) paint(view); },
        look, release,
        destroy() {
            disposed = true; [...views.keys()].forEach(release);
            globalThis.window?.removeEventListener?.(LOCAL_EVENT, localChange);
            globalThis.window?.removeEventListener?.('storage', localChange);
            globalThis.window?.removeEventListener?.('ouro:language-changed', resay);
        } };
}
