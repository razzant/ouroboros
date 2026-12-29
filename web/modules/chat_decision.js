// Typed quiz and routing picker (#198): one family, POST /api/decisions contract.
// Optional questions let work continue under an assumption; required questions
// wait. Both become records after settlement; confirmed routing becomes an ack.
import { createQuizSubmission } from './quiz_submission.js';
import { MAX_QUIZ_OPTIONS } from './api_types.js';
import { renderRoutingAnnotation, routingOptionLabel } from './routing_receipt.js';
import { paintAttachmentOutcome } from './chat_attachment_receipts.js';
import { nameProjectReference, projectReference } from './project_reference.js';
import { ANSWERABLE_QUIZ_STATES, SETTLED_QUIZ_STATES, QUIZ_LIFECYCLE, questionMark, paintStatusText, questionStatusIsLocal, waitFacts, WAIT_FIELDS,
    normalizeQuiz, appendRecommendedBadge, renderOwnerAnswer, questionDeliveryPending, unknownDeliveryRemovable,
    dismissQuestionWords, questionChipWords, questionDetailsUnavailableWords, routingStatusWords, unreadQuestionWords,
    appendQuestionReplyControls, paintChosenAnswer, mountQuizStake, quizOptionWords } from './question_presentation.js';
import { fmt, tr, tx } from './i18n.js';
import { syncQuestionMaterials } from './result_files.js';
import { memberDeadlineExpired, memberPaused } from './work_status.js';
import { createSecretRequestForms, mergeSecretOutcome } from './secret_hitl.js';
import { createStatusMark, paintStatusMark } from './status_mark.js';
import { feedScale, readBand } from './project_read_state.js';
import { bindScrollFade } from './scroll_fade.js';
import { afterMotion } from './motion.js';
import { isRoutingAck, routedAt, routingAckBubble } from './chat_history_replay.js';
import { reconcilePortalNotes } from './work_portal.js';
import { apiClient } from './api_client.js';
import { nextRevisionOrder } from './chat_timeline_order.js';
import { onceUncovered, takesTyping } from './selection_lifecycle.js';

// A question head's mark: its lifecycle's dot (question_presentation.questionMark), neutral while an answer is in
// flight (Sending…, checking it, Not confirmed: the owner has moved). The one painter of it, whoever changed the card.
const HEAD_ROWS = new WeakMap();
function paintQuestionHead(card, row = HEAD_ROWS.get(card)) {
    if (!card) return false;
    if (row) HEAD_ROWS.set(card, row);
    return paintStatusMark(card.querySelector('.chat-quiz-mark'),
        questionStatusIsLocal(card) ? { shape: 'dot', hue: 'neutral' } : questionMark(row || {}));
}

// What one observation of a question carries: its identity (its own Project included: '' for Main's own and a
// private Presence question, so the head follows the pill's rule), lifecycle, recorded answer (and the answer row's
// address, which only history names: a narrower live frame keeps it) and wait facts.
const LIFECYCLE_FIELDS = ['task_id', 'quiz_id', 'project_id', 'state', 'answered_index', 'comment', 'attachments', 'answer_row_address', 'closed_reason', 'closed_at', 'closed_actor', 'closed_request_id', 'question_delivery',
    'secret_outcome', 'secret_save', ...WAIT_FIELDS];
const lifecycleOf = (row) => Object.fromEntries(LIFECYCLE_FIELDS.filter((field) => Object.hasOwn(row, field))
    .map((field) => [field, row[field]]));
// How many questions one chat instance remembers; least recently touched first.
const OBSERVATION_LIMIT = 2000;
// The signature line after a bounded wait closed says the same thing the host notice
// does (DESIGN "Quiz card"): the default path the task took, and that silence was not
// read as consent. The card stays answerable either way.
const waitEndedText = (assumption) => (assumption
    ? fmt('The wait ended; the task continued under its assumption ({assumption}) — you can still answer.', { assumption })
    : tr('quiz.wait_ended_no_answer', 'The wait ended without an answer; the task continued and did not take silence as consent — you can still answer.'));

// Its head's dot, the question's family: the owner's move while it waits for a destination, ok once routed, the head's
// disabled ink once superseded, neutral while the chosen route is sent.
const ROUTING_MARK_HUES = { open: 'owner', answered: 'ok', superseded: 'ink' };
const ROUTING_TOP_OPTIONS = 8;
const CONFIRM_MS = 15000;  // bound the press, not its read
const QUESTION_READ = Symbol('question read source');  // local provenance, including when an addressed read mounts a card
const nowSource = () => ({ at: Date.now(), order: nextRevisionOrder() });
const readSource = (at, order) => at === Infinity && order === undefined ? nowSource() : { at: at ?? -Infinity, order };
// HTTP dispatch and live receipt share one page clock. Only callers without an order compare wall time.
const beforeSource = (a, b) => a.order !== undefined && b.order !== undefined ? a.order < b.order : a.at < b.at;
const settledQuizState = state => SETTLED_QUIZ_STATES.includes(state);

function waitForCheck(read) {
    let timer;
    return Promise.race([read.catch(() => null), new Promise(done => { timer = setTimeout(() => done(null), CONFIRM_MS); })])
        .finally(() => clearTimeout(timer));
}

export function createChatDecision({
    apiFetch,
    feed = null,
    frameNode,
    renderMaterial = null,
    releaseMaterials = () => {},
    mountMarkdown,
    enhanceMarkdown,
    showToast,
    fetchDetail = null,
    foreignProfile = () => false,
    onDomWrite = (mutate) => mutate(),
    // The room's reading owner (chat_reading_position.js): its rest and what of the feed shows.
    reading = () => null,
    isMain = false,
    chatId = 1,
    projectId = '',
    insertMessageNode = null,
    // Main's own node retirement (viewport-stable; media, decision views and markdown released).
    removeMessageNode = null,
    focusAfterRemoval = null,
    // Main's waiting navigator recounts what is on screen when a question copy comes or goes.
    onQuestionsChanged = () => {},
    // The room's Reply control for a row built outside its text bubbles (chat_reply.js `stamp`).
    stampReply = null,
}) {
    const observations = new Map();
    const quizViews = new Map();
    const mirrors = new Map();
    const detailReads = new Map();
    const cardBubbles = new WeakMap();  // a question card -> the bubble its frame put it in
    const roomRoot = feed?.closest?.('.page, .chat-instance-panel');  // what covers the room says so there (room_retire.js `cover`)
    const questionKey = (taskId, quizId) => JSON.stringify([String(taskId || ''), String(quizId || '')]);
    // A form whose state no current read answers for takes no new answer: Main's while its socket is down, or a card its
    // close marked stale, until its owner's record does.
    const held = card => foreignProfile() || isMain && !connected || card.dataset.authorityStale === '1';
    // Native cards keep their look time; mirrors use source order for both grants and withdrawals.
    const trustedAt = new WeakMap();
    const checking = new WeakMap();
    const trust = (card, at) => { if (card && Number.isFinite(at) && !(trustedAt.get(card) >= at)) trustedAt.set(card, at); };
    let disposed = false;
    let recipientState = () => ({ paused: false, expired: false });  // the instance's works (syncWorks): per-member pause/expiry
    let questionNavigation = 0;
    let connected = true, epoch = 0, breaks = 0;  // the socket's state and how many closes voided reads (revalidateMirror)
    let lookSource = { at: -Infinity, order: 0 }, questionIndex;
    // The memory is bounded: the question touched least recently goes first. Once one has gone,
    // a question absent from it is no longer proven new to this tab (buildQuestionPointer).
    let forgotten = false;
    // One lifecycle observation per question, merged from every source (history rows,
    // the live quiz_state frame, a detail read). Lifecycle only moves forward: a settled
    // state never reopens, an answer is never downgraded to expiry, an unknown row
    // keeps what is known. Wait facts have one extra rule: once a LIVE frame closed the
    // wait, a snapshot that still says "waiting" (an older history row, a detail read
    // begun before the frame) cannot reopen it — the live half is the newer fact.
    // `requestedAt` (a full read of the question's own record: when that read was asked for) orders it against live facts.
    function observe(frame, live = false, requestedAt = undefined) {
        frame = { ...frame, state: frame.state || frame.quiz_state };
        delete frame.quiz_state;
        const key = questionKey(frame.task_id, frame.quiz_id);
        const previous = observations.get(key);
        if (!frame.task_id || !frame.quiz_id) return frame;
        if (!QUIZ_LIFECYCLE.includes(frame.state)) return { ...frame, ...previous };
        if (previous && previous.state !== 'open' && frame.state === 'open') return { ...frame, ...previous };
        if (frame.state === 'expired_terminal' && ['answered', 'closed', 'superseded'].includes(previous?.state))
            return { ...frame, ...previous };
        // A full read of the question's own record (a history row or its replay, Main's history pointer, a canonical
        // detail read) states its delivery as of its `requestedAt`, by the fact or by its absence. A delivery a live frame
        // stated at or after that moment is the newer fact: the late read's own, written or missing, never replaces it.
        // One stated before the read began is older, and the read replaces it like any other (the census's barrier:
        // requestedAt against a live observation); a missing fact then drops an owed one, and what remains is unknown,
        // never delivered — the answer row's address proves the answer was recorded, not that the task received it.
        // Partial frames — the census, a live pointer, a live question or lifecycle frame — name no requestedAt: what
        // they lack changes nothing.
        const liveSince = requestedAt !== undefined && previous?.live_delivery_at >= requestedAt;
        if (liveSince && Object.hasOwn(previous, 'question_delivery')) frame.question_delivery = previous.question_delivery;
        else if (liveSince) delete frame.question_delivery;
        const next = { ...previous };
        for (const field of LIFECYCLE_FIELDS) {
            if (!Object.hasOwn(frame, field)) continue;
            if (field !== 'secret_outcome') next[field] = frame[field];
            else {  // a recorded allow only moves forward, with its own reader snapshot (secret_hitl)
                const outcome = mergeSecretOutcome(previous?.secret_outcome, frame.secret_outcome);
                if (outcome) next.secret_outcome = outcome;
            }
        }
        if (!live && previous?.live_wait && frame.state === 'open')
            for (const field of WAIT_FIELDS) {
                if (Object.hasOwn(previous, field)) next[field] = previous[field]; else delete next[field];
            }
        if ((previous?.question_delivery?.state === 'delivered' || previous?.question_delivery?.dismissed === true)
            && next.question_delivery?.kind === previous.question_delivery.kind
            && next.question_delivery?.state !== 'delivered') next.question_delivery = previous.question_delivery;
        if (live && Object.hasOwn(frame, 'question_delivery')) next.live_delivery_at = Date.now();
        if (requestedAt !== undefined && !liveSince && !Object.hasOwn(frame, 'question_delivery')
            && next.question_delivery?.state === 'owed') delete next.question_delivery;
        if (live && WAIT_FIELDS.some((field) => Object.hasOwn(frame, field))) next.live_wait = true;
        observations.delete(key);
        observations.set(key, next);
        if (observations.size > OBSERVATION_LIMIT) {
            observations.delete(observations.keys().next().value);
            forgotten = true;
        }
        return { ...frame, ...next };
    }

    // What this tab has seen of a question's lifecycle: Main's waiting pill drops one that settled
    // here at once instead of waiting for the next census.
    function observedQuestion(taskId, quizId) {
        const known = observations.get(questionKey(taskId, quizId));
        return known ? { state: known.state, question_delivery: known.question_delivery } : null;
    }

    // The detail projects the shared room resolver for this exact quiz. Stored task context
    // and publication/reply addresses do not prove where its question is displayed now. A private
    // Main question also shows in the Project its work lives in (`also_project_ids`).
    const questionInRoom = (room, projectId) => room?.state === 'known' && Number.isInteger(room.chat_id)
        && (projectId ? room.project_id === String(projectId) || (room.also_project_ids || []).includes(String(projectId))
            : isMain && room.project_id === '' && room.chat_id === Number(chatId));

    // A question card is its own saved row once a source names that row (`row_address`: its history row, the live
    // frame, Main's pointer or census row, the detail's `question_rooms`): its bubble then offers Reply like any saved
    // row. That Reply asks something about the question from the composer; the card's own field and buttons stay the
    // one way to answer it (DESIGN "Replies"). A card first shown without its row takes it from the first source that
    // names it later, as it stands; an address its bubble already has is never replaced by another. A copy still
    // without its question's text offers no Reply yet: it would quote the stand-in line.
    function stampQuestionRow(card, row) {
        const bubble = card ? cardBubbles.get(card) : null;
        const address = String(row?.row_address || '');
        const own = bubble?.dataset.rowAddress || '';
        if (!stampReply || !bubble || card.dataset.textUnread || !address || (own && own !== address)
            || (own === address && bubble.classList.contains('has-reply'))) return false;
        return onDomWrite(() => { stampReply(bubble, row); return true; });
    }

    // Opening a mounted copy that names no row yet (a census copy of a card published before cards were named) reads
    // its detail once, the one source that seeks such a card, so its Reply quotes that row; a copy with its row reads
    // nothing. The read is a read: the form stays as it is (readQuestion stamps). Only a Main copy without its question's
    // text takes the detail through its own late-text path (updateMirror), and answers once that form stands.
    function addressQuestion(taskId, quizId) {
        const key = questionKey(taskId, quizId);
        const card = quizViews.get(key);
        const bubble = card ? cardBubbles.get(card) : null;
        if (!bubble || (bubble.dataset.rowAddress && !card.dataset.textUnread)) return null;
        return readQuestion(taskId, quizId, mirrors.get(key)?.row.project_id || projectId).then((question) => {
            const view = mirrors.get(key);
            if (!question || !view?.card.dataset.textUnread) return question;
            updateMirror(view, question);
            // Under a gesture the replacement waits for the rest (repaintMirror), and so does this read's answer.
            return view.repaintAtRest
                ? new Promise((resolve) => reading().whenResting(() => { resolve(question); })) : question;
        }).catch(() => null);
    }

    // The row menu's first gesture on such a copy (chat_row_menu `addressRow`) takes the same one read; it resolves
    // whether `bubble` still holds that question's card, so the menu opens on the row as it now stands. Null for any
    // other row or one that already names its row: nothing to read, the menu opens at once.
    function addressRow(bubble) {
        const card = bubble?.querySelector?.('.chat-quiz-card');  // its own card: the frame put it there (cardBubbles)
        const { taskId = '', quizId = '' } = card?.dataset || {};
        const holds = () => cardBubbles.get(quizViews.get(questionKey(taskId, quizId))) === bubble;
        const reading = card && holds() ? addressQuestion(taskId, quizId) : null;
        return reading && reading.then(holds);
    }

    // Each read asks for its one question alone; only navigation joins one already asked.
    // Revalidation starts after this copy mounts, since an earlier read can predate a missed answer.
    async function readQuestion(taskId, quizId, projectId, { fresh = false, confirming = false, onDispatch, signal } = {}) {
        if (!fetchDetail || disposed || foreignProfile() || (isMain && !connected)) return null;
        const begun = breaks, onSocket = epoch, key = questionKey(taskId, quizId);
        // Keep the read's original wall time for delivery; mirror authority follows dispatch.
        const read = () => {
            const at = Date.now();
            return Promise.resolve().then(async () => {
                const stamp = { at, order: nextRevisionOrder() }; onDispatch?.(stamp);
                return { stamp, detail: disposed ? null : await fetchDetail(taskId, { quizId, signal }) };
            });
        };
        if (!fresh && !detailReads.has(key)) {
            const promise = read().finally(() => { if (detailReads.get(key) === promise) detailReads.delete(key); });
            detailReads.set(key, promise);
        }
        const { detail, stamp } = await (fresh ? read() : detailReads.get(key));
        const block = detail?.owner_quiz?.[quizId];
        const room = detail?.question_rooms?.[quizId];
        if (disposed || foreignProfile() || begun !== breaks || (isMain && (!connected || onSocket !== epoch))
            || String(detail?.task_id || detail?.id || '') !== String(taskId)
            || !questionInRoom(room, projectId)
            || !block || String(block.quiz_id || '') !== String(quizId)
            || !QUIZ_LIFECYCLE.includes(block.state)) return null;
        const wait = detail.owner_wait?.quiz_id === quizId ? detail.owner_wait
            : detail.owner_wait?.quiz_id && (block.wait_for_answer === true || block.wait_ended_at) ? { state: 'resumed' } : null;
        // The detail carries the canonical record; the projection's shape names the owner's removal.
        const delivery = block.delivery && { ...block.delivery, ...(block.delivery.dismissed_at ? { dismissed: true } : {}) };
        const source = { ...block, ...(delivery ? { question_delivery: delivery } : {}), task_id: taskId, project_id: room.project_id, ts: block.asked_at,
            ...(room.row_address ? { row_address: String(room.row_address) } : {}),
            ...(wait ? { owner_wait_state: wait.state || '', owner_wait_resume_reason: wait.resume_reason || '' } : {}) };
        const card = quizViews.get(key), mirror = mirrors.get(key);
        // An older exact open read can finish a press when current proof agrees, without merging its older facts.
        const olderOpen = mirror && ANSWERABLE_QUIZ_STATES.includes(block.state) && beforeSource(stamp, mirror.source);
        const observed = olderOpen ? observations.get(key) || {} : observe(source, false, stamp.at);
        const question = { ...source, ...observed, [QUESTION_READ]: stamp };
        if (!Object.hasOwn(observed, 'question_delivery')) delete question.question_delivery;
        stampQuestionRow(card, question);  // a copy mounted without its row takes the one the detail names
        if (mirror && ANSWERABLE_QUIZ_STATES.includes(question.state)) {
            if (olderOpen) return confirming && mirror.proof && !held(mirror.card) ? question : null;
            if (!mirror.needsValidation && !held(mirror.card)) mirror.source = mirror.proof = stamp;
        } else if (isMain && card && !mirror) {
            delete card.dataset.authorityStale;
            buildQuizCard(question);
        }
        return question;
    }

    // `focus: 'question'` (the room's work list) lands on the question itself, never its answer field,
    // so going to a question summons no keyboard and invites no typing before it is read.
    async function revealQuestion(taskId, quizId, projectId, chatId, appendQuiz, isVisible, beginReveal = () => {},
        didReveal = () => {}, { focus = 'answer', atHead = false } = {}) {
        const begun = epoch, from = document.activeElement;
        const navigation = ++questionNavigation; // one naming no question still voids older reveals
        let ownsPosition = () => true;
        const current = () => !disposed && (!isMain || (connected && begun === epoch)) && isVisible() && navigation === questionNavigation && ownsPosition();
        // Main's own question names no Project: readQuestion proves its room instead.
        if (!(projectId || isMain) || !taskId || !quizId || !current()) return false;
        // Navigation supersedes the room bookmark before I/O, even if the
        // question is unavailable. A later wheel/latest intent can supersede us.
        ownsPosition = beginReveal() || ownsPosition;
        let card = quizViews.get(questionKey(taskId, quizId));
        if (card && card.dataset.authorityStale !== '1') addressQuestion(taskId, quizId);
        if (!card || card.dataset.authorityStale === '1') {
            try {
                const question = await readQuestion(taskId, quizId, projectId);
                if (!current()) return false;
                if (!question) { showToast('Question unavailable.', 'error'); return false; }
                onDomWrite(() => appendQuiz({ ...question, chat_id: chatId, type: 'quiz' }));
                card = quizViews.get(questionKey(taskId, quizId));
            } catch {
                if (current()) showToast('Question unavailable.', 'error');
                return false;
            }
        }
        if (!current() || !card) return false;
        if (!atHead) card.scrollIntoView?.({ block: 'center', behavior: 'auto' });
        // A card taller than what the reader sees keeps its message's head (the voice line above it) below the room's bar
        // and its frosted edge (readBand).
        const feed = card.closest?.('#chat-messages, .chat-messages');
        const bar = feed?.closest('.project-panel')?.querySelector('.project-panel-bar') || feed?.closest('#page-chat')?.querySelector('.chat-page-header');
        const head = card.closest('.chat-bubble') || card;
        const under = bar && head.getClientRects?.().length ? readBand(feed, bar, null).top + 12 - head.getBoundingClientRect().top : 0;
        if (under > 0 || (atHead && under < 0)) feed.scrollTop -= under / feedScale(feed);
        // The focus comes along from where the jump began, from nowhere or from this room. One the person took outside it,
        // or into another field, while the question was read stays there: what is typed must not turn into an answer.
        onceUncovered(card, () => {
            const at = document.activeElement;
            if (current() && (at === from || !at || at === document.body || roomRoot?.contains(at) && !takesTyping(at)))
                ((focus === 'question' ? null : card.querySelector('.chat-quiz-comment'))
                    || card.querySelector('.chat-quiz-question'))?.focus?.({ preventScroll: true });
        });
        didReveal();
        return true;
    }

    // The Main mirror of a Project question (DESIGN "Project question mirror") is the Project's
    // own form — this module's buildQuizCard with the question, option details, recommendation,
    // stake, assumption, status and own-answer field — plus one chip that opens the question in
    // its Project. History, the live delivery and the activity census carry that form in the
    // pointer row (project_dialogue.project_question_pointer), so an unchanged row writes
    // nothing. The first confirmed answer from any source — a press here, the Project form or
    // another device (quiz_state), a history or census snapshot — shows the recorded result for at
    // least MIRROR_SETTLE_MS; once recorded delivery is complete, only this Main copy goes, at the
    // feed's rest and unseen (retire), never from under the reader's eyes, a finger or a moving feed.
    // A census that stops naming a copy proves no outcome: every unsettled copy but a replaced record
    // stays the same node until its own canonical read decides (revalidateMirror).
    // Undischarged answers/closures stay available; lifecycle only moves forward, so a stale
    // open snapshot cannot bring a removed copy back — while the bounded observation memory
    // holds the answer, and after it let that go, through one canonical read (revalidateMirror).
    // No new store, reader or poller.
    const MIRROR_SETTLE_MS = 5000;
    // Display fields a narrower delivery (the census, a lifecycle frame) may lack: an empty value
    // there never blanks what a complete row already carried.
    const MIRROR_FIELDS = ['question', 'options', 'option_details', 'stake', 'project_name', 'assumption', 'recommended_index', 'materials', 'secret_request'];
    const MIRROR_SIGNATURE = ['quiz_state', ...MIRROR_FIELDS, 'answered_index', 'comment', 'attachments', 'closed_reason', 'question_delivery', 'secret_outcome', 'secret_save', ...WAIT_FIELDS];
    // The pointer row in the shape of the Project's quiz row, so one normalizer reads both.
    const mirrorQuiz = (row) => ({ ...row, type: 'quiz', role: 'assistant', state: row.quiz_state });
    // An empty recorded comment and no comment are the same fact.
    const mirrorSignature = (row) => JSON.stringify(MIRROR_SIGNATURE.map((field) => (row[field] === '' ? null : row[field] ?? null)));
    // What the copy can offer: the form needs the question and its options; only a known open or
    // finished question takes an answer. Either may arrive later than the first delivery.
    const mirrorShape = (row) => {
        const complete = Boolean(row.question) && Array.isArray(row.options) && row.options.length <= MAX_QUIZ_OPTIONS;
        return { complete, answerable: complete && ANSWERABLE_QUIZ_STATES.includes(row.quiz_state),
            form: JSON.stringify(MIRROR_FIELDS.map(field => row[field] ?? null)) };
    };

    // A copy on screen is its question's lifecycle memory too: an observation the bounded memory
    // let go is taken back from the copy, so a stale snapshot still cannot move it backwards.
    function rememberMirror(view) {
        if (QUIZ_LIFECYCLE.includes(view.row.quiz_state) && !observations.has(view.key))
            observe({ ...lifecycleOf(view.row), state: view.row.quiz_state });
    }
    // The copy's row merges what its question's observation says, and the delivery is the observation's alone: an owed
    // one a full read dropped there leaves no older copy in the row to come back through mirrorQuiz.
    function takeObserved(view, current, state) {
        const row = { ...view.row, ...current, quiz_state: state };
        const known = observations.get(view.key);
        if (known && !Object.hasOwn(known, 'question_delivery')) delete row.question_delivery;
        return row;
    }

    // `requestedAt`: the history read that carried this row (Main's pointer), a full read of the question (observe).
    function mirrorRow(view, frame, live = false, requestedAt = undefined) {
        rememberMirror(view);
        const state = frame.state || frame.quiz_state;
        // After eviction, neither repeated snapshots nor a stale detail observation
        // can authorize this form. Only its fresh canonical read clears the gate;
        // a positive answer can still settle the navigation-only copy normally.
        const current = view.needsValidation && !view.settling && !settledQuizState(state)
            ? { ...frame, state: 'unknown' } : observe({ ...frame, state }, live, requestedAt);
        for (const field of MIRROR_FIELDS)
            if (field in current && (current[field] == null || current[field] === ''
                || (current[field]?.length === 0
                    && (field !== 'options' || view.row.options?.length > 0)))) delete current[field];
        view.row = takeObserved(view, current, current.state);
        return view.row;
    }

    const mirrorProject = (row) => ({ id: row.project_id, name: row.project_name, chat_id: row.project_chat_id });
    function mirrorChip(view) {
        view.chip = projectReference(mirrorProject(view.row), { taskId: view.row.task_id, quizId: view.row.quiz_id });
        return view.chip;
    }

    function mountMirror(view) {
        const bubble = buildQuizCard(mirrorQuiz(view.row), view);
        if (!bubble) return null;
        bubble.classList.add('project-question');
        view.bubble = bubble;
        view.shape = mirrorShape(view.row);
        view.signature = mirrorSignature(view.row);
        return bubble;
    }

    function updateMirror(view, frame, live = false, requestedAt = undefined) {
        mirrorRow(view, frame, live, requestedAt);
        stampQuestionRow(view.card, view.row);  // a later source naming the question's row: the form stays as it is
        const signature = mirrorSignature(view.row);
        if (view.signature === signature) return false;
        view.signature = signature;
        return repaintMirror(view);
    }

    function repaintMirror(view) {
        return onDomWrite(() => {
            if (disposed || mirrors.get(view.key) !== view) return false;
            const shape = mirrorShape(view.row);
            nameProjectReference(view.chip, mirrorProject(view.row));
            if ((shape.complete && !view.shape.complete) || (view.card.dataset.textUnread && view.row.question)
                || (shape.answerable && !view.shape.answerable
                && (!view.card.querySelector('.chat-quiz-comment') || shape.form !== view.shape.form))) {
                // Late text/options replace an incomplete form, not the bubble, and only after the gesture.
                const rest = reading();
                if (rest?.resting === false) {
                    if (!view.repaintAtRest) view.repaintAtRest = rest.whenResting(() => {
                        view.repaintAtRest = null;
                        repaintMirror(view);
                    });
                    // Even while the old geometry holds, its lifecycle must not invite a stale action.
                    if (view.row.comment !== undefined) view.card.dataset.ownerComment = view.row.comment || '';
                    if (!shape.answerable) return setCardState(view.card, view.row.quiz_state, view.row.answered_index);
                    return false; // an incomplete form must still wait for its text/options before it can accept input
                }
                view.repaintAtRest?.();
                view.repaintAtRest = null;
                const { bubble, card } = view;
                const focused = card.contains?.(document.activeElement);
                dropSlots(card);
                view.disposeMarkdown?.();
                releaseMaterials(bubble);
                submissions.release(card);
                secretForms.release(card);
                if (quizViews.get(view.key) === card) quizViews.delete(view.key);
                if (!buildQuizCard(mirrorQuiz(view.row), view, undefined, card)) return false;
                view.shape = shape;
                if (focused) view.chip.focus?.({ preventScroll: true });
                return true;
            }
            buildQuizCard(mirrorQuiz(view.row), view);
            if (shape.answerable && shape.form === view.shape.form) view.shape = shape;
            return true;
        });
    }

    function settleMirror(view) {
        if (questionDeliveryPending(view.row)) {
            clearTimeout(view.timer); view.timer = null; view.settling = false; return;
        }
        if (view.settling || mirrors.get(view.key) !== view) return;
        view.settling = true;
        view.timer = setTimeout(() => { view.timer = null; retire(view); }, MIRROR_SETTLE_MS);
    }

    // A settled copy goes at the feed's rest, once nothing of it shows and its going moves no line that does; while
    // it shows or the feed moves it stays, and its room's next rest looks again (chat_reading_position: whenResting).
    function retire(view) {
        const rest = reading();
        if (!rest) { removeMirror(view); return; }
        if (view.retirement) return;
        view.retirement = rest.whenResting(() => {
            if (!view.settling && view.row.quiz_state !== 'superseded') { view.retirement = null; return true; }
            if (!rest.unseen(view.bubble)) return false;
            removeMirror(view);
            return true;
        });
    }

    function releaseMirror(view) {
        clearTimeout(view.timer);
        view.timer = null;
        view.retirement?.();
        view.validationAtRest?.();
        view.repaintAtRest?.();
        view.disposeMarkdown?.();
        if (view.card) { submissions.release(view.card); secretForms.release(view.card); }
        view.disposeMarkdown = null;
        if (mirrors.get(view.key) === view) mirrors.delete(view.key);
        if (quizViews.get(view.key) === view.card) quizViews.delete(view.key);
    }

    function removeMirror(view) {
        if (disposed || mirrors.get(view.key) !== view) return;
        const { bubble } = view;
        const active = document.activeElement;
        const focused = bubble.contains?.(active);
        // Focus that was inside moves on to the next Main question below; the composer takes a
        // keyboard owner's focus only, so a touch owner never gets a keyboard it did not ask for.
        const others = new Map([...mirrors.values()].filter((other) => other !== view).map((other) => [other.bubble, other]));
        let next = bubble.nextElementSibling;
        while (next && !others.has(next)) next = next.nextElementSibling;
        const target = others.get(next)?.card.querySelector('.chat-quiz-question');
        let keyboard = focused;
        try { keyboard = focused && active.matches?.(':focus-visible') !== false; } catch { /* an engine without the selector */ }
        releaseMirror(view);
        if (removeMessageNode) removeMessageNode(bubble);
        else onDomWrite(() => { bubble.remove(); return true; });
        onQuestionsChanged();
        if (target && focused) target.focus?.({ preventScroll: true });
        else if (keyboard) focusAfterRemoval?.();
    }

    function buildQuestionPointer(msg, canonical = false, stale = false, requestedAt = undefined, partial = canonical, dispatchOrder) {
        if (disposed || !msg.task_id || !msg.quiz_id || !msg.project_id || !msg.project_chat_id) return null;
        const key = questionKey(msg.task_id, msg.quiz_id);
        const prior = mirrors.get(key);
        const fullReadAt = !partial && Number.isFinite(requestedAt) ? requestedAt : undefined;
        const live = requestedAt === undefined && !canonical && !stale && !partial && dispatchOrder === undefined;
        const source = live ? nowSource() : readSource(requestedAt, dispatchOrder);
        const sameRoom = !prior || (prior.row.project_id === msg.project_id && prior.row.project_chat_id === msg.project_chat_id);
        const current = !stale && connected && !foreignProfile() && sameRoom && msg.source_status !== 'unavailable'
            && (!prior || !beforeSource(source, prior.source));
        // Only a named census or the exact detail restores a withheld copy. History can date a usable form.
        const provesOpen = current && ANSWERABLE_QUIZ_STATES.includes(msg.state || msg.quiz_state)
            && (canonical || live || (!partial && msg.question && normalizeQuiz(msg).optionsKnown));
        if (prior) {
            if (canonical && current && beforeSource(lookSource, source)) {
                prior.needsValidation = false; prior.offered = true; delete prior.card.dataset.authorityStale;
            }
            if (provesOpen && !prior.needsValidation && !held(prior.card)) prior.source = prior.proof = source;
            updateMirror(prior, msg, false, fullReadAt);
            if (prior.needsValidation && prior.revalidationFailed && !prior.revalidationPending)
                revalidateMirror(prior);
            return null;
        }
        // A settled (answered or closed) pointer never enters Main unless its delivery is still
        // owed. Once memory has evicted anything, every unmounted unsettled question needs
        // canonical confirmation: an old in-flight read can have re-seeded its stale open
        // observation meanwhile.
        // Only a receipt for this same delivery settles it: a publication receipt says nothing of a later answer.
        const known = observations.get(key)?.question_delivery;
        const owed = questionDeliveryPending(msg) && !(known?.kind === msg.question_delivery?.kind
            && (known.state === 'delivered' || known.dismissed === true));
        if (!owed && (['answered', 'closed'].includes(msg.quiz_state) || ['answered', 'closed'].includes(observations.get(key)?.state))) {
            observe(msg, false, fullReadAt); return null;
        }
        // A pointer read during a socket break (an HTTP read can answer then) mounts withheld like every copy the break
        // left: the reopen's census or the copy's own read decides it (setConnected).
        // Keep only the latest census decision for an older pointer that was still off screen when it arrived.
        const omittedSince = questionIndex && !questionIndex.named.has(key)
            && !beforeSource(questionIndex.source, source);
        const needsValidation = stale || !connected || (!canonical && forgotten) || Boolean(omittedSince);
        // `offered`: the owner has had this copy's live form. One mounted withheld has not, until proven.
        const view = { key, row: {}, source: omittedSince ? questionIndex.source : source, proof: !needsValidation && provesOpen ? source : null, timer: null,
            needsValidation, offered: !needsValidation,
            revalidationPending: false, revalidationFailed: false };
        mirrorRow(view, msg, false, fullReadAt);
        const bubble = mountMirror(view);
        if (bubble) {
            mirrors.set(key, view);
            if (view.needsValidation) revalidateMirror(view);
            if (['answered', 'closed'].includes(view.row.quiz_state)) settleMirror(view);
        }
        return bubble;
    }

    // History mounts the inert copy and owns its retirement. Only this mounted view, on the same
    // socket, can use its detail; a failure keeps the Project chip available.
    function revalidateMirror(view) {
        if (disposed || mirrors.get(view.key) !== view) return;
        if (!connected) { view.revalidationFailed = true; return; }  // the first pointer after the reopen reads
        const { task_id: taskId, quiz_id: quizId, project_id: projectId } = view.row;
        // Distinguish canonical answers merged by observe() from live confirmation during the read.
        const answeredBeforeRead = view.row.quiz_state === 'answered'
            || observations.get(view.key)?.state === 'answered';
        const begun = epoch;
        let source;
        view.revalidationPending = true;
        view.revalidationFailed = false;
        function apply(question) {
            if (disposed || mirrors.get(view.key) !== view || begun !== epoch) return;
            view.revalidationPending = false;
            if (source && beforeSource(source, view.source) && (!question || ANSWERABLE_QUIZ_STATES.includes(question.state))) {
                // An obsolete read still held the slot. Serve only an omission the latest census still vouches for.
                const index = questionIndex;
                if (!view.proof && !settledQuizState(view.row.quiz_state) && index && !beforeSource(index.source, view.source)
                    && !index.named.has(view.key) && index.vouched(taskId, quizId)) revalidateMirror(view);
                return;
            }
            if (!question) {
                view.revalidationFailed = view.shown = true;  // it stands as `Status unavailable` until a read settles it
                // A live open copy left unproven keeps its words, not its controls (DESIGN: Status unavailable).
                // An answer or closure confirmed meanwhile, or still owed, keeps its record and interval.
                withholdMirror(view, source || view.source);
                return;
            }
            // A copy never offered (a replay mounted withheld, a pointer of a socket break), its read already settled, was
            // never more than that pointer: it leaves at once, unless the reader sees it now. One whose own read failed
            // stood unproven (`Status unavailable`) and shows its outcome for the interval.
            const rest = reading();
            if (question.state === 'answered' && !questionDeliveryPending(question) && !answeredBeforeRead
                && view.row.quiz_state !== 'answered' && !view.offered && !view.shown
                && (!rest || rest.unseen(view.bubble) !== false)) {
                if (rest?.resting === false) {
                    // Keep the withheld copy inert until the feed stops; then check whether it is now in view.
                    view.revalidationPending = true;
                    view.validationAtRest = rest.whenResting(() => {
                        view.validationAtRest = null;
                        apply(question);
                        return true;
                    });
                } else removeMirror(view);
                return;
            }
            view.needsValidation = false;
            view.offered = true;
            delete view.card.dataset.authorityStale;
            view.revalidationFailed = false;
            if (ANSWERABLE_QUIZ_STATES.includes(question.state)) view.source = view.proof = source;
            updateMirror(view, question);
        }
        readQuestion(taskId, quizId, projectId, { fresh: true, onDispatch: stamp => { source = stamp; } }).catch(() => null).then(apply);
    }

    function withholdMirror(view, source) {
        if (view.settling || settledQuizState(view.row.quiz_state)) return;
        Object.assign(view, { source, proof: null, needsValidation: true, revalidationFailed: true });
        checking.delete(view.card);
        view.card.dataset.authorityStale = '1';
        updateMirror(view, { task_id: view.row.task_id, quiz_id: view.row.quiz_id, state: 'unknown' });
    }

    // A Project question's Main copy takes its own place in the feed, at the time it was asked.
    // `canonical`: the row is the current census's; `stale`: an older read's, so the copy mounts
    // withheld and takes its form only from its own canonical read. `requestedAt`: Main's history read that carried it
    // or census request that carried it. Only a full read dates the absence of delivery facts; only live uses arrival time.
    function appendQuestionPointer(msg, { canonical = false, stale = false, requestedAt, partial = canonical, dispatchOrder } = {}) {
        if (!isMain || !insertMessageNode) return false;
        return onDomWrite(() => {
            const bubble = buildQuestionPointer(msg, canonical, stale, requestedAt, partial, dispatchOrder);
            if (!bubble) return false;
            const inserted = insertMessageNode(bubble) !== false;
            onQuestionsChanged();
            return inserted;
        });
    }

    // The canonical current questions (`/api/state`) never mount copies: history and the live
    // frame place questions in the feed. The census only confirms or settles copies already
    // mounted, and reconfirms cards a socket close made stale. `complete` is a boolean or the
    // read's `(taskId, quizId) => vouched` predicate: an unnamed copy it vouches for is no longer
    // current, which says nothing of its outcome, so it waits for its own read (revalidateMirror).
    function syncCurrentQuestions(rows, complete = false, requestedAt = Infinity, dispatchOrder) {
        if (!isMain || !Array.isArray(rows)) return;
        const vouched = typeof complete === 'function' ? complete : () => complete === true;
        onDomWrite(() => {
            for (const [key, card] of quizViews) {
                if (!connected || mirrors.has(key) || card.dataset.authorityStale !== '1' || card.dataset.validationPending === String(epoch)) continue;
                const known = observations.get(key);
                if (known && !ANSWERABLE_QUIZ_STATES.includes(known.state) && known.state !== 'unknown'
                    && !questionDeliveryPending(known)) continue; // settled native history has no authority to restore
                const begun = String(epoch);
                card.dataset.validationPending = begun;
                readQuestion(card.dataset.taskId, card.dataset.quizId, '', { fresh: true })
                    .catch(() => null).finally(() => {
                        if (card.dataset.validationPending === begun) delete card.dataset.validationPending;
                    });
            }
            const source = readSource(requestedAt, dispatchOrder);
            const named = new Set();
            const previousIndex = questionIndex;
            questionIndex = { source, named, vouched };
            for (const row of rows) {
                const key = questionKey(row.task_id, row.quiz_id);
                named.add(key);
                if (mirrors.has(key)) buildQuestionPointer(row, true, false, requestedAt, true, dispatchOrder);
            }
            for (const view of [...mirrors.values()]) {
                if (named.has(view.key) || beforeSource(source, view.source) || view.settling) continue;
                const previousGap = previousIndex && !beforeSource(previousIndex.source, view.source)
                    && !previousIndex.named.has(view.key) && !previousIndex.vouched(view.row.task_id, view.row.quiz_id);
                if (vouched(view.row.task_id, view.row.quiz_id)) {
                    // Only a replaced record leaves on omission; other copies wait for their exact read.
                    if (view.row.quiz_state === 'superseded') retire(view);
                    else if (view.proof || !view.revalidationPending || (previousGap && !settledQuizState(view.row.quiz_state))) {
                        // The first covered omission supersedes a gap; repeated omissions share its exact read.
                        view.source = source; view.proof = null; checking.delete(view.card);
                        if (!view.revalidationPending) revalidateMirror(view);
                    }
                } else if (!view.revalidationPending || view.proof || !previousGap) {
                    // Repeated gaps share the first withdrawal while its exact read is pending.
                    withholdMirror(view, source);
                }
            }
            onQuestionsChanged();
            return true;
        });
    }

    function appendActivityQuestion(msg, requestedAt = Infinity, dispatchOrder) {
        // The census positively names the task's single wait. Mere absence proves
        // nothing. A read begun before a card arrived cannot end that newer wait.
        if (!isMain || !msg?.task_id || !msg.quiz_id
            || !['waiting', 'resumed'].includes(msg.owner_wait_state)) return false;
        // A quiz is published before its wait record. Only strictly earlier asked_at
        // proves an older wait; equal/missing stamps (including millisecond truncation)
        // cannot close a newer card. Request time alone proves no question ordering.
        const namedAt = Date.parse(msg.ts ?? '');
        const source = readSource(requestedAt, dispatchOrder);
        return onDomWrite(() => {
            let changed = false;
            for (const view of [...mirrors.values()]) {
                const viewAt = Date.parse(view.row.ts ?? '');
                if (view.row.task_id !== msg.task_id || view.row.quiz_id === msg.quiz_id
                    || view.row.project_id !== msg.project_id || beforeSource(source, view.source)
                    || !Number.isFinite(namedAt) || !Number.isFinite(viewAt) || viewAt >= namedAt
                    || view.row.quiz_state !== 'open' || !waitFacts(view.row).waiting) continue;
                changed = updateMirror(view, { task_id: msg.task_id, quiz_id: view.row.quiz_id,
                    state: 'open', owner_wait_state: 'resumed' }, true) || changed;
            }
            return appendQuestionPointer(msg, { requestedAt, partial: true, dispatchOrder }) || changed;
        });
    }

    const submissions = createQuizSubmission({ apiFetch, onDomWrite, showToast, foreignProfile, paintHead: paintQuestionHead,
        canUse: card => !disposed && !held(card)
            && !(isMain && card.classList.contains('project-question-card') && card.dataset.state === 'unknown'),
        readQuestion: (quiz, signal) => readQuestion(quiz.taskId, quiz.quizId, quiz.projectId, { fresh: true, confirming: true, signal }),
        accept: acceptReceipt, confirm: confirmLook,
    });
    function pressOwner(card, belongs) {
        const begun = breaks;
        return () => !disposed && !held(card) && breaks === begun && belongs();
    }
    // A late read only confirms a new press on the same subject in the same look. A failed or hung read can be replaced;
    // a socket/room break voids it outright. An in-flight press may finish through a glance away, unlike its proof.
    function checkForPress(card, subject, current, fetchState, acceptState) {
        const look = lookSource;
        let read = checking.get(card);
        if (!current()) return Promise.resolve(null);
        if (read?.look === look && read.subject === subject && read.confirmed) return null;
        if (read?.look !== look || read.subject !== subject || Date.now() - read.started >= 2 * CONFIRM_MS) {
            read = { look, subject, started: Date.now() };
            checking.set(card, read);
            read.result = Promise.resolve().then(fetchState).then(state => {
                if (!state || !current() || checking.get(card) !== read) return null;
                read.confirmed = acceptState(state) && look === lookSource;
                return state;
            }).catch(() => null).finally(() => {
                if (!read.confirmed && checking.get(card) === read) checking.delete(card);
            });
        }
        return waitForCheck(read.result);
    }
    function confirmLook(card) {
        const { taskId, quizId } = card.dataset, key = questionKey(taskId, quizId);
        const view = mirrors.get(key);
        if (view?.card === card ? view.proof && beforeSource(lookSource, view.proof) : trustedAt.get(card) > lookSource.at) return null;
        return checkForPress(card, key, pressOwner(card, () => quizViews.get(key) === card),
            () => readQuestion(taskId, quizId, view?.row.project_id || projectId, { fresh: true, confirming: true }),
            question => ANSWERABLE_QUIZ_STATES.includes(question.state) || (acceptReceipt(card, question), false));
    }
    function acceptReceipt(card, body) {
        if (body) {
            const current = observe({ ...body, task_id: card.dataset.taskId, quiz_id: card.dataset.quizId });
            if (Object.hasOwn(current, 'comment')) card.dataset.ownerComment = current.comment || '';
            setCardState(card, current.state, current.answered_index);
        } else setCardState(card, card.dataset.state, null);
    }
    // The protected form of an integration-secret request: no draft storage, no free answer.
    const secretForms = createSecretRequestForms({ apiFetch, showToast, accept: acceptReceipt, paintHead: paintQuestionHead,
        canUse: card => !disposed && !held(card), confirm: confirmLook });
    // An answer goes out through `submissions`; these are the card's two other requests: `{ action: 'close', reason }`
    // closes the question without one, `{ action: 'dismiss' }` stops counting one whose delivery stayed unknown.
    async function submitOtherQuizAction(card, request) {
        if (card.dataset.submission || card.dataset.pending === '1' || held(card)) return;
        const { action } = request, { taskId, quizId } = card.dataset;
        card.dataset.pending = '1';
        // STABLE per-card idempotency key: a retry after a transient failure
        // must replay the SAME request, or the server-side first-wins latch
        // reads the retry as a competing second answer.
        if (!card.dataset.requestId || card.dataset.requestAction !== action) {
            card.dataset.requestId = (crypto.randomUUID && crypto.randomUUID()) || `q-${Date.now()}`;
            card.dataset.requestAction = action;
        }
        try {
            // A closure takes its question's check as an answer does (`confirmLook`, quiz_submission `checkFirst`).
            const check = action === 'close' && confirmLook(card), question = check && await check;
            if (check && !ANSWERABLE_QUIZ_STATES.includes(question?.state)) {
                if (question) acceptReceipt(card, question);
                return void showToast(!question ? tr('quiz.close_unchecked', 'Not closed: the question could not be checked. Try again.')
                    : question.state === 'answered' ? 'Already answered.' : 'This question is no longer open.', 'error');
            }
            const res = await apiFetch('/api/decisions', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    request_id: card.dataset.requestId,
                    decision_id: `quiz:${taskId}:${quizId}`,
                    ...request,
                }),
            });
            let body = null;
            try { body = res && res.json ? await res.json() : null; } catch (parseErr) { body = null; }
            if (res && res.ok) {
                if (action === 'dismiss') {
                    if (body?.ok !== true || body.state !== 'answered' || body.question_delivery?.dismissed !== true) {
                        showToast('Removal confirmation unavailable. Check the question before retrying.', 'error'); return;
                    }
                    observe({ ...body, task_id: taskId, quiz_id: quizId });
                    setCardState(card, 'answered', Number.isInteger(body.answered_index) ? body.answered_index : null); return;
                }
                if (action === 'close') {
                    if (body?.ok !== true || body.state !== 'closed' || !String(body.closed_reason || '').trim()) {
                        showToast('Closure confirmation unavailable. Check the question before retrying.', 'error'); return;
                    }
                    observe({ ...body, task_id: taskId, quiz_id: quizId });
                    setCardState(card, 'closed', null); return;
                }
            }
            const status = res ? res.status : 0;
            if (status === 409 && body && body.state) {
                // The refusal body carries the card's TRUE lifecycle state —
                // an already-answered quiz settles as answered (with the
                // winning option when known), never as a false expiry.
                const answered = Number.isInteger(body.answered_index) ? body.answered_index : null;
                // The 409 loser learns the WINNING answer, comment included —
                // the local draft must not survive as the displayed record.
                if (typeof body.comment === 'string' && body.comment) card.dataset.ownerComment = body.comment;
                else delete card.dataset.ownerComment;
                observe({ ...body, task_id: taskId, quiz_id: quizId });
                setCardState(card, body.state, answered);
                showToast(action === 'dismiss' ? 'This answer no longer waits on an unknown delivery.'
                    : body.state === 'answered' ? 'Already answered.' : 'This question is no longer open.', 'error');
                return;
            }
            // A bodyless 409 no longer invents an expiry: an expired card is
            // still answerable, so the only honest thing to report is that
            // this attempt did not land. The card keeps its state.
            showToast(`Could not record the answer (${status || 'network error'}).`, 'error');
        } catch (err) {
            showToast('Could not record the answer (network error).', 'error');
        } finally {
            delete card.dataset.pending;
        }
    }

    // Settling, what goes (the answer field and its notes, a waiting line nobody waits on, a routing picker) gives its
    // box to what replaces it: one slot of the leaving run's measured extent takes the record at once and shows what of
    // it fits, so a settlement never moves the reader's place, a touch or a moving feed. At the next rest the slot opens
    // (its record back in the flow, the theme's `Your choice` drawn) in one write where that moves no line read
    // (reading.unseen); shown, a box the record fits first closes to it on the sheet curve (closeSlot). A longer record
    // scrolls in its box until the box can open unseen.
    const slots = new Map();  // slot -> the release of its rest task, scroller and closing motion
    function openSlot(slot) {
        slots.get(slot)?.();
        slots.delete(slot);
        // Moving a part out of the slot blurs what it holds: focus in a part (a Reply landed on the owner's words) comes
        // back to it; on the slot itself, the keyboard stop that goes, it moves to the card's question.
        const owner = slot.parentElement, active = document.activeElement, focused = slot.contains(active);
        for (const part of [...slot.children]) slot.before(part);
        slot.remove();
        if (focused) (active !== slot && active?.isConnected ? active : owner?.querySelector('.chat-quiz-question'))
            ?.focus?.({ preventScroll: true });
    }
    const dropSlots = (root) => { for (const [slot, cancel] of slots) if (!root || root.contains(slot)) { cancel(); slots.delete(slot); } };
    // The next drawn node after `node` in the feed: what keeps its place when the slot changes above the read band.
    const after = (node) => {
        for (let at = node; at?.parentElement && !at.parentElement.matches?.('#chat-messages, .chat-messages'); at = at.parentElement) {
            let next = at.nextElementSibling;
            while (next && !next.getClientRects?.().length) next = next.nextElementSibling;
            if (next) return next;
        }
        return null;
    };
    function holdSlot(first, last = first) {
        const rest = reading(), feed = first?.closest?.('#chat-messages, .chat-messages');
        if (!rest || !feed || !first.getClientRects?.().length) return null;
        const style = first.ownerDocument?.defaultView?.getComputedStyle;
        const extent = Math.max(0, last.getBoundingClientRect().bottom - first.getBoundingClientRect().top) / feedScale(feed);
        const slot = document.createElement('div');
        slot.className = 'chat-settle-slot scroll-fade-y';
        slot.style.setProperty('--settle-slot-block', `${extent}px`);
        slot.style.setProperty('--settle-slot-start', style?.(first).marginBlockStart || '0px');
        slot.style.setProperty('--settle-slot-end', style?.(last).marginBlockEnd || '0px');
        first.before(slot);
        // A record longer than the box scrolls in it (the shared edge fade, a keyboard stop while it scrolls): read to its
        // end by the reader's own move even where the card never leaves the read band (a short feed, the last message).
        const unbind = bindScrollFade(slot, { region: tr('quiz.recorded_answer_region', 'Your recorded answer') });
        // The box as it holds the record now (`block`: the leaving run's extent until a closing changes it) and its motion.
        const held = { slot, extent, end: parseFloat(style?.(last).marginBlockEnd) || 0, block: extent, motion: null };
        const task = () => {
            if (slots.get(slot) === undefined) return true;
            // A box closed to nothing has no height for the read band to place: its card stands where it stands.
            const box = slot.getBoundingClientRect?.().height === 0 ? slot.parentElement || slot : slot;
            const side = slot.isConnected && rest.unseen(box, extent);
            if (side) onDomWrite(() => { openSlot(slot); return true; }, { keep: side === 'above' ? after(slot) : null });
            else if (rest.unseen(box, 0) || !closeSlot(held, feed, settle)) return false;
            return true;
        };
        // Its motion over, a box whose record still runs as it closed to opens, moving nothing. A record that changed
        // meanwhile (a later read, a new width) goes back to the rest task: unseen, the box opens where that moves no
        // line read; shown, it is fitted again, never past the held extent, and a longer record keeps the held box,
        // scrolling in it, until the box can open unseen.
        const settle = (run) => {
            if (!slots.has(slot)) return;
            if (run <= extent + 0.5 && Math.abs(recordRun(slot, feed) - run) <= 0.5) onDomWrite(() => { openSlot(slot); return true; });
            else rest.whenResting(task);
        };
        const cancel = rest.whenResting(task);
        slots.set(slot, () => { cancel(); unbind(); held.motion?.cancel(); });
        return slot;
    }
    // A shown slot fits what of it the record fills, never past the box it held: it closes to the record's own run, or
    // with nothing of it drawn to nothing, the owner's gap beside it too, so that opening it then moves no line; a record
    // grown past the box takes the held box back. Its motion is the stylesheet's (none under reduced motion, when the one
    // write lands it at once), and `settle` hears its end (motion.afterMotion). A longer record in the held box: false.
    function closeSlot(held, feed, settle) {
        const { slot, extent } = held, run = recordRun(slot, feed), block = Math.min(Math.max(0, run), extent);
        if (run > extent + 0.5 && block === held.block) return false;
        onDomWrite(() => {
            slot.dataset.motion = 'shut';
            slot.style.setProperty('--settle-slot-block', `${block}px`);
            slot.style.setProperty('--settle-slot-end', `${held.end + Math.min(0, run)}px`);
            return true;
        });
        // A box growing back (its record grew while it closed) lengthens the feed frame by frame, where no write follows
        // the newest message: a reader following it keeps following it (the room's reflow) until his own move ends that,
        // and once more as the motion ends (a stall across its end can end it before the box's last growth is heard).
        const rest = reading(), followed = () => { if (rest.stick && rest.resting) rest.reflow(); };
        const follow = block > held.block && rest?.stick && rest.nearBottom?.() && typeof ResizeObserver === 'function'
            ? new ResizeObserver(followed) : null;
        follow?.observe(slot);
        held.block = block;
        held.motion = afterMotion(slot, { property: 'height', win: slot.ownerDocument?.defaultView || null });
        held.motion.done.then((how) => {
            if (follow && how !== 'cancel') followed();  // released or opened meanwhile, it has nothing left to follow
            follow?.disconnect(); held.motion = null; settle(run);
        });
        return true;
    }
    // The record's own run in its slot: from the slot's top to its last drawn part's margin edge, all of it however far
    // the reader has scrolled it in the box; with nothing of it drawn, minus the owner's gap a 0px item still keeps.
    function recordRun(slot, feed) {
        const view = slot.ownerDocument?.defaultView || null, px = (node, side) => parseFloat(view?.getComputedStyle(node)[side]) || 0;
        const drawn = [...slot.children].filter((part) => part.getClientRects?.().length), last = drawn[drawn.length - 1];
        return last ? (last.getBoundingClientRect().bottom - slot.getBoundingClientRect().top) / feedScale(feed)
            + (slot.scrollTop || 0) + px(last, 'marginBottom') : -px(slot.parentElement, 'rowGap');
    }
    // The card's slot, if one holds, takes the record's parts in their order.
    function gatherRecord(card) {
        const slot = card.querySelector('.chat-settle-slot');
        if (!slot) return;
        const parts = ['.chat-quiz-answer', '.chat-quiz-answer-files', '.chat-quiz-closed-reason']
            .map((name) => card.querySelector(name)).filter(Boolean);
        if (parts.some((part) => part.parentNode !== slot)) slot.append(...parts);
    }

    function setCardState(card, state, answeredIndex) {
        if (!card) return false;
        const mirror = mirrors.get(questionKey(card.dataset.taskId, card.dataset.quizId));
        if (mirror) rememberMirror(mirror);
        // No index states none: a recorded choice never changes, so a caller without one (a socket close) keeps it.
        const frame = { task_id: card.dataset.taskId, quiz_id: card.dataset.quizId, state,
            ...(Number.isInteger(answeredIndex) ? { answered_index: answeredIndex } : {}), comment: card.dataset.ownerComment || '' };
        const current = state === 'unknown' && (mirror?.needsValidation || !mirror) ? frame : observe(frame);
        state = held(card)
            && ANSWERABLE_QUIZ_STATES.includes(current.state) ? 'unknown' : current.state;
        answeredIndex = Number.isInteger(current.answered_index) ? current.answered_index : null;
        if (current.comment) card.dataset.ownerComment = current.comment;
        else if (Object.hasOwn(current, 'comment')) delete card.dataset.ownerComment;
        const mirrored = mirror?.card === card;
        if (mirrored) {
            mirror.row = takeObserved(mirror, current, state);
            mirror.signature = mirrorSignature(mirror.row);
        }
        const focused = card.contains?.(document.activeElement);
        const answerable = ANSWERABLE_QUIZ_STATES.includes(state);
        const settling = card.dataset.state !== state && !answerable;
        const written = onDomWrite(() => {
            const record = !answerable && state !== 'unknown';
            // What goes now: a record's answer field (with its notes) and a waiting line nobody waits on any more (the
            // task moved on or finished, even while the card still accepts an answer). The record takes their box.
            const form = record ? card.querySelector('.chat-quiz-comment-box') : null;
            const waiting = state !== 'open' && state !== 'unknown'
                ? card.querySelector('.chat-quiz-wait') || card.querySelector('.chat-quiz-wait-ended') : null;
            const feedback = form?.nextElementSibling?.classList.contains('chat-quiz-feedback') ? form.nextElementSibling : null;
            const leaving = [form, feedback, waiting].filter(Boolean), drawn = leaving.filter((part) => part.getClientRects?.().length);
            const slot = drawn.length ? holdSlot(drawn[0], drawn[drawn.length - 1]) : null;
            if (feedback && slot) slot.append(feedback);  // its notes clear as the record settles (quiz_submission)
            for (const part of [form, waiting]) part?.remove();
            let changed = leaving.length > 0;
            if (card.dataset.state !== state) { card.dataset.state = state; changed = true; }
            if (record && renderOwnerAnswer(card, state === 'answered' ? String(card.dataset.ownerComment || '') : '',
                state === 'answered' ? current.attachments : [])) changed = true;
            const comment = card.querySelector('.chat-quiz-comment');
            const send = card.querySelector('.chat-quiz-send');
            const closeButton = card.querySelector('.chat-quiz-close');
            if (closeButton && record) { closeButton.remove(); changed = true; }
            else if (closeButton) closeButton.disabled = !answerable || Boolean(String(comment?.value || '').trim());
            if (comment) comment.disabled = !answerable;
            if (send && comment) send.disabled = !answerable || !String(comment.value || '').trim();
            const reason = current.closed_reason || card.dataset.closedReason || '';
            if (state === 'closed' && reason) {
                let line = card.querySelector('.chat-quiz-closed-reason');
                if (!line) {
                    // Under the options like an answer, before the signature line.
                    line = document.createElement('div'); line.className = 'chat-quiz-closed-reason msg-provenance';
                    const assumption = card.querySelector('.chat-quiz-assumption');
                    if (assumption) assumption.before(line); else card.append(line);
                }
                if (line.textContent !== reason) { line.textContent = reason; changed = true; }
            }
            gatherRecord(card);
            if (paintStatusText(card, current, recipientState(current.task_id))) changed = true;
            if (paintQuestionHead(card, current)) changed = true;
            // An accepted late answer whose delivery became unknown: Main's copy lets the owner
            // stop counting it as pending. Nothing is resent; the answer and its record stay.
            const removable = card.classList.contains('project-question-card') && unknownDeliveryRemovable({ ...current, state });
            let remove = card.querySelector('.chat-quiz-dismiss');
            if (removable && !remove) {
                remove = document.createElement('button');
                remove.type = 'button';
                remove.className = 'chat-quiz-dismiss btn btn-sm btn-default';
                remove.textContent = dismissQuestionWords();
                remove.addEventListener('click', () => submitOtherQuizAction(card, { action: 'dismiss' }));
                card.append(remove);
                changed = true;
            } else if (!removable && remove) {
                remove.remove();
                changed = true;
            }
            if (remove) remove.disabled = held(card);
            if (card.dataset.secretRequest === '1' && secretForms.sync(card, state, current)) changed = true;
            const buttons = card.querySelectorAll('.chat-quiz-option');
            buttons.forEach((btn, i) => {
                const chosen = state === 'answered' && answeredIndex !== null && i === answeredIndex;
                // On its own card the recorded choice is inert yet focusable, out of the tab order, so a Reply can
                // land on it; Main's copy, where none lands, keeps it disabled.
                const recorded = chosen && !mirrored;
                if (btn.disabled !== (!answerable && !recorded)) {
                    btn.disabled = !answerable && !recorded;
                    changed = true;
                }
                if (recorded && (btn.getAttribute('aria-disabled') !== 'true' || btn.tabIndex !== -1)) {
                    btn.setAttribute('aria-disabled', 'true'); btn.tabIndex = -1; changed = true;
                }
                if (btn.classList.contains('chosen') !== chosen) {
                    btn.classList.toggle('chosen', chosen);
                    changed = true;
                }
                if (paintChosenAnswer(btn, chosen)) changed = true;
            });
            // The owner's answer has no row of its own in the feed (DESIGN "Replies"): its row's address marks the
            // recorded choice, else the owner's words, else the recorded file outcome block. A Main copy of a Project's question never carries it.
            const address = !mirrored && state === 'answered' ? String(current.answer_row_address || '') : '';
            const answer = card.querySelector('.chat-quiz-answer');
            const files = card.querySelector('.chat-quiz-answer-files');
            const holder = address ? [...buttons].find((btn) => btn.classList.contains('chosen')) || answer || files : null;
            [...buttons, answer, files].forEach((node) => {
                if (node && node !== holder && node.dataset.rowAddress) { delete node.dataset.rowAddress; changed = true; }
            });
            if (holder && holder.dataset.rowAddress !== address) { holder.dataset.rowAddress = address; holder.tabIndex = -1; changed = true; }
            return changed;
        });
        submissions.settled(card);
        // Settling disables, removes or makes inert the control the owner used (an option, the ×): focus stays in
        // this card, on its question, rather than falling to the page or staying on a control that takes nothing.
        const active = document.activeElement;
        if (focused && (!card.contains?.(active) || active?.disabled || (settling && active?.getAttribute?.('aria-disabled') === 'true')))
            card.querySelector('.chat-quiz-question')?.focus?.({ preventScroll: true });
        if (mirrored && (state === 'answered' || state === 'closed')) settleMirror(mirror);
        if (written && isMain && !answerable && state !== 'unknown') onQuestionsChanged();
        return written;
    }

    // `requestedAt`: when history asked. Its row can carry the saved ask even when the current state was not read.
    // A live frame, a copy's repaint or an already observed detail result names none.
    function buildQuizCard(msg, mirror = null, requestedAt = undefined, replacing = null) {
        const freshAt = requestedAt === undefined ? msg[QUESTION_READ]?.at ?? Date.now()
            : msg.quiz?.state_verified === true ? requestedAt : undefined;
        const quiz = normalizeQuiz(msg);
        quiz.projectId = String(mirror?.row.project_id || projectId || '');  // where this card shows: a row can name a Project it only refers to
        // A Main mirror keeps its way to the Project even while its row cannot carry the whole
        // form yet: then it shows what is known and takes no answer (never a guessed one).
        const complete = Boolean(quiz.question) && quiz.optionsKnown;
        if (!quiz.quizId || !quiz.taskId || !(complete || mirror)) return null;
        const key = questionKey(quiz.taskId, quiz.quizId);
        // The question's own Project: one a canonical read already recorded stays; a Main copy's is its pointer's; a
        // private Presence question is Main's ('': its row names its work's Project only as a reference); else its
        // row's, else the Project room this card is drawn in. A later canonical read replaces a guess.
        const seen = observations.get(key);
        const contact = msg.presence_contact || msg.quiz?.presence_contact;
        const privateContact = Boolean(contact && String(contact.task_id) === quiz.taskId && contact.binding_id
            && contact.source_event_id);  // presence_owner_contact.private_main_contact
        const own = seen && Object.hasOwn(seen, 'project_id') ? null : mirror ? String(mirror.row.project_id || '')
            : privateContact ? '' : String(msg.project_id || projectId || '');
        const frame = { task_id: quiz.taskId, quiz_id: quiz.quizId, ...(own === null ? {} : { project_id: own }),
            state: quiz.state, ...quiz.waitRow, ...quiz.answerFields, ...(quiz.closedReason ? { closed_reason: quiz.closedReason } : {}) };
        const current = mirror?.needsValidation && !settledQuizState(quiz.state)
            ? { ...frame, state: 'unknown' } : observe(frame, false, requestedAt);
        quiz.state = current.state;
        quiz.answeredIndex = Number.isInteger(current.answered_index) ? current.answered_index : null;
        quiz.comment = current.comment || '';
        const wait = waitFacts(current);
        const existing = quizViews.get(key);
        if (existing) {
            if (quiz.comment) existing.dataset.ownerComment = quiz.comment;
            else if (Object.hasOwn(current, 'comment')) delete existing.dataset.ownerComment;
            if (quiz.closedReason) existing.dataset.closedReason = quiz.closedReason;
            syncQuestionMaterials(existing, quiz.materials, renderMaterial);
            if (!quiz.detailsUnavailable) {
                existing.querySelectorAll('.chat-quiz-option').forEach((button, index) => {
                    const detail = quiz.options[index]?.detail;
                    if (detail && !button.querySelector('.chat-quiz-option-detail')) {
                        const line = document.createElement('span');
                        line.className = 'chat-quiz-option-detail'; line.textContent = detail; button.append(line);
                    }
                    if (quiz.options[index]?.recommended === true) appendRecommendedBadge(button);
                });
                existing.querySelector('.chat-quiz-details-unavailable')?.remove();
            }
            if (!wait.waiting && ['open', 'unknown'].includes(quiz.state)) {
                // A missed timeout frame, or a wait the owner resumed by ordinary input:
                // reconciliation projects the closed wait too.
                const waiting = existing.querySelector('.chat-quiz-wait');
                if (waiting) { waiting.textContent = waitEndedText(existing.dataset.assumption || '');
                    waiting.classList.remove('chat-quiz-wait'); waiting.classList.add('chat-quiz-wait-ended'); }
            }
            stampQuestionRow(existing, msg);  // its history row or live frame arriving after a first show
            setCardState(existing, quiz.state, quiz.answeredIndex);
            if (!mirror && ANSWERABLE_QUIZ_STATES.includes(quiz.state)) trust(existing, freshAt);
            return null;
        }

        const card = document.createElement('div');
        card.className = mirror ? 'chat-quiz-card project-question-card' : 'chat-quiz-card';
        card.dataset.quizId = quiz.quizId;
        card.dataset.taskId = quiz.taskId;
        if (isMain && (!connected || mirror?.needsValidation)) card.dataset.authorityStale = '1';
        if (quiz.assumption) card.dataset.assumption = quiz.assumption;
        if (quiz.closedReason) card.dataset.closedReason = quiz.closedReason;
        quizViews.set(key, card);
        if (!mirror && ANSWERABLE_QUIZ_STATES.includes(quiz.state)) trust(card, freshAt);
        // The copy owns its card before the card's first settlement below: a form that arrives
        // already answered still starts the copy's countdown (setCardState -> settleMirror).
        if (mirror) mirror.card = card;

        const head = document.createElement('div');
        head.className = 'chat-quiz-head';
        const chip = document.createElement('span');
        chip.className = 'chat-quiz-chip';
        chip.textContent = questionChipWords();
        const status = document.createElement('span');
        status.className = 'chat-quiz-status';
        const statusLabel = document.createElement('span');
        statusLabel.className = 'chat-quiz-status-text';
        status.append(createStatusMark(document, 'chat-quiz-mark'), statusLabel);
        // One row in every room: the status describes the question, so it sits beside the chip, and the card's
        // quiet Close alone ends the row. Where the question comes from is the bubble's voice line (frameNode).
        const headEnd = document.createElement('span');
        headEnd.className = 'chat-quiz-head-end';
        head.append(chip, status, headEnd);
        card.append(head);

        // DRY with the chat surface (owner requirement): question and stake go
        // through the SAME sanitizing markdown pipeline as assistant bubbles,
        // so chat rendering improvements reach the card automatically.
        const question = document.createElement('div');
        question.className = 'chat-quiz-question';
        question.tabIndex = -1;
        if (!quiz.question) {
            card.dataset.textUnread = '1';
            question.textContent = unreadQuestionWords();
        } else if (mountMarkdown) mountMarkdown(question, quiz.question);
        else question.textContent = quiz.question;
        card.append(question);
        syncQuestionMaterials(card, quiz.materials, renderMaterial);

        if (quiz.stake) {
            const stake = document.createElement('div');
            stake.className = 'chat-quiz-stake';
            mountQuizStake(stake, quiz.stake, mountMarkdown);
            card.append(stake);
        }

        let commentField = null;
        // The raw field value is the answer (VERBATIM to the model); the
        // trimmed view only decides whether there IS one.
        const commentText = () => String((commentField && commentField.value) || '');

        const optionsBox = document.createElement('div');
        optionsBox.className = 'chat-quiz-options';
        (complete ? quiz.options : []).forEach((option, index) => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'chat-quiz-option';
            const [label, detail] = quizOptionWords(document, option);
            btn.append(label);
            if (option.recommended === true) appendRecommendedBadge(btn);
            if (detail) btn.append(detail);
            btn.addEventListener('click', () => {
                if (!ANSWERABLE_QUIZ_STATES.includes(card.dataset.state)) return;
                // A typed remark rides WITH the click: the owner picked this
                // option and said why, one answer, one request.
                submissions.submit(card, quiz, index, commentText());
            });
            optionsBox.append(btn);
        });
        if (complete && quiz.options.length) card.append(optionsBox);
        if (complete && quiz.options.length && quiz.detailsUnavailable) {
            const note = document.createElement('div');
            note.className = 'chat-quiz-stake chat-quiz-details-unavailable';
            note.textContent = questionDetailsUnavailableWords();
            card.append(note);
        }

        if (quiz.secretRequest) secretForms.mount(card, quiz);
        // A full withheld copy keeps the same geometry. setCardState disables the form until a current read
        // re-enables it, or gives its box to a recorded answer.
        else if (complete && (ANSWERABLE_QUIZ_STATES.includes(quiz.state) || (mirror?.needsValidation && quiz.state === 'unknown')))
            commentField = appendQuestionReplyControls(card, quiz, { onDomWrite,
                submit: text => submissions.submit(card, quiz, null, text),
                close: reason => submitOtherQuizAction(card, { action: 'close', reason }) });

        // The signature line: what the agent keeps doing while the owner has
        // not answered — and, once the card settles, the record of the path
        // it took by default.
        // A replayed row keeps only the closed bound once its required flag was dropped.
        const waitEnded = (quiz.waitForAnswer || Boolean(quiz.waitRow.wait_ended_at)) && !wait.waiting;
        if (quiz.assumption || quiz.waitForAnswer || waitEnded) {
            const assumption = document.createElement('div');
            assumption.className = 'chat-quiz-assumption';
            if (wait.waiting) assumption.classList.add('chat-quiz-wait');
            else if (waitEnded) assumption.classList.add('chat-quiz-wait-ended');
            assumption.textContent = wait.waiting
                ? tr('quiz.waiting_clause', 'Waiting for your answer; Stop and the task deadline still apply.')
                : (waitEnded ? waitEndedText(quiz.assumption) : fmt('Continuing meanwhile: {assumption}', { assumption: quiz.assumption }));
            card.append(assumption);
        }

        if (quiz.comment) card.dataset.ownerComment = quiz.comment;
        setCardState(card, quiz.state, quiz.answeredIndex);
        if (complete && !quiz.secretRequest) submissions.attach(card, quiz);
        // The bubble says who asks and when: a Main copy's Project reference joins its voice line beside
        // `Ouroboros` (the mirror's one addition to the Project form), and its time line is the time alone.
        const framed = replacing ? mirror.bubble : frameNode(msg, card, { voice: mirror ? [mirrorChip(mirror)] : [] });
        replacing?.replaceWith(card);
        cardBubbles.set(card, framed);
        stampQuestionRow(card, msg);
        const disposeMarkdown = enhanceMarkdown && mountMarkdown ? enhanceMarkdown(card) : null;
        if (mirror) mirror.disposeMarkdown = disposeMarkdown;
        return framed;
    }

    function setRoutingCardState(card, state, chosenIndex) {
        if (!card) return false;
        return onDomWrite(() => {
            let changed = card.dataset.state !== state;
            if (changed) card.dataset.state = state;
            const status = card.querySelector('.chat-quiz-status-text');
            const nextStatus = routingStatusWords(state);
            if (status && status.textContent !== nextStatus) {
                status.textContent = nextStatus;
                changed = true;
            }
            const view = { shape: 'dot', hue: ROUTING_MARK_HUES[state] || 'neutral' };
            if (paintStatusMark(card.querySelector('.chat-quiz-mark'), view)) changed = true;
            card.querySelectorAll('.chat-quiz-option').forEach((btn, i) => {
                const disabled = state !== 'open';
                const chosen = chosenIndex !== null && i === chosenIndex;
                if (btn.disabled !== disabled) {
                    btn.disabled = disabled;
                    changed = true;
                }
                if (btn.classList.contains('chosen') !== chosen) {
                    btn.classList.toggle('chosen', chosen);
                    changed = true;
                }
                if (paintChosenAnswer(btn, chosen && state === 'answered')) changed = true;
            });
            return changed;
        });
    }

    function confirmRouting(bubble, card, address, cmid, token, current) {
        if (lookSource.at === -Infinity) return null;
        if (!address) return Promise.resolve(null);
        return checkForPress(card, JSON.stringify([address, cmid, token]), current, async () => {
            const page = await apiClient.chatHistory({ chatId, around: address, limit: 1 });
            const anchor = page?.anchor;
            return anchor?.state === 'found' && anchor.row_address === address && page.messages?.find?.(message =>
                message.row_address === address && message.history_id === anchor.history_id && message.client_message_id === cmid);
        }, ({ chat_annotation: latest }) => routingOpen(latest, token) || (renderRoutingDecision(bubble, latest), false));
    }
    const routingOpen = (annotation, token) => annotation?.routing_token === token && annotation.status === 'needs_manual_target';

    async function submitRouting(bubble, card, cmid, token, index) {
        const address = bubble.dataset.rowAddress;
        const current = pressOwner(card, () => (feed ? feed.contains(bubble) : bubble.isConnected)
            && bubble.contains(card) && card.dataset.state === 'open' && card.dataset.routingToken === token
            && bubble.dataset.rowAddress === address && bubble.dataset.clientMessageId === cmid);
        if (card.dataset.pending || !current()) return;
        card.dataset.pending = '1';
        // Same idempotency discipline as the quiz card: ONE stable id per
        // card, replayed on retry, so the server latch never reads a retry
        // as a competing second click.
        if (!card.dataset.requestId) {
            card.dataset.requestId = (crypto.randomUUID && crypto.randomUUID()) || `r-${Date.now()}`;
        }
        try {
            const check = confirmRouting(bubble, card, address, cmid, token, current);
            const row = check ? await check : null;
            if (!current()) return;
            if (check) {
                if (!row) return void showToast(tr('routing.unchecked', 'Not routed: this choice could not be confirmed. Check the message and try again.'), 'error');
                if (!routingOpen(row.chat_annotation, token)) return;  // the recorded outcome has already been painted
            }
            card.dataset.pending = 'posted';  // from here only the host's live reopen (applyRoutingAck) replaces this card
            const res = await apiFetch('/api/decisions', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    request_id: card.dataset.requestId,
                    decision_id: `routing:${cmid}:${token}`,
                    option_index: index,
                }),
            });
            let body = null;
            try { body = res && res.json ? await res.json() : null; } catch (parseErr) { body = null; }
            if (res && res.ok) {
                const answered = body && Number.isInteger(body.answered_index) ? body.answered_index : index;
                setRoutingCardState(card, 'answered', answered);
                return;
            }
            checking.delete(card);
            const status = res ? res.status : 0;
            if (status === 503 && body?.error === 'dispatch_unconfirmed' && body.state === 'unconfirmed') {
                // The saved choice is queued, or may already have reached its reader. A live receipt can beat this response.
                if (current()) renderRoutingDecision(bubble, { action: 'route_decision',
                    status: body.reason === 'confirmation_timeout' ? 'dispatch_pending' : 'unconfirmed' });
                return;
            }
            if (status === 409 && body && body.state) {
                // Honest settlement: the body carries the TRUE state (another
                // click won, or a newer routing attempt superseded this card).
                setRoutingCardState(card,
                    body.state === 'open' ? 'open' : body.state,
                    Number.isInteger(body.answered_index) ? body.answered_index : null);
                const cause = tx(body.cause || body.reason || tr('routing.refused_generic', 'the destination refused this message'));
                showToast(body.state === 'open' ? fmt('Not routed: {cause} — pick again.', { cause })
                    : body.state === 'pending' ? tr('routing.another_choice_in_flight', 'Another choice is already being routed.')
                        : tr('routing.already_routed', 'This message was already routed.'), 'error');
                return;
            }
            showToast(fmt('Could not route the message ({status}) — try again.', { status: status || tr('routing.network_error', 'network error') }), 'error');
        } catch (err) {
            checking.delete(card);
            showToast(fmt('Could not route the message ({status}) — try again.', { status: tr('routing.network_error', 'network error') }), 'error');
        } finally {
            delete card.dataset.pending;
        }
    }

    function buildRoutingCard(bubble, cmid, token, options) {
        const card = document.createElement('div');
        card.className = 'chat-quiz-card chat-routing-card';
        card.dataset.routingToken = token;

        const head = document.createElement('div');
        head.className = 'chat-quiz-head';
        const chip = document.createElement('span');
        chip.className = 'chat-quiz-chip';
        chip.textContent = tr('routing.chip_route', 'Route');
        const status = document.createElement('span');
        status.className = 'chat-quiz-status';
        const statusLabel = document.createElement('span');
        statusLabel.className = 'chat-quiz-status-text';
        status.append(createStatusMark(document, 'chat-quiz-mark'), statusLabel);
        head.append(chip, status);
        card.append(head);

        const optionsBox = document.createElement('div');
        optionsBox.className = 'chat-quiz-options';
        const overflow = options.length > ROUTING_TOP_OPTIONS;
        options.forEach((option, index) => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'chat-quiz-option';
            if (overflow && index >= ROUTING_TOP_OPTIONS) btn.hidden = true;
            const label = document.createElement('span');
            label.className = 'chat-quiz-option-label';
            label.textContent = routingOptionLabel(option) || fmt('Option {n}', { n: index + 1 });
            btn.append(label);
            btn.addEventListener('click', () => {
                if (card.dataset.state !== 'open') return;
                submitRouting(bubble, card, cmid, token, index);
            });
            optionsBox.append(btn);
        });
        card.append(optionsBox);
        if (overflow) {
            const more = document.createElement('button');
            more.type = 'button';
            more.className = 'chat-quiz-more';
            more.textContent = fmt('Show all {n}', { n: options.length });
            more.addEventListener('click', () => onDomWrite(() => {
                optionsBox.querySelectorAll('.chat-quiz-option')
                    .forEach((btn) => { btn.hidden = false; });
                more.remove();
                return true;
            }));
            card.append(more);
        }
        setRoutingCardState(card, 'open', null);
        return card;
    }

    function renderRoutingDecision(bubble, annotation, reopened = false, readOrder = Infinity) {
        // ONE entry point for a user bubble's routing surface: the picker card for an actionable refusal, else the
        // plain ack line; a file the host could not attach keeps its own never-folded note beside either.
        if (!bubble || readOrder < routedAt.get(bubble)) return false;
        return onDomWrite(() => {
            const cmid = String(bubble.dataset.clientMessageId || '');
            const status = String((annotation && annotation.status) || '');
            const token = String((annotation && annotation.routing_token) || '');
            const options = Array.isArray(annotation && annotation.options) ? annotation.options : [];
            const actionable = status === 'needs_manual_target' && cmid && token
                && options.length > 0 && options.every((o) => o && typeof o === 'object');
            const picker = bubble.querySelector('.chat-routing-card');
            const outcome = paintAttachmentOutcome(bubble, annotation);
            if (!actionable) {
                // The picker gives its box to the receipt (holdSlot): at a rest it opens where that moves nothing read,
                // and shown it closes to the receipt first (closeSlot).
                const slot = picker ? holdSlot(picker) : null;
                picker?.remove();
                const noted = renderRoutingAnnotation(bubble, annotation, chatId);
                const note = slot && bubble.querySelector('.msg-routing-annotation');
                if (note) slot.append(note);
                return noted || Boolean(picker) || outcome;
            }
            // A picker the host asks for again stands at once, in a bubble whose earlier receipt opens with it.
            for (const slot of bubble.querySelectorAll('.chat-settle-slot')) openSlot(slot);
            const annotationChanged = bubble.querySelector('.msg-routing-annotation')
                ? renderRoutingAnnotation(bubble, null) : false;
            let card = picker;
            if (card && card.dataset.routingToken === token && !(reopened && card.dataset.pending === 'posted')) return annotationChanged || outcome;
            card?.remove();
            card = buildRoutingCard(bubble, cmid, token, options);
            const time = bubble.querySelector('.msg-time');
            if (time) time.before(card); else bubble.append(card);
            bubble.dataset.chatAnnotationStatus = status;
            return true;
        });
    }

    /**
     * One live routing receipt (`message_annotation`, the twin of its saved row) on the owner bubble it names, as a
     * reload paints it. `own`: the frame is this room's (`isMyThread`): the bubble is found by its room and id.
     * Otherwise only a Project applies it, and only to the bubble the host showed as exactly that message
     * (`foreignReceiptBubble`): no bubble is made, and this room's Sending is not touched. Main keeps its own rule
     * (`own` alone).
     */
    function applyRoutingAck(feed, frame, { own }) {
        const bubble = isRoutingAck(frame) && routingAckBubble(feed, frame, chatId, own);
        if (!bubble) return false;
        routedAt.set(bubble, nextRevisionOrder());
        const changed = renderRoutingDecision(bubble, frame, frame.action === 'route_decision');  // a reopen (#5691)
        if (isMain) reconcilePortalNotes(feed, bubble);
        return changed;
    }

    function applyQuizStateFrame(rootNode, frame, history = null) {
        // Live lifecycle update for an already-rendered card (WS "quiz_state"), or with `history` ({ requestedAt }) a
        // saved answer or closure record replayed beside its page: a full read of the question as of that read's start,
        // never a live fact. The card is found by identity, never appended: state changes must
        // not create a second card (the quiz frame dedupe is id+ts keyed).
        const quizId = String(frame && frame.quiz_id || '');
        const taskId = String(frame && frame.task_id || '');
        if (!quizId || !taskId || !rootNode) return false;
        const live = !history;
        // The production timeout frame says only `wait_for_answer:false`: that IS the
        // resumed wait, and as a live fact it outranks any snapshot that still waits.
        if (live && frame.wait_for_answer === false && frame.state === 'open')
            frame = { ...frame, owner_wait_state: 'resumed' };
        const key = questionKey(taskId, quizId);
        const mirror = mirrors.get(key);
        if (mirror) rememberMirror(mirror);
        const revokes = live && settledQuizState(frame.state || frame.quiz_state);
        frame = observe(frame, live, history?.requestedAt);
        if (mirror) {
            // A wait update paints lifecycle; only a live ask or a settlement orders form authority.
            if (revokes) Object.assign(mirror, { source: nowSource(), proof: null });
            return updateMirror(mirror, lifecycleOf(frame));
        }
        const card = quizViews.get(key);
        if (!card) return false;
        const index = Number.isInteger(frame.answered_index) ? frame.answered_index : null;
        // The owner's recorded free-text answer rides the frame (#471) so the
        // live card shows `Owner's answer:` exactly as the replayed card does.
        // Set only when present, never cleared by its absence: a later
        // lifecycle frame (expired/superseded) carries no comment.
        const comment = String(frame.comment || '');
        if (comment) card.dataset.ownerComment = comment;
        else if (Object.hasOwn(frame, 'comment')) delete card.dataset.ownerComment;
        let waitChanged = false;
        if (frame.wait_for_answer === false && frame.state === 'open') {
            // The bounded wait closed and the task resumed: the card stays open and
            // answerable, but it no longer says the task is waiting.
            const waiting = card.querySelector('.chat-quiz-wait');
            if (waiting) {
                waiting.textContent = waitEndedText(card.dataset.assumption || '');
                waiting.classList.remove('chat-quiz-wait');
                waiting.classList.add('chat-quiz-wait-ended');
                waitChanged = true;
            }
        }
        return setCardState(card, String(frame.state || ''), index) || waitChanged;
    }

    // A released node takes its views with it: a mirror's countdown and rendered markdown go too.
    function releaseViews(root) {
        dropSlots(root);
        for (const [key, card] of quizViews) if (root.contains(card)) { submissions.release(card); secretForms.release(card); quizViews.delete(key); }
        for (const view of [...mirrors.values()]) if (root.contains(view.bubble)) releaseMirror(view);
    }

    // The room calls this inside its passive locale write. Pending/unknown submissions and
    // protected forms own their own displayed status; only the retained lifecycle is ours.
    function resayQuestionStatuses(retained) {
        for (const card of quizViews.values()) {
            if (HEAD_ROWS.has(card) && !questionStatusIsLocal(card) && card.dataset.secretRequest !== '1') {
                paintStatusText(card, HEAD_ROWS.get(card), recipientState(card.dataset.taskId), retained);
            }
        }
    }

    // The owner looked away or back (chat.js: a hide, show, blur, focus; `broken`: the room left, its socket closed or
    // opened; here: something came over the room or left it): each question's next press reads it first (`confirmLook`);
    // nothing is read before, and forms, words and focus stay as they are. A Retry still waiting ends (quiz_submission `look`).
    function look(broken = false) {
        const source = nowSource(); source.at = Math.max(source.at, lookSource.at + 1); lookSource = source;
        if (broken) breaks += 1;
        submissions.look(broken);
    }
    const onCover = () => look();
    roomRoot?.addEventListener('ouro:room-covered', onCover);

    return { buildQuizCard, buildQuestionPointer, appendQuestionPointer, appendActivityQuestion, syncCurrentQuestions, observedQuestion, readQuestion, revealQuestion, addressQuestion, addressRow,
        setCardState, applyQuizStateFrame, renderRoutingDecision,
        // The room's card or Main's copy for this question, by identity (a hidden window keeps only its own changes).
        showsQuestion: (frame) => quizViews.has(questionKey(frame?.task_id, frame?.quiz_id)),
        look, applyRoutingAck, releaseViews, resayQuestionStatuses,
        // The instance's reconciled work state (work_status.reconcileWorkState): a question whose task is paused, or
        // resumed, says so at once; an answer still in flight keeps its own words until it settles.
        syncWorks(state) {
            recipientState = (taskId) => ({
                paused: memberPaused(state, taskId),
                expired: memberDeadlineExpired(state, taskId),
            });
            return onDomWrite(() => [...quizViews.values()].reduce((changed, card) => (HEAD_ROWS.has(card)
                && !questionStatusIsLocal(card)
                && paintStatusText(card, HEAD_ROWS.get(card), recipientState(card.dataset.taskId))) || changed, false));
        },
        setConnected(value) {
            connected = value;
            if (value || !isMain) return;  // reconnection alone is no census
            epoch += 1;
            questionIndex = undefined;
            detailReads.clear();
            for (const card of quizViews.values()) {
                card.dataset.authorityStale = '1';
                setCardState(card, card.dataset.state, null);
            }
            // every read in flight is void; its copy may read anew after the reopen
            for (const view of mirrors.values()) {
                Object.assign(view, { proof: null, needsValidation: true, revalidationFailed: true });
                view.revalidationPending = false;
                view.validationAtRest?.();
                view.validationAtRest = null;
            }
        },
        destroy() {
            disposed = true;
            roomRoot?.removeEventListener('ouro:room-covered', onCover);
            questionIndex = undefined;
            submissions.destroy();
            secretForms.dispose();
            for (const view of [...mirrors.values()]) releaseMirror(view);
            dropSlots();
            observations.clear(); quizViews.clear(); detailReads.clear();
        },
    };
}
