// Reviews A (owner 25.10, quiz answer A): the closed card's Reviews door opens flat rows named for what was
// reviewed; a row opens to one compact line per reviewer with Read into the document reader, and one Record facts
// disclosure keeps the exact record. Domain adapters own state and tone; this leaf only presents saved facts in
// the owner's words (review_record_card.js holds the one vocabulary), with tokens left to Record facts.
import { escapeHtmlAttr as escape, formatMsgTime } from './utils.js';
import { taskReviewSourceUrl, taskSkillReviewSourceUrl } from './api_client.js';
import {
    actorAnswered, actorUnread, landingWords, panelPoolHeader, panelPoolRecorded, planCountUnknown, reviewProgressWords, reviewStateWords, seatAdviser, seatCauseText, seatCostText, seatLimitText,
    seatOwed, seatStateView,
} from './review_record_card.js';
import { statusMarkHtml } from './status_mark.js';
import { planListUnread, planParticipantModels } from './plan_record_presentation.js';
import { fluentIcon } from './page_icons.js';
import { fmt, tx } from './i18n.js';
import { hostWords, noticeLine } from './host_notice_text.js';

const text = value => String(value ?? '').trim();
const list = value => (Array.isArray(value) ? value : []).filter(item => item && typeof item === 'object');
const findingCount = n => fmt(n === 1 ? '{n} finding' : '{n} findings', { n });
const shortSha = value => (/^[0-9a-f]{12,}$/i.test(text(value)) ? text(value).slice(0, 7) : text(value));
export const SURFACE_LABELS = {
    commit_gate: 'Code review', change: 'Code review', preflight: 'Pre-review', result: 'Result review', system: 'System review',
    plan: 'Plan', skill: 'Skill review', review_record: 'Review records', task_acceptance: 'Result review',
};
const GAP_WORDS = {
    missing: 'record missing', unreadable: 'record unreadable', projection_unreadable: 'record could not be shown',
    index_unavailable: 'review index unreadable',
};
const GROUP_WORDS = new Set([...Object.values(SURFACE_LABELS), 'Review', 'Plan review', 'Plan review · earlier plan', 'Review record unavailable']);
// The adapters' tones on the shared status sentence (`.ui-status[data-tone]`); live work draws the moving mark.
const STATUS_TONES = { done: 'ok', ok: 'ok', warn: 'warn', error: 'error' };
// A reviewer's panel opens below its head and turns its own chevron up (style.css); Read goes to the reader. Both
// are the set's glyphs, classed for their own motion; the record's facts fold with the shared caret.
const classed = (svg, className) => svg.replace('<svg ', `<svg class="${className}" `);
const CHEVRON = classed(fluentIcon('chevron-down', 14, 'regular'), 'review-chevron');
const CHEVRON_RIGHT = classed(fluentIcon('chevron-right', 12, 'regular'), 'review-chevron-right');
const FACTS_CARET = '<span class="ui-caret" aria-hidden="true"></span>';

export function writeReviewAnchorTitle(record) {
    record.reviewAnchorTitle = record.suggestedName ? '' : tx('Reviews');
    record.titleEl.textContent = record.suggestedName || record.reviewAnchorTitle;
}

// Repaint only the fallback this component installed, never an independently supplied title.
export function resayReviewAnchor(record) {
    if (record.reviewAnchor && !record.suggestedName && record.reviewAnchorTitle
        && record.titleEl?.textContent === record.reviewAnchorTitle) {
        writeReviewAnchorTitle(record);
    }
}

// Keep the exact inputs to noticeLine, excluding its raw diagnostics and the rest of the timeline row.
// Only a producer-stamped, unsigned System row may request this rendering.
export function reviewSummaryNotice(row) {
    if (!hostWords(row) || !row.notice?.code) return null;
    const { code, template, values, terms, parts, step, step_text, phrase, line: savedLine } = row.notice;
    if (!(template || parts?.length || savedLine)) return null;
    return { role: 'system', text: row.text ?? row.content, notice: { code, template, values, terms, parts, step, step_text, phrase, line: savedLine } };
}

/** One state: a status sentence (its dot and word) for a fact; live work is the moving mark beside its word. */
export function reviewStateMarkup(word, tone) {
    if (tone === 'working') {
        return `<span class="review-state" data-tone="working">${statusMarkHtml('', { shape: 'moving', hue: 'ink' })}`
            + `<span class="review-state-word">${escape(word)}</span></span>`;
    }
    return `<span class="review-state ui-status" data-tone="${STATUS_TONES[tone] || 'neutral'}">${escape(word)}</span>`;
}

const subjectOf = (panel) => {
    const subject = panel?.subject || {};
    return text(panel?.goal) || (subject.base && subject.head ? `${shortSha(subject.base)} → ${shortSha(subject.head)}` : '')
        || (text(subject.kind) === 'worktree' ? tx('working changes') : '');
};

export function reviewViews(groups) {
    return groups.flatMap(group => (group.surface === 'review_record' && group.attempts.length ? group.attempts.map((attempt) => {
        // The record's relation to the code that landed (owner 29.10, A): its head names an earlier version, its
        // opened row says the rest. An unreadable record says nothing about any commit.
        const landed = attempt.gap ? landingWords(null) : landingWords(attempt.panel, group.adoptions);
        return {
            ...group, id: `${group.id}:${attempt.id}`, attempts: [attempt], verdict: attempt.verdict, tone: attempt.tone,
            progress: attempt.progress || '', progressFacts: attempt.progressFacts, state: attempt.state,
            label: attempt.gap ? tx('Review record unavailable')
                : [tx(Object.hasOwn(SURFACE_LABELS, attempt.panel?.surface) ? SURFACE_LABELS[attempt.panel.surface] : 'Review'),
                    landed.earlier && tx('earlier version')].filter(Boolean).join(' · '),
            subject: attempt.gap ? '' : subjectOf(attempt.panel), landingLine: landed.line, authorReason: landed.reason,
        };
    }) : [group]));
}

const ledgerTally = (panel) => {
    if (planCountUnknown(panel)) return tx('answer count not established');
    const actors = list(panel.actors), counted = actors.filter(actor => !seatAdviser(actor));
    // A wave of advisers alone (Cyber Pro) tallies them as advisers: none of them is counted.
    const seats = counted.length || text(panel.surface) === 'preflight' ? counted : actors;
    const answered = seats.filter(actorAnswered).length;
    const owed = seats.filter(actor => seatOwed(actor, panel)).length;
    const unread = seats.filter(actorUnread).length;
    const unavailable = seats.length - answered - owed - unread;
    const key = seats !== counted && seats.length ? '{answered} of {total} advisers answered'
        : text(panel.surface) === 'preflight' || !counted.length ? '{answered} of {total} answered' : '{answered} of {total} counted answered';
    return [fmt(key, { answered, total: seats.length }), unread > 0 && fmt('{n} without a readable verdict', { n: unread }),
        unavailable > 0 && fmt('{n} unavailable', { n: unavailable }),
        owed && fmt('{n} awaiting', { n: owed })].filter(Boolean).join(' · ');
};

function stateWord(view) {
    if (view.progressFacts) return reviewProgressWords(view.progressFacts);
    const { holdingObjections, openObjections } = view;
    if (holdingObjections) return fmt(holdingObjections === 1 ? '{n} objection may hold' : '{n} objections may hold', { n: holdingObjections });
    if (openObjections) return fmt(openObjections === 1 ? '{n} open objection' : '{n} open objections', { n: openObjections });
    return reviewStateWords(view.progress || view.verdict
        || (view.lifecycleOnly && !['queued', 'running'].includes(view.state) ? 'review verdict unavailable' : view.state));
}

function headState(view) {
    const attempt = view.attempts.length === 1 ? view.attempts[0] : null;
    if (attempt?.gap) return { word: tx('could not be read'), tone: 'warn' };
    const status = text(view.lifecycleStatus).toLowerCase();
    const lifecycle = ['failed', 'error', 'interrupted', 'cancelled', 'timeout'].includes(status)
        ? ` · ${fmt('lifecycle {status}', { status })}` : '';
    return { word: `${stateWord(view)}${lifecycle}`, tone: view.tone };
}

function headMeta(view) {
    const attempts = view.attempts;
    const latest = attempts.at(-1);
    const when = formatMsgTime(text(latest?.timestamp))?.short || '';
    if (latest?.gap) return [tx(Object.hasOwn(GAP_WORDS, latest.gapReason) ? GAP_WORDS[latest.gapReason] : 'record unreadable'), when].filter(Boolean).join(' · ');
    if (latest?.panel) return [when, view.progress ? '' : ledgerTally(latest.panel)].filter(Boolean).join(' · ');
    const asks = attempts.filter(attempt => attempt.participants);
    if (view.surface === 'plan' && asks.length) {
        const seats = asks.reduce((total, attempt) => total + list(attempt.participants).length, 0);
        return [when, fmt(asks.length === 1 ? '{n} ask' : '{n} asks', { n: asks.length }),
            fmt(seats === 1 ? '{n} participant' : '{n} participants', { n: seats }), tx('nobody votes')].filter(Boolean).join(' · ');
    }
    return [when, view.countIsAuthoritative ? fmt(view.attemptCount === 1 ? '{n} attempt' : '{n} attempts', { n: view.attemptCount })
        : fmt('{n} shown', { n: attempts.length })].filter(Boolean).join(' · ');
}

function readButtons(sources, { owner, recordId, seatId, name, domain }) {
    const retained = list(sources).filter(source => source.status === 'retained' && text(source.sha256));
    return retained.map((source) => {
        const failure = source.role === 'failure';
        const twins = retained.filter(other => (other.role === 'failure') === failure).length > 1;
        const part = text(source.part).split(',').filter(Boolean).join(', ');
        const what = tx(failure ? 'failure note' : 'answer') + (twins && part ? ` (${part})` : '');
        const url = taskReviewSourceUrl(owner, recordId, seatId, { ...source, domain });
        return `<button type="button" class="review-read ui-hit-area" data-review-read-url="${escape(url)}" `
            + `data-review-read-name="${escape(`${name} · ${what}`)}" data-review-read-sha="${escape(source.sha256)}" `
            + `data-review-read-kind="${source.role === 'failure' ? 'text' : 'markdown'}" `
            + `aria-label="${escape(fmt('Read {name} {what}', { name, what }))}">${escape(retained.length === 1 ? tx('Read') : fmt('Read {what}', { what }))}${CHEVRON_RIGHT}</button>`;
    }).join('');
}

// `wrap` gives a line two lines before it is cut; a `whole` line is never cut, at any width.
function line({ sev = '', sevTone = 'neutral', by = '', words = '', wrap = false, whole = false, quiet = false }) {
    if (!words) return '';
    return `<p class="review-line${wrap ? ' review-line-wrap' : ''}${whole ? ' review-line-whole' : ''}${quiet ? ' review-line-quiet' : ''}">`
        + `${sev ? `<span class="review-sev" data-tone="${escape(sevTone)}">${escape(sev)}</span>` : ''}`
        + `${by ? `<span class="review-line-by">${escape(by)}: </span>` : ''}<span class="review-line-text">${escape(words)}</span></p>`;
}

function seatRow({ key, identity = '', name, note = '', role = '', state, said = '', meta = '', read = '' }) {
    const foot = said || meta || read;
    return `<div class="review-seat" data-review-opinion="${escape(key)}"><div class="review-seat-head">${identity}`
        + `<span class="review-seat-name">${escape(name)}</span>${note ? `<span class="review-seat-note">${escape(note)}</span>` : ''}`
        + `${role ? `<span class="review-seat-role">${escape(role)}</span>` : ''}${reviewStateMarkup(state.word, state.tone)}</div>`
        + `${foot ? `<div class="review-seat-line">${said}${meta ? `<span class="review-seat-meta">${escape(meta)}</span>` : ''}${read}</div>` : ''}</div>`;
}

// One reviewer's line: the critical finding first (or that it is only in the full answer), else the first
// note, else why there is no answer, in the engine's own words when it reported them. In a review Ouroboros
// itself stopped (`stopped`), a seat it never sent or whose outcome it lost adds no line of its own: the
// review's line says why. A seat that failed by itself still says what it recorded.
function ledgerSaid(actor, state, stopped = false) {
    const findings = list(actor.findings);
    const critical = findings.find(finding => text(finding.severity).toLowerCase() === 'critical');
    const criticalTotal = Object.values(actor.answers && typeof actor.answers === 'object' ? actor.answers : {})
        .reduce((total, answer) => total + (Number(answer?.critical) || 0), 0);
    const findingWords = finding => [text(finding.item || finding.title || finding.summary), text(finding.reason)].filter(Boolean).join(': ');
    if (actorAnswered(actor) && criticalTotal && !critical) {
        return line({ sev: tx('Critical'), sevTone: 'error', wrap: true,
            words: fmt('not among the {shown} the card keeps; it is in the full answer ({total}).', {
                shown: findingCount(findings.length), total: findingCount(state.findings),
            }) });
    }
    const first = critical || findings[0];
    if (first) return line({ sev: tx(critical ? 'Critical' : 'Note'), sevTone: critical ? 'error' : 'neutral', words: findingWords(first) || tx('Finding without a title.') });
    if (actorAnswered(actor)) {
        return line({ quiet: true, words: tx(text(actor.semantic_verdict).toUpperCase() === 'PASS' ? 'No finding reported.' : 'The answer is saved; it states no finding.') });
    }
    if (state.owed) return '';
    const cause = seatCauseText(actor);
    if (cause) return line({ by: tx(cause.by), words: cause.text, wrap: true });
    const unreached = ['not_dispatched', 'custody_lost'].includes(text(actor.operation_state)) || text(actor.transport_status) === 'not_dispatched';
    return stopped && unreached ? '' : line({ quiet: true, words: tx('No cause was recorded.') });
}

// A review Ouroboros itself could not complete (the record's `wave_failures`): one sentence in the owner's words
// leads the seats, Read opens the saved note whole with secrets masked; its code and words stay in Record facts.
function waveFailureLines(view, attempt) {
    const panel = attempt.panel;
    return list(panel.wave_failures).map((note, index) => `<div class="review-seat-line" data-review-wave-failure="${escape(`${attempt.id}:${index}`)}">`
        + line({ words: tx('Ouroboros could not complete this review; its note says which step failed.'), wrap: true })
        + readButtons(list([note.source]), { owner: view.presentationOwnerTaskId, recordId: text(panel.record_id),
            seatId: text(note.source?.seat_id), name: 'Ouroboros', domain: 'ledger' })
        + '</div>').join('');
}

function ledgerRows(view, attempt, format) {
    const panel = attempt.panel;
    const live = attempt.live === true && text(panel.record_state) === 'pending';
    const stopped = list(panel.wave_failures).length > 0;
    return waveFailureLines(view, attempt) + (list(panel.actors).map((actor) => {
        const state = seatStateView(actor, panel, { live });
        const observed = text(actor.observed_model || actor.model);
        const requested = text(actor.requested_model);
        // What ran is a fact of its own: a seat that ran and left no readable answer still names its executor
        // (`executions`, the record's own evidence), apart from a request nothing was observed running.
        const ran = list(actor.executions);
        const ranModel = observed ? '' : text(ran.find(execution => text(execution.model))?.model);
        const name = observed || ranModel || requested || text(actor.slot_id) || tx('Reviewer');
        const note = observed ? '' : tx(ranModel ? (state.owed || actorUnread(actor) ? 'ran' : 'ran · no readable answer')
            : ran.length ? (requested ? 'requested · ran, model not reported' : 'ran, model not reported')
                : (requested ? 'requested · not reported' : 'model not reported'));
        const sources = list(actor.sources);
        const answerSaved = sources.some(source => source.role === 'response' && source.status === 'retained' && text(source.sha256));
        // Rows a reviewer stated beside its verdict that the gate could not read: Read shows them.
        const uncounted = actorAnswered(actor) && Object.values(actor.answers || {}).reduce((n, answer) => n + (Number(answer?.uncounted) || 0), 0);
        const meta = [state.tone === 'error' && state.findings > 1 && findingCount(state.findings),
            actor.read_by_light === true && tx('verdict read by the Light model'),
            actor.author_wrote_to_it === true && tx('Ouroboros wrote to it during the review'),
            uncounted > 0 && fmt('{n} not counted', { n: uncounted }), seatLimitText(actor),
            actorAnswered(actor) && !answerSaved && tx('full text not saved')].filter(Boolean).join(' · ');
        return seatRow({
            key: `${attempt.id}:${text(actor.slot_id)}`, identity: format.executions?.(actor, { showModel: false }) || '',
            name, note,
            role: tx(text(panel.surface) === 'preflight' ? 'informational' : (seatAdviser(actor) ? 'adviser, not counted' : 'counted')),
            state, said: ledgerSaid(actor, state, stopped), meta,
            read: readButtons(sources, { owner: view.presentationOwnerTaskId, recordId: text(panel.record_id), seatId: text(actor.slot_id), name, domain: 'ledger' }),
        });
    }).join('') || `<p class="review-line review-line-quiet">${escape(tx('No reviewer answer is saved in this record.'))}</p>`);
}

// A Plan participant's standing comes from the host's fold of objections (`objections` on the ask); nobody votes.
function participantState(participant, objections, live) {
    const status = text(participant.status);
    if (status === 'pending') return { word: tx('awaiting'), tone: live ? 'working' : 'neutral' };
    if (status === 'not_dispatched') return { word: tx('not sent'), tone: 'warn' };
    if (status !== 'answered') return { word: tx('unavailable'), tone: 'warn' };
    if (objections === null || planListUnread(participant.reply)) return { word: tx('answered · objections not projected'), tone: 'neutral' };
    const mine = objections.filter(objection => objection.seat === text(participant.seat_id));
    const holding = mine.filter(objection => objection.holds).length;
    const withdrawn = Array.isArray(participant.reply?.withdrawn) ? participant.reply.withdrawn.length : 0;
    const tail = withdrawn ? ` · ${fmt('{n} withdrawn', { n: withdrawn })}` : '';
    if (holding) return { word: fmt(holding === 1 ? '{n} objection may hold' : '{n} objections may hold', { n: holding }) + tail, tone: 'warn' };
    if (mine.length) return { word: fmt(mine.length === 1 ? '{n} objection, never holds' : '{n} objections, never holds', { n: mine.length }) + tail, tone: 'neutral' };
    return { word: tx('answered, no objection') + tail, tone: 'ok' };
}

function planRows(view, attempt, format, live) {
    const objections = Array.isArray(attempt.objections) ? attempt.objections : null;
    const participants = list(attempt.participants);
    const answered = participants.filter(participant => participant.status === 'answered').length;
    const { planAsk } = attempt;
    const label = !planAsk ? attempt.label : planAsk.revision == null
        ? fmt('ask {id} · the reading of the request', { id: planAsk.id })
        : fmt('ask {id} · revision {n}', { id: planAsk.id, n: planAsk.revision });
    const head = `<p class="review-ask-line">${escape([label, attempt.summary ? `«${attempt.summary}»` : '',
        fmt('{answered} of {total} answered', { answered, total: participants.length })].filter(Boolean).join(' · '))}</p>`;
    // The adapter's one sentence when the evidence prepared for this ask is incomplete, read whole; which and why
    // stay in Record facts.
    return head + line({ words: text(attempt.evidenceNotice), whole: true }) + participants.map((participant) => {
        const seatId = text(participant.seat_id);
        const state = participantState(participant, objections, live);
        const mine = (objections || []).filter(objection => objection.seat === seatId);
        const standing = mine.find(objection => objection.holds) || mine[0];
        const reply = participant.reply || {};
        const cause = text(participant.error || participant.parse_error || participant.not_dispatched_reason);
        const said = standing
            ? line({ sev: tx(standing.holds ? 'May hold' : 'Never holds'), sevTone: standing.holds ? 'warn' : 'neutral', words: standing.text })
            : (text(reply.prose) ? line({ words: text(reply.prose) }) : (cause ? line({ words: cause, wrap: true }) : ''));
        const ref = participant.reply_ref?.ref || participant.reply_ref;
        const { observed, requested } = planParticipantModels(participant);
        const name = observed || requested || seatId || tx('Participant');
        const note = observed ? '' : tx(requested ? 'requested · not reported' : 'model not reported');
        return seatRow({
            key: `${attempt.id}:${seatId}`, identity: format.executions?.(participant, { showModel: false }) || '', name, note,
            role: tx(participant.owner_marked ? 'counts' : 'added — never holds'), state, said,
            meta: list(participant.capability_delta).some(delta => delta?.author_wrote_to_it) ? tx('Ouroboros wrote to it during the review') : '',
            read: readButtons(text(ref?.sha256) ? [{ role: 'response', part: '', status: 'retained', sha256: text(ref.sha256) }] : [],
                { owner: view.presentationOwnerTaskId, recordId: text(attempt.id).replace(/^ask:/, ''), seatId,
                    name: note ? `${name} (${note})` : name, domain: 'plan' }),
        });
    }).join('');
}

// Use only structural fields the adapters set, never parse a saved title for embedded values.
function attemptDisplayLabel(attempt) {
    if (attempt.surface === 'skill') {
        if (attempt.pageOrdinalLabel) return fmt('attempt {n}', { n: attempt.ordinal + 1 });
        const { round, snapshotAttempt } = attempt;
        if (round != null || snapshotAttempt != null) return [round != null && fmt('round {n}', { n: round }),
            snapshotAttempt != null && fmt('attempt {n}', { n: snapshotAttempt })].filter(Boolean).join(' · ');
    }
    if (attempt.panelLabel) return fmt(attempt.lateSettlement ? 'panel {id} · settled after the task ended' : 'panel {id}', { id: attempt.panelLabel });
    if (attempt.waveNumber != null) return fmt('wave {n}', { n: attempt.waveNumber });
    if (attempt.currentAttemptLabel) return tx('current attempt');
    return attempt.label;
}

// Plan waves, task-acceptance panels and skill attempts stored before the ledger keep one row per attempt;
// their normalized saved detail is labelled as such, never as an original reviewer transcript.
function attemptRow(view, attempt, format) {
    const ref = attempt.detailRef;
    let read = '';
    let meta = '';
    if (ref?.surface === 'skill' && text(ref.skill) && text(ref.recordId || ref.jobId)) {
        // The task that ran the review owns its saved text; the server also accepts the presenting owner.
        const owner = text(attempt.initiatorTaskId) || text(view.initiatorTaskId) || view.presentationOwnerTaskId;
        const url = taskSkillReviewSourceUrl(owner, text(ref.recordId || ref.jobId), ref.skill);
        read = `<button type="button" class="review-read ui-hit-area" data-review-read-url="${escape(url)}" data-review-read-name="${escape(fmt('{skill} · saved skill review', { skill: ref.skill }))}" `
            + `aria-label="${escape(fmt('Read the saved skill review of {skill}', { skill: ref.skill }))}">${escape(tx('Read saved review'))}${CHEVRON_RIGHT}</button>`;
    } else if (ref?.surface === 'task_acceptance') {
        if (text(ref.url)) {
            read = `<button type="button" class="review-read ui-hit-area" data-review-read-url="${escape(ref.url)}" data-review-read-name="${escape(tx('Saved applied review'))}" `
                + `aria-label="${escape(tx('Read the saved applied review'))}">${escape(tx('Read saved applied review'))}${CHEVRON_RIGHT}</button>`;
        } else if (!text(attempt.id).startsWith('acceptance-incident:')) meta = tx('full applied review unavailable');
    }
    const initiator = attempt.initiatorTaskId && attempt.initiatorTaskId !== view.presentationOwnerTaskId && attempt.initiatorTaskId !== view.initiatorTaskId
        ? fmt('Initiated by task {id}', { id: attempt.initiatorTaskId }) : '';
    const attemptState = { word: stateWord(attempt), tone: attempt.tone };
    const words = noticeLine(attempt.summaryNotice) || (attempt.summaryFallback ? tx('Review verdict unavailable.') : text(attempt.summary));
    return seatRow({
        key: `${view.id}:${attempt.id}`, identity: format.executions?.(attempt) || '', name: attemptDisplayLabel(attempt),
        note: [formatMsgTime(text(attempt.timestamp))?.short, attempt.superseded && tx('superseded'), attempt.replayed && tx('replay'),
            attempt.revised && tx('revised snapshot')].filter(Boolean).join(' · '),
        state: attemptState, said: line({ words, wrap: true })
            + (initiator ? line({ quiet: true, words: initiator }) : ''),
        meta, read,
    });
}

// Record facts: every saved line as a labelled list (label → value), the record's tokens and identifiers kept.
function factRows(block) {
    const rows = [];
    for (const raw of String(block || '').split('\n')) {
        if (!raw.trim()) continue;
        if (/^\s/.test(raw) && rows.length) { rows.at(-1)[1] += `\n${raw.trim()}`; continue; }
        const value = raw.trim();
        const cut = value.indexOf(': ');
        if (value === 'Cost unavailable') rows.push(['Cost', 'unavailable']);
        else if (cut > 0 && cut <= 60) rows.push([value.slice(0, cut), value.slice(cut + 2)]);
        else rows.push(['', value]);
    }
    return rows;
}

const describe = value => (value && typeof value === 'object'
    ? Object.entries(value).filter(([, item]) => item !== '' && item !== null && item !== undefined)
        .map(([key, item]) => `${key}=${typeof item === 'object' ? JSON.stringify(item) : String(item)}`).join(' · ')
    : text(value));

// Only UI-built record headers are translated. Dedupe keys stay English and the raw evidence parser stays literal.
const fact = (header, value) => [header, value, tx(header)];

function ledgerFacts(attempt) {
    const panel = attempt.panel;
    const id = text(panel.record_id);
    const rows = [fact('Record', panel.revision != null && panel.revision !== '' ? fmt('{id} · revision {revision}', { id, revision: panel.revision }) : id),
        fact('Wave', text(panel.review_wave_id)), fact('Reviewed', [text(panel.goal), describe(panel.subject)].filter(Boolean).join(' · ')),
        fact('Saved', formatMsgTime(text(panel.ts))?.full || text(panel.ts)), fact('Verdict', [text(panel.aggregate_signal), text(panel.reason)].filter(Boolean).join(' · '))];
    // What landed under this record, each with the decision that governed it and its whole reason (the opened
    // row's reason may be cut); older landings past the panel's bound stay in the record it names.
    for (const landing of list(panel.commit_landings)) {
        rows.push(fact('Committed', describe({ commit: landing.commit_sha, tree: landing.tree_sha, parent: landing.parent_sha,
            reviewed_subject: landing.reviewed_subject, author_subject: landing.author_subject,
            author_disposition: landing.author_disposition, recorded_at: landing.recorded_at })), fact('Author reason', text(landing.author_reason)));
    }
    const omitted = Number(panel.commit_landings_omitted) || 0;
    if (omitted > 0) rows.push(fact('Earlier landings', fmt('{n} not shown · {source}', { n: omitted, source: text(panel.source_ref?.path) || tx('in the record') })));
    const decided = panel.author_decision && typeof panel.author_decision === 'object' ? panel.author_decision : null;
    if (decided) {
        rows.push(fact('Author decision', describe({ disposition: decided.disposition, reviewer_signal: decided.reviewer_signal,
            enforcement: decided.enforcement, subject: decided.subject_hash, recorded_at: decided.recorded_at })),
        fact('Author reason', text(decided.rationale)));
    }
    rows.push(...factRows(attempt.detailText));
    for (const note of list(panel.wave_failures)) {
        const source = note.source && typeof note.source === 'object' ? note.source : {};
        rows.push(fact('Saved wave failure note', describe({ status: source.status, sha256: source.sha256, size: source.size, chars: source.chars })));
    }
    // A pool-era record prints each seat's cost in its reviewer line; an earlier one says it here.
    const pooled = text(panel.surface) !== 'preflight' && panelPoolRecorded(panel.panel_facts);
    for (const actor of list(panel.actors)) {
        const seat = text(actor.slot_id) || '?';
        // A seat that ran without a readable answer keeps what ran beside what was asked; an answered seat's is its observed model.
        const ran = text(actor.observed_model) ? '' : list(actor.executions).map(execution => [text(execution.kind), text(execution.harness_id),
            text(execution.model) || 'model not reported'].filter(Boolean).join(' ')).join(', ');
        rows.push([`Reviewer ${seat} model`, `requested ${text(actor.requested_model) || 'not recorded'}${ran ? ` · ran ${ran}` : ''} · observed ${text(actor.observed_model) || 'not reported'}`,
            fmt('Reviewer {seat} model', { seat })]);
        if (!pooled && actor.cost && typeof actor.cost === 'object') rows.push([`Reviewer ${seat} cost`, seatCostText(actor.cost), fmt('Reviewer {seat} cost', { seat })]);
        const failure = describe(Object.fromEntries(['failure_code', 'http_status', 'reset_at', 'operation_state', 'reported_cause']
            .map(key => [key, actor[key]]).filter(([, value]) => value !== undefined)));
        if (failure) rows.push([`Reviewer ${seat} failure`, failure, fmt('Reviewer {seat} failure', { seat })]);
        if (actor.failure_details && typeof actor.failure_details === 'object') rows.push([`Reviewer ${seat} failure details`, describe(actor.failure_details), fmt('Reviewer {seat} failure details', { seat })]);
        for (const source of list(actor.sources)) {
            rows.push([`Reviewer ${seat} saved ${source.role === 'failure' ? 'failure note' : 'answer'}`,
                describe({ part: source.part, status: source.status, sha256: source.sha256, size: source.size, chars: source.chars }),
                fmt(source.role === 'failure' ? 'Reviewer {seat} saved failure note' : 'Reviewer {seat} saved answer', { seat })]);
        }
    }
    return rows;
}

function participantFacts(attempt) {
    return list(attempt.participants).flatMap((participant) => {
        const seat = text(participant.seat_id) || '?';
        const ref = participant.reply_ref?.ref || participant.reply_ref;
        const executions = [...list(participant.executions), ...(participant.execution ? [participant.execution] : [])];
        const { observed, requested, legacy } = planParticipantModels(participant);
        const rows = [[`Participant ${seat}`, describe({ status: participant.status, observed_model: observed || 'not reported',
            requested_model: requested, saved_label: legacy, reply_sha256: ref?.sha256 }), fmt('Participant {seat}', { seat })]];
        for (const objection of Array.isArray(participant.reply?.objections) ? participant.reply.objections : []) {
            const id = text(objection?.id) || '?';
            rows.push([`Objection ${seat}/${id}`, typeof objection === 'object' ? text(objection.text) : text(objection), fmt('Objection {seat}/{id}', { seat, id })]);
        }
        for (const withdrawn of Array.isArray(participant.reply?.withdrawn) ? participant.reply.withdrawn : []) {
            rows.push([`Withdrawn by ${seat}`, typeof withdrawn === 'object' ? describe(withdrawn) : text(withdrawn), fmt('Withdrawn by {seat}', { seat })]);
        }
        if (executions.length) rows.push([`Participant ${seat} executed`, executions.map(describe).join(' | '), fmt('Participant {seat} executed', { seat })]);
        return rows;
    });
}

function recordFacts(view) {
    const rows = [];
    for (const attempt of view.attempts) {
        if (attempt.panel) rows.push(...ledgerFacts(attempt));
        else rows.push(...factRows(attempt.detailText || attempt.summary));
        if (attempt.participants) rows.push(...participantFacts(attempt));
    }
    if (view.authorDecisionText) {
        const [decision, ...rest] = factRows(`Author decision: ${view.authorDecisionText}`);
        if (decision) rows.push(fact('Author decision', decision[1]), ...rest);
    }
    const seen = new Set();
    const shown = rows.filter(([label, value]) => {
        const key = `${label}\u0000${value}`;
        if (!text(value) || seen.has(key)) return false;
        seen.add(key);
        return true;
    });
    const items = shown.map(([label, value, localized]) => (label
        ? `<dt>${escape(localized ?? label)}</dt><dd>${escape(value)}</dd>` : `<dd class="review-facts-note">${escape(value)}</dd>`)).join('');
    const title = escape(tx('Record facts'));
    return `<details class="review-facts" data-review-facts="${escape(view.id)}"><summary class="review-facts-summary">${FACTS_CARET}${title}</summary>`
        + `<div class="review-facts-body scroll-fade-y" data-review-attempt-detail="${escape(view.id)}:facts" tabindex="0" role="group" aria-label="${title}">`
        + `<dl class="review-facts-list">${items || `<dd class="review-facts-note">${escape(tx('No saved detail.'))}</dd>`}</dl></div></details>`;
}

function panelLine(view) {
    const panel = view.attempts.length === 1 ? view.attempts[0].panel : null;
    if (panel && text(panel.surface) !== 'preflight' && panelPoolRecorded(panel.panel_facts)) return panelPoolHeader(panel, { localized: true });
    if (view.surface === 'plan' && view.attempts.some(attempt => attempt.participants)) {
        return tx('Nobody votes on a plan: an objection stands until the participant who raised it withdraws it.');
    }
    return '';
}

function checkBody(view, format) {
    const attempt = view.attempts.length === 1 ? view.attempts[0] : null;
    if (attempt?.gap) {
        return `<div class="review-seats">${line({ words: tx(attempt.summary), wrap: true })}</div><div class="review-check-foot">${recordFacts(view)}</div>`;
    }
    const live = text(view.state) === 'running';
    const rows = view.attempts.map((item) => {
        const key = `${view.id}:${item.id}`;
        let body;
        if (item.panel) body = ledgerRows(view, item, format);
        else if (item.participants) body = planRows(view, item, format, live);
        else if (view.surface === 'plan' && text(item.id).startsWith('revision:')) return '';
        else body = attemptRow(view, item, format);
        return `<div class="review-attempt" data-review-attempt="${escape(key)}">${body}</div>`;
    }).join('');
    const notes = [
        view.warning ? `<p class="review-warning ui-status" data-tone="warn">${escape(view.warning)}</p>` : '',
        view.initiatorTaskId && view.initiatorTaskId !== view.presentationOwnerTaskId ? line({ quiet: true, words: fmt('Initiated by task {id}', { id: view.initiatorTaskId }) }) : '',
        // The decision's own first clause (`Author finish: partial`) stays in view; its hashes and signals are facts.
        view.authorDecisionText ? `<p class="review-line review-line-quiet" data-review-author-decision><span class="review-line-text">${escape(view.authorDecisionText.split(' · ')[0])}</span></p>` : '',
    ].join('');
    const lead = panelLine(view);
    // The record's relation to the landed code leads the seats in body ink and is never cut; then the author's
    // own reason, quiet and attributed, at most two lines, Record facts keeping the whole reason.
    const landed = view.landingLine ? `<div class="review-landing" data-review-landing>${line({ words: view.landingLine, whole: true })}`
        + `${line({ by: tx('Reason'), words: view.authorReason, wrap: true, quiet: true })}</div>` : '';
    return `${notes}<div class="review-seats">${landed}${rows}</div><div class="review-check-foot">${lead ? `<span class="review-check-line">${escape(lead)}</span>` : ''}${recordFacts(view)}</div>`;
}

export function renderOpinionReviews(groups, disclosure, format = {}) {
    const views = reviewViews(groups);
    const active = views.some(view => ['queued', 'running'].includes(view.state));
    const errors = disclosure.hydrateStatus === 'error';
    const loading = disclosure.hydrateStatus === 'loading';
    if (!views.length && !errors && !disclosure.hadHydrateError) return '';
    const open = disclosure.sectionExpanded === true;
    const checks = views.map((view) => {
        const expanded = disclosure.expandedGroups?.has(view.id) === true;
        const state = headState(view);
        const meta = headMeta(view);
        const label = view.surface !== 'review_record' && GROUP_WORDS.has(view.label) ? tx(view.label) : view.label;
        const subject = [label, view.planRevision == null ? view.subject : fmt('revision {n}', { n: view.planRevision })].filter(Boolean).join(' · ');
        return `<article class="chat-review-group review-check" data-review-group="${escape(view.id)}" data-open="${expanded ? '1' : '0'}">`
            + `<button type="button" class="review-check-head" data-review-group-toggle="${escape(view.id)}" aria-expanded="${expanded ? 'true' : 'false'}">`
            + `<span class="review-check-subject">${escape(subject)}</span>${reviewStateMarkup(state.word, state.tone)}${CHEVRON}`
            + `${meta ? `<span class="review-check-meta">${escape(meta)}</span>` : ''}</button>`
            + `<div class="chat-review-attempts review-check-body"${expanded ? '' : ' hidden'}>${checkBody(view, format)}</div></article>`;
    }).join('');
    const history = disclosure.historyTask && disclosure.historyMore
        ? `<div class="review-history"><span class="review-history-text">${escape(tx(disclosure.historyCertain === false
            ? 'Earlier reviews may be outside this view' : 'Earlier reviews outside this view'))}</span>`
            + `<button type="button" class="review-read ui-hit-area" data-review-history${disclosure.historyLoading ? ' disabled' : ''}>${escape(tx(disclosure.historyLoading ? 'Loading…' : 'Read earlier reviews'))}</button>`
            + `${disclosure.historyError ? `<span class="review-history-error" role="alert">${escape(tx('Earlier reviews could not be read.'))}</span>` : ''}</div>` : '';
    const status = loading
        ? `<div class="review-hydrate" data-review-hydrate-status role="status"><span class="review-hydrate-text">${escape(tx('Loading review details…'))}</span></div>`
        : errors ? `<div class="review-hydrate" data-review-hydrate-status role="alert"><span class="review-hydrate-text ui-status" data-tone="warn">${escape(tx('Review details failed to refresh — shown data may be incomplete.'))}</span>`
            + `<button type="button" class="review-read ui-hit-area" data-review-hydrate-retry>${escape(tx('Retry read'))}</button></div>` : '';
    return `<section class="chat-live-reviews" data-review-section data-expanded="${open ? '1' : '0'}"${errors || (loading && disclosure.hadHydrateError) ? ' data-review-hydrate-visible="1"' : ''}>`
        + `${status}<div class="chat-review-groups review-checks"${open ? '' : ' hidden'}>${checks}${history}`
        + `${active ? `<span class="sr-only">${escape(tx('Review in progress'))}</span>` : ''}</div></section>`;
}
