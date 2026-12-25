/**
 * Skill Review chat cards (node-tested).
 *
 * Since a776639f the producer writes ONE compact reference line per review
 * terminal into chat.jsonl; the full evidence lives in the skill's review
 * ledger record (rows of an earlier version: its review_history.jsonl). Rows
 * carrying the exact reference (skill + record_id, or job_id for rows of an
 * earlier version) lazily fetch the server-rendered block from
 * GET /api/skills/{skill}/review-history/{record_id | job_id}; rows without
 * it (legacy full-text rows) keep local expansion of their own text. A reused
 * review carries a fresh job id but the retained record, so the record id is
 * the reference the reader resolves.
 */

/** The id the detail route resolves: the ledger record when the row names one, else the lifecycle job. */
function detailId(ref) {
    return ref.recordId || ref.jobId;
}

import { apiFetch } from './api_client.js';
import { escapeHtmlAttr, renderMarkdown } from './utils.js';
import { hostNoticeDisplayText } from './host_notice_text.js';
import { bindScrollFade } from './scroll_fade.js';
import { fmt, tr, tx, withPassiveLookups } from './i18n.js';
import { writeTextInPlace } from './selection_lifecycle.js';

const writeDirectly = (mutate) => mutate();
const detailErrors = new WeakMap();
const loadingWords = () => tx('Loading review details…');
const errorWords = error => fmt('Review details unavailable ({error}).', { error });
const retryWords = () => tx('Retry');
const costWords = () => tx('Cost unavailable');

/** The mounted detail's state and controls belong to the disclosure. Reword just their labels. */
export function resaySkillReviewDetail(full) {
    withPassiveLookups(() => {
        const say = (selector, words) => {
            const node = full.querySelector(selector);
            if (node) writeTextInPlace(node, words());
        };
        if (full.dataset.state === 'loading') say('.skill-review-loading', loadingWords);
        else if (full.dataset.state === 'error' && detailErrors.has(full)) {
            say('.skill-review-error-text', () => errorWords(detailErrors.get(full)));
            say('[data-skill-review-retry]', retryWords);
            say('.skill-review-cost-unavailable', costWords);
        }
    });
}

/** The disclosure's one control, said for the state it leads to (a passive resay reports no miss). */
export const skillReviewToggleWords = (expanded, options = {}) =>
    tx(expanded ? 'Hide review' : 'Show review', '', options);

// escapeHtmlAttr (pure string, node-safe) is used for text content too:
// over-escaping quotes renders identically in the browser.

export function summarizeSkillReviewMessage(text) {
    const raw = String(text || '');
    const lines = raw.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
    const headline = hostNoticeDisplayText(lines[0] || 'Skill review', 'skill_review');
    const hashLine = lines.find((line) => line.startsWith('content_hash=')) || '';
    const reviewersLine = lines.find((line) => line.startsWith('Reviewers:')) || '';
    const findingsLine = lines.find((line) => /^##\s+Findings/.test(line)) || '';
    const meta = [hashLine, reviewersLine.replace(/^Reviewers:\s*/, ''), findingsLine.replace(/^##\s*/, '')]
        .filter(Boolean)
        .map((line) => escapeHtmlAttr(line.length > 140 ? `${line.slice(0, 137)}...` : line))
        .join(' · ');
    return {
        headline: escapeHtmlAttr(headline.replace(/^#+\s*/, '')),
        meta,
    };
}

export function renderSkillReviewDisclosure(text, ref = null, deps = {}) {
    const render = deps.render || renderMarkdown;
    const summary = summarizeSkillReviewMessage(text);
    const jobRef = ref && ref.skill && ref.jobId ? ref : null;
    const refAttrs = jobRef
        ? ` data-skill-review-skill="${escapeHtmlAttr(jobRef.skill)}" data-skill-review-job="${escapeHtmlAttr(jobRef.jobId)}"`
            + (jobRef.recordId ? ` data-skill-review-record="${escapeHtmlAttr(jobRef.recordId)}"` : '')
        : '';
    return `
        <div class="skill-review-disclosure" data-skill-review-disclosure data-expanded="0"${refAttrs}>
            <button type="button" class="skill-review-summary-button" data-skill-review-toggle aria-expanded="false">
                <span class="skill-review-summary-main">${summary.headline}</span>
                <span class="skill-review-summary-side">
                    <span class="skill-review-meta">${summary.meta}</span>
                    <span class="skill-review-toggle-label">${escapeHtmlAttr(skillReviewToggleWords(false))}</span>
                </span>
            </button>
            <div class="skill-review-full scroll-fade-y" data-skill-review-full data-chat-markdown-enhanced="1" hidden>${jobRef ? '' : render(hostNoticeDisplayText(text, 'skill_review'))}</div>
        </div>
    `;
}

/**
 * Fill a reference row's detail container from
 * GET /api/skills/{skill}/review-history/{job_id}. States ride
 * `full.dataset.state`: '' (idle) → 'loading' → 'loaded' | 'error'. Nested
 * Reviews may provide a keyed per-instance store so an immutable exact-job
 * read, including its in-flight promise, survives DOM replacement. Retry
 * explicitly replaces an error entry. Errors stay honest and inline.
 */
function detailStoreKey(ref) {
    // The request names the record (detailId), but one cache entry belongs to one lifecycle job: a record is
    // still open while its wave runs, so a later job that collected it must read it again, not inherit the
    // earlier job's pending detail.
    return `${ref.skill}\u0000${ref.jobId}${ref.recordId ? `\u0000${ref.recordId}` : ''}`;
}

async function responseJson(resp) {
    try {
        return await resp.json();
    } catch {
        return null;
    }
}

function renderDetailState(full, entry, render, onDomWrite = writeDirectly) {
    if (!full || !entry) return false;
    return onDomWrite(() => {
        full.dataset.state = entry.state;
        if (entry.state === 'error') detailErrors.set(full, entry.error);
        else detailErrors.delete(full);
        // Every state this renderer writes is HTML (a status div or rendered
        // markdown), never authored plain text: opt the node out of the chat
        // bubble's pre-wrap so block markup does not gain a blank line per
        // source newline. Host-owned marker, same attribute the chat bubble uses.
        full.dataset.chatMarkdownEnhanced = '1';
        full.setAttribute?.('aria-busy', entry.state === 'loading' ? 'true' : 'false');
        if (entry.state === 'loading') {
            full.innerHTML = `<div class="skill-review-loading" role="status" aria-live="polite">${escapeHtmlAttr(loadingWords())}</div>`;
        } else if (entry.state === 'loaded') {
            full.innerHTML = render(hostNoticeDisplayText(entry.markdown, 'skill_review'));
        } else if (entry.state === 'error') {
            full.innerHTML = `<div class="skill-review-error" role="status" aria-live="polite"><span class="skill-review-error-text">${escapeHtmlAttr(errorWords(entry.error))}</span> `
                + (entry.retryable
                    ? `<button type="button" class="btn btn-default btn-sm" data-skill-review-retry>${escapeHtmlAttr(retryWords())}</button>`
                    : '')
                + `</div><div class="skill-review-cost-unavailable">${escapeHtmlAttr(costWords())}</div>`;
        }
        return true;
    });
}

function renderDetailStateIfChanged(full, entry, render, onDomWrite = writeDirectly) {
    if (!full || !entry || full.dataset.state === entry.state) return false;
    return renderDetailState(full, entry, render, onDomWrite);
}

// The per-instance store keeps heavy rendered markdown per exact job, so it
// is trimmed FIFO past this many entries (issue #135).
export const SKILL_REVIEW_DETAIL_CAP = 200;
export async function loadSkillReviewDetail(full, ref, deps = {}) {
    const fetchImpl = deps.fetchImpl || apiFetch;
    const render = deps.render || renderMarkdown;
    const onDomWrite = deps.onDomWrite || writeDirectly;
    const store = deps.store instanceof Map ? deps.store : null;
    if (!full || !ref || !ref.skill || !ref.jobId) return '';
    const cacheKey = detailStoreKey(ref);
    let entry = store?.get(cacheKey) || null;
    if (deps.retry === true && entry?.state === 'error' && entry.retryable !== false) {
        entry = null;
        store?.delete(cacheKey);
    }
    if (entry) {
        // A keyed Reviews reconcile deliberately keeps a live detail node,
        // including its markdown descendants, selection and scroll position.
        // Repainting a cache hit would replace that user-owned DOM on every
        // unrelated review update. Paint only when this node has not reached
        // the cached state yet; an explicit retry remains the only forced
        // rewrite path.
        renderDetailStateIfChanged(full, entry, render, onDomWrite);
        if (entry.state === 'loading' && entry.promise) {
            await entry.promise;
            renderDetailStateIfChanged(full, entry, render, onDomWrite);
        }
        return entry.state;
    }
    if (full.dataset.state === 'loading' || full.dataset.state === 'loaded') {
        return full.dataset.state;
    }
    entry = {
        state: 'loading', markdown: '', error: '', promise: null,
        retryable: true,
    };
    store?.set(cacheKey, entry);
    while (store?.size > SKILL_REVIEW_DETAIL_CAP) store.delete(store.keys().next().value);
    renderDetailState(full, entry, render, onDomWrite);
    entry.promise = (async () => {
        try {
            const url = `/api/skills/${encodeURIComponent(ref.skill)}/review-history/${encodeURIComponent(detailId(ref))}`;
            const resp = await fetchImpl(url, { cache: 'no-store' });
            const data = await responseJson(resp);
            if (!resp.ok) {
                const detail = String(data?.error || data?.detail || '').trim();
                const error = new Error(`HTTP ${resp.status}${detail ? `: ${detail}` : ''}`);
                error.retryable = Number(resp.status) !== 404;
                throw error;
            }
            const markdown = String(data?.markdown || '');
            if (!markdown) throw new Error('empty review detail');
            entry.markdown = markdown;
            entry.state = 'loaded';
        } catch (err) {
            entry.error = String(err?.message || err);
            entry.retryable = err?.retryable !== false;
            entry.state = 'error';
        }
    })();
    await entry.promise;
    renderDetailStateIfChanged(full, entry, render, onDomWrite);
    return entry.state;
}

/**
 * Wire one rendered skill-review bubble: expand/collapse toggle, first-expand
 * lazy fetch for reference rows, and the error-state Retry. `bubble` is the
 * chat bubble element containing a `renderSkillReviewDisclosure` result.
 */
export function wireSkillReviewDisclosure(bubble, deps = {}) {
    const toggle = bubble.querySelector('[data-skill-review-toggle]');
    if (!toggle) return false;
    const disclosure = bubble.querySelector('[data-skill-review-disclosure]');
    const full = bubble.querySelector('[data-skill-review-full]');
    let disposeFullFade = null;
    const bindFullFade = () => bindScrollFade(full, { region: tr('skills.review.text_region', 'Skill review text') });
    let retired = false;
    const write = deps.onDomWrite || writeDirectly;
    const onDomWrite = mutate => !retired && write(mutate);
    const reviewRef = disclosure?.dataset.skillReviewSkill && disclosure?.dataset.skillReviewJob
        ? { skill: disclosure.dataset.skillReviewSkill, jobId: disclosure.dataset.skillReviewJob,
            ...(disclosure.dataset.skillReviewRecord ? { recordId: disclosure.dataset.skillReviewRecord } : {}) }
        : null;
    const onToggle = () => {
        const label = bubble.querySelector('.skill-review-toggle-label');
        const expanded = disclosure?.dataset.expanded === '1';
        if (!disclosure || !full) return;
        onDomWrite(() => {
            disclosure.dataset.expanded = expanded ? '0' : '1';
            full.hidden = expanded;
            // The full review scrolls inside its own bounded box while open (style.css .skill-review-full); the cue
            // follows it then, and releases when it folds so a folded card carries no live decoration.
            if (expanded) { disposeFullFade?.(); disposeFullFade = null; }
            else disposeFullFade = bindFullFade();
            toggle.setAttribute('aria-expanded', expanded ? 'false' : 'true');
            // `expanded` is the state before the press: a row that folds says how to open it again.
            if (label) label.textContent = skillReviewToggleWords(!expanded);
            return true;
        });
        // Reference rows fetch the rendered review once on first expand;
        // collapse/re-expand keeps whatever state the container reached.
        if (!expanded && reviewRef && !full.dataset.state) {
            void loadSkillReviewDetail(full, reviewRef, { ...deps, onDomWrite });
        }
    };
    const onRetry = (event) => {
        if (!event.target?.closest?.('[data-skill-review-retry]')) return;
        full.dataset.state = '';
        void loadSkillReviewDetail(full, reviewRef, { ...deps, onDomWrite, retry: true });
    };
    toggle.addEventListener('click', onToggle);
    if (reviewRef) full?.addEventListener('click', onRetry);
    if (full && !full.hidden) disposeFullFade = bindFullFade();
    deps.own?.(() => {
        retired = true;
        toggle.removeEventListener('click', onToggle);
        full?.removeEventListener('click', onRetry);
        disposeFullFade?.();
    });
    return true;
}
