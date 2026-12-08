// Text and public metadata for the compact work log; no DOM or raw tool input/output.
import { formatMsgTime } from './chat_activity.js';
import { formatLogDuration } from './log_events.js';
import {
    handledRefusalHeadline,
    heldCallPhrase,
    interruptedBy,
    refusedStepPhrase,
} from './task_reason_words.js';
import { checkFailureCause, checkProcessSentence } from './verification_presentation.js';
import { fmt, tr } from './i18n.js';

const READ_TOOLS = new Set([
    'read_file', 'list_files', 'read_archive', 'view_image', 'analyze_screenshot',
    'ocr_pdf', 'extract_pdf_text', 'youtube_transcript', 'extract_video_frames',
    'memory_read', 'knowledge_read', 'knowledge_list', 'journal_read', 'workpad_read',
    'tree_read', 'chat_history', 'recent_tasks', 'live_roots', 'get_task_result',
    'peek_task', 'inspect_subagent', 'inspect_harness', 'service_status', 'service_logs',
    'list_projects', 'list_skills', 'list_available_tools', 'review_status',
    'vcs_read', 'github_read', 'memory_map', 'compare_subagent_patches',
]);

const TERMINAL_TOOLS = new Set([
    'run_command', 'run_script', 'start_service', 'stop_service', 'verify_and_record', 'skill_exec',
]);

const EDIT_TOOLS = new Set([
    'write_file', 'edit_text', 'edit_batch', 'apply_patch', 'knowledge_write', 'journal_write',
    'workpad_write', 'chronicle_write', 'update_scratchpad', 'update_identity', 'update_world',
    'memory_mark', 'memory_update_registry', 'tree_note', 'vcs_commit_reviewed', 'commit_reviewed',
    'vcs_restore', 'vcs_revert', 'vcs_pull_ff', 'vcs_rollback', 'github_write', 'prepare_self_change',
    'integrate_subagent_patch', 'integrate_delegated_patch',
]);

const SEARCH_TOOLS = new Set([
    'search_code', 'query_code', 'query_data', 'web_search', 'skill_search', 'search_ui_translations',
]);

const WEB_TOOLS = new Set(['browse_page', 'browser_action']);

// Strict privacy mirror of tool_call_log.py::safe_tool_target: only exact builtin repo file tools
// may display a simple benign relative repo path; every other call displays its tool name alone.
const SAFE_TARGET_TOOLS = new Set(['read_file', 'write_file', 'edit_text']);
const SAFE_TARGET_SEG_RE = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;
const PRIVATE_TOP_DIRS = new Set([
    'data', 'state', 'logs', 'memory', 'secrets', 'secret', 'credentials', 'private',
    'tmp', 'var', 'etc', 'users', 'home', 'root',
]);
const PRIVATE_SUFFIXES = [
    '.pem', '.key', '.p12', '.pfx', '.jks', '.kdbx',
    '.sqlite', '.sqlite3', '.db', '.env', '.secret', '.secrets', '.credentials', '.token',
];
const PRIVATE_SUBSTRINGS = [
    'secret', 'credential', 'password', 'passwd', 'token', 'private_key',
    'apikey', 'api_key', 'bearer', 'oauth', 'keychain', 'htpasswd',
    'id_rsa', 'id_ed25519', 'cookies', 'chat_history', 'dialog', 'scratchpad', 'wallet',
];

// Transport/queue/enqueue calls whose `ok` settlement records that the request or message was
// accepted/queued, never that the downstream operation completed.
const TRANSPORT_RECEIPT_TOOLS = new Set([
    'schedule_subagent', 'schedule_followup', 'forward_to_worker', 'tell_task',
    'start_task', 'continue_in_background', 'pause_task', 'resume_task', 'resume_child_task',
    'cancel_task', 'request_restart', 'delegate_start', 'delegate_message',
    'delegate_to_ouroboros', 'message_ouroboros',
    'send_user_message', 'send_photo', 'send_video', 'send_file', 'send_links', 'show_card',
]);

const KNOWN_OK_RECORDED_STATUSES = new Set(['ok', 'ok_autocorrected']);

const COUNT_LABELS = {
    read: ['{n} read', '{n} reads'],
    terminal: ['{n} command', '{n} commands'],
    edit: ['{n} edit', '{n} edits'],
    search: ['{n} search', '{n} searches'],
    web: ['{n} browse', '{n} browses'],
    note: ['{n} progress update', '{n} progress updates'],
    tool: ['{n} tool call', '{n} tool calls'],
};

/** Defense-in-depth display filter: permit only benign relative repo paths on exact builtin file tools. */
export function safeDisplayTarget(tool, target) {
    const toolName = String(tool || '').trim();
    if (!SAFE_TARGET_TOOLS.has(toolName) || typeof target !== 'string') return '';
    if (!target || target.length > 120 || target !== target.trim()) return '';
    if (/[\\:@?#~]|\s/.test(target) || target.includes('\0') || target.startsWith('/') || target.endsWith('/') || target.includes('//')) return '';
    const segments = target.split('/');
    if (!segments.length || segments.length > 16) return '';
    if (PRIVATE_TOP_DIRS.has(segments[0].toLowerCase())) return '';
    for (const seg of segments) {
        if (!SAFE_TARGET_SEG_RE.test(seg)) return '';
        const folded = seg.toLowerCase();
        if (PRIVATE_SUBSTRINGS.some((word) => folded.includes(word))) return '';
    }
    const base = segments[segments.length - 1].toLowerCase();
    if (PRIVATE_SUFFIXES.some((ext) => base.endsWith(ext))) return '';
    return target;
}

/** Map an observed tool name to one compact visual glyph family. */
export function workLogGlyphKind(tool) {
    const name = String(tool || '').trim().toLowerCase();
    if (name === 'update_focus') return 'note';
    if (!name) return 'tool';
    if (TERMINAL_TOOLS.has(name)) return 'terminal';
    if (EDIT_TOOLS.has(name) || name.startsWith('write_') || name.startsWith('edit_') || name.endsWith('_write')) return 'edit';
    if (SEARCH_TOOLS.has(name) || name.startsWith('search_') || name.startsWith('query_')) return 'search';
    if (WEB_TOOLS.has(name)) return 'web';
    if (READ_TOOLS.has(name) || name.startsWith('read_') || name.startsWith('list_') || name.startsWith('inspect_') || name.endsWith('_read')) return 'read';
    return 'tool';
}

/**
 * Distinct status projection for one invocation:
 * - Done ONLY from recorded known success (`status === 'ok'` with absent or known-ok `recordedStatus`),
 *   and NEVER from a transport/queue receipt (which renders `Recorded`, never claiming downstream completion).
 * - Unknown, absent, or unrecognized outcomes MUST NEVER default to Done.
 */
export function invocationStatusView(call) {
    const status = String(call?.status || '').trim();
    const wait = Boolean(call?.waitEnded);
    if (status === 'calling') {
        return { label: tr('worklog.status.running', 'Running'), tone: 'live', kind: 'calling' };
    }
    if (status === 'wait_ended') {
        return { label: tr('worklog.status.wait_ended', 'Wait ended'), tone: 'warn', kind: 'wait_ended' };
    }
    if (status === 'held') {
        return {
            label: wait ? tr('worklog.status.wait_ended_held', 'Wait ended · Held') : tr('worklog.status.held', 'Held'),
            tone: 'warn',
            kind: 'held',
        };
    }
    if (status === 'interrupted') {
        return {
            label: wait ? tr('worklog.status.wait_ended_interrupted', 'Wait ended · Interrupted') : tr('worklog.status.interrupted', 'Interrupted'),
            tone: 'warn',
            kind: 'interrupted',
        };
    }
    if (status === 'git_error' || status === 'review_blocked') {
        return {
            label: wait ? tr('worklog.status.wait_ended_refused', 'Wait ended · Refused') : tr('worklog.status.refused', 'Refused'),
            tone: 'warn',
            kind: 'refused',
        };
    }
    if (status === 'error') {
        return {
            label: wait ? tr('worklog.status.wait_ended_failed', 'Wait ended · Failed') : tr('worklog.status.failed', 'Failed'),
            tone: 'error',
            kind: 'error',
        };
    }
    if (status === 'ok') {
        if (call?.checkFailed) {
            return {
                label: wait ? tr('worklog.status.wait_ended_check_failed', 'Wait ended · Check failed') : tr('worklog.status.check_failed', 'Check failed'),
                tone: 'warn',
                kind: 'check_failed',
            };
        }
        // A successful handler return need not mean its operation finished.
        const recorded = call.operationOutcome && !['completed', 'completed_no_effect'].includes(call.operationOutcome)
            ? 'unknown' : String(call.recordedStatus || '').trim();
        if (recorded && !KNOWN_OK_RECORDED_STATUSES.has(recorded)) {
            if (recorded === 'inspection_required') {
                return {
                    label: wait ? tr('worklog.status.wait_ended_inspection', 'Wait ended · Inspection required') : tr('worklog.status.inspection', 'Inspection required'),
                    tone: 'warn',
                    kind: 'inspection_required',
                };
            }
            return {
                label: wait ? tr('worklog.status.wait_ended_unknown', 'Wait ended · Outcome unknown') : tr('worklog.status.unknown', 'Outcome unknown'),
                tone: 'muted',
                kind: 'unknown',
            };
        }
        const toolName = String(call?.tool || '').trim();
        if (call?.receipt || TRANSPORT_RECEIPT_TOOLS.has(toolName)) {
            return {
                label: wait ? tr('worklog.status.wait_ended_recorded', 'Wait ended · Recorded') : tr('worklog.status.recorded', 'Recorded'),
                tone: 'muted',
                kind: 'recorded',
            };
        }
        return {
            label: wait ? tr('worklog.status.wait_ended_done', 'Wait ended · Done') : tr('worklog.status.done', 'Done'),
            tone: 'ok',
            kind: 'ok',
        };
    }
    return {
        label: wait ? tr('worklog.status.wait_ended_unknown', 'Wait ended · Outcome unknown') : tr('worklog.status.unknown', 'Outcome unknown'),
        tone: 'muted',
        kind: 'unknown',
    };
}



function formatNaturalCategoryCounts(toolEntries, totalFallback, partial) {
    const bucketCounts = new Map();
    for (const [toolName, rawCount] of toolEntries) {
        const n = Number(rawCount);
        if (!toolName || !Number.isFinite(n) || n <= 0) continue;
        const kind = workLogGlyphKind(toolName);
        bucketCounts.set(kind, (bucketCounts.get(kind) || 0) + n);
    }
    const entries = [...bucketCounts.entries()];
    if (!entries.length) {
        if (!totalFallback && partial) return tr('task.tools.history_incomplete', 'Tool history incomplete');
        return fmt(totalFallback === 1 ? '{n} tool call' : '{n} tool calls', { n: totalFallback });
    }
    const maxListed = 3;
    const labelFor = (kind, n) => {
        const [one, many] = COUNT_LABELS[kind] || COUNT_LABELS.tool;
        return fmt(n === 1 ? one : many, { n });
    };
    const head = entries.slice(0, maxListed).map(([kind, n]) => labelFor(kind, n));
    if (entries.length <= maxListed) return head.join(' · ');
    const restCalls = entries.slice(maxListed).reduce((sum, [, n]) => sum + n, 0);
    return `${head.join(' · ')} · ${fmt('+{n} more', { n: restCalls })}`;
}

/** Observed-only natural-language call-count header summary (counts calls, never unique files; no static story labels or invented percentages). */
export function formatWorkLogSummary(invocations, view, { includeGap = true } = {}) {
    const countsMap = new Map();
    let running = 0, errors = 0, checkFailed = 0, held = 0, interrupted = 0, refused = 0, inspection = 0, waitEnded = 0, unknown = 0;
    for (const call of invocations) {
        const toolName = call.tool || 'tool';
        countsMap.set(toolName, (countsMap.get(toolName) || 0) + 1);
        const st = invocationStatusView(call);
        if (st.kind === 'calling') running += 1;
        else if (st.kind === 'error') errors += 1;
        else if (st.kind === 'check_failed') checkFailed += 1;
        else if (st.kind === 'held') held += 1;
        else if (st.kind === 'interrupted') interrupted += 1;
        else if (st.kind === 'refused') refused += 1;
        else if (st.kind === 'inspection_required') inspection += 1;
        else if (st.kind === 'unknown') unknown += 1;
        if (call.waitEnded || st.kind === 'wait_ended') waitEnded += 1;
    }
    const gap = view?.gap || {};
    const usingFallback = invocations.length === 0;
    const entries = usingFallback ? (view?.toolCounts || []) : [...countsMap.entries()];
    const totalCount = usingFallback ? (view?.calls || 0) : invocations.length;
    const countsText = formatNaturalCategoryCounts(entries, totalCount, Boolean(gap.partial));

    const effectiveErrors = usingFallback ? (view?.errors || 0) : errors;
    const statusParts = [];
    if (running > 0) statusParts.push(fmt('{n} running', { n: running }));
    if (effectiveErrors > 0) statusParts.push(fmt(effectiveErrors === 1 ? '{n} error' : '{n} errors', { n: effectiveErrors }));
    if (checkFailed > 0) statusParts.push(fmt(checkFailed === 1 ? '{n} check failed' : '{n} checks failed', { n: checkFailed }));
    if (held > 0) statusParts.push(fmt('{n} held', { n: held }));
    if (interrupted > 0) statusParts.push(fmt('{n} interrupted', { n: interrupted }));
    if (refused > 0) statusParts.push(fmt('{n} refused', { n: refused }));
    if (inspection > 0) statusParts.push(fmt('{n} inspection required', { n: inspection }));
    if (waitEnded > 0 || (usingFallback && view?.hasWaitEnded)) statusParts.push(tr('task.tools.wait_ended', 'wait ended'));
    if (unknown > 0 || (usingFallback && view?.hasUnknown)) statusParts.push(tr('task.tools.outcome_unknown', 'outcome unknown'));
    if (includeGap) {
        if (gap.disconnected) statusParts.push(tr('worklog.gap.offline_short', 'connection lost'));
        else if (gap.partial) statusParts.push(tr('worklog.gap.incomplete_short', 'incomplete'));
        else if (gap.bounded) statusParts.push(tr('worklog.gap.bounded_short', 'recent only'));
    }

    const tone = effectiveErrors > 0 ? 'error'
        : (checkFailed > 0 || held > 0 || interrupted > 0 || refused > 0 || inspection > 0 || waitEnded > 0 || (includeGap && gap.partial)) ? 'warn'
            : running > 0 ? 'live'
                : (unknown > 0 || (includeGap && gap.disconnected) || !totalCount) ? 'muted'
                    : 'ok';

    let primaryGlyph = 'tool';
    if (entries.length) {
        const categoryTotals = new Map();
        for (const [name, n] of entries) {
            const kind = workLogGlyphKind(name);
            categoryTotals.set(kind, (categoryTotals.get(kind) || 0) + Number(n || 0));
        }
        let bestKind = 'tool', bestCount = -1;
        for (const [kind, n] of categoryTotals) {
            if (n > bestCount) { bestKind = kind; bestCount = n; }
        }
        primaryGlyph = bestKind;
    }

    let firstTime = '';
    for (const call of invocations) {
        if (call.firstTs) {
            firstTime = formatMsgTime(call.firstTs)?.short || '';
            if (firstTime) break;
        }
    }

    return {
        countsText,
        statusText: statusParts.join(' · '),
        tone,
        primaryGlyph,
        totalCount,
        firstTime,
    };
}

/** Honest disclosure footer inside expanded work-log when coverage, legacy rows, or outage leaves gaps. */
export function workLogGapMessage(view) {
    const gap = view?.gap;
    if (!gap) return '';
    const notes = [];
    if (gap.disconnected) {
        notes.push(tr('worklog.gap.disconnected', 'Connection lost; unsettled tool calls cannot be confirmed until reconnected.'));
    }
    if (gap.partial) {
        const src = gap.source ? ` ${fmt('Source: {source}.', { source: gap.source })}` : '';
        notes.push(tr('worklog.gap.partial', 'Invocation evidence is incomplete; some calls could not be read.') + src);
    } else if (gap.bounded) {
        const src = gap.source ? ` ${fmt('Source: {source}.', { source: gap.source })}` : '';
        notes.push(tr('worklog.gap.bounded', 'Only recent tool history was read; earlier calls lie outside this window.') + src);
    }
    if (gap.legacyCalls > 0) {
        notes.push(fmt(
            gap.legacyCalls === 1
                ? '{n} earlier tool call was recorded without per-invocation detail.'
                : '{n} earlier tool calls were recorded without per-invocation detail.',
            { n: gap.legacyCalls },
        ));
    } else if (gap.unreadCount > 0 && !gap.partial && !gap.bounded) {
        notes.push(fmt(
            gap.unreadCount === 1
                ? '{n} additional tool call is not listed individually.'
                : '{n} additional tool calls are not listed individually.',
            { n: gap.unreadCount },
        ));
    }
    return notes.join(' ');
}

export function rowTimeLabel(call) {
    const clock = call.firstTs ? formatMsgTime(call.firstTs)?.short || '' : '';
    const ms = call.elapsedMs != null ? call.elapsedMs : call.waitedMs;
    const dur = ms != null ? formatLogDuration(ms / 1000) : '';
    if (clock && dur) return `${clock} · ${dur}`;
    return dur || clock;
}

const TOOL_LABELS = new Map([
    ['read_file', ['worklog.read', 'Read']], ['run_command', ['worklog.command', 'Command']],
    ['get_task_result', ['worklog.task_result', 'Read task result']],
    ['verify_and_record', ['worklog.verify', 'Verify result']],
    ['view_image', ['worklog.view_image', 'View image']],
    ['chronicle_write', ['worklog.chronicle', 'Update chronicle']],
    ['write_file', ['worklog.write', 'Write']], ['edit_text', ['worklog.edit', 'Edit']],
]);

export function workLogToolLabel(tool) {
    const words = TOOL_LABELS.get(tool);
    return words ? tr(...words) : (tool || tr('worklog.tool', 'Tool'));
}

const LONG_TARGET_THRESHOLD = 28;

/**
 * Call-specific inline detail projection built strictly from already-allowed public fields:
 * - approved relative repo path on exact builtin file tools (`safeDisplayTarget`);
 * - canonical tool name, recorded outcome, and recorded timing (never invented);
 * - safe structured status detail (`publishedFocus`, typed failure/check/held/interrupted/refused/wait/pending/unconfirmed facts);
 * - never raw arguments, commands, secrets, provider reasoning, or result bodies.
 * When no extra detail exists beyond the collapsed row, `expandable` is false to avoid false disclosure.
 */
export function invocationDetailView(call, view = null) {
    const stView = invocationStatusView(call);
    const tool = String(call?.tool || '').trim();
    const path = safeDisplayTarget(tool, call?.target || '');
    const publishedFocus = tool === 'update_focus' && call?.status === 'ok'
        ? String(call?.publishedFocus || '').trim() : '';

    let note = '';
    let noteAuthored = false;
    let noteTone = '';

    if (publishedFocus) {
        note = publishedFocus;
        noteAuthored = true;
    } else if (stView.kind === 'calling') {
        note = tr('worklog.detail.running', 'In progress; waiting for this call to finish.');
        noteTone = 'live';
    } else if (stView.kind === 'wait_ended') {
        note = tr('worklog.detail.wait_ended', 'Tool wait ended; the operation may still settle.');
        noteTone = 'warn';
    } else if (stView.kind === 'error') {
        const recorded = String(call?.recordedStatus || '').trim();
        if (call?.timedOut || recorded.endsWith('timeout')) {
            note = tr('worklog.detail.timed_out', 'Call timed out.');
        } else if (call?.signal || (Number.isInteger(call?.exitCode) && call.exitCode < 0)) {
            note = fmt('Command terminated by signal {signal}.', { signal: call.signal || -call.exitCode });
        } else if (recorded === 'non_zero_exit') {
            note = Number.isInteger(call?.exitCode)
                ? fmt('Command exited with code {code}.', { code: call.exitCode })
                : tr('worklog.detail.non_zero_exit', 'Command exited with a non-zero exit code.');
        } else if (call?.settlement?.hostError || call?.hostError || recorded === 'host_error') {
            note = tr('worklog.detail.host_error', 'Call ended with a host error.');
        } else if (recorded === 'unknown_tool') {
            note = tr('task.tool_error.unknown_tool', 'A call named a tool that does not exist');
        } else if (recorded === 'argument_error') {
            note = tr('worklog.detail.argument_error', 'Call failed due to invalid arguments.');
        } else {
            note = tr('worklog.detail.failed', 'Call failed.');
        }
        if (call?.refusedStep) note += ' ' + refusedStepPhrase({ tool_result_meta: { refused_step: true, control_reason: call.controlReason } });
        noteTone = 'error';
    } else if (stView.kind === 'check_failed') {
        if (call?.verification && typeof call.verification === 'object') {
            const procEvt = {
                exit_code: call.exitCode,
                signal: call.signal || '',
                timed_out: call.timedOut === true,
            };
            // Never read raw command strings or freeform detail into the inline work log.
            const safeCheck = { ...call.verification, detail: '' };
            const proc = checkProcessSentence(procEvt, safeCheck);
            const cause = checkFailureCause(procEvt, safeCheck);
            if (proc) {
                note = procEvt.exit_code === 0 && !procEvt.timed_out && !procEvt.signal
                    && safeCheck.matched === false && cause
                    ? `${proc} ${fmt('Check did not pass: {cause}.', { cause })}`
                    : proc;
            } else if (cause) {
                note = fmt('Check did not pass: {cause}.', { cause });
            } else {
                note = tr('worklog.detail.check_failed', 'Verification check did not pass.');
            }
        } else {
            note = tr('worklog.detail.check_failed', 'Verification check did not pass.');
        }
        noteTone = 'warn';
    } else if (stView.kind === 'held') {
        note = heldCallPhrase(tool, call?.recordedStatus)
            || (call?.refusedStep
                ? refusedStepPhrase({ tool_result_meta: { refused_step: true, control_reason: call.controlReason } })
                : '')
            || tr('worklog.detail.held', 'Call was held before running.');
        noteTone = 'warn';
    } else if (stView.kind === 'interrupted') {
        const specific = call?.controlReason ? interruptedBy(call.controlReason) : '';
        note = specific && specific !== tr('task.interrupted.other', 'Interrupted')
            ? specific
            : tr('worklog.detail.interrupted', 'Call was interrupted before finishing.');
        noteTone = 'warn';
    } else if (stView.kind === 'refused') {
        note = handledRefusalHeadline({ is_error: false, status: call?.status })
            || tr('worklog.detail.refused', 'Operation was refused.');
        noteTone = 'warn';
    } else if (stView.kind === 'inspection_required') {
        note = tr('worklog.detail.inspection', 'Staged capture recorded; inspection required before confirming completion.');
        noteTone = 'warn';
    } else if (stView.kind === 'recorded') {
        note = tr('worklog.detail.recorded', 'Request recorded; downstream completion is not confirmed by this call alone.');
        noteTone = 'muted';
    } else if (stView.kind === 'unknown') {
        if (view?.gap?.disconnected && !call?.settlement && !call?.operationOutcome) {
            note = tr('worklog.detail.disconnected', 'Connection lost; outcome cannot be confirmed until reconnected.');
        } else if (call?.operationOutcome && !['completed', 'completed_no_effect'].includes(call.operationOutcome)) {
            note = tr('worklog.detail.outcome_unconfirmed', 'Call returned, but the operation outcome was not confirmed.');
        } else if (call?.started && !call?.settlement) {
            note = tr('worklog.detail.start_only', 'Call start was recorded, with no outcome in this view.');
        } else {
            note = tr('worklog.detail.unknown', 'Outcome could not be confirmed from the recorded evidence.');
        }
        noteTone = 'muted';
    } else if (stView.kind === 'ok' && call?.waitEnded) {
        note = call?.waitedMs != null
            ? fmt('Wait ended after {dur}; settled later as Done.', { dur: formatLogDuration(call.waitedMs / 1000) })
            : tr('worklog.detail.wait_ended_done', 'Tool wait ended; settled later as Done.');
        noteTone = 'muted';
    }

    const startClock = (call?.startedTs || call?.firstTs)
        ? formatMsgTime(call.startedTs || call.firstTs)?.short || '' : '';
    const endTs = call?.settledTs || (stView.kind === 'wait_ended' ? call?.waitEndedTs : '') || '';
    const endClock = endTs ? formatMsgTime(endTs)?.short || '' : '';
    const clockSpan = startClock && endClock && endClock !== startClock
        ? `${startClock} \u2192 ${endClock}`
        : (startClock || endClock);
    const waitPart = call?.waitEnded && call?.waitedMs != null && stView.kind !== 'ok'
        ? fmt('waited {dur}', { dur: formatLogDuration(call.waitedMs / 1000) }) : '';
    const durPart = call?.elapsedMs != null ? formatLogDuration(call.elapsedMs / 1000) : '';
    const hasTiming = Boolean(clockSpan || waitPart || durPart || (call?.waitEnded && call?.waitedMs != null));

    const facts = [];
    if (stView.kind === 'ok' && !call?.waitEnded) facts.push(stView.label);
    if (clockSpan) facts.push(clockSpan);
    if (waitPart) facts.push(waitPart);
    if (durPart) facts.push(durPart);

    const expandable = Boolean(note || hasTiming || (path && path.length > LONG_TARGET_THRESHOLD));

    return {
        expandable,
        path,
        note,
        noteAuthored,
        noteTone,
        toolLabel: publishedFocus || workLogToolLabel(tool) !== tool ? tool : '',
        factsText: facts.join(' · '),
    };
}
