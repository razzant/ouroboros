import { isPanicFrame, panicWithoutSocket } from './panic.js';
import { openSignIn, readState } from './api_client.js';
import { documentScope, provenScope, dropPaintedPreviews } from './chat_preview.js';
/** WebSocket manager; connect after modules register listeners.
 *
 * Outbound messages sent while the socket is down are queued in memory (at most
 * 100; the oldest is dropped and announced as `outbound_dropped`) and flushed on
 * the next open; `send(..., {queue: false})` skips the queue. A watchdog checks
 * every 10 s and closes a socket that has delivered no inbound message for 45 s,
 * which enters the normal reconnect path. That close carries WATCHDOG_CLOSE_CODE
 * and a reason the core records field by field (gateway/ws.py): the silence and
 * whether the page was hidden when it closes, and the gap between the tick that
 * found the silence and the tick before it (far above 10 s: this page's timers
 * were suspended); nothing else. A hidden page first waits WATCHDOG_WAKE_GRACE_MS,
 * since a runtime that suspended it runs the check on waking before the frames
 * received meanwhile: a frame within the wait keeps the socket, and a wait that
 * itself ran late (the page slept again) leaves the verdict to the next tick. A
 * second overdue wait with no frame since the first one's wake closes it, assuming
 * frames could arrive between them: true where only timers are throttled; a
 * suspending runtime that hands over no frame on two consecutive short wakes is
 * closed too, never a socket the 45 s rule alone would keep. A socket still closing
 * (a dead peer can hold that handshake for a minute) or closed without its close event
 * yet, when the next one starts, ends first, once and without a retry of its own (#4486).
 * Every observer of an end hears it before the next socket exists: one that throws is
 * reported, a connect from among them (a send) waits for the last, and the ended socket's
 * late events change nothing.
 * Panic returns `intercepted`: an emergency control, never a sent chat or queued submission.
 *
 * A scoped document names its own profile on chat frames. Its current socket's first
 * outbox frame (`connection_profile`, gateway/ws.py) names the serving profile. Only a
 * match admits ordinary frames and chat sends; a different scope drops the old queue
 * and reloads. Control open and Panic remain independent. An unscoped document keeps
 * the previous contract. Neither elapsed time nor a fresh HTML response proves this socket.
 */

// Consecutive healthy /api/state probes tolerated while the socket stays down
// before recovery forces a reload (at most one per disconnect episode) — the
// fuse for a browser runtime whose WebSocket stack froze. A page whose socket
// never opened has no frozen connection to heal: reloading it would only repeat
// itself every few minutes (its own reload starts unconnected too).
export const RECOVERY_HEALTHY_PROBE_LIMIT = 4;
// The event that says serverAnswersWhileDown() changed.
export const SERVER_ANSWERS_EVENT = 'server_answers';

// Pause before the post-open state read is repeated after a non-answer; it grows
// 1.5x per attempt up to the cap, the same curve the recovery probe uses.
const POST_OPEN_RETRY_MS = 2000;
const POST_OPEN_RETRY_MAX_MS = 30000;

// The core's liveness frame (server_runtime.py WS_HEARTBEAT_INTERVAL_SEC). The silence watchdog: its
// tick, the silence after which it closes, and the application close code (RFC 6455 4000-4999) that
// tells the core this page's own watchdog closed the socket.
const HEARTBEAT_MS = 15000;
const WATCHDOG_TICK_MS = 10000;
const WATCHDOG_SILENCE_MS = 3 * HEARTBEAT_MS;
export const WATCHDOG_CLOSE_CODE = 4408;
// The Telegram bridge closes an open socket with it when the window's sign-in has ended (skills/telegram, sidecar.py).
export const SIGNED_OUT_CODE = 4401;
// How long a hidden page that woke into that silence waits before judging: the frames received
// while it slept are already in its receive buffer and need only its next turns.
const WATCHDOG_WAKE_GRACE_MS = 2000;

// The longest duration the core keeps: ten digits (gateway/ws.py `_WATCHDOG_REASON_FIELDS`); it drops a longer one.
const WATCHDOG_REASON_MAX_MS = 9_999_999_999;

/** The watchdog's close reason: three bounded integers, well under the 123-byte limit. */
export function watchdogCloseReason(silentMs, tickGapMs, hidden) {
    const ms = value => Math.min(WATCHDOG_REASON_MAX_MS, Math.max(0, Math.round(value)));
    return `silent_ms=${ms(silentMs)} tick_gap_ms=${ms(tickGapMs)} hidden=${hidden ? 1 : 0}`;
}

function pageHidden(doc = globalThis.document) {
    return doc?.hidden === true || doc?.visibilityState === 'hidden';
}

/**
 * SSOT for the served-SHA reload decision, shared by the post-open state
 * refresh and the socket-down recovery probe through decideServedPage below.
 *
 * A client that never connected has nothing to reconcile: keep the page.
 * After a connection existed, an equal SHA keeps the page; a different SHA
 * means the server now serves other assets (reload); a previously-known SHA
 * that disappears or garbles means the page can no longer be proven current
 * (reload). One narrow exception (owner-selected default under uncertainty,
 * netres Q19): a served SHA that is EXACTLY the empty string — the
 * unversioned /api/state fact the server actually sends (sha stays "" while
 * current_sha is unset) — keeps the page when no non-empty SHA was ever
 * remembered, accepting possibly-stale assets as the disclosed tradeoff.
 * Non-string, whitespace-only, missing-field and parse-failure values after
 * a previous connection are NOT that fact and reload as unknown.
 *
 * @param {*} prevSha last remembered served SHA (may be null/empty)
 * @param {*} servedSha SHA reported by /api/state (may be absent/malformed)
 * @param {boolean} previouslyConnected whether this client ever had an open socket
 * @returns {'keep'|'reload_changed'|'reload_unknown'}
 */
export function decide(prevSha, servedSha, previouslyConnected) {
    const prev = typeof prevSha === 'string' ? prevSha.trim() : '';
    if (!previouslyConnected) return 'keep';
    if (servedSha === '' && !prev) return 'keep';
    const served = typeof servedSha === 'string' ? servedSha.trim() : '';
    if (!served || !prev) return 'reload_unknown';
    return prev === served ? 'keep' : 'reload_changed';
}

// The core marks only the built-in page it serves itself, per response: never
// in the shipped bytes, never on a custom directory's or another host's page.
const PAGE_OWNER_META = 'ouroboros-ui-owner';

export function pageOwnedByCore(doc = globalThis.document) {
    return doc?.querySelector?.(`meta[name="${PAGE_OWNER_META}"]`)?.getAttribute('content') === 'core';
}

// What a page compares and remembers: the core's own page, the revision of the built-in files it is made of
// ('' is the core's explicit unknown); any other page or an older core, the checkout's `sha`.
function servedRevision(state, coreOwnedPage) {
    const ui = state?.served_ui;
    return coreOwnedPage && ui?.source === 'builtin' && ui.revision !== undefined ? ui.revision : state?.sha;
}

/**
 * Who refreshes this page when the core behind it changes. `served_ui` on
 * /api/state is the interface the core actually serves (an unusable directory
 * reports builtin with its error), fixed until the core restarts.
 *
 * - No `served_ui` — a core older than the interface choice: decide(), exactly.
 * - The core's own built-in page while it still serves built-in: decide() on servedRevision().
 * - The core's own page after a restart applied a directory or none: reload once,
 *   even on an unchanged SHA. A fresh page never reloads before its first
 *   connection, so a marked page cannot loop.
 * - Any unmarked page under such a core: its directory or host owns its refresh;
 *   a core change only reconnects and resynchronizes it.
 *
 * @param {*} prevSha last remembered servedRevision()
 * @param {*} state parsed /api/state body (may be absent/malformed)
 * @param {boolean} previouslyConnected whether this client ever had an open socket
 * @param {boolean} coreOwnedPage whether this page carries the core's marker
 * @returns {'keep'|'reload_changed'|'reload_unknown'|'reload_source'}
 */
export function decideServedPage(prevSha, state, previouslyConnected, coreOwnedPage) {
    const servedUi = state?.served_ui;
    if (servedUi === undefined) return decide(prevSha, state?.sha, previouslyConnected);
    if (!coreOwnedPage) return 'keep';
    if (servedUi?.source === 'builtin') return decide(prevSha, servedRevision(state, true), previouslyConnected);
    return previouslyConnected ? 'reload_source' : 'keep';
}

const RELOAD_REASONS = { reload_changed: 'sha-change', reload_unknown: 'sha-unknown', reload_source: 'ui-source' };

export class WS {
    constructor(url) {
        this.url = url;
        this.ws = null;
        this.listeners = {};
        this.reconnectDelay = 1000;
        this.maxDelay = 10000;
        this._wasConnected = false;
        this._lastSha = null;
        this._lastMessageAt = 0;
        this._reconnectTimer = null;
        this._uiRecoveryTimer = null;
        this._postOpenRetryTimer = null;
        this._uiRecoveryProbeInFlight = false;
        // Disconnect-episode generation: bumped on every successful open so a
        // probe armed during an earlier disconnect episode can recognize that
        // its late resolution belongs to a dead episode and discard itself.
        this._recoveryEpisode = 0;
        this._watchdogTimer = null;
        this._watchdogGraceTimer = null;  // a hidden page's one pending wait after waking into silence
        this._watchdogUnprovenWake = null;  // the wake of the earliest late wait that saw no frame, unanswered
        this._recoveryHealthyProbes = 0;
        this._recoveryReloadFired = false;
        // Socket attempts started; how many had started when the core first answered in the current
        // streak of healthy probes (null: none); whether a later attempt failed too.
        this._attempts = 0;
        this._answeredAtAttempt = null;
        this._serverAnswers = false;
        this._pendingMessages = [];
        this._nextClientMessageId = 1;
        // The data-profile scope this socket's server issued at accept ('' until it arrives),
        // and the positive-mismatch flag it sets (#3294).
        this._servingScope = '';
        this._foreignProfile = false;
        this._endSocket = null;  // ends the registered socket, once, without a retry (connect)
        // While an end is being heard, and whether a connect from among its observers waits for the last of them.
        this._ending = false;
        this._connectAfterEnd = false;
    }

    /** While the socket is down: the core answered its state read, and a socket attempt started after that
     *  answer still did not open. An observation for the room's status, never a cause: a handshake refused
     *  before accept (4403, 4401), a proxy or network that drops the upgrade and a frozen runtime all reach
     *  the page as the same 1006. It ends at an open, an unanswered probe, sign-in or a reload. */
    serverAnswersWhileDown() {
        return this._serverAnswers && !this.isConnected();
    }

    _serverAnswered(atAttempt) {
        // Keep the first answer: a slow handshake may span more healthy probes before it fails.
        if (atAttempt === null || this._answeredAtAttempt === null) this._answeredAtAttempt = atAttempt;
        if (atAttempt === null) this._setServerAnswers(false);
    }

    _setServerAnswers(value) {
        if (this._serverAnswers === value) return;
        this._serverAnswers = value;
        this._emitEach(SERVER_ANSWERS_EVENT, { serverAnswers: value });
    }

    _getUrl() {
        return typeof this.url === 'function' ? this.url() : this.url;
    }

    _clearReconnectTimer() {
        if (this._reconnectTimer) {
            clearTimeout(this._reconnectTimer);
            this._reconnectTimer = null;
        }
    }

    _clearUiRecoveryTimer() {
        if (this._uiRecoveryTimer) {
            clearTimeout(this._uiRecoveryTimer);
            this._uiRecoveryTimer = null;
        }
    }

    _clearPostOpenRetryTimer() {
        if (this._postOpenRetryTimer) {
            clearTimeout(this._postOpenRetryTimer);
            this._postOpenRetryTimer = null;
        }
    }

    _clearWatchdogTimer() {
        if (this._watchdogTimer) {
            clearInterval(this._watchdogTimer);
            this._watchdogTimer = null;
        }
        if (this._watchdogGraceTimer) {
            clearTimeout(this._watchdogGraceTimer);
            this._watchdogGraceTimer = null;
        }
        this._watchdogUnprovenWake = null;
    }

    _freshWindowUrl(reason = '') {
        const url = new URL(window.location.href);
        url.searchParams.set('_ouro_refresh', String(Date.now()));
        if (reason) url.searchParams.set('_ouro_reason', reason);
        return url.toString();
    }

    _refreshWindow(reason = '') {
        window.location.replace(this._freshWindowUrl(reason));
    }

    _applyServedDecision(state, previouslyConnected, storeServedSha) {
        const coreOwned = pageOwnedByCore();
        const decision = decideServedPage(this._lastSha, state, previouslyConnected, coreOwned);
        const servedSha = servedRevision(state, coreOwned);
        // Only the post-open refresh remembers the served SHA. A pre-connect
        // recovery probe must never adopt a restarted server's SHA: doing so
        // would make the eventual post-open compare a self-fulfilling "keep"
        // and leave stale assets unhealed.
        if (storeServedSha && decision === 'keep'
                && typeof servedSha === 'string' && servedSha.trim()) {
            this._lastSha = servedSha.trim();
        }
        return decision;
    }

    _reloadForDecision(decision) {
        // Reload on SHA change so PyWebView picks up new JS/CSS after restart;
        // an unproveable SHA after a reconnect is treated the same way, and so
        // is the core's own page once the core serves another interface.
        this._refreshWindow(RELOAD_REASONS[decision]);
    }

    _scheduleUiRecovery(reason, delay = 15000) {
        // At most ONE recovery probe chain per episode: while a probe is in
        // flight the timer slot is empty, so arming must also be gated on the
        // in-flight flag — otherwise send()/_scheduleReconnect during a hung
        // probe pile up extra probes whose late resolutions would all count
        // toward the healthy fuse at once and could force a reload exactly
        // when connectivity returns, destroying queued outbound messages.
        if (this._uiRecoveryTimer || this._uiRecoveryProbeInFlight) return;
        // Scope the probe to THIS disconnect episode: a probe that hangs across
        // a reconnect and a second disconnect must neither mutate the new
        // episode's decision/fuse nor clear the new episode's in-flight flag.
        const episode = this._recoveryEpisode;
        this._uiRecoveryTimer = setTimeout(async () => {
            this._uiRecoveryTimer = null;
            if (this._recoveryEpisode !== episode) return;
            this._uiRecoveryProbeInFlight = true;
            let rearm = false;
            try {
                let healthy = false;
                let signedOut = false;
                let served;
                try {
                    // One bounded read: a request or body that never answers ends
                    // as a failed probe within its lifetime and the chain re-arms.
                    const { response: resp, state: body } = await readState();
                    // The gate refuses an unauthenticated socket before accepting
                    // it, which reaches this page as an ordinary close (1006,
                    // never 4401): the state read is where the refusal is legible.
                    signedOut = resp.status === 401;
                    // Healthy requires an OK status AND a parseable object
                    // body: a captive portal / interposed proxy answering
                    // 200 HTML must count as a FAILED probe, or a
                    // remembered SHA would reload straight into the portal
                    // and destroy queued outbound messages.
                    if (resp.ok && body && typeof body === 'object') {
                        healthy = true;
                        served = body;
                    }
                } catch {}
                if (this._recoveryEpisode !== episode) {
                    // Stale probe from a previous disconnect episode: discard
                    // the result entirely (no decision, no fuse, no re-arm).
                    return;
                }
                if (this.ws && this.ws.readyState === WebSocket.OPEN) {
                    // The reconnect won the race while the probe was in flight;
                    // the post-open refresh owns the SHA decision now.
                    return;
                }
                if (signedOut) {
                    this._serverAnswered(null);
                    openSignIn();
                    return;
                }
                if (healthy) {
                    const decision = this._applyServedDecision(served, this._wasConnected, false);
                    if (decision !== 'keep') {
                        this._serverAnswered(null);
                        this._reloadForDecision(decision);
                        return;
                    }
                    this._serverAnswered(this._attempts);
                    this._recoveryHealthyProbes += 1;
                    if (this._recoveryHealthyProbes >= RECOVERY_HEALTHY_PROBE_LIMIT
                            && !this._recoveryReloadFired && this._wasConnected
                            && !globalThis.document?.querySelector?.('.onboarding-frame')) {
                        // The server is reachable and serves the same page, yet the
                        // socket never reopens: force one reload per disconnect
                        // episode instead of reconnecting in place forever. It waits
                        // while a setup form stands: what was typed there lives in the page.
                        this._recoveryReloadFired = true;
                        this._refreshWindow(reason);
                        return;
                    }
                } else {
                    this._recoveryHealthyProbes = 0;
                    this._serverAnswered(null);
                }
                rearm = true;
            } finally {
                // Cleared before the re-arm below so the next arm attempt is
                // not self-blocked; cleared on every exit so a bail or reload
                // never leaves recovery permanently disarmed. A STALE probe
                // must not clear the flag: a newer episode may have armed its
                // own probe, whose in-flight marker this one does not own.
                if (this._recoveryEpisode === episode) {
                    this._uiRecoveryProbeInFlight = false;
                }
            }
            if (rearm) {
                this._scheduleUiRecovery(reason, Math.min(Math.round(delay * 1.5), 30000));
            }
        }, delay);
    }

    /** One state read at once, beside the recovery's own: a message sent into its wait would leave with this page. */
    async _leaveIfSignedOut(episode) {
        try {
            const { response } = await readState();
            if (response.status === 401 && this._recoveryEpisode === episode && !this.isConnected()) openSignIn();
        } catch { /* no answer: the recovery asks again in its own time */ }
    }

    _startWatchdog(socket) {
        this._clearWatchdogTimer();
        let previousTick = Date.now();
        this._watchdogTimer = setInterval(() => {
            const now = Date.now();
            const tickGap = now - previousTick;
            previousTick = now;
            if (this.ws !== socket || socket.readyState !== WebSocket.OPEN) return;
            const silent = now - this._lastMessageAt;
            if (silent < WATCHDOG_SILENCE_MS) return;
            if (!pageHidden()) {
                this._closeSilent(socket, silent, tickGap, false);
            } else if (!this._watchdogGraceTimer) {
                this._watchdogGraceTimer = setTimeout(() => {
                    this._watchdogGraceTimer = null;
                    this._judgeAfterWake(socket, now, tickGap);
                }, WATCHDOG_WAKE_GRACE_MS);
            }
        }, WATCHDOG_TICK_MS);
    }

    /** The end of a hidden page's wait: a frame since it woke keeps the socket. A wait that ran more than one grace
     *  late (the page slept again before it could read) leaves the verdict to the next tick, unless an earlier late
     *  wait has had no frame since its own wake either. Closing on two overdue, unanswered waits assumes frames could
     *  arrive between them: true where only timers are throttled (messages arrive on time); a suspending runtime that
     *  hands over no frame on two consecutive short wakes is closed too, never a socket the 45 s rule would keep.
     *  Otherwise nothing arrived: close, with the silence and visibility of now and the tick gap that started this
     *  wait. */
    _judgeAfterWake(socket, wokeAt, tickGap) {
        if (this.ws !== socket || socket.readyState !== WebSocket.OPEN) return;
        if (this._lastMessageAt >= wokeAt) return;
        const now = Date.now();
        if (now - wokeAt > 2 * WATCHDOG_WAKE_GRACE_MS) {
            const unproven = this._watchdogUnprovenWake;
            if (unproven === null || this._lastMessageAt >= unproven) {
                this._watchdogUnprovenWake = wokeAt;
                return;
            }
        }
        this._closeSilent(socket, now - this._lastMessageAt, tickGap, pageHidden());
    }

    _closeSilent(socket, silent, tickGap, hidden) {
        console.warn('WebSocket watchdog forcing reconnect after stale inbound stream');
        // A runtime that refuses the reason still sends the code; one that refuses both closes plainly.
        try { socket.close(WATCHDOG_CLOSE_CODE, watchdogCloseReason(silent, tickGap, hidden)); } catch {
            try { socket.close(WATCHDOG_CLOSE_CODE); } catch {
                try { socket.close(); } catch {}
            }
        }
    }

    _scheduleReconnect() {
        if (this._reconnectTimer) return;
        this._scheduleUiRecovery('socket-disconnect', 15000);
        const delay = this.reconnectDelay;
        this._reconnectTimer = setTimeout(() => {
            this._reconnectTimer = null;
            this.connect();
        }, delay);
        this.reconnectDelay = Math.min(Math.round(this.reconnectDelay * 1.5), this.maxDelay);
    }

    // Only this still-open socket owns the census publication and version decision. onclose can arrive late.
    _openOwner(socket = this.ws) {
        return () => this.ws === socket && (!socket || this.isConnected());
    }

    _refreshStateAfterOpen(previouslyConnected, delay = POST_OPEN_RETRY_MS, recover = null, first = null, signal = null,
        owns = this._openOwner()) {
        this._clearPostOpenRetryTimer();
        // A non-OK answer or a failed request is no answer, not a "keep": a
        // server seconds into its life can answer 500, and an open that gave
        // up there kept the old JS/CSS until the next disconnect. The read
        // repeats with a growing pause until the server answers or this socket
        // is gone; a non-answer itself still never reloads.
        const retry = () => {
            if (!owns()) return;
            this._postOpenRetryTimer = setTimeout(() => {
                this._postOpenRetryTimer = null;
                if (!owns()) return;
                this._refreshStateAfterOpen(previouslyConnected,
                    Math.min(Math.round(delay * 1.5), POST_OPEN_RETRY_MAX_MS), recover, null, signal, owns);
            }, delay);
        };
        // One bounded read. A body that does not parse is still an answer (decided
        // as unknown below); a request or body that outlives the read's lifetime
        // is a non-answer and repeats like a failed request.
        const standalone = () => readState(undefined, { signal });
        const outcome = async () => {
            // Share only the initial read. A timed retry never waits for or occupies the page gate.
            if (!first) return recover ? recover(signal, owns) : standalone();
            const result = await first;
            // A confirmed page mutation can retire the initial read without ending this socket.
            return owns() ? result ?? standalone() : null;
        };
        outcome().then((result) => {
            if (!owns()) return;
            if (!result?.response?.ok) { retry(); return; }
            const decision = this._applyServedDecision(result.state, previouslyConnected, true);
            if (decision !== 'keep') this._reloadForDecision(decision);
        }, retry).catch(() => {});
    }

    _flushPendingMessages() {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN || this._pendingMessages.length === 0) {
            return;
        }
        const queued = [...this._pendingMessages];
        this._pendingMessages = [];
        for (const msg of queued) {
            if (isPanicFrame(msg)) continue;
            try {
                this.ws.send(JSON.stringify(msg));
                this.emit('outbound_sent', {
                    clientMessageId: msg.client_message_id || '',
                    queued: true,
                    type: msg.type || '',
                });
            } catch {
                this._pendingMessages.unshift(msg);
                this._scheduleReconnect();
                break;
            }
        }
    }

    /** A scoped page waits for its own current socket; an unscoped page uses the old contract. */
    _profileMatches() {
        const docScope = documentScope(globalThis.document);
        return !docScope || this._servingScope === docScope;
    }

    _flushPendingAfterProfileCheck(socket) {
        if (this.ws === socket && this._profileMatches()) this._flushPendingMessages();
    }

    /** Accept one serving profile per socket. The proof precedes ordinary broadcast frames. */
    _adoptServingScope(value) {
        const scope = provenScope(value);
        if (!scope || this._servingScope) return false;
        this._servingScope = scope;
        const docScope = documentScope(globalThis.document);
        if (!docScope) return true;
        if (scope === docScope) {
            this._flushPendingMessages();
            return true;
        }
        this._foreignProfile = true;
        dropPaintedPreviews();
        for (const queued of this._pendingMessages.splice(0)) {
            this.emit('outbound_dropped', {
                clientMessageId: queued.client_message_id || '',
                type: queued.type || '',
            });
        }
        this._refreshWindow('profile-change');
        return true;
    }

    connect() {
        if (this._ending) { this._connectAfterEnd = true; return; }  // after the end's last observer (module note)
        const live = () => this.ws && [WebSocket.OPEN, WebSocket.CONNECTING].includes(this.ws.readyState);
        if (this.foreignProfile() || live()) return;
        if (this.ws) {
            this._endSocket?.();  // registered, closing or closed before its close event came: it ends here
            if (this.foreignProfile() || live()) return;  // an observer's connect (a send) started the next one
        }
        const socket = new WebSocket(this._getUrl());
        this.ws = socket;
        this._servingScope = '';
        this._foreignProfile = false;
        const previouslyConnected = this._wasConnected;
        const attempt = ++this._attempts;
        const openRead = new AbortController();  // owns independent reads after this socket opens

        // Only the registered socket ends, once: ending unregisters it, and connect() ends it before registering
        // the next, so its late close or error never reaches the next socket's watchdog, retry or status.
        const handleDisconnect = (retry = true) => {
            if (this.ws !== socket) return;
            this.ws = null;
            this._servingScope = '';
            this._profileWasDisconnected = true;
            this._clearPostOpenRetryTimer();
            openRead.abort();
            this._clearWatchdogTimer();
            this._ending = true;
            // Only an attempt begun after the core's answer counts (an open clears the answer).
            if (this._answeredAtAttempt !== null && attempt > this._answeredAtAttempt) this._setServerAnswers(true);
            this._emitEach('close');
            this._ending = false;
            if (retry) this._scheduleReconnect();
            if (this._connectAfterEnd) { this._connectAfterEnd = false; this.connect(); }
        };
        this._endSocket = () => handleDisconnect(false);

        socket.onopen = () => {
            if (this.ws !== socket) return;
            // Ends with the episode; the open event below re-derives every status, so nothing else is told.
            this._answeredAtAttempt = null;
            this._serverAnswers = false;
            this._wasConnected = true;
            this._lastMessageAt = Date.now();
            this._clearReconnectTimer();
            this._clearUiRecoveryTimer();
            // End the disconnect episode: any probe still in flight is now
            // stale (it captured the old generation and will discard itself),
            // and the next disconnect must be able to arm its own probe.
            this._recoveryEpisode += 1;
            this._uiRecoveryProbeInFlight = false;
            this._recoveryHealthyProbes = 0;
            this._recoveryReloadFired = false;
            this.reconnectDelay = 1000;
            this._startWatchdog(socket);
            // perf2 P4 [Gemini#3]: the CLIENT owns reconnect truth. A chat
            // instance created while the socket was already open would read its
            // per-instance "seen an open before" flag as false on the next real
            // reconnect and skip the full rebuild; previouslyConnected cannot.
            let first, recover;
            const owns = this._openOwner(socket);
            const event = { previouslyConnected, offerStateRead(initial, retry) {
                if (!event.offerStateRead || first) return;
                first = initial(owns); recover = retry;
            } };
            // An earlier attempt ended unopened. A room mounted after that end never heard its `close` (#5848).
            if (!previouslyConnected && attempt > 1) event.failedSetup = true;
            try {
                this.emit('open', event);
            } finally {  // a throwing listener still surfaces; the version read and the queued frames do not wait on it
                delete event.offerStateRead;  // a room may replay this event after it is shown; its offer lives only here
                if (this.ws === socket) {
                    this._refreshStateAfterOpen(previouslyConnected, POST_OPEN_RETRY_MS, recover, first, openRead.signal, owns);
                }
                this._flushPendingAfterProfileCheck(socket);
            }
        };

        socket.onerror = () => {
            handleDisconnect();
            try { socket.close(); } catch {}
        };

        socket.onclose = (event) => {
            const signedOut = this.ws === socket && event?.code === SIGNED_OUT_CODE;
            handleDisconnect();
            if (signedOut) void this._leaveIfSignedOut(this._recoveryEpisode);
        };

        socket.onmessage = (e) => {
            if (this.ws !== socket) return;
            this._lastMessageAt = Date.now();
            try {
                const msg = JSON.parse(e.data);
                if (msg.type === 'connection_profile') {
                    if (!this._adoptServingScope(msg.profile_scope)) return;
                } else if (!this._profileMatches()) {
                    // The serving socket puts its proof first; nothing profile-bound is buffered here.
                    return;
                }
                this.emit('message', msg);
                if (msg.type) this.emit(msg.type, msg);
            } catch (err) {
                console.error('WebSocket message handling failed:', err);
            }
        };
    }

    send(msg, options = {}) {
        const payload = { ...msg };
        if (isPanicFrame(payload)) {
            void panicWithoutSocket({ ...payload.client_surface, input: payload.type === 'chat' ? 'typed_chat' : 'command' },
                this.ws, options.onPanicAccepted);
            return { status: 'intercepted', clientMessageId: '' };
        }

        if (!payload.client_message_id && payload.type === 'chat') {
            payload.client_message_id = `msg-${Date.now()}-${this._nextClientMessageId++}`;
        }
        // The frame's data-profile claim: the digest this document's core-stamped meta proves.
        // The host refuses a chat frame whose claim positively differs from the serving
        // connection's own confirmed scope (#3294); absent means no proof, admitted as before.
        if (payload.type === 'chat' && !payload.profile_scope) {
            const scope = documentScope(globalThis.document);
            if (scope) payload.profile_scope = scope;
        }
        if (payload.type === 'chat' && this.foreignProfile()) {
            // A page that proves another profile never sends into this socket: the host would
            // refuse the frame anyway (#3294), so fail locally instead of queueing it. Panic
            // and the product controls never pass through this gate.
            return { status: 'failed', clientMessageId: payload.client_message_id || '' };
        }
        if (this.ws?.readyState === WebSocket.OPEN && (payload.type !== 'chat' || this._profileMatches())) {
            try {
                this.ws.send(JSON.stringify(payload));
                this.emit('outbound_sent', {
                    clientMessageId: payload.client_message_id || '',
                    queued: false,
                    type: payload.type || '',
                });
                return { status: 'sent', clientMessageId: payload.client_message_id || '' };
            } catch {}
        }
        if (options.queue === false) {
            return { status: 'failed', clientMessageId: payload.client_message_id || '' };
        }
        if (this._pendingMessages.length >= 100) {
            const dropped = this._pendingMessages.shift();
            this.emit('outbound_dropped', {
                clientMessageId: (dropped && dropped.client_message_id) || '',
                type: (dropped && dropped.type) || '',
            });
        }
        this._pendingMessages.push(payload);
        this.emit('outbound_queued', {
            clientMessageId: payload.client_message_id || '',
            type: payload.type || '',
        });
        this._scheduleReconnect();
        this.connect();
        return { status: 'queued', clientMessageId: payload.client_message_id || '' };
    }

    isConnected() {
        return this.ws?.readyState === WebSocket.OPEN;
    }

    /** Whether the core was heard within its beat. A socket silent for longer may be dead though it still says open,
     *  until the watchdog closes it. */
    heardLately() {
        return Date.now() - this._lastMessageAt <= HEARTBEAT_MS;
    }

    /** Whether a socket of this page has opened: the `previouslyConnected` its next open carries. */
    previouslyConnected() {
        return this._wasConnected;
    }

    /** The data-profile scope this socket's server issued at accept ('' when it proves none). */
    servingProfileScope() {
        return this._servingScope;
    }

    /** A fresh scoped document can paint its own preview; after disconnect only its current socket can confirm it. */
    canShowSavedProfile() {
        return !this.foreignProfile() && (!this._profileWasDisconnected || this._profileMatches());
    }

    /** True only on POSITIVE proof that this document belongs to another data profile than the one
     *  the current socket serves (#3294); the room gates its history display on this. Unproven on
     *  either side is no proof and returns false. */
    foreignProfile() {
        const docScope = documentScope(globalThis.document);
        return Boolean(this._foreignProfile
            || (this._servingScope && docScope && this._servingScope !== docScope));
    }

    // Every subscription returns its disposer (UI resource lifecycle, P3): a
    // chat instance collects these and releases them in destroy(). Listeners
    // are a Set per event — insertion order is preserved, and subscribing the
    // same function twice collapses to one call (no such call-site exists).
    on(event, fn) {
        const set = (this.listeners[event] ||= new Set());
        set.add(fn);
        return () => set.delete(fn);
    }

    // Emit over a snapshot so a listener added during emit does not receive
    // that same emit, and a disposal during emit cannot skip a neighbor.
    // Listener errors propagate to the caller, matching the old array path.
    emit(event, data) {
        [...(this.listeners[event] || [])].forEach(fn => fn(data));
    }

    // An end and its status reach every observer: a failing one is reported and its neighbors still hear it.
    _emitEach(event, data) {
        for (const fn of [...(this.listeners[event] || [])]) {
            try { fn(data); } catch (error) { (globalThis.reportError || console.error)(error); }
        }
    }
}

export function createWS() {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    return new WS(() => `${proto}//${location.host}/ws`);
}
