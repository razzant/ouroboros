"""The recovered call event loop over the admitted host port.

Audio remains realtime speech-to-speech. Tools run on the ordinary serialized
host lane beside media; a running tool holds no fit or reconnection, since its
request is a host fact in every fit, and only the engine's own open call holds a
live switch. A provider-requested renewal asks the host to fit the whole
transcript again; transport loss continues through that same fitted history.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from websockets.exceptions import ConnectionClosed

from ouroboros import call_protocol as cp
from ouroboros.contracts.live_conversation import Audio, ContextUpdate, Interrupt, LiveHost, Respond, ToolOutputs
from .attention import Attention
from .call_setup import (NEXT_CONNECTION, RECONNECTING, hold_instead, languages_waiting, recorded_call_languages,
                         session_options)
from .input_source import InputSources
from ouroboros.contracts.realtime import RealtimeSetupError
from ouroboros.realtime_session import joined, transport_loss


# A transport bound, not a judgment: a session that keeps dropping before an answer completes or is interrupted is
# resumed this many times, then the call ends with a typed reason instead of reconnecting forever. A close the
# engine announced with `renew` is an expiry, not a drop.
UNPROVEN_RESUMES = 3

# How long a call waits for its peers before ending: nobody joining is `not_connected`, everyone
# leaving is `peers_left` (a transport bound, not a judgment).
EMPTY_CALL_GRACE_S = 15
# A candidate's own failures, settled while a connection serves: its route or transport, its engine refusing its setup
# before any generation (a refused input; an echo, item or call differing from what it was sent or said; a truncation;
# audio or an event that is not what it should be), its key, a limit on one more open or an outage (owner's A, 30.11).
# Budget and policy keep their call-wide ending; with no incumbent able to serve, every typed refusal ends the call.
CANDIDATE_CODES = ('prepared_stale', 'provider_closed', 'provider_error', 'rate_limit', 'engine_unavailable',
                   'authentication', 'input_refused', 'provider_truncation', 'session_mismatch', 'item_mismatch',
                   'item_order', 'setup_mutated', 'setup_response', 'wire', 'tool_identity', 'audio_format')
TOLD_REFUSALS = {'authentication': 'its engine refused the key for another connection',
                 'rate_limit': 'its engine limited opening another connection',
                 'engine_unavailable': 'its engine was unavailable',
                 'accounting_wait_expired': 'its host could not check spending in time'}


# How long a recognition-language change waits for its engine's acknowledgement before the list goes the renewal way
# (a transport bound on one echo, not a judgment).
LANGUAGE_ECHO_S = 10


@dataclass(frozen=True)
class _EarlierBatch(ToolOutputs):
    """A finished batch an earlier conversation issued: no native lane here, so a fit holds it or one host fact does."""
    calls: tuple = ()


async def run(host: LiveHost, *, state_dir=None):
    host.state["languages"] = recorded_call_languages(state_dir, host.hub.spec.presence_binding_id)
    host.state["serving_policy"] = True  # this call plans its serving connection against the window itself
    await _Call(host).run()


ROOM_POINTER = ("[Host fact; not owner words] New room context is in the fitted history. "
                "You may answer, act or stay silent.")
TOOL_POINTER = ("[Host fact; not owner words] The requested tool batch returned; its results are in the fitted "
                "history. You may continue from them, act or stay silent; completed effects stay done.")
# A native resume after a write whose fate is unknown claims nothing about what this conversation holds (reask_lost).
RESUMED_POINTER = ("[Host fact; not owner words] A write asking for your answer may not have reached this conversation "
                   "before it resumed, so you may not hold what it asked. You may answer, act or stay silent; completed "
                   "effects stay done.")
# A page floors its rendered ms (9,800 ms whole read 9,799 after 24 -> 48 kHz, 27.10): heard allows it, proof never.
PAGE_ROUNDING_MS = 20


class _Owed:
    """An answer the call still owes (see ``_Call.answer_due``). ``mark`` is where the asked connection's delivery
    record stood; only a row held after it that asks for this answer delivers it, and ``at`` is the first such row."""

    def __init__(self, session, *, ids=(), rows=(), pointers=(), room=False):
        self.ids, self.rows, self.room, self.pointers = tuple(sorted(ids)), tuple(rows), room, list(pointers)
        self.mark = len(getattr(session, 'held_context_rows', None) or ())
        self.at, self.delivered, self.answering = None, False, set()

    def asks(self, row):
        if self.room:  # its own words, or the pointer to them in a fit or after a resume
            return row.get('content') in (ROOM_POINTER, RESUMED_POINTER) or any(row == ask for ask in self.rows)
        return row.get('tool_call_id') in self.ids or not set(self.ids).isdisjoint(row.get('_tool_answer') or ())


class _Call:
    """Media evidence and work belong to the call, including between connections."""

    def __init__(self, host):
        self.host, self.hub = host, host.hub
        self.tool_queue, self.rows = asyncio.Queue(maxsize=32), asyncio.Queue(maxsize=256)
        self.tool_backlog = []  # taken from the queue behind a batch of another issuing conversation
        self.connected = asyncio.Event()
        self.tool_refit = asyncio.Event()
        self.pending_offers = []
        self.attention = host.state["attention"] = Attention(host)
        host.state["take_languages"] = self.take_languages
        self.inputs = InputSources(host.hub)  # each recording's media evidence until its final caption takes it
        self.session = self.last_session = None
        # played: per item, the most any eligible peer reported played (scheduling: heard, quiet); played_by (ms) and
        # played_samples: per item, the most of its audio each peer ((role, opaque id)) itself reported, never joined
        self.played, self.played_by, self.played_samples, self.audio_ms, self.pending_spoken = {}, {}, {}, {}, {}
        self.latest_spoken = {}  # each item's latest caption row: a stronger proof after it follows once (raises)
        self.interrupted, self.active_responses, self.tool_responses = set(), set(), set()
        self.receipts, self.ended_answers = {}, {}  # ended: a response's terminal receipt (no continues) -> its status
        self.response_open = self.tools_running = self.input_open = False
        self.playing_item = ""
        self.empty_since = time.monotonic()
        self.ever_attached = False
        self.peer_info = {}
        # A language call's unanswered update armed the switch: its batch's end requests it; poll, mail, offers wait.
        self.renewing = self.resume = self.provider_closed = self.language_switch = False
        self.connection_resumed, self.wedged = False, None  # (session, update) whose language update outlived its wait
        self.renewal_deadline = None
        self.input_rate = self.output_rate = 0
        self.unproven_resumes = 0  # provider drops since the last completed/interrupted answer
        self.offer_wait_event = None
        self.session_ended = asyncio.Event()  # set when the current connection is gone
        self.preparing = self.open_attempt = None
        self.preparing_options = None
        self.language_policy = None
        self.failed_preparation_revision = None
        # The structure the refused candidate was built from (host.refit_snapshot); a fit is asked again only when it
        # changes, and only after what is owed was released (release_first).
        self.failed_preparation_snapshot = self.preparing_snapshot = None
        self.release_first = False
        self.recorded_beyond, self.told_beyond = (None, ""), None  # the crossing in the room (with its text); wire
        self.told_waiting = None  # the conversation and settings already told they wait for a fresh connection
        self.told_refusals = set()  # (conversation, code) of a refused open already told
        # What waits for a connection, in order: one connection-owned worker sends it (delivery).
        self.deferred_tool_outputs = []
        self.pending_context_rows = []
        self.delivery_due = asyncio.Event()
        self.delivering = False
        self.delivered_catalog = None
        self.preparing_revision = None
        self.resume_revision = 0
        self.resume_tool_output = None
        # A fresh session starts a new provider conversation; a native resume continues it. Calls not yet
        # answered natively: id -> (conversation that issued it, resume_revision at its arrival).
        self.conversation, self.issued = 0, {}
        # Paused input is retained and replayed; words spoken into a lost connection may not be.
        self.expiry_announced = self.lost_while_speaking = False
        # An ordinary result handed to the session owes its answer (answer_due), and so does a typed room request
        # (room_due). Only a response begun after the adapter delivered it settles that, once it finishes without
        # continuing and, where the adapter records each response's end, holding it there. Speech, transcript tails
        # and receipts carry no answer identity. A response begun before delivery that speaks on is talk-over for
        # OpenAI and Grok (which write results only between responses) and for ordinary Gemini (a WHEN_IDLE result
        # waits for idle); extended thinking, unscheduled, may instead continue the call's own turn. Nothing native
        # tells which, so that answer stays owed: a fresh session's neutral pointer leaves the choice to the mind and
        # its history. That pointer carries the call ids (``_tool_answer``), or is the room pointer, and re-arms the
        # same obligation on its session, so a fresh session lost before answering owes the next one again.
        self.answer_due = self.room_due = None
        self.looked_calls = set()  # a look's fresh pointer asks for pixels its fit may lack, however it comes to be owed
        # The owner's newest words, from their start: the responses begun since (None: nothing owed) and whether what is
        # owed was recognised. One of those responses completing answers them; one cut short does not, so barge-in and a
        # request that crossed new speech stay owed, and a transcript landing after the answer finds nothing to owe.
        # A fresh fit holds recognised words, so a fresh switch owes them as room words; other words stay the gap fact's.
        self.spoken_answers, self.spoken_known = None, False
        # Input ordinals order the append-only captions and bound the current Safety exchange independently of playback.
        self.words_begun = self.words_closed = 0
        self.word_items, self.words_shut = {}, set()  # item -> its utterance; utterances closed ahead of an older one
        self.answer_words, self.item_answer, self.spoken_rows, self.answering = {}, {}, [], ""
        self.turn = cp.TURN_IDLE  # what the page was last told, independent of unsettled receipts

    async def run(self):
        writer = self.writer = asyncio.create_task(self.save_rows())
        workers = [asyncio.create_task(self.connections()), asyncio.create_task(self.tools())]
        try:
            done, _ = await asyncio.wait([*workers, writer], return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                await task
        finally:
            self.attention.revisit_at = None
            self.pending_offers[:] = [row for row in self.pending_offers if not row.get("_requested_look")]
            self.timing("offer_idle")  # teardown is no longer waiting for a turn
            # A resume never cancels tools. Actual call teardown owns and joins
            # them; the host also joins any already-dispatched side effects.
            for task in workers:
                task.cancel()
            await joined(asyncio.gather(*workers, self.close_preparation(), return_exceptions=True))
            try:
                await joined(self.finalize())
            finally:
                writer.cancel()
                await joined(asyncio.gather(writer, return_exceptions=True))
                self.timing("offer_wait_done")
        if self.hub.ended_by_ouroboros and not self.hub.ended_by_owner and not self.hub.closed:
            self.hub.send_state(cp.STATE_CLOSED, "ouroboros_bye")

    def ending(self):
        return self.hub.closed or self.hub.ended_by_owner or self.hub.ended_by_ouroboros

    async def open_candidate(self, open_, *args):
        if self.open_attempt is None and (begin := getattr(self.host, 'opening_attempt', None)) is not None:
            self.open_attempt = begin()
        return await (self.open_attempt(open_, *args) if self.open_attempt is not None else open_(*args))

    async def connections(self):
        handle = ""
        while not self.ending():  # each host lease checks its opening; an already-open lease checks adoption
            if self.tool_refit.is_set():
                if not self.resume: handle = ""
                self.tool_refit.clear()
                # The retired native tool obligation cannot hold this new
                # interaction open. Unreceipted reservations remain host-owned.
                self.active_responses.clear()
                self.tool_responses.clear()
                self.response_open = self.input_open = False
            if not handle:
                if self.last_session is not None:  # a planned resume fell back to a fresh fit
                    await joined(self.finalize())
                self.host.state.pop("refit", None)
                self.host.state.pop("refit_after_answer", None)
                self.host.state.pop("resume_handle", None)
            if handle:
                await self.close_preparation()  # native resumption stays sequential
            prepared, self.preparing = self.preparing, None
            lease = None
            if prepared is not None:
                try:
                    lease = await prepared
                except Exception as exc:
                    # The serving one is gone: a lost route, a stale or a late capacity refusal leaves one sequential
                    # fit with current values; the engine's typed refusal of this open ends the call, buying no attempt.
                    # An End accepted meanwhile is the call's ending, whatever the candidate met.
                    if self.ending():
                        return
                    if isinstance(exc, ConnectionClosed) and not transport_loss(exc):
                        raise RealtimeSetupError('provider_closed', 'provider refused the prepared connection') from exc
                    if not (isinstance(exc, (OSError, ConnectionClosed, asyncio.TimeoutError))
                            or getattr(exc, 'code', None) in ('prepared_stale', 'context_capacity')):
                        raise
            if lease is not None and (self.ending() or self.preparing_options != session_options(self.host, handle)):
                await getattr(lease, 'retire', lease.close)()
                lease = None  # no stale adoption; unless End took it, refit with the current options
            if self.ending():
                return  # End also owns a withdrawal during retire
            opening = self.session_ended
            try:
                if lease is not None:
                    self.host.state["recognition"] = tuple(self.host.state.get("languages", ()))  # its promise held
                    try:
                        result = await lease.run(self.consume)
                        if result or self.preparing is None or not self.preparation_ready():
                            await lease.close()  # native resumption/sequential replacement drains the old socket first
                    except RealtimeSetupError as exc:
                        await lease.close()
                        if exc.code != 'prepared_stale':
                            raise
                        lease = None  # this transport had already opened
                if lease is None:
                    if self.ending(): return
                    if not handle:  # a fresh session's recognition holds the recorded list it opens with
                        self.host.state["recognition"] = tuple(self.host.state.get("languages", ()))
                    result = await self.open_candidate(self.host.session, self.consume, session_options(self.host, handle))
            except RealtimeSetupError as exc:
                if exc.code != 'prepared_stale' or not handle:
                    raise
                # History moved while the resume opened and its handle is spent: a fresh fit holds the unit.
                self.resume, handle = False, ''
                continue
            except (OSError, asyncio.TimeoutError) as exc:  # includes a stale prepared lease's replacement
                if not self.conversation or self.session_ended is not opening:
                    raise  # a first open, or a connection's own lifetime, keeps its ending
                raise RealtimeSetupError('reconnect_failed', 'the voice connection could not be reopened') from exc
            if result is None:
                return
            handle = result

    async def consume(self, session):
        self.open_attempt = self.renewal_deadline = None  # adoption ends the previous opening and its quiet hint
        previous = self.last_session
        if self.resume:
            self.inputs.retire(resumed=True)  # the new clock starts only once the resume succeeds
        self.session = self.last_session = self.attention.session = session
        self.language_policy = getattr(session, "languages_take_effect", None)  # read between connections too
        if getattr(session, "recognition_held", None) is not None:  # its engine could not take the list it opened with
            hold_instead(self.host.state, self.host.state.get("recognition", ()), session.recognition_held)
        self.resume_tool_output = None
        self.expiry_announced = False
        # A native resume whose fit selected other tools declares them in its opening (Gemini's resumed setup carries
        # its selected tools), replacing the catalog last delivered; an unchanged selection keeps that record.
        before, now = (getattr(getattr(item, 'selected', None), 'tools_json', None) for item in (previous, session))
        if not self.resume or before is not None and now is not None and before != now:
            self.delivered_catalog = None  # this connection's opening declared the catalog the engine holds now
        self.connection_resumed = self.resume
        self.session_ended = asyncio.Event()
        if not self.resume:
            self.conversation += 1  # calls an earlier conversation issued can no longer be answered natively
            # Nothing here answers what the last conversation awaited. Unreceipted reservations remain host-owned.
            self.active_responses.clear()
            self.tool_responses.clear()
            self.response_open = False
            if self.answer_due is not None:  # its result reaches this session only in history, still owed
                ids = self.answer_due.ids
                self.offer_tool_answer(ids, looked=not self.looked_calls.isdisjoint(ids))
            if self.room_due is not None or self.spoken_known:  # so are the room's words and the owner's recognised ones
                self.owe_room_answer()
            self.spoken_answers, self.spoken_known = None, False
            for output, _ in self.deferred_tool_outputs:
                if output is not None:
                    self.retire_calls(output.messages)
            self.deferred_tool_outputs.clear()  # completed effects are in this adopted fresh prefix
            self.pending_context_rows.clear()
            if self.host.model.vision:
                self.attention.refit(getattr(self.host, "fitted_frame_rows", lambda: ())())
            self.refit_offers()
        else:
            self.reask_lost(previous)
        # Words drained around a cancelled worker, owed like any request. A fresh fit holds them. A native resume continues
        # a conversation that never saw them, so they take the worker's lane, ahead of their pointer.
        cancelled_mail = getattr(self.host, 'take_mail_rows', list)()
        if getattr(self.host, 'take_mail_answer', lambda: False)():
            if self.resume and cancelled_mail:
                await self.context_update(cancelled_mail, request=True)
            else:
                self.owe_room_answer()
        if not self.resume:  # a native resume goes on where it was; a fresh engine answers only what is asked of it again
            self.show_turn(cp.TURN_AWAITING if self.answer_due or self.room_due else cp.TURN_IDLE)
        self.renewing = self.resume = self.provider_closed = False
        self.input_rate = self.output_rate = 0
        self.timed_audio = False
        resumed = replacing = False
        peers = asyncio.create_task(self.peers())
        provider = asyncio.create_task(self.provider())
        children = [provider, peers, asyncio.create_task(self.mailbox()), asyncio.create_task(self.delivery())]
        try:
            while True:
                done, _ = await asyncio.wait(children, return_when=asyncio.FIRST_COMPLETED)
                for child in done:
                    try:
                        await child
                    except ConnectionClosed:
                        if child is provider:
                            raise
                        # The native reader owns the receipts and resumption authority
                        # when a microphone/context write sees the closed socket first.
                        await provider
                        if not self.provider_closed:
                            raise
                await self.rows.join()
                # Joining canonical rows yields. Native input or an answer may
                # have started since the peer loop observed its boundary; retain
                # its reader and receipt instead of cancelling a newly busy turn.
                quiet = self.refit_ready() if self.tool_refit.is_set() else self.quiet()
                if self.renewing and not self.provider_closed and not (quiet and self.handoff_proven()) and not self.ending():
                    if peers in done:
                        children.remove(peers)
                        peers = asyncio.create_task(self.peers())
                        children.append(peers)
                    continue
                break
            # Queued and running calls need no wait: their requests are host facts in the fit.
            if self.ending():
                if self.tool_refit.is_set() and self.hub.ended_by_ouroboros: await peers  # goodbye playback
                self.renewing = False
            elif self.tool_refit.is_set() and not self.resume or self.renewing and self.resume and not self.resume_allowed():
                # A capacity/catalog obligation needs a fresh fit; so does a handle the reader withdrew during the join.
                self.resume = False
                self.request_renewal()
            replacing = self.renewing
            resumed = replacing and self.resume
            return (self.host.state.get("resume_handle", "") if resumed else "") if self.renewing else None
        finally:
            self.connected.clear()
            self.hub.send_state(cp.STATE_RECONNECTING if replacing else cp.STATE_CLOSING, "provider_renewal" if replacing and not self.provider_closed else "")  # a loss announced itself
            for child in children:
                child.cancel()
            await joined(asyncio.gather(*children, return_exceptions=True))
            self.session = None
            self.session_ended.set()
            if not resumed:
                await joined(self.finalize())

    @staticmethod
    def owed_calls(output):
        return {row.get('tool_call_id') for row in output.messages
                if row.get('role') == 'tool' and row.get('tool_call_id') not in output.silent}

    async def send(self, output):
        """One native write of a tool output with its delivery record. A closed socket raises to the caller, which keeps
        the output in custody: the reader classifies the loss, a resume is owed the same output, and a fresh switch asks
        for its answer with one pointer. The effect ran once."""
        session, current = self.session, self.conversation
        owed = self.owed_calls(output)
        resume_revision = self.resume_revision
        self.arm_answer(owed, session)  # a newer result is answered only after its own delivery; an older debt joins it
        result = await session.send(output)
        self.sent_unrecorded(session, output.messages)
        self.retire_calls(output.messages)  # answered natively
        if self.conversation == current and self.session is session:  # the replacement owns its own delivery record
            # Adapters may distinguish native response writes from pixels
            # and queue acceptance. Older sessions keep send-boundary order.
            if getattr(session, 'resume_after_tool_response', False) is not None:
                previous = self.resume_tool_output
                self.resume_tool_output = (resume_revision, bool(previous and previous[1]) or bool(owed))
            self.delivered_catalog = output.tools
            delivered = getattr(self.host, 'tool_results_delivered', None)
            if delivered is not None:
                delivered(getattr(session, "held_context_rows", ()))
            if owed and self.delivered(self.answer_due):  # one its adapter dropped or still queues asks for nothing yet
                self.show_turn(cp.TURN_AWAITING, over=cp.TURN_IDLE)
        return result

    def retire_calls(self, rows):
        for row in rows:
            self.issued.pop(row.get('tool_call_id'), None)

    def refit_offers(self):
        """A fresh fit already holds every canonical fact; keep transport-only rows and one pointer to the facts."""
        facts = [row for row in self.pending_offers if row.get("_canonical")]
        if facts:
            pointer = {"role": "user", "content": "[Host fact; not owner words] The new facts are in the fitted "
                       "history. You may answer, act or stay silent."}
            if any(row.get("_requested_look") for row in facts):
                pointer["_requested_look"] = True
            self.pending_offers = [row for row in self.pending_offers if not row.get("_canonical")] + [pointer]

    async def context_update(self, rows, *, request=False):
        # Mailbox and peer rows are already canonical on the host. Check the
        # resulting fit before adding them to this connection; a refit includes
        # them in its selected input instead. A room request stays owed past its write.
        pointer = {"role": "user", "content": ROOM_POINTER}
        self.pending_offers.append(pointer)  # owns the answer before a write can yield or be cancelled
        if request:
            self.owe_room_answer(rows, pointer)
        fit_due = self.host.renewal_due() or self.renewing or self.host.state.get("refit")
        if fit_due or self.pending_context_rows or not self.connected.is_set():
            self.pending_context_rows.extend(rows)  # behind older mail, for the worker or the coming fit
            if self.connected.is_set() and (not fit_due or not self.language_switch and (
                    self.request_renewal() is False or not self.preparation_ready())):
                self.delivery_due.set()  # while a fit is still being made, what fits goes to the serving one now
            return
        # Typed words go at once and only this write holds them. A failed or cancelled one returns them, the pointer still
        # call-owned, before consume can start another connection; the native reader classifies a closed socket.
        session, self.response_open = self.session, True
        try:
            await session.send(ContextUpdate(tuple(rows)))
        except BaseException:
            self.response_open = bool(self.active_responses)
            self.pending_context_rows[:0] = rows
            raise
        self.pending_offers[:] = [row for row in self.pending_offers if row is not pointer]
        self.sent_unrecorded(session, rows)

    def timing(self, phase):
        record = getattr(self.host, "timing_event", None)
        if record is not None:
            record(phase)

    def request_renewal(self, *, resuming=False, within=None):
        if self.ending(): return False
        if not resuming and not self.cannot_serve() and self.failed_preparation_revision is not None and (
                self.failed_preparation_snapshot is None and self.failed_preparation_revision == getattr(
                    self.host, '_history_version', 0) or self.release_first
                or self.failed_preparation_snapshot is not None and self.failed_preparation_snapshot == self.snapshot()
                or (task := self.preparing) is not None and task.done() and not task.cancelled()
                and task.exception() is not None):
            # Only a successor that could be smaller, or a route that could hold more, earns another fit; none while a refused
            # candidate is settled (no candidate would stand behind it, and quiet would retire the incumbent for a fit).
            return False
        if not self.renewing:
            self.timing("requested")
        # A fresh fit wins over a requested resume while the transport is live.
        self.resume = resuming if not self.renewing else self.resume and resuming
        self.renewing = True
        if not resuming:
            self.host.state["refit"] = True
            prepare = getattr(self.host, 'prepare_session', None)
            if (prepare is not None and self.preparing is None
                    and getattr(self.session, 'silent_context_updates', False)):
                self.preparing_revision = getattr(self.host, "_history_version", 0)
                self.preparing_snapshot = self.snapshot()
                self.preparing_options = session_options(self.host, '')
                self.preparing = asyncio.create_task(self.prepare_after_answer(prepare))
        if within is not None:
            deadline = time.monotonic() + float(within)
            self.renewal_deadline = min(self.renewal_deadline, deadline) if self.renewal_deadline else deadline

    async def prepare_after_answer(self, prepare):
        """Gemini cannot take a late answer as its own words (E3): a candidate seals once the answer in flight is a row,
        read as refit_ready reads it (a response only awaiting a withheld result, or left IN_PROGRESS, is none)."""
        while not self.ending() and not getattr(self.session, 'context_updates_carry_model_role', True) and (
                self.rows.qsize() or self.pending_spoken or self.spoken_rows or self.unheard()
                or self.active_responses - self.tool_responses):
            await asyncio.sleep(.01)  # the staleness check (one refit per renewal) stays the net after the seal
        return None if self.ending() else await self.open_candidate(prepare, self.preparing_options)

    async def take_languages(self, languages):
        """The serving connection takes recorded languages in place when its adapter offers ``update_languages``;
        None leaves them to a renewal. The wait ends at its answer, the connection's end or LANGUAGE_ECHO_S."""
        session, ended = self.session, self.session_ended
        update = getattr(session, "update_languages", None)
        policy = getattr(session, "languages_take_effect", None) or self.language_policy
        if update is None and policy == NEXT_CONNECTION:
            return NEXT_CONNECTION  # setup-only engine, connected or between connections (a resume keeps its setting)
        if update is None or not self.connected.is_set():
            return None
        if getattr(session, "language_update_unanswered", False) and self.host.state.get("refit"):
            return RECONNECTING  # an earlier unanswered update is already switching: the fresh connection takes this list
        asked, gone = asyncio.ensure_future(update(languages)), asyncio.ensure_future(ended.wait())
        try:
            await asyncio.wait((asked, gone), timeout=LANGUAGE_ECHO_S, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (asked, gone):
                task.cancel()
            await asyncio.gather(asked, gone, return_exceptions=True)
        if asked.cancelled() or asked.exception() is not None or self.session is not session:
            if self.session is session and getattr(session, "language_update_unanswered", False):
                # Written and never answered: what waits behind it (this result included) is released only with this
                # connection, so the withheld-result refit switches now and the old socket retires with its late echo.
                # Its batch's end requests the switch: a later language call in it may still change the list.
                self.host.state["refit"] = self.language_switch = True
                self.wedged = session, getattr(session, "language_update", None)  # that update, not a later one
                return RECONNECTING
            return None  # unsent, refused or replaced: the list goes the renewal way
        return asked.result()

    def preparation_ready(self):
        return self.preparing is None or (self.preparing.done() and not self.preparing.cancelled()
                                         and self.preparing.exception() is None)

    async def check_preparation(self):
        task = self.preparing
        if task is None or not task.done() or not task.cancelled() and task.exception() is None:
            return
        try:
            await task
        except BaseException as exc:
            if getattr(exc, 'code', None) != 'context_capacity':
                self.preparing = None
                if self.settles(exc):
                    return await self.settle_candidate(getattr(exc, 'code', None))
                raise  # credentials, quota and policy keep their terminal contract
            revision, rejected = getattr(exc, 'source_revision', None), getattr(exc, 'proposed_schemas', None)
            measured = getattr(exc, 'source_snapshot', None)  # what the refused fit actually saw, not the request
        # The failed preparation stays visible until the rollback is recorded: "no preparation" must not read as a
        # ready successor and retire the serving socket meanwhile.
        self.failed_preparation_revision = revision if revision is not None else self.preparing_revision
        self.failed_preparation_snapshot = measured if measured is not None else self.preparing_snapshot
        if not self.cannot_serve():  # a loss, or a wedged writer, keeps its compulsory switch
            self.renewing = self.resume = False
            self.open_attempt = self.renewal_deadline = None
        note, restore = None, getattr(self.host, 'restore_serving_catalog', None)
        try:
            if restore is not None and rejected is not None:
                serving = self.serving_catalog()
                note = await restore(rejected, serving, revision)
        finally:
            self.preparing = None
        if note is not None:
            self.failed_preparation_revision = getattr(self.host, '_history_version', None)
            # The note rides the deferred enable_tools output that carried the refused tools, else it waits as a row.
            for i in reversed(range(len(self.deferred_tool_outputs))):
                output, offers = self.deferred_tool_outputs[i]
                if type(output) is ToolOutputs and offers is not None and list(output.tools) == rejected:
                    self.deferred_tool_outputs[i] = (
                        ToolOutputs((*output.messages, note), serving, silent=output.silent), offers)
                    break
            else:
                self.pending_context_rows.append(note)
        if self.cannot_serve():
            return  # read again after the rollback's await: a loss meanwhile owns the transition
        current = getattr(self.host, "_history_version", None)
        if (note is None and self.preparing_snapshot is None and revision is not None and current is not None
                and revision != current):
            self.request_renewal()  # a host without a structural snapshot: the changed view gets its fit first
            return
        self.host.state.pop('refit', None)
        self.tool_refit.clear()
        self.release_first = self.preparing_snapshot is not None and bool(  # what is owed goes out first
            self.deferred_tool_outputs or self.pending_context_rows or self.pending_offers)
        self.delivery_due.set()

    async def record_beyond(self):
        """At the receipt that first shows this serving conversation past its engine's declared window: the host fact
        goes into the room at once, whatever later receipts or the connection do; recording it re-arms no fit."""
        take = getattr(self.host, 'beyond_window_fact', None)
        text = take() if take is not None and self.recorded_beyond[0] != self.conversation else None
        if text is not None:
            await self.host.record_fact(text)
            self.recorded_beyond = (self.conversation, text)  # after the record: a cancelled one is recorded again

    def tell_beyond_window(self):
        """Its one silent wire delivery, while nothing is owed an answer (a requested call, its result, an owed answer,
        an offer awaiting one, a look the mind asked for that is now due, or a written ask still open would be spoken
        with it). Tried after each native batch and from the peers worker, so an obligation that clears locally lets it
        go."""
        conversation, text = self.recorded_beyond
        if (conversation != self.conversation or self.told_beyond == conversation or self.issued or self.answer_due
                or self.response_open or self.deferred_tool_outputs or self.room_due or self.pending_offers
                or self.attention.revisit_due()):
            return
        self.told_beyond = conversation
        self.pending_context_rows.append({"role": "user", "content": "[Host fact; not owner words]\n" + text,
                                          "_canonical": True})
        self.delivery_due.set()

    async def tell(self, text):
        """One host fact: in the room's record first, then owed silently to the serving connection."""
        await self.host.record_fact(text)
        self.pending_context_rows.append({"role": "user", "content": "[Host fact; not owner words]\n" + text,
                                          "_canonical": True})

    async def settle_stale_successor(self):
        """At the quiet commitment point, while this connection still owns its socket (it closes the moment consume
        returns): a ready candidate that adoption would refuse is closed instead of retiring a live incumbent, and a
        fresh candidate is asked for the current history; until one is ready, or if none may be asked, the incumbent
        serves what is owed. True when the candidate was stale."""
        lease = self.preparing.result() if self.preparing is not None and self.preparation_ready() else None
        if lease is None or not (self.preparing_options != session_options(self.host, '') or getattr(lease, 'stale', lambda: False)()):
            if lease is not None and getattr(lease, 'catch_up', lambda: True)() is None:  # only an adoptable one's tail
                await lease.measure_catch_up()  # the tail it would write, measured while this connection serves
                return True  # re-read everything at the next quiet boundary
            return False
        reader = getattr(lease, 'reader', None)
        failed = reader is not None and reader.task.done()
        error = reader.task.exception() if failed and not reader.task.cancelled() else None
        await self.close_preparation()
        if self.hub.closed or self.hub.ended_by_owner:
            return True  # End took the transition during the close
        if error is not None and not self.settles(error):
            raise error  # what its waiting reader read follows the same rule as a failed open
        if self.provider_closed:
            return True  # a real loss took the transition during the close
        if failed:  # its own transport or engine refused it while waiting: settled like a failed open
            await self.settle_candidate(getattr(error, 'code', None))
            return True
        if self.request_renewal() is False:  # the replacement stays this renewal; none may be asked: it ends here
            self.renewing = False
            self.open_attempt = None
            self.host.state.pop('refit', None)
            self.tool_refit.clear()
        self.delivery_due.set()  # until the next candidate is ready the incumbent serves what is owed (typed words)
        return True

    def handoff_proven(self):
        """No yield follows this before the incumbent retires: a ready candidate adoption would refuse, or whose tail
        is unmeasured since the peers worker's last check, sends the decision back to it."""
        if self.resume or self.preparing is None or not self.preparation_ready():
            return True
        lease = self.preparing.result()
        return (getattr(lease, 'catch_up', lambda: True)() is True and not getattr(lease, 'stale', lambda: False)()
                and self.preparing_options == session_options(self.host, ''))

    def settles(self, exc):
        """A candidate's own failure is settled; with no incumbent able to serve, the engine's typed refusal ends the call
        (the compulsory open would meet it again), and only a lost route or a stale lease leaves a sequential fit."""
        if isinstance(exc, RealtimeSetupError):
            return exc.code == 'prepared_stale' or not self.cannot_serve() and (exc.code in CANDIDATE_CODES or (
                exc.code == 'accounting_wait_expired' and getattr(exc, 'incumbent_checked', False)))
        return isinstance(exc, (OSError, ConnectionClosed, asyncio.TimeoutError))

    def cannot_serve(self):
        """Only a switch helps an incumbent that is lost, or whose language update outlived its wait unanswered."""
        return self.provider_closed or bool(getattr(self.session, "language_update_unanswered", False)) and (
            self.wedged == (self.session, getattr(self.session, "language_update", None)))

    async def settle_candidate(self, code=None):
        """A failed candidate while this connection serves: it serves what is owed; another candidate is asked only when
        the structure changes (the latch); a promised catalogue or language list stays armed for the next completed
        answer, and the mind is told once, in the room's record. An incumbent that cannot serve keeps its switch."""
        if self.cannot_serve():
            return
        self.latch()  # held while its facts are recorded; stamped again once they are
        self.renewing = self.resume = False
        self.open_attempt = self.renewal_deadline = None  # recording can yield to a new renewal
        self.host.state.pop('refit', None)
        self.tool_refit.clear()
        if code in TOLD_REFUSALS and (self.conversation, code) not in self.told_refusals:
            await self.tell(f"A fresh connection for this call could not open: {TOLD_REFUSALS[code]}. This connection "
                            "keeps serving; if it ends, the host opens another as usual.")
            self.told_refusals.add((self.conversation, code))  # after the record: a cancelled one is told again
        waiting = [what for what, pending in (
            ("the tool catalog I asked for", self.session is not None and list(self.host.schemas) != list(self.serving_catalog())),
            ("the recorded recognition languages", languages_waiting(self.host.state)))
            if pending]
        if waiting:
            self.host.state["refit_after_answer"] = True
            if self.told_waiting != (self.conversation, tuple(waiting)):
                await self.tell(f"The fresh connection that would carry {' and '.join(waiting)} could not open; this "
                                "connection keeps its earlier setting, and after the next completed answer the host asks "
                                "a fresh one again.")
                self.told_waiting = (self.conversation, tuple(waiting))
        if self.cannot_serve() or self.hub.closed or self.hub.ended_by_owner:
            return  # a loss or End during the record owns the transition
        self.latch()  # the recorded facts are part of the structure it is latched against
        self.release_first = bool(self.deferred_tool_outputs or self.pending_context_rows or self.pending_offers)
        self.delivery_due.set()

    def latch(self):
        self.failed_preparation_revision = getattr(self.host, '_history_version', 0)
        self.failed_preparation_snapshot = self.snapshot()

    def snapshot(self):
        take = getattr(self.host, 'refit_snapshot', None)
        return take() if take is not None else None

    def serving_catalog(self):
        if self.delivered_catalog is None:
            # External sessions need only the public selected catalog, never .tools.
            self.delivered_catalog = tuple(json.loads(self.session.selected.tools_json))
        return self.delivered_catalog

    async def serving_fits(self, rows):
        """The host's estimate of room: it decides whether a coming fit should hold what is owed, never whether the
        serving connection may take it. Only the engine's own refusal of a write ends the call."""
        check = getattr(self.host, 'delivery_fits', None)
        return check is not None and await check(rows, self.serving_catalog())

    async def delivery(self):
        """This connection's one sender of what waited for it. It dies with the connection, so nothing it was measuring
        can land on a successor: what it has not written stays in custody for a native resume, or is held by a fresh fit.
        The reader and audio never wait on its measures. A closed socket raises to consume, whose reader classifies it."""
        while True:
            await self.delivery_due.wait()
            await self.connected.wait()
            self.delivery_due.clear()
            if not self.hub.ended_by_ouroboros:  # a goodbye needs only playback
                await self.release_serving()

    def fit_on_its_way(self):
        return self.renewing and not self.resume

    async def custody_write(self, write):
        # Quiet waits for this: a planned switch must not cancel a write and then have to guess what it did.
        self.delivering = True
        try:
            await write
        finally:
            self.delivering = False

    async def release_serving(self):
        try:
            await self.release_owed()
        finally:
            self.release_first = False  # what was owed has had its pass; a fit may be asked again

    async def release_owed(self):
        # Only delivery() runs this. Obligations leave custody only after a successful fitting delivery. A refit obligation
        # withholds them from this retiring connection, and a refusal counts only if no fresh fit is coming to hold them.
        while self.deferred_tool_outputs and not self.tool_refit.is_set():
            output, offers = self.deferred_tool_outputs[0]
            if isinstance(output, _EarlierBatch):  # no native lane: a coming fit holds it, else one host fact here
                if self.fit_on_its_way() or self.host.state.get("refit"):
                    return
                await self.write_earlier_batch(output, offers)
                continue
            rows = output.messages
            # Withheld for a fit (an admitted output left no offers): with none coming, the serving connection takes
            # it, as its saved range view with the exact reader when one exists.
            if offers is not None and not await self.serving_fits(rows):
                if self.fit_on_its_way():
                    return
                fallback = getattr(self.host, 'tool_result_fallback', None)
                rows = tuple((await fallback(rows, self.serving_catalog()) if fallback else None) or rows)
            await self.connected.wait()
            if self.owed_calls(output):
                self.response_open = True
            refit = False
            tools = output.tools if offers is None else self.serving_catalog()
            if offers is None and self.connection_resumed and getattr(self.session, 'selected', None) is not None:
                # The result survives a failed write, not a full catalog from before this opening's fit.
                tools = tuple(self.host.schemas)
                needs_renewal = getattr(self.session, 'tools_need_renewal', None)
                if needs_renewal is not None and needs_renewal(tools):
                    tools, refit = self.serving_catalog(), True
            await self.custody_write(self.send(ToolOutputs(rows, tools, silent=output.silent)))
            self.deferred_tool_outputs.pop(0)
            self.pending_offers[:] = [row for row in self.pending_offers if all(row is not offer for offer in offers or ())]
            if refit:
                self.request_renewal()  # a genuine new declaration follows the result at a quiet boundary
        rows = tuple(self.pending_context_rows)
        if rows and not self.tool_refit.is_set():
            if not await self.serving_fits(rows) and self.fit_on_its_way():
                return
            await self.connected.wait()
            # The last wait before the write: my held notes' rows no connection took stand only under links heard now.
            standing = getattr(self.host, 'standing_context_rows', None)
            sent = tuple(await standing(rows)) if standing is not None else rows
            if self.tool_refit.is_set() or not self.connected.is_set():
                return
            if sent:
                await self.custody_write(self.session.send(ContextUpdate(sent, respond=False)))
                self.sent_unrecorded(self.session, sent)
            self.pending_context_rows[:] = [row for row in self.pending_context_rows if all(row is not old for old in rows)]

    async def write_earlier_batch(self, batch, offers):
        """One host fact on the serving connection for a batch it never issued: names, exact arguments and results (or
        the saved range with its reader), no call id and no pointer to a fit; an answer is asked for unless all silent."""
        results = [row for row in batch.messages if row.get("role") == "tool"]
        fallback = getattr(self.host, 'tool_result_fallback', None)
        shown = {row.get("tool_call_id"): row.get("content") for row in
                 ((await fallback(results, self.serving_catalog()) if fallback and results else None) or results)}
        owed = sorted(self.owed_calls(batch))
        lines = [f"{call['function']['name']}({call['function'].get('arguments') or ''}): "
                 f"{shown.get(call['id'], 'no result was recorded for it')}" for call in batch.calls]
        fact = {"role": "user", "content": "[Host fact; not owner words] A tool batch requested on an earlier connection "
                "of this call finished; this connection never issued it, so its results are here:\n" + "\n".join(lines)
                + ("\nYou may continue from them, act or stay silent; completed effects stay done." if owed else "")}
        if owed:
            fact["_tool_answer"] = owed
        update = ContextUpdate((fact, *(row for row in batch.messages if row.get("role") != "tool")), respond=bool(owed))
        await self.connected.wait()
        self.response_open = self.response_open or bool(owed)  # its answer is asked for: quiet waits for it
        try:
            await self.custody_write(self.session.send(update))
        except BaseException:
            self.response_open = bool(self.active_responses)
            raise
        self.sent_unrecorded(self.session, update.messages)
        self.deferred_tool_outputs.pop(0)
        for offer in offers or ():  # a pointer shared with other batches keeps only the ids still owed elsewhere
            left = [cid for cid in offer.get("_tool_answer") or () if cid not in owed]
            if left:
                offer["_tool_answer"] = left
            else:
                self.pending_offers[:] = [row for row in self.pending_offers if row is not offer]

    async def close_preparation(self):
        task, self.preparing = self.preparing, None
        if task is None:
            return
        if not task.done():
            task.cancel()
        [lease] = await joined(asyncio.gather(task, return_exceptions=True))
        if lease is not None and not isinstance(lease, BaseException):
            await getattr(lease, 'retire', lease.close)()

    def refit_ready(self):
        return (self.preparation_ready() and not self.input_unsettled()
                and not (self.active_responses - self.tool_responses)
                and not self.pending_spoken and not self.spoken_rows and not self.unheard() and not self.delivering)

    def input_unsettled(self):
        """Words being said or awaiting recognition, by the adapter's own fact where it has one: a VAD edge or an older
        utterance's transcript moves ``input_open``. Read apart from ``renewal_ready``, which an open call also holds."""
        return self.input_open or bool(getattr(self.session, 'input_pending', False))

    def audio_duration(self, item):
        return round(self.audio_ms.get(item, 0), 6)  # its PCM's exact length: a float sum's error stays below 1 ns

    def confirmed_by(self, item):
        """The peer ``(role, opaque id)`` whose own reports alone covered all of this item's audio, a meeting peer before
        the owner, once its answer's terminal receipt says it completed whole (not continued, cut short or interrupted):
        its rendered samples equal all the hub sent it (``offered_samples``), else its ms reach the exact PCM length.
        ``heard`` (any peer's, less ``PAGE_ROUNDING_MS``) only schedules. Captions or partial audio confirm nothing."""
        if item in self.interrupted or self.ended_answers.get(self.item_answer.get(item)) != "completed":
            return None
        reports, whole, samples = self.played_by.get(item, {}), self.audio_duration(item), self.played_samples.get(item, {})
        fed = round(whole * self.output_rate / 1000)  # where a peer counted samples, they alone decide
        return next((peer for peer in sorted(reports, key=lambda peer: peer[0] != cp.PEER_MEETING) if (0 < samples[peer]
                     == self.hub.offered_samples(peer[1], item, fed) if peer in samples else 0 < reports[peer] >= whole)), None)

    def awaits_receipt(self, item):
        """A call a skill opened finishes a played answer's caption at that answer's terminal receipt, the earliest a
        meeting peer's playback can confirm it (``confirmed_by``), in whatever order caption, reports and receipt came."""
        answer = self.item_answer.get(item)
        return (self.hub.spec.opened_by == cp.OPENED_BY_SKILL and item not in self.interrupted and bool(answer)
                and answer not in self.ended_answers)

    async def spoken_played(self, item):
        if item in self.pending_spoken:  # heard closes its caption; only confirmed_by proves it (finish_spoken)
            if (self.heard(item) or self.confirmed_by(item)) and not self.awaits_receipt(item):
                await self.finish_spoken(item, completed=True)
        elif (row := self.latest_spoken.get(item)) and self.raises(row, peer := self.confirmed_by(item)):
            # A proof after its row (a reconnect's finalize, heard short of whole, the page before the meeting) follows
            # once: the same words beside them, or on that row while it still waits for words to close.
            if row.get("replace") or not any(row is waiting for _, waiting in self.spoken_rows):
                row = {key: value for key, value in row.items() if key != "replace"}  # a proof never replaces words
                self.spoken_rows.append((self.answer_words.get(self.item_answer.get(item), 0), row))
            self.latest_spoken[item] = row
            row.update(completed=True, played_ms=self.played_by[item][peer], played_by=peer[0], played_peer=peer[1])
            await self.write_spoken(self.words_closed)

    @staticmethod
    def raises(row, peer):
        """Whether ``peer``'s playback proves more than ``row`` carries: any proof of words not yet played whole, a
        meeting peer's where none or only the owner's page proved them. Interrupted words prove nothing more."""
        return peer is not None and not row["interrupted"] and (
            not row["completed"] or peer[0] == cp.PEER_MEETING != row.get("played_by"))

    def heard(self, item):
        return self.played.get(item, 0) > 0 and self.played[item] >= int(self.audio_duration(item)) - PAGE_ROUNDING_MS

    def unheard(self):
        return any(item not in self.interrupted and not self.heard(item) for item in self.audio_ms)

    def quiet(self):
        return not self.quiet_blockers()

    def quiet_blockers(self):
        blocked = [name for name, active in (
            ("response_open", self.response_open), ("input_open", self.input_open), ("delivering", self.delivering),
            ("pending_spoken", bool(self.pending_spoken or self.spoken_rows)), ("unheard", self.unheard())) if active]
        if self.session is None:
            blocked.append("connection")
        elif not self.session.renewal_ready:
            blocked.extend(getattr(self.session, "renewal_blockers", ("session.renewal_ready",)))
        return tuple(blocked)

    def track_offer_wait(self):
        pending = self.pending_offers or self.attention.revisit_due()
        event = "offer_wait:" + ",".join(self.quiet_blockers()) if pending else "offer_idle"
        if event != self.offer_wait_event:
            self.timing(event)
            self.offer_wait_event = event

    async def finish_spoken(self, item, *, interrupted=False, completed=False):
        caption = self.pending_spoken.pop(item, None)
        if caption is not None:
            completed = (peer := self.confirmed_by(item) if completed else None) is not None  # never heard alone
            row = dict(speaker="ouroboros", item_id=item, heard=False, interrupted=interrupted, completed=completed,
                       played_ms=self.played_by[item][peer] if peer else self.played.get(item, 0), **caption,
                       **(dict(played_by=peer[0], played_peer=peer[1]) if peer else {}))
            self.spoken_rows.append((self.answer_words.get(self.item_answer.get(item), 0), row))
            if (held := self.latest_spoken.get(item)) is None:
                self.latest_spoken[item] = row  # its first row carries its own proof
            else:  # a later final keeps the proof already written; a replacement brings only its words
                self.latest_spoken[item] = dict(held, text=row["text"], replace=True) if caption.get("replace") else held
                await self.spoken_played(item)  # a proof already due follows it
            await self.write_spoken(self.words_closed)

    async def write_spoken(self, closed):
        """Queue ready captions in finish order, without waiting on other replies. Input captions, converted batches
        and connection endings settle their input positions; playback never closes input words."""
        self.words_closed = max(self.words_closed, closed)
        while self.words_closed + 1 in self.words_shut:
            self.words_closed += 1
        self.words_shut = {number for number in self.words_shut if number > self.words_closed}
        ready = [row for need, row in self.spoken_rows if need <= self.words_closed]
        self.spoken_rows = [(need, row) for need, row in self.spoken_rows if need > self.words_closed]
        for row in ready:
            await self.rows.put(dict(row))  # freeze this proof before any later playback report

    async def caption(self, data):
        speaker, item = data["speaker"], data["item_id"]
        text = ("[Partial transcript] " if data.get("incomplete") else "") + data["text"]
        if speaker == "owner":
            # A final closes only its own words while the adapter still reports newer speech.
            self.input_open = not data["final"] or (self.input_open and bool(getattr(self.session, 'input_pending', False)))
            self.spoken_known |= bool(data["final"] and data["text"] and self.spoken_answers is not None)
            if item not in self.word_items:
                self.inputs.identify(item, final=data["final"])
        self.hub.send_caption(speaker, text, data["final"], item, replace=bool(data.get("replace")))
        if data["final"]:
            if speaker == "ouroboros":
                self.pending_spoken[item] = dict(text=text, **({"replace": True} if data.get("replace") else {}))
                if item in self.interrupted:
                    await self.finish_spoken(item, interrupted=True)
                else:
                    await self.spoken_played(item)
            else:
                words = self.word_items.get(item)
                if (untracked := words is None):  # an item never named: the oldest still open that no item names, if any
                    named = set(self.word_items.values())
                    words = next((number for number in range(self.words_closed + 1, self.words_begun + 1)
                                  if number not in self.words_shut and number not in named), 0)
                    if item:
                        self.word_items[item] = words  # its repeat closes nothing more, nor later words
                heard, label = self.inputs.caption_source(
                    item, untracked=untracked, begun=self.words_begun, complete=not data.get("incomplete"),
                    audio_ms=data.get("audio_ms"))
                if data["text"]:  # an empty final is a recognition that failed: it closes its words and says none
                    await self.rows.put(dict(speaker=speaker, text=text, item_id=item, heard=heard, _speech_index=words,
                        **({"speaker_label": label} if label else {}),
                        **({"replace": True} if data.get("replace") else {})))  # a later recognition of these words
                if words > self.words_closed:
                    self.words_shut.add(words)
                await self.write_spoken(self.words_closed)

    async def save_rows(self):
        while True:
            row = await self.rows.get()
            try:
                if through := row.get("call_input_through"):
                    self.host.advance_call_observations(through=through)
                elif "tool_request" in row:  # ordered with the captions that led to it
                    requested = getattr(self.host, "tool_requested", None)
                    if requested is not None:
                        await requested(row["tool_request"])
                else:
                    index, positioned = row.pop("_speech_index", 0), getattr(self.host, "positioned_caption", None)
                    await (positioned(index, **row) if positioned is not None else self.host.caption(**row))
            finally:
                self.rows.task_done()

    async def finalize(self):
        session, self.last_session = self.last_session, None
        if session is not None:
            for event in session.final_captions():
                await self.caption(event.data)
        for item in tuple(self.pending_spoken):
            await self.finish_spoken(item, interrupted=item in self.interrupted)
        await self.write_spoken(self.words_begun)  # an ending connection waits for no words
        self.inputs.retire(resumed=False)
        self.word_items.clear()
        drain = asyncio.create_task(self.rows.join())
        try:
            done, _ = await asyncio.wait((drain, self.writer), return_when=asyncio.FIRST_COMPLETED)
            if self.writer in done:
                await self.writer
            await drain
        finally:
            drain.cancel()
            await asyncio.gather(drain, return_exceptions=True)

    async def tools(self):
        while True:
            calls = [self.tool_backlog.pop(0) if self.tool_backlog else await self.tool_queue.get()]
            while not self.tool_queue.empty():
                self.tool_backlog.append(self.tool_queue.get_nowait())
            # One batch, one issuer: the current conversation's calls are answered natively, never in an old one's fact.
            issuer = lambda call: self.issued.get(call["id"], (None,))[0]
            while self.tool_backlog and issuer(self.tool_backlog[0]) == issuer(calls[0]):
                calls.append(self.tool_backlog.pop(0))
            self.tools_running = True
            self.hub.send_activity("working", ", ".join(call["function"]["name"] for call in calls))
            try:
                await self.rows.join()
                if self.hub.closed or self.hub.ended_by_owner:
                    continue  # End starts nothing queued; the request stays a host fact and records as not run
                changes = await self.host.tool_batch(calls)
                if self.hub.closed or self.hub.ended_by_owner:
                    continue  # the batch is history, whatever End left unstarted; an ending call delivers nothing more
                images, silent = self.attention.tool_outputs(calls, changes)
                for image in images:
                    await self.host.observe_context(image)  # exact requested pixels survive a fresh engine projection
                completed_in = self.conversation  # a session adopted before its last row lacks it and is refitted below
                if not self.tool_refit.is_set():
                    await self.connected.wait()
                owed = [call["id"] for call in calls if call["id"] not in silent]
                ordinary = bool(owed)
                looked = any(call["function"]["name"] == "attend" and call["id"] not in silent for call in calls)
                if looked:
                    self.looked_calls.update(owed)
                # Native outputs answer only the issuing conversation. A session fitted after this batch
                # completed holds its unit in setup; any other gets a fresh one, never an orphan result.
                native = {self.issued.get(call["id"], (completed_in,))[0] for call in calls} == {self.conversation}
                # 28.10: Gemini cannot change a live session's declarations; a call that enabled desktop
                # tools kept asking for tools it never received. Such an engine renews at this boundary.
                offline_tools = getattr(self.session, "tools_need_renewal", None)
                needs_fit = (not native or self.host.state.get("refit") or self.host.renewal_due()
                             or (offline_tools is not None and offline_tools(tuple(self.host.schemas))))
                if not needs_fit and (self.resume or images):
                    # Fresh projection can collapse a prior frame that this socket
                    # still holds. Price the complete native delivery, images too.
                    needs_fit = not await self.host.delivery_fits(
                        tuple(changes) + tuple(images), self.serving_catalog())
                # Ownership is read after every wait above: a session adopted meanwhile holds the unit in its fit.
                if not native or self.conversation != completed_in:
                    for call in calls:
                        self.issued.pop(call["id"], None)
                if self.conversation != completed_in:
                    if ordinary and not self.hub.ended_by_ouroboros:
                        self.offer_tool_answer(owed, looked=looked)
                    continue
                output = ToolOutputs(tuple(changes) + tuple(images), tuple(self.host.schemas), silent=silent)
                if (self.renewing and not self.resume) or self.tool_refit.is_set() or needs_fit:
                    if not self.hub.ended_by_ouroboros and not (native or ordinary):
                        # All silent, from an earlier conversation: no fit is asked for it; one silent host fact here.
                        self.deferred_tool_outputs.append((_EarlierBatch(
                            output.messages, output.tools, output.silent, tuple(calls)), []))
                        self.delivery_due.set()
                    elif not self.hub.ended_by_ouroboros:
                        # Results and execution receipts are already canonical.
                        # Waiting for quiet would deadlock on the withheld result.
                        offers = []
                        if ordinary:
                            offers = [{**image, "_canonical": True} for image in images]
                            self.pending_offers.extend(offers)
                            offers.append(self.offer_tool_answer(owed, looked=looked))  # leaves custody with a withheld output
                        if needs_fit or not self.renewing:
                            self.request_renewal()
                        self.tool_refit.set()
                        # A unit no native write can deliver waits for its fit here too, its pointer behind it.
                        self.deferred_tool_outputs.append((output if native else _EarlierBatch(
                            output.messages, output.tools, output.silent, tuple(calls)), offers))
                        if not self.renewing:
                            self.tool_refit.clear()
                            self.delivery_due.set()
                    # A deliberate goodbye needs only playback, no further
                    # native result or connection that could cut it short.
                else:
                    if ordinary:
                        # An ordinary result requests continuation. Between the
                        # write and its native answer, quiet must not reopen the
                        # session and swallow the opening's first spoken words.
                        self.response_open = True
                    await self.write_admitted(output, completed_in)
                if len(silent) == len(calls) and not self.active_responses and self.conversation == completed_in:
                    self.response_open = False
            finally:
                for _ in calls:
                    self.tool_queue.task_done()
                self.attention.awaited = None  # a look's claim ends with its batch, written or handed to a fit
                self.tools_running = self.language_switch = False
                self.hub.send_activity("idle")

    async def write_admitted(self, output, conversation):
        """An output that needs no fit, written at most once here. If it must wait, behind an earlier output or for a
        connection, or if the socket closes, it joins the queue already admitted (no offers, no measure): the worker of a
        resumed connection writes it; a fresh fit holds it, and consume carries its armed answer."""
        session = self.session
        if self.connected.is_set() and not self.deferred_tool_outputs:
            try:
                await self.send(output)
                return
            except ConnectionClosed:
                if self.conversation != conversation:
                    self.retire_calls(output.messages)
                    return
                if self.session is session:  # its reader is about to classify this; the next ready delivers it
                    self.deferred_tool_outputs.append((output, None))
                    return
        else:
            self.arm_answer(self.owed_calls(output), session)
        self.deferred_tool_outputs.append((output, None))
        self.delivery_due.set()

    async def reader_wrote(self, write):
        """The reader's own write meeting a closed socket never stops it reading: its next receive classifies that loss."""
        try:
            await write
        except ConnectionClosed:
            return False
        return True

    async def interrupt(self):
        self.hub.flush()  # the page drops this audio whatever the socket can still be told
        self.show_turn(cp.TURN_IDLE, over=cp.TURN_ANSWERING)  # the next answer is news even before this one's receipt
        writable = await self.reader_wrote(self.session.send(Interrupt("", 0)))
        for item in tuple(self.audio_ms):
            if item in self.interrupted or self.heard(item):
                continue
            self.interrupted.add(item)
            if writable:
                played = min(self.played.get(item, 0), int(self.audio_ms[item]))
                writable = await self.reader_wrote(self.session.send(Interrupt(item, played)))
            await self.finish_spoken(item, interrupted=True)

    async def input_frames(self):
        if frames := await self.attention.deliver(self.session):
            await self.context_update(frames)

    async def provider(self):
        late_boundary = 0  # prior exchange's input frontier, never advanced by continuations or tool results
        while not (self.hub.closed or self.hub.ended_by_owner):
            refusal = None
            try:
                events = await self.session.receive()
            except (OSError, ConnectionClosed) as exc:
                if not transport_loss(exc):
                    received = getattr(exc, 'rcvd', None)
                    detail = f'{received.code} {received.reason}'.strip() if received else 'provider ended the live connection'
                    raise RealtimeSetupError('provider_closed', detail) from exc
                self.lost_connection(resuming=False)
                return
            queued = self.answer_due is not None and not self.answer_due.delivered
            settles = [due for due in (self.answer_due, self.room_due) if self.delivered(due)]  # held as this batch began
            if not events and queued and self.answer_due in settles:  # an acknowledgement alone can release a result
                self.show_turn(cp.TURN_AWAITING, over=cp.TURN_IDLE)
            for event in events:
                data = event.data
                if refusal is not None and not (event.kind == "response_done"
                        or (event.kind == "caption" and data.get("final"))):
                    continue
                if event.kind == 'audio' or event.kind == 'caption' and data['speaker'] == 'ouroboros':
                    # Refit must wait for speech to finish; continuation custody is unchanged.
                    self.tool_responses.difference_update(self.active_responses)
                    self.item_answer.setdefault(data['item_id'], self.answering)
                if event.kind == "ready":
                    if self.tool_refit.is_set():
                        continue  # a late ready cannot release work to the retiring connection
                    self.timing("ready")
                    self.input_rate, self.output_rate = data["input_rate"], data["output_rate"]
                    self.hub.set_engine_rates(self.input_rate, self.output_rate)
                    self.hub.send_state(cp.STATE_LIVE)
                    if not self.host.state.get("greeted"):
                        if not await self.reader_wrote(self.session.send(Respond(self.host.opening))):
                            continue  # never greeted: the replacement does it
                        self.host.state["greeted"] = True
                    self.connected.set()
                    if self.lost_while_speaking and not self.connection_resumed:
                        await self.offer_fact("Someone was speaking when the voice connection was lost; words said just "
                            "before this reconnection may not have been heard, and the transcript holds only what "
                            "was recognised. You may ask for a repeat, continue or stay silent.")
                    self.lost_while_speaking = False
                    self.delivery_due.set()  # what waited for a connection, mail before its answer pointer
                elif event.kind == "audio":
                    if data["rate"] != self.output_rate:
                        raise RealtimeSetupError("audio_rate", "provider changed its output rate")
                    item = data["item_id"]
                    if item in self.interrupted or self.hub.ended_by_ouroboros:
                        continue  # even an unsilenceable tool result must not play after our queued goodbye
                    if (answer := self.item_answer[item]) and answer == self.answering and answer not in self.ended_answers:
                        self.show_turn(cp.TURN_ANSWERING)  # resumed sound may come without another start
                    if self.playing_item != item:
                        self.hub.send_caption("ouroboros", "", False, item)
                        self.playing_item = item
                    self.audio_ms[item] = self.audio_ms.get(item, 0) + len(data["pcm"]) * 500 / self.output_rate
                    self.hub.play(data["pcm"], item)
                    if not getattr(self, "timed_audio", False):
                        self.timed_audio = True
                        self.timing("first_audio")
                elif event.kind == "caption":
                    await self.caption(data)
                elif event.kind == "speech_started":
                    await self.interrupt()
                elif event.kind == "input_started":
                    self.input_open = True
                    self.spoken_answers = {data["response_id"]} if data.get("response_id") else set()
                    self.words_begun += 1
                    self.inputs.start(data.get("item_id"), data.get("audio_ms"))
                    if data.get("item_id"):  # the item its transcript will name
                        self.word_items[data["item_id"]] = self.words_begun
                    if (response := data.get("response_id")) in self.answer_words:  # bind only a response already begun
                        self.answer_words[response] = self.words_begun
                        if late_boundary and self.active_responses == {response}:
                            await self.rows.put({"call_input_through": late_boundary})
                    late_boundary = 0 if response or self.active_responses else late_boundary
                    await self.reader_wrote(self.input_frames())
                elif event.kind == "input_done":
                    self.input_open = False
                    self.inputs.end(data.get("audio_ms"))
                elif event.kind == "response_started":
                    response = data["response_id"]
                    if response not in self.answer_words:
                        try:
                            self.host.response_started(response)
                        except RealtimeSetupError as exc:
                            # Take any usage and final transcript in this batch, but no new playback or tool work.
                            refusal = exc
                            continue
                        if self.active_responses:
                            late_boundary = 0  # overlapping answers cannot establish whose input this is
                        elif self.answering in self.ended_answers and not (self.issued or self.answer_due or self.tools_running):
                            late_boundary = self.answer_words.get(self.answering, 0) if hasattr(self.host, "advance_call_observations") else 0
                        if 0 < late_boundary < self.words_begun:
                            await self.rows.put({"call_input_through": late_boundary})
                            late_boundary = 0
                        self.answer_words[response] = self.words_begun
                        for due in settles:
                            if due is self.answer_due or due is self.room_due:
                                due.answering.add(response)
                        if self.spoken_answers is not None:
                            self.spoken_answers.add(response)
                    self.answering = response
                    if response not in self.receipts:
                        self.active_responses.add(response)
                    self.response_open = bool(self.active_responses) or self.response_open
                    self.show_turn(cp.TURN_ANSWERING)
                elif event.kind == "response_done":
                    response = data["response_id"]
                    if not (continues := data.get('continues')):
                        self.ended_answers[response] = data['status']
                    if data['status'] in {'completed', 'interrupted'}:
                        self.unproven_resumes = 0
                        if not continues:
                            self.answered(response)
                            if data['status'] == 'completed' and response in (self.spoken_answers or ()):
                                self.spoken_answers, self.spoken_known = None, False
                    if self.receipts.get(response) != (receipt := {k: data[k] for k in ("usage", "raw_usage", "status")}):
                        self.host.response_done(response, **receipt)
                        self.receipts[response] = receipt
                        await self.record_beyond()  # before a close in this batch can end the connection
                    self.active_responses.discard(response)
                    self.response_open = bool(self.active_responses or continues)
                    if response == self.answering or (response not in self.answer_words and not self.response_open
                            and (not self.answering or self.answering in self.ended_answers)
                            and any(e.kind == "tool_call" for e in events)):  # a tool-only answer may have no start
                        follow_up = queued and self.answer_due in settles  # released here and not answered in this batch
                        self.show_turn(cp.TURN_AWAITING if continues or follow_up else cp.TURN_IDLE)
                    for item in [item for item, answer in self.item_answer.items() if answer == response]:
                        await self.spoken_played(item)  # played before its receipt, captioned or written
                elif event.kind == "tool_call":
                    # An adapter may close the tool turn before the transcript or before delivering this call.
                    self.tool_responses.update(self.active_responses)
                    call = {"id": data["call_id"], "type": "function", "function": {
                        "name": data["name"], "arguments": data["arguments"]}}
                    self.issued[call["id"]] = (self.conversation, self.resume_revision)
                    await self.rows.put({"tool_request": call})  # a host fact before its effect, queued or not
                    await self.tool_queue.put(call)
                elif event.kind == "renew":
                    self.engine_renewal(data["resume"], data["within_s"])
                elif event.kind == "resumable":
                    self.resume_revision += 1
                    self.host.state["resume_handle"] = data["handle"]
                elif event.kind == "closed":
                    resumable = bool(data.get('resumable') and self.host.state.get('resume_handle'))
                    if not resumable and not data.get('transport_loss'):
                        # The engine's own close words (code and sentence) are the owner's reason (R15-4).
                        raise RealtimeSetupError("provider_closed", data.get("detail") or "provider ended the live connection")
                    self.lost_connection(resuming=resumable and self.resume_allowed())
                    return
            # Close settled input positions after the whole batch, including failed recognitions without a caption.
            await self.write_spoken(self.words_closed if self.input_unsettled() else self.words_begun)
            if refusal is not None:
                raise refusal
            self.tell_beyond_window()  # after the batch: a call it requested counts as owed

    def engine_renewal(self, resuming, within):
        self.expiry_announced = True
        if self.request_renewal(resuming=resuming, within=within) is False:
            self.host.state["refit_after_answer"] = True  # the engine's one-shot ask, kept past the latch for an answer

    def lost_connection(self, *, resuming):
        if not self.expiry_announced:
            self.unproven_resumes += 1
            if self.unproven_resumes > UNPROVEN_RESUMES:
                raise RealtimeSetupError('reconnect_failed', 'the voice connection kept dropping before it answered again')
        self.provider_closed = True
        self.connected.clear()
        self.lost_while_speaking |= self.input_unsettled()
        self.input_open = False  # the dead transport cannot deliver another VAD boundary
        if not self.renewing:
            self.timing('requested')
        self.renewing, self.resume = True, resuming
        if not resuming:
            self.active_responses.clear()
            self.response_open = False
        self.hub.send_state(cp.STATE_RECONNECTING, 'provider_renewal')
        self.show_turn(cp.TURN_IDLE, over=cp.TURN_ANSWERING)  # buffered audio can still play out

    def show_turn(self, turn, *, over=None):
        if turn != self.turn and over in (None, self.turn):  # ``over``: only in place of this one
            self.turn = turn  # no scheduling reads it
            self.hub.send_turn(turn)

    def delivered(self, due, session=None):
        """What asks for this answer reached the provider: its adapter (``session``, else the serving one) holds those
        rows, or the pointer asking for their answer, only after a successful native write."""
        if due is not None and not due.delivered:
            held = getattr(session if session is not None else self.session, 'held_context_rows', None) or ()
            due.at = next((index for index in range(due.mark, len(held)) if due.asks(held[index])), None)
            due.delivered = due.at is not None
        return due is not None and due.delivered

    def sent_unrecorded(self, session, rows):
        """An older session keeps no delivery record: its send boundary stands for one."""
        if session is self.session and getattr(session, 'held_context_rows', None) is None:
            for due in (self.answer_due, self.room_due):
                if due is not None and any(due.asks(row) for row in rows):
                    due.delivered = True

    def answered(self, response):
        """A response begun after delivery has finished. It answers what it also ended holding: an adapter that writes
        queued updates as a turn ends records what each response held before them."""
        ended = getattr(self.session, 'response_context_rows', {}).get(response)
        for due in (self.answer_due, self.room_due):
            if due is None or response not in due.answering or (ended is not None and due.at is not None
                                                                and len(ended) <= due.at):
                continue
            if due is self.answer_due:
                self.answer_due = None
            else:  # already-answered words offer nothing more
                self.room_due = None
                self.pending_offers[:] = [row for row in self.pending_offers if all(row is not p for p in due.pointers)]

    def resume_allowed(self):
        """A native resume needs a handle published after every call this conversation still owes natively
        and after its last native result; a read update is not published until the reader converts it."""
        if not self.host.state.get('resume_handle') or any(
                conversation == self.conversation and revision >= self.resume_revision
                for conversation, revision in self.issued.values()):
            return False
        if self.resume_tool_output is None:
            return True
        return bool(getattr(self.session, 'resume_after_tool_response', self.resume_tool_output[0] != self.resume_revision))

    def offer_tool_answer(self, ids=(), *, looked=False):
        """One pointer, whichever batches owe it. With call ids it carries their answer onto this session: only a
        response begun after the adapter holds that pointer settles it. A look answered "already visible" holds no
        row: its frame was transport state of an earlier socket, so the pointer asks for it again."""
        offered = next((row for row in self.pending_offers if row.get("content") == TOOL_POINTER), None)
        if offered is None:
            self.pending_offers.append(offered := {"role": "user", "content": TOOL_POINTER})
        if looked:
            offered["_requested_look"] = True
        if ids:
            offered["_tool_answer"] = sorted({*offered.get("_tool_answer", ()), *ids})
            self.arm_answer(ids, self.session)
            self.show_turn(cp.TURN_AWAITING, over=cp.TURN_IDLE)
        return offered

    def arm_answer(self, ids, session):
        if ids:
            self.answer_due = _Owed(session or self.last_session, ids=ids)

    def owe_room_answer(self, rows=(), pointer=None):
        """Room words, or the pointer to them, carry their answer onto this session as a result's pointer does. A room
        pointer already pending asks for them too."""
        previous = self.room_due.pointers if self.room_due is not None else ()
        pending = [offer for offer in previous if any(offer is row for row in self.pending_offers)]
        if pointer is None and not pending:
            pointer = next((row for row in self.pending_offers if row.get("content") == ROOM_POINTER), None)
            if pointer is None:
                self.pending_offers.append(pointer := {"role": "user", "content": ROOM_POINTER})
        pointers = [*pending, *([pointer] if pointer is not None else [])]
        self.room_due = _Owed(self.session or self.last_session, rows=rows, pointers=pointers, room=True)

    def reask_lost(self, previous):
        """A native resume continues a conversation that a failed write (``offer_pending``) may or may not have reached;
        that write is never repeated. An answer still owed whose ask the ``previous`` connection never held and that no
        waiting row or output carries gets one ``RESUMED_POINTER`` on this one, claiming nothing about what it holds."""
        waiting = [*self.pending_offers, *self.pending_context_rows, *(
            row for output, _ in self.deferred_tool_outputs if output is not None for row in output.messages)]
        lost = [due for due in (self.answer_due, self.room_due) if due is not None
                and not self.delivered(due, previous) and not any(due.asks(row) for row in waiting)]
        if not lost:
            return
        pointer = {"role": "user", "content": RESUMED_POINTER}
        self.pending_offers.append(pointer)
        if self.answer_due in lost:
            pointer["_tool_answer"] = list(self.answer_due.ids)
            self.arm_answer(self.answer_due.ids, self.session)
        if self.room_due in lost:
            self.owe_room_answer(pointer=pointer)

    async def peers(self):
        # The host's independent control watcher owns Stop/Panic/budget reads.
        # Awaiting those store reads here makes owner audio queue and overflow.
        while True:
            self.track_offer_wait()
            if self.hub.closed or self.hub.ended_by_owner or self.provider_closed:
                return  # End owns the call; a lost incumbent leaves its pending successor to connections()
            await self.check_preparation()
            if self.hub.closed or self.hub.ended_by_owner or self.provider_closed:
                return
            self.tell_beyond_window()  # an obligation that cleared here (a retired call, a silent look) lets it go
            if self.hub.peers():
                self.ever_attached = True
                self.empty_since = time.monotonic()
            elif time.monotonic() - self.empty_since >= EMPTY_CALL_GRACE_S:
                if self.ever_attached:
                    raise RealtimeSetupError("peers_left", "no peer is attached")
                raise RealtimeSetupError.closed("not_connected", "no one joined the call")
            if self.hub.ended_by_ouroboros:
                if not self.unheard():
                    # Do not wait for extended thinking, more input, or another
                    # native boundary after our deliberate goodbye.
                    self.renewing = False
                    return
            else:
                if self.tool_refit.is_set() and self.refit_ready() and not await self.settle_stale_successor():
                    # A withheld result's fit is taken here, between whole peer events: a planned switch never
                    # cancels a microphone write and then guesses what it did. Consume rechecks after joining
                    # its rows, so the page hears of no reconnection yet.
                    return
                if self.host.context_view_pending() and self.quiet():
                    await self.rows.join()
                    if self.quiet() and await self.host.apply_context_view():
                        self.request_renewal()
                if (self.host.renewal_due() or self.host.state.get("refit") and not self.language_switch
                        or self.host.state.get("refit_after_answer") and self.quiet()):
                    self.request_renewal()
                if self.renewing:
                    if self.quiet() and (self.resume or self.preparation_ready()):
                        self.timing("quiet")
                        if self.resume and not self.resume_allowed():
                            # No current handle covers this conversation: a fresh fit continues it.
                            self.resume = False
                            if self.resume_tool_output is not None and self.resume_tool_output[1]:
                                self.offer_tool_answer()  # always, even if the old socket spoke
                            self.request_renewal()
                            continue  # adopt the fresh result-bearing fit before offering its pointer
                        if await self.settle_stale_successor():
                            continue
                        return  # consume says "reconnecting" once the switch is committed, not before its last check
                    if self.renewal_deadline is not None and time.monotonic() >= self.renewal_deadline:
                        if self.resume and not self.resume_allowed():
                            self.resume = False
                            self.request_renewal()  # prepare a fresh successor before the engine closes
                        # 28.10: a Gemini call ended mid-sentence when the talk left no quiet moment
                        # within 30 s of an audio-span renewal. The renewal waits for the next quiet
                        # moment; a provider that closes first is resumed from its handle.
                        self.renewal_deadline = None
            # Drain bursts without sleeping per frame, but revisit this call's
            # own maintenance even when continuous PCM keeps the mixer nonempty.
            drain_until = time.monotonic() + .01
            drain_busy = False
            while not (self.hub.closed or self.hub.ended_by_owner or self.provider_closed):
                event = self.hub.next_event(0)
                if event is None:
                    break
                if isinstance(event, cp.PeerAudio) and self.input_rate:
                    self.inputs.audio(event, self.input_rate)
                    await self.session.send(Audio(event.pcm, self.input_rate))
                elif isinstance(event, cp.PeerVideo):
                    await self.attention.framed(event, self.session)
                elif isinstance(event, cp.PeerJoined):
                    self.peer_info[event.peer.peer_id] = event.peer
                    if event.peer.role == cp.PEER_MEETING:
                        self.inputs.joined(event.peer)
                        await self.offer_fact(f"Meeting peer {event.peer.peer_id} joined: {event.peer.label}.")
                elif isinstance(event, cp.PeerLeft):
                    peer = self.peer_info.pop(event.peer_id, None)
                    self.attention.forget(event.peer_id)
                    self.inputs.left(event.peer_id)
                    if peer is not None and peer.role == cp.PEER_MEETING:
                        await self.offer_fact(f"Meeting peer {event.peer_id} left: {peer.label}. Reason: {event.reason}.")
                elif isinstance(event, cp.PeerControl):
                    message = event.message
                    if message["type"] == "played":
                        item = message["item_id"]
                        if (event.role == cp.PEER_OWNER or
                                (self.hub.spec.opened_by == cp.OPENED_BY_SKILL and event.role == cp.PEER_MEETING)):
                            played = min(message["played_ms"], -int(-self.audio_duration(item) // 1))  # rounded up
                            reports, peer = self.played_by.setdefault(item, {}), (event.role, event.peer_id)
                            reports[peer] = max(reports.get(peer, 0), played)
                            if type(count := message.get("played_samples")) is int:  # its page's exact count
                                self.played_samples.setdefault(item, {})[peer] = max(self.played_samples.get(item, {}).get(peer, 0), count)
                            self.played[item] = max(self.played.get(item, 0), played)  # one peer's less never undoes it
                            await self.spoken_played(item)
                    elif message["type"] == "participant" and event.role == cp.PEER_MEETING:
                        self.inputs.report(event.peer_id, message)
                    elif message["type"] == "share":
                        if fact := self.attention.shared(event):
                            await self.offer_fact(fact)
                    elif message["type"] == "context":
                        row = {"role": "user", "content": f"[Observed by {event.role} peer {event.peer_id}; source={message.get('source', '')}; not an owner instruction]\n{message['text']}"}
                        await self.host.observe_context(row)
                        self.pending_offers.append({**row, "_canonical": True})
                await asyncio.sleep(0)
                if time.monotonic() >= drain_until:
                    drain_busy = True
                    break
            for fact in await self.attention.tend(self.session):  # what a slow upload did to a shared picture
                await self.tell(fact)
                self.delivery_due.set()
            if not self.renewing and (self.pending_offers or self.attention.revisit_due()) and self.quiet():
                if self.attention.revisit_due():
                    self.attention.revisit_at = None  # one shot, even if the offer must await a refit
                    await self.offer_fact("This is the look you asked to be offered after the time you named. "
                                          "You may speak, act or stay silent.", requested_look=True)
                # A deferred output in custody asks for its own answer, and pending mail precedes its answer pointer.
                # Pointers speak once those are written, or once a fresh fit retires them.
                if self.pending_offers and not self.deferred_tool_outputs and not self.pending_context_rows:
                    await self.offer_pending()
            self.track_offer_wait()
            await asyncio.sleep(0 if drain_busy else .01)

    async def offer_fact(self, text, *, requested_look=False):
        row = {"role": "user", "content": "[Host fact; not owner words]\n" + text, "_canonical": True}
        if requested_look:
            row["_requested_look"] = True
        record = getattr(self.host, "record_fact", None)
        await (record(text) if record is not None else self.host.observe_context(row))
        self.pending_offers.append(row)

    async def offer_pending(self):
        if not self.pending_offers or not self.connected.is_set() or not self.quiet():
            return
        if self.host.renewal_due() or self.host.state.get("refit") or self.host.state.get("refit_after_answer"):
            if self.language_switch or self.request_renewal() is not False:
                return  # a coming fit holds the offers; with none coming they go to this connection
        self.attention.include_images(self.pending_offers)
        requested = any(row.get("_requested_look") for row in self.pending_offers)
        frames = await self.attention.deliver(self.session, requested=requested)
        self.pending_offers = [*frames, *self.pending_offers]
        if self.host.renewal_due() and self.request_renewal() is not False:
            return
        # Image ACKs and the held-note read can yield to speech or other pending deliveries.
        if not self.quiet() or self.deferred_tool_outputs or self.pending_context_rows:
            return
        session, rows = self.session, tuple(self.pending_offers)
        before = getattr(self.host, 'offer_context_rows', None)
        held = await before(session, rows, lambda: self.session is session and self.quiet() and not (
            self.deferred_tool_outputs or self.pending_context_rows) and tuple(self.pending_offers[:len(rows)]) == rows) if before else ()
        if held is None:
            return
        del self.pending_offers[:len(rows)]
        self.response_open = True
        try:
            await session.send(ContextUpdate((*held, *rows)))
        except BaseException:
            # Raised or cancelled, this write may have reached the engine and asked its answer: it is neither offered
            # again nor credited. The facts it carried are in the call's history for the next fitted opening; an
            # answer the call owes keeps its own rule (``answer_due``, ``room_due``).
            self.response_open = bool(self.active_responses)
            unsent = getattr(self.host, 'unsent_context_rows', None)
            if held and unsent is not None:
                unsent(held)  # not proved delivered: owed again under the link that stands then, never this write
            raise
        self.sent_unrecorded(session, rows)

    async def mailbox(self):
        while True:
            mail = await self.host.mailbox()
            if mail:
                getattr(self.host, 'take_mail_answer', lambda: False)()
                await self.context_update(mail, request=True)
            await asyncio.sleep(.25)
