"""Task-owned stdio MCP sessions: one started, initialized server for one live task loop.

An owner opts a stdio server in with ``task_session: true`` (``mcp_client``). Its
discovery is unchanged: boot, Save, Refresh and Settings tests each list through a
fresh process. A CALL from a task's own tool loop starts one process, initializes
it once, and every later call of that same loop reuses it, so a stateful server (a
browser) keeps its state between the model's calls.

Ownership. A session lives on the exact ToolContext of the task's live loop: the
context the task's model-wait owner is bound to (``TaskModelWait.tool_context``),
never a copy (review collectors, voice views, readers) and never a process-wide
task/attempt table; the attempt only has to agree with that owner. The loop's exit
(``loop_budget._cleanup_loop_resources``, before its cold-pause early return) and
the agent turn's ``finally`` close it and retire the context, so a late thread
cannot start another. A warm owner wait inside the loop keeps it, except a moved
Presence author's park under the owner's Pause: its own processes settle before it
lends the conversation (``presence_continuation``), so that park closes it without
retiring the context. Nothing is restored after a restart, a cold Resume or that
park's Resume: the next call starts a new process. A
Settings change that alters the server, or disables it or MCP, closes it
(``retire_changed``). A call that resolved the server before such a change starts
nothing: the manager re-reads its configuration and registers the new session under
the lock its reconfiguration retires sessions under, before the worker can launch.
When a later call of the same loop starts a new process in place of an ended one
(the server left, a call timed out, a Settings change, that park), the first call
the new one answers carries one host note naming the restart and the ended
session's ``close_reason``. A replacement that never entered its transport leaves
that note for the next replacement. This connection transfers no in-memory session
state; a server may restore its own persisted state.
A window server restores the person's holds from a private file of this loop
(``window_preview.holds_env``). The host makes it before the loop's first server
with a Window, names it to every later one and removes it when the loop ends.

One worker thread runs one event loop in a clean context: it never carries, holds
or settles the invocation that started it. One coroutine enters and leaves the SDK
transport and client-session contexts, lets the session answer the server
(``ping``) while idle and notices a server that left. It waits for ``initialize``
only until the session is asked to close (a caller's deadline, a Settings change,
the loop's end): a server that never answers is then shut down, not waited for.

Per call the caller keeps the existing gates: Pause admission
(``owner_pause.operation_start``) around the submission only, the external MCP duty
``mcp_client`` retains, and a per-call hold (``tool_custody.hold_invocation``) so
the invocation lives until the call's coroutine has ended. Calls are serialized;
closing, the server's requests and a ``browser_policy`` callback
(``mcp_browser_guard``) never wait for that lock. A server's own error, ``isError``
or a protocol error, is an ordinary result. A host timeout after the request may have been sent closes the
session: the outcome stays unknown and nothing is resent. When a call's own deadline
closes the session before its request left, the TOOL is reported unsent and the
TRANSPORT's end only as observed; like a per-call runner through its transport's exit,
the invocation stays held until the worker ends, and only a confirmed end discharges
its MCP duty. After a close whose end is not confirmed, this context starts no second
process for that server: while that shutdown still runs a later call is refused and
may start one once the end is confirmed; a worker that ended without confirming it
leaves the server unavailable to this context for the rest of its loop, since nothing
can confirm that end any more. The raw ``CallToolResult`` goes back to ``mcp_client``,
which projects it.

An in-flight caller observes the addressed immediate Stop while it waits, without
waiting for the tool loop's next round. Stop closes the stdio session so the
server sees EOF even when a tool handler is still running. A cooperative server
checks cancellation before each next effect. EOF neither undoes nor confirms an
effect; no request that may have reached the server is replayed. A reply that had
already arrived is still returned when the SDK finishes handling it in a bounded time.

The process carries the installation marker and this task's process-scope marker
(``process_scope.scoped_child_env``), so task end and Panic reach it and its
descendants. "Confirmed" means only that the SDK's own stdio shutdown returned
(stdin closed; the child waited for, or its group terminated and the child reaped)
and the worker ended; the SDK returns no pid receipt and none is invented here. The
client session reads and writes through its own clones of the transport's streams,
so its exit closes only those: a server message that arrives after it waits in the
SDK's reader until that shutdown has run and closed the transport's own streams. The
closed-stream error the reader then meets, which its task group reports only after
that shutdown, does not unconfirm it; any other transport failure does.

The one-worker, one-coroutine holder shape is adapted from razzant/ouroboros#1401
``mcp_task_sessions.py`` (Andrei Kaznacheev with Ouroboros, head 4384d057), without its
task/attempt table, browser tool knowledge or handoff state.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import dataclasses
import logging
import threading
import time
import weakref
from typing import Any, Callable, Dict, Optional

from ouroboros.config import (
    MCP_TASK_SESSION_CLOSE_WAIT_SEC,
    MCP_TASK_SESSION_IDLE_POLL_SEC,
    MCP_TASK_SESSION_RETURN_WAIT_SEC,
)

log = logging.getLogger(__name__)

_SLOT = "_mcp_task_sessions"  # the owning ToolContext's attribute
_LIVE: "weakref.WeakSet[TaskSession]" = weakref.WeakSet()  # only for retire_changed; never a lookup authority
_LIVE_LOCK = threading.Lock()  # _LIVE and a context's slot lookup/create; nothing slow or blocking runs under it
_SHUTTING_DOWN = "unconfirmed: the server's shutdown is still running"  # wait_closed while the worker runs, only


class TaskSessionUnavailable(RuntimeError):
    """The tool was not submitted. An unconfirmed session exit can still bar Continue."""

    mcp_unsent_joined = True  # a refusal to use a previous session incurs no transport duty of its own

    def __init__(self, reason: str, *, pending_exit: bool = False) -> None:
        self.mcp_unsent_closing = pending_exit
        super().__init__(f"MCP_TASK_SESSION_UNAVAILABLE: {reason}")


class TaskSessionStopped(ConnectionError):
    """A confirmed task Stop closed a session while this call was waiting."""

    def __init__(self, *, sent: bool, closure: str, answered: bool = False) -> None:
        self.not_sent = not sent
        self.mcp_unsent_joined = not sent and closure in {"closed", "not started"}
        self.mcp_server_answered = sent and answered  # only a connection fact, not a validated operation result
        effect = "The call was not submitted." if self.not_sent else (
            "The call may already have had effects; its outcome is unknown. Do not replay it.")
        super().__init__(f"Stop now interrupted the MCP call. {effect} Session exit: {closure}.")

    def refusal(self):
        """Report submission and confirmed shutdown independently, just as for a deadline."""
        from ouroboros.tools.tool_result import ToolResult

        code = "OWNER_OPERATION_REFUSED" if self.not_sent else "MCP_ERROR"
        return ToolResult(
            status="blocked" if self.not_sent else "error", code=code, text=f"⚠️ {code}: {self}",
            meta={"dynamic_provider": True, "control_reason": "cancelled", "mcp_call_not_sent": self.not_sent,
                  "operation_outcome": "completed_no_effect" if self.mcp_unsent_joined else "unknown"})


def _step_stop_reason(ctx: Any) -> str:
    """Read live addressed Stop facts, not a task body or message history on the normal path."""
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from ouroboros.cancel_stop_observation import live_stop_reason
    from ouroboros.owner_pause import _member_coordinates
    from ouroboros.store import acquisition_budget

    root, tree, task_id = _member_coordinates(ctx)
    if not root or not tree or not task_id:
        return "stop_unreadable"
    try:
        with acquisition_budget(ACQUISITION_SLICE_SEC):
            return live_stop_reason(root, task_id, tree_root_id=tree)
    except Exception:  # unproven authority refuses a step; a read fault does not attest a Stop press
        return "stop_unreadable"


def _task_stopping(ctx: Any) -> bool:
    return _step_stop_reason(ctx) in {"cancelled", "task_cancelled"}


def _step_stop_callback(ctx: Any, owner: Any, client: Callable[[], Any]) -> Callable[[], str]:
    """Bind the Stop-only decision to this owner and the session's current SDK client."""
    def returned() -> bool:
        return owner.closed or getattr(client(), "mcp_call_answered", False)

    def check() -> str:
        if returned():
            return "operation_already_returned"
        reason = _step_stop_reason(ctx)
        return reason or ("operation_already_returned" if returned() else "")

    return check


class _CallDeadlineExpired(TimeoutError):
    """The host's clock, distinct from an exception delivered by the SDK."""


def _require_time(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise _CallDeadlineExpired("the MCP call's deadline expired before submission")


def _unsent(exc: BaseException) -> BaseException:
    exc.mcp_unsent_joined = True  # nothing of this call was handed to the session
    return exc


def _closed_streams_only(exc: BaseException) -> bool:
    """A task group's report that the SDK's reader/writer only met a stream the shutdown had already closed.

    ``stdio_client`` runs its shutdown (stdin closed, the child waited for or terminated) in the body's
    ``finally`` and closes its own streams only after it, before its task group ends; the session holds clones
    (``_serve``), so only that close can fail the reader. A group of these errors (a server message that arrived
    after the session ended) therefore says nothing against the shutdown. Anything else, or a bare error, is not
    read as a clean exit."""
    import anyio

    members = getattr(exc, "exceptions", None)
    return bool(members) and all(
        isinstance(member, (anyio.BrokenResourceError, anyio.ClosedResourceError)) or _closed_streams_only(member)
        for member in members)


def session_identity(cfg: Any) -> str:
    """What a live session was started from: the server's identity plus every call-lifetime choice."""
    from ouroboros import mcp_catalog

    preview = "/window_preview" if getattr(cfg, "window_preview", False) else ""
    return f"{mcp_catalog.identity(cfg)}/{cfg.enabled}/{cfg.task_session}/{cfg.browser_policy}{preview}"


def _not_live_owner(ctx: Any) -> str:
    """Why ``ctx`` may not own a session; empty for the task loop's own live context."""
    from ouroboros.model_wait import current_model_wait

    owner = current_model_wait()
    if ctx is None or owner is None or owner.closed or getattr(owner, "tool_context", None) is not ctx:
        return "this call does not come from a task's own live tool loop (a review, voice view or other derived context)"
    if str(getattr(ctx, "task_id", "") or "") != owner.task_id:
        return "the tool context and its model-wait owner name different tasks"
    attempt = getattr(ctx, "task_attempt", None)
    try:
        consistent = attempt in (None, "") or int(attempt) == owner.attempt  # agreement only, never a default
    except (TypeError, ValueError):
        consistent = False
    return "" if consistent else "the tool context and its model-wait owner name different attempts"


class _Owned:
    """The sessions one exact ToolContext owns, stored on that context."""

    def __init__(self, ctx: Any) -> None:
        # Prefer a weak ref to avoid a ctx -> _Owned -> ctx cycle on every ended turn; fall back for non-weakref stubs.
        try:
            self._owner_ref: Optional[weakref.ReferenceType[Any]] = weakref.ref(ctx)
            self._owner_strong: Any = None
        except TypeError:
            self._owner_ref = None
            self._owner_strong = ctx
        self.lock = threading.Lock()
        self.sessions: Dict[str, "TaskSession"] = {}
        self.retired = False  # its loop ended: no new session in this context

    @property
    def owner(self) -> Any:
        return self._owner_ref() if self._owner_ref is not None else self._owner_strong


def _owned(ctx: Any) -> _Owned:
    with _LIVE_LOCK:  # find-or-create-and-attach is one step: two first callers must share ONE slot (and its lock)
        owned = vars(ctx).get(_SLOT)
        if owned is None or owned.owner is not ctx:  # a copied context carries its original's reference
            owned = _Owned(ctx)
            setattr(ctx, _SLOT, owned)
        return owned


def _detach_tracebacks(exc: BaseException) -> None:
    """Drop traceback frame chains before storing an exception on a finished TaskSession."""
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        cur.__traceback__ = None
        if cur.__cause__ is not None:
            stack.append(cur.__cause__)
        if cur.__context__ is not None:
            stack.append(cur.__context__)
        for sub in getattr(cur, "exceptions", ()) or ():
            if isinstance(sub, BaseException):
                stack.append(sub)


class TaskSession:
    """One server process and its initialized client session, owned by one ToolContext."""

    def __init__(self, cfg: Any, *, stop_requested: Optional[Callable[[], bool]] = None,
                 start_deadline: float = float("inf")) -> None:
        self.cfg, self.server_id, self.identity = cfg, cfg.id, session_identity(cfg)
        self._stop_requested, self._start_deadline = stop_requested, start_deadline
        self._stopped_for_task = False
        self.guard: Any = None  # its BrowserGuard for browser policy and/or live per-step Stop
        self._masking_cfg = cfg  # immutable snapshot updated when guard attaches; survives teardown
        self.closure = ""  # once the worker ended: "closed" or "unconfirmed: ..."
        self.close_reason = ""  # why it was asked to end; once the worker ended, also how it ended by itself
        self.restarted = ""  # the host note its first answered call carries when it replaced an ended session
        self._host_env: Dict[str, str] = {}
        self._ready: concurrent.futures.Future = concurrent.futures.Future()
        self._ready_error: Optional[BaseException] = None
        self._stop, self._finished = threading.Event(), threading.Event()
        self._call_lock, self._submit_lock = threading.Lock(), threading.Lock()
        self._accepting = self._entered = self._transport_closed = False
        self._transport_claimed = False  # ordered with close before the opener, which can start a process before yielding
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_context: Optional[contextvars.Context] = None
        self._wake: Optional[asyncio.Event] = None
        self._session: Any = None
        self._calls: set = set()
        self._end_lock, self._at_end = threading.Lock(), []  # reports owed when the worker has ended
        self._thread = threading.Thread(target=contextvars.Context().run, args=(self._run,),
                                        name=f"mcp-task-session-{cfg.id}", daemon=True)

    # -- lifetime ---------------------------------------------------------------

    def usable(self) -> bool:
        return not self._stop.is_set() and not self._finished.is_set()

    def attach_guard(self, guard: Any) -> None:
        """Attach a BrowserGuard and freeze its callback tokens into ``_masking_cfg`` before worker start."""
        self.guard = guard
        if guard is not None:
            tokens = tuple(token for token in (guard.token, guard.stop_token) if token)
            self._masking_cfg = self.cfg if not tokens else dataclasses.replace(
                self.cfg, secret_values=(*self.cfg.secret_values, *tokens))

    @property
    def masking_cfg(self) -> Any:
        """``cfg`` with this session's callback tokens among the values to mask, for its launch and what comes back.
        A copy frozen when the guard attaches so teardown never unmasks readiness diagnostics."""
        return self._masking_cfg

    def start(self) -> None:
        """Start the worker; the caller holds Pause admission around this call only."""
        self._thread.start()

    def never_started(self) -> None:
        self._stop.set()
        if (guard := self.guard) is not None:
            guard.close()
            self.guard = None
        self._stop_requested = None
        self._thread = None
        self.closure = "closed"
        self._finished.set()

    def close(self, reason: str, *, task_stop: bool = False) -> None:
        """Ask the session to end (idempotent; never waits, never takes the call lock)."""
        with self._submit_lock:  # order against a queued call claiming the wire and against loop exit
            if self._stop.is_set():
                return
            self.close_reason, self._stopped_for_task = reason, task_stop
            self._stop.set()
            if (guard := self.guard) is not None:
                guard.closing()
            if self._loop is not None and self._wake is not None and not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._wake.set)

    def wait_closed(self, timeout: float) -> str:
        if self._finished.wait(max(0.0, timeout)):
            return self.closure
        return _SHUTTING_DOWN

    def _after_end(self, report: Callable[[], None]) -> None:
        """Run ``report`` once the worker has ended: now if it has, else on the worker as it ends."""
        with self._end_lock:
            if not self._finished.is_set():
                self._at_end.append(report)
                return
        report()

    def _run(self) -> None:
        loop = self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)  # this worker's own loop; nothing else runs on this thread
        failure: Optional[BaseException] = None
        try:
            try:
                loop.run_until_complete(self._serve())
            except BaseException as exc:  # noqa: BLE001 - the worker reports; nothing above it would see a raise
                failure = exc
                if self._ready.done() and not self._stop.is_set():
                    log.warning("MCP task session %s ended: %s", self.server_id, type(exc).__name__)
            with self._submit_lock:
                self._accepting = False
            # Queued submissions are refused and leftover tasks end on the loop that owns them.
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
        except BaseException:  # noqa: BLE001 - the end record below is written whatever happened
            log.warning("MCP task session %s worker cleanup failed", self.server_id, exc_info=True)
        finally:
            with self._submit_lock:
                loop.close()
            asyncio.set_event_loop(None)
            if self.guard is not None:
                self.guard.close()  # it could still get questions until the transport shutdown had run
                self.guard = None
            if getattr(self.cfg, "window_preview", False):
                from ouroboros.window_preview import retire

                retire(self._host_env)
            if not self.close_reason:  # nobody asked it to end: say how it ended, for a replacement's note
                if isinstance(failure, _CallDeadlineExpired) and not self._transport_claimed:
                    self.close_reason = "the call's deadline expired before transport launch"
                else:
                    self.close_reason = (f"its session failed: {type(failure).__name__}" if failure
                                         else "its transport ended")
            self._stop.set()
            never_launched = not self._transport_claimed or (
                not self._entered and getattr(failure, "mcp_unsent_joined", False) is True)
            self.closure = ("closed" if self._transport_closed or never_launched
                            else f"unconfirmed: {type(failure).__name__ if failure else 'transport exit'}")
            self._finished.set()
            self._stop_requested = None
            if not self._ready.done():  # a readiness failure carries this worker's actual exit evidence
                err = failure or TaskSessionUnavailable("the session closed before it was ready")
                _detach_tracebacks(err)
                self._ready_error = err
                self._ready.set_result(False)
            with self._end_lock:
                owed, self._at_end = self._at_end, []
            for report in owed:
                try:
                    report()
                except Exception:  # noqa: BLE001 - one report never strands the next
                    log.warning("MCP task session %s end report failed", self.server_id, exc_info=True)

    async def _serve(self) -> None:
        from ouroboros.mcp_client import ClientSession, _transport_factory

        launch = self.masking_cfg
        self._wake = asyncio.Event()
        with self._submit_lock:
            if self._stop.is_set():
                raise TaskSessionUnavailable("the session closed before its server was started")
            _require_time(self._start_deadline)
            self._transport_claimed = True  # the caller may now have to wait for transport cleanup
        failure: Optional[BaseException] = None
        try:
            async with _transport_factory(launch, self._host_env) as streams:
                self._entered = True
                try:
                    # Clones: the session's exit closes only these. The transport's own streams stay open through
                    # the SDK's shutdown (stdin closed, the wait, its process-group escalation), which closes them
                    # last; a server message in that window waits instead of failing the reader and cutting it short.
                    async with ClientSession(streams[0].clone(), streams[1].clone()) as session:
                        initialized = await self._initialize(session)
                        self._session, self._loop_context = session, contextvars.copy_context()
                        with self._submit_lock:
                            self._accepting = initialized and not self._stop.is_set()
                        if self._accepting:
                            self._ready.set_result(True)
                            await self._idle(streams[0])
                        with self._submit_lock:
                            self._accepting = False
                        calls = list(self._calls)
                        if calls and self._stopped_for_task and getattr(session, "mcp_call_answered", False):
                            # Stop only: the reply is here and just the SDK's own check of it (a listing) is left.
                            await asyncio.wait(calls, timeout=MCP_TASK_SESSION_RETURN_WAIT_SEC)
                        for call in calls:
                            call.cancel()
                        await asyncio.gather(*calls, return_exceptions=True)
                except BaseException as exc:  # noqa: BLE001 - raised again once the transport's own exit has run
                    failure = exc
        except BaseException as exc:  # noqa: BLE001 - the transport's own exit; a failed start is never tolerated
            if not (self._entered and _closed_streams_only(exc)):
                raise
        self._transport_closed = True  # the SDK's stdio shutdown sequence returned
        if failure is not None:
            raise failure

    async def _initialize(self, session: Any) -> bool:
        """``initialize``, unless the session is asked to close first (a server that never answers it).

        True once answered; False when closing came first: the pending request is cancelled, so the
        transport's own shutdown ends the process instead of this worker waiting for a reply forever."""
        if self._stop.is_set():
            return False
        work = asyncio.ensure_future(session.initialize())
        closing = asyncio.create_task(self._wake.wait())
        try:
            await asyncio.wait({work, closing}, return_when=asyncio.FIRST_COMPLETED)
            if work.done():
                work.result()
                return True
            return False
        finally:
            for task in (work, closing):
                if not task.done():
                    task.cancel()
            await asyncio.gather(work, closing, return_exceptions=True)

    async def _idle(self, read_stream: Any) -> None:
        """Until asked to stop or the server leaves; the SDK session answers the server meanwhile."""
        while not self._stop.is_set():
            if read_stream.statistics().open_send_streams == 0:
                self.close("the server closed its connection")
                return
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=MCP_TASK_SESSION_IDLE_POLL_SEC)
            except asyncio.TimeoutError:
                pass

    # -- calls ------------------------------------------------------------------

    def _observe_stop(self, deadline: float) -> bool:
        from ouroboros.store_access import acquisition_until

        stop_requested = self._stop_requested
        if not self._stop.is_set() and stop_requested is not None and time.monotonic() < deadline:
            with acquisition_until(deadline):  # one remaining budget across all acquisitions in the probe
                stopping = stop_requested()
            if stopping:
                self.close("the task received Stop now", task_stop=True)
        return self._stopped_for_task

    def _stopped_call(self, *, sent: bool = False) -> TaskSessionStopped:
        return TaskSessionStopped(sent=sent, closure=self.wait_closed(0),
                                  answered=sent and getattr(self._session, "mcp_call_answered", False))

    def _wait_for(self, future: concurrent.futures.Future, deadline: float) -> bool:
        """Wait for a settlement or observe addressed Stop in the blocked caller, with no idle watcher."""
        while not future.done():
            stopped = self._observe_stop(deadline)
            if future.done():  # it may have settled during the Stop read, even if the clock has now expired
                return True
            if stopped:
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if future.done():
                    return True
                raise _CallDeadlineExpired("the MCP call did not settle before its deadline")
            concurrent.futures.wait((future,), timeout=min(remaining, MCP_TASK_SESSION_IDLE_POLL_SEC))
        return True

    def _submit(self, name: str, arguments: Dict[str, Any], sent: threading.Event, *,
                deadline: float) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        self._session.mcp_call_answered = False  # the last call's answer is not this one's (``with_answer``)

        async def invoke() -> Any:
            binding = self.guard.bind_step_call() if self.guard is not None else contextlib.nullcontext({})
            with binding as meta:
                with self._submit_lock:
                    if self._stop.is_set():
                        raise self._closing_unsent("the session closed before this call was sent", local=True)
                    _require_time(deadline)
                    sent.set()  # from here the request may reach the server
                return await self._session.call_tool(name, arguments, **({"meta": meta} if meta else {}))

        def begin() -> None:  # on the session's loop, in the session's own context
            if not self._accepting or self._stop.is_set():
                future.set_exception(self._closing_unsent("the session closed before this call was sent", local=True))
                return
            task = self._loop.create_task(invoke())
            self._calls.add(task)

            def settle(done: asyncio.Task) -> None:
                self._calls.discard(done)
                if done.cancelled():
                    if future.cancel():  # a hand-made Future wakes concurrent.futures.wait only once notified
                        future.set_running_or_notify_cancel()
                elif done.exception() is not None:
                    future.set_exception(done.exception())
                else:
                    future.set_result(done.result())
            task.add_done_callback(settle)

        with self._submit_lock:
            if not self._accepting or self._stop.is_set():
                raise self._closing_unsent("the session cannot accept this call", local=True)
            _require_time(deadline)  # Pause admission and any lock wait have already happened
            self._loop.call_soon_threadsafe(begin, context=self._loop_context)
        return future

    def _exit_at_end(self, exited: Callable[[Any, Optional[BaseException]], None], caller: contextvars.Context,
                     release: Callable[[], None], ended: Optional[threading.Event] = None, *,
                     sent: bool = False) -> None:
        """The call ends with the worker after a pre-send timeout or an immediate Stop.

        ``release`` (this invocation's hold) waits for the worker's end, as a per-call runner holds its
        invocation through its transport's exit; only a confirmed end gives ``exited`` the joined no-send
        proof that discharges the call's MCP duty, an unconfirmed one leaves that duty open."""
        def report() -> None:
            try:
                if self._stopped_for_task:
                    error = self._stopped_call(sent=sent)
                elif self.closure == "closed":
                    error = _unsent(TaskSessionUnavailable("never sent; the session's end is confirmed"))
                else:
                    error = ConnectionError(f"never sent; the session's end is {self.closure}")
                caller.run(exited, None, error)
            finally:
                caller.run(release)
                if ended is not None:
                    ended.set()
        self._after_end(report)

    def _take_ready_error(self) -> BaseException:
        err = self._ready_error
        self._ready_error = None
        if err is not None:
            return err
        return TaskSessionUnavailable(f"the session closed before it was ready ({self.close_reason})")

    def _closing_unsent(self, message: str, *, local: bool = False) -> BaseException:
        """No tool was sent. Report session exit only as observed. Local deadline/refusal is not a server timeout."""
        closure = self.wait_closed(0)
        error = (TaskSessionUnavailable if local else TimeoutError)(f"{message}; the session's end: {closure}")
        error.mcp_unsent_joined = closure == "closed"
        error.mcp_unsent_closing = closure != "closed"
        return error

    def call(self, name: str, arguments: Dict[str, Any], *, deadline: float,
             exited: Callable[[Any, Optional[BaseException]], None]) -> Any:
        """One serialized call: the raw ``CallToolResult`` and the session's restart note, or a raise.

        The note is ``restarted`` for the first call this session answers, then ``""``; ``exited`` runs exactly once."""
        from ouroboros.mcp_catalog import with_answer
        from ouroboros.owner_pause import operation_start
        from ouroboros.tool_custody import hold_invocation

        if not self._call_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            exc = TaskSessionUnavailable("another call to this server is still running in this task")
            exited(None, exc)
            raise exc
        try:
            sent, ended, closer = threading.Event(), threading.Event(), threading.Event()
            caller = contextvars.copy_context()
            release: Optional[Callable[[], None]] = None

            def before_submission() -> None:  # outside the Pause lock, repeated only on admission contention
                if self._observe_stop(deadline):
                    raise self._stopped_call()
                _require_time(deadline)

            from_ready = False
            try:
                if not self._wait_for(self._ready, deadline):
                    raise self._stopped_call()
                if not self._ready.result():
                    from_ready = True
                    raise self._take_ready_error()
                release = hold_invocation()  # this invocation lives until the call's coroutine has ended
                with operation_start(before_lock=before_submission):
                    future = self._submit(name, arguments, sent, deadline=deadline)
            except BaseException as exc:
                if self._stopped_for_task:
                    self._exit_at_end(exited, caller, release if release is not None else hold_invocation())
                    raise self._stopped_call() from None
                if isinstance(exc, _CallDeadlineExpired):
                    if not self._ready.done() or not self._ready.result():
                        self.close("its session did not become ready within the call's time")
                        # close() now excludes a future claim, including when the worker has yet to run _serve.
                        self._exit_at_end(exited, caller, release if release is not None else hold_invocation())
                        if not self._transport_claimed:
                            raise self._closing_unsent(
                                "the MCP call's deadline expired before transport launch", local=True) from None
                        raise self._closing_unsent(
                            f"MCP server {self.server_id!r} did not finish starting in time") from None
                    # Admission expired on a prepared session. Leave the healthy session running.
                    exc = TaskSessionUnavailable(str(exc))
                if getattr(exc, "mcp_unsent_closing", False):
                    self._exit_at_end(exited, caller, release if release is not None else hold_invocation())
                    raise
                if from_ready and self.closure != "closed":
                    exc.mcp_unsent_closing = True  # the worker ended; the transport's exit was not confirmed
                    exc.mcp_unsent_joined = False
                else:
                    _unsent(exc)
                if release is not None:
                    release()
                exited(None, exc)
                raise exc

            def finished(done: concurrent.futures.Future) -> None:  # normally on the session's loop thread
                cancelled = done.cancelled()
                error = None if cancelled else done.exception()
                if (not sent.is_set() and (cancelled or closer.is_set() or isinstance(error, _CallDeadlineExpired)
                                           or getattr(error, "mcp_unsent_closing", False)) or
                        self._stopped_for_task and (cancelled or
                            (error is not None and not getattr(error, "mcp_server_answered", False)))):
                    self._exit_at_end(exited, caller, release, ended, sent=sent.is_set())
                    return
                try:
                    if cancelled:
                        error = with_answer(self._session, ConnectionError("the session closed during this call"))
                    caller.run(exited, None if error is not None else done.result(), error)
                finally:
                    caller.run(release)
                    ended.set()
            future.add_done_callback(finished)
            try:
                try:
                    if not self._wait_for(future, deadline) and not future.done():
                        # The worker decides (_serve): an unanswered call is cancelled at once, an answered one may
                        # finish. This call's own deadline still bounds the wait.
                        concurrent.futures.wait((future,), timeout=max(0.0, min(
                            deadline - time.monotonic(), MCP_TASK_SESSION_CLOSE_WAIT_SEC)))
                        if not future.done():
                            raise self._stopped_call(sent=sent.is_set())
                except _CallDeadlineExpired:
                    if not future.done():
                        closer.set()
                        self.close("a call did not finish in time")
                        if sent.is_set():
                            ended.wait(MCP_TASK_SESSION_CLOSE_WAIT_SEC)
                        if not future.done() or future.cancelled():
                            raise
                        error = future.exception()
                        if error is not None and not getattr(error, "mcp_server_answered", False):
                            raise  # a failure during shutdown is not a server answer
                value = future.result()
            except _CallDeadlineExpired:
                if self._stopped_for_task:
                    raise self._stopped_call(sent=sent.is_set()) from None
                if not closer.is_set():  # the wait path may already have closed the session
                    closer.set()
                    self.close("a call did not finish in time")
                if not sent.is_set():  # close excludes a later wire claim under the submit lock
                    raise self._closing_unsent(
                        "the MCP call's deadline expired before the queued call was sent", local=True) from None
                raise with_answer(self._session, TimeoutError(  # an answer that came before stays one (mcp_catalog)
                    f"The client timed out waiting for the MCP call to finish; the session for {self.server_id!r} is "
                    "closing and the call's outcome is unknown")) from None
            except concurrent.futures.CancelledError:
                if self._stopped_for_task:
                    raise self._stopped_call(sent=sent.is_set()) from None
                ended.wait(MCP_TASK_SESSION_RETURN_WAIT_SEC)
                if not sent.is_set():
                    raise self._closing_unsent("the session closed before this call was sent", local=True) from None
                raise with_answer(self._session, ConnectionError(
                    "the session closed during this call; its outcome is unknown")) from None
            except Exception as exc:
                if (self._stopped_for_task and not isinstance(exc, TaskSessionStopped)
                        and not getattr(exc, "mcp_server_answered", False)):
                    raise self._stopped_call(sent=sent.is_set()) from None
                raise
            ended.wait(MCP_TASK_SESSION_RETURN_WAIT_SEC)
            note, self.restarted = self.restarted, ""  # under the call lock: named by one answered call only
            return value, note
        finally:
            self._call_lock.release()


def _register(session: TaskSession) -> None:
    with _LIVE_LOCK:
        _LIVE.add(session)


def _session_for(ctx: Any, cfg: Any, deadline: float, live: Callable[..., bool]) -> TaskSession:
    """This context's usable session for ``cfg``, starting one under Pause admission if needed.

    ``live(cfg, register=None)`` is the manager's own answer whether ``cfg`` is still its configuration,
    ``register`` run under the lock its reconfiguration retires sessions under: a new session is registered
    before its worker can launch the server, so a change either refuses it here or retires it there."""
    from ouroboros import execution_domain
    from ouroboros.mcp_browser_guard import BrowserGuard
    from ouroboros.model_wait import current_model_wait
    from ouroboros.owner_pause import operation_start
    from ouroboros.process_scope import scoped_child_env, task_launch_target
    from ouroboros.store_access import acquisition_until
    from ouroboros.tool_custody import invocation_binding
    from ouroboros.window_preview import HOLDS_ENV, forget_holds, holds_env, launch_env

    stale = "its server configuration changed after this call resolved it; nothing was started or sent"
    if reason := _not_live_owner(ctx):
        raise TaskSessionUnavailable(reason + "; nothing was started or sent")
    owned, identity = _owned(ctx), session_identity(cfg)
    # One starter per context; close() and the server's requests never take this lock.
    if not owned.lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
        raise TaskSessionUnavailable("the call expired while waiting for this task's session")
    try:
        _require_time(deadline)
        if owned.retired:
            raise TaskSessionUnavailable("this task loop has ended; no new server process is started")
        previous = owned.sessions.get(cfg.id)
        if previous is not None and previous.identity == identity and previous.usable():
            return previous
        if not live(cfg):  # a stale call neither replaces the current session nor starts its own
            raise TaskSessionUnavailable(stale)
        if previous is not None and previous.identity != identity:
            previous.close("its server configuration changed")
        if previous is not None:
            closure = previous.wait_closed(min(MCP_TASK_SESSION_CLOSE_WAIT_SEC, deadline - time.monotonic()))
            if closure == _SHUTTING_DOWN:
                raise TaskSessionUnavailable("the previous session of this server has not confirmed its end yet (its "
                                             "shutdown is still running); no second server process is started "
                                             "before it does, so a later call may succeed", pending_exit=True)
            if closure != "closed":  # its worker ended: nothing can confirm that end any more
                raise TaskSessionUnavailable(f"the previous session of this server ended without confirming its "
                                             f"server's exit ({closure}); no second server process is started, so "
                                             "this server stays unavailable for the rest of this task loop",
                                             pending_exit=True)
        def before_start() -> None:
            _require_time(deadline)
            with acquisition_until(deadline):
                if _task_stopping(ctx):
                    raise TaskSessionStopped(sent=False, closure="closed" if previous is not None else "not started")
            _require_time(deadline)

        session = TaskSession(cfg, stop_requested=lambda: _task_stopping(ctx), start_deadline=deadline)
        earlier = previous._host_env if previous is not None else {}
        if previous is not None and not previous._entered:
            session.restarted = previous.restarted  # it could not have answered a call and consumed the note
        elif previous is not None:
            session.restarted = (f"MCP server {cfg.id!r} was started anew for this call: its previous process in this "
                                 f"task loop ended ({previous.close_reason}), and this connection transferred no "
                                 "in-memory session state. The server may restore its own persisted state.")
        try:
            # attached_launch uses this same process-pinned domain; the work container's loopback is its own.
            stop_available = ((cfg.browser_policy or getattr(cfg, "skill", "")) and execution_domain.current() is None)
            if cfg.browser_policy or stop_available:
                step_stop = (_step_stop_callback(ctx, current_model_wait(), lambda: session._session)
                             if stop_available else None)
                session.attach_guard(BrowserGuard(ctx, browser_policy=cfg.browser_policy, step_stop=step_stop))
            env = session.guard.environment() if session.guard is not None else {}
            shown = launch_env(ctx, cfg) if getattr(cfg, "window_preview", False) else {}
            if holds := holds_env(ctx, shown, earlier):  # no Window without the file: a take there could not be passed on
                env.update({**shown, **holds})
            session._host_env = scoped_child_env(env, task_launch_target(invocation_binding()))
            if not live(cfg, lambda: _register(session)):  # seen by every later retirement, or refused now
                raise TaskSessionUnavailable(stale)
            with operation_start(before_lock=before_start):  # starting the worker is a Pause-gated handoff
                _require_time(deadline)
                session.start()
        except BaseException:
            session.never_started()
            if HOLDS_ENV not in earlier:
                forget_holds(session._host_env)  # made for this start alone
            raise
        owned.sessions[cfg.id] = session
        return session
    except _CallDeadlineExpired as exc:  # local prepare/admission never handed this call to a worker
        raise TaskSessionUnavailable(str(exc)) from None
    finally:
        owned.lock.release()


def call_tool(cfg: Any, raw_name: str, arguments: Dict[str, Any], timeout_sec: float,
              exited: Callable[[Any, Optional[BaseException]], None], ctx: Any = None, *,
              live: Callable[..., bool], projecting: Optional[Callable[[Any], None]] = None) -> Any:
    """``cfg``'s call through the calling task loop's own session: the raw ``CallToolResult`` and a host note,
    ``""`` unless this is the first call a session that replaced an ended one answers (``TaskSession.call``).

    ``ctx`` is the caller's context, else the active invocation's own (its registry's); ``live`` is
    the resolving manager's configuration check (``_session_for``). A timeout of the transport is
    distinct from a local refusal before launch or submission (``TaskSessionUnavailable``, Pause or
    store refusals). ``mcp_unsent_joined`` settles only this call's own duty; ``mcp_unsent_closing``
    keeps an unconfirmed session exit visible even on a refused replacement with no new duty.
    ``exited`` runs once, when this call's local work is over; ``projecting`` first gets the session's
    ``masking_cfg``, which masks whatever this call returns or raises."""
    from ouroboros.owner_pause import _TOOL_OPERATION

    active = _TOOL_OPERATION.get()
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    try:
        session = _session_for(ctx if ctx is not None else active[0] if active else None, cfg, deadline, live)
    except BaseException as exc:
        exited(None, _unsent(exc))
        raise
    if projecting is not None:
        projecting(session.masking_cfg)
    return session.call(raw_name, arguments, deadline=deadline, exited=exited)


def close_context_sessions(ctx: Any, *, reason: str = "its task loop ended", retire: bool = True) -> None:
    """Close what this exact context owns and accept no new session in it (idempotent; never raises).

    ``retire=False`` (the moved Presence author's Pause park) leaves the live loop able to start a new one,
    once Pause admission lets it, and adds nothing to a context that never started one. Waits a bounded
    time; a slower end continues on its worker and reads as unconfirmed."""
    try:
        if ctx is None:
            return
        owned = _owned(ctx) if retire else vars(ctx).get(_SLOT)
        if owned is None or owned.owner is not ctx:
            return
        with owned.lock:
            owned.retired = owned.retired or retire
            sessions = list(owned.sessions.values())
        for session in sessions:
            session.close(reason)
        deadline = time.monotonic() + MCP_TASK_SESSION_CLOSE_WAIT_SEC
        for session in sessions:
            closure = session.wait_closed(deadline - time.monotonic())
            if closure != "closed":
                log.warning("MCP task session %s did not confirm its end: %s", session.server_id, closure)
            if retire:
                from ouroboros.window_preview import forget_holds

                session._after_end(lambda env=session._host_env: forget_holds(env))  # not under a server still ending
    except Exception:
        log.warning("MCP task sessions could not be closed", exc_info=True)


def retire_changed(configs: Any) -> None:
    """Close every live session whose server is gone, disabled or changed; never waits."""
    wanted = {cfg.id: session_identity(cfg) for cfg in configs if cfg.enabled and cfg.task_session}
    with _LIVE_LOCK:
        live = list(_LIVE)
    for session in live:
        if session.usable() and wanted.get(session.server_id) != session.identity:
            session.close("its MCP configuration changed")
