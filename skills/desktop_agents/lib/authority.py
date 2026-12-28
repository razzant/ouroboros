"""Who may be handed a waiting letter, and when.

The hooks and the Antigravity sidecar act only on a live grant from this server's watcher (a loopback port and a
per-epoch secret in the owner-only ``authority.json``; ``hooks/fence.py`` proves the secret both ways without sending
it), for one exact letter of the current epoch. The watcher starts a new epoch at each start and closes it on Panic,
Off/unload and shutdown; every letter not yet handed over under an older epoch is withdrawn durably in the outbox, so
a re-enable or restart never hands it over.

A hook letter is queued, a sidecar letter is admitted, a grant is written and a connection is disabled under
``connect.connection_lock``, so a disable is either seen by a send or a grant, or withdraws what they left. That lock
is never held across a transport, a notice's sending or the socket, and nothing run under it takes it again.

An epoch belongs to the run of the watcher that opened it. Off, unload or a restart cancels that run while a thread
of it may still work (its startup behind a slow repair, a pass), and a replacement watcher (this service's next run,
or another registration of the skill over the same state folder) may already serve. So an epoch is opened, closed
and ended under that same lock, each step asking the run's own latch there: a cancelled run opens, publishes and
withdraws nothing, and its end takes back only its own epoch (``_retire``).

``Authority`` is the part of ``service.Service`` that does this, and the watcher's run itself (``watch_forever``: its
start, its passes over what waits and its end), with which an epoch lives and ends; what a pass does with one letter
is the service's ``_check``. Its state (the outbox, the epoch, its secret and port, the watcher's run latch, the
host's readers) is the service's. So are the connections a person turns on and off, and the two roads of a send that
need one and this watcher's grant (the Cursor hook, the Antigravity sidecar): the live epoch a letter is prepared for
(``_live_epoch``), a connection made on first need (``_auto_connect``) and the target each road may take; the service
chooses the road (``_target``) and sends.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Callable, Optional

from ouroboros import deadline_utils, server_control
from ouroboros.store_access import acquisition_until, bounded_wait

from . import antigravity, codex_inbox, connect, cursor
from . import common as c
from .store import ACTIVE, EXPIRED, PENDING_SEND, POSTING, WAITING, expired, new_corr_id, now_iso, read_json

fence = c.fence()

AUTHORITY_FILE = fence.AUTHORITY_FILE  # the live port and per-epoch secret; only the watcher's answer is authority
_CONNECT_ACTIONS = ("status", "verify", "enable", "disable")
_SUPERSEDED = "withdrawn: the connection it waited for was disabled"
_SOURCE_GONE = "withdrawn: the work that wrote it stopped or ended before the chat took it"
_NO_EPOCH = "The watcher did not confirm readiness. Its check can time out even while the skill is on"
_BACKOFF = (1, 2, 5, 15, 30)  # seconds between the watcher's looks at one letter that still waits


class _Stopped(Exception):
    """The grant must roll back."""


class _Window:
    """Start the commit before ``deadline``. Only a committed, one-use sidecar grant (``letter``) may use
    the remaining time up to ``end`` to return the answer. Both limits run from connection acceptance, before the
    connection's task has its first turn of the loop."""
    def __init__(self):
        self.start = time.monotonic()
        self.end = self.start + fence.ASK_TIMEOUT_SEC
        self.deadline = self.end - 0.5  # leave room for the old client's read
        self.letter: Optional[dict] = None
        self.source_deadline: datetime | None = None
        self.stage = "queue"
        self.outcome = "refused"  # the decision's; the listener keeps what it answered itself
        self.steps = [("read", self.start)]  # what began when

    @property
    def reply_by(self) -> float:
        return self.end if self.letter else self.deadline

    def check(self, stage: str, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        if now >= self.reply_by:
            self.steps.append(("unwind", now))  # rollback and releasing locks are not time spent in the last check
            raise TimeoutError
        self.stage = stage
        self.steps.append((stage, now))

    def line(self, outcome: str) -> str:
        """An answer's facts for the journal: fixed words and this clock's milliseconds, nothing of the request."""
        steps = [*self.steps, ("", time.monotonic())]  # a copy: a worker given up on may still be adding
        spent = [(step, round(1000 * (until - since))) for (step, since), (_, until) in zip(steps, steps[1:])]
        return (f"stage={self.stage} outcome={outcome} elapsed_ms={round(1000 * (steps[-1][1] - self.start))} "
                f"steps_ms={','.join(f'{step}:{ms}' for step, ms in spent)}")


class _GrantServer:
    """One pool for a listener's grants and pings and the last look at each. The extension loop's default pool also
    serves long jobs. Two slots allow a ping while a grant holds the connection lock. Waiters spend their own
    deadline on the event loop. Even a timed-out check keeps its slot until it actually finishes."""
    def __init__(self):
        self.workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="desktop-grant")
        self.logs = ThreadPoolExecutor(max_workers=1, thread_name_prefix="desktop-log")
        self.slots = asyncio.Semaphore(2)
        self.closed = False

    async def run(self, by: float, check: Callable, *args: Any) -> Any:
        """``check``'s answer from a worker; TimeoutError, nothing started, if its turn comes at ``by`` or later."""
        await self.slots.acquire()
        try:
            if time.monotonic() >= by:
                raise TimeoutError
            job = asyncio.get_running_loop().run_in_executor(
                self.workers, contextvars.copy_context().run, check, *args)
        except BaseException:
            self.slots.release()
            raise
        job.add_done_callback(lambda done: self.slots.release())
        return await asyncio.shield(job)

    def close(self):
        self.closed = True
        self.listener.close()
        self.workers.shutdown(wait=False, cancel_futures=True)
        self.logs.shutdown(wait=False)

    async def wait_closed(self):
        await self.listener.wait_closed()


class Authority:
    _epoch_run: Optional[threading.Event] = None  # the latch of the watcher's run that opened the current epoch
    _codex_inbox: Optional[codex_inbox.Inbox] = None

    def _admit(self, connection: str, corr_id: str, queue: Optional[Callable[[], Optional[dict]]] = None,
               **mark: Any) -> Optional[dict]:
        """Admit one letter to a connection, ordered with that connection's disable (``connect.connection_lock``): once
        the person disabled it or the call was stopped nothing is marked or queued; else the record is marked for this
        epoch and a hook letter's slot is created before the lock is released, so a disable either is seen here or
        withdraws what this left. The epoch the send was prepared for (``mark``'s ``authority_epoch``, asked of the
        watcher before a setup that can take seconds) must still be the published one, read from ``authority.json``
        under this lock, where every epoch opens and closes: the watcher answering may be another ``Service`` over this
        state folder. A letter of a closed epoch is never admitted, and the current epoch's grants stand. None when
        admitted, else the transport result that says why not. Only local reads and the outbox run under the lock."""
        try:
            with connect.connection_lock(self.state_dir):
                if self._declined(connection):
                    return {"status": c.ADAPTER_NOT_CONNECTED,
                            "detail": f"{connection} was disabled before the letter left; nothing was sent"}
                if not self._may_act():
                    return {"status": c.FAILED, "detail": f"{self._halt()} before sending; nothing was sent"}
                expected = str(mark.get("authority_epoch") or "")
                if not expected or expected != (read_json(self.state_dir / AUTHORITY_FILE) or {}).get("epoch"):
                    return {"status": c.ADAPTER_NOT_CONNECTED, "detail": "the skill's watcher restarted or stopped "
                                                                         "granting while the letter was prepared; "
                                                                         "nothing was sent"}
                if not self.outbox.transition(corr_id, states={PENDING_SEND}, **mark):
                    return {"status": c.FAILED, "detail": "the letter's record changed before sending; nothing sent"}
                return queue() if queue else None
        except connect.ConnectError as exc:  # the lock did not come in time or the choices are unread: nothing marked
            return {"status": c.FAILED, "detail": f"connection changes are busy ({exc}); nothing was sent"}

    def _grant(self, request: dict, secret: str, window: Optional[_Window] = None) -> dict:
        window = window or _Window()
        try:
            with acquisition_until(window.deadline):
                window.check("epoch")
                result = self._decide(request, secret, window)
                window.check("decided" if result["ok"] else window.stage)
                if result["ok"]:
                    window.outcome = "ready" if request.get("op") == "ping" else "granted"
                return result
        except TimeoutError:
            window.outcome = "expired"
            return {"ok": False, "detail": "the grant request expired"}
        except connect.ConnectError:
            if window.stage in ("connection", "grant_lock"):
                window.outcome = "busy"
                return {"ok": False, "detail": "connection changes are busy; nothing was granted"}
            window.outcome = "unavailable"
            return {"ok": False, "detail": "connection settings could not be verified"}
        except sqlite3.Error as exc:
            from ouroboros.store import busy
            window.outcome = "busy" if busy(exc, exact=True) else "unavailable"
            return {"ok": False, "detail": "the outbox could not confirm the grant"}
        finally:
            window.steps.append(("return", time.monotonic()))  # from here until the listener's loop takes it up

    def _decide(self, request: dict, secret: str, window: _Window) -> dict:
        """The live answer the hooks and the sidecar act on, for a request proved with ``secret``: ``ping`` names the
        current epoch; ``grant`` permits one exact letter of this epoch while the installation may act: the sidecar's
        once (it sends on it), a Cursor letter while it is unclaimed (the hook's atomic claim hands it over once). A
        sidecar asks with its protocol: a launch of another version (still running from before an update) is granted
        nothing. Its ``verify`` (one read-only look at a chat, no letter) is granted on the same conditions. A
        sidecar's grant names this installation's scope marker for the one ``agentapi`` launch it permits
        (``_scope``)."""
        if not isinstance(request, dict) or not secret or secret != self.secret:
            return {"ok": False, "detail": "not this epoch's watcher"}
        op = request.get("op")
        may = bool(self.epoch) and self._epoch_live() and self._host_ok()
        if op == "ping":
            return {"ok": may, "epoch": self.epoch if may else ""}
        if op != "grant":
            return {"ok": False, "detail": "unknown op"}
        if not may:
            return {"ok": False, "detail": "Ouroboros may not act now (Panic, off or stopping)"}
        if str(request.get("epoch") or "") != self.epoch:
            return {"ok": False, "detail": "a letter from an earlier authority epoch; withdrawn"}
        corr_id, kind = str(request.get("corr_id") or ""), str(request.get("kind") or "")
        program, via_hook = {"cursor": ("cursor", True), "sidecar": ("antigravity", False),
                             "verify": ("antigravity", False)}.get(kind, ("", False))
        if not program:
            return {"ok": False, "detail": "no such waiting letter for this chat"}
        if not via_hook and request.get("protocol") != antigravity.SIDECAR_PROTOCOL:
            return {"ok": False, "detail": f"{antigravity.OUTDATED}; nothing was granted"}
        connection = "cursor_hooks" if via_hook else "antigravity_sidecar"
        scope = {} if via_hook else _scope()  # this installation's marker, read before the lock is taken
        window.check("connection")
        with connect.connection_lock(self.state_dir):
            window.check("grant_lock")
            if not self._grant_lock.acquire(timeout=bounded_wait(fence.ASK_TIMEOUT_SEC)):
                raise connect.ConnectError("epoch is busy")
            try:
                window.check("settings")
                if self._declined(connection):
                    return {"ok": False, "detail": "this connection was disabled; its letters are withdrawn"}
                if kind == "verify":
                    ok = (secret == self.secret and request.get("epoch") == self.epoch
                          and connect.sidecar_registered(self.state_dir) and self._skill_ok() and self._host_ok()
                          and self._epoch_live())
                    return {"ok": True, **scope} if ok else {"ok": False, "detail": "Ouroboros may not look now"}
                refusal = self._grant_letter(request, secret, corr_id, program, via_hook, window)
                return {"ok": False, "detail": refusal} if refusal else {"ok": True, **scope}
            finally:
                self._grant_lock.release()

    def _grant_letter(self, request: dict, secret: str, corr_id: str, program: str,
                      via_hook: bool, window: _Window) -> str:
        """Read the exact pending row and its controls after any writer wait. No second grant on a lost reply.
        A Cursor hook can ask again until its own atomic claim. Withdraw a stopped slot outside the transaction."""
        refusal = "no such waiting letter for this chat"
        gone = False

        def eligible(record):
            nonlocal refusal, gone
            window.check("letter")
            if (secret != self.secret or request.get("epoch") != self.epoch or record.get("corr_id") != corr_id
                    or record.get("program") != program or bool(record.get("via_hook")) != via_hook
                    or record.get("session_id") != request.get("session_id") or expired(record)
                    or record.get("authority_epoch") != self.epoch or (not via_hook and record.get("granted_at"))):
                return False
            if record.get("state") != PENDING_SEND and not (via_hook and record.get("state") == WAITING):
                refusal = "the letter is no longer waiting"
                return False
            window.check("source")
            state, window.source_deadline = self._source_check(record)
            if state:
                gone = state == "gone"
                if gone:
                    refusal = "the work that wrote this letter no longer takes its answer; withdrawn"
                else:
                    window.outcome = "busy" if state == "busy" else "held"
                    refusal = "the work that wrote this letter is held; " + (
                        "the letter waits" if via_hook else "nothing was sent")
                return False
            window.check("registration")
            if not via_hook and not connect.sidecar_registered(self.state_dir):
                refusal = "Antigravity no longer runs this installation's sidecar by its settings; nothing was granted"
                return False
            window.check("admission")
            if not self._skill_ok():
                refusal = "Ouroboros may not act now (Panic, off or stopping)"
                return False
            window.check("write")
            record["granted_at"] = record.get("granted_at") or now_iso()
            return True

        def commit(record):
            window.check("panic")
            if (not self._host_ok() or not self._epoch_live() or expired(record)
                    or self.secret != secret or request.get("epoch") != self.epoch):
                raise _Stopped
            window.check("commit")

        window.check("outbox")
        try:
            if granted := self.outbox.transition(corr_id, where=eligible, before_commit=commit):
                if not via_hook:
                    window.letter = granted
                return ""
        except _Stopped:
            return "Ouroboros may not act now (Panic, off or stopping)"
        if gone and via_hook and self.outbox.withdraw_cursor(request["session_id"], corr_id):
            self.outbox.transition(corr_id, states={PENDING_SEND, WAITING}, state=EXPIRED,
                                   status=c.FAILED, last_error=_SOURCE_GONE)
        return refusal

    async def _last_look(self, server: _GrantServer, secret: str, window: _Window) -> str:
        """Return '' to write immediately, else the reason to refuse. Only a committed sidecar grant has a reply
        reserve. If even this last check crosses the decision cutoff, recheck the grant's conditions once in
        the pool, then check the clocks and Panic again. Panic can be set in memory before its file appears
        and before the watcher's next tick closes the epoch."""
        async def look(check: Callable, *args: Any) -> Any:
            return await asyncio.wait_for(server.run(window.reply_by, check, *args),
                                          max(0, window.reply_by - time.monotonic()))

        window.check("last_look")
        rechecked = False
        while True:
            if not self._quiet():
                # A received Panic can still have a file. The launcher can replace it while the loop waits
                # for the worker to read the receipt, before this process learns of the new Panic.
                before = self._panic_stamp()
                if before is None or not await look(self._host_ok) or self._panic_stamp() != before:
                    return "stopped"
            # From here until the caller's write nothing waits, unless the letter is read again.
            if window.letter and expired(window.letter):
                return "expired"
            if window.source_deadline is not None and deadline_utils.utc_now() >= window.source_deadline:
                return "gone"
            if (server.closed or secret != self.secret or not self._epoch_live()
                    or server_control.panic_termination_requested()):
                return "stopped"
            now = time.monotonic()
            if rechecked or not window.letter or now < window.deadline:
                window.check("reply", now)
                return ""
            window.check("recheck", now)  # the grant's result or a look above came back late
            changed, deadline = await look(self._letter_changed, window.letter, window.end)
            if changed:
                return changed
            if deadline is not None and (window.source_deadline is None or deadline < window.source_deadline):
                window.source_deadline = deadline  # a later reading cannot extend a grant
            rechecked = True

    def _letter_changed(self, letter: dict, end: float) -> tuple[str, datetime | None]:
        """Check the sending work, room, registration and skill without taking the grant locks or writing again."""
        with acquisition_until(end):
            state, deadline = self._source_check(letter)
            if state:
                return (state if state in ("gone", "busy", "held") else "unavailable"), None
            if time.monotonic() >= end:
                return "expired", None
            if not connect.sidecar_registered(self.state_dir) or not self._skill_ok():
                return "stopped", None
            return "", deadline

    def _epoch_live(self) -> bool:
        """An epoch is only as live as the run of the watcher that opened it (one opened outside a run has none)."""
        run = self._epoch_run
        return run is None or run.is_set()

    def _open_epoch(self, live: Optional[threading.Event] = None) -> None:
        """A new epoch: every letter not claimed under an earlier one is withdrawn first (durably), so nothing queued
        before a restart, an Off or a Panic is handed over afterwards. ``live`` is the latch of the run that asks,
        read under the connection lock: a run already cancelled opens nothing, so a startup that outlives it (a slow
        repair, Off and On again meanwhile) neither withdraws the replacement watcher's letters nor replaces its
        ``authority.json``. A busy lock opens nothing; the watcher's next look asks again."""
        try:
            with connect.connection_lock(self.state_dir):
                if _over(live):
                    return
                self._clear_epoch()
                self._revoke("withdrawn: Ouroboros or the skill restarted before the chat took it")
                self._epoch_run = live
                self.epoch, self.secret = secrets.token_hex(16), secrets.token_hex(32)
                self._publish()
        except connect.ConnectError:
            return

    def _publish(self) -> None:
        """Name the listening port and this epoch's secret for the hooks; nothing while either is missing."""
        live = self.port and self.epoch and self.secret
        self._write_authority({"epoch": self.epoch, "port": self.port, "secret": self.secret} if live else {})

    def _clear_epoch(self) -> None:
        """No epoch from here on; a grant already inside its check finishes first (and is then what it is)."""
        with self._grant_lock:
            self.epoch = self.secret = ""

    def _close_epoch(self, reason: str, live: Optional[threading.Event] = None) -> None:
        """Panic: no epoch, nothing published, and every letter not yet handed over withdrawn; as an epoch is opened,
        under the connection lock and never by a run already cancelled. A busy lock closes nothing now: Panic itself
        refuses every grant, an epoch still open is closed at the next look and what else waits is withdrawn when
        the next epoch opens."""
        try:
            with connect.connection_lock(self.state_dir):
                if _over(live):
                    return
                self._clear_epoch()
                self._write_authority({})
                self._revoke(reason)
        except connect.ConnectError:
            return

    def _retire(self, live: threading.Event, reason: str) -> None:
        """The durable end of one run of the watcher, in a thread of its own (its latch is cleared already: that run
        grants, opens and publishes nothing more). It takes back only what that run opened: its epoch here, the
        published port while ``authority.json`` still names that epoch, and that epoch's letters not yet handed
        over. Under the connection lock, so a replacement watcher either opened before this and keeps its file and
        its letters, or opens after it and withdraws what is left. A busy lock or a write that fails leaves the rest
        to that next opening; nothing is granted meanwhile, and nothing here may fail the cancelled run."""
        try:
            with connect.connection_lock(self.state_dir):
                with self._grant_lock:  # a grant inside its check finishes first, then finds no epoch
                    epoch = self.epoch if self._epoch_run is live else ""
                    if epoch:
                        self.epoch = self.secret = ""
                if not epoch:
                    return
                if (read_json(self.state_dir / AUTHORITY_FILE) or {}).get("epoch") == epoch:
                    self._write_authority({})
                self._revoke(reason, epoch)
        except Exception as exc:  # noqa: BLE001 - the next epoch withdraws what this left
            self._log("warning", f"desktop agents: the watcher's end did not finish: {type(exc).__name__}: {exc}")

    def _write_authority(self, live: dict) -> None:
        """Owner-only file: the hooks read the port and secret here; a closed epoch leaves neither."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_dir / f"{AUTHORITY_FILE}.{os.getpid()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({**live, "pid": os.getpid(), "at": now_iso()}, stream)
        os.replace(tmp, self.state_dir / AUTHORITY_FILE)

    def _revoke(self, reason: str, epoch: str = "") -> int:
        """Withdraw every letter not yet handed over (``_withdraw``), then the slots no live record owns; only those
        of one ``epoch`` when named (the end of the run that opened it)."""
        count = self._withdraw(reason, epoch=epoch)
        self.outbox.drop_unclaimed_cursor(epoch)
        return count

    def _withdraw(self, reason: str, connection: str = "", epoch: str = "") -> int:
        """Withdraw the letters not yet handed over, of one ``connection`` or one ``epoch`` when named: a Cursor
        letter no hook has claimed, a sidecar letter not granted. A hook letter goes only by removing its unclaimed
        slot, so one a hook took meanwhile (its claim whole or still being written) stays the chat's and keeps its
        record; a sidecar letter is decided in the outbox, where its grant is written. Each withdrawn record ends
        ``expired`` with ``reason`` (the record, not the file, is what a later grant checks). Letters already in
        another program's own queue (Codex) are not ours to recall. Returns how many."""
        count = 0
        for record in self.outbox.active() + self.outbox.pending():
            if record.get("codex_offer") is True:
                if not connection and record.get("authority_epoch") and (
                        not epoch or record["authority_epoch"] == epoch):
                    count += bool(codex_inbox.withdraw(self, record, reason))
                continue
            hook = bool(record.get("via_hook"))
            if record.get("state") not in (WAITING, PENDING_SEND) or not (hook or record.get("authority_epoch")) \
                    or (connection and connection != ("cursor_hooks" if hook else "antigravity_sidecar")) \
                    or (epoch and record.get("authority_epoch") != epoch):
                continue
            if hook and not self.outbox.withdraw_cursor(record["session_id"], record["corr_id"]):
                continue
            if self.outbox.transition(record["corr_id"], states={WAITING, PENDING_SEND},
                                      where=None if hook else _ungranted, state=EXPIRED, status=c.FAILED,
                                      last_error=reason):
                count += 1
        return count

    async def _serve_authority(self) -> Any:
        """Listen on a loopback port the hooks find in ``authority.json`` (any platform, any folder length). Each
        connection is ``fence``'s mutual proof: the watcher proves this epoch's secret over the asker's nonce, then
        answers one request the asker proved over the watcher's nonce; nothing else is answered. A positive grant
        or ping passes ``_last_look``; Codex offers keep their own checks in ``codex_inbox``. A late worker cannot
        change the logged outcome of the listener's answer."""

        offers = self._codex_inbox = codex_inbox.Inbox(self, self._live)
        server = _GrantServer()

        async def say(writer: asyncio.StreamWriter, value: dict) -> None:
            writer.write((json.dumps(value, ensure_ascii=True) + "\n").encode("ascii"))
            await writer.drain()

        async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, window: _Window) -> None:
            subject, outcome = "", "unconfirmed"
            secret = self.secret  # the epoch this connection proves; another one by the request's turn refuses it
            try:
                raw = await asyncio.wait_for(reader.readline(), timeout=2.0)
                reply, theirs, mine = fence.prove(secret, _line_value(raw))
                if reply is None:
                    return  # no hello, or no epoch: nothing is said, so nothing is learned
                await say(writer, reply)
                raw = await asyncio.wait_for(reader.readline(), timeout=2.0)
                request = fence.proven_request(secret, theirs, mine, _line_value(raw))
                if request is None:
                    answer = {"ok": False, "detail": "not this installation's request"}
                elif request.get("op") == "codex_offer":
                    answer = await offers.accept(request, secret)
                else:
                    ref = str(request.get("corr_id") or "")
                    until = window.deadline
                    if request.get("op") == "ping":
                        subject = "ping"
                    elif request.get("op") == "grant":
                        subject = "grant" + (f" ref={ref}" if re.fullmatch(r"dag-[0-9a-f]{12}", ref) else "")
                        if request.get("kind") == "sidecar":  # a commit begun in time may end after the deadline
                            until = window.end
                    try:
                        window.check("queue")
                        answer = await asyncio.wait_for(
                            server.run(window.deadline, self._grant, request, secret, window),
                            max(0, until - time.monotonic()))
                        if not answer.get("ok"):
                            window.steps.append(("refusal", time.monotonic()))  # end of the worker-to-loop return
                        if answer.get("ok") and (refusal := await self._last_look(server, secret, window)):
                            outcome, answer = refusal, {"ok": False}
                        else:
                            outcome = window.outcome
                    except (asyncio.TimeoutError, TimeoutError):
                        outcome, answer = "expired", {"ok": False}
                await say(writer, answer)
            except Exception:  # malformed, slow or gone: the asker acts on nothing it did not read
                outcome = "unconfirmed"
            finally:
                writer.close()
                if subject and not server.closed:
                    message = f"desktop {subject} {window.line(outcome)}"
                    await asyncio.get_running_loop().run_in_executor(server.logs, self._log, "info", message)

        try:
            # asyncio calls this in the connection's own callback and makes one task of what it returns: the clock
            # starts before a busy loop gives that task a turn. Escaping an allowed Unicode letter can exceed
            # asyncio's default 64 KiB line limit.
            server.listener = await asyncio.start_server(
                lambda reader, writer: answer(reader, writer, _Window()), host="127.0.0.1", port=0,
                limit=fence.MAX_LINE)
        except OSError as exc:
            message = f"desktop_agents: no loopback authority ({exc}); hooks and the sidecar stay inactive"
            server.logs.submit(self._log, "warning", message)
            server.logs.shutdown(wait=False)
            return None
        self.port = int(server.listener.sockets[0].getsockname()[1])
        return server

    def _authority_tick(self, live: Optional[threading.Event] = None) -> bool:
        """Panic closes the epoch (withdrawing what waits); its end opens a new one, as does an epoch a cancelled run
        left open (its end found the lock busy). True while the watcher may act; never for a run already cancelled
        (``live`` is that run's latch)."""
        if not self._host_ok():
            if self.epoch:
                self._close_epoch("withdrawn: Panic", live)
            return False
        if not (self.epoch and self._epoch_live()):
            self._repair(live)
            self._open_epoch(live)
        return not _over(live)

    def _repair(self, live: Optional[threading.Event] = None) -> None:
        """Once per process, the first time the installation may act: a settings notice an earlier process changed
        a file for and never wrote down is written down now (``connect.owed_notices``, ``_owed_later``), then this
        installation's own hook copies and still-selected entries follow this version (``connect.repair``, which
        asks ``may_act`` again before each write). Only inside a live run of the watcher, while this skill is still
        switched on here and never during Panic: that run's own latch and the host's reading of the skill are part
        of ``may_act``, so a repair still in its thread when Off is saved, or when Off or unload cancels the
        watcher, writes nothing more. A repair that fails (its copies or a move it reports ``failed``) or is cut short,
        or leaves a notice owed whose change cannot be read yet, is tried again when the next epoch opens, and never
        keeps the watcher from starting."""
        live = self._live if live is None else live  # the asking run's latch; a later run never revives it

        def may_act() -> bool:
            return live.is_set() and self._skill_ok() and self._host_ok()

        if self._repaired or not may_act():
            return
        try:
            settled = connect.owed_notices(self.state_dir, self._owed_later, may_act=may_act)
            done = connect.repair(self.state_dir, may_act=may_act) or {}
            failed = [f"{name}: {step.get('error')}" for name, step in sorted(done.items())
                      if isinstance(step, dict) and step.get("status") == "failed"]
            if failed:
                self._log("warning", f"desktop agents: connection repair did not finish: {'; '.join(failed)}")
            self._repaired = may_act() and settled and not failed
        except Exception as exc:  # noqa: BLE001 - registrations wait; grants and answers do not
            self._log("warning", f"desktop agents: connection repair did not finish: {type(exc).__name__}: {exc}")

    def _owed_later(self, owed: dict, text: str) -> None:
        """A settings notice ``connect.owed_notices`` found owed, written down due now with its change's own key and
        room: the watcher's pass sends it as any owed line. With no host notice, none (as ``_notice``)."""
        if self.notify:
            self.outbox.owe_notice(owed["key"], 0, text=text[:400], return_to=owed["return_to"],
                                   origin_task_id=owed["origin_task_id"])

    def _quiet(self) -> bool:
        """The loop's own look, idle or before a yes leaves, one ``stat`` and no thread: True only while a live run's
        epoch is open and the host's Panic input is certainly absent, so nothing could have changed what the watcher
        may do."""
        if not (self.epoch and self._epoch_live() and self.panic_quiet):
            return False
        try:
            return self.panic_quiet() is True
        except Exception:
            return False

    # -- the watcher's run ---------------------------------------------------------------------------
    def _prune_checks(self, live_refs: set[str]) -> None:
        """Asynchronous completions disappear from the active snapshot before the pass can see them settle."""
        for corr_id in self._next_check.keys() - live_refs:
            self._next_check.pop(corr_id, None)
        if self._codex_inbox is not None:
            self._codex_inbox.prune_checks(live_refs)

    def _take_expired_inline(self, record: dict, now: float) -> Optional[dict]:
        """Transfer custody and record an unconfirmed peer take in the same write."""
        def needs_miss(row: dict) -> bool:
            return (row.get("state") == WAITING and c.peer_now(row)
                    and not row.get("missed_now") and not c.letter_taken(row))

        def lease_ended(row: dict) -> bool:
            return float(row.get("lease") or 0) <= now

        handoff = {"states": ACTIVE, "by": "inline", "carrier": "watcher", "lease": 0}
        corr_id = record["corr_id"]
        if needs_miss(record):
            taken = self.outbox.transition(corr_id, where=lambda row: lease_ended(row) and needs_miss(row),
                                           missed_now=True, **handoff)
            if taken is not None:
                return taken
        # Recheck the row: the sender may have confirmed a take or started a fresh reply lease.
        return self.outbox.transition(corr_id, where=lambda row: lease_ended(row) and not needs_miss(row), **handoff)

    def watch_once(self, live: Optional[threading.Event] = None) -> int:
        """One pass: close the epoch on Panic, else settle stale sends without replay (including a restart) and
        advance due records (taking over inline ones whose leases ended); returns how many still wait. Once its
        run's ``live`` latch is cleared, this pass takes up no further record (the next run carries them)."""
        if not self._authority_tick(live):
            return len(self.outbox.active())
        self.outbox.recover(notify=bool(self.notify))
        now, waiting = time.monotonic(), 0
        active = self.outbox.active()  # one reading of what waits; the count and the timer cleanup share it
        if _over(live):
            return len(active)
        self._prune_checks({record["corr_id"] for record in active})
        for record in active:
            if _over(live):
                return len(self.outbox.active())
            corr_id = record["corr_id"]
            coop = self._codex_inbox if record.get("codex_offer") is True else None
            if record.get("carrier") == "inline":
                if float(record.get("lease") or 0) <= (wall_now := time.time()):
                    record = self._take_expired_inline(record, wall_now)
                    if not record:  # its sender moved it meanwhile: only this one is read again
                        waiting += self._get(corr_id).get("state") in ACTIVE
                        continue
                elif not coop:
                    waiting += 1
                    continue  # the send that is still waiting inline carries its own answer
            due, step = self._next_check.get(corr_id, (0.0, 0))
            if now < due and not (record.get("state") == WAITING and expired(record)):
                waiting += 1
                continue
            after = coop.check(record) if coop else self._check(record, carrier="watcher", live=live)
            waiting += after.get("state") in ACTIVE
            if after.get("state") == POSTING:
                continue  # the return keeps its own retry time
            if after.get("state") in ACTIVE:
                self._next_check[corr_id] = (now + _BACKOFF[min(step, len(_BACKOFF) - 1)], step + 1)
            else:
                self._next_check.pop(corr_id, None)
        if not waiting or not self.outbox.flag_mtime():
            self.outbox.sync_flag()
        return waiting

    async def watch_forever(self) -> None:
        """One run of the watcher. Everything it does off the loop (its start, a pass, a look at Panic) carries this
        run's own latch, because cancelling the run does not stop a thread of it: that thread opens, publishes,
        repairs and withdraws nothing once the latch is cleared, whatever watcher serves by then."""
        server = None
        offers = None
        registration_retry, registration_step = 0.0, 0
        live = self._live = threading.Event()  # this run's own latch: a later run never revives it
        live.set()
        # One serial pass (including repair and long reads), plus retirement if cancelled mid-pass.
        passes = ThreadPoolExecutor(max_workers=2, thread_name_prefix="desktop-watch")

        def run(fn, *args):
            return asyncio.get_running_loop().run_in_executor(passes, contextvars.copy_context().run, fn, *args)

        try:
            server = await self._serve_authority()  # the port first, so the epoch file can name it
            offers = self._codex_inbox
            if server is not None and offers is not None and not await offers.start():
                registration_retry = time.monotonic() + _BACKOFF[registration_step]
            await run(self._start, live)
            compacted = time.monotonic()
            while True:
                if offers is not None and registration_retry and time.monotonic() >= registration_retry:
                    if await offers.start():
                        registration_retry = 0.0
                    else:
                        registration_step = min(registration_step + 1, len(_BACKOFF) - 1)
                        registration_retry = time.monotonic() + _BACKOFF[registration_step]
                if self.outbox.flag_mtime():
                    await run(self.watch_once, live)
                    await asyncio.sleep(1)
                else:
                    self._prune_checks(set())  # the last active row may have settled between passes
                    if not self._quiet():  # Panic may have begun or ended, or no epoch is open: the full reading
                        await run(self._authority_tick, live)
                    await asyncio.sleep(2)
                if time.monotonic() - compacted > 86400:
                    await run(self.outbox.compact)
                    compacted = time.monotonic()
        finally:  # Off, unload, a restart or a crash: no grant any more, and what was not granted is withdrawn
            # In the loop only what cannot wait and cannot block: the latch (a grant, a repair and this run's threads
            # ask it before each write) and the listener. The durable end (the connection lock, the outbox, the
            # epoch file) runs in a thread, so Off never holds the server's other work; it may neither fail this
            # run (the host would start a failed watcher again) nor swallow its cancellation.
            live.clear()
            if server is not None:
                server.close()
            if offers is not None:
                offers.close()
            self.port = 0
            try:
                await run(self._retire, live, "withdrawn: the skill was turned off or Ouroboros stopped")
            except Exception:  # noqa: BLE001 - ``_retire`` logs its own; a CancelledError still passes
                pass
            finally:
                passes.shutdown(wait=False, cancel_futures=True)

    def _start(self, live: Optional[threading.Event] = None) -> None:
        """The watcher's first step. Other programs' settings are touched only inside a live run of the watcher
        while the installation may act (``_repair``); during Panic nothing of them is written and what waited is
        withdrawn. ``live`` is the latch of the run that starts: cancelled meanwhile (this step can outlive it), it
        opens and withdraws nothing."""
        self.outbox.recover(notify=bool(self.notify))
        self.outbox.compact()
        if self._host_ok():
            self._repair(live)
            self._open_epoch(live)
        else:
            self._close_epoch("withdrawn: Panic", live)
        self.outbox.sync_flag()

    # -- connections ---------------------------------------------------------------------------------
    def connect(self, program: str, action: str, session_id: str = "") -> dict:
        """``status``/``verify`` only look. ``enable``/``disable`` are read whole before anything is written, ask the
        call's Stop first and again immediately before each write (``may_act``), and say ``failed`` when a choice
        was not saved. ``verify`` of the sidecar with a ``session_id`` also asks the running sidecar, on the watcher's
        grant, whether it finds that exact chat (``antigravity.verify_chat``)."""
        if program not in ("auto_connect", *connect.TARGETS) or action not in _CONNECT_ACTIONS:
            return {"status": c.FAILED, "error": f"unknown program/action {program!r}/{action!r}; nothing was changed"}
        if str(session_id or "").strip():
            if (program, action) != ("antigravity_sidecar", "verify"):
                return {"status": c.FAILED, "error": "session_id goes only with antigravity_sidecar verify; nothing "
                                                     "was changed"}
            return self._verify_chat(str(session_id).strip())
        if action in ("status", "verify"):
            if program == "auto_connect":
                try:
                    return {"status": "ok", "auto_connect": bool(self._settings().get("auto_connect", True))}
                except connect.ConnectError as exc:  # unread is not the default
                    return {"status": c.FAILED, "error": str(exc)}
            return connect.run_action(program, action, self.state_dir)
        if not self._may_act():
            return {"status": c.FAILED, "error": f"{self._halt()}; nothing was changed"}
        try:
            if program == "auto_connect":
                saved = connect.set_auto_connect(self.state_dir, action == "enable", may_act=self._may_act)
                if bool(saved.get("auto_connect", True)) != (action == "enable"):
                    return {"status": c.FAILED, "error": "the choice was not saved; nothing was changed"}
                return {"status": "ok", **saved}
            return self._disable(program) if action == "disable" else self._enable(program)
        except (OSError, ValueError) as exc:  # the lock did not come in time, a stop, or the state folder refused
            return {"status": c.FAILED, "target": program, "action": action, "error": str(exc)}

    def _verify_chat(self, session_id: str) -> dict:
        """One look at one chat through the sidecar Antigravity runs now (``antigravity.verify_chat``): asked only
        while this call may act (asked again after the pings, right before the look), this installation's sidecar is
        registered and the watcher answers with a live epoch; ``ok`` only when that launch, of this version, finds the
        chat as a root conversation."""
        base, unasked = {"target": "antigravity_sidecar", "action": "verify"}, {"visible": False, "code": "not_asked"}
        why = self._halt() if not self._may_act() else "the sidecar is not connected" if not \
            connect.sidecar_registered(self.state_dir) else ""
        epoch = "" if why else self._live_epoch()
        if not epoch:
            why = why or _NO_EPOCH
            return {**base, "status": c.FAILED, "conversation": unasked, "error": f"{why}; nothing was asked"}
        found = antigravity.verify_chat(session_id, self.state_dir, epoch, may_act=self._may_act)
        if found["visible"]:
            return {**base, "status": "ok", "conversation": found}
        why = f"{self._halt()}; nothing was asked" if found["code"] == "not_asked" else found.get("note") or \
            "the sidecar did not confirm this chat"
        if found["code"] == "refused":
            why = ("The sidecar refused before asking for chat metadata. The grant check may have timed out. "
                   "Check the watcher and verify again.")
        return {**base, "status": c.FAILED, "conversation": found, "error": why}

    # -- the roads that need a connection and this watcher's grant ----------------------------------------
    def _live_epoch(self) -> str:
        """The epoch the running watcher answers with right now, '' when it does not answer or may not grant."""
        answer = fence.ask(self.state_dir, {"op": "ping"})
        return str(answer.get("epoch") or "") if answer.get("ok") is True else ""

    def _auto_connect(self, target: str, origin: dict, notices: list,
                      reservation: Optional[Callable[[], bool]] = None) -> bool:
        """On first need, add only our entry and back up the old file. ``connect`` checks the person's choices
        again under lock and asks ``may_act`` at each write. Before replacing a file it records the notice key
        and room, so startup can tell the owner even if this process dies (``connect.owed_notices``).

        Only real changes, including partial ones, earn one passive notice (``_notice``, no model turn).
        The result repeats its words and adds the paths, copy and any error. No change: result only."""
        if not self._first_use_allowed(target, notices) or not self._may_act():
            return False
        key = f"desktop-agents-settings.{target}.{new_corr_id()}"  # one change, one notice, one key for good
        owed = {"key": key, **self._settings_room(origin)} if self.notify else None

        def allowed() -> bool:
            return self._may_act() and (reservation is None or reservation())

        done = connect.run_action(target, "enable", self.state_dir, may_act=allowed, automatic=True, owed=owed)
        ok, facts = done.get("status") == "ok", {"changes": done["changes"]} if done.get("changes") else {}
        if ok:
            text = connect.change_notice(target, done)
        elif facts or done.get("changed"):
            text = connect.partly_notice(target)
            facts = {"error": str(done.get("error") or ""), **facts}
        else:
            notices.append({"text": f"Could not connect {target} automatically: {done.get('error')}"})
            return False
        if text:  # another program's file really changed: told once
            notices.append({"text": text, "notice": self._notice(origin, key, text[:400]), **facts})
        return ok

    def _first_use_allowed(self, target: str, notices: list) -> bool:
        """Preflight only: the actual change rechecks the person's choices under lock."""
        try:
            settings = self._settings()
        except connect.ConnectError as exc:
            notices.append({"text": f"Could not connect {target} automatically: {exc}"})
            return False
        return bool(settings.get("auto_connect", True)) and target not in (settings.get("declined") or [])

    @staticmethod
    def _hook_unavailable(reason: str) -> tuple[str, str]:
        status = c.PROTOCOL_UNSUPPORTED if cursor.lacks(reason) else c.ADAPTER_NOT_CONNECTED
        return status, (f"{reason}; next-turn delivery needs {connect.tool_name('desktop_agent_connect')}"
                        "(program='cursor_hooks', action='enable')")

    def _cursor_hook_target(self, session_id: str, socket_reason: str, notices: list) -> tuple[Optional[dict], str, str]:
        """An existing hook can defer explicitly; only a proven unavailable socket allows first-use setup."""
        reason = socket_reason or "explicit next-turn delivery"
        if refusal := cursor.local_session(session_id):  # before any setting change or queue slot
            return None, refusal, f"{reason}; Cursor's own records hold no open chat with this exact id"
        first_use = not connect.cursor_status(self.state_dir).get("enabled")
        if first_use and (not cursor.socket_unavailable(socket_reason)
                          or not self._first_use_allowed("cursor_hooks", notices)):
            return None, *self._hook_unavailable(socket_reason or "the Cursor socket is available")
        epoch = self._live_epoch()
        if not epoch:
            return None, c.ADAPTER_NOT_CONNECTED, f"{reason}. {_NO_EPOCH}. No hook may act."
        if self._chat_holds_letter(session_id):
            return None, c.FAILED, "an earlier Ouroboros message to this chat still waits for its next turn"
        meta = cursor._meta(session_id)
        return {"sessionId": session_id, "hook": True, "authority_epoch": epoch, "title": str(meta.get("title") or ""),
                "workspace": {"workspacePaths": list(meta.get("workspacePaths") or [])},
                **({"first_use": True} if first_use else {})}, "", "explicit next-turn delivery"

    def _cursor_first_use(self, reason: str, origin: dict, notices: list, corr_id: str, epoch: str) -> Optional[dict]:
        """Connect outside the outbox transaction. Another sender may already have enabled the hook."""
        if connect.cursor_status(self.state_dir).get("enabled"):
            return None

        def reserved() -> bool:
            # cursor_enable checks again under connection_lock after interpreter discovery. Don't reacquire it.
            row = self.outbox.get(corr_id) or {}
            return (row.get("state") == PENDING_SEND and row.get("authority_epoch") == epoch
                    and (read_json(self.state_dir / AUTHORITY_FILE) or {}).get("epoch") == epoch)

        self._auto_connect("cursor_hooks", origin, notices, reserved)
        if connect.cursor_status(self.state_dir).get("enabled"):
            return None
        status, detail = self._hook_unavailable(reason)
        return {"status": status, "detail": f"{detail}; nothing was sent"}

    def _cursor_claim_status(self, record: dict) -> str:
        """'' for a proven hook follow-up boundary; otherwise its pending or inconclusive claim status."""
        where, claim, seen = self.outbox.cursor_letter(record["session_id"], record["corr_id"])
        if claim is None:
            return where  # queued, or lost after the second look
        epoch, loop, follow_up = record.get("authority_epoch"), claim.get("claim_loop"), seen.get("loop")
        if epoch and (claim.get("epoch") != epoch or not record.get("granted_at")):
            return "running"  # this claim is not backed by the letter's recorded grant
        before, after = claim.get("claim_generation"), seen.get("generation")
        if type(loop) is not int or loop < 0 or type(follow_up) is not int or not (
                isinstance(before, str) and before and isinstance(after, str) and after):
            return "running"  # partial claim write or the follow-up has not reported a stop
        return "" if follow_up == loop + 1 and before != after and seen.get("status") == "completed" else "ambiguous"

    def _chat_holds_letter(self, session_id: str) -> bool:
        """Does the chat still hold a hook letter? A waiting slot whose letter is over (its record ended, or the work
        that wrote it is proven gone) is withdrawn first, so an obsolete letter never refuses a new one. A letter a
        hook claimed, one whose work is held and one whose work cannot be read keep the chat."""
        taken = str((self.outbox.cursor_slot(session_id, claimed=True) or {}).get("corr_id") or "")
        if taken and (self.outbox.get(taken) or {}).get("state") not in (PENDING_SEND, WAITING):
            self.outbox.drop_cursor(session_id, taken)  # a claim left behind after its record durably ended
        corr_id = str((self.outbox.cursor_slot(session_id) or {}).get("corr_id") or "")
        if corr_id:
            record = self.outbox.get(corr_id)
            over = record is None or record.get("state") not in (PENDING_SEND, WAITING)
            if (over or self._source_state(record) == "gone") \
                    and self.outbox.withdraw_cursor(session_id, corr_id) and not over:
                self.outbox.transition(corr_id, states={PENDING_SEND, WAITING}, state=EXPIRED, status=c.FAILED,
                                       last_error=_SOURCE_GONE)
        return self.outbox.cursor_pending(session_id)

    def _antigravity_target(self, session_id: str, origin: dict, notices: list,
                            verification_ref: str = "") -> tuple[Optional[dict], str, str]:
        """An Antigravity chat a send may go to, through the sidecar Antigravity runs now. Each choice looks at the
        launch once (``antigravity.target``): one that answers this switched-on registration and takes no letter (an
        older version's, or one busy with another request) is never connected again or awaited, and no setting is
        written. A send that carries ``verify``'s reference goes only through the launch that answered it (the row
        carries the launch ``target`` proved ready), never through one connected meanwhile."""
        enable = f"enable with {connect.tool_name('desktop_agent_connect')}(program='antigravity_sidecar', " \
                 "action='enable')"
        try:
            declined = self._declined("antigravity_sidecar")
        except connect.ConnectError as exc:  # the person's choices unread: never sent as if they allowed it
            return None, c.FAILED, f"{exc}; nothing sent"
        if declined:  # the person's disable outranks a listener that still runs
            return None, c.ADAPTER_NOT_CONNECTED, f"the Antigravity sidecar was disabled; {enable}"
        row, refusal, held = antigravity.target(session_id, self.state_dir)
        if refusal == c.ADAPTER_NOT_CONNECTED and not (held or verification_ref) and self._live_epoch() \
                and self._auto_connect("antigravity_sidecar", origin, notices):  # no grant, no setting changed
            for waited in range(11):  # Antigravity loads the new registration within seconds
                if not self._running():
                    return None, c.FAILED, c.STOPPED
                row, refusal, held = antigravity.target(session_id, self.state_dir)
                if refusal != c.ADAPTER_NOT_CONNECTED or held:
                    break
                if not self._running():
                    return None, c.FAILED, c.STOPPED
                if waited < 10:
                    time.sleep(1.0)
        if refusal:
            return row, refusal, held or (enable if refusal == c.ADAPTER_NOT_CONNECTED else "")
        if verification_ref and not antigravity.ref_matches(row, verification_ref):
            return None, c.ADAPTER_NOT_CONNECTED, ("the Antigravity sidecar is not the launch that verified this chat "
                                                   "(Antigravity restarted it); verify the chat again; nothing sent")
        epoch = self._live_epoch()
        if not epoch:
            return None, c.ADAPTER_NOT_CONNECTED, f"{_NO_EPOCH}. Nothing sent."
        return {**row, "authority_epoch": epoch}, "", ""

    def _disable(self, program: str) -> dict:
        """The person's disable, as one ordered step under the connection lock: their choice is saved, this
        installation's entries are removed and the letters still waiting for the connection are withdrawn, so no
        letter admitted before it is handed over later and none is admitted or granted after it. What the connection
        looks like afterwards is read once the lock is released (that reading may ask the sidecar's socket)."""
        reason = "withdrawn: the Cursor hook was disabled" if program == "cursor_hooks" else _SUPERSEDED
        with connect.connection_lock(self.state_dir):
            connect.set_declined(self.state_dir, program, True, may_act=self._may_act, locked=True)
            try:  # the choice is saved: whatever the removal does, nothing still waiting is handed over
                result = connect.run_action(program, "disable", self.state_dir, may_act=self._may_act, locked=True)
            finally:
                withdrawn = self._withdraw(reason, program)
                if program == "cursor_hooks":
                    self.outbox.drop_unclaimed_cursor()
        if result.get("status") == "ok":
            result = {**connect.run_action(program, "status", self.state_dir), **result}
        return {**result, "withdrawn": withdrawn}

    def _enable(self, program: str) -> dict:
        """The person's enable clears their earlier disable first; a letter that disabled connection still holds is
        withdrawn before it serves again, never handed over by the new one."""
        with connect.connection_lock(self.state_dir):
            if self._declined(program):
                connect.set_declined(self.state_dir, program, False, may_act=self._may_act, locked=True)
                self._withdraw(_SUPERSEDED, program)
        return connect.run_action(program, "enable", self.state_dir, may_act=self._may_act)


def _over(live: Optional[threading.Event]) -> bool:
    """The watcher run this latch belongs to was cancelled (Off, a reload, a stop). A tool call has no latch."""
    return live is not None and not live.is_set()


def _ungranted(record: dict) -> bool:
    return not record.get("granted_at")


def _scope() -> dict:
    """This installation's scope marker (``OURO_INSTALL_SCOPE_<32 hex>=1``, no secret in it) for the one ``agentapi``
    launch a sidecar grant permits, as ``common.child_env`` gives the host's own children, so Panic ends that launch
    too; read from this process, never from a request. None found: nothing is added."""
    from ouroboros.process_scope import installation_scope_entries

    found = installation_scope_entries()
    return {"scope": found} if found else {}


def _line_value(raw: bytes) -> dict:
    """One complete JSON-object line of ``fence``'s exchange, else ValueError."""
    if not raw.endswith(b"\n") or len(raw) > fence.MAX_LINE:
        raise ValueError("no complete line")
    value = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("not a JSON object")
    return value
