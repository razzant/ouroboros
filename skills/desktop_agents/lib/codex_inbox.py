"""Current-turn offers for the optional, manually configured Codex receiver.

The tool hands one signed letter to the existing watcher over its authenticated epoch, then waits for facts only.
The watcher must first have seen the receiver's content-free hook for this exact turn. Its readiness signal
neither grants a handoff nor proves MCP acceptance. Opening an offer and marking a possible release are separate
outbox transitions. Only the latter permits a payload write; a failed write or lost ACK cannot become a second release.
"""
from __future__ import annotations

import asyncio
import contextvars
import errno
import json
import os
import re
import socket
import sqlite3
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from ouroboros.store_access import acquisition_until

from ..codex_receiver import inbox
from . import codex, common as c, connect
from .store import EXPIRED, FAILED, PENDING_SEND, STEERED, UNKNOWN, WAITING, now_iso, read_json

fence = c.fence()
_REF = re.compile(r"dag-[0-9a-f]{12}")
_PENDING = c.OFFERED_CURRENT_TURN
_MISS = c.CURRENT_TURN_UNAVAILABLE
_UNKNOWN = c.SENT_UNCONFIRMED
_ACK = c.DELIVERED_STEERED
_PRESENCE_LIMIT = 256
_PRESENCE_LIFETIME = 24 * 60 * 60  # Permit a long first tool step even without another model request.
_INLINE_GRACE_SEC = 5  # Same result handoff allowance as an ordinary waiting send.
_IO_FAILURES = (OSError, ValueError, RecursionError, sqlite3.Error, asyncio.TimeoutError)
_OFFER_DETAIL = ("The letter is offered to that exact Codex turn. No handoff is confirmed; nothing was queued. "
                 "The local receiver may take it at a later tool boundary in that same turn.")
_MISS_DETAIL = "The offer closed before the letter was handed over. Nothing was queued."
_ARM_STOPPED = "The watcher, reservation or permission is no longer active. Nothing was sent or queued."
_ARM_UNVERIFIED = "The running Codex turn could not be re-verified. Nothing was sent or queued."
_ARM_CHANGED = "The selected Codex turn ended or changed. Nothing was sent or queued."
_UNKNOWN_DETAIL = "The handoff is unconfirmed; it may have happened. Nothing was queued."
_TAKEN_DETAIL = ("Codex's opted-in receiver acknowledged the letter in that turn. This does not prove model reading. "
                 "The turn is shared and its answer will not be forwarded as a reply to the letter.")


def _left(record: dict) -> float:
    try:
        end = datetime.fromisoformat(record["expires_at"])
        return end.timestamp() - time.time() if end.tzinfo is not None else 0.0
    except (KeyError, TypeError, ValueError, OverflowError):
        return 0.0


def _frame(text: str) -> bytes:
    if not isinstance(text, str) or not text.startswith("[Message from Ouroboros · room:") or "\x00" in text:
        raise ValueError("not a signed letter")
    return inbox.encode({"text": text}, inbox.MAX_LETTER_BYTES)


def _handoff(root: Path, corr_id: str, text: str, may_act: Callable[[], bool], deadline: float) -> str:
    """One worker-to-watcher handoff; failure after disclosure is not evidence it refused the offer."""
    try:
        live = read_json(root / fence.AUTHORITY_FILE) or {}
        timeout = min(fence.ASK_TIMEOUT_SEC, deadline - time.monotonic())
        if not inbox.supported() or not live.get("epoch") or timeout <= 0 or not may_act():
            return _MISS
        answer = fence.exchange(live["port"], live["secret"], {"op": "codex_offer", "epoch": live["epoch"],
                                "corr_id": corr_id, "text": text}, timeout)
    except (KeyError, fence.NotDisclosed):
        return _MISS
    except (OSError, ValueError):
        return _UNKNOWN
    if answer.get("ok") is True and answer.get("offer") == _PENDING:
        return _PENDING
    if answer.get("offer") == _MISS or answer.get("detail") == "unknown op":  # old watcher, never an accepted offer
        return _MISS
    return _UNKNOWN


def send(service: Any, corr_id: str, text: str, wait_sec: int, tool_deadline: float) -> dict:
    """Offer the reserved letter once, then observe until the caller's short wait ends. Never starts a reader."""
    now = time.monotonic()
    deadline = min(tool_deadline, now + wait_sec)
    outbox = service.outbox
    # Preserve a bounded inline carrier before disclosing the offer, including a zero-second wait's handoff.
    inline_seconds = min(tool_deadline - now, max(wait_sec, fence.ASK_TIMEOUT_SEC))
    lease = time.time() + max(0.0, inline_seconds) + _INLINE_GRACE_SEC
    reserved = outbox.transition(corr_id, states={PENDING_SEND}, by="inline", lease=lease)
    if reserved and _handoff(service.state_dir, corr_id, text, service._may_act, tool_deadline) == _MISS:
        outbox.transition(corr_id, states={PENDING_SEND}, state=FAILED, status=_MISS, transport_status=_MISS,
                          last_error=codex._INBOX_HINT)
    record = service._get(corr_id)
    while record.get("state") in (PENDING_SEND, WAITING) and record.get("carrier") == "inline" and service._running():
        left = deadline - time.monotonic()
        if left <= 0:
            break
        time.sleep(min(0.25, left))
        record = service._get(corr_id)
    if record.get("state") in (PENDING_SEND, WAITING):
        record = (outbox.transition(corr_id, states={PENDING_SEND, WAITING}, by="inline", carrier="watcher", lease=0)
                  or service._get(corr_id))
    status = record.get("status") or _UNKNOWN
    detail = record.get("last_error") or {_PENDING: _OFFER_DETAIL, _ACK: _TAKEN_DETAIL}.get(status, _UNKNOWN_DETAIL)
    out = c.show_placement({"status": status, "detail": detail, "correlation_id": corr_id,
                            **c.turn_facts({**record, "status": status})}, c.missed_now(record))
    if status == _PENDING:
        out["guidance"] = "The original turn can still take this letter. Follow this reference; do not send it again."
    elif status != _ACK:
        out["guidance"] = ("Report the unconfirmed or missed correction now. Check this correlation_id in the sending "
                           "room; never resend or switch transports.")
    if record.get("state") in (PENDING_SEND, WAITING):
        out["watched_until"] = record.get("expires_at")
    elif record.get("carrier") == "inline":
        # Only this worker observed the settled fact before returning. A lost worker leaves it due at lease end.
        outbox.end_notice(f"peer-placement:{corr_id}")
    return out


def _settle(service: Any, corr_id: str, epoch: str, outcome: str, reason: str = "", *,
            prior: str = "", notify: bool = True) -> dict | None:
    """Withdraw before the claim, or settle a claimed write. A lost in-flight write is never a miss."""
    record = service.outbox.get(corr_id) or {}
    prior = prior or record.get("status")
    if prior not in (_PENDING, _UNKNOWN) or record.get("status") != prior or record.get("authority_epoch") != epoch:
        return None
    if outcome == "withdraw":
        outcome = _MISS if prior == _PENDING else _UNKNOWN
    if outcome == _ACK and prior != _UNKNOWN:
        return None
    changes = ({"pre_send_watermark": {**record["pre_send_watermark"], "took": True}, "turn_effect": "steered"}
               if outcome == _ACK else {"missed_now": True} if outcome == _MISS else {})
    def same_offer(row: dict) -> bool:
        return (row.get("codex_offer") is True and row.get("authority_epoch") == epoch
                and row.get("status") == prior)

    error = (reason or _MISS_DETAIL) if outcome == _MISS else _UNKNOWN_DETAIL if outcome == _UNKNOWN else ""
    return service.outbox.record_codex_placement(
        record, WAITING, same_offer, outcome, notify=notify and bool(service.notify), last_error=error,
        state={_MISS: EXPIRED, _UNKNOWN: UNKNOWN, _ACK: STEERED}[outcome], **changes)


def _refuse_setup(service: Any, ref: str, digest: str, reason: str) -> dict | None:
    """Close only the same reservation before arming; a watcher that armed it already owns the outcome."""
    record = service.outbox.get(ref)
    if not record or (record.get("pre_send_watermark") or {}).get("letter_sha256") != digest:
        return None
    # A setup refusal is current_turn_unavailable, not a missed delivery after an offer was armed.
    return service.outbox.refuse_codex_setup(record, reason, notify=bool(service.notify))


def withdraw(service: Any, record: dict, reason: str) -> dict | None:
    """Ordinary epoch teardown owns the record even if a former watcher process already died."""
    ref = record["corr_id"]
    if service._codex_inbox is not None:
        service._codex_inbox.cancel(ref)
    return _settle(service, ref, record["authority_epoch"], "withdraw", reason)


def _reclaim_socket(path: Path, kind: int, label: str) -> None:
    """Under the connection lock, reclaim only this private locator with a definite refusal."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid():
        raise inbox.MailboxPathError(f"The {label} entry is not an owned socket; inspect it before restarting.")
    with socket.socket(socket.AF_UNIX, kind) as probe:
        probe.setblocking(False)
        try:
            probe.connect(str(path))  # no data sent; only a definite dead endpoint is reclaimable
        except FileNotFoundError:
            return
        except ConnectionRefusedError:
            try:
                current = path.lstat()
                if (current.st_mode == info.st_mode and current.st_uid == info.st_uid
                        and inbox.file_identity(current) == inbox.file_identity(info)):
                    path.unlink()
            except FileNotFoundError:
                pass
            return
    raise inbox.MailboxPathError(f"Another watcher already owns the {label} socket.")


class _Socket:
    """One private locator, disposed even if registration was cancelled in its setup thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.closed = False
        self.listener: socket.socket | None = None
        self.path: Path | None = None
        self.identity = None

    def open(self, root: Path, address: tuple[str, str] | None = None) -> bool:
        """Bind under the caller's connection lock, including the stream's transition to listening."""
        with self.lock:
            if self.closed:
                return False
            if address is None:
                self.path = inbox.registration_path(root, create=True)
                kind, label = socket.SOCK_DGRAM, "registration"
            else:
                self.path = inbox.socket_path(root, *address, create=True)
                kind, label = socket.SOCK_STREAM, "offer"
            self.listener = socket.socket(socket.AF_UNIX, kind)
            try:
                self.listener.bind(str(self.path))
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
                _reclaim_socket(self.path, kind, label)
                self.listener.bind(str(self.path))  # exactly one exclusive retry, never replace a competing bind
            self.identity = inbox.file_identity(self.path.lstat())
            os.chmod(self.path, 0o600)
            self.listener.setblocking(False)
            if address is not None:
                self.listener.listen(2)
            return True

    def close(self) -> None:
        with self.lock:
            self.closed = True
            # Unlink while still bound. A replacement cannot mistake the open endpoint for a stale one.
            if self.path is not None and self.identity is not None:
                with suppress(OSError):
                    if inbox.file_identity(self.path.lstat()) == self.identity:
                        self.path.unlink()
                self.identity = None
            if self.listener is not None:
                self.listener.close()
                self.listener = None


async def _control(peer: socket.socket, deadline: float) -> dict:
    """The existing Unix wire (one bounded JSON-object line), read without pinning a thread."""
    loop, raw = asyncio.get_running_loop(), bytearray()
    while len(raw) < inbox.MAX_CONTROL_BYTES:
        left = inbox.remaining(deadline)
        chunk = await asyncio.wait_for(loop.sock_recv(peer, inbox.MAX_CONTROL_BYTES - len(raw)), left)
        if not chunk:
            break
        raw.extend(chunk)
        if b"\n" in chunk:
            if raw.endswith(b"\n") and raw.count(b"\n") == 1:
                value = json.loads(raw)
                if isinstance(value, dict):
                    inbox.remaining(deadline)  # an event-loop delay can let a complete frame arrive too late
                    return value
            break
    raise ValueError("no complete mailbox control frame")


def _peer_waiting(peer: socket.socket) -> bool:
    """A closed peer or unexpected early input cannot claim the one write."""
    try:
        peer.recv(1, socket.MSG_PEEK)
    except BlockingIOError:
        return True
    except OSError:
        return False
    return False


class Inbox:
    """Live sockets and bounded coroutine work for one run of the existing authority watcher."""

    def __init__(self, service: Any, live: threading.Event) -> None:
        self.service, self.live = service, live
        self.loop = asyncio.get_running_loop()
        # Native turn checks must not queue behind watcher passes or occupy the sidecar's grant slots.
        self.workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="desktop-codex")
        self.closed = False
        self.tasks: dict[str, asyncio.Task] = {}
        self.registration: _Socket | None = None
        self.registration_error = ""
        self._presence_lock = threading.Lock()
        self._presence: dict[bytes, tuple[str, float]] = {}
        self._rollout_checks: dict[str, tuple] = {}  # only the periodic watcher pass uses this cache

    def _run(self, fn, *args, **kwargs):
        context = contextvars.copy_context()
        return self.loop.run_in_executor(self.workers, lambda: context.run(fn, *args, **kwargs))

    async def start(self) -> bool:
        """Attach the optional registration reader. False asks the existing watcher to retry a busy lock."""
        if not inbox.supported():
            return True
        opening = self._run(self._open_registration)
        try:
            self.registration = await asyncio.shield(opening)
        except connect.ConnectError:
            return False
        except asyncio.CancelledError:
            # Do not make watcher teardown wait on the connection lock or an unfinished bind.
            def close_late(future: asyncio.Future) -> None:
                with suppress(connect.ConnectError):
                    if registration := future.result():
                        registration.close()

            opening.add_done_callback(close_late)
            raise
        if self.registration is not None and self.live.is_set():
            listener = self.registration.listener
            self.loop.add_reader(listener, self._record_presence, listener)
        return True

    def _open_registration(self) -> _Socket | None:
        registration = _Socket()
        keep = False
        try:
            with connect.connection_lock(self.service.state_dir):
                if self.live.is_set() and registration.open(self.service.state_dir) and self.live.is_set():
                    keep = True
                    return registration
        except connect.ConnectError:
            raise  # contention is not evidence that the registration path itself is unusable
        except inbox.MailboxPathError as error:
            self.registration_error = str(error)  # fixed guidance only; no local paths
        except _IO_FAILURES:
            self.registration_error = ("Check that the private skill state directory exists and is writable "
                                       "and the socket name is free.")
        finally:
            if not keep:
                registration.close()
        if self.registration_error:
            self.service._log("warning", f"desktop agents: Codex registration unavailable. {self.registration_error}")
        return None

    def _record_presence(self, listener: socket.socket) -> None:
        """One datagram per readiness callback; no history, settings, payloads or durable turn records."""
        try:
            key = listener.recv(inbox.TURN_DIGEST_BYTES + 1)
        except OSError:
            return
        epoch = self.service.epoch
        if len(key) != inbox.TURN_DIGEST_BYTES or not self._live_epoch(epoch):
            return
        with self._presence_lock:
            now = time.monotonic()
            while self._presence:
                first = next(iter(self._presence))
                observed, expires = self._presence[first]
                if observed == epoch and expires > now:
                    break
                del self._presence[first]
            self._presence.pop(key, None)
            if len(self._presence) >= _PRESENCE_LIMIT:
                self._presence.pop(next(iter(self._presence)))
            self._presence[key] = (epoch, now + _PRESENCE_LIFETIME)

    def _registered(self, address: tuple[str, str], epoch: str) -> bool:
        with self._presence_lock:
            observed, expires = self._presence.get(inbox.turn_digest(*address), ("", 0.0))
            return observed == epoch and expires > time.monotonic()

    def _live_epoch(self, epoch: str) -> bool:
        return bool(epoch and epoch == self.service.epoch and self.live.is_set())

    def _permission(self, record: dict, epoch: str, deadline: float) -> str:
        svc = self.service
        if (not self._live_epoch(epoch) or _left(record) <= 0
                or (read_json(svc.state_dir / fence.AUTHORITY_FILE) or {}).get("epoch") != epoch):
            return "denied"
        with acquisition_until(deadline):
            source = svc._source_state(record)
        if source in ("held", "busy") or time.monotonic() >= deadline:
            return "deferred"
        return "granted" if not source and svc._skill_ok() and svc._host_ok() and self._live_epoch(epoch) else "denied"

    async def accept(self, request: dict, secret: str) -> dict:
        """After the fence proved this worker, arm its existing reservation, never one made by the receiver."""
        ref, epoch, text = request.get("corr_id"), request.get("epoch"), request.get("text")
        if not (inbox.supported() and isinstance(ref, str) and _REF.fullmatch(ref)
                and isinstance(epoch, str) and self._live_epoch(epoch) and secret == self.service.secret):
            return {"ok": False, "offer": _MISS}
        if ref in self.tasks:
            return {"ok": False, "offer": _UNKNOWN}  # join only by reading the original record
        try:
            frame = _frame(text)
        except (ValueError, UnicodeError):
            return {"ok": False, "offer": _MISS}
        ready = self.loop.create_future()
        task = self.tasks[ref] = self.loop.create_task(self._serve(ref, epoch, c.letter_digest(text), frame, ready))

        def done(task: asyncio.Task) -> None:
            if self.tasks.get(ref) is task:
                self.tasks.pop(ref, None)
            if not task.cancelled() and (error := task.exception()) is not None:
                message = f"desktop agents: Codex offer stopped unexpectedly ({type(error).__name__})"
                self._run(self.service._log, "warning", message)
            if not ready.done():
                ready.set_result(_UNKNOWN)  # e.g. the run ended even before the coroutine started
            if self.closed and not self.tasks:
                self.workers.shutdown(wait=False)

        task.add_done_callback(done)
        offered = await asyncio.shield(ready)
        return {"ok": offered == _PENDING, "offer": offered}

    def _arm(self, sock: _Socket, ref: str, epoch: str, digest: str) -> tuple[dict | None, str]:
        deadline = time.monotonic() + fence.ASK_TIMEOUT_SEC
        svc = self.service
        record = svc.outbox.get(ref) or {}
        mark = record.get("pre_send_watermark") or {}
        address = record.get("session_id"), mark.get("steer_turn_id")
        if (record.get("program") != "codex" or record.get("codex_offer") is not True
                or record.get("state") != PENDING_SEND or mark.get("letter_sha256") != digest
                or not inbox.valid_address(*address) or not self._live_epoch(epoch)):
            return None, _ARM_STOPPED
        if self.registration_error:
            return None, (f"Codex registration unavailable. {self.registration_error} After resolving it, restart "
                          "the skill with one watcher per state directory. Nothing was sent or queued.")
        if not self._registered(address, epoch):
            return None, codex._INBOX_HINT
        active = codex.active_offer_turn(record)
        if active is None and self._live_epoch(epoch) and time.monotonic() < deadline:
            active = codex.active_offer_turn(record)  # one bounded re-read if the rollout moved during observation
        if active is not True:
            return None, _ARM_CHANGED if active is False else _ARM_UNVERIFIED
        with connect.connection_lock(svc.state_dir), svc._grant_lock:
            if (self._permission(record, epoch, deadline) != "granted" or not self._registered(address, epoch)
                    or not sock.open(svc.state_dir, address)):
                return None, _ARM_STOPPED
            if not self._live_epoch(epoch) or not svc._host_ok():
                return None, _ARM_STOPPED
            # Keep the existing partial index's conservative transport flag while the offer lives. The public status
            # below distinguishes an offer (no proof of a release) from a release claim (possible until ACK).
            armed = svc.outbox.transition(ref, states={PENDING_SEND}, state=WAITING, status=_PENDING,
                                          transport_status=_UNKNOWN, authority_epoch=epoch, sent_at=now_iso())
            return armed, "" if armed else _ARM_STOPPED

    def _authorize(self, record: dict, epoch: str, peer: socket.socket, *, claim: bool, deadline: float) -> str:
        """Only a definitive pre-claim deferral can renew the availability notice."""
        svc, ref = self.service, record["corr_id"]
        if not self._live_epoch(epoch):
            return "denied"
        if time.monotonic() >= deadline:
            return "deferred"
        if claim:
            permission = self._permission(record, epoch, deadline)
            if permission != "granted":
                return permission
        # A content-free notice needs one native observation and the locked permission check. The actual
        # payload claim also rechecks both after waiting for locks and persisting the claim.
        active = codex.active_offer_turn(record)
        if active is not True:
            return "deferred" if active is None else "withdrawn"
        with ExitStack() as locks:
            try:
                locks.enter_context(connect.connection_lock(svc.state_dir))
            except connect.ConnectError:
                return "deferred"  # no claim was attempted, even if lock acquisition outwaited the read
            locks.enter_context(svc._grant_lock)
            if time.monotonic() >= deadline:
                return "deferred"
            current = svc.outbox.get(ref) or {}
            if (current.get("state") != WAITING or current.get("status") != _PENDING
                    or current.get("authority_epoch") != epoch):
                return "denied"
            permission = self._permission(current, epoch, deadline)
            if permission != "granted":
                return permission
            if time.monotonic() >= deadline or not _peer_waiting(peer):
                return "deferred"
            # Reserve the only allowed payload write before attempting it. Clearing the epoch can then distinguish
            # what definitely never left from what might have; no other recipient can claim this record.
            if not claim:
                return "granted"
            if not svc.outbox.transition(
                    ref, states={WAITING}, status=_UNKNOWN,
                    where=lambda row: row.get("status") == _PENDING and time.monotonic() < deadline
                    and row.get("authority_epoch") == epoch and _peer_waiting(peer)):
                return "deferred"  # the transaction definitively did not claim; the next notice rechecks the row
        # Recheck native placement and controls after any waits on the locks, without holding either lock across
        # the rollout read. A claim that no longer qualifies never attempts a payload write.
        if (time.monotonic() < deadline and codex.active_offer_turn(record) is True
                and self._permission(current, epoch, deadline) == "granted"):
            return "granted"
        return "withdrawn"

    async def _latest_host_ok(self) -> bool:
        """Recheck Panic at the payload boundary, using the same fast absence proof as the watcher."""
        quiet = self.service.panic_quiet
        return bool(quiet and quiet() is True) or await self._run(self.service._host_ok)

    async def _serve(self, ref: str, epoch: str, digest: str, frame: bytes, ready: asyncio.Future) -> None:
        sock = _Socket()
        try:
            try:
                armed, detail = await self._run(self._arm, sock, ref, epoch, digest)
            except _IO_FAILURES:
                armed = None
                detail = "The local offer could not be set up. Nothing was sent or queued."
            if not armed:
                await self._run(sock.close)
                ended = await self._run(_refuse_setup, self.service, ref, digest, detail)
                ready.set_result(_MISS if ended else _UNKNOWN)
                return
            ready.set_result(_PENDING)
            try:
                outcome, reason = await self._receive(sock.listener, armed, epoch, frame)
                await self._run(sock.close)  # drop the locator before the receipt permits another offer
                await self._run(_settle, self.service, ref, epoch, outcome, reason)
            except _IO_FAILURES:
                await self._run(sock.close)
                await self._run(_settle, self.service, ref, epoch, "withdraw", _MISS_DETAIL)
        finally:
            await self._run(sock.close)

    async def _receive(self, listener: socket.socket, record: dict, epoch: str, frame: bytes) -> tuple[str, str]:
        address = [record["session_id"], record["pre_send_watermark"]["steer_turn_id"]]
        end = time.monotonic() + max(0.0, _left(record))
        announced = False
        while self._live_epoch(epoch) and _left(record) > 0:
            try:
                left = inbox.remaining(end)
                peer, _ = await asyncio.wait_for(self.loop.sock_accept(listener), left)
            except (OSError, asyncio.TimeoutError):
                break
            with peer:
                peer.setblocking(False)
                accepted = time.monotonic()
                try:
                    req = await _control(peer, min(end, accepted + inbox.NOTICE_SECONDS))
                    if req.get("address") != address:
                        continue
                    read = req.get("op") == "read" and announced
                    notice = req.get("op") == "notice" and not announced
                    if not (read or notice):
                        continue
                    budget, reserve = (inbox.READ_SECONDS, inbox.ACK_RESERVE_SECONDS) if read else (
                        inbox.NOTICE_SECONDS, inbox.NOTICE_RESERVE_SECONDS)
                    left = req.get("remaining_seconds")
                    if type(left) not in (int, float) or not reserve < left <= budget:
                        continue
                    # Rebase only onto the watcher clock; do not give back control-frame or authorization time.
                    deadline = min(end, accepted + left)
                    write_by = deadline - reserve
                    if time.monotonic() >= write_by:
                        if read:
                            announced = False  # an exact read ran out of time before attempting authorization
                        continue
                except _IO_FAILURES:
                    continue  # invalid control bytes cannot consume the offer
                try:
                    grant = await self._run(self._authorize, record, epoch, peer, claim=read, deadline=write_by)
                except _IO_FAILURES:
                    if read:
                        return "withdraw", _MISS_DETAIL  # reconcile the actual claim phase; never try it again
                    continue
                if grant == "deferred":
                    if read:
                        announced = False  # a fresh hook may announce availability, not repeat this read
                    continue
                if grant == "denied":
                    continue
                if grant == "withdrawn" or not self._live_epoch(epoch) or _left(record) <= 0:
                    # The claim, if any, made no write. Teardown that already took it still owns its receipt.
                    return _MISS, _MISS_DETAIL
                if notice:
                    try:
                        left = inbox.remaining(write_by)
                        await asyncio.wait_for(self.loop.sock_sendall(peer, b'{"available":true}\n'), left)
                        announced = True
                    except _IO_FAILURES:
                        pass  # the notice contains no letter and does not consume the offer
                    continue
                attempted = False
                try:
                    async def put() -> bool:
                        nonlocal attempted
                        # wait_for schedules the write separately. Recheck the run latch at that last boundary too.
                        if (not await self._latest_host_ok() or not self._live_epoch(epoch)
                                or time.monotonic() >= write_by or _left(record) <= 0 or not _peer_waiting(peer)):
                            return False
                        attempted = True
                        await self.loop.sock_sendall(peer, frame)
                        return True

                    if not await asyncio.wait_for(put(), max(0, write_by - time.monotonic())):
                        return _MISS, _MISS_DETAIL
                    ack = await _control(peer, deadline)
                    return (_ACK if set(ack) == {"ack"} and ack["ack"] is True else _UNKNOWN), ""
                except _IO_FAILURES:
                    return (_UNKNOWN, "") if attempted else (_MISS, _MISS_DETAIL)
        return _MISS, "The watch ended before any handoff to the selected Codex turn."

    def _rollout_stamp(self, record: dict) -> tuple | None:
        path = (record.get("pre_send_watermark") or {}).get("path")
        if not isinstance(path, str) or not path:
            return None
        try:
            row = c.first(codex.threads(session_id=record["session_id"], include_closed=True, limit=1,
                                       include_exec=True, report_errors=True)) or {}
            info = os.stat(path)
        except (OSError, sqlite3.Error):
            return None  # let the full observer distinguish loss of the thread from a read failure
        if not row:
            return None
        return (*(row.get(key) for key in ("id", "rollout_path", "cwd", "source", "archived")),
                info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def _offer_ended(self, record: dict) -> bool:
        """Reuse passive observations only after the exact turn was proved active at the sampled stamp."""
        ref, stamp = record["corr_id"], self._rollout_stamp(record)
        if stamp is not None and stamp == self._rollout_checks.get(ref):
            return False
        self._rollout_checks.pop(ref, None)
        active = codex.active_offer_turn(record)
        if active is True and stamp is not None:
            # Sample before reading, so a later change invalidates the cache even if it races the observation.
            self._rollout_checks[ref] = stamp
        return active is False

    def prune_checks(self, live_refs: set[str]) -> None:
        for ref in self._rollout_checks.keys() - live_refs:
            self._rollout_checks.pop(ref, None)

    def check(self, record: dict) -> dict:
        """The existing watcher's due look at an unclaimed offer (not a transcript reply check)."""
        ref, epoch = record["corr_id"], record.get("authority_epoch") or ""
        prior = record.get("status")
        if not self._live_epoch(epoch):
            reason = "The watcher stopped before the letter was handed over."
        elif _left(record) <= 0:
            reason = "The watch ended before any handoff to the selected Codex turn."
        elif prior != _PENDING:
            return record  # within the watch, the one in-flight read owns the ACK
        elif self.service._source_state(record) == "gone":
            reason = "The work that sent the letter stopped before it was handed over."
        elif self._offer_ended(record):
            reason = "The selected Codex turn ended or changed before the letter was handed over."
        else:
            return record
        # A read may have claimed this while we looked. Never overwrite that claim with a miss.
        ended = _settle(self.service, ref, epoch, "withdraw", reason, prior=prior)
        if ended:
            self.cancel(ref)
        return ended or self.service._get(ref)

    def cancel(self, ref: str) -> None:
        with suppress(RuntimeError):  # a former loop already retired
            self.loop.call_soon_threadsafe(self._cancel, ref)

    def _cancel(self, ref: str) -> None:
        if task := self.tasks.get(ref):
            task.cancel()

    def close(self) -> None:
        """The run latch is already clear; its sockets receive no more grants while cleanup runs."""
        if self.registration is not None:
            self.loop.remove_reader(self.registration.listener)
            self.registration.close()
            self.registration = None
        with self._presence_lock:
            self._presence.clear()
        self.closed = True
        for ref in tuple(self.tasks):
            self._cancel(ref)
        if not self.tasks:  # otherwise the last offer still needs its worker to close the socket
            self.workers.shutdown(wait=False)
