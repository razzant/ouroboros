"""Dedicated ASGI letters door: a POSIX Unix-domain socket, or an exclusive Windows loopback TCP port.

The letters door exposes only peer-authenticated letter routes (``/api/letters*`` and
``POST /api/letters/channel``) and one-time invitation introduction (``POST /api/peer-links/introduce``).
It runs as its own Starlette ASGI application wrapped in ``PeerDoorAuthGate``, with no owner branch:
requests without a valid link key or invitation token, requests for any other path, and all WebSocket
connections are refused regardless of network password or owner cookies.

On Windows (an opener only, reached by its own ``ssh.exe`` ``-R`` forward) the door binds ``127.0.0.1:0`` with
``SO_EXCLUSIVEADDRUSE``, never the main port, serves without proxy headers, and additionally requires a direct
numeric loopback client, ``Host: peer.localhost`` exactly and no ``Origin`` (a browser page cannot satisfy both).
The exclusive bind keeps the address, not the port: another account may hold ``0.0.0.0`` on it, and such a
listener may receive connections for ``127.0.0.1`` once the door's listener is gone. So the listener must outlive
every ``ssh.exe`` whose ``-R`` delivers here: each tunnel ``ssh.exe`` inherits its own handle to it when it is created
(:func:`lend_door_listener`), and the listener closes only with its last handle, after that process's last thread,
whatever ends this process. Here, too, uvicorn serves a duplicate and closes only that; the original stays bound
until every owned ``ssh.exe`` is confirmed stopped (after an unconfirmed or failed stop this module holds it,
beyond the server session that opened it, until a later confirmed stop or process exit).

The v3 TLS door (``ensure_tls_door_running``) serves the same routes over TLS 1.3 with the installation's one
certificate (``peer_tls``): ``door-tls.sock`` beside ``door.sock`` on POSIX, an exclusive ``127.0.0.1`` listener on
Windows that takes a fresh port at every start while its ``door_cert_sha256`` stays. It starts lazily, when this
installation hosts or holds a v3 link, and stops with the other embedded services; after a failed start or an end
nobody asked for it is started again, after a growing pause, for as long as it is needed. Every dialler pins the
certificate before it sends a byte; the Windows TLS listener therefore closes as soon as its door ends. While this
installation does not host (``tls_hosting``) the Windows TLS door admits only its own ``ssh.exe``, as the plain door;
while it hosts, every request authenticates by its link key or invitation token, and connections arriving through
``sshd`` are not attributed to a process. Each door stamps its tag (``server_auth.PEER_DOORS``) and admits only the
link shapes listed for it.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import pathlib
import socket
import stat
import threading
import time
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from ouroboros import peer_channel, starlette_backport
from ouroboros.platform_layer import IS_WINDOWS
from ouroboros.server_auth import _peer_refusal, authenticate_peer_scope, recall_peer_admitted

log = logging.getLogger(__name__)


def peer_door_routes() -> list[Route]:
    """Exact route table of the dedicated letters door (handlers shared with the main port)."""
    from ouroboros.gateway.peer_letters_api import peer_door_letter_routes

    return peer_door_letter_routes()


PEER_DOOR_HOST = "peer.localhost"


def _tcp_door_refusal(scope: Scope) -> str:
    """Why a request on the Windows TCP door is not from our own SSH forward ("" when admissible)."""
    headers = [(bytes(name).lower(), bytes(value)) for name, value in scope.get("headers") or []]
    hosts = [value for name, value in headers if name == b"host"]
    if len(hosts) != 1 or hosts[0].decode("latin-1").strip().lower() != PEER_DOOR_HOST:
        return "this door answers only Host: peer.localhost"
    if any(name == b"origin" for name, _value in headers):
        return "browser requests are not admitted on the letters door"
    if not recall_peer_admitted(scope):
        return "this door accepts only a direct loopback connection"
    return ""


class PeerDoorAuthGate:
    """Peer-only ASGI gate for the dedicated letters door: never has an owner branch. ``door`` is its tag (by
    default the plain door of this platform); ``hosting``, when given, is a blocking ``() -> bool``: while it holds, a
    TCP door authenticates every request without the own-``ssh.exe`` check (an unreadable answer is not hosting)."""

    def __init__(self, app: ASGIApp, *, drive_root: pathlib.Path, tcp_mode: bool = False,
                 client_verifier: Any = None, door: str = "", hosting: Any = None) -> None:
        self.app = app
        self._drive_root = pathlib.Path(drive_root)
        self._tcp_mode = bool(tcp_mode)
        self._client_verifier = client_verifier  # Windows: (client_port) -> (ok, why), blocking
        self._door = door or ("win_plain" if tcp_mode else "uds_plain")
        self._hosting = hosting

    async def _hosting_now(self) -> bool:
        if self._hosting is None:
            return False
        try:
            return bool(await asyncio.to_thread(self._hosting))
        except Exception:  # noqa: BLE001 - not known to host: the own-ssh.exe rule stays
            return False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        if self._tcp_mode:
            why = _tcp_door_refusal(scope)
            if not why and self._client_verifier is not None and not await self._hosting_now():
                client = scope.get("client") or ("", 0)
                ok, detail = await asyncio.to_thread(self._client_verifier, int(client[1] or 0))
                why = "" if ok else f"the client is not an SSH channel of this installation ({detail})"
            if why:
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 4403})
                else:
                    await _peer_refusal("peer_route_forbidden", 403, why)(scope, receive, send)
                return
        await authenticate_peer_scope(
            scope,
            receive,
            send,
            app=self.app,
            root=self._drive_root,
            require_direct=self._tcp_mode,
            door_only=True,
            door=self._door,
        )


def create_peer_door_app(
    drive_root: Any,
    *,
    supervisor_ready_event: Any = None,
    repo_dir: Any = None,
    tcp_mode: bool = False,
    client_verifier: Any = None,
    door: str = "",
    hosting: Any = None,
) -> PeerDoorAuthGate:
    """Build the dedicated letters-door ASGI application for ``drive_root`` (``door``, ``hosting``: the gate's)."""
    root = pathlib.Path(drive_root)
    starlette_backport.enable()  # before its routes compile (Python 3.10's Starlette 1.6.0)
    starlette_app = Starlette(routes=peer_door_routes())
    starlette_app.state.drive_root = root
    if supervisor_ready_event is not None:
        starlette_app.state.supervisor_ready_event = supervisor_ready_event
    if repo_dir is not None:
        starlette_app.state.repo_dir = pathlib.Path(repo_dir)
    return PeerDoorAuthGate(starlette_app, drive_root=root, tcp_mode=tcp_mode, client_verifier=client_verifier,
                            door=door, hosting=hosting)


@contextlib.contextmanager
def bound_peer_door_socket(root: Any, *, main_port: int | None = None):
    """Verify the 0700 door directory, remove any stale own door socket, bind AF_UNIX, and yield ``(sock, door_dir, sock_path)``.

    On Windows: verify the owner-only ``state/peer``, bind ``127.0.0.1:0`` exclusively (never ``main_port``) and
    yield ``(sock, door_dir, "127.0.0.1:<port>")``."""
    if IS_WINDOWS:
        with _bound_windows_socket(root, main_port=main_port) as bound:
            yield bound
        return
    door_dir, owned = peer_channel._ensure_door_dir(root, create=True)
    try:
        with _bound_socket(door_dir) as bound:
            yield bound
    finally:
        if owned is not None:
            with contextlib.suppress(OSError):
                current = door_dir.lstat()
                if (current.st_dev, current.st_ino) == (owned.st_dev, owned.st_ino):
                    door_dir.rmdir()  # empty only; a peer's nonempty directory is untouched


@contextlib.contextmanager
def _bound_windows_socket(root: Any, *, main_port: int | None):
    from ouroboros.peer_link_store import PeerLinkError
    from ouroboros.platform_layer import windows_tcp_owner

    from ouroboros.peer_win_endpoint import sweep_dead_descriptors

    door_dir = peer_channel.ensure_door_dir(root, create=True)
    sweep_dead_descriptors(root)  # boot: a crashed server's descriptors name ssh.exe its Job already ended
    sock = windows_tcp_owner.bind_windows_exclusive_loopback(0)
    port = 0
    try:
        port = int(sock.getsockname()[1])
        if main_port is not None and port == int(main_port):
            raise PeerLinkError("peer_door_bind_failed", "the letters door must never share the main port", 503)
        with _DOOR_SOCKETS_LOCK:
            _DOOR_SOCKETS[port] = sock
        yield sock, door_dir, f"127.0.0.1:{port}"
    finally:
        with _DOOR_SOCKETS_LOCK:  # no handle is handed out of a socket being closed
            if _DOOR_SOCKETS.get(port) is sock:
                del _DOOR_SOCKETS[port]
            with contextlib.suppress(OSError):
                sock.close()


# The Windows door listeners this process holds, by port (see lend_door_listener).
_DOOR_SOCKETS: dict[int, socket.socket] = {}
_DOOR_SOCKETS_LOCK = threading.Lock()


class DoorListenerGone(OSError):
    """This process holds no letters door listener on that port (the door stopped or is restarting)."""


def lend_door_listener(port: int) -> Any:
    """A ``ListenerLoan`` of the door listener on ``port`` (Windows): the one ``ssh.exe`` whose ``-R`` delivers there
    inherits it at creation, so that address stays bound while that process lives, after this one too. The copy is
    taken under the lock that closes the listener, so it is never a copy of one being closed. Raises
    ``DoorListenerGone`` (retryable) or ``ListenerNotInheritable`` (the provider refuses; lasting); the caller then
    starts no ``ssh.exe``. The caller releases the loan once ``CreateProcess`` has returned."""
    from ouroboros.platform_layer import windows_tcp_owner

    with _DOOR_SOCKETS_LOCK:
        sock = _DOOR_SOCKETS.get(int(port))
        if sock is None or sock.fileno() == -1:
            raise DoorListenerGone(f"this process holds no letters door listener on port {port}")
        return windows_tcp_owner.lend_listener(sock)


@contextlib.contextmanager
def _bound_socket(door_dir: pathlib.Path, name: str = peer_channel.DOOR_SOCKET_NAME):
    from ouroboros.peer_link_store import PeerLinkError

    sock_path = door_dir / name
    uid = os.getuid()
    try:
        st = os.lstat(sock_path)
    except FileNotFoundError:
        st = None
    except OSError as exc:
        raise PeerLinkError("peer_door_socket_invalid", f"cannot inspect door socket: {exc}", 503) from exc
    if st is not None:
        if not stat.S_ISSOCK(st.st_mode):
            raise PeerLinkError("peer_door_socket_invalid", "door socket path exists and is not a Unix socket", 503)
        if st.st_uid != uid:
            raise PeerLinkError("peer_door_socket_invalid", "door socket is not owned by the current user", 503)
        try:
            sock_path.unlink()
        except OSError as exc:
            raise PeerLinkError("peer_door_socket_invalid", f"stale door socket could not be removed: {exc}", 503) from exc

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    bound_ino = None
    try:
        sock.bind(str(sock_path))
        os.chmod(sock_path, 0o600)
        sock.listen(64)
        bound_ino = os.lstat(sock_path).st_ino
        yield sock, door_dir, sock_path
    finally:
        with contextlib.suppress(OSError):
            sock.close()
        if bound_ino is not None:
            with contextlib.suppress(OSError):
                cur = os.lstat(sock_path)
                if stat.S_ISSOCK(cur.st_mode) and cur.st_ino == bound_ino:
                    sock_path.unlink(missing_ok=True)


async def serve_peer_door(
    root: pathlib.Path,
    boot: Any,
    *,
    supervisor_ready_event: Any = None,
    repo_dir: Any = None,
) -> None:
    """Start the dedicated letters door on the server's ASGI event loop; never blocks main server boot on refusal."""
    from ouroboros.peer_link_store import PeerLinkError
    from ouroboros.server_process import _embedded_uvicorn_server

    if not peer_channel.is_channel_supported():
        peer_channel.register_door_status(
            root,
            listening=False,
            error_code="peer_door_unsupported",
            error=peer_channel.DOOR_UNSUPPORTED,
        )
        log.info("Peer letters door skipped: unsupported platform")
        return

    try:
        door_socket, door_dir, sock_path = boot.peer_door_listener.enter_context(
            bound_peer_door_socket(root, main_port=main_server_port(root)))
    except (PeerLinkError, OSError) as exc:
        code = getattr(exc, "code", "") or "peer_door_bind_failed"
        peer_channel.register_door_status(root, listening=False, error_code=code, error=str(exc))
        log.warning("Peer letters door did not start (%s): %s", code, exc)
        return

    port = int(door_socket.getsockname()[1]) if IS_WINDOWS else 0
    serve_socket, verifier = door_socket, None
    if IS_WINDOWS:  # uvicorn closes the sockets it served on shutdown: hand it a duplicate, keep the original
        try:
            serve_socket = door_socket.dup()
        except OSError as exc:  # nothing serves the port and no ssh.exe knows it yet: a plain bind failure
            boot.peer_door_listener.close()
            peer_channel.register_door_status(root, listening=False, error_code="peer_door_bind_failed",
                                              error=f"the letters door socket could not be duplicated: {exc}")
            log.warning("Peer letters door did not start (peer_door_bind_failed): %s", exc)
            return
        boot.peer_door_listener.callback(serve_socket.close)
        from ouroboros.peer_win_ssh import door_client_verifier

        verifier = door_client_verifier(port)
    door_app = create_peer_door_app(root, supervisor_ready_event=supervisor_ready_event, repo_dir=repo_dir,
                                    tcp_mode=IS_WINDOWS, client_verifier=verifier)
    config = uvicorn.Config(door_app, log_level="warning", log_config=None, proxy_headers=False)
    boot.peer_door_server = _embedded_uvicorn_server(config)
    peer_channel.register_door_status(root, listening=True, door_dir=str(door_dir), socket_path=str(sock_path),
                                      port=port)

    def _on_done(_task: Any) -> None:
        peer_channel.unregister_door_status(root)
        if not IS_WINDOWS:
            boot.peer_door_listener.close()
        elif not getattr(boot, "peer_door_stopping", False):  # server shutdown settles SSH itself, once
            # An ssh.exe -R still alive could hand the peer's link key to the next listener on this port (a wildcard
            # bind another account may already hold): stop every owned SSH child first and keep the port bound if
            # any stop stays unconfirmed (until process exit).
            threading.Thread(target=_close_after_ssh_settled, args=(boot,), name="peer-door-ssh-settle",
                             daemon=True).start()

    boot.peer_door_task = asyncio.create_task(
        boot.peer_door_server.serve(sockets=[serve_socket]),
        name="peer-letters-door",
    )
    boot.peer_door_task.add_done_callback(_on_done)
    log.info("Peer letters door listening on %s", sock_path)


def main_server_port(root: Any) -> int | None:
    """The main server port this installation published, when readable (the door must never equal it)."""
    try:
        from ouroboros.config import resolve_port_file

        text = pathlib.Path(resolve_port_file(pathlib.Path(root), hosting_data_dir=pathlib.Path(root))).read_text(
            encoding="utf-8")
        return int(text.strip())
    except Exception:  # noqa: BLE001 - port 0 never yields the bound main port; this is a structural belt
        return None


def door_must_stay_bound(alive: Any) -> bool:
    """Whether the Windows door port stays bound after an SSH stop answered ``alive`` (``None``: it raised)."""
    return bool(IS_WINDOWS and alive != [])


# Windows door listeners whose SSH stop was unconfirmed. Held here, not by the server session that opened them:
# a dropped session would otherwise close the socket when its listener is collected, while ssh.exe may live.
_DOOR_HOLDS: list[Any] = []


def settle_door_listener(listener: Any, alive: Any) -> bool:
    """Close ``listener`` once an SSH stop is confirmed (``alive == []``), with every listener held earlier;
    otherwise hold it in this module until such a stop or process exit (our ``ssh.exe`` ends with this process
    through its kill-on-close Job). Returns whether it stays bound."""
    if door_must_stay_bound(alive):
        _DOOR_HOLDS.append(listener)
        return True
    while _DOOR_HOLDS:
        with contextlib.suppress(Exception):
            _DOOR_HOLDS.pop().close()
    listener.close()
    return False


def _close_after_ssh_settled(boot: Any) -> None:
    from ouroboros.peer_ssh_manager import stop_all_for_shutdown

    alive = None
    try:
        alive = stop_all_for_shutdown(3.0)
    except Exception:  # noqa: BLE001 - an unconfirmed stop holds the port
        log.warning("Peer letters door: SSH channel stop failed; keeping the door port bound", exc_info=True)
    if settle_door_listener(boot.peer_door_listener, alive):
        log.warning("Peer letters door: SSH processes %s are not confirmed stopped; keeping the door port bound", alive)


# ── the v3 TLS door ────────────────────────────────────────────────────────────────────────────────────────────────

DOOR_TLS_SOCKET_NAME = "door-tls.sock"
_TLS_DOORS: dict[str, Any] = {}  # canonical root -> its server's _TlsDoor (armed at boot, removed at stop)
_HOSTING: set[str] = set()  # roots whose owner switched hosting on, in memory while the server runs
_TLS_DOORS_LOCK = threading.Lock()
_RETRY_FIRST_SEC, _RETRY_MAX_SEC = 1.0, 60.0  # the pause before a needed TLS door is started again, doubling to the cap


def set_tls_hosting(root: Any, on: bool) -> None:
    """The owner's hosting switch for ``root`` (in memory: it ends with the server)."""
    key = peer_channel._canonical_root(root)
    with _TLS_DOORS_LOCK:
        (_HOSTING.add if on else _HOSTING.discard)(key)


def _v3_rows(root: Any, shapes: set, *, unreadable: bool | None = False) -> bool | None:
    """Whether ``root`` holds an unrevoked link of one of ``shapes`` or, for a receiver shape, a live unused v3
    invitation (which creates one). An unreadable registry holds none, or answers ``unreadable`` when asked to."""
    from ouroboros.peer_link_store import PeerLinkError, _live, read_registry
    from ouroboros.server_auth import peer_admission

    try:
        document = read_registry(root)
    except (PeerLinkError, OSError, ValueError):
        return unreadable
    if any(isinstance(row, dict) and not row.get("revoked_at") and peer_admission(row) in shapes
           for row in document["links"].values()):
        return True
    return (3, "channel", "receiver") in shapes and any(
        _live(row) and row.get("invite_version") == 3 and not row.get("used_at")
        for row in document["invites"].values())


def tls_hosting(root: Any) -> bool:
    """Whether ``root`` hosts: the owner's switch, an unrevoked receiver v3 link or a live v3 invitation. Only then
    does the Windows TLS door admit connections that arrive through ``sshd``, each request authenticating itself."""
    from ouroboros import win_hosting  # the switch persisted in state/win_hosting.json survives a restart

    with _TLS_DOORS_LOCK:
        if peer_channel._canonical_root(root) in _HOSTING:
            return True
    return win_hosting.hosting_enabled(root) or _v3_rows(root, {(3, "channel", "receiver")})


def tls_door_need(root: Any) -> bool | None:
    """Whether ``root`` needs its TLS door: it hosts, or an unrevoked v3 link of either role exists; ``None`` while the
    link registry cannot be read and nothing else says it hosts (unknown, never proof that no v3 link exists)."""
    return tls_hosting(root) or _v3_rows(root, {(3, "channel", "opener")}, unreadable=None)


def tls_door_wanted(root: Any, *, unreadable: bool = False) -> bool:
    """:func:`tls_door_need` with ``unreadable`` as the answer while the registry cannot be read."""
    need = tls_door_need(root)
    return unreadable if need is None else need


def _bind_tls_listener() -> socket.socket:
    """A listening exclusive ``127.0.0.1`` socket on a port the system picks (Windows)."""
    from ouroboros.platform_layer import windows_tcp_owner

    return windows_tcp_owner.bind_windows_exclusive_loopback(0)


@contextlib.contextmanager
def _held_tls_listener(root: Any, *, avoid: int):
    """The Windows TLS listener on a fresh port: never the main port, nor ``avoid`` (the previous start's port);
    lendable like the plain door's (``lend_door_listener``) and closed with this context."""
    from ouroboros.peer_link_store import PeerLinkError

    unwanted = {int(avoid or 0), int(main_server_port(root) or 0)} - {0}
    sock = _bind_tls_listener()
    if int(sock.getsockname()[1]) in unwanted:
        first = sock
        try:
            sock = _bind_tls_listener()  # while the first one still holds the unwanted port
        finally:
            first.close()
    port = int(sock.getsockname()[1])
    try:
        if port in unwanted:
            raise PeerLinkError("peer_door_bind_failed", "the TLS letters door found no fresh port", 503)
        with _DOOR_SOCKETS_LOCK:
            _DOOR_SOCKETS[port] = sock
        yield sock
    finally:
        with _DOOR_SOCKETS_LOCK:
            if _DOOR_SOCKETS.get(port) is sock:
                del _DOOR_SOCKETS[port]
            with contextlib.suppress(OSError):
                sock.close()


class _TlsDoor:
    """One installation's TLS letters door on its server's event loop: started from any thread when first needed,
    once at a time (``_start_lock``); the loop thread only ever takes the short ``_state_lock``. A start that failed and
    an end nobody asked for are followed by another start while the door is needed (``retry_later``)."""

    def __init__(self, root: Any, loop: asyncio.AbstractEventLoop, *, supervisor_ready_event: Any = None,
                 repo_dir: Any = None) -> None:
        self.root, self.key, self._loop = pathlib.Path(root), peer_channel._canonical_root(root), loop
        self._ready_event, self._repo_dir = supervisor_ready_event, repo_dir
        self._start_lock, self._state_lock = threading.Lock(), threading.Lock()
        self.server: Any = None
        self._future: Any = None
        self._listener: Any = None
        self._status: dict | None = None
        self._generation, self._last_port, self._stopped = 0, 0, False
        self._retry: Any = None  # the loop's handle of the next planned start
        self._pause, self._up_at = 0.0, 0.0

    def ensure_running(self) -> dict:
        from ouroboros.peer_link_store import PeerLinkError

        with self._start_lock:
            with self._state_lock:
                if self._stopped:
                    raise PeerLinkError("peer_door_not_running", "the TLS letters door is stopping", 503)
                future, generation = self._future, self._generation
                if self._status is not None and not future.done():
                    return dict(self._status)
            if future is not None:
                self._ended(generation)  # it ended and its callback has not run yet
            try:
                return self._start()
            except Exception as exc:
                self._failed(exc)
                raise

    def _failed(self, exc: Exception) -> None:
        """A start that failed: its code becomes the door's status, and the door is tried again later."""
        code = getattr(exc, "code", "") or "peer_door_bind_failed"
        with self._state_lock:
            if self._stopped:
                return
            peer_channel.register_tls_door_status(self.root, listening=False, error_code=code, error=str(exc))
        log.warning("Peer TLS letters door did not start (%s): %s", code, exc)
        self.retry_later()

    def retry_later(self) -> None:
        """Plan the next start on the server's loop, from any thread: after ``_RETRY_FIRST_SEC``, the pause doubling up
        to ``_RETRY_MAX_SEC`` (a door that then served that long starts over at the first pause). One plan at a time,
        none after ``stop``; when it is due, the door starts only while this installation needs it."""
        def plan() -> None:
            with self._state_lock:
                if self._stopped or self._retry is not None:
                    return
                self._pause = min(max(self._pause * 2, _RETRY_FIRST_SEC), _RETRY_MAX_SEC)
                self._retry = self._loop.call_later(self._pause, self._retry_due)

        with contextlib.suppress(RuntimeError):  # the loop is closed: its server is gone, and the door with it
            self._loop.call_soon_threadsafe(plan)

    def _retry_due(self) -> None:
        with self._state_lock:
            self._retry = None
            if self._stopped:
                return
        with contextlib.suppress(RuntimeError):
            self._loop.run_in_executor(None, self._retry_now)

    def _retry_now(self) -> None:
        """A planned start, while this installation needs the door. An unreadable link registry keeps a door that ran
        before being tried; for one that never ran (the registry was unreadable at boot) the need is read again at the
        next planned start instead. A Panic in progress starts nothing; ``stop`` ends the plans."""
        from ouroboros import peer_ssh

        started = False
        try:
            if self._stopped or peer_ssh._MODULE_PANIC_REQUESTED:
                return
            need = tls_door_need(self.root)
            if need is None and not self._generation:
                self.retry_later()  # it never ran and the registry is still unread: read it again later
                return
            if need is not False:
                self.ensure_running()  # a failure is published and planned again (``_failed``)
                started = True
        except Exception:  # noqa: BLE001 - planned again: one plan at a time, so never twice
            log.debug("Peer TLS letters door: a planned start did not run", exc_info=True)
            self.retry_later()
        if started and not self._stopped and _v3_rows(self.root, {(3, "channel", "opener")}):
            with contextlib.suppress(Exception):
                from ouroboros import peer_ssh_manager

                peer_ssh_manager.sync_all(self.root)

    def _start(self) -> dict:
        from ouroboros import peer_tls
        from ouroboros.peer_link_store import PeerLinkError
        from ouroboros.server_process import _embedded_uvicorn_server

        identity = peer_tls.ensure_identity(self.root)
        context = peer_tls.server_context(identity)
        listener = contextlib.ExitStack()
        try:
            if IS_WINDOWS:
                from ouroboros import peer_win_ssh

                sock = listener.enter_context(_held_tls_listener(self.root, avoid=self._last_port))
                port = int(sock.getsockname()[1])
                serve = sock.dup()  # uvicorn closes what it served; the listener stays with this door
                listener.callback(serve.close)
                where, door, verifier = {"door_port": port}, "win_tls", peer_win_ssh.door_client_verifier(port)
            else:
                door_dir = peer_channel.ensure_door_dir(self.root, create=True)
                serve, _dir, path = listener.enter_context(_bound_socket(door_dir, DOOR_TLS_SOCKET_NAME))
                where, door, verifier = {"socket_path": str(path)}, "uds_tls", None
            app = create_peer_door_app(self.root, supervisor_ready_event=self._ready_event, repo_dir=self._repo_dir,
                                       tcp_mode=IS_WINDOWS, client_verifier=verifier, door=door,
                                       hosting=lambda: tls_hosting(self.root))
            config = uvicorn.Config(app, log_level="warning", log_config=None, proxy_headers=False,
                                    ssl_context_factory=lambda _config, _default: context)
            server = _embedded_uvicorn_server(config)
        except PeerLinkError:
            listener.close()
            raise
        except Exception as exc:  # noqa: BLE001 - a typed refusal; nothing listens
            listener.close()
            raise PeerLinkError("peer_door_bind_failed", f"the TLS letters door could not start: {exc}", 503) from exc
        status = {"listening": True, "door_port": where.get("door_port", 0),
                  "socket_path": where.get("socket_path", ""), "door_cert_sha256": identity.cert_sha256,
                  "transport": door, "error_code": "", "error": ""}
        serving = server.serve(sockets=[serve])
        with self._state_lock:
            try:
                if self._stopped:
                    raise PeerLinkError("peer_door_not_running", "the TLS letters door is stopping", 503)
                future = asyncio.run_coroutine_threadsafe(serving, self._loop)
            except BaseException:
                serving.close()
                listener.close()
                raise
            self._generation += 1
            generation = self._generation
            self.server, self._future, self._listener, self._status = server, future, listener, status
            self._last_port, self._up_at = status["door_port"] or self._last_port, time.monotonic()
            peer_channel.register_tls_door_status(self.root, **status)  # it listens already (listen(64) at bind)
        future.add_done_callback(lambda _done, ended=generation: self._ended(ended))
        log.info("Peer TLS letters door listening on %s", where)
        return dict(status)

    def _ended(self, generation: int) -> None:
        """Its server ended: an unexpected end closes the listener here, before the status says so (a stop takes the
        listener to settle it), and the door is started again while it is needed (``retry_later``)."""
        with self._state_lock:
            if generation != self._generation or self._future is None:
                return
            listener = self._listener
            self.server = self._future = self._listener = self._status = None
            if listener is not None:
                with contextlib.suppress(Exception):
                    listener.close()
            peer_channel.unregister_tls_door_status(self.root)
            if time.monotonic() - self._up_at >= _RETRY_MAX_SEC:
                self._pause = 0.0  # it served for a while: the next pause is the first one again
        self.retry_later()

    def stop(self) -> tuple[Any, Any]:
        """Stop for good, with no start planned any more: the serve future to wait for and the listener to settle."""
        with self._state_lock:
            self._stopped = True
            retry, self._retry = self._retry, None
            if self.server is not None:
                self.server.should_exit = True
            listener, self._listener = self._listener, None
            future = self._future
        if retry is not None:
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(retry.cancel)
        return future, listener


async def arm_tls_door(root: Any, boot: Any, *, supervisor_ready_event: Any = None, repo_dir: Any = None) -> None:
    """Let ``root``'s TLS door start on this loop when first needed (``ensure_tls_door_running``), and start it now
    if this installation hosts or holds a v3 link. A refusal is logged and published, and the door tried again while
    it is needed; the server boots on."""
    if not peer_channel.is_channel_supported():
        return
    door = _TlsDoor(root, asyncio.get_running_loop(), supervisor_ready_event=supervisor_ready_event,
                    repo_dir=repo_dir)
    with _TLS_DOORS_LOCK:
        _TLS_DOORS[door.key] = door
    boot.peer_tls_door = door
    try:
        wanted = await asyncio.to_thread(tls_door_need, root)
    except Exception as exc:  # noqa: BLE001 - the main server and the plain door stay up
        door._failed(exc)
        return
    if wanted is None:  # the link registry could not be read: not proof of no v3 link, so it is read again later
        log.warning("Peer TLS letters door: the link registry is unreadable at boot; its need is read again later")
        door.retry_later()
    elif wanted:
        with contextlib.suppress(Exception):  # published and planned again by the door (``_TlsDoor._failed``)
            await asyncio.to_thread(door.ensure_running)


def ensure_tls_door_running(root: Any) -> dict:
    """The TLS door status of ``root`` (``door_port`` or ``socket_path``, ``door_cert_sha256``), started now if it
    is not running. Blocking; call it off the server's loop. ``peer_door_not_running`` where no server armed it."""
    from ouroboros.peer_link_store import PeerLinkError

    with _TLS_DOORS_LOCK:
        door = _TLS_DOORS.get(peer_channel._canonical_root(root))
    if door is None:
        raise PeerLinkError("peer_door_not_running", "the TLS letters door is not available on this installation", 503)
    return door.ensure_running()


async def stop_tls_door(boot: Any, alive: Any) -> None:
    """Stop ``boot``'s TLS door with the other embedded services; its listener is settled as the plain door's,
    with the same SSH stop answer ``alive`` (``settle_door_listener``)."""
    door = getattr(boot, "peer_tls_door", None)
    if door is None:
        return
    with _TLS_DOORS_LOCK:
        if _TLS_DOORS.get(door.key) is door:
            del _TLS_DOORS[door.key]
    future, listener = door.stop()
    if future is not None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(asyncio.wrap_future(future), timeout=5)
    if listener is not None:
        with contextlib.suppress(Exception):
            settle_door_listener(listener, alive)
    peer_channel.unregister_tls_door_status(door.root)
