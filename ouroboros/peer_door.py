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
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from ouroboros import peer_channel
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
    """Peer-only ASGI gate for the dedicated letters door: never has an owner branch."""

    def __init__(self, app: ASGIApp, *, drive_root: pathlib.Path, tcp_mode: bool = False,
                 client_verifier: Any = None) -> None:
        self.app = app
        self._drive_root = pathlib.Path(drive_root)
        self._tcp_mode = bool(tcp_mode)
        self._client_verifier = client_verifier  # Windows: (client_port) -> (ok, why), blocking

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        if self._tcp_mode:
            why = _tcp_door_refusal(scope)
            if not why and self._client_verifier is not None:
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
        )


def create_peer_door_app(
    drive_root: Any,
    *,
    supervisor_ready_event: Any = None,
    repo_dir: Any = None,
    tcp_mode: bool = False,
    client_verifier: Any = None,
) -> PeerDoorAuthGate:
    """Build the dedicated letters-door ASGI application for ``drive_root``."""
    root = pathlib.Path(drive_root)
    starlette_app = Starlette(routes=peer_door_routes())
    starlette_app.state.drive_root = root
    if supervisor_ready_event is not None:
        starlette_app.state.supervisor_ready_event = supervisor_ready_event
    if repo_dir is not None:
        starlette_app.state.repo_dir = pathlib.Path(repo_dir)
    return PeerDoorAuthGate(starlette_app, drive_root=root, tcp_mode=tcp_mode, client_verifier=client_verifier)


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
def _bound_socket(door_dir: pathlib.Path):
    from ouroboros.peer_link_store import PeerLinkError

    sock_path = door_dir / peer_channel.DOOR_SOCKET_NAME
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
