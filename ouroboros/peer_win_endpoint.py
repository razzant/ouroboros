"""Windows opener channel endpoint: owner-only descriptor and pre-first-byte verified loopback transport.

On Windows the opener's ``ssh.exe`` listens on ``127.0.0.1:<port>`` (its ``-L`` forward to the
peer's ``door.sock``). The server holder publishes one owner-only descriptor per link,
``state/peer/l-<link16>.json`` = ``{version, link_id, generation, session, host, port, ssh_pid,
ssh_birth}``, so the worker, the server and the one-time introduction all address the same
verified end. Every request goes through an ``httpcore`` network backend that connects and,
before any HTTP byte leaves, proves through the kernel TCP table that the listener and the
accepted connection belong to exactly that ``ssh.exe`` (``platform_tcp_owner``). A failed proof
closes the socket and raises ``httpcore.ConnectError`` → ``httpx.ConnectError``: nothing was sent.

``generation`` is the rise's fresh 12-hex session; teardown removes the descriptor only when it
still names that generation, revocation removes it unconditionally, boot and each rise sweep the
provably dead or untrusted ones in a directory they verified.
"""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import pathlib
import re
from dataclasses import asdict, dataclass
from typing import Any

log = logging.getLogger(__name__)

DESCRIPTOR_VERSION = 1
_DESCRIPTOR_RE = re.compile(r"^l-([0-9a-f]{16})\.json$")
_SESSION_RE = re.compile(r"^[0-9a-f]{12}$")
_LOOPBACK = "127.0.0.1"


@dataclass(frozen=True)
class WindowsChannelEndpoint:
    """One live Windows opener channel end, as published by its holder."""

    link_id: str
    generation: str
    session: str
    port: int
    ssh_pid: int
    ssh_birth: str
    host: str = _LOOPBACK
    version: int = DESCRIPTOR_VERSION

    @property
    def name(self) -> str:  # the label the gateways print where a socket name used to be
        return f"{self.host}:{self.port}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def descriptor_dir(root: Any) -> pathlib.Path:
    """``<data_root>/state/peer`` (the Windows door state directory)."""
    return pathlib.Path(os.path.realpath(str(pathlib.Path(root)))) / "state" / "peer"


def verify_descriptor_dir(root: Any) -> pathlib.Path:
    """Create (if needed) and verify ``state/peer``: real directories, owned by this account, owner-only DACL. A
    verified violation is a ``PeerLinkError`` (it lasts until the owner repairs it); a check that could not finish
    stays the plain ``OSError``, for the next attempt to repeat."""
    from ouroboros.peer_link_store import PeerLinkError
    from ouroboros.platform_layer import windows_tcp_owner

    try:
        return windows_tcp_owner.ensure_windows_owner_only_dir(descriptor_dir(root))
    except windows_tcp_owner.PrivatePathViolation as exc:
        raise PeerLinkError("peer_door_dir_invalid", f"the peer state directory is not private: {exc}", 503) from exc


def ensure_descriptor_dir(root: Any) -> pathlib.Path:
    """:func:`verify_descriptor_dir` for callers that answer one refusal: an unfinished check is the same 503."""
    from ouroboros.peer_link_store import PeerLinkError

    try:
        return verify_descriptor_dir(root)
    except OSError as exc:
        raise PeerLinkError("peer_door_dir_invalid", f"the peer state directory could not be checked: {exc}",
                            503) from exc


def descriptor_path(root: Any, link_id: str) -> pathlib.Path:
    from ouroboros.peer_channel import link_tag

    return descriptor_dir(root) / f"l-{link_tag(link_id)}.json"


def _parse(raw: Any, link_id: str) -> WindowsChannelEndpoint | None:
    if not isinstance(raw, dict) or raw.get("version") != DESCRIPTOR_VERSION or raw.get("link_id") != link_id:
        return None
    port, pid = raw.get("port"), raw.get("ssh_pid")
    generation, session, birth = raw.get("generation"), raw.get("session"), raw.get("ssh_birth")
    if (type(port) is not int or not 0 < port < 65536 or type(pid) is not int or pid <= 0
            or not isinstance(birth, str) or not birth or raw.get("host") != _LOOPBACK
            or not isinstance(session, str) or not _SESSION_RE.fullmatch(session) or generation != session):
        return None
    return WindowsChannelEndpoint(link_id, generation, session, port, pid, birth)


def _read_private(path: pathlib.Path) -> Any:
    """The JSON of a regular descriptor file that only this account may open.

    The one trust check for reading and for the sweep. The file is opened once, without following a link or
    reparse point (``open_regular_file``), and its owner and DACL are checked on that handle before its bytes are
    read from it: a file another local account left in ``state/peer`` before its owner-only DACL, or one whose DACL
    lets another account in, is never read, even when it names a live process. Raises ``PrivatePathViolation`` for
    a verified untrusted file (``ELOOP`` from the open, too: a link or reparse point), ``ValueError`` for bytes read
    whole that are no JSON, and a plain ``OSError`` for a check or read that could not finish now."""
    from ouroboros.confined_files import open_regular_file
    from ouroboros.platform_layer import windows_tcp_owner

    try:
        handle, _observed = open_regular_file(path.parent, path.name)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise windows_tcp_owner.PrivatePathViolation(f"{path.name} is a link or reparse point") from exc
        raise
    with handle:
        windows_tcp_owner.verify_windows_private_handle(handle.fileno())
        try:
            return json.load(handle)
        except RecursionError as exc:
            raise ValueError(f"{path.name} nests too deeply") from exc


def _load(path: pathlib.Path) -> Any:
    """:func:`_read_private`, or ``None`` when it refuses for any reason: nothing is sent to it."""
    try:
        return _read_private(path)
    except (OSError, ValueError):
        return None


def read_descriptor(root: Any, link_id: str) -> WindowsChannelEndpoint | None:
    """The published endpoint of ``link_id``; ``None`` if absent, unreadable, foreign, open to another account,
    redirected or malformed."""
    return _parse(_load(descriptor_path(root, link_id)), link_id)


def _alive(endpoint: WindowsChannelEndpoint) -> bool:
    from ouroboros.platform_layer import process_start_time

    try:
        return process_start_time(endpoint.ssh_pid) == endpoint.ssh_birth
    except Exception:  # noqa: BLE001 - unreadable identity is not alive
        return False


def _gone(endpoint: WindowsChannelEndpoint) -> bool:
    """Its ``ssh.exe`` provably ended: its start time was read and differs (the PID was reused), or no such process
    exists (``pid_provably_gone``). An identity that could not be read proves nothing."""
    from ouroboros.platform_layer import pid_provably_gone, process_start_time

    try:
        birth = process_start_time(endpoint.ssh_pid)
        return birth != endpoint.ssh_birth if birth else pid_provably_gone(endpoint.ssh_pid)
    except Exception:  # noqa: BLE001 - an unreadable identity is no ground for removal
        return False


def live_endpoint(root: Any, link_id: str) -> WindowsChannelEndpoint | None:
    """The descriptor only while its ``ssh.exe`` (PID and birth) still runs; ``None`` means nothing to send to."""
    endpoint = read_descriptor(root, link_id)
    return endpoint if endpoint is not None and _alive(endpoint) else None


def write_descriptor(root: Any, endpoint: WindowsChannelEndpoint) -> pathlib.Path:
    """Atomically publish ``endpoint`` owner-only: its temporary's DACL is closed before the first byte. Raises
    ``PeerLinkError`` for a verified violation of the directory, ``OSError`` for a check or write not finished."""
    from ouroboros.utils import write_owner_only_bytes

    verify_descriptor_dir(root)
    target = descriptor_path(root, endpoint.link_id)
    write_owner_only_bytes(target, json.dumps(endpoint.to_dict(), sort_keys=True).encode("utf-8"))
    return target


def remove_descriptor(root: Any, link_id: str, *, generation: str | None = None) -> bool:
    """Remove ``link_id``'s descriptor; with ``generation`` only while it still names that rise."""
    path = descriptor_path(root, link_id)
    if generation is not None:
        current = read_descriptor(root, link_id)
        if current is None or current.generation != generation:
            return False
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    except OSError:
        log.debug("peer descriptor %s could not be removed", path, exc_info=True)
        return False
    return True


def _stale(entry: pathlib.Path) -> bool:
    """Whether a descriptor has a positive ground for removal: verified untrusted (a link or reparse point, another
    account's, open to one), read whole and malformed or of another version, or naming an ``ssh.exe`` that provably
    ended. A check that could not finish now (open, owner and DACL, read, process identity) is none."""
    from ouroboros.platform_layer import windows_tcp_owner

    try:
        raw = _read_private(entry)
    except (windows_tcp_owner.PrivatePathViolation, ValueError):
        return True
    except OSError:
        return False
    endpoint = _parse(raw, str(raw.get("link_id") or "")) if isinstance(raw, dict) else None
    return endpoint is None or _gone(endpoint)


def sweep_dead_descriptors(root: Any, *, link16: str | None = None) -> list[str]:
    """Remove descriptors (of one link tag, or all) with a positive ground (:func:`_stale`); return removed names.
    Nothing is removed unless this call verified ``state/peer`` itself: a check of it that could not finish, or a
    verified violation, leaves every entry for a later sweep."""
    from ouroboros.peer_link_store import PeerLinkError

    removed: list[str] = []
    try:
        entries = list(verify_descriptor_dir(root).iterdir())
    except (OSError, PeerLinkError):
        return removed
    for entry in entries:
        match = _DESCRIPTOR_RE.fullmatch(entry.name)
        if not match or (link16 is not None and match.group(1) != link16) or not _stale(entry):
            continue
        with contextlib.suppress(OSError):
            entry.unlink()
            removed.append(entry.name)
    return removed


def verify_endpoint_socket(endpoint: WindowsChannelEndpoint, sock: Any) -> None:
    """Prove a connected socket reaches ``endpoint``'s ``ssh.exe``; raise ``httpcore.ConnectError`` otherwise."""
    import httpcore

    from ouroboros.platform_layer import windows_tcp_owner

    try:
        local_host, local_port = sock.getsockname()[:2]
        peer_host, peer_port = sock.getpeername()[:2]
    except OSError as exc:
        raise httpcore.ConnectError(f"channel socket is not connected: {exc}") from exc
    if local_host != _LOOPBACK or (peer_host, peer_port) != (_LOOPBACK, endpoint.port):
        raise httpcore.ConnectError("channel connection is not loopback to the published port")
    ok, why = windows_tcp_owner.verify_windows_loopback_tcp_peer(
        local_port=int(local_port), remote_port=endpoint.port, expected_pid=endpoint.ssh_pid,
        expected_birth=endpoint.ssh_birth,
    )
    if not ok:
        raise httpcore.ConnectError(f"channel end not verified: {why}")


def _sync_backend(endpoint: WindowsChannelEndpoint) -> Any:
    import httpcore

    class VerifiedWindowsSyncBackend(httpcore.NetworkBackend):
        """Connects only to the published port and proves its owner before returning the stream."""

        def __init__(self) -> None:
            self._inner = httpcore.SyncBackend()

        def connect_tcp(self, host: str, port: int, timeout: float | None = None, local_address: str | None = None,
                        socket_options: Any = None) -> Any:
            stream = self._inner.connect_tcp(_LOOPBACK, endpoint.port, timeout=timeout)
            try:
                verify_endpoint_socket(endpoint, stream.get_extra_info("socket"))
            except BaseException:
                stream.close()
                raise
            return stream

        def connect_unix_socket(self, path: str, timeout: float | None = None, socket_options: Any = None) -> Any:
            raise httpcore.ConnectError("a Windows channel has no Unix socket")

        def sleep(self, seconds: float) -> None:
            self._inner.sleep(seconds)

    return VerifiedWindowsSyncBackend()


def _async_backend(endpoint: WindowsChannelEndpoint) -> Any:
    import anyio
    import httpcore

    class VerifiedWindowsAsyncBackend(httpcore.AsyncNetworkBackend):
        """Asynchronous twin of the verified backend; the table read runs off the event loop."""

        def __init__(self) -> None:
            self._inner = httpcore.AnyIOBackend()

        async def connect_tcp(self, host: str, port: int, timeout: float | None = None,
                              local_address: str | None = None, socket_options: Any = None) -> Any:
            stream = await self._inner.connect_tcp(_LOOPBACK, endpoint.port, timeout=timeout)
            try:
                await anyio.to_thread.run_sync(verify_endpoint_socket, endpoint, stream.get_extra_info("socket"))
            except BaseException:
                await stream.aclose()
                raise
            return stream

        async def connect_unix_socket(self, path: str, timeout: float | None = None, socket_options: Any = None) -> Any:
            raise httpcore.ConnectError("a Windows channel has no Unix socket")

        async def sleep(self, seconds: float) -> None:
            await self._inner.sleep(seconds)

    return VerifiedWindowsAsyncBackend()


def _swap_pool(transport: Any, pool_type: type, pool: Any) -> Any:
    """Install ``pool`` in place of httpx's private ``_pool`` and return the replaced one.

    httpx exposes no ``network_backend`` argument; if that private seam ever moves, refuse rather than
    leave requests on an unverified pool (``test_transports_replace_and_close_httpx_private_pool``)."""
    old = getattr(transport, "_pool", None)
    if type(old) is not pool_type:
        raise RuntimeError("httpx transport has no replaceable connection pool")
    transport._pool = pool
    return old


def sync_transport(endpoint: WindowsChannelEndpoint) -> Any:
    """``httpx.HTTPTransport`` whose one-shot pool connects only through the verified backend."""
    import httpcore
    import httpx

    transport = httpx.HTTPTransport(limits=httpx.Limits(max_keepalive_connections=0))
    _swap_pool(transport, httpcore.ConnectionPool,
               httpcore.ConnectionPool(max_keepalive_connections=0, network_backend=_sync_backend(endpoint))).close()
    return transport


async def async_transport(endpoint: WindowsChannelEndpoint) -> Any:
    """``httpx.AsyncHTTPTransport`` twin of :func:`sync_transport`."""
    import httpcore
    import httpx

    transport = httpx.AsyncHTTPTransport(limits=httpx.Limits(max_keepalive_connections=0))
    await _swap_pool(transport, httpcore.AsyncConnectionPool, httpcore.AsyncConnectionPool(
        max_keepalive_connections=0, network_backend=_async_backend(endpoint))).aclose()
    return transport
