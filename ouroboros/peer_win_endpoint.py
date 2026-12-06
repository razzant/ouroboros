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
still names that generation, revocation removes it unconditionally, boot sweeps dead ones.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import re
import tempfile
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


def ensure_descriptor_dir(root: Any) -> pathlib.Path:
    """Create (if needed) and verify ``state/peer``: real directories, owned by this account, owner-only DACL."""
    from ouroboros.peer_links import PeerLinkError
    from ouroboros.platform_layer import windows_tcp_owner

    try:
        return windows_tcp_owner.ensure_windows_owner_only_dir(descriptor_dir(root))
    except OSError as exc:
        raise PeerLinkError("peer_door_dir_invalid", f"the peer state directory is not private: {exc}", 503) from exc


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


def read_descriptor(root: Any, link_id: str) -> WindowsChannelEndpoint | None:
    """The published endpoint of ``link_id``, or ``None`` when absent, unreadable, a reparse point or malformed."""
    path = descriptor_path(root, link_id)
    try:
        st = os.lstat(path)
        if getattr(st, "st_file_attributes", 0) & 0x400 or not os.path.isfile(path) or os.path.islink(path):
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return _parse(raw, link_id)


def _alive(endpoint: WindowsChannelEndpoint) -> bool:
    from ouroboros.platform_layer import process_start_time

    try:
        return process_start_time(endpoint.ssh_pid) == endpoint.ssh_birth
    except Exception:  # noqa: BLE001 - unreadable identity is not alive
        return False


def live_endpoint(root: Any, link_id: str) -> WindowsChannelEndpoint | None:
    """The descriptor only while its ``ssh.exe`` (PID and birth) still runs; ``None`` means nothing to send to."""
    endpoint = read_descriptor(root, link_id)
    return endpoint if endpoint is not None and _alive(endpoint) else None


def write_descriptor(root: Any, endpoint: WindowsChannelEndpoint) -> pathlib.Path:
    """Atomically publish ``endpoint`` owner-only (DACL applied before the rename makes it visible)."""
    from ouroboros.platform_layer import restrict_to_owner

    directory = ensure_descriptor_dir(root)
    target = descriptor_path(root, endpoint.link_id)
    fd, tmp = tempfile.mkstemp(prefix=".l-", suffix=".tmp", dir=str(directory))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(endpoint.to_dict(), handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        restrict_to_owner(tmp)
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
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


def sweep_dead_descriptors(root: Any, *, link16: str | None = None) -> list[str]:
    """Remove descriptors (of one link tag, or all) whose ``ssh.exe`` no longer runs; return removed names."""
    removed: list[str] = []
    try:
        entries = list(descriptor_dir(root).iterdir())
    except OSError:
        return removed
    for entry in entries:
        match = _DESCRIPTOR_RE.fullmatch(entry.name)
        if not match or (link16 is not None and match.group(1) != link16):
            continue
        try:
            raw = json.loads(entry.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            raw = None
        endpoint = _parse(raw, str(raw.get("link_id") or "")) if isinstance(raw, dict) else None
        if endpoint is None or not _alive(endpoint):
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


def sync_transport(endpoint: WindowsChannelEndpoint) -> Any:
    """``httpx.HTTPTransport`` whose one-shot pool connects only through the verified backend."""
    import httpcore
    import httpx

    transport = httpx.HTTPTransport(limits=httpx.Limits(max_keepalive_connections=0))
    transport._pool.close()  # httpx exposes no network_backend argument; its pool is the documented seam below
    transport._pool = httpcore.ConnectionPool(max_keepalive_connections=0, network_backend=_sync_backend(endpoint))
    return transport


def async_transport(endpoint: WindowsChannelEndpoint) -> Any:
    """``httpx.AsyncHTTPTransport`` twin of :func:`sync_transport`."""
    import httpcore
    import httpx

    transport = httpx.AsyncHTTPTransport(limits=httpx.Limits(max_keepalive_connections=0))
    transport._pool = httpcore.AsyncConnectionPool(max_keepalive_connections=0,
                                                   network_backend=_async_backend(endpoint))
    return transport
