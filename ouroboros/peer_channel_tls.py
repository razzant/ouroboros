"""Pinned TLS 1.3 on every v3 channel exchange, and a host's propose → verify → promote of its opener's return port.

A v3 link (``invite_version`` 3) speaks only TLS 1.3 to the door certificate its row pins (``peer_door_cert_sha256``),
dialled by ``peer_tls`` at the literal ``127.0.0.1`` or at a Unix socket: the opener through its own ``-L`` end
(``l-<link16>.sock`` on POSIX, its owner-verified ``ssh.exe`` listener on Windows), the host only through
``127.0.0.1:<channel_return_port>``, the opener's ``-R`` forward, once that port was promoted here.
:func:`sender_target` is the one reader of either end; a v1/v2 link has none and keeps plain HTTP, and a row that names
a door certificate without the v3 shape is sent nothing.

A proposal ``{session, return_port}`` reaches the host over the opener's ``-L`` end. Nothing is written to the registry
before its last step: the shape; the link's session ordering (an older session, or the promoted session with another
port, is ``channel_session_stale``); the listener tables of that port (``platform_tcp_owner.port_is_loopback_only``,
else ``gateway_ports_exposed`` and nothing is dialled); a pinned ``{check: session}`` with the return-check header
through that port, acknowledged by the opener (else ``channel_return_unverified``). Promotion reads the row again under
the registry lock (the link, both install ids, the pin, the v3 shape and the ordering) and writes ``channel_session``,
``channel_return_port`` and ``channel_return_verified_at`` together; only then does the link's queue wake. A refusal
from the ordering, the tables, the check or the locked re-read names ``return_check`` (``mismatch``, ``unavailable``
or ``unreadable``); no refusal changes the stored end.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping

from ouroboros import peer_tls
from ouroboros.peer_link_store import PeerLinkError

V3_RECEIVER = (3, "channel", "receiver")
V3_OPENER = (3, "channel", "opener")
TLS_BASE_URL = peer_tls.TLS_BASE_URL
NOT_V3 = object()  # what link_target answers for a v1/v2 link
_UNREADABLE = object()


@dataclass(frozen=True)
class PinnedTarget:
    """A v3 channel end and the door certificate it must present; ``windows`` is a Windows opener's
    ``peer_win_endpoint.WindowsChannelEndpoint``, whose ``ssh.exe`` is proven on every connection before TLS."""

    endpoint: peer_tls.DoorEndpoint
    pin: str
    windows: Any = None


class ReturnUnproven(PeerLinkError):
    """A refusal that left this link's return port as it was; ``return_check`` names what was found."""

    def __init__(self, code: str, message: str, return_check: str, status: int = 409) -> None:
        super().__init__(code, message, status)
        self.return_check = return_check


def wants_tls(row: Mapping[str, Any]) -> bool:
    """Whether a link row is v3 or names a door certificate: such a row is never sent to over plain HTTP."""
    return (row.get("invite_version") == 3 or bool(row.get("peer_door_cert_sha256"))
            or bool(row.get("own_door_cert_sha256")))


def door_listening(root: Any, row: Mapping[str, Any] | None = None) -> bool:
    """Whether this server's letters door that ``row`` uses is listening: the TLS door for a v3 link, the plain door
    otherwise; without ``row``, either. Only the server's own status counts, never a socket file found on disk."""
    from ouroboros import peer_channel

    if not peer_channel.is_channel_supported():
        return False
    door = peer_channel.door_status(root)
    doors = (door, door["tls"]) if row is None else (door["tls"] if wants_tls(row) else door,)
    return any(bool(one.get("listening")) for one in doors)


def require_door(root: Any, *, link_id: str = "", tls: bool = False) -> None:
    """Refuse unless the letters door a channel uses runs here: the TLS door (started now when it is not) for v3,
    named by ``tls`` or by ``link_id``'s row; otherwise, and while the registry cannot be read, the plain door."""
    from ouroboros import peer_channel

    row = _registry_row(root, link_id) if link_id else None
    if tls or (isinstance(row, Mapping) and wants_tls(row)):
        from ouroboros.peer_door import ensure_tls_door_running

        ensure_tls_door_running(root)
    else:
        peer_channel.require_local_door_running(root)


def _registry_row(root: Any, link_id: str) -> Any:
    """The link's registry row, ``None`` when it has none, :data:`_UNREADABLE` when the registry cannot be read."""
    from ouroboros import peer_link_store

    try:
        row = peer_link_store.read_registry(root)["links"].get(link_id)
    except Exception:  # noqa: BLE001 - an unreadable registry names no end
        return _UNREADABLE
    return row if isinstance(row, dict) else None


def _pin_of(row: Mapping[str, Any]) -> str:
    pin = row.get("peer_door_cert_sha256")
    return pin if isinstance(pin, str) and peer_tls.CERT_SHA256.fullmatch(pin) else ""


def _shape_of(row: Mapping[str, Any]) -> Any:
    from ouroboros.server_auth import peer_admission

    return peer_admission(row)


def _installs(row: Mapping[str, Any]) -> tuple[Any, Any]:
    return row.get("peer_install_id"), row.get("own_install_id")


def sender_target(root: Any, link_id: str, row: Mapping[str, Any] | None = None) -> PinnedTarget | None:
    """The one end a v3 link is sent to, else ``None`` (nothing is sent): the host's promoted
    ``127.0.0.1:<channel_return_port>``, or the opener's present ``-L`` end; pinned to ``peer_door_cert_sha256``."""
    from ouroboros import peer_channel

    row = _registry_row(root, link_id) if row is None else row
    if not isinstance(row, Mapping) or row.get("revoked_at") or not wants_tls(row):
        return None
    shape, pin = _shape_of(row), _pin_of(row)
    if not pin or shape not in (V3_RECEIVER, V3_OPENER):
        return None
    if shape == V3_RECEIVER:
        port = row.get("channel_return_port")
        if (type(port) is not int or not 0 < port < 65536 or not row.get("channel_return_verified_at")
                or not peer_channel.SESSION_RE.fullmatch(str(row.get("channel_session") or ""))):
            return None
        return PinnedTarget(peer_tls.DoorEndpoint(port=port), pin)
    if peer_channel.IS_WINDOWS:
        from ouroboros import peer_win_endpoint

        endpoint = peer_win_endpoint.live_endpoint(root, link_id)
        return None if endpoint is None else PinnedTarget(peer_tls.DoorEndpoint(port=endpoint.port), pin, endpoint)
    try:
        sock = peer_channel.verify_channel_socket(root, peer_channel.opener_socket_path(root, link_id))
    except PeerLinkError:
        return None
    return PinnedTarget(peer_tls.DoorEndpoint(path=str(sock)), pin)


def link_target(link: Any) -> Any:
    """For an ``OutgoingLink``: :data:`NOT_V3` when its row is not a v3 one, ``None`` while the registry cannot be read
    (nothing is sent until it is known whether the link is v3), else its :func:`sender_target`."""
    row = _registry_row(link.drive_root, link.link_id)
    if row is _UNREADABLE:
        return None
    if row is None or not wants_tls(row):
        return NOT_V3
    return sender_target(link.drive_root, link.link_id, row)


def target_valid(link: Any) -> tuple[bool, str, str] | None:
    """``peer_channel.link_target_valid`` for a v3 link, ``None`` for any other: its shape and pin, and a POSIX
    opener's ``-L`` socket as far as it exists. An end not present now is ``channel_unavailable`` at send time; a
    registry that cannot be read now is ``peer_links_unreadable``, retried like :func:`link_target`'s ``None``."""
    from ouroboros import peer_channel

    row = _registry_row(link.drive_root, link.link_id)
    if row is _UNREADABLE:
        return False, "peer_links_unreadable", "the link registry cannot be read now; nothing was sent"
    if not isinstance(row, Mapping) or not wants_tls(row):
        return None
    shape = _shape_of(row)
    if shape not in (V3_RECEIVER, V3_OPENER) or not _pin_of(row):
        return False, "peer_channel_refused", "this link's v3 channel record is incomplete; nothing was sent"
    if shape == V3_OPENER and not peer_channel.IS_WINDOWS:
        try:
            peer_channel.verify_channel_socket(link.drive_root, peer_channel.opener_socket_path(
                link.drive_root, link.link_id), require_exists=False)
        except PeerLinkError as exc:
            return False, exc.code, f"{exc}; nothing was sent"
    return True, "", ""


def _windows_inner(target: PinnedTarget, *, asynchronous: bool) -> Any:
    if target.windows is None:
        return None
    from ouroboros import peer_win_endpoint

    return (peer_win_endpoint._async_backend if asynchronous else peer_win_endpoint._sync_backend)(target.windows)


def sync_transport(target: PinnedTarget) -> Any:
    """A one-shot pinned TLS 1.3 transport to ``target`` (``peer_tls.sync_transport``); its requests name ``https``."""
    return peer_tls.sync_transport(target.endpoint, target.pin, inner=_windows_inner(target, asynchronous=False))


async def async_transport(target: PinnedTarget) -> Any:
    """Asynchronous twin of :func:`sync_transport`."""
    return await peer_tls.async_transport(target.endpoint, target.pin, inner=_windows_inner(target, asynchronous=True))


# ── the host's propose → verify → promote ─────────────────────────────────────────────────────────────────────────


def is_proposal(caller: Mapping[str, Any], body: Any) -> bool:
    """Whether a channel call is a v3 opener's proposal at its host: any object but ``{check}`` on a link this
    installation hosts as v3."""
    return caller.get("admission") == V3_RECEIVER and isinstance(body, dict) and set(body) != {"check"}


@dataclass(frozen=True)
class _Staged:
    session: str
    port: int
    pin: str
    installs: tuple[Any, Any]
    check: tuple[PinnedTarget, dict[str, str]]


def _shape(body: Mapping[str, Any]) -> tuple[str, int]:
    from ouroboros import peer_channel

    if "session" not in body or set(body) - {"session", "return_port"}:
        raise PeerLinkError("unexpected_fields", "a v3 channel proposal takes exactly {session, return_port}")
    session, port = peer_channel.validate_session(body["session"]), body.get("return_port")
    if type(port) is not int or not 0 < port < 65536:
        raise PeerLinkError("invalid_request", "return_port must be an integer from 1 to 65535")
    return session, port


def _stale(session: str, port: int, row: Mapping[str, Any]) -> bool:
    """The link's session ordering (``peer_channel.set_channel_session``): an older session is stale, and so is the
    promoted session with another port; a port never moves within one session."""
    from ouroboros.peer_channel import _session_int

    current, proposed = _session_int(str(row.get("channel_session") or "")), _session_int(session)
    return (current >= 0 and proposed < current) or (proposed == current and port != row.get("channel_return_port"))


def _stage(root: Any, link_id: str, body: Mapping[str, Any]) -> _Staged:
    """Every check before the dial, in order; the proposal lives only in the returned value."""
    from ouroboros import peer_channel, platform_tcp_owner

    session, port = _shape(body)
    row = peer_channel._active_channel_row(root, link_id)
    pin = _pin_of(row)
    if _shape_of(row) != V3_RECEIVER or not pin:
        raise PeerLinkError("peer_channel_refused", "this installation does not host this link as a v3 channel")
    if _stale(session, port, row):
        raise ReturnUnproven("channel_session_stale", "the proposal is older than the promoted session or moves the "
                                                      "port of that session", "mismatch")
    if not platform_tcp_owner.port_is_loopback_only(port):
        raise ReturnUnproven("gateway_ports_exposed", f"port {port} is not proven to listen on loopback only; nothing "
                                                      "was dialled", "mismatch")
    headers = {**peer_channel._channel_headers(root, link_id, row), peer_channel.RETURN_CHECK_HEADER: "1"}
    return _Staged(session, port, pin, _installs(row), (PinnedTarget(peer_tls.DoorEndpoint(port=port), pin), headers))


def _promote(root: Any, link_id: str, staged: _Staged) -> dict[str, Any]:
    """Write the verified end under the registry lock after reading the row again; then wake the link's queue."""
    from ouroboros import peer_channel_queue, peer_link_store, peer_links
    from ouroboros.utils import utc_now_iso

    def apply(document: dict) -> dict[str, Any]:
        live = document["links"].get(link_id)
        if not isinstance(live, dict) or live.get("revoked_at"):
            raise ReturnUnproven("link_unknown", "the link was revoked while its return port was checked", "mismatch",
                                 401)
        if _installs(live) != staged.installs:
            raise ReturnUnproven("install_mismatch", "an install id of the link changed while its return port was "
                                                     "checked", "mismatch", 403)
        if _shape_of(live) != V3_RECEIVER or _pin_of(live) != staged.pin or _stale(staged.session, staged.port, live):
            raise ReturnUnproven("channel_session_stale", "the link changed, or a newer session was promoted, while "
                                                          "this return port was checked", "mismatch")
        changed = (live.get("channel_session"), live.get("channel_return_port")) != (staged.session, staged.port)
        now = utc_now_iso()
        live.update(channel_session=staged.session, channel_return_port=staged.port, channel_return_verified_at=now)
        if changed:
            live["channel_updated_at"] = now
        live["channel_announce_seq"] = int(live.get("channel_announce_seq") or 0) + 1
        return {"ok": True, "link_id": link_id, "session": staged.session, "changed": changed,
                "code_check": peer_links._code_check(live), "return_port": staged.port, "return_check": "verified"}

    result = peer_link_store.update_registry(root, apply)
    peer_channel_queue.trigger_link_flush(root, link_id)
    return result


async def propose(root: Any, link_id: str, body: Mapping[str, Any], *,
                  run_sync: Callable[..., Awaitable[Any]]) -> dict[str, Any]:
    """Check, verify and promote one proposal (module docstring); ``run_sync`` runs a blocking step to completion."""
    from ouroboros import peer_channel

    staged = await run_sync(_stage, root, link_id, body)
    verdict = await peer_channel.observe_channel_return(staged.check, link_id, staged.session)
    if verdict != "verified":
        found = "mismatch" if verdict == "unreported" else verdict
        raise ReturnUnproven("channel_return_unverified",
                             f"the return port did not acknowledge this link's check ({verdict})", found)
    return await run_sync(_promote, root, link_id, staged)
