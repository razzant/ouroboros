"""This side of a v3 link it opened: the host's letters door, the introduction to it, and each session's return port.

A v3 invitation names the host's TLS letters door: a port on the host's own ``127.0.0.1`` and the certificate the door
presents. This side's SSH session (``peer_ssh_tls``) forwards to that port and back to this installation's TLS door,
through a port the host's sshd chooses. Nothing is sent to the host before the named certificate answered. The
introduction carries this door's certificate and the chosen port; every later session proposes its own port, and the
host uses it only after its own pinned check through it (``peer_channel_tls.propose``).

The certificate is the host's identity for this link and is never replaced here. Its port changes whenever that
Ouroboros starts again: only another port of the same certificate is written (:func:`move_host_door`).
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping, NamedTuple

from ouroboros import peer_channel, peer_channel_tls, peer_tls
from ouroboros.peer_link_store import PeerLinkError, _valid_link_id, update_registry
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)
_NONE: Mapping[str, Any] = MappingProxyType({})  # the empty part of an Introduction: one that cannot be changed


@dataclass(frozen=True)
class HostDoor:
    """The host's TLS letters door. Two values are the same door when their certificate is the same: the port moves."""

    cert_sha256: str
    port: int = field(compare=False)


@dataclass(frozen=True)
class OpenedChannel:
    """What a v3 introduction needs of the SSH session it crosses: its number, the port sshd chose for ``-R``, the
    certificate of this installation's door behind that port and, when a command was run there, the host's shell."""

    session: str
    return_port: int
    door_cert_sha256: str
    remote_shell: str = ""


class Introduction(NamedTuple):
    """The v3 part of one acceptance (``peer_links.accept_invite``); empty for any other invitation."""

    session: str = ""
    end: peer_channel_tls.PinnedTarget | None = None  # where the introduction is sent
    certs: Mapping[str, str] = _NONE  # in the six digits: the inviter's first
    row: Mapping[str, Any] = _NONE
    body: Mapping[str, Any] = _NONE


def named_door(port: Any, cert_sha256: Any) -> HostDoor | None:
    """``HostDoor`` of a port from 1 to 65535 and a certificate digest, else ``None``."""
    if type(port) is not int or not 0 < port < 65536:
        return None
    if not isinstance(cert_sha256, str) or not peer_tls.CERT_SHA256.fullmatch(cert_sha256):
        return None
    return HostDoor(cert_sha256, port)


def host_door(row: Mapping[str, Any]) -> HostDoor | None:
    """The host door a v3 opener row names, ``None`` for any other row and for an incomplete one."""
    if row.get("invite_version") != 3:
        return None
    return named_door(row.get("remote_door_port"), row.get("peer_door_cert_sha256"))


def return_port(remote_end: str) -> int:
    """The port of a v3 session's ``-R`` listener (``127.0.0.1:<port>``); 0 for a v2 one, which is a socket path."""
    address, _, port = str(remote_end).rpartition(":")
    return int(port) if address == peer_tls.LOOPBACK and port.isascii() and port.isdecimal() else 0


def introduction(root: Any, link_id: str, payload: Mapping[str, Any], opened: OpenedChannel) -> Introduction:
    """The introduction to the host of the parsed v3 invitation ``payload`` over the running session ``opened``."""
    theirs, own = payload["door_cert_sha256"], opened.door_cert_sha256
    end = peer_channel_tls.sender_target(root, link_id, {
        "invite_version": 3, "transport": peer_channel.TRANSPORT_CHANNEL, "channel_role": peer_channel.ROLE_OPENER,
        "peer_door_cert_sha256": theirs})
    if end is None:
        raise PeerLinkError("channel_end_missing", "the SSH channel of this link is not running", 400)
    return Introduction(
        peer_channel.validate_session(opened.session), end, {"cert_a": theirs, "cert_b": own},
        {"invite_version": 3, "remote_door_port": payload["door_port"], "peer_door_cert_sha256": theirs,
         "own_door_cert_sha256": own, **({"remote_shell": opened.remote_shell} if opened.remote_shell else {})},
        {"door_cert_sha256": own, "return_port": opened.return_port})


def move_host_door(root: Any, link_id: str, door: HostDoor) -> bool:
    """Record the new port of this link's host door; ``False`` when the link is gone or names another certificate."""
    def write(document: dict) -> bool:
        row = document["links"].get(link_id)
        if not isinstance(row, dict) or row.get("revoked_at") or host_door(row) != door:
            return False
        row["remote_door_port"] = door.port
        return True

    return bool(update_registry(root, write))


def _begin_session(root: Any, link_id: str, session: str) -> dict[str, Any]:
    """This side's row with ``session`` in it: the host asks for it through the proposed port before it answers."""
    def write(document: dict) -> dict[str, Any]:
        row = document["links"].get(link_id)
        if not isinstance(row, dict) or row.get("revoked_at"):
            raise PeerLinkError("link_unknown", "no such active link", 401)
        held, new = (peer_channel._session_int(str(value or "")) for value in (row.get("channel_session"), session))
        if new < held:
            raise PeerLinkError("channel_session_stale", "session number must not be older than the active session",
                                409)
        if new > held:
            row.update(channel_session=session, channel_updated_at=utc_now_iso())
        return dict(row)

    return update_registry(root, write)


def _note_announced(root: Any, link_id: str) -> None:
    def write(document: dict) -> None:
        row = document["links"].get(link_id)
        if isinstance(row, dict) and not row.get("revoked_at"):
            row["channel_announce_seq"] = int(row.get("channel_announce_seq") or 0) + 1

    update_registry(root, write)


def propose_return(root: Any, link_id: str, session: str, port: int) -> dict[str, Any]:
    """Tell the host where this session's ``-R`` listens and return its acknowledgement, given only after the host
    verified that way back. Then this link's waiting letters are sent. A refusal raises ``PeerLinkError`` with the
    host's code and changes nothing there."""
    import httpx

    from ouroboros import peer_channel_queue

    link_id, session = _valid_link_id(link_id), peer_channel.validate_session(session)
    target = peer_channel._channel_target(root, link_id, _begin_session(root, link_id, session))
    try:
        status, raw = asyncio.run(peer_channel._bounded_channel_answer(
            target, {"session": session, "return_port": port}, check=False,
            deadline_sec=peer_channel._CHANNEL_ANSWER_OVERALL_DEADLINE_SEC))
    except (httpx.HTTPError, OSError) as exc:
        raise PeerLinkError("channel_unreachable", "the peer letters door did not answer over the channel: "
                                                   f"{type(exc).__name__}", 502) from exc
    try:
        answer = json.loads(raw)
    except (ValueError, RecursionError):
        answer = None
    answer = answer if isinstance(answer, dict) else {}
    if status != 200:
        raise _refusal(root, link_id, status, answer)
    if (not peer_channel._valid_channel_ack(answer, link_id, session, check=True)
            or answer.get("return_port") != port or answer.get("return_check") != "verified"):
        raise PeerLinkError("malformed_response", "the peer letters door returned an invalid channel announce "
                                                  "acknowledgement", 502)
    _note_announced(root, link_id)
    peer_channel_queue.trigger_link_flush(root, link_id)
    return {key: answer[key] for key in ("ok", "link_id", "session", "code_check", "return_port", "return_check")}


def _refusal(root: Any, link_id: str, status: int, answer: Mapping[str, Any]) -> PeerLinkError:
    """A refused proposal as ``peer_channel`` reads a refused announcement: only a code this side knows stays a code."""
    from ouroboros import peer_links
    from ouroboros.gateway.peer_contracts import REFUSAL_STATUS

    code = str(answer.get("refusal_code") or answer.get("error") or "channel_announce_refused")
    if status == 401 and code == "link_unknown":
        with contextlib.suppress(Exception):
            peer_links.mark_remote_unknown(root, link_id)
    known = code if code in REFUSAL_STATUS or code == "channel_announce_refused" else peer_channel.UNRECOGNIZED_REFUSAL
    return PeerLinkError(known, str(answer.get("detail") or known), status if 400 <= status < 500 else 502)


def gateway_ports_exposed_error(alias: str, detail: str = "", *, stopped: bool = True) -> PeerLinkError:
    """Owner-readable refusal when a host reports that the return port may be open beyond loopback. ``stopped``:
    whether that SSH process was confirmed ended; otherwise the refusal says it was asked to stop."""
    who = alias or "the other computer"
    ended = "SSH was stopped" if stopped else "SSH was asked to stop and has not yet confirmed that it ended"
    return PeerLinkError(
        "gateway_ports_exposed",
        f"The return port on {who} may be open to the network, so {ended}. "
        f"Set GatewayPorts no for the SSH server on {who}, then try again.",
        409,
        raw_detail=detail,
    )


def propose_first_return(root: Any, link_id: str, alias: str, opened: OpenedChannel, *,
                         on_exposed: Callable[[], bool]) -> None:
    """Let a v3 host check the way back while my human compares the codes. An exposed return port calls
    ``on_exposed`` to stop that SSH process at once (it answers whether the process is confirmed ended) and refuses
    the introduction; any other refusal stays until the holder proposes again once the code is confirmed."""
    from ouroboros.install_identity import acting_as

    try:
        with acting_as(root):
            propose_return(root, link_id, opened.session, opened.return_port)
    except PeerLinkError as exc:
        if exc.code == "gateway_ports_exposed":
            stopped = on_exposed() is True
            raise gateway_ports_exposed_error(alias, str(exc), stopped=stopped) from exc
        log.info("the host of link %s did not take its first return port: %s", link_id, exc.code)
    except Exception as exc:  # noqa: BLE001
        log.info("the host of link %s did not take its first return port: %s", link_id, type(exc).__name__)
