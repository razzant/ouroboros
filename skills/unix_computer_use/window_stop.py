"""The host's Stop check for the exact in-flight MCP call (no native or SDK imports)."""

from __future__ import annotations

import json
import os
import socket
import time
from collections.abc import Callable, Mapping

STOP_META_KEY = "ouroboros/stepStop"
_ADDRESS_ENV, _TOKEN_ENV = "OUROBOROS_MCP_STEP_STOP", "OUROBOROS_MCP_STEP_STOP_TOKEN"
_UNREADABLE = "stop_unreadable"
UNSUPPORTED = "stop_check_unsupported"  # this server was started without the host's Stop channel
_REFUSALS = frozenset({"cancelled", "task_cancelled", "operation_already_returned", _UNREADABLE})
REASONS = _REFUSALS | {UNSUPPORTED}  # every answer of a check other than "" (go on)
ERRORS = {
    "cancelled": "The task was stopped before this effect, so it was not made.",
    "task_cancelled": "The task was cancelled before this effect, so it was not made.",
    "operation_already_returned": "This call had already been answered, or its session was closing, when the "
                                  "effect was due, so it was not made.",
    _UNREADABLE: "The task's Stop state could not be read for this call, so this effect and the rest of the call "
                 "were not made. Observe the window before deciding anything; do not repeat what this call already "
                 "did.",
    UNSUPPORTED: "This server was started without the host's per-call Stop check (an Ouroboros older than this skill, "
                 "or a client other than Ouroboros), so it makes no effect: begin, frame, window_tree, release and "
                 "programs that only read work. Acting needs the Ouroboros this skill ships with.",
}
_WAIT_S = 0.25  # maximum local round trip; the action's own monotonic deadline may be sooner
_MAX_REPLY_BYTES = 512


def step_stop(meta: Mapping[str, object] | None) -> Callable[..., str]:
    """Return ``check(deadline=None)`` for one tools/call's RequestParams.Meta dict.

    Call at the last boundary before each independent effect, not during capture or polling.
    Missing, stale or unreadable authority never permits input. The first refusal holds for
    this call; a later ordinary action must re-read and may never replay this call's remainder.
    ``check.unavailable`` names, without any I/O, the refusal every effect of this call gets
    when the call carries no usable authority, and is "" when the host is asked at each effect.
    """
    address, token = os.environ.get(_ADDRESS_ENV, ""), os.environ.get(_TOKEN_ENV, "")
    if not address and not token:
        return refusing(UNSUPPORTED)
    host, _, port = address.partition(":")
    call = meta.get(STOP_META_KEY) if meta is not None else None
    if (host != "127.0.0.1" or not port.isascii() or not port.isdecimal() or len(port) > 5
            or not 0 < int(port) <= 65535 or not token or not isinstance(call, str) or not call):
        return refusing(_UNREADABLE)

    target = (host, int(port))
    request = json.dumps({"action": "step_stop", "token": token, "call": call}).encode("utf-8") + b"\n"
    refused = ""

    def check(*, deadline: float | None = None) -> str:
        nonlocal refused
        if not refused:
            until = time.monotonic() + _WAIT_S
            refused = _ask(target, request, min(until, deadline) if deadline is not None else until)
        return refused

    check.unavailable = ""
    return check


def refusing(reason: str) -> Callable[..., str]:
    """The check of a call without usable Stop authority: every effect is refused with ``reason``, without I/O."""
    def check(*, deadline: float | None = None) -> str:
        return reason

    check.unavailable = reason
    return check


def unavailable(check: Callable[..., str]) -> str:
    """The refusal ``check`` gives every effect whatever the host would say, or "" when it asks at each effect."""
    return getattr(check, "unavailable", "")


def _ask(address: tuple[str, int], request: bytes, deadline: float) -> str:
    def left() -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Stop check deadline passed")
        return remaining

    try:
        with socket.create_connection(address, timeout=left()) as conn:
            conn.settimeout(left())
            conn.sendall(request)
            data = bytearray()
            while b"\n" not in data and len(data) < _MAX_REPLY_BYTES:
                conn.settimeout(left())
                packet = conn.recv(_MAX_REPLY_BYTES - len(data))
                if not packet:
                    break
                data.extend(packet)
        left()
        line, sep, tail = data.partition(b"\n")
        if sep and not tail:
            reply = json.loads(line)
            if isinstance(reply, dict) and set(reply) == {"block"}:
                block = reply["block"]
                if isinstance(block, str) and (not block or block in _REFUSALS):
                    return block
    except (OSError, ValueError):
        pass
    return _UNREADABLE
