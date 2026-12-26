"""The desktop grants a brief view of one capture, not read access by local HTTP address.

Only the digest travels down the private launcher pipe. Its one reader appends a bounded
entry in memory; it never waits on a viewer. A server restart forgets all grants.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
from collections import deque

from ouroboros.launcher_readiness import DESKTOP_HOST

_grants: deque[tuple[float, bytes]] = deque(maxlen=64)


def _digest(ticket, task_id, attempt, room, session):
    binding = json.dumps([ticket, task_id, attempt, room, session], separators=(",", ":"))
    return hashlib.sha256(binding.encode()).hexdigest().encode("ascii")


def issue(shell, task_id, attempt, room, session) -> str:
    if not (isinstance(task_id, str) and 0 < len(task_id) <= 256 and type(attempt) is int
            and 0 <= attempt < 2**63 and type(room) is int and 0 < room < 2**63 and isinstance(session, str)
            and re.fullmatch("[a-f0-9]{32}", session)):
        return ""
    # Use the existing owner's window even in native full screen; a renderer in
    # handoff can have no URL yet. No activation, bridge upgrade, or HTTP mint.
    try:
        port, send = shell._private_pipe() if shell._private_pipe else (0, None)
        window = getattr(shell._background, "window", None)
        if type(port) is not int or not 0 < port < 65536 or not callable(send) or window is None:
            return ""
        url, base = window.get_current_url(), f"http://{DESKTOP_HOST}:{port}"
    except Exception:  # The platform WebView may already be gone; no ticket can be bound.
        return ""
    if not isinstance(url, str) or url.split("#", 1)[0] not in (base, base + "/"):
        return ""
    try:
        ticket = secrets.token_hex(32)
        digest = _digest(ticket, task_id, attempt, room, session)
        return ticket if send(b"window_preview " + digest + b"\n") else ""
    except (RuntimeError, ValueError, OSError):
        return ""


def receive(digest: bytes) -> None:
    if re.fullmatch(b"[a-f0-9]{64}", digest):
        _grants.append((time.monotonic() + 60, digest))


def authorized(ticket: str, task_id: str, attempt: int, room: int, session: str) -> bool:
    if not isinstance(ticket, str) or not re.fullmatch("[a-f0-9]{64}", ticket):
        return False
    digest = _digest(ticket, task_id, attempt, room, session)
    now = time.monotonic()
    return any(end > now and hmac.compare_digest(expected, digest) for end, expected in _grants.copy())
