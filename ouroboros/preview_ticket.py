"""The desktop grants a brief view of one capture, not read access by local HTTP address.

Only the digest travels down the private launcher pipe. Its one reader appends a bounded
entry in memory; it never waits on a viewer. A server restart forgets all grants.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import time
from collections import deque

_grants: deque[tuple[float, bytes]] = deque(maxlen=64)


def _digest(ticket, task_id, attempt, room, session):
    binding = json.dumps([ticket, task_id, attempt, room, session], separators=(",", ":"))
    return hashlib.sha256(binding.encode()).hexdigest().encode("ascii")


def issue(shell, task_id, attempt, room, session) -> str:
    if not (isinstance(task_id, str) and 0 < len(task_id) <= 256 and type(attempt) is int
            and attempt >= 0 and type(room) is int and isinstance(session, str)
            and re.fullmatch("[a-f0-9]{32}", session)):
        return ""
    port, send = shell._private_pipe() if shell._private_pipe else (0, None)
    window = getattr(shell._background, "window", None)
    if not port or not send or window is None:
        return ""
    base = f"http://127.0.0.1:{port}"
    if window.get_current_url().split("#", 1)[0] not in (base, base + "/"):
        return ""
    ticket = secrets.token_hex(32)
    digest = _digest(ticket, task_id, attempt, room, session)
    return ticket if send(b"window_preview " + digest + b"\n") else ""


def receive(digest: bytes) -> None:
    if re.fullmatch(b"[a-f0-9]{64}", digest):
        _grants.append((time.monotonic() + 60, digest))


def authorized(ticket: str, task_id: str, attempt: int, room: int, session: str) -> bool:
    if not isinstance(ticket, str) or not re.fullmatch("[a-f0-9]{64}", ticket):
        return False
    digest = _digest(ticket, task_id, attempt, room, session)
    now = time.monotonic()
    return any(end > now and expected == digest for end, expected in _grants.copy())
