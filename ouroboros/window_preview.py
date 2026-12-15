"""Desktop-only pull from the task's existing Mac window server. Never an MCP call.

The socket name is a discovery hint, not a credential. Its first part lets the card
find the offer; the reader independently binds the live worker and enabled MCP row.
The producer admits only the gateway PID, not arbitrary same-user clients.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import re
import socket
import stat
import sys
import time
from pathlib import Path

from ouroboros.preview_ticket import authorized as authorized

_SERVER = "mac_window_session"
_ENV = "OUROBOROS_WINDOW_PREVIEW"
_SOCKET = re.compile(r"([a-f0-9]{20})\.([a-f0-9]{20})\.([a-f0-9]{32})")
_LIMIT = 5 * 1024 * 1024


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()[:20]


def directory(root, server_pid=None) -> Path:
    # Darwin sun_path has only 104 bytes. Same canonical root even for forked task drives.
    return Path("/tmp") / ("oup-" + _key(os.path.realpath(root), server_pid or os.getpid())[:14])


def _private(folder):
    info = folder.lstat()
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077


def _worker(pid, cfg):
    from ouroboros.mcp_task_session import session_identity

    return _key(pid, session_identity(cfg))


def _eligible(cfg):
    return (getattr(cfg, "skill", "") == "unix_computer_use" and cfg.id == _SERVER
            and cfg.enabled and cfg.transport == "stdio" and cfg.task_session and not cfg.skill_error
            and cfg.skill_revision and (not cfg.allowed_tools or "frame" in cfg.allowed_tools))


def launch_env(ctx, cfg):
    """Called only for the loop's own admitted task session, never discovery or Test."""
    from ouroboros.model_wait import current_model_wait
    from ouroboros.terminal_time import captured_task_attempt

    if sys.platform != "darwin" or not _eligible(cfg):
        return {}
    owner, parent = current_model_wait(), multiprocessing.parent_process()
    attempt = captured_task_attempt(owner.task)
    room = getattr(ctx, "current_chat_id", None)
    if (parent is None or not parent.pid or attempt is None or type(room) is not int or room <= 0
            or owner.task.get("_presence_turn") or owner.task.get("parent_task_id")):
        return {}
    folder = directory(owner.canonical_root, parent.pid)
    try:
        folder.mkdir(mode=0o700, exist_ok=True)
        if not _private(folder):
            return {}
    except OSError:
        return {}  # the existing capture still works without a viewer
    # Room membership can change in place. It is checked by the gateway and
    # bound to the desktop grant, not part of the immutable transport address.
    prefix = folder / (_key(owner.task_id, attempt) + "." + _worker(os.getpid(), cfg))
    return {_ENV: json.dumps({"prefix": str(prefix), "viewer_pid": parent.pid})}


def retire(env):
    """Drop a transport's socket after an unexpected exit without a release."""
    if _ENV not in env:
        return
    prefix = Path(json.loads(env[_ENV])["prefix"])
    try:
        if _private(prefix.parent):
            for entry in prefix.parent.glob(prefix.name + ".*"):
                if _SOCKET.fullmatch(entry.name) and stat.S_ISSOCK(entry.lstat().st_mode):
                    entry.unlink(missing_ok=True)
    except OSError:
        return  # a stale hint cannot satisfy the protocol


def _offers(root):
    if sys.platform != "darwin":
        return
    folder = directory(root)
    try:
        if _private(folder):
            with os.scandir(folder) as entries:
                for entry in entries:
                    match = _SOCKET.fullmatch(entry.name)
                    if match and stat.S_ISSOCK(entry.stat(follow_symlinks=False).st_mode):
                        yield match.groups()
    except OSError:
        return  # unavailable or removed between directory read and stat


def attach_offers(root, works):
    """Publish only a session identifier on confirmed current task cards, never pixels."""
    offers = {}
    for address, _, session in _offers(root):
        offers[address] = "" if address in offers else session
    if not offers:
        return
    for work in works:
        if not work["confirmed"] or work.get("place_turn") or not work["episode"]["live"]:
            continue
        task_id = work["episode"]["task_id"]
        state = work["members"]["states"][task_id]
        if state["activity"] not in ("working", "waiting") or state["transition"] != "none":
            continue
        session = offers.get(_key(task_id, state.get("task_attempt")))
        if session:
            state["window_preview"] = session


def offered(root, task_id, attempt, room, pid):
    """Current offer at this exact live execution and MCP binding, or no view."""
    from ouroboros.mcp_client import get_manager

    manager = get_manager()
    cfg = manager.server_config(_SERVER) if manager.is_enabled() else None
    if not _eligible(cfg):
        return ""
    # The manager's listing can lag a just-revoked skill. Recheck admission
    # independently of discovery, on both sides of a read outside the queue lock.
    from ouroboros.skill_mcp import bind_config

    fresh = bind_config(cfg, root)
    if not _eligible(fresh) or _worker(pid, fresh) != _worker(pid, cfg):
        return ""
    key, worker = _key(task_id, attempt), _worker(pid, cfg)
    matches = [session for addr, owner, session in _offers(root) if (addr, owner) == (key, worker)]
    return matches[0] if len(matches) == 1 else ""


def pull(root, task_id, attempt, room, pid, session, after):
    """One bounded request, ASCII JSON line then optional PNG. No buffering across pulls."""
    from ouroboros.mcp_client import get_manager

    cfg = get_manager().server_config(_SERVER)
    if not _eligible(cfg) or not re.fullmatch("[a-f0-9]{32}", session):
        raise ValueError("no window session")
    path = directory(root) / ".".join((_key(task_id, attempt), _worker(pid, cfg), session))
    data = bytearray()
    deadline = time.monotonic() + 1.1
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
        peer.settimeout(1.0)
        peer.connect(str(path))
        peer.sendall(after.to_bytes(8, "big"))
        while True:
            peer.settimeout(max(0, deadline - time.monotonic()))
            chunk = peer.recv(65536)
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > _LIMIT + 4096:
                raise ValueError("oversized window preview")
    line, sep, png = data.partition(b"\n")
    if not sep or len(line) >= 4096 or len(png) > _LIMIT:
        raise ValueError("invalid window preview size")
    facts = json.loads(line.decode("ascii"))
    if not isinstance(facts, dict) or facts.get("image") is not bool(png):
        raise ValueError("invalid window preview response")
    return facts, bytes(png) if png else None
