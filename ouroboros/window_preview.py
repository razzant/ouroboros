"""Carries pictures and commands of the Window panel between the gateway and a window server through a private socket.

Desktop App Cast reads the task's existing window producer, outside MCP.

Socket names are discovery hints, not credentials. The gateway first binds the
owner's request to a current room, physical worker and attempt; this module
then binds the socket to the still-admitted skill configuration. The producer
accepts the gateway PID rather than arbitrary local clients.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import re
import secrets
import socket
import stat
import sys
import time
from pathlib import Path
from typing import NamedTuple

from ouroboros.preview_ticket import authorized as authorized

PREVIEW_ENV = "OUROBOROS_WINDOW_PREVIEW"
HOLDS_ENV = "OUROBOROS_WINDOW_HOLDS"
_SESSION = re.compile(r"[0-9a-f]{32}")
_SOCKET = re.compile(r"([0-9a-f]{20})\.([0-9a-f]{20})\.([0-9a-f]{32})")
_MAX_FACTS = 8192
_MAX_PNG = 5 * 1024 * 1024
_HOLD_GENERATION_LIMIT = 2**53
_REQUEST_FIELDS = {
    "guide": {"op", "seq"}, "locate": {"op", "seq", "x", "y"},
    "take": {"op"}, "verify": {"op", "hold_generation"}, "give": {"op", "hold_generation"},
    "clear": {"op"},
}


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()[:20]


def directory(root, server_pid=None) -> Path:
    # Darwin sun_path has only 104 bytes. Same canonical root even for forked task drives.
    return Path("/tmp") / ("oup-" + _key(os.path.realpath(root), server_pid or os.getpid())[:14])


def _private(folder):
    info = folder.lstat()
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077


def _socket_file(path):
    try:
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return stat.S_ISSOCK(info.st_mode) and info.st_uid == os.geteuid()


def _worker(pid, cfg):
    from ouroboros.mcp_task_session import session_identity

    return _key(pid, session_identity(cfg))


def _eligible(cfg):
    return bool(cfg and cfg.window_preview is True and cfg.skill and cfg.skill_revision and not cfg.skill_error
                and cfg.enabled and cfg.transport == "stdio" and cfg.task_session
                and (not cfg.allowed_tools or "frame" in cfg.allowed_tools))


def _unsettled(cfg):
    from ouroboros.skill_mcp import binding_unsettled

    return bool(cfg and binding_unsettled(cfg))


class PreviewOrigin(NamedTuple):
    owner_surface: bool
    presence_bound: bool | None

    @property
    def allows_preview(self) -> bool:
        return self.owner_surface and self.presence_bound is False


def task_origin(task) -> PreviewOrigin:
    """The origin facts in this host-owned task record alone; no live or skill authority."""
    from ouroboros.dialogue_provenance import presence_task_binding
    from ouroboros.task_carrier import owner_wait_surface

    owner = owner_wait_surface(task)
    return PreviewOrigin(owner, presence_task_binding(task) is not None if owner else None)


def task_allows_preview(task) -> bool:
    """Work of the owner or an authorized native helper, never work acting for a Place."""
    return task_origin(task).allows_preview


def launch_env(ctx, cfg):
    """Only the admitted loop's own local MCP process gets a preview address."""
    if sys.platform != "darwin" or not _eligible(cfg):
        return {}
    from ouroboros import work_domain
    from ouroboros.dialogue_provenance import presence_caller_binding
    from ouroboros.model_wait import current_model_wait
    from ouroboros.task_carrier import EXECUTOR_WORKER, carrier_executor
    from ouroboros.terminal_time import captured_task_attempt, execution_owner_attempt

    owner, parent = current_model_wait(), multiprocessing.parent_process()
    room = getattr(ctx, "current_chat_id", None)
    if (owner is None or owner.closed or owner.tool_context is not ctx or work_domain.managed()
            or presence_caller_binding(ctx) is not None or parent is None or not parent.pid
            or type(room) is not int or room <= 0):
        return {}
    task = owner.task
    execution = task.get("_execution_owner") or {}
    attempt = captured_task_attempt(task)
    if (task.get("type") != "task" or task.get("id") != owner.task_id or ctx.task_id != owner.task_id
            or execution.get("kind") not in {"pooled", "direct"} or carrier_executor(task) != EXECUTOR_WORKER
            or not task_allows_preview(task) or attempt is None
            or execution_owner_attempt(owner.task_id, execution) != attempt):
        return {}
    folder = directory(owner.canonical_root, parent.pid)
    try:
        folder.mkdir(mode=0o700, exist_ok=True)
        if not _private(folder):
            return {}
    except OSError:
        return {}  # the existing capture still works without a viewer
    # A live room move changes the gateway's binding and ticket, not the transport address.
    prefix = folder / (_key(owner.task_id, attempt) + "." + _worker(os.getpid(), cfg))
    return {PREVIEW_ENV: json.dumps({"prefix": str(prefix), "viewer_pid": parent.pid})}


def holds_env(ctx, env, earlier):
    """The file in which a window server leaves the person's holds for the next one of this tool loop; {} without one.

    ``env`` carries the preview address, ``earlier`` is the environment of the server being replaced. Its file is
    passed on whatever became of it, of the configuration or of the address, so that a server nobody can watch still
    learns of a hold. The first one is made here, with no hold in it: a server that finds no file then knows that it
    was lost. It lies in the task's drive, because macOS clears /tmp of files nobody has touched for three days. Where
    it cannot be made, the caller starts that server without Window, because a take there could not be passed on, and
    the next start tries again. A new name is random: no other server and no later loop finds it."""
    if HOLDS_ENV in earlier:
        return {HOLDS_ENV: earlier[HOLDS_ENV]}
    if PREVIEW_ENV not in env:
        return {}  # nobody can take control without a view
    folder = ctx.task_drive_root()
    made = {HOLDS_ENV: str(folder / f".window-{secrets.token_hex(16)}.holds")}
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with open(made[HOLDS_ENV], "x", encoding="ascii",
                  opener=lambda path, flags: os.open(path, flags, 0o600)) as kept:
            json.dump({"held": []}, kept)
    except OSError:
        forget_holds(made)
        return {}
    return made


def forget_holds(env):
    """The tool loop ended, and the person's holds with it."""
    try:
        Path(env[HOLDS_ENV]).unlink(missing_ok=True)
    except (KeyError, OSError):
        return  # none was named, or it cannot be removed


def retire(env):
    """Drop only this transport's socket hints after its joined exit or failure. An entry that cannot be read or
    removed stays: a stale hint cannot satisfy the protocol, and nothing waits for it."""
    if PREVIEW_ENV not in env:
        return
    try:
        prefix = Path(json.loads(env[PREVIEW_ENV])["prefix"])
        entries = list(prefix.parent.glob(prefix.name + ".*")) if _private(prefix.parent) else []
    except (OSError, ValueError, KeyError, TypeError):
        return
    for entry in entries:
        try:
            if _SOCKET.fullmatch(entry.name) and _socket_file(entry):
                entry.unlink(missing_ok=True)
        except OSError:
            continue


def _offers(root):
    """The (address, session) of each socket in the folder, its session None where it could not be looked at. Only a
    missing folder is an empty one; any other error raises: nobody knows."""
    folder = directory(root)
    try:
        if _private(folder):
            with os.scandir(folder) as entries:
                for entry in entries:
                    if match := _SOCKET.fullmatch(entry.name):
                        try:
                            if _socket_file(Path(entry.path)):
                                yield match[1], match[3]
                        except OSError:
                            yield match[1], None  # only a missing one is gone; its name still says whose it is
    except (FileNotFoundError, NotADirectoryError):
        return  # not made yet, or removed during observation


def attach_offers(root, works, members, facts):
    """One passive socket scan; show IDs on their own confirmed member in its room. Where the folder or one of the
    member's own sockets could not be looked at, the member says None instead, and the page keeps the ones it has."""
    if sys.platform != "darwin":
        return
    offers: dict[str, set[str | None]] = {}
    unread = False
    try:
        for address, session in _offers(root):
            offers.setdefault(address, set()).add(session)
    except OSError:
        unread = True
    if not offers and not unread:
        return
    for work in works:
        room = work.get("room")
        if not work["confirmed"] or work.get("place_turn") or type(room) is not int or room <= 0:
            continue
        for task_id, state in work["members"].get("states", {}).items():
            if not (state["confirmed"] and state["live"] and state["activity"] in {"working", "waiting"}
                    and state["transition"] == "none" and type(attempt := state.get("task_attempt")) is int
                    and attempt >= 0):
                continue
            sessions = offers.get(_key(task_id, attempt))
            member = members.get(task_id, {})
            if ((sessions or unread) and member.get("chat_id") == room and member.get("kind") != "presence"
                    and task_allows_preview(facts.get(task_id)) and task_allows_preview(member)):
                state["window_previews"] = None if unread or None in sessions else sorted(sessions)


def _current_config(root, server_id):
    """Resolve only the addressed row. Disk settings and installed grants can outrun the catalog.

    Unreadable settings raise: a failed read (503) does not show that the binding is gone (None, 409)."""
    from ouroboros import config, mcp_client, skill_mcp

    settings = config.load_settings(strict=True)
    rows = settings.get("MCP_SERVERS")
    if not settings.get("MCP_ENABLED") or not isinstance(rows, list):
        return None
    selected = [row for row in rows if mcp_client.raw_server_id(row) == server_id]
    configs = mcp_client.parse_servers(selected, settings=settings)
    if len(configs) != 1 or not configs[0].enabled or not configs[0].skill:
        return None
    return skill_mcp.bind_config(configs[0], root)


def _offered_path(root, task_id, attempt, room, pid, session):
    """Probe an exact socket for each cached preview binding, then attest only the match. A binding read while its
    skill is being replaced does not show that the window has ended: it raises, as unreadable settings do."""
    if (sys.platform != "darwin" or not isinstance(session, str) or not _SESSION.fullmatch(session)
            or type(attempt) is not int or attempt < 0 or type(room) is not int or room <= 0
            or type(pid) is not int or pid <= 0):
        return None
    from ouroboros.mcp_client import get_manager

    folder = directory(root)
    try:
        if not _private(folder):
            return None
    except (FileNotFoundError, NotADirectoryError):
        return None  # only what is missing has ended; any other OSError is a delay
    manager = get_manager()
    if not manager.is_enabled():
        return None
    address, matches = _key(task_id, attempt), []
    for server_id in manager.server_ids():
        cfg = manager.server_config(server_id)
        if _eligible(cfg) or _unsettled(cfg):  # an unsettled binding keeps the identity it had
            worker = _worker(pid, cfg)
            path = folder / f"{address}.{worker}.{session}"
            if _socket_file(path):
                matches.append((path, worker, cfg))
    if len(matches) != 1:
        return None
    path, worker, cfg = matches[0]
    fresh, adopted = _current_config(root, cfg.id), manager.server_config(cfg.id)
    if _unsettled(fresh) or (_eligible(fresh) and _unsettled(adopted)):
        raise OSError(f"the skill of MCP server {cfg.id!r} is being replaced")
    if (_eligible(fresh) and worker == _worker(pid, fresh) and manager.is_enabled()
            and _eligible(adopted) and worker == _worker(pid, adopted) and _socket_file(path)):
        return path
    return None


def offered(root, task_id, attempt, room, pid, session) -> bool:
    """Does the exact session still have an admitted transport? Room is checked by the gateway."""
    return _offered_path(root, task_id, attempt, room, pid, session) is not None


def _request_bytes(after, request):
    if request is None:
        if type(after) is not int or not 0 <= after < 2**63:
            raise ValueError("invalid window preview sequence floor")
        return after.to_bytes(8, "big")
    op = request.get("op") if isinstance(request, dict) else None
    if (not isinstance(op, str) or set(request) != _REQUEST_FIELDS.get(op)
            or any(type(value) is not int or not 0 <= value < 2**63
                   for key, value in request.items() if key != "op")
            or ("hold_generation" in request and request["hold_generation"] >= _HOLD_GENERATION_LIMIT)
            or ("seq" in request and request["seq"] == 0)):
        raise ValueError("invalid window preview request")
    return json.dumps(request, ensure_ascii=True, separators=(",", ":")).encode("ascii") + b"\n"


def _read_reply(peer, deadline):
    data, line_end = bytearray(), -1
    while True:
        peer.settimeout(max(0, deadline - time.monotonic()))
        chunk = peer.recv(65536)
        if not chunk:
            break
        previous = len(data)
        data.extend(chunk)
        if line_end < 0:
            line_end = data.find(b"\n", previous)
            if (line_end < 0 and len(data) > _MAX_FACTS) or line_end > _MAX_FACTS:
                raise ValueError("oversized window preview facts")
        if line_end >= 0 and len(data) - line_end - 1 > _MAX_PNG:
            raise ValueError("oversized window preview PNG")
    if line_end < 0:
        raise ValueError("missing window preview facts")
    facts = json.loads(data[:line_end].decode("ascii"))
    # Copy once into the response bytes, without a second, frame-sized bytearray slice.
    png = bytes(memoryview(data)[line_end + 1:])
    if not isinstance(facts, dict) or facts.get("image", False) is not bool(png):
        raise ValueError("invalid window preview response")
    return facts, png or None


class Unanswered(OSError, ValueError):
    """The request left for the window and no whole answer came back: the window may still carry it out."""


def pull(root, task_id, attempt, room, pid, session, after, *, request=None):
    """One bounded, non-replayed UNIX request: facts line, then optional PNG. ``Unanswered`` once it has left; any
    other error says that nothing left for the window."""
    payload = _request_bytes(after, request)
    if (path := _offered_path(root, task_id, attempt, room, pid, session)) is None:
        raise ValueError("no window session")
    # The producer can take up to 5 s to acknowledge a handoff between
    # effects, or 4 s to resolve the control on a held frame. Keep pulls fast.
    control = request is not None and request['op'] in {'locate', 'take', 'verify', 'give'}
    deadline = time.monotonic() + (6.0 if control else 1.1)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
        peer.settimeout(1.0)
        peer.connect(str(path))
        try:
            peer.sendall(payload)
            peer.shutdown(socket.SHUT_WR)  # delimit complete requests, including arbitrary 8-byte floors
            return _read_reply(peer, deadline)
        except Exception as exc:  # noqa: BLE001 - from the first byte on the window can act, however this ended
            raise Unanswered(f"no whole answer from the window: {exc}") from exc
