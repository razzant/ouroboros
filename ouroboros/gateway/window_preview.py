"""Owner-only, loopback App Cast frames from an exact live task attempt."""

from __future__ import annotations

import ipaddress
import json
import math
import re
import struct
import threading
from pathlib import Path
from typing import Any, NamedTuple

from starlette.requests import Request
from starlette.responses import Response

from ouroboros import work_stop
from ouroboros.browser_boundary import same_origin_browser
from ouroboros.budget_pause import LIVE_PAUSE_STATES
from ouroboros.cancel_intents import cancel_pending
from ouroboros.gateway._helpers import request_drive_root, request_profile_scope, run_sync_to_completion
from ouroboros.installation_stop import installation_panic
from ouroboros.post_task_checkpoint import post_task_synthesis_in_flight, post_task_synthesis_is_open
from ouroboros.projects_registry import RoomResolver
from ouroboros.server_auth import RECALL_PEER, recall_peer_admitted
from ouroboros.store import acquisition_budget
from ouroboros.store_hot_facts import read as task_hot_facts
from ouroboros.task_carrier import EXECUTOR_WORKER, carrier_executor, owner_wait_surface
from ouroboros.task_results import STATUS_RUNNING, resolve_task_lineage, validate_task_id
from ouroboros.terminal_time import captured_task_attempt, execution_owner_attempt

_HOST = re.compile(r"(\[[0-9A-Fa-f:.]+\]|[0-9.]+):([1-9][0-9]{0,4})")
_SCOPE = re.compile(r"[0-9a-f]{16}")
_SESSION = re.compile(r"[0-9a-f]{32}")
_TICKET = re.compile(r"[0-9a-f]{64}")
_NUMBER = re.compile(r"0|[1-9][0-9]{0,18}")
_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
_PNG_IHDR = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"
_IN_FLIGHT: set[str] = set()
_IN_FLIGHT_LOCK = threading.Lock()


class _View(NamedTuple):
    task_id: str
    attempt: int
    room: int
    session: str
    after: int
    ticket: str


class _Actor(NamedTuple):
    slot: Any
    process: Any
    pid: int
    generation: str

    def matches(self, other: _Actor) -> bool:
        return (self.slot is other.slot and self.process is other.process
                and self.pid == other.pid and self.generation == other.generation)


class _Refused(Exception):
    """An empty HTTP refusal. Authority and producer diagnostics stay server-side."""


def _owner_browser(request: Request) -> bool:
    scope, headers = request.scope, request.headers
    if (request.method != "GET" or scope.get(RECALL_PEER) is not True or not recall_peer_admitted(scope)
            or "ouroboros_caller" in scope):
        return False
    if any(name.startswith(("x-ouroboros-telegram-", "x-telegram-"))
           or name in {"via", "x-ouroboros-link", "x-ouroboros-invite", "x-ouroboros-channel-return"}
           for name in headers.keys()):
        return False
    for name in ("host", "origin", "sec-fetch-site", "x-profile-scope", "x-window-preview"):
        if len(headers.getlist(name)) > 1:
            return False
    host = _HOST.fullmatch(headers.get("host", ""))
    if host is None:
        return False
    address, port = host.groups()
    try:
        server = scope.get("server")
        literal = ipaddress.ip_address(address.strip("[]"))
        if (not literal.is_loopback or address.startswith("[") != (literal.version == 6)
                or not server or server[1] != int(port)):
            return False
        bound = ipaddress.ip_address(server[0])
        if (getattr(bound, "ipv4_mapped", None) or bound) != literal:
            return False
    except ValueError:
        return False
    site, origin = headers.get("sec-fetch-site"), headers.get("origin")
    if site not in (None, "same-origin") or (site is None and origin is None):
        return False
    if origin is not None:
        # Both signals must agree when both are present. The general boundary gives Fetch Metadata precedence.
        origin_scope = {**scope, "headers": [(key, value) for key, value in scope["headers"]
                                            if key.lower() != b"sec-fetch-site"]}
        if not same_origin_browser(origin_scope):
            return False
    profile = headers.get("x-profile-scope", "")
    return bool(_SCOPE.fullmatch(profile) and profile == request_profile_scope(request))


def _view(request: Request) -> _View:
    task_id = request.path_params["task_id"]
    params = request.query_params.multi_items()
    args = dict(params)
    ticket = request.headers.get("x-window-preview", "")
    if (validate_task_id(task_id) != task_id or len(params) != 4
            or args.keys() != {"attempt", "room", "session", "after"}
            or not _TICKET.fullmatch(ticket) or not _SESSION.fullmatch(args["session"])):
        raise ValueError
    numbers = [args[key] for key in ("attempt", "room", "after")]
    if not all(_NUMBER.fullmatch(value) and int(value) < 2**63 for value in numbers):
        raise ValueError
    attempt, room, after = map(int, numbers)
    if room == 0:
        raise ValueError
    return _View(task_id, attempt, room, args["session"], after, ticket)


def _queue_actor(root: Path, view: _View):
    """Capture only memory under Q. File, process liveness and IPC reads happen after release."""
    from ouroboros.owned_shutdown import stop_begun
    from ouroboros.server_control import panic_termination_requested
    from ouroboros.server_process import _restart_requested
    from ouroboros.server_restart import agent_restart_draining
    from supervisor import queue, workers

    if (stop_begun() or panic_termination_requested() or _restart_requested.is_set()
            or agent_restart_draining() or not queue.owns_live_queue(root)):
        raise _Refused(409)
    if not queue._queue_lock.acquire(blocking=False):
        raise _Refused(503)
    try:
        running = queue.RUNNING.get(view.task_id) or {}
        slot = workers.WORKERS.get(running.get("worker_id"))
        if (queue.RETURNS_NAMED or slot is None or slot.busy_task_id != view.task_id
                or slot.executor != EXECUTOR_WORKER or slot.booting or slot.reaping or slot.retiring
                or running.get("finalization_requested_at")):
            raise _Refused(409)
        task = dict(running["task"])
        ordinal, generation, proc = running.get("attempt"), running.get("phase_generation"), slot.proc
        root_id = str(task.get("root_task_id") or view.task_id)
        fences = {root_id: dict(queue.BUDGET_ROOT_FENCES.get(root_id) or {})}
    finally:
        queue._queue_lock.release()
    pid = proc.pid
    if type(pid) is not int or pid <= 0 or not proc.is_alive():
        raise _Refused(409)
    owner = task.get("_execution_owner") or {}
    if (task.get("id") != view.task_id or task.get("type") != "task"
            or owner.get("kind") not in {"pooled", "direct"} or carrier_executor(task) != EXECUTOR_WORKER
            or not owner_wait_surface(task)
            or captured_task_attempt(task, ordinal) != view.attempt
            or execution_owner_attempt(view.task_id, owner) != view.attempt
            or owner.get("data_root") != str(root)
            or Path(task.get("budget_drive_root") or root).resolve() != root):
        raise _Refused(409)
    lineage = resolve_task_lineage(view.task_id, **{key: task.get(key) for key in (
        "metadata", "root_task_id", "parent_task_id", "delegation_role", "original_task_id", "timeout_retry_from")})
    if not lineage["is_root_task"] or lineage["root_task_id"] != root_id:
        raise _Refused(409)
    task["_attempt"] = ordinal if ordinal is not None else view.attempt
    return _Actor(slot, proc, pid, generation), task, root_id, fences


def _live_actor(ipc, root: Path, view: _View):
    if ipc.authorized(view.ticket, view.task_id, view.attempt, view.room, view.session) is not True:
        raise _Refused(403)
    actor, task, root_id, fences = _queue_actor(root, view)
    if ipc.offered(root, view.task_id, view.attempt, view.room, actor.pid) != view.session:
        raise _Refused(409)
    with acquisition_budget(0):
        if (installation_panic(root, strict_receipt=True)
                or cancel_pending(root, view.task_id, strict=True)
                or (root_id != view.task_id and cancel_pending(root, root_id, strict=True))
                or work_stop.current_stop(task, {"budget": fences})
                or post_task_synthesis_in_flight(root, view.task_id)):
            raise _Refused(409)
        phase = work_stop.queue_control(root, task, fences, running=True)["phase"]
        if phase != "running":
            raise _Refused(503 if phase == "unknown" else 409)
        hot = task_hot_facts(root, view.task_id)
        if not hot:
            raise _Refused(503)
        # A direct turn's durable pause is stamped with physical attempt 0, even when queue_control sees ordinal 1.
        if (hot["status"] != STATUS_RUNNING or post_task_synthesis_is_open(hot["post_task_synthesis"])
                or (hot["budget_pause_state"] in LIVE_PAUSE_STATES and hot["budget_pause_attempt"] == view.attempt)):
            raise _Refused(409)
        room = RoomResolver(root, strict=True)(view.task_id, root_task_id=root_id) or task.get("chat_id")
        if type(room) is not int or room != view.room:
            raise _Refused(409)
    current, current_task, current_root, current_fences = _queue_actor(root, view)
    if (not actor.matches(current) or current_root != root_id or current_task.get("chat_id") != task.get("chat_id")
            or work_stop.current_stop(current_task, {"budget": current_fences})):
        raise _Refused(409)
    return actor


def _numeric(value) -> bool:
    return type(value) in (int, float) and 0 <= value < 2**63 and math.isfinite(value)


def _frame_header(facts: dict, view: _View) -> str:
    frame = {key: facts[key] for key in (
        "session_id", "seq", "image_width", "image_height", "frame_age_ms", "app", "window_id", "point")}
    if frame["session_id"] != view.session or not all(
            type(frame[key]) is int and 0 < frame[key] < 2**63
            for key in ("seq", "image_width", "image_height", "window_id")):
        raise ValueError
    if not _numeric(frame["frame_age_ms"]) or not isinstance(frame["app"], str) or len(frame["app"]) > 256:
        raise ValueError
    point = frame["point"]
    if point is not None:
        if not isinstance(point, dict) or not isinstance(point.get("label"), str) or len(point["label"]) > 256:
            raise ValueError
        if not (_numeric(point.get("x")) and point["x"] < frame["image_width"]
                and _numeric(point.get("y")) and point["y"] < frame["image_height"]):
            raise ValueError
        frame["point"] = {key: point[key] for key in ("x", "y", "label")}
    return json.dumps(frame, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _frame_response(facts: dict, png: bytes | None, view: _View) -> Response:
    if facts.get("ok") is not True:
        raise _Refused(503)
    header = _frame_header(facts, view)
    headers = {**_HEADERS, "X-Window-Frame": header}
    if png is None and facts.get("image") is False and facts.get("reason") == "no_newer_frame":
        if facts["seq"] == view.after:
            return Response(status_code=204, headers=headers)
        raise _Refused(503)
    if (facts.get("image") is not True or facts["seq"] == view.after
            or (facts["seq"] < view.after and facts["point"] is None)
            or not isinstance(png, bytes) or len(png) < 33 or not png.startswith(_PNG_IHDR)
            or struct.unpack_from(">II", png, 16) != (facts["image_width"], facts["image_height"])):
        raise _Refused(503)
    return Response(png, media_type="image/png", headers=headers)


def _read_preview(root: Path, view: _View) -> Response:
    try:
        from ouroboros import window_preview as ipc

        root = root.resolve()
        actor = _live_actor(ipc, root, view)
        try:
            reply = ipc.pull(root, view.task_id, view.attempt, view.room, actor.pid, view.session, view.after)
        except (OSError, ValueError):
            reply = None
        if not actor.matches(_live_actor(ipc, root, view)):
            raise _Refused(409)
        if reply is None:
            raise _Refused(503)
        return _frame_response(*reply, view)
    except _Refused as exc:
        return Response(status_code=exc.args[0], headers=_HEADERS)
    except Exception:
        return Response(status_code=503, headers=_HEADERS)


async def api_task_window_preview(request: Request) -> Response:
    if not _owner_browser(request):
        return Response(status_code=403, headers=_HEADERS)
    try:
        view = _view(request)
    except ValueError:
        return Response(status_code=403, headers=_HEADERS)
    with _IN_FLIGHT_LOCK:
        if view.task_id in _IN_FLIGHT:
            return Response(status_code=503, headers=_HEADERS)
        _IN_FLIGHT.add(view.task_id)
    try:
        return await run_sync_to_completion(_read_preview, request_drive_root(request), view)
    finally:
        with _IN_FLIGHT_LOCK:
            _IN_FLIGHT.remove(view.task_id)
