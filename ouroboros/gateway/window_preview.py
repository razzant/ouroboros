"""Owner desktop App Cast: an exact live member, physical attempt and window session."""

from __future__ import annotations

import ipaddress
import json
import math
import re
import struct
import threading
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response

from ouroboros import store, task_store, work_stop
from ouroboros.browser_boundary import same_origin_browser
from ouroboros.budget_pause import LIVE_PAUSE_STATES
from ouroboros.cancel_intents import SCOPE_CASCADE, STOP_POLICY_FINALIZE, active_intents, stop_policy
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
from ouroboros.gateway._helpers import request_drive_root, request_profile_scope, run_sync_to_completion
from ouroboros.installation_stop import installation_panic
from ouroboros.owner_pause import member_fence
from ouroboros.post_task_checkpoint import post_task_synthesis_in_flight, post_task_synthesis_is_open
from ouroboros.preview_ticket import authorized
from ouroboros.projects_registry import RoomResolver
from ouroboros.server_auth import RECALL_PEER, recall_peer_admitted
from ouroboros.store import acquisition_budget
from ouroboros.store_hot_facts import VERSION as HOT_FACTS_VERSION
from ouroboros.store_hot_facts import read as task_hot_facts
from ouroboros.store_hot_facts import snapshot as hot_snapshot
from ouroboros.task_carrier import EXECUTOR_WORKER, LANE_CONVERSATION, LANE_PROJECT, carrier_executor, execution_owner
from ouroboros.task_results import STATUS_RUNNING, load_task_result, resolve_task_lineage, validate_task_id
from ouroboros.terminal_time import captured_task_attempt, execution_owner_attempt

if TYPE_CHECKING:
    from ouroboros.window_preview import PreviewOrigin

_HOST = re.compile(r"(\[[0-9A-Fa-f:.]+\]|[0-9.]+):([1-9][0-9]{0,4})")
_SCOPE = re.compile(r"[0-9a-f]{16}")
_SESSION = re.compile(r"[0-9a-f]{32}")
_TICKET = re.compile(r"[0-9a-f]{64}")
_NUMBER = re.compile(r"0|[1-9][0-9]{0,18}")
_REASON = re.compile(r"[a-z][a-z0-9_]{0,63}")
_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
_UNCONFIRMED = {**_HEADERS, "X-Window-Preview-State": "unconfirmed"}  # a command left and got no whole answer
_PNG_IHDR = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"
_MAX_PNG_BYTES = 5 * 1024 * 1024
_MAX_FRAME_HEADER = 8192
_MAX_COMMAND_BYTES = 1024
_SEQUENCE_LIMIT = 2**63
_HOLD_GENERATION_LIMIT = 2**53
_PIXEL_LIMIT = 2**31  # PNG dimensions are unsigned 31-bit values.
_COMMAND_KEYS = {"guide": {"op", "seq"}, "locate": {"op", "seq", "x", "y"},
                 "take": {"op"}, "verify": {"op", "hold_generation"}, "give": {"op", "hold_generation"},
                 "clear": {"op"}}
_IN_FLIGHT: set[tuple] = set()
_IN_FLIGHT_LOCK = threading.Lock()
_QUEUE_WAIT_S = 0.1  # the queue's lock is held in short stretches: a frame waits one out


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


class _Lineage(NamedTuple):
    root: str
    parent: str
    is_child: bool
    is_root: bool
    is_retry: bool


class _StoredMember(NamedTuple):
    lineage: _Lineage
    chat_id: int | None
    locally_owned: bool
    carrier: tuple[str, str, str]
    attempt: int | None
    origin: PreviewOrigin


class _Refused(Exception):
    """An empty HTTP refusal. Authority and transport diagnostics stay private."""


def _owner_browser(request: Request) -> bool:
    scope, headers = request.scope, request.headers
    if (request.method not in {"GET", "POST"} or scope.get(RECALL_PEER) is not True
            or not recall_peer_admitted(scope) or "ouroboros_caller" in scope):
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
        # Both signals must agree; the general browser boundary gives Fetch Metadata precedence.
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
    if not all(_NUMBER.fullmatch(value) and int(value) < _SEQUENCE_LIMIT for value in numbers):
        raise ValueError
    attempt, room, after = map(int, numbers)
    if room == 0:
        raise ValueError
    return _View(task_id, attempt, room, args["session"], after, ticket)


def _object(pairs) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError
    return fields


async def _command(request: Request) -> dict:
    types = request.headers.getlist("content-type")
    if len(types) != 1 or types[0].split(";", 1)[0].strip().lower() != "application/json":
        raise ValueError
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_COMMAND_BYTES:
            raise ValueError
        body.extend(chunk)
    fields = json.loads(body.decode("utf-8"), object_pairs_hook=_object)
    op = fields.get("op") if isinstance(fields, dict) else None
    if not isinstance(op, str) or op not in _COMMAND_KEYS or fields.keys() != _COMMAND_KEYS[op]:
        raise ValueError
    if "seq" in fields and not _int_between(fields["seq"], 1, _SEQUENCE_LIMIT):
        raise ValueError
    if "hold_generation" in fields and not _int_between(fields["hold_generation"], 0, _HOLD_GENERATION_LIMIT):
        raise ValueError
    if op == "locate" and not all(_int_between(fields[key], 0, _PIXEL_LIMIT) for key in ("x", "y")):
        raise ValueError
    return fields


def _lineage(task_id: str, row: dict) -> _Lineage:
    facts = resolve_task_lineage(task_id, **{key: row.get(key) for key in (
        "metadata", "root_task_id", "parent_task_id", "delegation_role", "original_task_id", "timeout_retry_from")})
    return _Lineage(facts["root_task_id"], facts["parent_task_id"], facts["delegation_role"] == "subagent",
                    facts["is_root_task"], facts["is_retry_root_attempt"])


def _carrier(owner: dict) -> tuple:
    return owner.get("kind"), owner.get("lane"), owner.get("executor")


@lru_cache(maxsize=64)
def _stored_member(root: Path, task_id: str, incarnation: tuple, stamp: tuple, _generation: str) -> _StoredMember:
    """Decode facts of one canonical result revision, never retain its answer or a preview decision.

    A live worker generation binds the task to this store; the task writer advances write_seq with every
    body change. The caller proves the store identity and signature anew at each use. Pause, Stop, room,
    ticket and the installed skill are independent authorities and never use this memo.
    """
    from ouroboros.window_preview import task_origin

    body, signed = load_task_result(root, task_id, strict=True, signed=True)
    if not body or signed != stamp or store.file_identity(store.store_path(root)) != incarnation:
        raise _Refused(503)
    if body.get("status") != STATUS_RUNNING:
        raise _Refused(409)
    owner = execution_owner(body)
    kind, lane, executor = _carrier(owner)
    if kind not in ("pooled", "direct") or lane not in (LANE_PROJECT, LANE_CONVERSATION) or executor != EXECUTOR_WORKER:
        raise _Refused(409)
    lineage = _lineage(task_id, body)
    if (validate_task_id(lineage.root) != lineage.root
            or lineage.parent and validate_task_id(lineage.parent) != lineage.parent):
        raise _Refused(409)
    admitted = body.get("chat_id")
    return _StoredMember(lineage, admitted if type(admitted) is int else None, owner.get("data_root") == str(root),
                         (kind, lane, executor), execution_owner_attempt(task_id, owner), task_origin(body))


def _queue_actor(root: Path, view: _View):
    """Capture memory under Q only; liveness, durable authority and IPC read after release."""
    from ouroboros.owned_shutdown import stop_begun
    from ouroboros.server_control import panic_termination_requested
    from ouroboros.server_process import _exit_signalled, _restart_requested
    from ouroboros.server_restart import agent_restart_draining
    from supervisor import queue, workers

    if (stop_begun() or panic_termination_requested() or _exit_signalled.is_set() or _restart_requested.is_set()
            or agent_restart_draining() or not queue.owns_live_queue(root)):
        raise _Refused(409)
    if not queue._queue_lock.acquire(timeout=_QUEUE_WAIT_S):
        raise _Refused(503)
    try:
        running = queue.RUNNING.get(view.task_id) or {}
        slot = workers.WORKERS.get(running.get("worker_id"))
        if (queue.RETURNS_NAMED or slot is None or slot.busy_task_id != view.task_id
                or slot.executor != EXECUTOR_WORKER or slot.booting or slot.reaping or slot.retiring
                or running.get("finalization_requested_at") or running.get("_unpublished")):
            raise _Refused(409)
        task = dict(running["task"])
        ordinal, generation, proc = running.get("attempt"), running.get("phase_generation"), slot.proc
        root_id = str(task.get("root_task_id") or view.task_id)
        fences = {root_id: dict(queue.BUDGET_ROOT_FENCES.get(root_id) or {})}
    finally:
        queue._queue_lock.release()
    owner = execution_owner(task)
    pid = getattr(proc, "pid", None)
    if (type(pid) is not int or pid <= 0 or not proc.is_alive() or not isinstance(generation, str) or not generation
            or task.get("id") != view.task_id or task.get("type") != "task"
            or owner.get("kind") not in {"pooled", "direct"} or carrier_executor(task) != EXECUTOR_WORKER
            or owner.get("lane") != slot.lane
            or captured_task_attempt(task, ordinal) != view.attempt
            or execution_owner_attempt(view.task_id, owner) != view.attempt
            or owner.get("data_root") != str(root) or Path(task.get("budget_drive_root") or root).resolve() != root):
        raise _Refused(409)
    task["_attempt"] = ordinal if ordinal is not None else view.attempt
    return _Actor(slot, proc, pid, generation), task, root_id, fences


def _placement(root: Path, view: _View, task: dict, durable: _StoredMember, root_id: str) -> None:
    lineage, saved = _lineage(view.task_id, task), durable.lineage
    parent = lineage.parent
    if (lineage.root != root_id or lineage != saved or not (
            lineage.is_root or (lineage.is_child and parent and parent != view.task_id and root_id != view.task_id))):
        raise _Refused(409)
    rooms = RoomResolver(root, strict=True)
    # Main cannot be a Project reservation. Still check the exact member and
    # logical root bindings so a move immediately invalidates the old ticket.
    admitted = task.get("chat_id")
    if admitted is None:
        admitted = durable.chat_id
    if type(admitted) is int and admitted == WEB_UI_CHAT_ID and parent in {"", root_id}:
        room = rooms.binding_chat(view.task_id)
        if not room and root_id != view.task_id:
            room = rooms.binding_chat(root_id)
    else:
        room = rooms(view.task_id, parent_task_id=parent, root_task_id=root_id)
    room = room or admitted
    if type(room) is not int or room != view.room:
        raise _Refused(409)


def _stopping(root: Path, task: dict, root_id: str) -> bool:
    """Read the active Stop projection once; read ancestry only for a real cascade."""
    task_id, parent = task["id"], task.get("parent_task_id")
    intents = active_intents(root, strict=True)
    if task_id in intents or (not parent and root_id in intents):
        return True  # A root retry shares the logical root's Stop.
    cascades = {key for key, row in intents.items()
                if row.get("scope") == SCOPE_CASCADE and stop_policy(row) != STOP_POLICY_FINALIZE}
    if not parent or not cascades:
        return False
    if root_id in cascades:
        return True
    seen = {task_id}
    while parent and parent != root_id:
        if parent in cascades:
            return True
        if parent in seen:
            raise _Refused(503)
        seen.add(parent)
        with store.open_store(root, write=False) as txn:
            typed = int(txn.meta("schema_version") or HOT_FACTS_VERSION) >= HOT_FACTS_VERSION
            facts = txn.row(parent, "parent_task_id", "control_valid") if typed else (None, None)
        if facts is None or facts[1] == 0:
            raise _Refused(503)
        if facts[1] is None:  # Only an older writer's underived ancestor needs its exact result once here.
            row = load_task_result(root, parent, strict=True)
            if not row:
                raise _Refused(503)
            parent = row.get("parent_task_id")
        else:
            parent = facts[0]
    return False


def _require_current(root: Path, view: _View, actor: _Actor, task: dict, root_id: str, fences: dict) -> None:
    store_path = store.store_path(root)
    incarnation = store.file_identity(store_path)
    if incarnation is None:
        raise _Refused(503)
    with acquisition_budget(0), hot_snapshot(((root, view.task_id), (root, root_id))):
        hot = task_hot_facts(root, view.task_id)
        if not hot:
            raise _Refused(503)
        if (hot["status"] != STATUS_RUNNING or hot["root_task_id"] != root_id
                or post_task_synthesis_is_open(hot["post_task_synthesis"])
                or (hot["budget_pause_state"] in LIVE_PAUSE_STATES and hot["budget_pause_attempt"] == view.attempt)
                or installation_panic(root, strict_receipt=True) or post_task_synthesis_in_flight(root, view.task_id)):
            raise _Refused(409)
        owner_stop = member_fence(SimpleNamespace(task_id=view.task_id, root_task_id=root_id,
                                                   budget_drive_root=root, task_lifecycle_bound=True))
        if owner_stop.get("state") == "unknown":
            raise _Refused(503)
        if work_stop.current_stop(task, {"owner": owner_stop, "budget": fences}):
            raise _Refused(409)
        seq, changed = hot["write_seq"], hot["updated_at"]
        if type(seq) is not int or seq < 1 or not isinstance(changed, str) or not 0 < len(changed) <= 48:
            raise _Refused(503)
        stamp = (seq, changed)
        durable = _stored_member(root, view.task_id, incarnation, stamp, actor.generation)
        if (not durable.origin.allows_preview or not durable.locally_owned or durable.attempt != view.attempt
                or durable.carrier != _carrier(execution_owner(task))):
            raise _Refused(409)
        _placement(root, view, task, durable, root_id)
        if _stopping(root, task, root_id):
            raise _Refused(409)
        root_hot = hot if root_id == view.task_id else task_hot_facts(root, root_id)
        expected = {view.task_id: stamp, root_id: (root_hot["write_seq"], root_hot["updated_at"])}
        if (task_store.signatures(root, expected) != expected or store.file_identity(store_path) != incarnation):
            raise _Refused(503)  # One of this phase's observations moved; never answer on the earlier version.


def _live_actor(ipc, root: Path, view: _View, *, returned=False) -> _Actor:
    if not authorized(view.ticket, view.task_id, view.attempt, view.room, view.session):
        raise _Refused(403)
    actor, task, root_id, fences = _queue_actor(root, view)
    if not ipc.task_allows_preview(task):
        raise _Refused(409)
    # pull() checks the exact enabled offer before sending. Only the return needs
    # a separate manifest and transport lookup; neither lookup runs under Q.
    if returned and not ipc.offered(root, view.task_id, view.attempt, view.room, actor.pid, view.session):
        raise _Refused(409)
    _require_current(root, view, actor, task, root_id, fences)
    current, current_task, current_root, current_fences = _queue_actor(root, view)
    if (not actor.matches(current) or current_root != root_id or current_task.get("chat_id") != task.get("chat_id")
            or not ipc.task_allows_preview(current_task)
            or work_stop.current_stop(current_task, {"budget": current_fences})):
        raise _Refused(409)
    if not authorized(view.ticket, view.task_id, view.attempt, view.room, view.session):
        raise _Refused(403)
    return actor


def _int_between(value, low, high) -> bool:
    return type(value) is int and low <= value < high


def _numeric(value, limit=_SEQUENCE_LIMIT) -> bool:
    return type(value) in (int, float) and 0 <= value < limit and math.isfinite(value)


def _text(value) -> bool:
    return isinstance(value, str) and len(value) <= 256


def _point(value, frame: dict, *, sequenced: bool) -> dict:
    if not isinstance(value, dict) or not _text(value.get("label")):
        raise ValueError
    keys = ("x", "y", "label")
    if sequenced:
        if not _int_between(value.get("seq"), 1, _SEQUENCE_LIMIT):
            raise ValueError
        keys = ("seq", *keys)
    same_frame = not sequenced or (frame is not None and value["seq"] == frame["seq"])
    if not (_numeric(value.get("x"), frame["image_width"] if same_frame else _PIXEL_LIMIT)
            and _numeric(value.get("y"), frame["image_height"] if same_frame else _PIXEL_LIMIT)):
        raise ValueError
    return {key: value[key] for key in keys}


def _hold_fields(facts: dict, *, live: bool = False) -> dict:
    held, generation = facts["input_held"], facts["hold_generation"]
    if (type(held) is not bool or not _int_between(generation, 0, _HOLD_GENERATION_LIMIT)
            or held and generation == 0):
        raise ValueError
    hold = {"input_held": held, "hold_generation": generation}
    if "input_pending" in facts:
        if facts["input_pending"] is not True or not held:
            raise ValueError
        hold["input_pending"] = True
    if live and held and isinstance(scope := facts.get("hold_scope"), str) and re.fullmatch("[0-9a-f]{64}", scope):
        hold["hold_scope"] = scope
    return hold


def _frame_header(facts: dict, view: _View, command: dict | None) -> str:
    frame = {key: facts[key] for key in ("session_id", "seq", "image_width", "image_height", "frame_age_ms",
                                        "confirmed_age_ms", "app", "window_id", "point")}
    if (frame["session_id"] != view.session or not all(_int_between(frame[key], 1, _SEQUENCE_LIMIT)
            for key in ("seq", "window_id")) or not all(_int_between(frame[key], 1, _PIXEL_LIMIT)
            for key in ("image_width", "image_height")) or not all(_numeric(frame[key])
            for key in ("frame_age_ms", "confirmed_age_ms")) or not _text(frame["app"])):
        raise ValueError
    frame.update(_hold_fields(facts, live=command is None))
    if command is None:
        if frame["point"] is not None:
            raise ValueError  # Polling never substitutes an older annotation frame for the live image.
    else:
        if frame["seq"] != command["seq"]:
            raise ValueError
        frame["point"] = _point(frame["point"], frame, sequenced=False)
    for key in ("guide", "action"):
        if (point := facts.get(key)) is not None:
            if (key == "action" and isinstance(point, dict) and _text(point.get("label"))
                    and all(point[k] is None for k in ("seq", "x", "y"))):
                # Some AX actions have a name but no reliable position in a frame.
                frame[key] = {"seq": None, "x": None, "y": None, "label": point["label"]}
            else:
                frame[key] = _point(point, frame, sequenced=True)
            if key == "action":
                if not _int_between(point.get("number"), 1, 2**53):
                    raise ValueError
                frame[key]["number"] = point["number"]  # the viewer shows each action once, by its number
    text = json.dumps(frame, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    if len(text) > _MAX_FRAME_HEADER:
        raise ValueError
    return text


def _frame_response(facts: dict, png: bytes | None, view: _View, command: dict | None) -> Response:
    if (command is None and facts.get("ok") is False and facts.get("image") is False and png is None
            and facts.get("reason") in {"no_frame_yet", "frame_withheld", "encode_failed", "frame_too_large"}):
        # There is no picture to send, but the window goes on: its hold, and with it Give back, stays within reach.
        if facts.get("session_id") != view.session or not _text(app := facts.get("app")):
            raise ValueError
        blank = {**_hold_fields(facts, live=True), "session_id": view.session, "app": app}
        if (mark := facts.get("guide")) is not None:
            blank["guide"] = _point(mark, None, sequenced=True)
        hold = json.dumps(blank, ensure_ascii=True, separators=(",", ":"))
        return Response(status_code=204, headers={**_HEADERS, "X-Window-Preview-State": "blank",
                                                  "X-Window-Preview-Hold": hold})
    if facts.get("ok") is not True:
        raise _Refused(503)
    headers = {**_HEADERS, "X-Window-Frame": _frame_header(facts, view, command)}
    if png is None and facts.get("image") is False and facts.get("reason") == "no_newer_frame":
        if command is None and facts["seq"] == view.after:
            return Response(status_code=204, headers=headers)
        raise _Refused(503)
    if (facts.get("image") is not True or (command is None and facts["seq"] <= view.after)
            or not isinstance(png, bytes) or not 33 <= len(png) <= _MAX_PNG_BYTES or not png.startswith(_PNG_IHDR)
            or struct.unpack_from(">II", png, 16) != (facts["image_width"], facts["image_height"])):
        raise _Refused(503)
    return Response(png, media_type="image/png", headers=headers)


def _control(value) -> dict | None:
    if value is None:
        return None  # Explicitly checked; a missing field still fails the exchange.
    if not isinstance(value, dict) or not all(value[key] is None or _text(value[key])
                                              for key in ("role", "label", "identifier")):
        raise ValueError
    bounds = value.get("bounds")
    if (not isinstance(bounds, list) or len(bounds) != 4 or not all(_numeric(n, _PIXEL_LIMIT) for n in bounds)
            or bounds[2] <= 0 or bounds[3] <= 0):
        raise ValueError
    return {key: value[key] for key in ("role", "label", "identifier", "bounds")}


def _command_response(facts: dict, png: bytes | None, view: _View, command: dict) -> Response:
    ok, op = facts.get("ok"), command["op"]
    if (type(ok) is not bool or png is not None or facts.get("image", False) is not False
            or facts.get("session_id", view.session) != view.session):
        raise ValueError
    public: dict[str, Any] = {"ok": ok}
    if not ok:
        reason = facts.get("reason")
        public["reason"] = reason if isinstance(reason, str) and _REASON.fullmatch(reason) else "preview_unavailable"
    if "seq" in facts:
        if not _int_between(facts["seq"], 1, _SEQUENCE_LIMIT):
            raise ValueError
        public["seq"] = facts["seq"]
    if any(key in facts for key in ("input_held", "hold_generation", "input_pending")):
        public.update(_hold_fields(facts))
    if ok and op in {"take", "verify", "give"}:
        generation = public["hold_generation"]
        if (public["input_held"] is not (op != "give") or "input_pending" in public
                or (op in {"verify", "give"} and generation != command["hold_generation"])):
            raise ValueError
    if public.get("reason") == "stale_hold_generation" and (
            op not in {"give", "verify"} or public["hold_generation"] == command["hold_generation"]):
        raise ValueError
    if op == "locate":
        public["control"] = _control(facts["control"]) if ok else None
        if ok and public.get("seq") != command["seq"]:
            raise ValueError
        if ok and 'observation' in facts:
            observed = facts['observation']
            if (public['control'] is not None or not isinstance(observed, dict)
                    or not _int_between(observed.get('live_seq'), command['seq'], _SEQUENCE_LIMIT)
                    or not _int_between(observed.get('observed_at_ms'), 1, 2**53)):
                raise ValueError
            current = {'control': _control(observed['control']), 'live_seq': observed['live_seq'],
                       'observed_at_ms': observed['observed_at_ms']}
            if 'context_bounds' in observed:
                current['context_bounds'] = _control({'role': None, 'label': None, 'identifier': None,
                                                     'bounds': observed['context_bounds']})['bounds']
            public['observation'] = current
    return JSONResponse(public, headers=_HEADERS)


def _withheld() -> Response:
    """The window itself said that its pictures must go: the viewer drops them and the point on them."""
    return Response(status_code=503, headers={**_HEADERS, "X-Window-Preview-State": "withheld"})


def _exchange(root: Path, view: _View, command: dict | None) -> Response:
    headers = _HEADERS
    try:
        from ouroboros import window_preview as ipc

        root = root.resolve()
        actor = _live_actor(ipc, root, view)
        try:
            facts, png = ipc.pull(root, view.task_id, view.attempt, view.room, actor.pid, view.session, view.after,
                                  request=command)
        except (OSError, ValueError) as exc:
            facts, png = None, None  # One request; a lost control acknowledgement is not an unsent operation.
            if command is not None and isinstance(exc, ipc.Unanswered):
                headers = _UNCONFIRMED  # whatever the checks below still answer, the window may carry it out
        reason = facts.get("reason") if facts is not None and facts.get("ok") is False and png is None else None
        ended = reason in {"screen_recording_denied", "stream_stopped", "window_gone"}
        withheld = ended or reason == "screen_recording_unavailable"
        try:
            current = _live_actor(ipc, root, view, returned=True)
        except Exception as exc:
            # The return lost its proof: suppress the entire IPC result. A late refusal is only a delay, as an early
            # one is, unless the window itself said that its pictures must go.
            if withheld and exc.args != (409,):
                return _withheld()
            raise
        if not actor.matches(current):
            raise _Refused(409)
        if facts is None:
            raise _Refused(503)
        if ended:
            raise _Refused(409)
        if withheld:
            return _withheld()
        if command is None or command["op"] == "guide" and facts.get("ok") is True:
            return _frame_response(facts, png, view, command)
        return _command_response(facts, png, view, command)
    except _Refused as exc:
        return Response(status_code=exc.args[0], headers=headers)
    except Exception:
        return Response(status_code=503, headers=headers)


async def api_task_window_preview(request: Request) -> Response:
    if not _owner_browser(request):
        return Response(status_code=403, headers=_HEADERS)
    try:
        view = _view(request)
    except ValueError:
        return Response(status_code=403, headers=_HEADERS)
    if not authorized(view.ticket, view.task_id, view.attempt, view.room, view.session):
        return Response(status_code=403, headers=_HEADERS)
    try:
        command = await _command(request) if request.method == "POST" else None
    except (ValueError, RecursionError, ClientDisconnect):
        return Response(status_code=400, headers=_HEADERS)
    root = request_drive_root(request)
    key = (root, view.task_id, view.attempt, view.session)
    with _IN_FLIGHT_LOCK:
        if key in _IN_FLIGHT:
            return Response(status_code=503, headers=_HEADERS)
        _IN_FLIGHT.add(key)
    try:
        response = await run_sync_to_completion(_exchange, root, view, command)
        if _owner_browser(request):
            return response
        # A late refusal still says that the command left and got no whole answer.
        unconfirmed = response.headers.get("X-Window-Preview-State") == "unconfirmed"
        return Response(status_code=403, headers=_UNCONFIRMED if unconfirmed else _HEADERS)
    finally:
        with _IN_FLIGHT_LOCK:
            _IN_FLIGHT.remove(key)
