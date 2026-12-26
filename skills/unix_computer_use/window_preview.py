"""Private live previews of this worker's window sessions for the host's local gateway.

Every begun image session gets its own AF_UNIX listener at ``{prefix}.{session_id}`` (mode 0600, in a folder owned by
this user and closed to everyone else). Only the gateway process named by ``viewer_pid`` is answered; its PID is read
from the kernel before a byte of the request is. Sessions are watched side by side: each has its own listener, its
own requests and its own state, and a new session never ends another one's preview.

A request is either the 8-byte big-endian live floor or one compact ASCII JSON line ``{"op": ...}`` (``guide``,
``locate``, ``take``, ``verify``, ``give``, ``clear``). Live encodes the stream's held frame on the requesting thread or reuses
its encoding from frame(). Neither waits for the other's work or writes pixels to a file. Once a Live read is answered,
its thread may ask for one still picture of the window, so that a silent stream speaks again (``FrameStore.wake``).
The reply is one ASCII facts line of at most ``MAX_HEADER_BYTES`` and, when ``image`` is true, the PNG (at most
``MAX_PNG_BYTES``).

What the person sees beside the live view:

* ``guide`` -- the model's own mark (tool ``annotate``) on the exact ``frame()`` PNG it was served, by seq. It is dated:
  the live view never freezes for it, and its picture is that PNG, served on request with both its ages: of the
  picture itself, and of the last word that the window shows it.
* ``action`` -- where the model's latest action lands: ``seq`` names the frame its ``x``, ``y`` are pixels of, never
  moved onto another one, so a viewer draws it on that frame only and shows its label alone beside any other. A click
  is on the frame its token was served with; an Accessibility action on the frame still current on both sides
  of dispatch, using the window's own bounds even when covered. An action that cannot be placed so has ``seq``, ``x`` and
  ``y`` null: its label alone. Every action has its own ``number``, so a viewer tells two alike apart.
* ``input_held`` bars further input, ``input_pending`` awaits confirmation. The hold is in force the moment ``take`` is read, and ``take`` is
  answered ``ok`` only after the main thread, between two effects, has confirmed it: whatever was being sent has gone
  or stopped at its last check, every later check refuses (an in-flight program stops at its next step), its pointer
  is hidden and its click tokens are void. Every take gets a number no take had before, in this server or an earlier
  one (``handoff``). A call checks the one it was admitted under before each effect, so what ran when the person took
  over never resumes, even when given back at once; a call admitted after the give acts. The hold belongs to the
  application PID in this worker, including sibling windows and new sessions even when a process birth is unread.
  If the PID is reused, the hold still requires an explicit ``give``. This does not change the window identity checks
  or the stopping reason of any already reported call.
  A hold outlives this server. It is confirmed only once the file the host names could be opened to write it down, and
  the next server of the tool loop starts with it from there, under a new number. A file that is missing or cannot be
  read leaves doubt: every application counts as held until its own ``give``, here and, through the same file, in the
  servers after this one. None of this needs a preview address: a server nobody can watch keeps to the holds too.

``locate`` proves a point against the exact Live or Guide PNG sent to the viewer. Guide keeps the frame() bytes
and mapping even after the native stream advances. Two different images or mappings under one seq give
``frame_source_conflict``. A frame no longer kept gives ``stale_frame``. The main thread may name a control in
the selected frame or date a current observation only as proved by the window; no preview request sends input.
"""
from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import hmac
import json
import os
import re
import socket
import stat
import struct
import sys
import threading
import time
import zlib
from typing import Any, Callable, NamedTuple

MAX_HEADER_BYTES = 8192
MAX_PNG_BYTES = 5 * 1024 * 1024
MAX_REQUEST_BYTES = 256
MAX_LABEL = 80
REQUEST_S = 1.0  # the whole request must arrive within this
REPLY_S = 2.0  # writing one answer
TAKE_WAIT_S = 5.0  # how long a take waits for the main thread's confirmation before saying it is unconfirmed
LOCATE_WAIT_S = 4.0  # one locate: the Accessibility descent (macos_window_input.AX_BUDGET_S) and its pixel proof
ACTION_SHOW_S = 10.0  # how long the model's latest action stays marked on the live view
SERVED_KEEP = 4  # frames per session a locate may still name: the latest ones viewers were served
CONNECTIONS = 4  # requests in flight per session
REFRESH_S = 0.2  # at most this often a live request asks the main thread to take in what its run loop holds
_ACCEPT_S = 0.25
_SESSION_ID = re.compile(r"[0-9a-f]{32}")
_PNG_IHDR = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"
_HOLD_GENERATION_LIMIT = 2**53  # exclusive: exactly representable in the browser
_OPS = {  # op -> (required keys, optional keys) besides "op"
    "guide": ({"seq"}, set()),
    "locate": ({"seq", "x", "y"}, set()),
    "take": (set(), {"seq"}),
    "verify": ({"hold_generation"}, set()),
    "give": ({"hold_generation"}, {"seq"}),
    "clear": (set(), {"seq"}),
}
_LABEL_TEXT = r"[\u0000-\u001f\u007f-\u00a0\u00ad\u2000-\u200f\u2028-\u202f\u2060-\u206f\ufeff]"
_TIMEOUTS = (TimeoutError, socket.timeout)

ANNOTATE_TOOL = {
    "name": "annotate",
    "description": (
        "Show or clear your guide mark for the person watching one session's window. Show names the session_id and "
        "seq of the frame() PNG you were last served and integer pixel coordinates (x, y) from its top-left corner; "
        "the person sees your mark on that exact, dated PNG beside the live window, which keeps moving. A later show "
        "replaces it. Clear takes just action and session_id. Nothing is sent to the app."
    ),
    "inputSchema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["action", "session_id"],
        "properties": {
            "action": {"type": "string", "enum": ["show", "clear"]},
            "session_id": {"type": "string", "pattern": "^[0-9a-f]{32}$", "maxLength": 32},
            "seq": {"type": "integer", "minimum": 1},
            "x": {"type": "integer", "minimum": 0},
            "y": {"type": "integer", "minimum": 0},
            "label": {"type": "string", "maxLength": MAX_LABEL,
                      "description": "Single line of printable Unicode text (checked by str.isprintable).",
                      "not": {"pattern": _LABEL_TEXT}},
        },
        "if": {"properties": {"action": {"const": "show"}}},
        "then": {"required": ["seq", "x", "y"]},
        "else": {"maxProperties": 2},
    },
}


class Shown(NamedTuple):
    """One frame exactly as viewers were served it: what a ``locate`` on it is proved against."""
    seq: int
    discards: int | None
    epoch: int | None
    size: tuple[int, int]
    reported: dict
    png: bytes


class _Model(NamedTuple):
    """The model's actual frame() answer, dated by both of the stream's ages and local observation time."""

    shown: Shown
    age_ms: float  # of the picture's own sample
    confirmed_ms: float  # of the last word that the window showed it
    received_at: float


class _Served:
    """One seq offered to the viewer. Once two sources disagree, an in-flight lookup must see the conflict too."""

    def __init__(self, shown):
        self.shown = shown
        self.conflict = False


class _Feed:
    """One session's preview. Its mutable state is read and written under ``Preview._lock``."""

    def __init__(self, entry, listener, path):
        self.session_id, self.record = entry["session_id"], entry["record"]
        self.window_id, self.pid = entry["window_id"], entry["pid"]
        self.app, self.app_id, self.key = entry["app"], entry["app_id"], entry["hold_key"]
        self.store, self.crop, self.pool, self.encode_png = entry["store"], entry["crop"], entry["pool"], entry["png"]
        self.picture_permission = entry["picture_permission"]
        self.profile = entry.get("profile")
        self.wake = entry.get("wake")  # asks for a still picture after a Live answer, where that can be done
        self.listener, self.path = listener, path
        self.revoked = False
        self.picture_epoch = 0
        self.peers: set[socket.socket] = set()
        self.encoding = threading.Lock()  # serialize Live copies, never make the model wait for a viewer
        self.encoded: Shown | None = None  # only the producer's encoding, never an observed tool or Guide result
        self.served: collections.OrderedDict[int, _Served] = collections.OrderedDict()
        self.sent_guide: _Served | None = None  # still pointable after ordinary Live history rolls over
        self.model: _Model | None = None
        self.guide: tuple[dict, _Model] | None = None
        self.action: dict | None = None


class _Hold:
    """The person's hold on one application run: in force at once, confirmed once the main thread has let the run go
    (``cleared``) and the file for the next server could be opened to write it down (``kept``). Read and written under
    ``Preview._lock``; ``settled`` wakes a waiting take (cleared, failed or given back)."""

    def __init__(self, *, kept, cleared):
        self.kept, self.cleared = kept, cleared
        self.settled = threading.Event()
        if cleared:
            self.settled.set()
        self.checking = False  # a confirmation is being submitted to or run by the main thread

    @property
    def confirmed(self):
        return self.cleared and self.kept


def _config():
    if sys.platform != "darwin" and not sys.platform.startswith("linux"):
        return None
    try:
        raw = json.loads(os.environ.get("OUROBOROS_WINDOW_PREVIEW", "null"))
    except (ValueError, RecursionError):
        return None
    if not isinstance(raw, dict):
        return None
    prefix, pid = raw.get("prefix"), raw.get("viewer_pid")
    if (isinstance(prefix, str) and os.path.isabs(prefix) and os.path.normpath(prefix) == prefix
            and "\x00" not in prefix and type(pid) is int and 0 < pid < 2**31):
        return prefix, pid
    return None


def _read_holds(path):
    """What ``Preview._keep`` wrote -> ("held", the runs held) or, in doubt, ("free", the runs that are not); raises
    for anything else, a broken-off file included."""
    with open(path, encoding="ascii") as kept:
        state = json.load(kept)
    if not (isinstance(state, dict) and len(state) == 1):
        raise ValueError("not one list of holds")
    [(kind, keys)] = state.items()
    if not (kind in ("held", "free") and isinstance(keys, list) and all(
            isinstance(key, list) and key and all(type(part) in (str, int) for part in key) for key in keys)):
        raise ValueError("not a list of holds")
    return kind, [tuple(key) for key in keys]


def _peer_pid(peer):
    try:
        if sys.platform == "darwin":
            # Darwin <sys/un.h>: SOL_LOCAL = 0, LOCAL_PEERPID = 2, result is pid_t.
            return struct.unpack("i", peer.getsockopt(0, 2, struct.calcsize("i")))[0]
        if sys.platform.startswith("linux"):
            credentials = peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII"))
            return struct.unpack("iII", credentials)[0]
    except (OSError, AttributeError, struct.error):
        pass
    return None


def _refuse(reason, **extra):
    return {"ok": False, "image": False, "reason": reason, **extra}, None


def _label(text):
    """A label the viewer can show as one line: printable, at most ``MAX_LABEL`` characters."""
    if not isinstance(text, str):
        return ""
    clean = "".join(ch if ch.isprintable() else " " for ch in text)
    return " ".join(clean.split())[:MAX_LABEL]


def _png_size(png):
    if isinstance(png, bytes) and len(png) >= 24 and png.startswith(_PNG_IHDR):
        return struct.unpack("!II", png[16:24])
    return None


def png_rgb(png, size):
    """The RGB rows of a PNG this skill's encoder wrote (8-bit RGB, no interlace, filter 0 on every row), or None.

    Only our own frames are decoded: a viewer's ``locate`` is proved against the very bytes it was served."""
    width, height = size
    if _png_size(png) != (width, height) or png[24:29] != b"\x08\x02\x00\x00\x00":
        return None
    data, at = [], 8
    try:
        while at + 8 <= len(png):
            length, kind = struct.unpack("!I4s", png[at:at + 8])
            if kind == b"IDAT":
                data.append(png[at + 8:at + 8 + length])
            elif kind == b"IEND":
                break
            at += 12 + length
        raw = zlib.decompress(b"".join(data))
    except (zlib.error, struct.error):
        return None
    stride = 1 + 3 * width
    if len(raw) != stride * height or any(raw[row * stride] != 0 for row in range(height)):
        return None
    return b"".join(raw[row * stride + 1:(row + 1) * stride] for row in range(height))


def _control(control, size):
    """A control as the wire carries it: ``{role, label, identifier, bounds: [x, y, w, h]}``, names printable and
    bounded, the rectangle inside the frame of ``size`` -> that dict, or None."""
    if not isinstance(control, dict) or set(control) != {"role", "label", "identifier", "bounds"}:
        return None
    bounds = control["bounds"]
    if not (isinstance(bounds, list) and len(bounds) == 4 and all(type(v) is int for v in bounds)):
        return None
    x, y, width, height = bounds
    if not (0 <= x and 0 <= y and width > 0 and height > 0 and x + width <= size[0] and y + height <= size[1]):
        return None
    names = {}
    for key, limit in (("role", 64), ("label", 160), ("identifier", 128)):
        value = control[key]
        if value is not None and not isinstance(value, str):
            return None
        names[key] = value if value and len(value) <= limit and value.isprintable() else None
    return {**names, "bounds": [x, y, width, height]}


def _fit(facts):
    """Facts that fit the reply's header: what explains a locate (its candidates, then its evidence) gives way first."""
    for drop in ((), ("candidates",), ("candidates", "evidence")):
        trimmed = {key: value for key, value in facts.items() if key not in drop}
        try:
            size = len(json.dumps(trimmed, ensure_ascii=True, allow_nan=False, separators=(",", ":")))
        except (TypeError, ValueError):
            continue
        if size < MAX_HEADER_BYTES - 1:
            return trimmed
    return {"ok": False, "seq": facts.get("seq"), "reason": "preview_header_too_large", "control": None}


def _write(peer, facts, png):
    header = json.dumps(facts, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii") + b"\n"
    if len(header) > MAX_HEADER_BYTES:
        header, png = b'{"ok":false,"image":false,"reason":"preview_header_too_large"}\n', None
    peer.sendall(header)
    if png is not None:
        peer.sendall(png)


def _no_duplicates(pairs):
    keys = [key for key, _value in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key")
    return dict(pairs)


def _reject_constant(_name):
    raise ValueError("not a JSON number")


def parse_request(data: bytes):
    """One whole request -> ("live", floor), ("op", {...}) or None when it is neither.

    Exactly eight bytes are the live floor, whatever their first byte; anything else must be one ASCII JSON object
    line of a known op with its own integer fields, ending in its only newline."""
    if len(data) == 8:
        return "live", int.from_bytes(data, "big")
    if not (len(data) <= MAX_REQUEST_BYTES and data[:1] == b"{" and data.endswith(b"\n") and data.count(b"\n") == 1
            and data.isascii()):
        return None
    try:
        raw = json.loads(data.decode("ascii"), object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("op"), str) or raw["op"] not in _OPS:
        return None  # an op that is a list or an object is no op either
    required, optional = _OPS[raw["op"]]
    keys = set(raw) - {"op"}
    if not required <= keys or keys - required - optional:
        return None
    for key in keys:
        value = raw[key]
        limit = _HOLD_GENERATION_LIMIT if key == "hold_generation" else 2**63
        if type(value) is not int or not 0 <= value < limit or (key == "seq" and value < 1):
            return None
    return "op", raw


def _read_request(peer, deadline):
    """The request's bytes: read until the peer half-closes, a JSON line is complete or a floor is whole."""
    data = bytearray()
    ended = False
    while len(data) <= MAX_REQUEST_BYTES:
        if len(data) >= 8 and data[:1] != b"{":
            break  # a floor: whatever follows it decides below
        if data[:1] == b"{" and data.endswith(b"\n"):
            break
        left = deadline - time.monotonic()
        if left <= 0:
            break
        peer.settimeout(left)
        try:
            chunk = peer.recv(MAX_REQUEST_BYTES + 1 - len(data))
        except _TIMEOUTS:
            break
        if not chunk:
            ended = True
            break
        data.extend(chunk)
    if len(data) == 8 and not ended:
        # A client that keeps its end open sends nothing after its floor; a ninth byte voids it.
        peer.setblocking(False)
        try:
            if peer.recv(1, socket.MSG_PEEK):
                data.extend(b"?")
        except (BlockingIOError, InterruptedError):
            pass
        finally:
            peer.setblocking(True)
    return bytes(data)


class Preview:
    """The previews of one worker's window sessions (the module docstring's contract).

    ``observe``, ``check``, ``annotate`` and ``action`` run on the main thread; ``held``, ``handoff`` and ``close`` on
    any thread; the sockets are served by their own threads. ``main_call(work, heavy=..., wait=False)`` hands ``work``
    to the main thread and returns its future: a heavy job may read Accessibility or wait, so it never runs inside an
    effect's native wait."""

    def __init__(self, sessions, main_call, *, clock: Callable[[], float] = time.monotonic):
        self._sessions, self._main_call, self._clock = sessions, main_call, clock
        self._config = _config()
        self._lock = threading.Lock()
        self._feeds: dict[str, _Feed] = {}
        self._failed: set[str] = set()  # sessions whose listener could not be made: not retried
        self._holds: dict[Any, _Hold] = {}
        self._handoffs: dict[Any, int] = {}  # each application run's latest take: the number a call is admitted under
        # Numbers count on from the Mac's monotonic clock in microseconds. Every process reads the same one and it never
        # goes back, so a window server started later begins above every number that this one can have given.
        self._numbers = time.monotonic_ns() // 1000  # the latest one given to a hold (``_make``)
        self._actions = 0  # the number of the latest action, over every session
        self._closed = False
        self._refresh_pending = False
        self._refreshed = -1e18
        self._blank = False  # after an error in observe: no picture leaves until a later call was followed
        self._kept = os.environ.get("OUROBOROS_WINDOW_HOLDS")  # the file in which this loop's servers pass holds on
        self._free: set | None = None  # in doubt about that file: the runs given back since; every other one is held
        self._doubt_kept = False  # the file passes this doubt on: read from it, or opened since to write it down
        if self._kept is not None:
            self._recall()
            sessions.preview_hold = self.handoff  # a server that gets the file keeps to it, watched or not
        if self._config is not None:
            sessions.preview_frame = self._model_png

    # -- the main thread ----------------------------------------------------------------------------------------

    def observe(self, name, facts, png):
        """After each MCP call: follow the sessions and keep the exact frame() answer for a possible Guide."""
        received_at = self._clock()  # first: the Guide ages from the answer on, whatever this look takes
        self._reconcile()
        with self._lock:
            self._blank = False
        if name != "frame" or not isinstance(facts, dict) or facts.get("ok") is not True or facts.get("image") is not True:
            return
        session_id, seq = facts.get("session_id"), facts.get("seq")
        age = facts.get("frame_age_ms")
        confirmed = facts.get("confirmed_age_ms", age)  # a frame with nothing recorded confirms only itself
        size = (facts.get("image_width"), facts.get("image_height"))
        discards, epoch = facts.get("discards"), facts.get("mapping_epoch")
        reported = facts.get("stream_reported", {})
        if not (isinstance(reported, dict) and all(type(v) is int and 0 <= v < 2**63 for v in (discards, epoch))):
            discards = epoch = None
            reported = {}
        with self._lock:
            feed = self._feeds.get(session_id) if isinstance(session_id, str) else None
            if feed is None:
                return
            if not (type(seq) is int and seq > 0
                    and all(type(v) in (int, float) and -1e15 < v < 1e15 for v in (age, confirmed))
                    and all(type(v) is int and v > 0 for v in size) and isinstance(png, bytes)
                    and len(png) <= MAX_PNG_BYTES and _png_size(png) == size):
                feed.model = None
                return
            feed.model = _Model(Shown(seq, discards, epoch, size, dict(reported), png), float(age), float(confirmed),
                                received_at)

    def _model_png(self, record, frame, discards):
        """Share the preview encoding only while this exact session has a private listener. Otherwise use ImageIO."""
        with self._lock:
            feed = self._feeds.get(record["session_id"])
            if feed is None or feed.record is not record:
                return None
        # The input controller still needs the original snapshot; the encoder drops only its own buffer reference.
        shown, _problem = self._encode(feed, dict(frame), discards)
        return shown.png if shown is not None else None

    def check(self):
        """The main thread's idle look -> whether any preview is open."""
        self._reconcile()
        with self._lock:
            return bool(self._feeds)

    def action(self, session_id, place):
        """Mark where the model's action lands -> the mark, or None. ``place()`` gives it as ``{seq, x, y, label}``: the
        frame it was placed on and that frame's pixels, or ``seq``, ``x`` and ``y`` None when it could not be placed
        (its label alone is shown). It is asked only for a session someone may be watching (never under this object's
        lock) and only after a dispatch attempt. Main thread."""
        with self._lock:
            feed = self._feeds.get(session_id)
            if feed is None:
                return None
        marker = place() if callable(place) else place
        if not isinstance(marker, dict):
            return None
        seq, x, y, label = marker.get("seq"), marker.get("x"), marker.get("y"), _label(marker.get("label"))
        if not (type(seq) is int and 0 < seq < 2**63 and all(type(v) is int and 0 <= v < 2**31 for v in (x, y))):
            if not label:
                return None  # no place and no words: nothing to show
            seq = x = y = None
        mark = {"seq": seq, "x": x, "y": y, "label": label, "at": self._clock()}
        with self._lock:
            if self._feeds.get(session_id) is not feed:
                return None
            self._actions = mark["number"] = self._actions + 1  # two alike are two: a viewer shows each number once
            feed.action = mark
        return mark

    def annotate(self, raw):
        """The model's guide for one session's viewer: show it on a served frame() PNG, or clear it."""
        if not isinstance(raw, dict) or raw.get("action") not in ("show", "clear"):
            return _refuse("bad_option", error="Choose show or clear.")
        action, session_id = raw["action"], raw.get("session_id")
        if not isinstance(session_id, str) or not _SESSION_ID.fullmatch(session_id):
            return _refuse("bad_option", error="Use the session_id returned by begin.")
        if action == "clear":
            if set(raw) != {"action", "session_id"}:
                return _refuse("bad_option", error="Clear takes action and session_id.")
        else:
            seq, x, y = (raw.get(key) for key in ("seq", "x", "y"))
            label = raw.get("label", "")
            if (set(raw) - {"action", "session_id", "seq", "x", "y", "label"}
                    or any(type(value) is not int for value in (seq, x, y)) or seq < 1 or x < 0 or y < 0
                    or not isinstance(label, str) or len(label) > MAX_LABEL or not label.isprintable()):
                return _refuse("bad_option", error="Show takes integer seq, x and y and an optional plain-text label "
                                                   f"of up to {MAX_LABEL} characters.")
        self._reconcile()
        with self._lock:
            feed = self._feeds.get(session_id)
            if feed is None:
                return _refuse("preview_unavailable", error="This session has no private window preview.")
            if action == "clear":
                feed.guide = None
                return {"ok": True, "image": False, "session_id": session_id, "guide": None}, None
            model = feed.model
            if model is None or model.shown.seq != seq:
                return _refuse("stale_frame", error="Use the seq of the last frame PNG returned to you for this session.")
            width, height = model.shown.size
            if not (x < width and y < height):
                return _refuse("bad_option", error="The point must be within that PNG.")
            mark = {"seq": seq, "x": x, "y": y, "label": label}
            feed.guide = (mark, model)
        return {"ok": True, "image": False, "session_id": session_id, "seq": seq, "guide": dict(mark)}, None

    def _reconcile(self):
        """Open a preview for every eligible session and retire every other one. Main thread."""
        if self._config is None:
            return
        try:
            listed = self._sessions.preview_sessions()
        except Exception:  # noqa: BLE001 - nothing is known about the sessions: every preview is retired
            listed = []
        wanted = {entry.get("session_id"): entry for entry in listed if self._eligible(entry)}
        with self._lock:
            if self._closed:
                return
            for session_id, feed in list(self._feeds.items()):
                entry = wanted.get(session_id)
                if entry is None or entry["record"] is not feed.record:
                    self._revoke(feed)
            for session_id, entry in wanted.items():
                if session_id not in self._feeds and session_id not in self._failed:
                    self._start(entry)

    @staticmethod
    def _eligible(entry):
        if not isinstance(entry, dict):
            return False
        session_id = entry.get("session_id")
        return (isinstance(session_id, str) and _SESSION_ID.fullmatch(session_id) is not None
                and all(type(entry.get(key)) is int and 0 < entry[key] < 2**63 for key in ("window_id", "pid"))
                and isinstance(entry.get("app"), str) and entry.get("store") is not None
                and isinstance(entry.get("hold_key"), tuple)
                and all(callable(entry.get(key)) for key in ("crop", "png", "pool", "picture_permission")))

    def _start(self, entry):
        """Bind one session's listener (lock held: only syscalls, nothing waits)."""
        prefix, _viewer = self._config
        path = f"{prefix}.{entry['session_id']}"
        listener, bound = None, False
        try:
            parent = os.lstat(os.path.dirname(prefix))
            if not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.geteuid() or parent.st_mode & 0o077:
                raise PermissionError("the preview folder is not this user's private folder")
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener.bind(path)
            bound = True
            os.chmod(path, 0o600)
            listener.listen(CONNECTIONS)
            listener.settimeout(_ACCEPT_S)
            feed = _Feed(entry, listener, path)
            threading.Thread(target=self._listen, args=(feed,), name=f"window-preview-{entry['session_id'][:8]}",
                             daemon=True).start()
            self._feeds[feed.session_id] = feed
        except (OSError, RuntimeError, UnicodeError, ValueError):
            self._failed.add(entry["session_id"])
            if listener is not None:
                listener.close()
            if bound:
                with contextlib.suppress(OSError):
                    os.unlink(path)

    def _revoke(self, feed, *, spare=None):
        """Retire one preview (lock held): no answer leaves it again and its socket name is gone."""
        if feed.revoked:
            return
        feed.revoked = True
        if self._feeds.get(feed.session_id) is feed:
            del self._feeds[feed.session_id]
        self._forget_pictures(feed)
        with contextlib.suppress(OSError):
            feed.listener.close()
        for peer in list(feed.peers):
            if peer is not spare:
                with contextlib.suppress(OSError):
                    peer.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            os.unlink(feed.path)

    @staticmethod
    def _forget_pictures(feed):
        """Forget encoded and derived images, including outstanding reads of them. Caller holds the preview lock."""
        feed.picture_epoch += 1
        feed.served.clear()
        feed.encoded = feed.sent_guide = feed.model = feed.guide = feed.action = None

    def close(self):
        """Retire every preview for good; any thread. A take still waiting is answered at once (to nobody: its
        preview is retired), and every hold stays in force, so nothing acts on a held window while the worker ends."""
        with self._lock:
            self._closed = True
            for feed in list(self._feeds.values()):
                self._revoke(feed)
            for hold in self._holds.values():
                hold.settled.set()

    def after_error(self):
        """``observe`` failed, so its pictures are not to be trusted: every preview ends, except that a held application
        keeps its view, without pictures, for Give back. The next call may bring all of them back. -> the word for this
        call's answer: ``closed_after_error``, or ``blank_after_error`` while a view is kept. Main thread."""
        with self._lock:
            self._blank = True
            for feed in list(self._feeds.values()):
                if self._hold(feed.key) is not None:
                    self._forget_pictures(feed)
                else:
                    self._revoke(feed)
            return "blank_after_error" if self._feeds else "closed_after_error"

    # -- the person's hold ----------------------------------------------------------------------------------------

    def _recall(self):
        """Start with what the server this one replaces left. That process is gone, so nothing it was sending is still
        under way. The host made the file, so a missing one was lost: like one that cannot be read, it leaves doubt.
        That is written down at once, for the list which may still stand there is outdated by the first Give."""
        with self._lock:
            try:
                state, keys = _read_holds(self._kept)
            except (OSError, ValueError, RecursionError):
                self._free = set()
                self._keep()
                return
            if state == "free":
                self._free, self._doubt_kept = set(keys), True
                return
            for key in keys:
                self._make(key, kept=True)

    def _make(self, key, *, kept, cleared=True):
        """The one place that makes a hold and gives a number, above each one before it: a late Give fits only the hold
        it names. ``cleared``: nothing this server sends is under way there. Caller holds the lock."""
        self._numbers = self._handoffs[key] = self._numbers + 1
        hold = self._holds[key] = _Hold(kept=kept, cleared=cleared)
        return hold

    def _hold(self, key):
        """The hold on this application run, or None. Every look at one goes through here: in doubt, a run met for the
        first time is held, whoever asks first. Caller holds the lock."""
        if self._free is not None and key not in self._free and key not in self._holds:
            self._make(key, kept=self._doubt_kept)
        return self._holds.get(key)

    def _keep(self):
        """Write down in place what the next server needs, and tell the holds whether the file could be opened for it.
        From then on the old list is gone: the new one keeps every hold in force, and so does a broken-off one, which
        reads as doubt. Only where opening failed does the old list still stand, silent about what came since; a later
        write makes up for it. Caller holds the lock."""
        if self._kept is None:
            return
        state = {"held": list(self._holds)} if self._free is None else {"free": list(self._free)}
        try:
            kept = open(self._kept, "w", encoding="ascii", opener=lambda path, flags: os.open(path, flags, 0o600))
        except (OSError, ValueError):
            return
        with contextlib.suppress(OSError, TypeError, ValueError), kept:
            json.dump(state, kept)
        self._doubt_kept = True
        for hold in self._holds.values():
            hold.kept = True

    def held(self, key) -> bool:
        """Whether the person holds this application run (``WindowSessions._hold_key``). Any thread."""
        with self._lock:
            return self._hold(key) is not None

    def handoff(self, key) -> tuple[bool, int]:
        """(whether the person holds this application run, the number of its latest take, 0 before the first) in one
        read. A call admitted under one number stops before its next effect once the number is another. Any thread."""
        with self._lock:
            return self._hold(key) is not None, self._handoffs.get(key, 0)

    def _hold_facts(self, key):
        """One observation of the application run's hold and generation. Caller holds the lock."""
        hold = self._hold(key)
        facts = {"input_held": hold is not None, "hold_generation": self._handoffs.get(key, 0)}
        if hold is not None and not hold.confirmed:
            facts["input_pending"] = True
        return facts

    def _take(self, feed, *, expected_generation=None):
        """Take the application run, or confirm the named generation without creating a hold.

        The hold bars new effects and the take has its number immediately. It is confirmed once the main thread has said
        so between effects (``WindowSessions.preview_take``) and the file for the next server could be opened to write
        it down. An unconfirmed hold stays in force. A later explicit request tries again what is missing; requests for
        the same hold share a confirmation already in flight."""
        key = feed.key
        with self._lock:
            facts = self._hold_facts(key)
            if feed.revoked or self._closed:
                return {"ok": False, "reason": "preview_unavailable"}
            generation = facts["hold_generation"]
            if expected_generation is not None and expected_generation != generation:
                return {"ok": False, "reason": "stale_hold_generation", **facts}
            hold = self._hold(key)
            if hold is None:
                if expected_generation is not None:
                    return {"ok": False, "reason": "not_held", **facts}
                if self._numbers >= _HOLD_GENERATION_LIMIT - 1:
                    return {"ok": False, "reason": "hold_generation_exhausted", **facts}
                if self._free is not None:
                    self._free.discard(key)
                hold = self._make(key, kept=self._kept is None, cleared=False)
            if not hold.kept:
                self._keep()  # a new hold, or one whose own write could not open the file
            ask = not hold.cleared and not hold.checking
            if ask:
                hold.checking = True
                hold.settled.clear()
        if ask:
            def confirm(done):
                try:
                    took = not done.cancelled() and done.exception() is None and done.result() is True
                except Exception:  # noqa: BLE001
                    took = False
                with self._lock:
                    if self._hold(key) is hold:
                        hold.cleared = took
                        hold.checking = False
                        hold.settled.set()

            try:
                job = self._main_call(lambda: self._sessions.preview_take(key), heavy=False, wait=False)
            except Exception:  # noqa: BLE001 - a closing main thread confirms nothing; the hold stays
                job = None
            if job is None:
                with self._lock:
                    hold.checking = False
                    hold.settled.set()
            else:
                job.add_done_callback(confirm)
        hold.settled.wait(TAKE_WAIT_S)
        with self._lock:
            facts = self._hold_facts(key)
            if self._hold(key) is not hold:
                return {"ok": False, "reason": "given_back", **facts}
            if hold.confirmed:
                return {"ok": True, **facts}
            return {"ok": False, "reason": "take_unconfirmed", **facts}

    def _give(self, feed, expected_generation):
        """The person gives the application run back: a call admitted from now on acts (one admitted before the take
        has ended its effects for good). A preview retired meanwhile, or a worker closing, gives nothing back."""
        with self._lock:
            if feed.revoked or self._closed:
                return {"ok": False, "reason": "preview_unavailable"}
            facts = self._hold_facts(feed.key)
            if expected_generation != facts["hold_generation"]:
                return {"ok": False, "reason": "stale_hold_generation", **facts}
            hold = self._hold(feed.key)
            if hold is not None:
                del self._holds[feed.key]
                if self._free is not None:
                    self._free.add(feed.key)
                hold.settled.set()
                self._keep()  # it is free here whatever this does: an old list left standing errs on the person's side
            return {"ok": True, **self._hold_facts(feed.key)}

    # -- the sockets ------------------------------------------------------------------------------------------------

    def _listen(self, feed):
        viewer = self._config[1]
        try:
            while True:
                with self._lock:
                    if feed.revoked:
                        return
                try:
                    peer, _ = feed.listener.accept()
                except _TIMEOUTS:
                    continue
                if _peer_pid(peer) != viewer:
                    peer.close()
                    continue
                with self._lock:
                    admitted = not feed.revoked and len(feed.peers) < CONNECTIONS
                    if admitted:
                        feed.peers.add(peer)
                if not admitted:
                    with peer, contextlib.suppress(OSError):
                        peer.settimeout(REPLY_S)
                        _write(peer, *_refuse("preview_busy"))
                    continue
                try:
                    threading.Thread(target=self._serve, args=(feed, peer), daemon=True,
                                     name=f"window-preview-request-{feed.session_id[:8]}").start()
                except RuntimeError:
                    with self._lock:
                        feed.peers.discard(peer)
                    peer.close()
        except OSError:
            pass  # the listener was closed
        finally:
            with self._lock:
                if not feed.revoked:
                    self._revoke(feed)

    def _serve(self, feed, peer):
        live = False
        try:
            with peer:
                request = parse_request(_read_request(peer, time.monotonic() + REQUEST_S))
                peer.settimeout(REPLY_S)
                if request is None:
                    facts, png = _refuse("invalid_request")
                elif request[0] == "live" or request[1]["op"] in {"guide", "locate"}:
                    answer = self._picture_reply(feed, peer, *request)
                    if answer is None:
                        return
                    facts, png = answer
                else:
                    facts, png = self._command(feed, peer, request[1])
                with self._lock:
                    # A terminal picture reply may be the one that retired the feed while sparing this peer.
                    if feed.revoked and facts.get("reason") not in {
                            "stream_stopped", "window_gone", "screen_recording_denied"}:
                        return
                _write(peer, facts, png)
                live = request is not None and request[0] == "live"
        except OSError:
            pass  # the peer left or exceeded its deadline
        finally:
            with self._lock:
                feed.peers.discard(peer)
        if live and feed.wake is not None:  # answered and disconnected: neither a read nor an action waits for this
            with contextlib.suppress(Exception), feed.pool():
                feed.wake()

    def _picture_reply(self, feed, peer, kind, request):
        """Admit a prepared picture (or its derived facts) only at the delivery boundary, without locking I/O."""
        store = feed.store
        with store.cond, self._lock:
            if feed.revoked:
                return None
            epoch = feed.picture_epoch
            mapping = store.discards, store.mapping_epoch
            guide = feed.guide
        op = "live" if kind == "live" else request["op"]
        if op == "live":
            facts, shown = self._live(feed, request)
        elif op == "guide":
            facts, shown = self._guide(feed, request["seq"])
        else:
            facts, _ = self._command(feed, peer, request)
            shown = None
        # Empty/no-newer replies and a Point label may keep or convey previously captured information too.
        refused = feed.picture_permission()
        with store.cond, self._lock:
            if feed.revoked:
                return None
            if (stop := store.stop) is not None:
                self._revoke(feed, spare=peer)
                return _refuse(self._lost({"stop": stop}))
            if refused == "screen_recording_denied":
                self._revoke(feed, spare=peer)
                return _refuse(refused)
            if refused:
                self._forget_pictures(feed)
                return _refuse(refused)
            if epoch != feed.picture_epoch:
                return _refuse("screen_recording_unavailable")
            hold = self._hold_facts(feed.key)
            if op == "live" and hold["input_held"] and self._kept:
                # The loop keeps its random file name even if the file is lost. Link only the card's reminders.
                key = json.dumps(feed.key).encode("ascii")
                hold["hold_scope"] = hmac.digest(os.fsencode(self._kept), key, "sha256").hex()
            visible = {"session_id": feed.session_id, "app": feed.app[:256]}
            # Live names the mark in force now even when its picture is withheld: only a cleared mark goes unnamed.
            if op == "live" and feed.guide is not None:
                visible["guide"] = dict(feed.guide[0])
            # A locate answers for the frame it names: a new mapping takes that answer, a new mark does not.
            if (self._blank or mapping != (store.discards, store.mapping_epoch)
                    or (op != "locate" and guide is not feed.guide)):
                return _refuse("frame_withheld", **hold, **visible)
            if op == "live" and facts.get("reason") in {
                    "no_frame_yet", "frame_withheld", "encode_failed", "frame_too_large"}:
                facts.update(visible)
            facts.update(hold)
            if shown is None:
                return facts, None
            served = self._remember(feed, shown)
            if op == "guide":
                feed.sent_guide = served
            return facts, shown.png

    @staticmethod
    def _alive(peer):
        try:
            peer.send(b"")  # a zero-byte write tells a closed peer from one that half-closed and still reads
        except OSError:
            return False
        return True

    # -- answers ------------------------------------------------------------------------------------------------------

    def _frame_facts(self, feed, *, seq, size, age, confirmed, image, point=None):
        """The facts line of one frame answer. ``action`` is in the pixels of its own ``seq``: a viewer draws it on that
        frame only, and shows its label alone beside any other. ``age`` is the picture's own; ``confirmed`` is how long
        ago the capture last reported that the window shows it."""
        facts = {"ok": True, "image": image, "reason": "" if image else "no_newer_frame",
                 "session_id": feed.session_id, "window_id": feed.window_id, "app": feed.app[:256],
                 "seq": seq, "image_width": size[0], "image_height": size[1], "frame_age_ms": age,
                 "confirmed_age_ms": confirmed, "point": point}
        with self._lock:
            if feed.guide is not None:
                facts["guide"] = dict(feed.guide[0])
            action = feed.action
            if action is not None and self._clock() - action["at"] > ACTION_SHOW_S:
                feed.action = action = None
        if action is not None:
            facts["action"] = {key: action[key] for key in ("number", "seq", "x", "y", "label")}
        return facts

    @staticmethod
    def _lost(facts):
        stop = facts.get("stop") if isinstance(facts.get("stop"), dict) else {}
        reason = stop.get("reason")
        return reason if reason in {"window_gone", "screen_recording_denied"} else "stream_stopped"

    def _live(self, feed, floor):
        """The latest held frame, or no newer frame. Waiting viewers have not borrowed a native surface yet."""
        self._refresh()
        with feed.encoding:
            frame, facts = feed.store.snapshot()
            if facts["state"] != "live":
                return _refuse(self._lost(facts))
            if frame is None:
                return _refuse("frame_withheld" if facts.get("withheld") else "no_frame_yet")
            seq, size = frame["seq"], (frame["width"], frame["height"])
            age = facts.get("frame_age_ms")
            age = age if type(age) in (int, float) and 0 <= age < 2**53 else 0.0
            confirmed = frame.get("confirmed_age_ms", age)  # a frame with nothing recorded confirms only itself
            confirmed = confirmed if type(confirmed) in (int, float) and 0 <= confirmed < 2**53 else 0.0
            if seq <= floor:
                return self._frame_facts(feed, seq=seq, size=size, age=age, image=False, confirmed=confirmed), None
            shown, problem = self._encode(feed, frame, facts["discards"])
        if shown is None:
            return _refuse(problem)
        return self._frame_facts(feed, seq=seq, size=size, age=age, image=True, confirmed=confirmed), shown

    def _encode(self, feed, frame, discards):
        """One deterministic PNG from this snapshot; callers still own whether its image can be sent."""
        size = frame["width"], frame["height"]
        source = (frame["seq"], discards, frame["mapping_epoch"], size, dict(frame["reported"]))
        buffer = frame.pop("buffer")
        with self._lock:
            if feed.revoked:
                return None, "preview_unavailable"
            epoch = feed.picture_epoch
            cached = feed.encoded
            if cached is not None and cached[:-1] == source:
                return cached, ""
        try:
            with feed.pool():
                rgb = feed.crop(buffer, (0, 0, *size))
                profile = feed.profile(buffer) if feed.profile is not None else None
            buffer = None
            png = feed.encode_png(*size, rgb, profile=profile)
        except Exception:  # noqa: BLE001 - a failed optional encoding doesn't end the capture
            return None, "encode_failed"
        if len(png) > MAX_PNG_BYTES:
            return None, "frame_too_large"
        shown = Shown(*source, png)
        with self._lock:
            if feed.revoked:
                return None, "preview_unavailable"
            if epoch != feed.picture_epoch:
                return None, "screen_recording_unavailable"
            if feed.encoded is None or shown.seq >= feed.encoded.seq:
                feed.encoded = shown
        return shown, ""

    @staticmethod
    def _served_frame(feed, seq):
        """Address a recent image or the last Guide actually offered. Caller holds the preview lock."""
        guide = feed.sent_guide
        return guide if guide is not None and guide.shown.seq == seq else feed.served.get(seq)

    def _remember(self, feed, shown):
        """Record the image being sent. Conflicts survive cache eviction while the Guide or a lookup holds the record."""
        seq = shown.seq
        served = self._served_frame(feed, seq)
        if served is None:
            served = _Served(shown)
        elif served.shown != shown:
            served.conflict = True  # canonical encoding: any difference leaves two possible pictures for this seq
        feed.served[seq] = served
        feed.served.move_to_end(seq)
        if len(feed.served) > SERVED_KEEP:
            feed.served.popitem(last=False)
        return served

    def _refresh(self):
        """Let the main thread take in what its run loop holds (a stream's own end, a window gone), never waiting."""
        with self._lock:
            now = self._clock()
            if self._closed or self._refresh_pending or now - self._refreshed < REFRESH_S:
                return
            self._refresh_pending, self._refreshed = True, now

        def refresh():
            with self._lock:
                self._refresh_pending = False
            look = getattr(self._sessions, "preview_refresh", None)
            if look is not None:
                look()
            self._reconcile()

        try:
            self._main_call(refresh, heavy=True, wait=False)
        except Exception:  # noqa: BLE001 - a closing main thread takes nothing in
            with self._lock:
                self._refresh_pending = False

    def _command(self, feed, peer, request):
        op = request["op"]
        if op == "clear":
            with self._lock:
                if feed.revoked or self._closed:
                    return _refuse("preview_unavailable")
                facts = self._hold_facts(feed.key)
                guide = feed.guide
                if guide is not None and "seq" in request and guide[0]["seq"] != request["seq"]:
                    return _refuse("stale_guide", seq=guide[0]["seq"], **facts)
                feed.guide = None
            return {"ok": True, "image": False, **facts}, None
        if not self._alive(peer):
            return _refuse("preview_timeout")
        if op in ("take", "verify"):
            return {"image": False, **self._take(feed, expected_generation=request.get("hold_generation"))}, None
        if op == "give":
            return {"image": False, **self._give(feed, request["hold_generation"])}, None
        return {"image": False, **self._locate(feed, request["seq"], request["x"], request["y"])}, None

    def _guide(self, feed, seq):
        """The model's dated frame with its mark: the exact PNG it was served, with both its ages now."""
        with feed.store.cond, self._lock:
            if feed.revoked:
                return _refuse("preview_unavailable")
            if (stop := feed.store.stop) is not None:
                return _refuse(self._lost({"stop": stop}))
            if feed.guide is None:
                return _refuse("no_guide")
            mark, model = feed.guide
            if mark["seq"] != seq:
                return _refuse("stale_guide", seq=mark["seq"])
            shown = model.shown
        waited = max(0.0, self._clock() - model.received_at) * 1000
        age, confirmed = (round(max(0.0, past + waited), 1) for past in (model.age_ms, model.confirmed_ms))
        facts = self._frame_facts(feed, seq=seq, size=shown.size, age=age, confirmed=confirmed, image=True,
                                  point={"x": mark["x"], "y": mark["y"], "label": mark["label"]})
        return facts, shown

    def _locate(self, feed, seq, x, y):
        """The control a frame the viewer holds (a live frame it was served, or the guide's) shows at (x, y)."""
        def refused(reason):
            return {"ok": False, "reason": reason, "seq": seq, "control": None}

        with self._lock:
            epoch = feed.picture_epoch
            served = self._served_frame(feed, seq)
            problem = ("preview_unavailable" if feed.revoked else "stale_frame" if served is None
                       else "frame_source_conflict" if served.conflict else "")
        if problem:
            return refused(problem)
        shown = served.shown
        if shown.epoch is None:
            return refused("frame_unavailable")
        if not (x < shown.size[0] and y < shown.size[1]):
            return refused("point_outside_image")
        rgb = png_rgb(shown.png, shown.size)
        if rgb is None:
            return refused("frame_unavailable")
        ended = threading.Event()

        def cancelled():
            with self._lock:
                return ended.is_set() or feed.revoked or served.conflict or epoch != feed.picture_epoch

        job = None
        try:
            job = self._main_call(lambda: self._sessions.preview_locate(feed.session_id, feed.record, shown, rgb,
                                                                        (x, y), cancelled), heavy=True, wait=False)
            answer = job.result(LOCATE_WAIT_S)
        except concurrent.futures.TimeoutError:
            answer = {"ok": False, "reason": "locate_timeout"}
        except Exception:  # noqa: BLE001 - closed, cancelled or failed: no control is named
            answer = {"ok": False, "reason": "preview_unavailable"}
        finally:
            ended.set()  # a locate still running reads nothing more for an answer nobody waits for
            if job is not None:
                job.cancel()
        with self._lock:
            conflict = served.conflict
        if conflict:
            return refused("frame_source_conflict")
        if not isinstance(answer, dict):
            answer = {"ok": False, "reason": "preview_error"}
        raw_control = answer.get('control')
        control = _control(raw_control, shown.size)
        ok = answer.get('ok') is True and 'control' in answer and (raw_control is None or control is not None)
        observed = answer.get('observation')
        public_observation = None
        if ok and 'observation' in answer:
            ok = (control is None and isinstance(observed, dict) and 'control' in observed
                  and type(observed.get('live_seq')) is int and seq <= observed['live_seq'] < 2**63
                  and type(observed.get('observed_at_ms')) is int and 0 < observed['observed_at_ms'] < 2**53)
            if ok:
                current = _control(observed['control'], shown.size)
                ok = observed['control'] is None or current is not None
                public_observation = {'control': current, 'live_seq': observed['live_seq'],
                                      'observed_at_ms': observed['observed_at_ms']}
                if 'context_bounds' in observed:
                    region = _control({'role': None, 'label': None, 'identifier': None,
                                       'bounds': observed['context_bounds']}, shown.size)
                    ok = ok and region is not None
                    if region is not None:
                        public_observation['context_bounds'] = region['bounds']
        facts = {'ok': ok, 'seq': seq, 'input_held': self.held(feed.key), 'control': control if ok else None}
        if ok and public_observation is not None:
            facts['observation'] = public_observation
        if not ok:
            reason = answer.get("reason")
            facts["reason"] = (reason if isinstance(reason, str) and re.fullmatch(r"[a-z_]{1,64}", reason)
                               else "preview_error")
        evidence = answer.get("evidence")
        if isinstance(evidence, dict):
            facts["evidence"] = evidence
        candidates = answer.get("candidates")
        if not ok and isinstance(candidates, list):
            facts["candidates"] = [c for c in (_control(c, shown.size) for c in candidates[:4]) if c is not None]
        return _fit(facts)
