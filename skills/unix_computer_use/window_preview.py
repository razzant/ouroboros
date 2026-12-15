"""Ephemeral, one-window preview for the host's local gateway.

Only the window-session main thread reads capture state or changes an annotation.
The socket thread handles one peer-checked request at a time and never sends input.
An annotation pins the exact last MCP frame for up to 30 seconds.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import socket
import stat
import struct
import sys
import threading
import time
from typing import Any, NamedTuple

SUPPORTED_APPS = frozenset({
    "com.apple.TextEdit", "com.apple.Preview", "com.apple.calculator",
    "com.apple.Notes", "com.apple.finder", "com.tinyspeck.slackmacgap",
})
MAX_HEADER_BYTES = 4096
MAX_PNG_BYTES = 5 * 1024 * 1024
ANNOTATION_TTL_S = 30
_REQUEST_S = 1.0
_METADATA_ONLY = 2**63 - 1
_SESSION_ID = re.compile(r"[0-9a-f]{32}")
_LOST = frozenset({"window_gone", "stream_stopped", "stop_unconfirmed", "no_session"})
_UNREADABLE = frozenset({"frame_withheld", "window_lookup_unavailable", "no_frame_yet"})
_FRAME_REASONS = _LOST | _UNREADABLE | {"encode_failed", "cancelled"}
_PNG_IHDR = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"

ANNOTATE_TOOL = {
    "name": "annotate",
    "description": (
        "Show or clear a viewer-only marker. Show requires the session_id and seq of the last frame() PNG "
        "and integer PNG pixel coordinates (x, y) from its top-left corner. The exact frame is pinned for "
        "up to 30 seconds. Clear takes just action and session_id. Nothing is sent to the app."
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
            "label": {"type": "string", "maxLength": 80,
                      "description": "Single line of printable Unicode text (checked by str.isprintable).",
                      "not": {"pattern": r"[\u0000-\u001f\u007f-\u00a0\u00ad\u2000-\u200f\u2028-\u202f\u2060-\u206f\ufeff]"}},
        },
        "if": {"properties": {"action": {"const": "show"}}},
        "then": {"required": ["seq", "x", "y"]},
        "else": {"maxProperties": 2},
    },
}


class _Frame(NamedTuple):
    seq: int
    size: tuple[int, int]
    validity: tuple[Any, Any]
    age_ms: float
    received_at: float
    png: bytes


class _Feed:
    def __init__(self, listener, path, session_id, app_id, window_id, pid):
        self.listener, self.path = listener, path
        self.session_id, self.app_id = session_id, app_id
        self.window_id, self.pid = window_id, pid
        self.peer: socket.socket | None = None
        self.frame: _Frame | None = None
        self.point: dict | None = None
        self.expires = 0.0

    def matches(self, facts):
        window = facts.get("window")
        return (facts.get("session_id") == self.session_id and facts.get("app_id") == self.app_id
                and isinstance(window, dict) and window.get("window_id") == self.window_id
                and window.get("pid") == self.pid)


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


def _refuse(reason, error=None):
    facts = {"ok": False, "image": False, "reason": reason}
    if error is not None:
        facts["error"] = error
    return facts, None


def _size(facts):
    return facts.get("image_width"), facts.get("image_height")


def _validity(facts):
    return facts.get("discards"), facts.get("mapping_epoch")


def _png_matches(png, size):
    return (isinstance(png, bytes) and 24 <= len(png) <= MAX_PNG_BYTES and png.startswith(_PNG_IHDR)
            and struct.unpack("!II", png[16:24]) == size)


def _write(peer, facts, png):
    header = json.dumps(facts, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii") + b"\n"
    if len(header) > MAX_HEADER_BYTES:
        header = b'{"ok":false,"image":false,"reason":"preview_header_too_large"}\n'
        png = None
    peer.sendall(header)
    if png is not None:
        peer.sendall(png)


class Preview:
    """Observe MCP results on the main thread and serve private AF_UNIX polls."""

    def __init__(self, sessions, main_call):
        self._sessions, self._main_call = sessions, main_call
        self._config = _config()
        self._lock = threading.Lock()
        self._job = threading.Lock()
        self._feed: _Feed | None = None
        self._closed = False

    def observe(self, name, facts, png):
        """Observe the actual MCP result, counting only successful frame PNGs."""
        with self._lock:
            if self._closed:
                return
            if name == "begin" and facts.get("ok") is True and self._feed is None:
                self._start(facts)
                return
            feed = self._feed
            if feed is None:
                return
            if ((name == "release" and facts.get("ok") is True)
                    or facts.get("reason") in _LOST or facts.get("state") == "stopped"):
                self._revoke()
            elif name == "frame":
                self._observe_frame(feed, facts, png)

    def _start(self, facts):
        if self._config is None:
            return
        session_id, app_id, window = facts.get("session_id"), facts.get("app_id"), facts.get("window")
        if (not isinstance(session_id, str) or not _SESSION_ID.fullmatch(session_id)
                or not isinstance(app_id, str) or app_id not in SUPPORTED_APPS or not isinstance(window, dict)):
            return
        window_id, pid = window.get("window_id"), window.get("pid")
        if any(type(value) is not int or value <= 0 for value in (window_id, pid)):
            return
        prefix, _viewer_pid = self._config
        path = f"{prefix}.{session_id}"
        listener = None
        bound = False
        try:
            parent = os.lstat(os.path.dirname(prefix))
            if not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.geteuid() or parent.st_mode & 0o077:
                return
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener.bind(path)
            bound = True
            os.chmod(path, 0o600)
            listener.listen(0)
            listener.settimeout(0.25)
            feed = _Feed(listener, path, session_id, app_id, window_id, pid)
            self._feed = feed
            threading.Thread(target=self._listen, args=(feed,), name="window-preview", daemon=True).start()
        except (OSError, RuntimeError, UnicodeError, ValueError):
            self._feed = None
            if listener is not None:
                listener.close()
            if bound:
                with contextlib.suppress(OSError):
                    os.unlink(path)

    @staticmethod
    def _observe_frame(feed, facts, png):
        if facts.get("session_id") != feed.session_id:
            return
        if (facts.get("reason") in _UNREADABLE
                or (feed.frame is not None and facts.get("ok") is True
                    and (feed.frame.size != _size(facts) or feed.frame.validity != _validity(facts)))):
            feed.frame = feed.point = None
        if facts.get("ok") is not True or facts.get("image") is not True or png is None:
            return
        # A later model frame replaces the entire reference, including the marker.
        feed.frame = feed.point = None
        seq, size, age = facts.get("seq"), _size(facts), facts.get("frame_age_ms")
        if (type(seq) is int and seq > 0 and type(age) in (int, float) and -1e15 < age < 1e15
                and all(type(value) is int and value > 0 for value in size) and _png_matches(png, size)):
            feed.frame = _Frame(seq, size, _validity(facts), age, time.monotonic(), png)

    def _revoke(self):
        """Caller holds the lock. Retire custody without waiting for a thread."""
        feed, self._feed = self._feed, None
        if feed is None:
            return
        feed.frame = feed.point = None
        feed.listener.close()
        if feed.peer is not None:
            with contextlib.suppress(OSError):
                feed.peer.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            os.unlink(feed.path)

    def close(self):
        """Close admission and revoke the socket. May run off the main thread."""
        with self._lock:
            self._closed = True
            self._revoke()

    def check(self):
        """Main-thread idle hook. Return whether a bound preview handled the look."""
        with self._lock:
            feed = self._feed
        if feed is None:
            return False
        self._metadata(feed)
        return True

    def _listen(self, feed):
        try:
            while True:
                with self._lock:
                    if self._feed is not feed:
                        return
                try:
                    peer, _ = feed.listener.accept()
                except TimeoutError:
                    continue
                with peer:
                    with self._lock:
                        if self._feed is not feed:
                            return
                        feed.peer = peer
                    try:
                        self._request(feed, peer)
                    except OSError:
                        pass  # the peer left or exceeded the socket deadline
                    finally:
                        with self._lock:
                            feed.peer = None
        except OSError:
            pass  # the listener closed
        finally:
            with self._lock:
                if self._feed is feed:
                    self._revoke()

    def _request(self, feed, peer):
        if _peer_pid(peer) != self._config[1]:
            return
        deadline = time.monotonic() + _REQUEST_S
        raw = bytearray()
        while len(raw) < 8:
            peer.settimeout(max(0, deadline - time.monotonic()))
            chunk = peer.recv(9 - len(raw))
            if not chunk:
                return
            raw.extend(chunk)
        peer.setblocking(False)
        extra = b""
        with contextlib.suppress(BlockingIOError):
            extra = peer.recv(1, socket.MSG_PEEK)
        if len(raw) != 8 or extra:
            _write(peer, *_refuse("invalid_request"))
            return
        floor = int.from_bytes(raw, "big")

        def current():
            if time.monotonic() >= deadline:
                return False
            try:
                # A zero-byte write distinguishes a closed peer from a peer
                # that half-closed its request and is still reading the reply.
                peer.send(b"")
            except OSError:
                return False
            return True

        if not current():
            return
        if not self._job.acquire(blocking=False):
            answer = _refuse("preview_busy")
        else:
            try:
                answer = self._main_call(lambda: self._read(feed, floor, current))
            except Exception:
                answer = _refuse("preview_error")
            finally:
                self._job.release()

        with self._lock:
            if self._feed is not feed:
                return
        remaining = deadline - time.monotonic()
        if remaining > 0:
            peer.settimeout(remaining)
            facts, png = answer
            if facts.get("reason") == "cancelled":
                facts, png = _refuse("cancelled")  # discard main-thread admission diagnostics
            _write(peer, facts, png)

    def _metadata(self, feed):
        facts, _ = self._sessions.preview_frame(after_seq=_METADATA_ONLY)
        with self._lock:
            if self._feed is not feed:
                return _refuse("preview_unavailable")[0]
            reason = facts.get("reason")
            if reason in _LOST or facts.get("state") == "stopped":
                self._revoke()
            elif reason != "cancelled" and reason not in _UNREADABLE and not feed.matches(facts):
                self._revoke()
                return _refuse("preview_unavailable")[0]
            elif (facts.get("ok") is not True or (feed.frame is not None
                  and (feed.frame.size != _size(facts) or feed.frame.validity != _validity(facts)))):
                feed.frame = feed.point = None
            elif feed.point is not None and time.monotonic() >= feed.expires:
                feed.point = None
        return facts

    def _read(self, feed, floor, current):
        with self._lock:
            if self._feed is not feed or not current():
                return _refuse("preview_unavailable")
        facts = self._metadata(feed)
        if facts.get("ok") is not True:
            reason = facts.get("reason")
            return _refuse(reason if reason in _FRAME_REASONS else "preview_unavailable")
        with self._lock:
            if self._feed is not feed or not current():
                return _refuse("preview_unavailable")
            point, frame = feed.point, feed.frame
        if point is not None and frame is not None:
            age = frame.age_ms + (time.monotonic() - frame.received_at) * 1000
            facts = {**facts, "seq": frame.seq, "frame_age_ms": round(age, 1)}
            png = frame.png if floor != frame.seq else None
            return self._reply(feed, facts, png, point)
        if facts["seq"] <= floor:
            return self._reply(feed, facts, None)
        if not current():
            return _refuse("preview_timeout")
        facts, png = self._sessions.preview_frame(after_seq=floor)
        if facts.get("ok") is not True:
            reason = facts.get("reason")
            with self._lock:
                if self._feed is feed:
                    if reason in _LOST or facts.get("state") == "stopped":
                        self._revoke()
                    elif reason in _UNREADABLE:
                        feed.frame = feed.point = None
            return _refuse(reason if reason in _FRAME_REASONS else "preview_error")
        if not feed.matches(facts):
            with self._lock:
                if self._feed is feed:
                    self._revoke()
            return _refuse("preview_unavailable")
        return self._reply(feed, facts, png if facts.get("image") is True else None)

    @staticmethod
    def _reply(feed, facts, png, point=None):
        app, seq, age = facts.get("app"), facts.get("seq"), facts.get("frame_age_ms")
        width, height = _size(facts)
        if (not isinstance(app, str) or type(age) not in (int, float) or not -1e15 < age < 1e15
                or any(type(value) is not int or value < 1 for value in (seq, width, height))):
            return _refuse("invalid_frame")
        if png is not None and not _png_matches(png, _size(facts)):
            return _refuse("frame_too_large" if isinstance(png, bytes) and len(png) > MAX_PNG_BYTES else "invalid_frame")
        return {
            "ok": True, "image": png is not None, "reason": "" if png is not None else "no_newer_frame",
            "session_id": feed.session_id, "window_id": feed.window_id, "app": app, "point": point,
            "seq": seq, "image_width": width, "image_height": height, "frame_age_ms": age,
        }, png

    def annotate(self, raw):
        """Show a point against a model-served PNG or clear it, on the main thread."""
        if not isinstance(raw, dict) or raw.get("action") not in ("show", "clear"):
            return _refuse("bad_option", "Choose show or clear.")
        action, session_id = raw["action"], raw.get("session_id")
        if not isinstance(session_id, str) or not _SESSION_ID.fullmatch(session_id):
            return _refuse("bad_option", "Use the session_id returned by begin.")
        if action == "clear":
            if set(raw) != {"action", "session_id"}:
                return _refuse("bad_option", "Clear takes action and session_id.")
        else:
            seq, x, y = (raw.get(key) for key in ("seq", "x", "y"))
            label = raw.get("label", "")
            if (set(raw) - {"action", "session_id", "seq", "x", "y", "label"}
                    or any(type(value) is not int for value in (seq, x, y))
                    or seq < 1 or x < 0 or y < 0 or not isinstance(label, str) or len(label) > 80 or not label.isprintable()):
                return _refuse("bad_option", "Show takes integer seq, x and y and an optional plain-text label "
                               "of up to 80 characters.")
        with self._lock:
            feed = self._feed
            if feed is None or feed.session_id != session_id:
                return _refuse("preview_unavailable", "This session has no private window preview.")
            if action == "clear":
                feed.point = None
                return {"ok": True, "image": False, "session_id": session_id, "point": None}, None
        facts = self._metadata(feed)
        with self._lock:
            if self._feed is not feed or facts.get("ok") is not True:
                return _refuse("preview_unavailable", "The window preview is unavailable.")
            frame = feed.frame
            if frame is None or frame.seq != seq:
                return _refuse("stale_frame", "Use the seq from the last frame PNG returned to you.")
            if not (0 <= x < frame.size[0] and 0 <= y < frame.size[1]):
                return _refuse("bad_option", "The point must be within the PNG.")
            point = feed.point = {"x": x, "y": y, "label": label}
            feed.expires = time.monotonic() + ANNOTATION_TTL_S
            return {"ok": True, "image": False, "session_id": session_id, "seq": seq, "point": dict(point)}, None
