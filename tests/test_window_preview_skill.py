"""Private preview over real local sockets, with synthetic PNGs and no native window session."""
from __future__ import annotations

import importlib.util
import json
import os
import queue
import socket
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "skills/unix_computer_use/window_preview.py"
FIRST, SECOND = "1" * 32, "2" * 32
APP_ID = "com.apple.TextEdit"
pytestmark = pytest.mark.skipif(
    sys.platform not in {"darwin", "linux"} or not hasattr(socket, "AF_UNIX"),
    reason="requires Darwin or Linux Unix socket peer authentication",
)


def _png(width, height, value):
    def chunk(kind, body):
        return len(body).to_bytes(4, "big") + kind + body + zlib.crc32(kind + body).to_bytes(4, "big")

    ihdr = width.to_bytes(4, "big") + height.to_bytes(4, "big") + b"\x08\x02\x00\x00\x00"
    rows = (b"\x00" + bytes([value]) * width * 3) * height
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


class _Session:
    """Exposes only the passive API. Each model or viewer test runs on the test's main thread."""

    def __init__(self):
        self.owner = threading.get_ident()
        self.facts = {
            "ok": True, "state": "live", "app_id": APP_ID, "session_id": FIRST, "app": "Synthetic éditeur",
            "window": {"window_id": 7, "pid": 11, "title_at_begin": "private title"},
            "seq": 1, "image_width": 4, "image_height": 3, "frame_age_ms": 150,
            "discards": 0, "mapping_epoch": 1, "click_frame": "input token", "stream": {"private": True},
        }
        self.png = _png(4, 3, 1)
        self.floors = []

    def advance(self, *, size=(4, 3), **facts):
        self.facts.update(seq=self.facts["seq"] + 1, image_width=size[0], image_height=size[1], **facts)
        self.png = _png(*size, self.facts["seq"])

    def preview_frame(self, *, after_seq=0):
        assert threading.get_ident() == self.owner
        self.floors.append(after_seq)
        facts = self.facts.copy()
        if not facts["ok"]:
            return {**facts, "image": False}, None
        if after_seq >= facts["seq"]:
            return {**facts, "image": False, "reason": "no_newer_frame"}, None
        return {**facts, "image": True}, self.png


@pytest.fixture
def preview_module():
    spec = importlib.util.spec_from_file_location("test_window_preview_impl", MODULE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _Desk:
    def __init__(self, module, prefix):
        self.module, self.prefix = module, prefix
        self.sessions = _Session()
        self.jobs = queue.Queue()
        self.preview = module.Preview(self.sessions, self.main_call)

    def main_call(self, work):
        result = queue.Queue(maxsize=1)
        self.jobs.put((work, result))
        return result.get(timeout=2)

    def run_job(self):
        work, result = self.jobs.get(timeout=2)
        result.put(work())

    def path(self, session_id=FIRST):
        return f"{self.prefix}.{session_id}"

    def begin(self):
        self.preview.observe("begin", self.sessions.facts.copy(), None)

    def model_frame(self):
        self.preview.observe("frame", {**self.sessions.facts, "image": True}, self.sessions.png)

    def connect(self, session_id=FIRST):
        peer = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        peer.settimeout(2)
        try:
            peer.connect(self.path(session_id))
        except OSError:
            peer.close()
            raise
        return peer

    def poll(self, floor=0, session_id=FIRST):
        with self.connect(session_id) as peer:
            peer.sendall(floor.to_bytes(8, "big"))
            self.run_job()
            return _answer(peer)

    def show(self, **kwargs):
        raw = {"action": "show", "session_id": FIRST, "seq": 1, "x": 3, "y": 2, "label": "Café", **kwargs}
        answer, image = self.preview.annotate(raw)
        assert image is None
        return answer


def _answer(peer):
    with peer.makefile("rb") as wire:
        header = wire.readline()
        data = wire.read()
    if not header:
        return None, data
    assert header.endswith(b"\n") and len(header) <= 4096 and header.isascii()
    return json.loads(header), data


@pytest.fixture
def desk(preview_module, monkeypatch):
    # macOS has a 104-byte Unix socket address limit, and TMPDIR can be long.
    with tempfile.TemporaryDirectory(prefix="wp", dir="/tmp") as room:
        prefix = str(Path(room) / "s")
        monkeypatch.setenv("OUROBOROS_WINDOW_PREVIEW", json.dumps({"prefix": prefix, "viewer_pid": os.getpid()}))
        view = _Desk(preview_module, prefix)
        try:
            yield view
        finally:
            view.preview.close()


def test_native_peer_metadata_and_exact_png(desk):
    desk.begin()
    assert Path(desk.path()).is_socket()
    assert Path(desk.path()).stat().st_mode & 0o777 == 0o600
    facts, png = desk.poll()
    assert facts == {
        "ok": True, "image": True, "reason": "", "session_id": FIRST, "window_id": 7,
        "app": "Synthetic éditeur", "seq": 1, "image_width": 4, "image_height": 3, "frame_age_ms": 150, "point": None,
    }
    assert png == desk.sessions.png
    facts, png = desk.poll(1)
    assert facts["ok"] and not facts["image"] and facts["reason"] == "no_newer_frame"
    assert png == b""
    assert desk.sessions.floors == [2**63 - 1, 0, 2**63 - 1]
    assert list(Path(desk.prefix).parent.iterdir()) == [Path(desk.path())]


def test_wrong_or_unknown_peer_is_closed_before_reading_frames(desk, monkeypatch):
    desk.begin()
    real_peer_pid = desk.module._peer_pid
    for pid in (os.getpid() + 1, None):
        monkeypatch.setattr(desk.module, "_peer_pid", lambda peer, pid=pid: pid)
        with desk.connect() as peer:
            assert peer.recv(1) == b""
    monkeypatch.setattr(desk.module, "_peer_pid", real_peer_pid)
    assert desk.jobs.empty()
    assert desk.sessions.floors == []
    assert desk.poll()[0]["image"]


def test_kernel_pid_must_match_the_configured_viewer(desk, monkeypatch):
    monkeypatch.setenv("OUROBOROS_WINDOW_PREVIEW", json.dumps({
        "prefix": desk.prefix, "viewer_pid": os.getpid() + 1,
    }))
    wrong_viewer = _Desk(desk.module, desk.prefix)
    try:
        wrong_viewer.begin()
        with wrong_viewer.connect() as peer:
            assert peer.recv(1) == b""
        assert wrong_viewer.jobs.empty()
    finally:
        wrong_viewer.preview.close()


def test_binding_requires_host_configuration_private_directory_and_allowlisted_app(desk, monkeypatch):
    monkeypatch.delenv("OUROBOROS_WINDOW_PREVIEW")
    unconfigured = _Desk(desk.module, desk.prefix)
    try:
        unconfigured.begin()
        assert unconfigured.show()["reason"] == "preview_unavailable"
    finally:
        unconfigured.preview.close()
    desk.sessions.facts["app_id"] = "com.apple.Safari"
    desk.begin()
    assert not Path(desk.path()).exists()
    assert desk.show()["reason"] == "preview_unavailable"
    desk.sessions.facts["app_id"] = APP_ID
    parent = Path(desk.prefix).parent
    parent.chmod(0o755)
    try:
        desk.begin()
        assert not Path(desk.path()).exists()
    finally:
        parent.chmod(0o700)
    Path(desk.path()).write_bytes(b"occupied")
    desk.begin()
    assert desk.show()["reason"] == "preview_unavailable"
    assert Path(desk.path()).read_bytes() == b"occupied"


def test_annotate_schema_and_handler_agree_on_action_fields(desk):
    from jsonschema import Draft202012Validator

    schema = desk.module.ANNOTATE_TOOL['inputSchema']
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    desk.begin()
    desk.model_frame()
    clear = {'action': 'clear', 'session_id': FIRST}
    show = dict(clear, action='show', x=0, y=1, seq=1)
    for raw in (show, dict(show, label='Café · Поле 2'), clear):
        validator.validate(raw)
        assert desk.preview.annotate(raw)[0]['ok']
    invalid = [{k: v for k, v in show.items() if k != field} for field in ('seq', 'x', 'y')]
    invalid += [dict(clear, **{field: show[field]}) for field in ('seq', 'x', 'y')]
    invalid += [dict(clear, label='x'), dict(show, x=-1), dict(show, label='x\ny'),
                dict(show, label='end\n'), dict(show, label='\u202e'), dict(show, session_id=FIRST+'\n')]
    for raw in invalid:
        assert not validator.is_valid(raw), raw
        assert desk.preview.annotate(raw)[0]['reason'] == 'bad_option', raw


def test_marker_pins_only_model_served_pixels_even_after_a_newer_viewer_sequence(desk):
    desk.begin()
    assert desk.poll()[0]["image"]
    assert desk.show()["reason"] == "stale_frame"
    desk.model_frame()
    first_png = desk.sessions.png
    desk.sessions.advance()
    assert desk.poll()[0]["seq"] == 2
    shown = desk.show()
    point = {"x": 3, "y": 2, "label": "Café"}
    assert shown["ok"] and shown["point"] == point and shown["seq"] == 1
    desk.sessions.advance()  # a blinking caret or other same-size frame
    facts, png = desk.poll(2)
    assert facts["seq"] == 1 and facts["point"] == point and facts["frame_age_ms"] >= 150
    assert png == first_png
    facts, png = desk.poll(1)
    assert facts["seq"] == 1 and facts["point"] == point and not facts["image"] and png == b""
    cleared, maybe_png = desk.preview.annotate({"action": "clear", "session_id": FIRST})
    assert cleared["ok"] and cleared["point"] is None and maybe_png is None
    facts, png = desk.poll(1)
    assert facts["seq"] == 3 and facts["point"] is None and png == desk.sessions.png


@pytest.mark.parametrize("change", ["resize", "discards", "mapping_epoch", "withheld", "replacement", "expiry"])
def test_reference_invalidation(desk, monkeypatch, change):
    now = time.monotonic()
    clock = type("Clock", (), {"monotonic": lambda self: now})()
    monkeypatch.setattr(desk.module, "time", clock)
    desk.begin()
    desk.model_frame()
    assert desk.show()["ok"]
    if change == "resize":
        desk.sessions.advance(size=(3, 4))
    elif change in {"discards", "mapping_epoch"}:
        desk.sessions.advance(**{change: desk.sessions.facts[change] + 1})
    elif change == "withheld":
        desk.sessions.facts.update(ok=False, reason="frame_withheld")
        assert desk.poll()[0] == {"ok": False, "image": False, "reason": "frame_withheld"}
        desk.sessions.facts.update(ok=True, reason="")
        desk.sessions.advance()
    elif change == "replacement":
        desk.sessions.advance()
        desk.model_frame()
    else:
        now += desk.module.ANNOTATION_TTL_S - 1
        facts, _ = desk.poll(1)
        assert facts["point"] is not None and facts["frame_age_ms"] == 29150
        now += 1
    facts, _ = desk.poll()
    assert facts["point"] is None
    if change != "expiry":
        assert facts["seq"] == 2 and desk.show()["reason"] == "stale_frame"


@pytest.mark.parametrize("options", [
    {"x": True}, {"y": 0.5}, {"seq": True}, {"x": -1}, {"x": 4}, {"y": 3},
    {"label": "x" * 81}, {"label": "line\nbreak"}, {"label": None}, {"extra": 1},
])
def test_marker_schema_and_pixel_bounds(desk, options):
    desk.begin()
    desk.model_frame()
    assert desk.show(**options)["reason"] == "bad_option"
    assert desk.poll()[0]["point"] is None


@pytest.mark.parametrize("lost", ["window_gone", "stream_stopped", "no_session"])
def test_idle_check_revokes_lost_session(desk, lost):
    desk.begin()
    desk.model_frame()
    assert desk.show()["ok"]
    desk.sessions.facts.update(ok=False, reason=lost)
    assert desk.preview.check()
    assert not Path(desk.path()).exists()
    assert not desk.preview.check()
    assert desk.show()["reason"] == "preview_unavailable"


def test_release_replaces_listener_without_accepting_old_annotation(desk):
    desk.begin()
    desk.model_frame()
    assert desk.show()["ok"]
    desk.preview.observe("release", {"ok": False, "reason": "stop_unconfirmed"}, None)
    assert not Path(desk.path()).exists()
    desk.sessions.facts.update(session_id=SECOND)
    desk.begin()
    assert desk.show()["reason"] == "preview_unavailable"
    assert desk.show(session_id=SECOND)["reason"] == "stale_frame"
    assert desk.poll(session_id=SECOND)[0]["point"] is None
    desk.preview.close()
    desk.preview.close()
    desk.begin()
    assert not Path(desk.path(SECOND)).exists()


def test_close_does_not_wait_for_submitted_job_or_allow_its_late_encode(desk):
    desk.begin()
    with desk.connect() as peer:
        peer.sendall(bytes(8))
        work, result = desk.jobs.get(timeout=2)
        desk.preview.close()
        assert not Path(desk.path()).exists()
        try:
            assert peer.recv(1) == b""
        finally:
            result.put(work())
    assert desk.sessions.floors == []


def test_request_waiting_for_main_thread_past_deadline_never_reads_capture(desk, monkeypatch):
    now = time.monotonic()
    monkeypatch.setattr(desk.module, "time", type("Clock", (), {"monotonic": lambda self: now})())
    desk.begin()
    with desk.connect() as peer:
        peer.sendall(bytes(8))
        work, result = desk.jobs.get(timeout=2)
        now += 2
        result.put(work())
        assert peer.recv(1) == b""
    assert desk.sessions.floors == []


def test_half_close_completes_request_but_abandoned_poll_never_reads_capture(desk):
    desk.begin()
    with desk.connect() as peer:
        peer.sendall(bytes(8))
        peer.shutdown(socket.SHUT_WR)
        desk.run_job()
        assert _answer(peer)[1] == desk.sessions.png
    desk.sessions.floors.clear()
    with desk.connect() as peer:
        peer.sendall(bytes(8))
        work, result = desk.jobs.get(timeout=2)
    result.put(work())
    assert desk.sessions.floors == []


def test_extra_request_bytes_and_oversized_images_are_refused(desk):
    desk.begin()
    with desk.connect() as peer:
        peer.sendall(bytes(9))
        facts, png = _answer(peer)
    assert facts["reason"] == "invalid_request" and png == b""
    assert desk.jobs.empty()
    desk.sessions.png += b"x" * desk.module.MAX_PNG_BYTES
    facts, png = desk.poll()
    assert facts == {"ok": False, "image": False, "reason": "frame_too_large"}
    assert png == b""
