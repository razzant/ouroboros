"""Window 326daa12: what its owner is answered, and what a Take leaves of an action planned before it.

Real: the desktop ticket, ``gateway._exchange`` with its check of the skill's offer, the wire's bytes, the skill's
``Preview``, and ``WindowSessions`` acting under its hold. Synthetic: the Window's clock, the pictures, the socket, the
worker's main thread, the host's records (worker, room, Stop, skill) and the Accessibility tree. No socket is opened.
"""
from __future__ import annotations

import asyncio
import errno
import io
import json
import threading
import time
import zlib
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ouroboros import (
    config,
    execution_domain,
    mcp_client,
    mcp_task_session,
    preview_ticket,
    skill_install_record,
    skill_mcp,
)
from ouroboros import window_preview as ipc
from ouroboros.gateway import window_preview as gateway
from ouroboros.settings_integrity import SettingsDocumentUnknown
from tests._unix_window_fakes import SKILL, FakeAX, _load

producer = _load("window_326daa12_producer", SKILL / "window_preview.py")
server = _load("window_326daa12_server", SKILL / "window_session_server.py")
TASK, ATTEMPT, ROOM, SESSION = "0123456789abcdef", 2, 41, "a" * 32
MARK, SAVE, SEND = {"x": 3, "y": 2, "label": "Save"}, ("save", "AXPress"), ("send", "AXPress")
TAKEN = {"ok": True, "input_held": True, "hold_generation": 1}
GIVEN = {**TAKEN, "input_held": False}
UNSURE = {**TAKEN, "ok": False, "reason": "take_unconfirmed", "input_pending": True}
NOT_HELD = {**GIVEN, "ok": False, "reason": "not_held", "hold_generation": 0}
SEEN = {"ok": True, "image": True, "session_id": SESSION, "image_width": 6, "image_height": 4, "frame_age_ms": 40.0,
        "discards": 0, "mapping_epoch": 1}
RED, BLUE = (b"\x89PNG\r\n\x1a\n" + b"".join(
    len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")
    for kind, data in ((b"IHDR", bytes((0, 0, 0, 6, 0, 0, 0, 4, 8, 2, 0, 0, 0))),
                       (b"IDAT", zlib.compress((b"\0" + rgb * 6) * 4)), (b"IEND", b"")))
    for rgb in (b"\xff\0\0", b"\0\0\xff"))


class Window:
    """The owner's Window on one session: every answer crosses the real ticket, gateway, wire and producer. Its server
    started when the Mac's clock read ``started`` nanoseconds, so at 0 its takes are 1, 2, 3."""

    def __init__(self, monkeypatch, sessions=None, key=("app", 11), started=0):
        self.now, self.seq, self.png, self.confirms, self.meanwhile = 1000.0, 7, RED, True, lambda: None
        self.started, self.screen_recording = started, lambda: "granted"
        owner = server.load_stream().WindowSessions._picture_permission
        grant_reader = SimpleNamespace(_bridge=SimpleNamespace(screen_recording=lambda: self.screen_recording()))
        store = SimpleNamespace(cond=nullcontext(), stop=None, discards=0, mapping_epoch=1)
        store.end = lambda reason, *, by: setattr(store, "stop", {"reason": reason, "by": by})
        store.snapshot = lambda: ({"seq": self.seq, "width": 6, "height": 4, "mapping_epoch": 1, "reported": {},
                                   "buffer": self.png},
                                  {"state": "live" if store.stop is None else "ended", "stop": store.stop,
                                   "discards": 0, "frame_age_ms": 12.5})
        entry = {"session_id": SESSION, "record": {}, "window_id": 39, "pid": 11, "app": "Notes", "app_id": "notes",
                 "hold_key": key, "store": store, "pool": nullcontext, "crop": lambda buffer, box: buffer,
                 "png": lambda width, height, rgb, profile: rgb,
                 "picture_permission": lambda: owner(grant_reader, {"store": store})}
        self.skill = SimpleNamespace(id="desk", skill="desk", skill_revision="1", skill_error="", window_preview=True,
                                     enabled=True, transport="stdio", task_session=True, allowed_tools=())
        skills = MagicMock(is_enabled=lambda: True, server_ids=lambda: ["desk"], server_config=lambda name: self.skill)
        monkeypatch.delenv(ipc.PREVIEW_ENV, raising=False)
        monkeypatch.setattr("socket.socket", lambda *kind, **options: pytest.fail("a socket was opened"))
        for module, name, value in (
                (preview_ticket, "time", SimpleNamespace(monotonic=lambda: self.now)), (preview_ticket, "_grants", []),
                (producer, "time", SimpleNamespace(monotonic=producer.time.monotonic,
                                                   monotonic_ns=lambda: self.started)),
                (producer, "TAKE_WAIT_S", 0), (ipc, "pull", self.pull), (ipc, "_private", lambda folder: True),
                (ipc, "sys", SimpleNamespace(platform="darwin")), (ipc, "directory", lambda root: ipc.Path("memory")),
                (ipc, "_socket_file", lambda path: True), (ipc, "_current_config", lambda root, name: self.skill),
                (ipc, "task_origin", lambda task: ipc.PreviewOrigin(owner_surface=True, presence_bound=False)),
                (mcp_client, "get_manager", lambda: skills), (mcp_task_session, "session_identity", lambda cfg: cfg.id),
                (gateway, "_queue_actor", lambda root, view: (gateway._Actor(None, None, 4242, "one"), {}, TASK, {})),
                (gateway, "_require_current", lambda *_: None), (gateway.work_stop, "current_stop", lambda *_: None)):
            monkeypatch.setattr(module, name, value)
        self.preview = producer.Preview(sessions, self.main_call, clock=lambda: self.now)
        self.feed = self.preview._feeds[SESSION] = producer._Feed(entry, MagicMock(), "")

    def main_call(self, work, *, heavy, wait):
        job = Future()
        if self.confirms and not heavy:
            job.set_result(work())
        return job

    def pull(self, *view, request=None):
        """The private exchange without its socket: the wire's own bytes through the producer's own handler."""
        inbox, answer = io.BytesIO(ipc._request_bytes(view[-1], request)), bytearray()
        self.preview._serve(self.feed, MagicMock(recv=lambda size, flags=0: inbox.read(size), sendall=answer.extend))
        self.meanwhile()
        return ipc._read_reply(MagicMock(recv=io.BytesIO(answer).read), float("inf"))

    def ask(self, command=None, *, after=0, room=ROOM, session=SESSION):
        page = SimpleNamespace(window=SimpleNamespace(get_current_url=lambda: "http://127.0.0.1:8765/"))
        pipe = 8765, lambda line: preview_ticket.receive(line.split()[1]) is None
        shell = SimpleNamespace(_private_pipe=lambda: pipe, _background=page)
        ticket = preview_ticket.issue(shell, TASK, ATTEMPT, room, session)
        return gateway._exchange(MagicMock(), gateway._View(TASK, ATTEMPT, ROOM, SESSION, after, ticket), command)

    def control(self, op, generation=None):
        command = {"op": op}
        if generation is not None:
            command["hold_generation"] = generation
        return json.loads(self.ask(command).body)


def test_live_and_guide_each_carry_their_own_sequence_and_bytes(monkeypatch):
    """The next frame has the same size: dimensions alone cannot distinguish the two pictures."""
    window = Window(monkeypatch)
    first = window.ask()
    window.preview.observe("frame", {**SEEN, "seq": 7}, RED)
    assert window.preview.annotate({"action": "show", "session_id": SESSION, "seq": 7, **MARK})[0]["ok"] is True
    window.seq, window.png, window.now = 8, BLUE, window.now + 2
    window.preview.observe("frame", {**SEEN, "seq": 8}, BLUE)
    answers = first, window.ask(after=7), window.ask({"op": "guide", "seq": 7}, after=8), window.ask(after=8)
    facts = [json.loads(answer.headers["x-window-frame"]) for answer in answers]
    assert [fact["hold_generation"] for fact in facts] == [0, 0, 0, 0]
    assert [(answer.status_code, fact["seq"], answer.body) for answer, fact in zip(answers, facts)] == [
        (200, 7, RED), (200, 8, BLUE), (200, 7, RED), (204, 8, b"")]
    assert [(fact["point"], fact["frame_age_ms"]) for fact in facts[1:3]] == [(None, 12.5), (MARK, 2040.0)]


def test_live_counts_from_the_last_report_that_the_window_still_shows_its_picture(monkeypatch):
    """A still window sends no new picture: the picture ages while idle reports and a still sample confirm it."""
    window = Window(monkeypatch)
    store = window.feed.store = server.load_stream().frames.FrameStore(lambda: window.now)

    def report(status, **picture):
        store.accept(status, display_s=window.now, **picture)

    def live(after=1):
        answer = window.ask(after=after)
        facts = json.loads(answer.headers["x-window-frame"])
        return answer.status_code, facts["frame_age_ms"], facts["confirmed_age_ms"]

    report("complete", buffer=RED, width=6, height=4)
    assert live(after=0) == (200, 0.0, 0.0)
    for _ in range(60):
        window.now += 1
        report("idle")
    assert live() == (204, 60_000.0, 0.0)
    assert live(after=0) == (200, 60_000.0, 0.0), "a view opened now gets the old picture, freshly confirmed"
    window.now += 9
    assert live() == (204, 69_000.0, 9_000.0), "silence: asking confirms nothing"
    assert store.still(1, store.discards, window.now - 2)
    assert live() == (204, 69_000.0, 2_000.0)
    told = store.snapshot()[1]  # what frame() tells the model
    assert told["frame_age_ms"] == 69_000.0 and "confirmed_age_ms" not in told
    report("blank")
    blank = window.ask(after=1)
    assert (blank.status_code, blank.headers["x-window-preview-state"]) == (204, "blank")
    assert "x-window-frame" not in blank.headers


def test_a_stamp_ahead_of_the_clock_counts_from_its_arrival(monkeypatch):
    """Until the clock reached such a stamp, every read called the picture new and the window confirmed."""
    window, ages = Window(monkeypatch), []
    store = window.feed.store = server.load_stream().frames.FrameStore(lambda: window.now)
    store.accept("complete", display_s=window.now + 60, buffer=RED, width=6, height=4)
    window.now += 1
    store.accept("idle", display_s=window.now + 60)
    for _ in range(3):
        window.now += 2
        facts = json.loads(window.ask(after=1).headers["x-window-frame"])
        ages.append((facts["frame_age_ms"], facts["confirmed_age_ms"]))
    assert ages == [(3000.0, 2000.0), (5000.0, 4000.0), (7000.0, 6000.0)]


def watched(window):
    """Under the Window, a real frame store that holds one picture of a window standing still -> (the store, the handler
    of each still picture asked for). Nothing answers one by itself."""
    stills = []
    store = window.feed.store = server.load_stream().frames.FrameStore(lambda: window.now)
    window.feed.wake = lambda: store.wake(stills.append, window.feed.crop)
    store.accept("complete", display_s=window.now, buffer=RED, width=6, height=4)
    return store, stills


def last_word(window):
    """One Live read that already has picture 1 -> how many ms ago its window was last known to show it."""
    facts, png = window.pull(1)
    assert (facts["seq"], png) == (1, None), facts
    return facts["confirmed_age_ms"]


def test_a_still_picture_makes_a_silent_stream_confirm_what_live_shows(monkeypatch):
    """macOS reports nothing about a window that does not change. Only what its stream says after the still counts."""
    window = Window(monkeypatch)
    store, stills = watched(window)
    window.now += 1.5
    assert (last_word(window), stills) == (1500.0, [])
    window.now += 0.5
    assert [last_word(window) for _ in range(3)] == [2000.0] * 3 and len(stills) == 1, "no read waits, and one asks"
    stills[0]({"buffer": BLUE, "width": 6, "height": 4}, None)
    assert last_word(window) == 2000.0, "the still itself proves nothing"
    window.now += 0.1
    store.accept("complete", display_s=window.now, buffer=RED, width=6, height=4)
    assert last_word(window) == 0.0 and window.ask().body == RED


def test_a_still_is_asked_for_only_once_the_read_is_answered_and_disconnected(monkeypatch):
    window, order, inbox = Window(monkeypatch), [], io.BytesIO(ipc._request_bytes(0, None))
    peer = MagicMock(recv=lambda size, flags=0: inbox.read(size), sendall=lambda data: order.append("answered"))
    peer.__exit__.side_effect = lambda *_: order.append("closed")
    window.feed.wake = lambda: order.append("still")
    window.preview._serve(window.feed, peer)
    assert order[0] == "answered" and order[-2:] == ["closed", "still"], order


def test_a_still_that_wakes_nothing_leaves_the_age_and_is_not_asked_at_every_read(monkeypatch):
    window, asked = Window(monkeypatch), []
    store, _ = watched(window)
    window.feed.wake = lambda: store.wake(
        lambda answered: asked.append(window.now) or answered(None, None), window.feed.crop)
    start = window.now
    for _ in range(40):
        window.now += 0.25
        assert last_word(window) == (window.now - start) * 1000
    assert asked == [start + at for at in (1.75, 3.25, 4.75, 6.25, 7.75, 9.25)]


def test_only_a_live_read_asks_for_a_still(monkeypatch):
    window = Window(monkeypatch)
    _store, stills = watched(window)
    window.preview.observe("frame", {**SEEN, "seq": 1}, RED)
    assert window.preview.annotate({"action": "show", "session_id": SESSION, "seq": 1, **MARK})[0]["ok"] is True
    window.now += 60
    window.preview.check()
    assert window.ask({"op": "guide", "seq": 1}).body == RED and window.control("clear")["ok"] is True
    assert stills == []
    last_word(window)
    assert len(stills) == 1


def test_a_still_without_an_answer_holds_up_neither_a_read_nor_an_action(desk):
    window = desk.window
    _store, stills = watched(window)
    begun = window.now + 2
    for quarter in range(39):
        window.now = begun + quarter / 4
        assert last_word(window) == (window.now - begun + 2) * 1000
    assert len(stills) == 1 and desk.press("save")["ok"] is True and desk.ax.performed == [SAVE]
    window.now = begun + 10
    last_word(window)
    assert len(stills) == 2, "after ten seconds the next may be asked for"
    stills[0](None, None)
    window.now += 5
    last_word(window)
    assert len(stills) == 2, "a late answer says nothing about the still asked for after it"
    stills[1](None, None)
    last_word(window)
    assert len(stills) == 3


def test_watching_a_still_window_keeps_the_picture_that_a_point_is_on(monkeypatch):
    """Under a new number for each woken picture, a few seconds of watching would forget the one the person sees."""
    control = {"role": "AXButton", "label": "Save", "identifier": "save", "bounds": [1, 1, 4, 2]}
    window = Window(monkeypatch, SimpleNamespace(preview_locate=lambda *_: {"ok": True, "control": control}))
    window.preview._main_call = lambda work, **_: window.main_call(work, heavy=False, wait=False)
    store, stills = watched(window)
    assert window.ask().body == RED
    for _ in range(producer.SERVED_KEEP + 1):
        window.now += 2
        assert last_word(window) == 2000.0
        stills[-1](None, None)
        store.accept("complete", display_s=window.now, buffer=RED, width=6, height=4)
        assert last_word(window) == 0.0
    facts = json.loads(window.ask({"op": "locate", "seq": 1, "x": 3, "y": 2}).body)
    assert facts.get("control") == control, facts


@pytest.mark.parametrize(("ages", "told"), [
    ({}, (2040.0, 2040.0)), ({"frame_age_ms": 600_000.0, "confirmed_age_ms": 40.0}, (602_000.0, 2040.0))],
    ids=["sample", "still"])
def test_the_guide_carries_its_pictures_age_and_the_last_word_on_it(monkeypatch, ages, told):
    """A window that stood still for ten minutes was confirmed just now: the mark on it says both, as Live does. The
    looks at the sessions around the mark take time, and that time counts."""
    window = Window(monkeypatch)
    window.preview._reconcile = lambda: setattr(window, "now", window.now + 1)
    window.preview.observe("frame", {**SEEN, "seq": 7, **ages}, RED)
    assert window.preview.annotate({"action": "show", "session_id": SESSION, "seq": 7, **MARK})[0]["ok"] is True
    guide = window.ask({"op": "guide", "seq": 7})
    facts = json.loads(guide.headers["x-window-frame"])
    assert (facts["frame_age_ms"], facts["confirmed_age_ms"]) == told


def test_two_equal_actions_are_told_apart_by_their_numbers(monkeypatch):
    window, numbers = Window(monkeypatch), []
    for spot in ({"seq": 7, **MARK}, {"seq": 7, **MARK}, {"seq": None, "x": None, "y": None, "label": "Save"}):
        window.preview.action(SESSION, spot)
        for _ in range(2):  # one action keeps its number however often it is read
            shown = json.loads(window.ask().headers["x-window-frame"])["action"]
            numbers.append(shown.pop("number"))
            assert shown == spot
    assert numbers == [1, 1, 2, 2, 3, 3]


def test_an_ended_ticket_a_withdrawn_skill_or_a_ticket_for_another_view_shows_nothing(monkeypatch):
    window = Window(monkeypatch)
    window.meanwhile = lambda: setattr(window, "now", window.now + 60.1)
    late = window.ask()
    window.meanwhile = lambda: setattr(window.skill, "enabled", False)
    withdrawn = window.ask()
    window.meanwhile = lambda: pytest.fail("the producer was asked")
    refused = late, withdrawn, window.ask(room=42), window.ask(session="b" * 32)
    assert [(answer.status_code, answer.body) for answer in refused] == [(403, b""), (409, b""), (403, b""), (403, b"")]


@pytest.mark.parametrize("surface", ["live", "same", "guide"])
@pytest.mark.parametrize("denied", [True, False], ids=["revoked", "unreadable"])
def test_window_withholds_live_and_guide_when_the_recording_grant_is_lost(monkeypatch, surface, denied):
    window = Window(monkeypatch)
    assert window.ask().body == RED
    window.preview.observe("frame", {**SEEN, "seq": 7}, RED)
    assert window.preview.annotate({"action": "show", "session_id": SESSION, "seq": 7, **MARK})[0]["ok"]
    window.confirms = False
    assert window.control("take") == UNSURE

    def changed():
        if denied:
            return "denied"
        raise OSError("grant observation unavailable")

    if surface == "live":
        window.seq, window.png = 8, BLUE

        def crop(buffer, _box):
            window.screen_recording = changed  # encoding has already started
            window.feed.crop = lambda data, _box: data
            return buffer

        window.feed.crop = crop
    else:
        window.screen_recording = changed
    command = {"op": "guide", "seq": 7} if surface == "guide" else None
    answer = window.ask(command, after=7)
    assert (answer.status_code, answer.body) == (409 if denied else 503, b"")
    assert "x-window-frame" not in answer.headers
    assert answer.headers.get("x-window-preview-state") == (None if denied else "withheld")
    assert window.preview.held(window.feed.key), "withdrawing pixels does not give control back"
    if denied:
        assert window.feed.store.stop == {"reason": "screen_recording_denied", "by": "session"}
        assert window.feed.revoked and not window.feed.served and window.feed.guide is None
    else:
        assert window.feed.store.stop is None and not window.feed.revoked
        assert not window.feed.served and window.feed.encoded is window.feed.sent_guide is window.feed.guide is None
        window.screen_recording = lambda: "granted"
        assert window.ask().body == (BLUE if surface == "live" else RED)
        missing = window.ask({"op": "guide", "seq": 7})
        assert (missing.status_code, json.loads(missing.body)["reason"]) == (200, "no_guide")


@pytest.mark.parametrize("permission", ["granted", "unread", "denied"])
def test_return_without_current_proof_withholds_only_a_public_marker(monkeypatch, permission):
    window = Window(monkeypatch)
    assert window.ask().body == RED
    window.screen_recording = lambda: permission
    checks = 0

    def require_current(*_):
        nonlocal checks
        checks += 1
        if checks == 2:
            raise gateway._Refused(503)

    monkeypatch.setattr(gateway, "_require_current", require_current)
    answer = window.ask(after=7)
    assert checks == 2
    # Only the window's own refusal takes the viewer's pictures and point; the host's late one is a delay.
    marker = None if permission == "granted" else "withheld"
    assert (answer.status_code, answer.body, answer.headers.get("x-window-preview-state")) == (503, b"", marker)
    assert "x-window-frame" not in answer.headers and "x-window-preview-hold" not in answer.headers


def _unreadable_settings(**_):
    raise SettingsDocumentUnknown("settings briefly unreadable")


@pytest.mark.parametrize(("settings", "grant", "status", "marker"), [
    (_unreadable_settings, "granted", 503, None),
    (lambda **_: {"MCP_ENABLED": False}, "granted", 409, None),
    (lambda **_: {"MCP_ENABLED": True, "MCP_SERVERS": []}, "granted", 409, None),
    (_unreadable_settings, "unread", 503, "withheld"),
    (_unreadable_settings, "denied", 503, "withheld")],
    ids=["unreadable", "disabled", "missing", "unreadable-grant-unread", "unreadable-grant-denied"])
def test_unreadable_settings_at_the_return_check_delay_without_ending_the_view(
        monkeypatch, settings, grant, status, marker):
    current_config = ipc._current_config  # before Window replaces it
    window = Window(monkeypatch)
    assert window.ask().body == RED
    window.screen_recording = lambda: grant

    def after_pull():  # only the return check meets the real reader
        monkeypatch.setattr(ipc, "_current_config", current_config)
        monkeypatch.setattr(config, "load_settings", settings)

    window.meanwhile = after_pull
    answer = window.ask()
    assert (answer.status_code, answer.body, answer.headers.get("x-window-preview-state")) == (status, b"", marker)
    assert "x-window-frame" not in answer.headers and "x-window-preview-hold" not in answer.headers


def test_a_lost_answer_is_a_delay_and_an_expired_ticket_never_hides_the_windows_refusal(monkeypatch):
    window = Window(monkeypatch)
    window.confirms = False

    def lost():
        raise ipc.Unanswered("no whole answer from the window")

    window.meanwhile = lost
    for command, marker in ((None, None), ({"op": "take"}, "unconfirmed")):
        answer = window.ask(command)
        assert (answer.status_code, answer.body, answer.headers.get("x-window-preview-state")) == (503, b"", marker)
    assert window.preview.held(window.feed.key), "the Take whose answer was lost is in force"
    window.screen_recording = lambda: "unread"
    window.meanwhile = lambda: setattr(window, "now", window.now + 60.1)
    answer = window.ask()
    assert (answer.status_code, answer.body, answer.headers.get("x-window-preview-state")) == (503, b"", "withheld")


@pytest.mark.parametrize(("peer", "left"), [
    (None, False), ({"connect.side_effect": ConnectionRefusedError("no listener")}, False),
    ({"sendall.side_effect": BrokenPipeError("cut")}, True), ({"recv.side_effect": TimeoutError("late")}, True),
    ({"recv.side_effect": [b'{"ok":tr', b""]}, True), ({"recv.side_effect": [b"[]\n", b""]}, True)],
    ids=["no_offer", "refused", "cut", "late", "partial", "no_facts"])
def test_pull_tells_a_request_that_left_from_one_that_did_not(monkeypatch, peer, left):
    wire = MagicMock(**(peer or {}))
    wire.__enter__.return_value = wire
    monkeypatch.setattr("socket.socket", lambda *_: wire)
    monkeypatch.setattr("socket.AF_UNIX", 1, raising=False)  # Windows has none
    monkeypatch.setattr(ipc, "_offered_path", lambda *_: ipc.Path("window") if peer else None)
    with pytest.raises((OSError, ValueError)) as caught:
        ipc.pull("root", TASK, ATTEMPT, ROOM, 4242, SESSION, 0, request={"op": "give", "hold_generation": 1})
    assert isinstance(caught.value, ipc.Unanswered) is left


@pytest.mark.parametrize(("meanwhile", "status"), [
    (lambda window: None, 503),
    (lambda window: setattr(window, "now", window.now + 60.1), 403),
    (lambda window: setattr(window.skill, "enabled", False), 409)],
    ids=["delay", "ticket_ended", "skill_withdrawn"])
def test_a_refusal_after_the_pull_still_says_that_a_command_got_no_answer(monkeypatch, meanwhile, status):
    window, told = Window(monkeypatch), []
    for error in (ipc.Unanswered("late"), ConnectionRefusedError(), None):  # it left; it never left; it was answered
        def ended(error=error):
            meanwhile(window)
            if error is not None:
                raise error

        window.meanwhile = ended
        answer = window.ask({"op": "give", "hold_generation": 0})
        told.append((answer.status_code, answer.headers.get("x-window-preview-state")))
    assert told == [(status, "unconfirmed"), (status, None), (200 if status == 503 else status, None)]


def test_a_late_refusal_of_the_browser_keeps_the_word_on_an_unanswered_command(monkeypatch):
    owner, view = iter((True, False)), gateway._View(TASK, ATTEMPT, ROOM, SESSION, 0, "c" * 64)

    async def command(_request):
        return {"op": "give", "hold_generation": 1}

    async def run(work, *args):
        return work(*args)

    lost = gateway.Response(status_code=503, headers=gateway._UNCONFIRMED)
    for name, value in (("_owner_browser", lambda _request: next(owner)), ("_view", lambda _request: view),
                        ("authorized", lambda *_: True), ("_command", command),
                        ("request_drive_root", lambda _request: "root"), ("run_sync_to_completion", run),
                        ("_exchange", lambda *_: lost)):
        monkeypatch.setattr(gateway, name, value)
    answer = asyncio.run(gateway.api_task_window_preview(SimpleNamespace(method="POST")))
    assert (answer.status_code, answer.headers["x-window-preview-state"]) == (403, "unconfirmed")


def test_stop_during_final_permission_observation_ends_the_reply_and_retires_the_feed(monkeypatch):
    window = Window(monkeypatch)
    assert window.ask().body == RED

    def stopping():
        window.feed.store.end("window_gone", by="session")
        return "granted"

    window.screen_recording = stopping
    reply = window.ask(after=7)
    assert (reply.status_code, reply.body) == (409, b"")
    assert "x-window-frame" not in reply.headers and window.feed.revoked


@pytest.fixture
def desk(monkeypatch):
    """A synthetic window under the owner's Window. ``stop`` answers the host's question between admission and
    dispatch; ``reads`` keeps every (held, takes) read."""
    button = {"role": "AXButton", "enabled": True, "actions": ["AXPress"]}
    ax = FakeAX({"draft": {"role": "AXWindow", "title": "Draft", "children": ["save", "send"]},
                 "archive": {"role": "AXWindow", "title": "Archive"},
                 "save": {**button, "identifier": "save", "title": "Save", "after_press": {"title": "Saved"}},
                 "send": {**button, "identifier": "send", "title": "Send", "after_press": {"title": "Sent"}}},
                windows=["draft", "archive"], focused="archive")
    ax.same_element = lambda left, right: left == right
    stream = server.load_stream()
    native, stops = stream.capture.load_native(), stream.WindowSessions._halted.__globals__["stops"]
    for module, name, value in (
            (native, "_AX", lambda: ax), (native, "_SETTLE_S", 0), (native, "front_app", lambda: {"pid": 99}),
            (native, "resolve_target", lambda query: ({"app": query, "pid": 11, "app_id": "test.notes"}, None)),
            (stops, "unavailable", lambda step: "")):
        monkeypatch.setattr(module, name, value)
    sessions = stream.WindowSessions(native=native, platform="darwin")
    sessions._process_identity = SimpleNamespace(process_birth=lambda pid: ("birth", pid))
    state = SimpleNamespace(ax=ax, reads=[], stop=lambda: "", step=lambda deadline: state.stop())
    begun = server.dispatch(sessions, "begin", {"app": "Notes", "window": "Draft", "capture": "none", "input": True},
                            lambda: False, state.step)[0]
    assert begun["ok"] is True, begun
    own = {"session_id": begun["session_id"]}
    # A hold is by application run: the watched feed and the acting session can differ.
    state.window = window = Window(monkeypatch, sessions, sessions._hold_key(sessions._sessions[begun["session_id"]]))
    state.key_for = sessions._hold_key
    sessions.preview_hold = lambda key: state.reads.append(window.preview.handoff(key)) or state.reads[-1]
    state.control = window.control
    state.press = lambda name: sessions.act({**own, "do": "press", "select": {"identifier": name}}, step=state.step)[0]
    state.run = lambda steps: sessions.computer_execute({**own, "steps": steps}, step=state.step)[0]
    yield state
    sessions.shutdown()
    assert ax.balanced(), ax.retained


def test_a_window_without_a_process_birth_still_takes_the_same_application(desk):
    desk.window.feed.key = desk.key_for({"app": {"pid": 11}, "process": (None, None)})
    assert desk.control("take") == TAKEN
    foreign = desk.key_for({"app": {"pid": 12}, "process": (None, None)})
    assert desk.window.preview.handoff(foreign) == (False, 0)
    held = desk.press("save")
    assert (held["reason"], held["dispatched"], desk.ax.performed) == ("input_held", False, [])
    assert desk.control("give", 1) == GIVEN
    assert desk.press("save")["ok"] is True and desk.ax.performed == [SAVE]


@pytest.mark.parametrize(("ops", "confirms", "told", "takes"), [
    ((("take",), ("give", 1)), True, [TAKEN, GIVEN], 1),
    ((("take",), ("give", 1)), False, [UNSURE, GIVEN], 1),
    ((("verify", 0),), True, [NOT_HELD], 0)], ids=["confirmed", "unconfirmed", "verify"])
def test_a_take_given_back_still_ends_the_press_it_met_and_a_verify_ends_nothing(desk, ops, confirms, told, takes):
    """No check reads a hold; only the number of the latest take differs. Verify leaves that number unchanged."""
    heard, sent, desk.window.confirms = [], [] if takes else [SAVE], confirms
    desk.stop = lambda: heard.extend(desk.control(*op) for op in ops) or ""
    facts = desk.press("save")
    assert (heard, set(desk.reads), desk.ax.performed) == (told, {(False, 0), (False, takes)}, sent), facts
    assert not takes or (facts["reason"], facts["input_held"], facts["dispatched"]) == ("input_held", False, False)
    desk.stop = lambda: ""
    assert desk.press("save")["dispatched"] is True and desk.ax.performed == [*sent, SAVE], "asked anew, it acts once"


def test_a_give_resumes_neither_a_program_nor_a_press_refused_under_the_hold(desk):
    """Take and Give pass while the program's first press is being made, so no check falls between the two."""
    desk.window.confirms = False
    desk.ax.perform_rule = lambda element, action: (desk.control("take"), desk.control("give", 1)) and 0
    facts = desk.run([{"op": "press", "select": {"identifier": name},
                       "expect": {"select": {"label": done}, "state": "present"}}
                      for name, done in (("save", "Saved"), ("send", "Sent"))])
    assert (facts["ok"], facts["reason"], desk.ax.performed) == (False, "input_held", [SAVE]), facts
    receipt, = facts["receipts"]
    assert receipt["native"]["dispatched"] is True and receipt["native"]["action_outcome"] == "completed"
    assert receipt.get("reason") != "input_held", receipt
    desk.window.confirms, desk.ax.perform_rule = True, lambda element, action: 0
    taken, held, given = desk.control("take"), desk.press("send"), desk.control("give", 2)
    assert (taken, held["reason"], held["input_held"], given) == (
        {**TAKEN, "hold_generation": 2}, "input_held", True, {**GIVEN, "hold_generation": 2}), held
    assert desk.press("send")["ok"] is True and desk.ax.performed == [SAVE, SEND], "only what is asked anew is sent"


@pytest.mark.parametrize("confirmed", [True, False], ids=["confirmed", "pending"])
def test_stale_give_and_verify_leave_the_newer_hold_unchanged(desk, monkeypatch, confirmed):
    assert desk.control("take") == TAKEN
    observed = json.loads(desk.window.ask().headers["x-window-frame"])["hold_generation"]
    assert observed == 1 and desk.control("give", observed) == GIVEN
    with monkeypatch.context() as patch:
        if not confirmed:
            patch.setattr(desk.window.preview, "_main_call", lambda *args, **kwargs: None)
        assert desk.control("take") == {**(TAKEN if confirmed else UNSURE), "hold_generation": 2}
    current = {"input_held": True, "hold_generation": 2, **({} if confirmed else {"input_pending": True})}
    stale = {"ok": False, "reason": "stale_hold_generation", **current}
    assert desk.control("verify", observed) == stale
    assert desk.control("give", observed) == stale
    held = desk.press("send")
    assert (held["reason"], held["dispatched"], desk.ax.performed) == ("input_held", False, [])
    assert desk.control("verify", 2) == {**TAKEN, "hold_generation": 2}
    assert desk.control("give", 2) == {**GIVEN, "hold_generation": 2}
    assert desk.press("send")["ok"] is True and desk.ax.performed == [SEND]


@pytest.mark.parametrize("withheld", [False, True], ids=["no_frame_yet", "frame_withheld"])
def test_blank_poll_carries_the_hold_and_give_needs_no_frame(desk, withheld):
    window = desk.window
    frame = json.loads(window.ask().headers["x-window-frame"])
    window.preview.observe("frame", {**SEEN, "seq": 7}, RED)
    assert window.preview.annotate({"action": "show", "session_id": SESSION, "seq": 7, **MARK})[0]["ok"]
    window.feed.store.snapshot = lambda: (None, {"state": "live", "withheld": withheld})
    for facts in ({"input_held": False, "hold_generation": 0}, TAKEN, GIVEN):
        if facts is TAKEN:
            assert desk.control("take") == TAKEN
        elif facts is GIVEN:
            assert desk.control("give", 1) == GIVEN
        answer = window.ask(after=7)
        assert (answer.status_code, answer.body, answer.headers["x-window-preview-state"]) == (204, b"", "blank")
        assert "x-window-frame" not in answer.headers
        blank = json.loads(answer.headers["x-window-preview-hold"])
        assert blank.pop("session_id") == SESSION
        assert blank.pop("app") == frame["app"]
        assert blank.pop("guide") == {"seq": 7, **MARK}
        assert blank == {k: v for k, v in facts.items() if k != "ok"}
    assert window.control("clear")["ok"] is True
    cleared = json.loads(window.ask().headers["x-window-preview-hold"])
    assert "guide" not in cleared and cleared["app"] == frame["app"]


def test_a_poll_overtaken_by_a_new_mark_or_mapping_names_the_mark_in_force(monkeypatch):
    """The picture prepared before the change is withheld; a mark in force still differs from a cleared one."""
    window = Window(monkeypatch)
    store, preview = window.feed.store, window.preview
    preview.observe("frame", {**SEEN, "seq": 7}, RED)

    def annotate(**mark):
        assert preview.annotate({"session_id": SESSION, **mark})[0]["ok"] is True

    annotate(action="show", seq=7, x=1, y=1, label="Open")
    for overtake, mark in ((lambda: annotate(action="show", seq=7, **MARK), MARK),
                           (lambda: setattr(store, "discards", 1), MARK),
                           (lambda: setattr(store, "mapping_epoch", 2), MARK),
                           (lambda: annotate(action="clear"), None)):
        window.seq += 1
        window.feed.crop = lambda buffer, box, overtake=overtake: overtake() or buffer  # while the frame is encoded
        answer = window.ask(after=window.seq - 1)
        assert (answer.status_code, answer.body, answer.headers["x-window-preview-state"]) == (204, b"", "blank")
        blank = json.loads(answer.headers["x-window-preview-hold"])
        assert blank.get("guide") == (mark and {"seq": 7, **mark})


@pytest.mark.parametrize(("overtake", "told"), [
    (lambda window: window.preview.annotate({"action": "show", "session_id": SESSION, "seq": 8, **MARK}),
     (200, None, None)),
    (lambda window: window.preview.annotate({"action": "clear", "session_id": SESSION}), (200, None, None)),
    (lambda window: setattr(window.feed.store, "discards", 1), (200, None, "frame_withheld")),
    (lambda window: setattr(window.feed.store, "mapping_epoch", 2), (200, None, "frame_withheld")),
    (lambda window: window.feed.store.end("window_gone", by="session"), (409, None, None)),
    (lambda window: setattr(window, "screen_recording", lambda: "denied"), (409, None, None)),
    (lambda window: setattr(window, "screen_recording", lambda: "unread"), (503, "withheld", None))],
    ids=["new_mark", "cleared_mark", "discards", "mapping", "stopped", "revoked", "unreadable"])
def test_a_waiting_locate_outlives_a_new_mark_but_not_its_frame(monkeypatch, overtake, told):
    """The main thread ends another call before it reads the owner's point on Guide 7."""
    control = {"role": "AXButton", "label": "Save", "identifier": "save", "bounds": [1, 1, 4, 2]}
    window = Window(monkeypatch, SimpleNamespace(preview_locate=lambda *_: {"ok": True, "control": control}))
    window.preview.observe("frame", {**SEEN, "seq": 7}, RED)
    assert window.preview.annotate({"action": "show", "session_id": SESSION, "seq": 7, **MARK})[0]["ok"] is True
    assert window.ask({"op": "guide", "seq": 7}).body == RED
    window.preview.observe("frame", {**SEEN, "seq": 8}, BLUE)

    def main_call(work, **_):
        overtake(window)
        return window.main_call(work, heavy=False, wait=False)

    window.preview._main_call = main_call
    answer = window.ask({"op": "locate", "seq": 7, "x": 3, "y": 2})
    facts = json.loads(answer.body or "{}")
    assert (answer.status_code, answer.headers.get("x-window-preview-state"), facts.get("reason")) == told
    assert facts.get("control") == (control if told == (200, None, None) else None)


@pytest.mark.parametrize("denied", [True, False], ids=["revoked", "unreadable"])
def test_a_blank_poll_with_unproven_recording_permission_has_no_hold_facts(desk, denied):
    window = desk.window
    window.feed.store.snapshot = lambda: (None, {"state": "live"})
    assert desk.control("take") == TAKEN
    window.screen_recording = lambda: "denied" if denied else "unread"
    answer = window.ask()
    assert (answer.status_code, answer.body) == (409 if denied else 503, b"")
    assert "x-window-frame" not in answer.headers and "x-window-preview-hold" not in answer.headers
    assert answer.headers.get("x-window-preview-state") == (None if denied else "withheld")
    assert window.preview.handoff(window.feed.key) == (True, 1)


@pytest.mark.parametrize("op", ["verify", "give"])
@pytest.mark.parametrize("fields", [{}, {"hold_generation": True}, {"hold_generation": -1},
                                     {"hold_generation": 1.0}, {"hold_generation": 2**53}])
def test_generation_is_required_at_all_three_command_boundaries(op, fields):
    command = {"op": op, **fields}
    wire = (json.dumps(command) + "\n").encode()

    async def stream():
        yield wire

    request = SimpleNamespace(headers=SimpleNamespace(getlist=lambda _: ["application/json"]), stream=stream)
    with pytest.raises(ValueError):
        asyncio.run(gateway._command(request))
    with pytest.raises(ValueError):
        ipc._request_bytes(0, command)
    assert producer.parse_request(wire) is None


def test_a_hold_has_a_number_no_other_take_of_this_server_had(desk):
    """A program started again, or a second one of its name, never meets the number of an old, lost Give."""
    first, again = desk.window.feed.key, desk.key_for({"app": {"pid": 12}, "process": (None, None)})
    for key, before, number in ((first, 0, 1), (again, 0, 2), (first, 1, 3)):
        desk.window.feed.key = key
        assert desk.window.preview.handoff(key) == (False, before), "0 is never taken; one run's number only grows"
        assert desk.control("take") == {**TAKEN, "hold_generation": number}
        assert desk.control("give", number) == {**GIVEN, "hold_generation": number}


def test_a_window_server_started_later_gives_no_number_that_an_earlier_one_gave(monkeypatch):
    """The earlier one's released holds are written nowhere: the clock that both read keeps their numbers apart."""
    given = []
    for started in (7_000_000_000, 7_001_000_000):  # nanoseconds: one millisecond between the two
        window = Window(monkeypatch, SimpleNamespace(preview_take=lambda key: True), started=started)
        for _ in range(3):
            given.append(window.control("take")["hold_generation"])
            assert window.control("give", given[-1])["ok"] is True
    assert given == sorted(set(given)) and given[-1] < 2**53, given


def test_take_refuses_to_wrap_a_safe_integer_generation(desk):
    key = desk.window.feed.key
    desk.window.preview._numbers = 2**53 - 2
    taken = {**TAKEN, "hold_generation": 2**53 - 1}
    given = {**taken, "input_held": False}
    assert desk.control("take") == taken
    assert desk.control("give", taken["hold_generation"]) == given
    assert desk.control("take") == {**given, "ok": False, "reason": "hold_generation_exhausted"}
    assert desk.window.preview.handoff(key) == (False, 2**53 - 1)


@pytest.fixture
def kept(monkeypatch, tmp_path):
    """The file the host makes for this loop's holds. Ask for it before ``desk``, whose Preview already reads it."""
    host = SimpleNamespace(task_drive_root=lambda: tmp_path)
    path = ipc.holds_env(host, {ipc.PREVIEW_ENV: "{}"}, {})[ipc.HOLDS_ENV]
    monkeypatch.setenv(ipc.HOLDS_ENV, path)
    return ipc.Path(path)


def replace_server(window):
    """The loop's next window server, a millisecond later: a new Preview, which knows of the last one only what the file
    says. After the first server, whose numbers are 1, 2, 3, its numbers begin at 1001."""
    window.started += 1_000_000
    window.preview = producer.Preview(window.preview._sessions, window.main_call, clock=lambda: window.now)
    window.preview._feeds[SESSION] = window.feed


def test_a_hold_outlives_its_window_server_and_ends_with_give_in_the_next(kept, desk):
    assert desk.control("take") == TAKEN
    replace_server(desk.window)
    held = desk.press("save")
    assert (held["reason"], held["dispatched"], desk.ax.performed) == ("input_held", False, [])
    assert "Give back" in held["error"], "the model can name the way out"
    assert desk.window.preview.handoff(desk.window.feed.key) == (True, 1001), "a restored hold is numbered anew"
    assert desk.control("give", 1)["reason"] == "stale_hold_generation"
    assert desk.control("give", 1001) == {**GIVEN, "hold_generation": 1001}
    replace_server(desk.window)
    assert desk.press("save")["ok"] is True and desk.ax.performed == [SAVE], "what was given back stays given back"


@pytest.mark.parametrize("left", ["", '{"held": [["app", 11]', "[]", '{"held": [], "free": []}', '{"held": [11]}', None],
                         ids=["empty", "broken-off", "no-object", "two-entries", "no-key", "folder"])
def test_an_unreadable_holds_file_frees_no_application_before_its_give(kept, desk, left):
    kept.unlink()
    if left is None:
        kept.mkdir()
    else:
        kept.write_text(left, encoding="ascii")
    replace_server(desk.window)
    held = desk.press("save")
    assert (held["reason"], held["dispatched"], desk.ax.performed) == ("input_held", False, [])
    number = json.loads(desk.window.ask().headers["x-window-frame"])["hold_generation"]
    assert desk.control("give", number)["ok"] is True
    assert desk.press("save")["ok"] is True and desk.ax.performed == [SAVE]


def test_a_take_the_full_disk_refuses_holds_here_and_in_the_next_server(kept, desk, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(producer.json, "dump", MagicMock(side_effect=OSError("no space left on device")))
        assert desk.control("take")["ok"] is True
    for _ in range(2):
        assert desk.press("save")["reason"] == "input_held" and desk.ax.performed == []
        replace_server(desk.window)


def run_of(desk, pid):
    """The hold key of one application run; ``desk`` acts in the one with PID 11."""
    return desk.key_for({"app": {"pid": pid}, "process": (None, None)})


@contextmanager
def no_free_handle(monkeypatch, kept):
    """While this lasts, the holds file can be read but not opened for writing."""
    opened = producer.os.open

    def refused(path, *args, **kwargs):
        if path == str(kept):
            raise OSError(errno.EMFILE, "no free file handle")
        return opened(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(producer.os, "open", refused)
        yield


def test_a_take_that_is_not_written_down_bars_the_task_and_stays_unconfirmed(kept, desk, monkeypatch):
    """The old list can still be read and says nothing of this take: the next server would let the task act."""
    mine, other = desk.window.feed.key, run_of(desk, 12)
    unsure, taken = {**UNSURE, "hold_generation": 2}, {**TAKEN, "hold_generation": 2}
    desk.window.feed.key = other
    assert desk.control("take") == TAKEN
    desk.window.feed.key = mine
    with no_free_handle(monkeypatch, kept):
        assert desk.control("take") == unsure
        assert desk.control("verify", 2) == unsure
        assert json.loads(desk.window.ask().headers["x-window-frame"])["input_pending"] is True
        assert desk.press("save")["reason"] == "input_held" and desk.ax.performed == []
    assert desk.control("verify", 2) == taken
    replace_server(desk.window)
    assert [desk.window.preview.held(key) for key in (other, mine, run_of(desk, 13))] == [True, True, False]


def test_one_failed_read_is_passed_on_until_each_application_is_given_back(kept, desk, monkeypatch):
    mine, other, unmet = (run_of(desk, pid) for pid in (11, 12, 13))

    def control(key, op):
        desk.window.feed.key = key
        number = desk.window.preview.handoff(key)[1]
        return desk.control(op, None if op == "take" else number)["ok"]

    assert control(mine, "take")
    with monkeypatch.context() as patch:
        patch.setattr(producer, "_read_holds", MagicMock(side_effect=OSError(errno.EMFILE, "no free file handle")))
        replace_server(desk.window)
    assert control(mine, "give") and control(other, "give") and control(other, "take")
    replace_server(desk.window)
    assert [desk.window.preview.held(key) for key in (mine, other, unmet)] == [False, True, True]
    assert desk.press("save")["ok"] is True and desk.ax.performed == [SAVE]


def test_a_doubt_that_cannot_be_written_down_leaves_its_holds_pending(kept, desk, monkeypatch):
    kept.write_text("", encoding="ascii")
    with no_free_handle(monkeypatch, kept):
        replace_server(desk.window)
        held = json.loads(desk.window.ask().headers["x-window-frame"])
        assert (held["input_held"], held.get("input_pending")) == (True, True)
        assert desk.press("save")["reason"] == "input_held" and desk.ax.performed == []
    number = held["hold_generation"]
    assert desk.control("verify", number) == {**TAKEN, "hold_generation": number}
    replace_server(desk.window)
    assert desk.window.preview.held(run_of(desk, 12)), "the doubt that was written down in the end is passed on"


def test_a_lost_file_holds_every_application_and_the_loops_first_server_none(kept, desk):
    runs = [run_of(desk, pid) for pid in (11, 12)]
    assert not any(desk.window.preview.held(key) for key in runs)
    kept.unlink()
    for _ in range(2):  # the second one reads the doubt that the first wrote down
        replace_server(desk.window)
        assert all(desk.window.preview.held(key) for key in runs)
        assert desk.press("save")["reason"] == "input_held" and desk.ax.performed == []


def test_live_links_a_hold_by_loop_and_pid_even_when_the_file_was_lost(kept, desk, monkeypatch):
    window = desk.window
    assert desk.control("take") == TAKEN
    scope = json.loads(window.ask().headers["x-window-frame"])["hold_scope"]
    replace_server(window)
    still = window.ask(after=window.seq)
    assert still.status_code == 204
    assert json.loads(still.headers["x-window-frame"])["hold_scope"] == scope
    assert desk.control("give", 1)["reason"] == "stale_hold_generation"

    kept.unlink()
    replace_server(window)
    window.feed.store.snapshot = lambda: (None, {"state": "live"})

    def blank(pid):
        window.feed.key = run_of(desk, pid)
        answer = window.ask()
        assert answer.status_code == 204
        return json.loads(answer.headers["x-window-preview-hold"])

    other = blank(12)
    assert other["input_held"] and other["hold_scope"] != scope
    assert desk.control("give", other["hold_generation"])["ok"]
    assert desk.press("save")["reason"] == "input_held"
    assert blank(11)["hold_scope"] == scope
    monkeypatch.setenv(ipc.HOLDS_ENV, str(kept.with_name("next.holds")))
    replace_server(window)
    assert blank(11)["hold_scope"] != scope


def test_every_hold_gets_a_number_above_all_before_it(kept, desk):
    """In doubt, a second application once got the number of the first one's new take."""
    mine, other = run_of(desk, 11), run_of(desk, 12)

    def met(key):
        held, number = desk.window.preview.handoff(key)
        assert held
        return number

    numbers = [desk.control("take")["hold_generation"]]
    replace_server(desk.window)
    numbers.append(met(mine))  # restored
    kept.write_text("", encoding="ascii")
    replace_server(desk.window)
    numbers.append(met(mine))  # met in doubt
    assert desk.control("give", numbers[-1])["ok"] is True
    numbers.append(desk.control("take")["hold_generation"])
    numbers.append(met(other))
    assert numbers == sorted(set(numbers)), numbers


def test_a_server_that_may_show_nothing_keeps_to_the_holds_all_the_same(kept, desk, monkeypatch):
    """``frame`` left the allowed tools after a take: what the launch really hands the next server decides."""
    assert desk.control("take") == TAKEN
    cfg = SimpleNamespace(command="python", args=[], cwd="", env={}, skill="", task_session=False, window_preview=False)
    monkeypatch.setattr(execution_domain, "attached_launch", lambda *_: None)
    env = skill_mcp.stdio_launch(cfg, {ipc.PREVIEW_ENV: "{}", ipc.HOLDS_ENV: str(kept)})[2]
    assert env == {ipc.HOLDS_ENV: str(kept)}
    monkeypatch.delenv(ipc.HOLDS_ENV)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    desk.window.preview._sessions.preview_hold = None  # as in a new process
    replace_server(desk.window)
    held = desk.press("save")
    assert (held["reason"], held["dispatched"], desk.ax.performed) == ("input_held", False, [])


@pytest.mark.parametrize("problem", ["encode_failed", "frame_too_large"])
def test_a_picture_that_cannot_be_sent_leaves_give_within_reach(desk, monkeypatch, problem):
    window = desk.window
    assert desk.control("take") == TAKEN
    if problem == "encode_failed":
        window.feed.encode_png = MagicMock(side_effect=ValueError("invalid pixel count"))
    else:
        monkeypatch.setattr(producer, "MAX_PNG_BYTES", len(RED) - 1)
    blank = window.ask()
    assert (blank.status_code, blank.body, blank.headers.get("x-window-preview-state")) == (204, b"", "blank")
    hold = json.loads(blank.headers["x-window-preview-hold"])
    assert (hold["input_held"], hold["hold_generation"]) == (True, 1)
    assert desk.control("give", hold["hold_generation"]) == GIVEN
    assert desk.press("save")["ok"] is True and desk.ax.performed == [SAVE]


def test_an_error_in_observe_takes_a_held_applications_pictures_and_leaves_its_give(desk, monkeypatch):
    window, sessions = desk.window, SimpleNamespace(release=lambda args: ({"ok": True}, None))
    other = SimpleNamespace(**{**vars(window.feed), "session_id": "c" * 32, "key": ("app", 12)})
    window.preview._feeds[other.session_id] = other
    number = desk.control("take")["hold_generation"]
    with monkeypatch.context() as patch:
        patch.setattr(window.preview, "_reconcile", MagicMock(side_effect=RuntimeError("the look failed")))
        facts, _ = server.dispatch(sessions, "release", {}, viewer=window.preview)
    assert facts == {"ok": True, "preview": "blank_after_error"} and other.revoked, "one view is kept for Give back"
    blank = window.ask()
    assert (blank.status_code, blank.body, blank.headers["x-window-preview-state"]) == (204, b"", "blank")
    assert json.loads(blank.headers["x-window-preview-hold"])["hold_generation"] == number
    assert desk.press("save")["reason"] == "input_held"
    assert desk.control("give", number)["ok"] is True and desk.press("save")["ok"] is True
    server.dispatch(sessions, "release", {}, viewer=window.preview)
    assert window.ask().body == RED, "the next call brings the pictures back"
    with monkeypatch.context() as patch:
        patch.setattr(window.preview, "_reconcile", MagicMock(side_effect=RuntimeError("the look failed")))
        facts, _ = server.dispatch(sessions, "release", {}, viewer=window.preview)
    assert facts["preview"] == "closed_after_error" and window.feed.revoked, "with nothing held no view is kept"


def queued_window(monkeypatch, tmp_path):
    """A Window whose gateway reads the task queue itself; the queue, its lock and the worker are synthetic."""
    from supervisor import queue, workers

    real = gateway._queue_actor
    Window(monkeypatch)
    lock, root = threading.Lock(), tmp_path.resolve()
    lane, executor = gateway.LANE_CONVERSATION, gateway.EXECUTOR_WORKER
    slot = SimpleNamespace(busy_task_id=TASK, executor=executor, booting=False, reaping=False, retiring=False, lane=lane,
                           proc=SimpleNamespace(pid=4242, is_alive=lambda: True))
    running = {"worker_id": 1, "attempt": ATTEMPT, "phase_generation": "one",
               "task": {"id": TASK, "type": "task", "root_task_id": TASK}}
    for name, value in (("ouroboros.owned_shutdown.stop_begun", lambda: False),
                        ("ouroboros.server_control.panic_termination_requested", lambda: False),
                        ("ouroboros.server_process._exit_signalled", threading.Event()),
                        ("ouroboros.server_process._restart_requested", threading.Event()),
                        ("ouroboros.server_restart.agent_restart_draining", lambda: False)):
        monkeypatch.setattr(name, value)
    for module, name, value in (
            (queue, "owns_live_queue", lambda root: True), (queue, "_queue_lock", lock),
            (queue, "RUNNING", {TASK: running}), (queue, "RETURNS_NAMED", False), (queue, "BUDGET_ROOT_FENCES", {}),
            (workers, "WORKERS", {1: slot}), (gateway, "_queue_actor", real), (gateway, "authorized", lambda *_: True),
            (gateway, "execution_owner", lambda task: {"kind": "pooled", "lane": lane, "data_root": str(root)}),
            (gateway, "carrier_executor", lambda task: executor),
            (gateway, "captured_task_attempt", lambda task, ordinal: ATTEMPT),
            (gateway, "execution_owner_attempt", lambda task_id, owner: ATTEMPT)):
        monkeypatch.setattr(module, name, value)
    view = gateway._View(TASK, ATTEMPT, ROOM, SESSION, 0, "c" * 64)
    return lambda: gateway._exchange(root, view, None), lock


def test_a_queue_held_for_a_moment_costs_no_frame(monkeypatch, tmp_path):
    ask, lock = queued_window(monkeypatch, tmp_path)
    lock.acquire()
    threading.Timer(0.05, lock.release).start()
    assert ask().status_code == 200


def test_a_queue_held_past_the_wait_costs_one_bounded_503(monkeypatch, tmp_path):
    ask, lock = queued_window(monkeypatch, tmp_path)
    with lock:
        started = time.monotonic()
        refused = ask()
        waited = time.monotonic() - started
    assert refused.status_code == 503 and 0.09 <= waited < 1.0
    assert ask().status_code == 200


@pytest.mark.parametrize("where", ["folder", "socket"])
def test_only_something_missing_ends_a_window_any_other_os_error_delays_it(monkeypatch, where):
    socket_file = ipc._socket_file  # before Window replaces it
    window = Window(monkeypatch)
    look = MagicMock()
    if where == "folder":
        monkeypatch.setattr(ipc, "_private", look)
    else:
        folder = MagicMock()
        folder.__truediv__.return_value.lstat = look
        monkeypatch.setattr(ipc, "_socket_file", socket_file)
        monkeypatch.setattr(ipc, "directory", lambda root: folder)
    look.side_effect = OSError(errno.EMFILE, "no free file handle")
    assert window.ask().status_code == 503
    look.side_effect = FileNotFoundError(errno.ENOENT, "gone")
    assert window.ask().status_code == 409


def test_a_socket_folder_that_could_not_be_read_is_not_an_empty_one(monkeypatch):
    """The page closes a view that is offered no more. None says that nobody knows, so it keeps the ones it has."""
    Window(monkeypatch)
    live = {"confirmed": True, "live": True, "activity": "working", "transition": "none", "task_attempt": ATTEMPT}
    for error, told in ((OSError(errno.EMFILE, "no free file handle"), {"window_previews": None}),
                        (FileNotFoundError(errno.ENOENT, "gone"), {})):
        state = dict(live)
        monkeypatch.setattr(ipc, "_private", MagicMock(side_effect=error))
        ipc.attach_offers("root", [{"room": ROOM, "confirmed": True, "members": {"states": {TASK: state}}}],
                          {TASK: {"chat_id": ROOM}}, {TASK: {}})
        assert state == {**live, **told}


@pytest.mark.parametrize(("error", "told"), [(OSError(errno.EIO, "input/output error"), None),
                                             (FileNotFoundError(errno.ENOENT, "gone"), [SESSION])],
                         ids=["unreadable", "missing"])
def test_an_entry_that_cannot_be_looked_at_withholds_only_its_own_tasks_offers(monkeypatch, tmp_path, error, told):
    """The broken entry's name still says whose it is. Only a missing one is a window that went."""
    socket_file, other, broken = ipc._socket_file, "fedcba9876543210", "b" * 32  # before Window replaces it
    Window(monkeypatch)
    for task, session in ((TASK, SESSION), (TASK, broken), (other, SESSION)):
        (tmp_path / f"{ipc._key(task, ATTEMPT)}.{'0' * 20}.{session}").touch()
    entry = MagicMock(**{"lstat.side_effect": error})
    monkeypatch.setattr(ipc, "directory", lambda root: tmp_path)
    monkeypatch.setattr(ipc, "_socket_file", lambda path: not path.name.endswith(broken) or socket_file(entry))
    states = {task: {"confirmed": True, "live": True, "activity": "working", "transition": "none",
                     "task_attempt": ATTEMPT} for task in (TASK, other)}
    ipc.attach_offers("root", [{"room": ROOM, "confirmed": True, "members": {"states": states}}],
                      {task: {"chat_id": ROOM} for task in states}, {task: {} for task in states})
    assert [state["window_previews"] for state in states.values()] == [told, [SESSION]]


@pytest.mark.parametrize("read", ["settings", "catalog"])
def test_a_skill_being_replaced_delays_its_window_and_does_not_end_it(monkeypatch, read):
    """``bind_config`` itself meets the skill in motion: on the gateway's own look, or on the manager's latest one."""
    current_config = ipc._current_config  # before Window replaces it
    window = Window(monkeypatch)
    skill = window.skill
    settings = {"MCP_ENABLED": True, "MCP_SERVERS": [{
        "id": "desk", "name": "Desk", "enabled": True, "transport": "stdio", "skill": "desk", "task_session": True}]}
    moving = skill_install_record.SkillActivationObservationError("its files are being replaced")
    with monkeypatch.context() as patch:
        patch.setattr(skill_install_record, "read_skill_activation_projection", MagicMock(side_effect=moving))
        if read == "settings":
            patch.setattr(ipc, "_current_config", current_config)
            patch.setattr(config, "load_settings", lambda **_: settings)
        else:
            [parsed] = mcp_client.parse_servers(settings["MCP_SERVERS"], settings=settings)
            window.skill = skill_mcp.bind_config(parsed)
        assert window.ask().status_code == 503
    window.skill = skill
    assert window.ask().body == RED, "the window went on"
