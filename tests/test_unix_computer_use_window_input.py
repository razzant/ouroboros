"""The input opt-in and served image binding, with no native calls."""

from types import SimpleNamespace

import pytest

from tests.test_unix_computer_use_window_session import begin, desk, feed, stream  # noqa: F401


class Poster:
    name = "fixture"

    def __init__(self):
        self.events = []
        self.fail = None
        self.prepare_hook = lambda: None
        self.down_hook = lambda: None

    def allowed(self):
        return True

    def prepare(self, window_id, pid, global_point, window_point):
        self.prepare_hook()
        self.point = window_id, pid, global_point, window_point
        return "down", "up"

    def post(self, pid, event):
        self.events.append((pid, event))
        if event == self.fail:
            raise RuntimeError("send status unknown")
        if event == "down":
            self.down_hook()


class Cursor:
    def __init__(self):
        self.calls = []

    def show(self, window, bounds, point):
        self.calls.append(("show", window, bounds, point))

    def pin(self, window):
        self.calls.append(("pin", window))
        return True

    def hide(self):
        self.calls.append("hide")


@pytest.fixture
def scene(desk, stream, monkeypatch):  # noqa: F811
    sessions, bridge, clock = desk()
    route = stream.load_capture("macos_route.py")
    route.qualified_poster = lambda quartz: poster
    route.process_birth = lambda pid: live.birth
    original_load = stream.load_capture
    monkeypatch.setattr(stream, "load_capture", lambda filename: route if filename == "macos_route.py" else original_load(filename))
    poster, cursor = Poster(), Cursor()
    live = SimpleNamespace(bounds=(-16, 28, 15, 10), birth=(1234, 3456))
    bridge.quartz = object()
    bridge.input_bounds = lambda wid, pid: live.bounds
    sessions._make_cursor = lambda quartz: cursor
    yield sessions, bridge, clock, live, poster, cursor, route
    sessions.shutdown()


def observe(sessions, bridge, *, size=(24, 16)):
    feed(bridge, size=size, reported={
        "content_rect": [0, 0, size[0] / 2, size[1] / 2], "scale_factor": 2, "content_scale": 0.8,
    })
    frame, png = sessions.frame({})
    assert frame["window_input"] == "ready" and png is not None
    return {"click_frame": frame["click_frame"], "x": 12, "y": 8}


def test_production_pair_keeps_one_private_source_and_the_input_tag(stream):  # noqa: F811
    from unittest.mock import Mock, call

    route = stream.load_capture("macos_route.py")
    quartz = Mock(kCGEventSourceStatePrivate=-1, kCGEventLeftMouseDown=1, kCGEventLeftMouseUp=2,
                  kCGMouseButtonLeft=0, kCGMouseEventClickState=1, kCGEventSourceUserData=42)
    down, up = object(), object()
    quartz.CGEventCreateMouseEvent.side_effect = [down, up]
    point = (150, 250)
    assert route.PublicPoster(quartz, stamps=(91, 92)).prepare(7, 11, point, (20, 30)) == [down, up]
    source = quartz.CGEventSourceCreate.return_value
    quartz.CGEventSourceCreate.assert_called_once_with(-1)
    quartz.CGEventSourceSetLocalEventsSuppressionInterval.assert_called_once_with(source, 0.0)
    assert quartz.CGEventCreateMouseEvent.call_args_list == [call(source, 1, point, 0), call(source, 2, point, 0)]
    assert quartz.CGEventSetFlags.call_args_list == [call(down, 0), call(up, 0)]
    assert quartz.CGEventSetIntegerValueField.call_args_list == [
        call(event, field, value) for event in (down, up)
        for field, value in ((1, 1), (42, 0x4F55524F), (91, 7), (92, 7))
    ]


def test_opt_in_and_unqualified_routes_touch_no_input(scene):
    sessions, bridge, _, _, poster, _, route = scene
    assert begin(sessions)["note"].startswith("Capture-only")
    assert sessions.click({})[0]["reason"] == "input_disabled"
    sessions.release()
    route.qualified_poster = lambda quartz: None
    assert begin(sessions, input=True)["reason"] == "input_unqualified"
    assert len(bridge.stores) == 1 and poster.events == []


def test_uses_served_png_through_new_frames_then_release_revokes_the_token(scene):
    sessions, bridge, clock, live, poster, cursor, _ = scene
    assert begin(sessions, input=True)["ok"]
    point = observe(sessions, bridge)
    bridge.stores[-1].accept("idle")
    sample = dict(bridge.stores[-1].frame["reported"])
    feed(bridge, size=(24, 16), reported=sample)
    first, _ = sessions.click(point)
    assert first["dispatch"] == "dispatched_unverified" and first["frames_since_served"] == 1
    assert poster.point == (7, 11, (-8.5, 33), (7.5, 5))
    assert cursor.calls[:2] == [("show", 7, live.bounds, (-8.5, 33)), ("pin", 7)]
    assert sessions.click(point)[0]["ok"]
    assert poster.events == [(11, "down"), (11, "up")] * 2
    clock.now += 2
    sessions.idle_check()
    assert cursor.calls[-1] == "hide"
    sessions.release()
    assert begin(sessions, input=True)["ok"]
    observe(sessions, bridge)
    assert sessions.click(point)[0]["reason"] == "stale_click_frame"


@pytest.mark.parametrize("lost", ["move", "birth", "off_screen", "discard", "mapping", "stop"])
def test_changed_evidence_invalidates_click_even_if_a_frame_reappeared(scene, lost):
    sessions, bridge, _, live, poster, cursor, _ = scene
    assert begin(sessions, input=True)["ok"]
    point = observe(sessions, bridge)
    store = bridge.stores[-1]
    original = dict(store.frame["reported"])
    if lost == "move":
        live.bounds = (-14, 28, 15, 10)
    elif lost == "birth":
        live.birth = (1234, 3457)
    elif lost == "off_screen":
        live.bounds = None
    elif lost == "discard":
        store.accept("blank")
    elif lost == "mapping":
        feed(bridge, size=(30, 20), reported={})
    else:
        store.end("stopped", by="stream")
    feed(bridge, size=(24, 16), reported=original)
    refused, _ = sessions.click(point)
    assert not refused["ok"] and refused["dispatch"] == "not_sent"
    assert poster.events == cursor.calls == []


@pytest.mark.parametrize("fail", ["down", "up"])
def test_unknown_dispatch_cannot_reuse_the_frame(scene, fail):
    sessions, bridge, _, _, poster, cursor, _ = scene
    assert begin(sessions, input=True)["ok"]
    point = observe(sessions, bridge)
    poster.fail = fail
    assert sessions.click(point)[0]["dispatch"] == "partial_or_unknown"
    assert sessions.click(point)[0]["reason"] == "stale_click_frame"
    assert poster.events == ([(11, "down")] if fail == "down" else [(11, "down"), (11, "up")])
    assert cursor.calls == []


def test_stop_before_down_and_during_pair(scene):
    sessions, bridge, _, _, poster, cursor, _ = scene
    assert begin(sessions, input=True)["ok"]
    point = observe(sessions, bridge)
    stopping = False

    def stop():
        nonlocal stopping
        stopping = True

    poster.prepare_hook = stop
    assert sessions.click(point, lambda: stopping)[0]["reason"] == "cancelled"
    assert poster.events == []
    stopping = False
    poster.prepare_hook = lambda: None
    poster.down_hook = stop
    assert sessions.click(observe(sessions, bridge), lambda: stopping)[0]["dispatch"] == "dispatched_unverified"
    assert poster.events == [(11, "down"), (11, "up")] and cursor.calls == []


def test_click_rejects_boolean_nonfinite_and_outside_png(scene):
    sessions, bridge, _, _, poster, _, _ = scene
    assert begin(sessions, input=True)["ok"]
    point = observe(sessions, bridge)
    for value in (True, float("nan"), float("inf"), 2**100):
        assert sessions.click({**point, "x": value})[0]["reason"] == "bad_option"
    for value in (-1, 24):
        assert sessions.click({**point, "x": value})[0]["reason"] == "point_outside_image"
    assert poster.events == []
