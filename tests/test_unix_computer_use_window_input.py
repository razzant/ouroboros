"""The input opt-in, the served image binding and the pointer's place in each action, with no native calls.

``click`` and ``act`` run for real in ``macos_stream.WindowSessions`` over the fake bridge of the session tests; the
pointer, the poster, the front application and the Accessibility call are recording fakes, so the order of every
step (glide, front read, press colour, down, up, release colour) is observable.
"""

import sys
from types import SimpleNamespace

import pytest

from tests.test_unix_computer_use_window_session import begin, desk, feed, stream  # noqa: F401


class Log(list):
    pass


class Poster:
    name = "fixture"

    def __init__(self, log):
        self.log = log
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
        self.log.append(event)
        if event == self.fail:
            raise RuntimeError("send status unknown")
        if event == "down":
            self.down_hook()


class Pointer:
    """macos_cursor.Pointer's surface, recording; ``answer`` is what approach reports."""

    def __init__(self, log):
        self.log = log
        self.calls = []  # actions only; the session's looks and ends are counted apart
        self.ticks = self.hides = 0
        self.visible = False
        self.answer = {"status": "shown", "evidence": "window_list"}
        self.during = lambda: None  # what happens while it glides (may raise, as a broken pointer would)
        self.on_press = lambda: None
        self.beats = []

    def approach(self, window_id, point, cancelled, budget_s):
        self.calls.append(("approach", window_id, point, budget_s))
        self.log.append("glide")
        self.during()
        if cancelled():
            return None
        self.visible = True
        return dict(self.answer)

    def press(self, beat=True):
        self.beats.append(beat)
        self.log.append("press")
        self.on_press()

    def release(self):
        self.log.append("release")

    def tick(self):
        self.ticks += 1

    def hide(self):
        self.visible = False
        self.hides += 1


@pytest.fixture
def scene(desk, stream, monkeypatch):  # noqa: F811
    sessions, bridge, clock = desk()
    log = Log()
    route = stream.load_capture("macos_route.py")
    route.qualified_poster = lambda quartz: poster
    route.process_birth = lambda pid: live.birth
    original_load = stream.load_capture
    monkeypatch.setattr(stream, "load_capture", lambda filename: route if filename == "macos_route.py" else original_load(filename))
    poster, pointer = Poster(log), Pointer(log)
    live = SimpleNamespace(bounds=(-16, 28, 15, 10), birth=(1234, 3456), front=99, fronts=[])

    def front_app():
        pid = live.fronts.pop(0) if live.fronts else live.front
        log.append(("front", pid))
        return None if pid is None else {"pid": pid}

    sessions._native.front_app = front_app
    bridge.quartz = object()
    bridge.input_bounds = lambda wid, pid: live.bounds
    sessions._get_pointer = lambda: pointer
    sessions._pointer = pointer
    yield SimpleNamespace(sessions=sessions, bridge=bridge, clock=clock, live=live, poster=poster, pointer=pointer,
                          route=route, log=log)
    sessions.shutdown()


def observe(sessions, bridge, *, size=(24, 16)):
    feed(bridge, size=size, reported={
        "content_rect": [0, 0, size[0] / 2, size[1] / 2], "scale_factor": 2, "content_scale": 0.8,
    })
    frame, png = sessions.frame({})
    assert frame["window_input"] == "ready" and png is not None
    return {"click_frame": frame["click_frame"], "x": 12, "y": 8}


def steps(log):
    return [entry for entry in log if not (isinstance(entry, tuple) and entry[0] == "front")]


# --- the production route -----------------------------------------------------------------------------------------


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


def test_the_extra_fields_candidate_is_the_measured_recipe_and_stays_unqualified(stream, monkeypatch):  # noqa: F811
    from unittest.mock import Mock, call

    route = stream.load_capture("macos_route.py")
    assert route.QUALIFIED_ROUTE is None and route.qualified_poster(object()) is None, \
        "only a passing exact-mode receiver run may select the route"
    quartz = Mock(kCGEventSourceStatePrivate=-1, kCGEventLeftMouseDown=1, kCGEventLeftMouseUp=2,
                  kCGMouseButtonLeft=0, kCGMouseEventClickState=1, kCGEventSourceUserData=42)
    down, up = object(), object()
    quartz.CGEventCreateMouseEvent.side_effect = [down, up]
    poster = route.ExtraFieldsPoster.__new__(route.ExtraFieldsPoster)
    route.PublicPoster.__init__(poster, quartz, stamps=(91, 92))
    located = []
    poster._window_location = lambda event, point: located.append((event, (point.x, point.y)))
    monkeypatch.setitem(sys.modules, "objc", SimpleNamespace(pyobjc_id=lambda event: event))
    assert poster.prepare(7, 11, (150, 250), (20.5, 30.25)) == [down, up] and poster.name == "extra_fields"
    assert located == [(down, (20.5, 30.25)), (up, (20.5, 30.25))]
    # As the probe's arm did: the public pair is prepared whole, then each event gets the measured extras.
    assert quartz.CGEventSetIntegerValueField.call_args_list == [
        call(event, field, value) for event in (down, up) for field, value in ((1, 1), (42, 0x4F55524F), (91, 7), (92, 7))
    ] + [
        call(event, field, value) for event in (down, up) for field, value in ((40, 11), (51, 7), (58, 1), (7, 3))
    ]


def test_qualifying_the_route_is_a_one_token_change_that_imports(stream):  # noqa: F811
    source = (stream.pathlib.Path(stream.__file__).with_name("macos_route.py")).read_text()
    assert source.count("\nQUALIFIED_ROUTE = None\n") == 1
    namespace = {"__name__": "qualified_route_check"}
    exec(compile(source.replace("\nQUALIFIED_ROUTE = None\n", "\nQUALIFIED_ROUTE = ExtraFieldsPoster\n"),
                 "macos_route.py", "exec"), namespace)
    assert namespace["QUALIFIED_ROUTE"] is namespace["ExtraFieldsPoster"]


@pytest.mark.skipif(sys.platform != "darwin", reason="CoreGraphics symbol lookup")
def test_the_candidate_resolves_its_undocumented_symbol_without_posting(stream):  # noqa: F811
    from unittest.mock import Mock

    route = stream.load_capture("macos_route.py")
    quartz = Mock()
    poster = route.ExtraFieldsPoster(quartz)
    assert poster._window_location is not None and not quartz.mock_calls


# --- begin(input=true) ------------------------------------------------------------------------------------------


def test_opt_in_and_unqualified_routes_touch_no_input(scene):
    s = scene
    assert begin(s.sessions)["note"].startswith("Capture-only")
    assert s.sessions.click({})[0]["reason"] == "input_disabled"
    assert s.sessions.act({"do": "press", "select": {"role": "Button"}})[0]["reason"] == "input_disabled"
    s.sessions.release()
    s.route.qualified_poster = lambda quartz: None
    begun = begin(s.sessions, input=True)
    assert begun["ok"] and begun["input"] is True and begun["click"] == "input_unqualified" and begun["act"] == "available"
    refused, _ = s.sessions.click({"click_frame": "0" * 32, "x": 1, "y": 1})
    assert refused["reason"] == "input_unqualified" and refused["dispatch"] == "not_sent"
    assert s.poster.events == [] and s.pointer.calls == [] and len(s.bridge.stores) == 2


def test_a_route_this_macos_cannot_load_leaves_click_unavailable(scene):
    def broken(quartz):
        raise AttributeError("CGEventSetWindowLocation")

    scene.route.qualified_poster = broken
    begun = begin(scene.sessions, input=True)
    assert begun["ok"] and begun["click"] == "input_route_unavailable"


# --- click ------------------------------------------------------------------------------------------------------


def test_the_pointer_arrives_and_presses_before_the_down_and_releases_after_the_up(scene):
    s = scene
    assert begin(s.sessions, input=True)["click"] == "ready"
    point = observe(s.sessions, s.bridge)
    s.bridge.stores[-1].accept("idle")
    sample = dict(s.bridge.stores[-1].frame["reported"])
    feed(s.bridge, size=(24, 16), reported=sample)
    s.log.clear()
    first, _ = s.sessions.click(point)
    assert first["dispatch"] == "dispatched_unverified" and first["frames_since_served"] == 1
    assert first["pointer"] == {"status": "shown", "evidence": "window_list"}
    assert s.poster.point == (7, 11, (-8.5, 33), (7.5, 5))
    assert s.pointer.calls[0] == ("approach", 7, (-8.5, 33), 2.0)
    assert steps(s.log) == ["glide", "press", "down", "up", "release"]
    fronts = [i for i, entry in enumerate(s.log) if isinstance(entry, tuple)]
    assert fronts and fronts[0] < s.log.index("glide") < fronts[-1] < s.log.index("press"), \
        "the front is read before the glide and again just before the down"
    # Single-use click_frame: replay is refused both without and with a repaint until a fresh frame is served.
    calls_before = len(s.pointer.calls)
    replay, _ = s.sessions.click(point)
    assert replay["reason"] == "stale_click_frame" and replay["dispatch"] == "not_sent"
    feed(s.bridge, size=(24, 16), reported=sample)
    replay_after_repaint, _ = s.sessions.click(point)
    assert replay_after_repaint["reason"] == "stale_click_frame" and replay_after_repaint["dispatch"] == "not_sent"
    assert s.poster.events == [(11, "down"), (11, "up")] and len(s.pointer.calls) == calls_before
    fresh = observe(s.sessions, s.bridge)
    assert fresh["click_frame"] != point["click_frame"]
    assert s.sessions.click(fresh)[0]["ok"]
    assert s.poster.events == [(11, "down"), (11, "up")] * 2
    hides = s.pointer.hides
    s.sessions.release()
    assert s.pointer.hides == hides + 1
    assert begin(s.sessions, input=True)["ok"]
    observe(s.sessions, s.bridge)
    assert s.sessions.click(point)[0]["reason"] == "stale_click_frame"


@pytest.mark.parametrize("front", [11, None])
def test_the_target_in_front_or_an_unread_front_refuses_before_the_glide(scene, front):
    s = scene
    assert begin(s.sessions, input=True)["ok"]
    point = observe(s.sessions, s.bridge)
    s.live.front = front
    refused, _ = s.sessions.click(point)
    assert refused["reason"] == ("target_owns_keyboard" if front == 11 else "front_unknown")
    assert refused["dispatch"] == "not_sent" and s.poster.events == [] and s.pointer.calls == []
    s.live.front = 99
    assert s.sessions.click(point)[0]["ok"], "a refusal for the front keeps the served frame"


def test_the_target_coming_to_the_front_during_the_glide_is_caught_just_before_the_down(scene):
    s = scene
    assert begin(s.sessions, input=True)["ok"]
    point = observe(s.sessions, s.bridge)
    s.live.fronts = [99, 11]  # before the glide another app is in front; just before the down the target is
    refused, _ = s.sessions.click(point)
    assert refused["reason"] == "target_owns_keyboard" and refused["dispatch"] == "not_sent"
    assert refused["pointer"]["status"] == "shown" and s.poster.events == []
    assert "press" not in s.log, "no press colour for a click that does not go out"


@pytest.mark.parametrize("lost", ["move", "resize", "birth", "off_screen", "discard", "mapping", "stop"])
def test_changed_evidence_invalidates_click_even_if_a_frame_reappeared(scene, lost):
    s = scene
    assert begin(s.sessions, input=True)["ok"]
    point = observe(s.sessions, s.bridge)
    store = s.bridge.stores[-1]
    original = dict(store.frame["reported"])
    if lost == "move":
        s.live.bounds = (-14, 28, 15, 10)
    elif lost == "resize":
        s.live.bounds = (-16, 28, 20, 12)
    elif lost == "birth":
        s.live.birth = (1234, 3457)
    elif lost == "off_screen":
        s.live.bounds = None
    elif lost == "discard":
        store.accept("blank")
    elif lost == "mapping":
        feed(s.bridge, size=(30, 20), reported={})
    else:
        store.end("stopped", by="stream")
    feed(s.bridge, size=(24, 16), reported=original)
    refused, _ = s.sessions.click(point)
    assert not refused["ok"] and refused["dispatch"] == "not_sent"
    assert s.poster.events == [] and s.pointer.calls == [], "no glide toward a click that cannot go out"


def test_a_window_moved_during_the_glide_is_caught_just_before_the_down(scene):
    s = scene
    assert begin(s.sessions, input=True)["ok"]
    point = observe(s.sessions, s.bridge)
    s.pointer.during = lambda: setattr(s.live, "bounds", (-14, 28, 15, 10))
    refused, _ = s.sessions.click(point)
    assert refused["reason"] == "stale_click_frame" and refused["dispatch"] == "not_sent" and s.poster.events == []


@pytest.mark.parametrize("change", ["scale_factor", "content_scale", "content_rect", "resize"])
def test_scale_remap_or_resize_during_glide_is_caught_just_before_the_down(scene, change):
    s = scene
    assert begin(s.sessions, input=True)["ok"]
    point = observe(s.sessions, s.bridge)
    initial_bounds = s.sessions._input.bounds
    original = dict(s.bridge.stores[-1].frame["reported"])

    def mutate():
        if change == "resize":
            s.live.bounds = (-16, 28, 20, 12)
        elif change == "scale_factor":
            feed(s.bridge, size=(12, 8), reported={"content_rect": [0, 0, 12, 8], "scale_factor": 1, "content_scale": 0.8})
            feed(s.bridge, size=(24, 16), reported=original)  # mapping_epoch changed even after restoring the mapping
        elif change == "content_scale":
            feed(s.bridge, size=(24, 16), reported={**original, "content_scale": 1.0})
        else:
            feed(s.bridge, size=(24, 16), reported={**original, "content_rect": [1, 0, 11, 8]})

    s.pointer.during = mutate
    refused, _ = s.sessions.click(point)
    assert refused["reason"] == "stale_click_frame" and refused["dispatch"] == "not_sent"
    assert s.poster.events == [] and "press" not in s.log
    assert s.sessions._input.bounds == initial_bounds, "bounds never rebind after begin"


@pytest.mark.parametrize("event", ["invalidated_during_glide", "replaced_during_glide", "consumed_during_glide",
                                   "invalidated_during_press"])
def test_token_invalidated_consumed_or_replaced_during_glide_or_press_cannot_dispatch(scene, event):
    s = scene
    assert begin(s.sessions, input=True)["ok"]
    point = observe(s.sessions, s.bridge)
    fresh = []

    if event == "invalidated_during_glide":
        s.pointer.during = s.sessions._input.invalidate
    elif event == "replaced_during_glide":
        s.pointer.during = lambda: fresh.append(observe(s.sessions, s.bridge))
    elif event == "consumed_during_glide":
        def consume():
            s.pointer.during = lambda: None
            inner, _ = s.sessions.click(point)
            assert inner["ok"] and inner["dispatch"] == "dispatched_unverified"

        s.pointer.during = consume
    else:
        s.pointer.on_press = s.sessions._input.invalidate

    refused, _ = s.sessions.click(point)
    assert refused["reason"] == "stale_click_frame" and refused["dispatch"] == "not_sent"
    if event == "consumed_during_glide":
        assert s.poster.events == [(11, "down"), (11, "up")], "only the inner click dispatched"
    else:
        assert s.poster.events == []
    if event == "invalidated_during_press":
        assert steps(s.log)[-1] == "release"
    elif event == "replaced_during_glide":
        assert "press" not in s.log
        s.pointer.during = lambda: None
        assert s.sessions.click(fresh[0])[0]["ok"], "refusing the stale click must not invalidate the fresh token"
    elif event == "invalidated_during_glide":
        assert "press" not in s.log


@pytest.mark.parametrize("fail", ["down", "up"])
def test_unknown_dispatch_cannot_reuse_the_frame(scene, fail):
    s = scene
    assert begin(s.sessions, input=True)["ok"]
    point = observe(s.sessions, s.bridge)
    s.poster.fail = fail
    answer, _ = s.sessions.click(point)
    assert answer["dispatch"] == "partial_or_unknown" and answer["pointer"]["status"] == "shown"
    assert s.sessions.click(point)[0]["reason"] == "stale_click_frame"
    assert s.poster.events == ([(11, "down")] if fail == "down" else [(11, "down"), (11, "up")])
    assert steps(s.log)[-1] == "release", "the press colour is released whatever the posting did"


def test_cancellation_before_the_glide_during_it_and_after_the_down(scene):
    s = scene
    assert begin(s.sessions, input=True)["ok"]
    point = observe(s.sessions, s.bridge)
    stopping = False

    def stop():
        nonlocal stopping
        stopping = True

    s.poster.prepare_hook = stop
    assert s.sessions.click(point, lambda: stopping)[0]["reason"] == "cancelled"
    assert s.poster.events == [] and s.pointer.calls == []
    stopping = False
    s.poster.prepare_hook = lambda: None
    s.pointer.during = stop  # an abort while the pointer glides sends nothing
    assert s.sessions.click(point, lambda: stopping)[0]["reason"] == "cancelled"
    assert s.poster.events == [] and "press" not in s.log
    stopping = False
    s.pointer.during = lambda: None
    s.poster.down_hook = stop  # a returned down still earns its up
    assert s.sessions.click(observe(s.sessions, s.bridge), lambda: stopping)[0]["dispatch"] == "dispatched_unverified"
    assert s.poster.events == [(11, "down"), (11, "up")]


@pytest.mark.parametrize("trouble", ["raises", "approach_raises", "press_raises", "slow", "hidden", "absent"])
def test_a_failing_slow_or_hidden_pointer_still_gives_exactly_one_dispatch(scene, trouble):
    s = scene
    assert begin(s.sessions, input=True)["ok"]
    point = observe(s.sessions, s.bridge)
    if trouble == "raises":
        s.sessions._get_pointer = lambda: (_ for _ in ()).throw(RuntimeError("no window server"))
    elif trouble == "approach_raises":  # a raise from inside the motion, not from the lookup
        s.pointer.during = lambda: (_ for _ in ()).throw(RuntimeError("panel gone mid-glide"))
    elif trouble == "press_raises":
        s.pointer.on_press = lambda: (_ for _ in ()).throw(RuntimeError("panel gone at the press"))
    elif trouble == "slow":
        s.pointer.during = lambda: setattr(s.clock, "now", s.clock.now + 30)
    elif trouble == "hidden":
        s.pointer.answer = {"status": "hidden", "reason": "occluded", "by": 5}
    else:
        s.sessions._get_pointer = lambda: None
    answer, _ = s.sessions.click(point)
    assert answer["ok"] and answer["dispatch"] == "dispatched_unverified"
    assert s.poster.events == [(11, "down"), (11, "up")]
    expected = {"raises": "unavailable", "approach_raises": "unavailable", "press_raises": "shown", "slow": "shown",
                "hidden": "hidden", "absent": "unavailable"}[trouble]
    assert answer["pointer"]["status"] == expected
    if trouble == "approach_raises":
        assert "panel gone mid-glide" in answer["pointer"]["problem"]


def test_nothing_slow_sits_between_the_last_checks_and_the_down(scene):
    s = scene
    assert begin(s.sessions, input=True)["ok"]
    point = observe(s.sessions, s.bridge)
    s.log.clear()
    assert s.sessions.click(point)[0]["ok"]
    assert s.pointer.beats == [False], "a routed click's press waits for no run-loop beat"
    fronts = [i for i, entry in enumerate(s.log) if isinstance(entry, tuple)]
    assert fronts[-1] < s.log.index("press") == s.log.index("down") - 1, "the front read is the last slow step"
    stopping = []
    s.pointer.on_press = lambda: stopping.append(True)  # a cancellation that lands while the press is drawn
    answer, _ = s.sessions.click(observe(s.sessions, s.bridge), lambda: bool(stopping))
    assert answer["reason"] == "cancelled" and answer["dispatch"] == "not_sent"
    assert s.poster.events == [(11, "down"), (11, "up")], "nothing more was posted"
    assert steps(s.log)[-1] == "release"


def test_click_rejects_boolean_nonfinite_and_outside_png(scene):
    s = scene
    assert begin(s.sessions, input=True)["ok"]
    point = observe(s.sessions, s.bridge)
    for value in (True, float("nan"), float("inf"), 2**100):
        assert s.sessions.click({**point, "x": value})[0]["reason"] == "bad_option"
    for value in (-1, 24):
        assert s.sessions.click({**point, "x": value})[0]["reason"] == "point_outside_image"
    assert s.poster.events == [] and s.pointer.calls == []


# --- act ----------------------------------------------------------------------------------------------------------


class Native:
    """``op_act``'s contract: the hook once just before the action unless refused earlier; False withholds it."""

    def __init__(self, log, element=None, refuse=None):
        self.log, self.element, self.refuse, self.asked = log, element, refuse, []

    def __call__(self, pid, do, selector, *, before_action=None, guard=None, max_nodes=600, timeout_ms=3000, ax=None,
                 cancelled=None, strict_walk=False):
        self.asked.append((pid, do, selector))
        if self.refuse:
            return {"ok": False, "reason": self.refuse, "dispatched": False}
        element = dict(self.element if self.element is not None else {"x": 100, "y": 40, "w": 60, "h": 20})
        if before_action is not None:
            try:
                go = before_action(element, 2.5)
            except Exception:  # noqa: BLE001 - as act_in_window
                go = True
            if go is False:
                return {"ok": False, "reason": "cancelled", "dispatched": False}
        reason = guard() if guard else ''
        if reason:
            return {'ok': False, 'reason': reason, 'dispatched': False}
        if cancelled and cancelled():
            return {'ok': False, 'reason': 'cancelled', 'dispatched': False}
        self.log.append("perform")
        return {"ok": True, "dispatched": True, "action_outcome": "completed", "element": element}


def test_act_glides_to_the_element_and_presses_before_the_action_then_releases(scene):
    s = scene
    s.sessions._native.op_act = native = Native(s.log)
    assert begin(s.sessions, input=True)["ok"]
    s.log.clear()
    answer, png = s.sessions.act({"do": "set_value", "select": {"identifier": "notes"}, "text": "hello"})
    assert png is None and answer["ok"] is True and answer["action_outcome"] == "completed"
    assert native.asked == [(11, "set_value", {"identifier": "notes", "text": "hello", "window": 7})]
    assert s.pointer.calls[0] == ("approach", 7, (130.0, 50.0), 2.5)
    assert steps(s.log) == ["glide", "press", "perform", "release"]
    assert answer["pointer"] == {"status": "shown", "evidence": "window_list"}


def test_act_does_not_need_the_click_route_and_its_pointer_never_decides_the_action(scene):
    s = scene
    s.route.qualified_poster = lambda quartz: None
    s.sessions._native.op_act = native = Native(s.log)
    assert begin(s.sessions, input=True)["click"] == "input_unqualified"
    s.sessions._get_pointer = lambda: (_ for _ in ()).throw(RuntimeError("no window server"))
    answer, _ = s.sessions.act({"do": "press", "select": {"role": "Button", "label": "OK"}})
    assert answer["ok"] and answer["pointer"]["status"] == "unavailable" and s.log.count("perform") == 1
    native.element = {"role": "Button"}  # no bounds answered
    answer, _ = s.sessions.act({"do": "press", "select": {"role": "Button", "label": "OK"}})
    assert answer["ok"] and answer["pointer"] == {"status": "hidden", "reason": "element_bounds_unread"}
    assert s.log.count("perform") == 2


def test_act_survives_a_pointer_that_raises_in_its_motion_or_press_and_rereads_cancel_after_the_press(scene):
    s = scene
    s.sessions._native.op_act = Native(s.log)
    assert begin(s.sessions, input=True)["ok"]
    s.pointer.during = lambda: (_ for _ in ()).throw(RuntimeError("panel gone mid-glide"))
    answer, _ = s.sessions.act({"do": "press", "select": {"role": "Button"}})
    assert answer["ok"] and answer["pointer"]["status"] == "unavailable" and s.log.count("perform") == 1
    s.pointer.during = lambda: None
    s.pointer.on_press = lambda: (_ for _ in ()).throw(RuntimeError("panel gone at the press"))
    answer, _ = s.sessions.act({"do": "press", "select": {"role": "Button"}})
    assert answer["ok"] and s.log.count("perform") == 2
    stopping = []
    s.pointer.on_press = lambda: stopping.append(True)
    answer, _ = s.sessions.act({"do": "press", "select": {"role": "Button"}}, lambda: bool(stopping))
    assert answer["reason"] == "cancelled" and s.log.count("perform") == 2 and steps(s.log)[-1] == "release"
    assert s.pointer.beats[-1] is True, "the AX path keeps its one-frame press beat"


def test_act_cancelled_during_the_glide_makes_no_action_and_a_refusal_moves_no_pointer(scene):
    s = scene
    s.sessions._native.op_act = native = Native(s.log)
    assert begin(s.sessions, input=True)["ok"]
    stopping = []
    s.pointer.during = lambda: stopping.append(True)
    answer, _ = s.sessions.act({"do": "press", "select": {"role": "Button"}}, lambda: bool(stopping))
    assert answer["reason"] == "cancelled" and "perform" not in s.log and "press" not in s.log
    s.pointer.during = lambda: None
    s.pointer.calls.clear()
    native.refuse = "element_ambiguous"
    answer, _ = s.sessions.act({"do": "press", "select": {"role": "Button"}})
    assert answer["reason"] == "element_ambiguous" and "pointer" not in answer and s.pointer.calls == []


@pytest.mark.parametrize("raw,error", [
    ([], "arguments must be an object"),
    ({"do": "click", "select": {"role": "Button"}}, "do must be press or set_value"),
    ({"do": "press"}, "select must be an object"),
    ({"do": "press", "select": {"role": "Button", "window": 3}}, "the window is the session's own"),
    ({"do": "set_value", "select": {"role": "TextField"}}, "set_value needs text"),
    ({"do": "press", "select": {"role": "Button"}, "text": "x"}, "text belongs to set_value only"),
    ({"do": "press", "select": {"role": "Button"}, "app": "Other"}, "unknown argument"),
])
def test_act_arguments_refuse_before_anything_is_asked(scene, raw, error):
    s = scene
    s.sessions._native.op_act = native = Native(s.log)
    assert begin(s.sessions, input=True)["ok"]
    answer, _ = s.sessions.act(raw)
    assert answer["reason"] == "bad_option" and error in answer["error"] and answer["dispatched"] is False
    assert native.asked == [] and s.pointer.calls == []


def test_act_after_the_window_is_gone_refuses(scene):
    s = scene
    s.sessions._native.op_act = native = Native(s.log)
    assert begin(s.sessions, input=True)["ok"]
    s.bridge.listed = False
    s.sessions.idle_check()
    answer, _ = s.sessions.act({"do": "press", "select": {"role": "Button"}})
    assert answer["reason"] == "session_ended" and native.asked == []
    assert s.pointer.hides == 1


# --- between calls ------------------------------------------------------------------------------------------------


def test_a_shown_pointer_is_looked_at_every_quarter_second_and_still_checks_for_a_gone_window(scene):
    s = scene
    assert begin(s.sessions, input=True)["ok"]
    assert s.sessions.idle_interval() == 2.0
    s.pointer.visible = True
    assert s.sessions.idle_interval() == 0.25
    s.bridge.listed = False
    ticks, hides = s.pointer.ticks, s.pointer.hides
    s.sessions.idle_check()
    assert s.pointer.ticks == ticks + 1 and s.bridge.stores[-1].stop["reason"] == "window_gone"
    assert s.pointer.hides == hides + 1


def test_shutdown_hides_the_pointer_even_without_a_session(scene):
    scene.pointer.visible = True
    scene.sessions.shutdown()
    assert scene.pointer.hides == 1 and not scene.pointer.visible
