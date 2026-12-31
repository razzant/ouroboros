"""Image-bound click: what shows the window after the Stop answer, and what a refused Screen Recording grant closes.

Synthetic only: a fake bridge, a fake clock and a dict Accessibility graph drive ``WindowSessions``. Nothing is
captured, no permission is read or requested and no pointer panel is built.
"""
from __future__ import annotations

import contextlib
import pathlib
from types import SimpleNamespace

import pytest

from tests._unix_window_fakes import SKILL, TIMEOUT, FakeAX, _load

W, H = 40, 30
REPORTED = {"content_rect": [0, 0, W, H], "content_scale": 1.0, "scale_factor": 1.0}
DENIED = "screen_recording_denied"


@pytest.fixture(scope="module")
def stream():
    return _load("unix_image_evidence_stream", SKILL / "macos_stream.py")


@pytest.fixture(scope="module")
def cursor():
    return _load("unix_image_evidence_cursor", SKILL / "macos_cursor.py")


class _Error:
    def __init__(self, code, domain="com.apple.ScreenCaptureKit.SCStreamErrorDomain"):
        self.domain, self.code, self.localizedDescription = (lambda: domain), (lambda: code), (lambda: "refused")


class _Bridge:
    """``screen`` is what the stream delivers, ``window`` what one more sample finds. ``answer`` is how that request
    ends; ``silent`` keeps its handler for a late answer. A buffer is its own RGB bytes, and the PNG is made of them."""

    def __init__(self, png, points=1):  # ``points`` of the window to one pixel of its picture
        self.png, self.now, self.grant = png, 100.0, "granted"
        self.bounds = (0.0, 0.0, float(W * points), float(H * points))
        self.reported = {**REPORTED, "content_scale": 1 / points}
        self.screen = self.window = bytes((40, 128, 192)) * (W * H)
        self.answer, self.stop_answers, self.stills, self.stops = "same", True, 0, 0
        self.stores, self.handlers = [], []
        self.on_pump = self.every_pump = self.on_write = None

    def sample(self, status="complete", **changes):
        if status == "complete":
            changes = {"buffer": self.screen, "width": W, "height": H, "reported": self.reported, **changes}
        self.stores[-1].accept(status, **{"display_s": self.now, **changes})

    def screen_recording(self):
        return self.grant

    def load(self):
        return ""

    def host_now(self):
        return self.now

    def pool(self):
        return contextlib.nullcontext()

    def pump(self, seconds):
        self.now += seconds
        hook, self.on_pump = self.on_pump, None
        if hook:
            hook()
        if self.every_pump:
            self.every_pump()

    def shareable_content(self, handler):
        handler("content", None)

    def windows(self, content):
        return ["window"]

    def window_facts(self, window):
        return {"window_id": 7, "title": "Editor", "pid": 11}

    def content_filter(self, window):
        return "filter"

    def content_size(self, content_filter):
        return *self.bounds[2:], 1.0

    def stream_configuration(self, width, height):
        return "config", {"width": width, "height": height}

    def stream(self, content_filter, config, store):
        self.stores.append(store)
        return "stream", "sink"

    def add_output(self, stream, sink):
        return ""

    def remove_output(self, stream, sink):
        pass

    def start(self, stream, handler):
        handler(None)

    def stop(self, stream, handler):
        self.stops += 1
        if self.stop_answers:
            handler(None)

    def window_listed(self, window_id, pid):
        return True

    def input_bounds(self, window_id, pid):
        return self.bounds

    def crop_rgb(self, buffer, rect):
        x, y, w, h = rect
        return b"".join(buffer[3 * (row * W + x):3 * (row * W + x + w)] for row in range(y, y + h))

    def write_png(self, buffer, path):
        pathlib.Path(path).write_bytes(self.png(W, H, buffer))
        if self.on_write:
            self.on_write()
        return W, H

    def still_sample(self, content_filter, config, handler):
        self.stills += 1
        self.handlers.append(handler)
        if self.answer == "same":
            handler({"buffer": self.window, "width": W, "height": H}, None)
        elif self.answer != "silent":
            handler(None, {"declined": _Error(-3801), "foreign": _Error(-3801, "NSCocoaErrorDomain"),
                           "stopped": _Error(-3821)}[self.answer])


class _AX(FakeAX):
    def same_element(self, a, b):
        return a == b


def _button(x):
    return {"role": "AXButton", "title": "Save", "actions": ["AXPress"], "enabled": True, "pos": (x, 10),
            "size": (12, 8)}


def _window(*children):
    return {"role": "AXWindow", "title": "Editor", "window_id": 7, "pos": (0, 0), "size": (W, H),
            "children": list(children)}


def _editor():
    return {"win": _window("save"), "save": _button(10)}


def _record():
    return {"win": _window("row"),
            "row": {"role": "AXRow", "pos": (2, 5), "size": (36, 20), "children": ["name", "save"]},
            "name": {"role": "AXStaticText", "value": "Alice", "pos": (4, 8), "size": (10, 8)},
            "save": _button(20)}


def _half_size(**buttons):
    """A window shown at half size, two of its points to one pixel, with these buttons at (x, y, w, h) points."""
    nodes = {name: {**_button(0), "title": name, "pos": rect[:2], "size": rect[2:]} for name, rect in buttons.items()}
    return {"win": {**_window(*buttons), "size": (2 * W, 2 * H)}, **nodes}


def _stop(answer="", during=None):
    asked = []

    def check(*, deadline=None):
        asked.append(deadline)
        if during is not None:
            during()
        return answer

    check.asked = asked
    return check


def _painted(buffer, x, y):
    out = bytearray(buffer)
    out[3 * (y * W + x):3 * (y * W + x) + 3] = b"\xff\x00\x00"
    return bytes(out)


class _Desk:
    def __init__(self, sessions, bridge, ax, session_id, at):
        self.sessions, self.bridge, self.ax, self.sid, self.at = sessions, bridge, ax, session_id, at
        self.token = self.step = None

    def frame(self):
        return self.sessions.frame({}, step=_stop())

    def serve(self):
        facts, png = self.frame()
        assert png == self.bridge.png(W, H, self.bridge.screen), facts
        assert facts["click"] == "ready" and facts["click_binding"] == "ax_observed", facts
        self.token = facts["click_frame"]
        return self

    def click(self, during=None, answer=""):
        self.step = _stop(answer, during)
        raw = {"session_id": self.sid, "click_frame": self.token, "x": self.at[0], "y": self.at[1]}
        return self.sessions.click(raw, step=self.step)[0]

    def unpair(self):
        """Drop the survey begin armed, so the next frame must survey a held picture and confirm it."""
        self.sessions._sessions[self.sid]["controller"].invalidate()
        self.bridge.now += 1


@pytest.fixture
def rig(stream, monkeypatch):
    made = []

    def build(nodes=None, at=(15, 13), click=True, points=1):
        bridge, ax = _Bridge(stream.frames.png, points), _AX(nodes or _editor(), windows=["win"])
        native = stream.capture.load_native()
        for name, value in {"_AX": lambda: ax, "front_app": lambda: {"pid": 99},
                            "resolve_target": lambda query: ({"app": query, "pid": 11, "app_id": "e"}, None)}.items():
            monkeypatch.setattr(native, name, value)
        sessions = stream.WindowSessions(native=native, bridge_factory=lambda: bridge, clock=lambda: bridge.now,
                                         mac_version=lambda: 26, platform="darwin")
        sessions._process_identity = SimpleNamespace(process_birth=lambda pid: ("birth", pid))  # no kernel read
        sessions._pointer_for = lambda session: None  # a click here must never reach the native pointer panel
        made.append((sessions, bridge, ax))
        facts = sessions.begin({"app": "Editor", "window": 7, "input": click}, step=_stop())[0]
        assert facts["ok"] is True and facts.get("click") == ("ready" if click else None), facts
        bridge.sample()
        return _Desk(sessions, bridge, ax, facts["session_id"], at)

    yield build
    for sessions, bridge, ax in made:
        bridge.on_pump = bridge.every_pump = bridge.on_write = None
        bridge.stop_answers = True
        sessions.shutdown()
        assert ax.balanced(), ax.retained


# --- the normal route --------------------------------------------------------------------------------------------


def test_an_unchanged_still_window_is_confirmed_and_pressed_once(rig):
    desk = rig()
    desk.unpair()
    desk.serve()
    assert desk.bridge.stills == 1
    facts = desk.click()
    assert facts["ok"] is True and facts["dispatch"] == "performed" and facts["fresh_evidence"] == "still", facts
    assert len(desk.step.asked) == 1 and desk.bridge.stills == 2 and desk.ax.performed == [("save", "AXPress")]
    assert desk.click()["reason"] == "stale_click_frame" and len(desk.ax.performed) == 1


def test_a_still_window_that_changed_since_its_survey_is_not_paired(rig):
    desk = rig()
    desk.unpair()
    desk.bridge.window = _painted(desk.bridge.window, 0, 0)  # the stream still holds the earlier picture
    facts, png = desk.frame()
    assert png == desk.bridge.png(W, H, desk.bridge.screen) and desk.bridge.stills == 1, facts
    assert facts["click"] == facts["click_binding"] == "ax_frame_unproven", facts
    desk.token = facts["click_frame"]
    assert desk.click()["reason"] == "ax_frame_unproven" and desk.ax.performed == []


def test_the_streams_own_later_report_is_enough(rig):
    desk = rig().serve()
    facts = desk.click(during=lambda: setattr(desk.bridge, "on_pump", lambda: desk.bridge.sample("idle")))
    assert facts["ok"] is True and facts["fresh_evidence"] == "stream" and desk.bridge.stills == 0, facts


def _grant_unread():
    raise OSError("dummy preflight failure")


def _spend_log(desk, monkeypatch):
    """Every answer the token's spending gave: without a True no press can follow."""
    controller = desk.sessions._sessions[desk.sid]["controller"]
    consume, spent = controller.consume, []

    def logged(*args, **kwargs):
        spent.append(consume(*args, **kwargs))
        return spent[-1]

    monkeypatch.setattr(controller, "consume", logged)
    return controller, spent


@pytest.mark.parametrize("stamp", [lambda now: float("nan"), lambda now: now - 1000.0, None],
                         ids=["unclocked", "older", "later"])
def test_a_sample_arriving_during_the_last_element_read_needs_its_own_clock(rig, monkeypatch, stamp):
    desk = rig().serve()
    controller, spent = _spend_log(desk, monkeypatch)
    fresh, hit, armed = controller._fresh, controller._press_hit, []

    def proven(*args):
        answer = fresh(*args)
        armed.append(True)
        return answer

    def replaced(*args):
        answer = hit(*args)
        if armed:
            armed.clear()
            if stamp is None:
                desk.bridge.now += 0.5
                desk.bridge.sample()
            else:
                desk.bridge.sample(display_s=stamp(desk.bridge.now))
        return answer

    monkeypatch.setattr(controller, "_fresh", proven)
    monkeypatch.setattr(controller, "_press_hit", replaced)
    facts = desk.click()
    assert facts["ok"] is (stamp is None) and (True in spent) is (stamp is None), (facts, spent)
    if stamp is None:
        assert facts["fresh_evidence"] == "stream", facts
    else:
        assert "view_unproven" in str(facts), facts


def test_cancellation_while_fresh_evidence_is_awaited_presses_nothing(rig, monkeypatch):
    desk = rig().serve()
    _, spent = _spend_log(desk, monkeypatch)
    gone = []
    facts = desk.sessions.click(
        {"session_id": desk.sid, "click_frame": desk.token, "x": 15, "y": 13}, cancelled=lambda: bool(gone),
        step=_stop(during=lambda: setattr(desk.bridge, "on_pump", lambda: gone.append(True))))[0]
    assert facts["ok"] is False and "cancelled" in str(facts), facts
    assert desk.bridge.stills == 0 and True not in spent


@pytest.mark.parametrize("grant", ["denied", "unread"])
def test_the_streams_report_does_not_stand_in_for_the_grant(rig, monkeypatch, grant):
    desk = rig().serve()
    _, spent = _spend_log(desk, monkeypatch)
    store = desk.sessions._sessions[desk.sid]["store"]

    def withdrawn():
        if grant == "denied":
            desk.bridge.grant = "denied"
        else:
            monkeypatch.setattr(desk.bridge, "screen_recording", _grant_unread)
        desk.bridge.on_pump = lambda: desk.bridge.sample("idle")

    facts = desk.click(during=withdrawn)
    code = "screen_recording_denied" if grant == "denied" else "screen_recording_unavailable"
    assert facts["ok"] is False and code in str(facts), facts
    assert desk.bridge.stills == 0 and True not in spent
    assert (store.stop is not None) is (grant == "denied")


def test_an_unread_grant_asks_for_no_still_and_closes_nothing(rig, monkeypatch):
    desk = rig().serve()
    _, spent = _spend_log(desk, monkeypatch)
    store = desk.sessions._sessions[desk.sid]["store"]
    facts = desk.click(during=lambda: monkeypatch.setattr(desk.bridge, "screen_recording", _grant_unread))
    assert facts["ok"] is False and desk.bridge.stills == 0 and True not in spent and store.stop is None, facts


def test_the_picture_permission_asks_only_for_a_picture_and_ends_only_on_denial(rig, monkeypatch):
    desk = rig().serve()
    session = desk.sessions._sessions[desk.sid]
    store, ask = session["store"], desk.sessions._picture_permission
    with monkeypatch.context() as patch:
        patch.setattr(desk.bridge, "screen_recording", _grant_unread)
        assert ask(dict(session, store=None)) == ""
        assert ask(session) == "screen_recording_unavailable" and store.stop is None
    assert ask(session) == "" and store.stop is None
    desk.bridge.grant = "denied"
    assert ask(session) == "screen_recording_denied" and store.stop is not None


def test_a_boolean_host_time_is_not_a_clock(rig, monkeypatch):
    desk = rig().serve()
    _, spent = _spend_log(desk, monkeypatch)
    facts = desk.click(during=lambda: monkeypatch.setattr(desk.bridge, "host_now", lambda: True))
    assert facts["ok"] is False and True not in spent, facts


def test_pointing_reads_the_held_sample_and_keeps_the_token(rig):
    desk = rig().serve()
    controller = desk.sessions._sessions[desk.sid]["controller"]
    facts = controller.locate({"click_frame": desk.token, "x": 15, "y": 13})
    assert facts["ok"] is True and facts["click_frame"] == "kept" and desk.bridge.stills == 0, facts
    assert desk.click()["ok"] is True


_MEETING = {"left": (10, 10, 21, 20), "right": (31, 10, 20, 20)}  # they meet at 31 points, the middle of pixel 15
_FRACTIONS = {"save": (20.5, 10.25, 10.25, 20.5)}


@pytest.mark.parametrize(("buttons", "pixel", "meant"), [
    (_MEETING, (15, 10), "left"), (_MEETING, (16, 10), "right"),
    (_FRACTIONS, (15, 15), "save"), (_FRACTIONS, (10, 5), None)],
    ids=["before_the_seam", "after_it", "inside_a_fraction", "outside_it"])
def test_point_names_the_control_that_a_click_on_the_same_pixel_presses(rig, buttons, pixel, meant):
    """At half size a pixel is two points wide, so its corner and its middle can lie on two controls."""
    desk = rig(_half_size(**buttons), at=pixel, points=2).serve()
    session = desk.sessions._sessions[desk.sid]
    store, frame = session["store"], session["store"].frame
    shown = SimpleNamespace(seq=frame["seq"], discards=store.discards, epoch=frame["mapping_epoch"], size=(W, H),
                            reported=frame["reported"])
    named = desk.sessions.preview_locate(desk.sid, session, shown, desk.bridge.screen, pixel)
    assert named["ok"] is True and (named["control"] or {"label": None})["label"] == meant, named
    pressed = desk.click()
    assert desk.ax.performed == ([(meant, "AXPress")] if meant else []), pressed


@pytest.mark.parametrize("click", [True, False], ids=["vouched", "capture_only"])
def test_a_served_images_ages_run_until_its_answer_leaves(rig, click):
    """Its encoding counts in both: the age of its sample and that of the last word that the window shows it."""
    desk = rig(click=click)
    shown = desk.bridge.now  # the rig's one sample was displayed at this moment; one clock drives everything here
    desk.bridge.now += 1
    word, store = desk.bridge.now, desk.sessions._sessions[desk.sid]["store"]
    snapshot = store.snapshot

    def dated():  # as a capture does that heard one second later that nothing had changed
        held, facts = snapshot()
        return held and {**held, "confirmed_age_ms": (desk.bridge.now - word) * 1000}, facts

    store.snapshot = dated
    desk.bridge.on_write = lambda: setattr(desk.bridge, "now", desk.bridge.now + 3)
    facts, png = desk.frame()
    ages = [(desk.bridge.now - moment) * 1000 for moment in (shown, word)]
    assert png is not None and [facts["frame_age_ms"], facts["confirmed_age_ms"]] == pytest.approx(ages, abs=0.2), facts


def test_an_unknown_press_is_not_made_again(rig):
    desk = rig().serve()
    desk.ax.perform_rule = lambda el, action: TIMEOUT
    facts = desk.click()
    assert (facts["reason"], facts["dispatch"]) == ("press_unknown", "unknown"), facts
    assert desk.click()["reason"] == "stale_click_frame" and len(desk.ax.performed) == 1


# --- nothing older than the Stop answer --------------------------------------------------------------------------


@pytest.mark.parametrize("report", ["idle_during_stop", "frame_during_stop", "displayed_before", "no_display_time"])
def test_nothing_older_than_the_stop_answer_attests(rig, report):
    desk = rig().serve()
    bridge = desk.bridge
    bridge.answer = "silent"

    def during():
        if report.endswith("during_stop"):
            bridge.now += 0.1
            bridge.sample(*(["idle"] if report.startswith("idle") else []))
        elif report == "displayed_before":
            shown = bridge.now
            bridge.on_pump = lambda: bridge.sample("idle", display_s=shown)
        else:
            bridge.on_pump = lambda: bridge.sample(display_s=None)

    facts = desk.click(during)
    assert (facts["reason"], facts["anchor"]) == ("view_unproven", "unconfirmed"), facts
    assert "live_seq" not in facts and desk.ax.performed == []


def test_held_pixels_never_stand_in_for_a_changed_window(rig):
    desk = rig().serve()
    facts = desk.click(during=lambda: setattr(desk.bridge, "window", _painted(desk.bridge.window, 12, 12)))
    assert (facts["reason"], facts["anchor"], facts["anchor_part"], facts["fresh_evidence"]) == (
        "view_changed", "changed", "element", "still"), facts
    assert "live_seq" not in facts and desk.ax.performed == []
    assert desk.click()["reason"] == "stale_click_frame"


@pytest.mark.parametrize("change", ["label", "control", "unchanged"])
def test_a_row_must_still_name_the_record_and_button_in_the_picture(rig, change):
    desk = rig(_record(), at=(25, 13)).serve()

    def while_waiting():
        nodes = desk.ax.nodes
        if change == "label":
            nodes["name"]["value"] = "Bob"
        elif change == "control":
            nodes["save2"] = dict(nodes["save"])
            nodes["row"]["children"] = ["name", "save2"]

    facts = desk.click(during=while_waiting)
    if change == "unchanged":
        assert facts["ok"] is True and desk.ax.performed == [("save", "AXPress")], facts
    else:
        assert facts["reason"] == "target_changed" and desk.ax.performed == [], facts


def test_a_change_beside_the_button_is_reported_as_context(rig):
    desk = rig(_record(), at=(25, 13)).serve()
    facts = desk.click(during=lambda: setattr(desk.bridge, "window", _painted(desk.bridge.window, 5, 9)))
    assert (facts["reason"], facts["anchor"], facts["anchor_part"]) == ("view_changed", "changed", "context"), facts
    assert desk.ax.performed == []


_CHANGES = {
    "disabled": (lambda desk: desk.ax.nodes["save"].update(enabled=False), "target_disabled"),
    "renamed": (lambda desk: desk.ax.nodes["save"].update(title="Delete"), "target_changed"),
    "moved": (lambda desk: setattr(desk.bridge, "bounds", (1.0, 0.0, float(W), float(H))), "stale_click_frame"),
}


@pytest.mark.parametrize("when", ["stop", "wait"])
@pytest.mark.parametrize("what", sorted(_CHANGES))
def test_a_change_during_the_stop_answer_or_the_wait_refuses(rig, what, when):
    desk = rig().serve()
    change, reason = _CHANGES[what]

    def during():
        if when == "stop":
            change(desk)
        else:
            desk.bridge.on_pump = lambda: change(desk)

    assert desk.click(during)["reason"] == reason
    assert desk.ax.performed == []


def test_a_stop_refusal_asks_for_no_sample(rig):
    desk = rig().serve()
    assert desk.click(answer="task_cancelled")["reason"] == "task_cancelled"
    assert desk.bridge.stills == 0 and desk.ax.performed == []


def _no_clock():
    raise RuntimeError("no host time")


@pytest.mark.parametrize("clock", [lambda: float("nan"), _no_clock], ids=["nan", "raises"])
def test_without_a_host_time_nothing_counts_as_later(rig, clock):
    desk = rig().serve()
    facts = desk.click(during=lambda: setattr(desk.bridge, "host_now", clock))
    assert facts["reason"] == "view_unproven" and desk.bridge.stills == 0 and desk.ax.performed == [], facts


def test_a_missed_deadline_asks_for_nothing_more(rig):
    desk = rig().serve()
    bridge = desk.bridge
    facts = desk.click(during=lambda: setattr(bridge, "on_pump", lambda: setattr(bridge, "now", bridge.now + 5)))
    assert facts["reason"] == "view_unproven" and bridge.stills == 0 and desk.ax.performed == [], facts


def test_new_samples_do_not_buy_a_second_look(rig):
    desk = rig().serve()
    bridge = desk.bridge
    bridge.answer = "silent"
    facts = desk.click(during=lambda: setattr(bridge, "every_pump", lambda: bridge.sample(display_s=None)))
    assert facts["reason"] == "view_unproven" and bridge.stills == 1 and desk.ax.performed == [], facts


# --- Screen Recording --------------------------------------------------------------------------------------------


def _refuse(bridge, how):
    if how == "preflight":
        bridge.grant = "denied"
    else:
        bridge.answer = "declined"


@pytest.mark.parametrize(("how", "stills"), [("preflight", 0), ("native", 1)])
def test_a_grant_refused_at_the_confirming_sample_closes_delivery(rig, how, stills):
    desk = rig().serve()
    desk.bridge.stop_answers = False
    facts = desk.click(during=lambda: _refuse(desk.bridge, how))
    assert facts["reason"] == DENIED and facts["refusal"]["permission"] == "screen_recording", facts
    for _ in range(3):
        desk.sessions.tick()
    assert desk.bridge.stops == 1 and desk.bridge.stills == stills and desk.ax.performed == []
    again, png = desk.frame()
    assert png is None and again["stop"]["reason"] == DENIED and again["refusal"]["permission"] == "screen_recording"
    later = desk.click()
    assert later["reason"] == "session_ended" and later["refusal"]["permission"] == "screen_recording", later
    assert desk.bridge.stops == 1 and desk.bridge.stills == stills


@pytest.mark.parametrize("how", ["preflight", "native"])
def test_a_refusal_while_a_frame_is_confirmed_serves_no_image(rig, how):
    desk = rig()
    desk.unpair()
    _refuse(desk.bridge, how)
    facts, png = desk.frame()
    assert png is None and facts["stop"]["reason"] == DENIED, facts
    assert facts["refusal"]["permission"] == "screen_recording" and desk.bridge.stops == 1


def test_a_refusal_answered_after_the_wait_still_closes_delivery(rig):
    desk = rig()
    desk.unpair()
    desk.bridge.answer, desk.bridge.stop_answers = "silent", False
    _facts, png = desk.frame()
    assert png is not None and desk.bridge.stills == 1  # the request timed out and the stream is still live
    desk.sessions.tick()  # so the next tick is inside the due-look cadence
    desk.bridge.handlers[0](None, _Error(-3801))
    desk.sessions.tick()
    desk.sessions.tick()
    assert desk.bridge.stops == 1
    desk.bridge.bounds = (1.0, 0.0, float(W), float(H))  # stale geometry must not matter: serve is never reached
    facts, png = desk.frame()
    assert png is None and facts["stop"]["reason"] == DENIED and facts["refusal"]["permission"] == "screen_recording"
    assert desk.bridge.stops == 1 and desk.bridge.stills == 1


def test_a_refusal_taken_in_by_the_delivery_pump_withholds_the_written_png(rig):
    desk = rig()
    desk.unpair()
    desk.bridge.answer = "silent"
    desk.frame()
    late = desk.bridge.handlers[0]
    desk.bridge.on_write = lambda: setattr(desk.bridge, "on_pump", lambda: late(None, _Error(-3801)))
    facts, png = desk.frame()
    assert png is None and facts["stop"]["reason"] == DENIED and desk.bridge.stops == 1, facts


@pytest.mark.parametrize("moment", ["encoding", "delivery_pump"])
@pytest.mark.parametrize("grant", ["granted", "denied", "unread"])
@pytest.mark.parametrize("vouched", [True, False], ids=["vouched", "capture_only"])
def test_the_grant_is_asked_again_before_a_written_image_is_delivered(rig, monkeypatch, vouched, grant, moment):
    """No native stop arrives here: only the last look at the grant can withhold the PNG already written."""
    desk = rig(click=vouched)
    bridge, session = desk.bridge, desk.sessions._sessions[desk.sid]
    expected, prepared, written = bridge.png(W, H, bridge.screen), [], []
    answer = {"granted": lambda: "granted", "denied": lambda: "denied", "unread": _grant_unread}[grant]
    with monkeypatch.context() as patch:
        def change():
            patch.setattr(bridge, "screen_recording", answer)

        def wrote():
            written.append(True)
            if moment == "encoding":
                change()
            else:
                bridge.on_pump = change

        if vouched:
            serve = session["controller"].serve

            def logged(*args, **kwargs):
                prepared.append(serve(*args, **kwargs))
                return prepared[-1]

            patch.setattr(session["controller"], "serve", logged)
        patch.setattr(bridge, "on_write", wrote)
        facts, png = desk.frame()
    assert written == [True] and bridge.stills == 0, "no confirming sample asked for the grant on the way"
    if grant == "granted":
        assert facts["ok"] is True and facts["image"] is True and png == expected, facts
        if vouched:
            desk.token = facts["click_frame"]
            assert desk.click()["ok"] is True
        return
    assert png is None and facts["ok"] is False and facts["image"] is False and "click_frame" not in facts, facts
    if grant == "denied":
        assert facts["reason"] == "stream_stopped" and facts["refusal"]["permission"] == "screen_recording", facts
        assert (facts["stop"]["reason"], facts["stop"]["by"], bridge.stops) == (DENIED, "session", 1), facts
        assert not desk.sessions._retains(session)
    else:
        assert facts["reason"] == "screen_recording_unavailable" and facts["state"] == "live", facts
        assert "stop" not in facts and "refusal" not in facts and bridge.stops == 0, facts
    if vouched:
        assert moment == "encoding" or prepared[0]["window_input"] == "ready", prepared
        desk.token = prepared[0].get("click_frame")
        if desk.token:
            assert desk.click()["reason"] == ("session_ended" if grant == "denied" else "stale_click_frame")
        assert desk.ax.performed == []
    bridge.sample()  # the grant reads "granted" again
    later = desk.frame()[1]
    assert later is None if grant == "denied" else later == expected


@pytest.mark.parametrize("answer", ["foreign", "stopped"])
def test_another_native_error_is_not_a_permission_refusal(rig, answer):
    desk = rig().serve()
    desk.bridge.answer = answer
    facts = desk.click()
    assert facts["reason"] == "view_unproven" and "refusal" not in facts, facts
    assert desk.bridge.stores[0].stop is None and desk.bridge.stops == 0


# --- the person watching -----------------------------------------------------------------------------------------


def _watch_once(desk, pictures=2):
    """Two seconds of silence, what a Live read then asks for, and the pictures the stream gives after the still."""
    [entry] = desk.sessions.preview_sessions()
    desk.bridge.now += 2
    entry["wake"]()
    for _ in range(pictures):
        desk.bridge.now += 0.1
        desk.bridge.sample()
    return entry["store"]


@pytest.mark.parametrize("click", [True, False], ids=["can_act", "capture_only"])
def test_a_still_wakes_the_stream_of_every_watched_window(rig, click):
    """The still differs from the held picture in one corner, as on macOS 26.4: only the stream's own picture counts."""
    desk = rig(click=click)
    bridge = desk.bridge
    bridge.window = _painted(bridge.window, 0, 0)
    store = _watch_once(desk, pictures=0)
    held, facts = store.snapshot()
    assert (bridge.stills, facts["seq"], held["confirmed_age_ms"]) == (1, 1, 2000.0)
    bridge.sample()
    held, facts = store.snapshot()
    assert (facts["seq"], held["confirmed_age_ms"]) == (1, 0.0)


def test_watching_a_still_window_leaves_the_tasks_picture_survey_and_click_as_they_were(rig):
    desk = rig().serve()
    evidence = desk.sessions._sessions[desk.sid]["controller"].evidence
    survey = evidence.issued
    for _ in range(3):
        _watch_once(desk)
    facts, png = desk.sessions.frame({"after_seq": 1}, step=_stop())
    assert png is None and facts["reason"] == "no_newer_frame", facts
    desk.serve()
    assert survey is not None and evidence.issued is survey, "the window was not read again"
    store = _watch_once(desk)
    facts = desk.click()
    assert facts["ok"] is True and store.seq == 1, facts
    assert desk.ax.performed == [("save", "AXPress")]


def test_a_survey_is_proved_by_the_repeat_that_its_own_still_wakes(rig):
    """Over a real still window the click's still differs in the rounded corners: the woken picture is the only proof."""
    desk = rig()
    bridge = desk.bridge
    bridge.window = _painted(bridge.window, 0, 0)
    store = _watch_once(desk)
    desk.unpair()
    bridge.every_pump = lambda: bridge.stills == 2 and bridge.sample()
    desk.serve()
    assert (bridge.stills, store.seq) == (2, 1)


@pytest.mark.parametrize(("how", "stills"), [("preflight", 1), ("native", 2)])
def test_a_grant_taken_away_between_two_viewers_stills_ends_the_view(rig, how, stills):
    desk = rig(click=False)
    store = _watch_once(desk)
    _refuse(desk.bridge, how)
    _watch_once(desk, pictures=0)
    assert desk.bridge.stills == stills and store.stop["reason"] == DENIED
    assert desk.sessions.preview_sessions() == []
    desk.sessions.tick()
    assert desk.bridge.stops == 1


# --- the pointer -------------------------------------------------------------------------------------------------


class _Panel:
    drawn = None

    def label_width(self):
        return 50.0

    def number(self):
        return 900

    def draw(self, plan, pressed):
        self.drawn = plan

    def set_alpha(self, alpha):
        pass

    def move(self, frame):
        pass

    def order_above(self, window_id):
        pass

    def order_front(self):
        pass

    def order_out(self):
        pass


def _pointer(cursor, bounds):
    """A pointer over window 7; ``bounds()`` answers each read of the window list."""
    panel, now = _Panel(), [0.0]

    def rows():
        return [{"id": 900, "bounds": (0, 0, 1, 1), "alpha": 1}, {"id": 7, "bounds": bounds(), "alpha": 1}]

    def pump(seconds):
        now[0] += seconds

    return cursor.Pointer(lambda: panel, rows, lambda: now[0], pump), panel


def test_a_faded_pointer_glides_from_its_spot_of_the_moved_window(cursor):
    bounds = [(100, 100, 200, 150)]
    pointer, _panel = _pointer(cursor, lambda: bounds[0])
    assert pointer.approach(7, (110, 120), lambda: False, 2.0)["status"] == "shown"
    pointer.hide(keep_point=True)  # as after an idle fade
    bounds[0] = (300, 100, 200, 150)
    facts = pointer.approach(7, (350, 150), lambda: False, 2.0)
    assert facts["status"] == "shown" and "path" not in facts and facts["glide_ms"] > 0, facts


def test_a_window_resized_between_the_reads_is_laid_out_as_it_is(cursor):
    first = [(0, 0, 400, 300)]
    pointer, panel = _pointer(cursor, lambda: first.pop() if first else (0, 0, 130, 300))
    assert pointer.approach(7, (100, 50), lambda: False, 2.0)["status"] == "shown"
    assert panel.drawn == cursor.layout((100, 50), (0, 0, 130, 300), 50.0)
