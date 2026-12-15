"""The session pointer (``macos_cursor``): its geometry, its placement rule and its states, with no window.

``Pointer`` runs for real over a fake panel and a simulated front-to-back window list whose ordering obeys (or, for
the fallback cases, ignores) ``order_above``; the clock only moves when the pointer pumps. The glyph itself is drawn
offscreen into a bitmap when AppKit is importable: no window is created, ordered or shown.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

SKILL = pathlib.Path(__file__).resolve().parents[1] / "skills" / "unix_computer_use"


@pytest.fixture(scope="module")
def cursor():
    spec = importlib.util.spec_from_file_location("unix_pointer_under_test", SKILL / "macos_cursor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MARKER, TARGET, OWNER, OTHER, SECOND = 900, 7, 3, 5, 11


class Desk:
    """Front-to-back on-screen rows. ``honour`` False: the window server puts the panel at the top of the normal
    level instead of directly above the target (the outcome this rule must survive)."""

    def __init__(self, rows, *, honour=True, relative=True, lag=0, takes_in=True):
        self.rows = [dict(row) for row in rows]
        self.honour, self.relative = honour, relative  # relative False: a foreign relativeTo takes nothing in
        # lag: an ordering request reaches the list only after this many run-loop turns (AppKit hands it over when
        # the run loop turns); takes_in False: the panel never reaches the on-screen list at all.
        self.lag, self.takes_in = lag, takes_in
        self.pending = []
        self.reads = 0
        self.fail = False
        self.events = []  # ("read", None), ("order", target) and ("state", (frame, alpha, ordered)), in order

    def submit(self, change):
        if not self.takes_in:
            return
        if self.lag:
            self.pending.append([self.lag, change])
        else:
            change()

    def turn(self):
        """One turn of the pointer's run loop: due ordering requests reach the window server, in order."""
        for item in self.pending:
            item[0] -= 1
        due = [change for turns, change in self.pending if turns <= 0]
        self.pending = [item for item in self.pending if item[0] > 0]
        for change in due:
            change()

    def list(self):
        self.reads += 1
        self.events.append(("read", None))
        if self.fail:
            raise RuntimeError("window list unavailable")
        return [dict(row) for row in self.rows]

    def row(self, wid):
        return next((row for row in self.rows if row["id"] == wid), None)

    def place_marker(self, frame):
        marker = self.row(MARKER)
        if marker is not None:
            marker["bounds"] = tuple(frame)

    def order_above(self, target, frame):
        if not self.relative:
            return
        self.rows = [row for row in self.rows if row["id"] != MARKER]
        marker = {"id": MARKER, "bounds": tuple(frame), "alpha": 1.0}
        ids = [row["id"] for row in self.rows]
        index = ids.index(target) if self.honour and target in ids else 0
        self.rows.insert(index, marker)

    def order_front(self, frame):
        self.rows = [row for row in self.rows if row["id"] != MARKER]
        self.rows.insert(0, {"id": MARKER, "bounds": tuple(frame), "alpha": 1.0})

    def order_out(self):
        self.rows = [row for row in self.rows if row["id"] != MARKER]


class Panel:
    def __init__(self, desk, clock):
        self.desk, self.clock = desk, clock
        self.frames, self.alphas, self.draws, self.orders = [], [], [], []
        self.frame = None
        self.alpha, self.ordered = 1.0, False  # an NSPanel starts opaque and out of the list
        self.states = []  # (frame, alpha, ordered) after every change anyone could see

    def _state(self):
        self.states.append((self.frame, self.alpha, self.ordered))
        self.desk.events.append(("state", self.states[-1]))

    def exposed_over(self, rect):
        """Every visible state whose frame crossed ``rect``."""
        return [state for state in self.states if state[1] > 0 and state[2] and state[0] is not None
                and min(state[0][0] + state[0][2], rect[0] + rect[2]) > max(state[0][0], rect[0])
                and min(state[0][1] + state[0][3], rect[1] + rect[3]) > max(state[0][1], rect[1])]

    def number(self):
        return MARKER

    def label_width(self):
        return 62.5

    def draw(self, plan, *, pressed):
        self.draws.append(("pressed" if pressed else "rest", self.clock.now))
        self.move(plan["frame"])

    def move(self, frame):
        self.frame = tuple(frame)
        self.frames.append((self.clock.now, self.frame))
        self.desk.place_marker(frame)
        self._state()

    def set_alpha(self, alpha):
        self.alphas.append(round(alpha, 4))
        self.alpha = alpha
        self._state()

    def order_above(self, target):
        self.orders.append(target)
        self.desk.events.append(("order", target))

        def change():
            self.desk.order_above(target, self.frame)
            self.ordered = self.desk.row(MARKER) is not None
            self._state()

        self.desk.submit(change)

    def order_front(self):
        self.orders.append("front")
        self.desk.events.append(("order", "front"))

        def change():
            self.desk.order_front(self.frame)
            self.ordered = True
            self._state()

        self.desk.submit(change)

    def order_out(self):
        self.orders.append("out")

        def change():
            self.desk.order_out()
            self.ordered = False
            self._state()

        self.desk.submit(change)

    def diagnose(self):
        return {"window": MARKER, "appkit_visible": True, "server_row": None}


class Clock:
    def __init__(self):
        self.now = 50.0

    def __call__(self):
        return self.now

    def pump(self, seconds):
        self.now += max(seconds, 0.001)


def scene(cursor, rows, **kwargs):
    desk, clock = Desk(rows, **kwargs), Clock()
    made = []

    def factory():
        made.append(Panel(desk, clock))
        return made[-1]

    def pump(seconds):
        desk.turn()
        clock.pump(seconds)

    pointer = cursor.Pointer(factory, desk.list, clock, pump)
    return pointer, desk, clock, made


def target_row(bounds=(100, 100, 400, 300)):
    return {"id": TARGET, "bounds": bounds, "alpha": 1.0}


NEVER = lambda: False  # noqa: E731


# --- pure geometry ------------------------------------------------------------------------------------------------


def test_the_ease_is_the_sheet_curve_monotonic_and_fast_out(cursor):
    values = [cursor.ease(i / 20) for i in range(21)]
    assert values[0] == 0 and values[-1] == 1 and values == sorted(values)
    assert cursor.ease(0.25) > 0.6, "cubic-bezier(.32,.72,0,1) has covered most of the way after a quarter"
    assert cursor.EASE_SHEET == (0.32, 0.72, 0.0, 1.0)


def test_a_glide_is_bounded_by_the_motion_tokens(cursor):
    assert cursor.glide_s(0) == 0
    assert cursor.glide_s(1) == pytest.approx(0.12, abs=0.001)
    assert cursor.glide_s(10_000) == 0.34
    assert cursor.glide_s(200) < cursor.glide_s(400) <= 0.34


def test_the_tip_is_the_point_and_the_capsule_moves_inside_the_window(cursor):
    plan = cursor.layout((300, 200), (100, 100, 400, 300), 62.5)
    x, y, w, h = plan["frame"]
    assert (x + plan["tip"][0], y + plan["tip"][1]) == (300, 200)
    lx, ly, lw, lh = plan["label"]
    assert lx > plan["tip"][0] and ly > plan["tip"][1] and lw == 62.5 + 16 and lh == 22
    near = cursor.layout((495, 395), (100, 100, 400, 300), 62.5)
    nx, ny = near["frame"][:2]
    assert (nx + near["tip"][0], ny + near["tip"][1]) == (495, 395)
    llx, lly, llw, llh = near["label"]
    assert llx + llw < near["tip"][0] and lly + llh < near["tip"][1], "the capsule moved left and above"
    assert nx + llx >= 100 and ny + lly >= 100, "inside the window"
    tiny = cursor.layout((101, 101), (100, 100, 20, 20), 62.5)
    assert tiny["label"][0] > tiny["tip"][0], "no room on either side: it stays where it reads"


@pytest.mark.parametrize("rows,status", [
    (None, "unknown"),
    ([target_row()], "marker_unlisted"),
    ([{"id": MARKER, "bounds": (0, 0, 10, 10)}], "target_unlisted"),
    ([target_row(), {"id": MARKER, "bounds": (150, 150, 100, 50)}], "below_target"),
    ([{"id": MARKER, "bounds": None}, target_row()], "unknown"),
])
def test_placement_refuses_what_it_cannot_prove(cursor, rows, status):
    assert cursor.placement(rows, MARKER, TARGET)["status"] == status


def test_placement_requires_no_window_between_marker_and_target_across_the_whole_frame(cursor):
    marker = {"id": MARKER, "bounds": (150, 150, 110, 50), "alpha": 1.0}
    crossing = {"id": OTHER, "bounds": (250, 190, 100, 100), "alpha": 1.0}  # touches only the capsule's corner
    apart = {"id": OTHER, "bounds": (600, 600, 50, 50), "alpha": 1.0}
    invisible = {"id": OTHER, "bounds": (100, 100, 900, 900), "alpha": 0.0}
    unread = {"id": OTHER, "bounds": None, "alpha": 1.0}
    assert cursor.placement([marker, crossing, target_row()], MARKER, TARGET) == {"status": "occluded", "by": OTHER}
    assert cursor.placement([marker, unread, target_row()], MARKER, TARGET)["status"] == "occluded"
    assert cursor.placement([marker, apart, target_row()], MARKER, TARGET) == {"status": "above_target"}
    assert cursor.placement([marker, invisible, target_row()], MARKER, TARGET) == {"status": "above_target"}
    owner_above = {"id": OWNER, "bounds": (240, 140, 100, 100), "alpha": 1.0}
    assert cursor.placement([owner_above, marker, target_row()], MARKER, TARGET) == {"status": "above_target",
                                                                                   "covered": True}


# --- the pointer --------------------------------------------------------------------------------------------------


def test_the_first_action_fades_in_at_the_point_and_reports_shown_from_the_list_read(cursor):
    pointer, desk, clock, made = scene(cursor, [target_row()])
    started = clock.now
    facts = pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    assert facts["status"] == "shown" and facts["evidence"] == "window_list"
    assert facts["glide_ms"] == 0 and facts["fade_ms"] == 180 and facts["at"] == [300, 200]
    panel, = made
    assert panel.orders == [TARGET] and panel.alphas[0] == 0.0 and panel.alphas[-1] == 1.0
    assert all(frame == panel.frames[0][1] for _t, frame in panel.frames), "no glide on the first action"
    assert 0.18 <= clock.now - started < 0.25
    assert [row["id"] for row in desk.rows] == [MARKER, TARGET]


def test_the_next_action_glides_from_the_last_point_on_the_curve(cursor):
    pointer, desk, clock, made = scene(cursor, [target_row()])
    pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    panel, = made
    panel.frames.clear()
    began = clock.now
    facts = pointer.approach(TARGET, (450, 350), NEVER, 2.0)
    assert facts["status"] == "shown" and facts["fade_ms"] == 0 and 120 <= facts["glide_ms"] <= 340
    xs = [frame[0] for _t, frame in panel.frames]
    assert xs == sorted(xs) and xs[0] < xs[-1] and len(xs) > 5, "frame by frame toward the point"
    half = next(x for t, (x, *_rest) in panel.frames if t - began >= facts["glide_ms"] / 2000)
    assert half - xs[0] > 0.8 * (xs[-1] - xs[0]), "the sheet curve covers most of the way early"
    assert clock.now - began == pytest.approx(facts["glide_ms"] / 1000, abs=0.03)


def test_motion_takes_at_most_half_the_budget(cursor):
    pointer, desk, clock, made = scene(cursor, [target_row()])
    began = clock.now
    facts = pointer.approach(TARGET, (300, 200), NEVER, 0.1)
    assert facts["status"] == "shown" and facts["fade_ms"] <= 50 and clock.now - began <= 0.08


def test_a_cancellation_during_the_glide_returns_none(cursor):
    pointer, desk, clock, made = scene(cursor, [target_row()])
    pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    deadline = clock.now + 0.05
    assert pointer.approach(TARGET, (450, 350), lambda: clock.now >= deadline, 2.0) is None


def test_an_overlapping_owner_window_between_hides_the_pointer_after_one_reorder(cursor):
    owner = {"id": OWNER, "bounds": (280, 190, 200, 120), "alpha": 1.0}
    pointer, desk, clock, made = scene(cursor, [owner, target_row()], honour=False)
    facts = pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    assert facts == {"status": "hidden", "reason": "occluded", "by": OWNER}
    panel, = made
    assert panel.orders == [TARGET, TARGET, "out"], "ordered, judged, ordered once more, then hidden"
    assert MARKER not in [row["id"] for row in desk.rows] and not pointer.visible


def test_a_window_server_that_honours_the_order_keeps_the_pointer_under_the_owner_window(cursor):
    owner = {"id": OWNER, "bounds": (280, 190, 200, 120), "alpha": 1.0}
    pointer, desk, clock, made = scene(cursor, [owner, target_row()])
    facts = pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    assert facts["status"] == "covered" and facts["evidence"] == "window_list"
    assert [row["id"] for row in desk.rows] == [OWNER, MARKER, TARGET]


def test_a_panel_the_window_server_would_not_take_in_goes_to_the_front_under_the_same_rule(cursor):
    pointer, desk, clock, made = scene(cursor, [target_row()], relative=False)
    facts = pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    assert facts["status"] == "shown" and facts["ordering"] == "front"
    assert made[0].orders == [TARGET, TARGET, "front"]
    owner = {"id": OWNER, "bounds": (280, 190, 200, 120), "alpha": 1.0}
    pointer, desk, clock, made = scene(cursor, [owner, target_row()], relative=False)
    assert pointer.approach(TARGET, (300, 200), NEVER, 2.0) == {"status": "hidden", "reason": "occluded", "by": OWNER}
    assert made[0].orders[-1] == "out" and not pointer.visible


def test_a_panel_taken_in_when_the_run_loop_turns_is_judged_then_and_shown(cursor):
    """The field's ``marker_unlisted``: every read made at once after an ordering request missed the panel, which
    AppKit hands to the window server only when the run loop turns."""
    pointer, desk, clock, made = scene(cursor, [target_row()], lag=1)
    started = clock.now
    facts = pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    assert facts["status"] == "shown" and facts["evidence"] == "window_list" and "ordering" not in facts
    assert facts["take_in"] == {"at_once": False, "waited_ms": 17}, "the read made at once missed it: a fact only"
    assert facts["fade_ms"] == 180 and made[0].orders == [TARGET], "judged once, after one turn"
    assert [row["id"] for row in desk.rows] == [MARKER, TARGET]
    assert clock.now - started < 0.25
    since = len(desk.events)
    facts = pointer.approach(TARGET, (450, 350), NEVER, 2.0)
    assert facts["status"] == "shown" and "take_in" not in facts and facts["glide_ms"] > 0, "already listed in sight"
    assert ("order", TARGET) not in desk.events[since:], "never reorder a visible marker"


def test_a_panel_taken_in_two_turns_late_is_still_waited_for(cursor):
    pointer, desk, clock, made = scene(cursor, [target_row()], lag=3)
    facts = pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    assert facts["status"] == "shown" and facts["take_in"]["at_once"] is False
    assert 40 <= facts["take_in"]["waited_ms"] <= 60 and made[0].orders == [TARGET]


def test_a_panel_the_window_server_never_lists_is_hidden_with_its_own_facts_within_the_wait(cursor):
    pointer, desk, clock, made = scene(cursor, [target_row()], takes_in=False)
    started = clock.now
    facts = pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    assert facts["status"] == "hidden" and facts["reason"] == "marker_unlisted" and "evidence" not in facts
    take_in = facts["take_in"]
    assert take_in["at_once"] is False and take_in["panel"] == {"window": MARKER, "appkit_visible": True,
                                                                "server_row": None}
    assert made[0].orders == [TARGET, TARGET, "front", "out"], "the same fallbacks, each read after a turn"
    assert clock.now - started <= cursor.SETTLE_S + 3 * cursor.FRAME_S + 0.01, "one bounded wait per judgment"
    assert not pointer.visible and made[0].exposed_over((0, 0, 2000, 2000)) == []


def test_a_surface_without_a_diagnosis_still_reports_marker_unlisted(cursor):
    pointer, desk, clock, made = scene(cursor, [target_row()], takes_in=False)
    pointer._factory = lambda: type("Bare", (Panel,), {"diagnose": None})(desk, clock)
    facts = pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    assert facts["reason"] == "marker_unlisted" and facts["take_in"]["panel"] is None


def test_a_late_take_in_keeps_its_wait_inside_the_motion_budget(cursor):
    pointer, desk, clock, made = scene(cursor, [target_row()], lag=2)
    began = clock.now
    facts = pointer.approach(TARGET, (300, 200), NEVER, 0.1)
    assert facts["status"] == "shown" and clock.now - began <= 0.08 + cursor.FRAME_S


def test_nothing_is_shown_over_a_window_that_blocks_the_point(cursor):
    owner = {"id": OWNER, "bounds": (280, 190, 200, 120), "alpha": 1.0}
    pointer, desk, clock, made = scene(cursor, [owner, target_row()], honour=False)
    assert pointer.approach(TARGET, (300, 200), NEVER, 2.0)["status"] == "hidden"
    assert made[0].exposed_over(owner["bounds"]) == [], "judged at alpha 0: no fade over the owner's window"


def test_a_glide_whose_way_crosses_a_window_jumps_instead_of_passing_over_it(cursor):
    owner = {"id": OWNER, "bounds": (280, 230, 60, 60), "alpha": 1.0}  # between the two points, under neither
    pointer, desk, clock, made = scene(cursor, [owner, target_row()], honour=False)
    assert pointer.approach(TARGET, (150, 150), NEVER, 2.0)["status"] == "shown"
    panel, = made
    facts = pointer.approach(TARGET, (400, 330), NEVER, 2.0)
    assert facts["status"] == "shown" and facts["path"] == "jumped" and facts["glide_ms"] == 0 and facts["fade_ms"] == 180
    assert panel.exposed_over(owner["bounds"]) == [], "never drawn over the window it may not cover"
    assert panel.frame[:2] == cursor.layout((400, 330), (100, 100, 400, 300), 62.5)["frame"][:2]


def test_a_glide_under_a_window_that_lies_above_the_pointer_is_travelled(cursor):
    owner = {"id": OWNER, "bounds": (280, 230, 60, 60), "alpha": 1.0}
    pointer, desk, clock, made = scene(cursor, [owner, target_row()])  # the window server honours the order
    pointer.approach(TARGET, (150, 150), NEVER, 2.0)
    facts = pointer.approach(TARGET, (400, 330), NEVER, 2.0)
    assert facts["status"] == "shown" and "path" not in facts and facts["glide_ms"] > 0
    assert [row["id"] for row in desk.rows] == [OWNER, MARKER, TARGET], "it passed beneath, never over, that window"


def test_a_glide_toward_a_blocked_point_shows_nothing_there(cursor):
    owner = {"id": OWNER, "bounds": (380, 310, 80, 60), "alpha": 1.0}  # over the destination only
    pointer, desk, clock, made = scene(cursor, [owner, target_row()], honour=False)
    assert pointer.approach(TARGET, (150, 150), NEVER, 2.0)["status"] == "shown"
    panel, = made
    assert pointer.approach(TARGET, (400, 330), NEVER, 2.0) == {"status": "hidden", "reason": "occluded", "by": OWNER}
    assert panel.exposed_over(owner["bounds"]) == [] and not pointer.visible


def seen_before_judged(desk, since, shown_at):
    """States, from event ``since`` on, in which the panel could be seen (alpha above 0, ordered in) at a frame other
    than ``shown_at`` before the placement read (after the target bounds read or an ordering)."""
    reads = 0
    seen = []
    for kind, value in desk.events[since:]:
        if kind == "order":
            reads = 1
        elif kind == "read":
            reads += 1
        elif reads < 2 and value[1] > 0 and value[2] and value[0] != shown_at:
            seen.append(value)
    return seen


def second_row(bounds=(600, 100, 400, 300)):
    return {"id": SECOND, "bounds": bounds, "alpha": 1.0}


def test_a_shown_pointer_sent_to_another_window_is_judged_there_before_it_can_be_seen(cursor):
    pointer, desk, clock, made = scene(cursor, [target_row(), second_row()])
    assert pointer.approach(TARGET, (300, 200), NEVER, 2.0)["status"] == "shown"
    panel, = made
    shown_at, since = panel.frame, len(desk.events)
    facts = pointer.approach(SECOND, (700, 200), NEVER, 2.0)
    assert facts["status"] == "shown" and facts["fade_ms"] == 180 and facts["glide_ms"] == 0 and "path" not in facts
    assert seen_before_judged(desk, since, shown_at) == [], "never relocated in sight before the read"
    left = next(state for kind, state in desk.events[since:] if kind == "state" and state[0] != shown_at)
    assert left[1] == 0, "it vanishes before it leaves the first window"
    assert pointer.window_id == SECOND and [row["id"] for row in desk.rows] == [TARGET, MARKER, SECOND]


def test_a_shown_pointer_sent_to_a_blocked_point_in_another_window_shows_nothing_there(cursor):
    owner = {"id": OWNER, "bounds": (650, 150, 200, 120), "alpha": 1.0}  # over the second window's point
    pointer, desk, clock, made = scene(cursor, [target_row(), owner, second_row()], honour=False)
    assert pointer.approach(TARGET, (300, 200), NEVER, 2.0)["status"] == "shown"
    panel, = made
    assert pointer.approach(SECOND, (700, 200), NEVER, 2.0) == {"status": "hidden", "reason": "occluded", "by": OWNER}
    assert panel.exposed_over(owner["bounds"]) == [] and not pointer.visible


def test_a_shown_pointer_takes_a_new_layout_only_after_the_read_clears_it(cursor):
    pointer, desk, clock, made = scene(cursor, [target_row()])
    assert pointer.approach(TARGET, (300, 200), NEVER, 2.0)["status"] == "shown"
    panel, = made
    shown_at, since, alphas = panel.frame, len(desk.events), len(panel.alphas)
    near_edge = (495, 395)  # the capsule moves left of and above the arrow: a wider frame at the old point
    plan = cursor.layout(near_edge, (100, 100, 400, 300), 62.5)
    assert plan["frame"][2:] != shown_at[2:]
    facts = pointer.approach(TARGET, near_edge, NEVER, 2.0)
    assert facts["status"] == "shown" and facts["fade_ms"] == 0 and facts["glide_ms"] > 0 and "path" not in facts
    assert seen_before_judged(desk, since, shown_at) == [], "the new layout is drawn only after the read"
    assert all(alpha == 1.0 for alpha in panel.alphas[alphas:]), "no blink: a cleared way is glided in sight"
    assert panel.frame == plan["frame"]


def test_a_new_layout_whose_frame_at_the_old_point_crosses_a_window_is_not_shown_there(cursor):
    owner = {"id": OWNER, "bounds": (210, 165, 50, 20), "alpha": 1.0}  # under the new layout at the old point only
    pointer, desk, clock, made = scene(cursor, [owner, target_row()], honour=False)
    assert pointer.approach(TARGET, (300, 200), NEVER, 2.0)["status"] == "shown"
    panel, = made
    assert panel.exposed_over(owner["bounds"]) == []
    facts = pointer.approach(TARGET, (495, 395), NEVER, 2.0)
    assert facts["status"] == "shown" and facts["path"] == "jumped" and facts["fade_ms"] == 180
    assert panel.exposed_over(owner["bounds"]) == [], "the wider frame never stood over that window"


def test_following_a_moved_target_never_moves_the_pointer_over_a_blocking_window(cursor):
    owner = {"id": OWNER, "bounds": (330, 180, 100, 100), "alpha": 1.0}
    pointer, desk, clock, made = scene(cursor, [owner, target_row()], honour=False)
    assert pointer.approach(TARGET, (150, 200), NEVER, 2.0)["status"] == "shown"
    pointer.release()
    panel, = made
    desk.row(TARGET)["bounds"] = (300, 100, 400, 300)  # the followed point now falls under the owner's window
    clock.now += cursor.TRACK_S
    pointer.tick()
    assert not pointer.visible and panel.exposed_over(owner["bounds"]) == []


def test_a_window_that_does_not_cross_the_pointer_lets_it_show_at_the_top(cursor):
    apart = {"id": OWNER, "bounds": (900, 900, 100, 100), "alpha": 1.0}
    pointer, desk, clock, made = scene(cursor, [apart, target_row()], honour=False)
    assert pointer.approach(TARGET, (300, 200), NEVER, 2.0)["status"] == "shown"


@pytest.mark.parametrize("trouble", ["target_gone", "list_fails", "factory_fails"])
def test_what_cannot_be_proved_is_not_shown(cursor, trouble):
    pointer, desk, clock, made = scene(cursor, [target_row()])
    if trouble == "target_gone":
        desk.rows = []
    elif trouble == "list_fails":
        desk.fail = True
    else:
        pointer._factory = lambda: (_ for _ in ()).throw(RuntimeError("no window server"))
    facts = pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    expected = {"target_gone": "hidden", "list_fails": "hidden", "factory_fails": "unavailable"}[trouble]
    assert facts["status"] == expected and "evidence" not in facts and not pointer.visible
    if trouble == "factory_fails":
        assert "no window server" in facts["problem"]
        pointer._factory = lambda: pytest.fail("a failed panel is not rebuilt on every action")
        assert pointer.approach(TARGET, (300, 200), NEVER, 2.0)["status"] == "unavailable"


def test_a_panel_that_raises_mid_motion_is_hidden_and_reported(cursor):
    pointer, desk, clock, made = scene(cursor, [target_row()])
    pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    panel, = made
    panel.move = lambda frame: (_ for _ in ()).throw(RuntimeError("panel gone"))
    facts = pointer.approach(TARGET, (450, 350), NEVER, 2.0)
    assert facts["status"] == "unavailable" and "panel gone" in facts["problem"] and not pointer.visible


def test_the_press_is_colour_only_held_for_the_tone_and_released(cursor):
    pointer, desk, clock, made = scene(cursor, [target_row()])
    pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    panel, = made
    frame = panel.frame
    pointer.press()
    pressed_at = panel.draws[-1][1]
    assert panel.draws[-1][0] == "pressed" and panel.frame == frame, "no sink, no lift"
    pointer.release()
    kind, released_at = panel.draws[-1]
    assert kind == "rest" and released_at - pressed_at >= cursor.PRESS_S and panel.frame == frame


def test_tracking_follows_a_moved_target_hides_when_it_goes_and_fades_when_idle(cursor):
    pointer, desk, clock, made = scene(cursor, [target_row()])
    pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    pointer.release()
    panel, = made
    before = panel.frame
    desk.row(TARGET)["bounds"] = (130, 90, 400, 300)
    clock.now += cursor.TRACK_S
    pointer.tick()
    assert panel.frame[:2] == (before[0] + 30, before[1] - 10) and pointer.point == (330, 190)
    clock.now += 0.1
    pointer.tick()
    assert panel.frame[:2] == (before[0] + 30, before[1] - 10), "looks are TRACK_S apart"
    clock.now += cursor.IDLE_S
    pointer.tick()
    assert not pointer.visible and panel.orders[-1] == "out" and panel.alphas[-1] < 0.05
    began = clock.now
    facts = pointer.approach(TARGET, (430, 290), NEVER, 2.0)
    assert facts["fade_ms"] == 180 and facts["glide_ms"] > 0, "it comes back where it was and glides on"
    assert clock.now - began >= 0.18 + facts["glide_ms"] / 1000 - 0.02
    desk.rows = [row for row in desk.rows if row["id"] != TARGET]
    clock.now += cursor.TRACK_S
    pointer.tick()
    assert not pointer.visible and pointer.point is None


@pytest.mark.parametrize('when', ['tracking', 'before_glide', 'during_glide'])
def test_visible_pointer_hides_without_reordering_when_another_window_comes_between(cursor, when):
    pointer, desk, clock, made = scene(cursor, [target_row()], honour=False)
    pointer.approach(TARGET, (300, 200), NEVER, 2.0)
    panel, = made

    def obstruct():
        if not desk.row(OWNER):
            desk.rows.insert(1, {"id": OWNER, "bounds": (250, 150, 300, 200), "alpha": 1.0})
        return False

    if when != 'during_glide':
        obstruct()
    if when == 'tracking':
        clock.now += cursor.TRACK_S
        pointer.tick()
    else:
        assert pointer.approach(TARGET, (400, 260), obstruct, 2.0)['reason'] == 'occluded'
    assert not pointer.visible and panel.orders == [TARGET, 'out']


def test_the_native_panel_flips_each_frame_about_the_main_display_height_it_reads_then(cursor):
    """A display reconfigured during a session (an external display made main) moves AppKit's origin: a draw and the
    moves after it convert with the height read at that moment, never one kept from when the panel was built."""
    from types import SimpleNamespace

    heights = iter([1117.0, 1080.0, 1080.0])  # the built-in display, then a 1920 x 1080 one made main
    quartz = SimpleNamespace(CGMainDisplayID=lambda: 1,
                             CGDisplayBounds=lambda _id: SimpleNamespace(size=SimpleNamespace(height=next(heights))))
    calls = []
    panel = object.__new__(cursor.NativePanel)  # no AppKit: the conversion and its two callers over fakes
    panel.quartz = quartz
    panel._panel = SimpleNamespace(setFrame_display_=lambda frame, _display: calls.append(frame),
                                   setFrameOrigin_=calls.append, displayIfNeeded=lambda: None)
    panel._view = SimpleNamespace(setFrame_=lambda _frame: None, setNeedsDisplay_=lambda _flag: None)
    panel.draw({"frame": (100.0, 200.0, 60.0, 40.0)}, pressed=False)
    panel.move((100.0, 200.0, 60.0, 40.0))
    panel.move((300.0, 50.0, 60.0, 40.0))
    assert calls == [((100.0, 877.0), (60.0, 40.0)), (100.0, 840.0), (300.0, 990.0)]


# --- the glyph, drawn offscreen -----------------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="AppKit")
def test_the_glyph_is_solid_crimson_with_a_white_label_and_presses_darker(cursor):
    kit = pytest.importorskip("AppKit")
    quartz = pytest.importorskip("Quartz")
    label_w = cursor.label_width(kit)
    assert 40 < label_w < 90, "12 px semibold 'Ouroboros'"
    plan = cursor.layout((300, 200), (100, 100, 600, 400), label_w)
    w, h = int(plan["frame"][2]) + 1, int(plan["frame"][3]) + 1

    def render(pressed):
        rep = kit.NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(  # noqa: E501
            None, w, h, 8, 4, True, False, kit.NSCalibratedRGBColorSpace, 0, 0)
        context = kit.NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep)
        flipped = kit.NSGraphicsContext.graphicsContextWithCGContext_flipped_(context.CGContext(), True)
        kit.NSGraphicsContext.saveGraphicsState()
        try:
            kit.NSGraphicsContext.setCurrentContext_(flipped)
            quartz.CGContextTranslateCTM(flipped.CGContext(), 0, h)
            quartz.CGContextScaleCTM(flipped.CGContext(), 1, -1)
            cursor.draw_glyph(kit, plan, pressed)
        finally:
            kit.NSGraphicsContext.restoreGraphicsState()
        return rep

    def rgb(rep, x, y):
        colour = rep.colorAtX_y_(int(x), int(y)).colorUsingColorSpace_(kit.NSColorSpace.sRGBColorSpace())
        return tuple(round(c * 255) for c in (colour.redComponent(), colour.greenComponent(), colour.blueComponent()))

    tip_x, tip_y = plan["tip"]
    inside = (tip_x + 3, tip_y + 9)  # within the arrow's body
    rest, pressed = render(False), render(True)
    assert max(abs(a - b) for a, b in zip(rgb(rest, *inside), cursor.CRIMSON)) <= 3
    assert max(abs(a - round(b * cursor.PRESS_SOLID)) for a, b in zip(rgb(pressed, *inside), cursor.CRIMSON)) <= 3
    lx, ly, lw, lh = plan["label"]
    capsule = [rgb(rest, x, ly + lh / 2) for x in range(int(lx + 8), int(lx + lw - 8))]
    assert any(min(p) > 200 for p in capsule), "white ink on the capsule"
    assert any(max(abs(a - b) for a, b in zip(p, cursor.CRIMSON)) <= 3 for p in capsule), "crimson capsule fill"
    assert rest.colorAtX_y_(int(lx + lw + 2), int(tip_y)).alphaComponent() < 0.05, "no halo beside the capsule"
