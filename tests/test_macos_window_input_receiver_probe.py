"""Owned-window qualification through an isolated built-in install and real task MCP calls.

Run only via tests._run_window_input_receiver after the owner's warning and hands-off
interval. This fixture never screenshots a display. The Hub's isolated Chrome experiment
is a separate consumer of the same parent-owned GUI interval.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import threading
import time
import uuid

import pytest

from ouroboros.loop_tool_execution import _execute_with_timeout
from tests._window_capture_observer import capture_server, desktop_available, wait_for
from tests.test_batch4_producer_custody import _registry
from tests.test_invocation_ownership import owner
from tests.test_unix_computer_use_stream_native import REPO, SKILL, _images, _rows, connected_skill, mcp_facts, tool

ARMS = ("bare_pid", "window_stamps", "window_local", "extra_fields", "skylight")
COUNT = 112
FIXTURES = REPO / "tests" / "fixtures"


class Receiver:
    def __init__(self, stack, binary, role, root):
        self.path = root / f"{role}.jsonl"
        title = f"OB-input-QA-{uuid.uuid4().hex[:12]}"
        self.child = subprocess.Popen([str(binary), role, title, str(self.path)], stdin=subprocess.PIPE, text=True)
        stack.callback(self.stop)
        self.ready = self.wait("ready")
        assert self.ready["pid"] == self.child.pid

    def rows(self):
        return _rows(self.path)

    def wait(self, event, after=0, timeout=5):
        return wait_for(lambda: next((r for r in self.rows()[after:] if r["event"] == event), None), seconds=timeout)

    def send(self, command):
        assert self.child.poll() is None
        self.child.stdin.write(command + "\n")
        self.child.stdin.flush()

    def stop(self):
        if self.child.poll() is None:
            self.child.stdin.close()
            try:
                self.child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait(timeout=2)


def seeds(root, mode):
    """Exact mode installs from the repository, including its selected production poster."""
    if mode == "exact":
        return REPO, None
    seed = root / "seed"
    skill = seed / "skills" / SKILL
    shutil.copytree(REPO / "skills" / SKILL, skill, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copyfile(REPO / "skills" / "builtin.json", skill.parent / "builtin.json")
    stream = skill / "macos_stream.py"
    original = stream.read_text()
    changed = original.replace("MAX_WIDTH, MAX_HEIGHT = 1280, 800", "MAX_WIDTH, MAX_HEIGHT = 320, 200")
    assert changed != original
    stream.write_text(changed)
    control = root / "arm.txt"
    control.write_text("bare_pid\n")
    route = skill / "macos_route.py"
    with route.open("a") as file:
        file.write(f"\nPROBE_CONTROL = {str(control)!r}\n")
        file.write((FIXTURES / "macos_window_input_routes.py").read_text())
    return seed, control


def point_from_png(png):
    """Find the centres of separated, painted receiver marks in the actual model image."""
    from PIL import Image

    with Image.open(io.BytesIO(png)) as im:
        rgb = im.convert("RGB")
        pixels = rgb.load()
        marks = []
        for band in range(3):
            xs, ys = [], []
            thirds = (0, 0.32, 0.62, 1)
            for x in range(int(rgb.width * thirds[band]), int(rgb.width * thirds[band + 1])):
                for y in range(rgb.height):
                    r, g, b = pixels[x, y]
                    if r < 70 and g > 150 and b > 190:
                        xs.append(x)
                        ys.append(y)
            assert len(xs) > 20, "the model PNG did not show all three target marks"
            marks.append(((min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2))
        return rgb.size, marks


def window_order(ids):
    import Quartz as q

    rows = q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly, q.kCGNullWindowID) or []
    owned = {row[q.kCGWindowNumber]: row for row in rows if row[q.kCGWindowNumber] in ids}
    return list(owned), owned


def cursor_window(pid, target_id, decoy_id, point):
    """Only report the marker and its relation to the owned receiver windows."""
    import Quartz as q

    rows = q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly, q.kCGNullWindowID) or []
    order = [row[q.kCGWindowNumber] for row in rows]
    owned = [row for row in rows if row[q.kCGWindowOwnerPID] == pid]
    result = {"ids": [row[q.kCGWindowNumber] for row in owned], "pinned": False, "at_point": False,
              "uptime_ns": uptime_ns()}
    if len(owned) == 1 and target_id in order and decoy_id in order:
        index = order.index(result["ids"][0])
        bounds = dict(owned[0][q.kCGWindowBounds])
        x, y = point
        left, top, width, height = (bounds[key] for key in ("X", "Y", "Width", "Height"))
        result.update(bounds=bounds,
                      pinned=order.index(decoy_id) < index == order.index(target_id) - 1,
                      at_point=(min(abs(x - left), abs(x - left - width + 1)) <= 2
                                and min(abs(y - top), abs(y - top - height + 1)) <= 2))
    return result


def uptime_ns():
    return time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)


def pointer():
    import Quartz as q

    p = q.CGEventGetLocation(q.CGEventCreate(None))
    return p.x, p.y


@contextlib.contextmanager
def sample_pointer():
    """Sample during dispatch as well as at its edges, keeping only equality evidence."""
    import objc

    origin = pointer()
    stop = threading.Event()
    observation = {"samples": 0, "unchanged": True}

    def poll():
        while not stop.wait(0.01):
            with objc.autorelease_pool():
                observation["unchanged"] &= pointer() == origin
                observation["samples"] += 1

    worker = threading.Thread(target=poll, name="owned receiver pointer witness", daemon=True)
    worker.start()
    try:
        yield observation
    finally:
        stop.set()
        worker.join(timeout=1)
        observation["unchanged"] &= not worker.is_alive() and pointer() == origin


def expected_point(rect, bounds, px, py):
    sx, sy, sw, sh = rect
    x = (px - sx) * bounds["Width"] / sw
    y = (py - sy) * bounds["Height"] / sh
    return (bounds["X"] + x, bounds["Y"] + y), (x, bounds["Height"] - y)


def swatch_and_crimson(png, swatch):
    """Witness repaint and possible marker bleed in the actual selected-window PNG."""
    from PIL import Image

    with Image.open(io.BytesIO(png)) as im:
        rgb = im.convert("RGB")
        patch = rgb.crop((0, 0, rgb.width // 4, rgb.height // 2))
        if swatch == "yellow":
            count = sum(r > 195 and g > 180 and b < 80 for r, g, b in patch.getdata())
        else:
            count = sum(r < 70 and g < 80 and b > 190 for r, g, b in patch.getdata())
        crimson = sum(r > 160 and g < 90 and b < 115 for r, g, b in rgb.getdata())
    return count, crimson


def retain_png(path, png):
    path.write_bytes(png)
    return {"file": path.name, "sha256": hashlib.sha256(png).hexdigest()}


def probe_cursor(invoke, target, marker, frame, png, path, evidence, deadline):
    cursor_before = marker()
    evidence["marker_before_repaint"] = cursor_before
    if not cursor_before["ids"]:
        return False

    offset = len(target.rows())
    target.send("repaint")
    repaint = target.wait("repainted", offset, timeout=0.6)
    swatch = repaint["swatch"]
    before_count, _ = swatch_and_crimson(png, swatch)
    floor = seq_before = frame["seq"]
    fresh = None
    after_count = crimson = None
    while time.monotonic() < deadline:
        _, after = invoke("frame", {"after_seq": floor, "wait_ms": 200})
        if after.get("png") is not None and after["seq"] > floor:
            floor = after["seq"]
            fresh = after["png"]
            after_count, crimson = swatch_and_crimson(fresh, swatch)
            if after_count > 20:
                break
        if not marker()["ids"]:
            break

    cursor_after = marker()
    evidence.update(marker_after_frame=cursor_after, repaint=repaint, seq_after=floor,
                    swatch_pixels_before=before_count, swatch_pixels_after=after_count, crimson_pixels=crimson)
    if fresh is not None:
        evidence["fresh_png"] = retain_png(path, fresh)
    return (fresh is not None and before_count <= 20 and after_count is not None and after_count > 20
            and floor > seq_before and crimson == 0
            and cursor_before["ids"] == cursor_after["ids"]
            and all(row["pinned"] and row["at_point"] and row["exposed_beside_decoy"]
                    for row in (cursor_before, cursor_after)))


def probe_arm(invoke, server, target, decoy, decoy_id, click_index, path, evidence, *, stress):
    """Measure the button action, stock event path, and the post-click marker independently."""
    target_id = target.ready["window"]
    evidence.update(window=target_id, decoy=decoy_id, button=click_index)
    target_offset = len(target.rows())
    target.send("ping")
    target.wait("pong", target_offset, timeout=0.6)
    decoy.send(f"front {click_index}")

    def foreground_decoy():
        order, windows = window_order({target_id, decoy_id})
        offset = len(decoy.rows())
        decoy.send("state")
        state = decoy.wait("state", offset, timeout=0.45)
        evidence.update(owned_order=order, decoy_setup=state)
        if order == [decoy_id, target_id] and state["key"] and state["text_responder"] and state["active"]:
            return windows

    windows = wait_for(foreground_decoy, seconds=2)
    target_bounds = windows[target_id]["kCGWindowBounds"]
    decoy_bounds = windows[decoy_id]["kCGWindowBounds"]
    _, frame = invoke("frame", {"wait_ms": 1800}, want="ready")
    png = frame.pop("png")
    evidence.update(png=retain_png(path.with_name(path.stem + "-before.png"), png), seq_before=frame["seq"],
                    stream_reported=frame["stream_reported"])
    size, marks = point_from_png(png)
    native_width = target_bounds["Width"] * frame["stream_reported"]["scale_factor"]
    x, y = marks[click_index]
    global_at, local_at = expected_point(frame["click_content_rect"], target_bounds, x, y)
    native_mark = target.ready["marks"][click_index]
    evidence.update(png_size=size, native_width=native_width, point=[x, y],
                    expected_global=global_at, expected_local=local_at, view_mark=native_mark)
    if stress:
        assert native_width > size[0] * 1.15 and size[0] <= 320, "discovery PNG did not exercise downscaling"
    # The Swift view reports its own mark centres without using the stream transform.
    assert max(abs(a - b) for a, b in zip(global_at, native_mark["global"])) <= 3, "PNG-to-global mismatch"
    assert max(abs(a - b) for a, b in zip(local_at, native_mark["local"])) <= 3, "PNG-to-window mismatch"
    gx, gy = global_at
    assert decoy_bounds["X"] <= gx < decoy_bounds["X"] + decoy_bounds["Width"]
    assert decoy_bounds["Y"] <= gy < decoy_bounds["Y"] + decoy_bounds["Height"]
    target_offset, decoy_offset = len(target.rows()), len(decoy.rows())

    def marker():
        witness = cursor_window(server.pid, target_id, decoy_id, global_at)
        bounds = witness.get("bounds")
        # The click is covered. Some of the marker must extend beside the decoy.
        witness["exposed_beside_decoy"] = bool(
            bounds and bounds["X"] + bounds["Width"] > decoy_bounds["X"] + decoy_bounds["Width"] + 8)
        return witness

    decoy.send(f"type {COUNT}")
    decoy.wait("key", decoy_offset, timeout=0.8)
    with sample_pointer() as pointer_during:
        posted_at = uptime_ns()
        _, click = invoke("click", {"click_frame": frame["click_frame"], "x": x, "y": y})
        answered_at = uptime_ns()
        evidence.update(click=click, click_requested_ns=posted_at, click_returned_ns=answered_at)
        # The cursor lifetime is 1.5 s. Demand an identified repaint between two
        # observations of the same marker, while the marker can still be present.
        try:
            evidence["cursor_pass"] = probe_cursor(
                invoke, target, marker, frame, png, path, evidence, time.monotonic() + 1.05)
        except (AssertionError, KeyError, OSError) as exc:
            evidence["cursor_error"] = f"{type(exc).__name__}: {exc}"
            evidence["cursor_pass"] = False
        try:
            typed = decoy.wait("typed", decoy_offset, timeout=3.4)
        except AssertionError:
            typed = {"exact": False, "reason": "canary did not complete"}

    offset = len(decoy.rows())
    decoy.send("state")
    after = decoy.wait("state", offset, timeout=0.6)
    target_log = target.rows()[target_offset:]
    decoy_log = decoy.rows()[decoy_offset:]
    logs = target_log if target is decoy else target_log + decoy_log
    queued = [r for r in logs if r["event"] == "queued_mouse"]
    window_dispatch = [r for r in logs if r["event"] == "window_mouse"]
    effects = [r for r in logs if r["event"] == "effect"]
    key_times = [r["uptime_ns"] for r in decoy_log if r["event"] == "key" and r["window"] == decoy_id]
    focus_changes = [r for r in logs if r["event"] in ("activated", "deactivated", "key_window")]
    untagged = [r for r in logs if r["event"] == "untagged"]
    point_correct = all(max(abs(a - b) for a, b in zip(r[space], expected)) <= 2
                        for r in queued + window_dispatch
                        for space, expected in (("global", global_at), ("local", local_at)))
    spanned = bool(key_times and min(key_times) < posted_at and max(key_times) > answered_at)
    expired = not marker()["ids"]
    evidence.update(queued_mouse=queued, window_dispatch=window_dispatch, effects=effects, focus_changes=focus_changes,
                    point_correct=point_correct, pointer_during=pointer_during, canary=typed, key_count=len(key_times),
                    first_key_ns=min(key_times, default=None), last_key_ns=max(key_times, default=None),
                    spanned_dispatch=spanned, decoy_after=after, untagged=untagged, marker_expired=expired)
    evidence["cursor_pass"] &= expired
    if untagged:
        evidence.update(inconclusive="unexpected untagged mouse or keyboard input", route_pass=None, cursor_pass=None)
        return
    evidence["route_pass"] = (
        click.get("dispatch") == "dispatched_unverified"
        and [(r["window"], r["phase"]) for r in queued] == [(target_id, "down"), (target_id, "up")]
        and [(r["window"], r["phase"]) for r in window_dispatch]
        in ([(target_id, "down")], [(target_id, "down"), (target_id, "up")])
        and [(r["window"], r["button"]) for r in effects] == [(target_id, click_index)]
        and point_correct and typed["exact"] and len(key_times) == COUNT and spanned
        and after["window"] == decoy_id and after["key"] and after["text_responder"] and after["active"]
        and not focus_changes and pointer_during["unchanged"] and pointer_during["samples"] > 0
    )


def task_call(registry, drive, name, args):
    row = _execute_with_timeout(
        registry, {"id": uuid.uuid4().hex, "function": {"name": tool(name), "arguments": json.dumps(args)}},
        drive / "logs", 8, task_id=registry._ctx.task_id)
    result = row["tool_result"]
    facts = mcp_facts(result.producer_text or result.text)
    if name == "frame":
        images = _images(row, registry)
        if images:
            facts["png"], = images
    return row, facts


def test_cursor_witness_requires_the_repaint_and_same_marker(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(sys.modules[__name__], "swatch_and_crimson",
                        lambda png, swatch: (30 if png == b"repaint" else 0, 0))
    target = SimpleNamespace(rows=lambda: [], send=lambda command: None,
                             wait=lambda *args, **kwargs: {"swatch": "yellow"})
    marker = {"ids": [17], "pinned": True, "at_point": True, "exposed_beside_decoy": True}
    for final_marker, expected in ((marker, True), ({**marker, "ids": [18]}, False)):
        responses = iter([{"seq": 4, "png": b"old"}, {"seq": 5, "png": b"repaint"}])
        markers = iter([marker, marker, final_marker])
        floors = []

        def invoke(_name, args):
            floors.append(args["after_seq"])
            return None, next(responses)

        evidence = {}
        assert probe_cursor(invoke, target, lambda: next(markers), {"seq": 3}, b"old",
                            tmp_path / "fresh.png", evidence, time.monotonic() + 1) is expected
        assert floors == [3, 4] and evidence["seq_after"] == 5


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS bundled skill manifest")
def test_probe_install_resolves_click_without_opening_a_window(tmp_path, monkeypatch, record_property):
    from ouroboros import mcp_task_session
    from ouroboros.skill_loader import compute_content_hash

    pytest.importorskip("objc")
    seed, _ = seeds(tmp_path, "exact")
    drive = tmp_path / "data"
    with connected_skill(drive, seed, {}, monkeypatch, record_property) as (_, entry):
        assert compute_content_hash(entry.parent) == compute_content_hash(seed / "skills" / SKILL)
        registry, _, _ = _registry(drive, monkeypatch)
        registry._ctx.repo_dir = REPO
        registry._ctx.task_metadata = {"work_kind": "owner"}
        try:
            with owner(registry):
                _, click = task_call(registry, drive, "click", {"click_frame": "0" * 32, "x": 0, "y": 0})
                assert click.get("reason") == "input_disabled" and click.get("dispatch") == "not_sent"
                _, frame = task_call(registry, drive, "frame", {})
                assert frame.get("reason") == "no_session" and "png" not in frame
                server = capture_server(os.getpid(), entry)
        finally:
            mcp_task_session.close_context_sessions(registry._ctx, reason="offline receiver-probe validation")
        wait_for(server.gone, seconds=5)


@pytest.mark.skipif("OB_WINDOW_INPUT_RECEIVER" not in os.environ, reason="requires the announced owned-window interval")
def test_owned_receiver_matrix(tmp_path, monkeypatch, record_property):
    import objc
    import Quartz

    from ouroboros import mcp_task_session
    from ouroboros.skill_loader import compute_content_hash

    mode = os.environ["OB_WINDOW_INPUT_MODE"]
    binary = pathlib.Path(os.environ["OB_WINDOW_INPUT_RECEIVER"])
    output = pathlib.Path(os.environ["OB_WINDOW_INPUT_REPORT"])
    frames = output.with_suffix(".frames")
    frames.mkdir()
    with output.open("x", encoding="utf-8") as report, contextlib.ExitStack() as stack:
        def record(**facts):
            print(json.dumps(facts), file=report, flush=True)

        seed, control = seeds(tmp_path, mode)
        payload = seed / "skills" / SKILL
        warning_ref = os.environ["OB_WINDOW_INPUT_WARNING_REF"]
        assert warning_ref.strip(), "the parent must supply its warning reference"
        content_hash = compute_content_hash(payload)
        ready = {"screen_recording": bool(Quartz.CGPreflightScreenCaptureAccess()),
                 "post_events": bool(Quartz.CGPreflightPostEventAccess()), "desktop": desktop_available()}
        record(preflight=ready, mode=mode, macos=platform.mac_ver()[0], machine=platform.machine(),
               python=sys.version, interpreter=sys.executable, pyobjc=objc.__version__,
               clock="CLOCK_UPTIME_RAW nanoseconds (both processes)",
               owner_warning_ref=warning_ref,
               receiver_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
               route_sha256=hashlib.sha256((payload / "macos_route.py").read_bytes()).hexdigest(),
               payload_content_hash=content_hash)
        assert all(ready.values()), "existing grants and a WindowServer desktop are required"
        drive = tmp_path / "data"
        _, entry = stack.enter_context(connected_skill(drive, seed, {}, monkeypatch, record_property))
        assert compute_content_hash(entry.parent) == content_hash
        record(installed_content_hash=content_hash)
        registry, _, _ = _registry(drive, monkeypatch)
        registry._ctx.repo_dir = REPO
        registry._ctx.task_metadata = {"work_kind": "owner"}
        stack.enter_context(owner(registry))

        def close():
            mcp_task_session.close_context_sessions(registry._ctx, reason="owned receiver probe ended")

        stack.callback(close)

        def invoke(name, args, *, want=None):
            row, facts = task_call(registry, drive, name, args)
            if want is not None and (facts.get("window_input") != want or not facts.get("png")):
                record(frame_unmapped={k: v for k, v in facts.items() if k != "png"})
                raise AssertionError("the stream did not produce an input-bound PNG")
            return row, facts

        # Discovery and exact confirmation use the same two receiver processes.
        # The separate decoy exits before the second target-process window is created.
        target = Receiver(stack, binary, "target", tmp_path)
        separate = Receiver(stack, binary, "decoy", tmp_path)
        decoy, decoy_id = separate, separate.ready["window"]
        selection = {"app": f"pid:{target.child.pid}", "window": target.ready["window"], "input": True}
        arms = ARMS if mode == "discover" else ("production",)
        passes = {"cross_pid": [], "same_pid": []}
        cursor_passes = {"cross_pid": [], "same_pid": []}
        begun_arms = []
        release_failures = []
        phase = "setup"

        def begin(arm):
            if control is not None:
                control.write_text(arm + "\n")
            return invoke("begin", selection)[1]

        def release():
            released = invoke("release", {})[1]
            if not released.get("ok"):
                release_failures.append(released)
                record(release_failed=released, phase=phase)

        def run_arm(arm, button):
            evidence = {"route_pass": None, "cursor_pass": None}
            try:
                begun = begin(arm)
                evidence["begin"] = begun
                if not begun.get("ok"):
                    evidence["inconclusive"] = "input session did not begin"
                    return evidence
                begun_arms.append(arm)
                try:
                    server = capture_server(os.getpid(), entry)
                    path = frames / f"{phase}-{arm}-{button}-repaint.png"
                    probe_arm(invoke, server, target, decoy, decoy_id, button, path, evidence, stress=control is not None)
                finally:
                    release()
            except (AssertionError, KeyError, OSError) as exc:
                evidence["inconclusive"] = f"{type(exc).__name__}: {exc}"
            finally:
                record(phase=phase, arm=arm, **evidence)
            return evidence

        for phase in passes:
            if phase == "same_pid":
                try:
                    separate.stop()
                    offset = len(target.rows())
                    target.send("same")
                    decoy, decoy_id = target, target.wait("ready", offset)["window"]
                except (AssertionError, KeyError, OSError) as exc:
                    record(phase=phase, inconclusive=f"same-process decoy setup: {exc}")
                    break
            for arm in arms:
                evidence = run_arm(arm, 1)
                if evidence["route_pass"] is True:
                    passes[phase].append(arm)
                if evidence["cursor_pass"] is True:
                    cursor_passes[phase].append(arm)

        qualified = next((arm for arm in arms if all(arm in choices for choices in passes.values())), None)
        record(route_passes=passes, cursor_passes=cursor_passes, candidate_route=qualified)
        phase = "same_pid_calibration"
        calibration = [run_arm(qualified, index) for index in (0, 2)] if qualified is not None else []
        if not calibration:
            record(phase=phase, skipped="no arm passed routing with both decoys")

        phase = "stale_geometry_and_eof"
        stale_refused = False
        server = None
        try:
            server = capture_server(os.getpid(), entry)
            check_arm = qualified or next(iter(begun_arms), None)
            if check_arm is None:
                record(phase=phase, stale_geometry_inconclusive="no input session started")
            elif begin(check_arm).get("ok"):
                _, before_move = invoke("frame", {"wait_ms": 1800}, want="ready")
                target_id = target.ready["window"]
                before_bounds = window_order({target_id})[1][target_id]["kCGWindowBounds"]
                offset = len(target.rows())
                target.send("move")
                target.wait("moved", offset)

                def moved():
                    _, windows = window_order({target_id})
                    return target_id in windows and windows[target_id]["kCGWindowBounds"] != before_bounds

                wait_for(moved, seconds=1)
                _, refused = invoke("click", {"click_frame": before_move["click_frame"], "x": 100, "y": 80})
                stale_refused = refused.get("dispatch") == "not_sent" and refused.get("reason") == "stale_click_frame"
                record(stale_geometry=refused, stale_refused=stale_refused)
            else:
                record(phase=phase, stale_geometry_inconclusive="input session could not re-open")
        except (AssertionError, KeyError, OSError) as exc:
            record(phase=phase, stale_geometry_inconclusive=f"{type(exc).__name__}: {exc}")
        finally:
            close()
            marker_gone = False
            if server is not None:
                wait_for(server.gone, seconds=5)
                marker_gone = not cursor_window(server.pid, target.ready["window"], decoy_id, (0, 0))["ids"]
            record(task_transport_closed=True, server_gone=server is not None, marker_gone=marker_gone)

        route_ok = qualified is not None and all(row["route_pass"] is True for row in calibration)
        cursor_ok = (qualified is not None and all(qualified in choices for choices in cursor_passes.values())
                     and all(row["cursor_pass"] is True for row in calibration))
        record(route_qualified=route_ok, cursor_qualified=cursor_ok, stale_refused=stale_refused,
               marker_gone=marker_gone, releases_ok=not release_failures)
        assert route_ok and cursor_ok and stale_refused and marker_gone and not release_failures, (
            "qualification incomplete; see the report")
