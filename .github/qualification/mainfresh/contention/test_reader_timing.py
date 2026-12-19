"""Temporary #5574 B1 probe: copy to tests/.review-evidence/ in each CI worktree.

Run only on disposable Linux under scripts/safe_test.py. Collect MAIN_FRESH_B1
(15 small, warm reads) and MAIN_FRESH_LOAD (six pairs reading newly written pages).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import threading
import time
from contextlib import nullcontext
from contextvars import ContextVar
from pathlib import Path

import httpx
from starlette.applications import Starlette

from ouroboros import dialogue_store
from ouroboros.gateway import history_live, history_reader
from ouroboros.gateway.history_attribution import drain
from ouroboros.gateway.router import _room_reading_routes
from supervisor import queue, queue_snapshot
from tests._dialogue import confirm_first_use, import_all
from tests._task_settings_helpers import isolated_runtime  # noqa: F401
from tests.test_room_history_reader import reader  # noqa: F401

URL = "/api/chat/history"
SHORT, LONG = 0.080, 0.900
ROWS = 16
PAGE_ROWS = 150  # the actual default conversation quota, no explicit override on the request


def _proc(pid):
    """Linux resident KiB and CPU ticks of this exact process, including its threads."""
    proc = Path("/proc") / str(pid)
    try:
        fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        memory = dict((key, int(value.split()[0])) for key, value in (
            line.split(":", 1) for line in (proc / "status").read_text().splitlines()
            if line.startswith(("VmRSS:", "VmHWM:"))))
        return {"cpu_ticks": int(fields[11]) + int(fields[12]),
                "rss_kib": memory.get("VmRSS"), "hwm_kib": memory.get("VmHWM")}
    except (OSError, ValueError, IndexError):
        return None  # unavailable, never zero


class QueueSample:
    """Rendezvous at one real capture acquisition, never replace the real Q."""

    def __init__(self, patch, reader, position, seconds):
        self.attempts, self.fallback, self.released_at = [], [], None
        self.armed, self.held, self.proceed = (threading.Event() for _ in range(3))
        local, lock = threading.local(), queue._queue_lock
        original_capture, acquire, fallback = history_live.capture, lock.acquire, reader._fallback

        def capture(*args):
            local.capturing = True
            try:
                return original_capture(*args)
            finally:
                local.capturing = False

        def observe_acquire(blocking=True, timeout=-1):
            if not getattr(local, "capturing", False):
                return acquire(blocking, timeout)
            target = len(self.attempts) + 1 == position
            if target:
                self.armed.set()
                assert self.held.wait(3), "fixture did not lock Q before capture"
                # Measure from the contested attempt, not from starting the holder.
                # Old no-wait must prove its miss before the release timer starts.
                if blocking:
                    self.proceed.set()
            start = time.perf_counter_ns()
            acquired = acquire(blocking, timeout)
            end = time.perf_counter_ns()
            if target and not blocking:
                self.proceed.set()
            self.attempts.append({"blocking": blocking, "timeout_s": timeout, "acquired": acquired,
                                  "start_ns": start, "end_ns": end})
            return acquired

        def observe_fallback(root, inline, reason):
            self.fallback.append((reason, time.perf_counter_ns()))
            return fallback(root, inline, reason)

        def hold():
            if self.armed.wait(3):
                with lock:
                    self.held.set()
                    if self.proceed.wait(3):
                        time.sleep(seconds)
                self.released_at = time.perf_counter_ns()

        patch.setattr(history_live, "capture", capture)
        patch.setattr(lock, "acquire", observe_acquire)
        patch.setattr(reader, "_fallback", observe_fallback)
        self.holder = threading.Thread(target=hold, name="fixture-history-q", daemon=True) if position else None
        if self.holder is not None:
            self.holder.start()

    def close(self):
        if self.holder is not None:
            self.proceed.set()
            self.armed.set()
            self.holder.join(5)
            assert not self.holder.is_alive(), "fixture queue holder did not exit"


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _ms(end, start):
    return round((end - start) / 1_000_000, 3)


def test_mainfresh_queue_timing(isolated_runtime, reader, monkeypatch):  # noqa: F811
    assert sys.platform.startswith("linux") and os.environ.get("OUROBOROS_TEST_TEMP_ROOT"), "Linux safe_test only"
    root, repo = isolated_runtime.resolve(), Path.cwd().resolve()
    assert root.is_relative_to(Path(os.environ["OUROBOROS_TEST_TEMP_ROOT"]).resolve())
    assert Path(history_live.__file__).resolve().is_relative_to(repo / "ouroboros"), "wrong checkout imported"
    confirm_first_use(root)
    import_all(root)
    for i in range(ROWS):
        dialogue_store.append(root, "chat", {"direction": "in", "chat_id": 1,
                                             "text": f"fixture Main {i:02}", "ts": f"2026-11-25T19:00:{i:02}Z"})
    # Exercise a live serving queue rather than the boot/saved-queue branch.
    assert root == Path(queue.DRIVE_ROOT).resolve()
    monkeypatch.setattr(queue_snapshot, "saved_queue_decision", lambda: False)
    (route,) = (r for r in _room_reading_routes(root) if r.path == URL)
    app = Starlette(routes=[route])
    budget = getattr(history_live, "_QUEUE_WAIT_SECONDS", 0.0)
    assert not budget or SHORT < budget < LONG, "choose probe holds that straddle the candidate's real budget"
    clock_hz = os.sysconf("SC_CLK_TCK")

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture",
                                     trust_env=False) as client:
            async def get(extra=None):
                return await client.get(URL, params={"chat_id": 1, "reason": "navigate", **(extra or {})})

            newest = await get()
            assert newest.status_code == 200
            messages = newest.json()["messages"]
            assert [row["text"] for row in messages] == [f"fixture Main {i:02}" for i in range(ROWS)]
            anchor_query = {"around": messages[-1]["row_address"]}
            anchored = await get(anchor_query)
            assert anchored.status_code == 200 and anchored.json()["anchor"]["state"] == "found"
            reader.start(root, repo)
            assert await asyncio.to_thread(reader.ready.wait, 12), reader._failure
            child_pid = reader.pid
            assert child_pid and child_pid != os.getpid()
            # Warm real child IPC and both selectors before measurements. Exact
            # inline bytes give each selector a nonempty oracle on both revisions.
            for params, expected in ((None, newest), (anchor_query, anchored)):
                drain()
                got = await get(params)
                assert (got.status_code, got.content) == (200, expected.content)
                assert drain()["read_paths"]["child"]["n"] == 1

            cases = [("quiet_newest", None, 0, 0.0), ("short_custody", None, 1, SHORT),
                     ("short_census", None, 2, SHORT), ("short_anchor", anchor_query, 1, SHORT),
                     ("timeout_anchor", anchor_query, 1, LONG)]
            for rep in range(3):
                for name, params, position, seconds in (cases if rep % 2 == 0 else reversed(cases)):
                    drain()
                    with monkeypatch.context() as patch:
                        sample = QueueSample(patch, reader, position, seconds)
                        try:
                            child_before = _proc(child_pid)
                            start, cpu = time.perf_counter_ns(), time.process_time_ns()
                            response = await asyncio.wait_for(get(params), 8)
                            end, cpu_ns = time.perf_counter_ns(), time.process_time_ns() - cpu
                            child_after = _proc(child_pid)
                            server = _proc(os.getpid())
                        finally:
                            sample.close()
                    window = drain()
                    expected = anchored if params else newest
                    path = window.get("read_paths", {})
                    reason = sample.fallback[0][0] if sample.fallback else None
                    body = response.content
                    same = body == expected.content
                    row = {"case": name, "repeat": rep, "http_status": response.status_code,
                           "route_ms": _ms(end, start), "attribution": window,
                           "server_cpu_ms": _ms(cpu_ns, 0), "server_after": server,
                           "child_before": child_before, "child_after": child_after, "child_pid": child_pid,
                           "child_cpu_ms": (round(1000 * (child_after["cpu_ticks"] - child_before["cpu_ticks"]) / clock_hz, 3)
                                            if child_before is not None and child_after is not None else None),
                           "tick_hz": clock_hz, "budget_s": budget, "fixture_hold_s": seconds,
                           "capture_attempts": [{"blocking": attempt["blocking"], "timeout_s": attempt["timeout_s"],
                                                 "acquired": attempt["acquired"],
                                                 "at_ms": _ms(attempt["start_ns"], start),
                                                 "wait_ms": _ms(attempt["end_ns"], attempt["start_ns"])}
                                                for attempt in sample.attempts], "contention_position": position,
                           "fallback": reason, "fallback_at_ms": _ms(sample.fallback[0][1], start) if reason else None,
                           "holder_release_ms": _ms(sample.released_at, start) if sample.released_at else None,
                           "bytes": len(body), "sha256": _hash(body), "inline_sha256": _hash(expected.content),
                           "byte_equal_to_inline": same}
                    print("MAIN_FRESH_B1 " + json.dumps(row, sort_keys=True), flush=True)
                    assert response.status_code == 200 and same and window.get("n") == 1, row
                    expect_child = not position or (budget > 0 and seconds == SHORT)
                    assert {key: value["n"] for key, value in path.items()} == {
                        "child" if expect_child else "server": 1}, row
                    assert reader.pid == child_pid, row
                    expected_attempts = (1 if params else 2) if expect_child else position
                    assert len(sample.attempts) == expected_attempts, row
                    if position:
                        assert sample.attempts[position - 1]["acquired"] is expect_child, row
                    assert reason == (None if expect_child else (
                        "live_queue_timeout" if budget else "live_inputs_unavailable")), row

    asyncio.run(exercise())


def _write_page(root, page):
    expected = []
    for i in range(page * PAGE_ROWS, (page + 1) * PAGE_ROWS):
        text = (f"Synthetic Main message {i:04d}. " * (56 + i % 40)).strip()
        inbound = i % 2 == 0
        dialogue_store.append(root, "chat", {"chat_id": 1, "text": text, "direction": "in" if inbound else "out",
                                             "ts": f"2026-11-25T19:{i // 60:02}:{i % 60:02}Z"})
        expected.append(("user" if inbound else "assistant", text))
    return expected


async def _read_page_pair(get, reader, patch, hold_s):
    """Both real capture threads must reach their first attempt while the fixture holds Q."""
    slot = ContextVar("fixture_request_slot", default=None)
    local = threading.local()
    loop, reached = asyncio.get_running_loop(), asyncio.Event()
    lock = queue._queue_lock
    capture, acquire, fallback = history_live.capture, lock.acquire, reader._fallback
    records = [{"attempts": [], "fallback": None} for _ in range(2)]
    signalled = set()

    def signal_first(index):
        signalled.add(index)
        if len(signalled) == len(records):
            reached.set()

    def observe_capture(*args):
        local.attempts = records[slot.get()]["attempts"]
        try:
            return capture(*args)
        finally:
            local.attempts = None

    def observe_acquire(blocking=True, timeout=-1):
        attempts = getattr(local, "attempts", None)
        if attempts is None:
            return acquire(blocking, timeout)
        first = not attempts
        if first and blocking and hold_s:
            assert not acquire(blocking=False), "the fixture must hold Q before the timed attempt"
        started = time.perf_counter_ns()
        if first and blocking:
            loop.call_soon_threadsafe(signal_first, slot.get())
        granted = acquire(blocking, timeout)
        ended = time.perf_counter_ns()
        if first and not blocking:
            # The base must really miss Q before starting the release timer.
            loop.call_soon_threadsafe(signal_first, slot.get())
        attempts.append({"blocking": blocking, "timeout_s": timeout, "acquired": granted,
                         "at_ms": _ms(started, start), "wait_ms": _ms(ended, started)})
        return granted

    def observe_fallback(root, inline, reason):
        records[slot.get()]["fallback"] = reason
        return fallback(root, inline, reason)

    async def request(index):
        token = slot.set(index)
        before = time.perf_counter_ns()
        try:
            return await asyncio.wait_for(get(), 8)
        finally:
            records[index]["route_ms"] = _ms(time.perf_counter_ns(), before)
            slot.reset(token)

    patch.setattr(history_live, "capture", observe_capture)
    patch.setattr(lock, "acquire", observe_acquire)
    patch.setattr(reader, "_fallback", observe_fallback)
    start = time.perf_counter_ns()
    tasks = []
    try:
        with lock if hold_s else nullcontext():
            tasks = [asyncio.create_task(request(i)) for i in range(len(records))]
            if hold_s:
                await asyncio.wait_for(reached.wait(), 4)
                await asyncio.sleep(hold_s)
        released_at_ms = _ms(time.perf_counter_ns(), start) if hold_s else None
        responses = await asyncio.gather(*tasks)
    finally:
        # Release Q before joining requests whose inline fallback may need it.
        await asyncio.gather(*tasks, return_exceptions=True)
    return responses, records, released_at_ms


def _load_cpu_ms(before, after, tick_hz):
    if before is None or after is None:
        return None
    return round(1000 * (after["cpu_ticks"] - before["cpu_ticks"]) / tick_hz, 3)


def test_mainfresh_fresh_page_timing(isolated_runtime, reader, monkeypatch):  # noqa: F811
    assert sys.platform.startswith("linux") and os.environ.get("OUROBOROS_TEST_TEMP_ROOT"), "Linux safe_test only"
    root, repo = isolated_runtime.resolve(), Path.cwd().resolve()
    assert root.is_relative_to(Path(os.environ["OUROBOROS_TEST_TEMP_ROOT"]).resolve())
    assert Path(history_live.__file__).resolve().is_relative_to(repo / "ouroboros"), "wrong checkout imported"
    confirm_first_use(root)
    import_all(root)
    assert root == Path(queue.DRIVE_ROOT).resolve()
    monkeypatch.setattr(queue_snapshot, "saved_queue_decision", lambda: False)
    (route,) = (item for item in _room_reading_routes(root) if item.path == URL)
    app = Starlette(routes=[route])
    budget = getattr(history_live, "_QUEUE_WAIT_SECONDS", 0.0)
    assert not budget or SHORT < budget < LONG
    tick_hz = os.sysconf("SC_CLK_TCK")

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture",
                                     trust_env=False) as client:
            async def get():
                return await client.get(URL, params={"chat_id": 1, "reason": "navigate"})

            reader.start(root, repo)
            assert await asyncio.to_thread(reader.ready.wait, 12), reader._failure
            child_pid = reader.pid
            assert child_pid and child_pid != os.getpid()
            cases = ("quiet", "short", "long", "long", "short", "quiet")
            for page, case in enumerate(cases):
                # Replace the entire newest page since the last read, including its text and addresses.
                expected = _write_page(root, page)
                hold_s = {"quiet": 0.0, "short": SHORT, "long": LONG}[case]
                drain()
                server_before, child_before = _proc(os.getpid()), _proc(child_pid)
                start, cpu = time.perf_counter_ns(), time.process_time_ns()
                with monkeypatch.context() as patch:
                    responses, requests, released_at_ms = await _read_page_pair(get, reader, patch, hold_s)
                elapsed_ms = _ms(time.perf_counter_ns(), start)
                server_cpu_ms = _ms(time.process_time_ns(), cpu)
                server_after, child_after = _proc(os.getpid()), _proc(child_pid)
                window = drain()
                # Read via the same route with no child only AFTER measuring, then compare whole bodies.
                with monkeypatch.context() as patch:
                    patch.setattr(history_reader, "reader", history_reader.HistoryReader())
                    inline = await asyncio.wait_for(get(), 8)
                oracle_attribution = drain()
                for response, record in zip(responses, requests):
                    messages = response.json().get("messages", [])
                    record.update(status=response.status_code, rows=len(messages), bytes=len(response.content),
                                  sha256=_hash(response.content), byte_equal_to_inline=response.content == inline.content,
                                  correct_page=[(row["role"], row["text"]) for row in messages] == expected)
                row = {"case": case, "page": page, "seeded_rows": (page + 1) * PAGE_ROWS, "page_rows": PAGE_ROWS,
                       "http_concurrency": len(requests), "requests": requests, "budget_s": budget,
                       "fixture_hold_s": hold_s, "holder_release_ms": released_at_ms, "wave_ms": elapsed_ms,
                       "server_cpu_ms": server_cpu_ms, "child_cpu_ms": _load_cpu_ms(child_before, child_after, tick_hz),
                       "tick_hz": tick_hz, "child_pid": child_pid, "server_before": server_before,
                       "server_after": server_after, "child_before": child_before, "child_after": child_after,
                       "attribution": window, "inline_sha256": _hash(inline.content)}
                print("MAIN_FRESH_LOAD " + json.dumps(row, sort_keys=True), flush=True)
                assert inline.status_code == 200 and oracle_attribution["read_paths"]["server"]["n"] == 1, row
                expect_child = case == "quiet" or (budget > 0 and case == "short")
                assert reader.pid == child_pid and window.get("n") == len(requests), row
                assert {key: value["n"] for key, value in window["read_paths"].items()} == {
                    "child" if expect_child else "server": len(requests)}, row
                for record in requests:
                    assert record["status"] == 200 and record["correct_page"] and record["byte_equal_to_inline"], row
                    assert record["bytes"] > 200_000 and len(record["attempts"]) == (2 if expect_child else 1), row
                    assert record["attempts"][0]["acquired"] is expect_child, row
                    assert record["fallback"] == (None if expect_child else (
                        "live_queue_timeout" if budget else "live_inputs_unavailable")), row

    asyncio.run(exercise())
