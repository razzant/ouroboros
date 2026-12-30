from __future__ import annotations

import asyncio
import contextlib
import os
import pathlib
import queue
import subprocess
import sys
import threading

import pytest

import ouroboros.skill_lifecycle_queue as q


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path / "drive")


def _reset_queue():
    q._events.clear()
    q._active = None
    q._lock = None
    q._dedupe_jobs.clear()


@pytest.mark.parametrize("typed, read", [(("30m", "", "0"), [1800, 7200, 1800]), (("900", "5400", " 60 "), [900, 5400, 60])])
def test_a_mistyped_limit_from_the_environment_takes_its_default_and_stops_no_import(typed, read):
    """Three limits of work on skills are read while their modules load, and the server's routes load them: one typo there
    kept the whole app from starting."""
    names = ("OUROBOROS_SKILL_LIFECYCLE_STALE_SEC", "OUROBOROS_SKILL_REVIEW_JOB_STALE_SEC", "OUROBOROS_SKILL_REVIEW_TOOL_TIMEOUT_SEC")
    code = ("from ouroboros import skill_lifecycle_queue as q, skill_review_runner as r\nfrom ouroboros.tools import skill_exec as e\n"
            "print(q._STALE_RUNNING_JOB_SEC, r._STALE_REVIEW_JOB_SEC, e._SKILL_REVIEW_TOOL_TIMEOUT_SEC)")
    ran = subprocess.run([sys.executable, "-c", code], cwd=pathlib.Path(q.__file__).parents[1], env={**os.environ, **dict(zip(names, typed))},
                         capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert ran.stdout.split() == [str(value) for value in read], ran.stderr


def test_lifecycle_job_success_notifies(monkeypatch):
    _reset_queue()
    sent = []

    def fake_send(*args, **kwargs):
        sent.append((args, kwargs))

    monkeypatch.setattr("supervisor.message_bus.send_with_budget", fake_send)

    async def runner():
        return {"ok": True}

    result = asyncio.run(
        q.run_lifecycle_job(
            kind="review",
            target="weather",
            runner=runner,
            options=q.LifecycleJobOptions(result_message=lambda _r: "done"),
        )
    )
    snap = q.queue_snapshot()
    assert result == {"ok": True}
    assert snap["events"][-1]["status"] == "succeeded"
    assert sent
    progress = [kwargs for _args, kwargs in sent if kwargs.get("is_progress")]
    assert progress
    assert any(str(item.get("task_id") or "").startswith("skill_lifecycle_review_weather_") for item in progress)
    assert any(isinstance(item.get("progress_meta", {}).get("lifecycle"), dict) for item in progress)
    assert not any(kwargs.get("task_id") == "skill_lifecycle_review" for _args, kwargs in sent)


def test_worker_forwards_lifecycle_progress_to_the_initiating_chat(monkeypatch):
    from supervisor import worker_chat_lane

    _reset_queue()
    bus = queue.Queue()
    monkeypatch.setattr(worker_chat_lane, "_WORKER_BUS", bus)

    async def runner():
        return "reviewed"

    assert asyncio.run(q.run_lifecycle_job(kind="review", target="weather", chat_id=47, runner=runner)) == "reviewed"
    events = [event for event in bus.queue if event["type"] == "send_message"]
    assert events and events[-1]["progress_meta"]["lifecycle"]["status"] == "succeeded"
    for event in events:
        assert (event["chat_id"], event["system_type"], event["is_progress"]) == (47, "skill_lifecycle", True)
        assert event["progress_meta"]["lifecycle"]["target"] == "weather"


def test_lifecycle_job_failure_records_error(monkeypatch):
    _reset_queue()
    sent = []
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **k: sent.append((a, k)))

    async def runner():
        raise RuntimeError("boom")

    try:
        asyncio.run(q.run_lifecycle_job(kind="install", target="bad", runner=runner))
    except RuntimeError:
        pass
    event = q.queue_snapshot()["events"][-1]
    assert event["status"] == "failed"
    assert event["error"] == "boom"
    assert sent
    assert any(kwargs.get("is_progress") for _args, kwargs in sent)


def test_repeated_lifecycle_jobs_get_distinct_chat_task_ids(monkeypatch):
    _reset_queue()
    sent = []
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **k: sent.append((a, k)))

    async def runner():
        return {"ok": True}

    async def main():
        await q.run_lifecycle_job(kind="review", target="weather", runner=runner)
        await q.run_lifecycle_job(kind="review", target="weather", runner=runner)

    asyncio.run(main())

    completed_ids = [
        kwargs.get("task_id")
        for args, kwargs in sent
        if kwargs.get("is_progress") and "completed" in str(args[1])
    ]
    assert len(completed_ids) == 2
    assert len(set(completed_ids)) == 2
    assert all(str(task_id).startswith("skill_lifecycle_review_weather_") for task_id in completed_ids)


def test_lifecycle_chat_task_ids_remain_distinct_after_queue_reset(monkeypatch):
    _reset_queue()
    sent = []
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **k: sent.append((a, k)))

    async def runner():
        return {"ok": True}

    asyncio.run(q.run_lifecycle_job(kind="review", target="weather", runner=runner))
    _reset_queue()
    asyncio.run(q.run_lifecycle_job(kind="review", target="weather", runner=runner))

    completed_ids = [
        kwargs.get("task_id")
        for args, kwargs in sent
        if kwargs.get("is_progress") and "completed" in str(args[1])
    ]
    assert len(completed_ids) == 2
    assert len(set(completed_ids)) == 2


def test_lifecycle_jobs_serialize():
    _reset_queue()
    order = []

    async def make_runner(name):
        async def runner():
            order.append(f"start-{name}")
            await asyncio.sleep(0.01)
            order.append(f"end-{name}")
            return name
        return runner

    async def main():
        await asyncio.gather(
            q.run_lifecycle_job(kind="a", target="one", runner=await make_runner("one")),
            q.run_lifecycle_job(kind="b", target="two", runner=await make_runner("two")),
        )

    asyncio.run(main())
    assert order in (["start-one", "end-one", "start-two", "end-two"], ["start-two", "end-two", "start-one", "end-one"])


def test_lifecycle_queue_keeps_recent_80_events():
    _reset_queue()

    async def runner():
        return True

    async def main():
        for idx in range(85):
            await q.run_lifecycle_job(kind="k", target=str(idx), runner=runner)

    asyncio.run(main())
    events = q.queue_snapshot()["events"]
    assert len(events) == 80
    assert events[0]["target"] == "5"
    assert events[-1]["target"] == "84"


def test_lifecycle_job_blocking_wrapper_records_event():
    _reset_queue()

    result = q.run_lifecycle_job_blocking(
        kind="review",
        target="weather",
        dedupe_key="review:weather:abc",
        runner=lambda: {"ok": True},
        options=q.LifecycleJobOptions(result_message=lambda _r: "done"),
    )

    assert result == {"ok": True}
    event = q.queue_snapshot()["events"][-1]
    assert event["kind"] == "review"
    assert event["dedupe_key"] == "review:weather:abc"
    assert event["status"] == "succeeded"


def test_install_review_delivery_releases_the_turn_and_cannot_reopen_a_returned_tool(tmp_path):
    import gc
    import weakref
    from ouroboros import owner_pause, tool_custody
    from ouroboros.tool_call_log import invocation_scope
    from ouroboros.tools.tool_context import ToolContext

    class Transcript(list):
        pass

    class Agent:
        end_reason = None

    resume, observed = threading.Event(), []

    def deliver():
        if resume.wait(15):
            observed.append(tool_custody.invocation_binding())
            try:
                tool_custody.external_handoff("extension_process")()
            except owner_pause.OwnerPauseRefused as exc:
                observed.append(str(exc))

    def start():
        agent, messages = Agent(), Transcript([{"role": "user", "content": "install"}])
        ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="task", messages=messages,
                          emit_progress_fn=lambda text: setattr(agent, "progress", text))
        with invocation_scope({"_worker_future": agent}), owner_pause.call_end_reader(ctx, lambda: agent.end_reason):
            with owner_pause.tool_handoff(ctx, "skill_install"):
                thread = q.start_review_delivery("install-review", deliver, task_id=ctx.task_id)
                return thread, tool_custody.invocation_binding(), [weakref.ref(x) for x in (ctx, messages, agent)]

    thread, binding, refs = start()
    try:
        gc.collect()
        assert thread.is_alive() and all(ref() is None for ref in refs)
    finally:
        resume.set()
        thread.join(15)
    assert not thread.is_alive() and not q.task_review_deliveries("task")
    assert observed == [binding, "operation_already_returned"]


def test_lifecycle_on_finished_exception_releases_lane_and_dedupe(monkeypatch):
    _reset_queue()
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **k: None)

    async def runner():
        return {"ok": True}

    def on_finished(_job, _result, _error):
        raise RuntimeError("finalizer failed")

    async def main():
        await q.run_lifecycle_job(
            kind="review",
            target="weather",
            dedupe_key="review:weather",
            runner=runner,
            options=q.LifecycleJobOptions(on_finished=on_finished),
        )
        await q.run_lifecycle_job(
            kind="review",
            target="weather",
            dedupe_key="review:weather",
            runner=runner,
        )

    asyncio.run(main())
    snap = q.queue_snapshot()
    assert snap["active"] is None
    assert q._dedupe_jobs == {}
    assert [event["status"] for event in snap["events"][-2:]] == ["succeeded", "succeeded"]


def test_lifecycle_on_finished_cancelled_error_still_cleans_lane(monkeypatch):
    _reset_queue()
    sent = []
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **k: sent.append((a, k)))

    async def runner():
        return {"ok": True}

    def on_finished(_job, _result, _error):
        raise asyncio.CancelledError()

    result = asyncio.run(
        q.run_lifecycle_job(
            kind="review",
            target="weather",
            dedupe_key="review:weather",
            runner=runner,
            options=q.LifecycleJobOptions(on_finished=on_finished),
        )
    )

    assert result == {"ok": True}
    snap = q.queue_snapshot()
    assert snap["active"] is None
    assert q._dedupe_jobs == {}
    assert snap["events"][-1]["status"] == "succeeded"
    assert any("completed" in str(args[1]) for args, kwargs in sent if kwargs.get("is_progress"))


def test_review_snapshot_uses_its_own_heartbeat_without_unlocking(tmp_path):
    from datetime import datetime, timedelta, timezone
    from ouroboros.skill_review_runner import _write_review_job, review_job_state_path

    _reset_queue()
    now = datetime.now(timezone.utc)
    old = (now - timedelta(hours=2)).isoformat()
    job = q.LifecycleJob(id="job", kind="review", target="weather", drive_root=tmp_path,
                         status="running", queued_at=old, started_at=old)
    q._active = job
    data = {"job_id": job.id, "status": "running", "started_at": old}
    path = review_job_state_path(tmp_path, "weather")
    for identity, seconds, stale in [(job.id, 30, False), (job.id, 301, True), ("replacement", 301, False)]:
        _write_review_job(path, {**data, "job_id": identity, "last_heartbeat_at": (now - timedelta(seconds=seconds)).isoformat()})
        active = q.queue_snapshot()["active"]
        assert active["stale"] is stale
        assert active["stale_reason"] == ("heartbeat_stale" if stale else "")
        assert q._active is job
    _reset_queue()


def test_lifecycle_dedupe_rejects_active_duplicate():
    _reset_queue()
    started = threading.Event()
    release = threading.Event()

    async def runner():
        started.set()
        await asyncio.to_thread(release.wait)
        return {"ok": True}

    async def main():
        first = asyncio.create_task(
            q.run_lifecycle_job(
                kind="review",
                target="weather",
                dedupe_key="review:weather:abc",
                runner=runner,
            )
        )
        assert await asyncio.to_thread(started.wait, 2)
        with pytest.raises(q.DuplicateLifecycleJobError) as exc:
            await q.run_lifecycle_job(
                kind="review",
                target="weather",
                dedupe_key="review:weather:abc",
                runner=runner,
            )
        assert exc.value.job.target == "weather"
        release.set()
        assert await first == {"ok": True}

    asyncio.run(main())


def test_cancelled_waiting_lifecycle_job_releases_lock_and_dedupe(monkeypatch):
    _reset_queue()
    sent = []
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *a, **k: sent.append((a, k)))
    first_started = threading.Event()
    release_first = threading.Event()

    async def blocking_runner():
        first_started.set()
        await asyncio.to_thread(release_first.wait)
        return {"first": True}

    async def quick_runner():
        return {"ok": True}

    async def main():
        first = asyncio.create_task(
            q.run_lifecycle_job(
                kind="review",
                target="alpha",
                dedupe_key="review:alpha:hash",
                runner=blocking_runner,
            )
        )
        assert await asyncio.to_thread(first_started.wait, 2)
        second = asyncio.create_task(
            q.run_lifecycle_job(
                kind="review",
                target="beta",
                dedupe_key="review:beta:hash",
                runner=quick_runner,
            )
        )
        await asyncio.sleep(0.05)
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        active = q.queue_snapshot()["active"]
        assert active is not None
        assert active["target"] == "alpha"
        assert active["status"] == "running"
        release_first.set()
        assert await asyncio.wait_for(first, timeout=2) == {"first": True}
        assert await asyncio.wait_for(
            q.run_lifecycle_job(
                kind="review",
                target="beta",
                dedupe_key="review:beta:hash",
                runner=quick_runner,
            ),
            timeout=2,
        ) == {"ok": True}

    asyncio.run(main())

    assert any(
        kwargs.get("is_progress")
        and str(kwargs.get("task_id") or "").startswith("skill_lifecycle_review_beta_")
        and "cancelled" in str(args[1])
        for args, kwargs in sent
    )


def test_cancelled_blocking_worker_keeps_lifecycle_lane_until_done():
    _reset_queue()
    started = threading.Event()
    release = threading.Event()

    def blocking_work():
        started.set()
        release.wait(2)
        return {"done": True}

    async def runner():
        return await q.run_blocking_preserving_cancellation(blocking_work)

    async def quick_runner():
        return {"quick": True}

    async def main():
        first = asyncio.create_task(
            q.run_lifecycle_job(
                kind="install",
                target="alpha",
                dedupe_key="install:alpha",
                runner=runner,
            )
        )
        assert await asyncio.to_thread(started.wait, 2)
        first.cancel()
        await asyncio.sleep(0.05)
        first.cancel()
        await asyncio.sleep(0.05)
        active = q.queue_snapshot()["active"]
        assert active is not None
        assert active["target"] == "alpha"
        second = asyncio.create_task(
            q.run_lifecycle_job(
                kind="install",
                target="beta",
                dedupe_key="install:beta",
                runner=quick_runner,
            )
        )
        await asyncio.sleep(0.05)
        assert not second.done()
        release.set()
        assert await asyncio.wait_for(first, timeout=2) == {"done": True}
        assert await asyncio.wait_for(second, timeout=2) == {"quick": True}

    asyncio.run(main())


def test_on_started_runs_only_after_cross_process_file_lock(monkeypatch, tmp_path):
    _reset_queue()
    entered_file_lock = threading.Event()
    release_file_lock = threading.Event()
    started_called = threading.Event()

    @contextlib.asynccontextmanager
    async def fake_file_lock(_drive_root):
        entered_file_lock.set()
        await asyncio.to_thread(release_file_lock.wait)
        yield

    monkeypatch.setattr(q, "async_skill_lifecycle_file_lock", fake_file_lock)

    async def runner():
        return {"ok": True}

    async def main():
        task = asyncio.create_task(
            q.run_lifecycle_job(
                kind="review",
                target="alpha",
                runner=runner,
                options=q.LifecycleJobOptions(
                    drive_root=tmp_path,
                    on_started=lambda _job: started_called.set(),
                ),
            )
        )
        assert await asyncio.to_thread(entered_file_lock.wait, 2)
        await asyncio.sleep(0.05)
        assert not started_called.is_set()
        release_file_lock.set()
        assert await asyncio.wait_for(task, timeout=2) == {"ok": True}
        assert started_called.is_set()

    asyncio.run(main())


def test_cancelled_file_lock_wait_cleans_active_job(monkeypatch):
    _reset_queue()
    entered_file_lock = threading.Event()
    release_file_lock = threading.Event()
    finished = []

    @contextlib.asynccontextmanager
    async def fake_file_lock(_drive_root):
        entered_file_lock.set()
        await asyncio.to_thread(release_file_lock.wait)
        yield

    monkeypatch.setattr(q, "async_skill_lifecycle_file_lock", fake_file_lock)

    async def runner():
        return {"ok": True}

    async def main():
        task = asyncio.create_task(
            q.run_lifecycle_job(
                kind="review",
                target="alpha",
                dedupe_key="review:alpha:file-lock",
                runner=runner,
                options=q.LifecycleJobOptions(
                    on_finished=lambda job, _result, exc: finished.append(
                        (job.status, type(exc).__name__ if exc else "")
                    ),
                ),
            )
        )
        assert await asyncio.to_thread(entered_file_lock.wait, 2)
        assert q.queue_snapshot()["active"]["target"] == "alpha"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert q.queue_snapshot()["active"] is None
        assert finished == [("cancelled", "CancelledError")]
        release_file_lock.set()
        assert await asyncio.wait_for(
            q.run_lifecycle_job(
                kind="review",
                target="alpha",
                dedupe_key="review:alpha:file-lock",
                runner=runner,
            ),
            timeout=2,
        ) == {"ok": True}

    asyncio.run(main())


def test_async_file_lock_cancelled_wait_has_no_late_unlock(tmp_path, monkeypatch):
    import ouroboros.platform_layer as platform_layer

    allow_lock = threading.Event()
    attempts = []
    unlocks = []

    def fake_lock(_fd):
        attempts.append("lock")
        if not allow_lock.is_set():
            raise OSError("busy")

    def fake_unlock(_fd):
        unlocks.append("unlock")

    monkeypatch.setattr(platform_layer, "file_lock_exclusive_nb", fake_lock)
    monkeypatch.setattr(platform_layer, "file_unlock", fake_unlock)

    async def wait_on_lock():
        async with q.async_skill_lifecycle_file_lock(tmp_path):
            return True

    async def main():
        task = asyncio.create_task(wait_on_lock())
        await asyncio.sleep(0.06)
        assert attempts
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert unlocks == []
        allow_lock.set()
        assert await wait_on_lock() is True
        assert unlocks == ["unlock"]

    asyncio.run(main())
