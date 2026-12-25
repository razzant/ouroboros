"""Safety's real bookkeeping produces a small durable, verdict-neutral wake projection."""

import json
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue
from types import SimpleNamespace

import pytest

from ouroboros import consciousness_view as view
from ouroboros import safety_records as records
from ouroboros.task_store import delete_document, read_document
from tests._safety_fixtures import supervisor as supervisor_fixture
from tests._store_shared import seed_result

supervisor = supervisor_fixture


@pytest.mark.parametrize("kind", ["safety_mode_skip", "safety_declared_read_skip", "safety_hold"])
def test_repeated_chip_avoids_store_but_new_chip_and_other_root_write(tmp_path, monkeypatch, kind):
    from ouroboros import task_store

    original = task_store.patch_document
    calls = []
    def patch(*args):
        calls.append(args[:2])
        return original(*args)
    monkeypatch.setattr(task_store, "patch_document", patch)
    ctx = SimpleNamespace(drive_root=tmp_path, task_id="wake", drive_logs=lambda: tmp_path / "logs")
    seed_result(tmp_path, "wake", {"status": "running"})
    records._emit_durable_safety_event(ctx, {"type": kind})
    records._emit_durable_safety_event(ctx, {"type": kind})
    assert len(calls) == 1
    assert len((tmp_path / "logs" / "events.jsonl").read_text().splitlines()) == 2  # Audit is not deduplicated.
    records._emit_durable_safety_event(ctx, {"type": "safety_verdict", "verdicts": [{"status": "SAFE"}]})
    assert len(calls) == 2 and len(read_document(tmp_path, "wake")["safety_checks"]) == 2
    other = tmp_path / "other"
    seed_result(other, "wake", {"status": "running"})
    records._record_task_checks(SimpleNamespace(drive_root=other), {"type": kind, "task_id": "wake"})
    assert len(calls) == 3 and len(read_document(other, "wake")["safety_checks"]) == 1


def test_failed_chip_write_can_retry(tmp_path, monkeypatch):
    from ouroboros import task_store

    original = task_store.patch_document
    attempts = []
    def patch(*args):
        attempts.append(args[:2])
        if len(attempts) == 1:
            raise OSError("temporary storage failure")
        return original(*args)
    monkeypatch.setattr(task_store, "patch_document", patch)
    seed_result(tmp_path, "wake", {"status": "running"})
    ctx = SimpleNamespace(drive_root=tmp_path)
    event = {"type": "safety_mode_skip", "task_id": "wake"}
    with pytest.raises(OSError):
        records._record_task_checks(ctx, event)
    records._record_task_checks(ctx, event)
    records._record_task_checks(ctx, event)
    assert len(attempts) == 2 and read_document(tmp_path, "wake")["safety_checks"] == [{"chip": "not_checked", "tool": ""}]


def test_actual_safety_decisions_produce_panel_chips(supervisor, monkeypatch):
    h = supervisor
    from ouroboros import tool_effects
    from ouroboros.task_results import write_task_result

    h.ctx.task_metadata = {"work_kind": "consciousness", "wake_cause": "own_clock"}
    h.ctx.drive_logs = lambda: h.ctx.drive_root / "logs"
    seed_result(h.ctx.drive_root, "work", {"status": "running", "metadata": h.ctx.task_metadata})
    monkeypatch.setattr(h.module, "_emit_durable_safety_event", records._emit_durable_safety_event)
    monkeypatch.setattr(h.module, "_emit_safety_mode_skip", records._emit_safety_mode_skip)
    monkeypatch.setattr(view, "wake_ids", lambda *args: ["work"])  # the panel selects wakes through the usage ledger
    assert view.recent_wakes(h.ctx.drive_root, [])[0]["checks"] == []
    assert h.module.check_safety("place_reply", {"text": "hello"}, ctx=h.ctx)[0]
    assert view.recent_wakes(h.ctx.drive_root, [])[0]["checks"] == [{"chip": "checked", "tool": "place_reply"}]
    h.replies.append({"status": "SUSPICIOUS", "reason": "not delegated"})
    assert not h.module.check_safety("place_reply", {"text": "flagged"}, ctx=h.ctx)[0]
    h.later()
    assert h.module.check_safety("place_reply", {"text": "flagged"}, ctx=h.ctx)[0]
    h.replies.append(RuntimeError("checker unavailable"))
    assert not h.module.check_safety("place_reply", {"text": "held"}, ctx=h.ctx)[0]
    h.modes["consciousness"] = "off"
    assert h.module.check_safety("place_reply", {"text": "mode skip"}, ctx=h.ctx)[0]
    h.modes["consciousness"] = "full"
    monkeypatch.setattr(tool_effects, "effect_of", lambda *a, **kw: tool_effects.ToolEffect("read", declared=True))
    assert h.module.check_safety("connector_read", {}, ctx=h.ctx)[0]
    # Lifecycle merges retain the projection; a panel read needs no events.jsonl.
    write_task_result(h.ctx.drive_root, "work", "completed", result="Finished")
    (h.ctx.drive_logs() / "events.jsonl").unlink()
    checks = view.recent_wakes(h.ctx.drive_root, [])[0]["checks"]
    assert [item["chip"] for item in checks] == ["checked", "warned", "sent_despite", "held", "not_checked"]


@pytest.mark.parametrize("event,chips", [
    ({"type": "safety_verdict", "verdicts": [{"status": "SAFE"}]}, ["checked"]),
    ({"type": "safety_sent_despite_check"}, ["sent_despite"]),
    ({"type": "safety_parse_failed"}, []),
])
def test_each_durable_event_maps_without_inventing_checks(tmp_path, event, chips):
    ctx = SimpleNamespace(drive_root=tmp_path, task_id="wake", drive_logs=lambda: tmp_path / "logs")
    records._emit_durable_safety_event(ctx, {**event, "tool": "connector"})
    assert read_document(tmp_path, "wake") is None  # a check cannot invent a task
    seed_result(tmp_path, "wake", {"status": "running"})
    records._emit_durable_safety_event(ctx, {**event, "tool": "connector"})
    assert read_document(tmp_path, "wake").get("safety_checks", []) == [
        {"chip": chip, "tool": "connector"} for chip in chips]


def test_parallel_checks_are_bounded_and_removed_with_task(tmp_path):
    seed_result(tmp_path, "wake", {"status": "running", "result": "preserved"})
    ctx = SimpleNamespace(drive_root=tmp_path)
    events = [{"type": "safety_verdict", "verdicts": [{"status": "SAFE"}, {"status": "DANGEROUS"}]},
              {"type": "safety_sent_despite_check"}, {"type": "safety_hold"}, {"type": "safety_mode_skip"}]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda event: records._record_task_checks(ctx, {**event, "task_id": "wake", "tool": "🙂" * 500}),
                      events * 3))
    document = read_document(tmp_path, "wake")
    checks = document["safety_checks"]
    assert len(checks) == 5 and {item["chip"] for item in checks} == set(records._CHECK_CHIPS)
    assert all(len(item["tool"]) == 160 for item in checks)
    assert len(json.dumps(checks).encode()) < 10 * 1024 and document["result"] == "preserved"
    assert delete_document(tmp_path, "wake") and read_document(tmp_path, "wake") is None


def test_a_task_drives_audit_also_reaches_the_shared_log_once(tmp_path, monkeypatch):
    """A per-task drive is pruned two days after its task: each of its audit rows is also in the canonical shared
    log. A drive that is the canonical root writes its one row there, never twice."""
    from ouroboros import utils

    # Opening the task index can separately stream a current_store_import event.
    frames = []
    monkeypatch.setattr(utils, "_log_sink", lambda row: frames.append(row) if row.get("task_id") in {"wake", "main"} else None)
    torn = b'{"pending":'

    def lines(root):
        path = root / "logs" / "events.jsonl"
        prefix, *rest = path.read_bytes().splitlines()
        assert prefix == torn
        return [json.loads(line) for line in rest]

    drive, shared = tmp_path / "task-drive", tmp_path / "data"
    for root in (drive, shared):
        (root / "logs").mkdir(parents=True)
        (root / "logs" / "events.jsonl").write_bytes(torn)
    ctx = SimpleNamespace(drive_root=drive, budget_drive_root=str(shared), task_id="wake", drive_logs=lambda: drive / "logs")
    records._emit_durable_safety_event(ctx, {"type": "safety_hold", "tool": "place_reply"})
    assert [row["type"] for row in lines(drive)] == [row["type"] for row in lines(shared)] == ["safety_hold"]
    assert lines(drive) == lines(shared) == frames
    canonical = SimpleNamespace(drive_root=shared, task_id="main", drive_logs=lambda: shared / "logs")
    records._emit_durable_safety_event(canonical, {"type": "safety_verdict", "tool": "remote_write", "verdicts": []})
    assert [row["type"] for row in lines(shared)] == ["safety_hold", "safety_verdict"]
    assert [row["type"] for row in lines(drive)] == ["safety_hold"]
    assert frames == lines(shared)


def _fallback_row(root):
    # Opening the task index may have logged a store import in this same file.
    rows = (root / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()
    event, = (row for row in map(json.loads, rows) if row.get("type") == "safety_audit_fallback")
    return event


def test_only_the_bus_is_available_for_the_audit(tmp_path, monkeypatch):
    from ouroboros import utils
    from supervisor.events import dispatch_event

    frames = []
    monkeypatch.setattr(utils, "_log_sink", frames.append)
    # This caller has no logs directory. Exercise the audit carrier, not the optional task-index projection.
    monkeypatch.setattr(records, "_record_task_checks", lambda *_args: None)
    ctx = SimpleNamespace(task_id="test", event_queue=SimpleQueue())
    records._emit_safety_mode_skip(ctx, "probe", "off", "check")
    payload = ctx.event_queue.get_nowait()
    dispatch_event(payload, SimpleNamespace(DRIVE_ROOT=tmp_path))
    fallback = _fallback_row(tmp_path)
    assert fallback["event"] == {"type": "safety_mode_skip", "task_id": "test", "ts": fallback["ts"],
                                 "tool": "probe", "safety_mode": "off", "policy": "check"}
    assert fallback["events_write"] == "unconfirmed" and fallback["local_events_write"] == "unavailable"
    assert ctx.event_queue.empty() and frames == []
    assert not (tmp_path / "logs" / "events.jsonl").exists()


@pytest.mark.parametrize("failed, with_queue", [("task-drive", True), ("data", True), ("data", False), ("both", True)])
def test_safety_audit_attempts_both_logs_on_unconfirmed_appends(tmp_path, monkeypatch, caplog, failed, with_queue):
    from shutil import rmtree

    from ouroboros import utils
    from supervisor.events import dispatch_event

    drive, shared = tmp_path / "task-drive", tmp_path / "data"
    eq = SimpleQueue() if with_queue else None
    ctx = SimpleNamespace(drive_root=drive, budget_drive_root=str(shared), task_id="wake",
                          drive_logs=lambda: drive / "logs", event_queue=eq)
    event = {"type": "safety_verdict", "tool": "place_reply", "verdicts": [
        {"status": "SUSPICIOUS", "reason": "synthetic finding", "quote": "synthetic words"}],
    }
    frames, attempted = [], []
    monkeypatch.setattr(utils, "_log_sink", lambda row: frames.append(row) if row.get("task_id") == "wake" else None)
    write = utils._write_fd_fully

    def write_or_fail(fd, data, path):
        if path.name == "events.jsonl":
            root = path.parent.parent.name
            attempted.append(root)
            if failed in (root, "both"):
                utils.os.write(fd, data[:5])
                raise OSError("partial record")
        return write(fd, data, path)

    monkeypatch.setattr(utils, "_write_fd_fully", write_or_fail)
    records._emit_durable_safety_event(ctx, event)

    assert attempted == ["task-drive", "data"]
    rows = []
    for root in (drive, shared):
        raw = (root / "logs" / "events.jsonl").read_bytes()
        if failed in (root.name, "both"):
            assert not raw.strip()  # half a record is blanked, never left for the next one to join
        else:
            row, = [json.loads(line) for line in raw.splitlines()]
            assert {key: row[key] for key in event} == event
            rows.append(row)
    assert frames == rows
    if failed in ("data", "both"):
        rmtree(drive)  # the only complete ordinary copy may disappear before a reader reads the audit
        if eq is not None:
            dispatch_event(eq.get_nowait(), SimpleNamespace(DRIVE_ROOT=shared, append_jsonl=utils.append_jsonl,
                                                            bridge=SimpleNamespace(push_log=frames.append)))
        fallback = _fallback_row(shared)
        assert fallback == {"type": "safety_audit_fallback", "ts": fallback["ts"], "task_id": "wake",
                            "events_write": "unconfirmed", "local_events_write": (
                                "confirmed" if failed == "data" else "unconfirmed"),
                            "event": {**event, "ts": fallback["ts"], "task_id": "wake"}}
        assert frames == rows and attempted == ["task-drive", "data"]
        assert not (shared / "logs" / "events.jsonl").read_bytes().strip()
        assert "unconfirmed; attempting supervisor log fallback" in caplog.text
    if eq is not None:
        assert eq.empty()


@pytest.mark.parametrize("with_queue", [False, True])
def test_close_uncertain_audit_is_never_replayed_or_streamed(tmp_path, monkeypatch, with_queue):
    from ouroboros import utils
    from supervisor.events import dispatch_event

    def tracked_open(path):
        handle = real_open(path)
        if path.name == "events.jsonl":
            assert isinstance(handle, int)
            audit_handles.add(handle)
        return handle

    def uncertain_close(handle):
        real_close(handle)
        if handle in audit_handles:
            audit_handles.remove(handle)
            raise OSError("close confirmation lost after full write")

    drive, shared = tmp_path / "task-drive", tmp_path / "data"
    eq = SimpleQueue() if with_queue else None
    ctx = SimpleNamespace(drive_root=drive, budget_drive_root=str(shared), task_id="wake",
                          drive_logs=lambda: drive / "logs", event_queue=eq)
    frames, audit_handles = [], set()
    real_open, real_close = utils._open_jsonl_append, utils.os.close
    monkeypatch.setattr(utils, "_open_jsonl_append", tracked_open)
    monkeypatch.setattr(utils.os, "close", uncertain_close)
    monkeypatch.setattr(utils, "_log_sink", lambda row: frames.append(row) if row.get("task_id") == "wake" else None)
    event = {"type": "safety_mode_skip", "tool": "place_reply", "policy": "check", "safety_mode": "off"}
    records._emit_durable_safety_event(ctx, event)
    if eq is not None:
        dispatch_event(eq.get_nowait(), SimpleNamespace(DRIVE_ROOT=shared, append_jsonl=utils.append_jsonl,
                                                      bridge=SimpleNamespace(push_log=frames.append)))
        assert eq.empty()
    fallback = _fallback_row(shared)
    assert fallback["type"] == "safety_audit_fallback" and fallback["task_id"] == "wake"
    assert fallback["events_write"] == "unconfirmed"
    for root in (drive, shared):
        # json.loads fails if a second ordinary row was appended.
        stored = json.loads((root / "logs" / "events.jsonl").read_text())
        assert stored == fallback["event"] == {**event, "task_id": "wake", "ts": fallback["ts"]}
    assert frames == [] and not audit_handles


@pytest.mark.parametrize("secondary_locked", [False, True])
@pytest.mark.parametrize("transport", ["bus", "host-alone", "bus-reply-lost"])
def test_dispatch_retains_the_audit_while_primary_locks_stay_busy(
    tmp_path, monkeypatch, caplog, secondary_locked, transport,
):
    from contextlib import ExitStack

    from ouroboros import platform_layer, utils
    from supervisor.events import dispatch_event
    from supervisor.inline_carrier import _UnarmedFrames
    from supervisor.log_addressing import TurnEventQueue

    drive, shared = tmp_path / "task-drive", tmp_path / "data"
    bus = SimpleQueue()

    def put_with_lost_reply(event):
        bus.put_nowait(event)
        raise OSError("bus reply lost after acceptance")

    inner = SimpleNamespace(put_nowait=put_with_lost_reply) if transport == "bus-reply-lost" else bus
    carrier = _UnarmedFrames(None if transport == "host-alone" else inner)
    ctx = SimpleNamespace(drive_root=drive, budget_drive_root=str(shared), task_id="wake",
                          drive_logs=lambda: drive / "logs", event_queue=TurnEventQueue(
                              carrier, "wake", None, direct_chat=False))
    primary = [root / "logs" / "events.jsonl" for root in (drive, shared)]
    secondary = shared / "logs" / "supervisor.jsonl"
    real_acquire = platform_layer.acquire_exclusive_file_lock
    with ExitStack() as stack:
        for path in [*primary, *([secondary] if secondary_locked else [])]:
            lock = utils.jsonl_append_lock_path(path)
            fd = real_acquire(lock, timeout_sec=0, owner_aware_stale=True)
            assert fd is not None
            stack.callback(platform_layer.release_exclusive_file_lock, lock, fd)

        def acquire_without_wait(path, **kwargs):
            if path in {utils.jsonl_append_lock_path(log) for log in primary}:
                kwargs["timeout_sec"] = 0  # reach the real contention refusal without waiting four seconds
            if path == utils.jsonl_append_lock_path(secondary):
                assert kwargs["timeout_sec"] == 0  # the supervisor may not wait on the log lock
            return real_acquire(path, **kwargs)

        frames = []
        monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", acquire_without_wait)
        monkeypatch.setattr(utils, "_log_sink", lambda row: frames.append(row) if row.get("task_id") == "wake" else None)
        event = {"type": "safety_hold", "tool": "place_reply", "reason": "test both locks"}
        records._emit_durable_safety_event(ctx, event)
        if transport != "host-alone":
            assert not secondary.exists()  # a queue attempt, even with a lost reply, must not replay locally
            dispatch_event(bus.get_nowait(), SimpleNamespace(DRIVE_ROOT=shared, append_jsonl=utils.append_jsonl,
                                                             bridge=SimpleNamespace(push_log=frames.append)))
        assert not any(path.exists() for path in primary) and frames == []
        assert bus.empty()
        if secondary_locked:
            assert not secondary.exists()
            assert "Safety audit fallback write unconfirmed" in caplog.text
        else:
            fallback = json.loads(secondary.read_text())
            assert fallback["type"] == "safety_audit_fallback"
            assert fallback["event"] == {**event, "task_id": "wake", "ts": fallback["ts"]}


def test_index_failure_does_not_suppress_the_original_durable_audit(tmp_path, monkeypatch):
    ctx = SimpleNamespace(drive_root=tmp_path, task_id="wake", drive_logs=lambda: tmp_path / "logs")
    def unavailable(*args):
        raise OSError("index unavailable")
    monkeypatch.setattr(records, "_record_task_checks", unavailable)
    records._emit_safety_mode_skip(ctx, "place_reply", "off", "check")
    event = json.loads((tmp_path / "logs" / "events.jsonl").read_text())
    assert event["type"] == "safety_mode_skip" and event["task_id"] == "wake"
