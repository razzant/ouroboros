"""Worker queue ordering at the Project and Telegram delivery boundaries (#5612)."""

import asyncio
import importlib.util
import json
import sys
from collections import deque
from contextvars import Context
from datetime import datetime, timedelta, timezone
from itertools import count
from pathlib import Path
from time import monotonic
from types import ModuleType, SimpleNamespace

import pytest

from ouroboros import project_placement, server_liveness, utils
from ouroboros.chat_references import projection_fields
from ouroboros.event_bus import CHAT_OUTBOUND
from ouroboros.gateway.history import make_chat_history_endpoint
from ouroboros.gateway.projects import api_project_from_task
from ouroboros.projects_registry import bind_task_to_project, create_project, project_binding_for_task
from ouroboros.task_finalization import OWED_REGISTERED, prepare_terminal_send_event, register_final_answer_owed
from ouroboros.task_results import write_task_result
from supervisor import event_observation, events, events_chat_delivery, loop_load, message_bus, workers
from tests._budget_pause_exact_helpers import _install_queue
from tests._dialogue import chat_rows, confirm_first_use, progress_rows
from tests.worker_pool_support import affirm_ready


@pytest.fixture
def host(tmp_path, monkeypatch):
    q, _, _ = _install_queue(tmp_path, monkeypatch)
    confirm_first_use(tmp_path)
    bridge = message_bus.LocalChatBridge()
    frames, records = [], []
    bridge._broadcast_fn = frames.append
    bus = event_observation.ObservedEventQueue()
    for key, value in {"DATA_DIR": tmp_path, "_BRIDGE": bridge,
                       "load_state": lambda: {"owner_id": 7, "owner_chat_id": 1},
                       "publish_event": lambda *_: None}.items():
        monkeypatch.setattr(message_bus, key, value)
    monkeypatch.setattr(workers, "get_event_q", lambda *_a, **_kw: bus)
    monkeypatch.setattr(utils, "_log_sink", None)
    monkeypatch.setattr(loop_load, "CONSUMER", loop_load.ConsumerWindow())
    monkeypatch.setattr(events_chat_delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    monkeypatch.setattr(events_chat_delivery, "_ACTIVE_DELIVERIES", set())
    monkeypatch.setattr(events_chat_delivery, "_DEFERRED_DELIVERIES", set())
    # Keep the normal terminal validation, publication and release; no engines, Git or reaper.
    monkeypatch.setattr(events, "_authoritative_terminal_cost", lambda *_: {})
    monkeypatch.setattr(events, "_checkpoint_coop_roots_on_root_done", lambda *_: None)
    monkeypatch.setattr("supervisor.update_merge.abort_orphaned_assisted_tx", lambda *_: None)
    monkeypatch.setattr("supervisor.update_merge.release_assisted_writer_gate_after_task", lambda *_: None)
    monkeypatch.setattr("ouroboros.peer_replies.deliver_owed", lambda *_a, **_kw: None)
    monkeypatch.setattr("supervisor.task_reaper.enqueue_terminal_file_recovery",
                        lambda *_: pytest.fail("Unexpected terminal file recovery"))

    def append(path, row):
        records.append(row)
        utils.append_jsonl(path, row)

    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, EVENT_Q=bus, bridge=bridge, RUNNING=q.RUNNING,
                          PENDING=q.PENDING, WORKERS=workers.WORKERS, append_jsonl=append,
                          send_with_budget=message_bus.send_with_budget, persist_queue_snapshot=q.persist_queue_snapshot)
    yield SimpleNamespace(root=tmp_path, bus=bus, ctx=ctx, frames=frames, sent_at=utils.utc_now_iso)
    assert not [r for r in records if r.get("type") in {"send_message_event_error", "worker_event_handler_error",
                                                       "invalid_worker_event", "unknown_worker_event"}]


def _drain(host):
    now = monotonic()
    liveness = [now, {}, now, None]
    for _ in range(20):
        server_liveness.drain_worker_events(host.bus, host.ctx, liveness,
                                           on_restart=lambda *_: pytest.fail("Unexpected restart"))
        if host.bus.empty():
            return
    pytest.fail("A finite worker event queue did not drain")


def _running(host, task_id, room, **fields):
    task = {"id": task_id, "type": "task", "chat_id": room, "root_task_id": task_id, "_attempt": 1, **fields}
    host.ctx.RUNNING[task_id] = {"task": task, "attempt": 1}
    write_task_result(host.root, task_id, "running", chat_id=room, **{
        k: task[k] for k in ("root_task_id", "parent_task_id", "delegation_role", "project_id") if k in task
    })
    if pid := task.get("project_id"):
        bind_task_to_project(host.root, task_id, pid, room, origin={"absent": "mid_task_no_origin"})
    return task


def _progress(host, task, text, **meta):
    host.bus.put({"type": "send_message", "task_id": task["id"], "root_task_id": task["root_task_id"],
                  "chat_id": task["chat_id"], "task_attempt": 1, "text": text, "is_progress": True,
                  "role": "assistant", "system_type": "model_narration", "ts": host.sent_at(),
                  "progress_meta": {"narration": True, **meta},
                  **({"parent_task_id": task["parent_task_id"]} if "parent_task_id" in task else {})})


def _answer(host, task, text, *, enqueue=True):
    event = prepare_terminal_send_event(host.root, task, text, {"terminal_origin": "model_final"}, {
        "type": "send_message", "task_id": task["id"], "root_task_id": task["root_task_id"],
        "chat_id": task["chat_id"], "task_attempt": 1, "text": text, "log_text": text,
        "format": "markdown", "ts": host.sent_at(),
    }, presence=False)
    assert register_final_answer_owed(task, event, env_drive_root=host.root) == OWED_REGISTERED
    if enqueue:
        host.bus.put(event)
    return event


def _telegram_plugin(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "skills" / "telegram"
    package = ModuleType("tg_delivery_scope_test")
    package.__path__ = [str(root)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    spec = importlib.util.spec_from_file_location(f"{package.__name__}.plugin", root / "plugin.py")
    plugin = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, plugin)
    spec.loader.exec_module(plugin)
    return plugin, sys.modules[f"{package.__name__}.lib.telegram_state"]


def test_common_telegram_mirror_keeps_the_answer_and_restarts_only_the_progress_bubble(host, monkeypatch):
    a_room = create_project(host.root, "answer-project", name="Answer project", settings={})
    b_room = create_project(host.root, "progress-project", name="Progress project", settings={})
    a = _running(host, "answer-work", a_room["chat_id"], project_id=a_room["id"])
    b = _running(host, "progress-work", b_room["chat_id"], project_id=b_room["id"])
    assert a["chat_id"] != b["chat_id"]

    plugin, state = _telegram_plugin(monkeypatch)
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "en")
    tg_dir = host.root / "state" / "skills" / "telegram"
    tg_dir.mkdir(parents=True)
    sink, bot, child = 777, "12345", "progress-helper"
    (tg_dir / "settings.json").write_text(json.dumps({
        "TELEGRAM_CHAT_ID": str(sink), "TELEGRAM_MIRROR_MODE": "all", "TELEGRAM_MIRROR_PROGRESS": "on",
        "TELEGRAM_SILENT_MODE": "on", "TELEGRAM_SUBAGENT_CARDS": "on",
    }), encoding="utf-8")

    class Api:
        def get_state_dir(self):
            return str(tg_dir)

        def get_settings(self, _keys):
            return {"TELEGRAM_BOT_TOKEN": f"{bot}:fixture-only-not-a-credential"}

        def log(self, level, text):
            assert level != "error", text

    api = Api()
    requests, bubbles = [], {}

    async def post(_client, method, _safe_method, data, files, _timeout):
        assert int(data["chat_id"]) == sink and files is None, data
        if method == "sendMessage":
            assert data.get("disable_notification") is True
            message_id = 100 + len(bubbles)
        else:
            assert method == "editMessageText"
            message_id = int(data["message_id"])
            assert message_id in bubbles
        requests.append((method, message_id, data["text"]))
        bubbles[message_id] = data["text"]
        return SimpleNamespace(status_code=200, json=lambda: {"ok": True, "result": {"message_id": message_id}})

    monkeypatch.setattr(plugin.TelegramClient, "_post", post)
    outbound = plugin._make_outbound(api)

    def publish(topic, frame):
        if topic == CHAT_OUTBOUND:
            asyncio.run(outbound(frame))

    monkeypatch.setattr(message_bus, "publish_event", publish)
    _progress(host, b, "Helper scheduled", subagent_event="scheduled", subagent_task_id=child)
    _progress(host, b, "Progress one")
    _drain(host)
    helper_id, first_id = tuple(bubbles)
    assert state._get_subagent_msg(api, bot, sink, child) == helper_id
    helper_text, first_text = bubbles[helper_id], bubbles[first_id]
    assert "Progress project" in first_text and "Progress one" in first_text

    # Both later notes entered the worker queue before the independent answer.
    _progress(host, b, "Progress two")
    _progress(host, b, "Progress three")
    _answer(host, a, "Final answer")
    _drain(host)

    answer_id, next_id = tuple(bubbles)[2:]
    assert [(method, mid) for method, mid, _ in requests] == [
        ("sendMessage", helper_id), ("sendMessage", first_id), ("sendMessage", answer_id),
        ("sendMessage", next_id), ("editMessageText", next_id),
    ]
    assert bubbles[helper_id] == helper_text and bubbles[first_id] == first_text
    assert "Answer project" in bubbles[answer_id] and "Final answer" in bubbles[answer_id]
    assert "Progress project" in requests[3][2] and "Progress two" in requests[3][2]
    assert "Progress project" in bubbles[next_id] and "Progress three" in bubbles[next_id]
    assert state._get_subagent_msg(api, bot, sink, child) == helper_id
    assert state._reply_reference(api, bot, sink, helper_id) == f"task:{child}"

    stored = {row["text"]: row for row in (*chat_rows(host.root), *progress_rows(host.root))}
    for mid, task, text in ((first_id, b, "Progress one"), (answer_id, a, "Final answer"),
                            (next_id, b, "Progress three")):
        ref = state._message_ref(api, bot, sink, mid)
        address = projection_fields(stored[text])["row_address"]
        assert address and (ref["chat_id"], ref["task_id"]) == (task["chat_id"], task["id"])
        reply = {"reply_to_message": {"message_id": mid, "from": {"is_bot": True}}}
        assert state._reply_target(api, bot, sink, reply)["address"] == address


def test_answer_taken_after_an_independent_move_uses_its_new_room(host, monkeypatch):
    project = create_project(host.root, "between-takes", name="Between takes", settings={})
    task = _running(host, "between-takes-work", 1)
    _progress(host, task, "First take in Main")
    _answer(host, task, "Second take in Project")  # the producer still knows only Main

    async def body():
        return {"task_id": task["id"], "project_id": project["id"], "name": project["name"]}

    request = SimpleNamespace(json=body, app=SimpleNamespace(state=SimpleNamespace(drive_root=host.root)))
    take, limits = host.bus.drain_pass_batch, []

    def take_after_move(limit, remaining):
        limits.append(limit)
        if len(limits) == 2:
            assert [(row["text"], row["chat_id"]) for row in progress_rows(host.root)] == [("First take in Main", 1)]
            # The owner endpoint runs as a separate request, with no consumer binding snapshot to invalidate.
            response = Context().run(lambda: asyncio.run(api_project_from_task(request)))
            assert response.status_code == 200, response.body
            assert json.loads(response.body)["binding"]["task_id"] == task["id"]
            assert host.ctx.RUNNING[task["id"]]["task"]["chat_id"] == 1
        return take(limit, remaining)

    monkeypatch.setattr(host.bus, "drain_pass_batch", take_after_move)
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_TAKE_MAX_EVENTS", 1)
    monkeypatch.setattr(server_liveness, "time", SimpleNamespace(monotonic=lambda: 10.0))
    server_liveness.drain_worker_events(host.bus, host.ctx, [10.0, {}, 0.0, None],
                                        on_restart=lambda *_: pytest.fail("Unexpected restart"))

    assert limits == [1, 1] and host.bus.empty(), "the move and answer must share one pass across two takes"
    answer = "Second take in Project"
    [frame] = [frame for frame in host.frames if frame.get("type") == "chat" and frame.get("content") == answer]
    [row] = [row for row in chat_rows(host.root) if row["text"] == answer]
    assert (frame["task_id"], frame["chat_id"], row["chat_id"]) == (task["id"], project["chat_id"], project["chat_id"])
    assert frame["row_address"] == projection_fields(row)["row_address"]


@pytest.mark.parametrize("door", ["event", "owner-button"])
@pytest.mark.parametrize("first_answer", ["moved", "neighbor"])
def test_stale_producer_room_after_placement(host, monkeypatch, door, first_answer):
    project = create_project(host.root, "target-room", name="Target project", settings={})
    target = project["chat_id"]
    moved = _running(host, "moved", 1)
    neighbor = _running(host, "neighbor", target, project_id=project["id"])
    main = _running(host, "main-distractor", 1)
    slot = affirm_ready(SimpleNamespace(wid=0, busy_task_id=moved["id"]))
    host.ctx.WORKERS[0] = slot
    host.ctx.RUNNING[moved["id"]]["worker_id"] = 0
    # Reconnect orders chat and progress by source time, with chat first on ties. Give these
    # distinct steps their own source times even when the host clock repeats a tick.
    start = datetime.now(timezone.utc) - timedelta(seconds=1)
    ticks = count()
    host.sent_at = lambda: (start + timedelta(milliseconds=next(ticks))).isoformat()
    _progress(host, moved, "First moved step")

    if door == "event":
        writes = []

        def submit(job, *, on_stopped):
            assert [(row["text"], row["chat_id"]) for row in progress_rows(host.root)] == [("First moved step", 1)]
            assert project_binding_for_task(host.root, moved["id"]) is None
            writes.append(job)
            return True

        monkeypatch.setattr(project_placement, "submit_project_write", submit)
        host.bus.put({"type": "ensure_project_scope", "task_id": moved["id"], "root_task_id": moved["id"],
                      "chat_id": 1, "project_id": project["id"]})
        _drain(host)
        (write,) = writes
        write()  # Execute the real writer after proving the dispatcher's queue boundary.
        first_room = 1
    else:
        async def body():
            return {"task_id": moved["id"], "project_id": project["id"], "name": "Target project"}

        request = SimpleNamespace(json=body, app=SimpleNamespace(state=SimpleNamespace(drive_root=host.root)))
        response = asyncio.run(api_project_from_task(request))
        assert response.status_code == 200, response.body
        assert json.loads(response.body)["binding"]["task_id"] == moved["id"]
        assert not progress_rows(host.root)  # Placement committed independently of the unread worker event.
        first_room = target

    assert project_binding_for_task(host.root, moved["id"])["project_id"] == project["id"]
    assert host.ctx.RUNNING[moved["id"]]["task"]["chat_id"] == 1
    # A first delivery may outlive the child's RUNNING entry. Its producer still names its tree.
    lineage = {"root_task_id": moved["id"], "parent_task_id": moved["id"], "delegation_role": "subagent"}
    child = {"id": "moved-child", "chat_id": target, **lineage}
    assert child["id"] not in host.ctx.RUNNING
    _progress(host, main, "Main step")
    _progress(host, neighbor, "Neighbor step")
    _progress(host, moved, "Second moved step")
    _progress(host, child, "Moved child step", **lineage)
    _progress(host, neighbor, "Second neighbor step")
    tasks = {"moved": (moved, "Moved answer"), "neighbor": (neighbor, "Neighbor answer")}
    for who in (first_answer, "neighbor" if first_answer == "moved" else "moved"):
        _answer(host, *tasks[who])
    write_task_result(host.root, moved["id"], "completed", result="Moved answer", root_task_id=moved["id"],
                      chat_id=1, task_attempt=1, terminal_origin="model_final",
                      root_phase_checkpoint={"post_task_synthesis": "completed"})
    host.bus.put({"type": "task_done", "task_id": moved["id"], "root_task_id": moved["id"], "chat_id": 1,
                  "task_attempt": 1, "worker_id": 0, "status": "completed", "_files_prepared_attempt": 1})
    _drain(host)

    moved_steps = ["First moved step", "Second moved step", "Moved answer"]
    neighbor_steps = ["Neighbor step", "Second neighbor step", "Neighbor answer"]
    by_task = {moved["id"]: moved_steps, child["id"]: ["Moved child step"],
               neighbor["id"]: neighbor_steps, main["id"]: ["Main step"]}
    text_expected = {text: (tid, first_room if text == "First moved step" else 1 if tid == main["id"] else target)
                     for tid, steps in by_task.items() for text in steps}
    visible = []
    live_addresses = {}
    for frame in host.frames:
        if frame.get("type") == "chat" and (text := frame.get("content")) in text_expected:
            assert (frame["task_id"], frame["chat_id"]) == text_expected[text]
            assert text not in live_addresses and frame["row_address"]
            live_addresses[text] = frame["row_address"]
            visible.append(text)
        if frame.get("type") == "log" and frame["data"].get("type") == "task_done" and frame["data"]["task_id"] == moved["id"]:
            assert frame["data"]["status"] == "completed" and frame["chat_id"] == target
            visible.append("Moved done")

    moved_tree = ["First moved step", "Second moved step", "Moved child step", "Moved answer", "Moved done"]
    assert [text for text in visible if text in moved_tree] == moved_tree
    assert [text for text in visible if text in neighbor_steps] == neighbor_steps
    answers = [tasks[who][1] for who in (first_answer, "neighbor" if first_answer == "moved" else "moved")]
    assert [text for text in visible if text in {*answers, "Moved done", "Main step"}] == [
        *answers, "Moved done", "Main step",
    ]
    if first_answer == "moved":
        assert visible.index("Moved answer") < visible.index("Neighbor step")
    else:
        # The button commits before the queued T:p1 is drained, so U can pass even that step.
        bypassed = "First moved step" if door == "owner-button" else "Second moved step"
        assert visible.index("Neighbor answer") < visible.index(bypassed)

    # Reconnect uses a fresh history page, with no live frames to fill in missing rows.
    # The event door wrote T:p1 to Main before binding; the current room rule replays it in P.
    history = make_chat_history_endpoint(host.root)
    history_ids = set()
    for room in (1, target):
        request = SimpleNamespace(query_params={"chat_id": str(room), "reason": "reconnect"})
        response = asyncio.run(history(request))
        assert response.status_code == 200, response.body
        rows = [row for row in json.loads(response.body)["messages"] if row["text"] in text_expected]
        expected = {tid: steps for tid, steps in by_task.items() if (tid == main["id"]) == (room == 1)}
        assert {row["task_id"] for row in rows} == expected.keys()
        for tid, steps in expected.items():
            assert [row["text"] for row in rows if row["task_id"] == tid] == steps
        for row in rows:
            assert row["history_id"] and row["history_id"] not in history_ids
            history_ids.add(row["history_id"])
            assert row["row_address"] == live_addresses[row["text"]]
            assert row["is_progress"] == (row["text"] not in answers)
    assert slot.busy_task_id is None and moved["id"] not in host.ctx.RUNNING and neighbor["id"] in host.ctx.RUNNING


@pytest.mark.parametrize("taken_final", [False, True], ids=["late_controls_first", "return_taken_final"])
def test_busy_progress_keeps_its_sequence_age_and_final_barriers_after_handoff(host, monkeypatch, taken_final):
    from ouroboros import store, store_bindings

    project = create_project(host.root, "busy-progress", name="Busy progress", settings={})
    room = project["chat_id"]
    task = _running(host, "busy-progress-work", room, project_id=project["id"])
    tid = task["id"]
    slot = affirm_ready(SimpleNamespace(wid=0, busy_task_id=tid))
    host.ctx.WORKERS[0] = slot
    host.ctx.RUNNING[tid]["worker_id"] = 0
    final = _answer(host, task, "Final", enqueue=False)
    if not taken_final:
        # The normal live handoff precedes post-answer work. Its buffered final can still follow that work.
        host.bus.put(dict(final))
        _drain(host)
        assert host.ctx.RUNNING[tid]["reply_handed_off"] is True
    write_task_result(host.root, tid, "completed", result="Final", chat_id=room, root_task_id=tid,
                      task_attempt=1, terminal_origin="model_final", root_phase_checkpoint={"post_task_synthesis": "completed"})

    now = [100.0]
    for mod in (server_liveness, event_observation):
        monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_TAKE_MAX_EVENTS", 10)
    _progress(host, task, "First step")
    _progress(host, task, "Untouched tail")
    done = {"type": "task_done", "task_id": tid, "root_task_id": tid, "chat_id": room, "task_attempt": 1,
            "worker_id": 0, "status": "completed", "_files_prepared_attempt": 1}
    if taken_final:
        host.bus.put(final)
        host.bus.put(done)

    read, take, batches, seen = store_bindings._current, host.bus.drain_pass_batch, [], []
    busy, injected = True, False

    def read_while_busy(*args, **kwargs):
        nonlocal injected
        if not busy:
            return read(*args, **kwargs)
        if not injected:
            injected = True
            host.bus.put({"type": "steer_task", "task_id": "independent"})
            host.bus.put({"type": "cancel_task", "task_id": "independent"})
            if not taken_final:
                host.bus.put(final)
                host.bus.put(done)
        raise store.StoreBusy("database is locked", reason="contention")

    def take_and_record(*args, **kwargs):
        result = take(*args, **kwargs)
        batches.append(result[0])
        return result

    dispatch = events.dispatch_event

    def record_dispatch(evt, ctx):
        seen.append(evt.get("text", evt["type"]))
        return dispatch(evt, ctx)

    for control in ("steer_task", "cancel_task"):
        monkeypatch.setitem(events.EVENT_HANDLERS, control, lambda *_: None)
    monkeypatch.setattr(events, "dispatch_event", record_dispatch)
    monkeypatch.setattr(store_bindings, "_current", read_while_busy)
    monkeypatch.setattr(host.bus, "drain_pass_batch", take_and_record)
    assert server_liveness.drain_worker_events(host.bus, host.ctx, [0, {}, 0, None], on_restart=lambda *_: None)
    assert seen == ["First step"] and not progress_rows(host.root)
    assert host.bus.delivery_outstanding(final["delivery_id"])
    assert host.bus.pending_idle_inputs() == {tid}
    assert bool(host.ctx.RUNNING[tid].get("reply_handed_off")) is (not taken_final)

    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC

    busy, now[0] = False, now[0] + ACQUISITION_SLICE_SEC
    _drain(host)
    controls = ["steer_task", "cancel_task"]
    restored = ["First step", "Untouched tail", "Final", "task_done"]
    # Settlement queues the project's completion notice behind the existing controls.
    assert seen[1:] == (restored + controls if taken_final else controls + restored) + ["Busy progress · Done"]
    retry_batch, = [batch for batch in batches if any(row[0].get("_room_retries") for row in batch)]
    retried, = retry_batch
    initial, before = (batches[0][0], next(row for row in batches[0] if row[0].get("text") == "Untouched tail"))
    assert retried == ({**initial[0], "_room_retries": 1}, initial[1], initial[2] + ACQUISITION_SLICE_SEC, initial[3])
    after, = [row for batch in batches[1:] for row in batch if row[0].get("text") == "Untouched tail"]
    assert after == (before[0], before[1], before[2] + ACQUISITION_SLICE_SEC, before[3])
    assert [row["text"] for row in progress_rows(host.root) if row.get("task_id") == tid] == restored[:2]
    assert [row["text"] for row in chat_rows(host.root) if row.get("delivery_id") == final["delivery_id"]] == ["Final"]
    assert tid not in host.ctx.RUNNING and not host.bus.delivery_outstanding(final["delivery_id"])
