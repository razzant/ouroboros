"""Project chat continuity: managed-activity projection, finalizing honesty,
and durable owner-message persistence through the REAL routing chain.

Pins the four server seams of the continuity contract:

1. ``gateway.state._chat_activities_snapshot_safe`` unites direct
   registry turns with ROOT managed queue tasks (``queued``/``working``/
   ``finalizing``), deriving ``finalizing`` from the durable
   ``root_phase_checkpoint``.
2. ``supervisor.events._handle_typing_start`` stamps ``kind="managed_task"``
   on typing from RUNNING queue ROOTS (children stay kind-less). No in-repo
   client reads the stamp (wire compatibility); it is not authority over any
   client-side set.
3. ``agent_task_pipeline.emit_task_results`` marks a root's early final answer
   with ``progress_meta.task_phase="finalizing"`` exactly while post-task
   synthesis is still owed.
4. ``gateway.history`` withholds ``task_terminal_status`` and stamps
   ``task_phase="finalizing"`` on the rows of a completed-but-open-checkpoint
   task, retaining failed execution truth independently of finalization;
   a record without a checkpoint keeps legacy terminal semantics.

Plus the zero-mock persistence chain: ``server._process_bridge_updates`` with
the REAL ``log_chat`` writer must yield a history response that carries the
owner row and its routing annotation.
"""

from __future__ import annotations

import asyncio
import copy
import json
import types
from types import SimpleNamespace

import pytest

from supervisor.active_activity import get_direct_activity_registry


@pytest.fixture(autouse=True)
def _clean_registry():
    registry = get_direct_activity_registry()
    registry.clear()
    yield
    registry.clear()


def _root_task(task_id: str, chat_id: int = 5, project_id: str = "proj-a") -> dict:
    return {
        "id": task_id,
        "type": "task",
        "chat_id": chat_id,
        "project_id": project_id,
        "root_task_id": task_id,
        "delegation_role": "root",
        "text": "do the thing",
    }


def _subagent_task(task_id: str, parent_id: str, chat_id: int = 5) -> dict:
    return {
        "id": task_id,
        "type": "task",
        "chat_id": chat_id,
        "root_task_id": parent_id,
        "parent_task_id": parent_id,
        "delegation_role": "subagent",
        "text": "child work",
    }


# ---------------------------------------------------------------------------
# Seam 1: /api/state combined activity snapshot
# ---------------------------------------------------------------------------


def test_chat_activities_snapshot_projects_queue_roots_with_phases(tmp_path, monkeypatch):
    import supervisor.queue as queue_mod
    from ouroboros.gateway import state as gateway_state
    from ouroboros.task_results import STATUS_COMPLETED, STATUS_RUNNING, write_task_result

    monkeypatch.setattr(queue_mod, "PENDING", [
        {**_root_task("queued-root"), "queued_at": "2026-08-17T10:00:00+00:00"},
        _subagent_task("queued-child", "queued-root"),
    ])
    monkeypatch.setattr(queue_mod, "RUNNING", {
        "running-root": {"task": _root_task("running-root"), "started_at": 111.0},
        "finalizing-root": {"task": _root_task("finalizing-root"), "started_at": 222.0},
        "running-child": {"task": _subagent_task("running-child", "running-root"), "started_at": 5.0},
    })
    gateway_state._FINALIZING_MEMO.clear()
    write_task_result(tmp_path, "running-root", STATUS_RUNNING, result="working")
    write_task_result(
        tmp_path, "finalizing-root", STATUS_COMPLETED,
        result="answer stored",
        root_phase_checkpoint={"post_task_synthesis": "running"},
    )
    get_direct_activity_registry().register(
        "direct-1", chat_id=5, kind="direct_chat", client_message_id="cmid-1",
    )

    rows = {row["activity_id"]: row for row in gateway_state._chat_activities_snapshot_safe(tmp_path)}

    assert rows["direct-1"]["kind"] == "direct_chat"
    queued = rows["queued-root"]
    # queued_at is an ISO string on queue rows; the wire carries real epoch.
    started_at = queued.pop("started_at")
    assert started_at > 1_700_000_000
    assert queued == {
        "activity_id": "queued-root",
        "chat_id": 5,
        "project_id": "proj-a",
        "client_message_id": "",
        "kind": "managed_task",
        "phase": "queued",
        "suggested_name": "do the thing",  # the run's name as its card shows it, never its whole order
        "can_resume": False,
        "cancelable": True,
        "task_attempt": 1,
        # K8: no narration, no calls, not detached, no registered room for "proj-a" yet.
        "last_line": "",
        "last_line_at": "",
        "tool_calls": 0,
        "detached": False,
        "project_name": "",
    }
    assert rows["running-root"]["phase"] == "working"
    assert rows["running-root"]["started_at"] == 111.0
    assert rows["finalizing-root"]["phase"] == "finalizing"
    # Subagents are never census activities: the census enumerates direct
    # turns and managed ROOTS by design, and their own task cards carry the
    # children.
    assert "queued-child" not in rows
    assert "running-child" not in rows


@pytest.mark.parametrize(("bound", "kind"), [(False, "direct_chat"), (True, "managed_task")])
def test_snapshot_rehomes_activity_without_changing_sources(tmp_path, monkeypatch, kind, bound):
    """Both live owners follow their Project binding without rewriting ingress."""
    import supervisor.queue as queue_mod
    from ouroboros.gateway import state as gateway_state

    registry = get_direct_activity_registry()
    if kind == "direct_chat":
        registry.register("root", chat_id=1, client_message_id="owner-message")
    direct_rows = registry.snapshot()
    original_direct = copy.deepcopy(direct_rows)
    running = {} if kind == "direct_chat" else {
        "root": {"task": _root_task("root", chat_id=1, project_id=""), "started_at": 9.0},
    }
    original_running = copy.deepcopy(running)
    bindings = {"root": {"project_id": "task-converted", "chat_id": 77}} if bound else {}
    original_bindings = copy.deepcopy(bindings)
    monkeypatch.setattr(queue_mod, "PENDING", [])
    monkeypatch.setattr(queue_mod, "RUNNING", running)
    gateway_state._FINALIZING_MEMO.clear()

    rows = gateway_state._chat_activities_snapshot_safe(tmp_path, bindings, direct_turns=direct_rows)

    expected = original_direct[0] if kind == "direct_chat" else {
        "activity_id": "root", "chat_id": 1, "project_id": "",
        "kind": "managed_task", "phase": "working", "started_at": 9.0,
        "client_message_id": "", "task_attempt": 1, "suggested_name": "do the thing",
        "can_resume": False, "cancelable": True,
    }
    # K8: the census row's own facts (no narration, no calls, not detached, no registered room).
    k8 = {"last_line": "", "last_line_at": "", "tool_calls": 0, "detached": False, "project_name": ""}
    assert rows == [{**expected, **k8, **bindings.get("root", {})}]
    assert direct_rows == original_direct
    assert registry.snapshot() == original_direct
    assert running == original_running
    assert bindings == original_bindings
    if direct_rows:
        assert rows[0] is not direct_rows[0]


def test_bound_direct_activity_question_uses_project_without_mutating_raw_snapshot(tmp_path, monkeypatch):
    from ouroboros.gateway import state as gateway_state
    from ouroboros.owner_quiz import record_asked
    from ouroboros.owner_wait import set_owner_wait
    from ouroboros.projects_registry import create_project
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from supervisor import queue

    project = create_project(tmp_path, "waiting-project", name="Waiting Project")
    write_task_result(tmp_path, "direct", STATUS_RUNNING)
    record_asked(tmp_path, "direct", quiz_id="q1", question="Proceed?", options=["Yes", "No"], wait_for_answer=True)
    set_owner_wait(tmp_path, "direct", {"quiz_id": "q1", "wait_id": "w1", "state": "waiting"})
    registry = get_direct_activity_registry()
    registry.register("direct", chat_id=1, client_message_id="owner-message")
    direct_rows = registry.snapshot()
    original_direct = copy.deepcopy(direct_rows)
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(queue, "RUNNING", {})
    gateway_state._FINALIZING_MEMO.clear()

    rows = gateway_state._chat_activities_snapshot_safe(
        tmp_path, {"direct": {"project_id": project["id"], "chat_id": project["chat_id"]}},
        direct_turns=direct_rows,
    )

    assert rows[0]["required_question"]["project_id"] == project["id"]
    assert rows[0]["required_question"]["quiz_state"] == "open"
    assert direct_rows == original_direct
    assert registry.snapshot() == original_direct


def test_finalizing_probe_follows_checkpoint_lifecycle(tmp_path):
    from ouroboros.gateway import state as gateway_state
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result

    gateway_state._FINALIZING_MEMO.clear()
    assert gateway_state._managed_task_finalizing(tmp_path, "absent") is False

    write_task_result(
        tmp_path, "root-x", STATUS_COMPLETED,
        root_phase_checkpoint={"post_task_synthesis": "pending_once"},
    )
    assert gateway_state._managed_task_finalizing(tmp_path, "root-x") is True

    write_task_result(
        tmp_path, "root-x", STATUS_COMPLETED,
        root_phase_checkpoint={"post_task_synthesis": "completed"},
        result="synthesis landed, checkpoint closed",
    )
    assert gateway_state._managed_task_finalizing(tmp_path, "root-x") is False


def test_api_state_emits_combined_activities_field(tmp_path, monkeypatch):
    import supervisor.queue as queue_mod
    from ouroboros.gateway.state import api_state
    from supervisor import queue, state, workers
    from starlette.requests import Request

    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TOTAL_BUDGET", "0")  # no global limit
    monkeypatch.setattr(state, "load_state", lambda: {"current_branch": "ouroboros"})
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "PENDING", [])
    monkeypatch.setattr(workers, "RUNNING", {})
    monkeypatch.setattr(queue, "get_evolution_status_snapshot", lambda **_kwargs: {})
    monkeypatch.setattr(queue_mod, "PENDING", [_root_task("q-root", chat_id=3)])
    monkeypatch.setattr(queue_mod, "RUNNING", {})
    # The routing decision rides a direct turn's lead (``events._handle_work_lead``): the census carries it, the
    # legacy direct list keeps the declared ``ActiveDirectTurn`` shape without it.
    routed = {"status": "selected", "model": "acme/large", "reason": "a synthetic routing decision"}
    turn = get_direct_activity_registry().register("turn-routed", chat_id=3, client_message_id="cmid-routed")
    turn.model_routing_result = dict(routed)
    request = Request({
        "type": "http", "method": "GET", "path": "/api/state", "headers": [],
        "query_string": b"", "scheme": "http", "server": ("test", 80),
        "client": ("test", 1),
        "app": types.SimpleNamespace(state=types.SimpleNamespace(drive_root=tmp_path, app_start=0.0)),
    })

    payload = json.loads(asyncio.run(api_state(request)).body)

    [direct] = payload["active_direct_turns"]
    assert direct["activity_id"] == "turn-routed" and "model_routing_result" not in direct
    census = {row["activity_id"]: row for row in payload["active_chat_activities"]}
    assert census["turn-routed"]["model_routing_result"] == routed
    managed = [row for row in payload["active_chat_activities"] if row["kind"] == "managed_task"]
    assert [row["activity_id"] for row in managed] == ["q-root"]
    assert managed[0]["phase"] == "queued"
    assert managed[0]["chat_id"] == 3


def test_active_chat_activity_contract_mirrors_direct_turn_shape():
    from typing import get_args, get_type_hints

    from ouroboros.gateway.contracts import ActiveChatActivity, ActiveDirectTurn, ActivityRunTitle, StateResponse

    fields = ActiveChatActivity.__annotations__
    additional_keys = {
        "required_question", "required_question_unavailable", "project_admission_hold", "pause_cause", "owner_wait",
        "status", "outcome_axes", "reason_code", "root_phase_checkpoint", "timeout_retry_from", "original_task_id",
        "finishing_reviews", "late_work", "can_resume", "cancelable", "cancel_origin", "delegated_runs_unreconciled",
        # The exact Close offer an expired, parked work may be closed with (#4123):
        # a Close grant, never Resume authority.
        "close_expired",
        # An adopted answer's custody and origin, read beside the axes by the status fold.
        "finalization_recovery", "terminal_origin",
        # K8 census facts for every chat (project_id is already a direct-turn field).
        "last_line", "last_line_at", "tool_calls", "detached", "place_origin", "project_name",
        # A wake title is paired with the census attempt, not an ordinary direct-turn field.
        "run_title",
        # A moved text Presence turn takes the owner's Pause (#2566).
        "presence_pause",
        # Routing's choice for this work's opening lead is a census fact; the legacy direct list drops it
        # (checked on the wire in ``test_api_state_emits_combined_activities_field``).
        "model_routing_result",
    }
    assert {key: value for key, value in fields.items() if key not in additional_keys} == ActiveDirectTurn.__annotations__
    assert set(fields) - set(ActiveDirectTurn.__annotations__) == additional_keys
    hints = get_type_hints(ActiveChatActivity, include_extras=True)
    for key in additional_keys:
        assert "NotRequired" in str(hints[key])
    assert get_args(hints["run_title"]) == (ActivityRunTitle,)
    assert "active_chat_activities" in StateResponse.__annotations__


# ---------------------------------------------------------------------------
# Seam 2: typing frames from RUNNING queue roots carry the managed kind
# ---------------------------------------------------------------------------


class _BridgeProbe:
    def __init__(self):
        self.calls = []

    def send_chat_action(self, chat_id, action="typing", **kwargs):
        self.calls.append({"chat_id": chat_id, "action": action, **kwargs})
        return True


def test_typing_start_stamps_managed_kind_for_running_root():
    from supervisor.events import _handle_typing_start

    ctx = SimpleNamespace(
        bridge=_BridgeProbe(),
        RUNNING={"root-1": {"task": _root_task("root-1", chat_id=4)}},
    )
    _handle_typing_start(
        {"type": "typing_start", "chat_id": 4, "task_id": "root-1", "phase": "thinking"},
        ctx,
    )

    assert ctx.bridge.calls[0]["kind"] == "managed_task"
    assert ctx.bridge.calls[0]["activity_id"] == "root-1"


def test_typing_start_keeps_subagent_and_unknown_tasks_kindless():
    from supervisor.events import _handle_typing_start

    ctx = SimpleNamespace(
        bridge=_BridgeProbe(),
        RUNNING={"child-1": {"task": _subagent_task("child-1", "root-1", chat_id=4)}},
    )
    _handle_typing_start(
        {"type": "typing_start", "chat_id": 4, "task_id": "child-1", "phase": "thinking"},
        ctx,
    )
    _handle_typing_start(
        {"type": "typing_start", "chat_id": 4, "task_id": "not-in-queue", "phase": "thinking"},
        ctx,
    )

    assert [call["kind"] for call in ctx.bridge.calls] == ["", ""]


def test_typing_start_registry_kind_outranks_queue_stamp():
    from supervisor.events import _handle_typing_start

    get_direct_activity_registry().register(
        "turn-1", chat_id=4, kind="direct_chat", client_message_id="cmid-9",
    )
    ctx = SimpleNamespace(
        bridge=_BridgeProbe(),
        RUNNING={"turn-1": {"task": _root_task("turn-1", chat_id=4)}},
    )
    _handle_typing_start(
        {"type": "typing_start", "chat_id": 4, "task_id": "turn-1", "phase": "thinking"},
        ctx,
    )

    assert ctx.bridge.calls[0]["kind"] == "direct_chat"


def test_typing_start_addresses_the_bound_project_chat(tmp_path):
    """A task bound to a project AFTER admission keeps its origin chat on the
    queue row, so the frame must resolve the binding at emission or the
    indicator types into Main while the work lives in the project room."""
    from ouroboros.projects_registry import bind_task_to_project
    from supervisor.events import _handle_typing_start

    binding = bind_task_to_project(
        tmp_path, "root-bound", "typing-proj", 4242, origin={"absent": "system"}
    )
    ctx = SimpleNamespace(
        bridge=_BridgeProbe(),
        DRIVE_ROOT=tmp_path,
        RUNNING={"root-bound": {"task": _root_task("root-bound", chat_id=1)}},
    )
    _handle_typing_start(
        {"type": "typing_start", "chat_id": 1, "task_id": "root-bound", "phase": "thinking"},
        ctx,
    )

    assert binding["project_chat_id"] == 4242
    assert ctx.bridge.calls[0]["chat_id"] == 4242
    assert ctx.bridge.calls[0]["kind"] == "managed_task"


def test_typing_start_addresses_the_bound_project_chat_for_a_direct_turn(tmp_path):
    """The same binding-first order for a registry-tracked turn, which never
    appears in the RUNNING table at all."""
    from ouroboros.projects_registry import bind_task_to_project
    from supervisor.events import _handle_typing_start

    bind_task_to_project(
        tmp_path, "turn-bound", "typing-turn-proj", 4343, origin={"absent": "system"}
    )
    get_direct_activity_registry().register(
        "turn-bound", chat_id=1, kind="direct_chat", client_message_id="cmid-4",
    )
    ctx = SimpleNamespace(bridge=_BridgeProbe(), DRIVE_ROOT=tmp_path, RUNNING={})
    _handle_typing_start(
        {"type": "typing_start", "chat_id": 1, "task_id": "turn-bound", "phase": "thinking"},
        ctx,
    )

    assert ctx.bridge.calls[0]["chat_id"] == 4343
    assert ctx.bridge.calls[0]["kind"] == "direct_chat"


# ---------------------------------------------------------------------------
# Seam 3: the early final answer carries the typed finalizing marker
# ---------------------------------------------------------------------------


def _emit_final(tmp_path, monkeypatch, task):
    import ouroboros.agent_task_pipeline as pipeline

    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)
    pending_events = []
    drive_logs = tmp_path / "logs"
    drive_logs.mkdir(parents=True, exist_ok=True)
    pipeline.emit_task_results(
        env=SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path),
        memory=object(),
        llm=object(),
        pending_events=pending_events,
        task=task,
        text="the answer",
        usage={"rounds": 1, "cost": 0.0},
        llm_trace={"tool_calls": [], "reasoning_notes": []},
        start_time=0.0,
        drive_logs=drive_logs,
        ctx=SimpleNamespace(pending_restart_reason=""),
    )
    return pending_events


def test_root_final_send_carries_finalizing_phase_marker(tmp_path, monkeypatch):
    events = _emit_final(tmp_path, monkeypatch, {
        "id": "root-final", "root_task_id": "root-final",
        "type": "task", "chat_id": 1, "text": "verify",
    })

    send = next(evt for evt in events if evt["type"] == "send_message")
    assert send["progress_meta"]["task_phase"] == "finalizing"
    done = next(evt for evt in events if evt["type"] == "task_done")
    # The final message precedes task_done; task_done itself is unmarked.
    assert events.index(send) < events.index(done)
    assert "task_phase" not in done


def test_completed_checkpoint_suppresses_finalizing_marker(tmp_path, monkeypatch):
    """The work still awaits its first ending, but its synthesis is already settled. A repeated ending of
    the finished work publishes no second answer: only ``task_done`` of the stored row."""
    from ouroboros.task_results import STATUS_RUNNING, load_task_result, write_task_result
    from supervisor.terminal_delivery import pending_deliveries

    task = {"id": "root-done", "root_task_id": "root-done", "type": "task", "chat_id": 1, "text": "verify"}
    write_task_result(
        tmp_path, "root-done", STATUS_RUNNING,
        root_phase_checkpoint={"post_task_synthesis": "completed"},
    )
    events = _emit_final(tmp_path, monkeypatch, dict(task))

    send, = [evt for evt in events if evt["type"] == "send_message"]
    assert send["text"] == "the answer" and "task_phase" not in (send.get("progress_meta") or {})
    ended, owed = load_task_result(tmp_path, "root-done", signed=True), pending_deliveries(tmp_path)
    assert ended[0]["status"] == "completed" and ended[0]["root_phase_checkpoint"]["post_task_synthesis"] == "completed"
    assert [row["delivery_id"] for row in owed] == [send["delivery_id"]]

    repeated = _emit_final(tmp_path, monkeypatch, dict(task))
    assert [evt["type"] for evt in repeated] == ["task_done"]
    assert load_task_result(tmp_path, "root-done", signed=True) == ended and pending_deliveries(tmp_path) == owed




# ---------------------------------------------------------------------------
# Seam 4: history withholds terminal truth while the checkpoint is open
# ---------------------------------------------------------------------------


def _write_history_rows(tmp_path, task_id):
    logs = tmp_path / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "progress.jsonl").write_text(
        json.dumps({
            "ts": "2026-08-17T10:00:00+00:00", "type": "send_message",
            "task_id": task_id, "is_progress": True, "direction": "out",
            "chat_id": 1, "user_id": 1, "text": "step one", "content": "step one",
        }) + "\n",
        encoding="utf-8",
    )
    (logs / "chat.jsonl").write_text(
        json.dumps({
            "ts": "2026-08-17T10:00:05+00:00", "direction": "out",
            "chat_id": 1, "user_id": 1, "text": "final answer",
            "task_id": task_id, "format": "markdown",
        }) + "\n",
        encoding="utf-8",
    )


def _history_messages(tmp_path):
    from ouroboros.gateway.history import make_chat_history_endpoint

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "20"})))
    return json.loads(response.body.decode("utf-8"))["messages"]


def test_history_holds_terminal_truth_while_checkpoint_open(tmp_path):
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result

    _write_history_rows(tmp_path, "fin-task")
    write_task_result(
        tmp_path, "fin-task", STATUS_COMPLETED,
        result="stored",
        root_phase_checkpoint={"post_task_synthesis": "running"},
    )

    messages = _history_messages(tmp_path)
    rows = [m for m in messages if m.get("task_id") == "fin-task"]
    assert rows, "expected fin-task rows in the history window"
    assert all(m.get("task_phase") == "finalizing" for m in rows)
    assert all("task_terminal_status" not in m for m in rows)


def test_history_resolves_terminal_truth_once_checkpoint_closes(tmp_path):
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result

    _write_history_rows(tmp_path, "fin-task")
    write_task_result(
        tmp_path, "fin-task", STATUS_COMPLETED,
        result="stored",
        root_phase_checkpoint={"post_task_synthesis": "completed"},
        cost_usd=0.25, cost_final=True,
    )

    messages = _history_messages(tmp_path)
    progress = next(m for m in messages if m.get("is_progress") and m.get("task_id") == "fin-task")
    assert progress["task_terminal_status"] == "completed"
    assert progress.get("task_phase") != "finalizing"


def test_history_without_checkpoint_keeps_legacy_terminal_semantics(tmp_path):
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result

    _write_history_rows(tmp_path, "fin-task")
    write_task_result(tmp_path, "fin-task", STATUS_COMPLETED, result="stored")

    messages = _history_messages(tmp_path)
    progress = next(m for m in messages if m.get("is_progress") and m.get("task_id") == "fin-task")
    assert progress["task_terminal_status"] == "completed"


def test_history_split_drive_running_with_open_checkpoint_is_finalizing(tmp_path):
    """A split-drive project root keeps canonical status scheduled/running
    until copy-back; the open checkpoint alone proves finalization began."""
    from ouroboros.task_results import STATUS_RUNNING, write_task_result

    _write_history_rows(tmp_path, "fin-task")
    write_task_result(
        tmp_path, "fin-task", STATUS_RUNNING,
        result="running on child drive",
        root_phase_checkpoint={"post_task_synthesis": "running"},
    )

    messages = _history_messages(tmp_path)
    rows = [m for m in messages if m.get("task_id") == "fin-task"]
    assert rows and all(m.get("task_phase") == "finalizing" for m in rows)
    assert all("task_terminal_status" not in m for m in rows)


@pytest.mark.parametrize("post_work", ["pending_once", "running"])
def test_history_failed_main_keeps_outcome_and_post_work_controls_until_close(tmp_path, post_work):
    """Failure stays visible while its post-work owner remains actionable.

    Old progress/answer rows contain no failure text or outcome snapshot:
    replay must project the canonical failed axis without settling the card.
    """
    from ouroboros.task_results import STATUS_FAILED, write_task_result

    _write_history_rows(tmp_path, "fin-task")
    wait = {
        "wait_id": "post-light", "revision": 1, "task_attempt": 1, "role": "light",
        "model": "claudexor::codex=gpt-test", "source": "codex",
        "credential_profile_id": "personal", "credential_harness": "codex",
        "reason": "quota", "reset_at": "", "auto_continue": True,
        "state": "waiting", "worker_slot_held": False,
    }
    write_task_result(
        tmp_path, "fin-task", STATUS_FAILED,
        result="boom", reason_code="main_execution_failed",
        outcome_axes={"execution": {"status": "failed"}},
        root_phase_checkpoint={"post_task_synthesis": post_work},
        model_waits={wait["wait_id"]: wait},
    )
    from ouroboros import dialogue_store as ds
    ds.append(tmp_path, "progress", {
        "type": "task_model_wait", "task_id": "fin-task", "chat_id": 1,
        "ts": "2026-08-17T10:00:06+00:00", **wait,
    })

    messages = _history_messages(tmp_path)
    rows = [m for m in messages if m.get("task_id") == "fin-task"]
    assert rows and all(m.get("task_phase") == "finalizing" for m in rows)
    assert all("task_terminal_status" not in m for m in rows)
    progress = next(m for m in rows if m.get("is_progress"))
    assert progress["outcome_axes"]["execution"]["status"] == "failed"
    assert progress["reason_code"] == "main_execution_failed"
    assert progress["outcome_final"] is False
    waiting = next(m for m in rows if m.get("system_type") == "task_model_wait")
    assert waiting["model_waits"]["post-light"] == wait

    write_task_result(
        tmp_path, "fin-task", STATUS_FAILED,
        root_phase_checkpoint={"post_task_synthesis": "completed"},
    )
    messages = _history_messages(tmp_path)
    progress = next(m for m in messages if m.get("is_progress") and m.get("task_id") == "fin-task")
    assert progress["task_terminal_status"] == "failed"
    assert progress["outcome_axes"]["execution"]["status"] == "failed"
    assert progress["reason_code"] == "main_execution_failed"
    assert progress["outcome_final"] is True
    assert progress.get("task_phase") != "finalizing"
    waiting = next(m for m in messages if m.get("system_type") == "task_model_wait")
    assert waiting["task_terminal_status"] == "failed"


def test_history_cancelled_with_open_checkpoint_stays_terminal(tmp_path):
    """Cancellation ends the post-work owner despite an old open checkpoint."""
    from ouroboros.task_results import STATUS_CANCELLED, write_task_result

    _write_history_rows(tmp_path, "fin-task")
    write_task_result(
        tmp_path, "fin-task", STATUS_CANCELLED,
        outcome_axes={"execution": {"status": "failed"}},
        root_phase_checkpoint={"post_task_synthesis": "running"},
    )

    messages = _history_messages(tmp_path)
    progress = next(m for m in messages if m.get("is_progress") and m.get("task_id") == "fin-task")
    assert progress["task_terminal_status"] == "cancelled"
    assert progress["outcome_final"] is True
    assert progress.get("task_phase") != "finalizing"


# ---------------------------------------------------------------------------
# Zero-mock persistence chain: bridge intake -> real log_chat -> history
# ---------------------------------------------------------------------------


def test_owner_project_message_survives_into_history_with_annotation(tmp_path, monkeypatch):
    import server
    import supervisor.message_bus as message_bus
    from ouroboros.projects_registry import create_project, update_project

    project = create_project(tmp_path, "racer", name="Race day")
    chat_id = int(project["chat_id"])
    # The room's sole reader is a live executor (D6); a queued root no longer
    # consumes ordinary room input (tests/test_room_reader.py pins that half).
    running = {"running-root": {"task": {
        "id": "running-root",
        "chat_id": chat_id,
        "root_task_id": "running-root",
        "delegation_role": "root",
        "drive_root": str(tmp_path),
    }}}
    acks = []

    class Bridge:
        def get_updates(self, offset=0, timeout=1):
            return [{
                "update_id": 1,
                "message": {
                    "chat": {"id": chat_id},
                    "from": {"id": 1},
                    "text": "please also fix the failing test",
                    "source": "web",
                    "client_message_id": "owner-msg-1",
                },
            }]

        def send_routing_ack(self, *args, **kwargs):
            acks.append((args, kwargs))

        def broadcast(self, _payload):
            return None

    class _Consciousness:
        def inject_observation(self, _text):
            return None

    ctx = types.SimpleNamespace(
        DRIVE_ROOT=tmp_path,
        PENDING=[],
        RUNNING=running,
        load_state=lambda: {"owner_id": 1, "owner_chat_id": 1, "session_id": "s-1"},
        update_state=lambda fn: fn({"owner_id": 1, "owner_chat_id": 1}),
        consciousness=_Consciousness(),
        get_chat_agent=lambda: types.SimpleNamespace(_busy=False),
        handle_chat_direct=lambda *a, **k: pytest.fail("mailbox delivery must not run a turn"),
        send_with_budget=lambda *a, **k: pytest.fail("routing receipts must not create bubbles"),
    )
    # REAL persistence: log_chat writes the canonical row under this data root.
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "s-1"})

    server._process_bridge_updates(Bridge(), 0, ctx)

    assert acks and acks[-1][1]["status"] == "delivered"
    # The receipt keeps the room name it showed, even without a project_id on the unnamed reader.
    assert update_project(tmp_path, "racer", name="Next season")["name"] == "Next season"
    from ouroboros.gateway.history import make_chat_history_endpoint

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(
        query_params={"chat_id": str(chat_id), "limit": "20"},
    )))
    messages = json.loads(response.body.decode("utf-8"))["messages"]
    owner_rows = [m for m in messages if m.get("client_message_id") == "owner-msg-1"]
    assert owner_rows, "the owner row must survive into durable history"
    row = owner_rows[0]
    assert row["role"] == "user"
    assert row["text"] == "please also fix the failing test"
    destination = {  # #968: the live work the words reached and its room; a nameless work is never named by its id
        "project_id": "racer", "project_chat_id": chat_id, "project_name": "Race day",
        "target_task_ids": ["running-root"], "target_titles": [],
    }
    # The receipt names the physical row it belongs to (CLIENT_CONTRACT "Annotation receipts"): the address is
    # assembled here from the canonical saved row, never read back from the receipt under test.
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address

    address = format_address(row_address(dict(dialogue_store.accepted_row(tmp_path, chat_id, "owner-msg-1").row)))
    assert row["chat_annotation"] == {
        "source_row_address": address,
        "action": "mailbox_delivery",
        "target": "running-root",
        "target_label": "Race day",
        "status": "delivered",
        "attachment_manifest": [],
        **destination,
    }
    for key in ("target_label", *destination):
        assert acks[-1][1][key] == row["chat_annotation"][key]
    assert acks[-1][1]["source_row_address"] == address  # the live receipt names the same row
