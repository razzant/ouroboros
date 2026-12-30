
from tests import _dialogue as dialogue_test
import json
import pathlib
from types import SimpleNamespace

import pytest

import ouroboros.agent_task_pipeline as pipeline
from tests._workspace_git import git_repository


def _finish_project_phase(root, tid, **fields):
    row = pipeline.load_task_result(root, tid, strict=True)
    return pipeline.write_task_result(root, tid, row["status"], **fields,
        root_phase_checkpoint={**row["root_phase_checkpoint"], "post_task_synthesis": "completed"})


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("work_ref,outcome", [("", "silent"), ("child", "deferred")])
def test_caught_presence_exception_keeps_the_delivery_decision_on_attempt_zero(tmp_path, monkeypatch, work_ref, outcome, skip):
    from ouroboros import obligations
    from ouroboros.agent import _task_exception_terminal
    from ouroboros.presence_runner import presence_result_from_stored
    from ouroboros.task_finalization import UNREGISTERED_FINAL_DELIVERY, unregistered_exception_answer

    root, env = _synthesis_root(tmp_path)
    tid = "presence-early-end"
    task = {"id": tid, "chat_id": 7, "type": "presence", "_is_direct_chat": True, "_presence_turn": True,
            "_execution_owner": {"task_id": tid, "task_attempt": 0}, "metadata": {"presence_event_identity": "event"}}
    if skip:
        task["_skip_post_task_synthesis"] = True
    pipeline.write_task_result(root, tid, "running", chat_id=7, task_attempt=0, metadata=task["metadata"])
    answer = _task_exception_terminal(env, task, RuntimeError("loop failed"), root / "logs",
        answer_delivery=unregistered_exception_answer(task, None, will_enqueue=True))
    early = pipeline.load_task_result(root, tid, strict=True)
    assert early[UNREGISTERED_FINAL_DELIVERY] == {"delivery_id": None, "task_attempt": 0}
    assert "presence_outcome" not in early["metadata"]
    # The same attempt, exception and timestamp on disk do not give another catch the right to finish it.
    duplicate = _task_exception_terminal(env, task, RuntimeError("loop failed"), root / "logs")
    pipeline._store_task_result(env, task, *duplicate)
    assert pipeline.load_task_result(root, tid, strict=True) == early
    dispatch, events = [], []
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **kw: dispatch.append(tid))
    ctx = SimpleNamespace(_swarm_handoff_attempt={"status": "scheduled", "task_id": work_ref} if work_ref else None)
    pipeline.emit_task_results(env, None, None, events, task, *answer, 0.0, root / "logs", ctx=ctx)
    stored = pipeline.load_task_result(root, tid, strict=True)
    assert stored["status"] == "failed" and stored["reason_code"] == "task_exception"
    assert stored["terminal_time"] == early["terminal_time"] and stored["task_attempt"] == 0
    assert stored["metadata"]["presence_event_identity"] == "event" and not stored.get(UNREGISTERED_FINAL_DELIVERY)
    assert (stored["metadata"]["presence_outcome"], stored["metadata"]["presence_result_text"]) == (outcome, "")
    replay = presence_result_from_stored(stored, tid, root)
    assert (replay.outcome, replay.text, replay.work_ref) == (outcome, "", work_ref)
    assert not any(event["type"] == "send_message" for event in events)
    for private in ("_exception_end", "_defer_post_task"):
        assert private not in json.dumps([early, stored, events])
    # The post-task worker has not claimed its phase yet. A second final has no dispatch right.
    pipeline.emit_task_results(env, None, None, [], task, *answer, 0.0, root / "logs")
    assert dispatch == ([] if skip else [tid]) and pipeline.load_task_result(root, tid, strict=True) == stored
    if skip:
        assert "root_phase_checkpoint" not in early and "root_phase_checkpoint" not in stored
        assert not obligations.members(root, "project_letters")


@pytest.mark.parametrize("split", [False, True])
def test_caught_project_exception_owes_one_journal_entry_from_the_first_write(tmp_path, monkeypatch, split):
    from ouroboros import config, headless, obligations, projects_registry as projects, terminal_projection
    from ouroboros.agent import OuroborosAgent, _task_exception_terminal
    from ouroboros.project_facts import project_journal_path
    from supervisor import terminal_delivery

    root, env = _synthesis_root(tmp_path)
    monkeypatch.setattr(config, "DATA_DIR", root)
    project = projects.create_project(root, "garden")
    tid, stages = "garden-exception", []
    _stubbed_stages(monkeypatch, stages)
    task = {"id": tid, "type": "task", "_attempt": 1, "chat_id": project["chat_id"], "project_id": "garden"}
    if split:
        env.drive_root = headless.prepare_task_drive(root, tid, "empty")
        task.update(drive_root=str(env.drive_root), budget_drive_root=str(root))
    drive = env.drive_root
    assert OuroborosAgent._persist_running_record(SimpleNamespace(env=env, _task_started_ts=1700000000), task)
    answer = _task_exception_terminal(env, task, RuntimeError("loop failed"), drive / "logs")
    early = pipeline.load_task_result(drive, tid, strict=True)
    assert early["root_phase_checkpoint"] == {"project_result": None, "post_task_synthesis": "pending_once"}
    if split:
        assert not obligations.members(drive, "project_letters")
    else:
        assert obligations.members(root, "project_letters")[tid]["ts"] == early["ts"]
    events = []
    pipeline.emit_task_results(env, None, None, events, task, *answer, 0.0, drive / "logs")
    final, = [event for event in events if event["type"] == "send_message"]
    terminal_delivery.register_delivery(root, final["delivery_id"], emitted=final)
    if split:
        headless.copy_child_task_result(root, task)
    terminal_projection.settle_terminal_projection(root, tid, task=task)
    row = pipeline.load_task_result(root, tid, strict=True)
    assert row["status"] == "failed" and row["terminal_time"] == early["terminal_time"]
    assert row["ts"] == early["ts"] and "completion_observations" in row
    assert row["root_phase_checkpoint"]["post_task_synthesis"] == "completed"
    assert row["root_phase_checkpoint"]["project_result"]["project_id"] == "garden"
    assert projects.get_project(root, "garden")["last_task_result_id"] == tid
    assert not obligations.members(root, "project_letters")
    _task_exception_terminal(env, {**task, "project_id": "other"}, RuntimeError("late"), drive / "logs")
    pipeline._store_task_result(env, {**task, "project_id": "other"}, *answer)
    terminal_projection.settle_terminal_projection(root, tid, task=task)
    assert stages.count("memory_fallback_draft") == 1
    assert pipeline.load_task_result(drive, tid, strict=True)["result"] == answer[0]
    assert pipeline.load_task_result(root, tid, strict=True)["root_phase_checkpoint"] == row["root_phase_checkpoint"]
    assert not obligations.members(root, "project_letters")
    rows = [json.loads(line) for line in project_journal_path("garden").read_bytes().splitlines()]
    assert [(r["task_id"], r["kind"]) for r in rows] == [(tid, "blocked")]


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("status,fields", [
    ("running", {"task_attempt": 1}),
    ("running", {"task_attempt": 0, "budget_pause": {"state": "paused", "task_attempt": 0}}),
    ("failed", {"task_attempt": 0, "reason_code": "task_exception"}),
    ("failed", {"root_phase_checkpoint": {"post_task_synthesis": "paused"}}),
    ("completed", {"task_attempt": 0}),
    ("cancelled", {"task_attempt": 0}),
])
def test_late_exception_cannot_claim_another_ending_or_pause(tmp_path, status, fields, skip):
    from ouroboros import obligations
    from ouroboros.agent import _task_exception_terminal

    root, env = _synthesis_root(tmp_path)
    task = {"id": "late", "type": "task", "_attempt": 0, "chat_id": 1, "project_id": "garden"}
    if skip:
        task["_skip_post_task_synthesis"] = True
    pipeline.write_task_result(root, "late", status, result="Earlier", project_id="other", metadata={"held": True}, **fields)
    before = pipeline.load_task_result(root, "late", strict=True)
    answer = _task_exception_terminal(env, task, RuntimeError("late"), root / "logs")
    assert answer[1]["_exception_end"] is False and pipeline.load_task_result(root, "late", strict=True) == before
    pipeline._store_task_result(env, task, *answer)
    assert pipeline.load_task_result(root, "late", strict=True) == before
    assert not obligations.members(root, "project_letters")


@pytest.mark.parametrize("skip,key", [(False, "task_attempt"), (True, "attempt")])
def test_an_unidentified_exception_cannot_borrow_a_metadata_attempt(tmp_path, skip, key):
    from ouroboros import obligations
    from ouroboros.agent import _task_exception_terminal

    root, env = _synthesis_root(tmp_path)
    task = {"id": "metadata-only", "chat_id": 1, "_skip_post_task_synthesis": skip}
    pipeline.write_task_result(root, task["id"], "running", metadata={key: 0})
    before = pipeline.load_task_result(root, task["id"], strict=True)
    answer = _task_exception_terminal(env, task, RuntimeError("late"), root / "logs")
    assert answer[1]["_exception_end"] is False
    pipeline._store_task_result(env, task, *answer)
    assert pipeline.load_task_result(root, task["id"], strict=True) == before
    assert not obligations.members(root, "project_letters")


@pytest.mark.parametrize("winner", ["same", "later"])
def test_skipped_exception_rechecks_attempt_after_the_first_write_failed(tmp_path, monkeypatch, winner):
    from ouroboros import obligations, task_results
    from ouroboros.agent import _task_exception_terminal

    root, env = _synthesis_root(tmp_path)
    task = {"id": "skipped", "chat_id": 7, "_attempt": 0, "_skip_post_task_synthesis": True,
            "type": "presence", "_presence_turn": True, "_is_direct_chat": True}
    pipeline.write_task_result(root, task["id"], "running", task_attempt=0)

    def unavailable(*args, **kwargs):
        raise OSError("first write unavailable")

    with monkeypatch.context() as fault:
        fault.setattr(task_results, "write_task_result", unavailable)
        answer = _task_exception_terminal(env, task, RuntimeError("loop failed"), root / "logs")
    assert answer[1]["_exception_end"] is None
    if winner == "later":
        pipeline.write_task_result(root, task["id"], "running", task_attempt=1, result="New attempt")
    before = pipeline.load_task_result(root, task["id"], strict=True)
    events = []
    pipeline.emit_task_results(env, None, None, events, task, *answer, 0.0, root / "logs")
    row = pipeline.load_task_result(root, task["id"], strict=True)
    assert [e["status"] for e in events if e["type"] == "task_done"] == ([] if winner == "later" else ["failed"])
    if winner == "later":
        assert row == before
    else:
        assert (row["status"], row["task_attempt"], row["result"]) == ("failed", 0, answer[0])
    assert "root_phase_checkpoint" not in row and not obligations.members(root, "project_letters")


@pytest.mark.parametrize("phase", ["running", "paused", "completed", "degraded"])
def test_an_exception_handoff_cannot_reopen_a_phase_that_advanced(tmp_path, phase):
    from ouroboros import obligations
    from ouroboros.agent import _task_exception_terminal

    root, env = _synthesis_root(tmp_path)
    task = {"id": "advanced", "type": "task", "_attempt": 1, "chat_id": 1}
    answer = _task_exception_terminal(env, task, RuntimeError("loop failed"), root / "logs")
    checkpoint = {"post_task_synthesis": phase, "project_result": None}
    if phase == "paused":
        checkpoint["post_task_pause"] = {"pause_id": "held"}
    pipeline.write_task_result(root, task["id"], "failed", root_phase_checkpoint=checkpoint)
    before = pipeline.load_task_result(root, task["id"], strict=True)
    letters = obligations.members(root, "project_letters")
    pipeline._store_task_result(env, task, *answer)
    assert pipeline.load_task_result(root, task["id"], strict=True) == before
    assert letters and obligations.members(root, "project_letters") == letters


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("winner", ["own", "foreign"])
def test_presence_claim_after_lost_first_write_precedes_delivery(tmp_path, monkeypatch, skip, winner):
    from ouroboros import task_results
    from ouroboros.agent import _task_exception_terminal
    from ouroboros.presence_runner import presence_result_from_stored

    root, env = _synthesis_root(tmp_path)
    tid = "presence-lost-first-write"
    task = {"id": tid, "type": "presence", "chat_id": 7, "_presence_turn": True, "_is_direct_chat": True,
            "_execution_owner": {"task_id": tid, "task_attempt": 0}, "_skip_post_task_synthesis": skip,
            "metadata": {"presence_event_identity": "event"}}
    pipeline.write_task_result(root, tid, "running", task_attempt=0, metadata=task["metadata"])

    def unavailable(*args, **kwargs):
        raise OSError("first write unavailable")

    with monkeypatch.context() as fault:
        fault.setattr(task_results, "write_task_result", unavailable)
        answer = _task_exception_terminal(env, task, RuntimeError("loop failed"), root / "logs")
    assert answer[1]["_exception_end"] is None
    events, dispatch = [], []
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **kw: dispatch.append(tid))
    if winner == "foreign":
        pipeline.write_task_result(root, tid, "running", task_attempt=1, result="Another attempt")
        before = pipeline.load_task_result(root, tid, strict=True)
        monkeypatch.setattr(pipeline, "build_presence_result_event", lambda *a, **kw: pytest.fail("late delivery"))
    ctx = SimpleNamespace(_swarm_handoff_attempt={"status": "scheduled", "task_id": "child"})
    pipeline.emit_task_results(env, None, None, events, task, *answer, 0.0, root / "logs", ctx=ctx)
    row = pipeline.load_task_result(root, tid, strict=True)
    if winner == "foreign":
        assert row == before and not events and not dispatch
        return
    assert row["status"] == "failed" and row["task_attempt"] == 0 and "completion_observations" in row
    assert [e["status"] for e in events if e["type"] == "task_done"] == ["failed"]
    replay = presence_result_from_stored(row, tid, root)
    assert (replay.outcome, replay.text, replay.work_ref) == ("deferred", "", "child")
    assert dispatch == ([] if skip else [tid])


@pytest.mark.parametrize("case", ["old_result", "changed_text", "changed_phase"])
def test_known_ending_precedes_outbox_and_artifacts(tmp_path, monkeypatch, case):
    from ouroboros.agent import _task_exception_terminal

    root, env = _synthesis_root(tmp_path)
    tid, events = "already-ended", []
    task = {"id": tid, "type": "task", "chat_id": 1, "_attempt": 0}
    if case == "old_result":
        pipeline.write_task_result(root, tid, "failed", task_attempt=0, result="Earlier")
        answer = "Later", {"rounds": 1}, {"tool_calls": []}
    else:
        text, usage, trace = _task_exception_terminal(env, task, RuntimeError("loop failed"), root / "logs")
        if case == "changed_phase":
            pipeline.write_task_result(root, tid, "failed", root_phase_checkpoint={"post_task_synthesis": "running"})
        answer = ("Later" if case == "changed_text" else text), usage, trace
    before = pipeline.load_task_result(root, tid, strict=True)

    def forbidden(*args, **kwargs):
        pytest.fail("A retained end cannot publish a new answer or prepare new evidence")

    monkeypatch.setattr(pipeline, "register_final_answer_owed", forbidden)
    monkeypatch.setattr(pipeline, "_collect_review_evidence_bundle", forbidden)
    monkeypatch.setattr("ouroboros.task_finalization.build_completion_observations", forbidden)
    pipeline.emit_task_results(env, None, None, events, task, *answer, 0.0, root / "logs")
    assert [(event["type"], event["status"]) for event in events] == [("task_done", "failed")]
    assert pipeline._store_task_result(env, task, *answer) == before
    assert pipeline.load_task_result(root, tid, strict=True) == before


def test_exception_still_checks_the_phase_inside_the_final_write(tmp_path, monkeypatch):
    from ouroboros.agent import _task_exception_terminal

    root, env = _synthesis_root(tmp_path)
    task = {"id": "phase-race", "type": "task", "chat_id": 1, "_attempt": 0}
    answer = _task_exception_terminal(env, task, RuntimeError("loop failed"), root / "logs")
    write = pipeline.write_task_result

    def advance_then_write(*args, **kwargs):
        write(root, task["id"], "failed", root_phase_checkpoint={"post_task_synthesis": "running"})
        return write(*args, **kwargs)

    monkeypatch.setattr(pipeline, "write_task_result", advance_then_write)
    row = pipeline._store_task_result(env, task, *answer)
    assert row["root_phase_checkpoint"]["post_task_synthesis"] == "running"
    assert "completion_observations" not in row


@pytest.mark.parametrize("producer,stored,status", [
    ({"_attempt": 0}, {"task_attempt": 1}, "failed"),
    ({"_attempt": 0}, {"metadata": {"attempt": 1}}, "running"),
    ({"metadata": {"attempt": 0}}, {"task_attempt": 1}, "running"),
    ({"metadata": {"task_attempt": 1}}, {"metadata": {"attempt": 0}}, "running"),
    ({}, {"metadata": {"task_attempt": 0}}, "running"),
    ({}, {"task_attempt": 0}, "failed"),
])
def test_ordinary_stop_cannot_publish_over_another_attempt(tmp_path, monkeypatch, producer, stored, status):
    root, env = _synthesis_root(tmp_path)
    tid, events = "late-stop", []
    task = {"id": tid, "type": "task", "chat_id": 1, "_is_direct_chat": True, **producer}
    usage = {"execution_status": "failed", "reason_code": pipeline.REASON_OWNER_REQUESTED_FINALIZATION}
    pipeline.write_task_result(root, tid, status, result="Other attempt", **stored)
    before = pipeline.load_task_result(root, tid, strict=True)

    def forbidden(*args, **kwargs):
        pytest.fail("A stopped root must still check its attempt before any publication")

    monkeypatch.setattr(pipeline, "register_final_answer_owed", forbidden)
    monkeypatch.setattr(pipeline, "_collect_review_evidence_bundle", forbidden)
    monkeypatch.setattr("ouroboros.task_finalization.build_completion_observations", forbidden)
    monkeypatch.setattr(pipeline, "_build_swarm_efficiency", forbidden)
    pipeline.emit_task_results(env, None, None, events, task, "Stopped", usage, {}, 0.0, root / "logs",
                               ctx=SimpleNamespace(_skip_post_task_synthesis=True))
    assert task["_skip_post_task_synthesis"] and not events
    assert pipeline._store_task_result(env, task, "Stopped", usage, {}) == before
    assert pipeline.load_task_result(root, tid, strict=True) == before


def test_skipped_root_rechecks_ordinary_stop_in_the_write(tmp_path, monkeypatch):
    root, env = _synthesis_root(tmp_path)
    tid = "stop-race"
    task = {"id": tid, "type": "task", "_attempt": 0, "chat_id": 1, "_skip_post_task_synthesis": True}
    usage = {"execution_status": "failed", "reason_code": pipeline.REASON_OWNER_REQUESTED_FINALIZATION}
    write = pipeline.write_task_result
    write(root, tid, "running", task_attempt=0)

    def change_attempt_then_write(*args, **kwargs):
        write(root, tid, "failed", task_attempt=1, result="Other attempt")
        return write(*args, **kwargs)

    monkeypatch.setattr(pipeline, "write_task_result", change_attempt_then_write)
    row = pipeline._store_task_result(env, task, "Stopped", usage, {"tool_calls": []})
    assert (row["task_attempt"], row["result"]) == (1, "Other attempt")
    assert "completion_observations" not in row and "root_phase_checkpoint" not in row


@pytest.mark.parametrize("reason", [pipeline.REASON_OWNER_REQUESTED_FINALIZATION, "context_capacity"])
def test_skipped_root_still_delivers_its_own_stop_or_start_refusal(tmp_path, monkeypatch, reason):
    root, env = _synthesis_root(tmp_path)
    tid, events = "own-turn", []
    task = {"id": tid, "type": "task", "_is_direct_chat": True, "chat_id": 1,
            "_execution_owner": {"task_id": tid, "task_attempt": 0}}
    if reason == "context_capacity":
        task["_skip_post_task_synthesis"] = True
    else:
        pipeline.write_task_result(root, tid, "running", task_attempt=0)
    usage = {"reason_code": reason, "execution_status": "infra_failed", "terminal_origin": "host_notice"}
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **kw: pytest.fail("unexpected synthesis"))
    pipeline.emit_task_results(env, None, None, events, task, "Stopped", usage, {"tool_calls": []}, 0.0,
                               root / "logs", ctx=SimpleNamespace(_skip_post_task_synthesis=True))
    row = pipeline.load_task_result(root, tid, strict=True)
    assert (row["status"], row["task_attempt"], row["reason_code"]) == ("failed", 0, reason)
    assert "completion_observations" in row and "root_phase_checkpoint" not in row
    assert [e["type"] for e in events] == ["send_message", "task_metrics", "task_done"]


def test_direct_project_completion_writes_the_real_last_result_pointer(tmp_path, monkeypatch):
    from ouroboros.projects_registry import create_project, get_project
    from ouroboros.terminal_projection import settle_terminal_projection

    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    project = create_project(tmp_path, "room-proof", name="Room proof")
    task = {"id": "native-room-result", "type": "task", "chat_id": project["chat_id"],
            "project_id": project["id"], "text": "Inspect the room", "_is_direct_chat": True}
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)
    pending = []
    pipeline.emit_task_results(
        SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path), None, None,
        pending, task, "Room evidence retained.", {"rounds": 1},
        {"tool_calls": [], "reasoning_notes": []}, 0.0, tmp_path / "logs",
    )
    assert not get_project(tmp_path, project["id"]).get("last_task_result_id")
    _finish_project_phase(tmp_path, task["id"])
    settle_terminal_projection(tmp_path, task["id"])
    assert get_project(tmp_path, project["id"])["last_task_result_id"] == task["id"]
    assert pipeline.load_task_result(tmp_path, task["id"])["result"] == "Room evidence retained."
    assert not any(event["type"] == "project_digest" for event in pending)


@pytest.mark.parametrize("split,direct,admitted", [
    (False, False, "plot"), (False, True, ""), (True, False, "plot"),
])
def test_completion_uses_the_move_even_after_the_roster_evicted_it(tmp_path, monkeypatch, split, direct, admitted):
    from ouroboros import config, headless, peer_roster, projects_registry as registry, store, store_bindings
    from ouroboros.project_facts import project_journal_path
    from ouroboros.server_routing_context import _latest_project_task_result, _recent_root_results
    from ouroboros.utils import utc_now_iso
    from tests._bindings import save_bindings
    from tests._shared import write_queue_document

    root, tid = tmp_path, "moved-root"
    monkeypatch.setattr(config, "DATA_DIR", root)
    for pid in ("plot", "garden"):
        registry.create_project(root, pid)
        pipeline.write_task_result(root, pid, "completed", project_id=pid, result="Earlier", ts="2020-01-01")
        registry.update_project(root, pid, last_task_result_id=pid)
    chat = registry.get_project(root, "garden")["chat_id"]
    peers = [f"peer-{n}" for n in range(257)]
    store_bindings.projection(root)
    with monkeypatch.context() as writer:
        writer.setattr(store_bindings, "_HELD", {})
        save_bindings(root, {"bindings": {key: {"task_id": key, "project_id": "garden", "project_chat_id": chat}
                                          for key in [tid, *peers]}})
    write_queue_document(root / "state/queue_snapshot.json", {"ts": utc_now_iso(),
        "pending": [{"id": key, "task": {"id": key, "chat_id": 1}} for key in [tid, *peers]]})
    roster = peer_roster.independent_roots(root)["roots"]
    assert len(roster) == 258 and roster[0]["chat_id"] == chat and tid not in store_bindings.last_known(root)
    drive = headless.prepare_task_drive(root, tid, "empty") if split else root
    task = {"id": tid, "type": "task", "text": "Transplant", "chat_id": 1, "project_id": admitted,
            "_is_direct_chat": direct, **({"workspace_root": str(root / "bed")} if admitted else {}),
            **({"drive_root": str(drive), "budget_drive_root": str(root)} if split else {})}
    events, stages = [], []
    _stubbed_stages(monkeypatch, stages)
    monkeypatch.setattr(pipeline, "in_worker_process", lambda: True)
    from ouroboros import obligations, terminal_projection
    from supervisor import terminal_delivery
    from supervisor.event_observation import ObservedEventQueue

    mirrors, bus = [], ObservedEventQueue()

    def acknowledge(root, event, **kw):
        mirrors.append(event)
        terminal_delivery.register_delivery(root, event["delivery_id"], emitted=event)
        return True

    monkeypatch.setattr(terminal_delivery, "enqueue_terminal_delivery", acknowledge)

    def busy(*args, **kwargs):
        raise store.StoreBusy("display unavailable", reason="contention")

    lookups, read = [], store_bindings.result_project

    def measure(txn, key):
        lookups.append((pathlib.Path(txn.root), key))
        return read(txn, key)

    with monkeypatch.context() as fault:
        fault.setattr(store_bindings, "result_project", busy)
        fault.setattr(store_bindings, "_read", busy)
        fault.setattr(store_bindings, "_current", lambda *_: pytest.fail("read every binding"))
        assert tid not in store_bindings.slim_rows(root, [tid], strict=False)
        pipeline.emit_task_results(SimpleNamespace(drive_root=drive, repo_dir=root), None, None, events,
            task, "Transplanted.", {"rounds": 1}, {"tool_calls": [], "reasoning_notes": []}, 0.0, drive / "logs")
        if split:
            headless.copy_child_task_result(root, task)
        if task.get("workspace_root"):
            pipeline.write_task_result(root, tid, "completed", artifact_status=headless.ARTIFACT_STATUS_READY_NO_CHANGES)
        assert terminal_projection.settle_terminal_projection(root, tid, task=task) == "deferred"
        saved = pipeline.load_task_result(root, tid, strict=True)
        assert saved["project_id"] == admitted and saved["root_phase_checkpoint"]["project_result"] is None
        token = saved["canonical_terminal_projection_ready"]["token"]
        assert not mirrors and not project_journal_path("garden").exists()
        assert set(obligations.members(root, "project_letters")) == {tid}
    final = next(e for e in events if e["type"] == "send_message" and e["task_id"] == tid)
    terminal_delivery.register_delivery(root, final["delivery_id"], emitted=final)
    with monkeypatch.context() as recovery:
        recovery.setattr(store_bindings, "result_project", measure)
        recovery.setattr(store_bindings, "_current", lambda *_: pytest.fail("read every binding"))
        terminal_projection.settle_terminal_projection(root, tid, task=task, event_queue=bus)
        terminal_projection.settle_terminal_projection(root, tid, task=task, event_queue=bus)
    result = pipeline.load_task_result(root, tid, strict=True)
    assert result["canonical_terminal_projection"]["token"] == token
    assert [(e["progress_meta"]["project_id"], e["terminal_projection_token"]) for e in mirrors] == (
        [] if direct else [("garden", token)])
    assert not obligations.members(root, "project_letters")
    assert lookups == [(root, tid)]
    assert task["project_id"] == admitted and result["result"] == "Transplanted."
    assert result["root_phase_checkpoint"]["post_task_synthesis"] == "completed"
    assert [e["status"] for e in events if e["type"] == "task_done"] == ["completed"]
    pointers = {pid: registry.get_project(root, pid)["last_task_result_id"] for pid in ("plot", "garden")}
    digest = [e["project_id"] for e in events if e["type"] == "project_digest"]
    print("Roster size, result, pointers, digest:", len(roster), result["project_id"], pointers, digest)
    assert result["project_id"] == "garden" and pointers == {"plot": "plot", "garden": tid}
    assert not project_journal_path("plot").exists()
    assert not digest  # recency and the pointer now share the registry write
    assert project_journal_path("garden").exists() is not direct
    ctx = SimpleNamespace(DRIVE_ROOT=root)
    for pid, latest in pointers.items():
        assert _latest_project_task_result(ctx, pid)["task_id"] == latest
        assert _recent_root_results(ctx, pid)[0][0]["task_id"] == latest


@pytest.mark.parametrize("split,admission", [(False, "legacy"), (True, "legacy"), (False, "folder"), (False, "none")])
def test_a_move_beats_an_older_event_snapshot_without_a_folder_census(tmp_path, monkeypatch, split, admission):
    import contextvars
    from ouroboros import config, headless, projects_registry as registry, store_bindings

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    workspace, tid = tmp_path / "plot", "moved"
    workspace.mkdir()
    registry.create_project(tmp_path, "garden")
    task = {"id": tid, "type": "task", "chat_id": 1, "workspace_root": str(workspace)}
    if admission == "folder":
        basis = registry.project_scope_admission(tmp_path, workspace_root=str(workspace))
        task.update(project_id=basis["project_id"], _project_admission=basis)
    elif admission == "none":
        task["_project_scope_none"] = True
    drive = headless.prepare_task_drive(tmp_path, tid, "empty") if split else tmp_path
    if split:
        task.update(drive_root=str(drive), budget_drive_root=str(tmp_path))
    scans, reads = [], []
    lookup, projects = store_bindings.result_project, registry.list_projects
    with store_bindings.one_read():
        assert not registry.project_id_for_task(tmp_path, tid, strict=True)
        from ouroboros import obligations, terminal_projection

        row = pipeline._store_task_result(SimpleNamespace(drive_root=drive, repo_dir=tmp_path),
            task, "Transplanted.", {"rounds": 1}, {"tool_calls": [], "reasoning_notes": []})
        assert row["root_phase_checkpoint"]["project_result"] is None
        if split:
            assert not obligations.members(drive, "project_letters")
            assert not obligations.members(tmp_path, "project_letters")
            headless.copy_child_task_result(tmp_path, task)
        # A different writer binds after the result was accepted, before publication.
        contextvars.Context().run(registry.bind_task_to_project, tmp_path, tid, "garden", origin={"absent": "system"})
        assert not registry.project_id_for_task(tmp_path, tid, strict=True)
        monkeypatch.setattr(registry, "list_projects", lambda *a, **k: scans.append(1) or projects(*a, **k))
        monkeypatch.setattr("ouroboros.project_admission.project_scope_admission",
                            lambda *a, **k: pytest.fail("looked up the worker's folder after a move"))
        monkeypatch.setattr(store_bindings, "result_project",
                            lambda tx, key: reads.append((pathlib.Path(tx.root), key, tx.conn.in_transaction)) or lookup(tx, key))
        _finish_project_phase(tmp_path, tid, artifact_status=headless.ARTIFACT_STATUS_READY_NO_CHANGES)
        terminal_projection.settle_terminal_projection(tmp_path, tid, task=task)
    row = pipeline.load_task_result(tmp_path, tid, strict=True)
    assert row["project_id"] == "garden" and not scans and reads == [(tmp_path, tid, True)]
    assert not obligations.members(tmp_path, "project_letters")


def test_raw_placement_read_error_leaves_a_writable_result_transaction(tmp_path, monkeypatch):
    from ouroboros import store_bindings

    def unreadable(txn, tid):
        txn.conn.execute("SELECT missing_column FROM task_bindings WHERE task_id=?", (tid,))

    from ouroboros import obligations, terminal_projection

    task = {"id": "strawberry", "type": "task", "project_id": "plot"}
    pipeline._store_task_result(SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path),
        task, "Picked.", {"rounds": 1}, {"tool_calls": [], "reasoning_notes": []})
    _finish_project_phase(tmp_path, task["id"])
    with monkeypatch.context() as broken:
        broken.setattr(store_bindings, "result_project", unreadable)
        assert terminal_projection.settle_terminal_projection(tmp_path, task["id"]) == "deferred"
    row = pipeline.load_task_result(tmp_path, task["id"], strict=True)
    assert row["result"] == "Picked." and row["project_id"] == "plot"
    assert row["root_phase_checkpoint"]["project_result"] is None
    assert obligations.members(tmp_path, "project_letters")[task["id"]]["admitted"] == "plot"
    assert row["canonical_terminal_projection_ready"] and not row.get("canonical_terminal_projection")


@pytest.mark.parametrize("restart,admitted,moved", [
    (False, "plot", False), (False, "", True), (True, "", True), (True, "", False),
])
def test_pending_placement_never_invites_a_project_to_ordinary_promotion(
        tmp_path, monkeypatch, restart, admitted, moved):
    from ouroboros import config, post_task_evolution as promotion, projects_registry as registry, store, store_bindings

    tid, stages, decisions = "late", [], []
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    if admitted:
        registry.create_project(tmp_path, admitted)
    if moved:
        registry.create_project(tmp_path, "garden")
        registry.bind_task_to_project(tmp_path, tid, "garden", origin={"absent": "system"})
    monkeypatch.setattr(pipeline, "in_worker_process", lambda: True)
    monkeypatch.setattr(config, "get_post_task_evolution_enabled", lambda: True)
    monkeypatch.setattr(config, "get_runtime_mode", lambda: "pro")
    monkeypatch.setattr(config, "get_post_task_evolution_cadence", lambda: "llm")
    monkeypatch.setattr(promotion, "_decide_promotion", lambda env, task, *args: decisions.append(task["id"]))
    monkeypatch.setattr("ouroboros.llm.LLMClient", lambda: object())
    monkeypatch.setattr(pipeline, "_record_task_facts", lambda *a: stages.append("facts"))
    monkeypatch.setattr(pipeline, "_run_memory_fallback_draft", lambda *a: stages.append("draft"))
    task = {"id": tid, "type": "task", "text": "Inspect", "chat_id": 1, "project_id": admitted}
    dispatch = pipeline._run_post_task_processing_async

    def busy(*args, **kwargs):
        raise store.StoreBusy("synthetic contention", reason="contention")

    with monkeypatch.context() as fault:
        fault.setattr(store_bindings, "_require_readable", busy)
        if restart:
            fault.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **kw: None)
        pipeline.emit_task_results(SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path), None, None, [], task,
            "Finished.", {"rounds": 1}, {"tool_calls": [], "reasoning_notes": []}, 0.0, tmp_path / "logs")
    row = pipeline.load_task_result(tmp_path, tid)
    assert row["project_id"] == admitted and row["root_phase_checkpoint"]["project_result"] is None
    if restart:
        # Run the existing pending_once recovery synchronously in this test's process.
        monkeypatch.setattr(pipeline, "_run_post_task_processing_async",
                            lambda *a, **kw: dispatch(*a, **{**kw, "blocking": True}))
    assert pipeline.recover_pending_root_post_task_synthesis(tmp_path) == int(restart)
    assert pipeline.recover_pending_root_post_task_synthesis(tmp_path) == 0
    assert stages == ["facts", "draft"] and decisions == ([] if moved or admitted else [tid])
    row = pipeline.load_task_result(tmp_path, tid)
    assert row["project_id"] == ("garden" if moved else admitted)
    assert row["root_phase_checkpoint"]["post_task_synthesis"] == "completed"


@pytest.mark.parametrize("split,moved,direct,interrupted", [
    (False, True, False, False), (True, False, False, False),
    (True, True, False, True), (False, True, True, False),
])
def test_owed_project_completion_survives_the_card_and_a_later_finish(
        tmp_path, monkeypatch, split, moved, direct, interrupted):
    from ouroboros import config, headless, obligations, projects_registry as registry, store, store_bindings
    from ouroboros.owner_continue import continuation_room
    from ouroboros.server_routing_context import _latest_project_task_result, _recent_root_results
    from ouroboros.tools import project_journal as journal
    from ouroboros import terminal_projection
    from supervisor import terminal_delivery
    from tests._bindings import save_bindings

    root, tid = tmp_path.resolve(), "late"
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(pipeline, "in_worker_process", lambda: True)
    destination = "garden" if moved else "plot"
    host = SimpleNamespace(DRIVE_ROOT=root)
    pointers = {"plot": "plot-old", "garden": "garden-old"}
    for pid, old in pointers.items():
        registry.create_project(root, pid)
        pipeline.write_task_result(root, old, "completed", result="Earlier", project_id=pid, ts="2020-01-01",
                                   canonical_terminal_projection={"summary_id": "task-terminal:" + old})
        registry.update_project(root, pid, last_task_result_id=old)
    drive = headless.prepare_task_drive(root, tid, "empty") if split else root
    task = {"id": tid, "chat_id": 1, "type": "task", "title": "Transplant", "project_id": "plot",
            "workspace_root": str(root / "bed"), "_is_direct_chat": direct,
            **({"drive_root": str(drive), "budget_drive_root": str(root)} if split else {})}
    pipeline.write_task_result(root, tid, "running", project_id="plot", **{
        key: task[key] for key in ("drive_root", "budget_drive_root") if split})
    if interrupted:
        from ouroboros.task_custody import copied_child_drive

        pipeline.write_task_result(drive, tid, "running", project_id="plot", result="Task is running.")
        live = headless.copy_child_task_result(root, task)
        assert live["status"] == "running" and copied_child_drive(live) == drive
    if moved:
        registry.bind_task_to_project(root, tid, destination, origin={"absent": "system"})

    def check_rooms():
        for pid, expected in pointers.items():
            assert registry.get_project(root, pid)["last_task_result_id"] == expected
            assert _latest_project_task_result(host, pid)["task_id"] == expected
            assert _recent_root_results(host, pid)[0][0]["task_id"] == expected

    sends, buffered, post, lookups = [], [], [], []
    _stubbed_stages(monkeypatch, post)
    bus = SimpleNamespace(put=sends.append)
    read = store_bindings.result_project

    def lookup(txn, key):
        lookups.append((pathlib.Path(txn.root), key))
        return read(txn, key)

    def busy(*args, **kwargs):
        raise store.StoreBusy("synthetic contention", reason="contention")

    with monkeypatch.context() as fault:
        fault.setattr(store_bindings, "_require_readable", busy)
        pipeline.emit_task_results(SimpleNamespace(drive_root=drive, repo_dir=root), None, None, buffered, task,
            "Transplanted.", {"rounds": 1}, {"tool_calls": [], "reasoning_notes": []}, 0.0, drive / "logs", event_queue=bus)
        if split:
            assert not obligations.members(drive, "project_letters") and not obligations.members(root, "project_letters")
            headless.copy_child_task_result(root, task)
        pipeline.write_task_result(root, tid, "completed", artifact_status=headless.ARTIFACT_STATUS_READY_NO_CHANGES)
        assert terminal_projection.settle_terminal_projection(root, tid, task=task) == "deferred"
        saved = pipeline.load_task_result(root, tid, strict=True)
        assert saved["result"] == "Transplanted." and saved["root_phase_checkpoint"]["post_task_synthesis"] == "completed"
        token = saved["canonical_terminal_projection_ready"]["token"]
        assert saved["project_id"] == "plot" and saved["root_phase_checkpoint"]["project_result"] is None
        assert not saved.get("canonical_terminal_projection")
        assert [e["type"] for e in sends] == ["send_message"]
        assert [e["type"] for e in buffered if e["type"] in ("task_done", "project_digest")] == ["task_done"]
        paid = list(post)
        for _ in range(3):
            assert pipeline.recover_pending_root_post_task_synthesis(root, event_queue=bus) == 0
            assert set(obligations.members(root, "project_letters")) == {tid}
        check_rooms()
        assert tid in [row["task_id"] for row in _recent_root_results(host)[0]]
        assert not any(journal.project_journal_path(pid).exists() for pid in pointers)

    chat = registry.get_project(root, destination)["chat_id"]
    keys = ([tid] if moved else []) + [f"neighbor-{n}" for n in range(1024)]
    save_bindings(root, {"bindings": {key: {"task_id": key, "project_id": destination, "project_chat_id": chat}
                                      for key in keys}})
    with store.open_store(root, write=True) as txn:
        txn.set_meta(store_bindings.EPOCH, "another-generation")
    assert continuation_room(root, tid, saved)["project_id"] == destination
    monkeypatch.setattr(store_bindings, "result_project", lookup)
    monkeypatch.setattr(store_bindings, "_current", lambda *_: pytest.fail("read every binding"))
    assert pipeline.recover_pending_root_post_task_synthesis(root, stop_requested=lambda: True) == 0
    assert tid in obligations.members(root, "project_letters") and not lookups
    terminal_delivery.register_delivery(root, sends[0]["delivery_id"], emitted=sends[0])
    if interrupted:
        append = journal.append_jsonl

        def cut_after_append(*args, **kwargs):
            assert append(*args, **kwargs)
            raise OSError("lost confirmation")

        with monkeypatch.context() as cut:
            cut.setattr(journal, "append_jsonl", cut_after_append)
            assert pipeline.recover_pending_root_post_task_synthesis(root, event_queue=bus) == 0
            assert "journal" in obligations.members(root, "project_letters")[tid]
        headless.copy_child_task_result(root, task)
        assert journal.append_journal_milestone(destination, "done", "Next", task_id="newer")
        pipeline.write_task_result(root, "newer", "running", project_id=destination, ts="2020-02-01")
        registry.update_project(root, destination, last_task_result_id="newer")
        assert pipeline.recover_pending_root_post_task_synthesis(root, event_queue=bus) == 0
        assert registry.get_project(root, destination)["last_task_result_id"] == "newer"
        pipeline.write_task_result(root, "newer", "completed", result="Next", project_id=destination,
            ts="2099-01-01", canonical_terminal_projection={"summary_id": "task-terminal:newer"})
    assert pipeline.recover_pending_root_post_task_synthesis(root, event_queue=bus) == 0
    if split:
        headless.copy_child_task_result(root, task)
    assert pipeline.recover_pending_root_post_task_synthesis(root, event_queue=bus) == 0
    assert not obligations.members(root, "project_letters") and lookups == [(root, tid)]
    row = pipeline.load_task_result(root, tid, strict=True)
    assert row["project_id"] == destination and row["root_phase_checkpoint"]["project_result"]["project_id"] == destination
    assert row["result"] == saved["result"] and row["canonical_terminal_projection"]["token"] == token
    assert post == paid and [e["type"] for e in sends] == ["send_message"]
    pointers[destination] = "newer" if interrupted else tid
    check_rooms()
    path = journal.project_journal_path(destination)
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    assert [r["kind"] for r in rows if r["task_id"] == tid] == ([] if direct else ["done", "note"])
    assert not journal.project_journal_path("plot" if moved else "garden").exists()
    print("After three failed passes and 1024 neighbors:", split, direct, row["project_id"], pointers, len(lookups))


def test_a_malformed_move_and_a_failed_import_never_prove_an_unbound_workspace(tmp_path, monkeypatch):
    from ouroboros import config, obligations, projects_registry as registry
    from ouroboros.project_facts import project_journal_path
    from tests._bindings import break_bindings, heal_bindings, save_bindings

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    registry.create_project(tmp_path, "plot")
    env = SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path)
    task = {"id": "prune", "type": "task", "chat_id": 1, "text": "Prune", "project_id": "plot",
            "workspace_root": str(tmp_path / "beds")}
    save_bindings(tmp_path, {"bindings": {"prune": None}})
    calls = []
    _stubbed_stages(monkeypatch, calls)
    monkeypatch.setattr(pipeline, "in_worker_process", lambda: True)
    pipeline.emit_task_results(env, None, None, [], task, "Pruned.", {"rounds": 1},
                               {"tool_calls": [], "reasoning_notes": []}, 0.0, tmp_path / "logs")
    from ouroboros import headless, terminal_projection
    saved = pipeline.write_task_result(tmp_path, "prune", "completed", artifact_status=headless.ARTIFACT_STATUS_READY_NO_CHANGES)
    assert saved["project_id"] == "plot" and terminal_projection.settle_terminal_projection(tmp_path, "prune") == "deferred"
    assert "prune" in obligations.members(tmp_path, "project_letters")
    save_bindings(tmp_path, {"bindings": {}})
    break_bindings(tmp_path)
    assert pipeline.recover_pending_root_post_task_synthesis(tmp_path) == 0
    assert not project_journal_path("plot").exists()
    assert not registry.get_project(tmp_path, "plot").get("last_task_result_id")
    heal_bindings(tmp_path)
    assert pipeline.recover_pending_root_post_task_synthesis(tmp_path) == 0
    assert not obligations.members(tmp_path, "project_letters")
    assert registry.get_project(tmp_path, "plot")["last_task_result_id"] == "prune"


def test_project_recovery_during_card_publication_keeps_one_receipt(tmp_path, monkeypatch):
    from ouroboros import config, obligations, project_dialogue, projects_registry as registry, terminal_projection

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    registry.create_project(tmp_path, "garden")
    registry.bind_task_to_project(tmp_path, "late", "garden", origin={"absent": "system"})
    pipeline._store_task_result(SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path),
        {"id": "late", "type": "task", "_is_direct_chat": True, "chat_id": 1},
        "Done.", {"rounds": 1}, {"tool_calls": [], "reasoning_notes": []})
    _finish_project_phase(tmp_path, "late")
    append = project_dialogue.append_canonical_task_summary
    calls = []

    def while_publishing(root, row):
        assert append(root, row)
        calls.append(row["terminal_projection_token"])
        assert terminal_projection.settle_terminal_projection(root, "late") == "deferred"
        return True

    monkeypatch.setattr(project_dialogue, "append_canonical_task_summary", while_publishing)
    terminal_projection.settle_terminal_projection(tmp_path, "late")
    terminal_projection.reconcile_terminal_projections(tmp_path)
    row = pipeline.load_task_result(tmp_path, "late", strict=True)
    assert calls == [row["canonical_terminal_projection"]["token"]]
    assert not obligations.members(tmp_path, "synthesis") and row["project_id"] == "garden"
    assert not obligations.members(tmp_path, "project_letters")
    assert registry.get_project(tmp_path, "garden")["last_task_result_id"] == "late"


def test_quiet_salvage_keeps_the_original_record_separate_from_its_notice(tmp_path, monkeypatch):
    from tests.test_schedule_report_door import ceiling, run_metadata

    tid = "reference-schedule"
    text = "The retained reference report.\nOne record remains to be checked."
    task = {"id": tid, "type": "task", "chat_id": 1, "text": "Check the references.", "metadata": run_metadata(tid),
            "task_contract": {"capability_ceiling": ceiling()}}
    pending, kept = [], []

    def preserve(root, task_id, original):
        kept.append((root, task_id, original))
        return "saved-report.txt"

    monkeypatch.setattr("ouroboros.observability.preserve_salvaged_output", preserve)
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *_a, **_k: None)
    pipeline.emit_task_results(
        SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path), None, None, pending, task, text,
        {"terminal_origin": "host_salvage", "execution_status": "failed", "reason_code": "tool_failure"},
        {"tool_calls": [], "reasoning_notes": []}, 0.0, tmp_path / "logs",
    )
    assert kept == [(tmp_path, tid, text)]
    result = pipeline.load_task_result(tmp_path, tid)
    assert result["result"] == text and result["terminal_salvage_path"] == "saved-report.txt"
    assert result["terminal_host_notice"] and text not in result["terminal_host_notice"]
    assert not any(text in str(event.get("text", "")) for event in pending)


def test_emit_task_results_queues_restart_after_final_events(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "_store_task_result", lambda *args, **kwargs: None)
    memory_calls = []
    monkeypatch.setattr(pipeline, "_run_memory_fallback_draft", lambda *args, **kwargs: memory_calls.append("draft"))
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *args, **kwargs: memory_calls.append("post_task"))

    pending_events = []
    ctx = SimpleNamespace(pending_restart_reason="apply timeout fix")
    env = SimpleNamespace(drive_root=tmp_path)
    drive_logs = tmp_path / "logs"
    drive_logs.mkdir(parents=True)

    pipeline.emit_task_results(
        env=env,
        memory=object(),
        llm=object(),
        pending_events=pending_events,
        task={"id": "task-1", "type": "task", "chat_id": 1, "text": "do it"},
        text="All done",
        usage={"rounds": 2, "cost": 0.2},
        llm_trace={"tool_calls": [], "reasoning_notes": []},
        start_time=0.0,
        drive_logs=drive_logs,
        ctx=ctx,
    )

    assert [evt["type"] for evt in pending_events] == [
        "send_message",
        "task_metrics",
        "task_done",
        "restart_request",
    ]
    assert pending_events[-1]["reason"] == "apply timeout fix"
    assert ctx.pending_restart_reason is None
    # Consolidations now run inside the single post-task worker; replacing that
    # worker in this ordering test intentionally replaces the whole phase.
    assert memory_calls == ["post_task"]

    pending_events.clear()
    evolution_ctx = SimpleNamespace(
        pending_restart_reason="apply reviewed evolution",
        pending_restart_is_evolution=True,
    )
    pipeline.emit_task_results(
        env=env,
        memory=object(),
        llm=object(),
        pending_events=pending_events,
        task={"id": "evo-1", "type": "evolution", "chat_id": 1, "text": "improve"},
        text="All done",
        usage={"rounds": 2, "cost": 0.2},
        llm_trace={"tool_calls": [], "reasoning_notes": []},
        start_time=0.0,
        drive_logs=drive_logs,
        ctx=evolution_ctx,
    )
    assert [evt["type"] for evt in pending_events] == ["send_message", "task_metrics", "task_done"]
    assert evolution_ctx.pending_restart_reason is None
    assert evolution_ctx.pending_restart_is_evolution is False

    pending_events.clear()
    memory_calls.clear()
    pipeline.emit_task_results(
        env=env,
        memory=object(),
        llm=object(),
        pending_events=pending_events,
        task={
            "id": "child-1", "type": "task", "chat_id": 1, "text": "inspect",
            "delegation_role": "subagent", "memory_mode": "shared",
            "parent_task_id": "parent-1", "root_task_id": "root-1", "role": "critic",
        },
        text="summary",
        usage={"rounds": 2, "cost": 0.2},
        llm_trace={"tool_calls": [], "reasoning_notes": []},
        start_time=0.0,
        drive_logs=drive_logs,
        ctx=SimpleNamespace(pending_restart_reason=""),
    )
    assert [evt["type"] for evt in pending_events] == ["send_message", "task_metrics", "task_done"]
    assert pending_events[0]["progress_meta"] == {
        "subagent_task_id": "child-1",
        "root_task_id": "root-1",
        "parent_task_id": "parent-1",
        "delegation_role": "subagent",
        "subagent_role": "critic",
        "write_surface": "",
        "task_group_id": "",
        "model_lane": "",
        "effective_model_lane": "",
        "model": "",
        "executor_route": "",
        "effort_level": "",
        "effort_requested": "",
        "effort_source": "",
        "coordinator_billing": "unknown",
        "coordinator_route": "unknown",
        "use_local_model": False,
    }
    assert memory_calls == []


def test_lineage_child_without_delegation_role_cannot_run_global_post_task(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "_store_task_result", lambda *args, **kwargs: None)
    memory_calls = []
    monkeypatch.setattr(pipeline, "_run_memory_fallback_draft", lambda *a, **k: memory_calls.append("draft"))
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: memory_calls.append("post_task"))
    drive_logs = tmp_path / "logs-child-lineage"
    drive_logs.mkdir()

    pipeline.emit_task_results(
        env=SimpleNamespace(drive_root=tmp_path),
        memory=object(),
        llm=object(),
        pending_events=[],
        task={
            "id": "child-2",
            "root_task_id": "root-1",
            "parent_task_id": "root-1",
            "type": "task",
            "chat_id": 1,
        },
        text="child result",
        usage={"rounds": 1, "cost": 0.0},
        llm_trace={"tool_calls": [], "reasoning_notes": []},
        start_time=0.0,
        drive_logs=drive_logs,
        ctx=SimpleNamespace(pending_restart_reason=""),
    )
    assert memory_calls == []


def test_split_drive_root_runs_one_canonical_post_task_synthesis(tmp_path, monkeypatch):
    child = tmp_path / "child"
    canonical = tmp_path / "canonical"
    child.mkdir()
    canonical.mkdir()
    (child / "logs").mkdir()
    (canonical / "logs").mkdir()
    monkeypatch.setattr(pipeline, "_store_task_result", lambda *args, **kwargs: None)
    calls = []

    def fake_post(env, task, *_args, **_kwargs):
        calls.append((pathlib.Path(env.drive_root), task.get("child_drive_root")))
        return {"backlog_candidates": []}

    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", fake_post)
    pipeline.emit_task_results(
        env=SimpleNamespace(repo_dir=tmp_path, drive_root=child),
        memory=object(),
        llm=object(),
        pending_events=[],
        task={
            "id": "root-split",
            "root_task_id": "root-split",
            "type": "task",
            "chat_id": 1,
            "budget_drive_root": str(canonical),
        },
        text="done",
        usage={"rounds": 2, "cost": 0.1},
        llm_trace={"tool_calls": [], "reasoning_notes": []},
        start_time=0.0,
        drive_logs=child / "logs",
        ctx=SimpleNamespace(pending_restart_reason=""),
    )
    assert calls == [(canonical, str(child))]


def test_task_result_and_task_done_mirror_authoritative_review_status(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *args, **kwargs: None)
    pending_events = []
    trace = {
        "tool_calls": [],
        "reasoning_notes": [],
        "review_decision": {"eligibility": "eligible", "trigger": "review_run"},
        "review_runs": [{
            "authority": "host_root",
            "aggregate_signal": "PASS",
            "actors": [{
                "signal": "PASS",
                "parsed": {"outcome_tier": "solved"},
            }],
        }],
    }
    drive_logs = tmp_path / "logs"
    drive_logs.mkdir()

    pipeline.emit_task_results(
        env=SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path),
        memory=object(),
        llm=object(),
        pending_events=pending_events,
        task={
            "id": "review-mirror",
            "root_task_id": "review-mirror",
            "type": "task",
            "chat_id": 1,
            "text": "verify",
        },
        text="done",
        usage={"rounds": 1, "cost": 0.0},
        llm_trace=trace,
        start_time=0.0,
        drive_logs=drive_logs,
        ctx=SimpleNamespace(pending_restart_reason=""),
    )

    stored = pipeline.load_task_result(tmp_path, "review-mirror")
    assert stored["review_status"] == stored["outcome_axes"]["review"]
    assert stored["review_status"]["status"] == "pass"
    done = next(row for row in pending_events if row["type"] == "task_done")
    assert done["review_status"] == stored["review_status"]
    assert done["root_task_id"] == "review-mirror"




def test_direct_typed_routing_delivers_nonempty_final_and_keeps_receipt_metadata(tmp_path, monkeypatch):
    """A typed receipt annotates the owner message; normalized final model prose
    remains one durable assistant reply for every routing action."""
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *args, **kwargs: None)
    drive_logs = tmp_path / "routing-logs"
    drive_logs.mkdir(parents=True)

    for action in (
        "route_to_project",
        "steer_task",
        "promote_chat_to_task",
        "routing_manual_target",
    ):
        pending_events = []
        pipeline.emit_task_results(
            env=SimpleNamespace(drive_root=tmp_path),
            memory=object(),
            llm=object(),
            pending_events=pending_events,
            task={
                "id": f"direct-{action}",
                "type": "task",
                "chat_id": 1,
                "text": "route this",
                "_is_direct_chat": True,
            },
            text=f"Receipt prose for {action}",
            usage={"rounds": 1, "cost": 0.01},
            llm_trace={"tool_calls": [{"tool": action}], "reasoning_notes": []},
            start_time=0.0,
            drive_logs=drive_logs,
            ctx=SimpleNamespace(
                pending_restart_reason="",
                _typed_routing_action_emitted=action,
            ),
        )
        sends = [evt for evt in pending_events if evt["type"] == "send_message"]
        assert len(sends) == 1
        assert sends[0]["text"] == f"Receipt prose for {action}"
        assert sends[0]["log_text"] == f"Receipt prose for {action}"
        done = next(evt for evt in pending_events if evt["type"] == "task_done")
        assert "ephemeral_decision" not in sends[0].get("progress_meta", {})
        stored = pipeline.load_task_result(tmp_path, f"direct-{action}")
        assert stored["status"] == "completed"
        assert stored["_is_direct_chat"] is True
        assert done["status"] == stored["status"]
        done = next(evt for evt in pending_events if evt["type"] == "task_done")
        assert pending_events.index(sends[0]) < pending_events.index(done)
        assert "ephemeral_decision" not in done
        assert "_ephemeral" not in done
        assert done["typed_routing_action"] == action


def test_emit_project_scoped_parent_drive_gets_only_global_backlog_channel(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "_store_task_result", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "load_task_result", lambda *args, **kwargs: {})

    parent = tmp_path / "parent"
    child = tmp_path / "child"
    parent.mkdir()
    child.mkdir()
    reflection = {"backlog_candidates": [{"summary": "workspace tool friction"}], "memory_actions": [{"kind": "note"}]}
    post_calls = []
    global_calls = []

    def fake_post(env, task, *_args, **kwargs):
        post_calls.append((pathlib.Path(env.drive_root), task.get("project_id")))
        callback = kwargs.get("on_reflection")
        if callback is not None:
            callback(reflection, object())
        return reflection

    def fake_global(env, task, entry, _llm):
        global_calls.append((pathlib.Path(env.drive_root), task.get("project_id"), entry))

    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", fake_post)
    monkeypatch.setattr(pipeline, "_run_global_backlog_promotion_only", fake_global)

    pending_events = []
    env = SimpleNamespace(repo_dir=tmp_path, drive_root=child, drive_path=lambda rel: child / rel)
    pipeline.emit_task_results(
        env=env,
        memory=object(),
        llm=object(),
        pending_events=pending_events,
        task={
            "id": "task-project",
            "type": "task",
            "chat_id": 1,
            "text": "fix workspace",
            "project_id": "proj-1",
            "budget_drive_root": str(parent),
        },
        text="Done",
        usage={"rounds": 2, "cost": 0.2},
        llm_trace={"tool_calls": [], "reasoning_notes": []},
        start_time=0.0,
        drive_logs=child / "logs",
        ctx=SimpleNamespace(pending_restart_reason=""),
    )

    assert post_calls == [(child, "proj-1")]
    assert global_calls == [(parent, "proj-1", reflection)]


def test_truncate_with_notice_uses_utils_ssot():
    """_truncate_with_notice in agent_task_pipeline is now truncate_review_artifact from utils.
    Verify it truncates long strings and adds a visible omission note (no silent clipping)."""
    from ouroboros.utils import truncate_review_artifact
    # The alias in agent_task_pipeline should be the same object
    assert pipeline._truncate_with_notice is truncate_review_artifact

    short = "hello"
    assert pipeline._truncate_with_notice(short, 100) == short

    long_text = "x" * 200
    result = pipeline._truncate_with_notice(long_text, 50)
    assert result.startswith("x" * 50)
    assert "50" in result  # omission note mentions limit
    assert len(result) > 50  # note appended, not just raw slice

    # Handles None gracefully
    assert pipeline._truncate_with_notice(None, 10) == ""


def test_emit_task_results_surfaces_receipt_absent_flag_in_event_stream(tmp_path, monkeypatch):
    # Regression: the receipt_absent objective-axis flag must reach
    # the task_eval (events.jsonl) and task_metrics (pending_events) monitoring streams — where the
    # day-1 kill-switch metric reads it — not only the stored task_result.json. Previously the flag
    # was applied inside _store_task_result, AFTER the events were already emitted from an un-flagged
    # outcome, so the event stream never saw it.
    captured = {}
    monkeypatch.setattr(pipeline, "_store_task_result", lambda *a, **k: captured.update(k))
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)

    pending_events = []
    env = SimpleNamespace(drive_root=tmp_path)
    drive_logs = tmp_path / "logs"
    drive_logs.mkdir(parents=True)

    # a written result nothing examined after it (no check, no result review) -> receipt_absent
    written = {"tool": "write_file", "status": "ok", "args": {"path": "report.md"}}
    pipeline.emit_task_results(
        env=env, memory=object(), llm=object(),
        pending_events=pending_events,
        task={"id": "flagme", "type": "task", "chat_id": 1, "text": "do it"},
        text="All done",
        usage={"rounds": 2, "cost": 0.2},
        llm_trace={"tool_calls": [written], "reasoning_notes": []},
        start_time=0.0,
        drive_logs=drive_logs,
        ctx=SimpleNamespace(pending_restart_reason=""),
    )

    # task_metrics event (pending_events) carries the flag
    metrics = next(e for e in pending_events if e["type"] == "task_metrics")
    assert metrics["outcome_axes"]["objective"].get("warning") == "receipt_absent"

    # task_eval event (events.jsonl) carries the flag
    events = [json.loads(line) for line in (drive_logs / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    task_eval = next(e for e in events if e.get("type") == "task_eval")
    assert task_eval["outcome_axes"]["objective"].get("warning") == "receipt_absent"

    # single source: the SAME flagged loop_outcome is threaded to _store_task_result (not re-derived)
    assert captured["loop_outcome"]["outcome_axes"]["objective"].get("warning") == "receipt_absent"


def test_declared_output_answered_in_prose_without_tools_finishes_done(tmp_path, monkeypatch):
    # A consultation that declared expected_output and answered in plain prose, with no tool
    # call and no FINAL ANSWER marker, once read "Done with warnings" (the retired M2 check).
    from ouroboros.outcomes import normalize_outcome_axes
    from ouroboros.project_dialogue import outcome_phase

    captured = {}
    monkeypatch.setattr(pipeline, "_store_task_result", lambda *a, **k: captured.update(k))
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)
    pending_events = []
    drive_logs = tmp_path / "logs"
    drive_logs.mkdir(parents=True)
    pipeline.emit_task_results(
        env=SimpleNamespace(drive_root=tmp_path), memory=object(), llm=object(),
        pending_events=pending_events,
        task={"id": "prose", "type": "task", "chat_id": 1, "text": "which option?",
              "expected_output": "a recommendation with its reasons"},
        text="Take option B: it keeps the history and costs nothing to undo.",
        usage={"rounds": 1, "cost": 0.01},
        llm_trace={"tool_calls": [], "reasoning_notes": []},
        start_time=0.0, drive_logs=drive_logs, ctx=SimpleNamespace(pending_restart_reason=""),
    )
    objective = captured["loop_outcome"]["outcome_axes"]["objective"]
    assert "warning" not in objective and "warnings" not in objective
    metrics = next(e for e in pending_events if e["type"] == "task_metrics")
    assert "warning" not in metrics["outcome_axes"]["objective"]
    axes = normalize_outcome_axes({"outcome_axes": captured["loop_outcome"]["outcome_axes"]})
    assert outcome_phase({"status": "completed", "reason_code": "final_message", "outcome_axes": axes}, {}) == "done"


def test_stopped_direct_turn_pays_no_post_task_synthesis(tmp_path, monkeypatch):
    """"Stop now" on a direct-chat turn: ZERO model calls after the stop, end to
    end through the real post-task lane. The loop's hard stop records the
    existing ``_skip_post_task_synthesis`` marker on the tool context;
    ``emit_task_results`` copies it onto the task before the root predicate
    runs, so the post-task worker is never dispatched and no open
    ``root_phase_checkpoint`` is seeded for the boot reconciler to re-pay. A
    positive control (the same turn, not stopped) proves the recording model
    would have seen the paid post-task chooser call (the scratchpad upkeep call that
    used to serve here is retired, #918). Neither turn buys a narrative:
    both keep free host facts even when Stop prevents the worker from starting."""
    import ouroboros.llm as llm_mod
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN
    from tests.test_delivery_forced_finalization import _forced_test_context

    calls = []

    class RecordingLLM:
        def __init__(self, *_a, **_k):
            pass

        def chat(self, messages=None, model=None, **kw):
            calls.append({"model": model, "has_tools": bool(kw.get("tools"))})
            return ({"role": "assistant", "content": "recorded"},
                    {"cost": 0.0, "prompt_tokens": 1, "completion_tokens": 1})

    monkeypatch.setattr(llm_mod, "LLMClient", RecordingLLM)

    class InlineThread:  # the non-blocking lane, run inline so any paid call is recorded
        def __init__(self, *, target, daemon):
            assert daemon is True
            self._target = target

        def start(self):
            self._target()

    monkeypatch.setattr(pipeline.threading, "Thread", InlineThread)
    # The durable outbox (stamp + owed registration, no model call) must still cover the
    # stop notice: the marker skips PAID work only (the codex M3 finding).
    stamped, owed = [], []
    _stamp, _owe = pipeline.stamp_root_final_phase, pipeline.register_final_answer_owed
    monkeypatch.setattr(pipeline, "stamp_root_final_phase",
                        lambda send_event, task, **kw: stamped.append((task["id"], kw.get("post_task_open"))) or _stamp(send_event, task, **kw))
    monkeypatch.setattr(pipeline, "register_final_answer_owed",
                        lambda task, send_event, **kw: owed.append(task["id"]) or _owe(task, send_event, **kw))
    root = tmp_path / "data"
    (root / "logs").mkdir(parents=True)
    (root / "memory").mkdir()
    (root / "repo").mkdir()
    env = SimpleNamespace(drive_root=root, repo_dir=root / "repo", drive_path=lambda rel: root / rel)
    # The owner-enabled chooser: the unstopped turn's paid post-step would fire.
    monkeypatch.setenv("OUROBOROS_POST_TASK_EVOLUTION", "true")
    llm_trace = {"reasoning_notes": [], "tool_calls": [
        {"tool": "list_files", "arguments": {}, "result": "ok", "is_error": False}]}

    def _turn(task_id, *, stopped):
        loop, registry, ctx, _trace = _forced_test_context(root, usage={"rounds": 20, "cost": 0.02})
        registry._ctx.task_id = task_id
        registry._ctx.task_metadata = {"budget_drive_root": str(root), "root_task_id": task_id}
        if stopped:
            text, usage, _t = loop._handle_forced_finalization(ctx, REASON_OWNER_STOPPED_DIRECT_TURN)
            assert usage["reason_code"] == REASON_OWNER_REQUESTED_FINALIZATION
        else:
            text, usage = "Listed the root.", dict(ctx.accumulated_usage)
        task = {"id": task_id, "type": "task", "chat_id": 1, "_is_direct_chat": True,
                "text": "List the repository root and keep listing it until the owner stops you."}
        events = []
        calls.clear()
        pipeline.emit_task_results(
            env, object(), object(), events, task, text, usage, dict(llm_trace), 0.0,
            root / "logs", ctx=registry._ctx, event_queue=None,
        )
        return task, events, list(calls)

    task, events, stopped_calls = _turn("stopped1", stopped=True)
    assert stopped_calls == [], stopped_calls
    assert task.get("_skip_post_task_synthesis") is True
    assert [e["type"] for e in events] == ["send_message", "task_metrics", "task_done"]
    stored = pipeline.load_task_result(root, "stopped1") or {}
    assert stored.get("status") == "failed", stored
    assert "root_phase_checkpoint" not in stored, stored  # nothing for the boot reconciler to re-pay
    assert ("stopped1", False) in stamped and "stopped1" in owed   # outbox insurance kept, synthesis closed
    # The closed-phase stamp names the turn's ACTUAL terminal word: the durable row is
    # "failed" (owner_requested_finalization), and the stamp is what the chat row persists
    # and replay reads as the card's phase — a blanket "completed" would flip it to Done.
    from supervisor.terminal_delivery import pending_deliveries

    assert events[0]["progress_meta"]["task_terminal_status"] == "failed", events[0]
    owed_rows = [row for row in pending_deliveries(root) if row.get("task_id") == "stopped1"]
    assert owed_rows and owed_rows[0]["progress_meta"]["task_terminal_status"] == "failed", owed_rows

    def _summary_kinds(task_id):
        chat_log = root / "logs" / "chat.jsonl"
        rows = dialogue_test.log_rows(chat_log)
        return [row.get("summary_kind") for row in rows if row.get("type") == "task_summary" and row.get("task_id") == task_id]

    stopped_kinds = _summary_kinds("stopped1")  # no paid post-task worker was dispatched
    assert stopped_kinds == ["host_task_facts"]  # free facts still reach pruned-result readers

    _task, _events, control_calls = _turn("control1", stopped=False)
    assert len(control_calls) >= 1, control_calls
    control_kinds = _summary_kinds("control1")
    assert control_kinds.count("host_task_facts") == 1 and "authored_root_summary" not in control_kinds


# --- "Stop now" while the paid synthesis is ALREADY in flight (audit point 4, G18) ---

_STAGES = ("memory_fallback_draft", "promotion")


def _stubbed_stages(monkeypatch, calls, *, on_first=None):
    """Record the free facts row and the two paid stages in order; ``on_first`` runs
    INSIDE stage 1 (the Stop lands after the synthesis has begun, past the entry snapshot)."""
    import ouroboros.llm as llm_mod
    import ouroboros.post_task_evolution as pte

    monkeypatch.setattr(llm_mod, "LLMClient", lambda *a, **k: object())

    def _stage(name, ret=None):
        def _f(*a, **k):
            calls.append(name)
            if name == "memory_fallback_draft" and on_first is not None:
                on_first()
            return ret
        return _f

    monkeypatch.setattr(pipeline, "_run_memory_fallback_draft", _stage("memory_fallback_draft"))
    monkeypatch.setattr(pipeline, "_record_task_facts", _stage("facts"))
    monkeypatch.setattr(pte, "maybe_promote", _stage("promotion"))


def _synthesis_root(tmp_path):
    root = tmp_path / "data"
    for rel in ("logs", "memory", "repo"):
        (root / rel).mkdir(parents=True)
    return root, SimpleNamespace(drive_root=root, repo_dir=root / "repo", drive_path=lambda rel: root / rel)


def _finalized_events(root, task_id):
    rows = [json.loads(line) for line in (root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    return [row for row in rows if row.get("type") == "task_cost_finalized" and row.get("task_id") == task_id]


@pytest.mark.parametrize("stop", ["intent", "live_marker"])
def test_stop_now_during_inflight_synthesis_skips_the_remaining_paid_stages(tmp_path, monkeypatch, stop):
    """The Stop lands AFTER stage 1 began (the loop has returned, the entry
    snapshot saw no marker): the durable immediate cancel intent every stop
    ingress mints — or the live task marker re-read — trips the per-stage gate,
    so stage 2 never runs, the checkpoint settles ``degraded`` and the typed
    ``post_task_stop_reason`` NAMES the skipped stages, riding the result row
    and the ``task_cost_finalized`` event alike. The in-flight key is gone."""
    from ouroboros.cancel_intents import STOP_POLICY_IMMEDIATE, request_cancel

    root, env = _synthesis_root(tmp_path)
    task_id = "inflight1"
    task = {"id": task_id, "type": "task", "chat_id": 1, "_is_direct_chat": True, "text": "keep listing"}
    pipeline._store_task_result(env, task, "Listed.", {"rounds": 20, "cost": 0.02}, {"tool_calls": [], "reasoning_notes": []})
    calls = []

    def _deliver_stop():
        if stop == "intent":
            request_cancel(root, task_id, source="http_single", allow_settled_target=True,
                           requested_stop_policy=STOP_POLICY_IMMEDIATE)
        else:
            task["_skip_post_task_synthesis"] = True   # the LIVE dict, not the entry snapshot

    _stubbed_stages(monkeypatch, calls, on_first=_deliver_stop)
    pipeline._run_post_task_processing_async(
        env, task, {"rounds": 20, "cost": 0.02}, {"tool_calls": [], "reasoning_notes": []}, root / "logs", blocking=True)

    assert calls == ["facts", "memory_fallback_draft"], calls
    checkpoint = (pipeline.load_task_result(root, task_id) or {}).get("root_phase_checkpoint") or {}
    assert checkpoint.get("post_task_synthesis") == "degraded", checkpoint
    assert checkpoint.get("post_task_stop_reason") == (
        "owner_stopped:skipped=promotion"), checkpoint
    finalized = _finalized_events(root, task_id)
    assert len(finalized) == 1 and finalized[0]["post_task_status"] == "degraded", finalized
    assert finalized[0]["post_task_stop_reason"] == checkpoint["post_task_stop_reason"], finalized
    assert (str(root.resolve()), task_id) not in pipeline._POST_TASK_SYNTHESIS_INFLIGHT


def test_no_stop_runs_every_paid_stage_and_finalizes_without_a_stop_reason(tmp_path, monkeypatch):
    """Positive control for the gate: an un-stopped synthesis records its free
    facts row, then runs both paid stages in order, and the checkpoint is
    byte-identical to before (``completed``, no ``post_task_stop_reason`` anywhere)."""
    root, env = _synthesis_root(tmp_path)
    task_id = "unstopped1"
    task = {"id": task_id, "type": "task", "chat_id": 1, "_is_direct_chat": True, "text": "keep listing"}
    pipeline._store_task_result(env, task, "Listed.", {"rounds": 20, "cost": 0.02}, {"tool_calls": [], "reasoning_notes": []})
    calls = []
    _stubbed_stages(monkeypatch, calls)
    pipeline._run_post_task_processing_async(
        env, task, {"rounds": 20, "cost": 0.02}, {"tool_calls": [], "reasoning_notes": []}, root / "logs", blocking=True)

    assert calls == ["facts", *_STAGES], calls
    checkpoint = (pipeline.load_task_result(root, task_id) or {}).get("root_phase_checkpoint") or {}
    assert checkpoint.get("post_task_synthesis") == "completed", checkpoint
    assert "post_task_stop_reason" not in checkpoint, checkpoint
    finalized = _finalized_events(root, task_id)
    assert len(finalized) == 1 and "post_task_stop_reason" not in finalized[0], finalized


def test_entry_marker_still_skips_every_paid_stage_and_seeds_no_checkpoint(tmp_path, monkeypatch):
    """The rc.14 path is unchanged: a Stop that landed inside the loop (marker
    on the task at entry) pays nothing and leaves no open checkpoint for the
    boot reconciler — the gate trips before stage 1 and the marker keeps the
    checkpoint writer's root predicate False. The free facts row still lands."""
    root, env = _synthesis_root(tmp_path)
    task_id = "marked1"
    task = {"id": task_id, "type": "task", "chat_id": 1, "_is_direct_chat": True,
            "text": "keep listing", "_skip_post_task_synthesis": True}
    pipeline._store_task_result(env, task, "Stopped.", {"rounds": 2, "cost": 0.01}, {"tool_calls": [], "reasoning_notes": []})
    calls = []
    _stubbed_stages(monkeypatch, calls)
    pipeline._run_post_task_processing_async(
        env, task, {"rounds": 2, "cost": 0.01}, {"tool_calls": [], "reasoning_notes": []}, root / "logs", blocking=True)

    assert calls == ["facts"], calls
    stored = pipeline.load_task_result(root, task_id) or {}
    assert "root_phase_checkpoint" not in stored, stored
    assert not (root / "logs" / "events.jsonl").exists() or _finalized_events(root, task_id) == []


@pytest.mark.parametrize("role", ["root", "subagent"])
def test_requested_file_result_completes_without_committing_the_worktree(tmp_path, role):
    """An edited file is a valid requested result; dirty Git state adds no failure.

    Retains the contributor's isolated tracked-diff fixture, while asserting the
    owner-approved contract instead of universal commit-or-fail finalization.
    """
    import subprocess

    repo = git_repository(tmp_path / "workspace", unborn=True)
    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout

    (repo / "answer.txt").write_text("old\n", encoding="utf-8")
    git("add", "answer.txt")
    git("-c", "user.email=t@example.com", "-c", "user.name=T", "commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    (repo / "answer.txt").write_text("42\n", encoding="utf-8")
    task = {"id": "file-result", "type": "task", "repo_dir": str(repo), "delegation_role": role,
            "text": "Write 42 to answer.txt and leave the edited file for me.",
            "expected_output": "The edited answer.txt file; no Git commit requested."}
    pipeline._store_task_result(
        env=SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path / "host_tree"), task=task,
        text="answer.txt contains 42.", usage={"rounds": 1, "cost": 0},
        llm_trace={"tool_calls": [{"tool": "write_file", "status": "ok",
                                   "args": {"path": "answer.txt", "content": "42\n"}}]},
    )
    stored = pipeline.load_task_result(tmp_path, "file-result")
    assert stored["status"] == "completed"
    assert stored["reason_code"] != "work_uncommitted"
    assert stored["result"] == "answer.txt contains 42."
    assert (repo / "answer.txt").read_text(encoding="utf-8") == "42\n"
    assert git("rev-parse", "HEAD") == base
    assert "+42" in git("diff", "--", "answer.txt")


@pytest.mark.parametrize("artifact_status", ["failed", "missing"])
def test_terminal_event_reports_failed_bundle_over_older_capture_status(tmp_path, monkeypatch, artifact_status):
    monkeypatch.setattr(pipeline, "_store_task_result", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "load_task_result", lambda *args, **kwargs: {
        "status": "completed", "artifact_status": "ready", "artifact_bundle": {"status": artifact_status},
    })
    pending = []
    logs = tmp_path / "logs"
    logs.mkdir()
    pipeline.emit_task_results(
        env=SimpleNamespace(drive_root=tmp_path), memory=object(), llm=object(), pending_events=pending,
        task={"id": "capture", "type": "task", "chat_id": 1, "text": "deliver"}, text="Finished work",
        usage={"rounds": 1, "cost": 0.2}, llm_trace={"tool_calls": [], "reasoning_notes": []},
        start_time=0.0, drive_logs=logs, ctx=SimpleNamespace(pending_restart_reason=""),
    )
    terminal = next(item for item in pending if item["type"] == "task_done")
    assert terminal["artifact_status"] == artifact_status
    assert terminal["status"] == "completed"


@pytest.mark.parametrize("open_run", [False, True])
def test_task_done_carries_the_custody_debt_list_the_row_holds(tmp_path, monkeypatch, open_run):
    """P5 S1: one debt rule on every surface, from one source.

    The owner-facing headline and Reason line name the custody debt only while the
    row's own ``delegated_runs_unreconciled`` list is non-empty, and the debt never
    replaces the task's reason (#1583). The durable row carries that list; the live
    ``task_done`` event copies the stored list whenever the row has one, and absent
    stays absent: a record with no list states nothing about the debt, on either
    surface. The final frame the owner reads first carries the open list beside its
    own cause too (``progress_meta``, the owed-outbox copy).
    """
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *args, **kwargs: None)
    from ouroboros.task_results import write_task_result

    drive_logs = tmp_path / "logs"
    drive_logs.mkdir()
    env = SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path)
    write_task_result(tmp_path, "custody-open", "running", delegated_runs_unreconciled=["run-a1"])
    if open_run:
        from ouroboros import delegate_custody as custody
        assert custody.emit(tmp_path, custody.STARTED, {"task_id": "custody-open", "run_id": "run-a1"})

    owed_events = []
    pipeline.emit_task_results(
        env=env, memory=object(), llm=object(), pending_events=owed_events,
        task={"id": "custody-open", "root_task_id": "custody-open", "type": "task",
              "chat_id": 1, "text": "delegate"},
        text="done", usage={"rounds": 1, "cost": 0.0},
        llm_trace={"tool_calls": [], "reasoning_notes": []},
        start_time=0.0, drive_logs=drive_logs, ctx=SimpleNamespace(pending_restart_reason=""),
    )
    owed = next(row for row in owed_events if row["type"] == "task_done")
    stored = pipeline.load_task_result(tmp_path, "custody-open")
    expected = ["run-a1"] if open_run else []  # the addressed current fact clears stale stored debt
    assert owed["delegated_runs_unreconciled"] == expected == stored["delegated_runs_unreconciled"]
    assert owed["reason_code"] == stored["reason_code"] == "final_message", "the debt never replaces the cause"
    assert "warning" not in (owed["outcome_axes"].get("objective") or {})
    from ouroboros.project_dialogue import completion_status_label

    assert completion_status_label({}, owed) == ("Done with warnings" if open_run else "Done")
    final = next(row for row in owed_events if row["type"] == "send_message")
    meta = final["progress_meta"]
    assert meta["reason_code"] == "final_message"
    assert meta.get("delegated_runs_unreconciled", []) == expected

    plain_events = []
    pipeline.emit_task_results(
        env=env, memory=object(), llm=object(), pending_events=plain_events,
        task={"id": "custody-none", "root_task_id": "custody-none", "type": "task",
              "chat_id": 1, "text": "no delegation"},
        text="done", usage={"rounds": 1, "cost": 0.0},
        llm_trace={"tool_calls": [], "reasoning_notes": []},
        start_time=0.0, drive_logs=drive_logs, ctx=SimpleNamespace(pending_restart_reason=""),
    )
    plain = next(row for row in plain_events if row["type"] == "task_done")
    assert "delegated_runs_unreconciled" not in plain
