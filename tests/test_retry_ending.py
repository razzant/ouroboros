"""A retry can finish before its own running record lands (#6936)."""
import json
from types import SimpleNamespace

import pytest

from ouroboros import agent, agent_task_pipeline as pipeline, headless, obligations, projects_registry as projects
from ouroboros.project_dialogue import build_owner_message_ref
from ouroboros.project_facts import project_journal_path
from ouroboros.task_reads import TaskReads
from ouroboros.task_results import initial_card, load_task_result, write_task_result
from ouroboros.task_status import execution_owner_record, load_effective_task_result
from ouroboros.terminal_time import task_attempt_witness, terminal_time_fact
from supervisor import conversation_lane, events, events_chat_delivery, queue, terminal_delivery, workers
from supervisor.task_admission import record_project_dispatch_possible
from supervisor.worker_assignment import _mirror_assigned_running_status
from tests._chat_delivery import host as _host
from tests._post_task_synthesis import _close, _move, _rows, _stubbed_stages, room as _letter_room
from tests._task_done_host import task_done_host

letter_room = _letter_room

delivery_host = _host
TID = "harvest"


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "in_worker_process", lambda: True)
    _stubbed_stages(monkeypatch, [])
    return tmp_path


def _retry(root, *, direct_start=None, attempt=2, split=False, mirror=False, helper=False):
    drive = root
    task = {"id": TID, "type": "task", "chat_id": 1, "root_task_id": TID}
    if direct_start is not None:
        task.update(_is_direct_chat=True, _project_scope_none=True, origin_message_text="Pick",
                    origin_message_ref=build_owner_message_ref(chat_id=1, client_message_id="opening",
                                                               ts="2023-11-14T22:13:20Z", text="Pick"))
        conversation_lane.stamp_conversation_seed(task, "opening", quiet=False, reply_expected=True, census={})
        if direct_start == 1:  # a parked turn returned to the conversation lane before the crash
            task.update(_attempt=1, _phase_generation="returned")
            assert record_project_dispatch_possible(task)
            obligations.drive_started(root, task)
            _mirror_assigned_running_status(task)
            assert task["_execution_owner"]["kind"] == "direct"
    else:
        room = projects.create_project(root, "plot")
        task.update(_attempt=1, project_id="plot", chat_id=room["chat_id"], delegation_role="root",
                    admitted_dispatch="possible", _phase_generation="first")
        if helper:
            task.update(delegation_role="subagent", parent_task_id="parent", root_task_id="parent")
        if split:
            drive = headless.prepare_task_drive(root, TID, "empty")
            task.update(drive_root=str(drive), budget_drive_root=str(root))
        write_task_result(root, TID, "scheduled", **initial_card(task))
        assert record_project_dispatch_possible(task)
    env = agent.Env(repo_dir=root, drive_root=drive, budget_drive_root=root)
    actor = SimpleNamespace(env=env, _task_started_ts=1700000000)
    assert agent.OuroborosAgent._persist_running_record(actor, task)
    first = dict(task)
    task.update(_attempt=attempt, _phase_generation="next")
    if attempt == 1:  # the first direct launch returns under its queue ordinal
        task["_owner_wait_resume"] = {"wait_id": "wait", "task_attempt": 1, "restart_transaction_id": "restart"}
        write_task_result(root, TID, "scheduled", owner_wait={"state": "waiting", **task["_owner_wait_resume"]})
    else:
        write_task_result(root, TID, "interrupted", result="Retrying.")
        task["_worker_crashes"] = 1
    lane_retry = direct_start is not None and attempt == 2
    if lane_retry:
        # readmit_after_crash rebinds the conversation carrier without advancing any Project mark.
        task["_execution_owner"] = {**first["_execution_owner"], "task_attempt": attempt}
    else:
        if attempt == 3:  # the second handoff never published a start either
            assert record_project_dispatch_possible({**task, "_attempt": 2})
        assert record_project_dispatch_possible(task)
        task["admitted_dispatch"] = "possible"
        obligations.drive_started(root, task)
    prior = load_task_result(root, TID, strict=True)
    assert prior["task_attempt"] == (1 if direct_start is None else direct_start) and prior["started_at"]
    assert prior.get("admitted_dispatch_attempt") == ((direct_start or None) if lane_retry else attempt)
    if not lane_retry:
        _mirror_assigned_running_status(task, defer=split and not mirror)
    assert task["_execution_owner"]["task_attempt"] == attempt
    return env, task, first, prior


def _lose_running(env, task, monkeypatch):
    # In a split run the executor's own drive succeeds before the canonical write fails.
    agent._persist_early_origin_stub(env.drive_root, task)
    missed = []

    def write(root, tid, status, **fields):
        if root == env.budget_drive_root and status == "running" and not missed:
            missed.append(tid)
            raise OSError("start unavailable")
        return write_task_result(root, tid, status, **fields)

    with monkeypatch.context() as fault:
        fault.setattr(agent, "write_task_result", write)
        actor = SimpleNamespace(env=env, _task_started_ts=1700000100)
        agent.OuroborosAgent._persist_running_record(actor, task)
    assert missed == [TID]


def _emit(env, task, answer=None):
    live, buffered = [], []
    answer = answer or ("Harvested.", {"rounds": 1, "terminal_origin": "model_final"}, {"tool_calls": []})
    pipeline.emit_task_results(env, None, None, buffered, task, *answer, 0.0, env.drive_path("logs"),
                               event_queue=SimpleNamespace(put=live.append))
    return answer[0], live, buffered


@pytest.mark.parametrize("direct_start,attempt,ending", [
    (None, 2, "refused"), (0, 2, "refused"), (None, 2, "completed"), (0, 2, "completed"),
    (0, 1, "refused"), (None, 2, "exception"), (1, 2, "completed"),
])
def test_retry_without_running_finishes_once(root, delivery_host, monkeypatch, direct_start, attempt, ending):
    env, task, _, prior = _retry(root, direct_start=direct_start, attempt=attempt)
    answer = None
    if ending == "refused":  # _handle_task_scoped: refusal precedes the running write
        task["_skip_post_task_synthesis"] = True
        answer = agent._authority_source_terminal({"detail": "Opening not available."})
    else:
        _lose_running(env, task, monkeypatch)
        if ending == "exception":
            answer = agent._task_exception_terminal(env, task, RuntimeError("loop failed"), root / "logs")
            early = load_task_result(root, TID, strict=True)
            assert early["status"] == "failed" and "completion_observations" not in early
            assert obligations.members(root, "project_letters")[TID]["attempt"] == task_attempt_witness(early)
    text, live, buffered = _emit(env, task, answer)
    row = load_task_result(root, TID, strict=True)
    status = "completed" if ending == "completed" else "failed"
    assert (row["status"], row["result"], row["task_attempt"]) == (status, text, attempt)
    assert row["execution_owner"] == task["_execution_owner"]
    assert row.get("admitted_dispatch_attempt") == prior.get("admitted_dispatch_attempt")
    if attempt == 2:
        assert row.get("started_at") != prior["started_at"]
    assert terminal_time_fact(row)["source"] == "executor_terminal"
    assert "completion_observations" in row
    if ending == "exception":
        assert (row["ts"], row["terminal_time"]) == (early["ts"], early["terminal_time"])
        assert row["reason_code"] == "task_exception"
    if ending == "refused":
        assert not row.get("root_phase_checkpoint") and not obligations.members(root, "project_letters")
    done, = [e for e in buffered if e["type"] == "task_done"]
    assert (done["task_id"], done["status"], done["execution_owner"]) == (TID, status, row["execution_owner"])
    # The worker sends live and drains a buffered copy. Only one answer reaches the chat.
    sent, = [e for e in live if e["type"] == "send_message"]
    copy, = [e for e in buffered if e["type"] == "send_message"]
    assert sent["delivery_id"] == copy["delivery_id"] and sent["task_attempt"] == copy["task_attempt"] == attempt
    assert terminal_delivery.terminal_answer_receipts(root, TID)["owed_delivery_ids"] == [sent["delivery_id"]]
    for event in (sent, copy):
        events_chat_delivery._handle_send_message(event, delivery_host.ctx)
    assert terminal_delivery.terminal_answer_receipts(root, TID)["state"] == "delivered"
    assert [f["content"] for f in delivery_host.frames
            if f["type"] == "chat" and f.get("delivery_id") == sent["delivery_id"]] == [sent["text"]]


def _protect(root, case):
    from ouroboros import cancel_intents
    from ouroboros.cancel_retry_lineage import discharged_retry_latch
    from tests._cancel_intents_shared import _write_root_retry_pair

    if case == "hold":
        return write_task_result(root, TID, "interrupted", _owner_hold={"reason": "owner"})
    if case == "discharged":
        _write_root_retry_pair(root, TID, "replacement", new_status="completed")
    row = write_task_result(root, TID, "cancel_requested")
    if case == "discharged":
        assert cancel_intents.migrate_legacy_cancel_latches(root) == []
        row = load_task_result(root, TID, strict=True)
        assert discharged_retry_latch(row)
    else:
        assert cancel_intents.cancel_pending(root, TID, strict=True)
    return row


@pytest.mark.parametrize("case", [
    "cancelled", "hold", "cancel_requested", "discharged", "pause", "metadata", "first", "second",
])
def test_retry_cannot_take_a_protected_or_reissued_ending(root, case, monkeypatch):
    env, task, first, _ = _retry(root)
    if case in ("first", "second"):
        assert record_project_dispatch_possible({**task, "_attempt": 3})
        if case == "first":
            task = first  # still matches the last recorded start
    elif case == "metadata":
        task.pop("_execution_owner")
        task.pop("_attempt")
        task["metadata"] = {"task_attempt": 2}
    elif case == "cancelled":
        write_task_result(root, TID, "cancelled", _cancel_observed=True, result="Stopped.")
    elif case == "pause":
        write_task_result(root, TID, "interrupted", budget_pause={
            "state": "paused", "task_attempt": 2, "pause_id": "park", "source_ref": {"path": "pause"}})
    else:
        protected = _protect(root, case)
        actor = SimpleNamespace(env=env, _task_started_ts=1700000100)
        assert not agent.OuroborosAgent._persist_running_record(actor, task)
        assert load_task_result(root, TID, strict=True) == protected
    before = load_task_result(root, TID, strict=True)
    _, live, buffered = _emit(env, task)
    assert load_task_result(root, TID, strict=True) == before
    assert not any(e["type"] == "send_message" for e in live + buffered)
    assert not terminal_delivery.pending_deliveries(root, strict=True) and not obligations.members(root, "project_letters")
    if case == "cancelled":
        assert [e["status"] for e in buffered if e["type"] == "task_done"] == ["cancelled"]
    elif case == "hold":  # worker_process stamps the attempt even when there is no terminal file to save
        done, = buffered
        assert (done["type"], done["status"]) == ("task_done", "interrupted")
        sent, pushed = [], []
        ctx = task_done_host(root, sent, pushed)
        ctx.WORKERS[3] = SimpleNamespace(busy_task_id=TID)
        ctx.RUNNING[TID] = {"task": task, "worker_id": 3, "attempt": 2}
        monkeypatch.setattr(events, "_checkpoint_coop_roots_on_root_done", lambda *_: None)
        assert headless.prepare_terminal_task_files(root, task)["terminal_source_present"] is False
        events._handle_task_done({**done, "worker_id": 3, "_files_prepared_attempt": 2}, ctx)
        assert TID not in ctx.RUNNING and ctx.WORKERS[3].busy_task_id is None
        assert not sent and [e["status"] for e in pushed if e["type"] == "task_done"] == ["interrupted"]
        assert load_task_result(root, TID, strict=True) == before and not project_journal_path("plot").exists()
    elif case == "pause":
        assert [e["type"] for e in buffered] == ["budget_pause"]
    else:
        assert not buffered


@pytest.mark.parametrize("case", ["hold", "cancel_requested", "discharged"])
def test_assigned_split_retry_cannot_copy_over_a_control(root, case, monkeypatch):
    env, task, _, _ = _retry(root, split=True, mirror=True, helper=case == "hold")
    _lose_running(env, task, monkeypatch)
    before = _protect(root, case)
    assert before["task_attempt"] == 2
    owed = obligations.members(root, "project_letters")
    _, live, buffered = _emit(env, task)
    assert not live and [(e["type"], e["status"]) for e in buffered] == (
        [("task_done", "interrupted")] if case == "hold" else [])
    assert load_task_result(env.drive_root, TID, strict=True)["status"] == "running"
    write_task_result(env.drive_root, TID, "completed", result="Other answer", _terminal_observed=True,
                      task_attempt=2, execution_owner=task["_execution_owner"])
    effective = load_effective_task_result(root, TID, materialize_artifacts=False)
    assert effective.get("result") != "Other answer"
    assert headless.copy_child_task_result(root, task) == before
    assert load_task_result(root, TID, strict=True) == before
    assert obligations.members(root, "project_letters") == owed


@pytest.mark.parametrize("attempt,issued", [(1, 3), (2, 3), (3, 2)])
def test_split_copy_cannot_choose_its_own_attempt(root, attempt, issued):
    # One matches the lagging start, two was overtaken, three was never issued.
    env, task, _, prior = _retry(root, split=True, attempt=issued)
    owed = obligations.members(root, "project_letters")
    owner = execution_owner_record(root, {**task, "_attempt": attempt}, "pooled")
    write_task_result(env.drive_root, TID, "completed", result="Other answer", _terminal_observed=True,
                      task_attempt=attempt, execution_owner=owner,
                      root_phase_checkpoint={"post_task_synthesis": "pending_once", "project_result": None})
    effective = load_effective_task_result(root, TID, materialize_artifacts=False)
    assert TaskReads(root).effective(TID)["status"] != "completed"
    headless.copy_child_task_result(root, task)
    stored = load_task_result(root, TID, strict=True)
    assert (stored["status"], stored["result"]) == (prior["status"], prior["result"])
    assert stored["admitted_dispatch_attempt"] == issued and not terminal_time_fact(stored)["occurred_at"]
    assert obligations.members(root, "project_letters") == owed
    assert effective["status"] != "completed" and effective.get("result") != "Other answer"


def test_reissue_during_copy_cannot_stamp_a_file_failure_on_the_next_attempt(root, monkeypatch):
    env, task, _, _ = _retry(root, split=True, mirror=True)
    write_task_result(env.drive_root, TID, "completed", result="Late", task_attempt=2,
                      execution_owner=task["_execution_owner"], _terminal_observed=True)
    copy = headless.copy_child_task_result
    reissued = []

    def race(parent, dispatched):
        assert record_project_dispatch_possible({**task, "_attempt": 3})
        reissued.append(load_task_result(root, TID, strict=True))
        return copy(parent, dispatched)

    monkeypatch.setattr(headless, "copy_child_task_result", race)
    report = headless.prepare_terminal_task_files(root, task)
    assert report["terminal_source_present"] and report["error"]
    assert reissued == [load_task_result(root, TID, strict=True)]


@pytest.mark.parametrize("mirror,copy", [(False, "live"), (True, "live"), (False, "boot"), (False, "published")],
                         ids=["False", "True", "boot", "boot-with-capture"])
def test_split_finish_follows_the_dispatch_and_current_project(root, monkeypatch, mirror, copy):
    from ouroboros.startup_task_files import recover_terminal_task_files
    from ouroboros.terminal_projection import settle_terminal_projection

    env, task, _, prior = _retry(root, split=True, mirror=mirror)
    if mirror:  # the assignment advanced without a measured start of its own
        assert load_task_result(root, TID, strict=True)["task_attempt"] == 2
    projects.create_project(root, "garden")
    projects.bind_task_to_project(root, TID, "garden", origin={"absent": "system"})
    _lose_running(env, task, monkeypatch)
    child = load_task_result(env.drive_root, TID, strict=True)
    assert child["task_attempt"] == 2 and child["started_at"] != prior["started_at"]
    text, _, buffered = _emit(env, task)
    assert [e["status"] for e in buffered if e["type"] == "task_done"] == ["completed"]
    if copy == "live":
        prepared = headless.prepare_terminal_task_files(root, task)
        assert not prepared["error"], prepared
    else:
        assert load_task_result(root, TID, strict=True)["task_attempt"] == 1
        if copy == "published":
            from tests._workspace_git import publish_capture

            folder = root / "work"
            folder.mkdir()
            original, _ = publish_capture(env.drive_root, {
                "id": TID, "workspace_root": str(folder), "workspace_mode": "external_workspace"})
            monkeypatch.setattr(headless, "_directory_direct_artifacts", lambda *a, **kw: pytest.fail("recaptured"))
        report = recover_terminal_task_files(root, set())
        assert report["recovered"] == [TID] and not report["unresolved"], report
        assert TID not in obligations.members(root, "pending_drives")
    row = load_task_result(root, TID, strict=True)
    assert (row["status"], row["result"], row["task_attempt"]) == ("completed", text, 2)
    assert row["execution_owner"] == task["_execution_owner"] and row.get("started_at") != prior["started_at"]
    assert terminal_time_fact(row)["source"] == "unknown"
    if copy == "published":
        manifest = headless.current_workspace_manifest(root, TID, row)
        assert manifest.read_bytes() == (original / "workspace_patch.json").read_bytes()
    # The late phase can also wait for the confirmed copy. Run that recovery synchronously.
    if row["root_phase_checkpoint"]["post_task_synthesis"] == "pending_once":
        dispatch = pipeline._run_post_task_processing_async
        monkeypatch.setattr(pipeline, "_run_post_task_processing_async",
                            lambda *a, **kw: dispatch(*a, **{**kw, "blocking": True}))
        pipeline.recover_pending_root_post_task_synthesis(root)
    settle_terminal_projection(root, TID, task=task if copy == "live" else None)
    assert not obligations.members(root, "project_letters") and not project_journal_path("plot").exists()
    notes = [json.loads(line) for line in project_journal_path("garden").read_bytes().splitlines()]
    expected = [(TID, "done")]
    if copy == "published":  # The capture also binds a workspace outside the registered folder.
        expected.append((TID, "note"))
        assert notes[1]["type"] == "work_location" and notes[1]["path"] == str(folder)
    assert [(note["task_id"], note["kind"]) for note in notes] == expected
    assert projects.get_project(root, "garden")["last_task_result_id"] == TID


@pytest.mark.parametrize("lane", ["worker", "miss", "settled", "cascade", "ordinary"])
def test_stop_before_split_copyback_retires_only_the_unstarted_phase(root, monkeypatch, lane):
    from ouroboros import cancel_intents, post_task_checkpoint, terminal_projection
    from supervisor import task_lifecycle
    from supervisor.event_observation import ObservedEventQueue
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._cancel_intents_shared import stub_worker_retirement

    q, _, pool = _install_queue(root, monkeypatch)
    stub_worker_retirement(q, pool, monkeypatch)
    bus = ObservedEventQueue()
    monkeypatch.setattr(pool, "get_event_q", lambda **kw: bus)
    monkeypatch.setattr(q, "persist_queue_snapshot", lambda **kw: None)
    monkeypatch.setattr(q, "_emit_cancel_task_done", lambda *a, **kw: None)
    monkeypatch.setattr(task_lifecycle, "_audit_delegated_runs_on_kill", lambda *a, **kw: {})
    monkeypatch.setattr(terminal_delivery, "deliver_cascade_summary", lambda *a, **kw: True)
    calls = []
    _stubbed_stages(monkeypatch, calls)
    env, task, _, _ = _retry(root, split=True)
    _lose_running(env, task, monkeypatch)
    text, live, _ = _emit(env, task)
    assert not calls and load_task_result(root, TID, strict=True)["task_attempt"] == 1
    assert load_task_result(env.drive_root, TID)["root_phase_checkpoint"]["post_task_synthesis"] == "pending_once"
    sent, = [e for e in live if e["type"] == "send_message"]
    delivery_id = sent["delivery_id"]
    if lane != "ordinary":
        cascade = lane == "cascade"
        cancel_intents.request_cancel(root, TID, source="http_cascade" if cascade else "http_single",
                                      scope="cascade" if cascade else "single", requested_stop_policy="immediate")
    if lane == "worker":
        # The actor exited just before join. No PID, signal or replacement process.
        proc = SimpleNamespace(pid=None, is_alive=lambda: False, join=lambda **kw: None)
        pool.WORKERS[0] = SimpleNamespace(wid=0, proc=proc, busy_task_id=TID, reaping=False)
        q.RUNNING[TID] = {"task": task, "worker_id": 0, "attempt": 2}
    elif lane in ("settled", "ordinary"):
        assert not headless.prepare_terminal_task_files(root, task)["error"]
    if lane != "ordinary":
        assert q.drive_cancel_intent_scope(TID, deliver=False) == (
            q.CANCEL_CANCELLED if cascade else q.CANCEL_ALREADY_SETTLED)
        assert not cancel_intents.active_intent(root, TID, strict=True)
    stored = load_task_result(root, TID, strict=True)
    assert (stored["task_attempt"], stored["status"], stored["result"]) == (2, "completed", text)
    checkpoint = stored["root_phase_checkpoint"]
    assert checkpoint["project_result"] is None and stored["project_id"] == "plot"
    assert obligations.members(root, "project_letters")[TID]["attempt"] == task_attempt_witness(stored)
    assert terminal_delivery.terminal_answer_receipts(root, TID)["owed_delivery_ids"] == [delivery_id]
    if lane != "ordinary":
        assert checkpoint["post_task_synthesis"] == "degraded"
        assert checkpoint["post_task_stop_reason"] == "owner_stopped:skipped=memory_fallback_draft,promotion"
        assert not post_task_checkpoint.post_task_synthesis_in_flight(root, TID)
    dispatch = pipeline._run_post_task_processing_async
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async",
                        lambda *a, **kw: dispatch(*a, **{**kw, "blocking": True}))
    assert pipeline.recover_pending_root_post_task_synthesis(root) == int(lane == "ordinary")
    assert pipeline.recover_pending_root_post_task_synthesis(root) == 0
    assert calls == (["facts", "memory_fallback_draft", "promotion"] if lane == "ordinary" else [])
    assert terminal_delivery.register_delivery(root, delivery_id, emitted={**sent, "resolved_chat_id": task["chat_id"]},
                                               strict=True)
    terminal_projection.reconcile_terminal_projections(root)
    assert [r["task_id"] for r in _rows("plot")] == [TID]
    assert projects.get_project(root, "plot")["last_task_result_id"] == TID
    assert not obligations.members(root, "project_letters")


def test_stop_on_miss_keeps_the_split_retry_without_its_queue_task(root, monkeypatch):
    from ouroboros import cancel_intents
    from supervisor import cancel_publication

    env, task, _, _ = _retry(root, split=True, helper=True)
    _lose_running(env, task, monkeypatch)
    text, _, _ = _emit(env, task)
    assert load_task_result(root, TID, strict=True)["task_attempt"] == 1
    cancel_intents.request_cancel(root, TID, reason="owner", allow_settled_target=True)
    claim = cancel_intents.claim_intent(root, TID, owner="watchdog")
    outcome = cancel_publication._finalize_cancel_intent_on_miss(
        task_done_host(root, [], []), TID, intent=claim, deliver=False)
    assert outcome == cancel_publication.CANCEL_ALREADY_SETTLED
    row = load_task_result(root, TID, strict=True)
    assert (row["status"], row["result"], row["task_attempt"]) == ("completed", text, 2)
    assert not cancel_intents.active_intent(root, TID, strict=True)


@pytest.mark.parametrize("case", ["admission_only", "missing_echo", "displaced_at_commit"])
def test_startup_cannot_infer_a_split_launch_from_the_replica(root, monkeypatch, case):
    from ouroboros.startup_task_files import recover_terminal_task_files

    env, task, _, _ = _retry(root, split=True)
    _lose_running(env, task, monkeypatch)
    _emit(env, task)
    before = load_task_result(root, TID, strict=True)
    assert before["task_attempt"] == 1 and before["admitted_dispatch_attempt"] == 2
    if case == "admission_only":
        obligations.remove(root, "pending_drives", TID)
    elif case == "missing_echo":
        write_task_result(env.drive_root, TID, "completed", execution_handoff=None)
    else:
        def replace_before_write(*args, **kwargs):
            # Even the same id, drive, attempt and execution owner can belong to a new Resume.
            obligations.drive_started(root, {**task, "_phase_generation": "replacement"})
            return write_task_result(*args, **kwargs)

        monkeypatch.setattr(headless, "write_task_result", replace_before_write)
    report = recover_terminal_task_files(root, set())
    assert not report["recovered"] and report["unresolved"] == [TID], report
    assert load_task_result(root, TID, strict=True) == before
    if case == "displaced_at_commit":
        assert obligations.members(root, "pending_drives")[TID]["handoff"] == "replacement"


@pytest.mark.parametrize("case", ["boot_commit_race", "live_commit_race", "stop_displaced", "matching", "legacy_unstamped"])
def test_matching_split_attempt_checks_handoff_at_copyback_and_stop(root, monkeypatch, case):
    from ouroboros.startup_task_files import recover_terminal_task_files
    from supervisor import cancel_publication
    from supervisor.ended_work_helpers import _ended_by_itself

    env, task, _, _ = _retry(root, split=True, mirror=True)
    _lose_running(env, task, monkeypatch)
    text, _, _ = _emit(env, task)
    before, stamp = load_task_result(root, TID, strict=True, signed=True)
    assert before["task_attempt"] == 2 and "execution_handoff" not in before
    if case in ("boot_commit_race", "live_commit_race"):
        replaced = []
        monkeypatch.setattr(headless, "write_task_result", lambda *a, **kw: (
            (replaced.append(True), obligations.drive_started(root, {**task, "_phase_generation": "replacement"}))
            if not replaced else None, write_task_result(*a, **kw))[1])
        if case == "boot_commit_race":
            report = recover_terminal_task_files(root, set())
            assert not report["recovered"] and report["unresolved"] == [TID], report
        else:
            prepared = headless.prepare_terminal_task_files(root, task)
            assert prepared["terminal_source_present"] is True and prepared["error"]
        assert load_task_result(root, TID, strict=True) == before
        assert obligations.members(root, "pending_drives")[TID]["handoff"] == "replacement"
        return
    if case == "stop_displaced":
        replacement = {**task, "_phase_generation": "replacement"}
        obligations.drive_started(root, replacement)
        for materialize in (False, True):
            effective = load_effective_task_result(root, TID, materialize_artifacts=materialize)
            assert (effective["status"], effective["result"], effective.get("execution_handoff")) == (
                "running", before["result"], None)
            assert not terminal_time_fact(effective)["occurred_at"]
        for prefetched in (False, True):
            reads = TaskReads(root)
            if prefetched:
                reads.prefetch([TID])
            shown = reads.effective(TID)
            assert (shown["status"], shown.get("execution_handoff")) == ("running", None)
            pin = reads.answer_pin(TID, 2)
            assert pin[:2] == (str(root), TID) and reads.answer_words_at(pin) == before["result"]
        q = SimpleNamespace(_emit_cancel_task_done=lambda *_a, **_kw: pytest.fail("adopted displaced"),
                            persist_queue_snapshot=lambda **_kw: None)
        assert headless.adopt_child_drive(root, env.drive_root, TID, strict_source=True) == before
        assert cancel_publication._copy_back_on_miss(queue, TID, before, {}, stamp) == before
        for candidate in (task, replacement):
            assert headless.copy_child_task_result(root, candidate) == before
            assert headless.prepare_terminal_task_files(root, candidate)["terminal_source_present"] is False
            assert _ended_by_itself(q, root, candidate, TID, {}, lambda _s: True) == ""
        assert load_task_result(root, TID, strict=True) == before
        return
    if case == "legacy_unstamped":
        write_task_result(env.drive_root, TID, "completed", execution_handoff=None)
        obligations.remove(root, "pending_drives", TID)
        assert load_effective_task_result(root, TID, materialize_artifacts=False)["result"] == text
        assert TaskReads(root).effective(TID)["status"] == "completed"
        assert not headless.prepare_terminal_task_files(root, task)["error"]
    else:
        assert load_effective_task_result(root, TID, materialize_artifacts=False)["result"] == text
        assert TaskReads(root).effective(TID)["status"] == "completed"
        assert recover_terminal_task_files(root, set())["recovered"] == [TID]
    row = load_task_result(root, TID, strict=True)
    assert (row["status"], row["result"], row["task_attempt"], row.get("execution_handoff")) == (
        "completed", text, 2, None if case == "legacy_unstamped" else "next")


@pytest.mark.parametrize("case", ["matching", "displaced", "legacy_unstamped", "foreign_attempt", "settled_canonical"])
def test_effective_reads_and_capture_check_split_handoff_once(root, monkeypatch, case):
    from ouroboros import store
    from tests._workspace_git import publish_capture

    env, task, _, _ = _retry(root, split=True, mirror=True)
    folder = root / "work"
    folder.mkdir()
    workspace = {"workspace_root": str(folder), "workspace_mode": "external_workspace"}
    write_task_result(root, TID, "running", **workspace, artifact_status="pending")
    _lose_running(env, task, monkeypatch)
    text, _, _ = _emit(env, task)
    publish_capture(env.drive_root, {"id": TID, **workspace})
    before = load_task_result(root, TID, strict=True)
    if case == "displaced":
        obligations.drive_started(root, {**task, "_phase_generation": "replacement"})
    elif case == "legacy_unstamped":
        obligations.drive_started(root, {**task, "_phase_generation": "replacement"})
        write_task_result(env.drive_root, TID, "completed", execution_handoff=None)
    elif case == "foreign_attempt":
        assert record_project_dispatch_possible({**task, "_attempt": 3})
    elif case == "settled_canonical":
        write_task_result(root, TID, "cancelled", _cancel_observed=True, result="Stopped.", artifact_status="missing")

    pending_reads = []
    real_get_row = store.Txn.get_row

    def counted_get_row(txn, set_name, identity):
        if set_name == "pending_drives":
            pending_reads.append(identity)
        return real_get_row(txn, set_name, identity)

    monkeypatch.setattr(store.Txn, "get_row", counted_get_row)
    expected_reads = 1 if case in ("matching", "displaced") else 0

    cheap = load_effective_task_result(root, TID, materialize_artifacts=False)
    assert len(pending_reads) == expected_reads
    pending_reads.clear()
    full = load_effective_task_result(root, TID, materialize_artifacts=True)
    assert len(pending_reads) == expected_reads

    pending_reads.clear()
    reads = TaskReads(root)
    reads.prefetch([TID])
    shown = reads.effective(TID)
    assert shown == reads.effective(TID) and reads.effective_read_complete and len(pending_reads) == expected_reads
    pending_reads.clear()
    unbatched = TaskReads(root)
    assert unbatched.effective(TID) == shown == unbatched.effective(TID) and len(pending_reads) == expected_reads
    assert unbatched.effective_read_complete

    if case in ("matching", "legacy_unstamped"):
        assert (cheap["status"], cheap["result"], cheap["artifact_status"]) == ("completed", text, "ready")
        assert (full["status"], full["result"]) == ("completed", text)
        assert full["workspace_capture"]["manifest"] == "workspace_patch.json"
        assert full["workspace_capture"]["status"] == "ready"
        assert (shown["status"], shown["artifact_status"]) == ("completed", "ready")
        assert reads.answer_words_at(reads.answer_pin(TID, 2)) == text
    elif case in ("displaced", "foreign_attempt"):
        assert (cheap["status"], cheap["result"], cheap["artifact_status"]) == ("running", before["result"], "pending")
        assert "execution_handoff" not in cheap and not terminal_time_fact(cheap)["occurred_at"]
        assert (full["status"], full["result"]) == ("running", before["result"])
        assert full["workspace_capture"]["manifest"] == "" and full["workspace_capture"]["status"] == "pending"
        assert (shown["status"], shown["artifact_status"]) == ("running", "pending")
        assert "execution_handoff" not in shown
        pin = reads.answer_pin(TID, 2)
        assert pin[:2] == (str(root), TID) and reads.answer_words_at(pin) == before["result"]
    else:
        assert cheap["status"] == full["status"] == shown["status"] == "cancelled"


@pytest.mark.parametrize("case", ["missed", "busy", "busy_same", "running", "displaced", "unstamped", "race"])
def test_orphan_inference_waits_for_the_split_ending(root, monkeypatch, case):
    from contextlib import contextmanager
    from ouroboros import store
    from ouroboros.startup_task_files import recover_terminal_task_files
    from ouroboros.task_status import reconcile_orphaned_running_tasks
    from ouroboros.utils import append_jsonl, utc_now_iso
    from tests._shared import write_queue_document

    env, task, _, _ = _retry(root, split=True, mirror=case == "busy_same")
    _lose_running(env, task, monkeypatch)
    if case != "running":
        text, _, _ = _emit(env, task)
    if case in ("displaced", "race"):
        obligations.drive_started(root, {**task, "_phase_generation": "replacement"})
    if case == "unstamped":
        write_task_result(env.drive_root, TID, "completed", execution_handoff=None)
    status = "running" if case == "busy_same" else "interrupted"
    write_task_result(root, TID, status, ts="2020-01-01T00:00:00Z")
    before = load_task_result(root, TID, strict=True, signed=True)
    append_jsonl(root / "logs/events.jsonl", {"type": "worker_boot", "ts": utc_now_iso()})
    write_queue_document(root / "state/queue_snapshot.json", {"ts": utc_now_iso(), "running": [], "pending": []})
    busy = case in ("busy", "busy_same")
    lost = case in ("running", "displaced", "unstamped", "race")
    expected = "failed" if lost else status
    queries, get_row = [], store.Txn.get_row

    def pending(txn, name, key):
        if name == "pending_drives":
            queries.append(key)
            if busy:
                raise OSError("handoff unreadable")
        return get_row(txn, name, key)

    @contextmanager
    def guard(key):
        assert key == TID
        if case == "race":
            obligations.drive_started(root, task)  # only the receipt changes
        yield True

    with monkeypatch.context() as fault:
        fault.setattr(store.Txn, "get_row", pending)
        reads = TaskReads(root)
        reads.prefetch([TID])
        assert reads.effective(TID)["status"] == reads.effective(TID)["status"] == expected
        assert reads.effective_read_complete == (not busy)
        assert queries == ([] if case in ("running", "unstamped") else [TID])
        for full in (False, True):
            shown = load_effective_task_result(root, TID, materialize_artifacts=full)
            assert shown["status"] == expected and shown["task_attempt"] == before[0]["task_attempt"]
            assert (shown.get("reason_code") == "interrupted_retry_lost") == lost
        healed = reconcile_orphaned_running_tasks(root, write_guard=guard, boot=False)
    if lost and case != "race":
        assert healed == 1 and load_task_result(root, TID)["reason_code"] == "interrupted_retry_lost"
        return
    assert healed == 0 and load_task_result(root, TID, strict=True, signed=True) == before
    assert recover_terminal_task_files(root, set())["recovered"] == [TID]
    row = load_task_result(root, TID, strict=True)
    assert (row["status"], row["task_attempt"], row["result"]) == ("completed", 2, text)


def test_failed_start_keeps_an_unreadable_prior_worker_ledger_unknown(tmp_path, monkeypatch):
    from threading import Event

    import server
    from tests.test_server_shutdown import _supervisor_harness

    _supervisor_harness(monkeypatch, tmp_path, ["stop"])
    monkeypatch.setattr(server, "_supervisor_init_done", Event())
    monkeypatch.setattr(server, "_bootstrap_ok", None)
    reads, recovered = [], []

    def capture(root):
        reads.append(root)
        return None if len(reads) == 1 else {}  # custody may already have removed earlier entries

    def fail_after_spawn():
        raise OSError("custody interrupted")

    monkeypatch.setattr(server, "_startup_worker_pids", capture)
    monkeypatch.setattr(server, "_startup_custody_sweep", fail_after_spawn)
    monkeypatch.setattr(server, "_run_startup_task_recovery", lambda *a, **kw: recovered.append(kw["prior_worker_pids"]))
    server._run_supervisor({})
    assert "custody interrupted" in server._supervisor_error
    assert reads == [tmp_path] and recovered == [None]


@pytest.mark.parametrize("case", [
    "completed", "late", "empty", "late-mirrored", "empty-mirrored", "standalone", "new-start",
])
def test_orphan_inference_waits_for_scheduled_split_ending(root, tmp_path_factory, monkeypatch, case):
    """Lose the queue after dispatch. The old worker can still finish on the separate drive."""
    from pathlib import Path
    from ouroboros import server_maintenance, task_results
    from ouroboros.task_status import reconcile_orphaned_running_tasks
    from ouroboros.utils import append_jsonl, utc_now_iso
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._store_shared import delete_result
    from tests._worker_recovery_helpers import _crash
    from tests.test_schedule_occurrence import _row
    from tests.test_startup_terminal_files import _FREE, _WORKER, _read_numbers
    from tests.worker_pool_support import worker

    mirrored = case.endswith("-mirrored")
    empty = case.startswith("empty") or case in {"standalone", "new-start"}
    q, _, pool = _install_queue(root, monkeypatch)
    monkeypatch.setattr(pool, "REPO_DIR", tmp_path_factory.mktemp("repo"))
    monkeypatch.setattr(pipeline, "recover_pending_root_post_task_synthesis", lambda *a, **kw: 0)
    folder = tmp_path_factory.mktemp("plot")
    projects.create_project(root, "plot", working_dir=str(folder))
    _row(SimpleNamespace(queue=q, root=root), intent={"kind": "room_default", "project_id": "plot"}, project_id="plot")
    q.check_scheduled_tasks()
    first = worker(None, monkeypatch)
    pool.assign_tasks()
    [launch] = first
    tid = launch["id"]
    _crash(q, pool, monkeypatch, tid)  # assignment landed, worker died before writing its start
    retry = worker(None, monkeypatch)
    missed = []

    def write(drive, key, status, **fields):
        if key == tid and status == "running" and Path(drive) == root:
            missed.append(fields["task_attempt"])
            raise OSError("canonical running mirror unavailable")
        return write_task_result(drive, key, status, **fields)

    with monkeypatch.context() as fault:
        fault.setattr(task_results, "write_task_result", write)
        fault.setattr(agent, "write_task_result", write)
        pool.assign_tasks()
        [task] = retry
        drive = Path(task["drive_root"])
        env = agent.Env(repo_dir=pool.REPO_DIR, drive_root=drive, budget_drive_root=root)
        if case == "completed":
            assert not agent.OuroborosAgent._persist_running_record(SimpleNamespace(env=env), task)
    assert missed == ([2, 2] if case == "completed" else [2])
    if mirrored:
        assert agent.OuroborosAgent._persist_running_record(SimpleNamespace(env=env), task)
        if empty:
            assert delete_result(drive, tid)
        else:
            write_task_result(drive, tid, "running", ts="2020-01-01T00:00:00Z")
    debt = obligations.members(root, "pending_drives")[tid]
    assert debt["execution_drive_root"] == str(drive) and debt["execution_owner"] == task["_execution_owner"]
    assert debt["handoff"] == task["_phase_generation"] != launch["_phase_generation"]
    if case == "completed":
        text, _, _ = _emit(env, task)
        child = load_task_result(drive, tid, strict=True)
        assert (child["status"], child["execution_handoff"], child["task_attempt"]) == ("completed", debt["handoff"], 2)
    elif empty or not mirrored:
        assert load_task_result(drive, tid, strict=True) is None

    # The missing snapshot names nobody to fence with Stop. The periodic sweep
    # will see a fresh, empty queue, whether this server restored or started alone.
    pool.RUNNING.clear()
    pool.WORKERS.clear()
    q.QUEUE_SNAPSHOT_PATH.rename(root / "lost-snapshot")
    alias = root / "state" / ".."
    numbers = {_WORKER["pid"]: {}}
    _read_numbers(monkeypatch, numbers)

    def boot(*, exited):
        q.init(root, restore_owed=True)
        assert q.restore_pending_from_snapshot() == 0 and not pool.PENDING
        if exited:
            numbers[_WORKER["pid"]] = _FREE
        return server_maintenance._run_startup_task_recovery(
            alias, pool.REPO_DIR, skip_live_data=False,
            prior_worker_pids={_WORKER["pid"]: _WORKER} if exited or mirrored else None)

    if case != "standalone":
        report = boot(exited=empty)
        if empty:
            assert report["prior_workers_ended"] and not report["recovered"]
        else:
            assert "prior_worker_ownership_unconfirmed" in report["errors"]
    assert load_task_result(root, tid, strict=True)["status"] == "running"  # the occurrence mark
    write_task_result(root, tid, "running", ts="2020-01-01T00:00:00Z")  # age only the heartbeat
    before = load_task_result(root, tid, strict=True, signed=True)
    row = before[0]
    assert (row["task_attempt"], row["admitted_dispatch_attempt"]) == (2 if mirrored else 1, 2)
    assert row["schedule_admission"]["task"]["drive_root"] == str(drive)
    if mirrored:
        assert row["child_drive_root"] == str(drive)
    else:
        assert not any(source.get(key) for source in (row, row["metadata"])
                       for key in ("drive_root", "child_drive_root", "headless_child_drive_root"))
    append_jsonl(root / "logs/events.jsonl", {"type": "worker_boot", "ts": utc_now_iso()})
    assert q.persist_queue_snapshot(reason="startup")
    reads = TaskReads(alias)
    reads.prefetch([tid])
    shown = (reads.effective(tid)["status"], load_effective_task_result(root, tid)["status"])
    with monkeypatch.context() as observer:  # a fork cannot use inherited maps
        observer.setattr(q, "OWNER_PID", None)
        assert load_effective_task_result(root, tid, materialize_artifacts=False)["status"] == shown[0]
    if case == "new-start":
        # The old certificate still says yes. This boot hasn't even published yet.
        assert shown == ("failed", "failed")
        q.init(root, restore_owed=True)
        assert reads.effective(tid)["status"] == load_effective_task_result(alias, tid)["status"] == "running"
        assert q.restore_pending_from_snapshot() == 0
    healed = reconcile_orphaned_running_tasks(
        root, boot=False, exclude_task_ids=server_maintenance.queue_owned_task_ids(),
        write_guard=server_maintenance.orphan_reconcile_write_guard)
    if case == "new-start":
        assert healed == 0 and load_task_result(root, tid, strict=True, signed=True) == before
        return
    if empty:
        assert healed == 1 and shown == ("failed", "failed")
        assert load_task_result(root, tid, strict=True)["reason_code"] == "orphaned_running_after_worker_restart"
        return
    assert healed == 0 and shown == ("running", "running")
    assert load_task_result(root, tid, strict=True, signed=True) == before
    assert obligations.members(root, "pending_drives")[tid] == debt
    if case != "completed":
        if not mirrored:
            with monkeypatch.context() as fault:
                fault.setattr(agent, "write_task_result", write)
                assert not agent.OuroborosAgent._persist_running_record(SimpleNamespace(env=env), task)
            assert missed == [2, 2]
        text, _, _ = _emit(env, task)
        assert load_task_result(drive, tid, strict=True)["execution_handoff"] == debt["handoff"]
    report = boot(exited=True)
    assert report["prior_workers_ended"] and report["recovered"] == [tid]
    stored = load_task_result(root, tid, strict=True)
    assert (stored["status"], stored["task_attempt"], stored["result"]) == ("completed", 2, text)


@pytest.mark.parametrize("case", ["pre_displaced", "write_race", "retry_write_race", "alias_write_race", "matching"])
def test_orphan_reconcile_rechecks_split_handoff_in_write_txn(root, tmp_path_factory, monkeypatch, case):
    from contextlib import contextmanager
    from ouroboros import owner_quiz, store, task_store
    from ouroboros.task_status import reconcile_orphaned_running_tasks

    env, task, _, _ = _retry(root, split=True, mirror=True)
    _lose_running(env, task, monkeypatch)
    text, _, _ = _emit(env, task)
    if case == "alias_write_race":
        alias = _alias_root(tmp_path_factory, root, monkeypatch)
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(alias))
        alias_child = str(alias / env.drive_root.relative_to(root))
        write_task_result(root, TID, "running", child_drive_root=alias_child, headless_child_drive_root=alias_child)
        reads = TaskReads(root)
        reads.prefetch([TID])
        assert reads.effective(TID)["status"] == TaskReads(root).effective(TID)["status"] == "completed"
    target_tid = "predecessor" if case == "retry_write_race" else TID
    if case == "retry_write_race":
        write_task_result(root, target_tid, "interrupted", retry_task_id=TID)
    owner_quiz.record_asked(root, target_tid, quiz_id="q1", question="Continue?",
                            options=["Yes", "No"], wait_for_answer=True)
    target_before = write_task_result(root, target_tid, load_task_result(root, target_tid, strict=True)["status"],
                                      owner_wait={"state": "waiting", "quiz_id": "q1"})
    root_before = load_task_result(root, TID, strict=True)
    letters_before = obligations.members(root, "project_letters")
    if case == "pre_displaced":
        obligations.drive_started(root, {**task, "_phase_generation": "replacement"})
        letters_before = obligations.members(root, "project_letters")

    update_calls = []
    real_update = store.update_task
    real_open = store.open_store

    def single_txn_update(*args, **kwargs):
        opens = []
        if kwargs.get("last_word") is not None:
            update_calls.append(opens)
        with monkeypatch.context() as in_txn:
            def checked_open(*o_args, **o_kw):
                assert not opens, "reopened store inside update_task"
                opens.append(bool(o_kw.get("write")))
                return real_open(*o_args, **o_kw)

            in_txn.setattr(store, "open_store", checked_open)
            in_txn.setattr(task_store, "open_store", checked_open)
            return real_update(*args, **kwargs)

    @contextmanager
    def guard(key):
        assert key == target_tid
        if "write_race" in case:
            obligations.drive_started(root, {**task, "_phase_generation": "replacement"})
            assert load_task_result(root, TID, strict=True) == root_before
        with monkeypatch.context() as watch:
            watch.setattr(store, "update_task", single_txn_update)
            yield True

    expired = []
    excluded = frozenset({TID}) if case == "retry_write_race" else frozenset()
    healed = reconcile_orphaned_running_tasks(root, exclude_task_ids=excluded, expired_quizzes=expired,
                                              write_guard=guard)
    if case == "matching":
        assert healed == 1 and update_calls == [[True]]
        stored = load_task_result(root, TID, strict=True)
        assert (stored["status"], stored["result"], stored["task_attempt"]) == ("completed", text, 2)
        assert obligations.members(root, "project_letters")[TID]["status"] == "completed"
        assert expired == [(TID, "q1")] and owner_quiz.quiz_states(root, TID)["q1"]["state"] == "expired_terminal"
    else:
        assert healed == 0 and expired == []
        assert update_calls == ([] if case == "pre_displaced" else [[True]])
        assert load_task_result(root, target_tid, strict=True) == target_before
        assert load_task_result(root, TID, strict=True) == root_before
        assert obligations.members(root, "project_letters") == letters_before
        assert owner_quiz.quiz_states(root, target_tid)["q1"]["state"] == "open"
        if case == "alias_write_race":
            reads = TaskReads(root)
            reads.prefetch([TID])
            assert reads.effective(TID)["status"] == TaskReads(root).effective(TID)["status"] == "running"


@pytest.mark.parametrize("displaced", [True, False])
def test_split_first_exception_with_absent_parent_row_checks_displaced_handoff(root, monkeypatch, displaced):
    from ouroboros.post_task_checkpoint import split_result_authority

    child = headless.prepare_task_drive(root, TID, "empty")
    env = agent.Env(repo_dir=root, drive_root=child, budget_drive_root=root)
    task = {"id": TID, "type": "task", "chat_id": 1, "root_task_id": "parent", "parent_task_id": "parent",
            "delegation_role": "subagent", "_attempt": 1, "_phase_generation": "first",
            "drive_root": str(child), "budget_drive_root": str(root)}
    task["_execution_owner"] = execution_owner_record(root, task, "pooled")
    obligations.drive_started(root, task)
    occupant = write_task_result(child, TID, "running", task_attempt=1, execution_owner=task["_execution_owner"], result="Occupant")
    if displaced:
        obligations.drive_started(root, {**task, "_phase_generation": "replacement"})
    assert load_task_result(root, TID, strict=True) is None and split_result_authority(env, task) == {}
    winner = {}
    with monkeypatch.context() as check:
        if displaced:
            check.setattr("ouroboros.task_results.read_document", lambda *_a, **_kw: pytest.fail("read history and card"))
        _, usage, _ = agent._task_exception_terminal(env, task, RuntimeError("loop failed"), child / "logs", winner=winner)
    stored = load_task_result(child, TID, strict=True)
    if displaced:
        assert usage["_exception_end"] is False and winner == {} and stored == occupant
        assert pipeline.retained_end_events(env, task, winner) == []
    else:
        assert (stored["status"], stored["reason_code"], stored["execution_handoff"]) == ("failed", "task_exception", "first")
        assert usage["_exception_end"] == (TID, stored["terminal_time"])


@pytest.mark.parametrize("case", ["absent_parent", "same_attempt_handoff", "superseded_parent", "in_txn_race"])
def test_displaced_split_start_does_not_overwrite_child_occupant_or_read_history(root, monkeypatch, case):
    import pathlib

    if case == "absent_parent":
        child = headless.prepare_task_drive(root, TID, "empty")
        env = agent.Env(repo_dir=root, drive_root=child, budget_drive_root=root)
        stale = {"id": TID, "type": "task", "chat_id": 1, "root_task_id": TID, "_attempt": 1,
                 "_phase_generation": "first", "drive_root": str(child), "budget_drive_root": str(root), "description": "Stale"}
        replacement = {**stale, "_phase_generation": "replacement", "description": "Occupant"}
        obligations.drive_started(root, replacement)
        child_before, root_before = write_task_result(child, TID, "running", task_attempt=1,
            execution_owner=execution_owner_record(root, replacement, "pooled"), description="Occupant"), None
    else:
        env, task, _, _ = _retry(root, split=True, mirror=True)
        stale = {**task, "description": "Stale"}
        if case == "in_txn_race":
            root_before, real_write = load_task_result(root, TID, strict=True), agent.write_task_result
            monkeypatch.setattr(agent, "write_task_result", lambda drive, tid, status, **kw: (
                obligations.drive_started(root, {**task, "_phase_generation": "replacement"})
                if pathlib.Path(drive).resolve() == root.resolve() else None,
                real_write(drive, tid, status, **kw))[1])
            assert not agent.OuroborosAgent._persist_running_record(SimpleNamespace(env=env, _task_started_ts=1700000200), stale)
            assert load_task_result(root, TID, strict=True) == root_before
            return
        if case == "same_attempt_handoff":
            replacement = {**task, "_phase_generation": "replacement", "description": "Occupant"}
            obligations.drive_started(root, replacement)
            assert agent.OuroborosAgent._persist_running_record(SimpleNamespace(env=env, _task_started_ts=1700000150), replacement)
        else:
            write_task_result(env.drive_root, TID, "running", task_attempt=2, execution_owner=task["_execution_owner"], description="Prior")
            assert record_project_dispatch_possible({**task, "_attempt": 3})
        child_before, root_before = load_task_result(env.drive_root, TID, strict=True), load_task_result(root, TID, strict=True)
    with monkeypatch.context() as check:
        check.setattr("ouroboros.task_results.read_document", lambda *_a, **_kw: pytest.fail("read history and card"))
        assert not agent.OuroborosAgent._persist_running_record(SimpleNamespace(env=env, _task_started_ts=1700000200), stale)
    assert load_task_result(env.drive_root, TID, strict=True) == child_before
    assert load_task_result(root, TID, strict=True) == root_before


def test_launch_through_a_store_alias_owes_no_split_project_copy(root, tmp_path_factory, monkeypatch):
    alias = _alias_root(tmp_path_factory, root, monkeypatch)
    obligations.drive_started(root, {"id": TID, "root_task_id": TID, "_attempt": 1, "_phase_generation": "first",
                                     "drive_root": str(alias)})
    assert not obligations.members(root, "project_letters")


def _alias_root(tmp_path_factory, root, monkeypatch):
    alias = tmp_path_factory.mktemp("alias") / "data"
    try:
        alias.symlink_to(root, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")
    monkeypatch.setattr("ouroboros.config.DATA_DIR", alias)
    monkeypatch.setattr(queue, "DRIVE_ROOT", alias)
    monkeypatch.setattr(workers, "DRIVE_ROOT", alias)
    return alias


@pytest.mark.parametrize("case", ["pooled", "same_root_two_names"])
def test_symlink_alias_root_finishes_pooled_and_two_name_same_root(root, tmp_path_factory, monkeypatch, case):
    from ouroboros.post_task_checkpoint import split_result_authority
    from ouroboros.terminal_time import split_attempt_fields

    alias = _alias_root(tmp_path_factory, root, monkeypatch)
    env, task, _, prior = _retry(alias)
    if case == "pooled":
        _lose_running(env, task, monkeypatch)
        text, _, buffered = _emit(env, task)
        status = "completed"
    else:
        obligations.drive_started(root, task)
        task["budget_drive_root"] = str(alias)
        env = agent.Env(repo_dir=alias, drive_root=root, budget_drive_root=alias)
        assert split_result_authority(env, task) is None
        answer = agent._task_exception_terminal(env, task, RuntimeError("loop failed"), root / "logs")
        text, _, buffered = _emit(env, task, answer)
        status = "failed"
    row = load_task_result(alias, TID, strict=True)
    assert (row["status"], row["result"], row["task_attempt"]) == (status, text, 2)
    assert row["execution_owner"] == task["_execution_owner"] and "completion_observations" in row
    assert terminal_time_fact(row)["source"] == "executor_terminal"
    if case == "same_root_two_names":
        assert split_attempt_fields(root, alias, {**task, "drive_root": str(alias)}, prior, row) == {}
    done, = [e for e in buffered if e["type"] == "task_done"]
    assert (done["task_id"], done["status"], done["execution_owner"]) == (TID, status, row["execution_owner"])


@pytest.mark.parametrize("bad_owner", [
    {"task_id": "other", "task_attempt": 2},
    {"task_id": TID},
    {"task_id": TID, "task_attempt": "2"},
    "pooled",
])
def test_invalid_execution_owner_at_attempt_two_cannot_match_first_start(root, bad_owner):
    from ouroboros.post_task_checkpoint import (
        PostTaskCheckpointChanged, begin_root_post_task, post_task_attempt_matches, release_post_task_synthesis,
    )

    env, task, _, prior = _retry(root)
    base = {k: v for k, v in task["_execution_owner"].items() if k != "task_attempt"}
    bad = {**task, "_execution_owner": {**base, **bad_owner} if isinstance(bad_owner, dict) else bad_owner}
    assert not post_task_attempt_matches(bad, prior)
    key = None
    try:
        with pytest.raises(PostTaskCheckpointChanged):
            key, _ = begin_root_post_task(env, bad)
    finally:
        release_post_task_synthesis(key)
    assert load_task_result(root, TID, strict=True) == prior


@pytest.mark.parametrize("use_alias,canonical_start", [
    (False, "none"),
    (False, "assignment_only"),
    (False, "worker_start"),
    (True, "none"),
])
def test_split_copyback_adopts_first_copy_and_checks_terminal_time(
    root, tmp_path_factory, monkeypatch, use_alias, canonical_start
):
    parent = _alias_root(tmp_path_factory, root, monkeypatch) if use_alias else root
    env, task, _, prior = _retry(parent, split=True, mirror=canonical_start == "assignment_only")
    if canonical_start == "worker_start":
        actor = SimpleNamespace(env=env, _task_started_ts=1700000100)
        assert agent.OuroborosAgent._persist_running_record(actor, task)
    else:
        _lose_running(env, task, monkeypatch)
    child = env.drive_root.resolve() if use_alias else env.drive_root
    if use_alias:
        obligations.drive_started(root, {**task, "drive_root": str(child)})
    text, _, buffered = _emit(env, task)
    assert [e["status"] for e in buffered if e["type"] == "task_done"] == ["completed"]
    child_fact = terminal_time_fact(load_task_result(env.drive_root, TID, strict=True))
    assert child_fact["source"] == "executor_terminal" and child_fact["occurred_at"]
    adopted = headless.adopt_child_drive(parent, child, TID, task=task)
    assert (adopted["status"], adopted["result"], adopted["task_attempt"]) == ("completed", text, 2)
    assert adopted["execution_owner"] == task["_execution_owner"] and adopted.get("started_at") != prior["started_at"]
    expected = (
        child_fact
        if canonical_start == "worker_start"
        else {"v": 1, "occurred_at": None, "source": "unknown", "attempt": task_attempt_witness(adopted)}
    )
    assert adopted["terminal_time"] == terminal_time_fact(adopted) == expected
    assert terminal_time_fact(load_effective_task_result(parent, TID, materialize_artifacts=False)) == expected
    assert obligations.drive_finished(parent, task, adopted) and TID not in obligations.members(parent, "pending_drives")


@pytest.mark.parametrize("drive,mark", [
    ("same", None), ("same", 0), ("same", -1), ("same", "2"), ("child", True), ("parent", 2.0),
])
def test_malformed_dispatch_mark_cannot_confirm_an_identical_running_owner(root, drive, mark):
    env, task, _, _ = _retry(root, split=drive != "same")
    actor = SimpleNamespace(env=env, _task_started_ts=1700000100)
    assert agent.OuroborosAgent._persist_running_record(actor, task)
    target = env.drive_root if drive == "child" else root
    before = write_task_result(target, TID, "running", admitted_dispatch_attempt=mark)
    assert before["execution_owner"] == task["_execution_owner"]
    task["description"] = "Unstored amendment"
    assert not agent.OuroborosAgent._persist_running_record(actor, task)
    assert _emit(env, task)[1:] == ([], [])
    assert load_task_result(target, TID, strict=True) == before


@pytest.mark.parametrize("prior", ["unnumbered", "numbered", "running"])
def test_pool_handoff_replaces_the_same_attempt_even_without_a_start(root, prior):
    task = dict(id=TID, type="task", chat_id=1, _phase_generation="first", _attempt=1)
    _mirror_assigned_running_status(task)
    if prior == "running":
        before = write_task_result(root, TID, "running", task_attempt=1, execution_owner=task["_execution_owner"])
    else:
        before = write_task_result(root, TID, "scheduled", **({"task_attempt": 1} if prior == "numbered" else {}))
    obligations.drive_started(root, {**task, "_phase_generation": "resumed"})
    env = agent.Env(repo_dir=root, drive_root=root, budget_drive_root=root)
    actor = SimpleNamespace(env=env, _task_started_ts=1700000000)
    assert not agent.OuroborosAgent._persist_running_record(actor, task)
    _, live, buffered = _emit(env, task)
    assert not live and not buffered and load_task_result(root, TID, strict=True) == before


def test_stop_keeps_split_retry_that_finished_before_its_mirror(root, monkeypatch):
    from ouroboros.cancel_intents import request_cancel
    from supervisor.ended_work_helpers import _ended_by_itself

    env, task, _, _ = _retry(root, split=True, helper=True)
    _lose_running(env, task, monkeypatch)
    text, _, _ = _emit(env, task)
    assert load_task_result(root, TID, strict=True)["task_attempt"] == 1
    request_cancel(root, TID, reason="owner", allow_settled_target=True)
    done = []
    q = SimpleNamespace(_emit_cancel_task_done=lambda *args, **kw: done.append(kw["status"]),
                        persist_queue_snapshot=lambda **kw: None)
    assert _ended_by_itself(q, root, task, TID, {}, lambda status: status == "completed") == "already_settled"
    stored = load_task_result(root, TID, strict=True)
    assert (stored["task_attempt"], stored["status"], stored["result"]) == (2, "completed", text)
    assert done == ["completed"]


@pytest.mark.parametrize("case", [
    "positive_direct", "positive_pooled", "split_direct_main", "split_direct_room", "hidden_new", "hidden_existing",
])
def test_positive_room_split_and_hidden_zero_preserve_chat_address(root, monkeypatch, case):
    from ouroboros import terminal_projection as publication
    from ouroboros.task_carrier import ADMITTED_OPENING_REF
    from supervisor.event_observation import ObservedEventQueue
    from tests._dialogue import chat_rows

    room_chat = projects.create_project(root, "garden")["chat_id"]
    sent, bus = [], ObservedEventQueue()

    def send(drive, event, **_kwargs):
        sent.append(event)
        terminal_delivery.register_delivery(drive, event["delivery_id"], emitted=event)
        return True

    monkeypatch.setattr(workers, "get_event_q", lambda *, create=True: bus)
    monkeypatch.setattr(terminal_delivery, "enqueue_terminal_delivery", send)
    tid, direct, split = f"addr-{case}", "direct" in case, case.startswith("split_")
    expected_chat = 1 if case == "split_direct_main" else (room_chat if "positive" in case or "room" in case else 0)
    task_chat = room_chat if case == "hidden_existing" else expected_chat
    pid = "" if case == "split_direct_main" else "garden"
    drive = headless.prepare_task_drive(root, tid, "empty") if split else root
    ref = build_owner_message_ref(chat_id=task_chat, client_message_id=tid, ts="2026-01-02T00:00:00Z", text="Harvest")
    task = {
        "id": tid, "type": "task", "chat_id": task_chat, "root_task_id": tid, "project_id": pid,
        "_is_direct_chat": direct, "drive_root": str(drive), **({"budget_drive_root": str(root)} if split else {}),
        **({"origin_message_ref": ref, "metadata": {"work_kind": "owner"}} if direct else {}),
    }
    if case == "hidden_existing":
        write_task_result(root, tid, "running", chat_id=0)
    row = pipeline._store_task_result(SimpleNamespace(drive_root=drive, repo_dir=root), task,
                                      "Harvested.", {"rounds": 1}, {"tool_calls": [], "reasoning_notes": []})
    write_task_result(drive, tid, row["status"], root_phase_checkpoint={
        **row["root_phase_checkpoint"], "post_task_synthesis": "completed"},
        **({"artifact_status": headless.ARTIFACT_STATUS_READY} if split else {}))
    replica = load_task_result(drive, tid, strict=True)
    assert type(replica["chat_id"]) is int and replica["chat_id"] == expected_chat
    assert replica.get(ADMITTED_OPENING_REF) == (ref if direct else None)
    if split:
        assert not obligations.members(drive, "project_letters")
        assert not headless.prepare_terminal_task_files(root, task)["error"]

    stored = load_task_result(root, tid, strict=True)
    assert type(stored["chat_id"]) is int and stored["chat_id"] == expected_chat
    assert stored.get(ADMITTED_OPENING_REF) == (ref if direct else None)
    assert obligations.members(root, "project_letters")[tid].items() >= {"chat_id": expected_chat, "direct": direct}.items()
    assert publication.reconcile_terminal_projections(root) == 1
    assert publication.reconcile_terminal_projections(root) == 0

    settled = load_task_result(root, tid, strict=True)
    assert type(settled["chat_id"]) is int and settled["chat_id"] == expected_chat
    assert settled["root_phase_checkpoint"]["project_result"] == {
        "project_id": pid, "bound_chat": None, "from_main": False, "direct": direct, "chat_id": expected_chat}
    cards = [r for r in chat_rows(root) if r.get("task_id") == tid and r.get("summary_kind") == "terminal_root_projection"]
    assert [r["chat_id"] for r in cards] == [expected_chat]
    assert [e["task_id"] for e in sent] == ([tid] if case == "positive_pooled" else [])
    journal_path = project_journal_path("garden")
    journal_ids = [json.loads(line)["task_id"] for line in journal_path.read_bytes().splitlines()] if journal_path.exists() else []
    assert journal_ids == ([] if direct else [tid])
    assert projects.get_project(root, "garden").get("last_task_result_id") == (tid if pid else None)
    assert not obligations.members(root, "project_letters")


@pytest.mark.parametrize("case", ["unbound", "valid", "changed", "newer_pointer", "recovery", "hidden"])
def test_early_direct_refusal_omits_result_chat_and_settles_binding_once(letter_room, monkeypatch, case):
    from ouroboros import terminal_projection as publication
    from supervisor.worker_chat_lane import ConversationRefusal, refusal_terminal
    from tests._dialogue import chat_rows

    root, tid = letter_room.root, f"refusal-{case}"
    old, key = projects.get_project(root, "plot")["chat_id"], "last_task_result_id"
    moved = case in ("valid", "changed", "newer_pointer")
    if case == "newer_pointer":
        write_task_result(root, "p", "completed", project_id="garden", ts="2999-01-01T00:00:00Z", _is_direct_chat=True)
        assert publication.settle_terminal_projection(root, "p") == "settled"
        projects.update_project(root, "garden", last_task_result_id="p")
    ref = build_owner_message_ref(chat_id=1, client_message_id=tid, ts="2026-01-02T00:00:00Z", text="Harvest")
    task = {"id": tid, "type": "task", "chat_id": 1, "root_task_id": tid,
            "_is_direct_chat": True, "origin_message_ref": ref, "metadata": {"work_kind": "owner"}}
    if moved:
        _move(root, tid, from_main=case != "changed", chat_id=old if case == "changed" else None)
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)
    frames, actor = [], SimpleNamespace(env=SimpleNamespace(drive_root=root, repo_dir=root,
        drive_path=root.joinpath), memory=None, llm=None, tools=None, _task_started_ts=1.0)
    refusal_terminal(actor, task, ConversationRefusal("refused", "Refused"), SimpleNamespace(put=frames.append))
    stored, target = load_task_result(root, tid), letter_room.chat if moved else 1
    assert "chat_id" not in stored and stored["admitted_opening_ref"] == ref
    assert obligations.members(root, "project_letters")[tid].items() >= {"chat_id": 1, "direct": True}.items()
    if case == "changed":
        _move(root, tid, from_main=True)
        assert projects.project_binding_for_task(root, tid)["project_chat_id"] == old != letter_room.chat
    (final,) = [{**f, "chat_id": target, "resolved_chat_id": target} for f in frames if f.get("type") == "send_message"]
    assert _close(root, tid)
    if case != "recovery":
        event = {"chat_id": 0} if case == "hidden" else {}
        assert publication.settle_terminal_projection(root, tid, task=task if case == "unbound" else None, event=event) == "deferred"
    assert terminal_delivery.register_delivery(root, final["delivery_id"], strict=True, emitted=final)
    assert publication.reconcile_terminal_projections(root) == 1
    assert not publication.reconcile_terminal_projections(root) and not obligations.members(root, "project_letters")
    settled, pid = load_task_result(root, tid), "garden" if moved else ""
    assert "chat_id" not in settled and settled["project_id"] == pid and not _rows() and not _rows("plot")
    assert settled["root_phase_checkpoint"]["project_result"] == {"project_id": pid, "direct": True,
        "chat_id": 1, "bound_chat": None if not pid else letter_room.chat, "from_main": bool(pid)}
    assert [r["chat_id"] for r in chat_rows(root) if r.get("task_id") == tid] == [0 if case == "hidden" else target]
    assert [e["task_id"] for e in letter_room.sent] == ([tid] if pid else []) and not projects.get_project(root, "plot").get(key)
    assert projects.get_project(root, "garden").get(key) == ("p" if case == "newer_pointer" else tid if moved else None)
