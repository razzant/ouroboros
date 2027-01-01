"""Plural recovery follows each saved binding through independent outcomes."""
import json
import os
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import delegate_recovery as recovery
from ouroboros import delegate_supervision as supervision
from ouroboros import delegate_supervision_state as checkpoints
from tests._run_wait_shared import wake_now
from tests._stub_delegate_engines import stub_delegate_engines as stub_delegate_engines


def task_and_context(root):
    task = {"id": "root", "drive_root": str(root), "_attempt": 2,
            "task_contract": {"objective": "supervise independent leaves"}}
    ctx = SimpleNamespace(task_id="root", task_attempt=2, drive_root=root, budget_drive_root=root, task_metadata=task)
    return task, ctx


def add_holder(root, task, name, *, pending=False, settled=False):
    binding = {"selected_subagent_id": f"row-{name}", "config_fingerprint": f"config-{name}",
               "work_order_fingerprint": f"work-{name}",
               "authority_fingerprint": recovery.authority_fingerprint_from_task(task)}
    assert custody.record_start_requested(root, task_id=task["id"], invocation_id=f"inv-{name}",
                                          request={"prompt": f"assignment {name}"}, route="codex", **binding)
    if not pending:
        run = custody.RunCustody(task_id=task["id"], run_id=name, invocation_id=f"inv-{name}", route_id="codex", **binding)
        assert custody.record_started(root, run)
        if settled:
            assert custody.emit(root, custody.SETTLED, {"task_id": task["id"], "run_id": name, "state": "succeeded"})
    return binding


def reserve(root, task, **kwargs):
    return recovery.prepare_handoff(root, task, old_attempt=1, new_attempt=2,
                                    cause=kwargs.pop("cause", recovery.CAUSE_WORKER_CRASH), **kwargs)


def asks(ctx, run_id, question):
    """The wake ``ctx``'s attempt publishes from one read of ``run_id``: its question, always at the same cursor."""
    state = supervision._load_state(ctx, run_id)
    state["checkpoint"] = {"reason": question}
    supervision._save_state(ctx, state)
    return json.loads(wake_now(ctx, run_id, lambda *_a, **_k: json.dumps({
        "status": "waiting_on_user", "run_id": run_id, "last_seq": 7,
        "pending_interactions": [{"interaction_id": question}]})).text)


def _fates(answer):
    return {holder["run_id"]: (holder["status"], holder.get("reason", "")) for holder in answer["holders"]}


@pytest.mark.parametrize("server", ["the one that prepared the handoff", "the next one"])
def test_a_returning_run_does_not_prove_the_first_adoption_of_its_sibling(tmp_path, monkeypatch, server,
                                                                         stub_delegate_engines):
    """A retry adopted one of two runs, could not see the other and slept. It returns to the first in any server; the
    second would now be adopted for the first time, and only the server that prepared the handoff proves that. In the
    next one that run alone is refused. No engine is asked about either."""
    task, ctx = task_and_context(tmp_path)
    for name in ("own", "unseen"):
        add_holder(tmp_path, task, name)
    reserve(tmp_path, task)
    with monkeypatch.context() as engine:
        engine.setattr(recovery, "_run_probe_error", lambda _drive, run, *_a: run.run_id == "unseen")
        assert _fates(recovery.adopt_handoff(ctx, task)) == {
            "own": ("adopted", ""), "unseen": ("deferred", "run_unobserved")}
    supervision._save_state(ctx, {**supervision._load_state(ctx, "own"), "journal_cursor": 40})

    task["_budget_pause_resume"] = {"pause_id": "sleep-one", "grant_id": "grant-one"}
    fate = ("adopted", "")
    if server == "the next one":
        monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "next-generation")
        fate = ("refused", "successor_generation_mismatch")
    assert _fates(recovery.adopt_handoff(ctx, task)) == {"own": ("adopted", ""), "unseen": fate}
    assert {holder["run_id"]: holder["status"] for holder in recovery._read(tmp_path, "root")["holders"]} == {
        "own": "adopted", "unseen": fate[0]}
    assert supervision._load_state(ctx, "own")["journal_cursor"] == 40
    assert not stub_delegate_engines


@pytest.mark.parametrize(("record", "reason"), [("custody", "custody_unreadable"),
                                                ("wait", "adoption_record_unwritable")])
def test_a_return_that_cannot_read_an_adopted_run_does_not_undo_its_adoption(tmp_path, monkeypatch, record, reason,
                                                                             stub_delegate_engines):
    """Two runs are this attempt's own, and one return cannot read what is saved of one of them. Its receipt says so,
    but the handoff still proves both: the next return, in another server, has each where its wait stood. A run it can
    read and finds to be another's is refused as before."""
    from ouroboros import delegate_custody_current as current

    task, ctx = task_and_context(tmp_path)
    task["_working_recovery"] = {}
    cursors = {"one": 17, "two": 40}
    for name in cursors:
        add_holder(tmp_path, task, name)
    reserve(tmp_path, task)
    assert set(_fates(recovery.adopt_handoff(ctx, task)).values()) == {("adopted", "")}
    for name, cursor in cursors.items():
        supervision._save_state(ctx, {**supervision._load_state(ctx, name), "journal_cursor": cursor})

    module, reader = {"custody": (current, "task_snapshot"), "wait": (checkpoints, "edit_view")}[record]
    read, asked = getattr(module, reader), []

    def first_fails(*args, **kwargs):
        asked.append(True)
        if len(asked) == 1:
            raise OSError("controlled unavailable record")
        return read(*args, **kwargs)

    with monkeypatch.context() as unavailable:
        unavailable.setattr(module, reader, first_fails)
        answer = recovery.adopt_handoff(ctx, task)
    assert answer["status"] == "adopted" and sorted(_fates(answer).values()) == [("adopted", ""), ("deferred", reason)]
    row = recovery._read(tmp_path, "root")
    assert [row["status"], *(holder["status"] for holder in row["holders"])] == ["adopted"] * 3

    monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "next-generation")
    assert set(_fates(recovery.adopt_handoff(ctx, task)).values()) == {("adopted", "")}
    assert {name: supervision._load_state(ctx, name)["journal_cursor"] for name in cursors} == cursors
    row = recovery._read(tmp_path, "root")
    row["holders"][0]["snapshot_id"] = "foreign"
    recovery._write(tmp_path, row)
    assert sorted(_fates(recovery.adopt_handoff(ctx, task)).values()) == [
        ("adopted", ""), ("refused", "saved_holder_binding_mismatch")]
    assert not stub_delegate_engines


@pytest.mark.parametrize("door", ["startup", "worker"])
@pytest.mark.parametrize("answer", ["queued", "running", "succeeded", "foreign", "unnamed", "no_state",
                                    "foreign_store", "read_error", "unsaved", "terminal_unsaved"])
def test_adoption_publishes_the_first_proved_state_of_an_accepted_start(tmp_path, monkeypatch, door, answer):
    from ouroboros import delegate_custody_current as current
    from ouroboros.owner_pause import read_fence
    from ouroboros.task_results import write_task_result
    from tests._delegated_transport_shared import Engine, _bind_without_state, _rows
    from tests._owner_pause_ended_helpers import REQUEST, _decide, _pending

    task, ctx = task_and_context(tmp_path)
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    start = _pending(tmp_path, "root", "lost", tree="root", selected_subagent_id="actor",
                     config_fingerprint="config", work_order_fingerprint="work",
                     authority_fingerprint=recovery.authority_fingerprint_from_task(task))
    assert _decide(tmp_path, start)
    engine = Engine(tmp_path)
    state = "succeeded" if answer == "terminal_unsaved" else answer if answer in {"queued", "succeeded"} else "running"
    job = engine.accept("lost", REQUEST, state=state)
    # A pending reservation may acquire its run identity between generations.
    reserve(tmp_path, task, cause=recovery.CAUSE_PLANNED_SELF_RESTART, restart_transaction_id="tx")
    recovery._write_restart_transaction(tmp_path, {"transaction_id": "tx", "status": "normal_exit_acknowledged",
        "supervisor_pid": os.getpid(), "exit_code": 42, "task_ids": ["root"]})
    with engine.gateway() as gateway:
        run = _bind_without_state(tmp_path, gateway, engine, engine.commands[job]["run"])
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", engine.gateway)
    monkeypatch.setattr("ouroboros.tools.delegate.exact_start", lambda *_a: pytest.fail("bound invocation replayed"))
    detail = engine._detail(job)
    if answer in {"foreign", "unnamed"}:
        detail["summary"] = {"state": "running", **({"runId": "another-run"} if answer == "foreign" else {})}
        monkeypatch.setattr(engine, "_detail", lambda _job: detail)
    if answer == "no_state":
        detail["summary"].pop("state")
        monkeypatch.setattr(engine, "_detail", lambda _job: detail)
    if answer == "foreign_store":
        monkeypatch.setattr(engine, "_named", lambda _request: {"storeId": "replacement"})
    if answer == "read_error":
        def unavailable(_job):
            raise OSError("run unreadable")
        monkeypatch.setattr(engine, "_detail", unavailable)
    if answer in {"unsaved", "terminal_unsaved"}:
        emit = custody.emit
        refused = custody.START_STATE_OBSERVED if answer == "unsaved" else custody.TERMINAL_OBSERVED
        monkeypatch.setattr(custody, "emit", lambda root, kind, row, **kw:
                            False if kind == refused else emit(root, kind, row, **kw))

    proved = answer in {"queued", "running", "succeeded"}
    if door == "startup":
        assert recovery.pre_adopt_planned_handoffs(tmp_path, [task]) == {"root"}  # includes reserved for orphan protection
        assert recovery.planned_handoff_resume_allowed(tmp_path, task) is proved
        assert recovery._read(tmp_path, "root")["holders"][0]["status"] == ("pre_adopted" if proved else "deferred")
    else:
        receipt = recovery.adopt_handoff(ctx, task)
        assert receipt["status"] == ("adopted" if proved else "recovery_required")
        if not proved:
            assert receipt["reason"] == "run_unobserved"
        elif answer == "succeeded":
            assert receipt["terminal_state"] == "succeeded"
    observed = current.run(tmp_path, run.run_id)
    assert observed.resume_start_state == (state if proved or answer == "terminal_unsaved" else "unknown")
    fence = read_fence(tmp_path, "root")
    if answer in {"queued", "running"}:
        assert fence["active_delegated_start"]["run_id"] == run.run_id
        assert fence["active_delegated_start"]["state"] == answer
    else:
        assert not fence
    assert bool(observed.terminal_source) is (answer == "succeeded")
    assert not _rows(tmp_path, custody.SETTLED) and not engine.creates and not engine.cancels
    if answer == "succeeded":
        from ouroboros.delegate_collection import collect_terminal, retained_payload
        if door == "startup":
            monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway",
                                lambda: pytest.fail("successor reopened the engine after startup retained the terminal"))
            with monkeypatch.context() as unavailable:
                def unreadable(*_args):
                    raise OSError("terminal source unavailable")
                unavailable.setattr("ouroboros.delegate_collection._read_source", unreadable)
                assert recovery.adopt_handoff(ctx, task)["status"] == "recovery_required"
            assert recovery.adopt_handoff(ctx, task)["terminal_state"] == "succeeded"
        with engine.gateway() as gateway:
            monkeypatch.setattr(gateway, "get_run", lambda *_a, **_kw: pytest.fail("retained terminal queried again"))
            collected = collect_terminal(tmp_path, run.run_id, gateway=gateway)
        assert collected["settlement"]["settled"] and collected["output_retention"]["complete"]
        assert retained_payload(tmp_path, current.run(tmp_path, run.run_id))["primary_output"]["text"] == engine.commands[job]["text"]


def test_a_saved_ordinary_run_admits_past_one_failed_startup_probe_and_adopts_on_the_worker_recheck(
        tmp_path, monkeypatch):
    """Ordinary saved work (never an accepted unconfirmed start) is not left reserved for ever by
    one failed liveness probe: the deferred holder keeps its orphan protection while the row admits
    the successor, and the worker boot's own adoption re-probes the physical run. No new start,
    money or Stop is issued."""
    from ouroboros import delegate_custody_current as current
    from ouroboros.task_results import write_task_result
    from tests._delegated_transport_shared import _rows

    task, ctx = task_and_context(tmp_path)
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    add_holder(tmp_path, task, "live")
    assert current.run(tmp_path, "live").resume_start_state is None  # ordinary: no accepted start risk
    reserve(tmp_path, task, cause=recovery.CAUSE_PLANNED_SELF_RESTART, restart_transaction_id="tx")
    recovery._write_restart_transaction(tmp_path, {"transaction_id": "tx", "status": "normal_exit_acknowledged",
        "supervisor_pid": os.getpid(), "exit_code": 42, "task_ids": ["root"]})

    def unreachable(*_a, **_kw):
        raise OSError("engine unreachable during the startup probe")
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", unreachable)
    assert recovery.pre_adopt_planned_handoffs(tmp_path, [task]) == {"root"}  # kept, for orphan protection
    row = recovery._read(tmp_path, "root")
    assert row["holders"][0]["status"] == "deferred" and row["holders"][0]["deferred_reason"] == "run_unobserved"
    assert row["status"] == "pre_adopted", "admission is not the startup probe's hostage; the worker re-checks"
    assert recovery.planned_handoff_resume_allowed(tmp_path, task)
    # The subsequent success: the worker boot's own re-check reads the ordinary run live.
    detail = {"summary": {"runId": "live", "jobId": "job-live", "state": "running", "effectiveAccess": "readonly"},
              "lastSeq": 2, "pendingInteractions": []}
    gateway = SimpleNamespace(store_identity="store-a", close=lambda: None, get_run=lambda *_a, **_kw: detail)
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", lambda: gateway)
    receipt = recovery.adopt_handoff(ctx, task)
    assert receipt["status"] == "adopted" and receipt["run_id"] == "live"
    assert not _rows(tmp_path, custody.SETTLED) and not _rows(tmp_path, custody.START_STATE_OBSERVED)


def test_a_recovered_start_gates_adoption_until_its_first_state_is_proved_then_admits(tmp_path, monkeypatch):
    """An accepted unconfirmed start keeps the startup gate shut while its first state is unproved
    (one failed probe included); a genuine later answer proves it and admits the successor."""
    from ouroboros import delegate_custody_current as current
    from ouroboros.task_results import write_task_result
    from tests._delegated_transport_shared import Engine, _bind_without_state, _rows
    from tests._owner_pause_ended_helpers import REQUEST, _decide, _pending

    task, ctx = task_and_context(tmp_path)
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    start = _pending(tmp_path, "root", "lost", tree="root", selected_subagent_id="actor",
                     config_fingerprint="config", work_order_fingerprint="work",
                     authority_fingerprint=recovery.authority_fingerprint_from_task(task))
    assert _decide(tmp_path, start)
    engine = Engine(tmp_path)
    job = engine.accept("lost", REQUEST, state="running")
    reserve(tmp_path, task, cause=recovery.CAUSE_PLANNED_SELF_RESTART, restart_transaction_id="tx")
    recovery._write_restart_transaction(tmp_path, {"transaction_id": "tx", "status": "normal_exit_acknowledged",
        "supervisor_pid": os.getpid(), "exit_code": 42, "task_ids": ["root"]})
    with engine.gateway() as gateway:
        run = _bind_without_state(tmp_path, gateway, engine, engine.commands[job]["run"])
    assert run.resume_start_state == "unknown"

    def unreachable(*_a, **_kw):
        raise OSError("engine unreachable during the startup probe")
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", unreachable)
    assert recovery.pre_adopt_planned_handoffs(tmp_path, [task]) == {"root"}  # kept, for orphan protection
    row = recovery._read(tmp_path, "root")
    assert row["holders"][0]["status"] == "deferred" and row["status"] == "reserved"
    assert not recovery.planned_handoff_resume_allowed(tmp_path, task), "the startup gate stays shut"
    # The genuine later answer proves the first state; the reserved row is re-checked and admits.
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", engine.gateway)
    monkeypatch.setattr("ouroboros.tools.delegate.exact_start", lambda *_a: pytest.fail("bound invocation replayed"))
    assert recovery.pre_adopt_planned_handoffs(tmp_path, [task]) == {"root"}
    row = recovery._read(tmp_path, "root")
    assert row["holders"][0]["status"] == "pre_adopted" and row["status"] == "pre_adopted"
    assert recovery.planned_handoff_resume_allowed(tmp_path, task)
    assert current.run(tmp_path, run.run_id).resume_start_state == "running"
    assert not _rows(tmp_path, custody.SETTLED) and not engine.creates and not engine.cancels


def test_root_recovers_live_pending_and_settled_wake_before_configured_return(tmp_path, monkeypatch):
    from ouroboros.subagent_bootstrap import bootstrap_before_context

    task, ctx = task_and_context(tmp_path)
    task["_working_recovery"] = {}
    add_holder(tmp_path, task, "live")
    add_holder(tmp_path, task, "pending", pending=True)
    add_holder(tmp_path, task, "done", settled=True)
    state = supervision._load_state(ctx, "done")
    state.update(status="wake_pending", journal_cursor=19, pending_wake={"wake_id": "kept", "attempt_key": "1",
                 "payload": {"status": "terminal", "run_id": "done", "supervision_wake_id": "kept"}})
    supervision._save_state(ctx, state)
    row = reserve(tmp_path, task)
    assert row["schema"] == 2 and len(row["holders"]) == 3
    monkeypatch.setattr("ouroboros.tools.delegate.exact_start", lambda *_a, **_k: pytest.fail("saved work replayed automatically"))
    monkeypatch.setattr(recovery, "_run_probe_error", lambda *_a: pytest.fail("saved liveness observed automatically"))
    receipt = json.loads(bootstrap_before_context(ctx, task, None))
    assert {h.get("run_id") or h.get("pending_invocation_id") for h in receipt["recovery"]["holders"]} == {"live", "inv-pending", "done"}
    assert all(h["status"] == "adopted" for h in receipt["recovery"]["holders"])
    assert next(h["wake"] for h in receipt["recovery"]["holders"] if h.get("wake"))["supervision_wake_id"] == "kept"
    assert supervision.supervision_checkpoint(ctx)["runs"]["done"]["journal_cursor"] == 19


def test_each_return_of_an_attempt_shows_only_the_wakes_its_runs_still_owe(tmp_path, monkeypatch):
    """A restart reserves every run's wait before the old process stops, so the old attempt may still take its wake
    and publish the next one. Each return of the successor shows a run only the wake its record owes then, and leaves
    the record's later wake, checkpoint and acknowledged questions as they are."""
    from ouroboros import delegate_interactions as interactions
    from ouroboros.owner_mailbox import KIND_HURRY, write_owner_message
    from ouroboros.subagent_bootstrap import bootstrap_before_context

    monkeypatch.setattr(supervision, "_loop_gateway", lambda _entry: None)
    monkeypatch.setattr(interactions, "_REPORTED_INTERACTIONS", {})
    task, ctx = task_and_context(tmp_path)
    task["_working_recovery"] = {}
    old = SimpleNamespace(**{**vars(ctx), "task_attempt": 1})
    runs = ("unread", "read", "next_unread", "next_read")
    for run_id in runs:
        add_holder(tmp_path, task, run_id)
        assert supervision.acknowledge_pending_wake(old, asks(old, run_id, "earlier"))
    first = {run_id: asks(old, run_id, "first") for run_id in runs}
    assert recovery.prepare_planned_restart_handoffs(
        tmp_path, {"root": {"task": task, "attempt": 1}}, restart_transaction_id="tx") == {"root"}
    for run_id in runs[1:]:
        assert supervision.acknowledge_pending_wake(old, first[run_id])
    assert write_owner_message(tmp_path, "owner_hurry", "root", msg_id="hurry", kind=KIND_HURRY)
    second = {run_id: asks(old, run_id, "second") for run_id in runs[2:]}
    assert supervision.acknowledge_pending_wake(old, second["next_read"])
    assert recovery.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    assert recovery.pre_adopt_planned_handoffs(tmp_path, [task]) == {"root"}
    interactions._REPORTED_INTERACTIONS.clear()  # the successor is another process

    def returned():
        """The wakes one cold return shows by run: exactly those the runs' records owe."""
        holders = json.loads(bootstrap_before_context(ctx, task, None))["recovery"]["holders"]
        shown = {holder["run_id"]: holder["wake"] for holder in holders if holder.get("wake")}
        record = supervision.supervision_checkpoint(ctx)["runs"]
        assert {holder["run_id"] for holder in holders} == set(record) == set(runs)
        assert shown == {run_id: state["pending_wake"]["payload"] for run_id, state in record.items()
                         if state["pending_wake"]}
        return shown, record

    for _cold_return in range(2):
        shown, record = returned()
        assert {run_id: wake["supervision_wake_id"] for run_id, wake in shown.items()} == {
            "unread": first["unread"]["supervision_wake_id"],
            "next_unread": second["next_unread"]["supervision_wake_id"]}
        assert {run_id: (state["status"], state["checkpoint"]["reason"]) for run_id, state in record.items()} == {
            "unread": ("wake_pending", "first"), "read": ("awake", "first"),
            "next_unread": ("wake_pending", "second"), "next_read": ("awake", "second")}
    assert "wake_events" in second["next_unread"] and "wake_events" not in shown["next_unread"], \
        "a loop control ends with its attempt"
    assert not interactions._interactions_are_news("next_read", [{"interaction_id": "second"}],
                                                   record["next_read"]["interaction_acknowledged_ids"])
    assert supervision.acknowledge_pending_wake(ctx, list(shown.values()))
    assert returned()[0] == {} and supervision._replay(ctx, list(runs))[0] is None


def test_each_lost_transcript_replays_its_acknowledged_wake_once_under_a_new_id(tmp_path, monkeypatch):
    """Every return of the successor shows the same replay until it is acknowledged, then nothing of that loss; the
    wake this attempt publishes itself stays whole, its own loop control included."""
    from ouroboros.owner_mailbox import KIND_HURRY, write_owner_message

    monkeypatch.setattr(supervision, "_loop_gateway", lambda _entry: None)
    monkeypatch.setattr("ouroboros.delegate_interactions._REPORTED_INTERACTIONS", {})
    task, ctx = task_and_context(tmp_path)
    task["_working_recovery"] = {}
    add_holder(tmp_path, task, "live")
    ctx.task_attempt = 1
    shown = asks(ctx, "live", "first")
    known = {shown["supervision_wake_id"]}
    for attempt in (2, 3):  # two workers lost one after another
        assert supervision.acknowledge_pending_wake(ctx, shown)
        task["_attempt"] = ctx.task_attempt = attempt
        assert recovery.prepare_handoff(tmp_path, task, cause=recovery.CAUSE_WORKER_CRASH,
                                        old_attempt=attempt - 1, new_attempt=attempt)
        shown, again = [recovery.adopt_handoff(ctx, task)["wake"] for _cold_return in range(2)]
        assert shown == again and shown["replayed_after_worker_loss"] and shown["supervision_wake_id"] not in known
        assert shown["pending_interactions"] == [{"interaction_id": "first"}]
        known.add(shown["supervision_wake_id"])
    assert supervision.acknowledge_pending_wake(ctx, shown)
    assert "wake" not in recovery.adopt_handoff(ctx, task)
    assert write_owner_message(tmp_path, "owner_hurry", "root", msg_id="hurry", kind=KIND_HURRY)
    own = asks(ctx, "live", "second")
    assert own["wake_events"] and recovery.adopt_handoff(ctx, task)["wake"] == own


def test_a_plural_startup_receipt_records_a_question_one_runs_wake_shows_of_another(tmp_path, monkeypatch):
    """#2992: a wake published for a quiet run lists its sibling's question. Each holder of the receipt carries its own
    wake, so a question shown there wakes nobody again; a wake the record does not owe marks nothing, and the sibling's
    next question still wakes its nanny."""
    from ouroboros import model_sleep
    from ouroboros.subagent_bootstrap import _adopt_recovery_handoff, append_startup_receipt
    from ouroboros.working_checkpoint import flush_content_acks
    from tests._run_wait_shared import _asks, _nanny

    monkeypatch.setattr(supervision, "_loop_gateway", lambda _entry: None)
    (task, _ctx), (ctx, _limit) = task_and_context(tmp_path), _nanny(tmp_path, "root")
    task["_working_recovery"] = {}
    for run_id in ("asking", "quiet"):
        add_holder(tmp_path, task, run_id)
    _asks(tmp_path, "asking", "q1")
    wake = json.loads(wake_now(ctx, "quiet", lambda *_a: json.dumps({
        "status": "no_progress", "run_id": "quiet", "last_seq": 1}), woke_by="run_question:asking").text)
    assert [row["run_id"] for row in wake["questions"]] == ["asking"]
    assert reserve(tmp_path, task, worker_id=11, exitcode=1)
    ctx.task_attempt, messages = 2, []

    def woken():
        return model_sleep.wake_reason(ctx, {"runs": ["quiet"]})

    supervision.stage_pending_wake_exposure(
        ctx, {"recovery": {"holders": [{"wake": {**wake, "supervision_wake_id": "another"}}]}})
    assert woken() == "run_question:asking"
    append_startup_receipt(ctx, messages, _adopt_recovery_handoff(ctx, task))
    assert '"q1"' in messages[0]["content"] and ctx._sleep_interaction_seen == {"asking": ["q1"]} and not woken()
    flush_content_acks(ctx)
    assert supervision._load_state(ctx, "quiet")["pending_wake"] == {}
    _asks(tmp_path, "asking", "q2")
    assert woken() == "run_question:asking"


def _pooled_bootstrap(root, task, result):
    from multiprocessing import parent_process

    from ouroboros.subagent_bootstrap import bootstrap_before_context

    _, ctx = task_and_context(root)
    ctx.task_metadata = task
    result.send((os.getpid(), parent_process().pid, json.loads(bootstrap_before_context(ctx, task, None))))
    result.close()


def test_pooled_successor_bootstraps_the_reserved_wake(tmp_path, monkeypatch):
    from multiprocessing import get_context

    monkeypatch.setattr(supervision, "_loop_gateway", lambda _entry: None)
    task, ctx = task_and_context(tmp_path)
    task["_working_recovery"] = {}
    add_holder(tmp_path, task, "live")
    old = SimpleNamespace(**{**vars(ctx), "task_attempt": 1})
    first = asks(old, "live", "first")
    assert supervision.acknowledge_pending_wake(old, first)
    assert custody.emit(tmp_path, custody.SETTLED, {"task_id": "root", "run_id": "live", "state": "succeeded"})
    row = reserve(tmp_path, task, worker_id=11, exitcode=1)
    assert row["supervisor_pid"] == os.getpid()
    monkeypatch.setenv(recovery._RECEIVER_ENV, recovery._PROCESS_GENERATION)
    pool = get_context("spawn")
    recv, send = pool.Pipe(duplex=False)
    with recv, send:
        worker = pool.Process(target=_pooled_bootstrap, args=(tmp_path, task, send))
        worker.start()
        send.close()
        try:
            assert recv.poll(20), "the supervised wake never reached bootstrap"
            child_pid, parent_pid, notice = recv.recv()
            worker.join(10)
            assert worker.exitcode == 0
        finally:
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
                if worker.is_alive():
                    worker.kill()
                    worker.join(5)
    assert child_pid != parent_pid == row["supervisor_pid"]
    receipt = notice["recovery"]
    assert receipt["status"] == "adopted" and receipt["run_id"] == "live"
    delivered = notice["wake"]
    assert delivered["pending_interactions"] == first["pending_interactions"]
    assert delivered["replayed_after_worker_loss"] and delivered["supervision_wake_id"] != first["supervision_wake_id"]
    assert supervision.acknowledge_pending_wake(ctx, delivered)
    assert supervision._replay(ctx, ["live"])[0] is None


@pytest.mark.parametrize("fence", ["foreign_generation", "foreign_parent", "legacy_pool", "stopped", "revoked"])
def test_worker_bootstrap_does_not_return_a_wake_outside_its_crash_handoff(tmp_path, monkeypatch, fence):
    import multiprocessing

    from ouroboros.cancel_intents import request_cancel
    from ouroboros.subagent_bootstrap import bootstrap_before_context

    monkeypatch.setattr(supervision, "_loop_gateway", lambda _entry: None)
    task, ctx = task_and_context(tmp_path)
    task["_working_recovery"] = {}
    add_holder(tmp_path, task, "live")
    first = asks(SimpleNamespace(**{**vars(ctx), "task_attempt": 1}), "live", "first")
    assert custody.emit(tmp_path, custody.SETTLED, {"task_id": "root", "run_id": "live", "state": "succeeded"})
    row = reserve(tmp_path, task, exitcode=1)
    if fence == "legacy_pool":
        row.pop("generation", None)
        recovery._write(tmp_path, row)
    if fence != "revoked":
        monkeypatch.setattr(multiprocessing, "parent_process", lambda: SimpleNamespace(
            pid=row["supervisor_pid"] + (fence == "foreign_parent")))
    monkeypatch.setenv(recovery._RECEIVER_ENV, {
        "foreign_generation": "other-generation", "revoked": "-",
    }.get(fence, recovery._PROCESS_GENERATION))
    if fence == "stopped":
        assert request_cancel(tmp_path, task["id"], reason="Stop before worker bootstrap", source="test")
    receipt = json.loads(bootstrap_before_context(ctx, task, None))["recovery"]
    assert receipt["status"] == "recovery_required"
    assert receipt["reason"] == ("work_stopped" if fence == "stopped" else "successor_generation_mismatch")
    assert "wake" not in receipt
    pending = supervision.supervision_checkpoint(ctx)["runs"]["live"]["pending_wake"]
    assert pending["wake_id"] == first["supervision_wake_id"]


def test_a_return_retires_an_old_control_only_wake_from_storage_and_the_next_handoff(tmp_path, monkeypatch):
    from ouroboros.owner_mailbox import KIND_HURRY, write_owner_message
    from ouroboros.subagent_bootstrap import bootstrap_before_context

    monkeypatch.setattr(supervision, "_loop_gateway", lambda _entry: None)
    task, ctx = task_and_context(tmp_path)
    task["_working_recovery"] = {}
    old = SimpleNamespace(**{**vars(ctx), "task_attempt": 1})
    add_holder(tmp_path, task, "quiet")
    assert write_owner_message(tmp_path, "owner_hurry", "root", msg_id="hurry", kind=KIND_HURRY)
    quiet = json.loads(wake_now(old, "quiet", lambda *_a: json.dumps({
        "status": "no_progress", "run_id": "quiet", "last_seq": 1})).text)
    assert [event["kind"] for event in quiet["wake_events"]] == [KIND_HURRY]
    add_holder(tmp_path, task, "question")
    question = asks(old, "question", "keep this question")
    assert reserve_restart(tmp_path, task)
    receipt = json.loads(bootstrap_before_context(ctx, task, None))["recovery"]
    assert {row["run_id"]: row["status"] for row in receipt["holders"]} == {
        "quiet": "adopted", "question": "adopted"}
    record = supervision.supervision_checkpoint(ctx)["runs"]
    assert record["quiet"]["pending_wake"] == {}
    assert record["question"]["pending_wake"]["wake_id"] == question["supervision_wake_id"]
    task["_attempt"] = 3
    successor = recovery.prepare_handoff(tmp_path, task, cause=recovery.CAUSE_WORKER_CRASH,
                                         old_attempt=2, new_attempt=3, exitcode=1)
    assert {row["run_id"]: bool(row["pending_wake"]) for row in successor["holders"]} == {
        "quiet": False, "question": True}


def test_a_return_takes_back_a_reserved_provider_hold_only_for_a_lost_record(tmp_path):
    task, ctx = task_and_context(tmp_path)
    task["_working_recovery"] = {}
    add_holder(tmp_path, task, "live")
    supervision.write_unknown_hold(ctx, "live", {"run_id": "live"})
    reserve(tmp_path, task)

    def hold_after_return():
        assert recovery.adopt_handoff(ctx, task)["status"] == "adopted"
        return supervision.read_unknown_hold(ctx)

    assert hold_after_return() == {"run_id": "live"}
    supervision.clear_unknown_hold(ctx)
    assert hold_after_return() == {}, "it ended after the reservation"
    supervision._state_path(ctx).unlink()
    assert hold_after_return() == {"run_id": "live"}


def reserve_restart(root, task):
    """A planned restart's reservation, its old server's exit already proved."""
    row = reserve(root, task, cause=recovery.CAUSE_PLANNED_SELF_RESTART, restart_transaction_id="tx")
    recovery._write_restart_transaction(root, {"transaction_id": "tx", "status": "normal_exit_acknowledged",
        "supervisor_pid": os.getpid(), "exit_code": 42, "task_ids": ["root"]})
    return row


@pytest.mark.parametrize("control", [False, True], ids=["plain", "loop_control"])
@pytest.mark.parametrize("meanwhile", ["taken", "taken_and_next", "next", "lost"])
def test_a_return_shows_what_the_record_owes_once_it_holds_the_lock(tmp_path, monkeypatch, meanwhile, control):
    """While a return waits for the record's lock, another writer can take the wake it is about to show or publish the
    next one, and the file itself can be lost. What the return shows, what it saves and what the record owes come from
    one read under that lock: a taken wake is neither shown nor written back without its ended loop control, and
    neither another run's record nor a hold that ended is touched."""
    from ouroboros.owner_mailbox import KIND_HURRY, write_owner_message

    monkeypatch.setattr(supervision, "_loop_gateway", lambda _entry: None)
    monkeypatch.setattr("ouroboros.delegate_interactions._REPORTED_INTERACTIONS", {})
    task, ctx = task_and_context(tmp_path)
    task["_working_recovery"] = {}
    old = SimpleNamespace(**{**vars(ctx), "task_attempt": 1})
    add_holder(tmp_path, task, "live")
    first = asks(old, "live", "first")
    asks(old, "other", "kept")  # a run the handoff does not hold
    supervision.write_unknown_hold(old, "live", {"run_id": "live"})
    assert reserve_restart(tmp_path, task)["pending_wake"]["wake_id"] == first["supervision_wake_id"]
    supervision.clear_unknown_hold(old)
    assert supervision.acknowledge_pending_wake(old, first)
    if control:
        assert write_owner_message(tmp_path, "owner_hurry", "root", msg_id="hurry", kind=KIND_HURRY)
    second = asks(old, "live", "second")
    assert bool(second.get("wake_events")) is control
    if meanwhile == "next":
        assert supervision.acknowledge_pending_wake(old, second)
    owed = [first] if meanwhile == "lost" else []

    def others():
        if meanwhile == "lost":
            supervision._state_path(ctx).unlink()
        if meanwhile.startswith("taken"):
            assert supervision.acknowledge_pending_wake(old, second)
        if meanwhile.endswith("next"):
            owed.append(asks(old, "live", "next"))

    def after_others(*args, **kwargs):  # the return waits for the lock while ``others`` holds it
        monkeypatch.setattr(checkpoints, "custody", custody)
        others()
        return custody.actor_decision_lock(*args, **kwargs)

    kept = supervision.supervision_checkpoint(ctx)["runs"]["other"]
    monkeypatch.setattr(checkpoints, "custody", SimpleNamespace(actor_decision_lock=after_others))
    receipt = recovery.adopt_handoff(ctx, task)
    record, shown = supervision.supervision_checkpoint(ctx)["runs"], (owed or [{}])[0]
    live = record["live"]
    assert receipt["status"] == "adopted" and receipt.get("wake", {}) == shown
    assert (live.get("pending_wake") or {}).get("payload", {}) == shown
    assert live["status"] == ("wake_pending" if owed else "awake")
    assert supervision.read_unknown_hold(ctx) == ({"run_id": "live"} if meanwhile == "lost" else {})
    assert meanwhile == "lost" or record["other"] == kept


def test_a_wake_left_pending_beside_its_own_acknowledgement_is_owed_to_nobody(tmp_path, monkeypatch):
    """An older body put the reserved copy back over its acknowledgement: one wake ID both pending and last
    acknowledged. No wait and no return shows it again, reading changes no bytes, the next save clears it, and the
    other run's unread wake still comes. A lost transcript still repeats the taken wake once, under a new ID."""
    monkeypatch.setattr(supervision, "_loop_gateway", lambda _entry: None)
    monkeypatch.setattr("ouroboros.delegate_interactions._REPORTED_INTERACTIONS", {})
    task, ctx = task_and_context(tmp_path)
    task["_working_recovery"] = {}
    old = SimpleNamespace(**{**vars(ctx), "task_attempt": 1})
    for run_id in ("read", "unread"):
        add_holder(tmp_path, task, run_id)
    first, unread = asks(old, "read", "first"), asks(old, "unread", "kept")
    copies = {holder["run_id"]: holder["pending_wake"] for holder in reserve_restart(tmp_path, task)["holders"]}
    assert supervision.acknowledge_pending_wake(old, first)
    path = supervision._state_path(ctx)
    damaged = json.loads(path.read_text(encoding="utf-8"))
    damaged["runs"]["read"].update(status="wake_pending", pending_wake=copies["read"])
    path.write_text(json.dumps(damaged), encoding="utf-8")
    assert supervision._replay(ctx, ["read"])[0] is None
    assert path.read_text(encoding="utf-8") == json.dumps(damaged)
    singleton = {"schema": 1, "run_id": "read", **damaged["runs"]["read"]}
    assert checkpoints.run_view(singleton, "read")["pending_wake"] == {}
    for _cold_return in range(2):
        receipts = recovery.adopt_handoff(ctx, task)["holders"]
        assert {receipt["run_id"]: receipt.get("wake") for receipt in receipts} == {"read": None, "unread": unread}
    saved = json.loads(path.read_text(encoding="utf-8"))["runs"]
    assert (saved["read"]["status"], saved["read"]["pending_wake"]) == ("awake", {})
    assert saved["read"]["last_acknowledged_wake"]["wake_id"] == first["supervision_wake_id"]
    assert saved["unread"]["pending_wake"]["wake_id"] == unread["supervision_wake_id"]
    path.write_text(json.dumps(damaged), encoding="utf-8")
    replay = next(holder["pending_wake"] for holder in reserve(tmp_path, task)["holders"] if holder["run_id"] == "read")
    assert replay.get("replayed_wake_id") == first["supervision_wake_id"] != replay["wake_id"], "its transcript died"


def test_wrong_holder_proof_does_not_adopt_it_or_discard_its_sibling(tmp_path):
    task, ctx = task_and_context(tmp_path)
    task["_working_recovery"] = {}
    add_holder(tmp_path, task, "a")
    add_holder(tmp_path, task, "b")
    row = reserve(tmp_path, task)
    row["holders"][0]["execution_root"] = "/wrong-binding"
    recovery._write(tmp_path, row)
    result = recovery.adopt_handoff(ctx, task)
    assert [h["status"] for h in result["holders"]] == ["refused", "adopted"]
    assert len(custody.open_runs(tmp_path)) == 2


def test_pending_replays_use_each_invocations_original_binding(tmp_path, monkeypatch):
    from ouroboros.delegate_shared import delegate_result

    task, ctx = task_and_context(tmp_path)
    for name in ("a", "b"):
        add_holder(tmp_path, task, name, pending=True)
    reserve(tmp_path, task)
    posts = []

    def replay(_ctx, prompt, spec):
        invocation = custody.invocation_record(tmp_path, spec["retry_of"])
        assert prompt == invocation["request"]["prompt"]
        posts.append((spec["retry_of"], invocation["selected_subagent_id"], prompt))
        run_id = spec["retry_of"].removeprefix("inv-")
        assert custody.record_started(tmp_path, custody.RunCustody(task_id="root", run_id=run_id,
            invocation_id=spec["retry_of"], route_id="codex", **{key: invocation.get(key, "") for key in (
                "selected_subagent_id", "config_fingerprint", "work_order_fingerprint", "authority_fingerprint")}))
        return delegate_result({"status": "started", "run_id": run_id})

    monkeypatch.setattr("ouroboros.tools.delegate.exact_start", replay)
    monkeypatch.setattr(recovery, "_run_probe_error", lambda *_a: "")
    result = recovery.adopt_handoff(ctx, task)
    assert all(h["status"] == "adopted" for h in result["holders"])
    assert posts == [("inv-a", "row-a", "assignment a"), ("inv-b", "row-b", "assignment b")]


def test_orphan_protection_names_handles_instead_of_every_run_of_the_task(tmp_path, monkeypatch):
    from ouroboros import delegate_custody_reconcile as reconcile

    task, _ctx = task_and_context(tmp_path)
    add_holder(tmp_path, task, "kept")
    add_holder(tmp_path, task, "pending", pending=True)
    reserve(tmp_path, task)
    add_holder(tmp_path, task, "unreserved")
    seen = []
    monkeypatch.setattr(reconcile, "_reconcile_each", lambda _root, runs, _factory, **kwargs:
                        seen.extend(run.run_id for run in runs) or [])
    reconcile.reconcile_orphaned_runs(tmp_path, running_task_ids=set(), recoverable_handles=recovery.recoverable_handles(tmp_path))
    assert seen == ["unreserved"]


@pytest.mark.parametrize("bad", [None, "birth", "handle"])
def test_windows_generation_proof_applies_to_each_holder(tmp_path, monkeypatch, bad):
    from ouroboros import platform_layer
    from ouroboros.delegate_restart_records import active_path

    task, _ctx = task_and_context(tmp_path)
    task["_working_recovery"] = {}
    for name in ("a", "b"):
        add_holder(tmp_path, task, name)
    row = reserve(tmp_path, task, cause=recovery.CAUSE_PLANNED_SELF_RESTART, restart_transaction_id="tx")
    pid = os.getpid()
    tx = {"schema": 1, "transaction_id": "tx", "status": "prepared", "expected_exit_code": 42,
          "supervisor_pid": pid, "supervisor_birth": "parent", "successor_pid": pid,
          "successor_birth": "child", "task_ids": ["root"], "prepared_at": "stable"}
    recovery._write_restart_transaction(tmp_path, tx)
    recovery._write_restart_transaction(tmp_path, {"transaction_id": "active", **{k: tx[k] for k in (
        "supervisor_pid", "prepared_at")}})
    # The active locator names the transaction, not itself.
    active_path(tmp_path).write_text(json.dumps({
        "transaction_id": "tx", "supervisor_pid": pid, "prepared_at": "stable"}))
    monkeypatch.setattr(recovery, "IS_WINDOWS", True)
    monkeypatch.setattr(platform_layer, "process_start_time", lambda _pid: "child")
    parent = {} if bad == "handle" else {"pid": pid, "birth": "wrong" if bad == "birth" else "parent",
                                        "exit_code": 1 if bad == "exit" else 42}
    monkeypatch.setattr(recovery, "observe_restart_parent", lambda: parent)
    monkeypatch.setenv(recovery.PLANNED_RESTART_TRANSACTION_ENV, "tx")
    monkeypatch.setattr(recovery, "veto_handoff", lambda _root, _tid, reason, **_kw: {"reason": reason})
    recovery.receive_restart_return(tmp_path)
    kept = recovery.pre_adopt_planned_handoffs(tmp_path, [task])
    assert kept == ({"root"} if bad is None else set())
    if bad is None:
        assert all(h["status"] == "pre_adopted" for h in recovery._read(tmp_path, "root")["holders"])
    assert len(row["holders"]) == 2


def test_handoff_migration_reads_without_effect_and_preserves_unknown(tmp_path):
    task, ctx = task_and_context(tmp_path)
    add_holder(tmp_path, task, "old")
    row = reserve(tmp_path, task)
    legacy = {**{k: v for k, v in row.items() if k not in {"holders", "_single_base"}}, "schema": 1}
    path = recovery._path(tmp_path, "root")
    path.write_text(json.dumps(legacy))
    original = path.read_bytes()
    migrated = recovery._read(tmp_path, "root")
    assert migrated["schema"] == 2 and len(migrated["holders"]) == 1
    assert path.read_bytes() == original
    recovery._write(tmp_path, migrated)
    assert json.loads(path.read_text())["schema"] == 2
    path.write_text('{"schema":2,"holders":null}')
    assert recovery.adopt_handoff(ctx, task)["reason"] == "handoff_unreadable"


@pytest.mark.parametrize(("planned", "fault"), [(False, "unreadable_fate"), (True, "foreign_binding")])
def test_unknown_old_pending_holder_preserves_its_valid_sleeping_sibling(tmp_path, monkeypatch, fault, planned):
    task, ctx = task_and_context(tmp_path)
    task["_working_recovery"] = {}
    add_holder(tmp_path, task, "old", pending=True)
    reserve(tmp_path, task)
    assert recovery.adopt_handoff(ctx, task)["status"] == "adopted"
    assert custody.emit(tmp_path, custody.START_FAILED, {"task_id": "root", "invocation_id": "inv-old", "definite": True})
    if fault == "foreign_binding":
        row = recovery._read(tmp_path, "root")
        row["holders"][0]["snapshot_id"] = "foreign"
        recovery._write(tmp_path, row)
    else:
        monkeypatch.setattr(custody, "invocation_record", lambda *_a, **_k: (_ for _ in ()).throw(OSError("unreadable fate")))
    add_holder(tmp_path, task, "current")
    state = supervision._load_state(ctx, "current")
    state.update(status="sleeping", journal_cursor=23)
    supervision._save_state(ctx, state)
    monkeypatch.setattr(recovery, "reconcile_unrecoverable_task", lambda *_a: pytest.fail("sibling discarded"))
    if planned:
        assert recovery.prepare_planned_restart_handoffs(tmp_path, {"root": {"task": task, "attempt": 2}},
                                                         restart_transaction_id="tx") == {"root"}
    else:
        assert recovery.prepare_worker_crash_handoff(tmp_path, task, old_attempt=2, new_attempt=3, worker_id=1, exitcode=1)
    holders = recovery._read(tmp_path, "root")["holders"]
    assert len(holders) == 2
    assert next(h for h in holders if h.get("pending_invocation_id") == "inv-old")["status"] == "deferred"
    current = next(h for h in holders if h.get("run_id") == "current")
    assert current["status"] == "reserved" and current["journal_cursor"] == 23
