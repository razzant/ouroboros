"""A held queued task reads as held wherever the mind decides to wait for it.

Real owner Pause, exact park, root-only Resume, dispatch and consumption, Q9 selection through
``resume_child_task`` and the supervisor's handler, and the real readers (``get_task_result``,
``peek_task``, ``wait_task``/``wait_tasks``, ``await_messages``); only cognition and the worker
inbox are stubbed. The stored status stays ``scheduled``: queue membership is not permission to
run, so the census's reading of the row (``work_stop.task_current_stop``) rides beside it.
"""
from __future__ import annotations

import datetime as _dt
import json
import time
from collections import Counter
from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import _install_queue, _loop_ctx
from tests._restart_saved_work_helpers import _start_record, _stop_and_boot, prepare_split_drive, restore_ready_queue
from tests.test_budget_pause_holds import _idle_worker
from tests.test_budget_pause_lineage_restore import _consume
from tests.test_model_sleep import _ctx
from tests.test_owner_pause import _live_tree, _owner_park
from tests.worker_pool_support import affirm_ready



def _held_tree(tmp_path, monkeypatch):
    """The whole tree paused, its running child parked exactly, then the root alone resumed and consumed."""
    from ouroboros import budget_pause
    from ouroboros.task_results import STATUS_RUNNING, STATUS_SCHEDULED, write_task_result
    from supervisor.events_budget import install_exact_budget_pause
    from supervisor.owner_pause_control import request_owner_pause

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **k: 5.0)
    _live_tree(tmp_path, workers)
    born = _dt.datetime.now(tz=_dt.timezone.utc) - _dt.timedelta(seconds=2)
    for offset, (task_id, status) in enumerate((("child-run", STATUS_RUNNING), ("child-new", STATUS_SCHEDULED))):
        # A scheduled child's own row names its lineage, as schedule_subagent writes it. Each is born at its own
        # instant, as a mind's scheduled children are: readers order children by (ts, task_id), and two rows
        # written in one clock tick (about 15.6 ms on Windows before Python 3.13) would tie and read by task_id.
        write_task_result(tmp_path, task_id, status, chat_id=0, parent_task_id="root-1", root_task_id="root-1",
                          delegation_role="subagent", ts=(born + _dt.timedelta(seconds=offset)).isoformat())
    assert request_owner_pause("root-1", request_id="tree-pause")["ok"]
    sup = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING=workers.RUNNING, PENDING=workers.PENDING,
                          WORKERS=workers.WORKERS, sort_pending=queue.sort_pending,
                          persist_queue_snapshot=queue.persist_queue_snapshot, bridge=None)
    for task_id in ("child-run", "root-1"):
        pause = _owner_park(tmp_path, monkeypatch, task_id, [])
        install_exact_budget_pause(sup, task_id, budget_pause.exact_pause_marker(pause)["checkpoint"])
    assert queue.resume_budget_paused_task("root-1")["ok"]
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["root-1"], "root-only Resume selects no child"
    meta = workers.RUNNING["root-1"]
    ctx, limit = _loop_ctx(tmp_path, "root-1", attempt=meta["attempt"])
    _consume(monkeypatch, ctx, limit, meta["task"]["_budget_pause_resume"])
    assert queue.persist_queue_snapshot(reason="root-resumed")
    return SimpleNamespace(queue=queue, workers=workers, sent=sent, sup=sup)


def _drain(ctx, tmp_path):
    """The root's own round top read its mail (the Pause's control) into its transcript and acknowledged it,
    as its loop does; no cognition runs."""
    from ouroboros.owner_mailbox import acknowledge_transcript_entry, drain_owner_entries

    for entry in drain_owner_entries(tmp_path, ctx.task_id, set(), 1):
        assert acknowledge_transcript_entry(tmp_path, ctx.task_id, entry)
        if entry.get("msg_id"):
            ctx._loop_mailbox_seen_ids.add(entry["msg_id"])
    return ctx


def _source_sha(tmp_path, row):
    import hashlib

    from ouroboros.artifacts import read_actor_source_bytes

    return hashlib.sha256(read_actor_source_bytes(tmp_path, "child-run", row["source_ref"])).hexdigest()


def _bridge(tree, outcomes):
    return SimpleNamespace(**{**vars(tree.sup), "bridge": SimpleNamespace(push_log=outcomes.append)})


def _read(tmp_path, task_id):
    from ouroboros.task_status import load_effective_task_result

    return load_effective_task_result(tmp_path, task_id, materialize_artifacts=False)


def _outcome(text):
    return json.loads(text.split("[SUBTASK_OUTCOME]\n", 1)[1].split("\n[/SUBTASK_OUTCOME]", 1)[0])


def _deliver(ctx, text):
    """The loop's delivery of one complete view (``process_tool_results``) acknowledges the holds it shows."""
    from ouroboros.model_sleep import acknowledge_hold_delivery

    acknowledge_hold_delivery(ctx, text)
    ctx._held_dependencies_pending = []


def _published(ctx):
    """The text of the result a reader published, whose meta flags the holds it shows."""
    from ouroboros.model_sleep import HOLD_NOTICE
    from ouroboros.tools.tool_result import _TOOL_RESULT_ATTR

    result = getattr(ctx, _TOOL_RESULT_ATTR)
    assert result.meta[HOLD_NOTICE] is True, "bounded: one flag, whatever the wait set's size"
    return result.text


def _root_ctx(tmp_path, task_id="root-1"):
    from ouroboros.tools.tool_result import _TOOL_RESULT_ATTR

    ctx = _ctx(tmp_path, task_id, root="root-1")
    setattr(ctx, _TOOL_RESULT_ATTR, None)  # the registry's sidecar slot for published results
    return _drain(ctx, tmp_path)


@pytest.mark.parametrize(("reader", "kind"), [
    ("ouroboros.launch_custody.unsettled_rows", "process_custody_unreadable"),
    ("ouroboros.owner_pause.tree_model_custody", "attempt_custody_unreadable"),
    ("ouroboros.delegate_custody_current.tree_task_ids", "tree_census_unreadable"),
])
def test_selected_child_waits_for_unattributed_custody(tmp_path, monkeypatch, reader, kind):
    from ouroboros import delegate_custody as custody
    from supervisor import tree_census
    from tests._owner_pause_ended_helpers import _pending, _resume

    tree = _held_tree(tmp_path, monkeypatch)
    _pending(tmp_path, "child-run", "lost")
    choice, = _resume("mind", selected="child-run")["acceptable_unknown"]

    def unreadable(*args, **kwargs):
        raise TimeoutError()

    with monkeypatch.context() as fault:
        tree_census.forget(tmp_path)
        fault.setattr(reader, unreadable)
        refusal = _resume("mind", [choice], selected="child-run")
        assert not refusal["ok"] and not refusal.get("acceptable_unknown")
        assert any(b["kind"] == kind for b in refusal["blockers"])
        assert not custody.invocation_record(tmp_path, "lost").get("resume_decisions")
        assert not any(row.get("_budget_pause_resume") for row in tree.workers.PENDING)
    assert _resume("mind", [choice], selected="child-run")["ok"]


def test_selected_child_can_pass_a_known_sibling_but_not_an_unattributed_launch(tmp_path, monkeypatch):
    from ouroboros import delegate_custody as custody
    from ouroboros import launch_custody
    from tests._owner_pause_ended_helpers import _pending, _resume

    _held_tree(tmp_path, monkeypatch)
    _pending(tmp_path, "child-run", "lost")
    choice, = _resume("mind", selected="child-run")["acceptable_unknown"]
    sibling = {"pid": 7, "owner_task": "child-new"}
    view = launch_custody.LaunchCustody(True, [sibling], {}, set(), "", b"", [])
    monkeypatch.setattr(launch_custody, "unsettled_selection", lambda _root, rows, _view: [(r, "unknown") for r in rows])
    monkeypatch.setattr(launch_custody, "read_custody", lambda *_a, **_kw: view)
    # The sibling's legacy model attempt names its member, even if its consumer cannot be read.
    attempt = {"state": "unresolved", "task_id": "child-new", "local_answer_consumer_id": ["damaged"]}
    monkeypatch.setattr("ouroboros.owner_pause.tree_model_custody", lambda *_a: ({"child-new"}, [attempt]))
    with monkeypatch.context() as partial:
        partial.setattr(launch_custody, "read_custody", lambda *_a, **_kw: view._replace(blind="unattributed launch"))
        assert not _resume("mind", [choice], selected="child-run")["ok"]
        assert not custody.invocation_record(tmp_path, "lost").get("resume_decisions")
    assert _resume("mind", [choice], selected="child-run")["ok"]
    assert _read(tmp_path, "child-new")["current_stop"]["state"] == "held"


@pytest.mark.parametrize("first", ["activity", "answer"])
def test_first_child_start_choice_during_parent_answer_publication(tmp_path, monkeypatch, first):
    from ouroboros import delegate_accepted, delegate_custody, delegate_resume, utils
    from ouroboros.task_finalization import OWED_REGISTERED, register_final_answer_owed
    from supervisor import terminal_delivery
    from tests._delegated_transport_shared import Engine
    from tests._owner_pause_ended_helpers import REQUEST, _fence, _pending, _resume

    _held_tree(tmp_path, monkeypatch)
    _pending(tmp_path, "child-run", "lost")
    choice, = _resume("owner", selected="child-run")["acceptable_unknown"]
    ctx, limit = _loop_ctx(tmp_path, "root-1")
    ctx._selected_answer_context = delegate_resume.selected_answer_context(limit)
    publish = delegate_resume.answer_publication(ctx)
    assert _resume("owner", [choice], selected="child-run")["ok"]
    engine = Engine(tmp_path)
    job = engine.accept("lost", REQUEST)
    record = dict(delegate_custody.invocation_record(tmp_path, "lost"), invocation_id="lost")
    path, replace = terminal_delivery._registry_path(tmp_path), utils.replace_atomic

    def discover():
        with engine.gateway() as gateway:
            delegate_accepted.recover(tmp_path, gateway, record)

    def at_rename(src, dst, **kwargs):
        if dst == path and first == "activity":
            discover()
        written = replace(src, dst, **kwargs)
        if dst == path and first == "answer":
            discover()
        return written

    monkeypatch.setattr(utils, "replace_atomic", at_rename)
    task = {"id": "root-1", "root_task_id": "root-1"}
    answer = {"type": "send_message", "task_id": "root-1", "chat_id": 2, "text": "Ready before the choice."}
    if first == "activity":
        with pytest.raises(delegate_resume.AnswerHeld):
            register_final_answer_owed(task, answer, env_drive_root=tmp_path, publication=publish)
        assert not terminal_delivery.pending_deliveries(tmp_path, strict=True)
    else:
        assert register_final_answer_owed(task, answer, env_drive_root=tmp_path, publication=publish) == OWED_REGISTERED
        [owed] = terminal_delivery.pending_deliveries(tmp_path, strict=True)
        assert owed["text"] == answer["text"]
    assert _fence(tmp_path)["active_delegated_start"]["run_id"] == engine.commands[job]["run"]
    assert not engine.creates and not engine.cancels


def test_parent_selects_a_lost_child_start_from_its_own_addressed_refusal(tmp_path, monkeypatch):
    from ouroboros import delegate_custody as custody
    from ouroboros.owner_mailbox import deliver_task_message, drain_owner_entries
    from ouroboros.tools import join_ledger
    from supervisor.events_budget import _handle_budget_resume_child
    from tests._owner_pause_ended_helpers import REASON, _pending

    tree = _held_tree(tmp_path, monkeypatch)
    _pending(tmp_path, "child-run", "lost")
    parent = _root_ctx(tmp_path)
    private = tmp_path / "parent-drive"
    parent.drive_root = private
    tree.workers.RUNNING[parent.task_id]["task"]["child_drive_root"] = str(private)
    events = []
    parent.event_queue = SimpleNamespace(put_nowait=events.append)
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_: None)
    bridge = _bridge(tree, [])
    requests = []

    def request(choices=None):
        reply = join_ledger._resume_child_task(parent, "child-run", reason=REASON, accept_unknown=choices)
        assert "Resume requested" in reply
        event = events.pop()
        requests.append(event["request_id"])
        _handle_budget_resume_child(event, bridge)

    request()
    message, = drain_owner_entries(private, parent.task_id, set(), parent.task_attempt)
    transcript = []
    deliver_task_message(message, parent.task_id, None, transcript.append)
    assert message["text"] in transcript[0]
    outcome = json.loads(message["text"])
    assert message["provenance"] == "system" and outcome["requested_by"] == parent.task_id
    assert outcome["task_id"] == "child-run" and not outcome["ok"]
    choice, = outcome["acceptable_unknown"]
    with monkeypatch.context() as changed:
        changed.setattr("ouroboros.launch_custody.unsettled_rows", lambda *_a, **_kw: [({"owner_task": "child-run"}, "live")])
        request([choice])
        assert not custody.invocation_record(tmp_path, "lost").get("resume_decisions")
    request([choice])
    assert [row["id"] for row in tree.workers.PENDING if row.get("_budget_pause_resume")] == ["child-run"]
    decision = custody.invocation_record(tmp_path, "lost")["resume_decisions"]["child-run"]
    assert (decision["by"]["task_id"], decision["choice_id"]) == (parent.task_id, choice)
    from ouroboros.work_stop import read_child_resume_outcome, read_resume_attempt

    assert read_resume_attempt(tmp_path, "child-run")["request_id"] == requests[-1]
    first = read_child_resume_outcome(tmp_path, parent.task_id, "child-run", requests[0])
    final = read_child_resume_outcome(tmp_path, parent.task_id, "child-run", requests[-1])
    assert first["ok"] is False and first["answer"]["error"] == outcome["error"]
    assert final["ok"] is True
    assert not read_child_resume_outcome(tmp_path, "foreign", "child-run", requests[-1])


def test_root_only_resume_shows_each_retained_child_held_with_its_request_door(tmp_path, monkeypatch):
    from ouroboros import budget_pause
    from ouroboros.tools.control_task_results import _get_task_result, _wait_for_task, _wait_for_tasks
    from ouroboros.tools.join_ledger import _peek_task

    _held_tree(tmp_path, monkeypatch)
    before = budget_pause.budget_pause_row(tmp_path, "child-run")
    assert before["state"] == "paused" and _source_sha(tmp_path, before) == before["source_ref"]["sha256"]
    exact, never_started = _read(tmp_path, "child-run"), _read(tmp_path, "child-new")
    for row, release_code in ((exact, "awaiting_selection"), (never_started, "awaiting_selection")):
        assert row["status"] == "scheduled", "the queue row stays where it is"
        stop = row["current_stop"]
        assert (stop["state"], stop["cause"], stop["scope"], stop["code"], stop["release"]) == (
            "held", "awaiting_selection", "member", release_code, "mind")
        assert row["execution_observation"]["dispatch"] == "held"
        assert row["execution_observation"]["reason"] == "queue_ownership", "custody stays custody"
    assert exact["current_stop"]["identity"] != never_started["current_stop"]["identity"]

    root = _root_ctx(tmp_path)
    full = _outcome(_get_task_result(root, "child-run"))["current_stop"]
    assert full["door"] == "resume_child_task" and full["state"] == "held"
    sha = _get_task_result(root, "child-run").split("child_result_sha256=", 1)[1].split("\n", 1)[0]
    unchanged = _get_task_result(root, "child-run", known_result_sha256=sha)
    assert "result_unchanged" in unchanged and _outcome(unchanged)["current_stop"] == full
    for view in ("answer", "summary", "evidence"):
        assert json.loads(_get_task_result(root, "child-run", view=view))["current_stop"] == full, view
    peeked = _peek_task(root, "child-run")
    assert '"door": "resume_child_task"' in peeked and "[scheduled]" in peeked
    # Another tree's reader sees the stop, never a door that is not its own to request.
    assert "door" not in _outcome(_get_task_result(_ctx(tmp_path, "peer-root", root="peer-root"), "child-run"))[
        "current_stop"]

    waited = json.loads(_wait_for_tasks(root, ["child-run", "child-new"], timeout_sec=0))
    assert waited["early_return"]["reason"] == "dependency_held"
    assert sorted(row["task_id"] for row in waited["early_return"]["held"]) == ["child-new", "child-run"]
    assert waited["live_child_status"] == {"child-run": "held", "child-new": "held"}
    assert waited["tasks"]["child-run"]["current_stop"]["door"] == "resume_child_task"
    _deliver(root, _published(root))
    again = json.loads(_wait_for_tasks(root, ["child-run", "child-new"], timeout_sec=0))
    assert "early_return" not in again, "a hold already shown is waited on like any other state"
    assert again["live_child_status"] == {"child-run": "held", "child-new": "held"}

    single = _wait_for_task(_root_ctx(tmp_path), "child-run", timeout_sec=0)
    assert single.startswith("Task wait returned to show a held dependency") and "[HELD_DEPENDENCY]" in single
    # The sibling advice no longer counts a held child among those that will finish.
    assert "Other held children (1): child-new." in single and "current_stop or project_admission_hold" in single
    assert "still running/scheduled" not in single
    # Reading, waiting and being shown changed no saved point, source byte or task identity.
    assert budget_pause.budget_pause_row(tmp_path, "child-run") == before
    assert _source_sha(tmp_path, before) == before["source_ref"]["sha256"]


def test_archive_source_custody_is_not_a_running_attempt(tmp_path, monkeypatch):
    """#3814: while the archive that holds its saved work cannot answer, the queue owns a successor row and waits for
    the bytes: custody, not a running attempt, a stop or an orphan. A read decided against it holds the same row,
    typed; with no row nobody owns it. Each reads as its own state beside the stale ``running`` mirror, and an
    older real stop keeps its own words. Fictional rows, the ordinary readers; no worker, Resume or reaper runs."""
    import time

    from ouroboros.task_custody import attempt_basis
    from ouroboros.task_results import STATUS_RUNNING, load_task_result, write_task_result
    from ouroboros.task_status import _still_orphan_at_write, task_has_live_queue_ownership
    from ouroboros.tools.control_task_results import _get_task_result
    from ouroboros.work_stop import stop_presentation
    from supervisor.restart_retention import settling_row

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    write_task_result(tmp_path, "archive-job", STATUS_RUNNING, chat_id=42)  # what the earlier attempt left behind
    mirror = load_task_result(tmp_path, "archive-job")
    reader = _ctx(tmp_path, "peer-root", root="peer-root")
    base = {"id": "archive-job", "type": "task", "root_task_id": "archive-job", "chat_id": 42}
    digest = "a" * 64
    pause = {"pause_id": "p1", "task_attempt": 1, "state": "pausing", "reason": "budget", "source_ref": None}
    settling = settling_row(base, 1, pause, pause_source="restart_during_pausing", observed_at=time.time())
    successor = {**base, "_attempt": 2, "_working_recovery": {"pending_rolling_sha256": digest}}
    refused = {**base, "_attempt": 2, "_working_recovery": {"unavailable_rolling_sha256": digest, "refusal": {
        "reason": "dispatch_outcome_unknown", "refusal_basis": "saved_work_unverified"}}}

    def custody(observed):
        return tuple(observed.get(key) for key in ("kind", "state", "reason", "dispatch"))

    def read(*rows):
        """The effective result and the mind's short ``get_task_result`` over one fresh queue snapshot."""
        workers.PENDING[:] = list(rows)
        assert queue.persist_queue_snapshot(reason="archive-custody")
        effective = _read(tmp_path, "archive-job")
        short = json.loads(_get_task_result(reader, "archive-job", view="summary"))
        assert custody(short["execution_observation"]) == custody(effective["execution_observation"])
        assert short.get("current_stop", {}) == (effective.get("current_stop") or {})
        return effective

    def orphan_write():
        """The reaper's terminal write, decided before this snapshot, asked again under the row lock."""
        applied, fields = [], {"reason_code": "orphaned_running_after_worker_restart"}
        basis = (attempt_basis(mirror), mirror.get("updated_at"))
        return _still_orphan_at_write(tmp_path, "archive-job", basis, applied, mirror, fields), applied

    for row, code in ((settling, "pause_source_settling"), (successor, "archive_recovery")):
        waiting = read(row)  # the queue owns the row and waits for its saved work: custody, with nobody executing it
        assert waiting["status"] == "scheduled" and waiting["current_stop"] == {}, "waiting is not a stop"
        assert custody(waiting["execution_observation"]) == ("pooled", "waiting", "archive_recovery", "waiting")
        assert task_has_live_queue_ownership(tmp_path, "archive-job") is False, "custody is not a RUNNING attempt"
        assert orphan_write() == (None, []), "a fresh PENDING row keeps the stale mirror from being finished"
        view = stop_presentation(row)
        assert (view["reason"]["code"], view["waiting"], view["release"], view["resumable"]) == (
            code, True, "none", False), "no Resume is offered before the source is read"

    # An independent Project hold still bars dispatch while the same row waits for its archive.
    both = read({**successor, "_project_admission_restore_hold": {"reason": "project_dispatch_unconfirmed"}})
    assert both["project_admission_hold"]["reason"] == "project_dispatch_unconfirmed"
    assert custody(both["execution_observation"]) == ("pooled", "waiting", "archive_recovery", "held")

    held = read(refused)  # the owed read ended without a source: one typed hold, said by the existing stop reader
    assert held["status"] == "scheduled"
    assert custody(held["execution_observation"]) == ("pooled", "held", "archive_recovery_held", "held")
    assert (held["current_stop"]["state"], held["current_stop"]["code"], held["current_stop"]["release"]) == (
        "held", "saved_work_unverified", "mind")
    assert orphan_write() == (None, []), "held custody is still the queue's"
    view = stop_presentation(refused)
    assert (view["reason"]["code"], view["waiting"], view["release"]) == ("saved_work_unverified", False, "resume")

    # R5: a frozen source whose verification finally refused it, as the duty holds it (``freeze_pending_checkpoints``):
    # the request says the same held custody the work list says, never an active queue ownership.
    from supervisor.events_budget import hold_budget_row
    verified = {**base, "_attempt": 2, "_working_recovery": {"source_kind": "working", "source_task_id": "archive-job",
                                                             "from_attempt": 1, "source_ref": {"sha256": digest}}}
    hold_budget_row(verified, reason="dispatch_outcome_unknown", extra={"refusal_basis": "resume_evidence_unavailable"})
    frozen = read(verified)
    assert frozen["status"] == "scheduled"
    assert custody(frozen["execution_observation"]) == ("pooled", "held", "archive_recovery_held", "held")
    assert orphan_write() == (None, []), "held custody is still the queue's"

    # An older real stop keeps its reason, author and release rule over the owed read.
    panic = stop_presentation({**successor, "_budget_pause_hold": {
        "reason": "panic_hold", "release": "owner", "held_at": "2026-10-29T15:00:00Z"}})
    assert (panic["reason"]["code"], panic["waiting"], panic["release"]) == ("after_panic", False, "owner")

    gone = read()  # no row: nobody owns it, and nothing says it waits or is held
    observed = gone["execution_observation"]
    assert observed["state"] == "unknown" and "dispatch" not in observed
    assert not str(observed.get("reason", "")).startswith("archive_recovery")
    assert task_has_live_queue_ownership(tmp_path, "archive-job") is False


@pytest.mark.parametrize("reason", ["budget", "owner"])
@pytest.mark.parametrize("settled", [False, True])
def test_root_pause_displays_its_archive_state_without_releasing_the_fence(reason, settled):
    from ouroboros.budget_pause import exact_pause_marker
    from ouroboros.gateway.work_status import classify_member
    from ouroboros.work_stop import current_stop, stop_presentation, stop_view

    marker = exact_pause_marker({"scope": "root", "root_task_id": "r", "pause_id": "p",
                                 "task_attempt": 1, "reason": reason})
    code = "pause_source_missing" if settled else "pause_source_settling"
    marker.update(fence_id="f", refusal={"reason": "restore_refused:" + code if settled else code})
    marker["settled" if settled else "settling"] = {"pause_id": "p", "task_attempt": 1}
    task = {"id": "r", "root_task_id": "r", "_attempt": 1, "_budget_pause": marker,
            "budget_pause": {"state": "pausing", "pause_id": "p", "reason": reason}}
    fences = ({"budget": {"r": {"scope": "root", "root_task_id": "r", "status": "paused", "fence_id": "f"}}}
              if reason == "budget" else {"owner": {"state": "requested", "fence_id": "f", "by": {"actor": "owner"}}})
    view = stop_presentation(task, fences)
    assert view["stop"] == stop_view(current_stop(task, fences))
    assert (view["stop"]["scope"], view["stop"]["fence_id"]) == ("tree", "f")
    if reason == "owner":
        assert view["reason"]["by"]["actor"] == "owner"
    assert (view["reason"]["code"], view["waiting"], view["resumable"]) == (code, not settled, settled)
    # Shape emitted by _activity: closed stop/refusal on the row, raw queue locator beside it.
    row = {"activity_id": "r", "phase": "budget_paused", "can_resume": settled,
           "stop": view["stop"], "refusal": view["refusal"]}
    activity = classify_member(row, {"_budget_pause": marker, "root_task_id": "r"})
    assert activity["activity"] == ("paused" if settled else "waiting")
    assert activity["resumable"] is settled and activity["reasons"][0]["code"] == code
    assert activity["stop"] == view["stop"]
    # An independent member hold must still outrank an old archive locator.
    panic = stop_presentation({**task, "_budget_pause_hold": {"reason": "panic_hold", "release": "owner"}}, fences)
    assert panic["stop"]["member_stop"]["cause"] == "panic"
    assert panic["release"] == "owner" and not panic["waiting"] and panic["reason"]["code"] != code
    # A newer fence is shown as a separate decision even if the old archive record is still present.
    other = {"owner": {"state": "paused", "fence_id": "new", "by": {"actor": "owner"}}}
    assert stop_presentation(task, other)["reason"]["code"] == "paused_by_owner"


def test_the_selected_child_loses_its_stop_and_the_same_id_dispatches_with_its_saved_work(tmp_path, monkeypatch):
    from ouroboros import budget_pause
    from ouroboros.cost_projection import cost_projection
    from ouroboros.tools import control_events, join_ledger
    from supervisor.events_budget import _handle_budget_resume_child

    tree = _held_tree(tmp_path, monkeypatch)
    parked = budget_pause.budget_pause_row(tmp_path, "child-run")
    cost_before = cost_projection(_read(tmp_path, "child-run"))
    events, outcomes = [], []
    monkeypatch.setattr(control_events, "_emit_control_event", lambda _ctx, evt: events.append(evt) or "live")
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
    reply = join_ledger._resume_child_task(_root_ctx(tmp_path), "child-run", reason="still needed")
    assert "A grant removes the child's current_stop" in reply and "from paused to scheduled" not in reply
    assert _read(tmp_path, "child-run")["current_stop"]["state"] == "held", "a request is not a grant"
    _handle_budget_resume_child(events[0], _bridge(tree, outcomes))
    assert outcomes[-1]["type"] == "budget_resume_child_outcome" and outcomes[-1]["ok"] is True
    assert tree.queue.persist_queue_snapshot(reason="child-selected")

    selected = _read(tmp_path, "child-run")
    assert selected["status"] == "scheduled" and selected["current_stop"] == {}
    assert selected["execution_observation"]["dispatch"] == "queued", "granted: it waits for a worker"
    assert budget_pause.budget_pause_row(tmp_path, "child-run")["state"] == "resume_granted"
    assert _read(tmp_path, "child-new")["current_stop"]["state"] == "held", "its sibling stays unselected"
    assert cost_projection(selected) == cost_before

    tree.workers.WORKERS[1] = affirm_ready(SimpleNamespace(
        wid=1, busy_task_id=None, reaping=False, in_q=SimpleNamespace(put=lambda t: tree.sent.append(dict(t)))))
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", str(2))
    tree.workers.assign_tasks()
    assert [row["id"] for row in tree.sent] == ["root-1", "child-run"], "the same id, and never its sibling"
    handoff = tree.workers.RUNNING["child-run"]["task"]["_budget_pause_resume"]
    assert (handoff["pause_id"], handoff["source_ref"]) == (parked["pause_id"], parked["source_ref"])
    assert _source_sha(tmp_path, parked) == parked["source_ref"]["sha256"]
    assert tree.queue.persist_queue_snapshot(reason="child-dispatched")
    running = _read(tmp_path, "child-run")
    assert running["status"] == "running" and running["current_stop"] == {}
    assert "dispatch" not in running["execution_observation"]
    assert cost_projection(running) == cost_before


@pytest.mark.parametrize(("stamps", "reason", "still_paused"), [
    ({}, "budget", False),
    ({"task_attempt": 2}, "budget", True),
    ({"pause_generation": 3}, "budget", True),
    ({"grant_generation": 4}, "budget", True),
    ({"grant_id": "another-grant"}, "budget", True),
    ({"pause_id": "another-pause"}, "budget", True),
    ({}, "sleep", True),
])
def test_roster_reads_a_legacy_resume_handoff(stamps, reason, still_paused):
    from ouroboros.peer_roster import _roster_stop_record

    pause = {"state": "resume_granted", "reason": reason, "task_attempt": 1, "pause_id": "p", "pause_generation": 1,
             "grant": {"grant_id": "g", "generation": 1}}
    stored = {"budget_pause": pause, "owner_pause": {"state": "requested"}}
    task = {"_attempt": 1, "_budget_pause_resume": {"grant_id": "g", "pause_id": "p", **stamps}}
    shown = _roster_stop_record(task, stored, 1)
    assert ("budget_pause" in shown) is still_paused
    assert shown["owner_pause"] == stored["owner_pause"]


def test_a_new_pause_during_selection_holds_the_child_again_under_its_tree(tmp_path, monkeypatch):
    from ouroboros.model_sleep import unshown_holds
    from ouroboros.tools import control_events, join_ledger
    from supervisor.events_budget import _handle_budget_resume_child
    from supervisor.owner_pause_control import request_owner_pause

    tree = _held_tree(tmp_path, monkeypatch)
    first = _read(tmp_path, "child-run")["current_stop"]
    root = _root_ctx(tmp_path)
    root._held_dependencies_seen = {"child-run": first["identity"]}
    events, outcomes = [], []
    monkeypatch.setattr(control_events, "_emit_control_event", lambda _ctx, evt: events.append(evt) or "live")
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
    join_ledger._resume_child_task(root, "child-run")
    _handle_budget_resume_child(events[0], _bridge(tree, outcomes))
    assert outcomes[-1]["ok"] is True
    assert request_owner_pause("root-1", request_id="second-pause")["ok"]
    assert tree.queue.persist_queue_snapshot(reason="paused-again")
    again = _read(tmp_path, "child-run")
    stop = again["current_stop"]
    assert (stop["state"], stop["scope"], stop["cause"]) == ("held", "tree", "pause")
    assert "door" not in unshown_holds(root, {"child-run": again})[0], "a tree's Pause is released with its tree"
    assert stop["identity"] != first["identity"], "a newer Pause is new information"
    tree.workers.assign_tasks()
    assert "child-run" not in [row["id"] for row in tree.sent], "the newer Pause keeps it undispatched"


def test_ordinary_queue_unknown_authority_panic_and_stop_keep_their_own_words(tmp_path, monkeypatch):
    from ouroboros import owner_pause
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result
    from ouroboros.tools.control_task_results import _await_messages

    tree = _held_tree(tmp_path, monkeypatch)
    write_task_result(tmp_path, "plain", STATUS_SCHEDULED, chat_id=0)
    tree.workers.PENDING.append({"id": "plain", "type": "task", "chat_id": 0, "_attempt": 1, "root_task_id": "plain"})
    write_task_result(tmp_path, "held-panic", STATUS_SCHEDULED, chat_id=0)
    tree.workers.PENDING.append({"id": "held-panic", "type": "task", "chat_id": 0, "_attempt": 1,
                                 "root_task_id": "held-panic", "_budget_pause_hold": {
                                     "reason": "panic_hold", "release": "owner", "held_at": "2026-10-29T15:00:00Z"}})
    assert tree.queue.persist_queue_snapshot(reason="controls")

    plain = _read(tmp_path, "plain")
    assert plain["current_stop"] == {} and plain["execution_observation"]["dispatch"] == "queued"
    root = _root_ctx(tmp_path)
    armed = json.loads(_await_messages(root, mode="warm", tasks=["plain"]))
    assert armed["reason"] == "sleep_armed", "an ordinary queued task costs no extra round"
    root._model_sleep = root._owner_wait_requested = None

    panic = _read(tmp_path, "held-panic")["current_stop"]
    assert (panic["state"], panic["cause"], panic["release"]) == ("held", "panic", "owner")
    from ouroboros.work_stop import stop_for_reader

    assert "door" not in stop_for_reader(panic, {"task_id": "held-panic", "root_task_id": "root-1"}, "root-1")

    request_cancel(tmp_path, "child-new", reason="no longer needed", requested_by="root-1")
    from ouroboros.task_status import wait_for_effective_tasks

    assert wait_for_effective_tasks(tmp_path, ["child-new"], timeout_sec=0)["live_child_status"] == {
        "child-new": "cancel_pending"}, "a Stop outranks the hold it ends"

    from ouroboros.tools.control_task_results import _get_task_result

    with monkeypatch.context() as patch:  # a supervisor that stopped publishing: every queue observation is stale
        patch.setattr("ouroboros.task_status._SNAPSHOT_OWNERSHIP_FRESH_SEC", -1.0)
        stale = _read(tmp_path, "child-run")
        assert stale["current_stop"]["queue_freshness"] == "stale" and "dispatch" not in stale["execution_observation"]
        assert "door" not in _outcome(_get_task_result(root, "child-run"))["current_stop"], "stale grants no action"

    real = owner_pause.member_fence
    monkeypatch.setattr(owner_pause, "member_fence", lambda source, **k: (
        {"state": "unknown", "reason": "owner_pause_authority_unreadable"}
        if getattr(source, "task_id", "") == "child-run" else real(source, **k)))
    unknown = _read(tmp_path, "child-run")
    stop = unknown["current_stop"]
    assert (stop["state"], stop["reason"]) == ("unknown", "control_unreadable") and "release" not in stop
    assert unknown["execution_observation"]["dispatch"] == "unknown", "unknown is neither held nor runnable"
    shown = json.loads(_await_messages(root, mode="warm", tasks=["child-run"]))
    assert shown["reason"] == "dependency_held" and shown["held"][0]["state"] == "unknown"
    assert "door" not in shown["held"][0], "unknown authority grants no action"
    _deliver(root, _published(root))
    assert json.loads(_await_messages(root, mode="warm", tasks=["child-run"]))["reason"] == "sleep_armed"
    # A Project hold confirmed beside that unreadable control holds the row: two facts, neither in the other's place.
    from ouroboros.project_admission import ASSIGNMENT_UNPROVEN

    queued = next(task for task in tree.workers.PENDING if task["id"] == "child-run")
    queued["_project_admission_restore_hold"] = {"reason": ASSIGNMENT_UNPROVEN, "detail": "saved"}
    assert tree.queue.persist_queue_snapshot(reason="project-hold")
    both = _read(tmp_path, "child-run")
    assert both["current_stop"]["state"] == "unknown"  # the control stays unknown
    assert both["project_admission_hold"]["reason"] == ASSIGNMENT_UNPROVEN
    assert both["execution_observation"]["dispatch"] == "held", "a confirmed Project hold holds whatever the control"
    # Every view of get_task_result says that hold as the full read does, also when read on the condition of the
    # very result seen before (known_result_sha256), and drops it once the queue no longer does.
    full = _outcome(_get_task_result(root, "child-run"))["project_admission_hold"]
    known = json.loads(_get_task_result(root, "child-run", view="summary"))["child_result_sha256"]

    def views(task_id, **condition):
        return {view: json.loads(_get_task_result(root, task_id, view=view, **condition))
                for view in ("answer", "summary", "evidence")}

    held = views("child-run", known_result_sha256=known)
    assert held["answer"]["result_unchanged"] is True and "answer" not in held["answer"]
    assert held["summary"]["known_result_matches"] is held["evidence"]["known_result_matches"] is True
    for view, said in held.items():
        assert said["child_result_sha256"] == known and said["project_admission_hold"] == full, view
    queued.pop("_project_admission_restore_hold")
    assert tree.queue.persist_queue_snapshot(reason="project-hold-cleared")
    cleared = views("child-run", known_result_sha256=known)
    assert cleared["answer"]["result_unchanged"] is True, "the same result: only what holds it changed"
    for view, said in cleared.items():
        assert said["child_result_sha256"] == known and "project_admission_hold" not in said, view

    # A Project hold alone, read from a stale snapshot: every view says how old it is, and neither they nor a wait
    # ask for a stop or a new order (the row may have changed). Read fresh, the same hold is new to the wait and
    # says how to go on.
    from ouroboros.model_sleep import unshown_holds
    from ouroboros.project_admission import HOLD_LABELS

    label = HOLD_LABELS[ASSIGNMENT_UNPROVEN]
    plain_row = next(task for task in tree.workers.PENDING if task["id"] == "plain")
    plain_row["_project_admission_restore_hold"] = {"reason": ASSIGNMENT_UNPROVEN, "detail": "saved"}
    assert tree.queue.persist_queue_snapshot(reason="plain-project-hold")
    with monkeypatch.context() as patch:
        patch.setattr("ouroboros.task_status._SNAPSHOT_OWNERSHIP_FRESH_SEC", -1.0)
        old = _read(tmp_path, "plain")
        assert old["current_stop"] == {} and old["project_admission_hold"]["queue_freshness"] == "stale"
        assert "dispatch" not in old["execution_observation"]
        for view, said in views("plain").items():
            assert said["project_admission_hold"]["queue_freshness"] == "stale", view
        waited, = unshown_holds(root, {"plain": old})
        said = waited["project_admission_hold"]["explanation"]
        assert said == f"{label}. This is an old queue reading: the row may have changed since, so read it again."
        assert "stop" not in said and "give again" not in said and "state" not in waited
        assert waited["observation_key"] == f"project:{ASSIGNMENT_UNPROVEN}:stale"
        _deliver(root, json.dumps({"reason": "dependency_held", "held": [waited]}))
        assert unshown_holds(root, {"plain": _read(tmp_path, "plain")}) == [], "the stale view was shown once"
    current = _read(tmp_path, "plain")
    assert "queue_freshness" not in current["project_admission_hold"]
    assert current["execution_observation"]["dispatch"] == "held"
    renewed, = unshown_holds(root, {"plain": current})
    assert renewed["observation_key"] == f"project:{ASSIGNMENT_UNPROVEN}"
    assert renewed["project_admission_hold"]["explanation"].endswith(
        "To go on, stop it and give again only what it has not finished.")


def test_a_shown_hold_lets_the_sleep_wait_for_its_external_release_and_a_newer_pause_shows_again(
        tmp_path, monkeypatch):
    from ouroboros.model_sleep import wake_reason
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result
    from ouroboros.tools.control_task_results import _await_messages
    from supervisor.owner_pause_control import request_owner_pause

    tree = _held_tree(tmp_path, monkeypatch)
    root = _root_ctx(tmp_path)
    shown = json.loads(_await_messages(root, mode="warm", tasks=["child-run"], senders=["child-run"]))
    assert shown["reason"] == "dependency_held" and shown["slept"] is False
    assert not getattr(root, "_model_sleep", None), "nothing was armed"
    assert shown["held"][0]["door"] == "resume_child_task"
    _deliver(root, _published(root))
    armed = json.loads(_await_messages(root, mode="warm", tasks=["child-run"], senders=["child-run"]))
    assert armed["reason"] == "sleep_armed", "the deliberate wait for an outside release is the mind's to keep"
    chosen = {key: root._model_sleep[key] for key in ("tasks", "runs", "wake_at", "any_mail")}  # one list: no senders
    assert wake_reason(root, chosen) == "", "a held dependency is no wake; only what releases it is"

    # A newer Pause of the tree, then the root alone resumed again: the same child is new information.
    root._model_sleep = root._owner_wait_requested = None
    assert request_owner_pause("root-1", request_id="pause-b")["ok"]
    assert tree.queue.persist_queue_snapshot(reason="paused-b")
    renewed = json.loads(_await_messages(root, mode="warm", tasks=["child-run"]))
    assert renewed["reason"] == "ready" and renewed["woke_by"] == "control:owner_pause", "the Pause speaks first"
    renewed = json.loads(_await_messages(_drain(root, tmp_path), mode="warm", tasks=["child-run"]))
    assert renewed["reason"] == "dependency_held"
    assert renewed["held"][0]["identity"] != shown["held"][0]["identity"]

    write_task_result(tmp_path, "child-run", STATUS_COMPLETED, chat_id=0, result="done")
    assert wake_reason(root, chosen).startswith("task:child-run:"), "its own terminal still wakes the sleep"


def _money_cycle(tree, tmp_path, monkeypatch):
    """The resumed root spends its money (an exact root-scope pause), the owner resumes the root alone and it
    runs again: the earlier owner Resume's tree, through one more control cycle."""
    from ouroboros import budget_pause
    from supervisor.events_budget import install_exact_budget_pause
    from tests._budget_pause_exact_helpers import _fast_hold, _mock_pause_observation

    meta = tree.workers.RUNNING["root-1"]
    _root, limit = _loop_ctx(tmp_path, "root-1", attempt=meta["attempt"])
    _fast_hold(monkeypatch, budget_pause)
    _mock_pause_observation(monkeypatch, budget_pause, [])
    with pytest.raises(budget_pause.BudgetPauseRequested) as raised:
        budget_pause.request_pause(limit, rail=budget_pause.RAIL_GLOBAL_EXHAUSTED, scope="root",
                                   reason_text="money gone", root_task_id="root-1")
    budget_pause.end_dispatch_fence("root-1")
    install_exact_budget_pause(tree.sup, "root-1", budget_pause.exact_pause_marker(raised.value.pause)["checkpoint"])
    for worker in tree.workers.WORKERS.values():
        worker.busy_task_id = None  # the worker reported the park and is idle again
    assert tree.queue.persist_queue_snapshot(reason="root-money-paused")
    resumed = tree.queue.resume_budget_paused_task("root-1")
    assert resumed["ok"], resumed
    tree.workers.assign_tasks()
    assert tree.sent[-1]["id"] == "root-1", "the root alone runs again"
    meta = tree.workers.RUNNING["root-1"]
    ctx, limit = _loop_ctx(tmp_path, "root-1", attempt=meta["attempt"])
    _consume(monkeypatch, ctx, limit, meta["task"]["_budget_pause_resume"])
    assert tree.queue.persist_queue_snapshot(reason="root-resumed-from-money")
    return raised.value.pause


def test_a_root_money_pause_cycle_shows_each_held_child_again_and_its_selection_still_grants(tmp_path, monkeypatch):
    from ouroboros import budget_pause
    from ouroboros.cost_projection import cost_projection
    from ouroboros.tools import control_events, join_ledger
    from ouroboros.tools.control_task_results import _await_messages
    from supervisor.events_budget import _handle_budget_resume_child

    tree = _held_tree(tmp_path, monkeypatch)
    parked, cost = budget_pause.budget_pause_row(tmp_path, "child-run"), cost_projection(_read(tmp_path, "child-run"))
    root, selected = _root_ctx(tmp_path), ["child-run", "child-new"]
    first = json.loads(_await_messages(root, mode="warm", tasks=selected))
    assert first["reason"] == "dependency_held"
    shown = {row["task_id"]: row["identity"] for row in first["held"]}
    _deliver(root, _published(root))
    assert json.loads(_await_messages(root, mode="warm", tasks=selected))["reason"] == "sleep_armed"
    root._model_sleep = root._owner_wait_requested = None

    money = _money_cycle(tree, tmp_path, monkeypatch)
    assert money["pause_id"] != parked["pause_id"]
    again = json.loads(_await_messages(_drain(root, tmp_path), mode="warm", tasks=selected))
    assert again["reason"] == "dependency_held", again
    renewed = {row["task_id"]: row for row in again["held"]}
    assert sorted(renewed) == sorted(shown), "each held child is new information under the new root Resume"
    for task_id, identity in shown.items():
        assert renewed[task_id]["identity"] != identity and renewed[task_id]["door"] == "resume_child_task"
        assert renewed[task_id].get("from_earlier_call") is None
    _deliver(root, _published(root))
    assert json.loads(_await_messages(root, mode="warm", tasks=selected))["reason"] == "sleep_armed", \
        "shown once under this Resume: the same wait then arms"
    root._model_sleep = root._owner_wait_requested = None
    assert budget_pause.budget_pause_row(tmp_path, "child-run") == parked, "the child's saved point is untouched"

    events, outcomes = [], []
    monkeypatch.setattr(control_events, "_emit_control_event", lambda _ctx, evt: events.append(evt) or "live")
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
    join_ledger._resume_child_task(root, "child-run", reason="still needed")
    _handle_budget_resume_child(events[0], _bridge(tree, outcomes))
    assert outcomes[-1]["ok"] is True, "the explicit selection is granted under the new root Resume"
    assert tree.queue.persist_queue_snapshot(reason="child-selected")
    chosen = _read(tmp_path, "child-run")
    assert chosen["status"] == "scheduled" and chosen["current_stop"] == {} and cost_projection(chosen) == cost
    assert _read(tmp_path, "child-new")["current_stop"]["state"] == "held", "its sibling stays unselected"
    assert _source_sha(tmp_path, parked) == parked["source_ref"]["sha256"]


HELPERS = ("helper-a", "helper-b")


def _worker(tree, wid):
    """An idle slot whose queue records each task sent; the pool's exact quiescence probe of a surplus idle slot
    (``worker_pool_lifecycle.request_worker_quiescence``) is no task, any other row is recorded as sent."""
    def put(row):
        if row.keys() != {"type", "token"} or row["type"] != "worker_quiescence":
            tree.sent.append(dict(row))

    tree.workers.WORKERS[wid] = affirm_ready(SimpleNamespace(
        wid=wid, busy_task_id=None, reaping=False, in_q=SimpleNamespace(put=put)))


def _app_stop_tree(tmp_path, monkeypatch, *, already_asleep=False, with_queued=False, warm_child=False, nested=False,
                   split=False, keep_root_held=False):
    """The root and two helpers were really dispatched (the launch claim stamps each ``admitted_dispatch``) and
    saved work when the application stopped: the next boot holds each under its own saved-work hold (real kill,
    snapshot and restore). The owner resumes the root alone, it waits for both helpers and sleeps cold.
    ``already_asleep``: the root slept on both before the stop and keeps that sleep instead; ``with_queued`` also
    restores a helper accepted but never dispatched. ``keep_root_held`` leaves the root for the test's own press."""
    from ouroboros import working_checkpoint
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result
    from supervisor.events_budget import HOLD_SAVED_WORK, budget_hold_fact
    from tests.test_restart_retention import _pool_events, _queued

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **k: 5.0)
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "3")
    tree = SimpleNamespace(queue=queue, workers=workers, sent=[], sup=SimpleNamespace(
        DRIVE_ROOT=tmp_path, RUNNING=workers.RUNNING, PENDING=workers.PENDING, WORKERS=workers.WORKERS,
        sort_pending=queue.sort_pending, persist_queue_snapshot=queue.persist_queue_snapshot, bridge=None))
    for wid, task_id in enumerate(("root-1", *HELPERS)):
        lineage = {"root_task_id": "root-1"}
        if wid:
            lineage.update(parent_task_id="helper-b" if nested and task_id == "helper-a" else "root-1",
                           delegation_role="subagent")
        write_task_result(tmp_path, task_id, STATUS_SCHEDULED, chat_id=0, **lineage)
        task = _queued(task_id, **lineage)
        if split and task_id == "helper-a":
            tree.child_drive = prepare_split_drive(tmp_path, task)
        workers.PENDING.append(task)
        _worker(tree, wid)
    workers.assign_tasks()
    assert sorted(row["id"] for row in tree.sent) == ["helper-a", "helper-b", "root-1"]
    if split:
        child = next(row for row in tree.sent if row["id"] == "helper-a")
        _start_record(tree.child_drive, child)  # the worker writes its own RUNNING and its canonical mirror
    for task_id, meta in workers.RUNNING.items():
        assert meta["task"]["admitted_dispatch"] == "possible", task_id
        working_checkpoint.save_round(_loop_ctx(tmp_path, task_id, attempt=meta["attempt"])[1], "pre_effect")
    if with_queued:
        lineage = {"root_task_id": "root-1", "parent_task_id": "root-1", "delegation_role": "subagent"}
        write_task_result(tmp_path, "helper-queued", STATUS_SCHEDULED, chat_id=0, **lineage)
        workers.PENDING.append(_queued("helper-queued", **lineage))
    if already_asleep:  # its helpers still run: nothing is held yet
        _sleep_app_stop_root(tree, tmp_path, monkeypatch, tasks=list(HELPERS), held=False)
    if warm_child:
        from tests._budget_pause_exact_helpers import _save_warm_sleep

        _save_warm_sleep(tmp_path, "helper-a", attempt=workers.RUNNING["helper-a"]["attempt"])
    workers.WORKERS.clear()  # the processes end with the application
    assert _stop_and_boot(queue, workers, ready=split) == 3 + with_queued
    held = {row["id"]: row for row in workers.PENDING}
    assert held.keys() == {"root-1", *HELPERS, *(["helper-queued"] if with_queued else [])}
    for task_id, row in held.items():
        hold = budget_hold_fact(row)
        if task_id == "root-1" and already_asleep:
            assert not hold and row["_budget_pause"]["reason"] == "sleep"
        elif task_id == "helper-a" and warm_child:
            assert hold["reason"] == "saved_sleep_recovery" and not hold.get("door")
            assert row["_budget_pause"]["sleep"]["mode"] == "warm"
        else:
            assert (hold["reason"], hold["door"], row["admitted_dispatch"]) == (
                HOLD_SAVED_WORK, "app_stop", "none" if task_id == "helper-queued" else "possible")
    if already_asleep or keep_root_held:
        _worker(tree, 0)
        return tree
    assert queue.resume_budget_paused_task("root-1")["ok"]
    _worker(tree, 0)
    workers.assign_tasks()
    assert tree.sent[-1]["id"] == "root-1", "a root's Resume selects no helper"
    _sleep_app_stop_root(tree, tmp_path, monkeypatch, tasks=list(HELPERS), held=True)
    return tree


def _sleep_app_stop_root(tree, tmp_path, monkeypatch, *, tasks, held):
    """The running root sleeps cold on ``tasks``; when one is ``held`` it is first shown once (``dependency_held``)."""
    from ouroboros import budget_pause, model_sleep
    from supervisor.events_budget import install_exact_budget_pause
    from tests._budget_pause_exact_helpers import _fast_hold, _mock_pause_observation

    ctx, limit = _loop_ctx(tmp_path, "root-1", attempt=tree.workers.RUNNING["root-1"]["attempt"])
    ctx._loop_mailbox_seen_ids = set()
    _drain(ctx, tmp_path)
    selected = model_sleep.selectors(ctx, tasks=tasks)
    shown = model_sleep.request_sleep(ctx, selected, "cold")
    if held:
        assert shown["reason"] == "dependency_held", shown
        model_sleep.hold_notice(ctx, shown["held"])
        _deliver(ctx, json.dumps(shown))
        shown = model_sleep.request_sleep(ctx, selected, "cold")
    assert shown["reason"] == "sleep_armed", shown
    _fast_hold(monkeypatch, budget_pause)
    _mock_pause_observation(monkeypatch, budget_pause, [])
    with pytest.raises(budget_pause.BudgetPauseRequested) as slept:
        budget_pause.enter_cold_sleep(limit)
    budget_pause.end_dispatch_fence("root-1")
    install_exact_budget_pause(tree.sup, "root-1", budget_pause.exact_pause_marker(slept.value.pause)["checkpoint"])
    tree.workers.WORKERS[0].busy_task_id = None
    assert tree.queue.persist_queue_snapshot(reason="root-sleeps")


def _wake_app_stop_root(tree, tmp_path, monkeypatch, *, explicit=False):
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests.test_model_sleep import _mail

    if explicit:
        assert tree.queue.resume_budget_paused_task("root-1")["ok"]
    else:
        _mail(tmp_path, "root-1", "wake", sender="helper-a")
        assert wake_ready_sleepers(tree.queue)[0]["ok"]
    tree.workers.assign_tasks()
    dispatched = tree.sent[-1]
    assert dispatched["id"] == "root-1"
    handoff = dispatched["_budget_pause_resume"]
    assert handoff["authority"] == ("explicit_resume" if explicit else "sleep_readiness")
    ctx, limit = _loop_ctx(tmp_path, "root-1", attempt=dispatched["_attempt"])
    _consume(monkeypatch, ctx, limit, handoff)
    return dispatched


def _press_resume(queue, task_id):
    from ouroboros.control_actor import owner_door

    with owner_door("api_task_resume"):
        return queue.resume_budget_paused_task(task_id)


def _resume_selections(root):
    rows = (root / "logs" / "events.jsonl").read_text().splitlines()
    return Counter(event["task_id"] for line in rows if (event := json.loads(line)).get("type") in (
        "budget_hold_selected", "budget_task_explicitly_resumed"))


@pytest.mark.parametrize(("order", "crossing"), [
    pytest.param(HELPERS, "press", id="helper-before-parent"),
    pytest.param(HELPERS[::-1], "dispatch", id="parent-before-helper-with-dispatch"),
    pytest.param(("root-1", "helper-b"), "press", id="root-before-helper"),
    pytest.param(("helper-b", "root-1"), "press", id="helper-before-root"),
    pytest.param(("root-1", "helper-b", "helper-a"), "press", id="three-overlapping-presses"),
    pytest.param(("helper-b", "root-1"), "rebind", id="helper-waits-under-old-root-grant"),
    pytest.param(("helper-b",), "sleep", id="running-root-sleeps"),
    pytest.param(("helper-b", "root-1"), "resume_sleep", id="sleeping-root-resumes"),
    pytest.param(("helper-b", "root-1"), "mind", id="two-direct-resume-task-requests"),
    pytest.param(("root-1", "helper-b"), "money-latch", id="root-before-helper-under-one-money-latch"),
    pytest.param(("helper-b", "root-1"), "money-latch", id="helper-before-root-under-one-money-latch"),
])
def test_direct_app_stop_resumes_compose(tmp_path, monkeypatch, order, crossing):
    from supervisor import events_budget as eb, queue_transitions
    from supervisor.events_mind_controls import handle_mind_task_control

    root_held = "root-1" in order and crossing != "resume_sleep"
    tree = _app_stop_tree(tmp_path, monkeypatch, already_asleep=not root_held, keep_root_held=root_held, nested=True)
    if not root_held and crossing != "resume_sleep":
        _wake_app_stop_root(tree, tmp_path, monkeypatch)
    if crossing == "rebind":
        [helper] = [row for row in tree.workers.PENDING if row["id"] == order[0]]
        # The app stop can preserve an earlier root grant's member hold instead of supplying its own.
        helper.pop(eb.BUDGET_HOLD_KEY)
        eb.hold_budget_row(helper, reason=eb.HOLD_ROOT_FENCE_LIFTED,
                           extra={"root_task_id": "root-1", "root_grant_id": "previous-grant",
                                  "root_resume_generation": 1})
        assert eb.budget_hold_fact(helper)["root_grant_id"] == "previous-grant"
    elif crossing == "money-latch":  # neither held row's Resume lifts it: both are chosen on it
        with tree.queue._queue_lock:
            eb._set_root_budget_pause_locked("root-1", {})

    latches, start = dict(tree.queue.BUDGET_ROOT_FENCES), len(tree.sent)
    for wid in (1, 2):
        _worker(tree, wid)
    original = queue_transitions.pending_member_replay_safe
    entered, answers = [], {}

    def press(tid):
        if crossing != "mind":
            return _press_resume(tree.queue, tid)
        replies = []
        handle_mind_task_control({"action": "resume_task", "task_id": tid, "actor_task_id": "coordinator",
                                  "action_nonce": f"resume-{tid}"}, _bridge(tree, replies))
        [reply] = replies
        return reply["outcome"]

    def observe(q, candidate, *args, **kwargs):
        result = original(q, candidate, *args, **kwargs)
        tid = candidate["id"]
        if tid in entered or tid not in order:
            return result
        entered.append(tid)
        assert result[0] and not q._queue_lock._is_owned(), (tid, result)
        position = order.index(tid) + 1
        if position < len(order):
            other = order[position]
            answers[other] = press(other)
        if tid == order[0]:
            if crossing == "dispatch":
                tree.workers.assign_tasks()
                assert [row["id"] for row in tree.sent[start:]] == [order[1]]
            elif crossing == "sleep":
                _sleep_app_stop_root(tree, tmp_path, monkeypatch, tasks=list(HELPERS), held=True)
            elif crossing == "rebind":
                bound = eb.budget_hold_fact(helper)["root_grant_id"]
                root = next(row for row in tree.workers.PENDING if row["id"] == "root-1")
                assert bound == root[eb.SELECTION_KEY]["root_grant_id"] != "previous-grant"
        return result

    monkeypatch.setattr(queue_transitions, "pending_member_replay_safe", observe)
    answers[order[0]] = press(order[0])
    assert entered == list(order if crossing != "resume_sleep" else order[:1]), entered
    assert all(answer["ok"] for answer in answers.values()), answers
    tree.workers.assign_tasks()
    tree.workers.assign_tasks()  # another tick must not repeat an accepted launch
    assert Counter(row["id"] for row in tree.sent[start:]) == Counter(order)
    assert all(row.get("_working_recovery") or row.get("_budget_pause_resume") for row in tree.sent[start:])
    assert _resume_selections(tmp_path) == Counter(order)
    assert tree.queue.BUDGET_ROOT_FENCES == latches
    for sibling in set(HELPERS) - set(order):
        [held] = [row for row in tree.workers.PENDING if row["id"] == sibling]
        assert eb.budget_hold_fact(held) and eb.SELECTION_KEY not in held


def test_a_chosen_helper_stopped_for_money_before_its_start_resumes_beside_its_root(tmp_path, monkeypatch):
    """The money stop leaves the helper its earlier choice. The root's Resume, landing while the helper's next one is
    read, binds that choice to its own grant: no change of the stop the helper's press answers for."""
    from ouroboros import usage_admission
    from supervisor import queue_transitions, state
    from supervisor.events_budget import SELECTION_KEY
    from tests._work_stop_helpers import act_at

    tree = _app_stop_tree(tmp_path, monkeypatch, keep_root_held=True)
    [helper] = [row for row in tree.workers.PENDING if row["id"] == "helper-b"]
    assert _press_resume(tree.queue, "helper-b")["ok"]
    start = len(tree.sent)
    for wid in (1, 2):
        _worker(tree, wid)
    with monkeypatch.context() as spent:
        spent.setattr(state, "budget_remaining", lambda *_a, **_k: 0.0)
        spent.setattr(usage_admission, "global_limit_refusals", lambda rows, **_k: dict.fromkeys(rows, True))
        tree.workers.assign_tasks()
    chosen, answers = dict(helper[SELECTION_KEY]), []
    assert helper["_budget_pause"]["scope"] == "global" and tree.sent[start:] == []

    def resume_root():
        answers.append(_press_resume(tree.queue, "root-1"))
        assert helper[SELECTION_KEY]["root_grant_id"] and not chosen.get("root_grant_id"), helper[SELECTION_KEY]

    act_at(monkeypatch, queue_transitions, "pending_member_replay_safe", resume_root, after=True)
    answers.append(_press_resume(tree.queue, "helper-b"))
    assert all(answer["ok"] for answer in answers) and len(answers) == 2, answers
    tree.workers.assign_tasks()
    assert sorted(row["id"] for row in tree.sent[start:]) == ["helper-b", "root-1"]


@pytest.mark.parametrize(("already_asleep", "target", "edge", "warm_child"), [
    (True, "helper-a", "root_sleeps_again", False),
    (False, "helper-queued", "never_dispatched", False),
    (True, "helper-a", "old_frame", False),
    (True, "helper-a", "changed_during_read", False),
    (True, "helper-a", "owner_restart_door", False),
    (True, "helper-a", "new_pause_after_choice", False),
    (True, "helper-a", "root_sleeps_again", True),
    (True, "helper-a", "old_frame", True),
    (True, "helper-a", "changed_during_read", True),
    (True, "helper-a", "owner_restart_door", True),
    (True, "helper-a", "new_pause_after_choice", True),
    (True, "helper-a", "unreadable_source", True),
])
def test_running_root_selects_only_its_app_stop_helper(tmp_path, monkeypatch, already_asleep, target, edge, warm_child):
    from ouroboros import budget_pause, work_stop
    from ouroboros.tools import join_ledger
    from supervisor import budget_resume, events_budget as eb, queue_transitions, restart_retention
    from supervisor.owner_pause_control import request_owner_pause

    tree = _app_stop_tree(tmp_path, monkeypatch, already_asleep=already_asleep,
                          with_queued=target == "helper-queued", warm_child=warm_child)
    running = tree.workers.RUNNING
    assert not running
    dispatched = _wake_app_stop_root(tree, tmp_path, monkeypatch)
    assert not eb.live_root_resume_grant(tree.queue, "root-1", tmp_path)

    events, outcomes = [], []
    root = _root_ctx(tmp_path)
    root.model_wait_context.task = tree.sent[0] if edge == "old_frame" else dispatched
    root.event_queue = SimpleNamespace(put_nowait=events.append)
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
    held = next(row for row in tree.workers.PENDING if row["id"] == target)
    pause = budget_pause.budget_pause_row(tmp_path, target) if warm_child else {}
    if edge == "owner_restart_door":
        if warm_child:
            restart_retention.hold_after_stop(held, tmp_path, eb.HOLD_OWNER_RESTART)
        else:
            held[eb.BUDGET_HOLD_KEY]["door"] = "owner_restart"
    if edge == "unreadable_source":
        monkeypatch.setattr(budget_resume, "_source_readable", lambda *_: False)
    assert "Resume requested" in join_ledger._resume_child_task(root, target, reason="still needed")
    [request] = events
    assert request["requester_phase_generation"] == root.model_wait_context.task["_phase_generation"]
    if edge == "changed_during_read":
        module, name = ((budget_resume, "observe_exact_resume") if warm_child
                        else (queue_transitions, "pending_member_replay_safe"))
        real_read = getattr(module, name)

        def reassign(*args, **kwargs):
            result = real_read(*args, **kwargs)
            running["root-1"]["phase_generation"] = "another-dispatch-same-attempt"
            return result

        monkeypatch.setattr(module, name, reassign)
    eb._handle_budget_resume_child(request, _bridge(tree, outcomes))
    [outcome] = outcomes
    refused = {"old_frame": "child_resume_request_stale", "changed_during_read": "selection_authority_changed",
               "owner_restart_door": "root_resume_grant_missing", "unreadable_source": "pause_source_unreadable"}
    if warm_child:
        refused["changed_during_read"] = "child_resume_request_stale"
    if edge in refused:
        assert outcome["error"] == refused[edge] and eb.budget_hold_fact(held), outcome
        assert work_stop.read_child_resume_outcome(tmp_path, "root-1", target, request["request_id"])["ok"] is False
        if edge == "old_frame" and not warm_child:
            from tests._work_projection_shared import state_fields

            [work] = [work for work in state_fields(tmp_path)["works"] if target in work["members"]["ids"]]
            attempt = work["members"]["states"][target]["last_resume"]
            assert attempt["by"] == {"actor": "ouroboros"} and attempt["error"] == "child_resume_request_stale"
            assert attempt["text"] == "This Resume request is no longer current. The helper was not resumed."
        if edge == "owner_restart_door":
            assert outcome["action"] == "resume_child_directly"
            assert "Use Resume on the helper's card if it is available." in outcome["message"]
    else:
        assert outcome["ok"], outcome
        selection = held["_budget_pause_resume" if warm_child else eb.SELECTION_KEY]
        assert not work_stop.direct_selection(selection) and not selection.get("root_grant_id"), selection
        assert selection["selected_by"] == selection["by"]["task_id"] == "root-1"
        assert selection["root_resume_basis"]["actor_id"] == "root-1", "bound to the root's current dispatch"
        if edge == "root_sleeps_again":
            _sleep_app_stop_root(tree, tmp_path, monkeypatch, tasks=["helper-b"], held=True)
        if edge == "new_pause_after_choice":
            assert request_owner_pause("root-1", request_id="newer-tree-pause")["ok"]
    [sibling] = [row for row in tree.workers.PENDING if row["id"] == "helper-b"]
    assert eb.budget_hold_fact(sibling)
    before = len(tree.sent)
    _worker(tree, 1)
    tree.workers.assign_tasks()
    sent = tree.sent[before:]
    if edge in refused or edge == "new_pause_after_choice":
        assert not sent
    else:
        assert [row["id"] for row in sent] == [target]
        if warm_child:
            granted = sent[0]["_budget_pause_resume"]
            assert granted["authority"] == "explicit_resume"
            assert granted["pause_id"] == pause["pause_id"] and granted["source_ref"] == pause["source_ref"]
            child, limit = _loop_ctx(tmp_path, target, attempt=pause["task_attempt"])
            _consume(monkeypatch, child, limit, granted)
            with pytest.raises(ValueError, match="no live single-use grant"):
                budget_pause.load_budget_pause(child, granted)
        else:
            assert bool(sent[0].get("_working_recovery")) == (target == "helper-a")


def test_update_aborted_helpers_wake_from_a_root_that_slept_and_woke_by_itself(tmp_path, monkeypatch):
    """#6044: a refused Restore holds every saved task under door ``update_aborted``, not ``app_stop``.
    The owner resumes the root, it sleeps on its still-held helpers, then wakes by itself (sleep readiness,
    no live root grant). Its own request must wake a helper, as it does after an ordinary restart, and
    leave the other helper held."""
    from ouroboros import work_stop
    from ouroboros.tools import join_ledger
    from supervisor import events_budget as eb

    tree = _app_stop_tree(tmp_path, monkeypatch)  # owner-resumed root, dispatched, then asleep on both helpers
    # The refusal's origin, as ``recover_aborted_update`` / ``recover_saved_running`` write it.
    for row in tree.workers.PENDING:
        if row["id"] in HELPERS:
            eb.budget_hold_fact(row)["door"] = "update_aborted"
    dispatched = _wake_app_stop_root(tree, tmp_path, monkeypatch)  # wakes by itself, not by an owner press
    assert not eb.live_root_resume_grant(tree.queue, "root-1", tmp_path)
    events, outcomes = [], []
    root = _root_ctx(tmp_path)
    root.model_wait_context.task = dispatched
    root.event_queue = SimpleNamespace(put_nowait=events.append)
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
    assert "Resume requested" in join_ledger._resume_child_task(root, "helper-a", reason="still needed")
    [request] = events
    eb._handle_budget_resume_child(request, _bridge(tree, outcomes))
    [outcome] = outcomes
    assert outcome["ok"], outcome
    held = next(row for row in tree.workers.PENDING if row["id"] == "helper-a")
    selection = held[eb.SELECTION_KEY]
    assert not work_stop.direct_selection(selection) and not selection.get("root_grant_id"), selection
    assert selection["selected_by"] == selection["by"]["task_id"] == "root-1"
    assert selection["root_resume_basis"]["actor_id"] == "root-1"
    [sibling] = [row for row in tree.workers.PENDING if row["id"] == "helper-b"]
    assert eb.budget_hold_fact(sibling) and eb.budget_hold_fact(sibling)["door"] == "update_aborted"
    before = len(tree.sent)
    _worker(tree, 1)
    tree.workers.assign_tasks()
    assert [row["id"] for row in tree.sent[before:]] == ["helper-a"]


@pytest.mark.parametrize(("door", "root", "refused"), [
    ("parent", "woken", ""), ("parent", "resumed", ""), ("owner", "woken", ""),
    pytest.param("parent", "woken", "external_runs_unsettled", id="session-of-another-authority"),
    pytest.param("parent", "asleep", "selection_authority_changed", id="sleeping-root-resumed-during-the-read"),
    pytest.param("parent", "held", "selection_authority_changed", id="held-root-resumed-during-the-read"),
])
def test_either_explicit_door_returns_a_helper_once_to_its_own_open_session(tmp_path, monkeypatch, door, root, refused):
    """The application stop saved the helper's warm sleep and its session went on. Its running parent's selection and my
    human's press each return that helper with that session. A session bound to another authority returns nothing, nor
    does a selection made while the root slept without a grant, once my human resumes that root during its read. The
    Resume of a root held by that stop changes only the grant it lends, and refuses such a selection just as well."""
    from ouroboros import sleep_custody
    from ouroboros.tools import join_ledger
    from supervisor import events_budget as eb, owner_pause_resume
    from tests._budget_pause_exact_helpers import _own_start
    from tests._run_wait_shared import held_run
    from tests._work_stop_helpers import act_at

    own, asleep = refused != "external_runs_unsettled", root in {"asleep", "held"}
    tree = _app_stop_tree(tmp_path, monkeypatch, already_asleep=root != "held", keep_root_held=root == "held",
                          warm_child=True, nested=asleep)
    if asleep:  # my human resumed the helper's own parent alone
        assert _press_resume(tree.queue, "helper-b")["ok"]
        tree.workers.assign_tasks()
    dispatched = (tree.sent[-1] if asleep else
                  _wake_app_stop_root(tree, tmp_path, monkeypatch, explicit=root == "resumed"))
    assert dispatched["id"] == ("helper-b" if asleep else "root-1")
    [helper] = [row for row in tree.workers.PENDING if row["id"] == "helper-a"]
    held_run(tmp_path, "helper-session", "helper-a", root_task_id="root-1", access="workspace_write", **{
        **_own_start(tmp_path, helper), **({} if own else {"authority_fingerprint": "f" * 64})})
    session, asked, outcomes = [["helper-session", "invoke-helper-session"]], [], []
    monkeypatch.setattr(sleep_custody, "_runtime", lambda _root: SimpleNamespace(
        ensure_runs=lambda pairs, *, task_id="": asked.append((pairs, task_id)) or True))

    def resume_root():
        assert _press_resume(tree.queue, "root-1")["ok"]

    if asleep:
        act_at(monkeypatch, owner_pause_resume, "observe_resume_task_runs", resume_root)
    if door == "owner":
        outcomes.append(_press_resume(tree.queue, "helper-a"))
    else:
        parent, events = _root_ctx(tmp_path, dispatched["id"]), []
        parent.model_wait_context.task, parent.event_queue = dispatched, SimpleNamespace(put_nowait=events.append)
        monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
        join_ledger._resume_child_task(parent, "helper-a", reason="its session is still open")
        eb._handle_budget_resume_child(events.pop(), _bridge(tree, outcomes))
    [outcome], before = outcomes, len(tree.sent)
    assert outcome["ok"] is (not refused) and asked == ([(session, "helper-a")] if own else []), outcome
    _worker(tree, 1)
    tree.workers.assign_tasks()
    tree.workers.assign_tasks()  # another tick must not repeat an accepted launch
    sent = tree.sent[before:]
    assert [row["id"] for row in sent] == (["root-1"] if asleep else [] if refused else ["helper-a"])
    if refused:
        assert outcome["error"] == refused and eb.budget_hold_fact(helper), outcome
    else:
        assert sent[0]["_budget_pause_resume"]["external_runs"]["body_custody"]["runs"] == session


@pytest.mark.parametrize("limit,expected,explicit_grant", [
    ("deadline", "deadline_passed", False), ("lifetime", "lifetime_exhausted", False),
    ("split_paid", "budget_still_exhausted", False), ("split_zero", None, False),
    ("group", "independent_cap_exhausted", False),
    ("split_paid", "budget_still_exhausted", True), ("split_zero", None, True),
])
def test_app_stop_child_keeps_its_hold_until_its_clock_and_payer_allow_resume(
        tmp_path, monkeypatch, limit, expected, explicit_grant):
    from ouroboros import usage_admission
    from ouroboros.tools import join_ledger
    from supervisor import events_budget as eb, state

    unstarted = limit.startswith("split_")
    tree = _app_stop_tree(tmp_path, monkeypatch, already_asleep=True, with_queued=unstarted)
    target = "helper-queued" if unstarted else "helper-a"
    actor = _root_ctx(tmp_path)
    actor.model_wait_context.task = _wake_app_stop_root(tree, tmp_path, monkeypatch, explicit=explicit_grant)
    assert bool(eb.live_root_resume_grant(tree.queue, "root-1", tmp_path)) is explicit_grant
    helper = next(row for row in tree.workers.PENDING if row["id"] == target)
    payer = tmp_path / "payer" if unstarted else tmp_path
    if unstarted:
        helper.pop("budget_drive_root", None)  # this row names the payer only in its metadata
        helper.setdefault("metadata", {})["budget_drive_root"] = str(payer)
    elif limit == "deadline":
        helper["deadline_at"] = "2000-01-01T00:00:00Z"
    elif limit == "lifetime":
        assert helper.get("_working_recovery"), helper
        helper.update(execution_timeout_sec=10, _execution_handoff_sec=20)
        helper["_working_recovery"]["started_at"] = time.time() - 60
    before = dict(eb.budget_hold_fact(helper))
    reads = []

    def remaining(*args, drive_root, **kwargs):
        assert drive_root == payer and not tree.queue._queue_lock._is_owned()
        reads.append("global")
        return 0 if unstarted else 5

    def route(rows, *, root, read):
        assert root == payer and read == "warm" and list(rows.values())[0]["id"] == target
        reads.append("tariff")
        return {key: limit == "split_paid" for key in rows}

    def cap(root, task, root_id, *, strict_authority):
        assert root == payer and task["id"] == target and root_id == "root-1"
        assert strict_authority and not tree.queue._queue_lock._is_owned()
        reads.append("cap")
        return {"remaining_known_usd": 0 if limit == "group" else 5, "binding_axis": "group",
                "group_axis": {"limit_usd": 5, "source": "test-independent-cap"}}

    monkeypatch.setattr(state, "budget_remaining", remaining)
    monkeypatch.setattr(usage_admission, "global_limit_refusals", route)
    monkeypatch.setattr(usage_admission, "task_money_snapshot", cap)
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
    events, outcomes = [], []
    actor.event_queue = SimpleNamespace(put_nowait=events.append)
    assert "Resume requested" in join_ledger._resume_child_task(actor, target)
    eb._handle_budget_resume_child(events.pop(), _bridge(tree, outcomes))
    [outcome] = outcomes
    if expected:
        assert outcome["error"] == expected and eb.budget_hold_fact(helper) == before, outcome
        assert eb.SELECTION_KEY not in helper and "_budget_pause_resume" not in helper
    else:
        assert outcome["ok"] and eb.budget_hold_fact(helper) is None, outcome
    assert reads == {"deadline": [], "lifetime": [], "split_paid": ["global", "tariff"],
                     "split_zero": ["global", "tariff", "cap"], "group": ["global", "cap"]}[limit]


@pytest.mark.parametrize(("during_read", "direct"), [
    ("mail_settles", False), ("mail_still_owed", False), ("sibling_hold_changes", False), ("target_replaced", False),
    ("mail_settles", True), ("sibling_hold_changes", True), ("target_replaced", True),
    ("target_hold_changes", False), ("target_hold_changes", True), ("root_grant_changes", False),
])
def test_app_stop_selection_answers_for_its_own_row_not_a_siblings(tmp_path, monkeypatch, during_read, direct):
    from ouroboros import budget_pause, owner_mailbox
    from ouroboros.tools import join_ledger
    from supervisor import events_budget as eb, queue_transitions, worker_assignment
    from supervisor.queue_snapshot import APP_STOP_RESUME_NOTICE

    tree = _app_stop_tree(tmp_path, monkeypatch, already_asleep=True)
    actor = _root_ctx(tmp_path)
    dispatched = actor.model_wait_context.task = _wake_app_stop_root(
        tree, tmp_path, monkeypatch, explicit=during_read == "root_grant_changes")
    sibling, target = (next(row for row in tree.workers.PENDING if row["id"] == tid) for tid in HELPERS)
    # Seed only A's already-owed letter. Use the real append and debt retirement for the interleaving.
    notice = sibling[APP_STOP_RESUME_NOTICE] = {"recipient": "root-1", "episode": "a" * 64}
    original = queue_transitions.pending_member_replay_safe
    prior_grant = eb.live_root_resume_grant(tree.queue, "root-1", tmp_path) if during_read == "root_grant_changes" else {}

    def observe(q, candidate, *args, **kwargs):
        result = original(q, candidate, *args, **kwargs)
        assert candidate["id"] == "helper-b" and result[0] and not q._queue_lock._is_owned()
        assert sibling.get(APP_STOP_RESUME_NOTICE) is notice, "the snapshot must not take live mail custody"
        if during_read == "mail_settles":
            worker_assignment._tell_app_stop_lifetime_refused(q, sibling, notice)
            assert APP_STOP_RESUME_NOTICE not in sibling
        elif during_read == "root_grant_changes":
            # Leave the requester's dispatch and the child untouched; only the durable money basis changes.
            pause = budget_pause.budget_pause_row(tmp_path, "root-1")
            grant = {**pause["grant"], "grant_id": "another-grant"}
            budget_pause.set_budget_pause(tmp_path, "root-1", {**pause, "grant": grant})
        else:
            with q._queue_lock:
                if during_read in {"sibling_hold_changes", "target_hold_changes"}:
                    changed = sibling if during_read.startswith("sibling") else target
                    hold = changed[eb.BUDGET_HOLD_KEY]
                    later = _dt.datetime.fromisoformat(hold["held_at"].replace("Z", "+00:00")) + _dt.timedelta(seconds=1)
                    hold["held_at"] = later.isoformat()
                elif during_read == "target_replaced":
                    q.PENDING[q.PENDING.index(target)] = dict(target)
        return result

    monkeypatch.setattr(queue_transitions, "pending_member_replay_safe", observe)
    if direct:
        answer = _press_resume(tree.queue, "helper-b")
    else:
        monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
        events, outcomes = [], []
        actor.event_queue = SimpleNamespace(put_nowait=events.append)
        assert "Resume requested" in join_ledger._resume_child_task(actor, "helper-b")
        eb._handle_budget_resume_child(events.pop(), _bridge(tree, outcomes))
        [answer] = outcomes
    if during_read == "root_grant_changes":
        assert prior_grant and eb.live_root_resume_grant(tree.queue, "root-1", tmp_path) != prior_grant
    refused = during_read in {"target_replaced", "target_hold_changes", "root_grant_changes"}
    if refused:
        assert not answer["ok"] and answer["error"] == "selection_authority_changed", answer
        [queued] = [row for row in tree.workers.PENDING if row["id"] == "helper-b"]
        assert eb.budget_hold_fact(queued) and eb.SELECTION_KEY not in queued
    else:
        assert answer["ok"], (answer.get("error"), answer)
        assert target[eb.SELECTION_KEY]["selected_by"] == ("owner" if direct else "root-1")
    assert eb.budget_hold_fact(sibling)["door"] == "app_stop" and eb.SELECTION_KEY not in sibling
    if during_read != "mail_settles":
        assert sibling.get(APP_STOP_RESUME_NOTICE) is notice
        worker_assignment._tell_app_stop_lifetime_refused(tree.queue, sibling, notice)
    assert APP_STOP_RESUME_NOTICE not in sibling
    [delivered] = [row for row in owner_mailbox.drain_owner_entries(tmp_path, "root-1", set(), dispatched["_attempt"])
                   if row.get("work_attention")]
    assert delivered["msg_id"] == notice["episode"] and delivered["source_task_id"] == "helper-a"
    sent = len(tree.sent)
    _worker(tree, 1)
    tree.workers.assign_tasks()
    tree.workers.assign_tasks()
    assert [row["id"] for row in tree.sent[sent:]] == ([] if refused else ["helper-b"])
    assert _resume_selections(tmp_path)["helper-b"] == (0 if refused else 1)


@pytest.mark.parametrize("explicit_grant", [False, True], ids=["live-root", "root-grant"])
@pytest.mark.parametrize("crossing,mail_fault", [
    *(pytest.param(item, "", id=item) for item in ("payer", "put", "explicit", "explicit-at-put", "equality")),
    pytest.param("put", "before_append", id="put-mail-not-appended-after-restart"),
    pytest.param("put", "ack_only", id="put-mail-appended-unconfirmed-then-acked"),
    pytest.param("put", "status", id="put-mail-reader-unavailable"),
])
def test_saved_app_stop_helper_checks_its_clock_after_payer_and_at_put(tmp_path, monkeypatch, crossing, explicit_grant,
                                                                       mail_fault):
    from ouroboros import budget_pause, model_sleep, owner_mailbox, work_stop
    from ouroboros.model_wait import execution_elapsed_seconds
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.tools import join_ledger
    from supervisor import budget_resume, events_budget as eb, queue_transitions, sleep_wake, task_admission, worker_assignment

    split = crossing == "put" and explicit_grant
    tree = _app_stop_tree(tmp_path, monkeypatch, already_asleep=True, split=split)
    actor = _root_ctx(tmp_path)
    actor.model_wait_context.task = _wake_app_stop_root(tree, tmp_path, monkeypatch, explicit=explicit_grant)
    assert bool(eb.live_root_resume_grant(tree.queue, "root-1", tmp_path)) is explicit_grant
    tid = "helper-a"
    helper = next(row for row in tree.workers.PENDING if row["id"] == tid)
    hold = dict(eb.budget_hold_fact(helper))
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    monkeypatch.setenv("OUROBOROS_TASK_ABS_CEILING_SEC", "600")
    if split:
        # Before the next dispatch mark, only a fresh hold outranks the running replica.
        assert tree.queue.persist_queue_snapshot(reason="held-before-selection")
        assert _read(tmp_path, tid)["status"] == "scheduled"
        with monkeypatch.context() as stale:
            stale.setattr("ouroboros.task_status._SNAPSHOT_OWNERSHIP_FRESH_SEC", float("-inf"))
            assert _read(tmp_path, tid)["status"] == "running"
    else:
        prepare_split_drive(tmp_path, helper)  # exercise deferred RUNNING publication
    recovery = helper["_working_recovery"]
    recovery.update(started_at=clock[0] - 599.75, model_wait_quota_clock={}, budget_paused_sec=0.0)
    recovery.pop("paused_duration_sec", None)
    if crossing in {"explicit", "explicit-at-put"}:
        helper.update(execution_timeout_sec=600, _execution_handoff_sec=599.75)
    if crossing == "equality":
        helper.update(execution_timeout_sec=600, _execution_handoff_sec=600)
        recovery["started_at"] = clock[0] - 900
    if crossing in {"explicit", "equality"}:
        settle = worker_assignment.settle_execution_carry

        def advancing_carry(task, **kwargs):
            if task["id"] == tid and "_execution_handoff_sec" in task:
                clock[0] += 0.001
            return settle(task, **kwargs)

        monkeypatch.setattr(worker_assignment, "settle_execution_carry", advancing_carry)

    events, outcomes = [], []
    actor.event_queue = SimpleNamespace(put_nowait=events.append)
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
    if crossing == "payer":
        real_payer = budget_resume._root_money_refusal

        def payer(*args, **kwargs):
            assert not tree.queue._queue_lock._is_owned()
            refusal = real_payer(*args, **kwargs)
            clock[0] += 0.5
            return refusal

        monkeypatch.setattr(budget_resume, "_root_money_refusal", payer)
    assert "Resume requested" in join_ledger._resume_child_task(actor, tid)
    eb._handle_budget_resume_child(events.pop(), _bridge(tree, outcomes))
    [answer] = outcomes
    if crossing in {"payer", "equality"}:
        assert answer["error"] == "lifetime_exhausted" and not answer["ok"], answer
        assert eb.budget_hold_fact(helper) == hold
        assert eb.SELECTION_KEY not in helper and "_budget_pause_resume" not in helper
        return

    assert answer["ok"], answer
    assert helper[eb.SELECTION_KEY]["prior_app_stop"] == hold
    writes = []
    if crossing == "put":
        # The selection was granted and the selector actually parked before the later assignment refusal.
        _sleep_app_stop_root(tree, tmp_path, monkeypatch, tasks=[tid], held=False)
        original_mail = owner_mailbox.write_task_message

        def append_off_q(*args, **kwargs):
            assert not tree.queue._queue_lock._is_owned(), "late refusal cannot write mail under Q"
            return original_mail(*args, **kwargs)

        monkeypatch.setattr(owner_mailbox, "write_task_message", append_off_q)
        if mail_fault:
            real_append = owner_mailbox.append_jsonl
            real_live = owner_mailbox.mailbox_reader_live

            def append_once_unconfirmed(path, row, **kwargs):
                if row.get("source_task_id") != tid or not row.get("work_attention"):
                    return real_append(path, row, **kwargs)
                writes.append(row["msg_id"])
                if mail_fault == "before_append" and len(writes) == 1:
                    return False
                written = real_append(path, row, **kwargs)
                return False if mail_fault == "ack_only" and len(writes) == 1 else written

            def status_unavailable_once(*args):
                # The retry must re-read this real recipient, not redirect to its logical ancestor or conclude it ended.
                monkeypatch.setattr(owner_mailbox, "mailbox_reader_live", real_live)
                return None

            monkeypatch.setattr(owner_mailbox, "append_jsonl", append_once_unconfirmed)
            if mail_fault == "status":
                monkeypatch.setattr(owner_mailbox, "mailbox_reader_live", status_unavailable_once)
    before = load_task_result(tmp_path, tid, strict=True)
    if split:
        assert before["status"] == "scheduled" and before["task_attempt"] == helper["_attempt"] - 1
        assert load_task_result(tree.child_drive, tid)["status"] == "running"
        assert _read(tmp_path, tid)["status"] == "running"  # the actual replica contributes without a hold
    real_mark = worker_assignment._mark_launch_row
    marks = []

    def mark(row, projections):
        marked = real_mark(row, projections)
        if row is helper and marked:
            stored = load_task_result(tmp_path, tid, strict=True)
            assert stored["admitted_dispatch"] == "possible"
            assert stored["admitted_dispatch_attempt"] == helper["_attempt"]
            marks.append(stored)
            if crossing == "explicit":
                clock[0] += 0.5  # queued time is excluded before the carry closes
        return marked

    if crossing in {"put", "explicit-at-put"}:
        settle = worker_assignment.settle_execution_carry
        advanced = []

        def finish_preparing(task, **kwargs):
            total = settle(task, **kwargs)
            if task["id"] == tid and not advanced:
                assert len(marks) == 1 and not tree.sent[count:]
                clock[0] += 0.5  # only after the carry closed; this time counts at put
                advanced.append(True)
            return total

        monkeypatch.setattr(worker_assignment, "settle_execution_carry", finish_preparing)
    monkeypatch.setattr(worker_assignment, "_mark_launch_row", mark)
    count = len(tree.sent)
    _worker(tree, 1)
    tree.workers.assign_tasks()
    assert len(marks) == 1
    if crossing == "explicit":
        [packet] = tree.sent[count:]
        assert packet["id"] == tid and "_execution_handoff_sec" not in packet
        assert execution_elapsed_seconds(tree.workers.RUNNING[tid], clock[0]) == pytest.approx(599.751, abs=1e-5)
        assert load_task_result(tmp_path, tid, strict=True)["status"] == "running"
        return

    assert not tree.sent[count:] and tid not in tree.workers.RUNNING
    assert marks[0]["status"] == "scheduled" and marks[0].get("task_attempt") == before.get("task_attempt")
    assert tree.workers.WORKERS[1].busy_task_id is None and len(marks) == 1
    assert worker_assignment._unsent(helper) is None
    assert eb.SELECTION_KEY not in helper and "_budget_pause_resume" not in helper
    assert eb.budget_hold_fact(helper)["door"] == hold["door"] == "app_stop"
    assert helper["_working_recovery"] == recovery
    stored = load_task_result(tmp_path, tid, strict=True)
    assert stored["status"] == "scheduled" and stored.get("task_attempt") == before.get("task_attempt")
    assert stored["admitted_dispatch"] == "possible"
    assert stored["admitted_dispatch_mark"] == marks[0]["admitted_dispatch_mark"]  # no apparent replay safety
    if crossing == "put":
        notice_key = "_app_stop_resume_notice"
        wakes = []
        real_wake = sleep_wake.wake_ready_sleepers

        def wake(*args, **kwargs):
            ready = real_wake(*args, **kwargs)
            wakes.extend(ready)
            return ready

        monkeypatch.setattr(sleep_wake, "wake_ready_sleepers", wake)
        parked = budget_pause.budget_pause_row(tmp_path, "root-1")
        assert parked["state"] == "paused" and not parked.get("sleep_ready")
        assert parked["sleep"]["tasks"] == [tid] and parked["sleep"]["any_mail"] is False
        sleeper = _ctx(tmp_path, "root-1", root="root-1")
        sleeper.task_attempt = parked["task_attempt"]
        sleeper._loop_mailbox_seen_ids = set(parked.get("sleep_seen") or ())
        assert model_sleep.wake_reason(sleeper, model_sleep.selectors(sleeper, tasks=["helper-b"])) == ""

        def drain_notices():
            return [row for row in owner_mailbox.drain_owner_entries(
                tmp_path, "root-1", sleeper._loop_mailbox_seen_ids, sleeper.task_attempt) if row.get("work_attention")]

        if mail_fault in {"before_append", "status"}:
            assert not wake(tree.queue, only="root-1") and not drain_notices()
            assert tree.queue.persist_queue_snapshot(reason="save-refused-handoff-mail")
            if mail_fault == "before_append":
                debt = helper[notice_key]
                stopped = json.loads(tree.queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
                saved = next(row["task"] for row in stopped["pending"] if row["id"] == tid)
                assert saved[notice_key] == debt
                # Reload the real saved queue, with the already-parked root's independent wait unchanged.
                tree.workers.PENDING.clear()
                assert restore_ready_queue(tree.queue) == 3
                helper = next(row for row in tree.workers.PENDING if row["id"] == tid)
                assert helper[notice_key] == debt and eb.budget_hold_fact(helper)["door"] == "app_stop"
            worker_assignment._tick_parked_work(tree.queue)
        else:
            wake(tree.queue, only="root-1")
        [woke] = wakes
        assert woke["ok"] and woke["ready"]["reason"] == f"work_attention:{tid}", woke
        [notice] = drain_notices()
        assert model_sleep.wake_reason(sleeper, model_sleep.selectors(sleeper, tasks=["helper-b"])) == ""
        assert notice["provenance"] == "system" and notice["work_attention"]["error"] == "lifetime_exhausted"
        assert work_stop.read_resume_attempt(tmp_path, tid)["ok"] is True  # the selection was indeed granted
        assert owner_mailbox.acknowledge_task_messages(tmp_path, "root-1", [notice["msg_id"]], wake_id="saved")
        if mail_fault == "ack_only":
            assert helper[notice_key]["episode"] == notice["msg_id"]
            owner_mailbox._mailbox_path(tmp_path, "root-1").unlink()  # only the durable ACK survives the failed receipt
        for _ in range(2):
            worker_assignment._tick_parked_work(tree.queue)
        assert len(wakes) == 1 and not drain_notices()
        assert not helper.get(notice_key) and not any(packet["id"] == tid for packet in tree.sent[count:])
        assert load_task_result(tmp_path, tid, strict=True)["admitted_dispatch_mark"] == marks[0]["admitted_dispatch_mark"]
        assert notice["msg_id"] != marks[0]["admitted_dispatch_mark"]
        if mail_fault == "before_append":
            assert writes == [notice["msg_id"]] * 2
            assert queue_transitions.pending_member_replay_safe(tree.queue, helper) == (
                False, "dispatch_outcome_unknown", "lifetime_exhausted")
            return  # a boot can also add an independent Project verification hold
        if mail_fault:
            assert writes == [notice["msg_id"]]

    refused = tree.queue.resume_budget_paused_task(tid)
    assert not refused["ok"] and refused["error"] == "lifetime_exhausted", refused
    assert refused["message"] == f"Resume refused: {work_stop.APP_STOP_LIFETIME_DETAIL}"
    if crossing == "explicit-at-put" and not explicit_grant:
        unknown = (False, "dispatch_outcome_unknown", "dispatch_unconfirmed")
        with monkeypatch.context() as newer:
            def moved_mark(root, task_id, **kw):
                current = load_task_result(root, task_id, **kw)
                return {**current, "admitted_dispatch_mark": "different-mark"}

            newer.setattr(task_admission, "load_task_result", moved_mark)
            assert queue_transitions.pending_member_replay_safe(tree.queue, helper) == unknown
        other = {**helper, eb.BUDGET_HOLD_KEY: {**eb.budget_hold_fact(helper), "door": "owner_restart"}}
        assert queue_transitions.pending_member_replay_safe(tree.queue, other) == unknown
    tree.workers.assign_tasks()
    assert not any(packet["id"] == tid for packet in tree.sent[count:]) and len(marks) == 1
    if split:
        assert tree.queue.persist_queue_snapshot(reason="late-helper-refusal")
        shown = _read(tmp_path, tid)
        assert shown["status"] == "scheduled" and shown["current_stop"]["state"] == "held"
        assert "_lifetime_before_put_mark" not in shown["current_stop"]
        assert f"Task {tid} [scheduled]" in join_ledger._peek_task(actor, tid)
        with monkeypatch.context() as stale:
            stale.setattr("ouroboros.task_status._SNAPSHOT_OWNERSHIP_FRESH_SEC", float("-inf"))  # at any stamp
            # The possible successor dispatch displaces the old replica without proving a start.
            assert load_task_result(tree.child_drive, tid, strict=True)["status"] == "running"
            assert _read(tmp_path, tid)["status"] == "scheduled"
        write_task_result(tmp_path, tid, "running", task_attempt=helper["_attempt"])
        assert _read(tmp_path, tid)["status"] == "running"  # the started successor beats the older PENDING snapshot
        write_task_result(tmp_path, tid, "completed", result="A real terminal")
        assert _read(tmp_path, tid)["status"] == "completed"


@pytest.mark.parametrize("grant", ["current", "none", "superseded"])
def test_intermediate_parent_can_choose_under_a_live_root_grant_after_leaving_running(tmp_path, monkeypatch, grant):
    from ouroboros.tools import join_ledger
    from supervisor import events_budget as eb

    tree = _app_stop_tree(tmp_path, monkeypatch, already_asleep=True, nested=True)
    dispatch = _wake_app_stop_root(tree, tmp_path, monkeypatch, explicit=grant != "none")
    live = eb.live_root_resume_grant(tree.queue, "root-1", tmp_path)
    assert bool(live) == (grant != "none")
    events, outcomes = [], []
    actor = _root_ctx(tmp_path)
    actor.model_wait_context.task = dispatch
    actor.event_queue = SimpleNamespace(put_nowait=events.append)
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
    assert "Resume requested" in join_ledger._resume_child_task(actor, "helper-b")
    eb._handle_budget_resume_child(events.pop(), _bridge(tree, outcomes))
    assert outcomes.pop()["ok"]
    _worker(tree, 1)
    tree.workers.assign_tasks()
    actor = _ctx(tmp_path, "helper-b", root="root-1")
    actor.model_wait_context.task = tree.sent[-1]
    actor.event_queue = SimpleNamespace(put_nowait=events.append)
    assert actor.model_wait_context.task["id"] == "helper-b"
    assert "Resume requested" in join_ledger._resume_child_task(actor, "helper-a")
    request = events.pop()
    assert request["requester_phase_generation"] == tree.workers.RUNNING["helper-b"]["phase_generation"]
    tree.workers.RUNNING.pop("helper-b")  # its physical exit beats processing of the already addressed request
    [child] = [row for row in tree.workers.PENDING if row["id"] == "helper-a"]
    if grant == "superseded":
        child[eb.BUDGET_HOLD_KEY]["root_grant_id"] = "a-superseded-root-grant"
    eb._handle_budget_resume_child(request, _bridge(tree, outcomes))
    [outcome] = outcomes
    if grant == "current":
        assert outcome["ok"] and not eb.budget_hold_fact(child)
        assert child[eb.SELECTION_KEY]["root_grant_id"] == live["grant_id"]
        assert child[eb.SELECTION_KEY]["root_resume_generation"] == live["generation"]
    else:
        assert eb.budget_hold_fact(child) and eb.SELECTION_KEY not in child
        assert outcome["error"] == ("child_resume_request_stale" if grant == "none" else "root_resume_generation_stale")


@pytest.mark.parametrize("warm_child", [False, True], ids=["saved-work", "saved-sleep"])
@pytest.mark.parametrize("returned", [False, True], ids=["waiting", "resumed"])
def test_warm_return_does_not_block_root_selections_under_the_same_dispatch(tmp_path, monkeypatch, warm_child, returned):
    from ouroboros import model_sleep, owner_wait
    from ouroboros.tools import join_ledger
    from supervisor import events_budget as eb, worker_owner_wait

    tree = _app_stop_tree(tmp_path, monkeypatch, already_asleep=True, warm_child=warm_child)
    dispatch = _wake_app_stop_root(tree, tmp_path, monkeypatch)
    assert not eb.live_root_resume_grant(tree.queue, "root-1", tmp_path)
    events, outcomes, commands = [], [], []
    actor = _root_ctx(tmp_path)
    actor.model_wait_context.task = dispatch
    actor.event_queue = SimpleNamespace(put_nowait=events.append)
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
    assert "Resume requested" in join_ledger._resume_child_task(actor, "helper-b")
    eb._handle_budget_resume_child(events.pop(), _bridge(tree, outcomes))
    assert outcomes.pop()["ok"]

    # Submit the second request before the park on the same dispatch, holding its event for the interleaving.
    assert "Resume requested" in join_ledger._resume_child_task(actor, "helper-a")
    assert model_sleep.request_sleep(actor, model_sleep.selectors(actor, wake_after_sec=3600), "warm")["reason"] == "sleep_armed"
    meta = tree.workers.RUNNING["root-1"]
    actor.task_attempt = meta["attempt"]
    checkpoint = owner_wait.checkpoint_owner_wait(actor, [{"role": "user", "content": "wait"}], {}, {}, 1, [], set())
    model_sleep.begin(actor)
    checkpoint.update(sleep_started_at=actor._model_sleep_started, budget_paused_sec=float(meta.get("budget_paused_sec") or 0.0))
    slot = tree.workers.WORKERS[meta["worker_id"]]
    slot.proc = SimpleNamespace(pid=77, is_alive=lambda: True)
    slot.in_q = SimpleNamespace(put=commands.append)
    frame = {"task_id": "root-1", "wait_id": checkpoint["wait_id"], "task_attempt": meta["attempt"],
             "worker_id": slot.wid, "pid": 77}
    worker_owner_wait.handle_owner_wait({**frame, "phase": "park", "checkpoint": checkpoint}, tree.sup)
    assert commands[-1]["phase"] == "parked" and meta["owner_wait"]["state"] == "waiting"
    if returned:
        worker_owner_wait.handle_owner_wait({**frame, "phase": "resume"}, tree.sup)
        worker_owner_wait.grant_warm_returns()
        assert commands[-1]["phase"] == "resume_granted" and meta["owner_wait"]["state"] == "resumed"
    assert events[-1]["requester_phase_generation"] == meta["phase_generation"]
    eb._handle_budget_resume_child(events.pop(), _bridge(tree, outcomes))
    [outcome] = outcomes
    child = next(row for row in tree.workers.PENDING if row["id"] == "helper-a")
    if returned:
        assert outcome["ok"] and not eb.budget_hold_fact(child)
        selection = child["_budget_pause_resume" if warm_child else eb.SELECTION_KEY]
        assert selection["selected_by"] == "root-1" and not selection.get("root_grant_id")
    else:
        assert outcome["error"] == "child_resume_request_stale" and eb.budget_hold_fact(child)


def test_helpers_held_since_an_app_stop_let_the_owner_pause_of_their_sleeping_root_settle_and_resume(
        tmp_path, monkeypatch):
    """The owner pauses the tree of a sleeping root whose two helpers an earlier application stop holds for an
    explicit Resume. Their own holds keep them undispatched, so the Pause settles and the owner's Resume reaches
    the root; its grant is consumed, it is shown each helper held, and its own ``resume_child_task`` selects one
    through the supervisor; the other stays held, and its own selection refuses once its saved source no longer
    verifies, the root running on. Reproduces 13 Nov 2026: the census read each held helper's
    admitted launch claim as dispatchable work, the root's Resume refused ``owner_pause_effects_unsettled`` and a
    helper's own Resume ``selection_owner_held``."""
    from ouroboros import budget_pause, owner_pause
    from ouroboros.tools import control_events, join_ledger
    from ouroboros.tools.control_task_results import _wait_for_tasks
    from supervisor.events_budget import HOLD_SAVED_WORK, _handle_budget_resume_child, budget_hold_fact
    from supervisor.owner_pause_control import request_owner_pause

    tree = _app_stop_tree(tmp_path, monkeypatch)
    assert request_owner_pause("root-1", request_id="tree-pause")["ok"]
    settled = owner_pause.read_fence(tmp_path, "root-1")["state"]
    resumed = tree.queue.resume_budget_paused_task("root-1")
    assert (settled, resumed["ok"]) == ("paused", True), (settled, resumed)
    tree.workers.assign_tasks()
    assert tree.sent[-1]["id"] == "root-1", "the root alone runs again"
    meta = tree.workers.RUNNING["root-1"]
    ctx, limit = _loop_ctx(tmp_path, "root-1", attempt=meta["attempt"])
    _consume(monkeypatch, ctx, limit, meta["task"]["_budget_pause_resume"])
    assert budget_pause.budget_pause_row(tmp_path, "root-1")["grant"]["consumed_at"]

    root = _root_ctx(tmp_path)
    waited = json.loads(_wait_for_tasks(root, list(HELPERS), timeout_sec=0))
    assert waited["early_return"]["reason"] == "dependency_held", waited
    assert {row["task_id"]: row["door"] for row in waited["early_return"]["held"]} == {
        task_id: "resume_child_task" for task_id in HELPERS}
    events, outcomes = [], []
    monkeypatch.setattr(control_events, "_emit_control_event", lambda _ctx, evt: events.append(evt) or "live")
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_k: None)
    join_ledger._resume_child_task(root, "helper-a", reason="still needed")
    _handle_budget_resume_child(events[0], _bridge(tree, outcomes))
    assert outcomes[-1]["ok"] is True, outcomes[-1]
    _worker(tree, 1)
    tree.workers.assign_tasks()
    assert [row["id"] for row in tree.sent[-2:]] == ["root-1", "helper-a"], "the same id, never its sibling"
    assert tree.sent[-1]["_working_recovery"]["source_ref"], "it continues its saved work"
    [sibling] = [row for row in tree.workers.PENDING if row["id"] == "helper-b"]
    assert budget_hold_fact(sibling)["reason"] == HOLD_SAVED_WORK, "its sibling stays held"
    # The child's own selection still proves its source; that refusal never reaches the root (#3347).
    sibling["_working_recovery"]["source_ref"] = {**sibling["_working_recovery"]["source_ref"], "sha256": "0" * 64}
    join_ledger._resume_child_task(root, "helper-b", reason="still needed")
    _handle_budget_resume_child(events[-1], _bridge(tree, outcomes))
    _worker(tree, 2)
    tree.workers.assign_tasks()
    assert (outcomes[-1]["ok"], outcomes[-1]["error"]) == (False, "dispatch_outcome_unknown"), outcomes[-1]
    assert [row.get("id") for row in tree.sent].count("helper-b") == 1 and {"root-1", "helper-a"} == set(
        tree.workers.RUNNING), "an unproven saved source never dispatches; the running root is untouched"


def _continued(tree, tmp_path):
    """The first episode ends on a technical interruption while its helpers stay held, and the owner's Continue
    runs the next episode of the same work: a new root that names its predecessor (``owner_continue``)."""
    import time

    from ouroboros.task_results import STATUS_INTERRUPTED, STATUS_RUNNING, write_task_result

    tree.workers.RUNNING.pop("root-1")
    write_task_result(tmp_path, "root-1", STATUS_INTERRUPTED, chat_id=0, root_task_id="root-1", result="interrupted")
    metadata = {"continuation": {"predecessor_task_id": "root-1"}}
    write_task_result(tmp_path, "root-2", STATUS_RUNNING, chat_id=0, root_task_id="root-2", metadata=metadata)
    task = {"id": "root-2", "type": "task", "chat_id": 0, "root_task_id": "root-2", "_attempt": 1, "metadata": metadata}
    tree.workers.RUNNING["root-2"] = {"task": task, "attempt": 1, "started_at": time.time(), "worker_id": 0}
    tree.workers.WORKERS[0].busy_task_id = "root-2"
    ctx, limit = _loop_ctx(tmp_path, "root-2")
    ctx.task_metadata, ctx._loop_mailbox_seen_ids = metadata, set()
    return ctx, limit


def _cold_sleep(tree, tmp_path, monkeypatch, ctx, limit, **chosen):
    """The episode's own cold sleep: requested (a hold it was not shown answers first), parked at the round
    boundary under its exact pause, and queued again with the saved selection."""
    from ouroboros import budget_pause, model_sleep
    from supervisor.events_budget import install_exact_budget_pause
    from tests._budget_pause_exact_helpers import _fast_hold, _mock_pause_observation

    outcome = model_sleep.request_sleep(ctx, model_sleep.selectors(ctx, **chosen), "cold")
    if outcome["reason"] == "dependency_held":
        assert all("door" not in row for row in outcome["held"]), "neither its root nor its parent: no door"
        model_sleep.hold_notice(ctx, outcome["held"])
        _deliver(ctx, json.dumps(outcome))
        outcome = model_sleep.request_sleep(ctx, model_sleep.selectors(ctx, **chosen), "cold")
    assert outcome["reason"] == "sleep_armed" and outcome["mode"] == "cold", outcome
    _fast_hold(monkeypatch, budget_pause)
    _mock_pause_observation(monkeypatch, budget_pause, [])
    with pytest.raises(budget_pause.BudgetPauseRequested) as raised:
        budget_pause.enter_cold_sleep(limit)
    budget_pause.end_dispatch_fence("root-2")
    install_exact_budget_pause(tree.sup, "root-2", budget_pause.exact_pause_marker(raised.value.pause)["checkpoint"])
    assert tree.queue.persist_queue_snapshot(reason="cold-sleep")


@pytest.mark.parametrize("chosen", [{"tasks": ["child-run"]}, {"wake_after_sec": 3600}])
def test_a_cold_sleep_names_on_the_owner_line_only_the_held_helper_it_chose(tmp_path, monkeypatch, chosen):
    from tests._work_projection_shared import state_fields

    tree = _held_tree(tmp_path, monkeypatch)
    ctx, limit = _continued(tree, tmp_path)
    _cold_sleep(tree, tmp_path, monkeypatch, ctx, limit, **chosen)
    [row] = [row for row in tree.workers.PENDING if row["id"] == "root-2"]
    assert row["_budget_pause"]["sleep"]["mode"] == "cold"
    [work] = [work for work in state_fields(tmp_path)["works"] if work["episode"]["task_id"] == "root-2"]
    assert (work["activity"], work["because"][0]["code"]) == ("waiting", "sleeping"), "the sleep keeps its word"
    # The ended episode's held helpers are the owner's to select, whatever the sleep chose: the line adds no turn.
    assert sorted((entry["task_id"], entry["code"]) for entry in work["turn"]) == [
        ("child-new", "awaiting_selection"), ("child-run", "awaiting_selection")]
    held = [(tail["code"], tail["ids"], tail["state"], tail["text"]) for tail in work["tails"] if tail["kind"] == "helper"]
    if chosen.get("tasks"):  # this episode is neither the helper's root nor its parent: no releaser is named
        assert held == [("awaited_helpers_paused", ["child-run"], "held", "1 subagent it waits for is paused")], held
    else:  # never inferred from every paused member of the work
        assert held == [], work["tails"]


def test_a_warm_sleep_of_the_root_names_its_held_child_and_that_ouroboros_resumes_it(tmp_path, monkeypatch):
    """The real warm park (``owner_wait.checkpoint_owner_wait``, the supervisor's ``handle_owner_wait``) of the
    resumed root on its own held child: the root holds the child's request door, so its mind is named."""
    import time

    from ouroboros import model_sleep, owner_wait
    from ouroboros.tools.control_task_results import _await_messages
    from supervisor.worker_owner_wait import handle_owner_wait
    from tests._work_projection_shared import state_fields

    tree = _held_tree(tmp_path, monkeypatch)
    root = _root_ctx(tmp_path)
    shown = json.loads(_await_messages(root, mode="warm", tasks=["child-run"]))
    assert shown["reason"] == "dependency_held" and shown["held"][0]["door"] == "resume_child_task"
    _deliver(root, _published(root))
    assert json.loads(_await_messages(root, mode="warm", tasks=["child-run"]))["reason"] == "sleep_armed"
    meta = tree.workers.RUNNING["root-1"]
    root.task_attempt = meta["attempt"]
    checkpoint = owner_wait.checkpoint_owner_wait(root, [{"role": "user", "content": "wait"}], {}, {}, 1, [], set())
    # The clock fields the loop carries into its park: the sleep's start (``wait_after_tools``) and the paused
    # total the resumed loop adopted from its handoff (no model wait clock runs in this harness).
    model_sleep.begin(root)
    checkpoint["sleep_started_at"] = root._model_sleep_started
    checkpoint["budget_paused_sec"] = float(meta.get("budget_paused_sec") or 0.0)
    tree.workers.WORKERS[0] = SimpleNamespace(wid=0, proc=SimpleNamespace(pid=77, is_alive=lambda: True),
                                              busy_task_id="root-1", reaping=False, active_capacity=True,
                                              in_q=SimpleNamespace(put=lambda _command: None))
    meta["worker_id"], meta["started_at"] = 0, time.time() - 10
    handle_owner_wait({"task_id": "root-1", "wait_id": checkpoint["wait_id"], "task_attempt": meta["attempt"],
                       "worker_id": 0, "pid": 77, "phase": "park", "checkpoint": checkpoint},
                      SimpleNamespace(RUNNING=tree.workers.RUNNING, WORKERS=tree.workers.WORKERS, DRIVE_ROOT=tmp_path))
    assert meta["owner_wait"]["state"] == "waiting" and meta["owner_wait"]["sleep"]["tasks"] == ["child-run"]
    [work] = [work for work in state_fields(tmp_path)["works"] if work["episode"]["task_id"] == "root-1"]
    assert (work["activity"], work["because"][0]["code"], work["turn"]) == ("waiting", "sleeping", [])
    assert [(tail["code"], tail["ids"], tail["text"]) for tail in work["tails"] if tail["kind"] == "helper"] == [
        ("awaited_helpers_mind", ["child-run"], "1 subagent it waits for is paused until Ouroboros resumes it")]


def test_an_unreadable_root_resume_basis_is_said_waited_on_once_and_its_recovery_is_shown_again(tmp_path, monkeypatch):
    """The identity's root basis is unreadable while the child's own stop reads: the proven stop stands, the
    projection says the basis is unknown, one showing then a deliberate wait holds, and the real basis, once
    it reads again, is new information. No fail-closed showing, retry, Resume or acknowledgement gate."""
    from ouroboros import budget_pause
    from ouroboros.tools.control_task_results import _await_messages

    _held_tree(tmp_path, monkeypatch)
    readable = _read(tmp_path, "child-run")["current_stop"]
    assert "resume_basis" not in readable
    real = budget_pause.budget_pause_row

    def unreadable(root, task_id):
        if task_id == "root-1":
            raise OSError("the root's control row is unreadable")
        return real(root, task_id)

    root, kept = _root_ctx(tmp_path), ("state", "cause", "scope", "code", "release")
    with monkeypatch.context() as patch:
        patch.setattr(budget_pause, "budget_pause_row", unreadable)
        stop = _read(tmp_path, "child-run")["current_stop"]
        assert {key: stop[key] for key in kept} == {key: readable[key] for key in kept}, "the child's stop stands"
        assert stop["resume_basis"] == "unreadable", "the identity's uncertainty is said, not erased"
        assert stop["identity"] != readable["identity"]
        assert _read(tmp_path, "child-run")["current_stop"]["identity"] == stop["identity"], "one stable token"
        shown = json.loads(_await_messages(root, mode="warm", tasks=["child-run"]))
        assert shown["reason"] == "dependency_held"
        assert (shown["held"][0]["resume_basis"], shown["held"][0]["door"]) == ("unreadable", "resume_child_task")
        _deliver(root, _published(root))
        assert json.loads(_await_messages(root, mode="warm", tasks=["child-run"]))["reason"] == "sleep_armed", \
            "shown once with its uncertainty, the deliberate wait then stands"
        root._model_sleep = root._owner_wait_requested = None
    renewed = json.loads(_await_messages(root, mode="warm", tasks=["child-run"]))
    assert renewed["reason"] == "dependency_held", "the recovered real generation is new information"
    assert "resume_basis" not in renewed["held"][0] and renewed["held"][0]["identity"] == readable["identity"]
    _deliver(root, _published(root))
    assert json.loads(_await_messages(root, mode="warm", tasks=["child-run"]))["reason"] == "sleep_armed"


def _section(text, header):
    """The rows under one bracketed header of the absorption reminder."""
    if header not in text:
        return []
    return [line for line in text.split(header, 1)[1].split("\n\n[", 1)[0].splitlines() if line.startswith("- ")]


_HELD_HEADER, _RUNNING_HEADER = "[HELD BY A CURRENT STOP", "[STILL RUNNING"


def test_the_absorption_reminder_names_each_held_child_held_with_the_stop_its_parent_may_act_on(
        tmp_path, monkeypatch):
    """Astra's R2 advisory, after an actual root-only Resume: the reminder the root reads before finalizing
    (``loop_delivery``'s consumer) lists each retained child its current stop holds apart from what still runs,
    with that stop and its request door, as ``get_task_result`` shows it. When it fires and what it absorbs stay."""
    from ouroboros.loop import _compute_subagent_handoff
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from ouroboros.tools.control_task_results import _get_task_result

    _held_tree(tmp_path, monkeypatch)
    write_task_result(tmp_path, "child-plain", STATUS_RUNNING, chat_id=0, parent_task_id="root-1",
                      root_task_id="root-1", delegation_role="subagent")  # an ordinary child that simply runs
    ctx = SimpleNamespace(task_metadata={"budget_drive_root": str(tmp_path), "root_task_id": "root-1"},
                          budget_drive_root=str(tmp_path), drive_root=str(tmp_path), task_id="root-1")
    text = _compute_subagent_handoff(SimpleNamespace(_ctx=ctx), tmp_path, "root-1", "done")
    held, running = _section(text, _HELD_HEADER), _section(text, _RUNNING_HEADER)
    assert [row.split(":", 1)[0] for row in held] == ["- child-run", "- child-new"]
    assert [row.split(":", 1)[0] for row in running] == ["- child-plain"], "no held child reads as running"
    assert "current_stop" not in running[0], "a child no stop holds says nothing more"
    reader = _outcome(_get_task_result(_root_ctx(tmp_path), "child-run"))["current_stop"]
    shown = json.loads(held[0].split("current_stop=", 1)[1].rsplit(", child_result_sha256=", 1)[0])
    assert shown == reader and shown["door"] == "resume_child_task", "the same stop and door the reader shows"
    assert "scheduled" in held[0], "the queue status stays what it is"
    assert _compute_subagent_handoff(SimpleNamespace(_ctx=ctx), tmp_path, "root-1", "done") == "", \
        "fires once per change, as before"


def test_the_absorption_reminder_names_a_door_only_where_the_parent_may_ask_and_absorbs_as_before():
    """Only a held member stop the mind may release offers its door; Panic's, a tree's and a stale queue's do
    not. A stop that settles a still running child rides beside it there; a finished child is absorbed as before."""
    from ouroboros.task_status import format_subagent_absorption_message

    def child(task_id, status="scheduled", **stop):
        return {"task_id": task_id, "parent_task_id": "P", "root_task_id": "P", "status": status, "result": "",
                **({"current_stop": {"state": "held", "scope": "member", "release": "mind", "identity": task_id,
                                     **stop}} if stop else {})}

    text = format_subagent_absorption_message([
        child("door", cause="awaiting_selection"), child("panic", release="owner", cause="panic"),
        child("tree", scope="tree", cause="pause"), child("stale", queue_freshness="stale"),
        child("settling", status="running", state="pausing"), child("plain", status="running"),
        {**child("done", status="completed"), "result": "the finished work"},
    ], parent_task_id="P")
    held = {row.split(":", 1)[0][2:]: row for row in _section(text, _HELD_HEADER)}
    running = {row.split(":", 1)[0][2:]: row for row in _section(text, _RUNNING_HEADER)}
    assert list(held) == ["door", "panic", "tree", "stale"] and list(running) == ["settling", "plain"]
    assert [name for name, row in held.items() if '"door": "resume_child_task"' in row] == ["door"]
    assert '"state": "pausing"' in running["settling"] and "current_stop" not in running["plain"]
    assert "## child done (" in text and "the finished work" in text


def test_a_child_only_a_project_hold_keeps_is_held_for_its_parent_beside_that_hold():
    """A queued child no stop holds but a Project hold keeps (``project_admission_hold``) is listed held by the
    reminder its parent absorbs from, with that hold, as a child a stop holds is; the compact wait projection and
    get_task_result's summary carry the hold beside any current stop, never in its place. A child neither keeps
    still runs and says nothing more."""
    from ouroboros.project_admission import ASSIGNMENT_UNPROVEN, project_hold_fact
    from ouroboros.task_status import format_subagent_absorption_message
    from ouroboros.tools.control_task_results import _compact_child_projection, _subtask_outcome_summary

    hold = project_hold_fact({"_project_admission_restore_hold": {"reason": ASSIGNMENT_UNPROVEN, "detail": "saved"}})
    stop = {"state": "held", "scope": "member", "release": "mind", "identity": "both", "cause": "pause"}

    def child(task_id, status="scheduled", **facts):
        return {"task_id": task_id, "parent_task_id": "P", "root_task_id": "P", "status": status, "result": "",
                **facts}

    project = child("project", project_admission_hold=hold)
    both = child("both", project_admission_hold=hold, current_stop=stop)
    text = format_subagent_absorption_message([project, both, child("plain", status="running")], parent_task_id="P")
    held = {row.split(":", 1)[0][2:]: row for row in _section(text, _HELD_HEADER)}
    running = {row.split(":", 1)[0][2:]: row for row in _section(text, _RUNNING_HEADER)}
    assert list(held) == ["project", "both"] and list(running) == ["plain"]
    assert "current_stop" not in held["project"] and "project_admission_hold" not in running["plain"]
    shown = held["project"].split("project_admission_hold=", 1)[1].rsplit(", child_result_sha256=", 1)[0]
    assert json.loads(shown) == hold
    assert held["both"].index("current_stop=") < held["both"].index("project_admission_hold=")  # a fact apart
    for data in (project, both):
        compact, summary = _compact_child_projection(data["task_id"], data, None), json.loads(
            _subtask_outcome_summary(data))
        assert compact["project_admission_hold"] == summary["project_admission_hold"] == hold
    assert _compact_child_projection("both", both, None)["current_stop"] == stop
    assert "current_stop" not in json.loads(_subtask_outcome_summary(project))


def test_archive_refusal_outlives_its_source_but_not_a_stronger_carrier():
    from ouroboros.work_stop import archive_source_state

    refused = {"_working_recovery": {"refusal": {"reason": "restore_refused:saved_work_unverified"}}}
    assert archive_source_state(refused) == "held"
    assert archive_source_state({
        "_working_recovery": {**refused["_working_recovery"], "source_ref": {"path": "kept"}}
    }) == "held"
    for carrier in ("_budget_pause", "_budget_pause_resume", "_owner_wait_resume"):
        assert archive_source_state({**refused, carrier: {"id": "owner"}}) == ""
    assert archive_source_state({**refused, "_budget_pause_hold": {"reason": "panic_hold"}}) == ""


def test_a_verified_timeout_retry_root_actor_keeps_the_archive_refusal_reason(tmp_path, monkeypatch):
    from ouroboros import owner_pause
    from ouroboros.budget_pause import exact_pause_marker
    from ouroboros.gateway.state import _raw_work_facts
    from ouroboros.gateway.work_status import classify_member
    from ouroboros.work_stop import parked_stop_view, stop_presentation

    marker = exact_pause_marker({"scope": "root", "root_task_id": "r", "pause_id": "p",
                                 "task_attempt": 1, "reason": "owner"})
    marker.update(fence_id="f", refusal={"reason": "restore_refused:saved_work_unverified"},
                  settled={"pause_id": "p", "task_attempt": 1})
    task = {"id": "r-retry", "root_task_id": "r", "_attempt": 2, "_budget_pause": marker,
            "_working_recovery": {"refusal": {"reason": "restore_refused:saved_work_unverified"}}}
    fences = {"owner": {"state": "requested", "fence_id": "f", "by": {"actor": "owner"}}}
    assert stop_presentation(task, fences)["reason"]["code"] == "paused_by_owner"
    view = stop_presentation(task, fences, root_actor=True)
    assert view["reason"]["code"] == "saved_work_unverified"
    assert view["stop"]["scope"] == "tree"
    newer = {"owner": {"state": "paused", "fence_id": "new", "by": {"actor": "owner"}}}
    assert stop_presentation(task, newer, root_actor=True)["reason"]["code"] == "paused_by_owner"
    # The second census pass receives the first pass's checked fact privately; the public stop stays closed.
    monkeypatch.setattr(owner_pause, "member_fence", lambda _ctx: fences["owner"])
    monkeypatch.setattr(owner_pause, "root_actor", lambda _root, logical, physical: (logical, physical) == ("r", "r-retry"))
    first = parked_stop_view(tmp_path, task, task["id"], {})
    row = {"activity_id": task["id"], "phase": "budget_paused", "stop": first["stop"], "refusal": first["refusal"]}
    second = classify_member(row, _raw_work_facts(task, pending=True, view=first))
    assert second["reasons"][0]["code"] == first["reason"]["code"] == "saved_work_unverified"
    assert second["stop"] == first["stop"]


def test_execution_observation_uses_the_same_dispatch_priority(tmp_path):
    from ouroboros.task_status import task_execution_observation
    from ouroboros.utils import utc_now_iso

    refusal = {"reason": "restore_refused:saved_work_unverified"}

    def snapshot(task):
        return {"generation": "g", "_queue_alive": {"generation": "g", "ts": utc_now_iso()},
                "pending": [{"id": "t", "task": task}], "running": []}

    row = {"id": "t", "_attempt": 2, "_working_recovery": {"refusal": refusal}}
    result = {"task_id": "t", "status": "running", "task_attempt": 1, "admitted_dispatch_attempt": 1}
    observed = task_execution_observation(tmp_path, result, queue_snapshot=snapshot(row))
    assert (observed["state"], observed["reason"]) == ("held", "archive_recovery_held")
    result["admitted_dispatch_attempt"] = 2
    assert task_execution_observation(tmp_path, result, queue_snapshot=snapshot(row))["state"] == "held"
    result["task_attempt"] = 2
    observed = task_execution_observation(tmp_path, result, queue_snapshot=snapshot(row))
    assert (observed["state"], observed["status"]) == ("active", "running")
