"""The body records/collects a run while its semantic author is not executing."""
from __future__ import annotations

import copy
import json
import threading
import time
from types import SimpleNamespace

import pytest

from tests._delegate_capture_child import capture_child, driven_runtime as _driven_runtime, terminal  # noqa: F401
from tests._run_wait_shared import wake_now

from ouroboros import delegate_collection as body
from ouroboros import delegate_custody as custody
from ouroboros import delegate_custody_current as current

driven_runtime = _driven_runtime


def started(root, rid="run-one", tid="task-one", **kwargs):
    entry = custody.RunCustody(run_id=rid, task_id=tid, invocation_id="inv-" + rid,
        route_id="test", model="test", access="readonly", mode="ask", ledger_root=str(root), **kwargs)
    assert custody.record_started(root, entry)
    return current.run(root, rid)


@pytest.fixture
def money(monkeypatch):
    from ouroboros import usage_accounting
    calls = []
    monkeypatch.setattr(usage_accounting, "record_subscription_session", lambda *a, **kw: calls.append((a, kw)))
    return calls


def test_terminal_is_source_fact_before_money_and_survives_started_replay(tmp_path, money):
    entry = started(tmp_path, root_task_id="root-task", parent_task_id="parent-task")
    assert body.observe_run(tmp_path, entry, terminal())
    now = current.run(tmp_path, entry.run_id)
    assert now.terminal_state == "succeeded" and now.terminal_source
    assert not now.settled and not now.ledger_recorded and not money
    assert custody.record_started(tmp_path, entry)
    assert current.run(tmp_path, entry.run_id).terminal_source == now.terminal_source
    assert not body.observe_run(tmp_path, entry, {"summary": {"state": "running"}, "lastSeq": 3})
    assert current.run(tmp_path, entry.run_id).terminal_state == "succeeded"
    folded = current.fold(list(custody.custody_rows(tmp_path)))
    assert folded["runs"][entry.run_id][0]["terminal_source"] == now.terminal_source
    terminal_only = [row for row in custody.custody_rows(tmp_path) if row.get("type") == custody.TERMINAL_OBSERVED]
    reduced = current.fold(terminal_only)["runs"][entry.run_id][0]
    assert reduced["invocation_id"] == entry.invocation_id
    assert reduced["root_task_id"] == "root-task" and reduced["parent_task_id"] == "parent-task"


def test_background_retains_small_output_without_eof_or_retirement(tmp_path, money):
    entry = started(tmp_path, project_id="project", project_owned=True)
    result = body.collect_terminal(tmp_path, entry.run_id, detail=terminal())
    now = current.run(tmp_path, entry.run_id)
    assert result["status"] == "collected"
    assert now.settled and now.ledger_recorded and len(money) == 1
    [bill] = [row for row in custody.custody_rows(tmp_path) if row["type"] == custody.SETTLED]
    assert "terminal_read_owed" not in bill
    assert now.output_source and now.output_complete and not now.output_consumed
    assert now.project_owned and not now.unread_disclosed
    assert body.retained_payload(tmp_path, now)["primary_output"]["text"] == "complete answer"
    body.collect_terminal(tmp_path, entry.run_id)
    assert len(money) == 1


def test_money_failure_does_not_erase_execution_or_output(tmp_path, monkeypatch):
    from ouroboros import usage_accounting
    monkeypatch.setattr(usage_accounting, "record_subscription_session",
                        lambda *a, **kw: (_ for _ in ()).throw(OSError("busy")))
    entry = started(tmp_path)
    result = body.collect_terminal(tmp_path, entry.run_id, detail=terminal())
    now = current.run(tmp_path, entry.run_id)
    assert result["status"] == "pending"
    assert now.terminal_state == "succeeded" and now.output_complete
    assert not now.ledger_recorded and not now.settled and not now.output_consumed
    assert entry.run_id in current.runs(tmp_path, "state=?", (current.HELD,))


def test_collection_reads_source_version_after_acquiring_the_result_lock(tmp_path, monkeypatch, money):
    from ouroboros import platform_layer
    entry = started(tmp_path)
    assert body.observe_run(tmp_path, entry, terminal(text="earlier answer"))
    acquire = platform_layer.acquire_exclusive_file_lock
    def refreshed(lock, **kwargs):
        assert body.observe_run(tmp_path, entry, terminal(text="latest answer", seq=5))
        return acquire(lock, **kwargs)
    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", refreshed)
    body.collect_terminal(tmp_path, entry.run_id)
    fresh = current.run(tmp_path, entry.run_id)
    assert body.retained_payload(tmp_path, fresh)["primary_output"]["text"] == "latest answer"
    assert fresh.output_terminal_sha == fresh.terminal_source["sha256"]


def remote_shell(entry, folder, monkeypatch):
    """A remote engine's gateway with no transport: its fact mirror lands in ``folder``, its catalog announces no
    earlier-output opt-in (so reading an answer asks no endpoint) and nothing may poll status again."""
    from ouroboros import remote_deadline, remote_engines

    gateway = object.__new__(remote_engines.RemoteEngineGateway)
    gateway.engine_ref = entry.engine_ref
    monkeypatch.setattr(remote_deadline, "note_run_end", lambda *_a, **_kw: None)
    monkeypatch.setattr(gateway, "get_run", lambda *_a, **_kw: pytest.fail("do not poll status again"))
    monkeypatch.setattr(gateway, "operations", lambda *_a, **_kw: [])
    monkeypatch.setattr(gateway, "mirror_run_facts", lambda *_a, names=(), **_kw: (folder, {"state": "mirrored"}))
    return gateway


def test_late_remote_fact_mirror_reaches_receipt_without_resettling(tmp_path, monkeypatch, money):
    from ouroboros.delegate_terminal import _answer_locators

    entry = started(tmp_path, engine_ref={"kind": "remote"})
    short = terminal()
    short["summary"].update(remoteRunDir="/synthetic/run", remoteArtifacts={"state": "deferred"})
    folder = tmp_path / "mirror" / "final" / "synthetic"
    folder.mkdir(parents=True)
    gateway = remote_shell(entry, folder, monkeypatch)
    assert custody.settle_run(tmp_path, gateway, entry, short)["settled"]
    before = current.run(tmp_path, entry.run_id)
    assert "run_dir" not in before.engine_locator

    body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)
    after = current.run(tmp_path, entry.run_id)
    receipt = _answer_locators(tmp_path, after)
    assert receipt["engine_locator"]["run_dir"] == str(folder)
    assert receipt["terminal_observation"]["sha256"] == before.terminal_source["sha256"] == after.output_terminal_sha
    assert after.terminal_source == before.terminal_source and after.engine_locator == before.engine_locator
    assert body.retained_payload(tmp_path, after)["primary_output"]["text"] == "complete answer"
    assert len(money) == 1
    assert sum(row.get("type") == custody.SETTLED for row in custody.custody_rows(tmp_path)) == 1


def stored_receipt(root, task_id):
    """The one run's closing receipt in a finished task's stored result: what the readers of that task are told."""
    from ouroboros.task_results import load_task_result

    [row] = load_task_result(root, task_id)["delegate_terminal_reconciliation"]["terminal_runs"]
    return row


def told_by_get_task_result(root, task_id):
    """The same receipt as ``get_task_result`` tells it to the parent that reads the finished task."""
    from ouroboros.tools import control_task_results as results

    ctx = SimpleNamespace(drive_root=root, budget_drive_root=root, task_id="parent", task_attempt=1,
                          task_metadata={"budget_drive_root": str(root), "root_task_id": "parent"},
                          _loop_mailbox_seen_ids=set(), owner_wait_callback=lambda *_a, **_kw: None)
    shown = results._get_task_result(ctx, task_id)
    outcome = shown.split("[SUBTASK_OUTCOME]\n", 1)[1].split("\n[/SUBTASK_OUTCOME]", 1)[0]
    [row] = json.loads(outcome)["delegated_custody"]["terminal_runs"]
    return row


def refresh_triggers(monkeypatch):
    """Every addressed refresh of a terminal receipt from here on, as ``(task, trigger)``; each still runs."""
    from ouroboros import delegate_terminal

    seen, refresh = [], delegate_terminal.refresh_terminal_reconciliation

    def watched(root, task_id, **kwargs):
        seen.append((task_id, kwargs.get("trigger")))
        return refresh(root, task_id, **kwargs)

    monkeypatch.setattr(delegate_terminal, "refresh_terminal_reconciliation", watched)
    return seen


def finished_remote_task(tmp_path, monkeypatch):
    """A remote run settled on its short terminal and its task completed, with the closing receipt published before the
    answer or the folder of the engine's facts was read. Returns the run, its gateway, that folder, the receipt as it
    stood (``early``) and the custody an audit that read just then would hold (``stale``)."""
    from ouroboros import delegate_terminal
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result

    entry = started(tmp_path, engine_ref={"kind": "remote"})
    short = terminal()
    short["summary"].update(remoteRunDir="/synthetic/run", remoteArtifacts={"state": "deferred"})
    folder = tmp_path / "mirror" / "final" / "synthetic"
    folder.mkdir(parents=True)
    gateway = remote_shell(entry, folder, monkeypatch)
    assert custody.settle_run(tmp_path, gateway, entry, short)["settled"]
    write_task_result(tmp_path, entry.task_id, STATUS_COMPLETED)
    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, entry.task_id)
    early = stored_receipt(tmp_path, entry.task_id)
    assert "staged_output" not in early and "run_dir" not in early["engine_locator"]
    stale = delegate_terminal.custody_audit_snapshot(tmp_path)
    assert "run_dir" not in stale["state"][entry.run_id].engine_locator
    return entry, gateway, folder, early, stale


def test_a_finished_tasks_stored_result_names_the_late_local_folder_beside_the_retained_answer(tmp_path, monkeypatch, money):
    """The task ended with its run settled but the answer and the engine's facts unread, and its closing receipt went
    out so. The late read reopens that finished result: its stored receipt then names the same run's retained answer
    and the folder its custody row holds, in the one refresh of the answer's own row (which pins that folder), and
    the run's cost was paid once."""
    from ouroboros import delegate_output
    from ouroboros.task_results import STATUS_COMPLETED, load_task_result

    entry, gateway, folder, early, _stale = finished_remote_task(tmp_path, monkeypatch)
    refreshes = refresh_triggers(monkeypatch)

    body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)

    after = current.run(tmp_path, entry.run_id)
    stored = load_task_result(tmp_path, entry.task_id)
    late = stored_receipt(tmp_path, entry.task_id)
    assert stored["status"] == STATUS_COMPLETED and late["run_id"] == entry.run_id
    assert refreshes == [(entry.task_id, "output_spilled")], "the attempt that follows adds no address to refresh"
    assert stored["delegate_terminal_reconciliation"]["trigger"] == "output_spilled"
    assert late["engine_locator"] == {"primary_output": {"bytes": len(b"complete answer"), "truncated": False},
                                      "run_dir": str(folder), "terminal_sha": after.terminal_source["sha256"]}
    assert late["staged_output"]["sha256"] == after.output_sha and late["staged_output"]["complete"] is True
    assert late["terminal_observation"] == early["terminal_observation"]
    page = delegate_output.delegated_output_source_projection(tmp_path, stored, after.output_sha, 0, 80)
    assert page["status"] == "available" and page["run_id"] == entry.run_id and page["sha256"] == after.output_sha
    assert body.retained_payload(tmp_path, after)["primary_output"]["text"] == "complete answer"
    rows = list(custody.custody_rows(tmp_path))
    [settled] = [row for row in rows if row.get("type") == custody.SETTLED]
    assert (settled["cost_usd"], settled["cost_final"]) == (0.25, True)
    assert len(money) == 1 and (money[0][1]["spend_usd"], money[0][1]["spend_estimated"]) == (0.25, False)
    assert sum(row.get("type") == custody.OUTPUT_SPILLED for row in rows) == 1


def test_an_earlier_answers_pass_records_the_late_folder_without_making_its_attempt_again(tmp_path, monkeypatch, money):
    """The final answer was retained and its attempt made while the engine's facts could not be read and its earlier
    answer was owed. The explicit read that takes that answer through the live gateway (the call of
    ``collect_and_deliver_terminal``) mirrors the facts in the same pass: their folder reaches the stored receipt, the
    attempt keeps its inputs, generation, retry, errors and output, and the engine is asked for nothing beyond that
    read (one catalog, one earlier answer, one mirror)."""
    from ouroboros.delegate_capture_attempt import output_owed
    from ouroboros.task_results import STATUS_COMPLETED, load_task_result, write_task_result
    from tests._terminal_answer_pair import PairEngine, opted, transient

    entry = started(tmp_path, engine_ref={"kind": "remote"})
    observed = terminal(seq=19)
    observed["summary"].update(remoteRunDir="/synthetic/run", remoteArtifacts={"state": "deferred"})
    earlier = {"path": "final/earlier-assistant-output.md", "text": "The latch can fail.", "bytes": 19,
               "truncated": False}
    pair = PairEngine(opted(observed, earlier), read_error=transient())
    folder = tmp_path / "mirror" / "final" / "synthetic"
    folder.mkdir(parents=True)
    mirror, reads = [(None, {"state": "unread", "code": "remote_ssh_timeout"})], []
    gateway = remote_shell(entry, folder, monkeypatch)
    monkeypatch.setattr(gateway, "operations", pair.operations)
    monkeypatch.setattr(gateway, "get_run_with_earlier_output", pair.get_run_with_earlier_output)
    monkeypatch.setattr(gateway, "mirror_run_facts", lambda *_a, names=(), **_kw: reads.append("mirror") or mirror[0])

    body.collect_terminal(tmp_path, entry.run_id, detail=observed, gateway=gateway)  # the first attempt
    initial = current.run(tmp_path, entry.run_id)
    assert initial.settled and initial.output_complete and not output_owed(initial)
    assert body.earlier_answer_owed(initial, body.retained_payload(tmp_path, initial))
    attempt = copy.deepcopy(initial.collection_attempt)
    assert attempt["inputs"] and "fact_snapshot" not in attempt and reads == ["mirror"]

    pair.read_error, mirror[0] = None, (folder, {"state": "mirrored"})
    pair.calls.clear()
    reads.clear()
    write_task_result(tmp_path, entry.task_id, STATUS_COMPLETED)
    refreshes = refresh_triggers(monkeypatch)

    body.collect_terminal(tmp_path, entry.run_id, gateway=gateway, output_retry=True)  # what the live read passes

    after = current.run(tmp_path, entry.run_id)
    snapshot = {"terminal_sha": after.terminal_source["sha256"], "run_dir": str(folder)}
    assert after.collection_attempt == {**attempt, "fact_snapshot": snapshot}, "only the address joined the attempt"
    saved = body.retained_payload(tmp_path, after)
    assert not body.earlier_answer_owed(after, saved)
    assert saved["primary_output"] == {**observed["primaryOutput"], "earlierAssistantOutput": earlier}
    assert [call[0] for call in pair.calls] == ["catalog", "get_earlier"] and reads == ["mirror"]
    receipt = stored_receipt(tmp_path, entry.task_id)
    assert receipt["engine_locator"]["run_dir"] == str(folder) and receipt["staged_output"]["sha256"] == after.output_sha
    assert load_task_result(tmp_path, entry.task_id)["delegate_terminal_reconciliation"]["trigger"] == "output_spilled"
    assert refreshes == [(entry.task_id, "output_spilled")], "the new answer's row carried the folder: one refresh"
    assert len(money) == 1 and sum(row.get("type") == custody.SETTLED for row in custody.custody_rows(tmp_path)) == 1


def test_a_fact_snapshot_joins_only_the_attempt_made_for_its_own_observation(monkeypatch):
    from ouroboros.delegate_capture_attempt import record_fact_snapshot

    sent = []
    monkeypatch.setattr(custody, "emit", lambda root, kind, facts, **kwargs: sent.append((kind, facts)) or True)
    attempt = {"inputs": {"terminal_sha": "a"}, "generation": "g", "retry": "transient",
               "errors": ["capture:OSError"], "output": {"terminal_sha": "a", "retry": ""}}
    entry = SimpleNamespace(run_id="r", task_id="t", terminal_source={"sha256": "a"}, collection_attempt=attempt)
    snapshot = {"terminal_sha": "a", "run_dir": "/mirror/final/r"}

    assert record_fact_snapshot("root", entry, snapshot) is True
    [(kind, facts)] = sent
    assert kind == custody.COLLECTION_ATTEMPTED and (facts["run_id"], facts["task_id"]) == ("r", "t")
    assert facts["outcome"] == {**attempt, "fact_snapshot": snapshot}, "its retry, errors and output stay as they were"
    assert "fact_snapshot" not in attempt
    sent.clear()
    for held, shown, offered in (
            (attempt, {"sha256": "b"}, snapshot),  # the run's observation moved on
            ({**attempt, "inputs": {"terminal_sha": "b"}}, {"sha256": "a"}, snapshot),  # an attempt for another one
            (attempt, {"sha256": "a"}, {**snapshot, "terminal_sha": "b"}),  # a snapshot of another one
            ({**attempt, "fact_snapshot": snapshot}, {"sha256": "a"}, snapshot),  # this one, held already
            ({}, {"sha256": "a"}, snapshot)):  # no attempt made yet: its collection makes its own
        row = SimpleNamespace(run_id="r", task_id="t", terminal_source=shown, collection_attempt=held)
        assert record_fact_snapshot("root", row, offered) is False
    assert not sent


def refusing(monkeypatch, kind):
    """``custody.emit`` refusing the rows of ``kind`` (no row lands, as with a store that stayed busy), all others untouched."""
    emit = custody.emit
    monkeypatch.setattr(custody, "emit", lambda root, row, facts, **kwargs: (
        False if row == kind else emit(root, row, facts, **kwargs)))


def test_a_settled_adopter_keeps_its_registration_until_the_body_recovers_the_answer(
        tmp_path, monkeypatch, driven_runtime, money):
    from ouroboros.delegate_custody_reconcile import retire_registrations
    from tests._bound_registration import ROOT, STORE, StartRegistry, owner_facts
    from tests._store_shared import seed_result

    runtime, _, tick = driven_runtime
    gateway, reads = StartRegistry(), []
    gateway.canonical_root, gateway.removals = ROOT, []
    gateway.handshake = lambda: {}
    gateway.close = lambda: None
    gateway.get_run = lambda rid, **kw: reads.append(rid) or terminal(rid)
    runtime.gateway_factory = lambda: gateway
    runtime._compact_wait = True  # the end is known already, even if a wait sees no change

    def sweep():
        retire_registrations(tmp_path, lambda: (set(), set()), gateway_factory=runtime.gateway_factory)

    owner = started(tmp_path, "run", "owner", project_id="project", project_owned=True, **owner_facts())
    assert custody.settle_run(tmp_path, gateway, owner, terminal(owner.run_id))["settled"]
    body.collect_terminal(tmp_path, owner.run_id, gateway=gateway)
    entry = started(tmp_path, project_id="project", daemon_store_id=STORE)
    for tid in (owner.task_id, entry.task_id):
        seed_result(tmp_path, tid, {"status": "completed"})
    with monkeypatch.context() as busy:
        refusing(busy, custody.TERMINAL_OBSERVED)
        assert custody.settle_run(tmp_path, gateway, entry, terminal())["settled"]
    assert custody.record_started(tmp_path, entry)
    billed = current.run(tmp_path, entry.run_id)
    assert billed.settled and billed.ledger_recorded and billed.cost_usd == 0.25 and not billed.terminal_source
    assert not custody.open_runs(tmp_path)
    sweep()
    assert gateway.removals == [] and reads == []
    assert entry.run_id in current.held_runs(tmp_path) and current.collection_pending(billed)
    assert current.fold(custody.custody_rows(tmp_path))["runs"][entry.run_id][1] == current.HELD
    tick()
    sweep()
    assert gateway.removals == []  # the source is back, its answer still needs the engine
    tick()
    recovered = current.run(tmp_path, entry.run_id)
    assert body.retained_payload(tmp_path, recovered)["primary_output"]["text"] == "complete answer"
    assert not current.collection_pending(recovered) and entry.run_id not in current.held_runs(tmp_path)
    sweep()
    tick()
    assert gateway.removals == ["project"] and reads == [entry.run_id]
    assert [args[0] for args, _ in money] == ["run", entry.run_id]
    assert sum(row["type"] == custody.SETTLED and row.get("run_id") == entry.run_id
               for row in custody.custody_rows(tmp_path)) == 1


def test_only_the_owning_store_can_end_a_settled_runs_missing_read(
        tmp_path, monkeypatch, driven_runtime, money):
    from ouroboros import artifacts, delegate_result_taken, review_thread_retention
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.utils import utc_now_iso
    from tests._shared import run_absent_in, write_queue_document
    from tests._store_shared import seed_result

    runtime, _, tick = driven_runtime
    entry = started(tmp_path, daemon_store_id="home", snapshot_id="copy", execution_root=str(tmp_path / "copy"))
    seed_result(tmp_path, entry.task_id, {"status": "completed"})
    retirement = review_thread_retention._Pass(tmp_path, utc_now_iso(), engine=object(),
        live=lambda _task: False, census=set, stop=lambda: False)
    reads = []

    def missing(rid, **kw):
        reads.append(rid)
        raise run_absent_in("foreign" if len(reads) == 1 else "home")

    def no_space(*args, **kwargs):
        raise OSError("terminal file not saved")

    runtime.gateway_factory = lambda: SimpleNamespace(store_identity="home", get_run=missing, close=lambda: None)
    with monkeypatch.context() as disk:
        disk.setattr(artifacts, "write_bytes_atomic", no_space)
        assert custody.settle_run(tmp_path, None, entry, terminal())["settled"]
    billed = current.run(tmp_path, entry.run_id)
    assert not billed.terminal_source and billed.settled
    write_queue_document(tmp_path / "state" / "queue_snapshot.json", {"ts": utc_now_iso(), "pending": [], "running": []})
    assert delegate_result_taken.tell_engine(retirement, entry.task_id) == review_thread_retention.WAIT
    assert retirement.report["holds"] == {"result_collection_owed": 1}
    with pytest.raises(ClaudexorUnavailable):
        tick()
    waiting = current.run(tmp_path, entry.run_id)
    assert not waiting.containment_fault and current.collection_pending(waiting)
    tick()
    assert len(reads) == 1
    runtime._drop_observer_gateway()
    tick()
    rows = list(custody.custody_rows(tmp_path))
    assert not any(row["type"] == custody.CLOSED_ABSENT for row in rows)
    assert rows[-1]["daemon_store_id"] == "home" and rows[-1]["run_id"] == entry.run_id
    [bill] = [row for row in rows if row["type"] == custody.SETTLED]
    assert custody.emit(tmp_path, custody.SETTLED, {k: v for k, v in bill.items() if k not in ("event_id", "ts")})
    tick()
    final = current.held_runs(tmp_path)[entry.run_id]  # the undisposed copy still holds the run
    assert len(reads) == 2 and not current.collection_pending(final)
    assert delegate_result_taken.tell_engine(retirement, entry.task_id) == review_thread_retention.DONE
    assert final.terminal_state == "succeeded" and final.settled and final.ledger_recorded and final.cost_usd == 0.25
    assert not final.closed_absent_store_id and not final.terminal_source and len(money) == 1
    assert current.fold(custody.custody_rows(tmp_path))["runs"][entry.run_id][0] == vars(final)


def test_settlement_between_absence_check_and_publication_keeps_only_the_read_owed(
        tmp_path, monkeypatch, driven_runtime, money):
    from tests._shared import run_absent_in

    runtime, _, tick = driven_runtime
    entry = started(tmp_path, daemon_store_id="home", project_id="project", project_owned=True)
    detail = terminal()  # the sweep saw the final before the body's 404
    publish, retirements = current.publish, []

    def absent(rid, **kwargs):
        raise run_absent_in("home")

    gateway = SimpleNamespace(store_identity="home", get_run=absent, close=lambda: None)
    runtime.gateway_factory = lambda: gateway

    def interleave(root, event, **kwargs):
        if event["type"] == custody.CLOSED_ABSENT:
            custody.settle_run(root, gateway, entry, detail)
        return publish(root, event, **kwargs)

    refusing(monkeypatch, custody.TERMINAL_OBSERVED)
    monkeypatch.setattr(current, "publish", interleave)
    monkeypatch.setattr(custody, "retire_project", lambda *args: retirements.append(args))
    tick()
    billed = current.run(tmp_path, entry.run_id)
    assert billed.settled and billed.terminal_read_owed and not billed.closed_absent_store_id
    tick()
    final = current.run(tmp_path, entry.run_id)
    assert not final.terminal_read_owed and final.ledger_recorded and final.cost_usd == 0.25
    assert final.terminal_state == "succeeded" and not final.closed_absent_store_id
    assert not retirements and len(money) == 1
    kinds = [row["type"] for row in custody.custody_rows(tmp_path)]
    assert custody.CLOSED_ABSENT not in kinds and kinds.count(custody.TERMINAL_READ_ABSENT) == 1


def test_peer_settlement_keeps_the_failed_read_until_a_source_wins(tmp_path, monkeypatch, money):
    entry = started(tmp_path, engine_ref={"kind": "peer", "place_id": "there", "link_id": "link"})
    with monkeypatch.context() as busy:
        refusing(busy, custody.TERMINAL_OBSERVED)
        result = custody.settle_run(tmp_path, None, entry, terminal())
    assert result["settled"] and result["peer_billed"] and not result["ledger_recorded"]
    assert entry.run_id in current.held_runs(tmp_path)
    assert body.observe_run(tmp_path, entry, terminal())
    body.collect_terminal(tmp_path, entry.run_id)
    assert not money and not current.held_runs(tmp_path)
    rows = list(custody.custody_rows(tmp_path))
    [bill] = [r for r in rows if r["type"] == custody.SETTLED]
    assert bill["billed_by"] == "peer"
    # The same failed writer can land after another observer has already saved and collected the source.
    saved, status = current.fold([r for r in rows if r is not bill] + [bill])["runs"][entry.run_id]
    assert status == current.CLOSED and saved["terminal_source"] and not saved["terminal_read_owed"]


@pytest.mark.parametrize("case", ["legacy_no_terminal", "invalid", "nothing_new", "review_substrate", "deep_self_review"])
def test_a_settlement_alone_never_requests_an_ordinary_read(tmp_path, monkeypatch, money, case):
    from ouroboros.delegate_capture_attempt import answer_unread

    entry = started(tmp_path, source=case, snapshot_id="held-copy")
    if case == "legacy_no_terminal":
        assert custody.emit(tmp_path, custody.SETTLED, {"run_id": entry.run_id, "task_id": entry.task_id})
    else:
        detail = terminal()
        if case == "invalid":
            detail["lastSeq"] = True
        elif case == "nothing_new":
            monkeypatch.setattr(body, "observe_run", lambda *_: False)
        else:
            refusing(monkeypatch, custody.TERMINAL_OBSERVED)
        assert custody.settle_run(tmp_path, None, entry, detail)["settled"]
        bill, = (r for r in custody.custody_rows(tmp_path) if r["type"] == custody.SETTLED)
        assert bill.get("terminal_read_owed") is False
    held = current.held_runs(tmp_path)[entry.run_id]
    assert not held.terminal_source and not current.collection_pending(held) and not answer_unread(held)
    runtime = SimpleNamespace(runtime_id="body")
    assert body.BodyRuntime._owing(runtime, None, held).observe is (case == "deep_self_review")


def test_a_late_stop_read_cannot_replace_a_whole_answer_at_the_same_sequence(tmp_path, monkeypatch, money):
    entry = started(tmp_path, engine_ref={"kind": "peer", "place_id": "there", "link_id": "link"})
    stub = terminal(text="")
    stub["summary"]["contentWithheld"] = "stop"
    retain = body._retain

    def race(root, row, detail, suffix):
        if detail is stub:
            assert body.observe_run(root, entry, terminal())
        return retain(root, row, detail, suffix)

    monkeypatch.setattr(body, "_retain", race)
    assert custody.settle_run(tmp_path, None, entry, stub)["settled"]
    body.collect_terminal(tmp_path, entry.run_id)
    kept = current.run(tmp_path, entry.run_id)
    assert body._read_source(tmp_path, kept, kept.terminal_source) == terminal()
    assert body.retained_payload(tmp_path, kept)["primary_output"]["text"] == "complete answer"
    replayed = current.fold(custody.custody_rows(tmp_path))["runs"][entry.run_id][0]
    assert replayed["terminal_source"] == kept.terminal_source and not money


@pytest.mark.parametrize("unreadable", [False, True])
def test_a_stop_upgrade_changes_the_attempt_only_when_the_new_source_was_read(
        tmp_path, monkeypatch, money, unreadable):
    entry = started(tmp_path, engine_ref={"kind": "peer", "place_id": "there", "link_id": "link"})
    stub = terminal(text="")
    stub["summary"]["contentWithheld"] = "stop"
    assert body.observe_run(tmp_path, entry, stub)
    original = current.run(tmp_path, entry.run_id).terminal_source
    read = body._read_source
    gateway = SimpleNamespace(engine_ref=entry.engine_ref, get_run=lambda *a, **kw: terminal())

    def reread(root, row, ref):
        if unreadable and ref != original:
            raise OSError("new observation temporarily unreadable")
        return read(root, row, ref)

    with monkeypatch.context() as disk:
        disk.setattr(body, "_read_source", reread)
        body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)
    kept = current.run(tmp_path, entry.run_id)
    assert kept.terminal_source != original
    expected = (original if unreadable else kept.terminal_source)["sha256"]
    assert kept.output_terminal_sha == kept.collection_attempt["inputs"]["terminal_sha"] == expected
    assert body.collection_due(kept) is unreadable
    if unreadable:
        body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)
    latest = current.run(tmp_path, entry.run_id)
    assert body.retained_payload(tmp_path, latest)["primary_output"]["text"] == "complete answer"
    assert not body.collection_due(latest) and not money


def test_a_refused_late_journal_cannot_lose_the_folder_the_answer_was_published_with(tmp_path, monkeypatch, money):
    """The folder of the engine's facts rides the row that publishes the answer, so the attempt's own record (the late
    journal) can be refused without losing it: the finished task's stored result, read as ``get_task_result`` reads it,
    names the folder beside the retained answer. The engine is asked for nothing more, the healed journal then records
    only the attempt (keeping that folder), and the run is paid and settled once."""
    from ouroboros import delegate_output

    entry, gateway, folder, early, _stale = finished_remote_task(tmp_path, monkeypatch)
    mirrors, mirror = [], gateway.mirror_run_facts
    monkeypatch.setattr(gateway, "mirror_run_facts", lambda *a, **kw: mirrors.append("mirror") or mirror(*a, **kw))
    with monkeypatch.context() as journal:
        refusing(journal, custody.COLLECTION_ATTEMPTED)
        first = body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)

    held = current.run(tmp_path, entry.run_id)
    snapshot = {"terminal_sha": held.terminal_source["sha256"], "run_dir": str(folder)}
    assert first["status"] == "collected" and "reason" not in first
    assert held.collection_attempt == {"fact_snapshot": snapshot}, "no attempt was recorded, the answer's row held the folder"
    [spilled] = [row for row in custody.custody_rows(tmp_path) if row.get("type") == custody.OUTPUT_SPILLED]
    assert spilled["fact_snapshot"] == snapshot and spilled["terminal_sha"] == snapshot["terminal_sha"]
    published = stored_receipt(tmp_path, entry.task_id)
    assert published["engine_locator"]["run_dir"] == str(folder) and published["staged_output"]["sha256"] == held.output_sha
    assert published["terminal_observation"] == early["terminal_observation"]
    told = told_by_get_task_result(tmp_path, entry.task_id)
    assert told["engine_locator"] == published["engine_locator"] and told["staged_output"]["sha256"] == held.output_sha
    assert delegate_output.recorded_engine_locator(held)["run_dir"] == str(folder)

    healed = body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)
    final = current.run(tmp_path, entry.run_id)
    assert healed["status"] == "collected" and final.collection_attempt["inputs"]
    assert final.collection_attempt["fact_snapshot"] == snapshot, "the attempt's own record keeps the pinned folder"
    assert stored_receipt(tmp_path, entry.task_id) == published and mirrors == ["mirror"], "nothing asked or published again"
    rows = list(custody.custody_rows(tmp_path))
    assert sum(row.get("type") == custody.OUTPUT_SPILLED for row in rows) == 1
    assert sum(row.get("type") == custody.SETTLED for row in rows) == 1 and len(money) == 1


def test_a_refused_answer_row_is_not_collected_and_its_retry_publishes_answer_and_folder_once(tmp_path, monkeypatch, money):
    """The ordinary return after the row that publishes the answer (and holds its folder) was refused says pending:
    custody holds no answer, so the stored result claims none while the receipts it already had stay as they were. The
    next read lands the one row that carries both, and the run is paid and settled once."""
    entry, gateway, folder, early, _stale = finished_remote_task(tmp_path, monkeypatch)
    with monkeypatch.context() as journal:
        refusing(journal, custody.OUTPUT_SPILLED)
        refused = body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)

    held = current.run(tmp_path, entry.run_id)
    assert refused["status"] == "pending" and refused["output_retention"]["published"] is False
    assert not held.output_source and not held.output_complete and held.settled and held.ledger_recorded
    standing = stored_receipt(tmp_path, entry.task_id)
    assert "staged_output" not in standing and standing["terminal_observation"] == early["terminal_observation"]
    assert not any(row.get("type") == custody.OUTPUT_SPILLED for row in custody.custody_rows(tmp_path))

    second = body.collect_terminal(tmp_path, entry.run_id, gateway=gateway, output_retry=True)
    after = current.run(tmp_path, entry.run_id)
    snapshot = {"terminal_sha": after.terminal_source["sha256"], "run_dir": str(folder)}
    assert second["status"] == "collected" and after.output_complete and after.collection_attempt["fact_snapshot"] == snapshot
    late = stored_receipt(tmp_path, entry.task_id)
    assert late["engine_locator"]["run_dir"] == str(folder) and late["staged_output"]["sha256"] == after.output_sha
    assert late["terminal_observation"] == early["terminal_observation"]
    told = told_by_get_task_result(tmp_path, entry.task_id)
    assert told["engine_locator"] == late["engine_locator"] and told["staged_output"]["sha256"] == after.output_sha
    assert body.retained_payload(tmp_path, after)["primary_output"]["text"] == "complete answer"
    rows = list(custody.custody_rows(tmp_path))
    [spilled] = [row for row in rows if row.get("type") == custody.OUTPUT_SPILLED]
    assert spilled["fact_snapshot"] == snapshot
    assert sum(row.get("type") == custody.SETTLED for row in rows) == 1 and len(money) == 1


def remote_run_owing_its_earlier_answer(tmp_path, monkeypatch):
    """A remote run after its first collection: its whole final stands, its earlier answer fails to read for now and the
    engine's facts cannot be had yet. Returns ``(entry, gateway, pair, mirror, folder)``: ``mirror[0]`` is what the next
    fact read answers and ``pair.read_error`` what the next earlier-answer read meets."""
    from tests._terminal_answer_pair import PairEngine, opted, transient

    entry = started(tmp_path, engine_ref={"kind": "remote"})
    observed = terminal(seq=19)
    observed["summary"].update(remoteRunDir="/synthetic/run", remoteArtifacts={"state": "deferred"})
    earlier = {"path": "final/earlier-assistant-output.md", "text": "The latch can fail.", "bytes": 19,
               "truncated": False}
    pair = PairEngine(opted(observed, earlier), read_error=transient())
    folder = tmp_path / "mirror" / "final" / "synthetic"
    folder.mkdir(parents=True)
    mirror = [(None, {"state": "unread", "code": "remote_ssh_timeout"})]
    gateway = remote_shell(entry, folder, monkeypatch)
    monkeypatch.setattr(gateway, "operations", pair.operations)
    monkeypatch.setattr(gateway, "get_run_with_earlier_output", pair.get_run_with_earlier_output)
    monkeypatch.setattr(gateway, "mirror_run_facts", lambda *_a, names=(), **_kw: mirror[0])
    body.collect_terminal(tmp_path, entry.run_id, detail=observed, gateway=gateway)  # no folder to be had yet
    return entry, gateway, pair, mirror, folder


def test_a_refused_record_of_a_folder_nothing_else_carries_is_owed_not_collected(tmp_path, monkeypatch, money):
    """An explicit read that brings no new answer (the earlier answer fails to read again) still mirrors the engine's
    facts, and only the attempt's record can carry their folder: refused, the pass is pending with its reason, custody
    holds no address, and the next read records it, with the attempt kept as it stood."""
    from ouroboros.delegate_output import recorded_engine_locator
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result

    entry, gateway, _pair, mirror, folder = remote_run_owing_its_earlier_answer(tmp_path, monkeypatch)
    initial = current.run(tmp_path, entry.run_id)
    attempt = copy.deepcopy(initial.collection_attempt)
    assert body.earlier_answer_owed(initial, body.retained_payload(tmp_path, initial))
    assert attempt["inputs"] and "fact_snapshot" not in attempt

    mirror[0] = (folder, {"state": "mirrored"})  # the facts read now; the earlier answer still cannot
    write_task_result(tmp_path, entry.task_id, STATUS_COMPLETED)
    with monkeypatch.context() as journal:
        refusing(journal, custody.COLLECTION_ATTEMPTED)
        refused = body.collect_terminal(tmp_path, entry.run_id, gateway=gateway, output_retry=True)

    held = current.run(tmp_path, entry.run_id)
    snapshot = {"terminal_sha": held.terminal_source["sha256"], "run_dir": str(folder)}
    assert refused["status"] == "pending" and refused["reason"] == "fact_snapshot_unrecorded"
    assert held.collection_attempt == attempt and "run_dir" not in (recorded_engine_locator(held) or {})
    assert held.output_sha == initial.output_sha, "the read brought no new answer, so no answer row could carry the folder"

    again = body.collect_terminal(tmp_path, entry.run_id, gateway=gateway, output_retry=True)
    after = current.run(tmp_path, entry.run_id)
    assert again["status"] == "collected" and "reason" not in again
    assert after.collection_attempt == {**attempt, "fact_snapshot": snapshot} and after.output_sha == initial.output_sha
    receipt = stored_receipt(tmp_path, entry.task_id)
    assert receipt["engine_locator"]["run_dir"] == str(folder) and receipt["staged_output"]["sha256"] == after.output_sha
    told = told_by_get_task_result(tmp_path, entry.task_id)
    assert told["engine_locator"] == receipt["engine_locator"] and told["staged_output"]["sha256"] == after.output_sha
    rows = list(custody.custody_rows(tmp_path))
    assert sum(row.get("type") == custody.OUTPUT_SPILLED for row in rows) == 1
    assert sum(row.get("type") == custody.SETTLED for row in rows) == 1 and len(money) == 1


def test_an_answer_kept_from_an_earlier_observation_keeps_its_own_folder_when_a_newer_attempt_replaces_it(
        tmp_path, monkeypatch, money):
    """A remote run settled on observation A, and its answer A was retained with the folder its read mirrored. Then
    observation B of the same run arrives and its read mirrors another folder. First every record of that read is
    refused: custody still presents answer A, and B has no folder. Then only B's attempt lands, which replaces the
    attempt that held A's folder, while B's answer row is still refused and no receipt of the task was published
    yet. A duplicate STARTED and a replay of the chain keep A's folder on A's answer. Once the task's receipt goes
    out, ``get_task_result`` gives answer A by its own digest with its observation and its own folder, and B with
    B's folder alone; the byte-exact read of A still serves A, unread, and the run was paid and settled once."""
    from ouroboros import delegate_output, delegate_terminal
    from ouroboros.delegate_terminal import _answer_locators
    from ouroboros.task_results import STATUS_COMPLETED, load_task_result, write_task_result

    entry = started(tmp_path, engine_ref={"kind": "remote"})
    short = terminal()
    short["summary"].update(remoteRunDir="/synthetic/run", remoteArtifacts={"state": "deferred"})
    folder_a, folder_b = tmp_path / "mirror" / "final" / "synthetic", tmp_path / "mirror" / "final" / "synthetic-b"
    folder_a.mkdir(parents=True)
    folder_b.mkdir(parents=True)
    gateway = remote_shell(entry, folder_a, monkeypatch)
    assert custody.settle_run(tmp_path, gateway, entry, short)["settled"]
    body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)
    answer = current.run(tmp_path, entry.run_id)
    sha_a = answer.terminal_source["sha256"]
    assert answer.output_terminal_sha == sha_a and answer.output_run_dir == str(folder_a)

    newer = terminal(text="newer answer", seq=5)
    newer["summary"].update(remoteRunDir="/synthetic/run", remoteArtifacts={"state": "deferred"})
    assert body.observe_run(tmp_path, entry, newer)
    monkeypatch.setattr(gateway, "mirror_run_facts", lambda *_a, names=(), **_kw: (folder_b, {"state": "mirrored"}))
    emit = custody.emit

    def refusing_rows(*kinds):  # the rows of ``kinds`` refused, as by a store that stayed busy; all others land
        return lambda root, row, facts, **kwargs: False if row in kinds else emit(root, row, facts, **kwargs)

    with monkeypatch.context() as journal:
        journal.setattr(custody, "emit", refusing_rows(custody.OUTPUT_SPILLED, custody.COLLECTION_ATTEMPTED))
        assert body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)["status"] == "pending"
    held = current.run(tmp_path, entry.run_id)
    sha_b = held.terminal_source["sha256"]
    assert sha_b != sha_a and held.output_terminal_sha == sha_a and held.output_sha == answer.output_sha
    told = _answer_locators(tmp_path, held)
    assert told["terminal_observation"]["sha256"] == sha_b and "run_dir" not in told["engine_locator"]
    assert (told["staged_output"]["terminal_sha"], told["staged_output"]["run_dir"]) == (sha_a, str(folder_a))

    with monkeypatch.context() as journal:
        journal.setattr(custody, "emit", refusing_rows(custody.OUTPUT_SPILLED))
        assert body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)["status"] == "pending"
    replaced = current.run(tmp_path, entry.run_id)
    assert replaced.collection_attempt["fact_snapshot"] == {"terminal_sha": sha_b, "run_dir": str(folder_b)}
    assert replaced.output_terminal_sha == sha_a and replaced.output_run_dir == str(folder_a)
    assert not (load_task_result(tmp_path, entry.task_id) or {}).get("delegate_terminal_reconciliation")
    assert custody.record_started(tmp_path, entry)  # a duplicate STARTED
    assert current.run(tmp_path, entry.run_id).output_run_dir == str(folder_a)
    replayed = current.fold(list(custody.custody_rows(tmp_path)))["runs"][entry.run_id][0]
    assert (replayed["output_terminal_sha"], replayed["output_run_dir"]) == (sha_a, str(folder_a))

    write_task_result(tmp_path, entry.task_id, STATUS_COMPLETED)
    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, entry.task_id)
    told = told_by_get_task_result(tmp_path, entry.task_id)
    assert told["terminal_observation"]["sha256"] == sha_b and told["engine_locator"]["run_dir"] == str(folder_b)
    shown = told["staged_output"]
    assert (shown["sha256"], shown["terminal_sha"], shown["run_dir"]) == (answer.output_sha, sha_a, str(folder_a))
    stored = load_task_result(tmp_path, entry.task_id)
    page = delegate_output.delegated_output_source_projection(tmp_path, stored, answer.output_sha, 0, 80)
    assert page["status"] == "available" and page["sha256"] == answer.output_sha and page["run_id"] == entry.run_id
    final = current.run(tmp_path, entry.run_id)
    assert not final.output_consumed and final.output_sha == answer.output_sha
    rows = list(custody.custody_rows(tmp_path))
    assert sum(row.get("type") == custody.OUTPUT_SPILLED for row in rows) == 1
    assert sum(row.get("type") == custody.SETTLED for row in rows) == 1 and len(money) == 1


REMOTE = {"kind": "remote", "connection": "vps", "ssh_host": "worker@example", "engine_home": "/e", "principal": "uid-1",
          "store": "s1", "remote_root": "/copies"}


def read_with_its_facts(text, seq, snapshot, run="run-one"):
    """``(detail, folder)``: a terminal as an ordinary remote read returns it once that read mirrored the run's facts
    (``RemoteEngineGateway.get_run``), with ``run``'s shelf as the folder; nothing is created on disk."""
    from ouroboros.remote_engines import fact_mirror_root

    folder = str(fact_mirror_root(REMOTE, run) / "final" / snapshot[:32])
    detail = terminal(text=text, seq=seq)
    detail["summary"].update(remoteRunDir="/synthetic/run", runDir=folder,
                             remoteArtifacts={"state": "mirrored", "snapshot": snapshot, "files": {}})
    return detail, folder


@pytest.mark.parametrize("answer_already_saved", [False, True])
def test_a_new_final_during_collection_earns_its_own_pass_at_the_same_sequence(
        tmp_path, monkeypatch, driven_runtime, money, answer_already_saved):
    from ouroboros import delegate_capture_attempt as capture
    from ouroboros.tools import delegate_integration

    runtime, _, tick = driven_runtime
    entry = started(tmp_path, engine_ref=dict(REMOTE))
    first, folder = read_with_its_facts("first", 4, "a" * 64)
    second, other = read_with_its_facts("second answer", 4, "b" * 64)
    gateway = remote_shell(entry, tmp_path, monkeypatch)
    monkeypatch.setattr(gateway, "close", lambda: None)
    monkeypatch.setattr(body, "run_gateway", lambda *_: gateway)
    assert body.observe_run(tmp_path, entry, first)
    sha = current.run(tmp_path, entry.run_id).terminal_source["sha256"]
    if answer_already_saved:  # only the capture pass remains, with no output attempt to take a digest from
        with monkeypatch.context() as busy:
            refusing(busy, custody.COLLECTION_ATTEMPTED)
            tick()
        assert current.run(tmp_path, entry.run_id).output_complete

    prepare = delegate_integration.capture_terminal_patch_for_drive

    def during_capture(*args, **kwargs):
        assert body.observe_run(tmp_path, entry, second)
        return prepare(*args, **kwargs)

    with monkeypatch.context() as race:
        race.setattr(delegate_integration, "capture_terminal_patch_for_drive", during_capture)
        tick()
    between = current.run(tmp_path, entry.run_id)
    assert between.output_terminal_sha == sha != between.terminal_source["sha256"]
    assert body._read_source(tmp_path, between, between.output_source)["primary_output"]["text"] == "first"
    assert between.collection_attempt["inputs"] == {**capture.inputs(between), "terminal_sha": sha}
    assert between.collection_attempt["fact_snapshot"] == {"terminal_sha": sha, "run_dir": folder}
    assert capture.answer_unread(between) and capture.collection_due(between, generation=runtime.runtime_id)
    tick()  # no explicit wait or new generation
    final = current.run(tmp_path, entry.run_id)
    assert body.retained_payload(tmp_path, final)["primary_output"]["text"] == "second answer"
    assert final.collection_attempt["inputs"] == capture.inputs(final) and final.output_run_dir == other
    assert not current.collection_pending(final) and not capture.collection_due(final, generation=runtime.runtime_id)
    tick()
    assert not runtime.collections and len(money) == 1


def published_text(root, task_id, sha):
    """``primary_output.text`` of the whole answer the finished task's stored receipt publishes under ``sha``."""
    from ouroboros.delegate_output import delegated_output_source_projection
    from ouroboros.task_results import load_task_result

    page = delegated_output_source_projection(root, load_task_result(root, task_id), sha, 0, 1_000_000)
    assert page["status"] == "available" and page["source_complete"]
    return json.loads(page["text"])["primary_output"]["text"]


def remote_run_read_with_its_facts(tmp_path, monkeypatch, detail):
    """A remote run that the ordinary sweep read and settled on ``detail``. Its settlement row keeps the folder that
    read names, bound to no observation, as every such row does; any further engine read fails the test."""
    from ouroboros.delegate_custody_reconcile import _reconcile_one

    entry = started(tmp_path, engine_ref=dict(REMOTE))
    gateway = remote_shell(entry, tmp_path, monkeypatch)
    monkeypatch.setattr(gateway, "mirror_run_facts", lambda *_a, **_kw: pytest.fail("its facts are here already"))
    with monkeypatch.context() as read:
        read.setattr(gateway, "get_run", lambda *_a, **_kw: copy.deepcopy(detail))
        assert _reconcile_one(tmp_path, gateway, entry)["settled"]
    assert current.run(tmp_path, entry.run_id).engine_locator["run_dir"] == detail["summary"]["runDir"]
    return entry, gateway


def test_a_settlement_folder_is_shown_neither_for_its_own_read_nor_beside_a_newer_observation(
        tmp_path, monkeypatch, money):
    """The settlement row keeps the folder its read named, and nothing binds that folder to an observation. The
    finished task's receipt names no folder while A is current, and none once B arrives with no folder confirmed:
    ``get_task_result`` gives B and the settlement's other locators. The row keeps what it recorded; nothing is
    collected, read or paid again."""
    from ouroboros.delegate_terminal import refresh_terminal_reconciliation
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result

    seen_a, folder_a = read_with_its_facts("answer A", 4, "a" * 64)
    entry, _gateway = remote_run_read_with_its_facts(tmp_path, monkeypatch, seen_a)
    write_task_result(tmp_path, entry.task_id, STATUS_COMPLETED)
    assert refresh_terminal_reconciliation(tmp_path, entry.task_id)
    assert "run_dir" not in stored_receipt(tmp_path, entry.task_id)["engine_locator"]
    newer = terminal(text="answer B", seq=5)
    newer["summary"].update(remoteRunDir="/synthetic/run", remoteArtifacts={"state": "deferred"})
    assert body.observe_run(tmp_path, entry, newer)
    assert refresh_terminal_reconciliation(tmp_path, entry.task_id)
    held, told = current.run(tmp_path, entry.run_id), told_by_get_task_result(tmp_path, entry.task_id)
    assert told["terminal_observation"]["sha256"] == held.terminal_source["sha256"]
    assert told["engine_locator"] == {"primary_output": {"bytes": len(b"answer A"), "truncated": False}}
    assert "staged_output" not in told and held.engine_locator["run_dir"] == folder_a
    rows = list(custody.custody_rows(tmp_path))
    assert not any(row.get("type") in (custody.OUTPUT_SPILLED, custody.COLLECTION_ATTEMPTED) for row in rows)
    assert sum(row.get("type") == custody.SETTLED for row in rows) == 1 and len(money) == 1


def test_a_first_answer_mirrored_by_the_ordinary_read_keeps_its_folder_past_a_newer_observation(
        tmp_path, monkeypatch, money):
    """The sweep's own read of observation A had already mirrored its facts, so no later call put the folder there.
    Answer A is retained, then observation B replaces A before the task's first receipt goes out: that receipt names
    B with no folder (not even the settlement's, which is A's) and answer A, whole, with A's own."""
    from ouroboros.delegate_terminal import refresh_terminal_reconciliation
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result

    seen_a, folder_a = read_with_its_facts("answer A", 4, "a" * 64)
    entry, gateway = remote_run_read_with_its_facts(tmp_path, monkeypatch, seen_a)
    body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)
    answer = current.run(tmp_path, entry.run_id)
    sha_a = answer.terminal_source["sha256"]
    assert (answer.output_terminal_sha, answer.output_run_dir) == (sha_a, folder_a)

    newer = terminal(text="answer B", seq=5)
    newer["summary"].update(remoteRunDir="/synthetic/run", remoteArtifacts={"state": "deferred"})
    assert body.observe_run(tmp_path, entry, newer)
    write_task_result(tmp_path, entry.task_id, STATUS_COMPLETED)
    assert refresh_terminal_reconciliation(tmp_path, entry.task_id)
    told = told_by_get_task_result(tmp_path, entry.task_id)
    sha_b = current.run(tmp_path, entry.run_id).terminal_source["sha256"]
    assert told["terminal_observation"]["sha256"] == sha_b != sha_a and "run_dir" not in told["engine_locator"]
    shown = told["staged_output"]
    assert (shown["sha256"], shown["terminal_sha"], shown["run_dir"]) == (answer.output_sha, sha_a, folder_a)
    assert published_text(tmp_path, entry.task_id, answer.output_sha) == "answer A"
    rows = list(custody.custody_rows(tmp_path))
    assert sum(row.get("type") == custody.SETTLED for row in rows) == 1 and len(money) == 1


def test_an_answer_takes_its_own_folder_into_history_when_the_next_one_is_published_whole(
        tmp_path, monkeypatch, money):
    """Receipt A is out; observation B and its answer then land in one receipt, with no receipt of answer A under B in
    between. Answer A goes to the earlier outputs with the folder it was published with, B keeps its own, both read
    whole by their digests, and a repeat reads, publishes and pays nothing again. Each folder its receipt publishes
    opens to its own observation's facts."""
    from pathlib import Path

    from ouroboros import config
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")  # the fact mirror's shelf is this test's own
    seen_a, folder_a = read_with_its_facts("answer A", 4, "a" * 64)
    seen_b, folder_b = read_with_its_facts("answer B", 5, "b" * 64)
    for folder, facts in ((folder_a, "observation A\n"), (folder_b, "observation B\n")):
        (Path(folder) / "final").mkdir(parents=True)
        (Path(folder) / "final" / "telemetry.yaml").write_text(facts, encoding="utf-8")
    entry, gateway = remote_run_read_with_its_facts(tmp_path, monkeypatch, seen_a)
    write_task_result(tmp_path, entry.task_id, STATUS_COMPLETED)
    body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)
    first = stored_receipt(tmp_path, entry.task_id)
    assert first["staged_output"]["run_dir"] == first["engine_locator"]["run_dir"] == folder_a != folder_b

    assert body.observe_run(tmp_path, entry, seen_b)
    refreshes = refresh_triggers(monkeypatch)
    body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)
    after, row = current.run(tmp_path, entry.run_id), stored_receipt(tmp_path, entry.task_id)
    assert refreshes == [(entry.task_id, "output_spilled")], "B and its answer went out in one receipt"
    own = row["staged_output"]
    assert (own["sha256"], own["terminal_sha"], own["run_dir"]) == (
        after.output_sha, after.terminal_source["sha256"], folder_b)
    assert row["engine_locator"]["run_dir"] == folder_b
    assert row["other_staged_outputs"] == [first["staged_output"]]
    assert first["staged_output"]["terminal_sha"] == first["terminal_observation"]["sha256"] != own["terminal_sha"]
    assert published_text(tmp_path, entry.task_id, own["sha256"]) == "answer B"
    assert published_text(tmp_path, entry.task_id, first["staged_output"]["sha256"]) == "answer A"
    assert [(Path(ref["run_dir"]) / "final" / "telemetry.yaml").read_text(encoding="utf-8") for ref in (
        row["engine_locator"], own, *row["other_staged_outputs"])] == [
        "observation B\n", "observation B\n", "observation A\n"]

    body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)
    assert stored_receipt(tmp_path, entry.task_id) == row
    kinds = [item.get("type") for item in custody.custody_rows(tmp_path)]
    assert kinds.count(custody.OUTPUT_SPILLED) == 2 and kinds.count(custody.SETTLED) == 1 and len(money) == 1


@pytest.mark.parametrize("mirrored", [True, False])
def test_one_answer_of_two_observations_keeps_the_folder_of_each(tmp_path, monkeypatch, money, mirrored):
    """A short read of the same finished run is another observation with the very same answer bytes. The digest stays
    readable whole; A's folder stays with A, and B names its own once its facts are read, never A's. The Wrap up
    document says that one saved text once."""
    from ouroboros.owner_stop_receipt import _run_texts
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result

    seen_a, folder_a = read_with_its_facts("same answer", 4, "a" * 64)
    entry, gateway = remote_run_read_with_its_facts(tmp_path, monkeypatch, seen_a)
    write_task_result(tmp_path, entry.task_id, STATUS_COMPLETED)
    body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)
    first = stored_receipt(tmp_path, entry.task_id)
    assert first["staged_output"]["run_dir"] == folder_a
    folder_b = tmp_path / "mirror" / "final" / "synthetic-b"
    folder_b.mkdir(parents=True)
    again = terminal(text="same answer", seq=4)
    again["summary"].update(remoteRunDir="/synthetic/run", remoteArtifacts={"state": "deferred"})
    assert body.observe_run(tmp_path, entry, again)
    monkeypatch.setattr(gateway, "mirror_run_facts", lambda *_a, **_kw: (
        (folder_b, {"state": "mirrored"}) if mirrored else (None, {"state": "unread", "code": "remote_ssh_timeout"})))
    body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)
    after, row = current.run(tmp_path, entry.run_id), stored_receipt(tmp_path, entry.task_id)
    assert after.output_sha == first["staged_output"]["sha256"] == row["staged_output"]["sha256"]
    assert row["other_staged_outputs"] == [first["staged_output"]]
    own, sha_b = row["staged_output"], after.terminal_source["sha256"]
    if mirrored:
        assert (own["terminal_sha"], own["run_dir"]) == (sha_b, str(folder_b))
        assert row["engine_locator"]["run_dir"] == str(folder_b)
    else:
        assert not {"terminal_sha", "run_dir"} & set(own) and "run_dir" not in row["engine_locator"]
    assert published_text(tmp_path, entry.task_id, after.output_sha) == "same answer"
    said = [label for label, text, _note in _run_texts(tmp_path, entry.task_id, row, {}) if text]
    assert sum("saved output" in label for label in said) == 1
    assert sum(item.get("type") == custody.SETTLED for item in custody.custody_rows(tmp_path)) == 1 and len(money) == 1


@pytest.mark.parametrize("case", ["another_run", "elsewhere"])
def test_a_folder_the_mirror_did_not_make_for_this_run_is_never_published(tmp_path, monkeypatch, money, case):
    """An observation whose bytes name a folder off this run's own shelf keeps its answer whole and its folder
    unknown, on its answer and beside it: the path alone proves nothing."""
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result

    seen, _folder = read_with_its_facts("answer A", 4, "a" * 64, run="run-two" if case == "another_run" else "run-one")
    if case == "elsewhere":
        seen["summary"]["runDir"] = str(tmp_path / "final" / ("a" * 32))
    entry, gateway = remote_run_read_with_its_facts(tmp_path, monkeypatch, seen)
    write_task_result(tmp_path, entry.task_id, STATUS_COMPLETED)
    body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)
    row = stored_receipt(tmp_path, entry.task_id)
    assert not {"terminal_sha", "run_dir"} & set(row["staged_output"]) and "run_dir" not in row["engine_locator"]
    assert current.run(tmp_path, entry.run_id).output_run_dir == ""
    assert published_text(tmp_path, entry.task_id, row["staged_output"]["sha256"]) == "answer A"


@pytest.mark.parametrize("facts", [True, False], ids=["with_output_facts", "folder_alone"])
def test_an_older_receipts_unnamed_folder_leaves_with_the_next_refresh(tmp_path, monkeypatch, money, facts):
    """A receipt an older version wrote showed the settlement's folder beside the run's observation, naming none. The
    next refresh, with that observation's own folder still unconfirmed, publishes the run's locator without it: beside
    the output facts, or empty when the folder was the settlement's only fact. Nothing is read or paid again."""
    from ouroboros import delegate_terminal
    from ouroboros.task_results import STATUS_COMPLETED, load_task_result, write_task_result

    seen, folder = read_with_its_facts("answer A", 4, "a" * 64)
    if not facts:
        del seen["primaryOutput"]
    entry, _gateway = remote_run_read_with_its_facts(tmp_path, monkeypatch, seen)
    write_task_result(tmp_path, entry.task_id, STATUS_COMPLETED)
    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, entry.task_id)
    receipt = stored_receipt(tmp_path, entry.task_id)
    assert receipt["engine_locator"] == (
        {"primary_output": {"bytes": len(b"answer A"), "truncated": False}} if facts else {})
    audit = load_task_result(tmp_path, entry.task_id)["delegate_terminal_reconciliation"]
    older = {**receipt, "engine_locator": {**receipt["engine_locator"], "run_dir": folder}}  # as it was printed
    assert delegate_terminal.record_terminal_reconciliation(tmp_path, entry.task_id, {**audit, "terminal_runs": [older]})
    assert stored_receipt(tmp_path, entry.task_id) == older
    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, entry.task_id)
    assert stored_receipt(tmp_path, entry.task_id) == receipt
    assert sum(row.get("type") == custody.SETTLED for row in custody.custody_rows(tmp_path)) == 1 and len(money) == 1


def test_a_refused_new_answer_row_is_not_collected_while_unchanged_bytes_are(tmp_path, monkeypatch, money):
    """A whole final stands and its earlier answer reads now: the pass publishes new bytes with the engine's folder, the
    row comes back refused and the attempt still records that folder, yet the ordinary return is pending, with the old
    bytes, the payment, the earlier answer's debt and the attempt's retry as they were. A pass that writes nothing (the
    read fails again, the bytes stay) is collected: never a false refusal."""
    from tests._terminal_answer_pair import transient

    entry, gateway, pair, mirror, folder = remote_run_owing_its_earlier_answer(tmp_path, monkeypatch)
    initial = current.run(tmp_path, entry.run_id)
    attempt = copy.deepcopy(initial.collection_attempt)
    mirror[0], pair.read_error = (folder, {"state": "mirrored"}), None
    with monkeypatch.context() as journal:
        refusing(journal, custody.OUTPUT_SPILLED)
        refused = body.collect_terminal(tmp_path, entry.run_id, gateway=gateway, output_retry=True)

    held = current.run(tmp_path, entry.run_id)
    snapshot = {"terminal_sha": held.terminal_source["sha256"], "run_dir": str(folder)}
    assert refused["output_retention"]["published"] is False and refused["status"] == "pending"
    assert "reason" not in refused, "the folder is held: only the answer row was refused"
    assert held.collection_attempt == {**attempt, "fact_snapshot": snapshot}, "the attempt took the folder, its retry as it was"
    assert (held.output_sha, held.output_source, held.output_complete) == (
        initial.output_sha, initial.output_source, True)
    assert body.earlier_answer_owed(held, body.retained_payload(tmp_path, held)) and len(money) == 1

    pair.read_error = transient()
    quiet = body.collect_terminal(tmp_path, entry.run_id, gateway=gateway, output_retry=True)
    assert quiet["status"] == "collected" and quiet["output_retention"]["published"] is True
    assert current.run(tmp_path, entry.run_id).collection_attempt == held.collection_attempt


def test_an_answer_row_holds_a_folder_only_for_the_observation_it_was_read_for():
    """The reducer (``apply_output_spilled``, behind both the live row and the replayed chain) keeps a snapshot only
    when it names the observation its own row names (a row naming none keeps nothing, whatever an earlier row left);
    a later observation never shows the earlier one's folder, and a row without a snapshot, or a re-staged answer,
    leaves what the attempt holds."""
    from ouroboros.delegate_output import recorded_engine_locator

    seen, other = "a" * 64, "b" * 64
    snapshot = {"terminal_sha": seen, "run_dir": "/mirror/final/run"}
    row = {"type": custody.OUTPUT_SPILLED, "run_id": "r", "task_id": "t", "staged": True, "artifact": "out.json",
           "source": {"sha256": "c" * 64}, "sha256": "c" * 64, "full_content": True, "terminal_sha": seen,
           "fact_snapshot": snapshot}
    state = {"r": custody.RunCustody(run_id="r", task_id="t", terminal_source={"sha256": seen})}

    custody._apply(state, {**row, "fact_snapshot": {**snapshot, "terminal_sha": other}})
    assert state["r"].collection_attempt == {} and state["r"].output_terminal_sha == seen

    custody._apply(state, {key: value for key, value in row.items() if key != "terminal_sha"})  # inherits ``seen``
    assert state["r"].collection_attempt == {} and state["r"].output_terminal_sha == seen

    custody._apply(state, row)
    held = state["r"]
    assert held.collection_attempt == {"fact_snapshot": snapshot} and held.output_complete
    assert recorded_engine_locator(held)["run_dir"] == "/mirror/final/run"

    custody._apply(state, {key: value for key, value in {**row, "sha256": "d" * 64}.items() if key != "fact_snapshot"})
    assert held.collection_attempt == {"fact_snapshot": snapshot} and held.output_sha == "d" * 64

    held.terminal_source = {"sha256": other}  # the run's next observation: the folder of the first is not its folder
    assert "run_dir" not in (recorded_engine_locator(held) or {})


def test_an_audit_read_before_the_folder_was_recorded_cannot_take_it_out_of_the_stored_result(tmp_path, monkeypatch, money):
    """The refresh that published the folder is acknowledged; an audit that read custody before it was recorded (the
    sweep's shared snapshot, a slow writer) then lands: the stored receipt keeps the folder of the same observation
    and is not written again, and the run's cost stays paid once."""
    from ouroboros import delegate_terminal

    entry, gateway, folder, _early, stale = finished_remote_task(tmp_path, monkeypatch)
    body.collect_terminal(tmp_path, entry.run_id, gateway=gateway)
    published = stored_receipt(tmp_path, entry.task_id)
    assert published["engine_locator"]["run_dir"] == str(folder) and "staged_output" in published

    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, entry.task_id, snapshot=stale) is False

    assert stored_receipt(tmp_path, entry.task_id) == published
    assert len(money) == 1 and sum(row.get("type") == custody.SETTLED for row in custody.custody_rows(tmp_path)) == 1


def test_question_observation_never_answers_and_terminal_clears_pending(tmp_path):
    entry = started(tmp_path)
    detail = {"summary": {"runId": entry.run_id, "state": "running"}, "lastSeq": 2,
              "pendingInteractions": [{"interactionId": "q1", "questions": [{"id": "file", "question": "which file?"}]}]}
    assert body.observe_run(tmp_path, entry, detail)
    now = current.run(tmp_path, entry.run_id)
    assert now.pending_interaction_ids == ["q1"] and now.interaction_source
    before = len(list(custody.custody_rows(tmp_path)))
    assert not body.observe_run(tmp_path, now, detail)
    assert len(list(custody.custody_rows(tmp_path))) == before
    assert body.observe_run(tmp_path, now, terminal(seq=3))
    assert current.run(tmp_path, entry.run_id).pending_interaction_ids == []


def test_foreign_observation_cannot_write_custody(tmp_path):
    entry = started(tmp_path)
    with pytest.raises(ValueError, match="another run"):
        body.observe_run(tmp_path, entry, terminal("run-foreign"))
    assert not current.run(tmp_path, entry.run_id).terminal_state


def test_collector_lock_is_a_quiet_join_not_an_integration_error(tmp_path, money):
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    entry = started(tmp_path)
    body.observe_run(tmp_path, entry, terminal())
    path = custody.disposition_lock_path(tmp_path, entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = acquire_exclusive_file_lock(path, timeout_sec=0)
    assert fd is not None
    try:
        assert body.collect_terminal(tmp_path, entry.run_id) == {
            "status": "pending", "reason": "collection_in_progress"}
        assert not money
    finally:
        release_exclusive_file_lock(path, fd)
    assert body.collect_terminal(tmp_path, entry.run_id)["status"] == "collected"


def test_an_unavailable_collector_lock_is_not_called_another_collection(tmp_path, monkeypatch, money):
    import errno

    from tests._shared import full_disk_at

    entry = started(tmp_path)
    body.observe_run(tmp_path, entry, terminal())
    full_disk_at(monkeypatch, "disposition")
    assert body.collect_terminal(tmp_path, entry.run_id) == {
        "status": "pending", "reason": "collection_lock_unavailable",
        "lock_outcome": {"reason": "unknown", "errno": errno.ENOSPC}}
    assert not money and not current.run(tmp_path, entry.run_id).settled


def test_foreground_supervision_joins_collection_without_a_model_wake(tmp_path, monkeypatch, money):
    from ouroboros import delegate_supervision
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.tools.delegate_terminal_evidence import collect_and_deliver_terminal
    from ouroboros.tools.registry import ToolContext

    entry = started(tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    path = custody.disposition_lock_path(tmp_path, entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = acquire_exclusive_file_lock(path, timeout_sec=0)
    assert fd is not None
    monkeypatch.setattr(delegate_supervision, "_leaf_live_input", lambda *args: "unknown")
    monkeypatch.setattr(delegate_supervision, "_TICK_SEC", 0)
    observations = []
    def observed(*args, **kwargs):
        nonlocal fd
        if observations:
            release_exclusive_file_lock(path, fd)
            fd = None
        payload = collect_and_deliver_terminal(ctx, entry.run_id, terminal(), body._shape(entry), entry, None)
        observations.append(payload)
        return json.dumps(payload)
    try:
        result = wake_now(ctx, entry.run_id, wait_once=observed)
    finally:
        if fd is not None:
            release_exclusive_file_lock(path, fd)
    assert len(observations) == 2
    assert observations[0]["status"] == "observation_pending" and observations[0]["answered"]
    assert observations[0]["reason"] == "collection_in_progress"
    assert json.loads(result.text)["status"] == "terminal" and len(money) == 1


def test_foreground_supervision_wakes_on_terminal_custody_without_a_collector(tmp_path, monkeypatch):
    from ouroboros import delegate_supervision
    from ouroboros.tools.registry import ToolContext

    entry = started(tmp_path)  # the body saw the run end before its output was retained here
    assert body.observe_run(tmp_path, entry, {"summary": {"runId": entry.run_id, "state": "succeeded"}, "lastSeq": 4})
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    monkeypatch.setattr(delegate_supervision, "_leaf_live_input", lambda *args: "unknown")
    result = wake_now(ctx, entry.run_id, wait_once=lambda *_a, **_k:
        json.dumps({"status": "no_progress", "run_id": entry.run_id}))
    payload = json.loads(result.text)
    assert payload["status"] == "terminal_custody"
    assert payload["terminal_facts"] == [{"id": "run:" + entry.run_id,
                                          "reason": "run:" + entry.run_id, "state": "succeeded"}]


def test_collector_does_not_take_over_review_panel(tmp_path, money):
    entry = started(tmp_path, source="review_substrate_commit")
    assert entry.review_owned
    result = body.collect_terminal(tmp_path, entry.run_id, detail=terminal())
    assert result["reason"] == "collection_owner_mismatch" and not money
    assert not current.run(tmp_path, entry.run_id).terminal_state


@pytest.mark.parametrize("contended", [False, True])
def test_foreground_supervision_returns_review_collection_refusal(tmp_path, monkeypatch, money, contended):
    """A terminal execution cannot make a permanent collection refusal retryable."""
    from ouroboros import delegate_supervision
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.tools.delegate_terminal_evidence import collect_and_deliver_terminal
    from ouroboros.tools.registry import ToolContext

    entry = started(tmp_path, source="review_substrate_commit")
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    monkeypatch.setattr(delegate_supervision, "_leaf_live_input", lambda *args: "unknown")
    monkeypatch.setattr(delegate_supervision, "_TICK_SEC", 0)
    observations = []

    def observed(*args, **kwargs):
        assert not observations, "permanent collection refusal was silently retried"
        payload = collect_and_deliver_terminal(ctx, entry.run_id, terminal(), body._shape(entry), entry, None)
        observations.append(payload)
        return json.dumps(payload)

    lock = custody.disposition_lock_path(tmp_path, entry)
    fd = None
    if contended:
        lock.parent.mkdir(parents=True, exist_ok=True)
        fd = acquire_exclusive_file_lock(lock, timeout_sec=0)
        assert fd is not None
    try:
        result = wake_now(ctx, entry.run_id, wait_once=observed)
    finally:
        if fd is not None:
            release_exclusive_file_lock(lock, fd)
    payload = json.loads(result.text)
    assert len(observations) == 1
    assert payload["status"] == "refused" and payload["ok"] is False
    assert result.code == payload["host_code"] == "TOOL_REPORTED_FAILURE"
    assert payload["reason"] == "collection_owner_mismatch"
    assert payload["collection"] == {"status": "unavailable", "reason": "collection_owner_mismatch"}
    assert payload["state"] == "succeeded" and payload["answered"] is True
    assert payload["run_id"] == entry.run_id and payload["last_seq"] == 4
    assert "review" in payload["detail"].lower()
    assert "primary_output" not in payload and "output_delivery" not in payload
    fresh = current.run(tmp_path, entry.run_id)
    assert fresh.review_owned and fresh.task_id == entry.task_id
    assert fresh.terminal_state == "succeeded" and fresh.terminal_source
    assert not fresh.output_source and not fresh.output_consumed
    assert not fresh.settled and not fresh.ledger_recorded and not money
    assert not fresh.patch_captured and not fresh.patch_disposed


def test_foreground_collection_preserves_missing_custody_refusal(tmp_path, monkeypatch, money):
    from ouroboros import platform_layer
    from ouroboros.tools.delegate_terminal_evidence import collect_and_deliver_terminal
    from ouroboros.tools.registry import ToolContext

    entry = started(tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    acquire, read = platform_layer.acquire_exclusive_file_lock, current.run
    target_lock = custody.disposition_lock_path(tmp_path, entry)
    locked = False

    def acquired(path, **kwargs):
        nonlocal locked
        fd = acquire(path, **kwargs)
        if path == target_lock:
            locked = fd is not None
        return fd

    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", acquired)
    monkeypatch.setattr(current, "run", lambda *args, **kwargs: None if locked else read(*args, **kwargs))
    result = collect_and_deliver_terminal(ctx, entry.run_id, terminal(), body._shape(entry), entry, None)
    assert locked and result["status"] == "refused" and result["ok"] is False
    assert result["reason"] == "custody_missing"
    assert result["collection"] == {"status": "unavailable", "reason": "custody_missing"}
    assert not money and "primary_output" not in result


def test_missing_retention_stays_pending_without_fabricated_output(tmp_path, monkeypatch, money):
    from ouroboros.tools.delegate_terminal_evidence import collect_and_deliver_terminal
    from ouroboros.tools.registry import ToolContext

    entry = started(tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    monkeypatch.setattr(body, "_retain_output", lambda *args, **kwargs: {})
    result = collect_and_deliver_terminal(ctx, entry.run_id, terminal(), body._shape(entry), entry, None)
    assert result["status"] == "observation_pending" and result["collection"]["status"] == "pending"
    assert "primary_output" not in result and "output_delivery" not in result
    fresh = current.run(tmp_path, entry.run_id)
    assert not fresh.output_source and not fresh.output_complete and not fresh.output_consumed


def test_small_retained_inline_delivery_credits_only_the_actual_full_view(tmp_path, money):
    from ouroboros.delegate_output import acknowledge_staged_output_delivery
    from ouroboros.tools.delegate_terminal_evidence import _retained_terminal_payload
    entry = started(tmp_path)
    body.collect_terminal(tmp_path, entry.run_id, detail=terminal())
    ctx = SimpleNamespace(task_id=entry.task_id, drive_root=tmp_path, budget_drive_root=tmp_path,
                          task_metadata={})
    payload = _retained_terminal_payload(ctx, current.run(tmp_path, entry.run_id))
    assert payload["output_delivery"]["complete"]
    assert not current.run(tmp_path, entry.run_id).output_consumed
    acknowledge_staged_output_delivery(ctx, {}, {"result": json.dumps(payload), "result_partial": True})
    assert not current.run(tmp_path, entry.run_id).output_consumed
    acknowledge_staged_output_delivery(ctx, {}, {"result": json.dumps(payload), "result_partial": False})
    assert current.run(tmp_path, entry.run_id).output_consumed


@pytest.mark.parametrize("sibling", [False, True])
@pytest.mark.parametrize("step", [False, True])
def test_inline_credit_keeps_the_original_batch_price_even_beside_a_file(tmp_path, money, sibling, step):
    """The whole answer and its empty envelope can select different density witnesses."""
    import math

    from ouroboros.tools.delegate_terminal_evidence import _retained_terminal_payload
    from ouroboros.tools.tool_result import ToolResult
    from tests._tool_result_delivery_shared import deliver, delivery_ctx, result_row

    entry = started(tmp_path)
    body.collect_terminal(tmp_path, entry.run_id, detail=terminal(text="x" * 11_000))
    ctx = delivery_ctx(tmp_path, entry.task_id)
    payload = _retained_terminal_payload(ctx, current.run(tmp_path, entry.run_id))
    assert payload["output_delivery"]["complete"] and not current.run(tmp_path, entry.run_id).output_consumed
    rows = [result_row("wait", "delegate_wait", json.dumps(payload), args={"run_id": entry.run_id})]
    if sibling:
        page = ToolResult(status="ok", code="OK", text="ok\n", meta={"read_view": {"opened_root": "active_workspace"}})
        rows.append(result_row("read", "read_file", page.text, args={"path": "file"}, typed=page))

    def fit(messages, schemas):
        raw = 50_000 + sum(len(m["content"]) for m in messages) // 4
        density = 1.25 if step and raw > 52_000 else 0.65
        return dict(raw_input_tokens=raw, estimated_input_tokens=math.ceil(raw * density),
                    capacity_total_tokens=80_000, response_reserve_tokens=8_192,
                    measurement_density=density, send_tail=lambda pending: (0, density))

    _, trace = deliver(ctx, rows, fit)
    assert bool(trace["tool_calls"][0].get("result_partial")) is step
    assert current.run(tmp_path, entry.run_id).output_consumed is not step


def _until(check):
    end = time.monotonic() + 10
    while time.monotonic() < end:
        if check():
            return
        time.sleep(.01)
    raise AssertionError("physical work did not reach the expected barrier")


def test_slow_capture_does_not_block_another_terminal_observation(tmp_path, monkeypatch, money, capture_child):  # noqa: F811
    from ouroboros.tools import delegate_integration
    a = started(tmp_path, "run-a", execution_root=str(tmp_path / "copy-a"), snapshot_id="snap-a")
    b = started(tmp_path, "run-b")
    entered, release = threading.Event(), threading.Event()
    original = delegate_integration.capture_terminal_patch_for_drive

    def capture(root, entry, **kw):
        if entry.run_id == a.run_id:
            entered.set()
            assert release.wait(10)
            return None
        return original(root, entry, **kw)

    monkeypatch.setattr(delegate_integration, "capture_terminal_patch_for_drive", capture)

    class Gateway:
        def get_run(self, rid, **kwargs):
            return terminal(rid)
        def close(self):
            pass

    runtime = body.start_body_runtime(tmp_path, gateway_factory=Gateway)
    try:
        assert runtime.ensure_runs([(a.run_id, a.invocation_id)], task_id=a.task_id)
        _until(lambda: current.run(tmp_path, a.run_id).terminal_state)
        runtime.tick()
        assert entered.wait(10)
        assert body_runtime_same(tmp_path, runtime)
        from ouroboros.tools.delegate_terminal_evidence import collect_and_deliver_terminal
        from ouroboros.tools.registry import ToolContext
        ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=a.task_id)
        available = collect_and_deliver_terminal(ctx, a.run_id, terminal(a.run_id), body._shape(a), a, None)
        assert available["status"] == "terminal" and available["output_delivery"]["complete"]
        assert available["workspace_capture"]["status"] == "pending"
        assert available["settlement"]["settled"] and not release.is_set()
        assert runtime.ensure_runs([(b.run_id, b.invocation_id)])
        _until(lambda: current.run(tmp_path, b.run_id).terminal_state)
        assert not release.is_set()
        body.stop_body_runtime(tmp_path, wait=False)
        assert not runtime.ensure_runs([(b.run_id, b.invocation_id)])
        assert any(thread.is_alive() for thread in capture_child.threads.values()), "the maintenance child still owns physical capture"
    finally:
        release.set()
        runtime.close(wait=True)
    assert body.body_runtime(tmp_path) is None


def body_runtime_same(root, runtime):
    return body.body_runtime(root) is runtime and runtime.identity()["active"]


def test_raw_custody_decode_does_not_hold_the_read_transaction(tmp_path, monkeypatch):
    from ouroboros import store
    from contextlib import contextmanager
    started(tmp_path)
    inside = False
    real = store.open_store
    @contextmanager
    def observed(*args, **kwargs):
        nonlocal inside
        with real(*args, **kwargs) as txn:
            inside = True
            try:
                yield txn
            finally:
                inside = False
    original = current._decode
    def decode(raw):
        assert not inside
        return original(raw)
    monkeypatch.setattr(store, "open_store", observed)
    monkeypatch.setattr(current, "_decode", decode)
    assert list(current.runs(tmp_path, "task_id=?", ("task-one",))) == ["run-one"]


def test_body_output_remains_readable_when_engine_is_gone(tmp_path, monkeypatch, money):
    from ouroboros.tools import delegate
    from ouroboros.gateways import claudexor as gateway
    from ouroboros.tools.registry import ToolContext
    entry = started(tmp_path)
    body.collect_terminal(tmp_path, entry.run_id, detail=terminal())
    contacted = []
    class Gone:
        def handshake(self, **kwargs):
            contacted.append(True)
            raise gateway.ClaudexorUnavailable("daemon_unreachable", "offline")
        def close(self):
            pass
    monkeypatch.setattr(gateway, "ClaudexorGateway", lambda *a, **kw: Gone())
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    payload = json.loads(delegate._read_run(ctx, entry.run_id))
    assert payload["status"] == "terminal"
    assert payload["primary_output"]["text"] == "complete answer"
    assert payload["current_observation"]["status"] == "retained" and not contacted
    assert not current.run(tmp_path, entry.run_id).output_consumed


def test_body_captures_real_snapshot_but_does_not_apply_or_dispose_it(tmp_path, monkeypatch, money):
    from pathlib import Path
    from tests.test_delegated_run_isolation import TestCaptureAndIntegrate, _isolated_entry
    from ouroboros.subagent_worktrees import find_execution_snapshot
    target, ctx, handle = TestCaptureAndIntegrate()._provisioned(tmp_path, monkeypatch)
    execution = Path(handle.path)
    (execution / "tracked.txt").write_text("body collected change\n", encoding="utf-8")
    entry = _isolated_entry(ctx, target, handle)
    root = custody.custody_root(ctx)
    assert custody.record_started(root, entry)
    result = body.collect_terminal(root, entry.run_id, detail=terminal(entry.run_id))
    fresh = current.run(root, entry.run_id)
    assert result["workspace_capture"]["status"] == "ready_with_changes"
    assert fresh.patch_captured and not fresh.patch_disposed
    assert find_execution_snapshot(handle.snapshot_id)
    assert (target / "tracked.txt").read_text(encoding="utf-8") != "body collected change\n"
    assert fresh.output_complete and not fresh.output_consumed


def test_one_unanswered_reader_does_not_hide_another_selected_run(tmp_path, monkeypatch, money):
    entered, release = threading.Event(), threading.Event()
    a, b = started(tmp_path, "run-a"), started(tmp_path, "run-b")
    class Gateway:
        def get_run(self, rid, **kwargs):
            if rid == a.run_id:
                entered.set()
                assert release.wait(10)
            return terminal(rid)
        def close(self):
            pass
    runtime = body.start_body_runtime(tmp_path, gateway_factory=Gateway)
    try:
        assert entered.wait(10)
        _until(lambda: current.run(tmp_path, b.run_id).terminal_state)
        assert not current.run(tmp_path, a.run_id).terminal_state
        runtime.close(wait=False)
        assert body.start_body_runtime(tmp_path, gateway_factory=Gateway) is runtime
    finally:
        release.set()
        runtime.close(wait=True)


def test_observation_reuses_one_client_and_rebuilds_it_after_a_failed_read(tmp_path):
    """A handshake and an HTTP client per poll of every held run kept the server busy: the
    generation keeps one client, drops it on a failed read and closes it when it ends."""
    a, b = started(tmp_path, "run-a"), started(tmp_path, "run-b")
    made, closed, fail = [], [], {"once": True}
    class Gateway:
        def __init__(self):
            made.append(self)
        def get_run(self, rid, **kwargs):
            if rid == a.run_id and fail.pop("once", False):
                raise ConnectionError("the daemon moved")
            return {"summary": {"runId": rid, "state": "running", "effectiveAccess": "readonly"}, "lastSeq": 1,
                    "pendingInteractions": []}
        def close(self):
            closed.append(self)
    stop = threading.Event()
    stop.set()  # no background ticks: the observations below are the only ones
    runtime = body.BodyRuntime(tmp_path, stop_event=stop, gateway_factory=Gateway)
    runtime.thread.join(10)
    with pytest.raises(ConnectionError):
        runtime._observe(a)
    for entry in (a, b, b, a):
        runtime._observe(entry)
    assert len(made) == 2 and closed == [made[0]]
    runtime._drop_observer_gateway()
    assert closed == made


def test_automatic_availability_is_not_an_owner_omission(tmp_path, money):
    from ouroboros.context_health import _unread_output_line
    entry = started(tmp_path)
    body.collect_terminal(tmp_path, entry.run_id, detail=terminal())
    fresh = current.run(tmp_path, entry.run_id)
    assert _unread_output_line(tmp_path, fresh, entry.task_id).startswith("INFO: DELEGATED RESULT AVAILABLE")
    assert custody.record_settled_unread(tmp_path, fresh)
    assert _unread_output_line(tmp_path, fresh, entry.task_id).startswith("WARNING: DELEGATED RESULT NEVER READ")


def test_closing_runtime_does_not_start_later_collection_phases(tmp_path, monkeypatch, money):
    from ouroboros.tools import delegate_integration
    entry = started(tmp_path)
    stop = threading.Event()
    original = body._retain_output
    def retained(*a, **kw):
        answer = original(*a, **kw)
        stop.set()
        return answer
    monkeypatch.setattr(body, "_retain_output", retained)
    monkeypatch.setattr(delegate_integration, "capture_terminal_patch_for_drive",
        lambda *a, **kw: pytest.fail("capture started after runtime closed"))
    result = body.collect_terminal(tmp_path, entry.run_id, detail=terminal(), stopped=stop.is_set)
    assert result["status"] == "pending" and not money
    fresh = current.run(tmp_path, entry.run_id)
    assert fresh.terminal_source and fresh.output_complete and not fresh.settled


@pytest.mark.parametrize("strategy", ["direct", "copy"])
def test_directory_capture_keeps_complete_files_while_money_is_pending(tmp_path, monkeypatch, strategy):
    from pathlib import Path
    from ouroboros import usage_accounting
    from ouroboros.delegate_directory import capture_directory_result
    from tests.test_delegated_directory import DirectoryEngine, context, entry as directory_entry

    ctx, target = context(tmp_path, monkeypatch)
    engine, held = DirectoryEngine(target, strategy), directory_entry(ctx, target, strategy)
    held.settled = False
    held.invocation_id = "directory-invocation"
    held.authority_source = "external_workspace_root"
    assert custody.record_started(ctx.drive_root, held)
    with pytest.raises(ValueError, match="has not completed"):
        capture_directory_result(ctx.drive_root, held, engine)
    monkeypatch.setattr(usage_accounting, "record_subscription_session",
                        lambda *a, **kw: (_ for _ in ()).throw(OSError("ledger busy")))

    result = body.collect_terminal(ctx.drive_root, held.run_id, gateway=engine, detail=terminal(held.run_id))
    fresh = current.run(ctx.drive_root, held.run_id)
    captured = result["workspace_capture"]
    assert captured["status"] == "ready" and captured["capture_kind"] == "engine_directory"
    assert captured["complete"] is True
    from ouroboros.task_source_views import read_virtual_handle_bytes  # the reader of a container-kept capture file

    assert read_virtual_handle_bytes(Path(captured["file_outputs"][1]["path"])) == engine.body
    assert fresh.terminal_state == "succeeded" and fresh.patch_captured and fresh.output_complete
    assert not fresh.settled and not fresh.ledger_recorded and not fresh.output_consumed
    assert not fresh.patch_disposed and not engine.applies and not engine.decisions
    assert held.run_id in current.runs(ctx.drive_root, "state=?", (current.HELD,))
    assert not (target / ".git").exists() and not (target / "out.bin").exists()


def test_a_typed_capture_failure_stays_owed(tmp_path, monkeypatch, money):
    """A capture that reports ``status: failed`` (its exception was caught inside) is a failure
    the collector keeps owing, not a success that erases it; a later good capture clears it."""
    from ouroboros.tools import delegate_integration

    entry = started(tmp_path)
    outcomes = iter([{"status": "failed", "note": "patch capture failed (RuntimeError: Symlink loop)"},
                     {"status": "ready_with_changes"}])
    monkeypatch.setattr(delegate_integration, "capture_terminal_patch_for_drive", lambda *a, **kw: next(outcomes))
    failures = {}
    first = body.collect_terminal(tmp_path, entry.run_id, detail=terminal(), failures=failures)
    assert "capture:RuntimeError" in first["errors"] and "capture" in failures
    assert first["workspace_capture"]["status"] == "failed"
    second = body.collect_terminal(tmp_path, entry.run_id, detail=terminal(), failures=failures, recapture=True)
    assert not any(error.startswith("capture:") for error in second["errors"]) and "capture" not in failures
