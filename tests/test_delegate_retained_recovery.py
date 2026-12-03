"""Retained terminal facts survive transport loss and keep the same reader duties."""
from __future__ import annotations

import json
from pathlib import Path
import threading

import pytest

from tests._delegate_capture_child import capture_child  # noqa: F401

from ouroboros import delegate_collection as body
from ouroboros import delegate_custody as custody
from ouroboros import delegate_custody_current as current
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.tools.delegate_terminal_evidence import collect_and_deliver_terminal, retained_terminal_result
from ouroboros.tools.registry import ToolContext
from tests._worlds import clone_repository, world
from tests.test_delegate_body_collection import _until, money, started, terminal  # noqa: F401


def _recovery_target(tmp_path):
    """Clone the immutable capture target; Git setup is paid once per run."""
    from tests.test_delegated_run_isolation import _seed_target

    template = world("delegate-retained-recovery-target", _seed_target) / "target"
    return clone_repository(template, tmp_path / "target")


def _provisioned_recovery(tmp_path, monkeypatch):
    """Provision one private snapshot from the shared target world."""
    from ouroboros.subagent_worktrees import provision_execution_snapshot
    from tests.test_delegated_run_isolation import _nanny_ctx

    target = _recovery_target(tmp_path)
    ctx = _nanny_ctx(tmp_path, target, monkeypatch)
    handle = provision_execution_snapshot(target_root=target, task_id="t-nanny", snapshot_id="snapX")
    custody._CUSTODY.clear()
    return target, ctx, handle


class AbsentGateway:
    store_identity = "store-a"

    def __init__(self, *, handshake_error=False):
        self.reads = 0
        self.closed = False
        self.handshake_error = handshake_error

    def handshake(self):
        if self.handshake_error:
            raise ClaudexorUnavailable("daemon_unreachable", "controlled transport gap")

    def get_run(self, rid):
        from tests._shared import run_absent_in

        self.reads += 1
        raise run_absent_in(self.store_identity)

    def close(self):
        self.closed = True


def recover(root, entry, factory, surface):
    if surface == "task":
        return custody.reconcile_task_runs(root, entry.task_id, gateway_factory=factory)
    if surface == "exit":
        return custody.release_task_runs(root, entry.task_id)
    return custody.reconcile_orphaned_runs(root, running_task_ids=set(), gateway_factory=factory)


@pytest.mark.parametrize(("pending", "transport", "surface"), [
    (False, "absent", "task"),
    (False, "handshake", "exit"),
    (True, "factory", "orphan"),
])
def test_settled_local_capture_recovers_without_remote_run(tmp_path, monkeypatch, money, surface, transport, pending):  # noqa: F811
    from ouroboros import claudexor_daemon
    from ouroboros import delegate_capture_job
    from ouroboros.subagent_worktrees import find_execution_snapshot
    from ouroboros.tools import delegate_integration
    from tests.test_delegated_run_isolation import _isolated_entry
    from tests.test_exit_does_not_admit import INVOCATION, _pending, _pending_ids

    target, ctx, handle = _provisioned_recovery(tmp_path, monkeypatch)
    execution = Path(handle.path)
    (execution / "tracked.txt").write_text("retained work\n", encoding="utf-8")
    entry = _isolated_entry(ctx, target, handle, settled=False)
    root = custody.custody_root(ctx)
    assert custody.record_started(root, entry)
    with monkeypatch.context() as temporary:
        def unavailable(*args, **kwargs):
            raise OSError("controlled capture outage")
        temporary.setattr(delegate_integration, "capture_terminal_patch_for_drive", unavailable)
        body.collect_terminal(root, entry.run_id, detail=terminal(entry.run_id))
    before = current.run(root, entry.run_id)
    assert before.settled and body.collection_pending(before)
    if pending:
        _pending(root, task_id=entry.task_id)
    gateway = AbsentGateway(handshake_error=transport == "handshake")
    connections = []
    def factory():
        connections.append(True)
        if transport == "factory":
            raise ClaudexorUnavailable("daemon_unreachable", "controlled factory gap")
        return gateway
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **kw: factory())
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway",
                        lambda **kw: pytest.fail("collection at exit cannot start a daemon"))
    monkeypatch.setattr(gateway, "start_run",
                        lambda *a, **kw: pytest.fail("collection cannot replay a pending start"), raising=False)
    outcomes = recover(root, entry, None, surface)  # public default must attach only
    assert not current.run(root, entry.run_id).patch_captured
    if pending:
        assert _pending_ids(root, entry.task_id) == [INVOCATION]
        retained = [row for row in outcomes if row.get("action") == "invocation_retained"]
        assert bool(retained) == (surface == "orphan")
    capture = delegate_capture_job._capture
    entered, release = threading.Event(), threading.Event()
    def gated_capture(*args, **kwargs):
        entered.set()
        assert release.wait(10), "child capture gate was not released"
        return capture(*args, **kwargs)
    monkeypatch.setattr(delegate_capture_job, "_capture", gated_capture)
    runtime = body.start_body_runtime(root, gateway_factory=factory)
    try:
        _until(entered.is_set)
        assert not current.run(root, entry.run_id).patch_captured
        release.set()
        _until(lambda: current.run(root, entry.run_id).patch_captured)
    finally:
        release.set()
        runtime.close(wait=True)
    after = current.run(root, entry.run_id)
    assert after.patch_captured and not body.collection_pending(after)
    assert after.terminal_source == before.terminal_source
    assert after.output_source == before.output_source and not after.output_consumed
    assert not after.patch_disposed and find_execution_snapshot(handle.snapshot_id)
    assert (target / "tracked.txt").read_text(encoding="utf-8") != "retained work\n"
    assert gateway.reads == 0 and len(money) == 1
    assert not connections and not gateway.closed, "local capture neither opens nor closes an unused gateway"
    assert not any(row["type"] == custody.CLOSED_ABSENT for row in custody.custody_rows(root))


def test_unchanged_local_debt_emits_no_reconciliation_storm(tmp_path, monkeypatch, money):  # noqa: F811
    from ouroboros.tools import delegate_integration
    calls = []
    def unavailable(*args, **kwargs):
        calls.append(True)
        raise OSError("same capture outage")
    monkeypatch.setattr(delegate_integration, "capture_terminal_patch_for_drive", unavailable)
    entry = started(tmp_path, execution_root=str(tmp_path / "copy"), snapshot_id="snap")
    body.collect_terminal(tmp_path, entry.run_id, detail=terminal())
    gateway = AbsentGateway()
    first = recover(tmp_path, entry, lambda: gateway, "orphan")
    assert first == []
    after_first = list(custody.custody_rows(tmp_path))
    for _ in range(3):
        result = recover(tmp_path, entry, lambda: gateway, "orphan")
        assert result == []
    assert len(calls) == 1, "control reconciliation leaves local collection to the body"
    assert list(custody.custody_rows(tmp_path)) == after_first
    assert current.run(tmp_path, entry.run_id).settled and len(money) == 1
    assert body.collection_pending(current.run(tmp_path, entry.run_id))
    assert gateway.reads == 0


@pytest.mark.parametrize("review", [False, True])
def test_unsettled_absence_keeps_existing_recovery_semantics(tmp_path, review):
    entry = started(tmp_path, daemon_store_id="store-a",
                    **({"source": "review_substrate:slot"} if review else {}))
    assert entry.review_owned == review
    gateway = AbsentGateway()
    result = recover(tmp_path, entry, lambda: gateway, "orphan")
    assert result[0]["action"] == "absent" and gateway.reads == 1
    assert gateway.closed, "an acquired observation client is still closed"
    assert len([row for row in custody.custody_rows(tmp_path) if row["type"] == custody.CLOSED_ABSENT]) == 1


def test_retained_preview_records_same_unread_duty_once_and_eof_clears_it(tmp_path, monkeypatch, money):  # noqa: F811
    from ouroboros import delegate_output
    from tests.test_delegate_retry_output import read_whole
    monkeypatch.setattr(delegate_output, "_READ_COVERAGE", {})
    entry = started(tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    body.collect_terminal(tmp_path, entry.run_id, detail=terminal(text="x" * 400_000))
    before = current.run(tmp_path, entry.run_id)
    assert before.settled and not before.unread_disclosed and not before.output_consumed
    fast = retained_terminal_result(ctx, entry.run_id)
    assert fast and not fast["output_delivery"]["complete"]
    assert "result_not_collected" in fast
    fresh = current.run(tmp_path, entry.run_id)
    assert fresh.unread_disclosed and not fresh.output_consumed
    ordinary = collect_and_deliver_terminal(ctx, entry.run_id, terminal(text="x" * 400_000),
                                             body._shape(fresh), fresh, None)
    assert ordinary["result_not_collected"] == fast["result_not_collected"]
    assert ordinary["output_delivery"]["artifact"]["sha256"] == fast["output_delivery"]["artifact"]["sha256"]
    assert retained_terminal_result(ctx, entry.run_id)["result_not_collected"] == fast["result_not_collected"]
    rows = [row for row in custody.custody_rows(tmp_path) if row["type"] == custody.SETTLED_UNREAD]
    assert len(rows) == 1 and rows[0]["source"] == before.output_source
    read_whole(ctx, fast["output_delivery"]["artifact"])
    after_eof = retained_terminal_result(ctx, entry.run_id)
    assert after_eof["output_delivery"]["consumed"] and "result_not_collected" not in after_eof
    assert current.run(tmp_path, entry.run_id).output_consumed


@pytest.mark.parametrize("complete", [False, True])
def test_retained_inline_or_incomplete_source_does_not_claim_unread_full_result(tmp_path, money, complete):  # noqa: F811
    entry = started(tmp_path)
    detail = terminal(text="brief answer")
    if not complete:
        detail["primaryOutput"].update(bytes=400_000, truncated=True)
    body.collect_terminal(tmp_path, entry.run_id, detail=detail)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    payload = retained_terminal_result(ctx, entry.run_id, complete_only=complete)
    assert payload is not None and payload["output_delivery"]["complete"] == complete
    assert "result_not_collected" not in payload
    fresh = current.run(tmp_path, entry.run_id)
    assert fresh.output_complete == complete and not fresh.output_consumed and not fresh.unread_disclosed
    assert not any(row["type"] == custody.SETTLED_UNREAD for row in custody.custody_rows(tmp_path))


def _earlier_terminal(entry, text="14 tests passed"):
    observed = terminal(entry.run_id, text=text)
    observed["summary"]["id"] = entry.run_id
    observed["lastSeq"] = 19
    return observed


def _saved_primary(root, entry):
    from ouroboros.delegate_output import delegated_output_source_projection

    fresh = current.run(root, entry.run_id)
    retained = {"delegate_terminal_reconciliation": {"terminal_runs": [{"run_id": entry.run_id,
                "staged_output": {**fresh.output_source, "task_id": entry.task_id, "complete": True}}]}}
    saved = delegated_output_source_projection(root, retained, fresh.output_sha, 0, fresh.output_source["size"])
    assert saved["status"] == "available"
    return fresh, json.loads(saved["text"])["primary_output"]


def test_terminal_earlier_output_reaches_wait_and_scoped_saved_source(tmp_path, money):  # noqa: F811
    from ouroboros.artifacts import read_actor_source_bytes
    from tests._terminal_answer_pair import PairEngine, opted

    entry = started(tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    observed = _earlier_terminal(entry)
    earlier = {"path": "final/earlier-assistant-output.md", "text": "The latch can fail.", "bytes": 19, "truncated": False}
    engine = PairEngine(opted(observed, earlier))
    live = collect_and_deliver_terminal(ctx, entry.run_id, observed, body._shape(entry), entry, engine)
    assert live["primary_output"] == {**observed["primaryOutput"], "earlierAssistantOutput": earlier}
    from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC

    assert engine.calls == [("catalog", SHORT_POLL_TIMEOUT_SEC), ("get_earlier", entry.run_id, SHORT_POLL_TIMEOUT_SEC)]
    fresh, saved = _saved_primary(tmp_path, entry)
    original = json.loads(read_actor_source_bytes(tmp_path, entry.task_id, fresh.terminal_source))
    assert original["primaryOutput"] == observed["primaryOutput"]
    assert saved == live["primary_output"]


def test_an_earlier_output_read_that_failed_for_now_stays_owed_beside_the_complete_final(tmp_path, money):  # noqa: F811
    """The final stays whole and readable; only the earlier answer's read is owed, and the next explicit wait takes it
    and shows it at once."""
    from ouroboros.delegate_capture_attempt import output_owed
    from ouroboros.delegate_collection import earlier_answer_owed
    from tests._terminal_answer_pair import PairEngine, opted, transient

    entry = started(tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    observed = _earlier_terminal(entry)
    earlier = {"path": "final/earlier-assistant-output.md", "text": "The latch can fail.", "bytes": 19, "truncated": False}
    engine = PairEngine(opted(observed, earlier), read_error=transient())
    live = collect_and_deliver_terminal(ctx, entry.run_id, observed, body._shape(entry), entry, engine)
    assert live["primary_output"]["text"] == "14 tests passed"
    assert live["primary_output"]["earlierAssistantOutputUnavailable"] == "terminal_read_unavailable"
    assert live["primary_output"]["earlierAssistantOutputRead"]["retry"] == "transient"
    fresh, _ = _saved_primary(tmp_path, entry)
    assert fresh.output_complete and not output_owed(fresh)
    assert earlier_answer_owed(fresh, body.retained_payload(tmp_path, fresh))
    engine.read_error = None
    again = collect_and_deliver_terminal(ctx, entry.run_id, observed, body._shape(entry), entry, engine)
    assert again["primary_output"] == {**observed["primaryOutput"], "earlierAssistantOutput": earlier}
    fresh, saved = _saved_primary(tmp_path, entry)
    assert saved == again["primary_output"] and fresh.output_complete and not output_owed(fresh)
    assert not earlier_answer_owed(fresh, body.retained_payload(tmp_path, fresh))
    calls = list(engine.calls)
    collect_and_deliver_terminal(ctx, entry.run_id, observed, body._shape(entry), entry, engine)
    assert engine.calls == calls  # nothing is owed any more: no further read


@pytest.mark.parametrize("cut", [False, True])
def test_a_first_collection_without_a_transport_owes_the_earlier_answer_to_the_next_wait(tmp_path, money, cut):  # noqa: F811
    """No gateway at the first collection proves nothing about the earlier answer: the read is owed, a tick does not
    chase it, and the explicit wait that has a transport delivers the whole final with its earlier answer."""
    from ouroboros.delegate_capture_attempt import collection_due, output_owed
    from ouroboros.delegate_collection import earlier_answer_owed
    from tests._terminal_answer_pair import PairEngine, opted

    entry = started(tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    final = "whole final words " * 20000 if cut else "14 tests passed"
    observed = _earlier_terminal(entry, text=final)
    if cut:
        observed["primaryOutput"] = {**observed["primaryOutput"], "text": final[:262144], "truncated": True,
                                     "path": "final/answer.md"}
    first = collect_and_deliver_terminal(ctx, entry.run_id, observed, body._shape(entry), entry, None)
    assert "The latch can fail." not in json.dumps(first)
    _, kept = _saved_primary(tmp_path, entry)
    assert kept["earlierAssistantOutputRead"]["stage"] == "transport" and "earlierAssistantOutputUnavailable" not in kept
    fresh = current.run(tmp_path, entry.run_id)
    assert output_owed(fresh) is cut and fresh.output_complete is not cut
    assert earlier_answer_owed(fresh, body.retained_payload(tmp_path, fresh)) is not cut
    assert not collection_due(fresh, generation="another-body") or cut  # a complete final: no tick chases the read
    earlier = {"path": "final/earlier-assistant-output.md", "text": "The latch can fail.", "bytes": 19, "truncated": False}
    engine = PairEngine(opted(observed, earlier))
    engine.get_run_artifact = lambda run_id, path: final.encode()
    again = collect_and_deliver_terminal(ctx, entry.run_id, observed, body._shape(entry), entry, engine)
    fresh, saved = _saved_primary(tmp_path, entry)
    assert saved["earlierAssistantOutput"] == earlier and saved["text"] == final and fresh.output_complete
    assert [call[0] for call in engine.calls] == ["catalog", "get_earlier"] and not output_owed(fresh)
    # On this very wait: inline where the payload fits, else in the retained file the delivery points to whole.
    assert ("The latch can fail." in json.dumps(again)) is not cut
    assert cut is bool((again.get("output_delivery") or {}).get("inline_is_preview"))


def test_an_engine_without_the_opt_in_or_a_run_it_never_applies_to_owes_no_earlier_read(tmp_path, money):  # noqa: F811
    from ouroboros.delegate_capture_attempt import output_owed
    from tests._terminal_answer_pair import SILENT, PairEngine

    entry = started(tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    observed = _earlier_terminal(entry)
    engine = PairEngine(observed, catalog=SILENT)
    live = collect_and_deliver_terminal(ctx, entry.run_id, observed, body._shape(entry), entry, engine)
    assert live["primary_output"] == observed["primaryOutput"]
    assert not output_owed(current.run(tmp_path, entry.run_id))
    collect_and_deliver_terminal(ctx, entry.run_id, observed, body._shape(entry), entry, engine)
    assert [call[0] for call in engine.calls] == ["catalog"]
    failed = started(tmp_path, rid="run-failed")
    stopped = _earlier_terminal(failed)
    stopped["summary"]["state"] = "failed"
    collect_and_deliver_terminal(ctx, failed.run_id, stopped, body._shape(failed), failed, None)
    assert not output_owed(current.run(tmp_path, failed.run_id))  # a failed run has no earlier answer to owe


class _RunEngine:
    """The run's own engine as an explicit wait reaches it, attached only: the terminal's detail, its catalog and the
    earlier-output opt-in are its reads (``tests._terminal_answer_pair.PairEngine``); anything that would start or steer
    a run is recorded beside them, so the exact call list proves none happened."""

    engine_version = "test"

    def __init__(self, answer, observed, **kwargs):
        from tests._terminal_answer_pair import PairEngine

        self.pair, self.observed = PairEngine(answer, **kwargs), observed
        self.calls = self.pair.calls

    def operations(self, *, timeout_sec=None):
        return self.pair.operations(timeout_sec=timeout_sec)

    def get_run_with_earlier_output(self, run_id, *, timeout_sec=None):
        return self.pair.get_run_with_earlier_output(run_id, timeout_sec=timeout_sec)

    def get_run(self, run_id, *, timeout_sec=None):
        self.calls.append(("get_run", run_id))
        return json.loads(json.dumps(self.observed))

    def close(self):
        """An attached read owns nothing to stop."""

    def _steer(self, *args, **kwargs):
        self.calls.append(("steer", args))
        raise AssertionError("an explicit read never starts, steers or answers a run")

    start_run = cancel_run = send_run_message = answer_interaction = apply_run = decide_run = _steer


def _attached(monkeypatch, engine):
    """``claudexor_daemon.read_owned_gateway`` answering with ``engine`` until ``lost`` is set (engine not running)."""
    from ouroboros import claudexor_daemon

    def attach(**_kwargs):
        attach.attempts += 1
        if attach.lost:
            raise ClaudexorUnavailable("daemon_unreachable", "the engine is not running")
        return engine

    attach.attempts, attach.lost = 0, False
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", attach)
    return attach


@pytest.mark.parametrize("surface", ["read_run", "run_wait"])
@pytest.mark.parametrize("first", ["read_failed", "no_transport", "attempt_write_failed"])
def test_the_registered_wait_takes_an_owed_earlier_answer_before_it_shows_bytes(
        tmp_path, monkeypatch, money, surface, first):  # noqa: F811
    """The whole final was kept while the earlier answer's read failed for now (the opt-in refused at the wait that saw
    the terminal, or the body collected it with no transport). Every later ``delegate_wait`` read (``_read_run``,
    ``run_wait``) answers from those retained bytes, so their one reader retries the read: it attaches to the run's own
    engine, takes the answer before it shows anything, and the acknowledgement of that view names the new bytes, never
    the old ones. With nothing to take (no engine running, the read failing again, whatever failed before) the bytes
    and their receipt stay as they were; a passive read, the body's tick and a foreign reader retry nothing; a filled
    answer is never read again."""
    from ouroboros import delegate_supervision
    from ouroboros.delegate_capture_attempt import output_owed
    from ouroboros.delegate_collection import earlier_answer_owed
    from ouroboros.delegate_output import acknowledge_staged_output_delivery, output_consumed_by_reader
    from ouroboros.tools import delegate
    from ouroboros.tools.delegate_terminal_evidence import retained_terminal_after_gap
    from tests._terminal_answer_pair import opted, transient

    entry = started(tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    observed = _earlier_terminal(entry)
    earlier = {"path": "final/earlier-assistant-output.md", "text": "The latch can fail.", "bytes": 19, "truncated": False}
    engine = _RunEngine(opted(observed, earlier), observed, read_error=transient())
    attach = _attached(monkeypatch, engine)

    def read():
        return (delegate._read_run(ctx, entry.run_id) if surface == "read_run"
                else delegate_supervision.run_wait(ctx, entry.run_id).text)

    def shown(text):  # what the loop does with exactly the text the model was shown: its output and wake receipts
        acknowledge_staged_output_delivery(ctx, {}, {"result": text, "result_partial": False})
        if surface == "run_wait":
            assert delegate_supervision.acknowledge_pending_wake(ctx, text)
        return json.loads(text)

    def receipt():
        fresh = current.run(tmp_path, entry.run_id)
        return (fresh.output_sha, fresh.output_source, output_consumed_by_reader(fresh, entry.task_id),
                sum(row["type"] == custody.OUTPUT_SPILLED for row in custody.custody_rows(tmp_path)))

    def earlier_owed():
        fresh = current.run(tmp_path, entry.run_id)
        return earlier_answer_owed(fresh, body.retained_payload(tmp_path, fresh))

    if first == "read_failed":
        view = shown(delegate._read_run(ctx, entry.run_id, gateway=engine))  # the wait that saw the terminal
    else:
        with monkeypatch.context() as patch:
            if first == "attempt_write_failed":
                emit = custody.emit
                patch.setattr(custody, "emit", lambda root, kind, frame, **kwargs: (
                    False if kind == custody.COLLECTION_ATTEMPTED else emit(root, kind, frame, **kwargs)))
            body.collect_terminal(tmp_path, entry.run_id, detail=observed)  # no transport
        if first == "attempt_write_failed":
            assert not current.run(tmp_path, entry.run_id).collection_attempt
        attach.lost = True
        view = shown(read())  # the first wait finds no engine running
        attach.lost, attach.attempts = False, 0
    assert view["primary_output"]["text"] == "14 tests passed"
    assert view["primary_output"]["earlierAssistantOutputRead"]["stage"] == (
        "detail" if first == "read_failed" else "transport")
    kept, calls = receipt(), list(engine.calls)
    assert kept[2] and not output_owed(current.run(tmp_path, entry.run_id)) and earlier_owed()

    retained_terminal_result(ctx, entry.run_id)
    retained_terminal_after_gap(ctx, entry.run_id, "daemon_unreachable")
    body.collect_terminal(tmp_path, entry.run_id, background=True, generation="another-body", gateway_factory=attach)
    foreign = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="another-task")
    assert retained_terminal_result(foreign, entry.run_id, retry_money=True) is None
    assert attach.attempts == 0 and engine.calls == calls and receipt() == kept, "only an owner's explicit read retries"

    attach.lost = True
    lost = shown(read())
    assert lost["primary_output"] == view["primary_output"], "an engine gap never hides the whole final"
    assert attach.attempts == 1 and engine.calls == calls and receipt() == kept

    attach.lost = False
    again = shown(read())
    assert again["primary_output"] == view["primary_output"]
    assert [call[0] for call in engine.calls[len(calls):]] == ["catalog", "get_earlier"]
    assert receipt() == kept and earlier_owed(), "a read that brought nothing"

    engine.pair.read_error, calls = None, list(engine.calls)
    text = read()
    filled, fresh = json.loads(text), current.run(tmp_path, entry.run_id)
    assert filled["primary_output"] == {**observed["primaryOutput"], "earlierAssistantOutput": earlier}
    assert [call[0] for call in engine.calls[len(calls):]] == ["catalog", "get_earlier"]
    assert fresh.output_sha != kept[0] and filled["output_delivery"]["retained_sha256"] == fresh.output_sha
    assert not output_consumed_by_reader(fresh, entry.task_id), "the old view's acknowledgement names other bytes"
    shown(text)
    done, calls, attempts = receipt(), list(engine.calls), attach.attempts
    assert done[2] and not output_owed(current.run(tmp_path, entry.run_id)) and not earlier_owed()

    assert shown(read())["primary_output"] == filled["primary_output"]
    assert attach.attempts == attempts and engine.calls == calls and receipt() == done, "a taken answer is not retaken"
    assert not [call for call in engine.calls if call[0] in ("get_run", "steer")][1:], "one detail read, no start"


@pytest.mark.parametrize("surface", ["read_run", "run_wait"])
@pytest.mark.parametrize("first_transport", [True, False])
def test_an_engine_proven_without_the_opt_in_is_sent_nothing_by_later_waits(
        tmp_path, monkeypatch, money, surface, first_transport):  # noqa: F811
    """Once the catalog proves the opt-in absent (at the first wait, or at the explicit wait that pays a first
    collection's missing transport), no later wait sends that engine anything and the final stays as it was."""
    from ouroboros import delegate_supervision
    from ouroboros.delegate_capture_attempt import output_owed
    from ouroboros.delegate_collection import earlier_answer_owed
    from ouroboros.tools import delegate
    from tests._terminal_answer_pair import SILENT

    entry = started(tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    observed = _earlier_terminal(entry)
    engine = _RunEngine(observed, observed, catalog=SILENT)
    attach = _attached(monkeypatch, engine)

    def read():
        return json.loads(delegate._read_run(ctx, entry.run_id) if surface == "read_run"
                          else delegate_supervision.run_wait(ctx, entry.run_id).text)

    if first_transport:
        delegate._read_run(ctx, entry.run_id, gateway=engine)
    else:
        body.collect_terminal(tmp_path, entry.run_id, detail=observed)  # a collection that had no transport
        fresh = current.run(tmp_path, entry.run_id)
        assert not output_owed(fresh) and earlier_answer_owed(fresh, body.retained_payload(tmp_path, fresh))
        read()
    assert [call[0] for call in engine.calls] == (["get_run", "catalog"] if first_transport else ["catalog"])
    assert not output_owed(current.run(tmp_path, entry.run_id))
    calls, attempts = list(engine.calls), attach.attempts
    for _ in range(2):
        assert read()["primary_output"] == observed["primaryOutput"]
    assert engine.calls == calls and attach.attempts == attempts
