"""Collection debt remains addressable; available source bytes never wait for transport."""
from __future__ import annotations

import json
import logging
import threading
from types import SimpleNamespace

import pytest

from tests._delegate_capture_child import capture_child  # noqa: F401

from ouroboros import delegate_collection as body, delegate_custody as custody, delegate_custody_current as current
from ouroboros.tools.delegate_terminal_evidence import collect_and_deliver_terminal
from ouroboros.tools.registry import ToolContext
from tests._delegated_transport_shared import _owned_gateway_uses_each_test_transport  # noqa: F401
from tests.test_delegate_body_collection import _until, started, terminal, money  # noqa: F401
from tests.test_delegated_directory import DirectoryEngine, _kept, context


@pytest.mark.parametrize(("owner", "registration", "strategy"), [
    ("body", "fresh", "copy"),
    ("task_exit", "existing", "direct"),
    ("orphan", "fresh", "copy"),
])
def test_real_directory_producer_recovers_owed_capture_under_each_existing_owner(
        tmp_path, monkeypatch, money, strategy, registration, owner):  # noqa: F811
    from ouroboros.gateways import claudexor
    from ouroboros.tools import delegate
    ctx, target = context(tmp_path, monkeypatch)
    engine = DirectoryEngine(target, strategy)
    if registration == "fresh":
        monkeypatch.setattr(engine, "find_project_id", lambda root: "")
        monkeypatch.setattr(engine, "register_project", lambda root: "created-folder", raising=False)
    monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda *a, **kw: engine)
    produced = json.loads(delegate._delegate_start(ctx, "edit the documents", directory_strategy=strategy,
                                                   scope_paths=["."]).text)
    assert produced["status"] == "started"
    entry = current.run(ctx.drive_root, produced["run_id"])
    assert entry.project_owned == (registration == "fresh") and entry.project_persistent
    assert entry.resource_ref["strategy"] == strategy and not entry.snapshot_id
    original = engine.get_run
    capture_reads = []
    def detail(rid, **kwargs):
        capture_reads.append(rid)
        if len(capture_reads) == 1:
            raise OSError("controlled temporary capture outage")
        return {**original(rid), **terminal(rid)}
    monkeypatch.setattr(engine, "get_run", detail)
    first = body.collect_terminal(ctx.drive_root, entry.run_id, gateway=engine, detail=terminal(entry.run_id))
    assert first["workspace_capture"]["status"] == "failed"
    fresh = current.run(ctx.drive_root, entry.run_id)
    assert fresh.settled and fresh.output_complete and not fresh.patch_captured
    assert current.collection_pending is body.collection_pending and body.collection_pending(fresh)
    assert entry.run_id in current.runs(ctx.drive_root, "state=?", (current.HELD,))
    assert custody.open_runs(ctx.drive_root) == [], "financial open-runs semantics stay unchanged"
    if owner == "task_exit":
        assert custody.release_task_runs(ctx.drive_root, ctx.task_id, gateway_factory=lambda: engine) == []
    elif owner == "orphan":
        assert custody.reconcile_orphaned_runs(ctx.drive_root, running_task_ids={ctx.task_id},
                                               gateway_factory=lambda: engine) == []
        assert custody.reconcile_orphaned_runs(ctx.drive_root, running_task_ids=set(),
                                               gateway_factory=lambda: engine) == []
    assert not current.run(ctx.drive_root, entry.run_id).patch_captured
    assert len(capture_reads) == 1, "control reconciliation leaves bulk collection to its owner"
    runtime = body.start_body_runtime(ctx.drive_root, gateway_factory=lambda: engine)
    try:
        _until(lambda: current.run(ctx.drive_root, entry.run_id).patch_captured)
    finally:
        runtime.close(wait=True)
    fresh = current.run(ctx.drive_root, entry.run_id)
    assert fresh.patch_captured and not body.collection_pending(fresh)
    captured = body.capture_projection(ctx.drive_root, fresh)
    assert _kept(captured["file_outputs"][1]["path"]) == engine.body, "read as read_file reads it"
    assert not engine.applies and not engine.decisions and not fresh.output_consumed
    assert fresh.patch_disposed == ""
    assert (entry.run_id in current.runs(ctx.drive_root, "state=?", (current.HELD,))) == (strategy == "copy")


@pytest.mark.parametrize("state", sorted(custody.TERMINAL_STATES))
def test_actual_terminal_boundary_retries_money_without_an_extra_runtime(tmp_path, monkeypatch, state):
    """A run delegate_wait delivered, its end recorded and its ledger write failed (#3329): the finish door names no
    open execution and takes no extra round, the forced note says only that its collection/accounting has not settled,
    and the terminal boundary books its money and never cancels it."""
    from ouroboros import usage_accounting
    from ouroboros.loop_nudges import _forced_delegation_note, _maybe_inject_finalization_nudges
    entry = started(tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    calls, cancels = [], []
    def record(*a, **kw):
        calls.append(True)
        if len(calls) == 1:
            raise OSError("controlled ledger gap")
    monkeypatch.setattr(usage_accounting, "record_subscription_session", record)
    def ended(rid="run-one"):
        detail = terminal(rid)
        detail["summary"]["state"] = state
        return detail
    first = collect_and_deliver_terminal(ctx, entry.run_id, ended(), body._shape(entry), entry, None)
    assert first["output_delivery"]["complete"] and not first["settlement"]["settled"]
    owed = current.run(tmp_path, entry.run_id)
    assert (owed.terminal_state, owed.settled) == (state, False)
    tools, messages = SimpleNamespace(_ctx=ctx, available_tools=lambda: ["delegate_start", "delegate_wait"]), []
    assert _maybe_inject_finalization_nudges(tools, tmp_path, entry.task_id, {"reasoning_notes": [], "tool_calls": []},
                                             "done", messages) is False, "no extra round"
    assert messages == [] and not getattr(ctx, "_completion_hold_cause", "")
    ctx._nanny_route_dispatched = True
    note = _forced_delegation_note(ctx, {"tool_calls": []})
    assert "collection/accounting" in note and "not settled" in note and "1 of 1" in note
    assert "not in this transcript" not in note, "delegate_wait delivered its output"
    class Gateway:
        def handshake(self): pass
        def get_run(self, rid): return ended(rid)
        def cancel_run(self, rid, reason=""): cancels.append((rid, reason))
        def close(self): pass
    assert [row["action"] for row in custody.release_task_runs(tmp_path, entry.task_id, gateway_factory=Gateway)] == [
        "settle_attempted"]
    assert len(calls) == 2 and current.run(tmp_path, entry.run_id).settled and cancels == []
    assert body.body_runtime(tmp_path) is None


def test_public_wait_delivers_verified_local_output_without_any_gateway(tmp_path, monkeypatch, money):  # noqa: F811
    """Verified local output that owes nothing (its collection read the engine's catalog, which offers no earlier
    answer) answers the public wait with no transport at all; an earlier answer still owed is the one read an explicit
    wait attaches for (``test_delegate_retained_recovery``)."""
    from ouroboros import delegate_supervision
    from ouroboros.delegate_capture_attempt import output_owed
    from ouroboros.gateways import claudexor
    from tests._terminal_answer_pair import SILENT, PairEngine
    entry = started(tmp_path)
    body.collect_terminal(tmp_path, entry.run_id, detail=terminal(), gateway=PairEngine(terminal(), catalog=SILENT))
    assert not output_owed(current.run(tmp_path, entry.run_id))
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda *a, **k: pytest.fail("available output opened transport"))
    result = json.loads(delegate_supervision.run_wait(ctx, entry.run_id).text)
    assert result["status"] == "terminal" and result["primary_output"]["text"] == "complete answer"
    assert result["current_observation"]["status"] == "retained"
    assert not current.run(tmp_path, entry.run_id).output_consumed


@pytest.mark.parametrize("credits", [True, False], ids=["credit-bill", "included-zero"])
def test_abandoned_review_retries_only_its_retained_terminal_bill(tmp_path, monkeypatch, credits):
    from ouroboros import usage_accounting, usage_store
    from ouroboros.delegate_custody_usage import session_attempt_id
    from ouroboros.review_operation import _attach_only_run
    from ouroboros.review_substrate import ReviewRequest, ReviewRouteKind, ReviewSlot
    from ouroboros.store import StoreBusy
    from ouroboros.task_results import write_task_result
    from tests.test_review_operation_collection import ObservingGateway, PASS

    group = {"billing_group_id": "original-work", "billing_group_limit_usd": 20.0,
             "billing_group_limit_source": "initial_task_admission", "billing_group_limit_revision": "cap-1"}
    write_task_result(tmp_path, "original-root", "completed", billing_group=group)
    entry = started(tmp_path, rid=f"run-attach-bill-{credits}", source="review_substrate_commit", category="commit_review_review",
                    root_task_id="original-root", review_wave_id="wave", review_slot_id="critic")
    detail = terminal(entry.run_id, text=PASS)
    cash = 0.37 if credits else 0.0
    detail["summary"]["spendUsd"] = cash
    if credits:
        detail["attemptExecution"] = [{"attemptId": "a01", "usageCost": {"cashKnowledge": "exact", "cashUsd": cash},
                                      "creditAdmissions": [{"client": "review", "harnessId": "codex",
                                                            "profileId": "profile", "payerId": "payer"}]}]
    book, calls, source_reads = usage_accounting.record_subscription_session, [], []
    verify = body._read_source

    def write(run_id, **kw):
        calls.append(run_id)
        if len(calls) == 1:
            raise StoreBusy("synthetic ledger contention", reason="contention")
        return book(run_id, **kw)

    def read(root, row, ref):
        source_reads.append(ref)
        return verify(root, row, ref)

    def offline():
        pytest.fail("retry of retained money must not open the engine")

    monkeypatch.setattr(usage_accounting, "record_subscription_session", write)
    monkeypatch.setattr(body, "_read_source", read)
    invocation = {"task_id": entry.task_id, "invocation_id": entry.invocation_id, "run_id": entry.run_id}
    reads = []
    gateway = ObservingGateway(detail, reads)
    gateway.engine_ref = None
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda **_: gateway)
    request = ReviewRequest(surface="scope_review", task_id=entry.task_id, goal="Review evidence")
    slot = ReviewSlot(entry.review_slot_id, "codex", route=ReviewRouteKind.AGENT_SESSION)
    observer = SimpleNamespace(task_id=entry.task_id, pending_events=[])
    actor = _attach_only_run(tmp_path, request, slot, "collect-op", entry.run_id, invocation, observer)
    assert actor.status == "ok" and actor.raw_text == PASS
    assert actor.usage["cost_disclosed_usd"] == cash and actor.usage["collection"] == "attach_only_observation"
    assert actor.usage["cost"] is None and actor.usage["cost_final"] is False
    (event,) = [row["usage"] for row in observer.pending_events if row["type"] == "llm_usage"]
    assert (event["cost"], event["cost_known"], event["cost_final"]) == (None, False, False)
    assert reads == [("get_run", entry.run_id), ("close",)]
    held = current.run(tmp_path, entry.run_id)
    assert held.terminal_source and not held.settled and not held.ledger_recorded
    assert custody.reconcile_orphaned_runs(tmp_path, {entry.task_id}, gateway_factory=offline) == []
    assert not source_reads, "the live review owner still owns the terminal"

    outcome, = custody.reconcile_orphaned_runs(tmp_path, set(), gateway_factory=offline)
    assert outcome["settled"] is True and outcome["ledger_recorded"] is True
    assert custody.reconcile_orphaned_runs(tmp_path, set(), gateway_factory=offline) == []
    settled = current.run(tmp_path, entry.run_id)
    assert source_reads == [held.terminal_source] == [settled.terminal_source]
    assert calls == [entry.run_id] * 2
    assert not (settled.output_consumed or settled.output_source or settled.patch_disposed)
    with usage_store.read(tmp_path) as txn:
        row = txn.attempt(session_attempt_id(entry.run_id))
        assert (row["cost_usd"], row["cost_final"], row["review_wave_id"], row["review_slot_id"]) == (cash, True, "wave", "critic")
        assert row["root_task_id"] == entry.root_task_id and row.get("attempt_execution") == detail.get("attemptExecution")
        assert {key: row[key] for key in group} == group


def test_an_attached_review_reads_its_bill_from_the_ledger_that_booked_it(tmp_path, monkeypatch):
    """The run's custody names its own ledger root; the collecting root holds no row of this run."""
    from ouroboros import usage_accounting
    from ouroboros.review_operation import _attach_only_run
    from ouroboros.review_substrate import ReviewRequest, ReviewRouteKind, ReviewSlot
    from tests.test_review_operation_collection import ObservingGateway, PASS

    ledger = tmp_path / "ledger"
    assert custody.record_started(tmp_path, custody.RunCustody(run_id="run-other-ledger", task_id="task-one",
        invocation_id="inv-other-ledger", route_id="test", model="test", access="readonly", mode="ask", ledger_root=str(ledger),
        source="review_substrate_commit", category="commit_review_review", review_wave_id="wave", review_slot_id="critic"))
    entry = current.run(tmp_path, "run-other-ledger")
    usage_accounting.record_subscription_session(entry.run_id, drive_root=ledger, route=entry.route_id, task_id=entry.task_id,
        root_task_id=entry.root_task_id, category=entry.category, source=entry.source, spend_usd=2,
        review_wave_id="wave", review_slot_id="critic")
    detail = terminal(entry.run_id, text=PASS)
    detail["summary"]["spendUsd"] = 5
    gateway = ObservingGateway(detail, [])
    gateway.engine_ref = None
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda **_: gateway)
    actor = _attach_only_run(tmp_path, ReviewRequest(surface="scope_review", task_id=entry.task_id, goal="Review evidence"),
        ReviewSlot(entry.review_slot_id, "codex", route=ReviewRouteKind.AGENT_SESSION), "collect-op", entry.run_id,
        {"task_id": entry.task_id, "invocation_id": entry.invocation_id, "run_id": entry.run_id})
    assert actor.status == "ok" and (actor.usage["cost"], actor.usage["cost_final"]) == (2, True)
    assert current.run(tmp_path, entry.run_id).cost_usd == 2


@pytest.mark.parametrize("source", ["missing", "incomplete"])
def test_public_wait_still_reads_engine_when_full_local_source_is_unavailable(tmp_path, monkeypatch, money, source):  # noqa: F811
    """Its run ended with an incomplete local source, or a wake for another reason (here its inspection time) finds
    no local source at all: the wake reads the engine once."""
    from ouroboros import delegate_supervision
    from ouroboros.gateways import claudexor
    from tests._run_wait_shared import publish
    entry = started(tmp_path)
    if source == "incomplete":
        detail = terminal()
        detail["primaryOutput"].update(truncated=True, bytes=1000)
        body.collect_terminal(tmp_path, entry.run_id, detail=detail)
        assert not current.run(tmp_path, entry.run_id).output_complete
    calls = []
    class Gateway:
        engine_version = "99.0.0"
        def agent_capabilities(self, **kwargs):
            return {"harnesses": [{"id": "test", "liveInput": "none"}]}
        def get_run(self, rid, **kwargs):
            calls.append(rid)
            return terminal(rid, seq=5)
        def close(self): pass
    monkeypatch.setattr(claudexor, "ClaudexorGateway", Gateway)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    result = json.loads((delegate_supervision.run_wait(ctx, entry.run_id) if source == "incomplete"
                         else publish(ctx, entry.run_id, woke_by="timeout")).text)
    assert calls == [entry.run_id] and result["status"] == "terminal"
    assert result["output_delivery"]["complete"]


@pytest.mark.parametrize("kind", ["review", "ordinary", "retained_review", "collection_unavailable"])
def test_registered_wait_preserves_collection_outcome(tmp_path, monkeypatch, money, kind):  # noqa: F811
    """The public string ABI must keep the native failure, not just wake the model."""
    from ouroboros.gateways import claudexor
    from ouroboros.tools import delegate
    from ouroboros.tools.tool_result import (
        _install_tool_result_sidecar, _published_tool_result, _restore_tool_result_sidecar,
    )

    review = kind in {"review", "retained_review"}
    entry = started(tmp_path, source="review_substrate_commit" if review else "")
    if kind == "collection_unavailable":
        # A collector that loses its custody row under the collection lock reports this failure.
        monkeypatch.setattr(body, "collect_terminal", lambda *a, **kw: {"status": "unavailable", "reason": "custody_missing"})
    if kind == "retained_review":
        assert body.collect_terminal(tmp_path, entry.run_id, detail=terminal(), allow_review=True)["status"] == "collected"
    else:  # the body saw the run end; its output is the engine's to give
        assert body.observe_run(tmp_path, entry, {"summary": {"runId": entry.run_id, "state": "succeeded"}, "lastSeq": 1})
    calls, closed = [], []

    class Gateway:
        engine_version = "99.0.0"
        def agent_capabilities(self, **kwargs):
            return {"harnesses": [{"id": "test", "liveInput": "none"}]}
        def get_run(self, rid, **kwargs):
            assert not calls, "the terminal collection result was silently retried"
            calls.append(rid)
            return terminal(rid)
        def close(self):
            closed.append(True)

    monkeypatch.setattr(claudexor, "ClaudexorGateway", Gateway)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    tool = next(item for item in delegate.get_tools() if item.name == "delegate_wait")
    sentinel = object()
    token = _install_tool_result_sidecar(ctx, sentinel)
    try:
        text = tool.handler(ctx, run_id=entry.run_id)
        native = _published_tool_result(ctx, sentinel)
    finally:
        _restore_tool_result_sidecar(token)
    assert native is not None and native.text == text
    payload = json.loads(text)
    fresh = current.run(tmp_path, entry.run_id)
    assert not fresh.output_consumed and not fresh.patch_captured and not fresh.patch_disposed
    assert fresh.review_owned == review
    assert calls == ([] if review else [entry.run_id])
    assert len(closed) == len(calls)
    if review:
        assert native.code == "TOOL_REPORTED_FAILURE" and str(native.status) == "error"
        assert payload["status"] == "refused" and payload["ok"] is False
        assert payload["reason"] == "review_panel_owns_run" and payload["slept"] is False
        [redirect] = payload["review_runs"]
        assert redirect["run_id"] == entry.run_id and redirect["collection"]["status"] == "reference_unavailable"
        assert "primary_output" not in payload
        retained = kind == "retained_review"
        assert bool(fresh.output_source) == fresh.ledger_recorded == retained
        assert len(money) == int(retained)
    elif kind == "collection_unavailable":
        assert native.code == "TOOL_REPORTED_FAILURE" and str(native.status) == "error"
        assert payload["ok"] is False and payload["reason"] == "custody_missing"
        assert payload["collection"]["status"] == "unavailable"
        assert not money and not fresh.output_source
    else:
        assert native.code == "OK"
        assert payload["status"] == "terminal" and payload["primary_output"]["text"] == "complete answer"
        assert payload["output_delivery"]["complete"] and len(money) == 1


def test_ready_local_result_does_not_override_owner_control_or_foreign_authority(tmp_path, monkeypatch, money):  # noqa: F811
    from ouroboros import delegate_supervision
    from ouroboros.tools.delegate_terminal_evidence import retained_terminal_result
    entry = started(tmp_path)
    body.collect_terminal(tmp_path, entry.run_id, detail=terminal())
    foreign = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="foreign")
    assert retained_terminal_result(foreign, entry.run_id) is None
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    monkeypatch.setattr(delegate_supervision, "_control_wakes", lambda _: [{"type": "cancellation_intent"}])
    result = json.loads(delegate_supervision.run_wait(ctx, entry.run_id).text)
    assert result["status"] == "no_progress" and result["wake_events"] == [{"type": "cancellation_intent"}]
    assert not current.run(tmp_path, entry.run_id).output_consumed


@pytest.mark.parametrize("publication", [True, False])
def test_owned_unrecorded_start_delivers_exact_terminal_instead_of_renewing_forever(tmp_path, monkeypatch, money, publication):  # noqa: F811
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.tools import delegate
    entry = custody.RunCustody(run_id="memo-only", task_id="memo-task", access="readonly", route_id="test")
    monkeypatch.setitem(custody._CUSTODY, entry.run_id, entry)
    original = custody.emit
    def emit(root, kind, row):
        if kind == custody.STARTED and not publication:
            return False
        return original(root, kind, row)
    monkeypatch.setattr(custody, "emit", emit)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    result = collect_and_deliver_terminal(ctx, entry.run_id, terminal(entry.run_id), body._shape(entry), entry, None)
    assert result["status"] == "terminal"
    if publication:
        assert result["settlement"]["settled"] and current.run(tmp_path, entry.run_id).output_complete
    else:
        assert current.run(tmp_path, entry.run_id) is None and not money
        assert result["collection"]["reason"] == "custody_publication_unconfirmed"
        assert result["settlement"] == {"settled": False, "ledger_recorded": False}
        artifact = result["output_delivery"]["artifact"]
        full = json.loads(read_actor_source_bytes(tmp_path, entry.task_id, artifact["source"]))
        assert full["primary_output"]["text"] == "complete answer"
        assert not result["output_delivery"]["consumed"]
    assert delegate._owned_run(ctx, "delegate_wait", entry.run_id)[1] is not None


@pytest.fixture
def driven_runtime(tmp_path, monkeypatch, capture_child):  # noqa: F811
    """Keep the real driver parked while exercising its real tick and physical jobs on a controlled clock."""
    release, entered = threading.Event(), threading.Event()
    tick = body.BodyRuntime.tick
    def park(runtime):
        entered.set()
        assert release.wait(10)
    monkeypatch.setattr(body.BodyRuntime, "tick", park)
    clock = [0.0]
    monkeypatch.setattr(body, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    class Gateway:
        def get_run(self, rid, **kwargs): return terminal(rid)
        def close(self): pass
    runtime = body.start_body_runtime(tmp_path, gateway_factory=Gateway)
    assert entered.wait(3)
    runtime._compact_wait = False  # past the first look: this engine is known to have no shared wait
    def step():
        tick(runtime)
        with runtime.lock:
            jobs = list(runtime.collections.values()) + list(runtime.reads.values())
        for job in jobs:
            job.result(timeout=5)
        if capture_child.drain(tmp_path):
            tick(runtime)  # server publishes the child's result under its fresh owner check
            for future in list(runtime.collections.values()):
                future.result(timeout=5)
    try:
        yield runtime, clock, step
    finally:
        runtime.close(wait=False)
        release.set()
        runtime.close(wait=True)


def test_unchanged_money_debt_rests_but_facts_and_explicit_request_are_immediate(
        tmp_path, monkeypatch, driven_runtime, caplog):
    from ouroboros import usage_accounting, config
    runtime, clock, tick = driven_runtime
    entry = started(tmp_path)
    body.observe_run(tmp_path, entry, terminal())
    fresh = current.run(tmp_path, entry.run_id)
    body._retain_output(tmp_path, fresh, terminal(), None)
    attempts = []
    def fail(*a, **kw):
        attempts.append(clock[0])
        raise OSError("stable unavailable ledger")
    monkeypatch.setattr(usage_accounting, "record_subscription_session", fail)
    caplog.set_level(logging.WARNING, logger=body.__name__)
    tick()
    assert attempts == [0.0]
    for second in (1.0, 3.0, 9.0, config.BODY_MAINTENANCE_INTERVAL_SEC - 1):
        clock[0] = second
        runtime.ensure_runs([(entry.run_id, entry.invocation_id)], task_id=entry.task_id)
        tick()
    assert attempts == [0.0], "passive cold ownership checks do not force bookkeeping retries"
    clock[0] += config.BODY_MAINTENANCE_INTERVAL_SEC
    tick()
    assert len(attempts) == 1, "elapsed time does not change retry eligibility"
    runtime._collect(entry.run_id, recapture=True)
    tick()
    assert len(attempts) == 2
    body.observe_run(tmp_path, entry, terminal(text="new exact result", seq=6))
    tick()
    assert len(attempts) == 3
    failures = [r for r in custody.custody_rows(tmp_path) if r.get("type") == custody.SETTLE_FAILED]
    assert len(failures) == 2, "one durable report for each changed failed source, no unchanged failure storm"
    warnings = [r for r in caplog.records if "money remains owed" in r.message and r.levelno >= logging.WARNING]
    assert len(warnings) == 2
    monkeypatch.setattr(usage_accounting, "record_subscription_session", lambda *a, **kw: None)
    runtime._collect(entry.run_id, recapture=True)
    tick()
    tick()
    assert current.run(tmp_path, entry.run_id).settled
    assert entry.run_id not in runtime.collection_failures
    assert current.run(tmp_path, entry.run_id).collection_attempt["retry"] == ""


def test_new_terminal_observation_is_independent_of_another_runs_paced_collection(tmp_path, monkeypatch, driven_runtime):
    from ouroboros import usage_accounting
    runtime, clock, tick = driven_runtime
    first = started(tmp_path, "first")
    body.observe_run(tmp_path, first, terminal(first.run_id))
    body._retain_output(tmp_path, current.run(tmp_path, first.run_id), terminal(first.run_id), None)
    calls = []
    monkeypatch.setattr(usage_accounting, "record_subscription_session",
        lambda *a, **kw: calls.append(a[0]) or (_ for _ in ()).throw(OSError("ledger unchanged")))
    tick()
    clock[0] = 1
    second = started(tmp_path, "second")
    tick()
    assert current.run(tmp_path, second.run_id).terminal_state == "succeeded"
    assert calls == [first.run_id]


def test_incomplete_output_does_not_republish_identical_preview_on_each_retry(tmp_path, money, driven_runtime):  # noqa: F811
    runtime, clock, tick = driven_runtime
    entry = started(tmp_path)
    detail = terminal()
    detail["primaryOutput"].update(truncated=True, bytes=1000)
    runtime.gateway_factory = lambda: SimpleNamespace(get_run=lambda *a, **k: detail, close=lambda: None)
    body.collect_terminal(tmp_path, entry.run_id, detail=detail)
    before = [r for r in custody.custody_rows(tmp_path) if r.get("type") == custody.OUTPUT_SPILLED]
    tick()
    clock[0] = 1
    tick()
    after = [r for r in custody.custody_rows(tmp_path) if r.get("type") == custody.OUTPUT_SPILLED]
    assert len(after) == len(before) == 1 and not current.run(tmp_path, entry.run_id).output_complete
    assert body.collection_pending(current.run(tmp_path, entry.run_id))
